"""Start the lecture-plan R1 pipeline detached, with a supervisor that resumes it automatically.

The worker survives a closed terminal. If the worker dies, is killed or is stopped mid-run,
the supervisor restarts it with --resume so finished epochs and shards are never recomputed.
Create reports/lecture_r1_launcher/<RUN_ID>.stop to end the supervision loop cleanly.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'reports/lecture_r1_launcher'
RUNNER = ROOT / 'recommendation/run_lecture_r1.py'
PATTERN = r'lecture_r1_[a-zA-Z0-9_\-]{1,120}'


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(temp, path)


def environment():
    values = os.environ.copy()
    for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS']:
        values[key] = '4'
    values['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    values['PYTHONUNBUFFERED'] = '1'
    return values


def worker_command(run, resume, config, extra):
    command = [sys.executable, '-X', 'utf8', '-u', str(RUNNER), '--run-id', run]
    if resume:
        command.append('--resume')
    if config:
        command += ['--config', str(config)]
    return command + list(extra)


def supervise(run, resume, settings, config, extra):
    """One worker at a time; restart on any non-zero exit until the budget is spent."""
    state_path = FOLDER / f'supervisor_{run}.json'
    stop_path = FOLDER / f'{run}.stop'
    delay = float(settings.get('restart_delay_seconds', 60))
    maximum = int(settings.get('max_restarts', 0))
    growth = float(settings.get('restart_delay_growth', 1.))
    ceiling = float(settings.get('maximum_restart_delay_seconds', 900))
    state = {'run_id': run, 'supervisor_pid': os.getpid(), 'attempts': [], 'restarts': 0,
             'max_restarts': maximum, 'started_utc': datetime.now(timezone.utc).isoformat(),
             'stop_file': str(stop_path)}
    write_json(state_path, state)
    child = {'process': None}

    def forward(signum, frame):
        state.update(status='SUPERVISOR_SIGNALLED', signal=int(signum),
                     ended_utc=datetime.now(timezone.utc).isoformat())
        write_json(state_path, state)
        if child['process'] is not None and child['process'].poll() is None:
            child['process'].send_signal(signal.SIGTERM)
            try:
                child['process'].wait(timeout=120)
            except subprocess.TimeoutExpired:
                child['process'].kill()
        raise SystemExit(0)

    for number in [signal.SIGTERM, signal.SIGINT]:
        signal.signal(number, forward)
    attempt = 0
    while True:
        attempt += 1
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        log = FOLDER / f'{run}_worker{attempt:02d}_{stamp}.log'
        known = (ROOT / 'experiments' / run).exists()
        command = worker_command(run, (resume or attempt > 1) and known, config, extra)
        with log.open('xb') as stream:
            child['process'] = subprocess.Popen(command, cwd=ROOT, env=environment(), stdin=subprocess.DEVNULL,
                                                stdout=stream, stderr=subprocess.STDOUT)
            state['current'] = {'attempt': attempt, 'pid': child['process'].pid, 'log': str(log),
                                'command': command, 'started_utc': datetime.now(timezone.utc).isoformat()}
            write_json(state_path, state)
            code = child['process'].wait()
        record = {**state['current'], 'exit_code': code, 'ended_utc': datetime.now(timezone.utc).isoformat()}
        state['attempts'].append(record)
        state['current'] = None
        if code == 0:
            state.update(status='PASSED', ended_utc=record['ended_utc'])
            write_json(state_path, state)
            return 0
        if stop_path.exists():
            state.update(status='STOPPED_BY_FILE', ended_utc=record['ended_utc'])
            write_json(state_path, state)
            return code
        if state['restarts'] >= maximum:
            state.update(status='GAVE_UP', ended_utc=record['ended_utc'],
                         message='Restart budget spent; inspect the worker log and resume manually.')
            write_json(state_path, state)
            return code
        state['restarts'] += 1
        state.update(status='RESTARTING', next_delay_seconds=delay)
        write_json(state_path, state)
        waited = 0.
        while waited < delay:
            if stop_path.exists():
                state.update(status='STOPPED_BY_FILE')
                write_json(state_path, state)
                return code
            time.sleep(min(5., delay - waited))
            waited += min(5., delay - waited)
        delay = min(ceiling, delay * growth)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', metavar='RUN_ID')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--no-supervise', action='store_true', help='single worker, no automatic resume')
    parser.add_argument('--supervise-run', metavar='RUN_ID', help=argparse.SUPPRESS)
    parser.add_argument('--supervise-resume', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--allow-non-linux', action='store_true')
    args, extra = parser.parse_known_args()
    config_path = args.config or (ROOT / 'configs/lecture_r1_20261202_v1.json')
    settings = json.loads(config_path.read_text(encoding='utf-8')).get('supervisor', {})
    passthrough = sorted({a for a in extra if a.startswith('--')}
                         | ({'--allow-non-linux'} if args.allow_non_linux else set()))
    if args.supervise_run:
        return supervise(args.supervise_run, args.supervise_resume, settings, args.config, passthrough)
    if not args.allow_non_linux:
        if platform.system() != 'Linux' or Path(sys.prefix).resolve() != (ROOT / '.venv-gpu').resolve():
            raise ValueError('Run on the lab PC after activating TP/.venv-gpu')
        from lecture_r1_status import inspect
        if inspect(ROOT).get('process_alive'):
            raise ValueError('A worker for the previous run is still active; use the status command')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + str(os.getpid())
    run = args.resume or f'lecture_r1_seed42_{stamp}'
    if not re.fullmatch(PATTERN, run):
        raise ValueError('Invalid run ID')
    FOLDER.mkdir(parents=True, exist_ok=True)
    stop_path = FOLDER / f'{run}.stop'
    if stop_path.exists():
        stop_path.unlink()
    if args.no_supervise or not settings.get('enabled', True):
        command = worker_command(run, bool(args.resume), args.config, passthrough)
        log = FOLDER / f'{run}_{stamp}.log'
        with log.open('xb') as stream:
            process = subprocess.Popen(command, cwd=ROOT, env=environment(), stdin=subprocess.DEVNULL,
                                       stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=platform.system() != 'Windows')
        record = {'run_id': run, 'pid': process.pid, 'log': str(log), 'command': command, 'supervised': False,
                  'started_utc': datetime.now(timezone.utc).isoformat()}
    else:
        command = [sys.executable, '-X', 'utf8', '-u', str(Path(__file__).resolve()),
                   '--supervise-run', run] + (['--supervise-resume'] if args.resume else []) \
            + (['--config', str(args.config)] if args.config else []) + passthrough
        log = FOLDER / f'{run}_supervisor_{stamp}.log'
        with log.open('xb') as stream:
            process = subprocess.Popen(command, cwd=ROOT, env=environment(), stdin=subprocess.DEVNULL,
                                       stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=platform.system() != 'Windows')
        record = {'run_id': run, 'supervisor_pid': process.pid, 'log': str(log), 'command': command,
                  'supervised': True, 'max_restarts': settings.get('max_restarts'),
                  'started_utc': datetime.now(timezone.utc).isoformat(),
                  'stop_with': f'touch "{stop_path}"'}
    payload = json.dumps(record, ensure_ascii=False, indent=2) + '\n'
    write_json(FOLDER / f'{run}_{stamp}.json', record)
    write_json(FOLDER / 'latest.json', record)
    time.sleep(1)
    print(payload, flush=True)
    print('STATUS:  python recommendation/lecture_r1_status.py --watch', flush=True)
    print(f'LOG:     tail -f "{log}"', flush=True)
    print(f'RESUME:  python recommendation/launch_lecture_r1.py --resume {run}', flush=True)
    print(f'STOP:    touch "{stop_path}" && pkill -f "run_lecture_r1.py --run-id {run}"', flush=True)
    code = process.poll()
    if code is not None and code != 0:
        print(log.read_text(encoding='utf-8', errors='replace')[-6000:])
        return code
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
