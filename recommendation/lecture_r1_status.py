"""Read progress without importing CUDA or touching the running worker."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import time

PATTERN = r'lecture_r1_[a-zA-Z0-9_\-]{1,120}'
PROGRESS_KEYS = ['event', 'arm', 'phase', 'epoch', 'batch', 'total', 'items', 'users', 'policy',
                 'dev_hits', 'dev_recall20', 'best_epoch', 'stale', 'mean_loss', 'seconds',
                 'eta_seconds', 'resume_in_seconds', 'until_local', 'error']


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def alive(pid, needle):
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except (ProcessLookupError, PermissionError, OSError):
        return False
    command = Path(f'/proc/{pid}/cmdline')
    if command.exists():
        return needle in command.read_bytes().decode(errors='replace')
    return True


def inspect(root, run_id=None):
    folder = root / 'reports/lecture_r1_launcher'
    launch = read_json(folder / 'latest.json')
    run_id = run_id or launch.get('run_id')
    if not run_id:
        return {'status': 'NOT_STARTED', 'message': 'No lecture_r1 pipeline has been launched.'}
    if not re.fullmatch(PATTERN, run_id):
        raise ValueError('Invalid run ID')
    out = root / 'experiments' / run_id
    state = read_json(out / 'analysis/state.json') or {'status': 'STARTING'}
    supervisor = read_json(folder / f'supervisor_{run_id}.json')
    worker_pid = state.get('pid')
    event = state.get('last_event', {})
    result = {'run_id': run_id, 'status': state.get('status', 'STARTING'),
              'process_alive': alive(worker_pid, 'run_lecture_r1.py'), 'pid': worker_pid,
              'stage': state.get('stage'), 'attempt': state.get('attempt'),
              'updated_utc': state.get('updated_utc'), 'ended_utc': state.get('ended_utc'),
              'progress': {key: event[key] for key in PROGRESS_KEYS if key in event}}
    if state.get('paused'):
        result['paused'] = state['paused']
    if supervisor:
        result['supervisor'] = {'pid': supervisor.get('supervisor_pid'),
                                'alive': alive(supervisor.get('supervisor_pid'), 'launch_lecture_r1.py'),
                                'status': supervisor.get('status'), 'restarts': supervisor.get('restarts'),
                                'max_restarts': supervisor.get('max_restarts'),
                                'exit_codes': [row.get('exit_code') for row in supervisor.get('attempts', [])],
                                'current_log': (supervisor.get('current') or {}).get('log'),
                                'stop_file': supervisor.get('stop_file')}
    progress = {}
    for arm in ['R0', 'R1', 'R2', 'R3']:
        analysis = out / 'analysis' / arm
        if not analysis.exists():
            continue
        selection = read_json(analysis / 'epoch_selection.json')
        results = read_json(analysis / 'results.json')
        progress[arm] = {'development_epochs': len(sorted(analysis.glob('dev_epoch_*.npz'))),
                         'selected_epoch': selection.get('selected_epoch'),
                         'dev_official_recall20': selection.get('dev_official_recall20'),
                         'finished': bool(results),
                         'official_recall20': (results.get('metrics') or {}).get('official_recall20')}
    if progress:
        result['arms'] = progress
    for name, path in [('siglip_cache', out / 'cache/siglip/complete.json'),
                       ('qwen_mean_cache', out / 'cache/qwen_mean/complete.json'),
                       ('retrieval_study', out / 'analysis/retrieval/complete.json')]:
        result[name] = path.exists()
    shards = sorted((out / 'cache/siglip').glob('shard_*.json')) if (out / 'cache/siglip').exists() else []
    if shards and not result['siglip_cache']:
        result['siglip_shards_done'] = len(shards)
    if result['status'] in ['RUNNING', 'STARTING', 'PAUSED_SCHEDULE'] and not result['process_alive']:
        result['message'] = ('The worker is not running. The supervisor restarts it automatically; '
                             'otherwise resume with this run ID.')
    if launch.get('run_id') == run_id:
        result['log'] = launch.get('log')
    comparison = read_json(out / 'analysis/comparison.json')
    if comparison:
        result['recall20'] = {arm: value['official_recall20'] for arm, value in comparison['arms'].items()}
        result['previous_models'] = {name: value['official_recall20']
                                     for name, value in comparison.get('previous_models', {}).items()}
    result['return_archives'] = [str(path) for path in sorted(root.parent.glob(f'return_{run_id}_attempt*_analysis.tar.gz'))
                                 if Path(str(path) + '.sha256').is_file()]
    current = root.parent / f'return_{run_id}_attempt{state.get("attempt", 0):02d}_analysis.tar.gz'
    result['current_return_archive_ready'] = current.is_file() and Path(str(current) + '.sha256').is_file()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id')
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--interval', type=float, default=5.)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        while True:
            try:
                state = inspect(root, args.run_id)
            except ValueError as problem:
                print(json.dumps({'status': 'BAD_REQUEST', 'message': str(problem),
                                  'hint': 'Pass a real run id, or omit --run-id for the most recent launch.'},
                                 ensure_ascii=False, indent=2))
                return
            if args.watch:
                print('\033[2J\033[H', end='')
            print(json.dumps(state, ensure_ascii=False, indent=2), flush=True)
            if not args.watch or state['status'] in ['NOT_STARTED']:
                break
            if state['status'] == 'PASSED' and (state['current_return_archive_ready'] or not state['process_alive']):
                break
            if state['status'] in ['FAILED', 'INTERRUPTED'] and not state.get('supervisor', {}).get('alive'):
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass  # Stop watching only; the detached worker keeps running.


if __name__ == '__main__':
    main()
