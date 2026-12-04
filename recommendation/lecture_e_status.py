"""Read progress without importing CUDA or touching the running worker."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import time

PATTERN = r'lecture_e_[a-zA-Z0-9_\-]{1,120}'
PROGRESS_KEYS = ['event', 'arm', 'policy', 'stage', 'users', 'total', 'rows', 'seconds', 'coverage',
                 'oracle20', 'gained', 'lost', 'official_recall20', 'hits', 'positive_rows',
                 'max_cf_difference', 'resume_in_seconds', 'until_local', 'error']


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
    folder = root / 'reports/lecture_e_launcher'
    launch = read_json(folder / 'latest.json')
    run_id = run_id or launch.get('run_id')
    if not run_id:
        return {'status': 'NOT_STARTED', 'message': 'No lecture_e pipeline has been launched.'}
    if not re.fullmatch(PATTERN, run_id):
        raise ValueError('Invalid run ID')
    out = root / 'experiments' / run_id
    state = read_json(out / 'analysis/state.json') or {'status': 'STARTING'}
    supervisor = read_json(folder / f'supervisor_{run_id}.json')
    worker_pid = state.get('pid')
    event = state.get('last_event', {})
    result = {'run_id': run_id, 'status': state.get('status', 'STARTING'),
              'process_alive': alive(worker_pid, 'run_lecture_e.py'), 'pid': worker_pid,
              'stage': state.get('stage'), 'attempt': state.get('attempt'),
              'updated_utc': state.get('updated_utc'), 'ended_utc': state.get('ended_utc'),
              'progress': {key: event[key] for key in PROGRESS_KEYS if key in event}}
    if state.get('paused'):
        result['paused'] = state['paused']
    if supervisor:
        result['supervisor'] = {'pid': supervisor.get('supervisor_pid'),
                                'alive': alive(supervisor.get('supervisor_pid'), 'launch_lecture_e.py'),
                                'status': supervisor.get('status'), 'restarts': supervisor.get('restarts'),
                                'max_restarts': supervisor.get('max_restarts'),
                                'exit_codes': [row.get('exit_code') for row in supervisor.get('attempts', [])],
                                'current_log': (supervisor.get('current') or {}).get('log'),
                                'stop_file': supervisor.get('stop_file')}
    policies = ['old', 'preserve200', 'rrf1000']
    progress = {}
    for policy in policies:
        row = {'pools': {stage: (out / 'pools' / stage / policy / 'complete.json').exists()
                         for stage in ['inner', 'outer']},
               'training_rows': (out / 'training' / policy / 'complete.json').exists(),
               'evaluated': (out / 'predictions' / policy / 'complete.json').exists()}
        pool_blocks = sorted((out / 'pools/outer' / policy).glob('pool_*.json'))             if (out / 'pools/outer' / policy).exists() else []
        if pool_blocks and not row['pools']['outer']:
            row['outer_pool_blocks_done'] = len(pool_blocks)
        results = read_json(out / 'predictions' / policy / 'results.json')
        if results:
            row['recall20'] = {arm: value['metrics']['official_recall20']
                               for arm, value in results.get('arms', {}).items()}
        progress[policy] = row
    result['policies'] = progress
    result['boosters'] = sorted(path.parent.name for path in (out / 'boosters').glob('*/complete.json'))         if (out / 'boosters').exists() else []
    gate = read_json(out / 'analysis/old_pool_gate.json')
    if gate:
        result['old_pool_gate'] = {'top20_identical_for_every_user': gate.get('top20_identical_for_every_user'),
                                   'reproduced_hits': gate.get('reproduced_hits'),
                                   'stored_hits': gate.get('stored_hits')}
    if result['status'] in ['RUNNING', 'STARTING', 'PAUSED_SCHEDULE'] and not result['process_alive']:
        result['message'] = ('The worker is not running. The supervisor restarts it automatically; '
                             'otherwise resume with this run ID.')
    if launch.get('run_id') == run_id:
        result['log'] = launch.get('log')
    comparison = read_json(out / 'analysis/comparison.json')
    if comparison:
        result['grid'] = {arm: {'hits': row['hits'], 'official_recall20': row['official_recall20'],
                                'delta_hits': row['delta_hits']}
                          for arm, row in comparison['grid'].items()}
        result['baseline'] = comparison.get('baseline')
        result['best_arm'] = comparison.get('best_arm')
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
