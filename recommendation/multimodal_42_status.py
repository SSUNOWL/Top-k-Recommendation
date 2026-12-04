"""Read progress without importing CUDA or interfering with the running experiment."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import time


def inspect(root, run_id=None):
    latest = root / 'reports/multimodal_42_launcher/latest.json'
    launch = json.loads(latest.read_text(encoding='utf-8')) if latest.exists() else {}
    run_id = run_id or launch.get('run_id')
    if not run_id: return {'status': 'NOT_STARTED', 'message': 'No image pipeline has been launched.'}
    if not re.fullmatch(r'multimodal_[a-zA-Z0-9_\-]{1,120}', run_id): raise ValueError('Invalid run ID')
    out = root / 'experiments' / run_id; path = out / 'analysis/state.json'
    state = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'status': 'STARTING'}
    pid = state.get('pid', launch.get('pid') if launch.get('run_id') == run_id else None)
    alive = False
    if pid:
        try:
            os.kill(pid, 0)
            cmd = Path(f'/proc/{pid}/cmdline')
            alive = cmd.exists() and run_id in cmd.read_bytes().decode(errors='replace')
        except ProcessLookupError: pass
    event = state.get('last_event', {})
    result = {'run_id': run_id, 'status': state['status'], 'process_alive': alive, 'pid': pid,
              'stage': state.get('stage'), 'attempt': state.get('attempt'), 'updated_utc': state.get('updated_utc'),
              'progress': {k: event[k] for k in ['event', 'arm', 'phase', 'epoch', 'items', 'users', 'total', 'eta_seconds', 'error'] if k in event}}
    if state['status'] in ['RUNNING', 'STARTING'] and not alive:
        result['message'] = 'Process has stopped without final state; resume with this run ID.'
    if launch.get('run_id') == run_id: result['log'] = launch.get('log')
    if state['status'] == 'PASSED':
        path = out / 'analysis/comparison.json'
        if path.exists():
            result['recall20'] = {k: v['official_recall20'] for k, v in json.loads(path.read_text())['metrics'].items()}
    result['return_archives'] = [str(p) for p in sorted(root.parent.glob(f'return_{run_id}_attempt*_analysis.tar.gz'))
                                 if Path(str(p) + '.sha256').is_file()]
    current = root.parent / f'return_{run_id}_attempt{state.get("attempt", 0):02d}_analysis.tar.gz'
    result['current_return_archive_ready'] = current.is_file() and Path(str(current) + '.sha256').is_file()
    if state['status'] == 'PASSED' and alive and not result['current_return_archive_ready']:
        result['message'] = 'Training and verification passed; return archive is being written.'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--run-id'); parser.add_argument('--watch', action='store_true')
    args = parser.parse_args(); root = Path(__file__).resolve().parents[1]
    try:
        while True:
            state = inspect(root, args.run_id)
            if args.watch: print('\033[2J\033[H', end='')
            print(json.dumps(state, ensure_ascii=False, indent=2), flush=True)
            if not args.watch or state['status'] in ['FAILED', 'NOT_STARTED']: break
            if state['status'] == 'PASSED' and (state['current_return_archive_ready'] or not state['process_alive']): break
            time.sleep(3)
    except KeyboardInterrupt: pass  # Stop monitoring only; the detached worker continues.


if __name__ == '__main__': main()
