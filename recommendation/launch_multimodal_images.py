"""Launch the installed image pipeline detached from the terminal; no tmux dependency."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--resume', metavar='RUN_ID')
    args = parser.parse_args()
    if platform.system() != 'Linux' or Path(sys.prefix).resolve() != (root / '.venv-gpu').resolve():
        raise ValueError('Run on the lab PC after activating TP/.venv-gpu')
    from multimodal_images_status import inspect
    if inspect(root).get('process_alive'):
        raise ValueError('The previous image worker is still active; use the status command')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + str(os.getpid())
    run = args.resume or 'multimodal_images_seed42_' + stamp
    if not re.fullmatch(r'multimodal_[a-zA-Z0-9_\-]{1,120}', run): raise ValueError('Invalid run ID')
    folder = root / 'reports/multimodal_images_launcher'; folder.mkdir(exist_ok=True)
    log = folder / f'{run}_{stamp}.log'
    command = [sys.executable, '-X', 'utf8', '-u', str(root / 'recommendation/run_multimodal_images.py'), '--run-id', run]
    if args.resume: command.append('--resume')
    env = os.environ.copy()
    for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS']: env[key] = '4'
    env['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'; env['PYTHONUNBUFFERED'] = '1'
    with log.open('xb') as stream:
        process = subprocess.Popen(command, cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    record = {'run_id': run, 'pid': process.pid, 'log': str(log), 'command': command,
              'started_utc': datetime.now(timezone.utc).isoformat(), 'detached_session': True}
    payload = json.dumps(record, ensure_ascii=False, indent=2) + '\n'
    (folder / f'{run}_{stamp}.json').write_text(payload, encoding='utf-8')
    temp = folder / 'latest.json.tmp'; temp.write_text(payload, encoding='utf-8'); os.replace(temp, folder / 'latest.json')
    time.sleep(1)
    print(payload, flush=True)
    print('STATUS: python recommendation/multimodal_images_status.py --watch', flush=True)
    print(f'LOG: tail -f "{log}"', flush=True)
    print(f'RESUME: python recommendation/launch_multimodal_images.py --resume {run}', flush=True)
    code = process.poll()
    if code is not None and code != 0:
        print(log.read_text(encoding='utf-8', errors='replace')[-6000:]); return code
    return 0


if __name__ == '__main__': raise SystemExit(main())
