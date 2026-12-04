"""Reuse the reviewed lab candidates, then train the unchanged N0 on CUDA."""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import socket
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import run_multimodal_n0_v2 as runtime
from multimodal_n0_data_v2 import checked, read, require, save, sha
from multimodal_n0_lab_data import POLICY, adopt

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs/multimodal_n0_lab_20261125_v1.json'


def snapshot(out, config, config_path):
    runtime.source_snapshot(out, config, config_path)
    entries = read(out / 'analysis/source_manifest.json')['files']
    for rel in ['recommendation/multimodal_n0_lab_data.py', 'recommendation/run_multimodal_n0_lab.py',
                'recommendation/test_multimodal_n0_lab.py', config['review_lock']]:
        src, dest = ROOT / rel, out / 'analysis/source_snapshot' / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        entries.append({'path': rel, 'sha256': sha(src), 'bytes': src.stat().st_size})
    save(out / 'analysis/source_manifest.json', {'files': sorted(entries, key=lambda e: e['path'])})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'train', 'verify', 'export'])
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--prepared-run')
    args = parser.parse_args()
    require(__debug__, 'Do not run with python -O')
    require(platform.system() == 'Linux', 'Full experiments run only on the Ubuntu lab PC')
    require(Path(sys.prefix).resolve() == (ROOT / '.venv-gpu').resolve(), 'Activate .venv-gpu')
    out = runtime.run_path(args.run_id)
    if args.command == 'export':
        require((out / 'analysis/run.json').is_file(), 'No run record')
        runtime.export_run(out)
        return 0
    if args.command == 'verify':
        runtime.verify_artifacts(out)
        require(read(out / 'analysis/run.json')['status'] == 'PASSED', 'Run is not passed')
        print(json.dumps({'status': 'VERIFIED', 'run_id': out.name,
                          'recomputed': runtime.verify_predictions(out)}), flush=True)
        return 0
    config = read(args.config)
    require(config['reference_policy'] == POLICY and config['arm'] == 'N0', 'Unsupported protocol')
    checked(ROOT / config['review_lock'], config['review_lock_sha256'])
    review = read(ROOT / config['review_lock'])
    require(runtime.torch.cuda.is_available(), 'CUDA unavailable')
    require(not any(p.exists() for p in [out, ROOT / 'exports' / out.name, ROOT / 'reports' / out.name,
                ROOT.parent / f'return_{out.name}_analysis.tar.gz']), 'Use a new run ID; existing runs are immutable')
    analysis = out / 'analysis'; analysis.mkdir(parents=True)
    run = {'run_id': out.name, 'command': args.command, 'split': review['split'], 'status': 'RUNNING',
           'argv': sys.argv, 'started_utc': datetime.now(timezone.utc).isoformat(), 'host': socket.gethostname(),
           'reference_policy': POLICY, 'historical_strict_p0_pass_claim': False, 'training_started': False}
    save(analysis / 'run.json', run)
    save(analysis / 'config_snapshot.json', config)

    def log(event, **values):
        if event in ['train_progress', 'dev_epoch_complete', 'refit_epoch_complete']:
            run['training_started'] = True
            values['cuda_allocated_bytes'] = runtime.torch.cuda.memory_allocated()
            values['cuda_peak_allocated_bytes'] = runtime.torch.cuda.max_memory_allocated()
        line = json.dumps({'time_utc': datetime.now(timezone.utc).isoformat(), 'event': event, **values},
                          ensure_ascii=False, allow_nan=False)
        print(line, flush=True)
        with (analysis / 'events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(line + '\n')

    monitor = runtime.Monitor()
    error = None
    try:
        runtime.torch.set_num_threads(config['threads'])
        save(analysis / 'environment.json', runtime.environment())
        snapshot(out, config, args.config.resolve())
        with runtime.threadpool_limits(limits=config['threads']):
            inputs = runtime.input_checks(config, review['split'], log)
            save(analysis / 'input_manifest.json', {'files': inputs})
            if args.command == 'prepare':
                adopt(ROOT, out, runtime.run_path(review['audit_run']), config, review, log)
            else:
                require(args.prepared_run is not None, '--prepared-run is required')
                prepared = runtime.run_path(args.prepared_run)
                require(read(prepared / 'analysis/run.json')['split'] == review['split'], 'Prepared split differs')
                for name in ['reference_adoption.json', 'historical_comparison.json']:
                    shutil.copyfile(prepared / 'analysis' / name, analysis / name)
                log('cuda_training_start', device='cuda:0', gpu=runtime.torch.cuda.get_device_name(0),
                    max_epochs=config['training']['max_epochs'], patience=config['training']['patience'],
                    note='unchanged N0: development training, selected-epoch refit, outer evaluation')
                runtime.train_n0(out, prepared, config, log)
            save(analysis / 'prediction_verification.json', runtime.verify_predictions(out))
        run['status'], run['exit_code'] = 'PASSED', 0
    except Exception:
        error = traceback.format_exc()
        (analysis / 'error.txt').write_text(error, encoding='utf-8')
        run['status'], run['exit_code'] = 'FAILED', 2
        print(error, file=sys.stderr, flush=True)
    finally:
        save(analysis / 'resources.json', monitor.close())
        run['ended_utc'] = datetime.now(timezone.utc).isoformat()
        save(analysis / 'run.json', run)
        report = ROOT / 'reports' / out.name; report.mkdir(exist_ok=False)
        save(report / 'RUN.json', run)
        runtime.export_run(out)
        print(json.dumps({'status': run['status'], 'run_id': out.name, 'exit_code': run['exit_code']}), flush=True)
    return 2 if error else 0


if __name__ == '__main__':
    raise SystemExit(main())
