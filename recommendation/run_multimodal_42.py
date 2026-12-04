"""Reuse Qwen cache, diagnose old checkpoints, train matched 42-feature image controls."""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import platform
import shutil
import signal
import socket
import sys
import traceback

import numpy as np
import torch

import run_multimodal_n0_v2 as base
from multimodal_n0_data_v2 import checked, read, require, sha, load_split, prediction_record
from multimodal_images_common import atomic_json, file_record, verify_record, export_attempt
from multimodal_42_train import train_arm
from multimodal_42_diagnostics import diagnose
from multimodal_42_data import prepare
from run_multimodal_images import check_parents as check_original_parents

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs/multimodal_42_20261126_v1.json'
NEW_FILES = ['recommendation/' + name for name in ['multimodal_42_data.py', 'multimodal_42_model.py',
    'multimodal_42_scaler.py', 'multimodal_42_train.py', 'multimodal_42_diagnostics.py', 'run_multimodal_42.py',
    'launch_multimodal_42.py', 'multimodal_42_status.py', 'test_multimodal_42.py']]


def check_parents(root, config, log):
    for row in read(root / config['project_lock'])['files']: verify_record(root, row)
    parent = root / 'experiments' / config['image_run']
    lock = read(root / config['parent_lock'])
    require(lock['image_run'] == config['image_run'], 'Image parent lock differs')
    for row in lock['files']: verify_record(parent, row)
    for row in lock['project_inputs']: verify_record(root, row)
    original = read(parent / 'analysis/config_snapshot.json')
    require(config['training'] == original['training'] and config['model'] == original['model'], 'Matched training contract changed')
    n0, prepared = check_original_parents(root, original, log)
    require(config['prepared_run'] == prepared.name, 'Prepared parent differs')
    log('image_parent_verified', parent=parent.name, reencode_images=False)
    return n0, prepared, parent


def snapshot(root, out, config, path, resume):
    target = out / 'analysis/source_manifest.json'
    if resume:
        require(read(out / 'analysis/config_snapshot.json') == config, 'Config changed; use a new experiment')
        for row in read(target)['files']: verify_record(root, row)
        return
    files = set(NEW_FILES + [path.relative_to(root).as_posix(), config['project_lock'], config['parent_lock']])
    files.update(row['path'] for row in read(root / config['project_lock'])['files'])
    entries = []
    for relative in sorted(files):
        source = root / relative; dest = out / 'analysis/source_snapshot' / relative
        dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source, dest); entries.append(file_record(source, root))
    atomic_json(target, {'files': entries}); atomic_json(out / 'analysis/config_snapshot.json', config)


def verify_outputs(root, out, config):
    _, _, matrices = load_split(root, 'seed42', config['shape'])
    ref = out / 'analysis/reference'; partition = base.load_arrays(ref / 'users.npz'); metrics = {}
    for arm in config['arms']:
        results = read(out / 'analysis' / arm / 'results.json'); devs = []
        for path in sorted((out / 'analysis' / arm).glob('*.npz')):
            stage = 'inner' if path.name.startswith('dev_epoch_') else 'outer'
            require(path.name.startswith('dev_epoch_') or path.name == 'outer.npz', 'Unexpected prediction file')
            diag = base.load_arrays(ref / f'candidate_{stage}.npz'); values = base.load_arrays(path)
            expected = partition['dev_users'] if stage == 'inner' else np.arange(config['shape'][0])
            require(np.array_equal(values['user_ids'], expected), 'Prediction users differ')
            arrays, metric = prediction_record(values['top20'], values['scores'], values['user_ids'],
                matrices[f'{stage}_fit'], matrices[f'{stage}_val'], diag['candidate_count'], diag['candidate_hits'])
            for key in ['hits', 'truth_count', 'candidate_count', 'candidate_hits']:
                require(np.array_equal(arrays[key], values[key]), f'Prediction metric mismatch: {arm}/{path.name}/{key}')
            require(np.isfinite(values['scores']).all() and np.all(values['hits'] <= values['candidate_hits']), 'Invalid prediction scores/oracle')
            metrics[f'{arm}/{path.name}'] = metric
            if stage == 'inner': devs.append((int(path.stem[-2:]), metric['hits']))
        selected = max(devs, key=lambda row: (row[1], -row[0]))[0]
        require(selected == results['selected_epoch'], 'Selected epoch differs')
        measured = metrics[f'{arm}/outer.npz']
        require(measured['hits'] == results['metrics']['hits'] and measured['official_recall20'] == results['metrics']['official_recall20'], 'Final result metric differs')
    atomic_json(out / 'analysis/prediction_verification.json', metrics)
    return metrics


def comparison(out, config):
    ref = out / 'analysis/reference'; n0 = read(ref / 'results.json')
    rows = {'N0': n0['metrics']}
    for name, values in n0['baseline_comparisons'].items(): rows[name] = values['baseline']
    for arm in config['arms']: rows[arm] = read(out / 'analysis' / arm / 'results.json')['metrics']
    for arm in ['N1', 'N2']: rows[arm] = read(out / 'analysis/reference_images' / arm / 'results.json')['metrics']
    pairs = {}
    for a, b in [('F1', 'F0'), ('F2', 'F1'), ('F0', 'lambdarank'), ('F2', 'lambdarank')]:
        pairs[f'{a}_minus_{b}'] = {'hits': rows[a]['hits'] - rows[b]['hits'],
            'official_recall20': rows[a]['official_recall20'] - rows[b]['official_recall20']}
    result = {'split': 'seed42', 'metrics': rows, 'differences': pairs,
        'arms': {'F0': '42 features + ID/text, all image channels zero',
                 'F1': 'same architecture with image global and mean candidate value',
                 'F2': 'same as F1 with user-conditioned Q/K token weights'},
        'research_observation': 'F1-F0 image contribution; F2-F1 attention contribution, one split/seed only',
        'competition_observation': 'Feature availability matched to old 42-feature controls; optimizer, model and negative sample differ',
        'scope': 'Previously exposed outer comparison; no automatic promotion, candidate expansion or final submission'}
    atomic_json(out / 'analysis/comparison.json', result); return result


def run_stages(root, out, config, state, log, device=None):
    device = torch.device('cuda:0') if device is None else device
    n0, prepared, parent = check_parents(root, config, log)
    ref = out / 'analysis/reference'; ref.mkdir(exist_ok=True)
    for name in ['results.json', 'run.json', 'parent.json', 'training_log.json', 'candidate_diagnostics.json',
                 'candidate_inner.npz', 'candidate_outer.npz', 'users.npz', 'training_signal.npz',
                 'outer_n0.npz', 'baseline_hgb.npz', 'baseline_lambdarank.npz', 'split_rows.npz',
                 'input_manifest.json', 'split_contract.json']:
        src, dest = n0 / 'analysis' / name, ref / name
        if dest.exists(): require(sha(src) == sha(dest), 'Copied reference changed')
        else: shutil.copyfile(src, dest)
    for artifact_parent, label in [(n0, 'N0'), (prepared, 'prepared')]:
        shutil.copyfile(artifact_parent / 'artifact_manifest.json', ref / f'{label}_artifact_manifest.json')
    atomic_json(out / 'analysis/parent_verification.json', {
        'N0': file_record(n0 / 'artifact_manifest.json', root),
        'prepared': file_record(prepared / 'artifact_manifest.json', root),
        'all_manifest_members_verified': True, 'regenerated_CF': False, 'retrained_N0': False})
    image_ref = out / 'analysis/reference_images'
    for arm in ['N1', 'N2']:
        dest = image_ref / arm; dest.mkdir(parents=True, exist_ok=True)
        for name in ['results.json', 'epoch_selection.json', 'scaler_development.json']:
            shutil.copyfile(parent / 'analysis' / arm / name, dest / name)
    atomic_json(out / 'analysis/image_parent.json', read(root / config['parent_lock']))
    state['stage'] = 'load_visual_cache'; log('loading_existing_visual_cache')
    folder = parent / 'cache/visual'
    bank = (torch.as_tensor(np.load(folder / 'tokens.npy', mmap_mode='c')).to(device),
            torch.as_tensor(np.load(folder / 'mask.npy'), device=device))
    state['stage'] = 'diagnostics'; log('starting_development_diagnostics')
    diagnose(root, out, prepared, parent, config, bank, log, device=device)
    state['stage'] = 'features42'; log('building_fitting_only_features42')
    extended = prepare(root, out, prepared, config, log)
    shutil.copyfile(extended / 'analysis/feature_contract.json', out / 'analysis/feature_contract.json')
    shutil.copyfile(extended / 'complete.json', out / 'analysis/features42_manifest.json')
    for arm in config['arms']:
        state['stage'] = arm
        train_arm(root, out, extended, config, bank, arm, log, device=device)
    del bank; gc.collect(); torch.cuda.empty_cache()
    state['stage'] = 'verify_comparison'; log('verifying_predictions')
    verify_outputs(root, out, config); result = comparison(out, config)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True); parser.add_argument('--resume', action='store_true')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    require(__debug__ and platform.system() == 'Linux', 'Run full pipeline only on the Ubuntu lab PC without -O')
    require(Path(sys.prefix).resolve() == (ROOT / '.venv-gpu').resolve(), 'Activate project .venv-gpu')
    require(torch.cuda.is_available(), 'CUDA unavailable')
    out = base.run_path(args.run_id); config = read(args.config)
    require(config['shape'][1] == config['items'] and config['arms'] == ['F0', 'F1', 'F2'], 'Unsupported experiment')
    import fcntl
    lock_dir = ROOT / '.cache/multimodal_images_execution'; lock_dir.mkdir(parents=True, exist_ok=True)
    lock = (lock_dir / 'active.lock').open('a')
    try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: raise ValueError('Another image pipeline is running; use status instead of launching a second copy')
    existing = out.exists()
    require(not existing or args.resume, 'Run exists; use --resume with the same ID')
    require(existing or not args.resume, 'Cannot resume an unknown run')
    if existing and read(out / 'analysis/state.json')['status'] == 'PASSED':
        previous = read(out / 'analysis/state.json')
        archive = ROOT.parent / f'return_{out.name}_attempt{previous["attempt"]:02d}_analysis.tar.gz'
        checksum = Path(str(archive) + '.sha256')
        if archive.is_file() and checksum.is_file() and sha(archive) == checksum.read_text().split()[0]:
            print(json.dumps({'status': 'ALREADY_PASSED', 'run_id': out.name, 'archive': str(archive)})); return 0
        # Computation finished but export was interrupted. Export again under a new
        # attempt, preserving the incomplete prior export and every model/cache.
        previous['attempt'] += 1
        previous['pid'] = os.getpid()
        previous['stage'] = 'exporting'
        atomic_json(out / 'analysis/state.json', previous)
        exported = export_attempt(ROOT, out, previous['attempt'])
        print(json.dumps({'status': 'PASSED', 'run_id': out.name, 'export_only': True, **exported})); return 0
    (out / 'analysis').mkdir(parents=True, exist_ok=True)
    state_path = out / 'analysis/state.json'
    previous = read(state_path) if state_path.exists() else None
    attempt = previous['attempt'] + 1 if previous else 1
    state = {'run_id': out.name, 'status': 'RUNNING', 'attempt': attempt, 'pid': os.getpid(), 'host': socket.gethostname(),
             'started_utc': datetime.now(timezone.utc).isoformat(), 'stage': 'validate_inputs', 'scope': 'image diagnostics and matched 42-feature controls'}
    atomic_json(state_path, state)
    def log(event, **values):
        stamp = datetime.now(timezone.utc).isoformat(); record = {'time_utc': stamp, 'attempt': attempt, 'event': event, **values}
        print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)
        with (out / 'analysis/events.jsonl').open('a', encoding='utf-8') as f: f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
        state.update(last_event=record, updated_utc=stamp); atomic_json(state_path, state)
    def terminate(sig, frame): raise KeyboardInterrupt('Stop requested; committed shards/epochs are resumable')
    signal.signal(signal.SIGTERM, terminate)
    monitor = base.Monitor(); error = None
    try:
        torch.set_num_threads(config['threads'])
        snapshot(ROOT, out, config, args.config.resolve(), existing)
        atomic_json(out / 'analysis' / f'environment_attempt{attempt:02d}.json', base.environment())
        with base.threadpool_limits(limits=config['threads']):
            result = run_stages(ROOT, out, config, state, log)
            state.update(status='PASSED', stage='complete', exit_code=0)
            log('PIPELINE_PASSED', comparison=result)
    except (Exception, KeyboardInterrupt):
        error = traceback.format_exc()
        (out / 'analysis' / f'error_attempt{attempt:02d}.txt').write_text(error, encoding='utf-8')
        state.update(status='FAILED', exit_code=2, resume_supported=True)
        log('pipeline_stopped', error=error.splitlines()[-1], resume_run=out.name)
        print(error, file=sys.stderr, flush=True)
    finally:
        atomic_json(out / 'analysis' / f'resources_attempt{attempt:02d}.json', monitor.close())
        state['ended_utc'] = datetime.now(timezone.utc).isoformat(); atomic_json(state_path, state)
        exported = export_attempt(ROOT, out, attempt)
        print(json.dumps({'status': state['status'], 'run_id': out.name, **exported}), flush=True)
    return 2 if error else 0


if __name__ == '__main__': raise SystemExit(main())
