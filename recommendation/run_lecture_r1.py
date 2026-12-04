"""Lecture-plan package R1: SigLIP 2 features, R0-R3 BPR arms, full-catalogue retrieval study.

Built for unattended multi-hour runs. Every stage commits a marker, every arm commits each
epoch, and the process can be stopped at any moment: restarting with the same run id resumes
from the last committed unit instead of recomputing finished work.
"""
from __future__ import annotations

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import gc
import json
import platform
import re
import signal
import socket
import shutil
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

import run_multimodal_n0_v2 as base
from multimodal_n0_data_v2 import checked, read, require, sha
from multimodal_images_common import atomic_json, export_attempt, file_record, verify_record
from lab_schedule import ScheduleGate, free_intervals
from lecture_r1_data import load_inputs
from lecture_r1_features import image_bank, text_bank
from lecture_r1_train import load_arm_model, train_arm
from lecture_r1_retrieval import study

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs/lecture_r1_20261202_v1.json'
NEW_FILES = ['recommendation/' + name for name in [
    'lab_schedule.py', 'lecture_r1_data.py', 'lecture_r1_features.py', 'lecture_r1_model.py',
    'lecture_r1_train.py', 'lecture_r1_retrieval.py', 'run_lecture_r1.py', 'launch_lecture_r1.py',
    'lecture_r1_status.py', 'test_lecture_r1.py']]
INTERRUPTED = 3


class Interrupted(Exception):
    """Raised on SIGTERM/SIGINT so the committed state is written before exiting."""


def run_path(run_id):
    require(bool(re.fullmatch(r'lecture_r1_[a-zA-Z0-9_\-]{1,120}', run_id)),
            'Run ID must start lecture_r1_ and contain only letters, digits, _ or -')
    return ROOT / 'experiments' / run_id


def check_parents(root, config, log):
    """Parent artefacts and project inputs are verified by hash before any GPU work."""
    lock = read(root / config['parent_lock'])
    require(lock['image_run'] == config['image_run'] and lock['prepared_run'] == config['prepared_run']
            and lock['diagnostics_run'] == config['diagnostics_run'], 'Parent lock does not match the config')
    for row in lock['project_inputs']:
        checked(root / row['path'], row['sha256'])
    image = root / 'experiments' / config['image_run']
    prepared = root / 'experiments' / config['prepared_run']
    diagnostics = root / 'experiments' / config['diagnostics_run']
    for row in lock['image_analysis']:
        verify_record(image, row)
    for row in lock['prepared_analysis']:
        verify_record(diagnostics, row)
    for row in read(root / config['project_lock'])['files']:
        verify_record(root, row)
    log('parents_verified', image_run=image.name, prepared_run=prepared.name,
        diagnostics_run=diagnostics.name, reencode_images=False, regenerate_candidates=False)
    return image, prepared, diagnostics


def snapshot(root, out, config, config_path, resume):
    target = out / 'analysis/source_manifest.json'
    if resume and target.exists():
        require(read(out / 'analysis/config_snapshot.json') == config, 'Config changed; start a new run id')
        for row in read(target)['files']:
            verify_record(root, row)
        return
    files = set(NEW_FILES + [config_path.relative_to(root).as_posix(), config['project_lock'], config['parent_lock']])
    files.update(row['path'] for row in read(root / config['project_lock'])['files'])
    entries = []
    for relative in sorted(files):
        source = root / relative
        destination = out / 'analysis/source_snapshot' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        entries.append(file_record(source, root))
    atomic_json(target, {'files': entries})
    atomic_json(out / 'analysis/config_snapshot.json', config)


def features_for(root, out, config, image_parent, gate, log):
    text, text_mask, text_info = text_bank(root, config)
    image, image_mask, image_info = image_bank(root, out, config, image_parent, gate, log)
    selected = image_info[config['features']['image_arm']]
    signature = {'text': text_info['sha256'], 'text_dimension': int(text.shape[1]),
                 'image_arm': config['features']['image_arm'], 'image_dimension': int(image.shape[1]),
                 'image_features_sha256': selected['features_sha256'],
                 'items_with_image': selected['items_with_image']}
    atomic_json(out / 'analysis/feature_contract.json', {
        'text': text_info, 'image': image_info, 'signature': signature,
        'normalization': config['features']['normalization'],
        'items_without_image': int((~image_mask).sum()), 'items_without_text': int((~text_mask).sum()),
        'spaces_kept_separate': True, 'frozen': True})
    log('features_ready', text_dimension=int(text.shape[1]), image_dimension=int(image.shape[1]),
        items_without_image=int((~image_mask).sum()))
    return {'text': (text, text_mask), 'image': (image, image_mask), 'signature': signature}


def verify_predictions(out, config, inputs):
    """Recompute the official numbers from the stored per-user Top20 arrays."""
    from multimodal_n0_data_v2 import prediction_record
    matrices = inputs['matrices']
    checks = {}
    for arm in config['arms']:
        folder = out / 'analysis' / arm
        results = read(folder / 'results.json')
        development = []
        for path in sorted(folder.glob('*.npz')):
            stage = 'inner' if path.name.startswith('dev_epoch_') else 'outer'
            require(path.name.startswith('dev_epoch_') or path.name == 'outer.npz', 'Unexpected prediction file')
            values = base.load_arrays(path)
            expected = inputs['dev_users'] if stage == 'inner' else np.arange(inputs['users'])
            require(np.array_equal(values['user_ids'], expected.astype(np.int32)), 'Prediction users differ')
            history, truth = matrices[f'{stage}_fit'], matrices[f'{stage}_val']
            sizes = np.full(inputs['users'], inputs['items'], np.int32) - np.diff(history.indptr).astype(np.int32)
            reachable = np.diff(truth.indptr).astype(np.int32)
            arrays, metric = prediction_record(values['top20'], values['scores'], values['user_ids'],
                                               history, truth, sizes, reachable)
            for key in ['hits', 'truth_count', 'candidate_count', 'candidate_hits']:
                require(np.array_equal(arrays[key], values[key]), f'Stored metric differs: {arm}/{path.name}/{key}')
            require(np.isfinite(values['scores']).all(), 'Nonfinite stored scores')
            checks[f'{arm}/{path.name}'] = metric
            if stage == 'inner':
                development.append((int(path.stem[-2:]), metric['hits']))
        selected = max(development, key=lambda row: (row[1], -row[0]))[0]
        require(selected == results['selected_epoch'], 'Selected epoch differs from the stored development curve')
        final = checks[f'{arm}/outer.npz']
        require(final['hits'] == results['metrics']['hits']
                and final['official_recall20'] == results['metrics']['official_recall20'],
                'Recomputed outer metric differs')
    atomic_json(out / 'analysis/prediction_verification.json', checks)
    return checks


def comparison(out, config, reference):
    rows = {arm: read(out / 'analysis' / arm / 'results.json')['metrics'] for arm in config['arms']}
    baselines = {name: {'hits': value['hits'], 'official_recall20': value['official_recall20']}
                 for name, value in reference['baselines'].items()}
    pairs = {}
    for left, right in [('R1', 'R0'), ('R2', 'R0'), ('R3', 'R1'), ('R3', 'R2'), ('R3', 'R0')]:
        if left in rows and right in rows:
            pairs[f'{left}_minus_{right}'] = {
                'hits': rows[left]['hits'] - rows[right]['hits'],
                'official_recall20': rows[left]['official_recall20'] - rows[right]['official_recall20']}
    best = max(rows, key=lambda arm: rows[arm]['hits'])
    against = {name: {'hits': rows[best]['hits'] - value['hits'],
                      'official_recall20': rows[best]['official_recall20'] - value['official_recall20']}
               for name, value in baselines.items()}
    result = {'split': config['split'], 'arms': rows, 'arm_descriptions': config['arm_descriptions'],
              'differences': pairs, 'image_increment': {'R2_minus_R0': pairs.get('R2_minus_R0'),
                                                        'R3_minus_R1': pairs.get('R3_minus_R1')},
              'previous_models': baselines, 'best_new_arm': best, 'best_new_arm_minus_previous': against,
              'comparison_limits': [
                  'these arms retrieve over the whole catalogue while the previous rerankers scored a '
                  'fixed small candidate pool, so a difference is not an image effect by itself',
                  'training objective, sample size and feature set all changed at once',
                  'one split and one training seed; the outer holdout was already exposed',
                  'no bootstrap interval is computed here; the per-user arrays are returned for that'],
              'promotion': 'none; no submission file or model replacement follows from this package'}
    atomic_json(out / 'analysis/comparison.json', result)
    return result


def run_stages(root, out, config, state, log, gate, device=None):
    device = torch.device('cuda:0') if device is None else device
    image_parent, prepared, diagnostics_parent = check_parents(root, config, log)
    state['stage'] = 'inputs'
    inputs = load_inputs(root, out, config, log)
    state['stage'] = 'features'
    features = features_for(root, out, config, image_parent, gate, log)
    reference = read(root / config['parent_lock'])['reference']
    results = {}
    for arm in config['arms']:
        state['stage'] = f'train_{arm}'
        results[arm] = train_arm(root, out, inputs, config, features, arm, gate, log, device=device)
    state['stage'] = 'retrieval_study'
    diagnostics = base.load_arrays(diagnostics_parent / 'analysis/candidate_outer.npz')
    models = {arm: load_arm_model(out, inputs, config, features, arm, 'outer_final', device)
              for arm in config['arms']}
    retrieval = study(root, out, inputs, config, features, models, prepared, diagnostics, gate, log, device)
    del models
    gc.collect()
    torch.cuda.empty_cache()
    state['stage'] = 'verify'
    verify_predictions(out, config, inputs)
    summary = comparison(out, config, reference)
    atomic_json(out / 'analysis/schedule_report.json', {**gate.report(), 'free_intervals': free_intervals(gate)})
    return {'comparison': summary, 'retrieval': {'baseline': retrieval['baseline'],
                                                 'content_only': {k: {'candidate_coverage': v['candidate_coverage'],
                                                                      'truths_gained': v.get('truths_gained')}
                                                                  for k, v in retrieval['content_only'].items()}}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--allow-non-linux', action='store_true',
                        help='development only; the full pipeline is meant for the Ubuntu lab PC')
    args = parser.parse_args()
    require(__debug__, 'Run without -O so every contract check stays active')
    if not args.allow_non_linux:
        require(platform.system() == 'Linux', 'Run the full pipeline on the Ubuntu lab PC')
        require(Path(sys.prefix).resolve() == (ROOT / '.venv-gpu').resolve(), 'Activate project .venv-gpu')
        require(torch.cuda.is_available(), 'CUDA unavailable')
    out = run_path(args.run_id)
    config = read(args.config)
    require(config['arms'] == ['R0', 'R1', 'R2', 'R3'], 'Unsupported arm list')
    require(config['shape'][1] == config['items'], 'Config item count disagrees with the matrix shape')
    lock_handle = None
    if platform.system() == 'Linux':
        import fcntl
        lock_dir = ROOT / '.cache/multimodal_images_execution'
        lock_dir.mkdir(parents=True, exist_ok=True)
        lock_handle = (lock_dir / 'active.lock').open('a')
        try:
            fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('Another GPU pipeline is running; check status instead of starting a second copy')
    existing = out.exists()
    require(not existing or args.resume, 'Run exists; use --resume with the same ID')
    require(existing or not args.resume, 'Cannot resume an unknown run')
    state_path = out / 'analysis/state.json'
    if existing and state_path.exists() and read(state_path)['status'] == 'PASSED':
        previous = read(state_path)
        archive = ROOT.parent / f'return_{out.name}_attempt{previous["attempt"]:02d}_analysis.tar.gz'
        checksum = Path(str(archive) + '.sha256')
        if archive.is_file() and checksum.is_file() and sha(archive) == checksum.read_text().split()[0]:
            print(json.dumps({'status': 'ALREADY_PASSED', 'run_id': out.name, 'archive': str(archive)}))
            return 0
        previous.update(attempt=previous['attempt'] + 1, pid=os.getpid(), stage='exporting')
        atomic_json(state_path, previous)
        exported = export_attempt(ROOT, out, previous['attempt'])
        print(json.dumps({'status': 'PASSED', 'run_id': out.name, 'export_only': True, **exported}))
        return 0
    (out / 'analysis').mkdir(parents=True, exist_ok=True)
    previous = read(state_path) if state_path.exists() else None
    attempt = previous['attempt'] + 1 if previous else 1
    state = {'run_id': out.name, 'status': 'RUNNING', 'attempt': attempt, 'pid': os.getpid(),
             'host': socket.gethostname(), 'started_utc': datetime.now(timezone.utc).isoformat(),
             'stage': 'validate_inputs', 'resume_supported': True,
             'scope': 'SigLIP 2 features, R0-R3 BPR arms, full catalogue retrieval study'}
    atomic_json(state_path, state)

    def log(event, **values):
        stamp = datetime.now(timezone.utc).isoformat()
        record = {'time_utc': stamp, 'attempt': attempt, 'event': event, **values}
        print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)
        with (out / 'analysis/events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
        state.update(last_event=record, updated_utc=stamp)
        atomic_json(state_path, state)

    def on_pause(value):
        state['paused'] = value
        state['status'] = 'PAUSED_SCHEDULE' if value else 'RUNNING'
        atomic_json(state_path, state)

    def terminate(signum, frame):
        raise Interrupted(f'signal {signum}: committed epochs and shards are resumable')

    for number in [signal.SIGTERM, signal.SIGINT]:
        signal.signal(number, terminate)
    gate = ScheduleGate(config['schedule'], log=log, on_state=on_pause)
    monitor = base.Monitor()
    error, interrupted = None, False
    try:
        torch.set_num_threads(config['threads'])
        snapshot(ROOT, out, config, args.config.resolve(), existing)
        atomic_json(out / 'analysis' / f'environment_attempt{attempt:02d}.json',
                    {**base.environment(), 'schedule': gate.report()})
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=config['threads']):
            result = run_stages(ROOT, out, config, state, log, gate,
                                device=torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu'))
        state.update(status='PASSED', stage='complete', exit_code=0)
        log('PIPELINE_PASSED', **result)
    except Interrupted as stop:
        interrupted = True
        state.update(status='INTERRUPTED', exit_code=INTERRUPTED, resume_supported=True)
        log('pipeline_interrupted', reason=str(stop), resume_run=out.name)
    except (Exception, KeyboardInterrupt):
        error = traceback.format_exc()
        (out / 'analysis' / f'error_attempt{attempt:02d}.txt').write_text(error, encoding='utf-8')
        state.update(status='FAILED', exit_code=2, resume_supported=True)
        log('pipeline_stopped', error=error.splitlines()[-1], resume_run=out.name)
        print(error, file=sys.stderr, flush=True)
    finally:
        atomic_json(out / 'analysis' / f'resources_attempt{attempt:02d}.json',
                    {**monitor.close(), 'schedule_paused_seconds': round(gate.paused_seconds, 1)})
        state['ended_utc'] = datetime.now(timezone.utc).isoformat()
        atomic_json(state_path, state)
        if not error and not interrupted:
            exported = export_attempt(ROOT, out, attempt)
            print(json.dumps({'status': state['status'], 'run_id': out.name, **exported}), flush=True)
        else:
            print(json.dumps({'status': state['status'], 'run_id': out.name,
                              'resume': f'python recommendation/launch_lecture_r1.py --resume {out.name}'}), flush=True)
        if lock_handle is not None:
            lock_handle.close()
    return INTERRUPTED if interrupted else (2 if error else 0)


if __name__ == '__main__':
    raise SystemExit(main())
