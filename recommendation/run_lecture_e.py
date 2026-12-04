"""Lecture-plan stage E: candidate policy by feature set grid on the existing LambdaRank.

Order of work, each unit committed and resumable: pools for both stages, training rows, one
booster per grid cell, then one streaming evaluation pass per policy. The old pool runs first and
acts as a gate: its recomputed 42 features must match the frozen pipeline and the historical
booster must reproduce the stored Top-20 exactly before any new policy is trusted.
"""
from __future__ import annotations

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import gc
import json
import platform
import re
import shutil
import signal
import socket
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

import run_multimodal_n0_v2 as base
from multimodal_n0_data_v2 import checked, read, require, sha
from multimodal_images_common import atomic_json, export_attempt, file_record, verify_record
from lab_schedule import ScheduleGate
from lecture_r1_data import load_inputs
from lecture_r1_features import image_bank, text_bank
from lecture_e_features import build_training, feature_names
from lecture_e_pools import build_stage, load_retriever
from lecture_e_train import evaluate_policy, historical_booster, load_baseline, train_arm

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs/lecture_e_20261202_v1.json'
NEW_FILES = ['recommendation/' + name for name in [
    'lecture_e_pools.py', 'lecture_e_features.py', 'lecture_e_train.py', 'run_lecture_e.py',
    'launch_lecture_e.py', 'lecture_e_status.py', 'test_lecture_e.py']]
INTERRUPTED = 3


class Interrupted(Exception):
    """Raised on SIGTERM/SIGINT so the committed state is written before exiting."""


def run_path(run_id):
    require(bool(re.fullmatch(r'lecture_e_[a-zA-Z0-9_\-]{1,120}', run_id)),
            'Run ID must start lecture_e_ and contain only letters, digits, _ or -')
    return ROOT / 'experiments' / run_id


def check_parents(root, config, log):
    lock = read(root / config['parent_lock'])
    for key in ['retriever_run', 'prepared_run', 'diagnostics_run']:
        require(lock[key] == config[key], f'Parent lock disagrees with the config: {key}')
    for row in lock['project_inputs']:
        checked(root / row['path'], row['sha256'])
    for row in read(root / config['project_lock'])['files']:
        verify_record(root, row)
    retriever = root / 'experiments' / config['retriever_run']
    prepared = root / 'experiments' / config['prepared_run']
    diagnostics = root / 'experiments' / config['diagnostics_run']
    for row in lock['retriever_analysis']:
        verify_record(retriever, row)
    for row in lock['diagnostics_analysis']:
        verify_record(diagnostics, row)
    log('parents_verified', retriever_run=retriever.name, prepared_run=prepared.name,
        diagnostics_run=diagnostics.name, retrain_retriever=False, reencode_images=False)
    return retriever, prepared, diagnostics


def snapshot(root, out, config, config_path, resume):
    target = out / 'analysis/source_manifest.json'
    if resume and target.exists():
        require(read(out / 'analysis/config_snapshot.json') == config, 'Config changed; start a new run id')
        for row in read(target)['files']:
            verify_record(root, row)
        return
    files = set(NEW_FILES + [config_path.relative_to(root).as_posix(), config['project_lock'],
                             config['parent_lock']])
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


def features_for(root, out, config, retriever_run, gate, log):
    """The same frozen banks the retriever was trained on, reloaded by hash."""
    text, text_mask, text_info = text_bank(root, config)
    parent = read(retriever_run / 'analysis/feature_contract.json')
    require(parent['text']['sha256'] == text_info['sha256'], 'Text bank differs from the retriever run')
    siglip = retriever_run / 'cache/siglip'
    for name in ['features.npy', 'mask.npy']:
        require((siglip / name).is_file(), f'Retriever image cache is missing {name}')
    require(sha(siglip / 'features.npy') == parent['signature']['image_features_sha256'],
            'Image bank differs from the retriever run')
    from lecture_r1_features import load_bank
    image, image_mask = load_bank(siglip, config['items'])
    atomic_json(out / 'analysis/feature_contract.json', {
        'text': text_info, 'image': {'source': str(siglip.relative_to(root)), 'dimension': int(image.shape[1]),
                                     'features_sha256': parent['signature']['image_features_sha256'],
                                     'items_with_image': int(image_mask.sum())},
        'reused_from': retriever_run.name, 'recomputed': False,
        'ranking_features': feature_names(), 'baseline_width': 42})
    log('features_ready', text_dimension=int(text.shape[1]), image_dimension=int(image.shape[1]))
    return {'text': (text, text_mask), 'image': (image, image_mask)}


def gate_old_pool(out, config, results, log):
    """The historical booster on the old pool must reproduce the stored Top-20 exactly."""
    arm = config['historical']['gate_arm']
    record = results['old']['arms'][arm]
    expected = read(out / 'analysis/baseline_reference.json')
    same = record['decomposition']['identical_top20_users'] == config['shape'][0]
    atomic_json(out / 'analysis/old_pool_gate.json', {
        'arm': arm, 'stored_hits': expected['hits'], 'reproduced_hits': record['metrics']['hits'],
        'identical_top20_users': record['decomposition']['identical_top20_users'],
        'users': config['shape'][0], 'top20_identical_for_every_user': bool(same),
        'official_recall20': record['metrics']['official_recall20'],
        'stored_official_recall20': expected['official_recall20']})
    require(record['metrics']['hits'] == expected['hits'] and same,
            'Applying the historical booster to the old pool did not reproduce the stored Top-20')
    log('old_pool_gate_passed', hits=record['metrics']['hits'], users=config['shape'][0])


def summarise(out, config, results, baseline):
    grid = {}
    for policy, payload in results.items():
        for arm, record in payload['arms'].items():
            grid[arm] = {'policy': policy, 'feature_set': record['feature_set'], 'source': record['booster'],
                         'label': config['arms'][arm].get('label'),
                         'hits': record['metrics']['hits'],
                         'official_recall20': record['metrics']['official_recall20'],
                         'mean_candidates': record['candidate_pool']['mean_candidates'],
                         'candidate_oracle20': record['candidate_pool']['candidate_oracle20'],
                         'conversion_of_pool_truths': record['candidate_pool']['conversion_of_pool_truths'],
                         **{key: record['decomposition'][key] for key in
                            ['delta_hits', 'truths_gained_vs_baseline', 'truths_lost_vs_baseline',
                             'hits_on_items_outside_the_old_pool', 'users_better', 'users_worse']}}
    best = max(grid, key=lambda arm: grid[arm]['hits'])
    summary = {'split': config['split'], 'baseline': {'name': config['historical']['name'],
                                                      'hits': int(baseline['hits'].sum())},
               'grid': grid, 'best_arm': best, 'best_minus_baseline': grid[best]['delta_hits'],
               'reading': [
                   'candidate effect: compare the f42 cell of a new policy against old_f42',
                   'feature effect: compare f54 against f42 inside one policy',
                   'the historical cells reuse the stored booster without retraining, so they isolate '
                   'the candidate change from any refit',
                   'conversion_of_pool_truths is hits divided by the truths the pool contains; a larger '
                   'pool is only worth it if this does not fall faster than the pool grows'],
               'limits': ['one split and one training seed; the outer holdout was already exposed',
                          'no bootstrap interval is computed here; per-user arrays are returned for that',
                          'no submission file and no model promotion follows from this run']}
    atomic_json(out / 'analysis/comparison.json', summary)
    return summary


def run_stages(root, out, config, state, log, gate, device=None):
    device = torch.device('cuda:0') if device is None else device
    retriever_run, prepared, diagnostics = check_parents(root, config, log)
    state['stage'] = 'inputs'
    inputs = load_inputs(root, out, config, log)
    state['stage'] = 'features'
    banks = features_for(root, out, config, retriever_run, gate, log)
    baseline = load_baseline(root, config, config['diagnostics_run'])
    truth = inputs['matrices']['outer_val']
    denominator = int(np.minimum(20, np.diff(truth.indptr)).sum())
    atomic_json(out / 'analysis/baseline_reference.json', {
        'name': config['historical']['name'], 'hits': int(baseline['hits'].sum()),
        'official_denominator': denominator,
        'official_recall20': float(baseline['hits'].sum() / denominator),
        'source': f'experiments/{config["diagnostics_run"]}/analysis/baseline_lambdarank.npz'})
    retriever = load_retriever(root, config, retriever_run, banks, device)
    reference = base.load_arrays(diagnostics / 'analysis/candidate_outer.npz')
    inner_reference = base.load_arrays(diagnostics / 'analysis/candidate_inner.npz')
    pools = {}
    for stage, diag in [('inner', inner_reference), ('outer', reference)]:
        state['stage'] = f'pools_{stage}'
        pools[stage] = build_stage(root, out, config, inputs, stage, prepared, diag, retriever, log, gate, device)
    del retriever
    gc.collect()
    torch.cuda.empty_cache()
    booster = historical_booster(root, config, config['threads'])
    results = {}
    for policy in config['policies']['arms']:
        state['stage'] = f'training_rows_{policy}'
        verify_frozen = policy == config['policies']['frozen_policy']
        training = build_training(root, out, config, inputs, policy, pools['inner'][policy], banks, log,
                                  gate, verify_frozen)
        boosters = {}
        for arm, spec in config['arms'].items():
            if spec['policy'] != policy:
                continue
            if spec['source'] == 'historical':
                boosters[arm] = booster
                continue
            state['stage'] = f'train_{arm}'
            folder = train_arm(root, out, config, policy, spec['feature_set'], training, log, gate)
            from lgbm_ranker_training import load_booster
            stored = read(folder / 'booster.json')
            require(sha(folder / 'booster.txt') == stored['sha256'], 'Trained booster changed')
            boosters[arm] = load_booster(folder / 'booster.txt', config['threads'])
        state['stage'] = f'evaluate_{policy}'
        results[policy] = evaluate_policy(root, out, config, inputs, policy, pools['outer'][policy], banks,
                                          boosters, baseline, log, gate, verify_frozen)
        if policy == config['policies']['frozen_policy']:
            gate_old_pool(out, config, results, log)
        del boosters
        gc.collect()
    state['stage'] = 'summarise'
    summary = summarise(out, config, results, baseline)
    atomic_json(out / 'analysis/schedule_report.json', gate.report())
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--allow-non-linux', action='store_true')
    args = parser.parse_args()
    require(__debug__, 'Run without -O so every contract check stays active')
    if not args.allow_non_linux:
        require(platform.system() == 'Linux', 'Run the full pipeline on the Ubuntu lab PC')
        require(Path(sys.prefix).resolve() == (ROOT / '.venv-gpu').resolve(), 'Activate project .venv-gpu')
        require(torch.cuda.is_available(), 'CUDA unavailable')
    out = run_path(args.run_id)
    config = read(args.config)
    require(set(config['policies']['arms']) == set(config['policies']['definitions']), 'Policy list mismatch')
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
             'scope': 'candidate policy by feature set grid on the existing LambdaRank'}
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
        raise Interrupted(f'signal {signum}: committed units are resumable')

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
            summary = run_stages(ROOT, out, config, state, log, gate,
                                 device=torch.device('cuda:0') if torch.cuda.is_available()
                                 else torch.device('cpu'))
        state.update(status='PASSED', stage='complete', exit_code=0)
        log('PIPELINE_PASSED', best_arm=summary['best_arm'],
            best_minus_baseline=summary['best_minus_baseline'],
            recall20={arm: row['official_recall20'] for arm, row in summary['grid'].items()})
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
                              'resume': f'python recommendation/launch_lecture_e.py --resume {out.name}'}),
                  flush=True)
        if lock_handle is not None:
            lock_handle.close()
    return INTERRUPTED if interrupted else (2 if error else 0)


if __name__ == '__main__':
    raise SystemExit(main())
