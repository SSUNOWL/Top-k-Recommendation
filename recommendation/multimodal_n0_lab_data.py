"""Adopt a specifically reviewed lab audit; never regenerate or relax historical CF."""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np
from scipy import sparse

import run_multimodal_n0_v2 as runtime
from multimodal_n0_data_v2 import CF_NAMES, checked, dev_users, read, require, save, sha
from run_itemset_reranker import sample_candidates

POLICY = 'reviewed_lab_snapshot_uniform_samples_v1'
PRESERVED = ('arm', 'shape', 'dev_prefix', 'dev_count', 'model', 'training', 'threads',
             'input_lock', 'feature_comparison')


def validate_review(root, audit, config, review, log):
    require(config['reference_policy'] == POLICY, 'Unsupported reference policy')
    require(audit.name == review['audit_run'], 'This package is bound to the reviewed audit run')
    require(config['splits'] == [review['split']], 'Reviewed split differs')
    manifest = read(audit / 'artifact_manifest.json')
    require(manifest['files'] == review['artifacts'], 'Audit manifest differs from recovered evidence')
    runtime.verify_artifacts(audit)
    run = read(audit / 'analysis/run.json')
    require(run['status'] == 'AUDIT_COMPLETE_REVIEW_REQUIRED' and run['command'] == 'full_cf_audit'
            and run['exit_code'] == 0 and run['split'] == review['split'], 'Audit is not complete')
    prior = read(audit / 'analysis/config_snapshot.json')
    for key in PRESERVED:
        require(config[key] == prior[key], f'N0 design changed during adoption: {key}')
    for e in read(audit / 'analysis/source_manifest.json')['files']:
        checked(root / e['path'], e['sha256'])
    require(config['sampling'] == {'negative_sample_seed': 271828, 'negative_candidates_per_user': 64,
            'population': 'current frozen inner candidate pool', 'order': 'ascending user_id and item_id'},
            'Sampling contract changed')
    log('reviewed_audit_verified', run=audit.name, files=len(manifest['files']),
        policy=POLICY, regenerate_cf=False, historical_gate_pass_claim=False)
    return read(audit / 'analysis/audit_summary.json')


def build_samples(cache, analysis, config, log):
    """Replay the original uniform rule on the current population, including every positive."""
    n, ni = config['shape']
    users = runtime.load_arrays(analysis / 'users.npz')
    train, dev = dev_users(n, config['dev_count'], config['dev_prefix'])
    require(np.array_equal(users['train_users'], train) and np.array_equal(users['dev_users'], dev),
            'Reviewed user partition differs from fixed rule')
    x, y = (sparse.load_npz(cache / f'inner_{part}.npz').tocsr() for part in ['fit', 'val'])
    require(x.shape == y.shape == (n, ni) and x.multiply(y).nnz == 0, 'History/target overlap or shape')
    diag = runtime.load_arrays(analysis / 'candidate_inner.npz')
    require(np.array_equal(diag['truth_count'], np.diff(y.indptr)), 'Truth count differs')
    lengths = np.minimum(config['sampling']['negative_candidates_per_user'],
                         diag['candidate_count'] - diag['candidate_hits']) + diag['candidate_hits']
    offsets = np.r_[0, np.cumsum(lengths)].astype(np.int64)
    size = int(offsets[-1])
    samples = {'items': np.empty(size, np.int32), 'features': np.empty((size, len(CF_NAMES)), np.float32),
               'labels': np.empty(size, bool), 'weights': np.empty(size, np.float32), 'offsets': offsets}
    positives, mass = np.zeros(n, np.int32), np.zeros(n, np.float64)
    positive_items = {key: np.zeros(ni, np.int64) for key in ['all', 'gradient', 'dev']}
    dev_mask = np.zeros(n, bool); dev_mask[dev] = True
    manifest = read(cache / 'inner/manifest.json')
    require(manifest['features'] == CF_NAMES, 'Candidate feature order changed')
    rng = np.random.default_rng(config['sampling']['negative_sample_seed'])
    visited, started, last = 0, time.perf_counter(), time.perf_counter()
    for entry in manifest['blocks']:
        path = cache / 'inner' / entry['file']
        require(path.resolve().is_relative_to((cache / 'inner').resolve()), 'Candidate path escapes cache')
        checked(path, entry['sha256'])
        z = runtime.load_arrays(path)
        lo = int(z['first_user']); count = len(z['offsets']) - 1
        require(lo == visited == entry['first_user'] and count == entry['users'] and lo + count <= n,
                'Candidate block coverage differs')
        off = z['offsets']; ids, features = z['items'], z['features']
        require(off[0] == 0 and off[-1] == len(ids) and np.all(np.diff(off) >= 20), 'Invalid offsets')
        require(features.shape == (len(ids), len(CF_NAMES)) and features.dtype == np.float32
                and np.isfinite(features).all(), 'Invalid CF array')
        require(ids.dtype.kind in 'iu' and np.all((ids >= 0) & (ids < ni)), 'Invalid candidate item IDs')
        for local in range(count):
            u = lo + local; sl = slice(off[local], off[local + 1]); pool = ids[sl]
            require(np.all(np.diff(pool) > 0), 'Candidates must be unique and sorted')
            require(not np.isin(pool, x.indices[x.indptr[u]:x.indptr[u + 1]]).any(), 'Observed item in candidates')
            target = np.isin(pool, y.indices[y.indptr[u]:y.indptr[u + 1]])
            require(len(pool) == diag['candidate_count'][u] and target.sum() == diag['candidate_hits'][u],
                    'Frozen candidate diagnostics differ')
            selected, weight = sample_candidates(target, config['sampling']['negative_candidates_per_user'], rng)
            dest = slice(offsets[u], offsets[u + 1])
            require(len(selected) == lengths[u], 'Sample count differs')
            samples['items'][dest] = pool[selected]
            samples['features'][dest] = features[sl][selected]
            samples['labels'][dest] = target[selected]
            samples['weights'][dest] = weight
            positives[u], mass[u] = target.sum(), weight.sum(dtype=np.float64)
            require(np.isclose(mass[u], len(pool), rtol=1e-7), 'Uniform sampling weight mass differs')
            pos_ids = pool[target]
            np.add.at(positive_items['all'], pos_ids, 1)
            np.add.at(positive_items['dev' if dev_mask[u] else 'gradient'], pos_ids, 1)
        visited += count
        if time.perf_counter() - last > 15 or visited == n:
            log('sample_progress', users=visited, total=n, seconds=round(time.perf_counter() - started, 2))
            last = time.perf_counter()
    require(visited == n, 'Incomplete candidate cache')
    # Uncompressed local cache avoids compressing 2.3 million rows before GPU training.
    np.savez(cache / 'samples.npz', **samples)
    np.savez_compressed(analysis / 'training_signal.npz', user_ids=np.arange(n, dtype=np.int32),
        sample_count=lengths, positive_count=positives, weight_sum=mass,
        **{f'positive_items_{key}': value for key, value in positive_items.items()})
    signal = {key: {'users': len(group), 'positive_pairs': int(positives[group].sum()),
        'zero_positive_users': int((positives[group] == 0).sum()), 'sample_rows': int(lengths[group].sum()),
        'weight_sum': float(mass[group].sum()), 'items_with_no_positive': int((positive_items[key] == 0).sum())}
        for key, group in [('all', np.arange(n)), ('gradient', train), ('dev', dev)]}
    require(signal['gradient']['positive_pairs'] > 0 and signal['dev']['positive_pairs'] > 0,
            'No positive supervision in gradient or dev group')
    return signal


def adopt(root, out, audit, config, review, log):
    summary = validate_review(root, audit, config, review, log)
    analysis, cache = out / 'analysis', out / 'cache'
    cache.mkdir()
    # Independent copies preserve the original audit even if future code changes a prepared cache.
    entries = [e for e in review['artifacts'] if e['path'].startswith('cache/')]
    for e in entries:
        dest = out / e['path']; dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(audit / e['path'], dest)
    log('reviewed_cache_copied', files=len(entries), bytes=sum(e['bytes'] for e in entries), regenerate_cf=False)
    for name in ['users.npz', 'split_rows.npz', 'split_contract.json', 'candidate_inner.npz', 'candidate_outer.npz']:
        shutil.copyfile(audit / 'analysis' / name, analysis / name)
    shutil.copyfile(audit / 'analysis/audit_summary.json', analysis / 'historical_comparison.json')
    baseline = {}
    for arm in ['hgb', 'lambdarank']:
        shutil.copyfile(audit / 'analysis' / f'baseline_{arm}_current.npz', analysis / f'baseline_{arm}.npz')
        baseline[arm] = {'metrics': summary['baselines'][arm]['current_metrics'],
            'reference': 'reviewed current-lab predictions on frozen candidates',
            'saved_top20_equal': False, 'historical_top20_equal': summary['baselines'][arm]['old_top20_exactly_reproduced']}
    save(analysis / 'baseline_reproduction.json', baseline)
    signal = build_samples(cache, analysis, config, log)
    save(analysis / 'candidate_diagnostics.json', {'split': review['split'], 'stages': summary['stages'],
        'training_signal': signal, 'reference_policy': POLICY,
        'candidate_identity_limit': 'Current full candidates are frozen by hash; historical full IDs were not saved.'})
    save(analysis / 'reference_adoption.json', {'policy': POLICY, 'audit_run': audit.name,
        'recovered_archive_sha256': review['recovered_archive_sha256'],
        'audit_manifest_sha256': sha(audit / 'artifact_manifest.json'),
        'historical_audit_status_unchanged': True, 'historical_strict_p0_pass_claim': False,
        'current_cache_regenerated': False, 'sample_policy': config['sampling'],
        'reason': 'Full audit reviewed: continuous CF within original tolerance; all historical sampled IDs and positives retained; '
                  '74 adjacent EASE rank changes, three candidate count changes, identical per-user control hits. '
                  'Freeze the current lab population and replay uniform sampling instead of requiring historical rank equality.',
        'comparison': 'Use these frozen current candidates, features and samples for subsequent N1/N2.'})
    log('prepare_complete', reference_policy=POLICY, signal=signal, next_step='N0 CUDA training')
    return signal
