"""Read-only verification of returned predictions against local original train/split.

No model execution, encoding, training or changes to returned evidence.
"""
from pathlib import Path
import hashlib
import json
from datetime import datetime
from collections import Counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
NAME = 'multimodal_42_seed42_20261126T121949Z_183663_attempt01'
R = ROOT / 'lab_results' / NAME


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def arrays(p):
    with np.load(p, allow_pickle=False) as z: return {k: z[k] for k in z.files}


def checked(base, row):
    p = (base / row['path']).resolve()
    assert p.is_relative_to(base.resolve()) and p.stat().st_size == row['bytes']
    assert sha(p) == row['sha256'], row['path']


def main():
    arc = ROOT / 'transfer_lab_updates/multimodal_42_20261126_v1' / ('return_' + NAME + '_analysis.tar.gz')
    assert sha(arc) == Path(str(arc) + '.sha256').read_text().split()[0]
    manifest = read(R / 'artifact_manifest.json')['files']
    for row in manifest: checked(R, row)
    assert {p.relative_to(R).as_posix() for p in R.rglob('*') if p.is_file()} == {r['path'] for r in manifest} | {'artifact_manifest.json'}
    sources = read(R / 'source_manifest.json')['files']
    for row in sources:
        checked(R / 'source_snapshot', row)
        checked(ROOT, row)
    for arm in ['F0', 'F1', 'F2']:
        for row in read(R / arm / 'complete.json')['files']: checked(R / arm, row)
    config = read(R / 'config_snapshot.json')
    lab_records = {row['path']: row for row in read(R / 'lab_artifacts.json')['files']}
    for arm in ['F0', 'F1', 'F2']:
        checkpoint = read(R / arm / 'checkpoint.json')
        assert lab_records[checkpoint['path']]['sha256'] == checkpoint['sha256']
    assert sha(R / 'features42_manifest.json') == lab_records['prepared42/complete.json']['sha256']
    assert sha(R / 'reference/N0_artifact_manifest.json') == config['n0_manifest_sha256']
    assert sha(R / 'reference/prepared_artifact_manifest.json') == config['prepared_manifest_sha256']
    prior = ROOT / 'lab_results/multimodal_n0_lab_seed42_20261125T130307Z_2430407'
    reference_matches = []
    for p in (R / 'reference').iterdir():
        if (prior / p.name).is_file():
            assert sha(p) == sha(prior / p.name), p.name
            reference_matches.append(p.name)
    inputs = read(R / 'reference/input_manifest.json')['files']
    raw_path = 'ssu-data-science-amazon-top-k-recommendation/train.csv'
    raw_entry = next(row for row in inputs if row['path'] == raw_path)
    checked(ROOT, raw_entry)
    train = pd.read_csv(ROOT / raw_path, usecols=['user_id', 'item_id'])
    nu, ni = config['shape']
    uu = train.user_id.to_numpy(dtype=np.int64); ii = train.item_id.to_numpy(dtype=np.int64)
    assert np.all((uu >= 0) & (uu < nu) & (ii >= 0) & (ii < ni))
    all_pairs = uu * ni + ii
    assert len(np.unique(all_pairs)) == len(all_pairs)
    split = arrays(R / 'reference/split_rows.npz'); contract = read(R / 'reference/split_contract.json')
    # The contract hashes the original split archive. Returned arrays were reserialized
    # by the audit; compare their array contents, not container timestamp/compression bytes.
    original_split_entry = next(row for row in inputs if row['sha256'] == contract['archive_sha256'])
    checked(ROOT, original_split_entry)
    original_split = arrays(ROOT / original_split_entry['path'])
    for key, idx in split.items():
        assert np.array_equal(idx, original_split[key])
        assert hashlib.sha256(idx.astype('<i8').tobytes()).hexdigest() == contract['row_hashes'][key]
        assert len(idx) == contract['row_counts'][key] and len(np.unique(idx)) == len(idx)
    assert np.array_equal(np.sort(np.r_[split['inner_fit'], split['inner_val']]), np.sort(split['outer_fit']))
    assert np.array_equal(np.sort(np.r_[split['outer_fit'], split['outer_val']]), np.arange(len(train)))
    users = arrays(R / 'reference/users.npz')
    assert np.array_equal(np.sort(np.r_[users['train_users'], users['dev_users']]), np.arange(nu))
    stages = {}
    for stage in ['inner', 'outer']:
        fit, val = split[stage + '_fit'], split[stage + '_val']
        assert len(np.intersect1d(all_pairs[fit], all_pairs[val])) == 0
        counts = np.bincount(uu[val], minlength=nu)
        assert np.all(counts > 0) and np.all(np.bincount(uu[fit], minlength=nu) > 0)
        diag = arrays(R / f'reference/candidate_{stage}.npz')
        assert np.array_equal(diag['truth_count'], counts)
        stages[stage] = (np.sort(all_pairs[fit]), np.sort(all_pairs[val]), counts, diag)
    recomputed, saved = {}, {}
    discounts = 1 / np.log2(np.arange(2, 22))
    cumulative = np.r_[0., discounts.cumsum()]
    prediction_paths = [(f'{arm}/{p.name}', p, 'inner' if p.name.startswith('dev_') else 'outer')
                        for arm in ['F0', 'F1', 'F2'] for p in sorted((R / arm).glob('*.npz'))]
    prediction_paths += [(label, R / 'reference' / name, 'outer') for label, name in
                        [('N0', 'outer_n0.npz'), ('hgb', 'baseline_hgb.npz'), ('lambdarank', 'baseline_lambdarank.npz')]]
    diagnostic = read(R / 'image_diagnostics/summary.json')
    for row in read(R / 'image_diagnostics/complete.json')['files']: checked(R / 'image_diagnostics', row)
    prediction_paths += [('diagnostic/' + p.stem, p, 'inner') for p in sorted((R / 'image_diagnostics').glob('*.npz')) if p.name != 'N2_attention_sample.npz']
    image_return = ROOT / 'lab_results/multimodal_images_seed42_20261125T134813Z_2553914_attempt01'
    for arm in ['N1', 'N2']:
        prediction_paths.append((arm + '/outer.npz', image_return / arm / 'outer.npz', 'outer'))
        for p in (R / 'reference_images' / arm).iterdir():
            assert sha(p) == sha(image_return / arm / p.name)
    parent_lock = read(R / 'image_parent.json')
    assert parent_lock == read(ROOT / config['parent_lock'])
    original_records = {row['path']: row for row in read(image_return / 'lab_artifacts.json')['files']}
    original_records.update({'cache/visual/' + row['path']: {**row, 'path': 'cache/visual/' + row['path']}
                            for row in read(image_return / 'lab_artifacts.json')['visual_cache_manifest']['files']})
    for row in parent_lock['files']: assert original_records[row['path']] == row
    for row in parent_lock['project_inputs']: checked(ROOT, row)
    for arm in ['N1', 'N2']:
        epoch = read(image_return / arm / 'epoch_selection.json')['selected_epoch']
        old, replay = arrays(image_return / arm / f'dev_epoch_{epoch:02d}.npz'), arrays(R / 'image_diagnostics' / f'{arm}_original.npz')
        assert all(np.array_equal(old[key], replay[key]) for key in old)
    assert read(R / 'feature_contract.json')['features'] == read(ROOT / 'experiments/review_relation_v1/seed42/training/manifest.json')['features']
    for name, path, stage in prediction_paths:
        z = arrays(path); fit, truth, truth_count, diag = stages[stage]
        ids, top, scores = z['user_ids'], z['top20'], z['scores']
        expected = users['dev_users'] if stage == 'inner' else np.arange(nu)
        assert np.array_equal(ids, expected) and top.shape == (len(ids), 20) and scores.shape == top.shape
        assert np.issubdtype(top.dtype, np.integer) and np.all((top >= 0) & (top < ni))
        assert np.isfinite(scores).all() and np.all(np.diff(scores, axis=1) <= 0)
        assert np.all(np.diff(np.sort(top, axis=1), axis=1) > 0)
        pairs = ids.astype(np.int64)[:, None] * ni + top
        assert not np.isin(pairs, fit, kind='sort').any(), name + ' recommends observed items'
        relevant = np.isin(pairs, truth, kind='sort'); hits = relevant.sum(1)
        tc = truth_count[ids]; denom = np.minimum(20, tc).sum()
        metric = {'hits': int(hits.sum()), 'users': len(ids), 'official_denominator': int(denom),
                  'official_recall20': float(hits.sum() / denom), 'macro_recall20': float((hits / tc).mean()),
                  'uncapped_micro_recall': float(hits.sum() / tc.sum()),
                  'ndcg20': float(((relevant * discounts).sum(1) / cumulative[np.minimum(20, tc)]).mean()),
                  'hit_rate20': float((hits > 0).mean())}
        assert np.array_equal(hits, z['hits']) and np.array_equal(tc, z['truth_count'])
        for key in ['candidate_count', 'candidate_hits']:
            assert np.array_equal(z[key], diag[key][ids])
        assert np.all(hits <= np.minimum(20, z['candidate_hits']))
        if stage == 'outer':
            metric_key = name.split('/')[0]
            reported = read(R / 'comparison.json')['metrics'][metric_key]
        elif name.startswith('diagnostic/'):
            arm, mode = path.stem.split('_', 1)
            reported = diagnostic[arm][mode]['metrics']
        else:
            reported = read(R / 'prediction_verification.json')[name]
        for key, value in metric.items():
            assert np.isclose(value, reported[key], rtol=0, atol=1e-14), (name, key, value, reported[key])
        recomputed[name] = metric; saved[name] = z
    selection = {}
    for arm in ['F0', 'F1', 'F2']:
        logs = read(R / arm / 'training_log.json')
        dev = [row for row in logs if row['phase'] == 'development']
        refit = [row for row in logs if row['phase'] == 'all_inner_refit']
        for row in dev:
            actual = recomputed[f'{arm}/dev_epoch_{row["epoch"]:02d}.npz']
            assert all(np.isclose(v, row['dev'][k], rtol=0, atol=1e-14) for k, v in actual.items())
        best = max(dev, key=lambda row: (row['dev']['hits'], -row['epoch']))['epoch']
        assert best == read(R / arm / 'results.json')['selected_epoch']
        assert [row['epoch'] for row in refit] == list(range(1, best + 1))
        assert all(np.isfinite(row['loss']) for row in logs)
        selection[arm] = {'dev_hits': [r['dev']['hits'] for r in dev], 'dev_loss': [r['loss'] for r in dev],
                          'selected_epoch': best, 'refit_epochs': len(refit), 'steps': sum(r['steps'] for r in logs),
                          'training_seconds': sum(r['seconds'] for r in logs)}
    comparisons = {}
    for a, b in [('F0/outer.npz', 'lambdarank'), ('F1/outer.npz', 'F0/outer.npz'), ('F2/outer.npz', 'F1/outer.npz'), ('F0/outer.npz', 'N0'), ('diagnostic/N2_uniform', 'diagnostic/N2_original')]:
        za, zb = saved[a], saved[b]; diff = za['hits'] - zb['hits']
        overlap = (za['top20'][:, :, None] == zb['top20'][:, None, :]).any(2).sum(1)
        comparisons[a + '_minus_' + b] = {'hit_delta': int(diff.sum()), 'users_more_hits': int((diff > 0).sum()),
            'users_fewer_hits': int((diff < 0).sum()), 'users_equal_hits': int((diff == 0).sum()),
            'exact_order_users': int((za['top20'] == zb['top20']).all(1).sum()),
            'same_item_set_users': int((overlap == 20).sum()), 'mean_top20_overlap': float(overlap.mean())}
    # Paired user bootstrap is descriptive uncertainty on this already exposed holdout.
    za, zb = saved['F0/outer.npz'], saved['lambdarank']
    diff = za['hits'].astype(np.int64) - zb['hits'].astype(np.int64)
    denom = np.minimum(20, za['truth_count']).astype(np.int64)
    categories, counts = np.unique(np.column_stack([diff, denom]), axis=0, return_counts=True)
    draws = np.random.default_rng(20261202).multinomial(len(diff), counts / counts.sum(), size=10000)
    estimates = (draws @ categories[:, 0]) / (draws @ categories[:, 1])
    bootstrap = {'method': 'paired user bootstrap, 10000 replicates, percentile 95%; exposed holdout',
                 'delta_recall': float(diff.sum() / denom.sum()), 'ci95': np.quantile(estimates, [.025, .975]).tolist(),
                 'seed': 20261202, 'does_not_measure_split_or_training_seed_variability': True}
    sample = arrays(R / 'image_diagnostics/N2_attention_sample.npz')
    summary = diagnostic['N2']['attention']
    for key, value in sample.items():
        if key == 'candidate_item_ids': continue
        flat = value.astype(np.float64).ravel()
        actual = {'count':len(flat), 'mean':float(flat.mean()), 'std':float(flat.std()), 'min':float(flat.min()),
                  'p50':float(np.median(flat)), 'p95':float(np.quantile(flat,.95)), 'max':float(flat.max())}
        assert all(np.isclose(v, summary[key][k], rtol=0, atol=1e-14) for k,v in actual.items())
    assert np.isin(summary['development_user_ids'], users['dev_users']).all()
    assert len(sample['candidate_item_ids']) == 31014
    for arm in ['N1', 'N2']:
        assert diagnostic[arm]['weights_unchanged'] and diagnostic[arm]['replay']['top20_identical']
        for batch in diagnostic[arm]['gradient_batches']:
            assert np.isin(batch['users'], users['train_users']).all()
            assert not np.isin(batch['users'], users['dev_users']).any()
            for values in batch['parameters'].values(): assert np.isfinite(list(values.values())).all()
        original = saved['diagnostic/' + arm + '_original']
        for mode in ['original','zero_candidate','zero_global','zero_both'] + (['uniform'] if arm == 'N2' else []):
            changed = saved['diagnostic/' + arm + '_' + mode]
            difference = changed['hits'] - original['hits']
            overlap = (changed['top20'][:, :, None] == original['top20'][:, None, :]).any(2).sum(1)
            row = diagnostic[arm][mode]
            assert int(difference.sum()) == row['hit_delta']
            assert int((difference > 0).sum()) == row['users_more_hits'] and int((difference < 0).sum()) == row['users_fewer_hits']
            assert float(overlap.mean()) == row['mean_top20_overlap']
    state = read(R / 'state.json'); assert state['status'] == 'PASSED' and state['exit_code'] == 0
    events = [json.loads(line) for line in (R / 'events.jsonl').read_text().splitlines()]
    times = []
    for arm in ['F0', 'F1', 'F2']:
        start = next(e for e in events if e['event'] == 'arm_training_start' and e['arm'] == arm)
        stop = next(e for e in events if e['event'] == 'arm_complete' and e['arm'] == arm)
        times.append({'arm': arm, 'seconds_train_refit_eval': (datetime.fromisoformat(stop['time_utc']) - datetime.fromisoformat(start['time_utc'])).total_seconds()})
    result = {'status': 'RETURN_VERIFIED', 'archive': str(arc.relative_to(ROOT)), 'archive_sha256': sha(arc),
        'archive_bytes': arc.stat().st_size, 'internal_manifest_files': len(manifest), 'source_files': len(sources),
        'references_matched_previous_return': reference_matches, 'raw_train_hash_verified': True,
        'split_rows_pair_disjoint_verified': True, 'predictions_recomputed': len(recomputed),
        'top20_unique_unobserved_valid_finite': True, 'metrics': recomputed, 'selection': selection,
        'paired_prediction_comparisons': comparisons, 'F0_minus_lambdarank_bootstrap': bootstrap,
        'diagnostic_prediction_metrics_recomputed': True, 'attention_sample_statistics_recomputed': True,
        'attention_scope': 'original 13-feature N2 best-development checkpoint, 128 development users; not F2',
        'feature_names_match_historical42': True, 'image_parent_provenance_matches_previous_return': True, 'arm_elapsed': times,
        'checkpoint_and_feature_cache_metadata_linkage_verified': True,
        'remote_resource_record': read(R / 'resources_attempt01.json'),
        'limits': ['Raw visual tokens, model/optimizer checkpoints and 42-feature training caches remain on the lab PC; their content was not locally rehashed or replayed.',
                   'Full candidate IDs remain on the lab PC; local checks verify returned counts/hits and Top20 against original truth, not full candidate membership.',
                   'One split/seed on an already exposed comparison holdout; no independent-test or stable-improvement claim.']}
    target = Path(__file__).with_name('RETURN_VERIFICATION_' + NAME + '.json')
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k not in ['metrics', 'references_matched_previous_return', 'limits']}, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
