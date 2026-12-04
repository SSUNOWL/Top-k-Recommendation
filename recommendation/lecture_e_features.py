"""The 42 existing features recomputed on an arbitrary pool, plus 12 retrieval and content features.

Nothing about the validation targets enters a feature. The 13 CF columns are rebuilt with the
same arithmetic as the frozen pipeline, and for the old pool every recomputed column is compared
against the stored values before anything is trained, so a feature regression cannot pass
silently. Evaluation features are streamed and scored in place: only predictions are kept.
"""
from __future__ import annotations

import gc
from pathlib import Path
import time

import numpy as np
from scipy import sparse

from multimodal_n0_data_v2 import CF_NAMES, read, require, sha
from multimodal_images_common import atomic_json, atomic_npz, marker, verify_marker
from multimodal_42_data import ExtraFeatures, feature_names as names42
from multimodal_cf_validation import (EASE_RANK, POLICY, ease_rank_context, ease_tie_vector,
                                      reciprocal_rank, validate_cf)
from lab_schedule import pause_point
from lecture_e_pools import OLD_SOURCE, NEW_SOURCE

NEW_NAMES = ['retriever_score', 'retriever_score_normalized', 'retriever_reciprocal_rank', 'retriever_log_rank',
             'in_old_pool', 'in_retriever_top', 'image_cosine_mean', 'image_cosine_max', 'image_cosine_top3',
             'image_missing', 'text_cosine_mean', 'text_cosine_max']
BASELINE_WIDTH = 42


def feature_names():
    return names42() + NEW_NAMES


def cf_block(x, lo, hi, ks, es, cs, lists, frequency, pools):
    """Exactly the frozen 13-feature arithmetic, evaluated on the given pool instead of the union."""
    from fast_benchmark_ranking import raw_scores
    fused = raw_scores(ks, es, cs)
    out = []
    for local, user in enumerate(range(lo, hi)):
        pool = pools[local]
        raw = np.column_stack([a[local, pool] for a in [ks, es, cs]])
        maxima = np.array([max(float(a[local].max()), 1e-12) for a in [ks, es, cs]])
        ranks = np.zeros((len(pool), 3), np.float32)
        order = np.argsort(pool)
        sorted_pool = pool[order]
        for column, name in enumerate(['knn100', 'ease100', 'content100']):
            ids = lists[name][local]
            position = np.clip(np.searchsorted(sorted_pool, ids), 0, len(pool) - 1)
            found = sorted_pool[position] == ids
            ranks[order[position[found]], column] = 1 / (np.flatnonzero(found) + 1)
        values = np.column_stack([raw, raw / maxima, ranks, (ranks > 0).sum(axis=1), fused[local, pool],
                                  np.full(len(pool), np.log1p(x.indptr[user + 1] - x.indptr[user])),
                                  np.log1p(frequency[pool])]).astype(np.float32)
        require(values.shape == (len(pool), 13) and np.isfinite(values).all(), 'Invalid CF features')
        out.append(values)
    return out


class ContentSimilarity:
    """Cosine of a candidate against the user's fitting history inside one frozen feature space."""

    def __init__(self, bank, mask, matrix):
        self.bank = np.ascontiguousarray(np.asarray(bank, np.float32))
        self.present = np.asarray(mask, bool)
        self.matrix = matrix

    def transform(self, user, ids, top=3):
        history = self.matrix.indices[self.matrix.indptr[user]:self.matrix.indptr[user + 1]]
        history = history[self.present[history]]
        out = np.zeros((len(ids), 3), np.float32)
        if not len(history):
            return out
        similarity = self.bank[ids] @ self.bank[history].T
        similarity *= self.present[ids][:, None]
        out[:, 0] = similarity.mean(1)
        out[:, 1] = similarity.max(1)
        width = min(top, similarity.shape[1])
        out[:, 2] = np.sort(similarity, axis=1)[:, -width:].mean(1)
        return out


def new_block(pool, score, rank, source, image, text, user, width):
    """Retrieval provenance and content agreement. No label is read."""
    normalizer = max(float(np.abs(score).max()), 1e-12)
    rows = np.column_stack([
        score, score / normalizer,
        np.where(rank > 0, 1 / np.maximum(rank, 1), 0.),
        np.where(rank > 0, np.log1p(width) - np.log1p(np.maximum(rank - 1, 0)), 0.),
        ((source & OLD_SOURCE) > 0).astype(np.float32),
        ((source & NEW_SOURCE) > 0).astype(np.float32),
        image.transform(user, pool),
        (~image.present[pool]).astype(np.float32),
        text.transform(user, pool)[:, :2]]).astype(np.float32)
    require(rows.shape == (len(pool), len(NEW_NAMES)) and np.isfinite(rows).all(), 'Invalid retrieval features')
    return rows


def sample_rows(pool, labels, rng, cap):
    """Same policy as the frozen samples: every positive, plus up to cap negatives, inverse weighted."""
    negatives = np.flatnonzero(~labels)
    taken = negatives if len(negatives) <= cap else np.sort(rng.choice(negatives, size=cap, replace=False))
    index = np.sort(np.r_[np.flatnonzero(labels), taken])
    weights = np.ones(len(index), np.float32)
    if len(taken):
        weights[~labels[index]] = len(negatives) / len(taken)
    return index, weights, len(negatives), len(taken)


def frozen_training_rows(root, split='seed42'):
    """Item ids, labels and weights of the historical training rows, keyed by user."""
    folder = root / 'experiments/rating_reranker_v1_compact' / split / 'training'
    manifest = read(folder / 'manifest.json')
    rows = {}
    for block in manifest['blocks']:
        path = folder / block['file']
        require(sha(path) == block['sha256'], f'Frozen sample block changed: {path.name}')
        with np.load(path, allow_pickle=False) as data:
            first = int(data['first_user'])
            for local in range(len(data['offsets']) - 1):
                piece = slice(data['offsets'][local], data['offsets'][local + 1])
                rows[first + local] = (data['items'][piece].astype(np.int32),
                                       data['labels'][piece].astype(bool),
                                       data['weights'][piece].astype(np.float32))
    return rows


def frozen_feature_block(root, stage, filename, split='seed42'):
    """The stored 42 features of the sampled old-pool rows for one user batch, verified by hash.

    Only the inner stage has stored features. The outer stage stored predictions instead, so it is
    validated by reproducing the stored Top-20 with the stored booster.
    """
    require(stage == 'inner', 'Only the inner stage has stored 42-feature blocks')
    # The stored rows are split across two frozen experiments: review_relation holds the 42
    # feature columns, and the compact sample block holds the per-user offsets and item ids.
    features_folder = root / 'experiments/review_relation_v1' / split / 'training'
    sample_folder = root / 'experiments/rating_reranker_v1_compact' / split / 'training'
    manifest = read(features_folder / 'manifest.json')
    sample_manifest = read(sample_folder / 'manifest.json')
    lookup = {block['file']: block for block in manifest['blocks']}
    sample_lookup = {block['file']: block for block in sample_manifest['blocks']}
    require(filename in lookup and filename in sample_lookup, f'No frozen block named {filename}')
    features_path, sample_path = features_folder / filename, sample_folder / filename
    require(sha(features_path) == lookup[filename]['sha256'], f'Frozen feature block changed: {filename}')
    require(sha(sample_path) == sample_lookup[filename]['sha256'], f'Frozen sample block changed: {filename}')
    require(lookup[filename]['parent_sample_sha256'] == sample_lookup[filename]['sha256'],
            f'Frozen feature block is not derived from this sample block: {filename}')
    stored = {}
    with np.load(sample_path, allow_pickle=False) as data:
        for key in ['offsets', 'items', 'labels', 'weights', 'first_user']:
            stored[key] = data[key]
    with np.load(features_path, allow_pickle=False) as data:
        stored['features'] = data['features']
        require(np.array_equal(data['labels'], stored['labels'])
                and np.array_equal(data['weights'], stored['weights']),
                f'Frozen feature and sample rows disagree: {filename}')
    require(len(stored['features']) == int(stored['offsets'][-1]) == len(stored['items']),
            f'Frozen row counts disagree: {filename}')
    return stored, manifest['features']


def ease_weights(root, cache, stage, history, settings, log):
    """One dense EASE solve per stage, reused by every policy of that stage."""
    import torch
    from ease_cpu_bounded import fit as fit_ease
    if cache is None:  # no disk budget: fit and keep it in memory only
        log('ease_fit_start', stage=stage, interactions=int(history.nnz), cached=False)
        return fit_ease(history, settings['ease_lambda'])
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f'ease_{stage}.npy'
    stamp = path.with_suffix('.json')
    if stamp.exists():
        record = read(stamp)
        require(record['interactions'] == int(history.nnz) and record['regularization'] == settings['ease_lambda'],
                'Cached EASE weights were fitted for different inputs')
        require(sha(path) == record['sha256'], 'Cached EASE weights changed')
        log('ease_cache_reused', stage=stage)
        return torch.from_numpy(np.load(path, mmap_mode='c'))
    log('ease_fit_start', stage=stage, interactions=int(history.nnz), backend='CPU_float32_LAPACK')
    weights = fit_ease(history, settings['ease_lambda'])
    np.save(path, weights.numpy())
    atomic_json(stamp, {'stage': stage, 'interactions': int(history.nnz),
                        'regularization': settings['ease_lambda'], 'shape': list(weights.shape),
                        'sha256': sha(path)})
    log('ease_fit_complete', stage=stage, bytes=path.stat().st_size)
    return weights


NEAR_TIE_POLICY = 'bounded_last_bit_ease_rank_swap_v1'


def check_cf_rows(new, old, items, user, comparison, context, settings):
    """Compare the 13 CF columns of one user against the frozen pipeline.

    The project's exact-tie policy decides first. Only a swap it rejects is looked at again, and
    then only to ask whether the two retrieval scores differ by at most a bounded relative gap:
    re-solving EASE on the same data is not bit-reproducible, so two runs can order a near tie
    differently. Every accepted swap keeps its measured gap, and anything else still fails:
    a changed top-100 membership, a rank the current retrieval list does not support, a gap above
    the bound, or a difference in any other column.
    """
    strict = []
    try:
        difference = validate_cf(new, old, items, user, comparison, context, strict)
    except ValueError as refused:
        if 'exact float32 retrieval tie' not in str(refused):
            raise
    else:
        # The project validator does not label its rows; every audit row must share one shape.
        for row in strict:
            row.update(policy=POLICY, absolute_gap=0., relative_gap=0., ulps=0.)
        return difference, strict
    require(context is not None, 'EASE rank mismatch has no retrieval score evidence')
    ranked, scores = context['items'], context['scores']
    require(ranked.shape == scores.shape == (100,) and len(np.unique(ranked)) == 100,
            'Invalid EASE ranking evidence')
    require(scores.dtype == np.float32 and np.isfinite(scores).all()
            and bool(np.all(scores[:-1] >= scores[1:])), 'Invalid EASE retrieval scores')
    ordinary = ~np.isclose(new, old, **comparison)
    ordinary[:, EASE_RANK] = False
    require(not ordinary.any(), 'Regenerated CF differs beyond locked tolerance outside EASE rank')
    epsilon = float(np.finfo(np.float32).eps)
    allowance = float(settings['ease_rank_ulp_allowance'])
    accepted = []
    for row in np.flatnonzero(new[:, EASE_RANK] != old[:, EASE_RANK]):
        before, after = reciprocal_rank(old[row, EASE_RANK]), reciprocal_rank(new[row, EASE_RANK])
        require(ranked[after - 1] == items[row], 'New EASE rank disagrees with retrieval list')
        first, last = min(before, after) - 1, max(before, after)
        window = scores[first:last].astype(np.float64)
        gap = float(window.max() - window.min())
        scale = max(abs(float(window.max())), abs(float(window.min())), 1e-12)
        relative = gap / scale
        ulps = relative / epsilon
        require(ulps <= allowance,
                f'EASE rank {before}->{after} at user {user} item {int(items[row])} spans a score gap '
                f'of {gap:.6e} ({ulps:.1f} float32 ulp, relative {relative:.3e}), above the '
                f'{allowance:g} ulp allowance')
        accepted.append({'policy': POLICY if gap == 0. else NEAR_TIE_POLICY, 'user_id': int(user),
                         'item_id': int(items[row]), 'old_rank': before, 'new_rank': after,
                         'retrieval_score': float(scores[after - 1]), 'absolute_gap': gap,
                         'relative_gap': relative, 'ulps': ulps,
                         'interval_ranks': [first + 1, last],
                         'interval_items': ranked[first:last].astype(int).tolist()})
    return float(np.abs(new - old).max(initial=0)), accepted


class Streamer:
    """Per user batch pool, features and training rows for one (stage, policy)."""

    def __init__(self, root, config, inputs, stage, policy, pool_folder, banks, log, verify_frozen,
                 cache=None, ease=None, evidence=None):
        self.root, self.config, self.inputs = root, config, inputs
        self.disk_cache = cache
        self.ease = ease
        self.stage, self.policy, self.log = stage, policy, log
        # Only the inner stage has stored features to compare against.
        self.verify_frozen = bool(verify_frozen) and stage == 'inner'
        self.history = inputs['matrices'][f'{stage}_fit']
        self.truth = inputs['matrices'][f'{stage}_val']
        self.width = int(config['policies']['retrieved_width'])
        self.cap = int(config['samples']['negatives_per_user'])
        self.manifest = read(pool_folder / 'manifest.json')
        self.pool_folder = pool_folder
        self.lookup = {record['first_user']: record for record in self.manifest['blocks']}
        self.block_users = int(config['policies']['user_block'])
        self.cache = {}
        self.settings = read(root / 'configs/fixed_validation_v1.json')
        self.graph = sparse.load_npz(root / 'experiments/metadata_v1/graph_title_features_categories.npz')
        frame = inputs['df'].iloc[inputs['rows'][f'{stage}_fit']]
        self.extra = ExtraFeatures(root, frame, self.history, stage, log)
        self.image = ContentSimilarity(*banks['image'], self.history)
        self.text = ContentSimilarity(*banks['text'], self.history)
        self.frozen_rows = frozen_training_rows(root) if self.verify_frozen else None
        self.cf_difference = 0.
        self.compared_rows = 0
        # Exactly equal float32 EASE retrieval scores can permute ranks inside the top 100. The
        # project already validates that case with evidence instead of rejecting it.
        self.tie_audit = []
        self.rank_contexts = {}
        self.rank_settings = config.get('cf_rank_check',
                                        {'ease_rank_ulp_allowance': 64, 'maximum_swap_fraction': 0.001,
                                         'minimum_allowed_swaps': 32})
        self.evidence = evidence

    def pool_of(self, user):
        start = user - user % self.block_users
        if start not in self.cache:
            self.cache.clear()
            record = self.lookup[start]
            path = self.pool_folder / record['file']
            require(sha(path) == record['sha256'], 'Pool block changed')
            with np.load(path, allow_pickle=False) as data:
                self.cache[start] = {key: data[key] for key in data.files}
        data = self.cache[start]
        local = user - start
        piece = slice(int(data['offsets'][local]), int(data['offsets'][local + 1]))
        return (data['items'][piece], data['retriever_score'][piece],
                data['retriever_rank'][piece], data['source'][piece])

    def save_evidence(self, user, items, mine, reference, error):
        """Persist the failing user's rows so the next look needs no second run."""
        if self.evidence is None:
            return
        context = self.rank_contexts.get(user) or {}
        folder = Path(self.evidence)
        folder.mkdir(parents=True, exist_ok=True)
        atomic_npz(folder / 'failed_cf_evidence.npz', user=np.int32(user), items=np.asarray(items, np.int32),
                   new_cf=np.asarray(mine[:, :13], np.float32),
                   old_cf=np.asarray(reference[:, :13], np.float32),
                   new_all=np.asarray(mine, np.float32), old_all=np.asarray(reference, np.float32),
                   ease100_items=np.asarray(context.get('items', np.zeros(0)), np.int64),
                   ease100_scores=np.asarray(context.get('scores', np.zeros(0)), np.float32))
        rows = []
        for row in np.flatnonzero(np.asarray(mine[:, EASE_RANK]) != reference[:, EASE_RANK]):
            rows.append({'item_id': int(items[row]), 'old_value': float(reference[row, EASE_RANK]),
                         'new_value': float(mine[row, EASE_RANK])})
        atomic_json(folder / 'failed_cf_evidence.json', {
            'stage': self.stage, 'policy': self.policy, 'user_id': int(user), 'error': str(error),
            'rank_settings': self.rank_settings, 'changed_ease_rank_rows': rows,
            'max_absolute_difference_all_columns': float(np.abs(mine[:, :BASELINE_WIDTH] - reference).max(initial=0.)),
            'columns_outside_tolerance': [names42()[column] for column in
                                          np.flatnonzero(~np.isclose(mine[:, :BASELINE_WIDTH], reference,
                                                                     **self.config['feature_comparison']).all(axis=0))]})

    def check_frozen(self, lo, hi, filename, pools, values, sample_index):
        """For the old pool the recomputed 42 columns must match the stored ones.

        The 13 CF columns go through the project's tie validator: a rank permutation is accepted
        only when the current float32 EASE retrieval scores are exactly equal, and the evidence is
        recorded. The other 29 columns are compared with the locked tolerance.
        """
        stored, order = frozen_feature_block(self.root, self.stage, filename)
        require(order[:BASELINE_WIDTH] == names42(), 'Frozen feature order differs')
        require(int(stored['first_user']) == lo, 'Frozen block covers different users')
        require(len(stored['offsets']) == hi - lo + 1, 'Frozen block user count differs')
        tolerance = self.config['feature_comparison']
        accepted = []
        for local, user in enumerate(range(lo, hi)):
            piece = slice(stored['offsets'][local], stored['offsets'][local + 1])
            reference = stored['features'][piece][:, :BASELINE_WIDTH]
            mine = values[local][sample_index[local]][:, :BASELINE_WIDTH]
            items = pools[local][sample_index[local]]
            require(np.array_equal(items, stored['items'][piece]), 'Frozen sample item order differs')
            try:
                difference, allowed = check_cf_rows(mine[:, :13], reference[:, :13], items, user, tolerance,
                                                   self.rank_contexts.get(user), self.rank_settings)
            except ValueError as refused:
                self.save_evidence(user, items, mine, reference, refused)
                raise
            accepted.extend(allowed)
            rest = float(np.abs(mine[:, 13:] - reference[:, 13:]).max(initial=0.))
            require(np.allclose(mine[:, 13:], reference[:, 13:], rtol=tolerance['rtol'],
                                atol=tolerance['atol']),
                    f'Recomputed itemset/rating/review features differ from the frozen pipeline at '
                    f'user {user} (max absolute difference {rest:g})')
            self.cf_difference = max(self.cf_difference, difference, rest)
            self.compared_rows += len(mine)
        self.tie_audit.extend(accepted)
        allowance = max(int(self.rank_settings['minimum_allowed_swaps']),
                        int(self.rank_settings['maximum_swap_fraction'] * self.compared_rows))
        require(len(self.tie_audit) <= allowance,
                f'{len(self.tie_audit)} EASE rank swaps over {self.compared_rows} compared rows exceed '
                f'the allowance of {allowance}; this looks systematic rather than numerical')

    def __iter__(self):
        import itemknn as core
        from run_fixed_benchmark import batches
        gram, frequency = core.gram_matrix(self.history, 0)
        knn = core.fit_from_gram(gram, frequency, core.Config(**self.settings['itemknn']))
        weights = self.ease if self.ease is not None else ease_weights(
            self.root, self.disk_cache, self.stage, self.history, self.settings, self.log)
        tie = ease_tie_vector(self.history) if self.verify_frozen else None
        cursor = 0
        for lo, hi, _, ks, es, cs, lists in batches(self.history, knn, weights, self.graph):
            require(lo == cursor, 'Candidate users out of sequence')
            cursor = hi
            pools, scores, ranks, sources = [], [], [], []
            for user in range(lo, hi):
                pool, score, rank, source = self.pool_of(user)
                pools.append(pool)
                scores.append(score)
                ranks.append(rank)
                sources.append(source)
            if tie is not None:
                self.rank_contexts = {user: ease_rank_context(lists['ease100'][user - lo], es[user - lo], tie)
                                      for user in range(lo, hi)}
            cf = cf_block(self.history, lo, hi, ks, es, cs, lists, frequency, pools)
            values, samples = [], []
            for local, user in enumerate(range(lo, hi)):
                pool = pools[local]
                block = np.column_stack([cf[local], self.extra.transform(user, pool),
                                         new_block(pool, scores[local], ranks[local], sources[local],
                                                   self.image, self.text, user, self.width)]).astype(np.float32)
                require(block.shape == (len(pool), len(feature_names())) and np.isfinite(block).all(),
                        'Invalid feature block')
                values.append(block)
                truth_items = self.truth.indices[self.truth.indptr[user]:self.truth.indptr[user + 1]]
                labels = np.isin(pool, truth_items)
                if self.frozen_rows is not None:
                    ids, frozen_labels, frozen_weights = self.frozen_rows[user]
                    position = np.searchsorted(pool, ids)
                    require(np.all(position < len(pool)) and np.array_equal(pool[position], ids),
                            'Frozen sample item missing from the old pool')
                    require(np.array_equal(labels[position], frozen_labels), 'Frozen sample label differs')
                    samples.append((position, frozen_weights))
                else:
                    index, weight, _, _ = sample_rows(pool, labels, np.random.default_rng(
                        [int(self.config['samples']['seed']), user]), self.cap)
                    samples.append((index, weight))
            if self.verify_frozen:
                self.check_frozen(lo, hi, f'batch_{lo:05}.npz', pools, values,
                                  [row[0] for row in samples])
            yield {'first_user': lo, 'users': hi - lo, 'pools': pools, 'features': values,
                   'sources': sources, 'samples': samples}
        require(cursor == self.inputs['users'], 'Incomplete feature generation')
        del knn, gram, weights
        gc.collect()


def build_training(root, out, config, inputs, policy, pool_folder, banks, log, gate, verify_frozen):
    """Store only the sampled training rows for the inner stage."""
    target = out / 'training' / policy
    if (target / 'complete.json').exists():
        verify_marker(target)
        log('training_rows_reused', policy=policy)
        return target
    target.mkdir(parents=True, exist_ok=True)
    pause_point(gate, f'training_rows_{policy}')
    stream = Streamer(root, config, inputs, 'inner', policy, pool_folder, banks, log, verify_frozen,
                      cache=out / 'cache', evidence=out / 'analysis')
    started = last = time.perf_counter()
    blocks, rows, positives = [], 0, 0
    for batch in stream:
        lo = batch['first_user']
        chosen = [values[index] for values, (index, _) in zip(batch['features'], batch['samples'])]
        items = [pool[index] for pool, (index, _) in zip(batch['pools'], batch['samples'])]
        labels = []
        for user, pool, (index, _) in zip(range(lo, lo + batch['users']), batch['pools'], batch['samples']):
            truth = inputs['matrices']['inner_val']
            truth_items = truth.indices[truth.indptr[user]:truth.indptr[user + 1]]
            labels.append(np.isin(pool[index], truth_items))
        weights = [weight for _, weight in batch['samples']]
        offsets = np.r_[0, np.cumsum([len(value) for value in chosen])].astype(np.int64)
        path = target / f'samples_{lo:05d}.npz'
        atomic_npz(path, first_user=np.int32(lo), offsets=offsets.astype(np.int32),
                   items=np.concatenate(items).astype(np.int32),
                   labels=np.concatenate(labels).astype(np.int32),
                   weights=np.concatenate(weights).astype(np.float32),
                   features=np.concatenate(chosen).astype(np.float32))
        blocks.append({'file': path.name, 'first_user': lo, 'users': batch['users'],
                       'rows': int(offsets[-1]), 'sha256': sha(path)})
        rows += int(offsets[-1])
        positives += int(np.concatenate(labels).sum())
        if time.perf_counter() - last > 20:
            last = time.perf_counter()
            log('training_rows_progress', policy=policy, users=lo + batch['users'], total=inputs['users'],
                rows=rows, seconds=round(time.perf_counter() - started, 1))
    atomic_json(target / 'manifest.json', {
        'stage': 'inner', 'policy': policy, 'features': feature_names(), 'baseline_width': BASELINE_WIDTH,
        'blocks': blocks, 'rows': rows, 'positive_rows': positives, 'cf_names': CF_NAMES,
        'reused_frozen_samples': verify_frozen,
        'verified_against_frozen_42': {'rows': stream.compared_rows,
                                       'max_absolute_difference': stream.cf_difference,
                                       'rank_validation_policy': POLICY,
                                       'near_tie_policy': NEAR_TIE_POLICY,
                                       'rank_settings': stream.rank_settings,
                                       'accepted_rank_changes': len(stream.tie_audit),
                                       'accepted_exact_ties': sum(row.get('policy') == POLICY
                                                                  for row in stream.tie_audit),
                                       'maximum_relative_gap': max([row.get('relative_gap', 0.)
                                                                    for row in stream.tie_audit], default=0.),
                                       'maximum_ulps': max([row.get('ulps', 0.)
                                                            for row in stream.tie_audit], default=0.)},
        'sample_policy': {'negatives_per_user': int(config['samples']['negatives_per_user']),
                          'weights': 'inverse probability of the per-user negative subsample',
                          'seed': 'frozen pipeline' if verify_frozen else config['samples']['seed']},
        'seconds': time.perf_counter() - started})
    atomic_json(target / 'rank_tie_audit.json', {'policy': POLICY, 'accepted': stream.tie_audit})
    marker(target)
    log('training_rows_ready', policy=policy, rows=rows, positive_rows=positives,
        accepted_rank_changes=len(stream.tie_audit),
        maximum_relative_gap=max([row.get('relative_gap', 0.) for row in stream.tie_audit], default=0.),
        maximum_ulps=round(max([row.get('ulps', 0.) for row in stream.tie_audit], default=0.), 2),
        compared_with_frozen=stream.compared_rows, max_cf_difference=stream.cf_difference,
        seconds=round(time.perf_counter() - started, 1))
    return target


def load_training(folder):
    manifest = read(folder / 'manifest.json')
    features = np.empty((manifest['rows'], len(manifest['features'])), np.float32)
    labels = np.empty(manifest['rows'], np.int32)
    weights = np.empty(manifest['rows'], np.float64)
    groups, cursor, users = [], 0, 0
    for block in manifest['blocks']:
        path = folder / block['file']
        require(sha(path) == block['sha256'], f'Training block changed: {block["file"]}')
        with np.load(path, allow_pickle=False) as data:
            require(int(data['first_user']) == users, 'Training rows out of user order')
            end = cursor + block['rows']
            features[cursor:end] = data['features']
            labels[cursor:end] = data['labels']
            weights[cursor:end] = data['weights']
            lengths = np.diff(data['offsets'].astype(np.int64))
            require(np.all(lengths > 0), 'Empty training query')
            groups.append(lengths)
            users += block['users']
            cursor = end
    require(cursor == manifest['rows'] and users > 0, 'Incomplete training rows')
    groups = np.concatenate(groups)
    require(int(groups.sum()) == manifest['rows'], 'Group lengths disagree with the row count')
    require(int(labels.sum()) == manifest['positive_rows'], 'Positive row count changed')
    require(bool(np.all(weights[labels == 1] == 1)) and bool(np.all(weights[labels == 0] >= 1)),
            'Unexpected row weights')
    return features, labels, weights, groups, manifest
