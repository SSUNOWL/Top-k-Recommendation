"""Read-only checkpoint diagnostics on inner development users; no outer tuning."""
from __future__ import annotations
import gc
import numpy as np
import torch
from scipy import sparse
import run_multimodal_n0_v2 as base
from multimodal_images_model import ImageRanker
from multimodal_images_train import evaluate
from multimodal_n0_data_v2 import read, require
from multimodal_n0_model import batch_tensors, user_record, weighted_loss, seed_all
from multimodal_images_common import atomic_json, atomic_npz, marker, verify_marker


class DiagnosticRanker(ImageRanker):
    def set_mode(self, mode):
        require(mode in ['original', 'zero_candidate', 'zero_global', 'zero_both', 'uniform'], 'Unknown ablation')
        self.mode = mode; self._eval = None

    def items(self, ids):
        if getattr(self, 'mode', 'original') not in ['zero_global', 'zero_both']:
            return super().items(ids)
        if not self.training and self._eval is not None: return self._eval['items'][ids]
        zeros = torch.zeros((*ids.shape, self.item_id.embedding_dim), device=ids.device)
        return self.project(torch.cat([self.item_id(ids), self.text[ids], self.missing_text[ids],
                                       zeros, self.missing_image[ids]], -1))

    def image_values(self, ids, users):
        mode = getattr(self, 'mode', 'original')
        if mode in ['zero_candidate', 'zero_both']:
            return torch.zeros((len(ids), self.item_id.embedding_dim), device=users.device)
        if mode == 'uniform':
            return self.image_output(self.value(self.visual_mean[ids])) * self.token_mask[ids].any(1)[:, None]
        result = super().image_values(ids, users)
        if getattr(self, 'observe', False) and self.arm == 'N2':
            with torch.no_grad():
                mask = self.token_mask[ids]; valid = mask.sum(1) > 1
                keys = self.key(self.visual[ids].float()) if self._eval is None else self._eval['keys'][ids]
                n, length, dim = keys.shape; d = dim // self.heads
                q = self.query(users).reshape(n, self.heads, d)
                k = keys.reshape(n, length, self.heads, d).transpose(1, 2)
                logits = (q[:, :, None] * k).sum(-1) / d ** .5
                weights = logits.masked_fill(~mask[:, None], torch.finfo(logits.dtype).min).softmax(-1)
                weights = weights * mask[:, None]; weights /= weights.sum(-1, keepdim=True).clamp_min(1e-12)
                entropy = -(weights * weights.clamp_min(1e-30).log()).sum(-1)
                log_count = mask.sum(1).clamp_min(1).float().log()[:, None]
                avg = weights.mean(1)
                js = (weights * (weights.clamp_min(1e-30).log() - avg[:, None].clamp_min(1e-30).log())).sum(-1).mean(1)
                mean_logit = (logits * mask[:, None]).sum(-1) / mask.sum(1).clamp_min(1)[:, None]
                spread = (((logits - mean_logit[..., None]) ** 2 * mask[:, None]).sum(-1)
                          / mask.sum(1).clamp_min(1)[:, None]).sqrt()
                row = {'entropy_normalized': (entropy / log_count.clamp_min(1e-12))[valid],
                       'kl_from_uniform': (log_count - entropy)[valid], 'maximum_weight': weights.max(-1).values[valid],
                       'logit_std': spread[valid], 'head_js_divergence': js[valid],
                       'query_norm': q.norm(dim=-1)[valid], 'candidate_item_ids': ids[valid]}
                self.observations.append({key: value.cpu().numpy() for key, value in row.items()})
        return result


def summarize(values):
    a = np.asarray(values, np.float64).ravel()
    if not a.size: return {'count': 0}
    require(np.isfinite(a).all(), 'Nonfinite diagnostic statistic')
    return {'count': len(a), 'mean': float(a.mean()), 'std': float(a.std()),
            'min': float(a.min()), 'p50': float(np.median(a)), 'p95': float(np.quantile(a, .95)), 'max': float(a.max())}


def diagnose(root, out, prepared, parent, config, bank, log, device=None):
    folder = out / 'analysis/image_diagnostics'
    if (folder / 'complete.json').exists():
        verify_marker(folder); log('diagnostics_reused'); return read(folder / 'summary.json')
    folder.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:0') if device is None else device
    history = sparse.load_npz(prepared / 'cache/inner_fit.npz'); truth = sparse.load_npz(prepared / 'cache/inner_val.npz')
    partition = base.load_arrays(prepared / 'analysis/users.npz'); train, dev = partition['train_users'], partition['dev_users']
    diag = base.load_arrays(prepared / 'analysis/candidate_inner.npz')
    samples = base.load_arrays(prepared / 'cache/samples.npz')
    text = np.load(root / 'experiments/metadata_embeddings/item_minilm.npy', mmap_mode='r')
    parent_config = read(parent / 'analysis/config_snapshot.json'); report = {}
    for arm in ['N1', 'N2']:
        seed_all(config['training']['seed'])
        scaler = read(parent / 'analysis' / arm / 'scaler_development.json')
        model = DiagnosticRanker(text, bank[0], bank[1], parent_config['model'], arm, scaler['output_bias']).to(device)
        checkpoint = torch.load(parent / 'checkpoints' / arm / 'best_development.pt', map_location=device, weights_only=True)
        model.load_state_dict(checkpoint); model.observe = False
        rows = {}; original = None
        modes = ['original', 'zero_candidate', 'zero_global', 'zero_both'] + (['uniform'] if arm == 'N2' else [])
        for mode in modes:
            model.set_mode(mode)
            arrays, metric = evaluate(model, history, truth, prepared / 'cache/inner', dev, scaler,
                                      parent_config, device, diag, log)
            if mode == 'original':
                epoch = read(parent / 'analysis' / arm / 'epoch_selection.json')['selected_epoch']
                previous = base.load_arrays(parent / 'analysis' / arm / f'dev_epoch_{epoch:02d}.npz')
                require(np.array_equal(previous['user_ids'], arrays['user_ids']), 'Replay users differ')
                require(np.allclose(previous['scores'], arrays['scores'], rtol=1e-5, atol=1e-6), 'Checkpoint replay scores differ')
                require(int(previous['hits'].sum()) == metric['hits'], 'Checkpoint replay hits differ')
                original = arrays
                rows['replay'] = {'selected_epoch': epoch, 'top20_identical': bool(np.array_equal(previous['top20'], arrays['top20'])),
                                  'score_max_abs_difference': float(np.abs(previous['scores'] - arrays['scores']).max())}
            atomic_npz(folder / f'{arm}_{mode}.npz', **arrays)
            rows[mode] = {'metrics': metric, 'hit_delta': int(arrays['hits'].sum() - original['hits'].sum()),
                'users_more_hits': int((arrays['hits'] > original['hits']).sum()),
                'users_fewer_hits': int((arrays['hits'] < original['hits']).sum()),
                'mean_top20_overlap': float(np.mean([len(np.intersect1d(a, b)) for a, b in zip(arrays['top20'], original['top20'])]))}
            log('diagnostic_ablation_complete', arm=arm, mode=mode, hits=metric['hits'])
        model.set_mode('original'); model.eval(); model.prepare_eval()
        selected = dev[:config['diagnostics']['attention_users']]
        model.observe = True; model.observations = []
        evaluate(model, history, truth, prepared / 'cache/inner', selected, scaler, parent_config, device, diag, log)
        model.observe = False
        if model.observations:
            arrays = {key: np.concatenate([r[key] for r in model.observations]) for key in model.observations[0]}
            atomic_npz(folder / f'{arm}_attention_sample.npz', **arrays)
            rows['attention'] = {key: summarize(value) for key, value in arrays.items() if key != 'candidate_item_ids'}
            rows['attention']['development_user_ids'] = selected.tolist()
            rows['attention']['missing_or_single_token_excluded'] = True
        # Gradient measurements use training users only, without optimizer steps or dropout.
        model._eval = None; gradients = []; feature_magnitudes = []
        selected = train[:config['diagnostics']['gradient_users']]
        for first in range(0, len(selected), config['training']['user_batch_size']):
            batch = selected[first:first + config['training']['user_batch_size']]
            require(not np.intersect1d(batch, dev).size, 'Development user in gradient measurement')
            records = [user_record(samples, u) for u in batch]
            inputs, _ = batch_tensors(history, batch, records, scaler, device, config['training']['cf_standardized_clip'])
            labels = torch.as_tensor(np.concatenate([r['labels'] for r in records]), device=device, dtype=torch.float32)
            weights = torch.as_tensor(np.concatenate([r['weights'] for r in records]), device=device, dtype=torch.float32)
            def magnitudes(module, args):
                d = model.item_id.embedding_dim; a = args[0].detach()
                feature_magnitudes.append({name: float(value.norm(dim=1).mean()) for name, value in
                    zip(['user', 'candidate_item', 'candidate_image', 'standardized_CF'], [a[:, :d], a[:, d:2*d], a[:, 2*d:3*d], a[:, 3*d:]])})
            hook = model.score[0].register_forward_pre_hook(magnitudes)
            try: logits = model(*inputs)
            finally: hook.remove()
            model.zero_grad(set_to_none=True)
            loss, _ = weighted_loss(logits, labels, weights, len(train), len(batch), scaler['weight_sum']); loss.backward()
            grad = {}
            for name, param in model.named_parameters():
                if param.grad is not None:
                    require(torch.isfinite(param.grad).all().item(), 'Nonfinite diagnostic gradient')
                    grad[name] = {'gradient_norm': float(param.grad.norm()), 'parameter_norm': float(param.detach().norm())}
            gradients.append({'users': batch.tolist(), 'positives': int(labels.sum()), 'loss': float(loss.detach()), 'parameters': grad})
        rows['gradient_batches'] = gradients; rows['score_input_mean_L2'] = feature_magnitudes
        require(all(torch.equal(value, checkpoint[key]) for key, value in model.state_dict().items()), 'Diagnostic changed checkpoint weights')
        rows['weights_unchanged'] = True; rows['gradient_mode'] = 'eval, dropout off, training users only; no optimizer step'
        report[arm] = rows
        del model, checkpoint, logits, loss, inputs; gc.collect(); torch.cuda.empty_cache()
    report['interpretation'] = ('Development diagnostics; zeroing is an out-of-distribution sensitivity test, not a newly trained model. '
        'Attention entropy and gradient norms do not prove causal usefulness. No outer results select new settings.')
    atomic_json(folder / 'summary.json', report); marker(folder); log('diagnostics_complete')
    return report
