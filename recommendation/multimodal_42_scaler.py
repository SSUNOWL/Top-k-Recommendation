"""Gradient-user-only weighted scaler for variable feature width."""
import math
import numpy as np

def fit_scaler(samples, users):
    """Use only the selected gradient users. Weighted population moments, no labels."""
    total = 0.
    first = np.zeros(samples['features'].shape[1], np.float64)
    second = np.zeros(samples['features'].shape[1], np.float64)
    positive = 0.
    for user in users:
        sl = slice(samples['offsets'][user], samples['offsets'][user + 1])
        x, w = samples['features'][sl].astype(np.float64), samples['weights'][sl].astype(np.float64)
        total += w.sum()
        first += (x * w[:, None]).sum(0)
        second += (x * x * w[:, None]).sum(0)
        positive += np.dot(w, samples['labels'][sl])
    if total <= 0 or not 0 < positive < total:
        raise ValueError('Training set needs both positive and negative weighted mass')
    mean = first / total
    std = np.sqrt(np.maximum(second / total - mean * mean, 0))
    std = np.where(std < 1e-6, 1., std)
    prior = positive / total
    return {'mean': mean.tolist(), 'std': std.tolist(), 'weight_sum': float(total),
            'weighted_positive_sum': float(positive), 'users': len(users),
            'output_bias': float(math.log(prior / (1 - prior)))}

