"""Exact numerical HGB fitting with chunked binning of float32 inputs.

The experiment's inputs were float32 before sklearn normally converted the
entire matrix to float64. Keep them float32, reproduce sklearn's exact binning
subsample and convert only that subsample and small transform chunks. Tree
growth, loss, sample weights and all model parameters remain sklearn's code.
Only finite numerical features with early stopping and warm start disabled
are supported. Return a standard sklearn classifier for persistence/inference.
"""
import io
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils import check_random_state
from sklearn.utils.validation import validate_data


class _ChunkedClassifier(HistGradientBoostingClassifier):
    def _preprocess_X(self, X, *, reset):
        if not reset:
            return super()._preprocess_X(X, reset=False)
        if self.early_stopping is not False or self.warm_start:
            raise ValueError('Chunked fitting requires early_stopping=False and warm_start=False')
        if not isinstance(X, np.ndarray) or X.dtype != np.float32:
            raise ValueError('Chunked fitting requires the original float32 feature matrix')
        if self.categorical_features not in (None, 'from_dtype'):
            raise ValueError('Categorical features are unsupported')
        self.is_categorical_ = None
        self._preprocessor = None
        self._is_categorical_remapped = None
        if hasattr(self, '_training_blocks'):
            # X is a zero-stride shape placeholder. Actual numerical features
            # are read from the verified compressed blocks in _bin_data.
            self.n_features_in_ = X.shape[1]
            return X, None
        return validate_data(self, X, reset=True, dtype=np.float32, ensure_all_finite=True), None

    def _bin_data(self, X, is_training_data):
        if not is_training_data:
            raise ValueError('Validation/early stopping is unsupported')
        mapper = self._bin_mapper
        if hasattr(self, '_training_blocks'):
            return self._bin_compressed_blocks(X.shape, mapper)
        if mapper.subsample is not None and len(X) > mapper.subsample:
            rng = check_random_state(mapper.random_state)
            subset = rng.choice(len(X), mapper.subsample, replace=False)
            sample = X[subset].astype(np.float64)
        else:
            sample = X.astype(np.float64)
        mapper.fit(sample)
        del sample
        binned = np.empty(X.shape, dtype=np.uint8, order='F')
        for lo in range(0, len(X), 8192):
            hi = min(lo+8192, len(X))
            binned[lo:hi] = mapper.transform(X[lo:hi].astype(np.float64))
        return binned

    def _bin_compressed_blocks(self, shape, mapper):
        blocks = self._training_blocks
        n, width = shape
        if mapper.subsample is not None and n > mapper.subsample:
            subset = check_random_state(mapper.random_state).choice(n, mapper.subsample, replace=False)
        else:
            subset = np.arange(n)
        order = np.argsort(subset)
        sorted_subset = subset[order]
        sample = np.empty((len(subset), width), np.float64)
        cursor = 0
        for blob in blocks:
            with np.load(io.BytesIO(blob), allow_pickle=False) as data:
                values = data['features']
            assert values.dtype == np.float32 and values.shape[1] == width and np.isfinite(values).all()
            end = cursor+len(values)
            a,b = np.searchsorted(sorted_subset, [cursor, end])
            sample[order[a:b]] = values[sorted_subset[a:b]-cursor]
            cursor = end
        assert cursor == n
        mapper.fit(sample)
        del sample, values
        binned = np.empty(shape, np.uint8, order='F')
        cursor = 0
        for index in range(len(blocks)):
            with np.load(io.BytesIO(blocks[index]), allow_pickle=False) as data:
                values = data['features']
            end = cursor+len(values)
            for start in range(0, len(values), 8192):
                stop = min(start+8192, len(values))
                binned[cursor+start:cursor+stop] = mapper.transform(values[start:stop].astype(np.float64))
            cursor = end
            blocks[index] = b''
        del self._training_blocks
        return binned


def assert_identical_models(first, second):
    assert first.get_params() == second.get_params()
    np.testing.assert_array_equal(first._baseline_prediction, second._baseline_prediction)
    assert len(first._predictors) == len(second._predictors)
    for a, b in zip(first._bin_mapper.bin_thresholds_, second._bin_mapper.bin_thresholds_):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(first._predictors, second._predictors):
        assert len(a) == len(b)
        for tree_a, tree_b in zip(a, b):
            for field in tree_a.nodes.dtype.names:
                np.testing.assert_array_equal(tree_a.nodes[field], tree_b.nodes[field])


def fit_low_memory(values, labels, weights, parameters):
    model = _ChunkedClassifier(**parameters).fit(values, labels, sample_weight=weights)
    standard = HistGradientBoostingClassifier(**parameters)
    standard.__dict__.update(model.__dict__)
    return standard


def fit_compressed_blocks(blocks, shape, labels, weights, parameters):
    """Consume compressed blocks; no full dense training matrix is allocated."""
    model = _ChunkedClassifier(**parameters)
    model._training_blocks = blocks
    placeholder = np.broadcast_to(np.float32(0), shape)
    model.fit(placeholder, labels, sample_weight=weights)
    standard = HistGradientBoostingClassifier(**parameters)
    standard.__dict__.update(model.__dict__)
    return standard
