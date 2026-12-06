from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.tree import DecisionTreeClassifier


def _array(X):
    values = X.to_numpy(copy=True) if isinstance(X, pd.DataFrame) else np.asarray(X).copy()
    if values.ndim != 2:
        raise ValueError("X must be a two-dimensional array")
    return values


def _columns(X, requested):
    if requested is None:
        return []
    result = []
    for column in requested:
        if isinstance(column, str):
            if not isinstance(X, pd.DataFrame):
                raise ValueError("Named features require a pandas DataFrame")
            index = X.columns.get_loc(column)
        else:
            index = int(column)
        if not 0 <= index < X.shape[1]:
            raise ValueError("Feature index is outside X")
        if index not in result:
            result.append(index)
    return result


def _numeric(values):
    return pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)


def _finish(values):
    try:
        return np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return np.asarray(values, dtype=object)


class TargetEncoder(TransformerMixin, BaseEstimator):
    def __init__(self, cat_features=None, ordered=True, prior=0.5, smoothing=0.0):
        self.cat_features = cat_features
        self.ordered = ordered
        self.prior = prior
        self.smoothing = smoothing

    def _keys(self, values):
        series = pd.Series(values, dtype=object)
        return series.where(series.notna(), self.missing_value_)

    def fit(self, X, y):
        values = _array(X)
        target = (np.asarray(y).reshape(-1) > 0).astype(float)
        if len(target) != len(values) or not len(target):
            raise ValueError("X and y must contain the same nonzero number of rows")
        if self.smoothing < 0 or not 0 <= self.prior <= 1:
            raise ValueError("Invalid target-encoder prior or smoothing")
        self.n_features_in_ = values.shape[1]
        self.columns_ = _columns(X, self.cat_features)
        self.prior_ = float(target.mean())
        self.missing_value_ = object()
        self.mappings_ = {}
        for column in self.columns_:
            keys = self._keys(values[:, column])
            grouped = pd.DataFrame({"key": keys, "target": target}).groupby("key", sort=False)["target"].agg(["sum", "count"])
            self.mappings_[column] = (grouped["sum"] + self.smoothing * self.prior_) / (grouped["count"] + self.smoothing)
        return self

    def transform(self, X):
        values = _array(X).astype(object)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("X has an unexpected number of features")
        for column in self.columns_:
            values[:, column] = self._keys(values[:, column]).map(self.mappings_[column]).fillna(self.prior_).to_numpy()
        return _finish(values)

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)
        if not self.ordered:
            return self.transform(X)
        values = _array(X).astype(object)
        target = (np.asarray(y).reshape(-1) > 0).astype(float)
        for column in self.columns_:
            keys = self._keys(values[:, column])
            grouped = pd.Series(target).groupby(keys, sort=False)
            sums = grouped.cumsum().to_numpy() - target
            counts = grouped.cumcount().to_numpy(dtype=float)
            denominator = counts + self.smoothing
            encoded = np.full(len(target), float(self.prior))
            np.divide(sums + self.smoothing * self.prior, denominator, out=encoded, where=denominator > 0)
            values[:, column] = encoded
        return _finish(values)


class FeatureQuantizer(TransformerMixin, BaseEstimator):
    def __init__(self, quantization_type=None, nbins=255, numerical_features=None, random_state=None):
        self.quantization_type = quantization_type
        self.nbins = nbins
        self.numerical_features = numerical_features
        self.random_state = random_state

    def fit(self, X, y=None):
        values = _array(X)
        if self.quantization_type not in (None, "uniform", "quantile", "piecewise"):
            raise ValueError("Unknown quantization type")
        if not isinstance(self.nbins, (int, np.integer)) or self.nbins < 1:
            raise ValueError("nbins must be a positive integer")
        self.n_features_in_ = values.shape[1]
        if self.numerical_features is None:
            self.numerical_features_ = []
            for column in range(values.shape[1]):
                converted = _numeric(values[:, column])
                if np.all(pd.isna(values[:, column]) | ~np.isnan(converted)):
                    self.numerical_features_.append(column)
        else:
            self.numerical_features_ = _columns(X, self.numerical_features)
        self.borders_ = {}
        for column in self.numerical_features_:
            feature = _numeric(values[:, column])
            finite_mask = np.isfinite(feature)
            finite = feature[finite_mask]
            borders = np.empty(0, dtype=float)
            if self.quantization_type is not None and len(finite) and self.nbins > 1 and finite.min() < finite.max():
                if self.quantization_type == "uniform":
                    borders = np.linspace(finite.min(), finite.max(), self.nbins + 1)[1:-1]
                elif self.quantization_type == "quantile":
                    borders = np.quantile(finite, np.arange(1, self.nbins) / self.nbins)
                else:
                    if y is None:
                        raise ValueError("Piecewise quantization requires training targets")
                    target = np.asarray(y).reshape(-1)
                    if len(target) != len(values):
                        raise ValueError("X and y have different lengths")
                    tree = DecisionTreeClassifier(criterion="entropy", max_leaf_nodes=self.nbins, random_state=self.random_state)
                    tree.fit(finite.reshape(-1, 1), target[finite_mask])
                    borders = tree.tree_.threshold[tree.tree_.children_left != -1]
                borders = np.unique(borders)
                borders = borders[(borders >= finite.min()) & (borders < finite.max())]
            self.borders_[column] = np.asarray(borders, dtype=float)
        return self

    def transform(self, X):
        values = _array(X).astype(object)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("X has an unexpected number of features")
        if self.quantization_type is not None:
            for column in self.numerical_features_:
                feature = _numeric(values[:, column])
                bins = np.searchsorted(self.borders_[column], feature, side="right").astype(np.int32)
                bins[~np.isfinite(feature)] = -1
                values[:, column] = bins
        return _finish(values)

    def fit_transform(self, X, y=None, **fit_params):
        return self.fit(X, y).transform(X)


def _split_candidates(feature, gradient, hessian, l2, min_samples_leaf):
    finite = np.isfinite(feature)
    n_missing = int((~finite).sum())
    observed = feature[finite]
    order = np.argsort(observed, kind="mergesort")
    observed = observed[order]
    if not len(observed):
        return np.empty(0), np.empty(0), np.empty(0, dtype=bool)
    positions = np.flatnonzero(observed[:-1] < observed[1:]) + 1
    if n_missing:
        positions = np.append(positions, len(observed))
    if not len(positions):
        return np.empty(0), np.empty(0), np.empty(0, dtype=bool)
    g = gradient[finite][order]
    h = hessian[finite][order]
    left_g = np.cumsum(g)[positions - 1]
    left_h = np.cumsum(h)[positions - 1]
    total_g = gradient.sum()
    total_h = hessian.sum()
    missing_g = gradient[~finite].sum()
    missing_h = hessian[~finite].sum()
    parent_gain = total_g ** 2 / max(total_h + l2, 1e-12)
    gains = []
    for missing_left in (False, True):
        g_left = left_g + missing_left * missing_g
        h_left = left_h + missing_left * missing_h
        n_left = positions + missing_left * n_missing
        n_right = len(feature) - n_left
        gain = g_left ** 2 / np.maximum(h_left + l2, 1e-12) + (total_g - g_left) ** 2 / np.maximum(total_h - h_left + l2, 1e-12) - parent_gain
        gain[(n_left < min_samples_leaf) | (n_right < min_samples_leaf)] = -np.inf
        gains.append(gain)
    missing_left = gains[1] > gains[0]
    best_gains = np.maximum(gains[0], gains[1])
    thresholds = observed[positions - 1].copy()
    interior = positions < len(observed)
    right_values = observed[positions[interior]]
    midpoints = 0.5 * thresholds[interior] + 0.5 * right_values
    thresholds[interior] = np.where(midpoints < right_values, midpoints, thresholds[interior])
    return thresholds, best_gains, missing_left


def find_best_split(feature_vector, grad_vector, hess_vector, l2=1.0, min_samples_leaf=1, sample_weight=None):
    feature = np.asarray(feature_vector, dtype=float).reshape(-1)
    gradient = np.asarray(grad_vector, dtype=float).reshape(-1)
    hessian = np.asarray(hess_vector, dtype=float).reshape(-1)
    if len(feature) != len(gradient) or len(feature) != len(hessian):
        raise ValueError("Features, gradients and hessians must have equal lengths")
    if sample_weight is not None:
        weights = np.asarray(sample_weight, dtype=float).reshape(-1)
        gradient = gradient * weights
        hessian = hessian * weights
    thresholds, gains, _ = _split_candidates(feature, gradient, hessian, float(l2 or 0.0), int(min_samples_leaf))
    if not len(gains) or not np.isfinite(gains).any():
        return thresholds, gains, None, -np.inf
    best = int(np.argmax(gains))
    return thresholds, gains, float(thresholds[best]), float(gains[best])


class NewtonTreeRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, max_depth=3, min_samples_leaf=1, l2=1.0, cat_features=None, random_state=None):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2 = l2
        self.cat_features = cat_features
        self.random_state = random_state

    def _prepare(self, X, fit=False):
        raw = _array(X)
        if not fit and raw.shape[1] != self.n_features_in_:
            raise ValueError("X has an unexpected number of features")
        result = np.empty(raw.shape, dtype=float)
        for column in range(raw.shape[1]):
            if column in self.cat_features_:
                keys = pd.Series(raw[:, column], dtype=object)
                keys = keys.where(keys.notna(), self.missing_value_)
                if fit:
                    self.category_mappings_[column] = pd.Index(pd.unique(keys))
                result[:, column] = self.category_mappings_[column].get_indexer(keys)
            else:
                result[:, column] = _numeric(raw[:, column])
        return result

    def fit(self, X, grad_vector, hess_vector, sample_weight=None):
        self.n_features_in_ = X.shape[1]
        self.cat_features_ = _columns(X, self.cat_features)
        self.category_mappings_ = {}
        self.missing_value_ = object()
        values = self._prepare(X, fit=True)
        gradient = np.asarray(grad_vector, dtype=float).reshape(-1)
        hessian = np.asarray(hess_vector, dtype=float).reshape(-1)
        if len(values) != len(gradient) or len(values) != len(hessian) or not len(values):
            raise ValueError("X, gradients and hessians must have equal nonzero lengths")
        self.l2_ = float(self.l2 or 0.0)
        if self.l2_ < 0 or self.min_samples_leaf < 1 or (self.max_depth is not None and self.max_depth < 0):
            raise ValueError("Invalid tree regularization or depth")
        if not np.all(np.isfinite(gradient)) or not np.all(np.isfinite(hessian)) or np.any(hessian < 0):
            raise ValueError("Gradients must be finite and hessians finite and nonnegative")
        if sample_weight is not None:
            weights = np.asarray(sample_weight, dtype=float).reshape(-1)
            if len(weights) != len(values) or not np.isfinite(weights).all() or np.any(weights < 0):
                raise ValueError("Invalid sample weights")
            positive = weights > 0
            values, gradient, hessian, weights = values[positive], gradient[positive], hessian[positive], weights[positive]
            gradient = gradient * weights
            hessian = hessian * weights
        if not len(values):
            raise ValueError("At least one sample must have positive weight")
        self.feature_importances_ = np.zeros(self.n_features_in_, dtype=float)
        self.tree_ = self._fit_node(values, gradient, hessian, depth=0)
        total = self.feature_importances_.sum()
        if total > 0:
            self.feature_importances_ /= total
        return self

    def _fit_node(self, values, gradient, hessian, depth):
        leaf = {"value": float(gradient.sum() / max(hessian.sum() + self.l2_, 1e-12)), "n_samples": len(values)}
        if len(values) < 2 * self.min_samples_leaf or (self.max_depth is not None and depth >= self.max_depth):
            return leaf
        best_gain = 1e-12
        best = None
        for column in range(self.n_features_in_):
            feature = values[:, column]
            categories = None
            if column in self.cat_features_:
                unique, inverse = np.unique(feature.astype(np.int64), return_inverse=True)
                if len(unique) < 2:
                    continue
                category_g = np.bincount(inverse, weights=gradient)
                category_h = np.bincount(inverse, weights=hessian)
                order = np.argsort(category_g / np.maximum(category_h + self.l2_, 1e-12), kind="mergesort")
                ranks = np.empty(len(order), dtype=float)
                ranks[order] = np.arange(len(order))
                feature = ranks[inverse]
                categories = unique[order]
            thresholds, gains, missing_left = _split_candidates(feature, gradient, hessian, self.l2_, self.min_samples_leaf)
            if not len(gains):
                continue
            position = int(np.argmax(gains))
            if gains[position] > best_gain:
                best_gain = float(gains[position])
                threshold = float(thresholds[position])
                left = feature <= threshold
                if categories is None:
                    left[~np.isfinite(feature)] = bool(missing_left[position])
                    split = {"feature": column, "threshold": threshold, "missing_left": bool(missing_left[position])}
                else:
                    split = {"feature": column, "categories": categories[:int(np.floor(threshold)) + 1]}
                best = (split, left)
        if best is None:
            return leaf
        split, left = best
        self.feature_importances_[split["feature"]] += best_gain
        split["gain"] = best_gain
        split["value"] = leaf["value"]
        split["n_samples"] = leaf["n_samples"]
        split["left"] = self._fit_node(values[left], gradient[left], hessian[left], depth + 1)
        split["right"] = self._fit_node(values[~left], gradient[~left], hessian[~left], depth + 1)
        return split

    def predict(self, X):
        values = self._prepare(X)
        predictions = np.empty(len(values), dtype=float)

        def visit(node, indices):
            if "feature" not in node:
                predictions[indices] = node["value"]
                return
            feature = values[indices, node["feature"]]
            if "categories" in node:
                left = np.isin(feature, node["categories"])
            else:
                left = feature <= node["threshold"]
                left[~np.isfinite(feature)] = node["missing_left"]
            visit(node["left"], indices[left])
            visit(node["right"], indices[~left])

        visit(self.tree_, np.arange(len(values)))
        return predictions


from collections import defaultdict
from inspect import signature

import numpy as np
from scipy.special import expit
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import roc_auc_score
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from tqdm.auto import tqdm



class BoostingClassifier(ClassifierMixin, BaseEstimator):

    def __init__(
        self,
        base_model_class=DecisionTreeRegressor,
        base_model_params: dict | None = None,
        n_estimators: int = 20,
        learning_rate: float = 0.05,
        random_state: int | None = None,
        verbose: bool = True,
        early_stopping_rounds: int | None = 0,
        eval_metric: str | None = None,
        cat_features=None,
        ordered_encoding: bool = True,
        l2: float | None = 0.0,
        subsample: float = 1.0,
        bagging_temperature: float = 1.0,
        bootstrap_type: str | None = "Bernoulli",
        rsm: float = 1.0,
        goss: bool = False,
        goss_k: float = 0.2,
        quantization_type: str | None = None,
        nbins: int = 255,
        dart: bool = False,
        dropout_rate: float = 0.05,
        loss: str = "BCE",
        focal_gamma: float = 2.0,
    ):
        super().__init__()

        self.base_model_class = base_model_class
        self.base_model_params = base_model_params
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.models = []
        self.gammas = []
        self.random_state = random_state  # не забудьте вставить его везде, где у вас возникает рандом
        self.verbose = verbose
        self.early_stopping_rounds = early_stopping_rounds
        self.eval_metric = eval_metric
        self.cat_features = cat_features
        self.ordered_encoding = ordered_encoding
        self.l2 = l2
        self.subsample = subsample
        self.bagging_temperature = bagging_temperature
        self.bootstrap_type = bootstrap_type
        self.rsm = rsm
        self.goss = goss
        self.goss_k = goss_k
        self.quantization_type = quantization_type
        self.nbins = nbins
        self.dart = dart
        self.dropout_rate = dropout_rate
        self.loss = loss
        self.focal_gamma = focal_gamma

        self.history = defaultdict(list)  # {"train_roc_auc": [], "train_loss": [], ...}
        self.sigmoid = expit
        self.loss_fn = self._loss
        self.grad_fn = self._gradient  # Исправьте формулу на правильную.
        self.hess_fn = self._hessian

    @staticmethod
    def _signed_target(y):
        y = np.asarray(y, dtype=float)
        return np.where(y == 0, -1.0, y)

    def _loss_values(self, y, z):
        margin = self._signed_target(y) * np.asarray(z, dtype=float)
        values = np.logaddexp(0.0, -margin)
        if str(self.loss).lower() in ("focal", "focalloss", "focal_loss"):
            values = expit(-margin) ** self.focal_gamma * values
        return values

    def _loss(self, y, z):
        return float(np.mean(self._loss_values(y, z)))

    def _gradient(self, y, z):
        y = self._signed_target(y)
        margin = y * np.asarray(z, dtype=float)
        q = expit(-margin)
        if str(self.loss).lower() in ("focal", "focalloss", "focal_loss"):
            p = expit(margin)
            log_p = -np.logaddexp(0.0, -margin)
            return y * q ** self.focal_gamma * (self.focal_gamma * p * log_p - q)
        return -y * q

    def _hessian(self, y, z):
        y = self._signed_target(y)
        margin = y * np.asarray(z, dtype=float)
        p = expit(margin)
        q = expit(-margin)
        if str(self.loss).lower() in ("focal", "focalloss", "focal_loss"):
            g = self.focal_gamma
            log_p = -np.logaddexp(0.0, -margin)
            return y ** 2 * q ** g * (p * q * (2 * g + 1) + g * p * (q - g * p) * log_p)
        return y ** 2 * p * q

    def _validate_parameters(self):
        if not isinstance(self.n_estimators, (int, np.integer)) or self.n_estimators < 1:
            raise ValueError("n_estimators must be a positive integer")
        if not 0 < self.learning_rate <= 1:
            raise ValueError("learning_rate must belong to (0, 1]")
        if self.early_stopping_rounds is not None and (
            not isinstance(self.early_stopping_rounds, (int, np.integer))
            or self.early_stopping_rounds < 0
        ):
            raise ValueError("early_stopping_rounds must be a nonnegative integer or None")
        if not 0 < self.subsample <= 1 or not 0 < self.rsm <= 1:
            raise ValueError("subsample and rsm must belong to (0, 1]")
        if not 0 < self.goss_k < 1:
            raise ValueError("goss_k must belong to (0, 1)")
        if (
            not np.isfinite(self.bagging_temperature) or self.bagging_temperature < 0
            or not np.isfinite(self.focal_gamma) or self.focal_gamma < 0
        ):
            raise ValueError("bagging_temperature and focal_gamma must be nonnegative")
        if not 0 <= self.dropout_rate <= 1:
            raise ValueError("dropout_rate must belong to [0, 1]")
        if self.l2 is not None and (not np.isfinite(self.l2) or self.l2 < 0):
            raise ValueError("l2 must be nonnegative or None")
        if self.bootstrap_type is not None and str(self.bootstrap_type).lower() not in (
            "bernoulli", "bayesian", "none"
        ):
            raise ValueError("bootstrap_type must be Bernoulli, Bayesian or None")
        if str(self.loss).lower() not in ("bce", "logloss", "focal", "focalloss", "focal_loss"):
            raise ValueError("loss must be BCE or Focal")
        if self.l2 and not self._uses_newton_tree():
            raise ValueError("l2 requires a base model accepting grad_vector and hess_vector")

    def _uses_newton_tree(self):
        parameters = signature(self.base_model_class.fit).parameters
        return "grad_vector" in parameters and "hess_vector" in parameters

    @staticmethod
    def _as_array(X):
        values = X.to_numpy(copy=True) if hasattr(X, "to_numpy") else np.array(X, copy=True)
        if values.ndim != 2 or not values.shape[0] or not values.shape[1]:
            raise ValueError("X must be a nonempty two-dimensional array")
        return values

    def _resolve_cat_features(self, X):
        columns = list(X.columns) if hasattr(X, "columns") else None
        indices = []
        for feature in ([] if self.cat_features is None else self.cat_features):
            if isinstance(feature, str):
                if columns is None or feature not in columns:
                    raise ValueError(f"Unknown categorical feature: {feature}")
                feature = columns.index(feature)
            if not isinstance(feature, (int, np.integer)) or not 0 <= feature < self.n_features_in_:
                raise ValueError(f"Invalid categorical feature index: {feature}")
            indices.append(int(feature))
        return np.unique(indices).astype(int)

    def _fit_preprocessor(self, X, y):
        values = self._as_array(X)
        self.n_features_in_ = values.shape[1]
        if hasattr(X, "columns") and all(isinstance(column, str) for column in X.columns):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        self.cat_features_ = self._resolve_cat_features(X)
        self._native_categories_ = self._uses_newton_tree()
        self.encoder_ = None
        if len(self.cat_features_) and not self._native_categories_:
            self.encoder_ = TargetEncoder(
                cat_features=self.cat_features_, ordered=self.ordered_encoding, prior=0.5
            )
            values = self.encoder_.fit_transform(values, y)
        elif not self._native_categories_:
            values = values.astype(float)
        self.quantizer_ = None
        numeric_features = np.setdiff1d(np.arange(self.n_features_in_), self.cat_features_)
        if self.quantization_type is not None:
            self.quantizer_ = FeatureQuantizer(
                quantization_type=self.quantization_type,
                nbins=self.nbins,
                numerical_features=numeric_features,
                random_state=self.random_state,
            )
            values = self.quantizer_.fit_transform(values, y)
        fill_features = numeric_features if self._native_categories_ else np.arange(self.n_features_in_)
        self._fill_values_ = np.zeros(self.n_features_in_, dtype=float)
        for feature in fill_features:
            column = np.asarray(values[:, feature], dtype=float)
            finite = np.isfinite(column)
            self._fill_values_[feature] = np.median(column[finite]) if finite.any() else 0.0
        return self._fill_numeric(values)

    def _fill_numeric(self, X):
        values = np.array(X, copy=True, dtype=object if self._native_categories_ else float)
        features = (
            np.setdiff1d(np.arange(self.n_features_in_), self.cat_features_)
            if self._native_categories_ else np.arange(self.n_features_in_)
        )
        for feature in features:
            column = np.asarray(values[:, feature], dtype=float)
            values[:, feature] = np.where(np.isfinite(column), column, self._fill_values_[feature])
        return values

    def _transform(self, X):
        values = self._as_array(X)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("The number of features differs from the training data")
        if hasattr(X, "columns") and hasattr(self, "feature_names_in_"):
            if not np.array_equal(np.asarray(X.columns, dtype=object), self.feature_names_in_):
                raise ValueError("Feature names and their order must match the training data")
        if self.encoder_ is not None:
            values = self.encoder_.transform(values)
        if self.quantizer_ is not None:
            values = self.quantizer_.transform(values)
        return self._fill_numeric(values)

    def _cat_fit(self, X, y):
        values = self._as_array(X)
        if not hasattr(self, "n_features_in_"):
            self.n_features_in_ = values.shape[1]
        self.cat_features_ = self._resolve_cat_features(X)
        self.encoder_ = TargetEncoder(self.cat_features_, ordered=self.ordered_encoding, prior=0.5)
        self.encoder_.fit(values, y)
        return self

    def _cat_transform(self, X):
        return self.encoder_.transform(X) if self.encoder_ is not None else self._as_array(X).astype(float)

    def _encode_y(self, y):
        values = np.asarray(y)
        if values.ndim != 1 or not np.isin(values, self.classes_).all():
            raise ValueError("y must contain only the two training classes")
        return np.where(values == self.classes_[1], 1.0, -1.0)

    def _reset(self):
        self.models = []
        self.gammas = []
        self.feature_subsets_ = []
        self.history = defaultdict(list)
        self._rng = np.random.default_rng(self.random_state)
        self.trained_iterations_ = 0
        self.n_estimators_ = 0

    def _sample_rows(self, gradients):
        n = len(gradients)
        weights = None
        if self.goss:
            n_large = max(1, min(n, int(np.ceil(self.goss_k * n))))
            high = np.argpartition(np.abs(gradients), n - n_large)[n - n_large:]
            low_mask = np.ones(n, dtype=bool)
            low_mask[high] = False
            low = np.flatnonzero(low_mask)
            low = low[self._rng.random(len(low)) < self.subsample]
            indices = np.concatenate((high, low))
            weights = np.concatenate((np.ones(len(high)), np.full(len(low), 1.0 / self.subsample)))
        elif str(self.bootstrap_type).lower() == "bernoulli":
            indices = np.flatnonzero(self._rng.random(n) < self.subsample)
            if not len(indices):
                indices = np.array([self._rng.integers(n)])
        else:
            indices = np.arange(n)
            if str(self.bootstrap_type).lower() == "bayesian":
                uniform = np.maximum(self._rng.random(n), np.finfo(float).tiny)
                weights = (-np.log(uniform)) ** self.bagging_temperature
        self._sample_indices_ = indices.copy()
        self._sample_weights_ = np.ones(len(indices)) if weights is None else weights.copy()
        return indices, weights

    def _make_base_model(self, features):
        parameters = {} if self.base_model_params is None else dict(self.base_model_params)
        accepted = signature(self.base_model_class).parameters
        if "random_state" in accepted and parameters.get("random_state") is None:
            parameters["random_state"] = int(self._rng.integers(0, np.iinfo(np.int32).max))
        if "l2" in accepted:
            parameters["l2"] = 0.0 if self.l2 is None else self.l2
        if "cat_features" in accepted:
            parameters["cat_features"] = np.flatnonzero(np.isin(features, self.cat_features_)).tolist()
        return self.base_model_class(**parameters)

    def _fit_base_model(self, model, X, antigradient, hessian, sample_weight):
        accepted = signature(model.fit).parameters
        kwargs = {}
        if sample_weight is not None:
            if "sample_weight" not in accepted:
                raise ValueError("The selected sampling method requires a model supporting sample_weight")
            kwargs["sample_weight"] = sample_weight
        if "grad_vector" in accepted and "hess_vector" in accepted:
            model.fit(X, grad_vector=antigradient, hess_vector=hessian, **kwargs)
        else:
            model.fit(X, antigradient, **kwargs)

    def _raw_predict(self, X):
        predictions = np.zeros(X.shape[0], dtype=float)
        for model, gamma, features in zip(self.models, self.gammas, self.feature_subsets_):
            if gamma:
                predictions += self.learning_rate * gamma * model.predict(X[:, features])
        return predictions

    def _record_metrics(self, prefix, y, predictions):
        values = {
            prefix + "_loss": self.loss_fn(y, predictions),
            prefix + "_roc_auc": (
                roc_auc_score(y == 1, predictions) if np.unique(y).size == 2 else np.nan
            ),
        }
        for key, value in values.items():
            if isinstance(self.history[key], np.ndarray):
                self.history[key] = self.history[key].tolist()
            self.history[key].append(float(value))

    def partial_fit(self, X: np.ndarray, y: np.ndarray, classes=None, _preprocessed=False):
        if not hasattr(self, "classes_"):
            self._validate_parameters()
            self._reset()
            self.classes_ = np.unique(y if classes is None else classes)
            if len(self.classes_) != 2:
                raise ValueError("BoostingClassifier requires exactly two classes")
            signed_y = self._encode_y(y)
            values = self._fit_preprocessor(X, signed_y)
            self._train_predictions_ = np.zeros(len(signed_y))
            self._raw_training_input_ = X
            self._training_values_ = values
        elif _preprocessed:
            values = X
            signed_y = np.asarray(y, dtype=float)
        else:
            same_training_data = X is self._raw_training_input_
            values = self._training_values_ if same_training_data else self._transform(X)
            signed_y = self._encode_y(y)
            if not same_training_data or len(signed_y) != len(self._train_predictions_):
                self._train_predictions_ = self._raw_predict(values)
            self._raw_training_input_ = X
            self._training_values_ = values
        if len(signed_y) != values.shape[0]:
            raise ValueError("X and y must contain the same number of rows")
        old_predictions = self._train_predictions_.copy()
        dropped = np.array([], dtype=int)
        dropped_predictions = np.zeros(len(signed_y))
        if self.dart and self.models and self.dropout_rate > 0:
            dropped = np.flatnonzero(self._rng.random(len(self.models)) < self.dropout_rate)
            if not len(dropped):
                dropped = np.array([self._rng.integers(len(self.models))])
            for index in dropped:
                dropped_predictions += self.learning_rate * self.gammas[index] * self.models[index].predict(
                    values[:, self.feature_subsets_[index]]
                )
        working_predictions = old_predictions - dropped_predictions
        antigradient = -self.grad_fn(signed_y, working_predictions)
        hessian = (
            np.clip(self.hess_fn(signed_y, working_predictions), 1e-8, None)
            if self.l2 else np.ones(len(signed_y))
        )
        indices, sample_weight = self._sample_rows(antigradient)
        features = np.flatnonzero(self._rng.random(values.shape[1]) < self.rsm)
        if not len(features):
            features = np.array([self._rng.integers(values.shape[1])])
        model = self._make_base_model(features)
        self._fit_base_model(
            model, values[indices][:, features], antigradient[indices], hessian[indices], sample_weight
        )
        new_predictions = np.asarray(model.predict(values[:, features]), dtype=float)
        gamma = 1.0 if self.l2 else self._find_optimal_gamma(
            signed_y, working_predictions, new_predictions
        )
        changes = []
        if len(dropped):
            k = len(dropped)
            for index in dropped:
                previous = self.gammas[index]
                self.gammas[index] *= k / (k + 1)
                changes.append((int(index), self.gammas[index] - previous))
            gamma /= k + 1
            self._train_predictions_ = old_predictions - dropped_predictions / (k + 1)
        else:
            self._train_predictions_ = old_predictions
        self.models.append(model)
        self.gammas.append(float(gamma))
        self.feature_subsets_.append(features)
        self._train_predictions_ += self.learning_rate * gamma * new_predictions
        self._last_dropped_indices_ = dropped.copy()
        self._last_weight_changes_ = changes
        self.n_estimators_ = len(self.models)
        self.trained_iterations_ += 1
        self._record_metrics("train", signed_y, self._train_predictions_)
        return self

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, eval_set=None, use_best_model=False):
        self._validate_parameters()
        self._reset()
        self.classes_ = np.unique(y_train)  # не рекомендуется убирать, нужно для калибровки
        if len(self.classes_) != 2:
            raise ValueError("BoostingClassifier requires exactly two classes")
        signed_y = self._encode_y(y_train)
        values = self._fit_preprocessor(X_train, signed_y)
        if len(signed_y) != len(values):
            raise ValueError("X and y must contain the same number of rows")
        train_predictions = np.zeros(len(values))
        self._train_predictions_ = train_predictions
        self._raw_training_input_ = X_train
        self._training_values_ = values
        valid_values = valid_y = None
        if eval_set is not None:
            if len(eval_set) != 2:
                raise ValueError("eval_set must be a pair (X_valid, y_valid)")
            valid_values = self._transform(eval_set[0])
            valid_y = self._encode_y(eval_set[1])
            if len(valid_values) != len(valid_y):
                raise ValueError("Validation X and y must contain the same number of rows")
            self._valid_predictions_ = np.zeros(len(valid_y))
        if self.early_stopping_rounds and eval_set is None:
            raise ValueError("early stopping requires eval_set")
        metric = self.eval_metric or ("valid_roc_auc" if eval_set is not None else "train_loss")
        if metric in ("roc_auc", "loss"):
            metric = ("valid_" if eval_set is not None else "train_") + metric
        if metric.startswith("val_"):
            metric = "valid_" + metric[4:]
        available = {"train_loss", "train_roc_auc"}
        if eval_set is not None:
            available.update(("valid_loss", "valid_roc_auc"))
        if metric not in available:
            raise ValueError(f"Unknown or unavailable eval_metric: {metric}")
        maximize = "roc_auc" in metric
        self.best_score_ = -np.inf if maximize else np.inf
        self.best_iteration_ = 0
        self._best_gammas_ = None
        rounds_without_improvement = 0
        estimator_range = range(self.n_estimators)
        if self.verbose:
            estimator_range = tqdm(estimator_range)
        for iteration in estimator_range:
            self.partial_fit(values, signed_y, _preprocessed=True)
            if valid_values is not None:
                for index, change in self._last_weight_changes_:
                    self._valid_predictions_ += self.learning_rate * change * self.models[index].predict(
                        valid_values[:, self.feature_subsets_[index]]
                    )
                self._valid_predictions_ += self.learning_rate * self.gammas[-1] * self.models[-1].predict(
                    valid_values[:, self.feature_subsets_[-1]]
                )
                self._record_metrics("valid", valid_y, self._valid_predictions_)
            score = self.history[metric][-1]
            improvement = score > self.best_score_ + 1e-12 if maximize else score < self.best_score_ - 1e-12
            if improvement or self._best_gammas_ is None:
                self.best_score_ = score
                self.best_iteration_ = iteration
                self._best_gammas_ = np.asarray(self.gammas, dtype=float).copy()
                rounds_without_improvement = 0
            else:
                rounds_without_improvement += 1
            if self.early_stopping_rounds and rounds_without_improvement >= self.early_stopping_rounds:
                break
        if use_best_model:
            end = self.best_iteration_ + 1
            self.models = self.models[:end]
            self.gammas = self._best_gammas_.tolist()
            self.feature_subsets_ = self.feature_subsets_[:end]
            self.n_estimators_ = len(self.models)
            self._train_predictions_ = self._raw_predict(values)
            if valid_values is not None:
                self._valid_predictions_ = self._raw_predict(valid_values)
        # чтобы было удобнее смотреть
        for key in self.history:
            self.history[key] = np.array(self.history[key])
        return self

    def decision_function(self, X):
        check_is_fitted(self, "classes_")
        return self._raw_predict(self._transform(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        positive = self.sigmoid(self.decision_function(X))
        return np.column_stack((1 - positive, positive))

    def predict(self, X):
        return self.classes_[(self.decision_function(X) >= 0).astype(int)]

    def _find_optimal_gamma(self, y, old_predictions, new_predictions) -> float:
        gammas = np.linspace(start=0, stop=1, num=100)
        if str(self.loss).lower() in ("bce", "logloss"):
            left, right = 0, len(gammas) - 1
            while left < right:
                middle = (left + right) // 2
                derivative = np.mean(
                    self.grad_fn(y, old_predictions + gammas[middle] * new_predictions) * new_predictions
                )
                if derivative >= 0:
                    right = middle
                else:
                    left = middle + 1
            candidates = np.unique([max(0, left - 1), left])
            losses = [self.loss_fn(y, old_predictions + gammas[index] * new_predictions) for index in candidates]
            return float(gammas[candidates[np.argmin(losses)]])
        losses = [
            self.loss_fn(y, old_predictions + gamma * new_predictions)
            for gamma in gammas
        ]
        return float(gammas[np.argmin(losses)])

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        signed_y = self._encode_y(y)
        return roc_auc_score(signed_y == 1, self.decision_function(X))

    def plot_history(self, keys, ax=None):
        import matplotlib.pyplot as plt

        if isinstance(keys, str):
            keys = [keys]
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 4))
        for key in keys:
            if key not in self.history:
                raise KeyError(key)
            ax.plot(np.arange(1, len(self.history[key]) + 1), self.history[key], label=key)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Metric")
        ax.legend()
        return ax

    def get_feature_importance(self, X=None, y=None, type="split"):
        check_is_fitted(self, "classes_")
        importance = np.zeros(self.n_features_in_)
        if type == "split":
            for model, gamma, features in zip(self.models, self.gammas, self.feature_subsets_):
                if not hasattr(model, "feature_importances_"):
                    raise ValueError("The base model does not expose feature_importances_")
                importance[features] += abs(gamma) * np.maximum(model.feature_importances_, 0)
        elif type == "gain":
            if X is None or y is None:
                raise ValueError("gain importance requires both X and y")
            values = self._transform(X)
            signed_y = self._encode_y(y)
            if len(values) != len(signed_y):
                raise ValueError("X and y must contain the same number of rows")
            raw = np.zeros(len(values))
            for model, gamma, features in zip(self.models, self.gammas, self.feature_subsets_):
                coefficient = self.learning_rate * gamma
                if not coefficient:
                    continue
                if not hasattr(model, "tree_") or not hasattr(model, "decision_path"):
                    raise ValueError("gain importance requires sklearn-style decision trees")
                local_X = values[:, features]
                tree = model.tree_
                paths = model.decision_path(local_X).tocsc()
                node_values = tree.value.reshape(tree.node_count, -1)[:, 0]
                for node in np.flatnonzero(tree.feature >= 0):
                    gain = 0.0
                    for child in (tree.children_left[node], tree.children_right[node]):
                        rows = paths.indices[paths.indptr[child]:paths.indptr[child + 1]]
                        parent_loss = self._loss_values(signed_y[rows], raw[rows] + coefficient * node_values[node])
                        child_loss = self._loss_values(signed_y[rows], raw[rows] + coefficient * node_values[child])
                        gain += np.sum(parent_loss - child_loss)
                    importance[features[tree.feature[node]]] += max(0.0, gain)
                raw += coefficient * model.predict(local_X)
        else:
            raise ValueError("type must be split or gain")
        total = importance.sum()
        return importance / total if total else importance

    @property
    def feature_importances_(self):
        return self.get_feature_importance()


Boosting = BoostingClassifier
