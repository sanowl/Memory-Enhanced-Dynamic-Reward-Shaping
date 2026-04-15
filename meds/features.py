"""Logic feature construction from layer-wise logits (paper Sec. 3.3; recipe/meds/layer_logits_utils.py)."""

from __future__ import annotations

import numpy as np


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Unit L2 norm per row if 2D; single vector if 1D."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        n = float(np.linalg.norm(x))
        return np.asarray(x / max(n, eps), dtype=np.float64)
    if x.ndim == 2:
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        norms = np.maximum(norms, eps)
        return np.asarray(x / norms, dtype=np.float64)
    raise ValueError("Expected 1D or 2D array")


def preprocess_layer_logits(
    layer_logits: np.ndarray | list[float],
    *,
    use_layer_diff: bool = False,
    use_last_n_layers: int | None = 14,
) -> np.ndarray:
    """Match ``recipe/meds/layer_logits_utils.py`` (diff on full vector, then optional last-N tail).

    Vectors stored in memory are **not** L2-normalized; normalization is applied when clustering
    (``sklearn.preprocessing.normalize`` in the reference implementation).
    """
    vec: np.ndarray = np.asarray(layer_logits, dtype=np.float64).reshape(-1)
    if use_layer_diff:
        if len(vec) < 2:
            raise ValueError("use_layer_diff requires at least 2 layer logits")
        vec = np.asarray(np.diff(vec), dtype=np.float64)
    if use_last_n_layers is not None:
        if len(vec) >= use_last_n_layers:
            vec = np.asarray(vec[-use_last_n_layers:], dtype=np.float64)
    return vec.copy()


def select_last_half_layers(layer_logits: np.ndarray, num_layers: int | None = None) -> np.ndarray:
    """Paper Eq. f(y): layers n = N/2, ..., N (for ablations not used in default recipe)."""
    v = np.asarray(layer_logits, dtype=np.float64).reshape(-1)
    n = num_layers if num_layers is not None else len(v)
    if len(v) != n:
        raise ValueError(f"Expected {n} layer logits, got {len(v)}")
    start = n // 2
    return v[start:].copy()


def aggregate_adjacent_diff(layer_logits: np.ndarray) -> np.ndarray:
    v = np.asarray(layer_logits, dtype=np.float64).reshape(-1)
    if len(v) < 2:
        raise ValueError("Need at least 2 layer logits for differencing")
    return np.diff(v)


def logic_feature_from_layer_logits(
    layer_logits: np.ndarray | list[float],
    *,
    num_layers: int | None = None,
    use_layer_diff: bool = False,
    use_last_n_layers: int | None = 14,
    normalize: bool = False,
) -> np.ndarray:
    """Build feature vector for one rollout (defaults match ``run_meds.sh``: diff off, last 14).

    Set ``normalize=True`` only if you need a unit vector outside the official clustering path.
    """
    if num_layers is not None:
        # Paper §3.3 (latter-half logits). Diff order differs from ``run_meds.sh`` (diff on full depth first).
        v = select_last_half_layers(np.asarray(layer_logits, dtype=np.float64), num_layers=num_layers)
        if use_layer_diff:
            v = aggregate_adjacent_diff(v)
        feat = v
    else:
        feat = preprocess_layer_logits(
            layer_logits,
            use_layer_diff=use_layer_diff,
            use_last_n_layers=use_last_n_layers,
        )
    if normalize:
        feat = l2_normalize(feat)
    return feat
