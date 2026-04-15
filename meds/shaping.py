"""Cluster-size penalty matching ``verl/trainer/ppo/core_algos.py`` MEDS advantage (paper Sec. 3.4)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MEDSConfig:
    """Hyperparameters aligned with ``recipe/meds/run_meds.sh`` and ``core_algos.compute_grpo_cluster_...``.

    Penalty on incorrect samples: ``penalty_coef * min(log(cluster_size + 1), log_cap)``.
    With ``log_cap=2``, this matches ``torch.clamp(..., max=2)`` in the reference code and corresponds to
    paper ``min(α log(|C_k|+1), β)`` when ``β = α · log_cap`` (e.g. α=0.1, β=0.2).
    """

    penalty_coef: float = 0.1
    log_cap: float = 2.0
    min_cluster_size: int = 2
    min_samples: int = 1
    hdbscan_metric: str = "euclidean"
    use_l2_normalize: bool = True
    knn_k: int = 3
    knn_metric: str = "cosine"
    use_layer_diff: bool = False
    use_last_n_layers: int | None = 14

    @staticmethod
    def qwen3_8b() -> MEDSConfig:
        return MEDSConfig(penalty_coef=0.02, log_cap=2.0)

    @staticmethod
    def qwen_small_math() -> MEDSConfig:
        return MEDSConfig(penalty_coef=0.1, log_cap=2.0)


def penalty_from_cluster_size(cluster_size: int, config: MEDSConfig | None = None) -> float:
    """Scalar subtracted from verifiable reward for one incorrect rollout (paper ``penalty`` term)."""
    cfg = config or MEDSConfig()
    if cluster_size < 0:
        raise ValueError("cluster_size must be non-negative")
    log_term = float(np.log(int(cluster_size) + 1.0))
    log_term = min(log_term, cfg.log_cap)
    return float(cfg.penalty_coef * log_term)


def shape_reward(base_reward: float, penalty: float) -> float:
    """Outcome reward used in simple APIs: ``tilde r = r - penalty`` (paper Sec. 3.4)."""
    return float(base_reward) - float(penalty)


def compute_cluster_penalty(
    history_features: list[np.ndarray],
    current_feature: np.ndarray,
    config: MEDSConfig | None = None,
    **_: object,
) -> float:
    """Rebuild memory from ``history_features`` only, then KNN-size the current point (single-rollout helper).

    ``history_features`` and ``current_feature`` must already match :func:`meds.features.preprocess_layer_logits`
    output (same as vectors stored by :class:`meds.integration.MEDSRewardShaper`), not raw model logits.
    """
    from meds.cluster_state import PromptClusterState

    st = PromptClusterState()
    if history_features:
        st.commit_batch(list(history_features), **(_hdbscan_kw(config)))
    cluster_size = st.query_cluster_size(np.asarray(current_feature, dtype=np.float64), **(_knn_kw(config)))
    return penalty_from_cluster_size(cluster_size, config)


def _hdbscan_kw(cfg: MEDSConfig | None) -> dict:
    c = cfg or MEDSConfig()
    return dict(
        min_cluster_size=c.min_cluster_size,
        min_samples=c.min_samples,
        hdbscan_metric=c.hdbscan_metric,
        use_l2_normalize=c.use_l2_normalize,
    )


def _knn_kw(cfg: MEDSConfig | None) -> dict:
    c = cfg or MEDSConfig()
    return dict(knn_k=c.knn_k, knn_metric=c.knn_metric)
