"""Memory-Enhanced Dynamic Reward Shaping (MEDS).

Implementation follows the OpenMOSS reference (``Linxi000/MEDS``): KNN assignment on historical
HDBSCAN labels, batch commit + refit, and ``penalty_coef * min(log(cluster_size+1), log_cap)`` penalty.
Paper: Liu et al., arXiv:2604.11297.
"""

from meds.cluster_state import PromptClusterState, classify_with_knn, refit_hdbscan
from meds.features import l2_normalize, logic_feature_from_layer_logits, preprocess_layer_logits
from meds.integration import MEDSRewardShaper
from meds.shaping import (
    MEDSConfig,
    compute_cluster_penalty,
    penalty_from_cluster_size,
    shape_reward,
)

__all__ = [
    "MEDSConfig",
    "MEDSRewardShaper",
    "PromptClusterState",
    "classify_with_knn",
    "compute_cluster_penalty",
    "logic_feature_from_layer_logits",
    "l2_normalize",
    "penalty_from_cluster_size",
    "preprocess_layer_logits",
    "refit_hdbscan",
    "shape_reward",
]
