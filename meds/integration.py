"""Training-loop helpers mirroring ``recipe/meds/layer_logits_utils.cluster_and_log`` order of operations."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from meds.cluster_state import PromptClusterState
from meds.features import preprocess_layer_logits
from meds.shaping import MEDSConfig, penalty_from_cluster_size, shape_reward


class MEDSRewardShaper:
    """Paper-faithful MEDS for incorrect rollouts: KNN cluster size on history, then commit + HDBSCAN refit."""

    def __init__(self, config: MEDSConfig | None = None) -> None:
        self.config = config or MEDSConfig()
        self._wrong_states: dict[str, PromptClusterState] = {}

    def _state_wrong(self, prompt_id: str) -> PromptClusterState:
        if prompt_id not in self._wrong_states:
            self._wrong_states[prompt_id] = PromptClusterState()
        return self._wrong_states[prompt_id]

    def _preprocess(self, raw_layer_logits: np.ndarray | list[float]) -> np.ndarray:
        return preprocess_layer_logits(
            raw_layer_logits,
            use_layer_diff=self.config.use_layer_diff,
            use_last_n_layers=self.config.use_last_n_layers,
        )

    def _hdbscan_kw(self) -> dict:
        return dict(
            min_cluster_size=self.config.min_cluster_size,
            min_samples=self.config.min_samples,
            hdbscan_metric=self.config.hdbscan_metric,
            use_l2_normalize=self.config.use_l2_normalize,
        )

    def _knn_kw(self) -> dict:
        return dict(knn_k=self.config.knn_k, knn_metric=self.config.knn_metric)

    def shaped_reward(
        self,
        prompt_id: str,
        base_reward: float,
        *,
        is_correct: bool,
        raw_layer_logits: np.ndarray | list[float],
    ) -> float:
        """Incorrect: subtract ``penalty_coef * min(log(cluster_size+1), log_cap)`` (reference MEDS / paper)."""
        if is_correct:
            return float(base_reward)
        feat = self._preprocess(raw_layer_logits)
        st = self._state_wrong(prompt_id)
        cluster_size = st.query_cluster_size(feat, **self._knn_kw())
        penalty = penalty_from_cluster_size(cluster_size, self.config)
        return shape_reward(base_reward, penalty)

    def commit_incorrect(
        self,
        prompt_id: str,
        raw_layer_logits: np.ndarray | list[float],
    ) -> None:
        """Append one incorrect feature and refit HDBSCAN (call after the rollout is consumed)."""
        self.commit_incorrect_batch(prompt_id, [raw_layer_logits])

    def commit_incorrect_batch(
        self,
        prompt_id: str,
        raw_layer_logits_list: Sequence[np.ndarray | list[float]],
    ) -> None:
        """Append a batch of incorrect rollouts for one prompt, then a single HDBSCAN refit (matches verl)."""
        st = self._state_wrong(prompt_id)
        feats = [self._preprocess(x) for x in raw_layer_logits_list]
        st.commit_batch(feats, **self._hdbscan_kw())

    def query_penalties_batch(
        self,
        prompt_id: str,
        raw_layer_logits_list: Sequence[np.ndarray | list[float]],
    ) -> list[float]:
        """Historical cluster sizes for a minibatch **before** ``commit_incorrect_batch``."""
        st = self._state_wrong(prompt_id)
        feats = [self._preprocess(x) for x in raw_layer_logits_list]
        sizes = st.query_cluster_sizes(feats, **self._knn_kw())
        return [penalty_from_cluster_size(s, self.config) for s in sizes]

    def clear_prompt(self, prompt_id: str) -> None:
        self._wrong_states.pop(prompt_id, None)

    def clear_all(self) -> None:
        self._wrong_states.clear()
