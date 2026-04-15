"""Per-prompt clustering state matching ``recipe/meds/layer_logits_utils.py``."""

from __future__ import annotations

import hdbscan
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize


def _flat_dim(v: np.ndarray) -> int:
    return int(np.asarray(v, dtype=np.float64).reshape(-1).shape[0])


def _assert_uniform_feature_dim(vectors: list[np.ndarray], *, context: str) -> int:
    if not vectors:
        raise ValueError(f"{context}: vectors must be non-empty")
    d = _flat_dim(vectors[0])
    for i, v in enumerate(vectors[1:], start=1):
        di = _flat_dim(v)
        if di != d:
            raise ValueError(
                f"{context}: inconsistent feature dimension at index {i} ({di} vs {d})"
            )
    return d


def classify_with_knn(
    historical_vectors: list[np.ndarray],
    historical_labels: np.ndarray,
    vec: np.ndarray,
    *,
    k: int = 3,
    metric: str = "cosine",
) -> int:
    """Assign ``vec`` a cluster label by majority vote among k nearest historical points."""
    if len(historical_vectors) == 0:
        return 0
    hist_dim = _assert_uniform_feature_dim(historical_vectors, context="classify_with_knn")
    if _flat_dim(vec) != hist_dim:
        raise ValueError(
            f"classify_with_knn: query dimension {_flat_dim(vec)} != historical {hist_dim}"
        )
    X = np.stack(historical_vectors, axis=0)
    labels = np.asarray(historical_labels, dtype=int)
    k_actual = min(k, len(X))
    nn = NearestNeighbors(n_neighbors=k_actual, metric=metric, algorithm="brute")
    nn.fit(X)
    _, indices = nn.kneighbors(np.asarray(vec, dtype=np.float64).reshape(1, -1))
    nn_labels = labels[indices[0]]
    unique, counts = np.unique(nn_labels, return_counts=True)
    return int(unique[np.argmax(counts)])


def refit_hdbscan(
    vectors: list[np.ndarray],
    *,
    min_cluster_size: int = 2,
    min_samples: int = 1,
    metric: str = "euclidean",
    use_l2_normalize: bool = True,
) -> tuple[list[int], int]:
    """Return (labels per vector, number of non-noise clusters)."""
    if len(vectors) < 2:
        return [-1] * len(vectors), 0
    _assert_uniform_feature_dim(vectors, context="refit_hdbscan")
    X = np.stack(vectors, axis=0)
    X_used = normalize(X, norm="l2") if use_l2_normalize else X
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric=metric,
    )
    labels = clusterer.fit_predict(X_used)
    lab = labels.tolist()
    unique = np.unique(labels)
    non_noise = unique[unique != -1]
    k_clusters = int(len(non_noise))
    return lab, k_clusters


class PromptClusterState:
    """Error memory + HDBSCAN labels for one prompt and one correctness stratum (official ``pid_key``)."""

    def __init__(self) -> None:
        self.vectors: list[np.ndarray] = []
        self.labels: list[int] = []
        self.k: int = 0

    def _has_clustered_labels(self) -> bool:
        return len(self.labels) > 0 and len(self.labels) == len(self.vectors)

    def query_cluster_sizes(
        self,
        new_features: list[np.ndarray],
        *,
        knn_k: int = 3,
        knn_metric: str = "cosine",
    ) -> list[int]:
        """Historical cluster sizes only (reference: before ``_collect_sample`` for this step)."""
        n_hist = len(self.vectors)
        if not self._has_clustered_labels() or n_hist == 0:
            return [0] * len(new_features)
        historical_labels = np.array(self.labels, dtype=int)
        sizes: list[int] = []
        for vec in new_features:
            pred = classify_with_knn(
                self.vectors,
                historical_labels,
                vec,
                k=knn_k,
                metric=knn_metric,
            )
            sizes.append(int(np.sum(historical_labels == pred)))
        return sizes

    def query_cluster_size(
        self,
        new_feature: np.ndarray,
        *,
        knn_k: int = 3,
        knn_metric: str = "cosine",
    ) -> int:
        return self.query_cluster_sizes([new_feature], knn_k=knn_k, knn_metric=knn_metric)[0]

    def commit_batch(
        self,
        new_features: list[np.ndarray],
        *,
        min_cluster_size: int = 2,
        min_samples: int = 1,
        hdbscan_metric: str = "euclidean",
        use_l2_normalize: bool = True,
    ) -> None:
        """Append vectors then refit HDBSCAN (reference: end of ``cluster_and_log`` per pid_key)."""
        if not new_features:
            return
        batch_dim = _assert_uniform_feature_dim(new_features, context="commit_batch")
        if self.vectors and _flat_dim(self.vectors[0]) != batch_dim:
            raise ValueError(
                f"commit_batch: new features dim {batch_dim} != stored {_flat_dim(self.vectors[0])}"
            )
        for v in new_features:
            self.vectors.append(np.asarray(v, dtype=np.float64).reshape(-1).copy())
        self.labels, self.k = refit_hdbscan(
            self.vectors,
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric=hdbscan_metric,
            use_l2_normalize=use_l2_normalize,
        )

    def commit_one(
        self,
        new_feature: np.ndarray,
        *,
        min_cluster_size: int = 2,
        min_samples: int = 1,
        hdbscan_metric: str = "euclidean",
        use_l2_normalize: bool = True,
    ) -> None:
        self.commit_batch(
            [new_feature],
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            hdbscan_metric=hdbscan_metric,
            use_l2_normalize=use_l2_normalize,
        )
