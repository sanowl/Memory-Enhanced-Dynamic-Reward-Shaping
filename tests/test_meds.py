import numpy as np
import pytest

from meds import (
    MEDSConfig,
    MEDSRewardShaper,
    PromptClusterState,
    classify_with_knn,
    compute_cluster_penalty,
    l2_normalize,
    logic_feature_from_layer_logits,
    penalty_from_cluster_size,
    preprocess_layer_logits,
    shape_reward,
)


def test_l2_normalize_vector_unit_length():
    v = np.array([3.0, 4.0])
    u = l2_normalize(v)
    assert abs(np.linalg.norm(u) - 1.0) < 1e-9


def test_preprocess_last_14_from_28():
    logits = np.linspace(0, 1, 28)
    tail = preprocess_layer_logits(logits, use_layer_diff=False, use_last_n_layers=14)
    assert tail.shape == (14,)
    assert np.allclose(tail, logits[-14:])


def test_preprocess_diff_then_tail():
    logits = np.arange(28, dtype=np.float64)
    d = preprocess_layer_logits(logits, use_layer_diff=True, use_last_n_layers=14)
    full_diff = np.diff(logits)
    assert np.allclose(d, full_diff[-14:])


def test_logic_feature_matches_preprocess_default():
    logits = np.linspace(0, 1, 28)
    a = logic_feature_from_layer_logits(logits)
    b = preprocess_layer_logits(logits, use_layer_diff=False, use_last_n_layers=14)
    assert np.allclose(a, b)


def test_penalty_from_cluster_size_clamp():
    cfg = MEDSConfig(penalty_coef=0.1, log_cap=2.0)
    assert abs(penalty_from_cluster_size(3, cfg) - 0.1 * np.log(4.0)) < 1e-9
    huge = penalty_from_cluster_size(1000, cfg)
    assert abs(huge - 0.1 * 2.0) < 1e-9


def test_knn_cluster_size_counts_history_only():
    """KNN uses *historical* labels only; sizes match reference ``layer_logits_utils``."""
    st = PromptClusterState()
    st.vectors = [np.array([1.0, 0.0, 0.0]), np.array([1.01, 0.0, 0.0])]
    st.labels = [0, 0]
    st.k = 1
    cfg = MEDSConfig()
    sz = st.query_cluster_size(np.array([1.005, 0.0, 0.0]), knn_k=cfg.knn_k, knn_metric=cfg.knn_metric)
    assert sz == 2


def test_compute_cluster_penalty_helper():
    cfg = MEDSConfig(penalty_coef=1.0, log_cap=10.0)
    base = np.ones(14, dtype=np.float64)
    hist = [base.copy(), base.copy()]
    pen = compute_cluster_penalty(hist, base.copy(), cfg)
    st = PromptClusterState()
    st.commit_batch([base.copy(), base.copy()],
        min_cluster_size=cfg.min_cluster_size,
        min_samples=cfg.min_samples,
        hdbscan_metric=cfg.hdbscan_metric,
        use_l2_normalize=cfg.use_l2_normalize,
    )
    expected = penalty_from_cluster_size(
        st.query_cluster_size(base.copy(), knn_k=cfg.knn_k, knn_metric=cfg.knn_metric),
        cfg,
    )
    assert abs(pen - expected) < 1e-9


def test_shaper_correct_unchanged():
    shaper = MEDSRewardShaper(MEDSConfig())
    logits = np.zeros(28)
    r = shaper.shaped_reward("p1", 1.0, is_correct=True, raw_layer_logits=logits)
    assert r == 1.0


def test_shaper_batch_order_matches_reference():
    cfg = MEDSConfig(penalty_coef=1.0, log_cap=10.0)
    shaper = MEDSRewardShaper(cfg)
    v = np.linspace(0, 1, 28)
    same = v.copy()
    shaper.commit_incorrect_batch("p", [same, same])
    penalties = shaper.query_penalties_batch("p", [same, same])
    assert penalties[0] == penalties[1]
    assert penalties[0] == penalty_from_cluster_size(2, cfg)
    shaper.commit_incorrect_batch("p", [same, same])
    assert len(shaper._state_wrong("p").vectors) == 4


def test_shape_reward():
    assert shape_reward(1.0, 0.2) == 0.8


def test_classify_with_knn_empty_history_returns_zero():
    assert classify_with_knn([], np.array([], dtype=int), np.zeros(3), k=3) == 0


def test_penalty_negative_cluster_size_raises():
    with pytest.raises(ValueError):
        penalty_from_cluster_size(-1, MEDSConfig())


def test_commit_batch_empty_is_noop():
    st = PromptClusterState()
    st.vectors = [np.array([1.0, 0.0])]
    st.labels = [-1]
    st.k = 0
    st.commit_batch([], min_cluster_size=2, min_samples=1, hdbscan_metric="euclidean", use_l2_normalize=True)
    assert len(st.vectors) == 1 and np.allclose(st.vectors[0], [1.0, 0.0])
    assert st.labels == [-1]


def test_penalty_non_decreasing_before_log_cap():
    cfg = MEDSConfig(penalty_coef=0.1, log_cap=10.0)
    prev = penalty_from_cluster_size(0, cfg)
    for n in range(1, 50):
        cur = penalty_from_cluster_size(n, cfg)
        assert cur >= prev - 1e-12
        prev = cur


def test_commit_batch_rejects_feature_dim_mismatch():
    st = PromptClusterState()
    st.commit_batch([np.zeros(5), np.zeros(5)])
    with pytest.raises(ValueError, match="commit_batch"):
        st.commit_batch([np.zeros(3)])


def test_classify_with_knn_rejects_query_dim_mismatch():
    with pytest.raises(ValueError, match="classify_with_knn"):
        classify_with_knn(
            [np.zeros(4), np.ones(4)],
            np.array([0, 0]),
            np.zeros(3),
            k=2,
        )
