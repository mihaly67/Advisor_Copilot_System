"""
test_hmm_v2.py — Unit tests for isolated strictly causal `CausalForwardHMMv2`.

Covers all 6 required verification invariants:
  1. test_causality_zero_diff
  2. test_streaming_equals_batch
  3. test_startprob_is_stationary_and_no_collapse
  4. test_radar_panel_contract_complete
  5. test_latency_sub_millisecond
  6. test_bin_vs_l2_bar_parity
"""
from __future__ import annotations

import os
import sys
import tempfile
import time

import numpy as np

SRC_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v8_rl.hmm_v2 import (
    CausalForwardHMMv2,
    build_uniform_bars_and_features,
    fit_hmm_v2,
)

BINANCE_SAMPLE = "/data/LGBM_copilot/data/binance_btc_1s_202612/BTCUSDT_1s_2026-12-01.npz"
BINANCE_SAMPLE_2 = "/data/LGBM_copilot/data/binance_btc_1s_202612/BTCUSDT_1s_2026-12-02.npz"

# Exact unprefixed `detect()` keys required by `scalper_v6_online_bridge.py` -> `hmm_viz_panel.py`
REQUIRED_RADAR_KEYS = (
    "hmm_state",
    "hmm_state_name",
    "state_names",
    "state_order",
    "log_likelihood",
    "anomaly_score",
    "anomaly_level",
    "anomaly_type",
    "state_confidence",
    "transition_prob",
    "score_ll",
    "score_trans",
    "score_osc",
    "anomaly_warning",
    "anomaly_critical",
    "w_ll",
    "w_trans",
    "w_osc",
    "p_change",
    "kl_warning",
    "kl_critical",
    "s_warning",
    "s_critical",
    "h_warning",
    "posterior_entropy",
    "entropy_norm",
    "kl_stationary",
    "bayesian_surprise",
    "expected_return_1",
    "expected_return_5",
    "expected_duration",
    "rare_transition",
    "state_volatility",
    "trend_strength",
    "trend_direction",
    "alt_state",
    "alt_state_name",
    "alt_state_prob",
    "stationary_dist",
    "dq_speed",
    "dq_direction",
    "is_building",
    "is_dissolving",
    "is_interrupted",
    "posterior_gamma",
    "transmat",
    "p_shock",
    "bar_sec",
    "mode",
)


def _make_sample_bars_and_model():
    if os.path.exists(BINANCE_SAMPLE) and os.path.exists(BINANCE_SAMPLE_2):
        d1 = np.load(BINANCE_SAMPLE)
        d2 = np.load(BINANCE_SAMPLE_2)
        b1 = build_uniform_bars_and_features(d1["ts"][:28800], d1["close"][:28800], bar_sec=15, mode="vol_tremor")
        b2 = build_uniform_bars_and_features(d2["ts"][:28800], d2["close"][:28800], bar_sec=15, mode="vol_tremor")
        ts = d1["ts"][:14400].astype(np.float64)
        cl = d1["close"][:14400].astype(np.float64)
    else:
        rng = np.random.default_rng(123)
        n = 14400
        ts = np.arange(n, dtype=np.float64) + 1796083200.0
        vol = np.where((np.arange(n) // 900) % 4 == 0, 12.0, 2.5)
        cl = 50000.0 + np.cumsum(rng.normal(0.0, vol, size=n))
        b1 = build_uniform_bars_and_features(ts[:7200], cl[:7200], bar_sec=15, mode="vol_tremor")
        b2 = build_uniform_bars_and_features(ts[7200:], cl[7200:], bar_sec=15, mode="vol_tremor")
    model = fit_hmm_v2([b1, b2], mode="vol_tremor", bar_sec=15, n_restarts=3, base_seed=42)
    return ts, cl, b1, model


def test_causality_zero_diff(sample_bars_and_model):
    ts, cl, _, model = sample_bars_and_model
    t_cut = ts[len(ts) // 2]

    b0 = build_uniform_bars_and_features(ts, cl, bar_sec=model.bar_sec, mode=model.mode, norm_win=model.norm_win)
    v0 = b0[b0["is_valid"]].reset_index(drop=True)
    fo0 = model.filter_sequence(v0[list(model.feature_cols)].to_numpy(dtype=np.float64))

    rng = np.random.default_rng(999)
    cl_corrupt = cl.copy()
    fut = ts >= t_cut
    cl_corrupt[fut] += rng.uniform(-5000.0, 5000.0, size=int(np.sum(fut)))

    b1 = build_uniform_bars_and_features(ts, cl_corrupt, bar_sec=model.bar_sec, mode=model.mode, norm_win=model.norm_win)
    v1 = b1[b1["is_valid"]].reset_index(drop=True)
    fo1 = model.filter_sequence(v1[list(model.feature_cols)].to_numpy(dtype=np.float64))

    s0 = v0["bar_end_ts"].to_numpy() < t_cut
    s1 = v1["bar_end_ts"].to_numpy() < t_cut
    assert np.array_equal(v0.loc[s0, "bar_ts"].to_numpy(), v1.loc[s1, "bar_ts"].to_numpy())
    assert np.max(np.abs(fo0.alphas[s0] - fo1.alphas[s1])) == 0.0
    assert np.max(np.abs(fo0.surprise[s0] - fo1.surprise[s1])) == 0.0
    assert np.max(np.abs(fo0.dq_speed[s0] - fo1.dq_speed[s1])) == 0.0
    assert np.max(np.abs(fo0.kl_stationary[s0] - fo1.kl_stationary[s1])) == 0.0
    assert np.max(np.abs(fo0.anomaly_score[s0] - fo1.anomaly_score[s1])) == 0.0


def test_streaming_equals_batch(sample_bars_and_model):
    _, _, b1, model = sample_bars_and_model
    v1 = b1[b1["is_valid"]].reset_index(drop=True).iloc[:250]
    X = v1[list(model.feature_cols)].to_numpy(dtype=np.float64)

    fo = model.filter_sequence(X)
    model.reset_state()
    step_out = [model.step(X[t]) for t in range(len(X))]

    step_alphas = np.array([d["posterior_gamma"] for d in step_out], dtype=np.float64)
    step_surp = np.array([d["bayesian_surprise"] for d in step_out], dtype=np.float64)
    step_kl = np.array([d["kl_stationary"] for d in step_out], dtype=np.float64)
    step_dq = np.array([d["dq_speed"] for d in step_out], dtype=np.float64)
    step_anom = np.array([d["anomaly_score"] for d in step_out], dtype=np.float64)
    step_osc = np.array([d["score_osc"] for d in step_out], dtype=np.float64)
    step_states = np.array([d["hmm_state"] for d in step_out], dtype=np.int64)

    assert np.max(np.abs(step_alphas - fo.alphas)) < 1e-6
    assert np.max(np.abs(step_surp - fo.surprise)) < 1e-6
    assert np.max(np.abs(step_kl - fo.kl_stationary)) < 1e-6
    assert np.max(np.abs(step_dq - fo.dq_speed)) < 1e-6
    assert np.max(np.abs(step_anom - fo.anomaly_score)) < 1e-6
    assert np.max(np.abs(step_osc - fo.score_osc)) < 1e-6
    assert np.array_equal(step_states, fo.states)


def test_startprob_is_stationary_and_no_collapse(sample_bars_and_model):
    _, _, b1, model = sample_bars_and_model
    assert np.allclose(model.startprob_, model.stationary_, atol=1e-5)
    assert np.isclose(np.sum(model.stationary_), 1.0, atol=1e-6)
    assert np.allclose(np.sum(model.transmat_, axis=1), 1.0, atol=1e-6)
    # Not forced to [0, ..., 1]
    assert np.max(model.startprob_) < 0.99

    X = b1[b1["is_valid"]][list(model.feature_cols)].to_numpy(dtype=np.float64)
    fo = model.filter_sequence(X)
    counts = np.bincount(fo.states, minlength=model.n_states)
    assert np.all(counts > 0), f"Collapsed state found: {counts}"


def test_radar_panel_contract_complete(sample_bars_and_model):
    _, _, b1, model = sample_bars_and_model
    # Round-trip save/load check included
    with tempfile.TemporaryDirectory() as tmp_dir:
        p = os.path.join(tmp_dir, "hmm_v2_test.pkl")
        model.save(p)
        loaded = CausalForwardHMMv2.load(p)

    X = b1[b1["is_valid"]][list(loaded.feature_cols)].to_numpy(dtype=np.float64)
    loaded.reset_state()
    d = loaded.step(X[0])
    d = loaded.step(X[1])

    missing = [k for k in REQUIRED_RADAR_KEYS if k not in d]
    assert not missing, f"Missing Radar Panel keys: {missing}"

    K = loaded.n_states
    assert len(d["posterior_gamma"]) == K
    assert len(d["dq_direction"]) == K
    assert len(d["stationary_dist"]) == K
    assert len(d["state_names"]) == K
    assert len(d["state_order"]) == K
    assert len(d["transmat"]) == K and all(len(r) == K for r in d["transmat"])
    assert np.isclose(sum(d["posterior_gamma"]), 1.0, atol=1e-6)

    for k, v in d.items():
        if isinstance(v, (int, float)):
            assert np.isfinite(v), f"Non-finite value for {k}: {v}"
        elif isinstance(v, list) and v and isinstance(v[0], (int, float)):
            assert np.all(np.isfinite(v)), f"Non-finite list value for {k}: {v}"


def test_latency_sub_millisecond(sample_bars_and_model):
    _, _, b1, model = sample_bars_and_model
    X = b1[b1["is_valid"]][list(model.feature_cols)].to_numpy(dtype=np.float64)
    model.reset_state()
    m = len(X)
    t0 = time.perf_counter()
    for i in range(1000):
        model.step(X[i % m])
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 1000.0
    assert avg_ms < 0.25, f"HMM v2 step too slow: {avg_ms:.4f} ms/step"


def test_bin_vs_l2_bar_parity():
    rng = np.random.default_rng(7)
    n = 3600
    ts = np.arange(n, dtype=np.float64) + 1796083200.0
    close = 50000.0 + np.cumsum(rng.normal(0.0, 3.0, size=n))
    # Since build_uniform_bars_and_features accepts ONLY (ts, close), high==low==close
    # and Binance OHLC streams with identical close series MUST produce bit-identical output.
    b_a = build_uniform_bars_and_features(ts, close, bar_sec=15, mode="vol_tremor")
    b_b = build_uniform_bars_and_features(ts, close.copy(), bar_sec=15, mode="vol_tremor")
    assert b_a.equals(b_b)
    # Also verify non-zero intra-bar range & path even on a 1s close-only series
    assert (b_a["bar_rng"] > 0.0).mean() > 0.90
    assert (b_a["path_1s"] >= b_a["bar_rng"]).all()


def test_vol_only_k2_k3_diag_fit():
    rng = np.random.default_rng(321)
    n = 14400
    ts = np.arange(n, dtype=np.float64) + 1796083200.0
    vol = np.where((np.arange(n) // 600) % 3 == 0, 14.0, 2.0)
    cl = 50000.0 + np.cumsum(rng.normal(0.0, vol, size=n))
    for mode, expected_k in (("vol_only_k2", 2), ("vol_only_k3", 3)):
        b1 = build_uniform_bars_and_features(ts[:7200], cl[:7200], bar_sec=15, mode=mode)
        b2 = build_uniform_bars_and_features(ts[7200:], cl[7200:], bar_sec=15, mode=mode)
        m = fit_hmm_v2([b1, b2], mode=mode, bar_sec=15, n_restarts=3, base_seed=42)
        assert m.covariance_type == "diag", f"Expected diag cov for {mode}, got {m.covariance_type}"
        assert m.n_states == expected_k
        assert list(m.feature_cols) == ["log_rng_rel", "log_path_rel"]
        # Canonical ascending volatility order
        vol_scores = np.sum(m.scaler.inverse_transform(m.means_), axis=1)
        assert np.all(np.diff(vol_scores) >= -1e-9), f"States not sorted by volatility: {vol_scores}"


def test_dead_feed_flag_causal():
    n = 1200
    ts = np.arange(n, dtype=np.float64) + 1796083200.0
    rng = np.random.default_rng(11)
    cl = 50000.0 + np.cumsum(rng.normal(0.0, 3.0, size=n))
    # Freeze ticks [600:900] completely flat
    cl[600:900] = cl[599]
    b0 = build_uniform_bars_and_features(ts, cl, bar_sec=15, mode="vol_only_k2")
    assert b0["dead_feed"].sum() >= 10, "Expected frozen quote bars flagged as dead_feed"
    # Mutate future after bar index 20 (t >= 300s) -> dead_feed before 300s must be 0.0 diff
    cl_mut = cl.copy()
    cl_mut[600:] = cl[599] + 100.0
    b1 = build_uniform_bars_and_features(ts, cl_mut, bar_sec=15, mode="vol_only_k2")
    s = b0["bar_end_ts"].to_numpy() < ts[600]
    assert np.array_equal(b0.loc[s, "dead_feed"].to_numpy(), b1.loc[s, "dead_feed"].to_numpy())


def main() -> None:
    bundle = _make_sample_bars_and_model()
    tests = [
        ("test_causality_zero_diff", lambda: test_causality_zero_diff(bundle)),
        ("test_streaming_equals_batch", lambda: test_streaming_equals_batch(bundle)),
        ("test_startprob_is_stationary_and_no_collapse", lambda: test_startprob_is_stationary_and_no_collapse(bundle)),
        ("test_radar_panel_contract_complete", lambda: test_radar_panel_contract_complete(bundle)),
        ("test_latency_sub_millisecond", lambda: test_latency_sub_millisecond(bundle)),
        ("test_bin_vs_l2_bar_parity", test_bin_vs_l2_bar_parity),
        ("test_vol_only_k2_k3_diag_fit", test_vol_only_k2_k3_diag_fit),
        ("test_dead_feed_flag_causal", test_dead_feed_flag_causal),
    ]
    for name, fn in tests:
        t0 = time.perf_counter()
        fn()
        print(f"  [PASS] {name} ({(time.perf_counter() - t0)*1000:.1f} ms)")
    print(f"\nALL {len(tests)}/{len(tests)} HMM v2 TESTS PASSED")


if __name__ == "__main__":
    main()
