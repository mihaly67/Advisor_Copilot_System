#!/usr/bin/env python3
"""Standalone unit tests for alpha_lab (strict causality, purge/embargo, SL-before-TP, train-only HMM)."""
import os
import sys
import numpy as np
import pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v8_rl.alpha_lab.stage1_timeframe_physics import _sim_triple_barrier_seq
from btc_v8_rl.alpha_lab.stage2_metalabel_models import (
    BAR_FEATURE_COLS,
    EMBARGO_SEC,
    build_causal_features,
    fit_fold_hmm_train_only,
    frac_diff_ffd,
    purged_embargo_masks,
)


def _make_synth_df(n: int = 1000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dt = pd.date_range("2025-01-01", periods=n, freq="15min", tz="UTC")
    rets = rng.normal(0.0, 0.004, size=n)
    cl = 70000.0 * np.exp(np.cumsum(rets))
    op = np.concatenate(([cl[0]], cl[:-1]))
    hi = np.maximum(op, cl) * (1.0 + np.abs(rng.normal(0.0, 0.002, size=n)))
    lo = np.minimum(op, cl) * (1.0 - np.abs(rng.normal(0.0, 0.002, size=n)))
    vol = rng.integers(50, 500, size=n).astype(np.float64)
    dv = vol * cl
    return pd.DataFrame({
        "dt": dt,
        "ts": dt.astype("datetime64[s, UTC]").astype("int64"),
        "year": dt.year.astype(np.int32),
        "open": op,
        "high": hi,
        "low": lo,
        "close": cl,
        "volume": vol,
        "dollar_val": dv,
    })


def test_frac_diff_ffd_strictly_causal():
    rng = np.random.default_rng(1)
    x = np.cumsum(rng.normal(0.0, 0.01, size=300))
    f1 = frac_diff_ffd(x, d=0.4, width=40)
    x_mut = x.copy()
    x_mut[200:] += 5.0
    f2 = frac_diff_ffd(x_mut, d=0.4, width=40)
    diff = float(np.max(np.abs(f1[:200] - f2[:200])))
    assert diff == 0.0, f"FFD leak detected: {diff}"
    print("PASS test_frac_diff_ffd_strictly_causal")


def test_causal_features_zero_future_leak():
    df = _make_synth_df(1000)
    f1 = build_causal_features(df)
    df_mut = df.copy()
    df_mut.loc[800:, ["open", "high", "low", "close"]] *= 1.5
    df_mut.loc[800:, ["volume", "dollar_val"]] *= 4.0
    f2 = build_causal_features(df_mut)
    max_diff = 0.0
    for col in BAR_FEATURE_COLS:
        a = f1[col].iloc[:800].to_numpy()
        b = f2[col].iloc[:800].to_numpy()
        assert np.all(np.isfinite(a)) and np.all(np.isfinite(b)), f"Non-finite values in {col}"
        d = float(np.max(np.abs(a - b)))
        assert d == 0.0, f"Future leak in feature {col}: max_diff={d}"
        max_diff = max(max_diff, d)
    print(f"PASS test_causal_features_zero_future_leak (max_diff={max_diff})")


def test_purged_embargoed_split_zero_overlap():
    day = 86400
    e_ts = np.arange(0, 100) * day
    x_ts = e_ts + 5 * day
    t_start = 50 * day
    t_end = 80 * day
    tr_m, te_m = purged_embargo_masks(e_ts, x_ts, t_start, t_end, embargo_sec=3 * day)
    assert tr_m.any() and te_m.any()
    assert int(x_ts[tr_m].max()) + 3 * day <= int(e_ts[te_m].min())
    # Ensure boundary events whose exits intrude into embargo are purged
    assert int(e_ts[tr_m].max()) <= 41 * day
    print(f"PASS test_purged_embargoed_split_zero_overlap (max_tr_exit_d={int(x_ts[tr_m].max()//day)}, min_te_entry_d={int(e_ts[te_m].min()//day)})")


def test_pessimistic_triple_barrier_sl_before_tp_and_cost():
    # Long entry at bar 0: close=70000, atr=100, sl=69850, tp=70250
    # Bar 1 spans BOTH SL (69800) AND TP (70300) -> MUST exit at SL!
    high = np.array([70050.0, 70300.0, 70400.0], dtype=np.float64)
    low = np.array([69950.0, 69800.0, 70000.0], dtype=np.float64)
    close = np.array([70000.0, 70100.0, 70200.0], dtype=np.float64)
    ts = np.array([0, 900, 1800], dtype=np.int64)
    atr = np.array([100.0, 100.0, 100.0], dtype=np.float64)
    sig = np.array([1, 0, 0], dtype=np.int8)
    ei, xi, sd, nret, nusd, rsn = _sim_triple_barrier_seq(
        high, low, close, ts, atr, sig, 1.5, 2.5, 2, True, 7.0, 70000.0, 1.5, 0.01
    )
    assert len(ei) == 1
    assert int(rsn[0]) == -1, f"Expected SL (-1), got {rsn[0]}"
    assert int(xi[0]) == 1
    # Expected PnL: (-150 - 7) * 0.01 = -1.57 USD
    assert abs(float(nusd[0]) - (-1.57)) < 1e-9, f"Expected -1.57, got {nusd[0]}"
    print("PASS test_pessimistic_triple_barrier_sl_before_tp_and_cost")


def test_hmm_fit_strictly_train_only():
    df = _make_synth_df(1000)
    feat = build_causal_features(df)
    ts = df["ts"].to_numpy()
    split_ts = int(ts[700])
    m1 = fit_fold_hmm_train_only(feat, ts, split_ts)
    # Mutate future bars >= split_ts wildly — fitted HMM params must be bit-identical!
    df_mut = df.copy()
    df_mut.loc[700:, ["open", "high", "low", "close"]] *= 3.0
    feat_mut = build_causal_features(df_mut)
    m2 = fit_fold_hmm_train_only(feat_mut, ts, split_ts)
    assert float(np.max(np.abs(m1.means_ - m2.means_))) == 0.0
    assert float(np.max(np.abs(m1.transmat_ - m2.transmat_))) == 0.0
    print("PASS test_hmm_fit_strictly_train_only")


def main():
    tests = [
        test_frac_diff_ffd_strictly_causal,
        test_causal_features_zero_future_leak,
        test_purged_embargoed_split_zero_overlap,
        test_pessimistic_triple_barrier_sl_before_tp_and_cost,
        test_hmm_fit_strictly_train_only,
    ]
    for fn in tests:
        fn()
    print(f"\nALL {len(tests)}/{len(tests)} ALPHA LAB UNIT TESTS PASSED")


if __name__ == "__main__":
    main()
