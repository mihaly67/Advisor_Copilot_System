#!/usr/bin/env python3
"""Standalone unit tests for TICKET-01 (`btc_v9_guerrilla`)."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v9_guerrilla.bundle import Guerrilla5mBundle, fit_v9_bundle
from btc_v9_guerrilla.eval_ticket01 import _sim_guerrilla_1s_bidask_kernel, compute_usd_risk_metrics
from btc_v9_guerrilla.features import BAR_PRICE_COLS, build_v9_5m_features, compute_donchian_fade_signal


def _make_synth_5m(n: int = 1600, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dt = pd.date_range("2025-01-01", periods=n, freq="5min", tz="UTC")
    rets = rng.normal(0.0, 0.0025, size=n)
    cl = 70000.0 * np.exp(np.cumsum(rets))
    op = np.concatenate(([cl[0]], cl[:-1]))
    hi = np.maximum(op, cl) * (1.0 + np.abs(rng.normal(0.0, 0.0012, size=n)))
    lo = np.minimum(op, cl) * (1.0 - np.abs(rng.normal(0.0, 0.0012, size=n)))
    ts = dt.as_unit("s").astype("int64").to_numpy()
    return pd.DataFrame({
        "dt": dt,
        "ts": ts,
        "year": dt.year.astype(np.int32),
        "open": op,
        "high": hi,
        "low": lo,
        "close": cl,
    })


def _expand_5m_to_1m_synth(df_5m: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(df_5m)
    m = n * 5
    ts0 = df_5m["ts"].to_numpy(dtype=np.int64)
    op = df_5m["open"].to_numpy(dtype=np.float64)
    hi = df_5m["high"].to_numpy(dtype=np.float64)
    lo = df_5m["low"].to_numpy(dtype=np.float64)
    cl = df_5m["close"].to_numpy(dtype=np.float64)
    m1_ts = np.empty(m, dtype=np.int64)
    m1_o = np.empty(m, dtype=np.float64)
    m1_h = np.empty(m, dtype=np.float64)
    m1_l = np.empty(m, dtype=np.float64)
    m1_c = np.empty(m, dtype=np.float64)
    for k in range(5):
        m1_ts[k::5] = ts0 + k * 60
        m1_o[k::5] = op if k == 0 else cl
        m1_c[k::5] = cl if k == 4 else (op + (cl - op) * ((k + 1) / 5.0))
        m1_h[k::5] = hi if k == 2 else np.maximum(m1_o[k::5], m1_c[k::5])
        m1_l[k::5] = lo if k == 1 else np.minimum(m1_o[k::5], m1_c[k::5])
    return m1_ts, m1_o, m1_h, m1_l, m1_c


def test_price_features_strictly_causal() -> None:
    df = _make_synth_5m(900)
    f1 = build_v9_5m_features(df, include_volume=False)
    assert "vol_rel_20" not in f1.columns
    assert "dollar_per_tick_rel" not in f1.columns

    df_mut = df.copy()
    df_mut.loc[650:, ["open", "high", "low", "close"]] *= 1.5
    f2 = build_v9_5m_features(df_mut, include_volume=False)

    max_diff = 0.0
    for col in BAR_PRICE_COLS:
        a = f1[col].iloc[:650].to_numpy()
        b = f2[col].iloc[:650].to_numpy()
        assert np.all(np.isfinite(a)) and np.all(np.isfinite(b)), f"Non-finite in {col}"
        d = float(np.max(np.abs(a - b)))
        assert d == 0.0, f"Leak detected in {col}: {d}"
        max_diff = max(max_diff, d)

    s1 = compute_donchian_fade_signal(df)
    s2 = compute_donchian_fade_signal(df_mut)
    assert int(np.max(np.abs(s1[:650] - s2[:650]))) == 0, "Signal leak detected"
    print(f"PASS test_price_features_strictly_causal (max_diff={max_diff})")


def test_bundle_causality_and_pickle_roundtrip() -> None:
    # Need enough 5m bars (~10k) for >400 Donchian fade events across 80/20 + 3d embargo
    df = _make_synth_5m(10000, seed=42)
    m1_ts, m1_o, m1_h, m1_l, m1_c = _expand_5m_to_1m_synth(df)
    bundle = fit_v9_bundle(df, m1_ts, m1_o, m1_h, m1_l, m1_c, include_volume=False)
    assert not bundle.uses_volume
    assert len(bundle.bar_feature_cols) == 27

    sample = df.iloc[2000:2600].reset_index(drop=True)
    sc1 = bundle.score_bars(sample, min_warmup_bars=40)

    sample_mut = sample.copy()
    sample_mut.loc[450:, ["open", "high", "low", "close"]] *= 1.4
    sc_mut = bundle.score_bars(sample_mut, min_warmup_bars=40)
    for k in ("p_shock", "p_logreg", "atr"):
        a = np.nan_to_num(sc1[k][:450], nan=-999.0)
        b = np.nan_to_num(sc_mut[k][:450], nan=-999.0)
        assert float(np.max(np.abs(a - b))) == 0.0, f"Bundle causal leak in {k}"
    assert np.array_equal(sc1["allowed"][:450], sc_mut["allowed"][:450])

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test_bundle.pkl"
        bundle.save(p)
        loaded = Guerrilla5mBundle.load(p)
        meta_p = Path(td) / "test_bundle_meta.json"
        assert meta_p.exists()

    sc2 = loaded.score_bars(sample, min_warmup_bars=40)
    for k in ("p_shock", "p_logreg", "atr"):
        a = np.nan_to_num(sc1[k], nan=-999.0)
        b = np.nan_to_num(sc2[k], nan=-999.0)
        assert float(np.max(np.abs(a - b))) == 0.0, f"Pickle round-trip diff in {k}"
    assert np.array_equal(sc1["allowed"], sc2["allowed"])
    assert np.array_equal(sc1["is_shock"], sc2["is_shock"])
    print("PASS test_bundle_causality_and_pickle_roundtrip")


def test_1s_bidask_market_and_support_crossing() -> None:
    # BUY market enters at ask[0]=70003.0. atr=100, support offset=0.75 => sup_px=69928.0.
    # Tick 1: bid=69924, ask=69930 -> ask does NOT reach 69928.0 => NO fill.
    # Tick 2: bid=69920, ask=69926 -> ask <= 69928.0 => FILL when calm, BLOCKED when shock.
    # Tick 3: bid=70000, ask=70006 -> timeout exit at bid=70000.0.
    s1_ts = np.array([100.0, 101.0, 102.0, 1700.0], dtype=np.float64)
    s1_bid = np.array([69997.0, 69924.0, 69920.0, 70000.0], dtype=np.float64)
    s1_ask = np.array([70003.0, 69930.0, 69926.0, 70006.0], dtype=np.float64)

    # First verify NO fill when tick 2 is missing (ask stays > sup_px)
    r_nofill = _sim_guerrilla_1s_bidask_kernel(
        s1_ts[:2], s1_bid[:2], s1_ask[:2],
        np.array([99], dtype=np.int64), np.array([0], dtype=np.int64),
        np.array([1], dtype=np.int8), np.array([100.0]), np.array([1], dtype=np.int8),
        np.array([0], dtype=np.int64), np.array([0], dtype=np.int8),
        20, 1.5, 2.0, 0.0, 0.0, True, 0.75, 0.01, 0.0, 60.0, True,
    )
    assert int(r_nofill[7][0]) == 0, "Support must NOT fill without ask crossing sup_px"

    # Wait: end right at 20m timeout (ts=1300.0 => index 1200)
    s1_ts_clean = np.arange(100.0, 1301.0, 1.0, dtype=np.float64)
    n = len(s1_ts_clean)
    bid_c = np.full(n, 69997.0)
    ask_c = np.full(n, 70003.0)
    bid_c[1], ask_c[1] = 69924.0, 69930.0  # bid below sup_px, ask above -> no fill
    bid_c[2], ask_c[2] = 69920.0, 69926.0  # ask <= 69928 -> fill!
    bid_c[-1], ask_c[-1] = 70000.0, 70006.0

    r_calm = _sim_guerrilla_1s_bidask_kernel(
        s1_ts_clean, bid_c, ask_c,
        np.array([99], dtype=np.int64), np.array([0], dtype=np.int64),
        np.array([1], dtype=np.int8), np.array([100.0]), np.array([1], dtype=np.int8),
        np.array([0], dtype=np.int64), np.array([0], dtype=np.int8),
        20, 1.5, 2.0, 0.0, 0.0, True, 0.75, 0.01, 0.0, 60.0, True,
    )
    assert int(r_calm[7][0]) == 1, "Support MUST fill when ask <= sup_px in calm regime"
    # leg1 = 70000 - 70003 = -3; leg2 = 70000 - 69928 = +72; total = +69 * 0.01 = +0.69
    assert abs(float(r_calm[3][0]) - 0.69) < 1e-9, f"Expected +0.69 USD, got {r_calm[3][0]}"

    r_shock = _sim_guerrilla_1s_bidask_kernel(
        s1_ts_clean, bid_c, ask_c,
        np.array([99], dtype=np.int64), np.array([0], dtype=np.int64),
        np.array([1], dtype=np.int8), np.array([100.0]), np.array([1], dtype=np.int8),
        np.array([0], dtype=np.int64), np.array([1], dtype=np.int8),
        20, 1.5, 2.0, 0.0, 0.0, True, 0.75, 0.01, 0.0, 60.0, True,
    )
    assert int(r_shock[7][0]) == 0, "Support MUST be blocked in HMM shock"
    assert abs(float(r_shock[3][0]) - (-0.03)) < 1e-9, f"Expected -0.03 USD, got {r_shock[3][0]}"
    print("PASS test_1s_bidask_market_and_support_crossing")


def test_1s_bidask_sl_before_tp_timeout_and_gap_exit() -> None:
    # 1. Hard timeout at exactly 20m (1200s)
    s1_ts = np.arange(100.0, 1400.0, 1.0, dtype=np.float64)
    bid = np.full(len(s1_ts), 69997.0)
    ask = np.full(len(s1_ts), 70003.0)
    r_to = _sim_guerrilla_1s_bidask_kernel(
        s1_ts, bid, ask,
        np.array([99], dtype=np.int64), np.array([0], dtype=np.int64),
        np.array([1], dtype=np.int8), np.array([100.0]), np.array([1], dtype=np.int8),
        np.array([0], dtype=np.int64), np.array([0], dtype=np.int8),
        20, 1.5, 2.0, 0.0, 0.0, False, 0.75, 0.01, 0.0, 60.0, True,
    )
    assert int(r_to[6][0]) == 0 and abs(float(r_to[5][0]) - 20.0) < 1e-9

    # 2. Gap > 60s forces clean exit at previous tick (reason == 3)
    ts_gap = np.array([100.0, 110.0, 120.0, 300.0, 310.0], dtype=np.float64)
    bid_g = np.array([69997.0, 70010.0, 70020.0, 68000.0, 68000.0], dtype=np.float64)
    ask_g = bid_g + 6.0
    r_gap = _sim_guerrilla_1s_bidask_kernel(
        ts_gap, bid_g, ask_g,
        np.array([99], dtype=np.int64), np.array([0], dtype=np.int64),
        np.array([1], dtype=np.int8), np.array([100.0]), np.array([1], dtype=np.int8),
        np.array([0], dtype=np.int64), np.array([0], dtype=np.int8),
        20, 1.5, 2.0, 0.0, 0.0, False, 0.75, 0.01, 0.0, 60.0, True,
    )
    assert int(r_gap[6][0]) == 3, f"Expected GAP_EXIT (3), got {r_gap[6][0]}"
    assert int(r_gap[9][0]) == 120, f"Expected exit at pre-gap tick 120, got {r_gap[9][0]}"
    # entry=70003, exit=70020 => +17 * 0.01 = +0.17
    assert abs(float(r_gap[3][0]) - 0.17) < 1e-9

    # 3. Extra slippage stress (2.0/side => -4.0 pts worse on round trip)
    r_slip = _sim_guerrilla_1s_bidask_kernel(
        s1_ts, bid, ask,
        np.array([99], dtype=np.int64), np.array([0], dtype=np.int64),
        np.array([1], dtype=np.int8), np.array([100.0]), np.array([1], dtype=np.int8),
        np.array([0], dtype=np.int64), np.array([0], dtype=np.int8),
        20, 1.5, 2.0, 0.0, 0.0, False, 0.75, 0.01, 2.0, 60.0, True,
    )
    assert abs((float(r_slip[3][0]) - float(r_to[3][0])) - (-0.04)) < 1e-9
    print("PASS test_1s_bidask_sl_before_tp_timeout_and_gap_exit")


def test_usd_risk_metrics_exact() -> None:
    # Day 0: +10, -4, -3 (equity: 10, 6, 3; dd: 7)
    # Day 1: -5 (equity: -2; dd: 12; streak: 3 losses, -12 USD)
    # Day 2: +15 (equity: 13)
    net_usd = np.array([10.0, -4.0, -3.0, -5.0, 15.0], dtype=np.float64)
    day = 86400
    exit_ts = np.array([100, 200, 300, day + 100, 2 * day + 100], dtype=np.int64)
    filled = np.ones(5, dtype=np.int8)
    m = compute_usd_risk_metrics(net_usd, exit_ts, filled)
    assert m["trades"] == 5
    assert abs(m["pnl_usd"] - 13.0) < 1e-9
    assert abs(m["max_dd_usd"] - 12.0) < 1e-9
    assert m["max_consec_losses"] == 3
    assert abs(m["max_consec_loss_usd"] - (-12.0)) < 1e-9
    assert abs(m["worst_day_usd"] - (-5.0)) < 1e-9
    assert abs(m["worst_trade_usd"] - (-5.0)) < 1e-9
    print("PASS test_usd_risk_metrics_exact")


def main() -> None:
    tests = [
        test_price_features_strictly_causal,
        test_bundle_causality_and_pickle_roundtrip,
        test_1s_bidask_market_and_support_crossing,
        test_1s_bidask_sl_before_tp_timeout_and_gap_exit,
        test_usd_risk_metrics_exact,
    ]
    for fn in tests:
        fn()
    print(f"\nALL {len(tests)}/{len(tests)} TICKET-01 UNIT TESTS PASSED")


if __name__ == "__main__":
    main()
