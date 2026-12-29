"""
test_v2_feasibility.py — Unit tests for `diagnose_v2_feasibility.py` (4 focused invariants).

  1. test_clean_v2_features_causality_zero_diff
  2. test_clean_v2_indicators_unpacked_correctly
  3. test_1s_inner_sl_loop_catches_intrastep_wick
  4. test_cross_day_cv_disjoint_days
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

SRC_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v8_rl import HOLDOUT_DAYS, TRAIN_DAYS
from btc_v8_rl.diagnose_v2_feasibility import (
    CROSS_DAY_FOLDS,
    build_clean_v2_features,
    simulate_v2_physics_nb,
)


def _synth_1s(n: int = 7200, seed: int = 123):
    rng = np.random.default_rng(seed)
    ts = np.arange(n, dtype=np.float64) + 1796083200.0
    cl = 50000.0 + np.cumsum(rng.normal(0.0, 4.0, size=n))
    spr = np.full(n, 5.0, dtype=np.float64)
    cvd5 = rng.normal(0.0, 5.0, size=n)
    cvd15 = rng.normal(0.0, 12.0, size=n)
    cvd60 = rng.normal(0.0, 30.0, size=n)
    return ts, cl, spr, cvd5, cvd15, cvd60


def test_clean_v2_features_causality_zero_diff():
    ts, cl, spr, v5, v15, v60 = _synth_1s(7200, seed=42)
    f0, a0, m0 = build_clean_v2_features(ts, cl, spr, v5, v15, v60, hmm_model=None)

    cut = 3600
    rng = np.random.default_rng(999)
    cl_b = cl.copy()
    v5_b, v15_b, v60_b = v5.copy(), v15.copy(), v60.copy()
    cl_b[cut:] += rng.uniform(-5000.0, 5000.0, size=len(cl) - cut)
    v5_b[cut:] += rng.uniform(-500.0, 500.0, size=len(cl) - cut)
    v15_b[cut:] += rng.uniform(-500.0, 500.0, size=len(cl) - cut)
    v60_b[cut:] += rng.uniform(-500.0, 500.0, size=len(cl) - cut)

    f1, a1, m1 = build_clean_v2_features(ts, cl_b, spr, v5_b, v15_b, v60_b, hmm_model=None)

    max_f = float(np.max(np.abs(f0.iloc[:cut].to_numpy() - f1.iloc[:cut].to_numpy())))
    max_a = float(np.max(np.abs(a0[:cut] - a1[:cut])))
    max_m = float(np.max(np.abs(m0[:cut] - m1[:cut])))
    assert max_f == 0.0, f"Causality leak in features: {max_f}"
    assert max_a == 0.0, f"Causality leak in atr: {max_a}"
    assert max_m == 0.0, f"Causality leak in mtf: {max_m}"


def test_clean_v2_indicators_unpacked_correctly():
    ts, cl, spr, v5, v15, v60 = _synth_1s(7200, seed=7)
    fdf, _, _ = build_clean_v2_features(ts, cl, spr, v5, v15, v60, hmm_model=None)

    dlt = fdf["delta_norm"].to_numpy()
    pls = fdf["pulse_atr"].to_numpy()
    mcd = fdf["macd_atr"].to_numpy()
    mfi = fdf["mfi_norm"].to_numpy()

    # All strictly bounded in [-1, 1] and centered near 0 (NO -1.0 pulse shift or >=0 mfi!)
    assert dlt.min() >= -1.0 and dlt.max() <= 1.0 and abs(dlt.mean()) < 0.25
    assert pls.min() >= -1.0 and pls.max() <= 1.0 and abs(pls.mean()) < 0.25
    assert mcd.min() < -0.05 and mcd.max() > 0.05, f"macd_atr must be signed, got [{mcd.min()}, {mcd.max()}]"
    assert mfi.min() < -0.20 and mfi.max() > 0.20 and abs(mfi.mean()) < 0.20, (
        f"mfi_norm must be centered around 0, got min={mfi.min():.3f} mean={mfi.mean():.3f} max={mfi.max():.3f}"
    )


def test_1s_inner_sl_loop_catches_intrastep_wick():
    # step_sec = 15: signal BUY at k=0 -> executes at k=1 (ask=10002.5) -> em_sl = 10002.5 - 120 = 9882.5
    # At k=5 (strictly INSIDE the 15s step!), low_bid wicks down to 9850.0 while bid/ask recover to 10000 by k=15!
    n = 40
    ts = np.arange(n, dtype=np.float64) + 1000.0
    bid = np.full(n, 9997.5, dtype=np.float64)
    ask = np.full(n, 10002.5, dtype=np.float64)
    low_bid = bid.copy()
    high_ask = ask.copy()
    rng_1s = np.zeros(n, dtype=np.float64)
    atr = np.full(n, 30.0, dtype=np.float64)  # em_sl = max(120, 3.5*30) = 120
    sigs = np.zeros(n, dtype=np.int8)
    sigs[0] = 1  # BUY at t=0 -> fills at t=1
    shock = np.zeros(n, dtype=np.bool_)

    # Intra-step wicked SL hit at k=5
    low_bid[5] = 9850.0
    res_sl = simulate_v2_physics_nb(
        ts, bid, ask, low_bid, high_ask, rng_1s, atr, sigs, shock, 0, n, 15, 0
    )
    assert res_sl[4] == 1, f"Expected intra-step SL hit=1 at k=5, got sl_hits={res_sl[4]}"
    assert res_sl[0] < -1.0, f"Expected losing SL exit, got pnl={res_sl[0]}"

    # Intra-step auto BE-SL lock at k=4 (+60pts >= be_trig=35) then pullback to entry+6 at k=8!
    low_bid2 = bid.copy()
    bid2 = bid.copy()
    ask2 = ask.copy()
    bid2[4] = 10063.0  # +60pts profit -> locks BE at 10003.0 + 6 = 10009.0 (with +0.50 entry slip)
    ask2[4] = 10068.0
    low_bid2[8] = 10000.0  # hits locked BE-SL strictly inside the 15s step!
    res_be = simulate_v2_physics_nb(
        ts, bid2, ask2, low_bid2, high_ask, rng_1s, atr, sigs, shock, 0, n, 15, 1
    )
    assert res_be[5] == 1, f"Expected intra-step BE-SL hit=1 at k=8, got be_hits={res_be[5]}"


def test_cross_day_cv_disjoint_days():
    seen = set()
    ho_set = set(HOLDOUT_DAYS)
    tr_set = set(TRAIN_DAYS)
    for fold in CROSS_DAY_FOLDS:
        for d in fold:
            assert d not in seen, f"Duplicate day across CV folds: {d}"
            assert d not in ho_set, f"HOLDOUT day leaked into CV fold: {d}"
            assert d in tr_set, f"Non-TRAIN day in CV fold: {d}"
            seen.add(d)
    assert seen == tr_set, f"CV folds must partition all TRAIN_DAYS: {seen ^ tr_set}"


def main() -> None:
    tests = [
        ("test_clean_v2_features_causality_zero_diff", test_clean_v2_features_causality_zero_diff),
        ("test_clean_v2_indicators_unpacked_correctly", test_clean_v2_indicators_unpacked_correctly),
        ("test_1s_inner_sl_loop_catches_intrastep_wick", test_1s_inner_sl_loop_catches_intrastep_wick),
        ("test_cross_day_cv_disjoint_days", test_cross_day_cv_disjoint_days),
    ]
    for name, fn in tests:
        t0 = time.perf_counter()
        fn()
        print(f"  [PASS] {name} ({(time.perf_counter() - t0)*1000:.1f} ms)")
    print(f"\nALL {len(tests)}/{len(tests)} V2 FEASIBILITY TESTS PASSED")


if __name__ == "__main__":
    main()
