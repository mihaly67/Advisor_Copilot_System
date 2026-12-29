#!/usr/bin/env python3
"""Standalone unit tests for Stage 3 1m-inner-bar guerrilla execution physics."""
import os
import sys
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v8_rl.alpha_lab.stage3_guerrilla_scalp_audit import _sim_guerrilla_m1_kernel


def test_crecy_limit_requires_ask_bid_cross():
    # Signal BUY at bar close=70000, atr=100, offset=0.5 => lim_px=69950, half_cost=3.5
    # Must NOT fill at low=69950; MUST fill ONLY when low <= 69946.5
    m1_ts = np.arange(0, 600, 60, dtype=np.int64) + 60
    m1_o = np.full(10, 70000.0)
    m1_h = np.full(10, 70010.0)
    m1_l = np.full(10, 69950.0)  # touches lim_px, does NOT clear half_cost!
    m1_c = np.full(10, 70000.0)

    r_no = _sim_guerrilla_m1_kernel(
        m1_ts, m1_o, m1_h, m1_l, m1_c,
        np.array([59], dtype=np.int64), np.array([0], dtype=np.int64), np.array([1], dtype=np.int8),
        np.array([70000.0]), np.array([100.0]), np.array([1], dtype=np.int8), np.array([0], dtype=np.int8),
        np.array([0], dtype=np.int64), np.array([0], dtype=np.int8),
        0.5, 5, 10, 1.5, 2.0, 0.0, 0.0, False, 0.75, True, 7.0, 70000.0, 1.5, 0.01, True,
    )
    assert int(r_no[1][0]) == 0, "BUY_LIMIT must NOT fill without crossing half_cost"

    m1_l[2] = 69946.0  # clears 69946.5!
    r_yes = _sim_guerrilla_m1_kernel(
        m1_ts, m1_o, m1_h, m1_l, m1_c,
        np.array([59], dtype=np.int64), np.array([0], dtype=np.int64), np.array([1], dtype=np.int8),
        np.array([70000.0]), np.array([100.0]), np.array([1], dtype=np.int8), np.array([0], dtype=np.int8),
        np.array([0], dtype=np.int64), np.array([0], dtype=np.int8),
        0.5, 5, 10, 1.5, 2.0, 0.0, 0.0, False, 0.75, True, 7.0, 70000.0, 1.5, 0.01, True,
    )
    assert int(r_yes[1][0]) == 1, "BUY_LIMIT must fill when ask <= lim_px"
    print("PASS test_crecy_limit_requires_ask_bid_cross")


def test_m1_inner_bar_sl_before_tp():
    m1_ts = np.arange(0, 600, 60, dtype=np.int64) + 60
    m1_o = np.full(10, 70000.0)
    m1_h = np.array([70010.0, 70300.0, 70010.0, 70010.0, 70010.0, 70010.0, 70010.0, 70010.0, 70010.0, 70010.0])
    m1_l = np.array([69990.0, 69800.0, 69990.0, 69990.0, 69990.0, 69990.0, 69990.0, 69990.0, 69990.0, 69990.0])
    m1_c = np.full(10, 70000.0)
    r = _sim_guerrilla_m1_kernel(
        m1_ts, m1_o, m1_h, m1_l, m1_c,
        np.array([59], dtype=np.int64), np.array([0], dtype=np.int64), np.array([1], dtype=np.int8),
        np.array([70000.0]), np.array([100.0]), np.array([1], dtype=np.int8), np.array([0], dtype=np.int8),
        np.array([0], dtype=np.int64), np.array([0], dtype=np.int8),
        0.0, 5, 10, 1.5, 2.0, 0.0, 0.0, False, 0.75, True, 7.0, 70000.0, 1.5, 0.01, True,
    )
    assert int(r[6][0]) == -1, f"Ambiguous bar must hit SL (-1), got {r[6][0]}"
    assert abs(float(r[3][0]) - (-1.57)) < 1e-9
    print("PASS test_m1_inner_bar_sl_before_tp")


def test_hard_20m_timeout_enforced():
    m1_ts = np.arange(0, 3000, 60, dtype=np.int64) + 60
    m1_o = np.full(50, 70000.0)
    m1_h = np.full(50, 70020.0)
    m1_l = np.full(50, 69980.0)
    m1_c = np.full(50, 70000.0)
    r = _sim_guerrilla_m1_kernel(
        m1_ts, m1_o, m1_h, m1_l, m1_c,
        np.array([59], dtype=np.int64), np.array([0], dtype=np.int64), np.array([1], dtype=np.int8),
        np.array([70000.0]), np.array([100.0]), np.array([1], dtype=np.int8), np.array([0], dtype=np.int8),
        np.array([0], dtype=np.int64), np.array([0], dtype=np.int8),
        0.0, 5, 20, 1.5, 2.0, 0.0, 0.0, False, 0.75, True, 7.0, 70000.0, 1.5, 0.01, True,
    )
    assert int(r[6][0]) == 0
    assert float(r[5][0]) == 20.0, f"Expected 20m hold, got {r[5][0]}"
    print("PASS test_hard_20m_timeout_enforced")


def test_support_addon_blocked_in_shock():
    m1_ts = np.arange(0, 1200, 60, dtype=np.int64) + 60
    m1_o = np.full(20, 70000.0)
    m1_h = np.full(20, 70010.0)
    m1_l = np.full(20, 69990.0)
    m1_l[3] = 69900.0  # drops -1.0*ATR (below support -0.75*ATR, above SL -1.5*ATR)
    m1_c = np.full(20, 70000.0)

    r_shock = _sim_guerrilla_m1_kernel(
        m1_ts, m1_o, m1_h, m1_l, m1_c,
        np.array([59], dtype=np.int64), np.array([0], dtype=np.int64), np.array([1], dtype=np.int8),
        np.array([70000.0]), np.array([100.0]), np.array([1], dtype=np.int8), np.array([1], dtype=np.int8),
        np.array([0], dtype=np.int64), np.array([1], dtype=np.int8),
        0.0, 5, 10, 1.5, 2.0, 0.0, 0.0, True, 0.75, True, 7.0, 70000.0, 1.5, 0.01, True,
    )
    assert int(r_shock[7][0]) == 0, "Support add-on must be blocked in HMM shock"

    r_calm = _sim_guerrilla_m1_kernel(
        m1_ts, m1_o, m1_h, m1_l, m1_c,
        np.array([59], dtype=np.int64), np.array([0], dtype=np.int64), np.array([1], dtype=np.int8),
        np.array([70000.0]), np.array([100.0]), np.array([1], dtype=np.int8), np.array([0], dtype=np.int8),
        np.array([0], dtype=np.int64), np.array([0], dtype=np.int8),
        0.0, 5, 10, 1.5, 2.0, 0.0, 0.0, True, 0.75, True, 7.0, 70000.0, 1.5, 0.01, True,
    )
    assert int(r_calm[7][0]) == 1, "Support add-on must fill when calm"
    print("PASS test_support_addon_blocked_in_shock")


def main():
    tests = [
        test_crecy_limit_requires_ask_bid_cross,
        test_m1_inner_bar_sl_before_tp,
        test_hard_20m_timeout_enforced,
        test_support_addon_blocked_in_shock,
    ]
    for fn in tests:
        fn()
    print(f"\nALL {len(tests)}/{len(tests)} STAGE 3 GUERRILLA TESTS PASSED")


if __name__ == "__main__":
    main()
