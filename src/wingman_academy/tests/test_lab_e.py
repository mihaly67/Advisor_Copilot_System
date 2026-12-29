#!/usr/bin/env python3
"""Unit tests for LAB-E adaptive chop-harvest vs momentum-runner Numba 1s kernel."""
from __future__ import annotations

import sys
import unittest
import numpy as np

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy.lab_e_adaptive_chop_runner_exit import sim_adaptive_exit_1s


def _make_1s_path(mids: np.ndarray, spread: float = 5.0, start_ts: int = 1_790_000_000):
    n = len(mids)
    ts = np.arange(start_ts, start_ts + n, dtype=np.int64)
    half = 0.5 * spread
    bl = mids - half
    al = mids + half
    return ts, bl, al, bl.copy(), bl.copy(), al.copy(), al.copy()


class TestLabE(unittest.TestCase):
    def test_01_pessimistic_sl_before_tp_and_no_same_bar_trail_arm(self):
        # Single 1s spike has both bid_min way below SL and bid_max way above TP -> MUST exit SL (-$1.80)!
        ts = np.array([1000, 1001, 1002], dtype=np.int64)
        bl = np.array([50000.0, 50000.0, 50000.0])
        al = np.array([50005.0, 50005.0, 50005.0])
        bn = np.array([50000.0, 49700.0, 50000.0])  # hits SL -180pt!
        bx = np.array([50000.0, 50300.0, 50000.0])  # also hits TP +120pt!
        an = np.array([50005.0, 49705.0, 50005.0])
        ax = np.array([50005.0, 50305.0, 50005.0])
        f, net, _, rsn, _, _ = sim_adaptive_exit_1s(
            ts, bl, al, bn, bx, an, ax,
            np.array([999], dtype=np.int64), np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int8), np.array([100.0]), np.array([0], dtype=np.int8),
            0.0, 2, 180.0, 120, 70.0, 0.01, 0.0, 12.0, 60,
        )
        self.assertEqual(int(f[0]), 1)
        self.assertEqual(int(rsn[0]), -1)
        self.assertAlmostEqual(float(net[0]), -1.80, places=4)

        # Same-bar arming check: bar 1 reaches +50pt (above trail arm +36pt) and also dips to +5pt;
        # trail MUST NOT arm on bar 1 before checking bar 1's existing stop (-180pt)!
        bn2 = np.array([50000.0, 50010.0, 50030.0])
        bx2 = np.array([50000.0, 50055.0, 50035.0])
        bl2 = np.array([50000.0, 50020.0, 50030.0])
        f2, net2, _, rsn2, _, _ = sim_adaptive_exit_1s(
            ts, bl2, bl2 + 5.0, bn2, bx2, bn2 + 5.0, bx2 + 5.0,
            np.array([999], dtype=np.int64), np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int8), np.array([100.0]), np.array([0], dtype=np.int8),
            0.0, 2, 180.0, 120, 70.0, 0.01, 0.0, 12.0, 60,
        )
        self.assertEqual(int(f2[0]), 1)
        # Bar 1 arms stop = 50 - 15 = +35pt; bar 2 hits +30 <= +35 -> exits PROFIT_LOCK (+0.35$) on bar 2!
        self.assertEqual(int(rsn2[0]), 2)
        self.assertAlmostEqual(float(net2[0]), 0.35, places=4)

    def test_02_chop_mode_banks_small_profit_on_reversing_wave(self):
        # Price goes up +47pt (bid +42pt net), then drops back down to -40pt over 30 seconds.
        mids = np.concatenate([
            np.full(5, 50000.0),
            np.linspace(50000.0, 50050.0, 15),
            np.linspace(50050.0, 49940.0, 30),
            np.full(350, 49940.0),
        ])
        ts, bl, al, bn, bx, an, ax = _make_1s_path(mids, spread=5.0)
        # BASE_STATIC loses money (waits for +120pt)
        _, net_b, _, _, _, _ = sim_adaptive_exit_1s(
            ts, bl, al, bn, bx, an, ax,
            np.array([ts[0] - 1], dtype=np.int64), np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int8), np.array([100.0]), np.array([0], dtype=np.int8),
            0.0, 0, 180.0, 120, 70.0, 0.01, 0.0, 12.0, 60,
        )
        self.assertLess(float(net_b[0]), 0.0)
        # ADAPT_TRAIL_V2 (exit_mode=2) banks positive chop profit!
        _, net_t, _, rsn_t, _, _ = sim_adaptive_exit_1s(
            ts, bl, al, bn, bx, an, ax,
            np.array([ts[0] - 1], dtype=np.int64), np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int8), np.array([100.0]), np.array([0], dtype=np.int8),
            0.0, 2, 180.0, 120, 70.0, 0.01, 0.0, 12.0, 60,
        )
        self.assertGreater(float(net_t[0]), 0.15)
        self.assertIn(int(rsn_t[0]), (1, 2))

    def test_03_momentum_mode_rides_trend_past_120pt(self):
        # Smooth upward trend reaching +260pt, then pulling back -60pt.
        mids = np.concatenate([
            np.full(5, 50000.0),
            np.linspace(50000.0, 50265.0, 120),
            np.linspace(50265.0, 50180.0, 40),
            np.full(100, 50180.0),
        ])
        ts, bl, al, bn, bx, an, ax = _make_1s_path(mids, spread=5.0)
        _, net_m, _, rsn_m, _, _ = sim_adaptive_exit_1s(
            ts, bl, al, bn, bx, an, ax,
            np.array([ts[0] - 1], dtype=np.int64), np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int8), np.array([100.0]), np.array([1], dtype=np.int8),
            0.0, 2, 180.0, 120, 70.0, 0.01, 0.0, 12.0, 60,
        )
        # Must ride PAST static +$1.20 cap and capture ~$2.00+ via momentum trail!
        self.assertGreater(float(net_m[0]), 1.80)
        self.assertEqual(int(rsn_m[0]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
