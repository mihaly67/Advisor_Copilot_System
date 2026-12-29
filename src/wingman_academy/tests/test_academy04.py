#!/usr/bin/env python3
"""Unit tests for ACADEMY-04: GuerrillaHardGuard, intra-sec SL-before-TP, sacred manual position, npz load."""
from __future__ import annotations

import sys
import unittest

import numpy as np

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy import CACHE_NOV_EXAM_NPZ
from wingman_academy.academy_final_exam_ticks import (
    load_1s_npz,
    sim_raw_1s_academy_kernel,
    simulate_wingman_on_1s,
)


class TestAcademy04(unittest.TestCase):
    def test_guard_spread_cap_and_sl_before_tp(self) -> None:
        ts = np.array([100, 101, 102, 103], dtype=np.int64)
        bl = np.array([70000.0, 70000.0, 70000.0, 70000.0])
        al = np.array([70020.0, 70005.0, 70005.0, 70005.0])  # sec 0 spread $20 > $12 cap
        r1 = sim_raw_1s_academy_kernel(
            ts, bl, al, bl, bl, al, al,
            np.array([99], dtype=np.int64), np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int8), np.array([1], dtype=np.int8),
            1, 2.0, 1.5, 5.0, 1.5, 0.8, 2, 1.0, 10, 15, 0.01, 0.0, 12.0, -35.0, 60, False, 180,
        )
        self.assertEqual(int(r1[0][0]), 0)
        self.assertEqual(int(r1[8]), 1, "Spread cap must skip $20 spread entry")

        # Ambiguous intra-second SL and TP hit simultaneously -> must hit SL (-1)!
        al2 = np.array([70005.0, 70005.0, 70005.0, 70005.0])
        bn2 = np.array([70000.0, 69700.0, 70000.0, 70000.0])
        bx2 = np.array([70000.0, 70400.0, 70000.0, 70000.0])
        r2 = sim_raw_1s_academy_kernel(
            ts, bl, al2, bn2, bx2, al2, al2,
            np.array([99], dtype=np.int64), np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int8), np.array([1], dtype=np.int8),
            1, 2.0, 1.5, 5.0, 1.5, 0.8, 2, 1.0, 10, 15, 0.01, 0.0, 12.0, -35.0, 60, False, 180,
        )
        self.assertEqual(int(r2[0][0]), 1)
        self.assertEqual(int(r2[5][0]), -1, "Intra-second ambiguous bar must hit SL before TP!")

    def test_sacred_manual_position_invariant(self) -> None:
        n = 500
        ts = np.arange(n, dtype=np.int64) + 1000
        bl = 70000.0 + np.sin(np.arange(n) / 10.0) * 150.0
        al = bl + 5.0
        s1 = {
            "ts": ts, "bid_last": bl, "ask_last": al,
            "bid_min": bl - 5.0, "bid_max": bl + 5.0,
            "ask_min": al - 5.0, "ask_max": al + 5.0,
            "n_ticks": np.ones(n, dtype=np.int32),
        }
        wm = simulate_wingman_on_1s(s1, np.array([1010, 1200], dtype=np.int64), np.array([1, -1], dtype=np.int8), np.array([2, 1], dtype=np.int8))
        self.assertEqual(wm["manual_positions_closed_by_wingman"], 0)
        self.assertGreaterEqual(wm["n_pilot_trades"], 1)

    def test_npz_fast_load_if_present(self) -> None:
        if not CACHE_NOV_EXAM_NPZ.exists():
            self.skipTest("Nov exam npz not yet written")
        d, sec = load_1s_npz(CACHE_NOV_EXAM_NPZ)
        self.assertLess(sec, 5.0)
        self.assertTrue(np.all(np.diff(d["ts"]) > 0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
