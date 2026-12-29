#!/usr/bin/env python3
"""Unit tests for LAB-D: Pattern B dip-and-reclaim strictly requires dip then reclaim, SL-before-TP, bounded loss."""
from __future__ import annotations

import sys
import unittest

import numpy as np

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy.lab_d_early_addon_reclaim import sim_early_addon_1s


def _mk(mids):
    m = np.asarray(mids, dtype=np.float64)
    ts = np.arange(len(m), dtype=np.int64) + 1000
    bl = m - 2.5
    al = m + 2.5
    return ts, bl, al, bl, bl, al, al


class TestLabD(unittest.TestCase):
    def test_pattern_b_requires_dip_then_reclaim(self) -> None:
        # Straight rally (no dip): Pattern B must NOT fire!
        ts, bl, al, bn, bx, an, ax = _mk([70000, 70020, 70040, 70080, 70140])
        r1 = sim_early_addon_1s(
            ts, bl, al, bn, bx, an, ax,
            np.array([999], dtype=np.int64), np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int8), np.array([100.0]),
            0, 0.3, 2, 1, 25.0, 30, 25.0, 10.0, 120, 180, 0, 30.0,
            1.80, 120.0, 180.0, 360, 0.01, 0.0, 12.0, 60,
        )
        self.assertEqual(int(r1[6]), 0, "Pattern B must NOT fire without prior adverse dip!")

        # Dip -$35 then reclaim +$15 then TP +$130: Pattern B MUST fire!
        ts2, bl2, al2, bn2, bx2, an2, ax2 = _mk([70000, 69960, 69990, 70025, 70150])
        r2 = sim_early_addon_1s(
            ts2, bl2, al2, bn2, bx2, an2, ax2,
            np.array([999], dtype=np.int64), np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int8), np.array([100.0]),
            0, 0.3, 2, 1, 25.0, 30, 25.0, 10.0, 120, 180, 0, 30.0,
            1.80, 120.0, 180.0, 360, 0.01, 0.0, 12.0, 60,
        )
        self.assertEqual(int(r2[6]), 1, "Pattern B MUST fire on dip then reclaim!")
        self.assertEqual(int(r2[4][0]), 1, "Should exit at TP!")

    def test_rear_guard_caps_loss_on_pattern_a(self) -> None:
        # Confirms +$30 at t=1 (adds +2 units -> 3 units total), then crashes -$500 at t=2!
        # Combined loss MUST be capped near -$1.80 by the Stalingrad rear-guard stop!
        ts, bl, al, bn, bx, an, ax = _mk([70000, 70035, 69500])
        r = sim_early_addon_1s(
            ts, bl, al, bn, bx, an, ax,
            np.array([999], dtype=np.int64), np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int8), np.array([100.0]),
            0, 0.3, 1, 2, 25.0, 30, 25.0, 10.0, 120, 180, 0, 30.0,
            1.80, 120.0, 180.0, 360, 0.01, 0.0, 12.0, 60,
        )
        self.assertEqual(int(r[5]), 1, "Pattern A must fire!")
        self.assertEqual(int(r[4][0]), -1, "Must stop out at rear-guard SL!")
        self.assertAlmostEqual(float(r[1][0]), -1.80, places=2)

    def test_sl_strictly_before_tp(self) -> None:
        ts = np.array([1000, 1001, 1002], dtype=np.int64)
        bl = np.array([70000.0, 70000.0, 70000.0])
        al = np.array([70005.0, 70005.0, 70005.0])
        bn = np.array([70000.0, 69700.0, 70000.0])
        bx = np.array([70000.0, 70300.0, 70000.0])
        r = sim_early_addon_1s(
            ts, bl, al, bn, bx, al, al,
            np.array([999], dtype=np.int64), np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int8), np.array([100.0]),
            0, 0.3, 1, 1, 25.0, 30, 25.0, 10.0, 120, 180, 0, 30.0,
            1.80, 120.0, 180.0, 360, 0.01, 0.0, 12.0, 60,
        )
        self.assertEqual(int(r[4][0]), -1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
