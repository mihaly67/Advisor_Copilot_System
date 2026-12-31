#!/usr/bin/env python3
"""Unit tests for LAB-L strictly causal +1m/+2m rolling hit-rate Self-Guard."""
from __future__ import annotations

import sys
import unittest

import numpy as np

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy.lab_l_self_guard_exam import (
    compute_causal_rolling_hit_rate,
    verify_causality_zero_leak,
)


class TestLabLSelfGuard(unittest.TestCase):
    def test_01_strict_causality_zero_diff(self):
        self.assertEqual(verify_causality_zero_leak(), 0.0)

    def test_02_excludes_unresolved_recent_predictions(self):
        # 20 minutes of 1m bars
        m1_ts = np.arange(1_700_000_000, 1_700_000_000 + 20 * 60, 60, dtype=np.int64)
        # First 15 bars go UP (predictions all UP -> 100% right), last 5 bars drop sharply!
        m1_c = np.concatenate([
            48000.0 + np.arange(15) * 10.0,
            48140.0 - np.arange(1, 6) * 50.0,
        ])
        # Make a prediction at every minute from idx 0..19 predicting LONG (+1m)
        p_hist = np.full(20, 0.56, dtype=np.float64)
        # For +2m horizon, at cutoff idx=14 (m1_ts[:15]), preds at idx 13 and 14 are UNRESOLVED
        res_15 = compute_causal_rolling_hit_rate(
            p_hist, m1_ts, m1_c, m1_ts[:15], m1_c[:15],
            horizon_min=2, window_n=24, min_resolved=6, min_hit_cut=0.46,
        )
        self.assertTrue(res_15["ready"])
        self.assertEqual(res_15["n_resolved"], 13)  # idx 0..12 resolve at 2..14 <= 14
        self.assertAlmostEqual(res_15["hit_rate"], 1.0, places=4)
        self.assertFalse(res_15["blocked"])

    def test_03_blocks_when_bad_passes_when_good(self):
        m1_ts = np.arange(1_700_000_000, 1_700_000_000 + 30 * 60, 60, dtype=np.int64)
        # Rising price
        m1_c = 48000.0 + np.arange(30) * 5.0
        # Model keeps predicting SHORT (wrong!) -> must block
        p_bad = np.full(25, 0.42, dtype=np.float64)
        g_bad = compute_causal_rolling_hit_rate(
            p_bad, m1_ts[:25], m1_c[:25], m1_ts, m1_c,
            horizon_min=1, window_n=16, min_resolved=10, min_hit_cut=0.46,
        )
        self.assertTrue(g_bad["ready"])
        self.assertTrue(g_bad["blocked"])
        self.assertAlmostEqual(g_bad["hit_rate"], 0.0, places=4)

        # Model predicts LONG (right!) -> must pass
        p_good = np.full(25, 0.58, dtype=np.float64)
        g_good = compute_causal_rolling_hit_rate(
            p_good, m1_ts[:25], m1_c[:25], m1_ts, m1_c,
            horizon_min=1, window_n=16, min_resolved=10, min_hit_cut=0.46,
        )
        self.assertTrue(g_good["ready"])
        self.assertFalse(g_good["blocked"])
        self.assertAlmostEqual(g_good["hit_rate"], 1.0, places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
