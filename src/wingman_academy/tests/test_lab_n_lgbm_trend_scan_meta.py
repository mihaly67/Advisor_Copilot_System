#!/usr/bin/env python3
"""Unit tests for LAB-N Trend-Scanning labels, strict Meta-feature causality, and META_SWITCH routing."""
from __future__ import annotations

import sys
import unittest

import numpy as np

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy.lab_m_horizon_3class_tournament import ALL_FEAT_NAMES, build_causal_1m_features
from wingman_academy.lab_n_lgbm_trend_scan_meta_exam import (
    build_meta_features,
    compute_trend_scanning_labels_nb,
    route_meta_switch,
)


class TestLabNLgbmTrendScanMeta(unittest.TestCase):
    def test_01_trend_scanning_labels_and_gaps(self):
        n = 50
        ts = np.arange(1_750_000_000, 1_750_000_000 + n * 60, 60, dtype=np.int64)
        # Gap at idx 25
        ts[25:] += 300
        # First half strictly rising, second half strictly falling
        c = np.concatenate([
            48000.0 + np.arange(25, dtype=np.float64) * 15.0,
            48360.0 - np.arange(25, dtype=np.float64) * 15.0,
        ])
        valid, y, w = compute_trend_scanning_labels_nb(ts, c, min_L=2, max_L=6, step=1)
        self.assertTrue(valid[5])
        self.assertEqual(int(y[5]), 1)
        self.assertGreaterEqual(float(w[5]), 1.0)
        self.assertTrue(valid[30])
        self.assertEqual(int(y[30]), 0)
        # Index 24 crossing gap with min_L=2 must be invalid
        self.assertFalse(valid[24])
        self.assertFalse(valid[23])

    def test_02_meta_features_strict_causality(self):
        n = 200
        rng = np.random.default_rng(11)
        ts = np.arange(1_750_000_000, 1_750_000_000 + n * 60, 60, dtype=np.int64)
        c = 48000.0 + np.cumsum(rng.normal(0.0, 15.0, size=n))
        o = np.roll(c, 1); o[0] = 48000.0
        h = np.maximum(o, c) + 5.0
        l = np.minimum(o, c) - 5.0
        Xa, _ = build_causal_1m_features(ts, o, h, l, c)
        Xb_base, _ = build_causal_1m_features(
            ts,
            np.where(np.arange(n) >= 150, o + 4000.0, o),
            np.where(np.arange(n) >= 150, h + 4000.0, h),
            np.where(np.arange(n) >= 150, l + 4000.0, l),
            np.where(np.arange(n) >= 150, c + 4000.0, c),
        )
        # Pad 6 HMM cols
        pad = np.zeros((n, 6), dtype=np.float32)
        assert len(ALL_FEAT_NAMES) == Xa.shape[1] + 6
        Xfa = np.column_stack([Xa, pad])
        Xfb = np.column_stack([Xb_base, pad])
        pfh = np.full((n, 5), 0.54, dtype=np.float32)
        pts = np.full(n, 0.56, dtype=np.float32)
        ptm = np.full(n, 0.52, dtype=np.float32)
        ma, _ = build_meta_features(Xfa, pfh, pts, ptm, pfh[:, 0])
        mb, _ = build_meta_features(Xfb, pfh, pts, ptm, pfh[:, 0])
        self.assertEqual(float(np.max(np.abs(ma[:150] - mb[:150]))), 0.0)

    def test_03_meta_switch_routing_logic(self):
        p_fh = np.array([0.60, 0.35, 0.60, 0.40], dtype=np.float32)
        p_ts = np.array([0.30, 0.70, 0.65, 0.40], dtype=np.float32)
        pm_fh = np.array([0.58, 0.51, 0.45, 0.60], dtype=np.float32)
        pm_ts = np.array([0.52, 0.59, 0.47, 0.60], dtype=np.float32)
        sig, src = route_meta_switch(p_fh, p_ts, pm_fh, pm_ts, meta_thr=0.55)
        self.assertEqual(sig.tolist(), [1, 1, 0, -1])
        self.assertEqual(src.tolist(), [1, 2, 0, 1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
