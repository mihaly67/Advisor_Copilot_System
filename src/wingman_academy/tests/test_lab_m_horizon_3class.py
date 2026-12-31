#!/usr/bin/env python3
"""Unit tests for LAB-M strictly causal native-1m 3-class features, targets, and TCN-MoE."""
from __future__ import annotations

import sys
import unittest

import numpy as np
import torch

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy.lab_m_horizon_3class_tournament import (
    ALL_FEAT_NAMES,
    HORIZONS,
    TCNMoE3Class,
    build_causal_1m_features,
    build_horizon_targets_nb,
)


def _synth_m1(n: int = 360, seed: int = 7):
    rng = np.random.default_rng(seed)
    ts = np.arange(1_750_000_000, 1_750_000_000 + n * 60, 60, dtype=np.int64)
    c = 48000.0 + np.cumsum(rng.normal(0.0, 20.0, size=n))
    o = np.roll(c, 1)
    o[0] = 48000.0
    h = np.maximum(o, c) + np.abs(rng.normal(8.0, 3.0, size=n))
    l = np.minimum(o, c) - np.abs(rng.normal(8.0, 3.0, size=n))
    return ts, o, h, l, c


class TestLabMHorizon3Class(unittest.TestCase):
    def test_01_feature_strict_causality(self):
        ts, o, h, l, c = _synth_m1(360)
        Xa, aa = build_causal_1m_features(ts, o, h, l, c)
        cut = 280
        o2, h2, l2, c2 = o.copy(), h.copy(), l.copy(), c.copy()
        o2[cut:] += 7000.0
        h2[cut:] += 7000.0
        l2[cut:] += 7000.0
        c2[cut:] += 7000.0
        Xb, ab = build_causal_1m_features(ts, o2, h2, l2, c2)
        diff_x = float(np.max(np.abs(Xa[:cut] - Xb[:cut])))
        diff_a = float(np.max(np.abs(aa[:cut] - ab[:cut])))
        self.assertEqual(diff_x, 0.0)
        self.assertEqual(diff_a, 0.0)
        self.assertFalse(np.isnan(Xa).any())

    def test_02_target_labels_and_gap_masking(self):
        n = 60
        ts = np.arange(1_750_000_000, 1_750_000_000 + n * 60, 60, dtype=np.int64)
        # Introduce a 5-minute timestamp gap at index 30
        ts[30:] += 300
        # Monotonic UP move
        c = 48000.0 + np.arange(n, dtype=np.float64) * 20.0
        h = c + 5.0
        l = c - 2.0
        atr1 = np.full(n, 10.0, dtype=np.float64)
        h_arr = np.asarray(HORIZONS, dtype=np.int64)
        valid, fut_ret, y0, y1, y2, y3 = build_horizon_targets_nb(ts, h, l, c, atr1, h_arr)
        # Strong UP at idx 10 (+1m = +20 vs th50=5.0, th75=7.5) -> LONG (1) everywhere
        self.assertTrue(valid[10, 0])
        self.assertAlmostEqual(float(fut_ret[10, 0]), 20.0, places=3)
        self.assertEqual(int(y0[10, 0]), 1)
        self.assertEqual(int(y1[10, 0]), 1)
        self.assertEqual(int(y2[10, 0]), 1)
        self.assertEqual(int(y3[10, 0]), 1)
        # Crossing the gap at idx 29 for +1m MUST be masked invalid
        self.assertFalse(valid[29, 0])
        self.assertFalse(valid[25, 3])  # +5m crosses gap

    def test_03_tcn_moe_causality_and_shapes(self):
        torch.manual_seed(0)
        n_in = len(ALL_FEAT_NAMES)
        model = TCNMoE3Class(n_in=n_in, n_hmm=6, n_h=len(HORIZONS), n_experts=4, d_hid=32)
        model.eval()
        x1 = torch.randn(4, n_in, 32)
        x2 = x1.clone()
        x2[:, :, :10] += 5.0  # past change affects RF=15? wait: verify finite valid probs & sums to 1
        hmm = torch.randn(4, 6)
        with torch.no_grad():
            logits1, w1 = model(x1, hmm)
            probs1 = torch.softmax(logits1, dim=-1)
        self.assertEqual(tuple(logits1.shape), (4, len(HORIZONS), 3))
        self.assertEqual(tuple(w1.shape), (4, 4))
        self.assertTrue(torch.allclose(w1.sum(dim=1), torch.ones(4), atol=1e-5))
        self.assertTrue(torch.allclose(probs1.sum(dim=-1), torch.ones(4, len(HORIZONS)), atol=1e-5))

        # Check strict Chomp1d causality: modifying future timesteps MUST NOT alter earlier step output
        seq_tcn = model.tcn
        xt_a = torch.randn(2, n_in, 24)
        xt_b = xt_a.clone()
        xt_b[:, :, 16:] += 100.0
        with torch.no_grad():
            ya = seq_tcn(xt_a)[:, :, :16]
            yb = seq_tcn(xt_b)[:, :, :16]
        self.assertEqual(float((ya - yb).abs().max().item()), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
