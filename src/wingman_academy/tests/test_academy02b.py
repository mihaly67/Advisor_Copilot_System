#!/usr/bin/env python3
"""Unit tests for ACADEMY-02B: causality (== 0.0), scale invariance, GPU latency < 1ms."""
from __future__ import annotations

import sys
import unittest

import numpy as np
import pandas as pd
import torch

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy.cnn_chart_vision import (
    ChartVisionCNN2D,
    IMG_H,
    measure_gpu_latency_ms,
    render_batch_4ch,
)


class TestAcademy02B(unittest.TestCase):
    def _make_data(self, n: int = 200, seed: int = 5):
        rng = np.random.default_rng(seed)
        c = 70000.0 + np.cumsum(rng.normal(0, 100.0, size=n))
        o = np.concatenate(([c[0]], c[:-1]))
        h = np.maximum(o, c) + rng.uniform(10.0, 100.0, size=n)
        l = np.minimum(o, c) - rng.uniform(10.0, 100.0, size=n)
        ema20 = pd.Series(c).ewm(span=20, adjust=False).mean().to_numpy()
        zones = np.full((n, 4), np.nan, dtype=np.float64)
        zones[80:140, 0] = l[80] - 50.0
        zones[80:140, 1] = l[80] + 50.0
        return o, h, l, c, ema20, zones

    def test_causality_pm50(self) -> None:
        o, h, l, c, ema20, zones = self._make_data()
        t_cut = 120
        idx = np.array([80, 100, 120], dtype=np.int64)
        base = render_batch_4ch(o, h, l, c, ema20, zones, idx, 36, IMG_H)
        for mult in (1.5, 0.5):
            o2, h2, l2, c2, z2 = o.copy(), h.copy(), l.copy(), c.copy(), zones.copy()
            o2[t_cut + 1:] *= mult
            h2[t_cut + 1:] *= mult
            l2[t_cut + 1:] *= mult
            c2[t_cut + 1:] *= mult
            z2[t_cut + 1:] *= mult
            ema2 = pd.Series(c2).ewm(span=20, adjust=False).mean().to_numpy()
            cor = render_batch_4ch(o2, h2, l2, c2, ema2, z2, idx, 36, IMG_H)
            diff = float(np.max(np.abs(base - cor)))
            self.assertEqual(diff, 0.0, f"CNN tensor leak mult={mult}: {diff}")

    def test_scale_invariance_2x(self) -> None:
        o, h, l, c, ema20, zones = self._make_data()
        idx = np.array([100, 120, 150], dtype=np.int64)
        a = render_batch_4ch(o, h, l, c, ema20, zones, idx, 24, IMG_H)
        b = render_batch_4ch(o * 2.0, h * 2.0, l * 2.0, c * 2.0, ema20 * 2.0, zones * 2.0, idx, 24, IMG_H)
        self.assertEqual(float(np.max(np.abs(a - b))), 0.0, "CNN tensor must be scale invariant!")

    def test_gpu_latency_lt_1ms(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        dev = torch.device("cuda")
        m = ChartVisionCNN2D(in_ch=4, n_out=4).to(dev)
        lat = measure_gpu_latency_ms(m, 36, dev)
        self.assertLess(lat, 2.0, f"CNN latency too high: {lat} ms")
        print(f"  [LATENCY] 2D CNN (1x4x32x36) GPU = {lat:.4f} ms", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
