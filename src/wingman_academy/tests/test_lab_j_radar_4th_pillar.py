#!/usr/bin/env python3
"""
test_lab_j_radar_4th_pillar.py — Causality, math & latency tests for LAB-J 4th Radar Pillar.
"""
from __future__ import annotations

import hashlib
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy.lab_j_radar_4th_pillar_benchmark import (
    N_MICRO_FEATS,
    SEQ_1M_LEN,
    build_1m_micro_features_nb,
    build_1m_seq_batch_nb,
    build_candidate_net,
    compute_gaf_tensor_torch,
    compute_triple_barrier_targets_nb,
    map_causal_m1_end_idxs,
)

EXPECTED_ADVISOR_SHA = "54df6560d423689db626c1d71c38e3b66ed619338a34eadf8add2dfa2b036113"


def _make_m1_5m(n_m1: int = 1200, seed: int = 42):
    rng = np.random.default_rng(seed)
    t0 = 1790000000 - (1790000000 % 300)
    m1_ts = t0 + np.arange(n_m1, dtype=np.int64) * 60
    c = 48200.0 + np.cumsum(rng.normal(0.0, 22.0, size=n_m1))
    o = np.concatenate(([48200.0], c[:-1]))
    h = np.maximum(o, c) + np.abs(rng.normal(12.0, 6.0, size=n_m1))
    l = np.minimum(o, c) - np.abs(rng.normal(12.0, 6.0, size=n_m1))
    n_5m = n_m1 // 5
    b_ts = t0 + np.arange(n_5m, dtype=np.int64) * 300
    b_c = c[4 : n_5m * 5 : 5]
    b_atr = np.full(n_5m, 95.0, dtype=np.float64)
    return (m1_ts, o, h, l, c), (b_ts, b_c, b_atr)


class TestLabJRadar4thPillar(unittest.TestCase):
    def test_01_strict_future_corruption_causality_zero_diff(self):
        (m1_ts, o, h, l, c), (b_ts, b_c, b_atr) = _make_m1_5m(1200, seed=7)
        t0 = 100  # 5m bar index
        close_ts_t0 = int(b_ts[t0]) + 300

        # Corrupt ALL future 1m bars at or after close_ts_t0 by +/-50%
        oc, hc, lc, cc = o.copy(), h.copy(), l.copy(), c.copy()
        fut_m = m1_ts >= close_ts_t0
        oc[fut_m] *= 1.5
        hc[fut_m] *= 1.5
        lc[fut_m] *= 0.5
        cc[fut_m] *= 1.5

        b_atr_c = b_atr.copy()
        b_atr_c[t0 + 1 :] *= 2.0

        ei_1 = map_causal_m1_end_idxs(b_ts, 300, m1_ts, SEQ_1M_LEN, 4500)
        ei_2 = map_causal_m1_end_idxs(b_ts, 300, m1_ts, SEQ_1M_LEN, 4500)
        self.assertTrue(np.array_equal(ei_1[: t0 + 1], ei_2[: t0 + 1]))
        self.assertLess(int(m1_ts[ei_1[t0]]) + 60, close_ts_t0 + 1)

        mf_1 = build_1m_micro_features_nb(o, h, l, c, ei_1, b_atr)
        mf_2 = build_1m_micro_features_nb(oc, hc, lc, cc, ei_2, b_atr_c)
        self.assertEqual(mf_1.shape[1], N_MICRO_FEATS)
        self.assertEqual(float(np.max(np.abs(mf_1[: t0 + 1] - mf_2[: t0 + 1]))), 0.0)

        sel = np.arange(20, t0 + 1, dtype=np.int64)
        s1 = build_1m_seq_batch_nb(o, h, l, c, ei_1, sel)
        s2 = build_1m_seq_batch_nb(oc, hc, lc, cc, ei_2, sel)
        self.assertEqual(float(np.max(np.abs(s1 - s2))), 0.0)
        self.assertTrue(np.all(np.isfinite(s1)))
        self.assertTrue(np.all(np.isfinite(mf_1)))

    def test_02_gaf_symmetry_and_skew_symmetry(self):
        x = torch.linspace(-1.0, 1.0, 24).view(1, 1, 24).repeat(2, 3, 1)
        gaf = compute_gaf_tensor_torch(x)
        self.assertEqual(tuple(gaf.shape), (2, 6, 24, 24))
        gasf = gaf[:, :3]
        gadf = gaf[:, 3:]
        self.assertLess(float((gasf - gasf.transpose(-1, -2)).abs().max()), 1e-5)
        self.assertLess(float((gadf + gadf.transpose(-1, -2)).abs().max()), 1e-5)
        self.assertLess(float(torch.diagonal(gadf, dim1=-2, dim2=-1).abs().max()), 1e-5)

    def test_03_neural_forward_shapes_and_triple_barrier_targets(self):
        (m1_ts, o, h, l, c), (b_ts, b_c, b_atr) = _make_m1_5m(600, seed=13)
        y_tb, valid = compute_triple_barrier_targets_nb(
            b_ts, b_c, b_atr, m1_ts, o, h, l, c, 300, np.array([1, 2, 3, 5, 7, 10], dtype=np.int64)
        )
        self.assertGreater(int(valid.sum()), 400)
        self.assertTrue(np.all((y_tb[valid] == 0.0) | (y_tb[valid] == 1.0)))

        x = torch.randn(4, 6, SEQ_1M_LEN)
        for name in ("C1_GAF_CNN_2D", "C2_TIMESNET_FFT_2DCNN", "C3_PATCH_ITRANSFORMER"):
            net = build_candidate_net(name).eval()
            with torch.no_grad():
                p = torch.sigmoid(net(x))
            self.assertEqual(tuple(p.shape), (4, 6))
            self.assertTrue(torch.all(torch.isfinite(p)))
            self.assertTrue(torch.all((p > 0.0) & (p < 1.0)))

    def test_04_advisor_window_untouched(self):
        sha = hashlib.sha256(Path("/data/LGBM_copilot/src/advisor_window.py").read_bytes()).hexdigest()
        self.assertEqual(sha, EXPECTED_ADVISOR_SHA)


if __name__ == "__main__":
    unittest.main(verbosity=2)
