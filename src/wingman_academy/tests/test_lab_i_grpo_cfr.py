#!/usr/bin/env python3
"""
Unit tests for LAB-I 4-Column 15s CFR+ & GRPO Tacticians (`cfr_grpo_models.py`).
"""
from __future__ import annotations

import sys
import time
import unittest

import numpy as np

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy.cfr_grpo_models import (
    CFRPlusTactician,
    GRPOTactician,
    OnlinePresentCFRTracker,
    build_4col_15s_features,
    eval_15s_action_1s_nb,
    propose_15s_impulse_dir,
)


class TestLabIGrpoCfr(unittest.TestCase):
    def test_01_4col_features_symmetry_and_spoof_veto(self):
        v_long = build_4col_15s_features(
            1, 8.0, 2.0, 10.0, 15.0, 25.0, 4.0, 8.0, 15.0,
            0.3, 0.2, 0.4, 0.35, 0.25, 10000.0, 0.1, 0.2,
            0.03, 0.01, 0.02, 0.4, 0.3, 0.45, 0.2, 5.0,
        )
        v_short = build_4col_15s_features(
            -1, -8.0, -2.0, -10.0, -15.0, -25.0, -4.0, -8.0, -15.0,
            -0.3, -0.2, -0.4, -0.35, -0.25, -10000.0, 0.1, -0.2,
            -0.03, -0.01, -0.02, -0.4, -0.3, 0.45, 0.2, 5.0,
        )
        self.assertEqual(v_long.shape, (24,))
        self.assertTrue(np.allclose(v_long, v_short, atol=1e-6))

        # Spoof >= 0.35 vetoes entry
        d0, _ = propose_15s_impulse_dir(12.0, 20.0, 10.0, 0.5, 0.5, 0.05, 0.05, 5.0, False, 0.40)
        self.assertEqual(d0, 0)
        # Clean bullish 4-col impulse proposes LONG
        d1, s1 = propose_15s_impulse_dir(12.0, 20.0, 10.0, 0.5, 0.5, 0.05, 0.05, 5.0, False, 0.05)
        self.assertEqual(d1, 1)
        self.assertGreater(s1, 0.20)

    def test_02_pessimistic_1s_actions_and_raid_loss_cap(self):
        n = 260
        ts = 1798000000.0 + np.arange(n, dtype=np.float64)
        bid = np.full(n, 50000.0, dtype=np.float64)
        ask = np.full(n, 50005.0, dtype=np.float64)
        l2_flow = np.zeros(n, dtype=np.float64)
        rad_edge = np.zeros(n, dtype=np.float64)
        tremor = np.zeros(n, dtype=np.float64)

        # Action 1 (EARLY_HARVEST) harvests >= +$0.26 on Tremor spike
        bid[10:] = 50035.0
        ask[10:] = 50040.0
        tremor[10:] = 0.80
        u1, _, nl1, ec1 = eval_15s_action_1s_nb(ts, bid, ask, l2_flow, rad_edge, tremor, 0, 1, 1, 0.01, 20)
        self.assertAlmostEqual(u1, 0.30, places=3)  # 50035 - 50005 = +30 pt = +$0.30
        self.assertEqual(nl1, 1)
        self.assertEqual(ec1, 2)

        # Action 3 (RAID_2LEG) smooth selloff after 2nd leg MUST cap loss <= -$1.25 (stop_u = -$1.20)
        bid2 = np.full(n, 50000.0, dtype=np.float64)
        ask2 = np.full(n, 50005.0, dtype=np.float64)
        tr2 = np.zeros(n, dtype=np.float64)
        bid2[5:15] = 50025.0  # +20 pt -> opens 2nd leg @ ask=50030
        ask2[5:15] = 50030.0
        for s in range(15, n):
            px = max(49850.0, 50025.0 - 5.0 * (s - 14))
            bid2[s] = px
            ask2[s] = px + 5.0
        u3, _, nl3, ec3 = eval_15s_action_1s_nb(ts, bid2, ask2, l2_flow, rad_edge, tr2, 0, 1, 3, 0.01, 20)
        self.assertEqual(nl3, 2)
        self.assertEqual(ec3, 0)
        self.assertGreaterEqual(u3, -1.35)

        # Action 2 (MCTS_EXIT) runs cleanly on mild rally
        bid3 = np.full(n, 50000.0, dtype=np.float64)
        ask3 = np.full(n, 50005.0, dtype=np.float64)
        bid3[20:] = 50055.0
        ask3[20:] = 50060.0
        u2, _, nl2, _ = eval_15s_action_1s_nb(ts, bid3, ask3, np.full(n, -0.3), np.full(n, -0.2), np.full(n, 0.7), 0, 1, 2, 0.01, 20)
        self.assertEqual(nl2, 1)
        self.assertGreater(u2, 0.0)

    def test_03_cfr_plus_learns_dominant_and_wait_regimes(self):
        rng = np.random.default_rng(7)
        X = rng.normal(0.0, 0.2, size=(200, 24)).astype(np.float32)
        # Action 1 dominates strongly
        U_dom = np.tile(np.array([0.0, 0.35, -0.10, -0.20], dtype=np.float32), (200, 1))
        cfr = CFRPlusTactician().fit(X, U_dom, n_iters=150)
        p = cfr.predict_probs(X[:1])[0]
        self.assertGreater(float(p[1]), 0.70, f"CFR+ failed to favor dominant action: {p}")

        # All active actions negative -> WAIT (0) dominates
        U_neg = np.tile(np.array([0.0, -0.15, -0.25, -0.35], dtype=np.float32), (200, 1))
        cfr2 = CFRPlusTactician().fit(X, U_neg, n_iters=150)
        p2 = cfr2.predict_probs(X[:1])[0]
        self.assertGreater(float(p2[0]), 0.70, f"CFR+ failed to favor WAIT in negative regime: {p2}")

    def test_04_grpo_gpu_trains_fast_and_favors_best_action(self):
        rng = np.random.default_rng(11)
        X = rng.normal(0.0, 0.3, size=(240, 24)).astype(np.float32)
        U = np.tile(np.array([0.0, -0.10, 0.40, -0.25], dtype=np.float32), (240, 1))
        t0 = time.time()
        grpo = GRPOTactician(device="cuda").fit(X, U, epochs=40, batch_size=64, lr=3e-3, seed=42)
        dt = time.time() - t0
        self.assertLess(dt, 5.0)
        p = grpo.predict_probs(X).mean(axis=0)
        self.assertEqual(int(np.argmax(p)), 2, f"GRPO failed to pick best action 2: {p}")
        self.assertGreater(float(p[2]), 0.55)

    def test_05_online_present_cfr_adapts_within_10_samples(self):
        tr = OnlinePresentCFRTracker(window_sec=1800.0, decay_half_life_sec=300.0)
        t = 1000.0
        # Old trend phase: RAID_2LEG winning
        for _ in range(8):
            tr.update(t, np.array([0.0, 0.05, 0.0, 0.45]))
            t += 30.0
        p_trend, _ = tr.live_weights(t)
        self.assertEqual(int(np.argmax(p_trend)), 3)

        # Regime flips abruptly to toxic chop: EARLY_HARVEST / WAIT winning
        t += 400.0
        for _ in range(8):
            tr.update(t, np.array([0.0, 0.25, -0.35, -0.60]))
            t += 15.0
        p_chop, n_c = tr.live_weights(t)
        self.assertGreaterEqual(n_c, 8)
        self.assertEqual(int(np.argmax(p_chop)), 1, f"Online CFR+ failed to adapt: {p_chop}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
