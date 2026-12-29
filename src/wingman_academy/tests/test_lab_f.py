#!/usr/bin/env python3
"""
Unit tests for LAB-F MCTS Rear-Guard Opposite STOP Pending Shield.
Verifies all 5 exact scenarios on synthetic deterministic 1s OHLC series:
  1. Sacred manual position invariant (manual_positions_closed_by_wingman == 0)
  2. Crash (LONG @ 50,000 -> 49,750): shield caps tail loss around -$0.35..-$0.50 vs -$2.50 unshielded
  3. Rebound between the two (LONG @ 50,000 -> 49,915 -> 49,982): combined net > +$0.05 positive!
  4. Profitable LONG trailing (LONG @ 50,000 -> 50,085 -> 49,990): trails SELL_STOP above 50,000 -> positive!
  5. Whipsaw fakeout (LONG @ 50,000 -> wick 49,960 -> rally 50,090): cuts ONLY SHORT shield -> net > +$0.55!
"""
from __future__ import annotations

import sys
import unittest
import numpy as np

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy.lab_f_mcts_rearguard_shield import (
    MODE_HEURISTIC_TRAIL,
    MODE_MCTS_DEPTH3,
    MODE_NO_SHIELD,
    MODE_STATIC_40,
    first_passage_hit_prob,
    mcts_choose_shield_dist_nb,
    sim_single_trade_with_shield_1s,
)


def _make_1s_path(mids: np.ndarray, spread: float = 5.0):
    n = len(mids)
    ts = np.arange(1_700_000_000, 1_700_000_000 + n, dtype=np.int64)
    half = 0.5 * spread
    bid = mids - half
    ask = mids + half
    return ts, bid, ask, bid.copy(), bid.copy(), ask.copy(), ask.copy()


def _interp_segments(waypoints: list[float], steps_per_seg: int = 20) -> np.ndarray:
    pts = [waypoints[0]]
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        seg = np.linspace(a, b, steps_per_seg + 1)[1:]
        pts.extend(seg.tolist())
    return np.array(pts, dtype=np.float64)


class TestLabFMCTSShield(unittest.TestCase):
    def test_first_passage_noise_floor(self):
        p_near = first_passage_hit_prob(10.0, 15.0, 4.0)
        p_far = first_passage_hit_prob(60.0, 15.0, 4.0)
        self.assertGreater(p_near, 0.70)
        self.assertLess(p_far, 0.25)

    def test_mcts_selector_returns_valid_choice(self):
        a, dist, obj, br = mcts_choose_shield_dist_nb(
            0.0, 100.0, 1, 55.0, 0.58, 0.56, 0.53, 0, 5.0, 80, 12, 0.45, 20.0, 30.0, 14.0, 42
        )
        self.assertIn(a, (0, 1, 2, 3, 4))
        self.assertIn(br, (0, 1, 2))
        self.assertGreaterEqual(dist, 0.0)
        self.assertTrue(np.isfinite(obj))

    def test_scenario_crash_caps_tail_loss_and_preserves_manual(self):
        # Entry ask = 50,000.0 (mid = 49,997.5, spread = 5.0), crashes to mid = 49,752.5 (bid = 49,750.0)
        mids = _interp_segments([49997.5, 49960.0, 49850.0, 49752.5, 49752.5], steps_per_seg=25)
        ts, b, a, bmin, bmax, amin, amax = _make_1s_path(mids, spread=5.0)
        r_no = sim_single_trade_with_shield_1s(
            ts, b, a, bmin, bmax, amin, amax, 0, 1, 100.0, 50.0, 0.5, 0.5, 0.5, 0,
            MODE_NO_SHIELD, 500.0, 500.0, 0, 0.0, len(ts) - 1,
        )
        r_st = sim_single_trade_with_shield_1s(
            ts, b, a, bmin, bmax, amin, amax, 0, 1, 100.0, 50.0, 0.5, 0.5, 0.5, 0,
            MODE_STATIC_40, 500.0, 500.0, 0, 0.0, len(ts) - 1,
        )
        self.assertEqual(r_no[8], 0)
        self.assertEqual(r_st[8], 0)
        self.assertAlmostEqual(r_no[0], -2.50, delta=0.06)
        self.assertGreater(r_st[0], -0.55)
        self.assertLess(r_st[0], -0.30)
        self.assertGreaterEqual(r_st[4], 1)  # shield triggered

    def test_scenario_rebound_between_two_nets_positive(self):
        # LONG entry ask = 50,000.0 -> drops to bid 49,915 -> rebounds to bid 49,982 (ask 49,987)
        # SELL_STOP @ 49,960 triggers, hits +45pt peak at 49,915 (arms 30pt), trails 14pt -> closes ~49,929+5 = 49,934 (+$0.26)
        # Pilot LONG closes at 49,982 (-$0.18) -> combined ~+$0.08 > +$0.05!
        mids = _interp_segments([49997.5, 49960.0, 49917.5, 49935.0, 49984.5], steps_per_seg=25)
        ts, b, a, bmin, bmax, amin, amax = _make_1s_path(mids, spread=5.0)
        r = sim_single_trade_with_shield_1s(
            ts, b, a, bmin, bmax, amin, amax, 0, 1, 100.0, 50.0, 0.5, 0.5, 0.5, 0,
            MODE_STATIC_40, 500.0, 500.0, 0, 0.0, len(ts) - 1,
            whipsaw_cut_pts=20.0, rebound_arm_pts=30.0, rebound_trail_pts=14.0,
        )
        self.assertEqual(r[8], 0)
        self.assertEqual(r[4], 1)  # 1 shield trigger
        self.assertEqual(r[6], 1)  # 1 rebound harvest
        self.assertGreater(r[0], 0.05, f"Expected positive rebound net > +0.05, got {r[0]:.4f}")

    def test_scenario_profitable_long_trailing_locks_gain(self):
        # LONG @ 50,000 -> rallies to bid 50,085 -> reverses to bid 49,990
        # HEURISTIC_TRAIL (d=40pt) moves SELL_STOP up to ~50,045 -> triggers on drop, combined > +$0.30!
        mids = _interp_segments([49997.5, 50040.0, 50087.5, 50030.0, 49992.5], steps_per_seg=25)
        ts, b, a, bmin, bmax, amin, amax = _make_1s_path(mids, spread=5.0)
        r_h = sim_single_trade_with_shield_1s(
            ts, b, a, bmin, bmax, amin, amax, 0, 1, 100.0, 50.0, 0.5, 0.5, 0.5, 0,
            MODE_HEURISTIC_TRAIL, 500.0, 500.0, 0, 0.0, len(ts) - 1,
        )
        r_m = sim_single_trade_with_shield_1s(
            ts, b, a, bmin, bmax, amin, amax, 0, 1, 100.0, 50.0, 0.52, 0.50, 0.50, 0,
            MODE_MCTS_DEPTH3, 500.0, 500.0, 0, 0.0, len(ts) - 1,
        )
        self.assertEqual(r_h[8], 0)
        self.assertEqual(r_m[8], 0)
        self.assertGreater(r_h[0], 0.25, f"Heuristic trail should lock profit, got {r_h[0]:.4f}")
        self.assertGreater(r_m[0], 0.0, f"MCTS trail should lock positive profit, got {r_m[0]:.4f}")

    def test_scenario_whipsaw_fakeout_cuts_only_shield(self):
        # LONG @ 50,000 -> brief wick down to bid 49,960 (triggers SELL_STOP) -> rallies to bid 50,090
        # Shield cuts at -20pt (-$0.20), Pilot LONG rides to +$0.90 -> combined >= +$0.65 (> +$0.55!)
        mids = _interp_segments([49997.5, 49962.5, 49985.0, 50030.0, 50092.5], steps_per_seg=25)
        ts, b, a, bmin, bmax, amin, amax = _make_1s_path(mids, spread=5.0)
        r = sim_single_trade_with_shield_1s(
            ts, b, a, bmin, bmax, amin, amax, 0, 1, 100.0, 50.0, 0.5, 0.5, 0.5, 0,
            MODE_STATIC_40, 500.0, 500.0, 0, 0.0, len(ts) - 1,
            whipsaw_cut_pts=20.0, rebound_arm_pts=30.0, rebound_trail_pts=14.0,
            max_rearms=0,
        )
        self.assertEqual(r[8], 0)
        self.assertEqual(r[4], 1)  # triggered
        self.assertEqual(r[5], 1)  # whipsaw cut
        self.assertGreater(r[0], 0.55, f"Expected whipsaw combined net > +0.55, got {r[0]:.4f}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
