#!/usr/bin/env python3
"""
Unit tests for LAB-F2 "Légzsák" (Wide Crash Airbag + Profit-Lock Airbag).
Verifies all 6 deterministic tests before running the 167M-tick benchmark:
  1. Sacred manual position never closed (manual_closed == 0 across all 5 modes)
  2. Normal noise 55pt dip does NOT deploy Légzsák (0 triggers, full gain)
  3. Catastrophic crash 420pt frozen by Crash/Dual/MCTS Légzsák (-$1.25..-$1.75 vs ~-$4.20)
  4. Rebound between the two recovers >= -$0.05 (vs -$0.32 unshielded, -$1.25 hard SL)
  5. Profit-lock Légzsák saves winner from snapback (> +$0.35 net vs -$1.20 unshielded)
  6. MCTS Légzsák latency < 1.0 ms/call after JIT warmup
"""
from __future__ import annotations

import sys
import time
import unittest
import numpy as np

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy.lab_f2_legzsak_mcts import (
    MODE_DUPLA_HEUR,
    MODE_KATASZTROFA_120,
    MODE_MCTS_LEGZSAK,
    MODE_NO_LEGZSAK,
    MODE_NYERO_80,
    mcts_choose_legzsak_nb,
    sim_single_trade_legzsak_1s,
)


def _make_1s_path(mids: np.ndarray, spread: float = 5.0):
    n = len(mids)
    ts = np.arange(1_700_000_000, 1_700_000_000 + n, dtype=np.int64)
    half = 0.5 * spread
    bid = mids - half
    ask = mids + half
    return ts, bid, ask, bid.copy(), bid.copy(), ask.copy(), ask.copy()


def _interp_segments(waypoints: list[float], steps_per_seg: int = 25) -> np.ndarray:
    pts = [waypoints[0]]
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        seg = np.linspace(a, b, steps_per_seg + 1)[1:]
        pts.extend(seg.tolist())
    return np.array(pts, dtype=np.float64)


class TestLabF2Legzsak(unittest.TestCase):
    def test_sacred_manual_position_never_closed(self):
        mids = _interp_segments([49997.5, 49900.0, 49700.0, 49950.0, 50120.0, 49850.0], steps_per_seg=20)
        ts, b, a, bmin, bmax, amin, amax = _make_1s_path(mids, spread=5.0)
        for mode in (MODE_NO_LEGZSAK, MODE_KATASZTROFA_120, MODE_NYERO_80, MODE_DUPLA_HEUR, MODE_MCTS_LEGZSAK):
            r = sim_single_trade_legzsak_1s(
                ts, b, a, bmin, bmax, amin, amax,
                0, 1, 100.0, 55.0, 0.56, 0.55, 0.52, 0, 1, mode,
                500.0, 500.0, 0, 0.0, len(ts) - 1,
            )
            self.assertEqual(r[9], 0, f"Mode {mode} violated sacred manual rule!")

    def test_normal_noise_55pt_dip_does_not_deploy_legzsak(self):
        # LONG ask=50,000 -> dips to bid=49,945 (-55pt) -> rallies to bid=50,180 (+180pt)
        mids = _interp_segments([49997.5, 49947.5, 50030.0, 50182.5], steps_per_seg=25)
        ts, b, a, bmin, bmax, amin, amax = _make_1s_path(mids, spread=5.0)
        for mode in (MODE_KATASZTROFA_120, MODE_DUPLA_HEUR, MODE_MCTS_LEGZSAK):
            r = sim_single_trade_legzsak_1s(
                ts, b, a, bmin, bmax, amin, amax,
                0, 1, 100.0, 55.0, 0.55, 0.54, 0.52, 0, 0, mode,
                500.0, 500.0, 0, 0.0, len(ts) - 1,
            )
            self.assertEqual(r[5], 0, f"Mode {mode} fired crash airbag on normal 55pt dip!")
            self.assertEqual(r[6], 0, f"Mode {mode} fired profit lock on rally without snapback!")
            self.assertAlmostEqual(r[0], 1.80, delta=0.05)

    def test_catastrophic_crash_420pt_frozen_by_legzsak(self):
        # LONG ask=50,000 -> crashes to bid=49,580 (-420pt)
        mids = _interp_segments([49997.5, 49880.0, 49720.0, 49582.5, 49582.5], steps_per_seg=25)
        ts, b, a, bmin, bmax, amin, amax = _make_1s_path(mids, spread=5.0)
        r_no = sim_single_trade_legzsak_1s(
            ts, b, a, bmin, bmax, amin, amax,
            0, 1, 100.0, 55.0, 0.50, 0.50, 0.50, 0, 0, MODE_NO_LEGZSAK,
            500.0, 600.0, 0, 0.0, len(ts) - 1,
        )
        self.assertAlmostEqual(r_no[0], -4.20, delta=0.06)
        for mode in (MODE_KATASZTROFA_120, MODE_DUPLA_HEUR, MODE_MCTS_LEGZSAK):
            r = sim_single_trade_legzsak_1s(
                ts, b, a, bmin, bmax, amin, amax,
                0, 1, 100.0, 55.0, 0.50, 0.50, 0.50, 0, 0, mode,
                500.0, 600.0, 0, 0.0, len(ts) - 1,
            )
            self.assertEqual(r[5], 1, f"Mode {mode} did not deploy crash airbag on 420pt crash!")
            self.assertGreater(r[0], -1.80, f"Mode {mode} loss too deep: {r[0]:.3f}")
            self.assertLess(r[0], -0.90, f"Mode {mode} unexpectedly high on straight crash: {r[0]:.3f}")

    def test_rebound_between_two_recovers_near_zero_or_positive(self):
        # LONG ask=50,000 -> drops to bid=49,810 (ask=49,815, +65pt past 49,880 trigger)
        # -> rebounds to bid=49,968 (ask=49,973).
        # Crash airbag banks ~+47pt (+$0.47), Pilot LONG finishes at -$0.32 -> combined ~+$0.15 (>= -$0.05!)
        mids = _interp_segments([49997.5, 49880.0, 49812.5, 49840.0, 49970.5], steps_per_seg=25)
        ts, b, a, bmin, bmax, amin, amax = _make_1s_path(mids, spread=5.0)
        r_no = sim_single_trade_legzsak_1s(
            ts, b, a, bmin, bmax, amin, amax,
            0, 1, 100.0, 55.0, 0.50, 0.50, 0.50, 0, 0, MODE_NO_LEGZSAK,
            500.0, 500.0, 0, 0.0, len(ts) - 1,
        )
        r_k = sim_single_trade_legzsak_1s(
            ts, b, a, bmin, bmax, amin, amax,
            0, 1, 100.0, 55.0, 0.50, 0.50, 0.50, 0, 0, MODE_KATASZTROFA_120,
            500.0, 500.0, 0, 0.0, len(ts) - 1,
        )
        self.assertAlmostEqual(r_no[0], -0.32, delta=0.05)
        self.assertEqual(r_k[5], 1)  # crash airbag triggered
        self.assertEqual(r_k[7], 1)  # rebound harvested
        self.assertGreaterEqual(r_k[0], -0.05, f"Expected rebound net >= -$0.05, got {r_k[0]:.4f}")

    def test_profit_lock_legzsak_saves_winner_from_snapback(self):
        # LONG ask=50,000 -> rallies to bid=50,115 (+115pt) -> snaps back to bid=49,880 (-120pt)
        mids = _interp_segments([49997.5, 50060.0, 50117.5, 50117.5, 50020.0, 49882.5], steps_per_seg=25)
        ts, b, a, bmin, bmax, amin, amax = _make_1s_path(mids, spread=5.0)
        r_no = sim_single_trade_legzsak_1s(
            ts, b, a, bmin, bmax, amin, amax,
            0, 1, 100.0, 55.0, 0.52, 0.51, 0.50, 0, 1, MODE_NO_LEGZSAK,
            500.0, 500.0, 0, 0.0, len(ts) - 1,
        )
        self.assertAlmostEqual(r_no[0], -1.20, delta=0.06)
        for mode in (MODE_NYERO_80, MODE_DUPLA_HEUR, MODE_MCTS_LEGZSAK):
            r = sim_single_trade_legzsak_1s(
                ts, b, a, bmin, bmax, amin, amax,
                0, 1, 100.0, 55.0, 0.52, 0.51, 0.50, 0, 1, mode,
                500.0, 500.0, 0, 0.0, len(ts) - 1,
            )
            self.assertEqual(r[6], 1, f"Mode {mode} did not trigger profit-lock airbag!")
            self.assertGreater(r[0], 0.35, f"Mode {mode} locked profit too low: {r[0]:.4f}")

    def test_mcts_legzsak_latency_under_1ms(self):
        # JIT warmup
        _ = mcts_choose_legzsak_nb(0.0, 0.0, 100.0, 1, 55.0, 0.56, 0.55, 0.52, 0, 1, 80.0, 5.0, 80, 12, 0.45, 42)
        t0 = time.perf_counter()
        n = 200
        for k in range(n):
            _ = mcts_choose_legzsak_nb(0.0, 0.0, 100.0, 1, 55.0, 0.56, 0.55, 0.52, 0, 1, 80.0, 5.0, 80, 12, 0.45, 42 + k)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / n
        self.assertLess(avg_ms, 1.0, f"MCTS Légzsák latency {avg_ms:.3f} ms >= 1.0 ms!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
