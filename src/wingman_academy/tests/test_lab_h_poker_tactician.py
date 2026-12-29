#!/usr/bin/env python3
"""
Unit tests for LAB-H Poker/Chess MCTS + Live 1m Radar + Tremor/Doji Tactician.
Verifies:
  1. `compute_1m_series_tremor_doji` strict prefix causality (max_abs_diff == 0.0) & Doji detection.
  2. `_eval_one_poker_trade_1s` pessimistic SL-before-TP check.
  3. Zero post-entry timestamp leak: corrupting Radar bars AFTER exit/current second produces 0.0 diff.
  4. V1 Doji/Tremor No-Greed Harvest fires cleanly on >= +$0.28 when tremor >= 0.65.
  5. V1 Poker Early Fold fires cleanly on <= -$0.30 at >= 60s when both TCN & SMC flip opposite.
"""
from __future__ import annotations

import sys
import unittest

import numpy as np
import pandas as pd

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy.lab_h_mcts_poker_radar_tactician import _eval_one_poker_trade_1s
from wingman_academy.tremor_doji import compute_1m_series_tremor_doji


def _make_flat_1s(n_sec: int = 300, base: float = 50000.0, spread: float = 5.0):
    t0 = 1790000000
    ts = t0 + np.arange(n_sec, dtype=np.int64)
    bid = np.full(n_sec, base, dtype=np.float64)
    ask = np.full(n_sec, base + spread, dtype=np.float64)
    return ts, bid, ask, bid.copy(), bid.copy(), ask.copy(), ask.copy()


class TestLabHPokerTactician(unittest.TestCase):
    def test_01_vectorized_tremor_causality_and_doji_flag(self):
        t0 = 1790000000 - (1790000000 % 60)
        n = 40
        ts = t0 + np.arange(n, dtype=np.int64) * 60
        o = np.full(n, 48228.56)
        h = np.full(n, 48240.0)
        l = np.full(n, 48220.0)
        c = np.full(n, 48230.0)
        # Inject exact 10:50 UTC giant long-legged Doji across 5 M1 bars ending at idx=20
        o[16], h[16], l[16], c[16] = 48228.56, 48284.91, 48220.00, 48260.00
        o[17], h[17], l[17], c[17] = 48260.00, 48265.00, 48179.85, 48200.00
        o[18], h[18], l[18], c[18] = 48200.00, 48250.00, 48195.00, 48235.00
        o[19], h[19], l[19], c[19] = 48235.00, 48245.00, 48210.00, 48225.00
        o[20], h[20], l[20], c[20] = 48225.00, 48238.00, 48215.00, 48230.03
        df = pd.DataFrame({"ts": ts, "open": o, "high": h, "low": l, "close": c})
        target_cts = ts + 59
        atr_arr = np.full(n, 102.68)

        clean = compute_1m_series_tremor_doji(df, target_cts, atr_arr)
        self.assertGreaterEqual(float(clean["doji_score"][20]), 0.70)
        self.assertGreaterEqual(float(clean["tremor_score"][20]), 0.70)

        # Corrupt strictly AFTER bar 20 -> prefix 0..20 MUST be bit-identical (0.0 diff)
        df_c = df.copy()
        df_c.loc[21:, "high"] = 60000.0
        df_c.loc[21:, "low"] = 30000.0
        corr = compute_1m_series_tremor_doji(df_c, target_cts, atr_arr)
        diff = float(np.max(np.abs(clean["tremor_score"][:21] - corr["tremor_score"][:21])))
        self.assertEqual(diff, 0.0, f"Future leak in vectorized tremor: {diff}")

    def test_02_pessimistic_sl_before_tp(self):
        ts, bl, al, bmin, bmax, amin, amax = _make_flat_1s(250, base=50000.0, spread=5.0)
        # Trigger -0.25*ATR=-25pt pullback fill at s=10 (mid drops 50002.5 -> 49972.5)
        bl[10:], al[10:], bmin[10:], bmax[10:], amin[10:], amax[10:] = 49970.0, 49975.0, 49970.0, 49970.0, 49975.0, 49975.0
        # Entry ask1=49975. On bar s=15, BOTH SL (-180) and TP (+120) hit inside same 1s bar -> SL MUST win!
        bmin[15] = 49790.0
        bmax[15] = 50120.0
        sc_cts = np.array([ts[0] + 60, ts[0] + 120], dtype=np.int64)
        sc_t = np.array([0.02, 0.02], dtype=np.float64)
        sc_s = np.array([0.02, 0.02], dtype=np.float64)
        sc_tr = np.array([0.1, 0.1], dtype=np.float32)
        sc_sh = np.array([0, 0], dtype=np.int8)

        f, u, _, nl, ec = _eval_one_poker_trade_1s(
            ts, bl, al, bmin, bmax, amin, amax,
            sc_cts, sc_t, sc_s, sc_tr, sc_sh,
            0, 0, 1, 100.0, 0, 1, 0.01, 0.0, 10.0, 60,
        )
        self.assertEqual(f, 1)
        self.assertEqual(nl, 1)
        self.assertEqual(ec, 0)  # SL
        self.assertAlmostEqual(u, -1.80, places=4)

    def test_03_v1_no_greed_tremor_harvest_and_zero_post_leak(self):
        ts, bl, al, bmin, bmax, amin, amax = _make_flat_1s(250, base=50000.0, spread=5.0)
        # Pullback fill at s=10 (ask=49975)
        bl[10:], al[10:], bmin[10:], bmax[10:], amin[10:], amax[10:] = 49970.0, 49975.0, 49970.0, 49970.0, 49975.0, 49975.0
        # Price rallies +40 pt (bid=50015 -> +$0.40) by s=30
        bl[30:], al[30:], bmin[30:], bmax[30:], amin[30:], amax[30:] = 50015.0, 50020.0, 50015.0, 50015.0, 50020.0, 50020.0
        # 1m Radar closes at s=65 (dt=55s >= 45s) with critical Tremor/Doji=0.80 -> MUST harvest immediately!
        sc_cts = np.array([ts[0] - 1, ts[65], ts[125]], dtype=np.int64)
        sc_t = np.array([0.03, 0.02, -0.05], dtype=np.float64)
        sc_s = np.array([0.02, 0.01, -0.05], dtype=np.float64)
        sc_tr = np.array([0.1, 0.80, 0.1], dtype=np.float32)
        sc_sh = np.array([0, 0, 0], dtype=np.int8)

        r1 = _eval_one_poker_trade_1s(
            ts, bl, al, bmin, bmax, amin, amax,
            sc_cts, sc_t, sc_s, sc_tr, sc_sh,
            0, 0, 1, 100.0, 0, 1, 0.01, 0.0, 10.0, 60,
        )
        self.assertEqual(r1[4], 4)  # HARVEST
        self.assertAlmostEqual(r1[1], 0.40, places=4)

        # Corrupt Radar checkpoint AFTER exit (idx=2 at s=125) -> MUST produce identical result
        sc_t2 = sc_t.copy()
        sc_t2[2] = 0.99
        sc_tr2 = sc_tr.copy()
        sc_tr2[2] = 0.0
        r2 = _eval_one_poker_trade_1s(
            ts, bl, al, bmin, bmax, amin, amax,
            sc_cts, sc_t2, sc_s, sc_tr2, sc_sh,
            0, 0, 1, 100.0, 0, 1, 0.01, 0.0, 10.0, 60,
        )
        self.assertEqual(r1, r2)

    def test_04_v1_poker_early_fold_on_radar_flip(self):
        ts, bl, al, bmin, bmax, amin, amax = _make_flat_1s(250, base=50000.0, spread=5.0)
        # Pullback fill at s=10 (ask=49975)
        bl[10:], al[10:], bmin[10:], bmax[10:], amin[10:], amax[10:] = 49970.0, 49975.0, 49970.0, 49970.0, 49975.0, 49975.0
        # Price slips -45 pt (bid=49930 -> -$0.45) by s=40
        bl[40:], al[40:], bmin[40:], bmax[40:], amin[40:], amax[40:] = 49930.0, 49935.0, 49930.0, 49930.0, 49935.0, 49935.0
        # 1m Radar closes at s=75 (dt=65s >= 60s) with BOTH TCN & SMC flipped bearish!
        sc_cts = np.array([ts[0] - 1, ts[75]], dtype=np.int64)
        sc_t = np.array([0.03, -0.025], dtype=np.float64)
        sc_s = np.array([0.02, -0.020], dtype=np.float64)
        sc_tr = np.array([0.1, 0.25], dtype=np.float32)
        sc_sh = np.array([0, 0], dtype=np.int8)

        f, u, _, _, ec = _eval_one_poker_trade_1s(
            ts, bl, al, bmin, bmax, amin, amax,
            sc_cts, sc_t, sc_s, sc_tr, sc_sh,
            0, 0, 1, 100.0, 0, 1, 0.01, 0.0, 10.0, 60,
        )
        self.assertEqual(f, 1)
        self.assertEqual(ec, 5)  # EARLY_FOLD
        self.assertAlmostEqual(u, -0.45, places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
