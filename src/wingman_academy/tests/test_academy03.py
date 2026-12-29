#!/usr/bin/env python3
"""Unit tests for ACADEMY-03: SL-before-TP, Giveback % math, Conflict veto = 0 trades."""
from __future__ import annotations

import sys
import unittest

import numpy as np
import pandas as pd

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy.consensus_and_exit import (
    build_consensus_signals,
    compute_exit_metrics,
    sim_exit_tactic_1m,
)


class TestAcademy03(unittest.TestCase):
    def test_sl_strictly_before_tp(self) -> None:
        # Bar 0 hits BOTH SL (-$2.00 = -200 pts) AND TP (+$1.50 = +150 pts) -> must exit SL (-1)!
        m1_ts = np.array([300, 360, 420], dtype=np.int64)
        m1_o = np.array([70000.0, 70000.0, 70000.0])
        m1_h = np.array([70300.0, 70000.0, 70000.0])
        m1_l = np.array([69700.0, 70000.0, 70000.0])
        m1_c = np.array([70000.0, 70000.0, 70000.0])
        fl, g, u, pk, hm, rs, et = sim_exit_tactic_1m(
            m1_ts, m1_o, m1_h, m1_l, m1_c,
            np.array([299], dtype=np.int64), np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int8), np.array([1], dtype=np.int8), np.array([70000.0]),
            1, 2.0, 1.5, 5.0, 1.5, 0.8, 2, 1.0, 10, 15, 5.0, 0.01, False,
        )
        self.assertEqual(int(fl[0]), 1)
        self.assertEqual(int(rs[0]), -1, "Ambiguous bar must hit SL before TP!")
        self.assertAlmostEqual(float(g[0]), -2.0, places=4)
        self.assertAlmostEqual(float(u[0]), -2.05, places=4)

    def test_stepped_anti_greed_lock_reduces_giveback(self) -> None:
        # Bar 0 rallies to +$2.00 (+200 pts), Bar 1 drops back to entry (0.0) -> E5 must lock $0.85!
        m1_ts = np.array([300, 360, 420], dtype=np.int64)
        m1_o = np.array([70000.0, 70150.0, 70000.0])
        m1_h = np.array([70200.0, 70160.0, 70010.0])
        m1_l = np.array([69990.0, 69950.0, 69990.0])
        m1_c = np.array([70150.0, 70000.0, 70000.0])
        # E1 (no lock, TP=$5) times out at $0.0 -> 100% giveback
        r1 = sim_exit_tactic_1m(
            m1_ts, m1_o, m1_h, m1_l, m1_c,
            np.array([299], dtype=np.int64), np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int8), np.array([2], dtype=np.int8), np.array([70000.0]),
            1, 2.0, 5.0, 5.0, 5.0, 1.0, 3, 1.0, 3, 3, 5.0, 0.01, False,
        )
        # E5 (step lock) locks $0.85 after bar 0 peaks at $2.00
        r5 = sim_exit_tactic_1m(
            m1_ts, m1_o, m1_h, m1_l, m1_c,
            np.array([299], dtype=np.int64), np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int8), np.array([2], dtype=np.int8), np.array([70000.0]),
            5, 2.0, 1.2, 8.0, 1.6, 0.9, 3, 1.0, 3, 3, 5.0, 0.01, False,
        )
        m1 = compute_exit_metrics(*r1, 1.0)
        m5 = compute_exit_metrics(*r5, 1.0)
        self.assertGreater(m5["gross_pnl_usd"], m1["gross_pnl_usd"])
        self.assertLess(m5["giveback_pct"], m1["giveback_pct"])

    def test_conflict_veto_produces_zero_trades(self) -> None:
        df = pd.DataFrame({
            "tcn_p_3m": [0.70, 0.30, 0.70, 0.50],
            "tcn_val_thr20_3m": [0.05, 0.05, 0.05, 0.05],
            "smc_lgb_p_3m": [0.30, 0.70, 0.70, 0.50],
            "smc_lgb_thr20_3m": [0.05, 0.05, 0.05, 0.05],
        })
        sig, masks = build_consensus_signals(df, 3, mode="agree_or_tcn_noveto")
        self.assertEqual(int(masks["conflict_veto"].sum()), 2)
        self.assertEqual(int(sig[0]), 0)
        self.assertEqual(int(sig[1]), 0)
        self.assertEqual(int(sig[2]), 1)
        self.assertEqual(int(sig[3]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
