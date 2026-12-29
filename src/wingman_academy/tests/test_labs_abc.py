#!/usr/bin/env python3
"""Unit tests for LAB-A, LAB-B, LAB-C: causality (== 0.0), SL-before-TP, strict pullback fill."""
from __future__ import annotations

import sys
import unittest

import numpy as np
import pandas as pd

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy.data_5m_1m import build_price_features_causal
from wingman_academy.lab_a_regime_entry_5m import sim_regime_entry_1m
from wingman_academy.lab_b_raid_continuation import build_raid_features_causal
from wingman_academy.lab_c_fast_timeframes import build_causal_4m_from_1m
from wingman_academy.smc_short_horizon import build_causal_smc_features


class TestLabsABC(unittest.TestCase):
    def test_lab_a_strict_pullback_and_sl_before_tp(self) -> None:
        # Bar 0 drops to 69960 (triggers -$35 pullback fill at 69965), Bar 1 hits BOTH SL and TP -> must hit SL!
        m1_ts = np.array([300, 360, 420], dtype=np.int64)
        m1_o = np.array([70000.0, 69970.0, 69970.0])
        m1_h = np.array([70010.0, 70300.0, 70000.0])
        m1_l = np.array([69960.0, 69700.0, 69950.0])
        m1_c = np.array([69970.0, 69970.0, 69970.0])
        fl, u, ets, rsn, _ = sim_regime_entry_1m(
            m1_ts, m1_o, m1_h, m1_l, m1_c,
            np.array([299], dtype=np.int64), np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int8), np.array([1], dtype=np.int8), np.array([70000.0]),
            1, 2, 35.0, 4, 1.0, 1.6, 15, 6.0, 2.0, 1.5, 0.9, False, 5.0, 0.01,
        )
        self.assertEqual(int(fl[0]), 1)
        self.assertEqual(int(rsn[0]), -1, "Ambiguous bar after pullback fill must hit SL before TP!")

        # If pullback never reaches -$35, NO fill allowed!
        m1_l2 = np.array([69980.0, 69990.0, 69990.0])
        fl2, _, _, _, _ = sim_regime_entry_1m(
            m1_ts, m1_o, m1_h, m1_l2, m1_c,
            np.array([299], dtype=np.int64), np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int8), np.array([1], dtype=np.int8), np.array([70000.0]),
            1, 2, 35.0, 4, 1.0, 1.6, 15, 6.0, 2.0, 1.5, 0.9, False, 5.0, 0.01,
        )
        self.assertEqual(int(fl2[0]), 0, "Must not fill when pullback target not reached!")

    def test_lab_b_raid_features_causality_pm50(self) -> None:
        rng = np.random.default_rng(7)
        n = 600
        ts = np.arange(n, dtype=np.int64) * 300 + int(pd.Timestamp("2025-01-01T00:00:00Z").timestamp())
        c = 70000.0 + np.cumsum(rng.normal(0.0, 120.0, size=n))
        o = np.concatenate(([c[0]], c[:-1]))
        h = np.maximum(o, c) + rng.uniform(10.0, 100.0, size=n)
        l = np.minimum(o, c) - rng.uniform(10.0, 100.0, size=n)
        df = pd.DataFrame({"dt": pd.to_datetime(ts, unit="s", utc=True), "ts": ts, "year": 2025, "open": o, "high": h, "low": l, "close": c})
        sides = np.where(c >= o, 1, -1).astype(np.int8)
        t_cut = 407  # exact 1h boundary
        hmm_dummy = np.zeros((n, 7), dtype=np.float64)
        pf0 = build_price_features_causal(df)
        sf0, _, _ = build_causal_smc_features(df)
        rf0 = build_raid_features_causal(df, pf0, sf0, hmm_dummy, sides)

        for mult in (1.5, 0.5):
            dfc = df.copy()
            for col in ("open", "high", "low", "close"):
                dfc.loc[dfc.index > t_cut, col] *= mult
            pfc = build_price_features_causal(dfc)
            sfc, _, _ = build_causal_smc_features(dfc)
            rfc = build_raid_features_causal(dfc, pfc, sfc, hmm_dummy, sides)
            diff = float(np.max(np.abs(rf0.loc[:t_cut].to_numpy() - rfc.loc[:t_cut].to_numpy())))
            self.assertEqual(diff, 0.0, f"LAB-B raid feature leak mult={mult}: {diff}")

    def test_lab_c_4m_resampler_causality_pm50(self) -> None:
        n = 200
        t0 = int(pd.Timestamp("2025-01-01T00:00:00Z").timestamp())
        ts = t0 + np.arange(n, dtype=np.int64) * 60
        c = 70000.0 + np.arange(n, dtype=np.float64)
        o, h, l = c - 1.0, c + 2.0, c - 2.0
        b0 = build_causal_4m_from_1m(ts, o, h, l, c)
        # Corrupt strictly after minute 99 (bar 24 covers 96..99!)
        c2, o2, h2, l2 = c.copy(), o.copy(), h.copy(), l.copy()
        c2[100:] *= 1.5; o2[100:] *= 1.5; h2[100:] *= 1.5; l2[100:] *= 1.5
        b1 = build_causal_4m_from_1m(ts, o2, h2, l2, c2)
        for col in ("open", "high", "low", "close"):
            diff = float(np.max(np.abs(b0[col].iloc[:25].to_numpy() - b1[col].iloc[:25].to_numpy())))
            self.assertEqual(diff, 0.0, f"4m resampler leak col={col}: {diff}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
