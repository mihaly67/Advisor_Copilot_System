#!/usr/bin/env python3
"""
Unit tests for LAB-G (`lab_g_pilot_radar_clone_1m.py`):
  1. Phase-shifted 5m bars match academy_radar_panel._build_rolling_5m_from_m1 exactly.
  2. Strict future-corruption causality on 1m compass features (max_abs_diff == 0.0).
  3. Scout + 1 LIMIT fills on ask_min/bid_max, harvests quick bounce profit, and caps crash <= -$1.85.
  4. Symmetrical features flip cleanly when BUY <-> SELL on mirrored series.
"""
from __future__ import annotations

import sys
import unittest
import numpy as np
import pandas as pd

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v9_guerrilla.features import resample_1s_to_5m_bars
from wingman_academy.academy_radar_panel import _build_rolling_5m_from_m1
from wingman_academy.lab_g_pilot_radar_clone_1m import (
    _eval_one_pilot_trade_1s,
    build_candidates_and_sym_features,
    build_phase_shifted_5m_bars,
    compute_m1_compass_features,
)


class TestLabGPilotClone(unittest.TestCase):
    def test_01_phase_shifted_5m_matches_panel_rolling_5m_exact(self):
        rng = np.random.default_rng(7)
        n = 60 * 40  # 40 full minutes
        t0 = 1_700_000_100  # aligned to exact minute
        ts = np.arange(t0, t0 + n, dtype=np.int64)
        mid = 50000.0 + np.cumsum(rng.normal(0.0, 2.0, size=n))
        df_m1 = resample_1s_to_5m_bars(ts.astype(np.float64), mid, bar_sec=60, drop_incomplete_last=True)
        for off in (0, 60, 120, 180, 240):
            # Panel rolling 5m ending at df_m1 index congruent to off//60
            k_end = len(df_m1)
            while k_end >= 25 and ((int(df_m1["ts"].iloc[k_end - 1]) + 60) % 300) != (off % 300):
                k_end -= 1
            if k_end < 25:
                continue
            pan_5m = _build_rolling_5m_from_m1(df_m1.iloc[:k_end].reset_index(drop=True), max_5m_bars=100)
            ph_5m = build_phase_shifted_5m_bars(ts, mid, off)
            merged = pan_5m.merge(ph_5m, on="ts", suffixes=("_p", "_s"))
            self.assertGreater(len(merged), 2)
            for col in ("open", "high", "low", "close"):
                diff = float(np.max(np.abs(merged[f"{col}_p"].to_numpy() - merged[f"{col}_s"].to_numpy())))
                self.assertEqual(diff, 0.0, f"Mismatch on off={off} col={col}: {diff}")

    def test_02_strict_future_corruption_causality_on_1m_features(self):
        rng = np.random.default_rng(11)
        n = 120
        ts = np.arange(1_700_000_100, 1_700_000_100 + n * 60, 60, dtype=np.int64)
        c = 50000.0 + np.cumsum(rng.normal(0.0, 15.0, size=n))
        df_a = pd.DataFrame({"ts": ts, "open": c - 2, "high": c + 12, "low": c - 12, "close": c})
        df_b = df_a.copy()
        cut = 70
        df_b.loc[cut:, ["open", "high", "low", "close"]] *= 1.5
        fa = compute_m1_compass_features(df_a).iloc[:cut]
        fb = compute_m1_compass_features(df_b).iloc[:cut]
        for col in fa.columns:
            if col == "close_ts":
                continue
            diff = float(np.max(np.abs(fa[col].to_numpy() - fb[col].to_numpy())))
            self.assertEqual(diff, 0.0, f"Future leak detected in {col}: {diff}")

    def test_03_scout_plus_limit_fills_on_ask_bid_and_caps_loss_180(self):
        # Case A: Pullback fills BUY_LIMIT then bounces for quick basket harvest (+$0.38)
        mids_a = np.concatenate([
            np.linspace(49997.5, 49960.0, 25),   # ask drops to 49962.5 <= lim 49970 -> fills!
            np.linspace(49960.0, 50012.0, 35),   # bounce -> basket TP +$0.38!
        ])
        ts_a = np.arange(1_700_000_000, 1_700_000_000 + len(mids_a), dtype=np.int64)
        b_a, a_a = mids_a - 2.5, mids_a + 2.5
        f, u, _, nl = _eval_one_pilot_trade_1s(ts_a, b_a, a_a, b_a, b_a, a_a, a_a, 0, 1, 100.0, 0, 1, 0.01, 0.0, 10.0, 60)
        self.assertEqual(f, 1)
        self.assertEqual(nl, 2, "BUY_LIMIT should have filled on ask_min pullback!")
        self.assertGreater(u, 0.30)

        # Case B: Straight crash -> basket loss strictly capped <= -$1.85!
        mids_b = np.linspace(49997.5, 49650.0, 60)
        ts_b = np.arange(1_700_000_000, 1_700_000_000 + len(mids_b), dtype=np.int64)
        b_b, a_b = mids_b - 2.5, mids_b + 2.5
        f2, u2, _, _ = _eval_one_pilot_trade_1s(ts_b, b_b, a_b, b_b, b_b, a_b, a_b, 0, 1, 100.0, 0, 1, 0.01, 0.0, 10.0, 60)
        self.assertEqual(f2, 1)
        self.assertGreaterEqual(u2, -1.85)

    def test_04_symmetrical_features_flip_cleanly(self):
        sc_buy = {
            "tcn_p6": np.array([[0.58, 0.56, 0.55, 0.54, 0.53, 0.52]], dtype=np.float32),
            "smc_p4": np.array([[0.55, 0.54, 0.53, 0.52]], dtype=np.float32),
            "thr_t6": np.array([0.04] * 6, dtype=np.float32),
            "thr_s4": np.array([0.03] * 4, dtype=np.float32),
            "is_shock": np.array([0], dtype=np.int8),
            "bull_dist_atr": np.array([0.5], dtype=np.float32),
            "bear_dist_atr": np.array([1.8], dtype=np.float32),
            "ret_1m_atr": np.array([0.2], dtype=np.float32),
            "ret_2m_atr": np.array([0.3], dtype=np.float32),
            "ret_3m_atr": np.array([0.4], dtype=np.float32),
            "ema3_8_1m_atr": np.array([0.15], dtype=np.float32),
            "ema8_20_1m_atr": np.array([0.25], dtype=np.float32),
            "close_pos_1m": np.array([0.6], dtype=np.float32),
            "er_20": np.array([0.4], dtype=np.float32),
            "mfe5": np.array([0.9], dtype=np.float32),
            "mfe10": np.array([1.3], dtype=np.float32),
            "p_shock": np.array([0.05], dtype=np.float32),
            "hmm_ent": np.array([0.3], dtype=np.float32),
            "hmm_dq": np.array([0.1], dtype=np.float32),
            "atr": np.array([100.0], dtype=np.float32),
            "er_m1_10": np.array([0.5], dtype=np.float32),
            "range_1m_atr": np.array([0.9], dtype=np.float32),
        }
        sc_sel = dict(sc_buy)
        sc_sel["tcn_p6"] = (1.0 - sc_buy["tcn_p6"]).astype(np.float32)
        sc_sel["smc_p4"] = (1.0 - sc_buy["smc_p4"]).astype(np.float32)
        sc_sel["bull_dist_atr"] = sc_buy["bear_dist_atr"].copy()
        sc_sel["bear_dist_atr"] = sc_buy["bull_dist_atr"].copy()
        for k in ("ret_1m_atr", "ret_2m_atr", "ret_3m_atr", "ema3_8_1m_atr", "ema8_20_1m_atr", "close_pos_1m"):
            sc_sel[k] = (-sc_buy[k]).astype(np.float32)

        _, db, Xb, rb = build_candidates_and_sym_features(sc_buy)
        _, ds, Xs, rs = build_candidates_and_sym_features(sc_sel)
        self.assertEqual(int(db[0]), 1)
        self.assertEqual(int(ds[0]), -1)
        self.assertEqual(bool(rb[0]), bool(rs[0]))
        self.assertTrue(np.allclose(Xb, Xs, atol=1e-6))


if __name__ == "__main__":
    unittest.main(verbosity=2)
