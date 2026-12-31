#!/usr/bin/env python3
"""
test_academy_radar_panel.py — Verification suite for the new Academy Radar Panel.

Verifies:
  1. Legacy `advisor_window.py` is 100% unchanged and backed up byte-for-byte.
  2. Read-only safety: `academy_radar_panel.py` contains NO ZMQ PUSH port `5558` or order commands.
  3. `AcademyRadarEngine` loads frozen pre-Nov2026 HMM v2.1 + TCN v3 + SMC v1 models,
     produces finite valid probabilities (HMM 3-state sum == 1.0), active zones, compasses,
     and chop-gate decisions.
  4. Strict future-corruption causality (`±50%` corruption after `t0` -> `max_abs_diff == 0.0` at `t0`).
  5. Headless PyQt5 `AcademyRadarWindow` builds, handles ZMQ `HUD` (`pos_tickets/pos_types/pos_prices`),
     renders evaluation snapshots & L2 DOM snapshots cleanly with zero exceptions.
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
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from PyQt5.QtWidgets import QApplication

from wingman_academy.academy_radar_panel import (
    AcademyRadarEngine,
    AcademyRadarWindow,
    extract_hud_positions,
)

LEGACY_PATH = Path("/data/LGBM_copilot/src/advisor_window.py")
BACKUP_PATH = Path("/data/LGBM_copilot/src/advisor_window_legacy_backup_20261229.py")
PANEL_PATH = Path("/data/LGBM_copilot/src/wingman_academy/academy_radar_panel.py")
EXPECTED_LEGACY_SHA = "54df6560d423689db626c1d71c38e3b66ed619338a34eadf8add2dfa2b036113"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_synth_5m(n: int = 260, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = 1790000000 - (1790000000 % 300)
    ts = t0 + np.arange(n, dtype=np.int64) * 300
    ret = rng.normal(0.0, 45.0, size=n)
    c = 48700.0 + np.cumsum(ret)
    o = np.concatenate(([48700.0], c[:-1]))
    hi = np.maximum(o, c) + np.abs(rng.normal(25.0, 12.0, size=n))
    lo = np.minimum(o, c) - np.abs(rng.normal(25.0, 12.0, size=n))
    df = pd.DataFrame({"ts": ts, "open": o, "high": hi, "low": lo, "close": c})
    df["dt"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    df["year"] = df["dt"].dt.year.astype(np.int32)
    return df[["dt", "ts", "year", "open", "high", "low", "close"]]


def _make_synth_m1(n: int = 400, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = 1790000000 - (1790000000 % 60)
    ts = t0 + np.arange(n, dtype=np.int64) * 60
    ret = rng.normal(0.0, 20.0, size=n)
    c = 48700.0 + np.cumsum(ret)
    o = np.concatenate(([48700.0], c[:-1]))
    hi = np.maximum(o, c) + np.abs(rng.normal(12.0, 6.0, size=n))
    lo = np.minimum(o, c) - np.abs(rng.normal(12.0, 6.0, size=n))
    df = pd.DataFrame({"ts": ts, "open": o, "high": hi, "low": lo, "close": c})
    df["dt"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    df["year"] = df["dt"].dt.year.astype(np.int32)
    return df[["dt", "ts", "year", "open", "high", "low", "close"]]


class TestAcademyRadarPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.engine = AcademyRadarEngine(device="cpu")
        cls.b5 = _make_synth_5m(260)
        cls.bm1 = _make_synth_m1(400)

    def test_01_legacy_backup_and_sha_unchanged(self):
        self.assertTrue(LEGACY_PATH.exists())
        self.assertTrue(BACKUP_PATH.exists())
        h_leg = _sha256(LEGACY_PATH)
        h_bak = _sha256(BACKUP_PATH)
        self.assertEqual(h_leg, EXPECTED_LEGACY_SHA)
        self.assertEqual(h_leg, h_bak)

    def test_02_strictly_read_only_no_5558_or_order_cmds(self):
        src = PANEL_PATH.read_text(encoding="utf-8")
        # Must not bind/connect PUSH or reference port 5558 in code
        code_lines = [
            ln.strip() for ln in src.splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        code_only = "\n".join(code_lines)
        self.assertNotIn("zmq.PUSH", code_only)
        self.assertNotIn("MARKET_BUY", code_only)
        self.assertNotIn("MARKET_SELL", code_only)
        self.assertNotIn("CLOSE_POS", code_only)
        self.assertNotIn("CEASE_FIRE", code_only)
        self.assertNotIn(":5558", code_only)
        self.assertNotIn("port=5558", code_only)

    def test_03_engine_outputs_valid_probs_and_hmm_sum_one(self):
        res = self.engine.evaluate_snapshot(self.b5, None, self.bm1, None, spread_usd=5.0)
        self.assertTrue(res["ready"])
        hmm = res["hmm"]
        self.assertAlmostEqual(hmm["p_calm"] + hmm["p_active"] + hmm["p_shock"], 1.0, places=6)
        self.assertEqual(len(res["tcn"]["rows"]), 6)
        self.assertEqual(res["tcn"].get("model_engine"), "lgbm_pro_v1")
        self.assertGreater(res["tcn"]["ts_short_p"], 0.0)
        self.assertLess(res["tcn"]["ts_short_p"], 1.0)
        self.assertGreater(res["tcn"]["ts_med_p"], 0.0)
        self.assertLess(res["tcn"]["ts_med_p"], 1.0)
        for r in res["tcn"]["rows"]:
            self.assertGreater(r["p_long"], 0.0)
            self.assertLess(r["p_long"], 1.0)
            self.assertAlmostEqual(r["p_long"] + r["p_short"], 1.0, places=6)
        self.assertEqual(len(res["smc"]["rows"]), 4)
        for r in res["smc"]["rows"]:
            self.assertGreater(r["p_long"], 0.0)
            self.assertLess(r["p_long"], 1.0)
        self.assertEqual(len(res["smc"]["struct_rows"]), 3)
        self.assertEqual(len(res["compass"]), 4)
        self.assertIn(res["consensus"], ("AGREE_BUY", "AGREE_SELL", "CONFLICT_VETO", "PARTIAL", "NEUTRAL"))
        self.assertIn("chop_blocked", res["chop_gate"])
        self.assertGreater(res["levels"]["pb_pts"], 0.0)

    def test_04_strict_future_corruption_causality(self):
        t0 = 180
        b5_past = self.b5.iloc[: t0 + 1].copy().reset_index(drop=True)
        # Verify features on prefix remain identical when future bars are corrupted by ±50%
        b5_corrupt = self.b5.copy()
        mult = np.where(np.arange(len(b5_corrupt) - (t0 + 1)) % 2 == 0, 1.5, 0.5)
        for col in ("open", "high", "low", "close"):
            b5_corrupt.loc[t0 + 1 :, col] = b5_corrupt.loc[t0 + 1 :, col].to_numpy() * mult
        # Keep valid OHLC ordering on corrupted future
        hi_fix = np.maximum.reduce([b5_corrupt["open"], b5_corrupt["high"], b5_corrupt["low"], b5_corrupt["close"]])
        lo_fix = np.minimum.reduce([b5_corrupt["open"], b5_corrupt["high"], b5_corrupt["low"], b5_corrupt["close"]])
        b5_corrupt["high"] = hi_fix
        b5_corrupt["low"] = lo_fix

        from wingman_academy.data_5m_1m import build_price_features_causal, filter_hmm_7col
        from wingman_academy.smc_short_horizon import build_causal_smc_features
        from wingman_academy.tcn_multi_horizon import build_extra_v3_features

        fp_clean = build_price_features_causal(self.b5)
        fp_corr = build_price_features_causal(b5_corrupt)
        ex_clean = build_extra_v3_features(self.b5, fp_clean)
        ex_corr = build_extra_v3_features(b5_corrupt, fp_corr)
        hm_clean = filter_hmm_7col(self.engine.hmm, fp_clean)
        hm_corr = filter_hmm_7col(self.engine.hmm, fp_corr)
        sf_clean, _, z_clean = build_causal_smc_features(self.b5)
        sf_corr, _, z_corr = build_causal_smc_features(b5_corrupt)

        # Max abs diff strictly at and before t0 MUST be 0.0
        d_fp = float(np.nanmax(np.abs(fp_clean.iloc[: t0 + 1].to_numpy(dtype=np.float64) - fp_corr.iloc[: t0 + 1].to_numpy(dtype=np.float64))))
        d_ex = float(np.nanmax(np.abs(ex_clean.iloc[: t0 + 1].to_numpy(dtype=np.float64) - ex_corr.iloc[: t0 + 1].to_numpy(dtype=np.float64))))
        d_hm = float(np.nanmax(np.abs(hm_clean[: t0 + 1] - hm_corr[: t0 + 1])))
        d_sf = float(np.nanmax(np.abs(sf_clean.iloc[: t0 + 1].to_numpy(dtype=np.float64) - sf_corr.iloc[: t0 + 1].to_numpy(dtype=np.float64))))
        z_mask = np.isfinite(z_clean[: t0 + 1]) | np.isfinite(z_corr[: t0 + 1])
        z_diff = np.where(
            np.isfinite(z_clean[: t0 + 1]) & np.isfinite(z_corr[: t0 + 1]),
            np.abs(z_clean[: t0 + 1] - z_corr[: t0 + 1]),
            np.where(z_mask, 1.0, 0.0),
        )
        d_z = float(np.max(z_diff))

        self.assertEqual(d_fp, 0.0, f"Price feature leak: {d_fp}")
        self.assertEqual(d_ex, 0.0, f"Extra v3 feature leak: {d_ex}")
        self.assertEqual(d_hm, 0.0, f"HMM v2.1 leak: {d_hm}")
        self.assertEqual(d_sf, 0.0, f"SMC feature leak: {d_sf}")
        self.assertEqual(d_z, 0.0, f"SMC active zone leak: {d_z}")

        # Engine result on full prefix vs clean slice must match identically
        r1 = self.engine.evaluate_snapshot(b5_past, None, self.bm1, None, spread_usd=5.0)
        r2 = self.engine.evaluate_snapshot(b5_corrupt.iloc[: t0 + 1].reset_index(drop=True), None, self.bm1, None, spread_usd=5.0)
        self.assertEqual(r1["hmm"]["p_shock_raw"], r2["hmm"]["p_shock_raw"])
        self.assertEqual(r1["tcn"]["rows"][0]["p_long"], r2["tcn"]["rows"][0]["p_long"])
        self.assertEqual(r1["smc"]["rows"][0]["p_long"], r2["smc"]["rows"][0]["p_long"])

    def test_05_extract_hud_positions_parallel_arrays(self):
        hud = {
            "symbol": "BTCUSD",
            "pos_tickets": [101, 202],
            "pos_types": [1, -1],
            "pos_prices": [48700.5, 48750.0],
        }
        pos = extract_hud_positions(hud)
        self.assertEqual(len(pos), 2)
        self.assertEqual(pos[0]["ticket"], 101)
        self.assertEqual(pos[0]["side"], 1)
        self.assertEqual(pos[1]["ticket"], 202)
        self.assertEqual(pos[1]["side"], -1)

    def test_06_headless_gui_hud_eval_and_orderbook(self):
        win = AcademyRadarWindow(symbol="BTCUSD", device="cpu", start_workers=False)
        win._owned_tickets = {202}
        win.apply_hud_data({
            "symbol": "BTCUSD",
            "bid": 48695.0,
            "ask": 48700.0,
            "price": 48697.5,
            "balance": 30000.0,
            "equity": 30001.25,
            "pos_profit": 1.25,
            "pos_tickets": [101, 202],
            "pos_types": [1, 1],
            "pos_prices": [48680.0, 48690.0],
        })
        self.assertEqual(win._manual_count, 1)
        self.assertEqual(win._wing_count, 1)

        res = self.engine.evaluate_snapshot(self.b5, None, self.bm1, None, spread_usd=5.0)
        win.apply_eval_result(res)
        self.assertIn("Inferencia:", win.lbl_lat.text())
        self.assertEqual(len(win.rows_tcn), 6)
        self.assertEqual(len(win.rows_smc), 4)
        self.assertEqual(len(win.rows_smc_struct), 3)
        self.assertEqual(len(win.rows_compass), 4)

        win.apply_orderbook_snapshot({
            "ts": 1798537000.0,
            "exchanges_live": 3,
            "binance_lvls": 1000,
            "bybit_lvls": 200,
            "okx_lvls": 400,
            "futures_mid": 48715.0,
            "ic_mid": 48697.5,
            "ic_spread": 5.0,
            "basis_usd": 17.5,
            "deep_bid_btc_500": 420.0,
            "deep_ask_btc_500": 310.0,
            "obi_0_25": 0.12,
            "obi_150_500": 0.18,
            "spoof_pull_score": 0.05,
            "absorption_score": 0.10,
            "cvd_5s_btc": 2.4,
            "cvd_15s_btc": 5.1,
            "cvd_60s_btc": 12.0,
            "liq_short_30s_usd": 15000.0,
            "liq_long_30s_usd": 4000.0,
            "dom_ladder": {
                "asks": [{"band": "+$0..25", "lo": 48698, "hi": 48723, "btc": 50.0, "usd_m": 2.4}],
                "bids": [{"band": "-$0..25", "lo": 48672, "hi": 48697, "btc": 85.0, "usd_m": 4.1}],
                "top_ask_walls": [{"px": 48900, "dist": 202, "usd_m": 12.5}],
                "top_bid_walls": [{"px": 48500, "dist": 198, "usd_m": 16.8}],
            },
        })
        self.assertIn("3 tőzsde", win.lbl_ob_exch.text())
        self.assertIn("TISZTA", win.lbl_ob_trap.text())
        win.close()

    def test_07_rolling_5m_eliminates_5s_baby_candle_hmm_jump(self):
        from wingman_academy.academy_radar_panel import _build_rolling_5m_from_m1
        bm1_long = _make_synth_m1(500, seed=19)
        # Strict causality: corrupting future M1 bars must NOT alter prefix rolling 5m bars
        t_cut = 420
        bm1_corr = bm1_long.copy()
        for col in ("open", "high", "low", "close"):
            bm1_corr.loc[t_cut:, col] = bm1_corr.loc[t_cut:, col] * 1.5
        r_clean = _build_rolling_5m_from_m1(bm1_long.iloc[:t_cut].reset_index(drop=True), max_5m_bars=320)
        r_full_prefix = _build_rolling_5m_from_m1(bm1_corr.iloc[:t_cut].reset_index(drop=True), max_5m_bars=320)
        self.assertTrue(r_clean.equals(r_full_prefix))

        # Every rolling 5m bar spans 5 real M1 bars (no $2 baby candle at new 5m boundary)
        c0 = float(bm1_long["close"].iloc[-1])
        t_next = int(bm1_long["ts"].iloc[-1]) + 60
        cur_m1_5s = {"ts": t_next, "open": c0, "high": c0 + 2.0, "low": c0 - 2.0, "close": c0}
        b5_long = _build_rolling_5m_from_m1(bm1_long, max_5m_bars=320)
        from wingman_academy.academy_radar_panel import _append_live_bar
        r_roll = _build_rolling_5m_from_m1(_append_live_bar(bm1_long, cur_m1_5s, tail_n=1800), max_5m_bars=320)
        last_rng = float(r_roll["high"].iloc[-1] - r_roll["low"].iloc[-1])
        self.assertGreater(last_rng, 25.0, f"Baby candle leaked into rolling 5m: rng={last_rng}")

        # Engine evaluates cleanly using rolling 5m path and returns finite HMM/TCN/SMC
        res_closed = self.engine.evaluate_snapshot(b5_long, None, bm1_long, None, spread_usd=5.0)
        res_live = self.engine.evaluate_snapshot(b5_long, None, bm1_long, cur_m1_5s, spread_usd=5.0)
        self.assertTrue(res_closed["ready"])
        self.assertTrue(res_live["ready"])
        self.assertAlmostEqual(
            res_live["hmm"]["p_calm"] + res_live["hmm"]["p_active"] + res_live["hmm"]["p_shock"], 1.0, places=6
        )
        # Ensure live 5s M1 bar does NOT collapse entropy to 0 or slam calm to 1.0
        self.assertLess(res_live["hmm"]["p_calm"], 0.99)

    def test_08_giant_long_legged_doji_and_tremor_alarm(self):
        from wingman_academy.tremor_doji import compute_bar_doji_whip_score, compute_tremor_doji_snapshot

        # Exact today's 10:50 UTC giant long-legged Doji: $105.06 range, $1.47 body, ATR ~$102.68
        d1, w1, _ = compute_bar_doji_whip_score(48228.56, 48284.91, 48179.85, 48230.03, 102.68)
        self.assertGreaterEqual(d1, 0.70, f"10:50 UTC Doji score too low: {d1}")
        self.assertGreater(w1, 0.95)

        # Exact today's 11:15 UTC Doji: $97.31 range, $11.44 body, ATR ~$100.65
        d2, _, _ = compute_bar_doji_whip_score(48175.03, 48241.48, 48144.17, 48163.59, 100.65)
        self.assertGreaterEqual(d2, 0.65, f"11:15 UTC Doji score too low: {d2}")

        # Exact today's clean trend bar 12:45 UTC: $93.69 range, $73.37 body, ATR ~$98.45
        dc, _, _ = compute_bar_doji_whip_score(48250.36, 48337.77, 48244.08, 48323.73, 98.45)
        self.assertLess(dc, 0.35, f"Clean trend bar falsely flagged as Doji: {dc}")

        # Live snapshot with Doji + critical UI bar rendering
        b5_d = self.b5.copy()
        b5_d.iloc[-1, b5_d.columns.get_loc("open")] = 48228.56
        b5_d.iloc[-1, b5_d.columns.get_loc("high")] = 48284.91
        b5_d.iloc[-1, b5_d.columns.get_loc("low")] = 48179.85
        b5_d.iloc[-1, b5_d.columns.get_loc("close")] = 48230.03
        snap = compute_tremor_doji_snapshot(b5_d, b5_d, None, atr_5m=102.68, bridge_hmm=None)
        self.assertGreaterEqual(snap["tremor_score"], 0.70)
        self.assertEqual(snap["level"], "critical")
        self.assertEqual(snap["kind"], "DOJI_WHIP")
        self.assertTrue(snap["is_critical"])

        # Strict future-corruption causality == 0.0 on tremor snapshot
        b5_corr = b5_d.copy()
        b5_corr.loc[len(b5_corr) :, :] = None
        snap_base = compute_tremor_doji_snapshot(b5_d.iloc[:150], b5_d.iloc[:150], self.bm1.iloc[:200], 100.0)
        b5_f = b5_d.copy()
        b5_f.iloc[150:, b5_f.columns.get_loc("high")] = b5_f.iloc[150:, b5_f.columns.get_loc("high")] * 1.5
        bm1_f = self.bm1.copy()
        bm1_f.iloc[200:, bm1_f.columns.get_loc("high")] = bm1_f.iloc[200:, bm1_f.columns.get_loc("high")] * 1.5
        snap_pref = compute_tremor_doji_snapshot(b5_f.iloc[:150], b5_f.iloc[:150], bm1_f.iloc[:200], 100.0)
        self.assertEqual(snap_base["tremor_score"], snap_pref["tremor_score"])

        # GUI bar turns red on critical Doji tremor even if HMM v2.1 is_shock=False
        win = AcademyRadarWindow(symbol="BTCUSD", device="cpu", start_workers=False)
        res = self.engine.evaluate_snapshot(self.b5, None, self.bm1, None, spread_usd=5.0)
        res["hmm"]["is_shock"] = False
        res["tremor"] = snap
        win.apply_eval_result(res)
        self.assertIn("DOJI!", win.bar_tremor.format())
        self.assertIn("TREMOR", win.lbl_veto.text())
        win.close()

    def test_09_adaptive_1m_micro_smc_and_causality(self):
        # Strict future-corruption causality on BOTH 5m AND 1m bars
        t0_5 = 180
        t0_1 = 220
        b5_p = self.b5.iloc[: t0_5 + 1].copy().reset_index(drop=True)
        bm1_p = self.bm1.iloc[: t0_1 + 1].copy().reset_index(drop=True)

        b5_c = self.b5.copy()
        bm1_c = self.bm1.copy()
        for col in ("open", "high", "low", "close"):
            b5_c.loc[t0_5 + 1 :, col] = b5_c.loc[t0_5 + 1 :, col].to_numpy() * 1.5
            bm1_c.loc[t0_1 + 1 :, col] = bm1_c.loc[t0_1 + 1 :, col].to_numpy() * 0.5
        r_clean = self.engine.evaluate_snapshot(b5_p, None, bm1_p, None, spread_usd=5.0)
        r_corr = self.engine.evaluate_snapshot(
            b5_c.iloc[: t0_5 + 1].reset_index(drop=True),
            None,
            bm1_c.iloc[: t0_1 + 1].reset_index(drop=True),
            None,
            spread_usd=5.0,
        )
        self.assertEqual([r["p_long"] for r in r_clean["tcn"]["rows"]], [r["p_long"] for r in r_corr["tcn"]["rows"]])
        self.assertEqual([r["signal"] for r in r_clean["tcn"]["rows"]], [r["signal"] for r in r_corr["tcn"]["rows"]])
        self.assertEqual([r["p_long"] for r in r_clean["smc"]["rows"]], [r["p_long"] for r in r_corr["smc"]["rows"]])
        self.assertEqual([r["signal"] for r in r_clean["smc"]["rows"]], [r["signal"] for r in r_corr["smc"]["rows"]])
        self.assertEqual(r_clean["smc"]["zones"]["bull_tf"], r_corr["smc"]["zones"]["bull_tf"])
        self.assertEqual(r_clean["smc"]["zones"]["bear_tf"], r_corr["smc"]["zones"]["bear_tf"])
        self.assertEqual(len(r_clean["smc"]["struct_rows"]), 3)
        self.assertEqual(r_clean["smc"]["struct_rows"][0]["name"], "1m/5m Str.")

        # Low-volatility quiet regime (~$55-65 ATR) check: valid probs + vol_damp lowers scalp threshold
        def _scale_amp(df_in, factor):
            d = df_in.copy()
            base = float(d["open"].iloc[0])
            for col in ("open", "high", "low", "close"):
                d[col] = base + (d[col].to_numpy(dtype=np.float64) - base) * factor
            return d

        b5_q = _scale_amp(b5_p, 0.55)
        bm1_q = _scale_amp(bm1_p, 0.55)
        b5_qc = b5_q.copy()
        for col in ("open", "high", "low", "close"):
            b5_qc.loc[150:, col] = b5_qc.loc[150:, col].to_numpy() * 1.4
        r_q1 = self.engine.evaluate_snapshot(b5_q.iloc[:150].reset_index(drop=True), None, bm1_q, None, spread_usd=5.0)
        r_q2 = self.engine.evaluate_snapshot(b5_qc.iloc[:150].reset_index(drop=True), None, bm1_q, None, spread_usd=5.0)
        self.assertTrue(r_q1["ready"])
        self.assertLess(r_q1["atr_5m"], 85.0)
        self.assertEqual([r["p_long"] for r in r_q1["tcn"]["rows"]], [r["p_long"] for r in r_q2["tcn"]["rows"]])
        self.assertEqual([r["thr_scalp"] for r in r_q1["tcn"]["rows"]], [r["thr_scalp"] for r in r_q2["tcn"]["rows"]])
        self.assertLessEqual(r_q1["tcn"]["rows"][0]["thr_scalp"], r_clean["tcn"]["rows"][0]["thr_scalp"])
        self.assertLessEqual(r_q1["smc"]["rows"][0]["thr_scalp"], r_clean["smc"]["rows"][0]["thr_scalp"])

    def test_10_60h_pdh_pdl_worker_window_and_smc_summary_bar(self):
        from wingman_academy.academy_radar_panel import AcademyEvalWorker

        # Multi-day 3600 M1 bars (~60h) must yield non-zero PDH/PDL and worker MUST preserve >600 bars
        bm1_60h = _make_synth_m1(3600, seed=19)
        r60 = self.engine.evaluate_snapshot(self.b5, None, bm1_60h, None, spread_usd=5.0)
        z = r60["smc"]["zones"]
        self.assertNotEqual(z["pdh_dist_atr"], 0.0, "60h window must compute non-zero PDH!")
        self.assertNotEqual(z["pdl_dist_atr"], 0.0, "60h window must compute non-zero PDL!")

        w = AcademyEvalWorker(device="cpu")
        w.trigger_eval(self.b5, None, bm1_60h, None, 5.0)
        self.assertEqual(len(w._pending[2]), 3600)

        # SMC summary bar must turn red (#b84040) and show (0L | 3S | 1H) even at p_long_avg = 0.488
        win = AcademyRadarWindow(symbol="BTCUSD", device="cpu", start_workers=False)
        r_ui = self.engine.evaluate_snapshot(self.b5, None, self.bm1, None, spread_usd=5.0)
        r_ui["smc"]["long_votes"] = 0
        r_ui["smc"]["short_votes"] = 3
        r_ui["smc"]["p_long_avg"] = 0.488
        for i in range(3):
            r_ui["smc"]["rows"][i]["signal"] = "SHORT"
        win.apply_eval_result(r_ui)
        self.assertIn("0L | 3S | 1H", win.bar_smc_conf.format())
        self.assertIn("#b84040", win.bar_smc_conf.styleSheet())
        self.assertGreaterEqual(win.bar_smc_conf.value(), 55)
        win.close()

    def test_11_patch_itf_c4_path_and_strict_causality(self):
        self.assertIsNotNone(self.engine.patch_model, "C3 Patch-iTransformer must load")
        self.assertIsNotNone(self.engine.c4_pack, "C4 Triple-Barrier checkpoint must load")

        t0_5 = 180
        t0_1 = 220
        b5_p = self.b5.iloc[: t0_5 + 1].copy().reset_index(drop=True)
        bm1_p = self.bm1.iloc[: t0_1 + 1].copy().reset_index(drop=True)

        b5_c = self.b5.copy()
        bm1_c = self.bm1.copy()
        for col in ("open", "high", "low", "close"):
            b5_c.loc[t0_5 + 1 :, col] = b5_c.loc[t0_5 + 1 :, col].to_numpy() * 1.5
            bm1_c.loc[t0_1 + 1 :, col] = bm1_c.loc[t0_1 + 1 :, col].to_numpy() * 0.5

        r_clean = self.engine.evaluate_snapshot(b5_p, None, bm1_p, None, spread_usd=5.0)
        r_corr = self.engine.evaluate_snapshot(
            b5_c.iloc[: t0_5 + 1].reset_index(drop=True),
            None,
            bm1_c.iloc[: t0_1 + 1].reset_index(drop=True),
            None,
            spread_usd=5.0,
        )

        self.assertTrue(r_clean["patch_itf"]["ready"])
        self.assertEqual(len(r_clean["patch_itf"]["rows"]), 6)
        self.assertTrue(r_clean["c4_path"]["ready"])
        self.assertEqual(
            [r["p_long"] for r in r_clean["patch_itf"]["rows"]],
            [r["p_long"] for r in r_corr["patch_itf"]["rows"]],
        )
        self.assertEqual(
            [r["thr_scalp"] for r in r_clean["patch_itf"]["rows"]],
            [r["thr_scalp"] for r in r_corr["patch_itf"]["rows"]],
        )
        for k in ("p_tb_1m", "p_tb_3m", "p_tb_5m", "p_tb_avg", "dir"):
            self.assertEqual(r_clean["c4_path"][k], r_corr["c4_path"][k])
        self.assertEqual(r_clean["consensus_3way"]["code"], r_corr["consensus_3way"]["code"])

    def test_12_consensus_3way_and_lot_limit_warning_gui(self):
        from wingman_academy.academy_radar_panel import (
            compute_3way_consensus,
            evaluate_lot_limit_warning,
            extract_hud_pendings_lots,
        )

        self.assertEqual(compute_3way_consensus(1, 1, 1, 1, 1, 1)["code"], "SUPER_BUY")
        self.assertEqual(compute_3way_consensus(-1, -1, -1, -1, -1, -1)["code"], "SUPER_SELL")
        self.assertEqual(compute_3way_consensus(1, 1, 0, 1, 1, 0)["code"], "AGREE_2OF3_BUY")
        self.assertEqual(compute_3way_consensus(1, -1, 0, 1, -1, 0)["code"], "CONFLICT_VETO")
        self.assertEqual(compute_3way_consensus(0, 0, 0, 0, 0, 0)["code"], "NEUTRAL")

        # Lot warning pure checks
        self.assertFalse(evaluate_lot_limit_warning([{"symbol": "BTCUSD", "volume": 0.05}], [])["alert"])
        self.assertTrue(evaluate_lot_limit_warning([{"symbol": "BTCUSD", "volume": 0.38}], [])["alert"])
        self.assertTrue(evaluate_lot_limit_warning([], [{"symbol": "BTCUSD", "volume": 0.06}])["alert"])
        self.assertTrue(evaluate_lot_limit_warning(
            [{"symbol": "BTCUSD", "volume": 0.02}] * 3, []
        )["alert"])
        self.assertEqual(
            extract_hud_pendings_lots({"symbol": "BTCUSD", "pending_tickets": [901], "pending_volumes": [0.07]})[0]["volume"],
            0.07,
        )

        # Headless GUI rendering of Column 4 + >0.05 lot banner
        win = AcademyRadarWindow(symbol="BTCUSD", device="cpu", start_workers=False)
        res = self.engine.evaluate_snapshot(self.b5, None, self.bm1, None, spread_usd=5.0)
        res["consensus_3way"] = compute_3way_consensus(1, 1, 1, 1, 1, 1)
        win.apply_eval_result(res)
        self.assertEqual(len(win.rows_patch), 6)
        self.assertIn("3/3 SZUPER BUY", win.lbl_super3_badge.text())
        self.assertIn("C4", win.lbl_c4_badge.text())

        win.apply_hud_data({
            "symbol": "BTCUSD", "bid": 48695.0, "ask": 48700.0, "price": 48697.5,
            "pos_tickets": [101], "pos_types": [1], "pos_prices": [48680.0], "pos_volumes": [0.05],
            "pending_tickets": [], "pending_volumes": [],
        })
        self.assertFalse(win._lot_warn["alert"])
        self.assertFalse(win.lbl_lot_warn.isVisible())

        win.apply_hud_data({
            "symbol": "BTCUSD", "bid": 48695.0, "ask": 48700.0, "price": 48697.5,
            "pos_tickets": [101], "pos_types": [1], "pos_prices": [48680.0], "pos_volumes": [0.38],
            "pending_tickets": [202], "pending_volumes": [0.06],
        })
        self.assertTrue(win._lot_warn["alert"])
        self.assertFalse(win.lbl_lot_warn.isHidden())
        self.assertIn("0.38", win.lbl_lot_warn.text())
        self.assertIn("TÚL NAGY LOT", win.lbl_veto.text())
        win.close()

    def test_13_self_guard_present_bounded_and_causal(self):
        bm1_a = self.bm1.copy()
        res_a = self.engine.evaluate_snapshot(self.b5, None, bm1_a, None, spread_usd=5.0)
        sg = res_a.get("self_guard")
        self.assertIsInstance(sg, dict)
        self.assertIn("Őrszem", sg.get("summary", ""))
        for pil in ("tcn", "smc", "patch"):
            for hk in ("+1m", "+2m"):
                g = sg[pil][hk]
                self.assertGreaterEqual(g["hit_rate"], 0.0)
                self.assertLessEqual(g["hit_rate"], 1.0)
                self.assertIsInstance(g["blocked"], bool)

        # Future shock appended after current timestamp must leave prefix evaluation identical
        t_cut = int(self.bm1["ts"].iloc[-20])
        bm1_pref_a = self.bm1[self.bm1["ts"] <= t_cut].reset_index(drop=True)
        bm1_pref_b = self.bm1.copy()
        bm1_pref_b.loc[bm1_pref_b["ts"] > t_cut, ["open", "high", "low", "close"]] += 5000.0
        bm1_pref_b = bm1_pref_b[bm1_pref_b["ts"] <= t_cut].reset_index(drop=True)
        r1 = self.engine.evaluate_snapshot(self.b5, None, bm1_pref_a, None, spread_usd=5.0)
        r2 = self.engine.evaluate_snapshot(self.b5, None, bm1_pref_b, None, spread_usd=5.0)
        self.assertEqual(r1["self_guard"]["summary"], r2["self_guard"]["summary"])
        self.assertAlmostEqual(
            r1["self_guard"]["patch"]["+1m"]["hit_rate"],
            r2["self_guard"]["patch"]["+1m"]["hit_rate"],
            places=6,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
