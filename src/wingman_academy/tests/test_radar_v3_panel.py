#!/usr/bin/env python3
"""
test_radar_v3_panel.py — Full Causality Audit, Safety, Bridge & GUI Verification for V3 Hybrid Radar.
"""
from __future__ import annotations

import hashlib
import json
import os
import py_compile
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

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

from build_honest_oos_exam import compute_enhanced_features
from micro_features import compute_fast_micro_features
from wingman_academy.copilot_radar_bridge import (
    ACADEMY_RADAR_BTC_FILENAME,
    TRA_TCN_BTC_FILENAME,
    CopilotAcademyFeed,
)
from wingman_academy.radar_v3_panel import (
    V3_MODEL_ENGINE,
    RadarV3Engine,
    RadarV3Window,
    build_v3_bridge_payloads,
    compute_v3_coherence,
    compute_v3_sync,
    publish_v3_bridge_files,
)

LEGACY_PATH = Path("/data/LGBM_copilot/src/advisor_window.py")
V2_PATH = Path("/data/LGBM_copilot/src/wingman_academy/academy_radar_panel.py")
V2_ARCHIVE = Path("/data/LGBM_copilot/src/wingman_academy/academy_radar_v2_archive.py")
V3_PATH = Path("/data/LGBM_copilot/src/wingman_academy/radar_v3_panel.py")
COPILOT_PANEL = Path("/data/LGBM_copilot/src/copilot_panel.py")
EXPECTED_LEGACY_SHA = "54df6560d423689db626c1d71c38e3b66ed619338a34eadf8add2dfa2b036113"


def _make_synth_m1(n: int = 1400, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = 1798000000 - (1798000000 % 60)
    ts = t0 + np.arange(n, dtype=np.int64) * 60
    c = 48600.0 + np.cumsum(rng.normal(0.0, 22.0, size=n))
    o = np.concatenate(([48600.0], c[:-1]))
    hi = np.maximum(o, c) + np.abs(rng.normal(12.0, 5.0, size=n))
    lo = np.minimum(o, c) - np.abs(rng.normal(12.0, 5.0, size=n))
    df = pd.DataFrame({"ts": ts, "open": o, "high": hi, "low": lo, "close": c, "volume": np.ones(n) * 10.0})
    df["dt"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    df["year"] = df["dt"].dt.year.astype(np.int32)
    return df[["dt", "ts", "year", "open", "high", "low", "close", "volume"]]


class TestRadarV3Panel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.bm1 = _make_synth_m1(1400)
        cls.engine = RadarV3Engine(symbol="BTCUSD")

    def test_01_v1_untouched_v2_archived_and_launchers_ready(self):
        self.assertEqual(hashlib.sha256(LEGACY_PATH.read_bytes()).hexdigest(), EXPECTED_LEGACY_SHA)
        self.assertTrue(V2_PATH.exists())
        self.assertTrue(V2_ARCHIVE.exists())
        for sh in ("start_radar_v1.sh", "start_radar_v2.sh", "start_radar_v3.sh"):
            p = Path("/data/LGBM_copilot") / sh
            self.assertTrue(p.exists(), f"Missing {p}")
            self.assertTrue(os.access(p, os.X_OK), f"Not executable: {p}")

    def test_02_v3_strictly_read_only(self):
        src = V3_PATH.read_text(encoding="utf-8")
        code_only = "\n".join(
            ln.strip() for ln in src.splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        )
        for tok in ("zmq.PUSH", "MARKET_BUY", "MARKET_SELL", "CLOSE_POS", "CEASE_FIRE", ":5558", "port=5558"):
            self.assertNotIn(tok, code_only, f"Forbidden token in V3: {tok}")

    def test_03_strict_causality_audit_features_and_v3_engine(self):
        t0 = 1100
        b_clean = self.bm1.copy()
        b_corr = self.bm1.copy()
        mult = np.where(np.arange(len(b_corr) - (t0 + 1)) % 2 == 0, 1.5, 0.5)
        for col in ("open", "high", "low", "close"):
            b_corr.loc[t0 + 1 :, col] = b_corr.loc[t0 + 1 :, col].to_numpy() * mult
        b_corr["high"] = b_corr[["open", "high", "low", "close"]].max(axis=1)
        b_corr["low"] = b_corr[["open", "high", "low", "close"]].min(axis=1)

        cap_c = b_clean.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})
        cap_k = b_corr.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})

        ef_c = compute_enhanced_features(cap_c)
        ef_k = compute_enhanced_features(cap_k)
        for col in ef_c.columns:
            if np.issubdtype(ef_c[col].dtype, np.number):
                d = float(np.max(np.abs(np.nan_to_num(ef_c[col].iloc[: t0 + 1].to_numpy(float)) - np.nan_to_num(ef_k[col].iloc[: t0 + 1].to_numpy(float)))))
                self.assertEqual(d, 0.0, f"Enhanced feature leak in {col}: {d}")

        mf_c = compute_fast_micro_features(cap_c)
        mf_k = compute_fast_micro_features(cap_k)
        for col in mf_c.columns:
            if np.issubdtype(mf_c[col].dtype, np.number):
                d = float(np.max(np.abs(np.nan_to_num(mf_c[col].iloc[: t0 + 1].to_numpy(float)) - np.nan_to_num(mf_k[col].iloc[: t0 + 1].to_numpy(float)))))
                self.assertEqual(d, 0.0, f"Micro feature leak in {col}: {d}")

        r1 = self.engine.evaluate_snapshot(b_clean.iloc[: t0 + 1].reset_index(drop=True), None, spread_usd=5.0)
        r2 = self.engine.evaluate_snapshot(b_corr.iloc[: t0 + 1].reset_index(drop=True), None, spread_usd=5.0)
        self.assertTrue(r1["ready"])
        self.assertEqual(r1["hmm"]["score"], r2["hmm"]["score"])
        self.assertEqual(r1["hmm"]["score_osc"], r2["hmm"]["score_osc"])
        self.assertEqual([x["p_long"] for x in r1["tra_tcn"]["rows"]], [x["p_long"] for x in r2["tra_tcn"]["rows"]])
        self.assertEqual([x["p_long"] for x in r1["meta_smc"]["rows"]], [x["p_long"] for x in r2["meta_smc"]["rows"]])

    def test_04_v3_bridge_and_commander_wingman_hook(self):
        res = self.engine.evaluate_snapshot(self.bm1, None, spread_usd=5.0)
        self.assertEqual(compute_v3_sync(1, 1)["code"], "AGREE_BUY")
        self.assertEqual(compute_v3_sync(1, -1)["code"], "CONFLICT_VETO")
        with tempfile.TemporaryDirectory() as td:
            sd = Path(td)
            now = time.time()
            self.assertTrue(publish_v3_bridge_files(res, "BTCUSD", state_dir=sd, now_ts=now))
            self.assertFalse(publish_v3_bridge_files(res, "XAUUSD", state_dir=sd, now_ts=now))
            tra = json.loads((sd / TRA_TCN_BTC_FILENAME).read_text(encoding="utf-8"))
            live = json.loads((sd / ACADEMY_RADAR_BTC_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(tra["source"], "academy_tcn_v3")
            self.assertEqual(tra["model_engine"], V3_MODEL_ENGINE)
            self.assertAlmostEqual(tra["p_long"] + tra["p_short"] + tra["p_noise"], 1.0, places=3)
            self.assertEqual(live["model_engine"], V3_MODEL_ENGINE)
            self.assertNotIn("NaN", json.dumps(live))

            import smc_live_trader as slt
            fake_feed = CopilotAcademyFeed(state_dir=sd, max_age_sec=15.0)
            dummy = object.__new__(slt.SMCLiveTrader)
            dummy.symbol = "BTCUSD"
            dummy.as_bait = types.SimpleNamespace(is_btc=True)
            dummy.last_bid = 48600.0
            dummy.last_ask = 48605.0
            dummy.bars = []
            dummy.current_bar = None
            dummy.last_smc_ctx = {"atr": 100.0}
            with patch("wingman_academy.copilot_radar_bridge.get_default_copilot_academy_feed", return_value=fake_feed):
                ov = dummy._refresh_btc_academy_signals(now)
                self.assertIsNotNone(ov)
                self.assertEqual(dummy._cached_tra_tcn["model_engine"], V3_MODEL_ENGINE)

    def test_05_headless_gui_zero_clipping_and_copilot_buttons(self):
        self.assertEqual(os.environ.get("TRA_TCN_DISABLED"), "0", "TRA_TCN_DISABLED leaked from academy_radar_panel!")
        py_compile.compile(str(COPILOT_PANEL), doraise=True)
        cp_src = COPILOT_PANEL.read_text(encoding="utf-8")
        for btn in ("btn_wm_radar_v1", "btn_wm_radar_v2", "btn_wm_radar_v3"):
            self.assertIn(btn, cp_src)

        res = self.engine.evaluate_snapshot(self.bm1, None, spread_usd=5.0, raw_hud={})
        self.assertTrue(res["ready"])
        self.assertNotIn("DISABLED", res["tra_tcn"]["agreement"].upper())
        self.assertNotIn("DISABLED", res["tra_tcn"]["status"].upper())
        # Ensure real non-dummy TRA-TCN probabilities (not all 0.25!)
        tra_probs = [(r["p_long"], r["p_short"]) for r in res["tra_tcn"]["rows"]]
        self.assertFalse(all(abs(pl - 0.25) < 1e-4 and abs(ps - 0.25) < 1e-4 for pl, ps in tra_probs),
                         f"TRA-TCN returned dummy 0.25/0.25 probs: {tra_probs}")
        # Standalone 6-HMM works without MT5 HUD fields
        self.assertNotEqual(res["hmm"]["regime"], "MISSING_FEATURES")
        self.assertEqual(len(res["hmm"]["posterior"]), 6)
        self.assertAlmostEqual(sum(res["hmm"]["posterior"]), 1.0, places=3)

        win = RadarV3Window(symbol="BTCUSD", start_workers=False)
        win.resize(1600, 860)
        win.show()
        self.app.processEvents()
        sizes = win.splitter.sizes()
        self.assertEqual(len(sizes), 4)
        for sw in sizes:
            self.assertGreaterEqual(sw, 340, f"Column too narrow at 1600px: {sizes}")
        ob_rows = [win.row_ob_60s, win.row_ob_180s, win.row_ob_300s, win.row_ob_rev]
        for rw in win.rows_tra + win.rows_meta + ob_rows + [win.row_hmm_conf] + win.rows_hmm_h:
            self.assertLessEqual(rw.minimumSizeHint().width(), min(sizes), f"Row clips inside column: {rw}")

        # Verify all 4 V1 Guide tabs exist
        self.assertEqual(len(win.col_tabs), 4)
        for idx, tw in enumerate(win.col_tabs):
            self.assertGreaterEqual(tw.count(), 2, f"Col {idx+1} missing Guide tab!")
            self.assertIn("Guide", tw.tabText(1))

        # Verify cross-column coherence on CONFLICT_VETO
        conflict_sync = compute_v3_sync(1, -1)
        conflict_res = dict(res)
        conflict_res["tra_tcn"] = dict(res["tra_tcn"], direction="STRONG LONG", dir_int=1)
        conflict_res["meta_smc"] = dict(res["meta_smc"], direction="STRONG SHORT", dir_int=-1)
        conflict_res["hmm"] = dict(res["hmm"], level="normal", rare_trans=False, is_interrupted=False, score_osc=0.20)
        conflict_res["sync"] = conflict_sync
        conflict_res["coherence"] = compute_v3_coherence(
            conflict_res["hmm"], conflict_res["tra_tcn"], conflict_res["meta_smc"], conflict_sync, {}
        )
        win.apply_eval_result(conflict_res)
        self.assertIn("KONFLIKTUS", win.lbl_tcn_analysis.text().upper())
        self.assertIn("KONFLIKTUS", win.lbl_sync_desc.text().upper())
        self.assertIn("KONFLIKTUS", win.txt_summary.toPlainText().upper())
        self.assertIn("KIVÁRÁS", win.lbl_hmm_tactic.text().upper())

        win.apply_eval_result(res)
        win.apply_hud_data({
            "symbol": "BTCUSD", "bid": 48600.0, "ask": 48605.0, "price": 48602.5,
            "balance": 30000.0, "equity": 30000.0, "pos_profit": 0.0,
            "pos_tickets": [101], "pos_types": [1], "pos_prices": [48590.0], "pos_volumes": [0.08],
            "pending_tickets": [], "pending_volumes": [],
        })
        self.assertTrue(win._lot_warn["alert"])
        self.assertFalse(win.lbl_lot_warn.isHidden())
        self.assertEqual(len(win.rows_tra), 5)
        self.assertEqual(len(win.rows_meta), 5)
        self.assertEqual(len(ob_rows), 4)

        # Verify live 30d OB override works even when Parancsnok telemetry is in STOP (trading_enabled=False)
        now_ts = time.time()
        tel_stopped = {
            "timestamp": now_ts,
            "trading_enabled": False,
            "smc_bias": "NEUTRAL",
            "btc_fa_lgbm_mcts": {
                "nn_ob": {
                    "nn_fresh": True,
                    "nn_p_buy_60s": 0.11, "nn_p_sell_60s": 0.11, "nn_edge_60s": 0.0,
                    "nn_p_buy_180s": 0.11, "nn_p_sell_180s": 0.11, "nn_edge_180s": 0.0,
                    "nn_edge_300s": 0.0,
                    "nn_p_bottom_rev": 0.0, "nn_p_top_rev": 0.0, "nn_rev_signal": 0.0,
                    "latency_ms": 9.9,
                }
            },
        }
        live_nn = {
            "nn_fresh": True,
            "nn_p_buy_60s": 0.42, "nn_p_sell_60s": 0.21, "nn_edge_60s": 0.21,
            "nn_p_buy_180s": 0.48, "nn_p_sell_180s": 0.20, "nn_edge_180s": 0.28,
            "nn_edge_300s": 0.18,
            "nn_p_bottom_rev": 0.30, "nn_p_top_rev": 0.02, "nn_rev_signal": 0.28,
            "latency_ms": 1.4,
        }
        win._refresh_commander_and_ob_cards(tel_stopped, now_ts, nn_override=live_nn)
        self.assertEqual(win.row_ob_60s.lbl_badge.text(), "LONG")
        self.assertEqual(win.row_ob_60s.lbl_extra.text(), "E:+0.21")
        self.assertEqual(win.row_ob_180s.lbl_badge.text(), "LONG")
        self.assertEqual(win.row_ob_180s.lbl_extra.text(), "E:+0.28")
        self.assertEqual(win.row_ob_300s.lbl_badge.text(), "LONG")
        self.assertEqual(win.row_ob_300s.lbl_extra.text(), "E:+0.18")
        self.assertEqual(win.row_ob_rev.lbl_badge.text(), "LONG")
        self.assertEqual(win.row_ob_rev.lbl_extra.text(), "1.4ms")
        self.assertIn("E:+0.28".replace("E:", ""), win.lbl_cp_analysis.text())
        self.assertAlmostEqual(win._last_nn_ob_edge180, 0.28, places=3)

        # Without override, frozen STOP telemetry must NOT populate stale OB values
        win._refresh_commander_and_ob_cards(tel_stopped, now_ts, nn_override=None)
        self.assertEqual(win.row_ob_60s.lbl_extra.text(), "n/a")
        self.assertEqual(win.row_ob_180s.lbl_extra.text(), "n/a")
        self.assertEqual(win.row_ob_300s.lbl_extra.text(), "n/a")
        self.assertEqual(win.row_ob_rev.lbl_extra.text(), "n/a")

        # Verify V1-exact 3-tier color intensity, CHOP↗/CHOP↘/FLAT badges, and Δ% column
        win.row_ob_60s.update_values("HOLD", 0.36, 0.30, "E:+0.06")
        self.assertEqual(win.row_ob_60s.lbl_badge.text(), "CHOP↗")
        self.assertIn("+6%", win.row_ob_60s.lbl_details.text())
        self.assertIn("#2a613b", win.row_ob_60s.bar_long.styleSheet())

        win.row_ob_180s.update_values("HOLD", 0.28, 0.34, "E:-0.06")
        self.assertEqual(win.row_ob_180s.lbl_badge.text(), "CHOP↘")
        self.assertIn("-6%", win.row_ob_180s.lbl_details.text())
        self.assertIn("#8c3030", win.row_ob_180s.bar_short.styleSheet())

        win.row_ob_300s.update_values("HOLD", 0.33, 0.33, "E:+0.00")
        self.assertEqual(win.row_ob_300s.lbl_badge.text(), "FLAT")
        self.assertIn("#233d28", win.row_ob_300s.bar_long.styleSheet())

        # Verify apply_hud_data preserves real MT5 open/high/low/price (not overwritten by mid)
        win.cur_m1 = None
        win.apply_hud_data({
            "symbol": "BTCUSD",
            "timestamp": "2026-12-30 19:35:00",
            "bid": 48358.17, "ask": 48363.17, "price": 48360.67,
            "open": 48362.64, "high": 48371.97, "low": 48336.70,
        })
        self.assertIsNotNone(win.cur_m1)
        self.assertAlmostEqual(win.cur_m1["open"], 48362.64, places=2)
        self.assertAlmostEqual(win.cur_m1["high"], 48371.97, places=2)
        self.assertAlmostEqual(win.cur_m1["low"], 48336.70, places=2)
        self.assertAlmostEqual(win.cur_m1["close"], 48360.67, places=2)

        # Verify V1-exact 6 HMM physics bars, thresholds, colors, and 3-state live HUD fallback
        zmq_hmm_hud = {
            "symbol": "BTCUSD",
            "timestamp": "2026-12-30 19:45:00",
            "bid": 48360.0, "ask": 48365.0, "price": 48362.5,
            "hmm_state_name": "calm",
            "hmm_state": 0,
            "hmm_state_order": [0, 1, 2],
            "hmm_posterior": [0.9999, 0.00005, 0.00005],
            "hmm_confidence": 0.9999,
            "hmm_score": 0.20,
            "hmm_score_ll": 1.0,
            "hmm_score_trans": 0.0,
            "hmm_score_osc": 0.4444,
            "hmm_w_ll": 0.20,
            "hmm_w_trans": 0.25,
            "hmm_w_osc": 0.55,
            "hmm_ll": -11.8,
            "hmm_transition_prob": 0.685,
            "hmm_surprise": 0.0035,
            "hmm_s_warning": 2.977,
            "hmm_s_critical": 4.489,
            "hmm_kl": 0.825,
            "hmm_kl_warning": 0.824,
            "hmm_kl_critical": 1.873,
            "hmm_entropy_norm": 0.0001,
            "hmm_h_warning": 0.70,
            "hmm_anomaly_warning": 0.30,
            "hmm_anomaly_critical": 0.55,
            "hmm_alt_name": "shock",
            "hmm_alt_prob": 0.0001,
            "hmm_level": "normal",
            "hmm_type": "none",
        }
        prev_badge = win._last_eval_res["hmm"]["badge_regime"]
        win.apply_hud_data(zmq_hmm_hud)
        self.assertEqual(win.bar_anom_ll.format(), "LL! 1.00")
        self.assertIn("#b84040", win.bar_anom_ll.styleSheet())
        self.assertEqual(win.bar_anom_osc.format(), "Osc! 0.44")
        self.assertIn("#b84040", win.bar_anom_osc.styleSheet())
        self.assertIn("🟡", win.bar_hmm_kl.format())
        self.assertIn("A_ii: 68%", win.bar_anom_trans.format())
        self.assertIn("H: 0.01% ✅", win.bar_hmm_entropy.format())
        self.assertIn("S: 0.004 ✅", win.bar_hmm_surprise.format())
        # Live 3-state vol-only HMM (calm) must preserve existing 6-state directional badge & show 3-HMM:CALM
        self.assertEqual(win.row_hmm_conf.lbl_badge.text(), prev_badge)
        self.assertIn("3-HMM:CALM", win.lbl_hmm_state.text())

        # Smooth oscillation (<0.30) must display purple Sim bar
        zmq_hmm_smooth = dict(zmq_hmm_hud, hmm_score_osc=0.10)
        win.apply_hud_data(zmq_hmm_smooth)
        self.assertEqual(win.bar_anom_osc.format(), "Sim: 90%")
        self.assertIn("#9c5cdb", win.bar_anom_osc.styleSheet())

        # Col 1 must have NO scrollbar, compact height, and all 4 V2 fast reaction compasses
        from PyQt5.QtWidgets import QScrollArea
        col1_w = win.col_tabs[0].widget(0)
        self.assertFalse(isinstance(col1_w, QScrollArea), "Col 1 HMM tab must NOT be wrapped in QScrollArea!")
        self.assertLessEqual(col1_w.sizeHint().height(), 640, f"Col 1 too tall: {col1_w.sizeHint().height()}px")
        self.assertEqual(len(win.rows_compass), 4)

        # Verify 3-state vol-only HMM (calm=0/active=1/shock=2) NEVER flips a 6-state BULL regime into Bear/M-Bear!
        from wingman_academy.radar_v3_panel import _extract_hmm_dict
        dir6_bull = {
            "regime": "BULL",
            "state_id": 0,
            "state_order": [2, 1, 5, 4, 3, 0],
            "posterior": [0.78, 0.02, 0.01, 0.14, 0.04, 0.01],
            "confidence": 0.78,
            "r1": 0.22,
            "trend_str": 0.65,
        }
        for st_id, st_nm in ((0, "calm"), (1, "active"), (2, "shock")):
            merged_h = _extract_hmm_dict(
                hmm_raw=dir6_bull,
                raw_hud=dict(zmq_hmm_hud, hmm_state=st_id, hmm_state_name=st_nm),
                horiz={},
            )
            self.assertEqual(merged_h["regime"], "BULL")
            self.assertEqual(merged_h["vol3_regime"], st_nm.upper())
            self.assertGreater(merged_h["p_long_main"], merged_h["p_short_main"])
            self.assertAlmostEqual(merged_h["score_ll"], 1.0, places=3)

        # Neutral fallback when 3-state arrives with NO prior 6-state eval (never paints Bear/M-Bear!)
        for st_id, st_nm in ((0, "calm"), (1, "active"), (2, "shock")):
            neut_h = _extract_hmm_dict(
                hmm_raw={},
                raw_hud=dict(zmq_hmm_hud, hmm_state=st_id, hmm_state_name=st_nm),
                horiz={},
            )
            self.assertAlmostEqual(neut_h["p_long_main"], 0.33, places=2)
            self.assertAlmostEqual(neut_h["p_short_main"], 0.33, places=2)
            so = neut_h["state_order"]
            self.assertLess(neut_h["posterior"][so[0]], 0.10, f"Bear polluted by {st_nm}!")
            self.assertLess(neut_h["posterior"][so[1]], 0.10, f"M-Bear polluted by {st_nm}!")

        win.close()

    def test_06_fast_compass_responsiveness_chop_filter_and_causality(self):
        import time
        from wingman_academy.radar_v3_panel import _compute_v3_compass_rows, _fast_v3_compass_bias

        ts = np.arange(1700000000, 1700000000 + 400 * 60, 60, dtype=np.int64)
        prices = np.empty(400, dtype=np.float64)
        prices[0] = 50000.0
        for i in range(1, 340):
            prices[i] = prices[i - 1] + 6.0 + (2.0 if i % 2 == 0 else -1.5)
        for i in range(340, 400):
            prices[i] = prices[i - 1] - 12.0 + (1.5 if i % 2 == 0 else -2.0)

        sim = pd.DataFrame({
            "ts": ts,
            "open": np.r_[prices[0], prices[:-1]],
            "high": np.maximum(prices, np.r_[prices[0], prices[:-1]]) + 4.0,
            "low": np.minimum(prices, np.r_[prices[0], prices[:-1]]) - 4.0,
            "close": prices,
        })

        # 1. Strict causality: altering future bars must produce diff == 0.0
        base_rows = _compute_v3_compass_rows(sim.iloc[:345])
        sim_mut = sim.copy()
        sim_mut.iloc[345:, sim_mut.columns.get_loc("close")] *= 1.5
        sim_mut.iloc[345:, sim_mut.columns.get_loc("high")] *= 1.5
        sim_mut.iloc[345:, sim_mut.columns.get_loc("low")] *= 0.5
        mut_rows = _compute_v3_compass_rows(sim_mut.iloc[:345])
        for b, m in zip(base_rows, mut_rows):
            self.assertEqual(b["signal"], m["signal"])
            self.assertAlmostEqual(b["p_long"], m["p_long"], places=9)
            self.assertAlmostEqual(b["p_short"], m["p_short"], places=9)

        # 2. Fast reversal response thresholds (vs old EMA8/20: 8m / 15m / >20m / >20m)
        first_short = {}
        for k in range(1, 21):
            rows = _compute_v3_compass_rows(sim.iloc[: 340 + k])
            for r in rows:
                if r["signal"] == "SHORT" and r["name"] not in first_short:
                    first_short[r["name"]] = k
        self.assertLessEqual(first_short.get("1p Mikro", 99), 3, f"1p too slow: {first_short}")
        self.assertLessEqual(first_short.get("2p Gyors", 99), 6, f"2p too slow: {first_short}")
        self.assertLessEqual(first_short.get("3p Swing⭐", 99), 9, f"3p too slow: {first_short}")
        self.assertLessEqual(first_short.get("5p Trend⭐", 99), 15, f"5p too slow: {first_short}")

        # 3. Intra-bar sharp drop (-$40) must immediately trigger 1p SHORT
        live_bar = {
            "ts": int(sim["ts"].iloc[339]),
            "open": float(sim["open"].iloc[339]),
            "high": float(sim["high"].iloc[339]),
            "low": float(sim["close"].iloc[339]) - 40.0,
            "close": float(sim["close"].iloc[339]) - 40.0,
        }
        ib_rows = _compute_v3_compass_rows(sim.iloc[:340], cur_m1_live=live_bar)
        self.assertEqual(ib_rows[0]["signal"], "SHORT", f"Intra-bar -$40 drop missed: {ib_rows[0]}")

        # 4. Deterministic zero-ER chop check (ER < 0.15, no impulse => dir==0, HOLD, CHOP tag)
        sym_pat = np.array([0.0, 6.0, 10.0, 5.0, -4.0, -10.0, -6.0, 2.0], dtype=np.float64)
        chop_1_px = 50000.0 + sym_pat[np.arange(120) % len(sym_pat)]
        chop_1_df = pd.DataFrame({
            "ts": ts[:120],
            "open": np.r_[chop_1_px[0], chop_1_px[:-1]],
            "high": np.maximum(chop_1_px, np.r_[chop_1_px[0], chop_1_px[:-1]]) + 4.0,
            "low": np.minimum(chop_1_px, np.r_[chop_1_px[0], chop_1_px[:-1]]) - 4.0,
            "close": chop_1_px,
        })
        cb = _fast_v3_compass_bias(chop_1_df)
        self.assertLess(cb["er"], 0.15, f"Expected low ER chop, got {cb}")
        self.assertEqual(cb["dir"], 0, f"Low-ER chop leaked dir: {cb}")

        cyc = np.array([12.0, -10.0, 8.0, -12.0, 10.0, -8.0, 0.0], dtype=np.float64)
        chop_px = 50000.0 + cyc[np.arange(400) % len(cyc)]
        chop_df = pd.DataFrame({
            "ts": ts,
            "open": np.r_[chop_px[0], chop_px[:-1]],
            "high": np.maximum(chop_px, np.r_[chop_px[0], chop_px[:-1]]) + 3.0,
            "low": np.minimum(chop_px, np.r_[chop_px[0], chop_px[:-1]]) - 3.0,
            "close": chop_px,
        })
        chop_rows = _compute_v3_compass_rows(chop_df)
        low_er_rows = [r for r in chop_rows if r["er"] < 0.15 and not r["impulse"]]
        self.assertGreaterEqual(len(low_er_rows), 1, f"Expected >=1 low-ER row in {chop_rows}")
        for r in low_er_rows:
            self.assertEqual(r["signal"], "HOLD", f"Chop leaked signal: {r}")
            self.assertTrue(str(r["tag"]).startswith("CHOP:"), f"Expected CHOP tag: {r}")

        # 5. Speed check (< 5 ms warm)
        _compute_v3_compass_rows(sim)
        t0 = time.perf_counter()
        for _ in range(10):
            _compute_v3_compass_rows(sim)
        avg_ms = (time.perf_counter() - t0) * 100.0
        self.assertLess(avg_ms, 5.0, f"Compass too slow: {avg_ms:.2f}ms")


if __name__ == "__main__":
    unittest.main(verbosity=2)
