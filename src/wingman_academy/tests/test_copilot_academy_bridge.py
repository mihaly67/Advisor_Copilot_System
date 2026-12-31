#!/usr/bin/env python3
"""
test_copilot_academy_bridge.py — Verification suite for Academy Radar -> Copilot/Duelist bridge.

Covers:
  1. `build_copilot_bridge_payloads` & atomic `publish_academy_bridge_files` in temp dir
     (valid probability sum == 1.0, AGREE_BUY / AGREE_SELL / CONFLICT_VETO, zero NaNs).
  2. `CopilotAcademyFeed` returns `None` for XAUUSD, reads fresh `<15s` JSON fast for BTCUSD,
     and falls back to `AcademyRadarEngine` on M1 bars when JSON is missing/stale.
  3. `TacticalDuelistBrain("BTCUSD")` loads V2 Dual-Regime (`v2_active == True`), normalizes BTC
     PnL (`0.30` unit) while keeping raw USD in `last_decision`, and enforces disciplined `3–4` leg cap.
  4. `smc_live_trader.py` compiles cleanly and `_refresh_btc_academy_signals` + `_read_advisor_tra_tcn`
     correctly populate `last_smc_bias`, `last_polars_pred`, `last_state_pred`, `last_smc_ctx`, and `_academy_hmm_anom`.
"""
from __future__ import annotations

import json
import math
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

import numpy as np

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy.copilot_radar_bridge import (
    ACADEMY_RADAR_BTC_FILENAME,
    TRA_TCN_BTC_FILENAME,
    CopilotAcademyFeed,
    build_copilot_bridge_payloads,
    publish_academy_bridge_files,
)


def _make_sample_res(consensus: str = "AGREE_BUY", tcn_pl: float = 0.61, smc_pl: float = 0.59, bull_nan: bool = False):
    tcn_sig = "LONG" if consensus == "AGREE_BUY" else ("SHORT" if consensus == "AGREE_SELL" else "HOLD")
    tcn_dir4 = 1 if consensus == "AGREE_BUY" else (-1 if consensus == "AGREE_SELL" else 0)
    smc_dir4 = -1 if consensus == "CONFLICT_VETO" else tcn_dir4
    lv = 4 if tcn_dir4 == 1 else (1 if consensus == "CONFLICT_VETO" else 0)
    sv = 4 if tcn_dir4 == -1 else 0
    slv = 3 if smc_dir4 == 1 else 0
    ssv = 3 if smc_dir4 == -1 else 0
    return {
        "ready": True,
        "price": 48200.0,
        "atr_5m": 110.0,
        "er_20": 0.42,
        "consensus": consensus,
        "hmm": {
            "p_calm": 0.50,
            "p_active": 0.40,
            "p_shock": 0.10,
            "p_shock_raw": 0.10,
            "is_shock": False,
            "entropy": 0.35,
            "dq_speed": 0.22,
        },
        "mfe": {"mfe5_pts": 85.0, "mfe10_pts": 135.0},
        "tcn": {
            "rows": [
                {"horizon": f"+{m}m", "signal": tcn_sig, "p_long": tcn_pl, "p_short": 1.0 - tcn_pl}
                for m in (1, 2, 3, 5, 7, 10)
            ],
            "long_votes": lv,
            "short_votes": sv,
            "p_long_avg": tcn_pl,
            "dir_4": tcn_dir4,
            "curve_text": "test curve",
        },
        "smc": {
            "rows": [
                {"horizon": f"+{m}m", "signal": tcn_sig, "p_long": smc_pl, "p_short": 1.0 - smc_pl}
                for m in (1, 2, 3, 5)
            ],
            "struct_rows": [
                {"name": "5m", "p_long": 0.65 if tcn_dir4 >= 0 else 0.35},
                {"name": "15m", "p_long": 0.62 if tcn_dir4 >= 0 else 0.38},
                {"name": "1h", "p_long": 0.58 if tcn_dir4 >= 0 else 0.42},
            ],
            "zones": {
                "bull_bot": float("nan") if bull_nan else 48080.0,
                "bull_top": float("nan") if bull_nan else 48150.0,
                "bull_dist_atr": float("nan") if bull_nan else 0.45,
                "in_bull": False,
                "bear_bot": 48320.0,
                "bear_top": 48390.0,
                "bear_dist_atr": 1.1,
                "in_bear": False,
                "wick_rej_bull": consensus == "AGREE_BUY",
                "wick_rej_bear": consensus == "AGREE_SELL",
                "sweep_rec_bull": False,
                "sweep_rec_bear": False,
            },
            "long_votes": slv,
            "short_votes": ssv,
            "p_long_avg": smc_pl,
            "dir_4": smc_dir4,
        },
        "chop_gate": {"chop_blocked": False},
        "tremor": {"tremor_score": 0.18, "is_critical": False},
    }


def _make_m1_bars(n: int = 380, seed: int = 5):
    rng = np.random.default_rng(seed)
    t0 = int(time.time()) - n * 60
    t0 -= t0 % 60
    c = 48200.0 + np.cumsum(rng.normal(0.0, 22.0, size=n))
    bars = []
    for i in range(n):
        ci = float(c[i])
        oi = float(c[i - 1]) if i > 0 else 48200.0
        hi = max(oi, ci) + float(abs(rng.normal(12.0, 5.0)))
        lo = min(oi, ci) - float(abs(rng.normal(12.0, 5.0)))
        bars.append({"time": t0 + i * 60, "open": oi, "high": hi, "low": lo, "close": ci})
    return bars


class TestCopilotAcademyBridge(unittest.TestCase):
    def test_01_payload_mappings_and_atomic_write(self):
        with tempfile.TemporaryDirectory() as td:
            sd = Path(td)
            now = 1798560000.0

            # AGREE_BUY with NaN bull zone
            res_buy = _make_sample_res("AGREE_BUY", 0.61, 0.59, bull_nan=True)
            tra, live = build_copilot_bridge_payloads(res_buy, "BTCUSD", now_ts=now)
            self.assertEqual(tra["source"], "academy_tcn_v3")
            self.assertEqual(tra["consensus"], "STRONG LONG")
            self.assertAlmostEqual(tra["p_long"] + tra["p_short"] + tra["p_noise"], 1.0, places=3)
            self.assertEqual(live["smc_bias"], "BULLISH")
            self.assertEqual(live["polars_pred"]["signal"], "LONG")
            self.assertEqual(live["state_pred"]["direction"], "LONG")
            self.assertIsNone(live["smc_ctx_overlay"]["bull_bot"])
            self.assertEqual(live["smc_ctx_overlay"]["sweep_dir"], 1.0)
            self.assertGreaterEqual(live["hmm_overlay"]["anom_score"], 0.18)

            self.assertTrue(publish_academy_bridge_files(res_buy, "BTCUSD", state_dir=sd, now_ts=now))
            self.assertFalse(publish_academy_bridge_files(res_buy, "XAUUSD", state_dir=sd, now_ts=now))
            p_tra = sd / TRA_TCN_BTC_FILENAME
            p_live = sd / ACADEMY_RADAR_BTC_FILENAME
            self.assertTrue(p_tra.exists())
            self.assertTrue(p_live.exists())
            raw_live = p_live.read_text(encoding="utf-8")
            self.assertNotIn("NaN", raw_live)
            self.assertEqual(json.loads(raw_live)["state_pred"]["direction"], "LONG")

            # AGREE_SELL
            tra_s, live_s = build_copilot_bridge_payloads(_make_sample_res("AGREE_SELL", 0.39, 0.41), "BTCUSD", now_ts=now)
            self.assertEqual(tra_s["consensus"], "STRONG SHORT")
            self.assertEqual(live_s["smc_bias"], "BEARISH")
            self.assertEqual(live_s["state_pred"]["direction"], "SHORT")
            self.assertEqual(live_s["smc_ctx_overlay"]["sweep_dir"], -1.0)

            # CONFLICT_VETO
            tra_c, live_c = build_copilot_bridge_payloads(_make_sample_res("CONFLICT_VETO", 0.58, 0.42), "BTCUSD", now_ts=now)
            self.assertEqual(tra_c["consensus"], "HOLD / CONFLICT")
            self.assertEqual(live_c["state_pred"]["direction"], "WAIT")

    def test_02_feed_isolation_fast_read_and_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            sd = Path(td)
            feed = CopilotAcademyFeed(state_dir=sd, max_age_sec=15.0)
            bars = _make_m1_bars(380)
            now = time.time()

            # XAUUSD must be untouched
            self.assertIsNone(feed.get_overlay("XAUUSD", bars, None, 4000.0, 4000.3, now_ts=now))

            # Fresh JSON fast read (<1 ms)
            publish_academy_bridge_files(_make_sample_res("AGREE_BUY", 0.62, 0.60), "BTCUSD", state_dir=sd, now_ts=now)
            t0 = time.perf_counter()
            ov = feed.get_overlay("BTCUSD", [], None, 48200.0, 48205.0, now_ts=now + 0.5)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertIsNotNone(ov)
            self.assertEqual(ov["source"], "academy_radar_v1")
            self.assertLess(elapsed_ms, 50.0)

            # Stale JSON -> fallback engine computes live on M1 bars & publishes fresh JSON
            feed_fb = CopilotAcademyFeed(state_dir=sd, max_age_sec=15.0)
            publish_academy_bridge_files(_make_sample_res("AGREE_BUY"), "BTCUSD", state_dir=sd, now_ts=now - 120.0)
            ov_fb = feed_fb.get_overlay("BTCUSD", bars, None, bars[-1]["close"] - 2.5, bars[-1]["close"] + 2.5, now_ts=now)
            self.assertIsNotNone(ov_fb)
            self.assertEqual(ov_fb["tra_tcn"]["source"], "academy_tcn_v3")
            reloaded = json.loads((sd / TRA_TCN_BTC_FILENAME).read_text(encoding="utf-8"))
            self.assertAlmostEqual(reloaded["ts"], now, delta=1.0)

    def test_03_duelist_btc_v2_scaling_and_leg_cap(self):
        from tactical_duelist_brain import TacticalDuelistBrain

        b_btc = TacticalDuelistBrain("BTCUSD")
        b_xau = TacticalDuelistBrain("XAUUSD")
        b_btc.read_only_ckpt = True
        b_xau.read_only_ckpt = True
        self.assertTrue(b_btc.v2_active, "BTCUSD should load V2 Dual-Regime net")
        self.assertTrue(b_xau.v2_active, "XAUUSD should remain V2 Dual-Regime net")

        bars_btc = [{"high": 48240.0, "low": 48160.0, "close": 48200.0} for _ in range(60)]
        now = time.time()
        # 4 open BUY legs on BTC -> MUST mask out all new entry/wave actions (0, 4, 5 only)
        pos_4 = [
            {"ticket": 100 + i, "type": "BUY", "lot": 0.01, "price": 48100.0 + i * 20.0, "pnl_usd": 0.80}
            for i in range(4)
        ]
        dec_cap = b_btc.evaluate(
            now_ts=now, bid=48250.0, ask=48255.0, bars=bars_btc, current_bar=None,
            live_positions=pos_4, live_pendings=[], smc_sig=1, tcn_sig=1, hmm_anom=0.1,
            force=True, tcn_edge=0.12, mtf_signed=0.7, smc_strength=0.7,
            smc_ctx={"box_lo": 48050.0, "box_hi": 48250.0, "zone_imb": 0.5, "sweep_dir": 1.0},
            tcn_vote_norm=0.67, tcn_fast_dir=1.0, polars_signed=0.7, chart_signed=0.7,
        )
        # Raw USD per 0.01 lot must stay unscaled for smc_live_trader.py!
        self.assertAlmostEqual(dec_cap["tot_pl_norm"], 3.20, places=2)
        self.assertEqual(dec_cap["probs"][1], 0.0)
        self.assertEqual(dec_cap["probs"][2], 0.0)
        self.assertEqual(dec_cap["probs"][3], 0.0)
        self.assertNotIn(dec_cap["action_id"], (1, 2, 3))
        # Verify internal obs30[26] used BTC 0.30 unit scaling: tanh((3.20/0.30)/5.0) = tanh(2.133) > 0.96
        last_obs = b_btc._last_step_tuple[0]
        self.assertGreater(float(last_obs[26]), 0.95)
        self.assertTrue(math.isfinite(float(dec_cap["value"])))

        # XAUUSD raw USD scaling check: 3.20 / 1.0 -> tanh(3.20 / 5.0) ~ 0.565
        bars_xau = [{"high": 4002.0, "low": 3998.0, "close": 4000.0} for _ in range(60)]
        pos_xau = [{"ticket": 200, "type": "BUY", "lot": 0.01, "price": 3996.8, "pnl_usd": 3.20}]
        dec_xau = b_xau.evaluate(
            now_ts=now, bid=4000.0, ask=4000.3, bars=bars_xau, current_bar=None,
            live_positions=pos_xau, live_pendings=[], smc_sig=1, tcn_sig=1, hmm_anom=0.1,
            force=True, tcn_edge=0.12, mtf_signed=0.7, smc_strength=0.7,
        )
        self.assertAlmostEqual(float(b_xau._last_step_tuple[0][26]), math.tanh(3.20 / 5.0), places=3)
        self.assertAlmostEqual(dec_xau["tot_pl_norm"], 3.20, places=2)

    def test_04_smc_live_trader_compile_and_hook(self):
        trader_path = "/data/LGBM_copilot/src/smc_live_trader.py"
        py_compile.compile(trader_path, doraise=True)

        import smc_live_trader as slt

        now = time.time()
        with tempfile.TemporaryDirectory() as td:
            sd = Path(td)
            publish_academy_bridge_files(_make_sample_res("AGREE_BUY", 0.63, 0.60), "BTCUSD", state_dir=sd, now_ts=now)
            fake_feed = CopilotAcademyFeed(state_dir=sd, max_age_sec=15.0)

            dummy = object.__new__(slt.SMCLiveTrader)
            dummy.symbol = "BTCUSD"
            dummy.as_bait = types.SimpleNamespace(is_btc=True)
            dummy.last_bid = 48200.0
            dummy.last_ask = 48205.0
            dummy.bars = []
            dummy.current_bar = None
            dummy.last_smc_ctx = {"atr": 110.0, "box_lo": 48000.0, "box_hi": 48400.0}
            dummy.hud_tcn = {"p_long": 0.40, "p_short": 0.45}  # stale/opposing bridge values
            dummy.mtf_drift = {"bias": "NEUTRAL", "strength": 0.0}

            with patch("wingman_academy.copilot_radar_bridge.get_default_copilot_academy_feed", return_value=fake_feed):
                ov = dummy._refresh_btc_academy_signals(now)
                self.assertIsNotNone(ov)
                self.assertEqual(dummy.last_smc_bias, "BULLISH")
                self.assertEqual(dummy.last_polars_pred["signal"], "LONG")
                self.assertEqual(dummy.last_state_pred["direction"], "LONG")
                self.assertEqual(dummy.last_smc_ctx["sweep_dir"], 1.0)
                self.assertEqual(dummy.last_smc_ctx["box_lo"], 48080.0)
                self.assertEqual(dummy.last_smc_ctx["box_hi"], 48390.0)
                self.assertGreater(dummy._academy_hmm_anom, 0.1)
                tcn = dummy._read_advisor_tra_tcn()
                self.assertIsNotNone(tcn)
                self.assertEqual(tcn["source"], "academy_tcn_v3")
                bias, _ = dummy._get_directional_consensus()
                self.assertEqual(bias, "BULLISH")

    def test_05_compressed_post_storm_coherence_bridge(self):
        # Simulated compressed post-storm unanimous LONG lean (17:11-style)
        res_comp = _make_sample_res("AGREE_BUY", tcn_pl=0.533, smc_pl=0.516)
        res_comp["tcn"]["long_votes"] = 4
        res_comp["tcn"]["short_votes"] = 0
        res_comp["smc"]["long_votes"] = 3
        res_comp["smc"]["short_votes"] = 0
        tra, live = build_copilot_bridge_payloads(res_comp, "BTCUSD", now_ts=1798561000.0)
        self.assertEqual(tra["consensus"], "STRONG LONG")
        self.assertGreaterEqual(tra["p_long"] - tra["p_short"], 0.065)
        self.assertEqual(live["polars_pred"]["signal"], "LONG")
        self.assertEqual(live["state_pred"]["direction"], "LONG")
        self.assertGreaterEqual(live["state_pred"]["probability"], 60)

        # True 50/50 noise MUST stay HOLD / WAIT / NEUTRAL
        res_flat = _make_sample_res("NEUTRAL", tcn_pl=0.501, smc_pl=0.499)
        res_flat["tcn"]["long_votes"] = 0
        res_flat["tcn"]["short_votes"] = 0
        res_flat["smc"]["long_votes"] = 0
        res_flat["smc"]["short_votes"] = 0
        res_flat["smc"]["struct_rows"] = [{"name": n, "p_long": 0.50} for n in ("1m/5m", "15m", "1h")]
        tra_f, live_f = build_copilot_bridge_payloads(res_flat, "BTCUSD", now_ts=1798561000.0)
        self.assertEqual(tra_f["consensus"], "HOLD / NEUTRAL")
        self.assertEqual(live_f["polars_pred"]["signal"], "WAIT")
        self.assertEqual(live_f["state_pred"]["direction"], "WAIT")

        # Edge case from live 18:06: AGREE_SELL with 1S/0L and smc_pl=0.494 MUST NOT emit WAIT
        res_edge = _make_sample_res("AGREE_SELL", tcn_pl=0.477, smc_pl=0.494)
        res_edge["tcn"]["long_votes"] = 0
        res_edge["tcn"]["short_votes"] = 6
        res_edge["smc"]["long_votes"] = 0
        res_edge["smc"]["short_votes"] = 1
        res_edge["smc"]["dir_4"] = 0
        _, live_e = build_copilot_bridge_payloads(res_edge, "BTCUSD", now_ts=1798563974.0)
        self.assertEqual(live_e["polars_pred"]["signal"], "SHORT")

    def test_06_3way_super_consensus_and_c4_bridge(self):
        # 3/3 SUPER_BUY + C4 agrees -> high confidence LONG
        res_s = _make_sample_res("AGREE_BUY", tcn_pl=0.58, smc_pl=0.56)
        res_s["patch_itf"] = {
            "ready": True, "dir_4": 1, "long_votes": 5, "short_votes": 0,
            "p_long_avg": 0.59, "curve_text": "Kitartó LONG",
        }
        res_s["consensus_3way"] = {
            "code": "SUPER_BUY", "dir": 1, "votes": 3,
            "t_dir": 1, "s_dir": 1, "p_dir": 1,
            "badge": "🟢 3/3 SZUPER BUY", "desc": "mind BUY",
        }
        res_s["c4_path"] = {
            "ready": True, "dir": 1, "p_tb_1m": 0.57, "p_tb_3m": 0.55, "p_tb_5m": 0.54,
            "p_tb_avg": 0.557, "agrees_consensus": True, "opposes_consensus": False,
            "badge": "✅ C4 TISZTA ÚT", "label": "LONG út tiszta",
        }
        tra, live = build_copilot_bridge_payloads(res_s, "BTCUSD", now_ts=1798565000.0)
        self.assertEqual(live["source"], "academy_radar_v1")
        self.assertEqual(live["schema_version"], 2)
        self.assertEqual(tra["consensus"], "STRONG LONG")
        self.assertEqual(tra["consensus_3way"], "SUPER_BUY")
        self.assertEqual(live["state_pred"]["direction"], "LONG")
        self.assertEqual(live["state_pred"]["source"], "academy_consensus_3way")
        self.assertGreaterEqual(live["state_pred"]["probability"], 80)
        self.assertEqual(live["c4_path"]["dir"], 1)

        # C4 opposes SUPER_BUY -> probability capped <= 72
        res_s["c4_path"]["dir"] = -1
        res_s["c4_path"]["agrees_consensus"] = False
        res_s["c4_path"]["opposes_consensus"] = True
        _, live_cap = build_copilot_bridge_payloads(res_s, "BTCUSD", now_ts=1798565000.0)
        self.assertLessEqual(live_cap["state_pred"]["probability"], 72)

        # 3-way CONFLICT_VETO -> WAIT / HOLD
        res_s["consensus_3way"]["code"] = "CONFLICT_VETO"
        res_s["consensus_3way"]["dir"] = 0
        res_s["consensus_3way"]["votes"] = 0
        tra_v, live_v = build_copilot_bridge_payloads(res_s, "BTCUSD", now_ts=1798565000.0)
        self.assertEqual(tra_v["consensus"], "HOLD / CONFLICT")
        self.assertEqual(live_v["state_pred"]["direction"], "WAIT")

        # smc_live_trader hook captures 3-way & C4 metadata cleanly
        import smc_live_trader as slt
        now = time.time()
        with tempfile.TemporaryDirectory() as td:
            sd = Path(td)
            res_s["consensus_3way"]["code"] = "SUPER_BUY"
            res_s["consensus_3way"]["dir"] = 1
            res_s["consensus_3way"]["votes"] = 3
            publish_academy_bridge_files(res_s, "BTCUSD", state_dir=sd, now_ts=now)
            fake_feed = CopilotAcademyFeed(state_dir=sd, max_age_sec=15.0)
            dummy = object.__new__(slt.SMCLiveTrader)
            dummy.symbol = "BTCUSD"
            dummy.as_bait = types.SimpleNamespace(is_btc=True)
            dummy.last_bid = 48200.0
            dummy.last_ask = 48205.0
            dummy.bars = []
            dummy.current_bar = None
            dummy.last_smc_ctx = {"atr": 110.0}
            with patch("wingman_academy.copilot_radar_bridge.get_default_copilot_academy_feed", return_value=fake_feed):
                ov = dummy._refresh_btc_academy_signals(now)
                self.assertIsNotNone(ov)
                self.assertEqual(dummy._academy_consensus_3way["code"], "SUPER_BUY")
                self.assertEqual(dummy.last_smc_ctx["consensus_3way_votes"], 3)
                self.assertEqual(dummy.last_smc_ctx["c4_path_dir"], -1)

    def test_07_smc_bias_respects_strong_structure_over_fade_head(self):
        # Strongly bearish 5m/15m/1h structure (st_score <= -0.08) + LONG fade ML head -> smc_bias MUST be NEUTRAL (never BULLISH)
        res = _make_sample_res("AGREE_BUY", tcn_pl=0.56, smc_pl=0.56)
        res["smc"]["struct_rows"] = [
            {"name": "1m/5m", "p_long": 0.25},
            {"name": "15m", "p_long": 0.25},
            {"name": "1h", "p_long": 0.30},
        ]
        res["self_guard"] = {"window_n": 36, "min_hit": 0.48, "summary": "🛡️ +1p Őrszem: test"}
        _, live = build_copilot_bridge_payloads(res, "BTCUSD", now_ts=1798565000.0)
        self.assertEqual(live["smc_bias"], "NEUTRAL")
        self.assertEqual(live["polars_pred"]["signal"], "LONG")
        self.assertIn("self_guard", live)
        self.assertIn("Őrszem", live["self_guard"]["summary"])

        # Same strongly bearish structure + bearish fade head -> BEARISH
        res["smc"]["dir_4"] = -1
        _, live_b = build_copilot_bridge_payloads(res, "BTCUSD", now_ts=1798565000.0)
        self.assertEqual(live_b["smc_bias"], "BEARISH")


if __name__ == "__main__":
    unittest.main(verbosity=2)
