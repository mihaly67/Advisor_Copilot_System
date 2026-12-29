#!/usr/bin/env python3
"""Unit tests for ACADEMY-05: Chop Gate A/B warning, Pattern C sacred manual guard, paper=0 cmds, panel syntax."""
from __future__ import annotations

import py_compile
import sys
import unittest
from pathlib import Path

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy.wingman_live_runner import (
    AcademyPositionManager,
    WingmanLeg,
    compute_pullback_pts,
    evaluate_chop_gate,
)


class TestAcademy05(unittest.TestCase):
    def test_chop_gate_blocks_ab_on_chop_with_warning(self) -> None:
        cg = evaluate_chop_gate(er_20=0.18, mfe5_pred=0.90, q_mfe_run=0.77, is_shock=False, spread_usd=5.0)
        self.assertTrue(cg.chop_blocked)
        self.assertFalse(cg.ab_allowed)
        self.assertIn("CSAPKODÓ", cg.banner)

        cg_spd = evaluate_chop_gate(er_20=0.45, mfe5_pred=0.95, q_mfe_run=0.77, is_shock=False, spread_usd=12.0)
        self.assertFalse(cg_spd.ab_allowed)

        cg_shk = evaluate_chop_gate(er_20=0.45, mfe5_pred=0.95, q_mfe_run=0.77, is_shock=True, spread_usd=5.0)
        self.assertFalse(cg_shk.ab_allowed)

    def test_chop_gate_allows_ab_in_clean_momentum_bounded_risk(self) -> None:
        cg = evaluate_chop_gate(er_20=0.42, mfe5_pred=0.95, q_mfe_run=0.77, is_shock=False, spread_usd=5.0)
        self.assertTrue(cg.ab_allowed)
        pm = AcademyPositionManager(lot_size=0.01, max_total_risk_usd=1.80)
        leg = WingmanLeg("exam", 1, 1000.0, 70000.0, 0.01, 100.0, 69820.0, 70120.0, 900)
        act = pm.evaluate_own_leg(leg, 70045.0, 70050.0, 1030.0, cg)
        self.assertEqual(act["action"], "ADD_ON")
        self.assertEqual(act["addon_type"], "A_CONFIRM")
        # Rear-guard risk cap must bound combined worst-case loss strictly at <= $1.80!
        leg.has_addon = True
        leg.addon_px = act["addon_px"]
        leg.stop_px = act["new_stop_px"]
        self.assertGreaterEqual(leg.pnl_usd(leg.stop_px), -1.81)

    def test_ab_blocked_on_own_leg_during_chop(self) -> None:
        cg = evaluate_chop_gate(er_20=0.15, mfe5_pred=0.50, q_mfe_run=0.77, is_shock=False, spread_usd=5.0)
        pm = AcademyPositionManager()
        leg = WingmanLeg("exam", 1, 1000.0, 70000.0, 0.01, 100.0, 69820.0, 70120.0, 360)
        act = pm.evaluate_own_leg(leg, 70055.0, 70060.0, 1030.0, cg)
        self.assertEqual(act["action"], "NONE", "Pattern A MUST be blocked during chop!")

    def test_pattern_c_and_sacred_manual_position(self) -> None:
        cg = evaluate_chop_gate(er_20=0.15, mfe5_pred=0.50, q_mfe_run=0.77, is_shock=False, spread_usd=5.0)
        pm = AcademyPositionManager()
        # Own leg: -$75 at 120s -> Pattern C early cut fires ONCE
        leg = WingmanLeg("exam", 1, 1000.0, 70000.0, 0.01, 100.0, 69820.0, 70120.0, 360)
        act = pm.evaluate_own_leg(leg, 69925.0, 69930.0, 1125.0, cg)
        self.assertEqual(act["action"], "CLOSE")
        self.assertEqual(act["reason"], "PAT_C_EARLY_CUT")
        # Manual ticket advisory NEVER closes manual position
        msg = pm.evaluate_manual_ticket_advisory(1, 70000.0, 1000.0, 69920.0, 69925.0, 1130.0)
        self.assertIn("ROSSZ IRÁNY", msg)
        self.assertEqual(pm.manual_positions_closed_by_wingman, 0)

    def test_pullback_scaling_bounds(self) -> None:
        self.assertEqual(compute_pullback_pts(40.0), 15.0)
        self.assertEqual(compute_pullback_pts(120.0), 30.0)
        self.assertEqual(compute_pullback_pts(400.0), 60.0)

    def test_panel_syntax_and_hooks(self) -> None:
        p = Path("/data/LGBM_copilot/src/copilot_panel.py")
        py_compile.compile(str(p), doraise=True)
        txt = p.read_text(encoding="utf-8")
        for needle in ("btn_wm_off", "btn_wm_paper", "btn_wm_exam", "btn_wm_wingman", "_set_wm_acad_mode"):
            self.assertIn(needle, txt, f"Missing panel hook: {needle}")

    def test_on_hud_real_bridge_parallel_arrays(self) -> None:
        import tempfile
        from unittest.mock import MagicMock
        from wingman_academy.wingman_live_runner import WingmanAcademyRunner
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            r = WingmanAcademyRunner(
                mode="demo_wingman",
                symbol="BTCUSD",
                push_sock=MagicMock(),
                status_path=tdp / "status.json",
                demo_state_path=tdp / "demo.json",
                signals_log_path=tdp / "signals.jsonl",
                trades_log_path=tdp / "trades.jsonl",
            )
            r.last_bid = 48720.0
            r.last_ask = 48725.0
            r.last_tick_ts = 1000.0
            r.last_5m_close_ts = 999.0
            r.last_score["chop_blocked"] = False
            # Real bridge parallel arrays format: manual ticket #1001 BUY @ 48700
            hud_manual = {
                "symbol": "BTCUSD",
                "pos_tickets": [1001],
                "pos_types": [1],
                "pos_prices": [48700.0],
            }
            r._on_hud(hud_manual, 1000.0)
            self.assertNotIn(1001, r.owned_tickets, "Manual ticket MUST stay sacred & unowned!")
            self.assertIsNotNone(r.pending_pb, "Fresh manual ticket should arm support pending in demo_wingman!")
            self.assertEqual(r.pending_pb["side"], 1)

            # Simulate Wingman opening ticket #2002 SELL and adopting ONLY #2002
            r._pending_intent = {"ts": 1005.0, "side": -1, "pre": {1001}}
            hud_both = {
                "symbol": "BTCUSD",
                "pos_tickets": [1001, 2002],
                "pos_types": [1, -1],
                "pos_prices": [48700.0, 48750.0],
            }
            r._on_hud(hud_both, 1008.0)
            self.assertNotIn(1001, r.owned_tickets)
            self.assertIn(2002, r.owned_tickets)
            self.assertEqual(r.pm.manual_positions_closed_by_wingman, 0)

    def test_external_pilot_basket_close_resets_immediately_and_cancels_orphan_pb(self) -> None:
        import json
        import tempfile
        from unittest.mock import MagicMock
        from wingman_academy.wingman_live_runner import WingmanAcademyRunner
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            r = WingmanAcademyRunner(
                mode="demo_wingman",
                symbol="BTCUSD",
                push_sock=MagicMock(),
                status_path=tdp / "status.json",
                demo_state_path=tdp / "demo.json",
                signals_log_path=tdp / "signals.jsonl",
                trades_log_path=tdp / "trades.jsonl",
            )
            r.last_bid = 48600.0
            r.last_ask = 48605.0
            r.last_tick_ts = 2000.0
            r.last_5m_close_ts = 1999.0
            r.last_score["chop_blocked"] = False

            # 1. Pilot closes whole basket externally (CEASE_FIRE) -> Wingman resets active_leg immediately
            r.owned_tickets = {3003}
            r.active_leg = WingmanLeg("wingman_support", -1, 1900.0, 48650.0, 0.01, 100.0, 48830.0, 48530.0, 360)
            r._on_hud({"symbol": "BTCUSD", "pos_tickets": [], "pos_types": [], "pos_prices": []}, 2000.0)
            self.assertIsNone(r.active_leg)
            self.assertEqual(len(r.owned_tickets), 0)
            self.assertEqual(r.guard.daily_trades, 1)
            self.assertGreater(r.guard.daily_realized_usd, 0.0)
            logged = json.loads((tdp / "trades.jsonl").read_text(encoding="utf-8").strip())
            self.assertEqual(logged["exit_reason"], "PILOT_BASKET_CLOSE")

            # 2. Pilot opens manual trade (arms pending_pb) then closes before pullback -> orphan cancelled immediately
            r._on_hud({"symbol": "BTCUSD", "pos_tickets": [4004], "pos_types": [1], "pos_prices": [48600.0]}, 2010.0)
            self.assertIsNotNone(r.pending_pb)
            r._on_hud({"symbol": "BTCUSD", "pos_tickets": [], "pos_types": [], "pos_prices": []}, 2025.0)
            self.assertIsNone(r.pending_pb)

    def test_demo_exam_respects_and_assists_sacred_manual_position(self) -> None:
        import tempfile
        from unittest.mock import MagicMock
        from wingman_academy.wingman_live_runner import WingmanAcademyRunner
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            r = WingmanAcademyRunner(
                mode="demo_exam",
                symbol="BTCUSD",
                push_sock=MagicMock(),
                status_path=tdp / "status.json",
                demo_state_path=tdp / "demo.json",
                signals_log_path=tdp / "signals.jsonl",
                trades_log_path=tdp / "trades.jsonl",
            )
            r.last_bid = 48240.0
            r.last_ask = 48245.0
            r.last_tick_ts = 3000.0
            r.last_5m_close_ts = 2999.0
            r.last_score["chop_blocked"] = False

            # 1. Manual BUY in demo_exam arms wingman_support pullback assist
            r._on_hud({"symbol": "BTCUSD", "pos_tickets": [5005], "pos_types": [1], "pos_prices": [48245.0]}, 3000.0)
            self.assertIsNotNone(r.pending_pb)
            self.assertEqual(r.pending_pb["book"], "wingman_support")
            self.assertEqual(r.pending_pb["side"], 1)

            # 2. If manual position closes before pullback -> orphan cancelled immediately
            r._on_hud({"symbol": "BTCUSD", "pos_tickets": [], "pos_types": [], "pos_prices": []}, 3015.0)
            self.assertIsNone(r.pending_pb)

            # 3. Re-open manual BUY, then opposing SELL 5m signal must be SKIPPED!
            r._on_hud({"symbol": "BTCUSD", "pos_tickets": [5006], "pos_types": [1], "pos_prices": [48245.0]}, 3020.0)
            r.pending_pb = None
            r._score_anchor_and_compass = lambda: {
                "dir_5m": -1, "dir_3m": -1, "dir_2m": -1,
                "lbl_5m": "SELL", "lbl_3m": "DN", "lbl_2m": "DN",
                "atr_5m": 100.0, "pb_pts": 25.0, "er_20": 0.4,
                "mfe5_pred": 0.9, "p_shock": 0.0, "is_shock": False,
                "p_tcn_1m": 0.40, "p_smc_1m": 0.45,
                "chop_blocked": False, "ab_allowed": True, "chop_reasons": [], "chop_banner": "OK",
            }
            r._on_closed_5m({"ts": 3000, "open": 48240.0, "high": 48250.0, "low": 48230.0, "close": 48235.0}, 48240.0, 48245.0, 3300.0)
            self.assertIsNone(r.pending_pb, "demo_exam MUST NOT open opposing trade against sacred manual BUY!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
