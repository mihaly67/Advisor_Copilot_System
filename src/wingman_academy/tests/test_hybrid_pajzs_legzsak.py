#!/usr/bin/env python3
"""
Unit tests for Hybrid Dynamic Two-Way MCTS Pajzs–Légzsák (`hybrid_pajzs_legzsak.py`).
Verifies all 8 required behaviors:
  1. Starts in PAJZS (40..82 pt) on fresh manual LONG in calm market
  2. Dynamically widens (MODIFY) from PAJZS to LEGZSAK (78..128 pt) when chop hits
  3. Contracts back from LEGZSAK to PAJZS when chop clears
  4. Transitions to NYERO_PAJZS (>= entry + 18 pt) once Pilot reaches >= +75 pt profit
  5. Respects Pilot MT5 chart drag for 45s (zero tug-of-war) + safety pullback if < 15 pt in chop
  6. Ignores < 1.2s empty pending_tickets HUD glitch, pauses 90s on confirmed >= 1.6s manual cancel
  7. Cleans up pending (CANCEL) & triggered shield (CLOSE_POS) when Pilot exits; manual_closed == 0
  8. Post-trigger Rebound Harvest & Structural Unwind (>= 42 pt + 2m + TCN)
"""
from __future__ import annotations

import sys
import unittest

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy.hybrid_pajzs_legzsak import (
    HybridShieldAirbagManager,
    REGIME_LEGZSAK,
    REGIME_NYERO_PAJZS,
    REGIME_PAJZS,
    extract_hud_pendings,
    translate_ea_wire_commands,
)


def _manual_long(tk=101, px=50000.0):
    return [{"ticket": tk, "side": 1, "price_open": px, "symbol": "BTCUSD"}]


def _calm_score(**kw):
    d = {
        "atr_5m": 100.0, "er_20": 0.55, "is_shock": False, "dir_2m": 1, "dir_3m": 1,
        "m1_range": 25.0, "p_tcn_1m": 0.56, "p_tcn_3m": 0.55, "p_smc_3m": 0.53,
        "opp_zone_dist_pts": 52.0,
    }
    d.update(kw)
    return d


def _chop_score(**kw):
    return _calm_score(er_20=0.14, is_shock=True, dir_2m=-1, dir_3m=1, m1_range=70.0, **kw)


class TestHybridPajzsLegzsak(unittest.TestCase):
    def _arm_initial_pending(self, mgr: HybridShieldAirbagManager, t0: float = 1000.0):
        pos = _manual_long(101, 50000.0)
        cmds = mgr.step(pos, pos, [], 49995.0, 50000.0, t0, _calm_score())
        self.assertEqual(len(cmds), 1)
        self.assertTrue(cmds[0].startswith("SELL_STOP|"))
        px = float(cmds[0].split("|")[1])
        # Simulate HUD confirming the placed pending ticket #900
        pend = [{"ticket": 900, "order_kind": "SELL_STOP", "price": px}]
        mgr.step(pos, pos, pend, 49995.0, 50000.0, t0 + 0.5, _calm_score())
        self.assertEqual(mgr.pending_ticket, 900)
        return pos, pend, px

    def test_01_starts_in_pajzs_band(self):
        mgr = HybridShieldAirbagManager(mode="hybrid")
        _, _, px = self._arm_initial_pending(mgr)
        dist = 49995.0 - px
        self.assertEqual(mgr.last_regime_code, REGIME_PAJZS)
        self.assertGreaterEqual(dist, 39.0)
        self.assertLessEqual(dist, 83.0)
        self.assertEqual(mgr.manual_positions_closed_by_wingman, 0)

    def test_02_expands_pajzs_to_legzsak_in_chop(self):
        mgr = HybridShieldAirbagManager(mode="hybrid")
        pos, pend, px0 = self._arm_initial_pending(mgr, 1000.0)
        cmds = mgr.step(pos, pos, pend, 49995.0, 50000.0, 1005.0, _chop_score())
        self.assertEqual(mgr.last_regime_code, REGIME_LEGZSAK)
        self.assertEqual(len(cmds), 1)
        self.assertTrue(cmds[0].startswith("MODIFY|900|"))
        px1 = float(cmds[0].split("|")[2])
        self.assertLess(px1, px0 - 10.0)
        self.assertLessEqual(49995.0 - px1, 128.5)

    def test_03_contracts_legzsak_back_to_pajzs_when_calm(self):
        mgr = HybridShieldAirbagManager(mode="hybrid")
        pos, pend, _ = self._arm_initial_pending(mgr, 1000.0)
        cmds_w = mgr.step(pos, pos, pend, 49995.0, 50000.0, 1005.0, _chop_score())
        px_wide = float(cmds_w[0].split("|")[2])
        pend_w = [{"ticket": 900, "order_kind": "SELL_STOP", "price": px_wide}]
        cmds_c = mgr.step(pos, pos, pend_w, 49995.0, 50000.0, 1010.0, _calm_score())
        self.assertEqual(mgr.last_regime_code, REGIME_PAJZS)
        self.assertEqual(len(cmds_c), 1)
        px_tight = float(cmds_c[0].split("|")[2])
        self.assertGreater(px_tight, px_wide + 6.0)

    def test_04_transitions_to_nyero_pajzs_above_75pt(self):
        mgr = HybridShieldAirbagManager(mode="hybrid")
        pos, pend, _ = self._arm_initial_pending(mgr, 1000.0)
        # Price advances to +95 pt profit
        cmds = mgr.step(pos, pos, pend, 50095.0, 50100.0, 1004.0, _calm_score())
        self.assertEqual(mgr.last_regime_code, REGIME_NYERO_PAJZS)
        self.assertEqual(len(cmds), 1)
        self.assertTrue(cmds[0].startswith("MODIFY|900|"))
        px_lock = float(cmds[0].split("|")[2])
        self.assertGreaterEqual(px_lock, 50018.0)

    def test_05_respects_pilot_drag_45s_and_safety_pullback(self):
        mgr = HybridShieldAirbagManager(mode="hybrid")
        pos, _, _ = self._arm_initial_pending(mgr, 1000.0)
        # Pilot drags pending to 49910.0 (safe distance, 85 pt below bid)
        dragged = [{"ticket": 900, "order_kind": "SELL_STOP", "price": 49910.0}]
        cmds1 = mgr.step(pos, pos, dragged, 49995.0, 50000.0, 1004.0, _calm_score())
        self.assertEqual(cmds1, [])
        self.assertEqual(mgr.pilot_override_px, 49910.0)
        # Inside 45s grace window -> ZERO tug-of-war!
        cmds2 = mgr.step(pos, pos, dragged, 49995.0, 50000.0, 1020.0, _calm_score())
        self.assertEqual(cmds2, [])
        # Unsafe drag right under price (49986 = 9 pt below bid) during chop, held >= 6s -> safety pullback!
        unsafe = [{"ticket": 900, "order_kind": "SELL_STOP", "price": 49986.0}]
        mgr.step(pos, pos, unsafe, 49995.0, 50000.0, 1050.0, _chop_score())  # detect drag
        cmds_pb = mgr.step(pos, pos, unsafe, 49995.0, 50000.0, 1057.0, _chop_score())
        self.assertEqual(len(cmds_pb), 1)
        self.assertTrue(cmds_pb[0].startswith("MODIFY|900|"))
        self.assertLess(float(cmds_pb[0].split("|")[2]), 49960.0)

    def test_06_hud_glitch_guard_and_manual_cancel_90s_pause(self):
        mgr = HybridShieldAirbagManager(mode="hybrid")
        pos, _, _ = self._arm_initial_pending(mgr, 1000.0)
        # < 1.2s empty HUD glitch ignored!
        c1 = mgr.step(pos, pos, [], 49995.0, 50000.0, 1005.0, _calm_score())
        self.assertEqual(c1, [])
        self.assertEqual(mgr.pending_ticket, 900)
        # Confirmed >= 1.6s empty pending -> treated as Pilot manual delete -> 90s pause!
        c2 = mgr.step(pos, pos, [], 49995.0, 50000.0, 1006.7, _calm_score())
        self.assertEqual(c2, [])
        self.assertIsNone(mgr.pending_ticket)
        self.assertGreaterEqual(mgr.rearm_pause_until, 1095.0)
        # Still paused at 1050s -> zero commands
        c3 = mgr.step(pos, pos, [], 49995.0, 50000.0, 1050.0, _calm_score())
        self.assertEqual(c3, [])
        # Extract helper sanity check
        p_parsed = extract_hud_pendings({"pending_tickets": [123], "pending_types": [5], "pending_prices": [49900.5]})
        self.assertEqual(p_parsed[0]["order_kind"], "SELL_STOP")

    def test_07_cleanup_on_manual_exit_never_closes_manual(self):
        mgr = HybridShieldAirbagManager(mode="hybrid")
        self._arm_initial_pending(mgr, 1000.0)
        # With hud_pendings still present, <1.0s empty pos is debounced against flicker
        c0 = mgr.step([], [], [{"ticket": 900, "order_kind": "SELL_STOP", "price": 49940.0}], 49995.0, 50000.0, 1010.0, _calm_score())
        self.assertEqual(c0, [])
        # Confirmed >=1.0s empty pos -> cancels pending cleanly!
        cmds = mgr.step([], [], [{"ticket": 900, "order_kind": "SELL_STOP", "price": 49940.0}], 49995.0, 50000.0, 1011.2, _calm_score())
        self.assertEqual(cmds, ["CANCEL|900"])
        self.assertEqual(mgr.manual_positions_closed_by_wingman, 0)

    def test_09_translate_ea_wire_commands_merkava_protocol(self):
        buy_seq = translate_ea_wire_commands("BUY_STOP|48371.78|0.02", bid=48310.00, ask=48315.00, point=0.01)
        self.assertEqual(
            buy_seq,
            ["SET_MODE|STOP", "SET_ENTRY|PENDING", "SET_PARAMS|0.02|1.00|1.00|1|5678", "FIREGRID|BUY|0.02", "SET_MODE|LIMIT"],
        )
        sell_seq = translate_ea_wire_commands("SELL_STOP|48240.00|0.01", bid=48295.00, ask=48300.00, point=0.01)
        self.assertEqual(
            sell_seq,
            ["SET_MODE|STOP", "SET_ENTRY|PENDING", "SET_PARAMS|0.01|1.00|1.00|1|5500", "FIREGRID|SELL|0.01", "SET_MODE|LIMIT"],
        )
        for passthrough in ("MODIFY|900|48250.00", "CANCEL|900", "CLOSE_POS|202", "MARKET_SELL|0.01"):
            self.assertEqual(translate_ea_wire_commands(passthrough, bid=48295.00, ask=48300.00), [passthrough])

    def test_08_post_trigger_rebound_harvest_and_structural_unwind(self):
        # Case A: Rebound Harvest
        mgr = HybridShieldAirbagManager(mode="hybrid")
        pos, _, px0 = self._arm_initial_pending(mgr, 1000.0)
        sh_pos = pos + [{"ticket": 202, "side": -1, "price_open": px0, "symbol": "BTCUSD"}]
        mgr.step(pos, sh_pos, [], px0 - 10.0, px0 - 5.0, 1005.0, _calm_score())
        self.assertEqual(mgr.shield_pos_ticket, 202)
        # Shield gains +55 pt (arms >= 42 pt)
        c_arm = mgr.step(pos, sh_pos, [], px0 - 60.0, px0 - 55.0, 1007.0, _calm_score())
        self.assertEqual(c_arm, [])
        # Market bounces +20 pt (>= 18 pt trail) -> close ONLY shield #202!
        c_harv = mgr.step(pos, sh_pos, [], px0 - 40.0, px0 - 35.0, 1009.0, _calm_score())
        self.assertEqual(c_harv, ["CLOSE_POS|202"])
        self.assertEqual(mgr.manual_positions_closed_by_wingman, 0)

        # Case B: Structural Unwind (>= 48 pt adverse + 2m + TCN aligned to Pilot)
        mgr2 = HybridShieldAirbagManager(mode="hybrid")
        pos2, _, px2 = self._arm_initial_pending(mgr2, 2000.0)
        sh_pos2 = pos2 + [{"ticket": 303, "side": -1, "price_open": px2, "symbol": "BTCUSD"}]
        mgr2.step(pos2, sh_pos2, [], px2 + 5.0, px2 + 10.0, 2005.0, _calm_score())
        c_unw = mgr2.step(pos2, sh_pos2, [], px2 + 50.0, px2 + 55.0, 2010.0, _calm_score(dir_2m=1, p_tcn_1m=0.58, is_shock=False))
        self.assertEqual(c_unw, ["CLOSE_POS|303"])
        self.assertEqual(mgr2.manual_positions_closed_by_wingman, 0)

    def test_10_tremor_doji_triggers_legzsak_and_hysteresis(self):
        from wingman_academy.hybrid_pajzs_legzsak import compute_fast_chop

        # High tremor/Doji score (>= 0.60) immediately forces fast_chop=1 even if ER20 is high and is_shock=False
        self.assertEqual(compute_fast_chop(0.65, False, 1, 1, 20.0, 100.0, tremor_score=0.72, prev_fast_chop=0), 1)
        # Schmitt trigger hysteresis: 0.50*ATR keeps chop=1 when prev=1, stays 0 when prev=0
        self.assertEqual(compute_fast_chop(0.65, False, 1, 1, 50.0, 100.0, tremor_score=0.10, prev_fast_chop=1), 1)
        self.assertEqual(compute_fast_chop(0.65, False, 1, 1, 50.0, 100.0, tremor_score=0.10, prev_fast_chop=0), 0)

        mgr = HybridShieldAirbagManager(mode="hybrid", chop_hold_sec=4.5)
        pos, pend, px0 = self._arm_initial_pending(mgr, 1000.0)
        # Tremor spikes -> instant widen to LEGZSAK!
        cmds_w = mgr.step(pos, pos, pend, 49995.0, 50000.0, 1005.0, _calm_score(tremor_score=0.78))
        self.assertEqual(mgr.last_regime_code, REGIME_LEGZSAK)
        self.assertEqual(len(cmds_w), 1)
        px_wide = float(cmds_w[0].split("|")[2])
        self.assertLess(px_wide, px0 - 10.0)
        pend_w = [{"ticket": 900, "order_kind": "SELL_STOP", "price": px_wide}]
        # Tremor clears just 2.0s later (< 4.5s chop_hold_sec) -> stays LEGZSAK (no whipsaw contraction!)
        cmds_hold = mgr.step(pos, pos, pend_w, 49995.0, 50000.0, 1007.0, _calm_score(tremor_score=0.10))
        self.assertEqual(cmds_hold, [])
        self.assertEqual(mgr.last_regime_code, REGIME_LEGZSAK)
        # After >= 4.5s calm -> smoothly contracts back to PAJZS!
        cmds_c = mgr.step(pos, pos, pend_w, 49995.0, 50000.0, 1010.0, _calm_score(tremor_score=0.10))
        self.assertEqual(mgr.last_regime_code, REGIME_PAJZS)
        self.assertEqual(len(cmds_c), 1)
        self.assertGreater(float(cmds_c[0].split("|")[2]), px_wide + 6.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
