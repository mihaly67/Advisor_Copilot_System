#!/usr/bin/env python3
"""
test_offensive_upgrade_btc.py
=============================
Átfogó verifikációs tesztcsomag a 4 pontos BTCUSD Offenzív fejlesztéshez:
  1. BLITZ_TREND globális trend-szűrő & ellenoldali csapdatiltás + BLITZ_TREND_CLEAN
  2. BLITZ_RAID + azonnali +$0.35 bróker-SL pajzs + védett 2–5. piramis-lábak
  3. Lépcsős Csúcsvédelem (+$3 / +$8 / +$18) + 04:53 CET 27 BUY incidens replay
  4. 62-dim Fa-LGBM modell & végponttól-végpontig láncfutás (<2ms L2)
"""
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_fa_lgbm_mcts_chain.btc_l1_recon_intel_fa_lgbm_mcts import (
    BTC_INTEL_DIM,
    build_btc_recon_intel,
    compute_btc_multi_horizon_intel,
)
from btc_fa_lgbm_mcts_chain.btc_l2_commander_fa_lgbm_mcts import (
    DEFAULT_COMMANDER_PKL,
    BtcFaLgbmCommander,
    detect_btc_global_trend,
    detect_btc_pressure_strike,
    detect_btc_slow_trend_pullback,
)
from btc_fa_lgbm_mcts_chain.btc_l3_tactical_mcts_fa_lgbm import BtcTacticalMctsPlanner
from btc_fa_lgbm_mcts_chain.btc_l4_units_exec_fa_lgbm_mcts import (
    BtcAmbushPendingUnit,
    BtcFlankDefenseUnit,
    BtcHardSafetyGuard,
    BtcHarvestTrailUnit,
    BtcL5BaitDecoyUnit,
    BtcSpearheadUnit,
    _organic_jitter,
)
from btc_fa_lgbm_mcts_chain.btc_l5_orchestrator_fa_lgbm_mcts import BtcFaLgbmMctsChain
from btc_fa_lgbm_mcts_chain.btc_neural_ob_seq_net import (
    DEFAULT_OB_MODEL_PT,
    OB_SEQ_DIM,
    BtcOrderbookSeqEngine,
)
from smc_live_trader import SMCLiveTrader


def _make_cfg(wingman_mode=False, auto_basket_close=True):
    return SimpleNamespace(
        wingman_mode=wingman_mode,
        btc_wingman_autonomous=True,
        entry_mode="hybrid",
        max_pos=10,
        max_pend=10,
        speed_mult=2.0,
        auto_basket_close=auto_basket_close,
        basket_tp=0.9,
        lot_min=0.01,
        lot_max=0.02,
        btc_fa_lgbm_mcts_enabled=True,
        use_btc_model=False,
        duelist_enabled=False,
    )


def _make_sigint(
    fut_ret_60s=45.0,
    fut_ret_300s=135.0,
    basis_dev_usd=2.0,
    basis_delta_5s=1.0,
    obi_5=0.35,
    wall_skew=0.25,
    cvd_15s_btc=12.0,
    fresh=True,
):
    basis_stable = abs(basis_dev_usd) < 15.0 and abs(basis_delta_5s) < 15.0
    return {
        "fresh": fresh,
        "exchanges_live": 3,
        "basis_usd": 12.0 + basis_dev_usd,
        "basis_delta_5s": basis_delta_5s,
        "basis_dev_usd": basis_dev_usd,
        "basis_stable": basis_stable,
        "fut_ret_5s": 8.0 if fut_ret_60s > 0 else -8.0,
        "fut_ret_15s": 16.0 if fut_ret_60s > 0 else -16.0,
        "fut_ret_60s": fut_ret_60s,
        "fut_ret_300s": fut_ret_300s,
        "obi_5": obi_5,
        "obi_10": obi_5,
        "wall_skew": wall_skew,
        "depth_pull_delta": 0.1,
        "cvd_15s_btc": cvd_15s_btc,
        "liq_net_30s_usd": 0.0,
        "sigint_score": 0.4 if fut_ret_60s > 0 else -0.4,
        "short_lead_signal": 0.30 if fut_ret_60s > 0 else -0.30,
        "exhaustion_fade_signal": -0.45 if fut_ret_60s > 0 else 0.45,
        "global_trend_score": 0.75 if fut_ret_60s > 0 else -0.75,
        "bait_threat_dir": 0,
        "age_s": 0.4,
    }


def test_1_blitz_trend():
    print("── Test 1: BLITZ_TREND globális trend szűrő & ellenoldali csapdatiltás ──")
    cmd = BtcFaLgbmCommander(model_path="/nonexistent.pkl")
    cfg = _make_cfg(wingman_mode=False)

    for direction in (1, -1):
        sig = _make_sigint(
            fut_ret_60s=52.0 * direction,
            fut_ret_300s=155.0 * direction,
            basis_dev_usd=2.5,
            basis_delta_5s=1.5,
            obi_5=0.32 * direction,
            wall_skew=0.25 * direction,
            cvd_15s_btc=12.0 * direction,
        )
        opp_kind = "SELL_LIMIT" if direction == 1 else "BUY_LIMIT"
        opp_px = 47080.0 if direction == 1 else 46920.0
        pos_side = "BUY" if direction == 1 else "SELL"
        intel = build_btc_recon_intel(
            bid=47000.0,
            ask=47005.0,
            atr_m1=32.0,
            sigma=8.0,
            cur_v=14.0 * direction,
            r_15s=15.0 * direction,
            r_1m=48.0 * direction,
            mtf_drift={"bias": "BULLISH" if direction == 1 else "BEARISH", "strength": 0.75},
            smc_bias="BULLISH" if direction == 1 else "BEARISH",
            tra_tcn={"p_long": 0.65 if direction == 1 else 0.15, "p_short": 0.15 if direction == 1 else 0.65, "p_noise": 0.20, "ts": time.time()},
            live_positions=[{"ticket": 101, "type": pos_side, "price": 46950.0 if direction == 1 else 47050.0, "lot": 0.01, "pnl_usd": 0.50}],
            live_pendings=[{"ticket": 501, "order_kind": opp_kind, "price": opp_px, "lot": 0.01}],
            copilot_pending_tickets={501},
            wingman_mode=False,
            autonomous_allowed=True,
            sigint=sig,
        )
        b_dir, b_str, b_stb = detect_btc_global_trend(intel, sig)
        assert b_dir == direction and b_str > 0.3 and b_stb, f"Rossz BLITZ_TREND irány: {(b_dir, b_str, b_stb)}"
        cmd_out = cmd.decide(intel, force_fallback=True, sigint=sig)
        assert cmd_out["blitz_trend_dir"] == direction
        assert cmd_out["trap_units"] == 0, f"trap_units nem 0: {cmd_out}"

        mcts = BtcTacticalMctsPlanner.plan(intel, cmd_out, n_rollouts=64)
        assert len(mcts["counter_traps"]) == 0, f"Ellenoldali csapda került MCTS tervbe: {mcts['counter_traps']}"

        amb = BtcAmbushPendingUnit()
        amb_cmds = amb.plan_commands(intel, cmd_out, mcts, cfg, time.time(), sigint=sig)
        assert any(tag == "BLITZ_TREND_CLEAN" and c == "CANCEL|501" for tag, c in amb_cmds), f"Hiányzó BLITZ_TREND_CLEAN: {amb_cmds}"

        flank = BtcFlankDefenseUnit()
        mcts_fake_ctr = dict(mcts, counter_traps=[(opp_kind, opp_px, 0.01)])
        fl_cmds = flank.plan_commands(intel, cmd_out, mcts_fake_ctr, cfg, time.time())
        assert not any(tag == "FLANK_TRAP" for tag, _ in fl_cmds), f"FLANK_TRAP átcsúszott BLITZ_TREND-en: {fl_cmds}"

        bait = BtcL5BaitDecoyUnit()
        cfg_bait = SimpleNamespace(**vars(cfg), enable_l5_bait=True)
        bait_cmds = bait.plan_commands(intel, cmd_out, mcts, cfg_bait, time.time(), sigint=sig)
        want_bait_kind = "BUY_LIMIT" if direction == 1 else "SELL_LIMIT"
        assert any(tag == "L5_BAIT" and c.startswith(want_bait_kind) for tag, c in bait_cmds), f"L5_BAIT iránya hibás: {bait_cmds}"

        # CHANCELLORSVILLE_JACKSON ellenoldali fade tiltva
        sp = BtcSpearheadUnit()
        sp.last_exec_ts = 0.0
        sp_intel = build_btc_recon_intel(
            bid=47000.0,
            ask=47005.0,
            atr_m1=32.0,
            sigma=8.0,
            cur_v=14.0 * direction,
            r_15s=15.0 * direction,
            r_1m=48.0 * direction,
            mtf_drift={"bias": "BULLISH" if direction == 1 else "BEARISH", "strength": 0.75},
            live_positions=[{"ticket": 102, "type": pos_side, "price": 47090.0 if direction == 1 else 46910.0, "lot": 0.01, "pnl_usd": -0.90}],
            wingman_mode=False,
            autonomous_allowed=True,
            sigint=sig,
        )
        sp_cmds = sp.plan_commands(
            sp_intel, cmd_out, {"scale_in_dir": 0}, cfg, time.time(),
            sigint=sig, doctrine_pressure={"stalemate_sec": 220.0},
        )
        assert not any(tag == "CHANCELLORSVILLE_JACKSON" for tag, _ in sp_cmds), f"Jackson ellenoldali fade lefutott BLITZ_TREND-ben: {sp_cmds}"

    # Instabil bázis (|basis_dev| >= 15 vagy |basis_delta_5s| >= 15) -> BLITZ_TREND tiltva!
    for bad_sig in (
        _make_sigint(fut_ret_60s=55.0, fut_ret_300s=160.0, basis_dev_usd=18.0, basis_delta_5s=1.0),
        _make_sigint(fut_ret_60s=55.0, fut_ret_300s=160.0, basis_dev_usd=2.0, basis_delta_5s=17.0),
    ):
        intel_bad = build_btc_recon_intel(
            bid=47000.0, ask=47005.0, atr_m1=32.0, sigma=8.0, cur_v=12.0,
            r_15s=15.0, r_1m=45.0, mtf_drift={"bias": "BULLISH", "strength": 0.7},
            sigint=bad_sig,
        )
        b_dir, _, b_stb = detect_btc_global_trend(intel_bad, bad_sig)
        assert b_dir == 0 and not b_stb, f"Instabil bázis mellett is aktiválódott BLITZ_TREND: {(b_dir, b_stb)}"

    print("  ✅ Test 1 PASS")


def test_2_blitz_raid_broker_sl_pyramid():
    print("── Test 2: BLITZ_RAID + azonnali +$0.35 Bróker-SL Pajzs + védett 2–5. láb ──")
    cfg = _make_cfg(wingman_mode=False)
    harvest = BtcHarvestTrailUnit()
    spear = BtcSpearheadUnit()
    sig = _make_sigint(fut_ret_60s=55.0, fut_ret_300s=170.0, basis_dev_usd=1.5, basis_delta_5s=0.5)
    cmd_out = {"playbook_id": 3, "cmd_dir": 1, "raid_dir": 1, "blitz_trend_dir": 1, "target_units": 5.0}
    mcts_plan = {"tactical_arm_id": 1, "defcon": 1, "scale_in_dir": 1, "harvest_secure": True, "trail_patience": 0.80}

    # A) 1. láb csak +$0.10-nél jár (még NEM SL-védett) -> 2. láb TILOS!
    t0 = 1_797_000_000.0
    pos_l1_small = [{"ticket": 201, "type": "BUY", "price": 47000.0, "lot": 0.01, "pnl_usd": 0.10}]
    intel_small = build_btc_recon_intel(
        bid=47010.0, ask=47015.0, atr_m1=32.0, sigma=8.0, cur_v=12.0,
        r_15s=14.0, r_1m=50.0, mtf_drift={"bias": "BULLISH", "strength": 0.8},
        live_positions=pos_l1_small, bot_opened_tickets={201},
        wingman_mode=False, autonomous_allowed=True, sigint=sig, now_ts=t0,
    )
    h_cmds0 = harvest.plan_commands(intel_small, cmd_out, mcts_plan, cfg, t0, sigint=sig)
    assert len(h_cmds0) == 0 and 201 not in harvest.be_protected_tks
    s_cmds0 = spear.plan_commands(
        intel_small, cmd_out, mcts_plan, cfg, t0, sigint=sig, be_protected_tks=harvest.be_protected_tks
    )
    assert len(s_cmds0) == 0, f"Nem védett 1. láb mögött nyitott 2. lábat: {s_cmds0}"

    # B) 1. láb +$0.60 (>=55$ v4.5a anti-choke küszöb) -> SL_SHIELD_BE (MODIFY_POS_SL), NINCS CLOSE_POS!
    t1 = t0 + 10.0
    pos_l1_win = [{"ticket": 201, "type": "BUY", "price": 47000.0, "lot": 0.01, "pnl_usd": 0.60}]
    intel_win1 = build_btc_recon_intel(
        bid=47060.0, ask=47065.0, atr_m1=32.0, sigma=8.0, cur_v=12.0,
        r_15s=16.0, r_1m=52.0, mtf_drift={"bias": "BULLISH", "strength": 0.8},
        live_positions=pos_l1_win, bot_opened_tickets={201},
        wingman_mode=False, autonomous_allowed=True, sigint=sig, now_ts=t1,
    )
    h_cmds1 = harvest.plan_commands(intel_win1, cmd_out, mcts_plan, cfg, t1, sigint=sig)
    assert any(tag == "SL_SHIELD_BE" and c.startswith("MODIFY_POS_SL|201|") for tag, c in h_cmds1), f"Hiányzó SL_SHIELD_BE: {h_cmds1}"
    assert not any(c.startswith("CLOSE_POS|") for _, c in h_cmds1), f"Aprópénzért lezárta az 1. lábat: {h_cmds1}"
    sl_val1 = float([c.split("|")[2] for tag, c in h_cmds1 if tag == "SL_SHIELD_BE"][0])
    assert sl_val1 > 47000.0, f"Bróker SL nincs BE+profit felett: {sl_val1}"
    assert 201 in harvest.be_protected_tks

    # C) Védett 1. láb mögött egymás után felépül a 2., 3., 4., 5. láb, és 5 fölé NEM megy!
    positions = list(pos_l1_win)
    bot_tix = {201}
    cur_px = 47060.0
    opened_legs = 1
    for step_i in range(2, 8):
        t_step = t1 + step_i * 12.0
        cur_px += 60.0
        for p in positions:
            p["pnl_usd"] = round((cur_px - p["price"]) * 0.01, 2)
        intel_s = build_btc_recon_intel(
            bid=cur_px, ask=cur_px + 5.0, atr_m1=32.0, sigma=8.0, cur_v=14.0,
            r_15s=18.0, r_1m=60.0, mtf_drift={"bias": "BULLISH", "strength": 0.85},
            live_positions=positions, bot_opened_tickets=bot_tix,
            wingman_mode=False, autonomous_allowed=True, sigint=sig, now_ts=t_step,
        )
        hc = harvest.plan_commands(intel_s, cmd_out, mcts_plan, cfg, t_step, sigint=sig)
        assert not any(c.startswith("CLOSE_POS|") for _, c in hc), f"Piramis lábat zárt le korán: {hc}"
        sc = spear.plan_commands(
            intel_s, cmd_out, mcts_plan, cfg, t_step, sigint=sig, be_protected_tks=harvest.be_protected_tks
        )
        if opened_legs < 5:
            assert len(sc) == 1 and sc[0][0] == f"BLITZ_PYRAMID_L{opened_legs + 1}", f"Elvárt BLITZ_PYRAMID_L{opened_legs + 1}, kapott: {sc}"
            new_tk = 200 + opened_legs + 1
            positions.append({"ticket": new_tk, "type": "BUY", "price": cur_px + 5.0, "lot": 0.01, "pnl_usd": 0.0})
            bot_tix.add(new_tk)
            opened_legs += 1
        else:
            assert len(sc) == 0, f"5 láb felett is nyitott volna: {sc}"

    assert opened_legs == 5
    print("  ✅ Test 2 PASS")


def test_3_tiered_peak_and_0453_replay():
    print("── Test 3: +$3 / +$8 / +$18 Lépcsős Csúcsvédelem & 04:53 CET Replay ──")
    # A) Monotonitás & garanciák pásztázása $3.00 .. $40.00 között
    prev_fl = 0.0
    for pk_c in range(300, 4005, 5):
        pk = pk_c / 100.0
        fl, gb, tier = SMCLiveTrader._compute_btc_tiered_trail_floor(pk)
        assert fl >= prev_fl - 1e-9, f"Nem monoton padló pk={pk}: {fl} < {prev_fl}"
        prev_fl = fl
        if pk >= 18.0:
            assert tier == "T3_18+"
            assert pk - fl <= max(1.50, pk * 0.10) + 0.02
        elif pk >= 8.0:
            assert tier == "T2_8+"
            assert pk - fl <= 1.50 + 0.02 and (pk - fl) / pk <= 0.15 + 0.01
        else:
            assert tier == "T1_3+"
            assert pk - fl <= 1.00 + 0.02 and (pk - fl) / pk <= 0.22 + 0.01

    fl_1265, _, _ = SMCLiveTrader._compute_btc_tiered_trail_floor(12.65)
    assert fl_1265 >= 10.75, f"+$12.65 csúcsnál padló < +$10.75: {fl_1265}"
    fl_2000, _, _ = SMCLiveTrader._compute_btc_tiered_trail_floor(20.00)
    assert fl_2000 >= 18.00, f"+$20.00 csúcsnál padló < +$18.00: {fl_2000}"

    # B) Teljes 04:53 CET 27 BUY kézi+bot kosár replay (wingman_mode=True ÉS False esetre is!)
    for w_mode in (True, False):
        sent_cmds = []

        class _MockTrader(SMCLiveTrader):
            def __init__(self):
                self.symbol = "BTCUSD"
                self.strategy_mode = "as_bait"
                self.copilot_cfg = _make_cfg(wingman_mode=w_mode, auto_basket_close=True)
                self.effective_basket_tp = 0.90
                self.tactical_duelist = None
                self.as_bait = SimpleNamespace(
                    is_btc=True, is_eur=False,
                    compute_micro_kinematics=lambda: (0.0, 0.0, 8.0),
                )
                self.mtf_drift = {"bias": "NEUTRAL", "strength": 0.0}
                self.session_pl_trend = "STABIL"
                self._last_meta_pb = {"playbook_id": 3}
                self._last_btc_chain_telemetry = {
                    "doctrine": {"stalemate_sec": 0.0},
                    "l1": {"atr_m1": 35.0, "sig_dir": 1, "comp_score": 0.25},
                    "l2_commander": {"playbook_id": 3, "cmd_dir": 1, "raid_dir": 1, "blitz_trend_dir": 1},
                    "l4_units": {"be_protected_n": 3},
                    "nsa_sigint": {"fresh": True, "obi_5": 0.30, "cvd_15s_btc": 8.0},
                }
                self.last_bid = 47520.0
                self.last_ask = 47525.0
                self.spread = 5.0
                self.lot_size = 0.01
                self.account_balance = 18306.0
                self.account_equity = 18316.31
                self._basket_trail_active = False
                self._basket_trail_peak = 0.0
                self._basket_trail_start_bal = 0.0
                self._basket_trail_start_ts = 0.0
                self._basket_trail_below_since = 0.0
                self._basket_trail_pos_n = 0
                self._btc_basket_min_pl = 0.0
                self._last_basket_close_ts = 0.0
                self._meta_ep_max_dd = 0.0
                self._pending_extra_reward = 0.0
                self._avg_win_basket_pl = 1.20
                self._post_round_wait_until = 0.0
                self._post_close_watch = None
                self.last_signal_time = 0.0
                self.closed_tickets_cooldown = {}
                self.btc_fa_lgbm_mcts_chain = None
                self.strategic_meta = None
                self.grid55_deployed = True
                self.realized_grid_bank = 0.0
                self._bot_opened_tickets = {1001, 1002}
                self._copilot_pending_tickets = set()
                self.live_pendings = []
                # 25 kézi + 2 bot BUY pozíció = 27 pozíció
                self.live_positions = [
                    {"ticket": 2000 + i, "type": "BUY", "price": 47500.0, "lot": 0.01, "pnl_usd": 0.38}
                    for i in range(25)
                ] + [
                    {"ticket": 1001, "type": "BUY", "price": 47490.0, "lot": 0.01, "pnl_usd": 0.41},
                    {"ticket": 1002, "type": "BUY", "price": 47495.0, "lot": 0.01, "pnl_usd": 0.41},
                ]
                self.open_positions_count = 27
                self.total_pos_profit = 10.32
                self.pos_first_seen = {p["ticket"]: 1000.0 for p in self.live_positions}

            def _is_btc_fa_lgbm_mcts_active(self):
                return True

            def _get_directional_consensus(self):
                return "BULLISH", 0.70

            def _get_session_regime(self):
                return {"allow_trail": True}

            def send_ea_command(self, cmd: str):
                sent_cmds.append(cmd)
                return True

            def _record_meta_episode_close(self, *args, **kwargs):
                pass

            def _record_duelist_episode_close(self, *args, **kwargs):
                pass

            def _record_btc_chain_episode_close(self, *args, **kwargs):
                pass

            def _update_auto_sizing_on_close(self, *args, **kwargs):
                pass

        tr = _MockTrader()
        # 1) +$10.32 -> trailing aktiválódik (NEM dobja el $15-ös wave_tp miatt!)
        assert tr._check_basket_tp_or_trail(1010.0) is False
        assert tr._basket_trail_active is True

        # 2) Csúcs +$12.65
        tr.total_pos_profit = 12.65
        tr.last_bid = 47535.0
        for p in tr.live_positions:
            p["pnl_usd"] = round(12.65 / 27.0, 2)
        assert tr._check_basket_tp_or_trail(1012.0) is False
        assert abs(tr._basket_trail_peak - 12.65) < 0.02

        # 3) 2 láb SL-en záródik (+$0.66 + +$0.34 = +$1.00 realizált!), open_pos 27 -> 25
        # Trailing NEM nullázódhat!
        tr.live_positions = tr.live_positions[:-2]
        tr.open_positions_count = 25
        tr.account_balance += 1.00
        tr.total_pos_profit = 11.45
        assert tr._check_basket_tp_or_trail(1014.0) is False
        assert tr._basket_trail_active is True, "L2290 még mindig lenullázta a trailinget!"
        assert tr._basket_trail_peak >= 12.45

        # 4) v6.5 Automatikus Szárnysegéd: szabad úton +$11.05-nél még üldözi a kitörést,
        # de amint ellenállásba ütközik (BSL_SWEEP), azonnal szűkíti a padlót ($11.13) és zár >= +$10.75!
        tr.total_pos_profit = 10.05
        tr.last_bid = 47521.0
        tr._last_btc_chain_telemetry["l2_commander"]["blitz_trend_dir"] = 0
        tr._last_btc_chain_telemetry["l2_commander"]["raid_dir"] = 0
        tr._last_btc_chain_telemetry["l2_commander"]["playbook_id"] = 1
        tr._last_btc_chain_telemetry["l4_units"]["be_protected_n"] = 0
        tr._last_btc_chain_telemetry["nsa_sigint"]["fresh"] = False
        tr.mtf_drift = {"bias": "NEUTRAL", "strength": 0.0}
        tr._get_directional_consensus = lambda: ("BEARISH", 0.70)
        tr.last_smc_sweep = ""
        assert tr._check_basket_tp_or_trail(1015.0) is False  # Szabad úton üldöz!
        tr.last_smc_sweep = "BSL_SWEEP @ 47540"
        closed = tr._check_basket_tp_or_trail(1015.7)
        assert closed is True, "Szárnysegéd ellenállásnál nem zárt azonnal!"
        assert tr.total_pos_profit + 1.00 >= 10.75
        assert "CLOSE_PROFIT" in sent_cmds and "CLOSE_LOSSES" in sent_cmds, f"Nem a teljes kézi+bot kosarat zárta (wingman={w_mode}): {sent_cmds}"

    # C) auto_basket_close=False soha ne zárjon automatikusan
    tr_off = _MockTrader()
    tr_off.copilot_cfg.auto_basket_close = False
    tr_off.total_pos_profit = 25.00
    assert tr_off._check_basket_tp_or_trail(2000.0) is False
    assert len(sent_cmds) >= 2  # csak az előző kör parancsai

    print("  ✅ Test 3 PASS")


def test_4_62dim_model_and_e2e_chain():
    print("── Test 4: 62-dim Fa-LGBM Modell & Teljes Lánc End-to-End ──")
    assert BTC_INTEL_DIM == 62
    cmd = BtcFaLgbmCommander(model_path=DEFAULT_COMMANDER_PKL)
    assert cmd.loaded, f"62-dim modell nem töltődött be: {DEFAULT_COMMANDER_PKL}"
    assert int(cmd.pb_booster.num_feature()) == 62
    assert cmd.sigint_pb_booster is not None, "Hiányzó Phase 3 SIGINT specialista fej!"
    assert int(cmd.sigint_pb_booster.num_feature()) == 62

    chain = BtcFaLgbmMctsChain(symbol="BTCUSD", model_path=DEFAULT_COMMANDER_PKL)
    cfg = _make_cfg(wingman_mode=False)
    sig = _make_sigint(fut_ret_60s=42.0, fut_ret_300s=125.0)

    # Bemelegítő hívás (hideg LightGBM / Numba gyorsítótár)
    _ = chain.step(
        bid=47000.0, ask=47005.0, atr_m1=32.0, sigma=7.5, cur_v=11.0,
        r_15s=14.0, r_1m=40.0, mtf_drift={"bias": "BULLISH", "strength": 0.75},
        smc_bias="BULLISH", cfg=cfg, sigint=sig,
    )
    chain.unit_spearhead.last_exec_ts = 0.0
    chain.unit_ambush.last_place_ts = 0.0

    t0 = time.perf_counter()
    out = chain.step(
        bid=47000.0,
        ask=47005.0,
        atr_m1=32.0,
        sigma=7.5,
        cur_v=11.0,
        r_15s=14.0,
        r_1m=40.0,
        mtf_drift={"bias": "BULLISH", "strength": 0.75},
        smc_bias="BULLISH",
        tra_tcn={"p_long": 0.62, "p_short": 0.18, "p_noise": 0.20, "ts": time.time()},
        cfg=cfg,
        sigint=sig,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    tel = out["telemetry"]
    assert tel["l1"]["intel_dim"] == 62
    assert tel["l2_commander"]["blitz_trend_dir"] == 1
    assert tel["l2_commander"]["latency_ms"] < 2.0, f"L2 túl lassú: {tel['l2_commander']['latency_ms']}ms"
    assert len(out["intel"].vec34) == 62
    print(f"  ✅ Test 4 PASS (L2={tel['l2_commander']['latency_ms']:.3f}ms | Chain={dt_ms:.2f}ms | Cmds={out['commands']})")


def test_5_battlefield_v2_and_neural_ob():
    print("── Test 5: Kézi Szentély + HARD_COUNTER_CUT + Lead-Lag BLITZ + Retrain Védelem + Pure-TCN Neural OB ──")
    cfg = _make_cfg(wingman_mode=False)

    # A) Kézi jegy & kézi pending szentsége wingman_mode=False mellett + HARD_COUNTER_CUT csak bot lábon!
    sig_sell_blitz = _make_sigint(
        fut_ret_60s=-200.0, fut_ret_300s=-300.0, basis_dev_usd=-30.0, basis_delta_5s=-8.0,
        obi_5=-0.50, wall_skew=-0.40, cvd_15s_btc=-18.0,
    )
    intel_sanctity = build_btc_recon_intel(
        bid=46300.0, ask=46305.0, atr_m1=90.0, sigma=18.0, cur_v=-15.0,
        r_15s=-25.0, r_1m=-180.0,
        mtf_drift={"bias": "BEARISH", "strength": 0.70},
        smc_bias="BEARISH",
        live_positions=[
            {"ticket": 101, "type": "BUY", "price": 46515.0, "lot": 0.01, "pnl_usd": -2.15},
            {"ticket": 9001, "type": "BUY", "price": 46550.0, "lot": 0.01, "pnl_usd": -2.50},
        ],
        live_pendings=[
            {"ticket": 501, "order_kind": "BUY_LIMIT", "price": 46200.0, "lot": 0.01},
            {"ticket": 9501, "order_kind": "BUY_LIMIT", "price": 46180.0, "lot": 0.01},
            {"ticket": 9502, "order_kind": "BUY_LIMIT", "price": 46160.0, "lot": 0.01},
            {"ticket": 9503, "order_kind": "BUY_LIMIT", "price": 46140.0, "lot": 0.01},
            {"ticket": 9504, "order_kind": "BUY_LIMIT", "price": 46120.0, "lot": 0.01},
        ],
        bot_opened_tickets={101},
        copilot_pending_tickets={501},
        wingman_mode=False,
        autonomous_allowed=True,
        sigint=sig_sell_blitz,
    )
    # 1. Lead-Lag BLITZ_TREND engedélyezi a -200$/ -300$ zuhanást basis_dev=-30 mellett is!
    b_dir, _, _ = detect_btc_global_trend(intel_sanctity, sig_sell_blitz)
    assert b_dir == -1, f"Lead-Lag BLITZ_TREND nem kapcsolt be -200$/ -300$ esésnél: {b_dir}"

    # 2. Kamu lokális tüske továbbra is blokkolva (|fut_60|<55 és basis_dev=20)
    sig_fake = _make_sigint(fut_ret_60s=30.0, fut_ret_300s=60.0, basis_dev_usd=20.0, basis_delta_5s=4.0)
    b_fake, _, b_stb_fake = detect_btc_global_trend(intel_sanctity, sig_fake)
    assert b_fake == 0 and not b_stb_fake, f"Kamu lokális tüske átjutott: {(b_fake, b_stb_fake)}"

    cmd_out = {"playbook_id": 3, "cmd_dir": -1, "raid_dir": -1, "blitz_trend_dir": -1, "target_units": 4.0}
    mcts_fake = {"defcon": 2, "tactical_arm_id": 2, "cancel_same_pends": True, "prune_tickets": [9001, 101], "counter_traps": []}

    amb = BtcAmbushPendingUnit()
    amb_cmds = amb.plan_commands(intel_sanctity, cmd_out, mcts_fake, cfg, time.time(), sigint=sig_sell_blitz)
    assert all(not c.endswith(("9501", "9502", "9503", "9504")) for _, c in amb_cmds), f"Kézi pendinghez nyúlt wingman=False mellett: {amb_cmds}"
    assert any(tag == "BLITZ_TREND_CLEAN" and c == "CANCEL|501" for tag, c in amb_cmds), f"Bot pendinget nem takarította: {amb_cmds}"

    flank = BtcFlankDefenseUnit()
    fl_cmds = flank.plan_commands(intel_sanctity, cmd_out, mcts_fake, cfg, time.time(), sigint=sig_sell_blitz)
    assert any(tag == "HARD_COUNTER_CUT" and c == "CLOSE_POS|101" for tag, c in fl_cmds), f"HARD_COUNTER_CUT nem vágta a bot -2.15 BUY-t: {fl_cmds}"
    assert all(not c.endswith("9001") for _, c in fl_cmds), f"Kézi pozícióhoz nyúlt a bot: {fl_cmds}"

    # B) maybe_retrain_online alapból tiltva (önmérgezés-védelem)
    cmd_obj = BtcFaLgbmCommander(model_path="/nonexistent.pkl")
    assert cmd_obj.maybe_retrain_online([{"obs34": [0.0] * 62, "y_pb": 1, "y_params": [1, 1, 1, 1, 0.5]} for _ in range(100)]) is False

    # C) Pure-TCN Neural Orderbook Seq Engine < 2.0 ms CPU és érvényes valószínűségek
    assert os.path.exists(DEFAULT_OB_MODEL_PT), f"Hiányzó neurális modell: {DEFAULT_OB_MODEL_PT}"
    eng = BtcOrderbookSeqEngine(model_path=DEFAULT_OB_MODEL_PT)
    assert eng.loaded
    t_base = 1_797_000_000.0
    for s_i in range(45):
        tick = {
            "ts": t_base + s_i,
            "futures_mid": 46500.0 + s_i * 1.5,
            "ic_mid": 46488.0 + s_i * 1.5,
            "ic_bid": 46485.5 + s_i * 1.5,
            "ic_ask": 46490.5 + s_i * 1.5,
            "ic_spread": 5.0,
            "obi_5": 0.30,
            "obi_10": 0.25,
            "wall_skew": 0.20,
            "depth_pull_delta": 0.05,
            "cvd_5s_btc": 6.0,
            "cvd_15s_btc": 14.0,
            "cvd_60s_btc": 30.0,
            "liq_net_30s_usd": 0.0,
            "fresh": True,
        }
        pred = eng.update_and_predict(tick, tick["ts"])
    assert pred["nn_fresh"] is True
    assert 0.0 <= pred["nn_p_buy_60s"] <= 1.0 and 0.0 <= pred["nn_p_sell_60s"] <= 1.0
    assert -1.0 <= pred["nn_edge_60s"] <= 1.0 and -1.0 <= pred["nn_rev_signal"] <= 1.0
    assert pred["latency_ms"] < 2.0, f"Pure-TCN túl lassú CPU-n: {pred['latency_ms']}ms"
    print(f"  ✅ Test 5 PASS (Neural OB CPU={pred['latency_ms']:.3f}ms | edge60={pred['nn_edge_60s']:+.3f} | rev={pred['nn_rev_signal']:+.3f})")


def test_6_high_atr_no_nullszaldo_guards():
    print("── Test 6: High-ATR Nullszaldó-gátak (SL lélegzőtér, War-Chest védelem, Hedge Harvest, Flip Cooldown) ──")
    cfg = _make_cfg(wingman_mode=False)
    sig = _make_sigint(fut_ret_60s=60.0, fut_ret_300s=150.0, basis_dev_usd=2.0, basis_delta_5s=0.5)
    t0 = 1_797_100_000.0

    # 1. High-ATR (180$) mellett +$0.50 ($50 elmozdulás) NEM válthat ki idő előtti SL_SHIELD_BE-t!
    harvest = BtcHarvestTrailUnit()
    cmd_out = {"playbook_id": 3, "cmd_dir": 1, "raid_dir": 1, "blitz_trend_dir": 1, "target_units": 3.0}
    mcts_plan = {"tactical_arm_id": 1, "defcon": 1, "scale_in_dir": 1, "harvest_secure": True, "trail_patience": 0.70}
    intel_50 = build_btc_recon_intel(
        bid=45750.0, ask=45756.0, atr_m1=180.0, sigma=25.0, cur_v=10.0,
        r_15s=12.0, r_1m=45.0, mtf_drift={"bias": "BULLISH", "strength": 0.75},
        live_positions=[{"ticket": 601, "type": "BUY", "price": 45700.0, "lot": 0.01, "pnl_usd": 0.50}],
        bot_opened_tickets={601}, wingman_mode=False, autonomous_allowed=True, sigint=sig, now_ts=t0,
    )
    hc_early = harvest.plan_commands(intel_50, cmd_out, mcts_plan, cfg, t0, sigint=sig)
    assert len(hc_early) == 0, f"High-ATR +$0.50-nél idő előtt rátette az SL-t: {hc_early}"

    # 1b. +$1.75 ($175 elmozdulás) esetén már felhelyezi az SL_SHIELD_BE-t >= $80 lélegzőtérrel
    intel_175 = build_btc_recon_intel(
        bid=45875.0, ask=45881.0, atr_m1=180.0, sigma=25.0, cur_v=12.0,
        r_15s=18.0, r_1m=80.0, mtf_drift={"bias": "BULLISH", "strength": 0.80},
        live_positions=[{"ticket": 601, "type": "BUY", "price": 45700.0, "lot": 0.01, "pnl_usd": 1.75}],
        bot_opened_tickets={601}, wingman_mode=False, autonomous_allowed=True, sigint=sig, now_ts=t0 + 10.0,
    )
    hc_ok = harvest.plan_commands(intel_175, cmd_out, mcts_plan, cfg, t0 + 10.0, sigint=sig)
    assert any(tag == "SL_SHIELD_BE" for tag, _ in hc_ok), f"+$1.75 High-ATR-nél nem tette fel az SL-t: {hc_ok}"
    sl_val = float([c.split("|")[2] for tag, c in hc_ok if tag == "SL_SHIELD_BE"][0])
    assert (45875.0 - sl_val) >= 80.0, f"Túl szűk High-ATR lélegzőtér: bid-sl={45875.0 - sl_val:.2f}"

    # 2. MCTS War-Chest (+$3.00) NEM égetheti el a -$1.20-as (0.67 ATR) zajt
    planner = BtcTacticalMctsPlanner()
    intel_wc = build_btc_recon_intel(
        bid=45600.0, ask=45606.0, atr_m1=180.0, sigma=22.0, cur_v=-8.0,
        r_15s=-15.0, r_1m=-60.0, mtf_drift={"bias": "BEARISH", "strength": 0.70},
        live_positions=[
            {"ticket": 602, "type": "BUY", "price": 45720.0, "lot": 0.01, "pnl_usd": -1.20},
            {"ticket": 603, "type": "BUY", "price": 45650.0, "lot": 0.01, "pnl_usd": -0.50},
        ],
        bot_opened_tickets={602, 603}, wingman_mode=False, autonomous_allowed=True,
        sigint=_make_sigint(fut_ret_60s=-30.0, fut_ret_300s=-70.0), now_ts=t0 + 300.0,
    )
    dp_wc = {"stalemate_sec": 260.0, "balance_war_chest_usd": 3.00, "net_score": 1.0}
    plan_wc = BtcTacticalMctsPlanner.plan(intel_wc, {"playbook_id": 5, "cmd_dir": -1, "raid_dir": 0, "blitz_trend_dir": 0, "target_units": 1.0}, doctrine_pressure=dp_wc)
    assert not plan_wc.get("prune_tickets"), f"War-Chest elégetett egy 0.67 ATR normál zajt: {plan_wc.get('prune_tickets')}"

    # 3. HARVEST_WING NEM vághatja le a +$0.80 fedező nyerőt amíg a -$1.45 másik oldal él (még same_lots > opp_lots esetén sem!)
    intel_hedge = build_btc_recon_intel(
        bid=45680.0, ask=45686.0, atr_m1=180.0, sigma=20.0, cur_v=14.0,
        r_15s=16.0, r_1m=55.0, mtf_drift={"bias": "BULLISH", "strength": 0.75},
        live_positions=[
            {"ticket": 604, "type": "SELL", "price": 45766.0, "lot": 0.02, "pnl_usd": 0.80},
            {"ticket": 605, "type": "BUY", "price": 45825.0, "lot": 0.01, "pnl_usd": -1.45},
        ],
        bot_opened_tickets={604, 605}, wingman_mode=False, autonomous_allowed=True, sigint=sig, now_ts=t0 + 20.0,
    )
    h_wing = harvest.plan_commands(intel_hedge, {"playbook_id": 2, "cmd_dir": 1, "raid_dir": 0, "blitz_trend_dir": 0}, mcts_plan, cfg, t0 + 20.0, sigint=sig)
    assert not any(tag in ("HARVEST_WING", "HARVEST_CLOSE") and c == "CLOSE_POS|604" for tag, c in h_wing), f"Levágta a fedező nyerő lábat: {h_wing}"

    # 4. BtcSpearheadUnit tiltja a gyors (<45s) BUY -> SELL irányváltást
    spear = BtcSpearheadUnit()
    spear.last_exec_ts = t0
    spear.last_mkt_dir = 1
    sig_flip = _make_sigint(fut_ret_60s=-120.0, fut_ret_300s=-200.0, obi_5=-0.45)
    intel_flip = build_btc_recon_intel(
        bid=45600.0, ask=45606.0, atr_m1=180.0, sigma=20.0, cur_v=-12.0,
        r_15s=-15.0, r_1m=-45.0, mtf_drift={"bias": "BEARISH", "strength": 0.75},
        smc_bias="BEARISH", wingman_mode=False, autonomous_allowed=True,
        sigint=sig_flip, now_ts=t0 + 25.0,
    )
    sp_flip = spear.plan_commands(
        intel_flip, {"playbook_id": 3, "cmd_dir": -1, "raid_dir": -1, "blitz_trend_dir": -1, "target_units": 3.0},
        {"scale_in_dir": -1}, cfg, t0 + 25.0, sigint=sig_flip,
    )
    assert len(sp_flip) == 0, f"Túl gyors (25s) ellenirányú nyitás átment: {sp_flip}"

    # 5. Kézi pozíció/pending védelme: _trigger_arena_loss_reset és _close_basket_orders_safe SOHA nem küldhet CEASE_FIRE-t!
    sent_cease = []

    class _MockSafeTrader(SMCLiveTrader):
        def __init__(self):
            self.symbol = "BTCUSD"
            self.strategy_mode = "as_bait"
            self.copilot_cfg = SimpleNamespace(wingman_mode=False, arena_reset_loss=-10.0)
            self._bot_opened_tickets = {701}
            self._copilot_pending_tickets = {801}
            self.live_positions = [
                {"ticket": 701, "type": "SELL", "price": 45674.0, "lot": 0.04, "pnl_usd": -10.50},
                {"ticket": 901, "type": "SELL", "price": 45748.0, "lot": 0.08, "pnl_usd": 17.00},
                {"ticket": 902, "type": "SELL", "price": 45668.0, "lot": 0.01, "pnl_usd": -1.00},
            ]
            self.live_pendings = [
                {"ticket": 801, "order_kind": "BUY_LIMIT", "price": 45550.0, "lot": 0.01},
                {"ticket": 9801, "order_kind": "SELL_LIMIT", "price": 45760.0, "lot": 0.02},
            ]
            self.open_positions_count = 3
            self.total_pos_profit = 5.50
            self.account_equity = 18190.0
            self._last_basket_close_ts = 0.0
            self._pending_extra_reward = 0.0
            self.wrong_dir_penalty_total = 0.0
            self.safety_cuts_count = 0
            self.grid55_deployed = True
            self.realized_grid_bank = 0.0
            self.closed_tickets_cooldown = {}
            self.tactical_duelist = None

        def _is_btc_fa_lgbm_mcts_active(self):
            return False

        def send_ea_command(self, cmd: str):
            sent_cease.append(cmd)
            return True

        def _log_decision_event(self, *args, **kwargs):
            pass

    st = _MockSafeTrader()
    assert st._trigger_arena_loss_reset(t0 + 50.0) is True
    assert "CEASE_FIRE" not in sent_cease, f"Kézi pozíciók mellett CEASE_FIRE ment: {sent_cease}"
    assert "CLOSE_POS|701" in sent_cease and "CANCEL|801" in sent_cease
    assert all(not any(x in c for x in ("901", "902", "9801")) for c in sent_cease), f"Kézi jegyhez nyúlt: {sent_cease}"

    sent_cease.clear()
    st._copilot_pending_tickets = {802}
    st.live_pendings = [
        {"ticket": 802, "order_kind": "BUY_LIMIT", "price": 45540.0, "lot": 0.01},
        {"ticket": 9802, "order_kind": "SELL_LIMIT", "price": 45770.0, "lot": 0.02},
    ]
    st._close_basket_orders_safe(True, keep_counter_pends=True, win_dir=1)
    assert "CEASE_FIRE" not in sent_cease and "CLOSE_PENDINGS" not in sent_cease, f"Tiltott tömegzárás ment: {sent_cease}"
    assert "CANCEL|802" in sent_cease and "CANCEL|9802" not in sent_cease
    print("  ✅ Test 6 PASS")


def test_7_deep_l2_30dim_and_anti_trap():
    print("── Test 7: 30-dim Mély-L2 TCN + 18-dim Fallback + Anti-Trap Veto + High-Lot Debounce ──")
    assert OB_SEQ_DIM == 30, f"OB_SEQ_DIM nem 30: {OB_SEQ_DIM}"
    eng30 = BtcOrderbookSeqEngine(model_path=DEFAULT_OB_MODEL_PT)
    assert eng30.loaded and eng30.model_in_dim == 30, f"Nem 30-dim modell töltődött be: {eng30.model_in_dim}"

    t0 = 1_797_200_000.0
    pred30 = {}
    for s_i in range(40):
        tick = {
            "ts": t0 + s_i,
            "futures_mid": 44500.0 + s_i * 1.2,
            "ic_mid": 44492.0 + s_i * 1.2,
            "ic_bid": 44489.5 + s_i * 1.2,
            "ic_ask": 44494.5 + s_i * 1.2,
            "ic_spread": 5.0,
            "obi_5": 0.25,
            "obi_10": 0.20,
            "wall_skew": 0.15,
            "depth_pull_delta": 0.05,
            "cvd_5s_btc": 5.0,
            "cvd_15s_btc": 12.0,
            "cvd_60s_btc": 24.0,
            "liq_net_30s_usd": 0.0,
            "obi_0_25": 0.22,
            "obi_25_150": 0.18,
            "obi_150_500": 0.25,
            "obi_500_1200": 0.15,
            "deep_book_skew": 0.20,
            "deep_wall_skew": 0.12,
            "deep_bid_btc_500": 14.0,
            "deep_ask_btc_500": 6.0,
            "whale_bid_usd": 450000.0,
            "whale_ask_usd": 180000.0,
            "whale_bid_dist_usd": 45.0,
            "whale_ask_dist_usd": 160.0,
            "absorption_score": 0.28,
            "spoof_pull_score": -0.10,
            "max_depth_usd": 4500000.0,
            "fresh": True,
        }
        pred30 = eng30.update_and_predict(tick, tick["ts"])
    assert pred30["nn_fresh"] is True
    assert -1.0 <= pred30["nn_edge_180s"] <= 1.0 and -1.0 <= pred30["nn_edge_300s"] <= 1.0
    assert pred30["latency_ms"] < 2.0, f"30-dim Pure-TCN túl lassú CPU-n: {pred30['latency_ms']}ms"

    # Régi 18-dim backward-kompatibilis betöltés ellenőrzése
    bak_18 = "/data/LGBM_copilot/models/btc_ob_seq_net_shallow18.pt.bak"
    if os.path.exists(bak_18):
        eng18 = BtcOrderbookSeqEngine(model_path=bak_18)
        assert eng18.loaded and eng18.model_in_dim == 18, f"18-dim backup fallback hibás: {eng18.model_in_dim}"
        pred18 = {}
        for s_i in range(35):
            pred18 = eng18.update_and_predict(
                {"ts": t0 + s_i, "futures_mid": 44500.0, "ic_mid": 44492.0, "ic_bid": 44489.5, "ic_ask": 44494.5, "ic_spread": 5.0, "fresh": True},
                t0 + s_i,
            )
        assert pred18["nn_fresh"] is True

    # L4 Anti-Trap Veto friss 1. lábra (nn_edge_180s ellentétes <= -0.22 és Mély-L2 trap)
    unit = BtcSpearheadUnit()
    cfg = _make_cfg(wingman_mode=False)
    cmd_buy = {"playbook_id": 3, "cmd_dir": 1, "raid_dir": 1, "blitz_trend_dir": 1, "target_units": 3.0}
    mcts_buy = {"tactical_arm_id": 1, "defcon": 1, "scale_in_dir": 1}

    sig_clean = _make_sigint(fut_ret_60s=55.0, fut_ret_300s=130.0)
    sig_clean.update({
        "obi_0_25": 0.20, "obi_150_500": 0.28, "deep_bid_btc_500": 14.0, "deep_ask_btc_500": 5.0, "spoof_pull_score": -0.10,
    })
    intel_empty = build_btc_recon_intel(
        bid=44500.0, ask=44505.0, atr_m1=35.0, sigma=6.0, cur_v=8.0,
        r_15s=12.0, r_1m=40.0, mtf_drift={"bias": "BULLISH", "strength": 0.75},
        live_positions=[], bot_opened_tickets=set(), wingman_mode=False, autonomous_allowed=True,
        sigint=sig_clean, now_ts=t0 + 100.0,
    )
    cmds_nn_block = unit.plan_commands(
        intel_empty, cmd_buy, mcts_buy, cfg, t0 + 100.0, sigint=sig_clean,
        nn_ob={"nn_fresh": True, "nn_edge_180s": -0.35, "nn_rev_signal": 0.0},
    )
    assert not any("MARKET_BUY" in c for _, c in cmds_nn_block), f"Ellenoldali nn_edge_180s=-0.35 nem blokkolta a friss 1. lábat: {cmds_nn_block}"

    sig_trap = dict(sig_clean)
    sig_trap.update({"obi_0_25": 0.48, "obi_150_500": -0.15, "deep_bid_btc_500": 4.0, "deep_ask_btc_500": 14.0})
    cmds_l2_block = unit.plan_commands(
        intel_empty, cmd_buy, mcts_buy, cfg, t0 + 105.0, sigint=sig_trap,
        nn_ob={"nn_fresh": True, "nn_edge_180s": 0.10, "nn_rev_signal": 0.0},
    )
    assert not any("MARKET_BUY" in c for _, c in cmds_l2_block), f"Sekély-vs-Mély csapda nem blokkolta az 1. lábat: {cmds_l2_block}"

    cmds_ok = unit.plan_commands(
        intel_empty, cmd_buy, mcts_buy, cfg, t0 + 110.0, sigint=sig_clean,
        nn_ob={"nn_fresh": True, "nn_edge_180s": 0.28, "nn_rev_signal": 0.15},
    )
    assert any("MARKET_BUY" in c for _, c in cmds_ok), f"Tiszta Deep-L2 megerősítésnél sem nyitott 1. lábat: {cmds_ok}"

    # High-lot (> 0.08 lot) T1_3+ 1.8s debounce ellenőrzése
    deb_cmds = []

    class _MockHighLotTrader(SMCLiveTrader):
        def __init__(self):
            self.symbol = "BTCUSD"
            self.strategy_mode = "hybrid"
            self.lot_size = 0.01
            self.effective_basket_tp = 0.90
            self.copilot_cfg = _make_cfg(wingman_mode=False, auto_basket_close=True)
            self.tactical_duelist = None
            self.as_bait = SimpleNamespace(
                is_btc=True, is_eur=False,
                compute_micro_kinematics=lambda: (0.0, 0.0, 8.0),
            )
            self.session_pl_trend = "NÖVEKSZIK"
            self.mtf_drift = {"bias": "NEUTRAL", "strength": 0.0}
            self.account_balance = 10000.0
            self.account_equity = 10003.40
            self.last_bid = 44600.0
            self.last_ask = 44605.0
            self.spread = 5.0
            self._last_meta_pb = {"playbook_id": 1}
            self._last_btc_chain_telemetry = {
                "doctrine": {"stalemate_sec": 0.0},
                "l1": {"sig_dir": -1, "comp_score": 0.25, "atr_m1": 35.0},
                "l2_commander": {"playbook_id": 1, "cmd_dir": -1, "blitz_trend_dir": 1, "raid_dir": 0},
                "l4_units": {"be_protected_n": 0},
                "nsa_sigint": {"fresh": True, "obi_5": 0.30, "cvd_15s_btc": 8.0},
            }
            self._basket_trail_active = True
            self._basket_trail_peak = 4.50
            self._basket_trail_start_bal = 10000.0
            self._basket_trail_start_ts = 1000.0
            self._basket_trail_pos_n = 4
            self._basket_trail_below_since = 0.0
            self._btc_basket_min_pl = 0.0
            self._last_basket_close_ts = 0.0
            self._meta_ep_max_dd = 0.0
            self._pending_extra_reward = 0.0
            self._avg_win_basket_pl = 1.20
            self._post_round_wait_until = 0.0
            self._post_close_watch = None
            self.last_signal_time = 0.0
            self.closed_tickets_cooldown = {}
            self.btc_fa_lgbm_mcts_chain = None
            self.strategic_meta = None
            self.grid55_deployed = True
            self.realized_grid_bank = 0.0
            self.live_positions = [
                {"ticket": 500 + i, "type": "BUY", "price": 44500.0, "lot": 0.03, "pnl_usd": 0.85}
                for i in range(4)  # 0.12 lot > 0.08
            ]
            self.live_pendings = []
            self._bot_opened_tickets = {500, 501, 502, 503}
            self._copilot_pending_tickets = set()
            self.open_positions_count = 4
            self.total_pos_profit = 3.40  # T1_3+ padló = 4.50 - 0.99 = 3.51; 3.40 >= 3.51 - 1.25
            self.pos_first_seen = {p["ticket"]: 1000.0 for p in self.live_positions}

        def _is_btc_fa_lgbm_mcts_active(self):
            return True

        def _get_directional_consensus(self):
            return "BEARISH", 0.65

        def _get_session_regime(self):
            return {"allow_trail": True}

        def send_ea_command(self, cmd: str):
            deb_cmds.append(cmd)
            return True

        def _record_meta_episode_close(self, *args, **kwargs):
            pass

        def _record_duelist_episode_close(self, *args, **kwargs):
            pass

        def _record_btc_chain_episode_close(self, *args, **kwargs):
            pass

        def _update_auto_sizing_on_close(self, *args, **kwargs):
            pass

    hl_tr = _MockHighLotTrader()
    assert hl_tr._check_basket_tp_or_trail(1020.0) is False  # start 1.8s debounce (dt=0)
    assert hl_tr._check_basket_tp_or_trail(1021.5) is False  # dt=1.5s < 1.8s (high-lot strong hold)
    assert hl_tr._check_basket_tp_or_trail(1021.9) is True   # dt=1.9s >= 1.8s -> zár
    assert "CLOSE_PROFIT" in deb_cmds

    print(f"  ✅ Test 7 PASS (30-dim TCN CPU={pred30['latency_ms']:.3f}ms | edge180={pred30['nn_edge_180s']:+.3f} | edge300={pred30['nn_edge_300s']:+.3f})")


def test_8_hysteresis_and_execution_coherence():
    print("── Test 8: L2 Gentle 6s Tie-Breaker + Papír-Dunkirk Csak-Kijelző Coherencia + WingPends ──")
    cmd = BtcFaLgbmCommander(model_path=DEFAULT_COMMANDER_PKL)
    assert cmd.loaded

    # A) 2%-os valószínűség-oszcilláció alatt < 6s-ig zárolva marad CRECY_AMBUSH-ban, >= 6s után kiold, HMM sokk vagy DUNKIRK azonnal áttöri
    class _OscBooster:
        def __init__(self):
            self.step_i = 0

        def num_feature(self):
            return BTC_INTEL_DIM

        def predict(self, x, num_threads=1):
            self.step_i += 1
            if self.step_i == 1:
                return np.array([[0.05, 0.42, 0.39, 0.08, 0.01, 0.05]], dtype=np.float64)
            return np.array([[0.05, 0.40, 0.42, 0.07, 0.01, 0.05]], dtype=np.float64)

    cmd_osc = BtcFaLgbmCommander(model_path="/nonexistent.pkl")
    cmd_osc.pb_booster = _OscBooster()
    cmd_osc.pb_classes_ = np.arange(6, dtype=np.int64)
    cmd_osc.loaded = True

    t0 = 1_797_300_000.0
    intel_open = build_btc_recon_intel(
        bid=44600.0, ask=44605.0, atr_m1=50.0, sigma=8.0, cur_v=2.0,
        live_positions=[{"ticket": 801, "type": "BUY", "price": 44640.0, "lot": 0.01, "pnl_usd": -0.40}],
        bot_opened_tickets={801}, wingman_mode=False, autonomous_allowed=True, now_ts=t0,
    )
    d1 = cmd_osc.decide(intel_open, now_ts=t0)
    assert d1["playbook"] == "CRECY_AMBUSH" and d1["hysteresis_held"] is False

    # +4s múlva csak 2% előnnyel vezet CANNAE -> <6s tie-breaker tartja CRECY_AMBUSH-ban!
    d2 = cmd_osc.decide(intel_open, now_ts=t0 + 4.0)
    assert d2["playbook"] == "CRECY_AMBUSH" and d2["raw_playbook"] == "CANNAE_FLANK"
    assert d2["hysteresis_held"] is True, f"Nem tartotta meg a 6s tie-breaker: {d2}"

    # +7s múlva (>=6s) átengedheti CANNAE_FLANK-ra
    d3 = cmd_osc.decide(intel_open, now_ts=t0 + 7.0)
    assert d3["playbook"] == "CANNAE_FLANK" and d3["hysteresis_held"] is False, f"6s után nem oldott ki: {d3}"

    # Azonnali vészfék (DUNKIRK=5 vagy HMM_SHOCK) <6s-en belül is azonnal áttöri a zárat
    class _UrgentDunkirkBooster:
        def num_feature(self):
            return BTC_INTEL_DIM

        def predict(self, x, num_threads=1):
            return np.array([[0.05, 0.15, 0.35, 0.05, 0.00, 0.40]], dtype=np.float64)

    cmd_osc.pb_booster = _UrgentDunkirkBooster()
    d4 = cmd_osc.decide(intel_open, now_ts=t0 + 9.0)
    assert d4["playbook"] == "DUNKIRK_EVACUATE" and d4["hysteresis_held"] is False

    # B) L3 Papír-Dunkirk jelző + védelem (cancel_same_pends=True megmarad!) + L5 AZINCOURT_HOLD kijelzés & wing_pends tisztaság
    intel_paper = build_btc_recon_intel(
        bid=44600.0, ask=44605.0, atr_m1=60.0, sigma=8.0, cur_v=0.5,
        live_positions=[{"ticket": 803, "type": "BUY", "price": 44665.0, "lot": 0.01, "pnl_usd": -0.65}],
        live_pendings=[{"ticket": 901, "order_kind": "BUY_LIMIT", "price": 44500.0, "lot": 0.01}],
        bot_opened_tickets={803},
        copilot_pending_tickets={901, 9991, 9992, 9993},
        wingman_mode=False, autonomous_allowed=True, now_ts=t0 + 30.0,
    )
    mcts_paper = BtcTacticalMctsPlanner.plan(
        intel_paper,
        {"playbook_id": 5, "cmd_dir": 1, "raid_dir": 0, "blitz_trend_dir": 0, "target_units": 1.5, "trap_units": 2.0, "same_pend_units": 0.0, "dist_atr_mult": 1.2, "trail_patience": 0.5},
        n_rollouts=64,
    )
    assert mcts_paper["paper_dunkirk_demoted"] is True, f"Papír-Dunkirk nem jelzett: {mcts_paper}"
    assert mcts_paper["cancel_same_pends"] is True, "Papír-Dunkirk jelző mellett sem szabad kikapcsolni a cancel_same_pends védelmet!"

    class _StrictDunkirkBooster:
        def num_feature(self):
            return BTC_INTEL_DIM

        def predict(self, x, num_threads=1):
            return np.array([[0.01, 0.02, 0.03, 0.02, 0.00, 0.92]], dtype=np.float64)

    chain = BtcFaLgbmMctsChain(symbol="BTCUSD", model_path=DEFAULT_COMMANDER_PKL)
    chain.nn_ob_use_in_decisions = False
    chain.commander.pb_booster = _StrictDunkirkBooster()
    chain.commander.sigint_pb_booster = None
    chain.commander.pb_classes_ = np.arange(6, dtype=np.int64)
    chain.commander.loaded = True
    cfg = _make_cfg(wingman_mode=False)
    out = chain.step(
        bid=44600.0, ask=44605.0, atr_m1=60.0, sigma=8.0, cur_v=0.5,
        live_positions=[{"ticket": 803, "type": "BUY", "price": 44665.0, "lot": 0.01, "pnl_usd": -0.65}],
        live_pendings=[{"ticket": 901, "order_kind": "BUY_LIMIT", "price": 44500.0, "lot": 0.01}],
        bot_opened_tickets={803},
        copilot_pending_tickets={901, 9991, 9992, 9993},
        cfg=cfg, now_ts=t0 + 35.0, sigint=_make_sigint(fut_ret_60s=5.0, fut_ret_300s=10.0, obi_5=0.05, fresh=True),
    )
    tel = out["telemetry"]
    assert tel["l3_mcts"]["paper_dunkirk_demoted"] is True
    assert tel["l2_commander"]["playbook"] == "AZINCOURT_HOLD", f"Papír-Dunkirk nem AZINCOURT_HOLD kijelzésre váltott: {tel['l2_commander']}"
    assert bool(tel["l4_units"].get("exec_status")), "Hiányzó exec_status!"
    assert out["wingman_compat"]["wing_pends"] == 1, f"Szellem wing_pends nem tisztult: {out['wingman_compat']}"
    print(f"  ✅ Test 8 PASS (pb={tel['l2_commander']['playbook']} | exec={tel['l4_units']['exec_status']} | wing_pends={out['wingman_compat']['wing_pends']})")


def test_9_pyramid_trap_anchor_and_intent_slippage():
    print("── Test 9: Piramis Mély-L2 Csapda-Vétó + BE-SL Horgony + MIN_LOSS Támogatás + BTC Csúszás + Bálna Fal HUD ──")
    import ast
    tv_path = os.path.join(SRC_DIR, "tv_chart_standalone.py")
    with open(tv_path, "r", encoding="utf-8") as _f:
        _tv_src = _f.read()
    _mod = ast.parse(_tv_src)
    _fn_node = next(n for n in _mod.body if isinstance(n, ast.FunctionDef) and n.name == "format_commander_hud_html")
    _ns = {"time": time, "Dict": __import__("typing").Dict, "Any": __import__("typing").Any, "Optional": __import__("typing").Optional}
    exec(compile(ast.Module(body=[_fn_node], type_ignores=[]), tv_path, "exec"), _ns)
    format_commander_hud_html = _ns["format_commander_hud_html"]

    cfg = _make_cfg(wingman_mode=False)
    t0 = 1_797_400_000.0
    sig_base = _make_sigint(fut_ret_60s=50.0, fut_ret_300s=130.0)
    sig_base.update({
        "ic_mid": 45290.0,
        "obi_0_25": 0.15,
        "obi_150_500": 0.25,
        "deep_bid_btc_500": 1800.0,
        "deep_ask_btc_500": 1100.0,
        "whale_bid_usd": 9_500_000.0,
        "whale_bid_dist_usd": 90.0,
        "whale_ask_usd": 31_400_000.0,
        "whale_ask_dist_usd": 350.0,
        "spoof_pull_score": 0.0,
    })

    # 1. Piramis 2. láb (1. láb már BE-védett +$0.80) BLOKKOLVA ha nn_edge_180s=-0.43 VAGY mély ASK fal áll fent
    unit = BtcSpearheadUnit()
    cmd_buy = {"playbook_id": 3, "cmd_dir": 1, "raid_dir": 1, "blitz_trend_dir": 1, "target_units": 4.0}
    mcts_buy = {"tactical_arm_id": 1, "defcon": 1, "scale_in_dir": 1}
    intel_pyr = build_btc_recon_intel(
        bid=45290.0, ask=45295.0, atr_m1=40.0, sigma=8.0, cur_v=12.0,
        r_15s=14.0, r_1m=45.0, mtf_drift={"bias": "BULLISH", "strength": 0.85},
        live_positions=[{"ticket": 1101, "type": "BUY", "price": 45210.0, "lot": 0.01, "pnl_usd": 0.80}],
        bot_opened_tickets={1101}, wingman_mode=False, autonomous_allowed=True,
        sigint=sig_base, now_ts=t0,
    )
    blk_nn = unit.plan_commands(
        intel_pyr, cmd_buy, mcts_buy, cfg, t0, sigint=sig_base, be_protected_tks={1101},
        nn_ob={"nn_fresh": True, "nn_edge_180s": -0.43, "nn_rev_signal": -0.10},
    )
    assert not any("MARKET_BUY" in c for _, c in blk_nn), f"Piramis 2. lábra átment nn_edge_180s=-0.43 mellett: {blk_nn}"

    sig_wall = dict(sig_base)
    sig_wall.update({"obi_0_25": 0.22, "obi_150_500": -0.64, "deep_bid_btc_500": 1493.0, "deep_ask_btc_500": 2402.0})
    blk_wall = unit.plan_commands(
        intel_pyr, cmd_buy, mcts_buy, cfg, t0 + 5.0, sigint=sig_wall, be_protected_tks={1101},
        nn_ob={"nn_fresh": True, "nn_edge_180s": -0.10, "nn_rev_signal": 0.0},
    )
    assert not any("MARKET_BUY" in c for _, c in blk_wall), f"Piramis 2. lábra átment 2402 BTC ASK falnál: {blk_wall}"

    ok_pyr = unit.plan_commands(
        intel_pyr, cmd_buy, mcts_buy, cfg, t0 + 10.0, sigint=sig_base, be_protected_tks={1101},
        nn_ob={"nn_fresh": True, "nn_edge_180s": 0.18, "nn_rev_signal": 0.05},
    )
    assert any("MARKET_BUY" in c for _, c in ok_pyr), f"Tiszta piramis 2. láb nem nyílt meg: {ok_pyr}"

    # 2. BE-védett vezérlábat NEM zárhatja le HARVEST_CLOSE aprópénzért (+$0.95), ha MTF >= 0.70 és nn_edge_180s > -0.25
    harv = BtcHarvestTrailUnit()
    harv.be_protected_tks.add(1101)
    harv.last_sl_by_tk[1101] = (45240.0, t0)
    intel_harv = build_btc_recon_intel(
        bid=45305.0, ask=45310.0, atr_m1=40.0, sigma=8.0, cur_v=5.0,
        r_15s=6.0, r_1m=20.0, mtf_drift={"bias": "BULLISH", "strength": 0.90},
        live_positions=[{"ticket": 1101, "type": "BUY", "price": 45210.0, "lot": 0.01, "pnl_usd": 0.95}],
        bot_opened_tickets={1101}, wingman_mode=False, autonomous_allowed=True,
        sigint=_make_sigint(fut_ret_60s=20.0, fut_ret_300s=40.0, fresh=False), now_ts=t0 + 20.0,
    )
    h_cmds = harv.plan_commands(
        intel_harv,
        {"playbook_id": 4, "cmd_dir": 1, "raid_dir": 0, "blitz_trend_dir": 0},
        {"harvest_secure": True, "trail_patience": 0.65, "defcon": 1, "tactical_arm_id": 4},
        cfg, t0 + 20.0, sigint=None,
        nn_ob={"nn_fresh": True, "nn_edge_180s": 0.15},
    )
    assert not any(tag == "HARVEST_CLOSE" for tag, _ in h_cmds), f"HARVEST_CLOSE elvágta a BE-védett vezérlábat: {h_cmds}"

    # 3. MIN_LOSS_EXIT NE dobja ki -$0.03-on a támogató lábat közvetlenül kitörés előtt (MTF>=0.65 + TCN30>=0.12)
    harv2 = BtcHarvestTrailUnit()
    harv2.first_seen_by_tk[1102] = t0
    harv2.min_pnl_by_tk[1102] = -0.60
    intel_sup = build_btc_recon_intel(
        bid=45209.0, ask=45214.0, atr_m1=40.0, sigma=8.0, cur_v=4.0,
        mtf_drift={"bias": "BULLISH", "strength": 0.85},
        live_positions=[{"ticket": 1102, "type": "BUY", "price": 45212.0, "lot": 0.01, "pnl_usd": -0.03}],
        bot_opened_tickets={1102}, wingman_mode=False, autonomous_allowed=True, now_ts=t0 + 260.0,
    )
    m_cmds = harv2.plan_commands(
        intel_sup, {"playbook_id": 5, "cmd_dir": 1, "raid_dir": 0, "blitz_trend_dir": 0},
        {"defcon": 2, "tactical_arm_id": 5, "harvest_secure": False, "trail_patience": 0.50},
        cfg, t0 + 260.0, nn_ob={"nn_fresh": True, "nn_edge_180s": 0.16},
    )
    assert not any(tag == "MIN_LOSS_EXIT" for tag, _ in m_cmds), f"MIN_LOSS_EXIT kidobta a támogatott hátvédet: {m_cmds}"

    # 4. _match_intent_lot BTC $95 piaci csúszás felismerés (45305 -> 45401)
    class _MockSlipTrader(SMCLiveTrader):
        def __init__(self):
            self.as_bait = SimpleNamespace(is_btc=True, is_eur=False)
            self.last_atr_m1 = 55.0
            self.lot_size = 0.01
            self._recent_order_intents = [
                {"ts": t0, "side": "BUY", "price": 45305.0, "lot": 0.01, "kind": "MARKET", "used": False}
            ]
            self._last_intent_matched = False

    st_s = _MockSlipTrader()
    lot_m = st_s._match_intent_lot("BUY", 45401.26, t0 + 1.2, is_pending=False)
    assert st_s._last_intent_matched is True and abs(lot_m - 0.01) < 1e-6, "BTC $95 piaci csúszás nem párosult!"

    # 5. HUD Bálna Fal kijelzés
    hud = format_commander_hud_html({
        "timestamp": time.time(),
        "btc_fa_lgbm_mcts": {
            "l2_commander": {"playbook": "BLITZ_SPEARHEAD", "confidence": 0.52, "cmd_dir": 1, "blitz_trend_dir": 0},
            "l4_units": {"exec_status": "VÁR: 1. láb BE-SL pajzsra"},
            "l1": {"mh_ret_vw": 0.1},
            "nn_ob": {"nn_fresh": True, "nn_edge_180s": 0.20, "nn_edge_300s": 0.18, "latency_ms": 1.2},
            "nsa_sigint": sig_base,
        },
        "mtf_drift": {"bias": "BULLISH", "m5": 1.0, "m15": 1.0, "m30": 1.0},
    })
    assert "🟢BID:45200($9.5M)" in hud and "🔴ASK:45640($31.4M)" in hud, f"Hiányzó Bálna Fal HUD: {hud}"
    print("  ✅ Test 9 PASS")


def test_10_wall_pull_deception_hold():
    print("── Test 10: 12s Bálna Fal-Elrántás Félrevezetés-Kivárás + L5 Telemetria + HUD Visszaszámláló ──")
    import ast
    tv_path = os.path.join(SRC_DIR, "tv_chart_standalone.py")
    with open(tv_path, "r", encoding="utf-8") as _f:
        _tv_src = _f.read()
    _mod = ast.parse(_tv_src)
    _fn_node = next(n for n in _mod.body if isinstance(n, ast.FunctionDef) and n.name == "format_commander_hud_html")
    _ns = {"time": time, "Dict": __import__("typing").Dict, "Any": __import__("typing").Any, "Optional": __import__("typing").Optional}
    exec(compile(ast.Module(body=[_fn_node], type_ignores=[]), tv_path, "exec"), _ns)
    format_commander_hud_html = _ns["format_commander_hud_html"]

    cfg = _make_cfg(wingman_mode=False)
    t0 = 1_797_500_000.0
    unit = BtcSpearheadUnit()
    cmd_buy = {"playbook_id": 3, "cmd_dir": 1, "raid_dir": 1, "blitz_trend_dir": 0, "target_units": 3.0}
    mcts_buy = {"tactical_arm_id": 1, "defcon": 1, "scale_in_dir": 1}

    # 1. Közeli ASK bálnafal ($25M @ +$180) majd hirtelen elrántva ($8M) -> 12s BUY kivárás aktiválódik
    sig_big = _make_sigint(fut_ret_60s=35.0, fut_ret_300s=80.0)
    sig_big.update({"whale_ask_usd": 25_000_000.0, "whale_ask_dist_usd": 180.0, "whale_bid_usd": 9_000_000.0, "whale_bid_dist_usd": 110.0})
    intel_empty = build_btc_recon_intel(
        bid=45200.0, ask=45205.0, atr_m1=40.0, sigma=8.0, cur_v=10.0,
        r_15s=12.0, r_1m=35.0, mtf_drift={"bias": "BULLISH", "strength": 0.85},
        live_positions=[], bot_opened_tickets=set(), wingman_mode=False, autonomous_allowed=True,
        sigint=sig_big, now_ts=t0,
    )
    unit._update_deception_radar(sig_big, t0)

    sig_pulled = dict(sig_big)
    sig_pulled.update({"whale_ask_usd": 8_000_000.0, "whale_ask_dist_usd": 220.0})
    blk_cmds = unit.plan_commands(intel_empty, cmd_buy, mcts_buy, cfg, t0 + 2.0, sigint=sig_pulled)
    assert not any("MARKET_BUY" in c for _, c in blk_cmds), f"Közeli fal elrántás után <12s-ig engedte a BUY-t: {blk_cmds}"
    assert unit.last_deception_status["active_buy_hold_s"] >= 9.0
    assert unit.last_deception_status["flicker_ask_5m"] >= 1

    # BLITZ_TREND-et (erős globális áttörés) NEM blokkolja a kivárás!
    cmd_blitz = {"playbook_id": 3, "cmd_dir": 1, "raid_dir": 1, "blitz_trend_dir": 1, "target_units": 5.0}
    blitz_cmds = unit.plan_commands(intel_empty, cmd_blitz, mcts_buy, cfg, t0 + 4.0, sigint=sig_pulled)
    assert any("MARKET_BUY" in c for _, c in blitz_cmds), f"BLITZ_TREND-et is blokkolta a kivárás: {blitz_cmds}"

    # >=12s elteltével normál állásban is felold (t0+4 + 12s = t0+16 után -> t0+17)
    unit.last_exec_ts = 0.0
    ok_after = unit.plan_commands(intel_empty, cmd_buy, mcts_buy, cfg, t0 + 17.0, sigint=sig_pulled)
    assert any("MARKET_BUY" in c for _, c in ok_after), f"12s kivárás letelte után sem oldott fel: {ok_after}"

    # 2. Távoli ASK fal ($32M @ +$380 -> $8M): UI villogás & ui_pull_hold_s aktív, de közeli MARKET_BUY mehet!
    u2 = BtcSpearheadUnit()
    sig_far = dict(sig_big)
    sig_far.update({"whale_ask_usd": 32_000_000.0, "whale_ask_dist_usd": 380.0})
    u2._update_deception_radar(sig_far, t0)
    sig_far_pull = dict(sig_far)
    sig_far_pull.update({"whale_ask_usd": 8_000_000.0, "whale_ask_dist_usd": 420.0})
    far_cmds = u2.plan_commands(intel_empty, cmd_buy, mcts_buy, cfg, t0 + 2.0, sigint=sig_far_pull)
    assert u2.last_deception_status["active_buy_hold_s"] == 0.0
    assert u2.last_deception_status["ui_pull_hold_s"] > 0.0
    assert any("MARKET_BUY" in c for _, c in far_cmds), f"Távoli $380 fal miatt blokkolta a közeli belépést: {far_cmds}"

    # 3. L5 telemetria + exec_status + HUD visszaszámláló
    chain = BtcFaLgbmMctsChain(symbol="BTCUSD", model_path=DEFAULT_COMMANDER_PKL)
    chain.unit_spearhead._update_deception_radar(sig_big, t0)
    chain.unit_spearhead.last_exec_ts = t0
    out = chain.step(
        bid=45200.0, ask=45205.0, atr_m1=40.0, sigma=8.0, cur_v=1.0,
        mtf_drift={"bias": "NEUTRAL", "strength": 0.1},
        cfg=cfg, now_ts=t0 + 2.0, sigint=sig_pulled,
    )
    tel_l4 = out["telemetry"]["l4_units"]
    assert "deception" in tel_l4 and tel_l4["deception"]["active_buy_hold_s"] > 0.0
    if tel_l4["cmd_count"] == 0:
        assert "FÉLREVEZETÉS KIVÁRÁS" in tel_l4["exec_status"], f"Nem jelent meg az exec_status kivárás: {tel_l4}"

    hud = format_commander_hud_html({
        "timestamp": time.time(),
        "btc_fa_lgbm_mcts": {
            "l2_commander": {"playbook": "AZINCOURT_HOLD", "confidence": 0.55, "cmd_dir": 0, "blitz_trend_dir": 0},
            "l4_units": {"exec_status": "⏳ FÉLREVEZETÉS KIVÁRÁS (10s)", "deception": {"ui_pull_hold_s": 13.0, "flicker_ask_5m": 2, "flicker_bid_5m": 0}},
            "l1": {"mh_ret_vw": 0.0},
            "nn_ob": {"nn_fresh": True, "nn_edge_180s": 0.10, "nn_edge_300s": 0.10, "latency_ms": 1.1},
            "nsa_sigint": sig_pulled,
        },
        "mtf_drift": {"bias": "BULLISH", "m5": 0.5, "m15": 1.0, "m30": 1.0},
    })
    assert "⏳KIVÁR:13s" in hud, f"HUD visszaszámláló hiányzik: {hud}"
    print("  ✅ Test 10 PASS")


def test_11_multi_unit_support_and_orderbook_ladder():
    print("[Test 11] Pilóta mögötti 2–3 támogatási egység + Élő Orderbook Ladder + 12s Csapdavédelem...")
    from btc_fa_lgbm_mcts_chain.btc_l3_tactical_mcts_fa_lgbm import BtcTacticalMctsPlanner
    from btc_fa_lgbm_mcts_chain.btc_nsa_sigint_orderbook_fa_lgbm_mcts import SigintSharedHub

    cfg = _make_cfg(wingman_mode=True)
    t0 = 1_700_200_000.0
    sig_clean = _make_sigint(fut_ret_60s=35.0, fut_ret_300s=80.0, obi_5=0.35)
    sig_clean.update({
        "short_lead_signal": 0.30,
        "obi_0_25": 0.15,
        "obi_150_500": 0.25,
        "deep_bid_btc_500": 420.0,
        "deep_ask_btc_500": 260.0,
        "spoof_pull_score": 0.0,
        "absorption_score": 0.0,
        "whale_ask_usd": 6_000_000.0,
        "whale_ask_dist_usd": 220.0,
        "whale_bid_usd": 12_000_000.0,
        "whale_bid_dist_usd": 180.0,
    })
    nn_ok = {"nn_fresh": True, "nn_edge_60s": 0.20, "nn_edge_180s": 0.25, "nn_rev_signal": 0.0}
    cmd_sup = {"playbook_id": 2, "cmd_dir": 1, "raid_dir": 0, "blitz_trend_dir": 0, "target_units": 3.0, "same_pend_units": 2.0, "trap_units": 1.0, "dist_atr_mult": 1.0, "trail_patience": 0.55}
    mcts_none = {"scale_in_dir": 0}
    mtf_bull = {"bias": "BULLISH", "strength": 0.65}

    # 1. Pilóta nyit 1 BUY-t (+$0.05) -> 1. és 2. bot egység BE-pajzs nélkül is felállhat!
    unit = BtcSpearheadUnit()
    pilot_pos = [{"ticket": 1001, "type": "BUY", "lot": 0.01, "price": 87500.0, "pnl_usd": 0.05}]
    intel_1 = build_btc_recon_intel(
        bid=87530.0, ask=87532.0, atr_m1=30.0, sigma=6.0, cur_v=6.0,
        r_15s=10.0, r_1m=20.0, mtf_drift=mtf_bull,
        live_positions=list(pilot_pos), bot_opened_tickets=set(), wingman_mode=True, autonomous_allowed=False,
        sigint=sig_clean, now_ts=t0,
    )
    c1 = unit.plan_commands(intel_1, cmd_sup, mcts_none, cfg, t0, sigint=sig_clean, nn_ob=nn_ok)
    assert any("MARKET_BUY" in c for _, c in c1) and c1[0][0].startswith("PILOT_SUPPORT_L1"), f"1. támogatási egység nem indult: {c1}"

    pos_2 = list(pilot_pos) + [{"ticket": 2001, "type": "BUY", "lot": 0.01, "price": 87532.0, "pnl_usd": 0.10}]
    intel_2 = build_btc_recon_intel(
        bid=87560.0, ask=87562.0, atr_m1=30.0, sigma=6.0, cur_v=6.0,
        r_15s=10.0, r_1m=20.0, mtf_drift=mtf_bull,
        live_positions=pos_2, bot_opened_tickets={2001}, wingman_mode=True, autonomous_allowed=False,
        sigint=sig_clean, now_ts=t0 + 25.0,
    )
    c2 = unit.plan_commands(intel_2, cmd_sup, mcts_none, cfg, t0 + 25.0, sigint=sig_clean, nn_ob=nn_ok)
    assert any("MARKET_BUY" in c for _, c in c2) and c2[0][0].startswith("PILOT_SUPPORT_L2"), f"2. támogatási egység nem indult: {c2}"

    # 3. támogatási egység (+$0.25 összesített oldal-profit / védett láb mögött), majd 4. nem indul (limit=3 bot)
    pos_3 = list(pos_2) + [{"ticket": 2002, "type": "BUY", "lot": 0.01, "price": 87562.0, "pnl_usd": 0.25}]
    intel_3 = build_btc_recon_intel(
        bid=87595.0, ask=87597.0, atr_m1=30.0, sigma=6.0, cur_v=6.0,
        r_15s=10.0, r_1m=20.0, mtf_drift=mtf_bull,
        live_positions=pos_3, bot_opened_tickets={2001, 2002}, wingman_mode=True, autonomous_allowed=False,
        sigint=sig_clean, now_ts=t0 + 50.0,
    )
    c3 = unit.plan_commands(intel_3, cmd_sup, mcts_none, cfg, t0 + 50.0, sigint=sig_clean, nn_ob=nn_ok, be_protected_tks={2001})
    assert any("MARKET_BUY" in c for _, c in c3) and c3[0][0].startswith("PILOT_SUPPORT_L3"), f"3. támogatási egység nem indult: {c3}"

    pos_4 = list(pos_3) + [{"ticket": 2003, "type": "BUY", "lot": 0.01, "price": 87597.0, "pnl_usd": 0.15}]
    intel_4 = build_btc_recon_intel(
        bid=87630.0, ask=87632.0, atr_m1=30.0, sigma=6.0, cur_v=6.0,
        r_15s=10.0, r_1m=20.0, mtf_drift=mtf_bull,
        live_positions=pos_4, bot_opened_tickets={2001, 2002, 2003}, wingman_mode=True, autonomous_allowed=False,
        sigint=sig_clean, now_ts=t0 + 75.0,
    )
    c4 = unit.plan_commands(intel_4, cmd_sup, mcts_none, cfg, t0 + 75.0, sigint=sig_clean, nn_ob=nn_ok, be_protected_tks={2001})
    assert not any("MARKET_BUY" in c for _, c in c4), f"3 bot egység fölé ment pilóta támogatás: {c4}"

    # MCTS same_traps: v6.4.2 1:1 szabály (pilot_n=1 -> pontosan 1 támogató BUY_LIMIT) + 12s wall-pull továbbra is tilt!
    BtcTacticalMctsPlanner.warmup()
    plan_sup = BtcTacticalMctsPlanner.plan(intel_1, cmd_sup, n_rollouts=64)
    assert len(plan_sup["same_traps"]) == 1 and plan_sup["same_traps"][0][0] == "BUY_LIMIT", f"Pilóta mögé pontosan 1 támogató BUY_LIMIT kellene: {plan_sup['same_traps']}"

    u_trap = BtcSpearheadUnit()
    sig_wall = dict(sig_clean, whale_ask_usd=25_000_000.0, whale_ask_dist_usd=160.0)
    u_trap._update_deception_radar(sig_wall, t0)
    sig_pull = dict(sig_clean, whale_ask_usd=6_000_000.0, whale_ask_dist_usd=160.0)
    c_blk = u_trap.plan_commands(intel_1, cmd_sup, mcts_none, cfg, t0 + 2.0, sigint=sig_pull, nn_ob=nn_ok)
    assert not any("MARKET_BUY" in c for _, c in c_blk), f"12s Csapda-Kivárás alatt mégis engedte a pilóta támogatást: {c_blk}"

    # 2. SigintSharedHub dom_ladder export ellenőrzés
    hub = SigintSharedHub()
    now_h = time.time()
    hub.update_ic_tick(87499.0, 87501.0, now_h)
    bids_raw = [
        [87495.0, 4.0], [87455.0, 8.0], [87400.0, 15.0], [87280.0, 35.0], [87120.0, 60.0],
        [86800.0, 40.0], [86200.0, 20.0],
    ]
    asks_raw = [
        [87505.0, 3.5], [87545.0, 7.0], [87600.0, 12.0], [87720.0, 45.0], [87880.0, 50.0],
        [88200.0, 30.0], [88800.0, 20.0],
    ]
    for ex_name in ("binance", "bybit", "okx"):
        hub.books[ex_name].apply_snapshot(bids_raw, asks_raw)
    snap_h = hub.build_snapshot()
    dl = snap_h.get("dom_ladder") or {}
    assert len(dl.get("asks", [])) == 5 and len(dl.get("bids", [])) == 5, f"Hiányos dom_ladder: {dl}"
    assert len(dl.get("top_ask_walls", [])) >= 1 and len(dl.get("top_bid_walls", [])) >= 1, f"Hiányzó bálnafalak: {dl}"
    assert dl["asks"][0]["band"].startswith("+$300") and dl["asks"][-1]["band"] == "+$0..25"
    assert dl["bids"][0]["band"] == "-$0..25" and dl["bids"][-1]["band"].startswith("-$300")
    print("  ✅ Test 11 PASS")


def test_12_ambush_distant_shield_and_lot_scaled_trail():
    print("[Test 12] Lot-/ATR-arányos Rajtaütés Csúcsvédelem + DISTANT_FLANK_SHIELD + NO_CLOSE_COUNTER + Abszorpció...")
    from smc_live_trader import SMCLiveTrader
    from btc_fa_lgbm_mcts_chain.btc_l3_tactical_mcts_fa_lgbm import BtcTacticalMctsPlanner
    from btc_fa_lgbm_mcts_chain.btc_l4_units_exec_fa_lgbm_mcts import BtcFlankDefenseUnit

    # 1. Lot- és ATR-arányos csúcsvédelem: Test 7 (pos_count=4, net=0.12, manual=False) marad T1_3+,
    # míg valódi rajtaütések (pos_count>=6 / manual=True / net>=0.15) T1_AMBUSH több lélegzőteret ad $3..$8 sávban!
    fl_s, gb_s, lbl_s = SMCLiveTrader._compute_btc_tiered_trail_floor(4.95, net_lots=0.01, atr_m1=80.0, pos_count=1, has_manual=False)
    assert lbl_s == "T1_3+" and abs(fl_s - 3.95) < 1e-6, f"0.01 lot regresszió: {(fl_s, gb_s, lbl_s)}"

    fl_t7, gb_t7, lbl_t7 = SMCLiveTrader._compute_btc_tiered_trail_floor(4.50, net_lots=0.12, atr_m1=30.0, pos_count=4, has_manual=False)
    assert lbl_t7 == "T1_3+" and abs(fl_t7 - 3.51) < 1e-6, f"Test 7 paritási hiba: {(fl_t7, gb_t7, lbl_t7)}"

    fl_36, gb_36, lbl_36 = SMCLiveTrader._compute_btc_tiered_trail_floor(4.95, net_lots=0.36, atr_m1=80.0, pos_count=36, has_manual=True)
    assert lbl_36 == "T1_AMBUSH" and fl_36 <= 1.50 and gb_36 >= 3.45, f"0.36 loton 4.95$-nál kevés lélegzőtér: {(fl_36, gb_36, lbl_36)}"

    fl_10, gb_10, lbl_10 = SMCLiveTrader._compute_btc_tiered_trail_floor(3.73, net_lots=0.10, atr_m1=80.0, pos_count=10, has_manual=True)
    assert lbl_10 == "T1_AMBUSH" and fl_10 <= 1.20 and gb_10 >= 2.50, f"0.10 loton 3.73$-nál kevés lélegzőtér: {(fl_10, gb_10, lbl_10)}"

    fl_12, gb_12, lbl_12 = SMCLiveTrader._compute_btc_tiered_trail_floor(12.65, net_lots=0.27, atr_m1=30.0, pos_count=25, has_manual=False)
    assert lbl_12 == "T2_8+" and abs(fl_12 - 11.15) < 1e-6, f"0.27 lot T2_8+ kompatibilitási hiba: {(fl_12, gb_12, lbl_12)}"

    # 2. NO_CLOSE_COUNTER: 9 SELL rajtaütés (0.09 lot) alatt TILOS ellentétes MARKET_BUY!
    cfg = _make_cfg(wingman_mode=False)
    t0 = 1_700_300_000.0
    sell_9 = [{"ticket": 3000 + i, "type": "SELL", "lot": 0.01, "price": 45410.0 + i, "pnl_usd": 0.05} for i in range(9)]
    sig_ok = _make_sigint(fut_ret_60s=30.0, fut_ret_300s=60.0, obi_5=0.45)
    sig_ok.update({"short_lead_signal": 0.35, "absorption_score": 0.0, "spoof_pull_score": 0.0})
    intel_s9 = build_btc_recon_intel(
        bid=45400.0, ask=45405.0, atr_m1=80.0, sigma=10.0, cur_v=5.0,
        r_15s=10.0, r_1m=20.0, mtf_drift={"bias": "BULLISH", "strength": 0.8},
        live_positions=sell_9, bot_opened_tickets={3000 + i for i in range(9)},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_ok, now_ts=t0,
    )
    unit = BtcSpearheadUnit()
    cmd_buy = {"playbook_id": 3, "cmd_dir": 1, "raid_dir": 1, "blitz_trend_dir": 0, "target_units": 3.0, "same_pend_units": 2.0, "trap_units": 1.0, "dist_atr_mult": 1.0, "trail_patience": 0.6}
    mcts_buy = {"tactical_arm_id": 1, "defcon": 1, "scale_in_dir": 1}
    c_no_ctr = unit.plan_commands(intel_s9, cmd_buy, mcts_buy, cfg, t0, sigint=sig_ok)
    assert not any("MARKET_BUY" in c for _, c in c_no_ctr), f"9 SELL rajtaütés közben ellentétes MARKET_BUY-t nyitott: {c_no_ctr}"

    # 3. DISTANT_FLANK_SHIELD: 9 SELL (0.09 lot, ATR=80) mögé távoli BUY_STOP (>= ask + 192, lot=0.03)
    BtcTacticalMctsPlanner.warmup()
    cmd_sell = {"playbook_id": 2, "cmd_dir": -1, "raid_dir": 0, "blitz_trend_dir": 0, "target_units": 3.0, "same_pend_units": 2.0, "trap_units": 1.0, "dist_atr_mult": 1.0, "trail_patience": 0.6}
    plan_s9 = BtcTacticalMctsPlanner.plan(intel_s9, cmd_sell, n_rollouts=64)
    hs = plan_s9.get("hedge_stop")
    assert hs is not None and hs[0] == "BUY_STOP" and hs[1] >= 45405.0 + 190.0 and hs[2] == 0.03, f"Hibás DISTANT_FLANK_SHIELD: {hs}"

    flank = BtcFlankDefenseUnit()
    f_cmds = flank.plan_commands(intel_s9, cmd_sell, plan_s9, cfg, t0, sigint=sig_ok)
    assert any(tag == "FLANK_HEDGE" and cmd.startswith("BUY_STOP|") for tag, cmd in f_cmds), f"BtcFlankDefenseUnit nem adta ki a BUY_STOP-ot: {f_cmds}"

    # 4. Pilóta Abszorpciós Rajtaütés Támogatás (Abs=+0.88 + gyenge comp -> PILOT_SUPPORT_L1, és 12s kivárás blokkolja)
    sig_abs = _make_sigint(fut_ret_60s=5.0, fut_ret_300s=10.0, obi_5=0.05)
    sig_abs.update({"short_lead_signal": 0.02, "absorption_score": 0.88, "spoof_pull_score": 0.0, "whale_ask_usd": 6_000_000.0, "whale_ask_dist_usd": 180.0})
    nn_neut = {"nn_fresh": True, "nn_edge_60s": 0.02, "nn_edge_180s": 0.03, "nn_rev_signal": 0.0}
    intel_pilot_abs = build_btc_recon_intel(
        bid=45400.0, ask=45405.0, atr_m1=60.0, sigma=8.0, cur_v=2.0,
        r_15s=5.0, r_1m=10.0, mtf_drift={"bias": "NEUTRAL", "strength": 0.05},
        live_positions=[{"ticket": 9901, "type": "BUY", "lot": 0.01, "price": 45370.0, "pnl_usd": 0.30}],
        bot_opened_tickets=set(), wingman_mode=True, autonomous_allowed=False,
        sigint=sig_abs, now_ts=t0,
    )
    u_abs = BtcSpearheadUnit()
    c_abs = u_abs.plan_commands(intel_pilot_abs, {"playbook_id": 2, "cmd_dir": 0, "raid_dir": 0, "blitz_trend_dir": 0, "target_units": 3.0}, {"scale_in_dir": 0}, cfg, t0, sigint=sig_abs, nn_ob=nn_neut)
    assert any(tag == "PILOT_SUPPORT_L1" and cmd.startswith("MARKET_BUY|") for tag, cmd in c_abs), f"Abszorpciós pilóta támogatás nem indult: {c_abs}"

    u_abs2 = BtcSpearheadUnit()
    u_abs2._update_deception_radar(dict(sig_abs, whale_ask_usd=25_000_000.0, whale_ask_dist_usd=160.0), t0)
    c_abs_blk = u_abs2.plan_commands(intel_pilot_abs, {"playbook_id": 2, "cmd_dir": 0, "raid_dir": 0, "blitz_trend_dir": 0, "target_units": 3.0}, {"scale_in_dir": 0}, cfg, t0 + 2.0, sigint=sig_abs, nn_ob=nn_neut)
    assert not any("MARKET_BUY" in cmd for _, cmd in c_abs_blk), f"12s Csapda-Kivárás alatt elindult a pilóta támogatás: {c_abs_blk}"
    print("  ✅ Test 12 PASS")


def test_13_offensive_raid_unlock_and_bait_cut():
    print("[Test 13] Korai Offenzív SL_SHIELD_BE + Védett 8.5s L2 Piramis + Okos AMBUSH_PULL + BAIT_FILL_CUT/EXIT...")
    cfg = _make_cfg(wingman_mode=False)
    t0 = 1_700_400_000.0
    sig_ok = _make_sigint(fut_ret_60s=45.0, fut_ret_300s=135.0, obi_5=0.35)

    # 1. Korai szűk move=45 (<0.90*ATR) NEM rázhatja ki a nyerőt; move=72 (pnl=0.72, 0.96*ATR) már ad SL_SHIELD_BE-t lélegzőtérrel
    h_unit = BtcHarvestTrailUnit()
    cmd_raid = {"playbook_id": 3, "cmd_dir": 1, "raid_dir": 1, "blitz_trend_dir": 0, "target_units": 3.5, "same_pend_units": 2.0, "trap_units": 1.0, "dist_atr_mult": 1.0, "trail_patience": 0.7}
    intel_h_early = build_btc_recon_intel(
        bid=45500.0, ask=45505.0, atr_m1=75.0, sigma=10.0, cur_v=12.0,
        r_15s=15.0, r_1m=35.0, mtf_drift={"bias": "BULLISH", "strength": 0.85},
        live_positions=[{"ticket": 4001, "type": "BUY", "lot": 0.01, "price": 45455.0, "pnl_usd": 0.45}],
        bot_opened_tickets={4001},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_ok, now_ts=t0 - 2.0,
    )
    h_early = h_unit.plan_commands(intel_h_early, cmd_raid, {"trail_patience": 0.7, "defcon": 1, "harvest_secure": False}, cfg, t0 - 2.0, sigint=sig_ok)
    assert not any(tag == "SL_SHIELD_BE" for tag, _ in h_early), f"Túl korán élesedett SL_SHIELD_BE move=45 / atr=75-nél: {h_early}"

    pos_l1 = [{"ticket": 4001, "type": "BUY", "lot": 0.01, "price": 45428.0, "pnl_usd": 0.72}]
    intel_h = build_btc_recon_intel(
        bid=45500.0, ask=45505.0, atr_m1=75.0, sigma=10.0, cur_v=12.0,
        r_15s=15.0, r_1m=35.0, mtf_drift={"bias": "BULLISH", "strength": 0.85},
        live_positions=pos_l1, bot_opened_tickets={4001},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_ok, now_ts=t0,
    )
    h_cmds = h_unit.plan_commands(intel_h, cmd_raid, {"trail_patience": 0.7, "defcon": 1, "harvest_secure": False}, cfg, t0, sigint=sig_ok)
    assert any(tag == "SL_SHIELD_BE" and cmd.startswith("MODIFY_POS_SL|4001|") for tag, cmd in h_cmds), f"Offenzív SL_SHIELD_BE nem élesedett ATR=75 / move=72-nél: {h_cmds}"
    sl_13 = float([cmd.split("|")[2] for tag, cmd in h_cmds if tag == "SL_SHIELD_BE"][0])
    assert (45500.0 - sl_13) >= 45.0, f"Túl szűk offenzív SL lélegzőtér ATR=75 mellett: bid-sl={45500.0 - sl_13:.2f}"
    assert 4001 in h_unit.be_protected_tks

    # 2. Védett 8.5s BE-SL L2 piramis vs friss 8.5s nyitás (standard 10s cooldown)
    sp = BtcSpearheadUnit()
    sp.last_exec_ts = t0 - 8.5
    mcts_raid = {"tactical_arm_id": 1, "defcon": 1, "scale_in_dir": 1}
    c_l2 = sp.plan_commands(intel_h, cmd_raid, mcts_raid, cfg, t0, sigint=sig_ok, be_protected_tks={4001})
    assert any(tag == "BLITZ_PYRAMID_L2" and cmd.startswith("MARKET_BUY|") for tag, cmd in c_l2), f"BE-védett BLITZ_PYRAMID_L2 nem indult 8.5s után: {c_l2}"

    sp_fresh = BtcSpearheadUnit()
    sp_fresh.last_exec_ts = t0 - 8.5
    intel_empty = build_btc_recon_intel(
        bid=45500.0, ask=45505.0, atr_m1=75.0, sigma=10.0, cur_v=12.0,
        r_15s=15.0, r_1m=35.0, mtf_drift={"bias": "BULLISH", "strength": 0.85},
        live_positions=[], bot_opened_tickets=set(),
        wingman_mode=False, autonomous_allowed=True, sigint=sig_ok, now_ts=t0,
    )
    c_fresh_wait = sp_fresh.plan_commands(intel_empty, cmd_raid, mcts_raid, cfg, t0, sigint=sig_ok, be_protected_tks=set())
    assert not c_fresh_wait, f"Friss belépésnek még várnia kellett volna 10s cooldownra 8.5s-nél: {c_fresh_wait}"
    c_fresh_go = sp_fresh.plan_commands(intel_empty, cmd_raid, mcts_raid, cfg, t0 + 2.5, sigint=sig_ok, be_protected_tks=set())
    assert any(tag == "BLITZ_RAID_L1" and cmd.startswith("MARKET_BUY|") for tag, cmd in c_fresh_go), f"Friss BLITZ_RAID_L1 nem indult 11s-nél: {c_fresh_go}"

    # 3. AMBUSH_PULL: 0.01 BUY_LIMIT marad -$20/s visszatesztben, de elránt -$55/s flash-tüskénél
    amb = BtcAmbushPendingUnit()
    pends_01 = [{"ticket": 6001, "order_kind": "BUY_LIMIT", "price": 45480.0, "lot": 0.01}]
    cmd_flat = {"playbook_id": 2, "cmd_dir": 1, "raid_dir": 0, "blitz_trend_dir": 0}
    mcts_no_cancel = {"cancel_same_pends": False, "same_traps": []}
    intel_pullback = build_btc_recon_intel(
        bid=45500.0, ask=45505.0, atr_m1=60.0, sigma=8.0, cur_v=-20.0,
        r_15s=-12.0, r_1m=-15.0, mtf_drift={"bias": "BULLISH", "strength": 0.6},
        live_pendings=pends_01, copilot_pending_tickets={6001},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_ok, now_ts=t0,
    )
    a_hold = amb.plan_commands(intel_pullback, cmd_flat, mcts_no_cancel, cfg, t0, sigint=sig_ok)
    assert not any(tag == "AMBUSH_PULL" for tag, _ in a_hold), f"Normál -$20/s visszatesztben mégis elrántotta a 0.01 BUY_LIMIT-et: {a_hold}"

    intel_spike = build_btc_recon_intel(
        bid=45500.0, ask=45505.0, atr_m1=60.0, sigma=18.0, cur_v=-55.0,
        r_15s=-40.0, r_1m=-45.0, mtf_drift={"bias": "NEUTRAL", "strength": 0.2},
        live_pendings=pends_01, copilot_pending_tickets={6001},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_ok, now_ts=t0 + 5.0,
    )
    a_pull = amb.plan_commands(intel_spike, cmd_flat, mcts_no_cancel, cfg, t0 + 5.0, sigint=sig_ok)
    assert any(tag == "AMBUSH_PULL" and cmd.startswith("MODIFY|6001|") for tag, cmd in a_pull), f"Flash -$55/s tüskénél sem rántotta el a BUY_LIMIT-et: {a_pull}"

    # 4. BAIT_FILL_CUT (-$1.30 vágás 0.04 loton) és BAIT_FILL_EXIT (+$0.40 profitmentés 0.04 loton)
    flank = BtcFlankDefenseUnit()
    pos_bait_loss = [{"ticket": 7001, "type": "BUY", "lot": 0.04, "price": 45532.5, "pnl_usd": -1.30}]
    intel_bl = build_btc_recon_intel(
        bid=45500.0, ask=45505.0, atr_m1=60.0, sigma=8.0, cur_v=-5.0,
        r_15s=-8.0, r_1m=-15.0, mtf_drift={"bias": "NEUTRAL", "strength": 0.1},
        live_positions=pos_bait_loss, bot_opened_tickets={7001},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_ok, now_ts=t0,
    )
    f_cut = flank.plan_commands(intel_bl, cmd_flat, {"defcon": 1}, cfg, t0, sigint=sig_ok)
    assert any(tag == "BAIT_FILL_CUT" and cmd == "CLOSE_POS|7001" for tag, cmd in f_cut), f"0.04 lotos L5_BAIT -$1.30-nál nem vágott BAIT_FILL_CUT-tal: {f_cut}"

    h_bait = BtcHarvestTrailUnit()
    pos_bait_win = [{"ticket": 7002, "type": "BUY", "lot": 0.04, "price": 45490.0, "pnl_usd": 0.40}]
    intel_bw = build_btc_recon_intel(
        bid=45500.0, ask=45505.0, atr_m1=60.0, sigma=8.0, cur_v=5.0,
        r_15s=6.0, r_1m=10.0, mtf_drift={"bias": "BULLISH", "strength": 0.5},
        live_positions=pos_bait_win, bot_opened_tickets={7002},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_ok, now_ts=t0,
    )
    h_exit = h_bait.plan_commands(intel_bw, cmd_flat, {"trail_patience": 0.5, "defcon": 1, "harvest_secure": False}, cfg, t0, sigint=sig_ok)
    assert any(tag == "BAIT_FILL_EXIT" and cmd == "CLOSE_POS|7002" for tag, cmd in h_exit), f"0.04 lotos L5_BAIT +$0.40-nál nem lépett ki BAIT_FILL_EXIT-tel: {h_exit}"
    print("  ✅ Test 13 PASS")


def test_14_battlefield_relocation_sacrifice():
    print("[Test 14] Véráldozat / Áthelyeződött Csatamező (SACRIFICE_DETACHED + Gyógyulás-védelem + Pilóta-szentély)...")
    cfg = _make_cfg(wingman_mode=False)
    t0 = 1_700_500_000.0
    sig_flat = _make_sigint(fut_ret_60s=-10.0, fut_ret_300s=-40.0, obi_5=-0.10)
    cmd_neut = {"playbook_id": 2, "cmd_dir": 0, "raid_dir": 0, "blitz_trend_dir": 0}
    mcts_neut = {"defcon": 1}

    # (a) wing_funded_sac: bot BUY $245-ra (-$2.45), nyerő SELL szárny +$2.50 -> SACRIFICE_DETACHED csak a BUY-ra
    flank = BtcFlankDefenseUnit()
    pos_reloc = [
        {"ticket": 8001, "type": "BUY", "lot": 0.01, "price": 45745.0, "pnl_usd": -2.45},
        {"ticket": 8002, "type": "SELL", "lot": 0.01, "price": 45505.0, "pnl_usd": 2.50},
    ]
    intel_a = build_btc_recon_intel(
        bid=45500.0, ask=45505.0, atr_m1=60.0, sigma=8.0, cur_v=-2.0,
        r_15s=-4.0, r_1m=-15.0, mtf_drift={"bias": "NEUTRAL", "strength": 0.1},
        live_positions=pos_reloc, bot_opened_tickets={8001, 8002},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_flat, now_ts=t0,
    )
    cmds_a = flank.plan_commands(intel_a, cmd_neut, mcts_neut, cfg, t0, sigint=sig_flat)
    assert cmds_a == [("SACRIFICE_DETACHED", "CLOSE_POS|8001")], f"Elvárt SACRIFICE_DETACHED #8001-re, kapott: {cmds_a}"

    # (b) Gyógyulási gát: ugyanaz a $245-ra lévő BUY erős felpattanás közben (r_15s=+20, cur_v=+12) -> Tilos feláldozni
    flank_rec = BtcFlankDefenseUnit()
    intel_b = build_btc_recon_intel(
        bid=45500.0, ask=45505.0, atr_m1=60.0, sigma=8.0, cur_v=12.0,
        r_15s=20.0, r_1m=10.0, mtf_drift={"bias": "NEUTRAL", "strength": 0.1},
        live_positions=pos_reloc, bot_opened_tickets={8001, 8002},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_flat, now_ts=t0,
    )
    cmds_b = flank_rec.plan_commands(intel_b, cmd_neut, mcts_neut, cfg, t0, sigint=sig_flat)
    assert not any(tag == "SACRIFICE_DETACHED" for tag, _ in cmds_b), f"Gyógyuló lábat nem szabad feláldozni: {cmds_b}"

    # (c) Kézi pilóta szentély: #8001 nincs bot_opened_tickets-ben -> SOHA nem zárja
    flank_man = BtcFlankDefenseUnit()
    intel_c = build_btc_recon_intel(
        bid=45500.0, ask=45505.0, atr_m1=60.0, sigma=8.0, cur_v=-2.0,
        r_15s=-4.0, r_1m=-15.0, mtf_drift={"bias": "NEUTRAL", "strength": 0.1},
        live_positions=pos_reloc, bot_opened_tickets={8002},
        wingman_mode=True, autonomous_allowed=True, sigint=sig_flat, now_ts=t0,
    )
    cmds_c = flank_man.plan_commands(intel_c, cmd_neut, mcts_neut, cfg, t0, sigint=sig_flat)
    assert not any("CLOSE_POS|8001" in cmd for _, cmd in cmds_c), f"Kézi pilóta pozícióját zárta volna: {cmds_c}"

    # (d) Normál $100 visszateszt (-$1.00) -> nem áldozza fel
    flank_norm = BtcFlankDefenseUnit()
    pos_norm = [
        {"ticket": 8003, "type": "BUY", "lot": 0.01, "price": 45600.0, "pnl_usd": -1.00},
        {"ticket": 8004, "type": "SELL", "lot": 0.01, "price": 45700.0, "pnl_usd": 2.00},
    ]
    intel_d = build_btc_recon_intel(
        bid=45500.0, ask=45505.0, atr_m1=60.0, sigma=8.0, cur_v=-2.0,
        r_15s=-4.0, r_1m=-15.0, mtf_drift={"bias": "NEUTRAL", "strength": 0.1},
        live_positions=pos_norm, bot_opened_tickets={8003, 8004},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_flat, now_ts=t0,
    )
    cmds_d = flank_norm.plan_commands(intel_d, cmd_neut, mcts_neut, cfg, t0, sigint=sig_flat)
    assert not any(tag == "SACRIFICE_DETACHED" for tag, _ in cmds_d), f"Normál $100-os visszahúzásban áldozott: {cmds_d}"

    # (e) relocated_struct_sac: $250-ra szakadt BUY (-$2.50), 95s kor, MTF=-0.80, BEARISH comp
    flank_str = BtcFlankDefenseUnit()
    pos_str = [{"ticket": 8005, "type": "BUY", "lot": 0.01, "price": 45750.0, "pnl_usd": -2.50}]
    sig_bear = _make_sigint(fut_ret_60s=-25.0, fut_ret_300s=-120.0, obi_5=-0.35, wall_skew=-0.25, cvd_15s_btc=-10.0)
    intel_e0 = build_btc_recon_intel(
        bid=45500.0, ask=45505.0, atr_m1=60.0, sigma=8.0, cur_v=-3.0,
        r_15s=-5.0, r_1m=-20.0, mtf_drift={"bias": "BEARISH", "strength": 0.80},
        smc_bias="BEARISH", tra_tcn={"p_long": 0.15, "p_short": 0.70, "p_noise": 0.15, "ts": t0},
        live_positions=pos_str, bot_opened_tickets={8005},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_bear, now_ts=t0,
    )
    flank_str.plan_commands(intel_e0, cmd_neut, mcts_neut, cfg, t0, sigint=sig_bear)
    flank_str.last_prune_ts = 0.0
    intel_e1 = build_btc_recon_intel(
        bid=45500.0, ask=45505.0, atr_m1=60.0, sigma=8.0, cur_v=-3.0,
        r_15s=-5.0, r_1m=-20.0, mtf_drift={"bias": "BEARISH", "strength": 0.80},
        smc_bias="BEARISH", tra_tcn={"p_long": 0.15, "p_short": 0.70, "p_noise": 0.15, "ts": t0 + 95.0},
        live_positions=pos_str, bot_opened_tickets={8005},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_bear, now_ts=t0 + 95.0,
    )
    cmds_e = flank_str.plan_commands(intel_e1, cmd_neut, mcts_neut, cfg, t0 + 95.0, sigint=sig_bear)
    assert any(tag == "SACRIFICE_DETACHED" and cmd == "CLOSE_POS|8005" for tag, cmd in cmds_e), f"Strukturálisan áthelyeződött csatatéren nem áldozta fel #8005-öt: {cmds_e}"
    print("  ✅ Test 14 PASS")


def test_15_multiwave_strike_and_pressure_pendings():
    print("[Test 15] Többhullámos Éles Csapásmérő Sorozat + Nyomásgyakorló Pending-Növelés + Védelmi Kapcsolás...")
    cfg = _make_cfg(wingman_mode=False)
    t0 = 1_700_600_000.0

    # 1. detect_btc_pressure_strike: gyenge jel / üres könyv / vérző könyv / nn_rev ellen -> (0, 0); nyerő hullám (+$0.30) vagy aktív pilóta + erős konvergencia -> (1, 2)
    sig_weak = _make_sigint(fut_ret_60s=5.0, fut_ret_300s=15.0, obi_5=0.10, wall_skew=0.05, cvd_15s_btc=1.0)
    sig_weak["short_lead_signal"] = 0.05
    sig_weak["fut_ret_15s"] = 2.0
    intel_w = build_btc_recon_intel(
        bid=45500.0, ask=45505.0, atr_m1=55.0, sigma=8.0, cur_v=5.0,
        r_15s=6.0, r_1m=12.0, mtf_drift={"bias": "BULLISH", "strength": 0.6},
        smc_bias="BULLISH", tra_tcn={"p_long": 0.65, "p_short": 0.20, "p_noise": 0.15, "ts": t0},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_weak, now_ts=t0,
    )
    assert detect_btc_pressure_strike(intel_w, sigint=sig_weak, blitz_trend_dir=0, raid_dir=1) == (0, 0)

    sig_strong = _make_sigint(
        fut_ret_60s=60.0, fut_ret_300s=180.0, obi_5=0.40, wall_skew=0.30, cvd_15s_btc=15.0,
    )
    sig_strong["fut_ret_15s"] = 14.0
    sig_strong["short_lead_signal"] = 0.30
    sig_strong["absorption_score"] = 0.72
    nn_bull = {"nn_fresh": True, "nn_edge_60s": 0.42, "nn_edge_180s": 0.35, "nn_rev_signal": 0.10}
    nn_rev_bad = {"nn_fresh": True, "nn_edge_60s": 0.42, "nn_edge_180s": 0.35, "nn_rev_signal": -0.50}
    # Üres / lapos könyv (tot_pl=0.0, pilot_n=0) -> (0, 0)
    assert detect_btc_pressure_strike(intel_w, sigint=sig_strong, blitz_trend_dir=1, raid_dir=1, nn_ob=nn_bull) == (0, 0)

    # Nyerő önálló hullám (+$0.30 >= +$0.25) -> nn_rev vétónál (0, 0), erős konvergenciánál (1, 2)
    intel_win_p = build_btc_recon_intel(
        bid=45500.0, ask=45505.0, atr_m1=55.0, sigma=8.0, cur_v=5.0,
        r_15s=6.0, r_1m=12.0, mtf_drift={"bias": "BULLISH", "strength": 0.6},
        smc_bias="BULLISH", tra_tcn={"p_long": 0.65, "p_short": 0.20, "p_noise": 0.15, "ts": t0},
        live_positions=[{"ticket": 9001, "type": "BUY", "lot": 0.01, "price": 45470.0, "pnl_usd": 0.30}],
        bot_opened_tickets={9001}, wingman_mode=False, autonomous_allowed=True, sigint=sig_strong, now_ts=t0,
    )
    assert detect_btc_pressure_strike(intel_win_p, sigint=sig_strong, blitz_trend_dir=1, raid_dir=1, nn_ob=nn_rev_bad) == (0, 0)
    sw_dir, p_lvl = detect_btc_pressure_strike(intel_win_p, sigint=sig_strong, blitz_trend_dir=1, raid_dir=1, nn_ob=nn_bull)
    assert sw_dir == 1 and p_lvl == 2, f"Elvárt (1, 2) nyerő hullám konvergenciájánál, kapott: {(sw_dir, p_lvl)}"

    # Aktív emberi pilóta (pilot_n=1) -> tot_pl=0 mellett is (1, 2)
    intel_pilot_p = build_btc_recon_intel(
        bid=45500.0, ask=45505.0, atr_m1=55.0, sigma=8.0, cur_v=5.0,
        r_15s=6.0, r_1m=12.0, mtf_drift={"bias": "BULLISH", "strength": 0.6},
        smc_bias="BULLISH", tra_tcn={"p_long": 0.65, "p_short": 0.20, "p_noise": 0.15, "ts": t0},
        live_positions=[{"ticket": 9005, "type": "BUY", "lot": 0.01, "price": 45500.0, "pnl_usd": 0.0}],
        bot_opened_tickets=set(), wingman_mode=True, autonomous_allowed=True, sigint=sig_strong, now_ts=t0,
    )
    assert detect_btc_pressure_strike(intel_pilot_p, sigint=sig_strong, blitz_trend_dir=1, raid_dir=1, nn_ob=nn_bull) == (1, 2)

    # Vérző önálló könyvnél (tot_pl=-1.50, pilot_n=0) TILOS az új multi-wave csapás
    intel_bleed = build_btc_recon_intel(
        bid=45500.0, ask=45505.0, atr_m1=55.0, sigma=8.0, cur_v=5.0,
        r_15s=6.0, r_1m=12.0, mtf_drift={"bias": "BULLISH", "strength": 0.6},
        smc_bias="BULLISH", tra_tcn={"p_long": 0.65, "p_short": 0.20, "p_noise": 0.15, "ts": t0},
        live_positions=[{"ticket": 9000, "type": "SELL", "lot": 0.01, "price": 45350.0, "pnl_usd": -1.50}],
        bot_opened_tickets={9000}, wingman_mode=False, autonomous_allowed=True, sigint=sig_strong, now_ts=t0,
    )
    assert detect_btc_pressure_strike(intel_bleed, sigint=sig_strong, blitz_trend_dir=1, raid_dir=1, nn_ob=nn_bull) == (0, 0)

    # 2. Multi-wave STRIKE_WAVE_W2 / W3: zöld előző hullám mögött 5s alatt elindul, vörös mögött TILT!
    sp = BtcSpearheadUnit()
    cmd_p2 = {
        "playbook_id": 3, "cmd_dir": 1, "raid_dir": 1, "blitz_trend_dir": 1,
        "strike_wave_dir": 1, "pressure_level": 2, "target_units": 5.0, "same_pend_units": 5.0,
    }
    mcts_p2 = {"tactical_arm_id": 1, "defcon": 1, "scale_in_dir": 1, "pressure_active": True, "pressure_level": 2}

    # Vörös W1 -> W2 TILOS
    pos_red = [{"ticket": 9001, "type": "BUY", "lot": 0.01, "price": 45510.0, "pnl_usd": -0.10}]
    intel_red = build_btc_recon_intel(
        bid=45500.0, ask=45505.0, atr_m1=55.0, sigma=8.0, cur_v=10.0,
        r_15s=14.0, r_1m=30.0, mtf_drift={"bias": "BULLISH", "strength": 0.75},
        smc_bias="BULLISH", tra_tcn={"p_long": 0.70, "p_short": 0.15, "p_noise": 0.15, "ts": t0},
        live_positions=pos_red, bot_opened_tickets={9001},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_strong, now_ts=t0,
    )
    sp.last_exec_ts = t0 - 5.0
    assert not sp.plan_commands(intel_red, cmd_p2, mcts_p2, cfg, t0, sigint=sig_strong, nn_ob=nn_bull, be_protected_tks=set())

    # Zöld W1 (+$0.20, ár előrehaladt >= $20) BE-SL nélkül -> W2 INDUL 5s után
    pos_w1 = [{"ticket": 9002, "type": "BUY", "lot": 0.01, "price": 45480.0, "pnl_usd": 0.20}]
    intel_w2 = build_btc_recon_intel(
        bid=45500.0, ask=45505.0, atr_m1=55.0, sigma=8.0, cur_v=12.0,
        r_15s=16.0, r_1m=35.0, mtf_drift={"bias": "BULLISH", "strength": 0.80},
        smc_bias="BULLISH", tra_tcn={"p_long": 0.72, "p_short": 0.14, "p_noise": 0.14, "ts": t0},
        live_positions=pos_w1, bot_opened_tickets={9002},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_strong, now_ts=t0,
    )
    # Alapértelmezett módban BE-SL nélkül TILOS W2 (pre_be_w2 alapból ki van kapcsolva); opt-in allow_pre_be_w2=True esetén indul 5s után
    assert not sp.plan_commands(intel_w2, cmd_p2, mcts_p2, cfg, t0, sigint=sig_strong, nn_ob=nn_bull, be_protected_tks=set()), "Alapértelmezett módban BE-SL nélkül W2 tilos!"
    cfg_pre = SimpleNamespace(**vars(cfg), allow_pre_be_w2=True)
    c_w2 = sp.plan_commands(intel_w2, cmd_p2, mcts_p2, cfg_pre, t0, sigint=sig_strong, nn_ob=nn_bull, be_protected_tks=set())
    assert c_w2 == [("STRIKE_WAVE_W2", "MARKET_BUY|0.01")], f"Elvárt STRIKE_WAVE_W2 opt-in mellett, kapott: {c_w2}"

    # W3 BE-SL nélkül (vagy ha csak 9002 védett és 9003 védtelen) TILTOTT, de ha mindkét korábbi hullám BE-SL védett -> INDUL!
    pos_w2 = [
        {"ticket": 9002, "type": "BUY", "lot": 0.01, "price": 45460.0, "pnl_usd": 0.40},
        {"ticket": 9003, "type": "BUY", "lot": 0.01, "price": 45484.0, "pnl_usd": 0.08},
    ]
    intel_w3 = build_btc_recon_intel(
        bid=45500.0, ask=45505.0, atr_m1=55.0, sigma=8.0, cur_v=12.0,
        r_15s=18.0, r_1m=40.0, mtf_drift={"bias": "BULLISH", "strength": 0.85},
        smc_bias="BULLISH", tra_tcn={"p_long": 0.75, "p_short": 0.12, "p_noise": 0.13, "ts": t0 + 6.0},
        live_positions=pos_w2, bot_opened_tickets={9002, 9003},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_strong, now_ts=t0 + 6.0,
    )
    assert not sp.plan_commands(intel_w3, cmd_p2, mcts_p2, cfg, t0 + 6.0, sigint=sig_strong, nn_ob=nn_bull, be_protected_tks=set()), "W3 BE-SL nélkül tilos!"
    assert not sp.plan_commands(intel_w3, cmd_p2, mcts_p2, cfg, t0 + 6.0, sigint=sig_strong, nn_ob=nn_bull, be_protected_tks={9002}), "Leuthen: W3 védtelen W2 mellett tilos!"
    c_w3 = sp.plan_commands(intel_w3, cmd_p2, mcts_p2, cfg, t0 + 6.0, sigint=sig_strong, nn_ob=nn_bull, be_protected_tks={9002, 9003})
    assert c_w3 == [("STRIKE_WAVE_W3", "MARKET_BUY|0.01")], f"Elvárt STRIKE_WAVE_W3 BE-védett gyors sorozatban, kapott: {c_w3}"

    pos_w3 = pos_w2 + [{"ticket": 9004, "type": "BUY", "lot": 0.01, "price": 45484.0, "pnl_usd": 0.16}]
    intel_w4_nobe = build_btc_recon_intel(
        bid=45500.0, ask=45505.0, atr_m1=55.0, sigma=8.0, cur_v=12.0,
        r_15s=18.0, r_1m=40.0, mtf_drift={"bias": "BULLISH", "strength": 0.85},
        smc_bias="BULLISH", tra_tcn={"p_long": 0.75, "p_short": 0.12, "p_noise": 0.13, "ts": t0 + 10.0},
        live_positions=pos_w3, bot_opened_tickets={9002, 9003, 9004},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_strong, now_ts=t0 + 10.0,
    )
    assert not sp.plan_commands(intel_w4_nobe, cmd_p2, mcts_p2, cfg, t0 + 10.0, sigint=sig_strong, nn_ob=nn_bull, be_protected_tks=set()), "W4+ BE-SL nélkül tilos!"

    # 3. Nyomásgyakorló pending-skálázás (L3 4-5 same_traps + L4 2/tick + TRIM cap 5 vs 3) + DISTANT_FLANK_SHIELD 0.03 lotnál + SL_SHIELD_BE
    plan_p = BtcTacticalMctsPlanner.plan(intel_w3, cmd_p2, n_rollouts=32, be_protected_n=1)
    assert plan_p["pressure_active"] is True and len(plan_p["same_traps"]) >= 4, f"Elvárt >=4 pressure same_traps, kapott: {plan_p['same_traps']}"

    plan_3leg = BtcTacticalMctsPlanner.plan(intel_w4_nobe, cmd_p2, n_rollouts=32)
    hs_3 = plan_3leg.get("hedge_stop")
    assert hs_3 is not None and hs_3[0] == "SELL_STOP" and hs_3[1] <= 45500.0 - 150.0, f"Hiányzó DISTANT_FLANK_SHIELD 3-hullámos nyomásnál: {hs_3}"

    amb = BtcAmbushPendingUnit()
    cfg_trap = SimpleNamespace(**vars(cfg), enable_auto_passive_traps=True)
    a_cmds = amb.plan_commands(intel_w2, cmd_p2, plan_p, cfg_trap, t0, sigint=sig_strong, be_protected_tks={9002})
    assert len(a_cmds) == 2 and all(op.startswith("BUY_LIMIT|") for _, op in a_cmds), f"Elvárt 2 pressure pending/tick, kapott: {a_cmds}"

    pends_4 = [
        {"ticket": 9101, "order_kind": "BUY_LIMIT", "price": 45480.0, "lot": 0.01},
        {"ticket": 9102, "order_kind": "BUY_LIMIT", "price": 45460.0, "lot": 0.01},
        {"ticket": 9103, "order_kind": "BUY_LIMIT", "price": 45440.0, "lot": 0.01},
        {"ticket": 9104, "order_kind": "BUY_LIMIT", "price": 45420.0, "lot": 0.01},
    ]
    intel_trim = build_btc_recon_intel(
        bid=45500.0, ask=45505.0, atr_m1=55.0, sigma=8.0, cur_v=0.0,
        live_pendings=pends_4, copilot_pending_tickets={9101, 9102, 9103, 9104},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_strong, now_ts=t0 + 20.0,
    )
    amb_trim = BtcAmbushPendingUnit()
    t_keep = amb_trim.plan_commands(intel_trim, cmd_p2, {"same_traps": []}, cfg, t0 + 20.0, sigint=sig_strong)
    assert not any(tag == "AMBUSH_TRIM" for tag, _ in t_keep), f"Pressure oldalon 4 pendinget nem szabad levágni: {t_keep}"

    h_unit = BtcHarvestTrailUnit()
    pos_sl = [
        {"ticket": 9002, "type": "BUY", "lot": 0.01, "price": 45435.0, "pnl_usd": 0.65},
        {"ticket": 9003, "type": "BUY", "lot": 0.01, "price": 45436.0, "pnl_usd": 0.64},
    ]
    intel_sl = build_btc_recon_intel(
        bid=45500.0, ask=45505.0, atr_m1=55.0, sigma=8.0, cur_v=10.0,
        live_positions=pos_sl, bot_opened_tickets={9002, 9003},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_strong, now_ts=t0 + 12.0,
    )
    h_cmds = h_unit.plan_commands(intel_sl, cmd_p2, {"trail_patience": 0.7, "defcon": 1, "harvest_secure": False}, cfg, t0 + 12.0, sigint=sig_strong)
    assert sum(1 for tag, _ in h_cmds if tag == "SL_SHIELD_BE") == 2, f"Mindkét multi-wave lábon élesednie kell SL_SHIELD_BE-nek: {h_cmds}"

    # 4. Organikus anti-ujjlenyomat jitter és konfigurálható max_pos/max_pend > 10 (16-ig)
    j_vals = [round(_organic_jitter(10.0, 0.28, t0 + k * 1.7, 45500.0 + k), 4) for k in range(8)]
    assert len(set(j_vals)) >= 6 and all(7.2 <= v <= 12.8 for v in j_vals), f"Hibás organikus jitter eloszlás: {j_vals}"

    cfg_16 = _make_cfg(wingman_mode=False)
    cfg_16.max_pos = 16
    cfg_16.max_pend = 16
    pos_12 = [{"ticket": 9200 + i, "type": "BUY", "lot": 0.01, "price": 45400.0 + i, "pnl_usd": 0.10} for i in range(12)]
    pends_12 = [{"ticket": 9300 + i, "order_kind": "BUY_LIMIT", "price": 45300.0 - i * 15, "lot": 0.01} for i in range(12)]
    intel_16 = build_btc_recon_intel(
        bid=45500.0, ask=45505.0, atr_m1=55.0, sigma=8.0, cur_v=5.0,
        live_positions=pos_12, live_pendings=pends_12,
        bot_opened_tickets={p["ticket"] for p in pos_12},
        copilot_pending_tickets={o["ticket"] for o in pends_12},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_strong, now_ts=t0 + 30.0,
    )
    app_16, _ = BtcHardSafetyGuard.filter(
        [("STRIKE_WAVE", "MARKET_BUY|0.01"), ("PRESSURE_TRAP", "BUY_LIMIT|45460.00|0.01")],
        intel_16, cfg_16,
    )
    assert app_16 == ["MARKET_BUY|0.01", "BUY_LIMIT|45460.00|0.01"], f"Guard 10-nél vágott 16 helyett: {app_16}"
    print("  ✅ Test 15 PASS")


def test_16_slow_trend_pullback_and_counter_block():
    print("[Test 16] Órás Irányhatékonyság (SLOW_TREND + 5m visszahúzódás -> SLOW_TREND_PB_L1 + ellenirány tiltás)...")
    cfg = _make_cfg(wingman_mode=False)
    cmd = BtcFaLgbmCommander(model_path="/nonexistent.pkl")
    t0 = 1_700_700_000.0

    # 60 perc tiszta emelkedő trend (45000 -> 45320 = +$320), az utolsó 5 percben -$42 visszahúzódás, most 1m +$14 fordulás
    c_60 = np.linspace(45000.0, 45340.0, 56)
    c_tail = np.array([45325.0, 45310.0, 45290.0, 45282.0, 45298.0])
    c_arr = np.concatenate([c_60, c_tail])
    h_arr = c_arr + 12.0
    l_arr = c_arr - 12.0
    curr_px = float(c_arr[-1])
    mh_trend = compute_btc_multi_horizon_intel((h_arr, l_arr, c_arr), curr_px, atr_m1=42.0)
    assert mh_trend["mh_eff_60m"] >= 0.55 and mh_trend["mh_net_60m_usd"] >= 240.0

    sig_pb = _make_sigint(fut_ret_60s=15.0, fut_ret_300s=-42.0, obi_5=0.10, wall_skew=0.05, cvd_15s_btc=3.0)
    sig_pb["short_lead_signal"] = 0.08
    intel_tr = build_btc_recon_intel(
        bid=curr_px, ask=curr_px + 5.0, atr_m1=42.0, sigma=6.0, cur_v=4.0,
        r_15s=6.0, r_1m=14.0,
        mtf_drift={"bias": "BEARISH", "strength": 0.25},
        smc_bias="BEARISH",
        wingman_mode=False, autonomous_allowed=True,
        multi_horizon=mh_trend, sigint=sig_pb, now_ts=t0,
    )
    assert intel_tr.slow_trend_dir == 1 and not intel_tr.chop_hour_active
    assert len(intel_tr.vec34) == 62

    pb_dir, pb_eff = detect_btc_slow_trend_pullback(intel_tr, sigint=sig_pb)
    assert pb_dir == 1 and pb_eff >= 0.55, f"Elvárt (1, >=0.55), kapott: {(pb_dir, pb_eff)}"

    cmd_out = cmd.decide(intel_tr, force_fallback=True, sigint=sig_pb, now_ts=t0)
    assert cmd_out["slow_trend_dir"] == 1 and cmd_out["slow_pb_dir"] == 1 and cmd_out["cmd_dir"] == 1

    sp = BtcSpearheadUnit()
    mcts_tr = BtcTacticalMctsPlanner.plan(intel_tr, cmd_out, n_rollouts=32)
    cmds_buy = sp.plan_commands(intel_tr, cmd_out, mcts_tr, cfg, t0, sigint=sig_pb)
    assert cmds_buy == [("SLOW_TREND_PB_L1", "MARKET_BUY|0.01")], f"Elvárt SLOW_TREND_PB_L1 BUY, kapott: {cmds_buy}"

    # Ellenirányú SELL próbálkozás erős SLOW_TREND (+1) ellen blokkolva kell legyen!
    sp_sell = BtcSpearheadUnit()
    cmd_counter_sell = {
        "playbook_id": 3, "cmd_dir": -1, "raid_dir": -1, "blitz_trend_dir": 0,
        "slow_trend_dir": 1, "slow_pb_dir": 0, "chop_hour_active": False, "target_units": 3.0,
    }
    sig_sell_c = _make_sigint(fut_ret_60s=-18.0, fut_ret_300s=-45.0, obi_5=-0.30, wall_skew=-0.20, cvd_15s_btc=-9.0)
    intel_sell_c = build_btc_recon_intel(
        bid=curr_px, ask=curr_px + 5.0, atr_m1=42.0, sigma=6.0, cur_v=-6.0,
        r_15s=-12.0, r_1m=-18.0,
        mtf_drift={"bias": "BEARISH", "strength": 0.65},
        smc_bias="BEARISH",
        tra_tcn={"p_long": 0.15, "p_short": 0.70, "p_noise": 0.15, "ts": t0},
        wingman_mode=False, autonomous_allowed=True,
        multi_horizon=mh_trend, sigint=sig_sell_c, now_ts=t0 + 25.0,
    )
    cmds_sell_blk = sp_sell.plan_commands(
        intel_sell_c, cmd_counter_sell, {"scale_in_dir": -1}, cfg, t0 + 25.0, sigint=sig_sell_c,
    )
    assert not any("MARKET_SELL" in c for _, c in cmds_sell_blk), f"SLOW_TREND (+1) elleni SELL átcsúszott: {cmds_sell_blk}"
    print("  ✅ Test 16 PASS")


def test_17_chop_hour_suppresses_idle_entry():
    print("[Test 17] Csapkodó Óra (CHOP_HOUR eff_60m=0.08, eff_30m=0.12) letiltja az önálló idle belépést (ATR=$85)...")
    cfg = _make_cfg(wingman_mode=False)
    cmd = BtcFaLgbmCommander(model_path="/nonexistent.pkl")
    t0 = 1_700_800_000.0

    # 60 perc oszcilláló csapkodás (+-$220 sáv, nettó +$20) -> eff60 ~ 0.05, eff30 ~ 0.05
    osc = np.array([45000.0 + 180.0 * np.sin(2.0 * np.pi * i / 10.0) for i in range(60)], dtype=np.float64)
    osc[-1] = 45020.0
    h_osc = osc + 40.0
    l_osc = osc - 40.0
    mh_chop = compute_btc_multi_horizon_intel((h_osc, l_osc, osc), 45020.0, atr_m1=85.0)
    assert mh_chop["mh_eff_60m"] < 0.24 and mh_chop["mh_eff_30m"] < 0.30

    sig_flat = _make_sigint(fut_ret_60s=8.0, fut_ret_300s=15.0, obi_5=0.10, wall_skew=0.05, cvd_15s_btc=1.5)
    sig_flat["short_lead_signal"] = 0.05
    intel_chop = build_btc_recon_intel(
        bid=45020.0, ask=45025.0, atr_m1=85.0, sigma=12.0, cur_v=2.0,
        r_15s=4.0, r_1m=10.0,
        mtf_drift={"bias": "BULLISH", "strength": 0.45},
        smc_bias="BULLISH",
        tra_tcn={"p_long": 0.55, "p_short": 0.25, "p_noise": 0.20, "ts": t0},
        wingman_mode=False, autonomous_allowed=True,
        multi_horizon=mh_chop, sigint=sig_flat, now_ts=t0,
    )
    assert intel_chop.chop_hour_active is True and intel_chop.slow_trend_dir == 0

    cmd_out = cmd.decide(intel_chop, force_fallback=True, doctrine_pressure={"idle_sec": 60.0}, sigint=sig_flat, now_ts=t0)
    assert cmd_out["chop_hour_active"] is True

    mcts_chop = BtcTacticalMctsPlanner.plan(intel_chop, cmd_out, n_rollouts=32, doctrine_pressure={"idle_sec": 60.0})
    assert len(mcts_chop["same_traps"]) == 0 and len(mcts_chop["counter_traps"]) == 0, f"CHOP_HOUR mellett passzív limit maradt: {mcts_chop}"

    sp = BtcSpearheadUnit()
    cmds_chop = sp.plan_commands(intel_chop, cmd_out, mcts_chop, cfg, t0, sigint=sig_flat, doctrine_pressure={"idle_sec": 60.0})
    assert len(cmds_chop) == 0, f"CHOP_HOUR mellett kényszerített idle belépés indult: {cmds_chop}"
    print("  ✅ Test 17 PASS")


def test_18_v6_market_brain_and_command_fidelity():
    print("── Test 18: v6 Decoupled Market Brain + Azincourt/Dunkirk/SMC-TCN Conflict/DOA Fidelity ──")
    from btc_fa_lgbm_mcts_chain.btc_l2_commander_fa_lgbm_mcts import (
        MANAGE_CLEAN_IDX,
        MARKET_ONLY_IDX,
        NOISY_OB_IDX,
        POSITION_STATE_IDX,
    )

    assert len(MARKET_ONLY_IDX) == 51 and len(MANAGE_CLEAN_IDX) == 60
    assert all(i not in MARKET_ONLY_IDX for i in POSITION_STATE_IDX)
    assert all(i not in MARKET_ONLY_IDX for i in NOISY_OB_IDX)
    assert all(i not in MANAGE_CLEAN_IDX for i in NOISY_OB_IDX)

    # 1. Fit synthetic decoupled market & manage heads -> market_feat_importance MUST have 0.0% PnL & 0.0% noisy OB
    rng = np.random.default_rng(2026)
    X_syn = rng.normal(0.0, 1.0, size=(360, BTC_INTEL_DIM)).astype(np.float32)
    y_mkt = np.where(X_syn[:, 3] + X_syn[:, 8] > 0.4, 3, np.where(X_syn[:, 0] < -0.5, 1, 0)).astype(np.int64)
    y_mng = np.where(X_syn[:, 30] < -0.8, 5, np.where(X_syn[:, 30] > 0.8, 4, 2)).astype(np.int64)
    cmd_v6 = BtcFaLgbmCommander(model_path="/nonexistent_v6.pkl")
    info_v6 = cmd_v6.fit_decoupled_heads(X_syn, y_mkt, None, X_syn, y_mng, None)
    pnl_gain = float(np.sum(cmd_v6.market_feat_importance[list(POSITION_STATE_IDX)]))
    ob_gain = float(np.sum(cmd_v6.market_feat_importance[list(NOISY_OB_IDX)]))
    assert pnl_gain == 0.0 and ob_gain == 0.0, f"PnL vagy zajos OB beszivárgott a market_pb_model-be: {pnl_gain}, {ob_gain}"
    assert info_v6["market_samples"] == 360

    # 2. AZINCOURT_HOLD (pb_id == 0) szigorú engedelmesség L4-ben (pilot_n == 0 -> 0 parancs)
    t0 = 1_797_900_000.0
    cfg = _make_cfg(wingman_mode=False)
    sig_bull = _make_sigint(fut_ret_60s=55.0, fut_ret_300s=130.0, cvd_15s_btc=12.0)
    intel_bull = build_btc_recon_intel(
        bid=45000.0, ask=45005.0, atr_m1=40.0, sigma=6.0, cur_v=10.0,
        r_15s=14.0, r_1m=35.0, smc_bias="BULLISH",
        tra_tcn={"p_long": 0.72, "p_short": 0.14, "p_noise": 0.14, "ts": t0},
        mtf_drift={"bias": "BULLISH", "strength": 0.75},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_bull, now_ts=t0,
    )
    sp_az = BtcSpearheadUnit()
    cmd_az = {"playbook_id": 0, "cmd_dir": 1, "raid_dir": 1, "blitz_trend_dir": 1, "slow_pb_dir": 1, "target_units": 3.0}
    cmds_az = sp_az.plan_commands(intel_bull, cmd_az, {"scale_in_dir": 1}, cfg, t0, sigint=sig_bull)
    assert cmds_az == [], f"AZINCOURT_HOLD mellett L4 oldalágon mégis belépett: {cmds_az}"

    # 3. SMC vs TRA-TCN ellentét blokkolja az önálló L1 belépést
    intel_conf = build_btc_recon_intel(
        bid=45000.0, ask=45005.0, atr_m1=40.0, sigma=6.0, cur_v=6.0,
        r_15s=10.0, r_1m=18.0, smc_bias="BULLISH",
        tra_tcn={"p_long": 0.15, "p_short": 0.72, "p_noise": 0.13, "ts": t0},
        mtf_drift={"bias": "BULLISH", "strength": 0.45},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_bull, now_ts=t0,
    )
    cmds_conf = sp_az.plan_commands(
        intel_conf,
        {"playbook_id": 3, "cmd_dir": 1, "raid_dir": 0, "blitz_trend_dir": 0, "target_units": 2.0},
        {"scale_in_dir": 1},
        cfg,
        t0,
        sigint=sig_bull,
    )
    assert not any("MARKET_" in c for _, c in cmds_conf), f"SMC vs TCN ellentét átcsúszott: {cmds_conf}"

    # 4. Valódi DUNKIRK_EVACUATE (pb_id == 5) kimenti az ellenséges struktúrájú bot lábat war_chest=0 mellett is!
    intel_dunk = build_btc_recon_intel(
        bid=44900.0, ask=44905.0, atr_m1=40.0, sigma=6.0, cur_v=-4.0,
        r_15s=-8.0, r_1m=-20.0, smc_bias="BEARISH",
        tra_tcn={"p_long": 0.15, "p_short": 0.72, "p_noise": 0.13, "ts": t0},
        mtf_drift={"bias": "BEARISH", "strength": 0.65},
        live_positions=[{"ticket": 5501, "type": "BUY", "price": 45020.0, "lot": 0.01, "pnl_usd": -1.20}],
        bot_opened_tickets={5501}, wingman_mode=False, autonomous_allowed=True, now_ts=t0 + 60.0,
    )
    BtcTacticalMctsPlanner.warmup()
    plan_dunk = BtcTacticalMctsPlanner.plan(
        intel_dunk,
        {"playbook_id": 5, "cmd_dir": -1, "raid_dir": 0, "blitz_trend_dir": 0, "target_units": 1.0, "trap_units": 1.0, "same_pend_units": 0.0, "dist_atr_mult": 1.3, "trail_patience": 0.35},
        n_rollouts=32,
        doctrine_pressure={"balance_war_chest_usd": 0.0, "stalemate_sec": 30.0},
    )
    assert 5501 in plan_dunk["prune_tickets"] and plan_dunk["paper_dunkirk_demoted"] is False, f"Valódi DUNKIRK nem vágta az ellenséges lábat: {plan_dunk}"

    # 5. DOA HARD_COUNTER_CUT (age >= 45s, peak < $0.20, SMC+TCN ellene -> vágja el -$1.10-en)
    flk = BtcFlankDefenseUnit()
    pos_doa_init = [{"ticket": 5502, "type": "BUY", "price": 45010.0, "lot": 0.01, "pnl_usd": 0.05}]
    intel_doa0 = build_btc_recon_intel(
        bid=45015.0, ask=45020.0, atr_m1=40.0, sigma=6.0, cur_v=1.0,
        live_positions=pos_doa_init, bot_opened_tickets={5502}, wingman_mode=False, autonomous_allowed=True, now_ts=t0,
    )
    _ = flk.plan_commands(intel_doa0, {"playbook_id": 1, "cmd_dir": 1}, {"defcon": 1, "prune_tickets": [], "counter_traps": []}, cfg, t0)

    pos_doa_late = [{"ticket": 5502, "type": "BUY", "price": 45010.0, "lot": 0.01, "pnl_usd": -1.10}]
    intel_doa1 = build_btc_recon_intel(
        bid=44900.0, ask=44905.0, atr_m1=40.0, sigma=6.0, cur_v=-4.0,
        r_15s=-8.0, r_1m=-20.0, smc_bias="BEARISH",
        tra_tcn={"p_long": 0.15, "p_short": 0.72, "p_noise": 0.13, "ts": t0 + 55.0},
        mtf_drift={"bias": "BEARISH", "strength": 0.65},
        live_positions=pos_doa_late, bot_opened_tickets={5502}, wingman_mode=False, autonomous_allowed=True, now_ts=t0 + 55.0,
    )
    doa_cmds = flk.plan_commands(intel_doa1, {"playbook_id": 2, "cmd_dir": -1}, {"defcon": 2, "prune_tickets": [], "counter_traps": []}, cfg, t0 + 55.0)
    assert ("HARD_COUNTER_CUT", "CLOSE_POS|5502") in doa_cmds, f"DOA HARD_COUNTER_CUT nem vágta el a halva született lábat -$1.10-en: {doa_cmds}"
    print("  ✅ Test 18 PASS")


def test_19_v6_1_positive_pnl_guards():
    print("── Test 19: v6.1 Offenzív Nyereség-őrszemek (L5_BAIT/Passzív Csapda tiltás, BE-W2, MEGA_VOL & Cooldown) ──")
    cfg = _make_cfg(wingman_mode=False)
    t0 = 1_799_000_000.0
    sig_bull = _make_sigint(fut_ret_60s=55.0, fut_ret_300s=160.0, obi_5=0.35, wall_skew=0.25, cvd_15s_btc=14.0)

    # 1. Alapértelmezett önálló mód: TILOS új L5_BAIT, PRESSURE_TRAP/AMBUSH_TRAP és FLANK_TRAP, DE FLANK_HEDGE STOP él!
    intel_auto = build_btc_recon_intel(
        bid=46000.0, ask=46005.0, atr_m1=55.0, sigma=8.0, cur_v=10.0,
        r_15s=14.0, r_1m=35.0, mtf_drift={"bias": "BULLISH", "strength": 0.78},
        smc_bias="BULLISH", tra_tcn={"p_long": 0.72, "p_short": 0.14, "p_noise": 0.14, "ts": t0},
        live_positions=[{"ticket": 6601, "type": "BUY", "price": 45950.0, "lot": 0.01, "pnl_usd": 0.50}],
        bot_opened_tickets={6601}, wingman_mode=False, autonomous_allowed=True, sigint=sig_bull, now_ts=t0,
    )
    cmd_p3 = {
        "playbook_id": 3, "cmd_dir": 1, "raid_dir": 1, "blitz_trend_dir": 1,
        "strike_wave_dir": 1, "pressure_level": 2, "target_units": 4.0, "same_pend_units": 4.0,
    }
    mcts_auto = {
        "tactical_arm_id": 1, "defcon": 1, "scale_in_dir": 1, "pressure_active": True, "pressure_level": 2,
        "same_traps": [("BUY_LIMIT", 45960.0, 0.01)],
        "counter_traps": [("BUY_LIMIT", 45920.0, 0.01)],
        "hedge_stop": ("SELL_STOP", 45840.0, 0.01),
    }
    bait_u = BtcL5BaitDecoyUnit()
    assert not any(tag == "L5_BAIT" for tag, _ in bait_u.plan_commands(intel_auto, cmd_p3, mcts_auto, cfg, t0, sigint=sig_bull)), "Önálló L5_BAIT átcsúszott!"
    amb_u = BtcAmbushPendingUnit()
    amb_res = amb_u.plan_commands(intel_auto, cmd_p3, mcts_auto, cfg, t0, sigint=sig_bull, be_protected_tks={6601})
    assert not any(tag in ("PRESSURE_TRAP", "AMBUSH_TRAP") for tag, _ in amb_res), f"Önálló passzív LIMIT átcsúszott: {amb_res}"
    flk_u = BtcFlankDefenseUnit()
    flk_res = flk_u.plan_commands(intel_auto, cmd_p3, mcts_auto, cfg, t0, sigint=sig_bull)
    assert any(tag == "FLANK_HEDGE" and op.startswith("SELL_STOP|") for tag, op in flk_res), f"Hiányzó FLANK_HEDGE: {flk_res}"
    assert not any(tag == "FLANK_TRAP" for tag, _ in flk_u.plan_commands(intel_auto, cmd_p3, dict(mcts_auto, hedge_stop=None), cfg, t0 + 10.0, sigint=sig_bull)), "Önálló FLANK_TRAP átcsúszott!"

    # 2. Friss NN nélkül pre_be_w2 TILTOTT, BE-SL védett W2 (be_protected_tks={9002}) ENGEDÉLYEZETT
    sp_u = BtcSpearheadUnit()
    intel_w2_nobe = build_btc_recon_intel(
        bid=46000.0, ask=46005.0, atr_m1=55.0, sigma=8.0, cur_v=12.0,
        r_15s=16.0, r_1m=35.0, mtf_drift={"bias": "BULLISH", "strength": 0.80},
        smc_bias="BULLISH", tra_tcn={"p_long": 0.72, "p_short": 0.14, "p_noise": 0.14, "ts": t0},
        live_positions=[{"ticket": 9002, "type": "BUY", "lot": 0.01, "price": 45960.0, "pnl_usd": 0.40}],
        bot_opened_tickets={9002}, wingman_mode=False, autonomous_allowed=True, sigint=sig_bull, now_ts=t0,
    )
    assert not sp_u.plan_commands(intel_w2_nobe, cmd_p3, mcts_auto, cfg, t0, sigint=sig_bull, nn_ob=None, be_protected_tks=set()), "Vak pre_be_w2 átcsúszott NN nélkül!"
    w2_be = sp_u.plan_commands(intel_w2_nobe, cmd_p3, mcts_auto, cfg, t0, sigint=sig_bull, nn_ob=None, be_protected_tks={9002})
    assert w2_be == [("STRIKE_WAVE_W2", "MARKET_BUY|0.01")], f"BE-védett W2 elmaradt: {w2_be}"

    # 3. 1_MEGA_VOL BLITZ_RAID_L1 ellentétes SMC ellen TILTOTT + HARD_COUNTER_CUT utáni 25s/60s cooldown véd bosszúbelépéstől
    sp_mv = BtcSpearheadUnit()
    intel_mv_opp = build_btc_recon_intel(
        bid=46000.0, ask=46005.0, atr_m1=120.0, sigma=22.0, cur_v=14.0,
        r_15s=18.0, r_1m=45.0, mtf_drift={"bias": "BULLISH", "strength": 0.35},
        smc_bias="BEARISH", tra_tcn={"p_long": 0.65, "p_short": 0.15, "p_noise": 0.20, "ts": t0},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_bull, now_ts=t0,
    )
    assert not sp_mv.plan_commands(
        intel_mv_opp,
        {"playbook_id": 3, "cmd_dir": 1, "raid_dir": 1, "blitz_trend_dir": 1, "target_units": 3.0},
        {"scale_in_dir": 1, "defcon": 1}, cfg, t0, sigint=sig_bull,
    ), "MEGA_VOL BLITZ_RAID_L1 ellentétes SMC ellen átcsúszott!"

    intel_mv_ok = build_btc_recon_intel(
        bid=46000.0, ask=46005.0, atr_m1=120.0, sigma=22.0, cur_v=14.0,
        r_15s=18.0, r_1m=45.0, mtf_drift={"bias": "BULLISH", "strength": 0.70},
        smc_bias="BULLISH", tra_tcn={"p_long": 0.75, "p_short": 0.12, "p_noise": 0.13, "ts": t0},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_bull, now_ts=t0,
    )
    cmd_mv = {"playbook_id": 3, "cmd_dir": 1, "raid_dir": 1, "blitz_trend_dir": 1, "target_units": 3.0}
    res_opp_rev = sp_mv.plan_commands(
        intel_mv_ok, cmd_mv, {"scale_in_dir": 1, "defcon": 1}, cfg, t0 + 10.0, sigint=sig_bull,
        last_hard_cut_ts=t0, last_hard_cut_dir=-1,
    )
    assert any("MARKET_BUY|" in op for _, op in res_opp_rev), f"M1 ellentétes irányú fordulásnak át kell mennie HardCut után: {res_opp_rev}"
    assert not sp_mv.plan_commands(
        intel_mv_ok, cmd_mv, {"scale_in_dir": 1, "defcon": 1}, cfg, t0 + 35.0, sigint=sig_bull,
        last_hard_cut_ts=t0, last_hard_cut_dir=1,
    ), "45s azonos irányú post-HardCut cooldown nem fogta meg!"
    res_after_cd = sp_mv.plan_commands(
        intel_mv_ok, cmd_mv, {"scale_in_dir": 1, "defcon": 1}, cfg, t0 + 50.0, sigint=sig_bull,
        last_hard_cut_ts=t0, last_hard_cut_dir=1,
    )
    assert any("MARKET_BUY|" in op for _, op in res_after_cd), f"50s után már indulnia kellett volna: {res_after_cd}"
    print("  ✅ Test 19 PASS")


def test_20_v6_2_peak_obedience_and_leuthen_pyramid():
    print("── Test 20: v6.2 Csúcs-Engedelmesség (BSL_SWEEP/SMC tiltás, Leuthen 1-védtelen-láb, Peak Harvest) ──")
    cfg = _make_cfg(wingman_mode=False)
    t0 = 1_799_100_000.0
    sig_bull = _make_sigint(fut_ret_60s=55.0, fut_ret_300s=155.0, obi_5=0.35, wall_skew=0.25, cvd_15s_btc=12.0)
    cmd_p3 = {"playbook_id": 3, "cmd_dir": 1, "raid_dir": 1, "blitz_trend_dir": 1, "target_units": 4.0}
    mcts_bull = {"tactical_arm_id": 1, "defcon": 1, "scale_in_dir": 1, "harvest_secure": False, "trail_patience": 0.65}
    sp = BtcSpearheadUnit()

    pos_l1_be = [{"ticket": 8001, "type": "BUY", "lot": 0.01, "price": 45700.0, "pnl_usd": 1.10}]

    # 1. BSL_SWEEP (sweep_dir = -1.0) TILTJA a BUY L2 piramist akkor is, ha L1 BE-védett!
    intel_bsl = build_btc_recon_intel(
        bid=45810.0, ask=45815.0, atr_m1=50.0, sigma=8.0, cur_v=10.0,
        r_15s=14.0, r_1m=35.0, mtf_drift={"bias": "BULLISH", "strength": 0.80},
        smc_bias="BULLISH", smc_ctx={"atr": 50.0, "sweep_dir": -1.0, "box_lo": 45400.0, "box_hi": 45900.0},
        tra_tcn={"p_long": 0.72, "p_short": 0.14, "p_noise": 0.14, "ts": t0},
        live_positions=pos_l1_be, bot_opened_tickets={8001},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_bull, now_ts=t0,
    )
    assert not sp.plan_commands(intel_bsl, cmd_p3, mcts_bull, cfg, t0, sigint=sig_bull, be_protected_tks={8001}), "BSL_SWEEP alatt átcsúszott a BUY L2 piramis!"

    # 2. Ellentétes SMC (BEARISH) TILTJA a BUY L2 piramist BE-védett L1 mellett is!
    intel_smc_opp = build_btc_recon_intel(
        bid=45810.0, ask=45815.0, atr_m1=50.0, sigma=8.0, cur_v=10.0,
        r_15s=14.0, r_1m=35.0, mtf_drift={"bias": "BULLISH", "strength": 0.80},
        smc_bias="BEARISH", smc_ctx={"atr": 50.0, "sweep_dir": 0.0, "box_lo": 45400.0, "box_hi": 45950.0},
        tra_tcn={"p_long": 0.72, "p_short": 0.14, "p_noise": 0.14, "ts": t0},
        live_positions=pos_l1_be, bot_opened_tickets={8001},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_bull, now_ts=t0,
    )
    assert not sp.plan_commands(intel_smc_opp, cmd_p3, mcts_bull, cfg, t0, sigint=sig_bull, be_protected_tks={8001}), "Ellentétes SMC alatt átcsúszott a BUY L2 piramis!"

    # 3. Leuthen szabály: L1 védett + L2 védtelen mellett L3 TILOS; ha L1 ÉS L2 is BE-védett (és tiszta az SMC/TCN), L3 ENGEDÉLYEZETT!
    pos_l2_mix = [
        {"ticket": 8001, "type": "BUY", "lot": 0.01, "price": 45700.0, "pnl_usd": 1.10},
        {"ticket": 8002, "type": "BUY", "lot": 0.01, "price": 45780.0, "pnl_usd": 0.30},
    ]
    intel_leuthen = build_btc_recon_intel(
        bid=45810.0, ask=45815.0, atr_m1=50.0, sigma=8.0, cur_v=10.0,
        r_15s=14.0, r_1m=35.0, mtf_drift={"bias": "BULLISH", "strength": 0.80},
        smc_bias="BULLISH", smc_ctx={"atr": 50.0, "sweep_dir": 0.0, "box_lo": 45400.0, "box_hi": 46200.0},
        tra_tcn={"p_long": 0.75, "p_short": 0.12, "p_noise": 0.13, "ts": t0},
        live_positions=pos_l2_mix, bot_opened_tickets={8001, 8002},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_bull, now_ts=t0,
    )
    assert not sp.plan_commands(intel_leuthen, cmd_p3, mcts_bull, cfg, t0, sigint=sig_bull, be_protected_tks={8001}), "Védtelen L2 mellett L3 átcsúszott!"
    c_l3_ok = sp.plan_commands(intel_leuthen, cmd_p3, mcts_bull, cfg, t0, sigint=sig_bull, be_protected_tks={8001, 8002})
    assert c_l3_ok == [("BLITZ_PYRAMID_L3", "MARKET_BUY|0.01")], f"Mindkét láb védett + tiszta SMC/TCN mellett elmaradt L3: {c_l3_ok}"

    # 4. BtcHarvestTrailUnit PEAK_OBEDIENCE_HARVEST: BSL_SWEEP + SMC BEARISH + TCN SHORT -> profit kimentése!
    harv = BtcHarvestTrailUnit()
    harv.be_protected_tks.add(8001)
    harv.last_sl_by_tk[8001] = (45795.0, t0)
    intel_pk_rev = build_btc_recon_intel(
        bid=45810.0, ask=45815.0, atr_m1=50.0, sigma=8.0, cur_v=-6.0,
        r_15s=-10.0, r_1m=-20.0, mtf_drift={"bias": "NEUTRAL", "strength": 0.20},
        smc_bias="BEARISH", smc_ctx={"atr": 50.0, "sweep_dir": -1.0, "box_lo": 45400.0, "box_hi": 45820.0},
        tra_tcn={"p_long": 0.14, "p_short": 0.72, "p_noise": 0.14, "ts": t0 + 1.0},
        live_positions=pos_l1_be, bot_opened_tickets={8001},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_bull, now_ts=t0 + 1.0,
    )
    h_pk = harv.plan_commands(intel_pk_rev, {"playbook_id": 2, "cmd_dir": -1}, mcts_bull, cfg, t0 + 1.0, sigint=sig_bull)
    assert ("PEAK_OBEDIENCE_HARVEST", "CLOSE_POS|8001") in h_pk, f"Hiányzó PEAK_OBEDIENCE_HARVEST csúcsfordulón: {h_pk}"
    print("  ✅ Test 20 PASS")


def test_21_v6_3_no_unprot_w2_and_no_self_hedge():
    print("── Test 21: v6.3 Szigorú Fegyelem (pre_be_w2 alapból TILTOTT + ellenoldali self-hedge TILTOTT) ──")
    cfg = _make_cfg(wingman_mode=False)
    t0 = 1_799_200_000.0
    sig_bull = _make_sigint(fut_ret_60s=55.0, fut_ret_300s=155.0, obi_5=0.35, wall_skew=0.25, cvd_15s_btc=12.0)
    nn_bull = {"nn_fresh": True, "nn_edge_180s": 0.35, "nn_rev_signal": 0.0}
    cmd_p2 = {
        "playbook_id": 3, "cmd_dir": 1, "raid_dir": 1, "blitz_trend_dir": 1,
        "strike_wave_dir": 1, "pressure_level": 2, "target_units": 4.0, "same_pend_units": 2.0,
    }
    mcts_bull = {"tactical_arm_id": 1, "defcon": 1, "scale_in_dir": 1, "pressure_active": True, "pressure_level": 2}
    sp = BtcSpearheadUnit()

    # 1. Friss nn_ob mellett is TILOS az L2/W2, ha L1 nincs be_protected_tks-ben; BE-védett L1 mellett ENGEDÉLYEZETT!
    pos_l1 = [{"ticket": 9501, "type": "BUY", "lot": 0.01, "price": 45460.0, "pnl_usd": 0.40}]
    intel_l2 = build_btc_recon_intel(
        bid=45500.0, ask=45505.0, atr_m1=55.0, sigma=8.0, cur_v=12.0,
        r_15s=16.0, r_1m=35.0, mtf_drift={"bias": "BULLISH", "strength": 0.80},
        smc_bias="BULLISH", smc_ctx={"atr": 55.0, "sweep_dir": 0.0, "box_lo": 45200.0, "box_hi": 45900.0},
        tra_tcn={"p_long": 0.72, "p_short": 0.14, "p_noise": 0.14, "ts": t0},
        live_positions=pos_l1, bot_opened_tickets={9501},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_bull, now_ts=t0,
    )
    assert not sp.plan_commands(intel_l2, cmd_p2, mcts_bull, cfg, t0, sigint=sig_bull, nn_ob=nn_bull, be_protected_tks=set()), "Védtelen W2 átcsúszott friss nn_ob mellett!"
    c_ok = sp.plan_commands(intel_l2, cmd_p2, mcts_bull, cfg, t0, sigint=sig_bull, nn_ob=nn_bull, be_protected_tks={9501})
    assert c_ok == [("STRIKE_WAVE_W2", "MARKET_BUY|0.01")], f"BE-védett W2 elmaradt: {c_ok}"

    # 2. Élő 0.01 lot SELL mellett önálló módban TILOS ellenoldali MARKET_BUY self-hedge!
    sp2 = BtcSpearheadUnit()
    pos_opp = [{"ticket": 9502, "type": "SELL", "lot": 0.01, "price": 45520.0, "pnl_usd": 0.15}]
    intel_opp = build_btc_recon_intel(
        bid=45500.0, ask=45505.0, atr_m1=55.0, sigma=8.0, cur_v=12.0,
        r_15s=16.0, r_1m=35.0, mtf_drift={"bias": "BULLISH", "strength": 0.80},
        smc_bias="BULLISH", smc_ctx={"atr": 55.0, "sweep_dir": 0.0, "box_lo": 45200.0, "box_hi": 45900.0},
        tra_tcn={"p_long": 0.72, "p_short": 0.14, "p_noise": 0.14, "ts": t0},
        live_positions=pos_opp, bot_opened_tickets={9502},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_bull, now_ts=t0,
    )
    assert not sp2.plan_commands(intel_opp, cmd_p2, mcts_bull, cfg, t0, sigint=sig_bull, nn_ob=nn_bull, be_protected_tks=set()), "Ellenoldali MARKET_BUY self-hedge átcsúszott élő SELL mellé!"
    print("  ✅ Test 21 PASS")


def test_22_v6_3_1_stalemate_push_autonomous_blocked():
    print("── Test 22: v6.3.1 STALEMATE_PUSH önálló hátsó kapu lezárása (00:26:38 replay) ──")
    cfg = _make_cfg(wingman_mode=False)
    t0 = 1_799_200_500.0
    sig_bear = _make_sigint(
        fut_ret_60s=-55.0, fut_ret_300s=-120.0,
        obi_5=-0.38, wall_skew=-0.30, cvd_15s_btc=-3.0,
    )
    sig_bear["fut_ret_15s"] = -25.0
    sig_bear["lead_score"] = -0.45
    sig_bear["short_lead"] = -0.45
    cmd_sp = {
        "playbook_id": 2, "cmd_dir": -1, "raid_dir": 0, "blitz_trend_dir": 0,
        "strike_wave_dir": 0, "pressure_level": 0, "target_units": 2.0,
        "same_pend_units": 0.0, "stalemate_sec": 197.0,
    }
    mcts_bear = {"tactical_arm_id": 1, "defcon": 1, "scale_in_dir": 0, "pressure_active": False, "pressure_level": 0}
    pos_s1 = [{"ticket": 2183692085, "type": "SELL", "lot": 0.01, "price": 45584.14, "pnl_usd": -0.20}]

    # 1. Önálló mód (pilot_n=0) + SSL_SWEEP (sweep_dir=+1.0): TILOS a 2. MARKET_SELL / STALEMATE_PUSH!
    sp1 = BtcSpearheadUnit()
    intel_auto_sw = build_btc_recon_intel(
        bid=45599.50, ask=45604.50, atr_m1=35.0, sigma=6.0, cur_v=-4.0,
        r_15s=-8.0, r_1m=-18.0, mtf_drift={"bias": "BEARISH", "strength": 0.66},
        smc_bias="BEARISH", smc_ctx={"atr": 35.0, "sweep_dir": 1.0, "box_lo": 45450.0, "box_hi": 46050.0},
        tra_tcn={"p_long": 0.12, "p_short": 0.74, "p_noise": 0.14, "ts": t0},
        live_positions=pos_s1, bot_opened_tickets={2183692085},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_bear, now_ts=t0,
    )
    c_auto_sw = sp1.plan_commands(intel_auto_sw, cmd_sp, mcts_bear, cfg, t0, sigint=sig_bear, be_protected_tks=set())
    assert not any(tag == "STALEMATE_PUSH" or "MARKET_SELL" in cmd for tag, cmd in c_auto_sw), f"Önálló SSL_SWEEP STALEMATE_PUSH átcsúszott: {c_auto_sw}"

    # 2. Önálló mód (pilot_n=0) sweep nélkül is (sweep_dir=0.0): TILOS a STALEMATE_PUSH!
    sp2 = BtcSpearheadUnit()
    intel_auto_clean = build_btc_recon_intel(
        bid=45599.50, ask=45604.50, atr_m1=35.0, sigma=6.0, cur_v=-4.0,
        r_15s=-8.0, r_1m=-18.0, mtf_drift={"bias": "BEARISH", "strength": 0.66},
        smc_bias="BEARISH", smc_ctx={"atr": 35.0, "sweep_dir": 0.0, "box_lo": 45450.0, "box_hi": 46050.0},
        tra_tcn={"p_long": 0.12, "p_short": 0.74, "p_noise": 0.14, "ts": t0},
        live_positions=pos_s1, bot_opened_tickets={2183692085},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_bear, now_ts=t0,
    )
    c_auto_clean = sp2.plan_commands(intel_auto_clean, cmd_sp, mcts_bear, cfg, t0, sigint=sig_bear, be_protected_tks=set())
    assert not any(tag == "STALEMATE_PUSH" or "MARKET_SELL" in cmd for tag, cmd in c_auto_clean), f"Önálló tiszta STALEMATE_PUSH átcsúszott: {c_auto_clean}"

    # 3. Pilóta mód (pilot_n=1), de aktív ellentétes SSL_SWEEP (+1.0): STALEMATE_PUSH továbbra is TILOS!
    sp3 = BtcSpearheadUnit()
    intel_pilot_sw = build_btc_recon_intel(
        bid=45599.50, ask=45604.50, atr_m1=35.0, sigma=6.0, cur_v=-4.0,
        r_15s=-8.0, r_1m=-18.0, mtf_drift={"bias": "BEARISH", "strength": 0.66},
        smc_bias="BEARISH", smc_ctx={"atr": 35.0, "sweep_dir": 1.0, "box_lo": 45450.0, "box_hi": 46050.0},
        tra_tcn={"p_long": 0.12, "p_short": 0.74, "p_noise": 0.14, "ts": t0},
        live_positions=pos_s1, bot_opened_tickets=set(),
        wingman_mode=False, autonomous_allowed=True, sigint=sig_bear, now_ts=t0,
    )
    c_pilot_sw = sp3.plan_commands(intel_pilot_sw, cmd_sp, mcts_bear, cfg, t0, sigint=sig_bear, be_protected_tks=set())
    assert not any(tag == "STALEMATE_PUSH" for tag, _ in c_pilot_sw), f"Pilóta SSL_SWEEP STALEMATE_PUSH átcsúszott: {c_pilot_sw}"
    print("  ✅ Test 22 PASS")


def test_23_v6_4_pilot_harmony_l2_delay_and_tight_profit_sl():
    print("── Test 23: v6.4 Pilóta-harmónia + L2 3s BE-SL késleltetés/blow-off fék + Feszes Profit-SL ──")
    cfg = _make_cfg(wingman_mode=False)
    t0 = 1_799_210_000.0

    # 1. Pilóta SELL (pilot_n=1, pilot_dir=-1): sem BtcAmbushPendingUnit, sem BtcFlankDefenseUnit
    #    nem rakhat le ellentétes BUY_LIMIT-et, de távoli BUY_STOP FLANK_HEDGE maradhat!
    pilot_sell = [{"ticket": 9901, "type": "SELL", "lot": 0.01, "price": 47230.0, "pnl_usd": 0.15}]
    intel_ps = build_btc_recon_intel(
        bid=47210.0, ask=47215.0, atr_m1=45.0, sigma=6.0, cur_v=-5.0,
        r_15s=-12.0, r_1m=-25.0, mtf_drift={"bias": "BEARISH", "strength": 0.70},
        smc_bias="BEARISH", smc_ctx={"atr": 45.0, "sweep_dir": 0.0, "box_lo": 46900.0, "box_hi": 47400.0},
        tra_tcn={"p_long": 0.18, "p_short": 0.65, "p_noise": 0.17, "ts": t0},
        live_positions=pilot_sell, bot_opened_tickets=set(),
        wingman_mode=False, autonomous_allowed=True, sigint=_make_sigint(fut_ret_60s=-30.0, fut_ret_300s=-80.0, obi_5=-0.25, wall_skew=-0.20),
        now_ts=t0,
    )
    cmd_ps = {"playbook_id": 2, "cmd_dir": -1, "raid_dir": 0, "blitz_trend_dir": 0, "strike_wave_dir": -1, "pressure_level": 1}
    mcts_ps = {
        "tactical_arm_id": 1, "defcon": 1, "scale_in_dir": 0,
        "same_traps": [("BUY_LIMIT", 47170.0, 0.01), ("SELL_LIMIT", 47260.0, 0.01)],
        "counter_traps": [("BUY_LIMIT", 47160.0, 0.01)],
        "hedge_stop": ("BUY_STOP", 47400.0, 0.01),
    }
    amb_cmds = BtcAmbushPendingUnit().plan_commands(intel_ps, cmd_ps, mcts_ps, cfg, t0, sigint=None, be_protected_tks=set())
    assert not any(c.startswith("BUY_LIMIT|") for _, c in amb_cmds), f"Pilóta SELL alá BUY_LIMIT került (Ambush): {amb_cmds}"
    assert any(c.startswith("SELL_LIMIT|") for _, c in amb_cmds), f"Pilóta SELL saját irányú SELL_LIMIT elmaradt: {amb_cmds}"

    flk_cmds = BtcFlankDefenseUnit().plan_commands(intel_ps, cmd_ps, mcts_ps, cfg, t0, sigint=None)
    assert not any(c.startswith("BUY_LIMIT|") for _, c in flk_cmds), f"Pilóta SELL alá BUY_LIMIT került (Flank): {flk_cmds}"
    assert any(tag in ("FLANK_HEDGE", "REARGUARD_SHIELD") and c.startswith("BUY_STOP|") for tag, c in flk_cmds), f"Távoli BUY_STOP hátvéd elmaradt: {flk_cmds}"

    # 2. L2 3.0s BE-SL visszaigazolási késleltetés (azonos tickben tiltva, 3.5s után engedélyezve)
    sig_bull = _make_sigint(fut_ret_60s=55.0, fut_ret_300s=155.0, obi_5=0.35, wall_skew=0.25, cvd_15s_btc=12.0)
    cmd_p2 = {
        "playbook_id": 3, "cmd_dir": 1, "raid_dir": 1, "blitz_trend_dir": 1,
        "strike_wave_dir": 1, "pressure_level": 2, "target_units": 4.0, "same_pend_units": 2.0,
    }
    mcts_bull = {"tactical_arm_id": 1, "defcon": 1, "scale_in_dir": 1, "pressure_active": True, "pressure_level": 2}
    pos_l1 = [{"ticket": 9911, "type": "BUY", "lot": 0.01, "price": 47000.0, "pnl_usd": 0.45}]
    intel_l2 = build_btc_recon_intel(
        bid=47045.0, ask=47050.0, atr_m1=40.0, sigma=6.0, cur_v=10.0,
        r_15s=18.0, r_1m=35.0, mtf_drift={"bias": "BULLISH", "strength": 0.80},
        smc_bias="BULLISH", smc_ctx={"atr": 40.0, "sweep_dir": 0.0, "box_lo": 46700.0, "box_hi": 47400.0},
        tra_tcn={"p_long": 0.72, "p_short": 0.14, "p_noise": 0.14, "ts": t0},
        live_positions=pos_l1, bot_opened_tickets={9911},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_bull, now_ts=t0,
    )
    sp = BtcSpearheadUnit()
    assert not sp.plan_commands(intel_l2, cmd_p2, mcts_bull, cfg, t0, sigint=sig_bull, be_protected_tks={9911}, be_protected_ts={9911: t0}), "Azonos tickben nyílt L2!"
    c_l2_ok = sp.plan_commands(intel_l2, cmd_p2, mcts_bull, cfg, t0 + 3.5, sigint=sig_bull, be_protected_tks={9911}, be_protected_ts={9911: t0})
    assert any(c.startswith("MARKET_BUY|") for _, c in c_l2_ok), f"3.5s BE-SL után sem nyílt L2: {c_l2_ok}"

    # 3. Blow-off szúrás-fék (r_15s=+55 >= 1.1*40=44 és same_side_pl=+0.90 >= 0.65)
    pos_l1_hi = [{"ticket": 9912, "type": "BUY", "lot": 0.01, "price": 47000.0, "pnl_usd": 0.90}]
    intel_bo = build_btc_recon_intel(
        bid=47090.0, ask=47095.0, atr_m1=40.0, sigma=8.0, cur_v=22.0,
        r_15s=55.0, r_1m=70.0, mtf_drift={"bias": "BULLISH", "strength": 0.80},
        smc_bias="BULLISH", smc_ctx={"atr": 40.0, "sweep_dir": 0.0, "box_lo": 46700.0, "box_hi": 47400.0},
        tra_tcn={"p_long": 0.72, "p_short": 0.14, "p_noise": 0.14, "ts": t0 + 5.0},
        live_positions=pos_l1_hi, bot_opened_tickets={9912},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_bull, now_ts=t0 + 5.0,
    )
    sp_bo = BtcSpearheadUnit()
    assert not sp_bo.plan_commands(intel_bo, cmd_p2, mcts_bull, cfg, t0 + 5.0, sigint=sig_bull, be_protected_tks={9912}, be_protected_ts={9912: t0}), "Blow-off szúrásba mégis nyitott L2!"

    # 4. Feszesebb bróker-oldali profit-SL nagy csúcsnál (pk_px=210, atr=50 -> >= entry + 150.0)
    harv = BtcHarvestTrailUnit()
    pos_big = [{"ticket": 9920, "type": "BUY", "lot": 0.01, "price": 47000.0, "pnl_usd": 2.10}]
    intel_big = build_btc_recon_intel(
        bid=47210.0, ask=47215.0, atr_m1=50.0, sigma=8.0, cur_v=10.0,
        r_15s=15.0, r_1m=80.0, mtf_drift={"bias": "BULLISH", "strength": 0.85},
        smc_bias="BULLISH", smc_ctx={"atr": 50.0, "sweep_dir": 0.0, "box_lo": 46800.0, "box_hi": 47500.0},
        tra_tcn={"p_long": 0.75, "p_short": 0.12, "p_noise": 0.13, "ts": t0},
        live_positions=pos_big, bot_opened_tickets={9920},
        wingman_mode=False, autonomous_allowed=True, sigint=sig_bull, now_ts=t0,
    )
    h_big = harv.plan_commands(intel_big, {"playbook_id": 3, "cmd_dir": 1, "blitz_trend_dir": 1}, mcts_bull, cfg, t0, sigint=sig_bull)
    assert any(c.startswith("MODIFY_POS_SL|9920|") for _, c in h_big), f"Hiányzó profit-SL: {h_big}"
    sl_val = float([c.split("|")[2] for _, c in h_big if c.startswith("MODIFY_POS_SL|9920|")][0])
    assert sl_val >= 47150.0, f"A profit-SL nem elég feszes ({sl_val} < 47150.0)!"
    assert harv.be_protected_ts.get(9920) == t0, f"be_protected_ts nem lett rögzítve: {harv.be_protected_ts}"
    print(f"  ✅ Test 23 PASS (profit_sl={sl_val:.2f})")


def test_24_v6_4_1_pilot_supporting_pendings_and_dynamic_trail():
    print("── Test 24: v6.4.2 Szigorú 1:1 pilóta támogató pending-létra + dinamikus N-szintes követés ──")
    cfg = _make_cfg(wingman_mode=False)
    cfg.max_pend = 12
    t0 = 1_799_220_000.0
    cmd_hold_opp = {"playbook_id": 0, "cmd_dir": -1, "raid_dir": 0, "blitz_trend_dir": 0, "target_units": 2.0, "trap_units": 1.0, "same_pend_units": 1.0}

    # 1a. pilot_n=1 (BUY, pb_id=0, cmd_dir=-1) -> PONTOSAN 1 db BUY_LIMIT támogató pending!
    pilot_buy1 = [{"ticket": 8800, "type": "BUY", "lot": 0.01, "price": 46950.0, "pnl_usd": 0.50}]
    intel_b1 = build_btc_recon_intel(
        bid=47000.0, ask=47005.0, atr_m1=45.0, sigma=6.0, cur_v=5.0,
        r_15s=10.0, r_1m=20.0, mtf_drift={"bias": "BEARISH", "strength": 0.40},
        smc_bias="BEARISH", smc_ctx={"atr": 45.0, "sweep_dir": 0.0, "box_lo": 46800.0, "box_hi": 47200.0},
        tra_tcn={"p_long": 0.25, "p_short": 0.50, "p_noise": 0.25, "ts": t0},
        live_positions=pilot_buy1, bot_opened_tickets=set(), live_pendings=[], copilot_pending_tickets=set(),
        wingman_mode=False, autonomous_allowed=True, sigint=None, now_ts=t0,
    )
    mcts_b1 = BtcTacticalMctsPlanner.plan(intel_b1, cmd_hold_opp, n_rollouts=32)
    same_b1 = mcts_b1.get("same_traps", [])
    assert len(same_b1) == 1 and same_b1[0][0] == "BUY_LIMIT", f"pilot_n=1 esetén pontosan 1 BUY_LIMIT kellene: {same_b1}"

    # 1b. pilot_n=5 (BUY) -> feltölti az 5-ös létra hiányzó elemeit (nincs 3-as plafon!)
    pilot_buys5 = [
        {"ticket": 8801 + i, "type": "BUY", "lot": 0.01, "price": 46940.0 + i * 5.0, "pnl_usd": 0.40}
        for i in range(5)
    ]
    existing_2 = [
        {"ticket": 7101, "order_kind": "BUY_LIMIT", "price": 46975.25, "lot": 0.01},
        {"ticket": 7102, "order_kind": "BUY_LIMIT", "price": 46955.00, "lot": 0.01},
    ]
    intel_b5 = build_btc_recon_intel(
        bid=47000.0, ask=47005.0, atr_m1=45.0, sigma=6.0, cur_v=5.0,
        r_15s=10.0, r_1m=20.0, mtf_drift={"bias": "BEARISH", "strength": 0.40},
        smc_bias="BEARISH", smc_ctx={"atr": 45.0, "sweep_dir": 0.0, "box_lo": 46800.0, "box_hi": 47200.0},
        tra_tcn={"p_long": 0.25, "p_short": 0.50, "p_noise": 0.25, "ts": t0},
        live_positions=pilot_buys5, bot_opened_tickets=set(), live_pendings=existing_2, copilot_pending_tickets={7101, 7102},
        wingman_mode=False, autonomous_allowed=True, sigint=None, now_ts=t0,
    )
    mcts_b5 = BtcTacticalMctsPlanner.plan(intel_b5, cmd_hold_opp, n_rollouts=32)
    same_b5 = mcts_b5.get("same_traps", [])
    assert len(same_b5) == 3 and all(ok == "BUY_LIMIT" for ok, _, _ in same_b5), f"pilot_n=5 (2 meglévő) -> 3 új BUY_LIMIT kellene: {same_b5}"
    amb_b = BtcAmbushPendingUnit()
    p_cmds = amb_b.plan_commands(intel_b5, cmd_hold_opp, mcts_b5, cfg, t0, sigint=None, be_protected_tks=set())
    assert sum(1 for _, c in p_cmds if c.startswith("BUY_LIMIT|")) >= 2, f"Ambush nem helyezett ki >=2 új BUY_LIMIT-et: {p_cmds}"
    assert not any(c.startswith("SELL_LIMIT|") for _, c in p_cmds), f"BUY pilóta mellé SELL_LIMIT került: {p_cmds}"

    # 2. 5 meglévő bot BUY_LIMIT + pilot_n=5 -> AMBUSH_TRIM NEM vágja 3-ra, és +60$ emelkedésnél PILOT_PEND_FOLLOW feljebb húzza őket (kézi 7199 érintetlen!)
    bot_pends_5 = [
        {"ticket": 7101, "order_kind": "BUY_LIMIT", "price": 46975.0, "lot": 0.01},
        {"ticket": 7102, "order_kind": "BUY_LIMIT", "price": 46950.0, "lot": 0.01},
        {"ticket": 7103, "order_kind": "BUY_LIMIT", "price": 46925.0, "lot": 0.01},
        {"ticket": 7104, "order_kind": "BUY_LIMIT", "price": 46900.0, "lot": 0.01},
        {"ticket": 7105, "order_kind": "BUY_LIMIT", "price": 46875.0, "lot": 0.01},
        {"ticket": 7199, "order_kind": "BUY_LIMIT", "price": 46820.0, "lot": 0.01},  # kézi pending!
    ]
    intel_up = build_btc_recon_intel(
        bid=47060.0, ask=47065.0, atr_m1=45.0, sigma=6.0, cur_v=6.0,
        r_15s=12.0, r_1m=40.0, mtf_drift={"bias": "BULLISH", "strength": 0.60},
        smc_bias="BULLISH", smc_ctx={"atr": 45.0, "sweep_dir": 0.0, "box_lo": 46800.0, "box_hi": 47300.0},
        tra_tcn={"p_long": 0.60, "p_short": 0.20, "p_noise": 0.20, "ts": t0 + 10.0},
        live_positions=pilot_buys5, bot_opened_tickets=set(), live_pendings=bot_pends_5,
        copilot_pending_tickets={7101, 7102, 7103, 7104, 7105},
        wingman_mode=False, autonomous_allowed=True, sigint=None, now_ts=t0 + 10.0,
    )
    f_cmds = amb_b.plan_commands(intel_up, cmd_hold_opp, mcts_b5, cfg, t0 + 10.0, sigint=None, be_protected_tks=set())
    assert not any(tag == "AMBUSH_TRIM" for tag, _ in f_cmds), f"pilot_n=5 mellett 5 bot BUY_LIMIT-et levágott: {f_cmds}"
    assert any(tag == "PILOT_PEND_FOLLOW" and c.startswith("MODIFY|7101|") for tag, c in f_cmds), f"Hiányzó PILOT_PEND_FOLLOW feljebb húzás: {f_cmds}"
    assert not any("7199" in c for _, c in f_cmds), f"Kézi pendinget módosított: {f_cmds}"
    new_7101 = float([c.split("|")[2] for _, c in f_cmds if c.startswith("MODIFY|7101|")][0])
    assert new_7101 > 46975.0, f"BUY_LIMIT nem felfelé mozgott: {new_7101}"

    # 3. Gyors esés + túl közeli pending (<14$) -> PILOT_PEND_ADJUST biztonságosan lejjebb húzza!
    close_pends_b = [{"ticket": 7108, "order_kind": "BUY_LIMIT", "price": 46990.0, "lot": 0.01}]
    intel_drop = build_btc_recon_intel(
        bid=47000.0, ask=47005.0, atr_m1=45.0, sigma=6.0, cur_v=-18.0,
        r_15s=-25.0, r_1m=-40.0, mtf_drift={"bias": "BEARISH", "strength": 0.50},
        smc_bias="BEARISH", smc_ctx={"atr": 45.0, "sweep_dir": 0.0, "box_lo": 46800.0, "box_hi": 47300.0},
        tra_tcn={"p_long": 0.25, "p_short": 0.55, "p_noise": 0.20, "ts": t0 + 20.0},
        live_positions=pilot_buy1, bot_opened_tickets=set(), live_pendings=close_pends_b, copilot_pending_tickets={7108},
        wingman_mode=False, autonomous_allowed=True, sigint=None, now_ts=t0 + 20.0,
    )
    a_cmds = BtcAmbushPendingUnit().plan_commands(intel_drop, cmd_hold_opp, mcts_b1, cfg, t0 + 20.0, sigint=None, be_protected_tks=set())
    assert any(tag == "PILOT_PEND_ADJUST" and c.startswith("MODIFY|7108|") for tag, c in a_cmds), f"Hiányzó PILOT_PEND_ADJUST visszahúzás: {a_cmds}"
    new_7108 = float([c.split("|")[2] for _, c in a_cmds if c.startswith("MODIFY|7108|")][0])
    assert new_7108 < 46990.0, f"BUY_LIMIT nem lefelé húzódott vissza: {new_7108}"

    # 4. SELL pilóta (pilot_dir=-1): eső árban SELL_LIMIT-et lejjebb mozgat!
    pilot_sells = [{"ticket": 8810, "type": "SELL", "lot": 0.01, "price": 47080.0, "pnl_usd": 0.60}]
    pends_s = [{"ticket": 7201, "order_kind": "SELL_LIMIT", "price": 47085.0, "lot": 0.01}]
    intel_sd = build_btc_recon_intel(
        bid=47000.0, ask=47005.0, atr_m1=45.0, sigma=6.0, cur_v=-6.0,
        r_15s=-15.0, r_1m=-45.0, mtf_drift={"bias": "BEARISH", "strength": 0.70},
        smc_bias="BEARISH", smc_ctx={"atr": 45.0, "sweep_dir": 0.0, "box_lo": 46800.0, "box_hi": 47300.0},
        tra_tcn={"p_long": 0.20, "p_short": 0.60, "p_noise": 0.20, "ts": t0 + 30.0},
        live_positions=pilot_sells, bot_opened_tickets=set(), live_pendings=pends_s, copilot_pending_tickets={7201},
        wingman_mode=False, autonomous_allowed=True, sigint=None, now_ts=t0 + 30.0,
    )
    sf_cmds = BtcAmbushPendingUnit().plan_commands(intel_sd, cmd_hold_opp, mcts_b1, cfg, t0 + 30.0, sigint=None, be_protected_tks=set())
    assert any(tag == "PILOT_PEND_FOLLOW" and c.startswith("MODIFY|7201|") for tag, c in sf_cmds), f"Hiányzó SELL PILOT_PEND_FOLLOW lefelé húzás: {sf_cmds}"
    new_7201 = float([c.split("|")[2] for _, c in sf_cmds if c.startswith("MODIFY|7201|")][0])
    assert new_7201 < 47085.0, f"SELL_LIMIT nem lefelé mozgott: {new_7201}"
    print(f"  ✅ Test 24 PASS (1:1 n=1->1, n=5->5, 7101->{new_7101:.2f}, 7108->{new_7108:.2f}, 7201->{new_7201:.2f})")


def test_25_v6_5_auto_wingman_rearguard_and_resistance_pursuit():
    print("── Test 25: v6.5 Automatikus Szárnysegéd (1:1 Hátvéd + Üldözés ellenállásig + Azonnali visszavonulás + lot-felismerés) ──")
    from smc_live_trader import SMCLiveTrader

    cfg = _make_cfg(wingman_mode=False)
    cfg.max_pend = 6
    t0 = 1_799_230_000.0
    cmd_wm = {"playbook_id": 0, "cmd_dir": 1, "raid_dir": 0, "blitz_trend_dir": 0}
    mcts_wm = {"tactical_arm_id": 0, "defcon": 1, "scale_in_dir": 0, "hedge_stop": None, "counter_traps": []}

    # 1a. 1:1 Hátvéd kihelyezés (pilot_n=3, BUY -> max 2 új SELL_STOP / tick)
    pilot_b3 = [{"ticket": 9101 + i, "type": "BUY", "lot": 0.01, "price": 47000.0 + i * 5.0, "pnl_usd": 0.40} for i in range(3)]
    intel_rg0 = build_btc_recon_intel(
        bid=47050.0, ask=47055.0, atr_m1=45.0, sigma=6.0, cur_v=6.0,
        r_15s=12.0, r_1m=30.0, mtf_drift={"bias": "BULLISH", "strength": 0.70},
        smc_bias="BULLISH", smc_ctx={"atr": 45.0, "sweep_dir": 0.0, "box_lo": 46800.0, "box_hi": 47400.0},
        tra_tcn={"p_long": 0.65, "p_short": 0.15, "p_noise": 0.20, "ts": t0},
        live_positions=pilot_b3, bot_opened_tickets=set(), live_pendings=[], copilot_pending_tickets=set(),
        wingman_mode=False, autonomous_allowed=True, sigint=None, now_ts=t0,
    )
    flk = BtcFlankDefenseUnit()
    c_rg0 = flk.plan_commands(intel_rg0, cmd_wm, mcts_wm, cfg, t0, sigint=None)
    rg_new = [(tag, c) for tag, c in c_rg0 if tag == "REARGUARD_SHIELD" and c.startswith("SELL_STOP|")]
    assert len(rg_new) == 2, f"Elvárt 2 új REARGUARD_SHIELD SELL_STOP (max 2/tick), kapott: {c_rg0}"
    app_rg, _ = BtcHardSafetyGuard.filter(c_rg0, intel_rg0, cfg, inflight_pends=0)
    assert len(app_rg) == 2, f"HardSafetyGuard levágta a REARGUARD_SHIELD-et: {app_rg}"

    # 1b. 3 meglévő SELL_STOP mellett áremelkedés (+120$) -> REARGUARD_TRAIL feljebb húzza őket!
    bot_rgs_3 = [
        {"ticket": 6101, "order_kind": "SELL_STOP", "price": 46930.0, "lot": 0.01},
        {"ticket": 6102, "order_kind": "SELL_STOP", "price": 46890.0, "lot": 0.01},
        {"ticket": 6103, "order_kind": "SELL_STOP", "price": 46850.0, "lot": 0.01},
    ]
    intel_rg_up = build_btc_recon_intel(
        bid=47170.0, ask=47175.0, atr_m1=45.0, sigma=6.0, cur_v=10.0,
        r_15s=15.0, r_1m=50.0, mtf_drift={"bias": "BULLISH", "strength": 0.75},
        smc_bias="BULLISH", smc_ctx={"atr": 45.0, "sweep_dir": 0.0, "box_lo": 46800.0, "box_hi": 47500.0},
        tra_tcn={"p_long": 0.65, "p_short": 0.15, "p_noise": 0.20, "ts": t0 + 10.0},
        live_positions=pilot_b3, bot_opened_tickets=set(), live_pendings=bot_rgs_3, copilot_pending_tickets={6101, 6102, 6103},
        wingman_mode=False, autonomous_allowed=True, sigint=None, now_ts=t0 + 10.0,
    )
    c_rg_tr = flk.plan_commands(intel_rg_up, cmd_wm, mcts_wm, cfg, t0 + 10.0, sigint=None)
    assert any(tag == "REARGUARD_TRAIL" and c.startswith("MODIFY|6101|") for tag, c in c_rg_tr), f"Hiányzó REARGUARD_TRAIL: {c_rg_tr}"
    new_rg_px = float([c.split("|")[2] for _, c in c_rg_tr if c.startswith("MODIFY|6101|")][0])
    assert new_rg_px > 46930.0, f"SELL_STOP hátvéd nem felfelé követte a BUY-t: {new_rg_px}"

    # 1c. Ha pilot_n 1-re csökken -> REARGUARD_TRIM visszavágja a legtávolabbi hátvédet!
    intel_rg_trim = build_btc_recon_intel(
        bid=47047.0, ask=47052.0, atr_m1=45.0, sigma=6.0, cur_v=2.0,
        r_15s=2.0, r_1m=5.0, mtf_drift={"bias": "BULLISH", "strength": 0.60},
        smc_bias="BULLISH", smc_ctx={"atr": 45.0, "sweep_dir": 0.0, "box_lo": 46800.0, "box_hi": 47500.0},
        tra_tcn={"p_long": 0.55, "p_short": 0.25, "p_noise": 0.20, "ts": t0 + 20.0},
        live_positions=pilot_b3[:1], bot_opened_tickets=set(), live_pendings=bot_rgs_3, copilot_pending_tickets={6101, 6102, 6103},
        wingman_mode=False, autonomous_allowed=True, sigint=None, now_ts=t0 + 20.0,
    )
    c_rg_trim = BtcFlankDefenseUnit().plan_commands(intel_rg_trim, cmd_wm, mcts_wm, cfg, t0 + 20.0, sigint=None)
    assert ("REARGUARD_TRIM", "CANCEL|6103") in c_rg_trim, f"Hiányzó REARGUARD_TRIM a legtávolabbira: {c_rg_trim}"

    # 2. Üldözés ellenállásig vs azonnali visszavonulás (0.29 lot kézi @ pk=+$8.68)
    fl_chase, gb_chase, lbl_chase = SMCLiveTrader._compute_btc_tiered_trail_floor(
        8.68, net_lots=0.29, atr_m1=45.0, pos_count=1, has_manual=True, resistance_hit=False
    )
    assert lbl_chase == "T1_AMBUSH" and gb_chase >= 5.00 and fl_chase <= 3.68, f"Szabad úton túl szűk padló 0.29 loton: {(fl_chase, gb_chase, lbl_chase)}"
    fl_res, gb_res, lbl_res = SMCLiveTrader._compute_btc_tiered_trail_floor(
        8.68, net_lots=0.29, atr_m1=45.0, pos_count=1, has_manual=True, resistance_hit=True
    )
    assert lbl_res == "WINGMAN_RES_EXIT" and fl_res >= 7.50, f"Ellenállásnál nem szorosította azonnal a zárást: {(fl_res, gb_res, lbl_res)}"

    # 3. Kézi lot-felismerés képlete p_prof mellett (+10$ elmozdulás, +$2.90 profit -> 0.29 lot)
    pts, pnl_est, mult = 10.0, 2.90, 1.0
    inf_lot = round(max(0.01, pnl_est / (pts * mult)), 2)
    assert inf_lot == 0.29, f"Lot inference hiba: {inf_lot}"
    print(f"  ✅ Test 25 PASS (rg_trail={new_rg_px:.2f}, chase={fl_chase}/{gb_chase}, res_exit={fl_res}/{gb_res})")


if __name__ == "__main__":
    test_1_blitz_trend()
    test_2_blitz_raid_broker_sl_pyramid()
    test_3_tiered_peak_and_0453_replay()
    test_4_62dim_model_and_e2e_chain()
    test_5_battlefield_v2_and_neural_ob()
    test_6_high_atr_no_nullszaldo_guards()
    test_7_deep_l2_30dim_and_anti_trap()
    test_8_hysteresis_and_execution_coherence()
    test_9_pyramid_trap_anchor_and_intent_slippage()
    test_10_wall_pull_deception_hold()
    test_11_multi_unit_support_and_orderbook_ladder()
    test_12_ambush_distant_shield_and_lot_scaled_trail()
    test_13_offensive_raid_unlock_and_bait_cut()
    test_14_battlefield_relocation_sacrifice()
    test_15_multiwave_strike_and_pressure_pendings()
    test_16_slow_trend_pullback_and_counter_block()
    test_17_chop_hour_suppresses_idle_entry()
    test_18_v6_market_brain_and_command_fidelity()
    test_19_v6_1_positive_pnl_guards()
    test_20_v6_2_peak_obedience_and_leuthen_pyramid()
    test_21_v6_3_no_unprot_w2_and_no_self_hedge()
    test_22_v6_3_1_stalemate_push_autonomous_blocked()
    test_23_v6_4_pilot_harmony_l2_delay_and_tight_profit_sl()
    test_24_v6_4_1_pilot_supporting_pendings_and_dynamic_trail()
    test_25_v6_5_auto_wingman_rearguard_and_resistance_pursuit()
    print("\n🎉 MIND A 25 TESZTCSOMAG 100% SIKERES!")
