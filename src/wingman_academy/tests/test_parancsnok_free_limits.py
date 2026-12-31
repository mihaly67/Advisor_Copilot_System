#!/usr/bin/env python3
"""Unit tests for Parancsnok free pending count, multiple live entries, and free spacing/distance."""
import sys
import time
from types import SimpleNamespace

import numpy as np

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from copilot_config import resolve_free_cap
from btc_fa_lgbm_mcts_chain.btc_l1_recon_intel_fa_lgbm_mcts import BtcReconIntelSnapshot
from btc_fa_lgbm_mcts_chain.btc_l2_commander_fa_lgbm_mcts import PARAM_BOUNDS
from btc_fa_lgbm_mcts_chain.btc_l3_tactical_mcts_fa_lgbm import BtcTacticalMctsPlanner
from btc_fa_lgbm_mcts_chain.btc_l4_units_exec_fa_lgbm_mcts import (
    BtcAmbushPendingUnit,
    BtcHardSafetyGuard,
    BtcSpearheadUnit,
)


def _make_intel(
    bid=50000.0,
    ask=50005.0,
    atr=40.0,
    live_positions=None,
    live_pendings=None,
    bot_tickets=None,
    pend_tickets=None,
    pilot_n=0,
):
    pos = live_positions or []
    pends = live_pendings or []
    vec = np.zeros(62, dtype=np.float64)
    vec[11] = 0.35  # mtf_drift bullish
    vec[24] = (ask - bid) / max(atr, 1.0)
    buy_lots = sum(float(p.get("lot", 0.01)) for p in pos if p.get("type") == "BUY")
    sell_lots = sum(float(p.get("lot", 0.01)) for p in pos if p.get("type") == "SELL")
    buy_pl = sum(float(p.get("pnl_usd", 0.0)) for p in pos if p.get("type") == "BUY")
    sell_pl = sum(float(p.get("pnl_usd", 0.0)) for p in pos if p.get("type") == "SELL")
    bot_set = set(bot_tickets or [])
    bot_pos = [p for p in pos if int(p.get("ticket", 0)) in bot_set]
    return BtcReconIntelSnapshot(
        vec34=vec,
        bid=bid,
        ask=ask,
        mid=0.5 * (bid + ask),
        spread=ask - bid,
        atr_m1=atr,
        sigma=12.0,
        cur_v=5.0,
        r_15s=10.0,
        r_1m=20.0,
        ema_rtt_sec=0.5,
        signal_dir=1,
        composite_score=0.45,
        alignment_score=0.80,
        hmm_shock_against=False,
        pilot_pos=[p for p in pos if int(p.get("ticket", 0)) not in bot_set],
        bot_pos=bot_pos,
        pilot_dir=1 if pilot_n > 0 else 0,
        pilot_n=pilot_n,
        pilot_pnl_usd=0.10 * pilot_n,
        pilot_lots=0.01 * pilot_n,
        bot_n=len(bot_pos),
        bot_lots=sum(float(p.get("lot", 0.01)) for p in bot_pos),
        buy_lots=buy_lots,
        sell_lots=sell_lots,
        buy_pl=buy_pl,
        sell_pl=sell_pl,
        tot_pl=buy_pl + sell_pl,
        peak_pl=max(0.0, buy_pl + sell_pl),
        lot_unit=0.01,
        live_positions=pos,
        live_pendings=pends,
        bot_opened_tickets=bot_set,
        copilot_pending_tickets=set(pend_tickets or []),
        autonomous_allowed=True,
        wingman_mode=False,
        mode_str="AUTONOMOUS",
        tcn_dir=1,
        tcn_edge=0.25,
        smc_dir=1,
        same_pends=sum(1 for o in pends if str(o.get("order_kind", "")).startswith("BUY")),
        ctr_pends=sum(1 for o in pends if str(o.get("order_kind", "")).startswith("SELL")),
        sig_fresh=True,
        fut_ret_300s=150.0,
        has_bot_whitelist=True,
        has_pend_whitelist=True,
        ts=time.time(),
    )


def _make_cfg(**kw):
    base = dict(
        max_pos=0,
        max_pend=0,
        pend_rings=0,
        pend_dist_min=0.0,
        pend_ring_step=0.0,
        pend_vol_mult=0.0,
        entry_mode="hybrid",
        wingman_mode=False,
        btc_wingman_autonomous=True,
        sl_duelist_mode=False,
        speed_mult=1.0,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_resolve_free_cap_and_l2_bounds():
    assert resolve_free_cap(0) == 999
    assert resolve_free_cap(-5) == 999
    assert resolve_free_cap(None) == 999
    assert resolve_free_cap(25) == 25
    assert resolve_free_cap(10) == 10
    lo, hi = PARAM_BOUNDS["dist_atr_mult"]
    assert lo <= 0.15 and hi >= 6.0


def test_hard_safety_guard_allows_above_24_when_unlimited_and_honors_finite():
    pos = [{"ticket": i + 1, "type": "BUY", "lot": 0.01, "price": 49500.0 + i * 20, "pnl_usd": 0.2} for i in range(26)]
    pends = [{"ticket": 100 + i, "order_kind": "BUY_LIMIT", "price": 49000.0 - i * 10, "lot": 0.01} for i in range(26)]
    intel = _make_intel(live_positions=pos, live_pendings=pends, bot_tickets=[p["ticket"] for p in pos])

    tagged = [("SPEARHEAD", "MARKET_BUY|0.01"), ("AMBUSH_TRAP", "BUY_LIMIT|49990.00|0.01")]
    approved, _ = BtcHardSafetyGuard.filter(tagged, intel, _make_cfg(max_pos=0, max_pend=0))
    assert "MARKET_BUY|0.01" in approved
    assert "BUY_LIMIT|49990.00|0.01" in approved

    # Finite cap 15 blocks when 26 open
    approved_fin, _ = BtcHardSafetyGuard.filter(tagged, intel, _make_cfg(max_pos=15, max_pend=20))
    assert approved_fin == []

    # Finite cap 30 allows
    approved_30, _ = BtcHardSafetyGuard.filter(tagged, intel, _make_cfg(max_pos=30, max_pend=30))
    assert "MARKET_BUY|0.01" in approved_30
    assert "BUY_LIMIT|49990.00|0.01" in approved_30


def test_spearhead_opens_multi_live_entries_without_be_shield_or_bot_cap():
    unit = BtcSpearheadUnit()
    now_ts = time.time()
    cmd_out = {
        "playbook_id": 3,
        "cmd_dir": 1,
        "blitz_trend_dir": 1,
        "raid_dir": 1,
        "strike_wave_dir": 1,
        "pressure_level": 1,
        "target_units": 2.0,  # previously choked max_bot_side to 2!
    }
    mcts_plan = {"tactical_arm_id": 1, "scale_in_dir": 1, "defcon": 1}
    cfg = _make_cfg(max_pos=0, max_pend=0)

    # Test opening 2nd, 3rd, and 6th live entry with NO BE shield on prior legs
    for existing_n in (1, 2, 5):
        pos = [
            {
                "ticket": i + 1,
                "type": "BUY",
                "lot": 0.01,
                "price": 49700.0 + i * 35.0,
                "pnl_usd": 0.05,  # small profit, NOT BE-SL protected!
            }
            for i in range(existing_n)
        ]
        intel = _make_intel(
            bid=50000.0,
            ask=50005.0,
            atr=40.0,
            live_positions=pos,
            bot_tickets=[p["ticket"] for p in pos],
        )
        unit.last_exec_ts = now_ts - 60.0
        cmds = unit.plan_commands(
            intel, cmd_out, mcts_plan, cfg, now_ts, be_protected_tks=set()
        )
        assert any(c[1].startswith("MARKET_BUY|") for c in cmds), (
            f"Expected MARKET_BUY at existing_n={existing_n}, got cmds={cmds}, reason={unit.last_block_reason}"
        )


def test_l3_mcts_free_distance_spacing_and_more_than_5_levels():
    intel = _make_intel(bid=50000.0, ask=50005.0, atr=40.0)
    cmd_out = {
        "playbook_id": 3,
        "cmd_dir": 1,
        "target_units": 5.0,
        "trap_units": 1.0,
        "same_pend_units": 2.0,
        "dist_atr_mult": 0.40,
        "trail_patience": 0.55,
    }
    # Custom tight panel distance & spacing ($5.50 base? broker_min_d = 1.05*5 = 5.25; step = $3.00)
    cfg_tight = _make_cfg(max_pos=0, max_pend=0, pend_rings=8, pend_dist_min=5.5, pend_ring_step=3.0)
    plan_tight = BtcTacticalMctsPlanner.plan(intel, cmd_out, n_rollouts=32, cfg=cfg_tight)
    traps = plan_tight["same_traps"]
    assert len(traps) == 8, f"Expected 8 levels, got {len(traps)}"
    assert abs(plan_tight["pend_base_dist"] - 5.5) < 0.05
    assert abs(plan_tight["pend_step_dist"] - 3.0) < 0.05
    assert abs(traps[0][1] - (50000.0 - 5.5)) < 0.05
    assert abs((traps[0][1] - traps[1][1]) - 3.0) < 0.05

    # AUTO mode respects wide vs tight dist_atr_mult freely
    cmd_wide = dict(cmd_out, dist_atr_mult=5.0)
    plan_auto_tight = BtcTacticalMctsPlanner.plan(intel, cmd_out, n_rollouts=32, cfg=_make_cfg())
    plan_auto_wide = BtcTacticalMctsPlanner.plan(intel, cmd_wide, n_rollouts=32, cfg=_make_cfg())
    assert plan_auto_wide["pend_base_dist"] > plan_auto_tight["pend_base_dist"] * 5.0


def test_ambush_tight_spacing_and_no_trim_to_3():
    unit = BtcAmbushPendingUnit()
    now_ts = time.time()
    # 6 existing bot BUY_LIMIT pendings spaced $3 apart
    pends = [
        {"ticket": 200 + i, "order_kind": "BUY_LIMIT", "price": 49994.0 - i * 3.0, "lot": 0.01}
        for i in range(6)
    ]
    intel = _make_intel(
        bid=50000.0,
        ask=50005.0,
        atr=40.0,
        live_positions=[{"ticket": 1, "type": "BUY", "lot": 0.01, "price": 49990.0, "pnl_usd": 0.1}],
        live_pendings=pends,
        bot_tickets=[1],
        pend_tickets=[o["ticket"] for o in pends],
    )
    cmd_out = {"playbook_id": 3, "cmd_dir": 1, "pressure_level": 0, "strike_wave_dir": 0, "raid_dir": 0}
    mcts_plan = {
        "cancel_same_pends": False,
        "pend_base_dist": 6.0,
        "pend_step_dist": 3.0,
        "same_traps": [("BUY_LIMIT", 49976.0, 0.01)],  # $3 away from lowest existing (49979.0)!
    }
    cfg = _make_cfg(max_pos=0, max_pend=0, pend_dist_min=6.0, pend_ring_step=3.0)
    unit.last_clean_ts = now_ts - 60.0
    unit.last_place_ts = now_ts - 60.0
    cmds = unit.plan_commands(intel, cmd_out, mcts_plan, cfg, now_ts)
    assert not any(t == "AMBUSH_TRIM" for t, _ in cmds), f"Should NOT trim 6 pendings when unlimited: {cmds}"
    assert any(t in ("AMBUSH_TRAP", "PRESSURE_TRAP") and c == "BUY_LIMIT|49976.00|0.01" for t, c in cmds), (
        f"Should place tightly-spaced pending at $3 gap: cmds={cmds}, reason={unit.last_block_reason}"
    )


def _make_stub_trader(sent):
    from smc_live_trader import SMCLiveTrader

    t = object.__new__(SMCLiveTrader)
    t.symbol = "BTCUSD"
    t.copilot_cfg = SimpleNamespace(trading_enabled=True, arena_reset_loss=-10.0, wingman_mode=False)
    t.open_positions_count = 0
    t.pending_orders_count = 0
    t.total_pos_profit = 0.0
    t.account_equity = 909000.0
    t.live_positions = []
    t.live_pendings = []
    t._bot_opened_tickets = set()
    t._copilot_pending_tickets = set()
    t._last_basket_close_ts = 0.0
    t._last_bot_close_pos_ts = 0.0
    t._last_post_close_pend_sweep_ts = 0.0
    t._pending_extra_reward = 0.0
    t.wrong_dir_penalty_total = 0.0
    t.safety_cuts_count = 0
    t.closed_tickets_cooldown = {}
    t.send_ea_command = lambda cmd: (sent.append(cmd) or True)
    t._log_decision_event = lambda *a, **kw: None
    t._is_btc_fa_lgbm_mcts_active = lambda: False
    return t


def test_close_basket_always_sends_close_pendings_first():
    sent = []
    t = _make_stub_trader(sent)
    t.live_pendings = [
        {"ticket": 2205341737, "order_kind": "SELL_LIMIT", "price": 50845.65, "lot": 0.17},
        {"ticket": 2205361483, "order_kind": "SELL_LIMIT", "price": 50850.00, "lot": 0.01},
    ]
    t._close_basket_orders_safe(True, keep_counter_pends=True, win_dir=1)
    assert sent[0] == "CEASE_FIRE", f"Expected CEASE_FIRE first (0ms delay), got {sent}"
    assert sent[1] == "CLOSE_PENDINGS", f"Expected CLOSE_PENDINGS right after CEASE_FIRE, got {sent}"
    assert "CANCEL|2205341737" in sent and "CANCEL|2205361483" in sent
    assert "CLOSE_PROFIT" not in sent and "CLOSE_LOSSES" not in sent, f"Redundant close cmds found: {sent}"


def test_arena_loss_reset_sends_close_pendings_and_protects_manual_pos():
    sent = []
    t = _make_stub_trader(sent)
    t.open_positions_count = 2
    t.live_positions = [
        {"ticket": 1001, "type": "SELL", "lot": 0.03, "pnl_usd": -12.0},
        {"ticket": 9999, "type": "BUY", "lot": 0.02, "pnl_usd": -4.0},
    ]
    t._bot_opened_tickets = {1001}
    t.live_pendings = [{"ticket": 2001, "order_kind": "SELL_LIMIT", "price": 50800.0, "lot": 0.17}]
    fired = t._trigger_arena_loss_reset(1000.0)
    assert fired is True
    assert sent[0] == "CLOSE_PENDINGS", f"Expected CLOSE_PENDINGS first, got {sent}"
    assert "CLOSE_POS|1001" in sent, f"Bot ticket 1001 must close: {sent}"
    assert not any("9999" in c for c in sent), f"Manual ticket 9999 touched! {sent}"


def test_post_close_pending_sweep_transition():
    sent = []
    t = _make_stub_trader(sent)
    t.open_positions_count = 0
    t.pending_orders_count = 3

    # Steady 0 -> 0 outside post-close window: must NOT sweep
    assert t._sweep_pendings_after_close(0, 1000.0) is False
    assert sent == []

    # 1 -> 0 transition with pendings left: MUST send CLOSE_PENDINGS
    assert t._sweep_pendings_after_close(1, 1000.0) is True
    assert sent == ["CLOSE_PENDINGS"]

    # Cooldown blocks immediate re-fire (<2.5s)
    assert t._sweep_pendings_after_close(1, 1001.0) is False
    assert sent == ["CLOSE_PENDINGS"]

    # Recent basket/ind close within 10s also triggers after cooldown
    t._last_bot_close_pos_ts = 1005.0
    assert t._sweep_pendings_after_close(0, 1010.0) is True
    assert sent == ["CLOSE_PENDINGS", "CLOSE_PENDINGS"]


def test_basket_tp_honored_literally_without_floor_or_trailing_hijack():
    sent = []
    t = _make_stub_trader(sent)
    t.copilot_cfg = SimpleNamespace(
        trading_enabled=True,
        arena_reset_loss=-10.0,
        wingman_mode=True,
        auto_basket_close=True,
        basket_tp=1.0,
        max_pos=10,
        lot_min=0.11,
        use_btc_model=False,
        duelist_enabled=True,
        rl_enabled=False,
    )
    t._is_btc_fa_lgbm_mcts_active = lambda: True
    t.strategy_mode = "as_bait"
    t.account_balance = 908000.0
    t.account_equity = 908001.05
    t.session_start_balance = 908000.0
    t.session_start_equity = 908000.0
    t.balance_peak = 908000.0
    t.equity_peak = 908001.05
    t.balance_pl = 0.0
    t.balance_pl_prev = 0.0
    t.balance_pl_ema = 0.0
    t.balance_trend = "STABIL"
    t.session_pl = 1.05
    t.session_pl_prev = 0.0
    t.session_pl_ema = 0.0
    t.session_pl_trend = "STABIL"
    t.session_peak_pl = 1.05
    t.balance_dd = 0.0
    t.equity_dd = 0.0
    t.equity_dd_pct = 0.0
    t._last_dyn_tp_ts = 0.0
    t.effective_basket_tp = 0.90
    t.effective_ind_tp = 0.15
    t._get_session_regime = lambda: {
        "regime": "NORMAL",
        "tp_mult": 0.85,
        "tp_cap": None,
        "allow_trail": True,
        "box_range": 272.96,
        "is_tight_box": False,
    }
    t._get_directional_consensus = lambda: ("BEARISH", 0.95)
    t.as_bait = SimpleNamespace(
        is_btc=True,
        is_eur=False,
        compute_micro_kinematics=lambda: (-20.0, 0.0, 0.0),
    )
    t.mtf_drift = {"bias": "BEARISH", "strength": 0.85}
    t.spread = 10.0
    t.last_bid = 50000.0
    t.last_ask = 50010.0
    t.lot_size = 0.11
    t.open_positions_count = 2
    t.pending_orders_count = 2
    t.total_pos_profit = 1.05
    t.live_positions = [
        {"ticket": 101, "type": "SELL", "lot": 0.11, "price": 50015.0, "pnl_usd": 0.55},
        {"ticket": 102, "type": "SELL", "lot": 0.11, "price": 50014.5, "pnl_usd": 0.50},
    ]
    t._bot_opened_tickets = {101, 102}
    t.pos_first_seen = {101: 990.0, 102: 995.0}
    t.live_pendings = [
        {"ticket": 201, "order_kind": "SELL_LIMIT", "price": 50050.0, "lot": 0.11},
        {"ticket": 202, "order_kind": "SELL_LIMIT", "price": 50090.0, "lot": 0.11},
    ]
    t._copilot_pending_tickets = {201}  # 202 is non-whitelisted/manual pending!
    t._basket_trail_active = False
    t._basket_trail_peak = 0.0
    t._basket_trail_start_bal = 0.0
    t._btc_basket_min_pl = 0.0
    t._last_btc_chain_telemetry = {"l1": {"atr_m1": 80.0}, "l2_commander": {"blitz_trend_dir": -1}}
    t.tactical_duelist = None
    t.strategic_meta = None
    t.realized_grid_bank = 0.0
    t.grid55_deployed = False
    t._update_auto_sizing_on_close = lambda *a, **kw: None

    now_ts = 1000.0
    t._update_session_pl_and_tp(now_ts)
    assert t.effective_basket_tp == 1.0, (
        f"Expected literal panel basket_tp=1.0, got {t.effective_basket_tp}"
    )

    closed = t._check_basket_tp_or_trail(now_ts)
    assert closed is True, f"Expected immediate close at +$1.05 >= $1.00, got {closed}"
    assert t._basket_trail_active is False, "Explicit user Kosár TP must NOT be hijacked into trailing!"
    assert sent[0] == "CEASE_FIRE", f"Expected CEASE_FIRE first (0ms delay), got {sent}"
    assert sent[1] == "CLOSE_PENDINGS", f"Expected CLOSE_PENDINGS right after CEASE_FIRE, got {sent}"
    assert "CANCEL|201" in sent and "CANCEL|202" in sent, (
        f"Expected ALL pending tickets (bot 201 + manual 202) canceled, got {sent}"
    )
    assert "CLOSE_PROFIT" not in sent and "CLOSE_LOSSES" not in sent, f"Redundant close cmds found: {sent}"
    assert t._copilot_pending_tickets == set()


def test_post_close_sweep_cancels_all_live_pendings_and_retries_during_window():
    sent = []
    t = _make_stub_trader(sent)
    t.open_positions_count = 0
    t.pending_orders_count = 2
    t.live_pendings = [
        {"ticket": 301, "order_kind": "SELL_LIMIT", "price": 50100.0, "lot": 0.11},
        {"ticket": 302, "order_kind": "BUY_LIMIT", "price": 49900.0, "lot": 0.11},
    ]
    t._copilot_pending_tickets = set()

    # Transition 1 -> 0 starts sticky 15s sweep window and cancels ALL live pendings
    assert t._sweep_pendings_after_close(1, 1000.0) is True
    assert sent[0] == "CLOSE_PENDINGS"
    assert "CANCEL|301" in sent and "CANCEL|302" in sent

    # One pending still lingering at t=1003.0 with prev_open_pos_cnt=0 -> MUST retry within 15s window
    sent.clear()
    t.pending_orders_count = 1
    t.live_pendings = [
        {"ticket": 302, "order_kind": "BUY_LIMIT", "price": 49900.0, "lot": 0.11},
    ]
    assert t._sweep_pendings_after_close(0, 1003.0) is True
    assert sent == ["CLOSE_PENDINGS", "CANCEL|302"]

    # Once pendings reach 0, sticky sweep window clears cleanly
    sent.clear()
    t.pending_orders_count = 0
    t.live_pendings = []
    assert t._sweep_pendings_after_close(0, 1006.0) is False
    assert sent == []
    assert t._pending_sweep_until_ts == 0.0


def test_manual_exit_only_blocks_all_closes_and_sl_but_allows_manual_button():
    from smc_live_trader import SMCLiveTrader

    intel = _make_intel(
        live_positions=[{"ticket": 101, "type": "BUY", "lot": 0.01, "price": 49900.0, "pnl_usd": 1.0}]
    )
    tagged = [
        ("HARVEST_CLOSE", "CLOSE_POS|101"),
        ("SL_SHIELD_BE", "MODIFY_POS_SL|101|49950.00"),
        ("PANEL_IND_TP", "MODIFY_POS_TP|101|50200.00"),
        ("CEASE", "CEASE_FIRE"),
        ("SPEARHEAD", "MARKET_BUY|0.01"),
        ("AMBUSH_TRAP", "BUY_LIMIT|49950.00|0.01"),
        ("AMBUSH_CANCEL", "CANCEL|201"),
    ]
    approved, _ = BtcHardSafetyGuard.filter(
        tagged, intel, _make_cfg(manual_exit_only=True)
    )
    assert "MARKET_BUY|0.01" in approved
    assert "BUY_LIMIT|49950.00|0.01" in approved
    assert "CANCEL|201" in approved
    assert not any(c.startswith(("CLOSE_POS", "MODIFY_POS_SL", "MODIFY_POS_TP", "CEASE_FIRE")) for c in approved), (
        f"manual_exit_only leaked close/SL command: {approved}"
    )

    sent = []
    t = object.__new__(SMCLiveTrader)
    t.symbol = "BTCUSD"
    t.copilot_cfg = SimpleNamespace(
        trading_enabled=True,
        auto_basket_close=True,
        basket_tp=1.0,
        arena_reset_loss=-10.0,
        manual_exit_only=True,
        wingman_mode=True,
    )
    t.push_sock = SimpleNamespace(send_string=lambda s, flags=0: sent.append(s))
    t.open_positions_count = 1
    t.pending_orders_count = 0
    t.total_pos_profit = 5.0
    t.live_positions = [{"ticket": 101, "type": "BUY", "lot": 0.01, "price": 49900.0, "pnl_usd": 5.0}]
    t._bot_opened_tickets = {101}
    t._last_basket_close_ts = 0.0
    t._in_manual_close_cmd = False
    t._record_order_intent = lambda *a, **kw: None
    t._log_decision_event = lambda *a, **kw: None
    t._is_btc_fa_lgbm_mcts_active = lambda: True

    assert t._check_basket_tp_or_trail(1000.0) is False
    t.total_pos_profit = -20.0
    t.live_positions[0]["pnl_usd"] = -20.0
    assert t._trigger_arena_loss_reset(1000.0) is False
    assert t.send_ea_command("CLOSE_POS|101") is False
    assert t.send_ea_command("MODIFY_POS_SL|101|49950.00") is False
    assert t.send_ea_command("CEASE_FIRE") is False
    assert sent == [], f"Blocked commands should not reach socket: {sent}"

    # Explicit panel 💰 Kosár Zárás Most button still works!
    t._in_manual_close_cmd = True
    try:
        assert t.send_ea_command("CEASE_FIRE") is True
    finally:
        t._in_manual_close_cmd = False
    assert sent == ["CEASE_FIRE"]


def test_underwater_basket_blocks_cutting_rescue_winners():
    intel = _make_intel(
        live_positions=[
            {"ticket": 101, "type": "SELL", "lot": 0.11, "price": 50100.0, "pnl_usd": 2.0},
            {"ticket": 102, "type": "SELL", "lot": 0.11, "price": 49900.0, "pnl_usd": -17.0},
        ]
    )
    assert intel.tot_pl == -15.0
    tagged = [
        ("POKER_BANK_CHIPS", "CLOSE_POS|101"),
        ("POKER_RUNNER_LOCK", "CLOSE_POS|101"),
        ("HARVEST_CLOSE", "CLOSE_POS|101"),
        ("HARVEST_WING", "CLOSE_POS|101"),
        ("GUERRILLA_LOOT_LOCK", "CLOSE_POS|101"),
        ("PEAK_OBEDIENCE_HARVEST", "CLOSE_POS|101"),
        ("SL_SHIELD_BE", "MODIFY_POS_SL|101|50090.00"),
        ("PANEL_IND_TP", "CLOSE_POS|101"),
        ("AMBUSH_TRAP", "SELL_LIMIT|50150.00|0.11"),
    ]
    approved, _ = BtcHardSafetyGuard.filter(tagged, intel, _make_cfg(manual_exit_only=False))
    assert "PANEL_IND_TP" not in approved  # sanity
    assert "CLOSE_POS|101" in approved, f"Explicit PANEL_IND_TP should stay allowed: {approved}"
    assert "SELL_LIMIT|50150.00|0.11" in approved
    assert not any(c.startswith("MODIFY_POS_SL|101|") for c in approved), (
        f"SL_SHIELD_BE must be blocked on underwater basket: {approved}"
    )


def test_cancel_all_live_pendings_cancels_inflight_bot_tickets():
    sent = []
    t = _make_stub_trader(sent)
    t.live_pendings = [
        {"ticket": 501, "order_kind": "SELL_LIMIT", "price": 50900.0, "lot": 0.11},
    ]
    t._copilot_pending_tickets = {501, 502}  # 502 is in-flight, not yet in live_pendings!
    covered = t._cancel_all_live_pendings("TEST_INFLIGHT")
    assert covered == 2
    assert sent[0] == "CLOSE_PENDINGS"
    assert "CANCEL|501" in sent and "CANCEL|502" in sent, f"Expected 501 & in-flight 502 canceled: {sent}"
    assert t._copilot_pending_tickets == set()


if __name__ == "__main__":
    test_resolve_free_cap_and_l2_bounds()
    test_hard_safety_guard_allows_above_24_when_unlimited_and_honors_finite()
    test_spearhead_opens_multi_live_entries_without_be_shield_or_bot_cap()
    test_l3_mcts_free_distance_spacing_and_more_than_5_levels()
    test_ambush_tight_spacing_and_no_trim_to_3()
    test_close_basket_always_sends_close_pendings_first()
    test_arena_loss_reset_sends_close_pendings_and_protects_manual_pos()
    test_post_close_pending_sweep_transition()
    test_basket_tp_honored_literally_without_floor_or_trailing_hijack()
    test_post_close_sweep_cancels_all_live_pendings_and_retries_during_window()
    test_manual_exit_only_blocks_all_closes_and_sl_but_allows_manual_button()
    test_underwater_basket_blocks_cutting_rescue_winners()
    test_cancel_all_live_pendings_cancels_inflight_bot_tickets()
    print("✅ ALL 13 PARANCSNOK FREE-LIMIT, NO-SL & CLOSE-PENDING TESTS PASSED!")
