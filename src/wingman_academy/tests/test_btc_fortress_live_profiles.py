#!/usr/bin/env python3
"""
test_btc_fortress_live_profiles.py
==================================
Unit tests for the 3 live-trial Lab M Fortress profiles wired into Parancsnok:
  1. normal profile returns active=False (zero behavior change)
  2. rl_b_tqc loads real lab_m2_rl_b_sandgrain_tqc.zip on CPU (<10ms warm inference)
  3. sandgrain outputs exact Optuna geometry + Avellaneda-Stoikov inventory skew
  4. hybrid_poker switches causally between SANDGRAIN and POKER
  5. Sticky Pullback Invariant: normal dip emits ZERO AMBUSH_PULL/CANCEL/ADJUST;
     extreme shock (vol_shock > 3.5 or hmm_shock_against=True) allows pulling
  6. Rearguard-Behind-Pullback Invariant: SELL_STOP strictly below deepest BUY_LIMIT
  7. Manual-Position Safety Invariant: losing manual pilot ticket is NEVER closed
"""
from __future__ import annotations

import sys
import time
from types import SimpleNamespace

import numpy as np

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_fa_lgbm_mcts_chain.btc_fortress_profiles import (
    DEFAULT_HAND_READER_PKL,
    DEFAULT_POKERMASTER_V2_PATH,
    DEFAULT_POKERMASTER_V3_PATH,
    DEFAULT_POKERMASTER_V5_PATH,
    DEFAULT_READER_30S_PKL,
    DEFAULT_READER_60S_PKL,
    DEFAULT_RL_B_TQC_PATH,
    PokerMasterV2CouncilRunner,
    PokerMasterV3CouncilRunner,
    PokerMasterV5SniperRunner,
    TqcFortressRunner,
    _has_non_bait_rearguard,
    build_fortress_obs12,
    resolve_fortress_plan,
)
from btc_fa_lgbm_mcts_chain.btc_l4_units_exec_fa_lgbm_mcts import (
    BtcAmbushPendingUnit,
    BtcFlankDefenseUnit,
    BtcHardSafetyGuard,
    BtcHarvestTrailUnit,
    BtcL5BaitDecoyUnit,
)
from copilot_config import CopilotConfig


def _make_intel(**overrides):
    base = dict(
        vec34=np.zeros(62, dtype=np.float32),
        bid=50000.0,
        ask=50010.0,
        mid=50005.0,
        spread=10.0,
        atr_m1=60.0,
        sigma=30.0,
        cur_v=0.0,
        r_15s=0.0,
        r_1m=0.0,
        ema_rtt_sec=0.55,
        signal_dir=1,
        smc_dir=1,
        tcn_dir=1,
        composite_score=0.35,
        alignment_score=0.75,
        lot_unit=0.01,
        buy_lots=0.01,
        sell_lots=0.0,
        buy_pl=-0.20,
        sell_pl=0.0,
        tot_pl=-0.20,
        peak_pl=0.10,
        pilot_n=1,
        pilot_dir=1,
        pilot_pnl_usd=-0.20,
        bot_n=0,
        bot_pos=[],
        live_positions=[
            {
                "ticket": 999001,
                "type": "BUY",
                "lot": 0.01,
                "price": 50020.0,
                "pnl_usd": -0.20,
            }
        ],
        live_pendings=[],
        bot_opened_tickets=set(),
        copilot_pending_tickets=set(),
        has_bot_whitelist=True,
        has_pend_whitelist=True,
        wingman_mode=True,
        autonomous_allowed=True,
        hmm_shock_against=False,
        mh_eff_30m=0.45,
        vol_regime_ratio=1.0,
        fut_ret_300s=0.0,
        sig_fresh=False,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_normal_profile_inactive():
    intel = _make_intel()
    cfg = CopilotConfig(fortress_profile="normal", lot_min=0.01, lot_max=0.03)
    plan = resolve_fortress_plan("normal", intel, cfg)
    assert plan["active"] is False
    assert plan["profile"] == "normal"
    print("PASS test_normal_profile_inactive")


def test_rl_b_tqc_loads_and_infers_fast_on_cpu():
    runner = TqcFortressRunner(DEFAULT_RL_B_TQC_PATH)
    intel = _make_intel()
    cfg = CopilotConfig(fortress_profile="rl_b_tqc", lot_min=0.01, lot_max=0.03, pend_rings=0, pend_dist_min=0.0, pend_ring_step=0.0)

    # First call performs lazy CPU load
    p0 = resolve_fortress_plan("rl_b_tqc", intel, cfg, tqc_runner=runner)
    assert p0["active"] is True
    assert p0["model_loaded"] is True, f"TQC failed to load: {p0.get('model_error')}"
    assert p0["sub_mode"] == "GPU_TQC"
    assert p0["sticky_pullback"] is True

    # Warm inference latency check (<10ms)
    t0 = time.perf_counter()
    p1 = resolve_fortress_plan("rl_b_tqc", intel, cfg, tqc_runner=runner)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 10.0, f"TQC inference too slow: {elapsed_ms:.2f}ms"
    assert np.isfinite(p1["pb_base_dist"])
    assert np.isfinite(p1["pb_step_dist"])
    assert p1["rg_dist"] > p1["deepest_pb_dist"]
    print(f"PASS test_rl_b_tqc_loads_and_infers_fast_on_cpu ({elapsed_ms:.2f}ms, rings={p1['pb_rings']}, rg={p1['rg_dist']:.1f})")


def test_sandgrain_geometry_and_as_skew():
    cfg = CopilotConfig(fortress_profile="sandgrain", lot_min=0.01, lot_max=0.03, pend_rings=0, pend_dist_min=0.0, pend_ring_step=0.0)
    p_low = resolve_fortress_plan("sandgrain", _make_intel(buy_lots=0.01, sell_lots=0.0), cfg)
    p_hi = resolve_fortress_plan("sandgrain", _make_intel(buy_lots=0.05, sell_lots=0.0), cfg)
    assert p_low["active"] is True
    assert p_low["sub_mode"] == "SANDGRAIN"
    assert p_low["pb_rings"] == 3
    assert p_low["rg_dist"] > p_low["deepest_pb_dist"]
    assert p_hi["pb_base_dist"] > p_low["pb_base_dist"], "A-S skew should widen pb_base_dist on higher inventory"
    print(f"PASS test_sandgrain_geometry_and_as_skew (base {p_low['pb_base_dist']:.1f}->{p_hi['pb_base_dist']:.1f}, rg={p_low['rg_dist']:.1f})")


def test_hybrid_poker_causal_router():
    cfg = CopilotConfig(fortress_profile="hybrid_poker", lot_min=0.01, lot_max=0.03, pend_rings=0, pend_dist_min=0.0, pend_ring_step=0.0)
    p_calm = resolve_fortress_plan(
        "hybrid_poker",
        _make_intel(mh_eff_30m=0.50, vol_regime_ratio=1.0, tot_pl=0.50),
        cfg,
    )
    assert p_calm["sub_mode"] == "SANDGRAIN"

    p_chop = resolve_fortress_plan(
        "hybrid_poker",
        _make_intel(mh_eff_30m=0.05, vol_regime_ratio=1.0, tot_pl=0.0),
        cfg,
    )
    p_vol = resolve_fortress_plan(
        "hybrid_poker",
        _make_intel(mh_eff_30m=0.50, vol_regime_ratio=1.5, tot_pl=0.0),
        cfg,
    )
    p_dd = resolve_fortress_plan(
        "hybrid_poker",
        _make_intel(mh_eff_30m=0.50, vol_regime_ratio=1.0, tot_pl=-2.50),
        cfg,
    )
    assert p_chop["sub_mode"] == "POKER"
    assert p_vol["sub_mode"] == "POKER"
    assert p_dd["sub_mode"] == "POKER"
    assert p_chop["pb_rings"] == 7
    print("PASS test_hybrid_poker_causal_router")


def test_poker_profile_pure_geometry():
    cfg = CopilotConfig(fortress_profile="poker", lot_min=0.01, lot_max=0.03, pend_rings=0, pend_dist_min=0.0, pend_ring_step=0.0)
    p = resolve_fortress_plan(
        "poker",
        _make_intel(mh_eff_30m=0.80, vol_regime_ratio=1.0, tot_pl=1.50),
        cfg,
    )
    assert p["active"] is True
    assert p["profile"] == "poker"
    assert p["sub_mode"] == "POKER"
    assert p["pb_rings"] == 7
    assert p["sticky_pullback"] is True
    assert p["rg_dist"] > p["deepest_pb_dist"]
    print(f"PASS test_poker_profile_pure_geometry (rings={p['pb_rings']}, base={p['pb_base_dist']:.1f}, step={p['pb_step_dist']:.1f}, rg={p['rg_dist']:.1f})")


def test_pokermaster_v2_council_live():
    runner = PokerMasterV2CouncilRunner(DEFAULT_POKERMASTER_V2_PATH)
    intel = _make_intel(signal_dir=1, smc_dir=1, mh_eff_30m=0.55)
    cfg = CopilotConfig(fortress_profile="pokermaster_v2", lot_min=0.01, lot_max=0.05)

    p0 = resolve_fortress_plan("pokermaster_v2", intel, cfg, pm2_runner=runner)
    assert p0["active"] is True and p0["model_loaded"] is True, f"PM2 load error: {p0.get('model_error')}"
    assert p0["sub_mode"] in ("TQC_CORE", "CHECK_TIGHT", "SNIPER_PROBE", "VALUE_RAISE", "MONSTER_PRESS")

    # Warm latency check (< 10ms hard, typically ~2ms)
    t0 = time.perf_counter()
    p1 = resolve_fortress_plan("pokermaster_v2", intel, cfg, pm2_runner=runner)
    warm_ms = (time.perf_counter() - t0) * 1000.0
    assert warm_ms < 10.0, f"PM2 council too slow: {warm_ms:.2f}ms"
    assert 0.01 <= p1["entry_lot"] <= 0.05
    assert 0.01 <= p1["pb_lot"] <= 0.05
    assert 0 <= p1["pb_rings"] <= 5
    assert p1["rg_dist"] > p1["deepest_pb_dist"]
    assert p1["sticky_pullback"] is True

    # Verify strict user lot_max clamping (e.g. lot_max=0.02 clamps entry_lot/pb_lot <= 0.02)
    cfg_clamp = CopilotConfig(fortress_profile="pokermaster_v2", lot_min=0.01, lot_max=0.02)
    p_c = resolve_fortress_plan("pokermaster_v2", intel, cfg_clamp, pm2_runner=runner)
    assert p_c["entry_lot"] <= 0.02 and p_c["pb_lot"] <= 0.02
    print(f"PASS test_pokermaster_v2_council_live ({warm_ms:.2f}ms, tech={p1['sub_mode']}, lot={p1['entry_lot']}/{p1['pb_lot']}, rings={p1['pb_rings']}, rg={p1['rg_dist']:.1f})")


def test_pokermaster_v3_council_live():
    runner = PokerMasterV3CouncilRunner(DEFAULT_POKERMASTER_V3_PATH, DEFAULT_HAND_READER_PKL)
    intel = _make_intel(signal_dir=1, smc_dir=1, mh_eff_30m=0.55, composite_score=0.45, tot_pl=1.20, peak_pl=1.40)
    cfg = CopilotConfig(fortress_profile="pokermaster_v3", lot_min=0.01, lot_max=0.05)
    stack_st = {"capital_delta_usd": 3.5, "equity_peak": 909550.0, "account_equity": 909550.0}

    p0 = resolve_fortress_plan("pokermaster_v3", intel, cfg, pm3_runner=runner, stack_state=stack_st)
    assert p0["active"] is True and p0["model_loaded"] is True, f"PM3 load error: {p0.get('model_error')}"
    assert p0["sub_mode"] in ("TQC_CORE", "CHECK_TIGHT", "SNIPER_PROBE", "VALUE_RAISE", "MONSTER_PRESS", "BANK_CHIPS")

    t0 = time.perf_counter()
    p1 = resolve_fortress_plan("pokermaster_v3", intel, cfg, pm3_runner=runner, stack_state=stack_st)
    warm_ms = (time.perf_counter() - t0) * 1000.0
    assert warm_ms < 10.0, f"PM3 council too slow: {warm_ms:.2f}ms"
    assert 0.01 <= p1["entry_lot"] <= 0.05 and 0.01 <= p1["pb_lot"] <= 0.05
    assert 0 <= p1["pb_rings"] <= 5 and p1["rg_dist"] > p1["deepest_pb_dist"]
    assert p1["sticky_pullback"] is True
    print(f"PASS test_pokermaster_v3_council_live ({warm_ms:.2f}ms, tech={p1['sub_mode']}, lot={p1['entry_lot']}/{p1['pb_lot']}, rings={p1['pb_rings']}, rg={p1['rg_dist']:.1f})")


def test_sticky_pullback_invariant():
    cfg = CopilotConfig(fortress_profile="sandgrain", lot_min=0.01, lot_max=0.03, max_pend=0, pend_rings=0, pend_dist_min=0.0, pend_ring_step=0.0)
    # Place a BUY_LIMIT very close to bid during a normal adverse velocity dip
    intel_dip = _make_intel(
        cur_v=-35.0,
        vol_regime_ratio=1.1,
        hmm_shock_against=False,
        live_pendings=[
            {"ticket": 7001, "order_kind": "BUY_LIMIT", "price": 49985.0, "lot": 0.01}
        ],
        copilot_pending_tickets={7001},
    )
    fp_norm = resolve_fortress_plan("sandgrain", intel_dip, cfg)
    assert fp_norm["extreme_shock"] is False

    unit = BtcAmbushPendingUnit()
    mcts_plan = {
        "cancel_same_pends": True,
        "pend_base_dist": fp_norm["pb_base_dist"],
        "pend_step_dist": fp_norm["pb_step_dist"],
        "same_traps": [],
        "fortress": fp_norm,
    }
    cmds_dip = unit.plan_commands(intel_dip, {"playbook_id": 1, "cmd_dir": 1}, mcts_plan, cfg, now_ts=1000.0)
    bad_tags = [t for t, _ in cmds_dip if t in ("AMBUSH_PULL", "AMBUSH_CANCEL", "PILOT_PEND_ADJUST")]
    assert not bad_tags, f"Sticky pullback violated on normal dip: {cmds_dip}"

    # Now trigger extreme shock (vol_shock > 3.5) -> AMBUSH_PULL IS allowed
    intel_shk = _make_intel(
        cur_v=-45.0,
        vol_regime_ratio=4.0,
        hmm_shock_against=True,
        live_pendings=[
            {"ticket": 7002, "order_kind": "BUY_LIMIT", "price": 49985.0, "lot": 0.01}
        ],
        copilot_pending_tickets={7002},
    )
    fp_shk = resolve_fortress_plan("sandgrain", intel_shk, cfg)
    assert fp_shk["extreme_shock"] is True
    mcts_shk = dict(mcts_plan, fortress=fp_shk, cancel_same_pends=True)
    cmds_shk = unit.plan_commands(intel_shk, {"playbook_id": 1, "cmd_dir": 1}, mcts_shk, cfg, now_ts=1020.0)
    pull_or_cancel = [t for t, _ in cmds_shk if t in ("AMBUSH_PULL", "AMBUSH_CANCEL")]
    assert pull_or_cancel, f"Expected defensive pull/cancel on extreme shock, got: {cmds_shk}"
    print(f"PASS test_sticky_pullback_invariant (dip_cmds={cmds_dip}, shk_cmds={cmds_shk})")


def test_rearguard_behind_pullback_invariant():
    cfg = CopilotConfig(fortress_profile="sandgrain", lot_min=0.01, lot_max=0.03, max_pend=0, pend_rings=0, pend_dist_min=0.0, pend_ring_step=0.0)
    intel = _make_intel()
    fp = resolve_fortress_plan("sandgrain", intel, cfg)
    deepest_pb_px = intel.bid - fp["deepest_pb_dist"]

    flank = BtcFlankDefenseUnit()
    mcts_plan = {
        "pend_base_dist": fp["pb_base_dist"],
        "pend_step_dist": fp["pb_step_dist"],
        "rg_total_dist": fp["rg_dist"],
        "fortress": fp,
        "prune_tickets": [],
        "pair_rescue_tickets": [],
        "counter_traps": [],
        "hedge_stop": None,
    }
    cmds = flank.plan_commands(intel, {"playbook_id": 2, "cmd_dir": 1}, mcts_plan, cfg, now_ts=1000.0)
    rg_cmds = [c for t, c in cmds if t == "REARGUARD_SHIELD"]
    assert rg_cmds, f"Expected REARGUARD_SHIELD command, got {cmds}"
    kind, px_s, _lot_s = rg_cmds[0].split("|")
    assert kind == "SELL_STOP"
    rg_px = float(px_s)
    assert rg_px < deepest_pb_px, f"Rearguard {rg_px} must be strictly below deepest pullback {deepest_pb_px}"
    print(f"PASS test_rearguard_behind_pullback_invariant (rg_px={rg_px:.2f} < deepest_pb={deepest_pb_px:.2f})")


def test_manual_position_safety_invariant():
    cfg = CopilotConfig(fortress_profile="rl_b_tqc", lot_min=0.01, lot_max=0.03, auto_basket_close=True)
    # Losing manual pilot ticket 999001 is NOT in bot_opened_tickets
    intel = _make_intel(
        tot_pl=-4.50,
        buy_pl=-4.50,
        pilot_n=1,
        pilot_dir=1,
        pilot_pnl_usd=-4.50,
        bot_n=0,
        bot_pos=[],
        live_positions=[
            {
                "ticket": 999001,
                "type": "BUY",
                "lot": 0.01,
                "price": 50450.0,
                "pnl_usd": -4.50,
            }
        ],
        bot_opened_tickets=set(),
    )
    fp = resolve_fortress_plan("sandgrain", intel, cfg)
    mcts_plan = {
        "harvest_secure": True,
        "prune_tickets": [999001],
        "pair_rescue_tickets": [999001],
        "pend_base_dist": fp["pb_base_dist"],
        "pend_step_dist": fp["pb_step_dist"],
        "rg_total_dist": fp["rg_dist"],
        "fortress": fp,
        "counter_traps": [],
        "hedge_stop": None,
    }
    flank = BtcFlankDefenseUnit()
    harvest = BtcHarvestTrailUnit()
    cmds_f = flank.plan_commands(intel, {"playbook_id": 5, "cmd_dir": -1}, mcts_plan, cfg, now_ts=1000.0)
    cmds_h = harvest.plan_commands(intel, {"playbook_id": 5, "cmd_dir": -1}, mcts_plan, cfg, now_ts=1000.0)
    for tag, cmd in cmds_f + cmds_h:
        assert not (cmd.startswith("CLOSE_POS|") and "999001" in cmd), f"Manual ticket closed! {tag}: {cmd}"
    print("PASS test_manual_position_safety_invariant")


def test_fortress_003_lot_not_treated_as_bait():
    """Regression for 06:59:46 live bug: BAIT_FILL_CUT killed 0.03 lot Fortress entry in 0.42s!"""
    cfg = CopilotConfig(fortress_profile="pokermaster_v2", lot_min=0.01, lot_max=0.05, auto_basket_close=True)
    bot_pos_003 = [
        {"ticket": 880001, "type": "BUY", "lot": 0.03, "price": 51370.42, "pnl_usd": -0.61}
    ]
    intel_loss = _make_intel(
        bid=51350.0, ask=51355.0, mid=51352.5, spread=5.0, atr_m1=60.0,
        pilot_n=0, pilot_dir=0, bot_n=1, bot_pos=bot_pos_003,
        live_positions=bot_pos_003, bot_opened_tickets={880001},
        buy_lots=0.03, buy_pl=-0.61, tot_pl=-0.61,
    )
    fp = resolve_fortress_plan("sandgrain", intel_loss, cfg)
    mcts_plan = {
        "harvest_secure": False, "prune_tickets": [], "pair_rescue_tickets": [],
        "pend_base_dist": fp["pb_base_dist"], "pend_step_dist": fp["pb_step_dist"],
        "rg_total_dist": fp["rg_dist"], "fortress": fp, "counter_traps": [], "hedge_stop": None,
    }
    flank = BtcFlankDefenseUnit()
    cmds_f = flank.plan_commands(intel_loss, {"playbook_id": 1, "cmd_dir": 1}, mcts_plan, cfg, now_ts=1000.0)
    bad = [(t, c) for t, c in cmds_f if t == "BAIT_FILL_CUT" or c == "CLOSE_POS|880001"]
    assert not bad, f"0.03 Fortress entry was assassinated on fresh open! {bad}"

    # Winner 0.03 lot (+$0.40) must NOT be prematurely choked by BAIT_FILL_EXIT!
    bot_win_003 = [{"ticket": 880002, "type": "BUY", "lot": 0.03, "price": 51350.0, "pnl_usd": 0.40}]
    intel_win = _make_intel(
        bid=51363.33, ask=51368.33, mid=51365.83, spread=5.0, atr_m1=60.0,
        pilot_n=0, pilot_dir=0, bot_n=1, bot_pos=bot_win_003,
        live_positions=bot_win_003, bot_opened_tickets={880002},
        buy_lots=0.03, buy_pl=0.40, tot_pl=0.40, peak_pl=0.45,
    )
    harvest = BtcHarvestTrailUnit()
    cmds_h = harvest.plan_commands(intel_win, {"playbook_id": 1, "cmd_dir": 1}, mcts_plan, cfg, now_ts=1005.0)
    bad_h = [(t, c) for t, c in cmds_h if t == "BAIT_FILL_EXIT"]
    assert not bad_h, f"0.03 Fortress winner was choked by BAIT_FILL_EXIT! {bad_h}"
    print("PASS test_fortress_003_lot_not_treated_as_bait")


def test_fortress_disables_l5_bait_cancel_and_recenter():
    """Regression for 09:01 live storm: BtcBaitUnit treated 0.03-lot Fortress rings as L5_BAIT."""
    cfg = CopilotConfig(fortress_profile="pokermaster_v2", lot_min=0.01, lot_max=0.05)
    intel = _make_intel(
        bid=51200.0,
        ask=51205.0,
        mid=51202.5,
        spread=5.0,
        atr_m1=50.0,
        pilot_n=0,
        pilot_dir=0,
        bot_n=1,
        buy_lots=0.05,
        sell_lots=0.0,
        live_pendings=[
            {"ticket": 2205084736, "order_kind": "BUY_LIMIT", "price": 50964.0, "lot": 0.03},
            {"ticket": 2205084840, "order_kind": "BUY_LIMIT", "price": 50910.0, "lot": 0.03},
        ],
        copilot_pending_tickets={2205084736, 2205084840},
    )
    bait = BtcL5BaitDecoyUnit()
    mcts_plan = {"fortress": {"active": True, "profile": "pokermaster_v2"}}
    cmds = bait.plan_commands(intel, {"playbook_id": 2, "cmd_dir": 1}, mcts_plan, cfg, now_ts=1000.0)
    assert cmds == [], f"Expected BtcBaitUnit to stand down under Fortress, got {cmds}"
    assert bait.last_status["active"] is False
    print("PASS test_fortress_disables_l5_bait_cancel_and_recenter")


def test_hard_safety_guard_blocks_modify_after_cancel_same_ticket():
    """Regression for 09:01 MT5 Invalid request race: CANCEL+MODIFY on same ticket in one cycle."""
    cfg = CopilotConfig(fortress_profile="pokermaster_v2", lot_min=0.01, lot_max=0.05, max_pos=0, max_pend=0)
    intel = _make_intel(spread=5.0, atr_m1=50.0)
    tagged = [
        ("BAIT_DEDUP", "CANCEL|2205084736"),
        ("BAIT_RECENTER", "MODIFY|2205084736|51108.11"),
        ("BAIT_ABORT", "CANCEL|2205084736"),
        ("OTHER_MOD", "MODIFY|2205084999|51100.00"),
        ("OTHER_MOD_DUP", "MODIFY|2205084999|51101.00"),
    ]
    approved, _units = BtcHardSafetyGuard.filter(tagged, intel, cfg)
    assert approved == [
        "CANCEL|2205084736",
        "MODIFY|2205084999|51100.00",
    ], f"Unexpected guard output: {approved}"
    print("PASS test_hard_safety_guard_blocks_modify_after_cancel_same_ticket")


def test_fortress_obs_and_rearguard_count_003_lot_pendings():
    """Ensure build_fortress_obs12 and _has_non_bait_rearguard count >=0.029 lot Fortress orders."""
    intel = _make_intel(
        live_pendings=[
            {"ticket": 1001, "order_kind": "BUY_LIMIT", "price": 49900.0, "lot": 0.03},
            {"ticket": 1002, "order_kind": "SELL_STOP", "price": 49700.0, "lot": 0.04},
        ]
    )
    has_rg = _has_non_bait_rearguard(intel)
    assert has_rg is True, "0.04 lot SELL_STOP rearguard must be recognized"
    obs12, meta = build_fortress_obs12(intel, has_rg)
    assert meta["n_pend"] == 2.0, f"Expected n_pend==2.0, got {meta['n_pend']}"
    assert abs(float(obs12[10]) - (2.0 / 6.0)) < 1e-5
    assert float(obs12[11]) == 1.0
    print("PASS test_fortress_obs_and_rearguard_count_003_lot_pendings")


def test_poker_fold_bad_hand_caps_003_lot_bleed():
    """0.03 lot bot leg at -$1.30 with adverse r_15s & age>=15s emits POKER_FOLD_BAD_HAND; manual ticket untouched."""
    cfg = CopilotConfig(fortress_profile="pokermaster_v2", lot_min=0.01, lot_max=0.05, auto_basket_close=True)
    bot_pos = [
        {"ticket": 910001, "type": "SELL", "lot": 0.03, "price": 50658.0, "pnl_usd": -1.30},
    ]
    man_pos = [
        {"ticket": 999002, "type": "SELL", "lot": 0.03, "price": 50658.0, "pnl_usd": -5.00},
    ]
    intel = _make_intel(
        bid=50700.0, ask=50705.0, mid=50702.5, spread=5.0, atr_m1=60.0,
        r_15s=20.0, r_1m=30.0, composite_score=0.25,
        pilot_n=1, pilot_dir=-1, pilot_pnl_usd=-5.00,
        bot_n=1, bot_pos=bot_pos, live_positions=bot_pos + man_pos,
        bot_opened_tickets={910001},
        sell_lots=0.06, sell_pl=-6.30, tot_pl=-6.30,
    )
    flank = BtcFlankDefenseUnit()
    mcts_plan = {
        "harvest_secure": False, "prune_tickets": [], "pair_rescue_tickets": [],
        "fortress": {"active": True, "profile": "pokermaster_v2", "cut_per_leg": 1.20, "er_5m": 0.25},
        "counter_traps": [], "hedge_stop": None,
    }
    # First call records first_seen_by_tk at t=1000 (age=0 < 15s -> must NOT fire yet)
    c0 = flank.plan_commands(intel, {"playbook_id": 2, "cmd_dir": -1}, mcts_plan, cfg, now_ts=1000.0)
    assert not any(t == "POKER_FOLD_BAD_HAND" for t, _ in c0), f"Fired too early (<15s): {c0}"

    # At t=1020 (age=20s >= 15s) -> folds bot ticket 910001, NEVER manual 999002!
    c1 = flank.plan_commands(intel, {"playbook_id": 2, "cmd_dir": -1}, mcts_plan, cfg, now_ts=1020.0)
    assert any(t == "POKER_FOLD_BAD_HAND" and c == "CLOSE_POS|910001" for t, c in c1), f"Expected POKER_FOLD_BAD_HAND: {c1}"
    assert not any("999002" in c for _, c in c1), f"Manual ticket touched! {c1}"
    print("PASS test_poker_fold_bad_hand_caps_003_lot_bleed")


def test_poker_runner_lock_prevents_giveback():
    """Bot leg with peak +$4.37 dropping to +$2.80 emits POKER_RUNNER_LOCK immediately."""
    cfg = CopilotConfig(fortress_profile="pokermaster_v2", lot_min=0.01, lot_max=0.05, auto_basket_close=True)
    mcts_plan = {
        "harvest_secure": False, "prune_tickets": [], "pair_rescue_tickets": [],
        "fortress": {"active": True, "profile": "pokermaster_v2", "er_5m": 0.45, "tqc_harvest_signal": False},
    }
    harvest = BtcHarvestTrailUnit()
    pos_pk = [{"ticket": 920001, "type": "SELL", "lot": 0.03, "price": 51000.0, "pnl_usd": 4.37}]
    intel_pk = _make_intel(
        bid=50850.0, ask=50855.0, mid=50852.5, spread=5.0, atr_m1=60.0,
        r_15s=-15.0, composite_score=-0.30,
        pilot_n=0, pilot_dir=0, bot_n=1, bot_pos=pos_pk, live_positions=pos_pk,
        bot_opened_tickets={920001}, sell_lots=0.03, sell_pl=4.37, tot_pl=4.37, peak_pl=4.37,
    )
    harvest.plan_commands(intel_pk, {"playbook_id": 2, "cmd_dir": -1}, mcts_plan, cfg, now_ts=1000.0)

    pos_gb = [{"ticket": 920001, "type": "SELL", "lot": 0.03, "price": 51000.0, "pnl_usd": 2.80}]
    intel_gb = _make_intel(
        bid=50902.0, ask=50907.0, mid=50904.5, spread=5.0, atr_m1=60.0,
        r_15s=5.0, composite_score=-0.10,
        pilot_n=0, pilot_dir=0, bot_n=1, bot_pos=pos_gb, live_positions=pos_gb,
        bot_opened_tickets={920001}, sell_lots=0.03, sell_pl=2.80, tot_pl=2.80, peak_pl=4.37,
    )
    cmds = harvest.plan_commands(intel_gb, {"playbook_id": 2, "cmd_dir": -1}, mcts_plan, cfg, now_ts=1010.0)
    assert any(t == "POKER_RUNNER_LOCK" and c == "CLOSE_POS|920001" for t, c in cmds), f"Expected POKER_RUNNER_LOCK: {cmds}"
    print("PASS test_poker_runner_lock_prevents_giveback")


def test_poker_anti_scared_penny_and_chop_bank():
    """Strong runner at +$0.25 must NOT close; weak chop stalling at +$0.75 emits POKER_BANK_CHIPS."""
    cfg = CopilotConfig(fortress_profile="pokermaster_v2", lot_min=0.01, lot_max=0.05, auto_basket_close=True)
    harvest = BtcHarvestTrailUnit()

    pos_run = [{"ticket": 930001, "type": "BUY", "lot": 0.01, "price": 50000.0, "pnl_usd": 0.25}]
    intel_run = _make_intel(
        bid=50025.0, ask=50030.0, mid=50027.5, spread=5.0, atr_m1=60.0,
        r_15s=12.0, composite_score=0.30,
        pilot_n=0, pilot_dir=0, bot_n=1, bot_pos=pos_run, live_positions=pos_run,
        bot_opened_tickets={930001}, buy_lots=0.01, buy_pl=0.25, tot_pl=0.25, peak_pl=0.25,
    )
    mcts_run = {"harvest_secure": True, "fortress": {"active": True, "er_5m": 0.55, "tqc_harvest_signal": False}}
    cmds_run = harvest.plan_commands(intel_run, {"playbook_id": 2, "cmd_dir": 1}, mcts_run, cfg, now_ts=1000.0)
    assert not any(c.startswith("CLOSE_POS|") for _, c in cmds_run), f"Scared penny close during strong runner! {cmds_run}"

    pos_chop = [{"ticket": 930002, "type": "BUY", "lot": 0.01, "price": 50000.0, "pnl_usd": 0.75}]
    intel_chop = _make_intel(
        bid=50075.0, ask=50080.0, mid=50077.5, spread=5.0, atr_m1=60.0,
        r_15s=-10.0, composite_score=-0.08,
        pilot_n=0, pilot_dir=0, bot_n=1, bot_pos=pos_chop, live_positions=pos_chop,
        bot_opened_tickets={930002}, buy_lots=0.01, buy_pl=0.75, tot_pl=0.75, peak_pl=0.95,
    )
    mcts_chop = {"harvest_secure": False, "fortress": {"active": True, "er_5m": 0.15, "tqc_harvest_signal": False}}
    cmds_chop = harvest.plan_commands(intel_chop, {"playbook_id": 2, "cmd_dir": 1}, mcts_chop, cfg, now_ts=1010.0)
    assert any(t == "POKER_BANK_CHIPS" and c == "CLOSE_POS|930002" for t, c in cmds_chop), f"Expected POKER_BANK_CHIPS: {cmds_chop}"
    print("PASS test_poker_anti_scared_penny_and_chop_bank")


def test_poker_fold_clean_cancels_dead_same_side_limits():
    """Within 75s of folding SELL (last_hard_cut_dir=-1), BtcAmbushPendingUnit cancels copilot SELL_LIMIT even with sticky_pullback=True."""
    cfg = CopilotConfig(fortress_profile="pokermaster_v2", lot_min=0.01, lot_max=0.05)
    intel = _make_intel(
        bid=50750.0, ask=50755.0, mid=50752.5, spread=5.0, atr_m1=60.0,
        pilot_n=0, pilot_dir=0, bot_n=0, bot_pos=[], live_positions=[],
        live_pendings=[
            {"ticket": 940001, "order_kind": "SELL_LIMIT", "price": 50820.0, "lot": 0.02},
            {"ticket": 940002, "order_kind": "BUY_STOP", "price": 50900.0, "lot": 0.02},
        ],
        copilot_pending_tickets={940001, 940002},
    )
    unit = BtcAmbushPendingUnit()
    mcts_plan = {
        "cancel_same_pends": False,
        "fortress": {"active": True, "sticky_pullback": True, "extreme_shock": False},
    }
    cmds = unit.plan_commands(
        intel, {"playbook_id": 2, "cmd_dir": -1}, mcts_plan, cfg, now_ts=1050.0,
        last_hard_cut_ts=1020.0, last_hard_cut_dir=-1,
    )
    assert any(t == "POKER_FOLD_CLEAN" and c == "CANCEL|940001" for t, c in cmds), f"Expected POKER_FOLD_CLEAN CANCEL|940001: {cmds}"
    assert not any("940002" in c for _, c in cmds), f"Should only cancel dead SELL_LIMIT: {cmds}"
    print("PASS test_poker_fold_clean_cancels_dead_same_side_limits")


def test_pokermaster_v5_sniper_live():
    """Verify option #7 pokermaster_v5 lazy CPU load, <10ms warm inference, WAIT_2CARD/SNIPER_PLAY/BANK_OR_FOLD, lot_max clamp."""
    runner = PokerMasterV5SniperRunner(
        DEFAULT_POKERMASTER_V5_PATH, DEFAULT_READER_30S_PKL, DEFAULT_READER_60S_PKL
    )
    cfg = CopilotConfig(fortress_profile="pokermaster_v5", lot_min=0.01, lot_max=0.02, pend_rings=0, pend_dist_min=0.0, pend_ring_step=0.0)
    # Weak signal -> WAIT_2CARD (no attack dir)
    intel_wait = _make_intel(
        bid=50000.0, ask=50005.0, spread=5.0, signal_dir=0, composite_score=0.01, alignment_score=0.1,
        pilot_n=0, pilot_dir=0, bot_n=0, bot_pos=[], live_positions=[],
    )
    p0 = resolve_fortress_plan("pokermaster_v5", intel_wait, cfg, pm5_runner=runner)
    assert p0["active"] is True and p0["model_loaded"] is True, f"PM5 load error: {p0.get('model_error')}"
    assert p0["sub_mode"] == "WAIT_2CARD" and p0["tqc_attack_dir"] == 0 and p0["pb_rings"] == 0

    # Warm latency + strong aligned signal -> SNIPER_PLAY / PREFLOP_PASS, lot clamped <= 0.02, rg > deepest_pb
    intel_play = _make_intel(
        bid=50000.0, ask=50005.0, spread=5.0, signal_dir=1, composite_score=0.45, alignment_score=0.90,
        pilot_n=0, pilot_dir=0, bot_n=0, bot_pos=[], live_positions=[],
    )
    t0 = time.perf_counter()
    p1 = resolve_fortress_plan("pokermaster_v5", intel_play, cfg, pm5_runner=runner)
    warm_ms = (time.perf_counter() - t0) * 1000.0
    assert warm_ms < 10.0, f"PM5 too slow: {warm_ms:.2f}ms"
    assert p1["sub_mode"] in ("SNIPER_PLAY", "PREFLOP_PASS"), f"Unexpected flat sub_mode: {p1['sub_mode']}"
    assert p1["entry_lot"] <= 0.01 and p1["pb_lot"] <= 0.01
    assert p1["rg_dist"] > p1["deepest_pb_dist"]

    # In-hand bot mode -> valid in-hand sub_mode
    intel_in = _make_intel(
        bid=50010.0, ask=50015.0, spread=5.0, signal_dir=-1, composite_score=-0.35, alignment_score=0.80,
        pilot_n=0, pilot_dir=0, bot_n=1,
        bot_pos=[{"ticket": 950001, "type": "BUY", "lot": 0.01, "price": 50005.0, "pnl_usd": 0.05}],
        live_positions=[{"ticket": 950001, "type": "BUY", "lot": 0.01, "price": 50005.0, "pnl_usd": 0.05}],
        bot_opened_tickets={950001},
    )
    p2 = resolve_fortress_plan("pokermaster_v5", intel_in, cfg, pm5_runner=runner)
    assert p2["sub_mode"] in ("BANK_OR_FOLD", "TIGHT_TRAIL", "RIDE_RUNNER"), f"Unexpected in-hand mode: {p2['sub_mode']}"
    print(f"PASS test_pokermaster_v5_sniper_live ({warm_ms:.2f}ms, flat={p1['sub_mode']}, in={p2['sub_mode']}, rg={p1['rg_dist']:.1f})")


def test_panel_sl_override_and_zero_auto_switch():
    """Panel SL ($/.01) overrides model auto-cut; 0 + abandon_early=False disables all cuts; manual tickets sacred."""
    bot_pos_130 = [{"ticket": 960001, "type": "SELL", "lot": 0.01, "price": 50658.0, "pnl_usd": -1.30}]
    bot_pos_205 = [{"ticket": 960001, "type": "SELL", "lot": 0.01, "price": 50658.0, "pnl_usd": -2.05}]
    man_pos = [{"ticket": 999005, "type": "SELL", "lot": 0.01, "price": 50658.0, "pnl_usd": -5.00}]
    mcts = {
        "harvest_secure": False, "prune_tickets": [], "pair_rescue_tickets": [],
        "fortress": {"active": True, "profile": "pokermaster_v5", "cut_per_leg": 1.15, "er_5m": 0.20},
        "counter_traps": [], "hedge_stop": None,
    }

    # 1) sl_per_001=2.00 overrides POKER_FOLD_BAD_HAND at -$1.30
    cfg_sl2 = CopilotConfig(fortress_profile="pokermaster_v5", sl_per_001=2.00, abandon_early_enabled=True)
    flank1 = BtcFlankDefenseUnit()
    intel_130 = _make_intel(
        bid=50788.0, ask=50793.0, spread=5.0, atr_m1=60.0, r_15s=20.0, r_1m=30.0, composite_score=0.25,
        pilot_n=1, pilot_dir=-1, pilot_pnl_usd=-5.00, bot_n=1, bot_pos=bot_pos_130,
        live_positions=bot_pos_130 + man_pos, bot_opened_tickets={960001}, sell_lots=0.02, sell_pl=-6.30, tot_pl=-6.30,
    )
    flank1.plan_commands(intel_130, {"playbook_id": 2, "cmd_dir": -1}, mcts, cfg_sl2, now_ts=1000.0)
    c_hold = flank1.plan_commands(intel_130, {"playbook_id": 2, "cmd_dir": -1}, mcts, cfg_sl2, now_ts=1025.0)
    assert not any(c.startswith("CLOSE_POS|") for _, c in c_hold), f"Should wait for user SL $2.00! {c_hold}"

    # At -$2.05 -> PANEL_IND_SL closes bot 960001, NEVER manual 999005!
    intel_205 = _make_intel(
        bid=50863.0, ask=50868.0, spread=5.0, atr_m1=60.0, r_15s=20.0, r_1m=30.0, composite_score=0.25,
        pilot_n=1, pilot_dir=-1, pilot_pnl_usd=-5.00, bot_n=1, bot_pos=bot_pos_205,
        live_positions=bot_pos_205 + man_pos, bot_opened_tickets={960001}, sell_lots=0.02, sell_pl=-7.05, tot_pl=-7.05,
    )
    c_sl = flank1.plan_commands(intel_205, {"playbook_id": 2, "cmd_dir": -1}, mcts, cfg_sl2, now_ts=1040.0)
    assert any(t == "PANEL_IND_SL" and c == "CLOSE_POS|960001" for t, c in c_sl), f"Expected PANEL_IND_SL: {c_sl}"
    assert not any("999005" in c for _, c in c_sl), f"Manual ticket touched! {c_sl}"

    # 2) sl_per_001=0.0 + abandon_early_enabled=False disables ALL auto-cuts
    cfg_off = CopilotConfig(fortress_profile="pokermaster_v5", sl_per_001=0.0, abandon_early_enabled=False)
    flank2 = BtcFlankDefenseUnit()
    flank2.plan_commands(intel_205, {"playbook_id": 2, "cmd_dir": -1}, mcts, cfg_off, now_ts=1000.0)
    c_off = flank2.plan_commands(intel_205, {"playbook_id": 2, "cmd_dir": -1}, mcts, cfg_off, now_ts=1025.0)
    assert not any(c.startswith("CLOSE_POS|") for _, c in c_off), f"Auto-cuts should be OFF! {c_off}"

    # 3) sl_per_001=0.0 + abandon_early_enabled=True lets POKER_FOLD_BAD_HAND run normally
    cfg_auto = CopilotConfig(fortress_profile="pokermaster_v5", sl_per_001=0.0, abandon_early_enabled=True)
    flank3 = BtcFlankDefenseUnit()
    flank3.plan_commands(intel_130, {"playbook_id": 2, "cmd_dir": -1}, mcts, cfg_auto, now_ts=1000.0)
    c_auto = flank3.plan_commands(intel_130, {"playbook_id": 2, "cmd_dir": -1}, mcts, cfg_auto, now_ts=1025.0)
    assert any(t == "POKER_FOLD_BAD_HAND" and c == "CLOSE_POS|960001" for t, c in c_auto), f"Expected auto POKER_FOLD_BAD_HAND: {c_auto}"
    print("PASS test_panel_sl_override_and_zero_auto_switch")


def test_panel_tp_override_and_zero_auto_switch():
    """Panel TP ($/.01) closes bot leg even in strong momentum; 0 + auto_basket_close=False disables auto profit-close."""
    bot_win = [{"ticket": 970001, "type": "BUY", "lot": 0.01, "price": 50000.0, "pnl_usd": 0.85}]
    man_win = [{"ticket": 999006, "type": "BUY", "lot": 0.01, "price": 50000.0, "pnl_usd": 5.00}]
    intel = _make_intel(
        bid=50085.0, ask=50090.0, spread=5.0, atr_m1=60.0, r_15s=15.0, composite_score=0.35,
        pilot_n=1, pilot_dir=1, pilot_pnl_usd=5.00, bot_n=1, bot_pos=bot_win,
        live_positions=bot_win + man_win, bot_opened_tickets={970001}, buy_lots=0.02, buy_pl=5.85, tot_pl=5.85, peak_pl=0.85,
    )
    mcts = {"harvest_secure": True, "fortress": {"active": True, "er_5m": 0.55, "tqc_harvest_signal": False}}

    # Explicit user TP $0.80 closes bot 970001 (NOT manual 999006)
    cfg_tp = CopilotConfig(fortress_profile="pokermaster_v5", tp_per_001=0.80, auto_basket_close=False)
    h1 = BtcHarvestTrailUnit()
    c_tp = h1.plan_commands(intel, {"playbook_id": 2, "cmd_dir": 1}, mcts, cfg_tp, now_ts=1000.0)
    assert any(t == "PANEL_IND_TP" and c == "CLOSE_POS|970001" for t, c in c_tp), f"Expected PANEL_IND_TP: {c_tp}"
    assert not any("999006" in c for _, c in c_tp), f"Manual ticket touched! {c_tp}"

    # 0 + auto_basket_close=False disables auto profit-close
    cfg_off = CopilotConfig(fortress_profile="pokermaster_v5", tp_per_001=0.0, auto_basket_close=False)
    h2 = BtcHarvestTrailUnit()
    c_off = h2.plan_commands(intel, {"playbook_id": 2, "cmd_dir": 1}, mcts, cfg_off, now_ts=1000.0)
    assert not any(c.startswith("CLOSE_POS|") for _, c in c_off), f"Auto profit-close should be OFF! {c_off}"
    print("PASS test_panel_tp_override_and_zero_auto_switch")


def test_panel_geometry_overrides_fortress():
    """Non-zero pend_rings/pend_dist_min/pend_ring_step override Fortress geometry while keeping rg_dist > deepest_pb_dist."""
    runner = PokerMasterV5SniperRunner(
        DEFAULT_POKERMASTER_V5_PATH, DEFAULT_READER_30S_PKL, DEFAULT_READER_60S_PKL
    )
    intel = _make_intel(bid=50000.0, ask=50005.0, spread=5.0, atr_m1=60.0)
    cfg_ovr = CopilotConfig(
        fortress_profile="pokermaster_v5", lot_min=0.01, lot_max=0.05,
        pend_rings=2, pend_dist_min=95.0, pend_ring_step=40.0,
    )
    p = resolve_fortress_plan("pokermaster_v5", intel, cfg_ovr, pm5_runner=runner)
    assert p["pb_rings"] == 2
    assert abs(p["pb_base_dist"] - 95.0) < 0.05
    assert abs(p["pb_step_dist"] - 40.0) < 0.05
    assert abs(p["deepest_pb_dist"] - 135.0) < 0.05
    assert p["rg_dist"] > p["deepest_pb_dist"]
    print(f"PASS test_panel_geometry_overrides_fortress (rings={p['pb_rings']}, base={p['pb_base_dist']}, step={p['pb_step_dist']}, rg={p['rg_dist']})")


def test_fortress_high_lot_and_10_rings_never_explode_distance():
    """With 0.11 lot, 75 legs (8.25 net lots), and pend_rings=10, AUTO distances MUST stay bounded (<$215)."""
    intel = _make_intel(
        bid=50800.0,
        ask=50805.0,
        spread=5.0,
        atr_m1=40.0,
        buy_lots=8.25,
        sell_lots=0.0,
        tot_pl=-70.0,
        lot_unit=0.11,
    )
    cfg = CopilotConfig(
        fortress_profile="pokermaster_v5",
        lot_min=0.11,
        lot_max=0.15,
        pend_rings=10,
        pend_dist_min=0.0,
        pend_ring_step=0.0,
    )
    r5 = PokerMasterV5SniperRunner(
        DEFAULT_POKERMASTER_V5_PATH, DEFAULT_READER_30S_PKL, DEFAULT_READER_60S_PKL
    )
    p5 = resolve_fortress_plan("pokermaster_v5", intel, cfg, pm5_runner=r5)
    assert p5["pb_base_dist"] <= 60.0, f"pb_base_dist exploded: {p5['pb_base_dist']}"
    assert p5["deepest_pb_dist"] <= 160.0, f"deepest_pb_dist exploded: {p5['deepest_pb_dist']}"
    assert p5["rg_dist"] <= 215.0, f"rg_dist exploded: {p5['rg_dist']}"
    assert p5["rg_dist"] > p5["deepest_pb_dist"]

    r2 = PokerMasterV2CouncilRunner(DEFAULT_POKERMASTER_V2_PATH)
    cfg2 = CopilotConfig(
        fortress_profile="pokermaster_v2",
        lot_min=0.11,
        lot_max=0.15,
        pend_rings=10,
        pend_dist_min=0.0,
        pend_ring_step=0.0,
    )
    p2 = resolve_fortress_plan("pokermaster_v2", intel, cfg2, pm2_runner=r2)
    assert p2["pb_base_dist"] <= 60.0, f"PM2 pb_base_dist exploded: {p2['pb_base_dist']}"
    assert p2["deepest_pb_dist"] <= 160.0, f"PM2 deepest_pb_dist exploded: {p2['deepest_pb_dist']}"
    assert p2["rg_dist"] <= 215.0, f"PM2 rg_dist exploded: {p2['rg_dist']}"
    print(f"PASS test_fortress_high_lot_and_10_rings_never_explode_distance (v5 base={p5['pb_base_dist']}, deep={p5['deepest_pb_dist']}, rg={p5['rg_dist']})")


def test_far_bot_pending_auto_pruned_manual_untouched():
    """BtcAmbushPendingUnit auto-cancels far BOT pendings (>$200) while leaving manual far pendings untouched."""
    pends = [
        {"ticket": 8001, "order_kind": "BUY_LIMIT", "price": 50450.0, "lot": 0.11},  # bot, $352 away
        {"ticket": 8002, "order_kind": "BUY_LIMIT", "price": 50450.0, "lot": 0.11},  # manual, $352 away
        {"ticket": 8003, "order_kind": "BUY_LIMIT", "price": 50740.0, "lot": 0.11},  # bot, $62 away (keep!)
    ]
    intel = _make_intel(
        bid=50800.0,
        ask=50805.0,
        spread=5.0,
        atr_m1=40.0,
        live_pendings=pends,
        copilot_pending_tickets={8001, 8003},
    )
    unit = BtcAmbushPendingUnit()
    cfg = CopilotConfig(fortress_profile="pokermaster_v5", pend_dist_min=0.0, pend_ring_step=0.0)
    cmds = unit.plan_commands(
        intel,
        {"playbook_id": 2, "cmd_dir": 1},
        {"fortress": {"active": True, "sticky_pullback": True}, "same_traps": [], "counter_traps": []},
        cfg,
        now_ts=1000.0,
    )
    assert ("FAR_PEND_CLEAN", "CANCEL|8001") in cmds, f"Expected far bot pending 8001 pruned, got {cmds}"
    assert not any("8002" in c for _, c in cmds), f"Manual pending 8002 must NOT be pruned: {cmds}"
    assert not any("8003" in c for _, c in cmds), f"Near bot pending 8003 must NOT be pruned: {cmds}"
    print("PASS test_far_bot_pending_auto_pruned_manual_untouched")


if __name__ == "__main__":
    test_normal_profile_inactive()
    test_rl_b_tqc_loads_and_infers_fast_on_cpu()
    test_sandgrain_geometry_and_as_skew()
    test_hybrid_poker_causal_router()
    test_poker_profile_pure_geometry()
    test_pokermaster_v2_council_live()
    test_pokermaster_v3_council_live()
    test_sticky_pullback_invariant()
    test_rearguard_behind_pullback_invariant()
    test_manual_position_safety_invariant()
    test_fortress_003_lot_not_treated_as_bait()
    test_fortress_disables_l5_bait_cancel_and_recenter()
    test_hard_safety_guard_blocks_modify_after_cancel_same_ticket()
    test_fortress_obs_and_rearguard_count_003_lot_pendings()
    test_poker_fold_bad_hand_caps_003_lot_bleed()
    test_poker_runner_lock_prevents_giveback()
    test_poker_anti_scared_penny_and_chop_bank()
    test_poker_fold_clean_cancels_dead_same_side_limits()
    test_pokermaster_v5_sniper_live()
    test_panel_sl_override_and_zero_auto_switch()
    test_panel_tp_override_and_zero_auto_switch()
    test_panel_geometry_overrides_fortress()
    test_fortress_high_lot_and_10_rings_never_explode_distance()
    test_far_bot_pending_auto_pruned_manual_untouched()
    print("ALL 24 FORTRESS LIVE PROFILE TESTS PASSED")
