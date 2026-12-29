#!/usr/bin/env python3
"""
test_card03_rewards_and_masks.py
================================
Comprehensive verification + adversarial reward-hacking suite for `CARD-03`
(`src/btc_v8_rl/rewards_and_masks.py` wired into `btc_rl_env.py`).

Tests:
  1. All 13 hard action-mask rules + bit-for-bit parity between `_compute_mask_nb`
     (`env.action_masks()`) and `explain_action_mask(...)` + unmasked step enforcement.
  2. DoD giveback vs clean exit:
     - Clean `+$1.00` exit (`+$0.60..+$1.50` band): minimal/zero giveback, strong positive total.
     - `+$0.87 -> -$0.76` gradual bleed: full incremental giveback penalized.
     - `+$0.87 -> -$0.76` 1-step flash-crash close: Audit Fix #1 proves zero escape hatch!
  3. DoD blind stacking vs BE-SL-protected scaling:
     - Exact algebraic ordering `burst(1-leg) < burst(BE-3-leg) << burst(blind-3-leg) << burst(blind-4-leg)`.
  4. Adversarial reward-hacking audit:
     - Zero idle/HOLD penalty (`100` flat HOLD steps -> EXACTLY `0.0`).
     - Partial winning `CUT_WORST` -> `r_gb == 0.0` (no false giveback!).
     - Anti-churn flat round-trip -> strictly negative `r_total < 0`.
     - `R0 / R1 / R2` ablation presets & `linear` vs `log` mode.
     - `BtcRlEnv` vs `VecBtcRlEnv` parity `< 1e-12` on identical trajectory.
     - Kill-switch (`-lambda_kill`) vs truncation (`0.0`).
  5. 10,000 mixed random + scripted steps on real `TRAIN_DAYS` (`2026-12-01, 03, 06` — NEVER Holdout)
     across `R0/R1/R2` + `VecBtcRlEnv(E=32, R2)` CPU throughput benchmark (`>= 50,000 steps/s`).
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

SRC_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v8_rl import (
    ACTION_BUY,
    ACTION_CLOSE_ALL,
    ACTION_CUT_WORST,
    ACTION_HOLD,
    ACTION_LOCK_BE_SL,
    ACTION_SELL,
    BtcRlEnv,
    EnvConfig,
    HOLDOUT_DAYS,
    MARKET_FEAT_DIM,
    MarketSegment,
    MaskConfig,
    RewardCombination,
    RewardConfig,
    USD_PER_PT_001,
    VecBtcRlEnv,
    explain_action_mask,
    load_train_segments,
)
from btc_v8_rl.data_loader import _build_binance_segment
from btc_fa_lgbm_mcts_chain.btc_project_causal_engines_cache import BINANCE_CORPUS_DIR


def _make_seg(
    ts: np.ndarray,
    bid: np.ndarray,
    ask: np.ndarray,
    atr: float = 30.0,
    mtf: float = 0.0,
    name: str = "synth_c3",
) -> MarketSegment:
    n = len(ts)
    mid = 0.5 * (bid + ask)
    spr = ask - bid
    feats = np.zeros((n, MARKET_FEAT_DIM), dtype=np.float32)
    feats[:, 29] = mtf
    seg = MarketSegment(
        name=name,
        source="synthetic",
        day="2026-12-01",
        is_holdout=False,
        first_valid_idx=0,
        eval_start_idx=0,
        eval_end_idx=n,
        ts=ts.astype(np.float64),
        close=mid.astype(np.float64),
        high=ask.astype(np.float64),
        low=bid.astype(np.float64),
        bid=bid.astype(np.float64),
        ask=ask.astype(np.float64),
        low_bid=bid.astype(np.float64),
        high_ask=ask.astype(np.float64),
        spread=spr.astype(np.float64),
        atr_m1_f=np.full(n, max(atr, 15.0), dtype=np.float32),
        mtf_signed=np.full(n, mtf, dtype=np.float32),
        market_feats=feats,
    )
    seg.validate()
    return seg


def test_1_mask_rules_and_explain_parity():
    mcfg = MaskConfig(
        max_legs=3,
        mtf_hard_block=0.45,
        max_spread_pts=30.0,
        dd_budget_floor=0.15,
        min_scale_gap_sec=30.0,
        anti_martingale_atr_mult=1.0,
        be_trigger_min_pts=25.0,
        be_trigger_atr_mult=0.8,
        be_buffer_pts=10.0,
        min_stop_dist_pts=2.0,
        cooldown_sec=45.0,
        sl_dir_cooldown_sec=90.0,
    )

    # 1A: All block reasons verified via explain_action_mask
    def exp(**kw):
        defaults = dict(
            now_ts=100.0,
            bid_px=50000.0,
            ask_px=50005.0,
            spread_px=5.0,
            atr_m1_f=30.0,
            mtf_signed=0.0,
            n_open=0,
            pos_side=[],
            pos_entry=[],
            pos_be_locked=[],
            pos_open_ts=[],
            pos_pnl=[],
            balance=100.0,
            floating_pnl=0.0,
            ep_dd=0.0,
            cooldown_until=0.0,
            sl_cd_buy_until=0.0,
            sl_cd_sell_until=0.0,
            mask_cfg=mcfg,
        )
        defaults.update(kw)
        return explain_action_mask(**defaults)

    # Flat clean
    m, r = exp()
    assert list(m) == [True, True, True, False, False, False]
    assert "FLAT_NO_CLOSE" in r[3] and "FLAT_NO_CLOSE" in r[4] and "CUT_WORST_REQUIRES_2_LEGS" in r[5]

    # MTF hard block bearish -> BUY blocked, SELL allowed
    m, r = exp(mtf_signed=-0.60)
    assert (not m[1]) and m[2] and "MTF_HARD_BLOCK" in r[1]

    # Wide spread -> BUY & SELL blocked
    m, r = exp(spread_px=35.0, ask_px=50035.0)
    assert (not m[1]) and (not m[2]) and "MAX_SPREAD" in r[1] and "MAX_SPREAD" in r[2]

    # DD budget floor (ep_dd = 13.0 / 15.0 -> rem = 0.133 <= 0.15)
    m, r = exp(ep_dd=13.0)
    assert (not m[1]) and (not m[2]) and "DD_BUDGET_FLOOR" in r[1]

    # Universal & directional cooldowns
    m, r = exp(cooldown_until=120.0)
    assert (not m[1]) and (not m[2]) and "UNIVERSAL_COOLDOWN" in r[1]
    m, r = exp(sl_cd_buy_until=150.0)
    assert (not m[1]) and m[2] and "SL_DIR_COOLDOWN" in r[1]

    # Insufficient margin
    m, r = exp(balance=3.0)
    assert (not m[1]) and (not m[2]) and "INSUFFICIENT_MARGIN" in r[1]

    # 1 open LONG winning (eligible BE, no hedge SELL, no CUT_WORST)
    m, r = exp(
        n_open=1, pos_side=[1], pos_entry=[50000.0], pos_be_locked=[False],
        pos_open_ts=[50.0], pos_pnl=[0.35], floating_pnl=0.35,
    )
    assert list(m) == [True, True, False, True, True, False]
    assert "SINGLE_SIDE_NO_HEDGE" in r[2] and "CUT_WORST_REQUIRES_2_LEGS" in r[5]

    # Scale gap & anti-martingale & max_legs
    m, r = exp(
        n_open=1, pos_side=[1], pos_entry=[50040.0], pos_be_locked=[False],
        pos_open_ts=[90.0], pos_pnl=[-0.40], floating_pnl=-0.40,
    )
    assert (not m[1]) and "MIN_SCALE_GAP" in r[1] and "ANTI_MARTINGALE" in r[1] and "NO_ELIGIBLE_BE_LEG" in r[4]

    m, r = exp(
        n_open=3, pos_side=[1, 1, 1], pos_entry=[50000.0, 50000.0, 50000.0],
        pos_be_locked=[True, True, True], pos_open_ts=[10.0, 40.0, 60.0],
        pos_pnl=[0.5, 0.5, 0.5], floating_pnl=1.5,
    )
    assert (not m[1]) and "MAX_LEGS" in r[1] and m[3] and (not m[4]) and m[5]

    # 1B: Bit-for-bit parity between BtcRlEnv.action_masks() and explain_action_mask + unmasked bypass block
    n = 120
    ts = np.arange(n, dtype=np.float64)
    bid = np.full(n, 50000.0); ask = np.full(n, 50005.0)
    # After first BUY at t=1 (fill 50005.5), drop briefly to test ANTI_MARTINGALE unmasked bypass
    bid[4:20] = 49960.0; ask[4:20] = 49965.0  # worst = -45.5 pts < -1.0 * 30.0
    seg = _make_seg(ts, bid, ask, atr=30.0)
    cfg = EnvConfig(eval_mode=True, step_sec=2, slip_range_frac=0.0, dd_kill_usd=15.0)
    env = BtcRlEnv(seg, cfg=cfg, mask_cfg=mcfg, reward_cfg=RewardConfig.preset_r2())
    env.reset(options={"start_idx": 0})
    env.step(ACTION_BUY)
    # Unmasked BUY at t=2 (scale gap = 1s < 30s!) MUST be blocked in 2-sub-tick execution
    _, _, _, _, info = env.step(ACTION_BUY)
    assert info["n_open"] == 1, f"min_scale_gap bypassed by raw step! n_open={info['n_open']}"
    # Check bit-for-bit mask parity with explain_action_mask
    def _check_parity(info_d):
        k = info_d["idx"]
        exp_m, _ = explain_action_mask(
            now_ts=float(seg.ts[k]),
            bid_px=float(seg.bid[k]),
            ask_px=float(seg.ask[k]),
            spread_px=float(seg.spread[k]),
            atr_m1_f=float(seg.atr_m1_f[k]),
            mtf_signed=float(seg.mtf_signed[k]),
            n_open=env._n_open,
            pos_side=env._pos_side[: env._n_open],
            pos_entry=env._pos_entry[: env._n_open],
            pos_be_locked=env._pos_be_locked[: env._n_open],
            pos_open_ts=env._pos_open_ts[: env._n_open],
            pos_pnl=env._pos_pnl[: env._n_open],
            balance=env._balance,
            floating_pnl=env._floating_pnl,
            ep_dd=env._ep_dd,
            cooldown_until=env._cooldown_until,
            sl_cd_buy_until=env._sl_cd_buy_until,
            sl_cd_sell_until=env._sl_cd_sell_until,
            mask_cfg=mcfg,
        )
        assert np.array_equal(info_d["action_mask"], exp_m), f"Mask mismatch: {info_d['action_mask']} vs {exp_m}"

    _check_parity(info)
    # Also test ANTI_MARTINGALE block on raw unmasked BUY at t=4 (still only 3s after t=1, step ahead to t=35!)
    bid[20:] = 49960.0; ask[20:] = 49965.0
    seg_am = _make_seg(ts, bid, ask, atr=30.0)
    env_am = BtcRlEnv(seg_am, cfg=cfg, mask_cfg=mcfg, reward_cfg=RewardConfig.preset_r2())
    env_am.reset(options={"start_idx": 0})
    env_am.step(ACTION_BUY)
    for _ in range(18):  # advance past 30s scale gap
        _, _, _, _, info_am = env_am.step(ACTION_HOLD)
        _check_parity(info_am)
    _, _, _, _, info_am = env_am.step(ACTION_BUY)
    assert info_am["n_open"] == 1, f"ANTI_MARTINGALE bypassed by raw step! n_open={info_am['n_open']}"

    # Also test DD_BUDGET_FLOOR block on raw unmasked BUY
    m_dd = env_am._ep_dd
    env_am._ep_dd = 13.0  # rem_dd_budget = 0.133 <= 0.15
    env_am._n_open = 0
    env_am._pos_side.fill(0)
    _, _, _, _, info_dd = env_am.step(ACTION_BUY)
    assert info_dd["n_open"] == 0, "DD_BUDGET_FLOOR bypassed by raw step!"
    assert m_dd >= 0.0

    # Verify MaskConfig round-trip
    mc2 = MaskConfig.from_dict(mcfg.to_dict())
    assert mc2 == mcfg

    print("[PASS] test_1_mask_rules_and_explain_parity: 13 rules + bit-for-bit parity + raw bypass blocked")


def test_2_dod_giveback_vs_clean_exit():
    rcfg = RewardConfig.preset_r2(lambda_dd=0.50, lambda_turn=0.02, lambda_stack=0.25, lambda_gb=0.30, gb_min_peak_usd=0.50)
    ecfg = EnvConfig(
        eval_mode=True, step_sec=2, slip_entry_fixed=0.50, slip_sl_fixed=1.50,
        slip_range_frac=0.0, emergency_sl_min_pts=500.0,
    )

    # 2A: Clean +$1.00 exit (within +$0.60..+$1.50 DoD band)
    n = 20
    ts = np.arange(n, dtype=np.float64)
    bid = np.full(n, 50000.0); ask = np.full(n, 50005.0)
    # BUY fill at t=1: 50005.50; rally to bid=50106.0 -> CLOSE_ALL at t=3 fills 50105.50 = +$1.00!
    bid[2:] = 50106.0; ask[2:] = 50111.0
    env = BtcRlEnv(_make_seg(ts, bid, ask), cfg=ecfg, reward_cfg=rcfg)
    env.reset(options={"start_idx": 0})
    env.step(ACTION_BUY)
    env.step(ACTION_CLOSE_ALL)
    s_clean = env._reward_fn.summary()
    assert abs(s_clean["sum_pnl"] - 1.00) < 1e-9, f"clean pnl={s_clean['sum_pnl']}"
    assert s_clean["sum_gb"] < 0.01 and s_clean["sum_dd"] <= 0.005  # only $0.005 exit slippage
    assert s_clean["sum_total"] > 0.85

    # 2B: +$0.87 -> -$0.76 gradual multi-step bleed
    bid2 = np.full(n, 50000.0); ask2 = np.full(n, 50005.0)
    # BUY fill t=1: 50005.50
    bid2[2] = 50092.50; ask2[2] = 50097.50  # +$0.870 peak!
    bid2[4] = 50050.00; ask2[4] = 50055.00
    bid2[6] = 50000.00; ask2[6] = 50005.00
    bid2[7:] = 49930.00; ask2[7:] = 49935.00  # CLOSE_ALL at t=7 fills 49929.50 = -$0.760!
    env2 = BtcRlEnv(_make_seg(ts, bid2, ask2), cfg=ecfg, reward_cfg=rcfg)
    env2.reset(options={"start_idx": 0})
    env2.step(ACTION_BUY)
    env2.step(ACTION_HOLD)
    env2.step(ACTION_HOLD)
    env2.step(ACTION_CLOSE_ALL)
    s_bleed = env2._reward_fn.summary()
    assert abs(s_bleed["sum_gb"] - (0.30 * 0.87)) < 1e-4, f"gradual gb={s_bleed['sum_gb']} vs {0.30 * 0.87}"
    assert s_bleed["sum_dd"] > 0.50 and s_bleed["sum_total"] < -1.0

    # 2C: +$0.87 -> -$0.76 SINGLE-STEP flash-crash close (Audit Fix #1 — zero escape hatch!)
    bid3 = np.full(n, 50000.0); ask3 = np.full(n, 50005.0)
    bid3[2] = 50092.50; ask3[2] = 50097.50  # +$0.870 peak at t=2
    bid3[3:] = 49930.00; ask3[3:] = 49935.00  # CLOSE_ALL at t=3 fills 49929.50 = -$0.760 on SAME step n_open->0!
    env3 = BtcRlEnv(_make_seg(ts, bid3, ask3), cfg=ecfg, reward_cfg=rcfg)
    env3.reset(options={"start_idx": 0})
    env3.step(ACTION_BUY)
    env3.step(ACTION_CLOSE_ALL)
    s_flash = env3._reward_fn.summary()
    assert abs(s_flash["sum_gb"] - (0.30 * 0.87)) < 1e-4, (
        f"FLASH-CRASH ESCAPE HATCH! gb={s_flash['sum_gb']} vs {0.30 * 0.87}"
    )

    print(
        f"[PASS] test_2_dod_giveback_vs_clean_exit: "
        f"clean=+{s_clean['sum_total']:.3f} (gb={s_clean['sum_gb']:.3f}) | "
        f"bleed={s_bleed['sum_total']:.3f} (gb={s_bleed['sum_gb']:.3f}) | "
        f"flash={s_flash['sum_total']:.3f} (gb={s_flash['sum_gb']:.3f})"
    )


def test_3_dod_blind_stacking_vs_be_protected_scaling():
    rcfg = RewardConfig.preset_r2(lambda_turn=0.02, lambda_stack=0.25, stack_ref_legs=3)
    rc = RewardCombination(rcfg)

    def burst_for(is_add: float, n_unprot: float) -> float:
        m = np.zeros(15, dtype=np.float64)
        m[0] = 100.0; m[1] = 100.0
        m[4] = 1.0; m[5] = is_add; m[6] = n_unprot
        _, comp = rc.compute_step(m, terminated=False)
        return comp["burst"]

    b_1leg = burst_for(0.0, 1.0)
    b_be3 = burst_for(1.0, 1.0)  # 2 legs BE-SL locked, 1 new unprotected leg
    b_blind3_2 = burst_for(1.0, 2.0)
    b_blind3_3 = burst_for(1.0, 3.0)
    b_blind4 = burst_for(1.0, 4.0)

    assert abs(b_1leg - 0.02) < 1e-12
    assert abs(b_be3 - (0.02 + 0.25 * (1.0 / 3.0) ** 2)) < 1e-12
    assert abs(b_blind3_2 - (0.02 + 0.25 * (2.0 / 3.0) ** 2)) < 1e-12
    assert abs(b_blind3_3 - (0.02 + 0.25 * 1.0)) < 1e-12
    assert abs(b_blind4 - (0.02 + 0.25 * (4.0 / 3.0) ** 2)) < 1e-12
    assert b_1leg < b_be3 < b_blind3_2 < b_blind3_3 < b_blind4

    # Also verify live inside BtcRlEnv (BE-protected 3-leg vs blind 3-leg)
    n = 200
    ts = np.arange(n, dtype=np.float64)
    bid = np.full(n, 50000.0); ask = np.full(n, 50005.0)
    bid[2:] = 50040.0; ask[2:] = 50045.0  # rally enough for BE lock
    seg = _make_seg(ts, bid, ask, atr=30.0)
    ecfg = EnvConfig(eval_mode=True, step_sec=2, max_legs=4, min_scale_gap_sec=2.0, slip_range_frac=0.0)

    # Blind 3-leg
    e_blind = BtcRlEnv(seg, cfg=ecfg, reward_cfg=rcfg)
    e_blind.reset(options={"start_idx": 0})
    e_blind.step(ACTION_BUY)
    e_blind.step(ACTION_BUY)
    e_blind.step(ACTION_BUY)
    sb = e_blind._reward_fn.summary()

    # BE-protected 3-leg
    e_be = BtcRlEnv(seg, cfg=ecfg, reward_cfg=rcfg)
    e_be.reset(options={"start_idx": 0})
    e_be.step(ACTION_BUY)
    e_be.step(ACTION_LOCK_BE_SL)
    e_be.step(ACTION_BUY)
    e_be.step(ACTION_LOCK_BE_SL)
    e_be.step(ACTION_BUY)
    sp = e_be._reward_fn.summary()

    assert sp["sum_burst"] < sb["sum_burst"], f"BE burst {sp['sum_burst']} should be < blind {sb['sum_burst']}"
    print(
        f"[PASS] test_3_dod_blind_stacking_vs_be_protected_scaling: "
        f"1leg={b_1leg:.4f} < BE3={b_be3:.4f} < blind3={b_blind3_3:.4f} < blind4={b_blind4:.4f} | "
        f"env BE={sp['sum_burst']:.4f} < blind={sb['sum_burst']:.4f}"
    )


def test_4_adversarial_reward_hacking_audit():
    n = 250
    ts = np.arange(n, dtype=np.float64)
    bid = np.full(n, 50000.0); ask = np.full(n, 50005.0)
    seg = _make_seg(ts, bid, ask, atr=30.0)

    # 4A: Zero idle/HOLD penalty (100 flat steps == EXACTLY 0.0)
    ecfg = EnvConfig(eval_mode=True, step_sec=2, slip_range_frac=0.0)
    e_hold = BtcRlEnv(seg, cfg=ecfg, reward_cfg=RewardConfig.preset_r2())
    e_hold.reset(options={"start_idx": 0})
    for _ in range(100):
        _, r, tm, tr, _ = e_hold.step(ACTION_HOLD)
        assert r == 0.0 and not tm and not tr

    # 4B: Anti-churn flat round-trip strictly negative
    e_churn = BtcRlEnv(seg, cfg=ecfg, reward_cfg=RewardConfig.preset_r2())
    e_churn.reset(options={"start_idx": 0})
    e_churn.step(ACTION_BUY)
    e_churn.step(ACTION_CLOSE_ALL)
    assert e_churn._reward_fn.summary()["sum_total"] < -0.05

    # 4C: Partial winning CUT_WORST gives r_gb == 0.0 (no false giveback!)
    bid_p = np.full(n, 50000.0); ask_p = np.full(n, 50005.0)
    bid_p[2:] = 50060.0; ask_p[2:] = 50065.0  # leg1 upnl = +0.545 (>= $0.50 gb_min_peak!)
    bid_p[5:] = 50070.0; ask_p[5:] = 50075.0  # leg2 opens slightly worse, rallies together
    # Test directly with clean winning partial close
    bid_pw = np.full(n, 50000.0); ask_pw = np.full(n, 50005.0)
    bid_pw[2:] = 50080.0; ask_pw[2:] = 50085.0  # leg1 at 50005.5 -> +0.745
    # Open leg2 at t=3 (50085.5), then bid stays 50085 -> CUT_WORST loses only spread+slip
    # Better: rally bid to 50160 at t=5 so BOTH legs are winning and total keeps climbing!
    bid_pw[5:] = 50160.0; ask_pw[5:] = 50165.0
    e_pw = BtcRlEnv(
        _make_seg(ts, bid_pw, ask_pw),
        cfg=EnvConfig(eval_mode=True, step_sec=2, min_scale_gap_sec=2.0, slip_entry_fixed=0.0, slip_range_frac=0.0),
        reward_cfg=RewardConfig.preset_r2(),
    )
    e_pw.reset(options={"start_idx": 0})
    e_pw.step(ACTION_BUY)
    e_pw.step(ACTION_BUY)
    e_pw.step(ACTION_HOLD)
    _, _, _, _, info_pw = e_pw.step(ACTION_CUT_WORST)
    assert info_pw["n_open"] == 1
    assert info_pw["reward_components"]["gb"] == 0.0, f"False giveback on winning partial CUT_WORST: {info_pw['reward_components']}"

    # 4D: R0/R1/R2 preset isolation + log mode + kill vs truncation
    r0 = RewardCombination(RewardConfig.preset_r0())
    r1 = RewardCombination(RewardConfig.preset_r1())
    r2 = RewardCombination(RewardConfig.preset_r2())
    r_log = RewardCombination(RewardConfig.preset_r2(pnl_mode="log", log_scale=100.0))
    m_test = np.array([100.0, 99.0, 0.0, 1.0, 1.0, 1.0, 3.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    _, c0 = r0.compute_step(m_test, terminated=False)
    _, c1 = r1.compute_step(m_test, terminated=False)
    _, c2 = r2.compute_step(m_test, terminated=False)
    _, cl = r_log.compute_step(m_test, terminated=True)
    assert c0["dd"] == 0.0 and c0["burst"] == 0.0 and c0["gb"] == 0.0 and c0["kill"] == 0.0
    assert c1["dd"] > 0.0 and c1["burst"] > 0.0 and c1["gb"] == 0.0
    assert c2["dd"] > 0.0 and c2["burst"] > 0.0 and c2["gb"] > 0.0
    assert abs(cl["pnl"] - 100.0 * np.log(99.0 / 100.0)) < 1e-12
    assert abs(cl["kill"] - 5.0) < 1e-12

    # 4E: BtcRlEnv vs VecBtcRlEnv exact reward parity (< 1e-12)
    rng = np.random.default_rng(321)
    bid_v = 50000.0 + np.cumsum(rng.normal(0.0, 8.0, size=n))
    ask_v = bid_v + 5.0
    seg_v = _make_seg(ts, bid_v, ask_v, atr=30.0)
    vcfg = EnvConfig(eval_mode=True, step_sec=2, episode_steps=50, slip_range_frac=0.0, min_scale_gap_sec=4.0)
    rcfg_v = RewardConfig.preset_r2()
    s_env = BtcRlEnv(seg_v, cfg=vcfg, reward_cfg=rcfg_v)
    v_env = VecBtcRlEnv([seg_v], num_envs=1, cfg=vcfg, reward_cfg=rcfg_v)
    s_obs, s_info = s_env.reset(options={"start_idx": 0})
    v_env.reset()
    v_env.idx_cur[0] = 0
    v_env.end_idx[0] = seg_v.eval_end_idx
    v_env._reset_one = lambda e: None  # prevent auto-reset during parity check
    max_r_diff = 0.0
    for step_i in range(45):
        valid = np.flatnonzero(s_info["action_mask"])
        act = int(rng.choice(valid))
        s_obs, s_r, s_tm, s_tr, s_info = s_env.step(act)
        v_obs, v_r, v_tm, v_tr, v_m, _ = v_env.step(np.array([act], dtype=np.int64))
        max_r_diff = max(max_r_diff, abs(s_r - float(v_r[0])))
        assert s_tm == bool(v_tm[0]) and s_tr == bool(v_tr[0])
        assert np.array_equal(s_info["action_mask"], v_m[0])
        if s_tm or s_tr:
            break
    assert max_r_diff < 1e-12, f"BtcRlEnv vs VecBtcRlEnv reward mismatch: {max_r_diff}"

    # Verify config round-trip
    assert RewardConfig.from_dict(rcfg_v.to_dict()) == rcfg_v

    print(f"[PASS] test_4_adversarial_reward_hacking_audit: 0 idle pen, anti-churn, partial CUT_WORST, R0/R1/R2/log, vec_diff={max_r_diff:.2e}")


def _load_fast_train_days(days=("2026-12-01", "2026-12-03", "2026-12-06")):
    segs = []
    for day in days:
        assert day not in HOLDOUT_DAYS
        d_raw = np.load(os.path.join(BINANCE_CORPUS_DIR, f"BTCUSDT_1s_{day}.npz"))
        d_ec = np.load(os.path.join(BINANCE_CORPUS_DIR, f"engine_cache_{day}.npz"))
        # Use clean non-DEV morning slices (00:00..07:00 UTC) for fast smoke tests
        segs.append(_build_binance_segment(day, day, d_raw, d_ec, 0, 25200, 3600, 25200, False, 3600))
    return segs


def test_5_10k_smoke_and_vec_speed():
    segs = _load_fast_train_days()
    rng = np.random.default_rng(2026)

    for preset_fn in (RewardConfig.preset_r0, RewardConfig.preset_r1, RewardConfig.preset_r2):
        rcfg = preset_fn()
        env = BtcRlEnv(segs, cfg=EnvConfig(episode_steps=1800, step_sec=2), reward_cfg=rcfg, seed=11)
        obs, info = env.reset()
        max_decomp_err = 0.0
        for _ in range(3400 if rcfg.preset_name != "R2" else 3400):
            valid = np.flatnonzero(info["action_mask"])
            act = int(rng.choice(valid))
            obs, r, tm, tr, info = env.step(act)
            c = info["reward_components"]
            assert np.all(np.isfinite(obs)) and np.isfinite(r)
            assert info["pendings"] == 0
            decomp_err = abs(r - (c["pnl"] - c["dd"] - c["burst"] - c["gb"] - c["kill"]))
            if decomp_err > max_decomp_err:
                max_decomp_err = decomp_err
            if tm or tr:
                obs, info = env.reset()
        assert max_decomp_err < 1e-12, f"{rcfg.preset_name} decomp err={max_decomp_err}"

    # Vectorized CPU throughput benchmark with full R2 reward enabled
    num_envs = 32
    venv = VecBtcRlEnv(segs, num_envs=num_envs, cfg=EnvConfig(episode_steps=1800, step_sec=2), reward_cfg=RewardConfig.preset_r2(), seed=55)
    vobs, vmasks = venv.reset()
    for _ in range(10):
        probs = vmasks.astype(np.float64) * rng.random((num_envs, 6))
        vobs, vr, vtm, vtr, vmasks, _ = venv.step(np.argmax(probs, axis=1))
    n_iters = 2000
    total_steps = num_envs * n_iters
    t0 = time.perf_counter()
    for _ in range(n_iters):
        probs = vmasks.astype(np.float64) * rng.random((num_envs, 6))
        vobs, vr, vtm, vtr, vmasks, _ = venv.step(np.argmax(probs, axis=1))
    dt = time.perf_counter() - t0
    sps = total_steps / dt
    assert np.all(np.isfinite(vobs)) and np.all(np.isfinite(vr))
    assert sps >= 50_000.0, f"Vec R2 speed too low: {sps:.0f} steps/s"
    s_r2 = venv._reward_fn.summary()
    print(
        f"[PASS] test_5_10k_smoke_and_vec_speed: 10,200 steps across R0/R1/R2 "
        f"(max_decomp_err < 1e-12, 0 NaN/Inf, 0 pendings) | "
        f"vec(E=32, R2)={sps:,.0f} steps/s ({total_steps} steps in {dt:.2f}s) | "
        f"mean_pnl={s_r2['mean_pnl']:+.5f} mean_dd={s_r2['mean_dd']:.5f} "
        f"mean_burst={s_r2['mean_burst']:.5f} mean_gb={s_r2['mean_gb']:.5f}"
    )


def main():
    test_1_mask_rules_and_explain_parity()
    test_2_dod_giveback_vs_clean_exit()
    test_3_dod_blind_stacking_vs_be_protected_scaling()
    test_4_adversarial_reward_hacking_audit()
    test_5_10k_smoke_and_vec_speed()
    print("\n=== ALL CARD-03 TESTS PASSED ===")


if __name__ == "__main__":
    main()
