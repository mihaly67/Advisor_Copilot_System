"""
btc_rl_env.py
=============
Clean, standalone, strictly causal 1s-2s BTCUSD CFD/Futures Gymnasium + Numba-vectorized simulator.

Implements V8_RL_SPEC.md §4, §5, §6 (v1.1):
  - Pure float64 internal accounting; float32 observations (55 dims, clipped [-10, 10]).
  - Exact 2-sub-tick causal execution sequence for `step_sec = 2`:
      Sub-tick 1 (t -> t+1): active SLs & MT5 stop-out -> delayed action (BUY/SELL/CLOSE_ALL/
                             CUT_WORST/LOCK_BE_SL with MT5 INVALID_STOPS guard)
      Sub-tick 2 (t+1 -> t+2): all active SLs (incl. newly opened emergency SL) & stop-out -> MTM
  - Clean `dt > 10s` gap handling (jumps directly to idx_next with zero phantom sub-ticks).
  - Universal cooldown on ANY open-leg close (agent OR broker winning BE-SL OR losing SL);
    directional `sl_dir_cd` ONLY on losing broker SL / stop-out (`pnl < 0`).
  - Zero orphan pending orders (`pendings == 0` invariant).
  - Deterministic slot sorting (`slot 0` = worst leg).
  - Proper truncation bootstrapping (`terminated=False, truncated=True` at horizon end;
    `terminated=True, truncated=False` on kill-switch / stop-out bankruptcy).
  - `basket_pnl = basket_realized_since_flat + floating_pnl` so partial profitable closes
    (`CUT_WORST`) never trigger false giveback, and `giveback_frac = 0.0` when `basket_mfe < $0.25`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import gymnasium as gym
from gymnasium import spaces
import numba as nb
import numpy as np

from . import (
    ACTION_BUY,
    ACTION_CLOSE_ALL,
    ACTION_CUT_WORST,
    ACTION_HOLD,
    ACTION_LOCK_BE_SL,
    ACTION_SELL,
    MARKET_FEAT_DIM,
    N_ACTIONS,
    OBS_DIM,
    USD_PER_PT_001,
)
from .data_loader import MarketSegment
from .rewards_and_masks import (
    MaskConfig,
    RewardCombination,
    RewardConfig,
)


@dataclass
class EnvConfig:
    """Simulator, micro-account, cost, cooldown, and hard-mask configuration."""

    # Cadence & horizon
    step_sec: int = 2
    episode_steps: int = 1800  # 1h @ 2s
    max_gap_subtick_sec: float = 10.0

    # IC Markets BTCUSD micro-account contract (V8_RL_SPEC.md §4 v1.1)
    max_legs: int = 3
    lot_unit: float = 0.01
    contract_size: float = 1.0  # 0.01 lot = 0.01 BTC
    usd_per_pt_001: float = USD_PER_PT_001
    initial_equity: float = 100.0
    leverage: float = 100.0
    stop_out_level: float = 0.50  # MT5 margin stop-out threshold
    dd_kill_usd: float = 15.0  # Kill-switch episode max drawdown ($)

    # Asymmetric cost & slippage model (aurum/execution/costs.py:349-535)
    slip_entry_fixed: float = 0.50  # pts
    slip_sl_fixed: float = 1.50  # pts
    slip_range_frac: float = 0.05
    extra_spread_usd: float = 0.0  # For CARD-05 stress tests ($8-$10 spread)
    extra_sl_slip_pts: float = 0.0  # For CARD-05 stress tests ($10-$20 slip)
    commission_per_leg: float = 0.0

    # Protective SL & BE-SL rules
    emergency_sl_min_pts: float = 120.0
    emergency_sl_atr_mult: float = 3.0
    be_trigger_min_pts: float = 25.0
    be_trigger_atr_mult: float = 0.8
    be_buffer_pts: float = 10.0
    min_stop_dist_pts: float = 2.0  # MT5 INVALID_STOPS guard

    # Cooldowns (seconds)
    cooldown_sec: float = 45.0  # Universal cooldown on ANY close (incl. BE-SL)
    sl_dir_cooldown_sec: float = 90.0  # Directional cooldown ONLY on losing broker SL/stop-out

    # Action mask thresholds (baseline defaults — calibrated in CARD-03/04 on DEV)
    mtf_hard_block: float = 0.45
    max_spread_pts: float = 30.0
    dd_budget_floor: float = 0.15
    min_scale_gap_sec: float = 30.0
    anti_martingale_atr_mult: float = 1.0

    # Episode control
    eod_close_on_truncation: bool = False
    eval_mode: bool = False
    reward_equity_unit: float = 1.0


# ---------------------------------------------------------------------------
# Numba Core Engine (pure float64 internal accounting)
# ---------------------------------------------------------------------------
@nb.njit(cache=True)
def _calc_leg_pnl_usd(
    side: int,
    entry: float,
    bid_px: float,
    ask_px: float,
    usd_per_pt: float,
) -> float:
    if side == 1:
        return (bid_px - entry) * usd_per_pt
    return (entry - ask_px) * usd_per_pt


@nb.njit(cache=True)
def _calc_margin_req(price: float, lot_unit: float, contract_size: float, leverage: float) -> float:
    return (lot_unit * contract_size * price) / leverage


@nb.njit(cache=True)
def _sort_legs_by_pnl(
    n_open: int,
    pos_side: np.ndarray,
    pos_entry: np.ndarray,
    pos_sl: np.ndarray,
    pos_sl_active: np.ndarray,
    pos_be_locked: np.ndarray,
    pos_open_ts: np.ndarray,
    pos_pnl: np.ndarray,
    bid_px: float,
    ask_px: float,
    usd_per_pt: float,
) -> float:
    """Update MTM per leg and insertion-sort ascending by pnl_usd (`slot 0` = worst leg)."""
    tot = 0.0
    for i in range(n_open):
        p = _calc_leg_pnl_usd(pos_side[i], pos_entry[i], bid_px, ask_px, usd_per_pt)
        pos_pnl[i] = p
        tot += p
    for i in range(1, n_open):
        k_side = pos_side[i]
        k_entry = pos_entry[i]
        k_sl = pos_sl[i]
        k_act = pos_sl_active[i]
        k_be = pos_be_locked[i]
        k_ts = pos_open_ts[i]
        k_pnl = pos_pnl[i]
        j = i - 1
        while j >= 0 and pos_pnl[j] > k_pnl:
            pos_side[j + 1] = pos_side[j]
            pos_entry[j + 1] = pos_entry[j]
            pos_sl[j + 1] = pos_sl[j]
            pos_sl_active[j + 1] = pos_sl_active[j]
            pos_be_locked[j + 1] = pos_be_locked[j]
            pos_open_ts[j + 1] = pos_open_ts[j]
            pos_pnl[j + 1] = pos_pnl[j]
            j -= 1
        pos_side[j + 1] = k_side
        pos_entry[j + 1] = k_entry
        pos_sl[j + 1] = k_sl
        pos_sl_active[j + 1] = k_act
        pos_be_locked[j + 1] = k_be
        pos_open_ts[j + 1] = k_ts
        pos_pnl[j + 1] = k_pnl
    return tot


@nb.njit(cache=True)
def _remove_leg(
    idx: int,
    n_open: int,
    pos_side: np.ndarray,
    pos_entry: np.ndarray,
    pos_sl: np.ndarray,
    pos_sl_active: np.ndarray,
    pos_be_locked: np.ndarray,
    pos_open_ts: np.ndarray,
    pos_pnl: np.ndarray,
) -> int:
    last = n_open - 1
    for j in range(idx, last):
        pos_side[j] = pos_side[j + 1]
        pos_entry[j] = pos_entry[j + 1]
        pos_sl[j] = pos_sl[j + 1]
        pos_sl_active[j] = pos_sl_active[j + 1]
        pos_be_locked[j] = pos_be_locked[j + 1]
        pos_open_ts[j] = pos_open_ts[j + 1]
        pos_pnl[j] = pos_pnl[j + 1]
    pos_side[last] = 0
    pos_entry[last] = 0.0
    pos_sl[last] = 0.0
    pos_sl_active[last] = False
    pos_be_locked[last] = False
    pos_open_ts[last] = 0.0
    pos_pnl[last] = 0.0
    return last


@nb.njit(cache=True)
def _total_margin(n_open: int, pos_entry: np.ndarray, lot_unit: float, contract_size: float, leverage: float) -> float:
    m = 0.0
    for i in range(n_open):
        m += _calc_margin_req(pos_entry[i], lot_unit, contract_size, leverage)
    return m


@nb.njit(cache=True)
def _clip_f(x: float, lo: float, hi: float) -> float:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


@nb.njit(cache=True)
def _compute_mask_nb(
    now_ts: float,
    bid_px: float,
    ask_px: float,
    spread_px: float,
    atr_m1_f: float,
    mtf_signed: float,
    n_open: int,
    pos_side: np.ndarray,
    pos_entry: np.ndarray,
    pos_be_locked: np.ndarray,
    pos_open_ts: np.ndarray,
    pos_pnl: np.ndarray,
    balance: float,
    floating_pnl: float,
    ep_dd: float,
    cooldown_until: float,
    sl_cd_buy_until: float,
    sl_cd_sell_until: float,
    max_legs: int,
    lot_unit: float,
    contract_size: float,
    usd_per_pt: float,
    leverage: float,
    dd_kill_usd: float,
    be_trigger_min_pts: float,
    be_trigger_atr_mult: float,
    mtf_hard_block: float,
    max_spread_pts: float,
    dd_budget_floor: float,
    min_scale_gap_sec: float,
    anti_martingale_atr_mult: float,
    slip_entry_fixed: float,
    commission_per_leg: float,
    out_mask: np.ndarray,
) -> None:
    out_mask[0] = True  # HOLD always valid
    out_mask[1] = False
    out_mask[2] = False
    out_mask[3] = False
    out_mask[4] = False
    out_mask[5] = False

    side_dir = pos_side[0] if n_open > 0 else 0
    equity = balance + floating_pnl
    used_margin = _total_margin(n_open, pos_entry, lot_unit, contract_size, leverage)
    free_margin = equity - used_margin
    rem_dd_budget = _clip_f(1.0 - ep_dd / max(dd_kill_usd, 1e-6), 0.0, 1.0)
    cd_ok = now_ts >= cooldown_until
    spr_ok = spread_px <= max_spread_pts
    dd_ok = rem_dd_budget > dd_budget_floor

    scale_ok = True
    if n_open >= 1:
        last_entry_ts = pos_open_ts[0]
        worst_pnl_pts = pos_pnl[0] / max(usd_per_pt, 1e-9)
        for i in range(1, n_open):
            if pos_open_ts[i] > last_entry_ts:
                last_entry_ts = pos_open_ts[i]
            lp = pos_pnl[i] / max(usd_per_pt, 1e-9)
            if lp < worst_pnl_pts:
                worst_pnl_pts = lp
        scale_ok = (
            (now_ts - last_entry_ts) >= min_scale_gap_sec
            and worst_pnl_pts >= (-anti_martingale_atr_mult * atr_m1_f)
        )

    entry_cost_est = (spread_px + slip_entry_fixed) * usd_per_pt + commission_per_leg

    # Action 1: BUY +0.01
    if n_open < max_legs and side_dir >= 0 and cd_ok and (now_ts >= sl_cd_buy_until) and spr_ok and dd_ok and scale_ok:
        if mtf_signed > -mtf_hard_block:
            req_m = _calc_margin_req(ask_px, lot_unit, contract_size, leverage)
            if free_margin >= (req_m + entry_cost_est):
                out_mask[1] = True

    # Action 2: SELL +0.01
    if n_open < max_legs and side_dir <= 0 and cd_ok and (now_ts >= sl_cd_sell_until) and spr_ok and dd_ok and scale_ok:
        if mtf_signed < mtf_hard_block:
            req_m = _calc_margin_req(bid_px, lot_unit, contract_size, leverage)
            if free_margin >= (req_m + entry_cost_est):
                out_mask[2] = True

    if n_open >= 1:
        out_mask[3] = True  # CLOSE_ALL
        be_trig = max(be_trigger_min_pts, be_trigger_atr_mult * atr_m1_f)
        for i in range(n_open):
            if not pos_be_locked[i]:
                leg_pts = pos_pnl[i] / max(usd_per_pt, 1e-9)
                if leg_pts >= be_trig:
                    out_mask[4] = True  # LOCK_BE_SL (anti-aliased)
                    break

    if n_open >= 2:
        out_mask[5] = True  # CUT_WORST (anti-aliased)


@nb.njit(cache=True)
def _build_obs_nb(
    market_row: np.ndarray,
    now_ts: float,
    bid_px: float,
    ask_px: float,
    atr_m1_f: float,
    mtf_signed: float,
    n_open: int,
    pos_side: np.ndarray,
    pos_sl: np.ndarray,
    pos_be_locked: np.ndarray,
    pos_open_ts: np.ndarray,
    pos_pnl: np.ndarray,
    floating_pnl: float,
    basket_realized: float,
    basket_mfe_usd: float,
    ep_dd: float,
    cooldown_until: float,
    sl_cd_buy_until: float,
    sl_cd_sell_until: float,
    max_legs: int,
    usd_per_pt: float,
    dd_kill_usd: float,
    cooldown_sec: float,
    out_obs: np.ndarray,
) -> None:
    # Stream A + B [0..40]
    for i in range(MARKET_FEAT_DIM):
        out_obs[i] = _clip_f(float(market_row[i]), -10.0, 10.0)

    side_dir = float(pos_side[0]) if n_open > 0 else 0.0
    n_legs_frac = float(n_open) / max(float(max_legs), 1.0)

    n_be = 0
    best_pts = 0.0
    worst_pts = 0.0
    min_sl_dist_atr = 6.0
    oldest_age_s = 0.0

    if n_open > 0:
        best_pts = -1e18
        worst_pts = 1e18
        min_sl_dist_atr = 1e18
        oldest_open = pos_open_ts[0]
        for i in range(n_open):
            if pos_be_locked[i]:
                n_be += 1
            lp = pos_pnl[i] / max(usd_per_pt, 1e-9)
            if lp > best_pts:
                best_pts = lp
            if lp < worst_pts:
                worst_pts = lp
            d_sl = (bid_px - pos_sl[i]) if pos_side[i] == 1 else (pos_sl[i] - ask_px)
            d_sl_atr = max(0.0, d_sl) / atr_m1_f
            if d_sl_atr < min_sl_dist_atr:
                min_sl_dist_atr = d_sl_atr
            if pos_open_ts[i] < oldest_open:
                oldest_open = pos_open_ts[i]
        oldest_age_s = max(0.0, now_ts - oldest_open)
        be_locked_frac = float(n_be) / float(n_open)
        denom_atr = max(float(n_open) * atr_m1_f, atr_m1_f)
        net_upnl_pts = floating_pnl / max(usd_per_pt, 1e-9)
        net_upnl_atr = _clip_f(net_upnl_pts / denom_atr, -6.0, 6.0)
        best_upnl_atr = _clip_f(best_pts / atr_m1_f, -6.0, 6.0)
        worst_upnl_atr = _clip_f(worst_pts / atr_m1_f, -6.0, 6.0)
        mfe_atr = _clip_f((basket_mfe_usd / max(usd_per_pt, 1e-9)) / denom_atr, 0.0, 8.0)
        basket_pnl = basket_realized + floating_pnl
        if basket_mfe_usd >= 0.25:
            gb_frac = _clip_f((basket_mfe_usd - max(0.0, basket_pnl)) / basket_mfe_usd, 0.0, 1.0)
        else:
            gb_frac = 0.0
        min_sl_dist_atr = _clip_f(min_sl_dist_atr, 0.0, 6.0)
        time_norm = min(2.0, np.log1p(oldest_age_s) / np.log1p(1800.0))
    else:
        be_locked_frac = 0.0
        net_upnl_atr = 0.0
        best_upnl_atr = 0.0
        worst_upnl_atr = 0.0
        mfe_atr = 0.0
        gb_frac = 0.0
        min_sl_dist_atr = 6.0
        time_norm = 0.0

    cd_rem = max(0.0, cooldown_until - now_ts)
    cd_norm = _clip_f(cd_rem / max(cooldown_sec, 1.0), 0.0, 1.0)

    buy_cd_on = now_ts < sl_cd_buy_until
    sell_cd_on = now_ts < sl_cd_sell_until
    if buy_cd_on and not sell_cd_on:
        last_sl_signed = 1.0
    elif sell_cd_on and not buy_cd_on:
        last_sl_signed = -1.0
    else:
        last_sl_signed = 0.0

    rem_dd_budget = _clip_f(1.0 - ep_dd / max(dd_kill_usd, 1e-6), 0.0, 1.0)
    pos_mtf_align = _clip_f(side_dir * mtf_signed, -1.0, 1.0)

    out_obs[41] = _clip_f(side_dir, -1.0, 1.0)
    out_obs[42] = _clip_f(n_legs_frac, 0.0, 1.0)
    out_obs[43] = _clip_f(be_locked_frac, 0.0, 1.0)
    out_obs[44] = net_upnl_atr
    out_obs[45] = best_upnl_atr
    out_obs[46] = worst_upnl_atr
    out_obs[47] = mfe_atr
    out_obs[48] = gb_frac
    out_obs[49] = min_sl_dist_atr
    out_obs[50] = time_norm
    out_obs[51] = cd_norm
    out_obs[52] = last_sl_signed
    out_obs[53] = rem_dd_budget
    out_obs[54] = pos_mtf_align


@nb.njit(cache=True)
def _check_sl_and_stopout_nb(
    sub_idx: int,
    open_bid: float,
    open_ask: float,
    ts_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    bid_arr: np.ndarray,
    ask_arr: np.ndarray,
    low_bid_arr: np.ndarray,
    high_ask_arr: np.ndarray,
    extra_spread_usd: float,
    slip_sl_fixed: float,
    slip_range_frac: float,
    extra_sl_slip_pts: float,
    usd_per_pt: float,
    lot_unit: float,
    contract_size: float,
    leverage: float,
    stop_out_level: float,
    commission_per_leg: float,
    cooldown_sec: float,
    sl_dir_cooldown_sec: float,
    n_open: int,
    pos_side: np.ndarray,
    pos_entry: np.ndarray,
    pos_sl: np.ndarray,
    pos_sl_active: np.ndarray,
    pos_be_locked: np.ndarray,
    pos_open_ts: np.ndarray,
    pos_pnl: np.ndarray,
    balance: float,
    realized_pnl: float,
    basket_realized: float,
    cooldown_until: float,
    sl_cd_buy_until: float,
    sl_cd_sell_until: float,
) -> Tuple[int, float, float, float, float, float, float, float, int, int, int, float]:
    """
    Check active SL / BE-SL (with gap-through + adverse SL slippage) and MT5 margin stop-out.
    Returns updated scalars plus `(closed_cnt, be_sl_hits, sl_hits, closed_pnl_sum)`.
    """
    t_now = ts_arr[sub_idx]
    half_ex = 0.5 * extra_spread_usd
    bid_k = bid_arr[sub_idx] - half_ex
    ask_k = ask_arr[sub_idx] + half_ex
    low_b = low_bid_arr[sub_idx] - half_ex
    high_a = high_ask_arr[sub_idx] + half_ex
    rng_k = max(0.0, high_arr[sub_idx] - low_arr[sub_idx])
    slip_sl = slip_sl_fixed + slip_range_frac * rng_k + extra_sl_slip_pts

    closed_cnt = 0
    be_hits = 0
    sl_hits = 0
    closed_pnl_sum = 0.0

    # 1. Active SL / BE-SL checks
    i = 0
    while i < n_open:
        if not pos_sl_active[i]:
            i += 1
            continue
        side_i = pos_side[i]
        sl_i = pos_sl[i]
        hit = False
        exit_px = 0.0
        if side_i == 1:
            if open_bid <= sl_i:
                hit = True
                exit_px = open_bid - slip_sl
            elif low_b <= sl_i:
                hit = True
                exit_px = sl_i - slip_sl
        else:
            if open_ask >= sl_i:
                hit = True
                exit_px = open_ask + slip_sl
            elif high_a >= sl_i:
                hit = True
                exit_px = sl_i + slip_sl

        if hit:
            pnl = ((exit_px - pos_entry[i]) if side_i == 1 else (pos_entry[i] - exit_px)) * usd_per_pt - commission_per_leg
            balance += pnl
            realized_pnl += pnl
            basket_realized += pnl
            closed_pnl_sum += pnl
            closed_cnt += 1
            if pos_be_locked[i]:
                be_hits += 1
            else:
                sl_hits += 1
            # Universal cooldown on ANY close (fixes 07:43-07:47 BE-SL bug!)
            if t_now + cooldown_sec > cooldown_until:
                cooldown_until = t_now + cooldown_sec
            # Directional post-SL cooldown ONLY on losing broker SL (pnl < 0)
            if pnl < 0.0:
                if side_i == 1 and (t_now + sl_dir_cooldown_sec > sl_cd_buy_until):
                    sl_cd_buy_until = t_now + sl_dir_cooldown_sec
                elif side_i == -1 and (t_now + sl_dir_cooldown_sec > sl_cd_sell_until):
                    sl_cd_sell_until = t_now + sl_dir_cooldown_sec
            n_open = _remove_leg(
                i, n_open, pos_side, pos_entry, pos_sl, pos_sl_active,
                pos_be_locked, pos_open_ts, pos_pnl,
            )
        else:
            i += 1

    # 2. MT5 Margin Stop-Out (close worst leg first while margin_level < stop_out_level)
    while n_open > 0:
        fl = _sort_legs_by_pnl(
            n_open, pos_side, pos_entry, pos_sl, pos_sl_active,
            pos_be_locked, pos_open_ts, pos_pnl, bid_k, ask_k, usd_per_pt,
        )
        eq = balance + fl
        used_m = _total_margin(n_open, pos_entry, lot_unit, contract_size, leverage)
        if used_m <= 1e-12 or (eq / used_m) >= stop_out_level:
            break
        # Close slot 0 (most unprofitable leg)
        side_0 = pos_side[0]
        exit_0 = (bid_k - slip_sl) if side_0 == 1 else (ask_k + slip_sl)
        pnl = ((exit_0 - pos_entry[0]) if side_0 == 1 else (pos_entry[0] - exit_0)) * usd_per_pt - commission_per_leg
        balance += pnl
        realized_pnl += pnl
        basket_realized += pnl
        closed_pnl_sum += pnl
        closed_cnt += 1
        sl_hits += 1
        if t_now + cooldown_sec > cooldown_until:
            cooldown_until = t_now + cooldown_sec
        if pnl < 0.0:
            if side_0 == 1 and (t_now + sl_dir_cooldown_sec > sl_cd_buy_until):
                sl_cd_buy_until = t_now + sl_dir_cooldown_sec
            elif side_0 == -1 and (t_now + sl_dir_cooldown_sec > sl_cd_sell_until):
                sl_cd_sell_until = t_now + sl_dir_cooldown_sec
        n_open = _remove_leg(
            0, n_open, pos_side, pos_entry, pos_sl, pos_sl_active,
            pos_be_locked, pos_open_ts, pos_pnl,
        )

    return (
        n_open, balance, realized_pnl, basket_realized,
        cooldown_until, sl_cd_buy_until, sl_cd_sell_until,
        closed_cnt, be_hits, sl_hits, closed_pnl_sum,
    )


@nb.njit(cache=True)
def _step_one_env_nb(
    action: int,
    idx_cur: int,
    end_idx: int,
    step_count: int,
    max_steps: int,
    # Segment arrays
    ts_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    bid_arr: np.ndarray,
    ask_arr: np.ndarray,
    low_bid_arr: np.ndarray,
    high_ask_arr: np.ndarray,
    spread_arr: np.ndarray,
    atr_m1_f_arr: np.ndarray,
    mtf_signed_arr: np.ndarray,
    market_feats: np.ndarray,
    # Config scalars
    step_sec: int,
    max_gap_subtick_sec: float,
    max_legs: int,
    lot_unit: float,
    contract_size: float,
    usd_per_pt: float,
    initial_equity: float,
    leverage: float,
    stop_out_level: float,
    dd_kill_usd: float,
    slip_entry_fixed: float,
    slip_sl_fixed: float,
    slip_range_frac: float,
    extra_spread_usd: float,
    extra_sl_slip_pts: float,
    commission_per_leg: float,
    emergency_sl_min_pts: float,
    emergency_sl_atr_mult: float,
    be_trigger_min_pts: float,
    be_trigger_atr_mult: float,
    be_buffer_pts: float,
    min_stop_dist_pts: float,
    cooldown_sec: float,
    sl_dir_cooldown_sec: float,
    mtf_hard_block: float,
    max_spread_pts: float,
    dd_budget_floor: float,
    min_scale_gap_sec: float,
    anti_martingale_atr_mult: float,
    eod_close_on_truncation: bool,
    reward_equity_unit: float,
    # Mutable per-env state
    n_open: int,
    pos_side: np.ndarray,
    pos_entry: np.ndarray,
    pos_sl: np.ndarray,
    pos_sl_active: np.ndarray,
    pos_be_locked: np.ndarray,
    pos_open_ts: np.ndarray,
    pos_pnl: np.ndarray,
    balance: float,
    realized_pnl: float,
    floating_pnl: float,
    peak_equity: float,
    ep_dd: float,
    basket_realized: float,
    basket_mfe_usd: float,
    prev_gb_usd: float,
    cooldown_until: float,
    sl_cd_buy_until: float,
    sl_cd_sell_until: float,
    trades_opened: int,
    trades_closed: int,
    # Outputs
    out_obs: np.ndarray,
    out_mask: np.ndarray,
    out_metrics: np.ndarray,
) -> Tuple[
    int, int, int, float, float, float, float, float,
    float, float, float, float, float, float, int, int,
    float, bool, bool,
]:
    """
    Execute one full causal environment step (`idx_cur -> idx_next`) in pure float64.

    `out_metrics` (len 14):
      0: prev_equity, 1: new_equity, 2: prev_dd, 3: new_dd,
      4: delta_qty, 5: is_add (0/1), 6: n_unprotected,
      7: prev_gb_usd, 8: curr_gb_usd, 9: basket_mfe_usd,
      10: closed_pnl_step, 11: closed_cnt_step, 12: be_sl_hits, 13: sl_hits
    Plus `be_rejected` stored at `out_metrics[14]` (len 15).
    """
    half_ex = 0.5 * extra_spread_usd
    prev_equity = balance + floating_pnl
    prev_dd = ep_dd
    prev_n_open = n_open
    prev_gb = prev_gb_usd

    idx_next = idx_cur + step_sec
    if idx_next > end_idx - 1:
        idx_next = end_idx - 1

    dt_total = ts_arr[idx_next] - ts_arr[idx_cur]
    has_subtick = (dt_total <= max_gap_subtick_sec) and (idx_cur + 1 < idx_next)

    closed_cnt_step = 0
    be_hits_step = 0
    sl_hits_step = 0
    be_rejected_step = 0
    closed_pnl_step = 0.0
    is_add = 0.0
    opened_step = 0

    open_bid_cur = bid_arr[idx_cur] - half_ex
    open_ask_cur = ask_arr[idx_cur] + half_ex

    if not has_subtick:
        # Gap (dt > 10s) or step_sec == 1: jump directly to idx_next (zero phantom sub-ticks)
        for i in range(n_open):
            pos_sl_active[i] = True
        (
            n_open, balance, realized_pnl, basket_realized,
            cooldown_until, sl_cd_buy_until, sl_cd_sell_until,
            c1, b1, s1, cp1,
        ) = _check_sl_and_stopout_nb(
            idx_next, open_bid_cur, open_ask_cur,
            ts_arr, high_arr, low_arr, bid_arr, ask_arr, low_bid_arr, high_ask_arr,
            extra_spread_usd, slip_sl_fixed, slip_range_frac, extra_sl_slip_pts,
            usd_per_pt, lot_unit, contract_size, leverage, stop_out_level,
            commission_per_leg, cooldown_sec, sl_dir_cooldown_sec,
            n_open, pos_side, pos_entry, pos_sl, pos_sl_active, pos_be_locked,
            pos_open_ts, pos_pnl, balance, realized_pnl, basket_realized,
            cooldown_until, sl_cd_buy_until, sl_cd_sell_until,
        )
        closed_cnt_step += c1
        be_hits_step += b1
        sl_hits_step += s1
        closed_pnl_step += cp1

        # Execute action directly at idx_next when step_sec == 1 (only if non-gap)
        if dt_total <= max_gap_subtick_sec and action != ACTION_HOLD:
            exec_i = idx_next
            t_ex = ts_arr[exec_i]
            bid_e = bid_arr[exec_i] - half_ex
            ask_e = ask_arr[exec_i] + half_ex
            spr_e = ask_e - bid_e
            rng_e = max(0.0, high_arr[exec_i] - low_arr[exec_i])
            slip_e = slip_entry_fixed + slip_range_frac * rng_e
            atr_cur = atr_m1_f_arr[idx_cur]
            mtf_cur = mtf_signed_arr[idx_cur]
            fl_e = _sort_legs_by_pnl(
                n_open, pos_side, pos_entry, pos_sl, pos_sl_active,
                pos_be_locked, pos_open_ts, pos_pnl, bid_e, ask_e, usd_per_pt,
            )
            tmp_m = np.zeros(N_ACTIONS, dtype=np.bool_)
            _compute_mask_nb(
                t_ex, bid_e, ask_e, spr_e, atr_cur, mtf_cur,
                n_open, pos_side, pos_entry, pos_be_locked, pos_open_ts, pos_pnl,
                balance, fl_e, ep_dd, cooldown_until, sl_cd_buy_until, sl_cd_sell_until,
                max_legs, lot_unit, contract_size, usd_per_pt, leverage, dd_kill_usd,
                be_trigger_min_pts, be_trigger_atr_mult, mtf_hard_block, max_spread_pts,
                dd_budget_floor, min_scale_gap_sec, anti_martingale_atr_mult,
                slip_entry_fixed, commission_per_leg, tmp_m,
            )
            if action == ACTION_CLOSE_ALL and n_open > 0:
                while n_open > 0:
                    sd = pos_side[0]
                    ex_px = (bid_e - slip_e) if sd == 1 else (ask_e + slip_e)
                    pnl = ((ex_px - pos_entry[0]) if sd == 1 else (pos_entry[0] - ex_px)) * usd_per_pt - commission_per_leg
                    balance += pnl; realized_pnl += pnl; basket_realized += pnl
                    closed_pnl_step += pnl; closed_cnt_step += 1
                    n_open = _remove_leg(0, n_open, pos_side, pos_entry, pos_sl, pos_sl_active, pos_be_locked, pos_open_ts, pos_pnl)
                if t_ex + cooldown_sec > cooldown_until:
                    cooldown_until = t_ex + cooldown_sec
            elif action == ACTION_CUT_WORST and n_open >= 2:
                sd = pos_side[0]
                ex_px = (bid_e - slip_e) if sd == 1 else (ask_e + slip_e)
                pnl = ((ex_px - pos_entry[0]) if sd == 1 else (pos_entry[0] - ex_px)) * usd_per_pt - commission_per_leg
                balance += pnl; realized_pnl += pnl; basket_realized += pnl
                closed_pnl_step += pnl; closed_cnt_step += 1
                n_open = _remove_leg(0, n_open, pos_side, pos_entry, pos_sl, pos_sl_active, pos_be_locked, pos_open_ts, pos_pnl)
                if t_ex + cooldown_sec > cooldown_until:
                    cooldown_until = t_ex + cooldown_sec
            elif action == ACTION_LOCK_BE_SL and n_open > 0:
                be_trig = max(be_trigger_min_pts, be_trigger_atr_mult * atr_cur)
                for i in range(n_open):
                    if not pos_be_locked[i]:
                        # Match live MT5: check trigger at decision time t, validate INVALID_STOPS at broker arrival t+1
                        dec_pts = _calc_leg_pnl_usd(pos_side[i], pos_entry[i], open_bid_cur, open_ask_cur, usd_per_pt) / max(usd_per_pt, 1e-9)
                        if dec_pts >= be_trig:
                            if pos_side[i] == 1:
                                nsl = pos_entry[i] + be_buffer_pts
                                if nsl < (bid_e - min_stop_dist_pts) and nsl > pos_sl[i]:
                                    pos_sl[i] = nsl; pos_be_locked[i] = True
                                else:
                                    be_rejected_step += 1
                            else:
                                nsl = pos_entry[i] - be_buffer_pts
                                if nsl > (ask_e + min_stop_dist_pts) and nsl < pos_sl[i]:
                                    pos_sl[i] = nsl; pos_be_locked[i] = True
                                else:
                                    be_rejected_step += 1
            elif (action == ACTION_BUY and tmp_m[1]) or (action == ACTION_SELL and tmp_m[2]):
                sd = 1 if action == ACTION_BUY else -1
                if n_open > 0:
                    is_add = 1.0
                fill_px = (ask_e + slip_e) if sd == 1 else (bid_e - slip_e)
                em_dist = max(emergency_sl_min_pts, emergency_sl_atr_mult * atr_cur)
                em_sl = (fill_px - em_dist) if sd == 1 else (fill_px + em_dist)
                balance -= commission_per_leg
                realized_pnl -= commission_per_leg
                basket_realized -= commission_per_leg
                pos_side[n_open] = sd
                pos_entry[n_open] = fill_px
                pos_sl[n_open] = em_sl
                pos_sl_active[n_open] = False  # active from next tick
                pos_be_locked[n_open] = False
                pos_open_ts[n_open] = t_ex
                pos_pnl[n_open] = 0.0
                n_open += 1
                opened_step += 1
    else:
        # Standard 2-sub-tick causal execution (step_sec >= 2, no gap)
        idx_mid = idx_cur + 1
        # SUB-TICK 1 (t -> t+1): Check already-active SLs & stop-out FIRST
        (
            n_open, balance, realized_pnl, basket_realized,
            cooldown_until, sl_cd_buy_until, sl_cd_sell_until,
            c1, b1, s1, cp1,
        ) = _check_sl_and_stopout_nb(
            idx_mid, open_bid_cur, open_ask_cur,
            ts_arr, high_arr, low_arr, bid_arr, ask_arr, low_bid_arr, high_ask_arr,
            extra_spread_usd, slip_sl_fixed, slip_range_frac, extra_sl_slip_pts,
            usd_per_pt, lot_unit, contract_size, leverage, stop_out_level,
            commission_per_leg, cooldown_sec, sl_dir_cooldown_sec,
            n_open, pos_side, pos_entry, pos_sl, pos_sl_active, pos_be_locked,
            pos_open_ts, pos_pnl, balance, realized_pnl, basket_realized,
            cooldown_until, sl_cd_buy_until, sl_cd_sell_until,
        )
        closed_cnt_step += c1
        be_hits_step += b1
        sl_hits_step += s1
        closed_pnl_step += cp1

        # Execute delayed action chosen at t (`idx_cur`) at `idx_mid` (t+1)
        t_mid = ts_arr[idx_mid]
        bid_m = bid_arr[idx_mid] - half_ex
        ask_m = ask_arr[idx_mid] + half_ex
        spr_m = ask_m - bid_m
        rng_m = max(0.0, high_arr[idx_mid] - low_arr[idx_mid])
        slip_e = slip_entry_fixed + slip_range_frac * rng_m
        atr_cur = atr_m1_f_arr[idx_cur]
        mtf_cur = mtf_signed_arr[idx_cur]

        fl_m = _sort_legs_by_pnl(
            n_open, pos_side, pos_entry, pos_sl, pos_sl_active,
            pos_be_locked, pos_open_ts, pos_pnl, bid_m, ask_m, usd_per_pt,
        )

        if action == ACTION_CLOSE_ALL and n_open > 0:
            while n_open > 0:
                sd = pos_side[0]
                ex_px = (bid_m - slip_e) if sd == 1 else (ask_m + slip_e)
                pnl = ((ex_px - pos_entry[0]) if sd == 1 else (pos_entry[0] - ex_px)) * usd_per_pt - commission_per_leg
                balance += pnl; realized_pnl += pnl; basket_realized += pnl
                closed_pnl_step += pnl; closed_cnt_step += 1
                n_open = _remove_leg(0, n_open, pos_side, pos_entry, pos_sl, pos_sl_active, pos_be_locked, pos_open_ts, pos_pnl)
            if t_mid + cooldown_sec > cooldown_until:
                cooldown_until = t_mid + cooldown_sec

        elif action == ACTION_CUT_WORST and n_open >= 2:
            sd = pos_side[0]
            ex_px = (bid_m - slip_e) if sd == 1 else (ask_m + slip_e)
            pnl = ((ex_px - pos_entry[0]) if sd == 1 else (pos_entry[0] - ex_px)) * usd_per_pt - commission_per_leg
            balance += pnl; realized_pnl += pnl; basket_realized += pnl
            closed_pnl_step += pnl; closed_cnt_step += 1
            n_open = _remove_leg(0, n_open, pos_side, pos_entry, pos_sl, pos_sl_active, pos_be_locked, pos_open_ts, pos_pnl)
            if t_mid + cooldown_sec > cooldown_until:
                cooldown_until = t_mid + cooldown_sec

        elif action == ACTION_LOCK_BE_SL and n_open > 0:
            be_trig = max(be_trigger_min_pts, be_trigger_atr_mult * atr_cur)
            for i in range(n_open):
                if not pos_be_locked[i]:
                    # Match live MT5: check trigger at decision time t, validate INVALID_STOPS at broker arrival t+1
                    dec_pts = _calc_leg_pnl_usd(pos_side[i], pos_entry[i], open_bid_cur, open_ask_cur, usd_per_pt) / max(usd_per_pt, 1e-9)
                    if dec_pts >= be_trig:
                        if pos_side[i] == 1:
                            nsl = pos_entry[i] + be_buffer_pts
                            if nsl < (bid_m - min_stop_dist_pts) and nsl > pos_sl[i]:
                                pos_sl[i] = nsl
                                pos_be_locked[i] = True
                            else:
                                be_rejected_step += 1
                        else:
                            nsl = pos_entry[i] - be_buffer_pts
                            if nsl > (ask_m + min_stop_dist_pts) and nsl < pos_sl[i]:
                                pos_sl[i] = nsl
                                pos_be_locked[i] = True
                            else:
                                be_rejected_step += 1

        elif action == ACTION_BUY or action == ACTION_SELL:
            # Verify safety & margin still hold at fill time t+1
            side_req = 1 if action == ACTION_BUY else -1
            side_cur = pos_side[0] if n_open > 0 else 0
            cd_ok = t_mid >= cooldown_until
            dir_cd_ok = (t_mid >= sl_cd_buy_until) if side_req == 1 else (t_mid >= sl_cd_sell_until)
            mtf_ok = (mtf_cur > -mtf_hard_block) if side_req == 1 else (mtf_cur < mtf_hard_block)
            rem_dd_b = _clip_f(1.0 - ep_dd / max(dd_kill_usd, 1e-6), 0.0, 1.0)
            dd_ok = rem_dd_b > dd_budget_floor
            scale_ok = True
            if n_open >= 1:
                last_e_ts = pos_open_ts[0]
                worst_p_pts = pos_pnl[0] / max(usd_per_pt, 1e-9)
                for i in range(1, n_open):
                    if pos_open_ts[i] > last_e_ts:
                        last_e_ts = pos_open_ts[i]
                    lp = pos_pnl[i] / max(usd_per_pt, 1e-9)
                    if lp < worst_p_pts:
                        worst_p_pts = lp
                scale_ok = (
                    (t_mid - last_e_ts) >= min_scale_gap_sec
                    and worst_p_pts >= (-anti_martingale_atr_mult * atr_cur)
                )
            eq_m = balance + fl_m
            used_m = _total_margin(n_open, pos_entry, lot_unit, contract_size, leverage)
            req_m = _calc_margin_req(ask_m if side_req == 1 else bid_m, lot_unit, contract_size, leverage)
            ent_cost = (spr_m + slip_entry_fixed) * usd_per_pt + commission_per_leg
            if (
                n_open < max_legs
                and (side_cur == 0 or side_cur == side_req)
                and cd_ok
                and dir_cd_ok
                and mtf_ok
                and dd_ok
                and scale_ok
                and spr_m <= max_spread_pts
                and (eq_m - used_m) >= (req_m + ent_cost)
            ):
                if n_open > 0:
                    is_add = 1.0
                fill_px = (ask_m + slip_e) if side_req == 1 else (bid_m - slip_e)
                em_dist = max(emergency_sl_min_pts, emergency_sl_atr_mult * atr_cur)
                em_sl = (fill_px - em_dist) if side_req == 1 else (fill_px + em_dist)
                balance -= commission_per_leg
                realized_pnl -= commission_per_leg
                basket_realized -= commission_per_leg
                pos_side[n_open] = side_req
                pos_entry[n_open] = fill_px
                pos_sl[n_open] = em_sl
                pos_sl_active[n_open] = False  # async MODIFY_POS_SL -> active in Sub-tick 2
                pos_be_locked[n_open] = False
                pos_open_ts[n_open] = t_mid
                pos_pnl[n_open] = 0.0
                n_open += 1
                opened_step += 1

        # Activate emergency SL for all legs entering Sub-tick 2 (t+1 -> t+2)
        for i in range(n_open):
            pos_sl_active[i] = True

        # SUB-TICK 2 (t+1 -> t+2): Check ALL active SLs & MT5 stop-out
        (
            n_open, balance, realized_pnl, basket_realized,
            cooldown_until, sl_cd_buy_until, sl_cd_sell_until,
            c2, b2, s2, cp2,
        ) = _check_sl_and_stopout_nb(
            idx_next, bid_m, ask_m,
            ts_arr, high_arr, low_arr, bid_arr, ask_arr, low_bid_arr, high_ask_arr,
            extra_spread_usd, slip_sl_fixed, slip_range_frac, extra_sl_slip_pts,
            usd_per_pt, lot_unit, contract_size, leverage, stop_out_level,
            commission_per_leg, cooldown_sec, sl_dir_cooldown_sec,
            n_open, pos_side, pos_entry, pos_sl, pos_sl_active, pos_be_locked,
            pos_open_ts, pos_pnl, balance, realized_pnl, basket_realized,
            cooldown_until, sl_cd_buy_until, sl_cd_sell_until,
        )
        closed_cnt_step += c2
        be_hits_step += b2
        sl_hits_step += s2
        closed_pnl_step += cp2

    # Settle at idx_next in float64
    t_next = ts_arr[idx_next]
    bid_n = bid_arr[idx_next] - half_ex
    ask_n = ask_arr[idx_next] + half_ex
    spr_n = ask_n - bid_n
    atr_n = atr_m1_f_arr[idx_next]
    mtf_n = mtf_signed_arr[idx_next]

    floating_pnl = _sort_legs_by_pnl(
        n_open, pos_side, pos_entry, pos_sl, pos_sl_active,
        pos_be_locked, pos_open_ts, pos_pnl, bid_n, ask_n, usd_per_pt,
    )
    trades_opened += opened_step
    trades_closed += closed_cnt_step

    if n_open == 0:
        if prev_n_open > 0:
            # Basket closed on this step: preserve terminal giveback BEFORE flat reset!
            final_basket_pnl = basket_realized
            step_mfe_usd = basket_mfe_usd if basket_mfe_usd >= final_basket_pnl else final_basket_pnl
            if step_mfe_usd < 0.0:
                step_mfe_usd = 0.0
            fb_pos = final_basket_pnl if final_basket_pnl > 0.0 else 0.0
            step_curr_gb = step_mfe_usd - fb_pos
            if step_curr_gb < 0.0:
                step_curr_gb = 0.0
        else:
            step_mfe_usd = 0.0
            step_curr_gb = 0.0
        basket_realized = 0.0
        basket_mfe_usd = 0.0
        curr_gb = 0.0
    else:
        basket_pnl = basket_realized + floating_pnl
        if basket_pnl > basket_mfe_usd:
            basket_mfe_usd = basket_pnl
        step_mfe_usd = basket_mfe_usd
        bp_pos = basket_pnl if basket_pnl > 0.0 else 0.0
        curr_gb = basket_mfe_usd - bp_pos
        if curr_gb < 0.0:
            curr_gb = 0.0
        step_curr_gb = curr_gb

    new_equity = balance + floating_pnl
    if new_equity > peak_equity:
        peak_equity = new_equity
    cur_dd = peak_equity - new_equity
    if cur_dd > ep_dd:
        ep_dd = cur_dd

    step_count += 1
    terminated = False
    truncated = False

    if ep_dd >= dd_kill_usd or new_equity <= 0.0:
        terminated = True
        # Force-close open legs at market on kill-switch / bankruptcy
        if n_open > 0:
            rng_n = max(0.0, high_arr[idx_next] - low_arr[idx_next])
            slip_k = slip_entry_fixed + slip_range_frac * rng_n
            while n_open > 0:
                sd = pos_side[0]
                ex_px = (bid_n - slip_k) if sd == 1 else (ask_n + slip_k)
                pnl = ((ex_px - pos_entry[0]) if sd == 1 else (pos_entry[0] - ex_px)) * usd_per_pt - commission_per_leg
                balance += pnl; realized_pnl += pnl; basket_realized += pnl
                closed_pnl_step += pnl; closed_cnt_step += 1; trades_closed += 1
                n_open = _remove_leg(0, n_open, pos_side, pos_entry, pos_sl, pos_sl_active, pos_be_locked, pos_open_ts, pos_pnl)
            floating_pnl = 0.0
            final_basket_pnl = basket_realized
            step_mfe_usd = basket_mfe_usd if basket_mfe_usd >= final_basket_pnl else final_basket_pnl
            if step_mfe_usd < 0.0:
                step_mfe_usd = 0.0
            fb_pos = final_basket_pnl if final_basket_pnl > 0.0 else 0.0
            step_curr_gb = step_mfe_usd - fb_pos
            if step_curr_gb < 0.0:
                step_curr_gb = 0.0
            basket_realized = 0.0
            basket_mfe_usd = 0.0
            curr_gb = 0.0
            new_equity = balance
            if peak_equity - new_equity > ep_dd:
                ep_dd = peak_equity - new_equity
    elif step_count >= max_steps or idx_next >= end_idx - 1:
        truncated = True
        if eod_close_on_truncation and n_open > 0:
            rng_n = max(0.0, high_arr[idx_next] - low_arr[idx_next])
            slip_k = slip_entry_fixed + slip_range_frac * rng_n
            while n_open > 0:
                sd = pos_side[0]
                ex_px = (bid_n - slip_k) if sd == 1 else (ask_n + slip_k)
                pnl = ((ex_px - pos_entry[0]) if sd == 1 else (pos_entry[0] - ex_px)) * usd_per_pt - commission_per_leg
                balance += pnl; realized_pnl += pnl; basket_realized += pnl
                closed_pnl_step += pnl; closed_cnt_step += 1; trades_closed += 1
                n_open = _remove_leg(0, n_open, pos_side, pos_entry, pos_sl, pos_sl_active, pos_be_locked, pos_open_ts, pos_pnl)
            floating_pnl = 0.0
            final_basket_pnl = basket_realized
            step_mfe_usd = basket_mfe_usd if basket_mfe_usd >= final_basket_pnl else final_basket_pnl
            if step_mfe_usd < 0.0:
                step_mfe_usd = 0.0
            fb_pos = final_basket_pnl if final_basket_pnl > 0.0 else 0.0
            step_curr_gb = step_mfe_usd - fb_pos
            if step_curr_gb < 0.0:
                step_curr_gb = 0.0
            basket_realized = 0.0
            basket_mfe_usd = 0.0
            curr_gb = 0.0
            new_equity = balance
            if peak_equity - new_equity > ep_dd:
                ep_dd = peak_equity - new_equity

    n_unprotected = 0
    for i in range(n_open):
        if not pos_be_locked[i]:
            n_unprotected += 1

    # Default clean base reward = net-of-cost executable MTM equity delta / reward_equity_unit
    # (CARD-03 `rewards_and_masks.py` composes full R0/R1/R2 terms from `out_metrics`)
    base_reward = (new_equity - prev_equity) / max(reward_equity_unit, 1e-6)

    out_metrics[0] = prev_equity
    out_metrics[1] = new_equity
    out_metrics[2] = prev_dd
    out_metrics[3] = ep_dd
    out_metrics[4] = float(abs(n_open - prev_n_open))
    out_metrics[5] = is_add
    out_metrics[6] = float(n_unprotected)
    out_metrics[7] = prev_gb
    out_metrics[8] = step_curr_gb
    out_metrics[9] = step_mfe_usd
    out_metrics[10] = closed_pnl_step
    out_metrics[11] = float(closed_cnt_step)
    out_metrics[12] = float(be_hits_step)
    out_metrics[13] = float(sl_hits_step)
    out_metrics[14] = float(be_rejected_step)

    _compute_mask_nb(
        t_next, bid_n, ask_n, spr_n, atr_n, mtf_n,
        n_open, pos_side, pos_entry, pos_be_locked, pos_open_ts, pos_pnl,
        balance, floating_pnl, ep_dd, cooldown_until, sl_cd_buy_until, sl_cd_sell_until,
        max_legs, lot_unit, contract_size, usd_per_pt, leverage, dd_kill_usd,
        be_trigger_min_pts, be_trigger_atr_mult, mtf_hard_block, max_spread_pts,
        dd_budget_floor, min_scale_gap_sec, anti_martingale_atr_mult,
        slip_entry_fixed, commission_per_leg, out_mask,
    )
    _build_obs_nb(
        market_feats[idx_next], t_next, bid_n, ask_n, atr_n, mtf_n,
        n_open, pos_side, pos_sl, pos_be_locked, pos_open_ts, pos_pnl,
        floating_pnl, basket_realized, basket_mfe_usd, ep_dd,
        cooldown_until, sl_cd_buy_until, sl_cd_sell_until,
        max_legs, usd_per_pt, dd_kill_usd, cooldown_sec, out_obs,
    )

    prev_gb_usd = curr_gb
    return (
        idx_next, step_count, n_open, balance, realized_pnl, floating_pnl,
        peak_equity, ep_dd, basket_realized, basket_mfe_usd, prev_gb_usd,
        cooldown_until, sl_cd_buy_until, sl_cd_sell_until,
        trades_opened, trades_closed, base_reward, terminated, truncated,
    )


@nb.njit(cache=True)
def _step_vec_single_seg_nb(
    actions: np.ndarray,
    # Segment arrays (single contiguous concatenated buffer with per-env end_idx!)
    ts_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    bid_arr: np.ndarray,
    ask_arr: np.ndarray,
    low_bid_arr: np.ndarray,
    high_ask_arr: np.ndarray,
    spread_arr: np.ndarray,
    atr_m1_f_arr: np.ndarray,
    mtf_signed_arr: np.ndarray,
    market_feats: np.ndarray,
    # Config scalars
    step_sec: int,
    max_gap_subtick_sec: float,
    max_legs: int,
    lot_unit: float,
    contract_size: float,
    usd_per_pt: float,
    initial_equity: float,
    leverage: float,
    stop_out_level: float,
    dd_kill_usd: float,
    slip_entry_fixed: float,
    slip_sl_fixed: float,
    slip_range_frac: float,
    extra_spread_usd: float,
    extra_sl_slip_pts: float,
    commission_per_leg: float,
    emergency_sl_min_pts: float,
    emergency_sl_atr_mult: float,
    be_trigger_min_pts: float,
    be_trigger_atr_mult: float,
    be_buffer_pts: float,
    min_stop_dist_pts: float,
    cooldown_sec: float,
    sl_dir_cooldown_sec: float,
    mtf_hard_block: float,
    max_spread_pts: float,
    dd_budget_floor: float,
    min_scale_gap_sec: float,
    anti_martingale_atr_mult: float,
    eod_close_on_truncation: bool,
    reward_equity_unit: float,
    # Vectorized env states
    idx_cur: np.ndarray,
    end_idx: np.ndarray,
    step_count: np.ndarray,
    max_steps: int,
    n_open: np.ndarray,
    pos_side: np.ndarray,
    pos_entry: np.ndarray,
    pos_sl: np.ndarray,
    pos_sl_active: np.ndarray,
    pos_be_locked: np.ndarray,
    pos_open_ts: np.ndarray,
    pos_pnl: np.ndarray,
    balance: np.ndarray,
    realized_pnl: np.ndarray,
    floating_pnl: np.ndarray,
    peak_equity: np.ndarray,
    ep_dd: np.ndarray,
    basket_realized: np.ndarray,
    basket_mfe_usd: np.ndarray,
    prev_gb_usd: np.ndarray,
    cooldown_until: np.ndarray,
    sl_cd_buy_until: np.ndarray,
    sl_cd_sell_until: np.ndarray,
    trades_opened: np.ndarray,
    trades_closed: np.ndarray,
    # Output buffers
    out_obs: np.ndarray,
    out_masks: np.ndarray,
    out_rewards: np.ndarray,
    out_term: np.ndarray,
    out_trunc: np.ndarray,
    out_metrics: np.ndarray,
) -> None:
    n_envs = actions.shape[0]
    for e in range(n_envs):
        (
            ni, ns, no, bal, rpl, fpl, peq, edd, br, bmfe, pgb,
            cdu, sbu, ssu, top, tcl, rew, term, trunc,
        ) = _step_one_env_nb(
            actions[e], idx_cur[e], end_idx[e], step_count[e], max_steps,
            ts_arr, high_arr, low_arr, bid_arr, ask_arr, low_bid_arr, high_ask_arr,
            spread_arr, atr_m1_f_arr, mtf_signed_arr, market_feats,
            step_sec, max_gap_subtick_sec, max_legs, lot_unit, contract_size,
            usd_per_pt, initial_equity, leverage, stop_out_level, dd_kill_usd,
            slip_entry_fixed, slip_sl_fixed, slip_range_frac, extra_spread_usd,
            extra_sl_slip_pts, commission_per_leg, emergency_sl_min_pts,
            emergency_sl_atr_mult, be_trigger_min_pts, be_trigger_atr_mult,
            be_buffer_pts, min_stop_dist_pts, cooldown_sec, sl_dir_cooldown_sec,
            mtf_hard_block, max_spread_pts, dd_budget_floor, min_scale_gap_sec,
            anti_martingale_atr_mult, eod_close_on_truncation, reward_equity_unit,
            n_open[e], pos_side[e], pos_entry[e], pos_sl[e], pos_sl_active[e],
            pos_be_locked[e], pos_open_ts[e], pos_pnl[e],
            balance[e], realized_pnl[e], floating_pnl[e], peak_equity[e], ep_dd[e],
            basket_realized[e], basket_mfe_usd[e], prev_gb_usd[e],
            cooldown_until[e], sl_cd_buy_until[e], sl_cd_sell_until[e],
            trades_opened[e], trades_closed[e],
            out_obs[e], out_masks[e], out_metrics[e],
        )
        idx_cur[e] = ni
        step_count[e] = ns
        n_open[e] = no
        balance[e] = bal
        realized_pnl[e] = rpl
        floating_pnl[e] = fpl
        peak_equity[e] = peq
        ep_dd[e] = edd
        basket_realized[e] = br
        basket_mfe_usd[e] = bmfe
        prev_gb_usd[e] = pgb
        cooldown_until[e] = cdu
        sl_cd_buy_until[e] = sbu
        sl_cd_sell_until[e] = ssu
        trades_opened[e] = top
        trades_closed[e] = tcl
        out_rewards[e] = rew
        out_term[e] = term
        out_trunc[e] = trunc


# ---------------------------------------------------------------------------
# Standard Gymnasium Environment (`BtcRlEnv`)
# ---------------------------------------------------------------------------
class BtcRlEnv(gym.Env):
    """Single-stream causal 1s-2s BTCUSD CFD/Futures Gymnasium environment."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        segments: Sequence[MarketSegment] | MarketSegment,
        cfg: Optional[EnvConfig] = None,
        reward_cfg: Optional[RewardConfig] = None,
        mask_cfg: Optional[MaskConfig] = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.segments: List[MarketSegment] = (
            [segments] if isinstance(segments, MarketSegment) else list(segments)
        )
        if not self.segments:
            raise ValueError("BtcRlEnv requires at least one MarketSegment")
        self.cfg: EnvConfig = cfg or EnvConfig()
        if mask_cfg is not None:
            mask_cfg.apply_to_env_cfg(self.cfg)
        self.reward_cfg: Optional[RewardConfig] = reward_cfg
        self._reward_fn: Optional[RewardCombination] = (
            RewardCombination(reward_cfg) if reward_cfg is not None else None
        )
        self.rng = np.random.default_rng(seed)

        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(N_ACTIONS)

        ml = int(self.cfg.max_legs)
        self._pos_side = np.zeros(ml, dtype=np.int8)
        self._pos_entry = np.zeros(ml, dtype=np.float64)
        self._pos_sl = np.zeros(ml, dtype=np.float64)
        self._pos_sl_active = np.zeros(ml, dtype=np.bool_)
        self._pos_be_locked = np.zeros(ml, dtype=np.bool_)
        self._pos_open_ts = np.zeros(ml, dtype=np.float64)
        self._pos_pnl = np.zeros(ml, dtype=np.float64)

        self._obs_buf = np.zeros(OBS_DIM, dtype=np.float32)
        self._mask_buf = np.zeros(N_ACTIONS, dtype=np.bool_)
        self._metrics_buf = np.zeros(15, dtype=np.float64)

        self._seg_idx = 0
        self._seg = self.segments[0]
        self._idx_cur = 0
        self._end_idx = 0
        self._step_count = 0
        self._max_steps = int(self.cfg.episode_steps)
        self._n_open = 0
        self._balance = float(self.cfg.initial_equity)
        self._realized_pnl = 0.0
        self._floating_pnl = 0.0
        self._peak_equity = float(self.cfg.initial_equity)
        self._ep_dd = 0.0
        self._basket_realized = 0.0
        self._basket_mfe_usd = 0.0
        self._prev_gb_usd = 0.0
        self._cooldown_until = 0.0
        self._sl_cd_buy_until = 0.0
        self._sl_cd_sell_until = 0.0
        self._trades_opened = 0
        self._trades_closed = 0

    def _clear_positions(self) -> None:
        self._n_open = 0
        self._pos_side.fill(0)
        self._pos_entry.fill(0.0)
        self._pos_sl.fill(0.0)
        self._pos_sl_active.fill(False)
        self._pos_be_locked.fill(False)
        self._pos_open_ts.fill(0.0)
        self._pos_pnl.fill(0.0)

    def _emit_obs_and_mask(self) -> Tuple[np.ndarray, np.ndarray]:
        seg = self._seg
        k = self._idx_cur
        half_ex = 0.5 * self.cfg.extra_spread_usd
        bid_k = float(seg.bid[k] - half_ex)
        ask_k = float(seg.ask[k] + half_ex)
        spr_k = ask_k - bid_k
        t_k = float(seg.ts[k])
        atr_k = float(seg.atr_m1_f[k])
        mtf_k = float(seg.mtf_signed[k])
        _compute_mask_nb(
            t_k, bid_k, ask_k, spr_k, atr_k, mtf_k,
            self._n_open, self._pos_side, self._pos_entry, self._pos_be_locked,
            self._pos_open_ts, self._pos_pnl, self._balance, self._floating_pnl,
            self._ep_dd, self._cooldown_until, self._sl_cd_buy_until, self._sl_cd_sell_until,
            self.cfg.max_legs, self.cfg.lot_unit, self.cfg.contract_size,
            self.cfg.usd_per_pt_001, self.cfg.leverage, self.cfg.dd_kill_usd,
            self.cfg.be_trigger_min_pts, self.cfg.be_trigger_atr_mult,
            self.cfg.mtf_hard_block, self.cfg.max_spread_pts,
            self.cfg.dd_budget_floor, self.cfg.min_scale_gap_sec,
            self.cfg.anti_martingale_atr_mult, self.cfg.slip_entry_fixed,
            self.cfg.commission_per_leg, self._mask_buf,
        )
        _build_obs_nb(
            seg.market_feats[k], t_k, bid_k, ask_k, atr_k, mtf_k,
            self._n_open, self._pos_side, self._pos_sl, self._pos_be_locked,
            self._pos_open_ts, self._pos_pnl, self._floating_pnl,
            self._basket_realized, self._basket_mfe_usd, self._ep_dd,
            self._cooldown_until, self._sl_cd_buy_until, self._sl_cd_sell_until,
            self.cfg.max_legs, self.cfg.usd_per_pt_001, self.cfg.dd_kill_usd,
            self.cfg.cooldown_sec, self._obs_buf,
        )
        return self._obs_buf.copy(), self._mask_buf.copy()

    def action_masks(self) -> np.ndarray:
        """SB3/MaskablePPO-compatible method implemented directly on env (no ActionMasker!)."""
        return self._mask_buf.copy()

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        opts = options or {}

        if "segment_idx" in opts:
            self._seg_idx = int(opts["segment_idx"])
        elif self.cfg.eval_mode:
            self._seg_idx = 0
        else:
            # Length-proportional segment sampling
            lens = np.array(
                [max(1, s.eval_end_idx - s.first_valid_idx) for s in self.segments],
                dtype=np.float64,
            )
            self._seg_idx = int(self.rng.choice(len(self.segments), p=lens / lens.sum()))

        self._seg = self.segments[self._seg_idx]
        seg = self._seg
        step_s = max(1, int(self.cfg.step_sec))

        if self.cfg.eval_mode:
            self._idx_cur = int(opts.get("start_idx", seg.eval_start_idx))
            self._end_idx = int(opts.get("end_idx", seg.eval_end_idx))
            self._max_steps = int(
                opts.get("max_steps", (self._end_idx - self._idx_cur) // step_s + 10)
            )
        else:
            self._end_idx = int(opts.get("end_idx", seg.eval_end_idx))
            self._max_steps = int(opts.get("max_steps", self.cfg.episode_steps))
            if "start_idx" in opts:
                self._idx_cur = int(opts["start_idx"])
            else:
                span = self._max_steps * step_s + step_s + 2
                max_start = max(seg.first_valid_idx, self._end_idx - span)
                self._idx_cur = (
                    int(self.rng.integers(seg.first_valid_idx, max_start + 1))
                    if max_start > seg.first_valid_idx
                    else seg.first_valid_idx
                )

        self._clear_positions()
        self._step_count = 0
        self._balance = float(self.cfg.initial_equity)
        self._realized_pnl = 0.0
        self._floating_pnl = 0.0
        self._peak_equity = float(self.cfg.initial_equity)
        self._ep_dd = 0.0
        self._basket_realized = 0.0
        self._basket_mfe_usd = 0.0
        self._prev_gb_usd = 0.0
        self._cooldown_until = 0.0
        self._sl_cd_buy_until = 0.0
        self._sl_cd_sell_until = 0.0
        self._trades_opened = 0
        self._trades_closed = 0

        obs, mask = self._emit_obs_and_mask()
        info = self._build_info(mask, emit_metrics=False)
        return obs, info

    def _build_info(self, mask: np.ndarray, emit_metrics: bool) -> Dict[str, Any]:
        eq = self._balance + self._floating_pnl
        info: Dict[str, Any] = {
            "action_mask": mask,
            "equity": eq,
            "balance": self._balance,
            "floating_pnl": self._floating_pnl,
            "realized_pnl": self._realized_pnl,
            "max_dd": self._ep_dd,
            "n_open": self._n_open,
            "side": int(self._pos_side[0]) if self._n_open > 0 else 0,
            "pendings": 0,  # Hard invariant: ZERO pending orders
            "trades_opened": self._trades_opened,
            "trades_closed": self._trades_closed,
            "segment": self._seg.name,
            "idx": self._idx_cur,
            "ts": float(self._seg.ts[self._idx_cur]),
            "basket_mfe_usd": self._basket_mfe_usd,
            "cooldown_until": self._cooldown_until,
            "sl_cd_buy_until": self._sl_cd_buy_until,
            "sl_cd_sell_until": self._sl_cd_sell_until,
        }
        if emit_metrics:
            m = self._metrics_buf
            info["step_metrics"] = {
                "prev_equity": float(m[0]),
                "new_equity": float(m[1]),
                "prev_dd": float(m[2]),
                "new_dd": float(m[3]),
                "delta_qty": float(m[4]),
                "is_add": bool(m[5] > 0.5),
                "n_unprotected": int(m[6]),
                "prev_gb_usd": float(m[7]),
                "curr_gb_usd": float(m[8]),
                "basket_mfe_usd": float(m[9]),
                "closed_pnl_step": float(m[10]),
                "closed_cnt_step": int(m[11]),
                "be_sl_hits": int(m[12]),
                "sl_hits": int(m[13]),
                "be_rejected": int(m[14]),
            }
        return info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        act = int(action)
        if act < 0 or act >= N_ACTIONS:
            act = ACTION_HOLD
        seg = self._seg
        c = self.cfg
        (
            self._idx_cur, self._step_count, self._n_open,
            self._balance, self._realized_pnl, self._floating_pnl,
            self._peak_equity, self._ep_dd,
            self._basket_realized, self._basket_mfe_usd, self._prev_gb_usd,
            self._cooldown_until, self._sl_cd_buy_until, self._sl_cd_sell_until,
            self._trades_opened, self._trades_closed,
            reward, terminated, truncated,
        ) = _step_one_env_nb(
            act, self._idx_cur, self._end_idx, self._step_count, self._max_steps,
            seg.ts, seg.high, seg.low, seg.bid, seg.ask, seg.low_bid, seg.high_ask,
            seg.spread, seg.atr_m1_f, seg.mtf_signed, seg.market_feats,
            c.step_sec, c.max_gap_subtick_sec, c.max_legs, c.lot_unit,
            c.contract_size, c.usd_per_pt_001, c.initial_equity, c.leverage,
            c.stop_out_level, c.dd_kill_usd, c.slip_entry_fixed, c.slip_sl_fixed,
            c.slip_range_frac, c.extra_spread_usd, c.extra_sl_slip_pts,
            c.commission_per_leg, c.emergency_sl_min_pts, c.emergency_sl_atr_mult,
            c.be_trigger_min_pts, c.be_trigger_atr_mult, c.be_buffer_pts,
            c.min_stop_dist_pts, c.cooldown_sec, c.sl_dir_cooldown_sec,
            c.mtf_hard_block, c.max_spread_pts, c.dd_budget_floor,
            c.min_scale_gap_sec, c.anti_martingale_atr_mult,
            c.eod_close_on_truncation, c.reward_equity_unit,
            self._n_open, self._pos_side, self._pos_entry, self._pos_sl,
            self._pos_sl_active, self._pos_be_locked, self._pos_open_ts, self._pos_pnl,
            self._balance, self._realized_pnl, self._floating_pnl,
            self._peak_equity, self._ep_dd, self._basket_realized,
            self._basket_mfe_usd, self._prev_gb_usd,
            self._cooldown_until, self._sl_cd_buy_until, self._sl_cd_sell_until,
            self._trades_opened, self._trades_closed,
            self._obs_buf, self._mask_buf, self._metrics_buf,
        )
        info = self._build_info(self._mask_buf.copy(), emit_metrics=True)
        if self._reward_fn is not None:
            reward, comp = self._reward_fn.compute_step(self._metrics_buf, terminated)
            info["reward_components"] = comp
        return self._obs_buf.copy(), float(reward), bool(terminated), bool(truncated), info


# ---------------------------------------------------------------------------
# In-Memory Numba Vectorized Environment (`VecBtcRlEnv` — Zero IPC Overhead)
# ---------------------------------------------------------------------------
class VecBtcRlEnv:
    """
    Concatenates clean segments in a single contiguous memory layout with strict per-segment
    `end_idx` fences so rollouts NEVER cross segment boundaries, achieving 50k-200k+ steps/s on CPU.
    """

    def __init__(
        self,
        segments: Sequence[MarketSegment],
        num_envs: int = 32,
        cfg: Optional[EnvConfig] = None,
        reward_cfg: Optional[RewardConfig] = None,
        mask_cfg: Optional[MaskConfig] = None,
        seed: int = 42,
        use_pes: bool = False,
        pes_beta: float = 0.0,
        pes_stride_sec: int = 600,
        pes_risk_bond: float = 0.10,
        pes_max_ratio: float = 0.0,
        p_random_init_pos: float = 0.0,
    ) -> None:
        if not segments:
            raise ValueError("VecBtcRlEnv requires at least one MarketSegment")
        self.num_envs = int(num_envs)
        self.cfg = cfg or EnvConfig()
        if mask_cfg is not None:
            mask_cfg.apply_to_env_cfg(self.cfg)
        self.reward_cfg: Optional[RewardConfig] = reward_cfg
        self._reward_fn: Optional[RewardCombination] = (
            RewardCombination(reward_cfg) if reward_cfg is not None else None
        )
        self.rng = np.random.default_rng(seed)
        self.use_pes: bool = bool(use_pes)
        self.pes_beta: float = float(pes_beta)
        self.pes_stride_sec: int = max(60, int(pes_stride_sec))
        self.pes_risk_bond: float = float(pes_risk_bond)
        self.pes_max_ratio: float = float(pes_max_ratio)
        self.p_random_init_pos: float = float(np.clip(p_random_init_pos, 0.0, 1.0))

        # Concatenate read-only segment buffers; store per-segment safe [start_lo, start_hi, end_idx]
        self._seg_bounds: List[Tuple[int, int, int]] = []
        offset = 0
        step_s = max(1, int(self.cfg.step_sec))
        span = self.cfg.episode_steps * step_s + step_s + 2
        for seg in segments:
            lo = offset + seg.first_valid_idx
            end = offset + seg.eval_end_idx
            hi = max(lo, end - span)
            self._seg_bounds.append((lo, hi, end))
            offset += seg.n_rows

        self._seg_weights = np.array(
            [max(1, end - lo) for lo, _, end in self._seg_bounds], dtype=np.float64
        )
        self._seg_weights /= self._seg_weights.sum()

        self._ts = np.concatenate([s.ts for s in segments])
        self._high = np.concatenate([s.high for s in segments])
        self._low = np.concatenate([s.low for s in segments])
        self._bid = np.concatenate([s.bid for s in segments])
        self._ask = np.concatenate([s.ask for s in segments])
        self._low_bid = np.concatenate([s.low_bid for s in segments])
        self._high_ask = np.concatenate([s.high_ask for s in segments])
        self._spread = np.concatenate([s.spread for s in segments])
        self._atr_m1_f = np.concatenate([s.atr_m1_f for s in segments])
        self._mtf_signed = np.concatenate([s.mtf_signed for s in segments])
        self._market_feats = np.vstack([s.market_feats for s in segments]).astype(np.float32)

        e_n = self.num_envs
        ml = int(self.cfg.max_legs)
        self.idx_cur = np.zeros(e_n, dtype=np.int64)
        self.end_idx = np.zeros(e_n, dtype=np.int64)
        self.step_count = np.zeros(e_n, dtype=np.int64)
        self.n_open = np.zeros(e_n, dtype=np.int64)
        self.pos_side = np.zeros((e_n, ml), dtype=np.int8)
        self.pos_entry = np.zeros((e_n, ml), dtype=np.float64)
        self.pos_sl = np.zeros((e_n, ml), dtype=np.float64)
        self.pos_sl_active = np.zeros((e_n, ml), dtype=np.bool_)
        self.pos_be_locked = np.zeros((e_n, ml), dtype=np.bool_)
        self.pos_open_ts = np.zeros((e_n, ml), dtype=np.float64)
        self.pos_pnl = np.zeros((e_n, ml), dtype=np.float64)
        self.balance = np.full(e_n, self.cfg.initial_equity, dtype=np.float64)
        self.realized_pnl = np.zeros(e_n, dtype=np.float64)
        self.floating_pnl = np.zeros(e_n, dtype=np.float64)
        self.peak_equity = np.full(e_n, self.cfg.initial_equity, dtype=np.float64)
        self.ep_dd = np.zeros(e_n, dtype=np.float64)
        self.basket_realized = np.zeros(e_n, dtype=np.float64)
        self.basket_mfe_usd = np.zeros(e_n, dtype=np.float64)
        self.prev_gb_usd = np.zeros(e_n, dtype=np.float64)
        self.cooldown_until = np.zeros(e_n, dtype=np.float64)
        self.sl_cd_buy_until = np.zeros(e_n, dtype=np.float64)
        self.sl_cd_sell_until = np.zeros(e_n, dtype=np.float64)
        self.trades_opened = np.zeros(e_n, dtype=np.int64)
        self.trades_closed = np.zeros(e_n, dtype=np.int64)

        self.obs_buf = np.zeros((e_n, OBS_DIM), dtype=np.float32)
        self.masks_buf = np.zeros((e_n, N_ACTIONS), dtype=np.bool_)
        self.rewards_buf = np.zeros(e_n, dtype=np.float64)
        self.term_buf = np.zeros(e_n, dtype=np.bool_)
        self.trunc_buf = np.zeros(e_n, dtype=np.bool_)
        self.metrics_buf = np.zeros((e_n, 15), dtype=np.float64)
        self.reward_comp_buf = np.zeros((e_n, 5), dtype=np.float64)
        self.final_obs_buf = np.zeros((e_n, OBS_DIM), dtype=np.float32)

        # Optional Risk-Bounded Inverse-KDE PES anchors (`EarnHFT/episode_selector.py:194-230`)
        self._pes_anchors: List[Tuple[int, int]] = []
        self._pes_seg_bounds: List[Tuple[int, int]] = []
        self._pes_probs: Optional[np.ndarray] = None
        if self.use_pes:
            self._build_pes_sampler(span)

    def _build_pes_sampler(self, span: int) -> None:
        anchors: List[Tuple[int, int]] = []
        anchor_bounds: List[Tuple[int, int]] = []
        rets: List[float] = []
        for lo, hi, end in self._seg_bounds:
            for s_idx in range(lo, hi + 1, self.pes_stride_sec):
                e_ret = min(end - 1, s_idx + span)
                if e_ret <= s_idx:
                    continue
                ask0 = max(float(self._ask[s_idx]), 1.0)
                bid1 = float(self._bid[e_ret])
                anchors.append((s_idx, end))
                anchor_bounds.append((lo, hi))
                rets.append((bid1 / ask0) - 1.0)
        if len(anchors) < 10:
            self.use_pes = False
            return
        r_arr = np.asarray(rets, dtype=np.float64)
        n = len(r_arr)
        std_r = float(np.std(r_arr))
        bw = max(1e-5, 1.06 * std_r * (n ** -0.2))
        # Vectorized Gaussian KDE density estimate p(R_i)
        diff = (r_arr[:, None] - r_arr[None, :]) / bw
        density = np.mean(np.exp(-0.5 * diff * diff) / (bw * np.sqrt(2.0 * np.pi)), axis=1)
        q_lo = float(np.quantile(r_arr, 0.5 * self.pes_risk_bond))
        q_hi = float(np.quantile(r_arr, 1.0 - 0.5 * self.pes_risk_bond))
        in_core = (r_arr >= q_lo) & (r_arr <= q_hi)
        boltz = np.exp(np.clip(self.pes_beta * r_arr, -20.0, 20.0))
        inv_d = 1.0 / np.maximum(density, 1e-8)
        weights = np.where(in_core, inv_d, 1.0) * boltz
        w_sum = float(np.sum(weights))
        if not np.isfinite(w_sum) or w_sum <= 0.0:
            weights = np.full(n, 1.0 / n, dtype=np.float64)
        else:
            weights /= w_sum
        if self.pes_max_ratio > 0.0:
            w_cap = max(self.pes_max_ratio / float(n), 1.0 / float(n))
            capped = np.zeros(n, dtype=np.bool_)
            for _ in range(n + 1):
                over = (~capped) & (weights > w_cap + 1e-15)
                if not np.any(over):
                    break
                capped |= over
                weights[capped] = w_cap
                rem_mass = max(0.0, 1.0 - float(np.sum(capped)) * w_cap)
                free = ~capped
                free_sum = float(np.sum(weights[free]))
                if np.any(free) and free_sum > 0.0:
                    weights[free] *= rem_mass / free_sum
                else:
                    weights = np.full(n, 1.0 / float(n), dtype=np.float64)
                    break
            weights /= float(np.sum(weights))
        self._pes_anchors = anchors
        self._pes_seg_bounds = anchor_bounds
        self._pes_probs = weights

    def _reset_one(self, e: int) -> None:
        if self.use_pes and self._pes_probs is not None:
            a_i = int(self.rng.choice(len(self._pes_anchors), p=self._pes_probs))
            idx, end = self._pes_anchors[a_i]
            if self.pes_max_ratio > 0.0 and self._pes_seg_bounds:
                lo_a, hi_a = self._pes_seg_bounds[a_i]
                half_st = self.pes_stride_sec // 2
                jitter = int(self.rng.integers(-half_st, half_st + 1))
                idx = max(lo_a, min(hi_a, idx + jitter))
        else:
            s_i = int(self.rng.choice(len(self._seg_bounds), p=self._seg_weights))
            lo, hi, end = self._seg_bounds[s_i]
            idx = int(self.rng.integers(lo, hi + 1)) if hi > lo else lo
        self.idx_cur[e] = idx
        self.end_idx[e] = end
        self.step_count[e] = 0
        self.n_open[e] = 0
        self.pos_side[e].fill(0)
        self.pos_entry[e].fill(0.0)
        self.pos_sl[e].fill(0.0)
        self.pos_sl_active[e].fill(False)
        self.pos_be_locked[e].fill(False)
        self.pos_open_ts[e].fill(0.0)
        self.pos_pnl[e].fill(0.0)
        self.balance[e] = self.cfg.initial_equity
        self.realized_pnl[e] = 0.0
        self.floating_pnl[e] = 0.0
        self.peak_equity[e] = self.cfg.initial_equity
        self.ep_dd[e] = 0.0
        self.basket_realized[e] = 0.0
        self.basket_mfe_usd[e] = 0.0
        self.prev_gb_usd[e] = 0.0
        self.cooldown_until[e] = 0.0
        self.sl_cd_buy_until[e] = 0.0
        self.sl_cd_sell_until[e] = 0.0
        self.trades_opened[e] = 0
        self.trades_closed[e] = 0

        half_ex = 0.5 * self.cfg.extra_spread_usd
        bid_k = float(self._bid[idx] - half_ex)
        ask_k = float(self._ask[idx] + half_ex)
        t_k = float(self._ts[idx])
        atr_k = float(self._atr_m1_f[idx])
        mtf_k = float(self._mtf_signed[idx])

        # Optional randomized starting portfolio states (`EarnHFT` anti-HOLD-collapse defense)
        n_open_init = 0
        fl_init = 0.0
        mfe_init = 0.0
        if self.p_random_init_pos > 0.0 and float(self.rng.random()) < self.p_random_init_pos:
            valid_sides: List[int] = []
            if mtf_k > -self.cfg.mtf_hard_block:
                valid_sides.append(1)
            if mtf_k < self.cfg.mtf_hard_block:
                valid_sides.append(-1)
            if valid_sides:
                sd = int(valid_sides[int(self.rng.integers(0, len(valid_sides)))])
                n_try = int(self.rng.integers(1, min(3, self.cfg.max_legs) + 1))
                em_dist = max(self.cfg.emergency_sl_min_pts, self.cfg.emergency_sl_atr_mult * atr_k)
                tmp_fl = 0.0
                for j in range(n_try):
                    off_atr = float(self.rng.uniform(-1.0, 1.8))
                    epx = (bid_k - off_atr * atr_k) if sd == 1 else (ask_k + off_atr * atr_k)
                    if epx <= 100.0:
                        continue
                    sl_px = (epx - em_dist) if sd == 1 else (epx + em_dist)
                    self.pos_side[e, n_open_init] = sd
                    self.pos_entry[e, n_open_init] = epx
                    self.pos_sl[e, n_open_init] = sl_px
                    self.pos_sl_active[e, n_open_init] = True
                    self.pos_be_locked[e, n_open_init] = False
                    self.pos_open_ts[e, n_open_init] = t_k - float(self.rng.uniform(10.0, 120.0))
                    lp = ((bid_k - epx) if sd == 1 else (epx - ask_k)) * self.cfg.usd_per_pt_001
                    self.pos_pnl[e, n_open_init] = lp
                    tmp_fl += lp
                    n_open_init += 1
                if n_open_init > 0 and tmp_fl > (-0.65 * self.cfg.dd_kill_usd):
                    fl_init = _sort_legs_by_pnl(
                        n_open_init, self.pos_side[e], self.pos_entry[e], self.pos_sl[e],
                        self.pos_sl_active[e], self.pos_be_locked[e], self.pos_open_ts[e],
                        self.pos_pnl[e], bid_k, ask_k, self.cfg.usd_per_pt_001,
                    )
                    mfe_init = max(0.0, fl_init)
                    self.n_open[e] = n_open_init
                    self.floating_pnl[e] = fl_init
                    self.peak_equity[e] = max(self.cfg.initial_equity, self.cfg.initial_equity + fl_init)
                    self.basket_mfe_usd[e] = mfe_init
                else:
                    n_open_init = 0
                    self.pos_side[e].fill(0)
                    self.pos_entry[e].fill(0.0)
                    self.pos_sl[e].fill(0.0)
                    self.pos_sl_active[e].fill(False)
                    self.pos_open_ts[e].fill(0.0)
                    self.pos_pnl[e].fill(0.0)

        _compute_mask_nb(
            t_k, bid_k, ask_k, ask_k - bid_k, atr_k, mtf_k,
            n_open_init, self.pos_side[e], self.pos_entry[e], self.pos_be_locked[e],
            self.pos_open_ts[e], self.pos_pnl[e], self.balance[e], fl_init, 0.0,
            0.0, 0.0, 0.0,
            self.cfg.max_legs, self.cfg.lot_unit, self.cfg.contract_size,
            self.cfg.usd_per_pt_001, self.cfg.leverage, self.cfg.dd_kill_usd,
            self.cfg.be_trigger_min_pts, self.cfg.be_trigger_atr_mult,
            self.cfg.mtf_hard_block, self.cfg.max_spread_pts,
            self.cfg.dd_budget_floor, self.cfg.min_scale_gap_sec,
            self.cfg.anti_martingale_atr_mult, self.cfg.slip_entry_fixed,
            self.cfg.commission_per_leg, self.masks_buf[e],
        )
        _build_obs_nb(
            self._market_feats[idx], t_k, bid_k, ask_k, atr_k, mtf_k,
            n_open_init, self.pos_side[e], self.pos_sl[e], self.pos_be_locked[e],
            self.pos_open_ts[e], self.pos_pnl[e], fl_init, 0.0, mfe_init, 0.0,
            0.0, 0.0, 0.0,
            self.cfg.max_legs, self.cfg.usd_per_pt_001, self.cfg.dd_kill_usd,
            self.cfg.cooldown_sec, self.obs_buf[e],
        )

    def reset(self) -> Tuple[np.ndarray, np.ndarray]:
        for e in range(self.num_envs):
            self._reset_one(e)
        return self.obs_buf.copy(), self.masks_buf.copy()

    def step(
        self, actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        acts = np.asarray(actions, dtype=np.int64)
        c = self.cfg
        _step_vec_single_seg_nb(
            acts,
            self._ts, self._high, self._low, self._bid, self._ask,
            self._low_bid, self._high_ask, self._spread, self._atr_m1_f,
            self._mtf_signed, self._market_feats,
            c.step_sec, c.max_gap_subtick_sec, c.max_legs, c.lot_unit,
            c.contract_size, c.usd_per_pt_001, c.initial_equity, c.leverage,
            c.stop_out_level, c.dd_kill_usd, c.slip_entry_fixed, c.slip_sl_fixed,
            c.slip_range_frac, c.extra_spread_usd, c.extra_sl_slip_pts,
            c.commission_per_leg, c.emergency_sl_min_pts, c.emergency_sl_atr_mult,
            c.be_trigger_min_pts, c.be_trigger_atr_mult, c.be_buffer_pts,
            c.min_stop_dist_pts, c.cooldown_sec, c.sl_dir_cooldown_sec,
            c.mtf_hard_block, c.max_spread_pts, c.dd_budget_floor,
            c.min_scale_gap_sec, c.anti_martingale_atr_mult,
            c.eod_close_on_truncation, c.reward_equity_unit,
            self.idx_cur, self.end_idx, self.step_count, c.episode_steps,
            self.n_open, self.pos_side, self.pos_entry, self.pos_sl,
            self.pos_sl_active, self.pos_be_locked, self.pos_open_ts, self.pos_pnl,
            self.balance, self.realized_pnl, self.floating_pnl,
            self.peak_equity, self.ep_dd, self.basket_realized,
            self.basket_mfe_usd, self.prev_gb_usd,
            self.cooldown_until, self.sl_cd_buy_until, self.sl_cd_sell_until,
            self.trades_opened, self.trades_closed,
            self.obs_buf, self.masks_buf, self.rewards_buf,
            self.term_buf, self.trunc_buf, self.metrics_buf,
        )
        if self._reward_fn is not None:
            self._reward_fn.compute_vec(
                self.metrics_buf, self.term_buf, self.rewards_buf, self.reward_comp_buf
            )
        # Preserve exact final_obs before auto-reset for OmniSafe-style truncation bootstrap
        done_ids = np.flatnonzero(self.term_buf | self.trunc_buf)
        if done_ids.size > 0:
            self.final_obs_buf[done_ids] = self.obs_buf[done_ids]
            for e in done_ids:
                self._reset_one(int(e))
        return (
            self.obs_buf.copy(),
            self.rewards_buf.copy(),
            self.term_buf.copy(),
            self.trunc_buf.copy(),
            self.masks_buf.copy(),
            self.final_obs_buf.copy(),
        )
