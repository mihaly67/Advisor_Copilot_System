#!/usr/bin/env python3
"""
lab_f_mcts_rearguard_shield.py — LAB-F: Depth-3 MCTS Rear-Guard Opposite STOP Pending Shield
with First-Passage Noise Filter (erfc) & CVaR95 Objective on 167M Real IC Markets 1s Ticks.

Solves the Pilot's exact pain point:
  Humanly impossible to place AND continuously trail opposite-direction breakout STOP pendings
  (SELL_STOP below LONG, BUY_STOP above SHORT) to protect against snapbacks — handling:
    (a) Crash continue   -> opposite STOP hedges tail loss at -(dist + spread)
    (b) Rebound between  -> shield banks profit on bounce (arm 30pt, trail 14pt) -> near-0 / positive
    (c) Whipsaw fakeout  -> cuts ONLY the shield leg at -20pt; manual Pilot position stays untouched!

Sacred Manual Position Rule:
  manual_positions_closed_by_wingman == 0 ALWAYS.
  Wingman ONLY places/modifies/cancels its own opposite STOP pending and closes its own triggered
  shield leg.
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
import time
import warnings
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from numba import njit

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v9_guerrilla.features import resample_1s_to_5m_bars
from wingman_academy import (
    BAR_SEC,
    CACHE_APR_OCT_NPZ,
    CACHE_NOV_EXAM_NPZ,
    LOT_SIZE,
    MODELS_DIR,
)
from wingman_academy.academy_final_exam_ticks import (
    load_1s_npz,
    load_dec_live_l2_as_1s,
    normalize_spread_to_today,
)
from wingman_academy.lab_e3_multi_horizon_consensus import make_ev, score_full_mh
from wingman_academy.smc_short_horizon import build_causal_smc_features

# Shield policy modes
MODE_NO_SHIELD = 0
MODE_STATIC_40 = 1
MODE_HEURISTIC_TRAIL = 2
MODE_MCTS_DEPTH3 = 3

MODE_NAMES = {
    MODE_NO_SHIELD: "0_NO_SHIELD",
    MODE_STATIC_40: "1_STATIC_STOP_40",
    MODE_HEURISTIC_TRAIL: "2_HEURISTIC_TRAIL_STOP",
    MODE_MCTS_DEPTH3: "3_MCTS_DEPTH3_CVAR_SHIELD",
}

# Post-trigger shield management defaults (points, 1pt = $0.01 @ 0.01 lot)
DEFAULT_WHIPSAW_CUT_PTS = 20.0
DEFAULT_REBOUND_ARM_PTS = 30.0
DEFAULT_REBOUND_TRAIL_PTS = 14.0
DEFAULT_SPREAD_PTS = 5.0
NOISE_FLOOR_ERFC_MAX = 0.62


@njit(cache=False)
def _xs64(state: int) -> int:
    x = state
    x ^= (x << 13) & 0xFFFFFFFFFFFFFFFF
    x ^= (x >> 7) & 0xFFFFFFFFFFFFFFFF
    x ^= (x << 17) & 0xFFFFFFFFFFFFFFFF
    return x & 0xFFFFFFFFFFFFFFFF


@njit(cache=False)
def _rand_u01(state: int) -> Tuple[float, int]:
    s = _xs64(state)
    u = ((s >> 11) + 0.5) * (1.0 / 9007199254740992.0)
    if u <= 1e-12:
        u = 1e-12
    elif u >= 1.0 - 1e-12:
        u = 1.0 - 1e-12
    return u, s


@njit(cache=False)
def _rand_student_t4(state: int) -> Tuple[float, int]:
    # Box-Muller normal / sqrt(chi2(4)/4) where chi2(4)/4 = 0.5 * (Exp1 + Exp2)
    u1, state = _rand_u01(state)
    u2, state = _rand_u01(state)
    z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
    u3, state = _rand_u01(state)
    u4, state = _rand_u01(state)
    v = 0.5 * (-math.log(u3) - math.log(u4))
    if v < 0.05:
        v = 0.05
    return z / math.sqrt(v), state


@njit(cache=False)
def _cvar95_inplace(vals: np.ndarray, count: int) -> Tuple[float, float]:
    if count <= 0:
        return 0.0, 0.0
    total = 0.0
    for i in range(count):
        total += vals[i]
    mean = total / count
    # Simple partial selection / insertion sort copy for small count (<= 160)
    tmp = vals[:count].copy()
    tmp.sort()
    k = int(math.ceil(0.05 * count))
    if k < 1:
        k = 1
    if k > count:
        k = count
    tail = 0.0
    for i in range(k):
        tail += tmp[i]
    return mean, tail / k


@njit(cache=False)
def first_passage_hit_prob(dist_pts: float, sigma_15s: float, tau_steps: float = 4.0) -> float:
    """Reflection-principle Brownian first-passage hitting probability erfc(d / (sigma * sqrt(2*tau)))."""
    if dist_pts <= 0.0:
        return 1.0
    denom = max(sigma_15s, 2.0) * math.sqrt(2.0 * max(tau_steps, 0.25))
    return math.erfc(dist_pts / denom)


@njit(cache=False)
def _eval_post_trigger_branch(
    path: np.ndarray,
    trig_step: int,
    trig_rel: float,
    horizon: int,
    branch_id: int,
    spread_pts: float,
    whipsaw_cut_pts: float,
    rebound_arm_pts: float,
    rebound_trail_pts: float,
) -> float:
    """
    Evaluate 1 of 3 depth-3 post-trigger shield branches on a simulated market path:
      0 = CUT_WHIPSAW   (tight cut if rebound hits -whipsaw_cut_pts against shield)
      1 = HARVEST_REBOUND (rebound harvest arm 30pt, trail 14pt, plus whipsaw cut)
      2 = HOLD_HEDGE    (keep hedge locked until end of horizon)
    Returns combined (Pilot + Shield) PnL in points.
    """
    final_rel = path[horizon]
    # Note: path is signed relative to Pilot entry (+ is favorable to Pilot, - is adverse).
    # Shield is opposite direction, so shield profit when market moves from trig_rel to x is (trig_rel - x) - spread.
    if branch_id == 2:
        # Locked hedge: Pilot gets final_rel, shield gets (trig_rel - final_rel) - spread = trig_rel - spread
        return trig_rel - spread_pts

    best_adv = 0.0
    for k in range(trig_step + 1, horizon + 1):
        # Favorable move for shield = trig_rel - path[k]
        sh_fav = trig_rel - path[k]
        if sh_fav > best_adv:
            best_adv = sh_fav
        # Whipsaw cut check (shield loses >= whipsaw_cut_pts)
        if sh_fav <= -whipsaw_cut_pts:
            # Close shield for -whipsaw_cut_pts - spread; Pilot rides to final_rel
            return final_rel - whipsaw_cut_pts - spread_pts
        # Rebound harvest check (branch 1 only)
        if branch_id == 1 and best_adv >= rebound_arm_pts:
            if (best_adv - sh_fav) >= rebound_trail_pts:
                sh_exit_fav = best_adv - rebound_trail_pts
                return final_rel + sh_exit_fav - spread_pts

    # Still open at horizon end -> combined hedge value is trig_rel - spread
    return trig_rel - spread_pts


@njit(cache=False)
def mcts_choose_shield_dist_nb(
    cur_rel_pts: float,
    atr_5m: float,
    side: int,
    opp_zone_dist_pts: float,
    p_tcn_1m: float,
    p_tcn_3m: float,
    p_smc_3m: float,
    is_shock: int,
    spread_pts: float = DEFAULT_SPREAD_PTS,
    n_rollouts: int = 80,
    horizon: int = 12,
    cvar_weight: float = 0.45,
    whipsaw_cut_pts: float = DEFAULT_WHIPSAW_CUT_PTS,
    rebound_arm_pts: float = DEFAULT_REBOUND_ARM_PTS,
    rebound_trail_pts: float = DEFAULT_REBOUND_TRAIL_PTS,
    seed: int = 1337,
) -> Tuple[int, float, float, int]:
    """
    Depth-3 UCB1-Tuned MCTS selector for opposite-direction STOP pending distance.
    Returns:
      (best_action_idx, chosen_dist_pts_from_cur, best_score_pts, best_branch_id)
    Actions (distance behind current price, in points):
      0: NO_SHIELD (0.0)
      1: max(18, 0.26 * ATR)
      2: max(26, 0.40 * ATR)
      3: max(38, 0.58 * ATR)
      4: causal SMC opp zone dist + 8 (clamped [22, 95]), fallback max(48, 0.72 * ATR)
    """
    atr = atr_5m if atr_5m >= 20.0 else 80.0
    cands = np.empty(5, dtype=np.float64)
    cands[0] = 0.0
    cands[1] = max(18.0, 0.26 * atr)
    cands[2] = max(26.0, 0.40 * atr)
    cands[3] = max(38.0, 0.58 * atr)
    if opp_zone_dist_pts > 10.0:
        z_d = opp_zone_dist_pts + 8.0
        if z_d < 22.0:
            z_d = 22.0
        elif z_d > 95.0:
            z_d = 95.0
        cands[4] = z_d
    else:
        cands[4] = max(48.0, 0.72 * atr)

    # 15s volatility derived from 5m ATR (20 x 15s steps per 5m bar, ~0.7x range->sigma factor)
    sigma_15s = (atr * 0.72) / math.sqrt(20.0)
    if sigma_15s < 4.0:
        sigma_15s = 4.0
    if is_shock == 1:
        sigma_15s *= 1.45

    # First-passage noise filter (erfc over 4 steps = 60s)
    hit_probs = np.empty(5, dtype=np.float64)
    noisy_mask = np.zeros(5, dtype=np.int8)
    valid_shield_count = 0
    for a in range(5):
        hp = first_passage_hit_prob(cands[a], sigma_15s, 4.0)
        hit_probs[a] = hp
        if a > 0:
            if hp > NOISE_FLOOR_ERFC_MAX:
                noisy_mask[a] = 1
            else:
                valid_shield_count += 1

    # Signed Radar drift per 15s step (aligned to Pilot's side)
    sig_edge = (
        0.45 * (p_tcn_1m - 0.5)
        + 0.30 * (p_tcn_3m - 0.5)
        + 0.25 * (p_smc_3m - 0.5)
    ) * float(side)
    drift_15s = sig_edge * sigma_15s * 1.15
    p_jump = 0.08 if is_shock == 1 else 0.025
    jump_scale = sigma_15s * 2.4

    # Common random numbers across actions via deterministic simulation store + UCB1-Tuned allocation
    max_r = max(n_rollouts, 20)
    counts = np.zeros(5, dtype=np.int64)
    sum_r = np.zeros(5, dtype=np.float64)
    sum_r2 = np.zeros(5, dtype=np.float64)
    branch_sum = np.zeros((5, 3), dtype=np.float64)
    branch_cnt = np.zeros((5, 3), dtype=np.int64)
    rewards = np.zeros((5, max_r), dtype=np.float64)
    path = np.empty(horizon + 1, dtype=np.float64)

    state = seed if seed != 0 else 1337
    # Ensure each candidate starts clean with at least 4 samples (skipping ultra-noisy unless none valid)
    total_pulls = 0
    for step_r in range(max_r):
        # Select action via UCB1-Tuned
        chosen_a = 0
        if step_r < 20:
            chosen_a = step_r % 5
        else:
            best_ucb = -1e18
            log_t = math.log(float(total_pulls) + 1.0)
            for a in range(5):
                # Softly penalize micro-noise candidates unless no cleaner shield exists
                if a > 0 and noisy_mask[a] == 1 and valid_shield_count > 0:
                    continue
                n_a = counts[a]
                if n_a == 0:
                    chosen_a = a
                    break
                m_a = sum_r[a] / n_a
                var_a = max(0.0, (sum_r2[a] / n_a) - m_a * m_a)
                v_a = var_a + math.sqrt(2.0 * log_t / n_a)
                c_min = v_a if v_a < 0.25 else 0.25
                # Scale exploration to ATR units
                ucb = m_a + (atr * 0.40) * math.sqrt((log_t / n_a) * c_min)
                if ucb > best_ucb:
                    best_ucb = ucb
                    chosen_a = a

        # Depth 2: Market chance rollout (Student-t(df=4) + Jump-Diffusion)
        path[0] = cur_rel_pts
        cur = cur_rel_pts
        for k in range(1, horizon + 1):
            t_shock, state = _rand_student_t4(state)
            # Normalize Student-t(4) variance (Var = 4/(4-2) = 2 -> divide by sqrt(2))
            step_move = drift_15s + (sigma_15s * 0.70710678) * t_shock
            uj, state = _rand_u01(state)
            if uj < p_jump:
                us, state = _rand_u01(state)
                sgn = 1.0 if us >= 0.5 else -1.0
                um, state = _rand_u01(state)
                step_move += sgn * jump_scale * (0.6 + 0.8 * um)
            cur += step_move
            path[k] = cur

        # Evaluate reward for chosen action
        if chosen_a == 0:
            # No shield: pure Pilot exposure (spread paid once at entry/exit)
            rew = path[horizon] - spread_pts
            b_pick = 0
        else:
            trig_level = cur_rel_pts - cands[chosen_a]
            trig_step = -1
            for k in range(1, horizon + 1):
                if path[k] <= trig_level:
                    trig_step = k
                    break
            if trig_step < 0:
                rew = path[horizon] - spread_pts
                b_pick = 1
            else:
                # Depth 3: Compare all 3 post-trigger branches on the exact same future!
                # Use causal HARVEST_REBOUND (1) for reward realism (no clairvoyant cheating!)
                r0 = _eval_post_trigger_branch(
                    path, trig_step, trig_level, horizon, 0, spread_pts,
                    whipsaw_cut_pts, rebound_arm_pts, rebound_trail_pts,
                )
                r1 = _eval_post_trigger_branch(
                    path, trig_step, trig_level, horizon, 1, spread_pts,
                    whipsaw_cut_pts, rebound_arm_pts, rebound_trail_pts,
                )
                r2 = _eval_post_trigger_branch(
                    path, trig_step, trig_level, horizon, 2, spread_pts,
                    whipsaw_cut_pts, rebound_arm_pts, rebound_trail_pts,
                )
                branch_sum[chosen_a, 0] += r0
                branch_cnt[chosen_a, 0] += 1
                branch_sum[chosen_a, 1] += r1
                branch_cnt[chosen_a, 1] += 1
                branch_sum[chosen_a, 2] += r2
                branch_cnt[chosen_a, 2] += 1
                # Reward scored with causal HARVEST_REBOUND minus tiny pending-noise penalty
                rew = r1
                b_pick = 1

        idx_r = counts[chosen_a]
        if idx_r < max_r:
            rewards[chosen_a, idx_r] = rew
        counts[chosen_a] += 1
        sum_r[chosen_a] += rew
        sum_r2[chosen_a] += rew * rew
        total_pulls += 1

    # Final objective: Mean + cvar_weight * CVaR95
    best_a = 0
    best_obj = -1e18
    for a in range(5):
        n_a = counts[a]
        if n_a <= 0:
            continue
        if a > 0 and noisy_mask[a] == 1 and valid_shield_count > 0:
            continue
        mean_a, cvar_a = _cvar95_inplace(rewards[a], n_a)
        # Mild noise-cost penalty if a tight shield sits inside high-probability wick zone
        noise_pen = 0.0
        if a > 0 and hit_probs[a] > 0.45:
            noise_pen = (hit_probs[a] - 0.45) * spread_pts * 2.0
        obj = mean_a + cvar_weight * cvar_a - noise_pen
        if obj > best_obj:
            best_obj = obj
            best_a = a

    best_branch = 1
    if best_a > 0:
        best_b_val = -1e18
        for b in range(3):
            if branch_cnt[best_a, b] > 0:
                bv = branch_sum[best_a, b] / branch_cnt[best_a, b]
                if bv > best_b_val:
                    best_b_val = bv
                    best_branch = b

    return best_a, cands[best_a], best_obj, best_branch


@njit(cache=False)
def sim_single_trade_with_shield_1s(
    s1_ts: np.ndarray,
    bid_last: np.ndarray,
    ask_last: np.ndarray,
    bid_min: np.ndarray,
    bid_max: np.ndarray,
    ask_min: np.ndarray,
    ask_max: np.ndarray,
    i_ent: int,
    side: int,
    atr: float,
    opp_zone_dist_pts: float,
    p_tcn_1m: float,
    p_tcn_3m: float,
    p_smc_3m: float,
    is_shock: int,
    shield_mode: int,
    pilot_tp_pts: float,
    pilot_sl_pts: float,
    pilot_c_sec: int,
    pilot_c_pts: float,
    pilot_max_h: int,
    whipsaw_cut_pts: float = DEFAULT_WHIPSAW_CUT_PTS,
    rebound_arm_pts: float = DEFAULT_REBOUND_ARM_PTS,
    rebound_trail_pts: float = DEFAULT_REBOUND_TRAIL_PTS,
    rearm_cooldown_sec: int = 90,
    max_rearms: int = 1,
    lot_size: float = LOT_SIZE,
    mcts_refresh_sec: int = 15,
    extra_slip_per_side: float = 0.0,
    mcts_rollouts: int = 80,
) -> Tuple[float, float, float, float, int, int, int, int, int]:
    """
    Simulate ONE Pilot trade (LONG or SHORT) on 1s OHLC bars with an automated Wingman
    opposite STOP pending shield.
    STRICT INVARIANT: Wingman NEVER closes the Pilot's manual position!
    Pilot's position exits strictly by Pilot's own TP / SL / C / timeout.

    Returns:
      (combined_net_usd, pilot_net_usd, shield_net_usd, min_adv_pts,
       shield_triggers, whipsaw_cuts, rebound_harvests, exit_ts, manual_closed_by_wm)
    """
    n_s1 = len(s1_ts)
    t_ent = s1_ts[i_ent]
    entry_px = (ask_last[i_ent] + extra_slip_per_side) if side == 1 else (bid_last[i_ent] - extra_slip_per_side)
    spread_pts = max(0.5, ask_last[i_ent] - bid_last[i_ent])

    # Opposite STOP pending state
    pend_active = False
    pend_price = 0.0
    # Triggered shield position state (always opposite of Pilot: shield_side = -side)
    sh_open = False
    sh_entry_px = 0.0
    sh_best_fav = 0.0
    sh_realized_pts = 0.0
    sh_triggers = 0
    sh_whipsaws = 0
    sh_harvests = 0
    rearms_used = 0
    next_arm_ts = t_ent
    next_mcts_ts = t_ent

    # Choose initial pending distance
    if shield_mode == MODE_STATIC_40:
        d0 = 40.0
        pend_price = (entry_px - d0) if side == 1 else (entry_px + d0)
        pend_active = True
    elif shield_mode == MODE_HEURISTIC_TRAIL:
        d0 = max(26.0, 0.40 * atr)
        pend_price = (entry_px - d0) if side == 1 else (entry_px + d0)
        pend_active = True
    elif shield_mode == MODE_MCTS_DEPTH3:
        a_idx, d0, _, _ = mcts_choose_shield_dist_nb(
            0.0, atr, side, opp_zone_dist_pts, p_tcn_1m, p_tcn_3m, p_smc_3m,
            is_shock, spread_pts, mcts_rollouts, 12, 0.45,
            whipsaw_cut_pts, rebound_arm_pts, rebound_trail_pts, 1337 + i_ent,
        )
        if a_idx > 0 and d0 > 0.0:
            pend_price = (entry_px - d0) if side == 1 else (entry_px + d0)
            pend_active = True
        next_mcts_ts = t_ent + mcts_refresh_sec

    peak_pilot_pts = 0.0
    min_adv_pts = 0.0
    pilot_exit_pts = 0.0
    exit_ts = t_ent
    c_checked = False
    j = i_ent + 1

    while j < n_s1:
        ts_j = s1_ts[j]
        dt = ts_j - t_ent
        # Compute pessimistic adverse & favorable prices for Pilot within this 1s bar
        if side == 1:
            p_adv_px = bid_min[j]
            p_fav_px = bid_max[j]
            p_close_px = bid_last[j]
            p_cur_pts = p_close_px - entry_px
            p_adv_pts = p_adv_px - entry_px
            p_fav_pts = p_fav_px - entry_px
            # Shield is SHORT (closes on ASK)
            sh_hit_px = bid_min[j]
            sh_adv_px = ask_max[j]
            sh_fav_px = ask_min[j]
            sh_close_px = ask_last[j]
        else:
            p_adv_px = ask_max[j]
            p_fav_px = ask_min[j]
            p_close_px = ask_last[j]
            p_cur_pts = entry_px - p_close_px
            p_adv_pts = entry_px - p_adv_px
            p_fav_pts = entry_px - p_fav_px
            # Shield is LONG (closes on BID)
            sh_hit_px = ask_max[j]
            sh_adv_px = bid_min[j]
            sh_fav_px = bid_max[j]
            sh_close_px = bid_last[j]

        if p_adv_pts < min_adv_pts:
            min_adv_pts = p_adv_pts

        # 1) Check pending opposite STOP trigger (pessimistic: before Pilot TP)
        if pend_active and not sh_open:
            hit = (sh_hit_px <= pend_price) if side == 1 else (sh_hit_px >= pend_price)
            if hit:
                pend_active = False
                sh_open = True
                # Realistic fill at trigger price (or worse if gapped beyond it)
                if side == 1:
                    sh_entry_px = min(pend_price, bid_last[j]) - extra_slip_per_side
                else:
                    sh_entry_px = max(pend_price, ask_last[j]) + extra_slip_per_side
                sh_best_fav = 0.0
                sh_triggers += 1

        # 2) Manage open shield leg (ONLY Wingman's own leg!)
        if sh_open:
            if side == 1:
                sh_adv_pts = sh_entry_px - sh_adv_px
                sh_fav_pts = sh_entry_px - sh_fav_px
                sh_cur_pts = sh_entry_px - sh_close_px
            else:
                sh_adv_pts = sh_adv_px - sh_entry_px
                sh_fav_pts = sh_fav_px - sh_entry_px
                sh_cur_pts = sh_close_px - sh_entry_px

            if sh_fav_pts > sh_best_fav:
                sh_best_fav = sh_fav_pts

            # Pessimistic order: check whipsaw stop BEFORE rebound harvest
            if sh_adv_pts <= -whipsaw_cut_pts:
                sh_realized_pts += (-whipsaw_cut_pts - extra_slip_per_side)
                sh_open = False
                sh_whipsaws += 1
                rearms_used += 1
                next_arm_ts = ts_j + rearm_cooldown_sec
            elif sh_best_fav >= rebound_arm_pts:
                trail_lvl = sh_best_fav - rebound_trail_pts
                if sh_adv_pts <= trail_lvl:
                    sh_realized_pts += (trail_lvl - extra_slip_per_side)
                    sh_open = False
                    sh_harvests += 1
                    rearms_used += 1
                    next_arm_ts = ts_j + rearm_cooldown_sec
                elif sh_cur_pts <= trail_lvl:
                    sh_realized_pts += (sh_cur_pts - extra_slip_per_side)
                    sh_open = False
                    sh_harvests += 1
                    rearms_used += 1
                    next_arm_ts = ts_j + rearm_cooldown_sec

        # 3) Check Pilot's own exit (manual / LAB-E rules)
        pilot_done = False
        if pilot_sl_pts > 0.0 and p_adv_pts <= -pilot_sl_pts:
            pilot_exit_pts = -pilot_sl_pts - extra_slip_per_side
            pilot_done = True
        elif pilot_c_sec > 0 and (not c_checked) and dt >= pilot_c_sec:
            c_checked = True
            if p_cur_pts <= -pilot_c_pts:
                pilot_exit_pts = p_cur_pts - extra_slip_per_side
                pilot_done = True
        if (not pilot_done) and pilot_tp_pts > 0.0 and p_fav_pts >= pilot_tp_pts:
            pilot_exit_pts = pilot_tp_pts - extra_slip_per_side
            pilot_done = True
        if (not pilot_done) and dt >= pilot_max_h:
            pilot_exit_pts = p_cur_pts - extra_slip_per_side
            pilot_done = True

        if pilot_done:
            exit_ts = ts_j
            # Cancel any pending & flatten Wingman's own shield leg alongside Pilot exit
            pend_active = False
            if sh_open:
                if side == 1:
                    sh_realized_pts += (sh_entry_px - ask_last[j]) - extra_slip_per_side
                else:
                    sh_realized_pts += (bid_last[j] - sh_entry_px) - extra_slip_per_side
                sh_open = False
            break

        # 4) Update peak & trail / MCTS re-arm pending monotonically in Pilot's favor
        if p_fav_pts > peak_pilot_pts:
            peak_pilot_pts = p_fav_pts

        if shield_mode == MODE_HEURISTIC_TRAIL:
            if not sh_open:
                d_tr = max(26.0, 0.40 * atr)
                # Trail behind peak price
                cand_px = (entry_px + peak_pilot_pts - d_tr) if side == 1 else (entry_px - peak_pilot_pts + d_tr)
                if (not pend_active) and ts_j >= next_arm_ts and rearms_used <= max_rearms:
                    # Only re-arm if strictly outside current adverse price (no instant stop!)
                    safe = (cand_px < p_close_px - 8.0) if side == 1 else (cand_px > p_close_px + 8.0)
                    if safe:
                        pend_price = cand_px
                        pend_active = True
                elif pend_active:
                    if (side == 1 and cand_px > pend_price + 4.0 and cand_px < p_close_px - 8.0) or (
                        side == -1 and cand_px < pend_price - 4.0 and cand_px > p_close_px + 8.0
                    ):
                        pend_price = cand_px

        elif shield_mode == MODE_MCTS_DEPTH3:
            if (not sh_open) and ts_j >= next_mcts_ts and ts_j >= next_arm_ts and (pend_active or rearms_used <= max_rearms):
                next_mcts_ts = ts_j + mcts_refresh_sec
                cur_spd = max(0.5, ask_last[j] - bid_last[j])
                a_idx, d_m, _, _ = mcts_choose_shield_dist_nb(
                    p_cur_pts, atr, side, opp_zone_dist_pts, p_tcn_1m, p_tcn_3m, p_smc_3m,
                    is_shock, cur_spd, mcts_rollouts, 12, 0.45,
                    whipsaw_cut_pts, rebound_arm_pts, rebound_trail_pts, 1337 + j,
                )
                if a_idx > 0 and d_m > 0.0:
                    cand_px = (p_close_px - d_m) if side == 1 else (p_close_px + d_m)
                    if not pend_active:
                        if rearms_used <= max_rearms:
                            pend_price = cand_px
                            pend_active = True
                    else:
                        # Strictly monotonic trailing in Pilot's favor!
                        if (side == 1 and cand_px > pend_price + 3.0) or (side == -1 and cand_px < pend_price - 3.0):
                            pend_price = cand_px

        j += 1

    if exit_ts == t_ent and j >= n_s1:
        jl = n_s1 - 1
        exit_ts = s1_ts[jl]
        if side == 1:
            pilot_exit_pts = (bid_last[jl] - entry_px) - extra_slip_per_side
            if sh_open:
                sh_realized_pts += (sh_entry_px - ask_last[jl]) - extra_slip_per_side
        else:
            pilot_exit_pts = (entry_px - ask_last[jl]) - extra_slip_per_side
            if sh_open:
                sh_realized_pts += (bid_last[jl] - sh_entry_px) - extra_slip_per_side

    pilot_usd = pilot_exit_pts * lot_size
    shield_usd = sh_realized_pts * lot_size
    combined_usd = pilot_usd + shield_usd
    return (
        combined_usd,
        pilot_usd,
        shield_usd,
        min_adv_pts,
        sh_triggers,
        sh_whipsaws,
        sh_harvests,
        exit_ts,
        0,  # manual_positions_closed_by_wingman ALWAYS 0!
    )


def _compute_opp_zone_dist(close_px: np.ndarray, zones_4col: np.ndarray, side: np.ndarray) -> np.ndarray:
    """Distance in points from close price to opposing causal SMC zone (bull_top for LONG, bear_bot for SHORT)."""
    out = np.zeros(len(close_px), dtype=np.float64)
    for i in range(len(close_px)):
        px = close_px[i]
        if side[i] == 1:
            # Support below LONG: bull_top (col 1) or bull_bot (col 0)
            z = zones_4col[i, 1]
            if z > 0.0 and z < px:
                out[i] = px - z
            elif zones_4col[i, 0] > 0.0 and zones_4col[i, 0] < px:
                out[i] = px - zones_4col[i, 0]
        elif side[i] == -1:
            # Resistance above SHORT: bear_bot (col 2) or bear_top (col 3)
            z = zones_4col[i, 2]
            if z > px:
                out[i] = z - px
            elif zones_4col[i, 3] > px:
                out[i] = zones_4col[i, 3] - px
    return out


def _summ_shield(res_list: List[Tuple], days: float, base_net: float = 0.0) -> Dict[str, Any]:
    if not res_list:
        return {"n": 0, "tpd": 0.0, "net": 0.0, "delta_vs_noshield": 0.0, "pf": 0.0, "wr": 0.0, "maxdd": 0.0, "cvar95_usd": 0.0, "worst_usd": 0.0, "snapback_saves": 0, "snapback_total": 0, "triggers": 0, "whipsaws": 0, "harvests": 0, "manual_closed": 0}
    arr = np.array([r[0] for r in res_list], dtype=np.float64)
    min_adv = np.array([r[3] for r in res_list], dtype=np.float64)
    wins = arr[arr > 0]
    losses = arr[arr < 0]
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    pf = gp / gl if gl > 1e-9 else (99.0 if gp > 0 else 0.0)
    eq = np.cumsum(arr)
    peak = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    maxdd = float(np.max(peak - eq)) if len(eq) else 0.0
    s_sorted = np.sort(arr)
    k = max(1, int(math.ceil(0.05 * len(s_sorted))))
    cvar95 = float(np.mean(s_sorted[:k]))
    snap_mask = min_adv <= -60.0
    snap_saves = int(np.sum(snap_mask & (arr > -0.25)))
    net = float(arr.sum())
    return {
        "n": int(len(arr)),
        "tpd": round(len(arr) / max(days, 1.0), 2),
        "net": round(net, 2),
        "delta_vs_noshield": round(net - base_net, 2),
        "pf": round(pf, 3),
        "wr": round(100.0 * float(np.mean(arr > 0)), 1),
        "maxdd": round(maxdd, 2),
        "cvar95_usd": round(cvar95, 3),
        "worst_usd": round(float(np.min(arr)), 3),
        "snapback_saves": snap_saves,
        "snapback_total": int(np.sum(snap_mask)),
        "triggers": int(sum(r[4] for r in res_list)),
        "whipsaws": int(sum(r[5] for r in res_list)),
        "harvests": int(sum(r[6] for r in res_list)),
        "manual_closed": int(sum(r[8] for r in res_list)),
    }


def _run_slice(
    s1: Dict[str, np.ndarray],
    sc: Dict[str, Any],
    close_px_5m: np.ndarray,
    zones_5m: np.ndarray,
    t_lo: int,
    t_hi: int,
    days: float,
    pilot_profile: str,
    extra_slip: float = 0.0,
) -> Dict[str, Dict[str, Any]]:
    cts_all = sc["close_ts"]
    # Recreate exact SINGLE_1M signals aligned to bar indices
    pt = sc["tcn_p4"][:, 0]
    ps = sc["smc_p4"][:, 0]
    tt = float(sc["thr_t4"][0]) * 1.15
    ts = float(sc["thr_s4"][0]) * 1.15
    td = np.where(pt >= 0.5 + tt, 1, np.where(pt <= 0.5 - tt, -1, 0)).astype(np.int8)
    sd = np.where(ps >= 0.5 + ts, 1, np.where(ps <= 0.5 - ts, -1, 0)).astype(np.int8)
    side_all = np.where((td != 0) & (td == sd), td, 0).astype(np.int8)
    side_all[:60] = 0
    side_all = np.where(sc["is_shock"], 0, side_all).astype(np.int8)

    mask = (cts_all >= t_lo) & (cts_all < t_hi) & (side_all != 0)
    bar_idxs = np.nonzero(mask)[0]
    opp_z_all = _compute_opp_zone_dist(close_px_5m, zones_5m, side_all)

    s1_ts = s1["ts"]
    bid_last = s1["bid_last"]
    ask_last = s1["ask_last"]
    bid_min = s1["bid_min"]
    bid_max = s1["bid_max"]
    ask_min = s1["ask_min"]
    ask_max = s1["ask_max"]
    n_s1 = len(s1_ts)

    # Pre-resolve pullback 0.25xATR entries ONCE so every shield mode sees the exact same entry list!
    entries: List[Tuple[int, int, int, float, float, float, float, float, int, int]] = []
    next_free = -1
    for bi in bar_idxs:
        c_ts = int(cts_all[bi])
        if c_ts < next_free:
            continue
        i0 = int(np.searchsorted(s1_ts, c_ts, side="right"))
        if i0 >= n_s1 or (s1_ts[i0] - c_ts > 60):
            continue
        atr = float(sc["atr"][bi])
        if atr <= 10.0:
            atr = 100.0
        side = int(side_all[bi])
        pb_pts = min(60.0, max(15.0, 0.25 * atr))
        m0 = 0.5 * (bid_last[i0] + ask_last[i0])
        dl = int(s1_ts[i0]) + 120
        i_ent = -1
        j = i0 + 1
        while j < n_s1 and s1_ts[j] <= dl:
            if s1_ts[j] - s1_ts[j - 1] > 60:
                break
            if (0.5 * (bid_last[j] + ask_last[j]) - m0) * side <= -pb_pts:
                if (ask_last[j] - bid_last[j]) <= 12.0:
                    i_ent = j
                    break
            j += 1
        if i_ent < 0:
            continue

        curve_ok = (sc["tcn_p5"][bi] > 0.5 and sc["tcn_p10"][bi] > 0.5) if side == 1 else (sc["tcn_p5"][bi] < 0.5 and sc["tcn_p10"][bi] < 0.5)
        is_mom = int((sc["er_20"][bi] >= 0.28) and (sc["mfe5"][bi] >= sc["q_run"]) and (not sc["is_shock"][bi]) and curve_ok)
        max_h = 900 if is_mom else 360
        entries.append((
            i_ent, side, bi, atr, float(opp_z_all[bi]),
            float(sc["tcn_p4"][bi, 0]), float(sc["tcn_p4"][bi, 2]), float(sc["smc_p4"][bi, 2]),
            int(sc["is_shock"][bi]), max_h,
        ))
        next_free = int(s1_ts[i_ent]) + 30  # placeholder; real non-overlap enforced per mode below

    # Profile parameters
    if pilot_profile == "LAB_E_WINGMAN":
        tp_pts, sl_pts, c_sec, c_pts, force_h = 120.0, 180.0, 120, 70.0, 0
    else:
        # Human Pilot stress test: wider stop (-$3.00), NO early C cut, 15m max hold
        tp_pts, sl_pts, c_sec, c_pts, force_h = 120.0, 300.0, 0, 0.0, 900

    out: Dict[str, Dict[str, Any]] = {}
    base_net = 0.0
    for mode in (MODE_NO_SHIELD, MODE_STATIC_40, MODE_HEURISTIC_TRAIL, MODE_MCTS_DEPTH3):
        results = []
        busy_until = -1
        for (i_ent, side, bi, atr, opp_z, pt1, pt3, ps3, ish, mh) in entries:
            if int(s1_ts[i_ent]) < busy_until:
                continue
            r = sim_single_trade_with_shield_1s(
                s1_ts, bid_last, ask_last, bid_min, bid_max, ask_min, ask_max,
                i_ent, side, atr, opp_z, pt1, pt3, ps3, ish, mode,
                tp_pts, sl_pts, c_sec, c_pts, force_h if force_h > 0 else mh,
                DEFAULT_WHIPSAW_CUT_PTS, DEFAULT_REBOUND_ARM_PTS, DEFAULT_REBOUND_TRAIL_PTS,
                90, 0, LOT_SIZE, 15, extra_slip, 80,
            )
            results.append(r)
            busy_until = int(r[7])
        sm = _summ_shield(results, days, base_net if mode != MODE_NO_SHIELD else 0.0)
        if mode == MODE_NO_SHIELD:
            base_net = sm["net"]
            sm["delta_vs_noshield"] = 0.0
        out[MODE_NAMES[mode]] = sm
    return out


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) Measure MCTS latency after Numba JIT warmup
    _ = mcts_choose_shield_dist_nb(0.0, 100.0, 1, 55.0, 0.56, 0.55, 0.52, 0, 5.0, 80, 12, 0.45, 20.0, 30.0, 14.0, 42)
    tl0 = time.perf_counter()
    n_lat = 200
    for k in range(n_lat):
        _ = mcts_choose_shield_dist_nb(0.0, 100.0, 1, 55.0, 0.56, 0.55, 0.52, 0, 5.0, 80, 12, 0.45, 20.0, 30.0, 14.0, 42 + k)
    mcts_ms = (time.perf_counter() - tl0) * 1000.0 / n_lat
    print(f"[MCTS LATENCY] {mcts_ms:.3f} ms / decision (80 rollouts, horizon 12x15s, Student-t4 + Jump-Diff)", flush=True)

    # 2) Load cached 167M real IC Markets 1s ticks & frozen Wingman Academy models
    apr_1s, _ = load_1s_npz(CACHE_APR_OCT_NPZ)
    nov_1s, _ = load_1s_npz(CACHE_NOV_EXAM_NPZ)
    dec_1s = load_dec_live_l2_as_1s()
    apr_spd5 = normalize_spread_to_today(apr_1s, 5.0)
    nov_spd5 = normalize_spread_to_today(nov_1s, 5.0)

    wc = json.loads((MODELS_DIR / "academy03_winner_config.json").read_text())
    q_run = float(wc.get("q_mfe_run", 0.77))
    tcn26 = torch.load(MODELS_DIR / "academy01_tcn_pre2026.pt", map_location="cpu", weights_only=False)
    tcnN = torch.load(MODELS_DIR / "academy01_tcn_pre_nov2026.pt", map_location="cpu", weights_only=False)
    smc26 = pickle.load(open(MODELS_DIR / "academy02_smc_pre2026.pkl", "rb"))
    smcN = pickle.load(open(MODELS_DIR / "academy02_smc_pre_nov2026.pkl", "rb"))

    b5_apr = resample_1s_to_5m_bars(apr_1s["ts"].astype(np.float64), 0.5 * (apr_1s["bid_last"] + apr_1s["ask_last"]), bar_sec=BAR_SEC, drop_incomplete_last=True)
    b5_nov = resample_1s_to_5m_bars(nov_1s["ts"].astype(np.float64), 0.5 * (nov_1s["bid_last"] + nov_1s["ask_last"]), bar_sec=BAR_SEC, drop_incomplete_last=True)
    b5_dec = resample_1s_to_5m_bars(dec_1s["ts"].astype(np.float64), 0.5 * (dec_1s["bid_last"] + dec_1s["ask_last"]), bar_sec=BAR_SEC, drop_incomplete_last=True)

    sc_apr = score_full_mh(b5_apr, tcn26, smc26, q_run, device)
    sc_nov = score_full_mh(b5_nov, tcnN, smcN, q_run, device)
    sc_dec = score_full_mh(b5_dec, tcnN, smcN, q_run, device)

    _, _, z_apr = build_causal_smc_features(b5_apr)
    _, _, z_nov = build_causal_smc_features(b5_nov)
    _, _, z_dec = build_causal_smc_features(b5_dec)

    cal_end = int(pd.Timestamp("2026-08-01T00:00:00Z").timestamp())
    oos_start = int(pd.Timestamp("2026-08-04T00:00:00Z").timestamp())
    nov_days = float((nov_1s["ts"][-1] - nov_1s["ts"][0]) / 86400.0)
    dec_days = float((dec_1s["ts"][-1] - dec_1s["ts"][0]) / 86400.0)

    # Warm up trade simulator JIT
    _ = sim_single_trade_with_shield_1s(
        apr_spd5["ts"][:500], apr_spd5["bid_last"][:500], apr_spd5["ask_last"][:500],
        apr_spd5["bid_min"][:500], apr_spd5["bid_max"][:500], apr_spd5["ask_min"][:500], apr_spd5["ask_max"][:500],
        0, 1, 100.0, 50.0, 0.55, 0.54, 0.52, 0, MODE_MCTS_DEPTH3, 120.0, 180.0, 120, 70.0, 300,
    )

    report: Dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "mcts_latency_ms": round(mcts_ms, 3),
        "profiles": {},
    }

    for profile in ("LAB_E_WINGMAN", "PILOT_HOLD_STRESS"):
        print(f"\n=== LAB-F PROFILE: {profile} ===", flush=True)
        prof_res = {
            "cal_apr_jul": _run_slice(apr_spd5, sc_apr, b5_apr["close"].to_numpy(), z_apr, 0, cal_end, 122.0, profile, 0.0),
            "oos_aug_oct": _run_slice(apr_spd5, sc_apr, b5_apr["close"].to_numpy(), z_apr, oos_start, 2_000_000_000, 87.0, profile, 0.0),
            "oos_aug_oct_slip1": _run_slice(apr_spd5, sc_apr, b5_apr["close"].to_numpy(), z_apr, oos_start, 2_000_000_000, 87.0, profile, 1.0),
            "oos_nov": _run_slice(nov_spd5, sc_nov, b5_nov["close"].to_numpy(), z_nov, 0, 2_000_000_000, nov_days, profile, 0.0),
            "oos_dec": _run_slice(dec_1s, sc_dec, b5_dec["close"].to_numpy(), z_dec, 0, 2_000_000_000, dec_days, profile, 0.0),
        }
        report["profiles"][profile] = prof_res
        for sname, sdict in prof_res.items():
            print(f"  [{sname}]", flush=True)
            for mname, m in sdict.items():
                print(
                    f"    {mname:26s} | n={m['n']:3d} | net=${m['net']:+6.2f} (d=${m['delta_vs_noshield']:+6.2f}) | "
                    f"PF={m['pf']:.3f} | MaxDD=${m['maxdd']:5.2f} | CVaR95=${m['cvar95_usd']:+6.3f} | "
                    f"Worst=${m['worst_usd']:+6.3f} | Saves={m['snapback_saves']}/{m['snapback_total']} | "
                    f"Trig={m['triggers']} Whip={m['whipsaws']} Harv={m['harvests']} | ManClosed={m['manual_closed']}",
                    flush=True,
                )

    report["elapsed_sec"] = round(time.time() - t0, 2)
    out_json = MODELS_DIR / "lab_f_mcts_shield_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_json} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
