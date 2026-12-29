#!/usr/bin/env python3
"""
lab_f2_legzsak_mcts.py — LAB-F2: "Légzsák" (Wide Crash Airbag + Profit-Lock Airbag)
with Depth-3 MCTS & CVaR95 Objective on 167M Real IC Markets 1s Ticks.

Redesign after LAB-F proved tight 40pt + -20pt whipsaw cuts fail in BTC micro-noise:
  - Uses AT MOST 1 opposite STOP pending ticket per trade (SELL_STOP below LONG, BUY_STOP above SHORT).
  - ZERO -20pt micro-whipsaw cuts!
  - Phase 0 (Katasztrófa-Légzsák, 100-165pt below entry): silent in normal 30-70pt traffic; freezes
    true crash tail loss and harvests extended crash rebounds (arm max(45, 0.45*ATR), trail max(18, 0.18*ATR)).
  - Phase 1 (Nyerő-Légzsák, arms ONLY after +80pt / +$0.80 profit): slides that SAME single pending
    above entry (>= +20pt), trails monotonically behind peak, and holds the hedge if triggered.

Sacred Manual Position Rule:
  manual_positions_closed_by_wingman == 0 ALWAYS.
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
from wingman_academy.lab_e3_multi_horizon_consensus import score_full_mh
from wingman_academy.lab_f_mcts_rearguard_shield import (
    _compute_opp_zone_dist,
    _cvar95_inplace,
    _rand_student_t4,
    _rand_u01,
    first_passage_hit_prob,
)
from wingman_academy.smc_short_horizon import build_causal_smc_features

MODE_NO_LEGZSAK = 0
MODE_KATASZTROFA_120 = 1
MODE_NYERO_80 = 2
MODE_DUPLA_HEUR = 3
MODE_MCTS_LEGZSAK = 4

MODE_NAMES = {
    MODE_NO_LEGZSAK: "0_NO_LEGZSAK",
    MODE_KATASZTROFA_120: "1_KATASZTROFA_120",
    MODE_NYERO_80: "2_NYERO_80",
    MODE_DUPLA_HEUR: "3_DUPLA_HEUR",
    MODE_MCTS_LEGZSAK: "4_MCTS_LEGZSAK",
}

DEFAULT_PROFIT_ARM_PTS = 80.0
DEFAULT_SPREAD_PTS = 5.0


@njit(cache=False)
def _eval_legzsak_crash_rebound(
    path: np.ndarray,
    trig_step: int,
    rel_lvl: float,
    horizon: int,
    spread_pts: float,
    rebound_arm: float,
    rebound_trail: float,
) -> float:
    """
    Causal LOCK_WITH_REBOUND_HARVEST for Crash Airbag (rel_lvl < 0):
      NO -20pt whipsaw cut!
      If crash extends >= rebound_arm past trigger and bounces >= rebound_trail,
      bank shield profit; otherwise keep locked hedge (rel_lvl - spread_pts).
    """
    final_rel = path[horizon]
    best_fav = 0.0
    arm_step = -1
    for k in range(trig_step + 1, horizon + 1):
        sh_fav = rel_lvl - path[k]
        if sh_fav > best_fav:
            best_fav = sh_fav
            if arm_step < 0 and best_fav >= rebound_arm:
                arm_step = k
        if arm_step >= 0 and k > arm_step:
            if (best_fav - sh_fav) >= rebound_trail:
                sh_exit_fav = best_fav - rebound_trail
                return final_rel + sh_exit_fav - spread_pts
    return rel_lvl - spread_pts


@njit(cache=False)
def mcts_choose_legzsak_nb(
    cur_rel_pts: float,
    peak_pilot_pts: float,
    atr_5m: float,
    side: int,
    opp_zone_dist_pts: float,
    p_tcn_1m: float,
    p_tcn_3m: float,
    p_smc_3m: float,
    is_shock: int,
    is_mom: int,
    profit_arm_pts: float = DEFAULT_PROFIT_ARM_PTS,
    spread_pts: float = DEFAULT_SPREAD_PTS,
    n_rollouts: int = 80,
    horizon: int = 12,
    cvar_weight: float = 0.45,
    seed: int = 1337,
) -> Tuple[int, int, float, float]:
    """
    Depth-3 UCB1-Tuned MCTS selector for Légzsák (single opposite STOP pending).
    Returns:
      (phase_id, best_action_idx, target_rel_pts_from_entry, best_obj)
    phase_id:
      -1 = skip / do not place invalid stop inside buffer
       0 = Phase 0 Crash Airbag (target_rel_pts_from_entry < 0)
       1 = Phase 1 Profit-Lock Airbag (target_rel_pts_from_entry >= +20)
    """
    atr = atr_5m if atr_5m >= 20.0 else 80.0
    rebound_arm = max(45.0, 0.45 * atr)
    rebound_trail = max(18.0, 0.18 * atr)

    cands = np.empty(5, dtype=np.float64)
    invalid = np.zeros(5, dtype=np.int8)

    if peak_pilot_pts < profit_arm_pts:
        phase_id = 0
        cands[0] = -max(160.0, 1.60 * atr)
        cands[1] = -max(100.0, 1.00 * atr)
        cands[2] = -max(120.0, 1.22 * atr)
        cands[3] = -max(140.0, 1.42 * atr)
        if opp_zone_dist_pts > 20.0:
            z_d = opp_zone_dist_pts + 18.0
            if z_d < 105.0:
                z_d = 105.0
            elif z_d > 165.0:
                z_d = 165.0
            cands[4] = -z_d
        else:
            cands[4] = -max(130.0, 1.32 * atr)
        valid_cnt = 0
        for a in range(5):
            if cands[a] > cur_rel_pts - 25.0:
                invalid[a] = 1
            else:
                valid_cnt += 1
        if valid_cnt == 0:
            return -1, -1, 0.0, 0.0
    else:
        phase_id = 1
        if cur_rel_pts < 32.0:
            return -1, -1, 0.0, 0.0
        d0 = max(28.0, 0.30 * atr)
        d1 = max(38.0, 0.42 * atr)
        d2 = max(50.0, 0.56 * atr)
        d3 = max(62.0, 0.70 * atr)
        d4 = max(44.0, 0.48 * atr)
        ds = (d0, d1, d2, d3, d4)
        for a in range(5):
            lvl = max(20.0, peak_pilot_pts - ds[a])
            if lvl > cur_rel_pts - 12.0:
                lvl = cur_rel_pts - 12.0
            if lvl < 20.0:
                lvl = 20.0
            cands[a] = lvl
        valid_cnt = 5

    # 15s volatility derived from 5m ATR
    sigma_15s = (atr * 0.72) / math.sqrt(20.0)
    if sigma_15s < 4.0:
        sigma_15s = 4.0
    if is_shock == 1:
        sigma_15s *= 1.45

    hit_probs = np.empty(5, dtype=np.float64)
    for a in range(5):
        if invalid[a] == 1:
            hit_probs[a] = 1.0
        else:
            dist_from_cur = cur_rel_pts - cands[a]
            hit_probs[a] = first_passage_hit_prob(dist_from_cur, sigma_15s, 8.0)

    # Signed Radar drift per 15s step aligned to Pilot side
    sig_edge = (
        0.45 * (p_tcn_1m - 0.5)
        + 0.30 * (p_tcn_3m - 0.5)
        + 0.25 * (p_smc_3m - 0.5)
    ) * float(side)
    drift_mult = 1.30 if is_mom == 1 else 1.0
    drift_15s = sig_edge * sigma_15s * drift_mult
    p_jump = 0.08 if is_shock == 1 else 0.025
    jump_scale = sigma_15s * 2.4

    max_r = max(n_rollouts, 20)
    counts = np.zeros(5, dtype=np.int64)
    sum_r = np.zeros(5, dtype=np.float64)
    sum_r2 = np.zeros(5, dtype=np.float64)
    rewards = np.zeros((5, max_r), dtype=np.float64)
    path = np.empty(horizon + 1, dtype=np.float64)

    state = seed if seed != 0 else 1337
    total_pulls = 0
    for step_r in range(max_r):
        chosen_a = -1
        if step_r < 20:
            for off in range(5):
                ca = (step_r + off) % 5
                if invalid[ca] == 0:
                    chosen_a = ca
                    break
        else:
            best_ucb = -1e18
            log_t = math.log(float(total_pulls) + 1.0)
            for a in range(5):
                if invalid[a] == 1:
                    continue
                n_a = counts[a]
                if n_a == 0:
                    chosen_a = a
                    break
                m_a = sum_r[a] / n_a
                var_a = max(0.0, (sum_r2[a] / n_a) - m_a * m_a)
                v_a = var_a + math.sqrt(2.0 * log_t / n_a)
                c_min = v_a if v_a < 0.25 else 0.25
                ucb = m_a + (atr * 0.40) * math.sqrt((log_t / n_a) * c_min)
                if ucb > best_ucb:
                    best_ucb = ucb
                    chosen_a = a
        if chosen_a < 0:
            break

        path[0] = cur_rel_pts
        cur = cur_rel_pts
        for k in range(1, horizon + 1):
            t_shock, state = _rand_student_t4(state)
            step_move = drift_15s + (sigma_15s * 0.70710678) * t_shock
            uj, state = _rand_u01(state)
            if uj < p_jump:
                us, state = _rand_u01(state)
                sgn = 1.0 if us >= 0.5 else -1.0
                um, state = _rand_u01(state)
                step_move += sgn * jump_scale * (0.6 + 0.8 * um)
            cur += step_move
            path[k] = cur

        rel_lvl = cands[chosen_a]
        trig_step = -1
        for k in range(1, horizon + 1):
            if path[k] <= rel_lvl:
                trig_step = k
                break
        if trig_step < 0:
            rew = path[horizon] - spread_pts
        elif rel_lvl > 0.0:
            # Phase 1 Profit-Lock: pure HOLD_HEDGE
            rew = rel_lvl - spread_pts
        else:
            # Phase 0 Crash Airbag: LOCK_WITH_REBOUND_HARVEST (NO -20pt whipsaw cut)
            rew = _eval_legzsak_crash_rebound(
                path, trig_step, rel_lvl, horizon, spread_pts, rebound_arm, rebound_trail
            )

        idx_r = counts[chosen_a]
        if idx_r < max_r:
            rewards[chosen_a, idx_r] = rew
        counts[chosen_a] += 1
        sum_r[chosen_a] += rew
        sum_r2[chosen_a] += rew * rew
        total_pulls += 1

    best_a = -1
    best_obj = -1e18
    for a in range(5):
        if invalid[a] == 1 or counts[a] <= 0:
            continue
        mean_a, cvar_a = _cvar95_inplace(rewards[a], counts[a])
        noise_pen = 0.0
        if phase_id == 0 and hit_probs[a] > 0.30:
            noise_pen = (hit_probs[a] - 0.30) * spread_pts * 4.0
        obj = mean_a + cvar_weight * cvar_a - noise_pen
        if obj > best_obj:
            best_obj = obj
            best_a = a

    if best_a < 0:
        return -1, -1, 0.0, 0.0
    return phase_id, best_a, cands[best_a], best_obj


@njit(cache=False)
def sim_single_trade_legzsak_1s(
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
    is_mom: int,
    legzsak_mode: int,
    pilot_tp_pts: float,
    pilot_sl_pts: float,
    pilot_c_sec: int,
    pilot_c_pts: float,
    pilot_max_h: int,
    profit_arm_pts: float = DEFAULT_PROFIT_ARM_PTS,
    lot_size: float = LOT_SIZE,
    mcts_refresh_sec: int = 15,
    extra_slip_per_side: float = 0.0,
    mcts_rollouts: int = 80,
) -> Tuple[float, float, float, float, float, int, int, int, int, int]:
    """
    Simulate ONE Pilot trade on 1s OHLC bars with at most 1 Légzsák opposite STOP pending.
    Strict 1s pessimistic ordering inside loop j:
      1) Check existing pending trigger BEFORE updating peak or moving pending.
      2) Manage triggered Légzsák (Crash: rebound harvest only, NO -20pt whipsaw cut; Profit-Lock: HOLD_HEDGE).
      3) Check Pilot's own exit (SL before C before TP before timeout).
      4) Update peak_pilot_pts and arm/trail pending ONLY if not sh_open and triggers_used == 0.

    Returns:
      (combined_usd, pilot_usd, legzsak_usd, min_adv_pts, peak_pilot_pts,
       trig_crash, trig_profit_lock, rebound_harvests, exit_ts, manual_closed_by_wm)
    """
    n_s1 = len(s1_ts)
    t_ent = s1_ts[i_ent]
    entry_px = (ask_last[i_ent] + extra_slip_per_side) if side == 1 else (bid_last[i_ent] - extra_slip_per_side)
    spread_pts = max(0.5, ask_last[i_ent] - bid_last[i_ent])
    atr_eff = atr if atr >= 20.0 else 80.0
    rebound_arm = max(45.0, 0.45 * atr_eff)
    rebound_trail = max(18.0, 0.18 * atr_eff)

    pend_active = False
    pend_price = 0.0
    pend_rel = -1e9
    triggers_used = 0
    sh_open = False
    sh_is_profit_lock = False
    sh_entry_px = 0.0
    sh_best_fav = 0.0
    sh_arm_bar = -1
    sh_realized_pts = 0.0
    trig_crash = 0
    trig_profit_lock = 0
    rebound_harvests = 0
    next_mcts_ts = t_ent
    crossed_80_once = False

    # Initial Crash Airbag pending at entry (modes 1, 3, 4)
    if legzsak_mode == MODE_KATASZTROFA_120 or legzsak_mode == MODE_DUPLA_HEUR:
        d0 = min(160.0, max(110.0, 1.20 * atr_eff))
        pend_rel = -d0
        pend_price = (entry_px + pend_rel) if side == 1 else (entry_px - pend_rel)
        pend_active = True
    elif legzsak_mode == MODE_MCTS_LEGZSAK:
        ph, _, t_rel, _ = mcts_choose_legzsak_nb(
            0.0, 0.0, atr_eff, side, opp_zone_dist_pts, p_tcn_1m, p_tcn_3m, p_smc_3m,
            is_shock, is_mom, profit_arm_pts, spread_pts, mcts_rollouts, 12, 0.45, 1337 + i_ent,
        )
        if ph == 0 and t_rel <= -25.0:
            pend_rel = t_rel
            pend_price = (entry_px + pend_rel) if side == 1 else (entry_px - pend_rel)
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
        if side == 1:
            p_adv_px = bid_min[j]
            p_fav_px = bid_max[j]
            p_close_px = bid_last[j]
            p_cur_pts = p_close_px - entry_px
            p_adv_pts = p_adv_px - entry_px
            p_fav_pts = p_fav_px - entry_px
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
            sh_hit_px = ask_max[j]
            sh_adv_px = bid_min[j]
            sh_fav_px = bid_max[j]
            sh_close_px = bid_last[j]

        if p_adv_pts < min_adv_pts:
            min_adv_pts = p_adv_pts

        # 1) Check existing pending trigger BEFORE updating peak or moving pending!
        if pend_active and (not sh_open) and triggers_used == 0:
            hit = (sh_hit_px <= pend_price) if side == 1 else (sh_hit_px >= pend_price)
            if hit:
                pend_active = False
                sh_open = True
                triggers_used = 1
                if side == 1:
                    sh_entry_px = min(pend_price, bid_last[j]) - extra_slip_per_side
                    sh_rel_at_trig = sh_entry_px - entry_px
                else:
                    sh_entry_px = max(pend_price, ask_last[j]) + extra_slip_per_side
                    sh_rel_at_trig = entry_px - sh_entry_px
                sh_is_profit_lock = sh_rel_at_trig > 0.0
                if sh_is_profit_lock:
                    trig_profit_lock += 1
                else:
                    trig_crash += 1
                sh_best_fav = 0.0
                sh_arm_bar = -1

        # 2) Manage triggered Légzsák (Crash: rebound harvest only, NO -20pt whipsaw cut; Profit-Lock: HOLD_HEDGE)
        if sh_open and (not sh_is_profit_lock):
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
                if sh_arm_bar < 0 and sh_best_fav >= rebound_arm:
                    sh_arm_bar = j

            if sh_arm_bar >= 0:
                trail_lvl = sh_best_fav - rebound_trail
                if j == sh_arm_bar:
                    # Strictly pessimistic on the exact arm bar: use bar close only!
                    if sh_cur_pts <= trail_lvl:
                        sh_realized_pts += (sh_cur_pts - extra_slip_per_side)
                        sh_open = False
                        rebound_harvests += 1
                else:
                    if sh_adv_pts <= trail_lvl:
                        sh_realized_pts += (trail_lvl - extra_slip_per_side)
                        sh_open = False
                        rebound_harvests += 1
                    elif sh_cur_pts <= trail_lvl:
                        sh_realized_pts += (sh_cur_pts - extra_slip_per_side)
                        sh_open = False
                        rebound_harvests += 1

        # 3) Check Pilot's own exit (SL before C before TP before timeout)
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
            pend_active = False
            if sh_open:
                if side == 1:
                    sh_realized_pts += (sh_entry_px - ask_last[j]) - extra_slip_per_side
                else:
                    sh_realized_pts += (bid_last[j] - sh_entry_px) - extra_slip_per_side
                sh_open = False
            break

        # 4) Update peak_pilot_pts and arm/trail pending ONLY if not sh_open and triggers_used == 0
        if p_fav_pts > peak_pilot_pts:
            peak_pilot_pts = p_fav_pts

        if (not sh_open) and triggers_used == 0:
            if legzsak_mode == MODE_NYERO_80 or legzsak_mode == MODE_DUPLA_HEUR:
                if peak_pilot_pts >= profit_arm_pts and p_cur_pts >= 32.0:
                    d_tr = max(42.0, 0.42 * atr_eff)
                    cand_rel = max(20.0, peak_pilot_pts - d_tr)
                    if cand_rel > p_cur_pts - 12.0:
                        cand_rel = p_cur_pts - 12.0
                    if cand_rel >= 20.0:
                        if (not pend_active) or (cand_rel > pend_rel + 3.0):
                            pend_rel = cand_rel
                            pend_price = (entry_px + pend_rel) if side == 1 else (entry_px - pend_rel)
                            pend_active = True

            elif legzsak_mode == MODE_MCTS_LEGZSAK:
                just_crossed = (not crossed_80_once) and (peak_pilot_pts >= profit_arm_pts)
                if just_crossed:
                    crossed_80_once = True
                if just_crossed or ts_j >= next_mcts_ts:
                    next_mcts_ts = ts_j + mcts_refresh_sec
                    cur_spd = max(0.5, ask_last[j] - bid_last[j])
                    ph, _, cand_rel, _ = mcts_choose_legzsak_nb(
                        p_cur_pts, peak_pilot_pts, atr_eff, side, opp_zone_dist_pts,
                        p_tcn_1m, p_tcn_3m, p_smc_3m, is_shock, is_mom,
                        profit_arm_pts, cur_spd, mcts_rollouts, 12, 0.45, 1337 + j,
                    )
                    if ph == 0:
                        # Phase 0: never widen loss floor, only tighten if p_cur_pts >= -20 and >= 25pt buffer
                        if p_cur_pts >= -20.0 and cand_rel <= p_cur_pts - 25.0:
                            if (not pend_active) or (cand_rel > pend_rel + 3.0):
                                pend_rel = cand_rel
                                pend_price = (entry_px + pend_rel) if side == 1 else (entry_px - pend_rel)
                                pend_active = True
                    elif ph == 1:
                        # Phase 1: transition pending above entry (>= +20pt) and trail monotonically
                        if cand_rel >= 20.0 and cand_rel <= p_cur_pts - 12.0:
                            if (not pend_active) or (cand_rel > pend_rel + 3.0):
                                pend_rel = cand_rel
                                pend_price = (entry_px + pend_rel) if side == 1 else (entry_px - pend_rel)
                                pend_active = True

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
    legzsak_usd = sh_realized_pts * lot_size
    combined_usd = pilot_usd + legzsak_usd
    return (
        combined_usd,
        pilot_usd,
        legzsak_usd,
        min_adv_pts,
        peak_pilot_pts,
        trig_crash,
        trig_profit_lock,
        rebound_harvests,
        exit_ts,
        0,  # manual_positions_closed_by_wingman ALWAYS 0!
    )


def _summ_legzsak(res_list: List[Tuple], days: float, base_net: float = 0.0) -> Dict[str, Any]:
    if not res_list:
        return {
            "n": 0, "tpd": 0.0, "net": 0.0, "delta_vs_nolegzsak": 0.0, "pf": 0.0, "wr": 0.0,
            "maxdd": 0.0, "cvar95_usd": 0.0, "worst_usd": 0.0,
            "crash_saves": 0, "crash_total": 0,
            "profit_giveback_saves": 0, "profit_peak_total": 0,
            "trig_crash": 0, "trig_profit": 0, "harvests": 0, "manual_closed": 0,
        }
    arr = np.array([r[0] for r in res_list], dtype=np.float64)
    min_adv = np.array([r[3] for r in res_list], dtype=np.float64)
    peak_p = np.array([r[4] for r in res_list], dtype=np.float64)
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
    crash_mask = min_adv <= -140.0
    crash_saves = int(np.sum(crash_mask & (arr > -1.75)))
    peak_mask = peak_p >= 85.0
    profit_saves = int(np.sum(peak_mask & (arr > 0.15)))
    net = float(arr.sum())
    return {
        "n": int(len(arr)),
        "tpd": round(len(arr) / max(days, 1.0), 2),
        "net": round(net, 2),
        "delta_vs_nolegzsak": round(net - base_net, 2),
        "pf": round(pf, 3),
        "wr": round(100.0 * float(np.mean(arr > 0)), 1),
        "maxdd": round(maxdd, 2),
        "cvar95_usd": round(cvar95, 3),
        "worst_usd": round(float(np.min(arr)), 3),
        "crash_saves": crash_saves,
        "crash_total": int(np.sum(crash_mask)),
        "profit_giveback_saves": profit_saves,
        "profit_peak_total": int(np.sum(peak_mask)),
        "trig_crash": int(sum(r[5] for r in res_list)),
        "trig_profit": int(sum(r[6] for r in res_list)),
        "harvests": int(sum(r[7] for r in res_list)),
        "manual_closed": int(sum(r[9] for r in res_list)),
    }


def _run_slice(
    s1: Dict[str, np.ndarray],
    sc: Dict[str, Any],
    close_px_5m: np.ndarray,
    zones_5m: np.ndarray,
    t_lo: int,
    t_hi: int,
    days: float,
    profile: str,
    extra_slip: float = 0.0,
) -> Dict[str, Dict[str, Any]]:
    cts_all = sc["close_ts"]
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

    entries: List[Tuple[int, int, float, float, float, float, float, int, int, int]] = []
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
            i_ent, side, atr, float(opp_z_all[bi]),
            float(sc["tcn_p4"][bi, 0]), float(sc["tcn_p4"][bi, 2]), float(sc["smc_p4"][bi, 2]),
            int(sc["is_shock"][bi]), is_mom, max_h,
        ))
        next_free = int(s1_ts[i_ent]) + 30

    if profile == "PILOT_MANUAL_NO_SL":
        tp_pts, sl_pts, c_sec, c_pts, force_h = 220.0, 500.0, 0, 0.0, 1200
    else:
        tp_pts, sl_pts, c_sec, c_pts, force_h = 120.0, 180.0, 120, 70.0, 0

    out: Dict[str, Dict[str, Any]] = {}
    base_net = 0.0
    for mode in (MODE_NO_LEGZSAK, MODE_KATASZTROFA_120, MODE_NYERO_80, MODE_DUPLA_HEUR, MODE_MCTS_LEGZSAK):
        results = []
        busy_until = -1
        for (i_ent, side, atr, opp_z, pt1, pt3, ps3, ish, is_mom, mh) in entries:
            if int(s1_ts[i_ent]) < busy_until:
                continue
            r = sim_single_trade_legzsak_1s(
                s1_ts, bid_last, ask_last, bid_min, bid_max, ask_min, ask_max,
                i_ent, side, atr, opp_z, pt1, pt3, ps3, ish, is_mom, mode,
                tp_pts, sl_pts, c_sec, c_pts, force_h if force_h > 0 else mh,
                DEFAULT_PROFIT_ARM_PTS, LOT_SIZE, 15, extra_slip, 80,
            )
            results.append(r)
            busy_until = int(r[8])
        sm = _summ_legzsak(results, days, base_net if mode != MODE_NO_LEGZSAK else 0.0)
        if mode == MODE_NO_LEGZSAK:
            base_net = sm["net"]
            sm["delta_vs_nolegzsak"] = 0.0
        out[MODE_NAMES[mode]] = sm
    return out


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) Measure MCTS Légzsák latency after JIT warmup
    _ = mcts_choose_legzsak_nb(0.0, 0.0, 100.0, 1, 55.0, 0.56, 0.55, 0.52, 0, 1, 80.0, 5.0, 80, 12, 0.45, 42)
    tl0 = time.perf_counter()
    n_lat = 200
    for k in range(n_lat):
        _ = mcts_choose_legzsak_nb(0.0, 0.0, 100.0, 1, 55.0, 0.56, 0.55, 0.52, 0, 1, 80.0, 5.0, 80, 12, 0.45, 42 + k)
    mcts_ms = (time.perf_counter() - tl0) * 1000.0 / n_lat
    print(f"[MCTS LEGZSAK LATENCY] {mcts_ms:.3f} ms / decision (80 rollouts, 12x15s, Student-t4 + Jump-Diff)", flush=True)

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

    # Warm up simulator JIT
    _ = sim_single_trade_legzsak_1s(
        apr_spd5["ts"][:500], apr_spd5["bid_last"][:500], apr_spd5["ask_last"][:500],
        apr_spd5["bid_min"][:500], apr_spd5["bid_max"][:500], apr_spd5["ask_min"][:500], apr_spd5["ask_max"][:500],
        0, 1, 100.0, 50.0, 0.55, 0.54, 0.52, 0, 1, MODE_MCTS_LEGZSAK, 220.0, 500.0, 0, 0.0, 300,
    )

    report: Dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "mcts_latency_ms": round(mcts_ms, 3),
        "profiles": {},
    }

    for profile in ("PILOT_MANUAL_NO_SL", "LAB_E_WINGMAN"):
        print(f"\n=== LAB-F2 (LEGZSAK) PROFILE: {profile} ===", flush=True)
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
                    f"    {mname:20s} | n={m['n']:3d} | net=${m['net']:+6.2f} (d=${m['delta_vs_nolegzsak']:+6.2f}) | "
                    f"PF={m['pf']:.3f} | WR={m['wr']:4.1f}% | DD=${m['maxdd']:5.2f} | CVaR95=${m['cvar95_usd']:+6.3f} | "
                    f"Worst=${m['worst_usd']:+6.3f} | CrSave={m['crash_saves']}/{m['crash_total']} | "
                    f"PrSave={m['profit_giveback_saves']}/{m['profit_peak_total']} | "
                    f"TC={m['trig_crash']} TP={m['trig_profit']} Harv={m['harvests']} | ManClosed={m['manual_closed']}",
                    flush=True,
                )

    report["elapsed_sec"] = round(time.time() - t0, 2)
    out_json = MODELS_DIR / "lab_f2_legzsak_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_json} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
