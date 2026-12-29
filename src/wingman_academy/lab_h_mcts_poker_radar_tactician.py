#!/usr/bin/env python3
"""
lab_h_mcts_poker_radar_tactician.py — LAB-H: Poker/Chess MCTS + Live 1m Radar + Tremor/Doji
Post-Entry Management Benchmark on 167M Real IC Markets 1s Ticks.

Compares 4 strictly leak-free post-entry management policies on top of LAB-G's 1m rolling
Radar `LGBM_PILOT_TREE + PB_025_1M_CLOCK` (and tests X32 vs X36 with +4 Tremor/Doji features):
  - V0_BASELINE_LAB_G       : Exact LAB-G exit (TP=+$1.20, SL=-$1.80, C=-$0.70@120s, 360s/900s)
  - V1_POKER_NO_GREED       : Live 1m Radar/Tremor harvest (+$0.28..+$1.19), early fold (-$0.30+),
                              and momentum ratchet (to +$1.65 in clean low-tremor momentum)
  - V2_MCTS_EV_POKER        : Student-t(4) MCTS stopping evaluator (48 rollouts) at every 1m close
                              choosing EXIT_NOW vs TIGHT_RATCHET vs HOLD_RUN with CVaR95 penalty
  - V3_COURAGE_2LEG_RAID    : V1 defense + Pattern A (+20pt/60s) / Pattern B (-15pt->+5pt/90s)
                              2nd 0.01 leg ONLY in clean low-tremor momentum (cap <= -$1.80)

Strict zero-leakage chronological splits:
  - CAL_TRAIN     : 2026-04-01 .. 2026-06-30 (15m label purge) -> fits LGBM_PILOT_TREE
  - Embargo 1     : 2026-07-01 .. 2026-07-03 (dropped)
  - CAL_VAL_JUL   : 2026-07-04 .. 2026-07-31 (28d) -> selects ONLY p_cut
  - Embargo 2     : 2026-08-01 .. 2026-08-03 (dropped)
  - OOS_AUG_OCT   : 2026-08-04 .. 2026-10-29 (87d, blind, pre2026 frozen models)
  - OOS_AUG_OCT_S1: +$1.00/side slippage stress (blind)
  - OOS_NOV       : November 870 MB (blind, pre_nov2026 frozen models)
  - OOS_DEC       : December LIVE_L2 (blind, pre_nov2026 frozen models)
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

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from numba import njit

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v9_guerrilla.features import resample_1s_to_5m_bars
from wingman_academy import (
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
from wingman_academy.lab_f_mcts_rearguard_shield import _cvar95_inplace, _rand_student_t4
from wingman_academy.lab_g_pilot_radar_clone_1m import (
    SYM_FEATURE_NAMES,
    build_candidates_and_sym_features,
    label_candidate_outcomes_1s,
    score_1m_rolling_radar,
)
from wingman_academy.tremor_doji import compute_1m_series_tremor_doji

X36_FEATURE_NAMES: Tuple[str, ...] = SYM_FEATURE_NAMES + (
    "tremor_score",
    "doji_score",
    "whip_1m_score",
    "osc_1m_score",
)


def enrich_scores_with_tremor(s1: Dict[str, np.ndarray], sc: Dict[str, Any]) -> Dict[str, Any]:
    """Attach strictly causal 1m Tremor/Doji series + precomputed scalar edges for Numba."""
    ts = s1["ts"].astype(np.int64)
    mid = 0.5 * (s1["bid_last"] + s1["ask_last"])
    df_m1 = resample_1s_to_5m_bars(ts.astype(np.float64), mid, bar_sec=60, drop_incomplete_last=True)
    td = compute_1m_series_tremor_doji(df_m1, sc["close_ts"], sc["atr"])
    out = dict(sc)
    out["tremor_score"] = td["tremor_score"]
    out["doji_score"] = td["doji_score"]
    out["whip_1m_score"] = td["whip_1m_score"]
    out["osc_1m_score"] = td["osc_1m_score"]
    out["t_mean_dir"] = np.mean(sc["tcn_p6"] - 0.5, axis=1).astype(np.float64)
    out["s_mean_dir"] = np.mean(sc["smc_p4"] - 0.5, axis=1).astype(np.float64)
    return out


def build_x36(sc: Dict[str, Any], idx_c: np.ndarray, X32: np.ndarray) -> np.ndarray:
    extra = np.column_stack([
        sc["tremor_score"][idx_c],
        sc["doji_score"][idx_c],
        sc["whip_1m_score"][idx_c],
        sc["osc_1m_score"][idx_c],
    ]).astype(np.float32)
    return np.hstack([X32, extra]).astype(np.float32)


@njit(cache=False)
def _mcts_eval_checkpoint_nb(
    cur_pts: float,
    stop_pts: float,
    atr: float,
    tremor_now: float,
    t_edge_now: float,
    s_edge_now: float,
    is_mom: int,
    rem_steps: int,
    extra_slip: float,
    seed: int,
) -> int:
    """
    Fast Student-t(4) MCTS stopping evaluator comparing:
      0 = EXIT_NOW (cur_pts - extra_slip)
      1 = TIGHT_RATCHET (stop at max(-90, cur_pts - 28), TP=120)
      2 = HOLD_RUN (stop at stop_pts, TP=165 if mom else 120)
    Under objective E[PnL] - 0.35 * |CVaR95_drop|.
    """
    n_steps = rem_steps if rem_steps >= 1 else 1
    if n_steps > 12:
        n_steps = 12
    n_roll = 48
    sigma_1m = atr * 0.45
    if sigma_1m < 10.0:
        sigma_1m = 10.0
    sigma_1m = sigma_1m * (1.0 + 0.60 * tremor_now)
    drift_1m = (0.60 * t_edge_now + 0.40 * s_edge_now) * sigma_1m * 1.4

    exit_val = cur_pts - extra_slip

    tight_stop = cur_pts - 28.0
    if tight_stop < -90.0:
        tight_stop = -90.0
    if tight_stop < stop_pts:
        tight_stop = stop_pts
    # Ensure tight_stop stays causally below cur_pts
    if tight_stop > cur_pts - 6.0:
        tight_stop = cur_pts - 6.0

    tp_hold = 165.0 if is_mom == 1 else 120.0
    tp_tight = 120.0

    r_tight = np.empty(n_roll, dtype=np.float64)
    r_hold = np.empty(n_roll, dtype=np.float64)
    state = seed if seed != 0 else 4242

    for k in range(n_roll):
        p_t = cur_pts
        p_h = cur_pts
        done_t = False
        done_h = False
        val_t = cur_pts
        val_h = cur_pts
        for _ in range(n_steps):
            z, state = _rand_student_t4(state)
            step = drift_1m + sigma_1m * z
            if not done_t:
                p_t += step
                if p_t <= tight_stop:
                    val_t = tight_stop - extra_slip
                    done_t = True
                elif p_t >= tp_tight:
                    val_t = tp_tight - extra_slip
                    done_t = True
            if not done_h:
                p_h += step
                if p_h <= stop_pts:
                    val_h = stop_pts - extra_slip
                    done_h = True
                elif p_h >= tp_hold:
                    val_h = tp_hold - extra_slip
                    done_h = True
            if done_t and done_h:
                break
        if not done_t:
            val_t = p_t - extra_slip
        if not done_h:
            val_h = p_h - extra_slip
        r_tight[k] = val_t
        r_hold[k] = val_h

    sum_t = 0.0
    sum_h = 0.0
    for k in range(n_roll):
        sum_t += r_tight[k]
        sum_h += r_hold[k]
    mean_t = sum_t / float(n_roll)
    mean_h = sum_h / float(n_roll)

    # CVaR95 drop relative to current floating PnL (downside risk of NOT exiting now)
    drop_t = np.empty(n_roll, dtype=np.float64)
    drop_h = np.empty(n_roll, dtype=np.float64)
    for k in range(n_roll):
        d1 = r_tight[k] - cur_pts
        drop_t[k] = d1 if d1 < 0.0 else 0.0
        d2 = r_hold[k] - cur_pts
        drop_h[k] = d2 if d2 < 0.0 else 0.0
    _, cvar_t = _cvar95_inplace(drop_t, n_roll)
    _, cvar_h = _cvar95_inplace(drop_h, n_roll)

    obj_exit = exit_val
    obj_tight = mean_t - 0.35 * abs(cvar_t)
    obj_hold = mean_h - 0.35 * abs(cvar_h)

    if obj_exit > obj_tight and obj_exit > obj_hold:
        return 0
    if obj_tight >= obj_hold:
        return 1
    return 2


@njit(cache=False)
def _eval_one_poker_trade_1s(
    s1_ts: np.ndarray,
    bid_last: np.ndarray,
    ask_last: np.ndarray,
    bid_min: np.ndarray,
    bid_max: np.ndarray,
    ask_min: np.ndarray,
    ask_max: np.ndarray,
    sc_close_ts: np.ndarray,
    sc_t_mean_dir: np.ndarray,
    sc_s_mean_dir: np.ndarray,
    sc_tremor: np.ndarray,
    sc_is_shock: np.ndarray,
    i0: int,
    m_start: int,
    side: int,
    atr: float,
    is_mom: int,
    variant: int,  # 0=V0_BASE, 1=V1_NO_GREED, 2=V2_MCTS_EV, 3=V3_COURAGE_2LEG
    lot_size: float = LOT_SIZE,
    extra_slip_per_side: float = 0.0,
    max_spread_usd: float = 10.0,
    max_gap_sec: int = 60,
) -> Tuple[int, float, int, int, int]:
    """
    Strictly causal 1s pessimistic execution with live 1m Radar & Tremor checkpoints.
    `m_ptr` advances ONLY when `s1_ts[j] > sc_close_ts[m_ptr]`.
    Returns: (filled, net_usd, exit_ts, legs_filled, exit_code)
      exit_code: 0=SL, 1=C_CUT, 2=TP, 3=TIMEOUT, 4=HARVEST, 5=EARLY_FOLD, 6=MCTS_EXIT, 7=GAP
    """
    n_s1 = len(s1_ts)
    n_sc = len(sc_close_ts)
    if i0 >= n_s1:
        return 0, 0.0, -1, 0, -1
    if (ask_last[i0] - bid_last[i0]) > max_spread_usd:
        return 0, 0.0, -1, 0, -1

    atr_eff = atr if atr >= 20.0 else 90.0
    pb_pts = 0.25 * atr_eff
    if pb_pts < 15.0:
        pb_pts = 15.0
    elif pb_pts > 60.0:
        pb_pts = 60.0

    m0 = 0.5 * (bid_last[i0] + ask_last[i0])
    dl = s1_ts[i0] + 120
    found = False
    i_ent = i0
    j = i0 + 1
    while j < n_s1 and s1_ts[j] <= dl:
        if s1_ts[j] - s1_ts[j - 1] > max_gap_sec:
            break
        if (0.5 * (bid_last[j] + ask_last[j]) - m0) * side <= -pb_pts:
            if (ask_last[j] - bid_last[j]) <= 12.0:
                i_ent = j
                found = True
                break
        j += 1
    if not found:
        return 0, 0.0, -1, 0, -1

    t_ent = s1_ts[i_ent]
    ent1 = (ask_last[i_ent] + extra_slip_per_side) if side == 1 else (bid_last[i_ent] - extra_slip_per_side)
    max_h = 900 if is_mom == 1 else 360

    # Fast exact LAB-G baseline
    if variant == 0:
        c_done = False
        j = i_ent + 1
        while j < n_s1:
            if s1_ts[j] - s1_ts[j - 1] > max_gap_sec:
                px_c = bid_last[j - 1] if side == 1 else ask_last[j - 1]
                return 1, ((px_c - ent1) * side - extra_slip_per_side) * lot_size, s1_ts[j - 1], 1, 7
            dt = s1_ts[j] - t_ent
            if side == 1:
                adv_pts = bid_min[j] - ent1
                fav_pts = bid_max[j] - ent1
                cur_pts = bid_last[j] - ent1
            else:
                adv_pts = ent1 - ask_max[j]
                fav_pts = ent1 - ask_min[j]
                cur_pts = ent1 - ask_last[j]
            if adv_pts <= -180.0:
                return 1, (-180.0 - extra_slip_per_side) * lot_size, s1_ts[j], 1, 0
            if (not c_done) and dt >= 120:
                c_done = True
                if cur_pts <= -70.0:
                    return 1, (cur_pts - extra_slip_per_side) * lot_size, s1_ts[j], 1, 1
            if fav_pts >= 120.0:
                return 1, (120.0 - extra_slip_per_side) * lot_size, s1_ts[j], 1, 2
            if dt >= max_h:
                return 1, (cur_pts - extra_slip_per_side) * lot_size, s1_ts[j], 1, 3
            j += 1
        return 1, 0.0, s1_ts[-1], 1, 3

    # Advance causal Radar pointer to first bar strictly AFTER entry time
    m_ptr = m_start
    while m_ptr < n_sc and sc_close_ts[m_ptr] <= t_ent:
        m_ptr += 1

    # Maintain latest ALREADY-CLOSED causal Radar state (initialized from entry bar m_start!)
    last_t_edge = sc_t_mean_dir[m_start] * float(side)
    last_s_edge = sc_s_mean_dir[m_start] * float(side)
    last_tremor = float(sc_tremor[m_start])
    last_shock = int(sc_is_shock[m_start])

    c_done = False
    peak_pts = 0.0
    stop_pts = -180.0
    tp_pts = 165.0 if (is_mom == 1 and last_tremor < 0.45 and last_t_edge > 0.015) else 120.0

    # 2nd-leg state for V3_COURAGE_2LEG_RAID
    has_l2 = False
    ent2 = 0.0
    saw_b_dip = False
    min_pts = 0.0
    stop_usd = -1.80
    peak_usd = 0.0

    j = i_ent + 1
    while j < n_s1:
        if s1_ts[j] - s1_ts[j - 1] > max_gap_sec:
            px_c = bid_last[j - 1] if side == 1 else ask_last[j - 1]
            u = ((px_c - ent1) * side - extra_slip_per_side) * lot_size
            if has_l2:
                u += ((px_c - ent2) * side - extra_slip_per_side) * lot_size
            return 1, u, s1_ts[j - 1], 2 if has_l2 else 1, 7

        dt = s1_ts[j] - t_ent
        if side == 1:
            adv1 = bid_min[j] - ent1
            fav1 = bid_max[j] - ent1
            cur1 = bid_last[j] - ent1
            if has_l2:
                adv2 = bid_min[j] - ent2
                fav2 = bid_max[j] - ent2
                cur2 = bid_last[j] - ent2
            else:
                adv2 = 0.0
                fav2 = 0.0
                cur2 = 0.0
        else:
            adv1 = ent1 - ask_max[j]
            fav1 = ent1 - ask_min[j]
            cur1 = ent1 - ask_last[j]
            if has_l2:
                adv2 = ent2 - ask_max[j]
                fav2 = ent2 - ask_min[j]
                cur2 = ent2 - ask_last[j]
            else:
                adv2 = 0.0
                fav2 = 0.0
                cur2 = 0.0

        n_legs = 2 if has_l2 else 1
        adv_u = (adv1 + adv2) * lot_size
        fav_u = (fav1 + fav2) * lot_size
        cur_u = (cur1 + cur2) * lot_size
        cur_avg_pts = 0.5 * (cur1 + cur2) if has_l2 else cur1

        # 1) Pessimistic SL / locked ratchet checked FIRST
        if variant == 3 and has_l2:
            if adv_u <= stop_usd:
                return 1, stop_usd - 2.0 * extra_slip_per_side * lot_size, s1_ts[j], 2, 0
        else:
            if adv1 <= stop_pts:
                return 1, (stop_pts - extra_slip_per_side) * lot_size, s1_ts[j], 1, 0

        # 2) Early Pattern C check @ 120s
        if (not c_done) and dt >= 120:
            c_done = True
            if variant == 3 and has_l2:
                if cur_u <= -0.70:
                    return 1, cur_u - 2.0 * extra_slip_per_side * lot_size, s1_ts[j], 2, 1
            else:
                if cur1 <= -70.0:
                    return 1, (cur1 - extra_slip_per_side) * lot_size, s1_ts[j], 1, 1

        # 3) TP check
        if variant == 3 and has_l2:
            tp_u = tp_pts * lot_size * 1.45  # Scale basket target moderately for 2 legs
            if fav_u >= tp_u:
                return 1, tp_u - 2.0 * extra_slip_per_side * lot_size, s1_ts[j], 2, 2
        else:
            if fav1 >= tp_pts:
                return 1, (tp_pts - extra_slip_per_side) * lot_size, s1_ts[j], 1, 2

        # 4) Timeout
        if dt >= max_h:
            return 1, cur_u - n_legs * extra_slip_per_side * lot_size, s1_ts[j], n_legs, 3

        # 5) Strictly causal 1m Radar & Tremor checkpoint (only when s1_ts[j] > sc_close_ts[m_ptr])
        new_ckpt = False
        while m_ptr < n_sc and s1_ts[j] > sc_close_ts[m_ptr]:
            last_t_edge = sc_t_mean_dir[m_ptr] * float(side)
            last_s_edge = sc_s_mean_dir[m_ptr] * float(side)
            last_tremor = float(sc_tremor[m_ptr])
            last_shock = int(sc_is_shock[m_ptr])
            m_ptr += 1
            new_ckpt = True

        if new_ckpt:
            # Update dynamic momentum TP
            if variant in (1, 3):
                if is_mom == 1 and last_tremor < 0.45 and last_t_edge > 0.015:
                    tp_pts = 165.0
                else:
                    tp_pts = 120.0

            if dt >= 45:
                if variant in (1, 3):
                    # No-Greed Danger Harvest (+$0.28..+$1.19 for 1 leg, or >= +$0.28 basket)
                    danger = (last_tremor >= 0.65) or (last_shock == 1) or (last_t_edge <= 0.0 and last_s_edge <= 0.0)
                    if variant == 3 and has_l2:
                        if cur_u >= 0.28 and danger:
                            return 1, cur_u - 2.0 * extra_slip_per_side * lot_size, s1_ts[j], 2, 4
                        if dt >= 60 and cur_u <= -0.30 and (last_t_edge < -0.012 and last_s_edge < -0.008):
                            return 1, cur_u - 2.0 * extra_slip_per_side * lot_size, s1_ts[j], 2, 5
                    else:
                        if cur1 >= 28.0 and danger:
                            return 1, (cur1 - extra_slip_per_side) * lot_size, s1_ts[j], 1, 4
                        if dt >= 60 and cur1 <= -30.0 and (last_t_edge < -0.012 and last_s_edge < -0.008):
                            return 1, (cur1 - extra_slip_per_side) * lot_size, s1_ts[j], 1, 5
                elif variant == 2:
                    rem_s = int((max_h - dt) // 60) + 1
                    act = _mcts_eval_checkpoint_nb(
                        cur1, stop_pts, atr_eff, last_tremor,
                        last_t_edge, last_s_edge, is_mom, rem_s,
                        extra_slip_per_side, 7001 + i_ent + dt,
                    )
                    if act == 0:
                        return 1, (cur1 - extra_slip_per_side) * lot_size, s1_ts[j], 1, 6
                    elif act == 1:
                        cand_s = cur1 - 28.0
                        if cand_s > cur1 - 12.0:
                            cand_s = cur1 - 12.0
                        if cand_s > stop_pts:
                            stop_pts = cand_s

        # 6) Courage 2nd leg (V3 ONLY, clean low-tremor momentum + aligned Radar)
        if variant == 3 and (not has_l2) and is_mom == 1 and last_tremor < 0.45 and last_t_edge > 0.0 and last_s_edge > 0.0:
            pat_a = (dt <= 60) and (cur1 >= 20.0)
            if dt <= 90 and cur1 <= -15.0:
                saw_b_dip = True
            pat_b = saw_b_dip and (dt <= 90) and (cur1 >= 5.0)
            if pat_a or pat_b:
                if (ask_last[j] - bid_last[j]) <= 12.0:
                    has_l2 = True
                    ent2 = (ask_last[j] + extra_slip_per_side) if side == 1 else (bid_last[j] - extra_slip_per_side)
                    # Cap total basket risk strictly <= -$1.80
                    stop_usd = -1.80

        # 7) Update peak & ratchet locks AFTER all checks
        if fav1 > peak_pts:
            peak_pts = fav1
        if adv1 < min_pts:
            min_pts = adv1
        if fav_u > peak_usd:
            peak_usd = fav_u

        if variant in (1, 3):
            if peak_pts >= 80.0 and stop_pts < 35.0:
                stop_pts = 35.0
            if is_mom == 1 and last_tremor < 0.45 and peak_pts >= 95.0:
                tr = peak_pts - 40.0
                if tr > stop_pts:
                    stop_pts = tr
            if variant == 3 and has_l2:
                if peak_usd >= 0.70 and stop_usd < 0.05:
                    stop_usd = 0.05
                if peak_usd >= 1.15:
                    tr_u = peak_usd - 0.55
                    if tr_u > stop_usd:
                        stop_usd = tr_u
        elif variant == 2:
            if peak_pts >= 85.0 and stop_pts < 35.0:
                stop_pts = 35.0

        j += 1

    return 1, 0.0, s1_ts[-1], 2 if has_l2 else 1, 3


@njit(cache=False)
def sim_poker_portfolio_1s(
    s1_ts, bid_last, ask_last, bid_min, bid_max, ask_min, ask_max,
    sc_close_ts, sc_t_mean_dir, sc_s_mean_dir, sc_tremor, sc_is_shock,
    ev_close_ts, ev_i0, ev_m_idx, ev_side, ev_atr, ev_is_mom,
    variant, lot_size=LOT_SIZE, extra_slip_per_side=0.0, cooldown_sec=30,
):
    n = len(ev_side)
    nets = np.zeros(n, dtype=np.float64)
    legs = np.zeros(n, dtype=np.int8)
    ecodes = np.zeros(n, dtype=np.int8)
    cnt = 0
    next_free_ts = -1
    for k in range(n):
        c_ts = ev_close_ts[k]
        if c_ts < next_free_ts:
            continue
        f, u, ex_ts, nl, ec = _eval_one_poker_trade_1s(
            s1_ts, bid_last, ask_last, bid_min, bid_max, ask_min, ask_max,
            sc_close_ts, sc_t_mean_dir, sc_s_mean_dir, sc_tremor, sc_is_shock,
            ev_i0[k], ev_m_idx[k], ev_side[k], ev_atr[k], ev_is_mom[k],
            variant, lot_size, extra_slip_per_side, 10.0, 60,
        )
        if f == 1:
            nets[cnt] = u
            legs[cnt] = nl
            ecodes[cnt] = ec
            cnt += 1
            next_free_ts = ex_ts + cooldown_sec
    return nets[:cnt], legs[:cnt], ecodes[:cnt]


def _summ(nets: np.ndarray, legs: np.ndarray, ecodes: np.ndarray, days: float) -> Dict[str, Any]:
    if len(nets) == 0:
        return {"n": 0, "tpd": 0.0, "net": 0.0, "pf": 0.0, "wr": 0.0, "maxdd": 0.0, "avg_w": 0.0, "avg_l": 0.0, "two_leg_pct": 0.0}
    w = nets[nets > 0]
    l = nets[nets < 0]
    gp = float(w.sum()) if len(w) else 0.0
    gl = float(-l.sum()) if len(l) else 0.0
    eq = np.cumsum(nets)
    peak = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    maxdd = float(np.max(peak - eq)) if len(eq) else 0.0
    code_names = {0: "SL", 1: "C", 2: "TP", 3: "TO", 4: "HARV", 5: "FOLD", 6: "MCTS", 7: "GAP"}
    ec_hist = {code_names[int(c)]: int(np.sum(ecodes == c)) for c in np.unique(ecodes) if int(c) in code_names}
    return {
        "n": int(len(nets)),
        "tpd": round(len(nets) / max(days, 1.0), 2),
        "net": round(float(nets.sum()), 2),
        "pf": round(gp / gl if gl > 1e-9 else 0.0, 3),
        "wr": round(100.0 * float(np.mean(nets > 0)), 1),
        "maxdd": round(maxdd, 2),
        "avg_w": round(float(w.mean()), 3) if len(w) else 0.0,
        "avg_l": round(float(l.mean()), 3) if len(l) else 0.0,
        "two_leg_pct": round(100.0 * float(np.mean(legs == 2)), 1),
        "exits": ec_hist,
    }


def _eval_var(s1, sc, idx_c, d_c, mask, variant: int, days: float, slip: float = 0.0):
    sel = np.nonzero(mask)[0]
    if len(sel) == 0:
        return _summ(np.empty(0), np.empty(0, dtype=np.int8), np.empty(0, dtype=np.int8), days)
    ri = idx_c[sel]
    cts = sc["close_ts"][ri]
    i0 = np.searchsorted(s1["ts"], cts, side="right").astype(np.int64)
    sd = d_c[sel].astype(np.int8)
    atr = sc["atr"][ri].astype(np.float64)
    is_mom = ((sc["er_20"][ri] >= 0.28) & (sc["mfe5"][ri] >= sc["q_run"]) & (sc["is_shock"][ri] == 0)).astype(np.int8)
    nets, legs, ecodes = sim_poker_portfolio_1s(
        s1["ts"], s1["bid_last"], s1["ask_last"], s1["bid_min"], s1["bid_max"], s1["ask_min"], s1["ask_max"],
        sc["close_ts"], sc["t_mean_dir"], sc["s_mean_dir"], sc["tremor_score"], sc["is_shock"],
        cts, i0, ri.astype(np.int64), sd, atr, is_mom,
        variant, LOT_SIZE, slip, 30,
    )
    return _summ(nets, legs, ecodes, days)


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[LAB-H] Loading 167M real IC Markets 1s ticks & frozen models (device={device})...", flush=True)
    apr_1s, _ = load_1s_npz(CACHE_APR_OCT_NPZ)
    nov_1s, _ = load_1s_npz(CACHE_NOV_EXAM_NPZ)
    dec_1s = load_dec_live_l2_as_1s()
    apr_s5 = normalize_spread_to_today(apr_1s, 5.0)
    nov_s5 = normalize_spread_to_today(nov_1s, 5.0)

    wc = json.loads((MODELS_DIR / "academy03_winner_config.json").read_text())
    q_run = float(wc.get("q_mfe_run", 0.77))
    tcn26 = torch.load(MODELS_DIR / "academy01_tcn_pre2026.pt", map_location="cpu", weights_only=False)
    tcnN = torch.load(MODELS_DIR / "academy01_tcn_pre_nov2026.pt", map_location="cpu", weights_only=False)
    smc26 = pickle.load(open(MODELS_DIR / "academy02_smc_pre2026.pkl", "rb"))
    smcN = pickle.load(open(MODELS_DIR / "academy02_smc_pre_nov2026.pkl", "rb"))

    t_sc = time.time()
    sc_apr = enrich_scores_with_tremor(apr_s5, score_1m_rolling_radar(apr_s5, tcn26, smc26, q_run, device))
    sc_nov = enrich_scores_with_tremor(nov_s5, score_1m_rolling_radar(nov_s5, tcnN, smcN, q_run, device))
    sc_dec = enrich_scores_with_tremor(dec_1s, score_1m_rolling_radar(dec_1s, tcnN, smcN, q_run, device))
    print(f"[LAB-H] Scored+enriched 1m Radar: apr={len(sc_apr['close_ts'])}, nov={len(sc_nov['close_ts'])}, dec={len(sc_dec['close_ts'])} in {time.time()-t_sc:.1f}s", flush=True)

    idx_a, d_a, X32_a, _ = build_candidates_and_sym_features(sc_apr)
    idx_n, d_n, X32_n, _ = build_candidates_and_sym_features(sc_nov)
    idx_d, d_d, X32_d, _ = build_candidates_and_sym_features(sc_dec)
    X36_a = build_x36(sc_apr, idx_a, X32_a)
    X36_n = build_x36(sc_nov, idx_n, X32_n)
    X36_d = build_x36(sc_dec, idx_d, X32_d)

    cts_a = sc_apr["close_ts"][idx_a]
    t_tr_end = int(pd.Timestamp("2026-07-01T00:00:00Z").timestamp()) - 900
    t_val_lo = int(pd.Timestamp("2026-07-04T00:00:00Z").timestamp())
    t_val_hi = int(pd.Timestamp("2026-08-01T00:00:00Z").timestamp())
    t_oos_lo = int(pd.Timestamp("2026-08-04T00:00:00Z").timestamp())
    nov_days = float((nov_1s["ts"][-1] - nov_1s["ts"][0]) / 86400.0)
    dec_days = float((dec_1s["ts"][-1] - dec_1s["ts"][0]) / 86400.0)

    m_tr = cts_a < t_tr_end
    m_va = (cts_a >= t_val_lo) & (cts_a < t_val_hi)
    m_oo = cts_a >= t_oos_lo

    # Fit candidate labels strictly on Apr-Jun using exact LAB-G PB_025_1M_CLOCK outcome
    ri_tr = idx_a[m_tr]
    i0_tr = np.searchsorted(apr_s5["ts"], sc_apr["close_ts"][ri_tr], side="right").astype(np.int64)
    mom_tr = ((sc_apr["er_20"][ri_tr] >= 0.28) & (sc_apr["mfe5"][ri_tr] >= sc_apr["q_run"]) & (sc_apr["is_shock"][ri_tr] == 0)).astype(np.int8)
    f_tr, u_tr = label_candidate_outcomes_1s(
        apr_s5["ts"], apr_s5["bid_last"], apr_s5["ask_last"],
        apr_s5["bid_min"], apr_s5["bid_max"], apr_s5["ask_min"], apr_s5["ask_max"],
        i0_tr, d_a[m_tr].astype(np.int8), sc_apr["atr"][ri_tr].astype(np.float64), mom_tr, 2, LOT_SIZE,
    )
    ok_f = f_tr == 1
    y_tr = (u_tr[ok_f] > 0.05).astype(np.int32)
    w_tr = np.clip(np.abs(u_tr[ok_f]), 0.05, 1.80)

    var_names = {
        0: "V0_BASELINE_LAB_G",
        1: "V1_POKER_NO_GREED",
        2: "V2_MCTS_EV_POKER",
        3: "V3_COURAGE_2LEG_RAID",
    }

    report: Dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "results": [],
        "feature_importances": {},
    }

    for feat_tag, fnames, Xa, Xn, Xd in (
        ("X32", SYM_FEATURE_NAMES, X32_a, X32_n, X32_d),
        ("X36_TREMOR", X36_FEATURE_NAMES, X36_a, X36_n, X36_d),
    ):
        clf = lgb.LGBMClassifier(
            n_estimators=120, max_depth=4, num_leaves=12, min_child_samples=250,
            learning_rate=0.04, subsample=0.8, colsample_bytree=0.8,
            random_state=42, n_jobs=1, verbose=-1,
        )
        clf.fit(Xa[m_tr][ok_f], y_tr, sample_weight=w_tr)
        imps = sorted(zip(fnames, [int(x) for x in clf.feature_importances_]), key=lambda kv: kv[1], reverse=True)
        report["feature_importances"][feat_tag] = imps[:12]
        print(f"\n[LAB-H] Trained {feat_tag} LGBM_PILOT_TREE | top6={imps[:6]}", flush=True)

        p_va = clf.predict_proba(Xa[m_va])[:, 1]
        p_oo = clf.predict_proba(Xa[m_oo])[:, 1]
        p_nv = clf.predict_proba(Xn)[:, 1]
        p_dc = clf.predict_proba(Xd)[:, 1]

        # Select probability cutoff strictly on CAL_VAL_JUL using V0 baseline first so variants are apples-to-apples
        for var_id in (0, 1, 2, 3):
            vname = var_names[var_id]
            best_pc = 0.54
            best_score = -1e18
            best_va = None
            for pc in np.arange(0.46, 0.64, 0.02):
                pc_f = float(round(pc, 2))
                va_mask = np.zeros(len(cts_a), dtype=bool)
                va_mask[m_va] = p_va >= pc_f
                sm = _eval_var(apr_s5, sc_apr, idx_a, d_a, va_mask, var_id, 28.0, 0.0)
                if sm["n"] < 55:
                    continue
                sc_v = sm["net"] / max(sm["maxdd"], 4.0)
                if sc_v > best_score:
                    best_score = sc_v
                    best_pc = pc_f
                    best_va = sm
            if best_va is None:
                va_mask = np.zeros(len(cts_a), dtype=bool)
                va_mask[m_va] = p_va >= 0.54
                best_va = _eval_var(apr_s5, sc_apr, idx_a, d_a, va_mask, var_id, 28.0, 0.0)
                best_pc = 0.54

            oo_mask = np.zeros(len(cts_a), dtype=bool)
            oo_mask[m_oo] = p_oo >= best_pc
            r_oo = _eval_var(apr_s5, sc_apr, idx_a, d_a, oo_mask, var_id, 87.0, 0.0)
            r_s1 = _eval_var(apr_s5, sc_apr, idx_a, d_a, oo_mask, var_id, 87.0, 1.0)
            r_nv = _eval_var(nov_s5, sc_nov, idx_n, d_n, p_nv >= best_pc, var_id, nov_days, 0.0)
            r_dc = _eval_var(dec_1s, sc_dec, idx_d, d_d, p_dc >= best_pc, var_id, dec_days, 0.0)

            rec = {
                "features": feat_tag,
                "variant": vname,
                "p_cut": best_pc,
                "val_jul": best_va,
                "oos_aug_oct": r_oo,
                "slip1": r_s1,
                "nov": r_nv,
                "dec": r_dc,
                "all4_positive": bool(r_oo["net"] > 0 and r_s1["net"] > 0 and r_nv["net"] > 0 and r_dc["net"] > 0),
            }
            report["results"].append(rec)
            print(
                f"  {feat_tag:10s} | {vname:21s} | cut={best_pc:.2f} | "
                f"JUL=${best_va['net']:+6.2f}(PF={best_va['pf']:.3f}) | "
                f"AUG-OCT=${r_oo['net']:+6.2f}(PF={r_oo['pf']:.3f},WR={r_oo['wr']}%,{r_oo['tpd']}/d,DD=${r_oo['maxdd']:.2f}) | "
                f"SLIP1=${r_s1['net']:+6.2f} | NOV=${r_nv['net']:+5.2f} | DEC=${r_dc['net']:+5.2f} | "
                f"4/4={rec['all4_positive']}",
                flush=True,
            )

    report["elapsed_sec"] = round(time.time() - t0, 2)
    out = MODELS_DIR / "lab_h_poker_tactician_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
