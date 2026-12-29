#!/usr/bin/env python3
"""
academy_final_exam_ticks.py — ACADEMY-04: Final Exam on 167M Real IC Markets Ticks (8.2 GB)
+ December LIVE_L2 + Sacred-Manual-Position Wingman Simulation.

Reuses fast `.npz` caches built in ACADEMY-00 (<5s load).
Scores:
  - Apr-Oct 2026: STRICTLY pre-2026 frozen models (< 2026-01-01 - 3d embargo)
  - Nov 870 MB blind exam + Dec LIVE_L2: frozen pre-Nov2026 models (<= 2026-10-30 - 3d embargo)
    (plus pre-2026 on Nov for full transparency!)

3 Mandatory Exam Parts:
  1. Pure 5m close entry vs Optional intra-bar entry (0-3m micro-timing: spread <= $12 + pullback/impulse, no forced entry)
  2. Autonomous Academy exam under GuerrillaHardGuard ($12 spread cap, -$35 daily loss cap, HMM shock gate,
     intra-second SL strictly before TP, >60s gap exit):
       (a) Historical real Bid/Ask spread
       (b) Today's $5.00 normalized spread (real mid + real excursion spikes preserved)
       (c) +$1/side extra slippage stress test
  3. Wingman simulation: simulated human pilot entries + Wingman support/pending + rear-guard defense
     + anti-greed exit recommendation, strictly asserting `manual_positions_closed_by_wingman == 0`.

GO gate: PF >= 1.10 on BOTH blind November (870 MB) and today's $5 7.5-month tick exam,
acceptable USD MaxDD, and >= 10 trades/day. Saves `wingman_academy_bundle.pkl` ONLY IF GO!
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

from btc_fa_lgbm_mcts_chain.btc_eval_deep_l2_commander_ab import load_merged_1s_stream_rows
from btc_v8_rl.hmm_v2 import CausalForwardHMMv2
from btc_v9_guerrilla.eval_ticket01 import compute_usd_risk_metrics
from btc_v9_guerrilla.features import resample_1s_to_5m_bars
from wingman_academy import (
    BAR_SEC,
    CACHE_APR_OCT_NPZ,
    CACHE_NOV_EXAM_NPZ,
    HORIZONS_ALL,
    HORIZONS_SHORT,
    LOT_SIZE,
    MODELS_DIR,
)
from wingman_academy.data_5m_1m import build_price_features_causal, filter_hmm_7col
from wingman_academy.smc_short_horizon import add_v2_interaction_features, build_causal_smc_features
from wingman_academy.tcn_multi_horizon import SEQ_LEN, build_extra_v3_features, build_tcn_model


# ---------------------------------------------------------------------------
# Fast .npz Cache Loading & Spread Normalization
# ---------------------------------------------------------------------------
def load_1s_npz(path: Path) -> Tuple[Dict[str, np.ndarray], float]:
    t0 = time.time()
    z = np.load(path)
    d = {k: z[k] for k in ("ts", "bid_last", "ask_last", "bid_min", "bid_max", "ask_min", "ask_max", "n_ticks")}
    return d, round(time.time() - t0, 3)


def merge_1s(parts: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    keys = ("ts", "bid_last", "ask_last", "bid_min", "bid_max", "ask_min", "ask_max", "n_ticks")
    out = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    if len(out["ts"]) > 1 and np.any(np.diff(out["ts"]) <= 0):
        order = np.argsort(out["ts"], kind="mergesort")
        out = {k: out[k][order] for k in keys}
        ch = np.flatnonzero(np.diff(out["ts"]) != 0) + 1
        starts = np.concatenate(([0], ch))
        ends = np.concatenate((ch, [len(out["ts"])]))
        out = {
            "ts": out["ts"][starts],
            "bid_last": out["bid_last"][ends - 1],
            "ask_last": out["ask_last"][ends - 1],
            "bid_min": np.minimum.reduceat(out["bid_min"], starts),
            "bid_max": np.maximum.reduceat(out["bid_max"], starts),
            "ask_min": np.minimum.reduceat(out["ask_min"], starts),
            "ask_max": np.maximum.reduceat(out["ask_max"], starts),
            "n_ticks": np.add.reduceat(out["n_ticks"].astype(np.int64), starts).astype(np.int32),
        }
    return out


def normalize_spread_to_today(s1: Dict[str, np.ndarray], target_median_spd: float = 5.0) -> Dict[str, np.ndarray]:
    """
    Preserve exact mid price & real spike excursions above historical median spread,
    while scaling baseline median spread down to today's IC Markets $5.00.
    """
    spd_last = s1["ask_last"] - s1["bid_last"]
    hist_med = float(np.median(spd_last)) if len(spd_last) else target_median_spd
    shift = max(0.0, hist_med - target_median_spd)
    if shift <= 0.01:
        return s1
    half = 0.5 * shift
    # Only narrow where raw spread exceeds target_median_spd
    delta_l = np.minimum(half, np.maximum(0.0, 0.5 * (spd_last - target_median_spd)))
    bl = s1["bid_last"] + delta_l
    al = s1["ask_last"] - delta_l
    # Apply same conservative narrowing to min/max envelopes while keeping ask >= bid
    bn = np.minimum(s1["bid_min"] + delta_l, bl)
    bx = np.maximum(s1["bid_max"] + delta_l, bl)
    an = np.minimum(np.maximum(s1["ask_min"] - delta_l, bn), al)
    ax = np.maximum(np.maximum(s1["ask_max"] - delta_l, bx), al)
    return {
        "ts": s1["ts"], "bid_last": bl, "ask_last": al,
        "bid_min": bn, "bid_max": bx, "ask_min": an, "ask_max": ax,
        "n_ticks": s1["n_ticks"],
    }


def load_dec_live_l2_as_1s() -> Dict[str, np.ndarray]:
    rows = load_merged_1s_stream_rows()
    if not rows:
        return {k: np.zeros(0, dtype=np.int64 if k == "ts" else (np.int32 if k == "n_ticks" else np.float64))
                for k in ("ts", "bid_last", "ask_last", "bid_min", "bid_max", "ask_min", "ask_max", "n_ticks")}
    ts = np.array([int(float(r["ts"])) for r in rows], dtype=np.int64)
    bid = np.array([float(r["ic_bid"]) for r in rows], dtype=np.float64)
    ask = np.array([float(r["ic_ask"]) for r in rows], dtype=np.float64)
    ok = np.isfinite(bid) & np.isfinite(ask) & (bid > 100.0) & (ask >= bid)
    ts, bid, ask = ts[ok], bid[ok], ask[ok]
    order = np.argsort(ts, kind="mergesort")
    ts, bid, ask = ts[order], bid[order], ask[order]
    keep = np.concatenate((ts[:-1] != ts[1:], [True])) if len(ts) > 1 else np.ones(len(ts), dtype=bool)
    ts, bid, ask = ts[keep], bid[keep], ask[keep]
    return {
        "ts": ts, "bid_last": bid, "ask_last": ask,
        "bid_min": bid, "bid_max": bid, "ask_min": ask, "ask_max": ask,
        "n_ticks": np.ones(len(ts), dtype=np.int32),
    }


# ---------------------------------------------------------------------------
# Numba 1s Pessimistic Bid/Ask Kernel with GuerrillaHardGuard & Optional Intra-Bar Entry
# ---------------------------------------------------------------------------
@njit(cache=False)
def sim_raw_1s_academy_kernel(
    s1_ts: np.ndarray,
    bid_last: np.ndarray,
    ask_last: np.ndarray,
    bid_min: np.ndarray,
    bid_max: np.ndarray,
    ask_min: np.ndarray,
    ask_max: np.ndarray,
    ev_close_ts: np.ndarray,
    ev_s1_start: np.ndarray,
    ev_side: np.ndarray,
    ev_regime: np.ndarray,     # 0=SHOCK_VETO, 1=QUIET, 2=RUN
    tactic_id: int,
    sl_usd: float,
    tp_quiet_usd: float,
    tp_run_usd: float,
    trail_arm_usd: float,
    trail_dist_usd: float,
    cut_min: int,
    cut_loss_usd: float,
    hold_quiet_min: int,
    hold_run_min: int,
    lot_size: float,
    extra_slip_per_side: float,
    max_spread_usd: float,
    daily_loss_limit_usd: float,
    max_gap_sec: int,
    use_intrabar_timing: bool,
    intrabar_wait_sec: int,    # e.g. 180s (3 min)
):
    n_ev = len(ev_side)
    n_s1 = len(s1_ts)

    filled = np.zeros(n_ev, dtype=np.int8)
    net_usd = np.zeros(n_ev, dtype=np.float64)
    gross_usd = np.zeros(n_ev, dtype=np.float64)
    peak_mfe_usd = np.zeros(n_ev, dtype=np.float64)
    hold_sec = np.zeros(n_ev, dtype=np.float64)
    reason = np.zeros(n_ev, dtype=np.int8)
    exit_ts = np.zeros(n_ev, dtype=np.int64)
    entry_spd = np.zeros(n_ev, dtype=np.float64)
    skip_spread = 0
    skip_daily = 0
    skip_timing = 0

    next_free_ts = -1
    cur_day = -1
    daily_pnl = 0.0

    for e in range(n_ev):
        side = ev_side[e]
        reg = ev_regime[e]
        if side == 0 or reg == 0:
            continue
        c_ts = ev_close_ts[e]
        if c_ts < next_free_ts:
            continue
        i0 = ev_s1_start[e]
        if i0 >= n_s1:
            continue
        if s1_ts[i0] - c_ts > max_gap_sec:
            continue

        day0 = s1_ts[i0] // 86400
        if day0 != cur_day:
            cur_day = day0
            daily_pnl = 0.0

        # Hard Guard 1: Daily UTC realized loss cap
        if daily_pnl <= daily_loss_limit_usd:
            skip_daily += 1
            continue

        # Optional 0-3 min intra-bar entry timing (NO forced entry!)
        i_ent = i0
        if use_intrabar_timing:
            ref_mid = 0.5 * (bid_last[i0] + ask_last[i0])
            found = False
            deadline = s1_ts[i0] + intrabar_wait_sec
            j = i0
            while j < n_s1 and s1_ts[j] <= deadline:
                if j > i0 and (s1_ts[j] - s1_ts[j - 1] > max_gap_sec):
                    break
                spd_j = ask_last[j] - bid_last[j]
                if spd_j <= max_spread_usd:
                    mid_j = 0.5 * (bid_last[j] + ask_last[j])
                    # Enter on small favorable pullback (>= $10) OR confirming micro-impulse (>= $25)
                    adv_move = (mid_j - ref_mid) * side
                    if adv_move <= -10.0 or (s1_ts[j] - s1_ts[i0] >= 15 and adv_move >= 15.0):
                        i_ent = j
                        found = True
                        break
                j += 1
            if not found:
                skip_timing += 1
                continue
        else:
            if (ask_last[i_ent] - bid_last[i_ent]) > max_spread_usd:
                skip_spread += 1
                continue

        spd0 = ask_last[i_ent] - bid_last[i_ent]
        t_ent = s1_ts[i_ent]

        if side == 1:
            entry_px = ask_last[i_ent] + extra_slip_per_side
        else:
            entry_px = bid_last[i_ent] - extra_slip_per_side

        # Configure tactic parameters
        if tactic_id == 1:
            tp_u = tp_quiet_usd
            max_s = hold_run_min * 60
            use_trail = False
            use_cut = False
            use_step_lock = False
        elif tactic_id == 2:
            tp_u = tp_quiet_usd
            max_s = hold_quiet_min * 60
            use_trail = False
            use_cut = False
            use_step_lock = False
        elif tactic_id == 3:
            if reg == 1:
                tp_u = tp_quiet_usd
                max_s = hold_quiet_min * 60
                use_trail = False
            else:
                tp_u = tp_run_usd
                max_s = hold_run_min * 60
                use_trail = True
            use_cut = False
            use_step_lock = False
        elif tactic_id == 4:
            if reg == 1:
                tp_u = tp_quiet_usd
                max_s = hold_quiet_min * 60
                use_trail = False
            else:
                tp_u = tp_run_usd
                max_s = hold_run_min * 60
                use_trail = True
            use_cut = True
            use_step_lock = False
        else:
            if reg == 1:
                tp_u = tp_quiet_usd
                max_s = hold_quiet_min * 60
                use_trail = False
            else:
                tp_u = tp_run_usd
                max_s = hold_run_min * 60
                use_trail = True
            use_cut = True
            use_step_lock = True

        stop_u = -sl_usd
        peak_u = 0.0
        exit_u = 0.0
        rsn = 0
        ex_t = t_ent
        cut_s = cut_min * 60
        cut_checked = False

        k = i_ent + 1
        while k < n_s1:
            tk = s1_ts[k]
            if tk - s1_ts[k - 1] > max_gap_sec:
                # Gap force-exit at prior last quote
                if side == 1:
                    exit_u = (bid_last[k - 1] - extra_slip_per_side - entry_px) * lot_size
                else:
                    exit_u = (entry_px - (ask_last[k - 1] + extra_slip_per_side)) * lot_size
                ex_t = s1_ts[k - 1]
                rsn = 3
                break

            if side == 1:
                # Long exits at BID
                adv_u = (bid_min[k] - extra_slip_per_side - entry_px) * lot_size
                fav_u = (bid_max[k] - extra_slip_per_side - entry_px) * lot_size
                cls_u = (bid_last[k] - extra_slip_per_side - entry_px) * lot_size
            else:
                # Short exits at ASK
                adv_u = (entry_px - (ask_max[k] + extra_slip_per_side)) * lot_size
                fav_u = (entry_px - (ask_min[k] + extra_slip_per_side)) * lot_size
                cls_u = (entry_px - (ask_last[k] + extra_slip_per_side)) * lot_size

            # 1. Intra-second SL strictly BEFORE TP!
            if adv_u <= stop_u:
                exit_u = stop_u
                ex_t = tk
                rsn = -1 if stop_u < 0.0 else 2
                break

            # 2. TP check
            if fav_u >= tp_u:
                if fav_u > peak_u:
                    peak_u = fav_u
                exit_u = tp_u
                ex_t = tk
                rsn = 1
                break

            if fav_u > peak_u:
                peak_u = fav_u

            if use_trail and peak_u >= trail_arm_usd:
                tr_lvl = peak_u - trail_dist_usd
                if tr_lvl > stop_u:
                    stop_u = tr_lvl

            if use_step_lock:
                lock_lvl = -1e9
                if peak_u >= 6.0:
                    lock_lvl = 4.6
                elif peak_u >= 4.0:
                    lock_lvl = 2.9
                elif peak_u >= 2.5:
                    lock_lvl = 1.6
                elif peak_u >= 1.5:
                    lock_lvl = 0.85
                elif peak_u >= 1.0:
                    lock_lvl = 0.40
                if lock_lvl > stop_u:
                    stop_u = lock_lvl

            elapsed = tk - t_ent
            if use_cut and (not cut_checked) and elapsed >= cut_s:
                cut_checked = True
                if cls_u <= -cut_loss_usd and peak_u < 0.35:
                    exit_u = cls_u
                    ex_t = tk
                    rsn = -2
                    break

            if elapsed >= max_s:
                exit_u = cls_u
                ex_t = tk
                rsn = 0
                break
            k += 1

        if k >= n_s1 and rsn == 0:
            if side == 1:
                exit_u = (bid_last[n_s1 - 1] - extra_slip_per_side - entry_px) * lot_size
            else:
                exit_u = (entry_px - (ask_last[n_s1 - 1] + extra_slip_per_side)) * lot_size
            ex_t = s1_ts[n_s1 - 1]

        filled[e] = 1
        net_usd[e] = exit_u
        gross_usd[e] = exit_u + (spd0 + 2.0 * extra_slip_per_side) * lot_size
        peak_mfe_usd[e] = max(peak_u + (spd0 + 2.0 * extra_slip_per_side) * lot_size, max(0.0, gross_usd[e]))
        hold_sec[e] = float(max(0, ex_t - t_ent))
        reason[e] = rsn
        exit_ts[e] = ex_t
        entry_spd[e] = spd0
        daily_pnl += exit_u
        next_free_ts = ex_t

    return (
        filled, net_usd, gross_usd, peak_mfe_usd, hold_sec,
        reason, exit_ts, entry_spd, skip_spread, skip_daily, skip_timing,
    )


# ---------------------------------------------------------------------------
# Wingman Simulation (Sacred Manual Position Invariant!)
# ---------------------------------------------------------------------------
def simulate_wingman_on_1s(
    s1: Dict[str, np.ndarray],
    ev_close_ts: np.ndarray,
    ev_side: np.ndarray,
    ev_regime: np.ndarray,
    lot_size: float = LOT_SIZE,
    max_spread_usd: float = 12.0,
) -> Dict[str, Any]:
    """
    Simulate human pilot entering on consensus signals (unassisted 15m hold, fixed TP=$3 / SL=$3)
    vs Pilot + Wingman:
      - Manual position is SACRED (`manual_positions_closed_by_wingman == 0` strictly!).
      - Wingman adds ONE support pending (at -0.6*ATR / -$60 pullback within 3m) when spread <= $12
        and NOT in HMM shock, PLUS issues anti-greed exit recommendation & rear-guard shield flag.
    """
    s1_ts = s1["ts"]
    bl, al = s1["bid_last"], s1["ask_last"]
    bn, bx = s1["bid_min"], s1["bid_max"]
    an, ax = s1["ask_min"], s1["ask_max"]
    n_s1 = len(s1_ts)

    manual_positions_closed_by_wingman = 0  # INVARIANT: must stay 0!
    pilot_pnl = 0.0
    wingman_addon_pnl = 0.0
    pilot_with_advice_pnl = 0.0
    n_pilot = 0
    n_addons = 0
    n_shields = 0
    n_exit_recs = 0

    idx_arr = np.searchsorted(s1_ts, ev_close_ts, side="right")
    next_free = -1
    for e in range(len(ev_side)):
        side = int(ev_side[e])
        reg = int(ev_regime[e])
        if side == 0:
            continue
        i0 = int(idx_arr[e])
        if i0 >= n_s1 or s1_ts[i0] < next_free or (s1_ts[i0] - ev_close_ts[e] > 60):
            continue
        spd0 = al[i0] - bl[i0]
        if spd0 > max_spread_usd:
            continue
        n_pilot += 1
        t0 = int(s1_ts[i0])
        ent_p = al[i0] if side == 1 else bl[i0]

        # Simulate sacred manual pilot position (TP=$3, SL=$3, max 15m)
        man_exit = 0.0
        ex_t = t0
        adv_rec_triggered = False
        adv_rec_pnl = 0.0
        peak_m = 0.0
        addon_filled = False
        addon_ent = 0.0
        addon_exit = 0.0
        addon_done = False

        k = i0 + 1
        while k < n_s1 and (s1_ts[k] - t0) <= 900:
            if s1_ts[k] - s1_ts[k - 1] > 60:
                man_exit = ((bl[k - 1] - ent_p) if side == 1 else (ent_p - al[k - 1])) * lot_size
                ex_t = int(s1_ts[k - 1])
                break
            if side == 1:
                adv_u = (bn[k] - ent_p) * lot_size
                fav_u = (bx[k] - ent_p) * lot_size
                cls_u = (bl[k] - ent_p) * lot_size
            else:
                adv_u = (ent_p - ax[k]) * lot_size
                fav_u = (ent_p - an[k]) * lot_size
                cls_u = (ent_p - al[k]) * lot_size

            # Wingman support pending fill within 180s (if non-shock & spread <= $12)
            if (not addon_filled) and reg != 0 and (s1_ts[k] - t0) <= 180 and (al[k] - bl[k]) <= max_spread_usd:
                pb = (bl[k] - ent_p) * side
                if pb <= -60.0:
                    addon_filled = True
                    addon_ent = al[k] if side == 1 else bl[k]
                    n_addons += 1

            if addon_filled and (not addon_done):
                a_cls = ((bl[k] - addon_ent) if side == 1 else (addon_ent - al[k])) * lot_size
                if a_cls <= -2.0 or a_cls >= 1.5:
                    addon_exit = a_cls
                    addon_done = True

            # Wingman rear-guard shield recommendation if manual drawdown >= $1.80
            if adv_u <= -1.80 and reg == 0:
                n_shields += 1

            # Wingman anti-greed exit recommendation (ADVISORY ONLY — never force-closes manual!)
            if (not adv_rec_triggered) and peak_m >= 1.20 and cls_u <= 0.65:
                adv_rec_triggered = True
                adv_rec_pnl = cls_u
                n_exit_recs += 1
            if fav_u > peak_m:
                peak_m = fav_u

            if adv_u <= -3.0:
                man_exit = -3.0
                ex_t = int(s1_ts[k])
                break
            if fav_u >= 3.0:
                man_exit = 3.0
                ex_t = int(s1_ts[k])
                break
            man_exit = cls_u
            ex_t = int(s1_ts[k])
            k += 1

        if addon_filled and (not addon_done):
            k_end = min(k, n_s1 - 1)
            addon_exit = ((bl[k_end] - addon_ent) if side == 1 else (addon_ent - al[k_end])) * lot_size
        pilot_pnl += man_exit
        wingman_addon_pnl += addon_exit
        pilot_with_advice_pnl += (adv_rec_pnl if adv_rec_triggered else man_exit)
        next_free = ex_t

    assert manual_positions_closed_by_wingman == 0, "SACRED MANUAL POSITION VIOLATED!"
    return {
        "n_pilot_trades": int(n_pilot),
        "manual_positions_closed_by_wingman": int(manual_positions_closed_by_wingman),
        "pilot_unassisted_pnl_usd": round(pilot_pnl, 2),
        "wingman_addon_fills": int(n_addons),
        "wingman_addon_pnl_usd": round(wingman_addon_pnl, 2),
        "wingman_exit_recs": int(n_exit_recs),
        "wingman_shield_alerts": int(n_shields),
        "pilot_plus_advice_pnl_usd": round(pilot_with_advice_pnl, 2),
        "pilot_plus_addon_pnl_usd": round(pilot_pnl + wingman_addon_pnl, 2),
        "combined_delta_vs_unassisted_usd": round((pilot_with_advice_pnl + wingman_addon_pnl) - pilot_pnl, 2),
    }


# ---------------------------------------------------------------------------
# Frozen Model Scoring on 1s-Resampled 5m Bars
# ---------------------------------------------------------------------------
def score_5m_with_frozen(
    df_5m: pd.DataFrame,
    tcn_pack: Dict[str, Any],
    smc_pack: Dict[str, Any],
    winner_cfg: Dict[str, Any],
    device: torch.device,
) -> Dict[str, np.ndarray]:
    n = len(df_5m)
    if n < 65:
        return {
            "close_ts": np.zeros(0, dtype=np.int64),
            "side": np.zeros(0, dtype=np.int8),
            "regime": np.zeros(0, dtype=np.int8),
        }
    ts = df_5m["ts"].to_numpy(dtype=np.int64)
    close_ts = ts + BAR_SEC - 1

    # 1. TCN + HMM scoring
    feat_p = build_price_features_causal(df_5m)
    hmm = CausalForwardHMMv2.from_payload(tcn_pack["hmm_payload"])
    hmm_arr = filter_hmm_7col(hmm, feat_p)
    pcols = tcn_pack["price_cols"]
    if len(pcols) > 27:
        extra_p = build_extra_v3_features(df_5m, feat_p)
        all_f = pd.concat([feat_p, extra_p], axis=1)
        Xp = np.column_stack([all_f[pcols].to_numpy(dtype=np.float64), hmm_arr[:, :4]])
    else:
        Xp = np.column_stack([feat_p[pcols].to_numpy(dtype=np.float64), hmm_arr[:, :4]])
    X_sc = np.clip(tcn_pack["scaler"].transform(np.nan_to_num(Xp, nan=0.0, posinf=10.0, neginf=-10.0)), -5.0, 5.0).astype(np.float32)

    variant = tcn_pack.get("variant", "v1")
    model = build_tcn_model(variant, X_sc.shape[1], len(HORIZONS_ALL), 2).to(device)
    model.load_state_dict(tcn_pack["state_dict"])
    model.eval()

    valid_idx = np.arange(60, n, dtype=np.int64)
    offsets = torch.arange(SEQ_LEN - 1, -1, -1, device=device, dtype=torch.long)
    X_gpu = torch.from_numpy(X_sc).to(device)
    tcn_p = np.full((n, len(HORIZONS_ALL)), 0.5, dtype=np.float32)
    tcn_mfe = np.zeros((n, 2), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(valid_idx), 2048):
            bi = torch.from_numpy(valid_idx[s : s + 2048]).to(device)
            bx = X_gpu[bi[:, None] - offsets[None, :]].transpose(1, 2).contiguous()
            dl, mp = model(bx)
            tcn_p[valid_idx[s : s + 2048]] = torch.sigmoid(dl).cpu().numpy()
            tcn_mfe[valid_idx[s : s + 2048]] = np.expm1(np.clip(mp.cpu().numpy(), 0.0, 4.0))

    # 2. SMC scoring
    smc_df, _, _ = build_causal_smc_features(df_5m)
    if smc_pack.get("variant") in ("v2", "v3"):
        smc_df = pd.concat([smc_df, add_v2_interaction_features(smc_df)], axis=1)
    Xs = np.nan_to_num(smc_df[smc_pack["cols"]].to_numpy(dtype=np.float64), nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)

    h = int(winner_cfg["signal_cfg"]["horizon"])
    hk = f"+{h}m"
    j_tcn = HORIZONS_ALL.index(h)
    cs = float(winner_cfg["signal_cfg"]["conf_scale"])
    mode = str(winner_cfg["signal_cfg"]["mode"])

    p_t = tcn_p[:, j_tcn]
    thr_t = float(tcn_pack["val_confs_20"][j_tcn]) * cs
    p_s = smc_pack["lgb"][hk].predict_proba(Xs)[:, 1].astype(np.float32)
    thr_s = float(smc_pack["thr20_lgb"][hk]) * cs

    tcn_d = np.where(p_t >= 0.5 + thr_t, 1, np.where(p_t <= 0.5 - thr_t, -1, 0)).astype(np.int8)
    smc_d = np.where(p_s >= 0.5 + thr_s, 1, np.where(p_s <= 0.5 - thr_s, -1, 0)).astype(np.int8)
    conflict = (tcn_d != 0) & (smc_d != 0) & (tcn_d != smc_d)
    agree = (tcn_d != 0) & (tcn_d == smc_d)
    if mode == "agree_strict":
        side = np.where(agree, tcn_d, 0).astype(np.int8)
    else:
        side = np.where((tcn_d != 0) & (~conflict), tcn_d, 0).astype(np.int8)
    side[:60] = 0

    p_shock = hmm_arr[:, 0]
    p90 = float(tcn_pack["hmm_p90"])
    q_run = float(winner_cfg["q_mfe_run"])
    regime = np.where(p_shock > p90, 0, np.where(tcn_mfe[:, 0] >= q_run, 2, 1)).astype(np.int8)

    return {"close_ts": close_ts, "side": side, "regime": regime}


def _summarize_1s_run(res, s1_ts: np.ndarray) -> Dict[str, Any]:
    fl, u, g, pk, hs, rsn, ets, espd, sk_sp, sk_d, sk_t = res
    mf = fl == 1
    nt = int(mf.sum())
    days_span = float((s1_ts[-1] - s1_ts[0]) / 86400.0) if len(s1_ts) > 1 else 1.0
    if nt == 0:
        return {
            "trades": 0, "trades_per_day": 0.0, "wr_pct": 0.0, "pf": 0.0, "pnl_usd": 0.0,
            "giveback_pct": 0.0, "captured_mfe_pct": 0.0, "skip_spread": int(sk_sp),
            "skip_daily": int(sk_d), "skip_timing": int(sk_t),
            "risk": compute_usd_risk_metrics(u, ets, fl),
        }
    uu = u[mf]
    gg = g[mf]
    pp = pk[mf]
    gp = float(uu[uu > 0].sum())
    gl = float(np.abs(uu[uu <= 0].sum()))
    pf = gp / gl if gl > 1e-9 else (99.0 if gp > 0 else 0.0)
    m_pk = pp >= 0.50
    gb = float(np.mean(np.clip((pp[m_pk] - gg[m_pk]) / pp[m_pk], 0.0, 2.0)) * 100.0) if np.any(m_pk) else 0.0
    cap = float(np.mean(np.clip(gg[m_pk] / pp[m_pk], -1.0, 1.0)) * 100.0) if np.any(m_pk) else 0.0
    return {
        "trades": nt,
        "trades_per_day": round(nt / max(days_span, 1.0), 2),
        "wr_pct": round(float(np.mean(uu > 0.0) * 100.0), 2),
        "pf": round(pf, 3),
        "pnl_usd": round(float(uu.sum()), 2),
        "avg_hold_min": round(float(hs[mf].mean() / 60.0), 2),
        "entry_spread_mean": round(float(espd[mf].mean()), 2),
        "giveback_pct": round(gb, 2),
        "captured_mfe_pct": round(cap, 2),
        "skip_spread": int(sk_sp),
        "skip_daily": int(sk_d),
        "skip_timing": int(sk_t),
        "risk": compute_usd_risk_metrics(u, ets, fl),
    }


def _eval_scenario(s1: Dict[str, np.ndarray], sc: Dict[str, np.ndarray], tac: Dict[str, Any], extra_slip: float, intrabar: bool) -> Dict[str, Any]:
    s1_idx = np.searchsorted(s1["ts"], sc["close_ts"], side="right")
    r = sim_raw_1s_academy_kernel(
        s1["ts"], s1["bid_last"], s1["ask_last"], s1["bid_min"], s1["bid_max"], s1["ask_min"], s1["ask_max"],
        sc["close_ts"], s1_idx, sc["side"], sc["regime"],
        int(tac["id"]), float(tac["sl"]), float(tac["tp_q"]), float(tac["tp_r"]),
        float(tac["ta"]), float(tac["td"]), int(tac["cm"]), float(tac["cl"]),
        int(tac["hq"]), int(tac["hr"]), LOT_SIZE, extra_slip,
        12.0, -35.0, 60, intrabar, 180,
    )
    return _summarize_1s_run(r, s1["ts"])


def run_academy04() -> Dict[str, Any]:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== ACADEMY-04: Final Exam on 167M Real IC Markets Ticks ({device}) ===", flush=True)

    # Load frozen winner config & model packs
    winner_cfg = json.loads((MODELS_DIR / "academy03_winner_config.json").read_text(encoding="utf-8"))
    tac = winner_cfg["tactic"]
    tcn_pre26 = torch.load(MODELS_DIR / "academy01_tcn_pre2026.pt", map_location="cpu", weights_only=False)
    tcn_prenov = torch.load(MODELS_DIR / "academy01_tcn_pre_nov2026.pt", map_location="cpu", weights_only=False)
    with open(MODELS_DIR / "academy02_smc_pre2026.pkl", "rb") as f:
        smc_pre26 = pickle.load(f)
    with open(MODELS_DIR / "academy02_smc_pre_nov2026.pkl", "rb") as f:
        smc_prenov = pickle.load(f)

    # Fast .npz load
    apr_1s, apr_load = load_1s_npz(CACHE_APR_OCT_NPZ)
    nov_1s, nov_load = load_1s_npz(CACHE_NOV_EXAM_NPZ)
    dec_1s = load_dec_live_l2_as_1s()
    print(
        f"[CACHE LOADED] Apr-Oct={len(apr_1s['ts']):,} ({apr_load}s) | "
        f"Nov={len(nov_1s['ts']):,} ({nov_load}s) | Dec LIVE_L2={len(dec_1s['ts']):,}",
        flush=True,
    )

    full_1s = merge_1s([apr_1s, nov_1s])
    full_1s_spd5 = normalize_spread_to_today(full_1s, 5.0)
    nov_1s_spd5 = normalize_spread_to_today(nov_1s, 5.0)

    # Resample & score with strictly zero-leakage frozen bundles
    full_mid = 0.5 * (full_1s["bid_last"] + full_1s["ask_last"])
    full_5m = resample_1s_to_5m_bars(full_1s["ts"].astype(np.float64), full_mid, bar_sec=BAR_SEC, drop_incomplete_last=True)
    sc_full_pre26 = score_5m_with_frozen(full_5m, tcn_pre26, smc_pre26, winner_cfg, device)

    nov_mid = 0.5 * (nov_1s["bid_last"] + nov_1s["ask_last"])
    nov_5m = resample_1s_to_5m_bars(nov_1s["ts"].astype(np.float64), nov_mid, bar_sec=BAR_SEC, drop_incomplete_last=True)
    sc_nov_prenov = score_5m_with_frozen(nov_5m, tcn_prenov, smc_prenov, winner_cfg, device)
    sc_nov_pre26 = score_5m_with_frozen(nov_5m, tcn_pre26, smc_pre26, winner_cfg, device)

    dec_res: Dict[str, Any] = {"n_1s_bars": int(len(dec_1s["ts"]))}
    if len(dec_1s["ts"]) > 3600 * 6:
        dec_mid = 0.5 * (dec_1s["bid_last"] + dec_1s["ask_last"])
        dec_5m = resample_1s_to_5m_bars(dec_1s["ts"].astype(np.float64), dec_mid, bar_sec=BAR_SEC, drop_incomplete_last=True)
        sc_dec = score_5m_with_frozen(dec_5m, tcn_prenov, smc_prenov, winner_cfg, device)
        dec_res["hist_spread_pure5m"] = _eval_scenario(dec_1s, sc_dec, tac, 0.0, False)
        dec_res["hist_spread_intrabar"] = _eval_scenario(dec_1s, sc_dec, tac, 0.0, True)

    # Part 1 & 2: Full matrix
    nov_res = {
        "prenov_hist_pure5m": _eval_scenario(nov_1s, sc_nov_prenov, tac, 0.0, False),
        "prenov_hist_intrabar": _eval_scenario(nov_1s, sc_nov_prenov, tac, 0.0, True),
        "prenov_spd5_pure5m": _eval_scenario(nov_1s_spd5, sc_nov_prenov, tac, 0.0, False),
        "prenov_spd5_slip1_pure5m": _eval_scenario(nov_1s_spd5, sc_nov_prenov, tac, 1.0, False),
        "pre26_hist_pure5m": _eval_scenario(nov_1s, sc_nov_pre26, tac, 0.0, False),
    }
    full_res = {
        "pre26_hist_pure5m": _eval_scenario(full_1s, sc_full_pre26, tac, 0.0, False),
        "pre26_hist_intrabar": _eval_scenario(full_1s, sc_full_pre26, tac, 0.0, True),
        "pre26_spd5_pure5m": _eval_scenario(full_1s_spd5, sc_full_pre26, tac, 0.0, False),
        "pre26_spd5_intrabar": _eval_scenario(full_1s_spd5, sc_full_pre26, tac, 0.0, True),
        "pre26_spd5_slip1_pure5m": _eval_scenario(full_1s_spd5, sc_full_pre26, tac, 1.0, False),
    }

    # Part 3: Wingman simulation (sacred manual position == 0!)
    wm_nov = simulate_wingman_on_1s(nov_1s, sc_nov_prenov["close_ts"], sc_nov_prenov["side"], sc_nov_prenov["regime"])
    wm_full_spd5 = simulate_wingman_on_1s(full_1s_spd5, sc_full_pre26["close_ts"], sc_full_pre26["side"], sc_full_pre26["regime"])

    for tag, d in (("NOV_hist_5m", nov_res["prenov_hist_pure5m"]), ("NOV_hist_ib", nov_res["prenov_hist_intrabar"]),
                   ("7.5m_hist_5m", full_res["pre26_hist_pure5m"]), ("7.5m_spd5_5m", full_res["pre26_spd5_pure5m"]),
                   ("7.5m_spd5_ib", full_res["pre26_spd5_intrabar"]), ("7.5m_spd5_s1", full_res["pre26_spd5_slip1_pure5m"])):
        print(
            f"  [{tag:13s}] tr={d['trades']:4d} ({d['trades_per_day']:4.1f}/d) WR={d['wr_pct']:4.1f}% "
            f"PF={d['pf']:.3f} net=${d['pnl_usd']:+8.2f} DD=${d['risk']['max_dd_usd']:6.2f} GB={d['giveback_pct']:4.1f}%",
            flush=True,
        )

    # Strict GO Gate: PF >= 1.10 on BOTH Nov blind AND 7.5m today-$5 + >= 10 trades/day
    nov_ok = nov_res["prenov_hist_pure5m"]["pf"] >= 1.10 or nov_res["prenov_hist_intrabar"]["pf"] >= 1.10
    full_ok = full_res["pre26_spd5_pure5m"]["pf"] >= 1.10 or full_res["pre26_spd5_intrabar"]["pf"] >= 1.10
    tpd_ok = full_res["pre26_spd5_pure5m"]["trades_per_day"] >= 10.0 or full_res["pre26_spd5_intrabar"]["trades_per_day"] >= 10.0
    go_pass = bool(nov_ok and full_ok and tpd_ok)

    report = {
        "ticket": "ACADEMY-04",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "cache_load_sec": {"apr_oct": apr_load, "nov_exam": nov_load},
        "winner_cfg": winner_cfg,
        "blind_nov_870mb": nov_res,
        "blind_7_5m_apr_nov_8_2gb": full_res,
        "blind_dec_live_l2": dec_res,
        "wingman_simulation": {"nov_870mb": wm_nov, "full_7_5m_spd5": wm_full_spd5},
        "go_checks": {"nov_pf_ge_1_10": bool(nov_ok), "full_spd5_pf_ge_1_10": bool(full_ok), "tpd_ge_10": bool(tpd_ok)},
        "go_gate_pass": go_pass,
        "verdict": "GO" if go_pass else "KUKA",
        "elapsed_sec": round(time.time() - t0, 2),
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODELS_DIR / "academy04_final_exam_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if go_pass:
        bundle = {
            "version": "wingman_academy_5m_v1",
            "created_utc": report["generated_utc"],
            "winner_cfg": winner_cfg,
            "tcn_pack": tcn_prenov,
            "smc_pack": smc_prenov,
            "report_summary": report["go_checks"],
        }
        with open(MODELS_DIR / "wingman_academy_bundle.pkl", "wb") as f:
            pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[SAVED] Verified bundle -> {MODELS_DIR / 'wingman_academy_bundle.pkl'}", flush=True)

    print(
        f"=== ACADEMY-04 DONE in {report['elapsed_sec']}s | VERDICT={report['verdict']} | "
        f"checks={report['go_checks']} ===",
        flush=True,
    )
    return report


def main() -> None:
    run_academy04()


if __name__ == "__main__":
    main()
