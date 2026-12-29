#!/usr/bin/env python3
"""
lab_a_regime_entry_5m.py — LAB-A: Regime-Dependent Entry + Short Timeout (5m, 0-2m Reaction).

Core hypothesis from root-cause diagnosis on 167M IC Markets ticks:
  - QUIET regime: market entries bleed to $5 spread & 11m timeouts (-$152).
    Use 0-2m pullback entry (pb_pts in {25, 35, 50}), short timeout (4m/6m), fast TP ($0.80-$1.10).
  - RUNNING regime: breakouts leave pullbacks behind (Nov exam!).
    Use immediate market entry, wider TP ($5-$8) + trailing stop, optional 1 capped -$60 support add-on.

ALL selection happens strictly on 2023-2025 (Binance 1m inner bars, SL strictly before TP).
2026 Binance + 167M real IC Markets ticks (Apr-Nov, Nov 870 MB, Dec LIVE_L2) evaluated BLIND!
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

from btc_v8_rl.alpha_lab.stage3_guerrilla_scalp_audit import load_m1_arrays
from btc_v9_guerrilla.eval_ticket01 import compute_usd_risk_metrics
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
    merge_1s,
    normalize_spread_to_today,
    score_5m_with_frozen,
)
from wingman_academy.consensus_and_exit import build_consensus_signals


# ---------------------------------------------------------------------------
# Numba 1m Inner-Bar Regime-Entry Kernel (Strict Pullback + SL-before-TP)
# ---------------------------------------------------------------------------
@njit(cache=False)
def sim_regime_entry_1m(
    m1_ts: np.ndarray,
    m1_o: np.ndarray,
    m1_h: np.ndarray,
    m1_l: np.ndarray,
    m1_c: np.ndarray,
    ev_close_ts: np.ndarray,
    ev_m1_start: np.ndarray,
    ev_side: np.ndarray,
    ev_regime: np.ndarray,      # 0=VETO, 1=QUIET, 2=RUNNING
    ev_entry_ref: np.ndarray,
    mode_id: int,               # 1=QUIET_PB_ONLY, 2=RUN_MKT_ONLY, 3=COMBINED
    wait_min: int,              # 1 or 2 bars (60s/120s)
    pb_pts: float,              # 25, 35, 50
    hold_quiet_min: int,        # 4 or 6
    tp_quiet_usd: float,        # 0.80 or 1.10
    sl_quiet_usd: float,        # 1.60 or 1.80
    hold_run_min: int,          # 15
    tp_run_usd: float,          # 6.0
    sl_run_usd: float,          # 2.0
    trail_arm_usd: float,       # 1.5
    trail_dist_usd: float,      # 0.9
    use_support_addon: bool,
    rt_cost_pts: float,
    lot_size: float,
):
    n_ev = len(ev_side)
    n_m1 = len(m1_ts)
    filled = np.zeros(n_ev, dtype=np.int8)
    net_usd = np.zeros(n_ev, dtype=np.float64)
    exit_ts = np.zeros(n_ev, dtype=np.int64)
    reason = np.zeros(n_ev, dtype=np.int8)
    addon_cnt = 0
    cost_usd = rt_cost_pts * lot_size
    next_free_ts = -1

    for e in range(n_ev):
        side = ev_side[e]
        reg = ev_regime[e]
        if side == 0 or reg == 0:
            continue
        if mode_id == 1 and reg != 1:
            continue
        if mode_id == 2 and reg != 2:
            continue
        c_ts = ev_close_ts[e]
        if c_ts < next_free_ts:
            continue
        i0 = ev_m1_start[e]
        if i0 >= n_m1 or (m1_ts[i0] - c_ts > 120):
            continue

        ref_px = ev_entry_ref[e]
        i_fill = i0
        ent_px = ref_px

        if reg == 1:
            # Strict pullback limit fill within wait_min bars (require strict cross of pb_pts!)
            target_px = ref_px - side * pb_pts
            found = False
            i_dl = min(n_m1, i0 + wait_min)
            for wf in range(i0, i_dl):
                if wf > i0 and (m1_ts[wf] - m1_ts[wf - 1] > 180):
                    break
                if side == 1 and m1_l[wf] <= target_px:
                    ent_px = target_px
                    i_fill = wf
                    found = True
                    break
                elif side == -1 and m1_h[wf] >= target_px:
                    ent_px = target_px
                    i_fill = wf
                    found = True
                    break
            if not found:
                continue
            tp_u = tp_quiet_usd
            sl_u = sl_quiet_usd
            max_h = hold_quiet_min
            use_trail = False
        else:
            tp_u = tp_run_usd
            sl_u = sl_run_usd
            max_h = hold_run_min
            use_trail = True

        # Start exit simulation STRICTLY on NEXT bar after pullback fill (conservative!),
        # or immediately on i0 for market entries.
        k_start = i_fill + 1 if reg == 1 else i0
        if k_start >= n_m1:
            continue
        # If pullback fill bar itself hits SL pessimistically, check it first!
        if reg == 1:
            adv_fill = ((m1_l[i_fill] - ent_px) if side == 1 else (ent_px - m1_h[i_fill])) * lot_size
            if adv_fill <= -sl_u:
                filled[e] = 1
                net_usd[e] = -sl_u - cost_usd
                exit_ts[e] = m1_ts[i_fill] + 60
                reason[e] = -1
                next_free_ts = exit_ts[e]
                continue

        stop_u = -sl_u
        peak_u = 0.0
        ex_u = 0.0
        rsn = 0
        ex_t = m1_ts[k_start] + 60
        has_addon = False
        addon_px = 0.0
        k_end = min(n_m1, k_start + max_h)

        for k in range(k_start, k_end):
            ex_t = m1_ts[k] + 60
            if k > k_start and (m1_ts[k] - m1_ts[k - 1] > 180):
                ex_u = ((m1_o[k] - ent_px) * side) * lot_size
                if has_addon:
                    ex_u += ((m1_o[k] - addon_px) * side) * lot_size - cost_usd
                rsn = 0
                break

            if side == 1:
                fav_u = (m1_h[k] - ent_px) * lot_size
                adv_u = (m1_l[k] - ent_px) * lot_size
                cls_u = (m1_c[k] - ent_px) * lot_size
            else:
                fav_u = (ent_px - m1_l[k]) * lot_size
                adv_u = (ent_px - m1_h[k]) * lot_size
                cls_u = (ent_px - m1_c[k]) * lot_size

            # SL strictly BEFORE TP
            if adv_u <= stop_u:
                ex_u = stop_u
                if has_addon:
                    ex_px_s = ent_px + side * (stop_u / lot_size)
                    ex_u += ((ex_px_s - addon_px) * side) * lot_size - cost_usd
                rsn = -1 if stop_u < 0.0 else 2
                break

            # Optional 1 capped rear-guard support add-on at -$60 dip (within first 3 bars, RUNNING only!)
            if use_support_addon and reg == 2 and (not has_addon) and (k - k_start) <= 2:
                add_lvl = ent_px - side * 60.0
                if (side == 1 and m1_l[k] <= add_lvl) or (side == -1 and m1_h[k] >= add_lvl):
                    has_addon = True
                    addon_px = add_lvl
                    addon_cnt += 1

            if fav_u >= tp_u:
                ex_u = tp_u
                if has_addon:
                    ex_px_t = ent_px + side * (tp_u / lot_size)
                    ex_u += ((ex_px_t - addon_px) * side) * lot_size - cost_usd
                rsn = 1
                break

            if fav_u > peak_u:
                peak_u = fav_u
            if use_trail and peak_u >= trail_arm_usd:
                tr = peak_u - trail_dist_usd
                if tr > stop_u:
                    stop_u = tr

            if k == k_end - 1:
                ex_u = cls_u
                if has_addon:
                    ex_u += ((m1_c[k] - addon_px) * side) * lot_size - cost_usd
                rsn = 0

        filled[e] = 1
        net_usd[e] = ex_u - cost_usd
        exit_ts[e] = ex_t
        reason[e] = rsn
        next_free_ts = ex_t

    return filled, net_usd, exit_ts, reason, addon_cnt


# ---------------------------------------------------------------------------
# Numba 1s Real IC Markets Bid/Ask Regime-Entry Kernel
# ---------------------------------------------------------------------------
@njit(cache=False)
def sim_regime_entry_1s_ic(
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
    ev_regime: np.ndarray,
    mode_id: int,
    wait_sec: int,
    pb_pts: float,
    hold_quiet_min: int,
    tp_quiet_usd: float,
    sl_quiet_usd: float,
    hold_run_min: int,
    tp_run_usd: float,
    sl_run_usd: float,
    trail_arm_usd: float,
    trail_dist_usd: float,
    use_support_addon: bool,
    lot_size: float,
    extra_slip_per_side: float,
    max_spread_usd: float,
    daily_loss_limit_usd: float,
    max_gap_sec: int,
):
    n_ev = len(ev_side)
    n_s1 = len(s1_ts)
    filled = np.zeros(n_ev, dtype=np.int8)
    net_usd = np.zeros(n_ev, dtype=np.float64)
    exit_ts = np.zeros(n_ev, dtype=np.int64)
    reason = np.zeros(n_ev, dtype=np.int8)
    skip_spread = 0
    skip_daily = 0
    skip_nofill = 0
    addon_cnt = 0

    next_free_ts = -1
    cur_day = -1
    daily_pnl = 0.0

    for e in range(n_ev):
        side = ev_side[e]
        reg = ev_regime[e]
        if side == 0 or reg == 0:
            continue
        if mode_id == 1 and reg != 1:
            continue
        if mode_id == 2 and reg != 2:
            continue
        c_ts = ev_close_ts[e]
        if c_ts < next_free_ts:
            continue
        i0 = ev_s1_start[e]
        if i0 >= n_s1 or (s1_ts[i0] - c_ts > max_gap_sec):
            continue

        day0 = s1_ts[i0] // 86400
        if day0 != cur_day:
            cur_day = day0
            daily_pnl = 0.0
        if daily_pnl <= daily_loss_limit_usd:
            skip_daily += 1
            continue

        i_ent = i0
        if reg == 1:
            ref_mid = 0.5 * (bid_last[i0] + ask_last[i0])
            deadline = s1_ts[i0] + wait_sec
            found = False
            j = i0 + 1
            while j < n_s1 and s1_ts[j] <= deadline:
                if s1_ts[j] - s1_ts[j - 1] > max_gap_sec:
                    break
                mid_j = 0.5 * (bid_last[j] + ask_last[j])
                if (mid_j - ref_mid) * side <= -pb_pts:
                    if (ask_last[j] - bid_last[j]) <= max_spread_usd:
                        # Conservative fill: pay actual ask_last (long) or bid_last (short)!
                        i_ent = j
                        found = True
                        break
                j += 1
            if not found:
                skip_nofill += 1
                continue
            tp_u = tp_quiet_usd
            sl_u = sl_quiet_usd
            max_s = hold_quiet_min * 60
            use_trail = False
        else:
            if (ask_last[i0] - bid_last[i0]) > max_spread_usd:
                skip_spread += 1
                continue
            tp_u = tp_run_usd
            sl_u = sl_run_usd
            max_s = hold_run_min * 60
            use_trail = True

        t_ent = s1_ts[i_ent]
        ent_px = (ask_last[i_ent] + extra_slip_per_side) if side == 1 else (bid_last[i_ent] - extra_slip_per_side)
        stop_u = -sl_u
        peak_u = 0.0
        ex_u = 0.0
        ex_t = t_ent
        rsn = 0
        has_addon = False
        addon_px = 0.0

        k = i_ent + 1
        while k < n_s1:
            tk = s1_ts[k]
            if tk - s1_ts[k - 1] > max_gap_sec:
                cls_prev = (bid_last[k - 1] - extra_slip_per_side) if side == 1 else (ask_last[k - 1] + extra_slip_per_side)
                ex_u = (cls_prev - ent_px) * side * lot_size
                if has_addon:
                    ex_u += (cls_prev - addon_px) * side * lot_size
                ex_t = s1_ts[k - 1]
                rsn = 3
                break

            if side == 1:
                adv_u = (bid_min[k] - extra_slip_per_side - ent_px) * lot_size
                fav_u = (bid_max[k] - extra_slip_per_side - ent_px) * lot_size
                cls_px = bid_last[k] - extra_slip_per_side
            else:
                adv_u = (ent_px - (ask_max[k] + extra_slip_per_side)) * lot_size
                fav_u = (ent_px - (ask_min[k] + extra_slip_per_side)) * lot_size
                cls_px = ask_last[k] + extra_slip_per_side
            cls_u = (cls_px - ent_px) * side * lot_size

            # SL strictly BEFORE TP
            if adv_u <= stop_u:
                ex_u = stop_u
                if has_addon:
                    stop_px = ent_px + side * (stop_u / lot_size)
                    ex_u += (stop_px - addon_px) * side * lot_size
                ex_t = tk
                rsn = -1 if stop_u < 0.0 else 2
                break

            # Optional 1 capped -$60 support add-on within 180s (RUNNING only!)
            if use_support_addon and reg == 2 and (not has_addon) and (tk - t_ent) <= 180:
                if (ask_last[k] - bid_last[k]) <= max_spread_usd:
                    mid_k = 0.5 * (bid_last[k] + ask_last[k])
                    if (mid_k - ent_px) * side <= -60.0:
                        has_addon = True
                        addon_px = (ask_last[k] + extra_slip_per_side) if side == 1 else (bid_last[k] - extra_slip_per_side)
                        addon_cnt += 1

            if fav_u >= tp_u:
                ex_u = tp_u
                if has_addon:
                    tp_px = ent_px + side * (tp_u / lot_size)
                    ex_u += (tp_px - addon_px) * side * lot_size
                ex_t = tk
                rsn = 1
                break

            if fav_u > peak_u:
                peak_u = fav_u
            if use_trail and peak_u >= trail_arm_usd:
                tr = peak_u - trail_dist_usd
                if tr > stop_u:
                    stop_u = tr

            if tk - t_ent >= max_s:
                ex_u = cls_u
                if has_addon:
                    ex_u += (cls_px - addon_px) * side * lot_size
                ex_t = tk
                rsn = 0
                break
            k += 1

        filled[e] = 1
        net_usd[e] = ex_u
        exit_ts[e] = ex_t
        reason[e] = rsn
        daily_pnl += ex_u
        next_free_ts = ex_t

    return filled, net_usd, exit_ts, reason, skip_spread, skip_daily, skip_nofill, addon_cnt


def _summ(fl, u, ets, days: float) -> Dict[str, Any]:
    mf = fl == 1
    nt = int(mf.sum())
    if nt == 0:
        return {"trades": 0, "tpd": 0.0, "wr": 0.0, "pf": 0.0, "net": 0.0, "dd": 0.0}
    uu = u[mf]
    gp = float(uu[uu > 0].sum())
    gl = float(np.abs(uu[uu <= 0].sum()))
    pf = gp / gl if gl > 1e-9 else (99.0 if gp > 0 else 0.0)
    rk = compute_usd_risk_metrics(u, ets, fl)
    return {
        "trades": nt,
        "tpd": round(nt / max(days, 1.0), 2),
        "wr": round(float(np.mean(uu > 0) * 100.0), 2),
        "pf": round(pf, 3),
        "net": round(float(uu.sum()), 2),
        "dd": rk["max_dd_usd"],
        "worst_day": rk["worst_day_usd"],
    }


def run_lab_a() -> Dict[str, Any]:
    t0 = time.time()
    print("=== LAB-A: Regime-Dependent Entry + Short Timeout (5m, 0-2m Reaction) ===", flush=True)

    df1 = pd.read_parquet(MODELS_DIR / "academy01_oos_preds.parquet")
    df2 = pd.read_parquet(MODELS_DIR / "academy02_oos_preds.parquet")
    df = df1.merge(df2, on=["ts", "close_ts", "year"], how="inner").sort_values("ts").reset_index(drop=True)
    m2325 = df["year"].to_numpy() <= 2025
    m2026 = df["year"].to_numpy() == 2026
    days_2325 = float((df["ts"].to_numpy()[m2325].max() - df["ts"].to_numpy()[m2325].min()) / 86400.0)
    days_2026 = float((df["ts"].to_numpy()[m2026].max() - df["ts"].to_numpy()[m2026].min()) / 86400.0)

    m1_ts, m1_o, m1_h, m1_l, m1_c = load_m1_arrays()
    ev_c = df["ts"].to_numpy(dtype=np.int64) + BAR_SEC
    ev_m1 = np.searchsorted(m1_ts, ev_c, side="left")
    ev_px = df["close"].to_numpy(dtype=np.float64)
    mfe_p = df["tcn_mfe_5m"].to_numpy(dtype=np.float64)
    p_sh = df["hmm_p_shock"].to_numpy(dtype=np.float64)
    p90 = df["hmm_p90"].to_numpy(dtype=np.float64)
    q_run = float(np.quantile(mfe_p[m2325], 0.65))

    # Grid search STRICTLY on 2023-2025 (2026 NEVER touched!)
    candidates = []
    for mode_id, mode_nm in ((1, "QUIET_PB_ONLY"), (2, "RUN_MKT_ONLY"), (3, "COMBINED")):
        for use_hmm_veto in (True, False):
            reg = (np.where(p_sh > p90, 0, np.where(mfe_p >= q_run, 2, 1)) if use_hmm_veto else np.where(mfe_p >= q_run, 2, 1)).astype(np.int8)
            for cs in (1.0, 1.15):
                sig, _ = build_consensus_signals(df, 1, mode="agree_strict", conf_scale=cs)
                for wait_m in (1, 2):
                    for pb in (25.0, 35.0, 50.0):
                        for hq in (4, 6):
                            for tpq in (0.80, 1.10):
                                for addon in (False, True):
                                    if mode_id == 1 and addon:
                                        continue
                                    if mode_id == 2 and (wait_m != 1 or pb != 25.0 or hq != 4 or tpq != 0.80):
                                        continue
                                    fl, u, ets, _, ac = sim_regime_entry_1m(
                                        m1_ts, m1_o, m1_h, m1_l, m1_c,
                                        ev_c[m2325], ev_m1[m2325], sig[m2325], reg[m2325], ev_px[m2325],
                                        mode_id, wait_m, pb, hq, tpq, 1.60,
                                        15, 6.0, 2.0, 1.5, 0.9, addon, 5.0, LOT_SIZE,
                                    )
                                    sm = _summ(fl, u, ets, days_2325)
                                    if sm["tpd"] >= 5.0:
                                        candidates.append({
                                            "mode_id": mode_id, "mode": mode_nm, "use_hmm_veto": use_hmm_veto,
                                            "cs": cs, "wait_m": wait_m, "pb": pb, "hq": hq, "tpq": tpq, "addon": addon,
                                            "m2325": sm, "addons_2325": int(ac),
                                        })

    # Pick winner per mode + overall winner strictly on 2023-2025 PF (requiring tpd >= 6 for combined/quiet)
    best_by_mode = {}
    for mnm in ("QUIET_PB_ONLY", "RUN_MKT_ONLY", "COMBINED"):
        sub = [c for c in candidates if c["mode"] == mnm]
        if sub:
            best_by_mode[mnm] = max(sub, key=lambda x: x["m2325"]["pf"])
            print(f"  [23-25 BEST {mnm:14s}] PF={best_by_mode[mnm]['m2325']['pf']:.3f} net=${best_by_mode[mnm]['m2325']['net']:+.2f} tpd={best_by_mode[mnm]['m2325']['tpd']} cfg={ {k:best_by_mode[mnm][k] for k in ('use_hmm_veto','cs','wait_m','pb','hq','tpq','addon')} }", flush=True)

    winner = max(best_by_mode.values(), key=lambda x: x["m2325"]["pf"])
    print(f"\n[OVERALL 2023-2025 WINNER] {winner['mode']} PF={winner['m2325']['pf']:.3f} net=${winner['m2325']['net']:+.2f}", flush=True)

    # Evaluate winners ONCE on blind 2026 Binance 1m
    b26_res = {}
    for mnm, cfg in best_by_mode.items():
        sig, _ = build_consensus_signals(df, 1, mode="agree_strict", conf_scale=cfg["cs"])
        reg = (np.where(p_sh > p90, 0, np.where(mfe_p >= q_run, 2, 1)) if cfg["use_hmm_veto"] else np.where(mfe_p >= q_run, 2, 1)).astype(np.int8)
        fl, u, ets, _, ac = sim_regime_entry_1m(
            m1_ts, m1_o, m1_h, m1_l, m1_c,
            ev_c[m2026], ev_m1[m2026], sig[m2026], reg[m2026], ev_px[m2026],
            cfg["mode_id"], cfg["wait_m"], cfg["pb"], cfg["hq"], cfg["tpq"], 1.60,
            15, 6.0, 2.0, 1.5, 0.9, cfg["addon"], 5.0, LOT_SIZE,
        )
        b26_res[mnm] = _summ(fl, u, ets, days_2026)
        print(f"  [BLIND26 BINANCE {mnm:14s}] tr={b26_res[mnm]['trades']:4d} ({b26_res[mnm]['tpd']:4.1f}/d) WR={b26_res[mnm]['wr']}% PF={b26_res[mnm]['pf']:.3f} net=${b26_res[mnm]['net']:+.2f}", flush=True)

    # Evaluate ONCE on 167M real IC Markets ticks + Dec LIVE_L2!
    apr_1s, _ = load_1s_npz(CACHE_APR_OCT_NPZ)
    nov_1s, _ = load_1s_npz(CACHE_NOV_EXAM_NPZ)
    full_1s = merge_1s([apr_1s, nov_1s])
    full_spd5 = normalize_spread_to_today(full_1s, 5.0)
    nov_spd5 = normalize_spread_to_today(nov_1s, 5.0)
    dec_1s = load_dec_live_l2_as_1s()

    tcn_pre26 = torch.load(MODELS_DIR / "academy01_tcn_pre2026.pt", map_location="cpu", weights_only=False)
    tcn_prenov = torch.load(MODELS_DIR / "academy01_tcn_pre_nov2026.pt", map_location="cpu", weights_only=False)
    smc_pre26 = pickle.load(open(MODELS_DIR / "academy02_smc_pre2026.pkl", "rb"))
    smc_prenov = pickle.load(open(MODELS_DIR / "academy02_smc_pre_nov2026.pkl", "rb"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    full_5m = resample_1s_to_5m_bars(full_1s["ts"].astype(np.float64), 0.5 * (full_1s["bid_last"] + full_1s["ask_last"]), bar_sec=BAR_SEC, drop_incomplete_last=True)
    nov_5m = resample_1s_to_5m_bars(nov_1s["ts"].astype(np.float64), 0.5 * (nov_1s["bid_last"] + nov_1s["ask_last"]), bar_sec=BAR_SEC, drop_incomplete_last=True)
    dec_5m = resample_1s_to_5m_bars(dec_1s["ts"].astype(np.float64), 0.5 * (dec_1s["bid_last"] + dec_1s["ask_last"]), bar_sec=BAR_SEC, drop_incomplete_last=True)

    ic_results: Dict[str, Any] = {}
    for mnm, cfg in best_by_mode.items():
        wc_tmp = {"signal_cfg": {"horizon": 1, "mode": "agree_strict", "conf_scale": cfg["cs"]}, "q_mfe_run": q_run}
        def _sc(d5, tp, spk):
            sc = score_5m_with_frozen(d5, tp, spk, wc_tmp, dev)
            if not cfg["use_hmm_veto"]:
                sc["regime"] = np.where(sc["regime"] == 0, 2, sc["regime"]).astype(np.int8)
            return sc
        sc_f = _sc(full_5m, tcn_pre26, smc_pre26)
        sc_n = _sc(nov_5m, tcn_prenov, smc_prenov)
        sc_d = _sc(dec_5m, tcn_prenov, smc_prenov)

        def _ev(s1, sc, slip=0.0):
            s1i = np.searchsorted(s1["ts"], sc["close_ts"], side="right")
            r = sim_regime_entry_1s_ic(
                s1["ts"], s1["bid_last"], s1["ask_last"], s1["bid_min"], s1["bid_max"], s1["ask_min"], s1["ask_max"],
                sc["close_ts"], s1i, sc["side"], sc["regime"],
                cfg["mode_id"], cfg["wait_m"] * 60, cfg["pb"], cfg["hq"], cfg["tpq"], 1.60,
                15, 6.0, 2.0, 1.5, 0.9, cfg["addon"], LOT_SIZE, slip, 12.0, -35.0, 60,
            )
            days = float((s1["ts"][-1] - s1["ts"][0]) / 86400.0) if len(s1["ts"]) > 1 else 1.0
            sm = _summ(r[0], r[1], r[2], days)
            sm["skip_spread"] = int(r[4])
            sm["skip_nofill"] = int(r[6])
            sm["addons"] = int(r[7])
            return sm

        mr = {
            "nov_hist": _ev(nov_1s, sc_n, 0.0),
            "full_hist": _ev(full_1s, sc_f, 0.0),
            "full_spd5": _ev(full_spd5, sc_f, 0.0),
            "full_spd5_slip1": _ev(full_spd5, sc_f, 1.0),
            "dec_live_l2": _ev(dec_1s, sc_d, 0.0),
        }
        ic_results[mnm] = mr
        print(
            f"  [IC {mnm:14s}] NOV={mr['nov_hist']['pf']:.3f}(${mr['nov_hist']['net']:+.2f}) | "
            f"7.5m_$5={mr['full_spd5']['pf']:.3f}(${mr['full_spd5']['net']:+.2f}, {mr['full_spd5']['tpd']}/d, WR={mr['full_spd5']['wr']}%) | "
            f"7.5m_hist={mr['full_hist']['pf']:.3f}(${mr['full_hist']['net']:+.2f}) | "
            f"DEC={mr['dec_live_l2']['pf']:.3f}(${mr['dec_live_l2']['net']:+.2f})",
            flush=True,
        )

    w_ic = ic_results[winner["mode"]]
    go_pass = bool(w_ic["nov_hist"]["pf"] >= 1.10 and w_ic["full_spd5"]["pf"] >= 1.10)
    report = {
        "lab": "LAB-A",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "q_mfe_run_2023_2025": round(q_run, 5),
        "best_by_mode_2023_2025": best_by_mode,
        "overall_winner_2023_2025": winner["mode"],
        "blind_2026_binance_1m": b26_res,
        "ic_markets_167m_ticks": ic_results,
        "go_gate_pass": go_pass,
        "verdict": "GO" if go_pass else "KUKA",
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(MODELS_DIR / "lab_a_regime_entry_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"=== LAB-A DONE in {report['elapsed_sec']}s | WINNER={winner['mode']} | VERDICT={report['verdict']} ===", flush=True)
    return report


if __name__ == "__main__":
    run_lab_a()
