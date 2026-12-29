#!/usr/bin/env python3
"""
lab_f3_hybrid_pajzs_legzsak_eval.py — LAB-F3: Hybrid Dynamic Two-Way MCTS Pajzs–Légzsák
Evaluation on 167M Real IC Markets 1s Ticks (Strictly Leak-Free).

Compares on CAL Apr–Jul -> 3d embargo -> blind AUG–OCT, AUG–OCT SLIP+$1, NOV 870MB, DEC LIVE_L2:
  0_NO_SHIELD
  1_PAJZS_ONLY
  2_LEGZSAK_ONLY
  3_HYBRID_TWO_WAY_MCTS
across BOTH `PILOT_MANUAL_NO_SL` and `LAB_E_WINGMAN`.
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
from wingman_academy.hybrid_pajzs_legzsak import (
    REGIME_LEGZSAK,
    REGIME_NYERO_PAJZS,
    REGIME_PAJZS,
    STYLE_HYBRID,
    STYLE_LEGZSAK_ONLY,
    STYLE_PAJZS_ONLY,
    mcts_choose_hybrid_dist_nb,
)
from wingman_academy.lab_e3_multi_horizon_consensus import score_full_mh
from wingman_academy.lab_f_mcts_rearguard_shield import _compute_opp_zone_dist
from wingman_academy.smc_short_horizon import build_causal_smc_features


@njit(cache=False)
def sim_single_trade_hybrid_1s(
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
    er_20: float,
    is_shock: int,
    mode: int,  # -1=NO_SHIELD, 0=HYBRID, 1=PAJZS_ONLY, 2=LEGZSAK_ONLY
    pilot_tp_pts: float,
    pilot_sl_pts: float,
    pilot_c_sec: int,
    pilot_c_pts: float,
    pilot_max_h: int,
    lot_size: float = LOT_SIZE,
    extra_slip_per_side: float = 0.0,
) -> Tuple[float, float, float, float, float, int, int, int, int, int]:
    """
    Strictly pessimistic 1s simulation of Hybrid Dynamic Two-Way MCTS Pajzs–Légzsák.
    Returns:
      (combined_usd, pilot_usd, shield_usd, min_adv_pts, peak_pilot_pts,
       trig_pajzs, trig_legzsak, trig_nyero, exit_ts, manual_closed_by_wm)
    """
    n_s1 = len(s1_ts)
    t_ent = s1_ts[i_ent]
    entry_px = (ask_last[i_ent] + extra_slip_per_side) if side == 1 else (bid_last[i_ent] - extra_slip_per_side)
    spread_pts = max(0.5, ask_last[i_ent] - bid_last[i_ent])
    atr_eff = atr if atr >= 20.0 else 80.0
    rebound_arm = max(38.0, 0.42 * atr_eff)
    rebound_trail = max(16.0, 0.18 * atr_eff)
    unwind_loss = max(42.0, 0.48 * atr_eff)

    pend_active = False
    pend_price = 0.0
    pend_rel = -1e9
    last_reg = -1
    sh_open = False
    sh_entry_px = 0.0
    sh_best_fav = 0.0
    sh_arm_bar = -1
    sh_is_profit_lock = False
    sh_realized_pts = 0.0
    triggers_used = 0
    max_triggers = 1
    trig_paj = 0
    trig_leg = 0
    trig_nye = 0
    next_eval_ts = t_ent

    if mode >= 0:
        fast_chop0 = 1 if (er_20 < 0.30 or is_shock == 1) else 0
        rc, _, t_rel, _, _ = mcts_choose_hybrid_dist_nb(
            0.0, 0.0, atr_eff, side, opp_zone_dist_pts, p_tcn_1m, p_tcn_3m, p_smc_3m,
            er_20, is_shock, fast_chop0, mode, 75.0, spread_pts, 80, 12, 0.45, 1337 + i_ent,
        )
        pend_rel = t_rel
        pend_price = (entry_px + pend_rel) if side == 1 else (entry_px - pend_rel)
        pend_active = True
        last_reg = rc
        next_eval_ts = t_ent + 15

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

        # 1) Check pending trigger BEFORE updating peak or moving pending!
        if pend_active and (not sh_open) and triggers_used < max_triggers:
            hit = (sh_hit_px <= pend_price) if side == 1 else (sh_hit_px >= pend_price)
            if hit:
                pend_active = False
                sh_open = True
                triggers_used += 1
                if side == 1:
                    sh_entry_px = min(pend_price, bid_last[j]) - extra_slip_per_side
                    sh_rel_at_trig = sh_entry_px - entry_px
                else:
                    sh_entry_px = max(pend_price, ask_last[j]) + extra_slip_per_side
                    sh_rel_at_trig = entry_px - sh_entry_px
                sh_is_profit_lock = sh_rel_at_trig > 0.0
                if sh_is_profit_lock:
                    trig_nye += 1
                elif last_reg == REGIME_LEGZSAK:
                    trig_leg += 1
                else:
                    trig_paj += 1
                sh_best_fav = 0.0
                sh_arm_bar = -1

        # 2) Post-trigger shield management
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

            sig_fav = ((0.45 * (p_tcn_1m - 0.5) + 0.30 * (p_tcn_3m - 0.5) + 0.25 * (p_smc_3m - 0.5)) * side) > 0.01
            if sh_adv_pts <= -unwind_loss and sig_fav and is_shock == 0:
                sh_realized_pts += (-unwind_loss - extra_slip_per_side)
                sh_open = False
            elif sh_arm_bar >= 0:
                trail_lvl = sh_best_fav - rebound_trail
                if j == sh_arm_bar:
                    if sh_cur_pts <= trail_lvl:
                        sh_realized_pts += (sh_cur_pts - extra_slip_per_side)
                        sh_open = False
                elif sh_adv_pts <= trail_lvl:
                    sh_realized_pts += (trail_lvl - extra_slip_per_side)
                    sh_open = False
                elif sh_cur_pts <= trail_lvl:
                    sh_realized_pts += (sh_cur_pts - extra_slip_per_side)
                    sh_open = False

        # 3) Check Pilot's own exit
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

        # 4) Update peak & dynamic two-way pending
        if p_fav_pts > peak_pilot_pts:
            peak_pilot_pts = p_fav_pts

        if mode >= 0 and (not sh_open) and triggers_used < max_triggers and ts_j >= next_eval_ts:
            next_eval_ts = ts_j + 15
            # Estimate rolling 1m chop directly from recent 60s range (strictly causal!)
            j0 = j - 60 if j >= 60 else i_ent
            hi60 = bid_max[j]
            lo60 = bid_min[j]
            for kk in range(j0, j):
                if bid_max[kk] > hi60:
                    hi60 = bid_max[kk]
                if bid_min[kk] < lo60:
                    lo60 = bid_min[kk]
            rng60 = hi60 - lo60
            fast_chop = 1 if (er_20 < 0.30 or is_shock == 1 or rng60 > 0.55 * atr_eff) else 0
            cur_spd = max(0.5, ask_last[j] - bid_last[j])
            rc, _, cand_rel, _, _ = mcts_choose_hybrid_dist_nb(
                p_cur_pts, peak_pilot_pts, atr_eff, side, opp_zone_dist_pts,
                p_tcn_1m, p_tcn_3m, p_smc_3m, er_20, is_shock, fast_chop,
                mode, 75.0, cur_spd, 80, 12, 0.45, 1337 + j,
            )
            min_buf = 12.0 if rc == REGIME_NYERO_PAJZS else 22.0
            if cand_rel > p_cur_pts - min_buf:
                cand_rel = p_cur_pts - min_buf
            if rc == REGIME_NYERO_PAJZS:
                if cand_rel >= 18.0 and (cand_rel > pend_rel + 4.0):
                    pend_rel = cand_rel
                    pend_price = (entry_px + pend_rel) if side == 1 else (entry_px - pend_rel)
                    last_reg = rc
            elif rc == REGIME_LEGZSAK:
                if (p_cur_pts - pend_rel) < 120.0 and (cand_rel < pend_rel - 10.0):
                    pend_rel = cand_rel
                    pend_price = (entry_px + pend_rel) if side == 1 else (entry_px - pend_rel)
                    last_reg = rc
                elif cand_rel > pend_rel + 6.0:
                    pend_rel = cand_rel
                    pend_price = (entry_px + pend_rel) if side == 1 else (entry_px - pend_rel)
                    last_reg = rc
            else:
                if cand_rel > pend_rel + 6.0:
                    pend_rel = cand_rel
                    pend_price = (entry_px + pend_rel) if side == 1 else (entry_px - pend_rel)
                    last_reg = rc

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
    return (pilot_usd + shield_usd, pilot_usd, shield_usd, min_adv_pts, peak_pilot_pts, trig_paj, trig_leg, trig_nye, exit_ts, 0)


def _summ(res_list: List[Tuple], days: float, base_net: float = 0.0) -> Dict[str, Any]:
    arr = np.array([r[0] for r in res_list], dtype=np.float64)
    min_adv = np.array([r[3] for r in res_list], dtype=np.float64)
    peak_p = np.array([r[4] for r in res_list], dtype=np.float64)
    wins = arr[arr > 0]
    losses = arr[arr < 0]
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    pf = gp / gl if gl > 1e-9 else 0.0
    eq = np.cumsum(arr)
    peak = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    maxdd = float(np.max(peak - eq)) if len(eq) else 0.0
    s_sorted = np.sort(arr)
    cvar95 = float(np.mean(s_sorted[: max(1, int(math.ceil(0.05 * len(s_sorted))))]))
    net = float(arr.sum())
    return {
        "n": int(len(arr)),
        "tpd": round(len(arr) / max(days, 1.0), 2),
        "net": round(net, 2),
        "delta": round(net - base_net, 2),
        "pf": round(pf, 3),
        "wr": round(100.0 * float(np.mean(arr > 0)), 1),
        "maxdd": round(maxdd, 2),
        "cvar95_usd": round(cvar95, 3),
        "worst_usd": round(float(np.min(arr)), 3),
        "crash_saves": int(np.sum((min_adv <= -140.0) & (arr > -1.75))),
        "crash_total": int(np.sum(min_adv <= -140.0)),
        "profit_saves": int(np.sum((peak_p >= 85.0) & (arr > 0.15))),
        "profit_total": int(np.sum(peak_p >= 85.0)),
        "trig_pajzs": int(sum(r[5] for r in res_list)),
        "trig_legzsak": int(sum(r[6] for r in res_list)),
        "trig_nyero": int(sum(r[7] for r in res_list)),
        "manual_closed": int(sum(r[9] for r in res_list)),
    }


def _run_slice(s1, sc, close_px_5m, zones_5m, t_lo, t_hi, days, profile, slip=0.0):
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
    opp_z = _compute_opp_zone_dist(close_px_5m, zones_5m, side_all)
    bar_idxs = np.nonzero((cts_all >= t_lo) & (cts_all < t_hi) & (side_all != 0))[0]

    s1_ts, bl, al, bmin, bmax, amin, amax = s1["ts"], s1["bid_last"], s1["ask_last"], s1["bid_min"], s1["bid_max"], s1["ask_min"], s1["ask_max"]
    entries = []
    next_free = -1
    for bi in bar_idxs:
        c_ts = int(cts_all[bi])
        if c_ts < next_free:
            continue
        i0 = int(np.searchsorted(s1_ts, c_ts, side="right"))
        if i0 >= len(s1_ts) or (s1_ts[i0] - c_ts > 60):
            continue
        atr = max(10.0, float(sc["atr"][bi])) if float(sc["atr"][bi]) > 10.0 else 100.0
        side = int(side_all[bi])
        pb = min(60.0, max(15.0, 0.25 * atr))
        m0 = 0.5 * (bl[i0] + al[i0])
        dl = int(s1_ts[i0]) + 120
        i_ent = -1
        j = i0 + 1
        while j < len(s1_ts) and s1_ts[j] <= dl:
            if s1_ts[j] - s1_ts[j - 1] > 60:
                break
            if (0.5 * (bl[j] + al[j]) - m0) * side <= -pb and (al[j] - bl[j]) <= 12.0:
                i_ent = j
                break
            j += 1
        if i_ent < 0:
            continue
        curve_ok = (sc["tcn_p5"][bi] > 0.5 and sc["tcn_p10"][bi] > 0.5) if side == 1 else (sc["tcn_p5"][bi] < 0.5 and sc["tcn_p10"][bi] < 0.5)
        is_mom = int((sc["er_20"][bi] >= 0.28) and (sc["mfe5"][bi] >= sc["q_run"]) and (not sc["is_shock"][bi]) and curve_ok)
        entries.append((i_ent, side, atr, float(opp_z[bi]), float(sc["tcn_p4"][bi, 0]), float(sc["tcn_p4"][bi, 2]), float(sc["smc_p4"][bi, 2]), float(sc["er_20"][bi]), int(sc["is_shock"][bi]), 900 if is_mom else 360))
        next_free = int(s1_ts[i_ent]) + 30

    if profile == "PILOT_MANUAL_NO_SL":
        tp, sl, cs, cp, fh = 220.0, 500.0, 0, 0.0, 1200
    else:
        tp, sl, cs, cp, fh = 120.0, 180.0, 120, 70.0, 0

    modes = [(-1, "0_NO_SHIELD"), (STYLE_PAJZS_ONLY, "1_PAJZS_ONLY"), (STYLE_LEGZSAK_ONLY, "2_LEGZSAK_ONLY"), (STYLE_HYBRID, "3_HYBRID_TWO_WAY_MCTS")]
    out = {}
    base_net = 0.0
    for mc, mn in modes:
        res = []
        busy = -1
        for (i_ent, side, atr, oz, pt1, pt3, ps3, er, ish, mh) in entries:
            if int(s1_ts[i_ent]) < busy:
                continue
            r = sim_single_trade_hybrid_1s(s1_ts, bl, al, bmin, bmax, amin, amax, i_ent, side, atr, oz, pt1, pt3, ps3, er, ish, mc, tp, sl, cs, cp, fh if fh > 0 else mh, LOT_SIZE, slip)
            res.append(r)
            busy = int(r[8])
        sm = _summ(res, days, base_net if mc >= 0 else 0.0)
        if mc == -1:
            base_net = sm["net"]
            sm["delta"] = 0.0
        out[mn] = sm
    return out


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _ = mcts_choose_hybrid_dist_nb(0.0, 0.0, 100.0, 1, 52.0, 0.56, 0.55, 0.53, 0.5, 0, 0, STYLE_HYBRID, 75.0, 5.0, 80, 12, 0.45, 42)
    tl0 = time.perf_counter()
    for k in range(200):
        _ = mcts_choose_hybrid_dist_nb(0.0, 0.0, 100.0, 1, 52.0, 0.56, 0.55, 0.53, 0.5, 0, k % 2, STYLE_HYBRID, 75.0, 5.0, 80, 12, 0.45, 42 + k)
    lat_ms = (time.perf_counter() - tl0) * 1000.0 / 200.0
    print(f"[HYBRID MCTS LATENCY] {lat_ms:.3f} ms / decision", flush=True)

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

    _ = sim_single_trade_hybrid_1s(apr_s5["ts"][:300], apr_s5["bid_last"][:300], apr_s5["ask_last"][:300], apr_s5["bid_min"][:300], apr_s5["bid_max"][:300], apr_s5["ask_min"][:300], apr_s5["ask_max"][:300], 0, 1, 100.0, 50.0, 0.55, 0.54, 0.52, 0.5, 0, STYLE_HYBRID, 220.0, 500.0, 0, 0.0, 200)

    rep = {"generated_utc": datetime.now(timezone.utc).isoformat(), "mcts_latency_ms": round(lat_ms, 3), "profiles": {}}
    for prof in ("PILOT_MANUAL_NO_SL", "LAB_E_WINGMAN"):
        print(f"\n=== LAB-F3 HYBRID PAJZS-LEGZSAK: {prof} ===", flush=True)
        pr = {
            "cal_apr_jul": _run_slice(apr_s5, sc_apr, b5_apr["close"].to_numpy(), z_apr, 0, cal_end, 122.0, prof, 0.0),
            "oos_aug_oct": _run_slice(apr_s5, sc_apr, b5_apr["close"].to_numpy(), z_apr, oos_start, 2_000_000_000, 87.0, prof, 0.0),
            "oos_aug_oct_slip1": _run_slice(apr_s5, sc_apr, b5_apr["close"].to_numpy(), z_apr, oos_start, 2_000_000_000, 87.0, prof, 1.0),
            "oos_nov": _run_slice(nov_s5, sc_nov, b5_nov["close"].to_numpy(), z_nov, 0, 2_000_000_000, nov_days, prof, 0.0),
            "oos_dec": _run_slice(dec_1s, sc_dec, b5_dec["close"].to_numpy(), z_dec, 0, 2_000_000_000, dec_days, prof, 0.0),
        }
        rep["profiles"][prof] = pr
        for sn, sd in pr.items():
            print(f"  [{sn}]", flush=True)
            for mn, m in sd.items():
                print(
                    f"    {mn:22s} | n={m['n']:3d} | net=${m['net']:+6.2f} (d=${m['delta']:+6.2f}) | PF={m['pf']:.3f} | "
                    f"WR={m['wr']:4.1f}% | DD=${m['maxdd']:5.2f} | CVaR95=${m['cvar95_usd']:+6.3f} | Worst=${m['worst_usd']:+6.3f} | "
                    f"CrSave={m['crash_saves']}/{m['crash_total']} PrSave={m['profit_saves']}/{m['profit_total']} | "
                    f"P/L/N={m['trig_pajzs']}/{m['trig_legzsak']}/{m['trig_nyero']} | ManClosed={m['manual_closed']}",
                    flush=True,
                )
    rep["elapsed_sec"] = round(time.time() - t0, 2)
    out = MODELS_DIR / "lab_f3_hybrid_report.json"
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out} in {rep['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
