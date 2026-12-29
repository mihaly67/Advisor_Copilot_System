#!/usr/bin/env python3
"""
consensus_and_exit.py — ACADEMY-03: TCN <-> SMC (<-> CNN) Consensus Matrix,
Momentum Meter & 5-Tactic Anti-Greed Exit Engine on exact 1m inner bars.

Strict zero-leakage rules:
  - Uses ONLY inner_val-calibrated thresholds from ACADEMY-01/02 (and 02B ONLY if GO).
  - Conflict (TCN vs SMC opposite) = ABSTAIN / VETO (0 trades executed).
  - Pessimistic 1m inner-bar Numba kernel: SL checked STRICTLY before TP.
  - All tactic/parameter selection strictly on 2023-2025; 2026 evaluated ONCE blind!
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from numba import njit

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v8_rl.alpha_lab.stage3_guerrilla_scalp_audit import load_m1_arrays
from wingman_academy import BAR_SEC, LOT_SIZE, MODELS_DIR, WF_YEARS


# ---------------------------------------------------------------------------
# Numba 1m-Inner-Bar Anti-Greed Exit Kernel (SL strictly BEFORE TP!)
# ---------------------------------------------------------------------------
@njit(cache=False)
def sim_exit_tactic_1m(
    m1_ts: np.ndarray,
    m1_o: np.ndarray,
    m1_h: np.ndarray,
    m1_l: np.ndarray,
    m1_c: np.ndarray,
    ev_close_ts: np.ndarray,
    ev_m1_start: np.ndarray,
    ev_side: np.ndarray,       # +1 / -1
    ev_regime: np.ndarray,     # 0=SHOCK_VETO, 1=QUIET_SCALP, 2=RUNNING_MOMENTUM
    ev_entry_px: np.ndarray,
    tactic_id: int,            # 1=E1, 2=E2, 3=E3, 4=E4, 5=E5
    sl_usd: float,
    tp_quiet_usd: float,
    tp_run_usd: float,
    trail_arm_usd: float,
    trail_dist_usd: float,
    cut_min: int,
    cut_loss_usd: float,
    hold_quiet_min: int,
    hold_run_min: int,
    rt_cost_pts: float,        # e.g., $5.00 or $7.00 BTC spread/RT cost (in BTC price pts!)
    lot_size: float,
    allow_overlap: bool,
):
    """
    Simulate exits on exact 1m OHLC bars strictly AFTER signal bar close.
    At lot_size = 0.01: 100.0 BTC pts = $1.00 USD.
    Conservative fill: entry pays full half-spread each side -> total deducted = rt_cost_pts.
    SL / trail stop / cut ALWAYS checked strictly BEFORE TP inside every 1m bar!
    """
    n_ev = len(ev_side)
    n_m1 = len(m1_ts)

    filled = np.zeros(n_ev, dtype=np.int8)
    gross_usd = np.zeros(n_ev, dtype=np.float64)
    net_usd = np.zeros(n_ev, dtype=np.float64)
    peak_mfe_usd = np.zeros(n_ev, dtype=np.float64)
    hold_min = np.zeros(n_ev, dtype=np.float64)
    reason = np.zeros(n_ev, dtype=np.int8)  # -1=SL, 1=TP, 2=TRAIL/LOCK, -2=EARLY_CUT, 0=TO
    exit_ts = np.zeros(n_ev, dtype=np.int64)

    pts_per_usd = 1.0 / max(lot_size, 1e-9)
    cost_usd = rt_cost_pts * lot_size
    next_free_ts = -1

    for e in range(n_ev):
        side = ev_side[e]
        reg = ev_regime[e]
        if side == 0 or reg == 0:
            continue
        c_ts = ev_close_ts[e]
        if (not allow_overlap) and c_ts < next_free_ts:
            continue
        i0 = ev_m1_start[e]
        if i0 >= n_m1:
            continue
        # Ensure contiguous start (max 120s gap)
        if m1_ts[i0] - c_ts > 120:
            continue

        entry_px = ev_entry_px[e]
        # Configure tactic parameters
        if tactic_id == 1:  # E1: Fixed scalp TP/SL
            tp_u = tp_quiet_usd
            max_h = hold_run_min
            use_trail = False
            use_cut = False
            use_step_lock = False
        elif tactic_id == 2:  # E2: Fast MFE harvest
            tp_u = tp_quiet_usd
            max_h = hold_quiet_min
            use_trail = False
            use_cut = False
            use_step_lock = False
        elif tactic_id == 3:  # E3: Regime-dependent Bank-it vs Let-it-Run
            if reg == 1:
                tp_u = tp_quiet_usd
                max_h = hold_quiet_min
                use_trail = False
            else:
                tp_u = tp_run_usd
                max_h = hold_run_min
                use_trail = True
            use_cut = False
            use_step_lock = False
        elif tactic_id == 4:  # E4: E3 + early wrong-way cut
            if reg == 1:
                tp_u = tp_quiet_usd
                max_h = hold_quiet_min
                use_trail = False
            else:
                tp_u = tp_run_usd
                max_h = hold_run_min
                use_trail = True
            use_cut = True
            use_step_lock = False
        else:  # E5: E4 + stepped anti-greed peak-lock
            if reg == 1:
                tp_u = tp_quiet_usd
                max_h = hold_quiet_min
                use_trail = False
            else:
                tp_u = tp_run_usd
                max_h = hold_run_min
                use_trail = True
            use_cut = True
            use_step_lock = True

        stop_u = -sl_usd
        peak_u = 0.0
        exit_u = 0.0
        rsn = 0
        bars_held = 0
        ex_t = m1_ts[i0]
        i_end = min(n_m1, i0 + max_h)

        for k in range(i0, i_end):
            bars_held += 1
            ex_t = m1_ts[k] + 60
            # Gap protection
            if k > i0 and (m1_ts[k] - m1_ts[k - 1] > 180):
                exit_u = (m1_o[k] - entry_px) * side * lot_size
                rsn = 0
                break

            if side == 1:
                fav_u = (m1_h[k] - entry_px) * lot_size
                adv_u = (m1_l[k] - entry_px) * lot_size
                cls_u = (m1_c[k] - entry_px) * lot_size
            else:
                fav_u = (entry_px - m1_l[k]) * lot_size
                adv_u = (entry_px - m1_h[k]) * lot_size
                cls_u = (entry_px - m1_c[k]) * lot_size

            # 1. PESSIMISTIC CHECK FIRST: did bar hit current SL/trail/lock?
            if adv_u <= stop_u:
                exit_u = stop_u
                rsn = -1 if stop_u < 0.0 else 2
                # Record adverse-first peak conservatively (only if hit stop after prior bar peak)
                break

            # 2. Check TP
            if fav_u >= tp_u:
                if fav_u > peak_u:
                    peak_u = fav_u
                exit_u = tp_u
                rsn = 1
                break

            # 3. Update peak MFE & trailing / stepped anti-greed stop for NEXT bar
            if fav_u > peak_u:
                peak_u = fav_u

            if use_trail and peak_u >= trail_arm_usd:
                tr_lvl = peak_u - trail_dist_usd
                if tr_lvl > stop_u:
                    stop_u = tr_lvl

            if use_step_lock:
                # Stepped anti-greed lock: lock rising share of achieved peak float!
                # Account for cost cushion so locked gross translates to positive net when >= $1.2 peak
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

            # 4. Early wrong-way cut at close of bar `cut_min`
            if use_cut and bars_held == cut_min and cls_u <= -cut_loss_usd and peak_u < 0.35:
                exit_u = cls_u
                rsn = -2
                break

            # 5. Timeout exit at bar close
            if k == i_end - 1:
                exit_u = cls_u
                rsn = 0

        filled[e] = 1
        gross_usd[e] = exit_u
        net_usd[e] = exit_u - cost_usd
        peak_mfe_usd[e] = max(peak_u, max(0.0, exit_u))
        hold_min[e] = float(bars_held)
        reason[e] = rsn
        exit_ts[e] = ex_t
        if not allow_overlap:
            next_free_ts = ex_t

    return filled, gross_usd, net_usd, peak_mfe_usd, hold_min, reason, exit_ts


# ---------------------------------------------------------------------------
# Metrics Helpers
# ---------------------------------------------------------------------------
def compute_exit_metrics(
    filled: np.ndarray,
    gross_usd: np.ndarray,
    net_usd: np.ndarray,
    peak_mfe_usd: np.ndarray,
    hold_min: np.ndarray,
    reason: np.ndarray,
    exit_ts: np.ndarray,
    n_days_span: float,
) -> Dict[str, Any]:
    mf = filled == 1
    nt = int(mf.sum())
    if nt == 0:
        return {
            "trades": 0, "trades_per_day": 0.0, "wr_pct": 0.0, "pf": 0.0,
            "net_pnl_usd": 0.0, "gross_pnl_usd": 0.0, "max_dd_usd": 0.0,
            "avg_hold_min": 0.0, "giveback_pct": 0.0, "captured_mfe_pct": 0.0,
            "sl_hits": 0, "tp_hits": 0, "trail_hits": 0, "cut_hits": 0, "timeouts": 0,
        }
    g = gross_usd[mf]
    u = net_usd[mf]
    pk = peak_mfe_usd[mf]
    hm = hold_min[mf]
    rs = reason[mf]
    ets = exit_ts[mf]

    ord_i = np.argsort(ets, kind="mergesort")
    u_s = u[ord_i]
    eq = np.cumsum(u_s)
    peak_eq = np.maximum.accumulate(np.concatenate(([0.0], eq)))[1:]
    max_dd = float(np.max(np.maximum(0.0, peak_eq - eq)))

    gp = float(u[u > 0].sum())
    gl = float(np.abs(u[u <= 0].sum()))
    pf = gp / gl if gl > 1e-9 else (99.0 if gp > 0 else 0.0)

    # Giveback % on trades that reached >= $0.50 gross float
    m_pk = pk >= 0.50
    if np.any(m_pk):
        gb = np.clip((pk[m_pk] - g[m_pk]) / pk[m_pk], 0.0, 2.0)
        giveback_pct = float(np.mean(gb) * 100.0)
        cap_pct = float(np.mean(np.clip(g[m_pk] / pk[m_pk], -1.0, 1.0)) * 100.0)
    else:
        giveback_pct = 0.0
        cap_pct = 0.0

    return {
        "trades": nt,
        "trades_per_day": round(nt / max(n_days_span, 1.0), 2),
        "wr_pct": round(float(np.mean(u > 0.0) * 100.0), 2),
        "pf": round(pf, 3),
        "net_pnl_usd": round(float(u.sum()), 2),
        "gross_pnl_usd": round(float(g.sum()), 2),
        "avg_net_usd": round(float(u.mean()), 4),
        "max_dd_usd": round(max_dd, 2),
        "avg_hold_min": round(float(hm.mean()), 2),
        "giveback_pct": round(giveback_pct, 2),
        "captured_mfe_pct": round(cap_pct, 2),
        "n_peak_ge_050": int(m_pk.sum()),
        "sl_hits": int((rs == -1).sum()),
        "tp_hits": int((rs == 1).sum()),
        "trail_hits": int((rs == 2).sum()),
        "cut_hits": int((rs == -2).sum()),
        "timeouts": int((rs == 0).sum()),
    }


def _consensus_bucket_stats(df: pd.DataFrame, h: int, mask: np.ndarray, dir_arr: np.ndarray) -> Dict[str, Any]:
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "per_day": 0.0, "wr_pct": 0.0, "avg_gross_pts": 0.0}
    yrs_span = max(1, df["year"].nunique()) * 365.0
    rp = df[f"ret_pts_{h}m"].to_numpy(dtype=np.float64)[mask]
    yy = df[f"y_dir_{h}m"].to_numpy(dtype=np.int32)[mask]
    sd = dir_arr[mask]
    corr = (sd > 0) == (yy > 0)
    sret = sd * rp
    return {
        "n": n,
        "per_day": round(n / yrs_span, 2),
        "wr_pct": round(float(corr.mean() * 100.0), 2),
        "avg_gross_pts": round(float(sret.mean()), 2),
    }


# ---------------------------------------------------------------------------
# Signal & Regime Construction
# ---------------------------------------------------------------------------
def build_consensus_signals(
    df: pd.DataFrame,
    horizon: int,
    use_cnn: bool = False,
    cnn_win: Optional[int] = None,
    mode: str = "agree_or_tcn_noveto",
    conf_scale: float = 1.0,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Build strictly causal direction signals (+1/0/-1) using inner_val-calibrated thresholds.
    Returns `(selected_side, breakdown_masks)`.
    """
    p_tcn = df[f"tcn_p_{horizon}m"].to_numpy(dtype=np.float64)
    thr_tcn = df[f"tcn_val_thr20_{horizon}m"].to_numpy(dtype=np.float64) * conf_scale
    p_smc = df[f"smc_lgb_p_{horizon}m"].to_numpy(dtype=np.float64)
    thr_smc = df[f"smc_lgb_thr20_{horizon}m"].to_numpy(dtype=np.float64) * conf_scale

    tcn_d = np.where(p_tcn >= 0.5 + thr_tcn, 1, np.where(p_tcn <= 0.5 - thr_tcn, -1, 0)).astype(np.int8)
    smc_d = np.where(p_smc >= 0.5 + thr_smc, 1, np.where(p_smc <= 0.5 - thr_smc, -1, 0)).astype(np.int8)

    if use_cnn and cnn_win is not None and f"cnn_w{cnn_win}_p_{horizon}m" in df.columns:
        p_cnn = df[f"cnn_w{cnn_win}_p_{horizon}m"].to_numpy(dtype=np.float64)
        cnn_d = np.where(p_cnn >= 0.54, 1, np.where(p_cnn <= 0.46, -1, 0)).astype(np.int8)
    else:
        cnn_d = np.zeros_like(tcn_d)

    m_tcn_only = (tcn_d != 0) & (smc_d == 0)
    m_smc_only = (smc_d != 0) & (tcn_d == 0)
    m_agree = (tcn_d != 0) & (tcn_d == smc_d)
    m_conflict = (tcn_d != 0) & (smc_d != 0) & (tcn_d != smc_d)
    m_tcn_noveto = (tcn_d != 0) & (~m_conflict)

    if mode == "agree_strict":
        sig = np.where(m_agree, tcn_d, 0).astype(np.int8)
    elif mode == "tcn_only_noveto":
        sig = np.where(m_tcn_noveto, tcn_d, 0).astype(np.int8)
    elif mode == "agree_or_tcn_noveto":
        sig = np.where(m_tcn_noveto, tcn_d, 0).astype(np.int8)
        if use_cnn:
            # CNN acts as tie-breaker veto ONLY when strongly opposite
            sig = np.where((cnn_d != 0) & (cnn_d == -sig), 0, sig).astype(np.int8)
    else:
        # Either model high confidence, NO conflict
        sig = np.where(m_agree, tcn_d, np.where(m_tcn_only, tcn_d, np.where(m_smc_only, smc_d, 0))).astype(np.int8)

    # Hard conflict invariant: NEVER trade on conflict!
    sig = np.where(m_conflict, 0, sig).astype(np.int8)
    masks = {
        "tcn_only": m_tcn_only,
        "smc_only": m_smc_only,
        "agree": m_agree,
        "conflict_veto": m_conflict,
        "tcn_noveto": m_tcn_noveto,
        "tcn_d": tcn_d,
        "smc_d": smc_d,
    }
    return sig, masks


# ---------------------------------------------------------------------------
# Tactic Definitions (5 tactics, compact fixed grids)
# ---------------------------------------------------------------------------
TACTIC_SPECS: List[Dict[str, Any]] = [
    {"name": "E1_Fixed_1.5_2.0", "id": 1, "sl": 2.0, "tp_q": 1.5, "tp_r": 1.5, "ta": 1.0, "td": 0.6, "cm": 3, "cl": 1.2, "hq": 15, "hr": 15},
    {"name": "E1_Fixed_2.0_2.5", "id": 1, "sl": 2.5, "tp_q": 2.0, "tp_r": 2.0, "ta": 1.0, "td": 0.6, "cm": 3, "cl": 1.2, "hq": 15, "hr": 15},
    {"name": "E2_FastHarvest_0.9", "id": 2, "sl": 2.0, "tp_q": 0.9, "tp_r": 0.9, "ta": 1.0, "td": 0.6, "cm": 3, "cl": 1.2, "hq": 8, "hr": 8},
    {"name": "E2_FastHarvest_1.2", "id": 2, "sl": 2.2, "tp_q": 1.2, "tp_r": 1.2, "ta": 1.0, "td": 0.6, "cm": 3, "cl": 1.2, "hq": 10, "hr": 10},
    {"name": "E3_Regime_1.2_6.0", "id": 3, "sl": 2.2, "tp_q": 1.2, "tp_r": 6.0, "ta": 1.8, "td": 1.0, "cm": 3, "cl": 1.2, "hq": 8, "hr": 20},
    {"name": "E3_Regime_1.0_8.0", "id": 3, "sl": 2.0, "tp_q": 1.0, "tp_r": 8.0, "ta": 1.5, "td": 0.9, "cm": 3, "cl": 1.2, "hq": 8, "hr": 20},
    {"name": "E4_EarlyCut_2m", "id": 4, "sl": 2.2, "tp_q": 1.2, "tp_r": 6.0, "ta": 1.8, "td": 1.0, "cm": 2, "cl": 0.9, "hq": 8, "hr": 20},
    {"name": "E4_EarlyCut_3m", "id": 4, "sl": 2.2, "tp_q": 1.2, "tp_r": 8.0, "ta": 1.6, "td": 0.9, "cm": 3, "cl": 1.0, "hq": 8, "hr": 20},
    {"name": "E5_StepLock_2m", "id": 5, "sl": 2.2, "tp_q": 1.2, "tp_r": 8.0, "ta": 1.6, "td": 0.9, "cm": 2, "cl": 0.9, "hq": 8, "hr": 20},
    {"name": "E5_StepLock_3m", "id": 5, "sl": 2.5, "tp_q": 1.4, "tp_r": 10.0, "ta": 1.8, "td": 1.0, "cm": 3, "cl": 1.1, "hq": 10, "hr": 20},
]


def run_academy03() -> Dict[str, Any]:
    t0 = time.time()
    print("=== ACADEMY-03: Consensus Matrix + Momentum Meter + 5-Tactic Anti-Greed Exit ===", flush=True)

    p01 = MODELS_DIR / "academy01_oos_preds.parquet"
    p02 = MODELS_DIR / "academy02_oos_preds.parquet"
    p02b_rep = MODELS_DIR / "academy02b_cnn_report.json"
    df1 = pd.read_parquet(p01)
    df2 = pd.read_parquet(p02)
    df = df1.merge(df2, on=["ts", "close_ts", "year"], how="inner").sort_values("ts").reset_index(drop=True)

    use_cnn = False
    cnn_win = None
    if p02b_rep.exists():
        r2b = json.loads(p02b_rep.read_text(encoding="utf-8"))
        if r2b.get("verdict") == "GO" and r2b.get("best_window"):
            use_cnn = True
            cnn_win = int(r2b["best_window"])
            df2b = pd.read_parquet(MODELS_DIR / "academy02b_oos_preds.parquet")
            df = df.merge(df2b, on=["ts", "close_ts", "year"], how="inner").sort_values("ts").reset_index(drop=True)
    print(f"[MERGED] rows={len(df):,} | use_cnn={use_cnn} (win={cnn_win})", flush=True)

    # Part 1: Consensus Matrix across +1m, +3m, +5m (4 blind years)
    consensus_matrix: Dict[str, Any] = {}
    for h in (1, 3, 5):
        _, msk = build_consensus_signals(df, h, use_cnn=use_cnn, cnn_win=cnn_win)
        cm_h: Dict[str, Any] = {"all_4y": {}, "by_year": {}}
        for bname, bm in (
            ("tcn_only", msk["tcn_only"]),
            ("smc_only", msk["smc_only"]),
            ("agree", msk["agree"]),
            ("conflict_veto", msk["conflict_veto"]),
            ("tcn_noveto", msk["tcn_noveto"]),
        ):
            d_arr = msk["smc_d"] if bname == "smc_only" else msk["tcn_d"]
            cm_h["all_4y"][bname] = _consensus_bucket_stats(df, h, bm, d_arr)
        for yr in WF_YEARS:
            my = df["year"].to_numpy() == yr
            cm_h["by_year"][str(yr)] = {
                "agree": _consensus_bucket_stats(df[my], h, msk["agree"][my], msk["tcn_d"][my]),
                "tcn_only": _consensus_bucket_stats(df[my], h, msk["tcn_only"][my], msk["tcn_d"][my]),
                "smc_only": _consensus_bucket_stats(df[my], h, msk["smc_only"][my], msk["smc_d"][my]),
                "conflict_veto": _consensus_bucket_stats(df[my], h, msk["conflict_veto"][my], msk["tcn_d"][my]),
            }
        consensus_matrix[f"+{h}m"] = cm_h
        a4 = cm_h["all_4y"]
        print(
            f"  [CONSENSUS +{h}m] TCN={a4['tcn_only']['wr_pct']}%({a4['tcn_only']['avg_gross_pts']:+.1f}) "
            f"| SMC={a4['smc_only']['wr_pct']}%({a4['smc_only']['avg_gross_pts']:+.1f}) "
            f"| AGREE={a4['agree']['wr_pct']}%({a4['agree']['avg_gross_pts']:+.1f}, {a4['agree']['per_day']}/d) "
            f"| CONFLICT_VETO={a4['conflict_veto']['n']}",
            flush=True,
        )

    # Select signal config strictly on 2023-2025 (2026 stays 100% blind!)
    m_2325 = df["year"].to_numpy() <= 2025
    m_2026 = df["year"].to_numpy() == 2026
    days_2325 = float((df["ts"].to_numpy()[m_2325].max() - df["ts"].to_numpy()[m_2325].min()) / 86400.0)
    days_2026 = float((df["ts"].to_numpy()[m_2026].max() - df["ts"].to_numpy()[m_2026].min()) / 86400.0)

    # Choose best horizon & mode targeting active scalping (~10-35 trades/day) on 2023-2025
    best_sig_cfg = None
    best_sig_score = -1e9
    for h in (3, 5, 1):
        for mode in ("agree_strict", "agree_or_tcn_noveto"):
            for cs in (0.9, 1.0, 1.15):
                s_arr, _ = build_consensus_signals(df, h, use_cnn=use_cnn, cnn_win=cnn_win, mode=mode, conf_scale=cs)
                m_tr = m_2325 & (s_arr != 0) & (df["hmm_p_shock"].to_numpy() <= df["hmm_p90"].to_numpy())
                tpd = float(m_tr.sum()) / max(days_2325, 1.0)
                if tpd < 8.0 or tpd > 80.0:
                    continue
                sret = (s_arr[m_tr] * df[f"ret_pts_{h}m"].to_numpy()[m_tr]).mean()
                if sret > best_sig_score:
                    best_sig_score = float(sret)
                    best_sig_cfg = {"horizon": h, "mode": mode, "conf_scale": cs, "tpd_2325": round(tpd, 2), "gross_pts_2325": round(float(sret), 2)}
    if best_sig_cfg is None:
        best_sig_cfg = {"horizon": 5, "mode": "agree_strict", "conf_scale": 1.0, "tpd_2325": 0.0, "gross_pts_2325": 0.0}
    print(f"[SELECTED SIGNAL 2023-2025] {best_sig_cfg}", flush=True)

    # Build aligned arrays for 1m exit simulation
    m1_ts, m1_o, m1_h, m1_l, m1_c = load_m1_arrays()
    ev_ts = df["ts"].to_numpy(dtype=np.int64)
    ev_close_ts = ev_ts + BAR_SEC
    ev_m1_start = np.searchsorted(m1_ts, ev_close_ts, side="left")
    ev_entry_px = df["close"].to_numpy(dtype=np.float64)

    sig_side, sig_masks = build_consensus_signals(
        df,
        best_sig_cfg["horizon"],
        use_cnn=use_cnn,
        cnn_win=cnn_win,
        mode=best_sig_cfg["mode"],
        conf_scale=best_sig_cfg["conf_scale"],
    )

    # Part 2: Momentum Meter calibrated STRICTLY on 2023-2025!
    p_shock = df["hmm_p_shock"].to_numpy(dtype=np.float64)
    p90 = df["hmm_p90"].to_numpy(dtype=np.float64)
    mfe_pred = df["tcn_mfe_5m"].to_numpy(dtype=np.float64)
    q_mfe_run = float(np.quantile(mfe_pred[m_2325 & (p_shock <= p90)], 0.65))
    ev_regime = np.where(p_shock > p90, 0, np.where(mfe_pred >= q_mfe_run, 2, 1)).astype(np.int8)
    print(
        f"[MOMENTUM METER] q_mfe_run={q_mfe_run:.3f} | "
        f"SHOCK={int((ev_regime==0).sum()):,} QUIET={int((ev_regime==1).sum()):,} RUN={int((ev_regime==2).sum()):,}",
        flush=True,
    )

    # Part 3: 5 Exit Tactics Competition on 2023-2025 ONLY (then evaluate frozen winner ONCE on blind 2026!)
    tactics_2325: Dict[str, Any] = {}
    tactics_2026_all: Dict[str, Any] = {}
    best_tactic_name = None
    best_tactic_pnl = -1e12

    for cost_pts in (5.0, 7.0):
        c_key = f"cost_{int(cost_pts)}"
        tactics_2325[c_key] = {}
        tactics_2026_all[c_key] = {}
        for sp in TACTIC_SPECS:
            # Split cleanly by year mask to prevent cross-boundary overlap distortion
            fl_23, g_23, u_23, pk_23, hm_23, rs_23, et_23 = sim_exit_tactic_1m(
                m1_ts, m1_o, m1_h, m1_l, m1_c,
                ev_close_ts[m_2325], ev_m1_start[m_2325], sig_side[m_2325], ev_regime[m_2325], ev_entry_px[m_2325],
                sp["id"], sp["sl"], sp["tp_q"], sp["tp_r"], sp["ta"], sp["td"],
                sp["cm"], sp["cl"], sp["hq"], sp["hr"], cost_pts, LOT_SIZE, False,
            )
            met_23 = compute_exit_metrics(fl_23, g_23, u_23, pk_23, hm_23, rs_23, et_23, days_2325)
            tactics_2325[c_key][sp["name"]] = met_23

            fl_26, g_26, u_26, pk_26, hm_26, rs_26, et_26 = sim_exit_tactic_1m(
                m1_ts, m1_o, m1_h, m1_l, m1_c,
                ev_close_ts[m_2026], ev_m1_start[m_2026], sig_side[m_2026], ev_regime[m_2026], ev_entry_px[m_2026],
                sp["id"], sp["sl"], sp["tp_q"], sp["tp_r"], sp["ta"], sp["td"],
                sp["cm"], sp["cl"], sp["hq"], sp["hr"], cost_pts, LOT_SIZE, False,
            )
            met_26 = compute_exit_metrics(fl_26, g_26, u_26, pk_26, hm_26, rs_26, et_26, days_2026)
            tactics_2026_all[c_key][sp["name"]] = met_26

            if cost_pts == 5.0:
                print(
                    f"  [$5 {sp['name']:18s}] 23-25: tr/d={met_23['trades_per_day']:4.1f} WR={met_23['wr_pct']:4.1f}% "
                    f"PF={met_23['pf']:.3f} net=${met_23['net_pnl_usd']:+8.2f} GB={met_23['giveback_pct']:4.1f}% | "
                    f"BLIND26: tr/d={met_26['trades_per_day']:4.1f} WR={met_26['wr_pct']:4.1f}% "
                    f"PF={met_26['pf']:.3f} net=${met_26['net_pnl_usd']:+7.2f} GB={met_26['giveback_pct']:4.1f}%",
                    flush=True,
                )
                # Selection strictly on 2023-2025 ($5 cost, preferring lower giveback + higher net PnL)
                if met_23["trades_per_day"] >= 5.0 and met_23["net_pnl_usd"] > best_tactic_pnl:
                    best_tactic_pnl = met_23["net_pnl_usd"]
                    best_tactic_name = sp["name"]

    if best_tactic_name is None:
        best_tactic_name = TACTIC_SPECS[-1]["name"]
    winner_spec = next(s for s in TACTIC_SPECS if s["name"] == best_tactic_name)
    win_23_c5 = tactics_2325["cost_5"][best_tactic_name]
    win_26_c5 = tactics_2026_all["cost_5"][best_tactic_name]
    e1_26_c5 = tactics_2026_all["cost_5"]["E1_Fixed_1.5_2.0"]

    go_pass = (
        win_26_c5["net_pnl_usd"] > 0.0
        and win_26_c5["trades_per_day"] >= 5.0
        and win_26_c5["giveback_pct"] <= e1_26_c5["giveback_pct"]
    )

    winner_cfg = {
        "signal_cfg": best_sig_cfg,
        "use_cnn": use_cnn,
        "cnn_win": cnn_win,
        "q_mfe_run": round(q_mfe_run, 5),
        "tactic": winner_spec,
    }
    report = {
        "ticket": "ACADEMY-03",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "use_cnn": use_cnn,
        "cnn_win": cnn_win,
        "consensus_matrix": consensus_matrix,
        "selected_signal_cfg_2023_2025": best_sig_cfg,
        "momentum_meter": {
            "q_mfe_run_2023_2025": round(q_mfe_run, 5),
            "shock_bars": int((ev_regime == 0).sum()),
            "quiet_bars": int((ev_regime == 1).sum()),
            "running_bars": int((ev_regime == 2).sum()),
        },
        "tactics_2023_2025": tactics_2325,
        "tactics_2026_blind": tactics_2026_all,
        "selected_winner_from_2023_2025": best_tactic_name,
        "winner_2023_2025_cost5": win_23_c5,
        "winner_2026_blind_cost5": win_26_c5,
        "winner_2026_blind_cost7": tactics_2026_all["cost_7"][best_tactic_name],
        "e1_baseline_2026_cost5": e1_26_c5,
        "go_gate_pass": bool(go_pass),
        "verdict": "GO" if go_pass else "KUKA",
        "elapsed_sec": round(time.time() - t0, 2),
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODELS_DIR / "academy03_consensus_exit_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(MODELS_DIR / "academy03_winner_config.json", "w", encoding="utf-8") as f:
        json.dump(winner_cfg, f, indent=2)

    print(
        f"=== ACADEMY-03 DONE in {report['elapsed_sec']}s | WINNER={best_tactic_name} | "
        f"BLIND26($5) PF={win_26_c5['pf']:.3f} net=${win_26_c5['net_pnl_usd']:+.2f} "
        f"tr/d={win_26_c5['trades_per_day']:.1f} GB={win_26_c5['giveback_pct']:.1f}% | VERDICT={report['verdict']} ===",
        flush=True,
    )
    return report


def main() -> None:
    run_academy03()


if __name__ == "__main__":
    main()
