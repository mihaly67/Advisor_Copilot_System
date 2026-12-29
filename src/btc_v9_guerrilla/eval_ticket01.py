#!/usr/bin/env python3
"""
eval_ticket01.py — TICKET-01 Complete Verification & Frozen Bundle Builder.

Sections:
  A. Domain-Parity Ablation (2023-2026 expanding WF, 1m inner bars):
     full_37 (with CSV tick volume) vs price_35 (100% portable OHLC+UTC+HMM).
  B. T6 & T2 Cost Stress ($7/$10/$15/$20 fixed RT on 2024-2026 + scaled 2023-2026)
     and exact USD Risk Metrics (MaxDD USD, worst day/week, max consec losses).
  C. T6 + Loot-Lock matrix (15m / 20m), selecting strictly on 2023-2025 (2026 blind).
  D. Atomic freeze of `v9_guerrilla_5m_bundle.pkl` (full 2022-2026.10 TRAIN),
     pickle round-trip parity check, and BLIND 2026-12 1s / LIVE_L2 real bid/ask replay
     (Binance 1s 14d + IC Markets LIVE_L2_HIST + LIVE_L2_FRESH + extra slippage stress).
"""
from __future__ import annotations

import datetime
import json
import math
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from numba import njit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_fa_lgbm_mcts_chain.btc_eval_deep_l2_commander_ab import load_merged_1s_stream_rows
from btc_v8_rl.alpha_lab.stage1_timeframe_physics import (
    LOT_SIZE,
    MIN_RT_COST_USD,
    REF_PRICE,
    REF_RT_COST_USD,
    compute_atr14,
    load_tf_df,
)
from btc_v8_rl.alpha_lab.stage2_metalabel_models import (
    EMBARGO_SEC,
    _select_threshold_inner_val,
    filter_hmm_features,
    fit_fold_hmm_train_only,
    purged_embargo_masks,
)
from btc_v8_rl.alpha_lab.stage3_guerrilla_scalp_audit import (
    _sim_guerrilla_m1_kernel,
    load_m1_arrays,
    summarize_m1_run,
)
from btc_v9_guerrilla import BAR_SEC, DEFAULT_BUNDLE_PATH, DEFAULT_TACTIC_PARAMS, MODELS_DIR
from btc_v9_guerrilla.bundle import Guerrilla5mBundle, fit_v9_bundle
from btc_v9_guerrilla.features import (
    assemble_event_matrix,
    build_v9_5m_features,
    compute_donchian_fade_signal,
    get_bar_cols,
    resample_1s_to_5m_bars,
)

BINANCE_1S_DIR = Path("/data/LGBM_copilot/data/binance_btc_1s_202612")
REPORT_PATH = MODELS_DIR / "ticket01_report.json"


# ---------------------------------------------------------------------------
# Exact USD Risk Metrics
# ---------------------------------------------------------------------------
def compute_usd_risk_metrics(
    net_usd: np.ndarray,
    exit_ts: np.ndarray,
    filled: np.ndarray,
) -> Dict[str, Any]:
    mf = np.asarray(filled, dtype=np.int8) == 1
    uu = np.asarray(net_usd, dtype=np.float64)[mf]
    ets = np.asarray(exit_ts, dtype=np.int64)[mf]
    nt = len(uu)
    if nt == 0:
        return {
            "trades": 0,
            "pnl_usd": 0.0,
            "max_dd_usd": 0.0,
            "worst_trade_usd": 0.0,
            "best_trade_usd": 0.0,
            "max_consec_losses": 0,
            "max_consec_loss_usd": 0.0,
            "n_days": 0,
            "mean_day_usd": 0.0,
            "p05_day_usd": 0.0,
            "worst_day_usd": 0.0,
            "pct_pos_days": 0.0,
            "n_weeks": 0,
            "worst_week_usd": 0.0,
        }

    # Sort chronologically by exit timestamp for exact realized equity curve
    order = np.argsort(ets, kind="mergesort")
    uu = uu[order]
    ets = ets[order]

    eq = np.cumsum(uu)
    peak = np.maximum.accumulate(np.concatenate(([0.0], eq)))[1:]
    max_dd_usd = float(np.max(np.maximum(0.0, peak - eq)))

    # Losing streak (strictly u <= 0)
    max_streak = 0
    cur_streak = 0
    max_streak_usd = 0.0
    cur_streak_usd = 0.0
    for u in uu:
        if u <= 0.0:
            cur_streak += 1
            cur_streak_usd += float(u)
            if cur_streak > max_streak:
                max_streak = cur_streak
            if cur_streak_usd < max_streak_usd:
                max_streak_usd = cur_streak_usd
        else:
            cur_streak = 0
            cur_streak_usd = 0.0

    # Daily & weekly UTC aggregation
    day_id = ets // 86400
    s_day = pd.Series(uu).groupby(day_id).sum()
    day_vals = s_day.to_numpy(dtype=np.float64)

    # ISO week key via floor((day_id + 3) / 7) -> Monday-aligned UTC weeks (1970-01-01 was Thu)
    week_id = (day_id + 3) // 7
    s_week = pd.Series(uu).groupby(week_id).sum()
    week_vals = s_week.to_numpy(dtype=np.float64)

    return {
        "trades": int(nt),
        "pnl_usd": round(float(uu.sum()), 2),
        "max_dd_usd": round(max_dd_usd, 2),
        "worst_trade_usd": round(float(uu.min()), 2),
        "best_trade_usd": round(float(uu.max()), 2),
        "max_consec_losses": int(max_streak),
        "max_consec_loss_usd": round(float(max_streak_usd), 2),
        "n_days": int(len(day_vals)),
        "mean_day_usd": round(float(day_vals.mean()), 2),
        "p05_day_usd": round(float(np.quantile(day_vals, 0.05)), 2),
        "worst_day_usd": round(float(day_vals.min()), 2),
        "pct_pos_days": round(float(np.mean(day_vals > 0.0) * 100.0), 1),
        "n_weeks": int(len(week_vals)),
        "worst_week_usd": round(float(week_vals.min()), 2),
    }


# ---------------------------------------------------------------------------
# Numba 1s REAL bid/ask Execution Kernel (ZERO double cost deduction!)
# ---------------------------------------------------------------------------
@njit(cache=False)
def _sim_guerrilla_1s_bidask_kernel(
    s1_ts: np.ndarray,
    s1_bid: np.ndarray,
    s1_ask: np.ndarray,
    sig_close_ts: np.ndarray,
    ev_s1_start: np.ndarray,
    ev_side: np.ndarray,
    ev_atr: np.ndarray,
    ev_allowed: np.ndarray,
    bar_ts: np.ndarray,
    bar_shock: np.ndarray,
    max_hold_min: int,
    sl_mult: float,
    tp_mult: float,
    loot_trig_atr: float,
    loot_lock_atr: float,
    enable_support: bool,
    support_offset_atr: float,
    lot_size: float,
    extra_slip_per_side: float,
    max_gap_sec: float,
    enforce_sequential: bool,
):
    n_ev = len(ev_s1_start)
    n_s1 = len(s1_ts)
    n_b = len(bar_ts)

    out_taken = np.zeros(n_ev, dtype=np.int8)
    out_filled = np.zeros(n_ev, dtype=np.int8)
    out_net_ret = np.zeros(n_ev, dtype=np.float64)
    out_net_usd = np.zeros(n_ev, dtype=np.float64)
    out_net_pts = np.zeros(n_ev, dtype=np.float64)
    out_hold_min = np.zeros(n_ev, dtype=np.float64)
    out_reason = np.zeros(n_ev, dtype=np.int8)  # -1=SL, 1=TP, 0=TO, 2=LOOT_LOCK, 3=GAP_EXIT
    out_support = np.zeros(n_ev, dtype=np.int8)
    out_loot = np.zeros(n_ev, dtype=np.int8)
    out_exit_ts = np.zeros(n_ev, dtype=np.int64)
    out_entry_spread = np.zeros(n_ev, dtype=np.float64)

    next_free_ts = -1.0
    sh_ptr = 0

    for e in range(n_ev):
        if ev_allowed[e] == 0:
            continue
        c_ts = float(sig_close_ts[e])
        if enforce_sequential and c_ts < next_free_ts:
            continue
        i0 = ev_s1_start[e]
        if i0 >= n_s1:
            continue
        side = ev_side[e]
        atr_e = ev_atr[e]
        if atr_e <= 0.0:
            continue
        # Reject stale first tick (> max_gap_sec after signal close)
        if s1_ts[i0] - c_ts > max_gap_sec:
            continue

        out_taken[e] = 1
        out_filled[e] = 1
        fill_ts = s1_ts[i0]
        out_entry_spread[e] = max(0.0, s1_ask[i0] - s1_bid[i0])

        # Exact MARKET fill on real ask (BUY) or bid (SELL) + extra slippage
        if side == 1:
            entry_p = s1_ask[i0] + extra_slip_per_side
            sl_p = entry_p - sl_mult * atr_e
            tp_p = entry_p + tp_mult * atr_e
            sup_px = entry_p - support_offset_atr * atr_e
        else:
            entry_p = s1_bid[i0] - extra_slip_per_side
            sl_p = entry_p + sl_mult * atr_e
            tp_p = entry_p - tp_mult * atr_e
            sup_px = entry_p + support_offset_atr * atr_e

        has_sup = False
        sup_entry_p = 0.0
        loot_armed = False
        best_fav = entry_p
        exit_ts = fill_ts
        exit_p = (s1_bid[i0] - extra_slip_per_side) if side == 1 else (s1_ask[i0] + extra_slip_per_side)
        reason = 0
        hard_end_ts = fill_ts + float(max_hold_min * 60)

        k = i0 + 1
        if k >= n_s1:
            exit_ts = fill_ts
            reason = 3
        else:
            while k < n_s1:
                ts_prev = s1_ts[k - 1]
                ts_k = s1_ts[k]

                # Gap safety: force-close at last clean tick BEFORE the gap
                if ts_k - ts_prev > max_gap_sec:
                    exit_p = (s1_bid[k - 1] - extra_slip_per_side) if side == 1 else (s1_ask[k - 1] + extra_slip_per_side)
                    exit_ts = ts_prev
                    reason = 3
                    break

                bid_k = s1_bid[k]
                ask_k = s1_ask[k]

                # A. Pessimistic SL strictly BEFORE TP on real closing quote (bid for BUY, ask for SELL)
                hit_sl = False
                hit_tp = False
                if side == 1:
                    if bid_k <= sl_p:
                        hit_sl = True
                        exit_p = bid_k - extra_slip_per_side
                    elif bid_k >= tp_p:
                        hit_tp = True
                        exit_p = tp_p - extra_slip_per_side
                else:
                    if ask_k >= sl_p:
                        hit_sl = True
                        exit_p = ask_k + extra_slip_per_side
                    elif ask_k <= tp_p:
                        hit_tp = True
                        exit_p = tp_p + extra_slip_per_side

                if hit_sl or hit_tp or ts_k >= hard_end_ts:
                    if hit_sl:
                        reason = 2 if loot_armed else -1
                    elif hit_tp:
                        reason = 1
                    else:
                        exit_p = (bid_k - extra_slip_per_side) if side == 1 else (ask_k + extra_slip_per_side)
                        reason = 0
                    exit_ts = ts_k
                    break

                # B. Capped 1 support add-on ONLY after surviving SL check, ONLY if NOT shock
                if enable_support and (not has_sup):
                    while sh_ptr + 1 < n_b and float(bar_ts[sh_ptr + 1]) <= ts_k:
                        sh_ptr += 1
                    cur_shock = bar_shock[sh_ptr] if n_b > 0 else 0
                    if cur_shock == 0:
                        if side == 1 and (ask_k + extra_slip_per_side) <= sup_px:
                            has_sup = True
                            sup_entry_p = sup_px
                            out_support[e] = 1
                        elif side == -1 and (bid_k - extra_slip_per_side) >= sup_px:
                            has_sup = True
                            sup_entry_p = sup_px
                            out_support[e] = 1

                # C. Causal Loot-Lock (active strictly from NEXT tick k+1!)
                if loot_trig_atr > 0.0 and (not loot_armed):
                    if side == 1:
                        if bid_k > best_fav:
                            best_fav = bid_k
                        if (best_fav - entry_p) >= loot_trig_atr * atr_e:
                            lock_p = entry_p + loot_lock_atr * atr_e
                            if lock_p > sl_p:
                                sl_p = lock_p
                                loot_armed = True
                                out_loot[e] = 1
                    else:
                        if ask_k < best_fav:
                            best_fav = ask_k
                        if (entry_p - best_fav) >= loot_trig_atr * atr_e:
                            lock_p = entry_p - loot_lock_atr * atr_e
                            if lock_p < sl_p:
                                sl_p = lock_p
                                loot_armed = True
                                out_loot[e] = 1

                if k == n_s1 - 1:
                    exit_p = (bid_k - extra_slip_per_side) if side == 1 else (ask_k + extra_slip_per_side)
                    exit_ts = ts_k
                    reason = 0
                    break
                k += 1

        # Real bid/ask + extra_slip ALREADY include full spread & slippage on every leg!
        leg1_pts = (exit_p - entry_p) if side == 1 else (entry_p - exit_p)
        tot_pts = leg1_pts
        tot_ret = leg1_pts / entry_p
        if has_sup:
            leg2_pts = (exit_p - sup_entry_p) if side == 1 else (sup_entry_p - exit_p)
            tot_pts += leg2_pts
            tot_ret += leg2_pts / sup_entry_p

        out_net_pts[e] = tot_pts
        out_net_usd[e] = tot_pts * lot_size
        out_net_ret[e] = tot_ret
        out_hold_min[e] = max(0.0, (exit_ts - fill_ts) / 60.0)
        out_reason[e] = reason
        out_exit_ts[e] = int(exit_ts)
        if enforce_sequential:
            next_free_ts = exit_ts + 1.0

    return (
        out_taken,
        out_filled,
        out_net_ret,
        out_net_usd,
        out_net_pts,
        out_hold_min,
        out_reason,
        out_support,
        out_loot,
        out_exit_ts,
        out_entry_spread,
    )


def summarize_1s_run(res_tuple, span_days: float) -> Dict[str, Any]:
    taken, filled, nret, nusd, npts, hmin, rsn, sup, loot, ets, espd = res_tuple
    mf = filled == 1
    nt = int(mf.sum())
    if nt == 0:
        return {
            "trades": 0, "wr_pct": 0.0, "pf": 0.0, "net_ret_pct": 0.0,
            "pnl_usd_001": 0.0, "avg_pts": 0.0, "max_dd_usd": 0.0,
            "avg_hold_m": 0.0, "support_fills": 0, "loot_locks": 0,
            "sl_hits": 0, "tp_hits": 0, "loot_exits": 0, "timeouts": 0, "gap_exits": 0,
            "entry_spread_mean": 0.0, "entry_spread_p90": 0.0, "risk": compute_usd_risk_metrics(nusd, ets, filled),
        }
    rr = nret[mf]
    uu = nusd[mf]
    pp = npts[mf]
    hm = hmin[mf]
    rs = rsn[mf]
    sp = espd[mf]
    wins = rr > 0.0
    gw = float(uu[wins].sum())
    gl = float(np.abs(uu[~wins]).sum())
    pf = (gw / gl) if gl > 1e-12 else (9.99 if gw > 0 else 0.0)
    risk = compute_usd_risk_metrics(nusd, ets, filled)
    return {
        "trades": nt,
        "wr_pct": round(float(wins.mean() * 100.0), 1),
        "pf": round(pf, 3),
        "net_ret_pct": round(float(rr.sum() * 100.0), 2),
        "pnl_usd_001": round(float(uu.sum()), 2),
        "avg_pts": round(float(pp.mean()), 2),
        "max_dd_usd": risk["max_dd_usd"],
        "avg_hold_m": round(float(hm.mean()), 1),
        "support_fills": int(sup[mf].sum()),
        "loot_locks": int(loot[mf].sum()),
        "sl_hits": int((rs == -1).sum()),
        "tp_hits": int((rs == 1).sum()),
        "loot_exits": int((rs == 2).sum()),
        "timeouts": int((rs == 0).sum()),
        "gap_exits": int((rs == 3).sum()),
        "entry_spread_mean": round(float(sp.mean()), 2),
        "entry_spread_p90": round(float(np.quantile(sp, 0.90)), 2),
        "span_days": round(float(span_days), 2),
        "risk": risk,
    }


# ---------------------------------------------------------------------------
# Walk-Forward Builder (configurable include_volume for Section A ablation)
# ---------------------------------------------------------------------------
def build_wf_5m(
    df_5m: pd.DataFrame,
    m1_ts: np.ndarray,
    m1_o: np.ndarray,
    m1_h: np.ndarray,
    m1_l: np.ndarray,
    m1_c: np.ndarray,
    include_volume: bool,
    label_hold_min: int = 20,
) -> Dict[str, Any]:
    h = df_5m["high"].to_numpy(dtype=np.float64)
    l = df_5m["low"].to_numpy(dtype=np.float64)
    c = df_5m["close"].to_numpy(dtype=np.float64)
    ts = df_5m["ts"].to_numpy(dtype=np.int64)
    yrs = df_5m["year"].to_numpy(dtype=np.int32)
    atr = compute_atr14(h, l, c)
    sig = compute_donchian_fade_signal(df_5m)

    ev_bar_idx = np.flatnonzero(sig != 0)
    sig_close_ts = ts[ev_bar_idx] + BAR_SEC - 1
    ev_m1_start = np.searchsorted(m1_ts, sig_close_ts, side="right").astype(np.int64)
    ev_side = sig[ev_bar_idx].astype(np.int8)
    ev_ref_px = c[ev_bar_idx]
    ev_atr = atr[ev_bar_idx]
    ev_yrs = yrs[ev_bar_idx]

    dummy_all = np.ones(len(ev_bar_idx), dtype=np.int8)
    dummy_sh = np.zeros(len(ev_bar_idx), dtype=np.int8)
    lab = _sim_guerrilla_m1_kernel(
        m1_ts, m1_o, m1_h, m1_l, m1_c,
        sig_close_ts, ev_m1_start, ev_side, ev_ref_px, ev_atr,
        dummy_all, dummy_sh, ts[:1], np.zeros(1, dtype=np.int8),
        0.0, 1, label_hold_min, 1.5, 2.0, 0.0, 0.0, False, 0.75,
        False, REF_RT_COST_USD, REF_PRICE, MIN_RT_COST_USD, LOT_SIZE, False,
    )
    lab_filled = lab[1] == 1
    lab_net_ret = lab[2]
    lab_exit_ts = lab[9]
    lab_y = (lab_net_ret > 0.0).astype(np.int32)

    bar_cols = get_bar_cols(include_volume=include_volume)
    feat_df = build_v9_5m_features(df_5m, include_volume=include_volume)

    n_ev = len(ev_bar_idx)
    is_oos = np.zeros(n_ev, dtype=bool)
    allowed_hmm = np.zeros(n_ev, dtype=np.int8)
    allowed_lr_hmm = np.zeros(n_ev, dtype=np.int8)
    shock_ev = np.zeros(n_ev, dtype=np.int8)
    bar_shock_oos = np.zeros(len(ts), dtype=np.int8)

    for yr in (2023, 2024, 2025, 2026):
        t_start = int(pd.Timestamp(f"{yr}-01-01T00:00:00Z").timestamp())
        t_end = int(pd.Timestamp(f"{yr + 1}-01-01T00:00:00Z").timestamp())
        tr_m, te_m = purged_embargo_masks(sig_close_ts, lab_exit_ts, t_start, t_end, EMBARGO_SEC)
        tr_m &= lab_filled
        te_m &= lab_filled
        tr_idx = np.flatnonzero(tr_m)
        te_idx = np.flatnonzero(te_m)
        if len(tr_idx) < 200 or len(te_idx) < 30:
            continue

        iv_cut = int(sig_close_ts[tr_idx[int(len(tr_idx) * 0.80)]])
        itr_m, iv_m = purged_embargo_masks(sig_close_ts[tr_idx], lab_exit_ts[tr_idx], iv_cut, t_start, EMBARGO_SEC)
        itr_idx = tr_idx[itr_m]
        iv_idx = tr_idx[iv_m]

        hmm_model = fit_fold_hmm_train_only(feat_df, ts, t_start - EMBARGO_SEC)
        hmm_bar = filter_hmm_features(hmm_model, feat_df)
        p_sh_bar = hmm_bar[:, 0]
        bar_tr = ts < (t_start - EMBARGO_SEC)
        hmm_p90 = float(np.quantile(p_sh_bar[bar_tr], 0.90))

        bm_te = (ts >= t_start) & (ts < t_end)
        bar_shock_oos[bm_te] = (p_sh_bar[bm_te] > hmm_p90).astype(np.int8)

        X_itr_raw = assemble_event_matrix(feat_df, bar_cols, ev_bar_idx[itr_idx], ev_side[itr_idx], hmm_bar)
        X_iv_raw = assemble_event_matrix(feat_df, bar_cols, ev_bar_idx[iv_idx], ev_side[iv_idx], hmm_bar)
        X_te_raw = assemble_event_matrix(feat_df, bar_cols, ev_bar_idx[te_idx], ev_side[te_idx], hmm_bar)

        sc = StandardScaler()
        X_itr = np.clip(sc.fit_transform(X_itr_raw), -5.0, 5.0)
        X_iv = np.clip(sc.transform(X_iv_raw), -5.0, 5.0)
        X_te = np.clip(sc.transform(X_te_raw), -5.0, 5.0)

        lr = LogisticRegression(C=0.05, max_iter=300, solver="lbfgs")
        lr.fit(X_itr, lab_y[itr_idx])
        piv = lr.predict_proba(X_iv)[:, 1]
        pte = lr.predict_proba(X_te)[:, 1]
        thr = _select_threshold_inner_val(piv, lab_net_ret[iv_idx], min_cov=0.15, min_n=30)

        sh_te = (p_sh_bar[ev_bar_idx[te_idx]] > hmm_p90).astype(np.int8)
        is_oos[te_idx] = True
        shock_ev[te_idx] = sh_te
        allowed_hmm[te_idx] = (1 - sh_te).astype(np.int8)
        allowed_lr_hmm[te_idx] = ((pte >= thr) & (sh_te == 0)).astype(np.int8)

    m = is_oos
    return {
        "name": "full_37" if include_volume else "price_35",
        "sig_close_ts": sig_close_ts[m],
        "ev_m1_start": ev_m1_start[m],
        "ev_side": ev_side[m],
        "ev_ref_px": ev_ref_px[m],
        "ev_atr": ev_atr[m],
        "ev_yrs": ev_yrs[m],
        "shock_ev": shock_ev[m],
        "allowed_hmm": allowed_hmm[m],
        "allowed_lr_hmm": allowed_lr_hmm[m],
        "bar_ts": ts,
        "bar_shock": bar_shock_oos,
    }


def run_m1_with_risk(
    b: Dict[str, Any],
    m1_ts: np.ndarray,
    m1_o: np.ndarray,
    m1_h: np.ndarray,
    m1_l: np.ndarray,
    m1_c: np.ndarray,
    *,
    allow_key: str = "allowed_lr_hmm",
    hold: int = 20,
    sl: float = 1.5,
    tp: float = 2.0,
    ltrig: float = 0.0,
    llock: float = 0.0,
    sup: bool = True,
    sup_off: float = 0.75,
    fixed_cost: bool = False,
    cost_usd: float = 7.0,
    min_yr: int = 2023,
    max_yr: int = 2026,
) -> Dict[str, Any]:
    ym = (b["ev_yrs"] >= min_yr) & (b["ev_yrs"] <= max_yr)
    res = _sim_guerrilla_m1_kernel(
        m1_ts, m1_o, m1_h, m1_l, m1_c,
        b["sig_close_ts"][ym], b["ev_m1_start"][ym], b["ev_side"][ym],
        b["ev_ref_px"][ym], b["ev_atr"][ym], b[allow_key][ym], b["shock_ev"][ym],
        b["bar_ts"], b["bar_shock"],
        0.0, 10, hold, sl, tp, ltrig, llock, sup, sup_off,
        fixed_cost, cost_usd, REF_PRICE, MIN_RT_COST_USD, LOT_SIZE, True,
    )
    span_y = 0.0
    for y in range(min_yr, max_yr + 1):
        span_y += 0.83 if y == 2026 else 1.0
    summary = summarize_m1_run(res, b["ev_yrs"][ym], span_years=max(span_y, 0.5))
    summary["risk"] = compute_usd_risk_metrics(res[3], res[9], res[1])
    return summary


# ---------------------------------------------------------------------------
# December 2026 Real 1s / LIVE_L2 Loaders
# ---------------------------------------------------------------------------
def load_binance_1s_concat(spread_usd: float = 7.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    files = sorted(BINANCE_1S_DIR.glob("BTCUSDT_1s_*.npz"))
    ts_list, cl_list = [], []
    for p in files:
        d = np.load(p)
        ts_list.append(d["ts"].astype(np.float64))
        cl_list.append(d["close"].astype(np.float64))
    ts = np.concatenate(ts_list)
    cl = np.concatenate(cl_list)
    ok = np.isfinite(ts) & np.isfinite(cl) & (cl > 0.0)
    ts, cl = ts[ok], cl[ok]
    order = np.argsort(ts, kind="mergesort")
    ts, cl = ts[order], cl[order]
    keep = np.concatenate(([True], np.diff(ts) > 0.0))
    ts, cl = ts[keep], cl[keep]
    half = 0.5 * float(spread_usd)
    bid = cl - half
    ask = cl + half
    meta = {
        "n_files": len(files),
        "n_ticks": int(len(ts)),
        "hours": round(float(len(ts) / 3600.0), 2),
        "start_utc": datetime.datetime.fromtimestamp(float(ts[0]), tz=datetime.timezone.utc).isoformat(),
        "end_utc": datetime.datetime.fromtimestamp(float(ts[-1]), tz=datetime.timezone.utc).isoformat(),
        "spread_usd": float(spread_usd),
        "n_gaps_gt_60s": int(np.sum(np.diff(ts) > 60.0)),
    }
    return ts, bid, ask, meta


def load_live_l2_streams() -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]], Dict[str, Any]]:
    rows = load_merged_1s_stream_rows()
    n_raw = len(rows)
    ts = np.empty(n_raw, dtype=np.float64)
    bid = np.empty(n_raw, dtype=np.float64)
    ask = np.empty(n_raw, dtype=np.float64)
    mid = np.empty(n_raw, dtype=np.float64)
    for i, r in enumerate(rows):
        ts[i] = float(r.get("ts", 0.0) or 0.0)
        bid[i] = float(r.get("ic_bid", 0.0) or 0.0)
        ask[i] = float(r.get("ic_ask", 0.0) or 0.0)
        mid[i] = float(r.get("ic_mid", 0.0) or 0.0)

    ok = (
        np.isfinite(ts)
        & np.isfinite(bid)
        & np.isfinite(ask)
        & np.isfinite(mid)
        & (mid > 0.0)
        & (bid > 0.0)
        & (ask > 0.0)
        & (ask >= bid)
    )
    n_bad = int(n_raw - ok.sum())
    ts, bid, ask = ts[ok], bid[ok], ask[ok]
    order = np.argsort(ts, kind="mergesort")
    ts, bid, ask = ts[order], bid[order], ask[order]
    keep = np.concatenate(([True], np.diff(ts) > 0.0))
    ts, bid, ask = ts[keep], bid[keep], ask[keep]

    t_hist_0 = datetime.datetime(2026, 12, 15, 0, 0, tzinfo=datetime.timezone.utc).timestamp()
    t_hist_1 = datetime.datetime(2026, 12, 20, 0, 0, tzinfo=datetime.timezone.utc).timestamp()
    t_fresh_0 = datetime.datetime(2026, 12, 27, 0, 0, tzinfo=datetime.timezone.utc).timestamp()

    m_hist = (ts >= t_hist_0) & (ts < t_hist_1)
    m_fresh = ts >= t_fresh_0

    streams = {
        "LIVE_L2_HIST": (ts[m_hist], bid[m_hist], ask[m_hist]),
        "LIVE_L2_FRESH": (ts[m_fresh], bid[m_fresh], ask[m_fresh]),
    }

    def _stats(t_s: np.ndarray, b_s: np.ndarray, a_s: np.ndarray) -> Dict[str, Any]:
        if len(t_s) == 0:
            return {"n_ticks": 0}
        spd = a_s - b_s
        cuts = np.flatnonzero(np.diff(t_s) > 60.0) + 1
        bounds = [0] + cuts.tolist() + [len(t_s)]
        seg_hours = [round((bounds[i + 1] - bounds[i]) / 3600.0, 2) for i in range(len(bounds) - 1)]
        seg_ge_333h = [h for h in seg_hours if h >= 3.33]
        return {
            "n_ticks": int(len(t_s)),
            "hours": round(float(len(t_s) / 3600.0), 2),
            "start_utc": datetime.datetime.fromtimestamp(float(t_s[0]), tz=datetime.timezone.utc).isoformat(),
            "end_utc": datetime.datetime.fromtimestamp(float(t_s[-1]), tz=datetime.timezone.utc).isoformat(),
            "spread_mean": round(float(spd.mean()), 2),
            "spread_median": round(float(np.median(spd)), 2),
            "spread_p90": round(float(np.quantile(spd, 0.90)), 2),
            "spread_p99": round(float(np.quantile(spd, 0.99)), 2),
            "spread_max": round(float(spd.max()), 2),
            "pct_spread_gt_12": round(float(np.mean(spd > 12.0) * 100.0), 3),
            "n_segments_gap60s": len(seg_hours),
            "segment_hours": seg_hours,
            "n_segments_ge_40bars": len(seg_ge_333h),
            "hours_in_ge_40bars_segs": round(float(sum(seg_ge_333h)), 2),
        }

    meta = {
        "n_raw_rows": int(n_raw),
        "n_bad_ticks_filtered": n_bad,
        "LIVE_L2_HIST": _stats(*streams["LIVE_L2_HIST"]),
        "LIVE_L2_FRESH": _stats(*streams["LIVE_L2_FRESH"]),
    }
    return streams, meta


def replay_bundle_on_segments(
    bundle: Guerrilla5mBundle,
    segments: Sequence[Tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    *,
    max_hold_min: int = 20,
    sl_mult: float = 1.5,
    tp_mult: float = 2.0,
    loot_trig_atr: float = 0.0,
    loot_lock_atr: float = 0.0,
    enable_support: bool = True,
    support_offset_atr: float = 0.75,
    extra_slip_per_side: float = 0.0,
    min_warmup_bars: int = 40,
    split_on_gap_sec: Optional[float] = 60.0,
    max_gap_exit_sec: float = 60.0,
) -> Dict[str, Any]:
    """
    Replay frozen `Guerrilla5mBundle` blindly over one or more 1s `(name, ts, bid, ask)` streams.
    If `split_on_gap_sec` is set, splits each stream on gaps > `split_on_gap_sec` so HMM/features
    warm up cleanly per contiguous segment; if None, warms up continuously across minor gaps
    while still enforcing `max_gap_exit_sec` force-exits in the execution kernel.
    """
    all_tuples = []
    tot_bars = 0
    tot_sig = 0
    tot_allowed = 0
    tot_shock = 0
    tot_hours = 0.0
    segs_used = 0

    for name, raw_ts, raw_bid, raw_ask in segments:
        if len(raw_ts) == 0:
            continue
        if split_on_gap_sec is not None:
            cuts = np.flatnonzero(np.diff(raw_ts) > float(split_on_gap_sec)) + 1
            bounds = [0] + cuts.tolist() + [len(raw_ts)]
            sub_segs = [(raw_ts[bounds[i]:bounds[i + 1]], raw_bid[bounds[i]:bounds[i + 1]], raw_ask[bounds[i]:bounds[i + 1]]) for i in range(len(bounds) - 1)]
        else:
            sub_segs = [(raw_ts, raw_bid, raw_ask)]

        for s_ts, s_bid, s_ask in sub_segs:
            if len(s_ts) < 600:
                continue
            mid = 0.5 * (s_bid + s_ask)
            df_5m = resample_1s_to_5m_bars(s_ts, mid, bar_sec=BAR_SEC, drop_incomplete_last=True)
            if len(df_5m) <= min_warmup_bars:
                continue
            segs_used += 1
            tot_hours += float(len(s_ts) / 3600.0)
            tot_bars += len(df_5m)

            sc = bundle.score_bars(df_5m, min_warmup_bars=min_warmup_bars)
            sig = sc["signal_side"]
            tot_sig += int(np.sum(sig != 0))
            tot_shock += int(np.sum(sc["is_shock"]))
            tot_allowed += int(np.sum(sc["allowed"]))

            ev_idx = np.flatnonzero(sig != 0)
            if len(ev_idx) == 0:
                continue
            sig_close_ts = sc["sig_close_ts"][ev_idx]
            ev_s1_start = np.searchsorted(s_ts, sig_close_ts, side="right").astype(np.int64)
            ev_side = sig[ev_idx].astype(np.int8)
            ev_atr = sc["atr"][ev_idx]
            ev_allowed = sc["allowed"][ev_idx].astype(np.int8)
            bar_shock = sc["is_shock"].astype(np.int8)

            rt = _sim_guerrilla_1s_bidask_kernel(
                s_ts, s_bid, s_ask,
                sig_close_ts, ev_s1_start, ev_side, ev_atr, ev_allowed,
                sc["ts"], bar_shock,
                int(max_hold_min), float(sl_mult), float(tp_mult),
                float(loot_trig_atr), float(loot_lock_atr),
                bool(enable_support), float(support_offset_atr),
                LOT_SIZE, float(extra_slip_per_side), float(max_gap_exit_sec), True,
            )
            all_tuples.append(rt)

    if not all_tuples:
        empty = (
            np.zeros(0, dtype=np.int8), np.zeros(0, dtype=np.int8),
            np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.int8), np.zeros(0, dtype=np.int8),
            np.zeros(0, dtype=np.int8), np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.float64),
        )
        out = summarize_1s_run(empty, span_days=0.0)
    else:
        merged = tuple(np.concatenate([t[j] for t in all_tuples]) for j in range(11))
        out = summarize_1s_run(merged, span_days=tot_hours / 24.0)

    out.update({
        "segments_used": int(segs_used),
        "hours_used": round(tot_hours, 2),
        "bars_5m": int(tot_bars),
        "primary_signals": int(tot_sig),
        "shock_bars": int(tot_shock),
        "allowed_signals": int(tot_allowed),
        "extra_slip_per_side": float(extra_slip_per_side),
        "mode_split_on_gap": split_on_gap_sec is not None,
    })
    return out


def verify_pickle_roundtrip(bundle: Guerrilla5mBundle, df_sample: pd.DataFrame) -> Dict[str, Any]:
    s1 = bundle.score_bars(df_sample, min_warmup_bars=40)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "rt_bundle.pkl"
        bundle.save(p)
        loaded = Guerrilla5mBundle.load(p)
    s2 = loaded.score_bars(df_sample, min_warmup_bars=40)

    diffs: Dict[str, float] = {}
    for k in ("p_shock", "p_logreg", "atr"):
        a = np.nan_to_num(s1[k], nan=-999.0)
        b = np.nan_to_num(s2[k], nan=-999.0)
        diffs[k] = float(np.max(np.abs(a - b)))
    diffs["allowed"] = float(np.max(np.abs(s1["allowed"].astype(int) - s2["allowed"].astype(int))))
    diffs["is_shock"] = float(np.max(np.abs(s1["is_shock"].astype(int) - s2["is_shock"].astype(int))))
    max_d = max(diffs.values())
    return {"max_abs_diff": max_d, "diffs": diffs, "pass": bool(max_d == 0.0)}


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    print("=" * 88)
    print("TICKET-01 — v9_guerrilla_5m_bundle + COST/USD RISK + REAL 1s/LIVE_L2 AUDIT")
    print("=" * 88)

    df_5m = load_tf_df("5m")
    m1_ts, m1_o, m1_h, m1_l, m1_c = load_m1_arrays()
    print(f"[DATA] 5m bars={len(df_5m):,} ({df_5m['dt'].iloc[0]} -> {df_5m['dt'].iloc[-1]})")
    print(f"[DATA] 1m bars={len(m1_ts):,} ({pd.to_datetime(m1_ts[0], unit='s', utc=True)} -> {pd.to_datetime(m1_ts[-1], unit='s', utc=True)})")

    # ------------------------------------------------------------------
    # Section A: Domain-Parity Ablation (full_37 vs price_35)
    # ------------------------------------------------------------------
    print("\n--- SECTION A: Domain-Parity Ablation (2023-2026 WF, 1m inner bars) ---")
    wf_full = build_wf_5m(df_5m, m1_ts, m1_o, m1_h, m1_l, m1_c, include_volume=True, label_hold_min=20)
    wf_price = build_wf_5m(df_5m, m1_ts, m1_o, m1_h, m1_l, m1_c, include_volume=False, label_hold_min=20)

    ablation: Dict[str, Any] = {}
    for wf in (wf_full, wf_price):
        t2 = run_m1_with_risk(wf, m1_ts, m1_o, m1_h, m1_l, m1_c, hold=20, sup=False, fixed_cost=False, cost_usd=REF_RT_COST_USD)
        t6 = run_m1_with_risk(wf, m1_ts, m1_o, m1_h, m1_l, m1_c, hold=20, sup=True, fixed_cost=False, cost_usd=REF_RT_COST_USD)
        ablation[wf["name"]] = {"T2_20m": t2, "T6_20m": t6}
        print(
            f"  {wf['name']:8s} | T2: tr={t2['trades']:4d} PF={t2['pf']:.3f} usd=${t2['pnl_usd_001']:+7.2f} "
            f"DD=${t2['risk']['max_dd_usd']:6.2f} pos={t2['pos_years']} yrs={t2['per_year_pct']}"
        )
        print(
            f"  {wf['name']:8s} | T6: tr={t6['trades']:4d} PF={t6['pf']:.3f} usd=${t6['pnl_usd_001']:+7.2f} "
            f"DD=${t6['risk']['max_dd_usd']:6.2f} pos={t6['pos_years']} yrs={t6['per_year_pct']}"
        )

    full_t6_usd = ablation["full_37"]["T6_20m"]["pnl_usd_001"]
    price_t6_usd = ablation["price_35"]["T6_20m"]["pnl_usd_001"]
    price_t6_pos = ablation["price_35"]["T6_20m"]["pos_years"]
    usd_delta_pct = (price_t6_usd - full_t6_usd) / max(abs(full_t6_usd), 1e-6) * 100.0
    print(f"  [ABLATION DELTA] price_35 vs full_37 on T6: {usd_delta_pct:+.1f}% USD | pos_years={price_t6_pos}")
    ablation["delta_price_vs_full_t6_usd_pct"] = round(usd_delta_pct, 2)

    # Use price_35 for Section B/C/D (100% portable to LIVE_L2 and MT5!)
    wf_use = wf_price

    # ------------------------------------------------------------------
    # Section B: T6 & T2 Cost Stress ($7/$10/$15/$20 fixed RT) + USD Risk
    # ------------------------------------------------------------------
    print("\n--- SECTION B: Cost Stress (2024-2026 fixed RT USD) & Full USD Risk ---")
    cost_stress: Dict[str, Any] = {"T6_20m_2024_2026": {}, "T2_20m_2024_2026": {}, "T6_20m_2023_2026_scaled7": {}, "T2_20m_2023_2026_scaled7": {}}
    cost_stress["T6_20m_2023_2026_scaled7"] = ablation["price_35"]["T6_20m"]
    cost_stress["T2_20m_2023_2026_scaled7"] = ablation["price_35"]["T2_20m"]
    for c_usd in (7.0, 10.0, 15.0, 20.0):
        ck = f"${int(c_usd)}"
        r6 = run_m1_with_risk(wf_use, m1_ts, m1_o, m1_h, m1_l, m1_c, hold=20, sup=True, fixed_cost=True, cost_usd=c_usd, min_yr=2024, max_yr=2026)
        r2 = run_m1_with_risk(wf_use, m1_ts, m1_o, m1_h, m1_l, m1_c, hold=20, sup=False, fixed_cost=True, cost_usd=c_usd, min_yr=2024, max_yr=2026)
        cost_stress["T6_20m_2024_2026"][ck] = r6
        cost_stress["T2_20m_2024_2026"][ck] = r2
        print(
            f"  RT={ck:3s} | T6: usd=${r6['pnl_usd_001']:+7.2f} PF={r6['pf']:.3f} MaxDD=${r6['risk']['max_dd_usd']:6.2f} "
            f"worstDay=${r6['risk']['worst_day_usd']:+6.2f} worstWk=${r6['risk']['worst_week_usd']:+6.2f} "
            f"maxStreak={r6['risk']['max_consec_losses']} (${r6['risk']['max_consec_loss_usd']:+6.2f}) pos={r6['pos_years']}"
        )
        print(
            f"  RT={ck:3s} | T2: usd=${r2['pnl_usd_001']:+7.2f} PF={r2['pf']:.3f} MaxDD=${r2['risk']['max_dd_usd']:6.2f} "
            f"worstDay=${r2['risk']['worst_day_usd']:+6.2f} worstWk=${r2['risk']['worst_week_usd']:+6.2f} "
            f"maxStreak={r2['risk']['max_consec_losses']} (${r2['risk']['max_consec_loss_usd']:+6.2f}) pos={r2['pos_years']}"
        )

    # ------------------------------------------------------------------
    # Section C: T6 + Loot-Lock Matrix (select strictly on 2023-2025!)
    # ------------------------------------------------------------------
    print("\n--- SECTION C: T6 + Loot-Lock Matrix (selection 2023-2025, 2026 blind) ---")
    ll_specs = {
        "T6_Base_20m": dict(hold=20, ltrig=0.0, llock=0.0, sup=True),
        "T6_LootLock_20m": dict(hold=20, ltrig=1.0, llock=0.35, sup=True),
        "T6_Base_15m": dict(hold=15, ltrig=0.0, llock=0.0, sup=True),
        "T6_LootLock_15m": dict(hold=15, ltrig=1.0, llock=0.35, sup=True),
    }
    ll_results: Dict[str, Any] = {}
    best_pre26_name = "T6_Base_20m"
    best_pre26_score = -1e18
    for name, sp in ll_specs.items():
        r_pre = run_m1_with_risk(wf_use, m1_ts, m1_o, m1_h, m1_l, m1_c, min_yr=2023, max_yr=2025, **sp)
        r_26 = run_m1_with_risk(wf_use, m1_ts, m1_o, m1_h, m1_l, m1_c, min_yr=2026, max_yr=2026, **sp)
        r_all = run_m1_with_risk(wf_use, m1_ts, m1_o, m1_h, m1_l, m1_c, min_yr=2023, max_yr=2026, **sp)
        ll_results[name] = {"params": sp, "pre2026_23_25": r_pre, "blind_2026": r_26, "full_23_26": r_all}
        score_pre = r_pre["pnl_usd_001"]
        if score_pre > best_pre26_score:
            best_pre26_score = score_pre
            best_pre26_name = name
        print(
            f"  {name:16s} | 23-25: usd=${r_pre['pnl_usd_001']:+7.2f} PF={r_pre['pf']:.3f} DD=${r_pre['risk']['max_dd_usd']:6.2f} hold={r_pre['avg_hold_m']:4.1f}m "
            f"| 2026 BLIND: usd=${r_26['pnl_usd_001']:+7.2f} PF={r_26['pf']:.3f} DD=${r_26['risk']['max_dd_usd']:6.2f} "
            f"| ALL: usd=${r_all['pnl_usd_001']:+7.2f} pos={r_all['pos_years']}"
        )
    print(f"  [PRE-2026 WINNER] {best_pre26_name}")

    # ------------------------------------------------------------------
    # Section D: Freeze Full Bundle & Blind 2026-12 1s / LIVE_L2 Replay
    # ------------------------------------------------------------------
    print("\n--- SECTION D: Freeze v9_guerrilla_5m_bundle & Blind 2026-12 1s/LIVE_L2 Replay ---")
    win_sp = ll_specs[best_pre26_name]
    bundle_tactic = dict(DEFAULT_TACTIC_PARAMS)
    bundle_tactic.update({
        "max_hold_min": win_sp["hold"],
        "loot_trig_atr": win_sp["ltrig"],
        "loot_lock_atr": win_sp["llock"],
        "enable_support": True,
        "selected_variant": best_pre26_name,
    })
    bundle = fit_v9_bundle(
        df_5m, m1_ts, m1_o, m1_h, m1_l, m1_c,
        include_volume=False,
        tactic_params=bundle_tactic,
        label_hold_min=20,
        metadata={
            "ticket": "TICKET-01",
            "ablation_price35_vs_full37_usd_pct": round(usd_delta_pct, 2),
            "selected_pre2026_variant": best_pre26_name,
        },
    )
    saved_path = bundle.save(DEFAULT_BUNDLE_PATH)
    print(
        f"[BUNDLE SAVED] {saved_path} | features={len(bundle.bar_feature_cols) + len(bundle.event_feature_cols)} "
        f"| thr={bundle.prob_threshold:.4f} | hmm_p90={bundle.hmm_p90:.4f} "
        f"| inner_val_pass={bundle.metadata['inner_val_pass_rate_pct']}%"
    )

    # Round-trip parity check on last 1000 5m bars
    rt_check = verify_pickle_roundtrip(bundle, df_5m.tail(1000).reset_index(drop=True))
    print(f"[ROUND-TRIP] pass={rt_check['pass']} max_abs_diff={rt_check['max_abs_diff']}")

    # Reload strictly from disk for blind December replay
    frozen = Guerrilla5mBundle.load(saved_path)

    # 1. Binance 1s 14d (synthetic $7 & $10 RT)
    bn_ts7, bn_b7, bn_a7, bn_meta7 = load_binance_1s_concat(spread_usd=7.0)
    _, bn_b10, bn_a10, _ = load_binance_1s_concat(spread_usd=10.0)
    bn_replay: Dict[str, Any] = {"meta": bn_meta7}
    for tag, (bb, ba) in (("$7", (bn_b7, bn_a7)), ("$10", (bn_b10, bn_a10))):
        bn_replay[f"T2_{tag}"] = replay_bundle_on_segments(frozen, [("BIN14", bn_ts7, bb, ba)], max_hold_min=20, enable_support=False, split_on_gap_sec=60.0)
        bn_replay[f"T6_{tag}"] = replay_bundle_on_segments(frozen, [("BIN14", bn_ts7, bb, ba)], max_hold_min=20, enable_support=True, split_on_gap_sec=60.0)
        print(
            f"  BINANCE_1S_14D ({tag:3s}) | T2: tr={bn_replay[f'T2_{tag}']['trades']:3d} PF={bn_replay[f'T2_{tag}']['pf']:.3f} usd=${bn_replay[f'T2_{tag}']['pnl_usd_001']:+6.2f} "
            f"| T6: tr={bn_replay[f'T6_{tag}']['trades']:3d} PF={bn_replay[f'T6_{tag}']['pf']:.3f} usd=${bn_replay[f'T6_{tag}']['pnl_usd_001']:+6.2f} DD=${bn_replay[f'T6_{tag}']['max_dd_usd']:5.2f} sup={bn_replay[f'T6_{tag}']['support_fills']}"
        )

    # 2. IC Markets LIVE_L2 (real bid/ask!)
    l2_streams, l2_meta = load_live_l2_streams()
    print(f"\n[LIVE_L2 META] raw={l2_meta['n_raw_rows']} bad_filtered={l2_meta['n_bad_ticks_filtered']}")
    for sk in ("LIVE_L2_HIST", "LIVE_L2_FRESH"):
        sm = l2_meta[sk]
        print(
            f"  {sk:14s}: {sm['hours']}h | segs={sm['n_segments_gap60s']} (>=40bars: {sm['n_segments_ge_40bars']}, {sm['hours_in_ge_40bars_segs']}h) "
            f"| spread med=${sm['spread_median']} p90=${sm['spread_p90']} p99=${sm['spread_p99']} max=${sm['spread_max']} (>12$: {sm['pct_spread_gt_12']}%)"
        )

    hist_seg = [("LIVE_L2_HIST", *l2_streams["LIVE_L2_HIST"])]
    fresh_seg = [("LIVE_L2_FRESH", *l2_streams["LIVE_L2_FRESH"])]
    comb_seg = hist_seg + fresh_seg

    l2_replay: Dict[str, Any] = {"meta": l2_meta, "strict_seg_warmup": {}, "continuous_bar_warmup_gap60_exit": {}}
    # Strict per-segment warmup (split on gap > 60s)
    for label, segs in (("HIST", hist_seg), ("FRESH", fresh_seg), ("COMBINED", comb_seg)):
        for slip in (0.0, 1.0, 2.0):
            if label != "COMBINED" and slip > 0.0:
                continue
            k2 = f"{label}_T2_slip{int(slip)}"
            k6 = f"{label}_T6_slip{int(slip)}"
            l2_replay["strict_seg_warmup"][k2] = replay_bundle_on_segments(frozen, segs, max_hold_min=20, enable_support=False, extra_slip_per_side=slip, split_on_gap_sec=60.0)
            l2_replay["strict_seg_warmup"][k6] = replay_bundle_on_segments(frozen, segs, max_hold_min=20, enable_support=True, extra_slip_per_side=slip, split_on_gap_sec=60.0)
            if best_pre26_name != "T6_Base_20m":
                kw = f"{label}_{best_pre26_name}_slip{int(slip)}"
                l2_replay["strict_seg_warmup"][kw] = replay_bundle_on_segments(
                    frozen, segs,
                    max_hold_min=win_sp["hold"], loot_trig_atr=win_sp["ltrig"], loot_lock_atr=win_sp["llock"],
                    enable_support=True, extra_slip_per_side=slip, split_on_gap_sec=60.0,
                )
            r2, r6 = l2_replay["strict_seg_warmup"][k2], l2_replay["strict_seg_warmup"][k6]
            print(
                f"  L2_STRICT {label:8s} slip=${int(slip)}/side | T2: tr={r2['trades']:3d} PF={r2['pf']:.3f} usd=${r2['pnl_usd_001']:+6.2f} spd=${r2['entry_spread_mean']:.2f} "
                f"| T6: tr={r6['trades']:3d} PF={r6['pf']:.3f} usd=${r6['pnl_usd_001']:+6.2f} DD=${r6['max_dd_usd']:5.2f} sup={r6['support_fills']} gap={r6['gap_exits']}"
            )

    # Continuous bar-level warmup (still force-exits any trade hitting gap > 60s!)
    for slip in (0.0, 1.0, 2.0):
        k2 = f"COMBINED_T2_slip{int(slip)}"
        k6 = f"COMBINED_T6_slip{int(slip)}"
        l2_replay["continuous_bar_warmup_gap60_exit"][k2] = replay_bundle_on_segments(frozen, comb_seg, max_hold_min=20, enable_support=False, extra_slip_per_side=slip, split_on_gap_sec=None, max_gap_exit_sec=60.0)
        l2_replay["continuous_bar_warmup_gap60_exit"][k6] = replay_bundle_on_segments(frozen, comb_seg, max_hold_min=20, enable_support=True, extra_slip_per_side=slip, split_on_gap_sec=None, max_gap_exit_sec=60.0)
        r2, r6 = l2_replay["continuous_bar_warmup_gap60_exit"][k2], l2_replay["continuous_bar_warmup_gap60_exit"][k6]
        print(
            f"  L2_CONT   COMBINED slip=${int(slip)}/side | T2: tr={r2['trades']:3d} PF={r2['pf']:.3f} usd=${r2['pnl_usd_001']:+6.2f} "
            f"| T6: tr={r6['trades']:3d} PF={r6['pf']:.3f} usd=${r6['pnl_usd_001']:+6.2f} DD=${r6['max_dd_usd']:5.2f} sup={r6['support_fills']} gap={r6['gap_exits']}"
        )

    # ------------------------------------------------------------------
    # Explicit Go/No-Go Evaluation
    # ------------------------------------------------------------------
    t6_rt10 = cost_stress["T6_20m_2024_2026"]["$10"]
    l2_comb_t6 = l2_replay["strict_seg_warmup"]["COMBINED_T6_slip0"]
    l2_cont_t6 = l2_replay["continuous_bar_warmup_gap60_exit"]["COMBINED_T6_slip0"]
    bn_t6_7 = bn_replay["T6_$7"]

    gates = {
        "roundtrip_zero_diff": bool(rt_check["pass"]),
        "price35_vs_full37_ok": bool(price_t6_pos == "4/4" and usd_delta_pct >= -15.0),
        "t6_survives_rt10_cost": bool(t6_rt10["pnl_usd_001"] > 0.0 and t6_rt10["pf"] >= 1.00),
        "t6_maxdd_usd_check": {
            "max_dd_usd_scaled7_23_26": ablation["price_35"]["T6_20m"]["risk"]["max_dd_usd"],
            "max_dd_usd_rt10_24_26": t6_rt10["risk"]["max_dd_usd"],
            "annual_pnl_rt10_24_26": round(t6_rt10["pnl_usd_001"] / 2.83, 2),
        },
        "live_l2_strict_trades": int(l2_comb_t6["trades"]),
        "live_l2_strict_pf": float(l2_comb_t6["pf"]),
        "live_l2_strict_pass": bool(l2_comb_t6["trades"] >= 10 and l2_comb_t6["pf"] >= 1.00),
        "live_l2_cont_trades": int(l2_cont_t6["trades"]),
        "live_l2_cont_pf": float(l2_cont_t6["pf"]),
        "binance_14d_t6_pf": float(bn_t6_7["pf"]),
        "binance_14d_t6_trades": int(bn_t6_7["trades"]),
    }
    gates["overall_go"] = bool(
        gates["roundtrip_zero_diff"]
        and gates["price35_vs_full37_ok"]
        and gates["t6_survives_rt10_cost"]
        and gates["live_l2_strict_pass"]
    )

    print("\n" + "=" * 88)
    print(f"GO/NO-GO SUMMARY: overall_go={gates['overall_go']}")
    for gk, gv in gates.items():
        print(f"  {gk}: {gv}")
    print("=" * 88)

    report = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "bundle_path": str(saved_path),
        "bundle_meta": frozen.to_meta_dict(),
        "roundtrip_check": rt_check,
        "section_a_ablation": ablation,
        "section_b_cost_stress_and_risk": cost_stress,
        "section_c_lootlock_matrix": ll_results,
        "selected_pre2026_variant": best_pre26_name,
        "section_d_binance_1s_14d": bn_replay,
        "section_d_live_l2": l2_replay,
        "go_no_go": gates,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[DONE] Saved report to {REPORT_PATH} ({report['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
