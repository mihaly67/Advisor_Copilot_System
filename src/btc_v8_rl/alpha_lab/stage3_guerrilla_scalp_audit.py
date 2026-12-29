#!/usr/bin/env python3
"""
stage3_guerrilla_scalp_audit.py — Honest 1m-Inner-Bar Audit of Guerrilla Scalping Tactics.

Tests the classic guerrilla scalping toolkit on 4 blind OOS years (2023-2026) using REAL
1-minute inner bars (`bars_1m_full_BTCUSD.csv`, 2.5M rows) so there is zero bar-resolution illusion:
  - Strict ask/bid crossing for pending LIMIT orders (`CRECY_AMBUSH`):
      BUY_LIMIT fills ONLY if `low <= limit_px - half_cost`
      SELL_LIMIT fills ONLY if `high >= limit_px + half_cost`
  - Pessimistic SL checked strictly BEFORE TP on every 1m bar
  - Causal Loot-Lock (armed AFTER bar survival, active from next 1m bar)
  - Capped Support Add-On (at most 1 leg at -0.75*ATR, blocked during HMM shock, shared hard SL)
  - Strict expanding walk-forward (2023-2026) with 3-day purge+embargo, train-only HMM v2.1 & L2_LogReg

Cost stress test: fixed $7 / $10 / $15 / $20 RT on 2024-2026 ($60k-$126k BTC).
"""
from __future__ import annotations

import json
import math
import os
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
from numba import njit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v8_rl.alpha_lab.stage1_timeframe_physics import (
    DATA_DIR,
    LOT_SIZE,
    MIN_RT_COST_USD,
    REF_PRICE,
    REF_RT_COST_USD,
    compute_archetype_signal,
    compute_atr14,
    load_tf_df,
)
from btc_v8_rl.alpha_lab.stage2_metalabel_models import (
    BAR_FEATURE_COLS,
    EMBARGO_SEC,
    _select_threshold_inner_val,
    build_causal_features,
    filter_hmm_features,
    fit_fold_hmm_train_only,
    purged_embargo_masks,
)

OUT_DIR = Path("/data/LGBM_copilot/models/v8_rl/alpha_lab")
OUT_JSON = OUT_DIR / "stage3_guerrilla_report.json"


# ---------------------------------------------------------------------------
# Fast 1m OHLC Loader (strictly needed cols only)
# ---------------------------------------------------------------------------
def load_m1_arrays() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p = DATA_DIR / "bars_1m_full_BTCUSD.csv"
    df = pd.read_csv(p, usecols=["Start_Timestamp", "Open", "High", "Low", "Close"])
    dt = pd.to_datetime(df["Start_Timestamp"], utc=True, errors="coerce")
    m = dt.notna() & (df["Close"] > 0)
    df = df.loc[m].copy()
    dt = dt.loc[m]
    ts = dt.dt.as_unit("s").astype("int64").to_numpy()
    order = np.argsort(ts, kind="mergesort")
    ts = ts[order]
    o = df["Open"].to_numpy(dtype=np.float64)[order]
    h = df["High"].to_numpy(dtype=np.float64)[order]
    l = df["Low"].to_numpy(dtype=np.float64)[order]
    c = df["Close"].to_numpy(dtype=np.float64)[order]
    # Deduplicate timestamps keeping last
    keep = np.concatenate((ts[:-1] != ts[1:], [True]))
    return ts[keep], o[keep], h[keep], l[keep], c[keep]


# ---------------------------------------------------------------------------
# Numba 1m-Inner-Bar Guerrilla Execution Kernel
# ---------------------------------------------------------------------------
@njit(cache=False)
def _sim_guerrilla_m1_kernel(
    m1_ts: np.ndarray,
    m1_open: np.ndarray,
    m1_high: np.ndarray,
    m1_low: np.ndarray,
    m1_close: np.ndarray,
    sig_close_ts: np.ndarray,   # exact timestamp when signal bar closes
    ev_m1_start: np.ndarray,    # searchsorted(m1_ts, sig_close_ts, side='right')
    ev_side: np.ndarray,        # +1 / -1
    ev_ref_px: np.ndarray,      # signal bar close price
    ev_atr: np.ndarray,         # ATR(14) at signal bar
    ev_allowed: np.ndarray,     # 1 = allowed, 0 = skipped
    ev_shock: np.ndarray,       # 1 = HMM shock at signal bar
    m1_shock_ts: np.ndarray,    # bar timestamps of signal TF for shock lookup
    m1_shock_flag: np.ndarray,  # shock flag aligned to m1_shock_ts
    limit_offset_atr: float,    # 0.0 => MARKET entry; >0 => pending LIMIT at ref -/+ offset*ATR
    ttl_min: int,               # pending order lifetime in minutes
    max_hold_min: int,          # hard guerrilla timeout in minutes
    sl_mult: float,
    tp_mult: float,
    loot_trig_atr: float,       # 0.0 => disabled
    loot_lock_atr: float,
    enable_support: bool,       # capped 1 add-on leg at -support_offset*ATR if NOT shock
    support_offset_atr: float,
    use_fixed_cost: bool,
    fixed_rt_usd: float,
    ref_price: float,
    min_rt_usd: float,
    lot_size: float,
    enforce_sequential: bool,
):
    n_ev = len(ev_m1_start)
    n_m1 = len(m1_ts)
    n_sh = len(m1_shock_ts)

    out_taken = np.zeros(n_ev, dtype=np.int8)
    out_filled = np.zeros(n_ev, dtype=np.int8)
    out_net_ret = np.zeros(n_ev, dtype=np.float64)
    out_net_usd = np.zeros(n_ev, dtype=np.float64)
    out_net_pts = np.zeros(n_ev, dtype=np.float64)
    out_hold_min = np.zeros(n_ev, dtype=np.float64)
    out_reason = np.zeros(n_ev, dtype=np.int8)     # -1=SL, 1=TP, 0=TO, 2=LOOT_LOCK
    out_support = np.zeros(n_ev, dtype=np.int8)
    out_loot = np.zeros(n_ev, dtype=np.int8)
    out_exit_ts = np.zeros(n_ev, dtype=np.int64)

    next_free_ts = -1
    sh_ptr = 0

    for e in range(n_ev):
        if ev_allowed[e] == 0:
            continue
        c_ts = sig_close_ts[e]
        if enforce_sequential and c_ts < next_free_ts:
            continue
        i0 = ev_m1_start[e]
        if i0 >= n_m1:
            continue
        side = ev_side[e]
        ref_px = ev_ref_px[e]
        atr_e = ev_atr[e]
        if atr_e <= 0.0 or ref_px <= 0.0:
            continue

        out_taken[e] = 1
        rt_cost = fixed_rt_usd if use_fixed_cost else max(fixed_rt_usd * (ref_px / ref_price), min_rt_usd)
        half_cost = 0.5 * rt_cost

        # 1. Entry: MARKET or pending LIMIT (CRECY_AMBUSH with strict ask/bid crossing!)
        filled = False
        fill_i = i0
        entry_p = 0.0
        if limit_offset_atr <= 0.0:
            # Market entry strictly at next 1m bar open (paying entry half-spread)
            filled = True
            fill_i = i0
            entry_p = m1_open[i0]
        else:
            lim_px = (ref_px - limit_offset_atr * atr_e) if side == 1 else (ref_px + limit_offset_atr * atr_e)
            lim_end_ts = c_ts + ttl_min * 60
            k = i0
            while k < n_m1 and m1_ts[k] <= lim_end_ts:
                if side == 1:
                    # BUY_LIMIT fills ONLY if ask <= lim_px => low + half_cost <= lim_px
                    if m1_low[k] <= lim_px - half_cost:
                        filled = True
                        fill_i = k
                        entry_p = lim_px
                        break
                else:
                    # SELL_LIMIT fills ONLY if bid >= lim_px => high - half_cost >= lim_px
                    if m1_high[k] >= lim_px + half_cost:
                        filled = True
                        fill_i = k
                        entry_p = lim_px
                        break
                k += 1

        if not filled:
            continue

        out_filled[e] = 1
        fill_ts = m1_ts[fill_i]
        sl_p = (entry_p - sl_mult * atr_e) if side == 1 else (entry_p + sl_mult * atr_e)
        tp_p = (entry_p + tp_mult * atr_e) if side == 1 else (entry_p - tp_mult * atr_e)
        sup_px = (entry_p - support_offset_atr * atr_e) if side == 1 else (entry_p + support_offset_atr * atr_e)

        has_sup = False
        sup_entry_p = 0.0
        loot_armed = False
        best_fav = entry_p
        exit_ts = fill_ts
        exit_p = entry_p
        reason = 0

        hard_end_ts = fill_ts + max_hold_min * 60
        k = fill_i + 1 if limit_offset_atr > 0.0 else fill_i
        if k >= n_m1:
            k = n_m1 - 1

        while k < n_m1:
            ts_k = m1_ts[k]
            hi = m1_high[k]
            lo = m1_low[k]
            cl = m1_close[k]

            # A. Pessimistic SL check strictly BEFORE TP!
            hit_sl = False
            hit_tp = False
            if side == 1:
                if lo <= sl_p:
                    hit_sl = True
                    exit_p = sl_p
                elif hi >= tp_p:
                    hit_tp = True
                    exit_p = tp_p
            else:
                if hi >= sl_p:
                    hit_sl = True
                    exit_p = sl_p
                elif lo <= tp_p:
                    hit_tp = True
                    exit_p = tp_p

            if hit_sl or hit_tp or ts_k >= hard_end_ts:
                if not (hit_sl or hit_tp):
                    exit_p = cl
                    reason = 0
                elif hit_sl:
                    reason = 2 if loot_armed else -1
                else:
                    reason = 1
                exit_ts = ts_k
                break

            # B. Check capped support add-on (only after surviving SL check, only if NOT in shock!)
            if enable_support and (not has_sup):
                while sh_ptr + 1 < n_sh and m1_shock_ts[sh_ptr + 1] <= ts_k:
                    sh_ptr += 1
                cur_shock = m1_shock_flag[sh_ptr] if n_sh > 0 else ev_shock[e]
                if cur_shock == 0:
                    if side == 1 and lo <= sup_px - half_cost:
                        has_sup = True
                        sup_entry_p = sup_px
                        out_support[e] = 1
                    elif side == -1 and hi >= sup_px + half_cost:
                        has_sup = True
                        sup_entry_p = sup_px
                        out_support[e] = 1

            # C. Causal Loot-Lock (takes effect strictly on NEXT 1m bar!)
            if loot_trig_atr > 0.0 and (not loot_armed):
                if side == 1:
                    if hi > best_fav:
                        best_fav = hi
                    if (best_fav - entry_p) >= loot_trig_atr * atr_e:
                        lock_p = entry_p + loot_lock_atr * atr_e
                        if lock_p > sl_p:
                            sl_p = lock_p
                            loot_armed = True
                            out_loot[e] = 1
                else:
                    if lo < best_fav:
                        best_fav = lo
                    if (entry_p - best_fav) >= loot_trig_atr * atr_e:
                        lock_p = entry_p - loot_lock_atr * atr_e
                        if lock_p < sl_p:
                            sl_p = lock_p
                            loot_armed = True
                            out_loot[e] = 1

            if k == n_m1 - 1:
                exit_p = cl
                exit_ts = ts_k
                reason = 0
                break
            k += 1

        # Exact PnL accounting (full RT cost per leg; LIMIT saves spread on entry only via crossing rule!)
        # For conservative parity: deduct full `rt_cost` for MARKET legs; for LIMIT leg deduct `half_cost` exit
        # because entry already had to cross `lim_px -/+ half_cost`!
        leg1_raw = (exit_p - entry_p) if side == 1 else (entry_p - exit_p)
        leg1_cost = rt_cost if limit_offset_atr <= 0.0 else half_cost
        tot_pts = leg1_raw - leg1_cost
        tot_usd = tot_pts * lot_size
        tot_ret = tot_pts / entry_p  # normalized per 1-leg notional

        if has_sup:
            leg2_raw = (exit_p - sup_entry_p) if side == 1 else (sup_entry_p - exit_p)
            leg2_pts = leg2_raw - half_cost  # limit fill already paid entry half-spread
            tot_pts += leg2_pts
            tot_usd += leg2_pts * lot_size
            tot_ret += leg2_pts / sup_entry_p

        out_net_pts[e] = tot_pts
        out_net_usd[e] = tot_usd
        out_net_ret[e] = tot_ret
        out_hold_min[e] = max(0.0, float(exit_ts - fill_ts) / 60.0)
        out_reason[e] = reason
        out_exit_ts[e] = exit_ts
        if enforce_sequential:
            next_free_ts = exit_ts + 60

    return out_taken, out_filled, out_net_ret, out_net_usd, out_net_pts, out_hold_min, out_reason, out_support, out_loot, out_exit_ts


def summarize_m1_run(res_tuple, years_ev: np.ndarray, span_years: float) -> Dict[str, Any]:
    taken, filled, nret, nusd, npts, hmin, rsn, sup, loot, _ = res_tuple
    mf = filled == 1
    nt = int(mf.sum())
    ntk = int(taken.sum())
    fill_rate = (100.0 * nt / max(ntk, 1))
    if nt == 0:
        return {"trades": 0, "fill_rate_pct": 0.0, "wr_pct": 0.0, "pf": 0.0, "net_ret_pct": 0.0, "pnl_usd_001": 0.0, "avg_pts": 0.0, "max_dd_pct": 0.0, "sharpe_ann": 0.0, "avg_hold_m": 0.0, "pos_years": "0/0"}
    rr = nret[mf]
    uu = nusd[mf]
    pp = npts[mf]
    hm = hmin[mf]
    rs = rsn[mf]
    wins = rr > 0.0
    gw = float(rr[wins].sum())
    gl = float(np.abs(rr[~wins]).sum())
    pf = (gw / gl) if gl > 1e-12 else (9.99 if gw > 0 else 0.0)
    eq = np.cumsum(rr) * 100.0
    peak = np.maximum.accumulate(np.concatenate(([0.0], eq)))[1:]
    max_dd = float(np.max(np.maximum(0.0, peak - eq)))
    tpy = nt / max(span_years, 0.1)
    sd = float(np.std(rr, ddof=1)) if nt > 2 else 0.0
    sharpe = (float(np.mean(rr)) / sd * math.sqrt(tpy)) if sd > 1e-12 else 0.0

    yy = years_ev[mf]
    per_yr: Dict[str, float] = {}
    pos_y = 0
    for y in sorted(np.unique(yy)):
        my = yy == y
        y_ret = float(rr[my].sum() * 100.0)
        per_yr[str(int(y))] = round(y_ret, 2)
        if y_ret > 0.0:
            pos_y += 1

    return {
        "trades": nt,
        "fill_rate_pct": round(fill_rate, 1),
        "wr_pct": round(float(wins.mean() * 100.0), 1),
        "pf": round(pf, 3),
        "net_ret_pct": round(float(rr.sum() * 100.0), 2),
        "pnl_usd_001": round(float(uu.sum()), 2),
        "avg_pts": round(float(pp.mean()), 2),
        "max_dd_pct": round(max_dd, 2),
        "sharpe_ann": round(sharpe, 2),
        "avg_hold_m": round(float(hm.mean()), 1),
        "support_fills": int(sup[mf].sum()),
        "loot_locks": int(loot[mf].sum()),
        "sl_hits": int((rs == -1).sum()),
        "tp_hits": int((rs == 1).sum()),
        "loot_exits": int((rs == 2).sum()),
        "timeouts": int((rs == 0).sum()),
        "pos_years": f"{pos_y}/{len(per_yr)}",
        "per_year_pct": per_yr,
    }


# ---------------------------------------------------------------------------
# Prepare Per-TF Events + Expanding Walk-Forward Masks (TRAIN-only HMM & LogReg)
# ---------------------------------------------------------------------------
def build_wf_bundle(
    tf: str,
    m1_ts: np.ndarray,
    m1_open: np.ndarray,
    m1_high: np.ndarray,
    m1_low: np.ndarray,
    m1_close: np.ndarray,
    label_hold_min: int = 20,
) -> Dict[str, Any]:
    bar_sec = 300 if tf == "5m" else 900
    df = load_tf_df(tf)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    ts = df["ts"].to_numpy(dtype=np.int64)
    yrs = df["year"].to_numpy(dtype=np.int32)
    atr = compute_atr14(h, l, c)
    sig = compute_archetype_signal(df, "Donchian_Fade")

    ev_bar_idx = np.flatnonzero(sig != 0)
    sig_close_ts = ts[ev_bar_idx] + bar_sec - 1  # signal bar finishes strictly at start + bar_sec - 1
    ev_m1_start = np.searchsorted(m1_ts, sig_close_ts, side="right").astype(np.int64)
    ev_side = sig[ev_bar_idx].astype(np.int8)
    ev_ref_px = c[ev_bar_idx]
    ev_atr = atr[ev_bar_idx]
    ev_yrs = yrs[ev_bar_idx]

    # Independent 1m-inner-bar MARKET label for EVERY candidate event (no sequential skipping during labeling!)
    dummy_all = np.ones(len(ev_bar_idx), dtype=np.int8)
    dummy_sh = np.zeros(len(ev_bar_idx), dtype=np.int8)
    lab = _sim_guerrilla_m1_kernel(
        m1_ts, m1_open, m1_high, m1_low, m1_close,
        sig_close_ts, ev_m1_start, ev_side, ev_ref_px, ev_atr,
        dummy_all, dummy_sh, ts[:1], np.zeros(1, dtype=np.int8),
        0.0, 1, label_hold_min, 1.5, 2.0, 0.0, 0.0, False, 0.75,
        False, REF_RT_COST_USD, REF_PRICE, MIN_RT_COST_USD, LOT_SIZE, False,
    )
    lab_filled = lab[1] == 1
    lab_net_ret = lab[2]
    lab_exit_ts = lab[9]
    lab_y = (lab_net_ret > 0.0).astype(np.int32)

    feat_df = build_causal_features(df)
    X_bar_all = np.nan_to_num(feat_df[BAR_FEATURE_COLS].to_numpy(dtype=np.float64), nan=0.0, posinf=10.0, neginf=-10.0)

    # Expanding WF folds 2023..2026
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
        tr_m = tr_m & lab_filled
        te_m = te_m & lab_filled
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

        # Populate OOS bar shock flags for minute-level support guard
        bm_te = (ts >= t_start) & (ts < t_end)
        bar_shock_oos[bm_te] = (p_sh_bar[bm_te] > hmm_p90).astype(np.int8)

        def _ev_X(idxs: np.ndarray) -> np.ndarray:
            bi = ev_bar_idx[idxs]
            sd = ev_side[idxs].astype(np.float64)
            return np.column_stack([
                X_bar_all[bi], sd,
                sd * feat_df["ret_3_atr"].to_numpy()[bi],
                sd * feat_df["ema_trend_atr"].to_numpy()[bi],
                sd * (feat_df["donchian_pos_20"].to_numpy()[bi] - 0.5),
                hmm_bar[bi],
            ])

        sc = StandardScaler()
        X_itr = np.clip(sc.fit_transform(_ev_X(itr_idx)), -5.0, 5.0)
        X_iv = np.clip(sc.transform(_ev_X(iv_idx)), -5.0, 5.0)
        X_te = np.clip(sc.transform(_ev_X(te_idx)), -5.0, 5.0)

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

    # Slice strictly to OOS 2023-2026 events
    m_oos = is_oos
    return {
        "tf": tf,
        "sig_close_ts": sig_close_ts[m_oos],
        "ev_m1_start": ev_m1_start[m_oos],
        "ev_side": ev_side[m_oos],
        "ev_ref_px": ev_ref_px[m_oos],
        "ev_atr": ev_atr[m_oos],
        "ev_yrs": ev_yrs[m_oos],
        "shock_ev": shock_ev[m_oos],
        "allowed_all": np.ones(int(m_oos.sum()), dtype=np.int8),
        "allowed_hmm": allowed_hmm[m_oos],
        "allowed_lr_hmm": allowed_lr_hmm[m_oos],
        "bar_ts": ts,
        "bar_shock": bar_shock_oos,
    }


def main() -> None:
    t0 = time.time()
    print("=" * 84)
    print("STAGE 3 — HONEST 1m-INNER-BAR GUERRILLA SCALP AUDIT (2023-2026)")
    print("=" * 84)
    m1_ts, m1_o, m1_h, m1_l, m1_c = load_m1_arrays()
    print(f"[M1] Loaded {len(m1_ts):,} 1-minute bars ({pd.to_datetime(m1_ts[0], unit='s', utc=True)} -> {pd.to_datetime(m1_ts[-1], unit='s', utc=True)})")

    b5 = build_wf_bundle("5m", m1_ts, m1_o, m1_h, m1_l, m1_c, label_hold_min=20)
    b15 = build_wf_bundle("15m", m1_ts, m1_o, m1_h, m1_l, m1_c, label_hold_min=20)
    print(f"[WF] OOS events: 5m={len(b5['ev_side']):,} | 15m={len(b15['ev_side']):,}")

    def run_tactic(b: Dict[str, Any], allow_key: str, *, lim=0.0, ttl=10, hold=20, sl=1.5, tp=2.0, ltrig=0.0, llock=0.0, sup=False, sup_off=0.75, fixed_cost=False, cost_usd=7.0, min_yr=2023) -> Dict[str, Any]:
        ym = b["ev_yrs"] >= min_yr
        res = _sim_guerrilla_m1_kernel(
            m1_ts, m1_o, m1_h, m1_l, m1_c,
            b["sig_close_ts"][ym], b["ev_m1_start"][ym], b["ev_side"][ym],
            b["ev_ref_px"][ym], b["ev_atr"][ym], b[allow_key][ym], b["shock_ev"][ym],
            b["bar_ts"], b["bar_shock"],
            lim, ttl, hold, sl, tp, ltrig, llock, sup, sup_off,
            fixed_cost, cost_usd, REF_PRICE, MIN_RT_COST_USD, LOT_SIZE, True,
        )
        span_y = 2.83 if min_yr == 2024 else 3.83
        return summarize_m1_run(res, b["ev_yrs"][ym], span_years=span_y)

    # 5m Guerrilla Tactics (all 4 blind OOS years 2023-2026)
    t5 = {
        "T1_Market_20m_Raw": run_tactic(b5, "allowed_all", lim=0.0, hold=20),
        "T1b_Market_20m_HMM": run_tactic(b5, "allowed_hmm", lim=0.0, hold=20),
        "T2_Market_20m_HMM_LR": run_tactic(b5, "allowed_lr_hmm", lim=0.0, hold=20),
        "T3_Crecy_Lim025_20m": run_tactic(b5, "allowed_lr_hmm", lim=0.25, ttl=10, hold=20),
        "T4_Crecy_Lim050_20m": run_tactic(b5, "allowed_lr_hmm", lim=0.50, ttl=10, hold=20),
        "T6_CappedSupport_20m": run_tactic(b5, "allowed_lr_hmm", lim=0.0, hold=20, sup=True, sup_off=0.75),
        "T7_Market_45m_HMM_LR": run_tactic(b5, "allowed_lr_hmm", lim=0.0, hold=45),
    }

    # Pick best entry offset among T2/T3/T4 strictly on 2023-2025 for T5 Loot-Lock 15m
    entry_cands = [
        ("T2_Market", 0.0),
        ("T3_Lim025", 0.25),
        ("T4_Lim050", 0.50),
    ]
    def _pre26_ret(lim_v: float) -> float:
        ym = b5["ev_yrs"] < 2026
        r = _sim_guerrilla_m1_kernel(
            m1_ts, m1_o, m1_h, m1_l, m1_c,
            b5["sig_close_ts"][ym], b5["ev_m1_start"][ym], b5["ev_side"][ym],
            b5["ev_ref_px"][ym], b5["ev_atr"][ym], b5["allowed_lr_hmm"][ym], b5["shock_ev"][ym],
            b5["bar_ts"], b5["bar_shock"],
            lim_v, 10, 20, 1.5, 2.0, 0.0, 0.0, False, 0.75,
            False, REF_RT_COST_USD, REF_PRICE, MIN_RT_COST_USD, LOT_SIZE, True,
        )
        return float(r[2][r[1] == 1].sum())

    best_e_name, best_lim = max(entry_cands, key=lambda x: _pre26_ret(x[1]))
    t5["T5_LootLock_15m"] = run_tactic(b5, "allowed_lr_hmm", lim=best_lim, ttl=10, hold=15, ltrig=1.0, llock=0.35)
    t5["T5_LootLock_15m"]["entry_selected_pre2026"] = best_e_name

    print("\n--- 5m × Donchian_Fade (1m inner bars, 2023-2026) ---")
    for k, v in t5.items():
        print(f"  {k:22s} | tr={v['trades']:5d} fill={v['fill_rate_pct']:5.1f}% hold={v['avg_hold_m']:4.1f}m WR={v['wr_pct']:4.1f}% PF={v['pf']:.3f} ret={v['net_ret_pct']:+7.2f}% usd=${v['pnl_usd_001']:+7.2f} avg={v['avg_pts']:+6.2f}pt DD={v['max_dd_pct']:5.2f}% pos={v['pos_years']} yrs={v.get('per_year_pct')}")

    # 15m comparison
    t15 = {
        "M15_Market_20m_Raw": run_tactic(b15, "allowed_all", lim=0.0, hold=20),
        "M15_Market_20m_HMM_LR": run_tactic(b15, "allowed_lr_hmm", lim=0.0, hold=20),
        "M15_Crecy_Lim025_20m": run_tactic(b15, "allowed_lr_hmm", lim=0.25, ttl=10, hold=20),
        "M15_Market_45m_HMM_LR": run_tactic(b15, "allowed_lr_hmm", lim=0.0, hold=45),
    }
    print("\n--- 15m × Donchian_Fade (1m inner bars, 2023-2026) ---")
    for k, v in t15.items():
        print(f"  {k:22s} | tr={v['trades']:5d} fill={v['fill_rate_pct']:5.1f}% hold={v['avg_hold_m']:4.1f}m WR={v['wr_pct']:4.1f}% PF={v['pf']:.3f} ret={v['net_ret_pct']:+7.2f}% usd=${v['pnl_usd_001']:+7.2f} avg={v['avg_pts']:+6.2f}pt DD={v['max_dd_pct']:5.2f}% pos={v['pos_years']} yrs={v.get('per_year_pct')}")

    # Cost stress test on 2024-2026 (fixed $7, $10, $15, $20 RT!)
    print("\n--- Cost Stress Test (2024-2026, fixed USD RT cost) ---")
    stress: Dict[str, Dict[str, Any]] = {
        "5m_best_entry_20m": {},
        "5m_Market_20m": {},
        "5m_Crecy_Lim025_20m": {},
        "5m_Crecy_Lim050_20m": {},
        "15m_Market_45m": {},
        "15m_Crecy_Lim025_20m": {},
    }
    for c_usd in (7.0, 10.0, 15.0, 20.0):
        ck = f"${int(c_usd)}"
        stress["5m_best_entry_20m"][ck] = run_tactic(b5, "allowed_lr_hmm", lim=best_lim, ttl=10, hold=20, fixed_cost=True, cost_usd=c_usd, min_yr=2024)
        stress["5m_Market_20m"][ck] = run_tactic(b5, "allowed_lr_hmm", lim=0.0, hold=20, fixed_cost=True, cost_usd=c_usd, min_yr=2024)
        stress["5m_Crecy_Lim025_20m"][ck] = run_tactic(b5, "allowed_lr_hmm", lim=0.25, ttl=10, hold=20, fixed_cost=True, cost_usd=c_usd, min_yr=2024)
        stress["5m_Crecy_Lim050_20m"][ck] = run_tactic(b5, "allowed_lr_hmm", lim=0.50, ttl=10, hold=20, fixed_cost=True, cost_usd=c_usd, min_yr=2024)
        stress["15m_Market_45m"][ck] = run_tactic(b15, "allowed_lr_hmm", lim=0.0, hold=45, fixed_cost=True, cost_usd=c_usd, min_yr=2024)
        stress["15m_Crecy_Lim025_20m"][ck] = run_tactic(b15, "allowed_lr_hmm", lim=0.25, ttl=10, hold=20, fixed_cost=True, cost_usd=c_usd, min_yr=2024)
        print(
            f"  RT={ck:3s} | 5mMkt ${stress['5m_Market_20m'][ck]['pnl_usd_001']:+7.2f} (PF {stress['5m_Market_20m'][ck]['pf']:.3f}) "
            f"| 5mL25 ${stress['5m_Crecy_Lim025_20m'][ck]['pnl_usd_001']:+7.2f} (PF {stress['5m_Crecy_Lim025_20m'][ck]['pf']:.3f}) "
            f"| 5mL50 ${stress['5m_Crecy_Lim050_20m'][ck]['pnl_usd_001']:+7.2f} (PF {stress['5m_Crecy_Lim050_20m'][ck]['pf']:.3f}) "
            f"| 15mM45 ${stress['15m_Market_45m'][ck]['pnl_usd_001']:+7.2f} (PF {stress['15m_Market_45m'][ck]['pf']:.3f}) "
            f"| 15mL25 ${stress['15m_Crecy_Lim025_20m'][ck]['pnl_usd_001']:+7.2f} (PF {stress['15m_Crecy_Lim025_20m'][ck]['pf']:.3f})"
        )

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "best_5m_entry_pre2026": best_e_name,
        "tactics_5m": t5,
        "tactics_15m": t15,
        "cost_stress_2024_2026": stress,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[DONE] Saved Stage 3 report to {OUT_JSON} ({report['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
