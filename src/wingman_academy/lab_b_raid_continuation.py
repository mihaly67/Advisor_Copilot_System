#!/usr/bin/env python3
"""
lab_b_raid_continuation.py — LAB-B: True "Raid / Pyramiding" Momentum Continuation Discovery.

Empirically answers on 4 blind years (2023-2026) + 167M real IC Markets ticks ($5 spread):
  - When BTC moves +$100 (+$1.00 at 0.01 lot) inside a 5m impulse, what % ACTUALLY continues
    to +$350 (+$250 further) BEFORE pulling back -$100?
  - Can a strictly causal LightGBM / LogReg Raid Classifier separate real raids from fakeouts?
  - Head-to-head real IC Markets 1s tick test (pre-2026 frozen model):
      1. Always_Bank (close +$1.00 immediately)
      2. Always_Pyramid (blindly add Unit #2 at +$1.00 with rear-guard BE stop)
      3. Smart_Raid_Pyramid (bank +$1.00 when p_raid < thr, pyramid ONLY when p_raid >= thr!)
"""
from __future__ import annotations

import json
import math
import os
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
from numba import njit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v8_rl.alpha_lab.stage3_guerrilla_scalp_audit import load_m1_arrays
from btc_v9_guerrilla.features import resample_1s_to_5m_bars
from wingman_academy import (
    BAR_SEC,
    CACHE_APR_OCT_NPZ,
    CACHE_NOV_EXAM_NPZ,
    EMBARGO_SEC,
    LOT_SIZE,
    MODELS_DIR,
    WF_YEARS,
)
from wingman_academy.academy_final_exam_ticks import (
    load_1s_npz,
    merge_1s,
    normalize_spread_to_today,
)
from wingman_academy.data_5m_1m import (
    build_price_features_causal,
    compute_atr_array,
    filter_hmm_7col,
    fit_hmm_5m_train_only,
    load_5m_and_1m,
    make_cutoff_split,
    make_expanding_splits,
)
from wingman_academy.smc_short_horizon import build_causal_smc_features

IMPULSE_PTS = 100.0     # Trigger: 5m directional move >= $100 ($1.00 at 0.01 lot)
CONT_TARGET_PTS = 250.0 # Label y_raid=1: continues +$250 further (total +$350)
CONT_STOP_PTS = 100.0   # BEFORE pulling back -$100 (SL strictly before TP!)
MAX_CONT_MIN = 30       # Within 30 min after trigger bar close


# ---------------------------------------------------------------------------
# Strictly Causal Raid Continuation Feature Builder (exported for unit tests!)
# ---------------------------------------------------------------------------
def build_raid_features_causal(
    df_5m: pd.DataFrame,
    price_feat: pd.DataFrame,
    smc_feat: pd.DataFrame,
    hmm_arr: np.ndarray,
    sides: np.ndarray,
) -> pd.DataFrame:
    """
    Build strictly causal features oriented by impulse `sides` (+1 up, -1 down).
    Every column at bar `i` depends ONLY on bars `<= i` (causality == 0.0!).
    """
    sd = np.asarray(sides, dtype=np.float64)
    o = df_5m["open"].to_numpy(dtype=np.float64)
    h = df_5m["high"].to_numpy(dtype=np.float64)
    l = df_5m["low"].to_numpy(dtype=np.float64)
    c = df_5m["close"].to_numpy(dtype=np.float64)
    atr = compute_atr_array(df_5m)
    rng = np.maximum(h - l, 1e-6)

    # Directed efficiency ratios (5, 10, 20)
    sc = pd.Series(c, dtype=np.float64)
    abs_dc = sc.diff().abs().fillna(0.0)
    net5 = (sc - sc.shift(5)).abs().fillna(0.0)
    er5 = (net5 / abs_dc.rolling(5, min_periods=5).sum().replace(0.0, np.nan)).fillna(0.0).clip(0.0, 1.0).to_numpy()

    # Breakout freshness: distance past prior 20-bar high/low in ATR
    hi20_prev = pd.Series(h).rolling(20, min_periods=20).max().shift(1).to_numpy()
    lo20_prev = pd.Series(l).rolling(20, min_periods=20).min().shift(1).to_numpy()
    bo_dist = np.where(sd > 0, (c - hi20_prev) / atr, (lo20_prev - c) / atr)
    bo_dist = np.clip(np.nan_to_num(bo_dist, nan=0.0), -10.0, 10.0)
    is_fresh_bo = (bo_dist > 0.0).astype(np.float64)

    # Conviction wick & body in impulse direction
    fav_wick_opp = np.where(sd > 0, (h - np.maximum(o, c)) / rng, (np.minimum(o, c) - l) / rng)
    dir_body = np.clip(sd * (c - o) / rng, -1.0, 1.0)
    bar_size_atr = np.clip((h - l) / np.maximum(atr, 1e-6), 0.0, 10.0)

    # Clear air ahead: distance to opposing SMC zone & PDH/PDL (higher = more room to run!)
    d_opp_5m = np.where(sd > 0, smc_feat["s5k3_dist_bear_zone_atr"].to_numpy(), smc_feat["s5k3_dist_bull_zone_atr"].to_numpy())
    d_opp_15m = np.where(sd > 0, smc_feat["m15_dist_bear_zone_atr"].to_numpy(), smc_feat["m15_dist_bull_zone_atr"].to_numpy())
    d_opp_1h = np.where(sd > 0, smc_feat["l1h_dist_bear_zone_atr"].to_numpy(), smc_feat["l1h_dist_bull_zone_atr"].to_numpy())
    d_opp_pd = np.where(sd > 0, smc_feat["lvl_dist_pdh_atr"].to_numpy(), smc_feat["lvl_dist_pdl_atr"].to_numpy())

    out = pd.DataFrame({
        "dir_ret_1_atr": sd * price_feat["ret_1_atr"].to_numpy(),
        "dir_ret_3_atr": sd * price_feat["ret_3_atr"].to_numpy(),
        "dir_ret_6_atr": sd * price_feat["ret_6_atr"].to_numpy(),
        "dir_ret_12_atr": sd * price_feat["ret_12_atr"].to_numpy(),
        "dir_ema_trend": sd * price_feat["ema_trend_atr"].to_numpy(),
        "dir_dist_ema20": sd * price_feat["dist_ema20_atr"].to_numpy(),
        "dir_body": dir_body,
        "opp_wick_ratio": fav_wick_opp,
        "bar_size_atr": bar_size_atr,
        "er_5": er5,
        "er_10": price_feat["er_10"].to_numpy(),
        "er_20": price_feat["er_20"].to_numpy(),
        "vol_ratio_10_50": price_feat["vol_ratio_10_50"].to_numpy(),
        "atr_pct": price_feat["atr_pct"].to_numpy(),
        "gk_vol_20": price_feat["gk_vol_20"].to_numpy(),
        "bo_dist_20_atr": bo_dist,
        "is_fresh_bo": is_fresh_bo,
        "dir_smc_bias_5m": sd * smc_feat["s5k3_smc_bias"].to_numpy(),
        "dir_smc_bias_15m": sd * smc_feat["m15_smc_bias"].to_numpy(),
        "dir_smc_bias_1h": sd * smc_feat["l1h_smc_bias"].to_numpy(),
        "dir_bos_5m": sd * smc_feat["s5k3_bos_dir"].to_numpy(),
        "dir_bos_15m": sd * smc_feat["m15_bos_dir"].to_numpy(),
        "clear_air_5m": np.clip(d_opp_5m, 0.0, 10.0),
        "clear_air_15m": np.clip(d_opp_15m, 0.0, 10.0),
        "clear_air_1h": np.clip(d_opp_1h, 0.0, 10.0),
        "clear_air_pd": np.clip(d_opp_pd, -5.0, 10.0),
        "hmm_p_shock": hmm_arr[:, 0],
        "hmm_entropy": hmm_arr[:, 1],
        "hmm_kl": hmm_arr[:, 2],
        "hmm_dq_speed": hmm_arr[:, 3],
        "hour_sin": price_feat["hour_sin"].to_numpy(),
        "hour_cos": price_feat["hour_cos"].to_numpy(),
        "dow_sin": price_feat["dow_sin"].to_numpy(),
        "dow_cos": price_feat["dow_cos"].to_numpy(),
    }, index=df_5m.index)
    return out


@njit(cache=False)
def _label_raid_1m(
    m1_ts: np.ndarray,
    m1_h: np.ndarray,
    m1_l: np.ndarray,
    m1_c: np.ndarray,
    bar_ts: np.ndarray,
    bar_c: np.ndarray,
    sides: np.ndarray,
    tp_pts: float,
    sl_pts: float,
    max_min: int,
):
    n = len(bar_ts)
    n_m1 = len(m1_ts)
    y = np.zeros(n, dtype=np.int8)
    valid = np.zeros(n, dtype=np.int8)
    pnl_pts = np.zeros(n, dtype=np.float64)

    for i in range(n):
        sd = sides[i]
        if sd == 0:
            continue
        c_ts = bar_ts[i] + 300
        k0 = np.searchsorted(m1_ts, c_ts)
        if k0 >= n_m1 or m1_ts[k0] != c_ts:
            continue
        k_end = min(n_m1, k0 + max_min)
        if k_end - k0 < 5:
            continue
        ent = bar_c[i]
        res = 0
        out_p = 0.0
        for k in range(k0, k_end):
            if k > k0 and (m1_ts[k] - m1_ts[k - 1] > 180):
                out_p = (m1_c[k - 1] - ent) * sd
                break
            fav = (m1_h[k] - ent) * sd if sd == 1 else (ent - m1_l[k])
            adv = (m1_l[k] - ent) * sd if sd == 1 else (ent - m1_h[k])
            # SL strictly BEFORE TP!
            if adv <= -sl_pts:
                res = 0
                out_p = -sl_pts
                break
            if fav >= tp_pts:
                res = 1
                out_p = tp_pts
                break
            out_p = (m1_c[k] - ent) * sd
        y[i] = res
        pnl_pts[i] = out_p
        valid[i] = 1
    return y, valid, pnl_pts


# ---------------------------------------------------------------------------
# Head-to-Head Real IC Markets 1s Tick Pyramid Simulation
# ---------------------------------------------------------------------------
def sim_raid_on_ic_1s(
    s1: Dict[str, np.ndarray],
    ev_close_ts: np.ndarray,
    ev_side: np.ndarray,
    ev_p_raid: np.ndarray,
    p_thr: float,
    mode: str,   # "always_bank", "always_pyramid", "smart_raid"
) -> Dict[str, Any]:
    """
    Once a 5m impulse triggers (+$100 already moved in `side` direction!), compare:
      - always_bank: close immediately (+$1.00 bank simulation relative to impulse start)
      - always_pyramid: add Unit #2 at market (+$1.00 profit already locked in Unit #1 conceptually),
                        protect with rear-guard BE-$0.15 stop (SL -$1.00 on U2), target +$2.50 further!
      - smart_raid: bank immediately when p_raid < p_thr, pyramid ONLY when p_raid >= p_thr!
    Reports INCREMENTAL USD PnL vs Always_Bank (= $0.00 baseline!) so comparison is 100% honest!
    """
    s1_ts = s1["ts"]
    bl, al = s1["bid_last"], s1["ask_last"]
    bn, bx, an, ax = s1["bid_min"], s1["bid_max"], s1["ask_min"], s1["ask_max"]
    n_s1 = len(s1_ts)

    idx_arr = np.searchsorted(s1_ts, ev_close_ts, side="right")
    inc_pnls = []
    next_free = -1
    n_pyramids = 0
    for e in range(len(ev_side)):
        sd = int(ev_side[e])
        if sd == 0:
            continue
        i0 = int(idx_arr[e])
        if i0 >= n_s1 or s1_ts[i0] < next_free or (s1_ts[i0] - ev_close_ts[e] > 60):
            continue
        if al[i0] - bl[i0] > 12.0:
            continue
        do_pyr = (mode == "always_pyramid") or (mode == "smart_raid" and ev_p_raid[e] >= p_thr)
        if not do_pyr:
            inc_pnls.append(0.0)
            continue

        # Pyramid incremental leg: adding Unit #2 at i0 with stop at -$100 (-$1.00) and TP at +$250 (+$2.50)
        # (Also if hits +$150, trail stop up to +$50 to lock house money; Unit #1 stays riding!)
        n_pyramids += 1
        t0 = int(s1_ts[i0])
        ent = al[i0] if sd == 1 else bl[i0]
        stop_u = -1.00
        peak_u = 0.0
        pnl = 0.0
        ex_t = t0
        k = i0 + 1
        while k < n_s1 and (s1_ts[k] - t0) <= MAX_CONT_MIN * 60:
            if s1_ts[k] - s1_ts[k - 1] > 60:
                px = bl[k - 1] if sd == 1 else al[k - 1]
                pnl = (px - ent) * sd * LOT_SIZE
                ex_t = int(s1_ts[k - 1])
                break
            adv_u = ((bn[k] - ent) if sd == 1 else (ent - ax[k])) * LOT_SIZE
            fav_u = ((bx[k] - ent) if sd == 1 else (ent - an[k])) * LOT_SIZE
            cls_u = ((bl[k] - ent) if sd == 1 else (ent - al[k])) * LOT_SIZE
            if adv_u <= stop_u:
                pnl = stop_u
                ex_t = int(s1_ts[k])
                break
            if fav_u >= 2.50:
                pnl = 2.50
                ex_t = int(s1_ts[k])
                break
            if fav_u > peak_u:
                peak_u = fav_u
            if peak_u >= 1.50 and stop_u < 0.40:
                stop_u = 0.40
            pnl = cls_u
            ex_t = int(s1_ts[k])
            k += 1
        inc_pnls.append(pnl)
        next_free = ex_t

    a = np.array([x for x in inc_pnls if x != 0.0], dtype=np.float64)
    if len(a) == 0:
        return {"n_pyramids": 0, "wr": 0.0, "pf": 0.0, "incremental_usd": 0.0, "avg_usd": 0.0}
    gp = float(a[a > 0].sum())
    gl = float(np.abs(a[a <= 0].sum()))
    return {
        "n_pyramids": int(len(a)),
        "wr": round(float(np.mean(a > 0) * 100.0), 2),
        "pf": round(gp / max(gl, 1e-9), 3),
        "incremental_usd": round(float(a.sum()), 2),
        "avg_usd": round(float(a.mean()), 4),
    }


def run_lab_b() -> Dict[str, Any]:
    t0 = time.time()
    print("=== LAB-B: True Raid / Pyramiding Continuation Discovery ===", flush=True)
    df_5m, (m1_ts, m1_o, m1_h, m1_l, m1_c) = load_5m_and_1m()
    ts_5m = df_5m["ts"].to_numpy(dtype=np.int64)
    o_5m = df_5m["open"].to_numpy(dtype=np.float64)
    c_5m = df_5m["close"].to_numpy(dtype=np.float64)

    # Trigger: any 5m impulse bar moving >= $100 close-open
    move_5m = c_5m - o_5m
    sides = np.where(move_5m >= IMPULSE_PTS, 1, np.where(move_5m <= -IMPULSE_PTS, -1, 0)).astype(np.int8)
    print(f"[IMPULSES] >= ${IMPULSE_PTS:.0f} 5m bars: {int((sides!=0).sum()):,} ({(sides!=0).mean()*100:.1f}%)", flush=True)

    y_raid, valid, pnl_pts = _label_raid_1m(m1_ts, m1_h, m1_l, m1_c, ts_5m, c_5m, sides, CONT_TARGET_PTS, CONT_STOP_PTS, MAX_CONT_MIN)
    label_end_ts = ts_5m + BAR_SEC + MAX_CONT_MIN * 60
    p_feat = build_price_features_causal(df_5m)
    s_feat, _, _ = build_causal_smc_features(df_5m)
    eligible = (np.arange(len(df_5m)) >= 60) & (sides != 0) & (valid == 1)

    yr_res = {}
    for yr in WF_YEARS:
        sp = make_expanding_splits(ts_5m, label_end_ts, yr, EMBARGO_SEC, fit_frac=0.85)
        hmm = fit_hmm_5m_train_only(p_feat, ts_5m, sp["fit_end_ts"])
        hmm_arr = filter_hmm_7col(hmm, p_feat)
        X_df = build_raid_features_causal(df_5m, p_feat, s_feat, hmm_arr, sides)
        X = np.nan_to_num(X_df.to_numpy(dtype=np.float64), nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)

        fi = np.flatnonzero(sp["fit_mask"] & eligible)
        vi = np.flatnonzero(sp["val_mask"] & eligible)
        ti = np.flatnonzero(sp["test_mask"] & eligible)
        clf = lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=200,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_alpha=2.0, reg_lambda=10.0,
            random_state=42 + yr, n_jobs=2, verbose=-1,
        )
        clf.fit(X[fi], y_raid[fi], eval_set=[(X[vi], y_raid[vi])], callbacks=[lgb.early_stopping(30, verbose=False)])
        pv = clf.predict_proba(X[vi])[:, 1]
        pt = clf.predict_proba(X[ti])[:, 1]
        yt = y_raid[ti]
        base_rate = float(yt.mean() * 100.0)
        auc = float(roc_auc_score(yt, pt))
        thr80 = float(np.quantile(pv, 0.80))
        thr90 = float(np.quantile(pv, 0.90))
        m20 = pt >= thr80
        m10 = pt >= thr90
        yr_res[str(yr)] = {
            "n_test": int(len(ti)),
            "base_rate_pct": round(base_rate, 2),
            "auc": round(auc, 4),
            "top20_prec_pct": round(float(yt[m20].mean() * 100.0), 2) if m20.sum() else 0.0,
            "top20_n": int(m20.sum()),
            "top20_avg_pts": round(float(pnl_pts[ti][m20].mean()), 2) if m20.sum() else 0.0,
            "top10_prec_pct": round(float(yt[m10].mean() * 100.0), 2) if m10.sum() else 0.0,
            "top10_n": int(m10.sum()),
            "top10_avg_pts": round(float(pnl_pts[ti][m10].mean()), 2) if m10.sum() else 0.0,
            "thr80": round(thr80, 4),
            "thr90": round(thr90, 4),
        }
        print(
            f"  [WF {yr}] n={len(ti):5d} base_raid={base_rate:4.1f}% AUC={auc:.3f} | "
            f"top20={yr_res[str(yr)]['top20_prec_pct']:4.1f}%({yr_res[str(yr)]['top20_avg_pts']:+.1f} pts) | "
            f"top10={yr_res[str(yr)]['top10_prec_pct']:4.1f}%({yr_res[str(yr)]['top10_avg_pts']:+.1f} pts)",
            flush=True,
        )

    # Fit strictly PRE-2026 model for 167M real IC Markets ticks head-to-head!
    cut26 = int(pd.Timestamp("2026-01-01T00:00:00Z").timestamp()) - EMBARGO_SEC
    sp26 = make_cutoff_split(ts_5m, label_end_ts, cut26 + EMBARGO_SEC, cut26 + 86400 * 400, EMBARGO_SEC, fit_frac=0.85)
    hmm26 = fit_hmm_5m_train_only(p_feat, ts_5m, sp26["fit_end_ts"])
    hmm26_arr = filter_hmm_7col(hmm26, p_feat)
    X26_df = build_raid_features_causal(df_5m, p_feat, s_feat, hmm26_arr, sides)
    X26 = np.nan_to_num(X26_df.to_numpy(dtype=np.float64), nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)
    fi26 = np.flatnonzero(sp26["fit_mask"] & eligible)
    vi26 = np.flatnonzero(sp26["val_mask"] & eligible)
    clf26 = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=200,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_alpha=2.0, reg_lambda=10.0,
        random_state=42, n_jobs=2, verbose=-1,
    )
    clf26.fit(X26[fi26], y_raid[fi26], eval_set=[(X26[vi26], y_raid[vi26])], callbacks=[lgb.early_stopping(30, verbose=False)])
    thr_smart = float(np.quantile(clf26.predict_proba(X26[vi26])[:, 1], 0.85))
    imps = sorted(zip(X26_df.columns, clf26.feature_importances_.tolist()), key=lambda kv: -kv[1])[:10]

    # Score real IC Markets 1s ticks (7.5m Apr-Nov, $5 spread)
    apr_1s, _ = load_1s_npz(CACHE_APR_OCT_NPZ)
    nov_1s, _ = load_1s_npz(CACHE_NOV_EXAM_NPZ)
    full_1s = merge_1s([apr_1s, nov_1s])
    f5 = normalize_spread_to_today(full_1s, 5.0)
    b5 = resample_1s_to_5m_bars(full_1s["ts"].astype(np.float64), 0.5 * (full_1s["bid_last"] + full_1s["ask_last"]), bar_sec=BAR_SEC, drop_incomplete_last=True)
    ic_mv = b5["close"].to_numpy() - b5["open"].to_numpy()
    ic_sd = np.where(ic_mv >= IMPULSE_PTS, 1, np.where(ic_mv <= -IMPULSE_PTS, -1, 0)).astype(np.int8)
    ic_pf = build_price_features_causal(b5)
    ic_sf, _, _ = build_causal_smc_features(b5)
    ic_hm = filter_hmm_7col(hmm26, ic_pf)
    ic_X = np.nan_to_num(build_raid_features_causal(b5, ic_pf, ic_sf, ic_hm, ic_sd).to_numpy(dtype=np.float64), nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)
    ic_p = clf26.predict_proba(ic_X)[:, 1]
    ic_c_ts = b5["ts"].to_numpy(dtype=np.int64) + BAR_SEC - 1

    ic_res = {
        "always_pyramid": sim_raid_on_ic_1s(f5, ic_c_ts, ic_sd, ic_p, thr_smart, "always_pyramid"),
        "smart_raid_top15": sim_raid_on_ic_1s(f5, ic_c_ts, ic_sd, ic_p, thr_smart, "smart_raid"),
        "smart_raid_top5": sim_raid_on_ic_1s(f5, ic_c_ts, ic_sd, ic_p, float(np.quantile(clf26.predict_proba(X26[vi26])[:, 1], 0.95)), "smart_raid"),
    }
    print("\n=== IC MARKETS 7.5M ($5 SPREAD) PYRAMID INCREMENTAL LEG vs ALWAYS_BANK ($0) ===", flush=True)
    for k, v in ic_res.items():
        print(f"  {k:20s}: n={v['n_pyramids']:4d} WR={v['wr']:4.1f}% PF={v['pf']:.3f} inc_usd=${v['incremental_usd']:+7.2f} avg=${v['avg_usd']:+.4f}", flush=True)

    go_pass = bool(ic_res["smart_raid_top15"]["pf"] >= 1.10 or ic_res["smart_raid_top5"]["pf"] >= 1.10)
    report = {
        "lab": "LAB-B",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "params": {"impulse_pts": IMPULSE_PTS, "cont_target_pts": CONT_TARGET_PTS, "cont_stop_pts": CONT_STOP_PTS, "max_min": MAX_CONT_MIN},
        "wf_years": yr_res,
        "top_features_pre26": imps,
        "ic_markets_7_5m_spd5": ic_res,
        "go_gate_pass": go_pass,
        "verdict": "GO" if go_pass else "KUKA",
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(MODELS_DIR / "lab_b_raid_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"=== LAB-B DONE in {report['elapsed_sec']}s | VERDICT={report['verdict']} ===", flush=True)
    return report


if __name__ == "__main__":
    run_lab_b()
