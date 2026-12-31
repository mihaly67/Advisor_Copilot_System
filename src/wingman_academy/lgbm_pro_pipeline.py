#!/usr/bin/env python3
"""
lgbm_pro_pipeline.py — LGBM-PRO End-to-End Causal Pipeline (Stages 1–4).

Builds, audits, prunes, tunes (strictly on VAL), calibrates (Platt), and freezes
two strictly zero-leakage LightGBM bundles for BTCUSD short-horizon guidance:
  1. `lgbm_pro_pre2026.pkl`     (strictly ts < 2025-12-28; for blind Apr–Oct 2026 tick exam)
  2. `lgbm_pro_pre_nov2026.pkl` (strictly ts <= 2026-10-27; for blind Nov 2026 tick exam,
                                 Dec $48k live week, and live Radar if GO gate passes)

Each bundle packs:
  - `TS_SHORT` (Trend-Scanning 2..6m) & `TS_MED` (Trend-Scanning 4..15m), |t|-weighted
  - `FH_LGB` native-1m binary classifiers (+1m, +2m, +3m, +5m, +7m, +10m) + Platt calibration
  - `MFE_5m` & `MFE_10m` Huber regressors (log1p(mfe / atr_5m))
  - Frozen `CausalForwardHMMv2` payload & `hmm_p90` shock threshold
  - `val_confs_20`, `val_confs_10`, `q_mfe_run`, `blend_weight_ts`, `selected_cols`
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import lightgbm as lgb
import numpy as np
import pandas as pd
from numba import njit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v8_rl.alpha_lab.stage1_timeframe_physics import compute_atr14
from btc_v8_rl.alpha_lab.stage3_guerrilla_scalp_audit import load_m1_arrays
from btc_v8_rl.hmm_v2 import CausalForwardHMMv2
from wingman_academy.data_5m_1m import (
    build_price_features_causal,
    filter_hmm_7col,
    fit_hmm_5m_train_only,
)
from wingman_academy.lab_m_horizon_3class_tournament import (
    BASE_FEAT_NAMES,
    HMM_FEAT_NAMES,
    _resample_m1_to_5m,
    build_causal_1m_features,
)
from wingman_academy.lab_n_lgbm_trend_scan_meta_exam import (
    compute_trend_scanning_labels_nb,
)
from wingman_academy.smc_short_horizon import build_causal_smc_features

MODELS_DIR = Path("/data/LGBM_copilot/models/wingman_academy")
PRE2026_BUNDLE = MODELS_DIR / "lgbm_pro_pre2026.pkl"
PRENOV_BUNDLE = MODELS_DIR / "lgbm_pro_pre_nov2026.pkl"
TRAIN_REPORT_JSON = MODELS_DIR / "lgbm_pro_train_report.json"

HORIZONS_PRO: Tuple[int, ...] = (1, 2, 3, 5, 7, 10)
MFE_HORIZONS_PRO: Tuple[int, ...] = (5, 10)

# Strictly chronological split boundaries with 3-day embargoes
PRE26_FIT_END_TS = int(datetime(2025, 7, 1, 0, 0, tzinfo=timezone.utc).timestamp())
PRE26_VAL_START_TS = int(datetime(2025, 7, 4, 0, 0, tzinfo=timezone.utc).timestamp())
PRE26_VAL_END_TS = int(datetime(2025, 12, 28, 0, 0, tzinfo=timezone.utc).timestamp())

PRENOV_FIT_END_TS = int(datetime(2026, 5, 1, 0, 0, tzinfo=timezone.utc).timestamp())
PRENOV_VAL_START_TS = int(datetime(2026, 5, 4, 0, 0, tzinfo=timezone.utc).timestamp())
PRENOV_VAL_END_TS = int(datetime(2026, 10, 27, 0, 0, tzinfo=timezone.utc).timestamp())

EXTRA_1M_FEAT_NAMES: Tuple[str, ...] = (
    "ret_5m_z60",
    "atr_z60",
    "wick_asym_3m",
    "vol_burst_1m_15m",
)

SMC_17_FEAT_NAMES: Tuple[str, ...] = (
    "s5k3_dist_bull_zone_atr",
    "s5k3_dist_bear_zone_atr",
    "s5k3_in_bull_zone",
    "s5k3_in_bear_zone",
    "s5k3_zone_touch_rej_bull",
    "s5k3_zone_touch_rej_bear",
    "s5k3_sweep_reclaim_bull",
    "s5k3_sweep_reclaim_bear",
    "s5k3_bos_dir",
    "s5k3_choch_dir",
    "s5k3_smc_bias",
    "m15_smc_bias",
    "l1h_smc_bias",
    "lvl_dist_pdh_atr",
    "lvl_dist_pdl_atr",
    "lvl_dist_asia_h_atr",
    "lvl_dist_asia_l_atr",
)

LGBM_PRO_FEAT_NAMES: Tuple[str, ...] = (
    BASE_FEAT_NAMES + HMM_FEAT_NAMES + EXTRA_1M_FEAT_NAMES + SMC_17_FEAT_NAMES
)
assert len(LGBM_PRO_FEAT_NAMES) == 66, f"Expected 66 features, got {len(LGBM_PRO_FEAT_NAMES)}"

HPO_PRESETS: Dict[str, Dict[str, Any]] = {
    "P1_CONSERVATIVE": {
        "num_leaves": 15,
        "min_child_samples": 400,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "colsample_bytree": 0.70,
        "subsample": 0.80,
        "learning_rate": 0.04,
        "n_estimators": 350,
    },
    "P2_BALANCED": {
        "num_leaves": 31,
        "min_child_samples": 250,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
        "colsample_bytree": 0.75,
        "subsample": 0.80,
        "learning_rate": 0.04,
        "n_estimators": 350,
    },
    "P3_SHALLOW_STRONG": {
        "num_leaves": 23,
        "min_child_samples": 500,
        "reg_alpha": 2.0,
        "reg_lambda": 10.0,
        "colsample_bytree": 0.65,
        "subsample": 0.80,
        "learning_rate": 0.03,
        "n_estimators": 400,
    },
}


# ---------------------------------------------------------------------------
# Stage 1: Data Cleaning & Audit (Strictly Causal)
# ---------------------------------------------------------------------------
@njit(cache=False)
def _causal_bad_bar_masks_nb(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal ATR14, spike-bar mask, and >=5-bar dead-feed flat mask."""
    n = len(c)
    atr14 = np.zeros(n, dtype=np.float64)
    spike = np.zeros(n, dtype=np.bool_)
    dead = np.zeros(n, dtype=np.bool_)
    if n == 0:
        return atr14, spike, dead

    tr_buf = np.zeros(n, dtype=np.float64)
    s_tr = 0.0
    flat_run = 0

    for t in range(n):
        oi = o[t]
        hi = h[t]
        li = l[t]
        ci = c[t]
        rng = hi - li
        if t == 0:
            tr = rng
            prev_atr = max(rng, 1e-6)
        else:
            pc = c[t - 1]
            tr = max(rng, max(abs(hi - pc), abs(li - pc)))
            prev_atr = max(atr14[t - 1], 1e-6)

        # Detect spike strictly against PRIOR causal ATR14 (so bar t cannot hide itself)
        if t >= 14:
            if (rng > 8.0 * prev_atr and abs(ci - oi) < 0.25 * rng) or (
                abs(ci - c[t - 1]) > 10.0 * prev_atr
            ):
                spike[t] = True

        # Detect dead-feed flat blocks (>= 5 consecutive zero-range identical OHLC bars)
        if rng == 0.0 and oi == ci and hi == ci:
            flat_run += 1
        else:
            flat_run = 0
        if flat_run >= 5:
            dead[t] = True

        tr_buf[t] = tr
        s_tr += tr
        if t >= 14:
            s_tr -= tr_buf[t - 14]
        cnt = 14.0 if t >= 14 else float(t + 1)
        atr14[t] = max(s_tr / cnt, 1e-6)

    return atr14, spike, dead


def clean_m1_ohlc_causal(
    ts: np.ndarray,
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Stage 1 causal cleaner for 1m OHLC arrays.
    Sorts, deduplicates timestamps (keep='last'), drops invalid/corrupted OHLC,
    and flags bad spike bars and dead-feed flat blocks strictly causally.
    """
    ts_a = np.asarray(ts, dtype=np.int64)
    o_a = np.asarray(o, dtype=np.float64)
    h_a = np.asarray(h, dtype=np.float64)
    l_a = np.asarray(l, dtype=np.float64)
    c_a = np.asarray(c, dtype=np.float64)
    n_in = len(ts_a)
    if n_in == 0:
        empty_b = np.zeros(0, dtype=np.bool_)
        return ts_a, o_a, h_a, l_a, c_a, empty_b, {
            "n_in": 0, "n_out": 0, "n_dups": 0, "n_bad_ohlc": 0,
            "n_spike_bars": 0, "n_dead_feed": 0, "n_gap_breaks": 0,
        }

    # Sort stably and keep last on duplicate timestamps
    order = np.argsort(ts_a, kind="mergesort")
    ts_s, o_s, h_s, l_s, c_s = ts_a[order], o_a[order], h_a[order], l_a[order], c_a[order]
    keep_last = np.ones(n_in, dtype=np.bool_)
    if n_in > 1:
        keep_last[:-1] = ts_s[:-1] != ts_s[1:]
    n_dups = int(n_in - keep_last.sum())
    ts_d, o_d, h_d, l_d, c_d = ts_s[keep_last], o_s[keep_last], h_s[keep_last], l_s[keep_last], c_s[keep_last]

    # Strict OHLC validity
    finite = np.isfinite(o_d) & np.isfinite(h_d) & np.isfinite(l_d) & np.isfinite(c_d) & (ts_d > 0)
    pos = (o_d > 0.0) & (h_d > 0.0) & (l_d > 0.0) & (c_d > 0.0)
    ohlc_ok = (
        (h_d >= l_d)
        & (h_d >= np.maximum(o_d, c_d) - 1e-9)
        & (l_d <= np.minimum(o_d, c_d) + 1e-9)
    )
    valid = finite & pos & ohlc_ok
    n_bad_ohlc = int(len(ts_d) - valid.sum())
    cts = np.ascontiguousarray(ts_d[valid], dtype=np.int64)
    co = np.ascontiguousarray(o_d[valid], dtype=np.float64)
    ch = np.ascontiguousarray(h_d[valid], dtype=np.float64)
    cl = np.ascontiguousarray(l_d[valid], dtype=np.float64)
    cc = np.ascontiguousarray(c_d[valid], dtype=np.float64)

    _, spike_mask, dead_mask = _causal_bad_bar_masks_nb(co, ch, cl, cc)
    bad_target_mask = spike_mask | dead_mask
    n_gap_breaks = int(np.sum(np.diff(cts) != 60)) if len(cts) > 1 else 0

    audit = {
        "n_in": int(n_in),
        "n_out": int(len(cts)),
        "n_dups": n_dups,
        "n_bad_ohlc": n_bad_ohlc,
        "n_spike_bars": int(spike_mask.sum()),
        "n_dead_feed": int(dead_mask.sum()),
        "n_bad_target_total": int(bad_target_mask.sum()),
        "n_gap_breaks": n_gap_breaks,
        "date_start_utc": datetime.fromtimestamp(int(cts[0]), tz=timezone.utc).isoformat() if len(cts) else "",
        "date_end_utc": datetime.fromtimestamp(int(cts[-1]), tz=timezone.utc).isoformat() if len(cts) else "",
    }
    return cts, co, ch, cl, cc, bad_target_mask, audit


def audit_1s_tick_cache(s1: Dict[str, np.ndarray]) -> Dict[str, Any]:
    ts = s1["ts"]
    bl = s1["bid_last"]
    al = s1["ask_last"]
    nt = s1["n_ticks"]
    n = len(ts)
    if n == 0:
        return {"n_1s_bars": 0, "n_total_ticks": 0}
    spd = al - bl
    inv = int(np.sum(spd < 0.0))
    zero_px = int(np.sum((bl <= 0.0) | (al <= 0.0) | (~np.isfinite(bl)) | (~np.isfinite(al))))
    gaps = int(np.sum(np.diff(ts) > 60)) if n > 1 else 0
    return {
        "n_1s_bars": int(n),
        "n_total_ticks": int(np.sum(nt.astype(np.int64))),
        "n_inverted_spread": inv,
        "n_zero_px": zero_px,
        "n_gaps_gt_60s": gaps,
        "median_spread_usd": round(float(np.median(spd)), 3),
        "p95_spread_usd": round(float(np.percentile(spd, 95)), 3),
        "date_start_utc": datetime.fromtimestamp(int(ts[0]), tz=timezone.utc).isoformat(),
        "date_end_utc": datetime.fromtimestamp(int(ts[-1]), tz=timezone.utc).isoformat(),
    }


# ---------------------------------------------------------------------------
# Stage 2: Scale-Independent Causal Feature Engine (66 features)
# ---------------------------------------------------------------------------
@njit(cache=False)
def _build_extra_4_1m_features_nb(
    m1_o: np.ndarray,
    m1_h: np.ndarray,
    m1_l: np.ndarray,
    m1_c: np.ndarray,
    atr1: np.ndarray,
    ret_5m_col: np.ndarray,
) -> np.ndarray:
    """Strictly causal 4 scale-independent 1m features (0..t only)."""
    n = len(m1_c)
    out = np.zeros((n, 4), dtype=np.float32)

    s_r5 = 0.0
    s_r5_2 = 0.0
    s_at = 0.0
    s_at_2 = 0.0
    wa_buf = np.zeros(n, dtype=np.float64)
    rng_buf = np.zeros(n, dtype=np.float64)
    s_wa3 = 0.0
    s_rng15 = 0.0

    for t in range(n):
        r5 = float(ret_5m_col[t])
        at = float(atr1[t])
        s_r5 += r5
        s_r5_2 += r5 * r5
        s_at += at
        s_at_2 += at * at
        if t >= 60:
            pr5 = float(ret_5m_col[t - 60])
            pat = float(atr1[t - 60])
            s_r5 -= pr5
            s_r5_2 -= pr5 * pr5
            s_at -= pat
            s_at_2 -= pat * pat
        cnt60 = 60.0 if t >= 60 else float(t + 1)
        m_r5 = s_r5 / cnt60
        v_r5 = max(0.0, s_r5_2 / cnt60 - m_r5 * m_r5)
        z_r5 = (r5 - m_r5) / math.sqrt(v_r5 + 1e-8)
        if z_r5 > 6.0:
            z_r5 = 6.0
        elif z_r5 < -6.0:
            z_r5 = -6.0

        m_at = s_at / cnt60
        v_at = max(0.0, s_at_2 / cnt60 - m_at * m_at)
        z_at = (at - m_at) / math.sqrt(v_at + 1e-8)
        if z_at > 6.0:
            z_at = 6.0
        elif z_at < -6.0:
            z_at = -6.0

        rng = max(m1_h[t] - m1_l[t], 1e-6)
        rng_buf[t] = rng
        top_body = max(m1_o[t], m1_c[t])
        bot_body = min(m1_o[t], m1_c[t])
        u_wick = max(0.0, m1_h[t] - top_body)
        l_wick = max(0.0, bot_body - m1_l[t])
        wa = (l_wick - u_wick) / rng
        wa_buf[t] = wa
        s_wa3 += wa
        if t >= 3:
            s_wa3 -= wa_buf[t - 3]
        wa3 = s_wa3 / (3.0 if t >= 3 else float(t + 1))

        s_rng15 += rng
        if t >= 15:
            s_rng15 -= rng_buf[t - 15]
        rng15 = max(s_rng15 / (15.0 if t >= 15 else float(t + 1)), 1e-6)
        burst = rng / rng15
        if burst > 6.0:
            burst = 6.0

        out[t, 0] = z_r5
        out[t, 1] = z_at
        out[t, 2] = wa3
        out[t, 3] = burst

    return out


def build_lgbm_pro_features(
    m1_ts: np.ndarray,
    m1_o: np.ndarray,
    m1_h: np.ndarray,
    m1_l: np.ndarray,
    m1_c: np.ndarray,
    hmm_model: Optional[CausalForwardHMMv2] = None,
    fit_end_ts: Optional[int] = None,
    df_5m_override: Optional[pd.DataFrame] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, CausalForwardHMMv2, float]:
    """
    Build strictly causal (N, 66) scale-independent feature matrix aligned to 1m bars.
    Returns: `(X_66_f32, atr1_f64, atr_5m_aligned_f64, hmm_model, hmm_p90)`.
    """
    ts = np.ascontiguousarray(m1_ts, dtype=np.int64)
    o = np.ascontiguousarray(m1_o, dtype=np.float64)
    h = np.ascontiguousarray(m1_h, dtype=np.float64)
    l = np.ascontiguousarray(m1_l, dtype=np.float64)
    c = np.ascontiguousarray(m1_c, dtype=np.float64)

    # 1. Base 39 native-1m causal features
    X_base, atr1 = build_causal_1m_features(ts, o, h, l, c)

    # 2. Extra 4 scale-independent 1m features (ret_5m is index 4 in BASE_FEAT_NAMES)
    r5_col = np.ascontiguousarray(X_base[:, 4], dtype=np.float32)
    X_ex4 = _build_extra_4_1m_features_nb(o, h, l, c, atr1, r5_col)

    # 3. Completed-5m bars for BOTH HMM v2.1 (6 cols) and causal SMC (17 cols)
    if df_5m_override is not None and len(df_5m_override) >= 20:
        df_5m = df_5m_override.reset_index(drop=True)
    else:
        df_5m = _resample_m1_to_5m(ts, o, h, l, c)

    close5_ts = df_5m["ts"].to_numpy(dtype=np.int64) + 240
    # Strict causality: m1 bar at ts[t] ONLY sees completed 5m bars where close5_ts <= ts[t]
    idx5 = np.searchsorted(close5_ts, ts, side="right") - 1
    valid5 = idx5 >= 0

    fp5 = build_price_features_causal(df_5m)
    if hmm_model is None:
        if fit_end_ts is None:
            raise ValueError("fit_end_ts is required when fitting a new HMM model")
        hmm_model = fit_hmm_5m_train_only(
            fp5, df_5m["ts"].to_numpy(dtype=np.int64), fit_end_ts=int(fit_end_ts)
        )
    hm7 = filter_hmm_7col(hmm_model, fp5)
    # p_shock p90 computed strictly on train slice when fit_end_ts is given
    if fit_end_ts is not None:
        tr_m = df_5m["ts"].to_numpy(dtype=np.int64) < int(fit_end_ts)
        hmm_p90 = float(np.quantile(hm7[tr_m, 0], 0.90)) if np.any(tr_m) else float(np.quantile(hm7[:, 0], 0.90))
    else:
        hmm_p90 = float(np.quantile(hm7[:, 0], 0.90)) if len(hm7) else 0.50

    h6_5m = np.column_stack(
        [hm7[:, 4], hm7[:, 5], hm7[:, 0], hm7[:, 1], hm7[:, 2], hm7[:, 3]]
    ).astype(np.float32)
    X_hmm = np.zeros((len(ts), 6), dtype=np.float32)
    if np.any(valid5):
        X_hmm[valid5] = np.nan_to_num(h6_5m[idx5[valid5]], nan=0.0, posinf=10.0, neginf=-10.0)

    # 4. Causal 5m SMC 17 scale-independent features
    smc_df, _, _ = build_causal_smc_features(df_5m)
    smc_mat_5m = np.nan_to_num(
        smc_df[list(SMC_17_FEAT_NAMES)].to_numpy(dtype=np.float64),
        nan=0.0, posinf=10.0, neginf=-10.0,
    ).astype(np.float32)
    X_smc = np.zeros((len(ts), len(SMC_17_FEAT_NAMES)), dtype=np.float32)
    if np.any(valid5):
        X_smc[valid5] = smc_mat_5m[idx5[valid5]]

    # 5. Strictly causal completed-5m ATR(14) aligned for MFE target scaling
    atr5_raw = compute_atr14(
        df_5m["high"].to_numpy(dtype=np.float64),
        df_5m["low"].to_numpy(dtype=np.float64),
        df_5m["close"].to_numpy(dtype=np.float64),
    )
    atr5_aligned = np.maximum(atr1 * math.sqrt(5.0), 1e-6).copy()
    if np.any(valid5):
        a5_v = atr5_raw[idx5[valid5]]
        ok_a5 = np.isfinite(a5_v) & (a5_v > 1e-6)
        atr5_aligned[valid5] = np.where(ok_a5, a5_v, atr5_aligned[valid5])

    X_all = np.column_stack([X_base, X_hmm, X_ex4, X_smc]).astype(np.float32)
    X_all = np.clip(np.nan_to_num(X_all, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
    return X_all, atr1, atr5_aligned, hmm_model, hmm_p90


# ---------------------------------------------------------------------------
# Targets (FH + MFE) — Strictly Contiguous 1m Bars
# ---------------------------------------------------------------------------
@njit(cache=False)
def build_fh_and_mfe_targets_nb(
    m1_ts: np.ndarray,
    m1_h: np.ndarray,
    m1_l: np.ndarray,
    m1_c: np.ndarray,
    atr5_aligned: np.ndarray,
    bad_mask: np.ndarray,
    fh_horizons: np.ndarray,
    mfe_horizons: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build strictly contiguous binary FH targets and log1p(MFE/atr5) regression targets.
    Excludes any sample whose current bar t is flagged in `bad_mask`.
    """
    n = len(m1_c)
    nh = len(fh_horizons)
    nm = len(mfe_horizons)
    valid_fh = np.zeros((n, nh), dtype=np.bool_)
    y_fh = np.zeros((n, nh), dtype=np.int8)
    fut_ret = np.zeros((n, nh), dtype=np.float32)
    valid_mfe = np.zeros((n, nm), dtype=np.bool_)
    y_mfe_log = np.zeros((n, nm), dtype=np.float32)

    for j in range(nh):
        h = int(fh_horizons[j])
        for t in range(n - h):
            if bad_mask[t]:
                continue
            if m1_ts[t + h] != m1_ts[t] + h * 60:
                continue
            dr = m1_c[t + h] - m1_c[t]
            fut_ret[t, j] = dr
            valid_fh[t, j] = True
            y_fh[t, j] = 1 if dr > 0.0 else 0

    for j in range(nm):
        h = int(mfe_horizons[j])
        for t in range(n - h):
            if bad_mask[t]:
                continue
            if m1_ts[t + h] != m1_ts[t] + h * 60:
                continue
            a5 = atr5_aligned[t]
            if a5 <= 1e-6 or not math.isfinite(a5):
                continue
            bc = m1_c[t]
            hi_mx = m1_h[t + 1]
            lo_mn = m1_l[t + 1]
            for k in range(2, h + 1):
                if m1_h[t + k] > hi_mx:
                    hi_mx = m1_h[t + k]
                if m1_l[t + k] < lo_mn:
                    lo_mn = m1_l[t + k]
            up = max(0.0, hi_mx - bc) / a5
            dn = max(0.0, bc - lo_mn) / a5
            mx = max(up, dn)
            if mx > 20.0:
                mx = 20.0
            valid_mfe[t, j] = True
            y_mfe_log[t, j] = math.log1p(mx)

    return valid_fh, y_fh, fut_ret, valid_mfe, y_mfe_log


# ---------------------------------------------------------------------------
# Platt Logistic Calibration (Smooth, Monotone, Bounded)
# ---------------------------------------------------------------------------
def _safe_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(pc / (1.0 - pc))


def fit_platt_calibrator(p_val: np.ndarray, y_val: np.ndarray) -> Dict[str, float]:
    """Fit smooth monotone logistic Platt scaling on logit(p_val) -> y_val."""
    z = _safe_logit(p_val).reshape(-1, 1)
    y = np.asarray(y_val, dtype=np.int32)
    if len(y) < 100 or len(np.unique(y)) < 2:
        return {"coef": 1.0, "intercept": 0.0}
    lr = LogisticRegression(C=10.0, solver="lbfgs", max_iter=200)
    lr.fit(z, y)
    coef = float(max(0.05, lr.coef_[0, 0]))
    intercept = float(lr.intercept_[0])
    # Sanity: ensure calibration didn't degrade log-loss
    p_raw = np.clip(p_val, 1e-5, 1.0 - 1e-5)
    p_cal = 1.0 / (1.0 + np.exp(-(coef * z[:, 0] + intercept)))
    if log_loss(y, p_cal) > log_loss(y, p_raw) + 1e-4:
        return {"coef": 1.0, "intercept": 0.0}
    return {"coef": round(coef, 6), "intercept": round(intercept, 6)}


def apply_platt_calibrator(p: np.ndarray, cal: Optional[Dict[str, float]]) -> np.ndarray:
    if not cal:
        return np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    z = _safe_logit(p)
    lin = np.clip(float(cal["coef"]) * z + float(cal["intercept"]), -12.0, 12.0)
    return np.clip(1.0 / (1.0 + np.exp(-lin)), 1e-4, 1.0 - 1e-4)


# ---------------------------------------------------------------------------
# Fast Live / Batch Inference Helper (Shared with Tick Exam & Live Radar)
# ---------------------------------------------------------------------------
def predict_lgbm_pro_rows(
    X_sel: np.ndarray,
    bundle: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Score a matrix `X_sel` (M, len(selected_cols)) with a frozen LGBM-PRO bundle.
    Returns calibrated FH+TS blended probabilities (M, 6), raw FH (M, 6),
    TS_SHORT (M,), TS_MED (M,), and MFE_log (M, 2).
    """
    models = bundle["models"]
    cals = bundle["platt_cals"]
    w_ts = float(bundle.get("blend_weight_ts", 0.0))

    p_tss = apply_platt_calibrator(
        models["ts_short"].predict_proba(X_sel)[:, 1], cals.get("ts_short")
    )
    p_tsm = apply_platt_calibrator(
        models["ts_med"].predict_proba(X_sel)[:, 1], cals.get("ts_med")
    )
    m = len(X_sel)
    p_fh = np.zeros((m, len(HORIZONS_PRO)), dtype=np.float64)
    p_blend = np.zeros((m, len(HORIZONS_PRO)), dtype=np.float64)
    for j, h in enumerate(HORIZONS_PRO):
        hk = f"+{h}m"
        pj = apply_platt_calibrator(
            models["fh"][hk].predict_proba(X_sel)[:, 1], cals["fh"].get(hk)
        )
        p_fh[:, j] = pj
        if w_ts > 0.0:
            p_ref = p_tss if h <= 3 else p_tsm
            p_blend[:, j] = np.clip((1.0 - w_ts) * pj + w_ts * p_ref, 1e-4, 1.0 - 1e-4)
        else:
            p_blend[:, j] = pj

    mfe5_log = np.clip(models["mfe"]["+5m"].predict(X_sel).astype(np.float64), 0.0, 4.0)
    mfe10_log = np.clip(models["mfe"]["+10m"].predict(X_sel).astype(np.float64), 0.0, 4.0)
    mfe_log = np.column_stack([mfe5_log, mfe10_log])

    return {
        "p_fh": p_fh,
        "p_blend": p_blend,
        "p_ts_short": p_tss,
        "p_ts_med": p_tsm,
        "mfe_log": mfe_log,
    }


def predict_lgbm_pro_live(
    df_m1_eval: pd.DataFrame,
    bundle: Dict[str, Any],
    hmm_model: CausalForwardHMMv2,
    n_hist_windows: int = 96,
    stride: int = 5,
    df_5m_override: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    Strictly causal live scoring helper for `AcademyRadarEngine`.
    Uses tail <= 600 1m bars + completed 5m bars (or pre-built df_5m_override).
    Returns predictions at the current bar PLUS trailing `n_hist_windows` stride-`stride`
    rows for dual-speed adaptive thresholds and LAB-L `+1m/+2m` Self-Guard.
    """
    sub1 = df_m1_eval.tail(600).reset_index(drop=True)
    m1_ts = sub1["ts"].to_numpy(dtype=np.int64)
    m1_o = sub1["open"].to_numpy(dtype=np.float64)
    m1_h = sub1["high"].to_numpy(dtype=np.float64)
    m1_l = sub1["low"].to_numpy(dtype=np.float64)
    m1_c = sub1["close"].to_numpy(dtype=np.float64)

    X_all, atr1, atr5_al, _, _ = build_lgbm_pro_features(
        m1_ts, m1_o, m1_h, m1_l, m1_c,
        hmm_model=hmm_model, fit_end_ts=None, df_5m_override=df_5m_override,
    )
    sel_idx = bundle["selected_idx"]
    end_i = len(m1_ts) - 1
    first_i = max(0, end_i - (n_hist_windows - 1) * stride)
    win_idx = np.arange(end_i, first_i - 1, -stride, dtype=np.int64)[::-1]
    X_sel = X_all[win_idx][:, sel_idx]

    preds = predict_lgbm_pro_rows(X_sel, bundle)
    return {
        "p_cur": preds["p_blend"][-1],
        "p_fh_cur": preds["p_fh"][-1],
        "p_ts_short_cur": float(preds["p_ts_short"][-1]),
        "p_ts_med_cur": float(preds["p_ts_med"][-1]),
        "mfe_raw_cur": preds["mfe_log"][-1],
        "p_hist": preds["p_blend"],
        "hist_ts": m1_ts[win_idx],
        "hist_close": m1_c[win_idx],
        "atr1_cur": float(atr1[-1]),
        "atr5_cur": float(atr5_al[-1]),
    }


# ---------------------------------------------------------------------------
# Stage 3 & 4: Training, Feature Pruning, Controlled HPO & Freezing
# ---------------------------------------------------------------------------
def _fit_cls_lgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    params: Dict[str, Any],
    w_tr: Optional[np.ndarray] = None,
    seed: int = 42,
) -> lgb.LGBMClassifier:
    clf = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=int(params["n_estimators"]),
        learning_rate=float(params["learning_rate"]),
        num_leaves=int(params["num_leaves"]),
        min_child_samples=int(params["min_child_samples"]),
        reg_alpha=float(params["reg_alpha"]),
        reg_lambda=float(params["reg_lambda"]),
        subsample=float(params["subsample"]),
        subsample_freq=1,
        colsample_bytree=float(params["colsample_bytree"]),
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )
    clf.fit(
        X_tr, y_tr,
        sample_weight=w_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    return clf


def _fit_reg_lgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    params: Dict[str, Any],
    seed: int = 42,
) -> lgb.LGBMRegressor:
    reg = lgb.LGBMRegressor(
        objective="huber",
        n_estimators=int(params["n_estimators"]),
        learning_rate=float(params["learning_rate"]),
        num_leaves=int(params["num_leaves"]),
        min_child_samples=int(params["min_child_samples"]),
        reg_alpha=float(params["reg_alpha"]),
        reg_lambda=float(params["reg_lambda"]),
        subsample=float(params["subsample"]),
        subsample_freq=1,
        colsample_bytree=float(params["colsample_bytree"]),
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )
    reg.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    return reg


def _top_hit_pct(p: np.ndarray, y: np.ndarray, cov: float = 0.20) -> float:
    edge = np.abs(p - 0.5)
    thr = float(np.quantile(edge, 1.0 - cov))
    m = edge >= thr
    if not np.any(m):
        return 50.0
    pred = (p[m] >= 0.5).astype(np.int8)
    return float(np.mean(pred == y[m]) * 100.0)


def _prune_features_on_val(
    X_fit: np.ndarray,
    X_val: np.ndarray,
    y_fit_5: np.ndarray,
    y_val_5: np.ndarray,
    y_fit_ts: np.ndarray,
    y_val_ts: np.ndarray,
    w_fit_ts: np.ndarray,
    min_keep: int = 28,
) -> Tuple[List[int], List[str], Dict[str, Any]]:
    """
    Prune zero-gain and negative-VAL-AUC noise features strictly on PRE-2026 VAL.
    """
    base_p = HPO_PRESETS["P2_BALANCED"]
    m_fh5 = _fit_cls_lgb(X_fit, y_fit_5, X_val, y_val_5, base_p, seed=42)
    m_ts = _fit_cls_lgb(X_fit, y_fit_ts, X_val, y_val_ts, base_p, w_tr=w_fit_ts, seed=43)

    g_fh5 = m_fh5.booster_.feature_importance(importance_type="gain").astype(np.float64)
    g_ts = m_ts.booster_.feature_importance(importance_type="gain").astype(np.float64)
    g_tot = (g_fh5 / max(1.0, g_fh5.sum())) + (g_ts / max(1.0, g_ts.sum()))

    # Permutation AUC delta on subsample of VAL (fast & deterministic)
    rng = np.random.default_rng(123)
    sub_n = min(len(X_val), 25000)
    sub_i = np.linspace(0, len(X_val) - 1, sub_n, dtype=np.int64)
    Xv = X_val[sub_i].copy()
    yv5 = y_val_5[sub_i]
    yvts = y_val_ts[sub_i]
    auc0_5 = float(roc_auc_score(yv5, m_fh5.predict_proba(Xv)[:, 1]))
    auc0_t = float(roc_auc_score(yvts, m_ts.predict_proba(Xv)[:, 1]))

    perm_delta = np.zeros(X_val.shape[1], dtype=np.float64)
    for j in range(X_val.shape[1]):
        if g_tot[j] <= 0.0:
            perm_delta[j] = -1.0
            continue
        col_orig = Xv[:, j].copy()
        Xv[:, j] = rng.permutation(col_orig)
        d5 = auc0_5 - float(roc_auc_score(yv5, m_fh5.predict_proba(Xv)[:, 1]))
        dt = auc0_t - float(roc_auc_score(yvts, m_ts.predict_proba(Xv)[:, 1]))
        Xv[:, j] = col_orig
        perm_delta[j] = 0.5 * (d5 + dt)

    # Keep features with positive gain AND non-negative (or tiny-noise >= -0.00015) permutation delta
    keep_mask = (g_tot > 0.0) & (perm_delta >= -0.00015)
    keep_idx = list(np.flatnonzero(keep_mask))
    if len(keep_idx) < min_keep:
        order = np.argsort(-(g_tot + 50.0 * np.maximum(perm_delta, -0.01)))
        keep_idx = sorted(int(i) for i in order[:min_keep])
    else:
        keep_idx = [int(i) for i in keep_idx]

    dropped = [
        {"name": LGBM_PRO_FEAT_NAMES[j], "gain_share": round(float(g_tot[j]), 5), "perm_auc_drop": round(float(perm_delta[j]), 6)}
        for j in range(len(LGBM_PRO_FEAT_NAMES))
        if j not in keep_idx
    ]
    kept_names = [LGBM_PRO_FEAT_NAMES[j] for j in keep_idx]
    info = {
        "base_auc_fh5": round(auc0_5, 5),
        "base_auc_ts_med": round(auc0_t, 5),
        "n_in": len(LGBM_PRO_FEAT_NAMES),
        "n_kept": len(keep_idx),
        "n_dropped": len(dropped),
        "dropped": dropped,
    }
    return keep_idx, kept_names, info


def _recency_weights(ts_arr: np.ndarray, half_life_days: float = 547.5) -> np.ndarray:
    t_max = float(np.max(ts_arr))
    age_days = np.maximum(0.0, (t_max - ts_arr.astype(np.float64)) / 86400.0)
    w = np.exp(-math.log(2.0) * age_days / half_life_days)
    return (w / max(1e-6, float(np.mean(w)))).astype(np.float32)


def _train_and_freeze_bundle(
    name: str,
    X_all: np.ndarray,
    ts: np.ndarray,
    bad_mask: np.ndarray,
    valid_fh: np.ndarray,
    y_fh: np.ndarray,
    fut_ret: np.ndarray,
    valid_mfe: np.ndarray,
    y_mfe_log: np.ndarray,
    v_tss: np.ndarray,
    y_tss: np.ndarray,
    w_tss: np.ndarray,
    v_tsm: np.ndarray,
    y_tsm: np.ndarray,
    w_tsm: np.ndarray,
    hmm_model: CausalForwardHMMv2,
    hmm_p90: float,
    fit_end_ts: int,
    val_start_ts: int,
    val_end_ts: int,
    sel_idx: List[int],
    hpo_params: Dict[str, Any],
    use_recency: bool,
    blend_weight_ts: float,
    save_path: Path,
) -> Dict[str, Any]:
    all_idx = np.arange(300, len(ts) - 20, 5, dtype=np.int64)
    ts_sel = ts[all_idx]
    fit_i = all_idx[(ts_sel < fit_end_ts) & (~bad_mask[all_idx])]
    val_i = all_idx[(ts_sel >= val_start_ts) & (ts_sel < val_end_ts) & (~bad_mask[all_idx])]
    rec_w_fit = _recency_weights(ts[fit_i]) if use_recency else None

    Xf_all = X_all[fit_i][:, sel_idx]
    Xv_all = X_all[val_i][:, sel_idx]

    models: Dict[str, Any] = {"fh": {}, "mfe": {}}
    cals: Dict[str, Any] = {"fh": {}}
    metrics: Dict[str, Any] = {"fh": {}, "mfe": {}}

    # 1. Trend-Scanning models (TS_SHORT, TS_MED)
    for tag, v_ts, y_ts, w_ts, sd in (
        ("ts_short", v_tss, y_tss, w_tss, 101),
        ("ts_med", v_tsm, y_tsm, w_tsm, 102),
    ):
        mf = v_ts[fit_i]
        mv = v_ts[val_i]
        wf = w_ts[fit_i][mf]
        if rec_w_fit is not None:
            wf = (wf * rec_w_fit[mf]).astype(np.float32)
        clf = _fit_cls_lgb(Xf_all[mf], y_ts[fit_i][mf], Xv_all[mv], y_ts[val_i][mv], hpo_params, w_tr=wf, seed=sd)
        pv_raw = clf.predict_proba(Xv_all[mv])[:, 1]
        cal = fit_platt_calibrator(pv_raw, y_ts[val_i][mv])
        pv_cal = apply_platt_calibrator(pv_raw, cal)
        models[tag] = clf
        cals[tag] = cal
        metrics[tag] = {
            "val_auc": round(float(roc_auc_score(y_ts[val_i][mv], pv_cal)), 5),
            "val_ll_raw": round(float(log_loss(y_ts[val_i][mv], np.clip(pv_raw, 1e-5, 1 - 1e-5))), 5),
            "val_ll_cal": round(float(log_loss(y_ts[val_i][mv], np.clip(pv_cal, 1e-5, 1 - 1e-5))), 5),
            "val_top20_hit_pct": round(_top_hit_pct(pv_cal, y_ts[val_i][mv], 0.20), 2),
            "best_iter": int(getattr(clf, "best_iteration_", clf.n_estimators)),
        }

    # 2. Fixed-Horizon native-1m models (+1, +2, +3, +5, +7, +10m)
    val_confs_20: List[float] = []
    val_confs_10: List[float] = []
    p_val_tss_full = apply_platt_calibrator(models["ts_short"].predict_proba(Xv_all)[:, 1], cals["ts_short"])
    p_val_tsm_full = apply_platt_calibrator(models["ts_med"].predict_proba(Xv_all)[:, 1], cals["ts_med"])

    for j, h in enumerate(HORIZONS_PRO):
        hk = f"+{h}m"
        mf = valid_fh[fit_i, j]
        mv = valid_fh[val_i, j]
        wf = rec_w_fit[mf] if rec_w_fit is not None else None
        clf = _fit_cls_lgb(Xf_all[mf], y_fh[fit_i[mf], j], Xv_all[mv], y_fh[val_i[mv], j], hpo_params, w_tr=wf, seed=200 + h)
        pv_raw = clf.predict_proba(Xv_all[mv])[:, 1]
        yv = y_fh[val_i[mv], j]
        cal = fit_platt_calibrator(pv_raw, yv)
        pv_cal = apply_platt_calibrator(pv_raw, cal)

        p_ref = p_val_tss_full[mv] if h <= 3 else p_val_tsm_full[mv]
        pv_bl = np.clip((1.0 - blend_weight_ts) * pv_cal + blend_weight_ts * p_ref, 1e-4, 1.0 - 1e-4)
        abs_e = np.abs(pv_bl - 0.5)
        c20 = float(np.quantile(abs_e, 0.80))
        c10 = float(np.quantile(abs_e, 0.90))
        val_confs_20.append(round(c20, 6))
        val_confs_10.append(round(c10, 6))

        fr_v = fut_ret[val_i[mv], j].astype(np.float64)
        m20 = abs_e >= c20
        sd20 = np.where(pv_bl[m20] >= 0.5, 1.0, -1.0)
        models["fh"][hk] = clf
        cals["fh"][hk] = cal
        metrics["fh"][hk] = {
            "val_auc_fh": round(float(roc_auc_score(yv, pv_cal)), 5),
            "val_auc_blend": round(float(roc_auc_score(yv, pv_bl)), 5),
            "val_ll_raw": round(float(log_loss(yv, np.clip(pv_raw, 1e-5, 1 - 1e-5))), 5),
            "val_ll_cal": round(float(log_loss(yv, np.clip(pv_cal, 1e-5, 1 - 1e-5))), 5),
            "val_top20_hit_pct": round(_top_hit_pct(pv_bl, yv, 0.20), 2),
            "val_top20_avg_ret_pts": round(float(np.mean(sd20 * fr_v[m20])), 2) if m20.any() else 0.0,
            "val_conf_20": round(c20, 5),
            "val_conf_10": round(c10, 5),
            "best_iter": int(getattr(clf, "best_iteration_", clf.n_estimators)),
        }

    # 3. MFE Regressors (+5m, +10m) in log1p(mfe / atr_5m)
    q_mfe_run = 0.75
    for j, h in enumerate(MFE_HORIZONS_PRO):
        hk = f"+{h}m"
        mf = valid_mfe[fit_i, j]
        mv = valid_mfe[val_i, j]
        reg = _fit_reg_lgb(Xf_all[mf], y_mfe_log[fit_i[mf], j], Xv_all[mv], y_mfe_log[val_i[mv], j], hpo_params, seed=300 + h)
        pv_log = np.clip(reg.predict(Xv_all[mv]), 0.0, 4.0)
        yv_log = y_mfe_log[val_i[mv], j]
        mae = float(np.mean(np.abs(np.expm1(pv_log) - np.expm1(yv_log))))
        corr = float(np.corrcoef(pv_log, yv_log)[0, 1]) if np.std(pv_log) > 1e-6 else 0.0
        models["mfe"][hk] = reg
        metrics["mfe"][hk] = {"val_mae_atr": round(mae, 4), "val_corr": round(corr, 4)}
        if h == 5:
            q_mfe_run = float(np.quantile(np.expm1(pv_log), 0.55))

    bundle = {
        "version": "lgbm_pro_v1",
        "bundle_name": name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "horizons": list(HORIZONS_PRO),
        "mfe_horizons": list(MFE_HORIZONS_PRO),
        "fit_end_ts": int(fit_end_ts),
        "val_start_ts": int(val_start_ts),
        "val_end_ts": int(val_end_ts),
        "selected_idx": [int(i) for i in sel_idx],
        "selected_cols": [LGBM_PRO_FEAT_NAMES[i] for i in sel_idx],
        "hpo_params": dict(hpo_params),
        "use_recency": bool(use_recency),
        "blend_weight_ts": float(blend_weight_ts),
        "val_confs_20": val_confs_20,
        "val_confs_10": val_confs_10,
        "q_mfe_run": round(q_mfe_run, 5),
        "hmm_payload": hmm_model.to_payload(),
        "hmm_p90": round(float(hmm_p90), 5),
        "models": models,
        "platt_cals": cals,
        "val_metrics": metrics,
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    return {"save_path": str(save_path), "n_fit": int(len(fit_i)), "n_val": int(len(val_i)), "q_mfe_run": round(q_mfe_run, 5), "val_metrics": metrics}


def run_training_pipeline() -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=== LGBM-PRO PIPELINE (STAGES 1–4): CLEAN -> FEATURES -> PRUNE -> HPO -> FREEZE ===", flush=True)

    # Stage 1: Load & clean 4.8-yr master 1m corpus
    raw_ts, raw_o, raw_h, raw_l, raw_c = load_m1_arrays()
    ts, o, h, l, c, bad_mask, clean_audit = clean_m1_ohlc_causal(raw_ts, raw_o, raw_h, raw_l, raw_c)
    print(f"[STAGE 1 CLEAN] in={clean_audit['n_in']:,} out={clean_audit['n_out']:,} dups={clean_audit['n_dups']} "
          f"bad_ohlc={clean_audit['n_bad_ohlc']} spikes={clean_audit['n_spike_bars']} dead={clean_audit['n_dead_feed']} "
          f"gaps={clean_audit['n_gap_breaks']}", flush=True)

    # Compute Trend-Scanning labels once (strictly price-only, contiguous!)
    print("[TARGETS] Computing Trend-Scanning (2..6m, 4..15m)...", flush=True)
    v_tss, y_tss, w_tss = compute_trend_scanning_labels_nb(ts, c, min_L=2, max_L=6, step=1)
    v_tsm, y_tsm, w_tsm = compute_trend_scanning_labels_nb(ts, c, min_L=4, max_L=15, step=2)
    v_tss &= ~bad_mask
    v_tsm &= ~bad_mask

    # Stage 2: Build PRE-2026 feature matrix (HMM fit strictly < PRE26_FIT_END_TS)
    print("[STAGE 2 FEATURES PRE-2026] Building 66 scale-independent causal features...", flush=True)
    X_pre26, _, atr5_pre26, hmm_pre26, p90_pre26 = build_lgbm_pro_features(
        ts, o, h, l, c, hmm_model=None, fit_end_ts=PRE26_FIT_END_TS
    )
    fh_arr = np.asarray(HORIZONS_PRO, dtype=np.int64)
    mfe_arr = np.asarray(MFE_HORIZONS_PRO, dtype=np.int64)
    valid_fh, y_fh, fut_ret, valid_mfe, y_mfe_log = build_fh_and_mfe_targets_nb(
        ts, h, l, c, atr5_pre26, bad_mask, fh_arr, mfe_arr
    )

    all_idx = np.arange(300, len(ts) - 20, 5, dtype=np.int64)
    ts_sel = ts[all_idx]
    p26_fit = all_idx[(ts_sel < PRE26_FIT_END_TS) & (~bad_mask[all_idx])]
    p26_val = all_idx[(ts_sel >= PRE26_VAL_START_TS) & (ts_sel < PRE26_VAL_END_TS) & (~bad_mask[all_idx])]
    print(f"[PRE-2026 SPLIT] FIT={len(p26_fit):,} | VAL={len(p26_val):,}", flush=True)

    # Stage 3: Feature Pruning strictly on PRE-2026 VAL
    print("[STAGE 3 PRUNING] Pruning noise features strictly on PRE-2026 VAL...", flush=True)
    mf5 = valid_fh[p26_fit, 3]
    mv5 = valid_fh[p26_val, 3]
    mtf = v_tsm[p26_fit]
    mtv = v_tsm[p26_val]
    sel_idx, sel_cols, prune_info = _prune_features_on_val(
        X_pre26[p26_fit], X_pre26[p26_val],
        y_fh[p26_fit, 3], y_fh[p26_val, 3],
        y_tsm[p26_fit], y_tsm[p26_val],
        w_tsm[p26_fit],
        min_keep=28,
    )
    print(f"[PRUNED] kept={prune_info['n_kept']}/{prune_info['n_in']} dropped={prune_info['n_dropped']}", flush=True)

    # Stage 4a: Controlled Regularized HPO strictly on PRE-2026 VAL
    print("[STAGE 4 HPO] Testing 3 regularized presets + recency strictly on PRE-2026 VAL...", flush=True)
    Xf_s = X_pre26[p26_fit][:, sel_idx]
    Xv_s = X_pre26[p26_val][:, sel_idx]
    hpo_results: Dict[str, Any] = {}
    best_preset_name = "P1_CONSERVATIVE"
    best_score = -1.0

    for pname, params in HPO_PRESETS.items():
        aucs: List[float] = []
        hits: List[float] = []
        # Check across TS_MED + +1m, +5m, +10m
        for tag, mf_m, yf, mv_m, yv, wf in (
            ("ts_med", mtf, y_tsm[p26_fit][mtf], mtv, y_tsm[p26_val][mtv], w_tsm[p26_fit][mtf]),
            ("fh_1m", valid_fh[p26_fit, 0], y_fh[p26_fit[valid_fh[p26_fit, 0]], 0], valid_fh[p26_val, 0], y_fh[p26_val[valid_fh[p26_val, 0]], 0], None),
            ("fh_5m", mf5, y_fh[p26_fit[mf5], 3], mv5, y_fh[p26_val[mv5], 3], None),
            ("fh_10m", valid_fh[p26_fit, 5], y_fh[p26_fit[valid_fh[p26_fit, 5]], 5], valid_fh[p26_val, 5], y_fh[p26_val[valid_fh[p26_val, 5]], 5], None),
        ):
            clf = _fit_cls_lgb(Xf_s[mf_m], yf, Xv_s[mv_m], yv, params, w_tr=wf, seed=50)
            pv = clf.predict_proba(Xv_s[mv_m])[:, 1]
            aucs.append(float(roc_auc_score(yv, pv)))
            hits.append(_top_hit_pct(pv, yv, 0.20))
        score = float(np.mean(aucs)) + 0.002 * (float(np.mean(hits)) - 50.0)
        hpo_results[pname] = {
            "mean_auc": round(float(np.mean(aucs)), 5),
            "mean_top20_hit": round(float(np.mean(hits)), 2),
            "score": round(score, 5),
        }
        print(f"  [{pname:18s}] mean_auc={np.mean(aucs):.5f} top20_hit={np.mean(hits):.2f}%", flush=True)
        if score > best_score:
            best_score = score
            best_preset_name = pname

    # Test P4_RECENCY variant of best preset
    best_params = HPO_PRESETS[best_preset_name]
    rw_fit = _recency_weights(ts[p26_fit], half_life_days=547.5)
    aucs_r: List[float] = []
    hits_r: List[float] = []
    for tag, mf_m, yf, mv_m, yv, wf in (
        ("ts_med", mtf, y_tsm[p26_fit][mtf], mtv, y_tsm[p26_val][mtv], (w_tsm[p26_fit][mtf] * rw_fit[mtf]).astype(np.float32)),
        ("fh_1m", valid_fh[p26_fit, 0], y_fh[p26_fit[valid_fh[p26_fit, 0]], 0], valid_fh[p26_val, 0], y_fh[p26_val[valid_fh[p26_val, 0]], 0], rw_fit[valid_fh[p26_fit, 0]]),
        ("fh_5m", mf5, y_fh[p26_fit[mf5], 3], mv5, y_fh[p26_val[mv5], 3], rw_fit[mf5]),
        ("fh_10m", valid_fh[p26_fit, 5], y_fh[p26_fit[valid_fh[p26_fit, 5]], 5], valid_fh[p26_val, 5], y_fh[p26_val[valid_fh[p26_val, 5]], 5], rw_fit[valid_fh[p26_fit, 5]]),
    ):
        clf = _fit_cls_lgb(Xf_s[mf_m], yf, Xv_s[mv_m], yv, best_params, w_tr=wf, seed=50)
        pv = clf.predict_proba(Xv_s[mv_m])[:, 1]
        aucs_r.append(float(roc_auc_score(yv, pv)))
        hits_r.append(_top_hit_pct(pv, yv, 0.20))
    score_r = float(np.mean(aucs_r)) + 0.002 * (float(np.mean(hits_r)) - 50.0)
    hpo_results["P4_RECENCY"] = {
        "base": best_preset_name,
        "mean_auc": round(float(np.mean(aucs_r)), 5),
        "mean_top20_hit": round(float(np.mean(hits_r)), 2),
        "score": round(score_r, 5),
    }
    use_recency = bool(score_r > best_score)
    print(f"  [P4_RECENCY        ] mean_auc={np.mean(aucs_r):.5f} top20_hit={np.mean(hits_r):.2f}% -> {'WINNER' if use_recency else 'skip'}", flush=True)

    # Compare blend weight (0.0 vs 0.25 vs 0.35) strictly on PRE-2026 VAL
    wf_tss = (w_tss[p26_fit][v_tss[p26_fit]] * (rw_fit[v_tss[p26_fit]] if use_recency else 1.0)).astype(np.float32)
    wf_tsm = (w_tsm[p26_fit][mtf] * (rw_fit[mtf] if use_recency else 1.0)).astype(np.float32)
    m_tss_b = _fit_cls_lgb(Xf_s[v_tss[p26_fit]], y_tss[p26_fit][v_tss[p26_fit]], Xv_s[v_tss[p26_val]], y_tss[p26_val][v_tss[p26_val]], best_params, w_tr=wf_tss, seed=61)
    m_tsm_b = _fit_cls_lgb(Xf_s[mtf], y_tsm[p26_fit][mtf], Xv_s[mtv], y_tsm[p26_val][mtv], best_params, w_tr=wf_tsm, seed=62)
    pv_tss_b = m_tss_b.predict_proba(Xv_s)[:, 1]
    pv_tsm_b = m_tsm_b.predict_proba(Xv_s)[:, 1]

    fh_val_preds: Dict[int, np.ndarray] = {}
    for j, h_min in ((0, 1), (2, 3), (3, 5), (5, 10)):
        m_f = valid_fh[p26_fit, j]
        m_v = valid_fh[p26_val, j]
        wf_f = rw_fit[m_f] if use_recency else None
        clf_f = _fit_cls_lgb(Xf_s[m_f], y_fh[p26_fit[m_f], j], Xv_s[m_v], y_fh[p26_val[m_v], j], best_params, w_tr=wf_f, seed=70 + h_min)
        fh_val_preds[h_min] = clf_f.predict_proba(Xv_s)[:, 1]

    blend_cmp: Dict[str, Any] = {}
    best_w_ts = 0.0
    best_b_hit = -1.0
    for w_ts in (0.0, 0.25, 0.35):
        hits_b: List[float] = []
        for j, h_min in ((0, 1), (2, 3), (3, 5), (5, 10)):
            m_v = valid_fh[p26_val, j]
            p_ref = pv_tss_b[m_v] if h_min <= 3 else pv_tsm_b[m_v]
            pb = (1.0 - w_ts) * fh_val_preds[h_min][m_v] + w_ts * p_ref
            hits_b.append(_top_hit_pct(pb, y_fh[p26_val[m_v], j], 0.20))
        mh = float(np.mean(hits_b))
        blend_cmp[f"w_ts_{w_ts:.2f}"] = round(mh, 3)
        if mh > best_b_hit:
            best_b_hit = mh
            best_w_ts = float(w_ts)
    print(f"[BLEND CHECK PRE-2026 VAL] {blend_cmp} -> locked w_ts={best_w_ts:.2f}", flush=True)

    # Freeze PRE-2026 bundle
    print("[FREEZE PRE-2026] Training & calibrating full bundle...", flush=True)
    res_pre26 = _train_and_freeze_bundle(
        "lgbm_pro_pre2026",
        X_pre26, ts, bad_mask, valid_fh, y_fh, fut_ret, valid_mfe, y_mfe_log,
        v_tss, y_tss, w_tss, v_tsm, y_tsm, w_tsm,
        hmm_pre26, p90_pre26,
        PRE26_FIT_END_TS, PRE26_VAL_START_TS, PRE26_VAL_END_TS,
        sel_idx, best_params, use_recency, best_w_ts,
        PRE2026_BUNDLE,
    )

    # Freeze PRE-NOV2026 bundle (EXACT same locked features, preset & blend weight; HMM fit strictly < PRENOV_FIT_END_TS)
    print("[STAGE 2 FEATURES PRE-NOV2026] Building 66 features (HMM fit < 2026-05-01)...", flush=True)
    X_prenov, _, atr5_prenov, hmm_prenov, p90_prenov = build_lgbm_pro_features(
        ts, o, h, l, c, hmm_model=None, fit_end_ts=PRENOV_FIT_END_TS
    )
    valid_fh_n, y_fh_n, fut_ret_n, valid_mfe_n, y_mfe_log_n = build_fh_and_mfe_targets_nb(
        ts, h, l, c, atr5_prenov, bad_mask, fh_arr, mfe_arr
    )
    print("[FREEZE PRE-NOV2026] Training & calibrating full bundle...", flush=True)
    res_prenov = _train_and_freeze_bundle(
        "lgbm_pro_pre_nov2026",
        X_prenov, ts, bad_mask, valid_fh_n, y_fh_n, fut_ret_n, valid_mfe_n, y_mfe_log_n,
        v_tss, y_tss, w_tss, v_tsm, y_tsm, w_tsm,
        hmm_prenov, p90_prenov,
        PRENOV_FIT_END_TS, PRENOV_VAL_START_TS, PRENOV_VAL_END_TS,
        sel_idx, best_params, use_recency, best_w_ts,
        PRENOV_BUNDLE,
    )

    report = {
        "pipeline": "LGBM-PRO Stages 1-4",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "clean_audit_master_1m": clean_audit,
        "pruning": prune_info,
        "selected_cols": sel_cols,
        "hpo_results": hpo_results,
        "winner_preset": best_preset_name,
        "winner_use_recency": use_recency,
        "blend_check_val": blend_cmp,
        "locked_blend_weight_ts": best_w_ts,
        "pre2026": res_pre26,
        "pre_nov2026": res_prenov,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    TRAIN_REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Saved bundles & report in {report['elapsed_sec']}s -> {TRAIN_REPORT_JSON}", flush=True)
    return report


if __name__ == "__main__":
    run_training_pipeline()
