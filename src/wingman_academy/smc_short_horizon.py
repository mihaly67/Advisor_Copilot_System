#!/usr/bin/env python3
"""
smc_short_horizon.py — ACADEMY-02: 100% Strictly Causal Multi-Lookback SMC Engine & +1m..+5m Predictor.

NO lookahead windows anywhere (does NOT call `smartmoneyconcepts` library swings/mitigations!).
Compares 3 causal lookback levels + combined:
  1. Short (5m, k=3 and k=5): confirmed swings, BOS/CHoCH, active OB/FVG (mega-boxes >6*ATR excluded)
  2. Medium (15m, k=3): aligned strictly AFTER each 15m bar closes
  3. Long (1h, k=3 + previous completed UTC day PDH/PDL + completed Asia 00-08 UTC H/L)
Plus logical price-reaction features:
  - Zone Touch + Wick Rejection
  - 1-2 bar Sweep + Reclaim
  - Zone freshness (age) & touch count
Trains L2_LogReg + LightGBM on exact 1m-based +1m, +2m, +3m, +5m targets (4 blind years WF, 3d embargo).
Exports causal nearest-active zones for ACADEMY-02B (2D CNN channel 3).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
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

import lightgbm as lgb
import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy import (
    BAR_SEC,
    EMBARGO_SEC,
    HORIZONS_ALL,
    HORIZONS_SHORT,
    MODELS_DIR,
    WF_YEARS,
)
from wingman_academy.data_5m_1m import (
    compute_atr_array,
    compute_exact_1m_labels,
    load_5m_and_1m,
    make_cutoff_split,
    make_expanding_splits,
)

WARMUP_5M = 60
MAX_ZONE_ATR = 6.0  # Exclude mega-boxes > 6 * ATR
MIN_FVG_ATR = 0.12

SMC_COL_NAMES: Tuple[str, ...] = (
    "dist_bull_zone_atr",
    "dist_bear_zone_atr",
    "in_bull_zone",
    "in_bear_zone",
    "zone_touch_rej_bull",
    "zone_touch_rej_bear",
    "sweep_reclaim_bull",
    "sweep_reclaim_bear",
    "bull_zone_age_log",
    "bear_zone_age_log",
    "bull_zone_touches",
    "bear_zone_touches",
    "bos_dir",
    "choch_dir",
    "smc_bias",
    "dist_sh_atr",
    "dist_sl_atr",
    "n_active_bull",
    "n_active_bear",
)

LEVEL_COL_NAMES: Tuple[str, ...] = (
    "dist_pdh_atr",
    "dist_pdl_atr",
    "dist_asia_h_atr",
    "dist_asia_l_atr",
    "sweep_rej_pdh",
    "sweep_rej_pdl",
    "sweep_rej_asia_h",
    "sweep_rej_asia_l",
)


# ---------------------------------------------------------------------------
# Strictly Causal Numba SMC Kernel
# ---------------------------------------------------------------------------
@njit(cache=False)
def _causal_smc_kernel(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    atr: np.ndarray,
    k: int,
    max_zone_atr: float,
    min_fvg_atr: float,
    max_age_bars: int,
):
    n = len(c)
    feats = np.zeros((n, 19), dtype=np.float64)
    # Nearest active zones exported for 2D CNN: [bull_bot, bull_top, bear_bot, bear_top]
    zones = np.full((n, 4), np.nan, dtype=np.float64)

    max_z = 8
    # Bullish zones pool
    bz_bot = np.zeros(max_z, dtype=np.float64)
    bz_top = np.zeros(max_z, dtype=np.float64)
    bz_birth = np.zeros(max_z, dtype=np.int64)
    bz_touch = np.zeros(max_z, dtype=np.int32)
    bz_active = np.zeros(max_z, dtype=np.int8)
    bz_ptr = 0

    # Bearish zones pool
    sz_bot = np.zeros(max_z, dtype=np.float64)
    sz_top = np.zeros(max_z, dtype=np.float64)
    sz_birth = np.zeros(max_z, dtype=np.int64)
    sz_touch = np.zeros(max_z, dtype=np.int32)
    sz_active = np.zeros(max_z, dtype=np.int8)
    sz_ptr = 0

    has_sh = False
    last_sh = 0.0
    last_sh_idx = -1
    sh_broken = False
    sh_swept_prev = False

    has_sl = False
    last_sl = 0.0
    last_sl_idx = -1
    sl_broken = False
    sl_swept_prev = False

    trend_dir = 0  # +1 bull, -1 bear
    bias_ema = 0.0

    for i in range(n):
        ai = atr[i]
        if ai <= 1e-6 or not np.isfinite(ai):
            ai = 1.0
        oi = o[i]
        hi = h[i]
        li = l[i]
        ci = c[i]
        rng = hi - li
        if rng < 1e-6:
            rng = 1e-6
        lw_ratio = (min(oi, ci) - li) / rng
        uw_ratio = (hi - max(oi, ci)) / rng
        body_pos = (ci - li) / rng  # 0..1

        # 1. Confirm strictly causal swing pivot at j = i - k (ZERO lookahead beyond i!)
        if i >= 2 * k:
            j = i - k
            hj = h[j]
            lj = l[j]
            is_sh = True
            is_sl = True
            for m in range(j - k, j):
                if h[m] >= hj:
                    is_sh = False
                if l[m] <= lj:
                    is_sl = False
            for m in range(j + 1, j + k + 1):
                if h[m] > hj:
                    is_sh = False
                if l[m] < lj:
                    is_sl = False
            if is_sh:
                has_sh = True
                last_sh = hj
                last_sh_idx = j
                sh_broken = False
                sh_swept_prev = False
            if is_sl:
                has_sl = True
                last_sl = lj
                last_sl_idx = j
                sl_broken = False
                sl_swept_prev = False

        # 2. Check existing active zones for mitigation, touch+rejection, and distance
        best_bd = 1e12
        best_bi = -1
        n_ab = 0
        bull_rej = 0.0
        for z in range(max_z):
            if bz_active[z] == 0:
                continue
            age = i - bz_birth[z]
            if age > max_age_bars or ci < bz_bot[z]:
                bz_active[z] = 0
                continue
            n_ab += 1
            # Touch + wick rejection check
            if li <= bz_top[z] and hi >= bz_bot[z] and ci >= bz_bot[z]:
                bz_touch[z] += 1
                rej = lw_ratio * (0.5 + 0.5 * body_pos)
                if ci > oi:
                    rej *= 1.25
                if rej > bull_rej:
                    bull_rej = rej
                d = 0.0
            else:
                d = max(0.0, ci - bz_top[z]) / ai
            if d < best_bd:
                best_bd = d
                best_bi = z

        best_sd = 1e12
        best_si = -1
        n_as = 0
        bear_rej = 0.0
        for z in range(max_z):
            if sz_active[z] == 0:
                continue
            age = i - sz_birth[z]
            if age > max_age_bars or ci > sz_top[z]:
                sz_active[z] = 0
                continue
            n_as += 1
            if hi >= sz_bot[z] and li <= sz_top[z] and ci <= sz_top[z]:
                sz_touch[z] += 1
                rej = uw_ratio * (0.5 + 0.5 * (1.0 - body_pos))
                if ci < oi:
                    rej *= 1.25
                if rej > bear_rej:
                    bear_rej = rej
                d = 0.0
            else:
                d = max(0.0, sz_bot[z] - ci) / ai
            if d < best_sd:
                best_sd = d
                best_si = z

        # 3. Sweep + Reclaim (1-2 bars) against confirmed swing levels
        sr_bull = 0.0
        sr_bear = 0.0
        if has_sl and not sl_broken:
            if li < last_sl and ci > last_sl:
                sr_bull = min(3.0, (last_sl - li) / ai + lw_ratio)
                sl_swept_prev = False
            elif sl_swept_prev and ci > last_sl:
                sr_bull = min(3.0, 0.8 + body_pos)
                sl_swept_prev = False
            elif li < last_sl and ci <= last_sl:
                sl_swept_prev = True
            else:
                sl_swept_prev = False

        if has_sh and not sh_broken:
            if hi > last_sh and ci < last_sh:
                sr_bear = min(3.0, (hi - last_sh) / ai + uw_ratio)
                sh_swept_prev = False
            elif sh_swept_prev and ci < last_sh:
                sr_bear = min(3.0, 0.8 + (1.0 - body_pos))
                sh_swept_prev = False
            elif hi > last_sh and ci >= last_sh:
                sh_swept_prev = True
            else:
                sh_swept_prev = False

        # 4. BOS / CHoCH + Order Block creation (strictly causal, excluding mega-boxes > 6*ATR)
        bos_dir = 0.0
        choch_dir = 0.0
        if has_sh and not sh_broken and ci > last_sh:
            sh_broken = True
            if trend_dir == 1:
                bos_dir = 1.0
            else:
                choch_dir = 1.0
                trend_dir = 1
            # Create Bullish OB: last down candle strictly before i (back to last_sl_idx)
            lb_start = max(0, last_sl_idx if last_sl_idx >= 0 else i - 20)
            if lb_start < i - 30:
                lb_start = i - 30
            ob_j = -1
            for q in range(i - 1, lb_start - 1, -1):
                if c[q] < o[q]:
                    ob_j = q
                    break
            if ob_j >= 0:
                zb = l[ob_j]
                zt = h[ob_j]
                if (zt - zb) <= max_zone_atr * ai and (zt - zb) > 1e-6:
                    bz_bot[bz_ptr] = zb
                    bz_top[bz_ptr] = zt
                    bz_birth[bz_ptr] = i
                    bz_touch[bz_ptr] = 0
                    bz_active[bz_ptr] = 1
                    bz_ptr = (bz_ptr + 1) % max_z

        if has_sl and not sl_broken and ci < last_sl:
            sl_broken = True
            if trend_dir == -1:
                bos_dir = -1.0
            else:
                choch_dir = -1.0
                trend_dir = -1
            lb_start = max(0, last_sh_idx if last_sh_idx >= 0 else i - 20)
            if lb_start < i - 30:
                lb_start = i - 30
            ob_j = -1
            for q in range(i - 1, lb_start - 1, -1):
                if c[q] > o[q]:
                    ob_j = q
                    break
            if ob_j >= 0:
                zb = l[ob_j]
                zt = h[ob_j]
                if (zt - zb) <= max_zone_atr * ai and (zt - zb) > 1e-6:
                    sz_bot[sz_ptr] = zb
                    sz_top[sz_ptr] = zt
                    sz_birth[sz_ptr] = i
                    sz_touch[sz_ptr] = 0
                    sz_active[sz_ptr] = 1
                    sz_ptr = (sz_ptr + 1) % max_z

        # 5. Fair Value Gap (strictly causal at bar i using i-2, i-1, i)
        if i >= 2:
            if li > h[i - 2]:
                gap = li - h[i - 2]
                if gap >= min_fvg_atr * ai and gap <= max_zone_atr * ai:
                    bz_bot[bz_ptr] = h[i - 2]
                    bz_top[bz_ptr] = li
                    bz_birth[bz_ptr] = i
                    bz_touch[bz_ptr] = 0
                    bz_active[bz_ptr] = 1
                    bz_ptr = (bz_ptr + 1) % max_z
            if hi < l[i - 2]:
                gap = l[i - 2] - hi
                if gap >= min_fvg_atr * ai and gap <= max_zone_atr * ai:
                    sz_bot[sz_ptr] = hi
                    sz_top[sz_ptr] = l[i - 2]
                    sz_birth[sz_ptr] = i
                    sz_touch[sz_ptr] = 0
                    sz_active[sz_ptr] = 1
                    sz_ptr = (sz_ptr + 1) % max_z

        # Update smoothed bias causally
        bias_ema = 0.90 * bias_ema + 0.10 * float(trend_dir) + 0.25 * (bos_dir + choch_dir)
        if bias_ema > 2.0:
            bias_ema = 2.0
        elif bias_ema < -2.0:
            bias_ema = -2.0

        # Populate feature row
        feats[i, 0] = min(best_bd, 10.0) if best_bi >= 0 else 10.0
        feats[i, 1] = min(best_sd, 10.0) if best_si >= 0 else 10.0
        feats[i, 2] = 1.0 if (best_bi >= 0 and best_bd <= 0.0) else 0.0
        feats[i, 3] = 1.0 if (best_si >= 0 and best_sd <= 0.0) else 0.0
        feats[i, 4] = min(bull_rej, 2.0)
        feats[i, 5] = min(bear_rej, 2.0)
        feats[i, 6] = sr_bull
        feats[i, 7] = sr_bear
        feats[i, 8] = math.log1p(max(0, i - bz_birth[best_bi])) if best_bi >= 0 else 0.0
        feats[i, 9] = math.log1p(max(0, i - sz_birth[best_si])) if best_si >= 0 else 0.0
        feats[i, 10] = float(min(bz_touch[best_bi], 10)) if best_bi >= 0 else 0.0
        feats[i, 11] = float(min(sz_touch[best_si], 10)) if best_si >= 0 else 0.0
        feats[i, 12] = bos_dir
        feats[i, 13] = choch_dir
        feats[i, 14] = bias_ema
        feats[i, 15] = max(-10.0, min(10.0, (last_sh - ci) / ai)) if has_sh else 0.0
        feats[i, 16] = max(-10.0, min(10.0, (ci - last_sl) / ai)) if has_sl else 0.0
        feats[i, 17] = float(n_ab) / float(max_z)
        feats[i, 18] = float(n_as) / float(max_z)

        if best_bi >= 0:
            zones[i, 0] = bz_bot[best_bi]
            zones[i, 1] = bz_top[best_bi]
        if best_si >= 0:
            zones[i, 2] = sz_bot[best_si]
            zones[i, 3] = sz_top[best_si]

    return feats, zones


# ---------------------------------------------------------------------------
# Strictly Causal PDH/PDL + Completed Asia Session (00:00-08:00 UTC)
# ---------------------------------------------------------------------------
@njit(cache=False)
def _causal_pd_asia_levels_kernel(
    bar_ts: np.ndarray,
    bar_sec: int,
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    atr: np.ndarray,
):
    n = len(bar_ts)
    out = np.zeros((n, 8), dtype=np.float64)

    cur_day = -1
    cur_d_h = -1e18
    cur_d_l = 1e18
    has_prev_day = False
    pdh = 0.0
    pdl = 0.0

    cur_asia_day = -1
    cur_a_h = -1e18
    cur_a_l = 1e18
    asia_committed_day = -1
    has_asia = False
    asia_h = 0.0
    asia_l = 0.0

    for i in range(n):
        close_ts = bar_ts[i] + bar_sec
        day_id = bar_ts[i] // 86400
        sec_of_day = bar_ts[i] - day_id * 86400
        close_sec_of_day = close_ts - day_id * 86400

        # Roll day strictly on new bar day
        if cur_day != -1 and day_id != cur_day:
            pdh = cur_d_h
            pdl = cur_d_l
            has_prev_day = True
            cur_d_h = h[i]
            cur_d_l = l[i]
            cur_day = day_id
        elif cur_day == -1:
            cur_day = day_id
            cur_d_h = h[i]
            cur_d_l = l[i]
        else:
            if h[i] > cur_d_h:
                cur_d_h = h[i]
            if l[i] < cur_d_l:
                cur_d_l = l[i]

        # Track Asia session 00:00..08:00 UTC strictly causally; publish ONLY once 08:00 reached!
        if day_id != cur_asia_day:
            cur_asia_day = day_id
            cur_a_h = -1e18
            cur_a_l = 1e18
        if sec_of_day < 8 * 3600:
            if h[i] > cur_a_h:
                cur_a_h = h[i]
            if l[i] < cur_a_l:
                cur_a_l = l[i]
        if close_sec_of_day >= 8 * 3600 and asia_committed_day != day_id and cur_a_h > -1e17:
            asia_h = cur_a_h
            asia_l = cur_a_l
            has_asia = True
            asia_committed_day = day_id

        ai = atr[i]
        if ai <= 1e-6 or not np.isfinite(ai):
            ai = 1.0
        hi = h[i]
        li = l[i]
        ci = c[i]
        rng = max(hi - li, 1e-6)
        uw = (hi - max(o[i], ci)) / rng
        lw = (min(o[i], ci) - li) / rng

        if has_prev_day:
            out[i, 0] = max(-10.0, min(10.0, (pdh - ci) / ai))
            out[i, 1] = max(-10.0, min(10.0, (ci - pdl) / ai))
            if hi > pdh and ci < pdh:
                out[i, 4] = min(3.0, (hi - pdh) / ai + uw)
            if li < pdl and ci > pdl:
                out[i, 5] = min(3.0, (pdl - li) / ai + lw)
        if has_asia:
            out[i, 2] = max(-10.0, min(10.0, (asia_h - ci) / ai))
            out[i, 3] = max(-10.0, min(10.0, (ci - asia_l) / ai))
            if hi > asia_h and ci < asia_h:
                out[i, 6] = min(3.0, (hi - asia_h) / ai + uw)
            if li < asia_l and ci > asia_l:
                out[i, 7] = min(3.0, (asia_l - li) / ai + lw)

    return out


# ---------------------------------------------------------------------------
# Causal HTF Resampling & Strict Close-Aligned Merge
# ---------------------------------------------------------------------------
def _resample_5m_to_htf(df_5m: pd.DataFrame, htf_sec: int) -> pd.DataFrame:
    ts = df_5m["ts"].to_numpy(dtype=np.int64)
    o = df_5m["open"].to_numpy(dtype=np.float64)
    h = df_5m["high"].to_numpy(dtype=np.float64)
    l = df_5m["low"].to_numpy(dtype=np.float64)
    c = df_5m["close"].to_numpy(dtype=np.float64)

    bucket = (ts // int(htf_sec)) * int(htf_sec)
    changes = np.flatnonzero(np.diff(bucket) != 0) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [len(ts)]))
    b_ts = bucket[starts]
    out = pd.DataFrame({
        "ts": b_ts.astype(np.int64),
        "close_ts": (b_ts + int(htf_sec)).astype(np.int64),
        "open": o[starts],
        "high": np.maximum.reduceat(h, starts),
        "low": np.minimum.reduceat(l, starts),
        "close": c[ends - 1],
    })
    return out


def _align_htf_strictly_closed(
    base_close_ts: np.ndarray,
    htf_close_ts: np.ndarray,
    htf_arr: np.ndarray,
) -> np.ndarray:
    """For each 5m bar, pick ONLY the latest HTF bar with `htf_close_ts <= base_close_ts`."""
    pos = np.searchsorted(htf_close_ts, base_close_ts, side="right") - 1
    out = np.zeros((len(base_close_ts), htf_arr.shape[1]), dtype=np.float64)
    ok = pos >= 0
    out[ok] = htf_arr[pos[ok]]
    return out


# ---------------------------------------------------------------------------
# Full Feature Builder (exported for ACADEMY-02B, ACADEMY-04, & tests!)
# ---------------------------------------------------------------------------
def build_causal_smc_features(
    df_5m: pd.DataFrame,
    max_zone_atr: float = MAX_ZONE_ATR,
) -> Tuple[pd.DataFrame, Dict[str, List[str]], np.ndarray]:
    """
    Build all 3 strictly causal SMC lookback levels on 5m bars.
    Returns `(feat_df, groups_dict, zones_5m_k3_4col)`.
    `zones_5m_k3_4col`: `(N, 4)` = `[bull_bot, bull_top, bear_bot, bear_top]` from causal 5m/15m fallback.
    """
    ts = df_5m["ts"].to_numpy(dtype=np.int64)
    close_ts = ts + BAR_SEC
    o = df_5m["open"].to_numpy(dtype=np.float64)
    h = df_5m["high"].to_numpy(dtype=np.float64)
    l = df_5m["low"].to_numpy(dtype=np.float64)
    c = df_5m["close"].to_numpy(dtype=np.float64)
    atr_5m = compute_atr_array(df_5m)

    # 1. Short lookback: 5m k=3 and k=5
    f_5k3, z_5k3 = _causal_smc_kernel(o, h, l, c, atr_5m, 3, max_zone_atr, MIN_FVG_ATR, 144)
    f_5k5, z_5k5 = _causal_smc_kernel(o, h, l, c, atr_5m, 5, max_zone_atr, MIN_FVG_ATR, 192)

    # 2. Medium lookback: 15m k=3 (strictly closed before merging onto 5m!)
    df_15 = _resample_5m_to_htf(df_5m, 900)
    atr_15 = compute_atr_array(df_15)
    f_15_raw, z_15_raw = _causal_smc_kernel(
        df_15["open"].to_numpy(), df_15["high"].to_numpy(),
        df_15["low"].to_numpy(), df_15["close"].to_numpy(),
        atr_15, 3, max_zone_atr, MIN_FVG_ATR, 96,
    )
    f_15 = _align_htf_strictly_closed(close_ts, df_15["close_ts"].to_numpy(), f_15_raw)
    z_15 = _align_htf_strictly_closed(close_ts, df_15["close_ts"].to_numpy(), z_15_raw)

    # 3. Long lookback: 1h k=3 + PDH/PDL + completed Asia H/L
    df_1h = _resample_5m_to_htf(df_5m, 3600)
    atr_1h = compute_atr_array(df_1h)
    f_1h_raw, _ = _causal_smc_kernel(
        df_1h["open"].to_numpy(), df_1h["high"].to_numpy(),
        df_1h["low"].to_numpy(), df_1h["close"].to_numpy(),
        atr_1h, 3, max_zone_atr, MIN_FVG_ATR, 72,
    )
    f_1h = _align_htf_strictly_closed(close_ts, df_1h["close_ts"].to_numpy(), f_1h_raw)
    f_lvl = _causal_pd_asia_levels_kernel(ts, BAR_SEC, o, h, l, c, atr_5m)

    cols: Dict[str, np.ndarray] = {}
    short_cols: List[str] = []
    med_cols: List[str] = []
    long_cols: List[str] = []

    for j, nm in enumerate(SMC_COL_NAMES):
        c3 = f"s5k3_{nm}"
        c5 = f"s5k5_{nm}"
        cols[c3] = f_5k3[:, j].astype(np.float32)
        cols[c5] = f_5k5[:, j].astype(np.float32)
        short_cols.extend([c3, c5])

        cm = f"m15_{nm}"
        cols[cm] = f_15[:, j].astype(np.float32)
        med_cols.append(cm)

        cl = f"l1h_{nm}"
        cols[cl] = f_1h[:, j].astype(np.float32)
        long_cols.append(cl)

    for j, nm in enumerate(LEVEL_COL_NAMES):
        clv = f"lvl_{nm}"
        cols[clv] = f_lvl[:, j].astype(np.float32)
        long_cols.append(clv)

    feat_df = pd.DataFrame(cols, index=df_5m.index)
    # Build causal multi-TF combined active zones for CNN (prefer 5m_k3, fallback 15m)
    zones_out = np.where(np.isfinite(z_5k3), z_5k3, np.where(z_15 != 0.0, z_15, np.nan))
    # Ensure strict ordering & clean invalid zero-width zones
    for b_idx, t_idx in ((0, 1), (2, 3)):
        bad = (~np.isfinite(zones_out[:, b_idx])) | (~np.isfinite(zones_out[:, t_idx])) | (zones_out[:, t_idx] <= zones_out[:, b_idx])
        zones_out[bad, b_idx] = np.nan
        zones_out[bad, t_idx] = np.nan

    groups = {
        "short_5m": short_cols,
        "medium_15m": med_cols,
        "long_1h_levels": long_cols,
        "combined_all": short_cols + med_cols + long_cols,
    }
    return feat_df, groups, zones_out.astype(np.float32)


# ---------------------------------------------------------------------------
# Train & Evaluate (LogReg + LightGBM)
# ---------------------------------------------------------------------------
def _fit_eval_group(
    X: np.ndarray,
    y_dir: np.ndarray,
    ret_pts: np.ndarray,
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    tst_idx: np.ndarray,
    seed: int = 42,
    use_lgb: bool = True,
    use_logreg: bool = True,
) -> Dict[str, Any]:
    n_h = y_dir.shape[1]
    X_clean = np.nan_to_num(X, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)
    scaler = StandardScaler()
    scaler.fit(X_clean[fit_idx])
    X_fit_sc = np.clip(scaler.transform(X_clean[fit_idx]), -5.0, 5.0)
    X_val_sc = np.clip(scaler.transform(X_clean[val_idx]), -5.0, 5.0)
    X_tst_sc = np.clip(scaler.transform(X_clean[tst_idx]), -5.0, 5.0)

    res: Dict[str, Any] = {"scaler": scaler, "logreg": {}, "lgb": {}}
    for j, h in enumerate(HORIZONS_SHORT):
        hk = f"+{h}m"
        yf = y_dir[fit_idx, j].astype(np.int32)
        yv = y_dir[val_idx, j].astype(np.int32)
        yt = y_dir[tst_idx, j].astype(np.int32)
        rpt = ret_pts[tst_idx, j]

        if use_logreg:
            lr = LogisticRegression(C=0.05, max_iter=300, solver="lbfgs")
            lr.fit(X_fit_sc, yf)
            pv = lr.predict_proba(X_val_sc)[:, 1].astype(np.float32)
            pt = lr.predict_proba(X_tst_sc)[:, 1].astype(np.float32)
            res["logreg"][hk] = {
                "model": lr,
                "val_p": pv,
                "test_p": pt,
                "metrics": _score_metrics(pv, pt, yt, rpt),
            }
        if use_lgb:
            clf = lgb.LGBMClassifier(
                n_estimators=350,
                learning_rate=0.03,
                num_leaves=15,
                min_child_samples=300,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.7,
                reg_alpha=2.0,
                reg_lambda=10.0,
                random_state=seed + j,
                n_jobs=2,
                verbose=-1,
            )
            clf.fit(
                X_clean[fit_idx], yf,
                eval_set=[(X_clean[val_idx], yv)],
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )
            pv = clf.predict_proba(X_clean[val_idx])[:, 1].astype(np.float32)
            pt = clf.predict_proba(X_clean[tst_idx])[:, 1].astype(np.float32)
            res["lgb"][hk] = {
                "model": clf,
                "val_p": pv,
                "test_p": pt,
                "metrics": _score_metrics(pv, pt, yt, rpt),
            }
    return res


def _score_metrics(p_val: np.ndarray, p_tst: np.ndarray, y_tst: np.ndarray, ret_tst: np.ndarray) -> Dict[str, Any]:
    conf_v = np.abs(p_val - 0.5)
    conf_t = np.abs(p_tst - 0.5)
    thr20 = float(np.quantile(conf_v, 0.80))
    thr10 = float(np.quantile(conf_v, 0.90))
    pd_ = np.where(p_tst >= 0.5, 1.0, -1.0)
    corr = (pd_ > 0) == (y_tst > 0.5)
    sret = pd_ * ret_tst
    try:
        auc = float(roc_auc_score(y_tst, p_tst))
    except Exception:
        auc = 0.5
    try:
        ic = float(spearmanr(p_tst, ret_tst).statistic)
    except Exception:
        ic = 0.0
    m20 = conf_t >= thr20
    m10 = conf_t >= thr10
    return {
        "n": int(len(p_tst)),
        "auc": round(auc, 4),
        "ic": round(ic if np.isfinite(ic) else 0.0, 4),
        "wr_all": round(float(corr.mean() * 100.0), 2),
        "top20_n": int(m20.sum()),
        "top20_wr": round(float(corr[m20].mean() * 100.0), 2) if m20.sum() else 0.0,
        "top20_pts": round(float(sret[m20].mean()), 2) if m20.sum() else 0.0,
        "top10_n": int(m10.sum()),
        "top10_wr": round(float(corr[m10].mean() * 100.0), 2) if m10.sum() else 0.0,
        "top10_pts": round(float(sret[m10].mean()), 2) if m10.sum() else 0.0,
        "thr20": round(thr20, 5),
        "thr10": round(thr10, 5),
    }


def add_v2_interaction_features(feat_df: pd.DataFrame) -> pd.DataFrame:
    """V2 logical SMC reaction interactions (zone proximity x wick rejection, sweep alignment)."""
    out = pd.DataFrame(index=feat_df.index)
    for pfx in ("s5k3", "s5k5", "m15", "l1h"):
        db = feat_df[f"{pfx}_dist_bull_zone_atr"].to_numpy()
        ds = feat_df[f"{pfx}_dist_bear_zone_atr"].to_numpy()
        rb = feat_df[f"{pfx}_zone_touch_rej_bull"].to_numpy()
        rs = feat_df[f"{pfx}_zone_touch_rej_bear"].to_numpy()
        sb = feat_df[f"{pfx}_sweep_reclaim_bull"].to_numpy()
        ss = feat_df[f"{pfx}_sweep_reclaim_bear"].to_numpy()
        ab = feat_df[f"{pfx}_bull_zone_age_log"].to_numpy()
        a_s = feat_df[f"{pfx}_bear_zone_age_log"].to_numpy()
        tb = feat_df[f"{pfx}_bull_zone_touches"].to_numpy()
        ts_ = feat_df[f"{pfx}_bear_zone_touches"].to_numpy()
        # Signed net reaction pressure (fresh zones weighted stronger!)
        fresh_b = np.exp(-0.25 * ab) / (1.0 + 0.3 * tb)
        fresh_s = np.exp(-0.25 * a_s) / (1.0 + 0.3 * ts_)
        out[f"{pfx}_net_zone_prox"] = (np.exp(-0.7 * db) - np.exp(-0.7 * ds)).astype(np.float32)
        out[f"{pfx}_net_rej_fresh"] = (rb * fresh_b - rs * fresh_s).astype(np.float32)
        out[f"{pfx}_net_sweep_reclaim"] = (sb - ss).astype(np.float32)
        out[f"{pfx}_struct_sig"] = (
            feat_df[f"{pfx}_bos_dir"].to_numpy() + 1.5 * feat_df[f"{pfx}_choch_dir"].to_numpy()
        ).astype(np.float32)
    out["lvl_net_pd_sweep"] = (
        feat_df["lvl_sweep_rej_pdl"].to_numpy() - feat_df["lvl_sweep_rej_pdh"].to_numpy()
    ).astype(np.float32)
    out["lvl_net_asia_sweep"] = (
        feat_df["lvl_sweep_rej_asia_l"].to_numpy() - feat_df["lvl_sweep_rej_asia_h"].to_numpy()
    ).astype(np.float32)
    return out


def run_academy02(variant: str = "v1") -> Dict[str, Any]:
    t0 = time.time()
    print(f"=== ACADEMY-02 Causal SMC ({variant}) ===", flush=True)
    df_5m, (m1_ts, m1_o, m1_h, m1_l, m1_c) = load_5m_and_1m()
    ts_5m = df_5m["ts"].to_numpy(dtype=np.int64)
    c_5m = df_5m["close"].to_numpy(dtype=np.float64)
    atr_5m = compute_atr_array(df_5m)

    t_smc = time.time()
    feat_df, groups, zones_out = build_causal_smc_features(df_5m, max_zone_atr=MAX_ZONE_ATR)
    if variant in ("v2", "v3"):
        inter_df = add_v2_interaction_features(feat_df)
        feat_df = pd.concat([feat_df, inter_df], axis=1)
        groups["combined_all"] = list(feat_df.columns)
    print(f"[SMC BUILT] shape={feat_df.shape} in {time.time() - t_smc:.1f}s", flush=True)

    # Save active zones once for ACADEMY-02B (2D CNN channel 3)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    zones_path = MODELS_DIR / "academy02_active_zones.npz"
    if not zones_path.exists():
        np.savez_compressed(zones_path, ts=ts_5m, zones=zones_out)

    # Exact 1m labels for +1m, +2m, +3m, +5m (first 4 indices of HORIZONS_ALL)
    lbl_all = compute_exact_1m_labels(ts_5m, c_5m, atr_5m, m1_ts, m1_h, m1_l, m1_c, bar_sec=BAR_SEC)
    short_pos = [HORIZONS_ALL.index(h) for h in HORIZONS_SHORT]
    y_short = lbl_all["y_dir"][:, short_pos]
    ret_short = lbl_all["ret_pts"][:, short_pos]
    valid_short = np.all(lbl_all["valid_dir"][:, short_pos], axis=1)
    eligible = (np.arange(len(df_5m)) >= WARMUP_5M) & valid_short

    # Event-focused sample filter for V3: train only on bars with active SMC reaction or near zone
    is_event_bar = np.ones(len(df_5m), dtype=bool)
    if variant == "v3":
        ev_score = (
            feat_df["s5k3_zone_touch_rej_bull"].to_numpy()
            + feat_df["s5k3_zone_touch_rej_bear"].to_numpy()
            + feat_df["s5k3_sweep_reclaim_bull"].to_numpy()
            + feat_df["s5k3_sweep_reclaim_bear"].to_numpy()
            + np.abs(feat_df["s5k3_bos_dir"].to_numpy())
            + np.abs(feat_df["s5k3_choch_dir"].to_numpy())
            + feat_df["m15_zone_touch_rej_bull"].to_numpy()
            + feat_df["m15_zone_touch_rej_bear"].to_numpy()
            + feat_df["lvl_sweep_rej_pdh"].to_numpy()
            + feat_df["lvl_sweep_rej_pdl"].to_numpy()
            + feat_df["lvl_sweep_rej_asia_h"].to_numpy()
            + feat_df["lvl_sweep_rej_asia_l"].to_numpy()
        )
        is_event_bar = ev_score > 0.0
        print(f"[V3 EVENT FILTER] active SMC reaction bars: {int(is_event_bar.sum()):,} ({is_event_bar.mean()*100:.1f}%)", flush=True)

    # Feature-level univariate IC across 2023-2025 ONLY (never peek at 2026!)
    feat_ic_2325: Dict[str, Any] = {}
    for col in feat_df.columns:
        vals = feat_df[col].to_numpy(dtype=np.float64)
        ics_yr = []
        for yr in (2023, 2024, 2025):
            ys = int(pd.Timestamp(f"{yr}-01-01T00:00:00Z").timestamp())
            ye = int(pd.Timestamp(f"{yr+1}-01-01T00:00:00Z").timestamp())
            m = eligible & (ts_5m >= ys) & (ts_5m < ye)
            ic_v = float(spearmanr(vals[m], ret_short[m, 0]).statistic) if m.sum() > 100 else 0.0
            ics_yr.append(ic_v if np.isfinite(ic_v) else 0.0)
        feat_ic_2325[col] = {
            "ic_mean_1m": round(float(np.mean(ics_yr)), 5),
            "abs_ic_mean": round(float(abs(np.mean(ics_yr))), 5),
            "same_sign_yrs": int(sum(1 for x in ics_yr if x * np.mean(ics_yr) > 0)),
        }
    top_feats = sorted(feat_ic_2325.items(), key=lambda kv: kv[1]["abs_ic_mean"], reverse=True)[:15]

    report: Dict[str, Any] = {
        "ticket": "ACADEMY-02",
        "variant": variant,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "horizons": list(HORIZONS_SHORT),
        "max_zone_atr": MAX_ZONE_ATR,
        "embargo_sec": EMBARGO_SEC,
        "group_sizes": {k: len(v) for k, v in groups.items()},
        "top_univariate_ic_2023_2025_1m": {k: v for k, v in top_feats},
        "years": {},
        "summary_2023_2025": {},
        "summary_all_4y": {},
    }

    oos_rows: List[pd.DataFrame] = []
    # 4-year expanding walk-forward across all 4 lookback ablations
    for yr in WF_YEARS:
        t_yr = time.time()
        sp = make_expanding_splits(ts_5m, lbl_all["label_end_ts"], yr, EMBARGO_SEC, fit_frac=0.85)
        fit_idx = np.flatnonzero(sp["fit_mask"] & eligible & is_event_bar)
        val_idx = np.flatnonzero(sp["val_mask"] & eligible)
        tst_idx = np.flatnonzero(sp["test_mask"] & eligible)
        assert int(lbl_all["label_end_ts"][fit_idx].max()) < sp["fit_end_ts"]
        assert int(lbl_all["label_end_ts"][val_idx].max()) < sp["test_start_ts"] - EMBARGO_SEC
        assert int(ts_5m[tst_idx].min()) >= sp["test_start_ts"]

        yr_rep: Dict[str, Any] = {"n_fit": int(len(fit_idx)), "n_val": int(len(val_idx)), "n_test": int(len(tst_idx)), "groups": {}}
        df_o = pd.DataFrame({
            "ts": ts_5m[tst_idx],
            "close_ts": lbl_all["close_ts"][tst_idx],
            "year": np.full(len(tst_idx), yr, dtype=np.int32),
        })

        for gname, gcols in groups.items():
            Xg = feat_df[gcols].to_numpy(dtype=np.float64)
            gres = _fit_eval_group(Xg, y_short, ret_short, fit_idx, val_idx, tst_idx, seed=42 + yr)
            yr_rep["groups"][gname] = {
                "logreg": {hk: gres["logreg"][hk]["metrics"] for hk in gres["logreg"]},
                "lgb": {hk: gres["lgb"][hk]["metrics"] for hk in gres["lgb"]},
            }
            if gname == "combined_all":
                for j, h in enumerate(HORIZONS_SHORT):
                    hk = f"+{h}m"
                    df_o[f"smc_lr_p_{h}m"] = gres["logreg"][hk]["test_p"]
                    df_o[f"smc_lgb_p_{h}m"] = gres["lgb"][hk]["test_p"]
                    df_o[f"smc_lr_thr20_{h}m"] = np.full(len(tst_idx), gres["logreg"][hk]["metrics"]["thr20"], dtype=np.float32)
                    df_o[f"smc_lgb_thr20_{h}m"] = np.full(len(tst_idx), gres["lgb"][hk]["metrics"]["thr20"], dtype=np.float32)
            # Also store short_5m / medium_15m / long_1h_levels +1m/+5m lgb for consensus analysis
            if gname in ("short_5m", "medium_15m", "long_1h_levels"):
                df_o[f"smc_{gname}_lgb_1m"] = gres["lgb"]["+1m"]["test_p"]
                df_o[f"smc_{gname}_lgb_5m"] = gres["lgb"]["+5m"]["test_p"]

        # Store raw reaction flags on OOS bars for Wingman/ACADEMY-03
        df_o["smc_bias_5m"] = feat_df["s5k3_smc_bias"].to_numpy(dtype=np.float32)[tst_idx]
        df_o["smc_rej_net_5m"] = (
            feat_df["s5k3_zone_touch_rej_bull"].to_numpy() - feat_df["s5k3_zone_touch_rej_bear"].to_numpy()
        ).astype(np.float32)[tst_idx]
        df_o["smc_sweep_net_5m"] = (
            feat_df["s5k3_sweep_reclaim_bull"].to_numpy() - feat_df["s5k3_sweep_reclaim_bear"].to_numpy()
        ).astype(np.float32)[tst_idx]

        oos_rows.append(df_o)
        report["years"][str(yr)] = yr_rep
        gc = yr_rep["groups"]["combined_all"]
        print(
            f"  [WF {yr}] ({time.time() - t_yr:.1f}s) "
            f"Comb LGB +1m AUC={gc['lgb']['+1m']['auc']:.3f} IC={gc['lgb']['+1m']['ic']:+.3f} top20={gc['lgb']['+1m']['top20_wr']}% | "
            f"LR +1m AUC={gc['logreg']['+1m']['auc']:.3f} IC={gc['logreg']['+1m']['ic']:+.3f} top20={gc['logreg']['+1m']['top20_wr']}% | "
            f"LGB +5m AUC={gc['lgb']['+5m']['auc']:.3f}",
            flush=True,
        )

    def _summarize(yrs: Sequence[int]) -> Dict[str, Any]:
        out = {}
        for gname in groups.keys():
            out[gname] = {}
            for mname in ("logreg", "lgb"):
                out[gname][mname] = {}
                for h in HORIZONS_SHORT:
                    hk = f"+{h}m"
                    aucs = [report["years"][str(y)]["groups"][gname][mname][hk]["auc"] for y in yrs]
                    ics = [report["years"][str(y)]["groups"][gname][mname][hk]["ic"] for y in yrs]
                    w20 = [report["years"][str(y)]["groups"][gname][mname][hk]["top20_wr"] for y in yrs]
                    p20 = [report["years"][str(y)]["groups"][gname][mname][hk]["top20_pts"] for y in yrs]
                    out[gname][mname][hk] = {
                        "auc_mean": round(float(np.mean(aucs)), 4),
                        "ic_mean": round(float(np.mean(ics)), 4),
                        "pos_ic_yrs": int(sum(x > 0 for x in ics)),
                        "top20_wr_mean": round(float(np.mean(w20)), 2),
                        "top20_pts_mean": round(float(np.mean(p20)), 2),
                        "pos_pts_yrs": int(sum(x > 0 for x in p20)),
                    }
        return out

    report["summary_2023_2025"] = _summarize((2023, 2024, 2025))
    report["summary_all_4y"] = _summarize(WF_YEARS)

    # Kept lookbacks: strictly >= 3/4 blind years positive IC on at least one +1m..+5m horizon
    kept_lookbacks = []
    for gname in ("short_5m", "medium_15m", "long_1h_levels"):
        ok_g = any(
            report["summary_all_4y"][gname][mname][f"+{h}m"]["pos_ic_yrs"] >= 3
            for mname in ("logreg", "lgb")
            for h in HORIZONS_SHORT
        )
        if ok_g:
            kept_lookbacks.append(gname)
    report["kept_lookbacks"] = kept_lookbacks

    best_auc_2325 = max(
        report["summary_2023_2025"]["combined_all"][m][f"+{h}m"]["auc_mean"]
        for m in ("logreg", "lgb")
        for h in HORIZONS_SHORT
    )
    go_pass = len(kept_lookbacks) >= 1 and best_auc_2325 > 0.515
    report["go_gate_pass"] = bool(go_pass)
    report["best_auc_2023_2025"] = round(float(best_auc_2325), 4)
    report["elapsed_sec"] = round(time.time() - t0, 2)

    with open(MODELS_DIR / f"academy02_smc_report_{variant}.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    oos_df = pd.concat(oos_rows, ignore_index=True)
    oos_df.to_parquet(MODELS_DIR / f"academy02_oos_preds_{variant}.parquet", index=False)

    # Update canonical if best on 2023-2025
    canon_rep = MODELS_DIR / "academy02_smc_report.json"
    is_best = True
    if canon_rep.exists():
        try:
            old = json.loads(canon_rep.read_text(encoding="utf-8"))
            is_best = best_auc_2325 >= float(old.get("best_auc_2023_2025", 0.0))
        except Exception:
            is_best = True

    if is_best:
        with open(canon_rep, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        oos_df.to_parquet(MODELS_DIR / "academy02_oos_preds.parquet", index=False)

        # Save frozen pre-2026 & pre-Nov2026 SMC bundles for ACADEMY-04
        for tag, cut_str in (("pre2026", "2026-01-01T00:00:00Z"), ("pre_nov2026", "2026-10-30T00:00:00Z")):
            cut_ts = int(pd.Timestamp(cut_str).timestamp()) - EMBARGO_SEC
            sp_c = make_cutoff_split(ts_5m, lbl_all["label_end_ts"], cut_ts + EMBARGO_SEC, cut_ts + 86400 * 100, EMBARGO_SEC, fit_frac=0.88)
            fi = np.flatnonzero(sp_c["fit_mask"] & eligible & is_event_bar)
            vi = np.flatnonzero(sp_c["val_mask"] & eligible)
            Xg = feat_df[groups["combined_all"]].to_numpy(dtype=np.float64)
            gres = _fit_eval_group(Xg, y_short, ret_short, fi, vi, vi[:10], seed=42)
            bundle = {
                "variant": variant,
                "train_cutoff_ts": cut_ts,
                "cols": list(groups["combined_all"]),
                "horizons": list(HORIZONS_SHORT),
                "scaler": gres["scaler"],
                "logreg": {hk: gres["logreg"][hk]["model"] for hk in gres["logreg"]},
                "lgb": {hk: gres["lgb"][hk]["model"] for hk in gres["lgb"]},
                "thr20_lgb": {hk: gres["lgb"][hk]["metrics"]["thr20"] for hk in gres["lgb"]},
                "thr20_lr": {hk: gres["logreg"][hk]["metrics"]["thr20"] for hk in gres["logreg"]},
            }
            with open(MODELS_DIR / f"academy02_smc_{tag}.pkl", "wb") as f:
                pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(
        f"=== ACADEMY-02 ({variant}) DONE in {report['elapsed_sec']}s | "
        f"kept={kept_lookbacks} | best_auc_2325={best_auc_2325:.4f} | GO={go_pass} | canon={is_best} ===",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("v1", "v2", "v3"), default="v1")
    args = parser.parse_args()
    run_academy02(variant=args.variant)


if __name__ == "__main__":
    main()
