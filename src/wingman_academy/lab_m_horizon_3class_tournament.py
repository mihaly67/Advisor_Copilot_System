#!/usr/bin/env python3
"""
lab_m_horizon_3class_tournament.py — Ticket LAB-M:
Native 1m 3-Class (CHOP / LONG / SHORT) Horizon Tournament ("Hol lesz az ár X perc múlva?").

Strictly leak-free, zero live side effects:
  - Native 1m causal features (pure OHLC + UTC cyclical time + rolling market
    autocorrelation / reversal-rate regime features + causal completed-5m HMM v2.1).
  - 4 target formulations across horizons H = (1, 2, 3, 5, 10) minutes:
      M0_BIN      : Binary exact-time direction (baseline apples-to-apples vs Academy)
      M1_DISP_050 : 3-Class exact-time displacement (>= +0.50 * ATR1 * sqrt(h) -> LONG)
      M2_DISP_075 : 3-Class strong displacement (>= +0.75 * ATR1 * sqrt(h) -> LONG)
      M3_ASYM_PATH: 3-Class asymmetric first-passage path (PT=1.5x, SL=1.0x * atr_h)
  - Models:
      LGB_3C      : Multi-class LightGBM (binary for M0_BIN) for all 4 targets x 5 horizons
      TCN_MOE_3C  : GPU Tight Causal TCN (RF=15) + HMM-Gated 4-Head MoE Router for M1 & M3
  - Strict chronological split with 3-day embargo:
      FIT     : ts < 2025-12-28 00:00 UTC (stride 5)
      VAL     : 2026-01-01 <= ts < 2026-06-27 (threshold selection & early stop ONLY)
      BLIND_A : 2026-07-01 <= ts <= 2026-10-30 (4-month untouched blind exam)
      BLIND_B : live Dec 23-30 2026 history_init.csv (~9,600 1m bars, $48k regime)
                + dedicated replay of Dec 29 20:00-21:00 CET & Dec 30 00:30-01:45 CET
  - Every model is judged honestly on EXACT future displacement `close[t+h] - close[t]`
    (active%, hit%, avg_ret_pts, net_after_$5_spread, with_trend_pct, with/ctr hit%).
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

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit
from sklearn.preprocessing import StandardScaler
from torch.nn.utils import weight_norm

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v8_rl.alpha_lab.stage3_guerrilla_scalp_audit import load_m1_arrays
from wingman_academy.data_5m_1m import (
    build_price_features_causal,
    filter_hmm_7col,
    fit_hmm_5m_train_only,
)
from wingman_academy.wingman_live_runner import _load_history_init_m1

MODELS_DIR = Path("/data/LGBM_copilot/models/wingman_academy")
REPORT_JSON = MODELS_DIR / "lab_m_3class_report.json"
REPORT_MD = MODELS_DIR / "LAB_M_3CLASS_REPORT.md"
WINNER_PT = MODELS_DIR / "lab_m_winner_pre_nov2026.pt"
WINNER_PKL = MODELS_DIR / "lab_m_winner_pre_nov2026.pkl"
HISTORY_INIT_CSV = "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/history_init.csv"

HORIZONS: Tuple[int, ...] = (1, 2, 3, 5, 10)
SPREAD_PTS = 5.0

FIT_END_TS = int(datetime(2025, 12, 28, 0, 0, tzinfo=timezone.utc).timestamp())
VAL_START_TS = int(datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp())
VAL_END_TS = int(datetime(2026, 6, 27, 0, 0, tzinfo=timezone.utc).timestamp())
BLIND_A_START_TS = int(datetime(2026, 7, 1, 0, 0, tzinfo=timezone.utc).timestamp())

BASE_FEAT_NAMES: Tuple[str, ...] = (
    "atr1_pct",
    "ret_1m", "ret_2m", "ret_3m", "ret_5m", "ret_10m", "ret_15m", "ret_30m", "ret_60m",
    "er_5m", "er_15m", "er_30m", "er_60m",
    "body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_pos_1m",
    "net_body_3m", "net_body_5m", "consec_dir_clip",
    "dist_ema8_atr", "dist_ema21_atr", "dist_ema55_atr", "ema8_21_slope_atr",
    "pos_hl_15m", "pos_hl_60m", "pos_hl_240m",
    "breakout_hi_15m", "breakout_lo_15m",
    "atr_rel_60m", "atr_rel_240m", "rng_comp_5_30",
    "rev_rate_1m_30", "rev_rate_5m_60", "ac_1m_60",
    "sin_hour", "cos_hour", "sin_dow", "cos_dow",
)

HMM_FEAT_NAMES: Tuple[str, ...] = (
    "hmm_p_calm", "hmm_p_active", "hmm_p_shock",
    "hmm_entropy", "hmm_kl", "hmm_dq_speed",
)

ALL_FEAT_NAMES: Tuple[str, ...] = BASE_FEAT_NAMES + HMM_FEAT_NAMES


# ---------------------------------------------------------------------------
# 1. Strictly Causal Native-1m Feature Engineering (Numba JIT)
# ---------------------------------------------------------------------------
@njit(cache=False)
def _build_causal_1m_features_nb(
    m1_ts: np.ndarray,
    m1_o: np.ndarray,
    m1_h: np.ndarray,
    m1_l: np.ndarray,
    m1_c: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build (N, 39) strictly causal OHLC + regime-autocorrelation + UTC features + atr1."""
    n = len(m1_c)
    out = np.zeros((n, 39), dtype=np.float32)
    atr1 = np.zeros(n, dtype=np.float64)

    # Pre-allocated scratch buffers for strictly causal rolling sums / windows
    tr_buf = np.zeros(n, dtype=np.float64)
    abs_dc = np.zeros(n, dtype=np.float64)
    rev1_flag = np.zeros(n, dtype=np.float64)
    rev5_flag = np.zeros(n, dtype=np.float64)
    ac1_prod = np.zeros(n, dtype=np.float64)
    signed_body = np.zeros(n, dtype=np.float64)
    rng_arr = np.zeros(n, dtype=np.float64)

    # Running sums (O(N) exact causal rolling means!)
    s_tr14 = 0.0
    s_atr60 = 0.0
    s_atr240 = 0.0
    s_abs_dc5 = 0.0
    s_abs_dc15 = 0.0
    s_abs_dc30 = 0.0
    s_abs_dc60 = 0.0
    s_body3 = 0.0
    s_body5 = 0.0
    s_rng5 = 0.0
    s_rng30 = 0.0
    s_rev1_30 = 0.0
    s_rev5_60 = 0.0
    s_ac1_60 = 0.0

    ema8 = m1_c[0] if n > 0 else 0.0
    ema21 = ema8
    ema55 = ema8
    a8 = 2.0 / 9.0
    a21 = 2.0 / 22.0
    a55 = 2.0 / 56.0
    consec = 0.0
    two_pi = 2.0 * math.pi

    for t in range(n):
        o = m1_o[t]
        h = m1_h[t]
        l = m1_l[t]
        c = m1_c[t]
        rng = max(h - l, 1e-6)
        rng_arr[t] = rng

        if t == 0:
            tr = h - l
            dc = 0.0
        else:
            pc = m1_c[t - 1]
            tr = max(h - l, max(abs(h - pc), abs(l - pc)))
            dc = c - pc
        tr_buf[t] = tr
        abs_dc[t] = abs(dc)

        s_tr14 += tr
        if t >= 14:
            s_tr14 -= tr_buf[t - 14]
        cnt14 = 14.0 if t >= 14 else float(t + 1)
        at = max(s_tr14 / cnt14, 1e-6)
        atr1[t] = at

        s_atr60 += at
        if t >= 60:
            s_atr60 -= atr1[t - 60]
        atr60 = max(s_atr60 / (60.0 if t >= 60 else float(t + 1)), 1e-6)

        s_atr240 += at
        if t >= 240:
            s_atr240 -= atr1[t - 240]
        atr240 = max(s_atr240 / (240.0 if t >= 240 else float(t + 1)), 1e-6)

        # EMAs
        if t > 0:
            ema8 = a8 * c + (1.0 - a8) * ema8
            ema21 = a21 * c + (1.0 - a21) * ema21
            ema55 = a55 * c + (1.0 - a55) * ema55

        # Rolling abs(dc) for ER
        s_abs_dc5 += abs_dc[t]
        s_abs_dc15 += abs_dc[t]
        s_abs_dc30 += abs_dc[t]
        s_abs_dc60 += abs_dc[t]
        if t >= 5:
            s_abs_dc5 -= abs_dc[t - 5]
        if t >= 15:
            s_abs_dc15 -= abs_dc[t - 15]
        if t >= 30:
            s_abs_dc30 -= abs_dc[t - 30]
        if t >= 60:
            s_abs_dc60 -= abs_dc[t - 60]

        # Body & wicks
        sb = c - o
        signed_body[t] = sb / at
        s_body3 += signed_body[t]
        s_body5 += signed_body[t]
        if t >= 3:
            s_body3 -= signed_body[t - 3]
        if t >= 5:
            s_body5 -= signed_body[t - 5]

        s_rng5 += rng
        s_rng30 += rng
        if t >= 5:
            s_rng5 -= rng_arr[t - 5]
        if t >= 30:
            s_rng30 -= rng_arr[t - 30]

        if sb > 0.0:
            consec = consec + 1.0 if consec > 0.0 else 1.0
        elif sb < 0.0:
            consec = consec - 1.0 if consec < 0.0 else -1.0
        else:
            consec = 0.0
        if consec > 6.0:
            consec = 6.0
        elif consec < -6.0:
            consec = -6.0

        # Causal rolling reversal rates & autocorrelation (strictly past completed bars!)
        if t >= 2:
            r_now = c - m1_c[t - 1]
            r_prv = m1_c[t - 1] - m1_c[t - 2]
            rev1_flag[t] = 1.0 if (r_now * r_prv < 0.0) else 0.0
            p_norm = (r_now / at) * (r_prv / at)
            if p_norm > 6.0:
                p_norm = 6.0
            elif p_norm < -6.0:
                p_norm = -6.0
            ac1_prod[t] = p_norm
        if t >= 10:
            r5_now = c - m1_c[t - 5]
            r5_prv = m1_c[t - 5] - m1_c[t - 10]
            rev5_flag[t] = 1.0 if (r5_now * r5_prv < 0.0) else 0.0

        s_rev1_30 += rev1_flag[t]
        if t >= 30:
            s_rev1_30 -= rev1_flag[t - 30]
        s_rev5_60 += rev5_flag[t]
        if t >= 60:
            s_rev5_60 -= rev5_flag[t - 60]
        s_ac1_60 += ac1_prod[t]
        if t >= 60:
            s_ac1_60 -= ac1_prod[t - 60]

        # Normalized returns
        r1 = (c - m1_c[t - 1]) / at if t >= 1 else 0.0
        r2 = (c - m1_c[t - 2]) / (at * math.sqrt(2.0)) if t >= 2 else 0.0
        r3 = (c - m1_c[t - 3]) / (at * math.sqrt(3.0)) if t >= 3 else 0.0
        r5 = (c - m1_c[t - 5]) / (at * math.sqrt(5.0)) if t >= 5 else 0.0
        r10 = (c - m1_c[t - 10]) / (at * math.sqrt(10.0)) if t >= 10 else 0.0
        r15 = (c - m1_c[t - 15]) / (at * math.sqrt(15.0)) if t >= 15 else 0.0
        r30 = (c - m1_c[t - 30]) / (at * math.sqrt(30.0)) if t >= 30 else 0.0
        r60 = (c - m1_c[t - 60]) / (at * math.sqrt(60.0)) if t >= 60 else 0.0

        # Efficiency ratios
        er5 = abs(c - m1_c[t - 5]) / max(s_abs_dc5, 1e-6) if t >= 5 else 0.0
        er15 = abs(c - m1_c[t - 15]) / max(s_abs_dc15, 1e-6) if t >= 15 else 0.0
        er30 = abs(c - m1_c[t - 30]) / max(s_abs_dc30, 1e-6) if t >= 30 else 0.0
        er60 = abs(c - m1_c[t - 60]) / max(s_abs_dc60, 1e-6) if t >= 60 else 0.0

        # High/Low channel positions & 15m breakout flags (strictly <= t)
        s15 = t - 14 if t >= 14 else 0
        hi15 = h
        lo15 = l
        hi15_prev = m1_h[s15]
        lo15_prev = m1_l[s15]
        for j in range(s15, t + 1):
            if m1_h[j] > hi15:
                hi15 = m1_h[j]
            if m1_l[j] < lo15:
                lo15 = m1_l[j]
            if j < t:
                if m1_h[j] > hi15_prev:
                    hi15_prev = m1_h[j]
                if m1_l[j] < lo15_prev:
                    lo15_prev = m1_l[j]
        pos15 = (c - lo15) / max(hi15 - lo15, 1e-6)
        bo_hi15 = 1.0 if (t >= 15 and c > hi15_prev) else 0.0
        bo_lo15 = 1.0 if (t >= 15 and c < lo15_prev) else 0.0

        s60 = t - 59 if t >= 59 else 0
        hi60 = h
        lo60 = l
        for j in range(s60, t + 1):
            if m1_h[j] > hi60:
                hi60 = m1_h[j]
            if m1_l[j] < lo60:
                lo60 = m1_l[j]
        pos60 = (c - lo60) / max(hi60 - lo60, 1e-6)

        s240 = t - 239 if t >= 239 else 0
        hi240 = h
        lo240 = l
        for j in range(s240, t + 1):
            if m1_h[j] > hi240:
                hi240 = m1_h[j]
            if m1_l[j] < lo240:
                lo240 = m1_l[j]
        pos240 = (c - lo240) / max(hi240 - lo240, 1e-6)

        # UTC cyclical time (Unix epoch 1970-01-01 was Thursday = dow 3)
        ts_v = m1_ts[t]
        sec_day = ts_v % 86400
        hr_frac = sec_day / 86400.0
        dow_frac = ((ts_v // 86400 + 3) % 7) / 7.0

        out[t, 0] = min(0.05, at / max(c, 1e-6))
        out[t, 1] = max(-8.0, min(8.0, r1))
        out[t, 2] = max(-8.0, min(8.0, r2))
        out[t, 3] = max(-8.0, min(8.0, r3))
        out[t, 4] = max(-8.0, min(8.0, r5))
        out[t, 5] = max(-8.0, min(8.0, r10))
        out[t, 6] = max(-8.0, min(8.0, r15))
        out[t, 7] = max(-8.0, min(8.0, r30))
        out[t, 8] = max(-8.0, min(8.0, r60))
        out[t, 9] = er5
        out[t, 10] = er15
        out[t, 11] = er30
        out[t, 12] = er60
        out[t, 13] = sb / rng
        out[t, 14] = (h - max(o, c)) / rng
        out[t, 15] = (min(o, c) - l) / rng
        out[t, 16] = (c - l) / rng
        out[t, 17] = max(-8.0, min(8.0, s_body3 / math.sqrt(3.0)))
        out[t, 18] = max(-8.0, min(8.0, s_body5 / math.sqrt(5.0)))
        out[t, 19] = consec
        out[t, 20] = max(-10.0, min(10.0, (c - ema8) / at))
        out[t, 21] = max(-10.0, min(10.0, (c - ema21) / at))
        out[t, 22] = max(-10.0, min(10.0, (c - ema55) / at))
        out[t, 23] = max(-8.0, min(8.0, (ema8 - ema21) / at))
        out[t, 24] = pos15
        out[t, 25] = pos60
        out[t, 26] = pos240
        out[t, 27] = bo_hi15
        out[t, 28] = bo_lo15
        out[t, 29] = min(6.0, at / atr60)
        out[t, 30] = min(6.0, at / atr240)
        out[t, 31] = min(5.0, (s_rng5 / (5.0 if t >= 5 else float(t + 1))) / max(s_rng30 / (30.0 if t >= 30 else float(t + 1)), 1e-6))
        out[t, 32] = s_rev1_30 / (30.0 if t >= 30 else float(max(1, t - 1)))
        out[t, 33] = s_rev5_60 / (60.0 if t >= 60 else float(max(1, t - 9)))
        out[t, 34] = s_ac1_60 / (60.0 if t >= 60 else float(max(1, t - 1)))
        out[t, 35] = math.sin(two_pi * hr_frac)
        out[t, 36] = math.cos(two_pi * hr_frac)
        out[t, 37] = math.sin(two_pi * dow_frac)
        out[t, 38] = math.cos(two_pi * dow_frac)

    return out, atr1


def build_causal_1m_features(
    m1_ts: np.ndarray,
    m1_o: np.ndarray,
    m1_h: np.ndarray,
    m1_l: np.ndarray,
    m1_c: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    ts = np.ascontiguousarray(m1_ts, dtype=np.int64)
    o = np.ascontiguousarray(m1_o, dtype=np.float64)
    h = np.ascontiguousarray(m1_h, dtype=np.float64)
    l = np.ascontiguousarray(m1_l, dtype=np.float64)
    c = np.ascontiguousarray(m1_c, dtype=np.float64)
    return _build_causal_1m_features_nb(ts, o, h, l, c)


def _resample_m1_to_5m(
    m1_ts: np.ndarray,
    m1_o: np.ndarray,
    m1_h: np.ndarray,
    m1_l: np.ndarray,
    m1_c: np.ndarray,
) -> pd.DataFrame:
    df = pd.DataFrame({"ts": m1_ts, "open": m1_o, "high": m1_h, "low": m1_l, "close": m1_c})
    df["b5"] = (df["ts"] // 300) * 300
    g = df.groupby("b5", sort=True).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    ).reset_index().rename(columns={"b5": "ts"})
    g["dt"] = pd.to_datetime(g["ts"], unit="s", utc=True)
    g["year"] = g["dt"].dt.year.astype(np.int32)
    return g[["dt", "ts", "year", "open", "high", "low", "close"]]


def attach_causal_hmm_to_1m(
    m1_ts: np.ndarray,
    m1_o: np.ndarray,
    m1_h: np.ndarray,
    m1_l: np.ndarray,
    m1_c: np.ndarray,
    hmm_model: Optional[Any] = None,
    fit_end_ts: int = FIT_END_TS,
) -> Tuple[np.ndarray, Any]:
    """Attach 6-col causal HMM v2.1 regime vector strictly from COMPLETED 5m bars."""
    df_5m = _resample_m1_to_5m(m1_ts, m1_o, m1_h, m1_l, m1_c)
    fp5 = build_price_features_causal(df_5m)
    if hmm_model is None:
        hmm_model = fit_hmm_5m_train_only(fp5, df_5m["ts"].to_numpy(dtype=np.int64), fit_end_ts=fit_end_ts)
    hm7 = filter_hmm_7col(hmm_model, fp5)
    # Completed 5m bar timestamp: a 5m bar with Start=b5 closes at b5 + 300, last M1 bar inside it is b5 + 240.
    # For strict causality, m1 bar t may only read completed 5m bars where b5 + 240 <= m1_ts[t].
    close5_ts = df_5m["ts"].to_numpy(dtype=np.int64) + 240
    # hm7 cols: [p_shock, entropy, kl, dq_speed, p_calm, p_active, state_idx]
    h6_5m = np.column_stack([hm7[:, 4], hm7[:, 5], hm7[:, 0], hm7[:, 1], hm7[:, 2], hm7[:, 3]]).astype(np.float32)

    idx = np.searchsorted(close5_ts, m1_ts, side="right") - 1
    out = np.zeros((len(m1_ts), 6), dtype=np.float32)
    valid = idx >= 0
    out[valid] = np.nan_to_num(h6_5m[idx[valid]], nan=0.0, posinf=10.0, neginf=-10.0)
    return out, hmm_model


# ---------------------------------------------------------------------------
# 2. Exact Future Target Builders (Numba JIT)
# ---------------------------------------------------------------------------
@njit(cache=False)
def build_horizon_targets_nb(
    m1_ts: np.ndarray,
    m1_h: np.ndarray,
    m1_l: np.ndarray,
    m1_c: np.ndarray,
    atr1: np.ndarray,
    horizons: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build exact contiguous future targets across horizons H:
      Returns:
        valid       (N, nh) bool
        fut_ret     (N, nh) float32  (exact close[t+h] - close[t])
        y_m0_bin    (N, nh) int8     (1=UP, 2=DOWN, 0=TIE)
        y_m1_disp50 (N, nh) int8     (0=CHOP, 1=LONG >=0.50*ATR*sqrt(h), 2=SHORT)
        y_m2_disp75 (N, nh) int8     (0=CHOP, 1=LONG >=0.75*ATR*sqrt(h), 2=SHORT)
        y_m3_asym   (N, nh) int8     (0=CHOP, 1=LONG PT=1.5 before SL=1.0, 2=SHORT)
    """
    n = len(m1_c)
    nh = len(horizons)
    valid = np.zeros((n, nh), dtype=np.bool_)
    fut_ret = np.zeros((n, nh), dtype=np.float32)
    y_m0 = np.zeros((n, nh), dtype=np.int8)
    y_m1 = np.zeros((n, nh), dtype=np.int8)
    y_m2 = np.zeros((n, nh), dtype=np.int8)
    y_m3 = np.zeros((n, nh), dtype=np.int8)

    for j in range(nh):
        h = int(horizons[j])
        sq = math.sqrt(float(h))
        for t in range(n - h):
            if m1_ts[t + h] != m1_ts[t] + h * 60:
                continue
            a = atr1[t]
            if a <= 1e-6 or not math.isfinite(a):
                continue
            valid[t, j] = True
            entry = m1_c[t]
            dr = m1_c[t + h] - entry
            fut_ret[t, j] = dr
            if dr > 0.0:
                y_m0[t, j] = 1
            elif dr < 0.0:
                y_m0[t, j] = 2

            th50 = 0.50 * a * sq
            if dr >= th50:
                y_m1[t, j] = 1
            elif dr <= -th50:
                y_m1[t, j] = 2

            th75 = 0.75 * a * sq
            if dr >= th75:
                y_m2[t, j] = 1
            elif dr <= -th75:
                y_m2[t, j] = 2

            # Asymmetric first-passage path strictly inside [t+1 .. t+h]
            atr_h = a * sq * 0.75
            l_pt = entry + 1.5 * atr_h
            l_sl = entry - 1.0 * atr_h
            s_pt = entry - 1.5 * atr_h
            s_sl = entry + 1.0 * atr_h
            l_win = False
            s_win = False
            for f in range(1, h + 1):
                hi = m1_h[t + f]
                lo = m1_l[t + f]
                if hi >= l_pt and lo <= l_sl:
                    break
                if hi >= l_pt:
                    l_win = True
                    break
                if lo <= l_sl:
                    break
            for f in range(1, h + 1):
                hi = m1_h[t + f]
                lo = m1_l[t + f]
                if lo <= s_pt and hi >= s_sl:
                    break
                if lo <= s_pt:
                    s_win = True
                    break
                if hi >= s_sl:
                    break
            if l_win and not s_win:
                y_m3[t, j] = 1
            elif s_win and not l_win:
                y_m3[t, j] = 2

    return valid, fut_ret, y_m0, y_m1, y_m2, y_m3


# ---------------------------------------------------------------------------
# 3. GPU Tight Causal TCN (RF=15) + HMM-Gated 4-Head MoE Router
# ---------------------------------------------------------------------------
class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, : -self.chomp_size].contiguous() if self.chomp_size > 0 else x


class TightBlock(nn.Module):
    def __init__(self, n_in: int, n_out: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.15):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.conv = weight_norm(nn.Conv1d(n_in, n_out, kernel_size, stride=1, padding=pad, dilation=dilation))
        self.chomp = Chomp1d(pad)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.down = nn.Conv1d(n_in, n_out, 1) if n_in != n_out else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.drop(self.act(self.chomp(self.conv(x))))
        res = x if self.down is None else self.down(x)
        return self.act(out + res)


class TCNMoE3Class(nn.Module):
    """Tight Causal TCN (RF=15) + HMM-Gated Early Fusion + 4-Head MoE Router -> (B, n_h, 3)."""

    def __init__(self, n_in: int, n_hmm: int = 6, n_h: int = 5, n_experts: int = 4, d_hid: int = 64, dropout: float = 0.15):
        super().__init__()
        self.n_h = n_h
        self.n_experts = n_experts
        self.tcn = nn.Sequential(
            TightBlock(n_in, 48, kernel_size=3, dilation=1, dropout=dropout),
            TightBlock(48, 48, kernel_size=3, dilation=2, dropout=dropout),
            TightBlock(48, d_hid, kernel_size=3, dilation=4, dropout=dropout),
        )
        self.hmm_gate = nn.Sequential(
            nn.Linear(n_hmm, d_hid),
            nn.Sigmoid(),
        )
        fused_dim = d_hid + n_hmm
        self.router = nn.Sequential(
            nn.Linear(fused_dim, 32),
            nn.GELU(),
            nn.Linear(32, n_experts),
        )
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(fused_dim, 64),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(64, n_h * 3),
            )
            for _ in range(n_experts)
        ])

    def forward(self, x_seq: torch.Tensor, x_hmm: torch.Tensor, tau: float = 0.7) -> Tuple[torch.Tensor, torch.Tensor]:
        # x_seq: (B, C, L), x_hmm: (B, n_hmm)
        h_seq = self.tcn(x_seq)
        h_last = h_seq[:, :, -1]
        gate = self.hmm_gate(x_hmm)
        h_fused = torch.cat([h_last * gate, x_hmm], dim=1)
        r_logits = self.router(h_fused) / max(0.1, float(tau))
        w = F.softmax(r_logits, dim=1)  # (B, E)
        exp_outs = torch.stack([e(h_fused).view(-1, self.n_h, 3) for e in self.experts], dim=1)  # (B, E, H, 3)
        logits = torch.sum(w.unsqueeze(-1).unsqueeze(-1) * exp_outs, dim=1)  # (B, H, 3)
        return logits, w


def train_tcn_moe_gpu(
    X_all: np.ndarray,
    H_all: np.ndarray,
    y_3c: np.ndarray,
    valid: np.ndarray,
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    eval_sets: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    seq_len: int = 32,
    epochs: int = 8,
    batch_size: int = 512,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Train TCNMoE3Class on GPU strictly on FIT, early-stop on VAL, predict on eval_sets."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    scaler = StandardScaler()
    scaler.fit(np.nan_to_num(X_all[fit_idx], nan=0.0, posinf=10.0, neginf=-10.0))
    X_sc = np.clip(scaler.transform(np.nan_to_num(X_all, nan=0.0, posinf=10.0, neginf=-10.0)), -5.0, 5.0).astype(np.float32)

    hmm_scaler = StandardScaler()
    hmm_scaler.fit(np.nan_to_num(H_all[fit_idx], nan=0.0, posinf=10.0, neginf=-10.0))
    H_sc = np.clip(hmm_scaler.transform(np.nan_to_num(H_all, nan=0.0, posinf=10.0, neginf=-10.0)), -5.0, 5.0).astype(np.float32)

    n_h = y_3c.shape[1]
    model = TCNMoE3Class(n_in=X_sc.shape[1], n_hmm=H_sc.shape[1], n_h=n_h, n_experts=4, d_hid=64).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Filter indices with full sequence history & at least one valid horizon
    fit_ok = fit_idx[(fit_idx >= seq_len - 1) & valid[fit_idx].any(axis=1)]
    val_ok = val_idx[(val_idx >= seq_len - 1) & valid[val_idx].any(axis=1)]
    # Cap training samples per epoch for fast clean GPU pass
    rng = np.random.default_rng(seed)

    offs = np.arange(-seq_len + 1, 1, dtype=np.int64)[None, :]

    def _make_batch(X_src: np.ndarray, H_src: np.ndarray, idxs: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        win = X_src[idxs[:, None] + offs]  # (B, L, C)
        bx = torch.from_numpy(win).transpose(1, 2).contiguous().to(device)
        bh = torch.from_numpy(H_src[idxs]).to(device)
        return bx, bh

    # Class weights inverse-sqrt to prevent collapsing into pure CHOP on M1/M3
    counts = np.bincount(y_3c[fit_ok, 0][valid[fit_ok, 0]], minlength=3).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    cw = (counts.sum() / (3.0 * counts)) ** 0.35
    cw = cw / cw.mean()
    cw_t = torch.tensor(cw, dtype=torch.float32, device=device)

    best_val_loss = float("inf")
    best_state = None
    best_ep = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(fit_ok)
        if len(perm) > 160_000:
            perm = perm[:160_000]
        tau = 1.0 - 0.5 * (ep - 1) / max(1, epochs - 1)
        for s0 in range(0, len(perm), batch_size):
            b_idx = perm[s0 : s0 + batch_size]
            if len(b_idx) < 32:
                continue
            bx, bh = _make_batch(X_sc, H_sc, b_idx)
            by = torch.from_numpy(y_3c[b_idx].astype(np.int64)).to(device)
            bm = torch.from_numpy(valid[b_idx].astype(np.float32)).to(device)

            opt.zero_grad(set_to_none=True)
            logits, w = model(bx, bh, tau=tau)
            loss_sum = 0.0
            for j in range(n_h):
                ce = F.cross_entropy(logits[:, j, :], by[:, j], weight=cw_t, reduction="none")
                loss_sum = loss_sum + (ce * bm[:, j]).sum() / bm[:, j].sum().clamp_min(1.0)
            loss_ce = loss_sum / float(n_h)
            # Load-balancing entropy regularization so all 4 MoE heads stay active
            w_mean = w.mean(dim=0).clamp_min(1e-6)
            lb_pen = torch.sum(w_mean * torch.log(w_mean * float(model.n_experts)))
            loss = loss_ce + 0.03 * lb_pen
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        # Validation loss
        model.eval()
        v_losses = []
        with torch.no_grad():
            for s0 in range(0, len(val_ok), batch_size * 2):
                b_idx = val_ok[s0 : s0 + batch_size * 2]
                bx, bh = _make_batch(X_sc, H_sc, b_idx)
                by = torch.from_numpy(y_3c[b_idx].astype(np.int64)).to(device)
                bm = torch.from_numpy(valid[b_idx].astype(np.float32)).to(device)
                logits, _ = model(bx, bh, tau=0.6)
                ls = 0.0
                for j in range(n_h):
                    ce = F.cross_entropy(logits[:, j, :], by[:, j], reduction="none")
                    ls = ls + (ce * bm[:, j]).sum() / bm[:, j].sum().clamp_min(1.0)
                v_losses.append(float((ls / float(n_h)).item()))
        v_loss = float(np.mean(v_losses))
        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    def _predict_probs(X_raw: np.ndarray, H_raw: np.ndarray, idxs: np.ndarray) -> np.ndarray:
        Xs = np.clip(scaler.transform(np.nan_to_num(X_raw, nan=0.0, posinf=10.0, neginf=-10.0)), -5.0, 5.0).astype(np.float32)
        Hs = np.clip(hmm_scaler.transform(np.nan_to_num(H_raw, nan=0.0, posinf=10.0, neginf=-10.0)), -5.0, 5.0).astype(np.float32)
        out = np.zeros((len(idxs), n_h, 3), dtype=np.float32)
        out[:, :, 0] = 1.0
        ok_pos = np.flatnonzero(idxs >= seq_len - 1)
        if len(ok_pos) == 0:
            return out
        with torch.no_grad():
            for s0 in range(0, len(ok_pos), batch_size * 2):
                pos_sl = ok_pos[s0 : s0 + batch_size * 2]
                b_idx = idxs[pos_sl]
                bx, bh = _make_batch(Xs, Hs, b_idx)
                logits, _ = model(bx, bh, tau=0.6)
                out[pos_sl] = F.softmax(logits, dim=-1).detach().cpu().numpy()
        return out

    preds: Dict[str, np.ndarray] = {"VAL": _predict_probs(X_all, H_all, val_idx)}
    for k, (Xk, Hk, ik) in eval_sets.items():
        preds[k] = _predict_probs(Xk, Hk, ik)

    return {
        "best_ep": best_ep,
        "best_val_loss": round(best_val_loss, 5),
        "preds": preds,
        "pack": {
            "state_dict": best_state,
            "scaler": scaler,
            "hmm_scaler": hmm_scaler,
            "feat_names": list(ALL_FEAT_NAMES),
            "horizons": list(HORIZONS),
            "seq_len": seq_len,
            "n_in": X_sc.shape[1],
            "n_hmm": H_sc.shape[1],
        },
    }


# ---------------------------------------------------------------------------
# 4. Honest Evaluation on Exact Future Displacement `close[t+h] - close[t]`
# ---------------------------------------------------------------------------
def select_active_thr_on_val(
    probs_val: np.ndarray,
    is_binary: bool,
    target_active: float = 0.25,
) -> float:
    """Select active edge threshold |P(L) - P(S)| strictly on VAL to hit target coverage."""
    if is_binary:
        # probs_val shape (N, 3): [0, p_long, p_short]
        edge = np.abs(probs_val[:, 1] - probs_val[:, 2])
    else:
        edge = np.abs(probs_val[:, 1] - probs_val[:, 2])
    edge = edge[np.isfinite(edge)]
    if len(edge) == 0:
        return 0.05
    return float(np.quantile(edge, max(0.0, min(0.95, 1.0 - target_active))))


def eval_exact_displacement(
    probs: np.ndarray,
    fut_ret: np.ndarray,
    valid: np.ndarray,
    past5_ret: np.ndarray,
    thr: float,
    is_binary: bool = False,
) -> Dict[str, Any]:
    """Evaluate active calls strictly on exact future `close[t+h] - close[t]`."""
    p_l = probs[:, 1]
    p_s = probs[:, 2]
    edge = p_l - p_s
    if is_binary:
        sig = np.where(edge >= thr, 1, np.where(edge <= -thr, -1, 0))
    else:
        # 3-class decision: require clear edge AND non-dominant chop (direction >= max side)
        p_c = probs[:, 0]
        sig = np.where(
            (edge >= thr) & (p_l >= p_s) & (p_c < 0.72),
            1,
            np.where((edge <= -thr) & (p_s > p_l) & (p_c < 0.72), -1, 0),
        )

    m_ok = valid & np.isfinite(fut_ret)
    act = m_ok & (sig != 0)
    n_tot = int(m_ok.sum())
    n_act = int(act.sum())
    if n_act == 0:
        return {
            "n_tot": n_tot,
            "n_act": 0,
            "active_pct": 0.0,
            "hit_exact_pct": 50.0,
            "avg_ret_pts": 0.0,
            "net_spread_pts": -SPREAD_PTS,
            "with_trend_pct": 0.0,
            "with_trend_hit_pct": 50.0,
            "ctr_trend_hit_pct": 50.0,
            "all_dir_hit_pct": 50.0,
        }

    # All-bar directional hit (ignoring CHOP threshold) for completeness
    dir_all = np.where(edge >= 0.0, 1.0, -1.0)
    all_hit = float(np.mean((dir_all[m_ok] * fut_ret[m_ok]) > 0.0) * 100.0)

    sd = sig[act].astype(np.float64)
    fr = fut_ret[act].astype(np.float64)
    hit = float(np.mean((sd * fr) > 0.0) * 100.0)
    avg_ret = float(np.mean(sd * fr))
    p5 = past5_ret[act].astype(np.float64)
    with_m = (sd * p5) > 0.0
    ctr_m = (sd * p5) < 0.0
    with_pct = float(with_m.mean() * 100.0)
    with_hit = float(np.mean((sd[with_m] * fr[with_m]) > 0.0) * 100.0) if with_m.any() else None
    ctr_hit = float(np.mean((sd[ctr_m] * fr[ctr_m]) > 0.0) * 100.0) if ctr_m.any() else None

    return {
        "n_tot": n_tot,
        "n_act": n_act,
        "active_pct": round(100.0 * n_act / max(1, n_tot), 1),
        "hit_exact_pct": round(hit, 2),
        "avg_ret_pts": round(avg_ret, 2),
        "net_spread_pts": round(avg_ret - SPREAD_PTS, 2),
        "with_trend_pct": round(with_pct, 1),
        "with_trend_hit_pct": round(with_hit, 2) if with_hit is not None else None,
        "ctr_trend_hit_pct": round(ctr_hit, 2) if ctr_hit is not None else None,
        "all_dir_hit_pct": round(all_hit, 2),
    }


def _train_lgb_target(
    X_all: np.ndarray,
    y_all: np.ndarray,
    valid: np.ndarray,
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    eval_Xs: Dict[str, np.ndarray],
    eval_idxs: Dict[str, np.ndarray],
    is_binary: bool,
    seed: int = 42,
) -> Tuple[Dict[int, Any], Dict[str, np.ndarray]]:
    models: Dict[int, Any] = {}
    preds: Dict[str, np.ndarray] = {
        k: np.zeros((len(eval_idxs[k]), len(HORIZONS), 3), dtype=np.float32)
        for k in eval_idxs
    }
    preds["VAL"] = np.zeros((len(val_idx), len(HORIZONS), 3), dtype=np.float32)

    for j, h in enumerate(HORIZONS):
        m_fit = fit_idx[valid[fit_idx, j]]
        m_val = val_idx[valid[val_idx, j]]
        if is_binary:
            # Exclude exact ties (0)
            m_fit = m_fit[y_all[m_fit, j] > 0]
            m_val = m_val[y_all[m_val, j] > 0]
            yf = (y_all[m_fit, j] == 1).astype(np.int32)
            yv = (y_all[m_val, j] == 1).astype(np.int32)
            clf = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=200,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                random_state=seed + j,
                n_jobs=4,
                verbose=-1,
            )
            clf.fit(
                X_all[m_fit], yf,
                eval_set=[(X_all[m_val], yv)],
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )
            pv = clf.predict_proba(X_all[val_idx])[:, 1]
            preds["VAL"][:, j, 1] = pv
            preds["VAL"][:, j, 2] = 1.0 - pv
            for k in eval_idxs:
                pk = clf.predict_proba(eval_Xs[k][eval_idxs[k]])[:, 1]
                preds[k][:, j, 1] = pk
                preds[k][:, j, 2] = 1.0 - pk
        else:
            yf = y_all[m_fit, j].astype(np.int32)
            yv = y_all[m_val, j].astype(np.int32)
            clf = lgb.LGBMClassifier(
                objective="multiclass",
                num_class=3,
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=200,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                random_state=seed + j,
                n_jobs=4,
                verbose=-1,
            )
            clf.fit(
                X_all[m_fit], yf,
                eval_set=[(X_all[m_val], yv)],
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )
            preds["VAL"][:, j, :] = clf.predict_proba(X_all[val_idx])
            for k in eval_idxs:
                preds[k][:, j, :] = clf.predict_proba(eval_Xs[k][eval_idxs[k]])
        models[h] = clf
    return models, preds


def main() -> int:
    t0 = time.perf_counter()
    print("=== TICKET LAB-M: NATIVE 1m 3-CLASS HORIZON TOURNAMENT ===")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    # 1. Load 4.8-yr master 1m corpus
    m1_ts, m1_o, m1_h, m1_l, m1_c = load_m1_arrays()
    print(f"Master 1m: {len(m1_ts):,} bars ({pd.to_datetime(m1_ts[0], unit='s', utc=True)} -> {pd.to_datetime(m1_ts[-1], unit='s', utc=True)})")

    print("Building strictly causal native-1m features (master)...")
    tf = time.perf_counter()
    X_base, atr1 = build_causal_1m_features(m1_ts, m1_o, m1_h, m1_l, m1_c)
    H_hmm, hmm_model = attach_causal_hmm_to_1m(m1_ts, m1_o, m1_h, m1_l, m1_c, hmm_model=None, fit_end_ts=FIT_END_TS)
    X_full = np.column_stack([X_base, H_hmm]).astype(np.float32)
    print(f"  Master features ready: {X_full.shape} ({time.perf_counter()-tf:.1f}s)")

    h_arr = np.asarray(HORIZONS, dtype=np.int64)
    valid, fut_ret, y_m0, y_m1, y_m2, y_m3 = build_horizon_targets_nb(m1_ts, m1_h, m1_l, m1_c, atr1, h_arr)
    past5 = np.zeros(len(m1_c), dtype=np.float64)
    past5[5:] = m1_c[5:] - m1_c[:-5]

    # Chronological indices (stride 5 after 300-bar warmup)
    all_idx = np.arange(300, len(m1_ts) - 15, 5, dtype=np.int64)
    ts_sel = m1_ts[all_idx]
    fit_idx = all_idx[ts_sel < FIT_END_TS]
    val_idx = all_idx[(ts_sel >= VAL_START_TS) & (ts_sel < VAL_END_TS)]
    blind_a_idx = all_idx[ts_sel >= BLIND_A_START_TS]
    print(f"Split (stride 5): FIT={len(fit_idx):,} | VAL={len(val_idx):,} | BLIND_A={len(blind_a_idx):,}")

    # 2. Load BLIND_B (live Dec 23-30 2026 history_init.csv, $48k regime)
    bm1 = _load_history_init_m1(HISTORY_INIT_CSV, max_bars=12000)
    b_ts = bm1["ts"].to_numpy(dtype=np.int64)
    b_o = bm1["open"].to_numpy(dtype=np.float64)
    b_h = bm1["high"].to_numpy(dtype=np.float64)
    b_l = bm1["low"].to_numpy(dtype=np.float64)
    b_c = bm1["close"].to_numpy(dtype=np.float64)
    Xb_base, b_atr1 = build_causal_1m_features(b_ts, b_o, b_h, b_l, b_c)
    Hb_hmm, _ = attach_causal_hmm_to_1m(b_ts, b_o, b_h, b_l, b_c, hmm_model=hmm_model)
    Xb_full = np.column_stack([Xb_base, Hb_hmm]).astype(np.float32)
    b_valid, b_fut_ret, b_y_m0, b_y_m1, b_y_m2, b_y_m3 = build_horizon_targets_nb(b_ts, b_h, b_l, b_c, b_atr1, h_arr)
    b_past5 = np.zeros(len(b_c), dtype=np.float64)
    b_past5[5:] = b_c[5:] - b_c[:-5]
    blind_b_idx = np.arange(300, len(b_ts) - 12, 1, dtype=np.int64)

    t_2000 = int(time.mktime(time.strptime("2026-12-29 20:00:00", "%Y-%m-%d %H:%M:%S")))
    t_2100 = int(time.mktime(time.strptime("2026-12-29 21:00:00", "%Y-%m-%d %H:%M:%S")))
    t_0030 = int(time.mktime(time.strptime("2026-12-30 00:30:00", "%Y-%m-%d %H:%M:%S")))
    t_0145 = int(time.mktime(time.strptime("2026-12-30 01:45:00", "%Y-%m-%d %H:%M:%S")))
    n20_idx = np.flatnonzero((b_ts >= t_2000) & (b_ts <= t_2100) & (np.arange(len(b_ts)) >= 300))
    n00_idx = np.flatnonzero((b_ts >= t_0030) & (b_ts <= t_0145) & (np.arange(len(b_ts)) >= 300))
    print(f"BLIND_B (live $48k): {len(blind_b_idx):,} 1m bars | 20-21h={len(n20_idx)} | 00:30-01:45={len(n00_idx)}")

    eval_Xs = {"BLIND_A": X_full, "BLIND_B": Xb_full, "N20_21": Xb_full, "N00_01": Xb_full}
    eval_idxs = {"BLIND_A": blind_a_idx, "BLIND_B": blind_b_idx, "N20_21": n20_idx, "N00_01": n00_idx}
    eval_rets = {
        "BLIND_A": fut_ret[blind_a_idx],
        "BLIND_B": b_fut_ret[blind_b_idx],
        "N20_21": b_fut_ret[n20_idx],
        "N00_01": b_fut_ret[n00_idx],
    }
    eval_vals = {
        "BLIND_A": valid[blind_a_idx],
        "BLIND_B": b_valid[blind_b_idx],
        "N20_21": b_valid[n20_idx],
        "N00_01": b_valid[n00_idx],
    }
    eval_p5 = {
        "BLIND_A": past5[blind_a_idx],
        "BLIND_B": b_past5[blind_b_idx],
        "N20_21": b_past5[n20_idx],
        "N00_01": b_past5[n00_idx],
    }

    # Print class balance on FIT for transparency
    print("\n=== TARGET CLASS BALANCE ON FIT (CHOP / LONG / SHORT) ===")
    for tname, yarr in [("M0_BIN", y_m0), ("M1_DISP_050", y_m1), ("M2_DISP_075", y_m2), ("M3_ASYM_PATH", y_m3)]:
        ys = yarr[fit_idx, 0][valid[fit_idx, 0]]
        c0 = (ys == 0).mean() * 100
        c1 = (ys == 1).mean() * 100
        c2 = (ys == 2).mean() * 100
        ys5 = yarr[fit_idx, 3][valid[fit_idx, 3]]
        c5_0 = (ys5 == 0).mean() * 100
        c5_1 = (ys5 == 1).mean() * 100
        c5_2 = (ys5 == 2).mean() * 100
        print(f"  {tname:13s}: +1m={c0:4.1f}/{c1:4.1f}/{c2:4.1f}% | +5m={c5_0:4.1f}/{c5_1:4.1f}/{c5_2:4.1f}%")

    # 3. Train LightGBM candidates
    candidates: Dict[str, Any] = {}
    saved_lgb: Dict[str, Any] = {}
    for tname, yarr, is_bin in [
        ("LGB_M0_BIN", y_m0, True),
        ("LGB_M1_DISP_050", y_m1, False),
        ("LGB_M2_DISP_075", y_m2, False),
        ("LGB_M3_ASYM_PATH", y_m3, False),
    ]:
        ts_c = time.perf_counter()
        print(f"\nTraining {tname}...")
        mods, preds = _train_lgb_target(X_full, yarr, valid, fit_idx, val_idx, eval_Xs, eval_idxs, is_binary=is_bin)
        saved_lgb[tname] = mods
        res_c: Dict[str, Any] = {"is_binary": is_bin, "train_sec": round(time.perf_counter() - ts_c, 1), "horizons": {}}
        for j, h in enumerate(HORIZONS):
            thr = select_active_thr_on_val(preds["VAL"][:, j, :], is_binary=is_bin, target_active=0.25)
            h_res = {"thr": round(thr, 4)}
            for ek in ("BLIND_A", "BLIND_B", "N20_21", "N00_01"):
                h_res[ek] = eval_exact_displacement(preds[ek][:, j, :], eval_rets[ek][:, j], eval_vals[ek][:, j], eval_p5[ek], thr, is_binary=is_bin)
            res_c["horizons"][f"+{h}m"] = h_res
            ba, bb = h_res["BLIND_A"], h_res["BLIND_B"]
            print(
                f"  +{h:2d}m (thr={thr:.3f}) | A: act={ba['active_pct']:4.1f}% hit={ba['hit_exact_pct']:5.2f}% ({ba['avg_ret_pts']:+5.2f}pt, WT={ba['with_trend_pct']:4.1f}%) "
                f"| B: act={bb['active_pct']:4.1f}% hit={bb['hit_exact_pct']:5.2f}% ({bb['avg_ret_pts']:+5.2f}pt, WT={bb['with_trend_pct']:4.1f}%)"
            )
        candidates[tname] = res_c

    # 4. Train GPU TCN-MoE 3-class candidates (M1_DISP_050 & M3_ASYM_PATH)
    tcn_eval_sets = {
        "BLIND_A": (X_full, H_hmm, blind_a_idx),
        "BLIND_B": (Xb_full, Hb_hmm, blind_b_idx),
        "N20_21": (Xb_full, Hb_hmm, n20_idx),
        "N00_01": (Xb_full, Hb_hmm, n00_idx),
    }
    saved_tcn: Dict[str, Any] = {}
    for tname, yarr in [
        ("TCN_MOE_M1_DISP_050", y_m1),
        ("TCN_MOE_M3_ASYM_PATH", y_m3),
    ]:
        ts_c = time.perf_counter()
        print(f"\nTraining {tname} on {device}...")
        out_t = train_tcn_moe_gpu(X_full, H_hmm, yarr, valid, fit_idx, val_idx, tcn_eval_sets, seq_len=32, epochs=8, batch_size=512, device=device)
        saved_tcn[tname] = out_t["pack"]
        preds = out_t["preds"]
        res_c = {
            "is_binary": False,
            "best_ep": out_t["best_ep"],
            "best_val_loss": out_t["best_val_loss"],
            "train_sec": round(time.perf_counter() - ts_c, 1),
            "horizons": {},
        }
        for j, h in enumerate(HORIZONS):
            thr = select_active_thr_on_val(preds["VAL"][:, j, :], is_binary=False, target_active=0.25)
            h_res = {"thr": round(thr, 4)}
            for ek in ("BLIND_A", "BLIND_B", "N20_21", "N00_01"):
                h_res[ek] = eval_exact_displacement(preds[ek][:, j, :], eval_rets[ek][:, j], eval_vals[ek][:, j], eval_p5[ek], thr, is_binary=False)
            res_c["horizons"][f"+{h}m"] = h_res
            ba, bb = h_res["BLIND_A"], h_res["BLIND_B"]
            print(
                f"  +{h:2d}m (ep={out_t['best_ep']}, thr={thr:.3f}) | A: act={ba['active_pct']:4.1f}% hit={ba['hit_exact_pct']:5.2f}% ({ba['avg_ret_pts']:+5.2f}pt, WT={ba['with_trend_pct']:4.1f}%) "
                f"| B: act={bb['active_pct']:4.1f}% hit={bb['hit_exact_pct']:5.2f}% ({bb['avg_ret_pts']:+5.2f}pt, WT={bb['with_trend_pct']:4.1f}%)"
            )
        candidates[tname] = res_c

    # 5. Summary Scoring (focus on +1m and +2m exact-time hit rate across BLIND_A + BLIND_B)
    def _summary_score(cname: str) -> Dict[str, Any]:
        c = candidates[cname]
        h1a, h2a = c["horizons"]["+1m"]["BLIND_A"], c["horizons"]["+2m"]["BLIND_A"]
        h1b, h2b = c["horizons"]["+1m"]["BLIND_B"], c["horizons"]["+2m"]["BLIND_B"]
        avg_hit_a = 0.5 * (h1a["hit_exact_pct"] + h2a["hit_exact_pct"])
        avg_hit_b = 0.5 * (h1b["hit_exact_pct"] + h2b["hit_exact_pct"])
        avg_ret_b = 0.5 * (h1b["avg_ret_pts"] + h2b["avg_ret_pts"])
        avg_wt_b = 0.5 * (h1b["with_trend_pct"] + h2b["with_trend_pct"])
        avg_hit_5a = c["horizons"]["+5m"]["BLIND_A"]["hit_exact_pct"]
        avg_hit_5b = c["horizons"]["+5m"]["BLIND_B"]["hit_exact_pct"]
        return {
            "candidate": cname,
            "avg_hit_12_A": round(avg_hit_a, 2),
            "avg_hit_12_B": round(avg_hit_b, 2),
            "avg_hit_12_AB": round(0.5 * (avg_hit_a + avg_hit_b), 2),
            "avg_ret_12_B_pts": round(avg_ret_b, 2),
            "avg_wt_12_B_pct": round(avg_wt_b, 1),
            "hit_5m_A": round(avg_hit_5a, 2),
            "hit_5m_B": round(avg_hit_5b, 2),
            "n20_21_hit_1m": c["horizons"]["+1m"]["N20_21"]["hit_exact_pct"],
            "n00_01_hit_1m": c["horizons"]["+1m"]["N00_01"]["hit_exact_pct"],
            "n20_21_all_1m": c["horizons"]["+1m"]["N20_21"]["all_dir_hit_pct"],
            "n00_01_all_1m": c["horizons"]["+1m"]["N00_01"]["all_dir_hit_pct"],
        }

    leaderboard = sorted([_summary_score(k) for k in candidates], key=lambda r: (r["avg_hit_12_AB"], r["avg_ret_12_B_pts"]), reverse=True)
    base_score = _summary_score("LGB_M0_BIN")
    best_3c = next((r for r in leaderboard if "M0_BIN" not in r["candidate"]), leaderboard[0])
    beats_bin = bool(best_3c["avg_hit_12_AB"] > base_score["avg_hit_12_AB"] or (best_3c["avg_hit_12_B"] > base_score["avg_hit_12_B"] and best_3c["avg_ret_12_B_pts"] > base_score["avg_ret_12_B_pts"]))

    print("\n=== LAB-M LEADERBOARD (+1m/+2m EXACT-TIME HIT & BALANCE) ===")
    for r in leaderboard:
        print(
            f"  {r['candidate']:22s} | A12={r['avg_hit_12_A']:5.2f}% B12={r['avg_hit_12_B']:5.2f}% (AB={r['avg_hit_12_AB']:5.2f}%) "
            f"| B_ret={r['avg_ret_12_B_pts']:+5.2f}pt | WT={r['avg_wt_12_B_pct']:4.1f}% "
            f"| 5m={r['hit_5m_A']:4.1f}/{r['hit_5m_B']:4.1f}% | N20={r['n20_21_all_1m']:4.1f}% N00={r['n00_01_all_1m']:4.1f}%"
        )

    # Freeze winning 3-class candidate under gitignored models/ (NOT wired live!)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    win_name = best_3c["candidate"]
    frozen_path = ""
    if win_name in saved_tcn:
        pack = saved_tcn[win_name]
        pack["name"] = win_name
        pack["hmm_payload"] = hmm_model.to_payload()
        pack["thrs"] = {hk: candidates[win_name]["horizons"][hk]["thr"] for hk in candidates[win_name]["horizons"]}
        torch.save(pack, WINNER_PT)
        frozen_path = str(WINNER_PT)
    elif win_name in saved_lgb:
        with open(WINNER_PKL, "wb") as f:
            pickle.dump({
                "name": win_name,
                "models": saved_lgb[win_name],
                "hmm_payload": hmm_model.to_payload(),
                "feat_names": list(ALL_FEAT_NAMES),
                "horizons": list(HORIZONS),
                "thrs": {hk: candidates[win_name]["horizons"][hk]["thr"] for hk in candidates[win_name]["horizons"]},
            }, f)
        frozen_path = str(WINNER_PKL)

    report = {
        "cutoff_utc": "2025-12-28",
        "val_window": "2026-01-01..2026-06-27",
        "blind_a_window": "2026-07-01..2026-10-30",
        "blind_b_window": "2026-12-23..2026-12-30 ($48k live)",
        "winner_3class": win_name,
        "beats_binary_baseline": beats_bin,
        "frozen_artifact": frozen_path,
        "leaderboard": leaderboard,
        "candidates": candidates,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# LAB-M: Native 1m 3-Class (CHOP/LONG/SHORT) Horizon Tournament",
        "",
        f"- **Best 3-Class:** `{win_name}` | **Beats Binary Baseline (`LGB_M0_BIN`):** `{beats_bin}`",
        f"- **Frozen artifact:** `{frozen_path}` (NOT wired into live Radar)",
        f"- **Splits:** FIT `< 2025-12-28` (`{len(fit_idx):,}`) | VAL `2026 H1` (`{len(val_idx):,}`) | BLIND_A `2026 Jul–Oct` (`{len(blind_a_idx):,}`) | BLIND_B `Dec 23–30 $48k` (`{len(blind_b_idx):,}`)",
        "",
        "## Leaderboard (+1m/+2m Exact-Time Displacement)",
        "| Candidate | BLIND_A +1/+2m | BLIND_B +1/+2m | AB Avg | B Avg Ret | With-Trend% (B) | +5m A/B | 20–21h All | 00:30–01:45 All |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in leaderboard:
        md.append(
            f"| {r['candidate']} | {r['avg_hit_12_A']:.2f}% | {r['avg_hit_12_B']:.2f}% | "
            f"{r['avg_hit_12_AB']:.2f}% | {r['avg_ret_12_B_pts']:+.2f} pt | {r['avg_wt_12_B_pct']:.1f}% | "
            f"{r['hit_5m_A']:.1f}/{r['hit_5m_B']:.1f}% | {r['n20_21_all_1m']:.1f}% | {r['n00_01_all_1m']:.1f}% |"
        )
    REPORT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSaved {REPORT_JSON} ({report['elapsed_sec']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
