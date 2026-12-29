#!/usr/bin/env python3
"""
lab_j_radar_4th_pillar_benchmark.py — LAB-J: 4th Radar Pillar Survey & Leak-Free GPU Tournament.

Tests 4 orthogonal prediction architectures sourced from `/data/ml`, `/data/Brain`, and RAG,
all enriched with strictly causal intra-bar `1-minute` microstructure (`[close_ts - 60m .. close_ts]`)
that the existing `5m TCN v3` and `5m Causal SMC v1` never saw:
  - C1: GAF_CNN_2D               (Gramian Angular Field GASF+GADF 2D Phase-Correlation CNN)
  - C2: TIMESNET_FFT_2DCNN       (2D-FFT Multi-Periodicity Inception 2D-CNN)
  - C3: PATCH_ITRANSFORMER       (PatchTST temporal + iTransformer cross-variate attention)
  - C4: AFML_TRIPLE_BARRIER_MICRO (López de Prado First-Passage Triple-Barrier + Trend-Scanning + 1m Micro LGBM)

Strict rules:
  - 4 blind expanding walk-forward years (2023-2026), 3-day purge+embargo (`EMBARGO_SEC = 259,200s`).
  - Winner selection strictly on `2023-2025` (`2026` kept 100% blind!).
  - Strict non-interference: touches ZERO live trading/panel files.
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
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit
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
    build_price_features_causal,
    compute_atr_array,
    compute_exact_1m_labels,
    load_5m_and_1m,
    make_cutoff_split,
    make_expanding_splits,
)

SEQ_1M_LEN = 60
WARMUP_5M = 60
N_MICRO_FEATS = 28

MICRO_COL_NAMES: Tuple[str, ...] = (
    "m1_pos_hi_5m",
    "m1_pos_lo_5m",
    "m1_hi_minus_lo_ord",
    "m1_first3m_ret_atr",
    "m1_last2m_ret_atr",
    "m1_intra5m_rev",
    "m1_last1m_ret_atr",
    "m1_last1m_wick_imb",
    "m1_last2m_wick_imb",
    "m1_tstat_3m",
    "m1_tstat_5m",
    "m1_tstat_10m",
    "m1_tstat_15m",
    "m1_tstat_30m",
    "m1_tstat_60m",
    "m1_rv5_over_rv30",
    "m1_bp_jump_15m",
    "m1_skew_15m",
    "m1_kurt_15m",
    "m1_er_5m",
    "m1_er_15m",
    "m1_er_60m",
    "m1_ent_15m",
    "m1_ent_60m",
    "m1_cusum_pos_15m",
    "m1_cusum_neg_15m",
    "m1_pos_rng_15m",
    "m1_pos_rng_60m",
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Strictly Causal Numba 1m Alignment, Sequence Builder, Micro-Physics & TB Labels
# ---------------------------------------------------------------------------
@njit(cache=False)
def map_causal_m1_end_idxs(
    bar_ts: np.ndarray,
    bar_sec: int,
    m1_ts: np.ndarray,
    seq_len: int = 60,
    max_span_sec: int = 4500,
) -> np.ndarray:
    """For each 5m bar `i`, return latest closed 1m index `k` with `m1_ts[k] + 60 <= bar_ts[i] + bar_sec`."""
    n = len(bar_ts)
    m = len(m1_ts)
    out = np.full(n, -1, dtype=np.int64)
    p = 0
    for i in range(n):
        close_ts = bar_ts[i] + bar_sec
        limit_ts = close_ts - 60
        while p < m and m1_ts[p] <= limit_ts:
            p += 1
        k = p - 1
        if k >= seq_len - 1:
            span = m1_ts[k] - m1_ts[k - seq_len + 1]
            if 0 <= span <= max_span_sec:
                out[i] = k
    return out


@njit(cache=False)
def compute_triple_barrier_targets_nb(
    bar_ts: np.ndarray,
    bar_close: np.ndarray,
    bar_atr: np.ndarray,
    m1_ts: np.ndarray,
    m1_o: np.ndarray,
    m1_h: np.ndarray,
    m1_l: np.ndarray,
    m1_c: np.ndarray,
    bar_sec: int,
    horizons: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric First-Passage Triple-Barrier targets strictly inside `[close_ts, close_ts + h*60]`."""
    n = len(bar_ts)
    nh = len(horizons)
    m = len(m1_ts)
    y_tb = np.full((n, nh), 0.5, dtype=np.float32)
    valid = np.zeros((n, nh), dtype=np.bool_)

    p = 0
    for i in range(n):
        close_ts = bar_ts[i] + bar_sec
        while p < m and m1_ts[p] < close_ts:
            p += 1
        c0 = bar_close[i]
        b_pts = 0.35 * bar_atr[i]
        if b_pts < 8.0 or not np.isfinite(b_pts):
            b_pts = 8.0
        up_lvl = c0 + b_pts
        dn_lvl = c0 - b_pts

        for j in range(nh):
            h_min = horizons[j]
            end_k = p + h_min - 1
            if end_k >= m:
                continue
            if m1_ts[p] > close_ts + 60 or m1_ts[end_k] > close_ts + h_min * 60:
                continue
            decided = False
            lbl = 0.5
            for k in range(p, end_k + 1):
                hit_up = m1_h[k] >= up_lvl
                hit_dn = m1_l[k] <= dn_lvl
                if hit_up and not hit_dn:
                    lbl = 1.0
                    decided = True
                    break
                if hit_dn and not hit_up:
                    lbl = 0.0
                    decided = True
                    break
                if hit_up and hit_dn:
                    lbl = 1.0 if m1_c[k] >= m1_o[k] else 0.0
                    decided = True
                    break
            if not decided:
                lbl = 1.0 if m1_c[end_k] > c0 else 0.0
            y_tb[i, j] = lbl
            valid[i, j] = True
    return y_tb, valid


@njit(cache=False)
def _ols_tstat(arr: np.ndarray, start: int, length: int) -> float:
    if length < 3:
        return 0.0
    xm = 0.5 * (length - 1.0)
    ym = 0.0
    for q in range(length):
        ym += arr[start + q]
    ym /= length
    sxx = 0.0
    sxy = 0.0
    for q in range(length):
        dx = q - xm
        dy = arr[start + q] - ym
        sxx += dx * dx
        sxy += dx * dy
    if sxx <= 1e-12:
        return 0.0
    beta = sxy / sxx
    sse = 0.0
    for q in range(length):
        pred = ym + beta * (q - xm)
        err = arr[start + q] - pred
        sse += err * err
    denom = max(length - 2, 1)
    s2 = sse / denom
    se = math.sqrt(s2 / sxx) if s2 > 1e-12 else 0.0
    if se <= 1e-12:
        return 0.0
    t = beta / se
    if t > 8.0:
        return 8.0
    if t < -8.0:
        return -8.0
    return t


@njit(cache=False)
def _shannon_entropy_rets(rets: np.ndarray, start: int, length: int, scale: float) -> float:
    if length < 4 or scale <= 1e-9:
        return 0.5
    bins = np.zeros(8, dtype=np.int32)
    edges = np.array([-2.0, -1.0, -0.4, 0.0, 0.4, 1.0, 2.0])
    for q in range(length):
        z = rets[start + q] / scale
        bi = 7
        for e in range(7):
            if z < edges[e]:
                bi = e
                break
        bins[bi] += 1
    ent = 0.0
    inv_n = 1.0 / length
    for b in range(8):
        if bins[b] > 0:
            pb = bins[b] * inv_n
            ent -= pb * math.log(pb)
    return ent / math.log(8.0)


@njit(cache=False)
def build_1m_micro_features_nb(
    m1_o: np.ndarray,
    m1_h: np.ndarray,
    m1_l: np.ndarray,
    m1_c: np.ndarray,
    end_idxs: np.ndarray,
    atr_5m: np.ndarray,
) -> np.ndarray:
    """Strictly causal 28 intra-bar 1m micro-physics + AFML Trend-Scanning features."""
    n = len(end_idxs)
    out = np.zeros((n, 28), dtype=np.float32)
    rets = np.empty(60, dtype=np.float64)
    cl = np.empty(60, dtype=np.float64)

    for i in range(n):
        k = end_idxs[i]
        if k < 59:
            continue
        s0 = k - 59
        a5 = atr_5m[i]
        if not np.isfinite(a5) or a5 <= 1e-6:
            a5 = 50.0
        a1_sum = 0.0
        for q in range(60):
            idx = s0 + q
            cl[q] = m1_c[idx]
            a1_sum += max(m1_h[idx] - m1_l[idx], 1e-6)
            if q > 0:
                rets[q] = m1_c[idx] - m1_c[idx - 1]
            else:
                rets[q] = m1_c[idx] - m1_o[idx]
        a1 = max(a1_sum / 60.0, 1e-6)

        # 0..8: Intra-5m bar timing (last 5 closed 1m bars = q=55..59)
        pos_hi = 0
        pos_lo = 0
        hi5 = -1e18
        lo5 = 1e18
        for q in range(5):
            idx = s0 + 55 + q
            if m1_h[idx] > hi5:
                hi5 = m1_h[idx]
                pos_hi = q
            if m1_l[idx] < lo5:
                lo5 = m1_l[idx]
                pos_lo = q
        first3 = (m1_c[s0 + 57] - m1_o[s0 + 55]) / a5
        last2 = (m1_c[s0 + 59] - m1_o[s0 + 58]) / a5
        last1 = (m1_c[s0 + 59] - m1_o[s0 + 59]) / a1
        br59 = max(m1_h[s0 + 59] - m1_l[s0 + 59], 1e-6)
        wi59 = ((min(m1_o[s0 + 59], m1_c[s0 + 59]) - m1_l[s0 + 59]) - (m1_h[s0 + 59] - max(m1_o[s0 + 59], m1_c[s0 + 59]))) / br59
        br58 = max(m1_h[s0 + 58] - m1_l[s0 + 58], 1e-6)
        wi58 = ((min(m1_o[s0 + 58], m1_c[s0 + 58]) - m1_l[s0 + 58]) - (m1_h[s0 + 58] - max(m1_o[s0 + 58], m1_c[s0 + 58]))) / br58

        out[i, 0] = pos_hi / 4.0
        out[i, 1] = pos_lo / 4.0
        out[i, 2] = (pos_hi - pos_lo) / 4.0
        out[i, 3] = max(-5.0, min(5.0, first3))
        out[i, 4] = max(-5.0, min(5.0, last2))
        out[i, 5] = max(-5.0, min(5.0, last2 - first3))
        out[i, 6] = max(-5.0, min(5.0, last1))
        out[i, 7] = wi59
        out[i, 8] = 0.5 * (wi59 + wi58)

        # 9..14: Multi-scale OLS Trend-Scanning t-stats
        out[i, 9] = _ols_tstat(cl, 57, 3)
        out[i, 10] = _ols_tstat(cl, 55, 5)
        out[i, 11] = _ols_tstat(cl, 50, 10)
        out[i, 12] = _ols_tstat(cl, 45, 15)
        out[i, 13] = _ols_tstat(cl, 30, 30)
        out[i, 14] = _ols_tstat(cl, 0, 60)

        # 15..21: Realized vol ratio, bipower jump ratio, skew/kurt, multi-scale ER
        rv5 = 0.0
        for q in range(55, 60):
            rv5 += rets[q] * rets[q]
        rv30 = 0.0
        for q in range(30, 60):
            rv30 += rets[q] * rets[q]
        rv5_m = rv5 / 5.0
        rv30_m = rv30 / 30.0
        out[i, 15] = min(5.0, math.sqrt((rv5_m + 1e-9) / (rv30_m + 1e-9)))

        rv15 = 0.0
        bv15 = 0.0
        m1_r = 0.0
        for q in range(45, 60):
            r = rets[q]
            rv15 += r * r
            m1_r += r
            if q > 45:
                bv15 += abs(r) * abs(rets[q - 1])
        bv15 *= (math.pi * 0.5)
        jump_r = max(0.0, (rv15 - bv15) / (rv15 + 1e-9)) if rv15 > 1e-9 else 0.0
        out[i, 16] = min(1.0, jump_r)

        m1_r /= 15.0
        s2 = 0.0
        s3 = 0.0
        s4 = 0.0
        for q in range(45, 60):
            d = rets[q] - m1_r
            d2 = d * d
            s2 += d2
            s3 += d2 * d
            s4 += d2 * d2
        s2 /= 15.0
        sd = math.sqrt(s2) if s2 > 1e-12 else 0.0
        if sd > 1e-9:
            out[i, 17] = max(-5.0, min(5.0, (s3 / 15.0) / (sd * sd * sd)))
            out[i, 18] = max(0.0, min(10.0, (s4 / 15.0) / (s2 * s2)))
        else:
            out[i, 17] = 0.0
            out[i, 18] = 3.0

        # ER 5m, 15m, 60m
        p5 = 0.0
        for q in range(55, 60):
            p5 += abs(rets[q])
        p15 = 0.0
        for q in range(45, 60):
            p15 += abs(rets[q])
        p60 = 0.0
        for q in range(1, 60):
            p60 += abs(rets[q])
        out[i, 19] = abs(cl[59] - cl[55]) / (p5 + 1e-9)
        out[i, 20] = abs(cl[59] - cl[45]) / (p15 + 1e-9)
        out[i, 21] = abs(cl[59] - cl[0]) / (p60 + 1e-9)

        # 22..27: Entropy, CUSUM shock counts, range positions
        out[i, 22] = _shannon_entropy_rets(rets, 45, 15, a1)
        out[i, 23] = _shannon_entropy_rets(rets, 0, 60, a1)

        s_pos = 0.0
        s_neg = 0.0
        c_pos = 0
        c_neg = 0
        thr_c = 1.2 * a1
        for q in range(45, 60):
            r = rets[q]
            s_pos = max(0.0, s_pos + r)
            s_neg = min(0.0, s_neg + r)
            if s_pos >= thr_c:
                c_pos += 1
                s_pos = 0.0
            if s_neg <= -thr_c:
                c_neg += 1
                s_neg = 0.0
        out[i, 24] = min(1.0, c_pos / 6.0)
        out[i, 25] = min(1.0, c_neg / 6.0)

        h15 = -1e18
        l15 = 1e18
        h60 = -1e18
        l60 = 1e18
        for q in range(60):
            idx = s0 + q
            if m1_h[idx] > h60:
                h60 = m1_h[idx]
            if m1_l[idx] < l60:
                l60 = m1_l[idx]
            if q >= 45:
                if m1_h[idx] > h15:
                    h15 = m1_h[idx]
                if m1_l[idx] < l15:
                    l15 = m1_l[idx]
        out[i, 26] = (cl[59] - l15) / max(h15 - l15, 1e-6)
        out[i, 27] = (cl[59] - l60) / max(h60 - l60, 1e-6)

    return out


@njit(cache=False)
def build_1m_seq_batch_nb(
    m1_o: np.ndarray,
    m1_h: np.ndarray,
    m1_l: np.ndarray,
    m1_c: np.ndarray,
    end_idxs: np.ndarray,
    sel: np.ndarray,
) -> np.ndarray:
    """On-the-fly causal `(B, 6, 60)` 1m microstructure sequence tensor."""
    b = len(sel)
    out = np.zeros((b, 6, 60), dtype=np.float32)
    alpha = 2.0 / 9.0  # EMA8

    for bi in range(b):
        k = end_idxs[sel[bi]]
        if k < 59:
            continue
        s0 = k - 59
        c_mean = 0.0
        a1_sum = 0.0
        for q in range(60):
            idx = s0 + q
            c_mean += m1_c[idx]
            a1_sum += max(m1_h[idx] - m1_l[idx], 1e-6)
        c_mean /= 60.0
        a1 = max(a1_sum / 60.0, 1e-6)

        c_var = 0.0
        for q in range(60):
            dc = m1_c[s0 + q] - c_mean
            c_var += dc * dc
        c_std = math.sqrt(c_var / 60.0)
        if c_std < a1 * 0.25:
            c_std = a1 * 0.25

        ema = m1_c[s0]
        cum_p = 0.0
        max_abs_cum = 1e-6
        tmp_cum = np.empty(60, dtype=np.float64)
        for q in range(60):
            idx = s0 + q
            oi = m1_o[idx]
            hi = m1_h[idx]
            li = m1_l[idx]
            ci = m1_c[idx]
            rng = max(hi - li, 1e-6)
            if q > 0:
                ema = alpha * ci + (1.0 - alpha) * ema
            z_c = (ci - c_mean) / c_std
            out[bi, 0, q] = max(-5.0, min(5.0, z_c))
            out[bi, 1, q] = max(-5.0, min(5.0, (ci - oi) / a1))
            wi = ((min(oi, ci) - li) - (hi - max(oi, ci))) / rng
            out[bi, 2, q] = wi
            out[bi, 3, q] = min(6.0, rng / a1)
            out[bi, 4, q] = max(-5.0, min(5.0, (ci - ema) / a1))
            cum_p += (ci - oi) / rng
            tmp_cum[q] = cum_p
            if abs(cum_p) > max_abs_cum:
                max_abs_cum = abs(cum_p)
        inv_c = 1.0 / max_abs_cum
        for q in range(60):
            out[bi, 5, q] = tmp_cum[q] * inv_c
    return out


# ---------------------------------------------------------------------------
# 3 Neural Architectures (C1 GAF-CNN, C2 TimesNet-FFT, C3 Patch-iTransformer)
# ---------------------------------------------------------------------------
def compute_gaf_tensor_torch(x_seq3: torch.Tensor) -> torch.Tensor:
    """Compute exact GASF + GADF `(B, 6, W, W)` from `(B, 3, W)` causal series."""
    lo = x_seq3.amin(dim=-1, keepdim=True)
    hi = x_seq3.amax(dim=-1, keepdim=True)
    span = (hi - lo).clamp_min(1e-6)
    xn = (2.0 * (x_seq3 - lo) / span - 1.0).clamp(-0.999, 0.999)
    sn = torch.sqrt((1.0 - xn * xn).clamp_min(1e-6))
    # GASF: cos(phi_i + phi_j) = x_i x_j - s_i s_j
    gasf = xn.unsqueeze(-1) * xn.unsqueeze(-2) - sn.unsqueeze(-1) * sn.unsqueeze(-2)
    # GADF: sin(phi_i - phi_j) = s_i x_j - x_i s_j
    gadf = sn.unsqueeze(-1) * xn.unsqueeze(-2) - xn.unsqueeze(-1) * sn.unsqueeze(-2)
    return torch.cat([gasf, gadf], dim=1)


class ResBlock2D(nn.Module):
    def __init__(self, ch_in: int, ch_out: int, stride: int = 1):
        super().__init__()
        self.c1 = nn.Conv2d(ch_in, ch_out, 3, stride=stride, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch_out)
        self.c2 = nn.Conv2d(ch_out, ch_out, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch_out)
        self.skip = (
            nn.Sequential(nn.Conv2d(ch_in, ch_out, 1, stride=stride, bias=False), nn.BatchNorm2d(ch_out))
            if (ch_in != ch_out or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return F.gelu(h + self.skip(x))


class GAFResCNN2D(nn.Module):
    """C1: Gramian Angular Field (GASF + GADF) 2D Phase-Correlation CNN."""

    def __init__(self, n_out: int = 6):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(6, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.GELU(),
        )
        self.b1 = ResBlock2D(24, 32, stride=2)  # 12x12
        self.b2 = ResBlock2D(32, 48, stride=2)  # 6x6
        self.b3 = ResBlock2D(48, 64, stride=2)  # 3x3
        self.drop = nn.Dropout(0.30)
        self.head = nn.Linear(64, n_out)

    def forward(self, x_6_60: torch.Tensor) -> torch.Tensor:
        # Last 24 closed 1m steps of channels: z_close (0), wick_imb (2), ema8_dev (4)
        x3 = x_6_60[:, (0, 2, 4), -24:]
        img = compute_gaf_tensor_torch(x3)
        h = self.stem(img)
        h = self.b3(self.b2(self.b1(h)))
        h = h.mean(dim=(-2, -1))
        return self.head(self.drop(h))


class Inception2D(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        mid = d_model // 3
        rem = d_model - 2 * mid
        self.b1 = nn.Conv2d(d_model, mid, 1, bias=False)
        self.b3 = nn.Conv2d(d_model, mid, 3, padding=1, bias=False)
        self.b5 = nn.Conv2d(d_model, rem, 5, padding=2, bias=False)
        self.bn = nn.BatchNorm2d(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.bn(torch.cat([self.b1(x), self.b3(x), self.b5(x)], dim=1)))


class TimesBlock(nn.Module):
    def __init__(self, seq_len: int, d_model: int, top_k: int = 3):
        super().__init__()
        self.seq_len = seq_len
        self.top_k = top_k
        self.inc = nn.Sequential(Inception2D(d_model), Inception2D(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        b, t, d = x.shape
        xf = torch.fft.rfft(x, dim=1)
        amp = xf.abs().mean(dim=-1)  # (B, F)
        amp_mean = amp.mean(dim=0)
        amp_mean[0] = 0.0
        amp_mean[1] = 0.0
        _, top_freqs = torch.topk(amp_mean, k=min(self.top_k, amp_mean.shape[0] - 2))
        freq_list = [max(2, min(t // 2, int(f.item()))) for f in top_freqs]
        period_weights = F.softmax(amp[:, top_freqs], dim=1)  # (B, K)

        outs = []
        for fi, fq in enumerate(freq_list):
            per = max(3, min(30, t // fq))
            n_pad = ((t + per - 1) // per) * per - t
            if n_pad > 0:
                xp = F.pad(x, (0, 0, 0, n_pad))
            else:
                xp = x
            x2d = xp.view(b, xp.shape[1] // per, per, d).permute(0, 3, 1, 2).contiguous()
            y2d = self.inc(x2d)
            y1d = y2d.permute(0, 2, 3, 1).contiguous().view(b, -1, d)[:, :t, :]
            outs.append(y1d * period_weights[:, fi].view(b, 1, 1))
        return x + sum(outs)


class TimesNetFFT2D(nn.Module):
    """C2: TimesNet 2D-FFT Multi-Periodicity Inception 2D-CNN."""

    def __init__(self, n_ch: int = 6, seq_len: int = 60, d_model: int = 30, n_out: int = 6):
        super().__init__()
        self.proj = nn.Linear(n_ch, d_model)
        self.blk1 = TimesBlock(seq_len, d_model, top_k=3)
        self.blk2 = TimesBlock(seq_len, d_model, top_k=3)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(0.30)
        self.head = nn.Linear(d_model * 2, n_out)

    def forward(self, x_6_60: torch.Tensor) -> torch.Tensor:
        x = self.proj(x_6_60.transpose(1, 2))
        x = self.blk2(self.blk1(x))
        x = self.norm(x)
        h = torch.cat([x[:, -1, :], x.mean(dim=1)], dim=-1)
        return self.head(self.drop(h))


class PatchITransformer(nn.Module):
    """C3: Dual-Branch PatchTST (temporal patches) + iTransformer (cross-variate attention)."""

    def __init__(self, n_ch: int = 6, seq_len: int = 60, d_model: int = 48, n_out: int = 6):
        super().__init__()
        self.patch_len = 10
        self.stride = 5
        n_patches = (seq_len - self.patch_len) // self.stride + 1  # 11
        self.patch_emb = nn.Linear(n_ch * self.patch_len, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
        t_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=0.25, activation="gelu", batch_first=True, norm_first=True,
        )
        self.patch_enc = nn.TransformerEncoder(t_layer, num_layers=2)

        self.var_emb = nn.Linear(seq_len, d_model)
        v_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=0.25, activation="gelu", batch_first=True, norm_first=True,
        )
        self.var_enc = nn.TransformerEncoder(v_layer, num_layers=1)

        self.drop = nn.Dropout(0.30)
        self.head = nn.Linear(d_model * 3, n_out)

    def forward(self, x_6_60: torch.Tensor) -> torch.Tensor:
        # PatchTST branch: (B, n_patches, n_ch * patch_len)
        patches = x_6_60.unfold(dimension=-1, size=self.patch_len, step=self.stride)  # (B, C, P, L)
        patches = patches.permute(0, 2, 1, 3).contiguous().view(x_6_60.shape[0], -1, x_6_60.shape[1] * self.patch_len)
        pt = self.patch_enc(self.patch_emb(patches) + self.pos_emb)
        h_pt = torch.cat([pt[:, -1, :], pt.mean(dim=1)], dim=-1)

        # iTransformer branch: variate tokens (B, C, T) -> (B, C, D)
        vt = self.var_enc(self.var_emb(x_6_60))
        h_iv = vt[:, 0, :] * 0.5 + vt.mean(dim=1) * 0.5

        return self.head(self.drop(torch.cat([h_pt, h_iv], dim=-1)))


def build_candidate_net(name: str) -> nn.Module:
    if name == "C1_GAF_CNN_2D":
        return GAFResCNN2D(n_out=len(HORIZONS_ALL))
    if name == "C2_TIMESNET_FFT_2DCNN":
        return TimesNetFFT2D(n_ch=6, seq_len=SEQ_1M_LEN, d_model=30, n_out=len(HORIZONS_ALL))
    if name == "C3_PATCH_ITRANSFORMER":
        return PatchITransformer(n_ch=6, seq_len=SEQ_1M_LEN, d_model=48, n_out=len(HORIZONS_ALL))
    raise ValueError(f"Unknown net: {name}")


# ---------------------------------------------------------------------------
# GPU Training & Evaluation Loop
# ---------------------------------------------------------------------------
def train_predict_neural(
    net_name: str,
    m1_o: np.ndarray,
    m1_h: np.ndarray,
    m1_l: np.ndarray,
    m1_c: np.ndarray,
    end_idxs: np.ndarray,
    y_dir: np.ndarray,
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
    max_epochs: int = 12,
    patience: int = 3,
    max_batches_per_epoch: int = 140,
    seed: int = 42,
    return_state: bool = False,
) -> Dict[str, Any]:
    set_seed(seed)
    model = build_candidate_net(net_name).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    rng = np.random.default_rng(seed)

    def _predict_indices(idxs: np.ndarray) -> np.ndarray:
        model.eval()
        out = np.empty((len(idxs), len(HORIZONS_ALL)), dtype=np.float32)
        with torch.no_grad():
            for st in range(0, len(idxs), 1024):
                sel = idxs[st : st + 1024]
                arr = build_1m_seq_batch_nb(m1_o, m1_h, m1_l, m1_c, end_idxs, sel)
                bx = torch.from_numpy(arr).to(device, non_blocking=True)
                pr = torch.sigmoid(model(bx)).detach().cpu().numpy()
                out[st : st + len(sel)] = pr
        return out

    best_auc = -1.0
    best_ep = 0
    best_sd = None
    no_imp = 0

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = rng.permutation(fit_idx)
        n_steps = min(max_batches_per_epoch, max(1, len(perm) // batch_size))
        for st_i in range(n_steps):
            sel = perm[st_i * batch_size : (st_i + 1) * batch_size]
            arr = build_1m_seq_batch_nb(m1_o, m1_h, m1_l, m1_c, end_idxs, sel)
            bx = torch.from_numpy(arr).to(device, non_blocking=True)
            by = torch.from_numpy(y_dir[sel].astype(np.float32)).to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = F.binary_cross_entropy_with_logits(logits, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        # Fast inner-val check (cap to 12k evenly spaced samples for speed)
        v_sub = val_idx[:: max(1, len(val_idx) // 12000)]
        pv = _predict_indices(v_sub)
        aucs = []
        for j in range(4):  # +1m..+5m primary focus
            yt = y_dir[v_sub, j]
            if len(np.unique(yt)) >= 2:
                aucs.append(roc_auc_score(yt, pv[:, j]))
        mean_auc = float(np.mean(aucs)) if aucs else 0.5
        if mean_auc > best_auc + 1e-4:
            best_auc = mean_auc
            best_ep = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    if best_sd is not None:
        model.load_state_dict(best_sd)
    val_p = _predict_indices(val_idx)
    test_p = _predict_indices(test_idx) if len(test_idx) > 0 else np.empty((0, len(HORIZONS_ALL)), dtype=np.float32)

    # Single-sample latency measurement
    model.eval()
    d_sel = fit_idx[:1]
    d_arr = torch.from_numpy(build_1m_seq_batch_nb(m1_o, m1_h, m1_l, m1_c, end_idxs, d_sel)).to(device)
    with torch.no_grad():
        for _ in range(5):
            _ = model(d_arr)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            _ = model(d_arr)
        if device.type == "cuda":
            torch.cuda.synchronize()
        lat_ms = (time.perf_counter() - t0) * 1000.0 / 50.0

    return {
        "best_epoch": best_ep,
        "best_val_auc": round(best_auc, 5),
        "val_p": val_p,
        "test_p": test_p,
        "latency_ms": round(lat_ms, 3),
        "state_dict": best_sd if return_state else None,
    }


def train_predict_c4_lgbm(
    X_tab: np.ndarray,
    y_tb: np.ndarray,
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    seed: int = 42,
    return_models: bool = False,
) -> Dict[str, Any]:
    val_p = np.empty((len(val_idx), len(HORIZONS_ALL)), dtype=np.float32)
    test_p = np.empty((len(test_idx), len(HORIZONS_ALL)), dtype=np.float32)
    models: Dict[str, Any] = {}
    t_lat = 0.0
    for j, h in enumerate(HORIZONS_ALL):
        hk = f"+{h}m"
        yt_f = (y_tb[fit_idx, j] >= 0.5).astype(np.int32)
        yt_v = (y_tb[val_idx, j] >= 0.5).astype(np.int32)
        clf = lgb.LGBMClassifier(
            n_estimators=450,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=250,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.75,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=seed + j,
            n_jobs=4,
            verbose=-1,
        )
        clf.fit(
            X_tab[fit_idx], yt_f,
            eval_set=[(X_tab[val_idx], yt_v)],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        val_p[:, j] = clf.predict_proba(X_tab[val_idx])[:, 1]
        if len(test_idx) > 0:
            test_p[:, j] = clf.predict_proba(X_tab[test_idx])[:, 1]
        t0 = time.perf_counter()
        for _ in range(50):
            _ = clf.predict_proba(X_tab[fit_idx[:1]])
        t_lat += (time.perf_counter() - t0) * 1000.0 / 50.0
        if return_models:
            models[hk] = clf
    return {
        "val_p": val_p,
        "test_p": test_p,
        "latency_ms": round(t_lat, 3),
        "models": models if return_models else None,
    }


def _evaluate_candidate_ablation(oos_all: pd.DataFrame, cand: str) -> Dict[str, Any]:
    a01 = pd.read_parquet(MODELS_DIR / "academy01_oos_preds.parquet")
    a02 = pd.read_parquet(MODELS_DIR / "academy02_oos_preds.parquet")
    m = (
        a01[["ts", "close_ts", "year"] + [f"tcn_p_{h}m" for h in HORIZONS_ALL] + [f"y_dir_{h}m" for h in HORIZONS_ALL] + [f"ret_pts_{h}m" for h in HORIZONS_ALL]]
        .merge(a02[["ts", "close_ts", "year"] + [f"smc_lgb_p_{h}m" for h in HORIZONS_SHORT]], on=["ts", "close_ts", "year"], how="inner")
        .merge(oos_all, on=["ts", "close_ts", "year"], how="inner")
    )
    if m.empty:
        return {"status": "empty_merge"}

    out: Dict[str, Any] = {"n_merged": int(len(m)), "standalone": {}, "ablation_short": {}, "consensus_3way": {}}
    yrs = m["year"].to_numpy(dtype=np.int32)

    # Standalone metrics for all 6 horizons
    for h in HORIZONS_ALL:
        hk = f"+{h}m"
        cp = m[f"{cand}_p_{h}m"].to_numpy(dtype=np.float64)
        yy = m[f"y_dir_{h}m"].to_numpy(dtype=np.int32)
        rp = m[f"ret_pts_{h}m"].to_numpy(dtype=np.float64)
        yr_m = {}
        for yr in WF_YEARS:
            te = yrs == yr
            if te.sum() < 500:
                continue
            auc = float(roc_auc_score(yy[te], cp[te]))
            thr20 = float(np.quantile(np.abs(cp[te] - 0.5), 0.80))
            m20 = np.abs(cp[te] - 0.5) >= thr20
            pd_ = np.where(cp[te] >= 0.5, 1.0, -1.0)
            corr = (pd_ > 0) == (yy[te] > 0.5)
            yr_m[str(yr)] = {
                "auc": round(auc, 4),
                "top20_wr": round(float(corr[m20].mean() * 100.0), 2) if m20.sum() else 0.0,
                "top20_pts": round(float((pd_ * rp[te])[m20].mean()), 2) if m20.sum() else 0.0,
            }
        out["standalone"][hk] = yr_m

    # Strict ablation vs TCN + SMC on +1..+5m (prior-year fitted LogisticRegression)
    deltas_2325 = []
    gain_yrs_2325_set = set()
    gain_yrs_all_max = 0
    for h in HORIZONS_SHORT:
        hk = f"+{h}m"
        tc = m[f"tcn_p_{h}m"].to_numpy(dtype=np.float64)
        sm = m[f"smc_lgb_p_{h}m"].to_numpy(dtype=np.float64)
        cp = m[f"{cand}_p_{h}m"].to_numpy(dtype=np.float64)
        yy = m[f"y_dir_{h}m"].to_numpy(dtype=np.int32)
        rp = m[f"ret_pts_{h}m"].to_numpy(dtype=np.float64)

        corr_t = float(np.corrcoef(tc, cp)[0, 1]) if np.std(cp) > 1e-8 else 0.0
        corr_s = float(np.corrcoef(sm, cp)[0, 1]) if np.std(cp) > 1e-8 else 0.0

        yr_ab = {}
        gain_4 = 0
        for yr in (2023, 2024, 2025, 2026):
            te = yrs == yr
            if te.sum() < 500:
                continue
            if yr == 2023:
                p2 = 0.5 * tc[te] + 0.5 * sm[te]
                p3 = (tc[te] + sm[te] + cp[te]) / 3.0
            else:
                tr = yrs < yr
                m2 = LogisticRegression(C=0.5).fit(np.column_stack([tc[tr], sm[tr]]), yy[tr])
                m3 = LogisticRegression(C=0.5).fit(np.column_stack([tc[tr], sm[tr], cp[tr]]), yy[tr])
                p2 = m2.predict_proba(np.column_stack([tc[te], sm[te]]))[:, 1]
                p3 = m3.predict_proba(np.column_stack([tc[te], sm[te], cp[te]]))[:, 1]
            a2 = float(roc_auc_score(yy[te], p2))
            a3 = float(roc_auc_score(yy[te], p3))
            diff = a3 - a2
            if diff > 0.0005:
                gain_4 += 1
                if yr < 2026:
                    gain_yrs_2325_set.add((h, yr))
            if yr < 2026:
                deltas_2325.append(diff)
            yr_ab[str(yr)] = {
                "auc_tcn_smc": round(a2, 4),
                "auc_tcn_smc_cand": round(a3, 4),
                "auc_delta": round(diff, 5),
            }
        gain_yrs_all_max = max(gain_yrs_all_max, gain_4)
        out["ablation_short"][hk] = {
            "corr_with_tcn": round(corr_t, 4),
            "corr_with_smc": round(corr_s, 4),
            "gain_yrs_of_4": int(gain_4),
            "years": yr_ab,
        }

        # 3-Way Consensus (top 30% lean agreement) vs 2-Way (TCN + SMC)
        if h in (1, 3, 5):
            c3_yrs = {}
            for yr in WF_YEARS:
                te = yrs == yr
                tr = yrs < yr if yr > 2023 else te  # strictly past thr when yr>2023
                tt = float(np.quantile(np.abs(tc[tr] - 0.5), 0.70))
                ts_ = float(np.quantile(np.abs(sm[tr] - 0.5), 0.70))
                tc_ = float(np.quantile(np.abs(cp[tr] - 0.5), 0.70))
                dt = np.where(tc[te] >= 0.5 + tt, 1, np.where(tc[te] <= 0.5 - tt, -1, 0))
                ds = np.where(sm[te] >= 0.5 + ts_, 1, np.where(sm[te] <= 0.5 - ts_, -1, 0))
                dc = np.where(cp[te] >= 0.5 + tc_, 1, np.where(cp[te] <= 0.5 - tc_, -1, 0))
                m2w = (dt != 0) & (dt == ds)
                m3w = m2w & (dc == dt)
                yt = yy[te]
                rt = rp[te]
                c3_yrs[str(yr)] = {
                    "n_2way": int(m2w.sum()),
                    "wr_2way": round(float(((dt[m2w] > 0) == (yt[m2w] > 0.5)).mean() * 100.0), 2) if m2w.sum() else 0.0,
                    "pts_2way": round(float((dt[m2w] * rt[m2w]).mean()), 2) if m2w.sum() else 0.0,
                    "n_3way": int(m3w.sum()),
                    "wr_3way": round(float(((dt[m3w] > 0) == (yt[m3w] > 0.5)).mean() * 100.0), 2) if m3w.sum() else 0.0,
                    "pts_3way": round(float((dt[m3w] * rt[m3w]).mean()), 2) if m3w.sum() else 0.0,
                }
            out["consensus_3way"][hk] = c3_yrs

    out["mean_ablation_auc_delta_2325"] = round(float(np.mean(deltas_2325)) if deltas_2325 else 0.0, 5)
    out["total_gain_cells_2325"] = int(len(gain_yrs_2325_set))
    out["max_gain_yrs_of_4"] = int(gain_yrs_all_max)
    return out


def run_lab_j() -> Dict[str, Any]:
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== LAB-J: 4th Radar Pillar GPU Tournament on {device} ===", flush=True)

    df_5m, (m1_ts, m1_o, m1_h, m1_l, m1_c) = load_5m_and_1m()
    ts_5m = df_5m["ts"].to_numpy(dtype=np.int64)
    c_5m = df_5m["close"].to_numpy(dtype=np.float64)
    atr_5m = compute_atr_array(df_5m)

    t0 = time.time()
    end_idxs = map_causal_m1_end_idxs(ts_5m, BAR_SEC, m1_ts, SEQ_1M_LEN, 4500)
    lbl_all = compute_exact_1m_labels(ts_5m, c_5m, atr_5m, m1_ts, m1_h, m1_l, m1_c, bar_sec=BAR_SEC)
    y_tb, tb_valid = compute_triple_barrier_targets_nb(
        ts_5m, c_5m, atr_5m, m1_ts, m1_o, m1_h, m1_l, m1_c, BAR_SEC, np.array(HORIZONS_ALL, dtype=np.int64)
    )
    fp = build_price_features_causal(df_5m)
    X_micro = build_1m_micro_features_nb(m1_o, m1_h, m1_l, m1_c, end_idxs, atr_5m)
    X_5m = np.nan_to_num(fp.to_numpy(dtype=np.float64), nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)
    X_tab = np.column_stack([X_micro, X_5m]).astype(np.float32)
    tab_cols = list(MICRO_COL_NAMES) + list(fp.columns)

    y_dir = lbl_all["y_dir"].astype(np.float32)
    eligible = (
        (np.arange(len(df_5m)) >= WARMUP_5M)
        & (end_idxs >= SEQ_1M_LEN - 1)
        & np.all(lbl_all["valid_dir"], axis=1)
        & np.all(tb_valid, axis=1)
    )
    print(f"Prepared {len(df_5m)} 5m bars, eligible={int(eligible.sum())}, X_tab={X_tab.shape} in {time.time()-t0:.1f}s", flush=True)

    candidates = [
        "C1_GAF_CNN_2D",
        "C2_TIMESNET_FFT_2DCNN",
        "C3_PATCH_ITRANSFORMER",
        "C4_AFML_TRIPLE_BARRIER_MICRO",
    ]
    report: Dict[str, Any] = {
        "ticket": "LAB-J",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "candidates": candidates,
        "n_tab_features": len(tab_cols),
        "tab_cols": tab_cols,
        "latency_ms": {},
        "results": {},
        "winner": None,
        "winner_go": False,
    }

    oos_by_year: Dict[int, pd.DataFrame] = {}
    for cand in candidates:
        t_c = time.time()
        print(f"\n--- Candidate: {cand} ---", flush=True)
        lats = []
        for yr in WF_YEARS:
            t_y = time.time()
            sp = make_expanding_splits(ts_5m, lbl_all["label_end_ts"], yr, EMBARGO_SEC, fit_frac=0.85)
            fi = np.flatnonzero(sp["fit_mask"] & eligible)
            vi = np.flatnonzero(sp["val_mask"] & eligible)
            ti = np.flatnonzero(sp["test_mask"] & eligible)
            if cand == "C4_AFML_TRIPLE_BARRIER_MICRO":
                res = train_predict_c4_lgbm(X_tab, y_tb, fi, vi, ti, seed=101 + yr)
                ep_s = "lgb"
            else:
                res = train_predict_neural(
                    cand, m1_o, m1_h, m1_l, m1_c, end_idxs, y_dir,
                    fi, vi, ti, device=device, batch_size=512, max_epochs=10,
                    patience=3, max_batches_per_epoch=130, seed=42 + yr,
                )
                ep_s = f"ep={res['best_epoch']}"
            lats.append(res["latency_ms"])
            if yr not in oos_by_year:
                oos_by_year[yr] = pd.DataFrame({
                    "ts": ts_5m[ti],
                    "close_ts": lbl_all["close_ts"][ti],
                    "year": np.full(len(ti), yr, dtype=np.int32),
                })
            for j, h in enumerate(HORIZONS_ALL):
                oos_by_year[yr][f"{cand}_p_{h}m"] = res["test_p"][:, j]
            yt1 = y_dir[ti, 0].astype(np.int32)
            yt5 = y_dir[ti, 3].astype(np.int32)
            print(
                f"  [{cand} WF {yr}] ({time.time()-t_y:.1f}s) {ep_s} lat={res['latency_ms']:.2f}ms "
                f"+1m AUC={roc_auc_score(yt1, res['test_p'][:, 0]):.4f} | +5m AUC={roc_auc_score(yt5, res['test_p'][:, 3]):.4f}",
                flush=True,
            )
        report["latency_ms"][cand] = round(float(np.mean(lats)), 3)
        print(f"  {cand} done in {time.time()-t_c:.1f}s (avg lat={report['latency_ms'][cand]:.3f}ms)", flush=True)

    oos_df = pd.concat([oos_by_year[y] for y in WF_YEARS], ignore_index=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    oos_df.to_parquet(MODELS_DIR / "lab_j_oos_preds.parquet", index=False)

    # Strict ablation & winner selection strictly on 2023-2025 (2026 blind!)
    best_cand = None
    best_score = -1e9
    for cand in candidates:
        ab = _evaluate_candidate_ablation(oos_df, cand)
        report["results"][cand] = ab
        sc = float(ab.get("mean_ablation_auc_delta_2325", 0.0))
        print(
            f"\n[ABLATION {cand}] dAUC_2325={sc:+.5f} | gain_cells_2325={ab.get('total_gain_cells_2325')}/12 "
            f"| max_gain_yrs_4={ab.get('max_gain_yrs_of_4')}/4",
            flush=True,
        )
        if sc > best_score:
            best_score = sc
            best_cand = cand

    winner_go = bool(best_cand is not None and best_score >= 0.0005 and report["results"][best_cand].get("total_gain_cells_2325", 0) >= 3)
    report["winner"] = best_cand
    report["winner_go"] = winner_go
    report["winner_score_2325"] = round(float(best_score), 5)

    # Train & freeze pre-Nov2026 checkpoint for the winning candidate!
    if best_cand is not None:
        nov2_ts = int(datetime(2026, 11, 2, tzinfo=timezone.utc).timestamp())
        nov14_ts = int(datetime(2026, 11, 14, tzinfo=timezone.utc).timestamp())
        sp_nov = make_cutoff_split(ts_5m, lbl_all["label_end_ts"], nov2_ts, nov14_ts, EMBARGO_SEC, fit_frac=0.88)
        fi_n = np.flatnonzero(sp_nov["fit_mask"] & eligible)
        vi_n = np.flatnonzero(sp_nov["val_mask"] & eligible)
        ti_n = np.flatnonzero(sp_nov["test_mask"] & eligible)
        if best_cand == "C4_AFML_TRIPLE_BARRIER_MICRO":
            wf_n = train_predict_c4_lgbm(X_tab, y_tb, fi_n, vi_n, ti_n, seed=2026, return_models=True)
            ckpt_p = MODELS_DIR / "lab_j_winner_pre_nov2026.pkl"
            with open(ckpt_p, "wb") as f:
                pickle.dump({
                    "candidate": best_cand,
                    "cols": tab_cols,
                    "micro_cols": list(MICRO_COL_NAMES),
                    "price_cols": list(fp.columns),
                    "models": wf_n["models"],
                    "val_confs_20": [round(float(np.quantile(np.abs(wf_n["val_p"][:, j] - 0.5), 0.80)), 5) for j in range(len(HORIZONS_ALL))],
                    "val_confs_10": [round(float(np.quantile(np.abs(wf_n["val_p"][:, j] - 0.5), 0.90)), 5) for j in range(len(HORIZONS_ALL))],
                    "horizons": list(HORIZONS_ALL),
                    "cutoff_utc": "2026-11-02",
                    "go": winner_go,
                }, f)
            report["winner_checkpoint"] = str(ckpt_p)
        else:
            wf_n = train_predict_neural(
                best_cand, m1_o, m1_h, m1_l, m1_c, end_idxs, y_dir,
                fi_n, vi_n, ti_n, device=device, batch_size=512, max_epochs=12,
                patience=3, max_batches_per_epoch=160, seed=2026, return_state=True,
            )
            ckpt_p = MODELS_DIR / "lab_j_winner_pre_nov2026.pt"
            torch.save({
                "candidate": best_cand,
                "state_dict": wf_n["state_dict"],
                "seq_len": SEQ_1M_LEN,
                "n_ch": 6,
                "horizons": list(HORIZONS_ALL),
                "val_confs_20": [round(float(np.quantile(np.abs(wf_n["val_p"][:, j] - 0.5), 0.80)), 5) for j in range(len(HORIZONS_ALL))],
                "val_confs_10": [round(float(np.quantile(np.abs(wf_n["val_p"][:, j] - 0.5), 0.90)), 5) for j in range(len(HORIZONS_ALL))],
                "cutoff_utc": "2026-11-02",
                "go": winner_go,
            }, ckpt_p)
            report["winner_checkpoint"] = str(ckpt_p)
        print(f"Saved pre-Nov2026 checkpoint -> {report['winner_checkpoint']}", flush=True)

    report["total_sec"] = round(time.time() - t_all, 1)
    rep_p = MODELS_DIR / "lab_j_radar_4th_pillar_report.json"
    rep_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== LAB-J COMPLETE in {report['total_sec']:.1f}s | winner={best_cand} GO={winner_go} dAUC_2325={best_score:+.5f} ===", flush=True)
    return report


def freeze_c4_pre_nov2026() -> Path:
    """Train and freeze the leak-free pre-Nov2026 C4 Triple-Barrier + 1m Micro checkpoint."""
    t0 = time.time()
    print("=== LAB-J: Freezing C4_AFML_TRIPLE_BARRIER_MICRO pre-Nov2026 ===", flush=True)
    df_5m, (m1_ts, m1_o, m1_h, m1_l, m1_c) = load_5m_and_1m()
    ts_5m = df_5m["ts"].to_numpy(dtype=np.int64)
    c_5m = df_5m["close"].to_numpy(dtype=np.float64)
    atr_5m = compute_atr_array(df_5m)

    end_idxs = map_causal_m1_end_idxs(ts_5m, BAR_SEC, m1_ts, SEQ_1M_LEN, 4500)
    lbl_all = compute_exact_1m_labels(ts_5m, c_5m, atr_5m, m1_ts, m1_h, m1_l, m1_c, bar_sec=BAR_SEC)
    y_tb, tb_valid = compute_triple_barrier_targets_nb(
        ts_5m, c_5m, atr_5m, m1_ts, m1_o, m1_h, m1_l, m1_c, BAR_SEC, np.array(HORIZONS_ALL, dtype=np.int64)
    )
    fp = build_price_features_causal(df_5m)
    X_micro = build_1m_micro_features_nb(m1_o, m1_h, m1_l, m1_c, end_idxs, atr_5m)
    X_5m = np.nan_to_num(fp.to_numpy(dtype=np.float64), nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)
    X_tab = np.column_stack([X_micro, X_5m]).astype(np.float32)
    tab_cols = list(MICRO_COL_NAMES) + list(fp.columns)

    eligible = (
        (np.arange(len(df_5m)) >= WARMUP_5M)
        & (end_idxs >= SEQ_1M_LEN - 1)
        & np.all(lbl_all["valid_dir"], axis=1)
        & np.all(tb_valid, axis=1)
    )

    nov2_ts = int(datetime(2026, 11, 2, tzinfo=timezone.utc).timestamp())
    nov14_ts = int(datetime(2026, 11, 14, tzinfo=timezone.utc).timestamp())
    sp_nov = make_cutoff_split(ts_5m, lbl_all["label_end_ts"], nov2_ts, nov14_ts, EMBARGO_SEC, fit_frac=0.88)
    fi_n = np.flatnonzero(sp_nov["fit_mask"] & eligible)
    vi_n = np.flatnonzero(sp_nov["val_mask"] & eligible)
    ti_n = np.flatnonzero(sp_nov["test_mask"] & eligible)
    print(f"Prepared fit={len(fi_n)}, val={len(vi_n)}, test={len(ti_n)}, X_tab={X_tab.shape}", flush=True)

    wf_n = train_predict_c4_lgbm(X_tab, y_tb, fi_n, vi_n, ti_n, seed=2026, return_models=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_p = MODELS_DIR / "lab_j_c4_tb_pre_nov2026.pkl"
    with open(ckpt_p, "wb") as f:
        pickle.dump({
            "candidate": "C4_AFML_TRIPLE_BARRIER_MICRO",
            "cols": tab_cols,
            "micro_cols": list(MICRO_COL_NAMES),
            "price_cols": list(fp.columns),
            "models": wf_n["models"],
            "val_confs_20": [round(float(np.quantile(np.abs(wf_n["val_p"][:, j] - 0.5), 0.80)), 5) for j in range(len(HORIZONS_ALL))],
            "val_confs_10": [round(float(np.quantile(np.abs(wf_n["val_p"][:, j] - 0.5), 0.90)), 5) for j in range(len(HORIZONS_ALL))],
            "horizons": list(HORIZONS_ALL),
            "cutoff_utc": "2026-11-02",
        }, f)
    print(f"Saved C4 pre-Nov2026 checkpoint -> {ckpt_p} in {time.time()-t0:.1f}s", flush=True)
    return ckpt_p


if __name__ == "__main__":
    if "--freeze-c4" in sys.argv:
        freeze_c4_pre_nov2026()
    else:
        run_lab_j()
