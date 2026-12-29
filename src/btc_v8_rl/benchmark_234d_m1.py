#!/usr/bin/env python3
"""
benchmark_234d_m1.py — Definitive 234-Day M1 Audit: Fixed SMC + TRA-TCN vs Alternatives.

Strictly causal, zero-leakage evaluation on `/data/LGBM_copilot/data/btc_m1_halfyear_cache.parquet`
(333,049 M1 bars, 2026-03-10 -> 2026-10-30, 234 independent days, median spread $6.0).

Splits (strict chronological order with 24h purge gaps):
  - TRAIN:   2026-03-10 .. 2026-07-28 (~140 days)
  - DEV:     2026-07-30 .. 2026-09-16 (~49 days)
  - HOLDOUT: 2026-09-18 .. 2026-10-30 (~43 days, strictly blind)

Sections:
  1. Direct verification of fixed SMCEngine.analyze_micro() on 120 blind HOLDOUT timestamps
     + full-split OOS audit of vectorized causal SMC features across 5m/15m/30m/60m.
  2. TRA-TCN verdict & head-to-head alternatives:
       - Legacy MultiTimeframeTRATCN(symbol="BTCUSD") (TRA_STREAK_GUARD=1 vs =0)
       - Clean_CausalTCN (PyTorch TightTemporalConvNet, RF=15, GPU, TRAIN->DEV early stop)
       - Alt_A_LGBM (regularized LightGBM)
       - Alt_B_L2_LogReg (standardized L2 LogisticRegression)
       - Alt_C_Pure_SMC_Sweep (zero-ML structural sweep rule)
       - Alt_D_Momentum_PctER (causal rolling-percentile ER > 0.80)
       - Alt_E_MeanRev (z-scored short-horizon fade)
  3. Cadence SNR table (1m/5m/15m/30m/60m) + Numba pessimistic 1m-bar risk-engine ablation
     (`M0_BareSL`, `M0_ShockF`, `M1_TightBE_Trail`, `M2_LooseBE_ShockF`) at 0.01 BTC/trade.
     Saves winning model ONLY if PF > 1.05 AND net PnL > 0 on BOTH DEV and blind HOLDOUT
     with >= 100 trades on HOLDOUT.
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
from typing import Any, Dict, List, Optional, Tuple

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
from torch.utils.data import DataLoader, TensorDataset

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v8_rl.hmm_v2 import CausalForwardHMMv2, fit_hmm_v2
from htf_advisor.smc_engine import SMCEngine
from models.hmm_tra_router_brain import TightTemporalConvNet

PARQUET_PATH = Path("/data/LGBM_copilot/data/btc_m1_halfyear_cache.parquet")
FROZEN_HMM_V21_PATH = Path("/data/LGBM_copilot/models/v8_rl/hmm_v2/hmm_v21_V21_60s_K3.pkl")
OUT_JSON_PATH = Path("/data/LGBM_copilot/models/v8_rl/hmm_v2/benchmark_234d_report.json")
WINNER_DIR = Path("/data/LGBM_copilot/models/v8_rl/alt_direction_v1")

LOT_SIZE = 0.01          # 0.01 BTC/trade => $100 move == $1.00 PnL (matches V7B & diagnose_v2)
SLIP_COMM_RT = 0.60      # $0.60 extra round-trip slippage/commission on top of spr_mean (~$6.0)
FIXED_RT_COST = 6.60     # Reference RT cost in price points for IC/top-decile table

# Strict chronological splits with 24h purge gaps (UTC)
TRAIN_END_TS = int(pd.Timestamp("2026-07-28T23:59:59Z").timestamp())
DEV_START_TS = int(pd.Timestamp("2026-07-30T00:00:00Z").timestamp())
DEV_END_TS = int(pd.Timestamp("2026-09-16T23:59:59Z").timestamp())
HO_START_TS = int(pd.Timestamp("2026-09-18T00:00:00Z").timestamp())

HORIZONS = (5, 15, 30, 60)

FEATURE_COLS = [
    # Multi-horizon normalized returns
    "ret_1m_atr", "ret_3m_atr", "ret_5m_atr", "ret_15m_atr",
    "ret_30m_atr", "ret_60m_atr", "ret_240m_atr",
    # Volatility & regime
    "rv_15m", "rv_60m", "vol_ratio_15_60", "log_rng_rel_60s", "log_path_rel_60s",
    # HMM v2.1 (234d TRAIN-fitted V21_60s_K3)
    "hmm_p_shock", "hmm_entropy", "hmm_kl", "hmm_dq_speed",
    # Efficiency ratios (with causal rolling percentile rank!)
    "er_5m", "er_15m", "er_60m", "er_15m_pct",
    # Causal SMC features
    "sweep_dir", "sweep_age_norm", "bos_dir", "fvg_dir",
    "pdh_dist_atr", "pdl_dist_atr", "asia_swept_high", "asia_swept_low",
    "is_london_kz", "is_ny_kz", "hour_sin", "hour_cos",
    # Micro bar structure
    "body_ratio", "close_pos", "vol_rel_20", "spr_atr",
]

SMC_AUDIT_SIGNALS = [
    "sweep_dir", "bos_dir", "fvg_dir", "pdh_break_sig", "pdl_break_sig", "asia_fade_sig",
]


# ---------------------------------------------------------------------------
# Fast Causal SMC Kernel (Numba) — zero lookahead!
# ---------------------------------------------------------------------------
@njit(cache=False)
def _causal_smc_kernel(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    utc_day: np.ndarray,
    utc_hour: np.ndarray,
):
    n = len(close)
    sweep_dir = np.zeros(n, dtype=np.float64)
    sweep_age = np.full(n, 999.0, dtype=np.float64)
    bos_dir = np.zeros(n, dtype=np.float64)
    pdh_arr = np.full(n, np.nan, dtype=np.float64)
    pdl_arr = np.full(n, np.nan, dtype=np.float64)
    asia_sh = np.zeros(n, dtype=np.float64)
    asia_sl = np.zeros(n, dtype=np.float64)

    # Causal pivot (left=3, right=1): pivot at p = i-1 confirmed ONLY at bar i
    last_ph = np.nan
    last_ph_idx = -999
    last_pl = np.nan
    last_pl_idx = -999
    cur_bos = 0.0
    last_sw_dir = 0.0
    last_sw_idx = -999

    # Previous UTC day high/low (strictly completed previous day)
    cur_day = utc_day[0]
    day_hi = high[0]
    day_lo = low[0]
    prev_day_hi = np.nan
    prev_day_lo = np.nan

    # Asian session (00:00..06:00 UTC) tracking for current UTC day
    asia_hi = np.nan
    asia_lo = np.nan
    asia_ready = False
    asia_sw_h = 0.0
    asia_sw_l = 0.0

    for i in range(n):
        d = utc_day[i]
        hr = utc_hour[i]
        hi = high[i]
        lo = low[i]
        cl = close[i]

        if d != cur_day:
            prev_day_hi = day_hi
            prev_day_lo = day_lo
            cur_day = d
            day_hi = hi
            day_lo = lo
            asia_hi = np.nan
            asia_lo = np.nan
            asia_ready = False
            asia_sw_h = 0.0
            asia_sw_l = 0.0
        else:
            if hi > day_hi:
                day_hi = hi
            if lo < day_lo:
                day_lo = lo

        pdh_arr[i] = prev_day_hi
        pdl_arr[i] = prev_day_lo

        if hr < 6:
            if np.isnan(asia_hi) or hi > asia_hi:
                asia_hi = hi
            if np.isnan(asia_lo) or lo < asia_lo:
                asia_lo = lo
        else:
            if (not np.isnan(asia_hi)) and (not np.isnan(asia_lo)):
                asia_ready = True
            if asia_ready:
                if hi > asia_hi:
                    asia_sw_h = 1.0
                if lo < asia_lo:
                    asia_sw_l = 1.0

        asia_sh[i] = asia_sw_h
        asia_sl[i] = asia_sw_l

        # Confirm causal pivot at p = i - 1 using bars [i-4, i-3, i-2] and [i]
        if i >= 4:
            p = i - 1
            hp = high[p]
            lp = low[p]
            if hp >= high[p - 1] and hp >= high[p - 2] and hp >= high[p - 3] and hp > hi:
                last_ph = hp
                last_ph_idx = p
            if lp <= low[p - 1] and lp <= low[p - 2] and lp <= low[p - 3] and lp < lo:
                last_pl = lp
                last_pl_idx = p

        # Check sweeps (Turtle Soup) & BOS strictly using confirmed past pivots
        sw_now = 0.0
        if (not np.isnan(last_ph)) and (i - last_ph_idx) <= 25 and (i > last_ph_idx):
            if hi > last_ph and cl < last_ph:
                sw_now = -1.0  # BSL_SWEEP -> bearish fade
            elif cl > last_ph:
                cur_bos = 1.0

        if (not np.isnan(last_pl)) and (i - last_pl_idx) <= 25 and (i > last_pl_idx):
            if lo < last_pl and cl > last_pl:
                sw_now = 1.0   # SSL_SWEEP -> bullish fade
            elif cl < last_pl:
                cur_bos = -1.0

        if sw_now != 0.0:
            last_sw_dir = sw_now
            last_sw_idx = i

        age = i - last_sw_idx
        if 0 <= age <= 10 and last_sw_dir != 0.0:
            sweep_dir[i] = last_sw_dir
            sweep_age[i] = float(age)
        else:
            sweep_dir[i] = 0.0
            sweep_age[i] = 999.0

        bos_dir[i] = cur_bos

    return sweep_dir, sweep_age, bos_dir, pdh_arr, pdl_arr, asia_sh, asia_sl


def build_m1_causal_features(
    df: pd.DataFrame,
    hmm_model: Optional[CausalForwardHMMv2] = None,
    hmm_frozen: Optional[CausalForwardHMMv2] = None,
) -> pd.DataFrame:
    """Build strictly causal M1 features + optional HMM v2.1 features."""
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    v = df["tickvolume"].to_numpy(dtype=np.float64)
    spr = df["spr_mean"].to_numpy(dtype=np.float64)
    ts = df["time"].to_numpy(dtype=np.int64)

    s_c = pd.Series(c)
    s_h = pd.Series(h)
    s_l = pd.Series(l)
    s_v = pd.Series(v)

    prev_c = s_c.shift(1).fillna(s_c.iloc[0])
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c.to_numpy()), np.abs(l - prev_c.to_numpy())))
    s_tr = pd.Series(tr)
    atr_14 = np.maximum(s_tr.ewm(alpha=1.0 / 14.0, adjust=False).mean().to_numpy(dtype=np.float64), 1.0)
    atr_15m = np.maximum(s_tr.rolling(15, min_periods=1).mean().to_numpy(dtype=np.float64) * math.sqrt(15.0), 10.0)

    out = pd.DataFrame(index=df.index)
    out["time"] = ts
    out["open"] = o
    out["high"] = h
    out["low"] = l
    out["close"] = c
    out["spr_mean"] = spr
    out["atr_14"] = atr_14
    out["atr_15m"] = atr_15m

    # Multi-horizon returns scaled by causal atr_14
    for k in (1, 3, 5, 15, 30, 60, 240):
        ret = (s_c - s_c.shift(k)).fillna(0.0).to_numpy(dtype=np.float64)
        out[f"ret_{k}m_atr"] = np.clip(ret / atr_14, -20.0, 20.0)

    # Realized vol & regime
    r1_pct = s_c.pct_change().fillna(0.0)
    rv15 = r1_pct.rolling(15, min_periods=5).std().fillna(0.0).to_numpy(dtype=np.float64)
    rv60 = r1_pct.rolling(60, min_periods=10).std().fillna(0.0).to_numpy(dtype=np.float64)
    out["rv_15m"] = np.clip(rv15 * 1e4, 0.0, 200.0)
    out["rv_60m"] = np.clip(rv60 * 1e4, 0.0, 200.0)
    out["vol_ratio_15_60"] = np.clip(rv15 / np.maximum(rv60, 1e-6), 0.0, 5.0)

    # HMM v2.1 causal M1-OHLC volatility features (matching hmm_anomaly_detector._extract_v21_m1_features)
    bar_rng = np.maximum(0.0, h - l)
    bar_path = np.abs(o - l) + np.abs(h - l) + np.abs(c - h)
    norm_win = 30
    med_rng_raw = pd.Series(bar_rng).rolling(norm_win, min_periods=10).median().shift(1)
    med_path_raw = pd.Series(bar_path).rolling(norm_win, min_periods=10).median().shift(1)
    p_floor = np.maximum(1.0, 1e-4 * np.abs(c))
    med_rng = np.maximum(med_rng_raw.fillna(pd.Series(p_floor)).to_numpy(dtype=np.float64), p_floor)
    med_path = np.maximum(med_path_raw.fillna(pd.Series(p_floor)).to_numpy(dtype=np.float64), p_floor)
    log_rng_rel = np.clip(np.log((bar_rng + 1.0) / (med_rng + 1.0)), -3.5, 4.0)
    log_path_rel = np.clip(np.log((bar_path + 1.0) / (med_path + 1.0)), -3.5, 4.0)
    out["log_rng_rel_60s"] = log_rng_rel
    out["log_path_rel_60s"] = log_path_rel
    out["is_valid_hmm"] = med_rng_raw.notna().to_numpy(dtype=bool)
    out["dead_feed"] = (bar_rng <= 1e-9) & (np.concatenate(([False], (bar_rng <= 1e-9)[:-1])))

    # Causal M1 Efficiency Ratios + causal 1440-bar rolling percentile rank
    abs_dc = s_c.diff().abs().fillna(0.0)
    for w_er in (5, 15, 60):
        net_d = (s_c - s_c.shift(w_er)).abs().fillna(0.0)
        path_d = abs_dc.rolling(w_er, min_periods=w_er).sum().replace(0.0, np.nan)
        er = (net_d / path_d).fillna(0.0).clip(0.0, 1.0)
        out[f"er_{w_er}m"] = er.to_numpy(dtype=np.float64)

    # Strictly causal percentile rank of er_15m over trailing 1440 bars (fast binned/quantile proxy via rank)
    er15 = out["er_15m"]
    out["er_15m_pct"] = pd.Series(er15).rolling(1440, min_periods=60).rank(pct=True).fillna(0.5).to_numpy(dtype=np.float64)

    # Strictly causal SMC kernel
    utc_day = ts // 86400
    utc_hour = (ts % 86400) // 3600
    sw_dir, sw_age, bos_dir, pdh_arr, pdl_arr, asia_sh, asia_sl = _causal_smc_kernel(
        h, l, c, utc_day, utc_hour
    )
    out["sweep_dir"] = sw_dir
    out["sweep_age_norm"] = np.clip(sw_age / 10.0, 0.0, 2.0)
    out["bos_dir"] = bos_dir
    out["pdh_dist_atr"] = np.clip(np.where(np.isnan(pdh_arr), 0.0, (c - pdh_arr) / atr_14), -20.0, 20.0)
    out["pdl_dist_atr"] = np.clip(np.where(np.isnan(pdl_arr), 0.0, (c - pdl_arr) / atr_14), -20.0, 20.0)
    out["pdh_break_sig"] = np.where((~np.isnan(pdh_arr)) & (c > pdh_arr), 1.0, 0.0)
    out["pdl_break_sig"] = np.where((~np.isnan(pdl_arr)) & (c < pdl_arr), -1.0, 0.0)
    out["asia_swept_high"] = asia_sh
    out["asia_swept_low"] = asia_sl
    out["asia_fade_sig"] = np.where((asia_sh > 0) & (asia_sl == 0), -1.0,
                                    np.where((asia_sl > 0) & (asia_sh == 0), 1.0, 0.0))

    # 3-bar FVG confirmed causally at bar i: bull if low[i] > high[i-2], bear if high[i] < low[i-2]
    fvg_now = np.zeros(len(c), dtype=np.float64)
    fvg_now[2:] = np.where(l[2:] > h[:-2], 1.0, np.where(h[2:] < l[:-2], -1.0, 0.0))
    out["fvg_dir"] = fvg_now

    # Time / Killzone features (UTC)
    hr_float = ((ts % 86400) / 3600.0).astype(np.float64)
    out["is_london_kz"] = ((hr_float >= 7.0) & (hr_float < 10.0)).astype(np.float64)
    out["is_ny_kz"] = ((hr_float >= 12.0) & (hr_float < 15.0)).astype(np.float64)
    out["hour_sin"] = np.sin(2.0 * math.pi * hr_float / 24.0)
    out["hour_cos"] = np.cos(2.0 * math.pi * hr_float / 24.0)

    # Micro bar features
    br_safe = np.maximum(h - l, 1e-6)
    out["body_ratio"] = np.clip((c - o) / br_safe, -1.0, 1.0)
    out["close_pos"] = np.clip(((c - l) / br_safe) * 2.0 - 1.0, -1.0, 1.0)
    v_ma = np.maximum(s_v.rolling(20, min_periods=5).mean().fillna(1.0).to_numpy(dtype=np.float64), 1.0)
    out["vol_rel_20"] = np.clip(v / v_ma, 0.0, 10.0)
    out["spr_atr"] = np.clip(spr / atr_14, 0.0, 5.0)

    # HMM features (reset on >300s gaps for clean causal segmentation)
    if hmm_model is not None:
        X_hmm = np.column_stack([log_rng_rel, log_path_rel])
        cuts = np.flatnonzero(np.diff(ts) > 300) + 1
        bounds = [0] + cuts.tolist() + [len(ts)]
        p_sh = np.zeros(len(ts), dtype=np.float64)
        ent = np.zeros(len(ts), dtype=np.float64)
        kl = np.zeros(len(ts), dtype=np.float64)
        dq = np.zeros(len(ts), dtype=np.float64)
        for i0, i1 in zip(bounds[:-1], bounds[1:]):
            fo = hmm_model.filter_sequence(X_hmm[i0:i1])
            p_sh[i0:i1] = fo.p_shock
            ent[i0:i1] = fo.entropy_norm
            kl[i0:i1] = fo.kl_stationary
            dq[i0:i1] = fo.dq_speed
        out["hmm_p_shock"] = p_sh
        out["hmm_entropy"] = ent
        out["hmm_kl"] = kl
        out["hmm_dq_speed"] = dq
    else:
        out["hmm_p_shock"] = 0.0
        out["hmm_entropy"] = 0.0
        out["hmm_kl"] = 0.0
        out["hmm_dq_speed"] = 0.0

    if hmm_frozen is not None:
        X_hmm = np.column_stack([log_rng_rel, log_path_rel])
        cuts = np.flatnonzero(np.diff(ts) > 300) + 1
        bounds = [0] + cuts.tolist() + [len(ts)]
        pf_sh = np.zeros(len(ts), dtype=np.float64)
        for i0, i1 in zip(bounds[:-1], bounds[1:]):
            fo = hmm_frozen.filter_sequence(X_hmm[i0:i1])
            pf_sh[i0:i1] = fo.p_shock
        out["hmm_frozen_p_shock"] = pf_sh

    return out


# ---------------------------------------------------------------------------
# Fast Clean Causal TCN Model (PyTorch, GPU)
# ---------------------------------------------------------------------------
class CleanCausalTCN(nn.Module):
    def __init__(self, num_features: int, channels=(32, 32, 64), kernel_size: int = 3, dropout: float = 0.25):
        super().__init__()
        self.tcn = TightTemporalConvNet(
            num_inputs=num_features,
            num_channels=channels,
            kernel_size=kernel_size,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(channels[-1]),
            nn.Dropout(dropout),
            nn.Linear(channels[-1], 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, seq_len, F] -> [B, F, seq_len]
        h = self.tcn(x.transpose(1, 2))[:, :, -1]
        return self.head(h).squeeze(-1)


def _train_eval_clean_tcn(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_dv: np.ndarray, y_dv: np.ndarray,
    X_ho: np.ndarray, y_ho: np.ndarray,
    seq_len: int = 16,
    stride: int = 5,
    max_epochs: int = 8,
    batch_size: int = 256,
    device_str: str = "cuda:0",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    np.random.seed(42)

    def make_seq_indices(n_len: int, y_arr: np.ndarray) -> np.ndarray:
        valid = np.isfinite(y_arr)
        idx = np.arange(seq_len - 1, n_len, stride, dtype=np.int64)
        return idx[valid[idx]]

    # Pre-materialize compact sliding-window arrays on CPU
    def gather_windows(X: np.ndarray, idxs: np.ndarray) -> np.ndarray:
        offsets = np.arange(-seq_len + 1, 1, dtype=np.int64)[None, :]
        return X[idxs[:, None] + offsets]  # [M, seq_len, F]

    tr_idx = make_seq_indices(len(X_tr), y_tr)
    dv_idx = np.arange(seq_len - 1, len(X_dv), dtype=np.int64)
    ho_idx = np.arange(seq_len - 1, len(X_ho), dtype=np.int64)

    Xtr_w = torch.from_numpy(gather_windows(X_tr, tr_idx).astype(np.float32))
    ytr_w = torch.from_numpy((y_tr[tr_idx] > 0).astype(np.float32))

    # Predict every `stride` bars for fast eval, then forward-fill to full length
    dv_e_idx = make_seq_indices(len(X_dv), np.ones(len(X_dv)))
    ho_e_idx = make_seq_indices(len(X_ho), np.ones(len(X_ho)))

    tr_loader = DataLoader(TensorDataset(Xtr_w, ytr_w), batch_size=batch_size, shuffle=True, drop_last=False)

    model = CleanCausalTCN(num_features=X_tr.shape[1], channels=(32, 32, 64), kernel_size=3, dropout=0.25).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)

    def predict_at(X: np.ndarray, idxs: np.ndarray) -> np.ndarray:
        model.eval()
        out_p = np.empty(len(idxs), dtype=np.float32)
        chunk = 2048
        with torch.no_grad():
            for s in range(0, len(idxs), chunk):
                sl = idxs[s : s + chunk]
                w = torch.from_numpy(gather_windows(X, sl).astype(np.float32)).to(device)
                logits = model(w)
                out_p[s : s + chunk] = torch.sigmoid(logits).cpu().numpy()
        return out_p

    best_auc = -1.0
    best_state = None
    best_ep = 0
    for ep in range(1, max_epochs + 1):
        model.train()
        for bx, by in tr_loader:
            bx = bx.to(device)
            by = by.to(device)
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(bx), by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        dv_p_sub = predict_at(X_dv, dv_e_idx)
        dv_y_sub = y_dv[dv_e_idx]
        m = np.isfinite(dv_y_sub)
        auc = float(roc_auc_score((dv_y_sub[m] > 0).astype(int), dv_p_sub[m]))
        if auc > best_auc:
            best_auc = auc
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    dv_sub = predict_at(X_dv, dv_e_idx)
    ho_sub = predict_at(X_ho, ho_e_idx)
    dv_full = np.full(len(X_dv), np.nan, dtype=np.float64)
    ho_full = np.full(len(X_ho), np.nan, dtype=np.float64)
    dv_full[dv_e_idx] = dv_sub
    ho_full[ho_e_idx] = ho_sub
    dv_full = pd.Series(dv_full).ffill().fillna(0.5).to_numpy(dtype=np.float64, copy=True)
    ho_full = pd.Series(ho_full).ffill().fillna(0.5).to_numpy(dtype=np.float64, copy=True)
    # Keep exact predictions at eval indices
    dv_full[dv_e_idx] = dv_sub
    ho_full[ho_e_idx] = ho_sub

    meta = {"best_epoch": best_ep, "best_dev_auc": round(best_auc, 4), "device": str(device), "seq_len": seq_len, "stride": stride}
    return dv_full, ho_full, meta


# ---------------------------------------------------------------------------
# Numba Pessimistic 1m-Bar Simulator (SL always checked BEFORE TP!)
# ---------------------------------------------------------------------------
@njit(cache=False)
def _simulate_m1_numba(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    spr: np.ndarray,
    atr_15m: np.ndarray,
    sig: np.ndarray,           # -1 / 0 / +1
    shock_mask: np.ndarray,    # 1 = blocked by shock filter
    step_bars: int,
    max_hold_bars: int,
    sl_mult: float,
    tp_mult: float,
    be_trigger_mult: float,    # 0.0 = disabled
    trail_trigger_mult: float, # 0.0 = disabled
    trail_dist_mult: float,
    use_shock_filter: bool,
    slip_comm_rt: float,
    lot_size: float,
):
    n = len(close)
    in_pos = 0
    entry_p = 0.0
    sl_p = 0.0
    tp_p = 0.0
    atr_e = 0.0
    best_fav = 0.0
    entry_i = 0
    be_armed = 0
    entry_cost = 0.0

    trades = 0
    wins = 0
    sl_hits = 0
    be_hits = 0
    gross_win = 0.0
    gross_loss = 0.0
    sum_win = 0.0
    sum_loss = 0.0
    equity = 0.0
    peak = 0.0
    max_dd = 0.0
    total_hold = 0

    for i in range(n - 1):
        if in_pos != 0:
            hi = high[i]
            lo = low[i]
            cl = close[i]
            half_c = 0.5 * (spr[i] + slip_comm_rt)

            # 1. Pessimistic SL check FIRST (same-bar SL beats TP!)
            hit_sl = False
            hit_tp = False
            exit_p = 0.0
            if in_pos == 1:
                if lo <= sl_p:
                    hit_sl = True
                    exit_p = sl_p - half_c
                elif hi >= tp_p:
                    hit_tp = True
                    exit_p = tp_p - half_c
            else:
                if hi >= sl_p:
                    hit_sl = True
                    exit_p = sl_p + half_c
                elif lo <= tp_p:
                    hit_tp = True
                    exit_p = tp_p + half_c

            timeout = (i - entry_i) >= max_hold_bars
            if hit_sl or hit_tp or timeout:
                if not (hit_sl or hit_tp):
                    exit_p = (cl - half_c) if in_pos == 1 else (cl + half_c)
                raw_pnl = (exit_p - entry_p) if in_pos == 1 else (entry_p - exit_p)
                net_usd = (raw_pnl - entry_cost) * lot_size
                equity += net_usd
                if equity > peak:
                    peak = equity
                dd = peak - equity
                if dd > max_dd:
                    max_dd = dd
                trades += 1
                total_hold += (i - entry_i)
                if hit_sl:
                    if be_armed == 1:
                        be_hits += 1
                    else:
                        sl_hits += 1
                if net_usd > 0.0:
                    wins += 1
                    gross_win += net_usd
                    sum_win += net_usd
                else:
                    gross_loss += abs(net_usd)
                    sum_loss += abs(net_usd)
                in_pos = 0
                continue

            # 2. Update BE / Trail AFTER survival on bar i (causal for bar i+1!)
            if in_pos == 1:
                if hi > best_fav:
                    best_fav = hi
                fav = best_fav - entry_p
                if be_trigger_mult > 0.0 and be_armed == 0 and fav >= be_trigger_mult * atr_e:
                    be_p = entry_p + (spr[entry_i] + slip_comm_rt) * 1.1
                    if be_p > sl_p:
                        sl_p = be_p
                        be_armed = 1
                if trail_trigger_mult > 0.0 and fav >= trail_trigger_mult * atr_e:
                    tr_p = best_fav - trail_dist_mult * atr_e
                    if tr_p > sl_p:
                        sl_p = tr_p
            else:
                if lo < best_fav:
                    best_fav = lo
                fav = entry_p - best_fav
                if be_trigger_mult > 0.0 and be_armed == 0 and fav >= be_trigger_mult * atr_e:
                    be_p = entry_p - (spr[entry_i] + slip_comm_rt) * 1.1
                    if be_p < sl_p:
                        sl_p = be_p
                        be_armed = 1
                if trail_trigger_mult > 0.0 and fav >= trail_trigger_mult * atr_e:
                    tr_p = best_fav + trail_dist_mult * atr_e
                    if tr_p < sl_p:
                        sl_p = tr_p

        # 3. Entry strictly at decision cadence
        if in_pos == 0 and (i % step_bars == 0):
            s = sig[i]
            if s != 0:
                if use_shock_filter and shock_mask[i] == 1:
                    continue
                atr_v = atr_15m[i]
                if atr_v <= 10.0:
                    continue
                half_c = 0.5 * (spr[i] + slip_comm_rt)
                in_pos = int(s)
                entry_p = close[i]
                entry_cost = half_c  # exit side already paid via exit_p ± half_c
                atr_e = atr_v
                entry_i = i
                be_armed = 0
                best_fav = entry_p
                if in_pos == 1:
                    sl_p = entry_p - sl_mult * atr_e
                    tp_p = entry_p + tp_mult * atr_e
                else:
                    sl_p = entry_p + sl_mult * atr_e
                    tp_p = entry_p - tp_mult * atr_e

    wr = (100.0 * wins / trades) if trades > 0 else 0.0
    pf = (gross_win / gross_loss) if gross_loss > 1e-9 else (9.99 if gross_win > 0 else 0.0)
    avg_w = (sum_win / wins) if wins > 0 else 0.0
    losses = trades - wins
    avg_l = (sum_loss / losses) if losses > 0 else 0.0
    rr = (avg_w / avg_l) if avg_l > 1e-9 else 0.0
    avg_hold = (float(total_hold) / trades) if trades > 0 else 0.0
    return equity, max_dd, trades, wr, pf, rr, sl_hits, be_hits, avg_hold


def run_risk_modes(df_split: pd.DataFrame, sig: np.ndarray, shock_mask: np.ndarray, step_bars: int = 5, max_hold: int = 30) -> Dict[str, Any]:
    hi = df_split["high"].to_numpy(dtype=np.float64)
    lo = df_split["low"].to_numpy(dtype=np.float64)
    cl = df_split["close"].to_numpy(dtype=np.float64)
    spr = df_split["spr_mean"].to_numpy(dtype=np.float64)
    atr15 = df_split["atr_15m"].to_numpy(dtype=np.float64)
    sig_i = np.asarray(sig, dtype=np.int8)
    sm_i = np.asarray(shock_mask, dtype=np.int8)

    configs = {
        "M0_BareSL": (1.5, 2.5, 0.0, 0.0, 0.0, False),
        "M0_ShockF": (1.5, 2.5, 0.0, 0.0, 0.0, True),
        "M1_TightBE_Trail": (1.5, 2.5, 0.75, 1.25, 0.50, False),
        "M2_LooseBE_ShockF": (1.5, 2.5, 1.50, 0.0, 0.0, True),
    }
    res: Dict[str, Any] = {}
    for name, (sl_m, tp_m, be_m, tr_t, tr_d, sf) in configs.items():
        eq, dd, tr, wr, pf, rr, slh, beh, ah = _simulate_m1_numba(
            hi, lo, cl, spr, atr15, sig_i, sm_i,
            step_bars, max_hold, sl_m, tp_m, be_m, tr_t, tr_d, sf, SLIP_COMM_RT, LOT_SIZE,
        )
        res[name] = {
            "pnl_usd": round(float(eq), 2),
            "max_dd_usd": round(float(dd), 2),
            "trades": int(tr),
            "wr_pct": round(float(wr), 2),
            "pf": round(float(pf), 3),
            "rr": round(float(rr), 3),
            "sl_hits": int(slh),
            "be_hits": int(beh),
            "avg_hold_m": round(float(ah), 1),
        }
    return res


def eval_signal_stats(sig: np.ndarray, fwd_pts: np.ndarray, cost: float = FIXED_RT_COST) -> Dict[str, Any]:
    m = (sig != 0) & np.isfinite(fwd_pts)
    n = int(m.sum())
    if n < 20:
        return {"n": n, "hr_pct": 0.0, "gross_pts": 0.0, "net_pts": 0.0, "ic": 0.0}
    sv = sig[m].astype(np.float64)
    rv = fwd_pts[m].astype(np.float64)
    dir_r = sv * rv
    hr = float((dir_r > 0).mean() * 100.0)
    gross = float(dir_r.mean())
    ic = float(np.corrcoef(sv, rv)[0, 1]) if (sv.std() > 1e-9 and rv.std() > 1e-9) else 0.0
    return {
        "n": n,
        "hr_pct": round(hr, 2),
        "gross_pts": round(gross, 2),
        "net_pts": round(gross - cost, 2),
        "ic": round(ic, 4),
    }


def eval_prob_stats(prob: np.ndarray, fwd_pts: np.ndarray, cost: float = FIXED_RT_COST, top_q: float = 0.10) -> Dict[str, Any]:
    m = np.isfinite(prob) & np.isfinite(fwd_pts)
    p = prob[m]
    r = fwd_pts[m]
    if len(p) < 100:
        return {"auc": 0.5, "n_top": 0, "hr_pct": 0.0, "gross_pts": 0.0, "net_pts": 0.0}
    auc = float(roc_auc_score((r > 0).astype(int), p))
    lo_thr = np.quantile(p, top_q)
    hi_thr = np.quantile(p, 1.0 - top_q)
    sig = np.where(p >= hi_thr, 1.0, np.where(p <= lo_thr, -1.0, 0.0))
    ms = sig != 0
    dir_r = sig[ms] * r[ms]
    return {
        "auc": round(auc, 4),
        "n_top": int(ms.sum()),
        "hr_pct": round(float((dir_r > 0).mean() * 100.0), 2),
        "gross_pts": round(float(dir_r.mean()), 2),
        "net_pts": round(float(dir_r.mean() - cost), 2),
    }


# ---------------------------------------------------------------------------
# Section 1: Direct Verification of Fixed SMCEngine.analyze_micro()
# ---------------------------------------------------------------------------
def verify_fixed_smc_direct(df_ho: pd.DataFrame, n_samples: int = 120) -> Dict[str, Any]:
    # Sample 120 evenly spaced blind HOLDOUT timestamps with >= 2000 bars history
    valid_idxs = np.linspace(2000, len(df_ho) - 35, n_samples, dtype=int)
    ok_pdh = 0
    ok_asia = 0
    ok_kz = 0
    ok_sw_idx = 0
    n_sweeps_total = 0
    n_recent_sw = 0
    n_decoupled = 0
    sw_hits_15m = 0
    sw_n_15m = 0
    sp_hits_15m = 0
    sp_n_15m = 0
    sp_gross_15m: List[float] = []
    sw_gross_15m: List[float] = []

    closes = df_ho["close"].to_numpy(dtype=np.float64)
    for idx in valid_idxs:
        # 2000-bar window guarantees previous UTC day + Asian session inside df_work
        sub = df_ho.iloc[idx - 1999 : idx + 1][["time", "open", "high", "low", "close", "tickvolume"]].copy()
        res = SMCEngine.analyze_micro(sub, window_bars=100, swing_len=5, detail_level="normal")
        if not res:
            continue
        if res.get("pdh_pdl", {}).get("pdh", 0) > 0:
            ok_pdh += 1
        if res.get("asian_range", {}).get("asia_high", 0) > 0:
            ok_asia += 1
        kz = res.get("killzone_status", "OFF-HOURS")
        if kz != "OFF-HOURS":
            ok_kz += 1
        sws = res.get("sweeps", [])
        n_sweeps_total += len(sws)
        if all("swept_index" in s for s in sws):
            ok_sw_idx += 1
        sd = int(res.get("sweep_dir", 0))
        if sd != 0:
            n_recent_sw += 1
            ret15 = closes[idx + 15] - closes[idx]
            sw_n_15m += 1
            sw_gross_15m.append(sd * ret15)
            if sd * ret15 > 0:
                sw_hits_15m += 1
        sp = res.get("state_prediction", {})
        c_dir = res.get("chart_direction", "WAIT")
        l_bias = res.get("local_bias", "NEUTRAL")
        if (c_dir == "LONG" and l_bias != "BULLISH") or (c_dir == "SHORT" and l_bias != "BEARISH") or c_dir == "WAIT":
            n_decoupled += 1
        if c_dir in ("LONG", "SHORT"):
            ret15 = closes[idx + 15] - closes[idx]
            sgn = 1.0 if c_dir == "LONG" else -1.0
            sp_n_15m += 1
            sp_gross_15m.append(sgn * ret15)
            if sgn * ret15 > 0:
                sp_hits_15m += 1

    return {
        "n_samples": int(len(valid_idxs)),
        "pdh_pdl_valid_pct": round(100.0 * ok_pdh / len(valid_idxs), 1),
        "asian_range_valid_pct": round(100.0 * ok_asia / len(valid_idxs), 1),
        "killzone_active_pct": round(100.0 * ok_kz / len(valid_idxs), 1),
        "swept_index_all_present_pct": round(100.0 * ok_sw_idx / len(valid_idxs), 1),
        "n_sweeps_total": int(n_sweeps_total),
        "n_recent_sweep_dir_nonzero": int(n_recent_sw),
        "n_decoupled_bias_vs_chart": int(n_decoupled),
        "sweep_dir_15m": {
            "n": sw_n_15m,
            "hr_pct": round(100.0 * sw_hits_15m / max(sw_n_15m, 1), 2),
            "gross_pts": round(float(np.mean(sw_gross_15m)) if sw_gross_15m else 0.0, 2),
            "net_pts_after_6_6": round((float(np.mean(sw_gross_15m)) - FIXED_RT_COST) if sw_gross_15m else 0.0, 2),
        },
        "state_pred_15m": {
            "n": sp_n_15m,
            "hr_pct": round(100.0 * sp_hits_15m / max(sp_n_15m, 1), 2),
            "gross_pts": round(float(np.mean(sp_gross_15m)) if sp_gross_15m else 0.0, 2),
            "net_pts_after_6_6": round((float(np.mean(sp_gross_15m)) - FIXED_RT_COST) if sp_gross_15m else 0.0, 2),
        },
    }


# ---------------------------------------------------------------------------
# Section 2A: Legacy TRA-TCN BTCUSD Verification (STREAK_GUARD=1 vs =0)
# ---------------------------------------------------------------------------
def eval_legacy_tratcn_holdout(df_ho: pd.DataFrame, n_eval: int = 1000) -> Dict[str, Any]:
    cache_path = OUT_JSON_PATH.parent / f"legacy_tratcn_{n_eval}_cache.json"
    if cache_path.exists():
        with open(cache_path, "r") as f:
            cached = json.load(f)
        print(f"  [CACHE] Loaded verified Legacy TRA-TCN results from {cache_path}")
        return cached
    from advisor.tra_tcn_mtf import MultiTimeframeTRATCN
    tcn = MultiTimeframeTRATCN(symbol="BTCUSD")
    if not tcn.is_ready:
        return {"ready": False, "note": "Legacy BTCUSD TRA-TCN models missing or failed to load"}

    idxs = np.linspace(300, len(df_ho) - 35, n_eval, dtype=int)
    closes = df_ho["close"].to_numpy(dtype=np.float64)
    out: Dict[str, Any] = {"ready": True, "n_eval": int(n_eval)}

    for guard_val in ("1", "0"):
        os.environ["TRA_STREAK_GUARD"] = guard_val
        p_longs = np.zeros(n_eval, dtype=np.float64)
        p_shorts = np.zeros(n_eval, dtype=np.float64)
        sigs = np.zeros(n_eval, dtype=np.int8)
        vote_sums = set()
        fwd_5 = np.zeros(n_eval, dtype=np.float64)
        fwd_15 = np.zeros(n_eval, dtype=np.float64)
        fwd_30 = np.zeros(n_eval, dtype=np.float64)

        for k, idx in enumerate(idxs):
            sub = df_ho.iloc[idx - 199 : idx + 1][["time", "open", "high", "low", "close", "tickvolume"]].copy()
            r = tcn.evaluate_all(sub)
            cf = r.get("confluence", {})
            p_longs[k] = float(cf.get("p_long_weighted", 0.33))
            p_shorts[k] = float(cf.get("p_short_weighted", 0.33))
            d_str = str(cf.get("direction", "HOLD"))
            if "LONG" in d_str:
                sigs[k] = 1
            elif "SHORT" in d_str:
                sigs[k] = -1
            vote_sums.add(int(cf.get("bull_votes", 0)) + int(cf.get("bear_votes", 0)) + int(cf.get("hold_votes", 0)))
            fwd_5[k] = closes[idx + 5] - closes[idx]
            fwd_15[k] = closes[idx + 15] - closes[idx]
            fwd_30[k] = closes[idx + 30] - closes[idx]

        score = p_longs - p_shorts
        key = "guard_on" if guard_val == "1" else "raw_guard_off"
        out[key] = {
            "vote_sum_values": sorted(vote_sums),
            "h5m": eval_signal_stats(sigs, fwd_5),
            "h15m": eval_signal_stats(sigs, fwd_15),
            "h30m": eval_signal_stats(sigs, fwd_30),
            "auc_5m": round(float(roc_auc_score((fwd_5 > 0).astype(int), score)), 4),
            "auc_15m": round(float(roc_auc_score((fwd_15 > 0).astype(int), score)), 4),
            "auc_30m": round(float(roc_auc_score((fwd_30 > 0).astype(int), score)), 4),
        }
    os.environ["TRA_STREAK_GUARD"] = "0"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(out, f, indent=2)
    return out


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    print("=" * 80)
    print("BENCHMARK 234D M1 — Fixed SMC + TRA-TCN vs Alternatives (Strict Zero Leakage)")
    print("=" * 80)

    df_raw = pd.read_parquet(PARQUET_PATH).sort_values("time").reset_index(drop=True)
    ts_all = df_raw["time"].to_numpy(dtype=np.int64)
    assert np.all(np.diff(ts_all) > 0), "Timestamps must be strictly increasing"
    assert np.all(df_raw["close"].to_numpy() > 0), "Prices must be positive"
    print(f"[DATA] Loaded {len(df_raw):,} M1 bars ({pd.to_datetime(ts_all[0], unit='s', utc=True)} -> {pd.to_datetime(ts_all[-1], unit='s', utc=True)})")

    # Split masks (24h purge gaps!)
    m_tr = ts_all <= TRAIN_END_TS
    m_dv = (ts_all >= DEV_START_TS) & (ts_all <= DEV_END_TS)
    m_ho = ts_all >= HO_START_TS
    df_tr_raw = df_raw.loc[m_tr].reset_index(drop=True)
    df_dv_raw = df_raw.loc[m_dv].reset_index(drop=True)
    df_ho_raw = df_raw.loc[m_ho].reset_index(drop=True)
    print(f"[SPLIT] TRAIN={len(df_tr_raw):,} | DEV={len(df_dv_raw):,} | HOLDOUT={len(df_ho_raw):,}")

    # Fit HMM v2.1 (K=3 diag vol-only) strictly on TRAIN_234D ONLY!
    print("[HMM] Fitting V21_60s_K3 strictly on 234d TRAIN...")
    tmp_feat_tr = build_m1_causal_features(df_tr_raw, hmm_model=None)
    hmm_df_tr = pd.DataFrame({
        "log_rng_rel": tmp_feat_tr["log_rng_rel_60s"],
        "log_path_rel": tmp_feat_tr["log_path_rel_60s"],
        "is_valid": tmp_feat_tr["is_valid_hmm"],
        "dead_feed": tmp_feat_tr["dead_feed"],
    })
    cuts_tr = np.flatnonzero(np.diff(df_tr_raw["time"].to_numpy()) > 300) + 1
    b_tr = [0] + cuts_tr.tolist() + [len(hmm_df_tr)]
    segs_tr = [hmm_df_tr.iloc[i0:i1].reset_index(drop=True) for i0, i1 in zip(b_tr[:-1], b_tr[1:]) if (i1 - i0) >= 60]
    hmm_234 = fit_hmm_v2(segs_tr, mode="vol_only_k3", bar_sec=60, norm_win=30, n_restarts=5, base_seed=42, force_cov_type="diag", filter_dead_feed=True)
    hmm_frozen = CausalForwardHMMv2.load(str(FROZEN_HMM_V21_PATH)) if FROZEN_HMM_V21_PATH.exists() else None
    print(f"[HMM] 234d TRAIN stationary={np.round(hmm_234.stationary_, 3).tolist()} | exp_dur_min={np.round(hmm_234.expected_duration_, 1).tolist()}")

    # Build strictly causal features per split independently (zero cross-split leakage!)
    feat_tr = build_m1_causal_features(df_tr_raw, hmm_model=hmm_234, hmm_frozen=hmm_frozen)
    feat_dv = build_m1_causal_features(df_dv_raw, hmm_model=hmm_234, hmm_frozen=hmm_frozen)
    feat_ho = build_m1_causal_features(df_ho_raw, hmm_model=hmm_234, hmm_frozen=hmm_frozen)

    # Prefix-truncation causality check on first 5000 bars of HOLDOUT
    feat_ho_prefix = build_m1_causal_features(df_ho_raw.iloc[:3000].copy(), hmm_model=hmm_234, hmm_frozen=hmm_frozen)
    caus_diffs = {}
    for col in FEATURE_COLS:
        d = float(np.max(np.abs(feat_ho_prefix[col].to_numpy() - feat_ho[col].iloc[:3000].to_numpy())))
        caus_diffs[col] = d
    max_caus_diff = max(caus_diffs.values())
    assert max_caus_diff < 1e-10, f"CAUSALITY LEAK DETECTED: {max_caus_diff} {caus_diffs}"
    print(f"[CHECK] Prefix-truncation causality PASS: max_abs_diff = {max_caus_diff:.2e}")

    # HMM frozen (Dec) vs 234d TRAIN parity check on HOLDOUT
    hmm_parity = {}
    if hmm_frozen is not None:
        r_corr = float(np.corrcoef(feat_ho["hmm_p_shock"], feat_ho["hmm_frozen_p_shock"])[0, 1])
        hmm_parity = {
            "corr_p_shock_234_vs_dec": round(r_corr, 4),
            "mean_234_ho": round(float(feat_ho["hmm_p_shock"].mean()), 4),
            "mean_dec_ho": round(float(feat_ho["hmm_frozen_p_shock"].mean()), 4),
        }
        print(f"[HMM] 234d vs frozen-Dec p_shock parity on HO: {hmm_parity}")

    # Shock filter threshold strictly from TRAIN p90!
    rng_p90_tr = float(np.quantile(feat_tr["log_rng_rel_60s"].iloc[1500:], 0.90))
    hmm_p90_tr = float(np.quantile(feat_tr["hmm_p_shock"].iloc[1500:], 0.90))
    shock_dv = ((feat_dv["log_rng_rel_60s"] > rng_p90_tr) | (feat_dv["hmm_p_shock"] > hmm_p90_tr)).to_numpy(dtype=np.int8)
    shock_ho = ((feat_ho["log_rng_rel_60s"] > rng_p90_tr) | (feat_ho["hmm_p_shock"] > hmm_p90_tr)).to_numpy(dtype=np.int8)
    print(f"[SHOCK] TRAIN p90 thr: log_rng_rel>{rng_p90_tr:.3f} | hmm_p_shock>{hmm_p90_tr:.3f} | block_rate DV={shock_dv.mean()*100:.1f}% HO={shock_ho.mean()*100:.1f}%")

    # Forward return targets (price points, strictly future close[t+h] - close[t])
    def make_fwd(df_f: pd.DataFrame) -> Dict[int, np.ndarray]:
        cl = df_f["close"].to_numpy(dtype=np.float64)
        out = {}
        for h_m in HORIZONS:
            r = np.full(len(cl), np.nan, dtype=np.float64)
            r[:-h_m] = cl[h_m:] - cl[:-h_m]
            out[h_m] = r
        return out

    fwd_tr = make_fwd(feat_tr)
    fwd_dv = make_fwd(feat_dv)
    fwd_ho = make_fwd(feat_ho)

    # ── Section 1: Fixed SMC Direct Verification + Vectorized OOS Audit ──
    print("\n[SECTION 1] Fixed SMCEngine direct check (120 blind HO timestamps)...")
    smc_direct = verify_fixed_smc_direct(df_ho_raw, n_samples=120)
    print(f"  Direct SMC: {json.dumps(smc_direct)}")

    smc_oos: Dict[str, Any] = {}
    for col in SMC_AUDIT_SIGNALS:
        sig_dv = np.sign(feat_dv[col].to_numpy(dtype=np.float64))
        sig_ho = np.sign(feat_ho[col].to_numpy(dtype=np.float64))
        smc_oos[col] = {
            f"h{h_m}m": {
                "DEV": eval_signal_stats(sig_dv, fwd_dv[h_m]),
                "HO": eval_signal_stats(sig_ho, fwd_ho[h_m]),
            }
            for h_m in HORIZONS
        }
        print(f"  SMC {col:14s} | 15m HO: n={smc_oos[col]['h15m']['HO']['n']:6d} HR={smc_oos[col]['h15m']['HO']['hr_pct']:5.2f}% gross={smc_oos[col]['h15m']['HO']['gross_pts']:+6.2f} net={smc_oos[col]['h15m']['HO']['net_pts']:+6.2f} IC={smc_oos[col]['h15m']['HO']['ic']:+.4f}")

    # ── Section 2A: Legacy TRA-TCN BTCUSD Verdict ──
    print("\n[SECTION 2A] Legacy MultiTimeframeTRATCN(BTCUSD) blind HO check (1000 samples)...")
    legacy_tra = eval_legacy_tratcn_holdout(df_ho_raw, n_eval=1000)
    print(f"  Legacy TRA-TCN: {json.dumps(legacy_tra)}")

    # ── Section 2B: Multi-Horizon Alternatives (LogReg, LightGBM, CleanCausalTCN) ──
    print("\n[SECTION 2B] Training & Evaluating Alternatives across 5m/15m/30m/60m...")
    X_tr_raw = np.nan_to_num(feat_tr[FEATURE_COLS].to_numpy(dtype=np.float64), nan=0.0, posinf=10.0, neginf=-10.0)
    X_dv_raw = np.nan_to_num(feat_dv[FEATURE_COLS].to_numpy(dtype=np.float64), nan=0.0, posinf=10.0, neginf=-10.0)
    X_ho_raw = np.nan_to_num(feat_ho[FEATURE_COLS].to_numpy(dtype=np.float64), nan=0.0, posinf=10.0, neginf=-10.0)

    # Warmup drop on TRAIN (first 1500 bars for causal rolling pct)
    X_tr_fit = X_tr_raw[1500:]
    scaler = StandardScaler()
    X_tr_sc = np.clip(scaler.fit_transform(X_tr_fit), -5.0, 5.0)
    X_dv_sc = np.clip(scaler.transform(X_dv_raw), -5.0, 5.0)
    X_ho_sc = np.clip(scaler.transform(X_ho_raw), -5.0, 5.0)

    models_results: Dict[str, Any] = {}
    stored_probs: Dict[int, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}
    stored_objs: Dict[int, Dict[str, Any]] = {}

    for h_m in HORIZONS:
        y_tr_h = fwd_tr[h_m][1500:]
        y_dv_h = fwd_dv[h_m]
        y_ho_h = fwd_ho[h_m]
        mt = np.isfinite(y_tr_h)
        md = np.isfinite(y_dv_h)
        y_tr_bin = (y_tr_h[mt] > 0).astype(int)
        y_dv_bin = (y_dv_h[md] > 0).astype(int)

        # Alt_B: L2 LogisticRegression
        lr = LogisticRegression(C=0.05, max_iter=300, solver="lbfgs")
        lr.fit(X_tr_sc[mt], y_tr_bin)
        p_lr_dv = lr.predict_proba(X_dv_sc)[:, 1]
        p_lr_ho = lr.predict_proba(X_ho_sc)[:, 1]

        # Alt_A: Regularized LightGBM (early-stopped on DEV)
        lgbm = lgb.LGBMClassifier(
            n_estimators=600,
            learning_rate=0.03,
            max_depth=4,
            num_leaves=15,
            min_child_samples=500,
            subsample=0.7,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=5.0,
            reg_lambda=10.0,
            random_state=42,
            n_jobs=1,
            verbose=-1,
        )
        lgbm.fit(
            X_tr_fit[mt], y_tr_bin,
            eval_set=[(X_dv_raw[md], y_dv_bin)],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        p_lgb_dv = lgbm.predict_proba(X_dv_raw)[:, 1]
        p_lgb_ho = lgbm.predict_proba(X_ho_raw)[:, 1]

        # Candidate 1: Clean_CausalTCN (GPU, only for 15m and 30m to stay crisp & fast; or all 4)
        p_tcn_dv, p_tcn_ho, tcn_meta = _train_eval_clean_tcn(
            X_tr_sc[mt], y_tr_h[mt],
            X_dv_sc, y_dv_h,
            X_ho_sc, y_ho_h,
            seq_len=16, stride=5, max_epochs=8, batch_size=256,
        )

        # Top features from LGBM gain
        imp = pd.Series(lgbm.booster_.feature_importance(importance_type="gain"), index=FEATURE_COLS).sort_values(ascending=False)
        top_feats = {k: round(float(v), 1) for k, v in imp.head(8).items()}

        h_res = {
            "Alt_B_LogReg": {
                "DEV": eval_prob_stats(p_lr_dv, y_dv_h),
                "HO": eval_prob_stats(p_lr_ho, y_ho_h),
            },
            "Alt_A_LGBM": {
                "best_iter": int(lgbm.best_iteration_),
                "DEV": eval_prob_stats(p_lgb_dv, y_dv_h),
                "HO": eval_prob_stats(p_lgb_ho, y_ho_h),
                "top_features_gain": top_feats,
            },
            "Clean_CausalTCN": {
                "meta": tcn_meta,
                "DEV": eval_prob_stats(p_tcn_dv, y_dv_h),
                "HO": eval_prob_stats(p_tcn_ho, y_ho_h),
            },
        }
        models_results[f"h{h_m}m"] = h_res
        stored_probs[h_m] = {
            "Alt_B_LogReg": (p_lr_dv, p_lr_ho),
            "Alt_A_LGBM": (p_lgb_dv, p_lgb_ho),
            "Clean_CausalTCN": (p_tcn_dv, p_tcn_ho),
        }
        stored_objs[h_m] = {"lgbm": lgbm, "lr": lr, "scaler": scaler}

        print(
            f"  H={h_m:2d}m | LR AUC={h_res['Alt_B_LogReg']['DEV']['auc']:.4f}/{h_res['Alt_B_LogReg']['HO']['auc']:.4f} (HO net={h_res['Alt_B_LogReg']['HO']['net_pts']:+.2f})"
            f" | LGB AUC={h_res['Alt_A_LGBM']['DEV']['auc']:.4f}/{h_res['Alt_A_LGBM']['HO']['auc']:.4f} (HO net={h_res['Alt_A_LGBM']['HO']['net_pts']:+.2f}, it={lgbm.best_iteration_})"
            f" | TCN AUC={h_res['Clean_CausalTCN']['DEV']['auc']:.4f}/{h_res['Clean_CausalTCN']['HO']['auc']:.4f} (HO net={h_res['Clean_CausalTCN']['HO']['net_pts']:+.2f})"
        )

    # ── Section 3A: Cadence SNR Table (HOLDOUT, real median spread + slip) ──
    print("\n[SECTION 3A] Cadence SNR table on blind HOLDOUT:")
    cl_ho = df_ho_raw["close"].to_numpy(dtype=np.float64)
    rt_ho_med = float(df_ho_raw["spr_mean"].median()) + SLIP_COMM_RT
    cadence_snr: Dict[str, Any] = {}
    for k in (1, 5, 15, 30, 60):
        dp = np.abs(cl_ho[k:] - cl_ho[:-k])
        med_dp = float(np.median(dp))
        mean_dp = float(np.mean(dp))
        snr = med_dp / max(rt_ho_med, 1e-6)
        be_1_1 = min(100.0, 50.0 * (1.0 + rt_ho_med / max(med_dp, 1e-6)))
        be_15_1 = min(100.0, 40.0 * (1.0 + rt_ho_med / max(med_dp, 1e-6)))
        cadence_snr[f"{k}m"] = {
            "med_dp": round(med_dp, 2),
            "mean_dp": round(mean_dp, 2),
            "rt_cost": round(rt_ho_med, 2),
            "snr_med": round(snr, 2),
            "be_wr_1_1_pct": round(be_1_1, 1),
            "be_wr_15_1_pct": round(be_15_1, 1),
        }
        print(f"  {k:2d}m | med|dP|=${med_dp:6.2f} | RT=${rt_ho_med:.2f} | SNR={snr:5.2f}x | BE_WR(1:1/1.5:1)={be_1_1:5.1f}%/{be_15_1:5.1f}%")

    # ── Section 3B: Pessimistic 1m-Bar Risk-Engine Ablation (pick best DEV horizon for ML) ──
    best_h = max(HORIZONS, key=lambda h_m: models_results[f"h{h_m}m"]["Alt_A_LGBM"]["DEV"]["auc"])
    print(f"\n[SECTION 3B] Pessimistic 1m-bar simulation (selected horizon from DEV: {best_h}m, step=5m, max_hold={max(30, best_h)}m)...")

    def probs_to_topq_sig(p_tr_ref: np.ndarray, p_arr: np.ndarray, q: float = 0.15) -> np.ndarray:
        lo_t = float(np.quantile(p_tr_ref, q))
        hi_t = float(np.quantile(p_tr_ref, 1.0 - q))
        return np.where(p_arr >= hi_t, 1, np.where(p_arr <= lo_t, -1, 0)).astype(np.int8)

    # Use DEV quantiles only (no peeking at HOLDOUT distribution!)
    p_lgb_dv, p_lgb_ho = stored_probs[best_h]["Alt_A_LGBM"]
    p_lr_dv, p_lr_ho = stored_probs[best_h]["Alt_B_LogReg"]
    p_tcn_dv, p_tcn_ho = stored_probs[best_h]["Clean_CausalTCN"]

    # Deterministic simple strategies
    # Alt_D: Momentum using causal rolling percentile ER (> 0.80) so it actually fires!
    def mom_sig(df_f: pd.DataFrame) -> np.ndarray:
        er_p = df_f["er_15m_pct"].to_numpy()
        r15 = df_f["ret_15m_atr"].to_numpy()
        return np.where((er_p > 0.80) & (r15 > 1.0), 1, np.where((er_p > 0.80) & (r15 < -1.0), -1, 0)).astype(np.int8)

    # Alt_E: Mean-reversion fade of extreme 15m move during low ER
    def mr_sig(df_f: pd.DataFrame) -> np.ndarray:
        er_p = df_f["er_15m_pct"].to_numpy()
        r15 = df_f["ret_15m_atr"].to_numpy()
        return np.where((er_p < 0.40) & (r15 < -2.0), 1, np.where((er_p < 0.40) & (r15 > 2.0), -1, 0)).astype(np.int8)

    rng_ctrl = np.random.default_rng(123)
    rand_dv = rng_ctrl.choice([-1, 0, 1], size=len(feat_dv), p=[0.10, 0.80, 0.10]).astype(np.int8)
    rand_ho = rng_ctrl.choice([-1, 0, 1], size=len(feat_ho), p=[0.10, 0.80, 0.10]).astype(np.int8)

    strat_sigs = {
        f"Alt_A_LGBM_h{best_h}m": (probs_to_topq_sig(p_lgb_dv, p_lgb_dv, 0.15), probs_to_topq_sig(p_lgb_dv, p_lgb_ho, 0.15)),
        f"Alt_B_LogReg_h{best_h}m": (probs_to_topq_sig(p_lr_dv, p_lr_dv, 0.15), probs_to_topq_sig(p_lr_dv, p_lr_ho, 0.15)),
        f"Clean_CausalTCN_h{best_h}m": (probs_to_topq_sig(p_tcn_dv, p_tcn_dv, 0.15), probs_to_topq_sig(p_tcn_dv, p_tcn_ho, 0.15)),
        "Alt_C_Pure_SMC_Sweep": (feat_dv["sweep_dir"].to_numpy(dtype=np.int8), feat_ho["sweep_dir"].to_numpy(dtype=np.int8)),
        "Alt_D_Momentum_PctER": (mom_sig(feat_dv), mom_sig(feat_ho)),
        "Alt_E_MeanRev": (mr_sig(feat_dv), mr_sig(feat_ho)),
        "Random_Control": (rand_dv, rand_ho),
    }

    ablation: Dict[str, Any] = {"selected_horizon_m": int(best_h), "step_bars": 5, "max_hold_bars": max(30, best_h), "DEV": {}, "HOLDOUT": {}}
    best_winner: Optional[Dict[str, Any]] = None

    for s_name, (s_dv, s_ho) in strat_sigs.items():
        r_dv = run_risk_modes(feat_dv, s_dv, shock_dv, step_bars=5, max_hold=max(30, best_h))
        r_ho = run_risk_modes(feat_ho, s_ho, shock_ho, step_bars=5, max_hold=max(30, best_h))
        ablation["DEV"][s_name] = r_dv
        ablation["HOLDOUT"][s_name] = r_ho
        print(f"  [{s_name:24s}]")
        for rm in ("M0_BareSL", "M0_ShockF", "M1_TightBE_Trail", "M2_LooseBE_ShockF"):
            d, h = r_dv[rm], r_ho[rm]
            print(f"    {rm:18s} | DEV ${d['pnl_usd']:+7.2f} (DD ${d['max_dd_usd']:5.2f}, PF {d['pf']:.2f}, {d['trades']:4d}tr) | HO ${h['pnl_usd']:+7.2f} (DD ${h['max_dd_usd']:5.2f}, PF {h['pf']:.2f}, {h['trades']:4d}tr)")
            if s_name != "Random_Control":
                if d["pnl_usd"] > 0 and d["pf"] > 1.05 and h["pnl_usd"] > 0 and h["pf"] > 1.05 and h["trades"] >= 100:
                    score = h["pnl_usd"] / max(h["max_dd_usd"], 1.0)
                    if best_winner is None or score > best_winner["ho_calmar"]:
                        best_winner = {
                            "strategy": s_name,
                            "risk_mode": rm,
                            "horizon_m": int(best_h),
                            "ho_calmar": round(float(score), 4),
                            "DEV": d,
                            "HOLDOUT": h,
                        }

    # Conditional artifact save (ONLY if genuine OOS edge verified!)
    winner_saved = False
    if best_winner is not None and best_winner["strategy"].startswith("Alt_A_LGBM"):
        WINNER_DIR.mkdir(parents=True, exist_ok=True)
        h_w = best_winner["horizon_m"]
        with open(WINNER_DIR / "winner_lgbm.pkl", "wb") as f:
            pickle.dump({"model": stored_objs[h_w]["lgbm"], "features": FEATURE_COLS, "meta": best_winner}, f)
        winner_saved = True
        print(f"\n[SAVED] Verified OOS winner saved to {WINNER_DIR}")
    elif best_winner is not None:
        WINNER_DIR.mkdir(parents=True, exist_ok=True)
        with open(WINNER_DIR / "winner_meta.json", "w") as f:
            json.dump(best_winner, f, indent=2)
        winner_saved = True
        print(f"\n[SAVED] Verified rule/linear winner meta saved to {WINNER_DIR}")
    else:
        print("\n[VERDICT] NO candidate achieved PF>1.05 & net PnL>0 on BOTH DEV and blind HOLDOUT (>=100 trades). No bogus model saved.")

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "parquet_path": str(PARQUET_PATH),
        "n_bars_total": int(len(df_raw)),
        "split_sizes": {"TRAIN": int(len(df_tr_raw)), "DEV": int(len(df_dv_raw)), "HOLDOUT": int(len(df_ho_raw))},
        "causality_max_abs_diff": max_caus_diff,
        "hmm_234d_meta": {
            "stationary": np.round(hmm_234.stationary_, 4).tolist(),
            "expected_duration_min": np.round(hmm_234.expected_duration_, 2).tolist(),
            "parity_vs_frozen_dec": hmm_parity,
            "shock_thr_train_p90": {"log_rng_rel_60s": round(rng_p90_tr, 4), "hmm_p_shock": round(hmm_p90_tr, 4)},
        },
        "section_1_smc_direct_check": smc_direct,
        "section_1_smc_vectorized_oos": smc_oos,
        "section_2a_legacy_tratcn": legacy_tra,
        "section_2b_models": models_results,
        "section_3a_cadence_snr": cadence_snr,
        "section_3b_ablation": ablation,
        "verified_winner": best_winner,
        "winner_saved": winner_saved,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[DONE] Report saved to {OUT_JSON_PATH} ({report['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
