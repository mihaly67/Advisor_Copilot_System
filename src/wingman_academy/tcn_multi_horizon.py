#!/usr/bin/env python3
"""
tcn_multi_horizon.py — ACADEMY-01: 5m Multi-Horizon Causal TCN (+1m..+10m) + HMM v2.1 Regime Map.

Compares head-to-head on identical 4 blind expanding walk-forward years (2023-2026, 3d purge+embargo):
  1. 5m Multi-Horizon TightTemporalConvNet (PyTorch GPU, seq_len=32, 6 dir heads + 2 MFE heads)
  2. 5m LightGBM control (identical features/splits/labels)
  3. 1m TightTemporalConvNet control (evaluated on exact same 5m close timestamps)
Plus:
  - Phase-shifted intra-bar rolling 5m test (pure 5m close vs intra-bar 1m-rolling 5m)
  - HMM v2.1 regime breakdown (calm / active / shock)
  - Pre-2026 & Pre-Nov2026 frozen checkpoints for ACADEMY-04

Supports `--variant {v1, v2, v3}` for up to 3 honest logical attempts logged to `research_log.md`.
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v9_guerrilla.features import BAR_PRICE_COLS
from models.hmm_tra_router_brain import TightTemporalConvNet, Chomp1d
from wingman_academy import (
    BAR_SEC,
    EMBARGO_SEC,
    HORIZONS_ALL,
    MFE_HORIZONS,
    MODELS_DIR,
    WF_YEARS,
)
from wingman_academy.data_5m_1m import (
    HMM_FEATURE_COLS,
    HMM_STATE_NAMES,
    build_phase_shifted_5m_streams,
    build_price_features_causal,
    compute_atr_array,
    compute_exact_1m_labels,
    filter_hmm_7col,
    fit_hmm_5m_train_only,
    load_5m_and_1m,
    make_cutoff_split,
    make_expanding_splits,
)

SEQ_LEN = 32
WARMUP_5M = 60  # skip cold-start bars for seq + rolling stats
WARMUP_1M = 60


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Extra strictly causal features for V3
# ---------------------------------------------------------------------------
def build_extra_v3_features(df: pd.DataFrame, base_feat: pd.DataFrame) -> pd.DataFrame:
    c = df["close"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    o = df["open"].to_numpy(dtype=np.float64)
    atr = compute_atr_array(df)
    br = np.maximum(h - l, 1e-6)

    out = pd.DataFrame(index=df.index)
    # Wick imbalance & rolling wick imbalance (strictly causal)
    wick_imb = (df["low"].to_numpy(dtype=np.float64) - np.minimum(o, c)) * -1.0 - (h - np.maximum(o, c))
    wick_imb = ((np.minimum(o, c) - l) - (h - np.maximum(o, c))) / br
    out["wick_imb"] = np.clip(wick_imb, -1.0, 1.0)
    out["wick_imb_ma3"] = pd.Series(wick_imb).rolling(3, min_periods=1).mean().to_numpy()
    out["wick_imb_ma6"] = pd.Series(wick_imb).rolling(6, min_periods=1).mean().to_numpy()

    # Momentum acceleration & exhaustion
    r1 = base_feat["ret_1_atr"].to_numpy(dtype=np.float64)
    r3 = base_feat["ret_3_atr"].to_numpy(dtype=np.float64)
    r6 = base_feat["ret_6_atr"].to_numpy(dtype=np.float64)
    out["mom_accel_1_3"] = np.clip(r1 - r3 / 3.0, -10.0, 10.0)
    out["mom_accel_3_6"] = np.clip(r3 - r6 / 2.0, -10.0, 10.0)
    out["consec_dir"] = _consec_dir_streak(c - o)

    # Bar range relative to ATR & body pressure
    out["range_atr"] = np.clip((h - l) / np.maximum(atr, 1e-6), 0.0, 10.0)
    out["abs_body_atr"] = np.clip(np.abs(c - o) / np.maximum(atr, 1e-6), 0.0, 10.0)
    out["signed_body_atr"] = np.clip((c - o) / np.maximum(atr, 1e-6), -10.0, 10.0)

    # Rolling 24-bar (2h) and 96-bar (8h) HL range position (strictly causal)
    for w in (12, 48, 96):
        sh = pd.Series(h).rolling(w, min_periods=5).max().to_numpy()
        sl = pd.Series(l).rolling(w, min_periods=5).min().to_numpy()
        pos = (c - sl) / np.maximum(sh - sl, 1e-6)
        out[f"pos_hl_{w}"] = np.clip(np.nan_to_num(pos, nan=0.5) * 2.0 - 1.0, -1.0, 1.0)
    # Signed RSI-like 14-bar causal oscillator
    dc = pd.Series(c).diff().fillna(0.0)
    up = dc.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    dn = (-dc.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rs = up / np.maximum(dn, 1e-8)
    out["rsi14_norm"] = np.clip(((100.0 - 100.0 / (1.0 + rs)) - 50.0) / 50.0, -1.0, 1.0).to_numpy()
    return out


def _consec_dir_streak(diff_arr: np.ndarray) -> np.ndarray:
    n = len(diff_arr)
    out = np.zeros(n, dtype=np.float64)
    cur = 0
    for i in range(n):
        d = 1 if diff_arr[i] > 0 else (-1 if diff_arr[i] < 0 else 0)
        if d == 0:
            cur = 0
        elif (d > 0 and cur > 0) or (d < 0 and cur < 0):
            cur += d
        else:
            cur = d
        out[i] = max(-8, min(8, cur)) / 8.0
    return out


# ---------------------------------------------------------------------------
# PyTorch Multi-Horizon Causal TCN Architectures
# ---------------------------------------------------------------------------
class MultiHorizonTightTCN(nn.Module):
    """Wraps existing TightTemporalConvNet (RF=15) with 6 dir heads + 2 MFE heads."""

    def __init__(
        self,
        num_inputs: int,
        n_dir_heads: int = 6,
        n_mfe_heads: int = 2,
        channels: Tuple[int, ...] = (64, 64, 128),
        dropout: float = 0.25,
    ):
        super().__init__()
        self.tcn = TightTemporalConvNet(
            num_inputs=num_inputs,
            num_channels=channels,
            kernel_size=3,
            dropout=dropout,
        )
        d = channels[-1]
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.dir_head = nn.Linear(d, n_dir_heads)
        self.mfe_head = nn.Linear(d, n_mfe_heads)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [B, C, L]
        h = self.tcn(x)[:, :, -1]
        h = self.drop(self.norm(h))
        return self.dir_head(h), self.mfe_head(h)


class WideCausalBlock(nn.Module):
    """BatchNorm + GELU + Dropout causal dilated block (for V2 wider RF=31)."""

    def __init__(self, in_ch: int, out_ch: int, k: int, dilation: int, dropout: float):
        super().__init__()
        pad = (k - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, k, padding=pad, dilation=dilation)
        self.chomp = Chomp1d(pad)
        self.bn = nn.BatchNorm1d(out_ch)
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.drop(F.gelu(self.bn(self.chomp(self.conv(x)))))
        return F.gelu(out + self.res(x))


class MultiHorizonWideTCN(nn.Module):
    """V2 wider causal TCN: d=[1,2,4,8], RF=31 across seq_len=32, BatchNorm regularized."""

    def __init__(
        self,
        num_inputs: int,
        n_dir_heads: int = 6,
        n_mfe_heads: int = 2,
        ch: int = 64,
        dropout: float = 0.30,
    ):
        super().__init__()
        dilations = (1, 2, 4, 8)
        blocks = []
        for i, d in enumerate(dilations):
            blocks.append(WideCausalBlock(num_inputs if i == 0 else ch, ch, 3, d, dropout))
        self.net = nn.Sequential(*blocks)
        self.norm = nn.LayerNorm(ch)
        self.drop = nn.Dropout(dropout)
        self.dir_head = nn.Linear(ch, n_dir_heads)
        self.mfe_head = nn.Linear(ch, n_mfe_heads)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)[:, :, -1]
        h = self.drop(self.norm(h))
        return self.dir_head(h), self.mfe_head(h)


def build_tcn_model(variant: str, num_inputs: int, n_dir: int, n_mfe: int) -> nn.Module:
    if variant == "v2":
        return MultiHorizonWideTCN(num_inputs=num_inputs, n_dir_heads=n_dir, n_mfe_heads=n_mfe, ch=64, dropout=0.30)
    return MultiHorizonTightTCN(
        num_inputs=num_inputs,
        n_dir_heads=n_dir,
        n_mfe_heads=n_mfe,
        channels=(64, 64, 128),
        dropout=0.25 if variant == "v1" else 0.30,
    )


# ---------------------------------------------------------------------------
# Fast GPU Training & Scoring
# ---------------------------------------------------------------------------
def train_and_predict_tcn_gpu(
    X_raw: np.ndarray,
    y_dir: np.ndarray,
    ret_pts: np.ndarray,
    atr: np.ndarray,
    mfe_max_atr: np.ndarray,
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    variant: str = "v1",
    seq_len: int = SEQ_LEN,
    batch_size: int = 1024,
    max_epochs: int = 25,
    patience: int = 5,
    lr: float = 1e-3,
    weight_decay: float = 2e-3,
    seed: int = 42,
    max_batches_per_epoch: Optional[int] = None,
    device: Optional[torch.device] = None,
    return_state: bool = False,
) -> Dict[str, Any]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_seed(seed)
    n_dir = y_dir.shape[1]
    n_mfe = mfe_max_atr.shape[1]

    # Fit StandardScaler strictly on FIT indices
    scaler = StandardScaler()
    scaler.fit(np.nan_to_num(X_raw[fit_idx], nan=0.0, posinf=10.0, neginf=-10.0))
    X_sc = np.clip(
        scaler.transform(np.nan_to_num(X_raw, nan=0.0, posinf=10.0, neginf=-10.0)),
        -5.0,
        5.0,
    ).astype(np.float32)

    X_gpu = torch.from_numpy(X_sc).to(device)  # [N, C]
    y_dir_gpu = torch.from_numpy(np.nan_to_num(y_dir, nan=0.0).astype(np.float32)).to(device)
    y_mfe_gpu = torch.from_numpy(np.log1p(np.maximum(0.0, np.nan_to_num(mfe_max_atr, nan=0.0))).astype(np.float32)).to(device)

    # Sample weights for V2/V3: magnitude-weighted BCE (normalized return / ATR clipped)
    if variant in ("v2", "v3"):
        atr_safe = np.maximum(atr[:, None], 1e-6)
        mag = np.abs(np.nan_to_num(ret_pts, nan=0.0)) / atr_safe
        # Emphasize meaningful moves, downweight near-zero noise
        w = np.clip(np.sqrt(mag + 0.02), 0.15, 2.5)
        w = w / np.maximum(w[fit_idx].mean(axis=0, keepdims=True), 1e-6)
        w_dir_gpu = torch.from_numpy(w.astype(np.float32)).to(device)
    else:
        w_dir_gpu = None

    offsets = torch.arange(seq_len - 1, -1, -1, device=device, dtype=torch.long)

    def gather_x(idx_t: torch.Tensor) -> torch.Tensor:
        # Returns [B, C, L]
        seq = X_gpu[idx_t[:, None] - offsets[None, :]]  # [B, L, C]
        return seq.transpose(1, 2).contiguous()

    model = build_tcn_model(variant, X_raw.shape[1], n_dir, n_mfe).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr * 0.05)

    fit_idx_t = torch.from_numpy(fit_idx.astype(np.int64)).to(device)
    val_idx_t = torch.from_numpy(val_idx.astype(np.int64)).to(device)
    test_idx_t = torch.from_numpy(test_idx.astype(np.int64)).to(device)

    best_val_loss = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_epoch = 0
    bad_epochs = 0

    rng = np.random.default_rng(seed)
    for ep in range(1, max_epochs + 1):
        model.train()
        perm = rng.permutation(len(fit_idx))
        if max_batches_per_epoch is not None:
            perm = perm[: max_batches_per_epoch * batch_size]
        perm_t = fit_idx_t[torch.from_numpy(perm).to(device)]

        for s in range(0, len(perm_t), batch_size):
            b_idx = perm_t[s : s + batch_size]
            if len(b_idx) < 32:
                continue
            bx = gather_x(b_idx)
            opt.zero_grad(set_to_none=True)
            d_logits, m_pred = model(bx)
            if w_dir_gpu is not None:
                bce_raw = F.binary_cross_entropy_with_logits(d_logits, y_dir_gpu[b_idx], reduction="none")
                loss_dir = (bce_raw * w_dir_gpu[b_idx]).mean()
            else:
                loss_dir = F.binary_cross_entropy_with_logits(d_logits, y_dir_gpu[b_idx])
            loss_mfe = F.smooth_l1_loss(m_pred, y_mfe_gpu[b_idx], beta=0.25)
            loss = loss_dir + 0.25 * loss_mfe
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        # Early stopping on inner_val BCE loss (direction accuracy driver)
        model.eval()
        val_loss_sum = 0.0
        val_cnt = 0
        with torch.no_grad():
            for s in range(0, len(val_idx_t), batch_size * 2):
                b_idx = val_idx_t[s : s + batch_size * 2]
                bx = gather_x(b_idx)
                d_logits, m_pred = model(bx)
                l_d = F.binary_cross_entropy_with_logits(d_logits, y_dir_gpu[b_idx], reduction="sum")
                val_loss_sum += float(l_d.item()) / n_dir
                val_cnt += len(b_idx)
        v_loss = val_loss_sum / max(val_cnt, 1)
        if v_loss < best_val_loss - 1e-6:
            best_val_loss = v_loss
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    def _predict_idx(idx_t: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        ps = []
        ms = []
        with torch.no_grad():
            for s in range(0, len(idx_t), batch_size * 2):
                b_idx = idx_t[s : s + batch_size * 2]
                d_logits, m_pred = model(gather_x(b_idx))
                ps.append(torch.sigmoid(d_logits).cpu().numpy())
                ms.append(np.expm1(np.clip(m_pred.cpu().numpy(), 0.0, 4.0)))
        if not ps:
            return np.zeros((0, n_dir), dtype=np.float32), np.zeros((0, n_mfe), dtype=np.float32)
        return np.concatenate(ps, axis=0).astype(np.float32), np.concatenate(ms, axis=0).astype(np.float32)

    val_p, val_mfe = _predict_idx(val_idx_t)
    test_p, test_mfe = _predict_idx(test_idx_t)

    out: Dict[str, Any] = {
        "val_p": val_p,
        "val_mfe": val_mfe,
        "test_p": test_p,
        "test_mfe": test_mfe,
        "best_epoch": int(best_epoch),
        "best_val_loss": round(float(best_val_loss), 6),
    }
    if return_state:
        out["state_dict"] = best_state
        out["scaler"] = scaler
    return out


# ---------------------------------------------------------------------------
# LightGBM Control
# ---------------------------------------------------------------------------
def train_and_predict_lgb(
    X_raw: np.ndarray,
    y_dir: np.ndarray,
    mfe_max_atr: np.ndarray,
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    seed: int = 42,
) -> Dict[str, Any]:
    n_dir = y_dir.shape[1]
    n_mfe = mfe_max_atr.shape[1]
    X_fit = np.nan_to_num(X_raw[fit_idx], nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)
    X_val = np.nan_to_num(X_raw[val_idx], nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)
    X_tst = np.nan_to_num(X_raw[test_idx], nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)

    val_p = np.zeros((len(val_idx), n_dir), dtype=np.float32)
    test_p = np.zeros((len(test_idx), n_dir), dtype=np.float32)
    for j in range(n_dir):
        clf = lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=200,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=seed + j,
            n_jobs=2,
            verbose=-1,
        )
        clf.fit(
            X_fit,
            y_dir[fit_idx, j].astype(np.int32),
            eval_set=[(X_val, y_dir[val_idx, j].astype(np.int32))],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        val_p[:, j] = clf.predict_proba(X_val)[:, 1].astype(np.float32)
        test_p[:, j] = clf.predict_proba(X_tst)[:, 1].astype(np.float32)

    val_mfe = np.zeros((len(val_idx), n_mfe), dtype=np.float32)
    test_mfe = np.zeros((len(test_idx), n_mfe), dtype=np.float32)
    for j in range(n_mfe):
        reg = lgb.LGBMRegressor(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=200,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=seed + 100 + j,
            n_jobs=2,
            verbose=-1,
        )
        yv_fit = np.log1p(np.maximum(0.0, np.nan_to_num(mfe_max_atr[fit_idx, j], nan=0.0)))
        yv_val = np.log1p(np.maximum(0.0, np.nan_to_num(mfe_max_atr[val_idx, j], nan=0.0)))
        reg.fit(
            X_fit,
            yv_fit,
            eval_set=[(X_val, yv_val)],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        val_mfe[:, j] = np.expm1(np.clip(reg.predict(X_val), 0.0, 4.0)).astype(np.float32)
        test_mfe[:, j] = np.expm1(np.clip(reg.predict(X_tst), 0.0, 4.0)).astype(np.float32)

    return {"val_p": val_p, "val_mfe": val_mfe, "test_p": test_p, "test_mfe": test_mfe}


# ---------------------------------------------------------------------------
# Metrics (STRICTLY calibrated on inner_val!)
# ---------------------------------------------------------------------------
def eval_direction_metrics(
    p_val: np.ndarray,
    p_test: np.ndarray,
    y_test: np.ndarray,
    ret_pts_test: np.ndarray,
) -> Dict[str, Any]:
    """Compute AUC, overall WR, and inner_val-calibrated Top-20% / Top-10% confidence WR & gross pts."""
    if len(p_test) == 0:
        return {"n": 0, "auc": 0.5, "wr_all": 0.0, "top20": {}, "top10": {}}

    conf_val = np.abs(p_val - 0.5)
    conf_tst = np.abs(p_test - 0.5)
    thr20 = float(np.quantile(conf_val, 0.80)) if len(conf_val) else 0.05
    thr10 = float(np.quantile(conf_val, 0.90)) if len(conf_val) else 0.08

    pred_dir = np.where(p_test >= 0.5, 1.0, -1.0)
    signed_ret = pred_dir * ret_pts_test
    correct = (pred_dir > 0) == (y_test > 0.5)

    try:
        auc = float(roc_auc_score(y_test, p_test))
    except Exception:
        auc = 0.5

    def _bucket(thr: float) -> Dict[str, Any]:
        m = conf_tst >= thr
        cnt = int(m.sum())
        if cnt == 0:
            return {"n": 0, "pct": 0.0, "wr": 0.0, "avg_gross_pts": 0.0, "thr_conf": round(thr, 5)}
        return {
            "n": cnt,
            "pct": round(cnt / len(p_test) * 100.0, 2),
            "wr": round(float(correct[m].mean() * 100.0), 2),
            "avg_gross_pts": round(float(signed_ret[m].mean()), 2),
            "thr_conf": round(thr, 5),
        }

    return {
        "n": int(len(p_test)),
        "auc": round(auc, 4),
        "wr_all": round(float(correct.mean() * 100.0), 2),
        "avg_gross_pts_all": round(float(signed_ret.mean()), 2),
        "top20": _bucket(thr20),
        "top10": _bucket(thr10),
    }


def eval_regime_breakdown(
    p_val: np.ndarray,
    p_test: np.ndarray,
    y_test: np.ndarray,
    ret_pts_test: np.ndarray,
    state_test: np.ndarray,
) -> Dict[str, Any]:
    out = {}
    conf_val = np.abs(p_val - 0.5)
    thr20 = float(np.quantile(conf_val, 0.80)) if len(conf_val) else 0.05
    conf_tst = np.abs(p_test - 0.5)
    pred_dir = np.where(p_test >= 0.5, 1.0, -1.0)
    correct = (pred_dir > 0) == (y_test > 0.5)
    signed_ret = pred_dir * ret_pts_test

    for s_idx, s_name in enumerate(HMM_STATE_NAMES):
        ms = state_test == s_idx
        n_s = int(ms.sum())
        if n_s < 50:
            out[s_name] = {"n": n_s}
            continue
        mt = ms & (conf_tst >= thr20)
        try:
            auc = float(roc_auc_score(y_test[ms], p_test[ms]))
        except Exception:
            auc = 0.5
        out[s_name] = {
            "n": n_s,
            "auc": round(auc, 4),
            "wr_all": round(float(correct[ms].mean() * 100.0), 2),
            "top20_n": int(mt.sum()),
            "top20_wr": round(float(correct[mt].mean() * 100.0), 2) if mt.sum() else 0.0,
            "top20_pts": round(float(signed_ret[mt].mean()), 2) if mt.sum() else 0.0,
        }
    return out


# ---------------------------------------------------------------------------
# Phase-shifted intra-bar scoring helper
# ---------------------------------------------------------------------------
def eval_intrabars_5m_tcn(
    state_dict: Dict[str, torch.Tensor],
    scaler: StandardScaler,
    hmm_model,
    variant: str,
    n_inputs: int,
    m1_ts: np.ndarray,
    m1_o: np.ndarray,
    m1_h: np.ndarray,
    m1_l: np.ndarray,
    m1_c: np.ndarray,
    start_ts: int,
    end_ts: int,
    val_confs_h: np.ndarray,
    device: torch.device,
    use_v3_feats: bool = False,
) -> Dict[str, Any]:
    """Evaluate frozen 5m TCN weights on 5 interleaved 1m-rolling 5m streams."""
    model = build_tcn_model(variant, n_inputs, len(HORIZONS_ALL), len(MFE_HORIZONS)).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    offsets = torch.arange(SEQ_LEN - 1, -1, -1, device=device, dtype=torch.long)

    phases = build_phase_shifted_5m_streams(m1_ts, m1_o, m1_h, m1_l, m1_c, start_ts, end_ts)
    res_pure: Dict[str, List[np.ndarray]] = {"p": [], "y": [], "rp": []}
    res_intra: Dict[str, List[np.ndarray]] = {"p": [], "y": [], "rp": []}

    for phase, df_p in phases.items():
        if len(df_p) < WARMUP_5M + 100:
            continue
        ts_p = df_p["ts"].to_numpy(dtype=np.int64)
        c_p = df_p["close"].to_numpy(dtype=np.float64)
        atr_p = compute_atr_array(df_p)
        feat_p = build_price_features_causal(df_p)
        hmm_p = filter_hmm_7col(hmm_model, feat_p)
        parts = [feat_p[BAR_PRICE_COLS].to_numpy(dtype=np.float64), hmm_p[:, :4]]
        if use_v3_feats:
            extra_p = build_extra_v3_features(df_p, feat_p)
            parts.append(extra_p.to_numpy(dtype=np.float64))
        X_p = np.column_stack(parts)
        lbl_p = compute_exact_1m_labels(ts_p, c_p, atr_p, m1_ts, m1_h, m1_l, m1_c, bar_sec=BAR_SEC)

        ev = np.flatnonzero(
            (ts_p >= start_ts)
            & (ts_p < end_ts)
            & (np.arange(len(ts_p)) >= WARMUP_5M)
            & lbl_p["all_valid"]
        )
        if len(ev) == 0:
            continue
        X_sc = np.clip(
            scaler.transform(np.nan_to_num(X_p, nan=0.0, posinf=10.0, neginf=-10.0)),
            -5.0,
            5.0,
        ).astype(np.float32)
        X_gpu = torch.from_numpy(X_sc).to(device)
        ev_t = torch.from_numpy(ev.astype(np.int64)).to(device)
        ps = []
        with torch.no_grad():
            for s in range(0, len(ev_t), 2048):
                b_idx = ev_t[s : s + 2048]
                bx = X_gpu[b_idx[:, None] - offsets[None, :]].transpose(1, 2).contiguous()
                dl, _ = model(bx)
                ps.append(torch.sigmoid(dl).cpu().numpy())
        p_arr = np.concatenate(ps, axis=0)
        bucket = res_pure if phase == 0 else res_intra
        bucket["p"].append(p_arr)
        bucket["y"].append(lbl_p["y_dir"][ev])
        bucket["rp"].append(lbl_p["ret_pts"][ev])

    def _agg(bucket: Dict[str, List[np.ndarray]]) -> Dict[str, Any]:
        if not bucket["p"]:
            return {}
        P = np.concatenate(bucket["p"], axis=0)
        Y = np.concatenate(bucket["y"], axis=0)
        RP = np.concatenate(bucket["rp"], axis=0)
        out = {}
        for j, h in enumerate(HORIZONS_ALL):
            thr20 = float(val_confs_h[j])
            conf = np.abs(P[:, j] - 0.5)
            m = conf >= thr20
            pred_d = np.where(P[:, j] >= 0.5, 1.0, -1.0)
            corr = (pred_d > 0) == (Y[:, j] > 0.5)
            sret = pred_d * RP[:, j]
            try:
                auc = float(roc_auc_score(Y[:, j], P[:, j]))
            except Exception:
                auc = 0.5
            out[f"+{h}m"] = {
                "n": int(len(Y)),
                "auc": round(auc, 4),
                "top20_n": int(m.sum()),
                "top20_wr": round(float(corr[m].mean() * 100.0), 2) if m.sum() else 0.0,
                "top20_pts": round(float(sret[m].mean()), 2) if m.sum() else 0.0,
            }
        return out

    return {"pure_5m_close": _agg(res_pure), "intra_bar_rolling_1m": _agg(res_intra)}


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
def run_academy01(variant: str = "v1", skip_1m_ctrl: bool = False) -> Dict[str, Any]:
    t0_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== ACADEMY-01 ({variant}) on device={device} ===", flush=True)

    df_5m, (m1_ts, m1_o, m1_h, m1_l, m1_c) = load_5m_and_1m()
    ts_5m = df_5m["ts"].to_numpy(dtype=np.int64)
    c_5m = df_5m["close"].to_numpy(dtype=np.float64)
    atr_5m = compute_atr_array(df_5m)
    feat_5m = build_price_features_causal(df_5m)
    use_v3 = variant == "v3"
    extra_5m = build_extra_v3_features(df_5m, feat_5m) if use_v3 else None
    lbl_5m = compute_exact_1m_labels(ts_5m, c_5m, atr_5m, m1_ts, m1_h, m1_l, m1_c, bar_sec=BAR_SEC)

    n_5m = len(df_5m)
    idx_all_5m = np.arange(n_5m, dtype=np.int64)
    eligible_5m = (idx_all_5m >= WARMUP_5M) & lbl_5m["all_valid"]
    print(f"[DATA 5m] rows={n_5m:,} eligible={int(eligible_5m.sum()):,} feats_price={len(BAR_PRICE_COLS)}", flush=True)

    # Prepare 1m control features once (only for v1 or if not skipped)
    do_1m_ctrl = (variant == "v1") and (not skip_1m_ctrl)
    feat_1m = None
    lbl_1m = None
    atr_1m = None
    ts_1m_valid_map = None
    if do_1m_ctrl:
        print("[DATA 1m] Building causal 1m features & exact labels for control...", flush=True)
        dt_1m = pd.to_datetime(m1_ts, unit="s", utc=True)
        df_1m = pd.DataFrame({
            "dt": dt_1m,
            "ts": m1_ts,
            "open": m1_o,
            "high": m1_h,
            "low": m1_l,
            "close": m1_c,
        })
        atr_1m = compute_atr_array(df_1m)
        feat_1m = build_price_features_causal(df_1m)
        # Note: a 1m bar starting at ts_5m + 240 closes at ts_5m + 300 — exact same timestamp as 5m close!
        lbl_1m = compute_exact_1m_labels(m1_ts, m1_c, atr_1m, m1_ts, m1_h, m1_l, m1_c, bar_sec=60)
        # Map 5m close_ts -> 1m bar index whose close matches `ts_5m + 300` (i.e. m1_ts == ts_5m + 240)
        target_1m_start = ts_5m + 240
        pos_1m = np.searchsorted(m1_ts, target_1m_start, side="left")
        ok_map = (pos_1m < len(m1_ts)) & (m1_ts[np.minimum(pos_1m, len(m1_ts) - 1)] == target_1m_start)
        ts_1m_valid_map = (pos_1m, ok_map)
        del df_1m
        print(f"[DATA 1m] rows={len(m1_ts):,} matched_5m_closes={int(ok_map.sum()):,}", flush=True)

    # Storage for OOS predictions parquet (aligned on 5m bars)
    oos_rows: List[pd.DataFrame] = []
    report: Dict[str, Any] = {
        "ticket": "ACADEMY-01",
        "variant": variant,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "horizons": list(HORIZONS_ALL),
        "mfe_horizons": list(MFE_HORIZONS),
        "seq_len": SEQ_LEN,
        "embargo_sec": EMBARGO_SEC,
        "years": {},
        "summary_2023_2025": {},
        "summary_all_4y": {},
        "intra_bar_test": {},
    }

    saved_pre2026: Optional[Dict[str, Any]] = None
    saved_2025_for_intra: Optional[Dict[str, Any]] = None

    price_cols_used = list(BAR_PRICE_COLS) + (list(extra_5m.columns) if extra_5m is not None else [])
    base_price_mat = (
        np.column_stack([feat_5m[BAR_PRICE_COLS].to_numpy(dtype=np.float64), extra_5m.to_numpy(dtype=np.float64)])
        if extra_5m is not None
        else feat_5m[BAR_PRICE_COLS].to_numpy(dtype=np.float64)
    )

    for yr in WF_YEARS:
        t_yr = time.time()
        sp = make_expanding_splits(ts_5m, lbl_5m["label_end_ts"], yr, EMBARGO_SEC, fit_frac=0.85)
        fit_idx = np.flatnonzero(sp["fit_mask"] & eligible_5m)
        val_idx = np.flatnonzero(sp["val_mask"] & eligible_5m)
        tst_idx = np.flatnonzero(sp["test_mask"] & eligible_5m)
        # Purge guard assertions
        assert int(lbl_5m["label_end_ts"][fit_idx].max()) < sp["fit_end_ts"]
        assert int(lbl_5m["label_end_ts"][fit_idx].max()) < sp["test_start_ts"] - EMBARGO_SEC
        assert int(lbl_5m["label_end_ts"][val_idx].max()) < sp["test_start_ts"] - EMBARGO_SEC
        assert int(ts_5m[tst_idx].min()) >= sp["test_start_ts"]

        # Fit native 5m HMM v2.1 strictly on fit_end_ts
        hmm_5m = fit_hmm_5m_train_only(feat_5m, ts_5m, sp["fit_end_ts"])
        hmm_arr = filter_hmm_7col(hmm_5m, feat_5m)
        X_5m = np.column_stack([base_price_mat, hmm_arr[:, :4]])

        # Model 1: 5m Multi-Horizon TCN (V3 = 3-seed ensemble)
        seeds = (42, 1337, 2027) if variant == "v3" else (42,)
        tcn_runs = []
        for sd in seeds:
            r = train_and_predict_tcn_gpu(
                X_5m,
                lbl_5m["y_dir"],
                lbl_5m["ret_pts"],
                atr_5m,
                lbl_5m["mfe_max_atr"],
                fit_idx,
                val_idx,
                tst_idx,
                variant=variant,
                seq_len=SEQ_LEN,
                batch_size=1024,
                max_epochs=25,
                patience=5,
                seed=sd,
                device=device,
                return_state=(yr in (2025, 2026) and sd == seeds[0]),
            )
            tcn_runs.append(r)

        tcn_val_p = np.mean([r["val_p"] for r in tcn_runs], axis=0)
        tcn_val_mfe = np.mean([r["val_mfe"] for r in tcn_runs], axis=0)
        tcn_tst_p = np.mean([r["test_p"] for r in tcn_runs], axis=0)
        tcn_tst_mfe = np.mean([r["test_mfe"] for r in tcn_runs], axis=0)

        # Control 2: 5m LightGBM
        lgb_res = train_and_predict_lgb(
            X_5m, lbl_5m["y_dir"], lbl_5m["mfe_max_atr"], fit_idx, val_idx, tst_idx, seed=42 + yr
        )

        # Control 3: 1m TCN (only for v1)
        m1_res = None
        if do_1m_ctrl and feat_1m is not None and lbl_1m is not None and ts_1m_valid_map is not None:
            pos_1m, ok_map = ts_1m_valid_map
            sp1 = make_expanding_splits(m1_ts, lbl_1m["label_end_ts"], yr, EMBARGO_SEC, fit_frac=0.85)
            elig1 = (np.arange(len(m1_ts)) >= WARMUP_1M) & lbl_1m["all_valid"]
            fit1 = np.flatnonzero(sp1["fit_mask"] & elig1)
            val1 = np.flatnonzero(sp1["val_mask"] & elig1)
            # Evaluate on EXACT same 5m test close timestamps!
            tst_5m_ok = tst_idx[ok_map[tst_idx]]
            tst1_eval = pos_1m[tst_5m_ok]
            # Use a subsampled val1 for fast early stopping (max 60k)
            val1_es = val1[:: max(1, len(val1) // 60_000)] if len(val1) > 60_000 else val1
            hmm_1m = fit_hmm_5m_train_only(feat_1m, m1_ts, sp1["fit_end_ts"], max_fit_bars=60_000)
            hmm_1m_arr = filter_hmm_7col(hmm_1m, feat_1m)
            X_1m = np.column_stack([feat_1m[BAR_PRICE_COLS].to_numpy(dtype=np.float64), hmm_1m_arr[:, :4]])
            m1_raw = train_and_predict_tcn_gpu(
                X_1m,
                lbl_1m["y_dir"],
                lbl_1m["ret_pts"],
                atr_1m,
                lbl_1m["mfe_max_atr"],
                fit1,
                val1_es,
                tst1_eval,
                variant="v1",
                seq_len=SEQ_LEN,
                batch_size=2048,
                max_epochs=15,
                patience=4,
                max_batches_per_epoch=128,
                seed=42,
                device=device,
            )
            # Align back to tst_idx
            m1_tst_p = np.full((len(tst_idx), len(HORIZONS_ALL)), np.nan, dtype=np.float32)
            pos_in_tst = np.flatnonzero(ok_map[tst_idx])
            m1_tst_p[pos_in_tst] = m1_raw["test_p"]
            m1_res = {"val_p": m1_raw["val_p"], "test_p": m1_tst_p, "best_epoch": m1_raw["best_epoch"]}

        # Evaluate metrics per model & horizon
        yr_rep: Dict[str, Any] = {
            "n_fit": int(len(fit_idx)),
            "n_val": int(len(val_idx)),
            "n_test": int(len(tst_idx)),
            "tcn_best_epochs": [r["best_epoch"] for r in tcn_runs],
            "hmm_p90": round(float(np.quantile(hmm_arr[fit_idx, 0], 0.90)), 4),
            "models": {"tcn_5m": {}, "lgb_5m": {}},
            "tcn_mfe_ic": {},
            "tcn_regime_5m": {},
        }
        val_confs_h = np.array([float(np.quantile(np.abs(tcn_val_p[:, j] - 0.5), 0.80)) for j in range(len(HORIZONS_ALL))])
        for j, h in enumerate(HORIZONS_ALL):
            hk = f"+{h}m"
            yr_rep["models"]["tcn_5m"][hk] = eval_direction_metrics(
                tcn_val_p[:, j], tcn_tst_p[:, j], lbl_5m["y_dir"][tst_idx, j], lbl_5m["ret_pts"][tst_idx, j]
            )
            yr_rep["models"]["lgb_5m"][hk] = eval_direction_metrics(
                lgb_res["val_p"][:, j], lgb_res["test_p"][:, j], lbl_5m["y_dir"][tst_idx, j], lbl_5m["ret_pts"][tst_idx, j]
            )
            if m1_res is not None:
                m_ok = np.isfinite(m1_res["test_p"][:, j])
                yr_rep["models"].setdefault("tcn_1m", {})[hk] = eval_direction_metrics(
                    m1_res["val_p"][:, j],
                    m1_res["test_p"][m_ok, j],
                    lbl_5m["y_dir"][tst_idx[m_ok], j],
                    lbl_5m["ret_pts"][tst_idx[m_ok], j],
                )
            if h in (1, 3, 5):
                yr_rep["tcn_regime_5m"][hk] = eval_regime_breakdown(
                    tcn_val_p[:, j],
                    tcn_tst_p[:, j],
                    lbl_5m["y_dir"][tst_idx, j],
                    lbl_5m["ret_pts"][tst_idx, j],
                    hmm_arr[tst_idx, 6].astype(np.int64),
                )

        for j, hm in enumerate(MFE_HORIZONS):
            ic = float(spearmanr(tcn_tst_mfe[:, j], lbl_5m["mfe_max_atr"][tst_idx, j]).statistic)
            ic_lgb = float(spearmanr(lgb_res["test_mfe"][:, j], lbl_5m["mfe_max_atr"][tst_idx, j]).statistic)
            yr_rep["tcn_mfe_ic"][f"mfe_{hm}m"] = round(ic if np.isfinite(ic) else 0.0, 4)
            yr_rep["tcn_mfe_ic"][f"lgb_mfe_{hm}m"] = round(ic_lgb if np.isfinite(ic_lgb) else 0.0, 4)

        report["years"][str(yr)] = yr_rep

        # Print concise progress line
        m1 = yr_rep["models"]["tcn_5m"]["+1m"]
        m3 = yr_rep["models"]["tcn_5m"]["+3m"]
        m5 = yr_rep["models"]["tcn_5m"]["+5m"]
        l1 = yr_rep["models"]["lgb_5m"]["+1m"]
        print(
            f"  [WF {yr}] ({time.time() - t_yr:.1f}s) "
            f"TCN +1m AUC={m1['auc']:.3f} top20={m1['top20']['wr']}%({m1['top20']['avg_gross_pts']:+.1f}) "
            f"top10={m1['top10']['wr']}%({m1['top10']['avg_gross_pts']:+.1f}) | "
            f"+3m top10={m3['top10']['wr']}% | +5m top10={m5['top10']['wr']}% | "
            f"LGB +1m top20={l1['top20']['wr']}% | MFE5 IC={yr_rep['tcn_mfe_ic']['mfe_5m']:.3f}",
            flush=True,
        )

        # Save OOS row slice
        df_o = pd.DataFrame({
            "ts": ts_5m[tst_idx],
            "close_ts": lbl_5m["close_ts"][tst_idx],
            "year": np.full(len(tst_idx), yr, dtype=np.int32),
            "close": c_5m[tst_idx].astype(np.float32),
            "atr": atr_5m[tst_idx].astype(np.float32),
            "hmm_p_shock": hmm_arr[tst_idx, 0].astype(np.float32),
            "hmm_entropy": hmm_arr[tst_idx, 1].astype(np.float32),
            "hmm_kl": hmm_arr[tst_idx, 2].astype(np.float32),
            "hmm_dq_speed": hmm_arr[tst_idx, 3].astype(np.float32),
            "hmm_state": hmm_arr[tst_idx, 6].astype(np.int8),
            "hmm_p90": np.full(len(tst_idx), float(np.quantile(hmm_arr[fit_idx, 0], 0.90)), dtype=np.float32),
        })
        for j, h in enumerate(HORIZONS_ALL):
            df_o[f"tcn_p_{h}m"] = tcn_tst_p[:, j].astype(np.float32)
            df_o[f"tcn_val_thr20_{h}m"] = np.full(len(tst_idx), float(val_confs_h[j]), dtype=np.float32)
            df_o[f"tcn_val_thr10_{h}m"] = np.full(
                len(tst_idx), float(np.quantile(np.abs(tcn_val_p[:, j] - 0.5), 0.90)), dtype=np.float32
            )
            df_o[f"lgb_p_{h}m"] = lgb_res["test_p"][:, j].astype(np.float32)
            df_o[f"y_dir_{h}m"] = lbl_5m["y_dir"][tst_idx, j].astype(np.int8)
            df_o[f"ret_pts_{h}m"] = lbl_5m["ret_pts"][tst_idx, j].astype(np.float32)
            if m1_res is not None:
                df_o[f"tcn1m_p_{h}m"] = m1_res["test_p"][:, j].astype(np.float32)
        for j, hm in enumerate(MFE_HORIZONS):
            df_o[f"tcn_mfe_{hm}m"] = tcn_tst_mfe[:, j].astype(np.float32)
            df_o[f"lgb_mfe_{hm}m"] = lgb_res["test_mfe"][:, j].astype(np.float32)
            df_o[f"true_mfe_{hm}m"] = lbl_5m["mfe_max_atr"][tst_idx, j].astype(np.float32)
        oos_rows.append(df_o)

        if yr == 2025:
            saved_2025_for_intra = {
                "state_dict": tcn_runs[0]["state_dict"],
                "scaler": tcn_runs[0]["scaler"],
                "hmm_payload": hmm_5m.to_payload(),
                "val_confs_h": val_confs_h,
                "n_inputs": X_5m.shape[1],
                "start_ts": sp["test_start_ts"],
                "end_ts": sp["test_end_ts"],
            }
        if yr == 2026:
            saved_pre2026 = {
                "variant": variant,
                "price_cols": price_cols_used,
                "hmm_cols": list(HMM_FEATURE_COLS),
                "seq_len": SEQ_LEN,
                "horizons": list(HORIZONS_ALL),
                "mfe_horizons": list(MFE_HORIZONS),
                "train_cutoff_ts": sp["test_start_ts"] - EMBARGO_SEC,
                "state_dict": tcn_runs[0]["state_dict"],
                "scaler": tcn_runs[0]["scaler"],
                "hmm_payload": hmm_5m.to_payload(),
                "hmm_p90": float(np.quantile(hmm_arr[fit_idx, 0], 0.90)),
                "val_confs_20": val_confs_h.tolist(),
                "val_confs_10": [float(np.quantile(np.abs(tcn_val_p[:, j] - 0.5), 0.90)) for j in range(len(HORIZONS_ALL))],
                "n_inputs": int(X_5m.shape[1]),
                "val_mfe_q": {
                    f"mfe_{hm}m": {
                        "q50": float(np.quantile(tcn_val_mfe[:, j], 0.50)),
                        "q75": float(np.quantile(tcn_val_mfe[:, j], 0.75)),
                    }
                    for j, hm in enumerate(MFE_HORIZONS)
                },
            }

    # Intra-bar rolling test on 2025 (and 2026) using frozen 5m TCN weights
    from btc_v8_rl.hmm_v2 import CausalForwardHMMv2
    for label_yr, pack in (("2025", saved_2025_for_intra), ("2026", saved_pre2026)):
        if pack is None:
            continue
        start_ts = int(pd.Timestamp(f"{label_yr}-01-01T00:00:00Z").timestamp())
        end_ts = int(pd.Timestamp(f"{int(label_yr)+1}-01-01T00:00:00Z").timestamp())
        end_ts = min(end_ts, int(m1_ts[-1]))
        hmm_obj = CausalForwardHMMv2.from_payload(pack["hmm_payload"])
        vc = pack["val_confs_h"] if "val_confs_h" in pack else np.array(pack["val_confs_20"])
        report["intra_bar_test"][label_yr] = eval_intrabars_5m_tcn(
            pack["state_dict"],
            pack["scaler"],
            hmm_obj,
            variant,
            pack["n_inputs"],
            m1_ts, m1_o, m1_h, m1_l, m1_c,
            start_ts, end_ts, vc, device, use_v3_feats=use_v3,
        )

    # Summarize 2023-2025 (selection set) and all 4 years
    def _summarize_years(yrs: Sequence[int]) -> Dict[str, Any]:
        out = {}
        for mname in report["years"][str(yrs[0])]["models"].keys():
            out[mname] = {}
            for h in HORIZONS_ALL:
                hk = f"+{h}m"
                aucs = [report["years"][str(y)]["models"][mname][hk]["auc"] for y in yrs]
                t20_wr = [report["years"][str(y)]["models"][mname][hk]["top20"]["wr"] for y in yrs]
                t20_pt = [report["years"][str(y)]["models"][mname][hk]["top20"]["avg_gross_pts"] for y in yrs]
                t10_wr = [report["years"][str(y)]["models"][mname][hk]["top10"]["wr"] for y in yrs]
                t10_pt = [report["years"][str(y)]["models"][mname][hk]["top10"]["avg_gross_pts"] for y in yrs]
                out[mname][hk] = {
                    "auc_mean": round(float(np.mean(aucs)), 4),
                    "top20_wr_mean": round(float(np.mean(t20_wr)), 2),
                    "top20_wr_min": round(float(np.min(t20_wr)), 2),
                    "top20_pts_mean": round(float(np.mean(t20_pt)), 2),
                    "top20_ge57_yrs": int(sum(w >= 57.0 and p > 0 for w, p in zip(t20_wr, t20_pt))),
                    "top10_wr_mean": round(float(np.mean(t10_wr)), 2),
                    "top10_wr_min": round(float(np.min(t10_wr)), 2),
                    "top10_pts_mean": round(float(np.mean(t10_pt)), 2),
                    "top10_ge57_yrs": int(sum(w >= 57.0 and p > 0 for w, p in zip(t10_wr, t10_pt))),
                    "top10_ge60_yrs": int(sum(w >= 60.0 and p > 0 for w, p in zip(t10_wr, t10_pt))),
                }
        return out

    report["summary_2023_2025"] = _summarize_years((2023, 2024, 2025))
    report["summary_all_4y"] = _summarize_years(WF_YEARS)

    # Gate check: at least one +1m..+5m horizon achieves Top 10-20% WR >= 57% in >= 3/4 years & positive pts
    best_h = None
    best_score = -1.0
    for h in (1, 2, 3, 5):
        s = report["summary_all_4y"]["tcn_5m"][f"+{h}m"]
        sc = max(s["top20_wr_mean"], s["top10_wr_mean"])
        if sc > best_score:
            best_score = sc
            best_h = f"+{h}m"
    passed = any(
        report["summary_all_4y"]["tcn_5m"][f"+{h}m"]["top20_ge57_yrs"] >= 3
        or report["summary_all_4y"]["tcn_5m"][f"+{h}m"]["top10_ge57_yrs"] >= 3
        for h in (1, 2, 3, 5)
    )
    report["go_gate_pass"] = bool(passed)
    report["best_short_horizon"] = best_h
    report["best_short_wr_mean"] = round(float(best_score), 2)
    report["elapsed_sec"] = round(time.time() - t0_all, 2)

    # Persist artifacts (save variant-specific files AND update canonical only if v1 or better on 2023-2025!)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    rep_var = MODELS_DIR / f"academy01_tcn_report_{variant}.json"
    with open(rep_var, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    oos_df = pd.concat(oos_rows, ignore_index=True)
    oos_var = MODELS_DIR / f"academy01_oos_preds_{variant}.parquet"
    oos_df.to_parquet(oos_var, index=False)

    # Decide if this variant becomes the canonical model (selection strictly on 2023-2025!)
    sel_score_cur = max(
        max(report["summary_2023_2025"]["tcn_5m"][f"+{h}m"]["top10_wr_mean"],
            report["summary_2023_2025"]["tcn_5m"][f"+{h}m"]["top20_wr_mean"])
        for h in (1, 2, 3, 5)
    )
    canon_rep = MODELS_DIR / "academy01_tcn_report.json"
    is_best = True
    if canon_rep.exists():
        try:
            old = json.loads(canon_rep.read_text(encoding="utf-8"))
            sel_score_old = max(
                max(old["summary_2023_2025"]["tcn_5m"][f"+{h}m"]["top10_wr_mean"],
                    old["summary_2023_2025"]["tcn_5m"][f"+{h}m"]["top20_wr_mean"])
                for h in (1, 2, 3, 5)
            )
            is_best = sel_score_cur >= sel_score_old
        except Exception:
            is_best = True

    if is_best:
        with open(canon_rep, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        oos_df.to_parquet(MODELS_DIR / "academy01_oos_preds.parquet", index=False)
        if saved_pre2026 is not None:
            torch.save(saved_pre2026, MODELS_DIR / "academy01_tcn_pre2026.pt")

            # Also fit & save frozen <= 2026-10-30 - 3d checkpoint for blind Nov/Dec exams!
            print("[SAVE] Fitting frozen pre-Nov2026 TCN checkpoint (<= 2026-10-27)...", flush=True)
            cut_nov = int(pd.Timestamp("2026-10-30T00:00:00Z").timestamp()) - EMBARGO_SEC
            sp_nov = make_cutoff_split(ts_5m, lbl_5m["label_end_ts"], cut_nov + EMBARGO_SEC, cut_nov + 86400 * 100, EMBARGO_SEC, fit_frac=0.88)
            f_nov = np.flatnonzero(sp_nov["fit_mask"] & eligible_5m)
            v_nov = np.flatnonzero(sp_nov["val_mask"] & eligible_5m)
            hmm_nov = fit_hmm_5m_train_only(feat_5m, ts_5m, sp_nov["fit_end_ts"])
            hmm_nov_arr = filter_hmm_7col(hmm_nov, feat_5m)
            X_nov = np.column_stack([base_price_mat, hmm_nov_arr[:, :4]])
            r_nov = train_and_predict_tcn_gpu(
                X_nov, lbl_5m["y_dir"], lbl_5m["ret_pts"], atr_5m, lbl_5m["mfe_max_atr"],
                f_nov, v_nov, v_nov[:10],
                variant=variant, seq_len=SEQ_LEN, batch_size=1024, max_epochs=25, patience=5,
                seed=42, device=device, return_state=True,
            )
            pre_nov_pack = {
                "variant": variant,
                "price_cols": price_cols_used,
                "hmm_cols": list(HMM_FEATURE_COLS),
                "seq_len": SEQ_LEN,
                "horizons": list(HORIZONS_ALL),
                "mfe_horizons": list(MFE_HORIZONS),
                "train_cutoff_ts": cut_nov,
                "state_dict": r_nov["state_dict"],
                "scaler": r_nov["scaler"],
                "hmm_payload": hmm_nov.to_payload(),
                "hmm_p90": float(np.quantile(hmm_nov_arr[f_nov, 0], 0.90)),
                "val_confs_20": [float(np.quantile(np.abs(r_nov["val_p"][:, j] - 0.5), 0.80)) for j in range(len(HORIZONS_ALL))],
                "val_confs_10": [float(np.quantile(np.abs(r_nov["val_p"][:, j] - 0.5), 0.90)) for j in range(len(HORIZONS_ALL))],
                "n_inputs": int(X_nov.shape[1]),
                "val_mfe_q": {
                    f"mfe_{hm}m": {
                        "q50": float(np.quantile(r_nov["val_mfe"][:, j], 0.50)),
                        "q75": float(np.quantile(r_nov["val_mfe"][:, j], 0.75)),
                    }
                    for j, hm in enumerate(MFE_HORIZONS)
                },
            }
            torch.save(pre_nov_pack, MODELS_DIR / "academy01_tcn_pre_nov2026.pt")

    print(
        f"=== ACADEMY-01 ({variant}) DONE in {report['elapsed_sec']}s | "
        f"GO={passed} | best_h={best_h} ({best_score:.2f}%) | canonical={is_best} ===",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("v1", "v2", "v3"), default="v1")
    parser.add_argument("--skip-1m-ctrl", action="store_true")
    args = parser.parse_args()
    run_academy01(variant=args.variant, skip_1m_ctrl=args.skip_1m_ctrl)


if __name__ == "__main__":
    main()
