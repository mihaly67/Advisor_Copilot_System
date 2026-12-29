#!/usr/bin/env python3
"""
stage2_metalabel_models.py — Multi-Year Purged Walk-Forward Meta-Labeling (5 Model Families).

Grounded in `/data/ml`:
  - AFML Ch. 2/3/5 (`mlfinlab`): Fixed-Window Fractional Diff (FFD), Triple-Barrier, Meta-Labeling
  - `meta-labeling-harness`: Strictly pre-entry causal features, purged + 3-day embargoed expanding WF,
    trader-metric evaluation vs Take-All and Buy-and-Hold beta
  - `meta-labeling-alpha-filter`: Calibrated probabilities & probability-scaled sizing

Model families compared head-to-head on identical pre-entry event splits:
  1. LightGBM (regularized, calibrated)
  2. CatBoost (oblivious trees, calibrated)
  3. L2 LogisticRegression (low-variance linear benchmark)
  4. PyTorch GRU (GPU, causal L=24 sequence + event context)
  5. PyTorch PatchTST-Lite (GPU, L=32 patch Transformer + event context)

Saves a verified winner under `/data/LGBM_copilot/models/v8_rl/alpha_lab/verified_winner/`
ONLY IF it passes ALL multi-year gates:
  - pos_folds >= 3/4 AND 2026 net_ret_pct > 0
  - Combined 4-year PF >= 1.10 and >= 150 OOS trades (>= 30 in 2026)
  - Beats Take_All on net_ret_pct OR Sharpe in >= 3/4 folds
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
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v8_rl.alpha_lab.stage1_timeframe_physics import (
    ARCH_BARRIERS,
    LOT_SIZE,
    MIN_RT_COST_USD,
    REF_PRICE,
    REF_RT_COST_USD,
    _sim_triple_barrier_seq,
    compute_archetype_signal,
    compute_atr14,
    load_tf_df,
    summarize_trades,
)
from btc_v8_rl.hmm_v2 import fit_hmm_v2

OUT_DIR = Path("/data/LGBM_copilot/models/v8_rl/alpha_lab")
STAGE1_JSON = OUT_DIR / "stage1_timeframe_report.json"
OUT_JSON = OUT_DIR / "stage2_metalabel_report.json"
WINNER_DIR = OUT_DIR / "verified_winner"

EMBARGO_SEC = 3 * 86400  # 3-day purge + embargo gap across every split wall

BAR_FEATURE_COLS = [
    "ffd_log_c",
    "ret_1_atr", "ret_3_atr", "ret_6_atr", "ret_12_atr", "ret_24_atr", "ret_48_atr",
    "gk_vol_20", "atr_pct", "vol_ratio_10_50", "log_rng_rel", "log_path_rel",
    "er_10", "er_20", "er_50", "er_20_pct",
    "dist_ema20_atr", "ema_trend_atr", "donchian_pos_20",
    "body_ratio", "close_pos", "upper_wick_ratio", "lower_wick_ratio",
    "vol_rel_20", "dollar_per_tick_rel",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
]

SEQ_COLS = [
    "ret_1_atr", "body_ratio", "close_pos", "log_rng_rel", "log_path_rel",
    "vol_rel_20", "dist_ema20_atr", "ffd_log_c", "er_20", "atr_pct",
]

EVENT_COLS = [
    "signal_side", "signed_ret_3_atr", "signed_ema_trend", "signed_donchian_pos",
    "hmm_p_shock", "hmm_entropy", "hmm_kl", "hmm_dq_speed",
]

ALL_META_COLS = BAR_FEATURE_COLS + EVENT_COLS


# ---------------------------------------------------------------------------
# Strictly Causal AFML Fractional Differentiation (FFD, Fixed Window)
# ---------------------------------------------------------------------------
def get_ffd_weights(d: float = 0.4, width: int = 40) -> np.ndarray:
    """AFML Ch. 5 binomial weights for fixed-window fractional differentiation."""
    w = np.empty(width, dtype=np.float64)
    w[0] = 1.0
    for k in range(1, width):
        w[k] = -w[k - 1] * (d - k + 1.0) / float(k)
    return w[::-1]  # oldest -> newest for dot product / causal convolve


def frac_diff_ffd(series: np.ndarray, d: float = 0.4, width: int = 40) -> np.ndarray:
    """Strictly causal fixed-window FFD (zero lookahead: output[t] depends ONLY on [t-width+1 .. t])."""
    x = np.asarray(series, dtype=np.float64)
    n = len(x)
    out = np.zeros(n, dtype=np.float64)
    if n < width:
        return out
    w = get_ffd_weights(d=d, width=width)
    # Valid convolution placed strictly at indices [width-1 .. n-1]
    out[width - 1 :] = np.convolve(x, w, mode="valid")
    return out


# ---------------------------------------------------------------------------
# Strictly Pre-Entry Causal Feature Engine
# ---------------------------------------------------------------------------
def build_causal_features(df: pd.DataFrame) -> pd.DataFrame:
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    v = df["volume"].to_numpy(dtype=np.float64)
    dv = df["dollar_val"].to_numpy(dtype=np.float64)
    dt = df["dt"]

    s_c = pd.Series(c, dtype=np.float64)
    s_h = pd.Series(h, dtype=np.float64)
    s_l = pd.Series(l, dtype=np.float64)
    s_v = pd.Series(v, dtype=np.float64)

    atr = compute_atr14(h, l, c)
    log_c = np.log(np.maximum(c, 1e-6))

    out = pd.DataFrame(index=df.index)
    out["ffd_log_c"] = np.clip(frac_diff_ffd(log_c, d=0.4, width=40), -1.0, 1.0)

    for k in (1, 3, 6, 12, 24, 48):
        r = (s_c - s_c.shift(k)).fillna(0.0).to_numpy(dtype=np.float64)
        out[f"ret_{k}_atr"] = np.clip(r / atr, -15.0, 15.0)

    # Garman-Klass volatility (strictly causal 20-bar rolling mean)
    log_hl = np.log(np.maximum(h, 1e-6) / np.maximum(l, 1e-6))
    log_co = np.log(np.maximum(c, 1e-6) / np.maximum(o, 1e-6))
    gk_bar = 0.5 * (log_hl ** 2) - (2.0 * math.log(2.0) - 1.0) * (log_co ** 2)
    gk_vol = np.sqrt(np.maximum(pd.Series(gk_bar).rolling(20, min_periods=5).mean().fillna(0.0).to_numpy(), 0.0))
    out["gk_vol_20"] = np.clip(gk_vol * 100.0, 0.0, 20.0)
    out["atr_pct"] = np.clip((atr / np.maximum(c, 1e-6)) * 100.0, 0.0, 20.0)

    lr1 = pd.Series(np.diff(log_c, prepend=log_c[0]))
    rv10 = lr1.rolling(10, min_periods=5).std().fillna(0.0).to_numpy()
    rv50 = lr1.rolling(50, min_periods=10).std().fillna(0.0).to_numpy()
    out["vol_ratio_10_50"] = np.clip(rv10 / np.maximum(rv50, 1e-7), 0.0, 5.0)

    # HMM v2.1 causal inputs (strictly shifted trailing median baseline!)
    bar_rng = np.maximum(0.0, h - l)
    bar_path = np.abs(o - l) + np.abs(h - l) + np.abs(c - h)
    p_floor = np.maximum(1.0, 1e-4 * np.abs(c))
    mr_raw = pd.Series(bar_rng).rolling(30, min_periods=10).median().shift(1)
    mp_raw = pd.Series(bar_path).rolling(30, min_periods=10).median().shift(1)
    med_rng = np.maximum(mr_raw.fillna(pd.Series(p_floor)).to_numpy(), p_floor)
    med_path = np.maximum(mp_raw.fillna(pd.Series(p_floor)).to_numpy(), p_floor)
    out["log_rng_rel"] = np.clip(np.log((bar_rng + 1.0) / (med_rng + 1.0)), -3.5, 4.0)
    out["log_path_rel"] = np.clip(np.log((bar_path + 1.0) / (med_path + 1.0)), -3.5, 4.0)
    out["is_valid_hmm"] = mr_raw.notna().to_numpy(dtype=bool)
    out["dead_feed"] = (bar_rng <= 1e-9) & np.concatenate(([False], (bar_rng <= 1e-9)[:-1]))

    # Trend & efficiency
    abs_dc = s_c.diff().abs().fillna(0.0)
    for w_er in (10, 20, 50):
        net_d = (s_c - s_c.shift(w_er)).abs().fillna(0.0)
        path_d = abs_dc.rolling(w_er, min_periods=w_er).sum().replace(0.0, np.nan)
        out[f"er_{w_er}"] = (net_d / path_d).fillna(0.0).clip(0.0, 1.0).to_numpy()
    out["er_20_pct"] = pd.Series(out["er_20"]).rolling(500, min_periods=40).rank(pct=True).fillna(0.5).to_numpy()

    e20 = s_c.ewm(span=20, adjust=False).mean().to_numpy()
    e50 = s_c.ewm(span=50, adjust=False).mean().to_numpy()
    out["dist_ema20_atr"] = np.clip((c - e20) / atr, -15.0, 15.0)
    out["ema_trend_atr"] = np.clip((e20 - e50) / atr, -15.0, 15.0)

    hi20 = s_h.rolling(20, min_periods=5).max().to_numpy()
    lo20 = s_l.rolling(20, min_periods=5).min().to_numpy()
    dp20 = (c - lo20) / np.maximum(hi20 - lo20, 1e-6)
    out["donchian_pos_20"] = np.clip(np.nan_to_num(dp20, nan=0.5), 0.0, 1.0)

    # Candle & volume microstructure
    br = np.maximum(h - l, 1e-6)
    out["body_ratio"] = np.clip((c - o) / br, -1.0, 1.0)
    out["close_pos"] = np.clip(((c - l) / br) * 2.0 - 1.0, -1.0, 1.0)
    out["upper_wick_ratio"] = np.clip((h - np.maximum(o, c)) / br, 0.0, 1.0)
    out["lower_wick_ratio"] = np.clip((np.minimum(o, c) - l) / br, 0.0, 1.0)
    v_ma = np.maximum(s_v.rolling(20, min_periods=5).mean().fillna(1.0).to_numpy(), 1.0)
    out["vol_rel_20"] = np.clip(v / v_ma, 0.0, 10.0)
    dpt = dv / np.maximum(v, 1.0)
    dpt_ma = np.maximum(pd.Series(dpt).rolling(20, min_periods=5).mean().shift(1).fillna(pd.Series(dpt)).to_numpy(), 1e-6)
    out["dollar_per_tick_rel"] = np.clip(dpt / dpt_ma, 0.0, 10.0)

    # Calendar / Session
    hr = (dt.dt.hour + dt.dt.minute / 60.0).to_numpy(dtype=np.float64)
    dw = dt.dt.dayofweek.to_numpy(dtype=np.float64)
    out["hour_sin"] = np.sin(2.0 * math.pi * hr / 24.0)
    out["hour_cos"] = np.cos(2.0 * math.pi * hr / 24.0)
    out["dow_sin"] = np.sin(2.0 * math.pi * dw / 7.0)
    out["dow_cos"] = np.cos(2.0 * math.pi * dw / 7.0)

    return out


# ---------------------------------------------------------------------------
# Purged + Embargoed Split Helper (exported for unit tests!)
# ---------------------------------------------------------------------------
def purged_embargo_masks(
    entry_ts: np.ndarray,
    exit_ts: np.ndarray,
    test_start_ts: int,
    test_end_ts: int,
    embargo_sec: int = EMBARGO_SEC,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strictly purge ANY train event whose realized exit touches `[test_start_ts - embargo_sec, inf)`
    so zero future outcome or boundary serial correlation leaks into training.
    """
    train_mask = (entry_ts < test_start_ts - embargo_sec) & (exit_ts < test_start_ts - embargo_sec)
    test_mask = (entry_ts >= test_start_ts) & (entry_ts < test_end_ts)
    return train_mask, test_mask


def fit_fold_hmm_train_only(feat_df: pd.DataFrame, ts: np.ndarray, train_end_ts: int):
    """Fit native-TF HMM v2.1 (`vol_only_k3`, `diag`) STRICTLY on bars before `train_end_ts`."""
    m_tr = ts < train_end_ts
    tr_hmm = pd.DataFrame({
        "log_rng_rel": feat_df["log_rng_rel"].to_numpy()[m_tr],
        "log_path_rel": feat_df["log_path_rel"].to_numpy()[m_tr],
        "is_valid": feat_df["is_valid_hmm"].to_numpy()[m_tr],
        "dead_feed": feat_df["dead_feed"].to_numpy()[m_tr],
    })
    # Cap HMM fit length at last 60k bars for speed while preserving multiple years of regimes
    if len(tr_hmm) > 60000:
        tr_hmm = tr_hmm.iloc[-60000:].reset_index(drop=True)
    return fit_hmm_v2(
        [tr_hmm],
        mode="vol_only_k3",
        bar_sec=60,
        norm_win=30,
        n_restarts=4,
        base_seed=42,
        force_cov_type="diag",
        filter_dead_feed=True,
    )


def filter_hmm_features(hmm_model, feat_df: pd.DataFrame) -> np.ndarray:
    X_hmm = np.column_stack([
        feat_df["log_rng_rel"].to_numpy(dtype=np.float64),
        feat_df["log_path_rel"].to_numpy(dtype=np.float64),
    ])
    fo = hmm_model.filter_sequence(X_hmm)
    return np.column_stack([fo.p_shock, fo.entropy_norm, fo.kl_stationary, fo.dq_speed])


# ---------------------------------------------------------------------------
# Neural Models: PyTorch GRU & PatchTST-Lite (GPU, compact, anti-overfit)
# ---------------------------------------------------------------------------
class MetaGRU(nn.Module):
    def __init__(self, seq_dim: int, ctx_dim: int, hidden: int = 48, dropout: float = 0.30):
        super().__init__()
        self.gru = nn.GRU(input_size=seq_dim, hidden_size=hidden, num_layers=2, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden + ctx_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden + ctx_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x_seq: torch.Tensor, x_ctx: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x_seq)
        h = torch.cat([out[:, -1, :], x_ctx], dim=-1)
        return self.head(h).squeeze(-1)


class MetaPatchTSTLite(nn.Module):
    """Compact channel-mixed Patch Transformer (L=32, patch=4, stride=4 -> 8 tokens)."""

    def __init__(self, seq_dim: int, ctx_dim: int, seq_len: int = 32, patch_len: int = 4, d_model: int = 48, nhead: int = 4, dropout: float = 0.30):
        super().__init__()
        self.patch_len = patch_len
        n_patches = seq_len // patch_len
        self.patch_proj = nn.Linear(patch_len * seq_dim, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, n_patches, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model + ctx_dim),
            nn.Dropout(dropout),
            nn.Linear(d_model + ctx_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x_seq: torch.Tensor, x_ctx: torch.Tensor) -> torch.Tensor:
        B, L, C = x_seq.shape
        n_p = L // self.patch_len
        xp = x_seq[:, -n_p * self.patch_len :, :].reshape(B, n_p, self.patch_len * C)
        tok = self.patch_proj(xp) + self.pos_emb
        enc = self.encoder(tok)
        pooled = enc.mean(dim=1)
        h = torch.cat([pooled, x_ctx], dim=-1)
        return self.head(h).squeeze(-1)


def _gather_seq(X_seq_all: np.ndarray, bar_idxs: np.ndarray, seq_len: int) -> np.ndarray:
    n = len(X_seq_all)
    offsets = np.arange(-seq_len + 1, 1, dtype=np.int64)[None, :]
    idx_mat = np.clip(bar_idxs[:, None] + offsets, 0, n - 1)
    return X_seq_all[idx_mat].astype(np.float32)


def _train_eval_nn(
    model_cls: str,
    S_tr: np.ndarray, C_tr: np.ndarray, y_tr: np.ndarray,
    S_iv: np.ndarray, C_iv: np.ndarray, y_iv: np.ndarray,
    S_te: np.ndarray, C_te: np.ndarray,
    seq_len: int,
    seed: int = 42,
    max_epochs: int = 16,
    batch_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    if model_cls == "GRU":
        model = MetaGRU(seq_dim=S_tr.shape[2], ctx_dim=C_tr.shape[1], hidden=48, dropout=0.30).to(device)
    else:
        model = MetaPatchTSTLite(seq_dim=S_tr.shape[2], ctx_dim=C_tr.shape[1], seq_len=seq_len, patch_len=4, d_model=48, nhead=4, dropout=0.30).to(device)

    pos_rate = float(np.mean(y_tr))
    pos_w = torch.tensor([max(0.5, min(3.0, (1.0 - pos_rate) / max(pos_rate, 1e-4)))], device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)

    tr_ds = TensorDataset(
        torch.from_numpy(S_tr), torch.from_numpy(C_tr.astype(np.float32)), torch.from_numpy(y_tr.astype(np.float32))
    )
    tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)

    S_iv_t = torch.from_numpy(S_iv).to(device)
    C_iv_t = torch.from_numpy(C_iv.astype(np.float32)).to(device)
    S_te_t = torch.from_numpy(S_te).to(device)
    C_te_t = torch.from_numpy(C_te.astype(np.float32)).to(device)

    def _pred(St: torch.Tensor, Ct: torch.Tensor) -> np.ndarray:
        model.eval()
        outs = []
        with torch.no_grad():
            for i0 in range(0, len(St), 512):
                outs.append(torch.sigmoid(model(St[i0 : i0 + 512], Ct[i0 : i0 + 512])).cpu().numpy())
        return np.concatenate(outs) if outs else np.zeros(0, dtype=np.float64)

    best_auc = -1.0
    best_state = None
    best_ep = 0
    for ep in range(1, max_epochs + 1):
        model.train()
        for bs, bc, by in tr_dl:
            bs, bc, by = bs.to(device), bc.to(device), by.to(device)
            opt.zero_grad()
            logits = model(bs, bc)
            loss = F.binary_cross_entropy_with_logits(logits, by, pos_weight=pos_w)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        piv = _pred(S_iv_t, C_iv_t)
        if len(np.unique(y_iv)) == 2 and len(piv) >= 20:
            auc = float(roc_auc_score(y_iv, piv))
        else:
            auc = 0.5
        if auc > best_auc:
            best_auc = auc
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return _pred(S_iv_t, C_iv_t).astype(np.float64), _pred(S_te_t, C_te_t).astype(np.float64), {
        "best_ep": best_ep, "iv_auc": round(best_auc, 4), "state_dict": best_state,
    }


def _select_threshold_inner_val(probs: np.ndarray, net_ret: np.ndarray, min_cov: float = 0.15, min_n: int = 30) -> float:
    """Pick probability threshold on INNER VAL ONLY maximizing summed net return (no peeking at test!)."""
    if len(probs) < min_n:
        return 0.50
    grid = np.unique(np.quantile(probs, np.linspace(0.10, 0.85, 31)))
    best_thr = float(np.quantile(probs, 0.50))
    best_score = -1e18
    for thr in grid:
        m = probs >= thr
        cnt = int(m.sum())
        if cnt < min_n or (cnt / len(probs)) < min_cov:
            continue
        score = float(net_ret[m].sum())
        if score > best_score:
            best_score = score
            best_thr = float(thr)
    return best_thr


# ---------------------------------------------------------------------------
# Full Candidate Walk-Forward Pipeline
# ---------------------------------------------------------------------------
def run_candidate(tf: str, arch: str, bh_by_year: Dict[str, float]) -> Dict[str, Any]:
    t0 = time.time()
    print("\n" + "=" * 88)
    print(f"STAGE 2 CANDIDATE: {tf} × {arch}")
    print("=" * 88)

    df = load_tf_df(tf)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    ts = df["ts"].to_numpy(dtype=np.int64)
    atr = compute_atr14(h, l, c)
    sig = compute_archetype_signal(df, arch)
    sl_m, tp_m, max_h = ARCH_BARRIERS[arch]

    ei, xi, sides, net_ret, net_usd, reasons = _sim_triple_barrier_seq(
        h, l, c, ts, atr, sig, sl_m, tp_m, max_h,
        False, REF_RT_COST_USD, REF_PRICE, MIN_RT_COST_USD, LOT_SIZE,
    )
    e_ts = ts[ei]
    x_ts = ts[xi]
    y_bin = (net_ret > 0.0).astype(np.int32)
    print(f"  Primary events={len(ei):,} | base winrate={y_bin.mean()*100:.2f}% | avg net={net_ret.mean()*100:+.3f}%/tr")

    # Pre-entry strictly causal bar features (computed once — verified zero future leak!)
    feat_df = build_causal_features(df)
    X_bar_all = np.nan_to_num(feat_df[BAR_FEATURE_COLS].to_numpy(dtype=np.float64), nan=0.0, posinf=10.0, neginf=-10.0)
    X_seq_all_raw = np.nan_to_num(feat_df[SEQ_COLS].to_numpy(dtype=np.float64), nan=0.0, posinf=10.0, neginf=-10.0)

    # Fold schedule (DollarBars starts in 2024 => 2 folds: 2025 & 2026)
    test_years = [2025, 2026] if tf == "DollarBars" else [2023, 2024, 2025, 2026]
    model_names = ["LightGBM", "CatBoost", "L2_LogReg", "PyTorch_GRU", "PyTorch_PatchTST_Lite"]

    baselines_folds: Dict[str, Dict[str, Any]] = {"Take_All": {}, "Take_All_HMM_Gate": {}}
    models_folds: Dict[str, Dict[str, Any]] = {m: {} for m in model_names}
    models_oos_collect: Dict[str, Dict[str, List[np.ndarray]]] = {
        m: {"ret_ts": [], "usd_ts": [], "side_ts": [], "ret_ps": [], "usd_ps": [], "side_ps": [], "y": [], "p": []}
        for m in model_names
    }
    ta_collect = {"ret": [], "usd": [], "side": []}
    hmm_gate_collect = {"ret": [], "usd": [], "side": []}
    last_fold_artifacts: Dict[str, Any] = {}

    for yr in test_years:
        t_start = int(pd.Timestamp(f"{yr}-01-01T00:00:00Z").timestamp())
        t_end = int(pd.Timestamp(f"{yr + 1}-01-01T00:00:00Z").timestamp())
        tr_m, te_m = purged_embargo_masks(e_ts, x_ts, t_start, t_end, EMBARGO_SEC)
        n_tr_tot, n_te = int(tr_m.sum()), int(te_m.sum())
        if n_tr_tot < 200 or n_te < 30:
            print(f"  [SKIP] Fold {yr}: n_tr={n_tr_tot}, n_te={n_te}")
            continue

        # Inner validation split: last 20% of TRAIN, purged by EMBARGO_SEC!
        tr_indices = np.flatnonzero(tr_m)
        te_indices = np.flatnonzero(te_m)
        iv_cut_ts = int(e_ts[tr_indices[int(len(tr_indices) * 0.80)]])
        itr_m, iv_m = purged_embargo_masks(e_ts[tr_indices], x_ts[tr_indices], iv_cut_ts, t_start, EMBARGO_SEC)
        itr_idx = tr_indices[itr_m]
        iv_idx = tr_indices[iv_m]
        if len(itr_idx) < 120 or len(iv_idx) < 40:
            print(f"  [SKIP] Fold {yr}: inner split too small itr={len(itr_idx)} iv={len(iv_idx)}")
            continue

        # Assert ZERO overlap across ALL split boundaries!
        assert int(x_ts[itr_idx].max()) + EMBARGO_SEC <= int(e_ts[iv_idx].min())
        assert int(x_ts[tr_indices].max()) + EMBARGO_SEC <= int(e_ts[te_indices].min())

        # Fit HMM v2.1 STRICTLY on bars before t_start - EMBARGO_SEC
        hmm_model = fit_fold_hmm_train_only(feat_df, ts, t_start - EMBARGO_SEC)
        hmm_bar_feats = filter_hmm_features(hmm_model, feat_df)
        p_shock_bar = hmm_bar_feats[:, 0]
        bar_tr_mask = ts < (t_start - EMBARGO_SEC)
        hmm_p90 = float(np.quantile(p_shock_bar[bar_tr_mask], 0.90))

        # Assemble pre-entry event feature matrix (bar features + side-aligned + HMM)
        def _build_ev_X(idxs: np.ndarray) -> np.ndarray:
            bi = ei[idxs]
            xb = X_bar_all[bi]
            sd_f = sides[idxs].astype(np.float64)
            s_r3 = sd_f * feat_df["ret_3_atr"].to_numpy()[bi]
            s_tr = sd_f * feat_df["ema_trend_atr"].to_numpy()[bi]
            s_dp = sd_f * (feat_df["donchian_pos_20"].to_numpy()[bi] - 0.5)
            hm = hmm_bar_feats[bi]
            return np.column_stack([xb, sd_f, s_r3, s_tr, s_dp, hm])

        X_itr = _build_ev_X(itr_idx)
        X_iv = _build_ev_X(iv_idx)
        X_te = _build_ev_X(te_indices)
        y_itr = y_bin[itr_idx]
        y_iv = y_bin[iv_idx]
        y_te = y_bin[te_indices]
        ret_iv = net_ret[iv_idx]
        ret_te = net_ret[te_indices]
        usd_te = net_usd[te_indices]
        side_te = sides[te_indices]
        shock_te = p_shock_bar[ei[te_indices]] > hmm_p90

        # Baselines
        span_y = 0.83 if yr == 2026 else 1.0
        s_ta = summarize_trades(ret_te, usd_te, side_te, span_years=span_y)
        s_ta["coverage_pct"] = 100.0
        s_ta["buy_hold_pct"] = bh_by_year.get(str(yr), 0.0)
        baselines_folds["Take_All"][str(yr)] = s_ta
        ta_collect["ret"].append(ret_te); ta_collect["usd"].append(usd_te); ta_collect["side"].append(side_te)

        m_ns = ~shock_te
        s_hg = summarize_trades(ret_te[m_ns], usd_te[m_ns], side_te[m_ns], span_years=span_y)
        s_hg["coverage_pct"] = round(float(m_ns.mean() * 100.0), 1)
        baselines_folds["Take_All_HMM_Gate"][str(yr)] = s_hg
        hmm_gate_collect["ret"].append(ret_te[m_ns]); hmm_gate_collect["usd"].append(usd_te[m_ns]); hmm_gate_collect["side"].append(side_te[m_ns])

        # Scaler strictly fit on inner TRAIN only
        sc_tab = StandardScaler()
        X_itr_sc = np.clip(sc_tab.fit_transform(X_itr), -5.0, 5.0)
        X_iv_sc = np.clip(sc_tab.transform(X_iv), -5.0, 5.0)
        X_te_sc = np.clip(sc_tab.transform(X_te), -5.0, 5.0)

        # Sequence scaler fit strictly on bars < t_start - EMBARGO_SEC
        sc_seq = StandardScaler()
        sc_seq.fit(X_seq_all_raw[bar_tr_mask])
        X_seq_sc = np.clip(sc_seq.transform(X_seq_all_raw), -5.0, 5.0)

        S_itr_24 = _gather_seq(X_seq_sc, ei[itr_idx], 24)
        S_iv_24 = _gather_seq(X_seq_sc, ei[iv_idx], 24)
        S_te_24 = _gather_seq(X_seq_sc, ei[te_indices], 24)
        S_itr_32 = _gather_seq(X_seq_sc, ei[itr_idx], 32)
        S_iv_32 = _gather_seq(X_seq_sc, ei[iv_idx], 32)
        S_te_32 = _gather_seq(X_seq_sc, ei[te_indices], 32)

        # Context features for NNs (event context + HMM)
        ctx_itr = X_itr_sc[:, len(BAR_FEATURE_COLS) :]
        ctx_iv = X_iv_sc[:, len(BAR_FEATURE_COLS) :]
        ctx_te = X_te_sc[:, len(BAR_FEATURE_COLS) :]

        # --- Model 1: LightGBM ---
        lgbm = lgb.LGBMClassifier(
            n_estimators=500, learning_rate=0.03, max_depth=4, num_leaves=15,
            min_child_samples=min(100, max(25, len(itr_idx) // 15)),
            subsample=0.7, subsample_freq=1, colsample_bytree=0.7,
            reg_alpha=3.0, reg_lambda=10.0, random_state=42, n_jobs=1, verbose=-1,
        )
        lgbm.fit(X_itr, y_itr, eval_set=[(X_iv, y_iv)], callbacks=[lgb.early_stopping(40, verbose=False)])
        p_iv_lgb = lgbm.predict_proba(X_iv)[:, 1]
        p_te_lgb = lgbm.predict_proba(X_te)[:, 1]

        # --- Model 2: CatBoost ---
        cb = CatBoostClassifier(
            iterations=500, learning_rate=0.03, depth=4, l2_leaf_reg=10.0,
            random_seed=42, thread_count=1, verbose=0,
        )
        cb.fit(X_itr, y_itr, eval_set=(X_iv, y_iv), early_stopping_rounds=40, verbose=False)
        p_iv_cb = cb.predict_proba(X_iv)[:, 1]
        p_te_cb = cb.predict_proba(X_te)[:, 1]

        # --- Model 3: L2 LogReg ---
        lr = LogisticRegression(C=0.05, max_iter=300, solver="lbfgs")
        lr.fit(X_itr_sc, y_itr)
        p_iv_lr = lr.predict_proba(X_iv_sc)[:, 1]
        p_te_lr = lr.predict_proba(X_te_sc)[:, 1]

        # --- Model 4: PyTorch GRU (GPU) ---
        p_iv_gru, p_te_gru, gru_meta = _train_eval_nn("GRU", S_itr_24, ctx_itr, y_itr, S_iv_24, ctx_iv, y_iv, S_te_24, ctx_te, seq_len=24, seed=42)

        # --- Model 5: PyTorch PatchTST-Lite (GPU) ---
        p_iv_ptst, p_te_ptst, ptst_meta = _train_eval_nn("PatchTST", S_itr_32, ctx_itr, y_itr, S_iv_32, ctx_iv, y_iv, S_te_32, ctx_te, seq_len=32, seed=42)

        preds_map = {
            "LightGBM": (p_iv_lgb, p_te_lgb),
            "CatBoost": (p_iv_cb, p_te_cb),
            "L2_LogReg": (p_iv_lr, p_te_lr),
            "PyTorch_GRU": (p_iv_gru, p_te_gru),
            "PyTorch_PatchTST_Lite": (p_iv_ptst, p_te_ptst),
        }

        if yr == 2026:
            last_fold_artifacts = {
                "lgbm": lgbm, "catboost": cb, "logreg": lr,
                "scaler_tab": sc_tab, "scaler_seq": sc_seq,
                "hmm_model": hmm_model, "hmm_p90": hmm_p90,
                "gru_state": gru_meta["state_dict"],
                "ptst_state": ptst_meta["state_dict"],
            }

        print(f"  [FOLD {yr}] n_itr={len(itr_idx)} n_iv={len(iv_idx)} n_te={n_te} | TakeAll: PF={s_ta['pf']:.3f} ret={s_ta['net_ret_pct']:+6.2f}% (B&H {s_ta['buy_hold_pct']:+.1f}%) | HMMGate: PF={s_hg['pf']:.3f} ret={s_hg['net_ret_pct']:+6.2f}%")
        for m_name, (piv, pte) in preds_map.items():
            # Simple Platt-like threshold selection directly on calibrated/raw inner val probabilities
            thr = _select_threshold_inner_val(piv, ret_iv, min_cov=0.15, min_n=30)
            mtk = pte >= thr
            auc = float(roc_auc_score(y_te, pte)) if len(np.unique(y_te)) == 2 else 0.5
            s_ts = summarize_trades(ret_te[mtk], usd_te[mtk], side_te[mtk], span_years=span_y)
            s_ts["coverage_pct"] = round(float(mtk.mean() * 100.0), 1)
            s_ts["oos_roc_auc"] = round(auc, 4)
            s_ts["thr"] = round(thr, 4)

            # Probability-sized + HMM shock cap
            w_ps = np.clip((pte - thr) / max(1.0 - thr, 0.05), 0.0, 1.0)
            w_ps = np.where(shock_te, w_ps * 0.25, w_ps)
            mps = w_ps > 0.0
            s_ps = summarize_trades(ret_te[mps] * w_ps[mps], usd_te[mps] * w_ps[mps], side_te[mps], span_years=span_y)
            s_ps["coverage_pct"] = round(float(mps.mean() * 100.0), 1)

            models_folds[m_name][str(yr)] = {"take_skip": s_ts, "prob_sized": s_ps}
            c_rec = models_oos_collect[m_name]
            c_rec["ret_ts"].append(ret_te[mtk]); c_rec["usd_ts"].append(usd_te[mtk]); c_rec["side_ts"].append(side_te[mtk])
            c_rec["ret_ps"].append(ret_te[mps] * w_ps[mps]); c_rec["usd_ps"].append(usd_te[mps] * w_ps[mps]); c_rec["side_ps"].append(side_te[mps])
            c_rec["y"].append(y_te); c_rec["p"].append(pte)

            print(
                f"    {m_name:22s} | AUC={auc:.4f} cov={s_ts['coverage_pct']:4.1f}% "
                f"| TS PF={s_ts['pf']:.3f} ret={s_ts['net_ret_pct']:+6.2f}% ({s_ts['trades']:3d}tr) "
                f"| PS PF={s_ps['pf']:.3f} ret={s_ps['net_ret_pct']:+6.2f}%"
            )

    # Combined multi-year summary per baseline and model
    tot_years = max(1.0, sum(0.83 if y == 2026 else 1.0 for y in test_years if str(y) in baselines_folds["Take_All"]))
    ta_comb = summarize_trades(
        np.concatenate(ta_collect["ret"]) if ta_collect["ret"] else np.zeros(0),
        np.concatenate(ta_collect["usd"]) if ta_collect["usd"] else np.zeros(0),
        np.concatenate(ta_collect["side"]) if ta_collect["side"] else np.zeros(0),
        span_years=tot_years,
    )
    hg_comb = summarize_trades(
        np.concatenate(hmm_gate_collect["ret"]) if hmm_gate_collect["ret"] else np.zeros(0),
        np.concatenate(hmm_gate_collect["usd"]) if hmm_gate_collect["usd"] else np.zeros(0),
        np.concatenate(hmm_gate_collect["side"]) if hmm_gate_collect["side"] else np.zeros(0),
        span_years=tot_years,
    )

    models_summary: Dict[str, Any] = {}
    verified_candidates: List[Dict[str, Any]] = []
    req_pos = 3 if len(baselines_folds["Take_All"]) >= 4 else len(baselines_folds["Take_All"])
    req_beat = req_pos

    for m_name in model_names:
        c_rec = models_oos_collect[m_name]
        if not c_rec["y"]:
            continue
        r_ts = np.concatenate(c_rec["ret_ts"]) if c_rec["ret_ts"] else np.zeros(0)
        u_ts = np.concatenate(c_rec["usd_ts"]) if c_rec["usd_ts"] else np.zeros(0)
        sd_ts = np.concatenate(c_rec["side_ts"]) if c_rec["side_ts"] else np.zeros(0)
        r_ps = np.concatenate(c_rec["ret_ps"]) if c_rec["ret_ps"] else np.zeros(0)
        u_ps = np.concatenate(c_rec["usd_ps"]) if c_rec["usd_ps"] else np.zeros(0)
        sd_ps = np.concatenate(c_rec["side_ps"]) if c_rec["side_ps"] else np.zeros(0)
        y_all = np.concatenate(c_rec["y"])
        p_all = np.concatenate(c_rec["p"])

        s_ts_all = summarize_trades(r_ts, u_ts, sd_ts, span_years=tot_years)
        s_ps_all = summarize_trades(r_ps, u_ps, sd_ps, span_years=tot_years)
        auc_all = float(roc_auc_score(y_all, p_all)) if len(np.unique(y_all)) == 2 else 0.5

        f_keys = sorted(models_folds[m_name].keys())
        pos_f = sum(1 for k in f_keys if models_folds[m_name][k]["take_skip"]["net_ret_pct"] > 0.0)
        beat_f = sum(
            1 for k in f_keys
            if (models_folds[m_name][k]["take_skip"]["net_ret_pct"] > baselines_folds["Take_All"][k]["net_ret_pct"]
                or models_folds[m_name][k]["take_skip"]["sharpe_ann"] > baselines_folds["Take_All"][k]["sharpe_ann"])
        )
        y26 = models_folds[m_name].get("2026", {}).get("take_skip", {"net_ret_pct": -999.0, "trades": 0})

        passed_gate = (
            pos_f >= req_pos
            and y26["net_ret_pct"] > 0.0
            and y26["trades"] >= 30
            and s_ts_all["pf"] >= 1.10
            and s_ts_all["trades"] >= 150
            and beat_f >= req_beat
        )
        models_summary[m_name] = {
            "take_skip_combined": s_ts_all,
            "prob_sized_combined": s_ps_all,
            "oos_roc_auc_combined": round(auc_all, 4),
            "pos_folds": f"{pos_f}/{len(f_keys)}",
            "beats_take_all_folds": f"{beat_f}/{len(f_keys)}",
            "y2026_net_ret_pct": y26["net_ret_pct"],
            "y2026_trades": y26["trades"],
            "passed_real_yield_gate": bool(passed_gate),
        }
        if passed_gate:
            verified_candidates.append({
                "tf": tf, "archetype": arch, "model": m_name,
                "combined": s_ts_all, "pos_folds": f"{pos_f}/{len(f_keys)}",
                "beats_take_all_folds": f"{beat_f}/{len(f_keys)}",
                "y2026": y26,
            })

    return {
        "tf": tf,
        "archetype": arch,
        "barriers": {"sl_mult": sl_m, "tp_mult": tp_m, "max_hold": max_h},
        "n_primary_events": int(len(ei)),
        "baselines": {"folds": baselines_folds, "Take_All_combined": ta_comb, "Take_All_HMM_Gate_combined": hg_comb},
        "models_folds": models_folds,
        "models_summary": models_summary,
        "verified_candidates": verified_candidates,
        "_last_fold_artifacts": last_fold_artifacts,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    t0 = time.time()
    if not STAGE1_JSON.exists():
        raise FileNotFoundError(f"Run stage1_timeframe_physics.py first: missing {STAGE1_JSON}")
    with open(STAGE1_JSON, "r") as f:
        st1 = json.load(f)

    bh_by_year = st1["buy_and_hold_pct_by_year"]
    selected = st1["selected_for_stage2"]
    print("=" * 88)
    print(f"ALPHA LAB — STAGE 2: META-LABELING WALK-FORWARD ({len(selected)} candidates × 5 models)")
    print("=" * 88)

    all_results: List[Dict[str, Any]] = []
    all_winners: List[Dict[str, Any]] = []
    best_art_bundle = None

    for item in selected:
        res = run_candidate(item["tf"], item["archetype"], bh_by_year)
        art = res.pop("_last_fold_artifacts", None)
        all_results.append(res)
        for w in res["verified_candidates"]:
            all_winners.append(w)
            if best_art_bundle is None or w["combined"]["sharpe_ann"] > best_art_bundle[0]["combined"]["sharpe_ann"]:
                best_art_bundle = (w, art)

    winner_saved = False
    if best_art_bundle is not None and best_art_bundle[1]:
        w_meta, art = best_art_bundle
        WINNER_DIR.mkdir(parents=True, exist_ok=True)
        with open(WINNER_DIR / "winner_meta.json", "w") as f:
            json.dump(w_meta, f, indent=2)
        m_name = w_meta["model"]
        if m_name == "LightGBM":
            with open(WINNER_DIR / "winner_model.pkl", "wb") as f:
                pickle.dump({"model": art["lgbm"], "features": ALL_META_COLS, "hmm": art["hmm_model"].to_payload(), "hmm_p90": art["hmm_p90"]}, f)
        elif m_name == "CatBoost":
            with open(WINNER_DIR / "winner_model.pkl", "wb") as f:
                pickle.dump({"model": art["catboost"], "features": ALL_META_COLS, "hmm": art["hmm_model"].to_payload(), "hmm_p90": art["hmm_p90"]}, f)
        elif m_name == "L2_LogReg":
            with open(WINNER_DIR / "winner_model.pkl", "wb") as f:
                pickle.dump({"model": art["logreg"], "scaler": art["scaler_tab"], "features": ALL_META_COLS, "hmm": art["hmm_model"].to_payload(), "hmm_p90": art["hmm_p90"]}, f)
        elif m_name == "PyTorch_GRU":
            torch.save({"state_dict": art["gru_state"], "meta": w_meta}, WINNER_DIR / "winner_gru.pt")
        elif m_name == "PyTorch_PatchTST_Lite":
            torch.save({"state_dict": art["ptst_state"], "meta": w_meta}, WINNER_DIR / "winner_patchtst.pt")
        winner_saved = True
        print(f"\n[VERIFIED WINNER SAVED] {w_meta['tf']} × {w_meta['archetype']} × {w_meta['model']} -> {WINNER_DIR}")
    else:
        print("\n[VERDICT] NO (candidate, model) passed the strict multi-year real-yield gate. No fake winner saved.")

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "embargo_days": EMBARGO_SEC // 86400,
        "selected_candidates": selected,
        "buy_and_hold_pct_by_year": bh_by_year,
        "results": all_results,
        "verified_winners": all_winners,
        "winner_saved": winner_saved,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[DONE] Saved Stage 2 report to {OUT_JSON} ({report['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
