#!/usr/bin/env python3
"""
train_chart_predictor.py
========================
Csartelemzőből (SMC + Fibo + Retest + Mikro-skalp) tanított 3-osztályos (NEUTRAL / BUY / SELL)
1m–3m skalp-prediktor tanító és szigorú Out-Of-Sample (OOS) kiértékelő pipeline:
  1. LightGBM (fa alapú)
  2. PyTorch GPU Residual MLP (NN)
  3. Hibrid Ensemble (validáción hangolt súlyozással)

Kettős kiértékelés:
  - Manuális kereskedés: nagy konfidenciájú jelzések pontossága, Win Rate, Profit Factor, Max DD (spread-del!)
  - Copilot támogatás: irány-korreláció (bias) és ellentétes irányú veto-hatékonyság
"""

import os
import json
import time
import argparse
from typing import Dict, Tuple, Any

import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, f1_score

from chart_predictor_features import FEATURE_COLS, extract_chart_features, build_scalp_targets


SYMBOL_FILES = {
    "BTCUSD": {
        "train": "/data/dev/LGB_copilot_system/RAW_CSV/BTCUSD/M1_BTCUSD_20220103_20261030.csv",
        "exam": "/data/dev/LGB_copilot_system/RAW_CSV/BTCUSD/M1_BTCUSD_kulon_vizsga_20261102_20261113.csv",
        "spread_bps": 1.5,
    },
    "XAUUSD": {
        "train": "/data/dev/LGB_copilot_system/RAW_CSV/XAUUSD/M1_XAUUSD_20220103_20261030.csv",
        "exam": "/data/dev/LGB_copilot_system/RAW_CSV/XAUUSD/M1_XAUUSD_kulon_vizsga_20261102_20261113.csv",
        "spread_bps": 1.2,
    },
    "US500": {
        "train": "/data/dev/LGB_copilot_system/RAW_CSV/US500_SP500/M1_US500_20220401_20261030.csv",
        "exam": "/data/dev/LGB_copilot_system/RAW_CSV/US500_SP500/M1_US500_kulon_vizsga_20261102_20261113.csv",
        "spread_bps": 0.8,
    },
    "EURUSD": {
        "train": "/data/dev/LGB_copilot_system/RAW_CSV/EURUSD/M1_EURUSD_20220103_20261030.csv",
        "exam": "/data/dev/LGB_copilot_system/RAW_CSV/EURUSD/M1_EURUSD_kulon_vizsga_20261102_20261113.csv",
        "spread_bps": 0.8,
    },
}

OUT_DIR = "/data/LGBM_copilot/models/chart_predictor"


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.ln1 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.ln1(self.fc1(x)))
        h = self.drop(h)
        h = self.ln2(self.fc2(h))
        return F.gelu(x + h)


class ChartPredictorNet(nn.Module):
    """PyTorch GPU Residual MLP csartelemző prediktor."""

    def __init__(self, in_dim: int = len(FEATURE_COLS), hidden_dim: int = 128, n_classes: int = 3):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.res1 = ResidualBlock(hidden_dim, dropout=0.15)
        self.res2 = ResidualBlock(hidden_dim, dropout=0.15)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.res1(h)
        h = self.res2(h)
        return self.head(h)


class CausalConv1d(nn.Module):
    """Szigorúan balra-párnázott 1D kauzális konvolúció (0 jövő-szivárgás)."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, dilation=dilation, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.padding, 0)))


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, hidden_dim: int, max_len: int = 128):
        super().__init__()
        pe = torch.zeros(max_len, hidden_dim)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, hidden_dim, 2, dtype=torch.float32) * (-np.log(10000.0) / hidden_dim))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class CausalChartSeqNet(nn.Module):
    """
    NexusTradingForexBot ScalpNet-ihletésű 3D szekvencia-architektúra:
    Input: (Batch, Seq_Len=32, Features) -> CausalConv1d (d=1, d=2) + PosEnc + MultiHeadAttention -> 3 osztály.
    """

    def __init__(self, in_dim: int = len(FEATURE_COLS), hidden_dim: int = 96, n_classes: int = 3, n_heads: int = 4, dropout: float = 0.20):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.c1 = CausalConv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=1)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.c2 = CausalConv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=2)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.pos_enc = SinusoidalPositionalEncoding(hidden_dim, max_len=128)
        self.attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.ln_attn = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        h = self.in_proj(x)
        ht = h.transpose(1, 2)  # (B, H, T)
        ht = F.gelu(self.ln1(self.c1(ht).transpose(1, 2)))
        ht = h + self.drop(ht)
        ht2 = F.gelu(self.ln2(self.c2(ht.transpose(1, 2)).transpose(1, 2)))
        h_seq = ht + self.drop(ht2)

        qkv = self.pos_enc(h_seq)
        attn_out, _ = self.attn(qkv, qkv, qkv, need_weights=False)
        h_attn = self.ln_attn(h_seq + self.drop(attn_out))

        # Utolsó lépés + globális figyelem-átlag összefűzése
        feat = torch.cat([h_attn[:, -1, :], h_attn.mean(dim=1)], dim=-1)
        return self.head(feat)


class SequenceWindowDataset(torch.utils.data.Dataset):
    """Lusta (0 extra memória) kauzális csúszóablak Dataset (Batch, Seq_Len, F)."""

    def __init__(self, X: np.ndarray, y: np.ndarray, seq_len: int = 32, stride: int = 1):
        self.pad = np.repeat(X[:1], seq_len - 1, axis=0)
        self.X_full = np.vstack([self.pad, X])
        self.y = y
        self.seq_len = seq_len
        self.indices = np.arange(0, len(X), stride, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        i = self.indices[idx]
        x_win = self.X_full[i : i + self.seq_len]
        return torch.from_numpy(x_win), torch.tensor(self.y[i], dtype=torch.long)


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Monoton valószínűség-kalibráció (Nexus calibration.py minta): megtartja az argmaxot."""
    p = np.clip(probs, 1e-12, 1.0)
    t = float(np.clip(temperature, 0.35, 3.0))
    scaled = np.power(p, 1.0 / t)
    return scaled / scaled.sum(axis=1, keepdims=True)


def fit_temperature(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Determinisztikus grid-keresés a validációs NLL minimalizálására."""
    best_t = 1.0
    best_nll = float("inf")
    y_idx = y_true.astype(int)
    rows = np.arange(len(y_idx))
    for t in np.linspace(0.40, 2.50, 43):
        p_cal = apply_temperature(probs, float(t))
        nll = -float(np.mean(np.log(np.clip(p_cal[rows, y_idx], 1e-12, 1.0))))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 3)


def train_lgbm(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=600,
        learning_rate=0.03,
        num_leaves=23,
        max_depth=4,
        min_child_samples=100,
        subsample=0.75,
        subsample_freq=1,
        colsample_bytree=0.70,
        reg_alpha=1.5,
        reg_lambda=5.0,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )
    return model


def train_seq_nn_gpu(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    seq_len: int = 32,
    epochs: int = 16,
    batch_size: int = 512,
    stride: int = 2,
) -> Tuple[CausalChartSeqNet, StandardScaler, str]:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_va_s = scaler.transform(X_va).astype(np.float32)

    counts = np.bincount(y_tr, minlength=3).astype(np.float32)
    weights = len(y_tr) / (3.0 * np.maximum(counts, 1.0))
    w_tensor = torch.tensor(weights, dtype=torch.float32, device=device)

    tr_ds = SequenceWindowDataset(X_tr_s, y_tr, seq_len=seq_len, stride=stride)
    va_ds = SequenceWindowDataset(X_va_s, y_va, seq_len=seq_len, stride=1)
    tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    va_dl = DataLoader(va_ds, batch_size=1024, shuffle=False)

    net = CausalChartSeqNet(in_dim=X_tr.shape[1], hidden_dim=96, n_classes=3).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=8e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    criterion = nn.CrossEntropyLoss(weight=w_tensor)

    best_loss = float("inf")
    best_state = None
    patience = 5
    no_imp = 0

    for ep in range(epochs):
        net.train()
        for xb, yb in tr_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = net(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
            opt.step()
        sched.step()

        net.eval()
        va_loss = 0.0
        n_va = 0
        with torch.no_grad():
            for xb, yb in va_dl:
                xb, yb = xb.to(device), yb.to(device)
                logits = net(xb)
                va_loss += criterion(logits, yb).item() * len(yb)
                n_va += len(yb)
        va_loss /= max(n_va, 1)

        if va_loss < best_loss - 1e-4:
            best_loss = va_loss
            best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return net, scaler, str(device)


def predict_seq_nn_probs(net: CausalChartSeqNet, scaler: StandardScaler, X: np.ndarray, seq_len: int = 32) -> np.ndarray:
    device = next(net.parameters()).device
    X_s = scaler.transform(X).astype(np.float32)
    ds = SequenceWindowDataset(X_s, np.zeros(len(X_s), dtype=np.int64), seq_len=seq_len, stride=1)
    dl = DataLoader(ds, batch_size=1024, shuffle=False)
    probs = []
    net.eval()
    with torch.no_grad():
        for xb, _ in dl:
            p = F.softmax(net(xb.to(device)), dim=-1).cpu().numpy()
            probs.append(p)
    return np.vstack(probs)


def train_nn_gpu(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    epochs: int = 25,
    batch_size: int = 1024,
) -> Tuple[ChartPredictorNet, StandardScaler, str]:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_va_s = scaler.transform(X_va).astype(np.float32)

    # Kiegyensúlyozott osztály-súlyok
    counts = np.bincount(y_tr, minlength=3).astype(np.float32)
    weights = len(y_tr) / (3.0 * np.maximum(counts, 1.0))
    w_tensor = torch.tensor(weights, dtype=torch.float32, device=device)

    tr_ds = TensorDataset(torch.from_numpy(X_tr_s), torch.from_numpy(y_tr))
    va_ds = TensorDataset(torch.from_numpy(X_va_s), torch.from_numpy(y_va))
    tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    va_dl = DataLoader(va_ds, batch_size=2048, shuffle=False)

    net = ChartPredictorNet(in_dim=X_tr.shape[1], hidden_dim=128, n_classes=3).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    criterion = nn.CrossEntropyLoss(weight=w_tensor)

    best_loss = float("inf")
    best_state = None
    patience = 6
    no_imp = 0

    for ep in range(epochs):
        net.train()
        for xb, yb in tr_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = net(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()

        net.eval()
        va_loss = 0.0
        n_va = 0
        with torch.no_grad():
            for xb, yb in va_dl:
                xb, yb = xb.to(device), yb.to(device)
                logits = net(xb)
                va_loss += criterion(logits, yb).item() * len(yb)
                n_va += len(yb)
        va_loss /= max(n_va, 1)

        if va_loss < best_loss - 1e-4:
            best_loss = va_loss
            best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return net, scaler, str(device)


def predict_nn_probs(net: ChartPredictorNet, scaler: StandardScaler, X: np.ndarray) -> np.ndarray:
    device = next(net.parameters()).device
    X_s = scaler.transform(X).astype(np.float32)
    probs = []
    net.eval()
    with torch.no_grad():
        for i in range(0, len(X_s), 4096):
            xb = torch.from_numpy(X_s[i : i + 4096]).to(device)
            p = F.softmax(net(xb), dim=-1).cpu().numpy()
            probs.append(p)
    return np.vstack(probs)


def evaluate_oos_trading(
    df_exam: pd.DataFrame,
    probs: np.ndarray,
    horizon_bars: int,
    spread_bps: float,
    conf_thresh: float = 0.45,
) -> Dict[str, Any]:
    """
    Szigorú, egymást nem átfedő (non-overlapping `horizon_bars` lépésközű)
    skalp backtest spread-költséggel + Copilot veto-statisztikával.
    """
    p_neu, p_buy, p_sell = probs[:, 0], probs[:, 1], probs[:, 2]
    fwd_ret = df_exam["_fwd_ret"].values
    close = df_exam["_close"].values
    atr = df_exam["_atr_14"].values
    in_kz = df_exam["in_killzone"].values
    has_tbm = "_tbm_long_atr" in df_exam.columns
    tbm_l = df_exam["_tbm_long_atr"].values if has_tbm else None
    tbm_s = df_exam["_tbm_short_atr"].values if has_tbm else None
    tbm_lb = df_exam["_tbm_long_bars"].values if has_tbm else None
    tbm_sb = df_exam["_tbm_short_bars"].values if has_tbm else None

    spread_px = close * (spread_bps / 10000.0)
    fwd_atr = fwd_ret / np.maximum(atr, 1e-8)
    spread_atr = spread_px / np.maximum(atr, 1e-8)

    # Manuális skalp szimuláció (nem átfedő Triple Barrier belépők)
    trades_atr = []
    trades_kz = []
    wins = 0
    losses = 0
    gross_win = 0.0
    gross_loss = 0.0
    equity_atr = 0.0
    peak_atr = 0.0
    max_dd_atr = 0.0

    i = 0
    n = len(df_exam)
    while i < n:
        pb, ps = p_buy[i], p_sell[i]
        side = 0
        if pb >= conf_thresh and pb > ps:
            side = 1
        elif ps >= conf_thresh and ps > pb:
            side = -1

        if side != 0:
            if has_tbm:
                raw_atr = tbm_l[i] if side == 1 else tbm_s[i]
                step_b = int(tbm_lb[i] if side == 1 else tbm_sb[i])
            else:
                raw_atr = side * fwd_atr[i]
                step_b = horizon_bars
            net_atr = float(raw_atr - spread_atr[i])
            trades_atr.append(net_atr)
            trades_kz.append(int(in_kz[i]))
            if net_atr > 0:
                wins += 1
                gross_win += net_atr
            else:
                losses += 1
                gross_loss += abs(net_atr)
            equity_atr += net_atr
            peak_atr = max(peak_atr, equity_atr)
            max_dd_atr = max(max_dd_atr, peak_atr - equity_atr)
            i += max(1, step_b)
        else:
            i += 1

    n_trades = len(trades_atr)
    win_rate = (wins / n_trades * 100.0) if n_trades > 0 else 0.0
    pf = (gross_win / gross_loss) if gross_loss > 1e-9 else (99.9 if gross_win > 0 else 0.0)
    exp_atr = (equity_atr / n_trades) if n_trades > 0 else 0.0

    # Killzone vs Non-Killzone bontás
    trades_arr = np.array(trades_atr) if n_trades > 0 else np.array([])
    kz_arr = np.array(trades_kz) if n_trades > 0 else np.array([])
    kz_mask = kz_arr == 1
    kz_trades = int(kz_mask.sum()) if n_trades > 0 else 0
    kz_net = float(trades_arr[kz_mask].sum()) if kz_trades > 0 else 0.0
    kz_wr = float((trades_arr[kz_mask] > 0).mean() * 100.0) if kz_trades > 0 else 0.0

    # Copilot támogatás: irány-bias korreláció & ellentétes veto-hatékonyság
    bias_score = p_buy - p_sell
    corr = float(np.corrcoef(bias_score, fwd_atr)[0, 1]) if np.std(bias_score) > 1e-8 else 0.0

    # Veto teszt: amikor a prediktor erős ellentétes irányt jelez (pl. P_sell >= 0.45),
    # mennyiszer veszített volna egy naiv BUY (és fordítva)?
    veto_buy_mask = p_sell >= conf_thresh
    veto_sell_mask = p_buy >= conf_thresh
    avoided_losses = []
    if veto_buy_mask.any():
        avoided_losses.extend((-fwd_atr[veto_buy_mask] + spread_atr[veto_buy_mask]).tolist())
    if veto_sell_mask.any():
        avoided_losses.extend((fwd_atr[veto_sell_mask] + spread_atr[veto_sell_mask]).tolist())
    veto_hit_rate = float(np.mean(np.array(avoided_losses) > 0) * 100.0) if avoided_losses else 0.0

    return {
        "conf_thresh": conf_thresh,
        "trades": n_trades,
        "win_rate": round(win_rate, 2),
        "profit_factor": round(pf, 3),
        "net_atr": round(equity_atr, 2),
        "expectancy_atr": round(exp_atr, 4),
        "max_dd_atr": round(max_dd_atr, 2),
        "kz_trades": kz_trades,
        "kz_win_rate": round(kz_wr, 2),
        "kz_net_atr": round(kz_net, 2),
        "copilot_bias_corr": round(corr, 4),
        "copilot_veto_hit_rate": round(veto_hit_rate, 2),
    }


def run_symbol_pipeline(
    symbol: str,
    horizon: int = 3,
    atr_mult: float = 0.55,
    max_train_bars: int = 250000,
    epochs: int = 25,
) -> Dict[str, Any]:
    sym = symbol.upper()
    cfg = SYMBOL_FILES[sym]
    os.makedirs(OUT_DIR, exist_ok=True)

    t0 = time.time()
    print(f"\n{'='*72}")
    print(f"🚀 [{sym}] Csartelemző Prediktor Tanítás (Horizon={horizon}m, ATR_mult={atr_mult})")
    print(f"{'='*72}")

    df_tr_raw = pd.read_csv(cfg["train"]).tail(max_train_bars).reset_index(drop=True)
    df_ex_raw = pd.read_csv(cfg["exam"]).reset_index(drop=True)

    print(f"📊 Adatok betöltve: Train/Val={len(df_tr_raw):,} bár | Untouched OOS Exam={len(df_ex_raw):,} bár")

    feat_tr_all = build_scalp_targets(extract_chart_features(df_tr_raw), horizon_bars=horizon, atr_mult=atr_mult)
    feat_ex = build_scalp_targets(extract_chart_features(df_ex_raw), horizon_bars=horizon, atr_mult=atr_mult)

    # Szigorú időrendi 80/20 Train/Val felosztás 10-báros purge réssel
    split_idx = int(len(feat_tr_all) * 0.80)
    purge = 10
    df_tr = feat_tr_all.iloc[: split_idx - purge]
    df_va = feat_tr_all.iloc[split_idx:]

    X_tr = df_tr[FEATURE_COLS].values.astype(np.float32)
    y_tr = df_tr["target"].values.astype(np.int64)
    X_va = df_va[FEATURE_COLS].values.astype(np.float32)
    y_va = df_va["target"].values.astype(np.int64)
    X_ex = feat_ex[FEATURE_COLS].values.astype(np.float32)
    y_ex = feat_ex["target"].values.astype(np.int64)

    dist_tr = {int(k): int(v) for k, v in zip(*np.unique(y_tr, return_counts=True))}
    print(f"   Osztály-eloszlás (Train): {dist_tr} (0=NEU, 1=BUY, 2=SELL)")

    # 1. LightGBM (Fa)
    print("🌲 [1/3] LightGBM tanítása...")
    lgbm_model = train_lgbm(X_tr, y_tr, X_va, y_va)
    p_va_lgb = lgbm_model.predict_proba(X_va)
    p_ex_lgb = lgbm_model.predict_proba(X_ex)

    # Top feature-ök
    imp = pd.Series(lgbm_model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    print("   Top 10 csartelemző feature (LightGBM):")
    for fname, val in imp.head(10).items():
        print(f"     • {fname:<22s}: {int(val)}")

    # 2. PyTorch GPU NN
    print("🧠 [2/3] PyTorch GPU Residual MLP (NN) tanítása...")
    nn_net, nn_scaler, dev_str = train_nn_gpu(X_tr, y_tr, X_va, y_va, epochs=epochs)
    p_va_nn = predict_nn_probs(nn_net, nn_scaler, X_va)
    p_ex_nn = predict_nn_probs(nn_net, nn_scaler, X_ex)
    print(f"   NN eszköz: {dev_str}")

    # 3. Hibrid Ensemble súly hangolása kizárólag a validációs halmazon!
    best_w = 0.5
    best_val_f1 = -1.0
    for w in [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]:
        p_mix = w * p_va_lgb + (1.0 - w) * p_va_nn
        f1 = f1_score(y_va, p_mix.argmax(axis=1), average="macro")
        if f1 > best_val_f1:
            best_val_f1 = f1
            best_w = w

    p_ex_ens = best_w * p_ex_lgb + (1.0 - best_w) * p_ex_nn
    print(f"⚖️ [3/3] Hibrid Ensemble optimális súly (Val Macro-F1={best_val_f1:.4f}): w_LGBM={best_w:.2f}, w_NN={1.0-best_w:.2f}")

    # OOS Exam kiértékelés mindhárom modellre
    results = {}
    for name, p_ex in [("LightGBM", p_ex_lgb), ("NN_GPU", p_ex_nn), ("Ensemble", p_ex_ens)]:
        acc = accuracy_score(y_ex, p_ex.argmax(axis=1))
        f1m = f1_score(y_ex, p_ex.argmax(axis=1), average="macro")
        bt_45 = evaluate_oos_trading(feat_ex, p_ex, horizon, cfg["spread_bps"], conf_thresh=0.45)
        bt_50 = evaluate_oos_trading(feat_ex, p_ex, horizon, cfg["spread_bps"], conf_thresh=0.50)
        results[name] = {
            "accuracy": round(float(acc), 4),
            "macro_f1": round(float(f1m), 4),
            "oos_conf45": bt_45,
            "oos_conf50": bt_50,
        }
        print(
            f"   📈 [{name:<8s}] OOS Acc={acc:.3f} F1={f1m:.3f} | "
            f"Conf>=0.45: {bt_45['trades']} kötés, WR={bt_45['win_rate']}%, PF={bt_45['profit_factor']}, "
            f"Net={bt_45['net_atr']} ATR, DD={bt_45['max_dd_atr']} ATR | "
            f"Copilot Corr={bt_45['copilot_bias_corr']}, VetoHit={bt_45['copilot_veto_hit_rate']}%"
        )
        print(
            f"      └─ Conf>=0.50: {bt_50['trades']} kötés, WR={bt_50['win_rate']}%, PF={bt_50['profit_factor']}, "
            f"Net={bt_50['net_atr']} ATR | Killzone WR={bt_50['kz_win_rate']}% ({bt_50['kz_trades']} kötés, {bt_50['kz_net_atr']} ATR)"
        )

    # Modellek mentése
    lgb_path = os.path.join(OUT_DIR, f"lgbm_{sym}.txt")
    nn_path = os.path.join(OUT_DIR, f"nn_{sym}.pt")
    meta_path = os.path.join(OUT_DIR, f"ensemble_{sym}_meta.json")

    lgbm_model.booster_.save_model(lgb_path)
    torch.save(
        {
            "state_dict": nn_net.state_dict(),
            "scaler_mean": nn_scaler.mean_.tolist(),
            "scaler_scale": nn_scaler.scale_.tolist(),
            "feature_cols": FEATURE_COLS,
            "horizon": horizon,
            "atr_mult": atr_mult,
        },
        nn_path,
    )
    meta = {
        "symbol": sym,
        "horizon_bars": horizon,
        "atr_mult": atr_mult,
        "spread_bps": cfg["spread_bps"],
        "w_lgbm": best_w,
        "w_nn": round(1.0 - best_w, 4),
        "feature_cols": FEATURE_COLS,
        "top_features": {k: int(v) for k, v in imp.head(12).items()},
        "oos_results": results,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"💾 Mentve: {lgb_path}, {nn_path}, {meta_path} ({meta['elapsed_sec']}s)")
    return meta


def main():
    parser = argparse.ArgumentParser(description="Csartelemző Skalp Prediktor (LightGBM + GPU NN) Tanító & OOS Pipeline")
    parser.add_argument("--symbol", type=str, default="ALL", help="BTCUSD | XAUUSD | US500 | EURUSD | ALL")
    parser.add_argument("--horizon", type=int, default=3, help="Előrejelzési horizont M1 bárban (alap: 3m)")
    parser.add_argument("--atr-mult", type=float, default=0.55, help="ATR küszöb a BUY/SELL osztályhoz (alap: 0.55)")
    parser.add_argument("--max-bars", type=int, default=250000, help="Tanításhoz használt utolsó M1 bárok száma")
    parser.add_argument("--epochs", type=int, default=25, help="NN epoch szám")
    args = parser.parse_args()

    symbols = list(SYMBOL_FILES.keys()) if args.symbol.upper() == "ALL" else [args.symbol.upper()]
    all_summary = {}
    for sym in symbols:
        all_summary[sym] = run_symbol_pipeline(
            symbol=sym,
            horizon=args.horizon,
            atr_mult=args.atr_mult,
            max_train_bars=args.max_bars,
            epochs=args.epochs,
        )

    summary_path = os.path.join(OUT_DIR, "all_symbols_oos_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_summary, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Teljes OOS összefoglaló elmentve: {summary_path}")


if __name__ == "__main__":
    main()
