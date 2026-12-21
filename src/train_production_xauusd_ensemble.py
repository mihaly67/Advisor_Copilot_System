#!/usr/bin/env python3
"""
train_production_xauusd_ensemble.py — Végleges Gyártósori MTF HMM-TRA-TCN Tréning XAUUSD-re (1m - 10m)
====================================================================================================
Kifejezetten az arany (XAUUSD) skalp dinamikájához tervezve:
1. 10 Zero-Lag Micro-Feature (FAST_MICRO_FEATURES) — zéró fáziskésés mind az 5 idősíkon (1m, 2m, 3m, 5m, 10m)
2. Szűk időablak: seq_len = 4, max_bars = 3 (azonnali reakció)
3. 3/4 fejes HMM-vezérelt TRA Router + Sinkhorn divergencia
4. Szimmetrikus, kiegyensúlyozott PT/SL arányok (1.2x / 1.3x ATR) — nincs Long bias!
5. Kettős mentés: szabványos '_XAUUSD' és legacy suffix-mentes nevek a maximális kompatibilitáshoz.
"""

import os
import sys
import time
import json
import pickle
import math
import argparse
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score
import joblib

sys.path.append("/data/LGBM_copilot/src")
from micro_features import FAST_MICRO_FEATURES, compute_fast_micro_features
from models.hmm_tra_router_brain import HMMGuidedTRATCN, SinkhornTRALoss
from models.rabiner_causal_hmm import RabinerCausalHMM
from optuna_rag_tcn_optimizer import fast_asymmetric_labels

DATA_DIR = Path("/data/dev/projects/z-ai-copilot/Master_csv/processed")
MODEL_DIR = Path("/data/LGBM_copilot/models")
HMM_DIR = Path("/data/LGBM_copilot/models/hmm")
STATE_DIR = Path("/data/LGBM_copilot/state")
BACKUP_DIR = Path("/data/LGBM_copilot/backup_models/XAUUSD_high_winrate_models")

BACKUP_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
STATE_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
TIMEFRAMES = ["1m", "2m", "3m", "5m", "10m"]

TF_CONFIGS = {
    "1m": {
        "type": "fast_micro",
        "seq_len": 4,
        "max_bars": 3,
        "pt_mult": 1.2,
        "sl_mult": 1.3,
        "threshold": 0.35,
        "num_heads": 3,
        "tau": 0.35,
        "nrows": 120000,
        "features": FAST_MICRO_FEATURES
    },
    "2m": {
        "type": "fast_micro",
        "seq_len": 4,
        "max_bars": 3,
        "pt_mult": 1.2,
        "sl_mult": 1.3,
        "threshold": 0.35,
        "num_heads": 3,
        "tau": 0.35,
        "nrows": 100000,
        "features": FAST_MICRO_FEATURES
    },
    "3m": {
        "type": "fast_micro",
        "seq_len": 4,
        "max_bars": 3,
        "pt_mult": 1.3,
        "sl_mult": 1.4,
        "threshold": 0.35,
        "num_heads": 3,
        "tau": 0.35,
        "nrows": 80000,
        "features": FAST_MICRO_FEATURES
    },
    "5m": {
        "type": "fast_micro",
        "seq_len": 4,
        "max_bars": 3,
        "pt_mult": 1.3,
        "sl_mult": 1.4,
        "threshold": 0.35,
        "num_heads": 3,
        "tau": 0.35,
        "nrows": 70000,
        "features": FAST_MICRO_FEATURES
    },
    "10m": {
        "type": "fast_micro",
        "seq_len": 4,
        "max_bars": 3,
        "pt_mult": 1.4,
        "sl_mult": 1.5,
        "threshold": 0.35,
        "num_heads": 3,
        "tau": 0.35,
        "nrows": 60000,
        "features": FAST_MICRO_FEATURES
    }
}


class MTFDataset(Dataset):
    """Párhuzamos TCN szekvenciák + HMM vektorok adathalmaza."""
    def __init__(self, X: np.ndarray, hmm_vec: np.ndarray, y: np.ndarray, seq_len: int = 4):
        self.seq_len = seq_len
        self.X = torch.tensor(X, dtype=torch.float32)
        self.hmm_vec = torch.tensor(hmm_vec, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.n_samples = len(y) - seq_len + 1

    def __len__(self):
        return max(0, self.n_samples)

    def __getitem__(self, idx):
        x_seq = self.X[idx : idx + self.seq_len]
        h_vec = self.hmm_vec[idx + self.seq_len - 1]
        target = self.y[idx + self.seq_len - 1]
        return x_seq, h_vec, target


def compute_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 5) -> np.ndarray:
    tr = np.maximum(high - low, np.maximum(np.abs(high - np.roll(close, 1)), np.abs(low - np.roll(close, 1))))
    tr[0] = high[0] - low[0]
    atr = pd.Series(tr).rolling(period, min_periods=1).mean().fillna(close[0] * 0.002).values
    return atr


def load_data_and_features(tf: str, cfg: dict, hmm_engine: RabinerCausalHMM):
    nrows = cfg["nrows"]
    feat_cols = cfg["features"]
    
    train_path = DATA_DIR / f"bars_{tf}_full_XAUUSD.csv"
    oos_path = DATA_DIR / f"bars_{tf}_kulon_vizsga_XAUUSD.csv"

    print(f"📖 Betöltés: {train_path.name} (max {nrows:,} bár) & {oos_path.name}")
    
    total_lines = sum(1 for _ in open(train_path)) - 1
    skip = max(0, total_lines - nrows) if total_lines > nrows else 0
    df_train = pd.read_csv(train_path, skiprows=range(1, skip + 1)) if skip > 0 else pd.read_csv(train_path)
    df_oos = pd.read_csv(oos_path)

    for df in [df_train, df_oos]:
        col_map = {c: c.capitalize() for c in df.columns}
        df.rename(columns=col_map, inplace=True)
        if "Tick_volume" in df.columns and "Volume" not in df.columns:
            df["Volume"] = df["Tick_volume"]
        elif "Volume" not in df.columns:
            df["Volume"] = 100.0

    print(f"  Train: {len(df_train):,} bár | OOS: {len(df_oos):,} bár")

    # 10 Micro-Feature kinyerés
    feat_train_df = compute_fast_micro_features(df_train)
    feat_oos_df = compute_fast_micro_features(df_oos)

    feat_train = feat_train_df[feat_cols].values.astype(np.float32)
    feat_oos = feat_oos_df[feat_cols].values.astype(np.float32)

    feat_train = np.nan_to_num(feat_train, nan=0.0, posinf=5.0, neginf=-5.0)
    feat_oos = np.nan_to_num(feat_oos, nan=0.0, posinf=5.0, neginf=-5.0)

    # 15-d Kauzális HMM rezsim-vektor kinyerése
    print("  HMM 15-d kauzális rezsim-vektor kinyerése...")
    hmm_train, _ = hmm_engine.extract_full_15d_features(df_train)
    hmm_oos, _ = hmm_engine.extract_full_15d_features(df_oos)

    # ATR
    atr_train = compute_atr(df_train["High"].values, df_train["Low"].values, df_train["Close"].values)
    atr_oos = compute_atr(df_oos["High"].values, df_oos["Low"].values, df_oos["Close"].values)

    return df_train, df_oos, feat_train, feat_oos, hmm_train, hmm_oos, atr_train, atr_oos


def train_single_timeframe(tf: str, hmm_engine: RabinerCausalHMM, epochs: int = 6, batch_size: int = 256) -> Dict[str, Any]:
    inst = "XAUUSD"
    cfg = TF_CONFIGS[tf]
    seq_len = cfg["seq_len"]
    max_bars = cfg["max_bars"]
    pt_mult = cfg["pt_mult"]
    sl_mult = cfg["sl_mult"]
    th = cfg["threshold"]
    num_heads = cfg["num_heads"]
    tau = cfg["tau"]
    feat_cols = cfg["features"]

    print("\n" + "=" * 90)
    print(f"🚀 [XAUUSD {tf.upper()}] HMM-VEZÉRELT TRA ROUTER & TCN TRÉNING (3 FEJ, TÍPUS: FAST_MICRO)")
    print(f"Paraméterek: seq_len={seq_len}, max_bars={max_bars}, PT={pt_mult:.1f}x ATR, SL={sl_mult:.1f}x ATR, Heads={num_heads}, Tau={tau}")
    print("=" * 90)

    df_train, df_oos, feat_train, feat_oos, hmm_train, hmm_oos, atr_train, atr_oos = load_data_and_features(tf, cfg, hmm_engine)

    # Címkék generálása
    c_tr = df_train["Close"].values; h_tr = df_train["High"].values; l_tr = df_train["Low"].values
    labels_tr = fast_asymmetric_labels(c_tr, h_tr, l_tr, atr_train, pt_mult, sl_mult, max_bars)

    c_oos = df_oos["Close"].values; h_oos = df_oos["High"].values; l_oos = df_oos["Low"].values
    labels_oos = fast_asymmetric_labels(c_oos, h_oos, l_oos, atr_oos, pt_mult, sl_mult, max_bars)

    n_long = int((labels_tr == 1).sum()); n_short = int((labels_tr == 2).sum()); n_hold = int((labels_tr == 0).sum())
    total_l = len(labels_tr)
    print(f"  Train Címkék: Long={n_long:,} ({n_long/total_l*100:.1f}%), Short={n_short:,} ({n_short/total_l*100:.1f}%), Hold={n_hold:,} ({n_hold/total_l*100:.1f}%)")

    # Robusztus skálázás
    scaler = RobustScaler()
    feat_train_scaled = np.clip(scaler.fit_transform(feat_train), -5.0, 5.0)
    feat_oos_scaled = np.clip(scaler.transform(feat_oos), -5.0, 5.0)

    split_idx = int(len(feat_train_scaled) * 0.85)
    
    train_ds = MTFDataset(feat_train_scaled[:split_idx], hmm_train[:split_idx], labels_tr[:split_idx], seq_len=seq_len)
    val_ds = MTFDataset(feat_train_scaled[split_idx:], hmm_train[split_idx:], labels_tr[split_idx:], seq_len=seq_len)
    oos_ds = MTFDataset(feat_oos_scaled, hmm_oos, labels_oos, seq_len=seq_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)
    oos_loader = DataLoader(oos_ds, batch_size=512, shuffle=False)

    # Modell felépítése
    model = HMMGuidedTRATCN(
        num_features=len(feat_cols),
        hmm_features=15,
        tcn_channels=(64, 64, 128),
        kernel_size=3,
        num_heads=num_heads,
        hidden_size=64,
        num_classes=3,
        dropout=0.15,
        tau=tau
    ).to(DEVICE)

    # Kiegyensúlyozott osztálysúlyok
    tr_counts = np.bincount(labels_tr[:split_idx], minlength=3)
    w_hold = 1.0
    w_long = float(tr_counts[0] / max(tr_counts[1], 1))
    w_short = float(tr_counts[0] / max(tr_counts[2], 1))
    class_weights = torch.tensor([w_hold, w_long, w_short], dtype=torch.float32).to(DEVICE)

    loss_fn = SinkhornTRALoss(class_weights=class_weights, eps=0.05, n_iters=3).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    print(f"  Tréning indítása ({epochs} epoch, GPU: {torch.cuda.get_device_name(0)})...")
    best_val_auc = 0.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, task_loss_acc, aux_loss_acc = 0.0, 0.0, 0.0
        n_batches = 0

        # Dinamikus annealing Tau és Sinkhorn lamb
        cur_tau = tau * (1.0 - 0.3 * (epoch - 1) / max(epochs - 1, 1))
        cur_lamb = max(0.05, 0.20 * math.exp(-0.15 * (epoch - 1)))

        for bx, bhmm, by in train_loader:
            bx, bhmm, by = bx.to(DEVICE), bhmm.to(DEVICE), by.to(DEVICE)
            optimizer.zero_grad()

            logits, probs, routing, head_logits = model(bx, bhmm, tau=cur_tau, use_gumbel=True)
            loss, t_loss, aux_l, _ = loss_fn(logits, routing, head_logits, by, lamb_sinkhorn=cur_lamb)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            task_loss_acc += t_loss.item()
            aux_loss_acc += aux_l.item()
            n_batches += 1

        scheduler.step()

        # Val kiértékelés
        model.eval()
        val_probs, val_targets = [], []
        with torch.no_grad():
            for bx, bhmm, by in val_loader:
                bx, bhmm = bx.to(DEVICE), bhmm.to(DEVICE)
                _, probs, _, _ = model(bx, bhmm, tau=tau, use_gumbel=False)
                val_probs.append(probs.cpu().numpy())
                val_targets.append(by.numpy())

        val_probs = np.concatenate(val_probs, axis=0)
        val_targets = np.concatenate(val_targets, axis=0)

        auc_long = roc_auc_score((val_targets == 1).astype(int), val_probs[:, 1]) if len(np.unique(val_targets == 1)) > 1 else 0.5
        auc_short = roc_auc_score((val_targets == 2).astype(int), val_probs[:, 2]) if len(np.unique(val_targets == 2)) > 1 else 0.5
        mean_auc = (auc_long + auc_short) / 2.0
        val_acc = (val_probs.argmax(axis=1) == val_targets).mean() * 100.0

        is_best = mean_auc > best_val_auc
        if is_best:
            best_val_auc = mean_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        marker = "⭐ BEST" if is_best else ""
        print(f"  Epoch {epoch:2d}/{epochs:2d} | Loss: {total_loss/n_batches:.4f} (Task: {task_loss_acc/n_batches:.4f}, Aux: {aux_loss_acc/n_batches:.4f}) | Val AUC: {mean_auc:.4f} | Val Acc: {val_acc:.1f}% {marker}")

    # Legjobb súlyok visszatöltése
    if best_state is not None:
        model.load_state_dict(best_state)

    # =========================================================================
    # SZIGORÚ OOS AUDIT
    # =========================================================================
    print(f"\n🎓 [XAUUSD {tf.upper()}] SZIGORÚ OOS ZÁRÓVIZSGA FUTTATÁSA ({len(df_oos):,} bár)...")
    model.eval()
    oos_probs, oos_routings = [], []
    with torch.no_grad():
        for bx, bhmm, _ in oos_loader:
            bx, bhmm = bx.to(DEVICE), bhmm.to(DEVICE)
            _, probs, routing, _ = model(bx, bhmm, tau=tau, use_gumbel=False)
            oos_probs.append(probs.cpu().numpy())
            oos_routings.append(routing.cpu().numpy())

    oos_probs = np.concatenate(oos_probs, axis=0)
    oos_routings = np.concatenate(oos_routings, axis=0)

    # Nem-átfedő szimuláció
    p_long = oos_probs[:, 1]
    p_short = oos_probs[:, 2]
    c_sub = c_oos[seq_len - 1:]
    h_sub = h_oos[seq_len - 1:]
    l_sub = l_oos[seq_len - 1:]
    atr_sub = atr_oos[seq_len - 1:]

    n_samples = min(len(p_long), len(c_sub))
    trades = []
    trade_end_bar = -1

    for i in range(n_samples - max_bars):
        if i <= trade_end_bar:
            continue

        pl, ps = p_long[i], p_short[i]
        delta = pl - ps

        direction = 0
        if delta >= 0.020 and pl >= th:
            direction = 1
        elif delta <= -0.020 and ps >= th:
            direction = 2

        if direction == 0:
            continue

        entry_p = c_sub[i]
        cur_atr = max(atr_sub[i], 0.1)

        pt_p = entry_p + (pt_mult * cur_atr) if direction == 1 else entry_p - (pt_mult * cur_atr)
        sl_p = entry_p - (sl_mult * cur_atr) if direction == 1 else entry_p + (sl_mult * cur_atr)

        exit_bar = i + max_bars
        exit_p = c_sub[exit_bar]
        pnl = ((exit_p - entry_p) / cur_atr) if direction == 1 else ((entry_p - exit_p) / cur_atr)

        for f in range(1, max_bars + 1):
            idx = i + f
            bh, bl = h_sub[idx], l_sub[idx]
            if direction == 1:
                if bl <= sl_p:
                    exit_bar = idx
                    pnl = -sl_mult
                    break
                elif bh >= pt_p:
                    exit_bar = idx
                    pnl = pt_mult
                    break
            else:
                if bh >= sl_p:
                    exit_bar = idx
                    pnl = -sl_mult
                    break
                elif bl <= pt_p:
                    exit_bar = idx
                    pnl = pt_mult
                    break

        trade_end_bar = exit_bar
        trades.append({"dir": direction, "pnl": pnl})

    df_t = pd.DataFrame(trades) if trades else pd.DataFrame(columns=["dir", "pnl"])
    n_trades = len(df_t)
    n_wins = int((df_t["pnl"] > 0).sum()) if n_trades > 0 else 0
    win_rate = (n_wins / n_trades * 100.0) if n_trades > 0 else 0.0

    gross_profit = float(df_t.loc[df_t["pnl"] > 0, "pnl"].sum()) if n_trades > 0 else 0.0
    gross_loss = float(abs(df_t.loc[df_t["pnl"] < 0, "pnl"].sum())) if n_trades > 0 else 1.0
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else 9.99
    net_atr = float(df_t["pnl"].sum()) if n_trades > 0 else 0.0

    auc_l_oos = roc_auc_score((labels_oos[seq_len - 1:] == 1).astype(int), p_long) if len(np.unique(labels_oos == 1)) > 1 else 0.5
    auc_s_oos = roc_auc_score((labels_oos[seq_len - 1:] == 2).astype(int), p_short) if len(np.unique(labels_oos == 2)) > 1 else 0.5
    oos_auc = (auc_l_oos + auc_s_oos) / 2.0

    mean_routing = oos_routings.mean(axis=0)
    head_shares = [float(h * 100) for h in mean_routing]

    print(f"\n📊 [XAUUSD {tf.upper()}] VIZSGAEREDMÉNYEK (OOS):")
    print(f"  ✅ Kereskedések száma : {n_trades:,}")
    print(f"  ✅ Win Rate           : {win_rate:.2f}%")
    print(f"  ✅ Profit Factor      : {profit_factor:.2f}")
    print(f"  ✅ Net PnL (ATR)      : {net_atr:+.1f} ATR")
    print(f"  ✅ Val / OOS AUC      : {best_val_auc:.4f} / {oos_auc:.4f}")
    print(f"  ✅ Fejek megoszlása   : Fej 0={head_shares[0]:.1f}%, Fej 1={head_shares[1]:.1f}%, Fej 2={head_shares[2]:.1f}%")

    # MENTÉS: Mindkét néven (szabványos _XAUUSD és legacy suffix-mentes)
    model_save_payload = {
        "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
        "config": {
            "num_features": len(feat_cols),
            "hmm_features": 15,
            "tcn_channels": (64, 64, 128),
            "kernel_size": 3,
            "num_heads": num_heads,
            "hidden_size": 64,
            "num_classes": 3,
            "dropout": 0.15,
            "tau": tau,
            "threshold": th,
            "pt_mult": pt_mult,
            "sl_mult": sl_mult,
            "max_bars": max_bars,
            "seq_len": seq_len,
            "has_skip": True
        },
        "features": feat_cols,
        "symbol": "XAUUSD",
        "timeframe": tf,
        "oos_stats": {
            "winrate": round(win_rate, 2),
            "pf": round(profit_factor, 2),
            "net_atr": round(net_atr, 1),
            "val_auc": round(oos_auc, 4),
            "trades": n_trades
        }
    }

    # 1. Szabványos név: tra_tcn_rag_{tf}_XAUUSD.pt
    path_std_pt = MODEL_DIR / f"tra_tcn_rag_{tf}_XAUUSD.pt"
    path_std_pkl = MODEL_DIR / f"tra_tcn_scaler_rag_{tf}_XAUUSD.pkl"
    torch.save(model_save_payload, path_std_pt)
    joblib.dump(scaler, path_std_pkl)

    # 2. Legacy fallback név: tra_tcn_rag_{tf}.pt
    path_leg_pt = MODEL_DIR / f"tra_tcn_rag_{tf}.pt"
    path_leg_pkl = MODEL_DIR / f"tra_tcn_scaler_rag_{tf}.pkl"
    torch.save(model_save_payload, path_leg_pt)
    joblib.dump(scaler, path_leg_pkl)

    # 3. Mappa alatti struktúra: /data/LGBM_copilot/models/XAUUSD/
    dir_xau = MODEL_DIR / "XAUUSD"
    dir_xau.mkdir(parents=True, exist_ok=True)
    try:
        if (dir_xau / f"tra_tcn_rag_{tf}.pt").is_symlink():
            (dir_xau / f"tra_tcn_rag_{tf}.pt").unlink()
        torch.save(model_save_payload, dir_xau / f"tra_tcn_rag_{tf}.pt")
        joblib.dump(scaler, dir_xau / f"tra_tcn_scaler_rag_{tf}.pkl")
    except Exception as e:
        print(f"  ⚠️ Symlink/Copy figyelmeztetés XAUUSD mappában: {e}")

    # 4. Biztonsági másolat
    torch.save(model_save_payload, BACKUP_DIR / f"tra_tcn_rag_{tf}_XAUUSD.pt")
    joblib.dump(scaler, BACKUP_DIR / f"tra_tcn_scaler_rag_{tf}_XAUUSD.pkl")

    print(f"  💾 Modell sikeresen elmentve: {path_std_pt.name} & {path_leg_pt.name}")

    cfg_save = {
        "symbol": "XAUUSD",
        "tf": tf,
        "type": cfg["type"],
        "num_features": len(feat_cols),
        "num_heads": num_heads,
        "seq_len": seq_len,
        "oos_trades": n_trades,
        "oos_winrate": round(win_rate, 2),
        "oos_pf": round(profit_factor, 2),
        "oos_net_atr": round(net_atr, 1),
        "oos_auc": round(oos_auc, 4),
        "head_distribution": [round(s, 1) for s in head_shares],
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    }
    with open(STATE_DIR / f"best_optuna_hmm_tra_XAUUSD_{tf}.json", "w") as f:
        json.dump(cfg_save, f, indent=2)

    return cfg_save


def main():
    parser = argparse.ArgumentParser(description="XAUUSD TRA-TCN Ensemble Trainer")
    parser.add_argument("--tf", type=str, default="all", help="1m, 2m, 3m, 5m, 10m vagy vesszővel elválasztva")
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()

    target_tfs = TIMEFRAMES if args.tf == "all" else [t.strip() for t in args.tf.split(",") if t.strip()]

    print("=" * 90)
    print("⭐ XAUUSD TELJES 5-IDŐSÍKOS TRA-TCN ENSEMBLE GYÁRTÓSOR INDÍTÁSA ⭐")
    print(f"Cél idősíkok: {target_tfs} | Epochs: {args.epochs}")
    print(f"Eszköz: {DEVICE} ({torch.cuda.get_device_name(0)}) | HMM: XAUUSD_hmm_v1.pkl")
    print("=" * 90)

    # 1. HMM Engine inicializálása
    hmm_path = HMM_DIR / "XAUUSD_hmm_v1.pkl"
    if not hmm_path.exists():
        raise FileNotFoundError(f"Nem található a HMM modell: {hmm_path}")
    with open(hmm_path, "rb") as f:
        hmm_payload = pickle.load(f)
    hmm_engine = RabinerCausalHMM(hmm_payload)
    print("✅ Rabiner Causal HMM sikeresen betöltve és inicializálva (XAUUSD).")

    # 2. Idősíkok tréningje
    results = {}
    start_time = time.time()
    for tf in target_tfs:
        res = train_single_timeframe(tf, hmm_engine, epochs=args.epochs, batch_size=256)
        results[tf] = res

    elapsed = time.time() - start_time
    print("\n" + "=" * 90)
    print(f"🎉 MINDEGYIK XAUUSD MODELL BETANÍTÁSA SIKERESEN BEFEJEZŐDÖTT! (Összes idő: {elapsed/60:.1f} perc)")
    print("=" * 90)
    print(f"{'Idősík':<8} | {'Típus':<12} | {'Fejek':<6} | {'OOS Win%':<10} | {'OOS PF':<8} | {'Net ATR':<10} | {'OOS AUC':<8}")
    print("-" * 75)
    for tf in target_tfs:
        r = results[tf]
        print(f"{tf.upper():<8} | {r['type']:<12} | {r['num_heads']:<6} | {r['oos_winrate']:>6.2f}%    | {r['oos_pf']:>6.2f} | +{r['oos_net_atr']:>6.1f} ATR | {r['oos_auc']:>6.4f}")

    summary_path = STATE_DIR / "xauusd_hmm_tra_mtf_summary.json"
    existing_results = {}
    if summary_path.exists():
        try:
            with open(summary_path, "r") as f:
                existing_results = json.load(f)
        except Exception:
            pass
    existing_results.update(results)
    with open(summary_path, "w") as f:
        json.dump(existing_results, f, indent=2)
    print(f"\n💾 Hivatalos gyártási eredmények elmentve: {summary_path}")


if __name__ == "__main__":
    main()
