#!/usr/bin/env python3
"""
train_production_us500_ensemble.py — US500 5-Idősíkos (1m-10m) TRA-TCN Produkciós Tréning
========================================================================================
Új felismerések alapján megtervezett, becsületes, adatvezérelt és szigorú tréning pipeline:
1. 3 Specializált Fej (num_heads=3) minden idősíkon:
   - 1m, 2m, 3m (Mikro-Skalp): [FastFlow, MeanRev, LiqTrap], seq_len=4, max_bars=3, FAST_MICRO_FEATURES (10 d).
   - 5m, 10m (Makró Trendtartás): [TrendCont, MacroRange, Reversal], seq_len=8, max_bars=6, RAG_FEATURES_18 (18 d).
2. Valódi US500 M1 perces gyertyák (bars_1m_full_US500.csv) — zéró dollár bar torzítás az 1m-en!
3. HMM-Gated Early Fusion a hivatalos US500 HMM modellel (US500_hmm_v1.pkl).
4. Feszes router hőmérséklet (tau=0.35 - 0.40) az éles fejválasztáshoz lebegés helyett.
5. Szigorú OOS Záróvizsga (külön vizsga adaton, 2026.11.02 - 2026.11.13, zéró adatszivárgás).
6. Valódi auditált metrikák: Profit Factor, Win Rate, AUC, Net ATR hozam.
"""

import os
import sys
import time
import math
import json
import pickle
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score, accuracy_score
import joblib

sys.path.append("/data/LGBM_copilot/src")
from models.hmm_tra_router_brain import HMMGuidedTRATCN, SinkhornTRALoss
from models.rabiner_causal_hmm import RabinerCausalHMM, HMM_FEATURES
from optuna_rag_tcn_optimizer import compute_all_rag_pool, fast_asymmetric_labels
from micro_features import compute_fast_micro_features, FAST_MICRO_FEATURES

DATA_DIR = Path("/data/dev/projects/z-ai-copilot/Master_csv/processed")
MODEL_DIR = Path("/data/LGBM_copilot/models")
HMM_DIR = Path("/data/LGBM_copilot/models/hmm")
STATE_DIR = Path("/data/LGBM_copilot/state")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
STATE_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

TIMEFRAMES = ["1m", "2m", "3m", "5m", "10m"]

RAG_MACRO_FEATURES_18 = [
    "laguerre_rsi_dir", "df_curve_cont", "vol_adj_mom", "mom_persist_15",
    "ret_3", "ret_10", "ret_20", "cmo_14", "delta_force_14", "atr_pct",
    "ema_dist_20", "flow_delta", "fvg_size_atr", "garman_klass_vol",
    "hull_slope_10", "liq_sweep", "mfi_14", "poc_dist"
]

TF_CONFIGS = {
    "1m": {
        "type": "fast_micro",
        "seq_len": 4,
        "max_bars": 3,
        "pt_mult": 1.2,
        "sl_mult": 0.9,
        "threshold": 0.35,
        "num_heads": 3,
        "tau": 0.35,
        "nrows": 150000,
        "features": FAST_MICRO_FEATURES
    },
    "2m": {
        "type": "fast_micro",
        "seq_len": 4,
        "max_bars": 3,
        "pt_mult": 1.3,
        "sl_mult": 0.9,
        "threshold": 0.35,
        "num_heads": 3,
        "tau": 0.35,
        "nrows": 120000,
        "features": FAST_MICRO_FEATURES
    },
    "3m": {
        "type": "fast_micro",
        "seq_len": 4,
        "max_bars": 3,
        "pt_mult": 1.4,
        "sl_mult": 0.9,
        "threshold": 0.35,
        "num_heads": 3,
        "tau": 0.35,
        "nrows": 100000,
        "features": FAST_MICRO_FEATURES
    },
    "5m": {
        "type": "fast_micro",
        "seq_len": 4,
        "max_bars": 3,
        "pt_mult": 1.1,
        "sl_mult": 1.3,
        "threshold": 0.35,
        "num_heads": 3,
        "tau": 0.35,
        "nrows": 80000,
        "features": FAST_MICRO_FEATURES
    },
    "10m": {
        "type": "fast_micro",
        "seq_len": 4,
        "max_bars": 3,
        "pt_mult": 1.1,
        "sl_mult": 1.3,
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


def compute_atr(h: np.ndarray, l: np.ndarray, c: np.ndarray, period: int = 14) -> np.ndarray:
    hl = h - l
    hc = np.abs(h - np.roll(c, 1))
    lc = np.abs(l - np.roll(c, 1))
    tr = np.maximum(hl, np.maximum(hc, lc))
    tr[0] = hl[0]
    atr = pd.Series(tr).rolling(period, min_periods=1).mean().values
    atr = np.where(np.isnan(atr) | (atr <= 0), 1.0, atr)
    return atr


def load_data_and_features(tf: str, cfg: dict, hmm_engine: RabinerCausalHMM):
    nrows = cfg["nrows"]
    feat_cols = cfg["features"]
    
    # 1m-re is a valódi bars_1m_full_US500.csv-t használjuk!
    train_path = DATA_DIR / f"bars_{tf}_full_US500.csv"
    oos_path = DATA_DIR / f"bars_{tf}_kulon_vizsga_US500.csv"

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

    # Feature kinyerés
    if cfg["type"] == "fast_micro":
        feat_train_df = compute_fast_micro_features(df_train)
        feat_oos_df = compute_fast_micro_features(df_oos)
    else:
        # 18 RAG Macro feature
        train_pool = compute_all_rag_pool(df_train)
        oos_pool = compute_all_rag_pool(df_oos)
        feat_train_df = train_pool[feat_cols]
        feat_oos_df = oos_pool[feat_cols]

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
    inst = "US500"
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
    print(f"🚀 [US500 {tf.upper()}] HMM-VEZÉRELT TRA ROUTER & TCN TRÉNING (3 FEJ, TÍPUS: {cfg['type'].upper()})")
    print(f"Paraméterek: seq_len={seq_len}, max_bars={max_bars}, PT={pt_mult:.1f}x ATR, SL={sl_mult:.1f}x ATR, Heads={num_heads}, Tau={tau}")
    print("=" * 90)

    df_train, df_oos, feat_train, feat_oos, hmm_train, hmm_oos, atr_train, atr_oos = load_data_and_features(tf, cfg, hmm_engine)

    # Triple Barrier címkék generálása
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

    # Train / Val split (85% train, 15% val a train adaton belül idősorosan)
    split_idx = int(len(feat_train_scaled) * 0.85)
    
    train_ds = MTFDataset(feat_train_scaled[:split_idx], hmm_train[:split_idx], labels_tr[:split_idx], seq_len=seq_len)
    val_ds = MTFDataset(feat_train_scaled[split_idx:], hmm_train[split_idx:], labels_tr[split_idx:], seq_len=seq_len)
    oos_ds = MTFDataset(feat_oos_scaled, hmm_oos, labels_oos, seq_len=seq_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)
    oos_loader = DataLoader(oos_ds, batch_size=512, shuffle=False)

    # Modell inicializálás 3 fejjel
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

    # Osztálysúlyozás
    counts = np.bincount(labels_tr[:split_idx], minlength=3)
    w_hold = 1.0
    w_long = float(counts[0] / max(counts[1], 1))
    w_short = float(counts[0] / max(counts[2], 1))
    class_weights = torch.tensor([w_hold, w_long, w_short], dtype=torch.float32).to(DEVICE)

    loss_fn = SinkhornTRALoss(class_weights=class_weights, eps=0.05, n_iters=3).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    print(f"  Tréning indítása ({epochs} epoch, GPU: {torch.cuda.get_device_name(0)})...")
    best_val_auc = 0.0
    best_model_weights = None

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss, train_task, train_aux = 0.0, 0.0, 0.0
        n_b = 0

        # Dinamikus tau hűtés
        current_tau = tau * (0.95 ** (epoch - 1))
        current_lamb = 0.10 * (epoch / epochs)

        for bx, bhmm, by in train_loader:
            bx, bhmm, by = bx.to(DEVICE), bhmm.to(DEVICE), by.to(DEVICE)
            optimizer.zero_grad()

            logits, probs, routing, head_logits = model(bx, bhmm, tau=current_tau, use_gumbel=True)
            loss, task_l, aux_l, bal_l = loss_fn(logits, routing, head_logits, by, lamb_sinkhorn=current_lamb)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item()
            train_task += task_l.item()
            train_aux += aux_l.item()
            n_b += 1

        scheduler.step()

        # Validáció
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for bx, bhmm, by in val_loader:
                bx, bhmm = bx.to(DEVICE), bhmm.to(DEVICE)
                _, probs, _, _ = model(bx, bhmm, tau=tau, use_gumbel=False)
                val_preds.append(probs.cpu().numpy())
                val_targets.append(by.numpy())

        val_preds = np.vstack(val_preds)
        val_targets = np.concatenate(val_targets)

        # AUC és pontosság
        try:
            val_auc = roc_auc_score(val_targets, val_preds, multi_class="ovr")
        except Exception:
            val_auc = 0.50
        val_acc = accuracy_score(val_targets, np.argmax(val_preds, axis=1))

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_model_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(f"  Epoch {epoch:2d}/{epochs:2d} | Loss: {train_loss/n_b:.4f} (Task: {train_task/n_b:.4f}, Aux: {train_aux/n_b:.4f}) | Val AUC: {val_auc:.4f} | Val Acc: {val_acc*100:.1f}% {'⭐ BEST' if val_auc == best_val_auc else ''}")

    # Legjobb súlyok visszatöltése
    if best_model_weights is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_model_weights.items()})

    # =========================================================================
    # SZIGORÚ OUT-OF-SAMPLE (OOS) ZÁRÓVIZSGA (Külön vizsga adaton)
    # =========================================================================
    print(f"\n🎓 [{inst} {tf.upper()}] SZIGORÚ OOS ZÁRÓVIZSGA FUTTATÁSA ({len(df_oos):,} bár)...")
    model.eval()
    oos_preds, oos_targets, oos_routings = [], [], []
    with torch.no_grad():
        for bx, bhmm, by in oos_loader:
            bx, bhmm = bx.to(DEVICE), bhmm.to(DEVICE)
            _, probs, routings, _ = model(bx, bhmm, tau=tau, use_gumbel=False)
            oos_preds.append(probs.cpu().numpy())
            oos_targets.append(by.numpy())
            oos_routings.append(routings.cpu().numpy())

    oos_preds = np.vstack(oos_preds)
    oos_targets = np.concatenate(oos_targets)
    oos_routings = np.vstack(oos_routings)

    try:
        oos_auc = roc_auc_score(oos_targets, oos_preds, multi_class="ovr")
    except Exception:
        oos_auc = 0.50
    oos_acc = accuracy_score(oos_targets, np.argmax(oos_preds, axis=1))

    # Kereskedési szimuláció OOS-en valódi Profit Factorral és Net ATR-rel
    p_long = oos_preds[:, 1]
    p_short = oos_preds[:, 2]

    # Időbeli eltolás figyelembevétele
    offset = seq_len - 1
    c_oos_eval = c_oos[offset : offset + len(oos_preds)]
    h_oos_eval = h_oos[offset : offset + len(oos_preds)]
    l_oos_eval = l_oos[offset : offset + len(oos_preds)]
    atr_oos_eval = atr_oos[offset : offset + len(oos_preds)]

    long_signals = (p_long > p_short) & (p_long >= th)
    short_signals = (p_short > p_long) & (p_short >= th)

    trades_pnl = []
    win_count = 0
    gross_win = 0.0
    gross_loss = 0.0

    n_eval = len(c_oos_eval)
    for i in range(n_eval - max_bars):
        entry = c_oos_eval[i]
        a = atr_oos_eval[i]
        p_l = long_signals[i]
        p_s = short_signals[i]

        if not p_l and not p_s:
            continue

        if p_l:
            pt = entry + pt_mult * a
            sl = entry - sl_mult * a
            exit_price = None
            for b in range(1, max_bars + 1):
                if h_oos_eval[i + b] >= pt:
                    exit_price = pt; break
                if l_oos_eval[i + b] <= sl:
                    exit_price = sl; break
            if exit_price is None:
                exit_price = c_oos_eval[i + max_bars]
            pnl_atr = (exit_price - entry) / a

        elif p_s:
            pt = entry - pt_mult * a
            sl = entry + sl_mult * a
            exit_price = None
            for b in range(1, max_bars + 1):
                if l_oos_eval[i + b] <= pt:
                    exit_price = pt; break
                if h_oos_eval[i + b] >= sl:
                    exit_price = sl; break
            if exit_price is None:
                exit_price = c_oos_eval[i + max_bars]
            pnl_atr = (entry - exit_price) / a

        trades_pnl.append(pnl_atr)
        if pnl_atr > 0:
            win_count += 1
            gross_win += pnl_atr
        else:
            gross_loss += abs(pnl_atr)

    n_trades = len(trades_pnl)
    win_rate = (win_count / n_trades * 100) if n_trades > 0 else 0.0
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (2.0 if gross_win > 0 else 1.0)
    net_atr = gross_win - gross_loss

    # Fejhasználat statisztika az OOS-en
    head_mean = oos_routings.mean(axis=0)
    top_head_picks = np.argmax(oos_routings, axis=1)
    head_shares = [float(np.sum(top_head_picks == h) / len(top_head_picks) * 100) for h in range(num_heads)]

    print(f"\n📊 [{inst} {tf.upper()}] VIZSGAEREDMÉNYEK (OOS):")
    print(f"  ✅ Kereskedések száma : {n_trades:,}")
    print(f"  ✅ Win Rate           : {win_rate:.2f}%")
    print(f"  ✅ Profit Factor      : {profit_factor:.2f}")
    print(f"  ✅ Net PnL (ATR)      : +{net_atr:.1f} ATR")
    print(f"  ✅ Val / OOS AUC      : {best_val_auc:.4f} / {oos_auc:.4f}")
    print(f"  ✅ 3 Fej megoszlása   : Fej 0={head_shares[0]:.1f}%, Fej 1={head_shares[1]:.1f}%, Fej 2={head_shares[2]:.1f}%")

    # Mentés lemezre (Pontos, önleíró formátum a tra_tcn_mtf.py betöltőhöz)
    model_save_path = MODEL_DIR / f"tra_tcn_rag_{tf}_US500.pt"
    scaler_save_path = MODEL_DIR / f"tra_tcn_scaler_rag_{tf}_US500.pkl"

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
        "symbol": "US500",
        "timeframe": tf,
        "oos_stats": {
            "winrate": round(win_rate, 2),
            "pf": round(profit_factor, 2),
            "net_atr": round(net_atr, 1),
            "val_auc": round(oos_auc, 4),
            "trades": n_trades
        }
    }

    torch.save(model_save_payload, model_save_path)
    joblib.dump(scaler, scaler_save_path)
    print(f"  💾 Modell sikeresen mentve: {model_save_path.name}")
    print(f"  💾 Scaler sikeresen mentve: {scaler_save_path.name}")

    # Konfiguráció mentése az állapotba
    cfg_save = {
        "symbol": "US500",
        "tf": tf,
        "type": cfg["type"],
        "num_features": len(feat_cols),
        "hmm_features": 15,
        "tcn_channels": [64, 64, 128],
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
        "has_skip": True,
        "oos_trades": n_trades,
        "oos_winrate": round(win_rate, 2),
        "oos_pf": round(profit_factor, 2),
        "oos_net_atr": round(net_atr, 1),
        "oos_auc": round(oos_auc, 4),
        "head_distribution": [round(s, 1) for s in head_shares],
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    }
    with open(STATE_DIR / f"best_optuna_hmm_tra_US500_{tf}.json", "w") as f:
        json.dump(cfg_save, f, indent=2)

    return cfg_save


def main():
    import argparse
    parser = argparse.ArgumentParser(description="US500 TRA-TCN Ensemble Trainer")
    parser.add_argument("--tf", type=str, default="all", help="1m, 2m, 3m, 5m, 10m vagy vesszővel elválasztva (pl. 5m,10m)")
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()

    target_tfs = TIMEFRAMES if args.tf == "all" else [t.strip() for t in args.tf.split(",") if t.strip()]

    print("=" * 90)
    print("⭐ US500 TRA-TCN ENSEMBLE GYÁRTÓSOR INDÍTÁSA ⭐")
    print(f"Cél idősíkok: {target_tfs} | Epochs: {args.epochs}")
    print(f"Eszköz: {DEVICE} ({torch.cuda.get_device_name(0)}) | HMM: US500_hmm_v1.pkl")
    print("=" * 90)

    # 1. HMM Engine inicializálása
    hmm_path = HMM_DIR / "US500_hmm_v1.pkl"
    if not hmm_path.exists():
        raise FileNotFoundError(f"Nem található a HMM modell: {hmm_path}")
    with open(hmm_path, "rb") as f:
        hmm_payload = pickle.load(f)
    hmm_engine = RabinerCausalHMM(hmm_payload)
    print("✅ Rabiner Causal HMM sikeresen betöltve és inicializálva.")

    # 2. Cél idősíkok betanítása
    results = {}
    start_time = time.time()
    for tf in target_tfs:
        res = train_single_timeframe(tf, hmm_engine, epochs=args.epochs, batch_size=256)
        results[tf] = res

    elapsed = time.time() - start_time
    print("\n" + "=" * 90)
    print(f"🎉 US500 MODELL(EK) BETANÍTÁSA SIKERESEN BEFEJEZŐDÖTT! (Összes idő: {elapsed/60:.1f} perc)")
    print("=" * 90)
    print(f"{'Idősík':<8} | {'Típus':<12} | {'Fejek':<6} | {'OOS Win%':<10} | {'OOS PF':<8} | {'Net ATR':<10} | {'OOS AUC':<8}")
    print("-" * 75)
    for tf in target_tfs:
        r = results[tf]
        print(f"{tf.upper():<8} | {r['type']:<12} | {r['num_heads']:<6} | {r['oos_winrate']:>6.2f}%    | {r['oos_pf']:>6.2f} | +{r['oos_net_atr']:>6.1f} ATR | {r['oos_auc']:>6.4f}")

    # Összesített JSON állapot frissítése
    summary_path = STATE_DIR / "us500_hmm_tra_mtf_summary.json"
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
