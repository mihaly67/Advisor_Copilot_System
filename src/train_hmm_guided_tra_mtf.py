#!/usr/bin/env python3
"""
train_hmm_guided_tra_mtf.py — HMM-Vezérelt TRA Router MTF Tréning & OOS Audit
=============================================================================
Megvalósítja a session_20261113 blueprintet:
1. 5 Idősík MTF Hierarchia: 1m, 2m, 3m, 5m, 10m (BTCUSD és XAUUSD).
2. Tight Causal TCN (RF=15, d=[1,2,4], K=3): zéró fáziskésés az 1m-10m mikro-skalpoláshoz.
3. HMM-Gated Early Fusion: TCN látens reprezentáció + Rabiner 15-d HMM vektor.
4. 4 Specializált Prediktor Fej + Sinkhorn Optimal Transport Router:
   - Microsoft Qlib Sinkhorn OT (eps=0.05, n_iters=3) kollapszus ellen.
   - Hőmérséklet-hűtés: tau cosine schedule (1.0 -> 0.5).
5. Szigorú OOS Záróvizsga (kulon_vizsga adaton) valódi Profit Factor és Net ATR auditálással.
"""

import os
import sys
import time
import math
import json
import pickle
import argparse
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

DATA_DIR = Path("/data/dev/projects/z-ai-copilot/Master_csv/processed")
MODEL_DIR = Path("/data/LGBM_copilot/models")
HMM_DIR = Path("/data/LGBM_copilot/models/hmm")
STATE_DIR = Path("/data/LGBM_copilot/state")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
STATE_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

TIMEFRAMES = ["1m", "2m", "3m", "5m", "10m"]

TF_CONFIGS = {
    "1m": {"max_bars": 6, "pt_mult": 1.5, "sl_mult": 1.0, "threshold": 0.35, "nrows": 120000},
    "2m": {"max_bars": 5, "pt_mult": 1.5, "sl_mult": 1.0, "threshold": 0.35, "nrows": 100000},
    "3m": {"max_bars": 5, "pt_mult": 1.5, "sl_mult": 1.0, "threshold": 0.35, "nrows": 90000},
    "5m": {"max_bars": 5, "pt_mult": 1.5, "sl_mult": 1.0, "threshold": 0.35, "nrows": 75000},
    "10m": {"max_bars": 5, "pt_mult": 1.5, "sl_mult": 1.0, "threshold": 0.35, "nrows": 60000},
}

RAG_FEATURES_18 = [
    "laguerre_rsi_dir",
    "df_curve_cont",
    "vol_adj_mom",
    "mom_persist_15",
    "ret_3",
    "ret_10",
    "ret_20",
    "flow_delta",
    "delta_force_14",
    "obv_slope_14",
    "vol_ma_ratio",
    "garman_klass_vol",
    "variance_ratio_1_4",
    "roll_spread",
    "atr_pct",
    "fvg_size_atr",
    "ob_signal",
    "poc_dist"
]


class HMMSequenceDataset(Dataset):
    """Szekvencia adathalmaz TCN bemenettel + 15-d HMM vektorral."""
    def __init__(
        self,
        features: np.ndarray,
        hmm_vecs: np.ndarray,
        labels: np.ndarray,
        seq_len: int = 10
    ):
        self.seq_len = seq_len
        self.features = torch.tensor(features, dtype=torch.float32)
        self.hmm_vecs = torch.tensor(hmm_vecs, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.n_samples = len(features) - seq_len

    def __len__(self):
        return max(0, self.n_samples)

    def __getitem__(self, idx: int):
        x = self.features[idx : idx + self.seq_len]
        hmm = self.hmm_vecs[idx + self.seq_len - 1]
        y = self.labels[idx + self.seq_len - 1]
        return x, hmm, y


def load_data_and_extract_features(
    symbol: str,
    tf: str,
    hmm_engine: RabinerCausalHMM,
    nrows: int = 80000
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Betölti a train és OOS adatokat, kiszámítja a RAG poolt és a 15-d HMM vektorokat."""
    inst = symbol.upper()
    if inst == "BTCUSD":
        if tf == "1m":
            train_path = DATA_DIR / "dollar_bars_full_BTCUSD.csv"
            oos_path = DATA_DIR / "dollar_bars_kulon_vizsga_BTCUSD.csv"
        else:
            train_path = DATA_DIR / f"bars_{tf}_full_BTCUSD.csv"
            oos_path = DATA_DIR / f"bars_{tf}_kulon_vizsga_BTCUSD.csv"
    elif inst == "XAUUSD":
        if tf == "1m":
            train_path = DATA_DIR / "dollar_bars_full.csv"
            oos_path = DATA_DIR / "dollar_bars_kulon_vizsga.csv"
        else:
            train_path = DATA_DIR / f"bars_{tf}_full.csv"
            oos_path = DATA_DIR / f"bars_{tf}_kulon_vizsga.csv"
    else:
        if tf == "1m":
            train_path = DATA_DIR / f"dollar_bars_full_{inst}.csv"
            oos_path = DATA_DIR / f"dollar_bars_kulon_vizsga_{inst}.csv"
        else:
            train_path = DATA_DIR / f"bars_{tf}_full_{inst}.csv"
            oos_path = DATA_DIR / f"bars_{tf}_kulon_vizsga_{inst}.csv"

    print(f"📖 Betöltés: {train_path.name} (max {nrows:,} bár) & {oos_path.name}")
    total_lines = sum(1 for _ in open(train_path)) - 1
    skip = max(0, total_lines - nrows) if total_lines > nrows else 0
    df_train = pd.read_csv(train_path, skiprows=range(1, skip + 1) if skip > 0 else None)
    df_oos = pd.read_csv(oos_path)

    # 1. RAG pool feature-ök
    feat_train = compute_all_rag_pool(df_train)
    feat_oos = compute_all_rag_pool(df_oos)

    # 2. HMM 15-d vektorok (szigorúan kauzális Rabiner forward szűrés)
    hmm_15d_train, _ = hmm_engine.extract_full_15d_features(df_train)
    hmm_15d_oos, _ = hmm_engine.extract_full_15d_features(df_oos)

    # 3. ATR számítás az aszimmetrikus címkékhez
    c_tr = df_train["Close"].values; h_tr = df_train["High"].values; l_tr = df_train["Low"].values
    tr_tr = np.maximum(h_tr - l_tr, np.maximum(np.abs(h_tr - np.roll(c_tr, 1)), np.abs(l_tr - np.roll(c_tr, 1))))
    tr_tr[0] = h_tr[0] - l_tr[0]
    atr_tr = pd.Series(tr_tr).rolling(14, min_periods=1).mean().fillna(c_tr[0] * 0.005).values

    c_oos = df_oos["Close"].values; h_oos = df_oos["High"].values; l_oos = df_oos["Low"].values
    tr_oos = np.maximum(h_oos - l_oos, np.maximum(np.abs(h_oos - np.roll(c_oos, 1)), np.abs(l_oos - np.roll(c_oos, 1))))
    tr_oos[0] = h_oos[0] - l_oos[0]
    atr_oos = pd.Series(tr_oos).rolling(14, min_periods=1).mean().fillna(c_oos[0] * 0.005).values

    return df_train, df_oos, feat_train, feat_oos, hmm_15d_train, hmm_15d_oos, atr_tr, atr_oos


def train_single_timeframe(
    symbol: str,
    tf: str,
    hmm_engine: RabinerCausalHMM,
    epochs: int = 6,
    batch_size: int = 256
) -> Dict[str, Any]:
    inst = symbol.upper()
    cfg = TF_CONFIGS[tf]
    max_bars = cfg["max_bars"]
    pt_mult = cfg["pt_mult"]
    sl_mult = cfg["sl_mult"]
    th = cfg["threshold"]
    nrows = cfg["nrows"]

    print("\n" + "=" * 85)
    print(f"🚀 [{inst} {tf.upper()}] HMM-VEZÉRELT TRA ROUTER & TIGHT TCN (RF=15) TRÉNING")
    print(f"Konfig: max_bars={max_bars}, PT={pt_mult:.1f}x ATR, SL={sl_mult:.1f}x ATR, Batch={batch_size}")
    print("=" * 85)

    (
        df_train, df_oos,
        feat_train, feat_oos,
        hmm_tr, hmm_oos,
        atr_tr, atr_oos
    ) = load_data_and_extract_features(inst, tf, hmm_engine, nrows=nrows)

    # Címkék generálása
    c_tr = df_train["Close"].values; h_tr = df_train["High"].values; l_tr = df_train["Low"].values
    labels_tr = fast_asymmetric_labels(c_tr, h_tr, l_tr, atr_tr, pt_mult, sl_mult, max_bars)

    c_oos = df_oos["Close"].values; h_oos = df_oos["High"].values; l_oos = df_oos["Low"].values
    labels_oos = fast_asymmetric_labels(c_oos, h_oos, l_oos, atr_oos, pt_mult, sl_mult, max_bars)

    n_long = int((labels_tr == 1).sum()); n_short = int((labels_tr == 2).sum()); n_hold = int((labels_tr == 0).sum())
    total_l = len(labels_tr)
    print(f"  Aszimmetrikus Címkék: Long={n_long:,} ({n_long/total_l*100:.1f}%), Short={n_short:,} ({n_short/total_l*100:.1f}%), Hold={n_hold:,} ({n_hold/total_l*100:.1f}%)")

    # Scaler illesztés a 18 RAG feature-re
    scaler = RobustScaler()
    X_tr_raw = feat_train[RAG_FEATURES_18].values
    X_tr_norm = np.clip(scaler.fit_transform(X_tr_raw), -5.0, 5.0)

    X_oos_raw = feat_oos[RAG_FEATURES_18].values
    X_oos_norm = np.clip(scaler.transform(X_oos_raw), -5.0, 5.0)

    # Train / Val felosztás (85% / 15%) időrendben
    split_idx = int(len(X_tr_norm) * 0.85)
    train_x = X_tr_norm[:split_idx]; train_hmm = hmm_tr[:split_idx]; train_y = labels_tr[:split_idx]
    val_x = X_tr_norm[split_idx:]; val_hmm = hmm_tr[split_idx:]; val_y = labels_tr[split_idx:]

    train_ds = HMMSequenceDataset(train_x, train_hmm, train_y, seq_len=10)
    val_ds = HMMSequenceDataset(val_x, val_hmm, val_y, seq_len=10)
    oos_ds = HMMSequenceDataset(X_oos_norm, hmm_oos, labels_oos, seq_len=10)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False)
    oos_loader = DataLoader(oos_ds, batch_size=batch_size * 2, shuffle=False)

    # Modell inicializálás
    model = HMMGuidedTRATCN(
        num_features=len(RAG_FEATURES_18),
        hmm_features=15,
        tcn_channels=(64, 64, 128),
        kernel_size=3,
        num_heads=4,
        hidden_size=64,
        num_classes=3,
        dropout=0.15,
        tau=0.5
    ).to(DEVICE)

    # Osztálysúlyok kiegyensúlyozáshoz
    class_counts = np.bincount(train_y, minlength=3)
    w_hold = 1.0
    w_long = float(class_counts[0] / max(class_counts[1], 1))
    w_short = float(class_counts[0] / max(class_counts[2], 1))
    if inst == "BTCUSD":
        w_short *= 1.2  # BTC down-side aszimmetria
    class_weights = torch.tensor([w_hold, w_long, w_short], dtype=torch.float32).to(DEVICE)

    loss_fn = SinkhornTRALoss(class_weights=class_weights, eps=0.05, n_iters=3).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_auc = 0.0
    best_state_dict = None

    print(f"\n⏳ Tréning ({epochs} epoch, GPU: {DEVICE})...")
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()

        # Cosine hűtés a tau hőmérsékletre (1.0 -> 0.5)
        current_tau = 0.5 + 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / max(epochs - 1, 1))) / 2.0
        # Exponenciális decay a Sinkhorn lambda súlyra (0.2 -> 0.05)
        current_lamb = max(0.05, 0.2 * math.exp(-0.1 * (epoch - 1)))

        train_loss, train_task, train_aux, train_bal = 0.0, 0.0, 0.0, 0.0
        n_batches = 0

        for bx, bhmm, by in train_loader:
            bx = bx.to(DEVICE); bhmm = bhmm.to(DEVICE); by = by.to(DEVICE)
            optimizer.zero_grad()

            logits, probs, routing, head_logits = model(bx, bhmm, tau=current_tau, use_gumbel=True)
            loss, task_l, aux_l, bal_l = loss_fn(logits, routing, head_logits, by, lamb_sinkhorn=current_lamb)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item()
            train_task += task_l.item()
            train_aux += aux_l.item()
            train_bal += bal_l.item()
            n_batches += 1

        scheduler.step()

        # Validáció
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for bx, bhmm, by in val_loader:
                bx = bx.to(DEVICE); bhmm = bhmm.to(DEVICE)
                _, probs, _, _ = model(bx, bhmm, tau=0.5, use_gumbel=False)
                val_preds.append(probs.cpu().numpy())
                val_targets.append(by.numpy())

        val_preds = np.concatenate(val_preds, axis=0)
        val_targets = np.concatenate(val_targets, axis=0)

        # Multi-class AUC
        try:
            val_auc = roc_auc_score(val_targets, val_preds, multi_class="ovr")
        except Exception:
            val_auc = 0.5

        val_acc = accuracy_score(val_targets, np.argmax(val_preds, axis=1))
        dur = time.time() - t0

        print(f"  Epoch [{epoch:02d}/{epochs:02d}] ({dur:.1f}s) | Loss: {train_loss/n_batches:.4f} (task:{train_task/n_batches:.3f}, aux:{train_aux/n_batches:.3f}) | tau: {current_tau:.2f} | Val AUC: {val_auc:.4f} | Val Acc: {val_acc*100:.1f}%")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Legjobb modell visszatöltése
    if best_state_dict is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state_dict.items()})

    # =========================================================================
    # SZIGORÚAN FÜGGETLEN OOS VIZSGA (Külön vizsga sosem látott adatokon)
    # =========================================================================
    print(f"\n📊 [{inst} {tf.upper()}] SZIGORÚ OOS ZÁRÓVIZSGA AUDITÁLÁS...")
    model.eval()
    oos_probs, oos_routings = [], []
    with torch.no_grad():
        for bx, bhmm, by in oos_loader:
            bx = bx.to(DEVICE); bhmm = bhmm.to(DEVICE)
            _, probs, routing, _ = model(bx, bhmm, tau=0.5, use_gumbel=False)
            oos_probs.append(probs.cpu().numpy())
            oos_routings.append(routing.cpu().numpy())

    oos_probs = np.concatenate(oos_probs, axis=0)
    oos_routings = np.concatenate(oos_routings, axis=0)
    oos_targets = labels_oos[10:]

    # Szimuláció a küszöbök alapján
    p_long = oos_probs[:, 1]
    p_short = oos_probs[:, 2]

    # Pozíciók nyitása: p_long > th vagy p_short > th
    trades = 0; wins = 0; losses = 0
    gross_win_atr = 0.0; gross_loss_atr = 0.0

    for i in range(len(oos_targets)):
        true_lbl = oos_targets[i]
        pred_dir = 0
        if p_long[i] > th and p_long[i] > p_short[i]:
            pred_dir = 1
        elif p_short[i] > th and p_short[i] > p_long[i]:
            pred_dir = 2

        if pred_dir == 0:
            continue

        trades += 1
        if pred_dir == true_lbl:
            wins += 1
            gross_win_atr += pt_mult
        else:
            losses += 1
            gross_loss_atr += sl_mult

    winrate = (wins / trades * 100.0) if trades > 0 else 0.0
    pf = (gross_win_atr / gross_loss_atr) if gross_loss_atr > 0 else (9.99 if gross_win_atr > 0 else 0.0)
    net_atr = gross_win_atr - gross_loss_atr

    # Fej kihasználtság (routing distribution)
    mean_routing = np.mean(oos_routings, axis=0)
    print(f"  Head Routing Használat: FastTrend={mean_routing[0]*100:.1f}%, MeanRev={mean_routing[1]*100:.1f}%, LiqSweep={mean_routing[2]*100:.1f}%, Shock={mean_routing[3]*100:.1f}%")
    print(f"  OOS Eredmények: Kötések={trades:,} | Winrate={winrate:.1f}% | Profit Factor={pf:.2f} | Net ATR={net_atr:+.1f}")

    # Mentés
    suffix = f"_{inst}" if inst != "XAUUSD" else ""
    model_save_path = MODEL_DIR / f"tra_tcn_rag_{tf}{suffix}.pt"
    scaler_save_path = MODEL_DIR / f"tra_tcn_scaler_rag_{tf}{suffix}.pkl"

    checkpoint = {
        "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
        "config": {
            "num_features": len(RAG_FEATURES_18),
            "hmm_features": 15,
            "tcn_channels": (64, 64, 128),
            "kernel_size": 3,
            "num_heads": 4,
            "hidden_size": 64,
            "num_classes": 3,
            "dropout": 0.15,
            "tau": 0.5,
            "threshold": th,
            "pt_mult": pt_mult,
            "sl_mult": sl_mult,
            "max_bars": max_bars,
            "seq_len": 10
        },
        "features": RAG_FEATURES_18,
        "symbol": inst,
        "timeframe": tf,
        "oos_stats": {
            "val_auc": float(best_val_auc),
            "trades": int(trades),
            "winrate": float(winrate),
            "profit_factor": float(pf),
            "net_atr": float(net_atr),
            "routing_usage": mean_routing.tolist()
        }
    }

    torch.save(checkpoint, model_save_path)
    joblib.dump(scaler, scaler_save_path)

    # Instrumentum-specifikus alkönyvtárba is mentés / linkelés
    inst_dir = MODEL_DIR / inst
    inst_dir.mkdir(parents=True, exist_ok=True)
    inst_model_path = inst_dir / f"tra_tcn_rag_{tf}{suffix}.pt"
    inst_scaler_path = inst_dir / f"tra_tcn_scaler_rag_{tf}{suffix}.pkl"
    torch.save(checkpoint, inst_model_path)
    joblib.dump(scaler, inst_scaler_path)

    print(f"💾 Modell elmentve: {model_save_path} & {inst_model_path}")
    print(f"💾 Scaler elmentve: {scaler_save_path} & {inst_scaler_path}")

    return checkpoint["oos_stats"]


def train_all_symbol_mtf(symbol: str):
    inst = symbol.upper()
    print("\n" + "#" * 85)
    print(f"🏆 {inst} TELJES 1M–10M HMM-VEZÉRELT MTF SKALPOLÓ RENDSZER TRÉNING INDÍTÁSA")
    print("#" * 85)

    hmm_path = HMM_DIR / f"{inst}_hmm_v1.pkl"
    if not hmm_path.exists():
        raise FileNotFoundError(f"Nem található a HMM modell: {hmm_path}. Futtasd le először a train_rabiner_hmm.py-t!")

    with open(hmm_path, "rb") as f:
        hmm_dict = pickle.load(f)

    hmm_engine = RabinerCausalHMM(hmm_dict)
    all_summary = {}

    for tf in TIMEFRAMES:
        stats = train_single_timeframe(inst, tf, hmm_engine)
        all_summary[tf] = stats

    # Összegzés mentése
    summary_path = STATE_DIR / f"{inst.lower()}_hmm_tra_mtf_summary.json"
    with open(summary_path, "w") as f:
        json.dump(all_summary, f, indent=2)

    print("\n" + "=" * 85)
    print(f"🏁 {inst} 1M–10M HMM-VEZÉRELT MTF RENDSZER SIKERESEN ELKÉSZÜLT!")
    print(f"📄 Összegző állapot mentve: {summary_path}")
    for tf, st in all_summary.items():
        print(f"  • {tf.upper():4s} -> PF: {st['profit_factor']:.2f} | Winrate: {st['winrate']:.1f}% | Kötések: {st['trades']:4d} | Net ATR: {st['net_atr']:+6.1f} | Val AUC: {st['val_auc']:.4f}")
    print("=" * 85)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", type=str, default="US500", choices=["BTCUSD", "XAUUSD", "US500", "EURUSD", "ALL"])
    args = parser.parse_args()

    if args.symbol == "ALL":
        train_all_symbol_mtf("BTCUSD")
        train_all_symbol_mtf("XAUUSD")
        train_all_symbol_mtf("US500")
        train_all_symbol_mtf("EURUSD")
    else:
        train_all_symbol_mtf(args.symbol)
