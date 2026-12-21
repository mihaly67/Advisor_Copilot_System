#!/usr/bin/env python3
"""
train_optuna_best_models.py — TRA-TCN Tréning az Optuna által talált legjobb hiperparaméterekkel
================================================================================================
Tréningeli és elmenti a kiválasztott idősíkok modelljeit (3m, 5m, 15m) az optimális
RAG feature-alhalmazzal, aszimmetrikus barrier beállításokkal és hálóarchitektúrával.
Elvégzi a szigorú OOS auditot és felülírja a végleges modelleket és scalereket.
"""

import os
import sys
import time
import json
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score
import joblib

sys.path.append("/data/LGBM_copilot/src")
from models.tra_tcn_brain import DirectionalTRA_TCN
from optuna_rag_tcn_optimizer import compute_all_rag_pool, fast_asymmetric_labels

DATA_DIR = Path("/data/dev/projects/z-ai-copilot/Master_csv/processed")
MODEL_SAVE_DIR = Path("/data/LGBM_copilot/models")
STATE_DIR = Path("/data/LGBM_copilot/state")
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class OptunaDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray, seq_len: int = 10):
        self.seq_len = seq_len
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.n_samples = len(features) - seq_len

    def __len__(self):
        return max(0, self.n_samples)

    def __getitem__(self, idx):
        x = self.features[idx : idx + self.seq_len]
        y = self.labels[idx + self.seq_len - 1]
        return x, y


def train_single_timeframe(
    instrument: str,
    tf: str,
    best_info: Dict[str, Any],
    epochs: int = 10,
    batch_size: int = 256,
    nrows: int = 150000
) -> Dict[str, Any]:
    inst = instrument.upper()
    params = best_info["params"]
    attrs = best_info.get("user_attrs", {})

    selected_features: List[str] = attrs.get("selected_features", [])
    pt_mult = float(params["pt_mult"])
    sl_mult = float(params["sl_mult"])
    max_bars = int(params["max_bars"])
    tcn_ch1 = int(params["tcn_ch1"])
    tcn_ch2 = int(params["tcn_ch2"])
    num_states = int(params["num_states"])
    hidden_size = int(params["hidden_size"])
    dropout = float(params["dropout"])
    lr = float(params["lr"])
    decision_threshold = float(params.get("threshold", 0.36))

    inst_suffix = f"_{inst}" if inst != "XAUUSD" else ""
    if tf == "1m":
        train_path = DATA_DIR / f"dollar_bars_full{inst_suffix}.csv"
        oos_path = DATA_DIR / f"dollar_bars_kulon_vizsga{inst_suffix}.csv"
    else:
        train_path = DATA_DIR / f"bars_{tf}_full{inst_suffix}.csv"
        oos_path = DATA_DIR / f"bars_{tf}_kulon_vizsga{inst_suffix}.csv"

    model_path = MODEL_SAVE_DIR / f"tra_tcn_rag_{tf}{inst_suffix}.pt"
    scaler_path = MODEL_SAVE_DIR / f"tra_tcn_scaler_rag_{tf}{inst_suffix}.pkl"

    print("\n" + "=" * 90)
    print(f"🚀 PRODUKCIÓS TRÉNING [{inst} - {tf.upper()}] — OPTUNA BEST HIPERPARAMÉTEREKKEL")
    print(f"  Feature-ök száma: {len(selected_features)} db")
    print(f"  Aszimmetria: PT={pt_mult:.1f}x ATR, SL={sl_mult:.1f}x ATR, Horizont={max_bars} bár")
    print(f"  Háló: TCN=({tcn_ch1},{tcn_ch1},{tcn_ch2},{tcn_ch2}), Router={num_states} állapot, Hidden={hidden_size}")
    print(f"  Célfájlok: {model_path.name} | {scaler_path.name}")
    print("=" * 90)

    # 1. Adatbetöltés
    total_lines = sum(1 for _ in open(train_path)) - 1
    skip = max(0, total_lines - nrows) if total_lines > nrows else 0
    df_train = pd.read_csv(train_path, skiprows=range(1, skip + 1) if skip > 0 else None)
    print(f"📖 Train adat: {len(df_train):,} bár betöltve.")

    feat_pool_train = compute_all_rag_pool(df_train)
    X_train_raw = feat_pool_train[selected_features].values.astype(np.float32)

    c_tr = df_train["Close"].values
    h_tr = df_train["High"].values
    l_tr = df_train["Low"].values
    tr_tr = np.maximum(h_tr - l_tr, np.maximum(np.abs(h_tr - np.roll(c_tr, 1)), np.abs(l_tr - np.roll(c_tr, 1))))
    tr_tr[0] = h_tr[0] - l_tr[0]
    atr_tr = pd.Series(tr_tr).rolling(14, min_periods=1).mean().fillna(0.20).values
    y_train = fast_asymmetric_labels(c_tr, h_tr, l_tr, atr_tr, pt_mult, sl_mult, max_bars)

    # 2. Train / Val split (85% / 15%)
    split_idx = int(len(X_train_raw) * 0.85)
    scaler = RobustScaler()
    X_tr = np.clip(scaler.fit_transform(X_train_raw[:split_idx]), -5.0, 5.0)
    X_val = np.clip(scaler.transform(X_train_raw[split_idx:]), -5.0, 5.0)
    y_tr = y_train[:split_idx]
    y_val = y_train[split_idx:]

    joblib.dump(scaler, scaler_path)
    print(f"💾 Scaler mentve: {scaler_path}")

    train_ds = OptunaDataset(X_tr, y_tr, seq_len=10)
    val_ds = OptunaDataset(X_val, y_val, seq_len=10)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False)

    # 3. Modell építés
    model = DirectionalTRA_TCN(
        num_features=len(selected_features),
        tcn_channels=(tcn_ch1, tcn_ch1, tcn_ch2, tcn_ch2),
        kernel_size=3,
        num_states=num_states,
        hidden_size=hidden_size,
        dropout=dropout
    ).to(DEVICE)

    class_counts = np.bincount(y_tr, minlength=3)
    w_hold = 1.0
    w_long = float(class_counts[0] / max(class_counts[1], 1))
    w_short = float(class_counts[0] / max(class_counts[2], 1))
    weights = torch.tensor([w_hold, w_long, w_short], dtype=torch.float32).to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler_amp = torch.cuda.amp.GradScaler()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_auc = 0.0
    best_epoch = 1

    print(f"⏳ Tréning ({epochs} epoch, GPU={DEVICE})...")
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        train_loss, n_batches = 0.0, 0

        for bx, by in train_loader:
            bx, by = bx.to(DEVICE, non_blocking=True), by.to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                logits, _, _ = model(bx, apply_hard_gate=False)
                loss = criterion(logits, by)

            scaler_amp.scale(loss).backward()
            scaler_amp.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler_amp.step(optimizer)
            scaler_amp.update()

            train_loss += loss.item()
            n_batches += 1

        train_loss /= max(n_batches, 1)
        scheduler.step()

        # Validáció
        model.eval()
        val_loss, val_n = 0.0, 0
        all_raw_probs, all_targets = [], []

        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                with torch.cuda.amp.autocast():
                    logits, raw_probs, _ = model(bx, apply_hard_gate=False)
                    loss = criterion(logits, by)

                val_loss += loss.item()
                val_n += 1
                all_raw_probs.append(raw_probs.cpu().numpy())
                all_targets.append(by.cpu().numpy())

        val_loss /= max(val_n, 1)
        all_raw_probs = np.vstack(all_raw_probs)
        all_targets = np.concatenate(all_targets)

        trade_mask = all_targets != 0
        if trade_mask.sum() > 30:
            target_bin = (all_targets[trade_mask] == 1).astype(int)
            pred_score = all_raw_probs[trade_mask, 1] / (all_raw_probs[trade_mask, 1] + all_raw_probs[trade_mask, 2] + 1e-7)
            val_auc = roc_auc_score(target_bin, pred_score)
        else:
            val_auc = 0.50

        dur = time.time() - t0
        print(f"  Epoch {epoch:02d}/{epochs:02d} ({dur:.1f}s) | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val AUC: {val_auc:.4f}")

        if val_auc > best_val_auc or epoch == 1:
            best_val_auc = val_auc
            best_epoch = epoch
            checkpoint_payload = {
                "epoch": epoch,
                "tf": tf,
                "model_state": model.state_dict(),
                "val_auc": float(val_auc),
                "val_loss": float(val_loss),
                "features": selected_features,
                "config": {
                    "num_features": len(selected_features),
                    "tcn_ch1": tcn_ch1,
                    "tcn_ch2": tcn_ch2,
                    "num_states": num_states,
                    "hidden_size": hidden_size,
                    "dropout": dropout,
                    "lr": lr,
                    "threshold": decision_threshold,
                    "pt_mult": pt_mult,
                    "sl_mult": sl_mult,
                    "max_bars": max_bars
                },
                "pt_mult": pt_mult,
                "sl_mult": sl_mult,
                "max_bars": max_bars
            }
            torch.save(checkpoint_payload, model_path)

    print(f"✅ Legjobb modell elmentve (Epoch {best_epoch}, Val AUC: {best_val_auc:.4f}): {model_path}")

    # 4. KÜLÖN OOS VIZSGA (100% Csalásmentes)
    print("\n" + "-" * 90)
    print(f"📊 SZIGORÚ OOS AUDIT [{inst} - {tf.upper()}] SOSEM LÁTOTT ADATON")
    print(f"  OOS fájl: {oos_path}")
    print("-" * 90)

    df_oos = pd.read_csv(oos_path)
    feat_pool_oos = compute_all_rag_pool(df_oos)
    X_oos_raw = feat_pool_oos[selected_features].values.astype(np.float32)

    c_oos = df_oos["Close"].values
    h_oos = df_oos["High"].values
    l_oos = df_oos["Low"].values
    tr_oos = np.maximum(h_oos - l_oos, np.maximum(np.abs(h_oos - np.roll(c_oos, 1)), np.abs(l_oos - np.roll(c_oos, 1))))
    tr_oos[0] = h_oos[0] - l_oos[0]
    atr_oos = pd.Series(tr_oos).rolling(14, min_periods=1).mean().fillna(0.20).values
    y_oos = fast_asymmetric_labels(c_oos, h_oos, l_oos, atr_oos, pt_mult, sl_mult, max_bars)

    X_oos_scaled = np.clip(scaler.transform(X_oos_raw), -5.0, 5.0)
    oos_ds = OptunaDataset(X_oos_scaled, y_oos, seq_len=10)
    oos_loader = DataLoader(oos_ds, batch_size=512, shuffle=False)

    ckpt = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    oos_probs = []
    with torch.no_grad():
        for bx, _ in oos_loader:
            bx = bx.to(DEVICE)
            _, probs, _ = model(bx, apply_hard_gate=False)
            oos_probs.append(probs.cpu().numpy())

    oos_probs = np.vstack(oos_probs)
    n_samples = len(oos_probs)
    y_true = y_oos[9 : 9 + n_samples]

    p_long = oos_probs[:, 1]
    p_short = oos_probs[:, 2]

    pred_long = p_long >= decision_threshold
    pred_short = p_short >= decision_threshold

    conflicts = pred_long & pred_short
    if conflicts.any():
        pred_long[conflicts] = p_long[conflicts] > p_short[conflicts]
        pred_short[conflicts] = p_short[conflicts] >= p_long[conflicts]

    n_trades = int((pred_long | pred_short).sum())
    n_long = int(pred_long.sum())
    n_short = int(pred_short.sum())

    long_wins = ((pred_long) & (y_true == 1)).sum()
    long_losses = ((pred_long) & (y_true == 2)).sum()
    short_wins = ((pred_short) & (y_true == 2)).sum()
    short_losses = ((pred_short) & (y_true == 1)).sum()

    total_wins = int(long_wins + short_wins)
    total_losses = int(long_losses + short_losses)
    total_active_decisions = total_wins + total_losses

    winrate = (total_wins / total_active_decisions * 100.0) if total_active_decisions > 0 else 0.0

    gross_profit = total_wins * pt_mult
    gross_loss = total_losses * sl_mult
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)
    net_pnl_atr = gross_profit - gross_loss

    print(f"  Kötések összesen: {n_trades:,} (Long: {n_long:,}, Short: {n_short:,})")
    print(f"  Nyertes: {total_wins:,} | Vesztes: {total_losses:,} | Win Rate: {winrate:.1f}%")
    print(f"  Gross Profit: {gross_profit:.1f} ATR | Gross Loss: {gross_loss:.1f} ATR")
    print(f"  ⭐ OOS PROFIT FACTOR: {profit_factor:.2f}x | NET PnL: {net_pnl_atr:+.1f} ATR")

    return {
        "tf": tf,
        "instrument": inst,
        "model_path": str(model_path),
        "scaler_path": str(scaler_path),
        "val_auc": float(best_val_auc),
        "profit_factor": float(profit_factor),
        "winrate": float(winrate),
        "trades": int(n_trades),
        "wins": int(total_wins),
        "losses": int(total_losses),
        "net_pnl_atr": float(net_pnl_atr),
        "pt_mult": pt_mult,
        "sl_mult": sl_mult,
        "max_bars": max_bars,
        "decision_threshold": decision_threshold,
        "num_features": len(selected_features),
        "features": selected_features
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Optuna Best TRA-TCN Tréning")
    parser.add_argument("--instrument", type=str, default="XAUUSD", choices=["XAUUSD", "BTCUSD"])
    parser.add_argument("--tf", nargs="+", default=["3m", "5m", "15m"], help="Idősíkok")
    parser.add_argument("--epochs", type=int, default=10, help="Epoch szám")
    parser.add_argument("--optuna_json", type=str, default=None, help="Optuna eredmény json elérési útja")
    args = parser.parse_args()

    inst = args.instrument.upper()
    if args.optuna_json:
        optuna_file = Path(args.optuna_json)
    else:
        all_tfs_path = STATE_DIR / f"best_optuna_rag_tcn_{inst}_all_tfs.json"
        if all_tfs_path.exists():
            optuna_file = all_tfs_path
        else:
            optuna_file = STATE_DIR / f"best_optuna_rag_tcn_{inst}_3m_5m_15m.json"

    if not optuna_file.exists():
        raise FileNotFoundError(f"Nem található az Optuna eredményfájl: {optuna_file}")

    with open(optuna_file, "r") as f:
        optuna_data = json.load(f)

    best_per_tf = optuna_data.get("best_per_tf", {})
    results = {}

    for tf in args.tf:
        if tf not in best_per_tf:
            print(f"⚠️ Nincs Optuna eredmény erre az idősíkra: {tf}, kihagyva.")
            continue

        res = train_single_timeframe(
            instrument=inst,
            tf=tf,
            best_info=best_per_tf[tf],
            epochs=args.epochs
        )
        results[tf] = res

    out_file = STATE_DIR / f"trained_optuna_best_results_{inst}_3m_5m_15m.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 90)
    print(f"🎉 Minden kért idősík ({', '.join(args.tf)}) betanítva és verifikálva!")
    print(f"Eredmények mentve: {out_file}")
    print("=" * 90)


if __name__ == "__main__":
    main()
