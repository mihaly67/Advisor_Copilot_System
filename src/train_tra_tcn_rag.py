#!/usr/bin/env python3
"""
train_tra_tcn_rag.py — RAG Strukturális Feature-ök & Aszimmetrikus Címkézés Tréning & OOS Audit
================================================================================================
Főbb beállítások:
1. Célváltozó: Aszimmetrikus Triple Barrier (PT = 1.5x ATR, SL = 1.0x ATR, Horizont = 15 bár)
2. Bemenet: 18 RAG Feature (Laguerre RSI, CUSUM, Flow Delta, Garman-Klass, Variancia-arány, FVG, POC)
3. Zéró-Gate & Zéró-Büntetés: lamb = 0.0, apply_hard_gate = False
4. Szigorú OOS vizsga valódi kockázat/hozam aránnyal és Profit Factor számítással
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix
import joblib

sys.path.append("/data/LGBM_copilot/src")
from models.tra_tcn_brain import DirectionalTRA_TCN
from data.rag_feature_pipeline import (
    compute_rag_features,
    generate_asymmetric_labels,
    RAG_FEATURE_NAMES
)

DATA_DIR = "/data/dev/projects/z-ai-copilot/Master_csv/processed"
MODEL_SAVE_DIR = "/data/LGBM_copilot/models"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class RagSequenceDataset(Dataset):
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


def train_and_eval_rag(
    tf: str,
    instrument: str = "XAUUSD",
    max_bars: int = 15,
    pt_mult: float = 1.5,
    sl_mult: float = 1.0,
    epochs: int = 8,
    batch_size: int = 256,
    nrows: int = 150000
):
    inst = instrument.upper()
    if inst == "BTCUSD":
        if tf == "1m":
            train_path = f"{DATA_DIR}/dollar_bars_full_BTCUSD.csv"
            oos_path = f"{DATA_DIR}/dollar_bars_kulon_vizsga_BTCUSD.csv"
        else:
            train_path = f"{DATA_DIR}/bars_{tf}_full_BTCUSD.csv"
            oos_path = f"{DATA_DIR}/bars_{tf}_kulon_vizsga_BTCUSD.csv"
        model_path = f"{MODEL_SAVE_DIR}/tra_tcn_rag_{tf}_BTCUSD.pt"
        scaler_path = f"{MODEL_SAVE_DIR}/tra_tcn_scaler_rag_{tf}_BTCUSD.pkl"
    else:
        if tf == "1m":
            train_path = f"{DATA_DIR}/dollar_bars_full.csv"
            oos_path = f"{DATA_DIR}/dollar_bars_kulon_vizsga.csv"
        else:
            train_path = f"{DATA_DIR}/bars_{tf}_full.csv"
            oos_path = f"{DATA_DIR}/bars_{tf}_kulon_vizsga.csv"
        model_path = f"{MODEL_SAVE_DIR}/tra_tcn_rag_{tf}.pt"
        scaler_path = f"{MODEL_SAVE_DIR}/tra_tcn_scaler_rag_{tf}.pkl"

    print("\n" + "=" * 85)
    print(f"🚀 RAG TRA-TCN TRÉNING [{inst} - {tf.upper()}] — ASZIMMETRIKUS S/L ({pt_mult:.1f}x / {sl_mult:.1f}x), HORIZONT={max_bars} BÁR")
    print(f"Train fájl: {train_path} | OOS fájl: {oos_path}")
    print("=" * 85)

    # 1. Adatbetöltés és Feature Pipeline
    total_lines = sum(1 for _ in open(train_path)) - 1
    skip = max(0, total_lines - nrows) if total_lines > nrows else 0
    df = pd.read_csv(train_path, skiprows=range(1, skip + 1) if skip > 0 else None)
    print(f"📖 Betöltve {len(df):,} bár. Feature-ök generálása (18 RAG feature)...")

    feat_df = compute_rag_features(df)
    labels = generate_asymmetric_labels(df, pt_mult=pt_mult, sl_mult=sl_mult, max_bars=max_bars)
    feat_df["label"] = labels

    n_long = int((labels == 1).sum())
    n_short = int((labels == 2).sum())
    n_hold = int((labels == 0).sum())
    print(f"  Aszimmetrikus Címkék: Long={n_long:,} ({n_long/len(labels)*100:.1f}%), Short={n_short:,} ({n_short/len(labels)*100:.1f}%), Hold={n_hold:,} ({n_hold/len(labels)*100:.1f}%)")

    # 2. Train / Val split (85% / 15%)
    split_idx = int(len(feat_df) * 0.85)
    train_df = feat_df.iloc[:split_idx].copy().reset_index(drop=True)
    val_df = feat_df.iloc[split_idx:].copy().reset_index(drop=True)

    scaler = RobustScaler()
    train_feats = np.clip(scaler.fit_transform(train_df[RAG_FEATURE_NAMES].values), -5.0, 5.0)
    val_feats = np.clip(scaler.transform(val_df[RAG_FEATURE_NAMES].values), -5.0, 5.0)
    joblib.dump(scaler, scaler_path)

    train_ds = RagSequenceDataset(train_feats, train_df["label"].values, seq_len=10)
    val_ds = RagSequenceDataset(val_feats, val_df["label"].values, seq_len=10)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, num_workers=2)

    # 3. Modell építés (18 feature bemenet)
    model = DirectionalTRA_TCN(
        num_features=len(RAG_FEATURE_NAMES),
        tcn_channels=(64, 64, 128, 128),
        kernel_size=3,
        num_states=4,
        hidden_size=64,
        dropout=0.15
    ).to(device)

    # Kiegyensúlyozó súlyok
    class_counts = np.bincount(train_df["label"].values, minlength=3)
    w_hold = 1.0
    w_long = float(class_counts[0] / max(class_counts[1], 1))
    w_short = float(class_counts[0] / max(class_counts[2], 1))
    weights = torch.tensor([w_hold, w_long, w_short], dtype=torch.float32).to(device)

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0008, weight_decay=1e-4)
    scaler_amp = torch.cuda.amp.GradScaler()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_auc = 0.0

    print("\n⏳ Tréning folyamatban...")
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        train_loss, n_batches = 0.0, 0

        for bx, by in train_loader:
            bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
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
                bx, by = bx.to(device), by.to(device)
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
        if trade_mask.sum() > 50:
            target_bin = (all_targets[trade_mask] == 1).astype(int)
            pred_score = all_raw_probs[trade_mask, 1] / (all_raw_probs[trade_mask, 1] + all_raw_probs[trade_mask, 2] + 1e-7)
            val_auc = roc_auc_score(target_bin, pred_score)
        else:
            val_auc = 0.5

        dur = time.time() - t0
        print(f"  Epoch {epoch:02d}/{epochs:02d} ({dur:.1f}s) | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Nyers AUC: {val_auc:.4f}")

        if val_auc > best_val_auc or epoch == 1:
            best_val_auc = val_auc
            payload = {
                "epoch": epoch,
                "tf": tf,
                "model_state": model.state_dict(),
                "val_auc": val_auc,
                "val_loss": val_loss,
                "features": RAG_FEATURE_NAMES,
                "pt_mult": pt_mult,
                "sl_mult": sl_mult,
                "max_bars": max_bars
            }
            torch.save(payload, model_path)

    print(f"\n✅ Modell mentve: {model_path} (Legjobb Val AUC: {best_val_auc:.4f})")

    # 4. KÜLÖN OOS VIZSGA (SOSEM LÁTOTT ADATON, SEMMI SZÉPÍTÉS)
    print("\n" + "-" * 85)
    print(f"📊 NYERS OOS VIZSGA [{tf.upper()}] SOSEM LÁTOTT ADATON — RAG FEATURE-ÖKKEL")
    print(f"Fájl: {oos_path}")
    print("-" * 85)

    df_oos = pd.read_csv(oos_path)
    oos_feat_df = compute_rag_features(df_oos)
    oos_labels = generate_asymmetric_labels(df_oos, pt_mult=pt_mult, sl_mult=sl_mult, max_bars=max_bars)
    oos_feat_df["label"] = oos_labels

    oos_feats = np.clip(scaler.transform(oos_feat_df[RAG_FEATURE_NAMES].values), -5.0, 5.0)
    oos_ds = RagSequenceDataset(oos_feats, oos_labels, seq_len=10)
    oos_loader = DataLoader(oos_ds, batch_size=512, shuffle=False)

    ckpt = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    oos_probs = []
    with torch.no_grad():
        for bx, _ in oos_loader:
            bx = bx.to(device)
            _, probs, _ = model(bx, apply_hard_gate=False)
            oos_probs.append(probs.cpu().numpy())

    oos_probs = np.vstack(oos_probs)
    n_oos = len(oos_probs)
    eval_df = df_oos.iloc[9 : 9 + n_oos].copy().reset_index(drop=True)
    eval_df["p_hold"] = oos_probs[:, 0]
    eval_df["p_long"] = oos_probs[:, 1]
    eval_df["p_short"] = oos_probs[:, 2]

    y_true = oos_labels[9 : 9 + n_oos]

    # Globális AUC a nem-semleges bárokon
    active_mask = (y_true != 0)
    if active_mask.sum() > 20:
        bin_y = (y_true[active_mask] == 1).astype(int)
        score = eval_df["p_long"].values[active_mask] / (eval_df["p_long"].values[active_mask] + eval_df["p_short"].values[active_mask] + 1e-7)
        oos_auc = roc_auc_score(bin_y, score)
    else:
        oos_auc = 0.5

    print(f"\n🎯 Összes OOS bár: {n_oos:,}")
    print(f"🎯 Valódi piaci lehetőségek az OOS-ban: Long={int((y_true==1).sum()):,}, Short={int((y_true==2).sum()):,}, Hold/Zaj={int((y_true==0).sum()):,}")
    print(f"🎯 NYERS OOS IRÁNY AUC: {oos_auc:.4f} (0.50 = véletlen pénzfeldobás)")

    # Küszöbszint vizsgálatok (Threshold sweep: 0.35, 0.40, 0.45, 0.50, 0.55)
    print("\n📈 KÜSZÖBSZINT-VIZSGÁLAT (RR = 1.5:1, SEMMI SZÉPÍTÉS):")
    print("=" * 105)
    print(f"{'Küszöb':^8} | {'Trade db':^10} | {'Long db':^8} | {'Short db':^8} | {'Winrate (%)':^12} | {'Profit Factor':^14} | {'Várható Hoam (ATR)':^18} | {'Pontosság':^12}")
    print("-" * 105)

    stats_summary = []
    for th in [0.35, 0.40, 0.45, 0.50, 0.55]:
        pred_long = eval_df["p_long"] >= th
        pred_short = eval_df["p_short"] >= th

        conflicts = pred_long & pred_short
        if conflicts.any():
            pred_long[conflicts] = eval_df["p_long"][conflicts] > eval_df["p_short"][conflicts]
            pred_short[conflicts] = eval_df["p_short"][conflicts] >= eval_df["p_long"][conflicts]

        n_trades = int((pred_long | pred_short).sum())
        n_l = int(pred_long.sum())
        n_s = int(pred_short.sum())

        if n_trades == 0:
            print(f"{th:^8.2f} | {'0':^10} | {'0':^8} | {'0':^8} | {'N/A':^12} | {'N/A':^14} | {'N/A':^18} | {'N/A':^12}")
            continue

        wins_l = int(((pred_long) & (y_true == 1)).sum())
        loss_l = int(((pred_long) & (y_true == 2)).sum())

        wins_s = int(((pred_short) & (y_true == 2)).sum())
        loss_s = int(((pred_short) & (y_true == 1)).sum())

        total_wins = wins_l + wins_s
        total_losses = loss_l + loss_s
        decided_trades = total_wins + total_losses

        winrate = (total_wins / decided_trades * 100) if decided_trades > 0 else 0.0
        
        # Aszimmetrikus Profit Factor: Win = +1.5 ATR, Loss = -1.0 ATR
        gross_profit = total_wins * pt_mult
        gross_loss = total_losses * sl_mult
        pf = (gross_profit / max(gross_loss, 1e-5)) if gross_loss > 0 else (99.0 if gross_profit > 0 else 1.0)
        
        # Expectancy per trade in ATR
        ev = ((total_wins * pt_mult - total_losses * sl_mult) / decided_trades) if decided_trades > 0 else 0.0
        acc = (total_wins / n_trades * 100)

        print(f"{th:^8.2f} | {n_trades:^10,d} | {n_l:^8,d} | {n_s:^8,d} | {winrate:^12.1f}% | {pf:^14.2f}x | {ev:^+18.3f} ATR | {acc:^12.1f}%")
        stats_summary.append({
            "threshold": th,
            "trades": n_trades,
            "longs": n_l,
            "shorts": n_s,
            "winrate": round(winrate, 2),
            "profit_factor": round(pf, 2),
            "ev_atr": round(ev, 3),
            "accuracy": round(acc, 2)
        })

    print("=" * 105)
    return {
        "timeframe": tf,
        "n_oos": n_oos,
        "oos_auc": round(oos_auc, 4),
        "val_auc": round(best_val_auc, 4),
        "pt_mult": pt_mult,
        "sl_mult": sl_mult,
        "max_bars": max_bars,
        "thresholds": stats_summary
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="RAG TRA-TCN Tréning és OOS Audit")
    parser.add_argument("--instrument", type=str, default=os.environ.get("INSTRUMENT", "BTCUSD"), choices=["XAUUSD", "BTCUSD"])
    parser.add_argument("--tf", nargs="+", default=["1m", "2m", "3m", "5m", "15m"], help="Idősíkok (pl. 1m 2m 3m 5m 15m)")
    parser.add_argument("--epochs", type=int, default=8, help="Epoch-ok száma (default: 8)")
    parser.add_argument("--batch_size", type=int, default=256, help="Batch méret (default: 256)")
    parser.add_argument("--nrows", type=int, default=150000, help="Maximálisan beolvasandó bár (default: 150000)")
    parser.add_argument("--pt_mult", type=float, default=1.5, help="Profit target szorzó (default: 1.5)")
    parser.add_argument("--sl_mult", type=float, default=1.0, help="Stop loss szorzó (default: 1.0)")
    parser.add_argument("--max_bars", type=int, default=15, help="Horizont bárban (default: 15)")
    args = parser.parse_args()

    inst = args.instrument.upper()
    results = {}
    for tf in args.tf:
        res = train_and_eval_rag(
            tf=tf,
            instrument=inst,
            max_bars=args.max_bars,
            pt_mult=args.pt_mult,
            sl_mult=args.sl_mult,
            epochs=args.epochs,
            batch_size=args.batch_size,
            nrows=args.nrows
        )
        results[tf] = res

    suffix = f"_{inst}" if inst != "XAUUSD" else ""
    out_file = f"/data/LGBM_copilot/state/rag_tcn_asymmetric_exam_results{suffix}.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n💾 Teljes {inst} RAG aszimmetrikus jegyzőkönyv elmentve: {out_file}")
