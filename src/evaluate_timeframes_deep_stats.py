#!/usr/bin/env python3
"""
evaluate_timeframes_deep_stats.py — Részletes Kvantitatív Statisztikai Elemzés Mind az 5 Idősíkon
=============================================================================================
Kiszámítja:
1. Valós Kereskedési Winrate (Long, Short és Kombinált)
2. Triple Barrier kimenetelek (Nyertes tradek, Vesztes tradek, Időstop / Semleges)
3. Profit Factor és Várható Nyereség (Expectancy per Trade)
4. 3-osztályos Pontosság (Accuracy) és Multi-Class ROC-AUC
5. Recall (Piaci lehetőségek lefedettsége) és Precision
6. Összehasonlítás: Tiszta Neurális Hálózat (apply_hard_gate=False) vs. Hard-Gate (apply_hard_gate=True)
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, precision_score, recall_score
import joblib

sys.path.append("/data/LGBM_copilot/src")
from models.tra_tcn_brain import DirectionalTRA_TCN
from data.directional_data_pipeline import (
    compute_directional_features,
    generate_macro_filtered_labels,
    SequenceTradingDataset,
    FEATURE_NAMES
)

DATA_DIR = "/data/dev/projects/z-ai-copilot/Master_csv/processed"
MODEL_DIR = "/data/LGBM_copilot/models"
TIMEFRAMES = ["1m", "2m", "3m", "5m", "15m"]

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def get_oos_file(tf: str):
    if tf == "1m":
        return f"{DATA_DIR}/dollar_bars_kulon_vizsga.csv"
    else:
        return f"{DATA_DIR}/bars_{tf}_kulon_vizsga.csv"


def evaluate_single_timeframe(tf: str, threshold: float = 0.35):
    oos_file = get_oos_file(tf)
    model_path = f"{MODEL_DIR}/tra_tcn_{tf}.pt"
    scaler_path = f"{MODEL_DIR}/tra_tcn_scaler_{tf}.pkl"

    if not os.path.exists(oos_file) or not os.path.exists(model_path) or not os.path.exists(scaler_path):
        return {"error": f"Hiányzó fájl {tf}-hez"}

    # 1. Modell és scaler betöltése
    ckpt = torch.load(model_path, map_location=device)
    hp = ckpt["hp"]
    scaler = joblib.load(scaler_path)

    model = DirectionalTRA_TCN(
        num_features=len(FEATURE_NAMES),
        tcn_channels=(hp["tcn_ch1"], hp["tcn_ch1"], hp["tcn_ch2"], hp["tcn_ch2"]),
        kernel_size=3,
        num_states=hp["num_states"],
        hidden_size=hp["hidden_size"],
        dropout=0.0
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # 2. OOS adatok betöltése
    df_raw = pd.read_csv(oos_file)
    time_col = "Start_Timestamp" if "Start_Timestamp" in df_raw.columns else ("time" if "time" in df_raw.columns else None)
    if time_col:
        try:
            df_raw[time_col] = pd.to_datetime(df_raw[time_col], unit='s')
        except Exception:
            df_raw[time_col] = pd.to_datetime(df_raw[time_col])
        df_raw.sort_values(time_col, inplace=True)
    df_raw.reset_index(drop=True, inplace=True)

    # Oszlopnevek egységesítése
    col_map = {c: c.capitalize() for c in df_raw.columns}
    df_raw.rename(columns=col_map, inplace=True)
    if "Close" not in df_raw.columns and "close" in df_raw.columns:
        df_raw["Close"] = df_raw["close"]

    df_feats = compute_directional_features(df_raw)
    labels = generate_macro_filtered_labels(df_feats, pt_mult=1.0, sl_mult=1.0, max_bars=5)
    df_feats["label"] = labels

    feats = df_feats[FEATURE_NAMES].values.astype(np.float32)
    feats = np.nan_to_num(feats, nan=0.0, posinf=5.0, neginf=-5.0)
    feats_scaled = np.clip(scaler.transform(feats), -5.0, 5.0)

    ema_s = df_feats["macro_trend"].values.astype(np.float32)
    trend_str = df_feats["trend_strength"].values.astype(np.float32)

    seq_len = 10
    ds = SequenceTradingDataset(feats_scaled, labels, ema_s, trend_str, seq_len=seq_len)
    loader = DataLoader(ds, batch_size=512, shuffle=False)

    raw_probs_list = []
    gated_probs_list = []
    targets_list = []

    with torch.no_grad():
        for bx, by, bema, btstr in loader:
            bx, by, bema, btstr = bx.to(device), by.to(device), bema.to(device), btstr.to(device)
            # 1. Nyers predikciók
            _, probs_raw, _ = model(bx, bema, btstr, apply_hard_gate=False)
            raw_probs_list.append(probs_raw.cpu().numpy())
            # 2. Hard-gate predikciók
            _, probs_gated, _ = model(bx, bema, btstr, apply_hard_gate=True)
            gated_probs_list.append(probs_gated.cpu().numpy())
            targets_list.append(by.cpu().numpy())

    raw_probs = np.vstack(raw_probs_list)
    gated_probs = np.vstack(gated_probs_list)
    y_true = np.concatenate(targets_list)  # 0: Noise/Hold, 1: Long win, 2: Short win

    def compute_metrics(probs, name):
        # probs: [N, 3] (0: Hold, 1: Long, 2: Short)
        p_hold = probs[:, 0]
        p_long = probs[:, 1]
        p_short = probs[:, 2]

        # Jelzések képzése
        preds = np.zeros(len(probs), dtype=int)
        for i in range(len(probs)):
            if p_long[i] > p_short[i] and p_long[i] >= threshold:
                preds[i] = 1  # Long
            elif p_short[i] > p_long[i] and p_short[i] >= threshold:
                preds[i] = 2  # Short
            else:
                preds[i] = 0  # Hold

        n_total = len(y_true)
        n_long_preds = int((preds == 1).sum())
        n_short_preds = int((preds == 2).sum())
        n_hold_preds = int((preds == 0).sum())
        total_trades = n_long_preds + n_short_preds

        # Kereskedési Winrate számítás
        # Long trade nyertes, ha y_true == 1
        long_wins = int(((preds == 1) & (y_true == 1)).sum())
        long_losses = int(((preds == 1) & (y_true == 2)).sum())  # elindult lefelé
        long_flat = n_long_preds - (long_wins + long_losses)     # időstop / nincs célérintés
        long_winrate = (long_wins / max(1, (long_wins + long_losses))) * 100.0 if (long_wins + long_losses) > 0 else 0.0

        # Short trade nyertes, ha y_true == 2
        short_wins = int(((preds == 2) & (y_true == 2)).sum())
        short_losses = int(((preds == 2) & (y_true == 1)).sum()) # elindult felfelé
        short_flat = n_short_preds - (short_wins + short_losses)
        short_winrate = (short_wins / max(1, (short_wins + short_losses))) * 100.0 if (short_wins + short_losses) > 0 else 0.0

        # Kombinált kereskedési winrate (csak a lezárt nyertes vs vesztes kötésekből)
        total_wins = long_wins + short_wins
        total_losses = long_losses + short_losses
        decisive_trades = total_wins + total_losses
        combined_winrate = (total_wins / max(1, decisive_trades)) * 100.0 if decisive_trades > 0 else 0.0

        # Profit Factor (1:1 PT/SL esetén Nyertesek / Vesztesek)
        profit_factor = (total_wins / max(1, total_losses)) if total_losses > 0 else (99.0 if total_wins > 0 else 1.0)
        expectancy = ((total_wins * 1.0 - total_losses * 1.0) / max(1, decisive_trades)) if decisive_trades > 0 else 0.0

        # 3-osztályos Teljes Pontosság (Accuracy)
        acc = accuracy_score(y_true, preds) * 100.0

        # Long és Short lehetőség lefedettség (Recall)
        actual_longs = int((y_true == 1).sum())
        actual_shorts = int((y_true == 2).sum())
        actual_holds = int((y_true == 0).sum())

        long_recall = (long_wins / max(1, actual_longs)) * 100.0
        short_recall = (short_wins / max(1, actual_shorts)) * 100.0

        # AUC számítás
        try:
            # One-vs-Rest AUC
            auc_l = roc_auc_score((y_true == 1).astype(int), p_long)
            auc_s = roc_auc_score((y_true == 2).astype(int), p_short)
            auc_macro = (auc_l + auc_s) / 2.0
        except Exception:
            auc_macro = 0.50
            auc_l = 0.50
            auc_s = 0.50

        return {
            "mode": name,
            "n_total": n_total,
            "actual_longs": actual_longs,
            "actual_shorts": actual_shorts,
            "actual_holds": actual_holds,
            "long_preds": n_long_preds,
            "short_preds": n_short_preds,
            "hold_preds": n_hold_preds,
            "total_trades": total_trades,
            "long_wins": long_wins,
            "long_losses": long_losses,
            "long_winrate": long_winrate,
            "short_wins": short_wins,
            "short_losses": short_losses,
            "short_winrate": short_winrate,
            "combined_winrate": combined_winrate,
            "profit_factor": profit_factor,
            "expectancy_rr": expectancy,
            "accuracy": acc,
            "long_recall": long_recall,
            "short_recall": short_recall,
            "auc_macro": auc_macro,
            "auc_long": auc_l,
            "auc_short": auc_s
        }

    raw_stats = compute_metrics(raw_probs, "Tiszta Neurális (Hard Gate NÉLKÜL)")
    gated_stats = compute_metrics(gated_probs, "Hard Gate-tel (Korábbi Csonkított)")

    return {
        "tf": tf,
        "raw": raw_stats,
        "gated": gated_stats
    }


def main():
    print("=" * 85)
    print("  KVANTITATÍV ÉS STATISZTIKAI ELEMZÉS MIND AZ 5 IDŐSÍKRA (OOS ZÁRÓVIZSGA)")
    print("  Tesztelt halmaz: 2026.09.14 – 2026.09.18 (Teljes Out-Of-Sample adatok)")
    print("=" * 85)

    all_results = {}
    for tf in TIMEFRAMES:
        res = evaluate_single_timeframe(tf)
        all_results[tf] = res

    # 1. Tiszta Neurális Eredmények Táblázata
    print("\n" + "=" * 85)
    print("  1. TISZTA NEURÁLIS HÁLÓZAT (apply_hard_gate = False) STATISZTIKÁI")
    print("=" * 85)
    print(f"{'Idősík':<7} | {'Bárok':<6} | {'Kötések':<8} | {'Long WR':<9} | {'Short WR':<9} | {'Winrate':<9} | {'Profit Fact':<11} | {'AUC':<6} | {'Pontosság':<9}")
    print("-" * 85)
    for tf in TIMEFRAMES:
        r = all_results[tf]["raw"]
        print(f"{tf:<7} | {r['n_total']:<6} | {r['total_trades']:<8} | {r['long_winrate']:>6.1f}%  | {r['short_winrate']:>6.1f}%  | {r['combined_winrate']:>6.1f}%  | {r['profit_factor']:>9.2f}x  | {r['auc_macro']:>5.3f}| {r['accuracy']:>6.1f}%")

    # 2. Hard Gate-es Eredmények (Összehasonlítás a korábbi állapottal)
    print("\n" + "=" * 85)
    print("  2. KORÁBBI HARD-GATE-ES (apply_hard_gate = True) STATISZTIKÁI")
    print("=" * 85)
    print(f"{'Idősík':<7} | {'Bárok':<6} | {'Kötések':<8} | {'Long WR':<9} | {'Short WR':<9} | {'Winrate':<9} | {'Profit Fact':<11} | {'AUC':<6} | {'Pontosság':<9}")
    print("-" * 85)
    for tf in TIMEFRAMES:
        r = all_results[tf]["gated"]
        print(f"{tf:<7} | {r['n_total']:<6} | {r['total_trades']:<8} | {r['long_winrate']:>6.1f}%  | {r['short_winrate']:>6.1f}%  | {r['combined_winrate']:>6.1f}%  | {r['profit_factor']:>9.2f}x  | {r['auc_macro']:>5.3f}| {r['accuracy']:>6.1f}%")

    # Mentés JSON-be
    import json
    out_json = "/data/LGBM_copilot/state/tra_tcn_mtf_deep_stats.json"
    with open(out_json, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[+] Részletes statisztikák elmentve: {out_json}")


if __name__ == "__main__":
    main()
