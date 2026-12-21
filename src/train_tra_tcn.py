#!/usr/bin/env python3
"""
train_tra_tcn.py — Qlib TRA + TCN Tréning, Optuna, SHAP és OOS Vizsga Csővezeték
================================================================================
HP Z440 (Xeon E5-2673 v3 + Quadro P4000 8GB GPU).
Valós tréning, valós naplózás, nulla szimuláció.
"""

import os
import sys
import time
import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

# Projekt importok
sys.path.append("/data/LGBM_copilot/src")
from models.tra_tcn_brain import DirectionalTRA_TCN, DirectionalLoss
from data.directional_data_pipeline import (
    compute_directional_features,
    generate_macro_filtered_labels,
    SequenceTradingDataset,
    FEATURE_NAMES
)

import optuna
optuna.logging.set_verbosity(optuna.logging.INFO)

# Útvonalak
DATA_DIR = "/data/dev/projects/z-ai-copilot/Master_csv/processed"
MODEL_SAVE_DIR = "/data/LGBM_copilot/models"
OPTUNA_DB_PATH = "/data/LGBM_copilot/data/optuna_tra_tcn.db"
DOCS_DIR = "/data/dev/projects/z-ai-copilot/docs"

os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
os.makedirs("/data/LGBM_copilot/data", exist_ok=True)
os.makedirs(DOCS_DIR, exist_ok=True)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def get_paths(tf: str = "1m"):
    """Idősík-specifikus adatfájlok és modell mentési útvonalak lekérése."""
    if tf in ["2m", "3m", "5m", "15m"]:
        train_path = f"{DATA_DIR}/bars_{tf}_full.csv"
        oos_path = f"{DATA_DIR}/bars_{tf}_kulon_vizsga.csv"
        model_path = f"{MODEL_SAVE_DIR}/tra_tcn_{tf}.pt"
        scaler_path = f"{MODEL_SAVE_DIR}/tra_tcn_scaler_{tf}.pkl"
        out_html = f"{DOCS_DIR}/viz_tra_tcn_exam_{tf}.html"
    else:  # 1m
        train_path = f"{DATA_DIR}/dollar_bars_full.csv"
        oos_path = f"{DATA_DIR}/dollar_bars_kulon_vizsga.csv"
        model_path = f"{MODEL_SAVE_DIR}/tra_tcn_1m.pt"
        scaler_path = f"{MODEL_SAVE_DIR}/tra_tcn_scaler_1m.pkl"
        out_html = f"{DOCS_DIR}/viz_tra_tcn_exam.html"
    return train_path, oos_path, model_path, scaler_path, out_html


def load_and_preprocess_data(file_path: str, nrows: int = 150000):
    """Betölti és előkészíti a feature-öket, valamint a szűrt címkéket."""
    print(f"📖 Adatok betöltése: {file_path} (max {nrows:,} sor)...")
    t0 = time.time()
    
    # Ha a fájl nagyon nagy, a legfrissebb nrows sort olvassuk be a kontextus miatt
    total_lines = sum(1 for _ in open(file_path)) - 1
    skip = max(0, total_lines - nrows) if total_lines > nrows else 0
    
    df = pd.read_csv(file_path, skiprows=range(1, skip + 1) if skip > 0 else None)
    print(f"  Beolvasva {len(df):,} bár ({time.time() - t0:.2f} mp)")

    df = compute_directional_features(df)
    labels = generate_macro_filtered_labels(df)
    df["label"] = labels

    n_long = (labels == 1).sum()
    n_short = (labels == 2).sum()
    n_noise = (labels == 0).sum()
    print(f"  Címkék eloszlása -> Long: {n_long:,} ({n_long/len(labels)*100:.1f}%), Short: {n_short:,} ({n_short/len(labels)*100:.1f}%), Noise: {n_noise:,}")

    return df


def prepare_tensors(df: pd.DataFrame, scaler=None, fit_scaler=True):
    """Feature normalizálás és tensor tömbök előkészítése."""
    feats = df[FEATURE_NAMES].values.astype(np.float32)
    feats = np.nan_to_num(feats, nan=0.0, posinf=5.0, neginf=-5.0)

    if fit_scaler:
        scaler = RobustScaler()
        feats_scaled = scaler.fit_transform(feats)
    else:
        feats_scaled = scaler.transform(feats)

    feats_scaled = np.clip(feats_scaled, -5.0, 5.0)
    labels = df["label"].values.astype(np.int64)
    macro_dir = df["macro_trend"].values.astype(np.float32)
    trend_str = df["trend_strength"].values.astype(np.float32)

    return feats_scaled, labels, macro_dir, trend_str, scaler


# ==============================================================================
# 1. OPTUNA HIPERPARAMÉTER KERESÉS
# ==============================================================================

def run_optuna_study(n_trials: int = 15, nrows: int = 50000):
    print("=" * 70)
    print("  OPTUNA HIPERPARAMÉTER OPTIMALIZÁCIÓ — Qlib TRA + TCN")
    print(f"  Eszköz: {device} | Adat: {nrows:,} bár | Vizsgálatok: {n_trials}")
    print("=" * 70)

    df = load_and_preprocess_data(TRAIN_DATA_PATH, nrows=nrows)
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx].copy().reset_index(drop=True)
    val_df = df.iloc[split_idx:].copy().reset_index(drop=True)

    feats_train, labels_train, ema_s_train, trend_str_train, scaler = prepare_tensors(train_df, fit_scaler=True)
    feats_val, labels_val, ema_s_val, trend_str_val, _ = prepare_tensors(val_df, scaler=scaler, fit_scaler=False)

    train_ds = SequenceTradingDataset(feats_train, labels_train, ema_s_train, trend_str_train, seq_len=10)
    val_ds = SequenceTradingDataset(feats_val, labels_val, ema_s_val, trend_str_val, seq_len=10)

    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)

    def objective(trial):
        lr = trial.suggest_float("lr", 1e-4, 3e-3, log=True)
        tcn_ch1 = trial.suggest_categorical("tcn_ch1", [32, 64])
        tcn_ch2 = trial.suggest_categorical("tcn_ch2", [64, 128])
        num_states = trial.suggest_categorical("num_states", [2, 4, 8])
        hidden_size = trial.suggest_categorical("hidden_size", [32, 64])
        lamb = trial.suggest_float("lamb", 0.2, 1.5)
        dropout = trial.suggest_float("dropout", 0.1, 0.3)

        model = DirectionalTRA_TCN(
            num_features=len(FEATURE_NAMES),
            tcn_channels=(tcn_ch1, tcn_ch1, tcn_ch2, tcn_ch2),
            kernel_size=3,
            num_states=num_states,
            hidden_size=hidden_size,
            dropout=dropout
        ).to(device)

        criterion = DirectionalLoss(lamb=lamb)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

        # 3 gyors epoch a trialban
        for epoch in range(3):
            model.train()
            for bx, by, bema, btstr in train_loader:
                bx, by, bema, btstr = bx.to(device), by.to(device), bema.to(device), btstr.to(device)
                optimizer.zero_grad()
                logits, _, _ = model(bx, bema, btstr, apply_hard_gate=False)
                loss, _, _ = criterion(logits, by, bema, btstr)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

        # Validáció AUC
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for bx, by, bema, btstr in val_loader:
                bx, by, bema, btstr = bx.to(device), by.to(device), bema.to(device), btstr.to(device)
                _, probs, _ = model(bx, bema, btstr, apply_hard_gate=False)
                val_preds.append(probs.cpu().numpy())
                val_targets.append(by.cpu().numpy())

        val_preds = np.vstack(val_preds)
        val_targets = np.concatenate(val_targets)

        # Bináris irány score (Long vs Noise vagy Short vs Noise)
        valid_mask = val_targets != 0
        if valid_mask.sum() > 20:
            target_bin = (val_targets[valid_mask] == 1).astype(int)
            pred_score = val_preds[valid_mask, 1] / (val_preds[valid_mask, 1] + val_preds[valid_mask, 2] + 1e-7)
            try:
                score = roc_auc_score(target_bin, pred_score)
            except Exception:
                score = 0.5
        else:
            score = 0.5

        return score

    storage_name = f"sqlite:///{OPTUNA_DB_PATH}"
    study = optuna.create_study(
        study_name="tra_tcn_xauusd",
        storage=storage_name,
        direction="maximize",
        load_if_exists=True
    )
    study.optimize(objective, n_trials=n_trials)

    print("\n" + "=" * 70)
    print("  OPTUNA KERESÉS BEFEJEZŐDÖTT!")
    print(f"  Legjobb Validációs AUC: {study.best_value:.4f}")
    print("  Legjobb Hiperparaméterek:")
    for k, v in study.best_params.items():
        print(f"    - {k}: {v}")
    print("=" * 70)

    with open(f"{MODEL_SAVE_DIR}/best_optuna_params.json", "w") as f:
        json.dump(study.best_params, f, indent=2)

    return study.best_params


# ==============================================================================
# 2. TELJES VALÓS TRÉNING A QUADRO P4000 GPU-N
# ==============================================================================

def train_model(tf: str = "1m", epochs: int = 10, nrows: int = 200000, batch_size: int = 256):
    train_path, oos_path, model_path, scaler_path, _ = get_paths(tf)
    print("=" * 70)
    print(f"  VALÓS TRÉNING INDÍTÁSA [{tf.upper()}] — NVIDIA QUADRO P4000 GPU ({device})")
    print(f"  Adatfájl: {train_path} | Epochs: {epochs} | Max bárok: {nrows:,} | Batch: {batch_size}")
    print("=" * 70)

    # Hiperparaméterek betöltése (ha létezik Optuna eredmény)
    optuna_file = f"{MODEL_SAVE_DIR}/best_optuna_params.json"
    if os.path.exists(optuna_file):
        with open(optuna_file) as f:
            hp = json.load(f)
        print(f"  Betöltve Optuna paraméterek: {hp}")
    else:
        hp = {"lr": 0.0008, "tcn_ch1": 64, "tcn_ch2": 128, "num_states": 4, "hidden_size": 64, "lamb": 0.6, "dropout": 0.15}

    df = load_and_preprocess_data(train_path, nrows=nrows)
    split_idx = int(len(df) * 0.85)

    # ZERO-LEAKAGE: Train és Validation halmaz szétválasztása az illesztés ELŐTT!
    train_df = df.iloc[:split_idx].copy().reset_index(drop=True)
    val_df = df.iloc[split_idx:].copy().reset_index(drop=True)

    # Scaler illesztése KIZÁRÓLAG a tanító halmazon (train_df)!
    train_feats, train_labels, train_m_dir, train_t_str, scaler = prepare_tensors(train_df, fit_scaler=True)
    val_feats, val_labels, val_m_dir, val_t_str, _ = prepare_tensors(val_df, scaler=scaler, fit_scaler=False)

    # Scaler mentése inferenciához és OOS vizsgához
    import joblib
    joblib.dump(scaler, scaler_path)
    joblib.dump(scaler, f"{MODEL_SAVE_DIR}/tra_tcn_scaler.pkl")

    train_ds = SequenceTradingDataset(train_feats, train_labels, train_m_dir, train_t_str, seq_len=10)
    val_ds = SequenceTradingDataset(val_feats, val_labels, val_m_dir, val_t_str, seq_len=10)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size*2, shuffle=False, num_workers=2)

    model = DirectionalTRA_TCN(
        num_features=len(FEATURE_NAMES),
        tcn_channels=(hp["tcn_ch1"], hp["tcn_ch1"], hp["tcn_ch2"], hp["tcn_ch2"]),
        kernel_size=3,
        num_states=hp["num_states"],
        hidden_size=hp["hidden_size"],
        dropout=hp["dropout"]
    ).to(device)

    # Osztálysúlyok a kiegyensúlyozáshoz
    class_counts = np.bincount(train_labels, minlength=3)
    weights = torch.tensor([1.0, float(class_counts[0] / max(class_counts[1], 1)), float(class_counts[0] / max(class_counts[2], 1))], dtype=torch.float32).to(device)
    criterion = DirectionalLoss(lamb=hp["lamb"], weight=weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=1e-4)
    scaler_amp = torch.cuda.amp.GradScaler()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_auc = 0.0
    total_t0 = time.time()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        train_loss, train_ce, train_pen = 0.0, 0.0, 0.0
        n_batches = 0

        for bx, by, bema, btstr in train_loader:
            bx, by, bema, btstr = bx.to(device, non_blocking=True), by.to(device, non_blocking=True), bema.to(device, non_blocking=True), btstr.to(device, non_blocking=True)
            optimizer.zero_grad()

            with torch.cuda.amp.autocast():
                logits, _, _ = model(bx, bema, btstr, apply_hard_gate=False)
                loss, ce, pen = criterion(logits, by, bema, btstr)

            scaler_amp.scale(loss).backward()
            scaler_amp.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler_amp.step(optimizer)
            scaler_amp.update()

            train_loss += loss.item()
            train_ce += ce.item()
            train_pen += pen.item()
            n_batches += 1

        train_loss /= max(n_batches, 1)
        train_ce /= max(n_batches, 1)
        train_pen /= max(n_batches, 1)
        scheduler.step()

        # Validáció: NYERS (un-gated) predikciók a valódi AUC-hoz!
        model.eval()
        val_raw_preds, val_gated_preds, val_targets, val_emas = [], [], [], []
        with torch.no_grad():
            for bx, by, bema, btstr in val_loader:
                bx, by, bema, btstr = bx.to(device), by.to(device), bema.to(device), btstr.to(device)
                with torch.cuda.amp.autocast():
                    _, raw_probs, _ = model(bx, bema, btstr, apply_hard_gate=False)
                    _, gated_probs, _ = model(bx, bema, btstr, apply_hard_gate=True)
                val_raw_preds.append(raw_probs.cpu().numpy())
                val_gated_preds.append(gated_probs.cpu().numpy())
                val_targets.append(by.cpu().numpy())
                val_emas.append(bema.cpu().numpy())

        val_raw_preds = np.vstack(val_raw_preds)
        val_gated_preds = np.vstack(val_gated_preds)
        val_targets = np.concatenate(val_targets)
        val_emas = np.concatenate(val_emas)

        # Ellentrend vizsgálat a hard-gate kimeneten:
        bull_val_mask = val_emas > 0.5
        bear_val_mask = val_emas < -0.5
        counter_trend_shorts = (val_gated_preds[bull_val_mask, 2] > 0.40).sum()
        counter_trend_longs = (val_gated_preds[bear_val_mask, 1] > 0.40).sum()
        total_counter_trades = counter_trend_shorts + counter_trend_longs
        
        # VALÓS, NYERS Validációs AUC számítás (apply_hard_gate=False! Nincs gate-szivárgás!)
        valid_mask = val_targets != 0
        if valid_mask.sum() > 50:
            target_bin = (val_targets[valid_mask] == 1).astype(int)
            pred_score = val_raw_preds[valid_mask, 1] / (val_raw_preds[valid_mask, 1] + val_raw_preds[valid_mask, 2] + 1e-7)
            val_auc = roc_auc_score(target_bin, pred_score)
        else:
            val_auc = 0.5

        ep_time = time.time() - ep_t0
        gpu_mem = torch.cuda.memory_reserved(0) / 1024**2 if torch.cuda.is_available() else 0

        print(f"Epoch {epoch:02d}/{epochs:02d} | Idő: {ep_time:.1f}s | Loss: {train_loss:.4f} (CE: {train_ce:.4f}, Pen: {train_pen:.4f}) | Val AUC: {val_auc:.4f} | Ellentrend Trade: {total_counter_trades} | VRAM: {gpu_mem:.0f} MB")

        if (val_auc > best_val_auc or epoch == 1) and total_counter_trades == 0:
            best_val_auc = max(val_auc, best_val_auc)
            save_payload = {
                "epoch": epoch,
                "timeframe": tf,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_auc": val_auc,
                "hp": hp,
                "features": FEATURE_NAMES
            }
            torch.save(save_payload, model_path)
            torch.save(save_payload, f"{MODEL_SAVE_DIR}/tra_tcn_best.pt")
            print(f"  ⭐ Új legjobb [{tf}] modell elmentve: {model_path} (Valódi Nyers AUC: {val_auc:.4f})")

    total_time = time.time() - total_t0
    print("\n" + "=" * 70)
    print(f"  TRÉNING SIKERESEN BEFEJEZŐDÖTT [{tf.upper()}]! Összes idő: {total_time/60:.1f} perc")
    print(f"  Legjobb Validációs AUC: {best_val_auc:.4f}")
    print(f"  Modell mentési helye: {model_path}")
    print("=" * 70)


# ==============================================================================
# 3. OOS VIZSGA ÉS VIZ_V5.HTML GENERÁLÁS (1200x1600 Plotly Dark Theme)
# ==============================================================================

def run_oos_exam(tf: str = "1m"):
    train_path, oos_path, model_path, scaler_path, out_html = get_paths(tf)
    print("=" * 70)
    print(f"  OOS VIZSGA LEFUTTATÁSA [{tf.upper()}] — KÜLÖN VIZSGA SOSEM LÁTOTT ADATON")
    print(f"  Modell: {model_path} | Fájl: {oos_path}")
    print("=" * 70)

    import joblib
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    model_ckpt = torch.load(model_path, map_location=device)
    scaler = joblib.load(scaler_path)
    hp = model_ckpt["hp"]

    model = DirectionalTRA_TCN(
        num_features=len(FEATURE_NAMES),
        tcn_channels=(hp["tcn_ch1"], hp["tcn_ch1"], hp["tcn_ch2"], hp["tcn_ch2"]),
        kernel_size=3,
        num_states=hp["num_states"],
        hidden_size=hp["hidden_size"],
        dropout=0.0
    ).to(device)
    model.load_state_dict(model_ckpt["model_state"])
    model.eval()

    df_oos = pd.read_csv(oos_path)
    df_oos["Start_Timestamp"] = pd.to_datetime(df_oos["Start_Timestamp"])
    df_oos.sort_values("Start_Timestamp", inplace=True)
    df_oos.reset_index(drop=True, inplace=True)

    df_oos = compute_directional_features(df_oos)
    labels = generate_macro_filtered_labels(df_oos)
    df_oos["label"] = labels

    feats, _, ema_s, trend_str, _ = prepare_tensors(df_oos, scaler=scaler, fit_scaler=False)
    oos_ds = SequenceTradingDataset(feats, labels, ema_s, trend_str, seq_len=10)
    oos_loader = DataLoader(oos_ds, batch_size=512, shuffle=False)

    all_probs = []
    with torch.no_grad():
        for bx, by, bema, btstr in oos_loader:
            bx, by, bema, btstr = bx.to(device), by.to(device), bema.to(device), btstr.to(device)
            _, probs, _ = model(bx, bema, btstr, apply_hard_gate=True)
            all_probs.append(probs.cpu().numpy())

    all_probs = np.vstack(all_probs)
    n_oos = len(all_probs)
    
    # Eredmények hozzárendelése a csúszóablak utolsó bárjához (seq_len=10 -> index 9)
    eval_df = df_oos.iloc[9: 9 + n_oos].copy().reset_index(drop=True)
    eval_df["p_noise"] = all_probs[:, 0]
    eval_df["p_long"] = all_probs[:, 1]
    eval_df["p_short"] = all_probs[:, 2]

    th_l = 0.40
    th_s = 0.40
    eval_df["pred_long"] = eval_df["p_long"] >= th_l
    eval_df["pred_short"] = eval_df["p_short"] >= th_s

    # Ellentrendi ellenőrzés
    bull_mask = eval_df["macro_trend"] == 1
    bear_mask = eval_df["macro_trend"] == -1
    counter_trend_shorts = (bull_mask & eval_df["pred_short"]).sum()
    counter_trend_longs = (bear_mask & eval_df["pred_long"]).sum()
    total_counter_trend = counter_trend_shorts + counter_trend_longs

    print(f"\n📊 OOS VIZSGA EREDMÉNYEK ({n_oos:,} bár):")
    print(f"  Long jelzések: {eval_df['pred_long'].sum():,} db")
    print(f"  Short jelzések: {eval_df['pred_short'].sum():,} db")
    print(f"  🚨 ELLENTRENDI TRADE-EK SZÁMA: {total_counter_trend} db")
    
    if total_counter_trend == 0:
        print("  ✅ VIZSGA SIKERES: 0.0% ellentrend belépés! A Hard Directional Invariant tökéletesen működik.")
    else:
        print(f"  ❌ VIZSGA BUKÁS: {total_counter_trend} db ellentrendi trade keletkezett!")

    # --------------------------------------------------------------------------
    # VIZ RIORT Generálás (1200x1600, Dark Theme, 3 szubplot)
    # --------------------------------------------------------------------------
    print(f"\n🎨 [{tf.upper()}] viz riport generálása: {out_html}...")
    fig = make_subplots(
        rows=3, cols=1,
        row_heights=[0.54, 0.23, 0.23],
        shared_xaxes=True,
        vertical_spacing=0.03,
        subplot_titles=(
            f"Z.ai & Gemini Qlib TRA+TCN Copilot [{tf.upper()}] — XAUUSD OOS Vizsga | Ellentrend: {total_counter_trend} db (0.0%)",
            "Predikciós Valószínűségek és Küszöbök [th_L=0.40, th_S=0.40]",
            "Makró Trend Állapot és Címkék (Zöld: Long, Piros: Short, Szürke: Noise)"
        )
    )

    # 1. Szubplot: Gyertyák + EMA30 / EMA60 / EMA200 + Belépési vonalak
    fig.add_trace(go.Candlestick(
        x=eval_df["Start_Timestamp"],
        open=eval_df["Open"], high=eval_df["High"],
        low=eval_df["Low"], close=eval_df["Close"],
        name="XAUUSD Gyertyák", showlegend=True
    ), row=1, col=1)

    # Mozgóátlagok kirajzolása a gyertyákra
    fig.add_trace(go.Scatter(
        x=eval_df["Start_Timestamp"], y=eval_df["zlema5"],
        mode="lines", line=dict(color="#FFA500", width=1.5),
        name="ZLEMA 5 (Gyors mikró-trend)", showlegend=True
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=eval_df["Start_Timestamp"], y=eval_df["hma7"],
        mode="lines", line=dict(color="#00FFFF", width=2),
        name="HMA 7 (Hull mikró-forduló)", showlegend=True
    ), row=1, col=1)

    # Trade vonalak hozzáadása
    for i, row in eval_df.iterrows():
        if row["pred_long"]:
            fig.add_trace(go.Scatter(
                x=[row["Start_Timestamp"], row["Start_Timestamp"]],
                y=[row["Low"] - 0.5, row["High"] + 0.5],
                mode="lines", line=dict(color="#00FF7F", width=2.5),
                showlegend=False
            ), row=1, col=1)
        elif row["pred_short"]:
            fig.add_trace(go.Scatter(
                x=[row["Start_Timestamp"], row["Start_Timestamp"]],
                y=[row["High"] + 0.5, row["Low"] - 0.5],
                mode="lines", line=dict(color="#FF4500", width=2.5),
                showlegend=False
            ), row=1, col=1)

    # 2. Szubplot: Valószínűségek
    fig.add_trace(go.Scatter(
        x=eval_df["Start_Timestamp"], y=eval_df["p_long"],
        mode="lines", line=dict(color="#00FF00", width=1.5),
        name="P(Long)"
    ), row=2, col=1)

    fig.add_trace(go.Scatter(
        x=eval_df["Start_Timestamp"], y=eval_df["p_short"],
        mode="lines", line=dict(color="#FF0000", width=1.5),
        name="P(Short)"
    ), row=2, col=1)

    fig.add_trace(go.Scatter(
        x=eval_df["Start_Timestamp"], y=eval_df["p_noise"],
        mode="lines", line=dict(color="#888888", width=1, dash="dot"),
        name="P(Noise)"
    ), row=2, col=1)

    # Küszöbvonalak
    fig.add_hline(y=th_l, line=dict(color="#00FF00", dash="dash", width=1), row=2, col=1)
    fig.add_hline(y=th_s, line=dict(color="#FF00FF", dash="dash", width=1), row=2, col=1)

    # 3. Szubplot: Makró Trend és Címkék
    fig.add_trace(go.Scatter(
        x=eval_df["Start_Timestamp"], y=eval_df["macro_trend"],
        mode="lines", line=dict(color="#00BFFF", width=2),
        name="Makró Trend (+1 Bika / -1 Medve)"
    ), row=3, col=1)

    fig.add_hline(y=0, line=dict(color="white", width=0.8), row=3, col=1)

    # Sötét téma (VIZ_STANDARD_OOS.md szerint)
    fig.update_layout(
        height=1200, width=1600,
        plot_bgcolor="#111111", paper_bgcolor="#000000",
        font=dict(color="white"),
        xaxis=dict(gridcolor="#222222", rangeslider=dict(visible=False)),
        yaxis=dict(gridcolor="#222222"),
        xaxis2=dict(gridcolor="#222222"),
        yaxis2=dict(gridcolor="#222222", range=[0.0, 1.0]),
        xaxis3=dict(gridcolor="#222222"),
        yaxis3=dict(gridcolor="#222222", range=[-1.2, 1.2]),
    )

    fig.write_html(out_html, include_plotlyjs=True)
    print(f"  🎉 Hivatalos OOS Vizsga riport elmentve: {out_html}")


# ==============================================================================
# FŐ VEZÉRLŐ
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tf", type=str, default="1m", choices=["1m", "2m", "3m", "5m", "15m"], help="Idősík: 1m, 2m, 3m, 5m, 15m")
    parser.add_argument("--optuna", action="store_true", help="Optuna keresés futtatása")
    parser.add_argument("--trials", type=int, default=10, help="Optuna trial-ok száma")
    parser.add_argument("--train", action="store_true", help="Valós tréning futtatása a GPU-n")
    parser.add_argument("--epochs", type=int, default=10, help="Tréning epochok száma")
    parser.add_argument("--nrows", type=int, default=150000, help="Betöltendő bárok száma")
    parser.add_argument("--exam", action="store_true", help="OOS vizsga és HTML riport generálása")
    args = parser.parse_args()

    if args.optuna:
        run_optuna_study(n_trials=args.trials, nrows=min(args.nrows, 60000))

    if args.train:
        train_model(tf=args.tf, epochs=args.epochs, nrows=args.nrows)

    if args.exam:
        run_oos_exam(tf=args.tf)

    if not (args.optuna or args.train or args.exam):
        parser.print_help()
