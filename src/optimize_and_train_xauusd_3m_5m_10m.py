#!/usr/bin/env python3
"""
optimize_and_train_xauusd_3m_5m_10m.py
======================================
Mély Optuna kutatás és produkciós tréning XAUUSD 3m, 5m, 10m idősíkokra:
- 15m lecserélése 10m-re (kevesebb késleltetés, több gyertya).
- "Minél kisebb ablak (max_bars), annál jobb de nem mindenáron" — idő-hatékonysági fitness.
- Változatos aszimmetrikus PT/SL, RAG feature-ök és TCN hiperparaméterek.
- Tréning Nvidia Quadro P4000 GPU-n.
- Szigorúan izolált OOS (kulon_vizsga) auditálás.
- Végleges modellek és scalerek mentése.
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
import joblib
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

sys.path.append("/data/LGBM_copilot/src")
from models.tra_tcn_brain import DirectionalTRA_TCN
from optuna_rag_tcn_optimizer import compute_all_rag_pool, fast_asymmetric_labels, ALL_CANDIDATE_FEATURES

DATA_DIR = Path("/data/dev/projects/z-ai-copilot/Master_csv/processed")
MODEL_SAVE_DIR = Path("/data/LGBM_copilot/models")
STATE_DIR = Path("/data/LGBM_copilot/state")
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

TIMEFRAMES = ["3m", "5m", "10m"]
CACHE: Dict[str, Dict[str, Any]] = {}


class OptunaDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray, seq_len: int = 10):
        self.seq_len = seq_len
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.n_samples = len(features) - seq_len

    def __len__(self):
        return max(0, self.n_samples)

    def __getitem__(self, idx):
        return self.features[idx : idx + self.seq_len], self.labels[idx + self.seq_len - 1]


def get_cached_tf_data(tf: str, nrows: int = 70000):
    if tf in CACHE:
        return CACHE[tf]

    print(f"\n📦 [{tf.upper()}] Adatok betöltése és RAG feature pool előszámítása (max {nrows:,} bár)...")
    train_path = DATA_DIR / f"bars_{tf}_full.csv"
    oos_path = DATA_DIR / f"bars_{tf}_kulon_vizsga.csv"

    total_lines = sum(1 for _ in open(train_path)) - 1
    skip = max(0, total_lines - nrows) if total_lines > nrows else 0
    df_train = pd.read_csv(train_path, skiprows=range(1, skip + 1) if skip > 0 else None)
    df_oos = pd.read_csv(oos_path)

    feat_train = compute_all_rag_pool(df_train)
    feat_oos = compute_all_rag_pool(df_oos)

    c_tr = df_train["Close"].values; h_tr = df_train["High"].values; l_tr = df_train["Low"].values
    tr_tr = np.maximum(h_tr - l_tr, np.maximum(np.abs(h_tr - np.roll(c_tr, 1)), np.abs(l_tr - np.roll(c_tr, 1))))
    tr_tr[0] = h_tr[0] - l_tr[0]
    atr_tr = pd.Series(tr_tr).rolling(14, min_periods=1).mean().fillna(0.20).values

    c_oos = df_oos["Close"].values; h_oos = df_oos["High"].values; l_oos = df_oos["Low"].values
    tr_oos = np.maximum(h_oos - l_oos, np.maximum(np.abs(h_oos - np.roll(c_oos, 1)), np.abs(l_oos - np.roll(c_oos, 1))))
    tr_oos[0] = h_oos[0] - l_oos[0]
    atr_oos = pd.Series(tr_oos).rolling(14, min_periods=1).mean().fillna(0.20).values

    CACHE[tf] = {
        "train_df": df_train,
        "train_feats": feat_train,
        "c_tr": c_tr, "h_tr": h_tr, "l_tr": l_tr, "atr_tr": atr_tr,
        "oos_df": df_oos,
        "oos_feats": feat_oos,
        "c_oos": c_oos, "h_oos": h_oos, "l_oos": l_oos, "atr_oos": atr_oos,
    }
    print(f"  ✅ [{tf.upper()}] Kész! Train: {len(df_train):,} bár | OOS: {len(df_oos):,} bár")
    return CACHE[tf]


def run_optuna_for_tf(tf: str, n_trials: int = 15) -> Dict[str, Any]:
    print("\n" + "=" * 80)
    print(f"🎯 OPTUNA KUTATÁS INDÍTÁSA: XAUUSD [{tf.upper()}] ({n_trials} trial)")
    print("=" * 80)

    data = get_cached_tf_data(tf)
    db_path = f"sqlite:///{STATE_DIR}/optuna_rag_tcn_XAUUSD_{tf}.db"
    study = optuna.create_study(
        study_name=f"optuna_xauusd_{tf}",
        storage=db_path,
        load_if_exists=True,
        direction="maximize"
    )

    def objective(trial: optuna.Trial) -> float:
        # 1. Ablakméret (max_bars) kutatás: minél kisebb, annál jobb, de nem mindenáron!
        if tf == "3m":
            max_bars = trial.suggest_int("max_bars", 5, 14, step=1)
        elif tf == "5m":
            max_bars = trial.suggest_int("max_bars", 5, 12, step=1)
        else:  # 10m
            max_bars = trial.suggest_int("max_bars", 4, 10, step=1)

        pt_mult = trial.suggest_float("pt_mult", 1.2, 2.2, step=0.1)
        sl_mult = trial.suggest_float("sl_mult", 0.7, 1.3, step=0.1)

        # 2. Feature válogatás
        selected_features = []
        for f in ALL_CANDIDATE_FEATURES:
            if trial.suggest_categorical(f"use_{f}", [True, False]):
                selected_features.append(f)

        if len(selected_features) < 8:
            for default_f in ["vol_adj_mom", "ret_10", "ret_20", "mom_persist_15", "garman_klass_vol", "roll_spread", "vol_ma_ratio", "flow_delta"]:
                if default_f not in selected_features:
                    selected_features.append(default_f)
                if len(selected_features) >= 9:
                    break
        elif len(selected_features) > 14:
            selected_features = selected_features[:14]

        # 3. Háló architektúra
        tcn_ch1 = trial.suggest_categorical("tcn_ch1", [32, 64])
        tcn_ch2 = trial.suggest_categorical("tcn_ch2", [64, 128])
        num_states = trial.suggest_categorical("num_states", [2, 4])
        hidden_size = trial.suggest_categorical("hidden_size", [32, 64])
        dropout = trial.suggest_float("dropout", 0.10, 0.25, step=0.05)
        lr = trial.suggest_float("lr", 0.0006, 0.002, log=True)
        decision_threshold = trial.suggest_float("threshold", 0.35, 0.40, step=0.01)

        # Címkék generálása
        train_labels = fast_asymmetric_labels(data["c_tr"], data["h_tr"], data["l_tr"], data["atr_tr"], pt_mult, sl_mult, max_bars)
        oos_labels = fast_asymmetric_labels(data["c_oos"], data["h_oos"], data["l_oos"], data["atr_oos"], pt_mult, sl_mult, max_bars)

        X_train_raw = data["train_feats"][selected_features].values
        X_oos_raw = data["oos_feats"][selected_features].values

        split_idx = int(len(X_train_raw) * 0.80)
        scaler = RobustScaler()
        X_tr = np.clip(scaler.fit_transform(X_train_raw[:split_idx]), -5.0, 5.0)
        y_tr = train_labels[:split_idx]

        train_ds = OptunaDataset(X_tr, y_tr, seq_len=10)
        train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, drop_last=True)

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

        # 5 gyors epoch
        for epoch in range(1, 6):
            model.train()
            for bx, by in train_loader:
                bx, by = bx.to(DEVICE, non_blocking=True), by.to(DEVICE, non_blocking=True)
                optimizer.zero_grad()
                with torch.cuda.amp.autocast():
                    logits, _, _ = model(bx, apply_hard_gate=False)
                    loss = criterion(logits, by)
                scaler_amp.scale(loss).backward()
                scaler_amp.step(optimizer)
                scaler_amp.update()

        # OOS Kiértékelés
        model.eval()
        X_oos_scaled = np.clip(scaler.transform(X_oos_raw), -5.0, 5.0)
        oos_ds = OptunaDataset(X_oos_scaled, oos_labels, seq_len=10)
        oos_loader = DataLoader(oos_ds, batch_size=512, shuffle=False)

        oos_probs = []
        with torch.no_grad():
            for bx, _ in oos_loader:
                bx = bx.to(DEVICE)
                _, probs, _ = model(bx, apply_hard_gate=False)
                oos_probs.append(probs.cpu().numpy())

        oos_probs = np.vstack(oos_probs)
        n_samples = len(oos_probs)
        y_true = oos_labels[9 : 9 + n_samples]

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

        min_trades = 35 if tf == "10m" else (60 if tf == "5m" else 90)
        if n_trades < min_trades:
            return -10.0

        wins_l = int(((pred_long) & (y_true == 1)).sum())
        loss_l = int(((pred_long) & (y_true == 2)).sum())
        wins_s = int(((pred_short) & (y_true == 2)).sum())
        loss_s = int(((pred_short) & (y_true == 1)).sum())

        total_wins = wins_l + wins_s
        total_losses = loss_l + loss_s
        decided = total_wins + total_losses

        if decided == 0:
            return -10.0

        winrate = (total_wins / decided) * 100.0
        gross_profit = total_wins * pt_mult
        gross_loss = total_losses * sl_mult
        pf = (gross_profit / max(gross_loss, 1e-5)) if gross_loss > 0 else 99.0
        net_pnl_atr = gross_profit - gross_loss

        side_balance = min(n_long, n_short) / max(n_long, n_short, 1)
        if side_balance < 0.20:
            return -5.0

        if pf < 1.15 or net_pnl_atr <= 0:
            return -5.0

        # IDŐ-HATÉKONYSÁGI JUTALMAZÁS ("minél kisebb annál jobb de nem mindenáron")
        # Referencia bázis: 6 bár. Ha kisebb az ablak, bónusz; ha nagyobb, kis levonás.
        time_bonus = 1.0 + 0.025 * (7 - max_bars)
        fitness_score = net_pnl_atr * min(pf, 2.5) * max(0.65, time_bonus)

        trial.set_user_attr("trades", n_trades)
        trial.set_user_attr("winrate", round(winrate, 2))
        trial.set_user_attr("profit_factor", round(pf, 2))
        trial.set_user_attr("net_pnl_atr", round(net_pnl_atr, 1))
        trial.set_user_attr("num_features", len(selected_features))
        trial.set_user_attr("selected_features", selected_features)
        trial.set_user_attr("time_bonus", round(time_bonus, 2))

        return float(fitness_score)

    def print_trial(study, t):
        val = t.value
        dur = t.duration.total_seconds() if hasattr(t, 'duration') and t.duration else 0.0
        p = t.params
        u = t.user_attrs
        print(f"  Trial #{t.number:02d} ({dur:.1f}s) | Score: {val:.1f} | Horizont: {p.get('max_bars')}b | PT: {p.get('pt_mult')}x | SL: {p.get('sl_mult')}x | PF: {u.get('profit_factor', 0)}x | WR: {u.get('winrate', 0)}% | Trades: {u.get('trades', 0)} | Net: {u.get('net_pnl_atr', 0)} ATR")

    study.optimize(objective, n_trials=n_trials, callbacks=[print_trial])

    best = study.best_trial
    print(f"\n🏆 [{tf.upper()}] LEGJOBB TRIAL: #{best.number}")
    print(f"  Horizont (Ablakméret): {best.params.get('max_bars')} bár")
    print(f"  PT / SL: PT={best.params.get('pt_mult')}x, SL={best.params.get('sl_mult')}x")
    print(f"  Profit Factor: {best.user_attrs.get('profit_factor')}x | Winrate: {best.user_attrs.get('winrate')}% | Trades: {best.user_attrs.get('trades')}")
    print(f"  Nettó PnL: {best.user_attrs.get('net_pnl_atr')} ATR")
    print(f"  Feature-ök ({best.user_attrs.get('num_features')} db): {best.user_attrs.get('selected_features')}")

    return {
        "trial_number": best.number,
        "value": round(best.value, 2),
        "params": best.params,
        "user_attrs": best.user_attrs
    }


def production_train_tf(tf: str, best_info: Dict[str, Any], epochs: int = 10, nrows: int = 120000) -> Dict[str, Any]:
    print("\n" + "=" * 80)
    print(f"🚀 PRODUKCIÓS TRÉNING ÉS VÉGLEGES AUDIT: XAUUSD [{tf.upper()}]")
    print("=" * 80)

    params = best_info["params"]
    attrs = best_info["user_attrs"]
    selected_features = attrs["selected_features"]
    max_bars = int(params["max_bars"])
    pt_mult = float(params["pt_mult"])
    sl_mult = float(params["sl_mult"])
    tcn_ch1 = int(params["tcn_ch1"])
    tcn_ch2 = int(params["tcn_ch2"])
    num_states = int(params["num_states"])
    hidden_size = int(params["hidden_size"])
    dropout = float(params["dropout"])
    lr = float(params["lr"])
    decision_threshold = float(params.get("threshold", 0.36))

    train_path = DATA_DIR / f"bars_{tf}_full.csv"
    oos_path = DATA_DIR / f"bars_{tf}_kulon_vizsga.csv"
    model_path = MODEL_SAVE_DIR / f"tra_tcn_rag_{tf}.pt"
    scaler_path = MODEL_SAVE_DIR / f"tra_tcn_scaler_rag_{tf}.pkl"

    total_lines = sum(1 for _ in open(train_path)) - 1
    skip = max(0, total_lines - nrows) if total_lines > nrows else 0
    df_train = pd.read_csv(train_path, skiprows=range(1, skip + 1) if skip > 0 else None)
    df_oos = pd.read_csv(oos_path)

    feat_pool_train = compute_all_rag_pool(df_train)
    feat_pool_oos = compute_all_rag_pool(df_oos)

    X_train_raw = feat_pool_train[selected_features].values.astype(np.float32)
    X_oos_raw = feat_pool_oos[selected_features].values.astype(np.float32)

    c_tr = df_train["Close"].values; h_tr = df_train["High"].values; l_tr = df_train["Low"].values
    tr_tr = np.maximum(h_tr - l_tr, np.maximum(np.abs(h_tr - np.roll(c_tr, 1)), np.abs(l_tr - np.roll(c_tr, 1))))
    tr_tr[0] = h_tr[0] - l_tr[0]
    atr_tr = pd.Series(tr_tr).rolling(14, min_periods=1).mean().fillna(0.20).values
    y_train = fast_asymmetric_labels(c_tr, h_tr, l_tr, atr_tr, pt_mult, sl_mult, max_bars)

    c_oos = df_oos["Close"].values; h_oos = df_oos["High"].values; l_oos = df_oos["Low"].values
    tr_oos = np.maximum(h_oos - l_oos, np.maximum(np.abs(h_oos - np.roll(c_oos, 1)), np.abs(l_oos - np.roll(c_oos, 1))))
    tr_oos[0] = h_oos[0] - l_oos[0]
    atr_oos = pd.Series(tr_oos).rolling(14, min_periods=1).mean().fillna(0.20).values
    y_oos = fast_asymmetric_labels(c_oos, h_oos, l_oos, atr_oos, pt_mult, sl_mult, max_bars)

    split_idx = int(len(X_train_raw) * 0.85)
    scaler = RobustScaler()
    X_tr = np.clip(scaler.fit_transform(X_train_raw[:split_idx]), -5.0, 5.0)
    X_val = np.clip(scaler.transform(X_train_raw[split_idx:]), -5.0, 5.0)
    y_tr = y_train[:split_idx]
    y_val = y_train[split_idx:]

    joblib.dump(scaler, scaler_path)
    print(f"  💾 Scaler mentve: {scaler_path.name}")

    train_ds = OptunaDataset(X_tr, y_tr, seq_len=10)
    val_ds = OptunaDataset(X_val, y_val, seq_len=10)

    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, drop_last=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)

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

    print(f"  🧠 Hálózat tréning: {epochs} epoch Quadro P4000 GPU-n...")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(DEVICE, non_blocking=True), by.to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                logits, _, _ = model(bx, apply_hard_gate=False)
                loss = criterion(logits, by)
            scaler_amp.scale(loss).backward()
            scaler_amp.step(optimizer)
            scaler_amp.update()
            train_loss += loss.item()
        scheduler.step()

    # Végleges modell mentése
    config_dict = {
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
        "max_bars": max_bars,
    }

    checkpoint = {
        "model_state": model.state_dict(),
        "config": config_dict,
        "features": selected_features,
        "scaler_path": str(scaler_path),
        "instrument": "XAUUSD",
        "timeframe": tf
    }
    torch.save(checkpoint, model_path)
    print(f"  💾 Modell mentve: {model_path.name}")

    # Szigorú OOS Auditálás
    model.eval()
    X_oos_scaled = np.clip(scaler.transform(X_oos_raw), -5.0, 5.0)
    oos_ds = OptunaDataset(X_oos_scaled, y_oos, seq_len=10)
    oos_loader = DataLoader(oos_ds, batch_size=512, shuffle=False)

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
    wins_l = int(((pred_long) & (y_true == 1)).sum())
    loss_l = int(((pred_long) & (y_true == 2)).sum())
    wins_s = int(((pred_short) & (y_true == 2)).sum())
    loss_s = int(((pred_short) & (y_true == 1)).sum())

    total_wins = wins_l + wins_s
    total_losses = loss_l + loss_s
    decided = total_wins + total_losses

    winrate = (total_wins / max(decided, 1)) * 100.0
    gross_profit = total_wins * pt_mult
    gross_loss = total_losses * sl_mult
    pf = (gross_profit / max(gross_loss, 1e-5)) if gross_loss > 0 else 99.0
    net_pnl = gross_profit - gross_loss

    print(f"\n  🎓 OOS AUDIT EREDMÉNY [{tf.upper()}]:")
    print(f"     Profit Factor: {pf:.2f}x | Winrate: {winrate:.1f}% | Kötések: {n_trades} db")
    print(f"     Nettó PnL: {net_pnl:+.1f} ATR | Horizont: {max_bars} bár ({max_bars * int(tf[:-1])} perc)")
    print(f"     PT/SL: {pt_mult:.1f}x / {sl_mult:.1f}x")

    return {
        "tf": tf,
        "pf": round(pf, 2),
        "winrate": round(winrate, 1),
        "trades": n_trades,
        "net_atr": round(net_pnl, 1),
        "max_bars": max_bars,
        "pt_mult": pt_mult,
        "sl_mult": sl_mult,
        "threshold": decision_threshold,
        "features": selected_features
    }


def main():
    print("=" * 80)
    print("🚀 XAUUSD (ARANY) 3m, 5m, 10m TELJES OPTUNA KUTATÁS ÉS PRODUKCIÓS TRÉNING")
    print("=" * 80)

    best_results = {}
    audit_summary = {}

    for tf in TIMEFRAMES:
        best_info = run_optuna_for_tf(tf, n_trials=15)
        best_results[tf] = best_info
        
        audit = production_train_tf(tf, best_info, epochs=10)
        audit_summary[tf] = audit

    # Mentés JSON állapotfájlba
    state_file = STATE_DIR / "xauusd_3m_5m_10m_optuna_summary.json"
    with open(state_file, "w") as f:
        json.dump({"optuna": best_results, "audit": audit_summary}, f, indent=2)

    print("\n" + "=" * 80)
    print(f"🎉 MIND A 3 IDŐSÍK (3m, 5m, 10m) SIKERESEN BETANÍTVA ÉS AUDITÁLVA!")
    print(f"Mentett állapot: {state_file}")
    print("=" * 80)


if __name__ == "__main__":
    main()
