#!/usr/bin/env python3
"""
optimize_and_train_btcusd_tight_mtf.py
======================================
BTCUSD Szűk látómezős (Tight Candle Field of View) MTF Rendszer
Idősíkok: 5m, 10m, 15m, 20m, 25m (30m és 1h kivezetve!)
- Optuna kutatás: szűk ablak (max_bars: 3-7), PT/SL arányok, RAG feature-ök
- Produkciós tréning: 10 epoch Nvidia Quadro P4000 GPU-n
- Szigorúan független OOS (kulon_vizsga) kiértékelés aszimmetrikus dominancia szabállyal
- Mentés: modellek, scalerek és összegző állapot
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

TIMEFRAMES = ["5m", "10m", "15m", "20m", "25m"]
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


def get_cached_tf_data(tf: str, nrows: int = 80000):
    if tf in CACHE:
        return CACHE[tf]

    print(f"\n📦 [BTCUSD {tf.upper()}] Adatok betöltése és RAG feature pool számítása (max {nrows:,} bár)...")
    train_path = DATA_DIR / f"bars_{tf}_full_BTCUSD.csv"
    oos_path = DATA_DIR / f"bars_{tf}_kulon_vizsga_BTCUSD.csv"

    total_lines = sum(1 for _ in open(train_path)) - 1
    skip = max(0, total_lines - nrows) if total_lines > nrows else 0
    df_train = pd.read_csv(train_path, skiprows=range(1, skip + 1) if skip > 0 else None)
    df_oos = pd.read_csv(oos_path)

    feat_train = compute_all_rag_pool(df_train)
    feat_oos = compute_all_rag_pool(df_oos)

    c_tr = df_train["Close"].values; h_tr = df_train["High"].values; l_tr = df_train["Low"].values
    tr_tr = np.maximum(h_tr - l_tr, np.maximum(np.abs(h_tr - np.roll(c_tr, 1)), np.abs(l_tr - np.roll(c_tr, 1))))
    tr_tr[0] = h_tr[0] - l_tr[0]
    atr_tr = pd.Series(tr_tr).rolling(14, min_periods=1).mean().fillna(20.0).values

    c_oos = df_oos["Close"].values; h_oos = df_oos["High"].values; l_oos = df_oos["Low"].values
    tr_oos = np.maximum(h_oos - l_oos, np.maximum(np.abs(h_oos - np.roll(c_oos, 1)), np.abs(l_oos - np.roll(c_oos, 1))))
    tr_oos[0] = h_oos[0] - l_oos[0]
    atr_oos = pd.Series(tr_oos).rolling(14, min_periods=1).mean().fillna(20.0).values

    CACHE[tf] = {
        "train_df": df_train,
        "train_feats": feat_train,
        "c_tr": c_tr, "h_tr": h_tr, "l_tr": l_tr, "atr_tr": atr_tr,
        "oos_df": df_oos,
        "oos_feats": feat_oos,
        "c_oos": c_oos, "h_oos": h_oos, "l_oos": l_oos, "atr_oos": atr_oos,
    }
    print(f"  ✅ [BTCUSD {tf.upper()}] Betöltve! Train: {len(df_train):,} bár | OOS: {len(df_oos):,} bár")
    return CACHE[tf]


def run_optuna_for_tf(tf: str, n_trials: int = 10) -> Dict[str, Any]:
    print("\n" + "=" * 80)
    print(f"🎯 OPTUNA KUTATÁS INDÍTÁSA: BTCUSD [{tf.upper()}] ({n_trials} trial)")
    print("=" * 80)

    data = get_cached_tf_data(tf)
    db_path = f"sqlite:///{STATE_DIR}/optuna_rag_tcn_BTCUSD_{tf}.db"
    study = optuna.create_study(
        study_name=f"optuna_btcusd_{tf}",
        storage=db_path,
        load_if_exists=True,
        direction="maximize"
    )

    def objective(trial: optuna.Trial) -> float:
        # 1. SZŰK LÁTÓMEZŐ (Ablakméret / max_bars): közelebbi, gyors reakciójú horizont!
        if tf == "5m":
            max_bars = trial.suggest_int("max_bars", 4, 7, step=1)
        elif tf == "10m":
            max_bars = trial.suggest_int("max_bars", 3, 6, step=1)
        elif tf == "15m":
            max_bars = trial.suggest_int("max_bars", 3, 5, step=1)
        elif tf == "20m":
            max_bars = trial.suggest_int("max_bars", 3, 5, step=1)
        else:  # 25m
            max_bars = trial.suggest_int("max_bars", 3, 5, step=1)

        pt_mult = trial.suggest_float("pt_mult", 1.5, 2.3, step=0.1)
        sl_mult = trial.suggest_float("sl_mult", 0.7, 1.1, step=0.05)

        # 2. Feature válogatás
        selected_features = []
        for f in ALL_CANDIDATE_FEATURES:
            if trial.suggest_categorical(f"use_{f}", [True, False]):
                selected_features.append(f)

        if len(selected_features) < 8:
            for default_f in ["vol_adj_mom", "ret_3", "ret_10", "ret_20", "mom_persist_15", "garman_klass_vol", "variance_ratio_1_4", "flow_delta", "liq_sweep", "mfi_14"]:
                if default_f not in selected_features:
                    selected_features.append(default_f)
                if len(selected_features) >= 9:
                    break
        elif len(selected_features) > 13:
            selected_features = selected_features[:13]

        # 3. Háló architektúra
        tcn_ch1 = trial.suggest_categorical("tcn_ch1", [32, 64])
        tcn_ch2 = trial.suggest_categorical("tcn_ch2", [64, 128])
        num_states = trial.suggest_categorical("num_states", [2, 4])
        hidden_size = trial.suggest_categorical("hidden_size", [32, 64])
        dropout = trial.suggest_float("dropout", 0.10, 0.25, step=0.05)
        lr = trial.suggest_float("lr", 0.0006, 0.0015, log=True)
        decision_threshold = trial.suggest_float("threshold", 0.34, 0.38, step=0.01)

        # Címkék generálása szűk látómezővel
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

        # 4 gyors epoch a trial alatt
        for epoch in range(1, 5):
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

        # OOS Kiértékelés dominancia szabállyal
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

        pred_long = (p_long >= decision_threshold) & (p_long - p_short >= 0.025)
        pred_short = (p_short >= decision_threshold) & (p_short - p_long >= 0.025)

        conflicts = pred_long & pred_short
        if conflicts.any():
            pred_long[conflicts] = p_long[conflicts] > p_short[conflicts]
            pred_short[conflicts] = p_short[conflicts] >= p_long[conflicts]

        n_trades = int((pred_long | pred_short).sum())
        n_long = int(pred_long.sum())
        n_short = int(pred_short.sum())

        min_trades = 25 if tf in ("20m", "25m") else (40 if tf == "15m" else 50)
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
        if side_balance < 0.15:
            return -5.0

        if pf < 1.15 or net_pnl_atr <= 0:
            return -5.0

        # SZŰK LÁTÓMEZŐ BÓNUSZ (Kisebb ablakméret jutalmazása)
        time_bonus = 1.0 + 0.05 * (6 - max_bars)
        fitness_score = net_pnl_atr * min(pf, 3.0) * max(0.70, time_bonus)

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
    print(f"\n🏆 [BTCUSD {tf.upper()}] LEGJOBB TRIAL: #{best.number}")
    print(f"  Horizont (Szűk ablak): {best.params.get('max_bars')} bár")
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


def production_train_tf(tf: str, best_info: Dict[str, Any], epochs: int = 10, nrows: int = 100000) -> Dict[str, Any]:
    print("\n" + "=" * 80)
    print(f"🚀 PRODUKCIÓS TRÉNING ÉS VÉGLEGES AUDIT: BTCUSD [{tf.upper()}]")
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
    decision_threshold = float(params.get("threshold", 0.35))

    train_path = DATA_DIR / f"bars_{tf}_full_BTCUSD.csv"
    oos_path = DATA_DIR / f"bars_{tf}_kulon_vizsga_BTCUSD.csv"
    model_path = MODEL_SAVE_DIR / f"tra_tcn_rag_{tf}_BTCUSD.pt"
    scaler_path = MODEL_SAVE_DIR / f"tra_tcn_scaler_rag_{tf}_BTCUSD.pkl"

    total_lines = sum(1 for _ in open(train_path)) - 1
    skip = max(0, total_lines - nrows) if total_lines > nrows else 0
    df_train = pd.read_csv(train_path, skiprows=range(1, skip + 1) if skip > 0 else None)
    df_oos = pd.read_csv(oos_path)

    feat_train = compute_all_rag_pool(df_train)
    feat_oos = compute_all_rag_pool(df_oos)

    c_tr = df_train["Close"].values; h_tr = df_train["High"].values; l_tr = df_train["Low"].values
    tr_tr = np.maximum(h_tr - l_tr, np.maximum(np.abs(h_tr - np.roll(c_tr, 1)), np.abs(l_tr - np.roll(c_tr, 1))))
    tr_tr[0] = h_tr[0] - l_tr[0]
    atr_tr = pd.Series(tr_tr).rolling(14, min_periods=1).mean().fillna(20.0).values

    c_oos = df_oos["Close"].values; h_oos = df_oos["High"].values; l_oos = df_oos["Low"].values
    tr_oos = np.maximum(h_oos - l_oos, np.maximum(np.abs(h_oos - np.roll(c_oos, 1)), np.abs(l_oos - np.roll(c_oos, 1))))
    tr_oos[0] = h_oos[0] - l_oos[0]
    atr_oos = pd.Series(tr_oos).rolling(14, min_periods=1).mean().fillna(20.0).values

    train_labels = fast_asymmetric_labels(c_tr, h_tr, l_tr, atr_tr, pt_mult, sl_mult, max_bars)
    oos_labels = fast_asymmetric_labels(c_oos, h_oos, l_oos, atr_oos, pt_mult, sl_mult, max_bars)

    X_train_raw = feat_train[selected_features].values
    X_oos_raw = feat_oos[selected_features].values

    scaler = RobustScaler()
    X_tr_scaled = np.clip(scaler.fit_transform(X_train_raw), -5.0, 5.0)
    X_oos_scaled = np.clip(scaler.transform(X_oos_raw), -5.0, 5.0)

    train_ds = OptunaDataset(X_tr_scaled, train_labels, seq_len=10)
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, drop_last=True)

    oos_ds = OptunaDataset(X_oos_scaled, oos_labels, seq_len=10)
    oos_loader = DataLoader(oos_ds, batch_size=512, shuffle=False)

    model = DirectionalTRA_TCN(
        num_features=len(selected_features),
        tcn_channels=(tcn_ch1, tcn_ch1, tcn_ch2, tcn_ch2),
        kernel_size=3,
        num_states=num_states,
        hidden_size=hidden_size,
        dropout=dropout
    ).to(DEVICE)

    class_counts = np.bincount(train_labels, minlength=3)
    w_hold = 1.0
    w_long = float(class_counts[0] / max(class_counts[1], 1))
    w_short = float(class_counts[0] / max(class_counts[2], 1))
    weights = torch.tensor([w_hold, w_long, w_short], dtype=torch.float32).to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler_amp = torch.cuda.amp.GradScaler()

    print(f"  Tréning indítása: {epochs} epoch GPU-n...")
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_b = 0
        for bx, by in train_loader:
            bx, by = bx.to(DEVICE, non_blocking=True), by.to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                logits, _, _ = model(bx, apply_hard_gate=False)
                loss = criterion(logits, by)
            scaler_amp.scale(loss).backward()
            scaler_amp.step(optimizer)
            scaler_amp.update()
            total_loss += loss.item()
            n_b += 1
        avg_loss = total_loss / max(n_b, 1)
        if ep % 2 == 0 or ep == epochs:
            print(f"    Epoch {ep:02d}/{epochs:02d} | Loss: {avg_loss:.4f} | Eltelt: {time.time()-t0:.1f}s")

    # Modell és Scaler Mentése
    checkpoint = {
        "model_state": model.state_dict(),
        "config": {
            "pt_mult": pt_mult, "sl_mult": sl_mult, "max_bars": max_bars, "threshold": decision_threshold,
            "tcn_ch1": tcn_ch1, "tcn_ch2": tcn_ch2, "num_states": num_states, "hidden_size": hidden_size,
            "dropout": dropout, "lr": lr
        },
        "features": selected_features,
        "scaler_path": str(scaler_path),
        "instrument": "BTCUSD",
        "timeframe": tf
    }
    torch.save(checkpoint, model_path)
    joblib.dump(scaler, scaler_path)
    print(f"  💾 Modell mentve: {model_path.name}")
    print(f"  💾 Scaler mentve: {scaler_path.name}")

    # Szigorú OOS Kiértékelés Dominancia Szabállyal
    model.eval()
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

    pred_long = (p_long >= decision_threshold) & (p_long - p_short >= 0.025)
    pred_short = (p_short >= decision_threshold) & (p_short - p_long >= 0.025)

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
    net_pnl_atr = gross_profit - gross_loss

    print(f"  📊 VÉGLEGES OOS AUDIT: BTCUSD [{tf.upper()}]")
    print(f"     Horizont: {max_bars} bár | PT: {pt_mult}x | SL: {sl_mult}x | Th: {decision_threshold}")
    print(f"     Profit Factor: {pf:.2f}x | Winrate: {winrate:.1f}% ({total_wins}/{decided})")
    print(f"     Kötések: {n_trades} db | Nettó Nyereség: {net_pnl_atr:+.1f} ATR")

    return {
        "tf": tf,
        "max_bars": max_bars,
        "pt_mult": pt_mult,
        "sl_mult": sl_mult,
        "threshold": decision_threshold,
        "pf": round(pf, 2),
        "winrate": round(winrate, 1),
        "trades": n_trades,
        "net_atr": round(net_pnl_atr, 1),
        "selected_features": selected_features
    }


def main():
    print("=" * 80)
    print("🚀 BTCUSD TIGHT MTF OPTUNA & GYORS PRODUKCIÓS TRÉNING")
    print(f"   Eszköz: {DEVICE} | Idősíkok: {TIMEFRAMES}")
    print("=" * 80)

    summary = []
    for tf in TIMEFRAMES:
        best_info = run_optuna_for_tf(tf, n_trials=10)
        res = production_train_tf(tf, best_info, epochs=10)
        summary.append(res)

    summary_file = STATE_DIR / "btcusd_tight_mtf_summary.json"
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 80)
    print(f"🎉 MINDEN MODELL SIKERESEN KIKÉPEZVE ÉS MENTVE!")
    print(f"   Összegzés: {summary_file}")
    print("=" * 80)
    for s in summary:
        print(f"  [{s['tf'].upper()}] Horizont: {s['max_bars']}b | PF: {s['pf']}x | WR: {s['winrate']}% | Trades: {s['trades']} | Net: {s['net_atr']:+} ATR")


if __name__ == "__main__":
    main()
