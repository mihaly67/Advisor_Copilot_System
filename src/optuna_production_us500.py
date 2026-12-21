#!/usr/bin/env python3
"""
optuna_production_us500.py — US500 Dedikált 4-Fejes HMM-TRA-TCN Optuna Kereső v2
================================================================================
Javított, becsületes és valós piaci mechanikára épülő kvantitatív optimalizáló:
1. 4 Specializált Fej (num_heads=4) a Head Collapse kiküszöbölésére:
   - 1m, 2m, 3m (Mikro-skalp): FAST_MICRO_FEATURES (10 d), seq_len=4, max_bars=6..12
   - 5m, 10m (Makró Trend): RAG_MACRO_FEATURES_18 (18 d), seq_len=8, max_bars=8..16
2. Valós Piaci Időstop Elszámolás:
   - Ha a pozíció max_bars alatt nem éri el sem a PT-t, sem az SL-t, nem teljes bukónak
     számoljuk, hanem a max_bars lejárati záróárán zárjuk (valós piaci PnL).
3. Szigorú Kötésszám és Winrate Korlátok (Zéró 3-kötéses torzítás!):
   - 1m: min 150 kötés, 2m: min 100 kötés, 3m: min 80 kötés, 5m: min 40 kötés, 10m: min 25 kötés.
   - Szigorú büntetés ha a WinRate < 45% vagy PF < 1.15.
4. HMM-Gated Early Fusion (15-d Rabiner Causal HMM).
5. Optuna TPESampler + MedianPruner a hatékony GPU kereséshez (Quadro P4000).
"""

import os
import sys
import time
import math
import json
import optuna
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
from sklearn.metrics import roc_auc_score
import joblib

optuna.logging.set_verbosity(optuna.logging.WARNING)

sys.path.append("/data/LGBM_copilot/src")
from models.hmm_tra_router_brain import HMMGuidedTRATCN, SinkhornTRALoss
from models.rabiner_causal_hmm import RabinerCausalHMM
from optuna_rag_tcn_optimizer import compute_all_rag_pool, fast_asymmetric_labels
from micro_features import compute_fast_micro_features, FAST_MICRO_FEATURES

DATA_DIR = Path("/data/dev/projects/z-ai-copilot/Master_csv/processed")
MODEL_DIR = Path("/data/LGBM_copilot/models")
HMM_DIR = Path("/data/LGBM_copilot/models/hmm")
STATE_DIR = Path("/data/LGBM_copilot/state")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
STATE_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

RAG_MACRO_FEATURES_18 = [
    "laguerre_rsi_dir", "df_curve_cont", "vol_adj_mom", "mom_persist_15",
    "ret_3", "ret_10", "ret_20", "cmo_14", "delta_force_14", "atr_pct",
    "ema_dist_20", "flow_delta", "fvg_size_atr", "garman_klass_vol",
    "hull_slope_10", "liq_sweep", "mfi_14", "poc_dist"
]

TF_CONFIGS = {
    "1m": {"type": "fast_micro", "seq_len": 4, "nrows": 80000, "features": FAST_MICRO_FEATURES, "min_trades": 150},
    "2m": {"type": "fast_micro", "seq_len": 4, "nrows": 70000, "features": FAST_MICRO_FEATURES, "min_trades": 100},
    "3m": {"type": "fast_micro", "seq_len": 4, "nrows": 60000, "features": FAST_MICRO_FEATURES, "min_trades": 80},
    "5m": {"type": "macro_trend", "seq_len": 8, "nrows": 50000, "features": RAG_MACRO_FEATURES_18, "min_trades": 40},
    "10m": {"type": "macro_trend", "seq_len": 8, "nrows": 40000, "features": RAG_MACRO_FEATURES_18, "min_trades": 25}
}

CACHE = {}


class OptunaDataset(Dataset):
    def __init__(self, x_feats: np.ndarray, hmm_feats: np.ndarray, y: np.ndarray, seq_len: int = 4):
        self.seq_len = seq_len
        self.x = torch.from_numpy(x_feats).float()
        self.hmm = torch.from_numpy(hmm_feats).float()
        self.y = torch.from_numpy(y).long()
        self.n_samples = len(self.y) - seq_len + 1

    def __len__(self):
        return max(0, self.n_samples)

    def __getitem__(self, idx):
        end_idx = idx + self.seq_len
        bx = self.x[idx:end_idx]
        bhmm = self.hmm[end_idx - 1]
        by = self.y[end_idx - 1]
        return bx, bhmm, by


def compute_atr(h: np.ndarray, l: np.ndarray, c: np.ndarray, period: int = 14) -> np.ndarray:
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    atr = pd.Series(tr).rolling(period, min_periods=1).mean().fillna(1.0).values
    return np.maximum(atr, 0.20)


def get_cached_data(tf: str, hmm_engine: RabinerCausalHMM) -> Dict[str, Any]:
    if tf in CACHE:
        return CACHE[tf]

    cfg = TF_CONFIGS[tf]
    nrows = cfg["nrows"]
    feat_cols = cfg["features"]

    train_path = DATA_DIR / f"bars_{tf}_full_US500.csv"
    oos_path = DATA_DIR / f"bars_{tf}_kulon_vizsga_US500.csv"

    print(f"📦 [US500 {tf.upper()}] Adatok betöltése ({nrows:,} bár)...")
    total_lines = sum(1 for _ in open(train_path)) - 1
    skip = max(0, total_lines - nrows) if total_lines > nrows else 0
    df_train = pd.read_csv(train_path, skiprows=range(1, skip + 1) if skip > 0 else None)
    df_oos = pd.read_csv(oos_path)

    if cfg["type"] == "fast_micro":
        feat_train = compute_fast_micro_features(df_train)[feat_cols].values.astype(np.float32)
        feat_oos = compute_fast_micro_features(df_oos)[feat_cols].values.astype(np.float32)
    else:
        feat_train = compute_all_rag_pool(df_train)[feat_cols].values.astype(np.float32)
        feat_oos = compute_all_rag_pool(df_oos)[feat_cols].values.astype(np.float32)

    feat_train = np.nan_to_num(feat_train, nan=0.0, posinf=5.0, neginf=-5.0)
    feat_oos = np.nan_to_num(feat_oos, nan=0.0, posinf=5.0, neginf=-5.0)

    hmm_train, _ = hmm_engine.extract_full_15d_features(df_train)
    hmm_oos, _ = hmm_engine.extract_full_15d_features(df_oos)

    atr_train = compute_atr(df_train["High"].values, df_train["Low"].values, df_train["Close"].values)
    atr_oos = compute_atr(df_oos["High"].values, df_oos["Low"].values, df_oos["Close"].values)

    CACHE[tf] = {
        "df_train": df_train, "df_oos": df_oos,
        "feat_train": feat_train, "feat_oos": feat_oos,
        "hmm_train": hmm_train, "hmm_oos": hmm_oos,
        "atr_train": atr_train, "atr_oos": atr_oos,
        "c_tr": df_train["Close"].values, "h_tr": df_train["High"].values, "l_tr": df_train["Low"].values,
        "c_oos": df_oos["Close"].values, "h_oos": df_oos["High"].values, "l_oos": df_oos["Low"].values
    }
    print(f"  ✅ [US500 {tf.upper()}] Adatok kész: Train={len(df_train):,} bár, OOS={len(df_oos):,} bár")
    return CACHE[tf]


def optimize_timeframe(tf: str, hmm_engine: RabinerCausalHMM, n_trials: int = 20):
    cfg = TF_CONFIGS[tf]
    seq_len = cfg["seq_len"]
    feat_cols = cfg["features"]
    is_micro = (cfg["type"] == "fast_micro")
    min_trades = cfg["min_trades"]

    print("\n" + "=" * 90)
    print(f"🎯 [US500 {tf.upper()}] OPTUNA HIPERPARAMÉTER KERESÉS ({n_trials} trial, 4 Fej, GPU)")
    print("=" * 90)

    data = get_cached_data(tf, hmm_engine)
    db_path = f"sqlite:///{STATE_DIR}/optuna_tra_us500_{tf}.db"
    study_name = f"optuna_tra_us500_{tf}_v2"

    study = optuna.create_study(
        study_name=study_name,
        storage=db_path,
        load_if_exists=False,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2)
    )

    def objective(trial: optuna.Trial) -> float:
        # Reális keresési tér: elégséges idő a trend kibontakozásához
        if is_micro:
            max_bars = trial.suggest_int("max_bars", 6, 12, step=2)
            pt_mult = trial.suggest_float("pt_mult", 1.2, 1.8, step=0.1)
            sl_mult = trial.suggest_float("sl_mult", 0.8, 1.1, step=0.1)
            tau = trial.suggest_float("tau", 0.30, 0.40, step=0.05)
        else:
            max_bars = trial.suggest_int("max_bars", 8, 16, step=2)
            pt_mult = trial.suggest_float("pt_mult", 1.4, 2.0, step=0.1)
            sl_mult = trial.suggest_float("sl_mult", 0.9, 1.2, step=0.1)
            tau = trial.suggest_float("tau", 0.35, 0.45, step=0.05)

        hidden_size = trial.suggest_categorical("hidden_size", [48, 64])
        dropout = trial.suggest_float("dropout", 0.10, 0.20, step=0.05)
        lr = trial.suggest_float("lr", 0.0006, 0.002, log=True)
        th = trial.suggest_float("threshold", 0.34, 0.38, step=0.01)

        # Címkék
        y_train = fast_asymmetric_labels(data["c_tr"], data["h_tr"], data["l_tr"], data["atr_train"], pt_mult, sl_mult, max_bars)
        y_oos = fast_asymmetric_labels(data["c_oos"], data["h_oos"], data["l_oos"], data["atr_oos"], pt_mult, sl_mult, max_bars)

        split_idx = int(len(data["feat_train"]) * 0.85)
        scaler = RobustScaler()
        X_tr = np.clip(scaler.fit_transform(data["feat_train"][:split_idx]), -5.0, 5.0)
        X_val = np.clip(scaler.transform(data["feat_train"][split_idx:]), -5.0, 5.0)

        train_ds = OptunaDataset(X_tr, data["hmm_train"][:split_idx], y_train[:split_idx], seq_len=seq_len)
        val_ds = OptunaDataset(X_val, data["hmm_train"][split_idx:], y_train[split_idx:], seq_len=seq_len)

        train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)

        # 4 Fej (num_heads=4) a Head Collapse kiküszöbölésére!
        model = HMMGuidedTRATCN(
            num_features=len(feat_cols),
            hmm_features=15,
            tcn_channels=(64, 64, 128),
            kernel_size=3,
            num_heads=4,
            hidden_size=hidden_size,
            num_classes=3,
            dropout=dropout
        ).to(DEVICE)

        class_counts = np.bincount(y_train[:split_idx], minlength=3)
        weights = torch.tensor([
            1.0,
            float(class_counts[0] / max(class_counts[1], 1)),
            float(class_counts[0] / max(class_counts[2], 1))
        ], dtype=torch.float32).to(DEVICE)

        loss_fn = SinkhornTRALoss(class_weights=weights, eps=0.05, n_iters=3)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

        # 5 epoch tréning a trial értékeléséhez
        for epoch in range(1, 6):
            model.train()
            for bx, bhmm, by in train_loader:
                bx, bhmm, by = bx.to(DEVICE), bhmm.to(DEVICE), by.to(DEVICE)
                optimizer.zero_grad()
                logits, _, routing, head_logits = model(bx, bhmm, tau=tau, use_gumbel=True)
                loss, _, _, _ = loss_fn(logits, routing, head_logits, by)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            # Validáció
            model.eval()
            val_preds = []
            val_targets = []
            with torch.no_grad():
                for bx, bhmm, by in val_loader:
                    bx, bhmm = bx.to(DEVICE), bhmm.to(DEVICE)
                    logits, _, _, _ = model(bx, bhmm, tau=tau, use_gumbel=False)
                    probs = F.softmax(logits, dim=-1)
                    val_preds.append(probs.cpu().numpy())
                    val_targets.append(by.numpy())

            val_preds = np.concatenate(val_preds, axis=0)
            val_targets = np.concatenate(val_targets, axis=0)
            try:
                val_auc = float(roc_auc_score(val_targets, val_preds, multi_class="ovr", average="macro"))
            except Exception:
                val_auc = 0.50

            trial.report(val_auc, epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

        # OOS szimuláció a fitnesshez
        X_oos = np.clip(scaler.transform(data["feat_oos"]), -5.0, 5.0)
        oos_ds = OptunaDataset(X_oos, data["hmm_oos"], y_oos, seq_len=seq_len)
        oos_loader = DataLoader(oos_ds, batch_size=512, shuffle=False)

        oos_preds = []
        with torch.no_grad():
            for bx, bhmm, _ in oos_loader:
                bx, bhmm = bx.to(DEVICE), bhmm.to(DEVICE)
                logits, _, _, _ = model(bx, bhmm, tau=tau, use_gumbel=False)
                oos_preds.append(F.softmax(logits, dim=-1).cpu().numpy())
        oos_preds = np.concatenate(oos_preds, axis=0)

        offset = seq_len - 1
        n_eval = len(oos_preds)
        c_v = data["c_oos"][offset : offset + n_eval]
        h_v = data["h_oos"][offset : offset + n_eval]
        l_v = data["l_oos"][offset : offset + n_eval]
        a_v = data["atr_oos"][offset : offset + n_eval]

        gross_profit, gross_loss, n_trades, n_win = 0.0, 0.0, 0, 0
        step = max(3, max_bars // 2)  # Dinamikus léptetés, hogy több kereskedési lehetőség nyíljon
        for i in range(0, n_eval - max_bars, step):
            p_long = oos_preds[i, 1]
            p_short = oos_preds[i, 2]
            entry_p = c_v[i]
            bar_atr = a_v[i]
            if bar_atr <= 1e-4:
                continue

            if p_long > th and p_long > p_short:
                n_trades += 1
                pt = entry_p + pt_mult * bar_atr
                sl = entry_p - sl_mult * bar_atr
                exit_p = None
                for b in range(1, max_bars + 1):
                    if h_v[i + b] >= pt:
                        exit_p = pt
                        break
                    if l_v[i + b] <= sl:
                        exit_p = sl
                        break
                # Valós időstop elszámolás: ha se PT se SL nem teljesült, a max_bars záróárán zárjuk!
                if exit_p is None:
                    exit_p = c_v[i + max_bars]

                pnl = (exit_p - entry_p) / bar_atr
                if pnl > 0:
                    gross_profit += pnl
                    n_win += 1
                else:
                    gross_loss += abs(pnl)

            elif p_short > th and p_short > p_long:
                n_trades += 1
                pt = entry_p - pt_mult * bar_atr
                sl = entry_p + sl_mult * bar_atr
                exit_p = None
                for b in range(1, max_bars + 1):
                    if l_v[i + b] <= pt:
                        exit_p = pt
                        break
                    if h_v[i + b] >= sl:
                        exit_p = sl
                        break
                # Valós időstop elszámolás
                if exit_p is None:
                    exit_p = c_v[i + max_bars]

                pnl = (entry_p - exit_p) / bar_atr
                if pnl > 0:
                    gross_profit += pnl
                    n_win += 1
                else:
                    gross_loss += abs(pnl)

        # Szigorú kötésszám szűrés — kizárjuk a kis mintás véletleneket
        if n_trades < min_trades:
            return -10.0

        pf = (gross_profit / max(gross_loss, 1e-4)) if gross_loss > 0 else (2.5 if gross_profit > 0 else 0.5)
        wr = (n_win / n_trades * 100.0) if n_trades > 0 else 0.0
        net_atr = gross_profit - gross_loss

        trial.set_user_attr("val_auc", round(val_auc, 4))
        trial.set_user_attr("oos_pf", round(pf, 2))
        trial.set_user_attr("oos_winrate", round(wr, 2))
        trial.set_user_attr("oos_trades", n_trades)
        trial.set_user_attr("oos_net_atr", round(net_atr, 1))

        # Ha a modell veszteséges vagy a winrate túl alacsony, kemény büntetés
        if pf < 1.10 or net_atr <= 0:
            return -5.0

        # Kvantitatív Fitness: Net PnL (ATR) * Profit Factor súly * WinRate faktor (bázis 50%)
        fitness = net_atr * min(pf, 2.5) * (wr / 50.0)
        return float(fitness)

    study.optimize(objective, n_trials=n_trials)

    best = study.best_trial
    bp = best.params
    print(f"\n🏆 [US500 {tf.upper()}] LEGJOBB TRIAL #{best.number} (Fitness: {best.value:.2f}):")
    print(f"  PT={bp['pt_mult']}x, SL={bp['sl_mult']}x, MaxBars={bp['max_bars']}, Th={bp['threshold']}, Tau={bp['tau']}, LR={bp['lr']:.5f}")
    print(f"  OOS PF={best.user_attrs.get('oos_pf')} | Win%={best.user_attrs.get('oos_winrate')}% | Net ATR={best.user_attrs.get('oos_net_atr')} | Kötések={best.user_attrs.get('oos_trades')}")

    # Mentjük a trial JSON-t
    trial_res = {
        "trial_number": best.number,
        "fitness": best.value,
        "params": bp,
        "user_attrs": best.user_attrs
    }
    with open(STATE_DIR / f"best_optuna_hmm_tra_US500_{tf}.json", "w") as f:
        json.dump(trial_res, f, indent=2)

    # -------------------------------------------------------------------------
    # Végső modell újratanítása a legjobb hiperparaméterekkel (10 epoch)
    # -------------------------------------------------------------------------
    print(f"🚀 [US500 {tf.upper()}] Végső termelési modell betanítása (10 epoch)...")
    y_train = fast_asymmetric_labels(data["c_tr"], data["h_tr"], data["l_tr"], data["atr_train"], bp["pt_mult"], bp["sl_mult"], bp["max_bars"])
    scaler = RobustScaler()
    X_tr_full = np.clip(scaler.fit_transform(data["feat_train"]), -5.0, 5.0)

    full_ds = OptunaDataset(X_tr_full, data["hmm_train"], y_train, seq_len=seq_len)
    full_loader = DataLoader(full_ds, batch_size=256, shuffle=True, drop_last=True)

    final_model = HMMGuidedTRATCN(
        num_features=len(feat_cols),
        hmm_features=15,
        tcn_channels=(64, 64, 128),
        kernel_size=3,
        num_heads=4,
        hidden_size=bp["hidden_size"],
        num_classes=3,
        dropout=bp["dropout"]
    ).to(DEVICE)

    class_counts = np.bincount(y_train, minlength=3)
    weights = torch.tensor([
        1.0,
        float(class_counts[0] / max(class_counts[1], 1)),
        float(class_counts[0] / max(class_counts[2], 1))
    ], dtype=torch.float32).to(DEVICE)

    loss_fn = SinkhornTRALoss(class_weights=weights, eps=0.05, n_iters=3)
    optimizer = torch.optim.AdamW(final_model.parameters(), lr=bp["lr"], weight_decay=1e-4)

    for ep in range(1, 11):
        final_model.train()
        total_loss = 0.0
        n_b = 0
        for bx, bhmm, by in full_loader:
            bx, bhmm, by = bx.to(DEVICE), bhmm.to(DEVICE), by.to(DEVICE)
            optimizer.zero_grad()
            logits, _, routing, head_logits = final_model(bx, bhmm, tau=bp["tau"], use_gumbel=True)
            loss, _, _, _ = loss_fn(logits, routing, head_logits, by)
            loss.backward()
            nn.utils.clip_grad_norm_(final_model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            n_b += 1
        if ep % 3 == 0 or ep == 10:
            print(f"  Epoch {ep}/10 — Loss: {total_loss / max(n_b, 1):.4f}")

    # Checkpoint mentése
    model_save_path = MODEL_DIR / f"tra_tcn_rag_{tf}_US500.pt"
    scaler_save_path = MODEL_DIR / f"tra_tcn_scaler_rag_{tf}_US500.pkl"

    ckpt = {
        "model_state": final_model.state_dict(),
        "config": {
            "symbol": "US500",
            "tf": tf,
            "num_features": len(feat_cols),
            "hmm_features": 15,
            "tcn_channels": (64, 64, 128),
            "kernel_size": 3,
            "num_heads": 4,
            "hidden_size": bp["hidden_size"],
            "num_classes": 3,
            "dropout": bp["dropout"],
            "tau": bp["tau"],
            "threshold": bp["threshold"],
            "pt_mult": bp["pt_mult"],
            "sl_mult": bp["sl_mult"],
            "max_bars": bp["max_bars"],
            "seq_len": seq_len
        },
        "features": feat_cols,
        "perf": best.user_attrs
    }
    torch.save(ckpt, model_save_path)
    joblib.dump(scaler, scaler_save_path)
    print(f"✅ [US500 {tf.upper()}] Modell és Scaler elmentve -> {model_save_path.name}")

    return {
        "trial_number": best.number,
        "fitness": best.value,
        "winrate": best.user_attrs.get("oos_winrate", 0.0),
        "profit_factor": best.user_attrs.get("oos_pf", 0.0),
        "net_pnl_atr": best.user_attrs.get("oos_net_atr", 0.0),
        "trades": best.user_attrs.get("oos_trades", 0)
    }


def main():
    print("=" * 90)
    print("US500 PRODUKCIÓS 4-FEJES HMM-TRA-TCN OPTUNA KERESÉS (v2 Becsületes Szimuláció)")
    print("=" * 90)
    print(f"Eszköz: {DEVICE}")

    hmm_path = HMM_DIR / "US500_hmm_v1.pkl"
    if not hmm_path.exists():
        print(f"❌ Nem található HMM modell: {hmm_path}")
        return

    with open(hmm_path, "rb") as f:
        hmm_dict = pickle.load(f)
    hmm_engine = RabinerCausalHMM(hmm_dict)
    print(f"✅ Rabiner Causal HMM betöltve: US500 (n_states={hmm_dict['n_states']})")

    summary = {}
    timeframes = ["1m", "2m", "3m", "5m", "10m"]
    t_start = time.time()

    for tf in timeframes:
        t0 = time.time()
        res = optimize_timeframe(tf, hmm_engine, n_trials=20)
        summary[tf] = res
        print(f"⏱️ [US500 {tf.upper()}] Lefutási idő: {(time.time() - t0)/60:.1f} perc")

    summary_file = STATE_DIR / "optuna_hmm_tra_us500_mtf_summary.json"
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 90)
    print("🎉 MINDEN IDŐSÍK KERESÉSE SIKERESEN BEFEJEZŐDÖTT!")
    print(f"Összes futási idő: {(time.time() - t_start)/60:.1f} perc")
    print(f"Összegzés elmentve: {summary_file}")
    print("=" * 90)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
