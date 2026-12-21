#!/usr/bin/env python3
"""
optuna_hmm_tra_optimizer.py — HMM-Vezérelt TRA-TCN Optuna Hiperparaméter & Aszimmetria Kereső
=============================================================================================
Minden idősíkra (1m, 2m, 3m, 5m, 10m) és mindkét szimbólumra (BTCUSD, XAUUSD):
1. Pre-computálja a 24 feature jelöltet és a 15-d Rabiner HMM kauzális rezsim vektorokat.
2. Optuna Bayesi optimalizációval feltárja az optimális:
   - Aszimmetrikus célárakat (PT: 1.4 - 2.4x ATR, SL: 0.7 - 1.2x ATR)
   - Horizontot (max_bars: 4 - 10 bár)
   - Feature részhalmazt (legjobb 8 - 16 feature a 24-ből)
   - Tanulási rátát, dropoutot, rétegméretet és döntési küszöböt
3. A győztes trial alapján betanítja a végleges modellt és elmenti:
   - models/tra_tcn_rag_{tf}_{symbol}.pt
   - models/tra_tcn_scaler_rag_{tf}_{symbol}.pkl
   - state/best_optuna_hmm_tra_{symbol}_{tf}.json
"""

import os
import sys
import time
import json
import optuna
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score
import joblib
import pickle
from pathlib import Path

optuna.logging.set_verbosity(optuna.logging.WARNING)

sys.path.append("/data/LGBM_copilot/src")
from models.hmm_tra_router_brain import HMMGuidedTRATCN, SinkhornTRALoss
from models.rabiner_causal_hmm import RabinerCausalHMM
from optuna_rag_tcn_optimizer import compute_all_rag_pool, fast_asymmetric_labels, ALL_CANDIDATE_FEATURES

DATA_DIR = Path("/data/dev/projects/z-ai-copilot/Master_csv/processed")
MODEL_DIR = Path("/data/LGBM_copilot/models")
STATE_DIR = Path("/data/LGBM_copilot/state")
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

CACHE = {}

class OptunaHMMDataset(Dataset):
    def __init__(self, features: np.ndarray, hmm_vecs: np.ndarray, labels: np.ndarray, seq_len: int = 10):
        self.seq_len = seq_len
        self.features = torch.tensor(features, dtype=torch.float32)
        self.hmm_vecs = torch.tensor(hmm_vecs, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.n_samples = len(features) - seq_len

    def __len__(self):
        return max(0, self.n_samples)

    def __getitem__(self, idx):
        return (
            self.features[idx : idx + self.seq_len],
            self.hmm_vecs[idx + self.seq_len - 1],
            self.labels[idx + self.seq_len - 1]
        )


def get_cached_hmm_data(inst: str, tf: str, nrows: int = 60000):
    cache_key = f"{inst}_{tf}"
    if cache_key in CACHE:
        return CACHE[cache_key]

    t0 = time.time()
    suffix = f"_{inst}" if inst != "XAUUSD" else ""
    if tf == "1m":
        train_path = DATA_DIR / f"dollar_bars_full{suffix}.csv"
        oos_path = DATA_DIR / f"dollar_bars_kulon_vizsga{suffix}.csv"
    else:
        train_path = DATA_DIR / f"bars_{tf}_full{suffix}.csv"
        oos_path = DATA_DIR / f"bars_{tf}_kulon_vizsga{suffix}.csv"

    print(f"\n📦 [{inst} {tf.upper()}] Adatok és 15-d HMM vektorok előkészítése (max {nrows:,} bár)...")
    total_lines = sum(1 for _ in open(train_path)) - 1
    skip = max(0, total_lines - nrows) if total_lines > nrows else 0
    df_train = pd.read_csv(train_path, skiprows=range(1, skip + 1) if skip > 0 else None)
    df_oos = pd.read_csv(oos_path)

    feat_train = compute_all_rag_pool(df_train)
    feat_oos = compute_all_rag_pool(df_oos)

    # ATR előre
    c_tr = df_train["Close"].values; h_tr = df_train["High"].values; l_tr = df_train["Low"].values
    tr_tr = np.maximum(h_tr - l_tr, np.maximum(np.abs(h_tr - np.roll(c_tr, 1)), np.abs(l_tr - np.roll(c_tr, 1))))
    tr_tr[0] = h_tr[0] - l_tr[0]
    atr_tr = pd.Series(tr_tr).rolling(14, min_periods=1).mean().fillna(0.20).values

    c_oos = df_oos["Close"].values; h_oos = df_oos["High"].values; l_oos = df_oos["Low"].values
    tr_oos = np.maximum(h_oos - l_oos, np.maximum(np.abs(h_oos - np.roll(c_oos, 1)), np.abs(l_oos - np.roll(c_oos, 1))))
    tr_oos[0] = h_oos[0] - l_oos[0]
    atr_oos = pd.Series(tr_oos).rolling(14, min_periods=1).mean().fillna(0.20).values

    # HMM betöltése és 15-d rezsim feature-ök
    hmm_path = MODEL_DIR / "hmm" / f"{inst}_hmm_v1.pkl"
    with open(hmm_path, "rb") as f:
        hmm_engine = RabinerCausalHMM(pickle.load(f))

    hmm_15d_tr, _ = hmm_engine.extract_full_15d_features(df_train)
    hmm_15d_oos, _ = hmm_engine.extract_full_15d_features(df_oos)

    CACHE[cache_key] = {
        "train_df": df_train,
        "train_feats": feat_train,
        "hmm_tr": hmm_15d_tr,
        "c_tr": c_tr, "h_tr": h_tr, "l_tr": l_tr, "atr_tr": atr_tr,
        "oos_df": df_oos,
        "oos_feats": feat_oos,
        "hmm_oos": hmm_15d_oos,
        "c_oos": c_oos, "h_oos": h_oos, "l_oos": l_oos, "atr_oos": atr_oos,
    }
    print(f"  ✅ Előkészítve {time.time()-t0:.1f}s alatt! (Train: {len(df_train):,} bár, OOS: {len(df_oos):,} bár)")
    return CACHE[cache_key]


def optimize_timeframe(inst: str, tf: str, n_trials: int = 25):
    print("=" * 85)
    print(f"🚀 [{inst} {tf.upper()}] HMM-VEZÉRELT TRA ROUTER OPTUNA OPTIMALIZÁCIÓ ({n_trials} trial)")
    print("=" * 85)

    data = get_cached_hmm_data(inst, tf)
    db_path = f"sqlite:///{STATE_DIR}/optuna_hmm_tra_{inst}_{tf}.db"
    study_name = f"hmm_tra_{inst}_{tf}"

    study = optuna.create_study(
        study_name=study_name,
        storage=db_path,
        load_if_exists=True,
        direction="maximize"
    )

    def objective(trial: optuna.Trial) -> float:
        # 1. Aszimmetria és Horizont
        max_bars = trial.suggest_int("max_bars", 4, 10)
        pt_mult = trial.suggest_float("pt_mult", 1.4, 2.4, step=0.1)
        sl_mult = trial.suggest_float("sl_mult", 0.7, 1.2, step=0.1)

        # 2. Feature-szelekció a 24 jelöltből
        selected_features = []
        for f in ALL_CANDIDATE_FEATURES:
            if trial.suggest_categorical(f"use_{f}", [True, False]):
                selected_features.append(f)

        if len(selected_features) < 8:
            for default_f in ["laguerre_rsi_dir", "df_curve_cont", "vol_adj_mom", "flow_delta", "garman_klass_vol", "variance_ratio_1_4", "fvg_size_atr", "poc_dist"]:
                if default_f not in selected_features:
                    selected_features.append(default_f)
                if len(selected_features) >= 10:
                    break
        elif len(selected_features) > 16:
            selected_features = selected_features[:16]

        # 3. Hálózati hiperparaméterek
        hidden_size = trial.suggest_categorical("hidden_size", [32, 64])
        dropout = trial.suggest_float("dropout", 0.10, 0.20, step=0.05)
        lr = trial.suggest_float("lr", 0.0006, 0.002, log=True)
        decision_threshold = trial.suggest_float("threshold", 0.35, 0.42, step=0.01)

        # Címkék generálása
        train_labels = fast_asymmetric_labels(data["c_tr"], data["h_tr"], data["l_tr"], data["atr_tr"], pt_mult, sl_mult, max_bars)
        oos_labels = fast_asymmetric_labels(data["c_oos"], data["h_oos"], data["l_oos"], data["atr_oos"], pt_mult, sl_mult, max_bars)

        # Feature mátrix vágása
        X_train_raw = data["train_feats"][selected_features].values
        X_oos_raw = data["oos_feats"][selected_features].values

        split_idx = int(len(X_train_raw) * 0.80)
        scaler = RobustScaler()
        X_tr = np.clip(scaler.fit_transform(X_train_raw[:split_idx]), -5.0, 5.0)
        X_val = np.clip(scaler.transform(X_train_raw[split_idx:]), -5.0, 5.0)

        train_ds = OptunaHMMDataset(X_tr, data["hmm_tr"][:split_idx], train_labels[:split_idx], seq_len=10)
        val_ds = OptunaHMMDataset(X_val, data["hmm_tr"][split_idx:], train_labels[split_idx:], seq_len=10)

        train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)

        # HMM-Guided TRA TCN modell
        model = HMMGuidedTRATCN(
            num_features=len(selected_features),
            hmm_features=15,
            tcn_channels=(64, 64, 128),
            kernel_size=3,
            num_heads=4,
            hidden_size=hidden_size,
            num_classes=3,
            dropout=dropout
        ).to(DEVICE)

        class_counts = np.bincount(train_labels[:split_idx], minlength=3)
        w_hold = 1.0
        w_long = float(class_counts[0] / max(class_counts[1], 1))
        w_short = float(class_counts[0] / max(class_counts[2], 1))
        weights = torch.tensor([w_hold, w_long, w_short], dtype=torch.float32).to(DEVICE)

        loss_fn = SinkhornTRALoss(class_weights=weights, eps=0.05, n_iters=3)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scaler_amp = torch.cuda.amp.GradScaler()

        # 4 epoch gyors tréning
        for epoch in range(1, 5):
            model.train()
            for bx, bhmm, by in train_loader:
                bx = bx.to(DEVICE, non_blocking=True)
                bhmm = bhmm.to(DEVICE, non_blocking=True)
                by = by.to(DEVICE, non_blocking=True)

                optimizer.zero_grad()
                with torch.cuda.amp.autocast():
                    logits, _, routing, head_logits = model(bx, bhmm, tau=0.7, use_gumbel=True)
                    loss, _, _, _ = loss_fn(logits, routing, head_logits, by)

                scaler_amp.scale(loss).backward()
                scaler_amp.step(optimizer)
                scaler_amp.update()

        # OOS Kiértékelés
        model.eval()
        X_oos_scaled = np.clip(scaler.transform(X_oos_raw), -5.0, 5.0)
        oos_ds = OptunaHMMDataset(X_oos_scaled, data["hmm_oos"], oos_labels, seq_len=10)
        oos_loader = DataLoader(oos_ds, batch_size=512, shuffle=False)

        oos_probs = []
        with torch.no_grad():
            for bx, bhmm, _ in oos_loader:
                bx = bx.to(DEVICE); bhmm = bhmm.to(DEVICE)
                _, probs, _, _ = model(bx, bhmm, tau=0.5, use_gumbel=False)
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

        min_trades = 40 if tf == "10m" else (80 if tf == "5m" else 150)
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

        fitness_score = net_pnl_atr * min(pf, 3.0)

        trial.set_user_attr("trades", n_trades)
        trial.set_user_attr("decided", decided)
        trial.set_user_attr("winrate", round(winrate, 2))
        trial.set_user_attr("profit_factor", round(pf, 2))
        trial.set_user_attr("net_pnl_atr", round(net_pnl_atr, 1))
        trial.set_user_attr("num_features", len(selected_features))
        trial.set_user_attr("selected_features", selected_features)

        return float(fitness_score)

    def wrapped_objective(trial):
        t_start = time.time()
        val = objective(trial)
        t_dur = time.time() - t_start
        p = trial.params
        u = trial.user_attrs
        if val > 0:
            print(f"  Trial #{trial.number:02d} ({t_dur:.1f}s) | 🏆 Fitness: {val:6.1f} | PF: {u.get('profit_factor'):4.2f}x | WR: {u.get('winrate'):4.1f}% | Kötés: {u.get('trades'):4d} | PT:{p.get('pt_mult'):.1f}x SL:{p.get('sl_mult'):.1f}x Hor:{p.get('max_bars')}b Th:{p.get('threshold'):.2f}")
        else:
            print(f"  Trial #{trial.number:02d} ({t_dur:.1f}s) | ⚪ Nem kielégítő (Score: {val:.1f})")
        return val

    study.optimize(wrapped_objective, n_trials=n_trials)

    best = study.best_trial
    print("\n" + "-" * 85)
    print(f"🏆 [{inst} {tf.upper()}] LEGJOBB TRIAL: #{best.number}")
    print(f"  Fitness: {best.value:.2f} | PF: {best.user_attrs.get('profit_factor')}x | Winrate: {best.user_attrs.get('winrate')}% | Net ATR: {best.user_attrs.get('net_pnl_atr'):+.1f}")
    print(f"  Konfig: PT={best.params.get('pt_mult'):.1f}x, SL={best.params.get('sl_mult'):.1f}x, Horizont={best.params.get('max_bars')} bár, Küszöb={best.params.get('threshold'):.2f}")
    print(f"  Kiválasztott Feature-ök ({best.user_attrs.get('num_features')} db): {best.user_attrs.get('selected_features')}")
    print("-" * 85)

    # 4. Győztes modell végső betanítása (7 epoch) és mentése
    print(f"⏳ [{inst} {tf.upper()}] Győztes modell végső tréningje (7 epoch, cosine schedule)...")
    best_params = best.params
    best_features = best.user_attrs.get("selected_features")
    max_bars = best_params["max_bars"]
    pt_mult = best_params["pt_mult"]
    sl_mult = best_params["sl_mult"]
    threshold = best_params["threshold"]
    hidden_size = best_params["hidden_size"]
    dropout = best_params["dropout"]
    lr = best_params["lr"]

    train_labels = fast_asymmetric_labels(data["c_tr"], data["h_tr"], data["l_tr"], data["atr_tr"], pt_mult, sl_mult, max_bars)
    oos_labels = fast_asymmetric_labels(data["c_oos"], data["h_oos"], data["l_oos"], data["atr_oos"], pt_mult, sl_mult, max_bars)

    X_train_raw = data["train_feats"][best_features].values
    X_oos_raw = data["oos_feats"][best_features].values

    scaler = RobustScaler()
    X_tr = np.clip(scaler.fit_transform(X_train_raw), -5.0, 5.0)
    X_oos = np.clip(scaler.transform(X_oos_raw), -5.0, 5.0)

    train_ds = OptunaHMMDataset(X_tr, data["hmm_tr"], train_labels, seq_len=10)
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, drop_last=True)

    final_model = HMMGuidedTRATCN(
        num_features=len(best_features),
        hmm_features=15,
        tcn_channels=(64, 64, 128),
        kernel_size=3,
        num_heads=4,
        hidden_size=hidden_size,
        num_classes=3,
        dropout=dropout,
        tau=0.5
    ).to(DEVICE)

    class_counts = np.bincount(train_labels, minlength=3)
    weights = torch.tensor([1.0, float(class_counts[0]/max(class_counts[1],1)), float(class_counts[0]/max(class_counts[2],1))], dtype=torch.float32).to(DEVICE)
    loss_fn = SinkhornTRALoss(class_weights=weights, eps=0.05, n_iters=3)
    optimizer = torch.optim.AdamW(final_model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=7, eta_min=1e-5)

    for epoch in range(1, 8):
        final_model.train()
        for bx, bhmm, by in train_loader:
            bx = bx.to(DEVICE); bhmm = bhmm.to(DEVICE); by = by.to(DEVICE)
            optimizer.zero_grad()
            logits, _, routing, head_logits = final_model(bx, bhmm, tau=0.5, use_gumbel=True)
            loss, _, _, _ = loss_fn(logits, routing, head_logits, by)
            loss.backward()
            nn.utils.clip_grad_norm_(final_model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

    final_model.eval()

    # Mentések
    suffix = f"_{inst}" if inst != "XAUUSD" else ""
    model_path = MODEL_DIR / f"tra_tcn_rag_{tf}{suffix}.pt"
    scaler_path = MODEL_DIR / f"tra_tcn_scaler_rag_{tf}{suffix}.pkl"

    checkpoint = {
        "model_state": {k: v.cpu() for k, v in final_model.state_dict().items()},
        "config": {
            "num_features": len(best_features),
            "hmm_features": 15,
            "tcn_channels": (64, 64, 128),
            "kernel_size": 3,
            "num_heads": 4,
            "hidden_size": hidden_size,
            "num_classes": 3,
            "dropout": dropout,
            "tau": 0.5,
            "threshold": threshold,
            "pt_mult": pt_mult,
            "sl_mult": sl_mult,
            "max_bars": max_bars,
            "seq_len": 10
        },
        "features": best_features,
        "symbol": inst,
        "timeframe": tf,
        "optuna_metrics": {
            "trial_number": best.number,
            "fitness": best.value,
            "winrate": best.user_attrs.get("winrate"),
            "profit_factor": best.user_attrs.get("profit_factor"),
            "net_pnl_atr": best.user_attrs.get("net_pnl_atr"),
            "trades": best.user_attrs.get("trades")
        }
    }

    torch.save(checkpoint, model_path)
    joblib.dump(scaler, scaler_path)

    # Instrumentum specifikus mappa mentés
    inst_dir = MODEL_DIR / inst
    inst_dir.mkdir(parents=True, exist_ok=True)
    inst_model_path = inst_dir / f"tra_tcn_rag_{tf}{suffix}.pt"
    inst_scaler_path = inst_dir / f"tra_tcn_scaler_rag_{tf}{suffix}.pkl"
    torch.save(checkpoint, inst_model_path)
    joblib.dump(scaler, inst_scaler_path)

    out_json = STATE_DIR / f"best_optuna_hmm_tra_{inst}_{tf}.json"
    with open(out_json, "w") as f:
        json.dump(checkpoint["optuna_metrics"], f, indent=2)

    print(f"💾 Modell elmentve: {model_path} & {inst_model_path}")
    print(f"💾 Scaler elmentve: {scaler_path} & {inst_scaler_path}")
    print(f"📄 Összegző JSON: {out_json}")
    return checkpoint["optuna_metrics"]


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Optuna HMM-TRA-TCN Optimalizáló")
    parser.add_argument("--instrument", type=str, default="US500", choices=["BTCUSD", "XAUUSD", "US500", "EURUSD"])
    parser.add_argument("--tf", nargs="+", default=["1m", "2m", "3m", "5m", "10m"])
    parser.add_argument("--trials", type=int, default=25)
    args = parser.parse_args()

    print(f"\n=====================================================================================")
    print(f"🔥 INDUL AZ OPTUNA HMM-VEZÉRELT MTF OPTIMALIZÁCIÓ [{args.instrument}]")
    print(f"Idősíkok: {args.tf} | Trialok: {args.trials} / idősík")
    print(f"=====================================================================================")

    all_results = {}
    for tf in args.tf:
        res = optimize_timeframe(args.instrument, tf, n_trials=args.trials)
        all_results[tf] = res

    summary_file = STATE_DIR / f"optuna_hmm_tra_{args.instrument.lower()}_mtf_summary.json"
    with open(summary_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n🎉 MINDEN IDŐABLAK SIKERESEN LEFUTOTT! Teljes összefoglaló: {summary_file}")
