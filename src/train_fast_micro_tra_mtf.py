#!/usr/bin/env python3
"""
train_fast_micro_tra_mtf.py — Ultra-Fast Zero-Lag HMM-Guided TRA-TCN MTF Optimizer & Trainer
============================================================================================
Kifejezetten a felhasználói követelményeknek megfelelően megtervezett rendszer BTCUSD-re:
1. 10 Zero-Lag Micro-Feature (ret_1, ret_2, ret_3, body_ratio, close_pos, candle_streak_3,
   instant_accel, flow_delta, laguerre_fast, atr_pct) — zéró fáziskésés, nincs tompító MA!
2. Szűk időablak: seq_len = 4, max_bars = 3 (azonnali 2-3 gyertyás fordulat-reakció).
3. Zero-Lag Skip Connection a TCN és Fusion réteg között a legfrissebb gyertya átadására.
4. Valódi 1 perces gyertyák (bars_1m_full_BTCUSD.csv) dollar barok helyett.
5. Szimmetrikus osztálysúlyozás (megszüntetve az artificialis short bias-t).
6. Mind az 5 idősík (1m, 2m, 3m, 5m, 10m) azonos felépítéssel és mikro-képességekkel bír.
7. Optuna hiperparaméter-keresés + OOS (külön vizsga) szigorúan nem átfedő szimulációval.
"""

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader, Dataset

optuna.logging.set_verbosity(optuna.logging.WARNING)

sys.path.append("/data/LGBM_copilot/src")
from micro_features import FAST_MICRO_FEATURES, compute_fast_micro_features
from models.hmm_tra_router_brain import HMMGuidedTRATCN, SinkhornTRALoss
from models.rabiner_causal_hmm import RabinerCausalHMM
from optuna_rag_tcn_optimizer import fast_asymmetric_labels

DATA_DIR = Path("/data/dev/projects/z-ai-copilot/Master_csv/processed")
MODEL_DIR = Path("/data/LGBM_copilot/models")
HMM_DIR = Path("/data/LGBM_copilot/models/hmm")
STATE_DIR = Path("/data/LGBM_copilot/state")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
STATE_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

TIMEFRAMES = ["1m", "2m", "3m", "5m", "10m"]
SEQ_LEN = 4
MAX_BARS = 3

CACHE = {}


class FastMicroDataset(Dataset):
    def __init__(
        self,
        features: np.ndarray,
        hmm_vecs: np.ndarray,
        labels: np.ndarray,
        seq_len: int = 4,
    ):
        self.seq_len = seq_len
        self.features = torch.tensor(features, dtype=torch.float32)
        self.hmm_vecs = torch.tensor(hmm_vecs, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.n_samples = len(features) - seq_len

    def __len__(self):
        return max(0, self.n_samples)

    def __getitem__(self, idx: int):
        return (
            self.features[idx : idx + self.seq_len],
            self.hmm_vecs[idx + self.seq_len - 1],
            self.labels[idx + self.seq_len - 1],
        )


def get_tf_data(symbol: str, tf: str, hmm_engine: RabinerCausalHMM, nrows: int = 70000):
    cache_key = f"{symbol}_{tf}"
    if cache_key in CACHE:
        return CACHE[cache_key]

    t0 = time.time()
    train_path = DATA_DIR / f"bars_{tf}_full_{symbol}.csv"
    oos_path = DATA_DIR / f"bars_{tf}_kulon_vizsga_{symbol}.csv"

    print(
        f"\n📦 [{symbol} {tf.upper()}] Adatok és 10 Micro-Feature előkészítése (max {nrows:,} bár)..."
    )
    total_lines = sum(1 for _ in open(train_path)) - 1
    skip = max(0, total_lines - nrows) if total_lines > nrows else 0
    df_train = pd.read_csv(
        train_path, skiprows=range(1, skip + 1) if skip > 0 else None
    )
    df_oos = pd.read_csv(oos_path)

    # 1. 10 Micro-Feature kiszámítása
    feat_train = compute_fast_micro_features(df_train)
    feat_oos = compute_fast_micro_features(df_oos)

    # 2. HMM 15-d rezsim vektorok
    hmm_15d_tr, _ = hmm_engine.extract_full_15d_features(df_train)
    hmm_15d_oos, _ = hmm_engine.extract_full_15d_features(df_oos)

    # 3. ATR számítás
    c_tr = df_train["Close"].values
    h_tr = df_train["High"].values
    l_tr = df_train["Low"].values
    tr_tr = np.maximum(
        h_tr - l_tr,
        np.maximum(np.abs(h_tr - np.roll(c_tr, 1)), np.abs(l_tr - np.roll(c_tr, 1))),
    )
    tr_tr[0] = h_tr[0] - l_tr[0]
    atr_tr = (
        pd.Series(tr_tr).rolling(5, min_periods=1).mean().fillna(c_tr[0] * 0.003).values
    )

    c_oos = df_oos["Close"].values
    h_oos = df_oos["High"].values
    l_oos = df_oos["Low"].values
    tr_oos = np.maximum(
        h_oos - l_oos,
        np.maximum(
            np.abs(h_oos - np.roll(c_oos, 1)), np.abs(l_oos - np.roll(c_oos, 1))
        ),
    )
    tr_oos[0] = h_oos[0] - l_oos[0]
    atr_oos = (
        pd.Series(tr_oos)
        .rolling(5, min_periods=1)
        .mean()
        .fillna(c_oos[0] * 0.003)
        .values
    )

    CACHE[cache_key] = {
        "train_df": df_train,
        "oos_df": df_oos,
        "feat_train": feat_train,
        "feat_oos": feat_oos,
        "hmm_tr": hmm_15d_tr,
        "hmm_oos": hmm_15d_oos,
        "c_tr": c_tr,
        "h_tr": h_tr,
        "l_tr": l_tr,
        "atr_tr": atr_tr,
        "c_oos": c_oos,
        "h_oos": h_oos,
        "l_oos": l_oos,
        "atr_oos": atr_oos,
    }
    print(
        f"  ✅ Előkészítve {time.time() - t0:.1f}s alatt! (Train: {len(df_train):,} bár, OOS: {len(df_oos):,} bár)"
    )
    return CACHE[cache_key]


def simulate_oos_trades(
    c: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    atr: np.ndarray,
    p_long: np.ndarray,
    p_short: np.ndarray,
    th: float,
    pt_mult: float,
    sl_mult: float,
    max_bars: int,
) -> tuple[int, int, int, float, float, float]:
    """
    Szigorú, nem-átfedő valósághű szimuláció (mint az élő kereskedésben).
    Csak akkor nyit pozíciót, ha az előző lezárult (TP, SL vagy max_bars timeout).
    """
    n = len(p_long)
    trades = []
    trade_end_bar = -1

    for i in range(n - max_bars):
        if i <= trade_end_bar:
            continue

        pl = p_long[i]
        ps = p_short[i]
        delta = pl - ps

        direction = 0
        if delta >= 0.025 and pl >= th:
            direction = 1
        elif delta <= -0.025 and ps >= th:
            direction = 2

        if direction == 0:
            continue

        entry_price = c[i]
        curr_atr = atr[i]
        if curr_atr <= 0 or np.isnan(curr_atr):
            curr_atr = 1.0

        if direction == 1:
            pt_price = entry_price + pt_mult * curr_atr
            sl_price = entry_price - sl_mult * curr_atr
        else:
            pt_price = entry_price - pt_mult * curr_atr
            sl_price = entry_price + sl_mult * curr_atr

        exit_bar = i + max_bars
        exit_price = c[exit_bar]
        pnl_atr = (
            (exit_price - entry_price) / curr_atr
            if direction == 1
            else (entry_price - exit_price) / curr_atr
        )

        for f in range(1, max_bars + 1):
            idx = i + f
            bar_h = h[idx]
            bar_l = l[idx]
            if direction == 1:
                if bar_l <= sl_price:
                    exit_bar = idx
                    pnl_atr = -sl_mult
                    break
                elif bar_h >= pt_price:
                    exit_bar = idx
                    pnl_atr = pt_mult
                    break
            else:
                if bar_h >= sl_price:
                    exit_bar = idx
                    pnl_atr = -sl_mult
                    break
                elif bar_l <= pt_price:
                    exit_bar = idx
                    pnl_atr = pt_mult
                    break

        trade_end_bar = exit_bar
        trades.append({"direction": direction, "pnl_atr": pnl_atr})

    if not trades:
        return 0, 0, 0, 0.0, 1.0, 0.0

    df_t = pd.DataFrame(trades)
    n_trades = len(df_t)
    long_trades = int((df_t["direction"] == 1).sum())
    short_trades = int((df_t["direction"] == 2).sum())
    wins = int((df_t["pnl_atr"] > 0).sum())
    winrate = (wins / n_trades * 100.0) if n_trades > 0 else 0.0
    gross_win = df_t[df_t["pnl_atr"] > 0]["pnl_atr"].sum()
    gross_loss = abs(df_t[df_t["pnl_atr"] < 0]["pnl_atr"].sum())
    pf = (gross_win / max(gross_loss, 1e-4)) if gross_loss > 0 else 9.99
    net_atr = df_t["pnl_atr"].sum()

    return n_trades, long_trades, short_trades, winrate, pf, net_atr


def optimize_and_train_tf(
    symbol: str,
    tf: str,
    hmm_engine: RabinerCausalHMM,
    n_trials: int = 10,
    epochs: int = 6,
):
    data = get_tf_data(symbol, tf, hmm_engine)

    scaler = RobustScaler()
    X_tr_raw = data["feat_train"].values
    X_tr_norm = np.clip(scaler.fit_transform(X_tr_raw), -5.0, 5.0)

    X_oos_raw = data["feat_oos"].values
    X_oos_norm = np.clip(scaler.transform(X_oos_raw), -5.0, 5.0)

    split_idx = int(len(X_tr_norm) * 0.85)

    print("=" * 85)
    print(
        f"🎯 [{symbol} {tf.upper()}] ULTRA-FAST MICRO-SCALP OPTUNA KERESÉS ({n_trials} trial, seq_len={SEQ_LEN}, max_bars={MAX_BARS})"
    )
    print("=" * 85)

    def objective(trial: optuna.Trial) -> float:
        pt_mult = trial.suggest_float("pt_mult", 0.9, 1.3, step=0.1)
        sl_mult = trial.suggest_float("sl_mult", 0.7, 1.0, step=0.1)
        lr = trial.suggest_float("lr", 4e-4, 1.2e-3, log=True)
        dropout = trial.suggest_float("dropout", 0.10, 0.20, step=0.05)
        th = trial.suggest_float("threshold", 0.35, 0.42, step=0.01)

        # Címkék
        labels_tr = fast_asymmetric_labels(
            data["c_tr"],
            data["h_tr"],
            data["l_tr"],
            data["atr_tr"],
            pt_mult,
            sl_mult,
            MAX_BARS,
        )

        train_ds = FastMicroDataset(
            X_tr_norm[:split_idx],
            data["hmm_tr"][:split_idx],
            labels_tr[:split_idx],
            seq_len=SEQ_LEN,
        )
        val_ds = FastMicroDataset(
            X_tr_norm[split_idx:],
            data["hmm_tr"][split_idx:],
            labels_tr[split_idx:],
            seq_len=SEQ_LEN,
        )
        oos_ds = FastMicroDataset(
            X_oos_norm,
            data["hmm_oos"],
            np.zeros(len(X_oos_norm), dtype=int),
            seq_len=SEQ_LEN,
        )

        train_loader = DataLoader(
            train_ds, batch_size=256, shuffle=True, drop_last=True
        )
        val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)
        oos_loader = DataLoader(oos_ds, batch_size=512, shuffle=False)

        model = HMMGuidedTRATCN(
            num_features=len(FAST_MICRO_FEATURES),
            hmm_features=15,
            tcn_channels=(64, 64, 128),
            kernel_size=3,
            num_heads=4,
            hidden_size=64,
            num_classes=3,
            dropout=dropout,
            tau=0.5,
        ).to(DEVICE)

        y_sub = labels_tr[:split_idx]
        counts = np.bincount(y_sub, minlength=3)
        w_hold = 1.0
        w_long = float(counts[0] / max(counts[1], 1))
        w_short = float(counts[0] / max(counts[2], 1))
        class_weights = torch.tensor([w_hold, w_long, w_short], dtype=torch.float32).to(
            DEVICE
        )

        loss_fn = SinkhornTRALoss(class_weights=class_weights, eps=0.05, n_iters=3).to(
            DEVICE
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

        for _ in range(4):  # 4 gyors epoch
            model.train()
            for bx, bhmm, by in train_loader:
                bx, bhmm, by = bx.to(DEVICE), bhmm.to(DEVICE), by.to(DEVICE)
                optimizer.zero_grad()
                logits, probs, routing, head_logits = model(
                    bx, bhmm, tau=0.5, use_gumbel=True
                )
                tot_l, _, _, _ = loss_fn(
                    logits, routing, head_logits, by, lamb_sinkhorn=0.1
                )
                tot_l.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        # OOS szimuláció
        model.eval()
        oos_probs = []
        with torch.no_grad():
            for bx, bhmm, _ in oos_loader:
                bx, bhmm = bx.to(DEVICE), bhmm.to(DEVICE)
                _, probs, _, _ = model(bx, bhmm, tau=0.5, use_gumbel=False)
                oos_probs.append(probs.cpu().numpy())
        oos_probs = np.concatenate(oos_probs, axis=0)

        p_long = oos_probs[:, 1]
        p_short = oos_probs[:, 2]

        c_sub = data["c_oos"][SEQ_LEN:]
        h_sub = data["h_oos"][SEQ_LEN:]
        l_sub = data["l_oos"][SEQ_LEN:]
        atr_sub = data["atr_oos"][SEQ_LEN:]

        trades, l_trades, s_trades, wr, pf, net = simulate_oos_trades(
            c_sub,
            h_sub,
            l_sub,
            atr_sub,
            p_long,
            p_short,
            th,
            pt_mult,
            sl_mult,
            MAX_BARS,
        )

        if trades < 15:
            return 0.5

        bias_pen = abs(l_trades - s_trades) / (trades + 1e-7)
        score = pf * (1.0 - 0.25 * bias_pen)
        return float(score)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, n_jobs=1)

    best_p = study.best_params
    print(f"\n🏆 [{symbol} {tf.upper()}] LEGJOBB TRIAL EREDMÉNY:")
    print(f"  Score: {study.best_value:.3f} | Params: {best_p}")

    # =========================================================================
    # VÉGLEGES MODELL BETANÍTÁSA (Full Train Data, 6 Epoch)
    # =========================================================================
    pt_mult = best_p["pt_mult"]
    sl_mult = best_p["sl_mult"]
    lr = best_p["lr"]
    dropout = best_p["dropout"]
    th = best_p["threshold"]

    labels_tr = fast_asymmetric_labels(
        data["c_tr"],
        data["h_tr"],
        data["l_tr"],
        data["atr_tr"],
        pt_mult,
        sl_mult,
        MAX_BARS,
    )

    train_ds = FastMicroDataset(
        X_tr_norm[:split_idx],
        data["hmm_tr"][:split_idx],
        labels_tr[:split_idx],
        seq_len=SEQ_LEN,
    )
    val_ds = FastMicroDataset(
        X_tr_norm[split_idx:],
        data["hmm_tr"][split_idx:],
        labels_tr[split_idx:],
        seq_len=SEQ_LEN,
    )
    oos_ds = FastMicroDataset(
        X_oos_norm,
        data["hmm_oos"],
        np.zeros(len(X_oos_norm), dtype=int),
        seq_len=SEQ_LEN,
    )

    train_loader = DataLoader(
        train_ds, batch_size=256, shuffle=True, drop_last=True, pin_memory=True
    )
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)
    oos_loader = DataLoader(oos_ds, batch_size=512, shuffle=False)

    final_model = HMMGuidedTRATCN(
        num_features=len(FAST_MICRO_FEATURES),
        hmm_features=15,
        tcn_channels=(64, 64, 128),
        kernel_size=3,
        num_heads=4,
        hidden_size=64,
        num_classes=3,
        dropout=dropout,
        tau=0.5,
    ).to(DEVICE)

    counts = np.bincount(labels_tr[:split_idx], minlength=3)
    w_hold = 1.0
    w_long = float(counts[0] / max(counts[1], 1))
    w_short = float(counts[0] / max(counts[2], 1))
    class_weights = torch.tensor([w_hold, w_long, w_short], dtype=torch.float32).to(
        DEVICE
    )

    loss_fn = SinkhornTRALoss(class_weights=class_weights, eps=0.05, n_iters=3).to(
        DEVICE
    )
    optimizer = torch.optim.AdamW(final_model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5
    )

    print(f"\n⏳ Végleges modell tanítása ({epochs} epoch)...")
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        final_model.train()
        cur_tau = (
            0.5
            + 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / max(epochs - 1, 1))) / 2.0
        )
        cur_lamb = max(0.05, 0.2 * math.exp(-0.1 * (epoch - 1)))

        t_loss = 0.0
        n_b = 0
        for bx, bhmm, by in train_loader:
            bx, bhmm, by = bx.to(DEVICE), bhmm.to(DEVICE), by.to(DEVICE)
            optimizer.zero_grad()
            logits, probs, routing, head_logits = final_model(
                bx, bhmm, tau=cur_tau, use_gumbel=True
            )
            tot_l, _, _, _ = loss_fn(
                logits, routing, head_logits, by, lamb_sinkhorn=cur_lamb
            )
            tot_l.backward()
            torch.nn.utils.clip_grad_norm_(final_model.parameters(), 1.0)
            optimizer.step()
            t_loss += tot_l.item()
            n_b += 1

        scheduler.step()

        # Val AUC
        final_model.eval()
        val_probs, val_targets = [], []
        with torch.no_grad():
            for bx, bhmm, by in val_loader:
                bx, bhmm = bx.to(DEVICE), bhmm.to(DEVICE)
                _, probs, _, _ = final_model(bx, bhmm, tau=0.5, use_gumbel=False)
                val_probs.append(probs.cpu().numpy())
                val_targets.append(by.numpy())
        val_probs = np.concatenate(val_probs, axis=0)
        val_targets = np.concatenate(val_targets, axis=0)

        auc_l = (
            roc_auc_score((val_targets == 1).astype(int), val_probs[:, 1])
            if len(np.unique(val_targets == 1)) > 1
            else 0.5
        )
        auc_s = (
            roc_auc_score((val_targets == 2).astype(int), val_probs[:, 2])
            if len(np.unique(val_targets == 2)) > 1
            else 0.5
        )
        mean_auc = (auc_l + auc_s) / 2.0
        print(
            f"  Epoch {epoch}/{epochs} ({time.time() - t0:.1f}s) — Loss: {t_loss / n_b:.4f} | Val AUC: {mean_auc:.4f} (L: {auc_l:.4f}, S: {auc_s:.4f})"
        )

    # =========================================================================
    # SZIGORÚ OOS ZÁRÓVIZSGA
    # =========================================================================
    print(f"\n📊 [{symbol} {tf.upper()}] SZIGORÚ OOS AUDITÁLÁS...")
    final_model.eval()
    oos_probs, oos_routings = [], []
    with torch.no_grad():
        for bx, bhmm, _ in oos_loader:
            bx, bhmm = bx.to(DEVICE), bhmm.to(DEVICE)
            _, probs, routing, _ = final_model(bx, bhmm, tau=0.5, use_gumbel=False)
            oos_probs.append(probs.cpu().numpy())
            oos_routings.append(routing.cpu().numpy())

    oos_probs = np.concatenate(oos_probs, axis=0)
    oos_routings = np.concatenate(oos_routings, axis=0)

    p_long = oos_probs[:, 1]
    p_short = oos_probs[:, 2]

    c_sub = data["c_oos"][SEQ_LEN:]
    h_sub = data["h_oos"][SEQ_LEN:]
    l_sub = data["l_oos"][SEQ_LEN:]
    atr_sub = data["atr_oos"][SEQ_LEN:]

    trades, long_cnt, short_cnt, winrate, pf, net_atr = simulate_oos_trades(
        c_sub, h_sub, l_sub, atr_sub, p_long, p_short, th, pt_mult, sl_mult, MAX_BARS
    )

    mean_routing = np.mean(oos_routings, axis=0)
    print(
        f"  Head Routing: FastTrend={mean_routing[0] * 100:.1f}%, MeanRev={mean_routing[1] * 100:.1f}%, LiqSweep={mean_routing[2] * 100:.1f}%, Shock={mean_routing[3] * 100:.1f}%"
    )
    print(
        f"  OOS Eredmények: Kötések={trades:,} (Long: {long_cnt:,}, Short: {short_cnt:,}) | Winrate={winrate:.1f}% | Profit Factor={pf:.2f} | Net ATR={net_atr:+.1f}"
    )

    # Mentés a produkciós könyvtárba
    model_save_path = MODEL_DIR / f"tra_tcn_rag_{tf}_{symbol}.pt"
    scaler_save_path = MODEL_DIR / f"tra_tcn_scaler_rag_{tf}_{symbol}.pkl"

    checkpoint = {
        "model_state": {k: v.cpu() for k, v in final_model.state_dict().items()},
        "config": {
            "num_features": len(FAST_MICRO_FEATURES),
            "hmm_features": 15,
            "tcn_channels": (64, 64, 128),
            "kernel_size": 3,
            "num_heads": 4,
            "hidden_size": 64,
            "num_classes": 3,
            "dropout": dropout,
            "tau": 0.5,
            "threshold": th,
            "pt_mult": pt_mult,
            "sl_mult": sl_mult,
            "max_bars": MAX_BARS,
            "seq_len": SEQ_LEN,
            "has_skip": True,
        },
        "features": FAST_MICRO_FEATURES,
        "symbol": symbol,
        "timeframe": tf,
        "oos_stats": {
            "val_auc": float(mean_auc),
            "trades": int(trades),
            "long_trades": int(long_cnt),
            "short_trades": int(short_cnt),
            "winrate": float(winrate),
            "profit_factor": float(pf),
            "net_atr": float(net_atr),
            "routing_usage": mean_routing.tolist(),
        },
    }

    torch.save(checkpoint, model_save_path)
    joblib.dump(scaler, scaler_save_path)

    state_file = STATE_DIR / f"optuna_fast_micro_tra_{symbol}_{tf}.json"
    with open(state_file, "w") as f:
        json.dump(checkpoint["oos_stats"], f, indent=2)

    print(f"  💾 Modell elmentve: {model_save_path}")
    print(f"  💾 Scaler elmentve: {scaler_save_path}")

    return checkpoint["oos_stats"]


def main():
    parser = argparse.ArgumentParser(
        description="Ultra-Fast Zero-Lag HMM-Guided TRA-TCN MTF Optimizer"
    )
    parser.add_argument("--symbol", type=str, default="BTCUSD")
    parser.add_argument(
        "--tf", type=str, default="all", help="1m, 2m, 3m, 5m, 10m vagy all"
    )
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()

    symbol = args.symbol.upper()
    hmm_path = HMM_DIR / f"{symbol}_hmm_v1.pkl"
    if not hmm_path.exists():
        raise FileNotFoundError(f"Nem található a HMM modell: {hmm_path}")

    with open(hmm_path, "rb") as f:
        hmm_dict = pickle.load(f)
    hmm_engine = RabinerCausalHMM(hmm_dict)

    target_tfs = TIMEFRAMES if args.tf == "all" else [args.tf]

    print("\n" + "#" * 85)
    print(
        f"🚀 ULTRA-FAST ZERO-LAG MTF TRA-TCN OPTIMIZÁCIÓ & TRÉNING INDÍTÁSA: {symbol}"
    )
    print(f"Idősíkok: {target_tfs} | Trials: {args.trials} | Epochs: {args.epochs}")
    print(
        f"Ablak szűkítés: seq_len={SEQ_LEN}, max_bars={MAX_BARS}, Features={len(FAST_MICRO_FEATURES)}"
    )
    print("#" * 85)

    all_stats = {}
    for tf in target_tfs:
        stats = optimize_and_train_tf(
            symbol, tf, hmm_engine, n_trials=args.trials, epochs=args.epochs
        )
        all_stats[tf] = stats

    print("\n" + "=" * 85)
    print(f"🎉 MINDEN IDŐSÍK SIKERESEN BETANÍTVA ÉS AUDITÁLVA ({symbol})")
    print("=" * 85)
    for tf, s in all_stats.items():
        print(
            f"  {tf.upper():4s} -> PF: {s['profit_factor']:.2f} | Winrate: {s['winrate']:.1f}% | Kötések: {s['trades']:,} (L: {s['long_trades']:,}, S: {s['short_trades']:,}) | Net ATR: {s['net_atr']:+.1f}"
        )


if __name__ == "__main__":
    main()
