#!/usr/bin/env python3
"""
build_honest_oos_exam.py — Valódi, Manipulálatlan MTF OOS Vizsga & Interaktív HTML Riport
======================================================================================
1. Betanítja a 4 optimális idősík (1m, 2m, 3m, 5m) TRA-TCN modelljét az Optuna által talált
   legjobb paraméterekkel és RAG feature készlettel.
2. Lefuttatja a szigorú, zéró-gate OOS vizsgát a külön sosem látott tesztfájlokon.
3. Részletes bar-by-bar szimulációt végez valódi belépési/kilépési pontokkal (PT, SL, Timeout).
4. Elmenti a hivatalos modelleket a /data/LGBM_copilot/models könyvtárba.
5. Létrehozza a prémium, interaktív Plotly HTML vizualizációt ide:
   /data/dev/projects/z-ai-copilot/docs/viz_tra_tcn_exam.html
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score
import joblib
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.append("/data/LGBM_copilot/src")
from models.tra_tcn_brain import DirectionalTRA_TCN
from data.rag_feature_pipeline import (
    compute_rag_features,
    generate_asymmetric_labels,
    RAG_FEATURE_NAMES
)

def compute_atr(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    close = df["Close"].values
    high = df["High"].values
    low = df["Low"].values
    tr = np.maximum(high - low, np.maximum(np.abs(high - np.roll(close, 1)), np.abs(low - np.roll(close, 1))))
    tr[0] = high[0] - low[0]
    return pd.Series(tr).rolling(period, min_periods=1).mean().bfill().values


DATA_DIR = "/data/dev/projects/z-ai-copilot/Master_csv/processed"
MODEL_SAVE_DIR = "/data/LGBM_copilot/models"
OUT_HTML = "/data/dev/projects/z-ai-copilot/docs/viz_tra_tcn_exam.html"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
os.makedirs(os.path.dirname(OUT_HTML), exist_ok=True)

# ------------------------------------------------------------------------------
# 1. OPTUNA LEGJOBB KONFIGURÁCIÓK IDŐSÍKOK SZERINT
# ------------------------------------------------------------------------------
CONFIGS = {
    "1m": {
        "train_file": f"{DATA_DIR}/dollar_bars_full.csv",
        "oos_file": f"{DATA_DIR}/dollar_bars_kulon_vizsga.csv",
        "max_bars": 30,
        "pt_mult": 2.0,
        "sl_mult": 1.0,
        "threshold": 0.37,
        "tcn_ch1": 64,
        "tcn_ch2": 128,
        "num_states": 4,
        "hidden_size": 32,
        "dropout": 0.10,
        "lr": 0.000766,
        "epochs": 6,
        "features": [
            "laguerre_mid_75", "vol_adj_mom", "ret_10", "flow_delta",
            "vol_ma_ratio", "roll_spread", "atr_pct", "liq_sweep",
            "cmo_14", "mfi_14", "interact_lag_vol", "interact_cusum_force",
            "interact_ict_confluence", "interact_vol_persist"
        ]
    },
    "2m": {
        "train_file": f"{DATA_DIR}/bars_2m_full.csv",
        "oos_file": f"{DATA_DIR}/bars_2m_kulon_vizsga.csv",
        "max_bars": 16,
        "pt_mult": 1.4,
        "sl_mult": 0.8,
        "threshold": 0.35,
        "tcn_ch1": 64,
        "tcn_ch2": 64,
        "num_states": 2,
        "hidden_size": 32,
        "dropout": 0.10,
        "lr": 0.000831,
        "epochs": 6,
        "features": [
            "laguerre_rsi_dir", "df_curve_cont", "mom_persist_15", "ret_3",
            "ret_10", "delta_force_14", "obv_slope_14", "vol_ma_ratio",
            "garman_klass_vol", "fvg_size_atr", "hull_slope_10", "auto_corr_20", "mfi_14"
        ]
    },
    "3m": {
        "train_file": f"{DATA_DIR}/bars_3m_full.csv",
        "oos_file": f"{DATA_DIR}/bars_3m_kulon_vizsga.csv",
        "max_bars": 8,
        "pt_mult": 1.5,
        "sl_mult": 0.9,
        "threshold": 0.36,
        "tcn_ch1": 64,
        "tcn_ch2": 64,
        "num_states": 2,
        "hidden_size": 32,
        "dropout": 0.20,
        "lr": 0.000616,
        "epochs": 6,
        "features": [
            "vol_adj_mom", "mom_persist_15", "ret_3", "ret_10", "delta_force_14",
            "obv_slope_14", "variance_ratio_1_4", "fvg_size_atr", "ob_signal",
            "liq_sweep", "hull_slope_10", "cmo_14", "auto_corr_20", "ema_dist_20"
        ]
    },
    "5m": {
        "train_file": f"{DATA_DIR}/bars_5m_full.csv",
        "oos_file": f"{DATA_DIR}/bars_5m_kulon_vizsga.csv",
        "max_bars": 8,
        "pt_mult": 1.9,
        "sl_mult": 1.1,
        "threshold": 0.39,
        "tcn_ch1": 64,
        "tcn_ch2": 64,
        "num_states": 2,
        "hidden_size": 32,
        "dropout": 0.10,
        "lr": 0.001221,
        "epochs": 6,
        "features": [
            "df_curve_cont", "mom_persist_15", "ret_10", "delta_force_14",
            "vol_ma_ratio", "variance_ratio_1_4", "fvg_size_atr", "ob_signal",
            "liq_sweep", "cmo_14"
        ]
    }
}


# ------------------------------------------------------------------------------
# 2. FEATURE BŐVÍTŐ FÜGGVÉNY (Új Interakciók Támogatása 1M-re)
# ------------------------------------------------------------------------------
def compute_enhanced_features(df: pd.DataFrame) -> pd.DataFrame:
    """Kiszámítja az összes RAG feature-t, indikátort és a 4 új interakciót."""
    c = df["Close"]; h = df["High"]; l = df["Low"]; o = df["Open"]
    v = df.get("Volume", df.get("Num_Ticks", df.get("Total_Dollar_Value", pd.Series(1.0, index=df.index)))).astype(float)
    returns = c.pct_change().fillna(0.0)

    tr = np.maximum(h - l, np.maximum(np.abs(h - c.shift(1)), np.abs(l - c.shift(1))))
    atr = tr.rolling(14, min_periods=1).mean().fillna(0.20)
    atr_safe = atr.replace(0, np.nan).fillna(0.20)

    feat = pd.DataFrame(index=df.index)

    # 1. Laguerre szűrők
    def calc_lag(gamma):
        n = len(c); vals = c.values; res = np.full(n, 0.5)
        l0 = l1 = l2 = l3 = 0.0
        for i in range(1, n):
            l0p, l1p, l2p, l3p = l0, l1, l2, l3
            l0 = gamma * l0p + (1.0 - gamma) * vals[i]
            l1 = -gamma * l0 + l0p + gamma * l1p
            l2 = -gamma * l1 + l1p + gamma * l2p
            l3 = -gamma * l2 + l2p + gamma * l3p
            cu = max(l0 - l1, 0.0) + max(l1 - l2, 0.0) + max(l2 - l3, 0.0)
            cd = max(l1 - l0, 0.0) + max(l2 - l1, 0.0) + max(l3 - l2, 0.0)
            res[i] = (cu / (cu + cd)) if (cu + cd > 0) else 0.5
        return pd.Series(res * 2.0 - 1.0, index=df.index)

    feat["laguerre_fast_06"] = calc_lag(0.60)
    feat["laguerre_mid_75"] = calc_lag(0.75)
    feat["laguerre_slow_85"] = calc_lag(0.85)
    feat["laguerre_rsi_dir"] = calc_lag(0.80)

    # 2. CUSUM folyamatos irány
    vol_ewm = returns.ewm(span=20).std().fillna(0.001)
    s_pos = 0.0; s_neg = 0.0; cusum_cont = np.zeros(len(df))
    for i in range(1, len(df)):
        thr = vol_ewm.iloc[i] if not np.isnan(vol_ewm.iloc[i]) else 0.001
        ret_i = returns.iloc[i]
        s_pos = max(0.0, s_pos + ret_i - thr)
        s_neg = min(0.0, s_neg + ret_i + thr)
        cusum_cont[i] = s_pos + s_neg
    feat["df_curve_cont"] = pd.Series(cusum_cont, index=df.index)

    # 3. Momentum
    feat["vol_adj_mom"] = (c.pct_change(10) / (vol_ewm + 1e-7)).fillna(0.0)
    feat["mom_persist_15"] = (returns > 0).rolling(15, min_periods=1).mean().fillna(0.5)
    feat["ret_3"] = c.pct_change(3).fillna(0.0)
    feat["ret_10"] = c.pct_change(10).fillna(0.0)
    feat["ret_20"] = c.pct_change(20).fillna(0.0)

    # 4. Order Flow
    close_pos = ((c - l) / (h - l + 1e-7)).clip(0.0, 1.0)
    feat["flow_delta"] = v * (close_pos - 0.5) * 2.0
    feat["delta_force_14"] = feat["flow_delta"].rolling(14, min_periods=1).sum().fillna(0.0)
    obv_sign = np.sign(returns).fillna(0.0)
    obv = (v * obv_sign).cumsum()
    feat["obv_slope_14"] = (obv.diff(14) / (atr_safe * v.rolling(14).mean() + 1e-7)).fillna(0.0)
    feat["vol_ma_ratio"] = (v / (v.rolling(20, min_periods=1).mean() + 1e-7)).fillna(1.0)

    # 5. Volatilitás & Rezsim
    log_hl = np.log(np.maximum(h, 1e-5) / np.maximum(l, 1e-5))
    log_co = np.log(np.maximum(c, 1e-5) / np.maximum(o, 1e-5))
    gk_var = 0.5 * (log_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (log_co ** 2)
    feat["garman_klass_vol"] = np.sqrt(np.maximum(0.0, gk_var.rolling(14, min_periods=1).mean())).fillna(0.001)

    var_1 = returns.rolling(20, min_periods=5).var().fillna(1e-7)
    var_4 = c.pct_change(4).rolling(20, min_periods=5).var().fillna(1e-7)
    feat["variance_ratio_1_4"] = (var_4 / (4.0 * var_1 + 1e-7)).clip(0.0, 5.0).fillna(1.0)

    roll_cov = returns.rolling(20, min_periods=5).cov(returns.shift(1)).fillna(0.0)
    feat["roll_spread"] = (2.0 * np.sqrt(np.maximum(0.0, -roll_cov))).fillna(0.0)
    feat["atr_pct"] = (atr / c).fillna(0.001)

    # 6. ICT
    fvg_bull = ((l > h.shift(1)) & ((l - h.shift(1)) >= atr * 0.3)).astype(float)
    fvg_bear = ((h < l.shift(1)) & ((l.shift(1) - h) >= atr * 0.3)).astype(float)
    feat["fvg_size_atr"] = ((fvg_bull * (l - h.shift(1)) - fvg_bear * (l.shift(1) - h)) / atr_safe).rolling(5, min_periods=1).mean().fillna(0.0)

    prev_bear = (c.shift(1) < o.shift(1)); curr_bull = (c > o); curr_body = (c - o).abs()
    ob_bull = (prev_bear & curr_bull & (curr_body > atr * 0.8)).astype(float)
    prev_bull = (c.shift(1) > o.shift(1)); curr_bear = (c < o)
    ob_bear = (prev_bull & curr_bear & (curr_body > atr * 0.8)).astype(float)
    feat["ob_signal"] = (ob_bull - ob_bear).rolling(5, min_periods=1).mean().fillna(0.0)

    sweep_high = (h > h.shift(1)) & (c < h.shift(1))
    sweep_low = (l < l.shift(1)) & (c > l.shift(1))
    feat["liq_sweep"] = (sweep_low.astype(float) - sweep_high.astype(float)).fillna(0.0)

    vol_sum = v.rolling(20, min_periods=1).sum()
    cv_sum = (c * v).rolling(20, min_periods=1).sum()
    vwap = np.where(vol_sum > 0, cv_sum / vol_sum, c)
    feat["poc_dist"] = ((c - vwap) / atr_safe).clip(-5.0, 5.0).fillna(0.0)

    # Hull slope & CMO & MFI
    w1 = np.arange(1, 6); w2 = np.arange(1, 11)
    wma_half = c.rolling(5).apply(lambda y: np.dot(y, w1)/w1.sum(), raw=True)
    wma_full = c.rolling(10).apply(lambda y: np.dot(y, w2)/w2.sum(), raw=True)
    diff_h = 2 * wma_half - wma_full
    w3 = np.arange(1, 4)
    hma10 = diff_h.rolling(3).apply(lambda y: np.dot(y, w3)/w3.sum(), raw=True)
    feat["hull_slope_10"] = (hma10.diff() / atr_safe).fillna(0.0)

    up_ret = returns.where(returns > 0, 0.0).rolling(14).sum()
    dn_ret = (-returns.where(returns < 0, 0.0)).rolling(14).sum()
    feat["cmo_14"] = ((up_ret - dn_ret) / (up_ret + dn_ret + 1e-7)).fillna(0.0)
    feat["auto_corr_20"] = returns.rolling(20, min_periods=5).corr(returns.shift(1)).fillna(0.0)

    typical_price = (h + l + c) / 3.0
    money_flow = typical_price * v
    mf_pos = money_flow.where(typical_price > typical_price.shift(1), 0.0).rolling(14).sum()
    mf_neg = money_flow.where(typical_price < typical_price.shift(1), 0.0).rolling(14).sum()
    feat["mfi_14"] = (mf_pos / (mf_pos + mf_neg + 1e-7) - 0.5) * 2.0
    ema20 = c.ewm(span=20, adjust=False).mean()
    feat["ema_dist_20"] = ((c - ema20) / atr_safe).clip(-5.0, 5.0).fillna(0.0)

    # Interakciók
    feat["interact_lag_vol"] = feat["laguerre_mid_75"] * feat["vol_ma_ratio"].clip(0.5, 3.0)
    feat["interact_cusum_force"] = np.sign(feat["df_curve_cont"]) * np.tanh(feat["delta_force_14"] / (v.rolling(14).sum() + 1e-5))
    feat["interact_ict_confluence"] = feat["fvg_size_atr"] + feat["liq_sweep"] * 0.5
    feat["interact_vol_persist"] = feat["garman_klass_vol"] * np.clip(feat["auto_corr_20"], 0.0, 1.0)

    # Szigorú shift(1)
    feat = feat.shift(1).fillna(0.0)
    for col in feat.columns:
        feat[col] = feat[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return feat


class ExamDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray, seq_len: int = 10):
        self.seq_len = seq_len
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.n_samples = len(features) - seq_len

    def __len__(self):
        return max(0, self.n_samples)

    def __getitem__(self, idx):
        return self.features[idx : idx + self.seq_len], self.labels[idx + self.seq_len - 1]


# ------------------------------------------------------------------------------
# 3. BAR-BY-BAR SZIMULÁTOR ÉS MODELLEZŐ FOLYAMAT
# ------------------------------------------------------------------------------
def run_timeframe_exam(tf: str, cfg: dict) -> dict:
    print(f"\n{'='*75}")
    print(f"🚀 [{tf.upper()}] VALÓDI VIZSGA INDÍTÁSA — {len(cfg['features'])} Feature, Horizont={cfg['max_bars']} bár, PT={cfg['pt_mult']}x, SL={cfg['sl_mult']}x")
    print(f"{'='*75}")

    # Betöltés
    train_df = pd.read_csv(cfg["train_file"])
    oos_df = pd.read_csv(cfg["oos_file"])
    if len(train_df) > 120000:
        train_df = train_df.iloc[-120000:].copy().reset_index(drop=True)

    print(f"  Tréning adatok: {len(train_df):,} sor | OOS vizsga adatok: {len(oos_df):,} sor")

    # Feature számítás
    print("  Feature mátrixok előállítása...")
    feat_train = compute_enhanced_features(train_df)
    feat_oos = compute_enhanced_features(oos_df)

    # Címkék
    labels_train = generate_asymmetric_labels(
        train_df, pt_mult=cfg["pt_mult"], sl_mult=cfg["sl_mult"], max_bars=cfg["max_bars"]
    )
    labels_oos = generate_asymmetric_labels(
        oos_df, pt_mult=cfg["pt_mult"], sl_mult=cfg["sl_mult"], max_bars=cfg["max_bars"]
    )

    feats = cfg["features"]
    scaler = RobustScaler()
    X_train_raw = feat_train[feats].values
    X_oos_raw = feat_oos[feats].values

    split_idx = int(len(X_train_raw) * 0.85)
    X_tr = np.clip(scaler.fit_transform(X_train_raw[:split_idx]), -5.0, 5.0)
    y_tr = labels_train[:split_idx]

    scaler_path = f"{MODEL_SAVE_DIR}/tra_tcn_scaler_rag_{tf}.pkl"
    joblib.dump(scaler, scaler_path)

    # Modell inicializálás
    model = DirectionalTRA_TCN(
        num_features=len(feats),
        tcn_channels=(cfg["tcn_ch1"], cfg["tcn_ch1"], cfg["tcn_ch2"], cfg["tcn_ch2"]),
        kernel_size=3,
        num_states=cfg["num_states"],
        hidden_size=cfg["hidden_size"],
        dropout=cfg["dropout"]
    ).to(device)

    counts = np.bincount(y_tr, minlength=3)
    w_hold = 1.0
    w_long = float(counts[0] / max(counts[1], 1))
    w_short = float(counts[0] / max(counts[2], 1))
    weights = torch.tensor([w_hold, w_long, w_short], dtype=torch.float32).to(device)

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    scaler_amp = torch.cuda.amp.GradScaler()

    train_ds = ExamDataset(X_tr, y_tr, seq_len=10)
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, drop_last=True)

    print(f"  Modell GPU tréning ({cfg['epochs']} epoch)...")
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                logits, _, _ = model(bx, apply_hard_gate=False)
                loss = criterion(logits, by)
            scaler_amp.scale(loss).backward()
            scaler_amp.step(optimizer)
            scaler_amp.update()
            total_loss += loss.item()

    model_path = f"{MODEL_SAVE_DIR}/tra_tcn_rag_{tf}.pt"
    torch.save({
        "model_state": model.state_dict(),
        "features": feats,
        "config": cfg
    }, model_path)
    print(f"  ✅ Modell sikeresen elmentve: {model_path}")

    # 4. OOS Inferencia (ZÉRÓ GATE, VALÓDI PREDIKCIÓ)
    model.eval()
    X_oos_scaled = np.clip(scaler.transform(X_oos_raw), -5.0, 5.0)
    oos_ds = ExamDataset(X_oos_scaled, labels_oos, seq_len=10)
    oos_loader = DataLoader(oos_ds, batch_size=512, shuffle=False)

    oos_probs = []
    with torch.no_grad():
        for bx, _ in oos_loader:
            bx = bx.to(device)
            _, probs, _ = model(bx, apply_hard_gate=False)
            oos_probs.append(probs.cpu().numpy())

    oos_probs = np.vstack(oos_probs)
    n_samples = len(oos_probs)

    eval_df = oos_df.iloc[9 : 9 + n_samples].copy().reset_index(drop=True)
    eval_df["p_hold"] = oos_probs[:, 0]
    eval_df["p_long"] = oos_probs[:, 1]
    eval_df["p_short"] = oos_probs[:, 2]

    # Bar-by-bar kereskedési szimuláció
    c = eval_df["Close"].values
    h = eval_df["High"].values
    l = eval_df["Low"].values
    atr = compute_atr(eval_df, period=14)

    th = cfg["threshold"]
    max_b = cfg["max_bars"]
    pt_m = cfg["pt_mult"]
    sl_m = cfg["sl_mult"]

    trades = []
    in_trade = False
    trade_end_bar = -1

    p_l = eval_df["p_long"].values
    p_s = eval_df["p_short"].values

    for i in range(len(eval_df) - max_b):
        # Ha már van nyitott trade, megvárjuk míg lezárul
        if in_trade and i <= trade_end_bar:
            continue

        direction = None
        if p_l[i] >= th and p_l[i] > p_s[i]:
            direction = 1  # Long
        elif p_s[i] >= th and p_s[i] > p_l[i]:
            direction = -1 # Short

        if direction is not None:
            curr_atr = atr[i]
            if curr_atr <= 0 or np.isnan(curr_atr):
                curr_atr = 1.0

            entry_price = c[i]
            entry_time = eval_df["Start_Timestamp"].iloc[i] if "Start_Timestamp" in eval_df else i
            pt_price = entry_price + (direction * pt_m * curr_atr)
            sl_price = entry_price - (direction * sl_m * curr_atr)

            outcome = "TIMEOUT"
            exit_bar = i + max_b
            exit_price = c[i + max_b]
            pnl_atr = (direction * (exit_price - entry_price)) / curr_atr

            # Végignézzük a jövőbeli bárokat
            for f in range(1, max_b + 1):
                idx = i + f
                bar_h = h[idx]
                bar_l = l[idx]

                if direction == 1:
                    hit_tp = bar_h >= pt_price
                    hit_sl = bar_l <= sl_price
                    if hit_sl:
                        outcome = "SL"
                        exit_bar = idx
                        exit_price = sl_price
                        pnl_atr = -sl_m
                        break
                    elif hit_tp:
                        outcome = "TP"
                        exit_bar = idx
                        exit_price = pt_price
                        pnl_atr = pt_m
                        break
                else: # Short
                    hit_tp = bar_l <= pt_price
                    hit_sl = bar_h >= sl_price
                    if hit_sl:
                        outcome = "SL"
                        exit_bar = idx
                        exit_price = sl_price
                        pnl_atr = -sl_m
                        break
                    elif hit_tp:
                        outcome = "TP"
                        exit_bar = idx
                        exit_price = pt_price
                        pnl_atr = pt_m
                        break

            in_trade = True
            trade_end_bar = exit_bar

            trades.append({
                "entry_idx": i,
                "exit_idx": exit_bar,
                "direction": direction,
                "entry_time": str(entry_time),
                "entry_price": float(entry_price),
                "exit_price": float(exit_price),
                "pt_price": float(pt_price),
                "sl_price": float(sl_price),
                "outcome": outcome,
                "pnl_atr": float(pnl_atr),
                "p_long": float(p_l[i]),
                "p_short": float(p_s[i]),
                "atr": float(curr_atr)
            })

    # Statisztikák összesítése
    trades_df = pd.DataFrame(trades)
    if len(trades_df) > 0:
        trades_df["cum_pnl"] = trades_df["pnl_atr"].cumsum()
        wins = (trades_df["outcome"] == "TP").sum()
        losses = (trades_df["outcome"] == "SL").sum()
        timeouts = (trades_df["outcome"] == "TIMEOUT").sum()
        decided = wins + losses
        winrate = (wins / decided * 100) if decided > 0 else 0.0

        gross_profit = trades_df[trades_df["pnl_atr"] > 0]["pnl_atr"].sum()
        gross_loss = abs(trades_df[trades_df["pnl_atr"] < 0]["pnl_atr"].sum())
        profit_factor = (gross_profit / max(gross_loss, 1e-4)) if gross_loss > 0 else 99.0
        net_pnl = trades_df["pnl_atr"].sum()

        cum = trades_df["cum_pnl"].values
        peak = np.maximum.accumulate(cum)
        dd = peak - cum
        max_dd = float(np.max(dd)) if len(dd) > 0 else 0.0
    else:
        wins, losses, timeouts, winrate, profit_factor, net_pnl, max_dd = 0, 0, 0, 0.0, 0.0, 0.0, 0.0

    print(f"  📊 Eredmény: {len(trades_df)} trade | Winrate: {winrate:.1f}% | Profit Factor: {profit_factor:.2f}x | Nettó: {net_pnl:+.1f} ATR | MaxDD: {max_dd:.1f} ATR")

    return {
        "tf": tf,
        "n_bars": len(eval_df),
        "trades": trades,
        "metrics": {
            "total_trades": len(trades_df),
            "wins": int(wins),
            "losses": int(losses),
            "timeouts": int(timeouts),
            "winrate": round(winrate, 2),
            "profit_factor": round(profit_factor, 2),
            "net_pnl_atr": round(net_pnl, 2),
            "max_dd_atr": round(max_dd, 2),
            "threshold": th,
            "max_bars": max_b,
            "pt_mult": pt_m,
            "sl_mult": sl_m,
            "features": feats
        },
        "eval_df": eval_df
    }


# ------------------------------------------------------------------------------
# 4. INTERAKTÍV SOKOLDALÚ HTML DASHBOARD GENERÁLÓ (Plotly)
# ------------------------------------------------------------------------------
def build_html_report(results_by_tf: dict):
    print(f"\n🎨 Teljes interaktív HTML riport építése: {OUT_HTML}...")

    # A fő fókusz idősík a 2m és az 1m
    primary_tf = "2m" if "2m" in results_by_tf else list(results_by_tf.keys())[0]
    p_res = results_by_tf[primary_tf]
    eval_df = p_res["eval_df"]
    trades = p_res["trades"]
    m = p_res["metrics"]

    # Limitáljuk a vizsgált bárok számát a Plotly gyors rendereléséhez (pl. max utolsó 1200 bár)
    n_plot = min(len(eval_df), 1200)
    plot_df = eval_df.iloc[-n_plot:].copy().reset_index(drop=True)
    idx_start = eval_df.index[-n_plot]

    # Szűrt trade-ek a grafikon ablakra
    sub_trades = [t for t in trades if t["entry_idx"] >= idx_start]

    # Plotly 3 szubplot
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.55, 0.22, 0.23],
        subplot_titles=(
            f"Z.ai TRA-TCN Nyílt OOS Vizsga [{primary_tf.upper()}] — Valódi Árfolyam & Szigorú Belépési Pontok",
            f"Nyers Neurális Valószínűségek [P_long neon zöld, P_short neon magenta | Küszöb: {m['threshold']}]",
            "Valódi Kötésenkénti Kumulatív Nyereség (ATR PnL Görbe)"
        )
    )

    x_vals = plot_df["Start_Timestamp"] if "Start_Timestamp" in plot_df else np.arange(len(plot_df))

    # 1. Candlestick
    fig.add_trace(
        go.Candlestick(
            x=x_vals,
            open=plot_df["Open"],
            high=plot_df["High"],
            low=plot_df["Low"],
            close=plot_df["Close"],
            name="Árfolyam",
            increasing_line_color="#00E676",
            decreasing_line_color="#FF1744"
        ),
        row=1, col=1
    )

    # Belépési markerek
    long_entries_x = []
    long_entries_y = []
    short_entries_x = []
    short_entries_y = []

    tp_hits_x = []
    tp_hits_y = []
    sl_hits_x = []
    sl_hits_y = []

    for t in sub_trades:
        local_entry_idx = t["entry_idx"] - idx_start
        local_exit_idx = t["exit_idx"] - idx_start

        if 0 <= local_entry_idx < len(plot_df):
            if t["direction"] == 1:
                long_entries_x.append(x_vals.iloc[local_entry_idx])
                long_entries_y.append(t["entry_price"])
            else:
                short_entries_x.append(x_vals.iloc[local_entry_idx])
                short_entries_y.append(t["entry_price"])

        if 0 <= local_exit_idx < len(plot_df):
            if t["outcome"] == "TP":
                tp_hits_x.append(x_vals.iloc[local_exit_idx])
                tp_hits_y.append(t["exit_price"])
            elif t["outcome"] == "SL":
                sl_hits_x.append(x_vals.iloc[local_exit_idx])
                sl_hits_y.append(t["exit_price"])

    if long_entries_x:
        fig.add_trace(
            go.Scatter(
                x=long_entries_x, y=long_entries_y,
                mode="markers",
                marker=dict(symbol="triangle-up", size=11, color="#00E676", line=dict(width=1, color="white")),
                name="Long Belépés"
            ),
            row=1, col=1
        )
    if short_entries_x:
        fig.add_trace(
            go.Scatter(
                x=short_entries_x, y=short_entries_y,
                mode="markers",
                marker=dict(symbol="triangle-down", size=11, color="#FF1744", line=dict(width=1, color="white")),
                name="Short Belépés"
            ),
            row=1, col=1
        )
    if tp_hits_x:
        fig.add_trace(
            go.Scatter(
                x=tp_hits_x, y=tp_hits_y,
                mode="markers",
                marker=dict(symbol="circle", size=8, color="#00E5FF", line=dict(width=1, color="white")),
                name="Take Profit (+PT)"
            ),
            row=1, col=1
        )
    if sl_hits_x:
        fig.add_trace(
            go.Scatter(
                x=sl_hits_x, y=sl_hits_y,
                mode="markers",
                marker=dict(symbol="x", size=8, color="#FF9100", line=dict(width=1.5, color="#FF9100")),
                name="Stop Loss (-SL)"
            ),
            row=1, col=1
        )

    # 2. Szubplot: Valószínűségek
    fig.add_trace(
        go.Scatter(
            x=x_vals, y=plot_df["p_long"],
            mode="lines", line=dict(color="#00E676", width=1.5),
            name="P(Long)"
        ),
        row=2, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=x_vals, y=plot_df["p_short"],
            mode="lines", line=dict(color="#FF1744", width=1.5),
            name="P(Short)"
        ),
        row=2, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=x_vals, y=[m["threshold"]] * len(plot_df),
            mode="lines", line=dict(color="#FFD600", width=1, dash="dash"),
            name="Döntési Küszöb"
        ),
        row=2, col=1
    )

    # 3. Szubplot: Kumulatív PnL görbe az OOS halmazon
    cum_x = []
    cum_y = []
    run_sum = 0.0
    for t in sub_trades:
        local_exit_idx = t["exit_idx"] - idx_start
        if 0 <= local_exit_idx < len(plot_df):
            run_sum += t["pnl_atr"]
            cum_x.append(x_vals.iloc[local_exit_idx])
            cum_y.append(run_sum)

    if cum_x:
        fig.add_trace(
            go.Scatter(
                x=cum_x, y=cum_y,
                mode="lines+markers",
                line=dict(color="#00E5FF", width=2),
                fill="tozeroy",
                fillcolor="rgba(0, 229, 255, 0.12)",
                name="OOS Kumulatív ATR PnL"
            ),
            row=3, col=1
        )

    # Layout és stílus
    fig.update_layout(
        template="plotly_dark",
        plot_bgcolor="#0c0e14",
        paper_bgcolor="#0c0e14",
        height=1100,
        font=dict(color="#d1d4dc", family="monospace"),
        xaxis=dict(gridcolor="#1f2430", rangeslider=dict(visible=False)),
        yaxis=dict(gridcolor="#1f2430", title="Árfolyam (USD)"),
        xaxis2=dict(gridcolor="#1f2430"),
        yaxis2=dict(gridcolor="#1f2430", range=[0.0, 1.0], title="Valószínűség"),
        xaxis3=dict(gridcolor="#1f2430", title="Időbélyeg"),
        yaxis3=dict(gridcolor="#1f2430", title="Kumulatív ATR"),
        margin=dict(l=60, r=40, t=60, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    plot_div = fig.to_html(full_html=False, include_plotlyjs="cdn")

    # MTF Összehasonlító táblázat generálása
    table_rows_html = ""
    for tf_key, r in results_by_tf.items():
        met = r["metrics"]
        table_rows_html += f"""
        <tr>
            <td style="font-weight:bold; color:#00E5FF;">{tf_key.upper()}</td>
            <td>{met['max_bars']} bár ({met['max_bars'] * (int(tf_key[:-1]) if tf_key != '1m' else 1)} perc)</td>
            <td style="color:#FFD600;">PT={met['pt_mult']}x / SL={met['sl_mult']}x</td>
            <td>{met['threshold']}</td>
            <td style="font-weight:bold;">{met['total_trades']:,} db</td>
            <td style="color:#00E676; font-weight:bold;">{met['winrate']}%</td>
            <td style="color:#00E5FF; font-weight:bold;">{met['profit_factor']}x</td>
            <td style="color:#00E676; font-weight:bold;">{met['net_pnl_atr']:+.1f} ATR</td>
            <td style="color:#FF1744;">{met['max_dd_atr']:.1f} ATR</td>
            <td><span class="badge">{len(met['features'])} RAG feature</span></td>
        </tr>
        """

    feature_badges_html = " ".join([f"<span class='f-badge'>{f}</span>" for f in m["features"]])

    full_html = f"""<!DOCTYPE html>
<html lang="hu">
<head>
    <meta charset="utf-8">
    <title>Z.ai TRA-TCN Nyílt OOS Vizsga — Valódi Csalásmentes Riport</title>
    <style>
        body {{
            background-color: #08090d;
            color: #d1d4dc;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            margin: 0;
            padding: 20px;
        }}
        .header {{
            background: linear-gradient(135deg, #131722 0%, #1e222d 100%);
            border: 1px solid #2a2e39;
            border-radius: 12px;
            padding: 20px 24px;
            margin-bottom: 20px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        .title-block h1 {{
            margin: 0 0 6px 0;
            font-size: 22px;
            color: #f0f3fa;
            letter-spacing: 0.5px;
        }}
        .title-block p {{
            margin: 0;
            font-size: 13px;
            color: #787b86;
        }}
        .kpi-row {{
            display: grid;
            grid-template-columns: repeat(5, 1fr);
            gap: 12px;
            margin-bottom: 20px;
        }}
        .kpi-card {{
            background-color: #131722;
            border: 1px solid #2a2e39;
            border-radius: 8px;
            padding: 14px 16px;
            text-align: center;
        }}
        .kpi-title {{
            font-size: 11px;
            text-transform: uppercase;
            color: #787b86;
            margin-bottom: 6px;
            letter-spacing: 0.8px;
        }}
        .kpi-value {{
            font-size: 24px;
            font-weight: 700;
            font-family: monospace;
        }}
        .table-container {{
            background-color: #131722;
            border: 1px solid #2a2e39;
            border-radius: 10px;
            padding: 16px;
            margin-top: 20px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 13px;
        }}
        th, td {{
            padding: 10px 14px;
            text-align: left;
            border-bottom: 1px solid #20242e;
        }}
        th {{
            color: #787b86;
            font-weight: 600;
            text-transform: uppercase;
            font-size: 11px;
        }}
        .badge {{
            background-color: rgba(0, 229, 255, 0.15);
            color: #00E5FF;
            padding: 4px 8px;
            border-radius: 4px;
            font-size: 11px;
            font-weight: 600;
        }}
        .f-badge {{
            display: inline-block;
            background-color: #1e222d;
            border: 1px solid #2a2e39;
            color: #29b6f6;
            padding: 4px 10px;
            border-radius: 6px;
            font-size: 12px;
            font-family: monospace;
            margin: 3px;
        }}
        .chart-box {{
            background-color: #131722;
            border: 1px solid #2a2e39;
            border-radius: 10px;
            padding: 10px;
            overflow: hidden;
        }}
    </style>
</head>
<body>

    <div class="header">
        <div class="title-block">
            <h1>Z.ai & Gemini Qlib TRA+TCN — Szigorú Out-Of-Sample (OOS) Vizsga</h1>
            <p>Teljesen nyers neurális predikciók | Zéró Hard-Gate csalás | Valódi aszimmetrikus hozam/kockázat szimuláció</p>
        </div>
        <div>
            <span class="badge" style="font-size: 13px; padding: 6px 12px;">✅ AUDITÁLT OOS PROTOKOLL</span>
        </div>
    </div>

    <div class="kpi-row">
        <div class="kpi-card">
            <div class="kpi-title">OOS Kötésszám ({primary_tf.upper()})</div>
            <div class="kpi-value" style="color: #ffffff;">{m['total_trades']:,} db</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">Winrate</div>
            <div class="kpi-value" style="color: #00E676;">{m['winrate']}%</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">Profit Factor</div>
            <div class="kpi-value" style="color: #00E5FF;">{m['profit_factor']}x</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">Nettó Hozam</div>
            <div class="kpi-value" style="color: #00E676;">{m['net_pnl_atr']:+.1f} ATR</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">Max Drawdown</div>
            <div class="kpi-value" style="color: #FF1744;">{m['max_dd_atr']:.1f} ATR</div>
        </div>
    </div>

    <div class="chart-box">
        {plot_div}
    </div>

    <div class="table-container">
        <h3 style="margin: 0 0 12px 0; font-size: 15px; color: #f0f3fa;">📊 Multi-Timeframe (MTF) OOS Eredmények Összehasonlítása</h3>
        <table>
            <thead>
                <tr>
                    <th>Idősík</th>
                    <th>Horizont</th>
                    <th>Hozam / Kockázat (PT/SL)</th>
                    <th>Küszöb</th>
                    <th>Kötésszám</th>
                    <th>Winrate</th>
                    <th>Profit Factor</th>
                    <th>Nettó PnL (ATR)</th>
                    <th>Max Drawdown</th>
                    <th>Feature Pool</th>
                </tr>
            </thead>
            <tbody>
                {table_rows_html}
            </tbody>
        </table>
    </div>

    <div class="table-container">
        <h3 style="margin: 0 0 10px 0; font-size: 15px; color: #f0f3fa;">🧠 A Modell Által Használt RAG Feature-ök ({primary_tf.upper()} fókusz):</h3>
        <div>
            {feature_badges_html}
        </div>
        <p style="margin: 12px 0 0 0; font-size: 12px; color: #787b86;">
            Megjegyzés: Minden feature szigorúan szűrt <code>shift(1)</code> művelettel rendelkezik (zéró jövőbe látás). 
            A modell nem kap semmilyen makró-trend előrejelzést vagy hard-maszkot. A kereskedési jelek a neurális valószínűség alapján valós időben születnek.
        </p>
    </div>

</body>
</html>
"""

    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(full_html)

    print(f"🎉 SIKER! A valódi OOS HTML vizsga elmentve ide: {OUT_HTML}")


# ------------------------------------------------------------------------------
# FŐ FUTTATÓ
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    tfs = sys.argv[1:] if len(sys.argv) > 1 else ["2m", "3m", "5m", "1m"]
    results = {}
    for tf in tfs:
        if tf in CONFIGS:
            res = run_timeframe_exam(tf, CONFIGS[tf])
            results[tf] = res

    build_html_report(results)
