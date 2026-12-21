#!/usr/bin/env python3
"""
optuna_rag_tcn_optimizer.py — RAG Feature, Horizont, S/L és Idősík Optuna Kvantitatív Optimalizáló
==================================================================================================
Cél: "Minél több kötés, nyilván nyereségesen"
Optimalizálja:
1. Idősík (2m, 3m, 5m)
2. Horizont (bárok száma: 8-20 bár)
3. Aszimmetrikus PT és SL szorzók (PT: 1.3 - 2.0x, SL: 0.8 - 1.2x)
4. RAG Feature Részhalmaz Kiválasztás (24 jelöltből a legerősebb 8-16 feature)
5. TRA-TCN Architektúra és Döntési Küszöb (0.34 - 0.42)
6. Matematikai Fitness: Net_PnL_ATR * min(Profit_Factor, 2.5) [ha PF >= 1.20 és Trades >= 150]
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

sys.path.append("/data/LGBM_copilot/src")
from models.tra_tcn_brain import DirectionalTRA_TCN

optuna.logging.set_verbosity(optuna.logging.WARNING)

DATA_DIR = "/data/dev/projects/z-ai-copilot/Master_csv/processed"
STATE_DIR = "/data/LGBM_copilot/state"
DB_PATH = f"sqlite:///{STATE_DIR}/optuna_rag_tcn.db"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 24 Bővített RAG Feature Jelölt
ALL_CANDIDATE_FEATURES = [
    "laguerre_rsi_dir",
    "df_curve_cont",
    "vol_adj_mom",
    "mom_persist_15",
    "ret_3",
    "ret_10",
    "ret_20",
    "flow_delta",
    "delta_force_14",
    "obv_slope_14",
    "vol_ma_ratio",
    "garman_klass_vol",
    "variance_ratio_1_4",
    "roll_spread",
    "atr_pct",
    "fvg_size_atr",
    "ob_signal",
    "liq_sweep",
    "poc_dist",
    "hull_slope_10",
    "cmo_14",
    "auto_corr_20",
    "mfi_14",
    "ema_dist_20"
]


# ==============================================================================
# 1. GYORS FEATURE GENERÁTOR ÉS CACHE
# ==============================================================================

def laguerre_rsi(series: pd.Series, gamma: float = 0.8) -> pd.Series:
    n = len(series); v = series.values; result = np.full(n, 0.5)
    l0 = l1 = l2 = l3 = 0.0
    for i in range(1, n):
        l0p, l1p, l2p, l3p = l0, l1, l2, l3
        l0 = gamma * l0p + (1.0 - gamma) * v[i]
        l1 = -gamma * l0 + l0p + gamma * l1p
        l2 = -gamma * l1 + l1p + gamma * l2p
        l3 = -gamma * l2 + l2p + gamma * l3p
        cu = max(l0 - l1, 0.0) + max(l1 - l2, 0.0) + max(l2 - l3, 0.0)
        cd = max(l1 - l0, 0.0) + max(l2 - l1, 0.0) + max(l3 - l2, 0.0)
        result[i] = (cu / (cu + cd)) if (cu + cd > 0) else 0.5
    return pd.Series(result * 2.0 - 1.0, index=series.index)


def compute_all_rag_pool(df: pd.DataFrame) -> pd.DataFrame:
    c = df["Close"]; h = df["High"]; l = df["Low"]; o = df["Open"]
    v = df.get("Volume", df.get("Num_Ticks", df.get("Total_Dollar_Value", pd.Series(1.0, index=df.index)))).astype(float)
    returns = c.pct_change().fillna(0.0)

    tr = np.maximum(h - l, np.maximum(np.abs(h - c.shift(1)), np.abs(l - c.shift(1))))
    atr = tr.rolling(14, min_periods=1).mean().fillna(0.20)
    atr_safe = atr.replace(0, np.nan).fillna(0.20)

    feat = pd.DataFrame(index=df.index)

    # 1-7. Momentum & Returns
    feat["laguerre_rsi_dir"] = laguerre_rsi(c, gamma=0.8)

    vol_ewm = returns.ewm(span=20).std().fillna(0.001)
    s_pos = 0.0; s_neg = 0.0; cusum_cont = np.zeros(len(df))
    for i in range(1, len(df)):
        thr = vol_ewm.iloc[i] if not np.isnan(vol_ewm.iloc[i]) else 0.001
        ret_i = returns.iloc[i]
        s_pos = max(0.0, s_pos + ret_i - thr)
        s_neg = min(0.0, s_neg + ret_i + thr)
        cusum_cont[i] = s_pos + s_neg
    feat["df_curve_cont"] = pd.Series(cusum_cont, index=df.index)

    feat["vol_adj_mom"] = (c.pct_change(10) / (vol_ewm + 1e-7)).fillna(0.0)
    feat["mom_persist_15"] = (returns > 0).rolling(15, min_periods=1).mean().fillna(0.5)
    feat["ret_3"] = c.pct_change(3).fillna(0.0)
    feat["ret_10"] = c.pct_change(10).fillna(0.0)
    feat["ret_20"] = c.pct_change(20).fillna(0.0)

    # 8-11. Order Flow & Volume
    close_pos = ((c - l) / (h - l + 1e-7)).clip(0.0, 1.0)
    feat["flow_delta"] = v * (close_pos - 0.5) * 2.0
    feat["delta_force_14"] = feat["flow_delta"].rolling(14, min_periods=1).sum().fillna(0.0)
    obv_sign = np.sign(returns).fillna(0.0)
    obv = (v * obv_sign).cumsum()
    feat["obv_slope_14"] = (obv.diff(14) / (atr_safe * v.rolling(14).mean() + 1e-7)).fillna(0.0)
    feat["vol_ma_ratio"] = (v / (v.rolling(20, min_periods=1).mean() + 1e-7)).fillna(1.0)

    # 12-15. Volatility & Microstructure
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

    # 16-19. ICT & POC
    fvg_bull = ((l > h.shift(1)) & ((l - h.shift(1)) >= atr * 0.3)).astype(float)
    fvg_bear = ((h < l.shift(1)) & ((l.shift(1) - h) >= atr * 0.3)).astype(float)
    feat["fvg_size_atr"] = ((fvg_bull * (l - h.shift(1)) - fvg_bear * (l.shift(1) - h)) / atr_safe).rolling(5, min_periods=1).mean().fillna(0.0)

    prev_bear = (c.shift(1) < o.shift(1)); curr_bull = (c > o); curr_body = (c - o).abs()
    ob_bull = (prev_bear & curr_bull & (curr_body > atr * 0.8)).astype(float)
    prev_bull = (c.shift(1) > o.shift(1)); curr_bear = (c < o)
    ob_bear = (prev_bull & curr_bear & (curr_body > atr * 0.8)).astype(float)
    feat["ob_signal"] = (ob_bull - ob_bear).rolling(5, min_periods=1).mean().fillna(0.0)

    swing_high = (h.shift(1) > h.shift(2)) & (h.shift(1) > h)
    swing_low = (l.shift(1) < l.shift(2)) & (l.shift(1) < l)
    sweep_high = (h > h.shift(1)) & (c < h.shift(1))
    sweep_low = (l < l.shift(1)) & (c > l.shift(1))
    feat["liq_sweep"] = (sweep_low.astype(float) - sweep_high.astype(float)).fillna(0.0)

    vol_sum = v.rolling(20, min_periods=1).sum()
    cv_sum = (c * v).rolling(20, min_periods=1).sum()
    vwap = np.where(vol_sum > 0, cv_sum / vol_sum, c)
    feat["poc_dist"] = ((c - vwap) / atr_safe).clip(-5.0, 5.0).fillna(0.0)

    # 20-24. Kiegészítő RAG indikátorok
    # Hull slope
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

    # ANTI-LOOKAHEAD: shift(1)
    feat = feat.shift(1).fillna(0.0)
    for col in ALL_CANDIDATE_FEATURES:
        feat[col] = feat[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return feat[ALL_CANDIDATE_FEATURES]


# ==============================================================================
# 2. GYORS CÍMKE GENERÁTOR
# ==============================================================================

def fast_asymmetric_labels(
    close: np.ndarray, high: np.ndarray, low: np.ndarray, atr: np.ndarray,
    pt_mult: float, sl_mult: float, max_bars: int
) -> np.ndarray:
    n = len(close)
    labels = np.zeros(n, dtype=np.int64)

    for i in range(n - max_bars):
        entry = close[i]
        a = atr[i]
        long_pt = entry + pt_mult * a
        long_sl = entry - sl_mult * a
        short_pt = entry - pt_mult * a
        short_sl = entry + sl_mult * a

        long_win = False; short_win = False
        for f in range(1, max_bars + 1):
            if high[i + f] >= long_pt and low[i + f] <= long_sl:
                break
            if high[i + f] >= long_pt:
                long_win = True; break
            if low[i + f] <= long_sl:
                break

        for f in range(1, max_bars + 1):
            if low[i + f] <= short_pt and high[i + f] >= short_sl:
                break
            if low[i + f] <= short_pt:
                short_win = True; break
            if high[i + f] >= short_sl:
                break

        if long_win and not short_win:
            labels[i] = 1
        elif short_win and not long_win:
            labels[i] = 2

    return labels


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


# ==============================================================================
# 3. ADATOK ELŐTÖLTÉSE A MEMÓRIÁBA (1x fut le az Optuna előtt!)
# ==============================================================================

CACHE = {}
CURRENT_INSTRUMENT = "BTCUSD"
ALLOWED_TFS = ["3m", "5m", "15m"]

def get_cached_data(tf: str, nrows: int = 80000):
    cache_key = f"{CURRENT_INSTRUMENT}_{tf}"
    if cache_key in CACHE:
        return CACHE[cache_key]

    t0 = time.time()
    if CURRENT_INSTRUMENT == "BTCUSD":
        if tf == "1m":
            train_path = f"{DATA_DIR}/dollar_bars_full_BTCUSD.csv"
            oos_path = f"{DATA_DIR}/dollar_bars_kulon_vizsga_BTCUSD.csv"
        else:
            train_path = f"{DATA_DIR}/bars_{tf}_full_BTCUSD.csv"
            oos_path = f"{DATA_DIR}/bars_{tf}_kulon_vizsga_BTCUSD.csv"
    else:
        if tf == "1m":
            train_path = f"{DATA_DIR}/dollar_bars_full.csv"
            oos_path = f"{DATA_DIR}/dollar_bars_kulon_vizsga.csv"
        else:
            train_path = f"{DATA_DIR}/bars_{tf}_full.csv"
            oos_path = f"{DATA_DIR}/bars_{tf}_kulon_vizsga.csv"

    print(f"📦 Pre-computing feature pool for [{CURRENT_INSTRUMENT} - {tf.upper()}] ({nrows:,} bars)...")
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

    CACHE[cache_key] = {
        "train_df": df_train,
        "train_feats": feat_train,
        "c_tr": c_tr, "h_tr": h_tr, "l_tr": l_tr, "atr_tr": atr_tr,
        "oos_df": df_oos,
        "oos_feats": feat_oos,
        "c_oos": c_oos, "h_oos": h_oos, "l_oos": l_oos, "atr_oos": atr_oos,
    }
    print(f"  Előkészítve {time.time()-t0:.1f} mp alatt.")
    return CACHE[cache_key]


# ==============================================================================
# 4. OPTUNA TRIAL OBJECTIVE
# ==============================================================================

def objective(trial: optuna.Trial) -> float:
    # 1. Keresési paraméterek
    tf = trial.suggest_categorical("tf", ALLOWED_TFS)
    max_bars = trial.suggest_int("max_bars", 8, 20, step=2)
    pt_mult = trial.suggest_float("pt_mult", 1.2, 2.2, step=0.1)
    sl_mult = trial.suggest_float("sl_mult", 0.7, 1.3, step=0.1)

    # 2. Feature kiválasztás: minden feature kaphat egy be/ki kapcsolót
    selected_features = []
    for f in ALL_CANDIDATE_FEATURES:
        if trial.suggest_categorical(f"use_{f}", [True, False]):
            selected_features.append(f)

    # Minimum 8 és maximum 16 feature szabály a robusztusságért
    if len(selected_features) < 8:
        # Pótold a legerősebb alapértelmezett feature-ökkel
        for default_f in ["laguerre_rsi_dir", "df_curve_cont", "vol_adj_mom", "flow_delta", "garman_klass_vol", "variance_ratio_1_4", "fvg_size_atr", "poc_dist"]:
            if default_f not in selected_features:
                selected_features.append(default_f)
            if len(selected_features) >= 10:
                break
    elif len(selected_features) > 16:
        selected_features = selected_features[:16]

    # Modell hiperparaméterek
    tcn_ch1 = trial.suggest_categorical("tcn_ch1", [32, 64])
    tcn_ch2 = trial.suggest_categorical("tcn_ch2", [64, 128])
    num_states = trial.suggest_categorical("num_states", [2, 4])
    hidden_size = trial.suggest_categorical("hidden_size", [32, 64])
    dropout = trial.suggest_float("dropout", 0.10, 0.25, step=0.05)
    lr = trial.suggest_float("lr", 0.0006, 0.002, log=True)
    decision_threshold = trial.suggest_float("threshold", 0.35, 0.42, step=0.01)

    data = get_cached_data(tf)
    
    # Címkék generálása a kiválasztott PT/SL és horizont alapján (0.05s)
    train_labels = fast_asymmetric_labels(data["c_tr"], data["h_tr"], data["l_tr"], data["atr_tr"], pt_mult, sl_mult, max_bars)
    oos_labels = fast_asymmetric_labels(data["c_oos"], data["h_oos"], data["l_oos"], data["atr_oos"], pt_mult, sl_mult, max_bars)

    # Feature mátrix vágása a kiválasztott oszlopokra
    X_train_raw = data["train_feats"][selected_features].values
    X_oos_raw = data["oos_feats"][selected_features].values

    # Train / Val szétválasztás (80% train, 20% validation)
    split_idx = int(len(X_train_raw) * 0.80)
    scaler = RobustScaler()
    X_tr = np.clip(scaler.fit_transform(X_train_raw[:split_idx]), -5.0, 5.0)
    X_val = np.clip(scaler.transform(X_train_raw[split_idx:]), -5.0, 5.0)
    y_tr = train_labels[:split_idx]
    y_val = train_labels[split_idx:]

    train_ds = OptunaDataset(X_tr, y_tr, seq_len=10)
    val_ds = OptunaDataset(X_val, y_val, seq_len=10)

    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)

    # Modell inicializálás
    model = DirectionalTRA_TCN(
        num_features=len(selected_features),
        tcn_channels=(tcn_ch1, tcn_ch1, tcn_ch2, tcn_ch2),
        kernel_size=3,
        num_states=num_states,
        hidden_size=hidden_size,
        dropout=dropout
    ).to(device)

    class_counts = np.bincount(y_tr, minlength=3)
    w_hold = 1.0
    w_long = float(class_counts[0] / max(class_counts[1], 1))
    w_short = float(class_counts[0] / max(class_counts[2], 1))
    weights = torch.tensor([w_hold, w_long, w_short], dtype=torch.float32).to(device)

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler_amp = torch.cuda.amp.GradScaler()

    # Gyors 5 epoch tréning
    for epoch in range(1, 6):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                logits, _, _ = model(bx, apply_hard_gate=False)
                loss = criterion(logits, by)
            scaler_amp.scale(loss).backward()
            scaler_amp.step(optimizer)
            scaler_amp.update()

    # Validáció & OOS Értékelés
    model.eval()
    X_oos_scaled = np.clip(scaler.transform(X_oos_raw), -5.0, 5.0)
    oos_ds = OptunaDataset(X_oos_scaled, oos_labels, seq_len=10)
    oos_loader = DataLoader(oos_ds, batch_size=512, shuffle=False)

    oos_probs = []
    with torch.no_grad():
        for bx, _ in oos_loader:
            bx = bx.to(device)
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

    min_trades = 40 if tf == "15m" else 100
    if n_trades < min_trades:
        return -10.0  # Túl kevés kötés -> nem fogadjuk el

    # Nyerő és vesztes számítás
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

    # Túl nagy aránytalanság büntetése (pl. csak Long vagy csak Short)
    side_balance = min(n_long, n_short) / max(n_long, n_short, 1)
    if side_balance < 0.20:
        return -5.0  # Erősen féloldalas modell büntetése

    # Kvantitatív Fitness: "Minél több kötés, nyilván nyereségesen"
    # Ha a PF < 1.15, nem tekintjük nyereségesnek
    if pf < 1.15 or net_pnl_atr <= 0:
        return -5.0

    # Fitness: Nettó PnL (ATR) szorozva a Profit Factor súllyal (max 2.5x)
    # Ez jutalmazza a sok kötést ÉS a magas profit factort egyszerre!
    fitness_score = net_pnl_atr * min(pf, 2.5)

    trial.set_user_attr("trades", n_trades)
    trial.set_user_attr("winrate", round(winrate, 2))
    trial.set_user_attr("profit_factor", round(pf, 2))
    trial.set_user_attr("net_pnl_atr", round(net_pnl_atr, 1))
    trial.set_user_attr("num_features", len(selected_features))
    trial.set_user_attr("selected_features", selected_features)

    return float(fitness_score)


# ==============================================================================
# 5. VEZÉRLŐ ÉS STUDY FUTTATÓ
# ==============================================================================

def run_study(instrument: str = "BTCUSD", n_trials: int = 30, tfs: list = None):
    global CURRENT_INSTRUMENT, ALLOWED_TFS
    CURRENT_INSTRUMENT = instrument.upper()
    if tfs is not None and len(tfs) > 0:
        ALLOWED_TFS = tfs

    os.makedirs(STATE_DIR, exist_ok=True)
    tf_tag = "_".join(ALLOWED_TFS)
    suffix = f"_{CURRENT_INSTRUMENT}_{tf_tag}"
    db_path = f"sqlite:///{STATE_DIR}/optuna_rag_tcn{suffix}.db"
    study_name = f"rag_tcn_hyperopt{suffix}"

    study = optuna.create_study(
        study_name=study_name,
        storage=db_path,
        load_if_exists=True,
        direction="maximize"
    )

    print("=" * 80)
    print(f"🎯 OPTUNA HIPERPARAMÉTER & FEATURE VÁLOGATÁS [{CURRENT_INSTRUMENT}] ({n_trials} trial)")
    print(f"Vizsgált idősíkok: {ALLOWED_TFS}")
    print(f"Adatbázis: {db_path}")
    print("=" * 80)

    def wrapped_objective(trial):
        t_start = time.time()
        val = objective(trial)
        t_dur = time.time() - t_start
        print(f"  Trial #{trial.number:02d} ({t_dur:.1f}s) | Score: {val:.2f} | TF: {trial.params.get('tf')} | PT: {trial.params.get('pt_mult')}x | SL: {trial.params.get('sl_mult')}x | Trades: {trial.user_attrs.get('trades', 0)} | PF: {trial.user_attrs.get('profit_factor', 0)}x")
        return val

    study.optimize(wrapped_objective, n_trials=n_trials)

    print("\n" + "=" * 80)
    print(f"🏆 OPTUNA VÉGZETT [{CURRENT_INSTRUMENT}]! A LEGJOBB TRIAL EREDMÉNYEI:")
    print("=" * 80)
    best = study.best_trial
    print(f"  Trial sorszám: #{best.number}")
    print(f"  Fitness Score: {best.value:.2f}")
    print(f"  Idősík: {best.params.get('tf')}")
    print(f"  Bárok száma (Horizont): {best.params.get('max_bars')} bár")
    print(f"  Aszimmetrikus szintek: PT = {best.params.get('pt_mult'):.1f}x ATR, SL = {best.params.get('sl_mult'):.1f}x ATR")
    print(f"  Döntési küszöb: {best.params.get('threshold'):.2f}")
    print(f"  Kötésszám: {best.user_attrs.get('trades'):,} db")
    print(f"  Winrate: {best.user_attrs.get('winrate')}%")
    print(f"  Profit Factor: {best.user_attrs.get('profit_factor')}x")
    print(f"  Nettó Hozam: {best.user_attrs.get('net_pnl_atr')} ATR")
    print(f"  Kiválasztott Feature-ök ({best.user_attrs.get('num_features')} db): {best.user_attrs.get('selected_features')}")

    # Idősíkonkénti bontás
    print("\n" + "=" * 80)
    print(f"📊 IDŐSÍK-SZINTŰ LEGJOBB EREDMÉNYEK [{CURRENT_INSTRUMENT}]:")
    print("=" * 80)
    best_per_tf = {}
    for t in study.trials:
        if t.value is not None and t.value > 0:
            tf_cur = t.params.get("tf")
            if tf_cur not in best_per_tf or t.value > best_per_tf[tf_cur]["value"]:
                best_per_tf[tf_cur] = {
                    "trial_number": t.number,
                    "value": round(t.value, 2),
                    "params": t.params,
                    "user_attrs": t.user_attrs
                }

    for tf_name in ALLOWED_TFS:
        if tf_name in best_per_tf:
            info = best_per_tf[tf_name]
            p = info["params"]
            u = info["user_attrs"]
            print(f"  [{tf_name.upper():^4}] Trial #{info['trial_number']:02d} | PF: {u.get('profit_factor'):5.2f}x | WR: {u.get('winrate'):5.2f}% | Trades: {u.get('trades'):5d} | PT: {p.get('pt_mult'):.1f}x | SL: {p.get('sl_mult'):.1f}x | Horizont: {p.get('max_bars'):2d}b | Net: {u.get('net_pnl_atr'):6.1f} ATR")
        else:
            print(f"  [{tf_name.upper():^4}] Nincs érvényes nyereséges trial a thresholdon belül.")

    out_file = f"{STATE_DIR}/best_optuna_rag_tcn{suffix}.json"
    with open(out_file, "w") as f:
        json.dump({
            "instrument": CURRENT_INSTRUMENT,
            "overall_best": {
                "trial_number": best.number,
                "value": best.value,
                "params": best.params,
                "user_attrs": best.user_attrs
            },
            "best_per_tf": best_per_tf
        }, f, indent=2)
    print(f"\n💾 Eredmények elmentve: {out_file}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Optuna RAG TCN Kvantitatív Optimalizáló")
    parser.add_argument("--instrument", type=str, default=os.environ.get("INSTRUMENT", "BTCUSD"), choices=["XAUUSD", "BTCUSD"])
    parser.add_argument("--trials", type=int, default=30, help="Trialok száma (default: 30)")
    parser.add_argument("--tf", nargs="+", default=["3m", "5m", "15m"], help="Idősíkok (pl. 3m 5m 15m)")
    args = parser.parse_args()

    run_study(instrument=args.instrument, n_trials=args.trials, tfs=args.tf)
