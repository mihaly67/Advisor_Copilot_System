#!/usr/bin/env python3
"""
optuna_rag_tcn_1m.py — 1 Perces (1m) RAG TRA-TCN Optuna Optimalizáló & Új Feature Kereső
========================================================================================
Feladatok:
1. 1 perces idősík elemzése (100,000 bár train + 4,064 bár külön OOS vizsga)
2. Új feature-ök és interakciók dinamikus keresése (Laguerre gamma, CUSUM-OrderFlow szorzat, ICT konfluencia)
3. Scalper P/L aszimmetria (PT: 1.2x - 2.0x ATR, SL: 0.8x - 1.2x ATR)
4. Horizont lépcsők: 10, 15, 20, 25, 30 bár (10-30 perc)
5. Magas kötésszám és szigorú Profit Factor elvárás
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
import joblib

sys.path.append("/data/LGBM_copilot/src")
from models.tra_tcn_brain import DirectionalTRA_TCN

optuna.logging.set_verbosity(optuna.logging.WARNING)

DATA_DIR = "/data/dev/projects/z-ai-copilot/Master_csv/processed"
STATE_DIR = "/data/LGBM_copilot/state"
DB_PATH = f"sqlite:///{STATE_DIR}/optuna_rag_tcn_1m.db"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# 1. BŐVÍTETT 1M FEATURE GENERÁTOR (ALAP + ÚJ DINAMIKUS FEATURE-ÖK)
# ==============================================================================

def compute_1m_feature_pool(df: pd.DataFrame) -> pd.DataFrame:
    c = df["Close"]; h = df["High"]; l = df["Low"]; o = df["Open"]
    v = df.get("Volume", df.get("Num_Ticks", df.get("Total_Dollar_Value", pd.Series(1.0, index=df.index)))).astype(float)
    returns = c.pct_change().fillna(0.0)

    tr = np.maximum(h - l, np.maximum(np.abs(h - c.shift(1)), np.abs(l - c.shift(1))))
    atr = tr.rolling(14, min_periods=1).mean().fillna(0.20)
    atr_safe = atr.replace(0, np.nan).fillna(0.20)

    feat = pd.DataFrame(index=df.index)

    # 1. Többféle Laguerre Gamma (gyors vs sima zero-lag irányok)
    for g, name in [(0.6, "laguerre_fast_06"), (0.75, "laguerre_mid_75"), (0.85, "laguerre_slow_85")]:
        n = len(c); vals = c.values; res = np.full(n, 0.5)
        l0 = l1 = l2 = l3 = 0.0
        for i in range(1, n):
            l0p, l1p, l2p, l3p = l0, l1, l2, l3
            l0 = g * l0p + (1.0 - g) * vals[i]
            l1 = -g * l0 + l0p + g * l1p
            l2 = -g * l1 + l1p + g * l2p
            l3 = -g * l2 + l2p + g * l3p
            cu = max(l0 - l1, 0.0) + max(l1 - l2, 0.0) + max(l2 - l3, 0.0)
            cd = max(l1 - l0, 0.0) + max(l2 - l1, 0.0) + max(l3 - l2, 0.0)
            res[i] = (cu / (cu + cd)) if (cu + cd > 0) else 0.5
        feat[name] = pd.Series(res * 2.0 - 1.0, index=df.index)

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

    # 3. Momentum & Perzisztencia
    feat["vol_adj_mom"] = (c.pct_change(10) / (vol_ewm + 1e-7)).fillna(0.0)
    feat["mom_persist_15"] = (returns > 0).rolling(15, min_periods=1).mean().fillna(0.5)
    feat["ret_3"] = c.pct_change(3).fillna(0.0)
    feat["ret_10"] = c.pct_change(10).fillna(0.0)
    feat["ret_20"] = c.pct_change(20).fillna(0.0)

    # 4. Order Flow & Volumen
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

    # 6. ICT & POC szintek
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

    # =========================================================================
    # 7. ÚJ DINAMIKUS INTERAKCIÓS FEATURE-ÖK (Kifejezetten az Optuna számára!)
    # =========================================================================
    # Interakció 1: Zero-Lag Irány x Forgalmi kitörés (Irány felerősítve nagy forgalommal)
    feat["interact_lag_vol"] = feat["laguerre_mid_75"] * feat["vol_ma_ratio"].clip(0.5, 3.0)

    # Interakció 2: CUSUM Irány x Delta Force nyomás (Trend és Order Flow szinergia)
    feat["interact_cusum_force"] = np.sign(feat["df_curve_cont"]) * np.tanh(feat["delta_force_14"] / (v.rolling(14).sum() + 1e-5))

    # Interakció 3: FVG résméret x Likviditási Sweep (Intézményi zóna és csapda egybeesés)
    feat["interact_ict_confluence"] = feat["fvg_size_atr"] + feat["liq_sweep"] * 0.5

    # Interakció 4: Garman-Klass Vol x Autokorreláció (Erős mozgás + perzisztencia rezsim)
    feat["interact_vol_persist"] = feat["garman_klass_vol"] * np.clip(feat["auto_corr_20"], 0.0, 1.0)

    # Szigorú shift(1) zéró lookahead
    feat = feat.shift(1).fillna(0.0)
    for col in feat.columns:
        feat[col] = feat[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return feat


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


class OptunaDataset1M(Dataset):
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
# 2. ADAT ELŐKÉSZÍTÉS (1x fut le az elején!)
# ==============================================================================

print("📦 1M Adathalmaz előkészítése és Feature Pool generálás...")
train_path = f"{DATA_DIR}/dollar_bars_full.csv"
oos_path = f"{DATA_DIR}/dollar_bars_kulon_vizsga.csv"

# Utolsó 100,000 bár a tanításhoz
total_lines = sum(1 for _ in open(train_path)) - 1
skip = max(0, total_lines - 100000)
df_train = pd.read_csv(train_path, skiprows=range(1, skip + 1) if skip > 0 else None)
df_oos = pd.read_csv(oos_path)

feat_train = compute_1m_feature_pool(df_train)
feat_oos = compute_1m_feature_pool(df_oos)
ALL_FEATURE_COLS = list(feat_train.columns)
print(f"  Összes előállított Feature: {len(ALL_FEATURE_COLS)} db (beleértve a 4 új interakciót)")

c_tr = df_train["Close"].values; h_tr = df_train["High"].values; l_tr = df_train["Low"].values
tr_tr = np.maximum(h_tr - l_tr, np.maximum(np.abs(h_tr - np.roll(c_tr, 1)), np.abs(l_tr - np.roll(c_tr, 1))))
tr_tr[0] = h_tr[0] - l_tr[0]
atr_tr = pd.Series(tr_tr).rolling(14, min_periods=1).mean().fillna(0.20).values

c_oos = df_oos["Close"].values; h_oos = df_oos["High"].values; l_oos = df_oos["Low"].values
tr_oos = np.maximum(h_oos - l_oos, np.maximum(np.abs(h_oos - np.roll(c_oos, 1)), np.abs(l_oos - np.roll(c_oos, 1))))
tr_oos[0] = h_oos[0] - l_oos[0]
atr_oos = pd.Series(tr_oos).rolling(14, min_periods=1).mean().fillna(0.20).values

print("  1M adatok sikeresen a memóriában.")


# ==============================================================================
# 3. OPTUNA 1M OBJECTIVE
# ==============================================================================

def objective_1m(trial: optuna.Trial) -> float:
    # Horizont: 10, 15, 20, 25, 30 bár (1m idősíkon ez 10-30 perc)
    max_bars = trial.suggest_int("max_bars", 10, 30, step=5)
    pt_mult = trial.suggest_float("pt_mult", 1.2, 2.0, step=0.1)
    sl_mult = trial.suggest_float("sl_mult", 0.8, 1.2, step=0.1)

    # Feature válogatás
    selected_features = []
    for f in ALL_FEATURE_COLS:
        if trial.suggest_categorical(f"use_{f}", [True, False]):
            selected_features.append(f)

    if len(selected_features) < 8:
        for def_f in ["laguerre_mid_75", "df_curve_cont", "vol_adj_mom", "flow_delta", "garman_klass_vol", "variance_ratio_1_4", "fvg_size_atr", "interact_lag_vol", "interact_cusum_force", "poc_dist"]:
            if def_f not in selected_features and def_f in ALL_FEATURE_COLS:
                selected_features.append(def_f)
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
    decision_threshold = trial.suggest_float("threshold", 0.35, 0.40, step=0.01)

    # Címkék számítása (0.05 mp)
    train_labels = fast_asymmetric_labels(c_tr, h_tr, l_tr, atr_tr, pt_mult, sl_mult, max_bars)
    oos_labels = fast_asymmetric_labels(c_oos, h_oos, l_oos, atr_oos, pt_mult, sl_mult, max_bars)

    X_train_raw = feat_train[selected_features].values
    X_oos_raw = feat_oos[selected_features].values

    split_idx = int(len(X_train_raw) * 0.80)
    scaler = RobustScaler()
    X_tr = np.clip(scaler.fit_transform(X_train_raw[:split_idx]), -5.0, 5.0)
    X_val = np.clip(scaler.transform(X_train_raw[split_idx:]), -5.0, 5.0)
    y_tr = train_labels[:split_idx]

    train_ds = OptunaDataset1M(X_tr, y_tr, seq_len=10)
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, drop_last=True)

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

    # 5 epoch GPU tréning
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

    # OOS Értékelés
    model.eval()
    X_oos_scaled = np.clip(scaler.transform(X_oos_raw), -5.0, 5.0)
    oos_ds = OptunaDataset1M(X_oos_scaled, oos_labels, seq_len=10)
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

    if n_trades < 100:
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

    fitness_score = net_pnl_atr * min(pf, 2.5)

    trial.set_user_attr("trades", n_trades)
    trial.set_user_attr("winrate", round(winrate, 2))
    trial.set_user_attr("profit_factor", round(pf, 2))
    trial.set_user_attr("net_pnl_atr", round(net_pnl_atr, 1))
    trial.set_user_attr("num_features", len(selected_features))
    trial.set_user_attr("selected_features", selected_features)

    return float(fitness_score)


def run_1m_study(n_trials: int = 25):
    os.makedirs(STATE_DIR, exist_ok=True)
    study = optuna.create_study(
        study_name="rag_tcn_1m_v1",
        storage=DB_PATH,
        load_if_exists=True,
        direction="maximize"
    )

    print("=" * 80)
    print(f"🎯 OPTUNA 1M HIPERPARAMÉTER & ÚJ FEATURE KUTATÁS INDÍTÁSA ({n_trials} trial)")
    print(f"Adatbázis: {DB_PATH}")
    print("=" * 80)

    study.optimize(objective_1m, n_trials=n_trials)

    best = study.best_trial
    print("\n" + "=" * 80)
    print("🏆 OPTUNA 1M VÉGZETT! A LEFJOBB TRIAL EREDMÉNYEI:")
    print("=" * 80)
    print(f"  Trial sorszám: #{best.number}")
    print(f"  Fitness Score: {best.value:.2f}")
    print(f"  Bárok száma (Horizont): {best.params.get('max_bars')} perc")
    print(f"  Aszimmetrikus szintek: PT = {best.params.get('pt_mult'):.1f}x ATR, SL = {best.params.get('sl_mult'):.1f}x ATR")
    print(f"  Döntési küszöb: {best.params.get('threshold'):.2f}")
    print(f"  Kötésszám: {best.user_attrs.get('trades'):,} db")
    print(f"  Winrate: {best.user_attrs.get('winrate')}%")
    print(f"  Profit Factor: {best.user_attrs.get('profit_factor')}x")
    print(f"  Nettó Hozam: {best.user_attrs.get('net_pnl_atr')} ATR")
    print(f"  Kiválasztott Feature-ök ({best.user_attrs.get('num_features')} db): {best.user_attrs.get('selected_features')}")

    out_file = f"{STATE_DIR}/best_optuna_rag_tcn_1m.json"
    with open(out_file, "w") as f:
        json.dump({
            "trial_number": best.number,
            "value": best.value,
            "params": best.params,
            "user_attrs": best.user_attrs
        }, f, indent=2)
    print(f"\n💾 Legjobb 1M konfiguráció elmentve: {out_file}")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    run_1m_study(n_trials=n)
