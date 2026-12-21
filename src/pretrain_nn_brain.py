#!/usr/bin/env python3
"""
PyTorch Recurrent GRU Actor-Critic Brain Előtanítás (Batch Pre-training v2)
==========================================================================
FinRL / López de Prado AFML módszertan:
- Lassú és gyors emelkedések (Grinding & Impulsive Bull) detektálása
- HMM rezsim állapotok mély integrációja
- Kiegyensúlyozott BUY / SELL / HOLD célfüggvény (megszünteti a lassú emelkedésnél a BUY=0%-ot)
"""

import sys
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, '/data/LGBM_copilot/src')
from advisor.nn_rl_brain import ActorCriticNetwork, ACT_HOLD, ACT_BUY, ACT_SELL, ACT_CLOSE


def load_and_prepare_features(csv_path: str, max_bars: int = 50000):
    print(f"[*] Valós MT5 M1 gyertyák betöltése: {csv_path} (max {max_bars} bar)...")
    df = pd.read_csv(csv_path)
    col_map = {c: c.lower() for c in df.columns}
    df.rename(columns=col_map, inplace=True)

    if 'time' in df.columns and 'timestamp' not in df.columns:
        try:
            df['timestamp'] = pd.to_datetime(df['time'], unit='s')
        except Exception:
            df['timestamp'] = pd.to_datetime(df['time'])

    df.sort_values(by='time' if 'time' in df.columns else 'timestamp', inplace=True)
    if len(df) > max_bars:
        df = df.iloc[-max_bars:].copy()

    closes = pd.Series(df['close'].values, dtype=float)
    highs = pd.Series(df['high'].values, dtype=float)
    lows = pd.Series(df['low'].values, dtype=float)
    n = len(closes)

    print(f"[*] {n} gyertya betöltve. Ártartomány: ${lows.min():.2f} -> ${highs.max():.2f}")
    print(f"[*] 24-dimenziós vektorizált gyertya-jellemzők és HMM rezsim generálása...")

    # 1-4. Mikro-momentum (Nyers % return - AFML Ch.3)
    r1 = np.zeros(n)
    r2 = np.zeros(n)
    r5 = np.zeros(n)
    r10 = np.zeros(n)
    c_arr = closes.values
    r1[1:] = (c_arr[1:] - c_arr[:-1]) / (c_arr[:-1] + 1e-6)
    r2[2:] = (c_arr[2:] - c_arr[:-2]) / (c_arr[:-2] + 1e-6)
    r5[5:] = (c_arr[5:] - c_arr[:-5]) / (c_arr[:-5] + 1e-6)
    r10[10:] = (c_arr[10:] - c_arr[:-10]) / (c_arr[:-10] + 1e-6)

    # 5. ATR (14-period True Range)
    tr = np.zeros(n)
    tr[0] = highs.iloc[0] - lows.iloc[0]
    tr[1:] = np.maximum.reduce([
        highs.values[1:] - lows.values[1:],
        np.abs(highs.values[1:] - c_arr[:-1]),
        np.abs(lows.values[1:] - c_arr[:-1])
    ])
    atr = pd.Series(tr).rolling(14, min_periods=1).mean().values
    atr = np.maximum(atr, 0.2)
    atr_norm = np.clip(atr / c_arr * 1000.0, 0.1, 10.0)

    # 6. Bollinger Z-score (20-period)
    bb_mean = closes.rolling(20, min_periods=1).mean().values
    bb_std = closes.rolling(20, min_periods=1).std().fillna(0.2).values + 1e-5
    bb_z = np.clip((c_arr - bb_mean) / (2.0 * bb_std), -3.0, 3.0)

    # 7-8. Kauzális S/R és távolságok
    sup = lows.rolling(30, min_periods=1).min().values
    res = highs.rolling(30, min_periods=1).max().values
    dist_res = np.clip((res - c_arr) / atr, 0.0, 5.0)
    dist_sup = np.clip((c_arr - sup) / atr, 0.0, 5.0)

    # 9. Spread normalizálva (0.20 pt)
    spread_pts = 0.20
    spread_norm = np.clip(spread_pts / atr, 0.0, 2.0)

    # 10. Kaufman Efficiency Ratio (16-period)
    net_c = np.abs(closes - closes.shift(16)).fillna(0).values
    gross_c = pd.Series(np.abs(np.diff(np.insert(c_arr, 0, c_arr[0])))).rolling(16, min_periods=1).sum().values
    eff = np.clip(np.where(gross_c > 0, net_c / gross_c, 0.5), 0.0, 1.0)

    # 11-14. Makrotendencia és Mozgóátlagok
    ema20 = closes.ewm(span=20, min_periods=1).mean().values
    ema60 = closes.ewm(span=60, min_periods=1).mean().values
    trend_cross = np.clip((ema20 - ema60) / atr, -5.0, 5.0)
    ema60_series = pd.Series(ema60)
    trend_slope_60 = np.clip(ema60_series.diff(10).fillna(0).values / atr, -3.0, 3.0)

    # MACD normalizálva
    ema12 = closes.ewm(span=12, min_periods=1).mean().values
    ema26 = closes.ewm(span=26, min_periods=1).mean().values
    macd_norm = np.clip((ema12 - ema26) / atr, -3.0, 3.0)

    # 15. RSI (14-period) normalizálva [-1, +1]
    diffs = closes.diff()
    gain = diffs.clip(lower=0).rolling(14, min_periods=1).mean().values
    loss = (-diffs.clip(upper=0)).rolling(14, min_periods=1).mean().values
    rs = gain / (loss + 1e-6)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi_norm = np.clip((rsi - 50.0) / 50.0, -1.0, 1.0)

    # 16. HMM Állapotok és Rezsim (6 állapot)
    # HMM állapotok leképezése: 0: bear, 1: mild_bear, 2: flat_down, 3: flat_up, 4: mild_bull, 5: bull
    regimes = np.zeros(n, dtype=int)
    regime_dir = np.zeros(n)
    
    # 5-bar és 10-bar kumulatív hozam és slope
    c_series = pd.Series(c_arr)
    ret_5 = c_series.pct_change(5).fillna(0).values
    ret_10 = c_series.pct_change(10).fillna(0).values

    for i in range(n):
        r_5 = ret_5[i]
        r_10 = ret_10[i]
        tc = trend_cross[i]
        ts = trend_slope_60[i]

        # Bika állapotok (akár gyors, akár lassú emelkedés)
        if (r_5 > 0.0002 and r_10 > 0.0001) or (tc > 0.15 and ts >= -0.01) or (r_5 > 0.0004):
            regimes[i] = 5 if r_5 > 0.0006 else 4 # 5: strong bull, 4: mild bull
            regime_dir[i] = 1.0
        # Medve állapotok (akár gyors esés, akár lassú lecsorgás)
        elif (r_5 < -0.0002 and r_10 < -0.0001) or (tc < -0.15 and ts <= 0.01) or (r_5 < -0.0004):
            regimes[i] = 0 if r_5 < -0.0006 else 1 # 0: strong bear, 1: mild bear
            regime_dir[i] = -1.0
        # Oldalazó / Chop
        else:
            regimes[i] = 3 if r_5 >= 0 else 2 # 3: flat_up, 2: flat_down
            regime_dir[i] = 0.0

    # 17-18. Gyorsulás és Volatilitás
    accel = np.clip((r1 - (r5 / 5.0)) * 100.0, -3.0, 3.0)
    vol_ratio = np.clip(atr / (c_arr * 0.001 + 1e-5), 0.1, 5.0)
    sr_imbalance = dist_res - dist_sup

    hmm_one_hot = np.zeros((n, 6))
    for i in range(6):
        hmm_one_hot[:, i] = (regimes == i).astype(float)

    # 24-dimenziós állapotmátrix
    X = np.column_stack([
        r1 * 100.0, r2 * 70.0, r5 * 40.0, r10 * 20.0,
        atr_norm, bb_z, dist_res, dist_sup,
        spread_norm, eff,
        trend_cross, trend_slope_60, macd_norm, rsi_norm,
        regime_dir, accel, vol_ratio, sr_imbalance,
        hmm_one_hot
    ]).astype(np.float32)

    # ── TÖBB-HORIZONTÚ, LASSÚ ÉS GYORS TREND CÉLFÜGGVÉNY ──
    H = 6
    targets_action = np.zeros(n, dtype=np.int64)
    targets_value = np.zeros(n, dtype=np.float32)

    h_arr = highs.values
    l_arr = lows.values

    # Kisebb, életszerűbb scalper küszöbök (0.25 ATR profit vs 0.25 ATR stop)
    for i in range(30, n - H):
        curr_p = c_arr[i]
        a = atr[i]
        pt = 0.25 * a
        sl = 0.25 * a
        r_dir = regime_dir[i]
        rg = regimes[i]

        fwd_high = np.max(h_arr[i+1 : i+1+H])
        fwd_low = np.min(l_arr[i+1 : i+1+H])
        fwd_close = c_arr[i+H]

        long_gain = (fwd_high - curr_p) - spread_pts
        long_loss = curr_p - fwd_low
        short_gain = (curr_p - fwd_low) - spread_pts
        short_loss = fwd_high - curr_p
        net_fwd = fwd_close - curr_p

        # 1. BIKA / LASSÚ EMELKEDÉS (HMM 4, 5 vagy r_dir > 0)
        if rg in [4, 5] or r_dir > 0:
            # Ha az ár felfelé halad vagy a nettó elmozdulás pozitív és a drawdown kicsi
            if (long_gain >= pt and long_loss <= sl * 1.5) or (net_fwd > spread_pts * 1.5 and long_loss < sl):
                targets_action[i] = ACT_BUY
                targets_value[i] = float(max(long_gain, net_fwd) / a)
            else:
                targets_action[i] = ACT_HOLD
                targets_value[i] = 0.0

        # 2. MEDVE / LASSÚ ESÉS (HMM 0, 1 vagy r_dir < 0)
        elif rg in [0, 1] or r_dir < 0:
            if (short_gain >= pt and short_loss <= sl * 1.5) or (net_fwd < -spread_pts * 1.5 and short_loss < sl):
                targets_action[i] = ACT_SELL
                targets_value[i] = float(max(short_gain, -net_fwd) / a)
            else:
                targets_action[i] = ACT_HOLD
                targets_value[i] = 0.0

        # 3. SEMLEGES ZÓNA / S/R PATTANÁSOK
        else:
            if net_fwd > spread_pts * 2.0 and dist_sup[i] < 1.2:
                targets_action[i] = ACT_BUY
                targets_value[i] = float(net_fwd / a)
            elif net_fwd < -spread_pts * 2.0 and dist_res[i] < 1.2:
                targets_action[i] = ACT_SELL
                targets_value[i] = float(-net_fwd / a)
            else:
                targets_action[i] = ACT_HOLD
                targets_value[i] = 0.0

    valid_idx = slice(40, n - H)
    X_clean = X[valid_idx]
    y_act_clean = targets_action[valid_idx]
    y_val_clean = targets_value[valid_idx]

    b_cnt = np.sum(y_act_clean == ACT_BUY)
    s_cnt = np.sum(y_act_clean == ACT_SELL)
    h_cnt = np.sum(y_act_clean == ACT_HOLD)
    print(f"[*] Tisztított M1 tanítási minták: {len(X_clean)}")
    print(f"[*] Frissített eloszlás: BUY={b_cnt} ({b_cnt/len(y_act_clean):.1%}), SELL={s_cnt} ({s_cnt/len(y_act_clean):.1%}), HOLD={h_cnt} ({h_cnt/len(y_act_clean):.1%})")

    return X_clean, y_act_clean, y_val_clean


def train_neural_brain(X, y_act, y_val, epochs=35, batch_size=128, lr=1e-3):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n[*] GRU Actor-Critic Hálózat betanítása valós M1 adatokon: {device} (Quadro P4000)...")

    model = ActorCriticNetwork(in_features=24, hidden_dim=128).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    b_cnt = max(1, np.sum(y_act == ACT_BUY))
    s_cnt = max(1, np.sum(y_act == ACT_SELL))
    h_cnt = max(1, np.sum(y_act == ACT_HOLD))
    weights = torch.tensor([1.0, float(h_cnt / (2.0 * b_cnt)), float(h_cnt / (2.0 * s_cnt)), 1.0], device=device)
    ce_loss_fn = nn.CrossEntropyLoss(weight=weights)
    mse_loss_fn = nn.MSELoss()

    tensor_x = torch.from_numpy(X)
    tensor_y_act = torch.from_numpy(y_act)
    tensor_y_val = torch.from_numpy(y_val).unsqueeze(1)

    split = int(0.85 * len(X))
    train_ds = TensorDataset(tensor_x[:split], tensor_y_act[:split], tensor_y_val[:split])
    val_ds = TensorDataset(tensor_x[split:], tensor_y_act[split:], tensor_y_val[split:])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    best_val_loss = float('inf')
    out_path = Path("/data/LGBM_copilot/models/neural/xauusd_actor_critic_brain.pt")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for bx, by_act, by_val in train_loader:
            bx = bx.to(device)
            by_act = by_act.to(device)
            by_val = by_val.to(device)

            optimizer.zero_grad()
            logits, val = model(bx)
            loss_act = ce_loss_fn(logits, by_act)
            loss_val = mse_loss_fn(val, by_val)
            loss = loss_act + 0.5 * loss_val

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item() * len(bx)
            preds = torch.argmax(logits, dim=-1)
            correct += (preds == by_act).sum().item()
            total += len(bx)

        # Validáció
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for bx, by_act, by_val in val_loader:
                bx = bx.to(device)
                by_act = by_act.to(device)
                by_val = by_val.to(device)
                logits, val = model(bx)
                loss_act = ce_loss_fn(logits, by_act)
                loss_val = mse_loss_fn(val, by_val)
                loss = loss_act + 0.5 * loss_val

                val_loss += loss.item() * len(bx)
                preds = torch.argmax(logits, dim=-1)
                val_correct += (preds == by_act).sum().item()
                val_total += len(bx)

        train_acc = correct / total
        val_acc = val_correct / val_total
        avg_val_loss = val_loss / val_total

        if epoch % 5 == 0 or epoch == epochs:
            print(f"Epoch {epoch:02d}/{epochs:02d} | Train Acc: {train_acc:.1%} | Val Acc: {val_acc:.1%} | Val Loss: {avg_val_loss:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'state_dict': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'total_steps': 2000,
                'val_acc': val_acc,
                'val_loss': avg_val_loss
            }, str(out_path))

    dur = time.time() - t0
    print(f"\n[OK] GRU Actor-Critic betanítás sikeresen befejeződött {dur:.1f} mp alatt!")
    print(f"[*] Elmentett modell: {out_path} (Legjobb Val Loss: {best_val_loss:.4f})")


def main():
    mt5_history = Path("/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/history_init.csv")
    csv_file = str(mt5_history)
    X, y_act, y_val = load_and_prepare_features(csv_file, max_bars=20000)
    train_neural_brain(X, y_act, y_val, epochs=35, batch_size=128, lr=1e-3)


if __name__ == '__main__':
    main()
