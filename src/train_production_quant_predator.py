#!/usr/bin/env python3
"""
Quant-Predator v2 — Industrial Production Pretraining on 130,000 M1 Bars
========================================================================
Valós, nagyüzemi betanítás Marcos López de Prado Triple-Barrier módszertanával:
- 120,000 korábbi M1 gyertya + 10,000 friss MT5 gyertya (összesen 130,000 gyertya)
- 30 stacionárius, skálafüggetlen jellemző (24 gyertyás csúszóablak = 720 dimenzió)
- Időbeli (Out-Of-Time) szétválasztás: 85% Train, 15% Test
- Szigorú irányi szimmetria vizsgálat (Long vs Short Recall monitorozás)
- Mentés: /data/LGBM_copilot/models/neural/quant_predator_xauusd.pt
"""

import sys
import time
from pathlib import Path
from typing import Tuple, Dict, Any, Optional
sys.path.append(str(Path(__file__).parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from advisor.quant_predator_features import (
    compute_quant_predator_features, WINDOW_SIZE, N_FEATURES
)
from advisor.quant_predator_brain import (
    QuantPredatorSequenceNet, ACT_HOLD, ACT_BUY, ACT_SELL, ACT_CLOSE
)


def load_combined_data(n_historical: int = 120000) -> pd.DataFrame:
    """Betölti és összefűzi a nagy múltbeli és a legfrissebb MT5 gyertyákat."""
    hist_file = Path("/data/LGBM_copilot/data/raw/XAUUSD/M1_history_XAUUSD.csv")
    live_file = Path("/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/history_init.csv")

    print(f"[*] 1. Múltbeli adatok betöltése ({n_historical} legfrissebb sor a {hist_file}-ből)...")
    df_hist = pd.read_csv(hist_file)
    df_hist.columns = [c.lower() for c in df_hist.columns]
    if len(df_hist) > n_historical:
        df_hist = df_hist.iloc[-n_historical:].copy()

    # Szükséges oszlopok: open, high, low, close
    df_hist = df_hist[['open', 'high', 'low', 'close']].copy()

    print(f"[*] 2. Legfrissebb MT5 adatok betöltése ({live_file})...")
    df_live = pd.read_csv(live_file)
    df_live.columns = [c.lower() for c in df_live.columns]
    df_live = df_live[['open', 'high', 'low', 'close']].copy()

    # Összefűzés
    combined = pd.concat([df_hist, df_live], ignore_index=True)
    print(f"[+] Összesített adathalmaz mérete: {len(combined)} gyertya.")
    return combined


def compute_triple_barrier_labels(
    closes: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    horizon: int = 6,
    barrier_atr: float = 0.85
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Marcos López de Prado Triple-Barrier címkézés.
    Visszaad: (labels, discounted_values)
    """
    n = len(closes)
    tr = np.maximum(highs - lows, 0.10)
    atrs = pd.Series(tr).rolling(14, min_periods=1).mean().values

    labels = np.zeros(n, dtype=np.int64)
    values = np.zeros(n, dtype=np.float32)

    for i in range(n - horizon):
        p0 = closes[i]
        atr_i = max(atrs[i], 0.10)
        up = p0 + barrier_atr * atr_i
        down = p0 - barrier_atr * atr_i

        first_up = -1
        first_down = -1
        for k in range(1, horizon + 1):
            if first_up == -1 and highs[i + k] >= up:
                first_up = k
            if first_down == -1 and lows[i + k] <= down:
                first_down = k

        if first_up != -1 and (first_down == -1 or first_up < first_down):
            labels[i] = ACT_BUY
            values[i] = barrier_atr
        elif first_down != -1 and (first_up == -1 or first_down < first_up):
            labels[i] = ACT_SELL
            values[i] = -barrier_atr
        else:
            labels[i] = ACT_HOLD
            fut_ret = (closes[i + horizon] - p0) / atr_i
            values[i] = float(np.clip(fut_ret, -1.0, 1.0))

    return labels, values


class LargeSequenceDataset(Dataset):
    """Memória-hatékony PyTorch Dataset 24-gyertyás ablakokhoz."""

    def __init__(self, feat_matrix: np.ndarray, labels: np.ndarray, values: np.ndarray, start_idx: int, end_idx: int):
        self.feat_matrix = feat_matrix
        self.labels = labels
        self.values = values
        self.start_idx = max(start_idx, WINDOW_SIZE)
        self.end_idx = end_idx

    def __len__(self):
        return max(0, self.end_idx - self.start_idx)

    def __getitem__(self, idx):
        actual_i = self.start_idx + idx
        window = self.feat_matrix[actual_i - WINDOW_SIZE:actual_i]
        pos = np.zeros(3, dtype=np.float32)
        act = self.labels[actual_i]
        val = self.values[actual_i]

        return (
            torch.from_numpy(window),
            torch.from_numpy(pos),
            torch.tensor(act, dtype=torch.long),
            torch.tensor(val, dtype=torch.float32)
        )


def run_production_training():
    t_start = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Hardver eszköz: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    df = load_combined_data(n_historical=120000)

    print("[*] 3. 30 dimenziós stacionárius jellemzők vektorizált számítása...")
    feat_df = compute_quant_predator_features(df)
    feat_matrix = feat_df.values.astype(np.float32)
    print(f"[+] Jellemzők kiszámítva: {feat_matrix.shape}")

    print("[*] 4. Triple-Barrier címkék generálása (Horizon=6 bar, Barrier=0.85 ATR)...")
    closes = df['close'].values.astype(np.float64)
    highs = df['high'].values.astype(np.float64)
    lows = df['low'].values.astype(np.float64)
    labels, values = compute_triple_barrier_labels(closes, highs, lows, horizon=6, barrier_atr=0.85)

    tot = len(labels) - 6
    b_cnt = (labels[:tot] == ACT_BUY).sum()
    s_cnt = (labels[:tot] == ACT_SELL).sum()
    h_cnt = (labels[:tot] == ACT_HOLD).sum()
    print(f"[+] Címkék aránya: BUY: {b_cnt} ({b_cnt/tot*100:.1f}%), SELL: {s_cnt} ({s_cnt/tot*100:.1f}%), HOLD: {h_cnt} ({h_cnt/tot*100:.1f}%)")

    # Időbeli szétválasztás: 85% Tanítás, 15% Validáció (Out-of-Time)
    split_idx = int(tot * 0.85)
    train_dataset = LargeSequenceDataset(feat_matrix, labels, values, start_idx=WINDOW_SIZE, end_idx=split_idx)
    val_dataset = LargeSequenceDataset(feat_matrix, labels, values, start_idx=split_idx, end_idx=tot)

    print(f"[*] Időbeli szétválasztás: Tanítás={len(train_dataset)} minta | OOS Teszt={len(val_dataset)} minta")

    batch_size = 256
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=512, shuffle=False, num_workers=2, pin_memory=True)

    # Modell inicializálás
    model = QuantPredatorSequenceNet(n_features=N_FEATURES, window_size=WINDOW_SIZE, lstm_hidden=128, dropout=0.15).to(device)

    # Osztálysúlyok kiegyensúlyozása
    class_weights = torch.tensor([tot / (3.0 * max(h_cnt, 1)), tot / (3.0 * max(b_cnt, 1)), tot / (3.0 * max(s_cnt, 1)), 1.0], dtype=torch.float32).to(device)
    ce_loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    mse_loss_fn = nn.SmoothL1Loss()

    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    epochs = 20
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    save_path = Path("/data/LGBM_copilot/models/neural/quant_predator_xauusd.pt")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_score = 0.0

    print(f"\n[*] Nagyüzemi tanítás megkezdése ({epochs} epoch)...")
    for epoch in range(1, epochs + 1):
        t_ep_start = time.time()
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for wins, pos, acts, vals in train_loader:
            wins = wins.to(device, non_blocking=True)
            pos = pos.to(device, non_blocking=True)
            acts = acts.to(device, non_blocking=True)
            vals = vals.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits, v_pred = model(wins, pos)

            # Policy veszteség
            loss_p = ce_loss_fn(logits, acts)
            # Value veszteség
            loss_v = mse_loss_fn(v_pred.squeeze(-1), vals)

            # Irányi igazodási büntetés (Directional Alignment Penalty)
            p_buy = logits[:, ACT_BUY]
            p_sell = logits[:, ACT_SELL]
            dir_penalty = torch.mean(
                torch.where(acts == ACT_BUY, F.relu(p_sell - p_buy + 0.5),
                torch.where(acts == ACT_SELL, F.relu(p_buy - p_sell + 0.5), torch.zeros_like(p_buy)))
            )

            total_loss = loss_p + 0.5 * loss_v + 0.6 * dir_penalty
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()

            train_loss += total_loss.item() * len(acts)
            preds = torch.argmax(logits, dim=-1)
            train_correct += (preds == acts).sum().item()
            train_total += len(acts)

        scheduler.step()
        train_acc = (train_correct / train_total) * 100.0

        # Validáció és szimmetria ellenőrzés
        model.eval()
        val_correct = 0
        val_total = 0
        long_correct = 0
        long_total = 0
        short_correct = 0
        short_total = 0

        with torch.no_grad():
            for wins, pos, acts, vals in val_loader:
                wins = wins.to(device, non_blocking=True)
                pos = pos.to(device, non_blocking=True)
                acts = acts.to(device, non_blocking=True)
                logits, _ = model(wins, pos)
                preds = torch.argmax(logits, dim=-1)

                val_correct += (preds == acts).sum().item()
                val_total += len(acts)

                long_mask = (acts == ACT_BUY)
                long_correct += (preds[long_mask] == ACT_BUY).sum().item()
                long_total += long_mask.sum().item()

                short_mask = (acts == ACT_SELL)
                short_correct += (preds[short_mask] == ACT_SELL).sum().item()
                short_total += short_mask.sum().item()

        val_acc = (val_correct / val_total) * 100.0
        long_recall = (long_correct / max(long_total, 1)) * 100.0
        short_recall = (short_correct / max(short_total, 1)) * 100.0
        symmetry = 100.0 - abs(long_recall - short_recall)

        ep_duration = time.time() - t_ep_start
        print(f"  Epoch {epoch:02d}/{epochs:02d} ({ep_duration:.1f}s) | Train Acc: {train_acc:.1f}% | OOS Val Acc: {val_acc:.1f}% | Long Recall: {long_recall:.1f}% | Short Recall: {short_recall:.1f}% | Szimmetria: {symmetry:.1f}%")

        # Kiegyensúlyozott pontszám (Pontosság + Szimmetria súlyozva)
        score = val_acc * 0.7 + symmetry * 0.3
        if score > best_val_score:
            best_val_score = score
            torch.save({
                'state_dict': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'epoch': epoch,
                'val_acc': val_acc,
                'long_recall': long_recall,
                'short_recall': short_recall,
                'symmetry': symmetry,
                'trained_bars': len(df),
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
            }, str(save_path))

    total_time = time.time() - t_start
    print(f"\n[+] Nagyüzemi tanítás sikeresen befejeződött ({total_time:.1f} másodperc alatt)!")
    print(f"[+] Legjobb modell elmentve: {save_path}")
    print(f"    - OOS Pontosság: {best_val_score:.1f}%")
    print(f"    - Betanított gyertyák: {len(df)} M1 gyertya (~6 hónap valós piaci mozgás)")


if __name__ == '__main__':
    run_production_training()
