#!/usr/bin/env python3
"""
Quant-Predator v2 — Pretraining on 10,000 Real MT5 XAUUSD M1 Bars
=================================================================
Betanítja a 24-gyertyás LSTM szekvencia hálózatot a valós MT5 adatokból,
kifejezetten az irányérzékelési (Directional Loss) és jövőbeli hozam
feladatokra, hogy megszüntesse az elcsúszott short/long bias-t.
"""

import sys
from pathlib import Path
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


class M1SequenceDataset(Dataset):
    """
    24-gyertyás csúszóablak adathalmaz jövőbeli hozam címkékkel.
    """

    def __init__(self, feat_matrix: np.ndarray, closes: np.ndarray, atrs: np.ndarray, forward_bars: int = 5):
        self.samples = []
        n = len(feat_matrix)
        barrier_mult = 0.60  # ATR szorzó a trend elmozdulás címkézéshez

        for i in range(WINDOW_SIZE, n - forward_bars):
            window = feat_matrix[i - WINDOW_SIZE:i]  # (24, 30)
            curr_c = closes[i - 1]
            future_c = closes[i - 1 + forward_bars]
            atr_i = max(atrs[i - 1], 0.10)

            # Jövőbeli elmozdulás ATR egységben
            fut_ret_atr = (future_c - curr_c) / atr_i

            # Akció címke
            if fut_ret_atr >= barrier_mult:
                action = ACT_BUY
            elif fut_ret_atr <= -barrier_mult:
                action = ACT_SELL
            else:
                action = ACT_HOLD

            self.samples.append((
                window.astype(np.float32),
                np.zeros(3, dtype=np.float32),  # pozíció állapot
                action,
                np.float32(np.clip(fut_ret_atr, -3.0, 3.0))
            ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        win, pos, act, ret = self.samples[idx]
        return (
            torch.from_numpy(win),
            torch.from_numpy(pos),
            torch.tensor(act, dtype=torch.long),
            torch.tensor(ret, dtype=torch.float32)
        )


def train():
    history_path = Path("/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/history_init.csv")
    if not history_path.exists():
        print(f"Hiba: {history_path} nem található!")
        return

    print(f"[*] MT5 adatok betöltése: {history_path}")
    df = pd.read_csv(history_path)
    print(f"[*] Betöltve: {len(df)} M1 gyertya.")

    # Indikátorok számítása
    feat_df = compute_quant_predator_features(df)
    feat_matrix = feat_df.values.astype(np.float32)
    closes = df['close'].values.astype(np.float64)

    # ATR kiszámítása egyszerűsítve a címkézéshez
    highs = df['high'].values.astype(np.float64)
    lows = df['low'].values.astype(np.float64)
    tr = np.maximum(highs - lows, 0.10)
    atrs = pd.Series(tr).rolling(14, min_periods=1).mean().values

    # Adathalmaz készítés
    dataset = M1SequenceDataset(feat_matrix, closes, atrs, forward_bars=5)
    train_size = int(len(dataset) * 0.85)
    val_size = len(dataset) - train_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)

    print(f"[*] Tanító minták: {train_size}, Validációs minták: {val_size}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Eszköz: {device}")

    model = QuantPredatorSequenceNet(n_features=N_FEATURES, window_size=WINDOW_SIZE).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)

    # Osztály-súlyozás az egyensúlyhiány ellen (Hold általában gyakoribb)
    class_counts = [0, 0, 0]
    for _, _, act, _ in dataset:
        if act <= 2:
            class_counts[act] += 1
    total = sum(class_counts)
    weights = [total / (3.0 * max(c, 1)) for c in class_counts] + [1.0]
    weight_tensor = torch.tensor(weights, dtype=torch.float32).to(device)
    ce_loss_fn = nn.CrossEntropyLoss(weight=weight_tensor)
    mse_loss_fn = nn.MSELoss()

    best_val_acc = 0.0
    save_path = Path("/data/LGBM_copilot/models/neural/quant_predator_xauusd.pt")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = 15
    print(f"[*] Tanítás indul ({epochs} epoch)...")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total_samples = 0

        for wins, pos, acts, rets in train_loader:
            wins = wins.to(device)
            pos = pos.to(device)
            acts = acts.to(device)
            rets = rets.to(device)

            optimizer.zero_grad()
            logits, values = model(wins, pos)

            # 1. Policy Cross-Entropy
            loss_p = ce_loss_fn(logits, acts)
            # 2. Value MSE
            loss_v = mse_loss_fn(values.squeeze(-1), rets)

            # 3. Directional Alignment Loss: Büntetjük, ha SELL címkénél a BUY logit magasabb, vagy fordítva
            buy_logits = logits[:, ACT_BUY]
            sell_logits = logits[:, ACT_SELL]
            dir_penalty = torch.mean(
                torch.where(acts == ACT_BUY, F.relu(sell_logits - buy_logits + 0.5),
                torch.where(acts == ACT_SELL, F.relu(buy_logits - sell_logits + 0.5), torch.zeros_like(buy_logits)))
            )

            loss = loss_p + 0.5 * loss_v + 0.5 * dir_penalty
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()

            total_loss += loss.item() * len(acts)
            preds = torch.argmax(logits, dim=-1)
            correct += (preds == acts).sum().item()
            total_samples += len(acts)

        train_acc = (correct / total_samples) * 100.0
        avg_loss = total_loss / total_samples

        # Validáció
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for wins, pos, acts, rets in val_loader:
                wins = wins.to(device)
                pos = pos.to(device)
                acts = acts.to(device)
                logits, _ = model(wins, pos)
                preds = torch.argmax(logits, dim=-1)
                val_correct += (preds == acts).sum().item()
                val_total += len(acts)

        val_acc = (val_correct / val_total) * 100.0
        print(f"  Epoch {epoch:02d}/{epochs:02d} | Train Loss: {avg_loss:.4f} | Train Acc: {train_acc:.1f}% | Val Acc: {val_acc:.1f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'state_dict': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'epoch': epoch,
                'val_acc': val_acc
            }, str(save_path))

    print(f"[+] Betanítás kész! Legjobb modell elmentve: {save_path} (Val Pontosság: {best_val_acc:.1f}%)")


if __name__ == '__main__':
    train()

