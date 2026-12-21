#!/usr/bin/env python3
"""
BTCUSD 5m-Base Multi-Timeframe TRA-TCN Production Training
==========================================================
Idősíkok: 5m, 10m, 15m, 30m, 1h
GPU: Nvidia Quadro P4000 (CUDA)
Adatbázis: 2.66 év 5m bázisú aggregált gyertyák + szigorú kulon_vizsga OOS
"""
import os, sys, time, json
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score
import joblib

sys.path.append("/data/LGBM_copilot/src")
from models.tra_tcn_brain import DirectionalTRA_TCN
from optuna_rag_tcn_optimizer import compute_all_rag_pool, fast_asymmetric_labels

DATA_DIR = Path("/data/dev/projects/z-ai-copilot/Master_csv/processed")
MODEL_DIR = Path("/data/LGBM_copilot/models")
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

CONFIGS = {
    "5m": {
        "pt_mult": 2.0, "sl_mult": 0.8, "max_bars": 7, "threshold": 0.345,
        "tcn_ch1": 64, "tcn_ch2": 128, "num_states": 2, "hidden_size": 32, "dropout": 0.1, "lr": 0.000750,
        "features": [
            "laguerre_rsi_dir", "vol_adj_mom", "ret_3", "ret_20", "garman_klass_vol", "variance_ratio_1_4", "liq_sweep", "auto_corr_20"
        ]
    },
    "10m": {
        "pt_mult": 2.0, "sl_mult": 0.85, "max_bars": 5, "threshold": 0.35,
        "tcn_ch1": 64, "tcn_ch2": 64, "num_states": 4, "hidden_size": 32, "dropout": 0.15, "lr": 0.000850,
        "features": [
            "df_curve_cont", "vol_adj_mom", "ret_3", "ret_20", "garman_klass_vol", "variance_ratio_1_4", "liq_sweep", "auto_corr_20", "mfi_14", "ema_dist_20"
        ]
    },
    "15m": {
        "pt_mult": 2.1, "sl_mult": 0.9, "max_bars": 5, "threshold": 0.35,
        "tcn_ch1": 64, "tcn_ch2": 64, "num_states": 4, "hidden_size": 32, "dropout": 0.2, "lr": 0.000850,
        "features": [
            "df_curve_cont", "vol_adj_mom", "mom_persist_15", "ret_3", "flow_delta", "vol_ma_ratio", "fvg_size_atr", "ob_signal", "liq_sweep", "poc_dist", "hull_slope_10", "mfi_14", "ema_dist_20"
        ]
    },
    "30m": {
        "pt_mult": 2.1, "sl_mult": 0.95, "max_bars": 4, "threshold": 0.35,
        "tcn_ch1": 64, "tcn_ch2": 128, "num_states": 4, "hidden_size": 32, "dropout": 0.2, "lr": 0.000750,
        "features": [
            "vol_adj_mom", "mom_persist_15", "ret_3", "ret_10", "vol_ma_ratio", "garman_klass_vol", "variance_ratio_1_4", "fvg_size_atr", "ob_signal", "liq_sweep", "hull_slope_10", "mfi_14", "ema_dist_20"
        ]
    },
    "1h": {
        "pt_mult": 2.2, "sl_mult": 1.0, "max_bars": 4, "threshold": 0.35,
        "tcn_ch1": 64, "tcn_ch2": 64, "num_states": 4, "hidden_size": 32, "dropout": 0.2, "lr": 0.000800,
        "features": [
            "df_curve_cont", "vol_adj_mom", "mom_persist_15", "ret_3", "ret_10", "garman_klass_vol", "variance_ratio_1_4", "fvg_size_atr", "ob_signal", "liq_sweep", "hull_slope_10", "mfi_14", "ema_dist_20"
        ]
    }
}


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


def train_single_tf(tf: str, cfg: dict, epochs: int = 10, nrows: int = 100000):
    train_path = DATA_DIR / f"bars_{tf}_full_BTCUSD.csv"
    oos_path = DATA_DIR / f"bars_{tf}_kulon_vizsga_BTCUSD.csv"
    model_path = MODEL_DIR / f"tra_tcn_rag_{tf}_BTCUSD.pt"
    scaler_path = MODEL_DIR / f"tra_tcn_scaler_rag_{tf}_BTCUSD.pkl"

    feats_list = cfg["features"]
    pt_mult = cfg["pt_mult"]
    sl_mult = cfg["sl_mult"]
    max_bars = cfg["max_bars"]
    th = cfg["threshold"]
    ch1 = cfg["tcn_ch1"]
    ch2 = cfg["tcn_ch2"]
    n_st = cfg["num_states"]
    h_sz = cfg["hidden_size"]
    dr = cfg["dropout"]
    lr = cfg["lr"]

    print("\n" + "=" * 80)
    print(f"🚀 TRÉNING BTCUSD - {tf.upper()} (GPU: {DEVICE})")
    print(f"  Fájlok: {train_path.name} -> {model_path.name}")
    print(f"  Feature-ök ({len(feats_list)} db): {feats_list}")
    print(f"  Aszimmetria: PT={pt_mult:.1f}x, SL={sl_mult:.1f}x, Horizont={max_bars} bár")
    print("=" * 80)

    # 1. Betöltés
    total_lines = sum(1 for _ in open(train_path)) - 1
    skip = max(0, total_lines - nrows) if total_lines > nrows else 0
    df_train = pd.read_csv(train_path, skiprows=range(1, skip + 1) if skip > 0 else None)
    print(f"📖 Betöltve: {len(df_train):,} bár.")

    feat_pool_train = compute_all_rag_pool(df_train)
    X_train_raw = feat_pool_train[feats_list].values.astype(np.float32)

    c_tr = df_train["Close"].values
    h_tr = df_train["High"].values
    l_tr = df_train["Low"].values
    tr_tr = np.maximum(h_tr - l_tr, np.maximum(np.abs(h_tr - np.roll(c_tr, 1)), np.abs(l_tr - np.roll(c_tr, 1))))
    tr_tr[0] = h_tr[0] - l_tr[0]
    atr_tr = pd.Series(tr_tr).rolling(14, min_periods=1).mean().fillna(50.0).values
    y_train = fast_asymmetric_labels(c_tr, h_tr, l_tr, atr_tr, pt_mult, sl_mult, max_bars)

    # Train / Val split (85% / 15%)
    split_idx = int(len(X_train_raw) * 0.85)
    scaler = RobustScaler()
    X_tr = np.clip(scaler.fit_transform(X_train_raw[:split_idx]), -5.0, 5.0)
    X_val = np.clip(scaler.transform(X_train_raw[split_idx:]), -5.0, 5.0)
    y_tr = y_train[:split_idx]
    y_val = y_train[split_idx:]

    joblib.dump(scaler, scaler_path)
    print(f"💾 Scaler elmentve: {scaler_path.name}")

    train_ds = OptunaDataset(X_tr, y_tr, seq_len=10)
    val_ds = OptunaDataset(X_val, y_val, seq_len=10)
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)

    model = DirectionalTRA_TCN(
        num_features=len(feats_list),
        tcn_channels=(ch1, ch1, ch2, ch2),
        kernel_size=3,
        num_states=n_st,
        hidden_size=h_sz,
        dropout=dr
    ).to(DEVICE)

    class_counts = np.bincount(y_tr, minlength=3)
    w_hold = 1.0
    w_long = float(class_counts[0] / max(class_counts[1], 1))
    w_short = float(class_counts[0] / max(class_counts[2], 1))
    weights = torch.tensor([w_hold, w_long, w_short], dtype=torch.float32).to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler_amp = torch.cuda.amp.GradScaler()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_auc = 0.0
    best_epoch = 1

    print(f"⏳ Tréning ({epochs} epoch)...")
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        train_loss, n_b = 0.0, 0
        for bx, by in train_loader:
            bx, by = bx.to(DEVICE, non_blocking=True), by.to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                logits, _, _ = model(bx, apply_hard_gate=False)
                loss = criterion(logits, by)
            scaler_amp.scale(loss).backward()
            scaler_amp.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler_amp.step(optimizer)
            scaler_amp.update()
            train_loss += loss.item()
            n_b += 1
        train_loss /= max(n_b, 1)
        scheduler.step()

        # Val
        model.eval()
        val_loss, val_n = 0.0, 0
        all_probs, all_targets = [], []
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                with torch.cuda.amp.autocast():
                    logits, raw_probs, _ = model(bx, apply_hard_gate=False)
                    loss = criterion(logits, by)
                val_loss += loss.item()
                val_n += 1
                all_probs.append(raw_probs.cpu().numpy())
                all_targets.append(by.cpu().numpy())
        val_loss /= max(val_n, 1)
        all_probs = np.vstack(all_probs)
        all_targets = np.concatenate(all_targets)

        trade_mask = all_targets != 0
        if trade_mask.sum() > 30:
            target_bin = (all_targets[trade_mask] == 1).astype(int)
            pred_score = all_probs[trade_mask, 1] / (all_probs[trade_mask, 1] + all_probs[trade_mask, 2] + 1e-7)
            val_auc = roc_auc_score(target_bin, pred_score)
        else:
            val_auc = 0.50

        dur = time.time() - t0
        print(f"  Epoch {epoch:02d}/{epochs:02d} ({dur:.1f}s) | TrLoss: {train_loss:.4f} | ValLoss: {val_loss:.4f} | ValAUC: {val_auc:.4f}")

        if val_auc > best_val_auc or epoch == 1:
            best_val_auc = val_auc
            best_epoch = epoch
            ckpt = {
                "epoch": epoch,
                "tf": tf,
                "model_state": model.state_dict(),
                "val_auc": float(val_auc),
                "features": feats_list,
                "config": {
                    "num_features": len(feats_list),
                    "tcn_ch1": ch1,
                    "tcn_ch2": ch2,
                    "num_states": n_st,
                    "hidden_size": h_sz,
                    "dropout": dr,
                    "lr": lr,
                    "threshold": th,
                    "pt_mult": pt_mult,
                    "sl_mult": sl_mult,
                    "max_bars": max_bars
                },
                "pt_mult": pt_mult,
                "sl_mult": sl_mult,
                "max_bars": max_bars
            }
            torch.save(ckpt, model_path)

    print(f"✅ Mentve: {model_path.name} (Epoch {best_epoch}, AUC: {best_val_auc:.4f})")

    # 4. KÜLÖN OOS VIZSGA
    print(f"\n📊 OOS VIZSGA (Sosem látott adat: {oos_path.name})...")
    df_oos = pd.read_csv(oos_path)
    feat_pool_oos = compute_all_rag_pool(df_oos)
    X_oos_raw = feat_pool_oos[feats_list].values.astype(np.float32)

    c_oos = df_oos["Close"].values
    h_oos = df_oos["High"].values
    l_oos = df_oos["Low"].values
    tr_oos = np.maximum(h_oos - l_oos, np.maximum(np.abs(h_oos - np.roll(c_oos, 1)), np.abs(l_oos - np.roll(c_oos, 1))))
    tr_oos[0] = h_oos[0] - l_oos[0]
    atr_oos = pd.Series(tr_oos).rolling(14, min_periods=1).mean().fillna(50.0).values
    y_oos = fast_asymmetric_labels(c_oos, h_oos, l_oos, atr_oos, pt_mult, sl_mult, max_bars)

    X_oos_scaled = np.clip(scaler.transform(X_oos_raw), -5.0, 5.0)
    oos_ds = OptunaDataset(X_oos_scaled, y_oos, seq_len=10)
    oos_loader = DataLoader(oos_ds, batch_size=512, shuffle=False)

    ckpt = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    oos_probs = []
    with torch.no_grad():
        for bx, _ in oos_loader:
            bx = bx.to(DEVICE)
            _, probs, _ = model(bx, apply_hard_gate=False)
            oos_probs.append(probs.cpu().numpy())

    oos_probs = np.vstack(oos_probs)
    n_samples = len(oos_probs)
    y_true = y_oos[9 : 9 + n_samples]

    p_long = oos_probs[:, 1]
    p_short = oos_probs[:, 2]
    p_neut = oos_probs[:, 0]

    # Érzékeny relatív dominancia + threshold
    pred_long = (p_long >= th) & ((p_long - p_short) >= 0.025)
    pred_short = (p_short >= th) & ((p_short - p_long) >= 0.025)

    conflicts = pred_long & pred_short
    if conflicts.any():
        pred_long[conflicts] = p_long[conflicts] > p_short[conflicts]
        pred_short[conflicts] = p_short[conflicts] >= p_long[conflicts]

    n_trades = int((pred_long | pred_short).sum())
    long_wins = ((pred_long) & (y_true == 1)).sum()
    long_losses = ((pred_long) & (y_true == 2)).sum()
    short_wins = ((pred_short) & (y_true == 2)).sum()
    short_losses = ((pred_short) & (y_true == 1)).sum()

    total_wins = int(long_wins + short_wins)
    total_losses = int(long_losses + short_losses)
    total_active = total_wins + total_losses

    winrate = (total_wins / total_active * 100.0) if total_active > 0 else 0.0
    gross_profit = total_wins * pt_mult
    gross_loss = total_losses * sl_mult
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)
    net_pnl = gross_profit - gross_loss

    print(f"  Kötések: {n_trades:,} db | Nyertes: {total_wins} | Vesztes: {total_losses} | WinRate: {winrate:.1f}%")
    print(f"  ⭐ OOS PROFIT FACTOR: {profit_factor:.2f}x | Nettó: {net_pnl:+.1f} ATR")

    return {
        "tf": tf,
        "val_auc": float(best_val_auc),
        "pf": float(profit_factor),
        "winrate": float(winrate),
        "trades": int(n_trades),
        "net_atr": float(net_pnl)
    }


def main():
    print("=" * 80)
    print("🚀 INDUL A BTCUSD 5-PERCES ALAPÚ MTF TRA-TCN TELJES TRÉNING")
    print("   Idősíkok: 5m, 10m, 15m, 30m, 1h")
    print("=" * 80)

    summary = []
    tfs = ["5m", "10m", "15m", "30m", "1h"]
    for tf in tfs:
        res = train_single_tf(tf, CONFIGS[tf], epochs=10)
        summary.append(res)

    print("\n" + "=" * 80)
    print("🏆 BTCUSD 5-PERCES MTF TRA-TCN HIVATALOS ZÁRÓJELENTÉS")
    print("=" * 80)
    print(f"{'Idősík':<8} | {'Val AUC':<10} | {'Kötések':<10} | {'Winrate':<10} | {'Profit Factor':<15} | {'Nettó PnL (ATR)':<15}")
    print("-" * 80)
    for r in summary:
        print(f"{r['tf']:<8} | {r['val_auc']:<10.4f} | {r['trades']:<10} | {r['winrate']:<9.1f}% | {r['pf']:<14.2f}x | {r['net_atr']:<+14.1f} ATR")
    print("=" * 80)

    # Elmentjük az állapotjelentést JSON-ba
    out_json = Path("/data/LGBM_copilot/state/btcusd_5m_base_mtf_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"💾 Összesített vizsgaeredmények mentve: {out_json}")


if __name__ == '__main__':
    main()
