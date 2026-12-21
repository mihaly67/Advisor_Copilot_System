#!/usr/bin/env python3
"""
Féléves XAUUSD M1 cache-ből MTF SMC+Stat tanítókészlet építése és a HierarchicalMetaNN betanítása.
Szigorúan kauzális (<= 2026-10-31); a 2026.11 és 2026.12 hónapok érintetlen OOS vizsga maradnak!
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from htf_advisor.smc_engine import SMCEngine
from meta_nn_controller import HierarchicalMetaNN, state_json_to_tensors
from qwen_meta_controller import SMCFeatureExtractor


def build_dataset(
    parquet_path: str = "/data/LGBM_copilot/data/xau_m1_halfyear_cache.parquet",
    out_npz: str = "/data/LGBM_copilot/data/meta_nn_train_ds.npz",
    step_bars: int = 60,
):
    if os.path.exists(out_npz):
        print(f"[Dataset] Cache betöltése: {out_npz}", flush=True)
        d = np.load(out_npz)
        return d["X_tf"], d["X_glob"], d["y_dir"], d["y_hold"], d["y_tp"], d["y_risk"], d["weights"]

    t0 = time.time()
    df = pd.read_parquet(parquet_path)
    n = len(df)
    print(f"[Dataset] M1 barok: {n:,}. Jellemzők + jövőbeli hozam címkék generálása (step={step_bars})...", flush=True)

    times = df["time"].to_numpy(dtype=np.int64)
    opens = df["open"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    sprs = df["spr_mean"].to_numpy(dtype=np.float64)

    ext = SMCFeatureExtractor(cache_ttl_m5=300.0, cache_ttl_htf=3600.0)
    _qwen_lb = {"1min": 60, "2min": 90, "3min": 120, "5min": 360, "15min": 720, "1h": 2880}

    X_tf_list, X_g_list = [], []
    y_dir_list, y_hold_list, y_tp_list, y_risk_list, w_list = [], [], [], [], []

    for idx in range(3000, n - 45, step_bars):
        now_ts = float(times[idx])
        c_win = closes[idx - 15 : idx + 1]
        cur_v = (c_win[-1] - c_win[0]) / max(1.0, len(c_win) - 1)
        cur_sigma = float(np.std(np.diff(c_win))) if len(c_win) >= 3 else 0.1
        tr14 = np.maximum(
            highs[idx - 14 : idx] - lows[idx - 14 : idx],
            np.maximum(np.abs(highs[idx - 14 : idx] - closes[idx - 15 : idx - 1]), np.abs(lows[idx - 14 : idx] - closes[idx - 15 : idx - 1])),
        )
        atr_m1 = float(np.mean(tr14))
        atr_m15 = max(atr_m1 * 3.5, 0.3)

        df_sub = df.iloc[idx - 2880 : idx + 1][["time", "open", "high", "low", "close"]]
        mid = float(closes[idx])
        spr = float(sprs[idx])

        mtf_block = {}
        for label, tf in (("M1", "1min"), ("M2", "2min"), ("M3", "3min"), ("M5", "5min"), ("M15", "15min"), ("H1", "1h")):
            mtf_block[label] = ext._extract_tf_summary(
                SMCEngine, df_sub, tf, mid, atr_m15, now_ts,
                lookback_override=_qwen_lb[tf], cache_prefix="ds",
            )

        sp_atr = spr / atr_m15
        vel_z = cur_v / max(cur_sigma, 1e-4)
        state_json = {
            "sym": "XAUUSD",
            "atr": atr_m15,
            "spread_atr": sp_atr,
            "vel_z": vel_z,
            "mtf_str": 0.0,
            "mtf": mtf_block,
            "pos": {"n": 0, "net": 0, "pnl_atr": 0.0},
        }
        xtf, xg = state_json_to_tensors(state_json)

        # Jövőbeli realizált profit + MAE címke (szigorúan a tanító adaton <= 2026-10-31!)
        ret_20 = (closes[idx + 20] - mid) / atr_m15
        ret_40 = (closes[idx + 40] - mid) / atr_m15
        mfe_up = (float(np.max(highs[idx + 1 : idx + 41])) - mid) / atr_m15
        mae_up = (float(np.min(lows[idx + 1 : idx + 41])) - mid) / atr_m15
        mfe_dn = (mid - float(np.min(lows[idx + 1 : idx + 41]))) / atr_m15
        mae_dn = (mid - float(np.max(highs[idx + 1 : idx + 41]))) / atr_m15

        if sp_atr > 0.50:
            d_lbl, h_lbl, tp_lbl, r_lbl, w_val = 3, 0.0, 1.0, 0.2, 1.0
        elif ret_40 >= 1.2 and mae_up >= -0.75 and mfe_up >= 1.8:
            d_lbl, h_lbl, tp_lbl, r_lbl, w_val = 0, 1.0, min(3.2, max(1.8, mfe_up * 0.85)), 1.2, min(2.5, 1.0 + abs(ret_40) * 0.3)
        elif ret_40 <= -1.2 and mae_dn >= -0.75 and mfe_dn >= 1.8:
            d_lbl, h_lbl, tp_lbl, r_lbl, w_val = 1, 1.0, min(3.2, max(1.8, mfe_dn * 0.85)), 1.2, min(2.5, 1.0 + abs(ret_40) * 0.3)
        elif ret_20 >= 0.65 and mae_up >= -0.90:
            d_lbl, h_lbl, tp_lbl, r_lbl, w_val = 0, 0.0, 1.0, 1.0, 1.1
        elif ret_20 <= -0.65 and mae_dn >= -0.90:
            d_lbl, h_lbl, tp_lbl, r_lbl, w_val = 1, 0.0, 1.0, 1.0, 1.1
        else:
            d_lbl, h_lbl, tp_lbl, r_lbl, w_val = 2, 0.0, 1.0, 0.9, 0.9

        X_tf_list.append(xtf)
        X_g_list.append(xg)
        y_dir_list.append(d_lbl)
        y_hold_list.append(h_lbl)
        y_tp_list.append(tp_lbl)
        y_risk_list.append(r_lbl)
        w_list.append(w_val)

        if len(X_tf_list) % 500 == 0:
            print(f"  {len(X_tf_list):,} minta kész ({time.time()-t0:.1f}s)...", flush=True)

    X_tf = np.stack(X_tf_list)
    X_glob = np.stack(X_g_list)
    y_dir = np.array(y_dir_list, dtype=np.int64)
    y_hold = np.array(y_hold_list, dtype=np.float32)
    y_tp = np.array(y_tp_list, dtype=np.float32)
    y_risk = np.array(y_risk_list, dtype=np.float32)
    weights = np.array(w_list, dtype=np.float32)

    np.savez_compressed(out_npz, X_tf=X_tf, X_glob=X_glob, y_dir=y_dir, y_hold=y_hold, y_tp=y_tp, y_risk=y_risk, weights=weights)
    print(f"[Dataset] Mentve: {out_npz} | shape={X_tf.shape} | {time.time()-t0:.1f}s", flush=True)
    return X_tf, X_glob, y_dir, y_hold, y_tp, y_risk, weights


def train():
    X_tf, X_glob, y_dir, y_hold, y_tp, y_risk, weights = build_dataset()
    n = len(X_tf)
    split = int(n * 0.85)
    uniq, cnts = np.unique(y_dir, return_counts=True)
    print(f"[Train] N={n:,} (train={split:,}, val={n-split:,}) | Osztályok: {dict(zip(uniq.tolist(), cnts.tolist()))}", flush=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = HierarchicalMetaNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35)

    # Osztálykiegyenlítés
    cls_w = torch.ones(4, dtype=torch.float32, device=device)
    for c_i, c_n in zip(uniq, cnts):
        cls_w[int(c_i)] = float(n) / (len(uniq) * float(c_n))
    cls_w = torch.clamp(cls_w, 0.5, 4.0)

    train_ds = TensorDataset(
        torch.from_numpy(X_tf[:split]), torch.from_numpy(X_glob[:split]),
        torch.from_numpy(y_dir[:split]), torch.from_numpy(y_hold[:split]),
        torch.from_numpy(y_tp[:split]), torch.from_numpy(y_risk[:split]),
        torch.from_numpy(weights[:split]),
    )
    val_ds = TensorDataset(
        torch.from_numpy(X_tf[split:]), torch.from_numpy(X_glob[split:]),
        torch.from_numpy(y_dir[split:]), torch.from_numpy(y_hold[split:]),
        torch.from_numpy(y_tp[split:]), torch.from_numpy(y_risk[split:]),
        torch.from_numpy(weights[split:]),
    )
    tr_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    va_loader = DataLoader(val_ds, batch_size=512, shuffle=False)

    best_val = 1e9
    os.makedirs("/data/LGBM_copilot/models", exist_ok=True)
    save_path = "/data/LGBM_copilot/models/meta_nn_xauusd.pt"

    for ep in range(1, 36):
        model.train()
        tr_loss = 0.0
        for b_tf, b_g, b_d, b_h, b_tp, b_r, b_w in tr_loader:
            b_tf, b_g = b_tf.to(device), b_g.to(device)
            b_d, b_h, b_tp, b_r, b_w = b_d.to(device), b_h.to(device), b_tp.to(device), b_r.to(device), b_w.to(device)

            d_log, h_log, p_tp, p_r = model(b_tf, b_g)
            l_dir = (F.cross_entropy(d_log, b_d, weight=cls_w, reduction="none") * b_w).mean()
            l_hold = F.binary_cross_entropy_with_logits(h_log.squeeze(-1), b_h)
            l_tp = F.smooth_l1_loss(p_tp.squeeze(-1), b_tp)
            l_r = F.smooth_l1_loss(p_r.squeeze(-1), b_r)
            loss = l_dir + 0.6 * l_hold + 0.3 * l_tp + 0.3 * l_r

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item()) * len(b_tf)
        sched.step()

        model.eval()
        va_loss, va_acc, va_n = 0.0, 0, 0
        with torch.no_grad():
            for b_tf, b_g, b_d, b_h, b_tp, b_r, b_w in va_loader:
                b_tf, b_g = b_tf.to(device), b_g.to(device)
                b_d, b_h, b_tp, b_r = b_d.to(device), b_h.to(device), b_tp.to(device), b_r.to(device)
                d_log, h_log, p_tp, p_r = model(b_tf, b_g)
                l_dir = F.cross_entropy(d_log, b_d, weight=cls_w)
                l_hold = F.binary_cross_entropy_with_logits(h_log.squeeze(-1), b_h)
                l_tp = F.smooth_l1_loss(p_tp.squeeze(-1), b_tp)
                l_r = F.smooth_l1_loss(p_r.squeeze(-1), b_r)
                va_loss += float((l_dir + 0.6 * l_hold + 0.3 * l_tp + 0.3 * l_r).item()) * len(b_tf)
                va_acc += int((d_log.argmax(dim=-1) == b_d).sum().item())
                va_n += len(b_tf)
        va_loss /= max(1, va_n)
        if va_loss < best_val:
            best_val = va_loss
            torch.save({"model_state": model.state_dict(), "val_loss": va_loss, "val_acc": va_acc / max(1, va_n)}, save_path)
        if ep % 5 == 0 or ep == 1:
            print(f"  Epoch {ep:02d}/35 | tr_loss={tr_loss/split:.4f} | val_loss={va_loss:.4f} | val_acc={100*va_acc/max(1,va_n):.1f}%", flush=True)

    print(f"[Train] ✅ Legjobb Meta-NN mentve: {save_path} (best_val={best_val:.4f})", flush=True)


if __name__ == "__main__":
    train()
