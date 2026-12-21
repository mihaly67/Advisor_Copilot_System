#!/usr/bin/env python3
"""
Felgyorsított tick-szintű "Mi lett volna ha" (Counterfactual Shadow) Meta-NN+HMM tanító.
Teljesen elszigetelt az élő rendszertől és az éles modellektől!

A meglévő fél éves kauzális MTF+HMM jellemzőket (meta_nn_hmm_train_ds.npz) párosítja
a 104.7M nyers tick CSV-ből számolt valós 0.7s késleltetésű tick-kinematikával és
tick-szintű 'Mi lett volna ha' (+120s/+300s MFE/MAE/PnL) kimenetel-címkékkel.

Kimenetek:
  - Dataset: /data/LGBM_copilot/data/meta_nn_cf_hmm_ds.npz
  - Modell : /data/LGBM_copilot/models/meta_nn_xauusd_cf_hmm.pt
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hmm_anomaly_detector import HMMAnomalyDetector
from meta_nn_controller import HierarchicalMetaNN, MetaNNController
from overnight_leakfree_exam import prepare_causal_night_data
from qwen_overnight_ab_exam import run_qwen_assisted_night

TICK_CSV = "/data/LGBM_copilot/data/raw/XAUUSD/XAUUSD_training_tick.csv"
M1_PARQUET = "/data/LGBM_copilot/data/xau_m1_halfyear_cache.parquet"
BASE_HMM_NPZ = "/data/LGBM_copilot/data/meta_nn_hmm_train_ds.npz"
OUT_NPZ = "/data/LGBM_copilot/data/meta_nn_cf_hmm_ds.npz"
OUT_MODEL = "/data/LGBM_copilot/models/meta_nn_xauusd_cf_hmm.pt"
LIVE_MODEL = "/data/LGBM_copilot/models/meta_nn_xauusd_hmm.pt"

LATENCY_SEC = 0.70


def _compute_tick_kinematics(t_arr: np.ndarray, b_arr: np.ndarray, a_arr: np.ndarray, idx: int):
    t_now = float(t_arr[idx])
    b_now = float(b_arr[idx])
    spr = max(0.0, float(a_arr[idx]) - b_now)
    lo = max(0, idx - 120)
    t_win = t_arr[lo : idx + 1]
    b_win = b_arr[lo : idx + 1]
    if len(t_win) < 4:
        return 0.0, 0.2, spr
    ref_b = float(b_win[0])
    ref_t = float(t_win[0])
    for j in range(len(t_win) - 1, -1, -1):
        if t_now - float(t_win[j]) >= 0.8:
            ref_t = float(t_win[j])
            ref_b = float(b_win[j])
            break
    dt = max(0.15, t_now - ref_t)
    v = (b_now - ref_b) / dt
    sigma = max(0.2, float(np.std(b_win[-25:])))
    return float(v), float(sigma), float(spr)


def _eval_counterfactual_window(
    t_arr: np.ndarray,
    b_arr: np.ndarray,
    a_arr: np.ndarray,
    idx0: int,
    atr_m15: float,
):
    t0 = float(t_arr[idx0])
    i_fill = int(np.searchsorted(t_arr, t0 + LATENCY_SEC, side="left"))
    i_end = int(np.searchsorted(t_arr, t0 + 300.0, side="right"))
    if i_fill >= len(t_arr) or i_end - i_fill < 5:
        return None

    buy_entry = float(a_arr[i_fill])
    sell_entry = float(b_arr[i_fill])
    i_120 = min(i_end, max(i_fill + 1, int(np.searchsorted(t_arr, t0 + 120.0, side="right"))))

    bids_120 = b_arr[i_fill:i_120]
    asks_120 = a_arr[i_fill:i_120]
    bids_300 = b_arr[i_fill:i_end]
    asks_300 = a_arr[i_fill:i_end]

    pnl120_b = float(bids_120[-1]) - buy_entry
    pnl120_s = sell_entry - float(asks_120[-1])
    pnl300_b = float(bids_300[-1]) - buy_entry
    pnl300_s = sell_entry - float(asks_300[-1])

    mfe120_b = max(0.0, float(np.max(bids_120)) - buy_entry)
    mae120_b = max(0.0, buy_entry - float(np.min(bids_120)))
    mfe120_s = max(0.0, sell_entry - float(np.min(asks_120)))
    mae120_s = max(0.0, float(np.max(asks_120)) - sell_entry)

    mfe300_b = max(0.0, float(np.max(bids_300)) - buy_entry)
    mfe300_s = max(0.0, sell_entry - float(np.min(asks_300)))

    sc_buy = (pnl120_b + 0.45 * mfe300_b - 0.85 * mae120_b) / atr_m15
    sc_sell = (pnl120_s + 0.45 * mfe300_s - 0.85 * mae120_s) / atr_m15

    edge_thr = 0.06
    if sc_buy > edge_thr and sc_sell > edge_thr:
        y_dir = 3
        best_sc = max(sc_buy, sc_sell)
        best_mfe = max(mfe300_b, mfe300_s)
        best_mae = min(mae120_b, mae120_s)
    elif sc_buy > sc_sell + 0.04 and sc_buy > edge_thr:
        y_dir = 1
        best_sc = sc_buy
        best_mfe = mfe300_b
        best_mae = mae120_b
    elif sc_sell > sc_buy + 0.04 and sc_sell > edge_thr:
        y_dir = 2
        best_sc = sc_sell
        best_mfe = mfe300_s
        best_mae = mae120_s
    else:
        y_dir = 0
        best_sc = 0.0
        best_mfe = 0.0
        best_mae = max(mae120_b, mae120_s)

    if y_dir == 1:
        y_hold = 1.0 if (pnl300_b > pnl120_b and mae120_b < 0.35 * atr_m15) else 0.0
    elif y_dir == 2:
        y_hold = 1.0 if (pnl300_s > pnl120_s and mae120_s < 0.35 * atr_m15) else 0.0
    else:
        y_hold = 0.0

    y_tp = float(np.clip(1.0 + (best_mfe / max(atr_m15, 0.3)) * 1.5, 0.8, 3.5))
    mae_ratio = best_mae / max(atr_m15, 0.3)
    y_risk = float(np.clip(1.25 - 0.8 * mae_ratio, 0.35, 1.50))
    weight = float(np.clip(1.0 + abs(best_sc) * 1.2, 0.6, 3.0))
    return y_dir, y_hold, y_tp, y_risk, weight


def build_counterfactual_dataset():
    if os.path.exists(OUT_NPZ):
        print(f"[CF Dataset] Cache betöltése: {OUT_NPZ}", flush=True)
        d = np.load(OUT_NPZ)
        return d["X_tf"], d["X_glob"], d["y_dir"], d["y_hold"], d["y_tp"], d["y_risk"], d["weights"]

    t0 = time.time()
    base = np.load(BASE_HMM_NPZ)
    X_tf_base = base["X_tf"]
    X_glob_base = base["X_glob"].copy()
    y_dir_out = base["y_dir"].copy()
    y_hold_out = base["y_hold"].copy()
    y_tp_out = base["y_tp"].copy()
    y_risk_out = base["y_risk"].copy()
    w_out = base["weights"].copy()

    m1_df = pd.read_parquet(M1_PARQUET)
    indices = np.arange(3000, len(m1_df) - 45, 60)[: len(X_tf_base)]
    m1_times = m1_df["time"].to_numpy(dtype=np.float64)
    m1_highs = m1_df["high"].to_numpy(dtype=np.float64)
    m1_lows = m1_df["low"].to_numpy(dtype=np.float64)
    m1_closes = m1_df["close"].to_numpy(dtype=np.float64)

    target_times = m1_times[indices]
    atr_arr = np.empty(len(indices), dtype=np.float64)
    for k, idx in enumerate(indices):
        tr14 = np.maximum(
            m1_highs[idx - 14 : idx] - m1_lows[idx - 14 : idx],
            np.maximum(
                np.abs(m1_highs[idx - 14 : idx] - m1_closes[idx - 15 : idx - 1]),
                np.abs(m1_lows[idx - 14 : idx] - m1_closes[idx - 15 : idx - 1]),
            ),
        )
        atr_arr[k] = max(float(np.mean(tr14)) * 3.5, 0.3)

    matched = 0
    chunk_idx = 0
    total_ticks = 0
    print(f"[CF Dataset] {len(target_times):,} kauzális pont párosítása a 104.7M tick CSV-vel...", flush=True)

    for chunk in pd.read_csv(TICK_CSV, usecols=["Timestamp", "Bid", "Ask"], chunksize=2_000_000):
        chunk_idx += 1
        ts = pd.to_datetime(chunk["Timestamp"], format="%Y.%m.%d %H:%M:%S.%f", errors="coerce")
        valid = ts.notna()
        if not valid.any():
            continue
        t_arr = ((ts[valid] - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)).to_numpy(dtype=np.float64)
        b_arr = chunk.loc[valid, "Bid"].to_numpy(dtype=np.float64)
        a_arr = chunk.loc[valid, "Ask"].to_numpy(dtype=np.float64)
        total_ticks += len(t_arr)

        t_min, t_max = float(t_arr[0]), float(t_arr[-1])
        # Csak azok a target_times indexek, amelyek beleesnek ebbe a tick chunkba (+300s margóval)
        in_chunk = np.where((target_times >= t_min + 5.0) & (target_times <= t_max - 310.0))[0]
        if len(in_chunk) > 0:
            tick_pos = np.searchsorted(t_arr, target_times[in_chunk], side="left")
            for k_local, i_tick in zip(in_chunk, tick_pos):
                if abs(float(t_arr[i_tick]) - float(target_times[k_local])) > 60.0:
                    continue
                atr_m15 = float(atr_arr[k_local])
                cf = _eval_counterfactual_window(t_arr, b_arr, a_arr, int(i_tick), atr_m15)
                if cf is None:
                    continue
                y_d, y_h, y_tp, y_r, w_val = cf
                cur_v, cur_sigma, spr = _compute_tick_kinematics(t_arr, b_arr, a_arr, int(i_tick))
                # Tick-szintű spread_atr és vel_z frissítése X_glob-ban (index 1 és 2)
                X_glob_base[k_local, 1] = float(np.clip(spr / atr_m15, 0.0, 2.0))
                X_glob_base[k_local, 2] = float(np.tanh((cur_v / max(cur_sigma, 1e-4)) / 3.0))
                y_dir_out[k_local] = y_d
                y_hold_out[k_local] = y_h
                y_tp_out[k_local] = y_tp
                y_risk_out[k_local] = y_r
                w_out[k_local] = w_val
                matched += 1

        if chunk_idx % 10 == 0 or matched > 0 and chunk_idx % 5 == 0:
            print(
                f"  [Chunk {chunk_idx}] Tickek: {total_ticks:,} | Tick-CF párosítva: {matched:,} | {time.time()-t0:.1f}s",
                flush=True,
            )

    np.savez_compressed(
        OUT_NPZ,
        X_tf=X_tf_base,
        X_glob=X_glob_base,
        y_dir=y_dir_out,
        y_hold=y_hold_out,
        y_tp=y_tp_out,
        y_risk=y_risk_out,
        weights=w_out,
    )
    print(f"[CF Dataset] Kész! Összes: {len(X_tf_base):,}, ebből Tick-CF: {matched:,} ({time.time()-t0:.1f}s) -> {OUT_NPZ}", flush=True)
    return X_tf_base, X_glob_base, y_dir_out, y_hold_out, y_tp_out, y_risk_out, w_out


def train_cf_model(X_tf, X_glob, y_dir, y_hold, y_tp, y_risk, weights):
    n = len(X_tf)
    split = int(n * 0.85)
    uniq, cnts = np.unique(y_dir, return_counts=True)
    print(f"[Train CF] Minták: {n:,} | Osztályok: {dict(zip(uniq.tolist(), cnts.tolist()))}", flush=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = HierarchicalMetaNN(glob_dim=10).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35)

    cls_w = torch.ones(4, dtype=torch.float32, device=device)
    for c_i, c_n in zip(uniq, cnts):
        cls_w[int(c_i)] = float(n) / (len(uniq) * float(c_n))
    cls_w = torch.clamp(cls_w, 0.5, 4.0)

    tr_loader = DataLoader(TensorDataset(
        torch.from_numpy(X_tf[:split]), torch.from_numpy(X_glob[:split]),
        torch.from_numpy(y_dir[:split]), torch.from_numpy(y_hold[:split]),
        torch.from_numpy(y_tp[:split]), torch.from_numpy(y_risk[:split]),
        torch.from_numpy(weights[:split]),
    ), batch_size=256, shuffle=True)
    va_loader = DataLoader(TensorDataset(
        torch.from_numpy(X_tf[split:]), torch.from_numpy(X_glob[split:]),
        torch.from_numpy(y_dir[split:]), torch.from_numpy(y_hold[split:]),
        torch.from_numpy(y_tp[split:]), torch.from_numpy(y_risk[split:]),
    ), batch_size=512, shuffle=False)

    best_val = 1e9
    for ep in range(1, 36):
        model.train()
        for b_tf, b_g, b_d, b_h, b_tp, b_r, b_w in tr_loader:
            b_tf, b_g = b_tf.to(device), b_g.to(device)
            b_d, b_h, b_tp, b_r, b_w = b_d.to(device), b_h.to(device), b_tp.to(device), b_r.to(device), b_w.to(device)
            d_log, h_log, p_tp, p_r = model(b_tf, b_g)
            loss = (F.cross_entropy(d_log, b_d, weight=cls_w, reduction="none") * b_w).mean() \
                 + 0.6 * F.binary_cross_entropy_with_logits(h_log.squeeze(-1), b_h) \
                 + 0.3 * F.smooth_l1_loss(p_tp.squeeze(-1), b_tp) \
                 + 0.3 * F.smooth_l1_loss(p_r.squeeze(-1), b_r)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        va_loss, va_n = 0.0, 0
        with torch.no_grad():
            for b_tf, b_g, b_d, b_h, b_tp, b_r in va_loader:
                b_tf, b_g = b_tf.to(device), b_g.to(device)
                b_d, b_h, b_tp, b_r = b_d.to(device), b_h.to(device), b_tp.to(device), b_r.to(device)
                d_log, h_log, p_tp, p_r = model(b_tf, b_g)
                l = F.cross_entropy(d_log, b_d, weight=cls_w) + 0.6 * F.binary_cross_entropy_with_logits(h_log.squeeze(-1), b_h) \
                    + 0.3 * F.smooth_l1_loss(p_tp.squeeze(-1), b_tp) + 0.3 * F.smooth_l1_loss(p_r.squeeze(-1), b_r)
                va_loss += float(l.item()) * len(b_tf); va_n += len(b_tf)
        va_loss /= max(1, va_n)
        if va_loss < best_val:
            best_val = va_loss
            torch.save({"model_state": model.state_dict(), "val_loss": va_loss}, OUT_MODEL)
    print(f"[Train CF] Külön modell mentve: {OUT_MODEL} (best_val={best_val:.4f})", flush=True)


def eval_oos_head_to_head():
    import json
    from qwen_meta_controller import SMCFeatureExtractor
    orig_extract = SMCFeatureExtractor.extract_mtf_json
    det = HMMAnomalyDetector(instrument="XAUUSD")

    def extract_with_hmm(self, smc_engine, symbol, bars_m1, *args, **kwargs):
        out = orig_extract(self, smc_engine, symbol, bars_m1, *args, **kwargs)
        if bars_m1 and len(bars_m1) >= 60:
            r = det.detect(pd.DataFrame(bars_m1[-120:]))
            if r and r.get("anomaly_level") != "insufficient_data":
                out["hmm"] = {
                    "anom": float(r.get("anomaly_score", 0.0)),
                    "uncert": 1.0 - float(r.get("state_confidence", 1.0)),
                    "trans_p": float(r.get("transition_prob", 0.0)),
                    "ll": float(r.get("log_likelihood", 0.0)),
                }
        return out

    SMCFeatureExtractor.extract_mtf_json = extract_with_hmm
    with open("/data/LGBM_copilot/state/optuna_sniper_params.json") as f:
        params = json.load(f)
    df_all = pd.read_csv("/data/LGBM_copilot/logs/grid55_analytics.csv")
    ctrl_live = MetaNNController(model_path=LIVE_MODEL, device="cpu")
    ctrl_cf = MetaNNController(model_path=OUT_MODEL, device="cpu")
    nights = [
        ("2026-12-01", "2026-12-01 00:00:00", "2026-12-01 06:00:00"),
        ("2026-12-02", "2026-12-02 00:00:00", "2026-12-02 06:00:00"),
        ("2026-12-03", "2026-12-03 00:00:00", "2026-12-03 06:00:00"),
        ("2026-12-04", "2026-12-04 01:58:53", "2026-12-04 05:21:56"),
    ]

    print("\n=== OOS VAKTESZT: LIVE Meta-NN+HMM vs KÜLÖN CF-Tick Meta-NN+HMM ===", flush=True)
    tot_live, tot_cf = 0.0, 0.0
    for lbl, s, e in nights:
        cd = prepare_causal_night_data(df_all, s, e, "XAUUSD")
        rl = run_qwen_assisted_night(cd, qwen_ctrl=ctrl_live, params=params, symbol="XAUUSD", initial_balance=20000.0, rtt_ms=500.0, qwen_cache_sec=60.0)
        rc = run_qwen_assisted_night(cd, qwen_ctrl=ctrl_cf, params=params, symbol="XAUUSD", initial_balance=20000.0, rtt_ms=500.0, qwen_cache_sec=60.0)
        pl, pc = rl["net_pl"], rc["net_pl"]
        tot_live += pl; tot_cf += pc
        print(f"  {lbl} | LIVE: {rl}", flush=True)
        print(f"  {lbl} | CF-Tick: {rc}", flush=True)
    print(f"ÖSSZESEN | LIVE Meta-NN+HMM: ${tot_live:+.2f} | CF-Tick Meta-NN+HMM: ${tot_cf:+.2f}", flush=True)


if __name__ == "__main__":
    if "--eval-only" not in sys.argv:
        data = build_counterfactual_dataset()
        train_cf_model(*data)
    eval_oos_head_to_head()
