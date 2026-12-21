#!/usr/bin/env python3
"""
Meta-NN + Csak az értékes 4 HMM csatorna (anom, uncert, trans_p, ll) betanítása
a meglévő féléves cache-en, majd azonnali 4 éjszakás OOS vizsga (12-01..12-04).
"""
import json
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


def build_hmm_augmented_ds():
    out_npz = "/data/LGBM_copilot/data/meta_nn_hmm_train_ds.npz"
    ds = np.load("/data/LGBM_copilot/data/meta_nn_train_ds.npz")
    if os.path.exists(out_npz):
        d = np.load(out_npz)
        return d["X_tf"], d["X_glob"], d["y_dir"], d["y_hold"], d["y_tp"], d["y_risk"], d["weights"]

    df = pd.read_parquet("/data/LGBM_copilot/data/xau_m1_halfyear_cache.parquet")
    detector = HMMAnomalyDetector(instrument="XAUUSD")
    indices = list(range(3000, len(df) - 45, 60))
    n_pts = min(len(indices), len(ds["y_dir"]))

    hmm_feats = np.zeros((n_pts, 4), dtype=np.float32)
    t0 = time.time()
    for k in range(n_pts):
        idx = indices[k]
        w_df = df.iloc[idx - 120 : idx + 1][["time", "open", "high", "low", "close"]]
        res = detector.detect(w_df)
        if res and res.get("anomaly_level") != "insufficient_data":
            hmm_feats[k, 0] = float(np.clip(float(res.get("anomaly_score", 0.0)), 0.0, 1.0))
            hmm_feats[k, 1] = float(np.clip(1.0 - float(res.get("state_confidence", 1.0)), 0.0, 1.0))
            hmm_feats[k, 2] = float(np.clip(float(res.get("transition_prob", 0.0)), 0.0, 1.0))
            hmm_feats[k, 3] = float(np.clip(float(res.get("log_likelihood", 0.0)), -30.0, 30.0)) / 10.0

    X_glob_new = np.concatenate([ds["X_glob"][:n_pts], hmm_feats], axis=1)
    np.savez_compressed(
        out_npz,
        X_tf=ds["X_tf"][:n_pts],
        X_glob=X_glob_new,
        y_dir=ds["y_dir"][:n_pts],
        y_hold=ds["y_hold"][:n_pts],
        y_tp=ds["y_tp"][:n_pts],
        y_risk=ds["y_risk"][:n_pts],
        weights=ds["weights"][:n_pts],
    )
    print(f"[HMM+NN Dataset] Kész ({n_pts:,} minta, {time.time()-t0:.1f}s) -> {out_npz}", flush=True)
    return ds["X_tf"][:n_pts], X_glob_new, ds["y_dir"][:n_pts], ds["y_hold"][:n_pts], ds["y_tp"][:n_pts], ds["y_risk"][:n_pts], ds["weights"][:n_pts]


def train_and_eval():
    X_tf, X_glob, y_dir, y_hold, y_tp, y_risk, weights = build_hmm_augmented_ds()
    n = len(X_tf)
    split = int(n * 0.85)
    uniq, cnts = np.unique(y_dir, return_counts=True)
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
    save_path = "/data/LGBM_copilot/models/meta_nn_xauusd_hmm.pt"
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
            torch.save({"model_state": model.state_dict(), "val_loss": va_loss}, save_path)
    print(f"[Train HMM+NN] Mentve: {save_path} (best_val={best_val:.4f})", flush=True)

    # 4 éjszakás OOS vizsga élő HMM csatornával (monkeypatch SMCFeatureExtractor.extract_mtf_json-ba csatoljuk a hmm dict-et)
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
    nn_ctrl = MetaNNController(model_path=save_path)
    nights = [
        ("2026-12-01", "2026-12-01 00:00:00", "2026-12-01 06:00:00"),
        ("2026-12-02", "2026-12-02 00:00:00", "2026-12-02 06:00:00"),
        ("2026-12-03", "2026-12-03 00:00:00", "2026-12-03 06:00:00"),
        ("2026-12-04", "2026-12-04 01:58:53", "2026-12-04 05:21:56"),
    ]
    tot_pl = 0.0
    for lbl, s, e in nights:
        cd = prepare_causal_night_data(df_all, s, e, "XAUUSD")
        r = run_qwen_assisted_night(cd, qwen_ctrl=nn_ctrl, params=params, symbol="XAUUSD", initial_balance=20000.0, rtt_ms=500.0, qwen_cache_sec=30.0)
        tot_pl += r["net_pl"]
        print(f"{lbl} [META-NN+HMM]: {r}", flush=True)
    print(f"ÖSSZESEN [META-NN+HMM]: ${tot_pl:+.2f}", flush=True)


if __name__ == "__main__":
    train_and_eval()
