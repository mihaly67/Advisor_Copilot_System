#!/usr/bin/env python3
"""
cnn_chart_vision.py — ACADEMY-02B: 2D Candle+Wick+EMA20+SMC CNN Ablation Exam.

Jiang-Kelly-Xiu style scale-free pixel tensors:
  - Window sizes: W=24 (2h -> 4x32x24) and W=36 (3h -> 4x32x36)
  - 4 causal channels: (0) signed candle body, (1) wicks, (2) EMA20 trajectory, (3) active causal SMC zones
  - Compact 3-layer 2D CNN (Conv2d + BatchNorm2d + LeakyReLU + Dropout(0.4) + GlobalAvgPool)
Strict ablation against TCN + SMC on 4 blind expanding WF years (2023-2026, 3d embargo).
Saves pre-2026/pre-Nov2026 checkpoints ONLY IF CNN earns GO!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy import (
    BAR_SEC,
    EMBARGO_SEC,
    HORIZONS_ALL,
    HORIZONS_SHORT,
    MODELS_DIR,
    WF_YEARS,
)
from wingman_academy.data_5m_1m import (
    compute_atr_array,
    compute_exact_1m_labels,
    load_5m_and_1m,
    make_cutoff_split,
    make_expanding_splits,
)
from wingman_academy.smc_short_horizon import build_causal_smc_features

IMG_H = 32
WARMUP_5M = 60


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Fast Numba Scale-Free 4-Channel Causal Image Renderer
# ---------------------------------------------------------------------------
@njit(cache=False)
def render_batch_4ch(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    ema20: np.ndarray,
    zones: np.ndarray,  # (N, 4): [bull_bot, bull_top, bear_bot, bear_top]
    end_indices: np.ndarray,
    win_w: int,
    img_h: int,
) -> np.ndarray:
    """Render `(B, 4, img_h, win_w)` float32 strictly causal scale-free tensors."""
    bs = len(end_indices)
    out = np.zeros((bs, 4, img_h, win_w), dtype=np.float32)
    h_max_idx = img_h - 1

    for bi in range(bs):
        e = end_indices[bi]
        s = e - win_w + 1
        if s < 0:
            continue

        y_min = 1e30
        y_max = -1e30
        for t in range(s, e + 1):
            if l[t] < y_min:
                y_min = l[t]
            if h[t] > y_max:
                y_max = h[t]
        span = y_max - y_min
        if span <= 1e-9:
            span = 1.0
        inv_span = float(h_max_idx) / span

        for col in range(win_w):
            t = s + col
            ot = o[t]
            ht = h[t]
            lt = l[t]
            ct = c[t]
            et = ema20[t]

            # Channel 0: signed candle body
            b_lo = ot if ot < ct else ct
            b_hi = ct if ct >= ot else ot
            r_blo = int((b_lo - y_min) * inv_span)
            r_bhi = int((b_hi - y_min) * inv_span)
            if r_blo < 0:
                r_blo = 0
            elif r_blo > h_max_idx:
                r_blo = h_max_idx
            if r_bhi < 0:
                r_bhi = 0
            elif r_bhi > h_max_idx:
                r_bhi = h_max_idx
            sign = 1.0 if ct >= ot else -1.0
            for r in range(r_blo, r_bhi + 1):
                out[bi, 0, h_max_idx - r, col] = sign

            # Channel 1: full wick/range
            r_lo = int((lt - y_min) * inv_span)
            r_hi = int((ht - y_min) * inv_span)
            if r_lo < 0:
                r_lo = 0
            elif r_lo > h_max_idx:
                r_lo = h_max_idx
            if r_hi < 0:
                r_hi = 0
            elif r_hi > h_max_idx:
                r_hi = h_max_idx
            for r in range(r_lo, r_hi + 1):
                out[bi, 1, h_max_idx - r, col] = 1.0

            # Channel 2: EMA20 line
            r_e = int((et - y_min) * inv_span)
            if 0 <= r_e <= h_max_idx:
                out[bi, 2, h_max_idx - r_e, col] = 1.0

        # Channel 3: active causal SMC zones AT `end_idx` ONLY
        bb = zones[e, 0]
        bt = zones[e, 1]
        if np.isfinite(bb) and np.isfinite(bt) and bt > bb:
            rb0 = int((bb - y_min) * inv_span)
            rb1 = int((bt - y_min) * inv_span)
            if rb1 >= 0 and rb0 <= h_max_idx:
                if rb0 < 0:
                    rb0 = 0
                if rb1 > h_max_idx:
                    rb1 = h_max_idx
                for r in range(rb0, rb1 + 1):
                    rr = h_max_idx - r
                    for col in range(win_w):
                        out[bi, 3, rr, col] = 1.0

        sb = zones[e, 2]
        st = zones[e, 3]
        if np.isfinite(sb) and np.isfinite(st) and st > sb:
            rs0 = int((sb - y_min) * inv_span)
            rs1 = int((st - y_min) * inv_span)
            if rs1 >= 0 and rs0 <= h_max_idx:
                if rs0 < 0:
                    rs0 = 0
                if rs1 > h_max_idx:
                    rs1 = h_max_idx
                for r in range(rs0, rs1 + 1):
                    rr = h_max_idx - r
                    for col in range(win_w):
                        out[bi, 3, rr, col] = -1.0

    return out


# ---------------------------------------------------------------------------
# Compact 3-Layer 2D CNN (GPU < 1ms)
# ---------------------------------------------------------------------------
class ChartVisionCNN2D(nn.Module):
    def __init__(self, in_ch: int = 4, n_out: int = 4, dropout: float = 0.40):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.LeakyReLU(0.1, inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(96, n_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(x))


def measure_gpu_latency_ms(model: nn.Module, win_w: int, device: torch.device) -> float:
    model.eval()
    x = torch.randn(1, 4, IMG_H, win_w, device=device)
    with torch.no_grad():
        for _ in range(30):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_rep = 200
        for _ in range(n_rep):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0 / n_rep
    return round(float(dt), 4)


def train_predict_cnn(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    ema20: np.ndarray,
    zones: np.ndarray,
    y_short: np.ndarray,
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    tst_idx: np.ndarray,
    win_w: int,
    device: torch.device,
    batch_size: int = 512,
    max_epochs: int = 12,
    patience: int = 3,
    max_batches_per_epoch: int = 160,
    seed: int = 42,
    return_state: bool = False,
) -> Dict[str, Any]:
    set_seed(seed)
    model = ChartVisionCNN2D(in_ch=4, n_out=y_short.shape[1], dropout=0.40).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=5e-5)

    y_f32 = np.nan_to_num(y_short, nan=0.0).astype(np.float32)
    # Fixed subsample for fast deterministic inner_val ES (max 20k)
    val_es = val_idx[:: max(1, len(val_idx) // 20_000)] if len(val_idx) > 20_000 else val_idx

    best_val = float("inf")
    best_ep = 0
    best_state = None
    bad_ep = 0
    rng = np.random.default_rng(seed)

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = rng.permutation(fit_idx)[: max_batches_per_epoch * batch_size]
        for s in range(0, len(perm), batch_size):
            b_idx = perm[s : s + batch_size].astype(np.int64)
            if len(b_idx) < 32:
                continue
            bx_np = render_batch_4ch(o, h, l, c, ema20, zones, b_idx, win_w, IMG_H)
            bx = torch.from_numpy(bx_np).to(device, non_blocking=True)
            by = torch.from_numpy(y_f32[b_idx]).to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        vsum = 0.0
        vcnt = 0
        with torch.no_grad():
            for s in range(0, len(val_es), batch_size):
                b_idx = val_es[s : s + batch_size].astype(np.int64)
                bx = torch.from_numpy(render_batch_4ch(o, h, l, c, ema20, zones, b_idx, win_w, IMG_H)).to(device)
                by = torch.from_numpy(y_f32[b_idx]).to(device)
                vsum += float(F.binary_cross_entropy_with_logits(model(bx), by, reduction="sum").item()) / y_short.shape[1]
                vcnt += len(b_idx)
        vl = vsum / max(vcnt, 1)
        if vl < best_val - 1e-6:
            best_val = vl
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_ep = 0
        else:
            bad_ep += 1
            if bad_ep >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    def _pred(idx_arr: np.ndarray) -> np.ndarray:
        ps = []
        with torch.no_grad():
            for s in range(0, len(idx_arr), batch_size * 2):
                b_idx = idx_arr[s : s + batch_size * 2].astype(np.int64)
                bx = torch.from_numpy(render_batch_4ch(o, h, l, c, ema20, zones, b_idx, win_w, IMG_H)).to(device)
                ps.append(torch.sigmoid(model(bx)).cpu().numpy())
        return np.concatenate(ps, axis=0).astype(np.float32) if ps else np.zeros((0, y_short.shape[1]), dtype=np.float32)

    val_p = _pred(val_idx)
    tst_p = _pred(tst_idx)
    lat_ms = measure_gpu_latency_ms(model, win_w, device) if device.type == "cuda" else 0.0
    out: Dict[str, Any] = {
        "val_p": val_p,
        "test_p": tst_p,
        "best_epoch": int(best_ep),
        "best_val_loss": round(float(best_val), 6),
        "latency_ms": lat_ms,
    }
    if return_state:
        out["state_dict"] = best_state
    return out


# ---------------------------------------------------------------------------
# Strict Ablation: TCN + SMC vs TCN + SMC + CNN
# ---------------------------------------------------------------------------
def _run_ablation_against_tcn_smc(
    cnn_oos: pd.DataFrame,
    win_w: int,
) -> Dict[str, Any]:
    p01 = MODELS_DIR / "academy01_oos_preds.parquet"
    p02 = MODELS_DIR / "academy02_oos_preds.parquet"
    if not (p01.exists() and p02.exists()):
        return {"status": "missing_upstream_oos"}

    df1 = pd.read_parquet(p01)
    df2 = pd.read_parquet(p02)
    m = df1.merge(df2, on=["ts", "close_ts", "year"], how="inner").merge(
        cnn_oos, on=["ts", "close_ts", "year"], how="inner"
    )
    if m.empty:
        return {"status": "empty_merge"}

    out: Dict[str, Any] = {"n_merged": int(len(m)), "by_horizon": {}}
    # Expanding meta-blend: fit LogReg blend weights on prior years ONLY (strictly zero leakage!)
    for h in HORIZONS_SHORT:
        hk = f"+{h}m"
        tc = m[f"tcn_p_{h}m"].to_numpy(dtype=np.float64)
        sm = m[f"smc_lgb_p_{h}m"].to_numpy(dtype=np.float64)
        cn = m[f"cnn_w{win_w}_p_{h}m"].to_numpy(dtype=np.float64)
        yy = m[f"y_dir_{h}m"].to_numpy(dtype=np.int32)
        yrs = m["year"].to_numpy(dtype=np.int32)

        corr_tcn = float(np.corrcoef(tc, cn)[0, 1]) if np.std(cn) > 1e-8 else 0.0
        corr_smc = float(np.corrcoef(sm, cn)[0, 1]) if np.std(cn) > 1e-8 else 0.0

        yr_res = {}
        gain_yrs = 0
        for yr in (2024, 2025, 2026):
            tr = yrs < yr
            te = yrs == yr
            if tr.sum() < 500 or te.sum() < 500:
                continue
            X2_tr, X2_te = np.column_stack([tc[tr], sm[tr]]), np.column_stack([tc[te], sm[te]])
            X3_tr, X3_te = np.column_stack([tc[tr], sm[tr], cn[tr]]), np.column_stack([tc[te], sm[te], cn[te]])
            m2 = LogisticRegression(C=0.5).fit(X2_tr, yy[tr])
            m3 = LogisticRegression(C=0.5).fit(X3_tr, yy[tr])
            p2 = m2.predict_proba(X2_te)[:, 1]
            p3 = m3.predict_proba(X3_te)[:, 1]
            auc_cnn = float(roc_auc_score(yy[te], cn[te]))
            auc2 = float(roc_auc_score(yy[te], p2))
            auc3 = float(roc_auc_score(yy[te], p3))
            diff = auc3 - auc2
            if diff > 0.0005:
                gain_yrs += 1
            yr_res[str(yr)] = {
                "auc_cnn": round(auc_cnn, 4),
                "auc_tcn_smc": round(auc2, 4),
                "auc_tcn_smc_cnn": round(auc3, 4),
                "auc_delta": round(diff, 5),
            }
        # Also report equal-weight 2023 raw check
        te23 = yrs == 2023
        if te23.sum() > 500:
            p2_23 = 0.5 * tc[te23] + 0.5 * sm[te23]
            p3_23 = (tc[te23] + sm[te23] + cn[te23]) / 3.0
            a2 = float(roc_auc_score(yy[te23], p2_23))
            a3 = float(roc_auc_score(yy[te23], p3_23))
            if (a3 - a2) > 0.0005:
                gain_yrs += 1
            yr_res["2023"] = {
                "auc_cnn": round(float(roc_auc_score(yy[te23], cn[te23])), 4),
                "auc_tcn_smc": round(a2, 4),
                "auc_tcn_smc_cnn": round(a3, 4),
                "auc_delta": round(a3 - a2, 5),
            }
        out["by_horizon"][hk] = {
            "corr_with_tcn": round(corr_tcn, 4),
            "corr_with_smc": round(corr_smc, 4),
            "gain_yrs_of_4": int(gain_yrs),
            "years": yr_res,
        }
    return out


def run_academy02b() -> Dict[str, Any]:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== ACADEMY-02B: 2D Candle+Wick CNN Ablation on {device} ===", flush=True)

    df_5m, (m1_ts, m1_o, m1_h, m1_l, m1_c) = load_5m_and_1m()
    ts_5m = df_5m["ts"].to_numpy(dtype=np.int64)
    o = df_5m["open"].to_numpy(dtype=np.float64)
    h = df_5m["high"].to_numpy(dtype=np.float64)
    l = df_5m["low"].to_numpy(dtype=np.float64)
    c = df_5m["close"].to_numpy(dtype=np.float64)
    ema20 = pd.Series(c).ewm(span=20, adjust=False).mean().to_numpy(dtype=np.float64)
    atr_5m = compute_atr_array(df_5m)

    zones_path = MODELS_DIR / "academy02_active_zones.npz"
    if zones_path.exists():
        zz = np.load(zones_path)
        assert np.array_equal(zz["ts"], ts_5m), "Zone cache timestamp mismatch!"
        zones = zz["zones"].astype(np.float64)
    else:
        _, _, z_raw = build_causal_smc_features(df_5m)
        zones = z_raw.astype(np.float64)

    lbl_all = compute_exact_1m_labels(ts_5m, c, atr_5m, m1_ts, m1_h, m1_l, m1_c, bar_sec=BAR_SEC)
    short_pos = [HORIZONS_ALL.index(hh) for hh in HORIZONS_SHORT]
    y_short = lbl_all["y_dir"][:, short_pos]
    ret_short = lbl_all["ret_pts"][:, short_pos]
    eligible = (np.arange(len(df_5m)) >= WARMUP_5M) & np.all(lbl_all["valid_dir"][:, short_pos], axis=1)

    report: Dict[str, Any] = {
        "ticket": "ACADEMY-02B",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "windows": [24, 36],
        "horizons": list(HORIZONS_SHORT),
        "by_window": {},
        "ablation": {},
    }

    oos_by_year: Dict[int, pd.DataFrame] = {}
    saved_pre26_states: Dict[int, Any] = {}

    for win_w in (24, 36):
        print(f"\n--- Window W={win_w} ({win_w*5} min, 4x32x{win_w}) ---", flush=True)
        w_rep: Dict[str, Any] = {"years": {}, "latency_ms": 0.0}
        lats = []
        for yr in WF_YEARS:
            t_yr = time.time()
            sp = make_expanding_splits(ts_5m, lbl_all["label_end_ts"], yr, EMBARGO_SEC, fit_frac=0.85)
            fi = np.flatnonzero(sp["fit_mask"] & eligible)
            vi = np.flatnonzero(sp["val_mask"] & eligible)
            ti = np.flatnonzero(sp["test_mask"] & eligible)
            res = train_predict_cnn(
                o, h, l, c, ema20, zones, y_short, fi, vi, ti,
                win_w=win_w, device=device, batch_size=512, max_epochs=12, patience=3,
                max_batches_per_epoch=160, seed=42 + win_w, return_state=(yr == 2026),
            )
            lats.append(res["latency_ms"])
            if yr not in oos_by_year:
                oos_by_year[yr] = pd.DataFrame({
                    "ts": ts_5m[ti],
                    "close_ts": lbl_all["close_ts"][ti],
                    "year": np.full(len(ti), yr, dtype=np.int32),
                })
            yr_m = {"best_epoch": res["best_epoch"], "latency_ms": res["latency_ms"], "horizons": {}}
            for j, hh in enumerate(HORIZONS_SHORT):
                hk = f"+{hh}m"
                p_t = res["test_p"][:, j]
                p_v = res["val_p"][:, j]
                y_t = y_short[ti, j].astype(np.int32)
                rp = ret_short[ti, j]
                thr20 = float(np.quantile(np.abs(p_v - 0.5), 0.80))
                m20 = np.abs(p_t - 0.5) >= thr20
                pd_ = np.where(p_t >= 0.5, 1.0, -1.0)
                corr = (pd_ > 0) == (y_t > 0.5)
                auc = float(roc_auc_score(y_t, p_t))
                yr_m["horizons"][hk] = {
                    "auc": round(auc, 4),
                    "top20_wr": round(float(corr[m20].mean() * 100.0), 2) if m20.sum() else 0.0,
                    "top20_pts": round(float((pd_ * rp)[m20].mean()), 2) if m20.sum() else 0.0,
                }
                oos_by_year[yr][f"cnn_w{win_w}_p_{hh}m"] = p_t
            w_rep["years"][str(yr)] = yr_m
            if yr == 2026:
                saved_pre26_states[win_w] = res["state_dict"]
            print(
                f"  [W={win_w} WF {yr}] ({time.time()-t_yr:.1f}s) "
                f"ep={res['best_epoch']} lat={res['latency_ms']:.3f}ms "
                f"+1m AUC={yr_m['horizons']['+1m']['auc']:.3f} top20={yr_m['horizons']['+1m']['top20_wr']}% | "
                f"+5m AUC={yr_m['horizons']['+5m']['auc']:.3f}",
                flush=True,
            )
        w_rep["latency_ms"] = round(float(np.mean(lats)), 4)
        report["by_window"][f"w{win_w}"] = w_rep

    oos_df = pd.concat([oos_by_year[y] for y in WF_YEARS], ignore_index=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    oos_df.to_parquet(MODELS_DIR / "academy02b_oos_preds.parquet", index=False)

    # Strict ablation vs TCN + SMC
    best_win = None
    best_gain = -1
    any_go = False
    for win_w in (24, 36):
        ab = _run_ablation_against_tcn_smc(oos_df, win_w)
        report["ablation"][f"w{win_w}"] = ab
        if "by_horizon" in ab:
            for hk, hv in ab["by_horizon"].items():
                low_corr = abs(hv["corr_with_tcn"]) < 0.85
                if hv["gain_yrs_of_4"] >= 3 and low_corr:
                    any_go = True
                if hv["gain_yrs_of_4"] > best_gain and low_corr:
                    best_gain = hv["gain_yrs_of_4"]
                    best_win = win_w

    report["go_gate_pass"] = bool(any_go)
    report["best_window"] = best_win if any_go else None
    report["verdict"] = "GO" if any_go else "KUKA"
    report["elapsed_sec"] = round(time.time() - t0, 2)

    with open(MODELS_DIR / "academy02b_cnn_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Save checkpoints ONLY IF GO
    if any_go and best_win is not None:
        torch.save(
            {"win_w": best_win, "state_dict": saved_pre26_states[best_win], "horizons": list(HORIZONS_SHORT)},
            MODELS_DIR / "academy02b_cnn_pre2026.pt",
        )
        # Also fit pre-Nov2026 checkpoint for blind Nov/Dec exams
        cut_nov = int(pd.Timestamp("2026-10-30T00:00:00Z").timestamp()) - EMBARGO_SEC
        sp_n = make_cutoff_split(ts_5m, lbl_all["label_end_ts"], cut_nov + EMBARGO_SEC, cut_nov + 86400 * 100, EMBARGO_SEC, fit_frac=0.88)
        fi_n = np.flatnonzero(sp_n["fit_mask"] & eligible)
        vi_n = np.flatnonzero(sp_n["val_mask"] & eligible)
        r_n = train_predict_cnn(
            o, h, l, c, ema20, zones, y_short, fi_n, vi_n, vi_n[:10],
            win_w=best_win, device=device, batch_size=512, max_epochs=12, patience=3,
            max_batches_per_epoch=160, seed=42 + best_win, return_state=True,
        )
        torch.save(
            {"win_w": best_win, "state_dict": r_n["state_dict"], "horizons": list(HORIZONS_SHORT), "train_cutoff_ts": cut_nov},
            MODELS_DIR / "academy02b_cnn_pre_nov2026.pt",
        )

    print(
        f"=== ACADEMY-02B DONE in {report['elapsed_sec']}s | VERDICT={report['verdict']} | best_win={best_win} ===",
        flush=True,
    )
    return report


def main() -> None:
    run_academy02b()


if __name__ == "__main__":
    main()
