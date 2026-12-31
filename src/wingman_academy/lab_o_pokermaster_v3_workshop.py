#!/usr/bin/env python3
"""
lab_o_pokermaster_v3_workshop.py
================================
Lab O — Villámkezű Pókermester v3 Műhely:
  Stage A: 149.7M valós IC Markets tick (Apr–Sep 2026) -> 22-dim 100% kauzális
           mikrostruktúra Hand-Reader Ensemble (LightGBM + CatBoost,
           spread-cleared Triple-Barrier 180s címkékkel, Oct 2026 kalibrálással).
  Stage B: 240 × 2h = 480 óra rétegzett valós tick pool (Apr–Sep) +
           24 × 2h Oct 2026 szigorú OOS checkpoint-válogató kapu.
  Stage C: 28-dim kauzális obs, 7-dim teljes dinamikus tétméret (0.01..0.05 / 0.01..0.04),
           szelektív póker-jutalom (nincs büntetés szemét kéz eldobásáért!),
           4-fordulós Shark League önjáték (Quadro P4000 CUDA:0, net_arch=[256,256,128]).
  Stage D: Szigorú 4-arénás vak záróvizsga (NOV / DEC / Poker Stress / Shark Boss)
           + Oct-hangolt Szelektív Kapu kiértékelés + őszinte összehasonlítás.
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from numba import njit
from sb3_contrib import TQC
from sklearn.metrics import log_loss, roc_auc_score
from stable_baselines3.common.callbacks import BaseCallback

torch.set_num_threads(8)

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy.academy_final_exam_ticks import (
    CACHE_APR_OCT_NPZ,
    CACHE_NOV_EXAM_NPZ,
    load_1s_npz,
    load_dec_live_l2_as_1s,
)
from wingman_academy.lab_m_fortress_battle import (
    MODELS_DIR,
    OCT1_2026_TS,
    _build_poker_episodes,
    _find_continuous_segments,
    _sample_stratified_slices,
)
from wingman_academy.lab_n_pokermaster_v2_selfplay import (
    MAX_PENDS,
    MAX_POS,
    _advance_pokermaster_bars,
    _mc_eval_5_plays,
    decode_pokermaster_action,
    warmup_mc_council,
)

PLAY_NAMES_V3: Tuple[str, ...] = (
    "TQC_CORE",
    "CHECK_TIGHT",
    "SNIPER_PROBE",
    "VALUE_RAISE",
    "MONSTER_PRESS",
    "BANK_CHIPS",
)

HAND_READER_PKL = MODELS_DIR / "lab_o_hand_reader_ensemble.pkl"
PM3_MODEL_PATH = MODELS_DIR / "lab_o_pokermaster_v3_tqc.zip"
SHARK_BOSS_PATH = MODELS_DIR / "lab_o_shark_boss_tqc.zip"
REPORT_JSON = MODELS_DIR / "lab_o_pokermaster_v3_report.json"
REPORT_MD = MODELS_DIR / "LAB_O_POKERMASTER_V3_REPORT.md"

LAB_M_HEAVY_JSON = MODELS_DIR / "lab_m_heavy_iron_report.json"
LAB_N_REPORT_JSON = MODELS_DIR / "lab_n_pokermaster_v2_report.json"

MICRO_FEAT_NAMES: Tuple[str, ...] = (
    "r_5s", "r_15s", "r_30s", "r_60s", "r_180s", "r_300s", "r_900s",
    "wick_asym_15s", "wick_asym_60s",
    "bar_range_ratio_15s", "bar_range_ratio_60s",
    "spread_atr", "spread_z60",
    "er_60s", "er_300s", "er_900s",
    "box_pos_300s", "box_pos_900s",
    "ema_disp_60s", "ema_disp_300s",
    "vol_shock_60s", "accel_15s_60s",
)

STEP_SEC = 10
ENTRY_CD_SEC = 10
LOT_UNIT = 0.01
CVAR_DD_BUDGET = 10.0


@njit(cache=False)
def compute_causal_micro_features(
    bid_last: np.ndarray,
    ask_last: np.ndarray,
    bid_min: np.ndarray,
    bid_max: np.ndarray,
    ask_min: np.ndarray,
    ask_max: np.ndarray,
    stride: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    100% strictly causal O(N) Numba extractor returning:
      - feats: (n_out, 22) float32 sampled at indices 0, stride, 2*stride, ...
      - atr_1m: (N,) float64 causal 1m volatility proxy (always >= 12.0)
    Every value at index t depends ONLY on bars <= t.
    """
    n = bid_last.shape[0]
    n_out = (n + stride - 1) // stride
    feats = np.zeros((n_out, 22), dtype=np.float32)
    atr_out = np.full(n, 25.0, dtype=np.float64)

    mid_buf = np.zeros(901, dtype=np.float64)
    abs_d_buf = np.zeros(901, dtype=np.float64)
    rng_buf = np.zeros(61, dtype=np.float64)
    wick_buf = np.zeros(61, dtype=np.float64)
    spr_buf = np.zeros(61, dtype=np.float64)

    # Pre-warm circular buffer with bar 0
    m0 = 0.5 * (bid_last[0] + ask_last[0])
    s0 = max(0.5, ask_last[0] - bid_last[0])
    for i in range(901):
        mid_buf[i] = m0
    for i in range(61):
        spr_buf[i] = s0

    sum_abs_60 = 0.0
    sum_abs_300 = 0.0
    sum_abs_900 = 0.0
    sum_rng_15 = 0.0
    sum_rng_60 = 0.0
    sum_wick_15 = 0.0
    sum_wick_60 = 0.0
    sum_spr_60 = s0 * 60.0
    sum_spr2_60 = s0 * s0 * 60.0

    ema_60 = m0
    ema_300 = m0
    ema_abs_1m = 25.0
    ema_abs_5m = 25.0
    a_ema60 = 2.0 / 61.0
    a_ema300 = 2.0 / 301.0
    a_atr1m = 2.0 / 61.0
    a_atr5m = 2.0 / 301.0

    out_i = 0
    for t in range(n):
        b = bid_last[t]
        a = ask_last[t]
        mid = 0.5 * (b + a)
        spr = a - b
        if spr < 0.5:
            spr = 0.5
        lo_t = bid_min[t]
        hi_t = ask_max[t]
        if lo_t > b:
            lo_t = b
        if hi_t < a:
            hi_t = a
        bar_rng = hi_t - lo_t
        if bar_rng < 0.0:
            bar_rng = 0.0

        # Lower wick minus upper wick normalized
        lw = mid - lo_t
        uw = hi_t - mid
        denom_w = bar_rng if bar_rng > 1.0 else 1.0
        wick_im = (lw - uw) / denom_w

        idx901 = t % 901
        prev_mid = mid_buf[(t - 1) % 901] if t > 0 else m0
        abs_d = abs(mid - prev_mid)

        # Rolling sums for 60/300/900 path length
        sum_abs_60 += abs_d - abs_d_buf[(t - 60) % 901]
        sum_abs_300 += abs_d - abs_d_buf[(t - 300) % 901]
        sum_abs_900 += abs_d - abs_d_buf[(t - 900) % 901]
        abs_d_buf[idx901] = abs_d
        mid_buf[idx901] = mid

        idx61 = t % 61
        sum_rng_15 += bar_rng - rng_buf[(t - 15) % 61]
        sum_rng_60 += bar_rng - rng_buf[(t - 60) % 61]
        sum_wick_15 += wick_im - wick_buf[(t - 15) % 61]
        sum_wick_60 += wick_im - wick_buf[(t - 60) % 61]
        sum_spr_60 += spr - spr_buf[(t - 60) % 61]
        sum_spr2_60 += spr * spr - spr_buf[(t - 60) % 61] * spr_buf[(t - 60) % 61]
        rng_buf[idx61] = bar_rng
        wick_buf[idx61] = wick_im
        spr_buf[idx61] = spr

        ema_60 = (1.0 - a_ema60) * ema_60 + a_ema60 * mid
        ema_300 = (1.0 - a_ema300) * ema_300 + a_ema300 * mid
        # Causal 1m/5m range volatility proxy (scaled so ATR approximates 1m bar range)
        est_1m = abs_d * 7.75 if abs_d * 7.75 > bar_rng else bar_rng
        ema_abs_1m = (1.0 - a_atr1m) * ema_abs_1m + a_atr1m * est_1m
        ema_abs_5m = (1.0 - a_atr5m) * ema_abs_5m + a_atr5m * est_1m
        atr_1m = ema_abs_1m if ema_abs_1m > 12.0 else 12.0
        atr_out[t] = atr_1m

        if t % stride == 0 and out_i < n_out:
            m5 = mid_buf[(t - 5) % 901]
            m15 = mid_buf[(t - 15) % 901]
            m30 = mid_buf[(t - 30) % 901]
            m60 = mid_buf[(t - 60) % 901]
            m180 = mid_buf[(t - 180) % 901]
            m300 = mid_buf[(t - 300) % 901]
            m900 = mid_buf[(t - 900) % 901]

            inv_atr = 1.0 / atr_1m
            r5 = (mid - m5) * inv_atr
            r15 = (mid - m15) * inv_atr
            r30 = (mid - m30) * inv_atr
            r60 = (mid - m60) * inv_atr
            r180 = (mid - m180) * inv_atr
            r300 = (mid - m300) * inv_atr
            r900 = (mid - m900) * inv_atr

            er60 = abs(mid - m60) / (sum_abs_60 if sum_abs_60 > 1.0 else 1.0)
            er300 = abs(mid - m300) / (sum_abs_300 if sum_abs_300 > 1.0 else 1.0)
            er900 = abs(mid - m900) / (sum_abs_900 if sum_abs_900 > 1.0 else 1.0)

            spr_mean = sum_spr_60 / 60.0
            spr_var = sum_spr2_60 / 60.0 - spr_mean * spr_mean
            spr_std = math.sqrt(spr_var) if spr_var > 0.25 else 0.5
            spr_z = (spr - spr_mean) / spr_std

            # Causal Donchian box position over 300s & 900s (step 3 for speed)
            lo3 = mid
            hi3 = mid
            lo9 = mid
            hi9 = mid
            lim3 = 300 if t >= 300 else t
            lim9 = 900 if t >= 900 else t
            k = 3
            while k <= lim9:
                mv = mid_buf[(t - k) % 901]
                if k <= lim3:
                    if mv < lo3:
                        lo3 = mv
                    if mv > hi3:
                        hi3 = mv
                if mv < lo9:
                    lo9 = mv
                if mv > hi9:
                    hi9 = mv
                k += 3
            bp3 = 2.0 * ((mid - lo3) / (hi3 - lo3 if hi3 - lo3 > 1.0 else 1.0)) - 1.0
            bp9 = 2.0 * ((mid - lo9) / (hi9 - lo9 if hi9 - lo9 > 1.0 else 1.0)) - 1.0

            vol_sh = ema_abs_1m / (ema_abs_5m if ema_abs_5m > 12.0 else 12.0)

            feats[out_i, 0] = max(-6.0, min(6.0, r5))
            feats[out_i, 1] = max(-6.0, min(6.0, r15))
            feats[out_i, 2] = max(-6.0, min(6.0, r30))
            feats[out_i, 3] = max(-6.0, min(6.0, r60))
            feats[out_i, 4] = max(-6.0, min(6.0, r180))
            feats[out_i, 5] = max(-6.0, min(6.0, r300))
            feats[out_i, 6] = max(-6.0, min(6.0, r900))
            feats[out_i, 7] = max(-1.0, min(1.0, sum_wick_15 / 15.0))
            feats[out_i, 8] = max(-1.0, min(1.0, sum_wick_60 / 60.0))
            feats[out_i, 9] = max(0.0, min(4.0, (sum_rng_15 / 15.0) * inv_atr))
            feats[out_i, 10] = max(0.0, min(4.0, (sum_rng_60 / 60.0) * inv_atr))
            feats[out_i, 11] = max(0.0, min(3.0, spr * inv_atr))
            feats[out_i, 12] = max(-4.0, min(4.0, spr_z))
            feats[out_i, 13] = max(0.0, min(1.0, er60))
            feats[out_i, 14] = max(0.0, min(1.0, er300))
            feats[out_i, 15] = max(0.0, min(1.0, er900))
            feats[out_i, 16] = max(-1.0, min(1.0, bp3))
            feats[out_i, 17] = max(-1.0, min(1.0, bp9))
            feats[out_i, 18] = max(-5.0, min(5.0, (mid - ema_60) * inv_atr))
            feats[out_i, 19] = max(-5.0, min(5.0, (mid - ema_300) * inv_atr))
            feats[out_i, 20] = max(0.3, min(4.0, vol_sh))
            feats[out_i, 21] = max(-5.0, min(5.0, r15 - 0.25 * r60))
            out_i += 1

    return feats, atr_out


@njit(cache=False)
def _compute_triple_barrier_labels(
    ts: np.ndarray,
    bid_last: np.ndarray,
    ask_last: np.ndarray,
    atr_1m: np.ndarray,
    sample_idx: np.ndarray,
    horizon: int = 180,
    atr_mult: float = 0.85,
) -> np.ndarray:
    """
    Brutally honest spread-cleared Triple-Barrier labels:
      - 2 = LONG hits (bid[k] - ask[t]) >= barrier first
      - 0 = SHORT hits (bid[t] - ask[k]) >= barrier first
      - 1 = CHOP / timeout
      - -1 = invalid (weekend gap or too close to end)
    """
    m = sample_idx.shape[0]
    n = ts.shape[0]
    labels = np.full(m, -1, dtype=np.int8)
    for i in range(m):
        t = sample_idx[i]
        if t < 900 or t + horizon >= n:
            continue
        if ts[t + horizon] - ts[t] > horizon + 60:
            continue
        spr = max(0.5, ask_last[t] - bid_last[t])
        if spr > 35.0:
            continue
        barrier = max(2.0 * spr, atr_mult * atr_1m[t])
        e_long = ask_last[t]
        e_short = bid_last[t]
        lbl = 1
        for k in range(t + 1, t + horizon + 1):
            if bid_last[k] - e_long >= barrier:
                lbl = 2
                break
            if e_short - ask_last[k] >= barrier:
                lbl = 0
                break
        labels[i] = lbl
    return labels


class HandReaderEnsemble:
    """50/50 LightGBM + CatBoost spread-cleared microstructure Hand-Reader."""

    def __init__(self, lgb_model: Any = None, cat_model: Any = None, best_thr: float = 0.22):
        self.lgb_model = lgb_model
        self.cat_model = cat_model
        self.best_thr = float(best_thr)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X32 = np.asarray(X, dtype=np.float32)
        p_lgb = self.lgb_model.predict_proba(X32)
        p_cat = self.cat_model.predict_proba(X32)
        return (0.5 * p_lgb + 0.5 * p_cat).astype(np.float32)

    def save(self, path: Path) -> None:
        with open(path, "wb") as f:
            pickle.dump(
                {"lgb": self.lgb_model, "cat": self.cat_model, "best_thr": self.best_thr, "features": MICRO_FEAT_NAMES},
                f,
            )

    @classmethod
    def load(cls, path: Path) -> "HandReaderEnsemble":
        with open(path, "rb") as f:
            d = pickle.load(f)
        return cls(lgb_model=d["lgb"], cat_model=d["cat"], best_thr=float(d.get("best_thr", 0.22)))


def train_hand_reader(apr_1s: Dict[str, np.ndarray]) -> Tuple[HandReaderEnsemble, Dict[str, Any]]:
    t0 = time.time()
    print("\n=== STAGE A: 149.7M REAL IC MARKETS TICKS -> HAND-READER ENSEMBLE (LGBM + CATBOOST) ===", flush=True)
    # Reuse cached Hand-Reader ensemble if valid (saves ~2m when re-running RL stages)
    hr_meta_path = MODELS_DIR / "lab_o_hand_reader_metrics.json"
    if HAND_READER_PKL.exists() and hr_meta_path.exists():
        print("  [STAGE A] Reusing cached lab_o_hand_reader_ensemble.pkl!", flush=True)
        with open(hr_meta_path, "r", encoding="utf-8") as f:
            hr_metrics = json.load(f)
        return HandReaderEnsemble.load(HAND_READER_PKL), hr_metrics

    stride = 30
    feats, atr_1m = compute_causal_micro_features(
        apr_1s["bid_last"], apr_1s["ask_last"],
        apr_1s["bid_min"], apr_1s["bid_max"],
        apr_1s["ask_min"], apr_1s["ask_max"],
        stride=stride,
    )
    sample_idx = np.arange(0, len(apr_1s["ts"]), stride, dtype=np.int64)
    labels = _compute_triple_barrier_labels(
        apr_1s["ts"], apr_1s["bid_last"], apr_1s["ask_last"], atr_1m, sample_idx, horizon=180, atr_mult=0.85
    )
    sample_ts = apr_1s["ts"][sample_idx]
    valid = labels >= 0
    tr_mask = valid & (sample_ts < OCT1_2026_TS)
    va_mask = valid & (sample_ts >= OCT1_2026_TS)

    X_tr, y_tr = feats[tr_mask], labels[tr_mask].astype(np.int32)
    X_va, y_va = feats[va_mask], labels[va_mask].astype(np.int32)
    print(
        f"  Samples ready in {time.time()-t0:.1f}s | Train(Apr-Sep)={len(y_tr):,} | Val(Oct)={len(y_va):,} | "
        f"Class%=[S:{100*(y_tr==0).mean():.1f}, C:{100*(y_tr==1).mean():.1f}, L:{100*(y_tr==2).mean():.1f}]",
        flush=True,
    )

    t1 = time.time()
    lgb = LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=420,
        max_depth=6,
        num_leaves=47,
        learning_rate=0.05,
        subsample_for_bin=200_000,
        colsample_bytree=0.85,
        subsample=0.85,
        min_child_samples=120,
        n_jobs=16,
        random_state=42,
        verbose=-1,
    )
    lgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)])
    print(f"  LightGBM trained in {time.time()-t1:.1f}s", flush=True)

    t2 = time.time()
    cat = CatBoostClassifier(
        loss_function="MultiClass",
        iterations=520,
        depth=6,
        learning_rate=0.06,
        thread_count=16,
        random_seed=42,
        verbose=0,
    )
    cat.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=60, verbose=False)
    print(f"  CatBoost trained in {time.time()-t2:.1f}s", flush=True)

    ens = HandReaderEnsemble(lgb_model=lgb, cat_model=cat)
    p_va = ens.predict_proba(X_va)
    ll = float(log_loss(y_va, np.clip(p_va, 1e-6, 1.0 - 1e-6)))
    # Directional AUC (LONG vs SHORT only on non-chop bars)
    dir_m = y_va != 1
    y_bin = (y_va[dir_m] == 2).astype(np.int32)
    score_dir = p_va[dir_m, 2] / np.maximum(1e-6, p_va[dir_m, 0] + p_va[dir_m, 2])
    auc_dir = float(roc_auc_score(y_bin, score_dir)) if len(np.unique(y_bin)) > 1 else 0.5

    # Tune selective hand_edge threshold strictly on Oct OOS validation!
    edge_va = p_va[:, 2] - p_va[:, 0]
    best_thr = 0.20
    best_prec = 0.0
    thr_stats = {}
    for thr in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35):
        sel = np.abs(edge_va) >= thr
        cnt = int(sel.sum())
        if cnt < 200:
            continue
        pred_cls = np.where(edge_va[sel] > 0, 2, 0)
        wins = float((pred_cls == y_va[sel]).mean())
        losses = float(((pred_cls == 2) & (y_va[sel] == 0)).mean() + ((pred_cls == 0) & (y_va[sel] == 2)).mean())
        wr_dir = wins / max(1e-6, wins + losses)
        thr_stats[f"{thr:.2f}"] = {"n": cnt, "hit_pct": round(100 * wins, 1), "dir_wr_pct": round(100 * wr_dir, 1)}
        if wr_dir > best_prec and cnt >= 400:
            best_prec = wr_dir
            best_thr = thr
    ens.best_thr = float(best_thr)
    ens.save(HAND_READER_PKL)

    metrics = {
        "n_train": int(len(y_tr)),
        "n_val_oct": int(len(y_va)),
        "val_logloss": round(ll, 4),
        "val_dir_auc": round(auc_dir, 4),
        "best_thr_oct": round(float(best_thr), 3),
        "best_dir_wr_oct_pct": round(100.0 * best_prec, 1),
        "thr_stats": thr_stats,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(MODELS_DIR / "lab_o_hand_reader_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Hand-Reader Oct OOS | LogLoss={ll:.4f} | DirAUC={auc_dir:.4f} | BestThr={best_thr:.2f} (DirWR={100*best_prec:.1f}%)", flush=True)
    return ens, metrics


def enrich_episode_with_hand_reader(ep: Dict[str, Any], reader: HandReaderEnsemble) -> Dict[str, Any]:
    """Computes strictly causal 22-dim features & Hand-Reader probs on an episode."""
    n = len(ep["bid_last"])
    feats, atr_1m = compute_causal_micro_features(
        ep["bid_last"], ep["ask_last"],
        ep["bid_min"], ep["bid_max"],
        ep["ask_min"], ep["ask_max"],
        stride=1,
    )
    probs = reader.predict_proba(feats)  # (n, 3): [p_short, p_chop, p_long]
    p_s = probs[:, 0].astype(np.float32)
    p_c = probs[:, 1].astype(np.float32)
    p_l = probs[:, 2].astype(np.float32)
    h_edge = (p_l - p_s).astype(np.float32)
    h_conf = (np.maximum(p_l, p_s) - p_c).astype(np.float32)

    out = dict(ep)
    out["atr_1m"] = atr_1m
    out["er_5m"] = feats[:, 14].astype(np.float32)
    out["vol_shock"] = feats[:, 20].astype(np.float32)
    out["ema_disp_atr"] = feats[:, 19].astype(np.float32)
    out["r_15s"] = (feats[:, 1] * atr_1m).astype(np.float32)
    # Signal dir comes from REAL Hand-Reader edge (not toy EMA!)
    out["sig_dir"] = np.where(h_edge >= 0.08, 1.0, np.where(h_edge <= -0.08, -1.0, 0.0)).astype(np.float32)
    out["smc_dir"] = np.where(feats[:, 5] >= 0.35, 1.0, np.where(feats[:, 5] <= -0.35, -1.0, 0.0)).astype(np.float32)
    out["p_long"] = p_l
    out["p_short"] = p_s
    out["hand_edge"] = h_edge
    out["hand_conf"] = h_conf
    return out


def _make_raw_ep(arr: Dict[str, np.ndarray], s: int, e: int, name: str) -> Dict[str, Any]:
    return {
        "name": name,
        "bid_last": np.asarray(arr["bid_last"][s:e], dtype=np.float64),
        "ask_last": np.asarray(arr["ask_last"][s:e], dtype=np.float64),
        "bid_min": np.asarray(arr["bid_min"][s:e], dtype=np.float64),
        "bid_max": np.asarray(arr["bid_max"][s:e], dtype=np.float64),
        "ask_min": np.asarray(arr["ask_min"][s:e], dtype=np.float64),
        "ask_max": np.asarray(arr["ask_max"][s:e], dtype=np.float64),
    }


def _sample_raw_slices(
    arr: Dict[str, np.ndarray], ts_min: int, ts_max: int, n_slices: int, slice_len: int, seed: int = 42
) -> List[Dict[str, Any]]:
    ts = arr["ts"]
    mask = (ts >= ts_min) & (ts < ts_max)
    idxs = np.nonzero(mask)[0]
    if len(idxs) == 0:
        return []
    sub_ts = ts[idxs]
    segs = _find_continuous_segments(sub_ts, slice_len + 60, 60)
    rng = np.random.default_rng(seed)
    cands = []
    base = int(idxs[0])
    for s_rel, e_rel in segs:
        s_abs = base + s_rel
        e_abs = base + e_rel
        n_fit = max(1, (e_abs - s_abs - slice_len) // (slice_len // 2))
        for k in range(n_fit):
            st = s_abs + k * (slice_len // 2)
            if st + slice_len <= e_abs:
                cands.append((st, st + slice_len))
    if not cands:
        return []
    rng.shuffle(cands)
    chosen = cands[:n_slices]
    return [_make_raw_ep(arr, s, e, f"SL_{i}") for i, (s, e) in enumerate(chosen)]


class BtcPokerMasterV3Env(gym.Env):
    """
    32-dim pure Poker Table obs (24d hand-history + 4d real Hand-Reader + 4d chip-stack/anti-greed).
    7-dim full dynamic poker sizing (0.01..0.05 entry, 0.01..0.04 pb, 0..5 rings).
    Anti-greed & profit-banking reward: zero penalty for folding junk hands, explicit BANK_CHIPS bonus!
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        episodes: List[Dict],
        modes: List[str],
        shark_pool: Optional[List[Any]] = None,
        fixed_eval: bool = False,
        max_ep_steps: int = 360,
        cvar_lambda: float = 0.20,
        selective_gate_thr: float = 0.0,
        seed: int = 42,
    ):
        super().__init__()
        self.episodes = episodes
        self.modes = list(modes)
        self.shark_pool = list(shark_pool or [])
        self.fixed_eval = fixed_eval
        self.max_ep_steps = max_ep_steps
        self.cvar_lambda = float(cvar_lambda)
        self.selective_gate_thr = float(selective_gate_thr)
        self._rng = np.random.default_rng(seed)

        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(32,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(7,), dtype=np.float32)

        self._pos_dir = np.zeros(MAX_POS, dtype=np.int8)
        self._pos_px = np.zeros(MAX_POS, dtype=np.float64)
        self._pos_lot = np.zeros(MAX_POS, dtype=np.float64)
        self._pos_open_t = np.zeros(MAX_POS, dtype=np.int64)

        self._pend_dir = np.zeros(MAX_PENDS, dtype=np.int8)
        self._pend_px = np.zeros(MAX_PENDS, dtype=np.float64)
        self._pend_lot = np.zeros(MAX_PENDS, dtype=np.float64)
        self._reset_counters()

    def set_cvar_lambda(self, val: float) -> None:
        self.cvar_lambda = float(np.clip(val, 0.08, 1.80))

    def _reset_counters(self) -> None:
        self._ep_idx = 0
        self._ep = None
        self._mode = "real"
        self._active_shark = None
        self._t = 300
        self._t_end = 300
        self._n_pos = 0
        self._n_pend = 0
        self._anchor_px = 0.0
        self._anchor_dir = 0
        self._rg_active = 0
        self._rg_dir = 0
        self._rg_px = 0.0
        self._lp_skew = 0.0
        self._adv_pressure = 0.0
        self._realized = 0.0
        self._gross_win = 0.0
        self._gross_loss = 0.0
        self._n_trades = 0
        self._n_wins = 0
        self._pb_fills = 0
        self._rg_triggers = 0
        self._max_open_pos = 0
        self._pos_sum = 0.0
        self._e_lot_sum = 0.0
        self._p_lot_sum = 0.0
        self._lot_cnt = 0
        self._max_entry_lot = 0.0
        self._step_cnt = 0
        self._hold_sum = 0.0
        self._eq_prev = 0.0
        self._eq_peak = 0.0
        self._dd_prev = 0.0
        self._max_dd = 0.0
        self._basket_peak = 0.0
        self._last_mkt_t = -9999
        self._prev_r15s_atr = 0.0
        self._prev_er5m = 0.3
        self._prev_vol_sh = 1.0
        self._prev_fl_pl = 0.0
        self._last_intent = 0.0
        self._last_entry_lot = 0.01
        self._last_pb_lot = 0.01
        self._win_rate_ema = 0.50
        self._prev_n_trades = 0
        self._prev_n_wins = 0

    def _select_episode(self, ep_idx: int | None = None) -> None:
        if ep_idx is not None:
            self._ep_idx = ep_idx % len(self.episodes)
        else:
            self._ep_idx = int(self._rng.integers(0, len(self.episodes)))
        self._ep = self.episodes[self._ep_idx]
        self._mode = self.modes[self._ep_idx]
        if self._mode == "shark" and self.shark_pool:
            s_i = 0 if self.fixed_eval else int(self._rng.integers(0, len(self.shark_pool)))
            self._active_shark = self.shark_pool[s_i]
        else:
            self._active_shark = None
        n = len(self._ep["bid_last"])
        if self.fixed_eval:
            self._t = min(300, max(1, n // 10))
            self._t_end = n - 2
        else:
            max_start = max(300, n - self.max_ep_steps * STEP_SEC - 20)
            self._t = int(self._rng.integers(300, max_start + 1)) if max_start > 300 else 300
            self._t_end = min(n - 2, self._t + self.max_ep_steps * STEP_SEC)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._reset_counters()
        self._pos_dir[:] = 0
        self._pend_dir[:] = 0
        ep_override = options.get("ep_idx") if options else None
        self._select_episode(ep_override)
        return self._obs(), {}

    def _floating_and_inv(self, b_last: float, a_last: float) -> Tuple[float, float]:
        fl = 0.0
        net = 0.0
        for i in range(self._n_pos):
            d_i = int(self._pos_dir[i])
            l_i = float(self._pos_lot[i])
            p_i = float(self._pos_px[i])
            if d_i > 0:
                fl += (b_last - p_i) * l_i
                net += l_i
            else:
                fl += (p_i - a_last) * l_i
                net -= l_i
        return fl, net

    def _close_all(self, b_last: float, a_last: float, t: int) -> Tuple[int, float, float]:
        n_closed = 0
        churn_pen = 0.0
        bonus = 0.0
        spr = max(0.5, a_last - b_last)
        for i in range(self._n_pos):
            d_i = int(self._pos_dir[i])
            l_i = float(self._pos_lot[i])
            p_i = float(self._pos_px[i])
            c_px = b_last if d_i > 0 else a_last
            pnl = ((c_px - p_i) if d_i > 0 else (p_i - c_px)) * l_i
            hold_t = float(t - self._pos_open_t[i])
            self._realized += pnl
            self._n_trades += 1
            n_closed += 1
            self._hold_sum += hold_t
            if pnl >= 0.0:
                self._gross_win += pnl
                self._n_wins += 1
                if pnl > 2.0 * spr * l_i:
                    bonus += 0.15 * pnl
            else:
                self._gross_loss += -pnl
                if hold_t < 20.0:
                    churn_pen += 0.010
        self._n_pos = 0
        self._n_pend = 0
        self._rg_active = 0
        self._anchor_dir = 0
        self._basket_peak = 0.0
        return n_closed, bonus, churn_pen

    def _obs(self) -> np.ndarray:
        ep = self._ep
        t = min(self._t, len(ep["bid_last"]) - 1)
        b = float(ep["bid_last"][t]) + self._lp_skew
        a = float(ep["ask_last"][t]) + self._lp_skew
        atr = max(12.0, float(ep["atr_1m"][t]))
        spr = max(0.5, a - b)
        fl, net = self._floating_and_inv(b, a)
        sig_d = float(ep["sig_dir"][t])
        smc_d = float(ep["smc_dir"][t])
        er_5m = float(ep["er_5m"][t])
        vol_sh = float(ep["vol_shock"][t])
        r15_atr = float(ep["r_15s"][t]) / atr
        p_long = float(ep["p_long"][t])
        p_short = float(ep["p_short"][t])
        h_edge = float(ep["hand_edge"][t])
        h_conf = float(ep["hand_conf"][t])

        hand_strength = h_edge * (0.5 + 0.5 * er_5m) + 0.4 * smc_d
        adv_press = float(np.clip(self._adv_pressure, -3.0, 3.0))
        inv_heat = (float(self._n_pos) / 6.0) * vol_sh
        eq_now = self._realized + fl
        cur_dd = max(0.0, self._eq_peak - eq_now)
        cvar_headroom = float(np.clip((CVAR_DD_BUDGET - cur_dd) / CVAR_DD_BUDGET, -2.0, 2.0))

        # 4 pure Poker Chip-Stack & Anti-Greed dims (balance/stack awareness!)
        session_stack_norm = float(np.clip(self._realized / 10.0, -5.0, 5.0))
        session_eq_vs_peak = float(np.clip((eq_now - self._eq_peak) / 5.0, -5.0, 0.0))
        profit_giveback_ratio = (
            float(np.clip((self._basket_peak - fl) / max(0.50, self._basket_peak), 0.0, 2.0))
            if self._basket_peak >= 0.30
            else 0.0
        )
        stack_stance = 1.0 if (self._realized > 1.0 and fl > 0.35) else (-1.0 if self._realized < -3.0 else 0.0)

        o = np.array(
            [
                sig_d, smc_d, er_5m, vol_sh - 1.0,
                float(ep["ema_disp_atr"][t]), r15_atr, spr / atr, net / 0.10,
                fl / 3.0, self._basket_peak / 3.0, self._n_pend / 6.0, float(self._rg_active),
                hand_strength, adv_press, inv_heat, cvar_headroom,
                r15_atr - self._prev_r15s_atr, er_5m - self._prev_er5m,
                vol_sh - self._prev_vol_sh, (fl - self._prev_fl_pl) / 3.0,
                self._last_intent, self._last_entry_lot / 0.05, self._last_pb_lot / 0.04, self._win_rate_ema,
                p_long, p_short, h_edge, h_conf,
                session_stack_norm, session_eq_vs_peak, profit_giveback_ratio, stack_stance,
            ],
            dtype=np.float32,
        )
        return np.clip(np.nan_to_num(o, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0)

    def _shark_obs(self) -> np.ndarray:
        ep = self._ep
        t = min(self._t, len(ep["bid_last"]) - 1)
        b = float(ep["bid_last"][t]) + self._lp_skew
        a = float(ep["ask_last"][t]) + self._lp_skew
        atr = max(12.0, float(ep["atr_1m"][t]))
        fl, net = self._floating_and_inv(b, a)
        return np.clip(
            np.nan_to_num(
                np.array(
                    [
                        float(ep["hand_edge"][t]), float(ep["smc_dir"][t]), float(ep["er_5m"][t]),
                        float(ep["vol_shock"][t]) - 1.0, float(ep["r_15s"][t]) / atr,
                        net / 0.10, fl / 3.0, self._n_pos / 6.0, self._n_pend / 6.0, float(self._rg_active),
                    ],
                    dtype=np.float32,
                ),
                nan=0.0, posinf=5.0, neginf=-5.0,
            ),
            -5.0, 5.0,
        )

    def _apply_pokermaster_step(
        self, action: np.ndarray, shark_skew_target: float, shark_spread_mult: float, shark_active: int
    ) -> Tuple[float, float, float, float]:
        ep = self._ep
        t = self._t
        b_now = float(ep["bid_last"][t]) + self._lp_skew
        a_now = float(ep["ask_last"][t]) + self._lp_skew
        spr = max(0.5, a_now - b_now)
        atr = max(12.0, float(ep["atr_1m"][t]))
        broker_min_d = max(1.05 * spr, 2.0)

        self._prev_r15s_atr = float(ep["r_15s"][t]) / atr
        self._prev_er5m = float(ep["er_5m"][t])
        self._prev_vol_sh = float(ep["vol_shock"][t])
        fl_now, net_now = self._floating_and_inv(b_now, a_now)
        self._prev_fl_pl = fl_now

        dec = decode_pokermaster_action(action)
        intent = dec["intent"]
        entry_lot = dec["entry_lot"]
        pb_lot = dec["pb_lot"]
        pb_base_d = max(broker_min_d, dec["pb_base_atr"] * atr)
        pb_step_d = max(max(0.5 * spr, 2.0), dec["pb_step_atr"] * atr)
        pb_rings = dec["pb_rings"]
        deepest_pb_d = pb_base_d + max(0, pb_rings - 1) * pb_step_d if pb_rings > 0 else 0.0

        self._last_intent = intent
        self._last_entry_lot = entry_lot
        self._last_pb_lot = pb_lot
        if fl_now > self._basket_peak:
            self._basket_peak = fl_now

        h_edge = float(ep["hand_edge"][t])
        er_now = float(ep["er_5m"][t])
        close_bonus = 0.0
        bank_chips_bonus = 0.0
        churn_pen = 0.0
        prev_fl_for_gb = fl_now
        prev_peak_for_gb = self._basket_peak
        net_dir_sign = 1.0 if net_now > 1e-6 else (-1.0 if net_now < -1e-6 else 0.0)
        explicitly_banked = False

        if spr <= 35.0:
            if -0.48 <= intent < -0.18 and self._n_pos > 0:
                realized_before = self._realized
                _nc, close_bonus, churn_pen = self._close_all(b_now, a_now, t)
                banked_win = self._realized - realized_before
                explicitly_banked = True
                # Anti-Greed Banked-Chips Bonus: rewards locking positive pots, extra if edge weakened/reversed!
                if fl_now > 0.35 and banked_win > 0.0:
                    bank_chips_bonus += 0.25 * banked_win
                    if net_dir_sign != 0.0 and (h_edge * net_dir_sign) <= 0.05:
                        bank_chips_bonus += 0.15 * banked_win
            elif intent > 0.48 or intent < -0.48:
                want_dir = 1 if intent > 0.48 else -1
                gate_ok = True
                if self.selective_gate_thr > 0.0 and self._n_pos == 0:
                    gate_ok = (h_edge * want_dir) >= self.selective_gate_thr
                if gate_ok and self._n_pos < MAX_POS and (t - self._last_mkt_t) >= ENTRY_CD_SEC:
                    same_ok = (self._n_pos == 0) or (
                        (want_dir > 0 and net_now > 0.0) or (want_dir < 0 and net_now < 0.0)
                    )
                    if same_ok:
                        epx = a_now if want_dir > 0 else b_now
                        min_gap = max(broker_min_d, 0.45 * atr)
                        too_near = any(
                            self._pos_dir[i] == want_dir and abs(epx - self._pos_px[i]) < min_gap
                            for i in range(self._n_pos)
                        )
                        if not too_near:
                            t_fill = min(t + 1, len(ep["bid_last"]) - 1)
                            fpx = float(ep["ask_last"][t_fill] if want_dir > 0 else ep["bid_last"][t_fill]) + self._lp_skew
                            self._pos_dir[self._n_pos] = want_dir
                            self._pos_px[self._n_pos] = fpx
                            self._pos_lot[self._n_pos] = entry_lot
                            self._pos_open_t[self._n_pos] = t_fill
                            self._n_pos += 1
                            self._last_mkt_t = t
                            self._e_lot_sum += entry_lot
                            self._p_lot_sum += pb_lot
                            self._lot_cnt += 1
                            if entry_lot > self._max_entry_lot:
                                self._max_entry_lot = entry_lot
                            if self._n_pos > self._max_open_pos:
                                self._max_open_pos = self._n_pos
                            if self._n_pos == 1:
                                self._anchor_dir = want_dir
                                self._anchor_px = b_now if want_dir > 0 else a_now

            if self._n_pos > 0 and self._anchor_dir != 0 and pb_rings > 0:
                cur_ref = b_now if self._anchor_dir > 0 else a_now
                advanced = (self._anchor_dir > 0 and cur_ref > self._anchor_px + 0.35 * atr) or (
                    self._anchor_dir < 0 and cur_ref < self._anchor_px - 0.35 * atr
                )
                if advanced or (self._n_pend == 0 and (t - self._last_mkt_t) <= STEP_SEC):
                    if advanced:
                        self._anchor_px = cur_ref
                    self._n_pend = 0
                    for k in range(pb_rings):
                        if k >= MAX_PENDS or (self._n_pos + k) >= MAX_POS:
                            break
                        dk = pb_base_d + float(k) * pb_step_d
                        px_k = (self._anchor_px - dk) if self._anchor_dir > 0 else (self._anchor_px + dk)
                        self._pend_dir[self._n_pend] = self._anchor_dir
                        self._pend_px[self._n_pend] = px_k
                        self._pend_lot[self._n_pend] = pb_lot
                        self._n_pend += 1

            _fl_after, net_after = self._floating_and_inv(b_now, a_now)
            if abs(net_after) > 1e-6:
                want_rg_dir = -1 if net_after > 0.0 else 1
                rg_ref = (
                    self._anchor_px
                    if (self._anchor_dir == -want_rg_dir and self._anchor_px > 0.0)
                    else (b_now if want_rg_dir < 0 else a_now)
                )
                tight_mult = 0.65 if (0.18 < intent <= 0.48) else 1.0
                rg_d = max(broker_min_d * 1.5, deepest_pb_d + dec["rg_buffer_atr"] * atr * tight_mult)
                tgt_rg = (rg_ref - rg_d) if want_rg_dir < 0 else (rg_ref + rg_d)
                if self._rg_active == 0 or self._rg_dir != want_rg_dir:
                    self._rg_active = 1
                    self._rg_dir = want_rg_dir
                    self._rg_px = tgt_rg
                else:
                    if want_rg_dir < 0 and tgt_rg > self._rg_px + 3.0:
                        self._rg_px = tgt_rg
                    elif want_rg_dir > 0 and tgt_rg < self._rg_px - 3.0:
                        self._rg_px = tgt_rg
            else:
                self._rg_active = 0

        adv_lp = 1 if self._mode == "poker" else 0
        t_next = min(self._t_end, t + STEP_SEC)
        res = _advance_pokermaster_bars(
            t, t_next,
            ep["bid_last"], ep["ask_last"],
            ep["bid_min"], ep["bid_max"],
            ep["ask_min"], ep["ask_max"],
            ep["atr_1m"],
            self._pos_dir, self._pos_px, self._pos_lot, self._pos_open_t, self._n_pos,
            self._pend_dir, self._pend_px, self._pend_lot, self._n_pend,
            self._rg_active, self._rg_dir, self._rg_px,
            adv_lp, self._lp_skew, shark_skew_target, shark_spread_mult, shark_active,
        )
        (
            self._n_pos, self._n_pend, self._rg_active, self._rg_dir, self._rg_px, self._lp_skew,
            r_d, gw_d, gl_d, ntr_d, nw_d, pbf_d, rgt_d, hold_d, max_adv_atr,
        ) = res
        self._adv_pressure = 0.70 * self._adv_pressure + 0.30 * float(min(3.0, max_adv_atr))
        self._realized += r_d
        self._gross_win += gw_d
        self._gross_loss += gl_d
        self._n_trades += ntr_d
        self._n_wins += nw_d
        if self._n_trades > self._prev_n_trades:
            dt_n = self._n_trades - self._prev_n_trades
            dw_n = self._n_wins - self._prev_n_wins
            self._win_rate_ema = 0.85 * self._win_rate_ema + 0.15 * (float(dw_n) / float(dt_n))
            self._prev_n_trades = self._n_trades
            self._prev_n_wins = self._n_wins
        self._pb_fills += pbf_d
        self._rg_triggers += rgt_d
        self._hold_sum += hold_d
        self._pos_sum += float(self._n_pos)
        self._step_cnt += 1
        if self._n_pos > self._max_open_pos:
            self._max_open_pos = self._n_pos
        if self._n_pos == 0:
            self._anchor_dir = 0
            self._basket_peak = 0.0
        self._t = t_next

        terminated = self._t >= self._t_end
        b_end = float(ep["bid_last"][self._t]) + self._lp_skew
        a_end = float(ep["ask_last"][self._t]) + self._lp_skew
        if terminated and self._n_pos > 0:
            _nc2, b2, c2 = self._close_all(b_end, a_end, self._t)
            close_bonus += b2
            churn_pen += c2

        fl_end, net_end = self._floating_and_inv(b_end, a_end)
        eq = self._realized + fl_end
        delta_eq = eq - self._eq_prev
        if eq > self._eq_peak:
            self._eq_peak = eq
        dd = self._eq_peak - eq
        delta_dd = max(0.0, dd - self._dd_prev)
        if dd > self._max_dd:
            self._max_dd = dd

        vol_sh = float(ep["vol_shock"][self._t])
        # Selective Monster-Hand Ante ONLY (ZERO penalty for folding junk hands!)
        monster_ante = -0.004 if (
            self._n_pos == 0
            and self._n_pend == 0
            and abs(h_edge) > 0.25
            and er_now > 0.30
            and spr <= 15.0
        ) else 0.0
        chop_bet_pen = -0.012 * ((entry_lot / 0.01) - 1.0) * vol_sh * max(0.0, 1.0 - er_now)
        crowd_pen = -0.006 * max(0, self._n_pos - 3) * vol_sh - 0.003 * max(0, self._n_pend - 3)

        # Greed-Giveback Penalty: punishes watching a winning pot drop below 55% of peak without banking!
        giveback_pen = 0.0
        if (not explicitly_banked) and self._n_pos > 0 and prev_peak_for_gb >= 0.80 and fl_end < 0.55 * prev_peak_for_gb:
            giveback_pen = -0.25 * max(0.0, prev_fl_for_gb - fl_end)
        # Winning-Stack Protection: protect chips once session stack is ahead > +$2.00!
        win_stack_cvar_extra = 0.20 if self._realized > 2.0 else 0.0

        reward = float(
            delta_eq
            - (0.20 + self.cvar_lambda + win_stack_cvar_extra) * delta_dd
            + monster_ante
            + close_bonus
            + bank_chips_bonus
            + giveback_pen
            - churn_pen
            + chop_bet_pen
            + crowd_pen
            - 0.0015 * abs(net_end) * vol_sh
        )
        self._eq_prev = eq
        self._dd_prev = dd
        return delta_eq, delta_dd, reward, float(terminated)

    def step(self, action: np.ndarray):
        sk_t, spr_m, sk_act = 0.0, 1.0, 0
        if self._mode == "shark" and self._active_shark is not None:
            s_act, _ = self._active_shark.predict(self._shark_obs(), deterministic=self.fixed_eval)
            sa = np.clip(np.asarray(s_act, dtype=np.float32).reshape(-1), -1.0, 1.0)
            atr_now = max(12.0, float(self._ep["atr_1m"][min(self._t, len(self._ep["atr_1m"]) - 1)]))
            sk_t = float(sa[0]) * 0.65 * atr_now + float(sa[2]) * 0.25 * atr_now
            spr_m = 1.0 + 0.4 * (float(sa[1]) + 1.0)
            sk_act = 1
        _deq, _ddd, rew, tf = self._apply_pokermaster_step(action, sk_t, spr_m, sk_act)
        terminated = bool(tf > 0.5)
        info = {}
        if terminated:
            info = {
                "net_pnl": self._realized,
                "gross_win": self._gross_win,
                "gross_loss": self._gross_loss,
                "n_trades": self._n_trades,
                "n_wins": self._n_wins,
                "max_dd": self._max_dd,
                "max_open_pos": self._max_open_pos,
                "avg_open_pos": (self._pos_sum / self._step_cnt) if self._step_cnt > 0 else 0.0,
                "avg_entry_lot": (self._e_lot_sum / self._lot_cnt) if self._lot_cnt > 0 else LOT_UNIT,
                "avg_pb_lot": (self._p_lot_sum / self._lot_cnt) if self._lot_cnt > 0 else LOT_UNIT,
                "max_entry_lot": self._max_entry_lot if self._lot_cnt > 0 else LOT_UNIT,
                "pb_fills": self._pb_fills,
                "rearguard_triggers": self._rg_triggers,
                "avg_hold_s": (self._hold_sum / self._n_trades) if self._n_trades > 0 else 0.0,
            }
        return self._obs(), rew, terminated, False, info


class SharkAdversaryV3Env(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, episodes: List[Dict], frozen_pm: Any, max_ep_steps: int = 240, seed: int = 77):
        super().__init__()
        self._inner = BtcPokerMasterV3Env(episodes=episodes, modes=["poker"] * len(episodes), fixed_eval=False, max_ep_steps=max_ep_steps, seed=seed)
        self._pm = frozen_pm
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(10,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        self._inner.reset(seed=seed, options=options)
        return self._inner._shark_obs(), {}

    def step(self, sa_in: np.ndarray):
        sa = np.clip(np.asarray(sa_in, dtype=np.float32).reshape(-1), -1.0, 1.0)
        pm_act, _ = self._pm.predict(self._inner._obs(), deterministic=True)
        atr_now = max(12.0, float(self._inner._ep["atr_1m"][min(self._inner._t, len(self._inner._ep["atr_1m"]) - 1)]))
        sk_t = float(sa[0]) * 0.65 * atr_now + float(sa[2]) * 0.25 * atr_now
        spr_m = 1.0 + 0.4 * (float(sa[1]) + 1.0)
        deq, _ddd, _pr, tf = self._inner._apply_pokermaster_step(pm_act, sk_t, spr_m, shark_active=1)
        return self._inner._shark_obs(), float(-deq - 0.08 * float(np.dot(sa, sa))), bool(tf > 0.5), False, {}


def _build_6_cands_v3(raw_act: np.ndarray, h_edge: float) -> np.ndarray:
    d_s = 1.0 if h_edge >= 0.0 else -1.0
    c = np.zeros((6, 7), dtype=np.float32)
    c[0] = np.clip(np.asarray(raw_act, dtype=np.float32).reshape(7), -1.0, 1.0)
    c[1] = np.array([0.30, -1.0, -1.0, 0.30, 0.20, -0.35, -0.60], dtype=np.float32)   # CHECK_TIGHT
    c[2] = np.array([0.62 * d_s, -0.50, -0.35, -0.25, -0.15, -0.15, -0.20], dtype=np.float32)  # SNIPER_PROBE
    c[3] = np.array([0.78 * d_s, 0.00, -0.35, -0.45, -0.10, 0.15, 0.20], dtype=np.float32)     # VALUE_RAISE
    c[4] = np.array([0.92 * d_s, 0.75, 0.35, -0.55, 0.05, 0.45, 0.60], dtype=np.float32)       # MONSTER_PRESS
    c[5] = np.array([-0.35, -1.0, -1.0, 0.30, 0.20, -0.35, -1.0], dtype=np.float32)            # BANK_CHIPS (lock pot!)
    return c


def select_best_poker_play_v3(
    model: Any, obs32: np.ndarray, atr: float, spr: float, h_edge: float,
    er_5m: float, net_lots: float, tot_pl: float, vol_shock: float, seed_val: int = 42,
) -> Tuple[np.ndarray, str]:
    oa = np.asarray(obs32, dtype=np.float32).reshape(32)
    raw_act, _ = model.predict(oa, deterministic=True)
    cands = _build_6_cands_v3(raw_act, h_edge)
    n_c = cands.shape[0]
    with torch.no_grad():
        obs_t = torch.as_tensor(np.repeat(oa[None, :], n_c, axis=0), dtype=torch.float32, device=model.device)
        act_t = torch.as_tensor(cands, dtype=torch.float32, device=model.device)
        q_out = model.critic(obs_t, act_t)
        q_flat = q_out.permute(1, 0, 2).reshape(n_c, -1)
        q_sorted, _ = torch.sort(q_flat, dim=1)
        k20 = max(1, int(q_sorted.shape[1] * 0.20))
        c_sc = (q_sorted.mean(dim=1) - 0.50 * torch.clamp(-q_sorted[:, :k20].mean(dim=1), min=0.0)).detach().cpu().numpy()
    m_sc = _mc_eval_5_plays(cands, float(atr), float(spr), float(np.sign(h_edge)), float(er_5m), float(net_lots), float(tot_pl), float(vol_shock), int(seed_val) & 0x7FFFFFFF)
    cn = (c_sc - float(np.mean(c_sc))) / max(1e-3, float(np.std(c_sc)))
    mn = (m_sc - float(np.mean(m_sc))) / max(1e-3, float(np.std(m_sc)))
    bi = int(np.argmax(0.55 * cn + 0.45 * mn))
    return cands[bi].copy(), PLAY_NAMES_V3[bi]


class CvarLagrangeV3CB(BaseCallback):
    def __init__(self, env_ref: BtcPokerMasterV3Env, label: str, update_every: int = 16, print_every: int = 10_000):
        super().__init__()
        self.env_ref = env_ref
        self.label = label
        self.update_every = update_every
        self.print_every = print_every
        self._dds: List[float] = []
        self._last_p = 0
        self._t0 = time.time()

    def _on_step(self) -> bool:
        for inf in (self.locals.get("infos") or []):
            if isinstance(inf, dict) and "max_dd" in inf:
                self._dds.append(float(inf["max_dd"]))
                if len(self._dds) >= self.update_every:
                    arr = np.sort(np.asarray(self._dds, dtype=np.float64))
                    c95 = float(arr[max(0, int(math.ceil(0.95 * len(arr))) - 1):].mean())
                    self.env_ref.set_cvar_lambda(self.env_ref.cvar_lambda + 0.03 * (c95 - CVAR_DD_BUDGET) / CVAR_DD_BUDGET)
                    self._dds.clear()
        if self.num_timesteps - self._last_p >= self.print_every:
            self._last_p = self.num_timesteps
            print(f"    [{self.label}] step={self.num_timesteps:,} lam={self.env_ref.cvar_lambda:.3f} elapsed={time.time()-self._t0:.1f}s", flush=True)
        return True


def eval_v3(
    model: Any, episodes: List[Dict], mode: str, shark_pool: Optional[List[Any]] = None,
    use_council: bool = True, selective_gate_thr: float = 0.0,
) -> Dict[str, Any]:
    env = BtcPokerMasterV3Env(
        episodes=episodes, modes=[mode] * len(episodes), shark_pool=shark_pool,
        fixed_eval=True, selective_gate_thr=selective_gate_thr,
    )
    tot_pnl = tot_gw = tot_gl = 0.0
    tot_tr = tot_w = tot_pb = tot_rg = max_open = 0
    dds: List[float] = []
    ae_l = ap_l = ao_p = max_e_l = hw = ms_sum = 0.0
    n_calls = 0
    tech_c = {n: 0 for n in PLAY_NAMES_V3}
    for ep_i in range(len(episodes)):
        obs, _ = env.reset(options={"ep_idx": ep_i})
        done = False
        info: Dict[str, Any] = {}
        st = 0
        while not done:
            ep = env._ep
            t = min(env._t, len(ep["bid_last"]) - 1)
            b = float(ep["bid_last"][t]) + env._lp_skew
            a = float(ep["ask_last"][t]) + env._lp_skew
            fl, net = env._floating_and_inv(b, a)
            if use_council:
                tc0 = time.perf_counter()
                act, tname = select_best_poker_play_v3(
                    model, obs, float(ep["atr_1m"][t]), max(0.5, a - b), float(ep["hand_edge"][t]),
                    float(ep["er_5m"][t]), float(net), float(fl), float(ep["vol_shock"][t]), 1000 * ep_i + st,
                )
                ms_sum += (time.perf_counter() - tc0) * 1000.0
                n_calls += 1
                tech_c[tname] = tech_c.get(tname, 0) + 1
            else:
                act, _ = model.predict(obs, deterministic=True)
            obs, _, done, _, info = env.step(act)
            st += 1
        tot_pnl += float(info.get("net_pnl", 0.0))
        tot_gw += float(info.get("gross_win", 0.0))
        tot_gl += float(info.get("gross_loss", 0.0))
        ntr = int(info.get("n_trades", 0))
        tot_tr += ntr
        tot_w += int(info.get("n_wins", 0))
        dds.append(float(info.get("max_dd", 0.0)))
        max_open = max(max_open, int(info.get("max_open_pos", 0)))
        ao_p += float(info.get("avg_open_pos", 0.0))
        ae_l += float(info.get("avg_entry_lot", LOT_UNIT))
        ap_l += float(info.get("avg_pb_lot", LOT_UNIT))
        max_e_l = max(max_e_l, float(info.get("max_entry_lot", LOT_UNIT)))
        tot_pb += int(info.get("pb_fills", 0))
        tot_rg += int(info.get("rearguard_triggers", 0))
        hw += float(info.get("avg_hold_s", 0.0)) * ntr
    arr = np.sort(np.asarray(dds, dtype=np.float64)) if dds else np.array([0.0])
    c95 = float(arr[max(0, int(math.ceil(0.95 * len(arr))) - 1):].mean())
    pf = (tot_gw / tot_gl) if tot_gl > 1e-9 else (99.0 if tot_gw > 0 else 0.0)
    ne = max(1, len(episodes))
    return {
        "net_pnl": round(tot_pnl, 2),
        "gross_win": round(tot_gw, 2),
        "gross_loss": round(tot_gl, 2),
        "pf": round(min(99.0, pf), 3),
        "wr_pct": round((100.0 * tot_w / tot_tr) if tot_tr > 0 else 0.0, 1),
        "n_trades": int(tot_tr),
        "max_dd": round(float(arr.max()), 2),
        "cvar95_dd": round(c95, 2),
        "max_open_pos": int(max_open),
        "avg_open_pos": round(ao_p / ne, 2),
        "avg_entry_lot": round(ae_l / ne, 4),
        "avg_pb_lot": round(ap_l / ne, 4),
        "max_entry_lot": round(max_e_l, 2),
        "pb_fills": int(tot_pb),
        "rearguard_triggers": int(tot_rg),
        "avg_hold_s": round((hw / tot_tr) if tot_tr > 0 else 0.0, 1),
        "council_ms": round(ms_sum / max(1, n_calls), 2),
        "techniques": tech_c,
        "n_episodes": len(episodes),
    }


def _make_tqc_v3(env, device: str, net_arch: List[int], seed: int) -> TQC:
    return TQC(
        "MlpPolicy", env, learning_rate=2.5e-4, batch_size=256, buffer_size=250_000,
        learning_starts=1_500, train_freq=16, gradient_steps=4, gamma=0.99, tau=0.005,
        top_quantiles_to_drop_per_net=2,
        policy_kwargs=dict(net_arch=net_arch, n_quantiles=25, n_critics=2),
        device=device, seed=seed, verbose=0,
    )


def main() -> None:
    t0_all = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    warmup_mc_council()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU"
    print(f"=== LAB O: PÓKERMESTER V3 WORKSHOP (149.7M REAL TICKS + HAND-READER + 4-ROUND SHARK) on {device} ({gpu_name}) ===", flush=True)

    apr_1s, _ = load_1s_npz(CACHE_APR_OCT_NPZ)
    nov_1s, _ = load_1s_npz(CACHE_NOV_EXAM_NPZ)
    dec_1s = load_dec_live_l2_as_1s()

    # STAGE A: Real Causal Hand-Reader Ensemble
    reader, hr_metrics = train_hand_reader(apr_1s)

    # STAGE B: 240x2h Real Train + 24x2h Oct OOS + Blind Nov/Dec + Poker
    t_b = time.time()
    print("\n=== STAGE B: ENRICHING 240×2h (480h) REAL TICKS + OCT OOS + BLIND EXAMS ===", flush=True)
    raw_train = _sample_raw_slices(apr_1s, 0, OCT1_2026_TS, n_slices=240, slice_len=7500, seed=42)
    raw_oct = _sample_raw_slices(apr_1s, OCT1_2026_TS, int(apr_1s["ts"][-1]), n_slices=24, slice_len=7500, seed=99)
    raw_nov = [_make_raw_ep(nov_1s, s, e, f"NOV_{i}") for i, (s, e) in enumerate(_find_continuous_segments(nov_1s["ts"], 1800, 60))]
    raw_dec = [_make_raw_ep(dec_1s, s, e, f"DEC_{i}") for i, (s, e) in enumerate(_find_continuous_segments(dec_1s["ts"], 900, 60))]
    raw_pk_tr = _build_poker_episodes(list(range(200, 224)), n_sec=3900)
    raw_pk_st = _build_poker_episodes(list(range(920, 940)), n_sec=3900)

    real_train = [enrich_episode_with_hand_reader(e, reader) for e in raw_train]
    oct_val = [enrich_episode_with_hand_reader(e, reader) for e in raw_oct]
    nov_eps = [enrich_episode_with_hand_reader(e, reader) for e in raw_nov]
    dec_eps = [enrich_episode_with_hand_reader(e, reader) for e in raw_dec]
    poker_train = [enrich_episode_with_hand_reader(e, reader) for e in raw_pk_tr]
    poker_stress = [enrich_episode_with_hand_reader(e, reader) for e in raw_pk_st]
    print(f"  Enriched in {time.time()-t_b:.1f}s | real_train={len(real_train)}x2h | oct_val={len(oct_val)}x2h | nov={len(nov_eps)} | dec={len(dec_eps)}", flush=True)

    # STAGE C: 4-Round Championship with Oct OOS Checkpoint Gate
    print("\n=== STAGE C: 4-ROUND HEAVY-IRON CHAMPIONSHIP (160k PM3 + 30k SHARKS) ===", flush=True)
    best_oct_score = -1e18
    best_round = 0
    best_tmp = MODELS_DIR / "_lab_o_best_tmp.zip"
    round_log = []

    r1_eps = real_train[:120] + poker_train
    r1_modes = ["real"] * 120 + ["poker"] * len(poker_train)
    env_r1 = BtcPokerMasterV3Env(r1_eps, r1_modes, cvar_lambda=0.20, seed=301)
    pm = _make_tqc_v3(env_r1, device, net_arch=[256, 256, 128], seed=301)
    cb1 = CvarLagrangeV3CB(env_r1, "PM3_R1")
    pm.learn(total_timesteps=40_000, callback=cb1)
    m_oct = eval_v3(pm, oct_val, mode="real", use_council=False)
    sc_oct = m_oct["net_pnl"] - 0.30 * m_oct["max_dd"]
    round_log.append({"round": 1, "oct_score": round(sc_oct, 2), **m_oct})
    print(f"  [R1 OCT OOS] PnL=${m_oct['net_pnl']:+.2f} | DD=${m_oct['max_dd']:.1f} | TR={m_oct['n_trades']} | Score={sc_oct:+.2f}", flush=True)
    if sc_oct > best_oct_score:
        best_oct_score, best_round = sc_oct, 1
        pm.save(str(best_tmp))

    print("  [R1b] Training SHARK_1 (15k steps)...", flush=True)
    s1 = _make_tqc_v3(SharkAdversaryV3Env(poker_train, pm, seed=401), device, net_arch=[128, 128], seed=401)
    s1.learn(total_timesteps=15_000)

    r2_eps = real_train[60:200] + poker_train[:12] + poker_train[:20]
    r2_modes = ["real"] * 140 + ["poker"] * 12 + ["shark"] * 20
    env_r2 = BtcPokerMasterV3Env(r2_eps, r2_modes, shark_pool=[s1], cvar_lambda=env_r1.cvar_lambda, seed=302)
    pm.set_env(env_r2)
    pm.learn(total_timesteps=40_000, callback=CvarLagrangeV3CB(env_r2, "PM3_R2"), reset_num_timesteps=False)
    m_oct = eval_v3(pm, oct_val, mode="real", use_council=False)
    sc_oct = m_oct["net_pnl"] - 0.30 * m_oct["max_dd"]
    round_log.append({"round": 2, "oct_score": round(sc_oct, 2), **m_oct})
    print(f"  [R2 OCT OOS] PnL=${m_oct['net_pnl']:+.2f} | DD=${m_oct['max_dd']:.1f} | TR={m_oct['n_trades']} | Score={sc_oct:+.2f}", flush=True)
    if sc_oct > best_oct_score:
        best_oct_score, best_round = sc_oct, 2
        pm.save(str(best_tmp))

    print("  [R2b] Training SHARK_2 (15k steps)...", flush=True)
    s2 = _make_tqc_v3(SharkAdversaryV3Env(poker_train, pm, seed=402), device, net_arch=[128, 128], seed=402)
    s2.learn(total_timesteps=15_000)
    s2.save(str(SHARK_BOSS_PATH))

    r3_eps = real_train[:160] + poker_train[:12] + poker_train[:24]
    r3_modes = ["real"] * 160 + ["poker"] * 12 + ["shark"] * 24
    env_r3 = BtcPokerMasterV3Env(r3_eps, r3_modes, shark_pool=[s1, s2], cvar_lambda=env_r2.cvar_lambda, seed=303)
    pm.set_env(env_r3)
    pm.learn(total_timesteps=40_000, callback=CvarLagrangeV3CB(env_r3, "PM3_R3"), reset_num_timesteps=False)
    m_oct = eval_v3(pm, oct_val, mode="real", use_council=False)
    sc_oct = m_oct["net_pnl"] - 0.30 * m_oct["max_dd"]
    round_log.append({"round": 3, "oct_score": round(sc_oct, 2), **m_oct})
    print(f"  [R3 OCT OOS] PnL=${m_oct['net_pnl']:+.2f} | DD=${m_oct['max_dd']:.1f} | TR={m_oct['n_trades']} | Score={sc_oct:+.2f}", flush=True)
    if sc_oct > best_oct_score:
        best_oct_score, best_round = sc_oct, 3
        pm.save(str(best_tmp))

    r4_eps = real_train[80:240] + poker_train[:24]
    r4_modes = ["real"] * 160 + ["shark"] * 24
    env_r4 = BtcPokerMasterV3Env(r4_eps, r4_modes, shark_pool=[s1, s2], cvar_lambda=max(env_r3.cvar_lambda, 0.50), seed=304)
    pm.set_env(env_r4)
    pm.learn(total_timesteps=40_000, callback=CvarLagrangeV3CB(env_r4, "PM3_R4"), reset_num_timesteps=False)
    m_oct = eval_v3(pm, oct_val, mode="real", use_council=False)
    sc_oct = m_oct["net_pnl"] - 0.30 * m_oct["max_dd"]
    round_log.append({"round": 4, "oct_score": round(sc_oct, 2), **m_oct})
    print(f"  [R4 OCT OOS] PnL=${m_oct['net_pnl']:+.2f} | DD=${m_oct['max_dd']:.1f} | TR={m_oct['n_trades']} | Score={sc_oct:+.2f}", flush=True)
    if sc_oct > best_oct_score:
        best_oct_score, best_round = sc_oct, 4
        pm.save(str(best_tmp))

    print(f"  WINNER CHECKPOINT: Round {best_round} (Oct OOS Score={best_oct_score:+.2f})", flush=True)
    best_pm = TQC.load(str(best_tmp), device=device)
    best_pm.save(str(PM3_MODEL_PATH))

    # STAGE D: Strict 4-Arena Blind Final Exam (Council + Selective Gate tuned on Oct!)
    print("\n=== STAGE D: STRICT 4-ARENA BLIND FINAL EXAM (PM3 + SELECTIVE GATE) ===", flush=True)
    pm3_res = {
        "nov_blind": eval_v3(best_pm, nov_eps, mode="real", use_council=True),
        "dec_blind": eval_v3(best_pm, dec_eps, mode="real", use_council=True),
        "poker_stress": eval_v3(best_pm, poker_stress, mode="poker", use_council=True),
        "shark_boss": eval_v3(best_pm, poker_stress, mode="shark", shark_pool=[s2], use_council=True),
    }
    pm3_gated = {
        "nov_blind": eval_v3(best_pm, nov_eps, mode="real", use_council=True, selective_gate_thr=reader.best_thr),
        "dec_blind": eval_v3(best_pm, dec_eps, mode="real", use_council=True, selective_gate_thr=reader.best_thr),
    }
    for k, m in pm3_res.items():
        print(f"  PM3       {k:13s} | PnL=${m['net_pnl']:+7.2f} | PF={m['pf']:.3f} | WR={m['wr_pct']:.1f}% | DD=${m['max_dd']:.2f} | TR={m['n_trades']} | Lot={m['avg_entry_lot']:.3f}/{m['avg_pb_lot']:.3f} | Bank={m['techniques'].get('BANK_CHIPS',0)} | Council={m['council_ms']:.2f}ms", flush=True)
    for k, m in pm3_gated.items():
        print(f"  PM3_GATED {k:13s} | PnL=${m['net_pnl']:+7.2f} | PF={m['pf']:.3f} | WR={m['wr_pct']:.1f}% | DD=${m['max_dd']:.2f} | TR={m['n_trades']} | Lot={m['avg_entry_lot']:.3f}/{m['avg_pb_lot']:.3f} | Council={m['council_ms']:.2f}ms", flush=True)

    # Load baselines
    comp = {"POKERMASTER_V3": pm3_res, "POKERMASTER_V3_GATED": pm3_gated}
    if LAB_N_REPORT_JSON.exists():
        with open(LAB_N_REPORT_JSON) as f:
            ln_r = json.load(f)
        if "results" in ln_r:
            comp["POKERMASTER_V2"] = ln_r["results"]
    if LAB_M_HEAVY_JSON.exists():
        with open(LAB_M_HEAVY_JSON) as f:
            lm = json.load(f).get("leaderboard", {})
        for name in ("A_POKER_FORTRESS", "RL_B_SANDGRAIN_TQC", "B_SANDGRAIN_FORTRESS"):
            if name in lm:
                comp[name] = lm[name]

    nov_best_net = max(pm3_res["nov_blind"]["net_pnl"], pm3_gated["nov_blind"]["net_pnl"])
    dec_best_net = max(pm3_res["dec_blind"]["net_pnl"], pm3_gated["dec_blind"]["net_pnl"])
    verdict = "PROMOTE_TO_WINGMAN" if (nov_best_net > 0.0 and dec_best_net > 0.0) else "KEEP_TRAINING"

    report = {
        "ticket": "LAB-O-POKERMASTER-V3-WORKSHOP",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0_all, 1),
        "device": device,
        "gpu": gpu_name,
        "hand_reader_metrics": hr_metrics,
        "winner_round": best_round,
        "best_oct_score": round(best_oct_score, 2),
        "round_log": round_log,
        "results": pm3_res,
        "results_gated": pm3_gated,
        "comparison": comp,
        "verdict": verdict,
        "model_path": str(PM3_MODEL_PATH),
        "hand_reader_path": str(HAND_READER_PKL),
    }
    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    def _cell(m):
        if not m:
            return "—"
        return f"${m.get('net_pnl',0):+.2f} (PF {m.get('pf',0):.2f}, DD ${m.get('max_dd',0):.1f}, {m.get('n_trades',0)}tr)"

    lines = [
        "# Lab O — Pókermester v3 Műhely (149.7M Valós Tick + Zseton-Tudatos BANK_CHIPS + 4-Round Shark)",
        "",
        f"- **Generated (UTC):** `{report['generated_utc']}` | **Elapsed:** `{report['elapsed_sec']}s`",
        f"- **Hand-Reader Oct OOS:** LogLoss `{hr_metrics['val_logloss']}` | DirAUC `{hr_metrics['val_dir_auc']}` | BestThr `{hr_metrics['best_thr_oct']}` (`{hr_metrics['best_dir_wr_oct_pct']}%` DirWR)",
        f"- **Winner Checkpoint:** Round `{best_round}` (Oct OOS Score `{best_oct_score:+.2f}`)",
        f"- **Verdict:** **`{verdict}`**",
        "",
        "| Modell | NOV Vak (14 ep) | DEC Vak (6 ep) | Poker Stress (20 ep) | Shark Boss (20 ep) |",
        "|---|---|---|---|---|",
    ]
    for name in ("POKERMASTER_V3", "POKERMASTER_V3_GATED", "POKERMASTER_V2", "A_POKER_FORTRESS", "RL_B_SANDGRAIN_TQC", "B_SANDGRAIN_FORTRESS"):
        if name in comp:
            d = comp[name]
            lines.append(f"| `{name}` | {_cell(d.get('nov_blind'))} | {_cell(d.get('dec_blind'))} | {_cell(d.get('poker_stress'))} | {_cell(d.get('shark_boss'))} |")
    lines.append("")
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nDONE ({verdict}) in {report['elapsed_sec']}s -> {REPORT_MD.name}", flush=True)


if __name__ == "__main__":
    main()
