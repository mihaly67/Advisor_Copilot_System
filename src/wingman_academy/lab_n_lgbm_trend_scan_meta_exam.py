#!/usr/bin/env python3
"""
lab_n_lgbm_trend_scan_meta_exam.py — Ticket LAB-N:
Pure LightGBM Stack (Trend-Scanning LGB + Native 1m Fixed-Horizon LGB + Meta-LightGBM Supervisor)
AND Apples-to-Apples Keep-or-Drop Audit of TCN v3.

Strict leak-free invariants:
  - Reuses LAB-M verified strictly causal native-1m 45-col features (`causality == 0.0`).
  - Meta-Supervisor (`META_FH`, `META_TS`, `META_FH+TCN`) trained STRICTLY on
    purged chronological out-of-sample (2024 + 2025) primary predictions — ZERO in-sample leakage!
  - Thresholds calibrated strictly on VAL (2026 H1).
  - Final blind evaluation on:
      BLIND_A : 2026-07-01 .. 2026-10-30 (~34.5k 5m-aligned bars)
      BLIND_B : live Dec 23-30 2026 history_init.csv ($48k regime, + last night's 20-21h & 00:30-01:45 CET)
  - Zero live side effects; NO edits to live Radar, advisor_window, bridge, or running processes.
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from numba import njit

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v8_rl.alpha_lab.stage3_guerrilla_scalp_audit import load_m1_arrays
from wingman_academy.data_5m_1m import build_price_features_causal, filter_hmm_7col
from wingman_academy.lab_m_horizon_3class_tournament import (
    ALL_FEAT_NAMES,
    BLIND_A_START_TS,
    FIT_END_TS,
    HISTORY_INIT_CSV,
    HORIZONS,
    SPREAD_PTS,
    VAL_END_TS,
    VAL_START_TS,
    _resample_m1_to_5m,
    attach_causal_hmm_to_1m,
    build_causal_1m_features,
    build_horizon_targets_nb,
)
from wingman_academy.tcn_multi_horizon import SEQ_LEN, build_extra_v3_features, build_tcn_model
from wingman_academy.wingman_live_runner import _load_history_init_m1

MODELS_DIR = Path("/data/LGBM_copilot/models/wingman_academy")
REPORT_JSON = MODELS_DIR / "lab_n_meta_report.json"
REPORT_MD = MODELS_DIR / "LAB_N_META_REPORT.md"
FROZEN_BUNDLE = MODELS_DIR / "lab_n_lgbm_meta_pre_nov2026.pkl"

F1_FIT_END_TS = int(datetime(2023, 12, 28, 0, 0, tzinfo=timezone.utc).timestamp())
F1_OOF_START_TS = int(datetime(2024, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp())
F1_OOF_END_TS = int(datetime(2024, 12, 28, 0, 0, tzinfo=timezone.utc).timestamp())
F2_OOF_START_TS = int(datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp())
F2_OOF_END_TS = int(datetime(2025, 12, 28, 0, 0, tzinfo=timezone.utc).timestamp())

# Causal regime feature indices from ALL_FEAT_NAMES for Meta-Supervisor
META_REGIME_COLS: Tuple[str, ...] = (
    "er_5m", "er_15m", "er_30m",
    "ret_1m", "ret_5m", "ret_15m",
    "rev_rate_1m_30", "rev_rate_5m_60", "ac_1m_60",
    "atr_rel_60m", "rng_comp_5_30",
    "hmm_p_calm", "hmm_p_active", "hmm_p_shock", "hmm_entropy", "hmm_dq_speed",
    "sin_hour", "cos_hour",
)
META_REGIME_IDX: np.ndarray = np.array([ALL_FEAT_NAMES.index(c) for c in META_REGIME_COLS], dtype=np.int64)


# ---------------------------------------------------------------------------
# 1. Fast Numba Trend-Scanning Labels (Lopez de Prado)
# ---------------------------------------------------------------------------
@njit(cache=False)
def compute_trend_scanning_labels_nb(
    m1_ts: np.ndarray,
    m1_c: np.ndarray,
    min_L: int,
    max_L: int,
    step: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly contiguous OLS Trend-Scanning labels on 1m closes.
    For each t, searches L in [min_L..max_L] step `step`, picks L* = argmax |t_stat|.
    Returns: (valid_ts bool, y_ts int8 [1=up, 0=down], w_ts float32 clip(|t|, 0.5, 4.0)).
    """
    n = len(m1_c)
    valid = np.zeros(n, dtype=np.bool_)
    y = np.zeros(n, dtype=np.int8)
    w = np.ones(n, dtype=np.float32)

    for t in range(n - min_L):
        best_abs_t = -1.0
        best_t = 0.0
        found = False
        L = min_L
        while L <= max_L:
            if t + L >= n:
                break
            if m1_ts[t + L] != m1_ts[t] + L * 60:
                L += step
                continue
            m_pts = L + 1
            x_mean = 0.5 * float(L)
            s_xx = float(m_pts) * (float(m_pts) * float(m_pts) - 1.0) / 12.0
            y_sum = 0.0
            for i in range(m_pts):
                y_sum += m1_c[t + i]
            y_mean = y_sum / float(m_pts)
            s_xy = 0.0
            for i in range(m_pts):
                s_xy += (float(i) - x_mean) * (m1_c[t + i] - y_mean)
            beta = s_xy / s_xx
            alpha = y_mean - beta * x_mean
            rss = 0.0
            for i in range(m_pts):
                e = m1_c[t + i] - (alpha + beta * float(i))
                rss += e * e
            dof = m_pts - 2
            if dof < 1:
                dof = 1
            s2 = rss / float(dof)
            if s2 <= 1e-12:
                if abs(beta) > 1e-12:
                    t_val = 100.0 if beta > 0.0 else -100.0
                else:
                    t_val = 0.0
            else:
                se = math.sqrt(s2 / s_xx)
                t_val = beta / se if se > 1e-12 else 0.0
            abs_t = abs(t_val)
            if abs_t > best_abs_t:
                best_abs_t = abs_t
                best_t = t_val
                found = True
            L += step
        if found and best_abs_t > 1e-9:
            valid[t] = True
            y[t] = 1 if best_t > 0.0 else 0
            wv = best_abs_t
            if wv < 0.5:
                wv = 0.5
            elif wv > 4.0:
                wv = 4.0
            w[t] = wv

    return valid, y, w


# ---------------------------------------------------------------------------
# 2. Strictly Causal Meta-Feature Builder & Meta-Switch Routing
# ---------------------------------------------------------------------------
def build_meta_features(
    X_rows: np.ndarray,
    p_fh_all5: np.ndarray,
    p_ts_short: np.ndarray,
    p_ts_med: np.ndarray,
    p_cand: np.ndarray,
    p_tcn_h: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build strictly causal candidate-conditioned features for Meta-LightGBM Supervisor."""
    d_cand = np.where(p_cand >= 0.5, 1.0, -1.0).astype(np.float32)
    cand_conf = np.abs(p_cand - 0.5).astype(np.float32)
    agree_ts_s = d_cand * (p_ts_short - 0.5).astype(np.float32)
    agree_ts_m = d_cand * (p_ts_med - 0.5).astype(np.float32)
    fh_avg = np.mean(p_fh_all5, axis=1).astype(np.float32)
    agree_fh_avg = d_cand * (fh_avg - 0.5)

    reg = X_rows[:, META_REGIME_IDX].astype(np.float32)
    idx_r5 = META_REGIME_COLS.index("ret_5m")
    idx_r15 = META_REGIME_COLS.index("ret_15m")
    with_ret5 = d_cand * reg[:, idx_r5]
    with_ret15 = d_cand * reg[:, idx_r15]

    cols = [
        cand_conf[:, None],
        agree_ts_s[:, None],
        agree_ts_m[:, None],
        agree_fh_avg[:, None],
        with_ret5[:, None],
        with_ret15[:, None],
        reg,
    ]
    if p_tcn_h is not None:
        pt = np.nan_to_num(p_tcn_h, nan=0.5).astype(np.float32)
        t_conf = np.abs(pt - 0.5)
        t_agree = d_cand * (pt - 0.5)
        cols.extend([t_conf[:, None], t_agree[:, None]])
    return np.hstack(cols).astype(np.float32), d_cand


def route_meta_switch(
    p_fh: np.ndarray,
    p_ts: np.ndarray,
    p_meta_fh: np.ndarray,
    p_meta_ts: np.ndarray,
    meta_thr: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Regime-aware Supervisor Selector:
      Picks whichever primary (`FH` or `TS`) has higher predicted win probability,
      ONLY if max(p_meta_fh, p_meta_ts) >= meta_thr; else outputs WAIT (0).
    Returns:
      sig (int8: +1, -1, 0), src (int8: 0=WAIT, 1=FH, 2=TS).
    """
    d_fh = np.where(p_fh >= 0.5, 1, -1).astype(np.int8)
    d_ts = np.where(p_ts >= 0.5, 1, -1).astype(np.int8)
    best_p = np.maximum(p_meta_fh, p_meta_ts)
    use_ts = p_meta_ts > p_meta_fh
    act = best_p >= float(meta_thr)
    sig = np.zeros(len(p_fh), dtype=np.int8)
    src = np.zeros(len(p_fh), dtype=np.int8)
    sig[act & (~use_ts)] = d_fh[act & (~use_ts)]
    src[act & (~use_ts)] = 1
    sig[act & use_ts] = d_ts[act & use_ts]
    src[act & use_ts] = 2
    return sig, src


def eval_signals(
    sig: np.ndarray,
    fut_ret: np.ndarray,
    valid: np.ndarray,
    past5: np.ndarray,
    src: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    ok = valid & np.isfinite(fut_ret)
    act = ok & (sig != 0)
    n_tot = int(ok.sum())
    n_act = int(act.sum())
    if n_act == 0:
        return {
            "n_tot": n_tot,
            "n_act": 0,
            "active_pct": 0.0,
            "hit_pct": 50.0,
            "avg_ret_pts": 0.0,
            "net_spread_pts": -SPREAD_PTS,
            "with_trend_pct": 0.0,
            "with_trend_hit_pct": None,
            "ctr_trend_hit_pct": None,
            "ts_share_pct": 0.0,
        }
    sd = sig[act].astype(np.float64)
    fr = fut_ret[act].astype(np.float64)
    hit = float(np.mean((sd * fr) > 0.0) * 100.0)
    avg_ret = float(np.mean(sd * fr))
    p5 = past5[act].astype(np.float64)
    wm = (sd * p5) > 0.0
    cm = (sd * p5) < 0.0
    ts_share = float(np.mean(src[act] == 2) * 100.0) if src is not None else 0.0
    return {
        "n_tot": n_tot,
        "n_act": n_act,
        "active_pct": round(100.0 * n_act / max(1, n_tot), 1),
        "hit_pct": round(hit, 2),
        "avg_ret_pts": round(avg_ret, 2),
        "net_spread_pts": round(avg_ret - SPREAD_PTS, 2),
        "with_trend_pct": round(float(wm.mean() * 100.0), 1),
        "with_trend_hit_pct": round(float(np.mean((sd[wm] * fr[wm]) > 0.0) * 100.0), 2) if wm.any() else None,
        "ctr_trend_hit_pct": round(float(np.mean((sd[cm] * fr[cm]) > 0.0) * 100.0), 2) if cm.any() else None,
        "ts_share_pct": round(ts_share, 1),
    }


def _fit_bin_lgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: Optional[np.ndarray] = None,
    y_va: Optional[np.ndarray] = None,
    w_tr: Optional[np.ndarray] = None,
    n_est: int = 250,
    lr: float = 0.05,
    leaves: int = 31,
    min_child: int = 200,
    seed: int = 42,
) -> lgb.LGBMClassifier:
    clf = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=n_est,
        learning_rate=lr,
        num_leaves=leaves,
        min_child_samples=min_child,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )
    if X_va is not None and y_va is not None and len(y_va) > 200:
        clf.fit(
            X_tr, y_tr,
            sample_weight=w_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(25, verbose=False)],
        )
    else:
        clf.fit(X_tr, y_tr, sample_weight=w_tr)
    return clf


def _align_tcn_oos_to_m1(m1_ts: np.ndarray, m1_c: np.ndarray, df_tcn: pd.DataFrame) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    """Map academy01_oos_preds.parquet rows strictly onto exact closing m1_ts = close_ts - 60."""
    target_m1_ts = df_tcn["close_ts"].to_numpy(dtype=np.int64) - 60
    pos = np.searchsorted(m1_ts, target_m1_ts, side="left")
    in_b = pos < len(m1_ts)
    exact = np.zeros(len(target_m1_ts), dtype=bool)
    exact[in_b] = m1_ts[pos[in_b]] == target_m1_ts[in_b]
    # Also verify exact close price match!
    px_diff = np.abs(m1_c[pos[exact]] - df_tcn["close"].to_numpy(dtype=np.float64)[exact])
    max_diff = float(np.max(px_diff)) if len(px_diff) else 999.0
    print(f"TCN OOS alignment: {int(exact.sum()):,}/{len(df_tcn):,} exact matches | max_px_diff={max_diff:.6f}")
    assert max_diff < 0.05, f"TCN OOS price alignment mismatch: {max_diff}"

    idx_ok = pos[exact]
    tcn_map: Dict[int, np.ndarray] = {}
    for h in HORIZONS:
        arr = np.full(len(m1_ts), np.nan, dtype=np.float32)
        arr[idx_ok] = df_tcn[f"tcn_p_{h}m"].to_numpy(dtype=np.float32)[exact]
        tcn_map[h] = arr
    return exact, tcn_map


def _run_frozen_tcn_on_live_b(
    b_ts: np.ndarray,
    b_o: np.ndarray,
    b_h: np.ndarray,
    b_l: np.ndarray,
    b_c: np.ndarray,
    eval_idxs: np.ndarray,
    device: torch.device,
) -> Dict[int, np.ndarray]:
    """Run frozen academy01_tcn_pre_nov2026.pt causally on BLIND_B 5m bars aligned to eval_idxs."""
    from wingman_academy.data_5m_1m import filter_hmm_7col as f_hmm
    from btc_v8_rl.hmm_v2 import CausalForwardHMMv2

    pack = torch.load(MODELS_DIR / "academy01_tcn_pre_nov2026.pt", map_location="cpu", weights_only=False)
    hmm = CausalForwardHMMv2.from_payload(pack["hmm_payload"])
    model = build_tcn_model(pack.get("variant", "v3"), int(pack["n_inputs"]), 6, 2).to(device)
    model.load_state_dict(pack["state_dict"])
    model.eval()

    df5 = _resample_m1_to_5m(b_ts, b_o, b_h, b_l, b_c)
    fp5 = build_price_features_causal(df5)
    hm5 = f_hmm(hmm, fp5)
    pcols = pack["price_cols"]
    if len(pcols) > 27:
        ex5 = build_extra_v3_features(df5, fp5)
        Xp = np.column_stack([pd.concat([fp5, ex5], axis=1)[pcols].to_numpy(dtype=np.float64), hm5[:, :4]])
    else:
        Xp = np.column_stack([fp5[pcols].to_numpy(dtype=np.float64), hm5[:, :4]])
    Xp_sc = np.clip(pack["scaler"].transform(np.nan_to_num(Xp, nan=0.0, posinf=10.0, neginf=-10.0)), -5.0, 5.0).astype(np.float32)

    close5_ts = df5["ts"].to_numpy(dtype=np.int64) + 240
    # Compute TCN predictions for all valid 5m bars >= SEQ_LEN
    n5 = len(Xp_sc)
    p5_all = np.full((n5, 6), np.nan, dtype=np.float32)
    if n5 >= SEQ_LEN:
        starts = np.arange(0, n5 - SEQ_LEN + 1, dtype=np.int64)
        offs = np.arange(SEQ_LEN, dtype=np.int64)[None, :]
        with torch.no_grad():
            for s0 in range(0, len(starts), 256):
                sl = starts[s0 : s0 + 256]
                bx = torch.from_numpy(Xp_sc[sl[:, None] + offs]).transpose(1, 2).contiguous().to(device)
                dl, _ = model(bx)
                p5_all[sl + SEQ_LEN - 1] = torch.sigmoid(dl).detach().cpu().numpy()

    # Map each eval 1m bar strictly to latest COMPLETED 5m bar (close5_ts <= b_ts)
    m_ts = b_ts[eval_idxs]
    pos5 = np.searchsorted(close5_ts, m_ts, side="right") - 1
    out: Dict[int, np.ndarray] = {}
    # TCN v3 horizon indices: (1, 2, 3, 5, 7, 10) -> pick (0, 1, 2, 3, 5)
    h_idx_map = {1: 0, 2: 1, 3: 2, 5: 3, 10: 5}
    for h, hi in h_idx_map.items():
        arr = np.full(len(eval_idxs), 0.5, dtype=np.float32)
        ok = pos5 >= SEQ_LEN - 1
        vals = p5_all[pos5[ok], hi]
        arr[ok] = np.nan_to_num(vals, nan=0.5)
        out[h] = arr
    return out


def _pick_thr_for_coverage(scores_val: np.ndarray, target_cov: float = 0.25, is_edge: bool = False) -> float:
    s = np.abs(scores_val - 0.5) if is_edge else scores_val
    s = s[np.isfinite(s)]
    if len(s) == 0:
        return 0.5
    return float(np.quantile(s, max(0.0, min(0.95, 1.0 - target_cov))))


def main() -> int:
    t0 = time.perf_counter()
    print("=== TICKET LAB-N: PURE LIGHTGBM (TREND-SCAN + FH + META-SUPERVISOR) & TCN AUDIT ===")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1. Load 4.8-yr master 1m corpus & features
    m1_ts, m1_o, m1_h, m1_l, m1_c = load_m1_arrays()
    X_base, atr1 = build_causal_1m_features(m1_ts, m1_o, m1_h, m1_l, m1_c)
    H_hmm, hmm_model = attach_causal_hmm_to_1m(m1_ts, m1_o, m1_h, m1_l, m1_c, hmm_model=None, fit_end_ts=FIT_END_TS)
    X_full = np.column_stack([X_base, H_hmm]).astype(np.float32)

    h_arr = np.asarray(HORIZONS, dtype=np.int64)
    valid_h, fut_ret, y_m0, _, _, _ = build_horizon_targets_nb(m1_ts, m1_h, m1_l, m1_c, atr1, h_arr)
    past5 = np.zeros(len(m1_c), dtype=np.float64)
    past5[5:] = m1_c[5:] - m1_c[:-5]

    print("Computing Trend-Scanning labels (TS_SHORT 2..6m, TS_MED 4..15m)...")
    v_tss, y_tss, w_tss = compute_trend_scanning_labels_nb(m1_ts, m1_c, min_L=2, max_L=6, step=1)
    v_tsm, y_tsm, w_tsm = compute_trend_scanning_labels_nb(m1_ts, m1_c, min_L=4, max_L=15, step=2)

    # Align frozen TCN v3 OOS predictions strictly onto master 1m bars
    df_tcn_oos = pd.read_parquet(MODELS_DIR / "academy01_oos_preds.parquet")
    _, tcn_master_map = _align_tcn_oos_to_m1(m1_ts, m1_c, df_tcn_oos)

    # Stride-5 aligned to 5m bar closes where TCN OOS exists (every 5th minute)
    all_idx = np.arange(300, len(m1_ts) - 20, 5, dtype=np.int64)
    ts_sel = m1_ts[all_idx]
    f1_fit = all_idx[ts_sel < F1_FIT_END_TS]
    f1_oof = all_idx[(ts_sel >= F1_OOF_START_TS) & (ts_sel < F1_OOF_END_TS)]
    f2_fit = all_idx[ts_sel < F1_OOF_END_TS]
    f2_oof = all_idx[(ts_sel >= F2_OOF_START_TS) & (ts_sel < F2_OOF_END_TS)]
    fit_all = all_idx[ts_sel < FIT_END_TS]
    val_idx = all_idx[(ts_sel >= VAL_START_TS) & (ts_sel < VAL_END_TS)]
    blind_a_idx = all_idx[ts_sel >= BLIND_A_START_TS]
    meta_oof_idx = np.concatenate([f1_oof, f2_oof])
    print(f"Splits: F1_FIT={len(f1_fit):,}->OOF={len(f1_oof):,} | F2_FIT={len(f2_fit):,}->OOF={len(f2_oof):,} | VAL={len(val_idx):,} | BLIND_A={len(blind_a_idx):,}")

    # 2. Load BLIND_B (live Dec 23-30 2026 history_init.csv, $48k)
    bm1 = _load_history_init_m1(HISTORY_INIT_CSV, max_bars=12000)
    b_ts = bm1["ts"].to_numpy(dtype=np.int64)
    b_o = bm1["open"].to_numpy(dtype=np.float64)
    b_h = bm1["high"].to_numpy(dtype=np.float64)
    b_l = bm1["low"].to_numpy(dtype=np.float64)
    b_c = bm1["close"].to_numpy(dtype=np.float64)
    Xb_base, b_atr1 = build_causal_1m_features(b_ts, b_o, b_h, b_l, b_c)
    Hb_hmm, _ = attach_causal_hmm_to_1m(b_ts, b_o, b_h, b_l, b_c, hmm_model=hmm_model)
    Xb_full = np.column_stack([Xb_base, Hb_hmm]).astype(np.float32)
    b_valid, b_fut_ret, _, _, _, _ = build_horizon_targets_nb(b_ts, b_h, b_l, b_c, b_atr1, h_arr)
    b_past5 = np.zeros(len(b_c), dtype=np.float64)
    b_past5[5:] = b_c[5:] - b_c[:-5]
    blind_b_idx = np.arange(300, len(b_ts) - 12, 1, dtype=np.int64)

    t_2000 = int(time.mktime(time.strptime("2026-12-29 20:00:00", "%Y-%m-%d %H:%M:%S")))
    t_2100 = int(time.mktime(time.strptime("2026-12-29 21:00:00", "%Y-%m-%d %H:%M:%S")))
    t_0030 = int(time.mktime(time.strptime("2026-12-30 00:30:00", "%Y-%m-%d %H:%M:%S")))
    t_0145 = int(time.mktime(time.strptime("2026-12-30 01:45:00", "%Y-%m-%d %H:%M:%S")))
    n20_idx = np.flatnonzero((b_ts >= t_2000) & (b_ts <= t_2100) & (np.arange(len(b_ts)) >= 300))
    n00_idx = np.flatnonzero((b_ts >= t_0030) & (b_ts <= t_0145) & (np.arange(len(b_ts)) >= 300))

    print("Running frozen TCN v3 on BLIND_B (live $48k)...")
    tcn_b_map = _run_frozen_tcn_on_live_b(b_ts, b_o, b_h, b_l, b_c, blind_b_idx, device)
    # Index sub-slices for N20_21 & N00_01 inside blind_b_idx
    pos_b_map = {int(v): k for k, v in enumerate(blind_b_idx)}
    n20_bpos = np.array([pos_b_map[int(v)] for v in n20_idx if int(v) in pos_b_map], dtype=np.int64)
    n00_bpos = np.array([pos_b_map[int(v)] for v in n00_idx if int(v) in pos_b_map], dtype=np.int64)
    n20_idx = blind_b_idx[n20_bpos]
    n00_idx = blind_b_idx[n00_bpos]

    # 3. Generate strictly out-of-sample 2024+2025 Primary Predictions for Meta-Supervisor
    print("\nGenerating strictly OOF (2024 + 2025) primary predictions for Meta-LightGBM...")
    oof_fh = np.zeros((len(meta_oof_idx), len(HORIZONS)), dtype=np.float32)
    oof_tss = np.zeros(len(meta_oof_idx), dtype=np.float32)
    oof_tsm = np.zeros(len(meta_oof_idx), dtype=np.float32)

    for fi, (tr_i, oo_i, sl_start) in enumerate([(f1_fit, f1_oof, 0), (f2_fit, f2_oof, len(f1_oof))]):
        sl = slice(sl_start, sl_start + len(oo_i))
        # TS_SHORT & TS_MED
        ms_tr = tr_i[v_tss[tr_i]]
        m_tss = _fit_bin_lgb(X_full[ms_tr], y_tss[ms_tr].astype(np.int32), w_tr=w_tss[ms_tr], n_est=180, seed=10 + fi)
        oof_tss[sl] = m_tss.predict_proba(X_full[oo_i])[:, 1]
        mm_tr = tr_i[v_tsm[tr_i]]
        m_tsm = _fit_bin_lgb(X_full[mm_tr], y_tsm[mm_tr].astype(np.int32), w_tr=w_tsm[mm_tr], n_est=180, seed=20 + fi)
        oof_tsm[sl] = m_tsm.predict_proba(X_full[oo_i])[:, 1]
        for j, h in enumerate(HORIZONS):
            mf = tr_i[valid_h[tr_i, j] & (y_m0[tr_i, j] > 0)]
            yf = (y_m0[mf, j] == 1).astype(np.int32)
            m_fh = _fit_bin_lgb(X_full[mf], yf, n_est=180, seed=30 + fi * 10 + j)
            oof_fh[sl, j] = m_fh.predict_proba(X_full[oo_i])[:, 1]
        print(f"  OOF Fold {fi+1}/2 complete ({len(oo_i):,} bars)")

    # 4. Train FINAL Primary Models on full 2022-2025 (early-stop on VAL)
    print("\nTraining FINAL Primary LightGBM models (FIT 2022-2025, early-stop VAL)...")
    final_fh_models: Dict[int, lgb.LGBMClassifier] = {}
    p_fh_val = np.zeros((len(val_idx), len(HORIZONS)), dtype=np.float32)
    p_fh_ba = np.zeros((len(blind_a_idx), len(HORIZONS)), dtype=np.float32)
    p_fh_bb = np.zeros((len(blind_b_idx), len(HORIZONS)), dtype=np.float32)

    for j, h in enumerate(HORIZONS):
        mf = fit_all[valid_h[fit_all, j] & (y_m0[fit_all, j] > 0)]
        mv = val_idx[valid_h[val_idx, j] & (y_m0[val_idx, j] > 0)]
        clf = _fit_bin_lgb(
            X_full[mf], (y_m0[mf, j] == 1).astype(np.int32),
            X_full[mv], (y_m0[mv, j] == 1).astype(np.int32),
            n_est=300, seed=100 + j,
        )
        final_fh_models[h] = clf
        p_fh_val[:, j] = clf.predict_proba(X_full[val_idx])[:, 1]
        p_fh_ba[:, j] = clf.predict_proba(X_full[blind_a_idx])[:, 1]
        p_fh_bb[:, j] = clf.predict_proba(Xb_full[blind_b_idx])[:, 1]

    ms_f = fit_all[v_tss[fit_all]]
    ms_v = val_idx[v_tss[val_idx]]
    final_tss = _fit_bin_lgb(X_full[ms_f], y_tss[ms_f].astype(np.int32), X_full[ms_v], y_tss[ms_v].astype(np.int32), w_tr=w_tss[ms_f], n_est=300, seed=201)
    p_tss_val = final_tss.predict_proba(X_full[val_idx])[:, 1].astype(np.float32)
    p_tss_ba = final_tss.predict_proba(X_full[blind_a_idx])[:, 1].astype(np.float32)
    p_tss_bb = final_tss.predict_proba(Xb_full[blind_b_idx])[:, 1].astype(np.float32)

    mm_f = fit_all[v_tsm[fit_all]]
    mm_v = val_idx[v_tsm[val_idx]]
    final_tsm = _fit_bin_lgb(X_full[mm_f], y_tsm[mm_f].astype(np.int32), X_full[mm_v], y_tsm[mm_v].astype(np.int32), w_tr=w_tsm[mm_f], n_est=300, seed=202)
    p_tsm_val = final_tsm.predict_proba(X_full[val_idx])[:, 1].astype(np.float32)
    p_tsm_ba = final_tsm.predict_proba(X_full[blind_a_idx])[:, 1].astype(np.float32)
    p_tsm_bb = final_tsm.predict_proba(Xb_full[blind_b_idx])[:, 1].astype(np.float32)

    # 5. Train META-LIGHTGBM SUPERVISORS strictly on 2024+2025 OOF predictions!
    print("\nTraining META-LIGHTGBM Supervisors strictly on 2024-2025 OOF predictions...")
    meta_fh_models: Dict[int, lgb.LGBMClassifier] = {}
    meta_ts_models: Dict[int, lgb.LGBMClassifier] = {}
    meta_fh_tcn_models: Dict[int, lgb.LGBMClassifier] = {}
    thrs: Dict[str, Any] = {}
    results_by_h: Dict[str, Any] = {}

    for j, h in enumerate(HORIZONS):
        use_med = h >= 5
        p_ts_oof = oof_tsm if use_med else oof_tss
        p_ts_val = p_tsm_val if use_med else p_tss_val
        p_ts_ba = p_tsm_ba if use_med else p_tss_ba
        p_ts_bb = p_tsm_bb if use_med else p_tss_bb

        tcn_oof_h = tcn_master_map[h][meta_oof_idx]
        tcn_val_h = tcn_master_map[h][val_idx]
        tcn_ba_h = tcn_master_map[h][blind_a_idx]
        tcn_bb_h = tcn_b_map[h]

        # Build strictly OOF meta datasets
        m_oof_ok = valid_h[meta_oof_idx, j] & (y_m0[meta_oof_idx, j] > 0)
        y_true_oof = (y_m0[meta_oof_idx, j] == 1).astype(np.int32)
        m_val_ok = valid_h[val_idx, j] & (y_m0[val_idx, j] > 0)
        y_true_val = (y_m0[val_idx, j] == 1).astype(np.int32)

        # META_FH (Pure LightGBM, NO TCN)
        Xf_oof, df_oof = build_meta_features(X_full[meta_oof_idx], oof_fh, oof_tss, oof_tsm, oof_fh[:, j])
        Xf_val, df_val = build_meta_features(X_full[val_idx], p_fh_val, p_tss_val, p_tsm_val, p_fh_val[:, j])
        Xf_ba, _ = build_meta_features(X_full[blind_a_idx], p_fh_ba, p_tss_ba, p_tsm_ba, p_fh_ba[:, j])
        Xf_bb, _ = build_meta_features(Xb_full[blind_b_idx], p_fh_bb, p_tss_bb, p_tsm_bb, p_fh_bb[:, j])

        yf_oof_win = (((df_oof > 0) & (y_true_oof == 1)) | ((df_oof < 0) & (y_true_oof == 0))).astype(np.int32)
        yf_val_win = (((df_val > 0) & (y_true_val == 1)) | ((df_val < 0) & (y_true_val == 0))).astype(np.int32)
        clf_mfh = _fit_bin_lgb(Xf_oof[m_oof_ok], yf_oof_win[m_oof_ok], Xf_val[m_val_ok], yf_val_win[m_val_ok], n_est=220, lr=0.03, leaves=15, min_child=400, seed=300 + j)
        meta_fh_models[h] = clf_mfh
        pm_fh_val = clf_mfh.predict_proba(Xf_val)[:, 1]
        pm_fh_ba = clf_mfh.predict_proba(Xf_ba)[:, 1]
        pm_fh_bb = clf_mfh.predict_proba(Xf_bb)[:, 1]

        # META_TS (Pure LightGBM, NO TCN)
        Xt_oof, dt_oof = build_meta_features(X_full[meta_oof_idx], oof_fh, oof_tss, oof_tsm, p_ts_oof)
        Xt_val, dt_val = build_meta_features(X_full[val_idx], p_fh_val, p_tss_val, p_tsm_val, p_ts_val)
        Xt_ba, _ = build_meta_features(X_full[blind_a_idx], p_fh_ba, p_tss_ba, p_tsm_ba, p_ts_ba)
        Xt_bb, _ = build_meta_features(Xb_full[blind_b_idx], p_fh_bb, p_tss_bb, p_tsm_bb, p_ts_bb)

        yt_oof_win = (((dt_oof > 0) & (y_true_oof == 1)) | ((dt_oof < 0) & (y_true_oof == 0))).astype(np.int32)
        yt_val_win = (((dt_val > 0) & (y_true_val == 1)) | ((dt_val < 0) & (y_true_val == 0))).astype(np.int32)
        clf_mts = _fit_bin_lgb(Xt_oof[m_oof_ok], yt_oof_win[m_oof_ok], Xt_val[m_val_ok], yt_val_win[m_val_ok], n_est=220, lr=0.03, leaves=15, min_child=400, seed=400 + j)
        meta_ts_models[h] = clf_mts
        pm_ts_val = clf_mts.predict_proba(Xt_val)[:, 1]
        pm_ts_ba = clf_mts.predict_proba(Xt_ba)[:, 1]
        pm_ts_bb = clf_mts.predict_proba(Xt_bb)[:, 1]

        # META_FH + TCN_v3 Ablation (trained ONLY on rows where TCN OOS exists!)
        m_oof_t = m_oof_ok & np.isfinite(tcn_oof_h)
        m_val_t = m_val_ok & np.isfinite(tcn_val_h)
        Xft_oof, _ = build_meta_features(X_full[meta_oof_idx], oof_fh, oof_tss, oof_tsm, oof_fh[:, j], p_tcn_h=tcn_oof_h)
        Xft_val, _ = build_meta_features(X_full[val_idx], p_fh_val, p_tss_val, p_tsm_val, p_fh_val[:, j], p_tcn_h=tcn_val_h)
        Xft_ba, _ = build_meta_features(X_full[blind_a_idx], p_fh_ba, p_tss_ba, p_tsm_ba, p_fh_ba[:, j], p_tcn_h=tcn_ba_h)
        Xft_bb, _ = build_meta_features(Xb_full[blind_b_idx], p_fh_bb, p_tss_bb, p_tsm_bb, p_fh_bb[:, j], p_tcn_h=tcn_bb_h)
        clf_mft = _fit_bin_lgb(Xft_oof[m_oof_t], yf_oof_win[m_oof_t], Xft_val[m_val_t], yf_val_win[m_val_t], n_est=220, lr=0.03, leaves=15, min_child=400, seed=500 + j)
        meta_fh_tcn_models[h] = clf_mft
        pm_ft_val = clf_mft.predict_proba(Xft_val)[:, 1]
        pm_ft_ba = clf_mft.predict_proba(Xft_ba)[:, 1]
        pm_ft_bb = clf_mft.predict_proba(Xft_bb)[:, 1]

        # Select thresholds STRICTLY on VAL targeting ~25% coverage
        thr_tcn = _pick_thr_for_coverage(tcn_val_h, 0.25, is_edge=True)
        thr_ts = _pick_thr_for_coverage(p_ts_val, 0.25, is_edge=True)
        thr_fh = _pick_thr_for_coverage(p_fh_val[:, j], 0.25, is_edge=True)
        thr_mfh = _pick_thr_for_coverage(pm_fh_val, 0.25, is_edge=False)
        thr_mft = _pick_thr_for_coverage(pm_ft_val, 0.25, is_edge=False)
        thr_sw = _pick_thr_for_coverage(np.maximum(pm_fh_val, pm_ts_val), 0.25, is_edge=False)
        thrs[f"+{h}m"] = {
            "tcn": round(thr_tcn, 4), "ts": round(thr_ts, 4), "fh": round(thr_fh, 4),
            "meta_fh": round(thr_mfh, 4), "meta_fh_tcn": round(thr_mft, 4), "meta_switch": round(thr_sw, 4),
        }

        def _dir_edge(p: np.ndarray, thr: float) -> np.ndarray:
            return np.where(p >= 0.5 + thr, 1, np.where(p <= 0.5 - thr, -1, 0)).astype(np.int8)

        def _dir_meta(p_prim: np.ndarray, p_meta: np.ndarray, thr: float) -> np.ndarray:
            return np.where(p_meta >= thr, np.where(p_prim >= 0.5, 1, -1), 0).astype(np.int8)

        h_out: Dict[str, Any] = {}
        for split_lbl, fr, vl, p5, ptcn, pts, pfh, pmfh, pmts, pmft in [
            ("BLIND_A", fut_ret[blind_a_idx, j], valid_h[blind_a_idx, j] & np.isfinite(tcn_ba_h), past5[blind_a_idx],
             tcn_ba_h, p_ts_ba, p_fh_ba[:, j], pm_fh_ba, pm_ts_ba, pm_ft_ba),
            ("BLIND_B", b_fut_ret[blind_b_idx, j], b_valid[blind_b_idx, j], b_past5[blind_b_idx],
             tcn_bb_h, p_ts_bb, p_fh_bb[:, j], pm_fh_bb, pm_ts_bb, pm_ft_bb),
            ("N20_21", b_fut_ret[n20_idx, j], b_valid[n20_idx, j], b_past5[n20_idx],
             tcn_bb_h[n20_bpos], p_ts_bb[n20_bpos], p_fh_bb[n20_bpos, j], pm_fh_bb[n20_bpos], pm_ts_bb[n20_bpos], pm_ft_bb[n20_bpos]),
            ("N00_01", b_fut_ret[n00_idx, j], b_valid[n00_idx, j], b_past5[n00_idx],
             tcn_bb_h[n00_bpos], p_ts_bb[n00_bpos], p_fh_bb[n00_bpos, j], pm_fh_bb[n00_bpos], pm_ts_bb[n00_bpos], pm_ft_bb[n00_bpos]),
        ]:
            sw_sig, sw_src = route_meta_switch(pfh, pts, pmfh, pmts, thr_sw)
            h_out[split_lbl] = {
                "OLD_TCN_v3": eval_signals(_dir_edge(ptcn, thr_tcn), fr, vl, p5),
                "TS_LGB": eval_signals(_dir_edge(pts, thr_ts), fr, vl, p5),
                "FH_LGB": eval_signals(_dir_edge(pfh, thr_fh), fr, vl, p5),
                "FH_PLUS_META": eval_signals(_dir_meta(pfh, pmfh, thr_mfh), fr, vl, p5),
                "META_SWITCH": eval_signals(sw_sig, fr, vl, p5, src=sw_src),
                "FH_META_TCN": eval_signals(_dir_meta(pfh, pmft, thr_mft), fr, vl, p5),
            }
        results_by_h[f"+{h}m"] = h_out
        print(f"\n--- +{h}m (VAL-calibrated ~25% active) ---")
        for mdl in ("OLD_TCN_v3", "TS_LGB", "FH_LGB", "FH_PLUS_META", "META_SWITCH", "FH_META_TCN"):
            a = h_out["BLIND_A"][mdl]
            b = h_out["BLIND_B"][mdl]
            n20 = h_out["N20_21"][mdl]
            n00 = h_out["N00_01"][mdl]
            ts_tag = f" TS:{b['ts_share_pct']:.0f}%" if mdl == "META_SWITCH" else ""
            print(
                f"  {mdl:13s} | A: {a['hit_pct']:5.2f}% ({a['avg_ret_pts']:+5.2f}pt, {a['active_pct']:4.1f}%) "
                f"| B: {b['hit_pct']:5.2f}% ({b['avg_ret_pts']:+5.2f}pt, {b['active_pct']:4.1f}%, WT={b['with_trend_pct']:4.1f}%){ts_tag} "
                f"| N20={n20['hit_pct']:4.1f}% N00={n00['hit_pct']:4.1f}%"
            )

    # 6. Aggregate Verdict (TCN Keep-or-Drop Audit)
    mdls = ("OLD_TCN_v3", "TS_LGB", "FH_LGB", "FH_PLUS_META", "META_SWITCH", "FH_META_TCN")
    summary_table = []
    for mdl in mdls:
        a_all = [results_by_h[f"+{h}m"]["BLIND_A"][mdl]["hit_pct"] for h in HORIZONS]
        b_all = [results_by_h[f"+{h}m"]["BLIND_B"][mdl]["hit_pct"] for h in HORIZONS]
        a_12 = [results_by_h[f"+{h}m"]["BLIND_A"][mdl]["hit_pct"] for h in (1, 2)]
        b_12 = [results_by_h[f"+{h}m"]["BLIND_B"][mdl]["hit_pct"] for h in (1, 2)]
        ar_all = [results_by_h[f"+{h}m"]["BLIND_A"][mdl]["avg_ret_pts"] for h in HORIZONS]
        br_all = [results_by_h[f"+{h}m"]["BLIND_B"][mdl]["avg_ret_pts"] for h in HORIZONS]
        wt_b = [results_by_h[f"+{h}m"]["BLIND_B"][mdl]["with_trend_pct"] for h in HORIZONS]
        summary_table.append({
            "model": mdl,
            "A_avg5_hit": round(float(np.mean(a_all)), 2),
            "B_avg5_hit": round(float(np.mean(b_all)), 2),
            "AB_avg5_hit": round(0.5 * (float(np.mean(a_all)) + float(np.mean(b_all))), 2),
            "A_12_hit": round(float(np.mean(a_12)), 2),
            "B_12_hit": round(float(np.mean(b_12)), 2),
            "A_avg5_ret_pt": round(float(np.mean(ar_all)), 2),
            "B_avg5_ret_pt": round(float(np.mean(br_all)), 2),
            "B_10m_ret_pt": results_by_h["+10m"]["BLIND_B"][mdl]["avg_ret_pts"],
            "B_wt_pct": round(float(np.mean(wt_b)), 1),
        })

    print("\n=== LAB-N SUMMARY LEADERBOARD (ALL 5 HORIZONS AVG) ===")
    for r in sorted(summary_table, key=lambda x: x["AB_avg5_hit"], reverse=True):
        print(
            f"  {r['model']:13s} | A={r['A_avg5_hit']:5.2f}% ({r['A_avg5_ret_pt']:+5.2f}pt) "
            f"| B={r['B_avg5_hit']:5.2f}% ({r['B_avg5_ret_pt']:+5.2f}pt) | AB={r['AB_avg5_hit']:5.2f}% "
            f"| +1/+2={r['A_12_hit']:4.1f}/{r['B_12_hit']:4.1f}% | +10mB={r['B_10m_ret_pt']:+5.2f}pt | WT={r['B_wt_pct']:4.1f}%"
        )

    s_map = {r["model"]: r for r in summary_table}
    pure_beats_tcn = bool(
        max(s_map["FH_PLUS_META"]["AB_avg5_hit"], s_map["META_SWITCH"]["AB_avg5_hit"]) > s_map["OLD_TCN_v3"]["AB_avg5_hit"]
    )
    tcn_helps_meta = round(s_map["FH_META_TCN"]["AB_avg5_hit"] - s_map["FH_PLUS_META"]["AB_avg5_hit"], 3)
    meta_lift_over_fh = round(s_map["FH_PLUS_META"]["AB_avg5_hit"] - s_map["FH_LGB"]["AB_avg5_hit"], 3)
    switch_lift_over_fh = round(s_map["META_SWITCH"]["AB_avg5_hit"] - s_map["FH_LGB"]["AB_avg5_hit"], 3)

    if tcn_helps_meta <= 0.15 and pure_beats_tcn:
        tcn_verdict = "DROP_TCN"
    elif tcn_helps_meta > 0.30:
        tcn_verdict = "KEEP_TCN_IN_META"
    else:
        tcn_verdict = "MARGINAL_TCN_OPTIONAL"

    # Freeze pure LightGBM + Meta bundle under gitignored models/ if it beats OLD_TCN_v3
    frozen_path = ""
    if pure_beats_tcn:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        with open(FROZEN_BUNDLE, "wb") as f:
            pickle.dump({
                "name": "lab_n_lgbm_meta_pre_nov2026",
                "fh_models": final_fh_models,
                "ts_short": final_tss,
                "ts_med": final_tsm,
                "meta_fh": meta_fh_models,
                "meta_ts": meta_ts_models,
                "hmm_payload": hmm_model.to_payload(),
                "feat_names": list(ALL_FEAT_NAMES),
                "meta_regime_cols": list(META_REGIME_COLS),
                "horizons": list(HORIZONS),
                "thrs": thrs,
            }, f)
        frozen_path = str(FROZEN_BUNDLE)

    report = {
        "tcn_verdict": tcn_verdict,
        "pure_lgbm_beats_old_tcn": pure_beats_tcn,
        "tcn_meta_delta_pp": tcn_helps_meta,
        "meta_lift_over_fh_pp": meta_lift_over_fh,
        "switch_lift_over_fh_pp": switch_lift_over_fh,
        "frozen_bundle": frozen_path,
        "thrs": thrs,
        "summary_table": summary_table,
        "results_by_horizon": results_by_h,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# LAB-N: Pure LightGBM (Trend-Scanning + FH + Meta-Supervisor) & TCN v3 Audit",
        "",
        f"- **TCN v3 Verdict:** `{tcn_verdict}` (delta when adding TCN to Meta: `{tcn_helps_meta:+.3f} pp`)",
        f"- **Pure LightGBM beats OLD TCN v3:** `{pure_beats_tcn}` | **Meta lift vs FH_LGB:** `{meta_lift_over_fh:+.3f} pp` | **Switch lift vs FH_LGB:** `{switch_lift_over_fh:+.3f} pp`",
        f"- **Frozen pure LightGBM+Meta bundle:** `{frozen_path}` (NOT wired live)",
        "",
        "## Summary Leaderboard (5-Horizon Average, Blind A = 2026 Jul–Oct, Blind B = Dec 23–30 $48k)",
        "| Model | A Hit | B Hit | AB Avg | +1/+2m A/B | A Ret | B Ret | +10m B Ret | WT% (B) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(summary_table, key=lambda x: x["AB_avg5_hit"], reverse=True):
        md.append(
            f"| {r['model']} | {r['A_avg5_hit']:.2f}% | {r['B_avg5_hit']:.2f}% | {r['AB_avg5_hit']:.2f}% | "
            f"{r['A_12_hit']:.1f}/{r['B_12_hit']:.1f}% | {r['A_avg5_ret_pt']:+.2f}pt | {r['B_avg5_ret_pt']:+.2f}pt | "
            f"{r['B_10m_ret_pt']:+.2f}pt | {r['B_wt_pct']:.1f}% |"
        )
    REPORT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nVERDICT: {tcn_verdict} (tcn_delta={tcn_helps_meta:+.3f}pp, meta_lift={meta_lift_over_fh:+.3f}pp, switch_lift={switch_lift_over_fh:+.3f}pp)")
    print(f"Saved {REPORT_JSON} ({report['elapsed_sec']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
