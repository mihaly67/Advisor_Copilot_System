"""
audit_hmm_v2.py — 5-Gate Suitability Audit for Isolated Causal Forward HMM v2.

Trains 4 candidates EXCLUSIVELY on the 8 Binance TRAIN_DAYS:
  - A_15s_K3 (`vol_tremor`, bar_sec=15, K=3: calm / active / shock)
  - A_60s_K3 (`vol_tremor`, bar_sec=60, K=3: calm / active / shock)
  - B_15s_K4 (`dir_shock`,  bar_sec=15, K=4: calm / drift_up / drift_down / shock)
  - B_60s_K4 (`dir_shock`,  bar_sec=60, K=4: calm / drift_up / drift_down / shock)

Evaluates blindly on 4 splits (using ONLY 1s `close`/mid for 100% BIN <-> L2 parity):
  - TRAIN_BIN     (8 days: 2026-12-01..04, 06..08, 13)
  - HOLDOUT_BIN   (6 days: 2026-12-05, 09..12, 14)
  - LIVE_L2_HIST  (2026-12-15..19, split on gap > 60s)
  - LIVE_L2_FRESH (2026-12-27..28, ~7.4h untouched fresh data, split on gap > 60s)

Outputs models + full JSON report to `/data/LGBM_copilot/models/v8_rl/hmm_v2/`.
"""
from __future__ import annotations

import datetime
import json
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_fa_lgbm_mcts_chain.btc_eval_deep_l2_commander_ab import load_merged_1s_stream_rows
from btc_v8_rl import HOLDOUT_DAYS, TRAIN_DAYS
from btc_v8_rl.hmm_v2 import (
    MODE_SPECS,
    CausalForwardHMMv2,
    build_uniform_bars_and_features,
    fit_hmm_v2,
    split_bars_on_gaps,
)
from tick_hmm_guard import TickHMMGuard

BINANCE_DIR = "/data/LGBM_copilot/data/binance_btc_1s_202612"
OUT_DIR = "/data/LGBM_copilot/models/v8_rl/hmm_v2"
TICK_CACHE_PATH = os.path.join(OUT_DIR, "tick_guard_cache.npz")

CONFIGS_V2: Tuple[Tuple[str, str, int], ...] = (
    ("A_15s_K3", "vol_tremor", 15),
    ("A_60s_K3", "vol_tremor", 60),
    ("B_15s_K4", "dir_shock", 15),
    ("B_60s_K4", "dir_shock", 60),
)
CONFIGS_V21: Tuple[Tuple[str, str, int], ...] = (
    ("V21_15s_K2", "vol_only_k2", 15),
    ("V21_15s_K3", "vol_only_k3", 15),
    ("V21_60s_K2", "vol_only_k2", 60),
    ("V21_60s_K3", "vol_only_k3", 60),
)

_TICK_STATE_SCORE = {
    "QUIET": 0.0,
    "MICRO_TREMOR": 1.0,
    "IMPULSE_BURST": 2.0,
    "PINGPONG_SWEEP": 3.0,
    "SPREAD_JUMP": 3.0,
    "FROZEN_ILLIQUID": 0.0,
}


# ---------------------------------------------------------------------------
# Raw 1s Stream Loading & Gap-Safe Splitting
# ---------------------------------------------------------------------------
def _load_binance_days_raw(days: Sequence[str]) -> List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    out = []
    for day in days:
        p = os.path.join(BINANCE_DIR, f"BTCUSDT_1s_{day}.npz")
        d = np.load(p)
        ts = d["ts"].astype(np.float64)
        cl = d["close"].astype(np.float64)
        bid = cl - 2.5
        ask = cl + 2.5
        out.append((day, ts, cl, bid, ask))
    return out


def _load_live_l2_splits_raw() -> Tuple[List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]], List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    rows = load_merged_1s_stream_rows()
    ts = np.array([float(r["ts"]) for r in rows], dtype=np.float64)
    mid = np.array([float(r.get("ic_mid", 0.0) or 0.0) for r in rows], dtype=np.float64)
    bid = np.array([float(r.get("ic_bid", m - 2.5) or (m - 2.5)) for r, m in zip(rows, mid)], dtype=np.float64)
    ask = np.array([float(r.get("ic_ask", m + 2.5) or (m + 2.5)) for r, m in zip(rows, mid)], dtype=np.float64)
    ok = (mid > 0.0) & np.isfinite(ts) & np.isfinite(mid)
    ts, mid, bid, ask = ts[ok], mid[ok], bid[ok], ask[ok]

    # Sort & deduplicate timestamps strictly
    ord_i = np.argsort(ts, kind="mergesort")
    ts, mid, bid, ask = ts[ord_i], mid[ord_i], bid[ord_i], ask[ord_i]
    keep = np.concatenate(([True], np.diff(ts) > 0.0))
    ts, mid, bid, ask = ts[keep], mid[keep], bid[keep], ask[keep]

    t_hist_0 = datetime.datetime(2026, 12, 15, 0, 0, tzinfo=datetime.timezone.utc).timestamp()
    t_hist_1 = datetime.datetime(2026, 12, 20, 0, 0, tzinfo=datetime.timezone.utc).timestamp()
    t_fresh_0 = datetime.datetime(2026, 12, 27, 0, 0, tzinfo=datetime.timezone.utc).timestamp()

    def _slice_and_split(prefix: str, lo: float, hi: float):
        m = (ts >= lo) & (ts < hi)
        if not np.any(m):
            return []
        t_s, c_s, b_s, a_s = ts[m], mid[m], bid[m], ask[m]
        cuts = np.flatnonzero(np.diff(t_s) > 60.0) + 1
        bounds = [0] + cuts.tolist() + [len(t_s)]
        segs = []
        for i in range(len(bounds) - 1):
            i0, i1 = bounds[i], bounds[i + 1]
            if (i1 - i0) >= 900:  # >= 15 min contiguous chunk
                segs.append((f"{prefix}_s{i}", t_s[i0:i1], c_s[i0:i1], b_s[i0:i1], a_s[i0:i1]))
        return segs

    hist_segs = _slice_and_split("l2hist", t_hist_0, t_hist_1)
    fresh_segs = _slice_and_split("l2fresh", t_fresh_0, 1e18)
    return hist_segs, fresh_segs


def _compute_tick_guard_1s(
    ts: np.ndarray,
    bid: np.ndarray,
    ask: np.ndarray,
) -> np.ndarray:
    """Run TickHMMGuard strictly causally over the 1s stream and return full 1s score array."""
    g = TickHMMGuard(symbol="BTCUSD", cluster_size=12, max_cluster_sec=8.0)
    n = len(ts)
    scores_1s = np.zeros(n, dtype=np.float32)
    for k in range(n):
        st = g.on_tick(float(bid[k]), float(ask[k]), float(ts[k]))
        base = _TICK_STATE_SCORE.get(st, 0.0)
        tk = float(ts[k])
        if tk < g.freeze_until:
            base = max(base, 2.5)
        elif tk < g.burst_until:
            base = max(base, 1.5)
        scores_1s[k] = base
    return scores_1s


def _compute_1s_forward_stats(
    close: np.ndarray,
    last_idx: np.ndarray,
    bar_sec: int,
) -> Dict[str, np.ndarray]:
    """
    Compute strictly future 1s close-only range & return arrays aligned to each bar close.
    Also computes causal trailing 30-min baseline 60s range for scale-free tail event AUC.
    """
    n = len(close)
    m = len(last_idx)
    f_rng30 = np.full(m, np.nan, dtype=np.float64)
    f_rng60 = np.full(m, np.nan, dtype=np.float64)
    f_rng120 = np.full(m, np.nan, dtype=np.float64)
    f_ret60 = np.full(m, np.nan, dtype=np.float64)
    f_ret300 = np.full(m, np.nan, dtype=np.float64)

    # Vectorized past 60s range for causal baseline median
    p_rng60 = np.full(m, np.nan, dtype=np.float64)
    for j in range(m):
        k = int(last_idx[j])
        if k >= 60:
            slp = close[k - 59 : k + 1]
            p_rng60[j] = float(np.max(slp) - np.min(slp))
        if k + 30 < n:
            s30 = close[k + 1 : k + 31]
            f_rng30[j] = float(np.max(s30) - np.min(s30))
        if k + 60 < n:
            s60 = close[k + 1 : k + 61]
            f_rng60[j] = float(np.max(s60) - np.min(s60))
            f_ret60[j] = float(close[k + 60] - close[k])
        if k + 120 < n:
            s120 = close[k + 1 : k + 121]
            f_rng120[j] = float(np.max(s120) - np.min(s120))
        if k + 300 < n:
            f_ret300[j] = float(close[k + 300] - close[k])

    win_30m = max(15, 1800 // bar_sec)
    base_rng60 = (
        pd.Series(p_rng60)
        .rolling(win_30m, min_periods=max(5, win_30m // 4))
        .median()
        .shift(1)
        .to_numpy(dtype=np.float64)
    )
    return {
        "f_rng30": f_rng30,
        "f_rng60": f_rng60,
        "f_rng120": f_rng120,
        "f_ret60": f_ret60,
        "f_ret300": f_ret300,
        "base_rng60": base_rng60,
    }


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if np.sum(ok) < 20:
        return 0.0
    x = a[ok] - np.mean(a[ok])
    y = b[ok] - np.mean(b[ok])
    nx = float(np.linalg.norm(x))
    ny = float(np.linalg.norm(y))
    if nx < 1e-12 or ny < 1e-12:
        return 0.0
    return float((x @ y) / (nx * ny))


def _xcorr_lags(xs: Sequence[np.ndarray], ys: Sequence[np.ndarray], lags: Sequence[int]) -> Dict[str, float]:
    out = {}
    for lg in lags:
        al, bl = [], []
        for x, y in zip(xs, ys):
            if len(x) <= abs(lg) + 5:
                continue
            if lg > 0:
                al.append(x[:-lg])
                bl.append(y[lg:])
            elif lg < 0:
                al.append(x[-lg:])
                bl.append(y[:lg])
            else:
                al.append(x)
                bl.append(y)
        if not al:
            out[f"{lg:+d}"] = 0.0
        else:
            out[f"{lg:+d}"] = round(_safe_corr(np.concatenate(al), np.concatenate(bl)), 4)
    return out


# ---------------------------------------------------------------------------
# Gate 1: Causality Proof (±$5000 Future Price Corruption)
# ---------------------------------------------------------------------------
def run_gate1_causality(model: CausalForwardHMMv2, sample_raw: Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> Dict[str, Any]:
    _, ts, cl, _, _ = sample_raw
    n = min(len(ts), 14400)  # 4 hours of 1s ticks
    ts_s = ts[:n].copy()
    cl_orig = cl[:n].copy()
    t_cut = ts_s[n // 2]

    b0 = build_uniform_bars_and_features(ts_s, cl_orig, bar_sec=model.bar_sec, mode=model.mode, norm_win=model.norm_win)
    v0 = b0[b0["is_valid"]].reset_index(drop=True)
    fo0 = model.filter_sequence(v0[list(model.feature_cols)].to_numpy(dtype=np.float64))

    rng = np.random.default_rng(777)
    cl_bad = cl_orig.copy()
    fut = ts_s >= t_cut
    cl_bad[fut] += rng.uniform(-5000.0, 5000.0, size=int(np.sum(fut)))

    b1 = build_uniform_bars_and_features(ts_s, cl_bad, bar_sec=model.bar_sec, mode=model.mode, norm_win=model.norm_win)
    v1 = b1[b1["is_valid"]].reset_index(drop=True)
    fo1 = model.filter_sequence(v1[list(model.feature_cols)].to_numpy(dtype=np.float64))

    safe0 = v0["bar_end_ts"].to_numpy() < t_cut
    safe1 = v1["bar_end_ts"].to_numpy() < t_cut
    assert np.array_equal(v0.loc[safe0, "bar_ts"].to_numpy(), v1.loc[safe1, "bar_ts"].to_numpy())

    diffs = {
        "alphas": float(np.max(np.abs(fo0.alphas[safe0] - fo1.alphas[safe1]))),
        "p_shock": float(np.max(np.abs(fo0.p_shock[safe0] - fo1.p_shock[safe1]))),
        "surprise": float(np.max(np.abs(fo0.surprise[safe0] - fo1.surprise[safe1]))),
        "kl_stationary": float(np.max(np.abs(fo0.kl_stationary[safe0] - fo1.kl_stationary[safe1]))),
        "dq_speed": float(np.max(np.abs(fo0.dq_speed[safe0] - fo1.dq_speed[safe1]))),
        "anomaly_score": float(np.max(np.abs(fo0.anomaly_score[safe0] - fo1.anomaly_score[safe1]))),
    }
    max_diff = max(diffs.values())
    return {"max_abs_diff": max_diff, "diffs": diffs, "pass": bool(max_diff == 0.0)}


# ---------------------------------------------------------------------------
# Full Per-Split Evaluation Helper
# ---------------------------------------------------------------------------
def evaluate_split(
    model: CausalForwardHMMv2,
    segs_raw: Sequence[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    tick_guard_cache: Dict[str, np.ndarray],
    run_tick_guard: bool = True,
) -> Dict[str, Any]:
    feat_cols = list(model.feature_cols)
    K = model.n_states
    shock_idx = model.shock_idx

    all_states, all_ps, all_ent, all_kl, all_surp, all_dq, all_anom = [], [], [], [], [], [], []
    all_lrng, all_lpath, all_det, all_tg = [], [], [], []
    all_fr30, all_fr60, all_fr120, all_fret60, all_fret300, all_br60 = [], [], [], [], [], []
    seg_ps, seg_surp, seg_dq, seg_anom, seg_kl, seg_rng, seg_abs_drng, seg_path = [], [], [], [], [], [], [], []

    for name, ts, cl, bid, ask in segs_raw:
        bars = build_uniform_bars_and_features(ts, cl, bar_sec=model.bar_sec, mode=model.mode, norm_win=model.norm_win)
        if len(bars) < 30:
            continue
        last_idx = bars["last_1s_idx"].to_numpy(dtype=np.int64)
        fstats = _compute_1s_forward_stats(cl, last_idx, model.bar_sec)
        if run_tick_guard:
            if name not in tick_guard_cache:
                tick_guard_cache[name] = _compute_tick_guard_1s(ts, bid, ask)
                np.savez_compressed(TICK_CACHE_PATH + ".tmp.npz", **tick_guard_cache)
                os.replace(TICK_CACHE_PATH + ".tmp.npz", TICK_CACHE_PATH)
            tg_arr = tick_guard_cache[name][np.clip(last_idx, 0, len(ts) - 1)].astype(np.float64)
        else:
            tg_arr = np.zeros(len(last_idx), dtype=np.float64)

        valid_mask = bars["is_valid"].to_numpy(dtype=bool)
        if "dead_feed" in bars.columns:
            valid_mask = valid_mask & (~bars["dead_feed"].to_numpy(dtype=bool))
        if int(np.sum(valid_mask)) < 20:
            continue
        bars_v = bars.iloc[valid_mask].reset_index(drop=True)
        X_v = bars_v[feat_cols].to_numpy(dtype=np.float64)
        fo = model.filter_sequence(X_v)

        lrng_v = bars_v["log_rng_rel"].to_numpy(dtype=np.float64)
        lpath_v = bars_v["log_path_rel"].to_numpy(dtype=np.float64)
        abs_drng_v = np.abs(np.diff(lrng_v, prepend=lrng_v[0]))

        all_states.append(fo.states)
        all_ps.append(fo.p_shock)
        all_ent.append(fo.entropy_norm)
        all_kl.append(fo.kl_stationary)
        all_surp.append(fo.surprise)
        all_dq.append(fo.dq_speed)
        all_anom.append(fo.anomaly_score)
        all_lrng.append(lrng_v)
        all_lpath.append(lpath_v)

        det_bar = lrng_v + lpath_v
        all_det.append(det_bar)
        all_tg.append(tg_arr[valid_mask])

        all_fr30.append(fstats["f_rng30"][valid_mask])
        all_fr60.append(fstats["f_rng60"][valid_mask])
        all_fr120.append(fstats["f_rng120"][valid_mask])
        all_fret60.append(fstats["f_ret60"][valid_mask])
        all_fret300.append(fstats["f_ret300"][valid_mask])
        all_br60.append(fstats["base_rng60"][valid_mask])

        seg_ps.append(fo.p_shock)
        seg_surp.append(fo.surprise)
        seg_dq.append(fo.dq_speed)
        seg_anom.append(fo.anomaly_score)
        seg_kl.append(fo.kl_stationary)
        seg_rng.append(lrng_v)
        seg_abs_drng.append(abs_drng_v)
        seg_path.append(lpath_v)

    states = np.concatenate(all_states)
    ps = np.concatenate(all_ps)
    ent = np.concatenate(all_ent)
    kl = np.concatenate(all_kl)
    surp = np.concatenate(all_surp)
    dq = np.concatenate(all_dq)
    anom = np.concatenate(all_anom)
    lrng_all = np.concatenate(all_lrng)
    lpath_all = np.concatenate(all_lpath)
    det = np.concatenate(all_det)
    tg = np.concatenate(all_tg)

    fr30 = np.concatenate(all_fr30)
    fr60 = np.concatenate(all_fr60)
    fr120 = np.concatenate(all_fr120)
    fret60 = np.concatenate(all_fret60)
    fret300 = np.concatenate(all_fret300)
    br60 = np.concatenate(all_br60)

    # State occupation
    counts = np.bincount(states, minlength=K).astype(np.float64)
    shares = {model.state_names[k]: round(float(counts[k] / max(np.sum(counts), 1.0)), 4) for k in range(K)}
    min_share = float(np.min(counts) / max(np.sum(counts), 1.0))
    max_share = float(np.max(counts) / max(np.sum(counts), 1.0))

    # Feature means (for BIN <-> L2 shift)
    means = {
        "p_shock": float(np.mean(ps)),
        "entropy_norm": float(np.mean(ent)),
        "kl_stationary": float(np.mean(kl)),
        "surprise": float(np.mean(surp)),
        "dq_speed": float(np.mean(dq)),
        "anomaly_score": float(np.mean(anom)),
    }

    # Gate 3: Level lag vs `log_rng_rel` AND transition lag vs `|Δlog_rng_rel|`
    lags = [-4, -2, -1, 0, 1, 2, 4]
    lag_ps_rng = _xcorr_lags(seg_ps, seg_rng, lags)
    lag_anom_rng = _xcorr_lags(seg_anom, seg_rng, lags)
    lag_kl_rng = _xcorr_lags(seg_kl, seg_rng, lags)
    lag_surp_drng = _xcorr_lags(seg_surp, seg_abs_drng, lags)
    lag_dq_drng = _xcorr_lags(seg_dq, seg_abs_drng, lags)

    # Gate 4: Simpson-free RELATIVE forward tremor ratio (`f_rng / base_rng60`) + raw $ reference
    base_safe = np.where(np.isfinite(br60) & (br60 > 5.0), br60, np.nan)
    fr30_rel = fr30 / base_safe
    fr60_rel = fr60 / base_safe
    fr120_rel = fr120 / base_safe

    state_fwd: Dict[str, Dict[str, float]] = {}
    for k in range(K):
        mk = states == k
        nm = model.state_names[k]
        ok30 = mk & np.isfinite(fr30)
        ok120 = mk & np.isfinite(fr120)
        ok30r = mk & np.isfinite(fr30_rel)
        ok120r = mk & np.isfinite(fr120_rel)
        state_fwd[nm] = {
            "n": int(np.sum(mk)),
            "f30_med": round(float(np.median(fr30[ok30])), 2) if np.any(ok30) else 0.0,
            "f120_med": round(float(np.median(fr120[ok120])), 2) if np.any(ok120) else 0.0,
            "f30_rel_med": round(float(np.median(fr30_rel[ok30r])), 4) if np.any(ok30r) else 0.0,
            "f120_rel_med": round(float(np.median(fr120_rel[ok120r])), 4) if np.any(ok120r) else 0.0,
        }

    calm_nm = model.state_names[0]
    shock_nm = model.state_names[shock_idx]
    ratio_30_raw = state_fwd[shock_nm]["f30_med"] / max(state_fwd[calm_nm]["f30_med"], 1e-6)
    ratio_120_raw = state_fwd[shock_nm]["f120_med"] / max(state_fwd[calm_nm]["f120_med"], 1e-6)
    ratio_30 = state_fwd[shock_nm]["f30_rel_med"] / max(state_fwd[calm_nm]["f30_rel_med"], 1e-6)
    ratio_120 = state_fwd[shock_nm]["f120_rel_med"] / max(state_fwd[calm_nm]["f120_rel_med"], 1e-6)

    fwd_corr = {
        "p_shock_vs_f30_rel": round(_safe_corr(ps, fr30_rel), 4),
        "p_shock_vs_f120_rel": round(_safe_corr(ps, fr120_rel), 4),
        "anom_vs_f30_rel": round(_safe_corr(anom, fr30_rel), 4),
        "anom_vs_f120_rel": round(_safe_corr(anom, fr120_rel), 4),
        "surp_vs_f30_rel": round(_safe_corr(surp, fr30_rel), 4),
        "surp_vs_f120_rel": round(_safe_corr(surp, fr120_rel), 4),
        "kl_vs_rng": round(lag_kl_rng["+0"], 4),
        "det_vs_f30_rel": round(_safe_corr(det, fr30_rel), 4),
        "det_vs_f120_rel": round(_safe_corr(det, fr120_rel), 4),
    }

    # Optional directional audit for K=4 (`dir_shock`)
    dir_audit = None
    if model.mode == "dir_shock":
        m_up = states == 1
        m_dn = states == 2
        ok_u60 = m_up & np.isfinite(fret60)
        ok_d60 = m_dn & np.isfinite(fret60)
        ok_u300 = m_up & np.isfinite(fret300)
        ok_d300 = m_dn & np.isfinite(fret300)
        signed_sig = np.where(m_up, 1.0, np.where(m_dn, -1.0, 0.0))
        ok_s60 = (signed_sig != 0) & np.isfinite(fret60)
        ok_s300 = (signed_sig != 0) & np.isfinite(fret300)
        dir_audit = {
            "n_up": int(np.sum(m_up)),
            "n_dn": int(np.sum(m_dn)),
            "hr_60s": round(float(np.mean(signed_sig[ok_s60] * fret60[ok_s60] > 0.0) * 100.0), 2) if np.any(ok_s60) else 0.0,
            "hr_300s": round(float(np.mean(signed_sig[ok_s300] * fret300[ok_s300] > 0.0) * 100.0), 2) if np.any(ok_s300) else 0.0,
            "up_mean_60s": round(float(np.mean(fret60[ok_u60])), 2) if np.any(ok_u60) else 0.0,
            "dn_mean_60s": round(float(np.mean(fret60[ok_d60])), 2) if np.any(ok_d60) else 0.0,
            "up_mean_300s": round(float(np.mean(fret300[ok_u300])), 2) if np.any(ok_u300) else 0.0,
            "dn_mean_300s": round(float(np.mean(fret300[ok_d300])), 2) if np.any(ok_d300) else 0.0,
            "ic_60s": round(_safe_corr(signed_sig, fret60), 4),
            "ic_300s": round(_safe_corr(signed_sig, fret300), 4),
        }

    # Gate 5 raw arrays returned separately for TRAIN-standardized Combo AUC
    ok_evt = np.isfinite(fr60) & np.isfinite(br60) & (br60 > 5.0)
    y_tail = (fr60[ok_evt] > 2.0 * br60[ok_evt]).astype(np.int64)

    return {
        "n_bars": int(len(states)),
        "shares": shares,
        "min_share": round(min_share, 4),
        "max_share": round(max_share, 4),
        "means": {k: round(v, 4) for k, v in means.items()},
        "lags": {
            "p_shock_vs_rng": lag_ps_rng,
            "anom_vs_rng": lag_anom_rng,
            "kl_vs_rng": lag_kl_rng,
            "surp_vs_abs_drng": lag_surp_drng,
            "dq_vs_abs_drng": lag_dq_drng,
        },
        "state_fwd": state_fwd,
        "shock_calm_ratio_30s": round(float(ratio_30), 3),
        "shock_calm_ratio_120s": round(float(ratio_120), 3),
        "shock_calm_ratio_30s_raw": round(float(ratio_30_raw), 3),
        "shock_calm_ratio_120s_raw": round(float(ratio_120_raw), 3),
        "fwd_corr": fwd_corr,
        "dir_audit": dir_audit,
        "_tail_data": {
            "y": y_tail,
            "lrng": lrng_all[ok_evt],
            "lpath": lpath_all[ok_evt],
            "det": det[ok_evt],
            "tg": tg[ok_evt],
            "p_shock": ps[ok_evt],
            "ent": ent[ok_evt],
            "surp": surp[ok_evt],
            "kl": kl[ok_evt],
            "anom": anom[ok_evt],
        },
    }


def compute_gate5_auc(
    train_tail: Dict[str, np.ndarray],
    eval_tail: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    y_tr = train_tail["y"]
    y_ev = eval_tail["y"]
    if len(y_ev) < 50 or int(np.sum(y_ev)) < 10 or int(np.sum(y_ev == 0)) < 10:
        return {"pos_rate": float(np.mean(y_ev)) if len(y_ev) else 0.0, "insufficient": True}

    def _fit_lr_auc(cols_tr: List[np.ndarray], cols_ev: List[np.ndarray]) -> Dict[str, float]:
        Xt = np.column_stack(cols_tr)
        Xe = np.column_stack(cols_ev)
        sc = StandardScaler().fit(Xt)
        lr = LogisticRegression(C=0.5, max_iter=300).fit(sc.transform(Xt), y_tr)
        pr = lr.predict_proba(sc.transform(Xe))[:, 1]
        return {
            "roc_auc": round(float(roc_auc_score(y_ev, pr)), 4),
            "pr_auc": round(float(average_precision_score(y_ev, pr)), 4),
        }

    det_tr = [train_tail["lrng"], train_tail["lpath"]]
    det_ev = [eval_tail["lrng"], eval_tail["lpath"]]
    hmm_tr = [train_tail["p_shock"], train_tail["ent"], train_tail["surp"], train_tail["kl"]]
    hmm_ev = [eval_tail["p_shock"], eval_tail["ent"], eval_tail["surp"], eval_tail["kl"]]

    det_res = _fit_lr_auc(det_tr, det_ev)
    hmm_res = _fit_lr_auc(hmm_tr, hmm_ev)
    combo_res = _fit_lr_auc(det_tr + hmm_tr, det_ev + hmm_ev)
    tg_res = {
        "roc_auc": round(float(roc_auc_score(y_ev, eval_tail["tg"])), 4),
        "pr_auc": round(float(average_precision_score(y_ev, eval_tail["tg"])), 4),
    }

    # `All_Three` uses `det + hmm + tg` evaluated against TickGuard when available
    return {
        "pos_rate": round(float(np.mean(y_ev)), 4),
        "Det_Only": det_res,
        "HMM_Only": hmm_res,
        "Det_Plus_HMM": combo_res,
        "TickGuard_Only": tg_res,
        "delta_roc_auc_vs_det": round(combo_res["roc_auc"] - det_res["roc_auc"], 4),
        "delta_pr_auc_vs_det": round(combo_res["pr_auc"] - det_res["pr_auc"], 4),
    }


def benchmark_latency_ms(model: CausalForwardHMMv2, X_sample: np.ndarray, n_steps: int = 1000) -> float:
    model.reset_state()
    m = len(X_sample)
    t0 = time.perf_counter()
    for i in range(n_steps):
        model.step(X_sample[i % m])
    return (time.perf_counter() - t0) * 1000.0 / float(n_steps)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    use_v2 = "--v2" in sys.argv
    cfgs = CONFIGS_V2 if use_v2 else CONFIGS_V21
    tag_rep = "v2" if use_v2 else "v21"
    print(f"=== Loading Raw 1s Streams [suite={tag_rep}] ===", flush=True)
    tr_raw = _load_binance_days_raw(TRAIN_DAYS)
    ho_raw = _load_binance_days_raw(HOLDOUT_DAYS)
    l2_hist_raw, l2_fresh_raw = _load_live_l2_splits_raw()
    print(
        f"  TRAIN_BIN={len(tr_raw)} days | HOLDOUT_BIN={len(ho_raw)} days | "
        f"LIVE_L2_HIST={len(l2_hist_raw)} segs ({sum(len(x[1]) for x in l2_hist_raw)/3600:.2f}h) | "
        f"LIVE_L2_FRESH={len(l2_fresh_raw)} segs ({sum(len(x[1]) for x in l2_fresh_raw)/3600:.2f}h)",
        flush=True,
    )

    tick_guard_cache: Dict[str, np.ndarray] = {}
    if os.path.exists(TICK_CACHE_PATH):
        tc = np.load(TICK_CACHE_PATH)
        for k in tc.files:
            tick_guard_cache[k] = tc[k]
        print(f"  Loaded cached TickHMMGuard for {len(tick_guard_cache)} segments from {TICK_CACHE_PATH}", flush=True)

    all_reports: Dict[str, Any] = {
        "suite": tag_rep,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "train_days": list(TRAIN_DAYS),
        "holdout_days": list(HOLDOUT_DAYS),
        "l2_hist_hours": round(sum(len(x[1]) for x in l2_hist_raw) / 3600.0, 2),
        "l2_fresh_hours": round(sum(len(x[1]) for x in l2_fresh_raw) / 3600.0, 2),
        "configs": {},
    }

    for cfg_name, mode, bar_sec in cfgs:
        t0 = time.perf_counter()
        K_cfg = MODE_SPECS[mode]["n_states"]
        print("\n" + "=" * 96, flush=True)
        print(f"CONFIG: {cfg_name} | mode={mode} | bar_sec={bar_sec}s | K={K_cfg}", flush=True)
        print("=" * 96, flush=True)

        tr_bars = [
            build_uniform_bars_and_features(ts, cl, bar_sec=bar_sec, mode=mode)
            for _, ts, cl, _, _ in tr_raw
        ]
        model = fit_hmm_v2(tr_bars, mode=mode, bar_sec=bar_sec, n_restarts=5, base_seed=42)
        pkl_path = os.path.join(OUT_DIR, f"hmm_{tag_rep}_{cfg_name}.pkl")
        model.save(pkl_path)

        print(
            f"  Trained in {time.perf_counter()-t0:.2f}s | cov={model.covariance_type} | "
            f"samples={model.train_meta['n_samples']:,} | pi*={model.train_meta['stationary_dist']} | "
            f"exp_dur={model.train_meta['expected_duration_bars']} bars ({model.train_meta['expected_duration_sec']}s) | "
            f"raw_means={model.train_meta['raw_means']}",
            flush=True,
        )

        # Gate 1: Causality
        g1 = run_gate1_causality(model, tr_raw[3])  # 2026-12-04 (high vol day)

        # Evaluate all 4 splits
        splits_raw = {
            "TRAIN_BIN": tr_raw,
            "HOLDOUT_BIN": ho_raw,
            "LIVE_L2_HIST": l2_hist_raw,
            "LIVE_L2_FRESH": l2_fresh_raw,
        }
        split_res: Dict[str, Any] = {}
        tail_store: Dict[str, Dict[str, np.ndarray]] = {}
        for sp_nm, sp_data in splits_raw.items():
            t_sp = time.perf_counter()
            r = evaluate_split(model, sp_data, tick_guard_cache, run_tick_guard=(sp_nm != "TRAIN_BIN"))
            tail_store[sp_nm] = r.pop("_tail_data")
            split_res[sp_nm] = r
            print(f"    [eval {sp_nm:<13} done in {time.perf_counter()-t_sp:.1f}s]", flush=True)

        # Gate 2: State stability & BIN <-> L2 domain parity (|dmean| < 0.20)
        max_lim = 0.80 if K_cfg == 2 else 0.75
        g2_min_ok = all(split_res[s]["min_share"] >= 0.05 for s in splits_raw)
        g2_max_ok = all(split_res[s]["max_share"] <= max_lim for s in splits_raw)
        shift_metrics = ("p_shock", "entropy_norm", "dq_speed", "anomaly_score")
        shift_hist = {m: round(abs(split_res["LIVE_L2_HIST"]["means"][m] - split_res["TRAIN_BIN"]["means"][m]), 4) for m in shift_metrics}
        shift_fresh = {m: round(abs(split_res["LIVE_L2_FRESH"]["means"][m] - split_res["TRAIN_BIN"]["means"][m]), 4) for m in shift_metrics}
        shift_pass = all(v < 0.20 for v in shift_hist.values()) and all(v < 0.20 for v in shift_fresh.values())
        g2_pass = bool(g2_min_ok and g2_max_ok and shift_pass)

        # Gate 3: Level lag=0 (p_shock/anom vs log_rng_rel) + kl_pos + Transition lag=0 (surp/dq vs |Δlog_rng_rel|)
        lag_checks = {}
        for s in splits_raw:
            lg = split_res[s]["lags"]
            ps_pk = lg["p_shock_vs_rng"]["+0"] > lg["p_shock_vs_rng"]["-1"] and lg["p_shock_vs_rng"]["+0"] > lg["p_shock_vs_rng"]["-2"]
            an_pk = lg["anom_vs_rng"]["+0"] > lg["anom_vs_rng"]["-1"] and lg["anom_vs_rng"]["+0"] > lg["anom_vs_rng"]["-2"]
            su_pk = lg["surp_vs_abs_drng"]["+0"] > lg["surp_vs_abs_drng"]["-1"] and lg["surp_vs_abs_drng"]["+0"] > lg["surp_vs_abs_drng"]["-2"]
            dq_pk = lg["dq_vs_abs_drng"]["+0"] > lg["dq_vs_abs_drng"]["-1"] and lg["dq_vs_abs_drng"]["+0"] > lg["dq_vs_abs_drng"]["-2"]
            kl_pos = lg["kl_vs_rng"]["+0"] > 0.0
            lag_checks[s] = {"ps_peak0": ps_pk, "anom_peak0": an_pk, "surp_drng0": su_pk, "dq_drng0": dq_pk, "kl_pos": kl_pos}
        g3_pass = bool(all(all(v.values()) for v in lag_checks.values()))

        # Gate 4: Simpson-free RELATIVE shock/calm ratio (>=1.35x K=2, >=1.50x K=3) + positive corr all 4 splits
        req_ratio = 1.35 if K_cfg == 2 else 1.50
        r30_ok = all(split_res[s]["shock_calm_ratio_30s"] >= req_ratio for s in splits_raw)
        r120_ok = all(split_res[s]["shock_calm_ratio_120s"] >= req_ratio for s in splits_raw)
        sign_ok = all(
            split_res[s]["fwd_corr"]["p_shock_vs_f30_rel"] > 0.0
            and split_res[s]["fwd_corr"]["p_shock_vs_f120_rel"] > 0.0
            and split_res[s]["fwd_corr"]["anom_vs_f30_rel"] > 0.0
            and split_res[s]["fwd_corr"]["anom_vs_f120_rel"] > 0.0
            for s in splits_raw
        )
        g4_pass = bool(r30_ok and r120_ok and sign_ok)

        # Gate 5: LogReg ablation vs Det_Only & TickGuard_Only
        auc_ho = compute_gate5_auc(tail_store["TRAIN_BIN"], tail_store["HOLDOUT_BIN"])
        auc_hi = compute_gate5_auc(tail_store["TRAIN_BIN"], tail_store["LIVE_L2_HIST"])
        auc_fr = compute_gate5_auc(tail_store["TRAIN_BIN"], tail_store["LIVE_L2_FRESH"])
        g5_pass = bool(
            (not auc_ho.get("insufficient", False))
            and auc_ho["Det_Plus_HMM"]["roc_auc"] > auc_ho["Det_Only"]["roc_auc"]
            and auc_ho["HMM_Only"]["roc_auc"] > 0.55
        )

        # Latency benchmark
        X_lat = tr_bars[0][tr_bars[0]["is_valid"]][list(model.feature_cols)].to_numpy(dtype=np.float64)
        lat_ms = benchmark_latency_ms(model, X_lat, n_steps=1000)

        print(f"  GATE 1 [Causality ] : {'PASS' if g1['pass'] else 'FAIL'} (max_abs_diff={g1['max_abs_diff']:.1e})")
        print(f"  GATE 2 [Stability ] : {'PASS' if g2_pass else 'FAIL'} | shifts_hist={shift_hist} | shifts_fresh={shift_fresh}")
        for s in splits_raw:
            sr = split_res[s]
            print(
                f"    {s:<13}: n={sr['n_bars']:5d} | shares={sr['shares']} | "
                f"rel30={sr['shock_calm_ratio_30s']:.2f}x rel120={sr['shock_calm_ratio_120s']:.2f}x "
                f"(raw30={sr['shock_calm_ratio_30s_raw']:.2f}x) | "
                f"kl_rng={sr['fwd_corr']['kl_vs_rng']:+.3f} ps_f30={sr['fwd_corr']['p_shock_vs_f30_rel']:+.3f} ps_f120={sr['fwd_corr']['p_shock_vs_f120_rel']:+.3f}"
            )
        print(f"  GATE 3 [Lag=0/KL>0] : {'PASS' if g3_pass else 'FAIL'} | {lag_checks}")
        print(f"    HOLDOUT lag p_shock      ={split_res['HOLDOUT_BIN']['lags']['p_shock_vs_rng']}")
        print(f"    HOLDOUT lag surp(|dRng|) ={split_res['HOLDOUT_BIN']['lags']['surp_vs_abs_drng']}")
        print(f"    HOLDOUT lag dq(|dRng|)   ={split_res['HOLDOUT_BIN']['lags']['dq_vs_abs_drng']}")
        print(f"  GATE 4 [Rel>={req_ratio:.2f}x] : {'PASS' if g4_pass else 'FAIL'} (r30_ok={r30_ok}, r120_ok={r120_ok}, sign_ok={sign_ok})")
        print(f"  GATE 5 [LR Ablat. ] : {'PASS' if g5_pass else 'FAIL'} | lat={lat_ms:.4f} ms/step")
        for tag, auc_d in [("HOLDOUT_BIN", auc_ho), ("LIVE_L2_HIST", auc_hi), ("LIVE_L2_FRESH", auc_fr)]:
            if auc_d.get("insufficient"):
                print(f"    {tag:<13}: insufficient tail events")
            else:
                print(
                    f"    {tag:<13} (pos={auc_d['pos_rate']:.1%}): "
                    f"Det={auc_d['Det_Only']['roc_auc']:.4f} | "
                    f"HMM={auc_d['HMM_Only']['roc_auc']:.4f} | "
                    f"Det+HMM={auc_d['Det_Plus_HMM']['roc_auc']:.4f} (dAUC={auc_d['delta_roc_auc_vs_det']:+.4f}) | "
                    f"TickG={auc_d['TickGuard_Only']['roc_auc']:.4f}"
                )

        all_reports["configs"][cfg_name] = {
            "mode": mode,
            "bar_sec": bar_sec,
            "covariance_type": model.covariance_type,
            "pkl_path": pkl_path,
            "latency_ms_per_step": round(lat_ms, 5),
            "train_meta": model.train_meta,
            "gates": {
                "gate1_causality": g1,
                "gate2_stability_parity": {
                    "pass": g2_pass,
                    "min_ok": g2_min_ok,
                    "max_ok": g2_max_ok,
                    "shift_ok": shift_pass,
                    "shifts_hist": shift_hist,
                    "shifts_fresh": shift_fresh,
                },
                "gate3_lag_zero_kl_pos": {"pass": g3_pass, "checks": lag_checks},
                "gate4_oos_tremor_pred": {"pass": g4_pass, "req_ratio": req_ratio, "r30_ok": r30_ok, "r120_ok": r120_ok, "sign_ok": sign_ok},
                "gate5_auc_ablation": {
                    "pass": g5_pass,
                    "HOLDOUT_BIN": auc_ho,
                    "LIVE_L2_HIST": auc_hi,
                    "LIVE_L2_FRESH": auc_fr,
                },
            },
            "all_5_pass": bool(g1["pass"] and g2_pass and g3_pass and g4_pass and g5_pass),
            "splits": split_res,
        }

    rep_path = os.path.join(OUT_DIR, f"audit_report_{tag_rep}.json")
    with open(rep_path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(all_reports, f, indent=2)
    os.replace(rep_path + ".tmp", rep_path)
    print("\n" + "=" * 96)
    print(f"AUDIT COMPLETE -> {rep_path}")
    for nm, info in all_reports["configs"].items():
        g = info["gates"]
        print(
            f"  {nm:<10}: G1={int(g['gate1_causality']['pass'])} "
            f"G2={int(g['gate2_stability_parity']['pass'])} "
            f"G3={int(g['gate3_lag_zero_kl_pos']['pass'])} "
            f"G4={int(g['gate4_oos_tremor_pred']['pass'])} "
            f"G5={int(g['gate5_auc_ablation']['pass'])} "
            f"=> {'PASS (5/5)' if info['all_5_pass'] else 'FAIL'}"
        )


if __name__ == "__main__":
    main()
