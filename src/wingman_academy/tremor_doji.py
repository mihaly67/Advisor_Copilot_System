#!/usr/bin/env python3
"""
tremor_doji.py — Strictly causal Long-Legged Doji / Wick-Tremor & Intrabar Whip detector.

Why this module exists:
  - HMM v2.1 (`vol_only_k3`) filters 5m `[log_rng_rel, log_path_rel]`, so a violent 5m
    long-legged Doji (e.g., $105 range, $1.50 body, 98.6% wicks) can still read `p_shock=4%`
    and `ER20=72%` (100-minute window).
  - This detector flags violent two-sided wick rejections, 1m intrabar whipsaws, and rapid
    1m candle-direction oscillation — optionally fused with the live ZMQ 5557 bridge
    `HMMAnomalyDetector` (`hmm_score_osc`, `hmm_score`, `hmm_type`).

Strict zero-leakage invariant:
  - Every calculation reads strictly timestamps `<= current bar close`.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd


def compute_bar_doji_whip_score(
    o: float, h: float, l: float, c: float, atr: float
) -> Tuple[float, float, float]:
    """
    Score a single OHLC bar for violent Long-Legged Doji / wick-whip exhaustion.

    Returns:
      (doji_score [0..1], wick_frac [0..1], two_sided [0..1])
    """
    atr_s = max(float(atr), 20.0)
    rng = max(0.0, float(h) - float(l))
    body = abs(float(c) - float(o))
    if rng <= 1e-6:
        return (0.0, 0.0, 0.0)
    up_w = max(0.0, float(h) - max(float(o), float(c)))
    dn_w = max(0.0, min(float(o), float(c)) - float(l))
    rng_atr = rng / atr_s
    wick_frac = float(np.clip(1.0 - (body / rng), 0.0, 1.0))
    two_sided = float(np.clip((2.0 * min(up_w, dn_w)) / rng, 0.0, 1.0))
    size_gate = float(np.clip((rng_atr - 0.45) / 0.48, 0.0, 1.38))
    doji_score = float(np.clip(size_gate * (wick_frac ** 1.15) * (0.48 + 0.65 * two_sided), 0.0, 1.0))
    return (doji_score, wick_frac, two_sided)


def compute_tremor_doji_snapshot(
    df_5m_eval: Optional[pd.DataFrame],
    bars_5m_closed: Optional[pd.DataFrame],
    df_m1_eval: Optional[pd.DataFrame],
    atr_5m: float,
    bridge_hmm: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Strictly causal live snapshot combining:
      - Rolling 5m Long-Legged Doji / wick-whip score (+ decayed previous bar + clock-5m decay)
      - 1m intrabar whip (sum of last 5 M1 ranges vs net 5m displacement)
      - 1m direction-flip oscillation score (last 10 M1 bars)
      - Optional live ZMQ 5557 bridge `HMMAnomalyDetector` (`hmm_score_osc`, `hmm_score`, `hmm_type`)
    """
    atr_s = max(float(atr_5m), 20.0) if np.isfinite(atr_5m) else 100.0
    doji_roll = 0.0
    doji_prev_roll = 0.0
    wick_frac = 0.0
    two_sided = 0.0

    if df_5m_eval is not None and len(df_5m_eval) >= 1:
        r_last = df_5m_eval.iloc[-1]
        doji_roll, wick_frac, two_sided = compute_bar_doji_whip_score(
            float(r_last["open"]), float(r_last["high"]), float(r_last["low"]), float(r_last["close"]), atr_s
        )
        if len(df_5m_eval) >= 2:
            r_prev = df_5m_eval.iloc[-2]
            dp, _, _ = compute_bar_doji_whip_score(
                float(r_prev["open"]), float(r_prev["high"]), float(r_prev["low"]), float(r_prev["close"]), atr_s
            )
            doji_prev_roll = 0.78 * dp

    doji_clock_decayed = 0.0
    if bars_5m_closed is not None and len(bars_5m_closed) >= 1:
        rc = bars_5m_closed.iloc[-1]
        dc, wc, tc = compute_bar_doji_whip_score(
            float(rc["open"]), float(rc["high"]), float(rc["low"]), float(rc["close"]), atr_s
        )
        clock_close_ts = int(rc["ts"]) + 300
        # Reference latest causal timestamp available (never future!)
        if df_m1_eval is not None and len(df_m1_eval) >= 1:
            now_causal_ts = int(df_m1_eval["ts"].iloc[-1]) + 60
        elif df_5m_eval is not None and len(df_5m_eval) >= 1:
            now_causal_ts = int(df_5m_eval["ts"].iloc[-1]) + 300
        else:
            now_causal_ts = clock_close_ts
        age_sec = now_causal_ts - clock_close_ts
        if 0 <= age_sec <= 180:
            doji_clock_decayed = 0.82 * dc
            if doji_clock_decayed > max(doji_roll, doji_prev_roll):
                wick_frac = wc
                two_sided = tc

    prev_hi = doji_prev_roll if doji_prev_roll >= 0.45 else (0.65 / 0.78) * doji_prev_roll
    doji_score = float(np.clip(max(doji_roll, prev_hi, doji_clock_decayed), 0.0, 1.0))

    # 1m intrabar whip & oscillation (strictly causal last 5 / 10 bars)
    whip_1m_score = 0.0
    osc_1m_score = 0.0
    if df_m1_eval is not None and len(df_m1_eval) >= 5:
        tail5 = df_m1_eval.iloc[-5:]
        o5 = tail5["open"].to_numpy(dtype=np.float64)
        h5 = tail5["high"].to_numpy(dtype=np.float64)
        l5 = tail5["low"].to_numpy(dtype=np.float64)
        c5 = tail5["close"].to_numpy(dtype=np.float64)
        sub_path = float(np.sum(np.maximum(0.0, h5 - l5)))
        net_5m = abs(float(c5[-1] - o5[0]))
        whip_1m_score = float(np.clip(((sub_path - net_5m) / atr_s - 0.75) / 1.30, 0.0, 1.0))

    if df_m1_eval is not None and len(df_m1_eval) >= 3:
        tail10 = df_m1_eval.iloc[-10:]
        o10 = tail10["open"].to_numpy(dtype=np.float64)
        h10 = tail10["high"].to_numpy(dtype=np.float64)
        l10 = tail10["low"].to_numpy(dtype=np.float64)
        c10 = tail10["close"].to_numpy(dtype=np.float64)
        bodies = c10 - o10
        signs = np.sign(bodies)
        nz = signs[signs != 0.0]
        if len(nz) >= 2:
            flips = float(np.sum(nz[1:] != nz[:-1]))
            flip_rate = flips / float(len(nz) - 1)
        else:
            flip_rate = 0.0
        mean_m1_rng = float(np.mean(np.maximum(0.0, h10 - l10)))
        vol_scale = float(np.clip(mean_m1_rng / (0.32 * atr_s), 0.4, 1.35))
        osc_1m_score = float(np.clip(flip_rate * vol_scale, 0.0, 1.0))

    # Optional live ZMQ 5557 bridge HMMAnomalyDetector fusion
    live_osc = 0.0
    live_anom = 0.0
    hmm_type = ""
    if isinstance(bridge_hmm, dict) and bridge_hmm:
        try:
            raw_osc = bridge_hmm.get("hmm_score_osc", 0.0)
            live_osc = float(np.clip(float(raw_osc or 0.0), 0.0, 1.0)) if np.isfinite(float(raw_osc or 0.0)) else 0.0
        except Exception:
            live_osc = 0.0
        try:
            raw_anom = bridge_hmm.get("hmm_score", 0.0)
            live_anom = float(np.clip(float(raw_anom or 0.0), 0.0, 1.0)) if np.isfinite(float(raw_anom or 0.0)) else 0.0
        except Exception:
            live_anom = 0.0
        hmm_type = str(bridge_hmm.get("hmm_type", "") or "").lower()

    eff_osc = max(osc_1m_score, 0.75 * live_osc)
    tremor_score = float(
        np.clip(
            max(doji_score, 0.58 * whip_1m_score + 0.42 * eff_osc, 0.80 * live_anom),
            0.0,
            1.0,
        )
    )

    if tremor_score >= 0.65:
        level = "critical"
    elif tremor_score >= 0.38:
        level = "warning"
    else:
        level = "normal"

    if doji_score >= 0.62:
        kind = "DOJI_WHIP"
    elif hmm_type == "trend_reversal" and tremor_score >= 0.38:
        kind = "TREND_REV"
    elif hmm_type == "manipulation" and tremor_score >= 0.38:
        kind = "MANIP"
    elif tremor_score >= 0.38:
        kind = "RANGATAS"
    else:
        kind = "NYUGODT"

    return {
        "tremor_score": round(tremor_score, 4),
        "doji_score": round(doji_score, 4),
        "whip_1m_score": round(whip_1m_score, 4),
        "osc_1m_score": round(osc_1m_score, 4),
        "live_osc": round(live_osc, 4),
        "live_anom": round(live_anom, 4),
        "wick_frac": round(wick_frac, 4),
        "two_sided": round(two_sided, 4),
        "level": level,
        "kind": kind,
        "is_critical": bool(level == "critical"),
    }


def compute_1m_series_tremor_doji(
    df_m1: pd.DataFrame,
    target_close_ts: np.ndarray,
    target_atr5m: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Vectorized, strictly causal 1-minute series aligned to `target_close_ts` (`m1_ts + 59`).

    Returns dict of `float32` arrays matching `len(target_close_ts)`:
      - `tremor_score`
      - `doji_score`
      - `whip_1m_score`
      - `osc_1m_score`
    """
    n_tgt = len(target_close_ts)
    if n_tgt == 0 or df_m1 is None or len(df_m1) < 10:
        z = np.zeros(n_tgt, dtype=np.float32)
        return {"tremor_score": z, "doji_score": z.copy(), "whip_1m_score": z.copy(), "osc_1m_score": z.copy()}

    m1_close_ts = df_m1["ts"].to_numpy(dtype=np.int64) + 59
    o = df_m1["open"].to_numpy(dtype=np.float64)
    h = df_m1["high"].to_numpy(dtype=np.float64)
    l = df_m1["low"].to_numpy(dtype=np.float64)
    c = df_m1["close"].to_numpy(dtype=np.float64)
    m1_rng = np.maximum(0.0, h - l)

    # Strictly causal rolling 5-bar 5m candles ending at i (`[i-4 .. i]`)
    s_o = pd.Series(o)
    s_h = pd.Series(h)
    s_l = pd.Series(l)
    s_rng = pd.Series(m1_rng)

    o5 = s_o.shift(4).to_numpy(dtype=np.float64)
    o5 = np.where(np.isfinite(o5), o5, o)
    h5 = s_h.rolling(5, min_periods=1).max().to_numpy(dtype=np.float64)
    l5 = s_l.rolling(5, min_periods=1).min().to_numpy(dtype=np.float64)
    c5 = c
    sub_path = s_rng.rolling(5, min_periods=1).sum().to_numpy(dtype=np.float64)
    mean_m1_rng10 = s_rng.rolling(10, min_periods=1).mean().to_numpy(dtype=np.float64)

    # Strictly causal rolling 10-bar direction-flip rate (exact match to non-zero sign flips)
    sgn = np.sign(c - o)
    # Forward-fill last non-zero sign causally so flat doji 1m bars don't create false flips
    sgn_ff = np.zeros_like(sgn)
    last_s = 0.0
    for i in range(len(sgn)):
        if sgn[i] != 0.0:
            last_s = sgn[i]
        sgn_ff[i] = last_s
    is_flip = np.zeros(len(sgn), dtype=np.float64)
    is_flip[1:] = ((sgn[1:] != 0.0) & (sgn_ff[:-1] != 0.0) & (sgn[1:] != sgn_ff[:-1])).astype(np.float64)
    is_nz = (sgn != 0.0).astype(np.float64)
    flips10 = pd.Series(is_flip).rolling(10, min_periods=1).sum().to_numpy(dtype=np.float64)
    nz10 = pd.Series(is_nz).rolling(10, min_periods=1).sum().to_numpy(dtype=np.float64)
    flip_rate10 = np.where(nz10 >= 2.0, flips10 / np.maximum(nz10 - 1.0, 1.0), 0.0)

    # Align to target_close_ts strictly (`m1_close_ts[idx] == target_close_ts`)
    idx = np.searchsorted(m1_close_ts, target_close_ts, side="left")
    idx_cl = np.minimum(idx, len(m1_close_ts) - 1)
    ok = (idx < len(m1_close_ts)) & (m1_close_ts[idx_cl] == target_close_ts)
    idx_prev = np.maximum(0, idx_cl - 1)

    atr_s = np.maximum(np.nan_to_num(target_atr5m.astype(np.float64), nan=100.0), 20.0)

    def _vec_doji(ii: np.ndarray) -> np.ndarray:
        rng5 = np.maximum(0.0, h5[ii] - l5[ii])
        body5 = np.abs(c5[ii] - o5[ii])
        up_w = np.maximum(0.0, h5[ii] - np.maximum(o5[ii], c5[ii]))
        dn_w = np.maximum(0.0, np.minimum(o5[ii], c5[ii]) - l5[ii])
        rng_safe = np.maximum(rng5, 1e-6)
        wick_f = np.where(rng5 > 1e-6, np.clip(1.0 - (body5 / rng_safe), 0.0, 1.0), 0.0)
        two_s = np.where(rng5 > 1e-6, np.clip((2.0 * np.minimum(up_w, dn_w)) / rng_safe, 0.0, 1.0), 0.0)
        size_g = np.clip((rng5 / atr_s - 0.45) / 0.48, 0.0, 1.38)
        return np.clip(size_g * (wick_f ** 1.15) * (0.48 + 0.65 * two_s), 0.0, 1.0)

    doji_now = _vec_doji(idx_cl)
    doji_prev = _vec_doji(idx_prev)
    doji_score = np.maximum(doji_now, 0.78 * doji_prev)

    net_5m = np.abs(c5[idx_cl] - o5[idx_cl])
    whip_1m = np.clip(((sub_path[idx_cl] - net_5m) / atr_s - 0.75) / 1.30, 0.0, 1.0)

    vol_scale = np.clip(mean_m1_rng10[idx_cl] / (0.32 * atr_s), 0.4, 1.35)
    osc_1m = np.clip(flip_rate10[idx_cl] * vol_scale, 0.0, 1.0)

    tremor_score = np.clip(np.maximum(doji_score, 0.58 * whip_1m + 0.42 * osc_1m), 0.0, 1.0)

    # Zero out any non-matching rows defensively
    doji_score = np.where(ok, doji_score, 0.0).astype(np.float32)
    whip_1m = np.where(ok, whip_1m, 0.0).astype(np.float32)
    osc_1m = np.where(ok, osc_1m, 0.0).astype(np.float32)
    tremor_score = np.where(ok, tremor_score, 0.0).astype(np.float32)

    return {
        "tremor_score": tremor_score,
        "doji_score": doji_score,
        "whip_1m_score": whip_1m,
        "osc_1m_score": osc_1m,
    }
