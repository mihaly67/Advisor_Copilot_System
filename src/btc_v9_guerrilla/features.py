"""
features.py — Strictly causal, domain-portable 5m features for BTCUSD v9 Guerrilla.

Drops `vol_rel_20` and `dollar_per_tick_rel` by default because tick volume and
dollar turnover do NOT exist in LIVE_L2 or IC Markets MT5 feeds. All remaining
35 features (27 bar + 8 event/HMM) are computed strictly from OHLC + UTC time.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

from btc_v8_rl.alpha_lab.stage1_timeframe_physics import compute_atr14
from btc_v8_rl.alpha_lab.stage2_metalabel_models import (
    BAR_FEATURE_COLS,
    EVENT_COLS,
    frac_diff_ffd,
)

BAR_VOL_COLS: List[str] = ["vol_rel_20", "dollar_per_tick_rel"]
BAR_PRICE_COLS: List[str] = [c for c in BAR_FEATURE_COLS if c not in BAR_VOL_COLS]
V9_EVENT_COLS: List[str] = list(EVENT_COLS)
V9_PRICE_FEATURE_COLS: List[str] = BAR_PRICE_COLS + V9_EVENT_COLS
V9_FULL_FEATURE_COLS: List[str] = list(BAR_FEATURE_COLS) + V9_EVENT_COLS

assert len(BAR_PRICE_COLS) == 27, f"Expected 27 price bar cols, got {len(BAR_PRICE_COLS)}"
assert len(V9_EVENT_COLS) == 8, f"Expected 8 event cols, got {len(V9_EVENT_COLS)}"
assert len(V9_PRICE_FEATURE_COLS) == 35, f"Expected 35 price cols, got {len(V9_PRICE_FEATURE_COLS)}"


def get_bar_cols(include_volume: bool = False) -> List[str]:
    return list(BAR_FEATURE_COLS) if include_volume else list(BAR_PRICE_COLS)


def compute_donchian_fade_signal(df: pd.DataFrame) -> np.ndarray:
    """Strictly causal edge-triggered 20-bar Donchian breakout fade (-1/0/+1)."""
    c = df["close"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    s_h = pd.Series(h, dtype=np.float64)
    s_l = pd.Series(l, dtype=np.float64)
    hi20 = s_h.rolling(20, min_periods=20).max().shift(1).to_numpy()
    lo20 = s_l.rolling(20, min_periods=20).min().shift(1).to_numpy()
    bo = np.where(c > hi20, 1, np.where(c < lo20, -1, 0)).astype(np.int8)
    bo[: min(25, len(bo))] = 0
    if len(bo) == 0:
        return bo
    prev = np.concatenate(([0], bo[:-1]))
    sig = np.where((bo != 0) & (bo != prev), bo, 0).astype(np.int8)
    return (-sig).astype(np.int8)


def build_v9_5m_features(df: pd.DataFrame, include_volume: bool = False) -> pd.DataFrame:
    """
    Build strictly causal 5m features matching stage2_metalabel_models formulas.
    Accepts any DataFrame with `open, high, low, close` and (`dt` or `ts`).
    Only reads `volume` and `dollar_val` when `include_volume=True`.
    """
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)

    if "dt" in df.columns:
        dt = pd.to_datetime(df["dt"], utc=True)
    elif "ts" in df.columns:
        dt = pd.to_datetime(df["ts"], unit="s", utc=True)
    else:
        raise ValueError("df must contain 'dt' or 'ts' column")

    s_c = pd.Series(c, dtype=np.float64)
    s_h = pd.Series(h, dtype=np.float64)
    s_l = pd.Series(l, dtype=np.float64)

    atr = compute_atr14(h, l, c)
    log_c = np.log(np.maximum(c, 1e-6))

    out = pd.DataFrame(index=df.index)
    out["ffd_log_c"] = np.clip(frac_diff_ffd(log_c, d=0.4, width=40), -1.0, 1.0)

    for k in (1, 3, 6, 12, 24, 48):
        r = (s_c - s_c.shift(k)).fillna(0.0).to_numpy(dtype=np.float64)
        out[f"ret_{k}_atr"] = np.clip(r / atr, -15.0, 15.0)

    # Garman-Klass volatility (strictly causal 20-bar rolling mean)
    log_hl = np.log(np.maximum(h, 1e-6) / np.maximum(l, 1e-6))
    log_co = np.log(np.maximum(c, 1e-6) / np.maximum(o, 1e-6))
    gk_bar = 0.5 * (log_hl ** 2) - (2.0 * math.log(2.0) - 1.0) * (log_co ** 2)
    gk_vol = np.sqrt(
        np.maximum(
            pd.Series(gk_bar).rolling(20, min_periods=5).mean().fillna(0.0).to_numpy(),
            0.0,
        )
    )
    out["gk_vol_20"] = np.clip(gk_vol * 100.0, 0.0, 20.0)
    out["atr_pct"] = np.clip((atr / np.maximum(c, 1e-6)) * 100.0, 0.0, 20.0)

    lr1 = pd.Series(np.diff(log_c, prepend=log_c[0]))
    rv10 = lr1.rolling(10, min_periods=5).std().fillna(0.0).to_numpy()
    rv50 = lr1.rolling(50, min_periods=10).std().fillna(0.0).to_numpy()
    out["vol_ratio_10_50"] = np.clip(rv10 / np.maximum(rv50, 1e-7), 0.0, 5.0)

    # HMM v2.1 causal inputs (strictly shifted trailing median baseline!)
    bar_rng = np.maximum(0.0, h - l)
    bar_path = np.abs(o - l) + np.abs(h - l) + np.abs(c - h)
    p_floor = np.maximum(1.0, 1e-4 * np.abs(c))
    mr_raw = pd.Series(bar_rng).rolling(30, min_periods=10).median().shift(1)
    mp_raw = pd.Series(bar_path).rolling(30, min_periods=10).median().shift(1)
    med_rng = np.maximum(mr_raw.fillna(pd.Series(p_floor)).to_numpy(), p_floor)
    med_path = np.maximum(mp_raw.fillna(pd.Series(p_floor)).to_numpy(), p_floor)
    out["log_rng_rel"] = np.clip(np.log((bar_rng + 1.0) / (med_rng + 1.0)), -3.5, 4.0)
    out["log_path_rel"] = np.clip(np.log((bar_path + 1.0) / (med_path + 1.0)), -3.5, 4.0)
    out["is_valid_hmm"] = mr_raw.notna().to_numpy(dtype=bool)
    out["dead_feed"] = (bar_rng <= 1e-9) & np.concatenate(([False], (bar_rng <= 1e-9)[:-1]))

    # Trend & efficiency
    abs_dc = s_c.diff().abs().fillna(0.0)
    for w_er in (10, 20, 50):
        net_d = (s_c - s_c.shift(w_er)).abs().fillna(0.0)
        path_d = abs_dc.rolling(w_er, min_periods=w_er).sum().replace(0.0, np.nan)
        out[f"er_{w_er}"] = (net_d / path_d).fillna(0.0).clip(0.0, 1.0).to_numpy()
    out["er_20_pct"] = (
        pd.Series(out["er_20"]).rolling(500, min_periods=40).rank(pct=True).fillna(0.5).to_numpy()
    )

    e20 = s_c.ewm(span=20, adjust=False).mean().to_numpy()
    e50 = s_c.ewm(span=50, adjust=False).mean().to_numpy()
    out["dist_ema20_atr"] = np.clip((c - e20) / atr, -15.0, 15.0)
    out["ema_trend_atr"] = np.clip((e20 - e50) / atr, -15.0, 15.0)

    hi20 = s_h.rolling(20, min_periods=5).max().to_numpy()
    lo20 = s_l.rolling(20, min_periods=5).min().to_numpy()
    dp20 = (c - lo20) / np.maximum(hi20 - lo20, 1e-6)
    out["donchian_pos_20"] = np.clip(np.nan_to_num(dp20, nan=0.5), 0.0, 1.0)

    # Candle microstructure (price-only)
    br = np.maximum(h - l, 1e-6)
    out["body_ratio"] = np.clip((c - o) / br, -1.0, 1.0)
    out["close_pos"] = np.clip(((c - l) / br) * 2.0 - 1.0, -1.0, 1.0)
    out["upper_wick_ratio"] = np.clip((h - np.maximum(o, c)) / br, 0.0, 1.0)
    out["lower_wick_ratio"] = np.clip((np.minimum(o, c) - l) / br, 0.0, 1.0)

    if include_volume:
        v = df["volume"].to_numpy(dtype=np.float64)
        dv = df["dollar_val"].to_numpy(dtype=np.float64)
        s_v = pd.Series(v, dtype=np.float64)
        v_ma = np.maximum(s_v.rolling(20, min_periods=5).mean().fillna(1.0).to_numpy(), 1.0)
        out["vol_rel_20"] = np.clip(v / v_ma, 0.0, 10.0)
        dpt = dv / np.maximum(v, 1.0)
        dpt_ma = np.maximum(
            pd.Series(dpt).rolling(20, min_periods=5).mean().shift(1).fillna(pd.Series(dpt)).to_numpy(),
            1e-6,
        )
        out["dollar_per_tick_rel"] = np.clip(dpt / dpt_ma, 0.0, 10.0)

    # Calendar / Session
    hr = (dt.dt.hour + dt.dt.minute / 60.0).to_numpy(dtype=np.float64)
    dw = dt.dt.dayofweek.to_numpy(dtype=np.float64)
    out["hour_sin"] = np.sin(2.0 * math.pi * hr / 24.0)
    out["hour_cos"] = np.cos(2.0 * math.pi * hr / 24.0)
    out["dow_sin"] = np.sin(2.0 * math.pi * dw / 7.0)
    out["dow_cos"] = np.cos(2.0 * math.pi * dw / 7.0)

    return out


def assemble_event_matrix(
    feat_df: pd.DataFrame,
    bar_cols: Sequence[str],
    bar_indices: np.ndarray,
    sides: np.ndarray,
    hmm_bar_feats: np.ndarray,
) -> np.ndarray:
    """Build (N_ev, len(bar_cols) + 8) strictly causal event feature matrix."""
    bi = np.asarray(bar_indices, dtype=np.int64)
    if len(bi) == 0:
        return np.zeros((0, len(bar_cols) + len(V9_EVENT_COLS)), dtype=np.float64)
    x_bar = np.nan_to_num(
        feat_df[list(bar_cols)].to_numpy(dtype=np.float64)[bi],
        nan=0.0,
        posinf=10.0,
        neginf=-10.0,
    )
    sd = np.asarray(sides, dtype=np.float64)
    s_r3 = sd * feat_df["ret_3_atr"].to_numpy(dtype=np.float64)[bi]
    s_tr = sd * feat_df["ema_trend_atr"].to_numpy(dtype=np.float64)[bi]
    s_dp = sd * (feat_df["donchian_pos_20"].to_numpy(dtype=np.float64)[bi] - 0.5)
    hm = np.nan_to_num(hmm_bar_feats[bi], nan=0.0, posinf=10.0, neginf=-10.0)
    return np.column_stack([x_bar, sd, s_r3, s_tr, s_dp, hm])


def resample_1s_to_5m_bars(
    ts: np.ndarray,
    mid: np.ndarray,
    bar_sec: int = 300,
    drop_incomplete_last: bool = True,
) -> pd.DataFrame:
    """
    Aggregate 1s `(ts, mid)` stream into strictly closed OHLC 5m bars.
    Uses `mid` only so Binance 1s and IC Markets LIVE_L2 share identical schemas.
    """
    ts_arr = np.asarray(ts, dtype=np.float64)
    cl_arr = np.asarray(mid, dtype=np.float64)
    n = len(ts_arr)
    if n == 0:
        return pd.DataFrame(
            columns=["dt", "ts", "year", "bar_end_ts", "last_1s_idx", "n_ticks", "open", "high", "low", "close"]
        )
    if len(cl_arr) != n:
        raise ValueError("ts and mid must have identical length")

    if n > 1 and np.any(np.diff(ts_arr) < 0.0):
        order = np.argsort(ts_arr, kind="mergesort")
        ts_arr = ts_arr[order]
        cl_arr = cl_arr[order]
        orig_idx = order
    else:
        orig_idx = np.arange(n, dtype=np.int64)

    bar_id = (ts_arr.astype(np.int64) // int(bar_sec)) * int(bar_sec)
    changes = np.flatnonzero(np.diff(bar_id) != 0) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [n]))

    out_bar_ts = bar_id[starts].astype(np.int64)
    out_bar_end_ts = ts_arr[ends - 1].astype(np.float64)
    out_last_idx = orig_idx[ends - 1].astype(np.int64)
    out_n_ticks = (ends - starts).astype(np.int64)
    out_open = cl_arr[starts]
    out_close = cl_arr[ends - 1]
    out_high = np.maximum.reduceat(cl_arr, starts)
    out_low = np.minimum.reduceat(cl_arr, starts)

    dt = pd.to_datetime(out_bar_ts, unit="s", utc=True)
    df = pd.DataFrame({
        "dt": dt,
        "ts": out_bar_ts,
        "year": dt.year.astype(np.int32),
        "bar_end_ts": out_bar_end_ts,
        "last_1s_idx": out_last_idx,
        "n_ticks": out_n_ticks,
        "open": out_open,
        "high": out_high,
        "low": out_low,
        "close": out_close,
    })

    if drop_incomplete_last and len(df) > 1:
        if (float(df["bar_end_ts"].iloc[-1]) - float(df["ts"].iloc[-1])) < float(bar_sec - 30):
            df = df.iloc[:-1].reset_index(drop=True)
    return df
