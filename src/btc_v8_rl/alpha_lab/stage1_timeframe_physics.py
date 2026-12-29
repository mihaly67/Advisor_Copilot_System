#!/usr/bin/env python3
"""
stage1_timeframe_physics.py — 4.8-Year (2022-2026) BTCUSD Timeframe Physics & Primary Archetype Screen.

Answers empirically on 4.8 years of real BTCUSD bars (`bars_*_full_BTCUSD.csv` + `dollar_bars_full_BTCUSD.csv`):
  1A. Timeframe physics table: median |ΔP|, bps, SNR vs $7.00 RT CFD cost, BE WR,
      Lo-MacKinlay Variance Ratio VR(2/4/8), lag-1/lag-2 autocorrelation.
  1B. Sequential, pessimistic (SL-before-TP) Triple-Barrier screen of 7 zero-fitted-param
      structural primary archetypes across 1m (last 18m), 3m, 5m, 15m, 30m, 1h, 4h, DollarBars (2024-2026).

Strictly causal, zero leakage; candidate ranking uses 2022-2025 ONLY (2026 held out blind!).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from numba import njit

DATA_DIR = Path("/data/dev/projects/z-ai-copilot/Master_csv/processed")
OUT_DIR = Path("/data/LGBM_copilot/models/v8_rl/alpha_lab")
OUT_JSON = OUT_DIR / "stage1_timeframe_report.json"

LOT_SIZE = 0.01  # 0.01 BTC/trade => $100 move = $1.00 PnL
REF_RT_COST_USD = 7.00  # IC Markets BTCUSD CFD RT at $70,000 (1.0 bps)
REF_PRICE = 70000.0
MIN_RT_COST_USD = 1.50

TIMEFRAMES_ORDER = ["1m", "3m", "5m", "10m", "15m", "30m", "1h", "4h", "DollarBars"]
SCREEN_TIMEFRAMES = ["1m", "3m", "5m", "15m", "30m", "1h", "4h", "DollarBars"]
ARCHETYPES = [
    "Donchian_BO",
    "Donchian_Fade",
    "EMA_Trend_Pullback",
    "VolSqueeze_BO",
    "MeanRev_ZScore",
    "CUSUM_Momentum",
    "CUSUM_Reversal",
]
# (sl_mult, tp_mult, max_hold_bars)
ARCH_BARRIERS: Dict[str, Tuple[float, float, int]] = {
    "Donchian_BO": (1.5, 2.5, 24),
    "Donchian_Fade": (1.5, 2.0, 16),
    "EMA_Trend_Pullback": (1.5, 2.5, 24),
    "VolSqueeze_BO": (1.5, 3.0, 30),
    "MeanRev_ZScore": (1.5, 2.0, 16),
    "CUSUM_Momentum": (1.5, 2.5, 24),
    "CUSUM_Reversal": (1.5, 2.5, 24),
}


# ---------------------------------------------------------------------------
# Fast Data Loading (handles 1m/3m/5m/10m/15m/30m/1h/4h/DollarBars)
# ---------------------------------------------------------------------------
def load_tf_df(tf: str, tail_since: Optional[str] = None) -> pd.DataFrame:
    if tf == "4h":
        df_1h = load_tf_df("1h", tail_since=tail_since)
        df_1h = df_1h.set_index("dt")
        agg = df_1h.resample("4h").agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
            "dollar_val": "sum",
        }).dropna().reset_index()
        agg["ts"] = agg["dt"].dt.as_unit("s").astype("int64")
        agg["year"] = agg["dt"].dt.year.astype(np.int32)
        return agg

    if tf == "DollarBars":
        p = DATA_DIR / "dollar_bars_full_BTCUSD.csv"
        use = ["Start_Timestamp", "Open", "High", "Low", "Close", "Num_Ticks", "Total_Dollar_Value"]
        df = pd.read_csv(p, usecols=use)
    else:
        p = DATA_DIR / f"bars_{tf}_full_BTCUSD.csv"
        df = pd.read_csv(p)

    df = df.rename(columns={
        "Start_Timestamp": "dt_str",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Num_Ticks": "volume",
        "Total_Dollar_Value": "dollar_val",
    })
    df["dt"] = pd.to_datetime(df["dt_str"], utc=True, errors="coerce")
    df = df.dropna(subset=["dt", "open", "high", "low", "close"])
    df = df[df["close"] > 0].sort_values("dt").drop_duplicates(subset=["dt"], keep="last")
    if tail_since is not None:
        cutoff = pd.Timestamp(tail_since, tz="UTC")
        df = df[df["dt"] >= cutoff]
    df = df.reset_index(drop=True)
    df["ts"] = df["dt"].dt.as_unit("s").astype("int64")
    df["year"] = df["dt"].dt.year.astype(np.int32)
    for col in ("open", "high", "low", "close", "volume", "dollar_val"):
        df[col] = df[col].astype(np.float64)
    return df[["dt", "ts", "year", "open", "high", "low", "close", "volume", "dollar_val"]]


# ---------------------------------------------------------------------------
# 1A. Timeframe Physics (SNR, BE WR, Variance Ratio, Autocorrelation)
# ---------------------------------------------------------------------------
def compute_timeframe_physics(df: pd.DataFrame, tf: str) -> Dict[str, Any]:
    cl = df["close"].to_numpy(dtype=np.float64)
    dt = df["dt"]
    # 2024-2026 subset for today-level $7.00 SNR
    m_rec = (df["year"] >= 2024).to_numpy()
    cl_rec = cl[m_rec] if m_rec.sum() >= 100 else cl

    dp_rec = np.abs(np.diff(cl_rec))
    pct_rec = np.abs(np.diff(cl_rec) / cl_rec[:-1]) * 1e4  # bps
    med_dp = float(np.median(dp_rec))
    mean_dp = float(np.mean(dp_rec))
    med_bps = float(np.median(pct_rec))
    snr = med_dp / REF_RT_COST_USD
    be_1_1 = min(100.0, 50.0 * (1.0 + REF_RT_COST_USD / max(med_dp, 1e-9)))
    be_15_1 = min(100.0, 40.0 * (1.0 + REF_RT_COST_USD / max(med_dp, 1e-9)))

    # Lo-MacKinlay Variance Ratio VR(q) = Var(r_q) / (q * Var(r_1)) on full 2022-2026 log returns
    lr = np.diff(np.log(cl))
    lr = lr[np.isfinite(lr)]
    var1 = float(np.var(lr, ddof=1)) if len(lr) > 10 else 1e-12
    vrs: Dict[str, float] = {}
    for q in (2, 4, 8):
        if len(lr) > q * 20:
            rq = np.log(cl[q:] / cl[:-q])
            rq = rq[np.isfinite(rq)]
            vrs[f"vr{q}"] = round(float(np.var(rq, ddof=1) / max(q * var1, 1e-18)), 4)
        else:
            vrs[f"vr{q}"] = 1.0

    ac1 = float(np.corrcoef(lr[:-1], lr[1:])[0, 1]) if len(lr) > 100 else 0.0
    ac2 = float(np.corrcoef(lr[:-2], lr[2:])[0, 1]) if len(lr) > 100 else 0.0

    # Bars per year estimate from timestamps
    span_days = max(1.0, (dt.iloc[-1] - dt.iloc[0]).total_seconds() / 86400.0)
    bars_per_day = float(len(df) / span_days)
    return {
        "tf": tf,
        "n_bars": int(len(df)),
        "start_utc": str(dt.iloc[0])[:19],
        "end_utc": str(dt.iloc[-1])[:19],
        "bars_per_day": round(bars_per_day, 1),
        "med_dp_usd_24_26": round(med_dp, 2),
        "mean_dp_usd_24_26": round(mean_dp, 2),
        "med_bps_24_26": round(med_bps, 2),
        "snr_vs_7usd": round(snr, 2),
        "be_wr_1_1_pct": round(be_1_1, 1),
        "be_wr_15_1_pct": round(be_15_1, 1),
        "vr2": vrs["vr2"],
        "vr4": vrs["vr4"],
        "vr8": vrs["vr8"],
        "ac1": round(ac1, 4),
        "ac2": round(ac2, 4),
    }


# ---------------------------------------------------------------------------
# Strictly Causal Technical Helpers & Archetype Signals
# ---------------------------------------------------------------------------
def compute_atr14(h: np.ndarray, l: np.ndarray, c: np.ndarray) -> np.ndarray:
    prev_c = np.empty_like(c)
    prev_c[0] = c[0]
    prev_c[1:] = c[:-1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr = pd.Series(tr, dtype=np.float64).ewm(alpha=1.0 / 14.0, adjust=False).mean().to_numpy(dtype=np.float64)
    return np.maximum(atr, np.maximum(c * 1e-5, 1e-3))


@njit(cache=False)
def _cusum_events_numba(lr: np.ndarray, h_arr: np.ndarray) -> np.ndarray:
    """AFML Ch. 2 symmetric CUSUM filter: returns +1 (pos break), -1 (neg break), 0."""
    n = len(lr)
    out = np.zeros(n, dtype=np.int8)
    s_pos = 0.0
    s_neg = 0.0
    for i in range(1, n):
        th = h_arr[i]
        if th <= 0.0 or np.isnan(th):
            continue
        r = lr[i]
        s_pos = max(0.0, s_pos + r)
        s_neg = min(0.0, s_neg + r)
        if s_pos > th:
            s_pos = 0.0
            out[i] = 1
        elif s_neg < -th:
            s_neg = 0.0
            out[i] = -1
    return out


def compute_archetype_signal(df: pd.DataFrame, arch: str) -> np.ndarray:
    """Return strictly causal int8 signal array (-1 / 0 / +1) for one primary archetype."""
    c = df["close"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    s_c = pd.Series(c, dtype=np.float64)
    s_h = pd.Series(h, dtype=np.float64)
    s_l = pd.Series(l, dtype=np.float64)
    n = len(c)

    if arch in ("Donchian_BO", "Donchian_Fade"):
        hi20 = s_h.rolling(20, min_periods=20).max().shift(1).to_numpy()
        lo20 = s_l.rolling(20, min_periods=20).min().shift(1).to_numpy()
        bo = np.where(c > hi20, 1, np.where(c < lo20, -1, 0)).astype(np.int8)
        bo[:25] = 0
        # Edge-trigger (fire on breakout bar, not continuously inside trend)
        prev = np.concatenate(([0], bo[:-1]))
        sig = np.where((bo != 0) & (bo != prev), bo, 0).astype(np.int8)
        return sig if arch == "Donchian_BO" else (-sig).astype(np.int8)

    if arch == "EMA_Trend_Pullback":
        e10 = s_c.ewm(span=10, adjust=False).mean().to_numpy()
        e20 = s_c.ewm(span=20, adjust=False).mean().to_numpy()
        e50 = s_c.ewm(span=50, adjust=False).mean().to_numpy()
        c_prev = np.concatenate(([c[0]], c[:-1]))
        e10_prev = np.concatenate(([e10[0]], e10[:-1]))
        long_m = (e20 > e50) & (c_prev < e10_prev) & (c > e10)
        short_m = (e20 < e50) & (c_prev > e10_prev) & (c < e10)
        sig = np.where(long_m, 1, np.where(short_m, -1, 0)).astype(np.int8)
        sig[:60] = 0
        return sig

    if arch == "VolSqueeze_BO":
        ma20 = s_c.rolling(20, min_periods=20).mean()
        sd20 = s_c.rolling(20, min_periods=20).std()
        bb_w = ((4.0 * sd20) / ma20.replace(0.0, np.nan)).fillna(0.0)
        bb_p25 = bb_w.rolling(200, min_periods=50).quantile(0.25).shift(1)
        in_sq = (bb_w < bb_p25).rolling(5, min_periods=1).max().fillna(0.0).to_numpy() > 0.5
        up = (ma20 + 1.5 * sd20).shift(1).to_numpy()
        dn = (ma20 - 1.5 * sd20).shift(1).to_numpy()
        sig = np.where(in_sq & (c > up), 1, np.where(in_sq & (c < dn), -1, 0)).astype(np.int8)
        sig[:210] = 0
        return sig

    if arch == "MeanRev_ZScore":
        atr = compute_atr14(h, l, c)
        e20 = s_c.ewm(span=20, adjust=False).mean().to_numpy()
        z = (c - e20) / atr
        abs_dc = s_c.diff().abs().fillna(0.0)
        er20 = ((s_c - s_c.shift(20)).abs() / abs_dc.rolling(20, min_periods=20).sum().replace(0.0, np.nan)).fillna(0.5).to_numpy()
        sig = np.where((er20 < 0.35) & (z < -2.2), 1, np.where((er20 < 0.35) & (z > 2.2), -1, 0)).astype(np.int8)
        sig[:40] = 0
        return sig

    if arch in ("CUSUM_Momentum", "CUSUM_Reversal"):
        lr = np.zeros(n, dtype=np.float64)
        lr[1:] = np.log(c[1:] / c[:-1])
        vol = pd.Series(lr).rolling(100, min_periods=30).std().shift(1).to_numpy(dtype=np.float64)
        h_arr = 2.0 * np.nan_to_num(vol, nan=1.0)
        ev = _cusum_events_numba(lr, h_arr)
        ev[:110] = 0
        return ev if arch == "CUSUM_Momentum" else (-ev).astype(np.int8)

    raise ValueError(f"Unknown archetype: {arch}")


# ---------------------------------------------------------------------------
# Pessimistic Sequential Triple-Barrier Simulator (SL ALWAYS BEFORE TP!)
# ---------------------------------------------------------------------------
@njit(cache=False)
def _sim_triple_barrier_seq(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    ts: np.ndarray,
    atr: np.ndarray,
    sig: np.ndarray,
    sl_mult: float,
    tp_mult: float,
    max_hold: int,
    use_fixed_cost: bool,
    ref_rt_cost: float,
    ref_price: float,
    min_rt_cost: float,
    lot_size: float,
):
    n = len(close)
    max_tr = n // 2 + 2
    e_idx = np.empty(max_tr, dtype=np.int64)
    x_idx = np.empty(max_tr, dtype=np.int64)
    side_out = np.empty(max_tr, dtype=np.int8)
    net_ret_out = np.empty(max_tr, dtype=np.float64)   # fraction (e.g. 0.005 = +0.5%)
    net_usd_out = np.empty(max_tr, dtype=np.float64)   # USD at lot_size
    reason_out = np.empty(max_tr, dtype=np.int8)       # 0=timeout, 1=TP, -1=SL

    nt = 0
    i = 0
    while i < n - 1:
        s = sig[i]
        if s == 0:
            i += 1
            continue
        atr_e = atr[i]
        entry_p = close[i]
        if atr_e <= 0.0 or entry_p <= 0.0:
            i += 1
            continue

        cost_rt = ref_rt_cost if use_fixed_cost else max(ref_rt_cost * (entry_p / ref_price), min_rt_cost)
        if s == 1:
            sl_p = entry_p - sl_mult * atr_e
            tp_p = entry_p + tp_mult * atr_e
        else:
            sl_p = entry_p + sl_mult * atr_e
            tp_p = entry_p - tp_mult * atr_e

        end_k = min(n - 1, i + max_hold)
        exit_p = close[end_k]
        exit_k = end_k
        reason = 0

        for k in range(i + 1, end_k + 1):
            hi = high[k]
            lo = low[k]
            if s == 1:
                if lo <= sl_p:
                    exit_p = sl_p
                    exit_k = k
                    reason = -1
                    break
                elif hi >= tp_p:
                    exit_p = tp_p
                    exit_k = k
                    reason = 1
                    break
            else:
                if hi >= sl_p:
                    exit_p = sl_p
                    exit_k = k
                    reason = -1
                    break
                elif lo <= tp_p:
                    exit_p = tp_p
                    exit_k = k
                    reason = 1
                    break

        raw_pts = (exit_p - entry_p) if s == 1 else (entry_p - exit_p)
        net_pts = raw_pts - cost_rt
        e_idx[nt] = i
        x_idx[nt] = exit_k
        side_out[nt] = s
        net_ret_out[nt] = net_pts / entry_p
        net_usd_out[nt] = net_pts * lot_size
        reason_out[nt] = reason
        nt += 1
        i = exit_k + 1  # strictly non-overlapping sequential execution!

    return e_idx[:nt], x_idx[:nt], side_out[:nt], net_ret_out[:nt], net_usd_out[:nt], reason_out[:nt]


def summarize_trades(
    net_ret: np.ndarray,
    net_usd: np.ndarray,
    sides: np.ndarray,
    span_years: float = 1.0,
) -> Dict[str, Any]:
    nt = len(net_ret)
    if nt == 0:
        return {
            "trades": 0, "wr_pct": 0.0, "pf": 0.0, "net_ret_pct": 0.0,
            "pnl_usd_001": 0.0, "max_dd_pct": 0.0, "sharpe_ann": 0.0,
            "long_pf": 0.0, "short_pf": 0.0,
        }
    wins = net_ret > 0.0
    gw = float(net_ret[wins].sum())
    gl = float(np.abs(net_ret[~wins]).sum())
    pf = (gw / gl) if gl > 1e-12 else (9.99 if gw > 0 else 0.0)

    eq = np.cumsum(net_ret) * 100.0
    peak = np.maximum.accumulate(np.concatenate(([0.0], eq)))[1:]
    max_dd = float(np.max(np.maximum(0.0, peak - eq))) if nt > 0 else 0.0

    tpy = nt / max(span_years, 0.1)
    sd = float(np.std(net_ret, ddof=1)) if nt > 2 else 0.0
    sharpe = (float(np.mean(net_ret)) / sd * math.sqrt(tpy)) if sd > 1e-12 else 0.0

    def _side_pf(mask: np.ndarray) -> float:
        r = net_ret[mask]
        if len(r) == 0:
            return 0.0
        w = float(r[r > 0].sum())
        l = float(np.abs(r[r <= 0]).sum())
        return round((w / l) if l > 1e-12 else (9.99 if w > 0 else 0.0), 3)

    return {
        "trades": int(nt),
        "wr_pct": round(float(wins.mean() * 100.0), 2),
        "pf": round(pf, 3),
        "net_ret_pct": round(float(net_ret.sum() * 100.0), 2),
        "pnl_usd_001": round(float(net_usd.sum()), 2),
        "max_dd_pct": round(max_dd, 2),
        "sharpe_ann": round(sharpe, 3),
        "long_pf": _side_pf(sides == 1),
        "short_pf": _side_pf(sides == -1),
    }


def compute_buy_hold_by_year(df: pd.DataFrame) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for yr in sorted(df["year"].unique()):
        sub = df[df["year"] == yr]["close"]
        if len(sub) >= 2:
            out[str(int(yr))] = round(float((sub.iloc[-1] / sub.iloc[0] - 1.0) * 100.0), 2)
    return out


# ---------------------------------------------------------------------------
# Main Stage 1 Runner
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    print("=" * 88)
    print("ALPHA LAB — STAGE 1: 4.8-YEAR (2022-2026) BTCUSD TIMEFRAME PHYSICS & ARCHETYPE SCREEN")
    print("=" * 88)

    # 1A: Physics Table for ALL timeframes
    physics_table: List[Dict[str, Any]] = []
    loaded_dfs: Dict[str, pd.DataFrame] = {}

    for tf in TIMEFRAMES_ORDER:
        tail_since = "2025-04-01" if tf == "1m" else None
        df = load_tf_df(tf, tail_since=tail_since)
        ph = compute_timeframe_physics(df, tf)
        physics_table.append(ph)
        if tf in SCREEN_TIMEFRAMES:
            loaded_dfs[tf] = df
        print(
            f"  [PHYS] {tf:10s} | n={ph['n_bars']:7,d} | med|dP|=${ph['med_dp_usd_24_26']:7.2f} "
            f"({ph['med_bps_24_26']:5.1f} bps) | SNR={ph['snr_vs_7usd']:6.2f}x | "
            f"BE(1:1/1.5:1)={ph['be_wr_1_1_pct']:4.1f}%/{ph['be_wr_15_1_pct']:4.1f}% | "
            f"VR(2/4/8)={ph['vr2']:.3f}/{ph['vr4']:.3f}/{ph['vr8']:.3f} | AC1={ph['ac1']:+.4f}"
        )

    bh_by_year = compute_buy_hold_by_year(loaded_dfs["1h"])
    print(f"\n[BUY & HOLD BTCUSD % by year]: {bh_by_year}\n")

    # 1B: Screen all (timeframe, archetype) pairs
    screen_results: List[Dict[str, Any]] = []
    for tf in SCREEN_TIMEFRAMES:
        df = loaded_dfs[tf]
        h = df["high"].to_numpy(dtype=np.float64)
        l = df["low"].to_numpy(dtype=np.float64)
        c = df["close"].to_numpy(dtype=np.float64)
        ts = df["ts"].to_numpy(dtype=np.int64)
        yrs = df["year"].to_numpy(dtype=np.int32)
        atr = compute_atr14(h, l, c)
        print(f"--- Screening {tf} ({len(df):,} bars) ---")

        for arch in ARCHETYPES:
            sl_m, tp_m, max_h = ARCH_BARRIERS[arch]
            sig = compute_archetype_signal(df, arch)
            ei, xi, sd, nret, nusd, rsn = _sim_triple_barrier_seq(
                h, l, c, ts, atr, sig, sl_m, tp_m, max_h,
                False, REF_RT_COST_USD, REF_PRICE, MIN_RT_COST_USD, LOT_SIZE,
            )
            e_yrs = yrs[ei]
            per_year: Dict[str, Any] = {}
            eval_years = [2023, 2024, 2025, 2026] if tf != "DollarBars" else [2024, 2025, 2026]
            if tf == "1m":
                eval_years = [2025, 2026]

            pos_yrs = 0
            for yr in eval_years:
                m = e_yrs == yr
                s_yr = summarize_trades(nret[m], nusd[m], sd[m], span_years=0.83 if yr == 2026 else 1.0)
                per_year[str(yr)] = s_yr
                if s_yr["net_ret_pct"] > 0.0 and s_yr["trades"] >= 10:
                    pos_yrs += 1

            # Fixed $7.00 RT check on 2024-2026 (strict IC Markets live parity!)
            _, _, sd_f, nr_f, nu_f, _ = _sim_triple_barrier_seq(
                h, l, c, ts, atr, sig, sl_m, tp_m, max_h,
                True, REF_RT_COST_USD, REF_PRICE, MIN_RT_COST_USD, LOT_SIZE,
            )
            m_24_26 = yrs[_sim_triple_barrier_seq(
                h, l, c, ts, atr, sig, sl_m, tp_m, max_h,
                True, REF_RT_COST_USD, REF_PRICE, MIN_RT_COST_USD, LOT_SIZE,
            )[0]] >= 2024
            s_24_26_fixed = summarize_trades(nr_f[m_24_26], nu_f[m_24_26], sd_f[m_24_26], span_years=2.83)

            # Ranking strictly on pre-2026 years (ZERO peek at 2026!)
            m_pre26 = e_yrs < 2026
            s_pre26 = summarize_trades(nret[m_pre26], nusd[m_pre26], sd[m_pre26], span_years=3.0 if tf not in ("1m", "DollarBars") else 1.5)
            m_all = e_yrs >= 2023 if tf != "DollarBars" else e_yrs >= 2024
            if tf == "1m":
                m_all = e_yrs >= 2025
            s_all = summarize_trades(nret[m_all], nusd[m_all], sd[m_all], span_years=len(eval_years))

            rec = {
                "tf": tf,
                "archetype": arch,
                "barriers": {"sl_mult": sl_m, "tp_mult": tp_m, "max_hold": max_h},
                "eval_years": eval_years,
                "pos_years": f"{pos_yrs}/{len(eval_years)}",
                "pos_years_num": int(pos_yrs),
                "pre2026": s_pre26,
                "oos_all": s_all,
                "fixed_7usd_2024_2026": s_24_26_fixed,
                "per_year": per_year,
            }
            screen_results.append(rec)
            print(
                f"  {arch:19s} | pre26 PF={s_pre26['pf']:.3f} ret={s_pre26['net_ret_pct']:+7.2f}% "
                f"| ALL PF={s_all['pf']:.3f} ret={s_all['net_ret_pct']:+7.2f}% ({s_all['trades']:5d}tr, Sh={s_all['sharpe_ann']:+.2f}) "
                f"| 24-26($7) ${s_24_26_fixed['pnl_usd_001']:+8.2f} | pos={pos_yrs}/{len(eval_years)}"
            )

    # Rank strictly on pre-2026 Sharpe (only pairs with >= 100 pre-2026 trades)
    rank_pool = [r for r in screen_results if r["pre2026"]["trades"] >= 100 and r["tf"] != "1m"]
    rank_pool.sort(key=lambda r: (r["pre2026"]["sharpe_ann"], r["pre2026"]["pf"]), reverse=True)

    # Select Top 4 diverse candidates for Stage 2 (guarantee intraday 5m/15m AND swing 1h/4h coverage!)
    selected: List[Dict[str, str]] = []
    seen = set()

    def _add_pick(r: Dict[str, Any], tag: str) -> None:
        key = (r["tf"], r["archetype"])
        if key not in seen:
            seen.add(key)
            selected.append({"tf": r["tf"], "archetype": r["archetype"], "reason": tag})

    # 1. Best intraday (5m or 15m)
    intra_pool = [r for r in rank_pool if r["tf"] in ("5m", "15m")]
    if intra_pool:
        _add_pick(intra_pool[0], "best_intraday_pre2026")
    # 2. Best swing (1h or 4h)
    swing_pool = [r for r in rank_pool if r["tf"] in ("1h", "4h")]
    if swing_pool:
        _add_pick(swing_pool[0], "best_swing_pre2026")
    # 3. Best DollarBars (if available)
    db_pool = [r for r in rank_pool if r["tf"] == "DollarBars"]
    if db_pool:
        _add_pick(db_pool[0], "best_dollarbars_pre2026")
    # 4. Fill remaining up to 4 (or 5 if DollarBars added) from overall top pre-2026
    for r in rank_pool:
        if len(selected) >= 4:
            break
        _add_pick(r, "top_overall_pre2026")

    print("\n" + "=" * 88)
    print("TOP 10 (Timeframe, Archetype) STRICTLY RANKED ON PRE-2026 (2022-2025):")
    for idx, r in enumerate(rank_pool[:10], 1):
        print(
            f"  #{idx:2d} {r['tf']:10s} {r['archetype']:19s} | pre26 Sh={r['pre2026']['sharpe_ann']:+.3f} "
            f"PF={r['pre2026']['pf']:.3f} ret={r['pre2026']['net_ret_pct']:+7.2f}% "
            f"| 2026blind PF={r['per_year'].get('2026', {}).get('pf', 0.0):.3f} ret={r['per_year'].get('2026', {}).get('net_ret_pct', 0.0):+6.2f}% "
            f"| pos={r['pos_years']}"
        )
    print(f"SELECTED FOR STAGE 2: {selected}")

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "cost_model": {
            "ref_rt_cost_usd": REF_RT_COST_USD,
            "ref_price": REF_PRICE,
            "min_rt_cost_usd": MIN_RT_COST_USD,
            "lot_size": LOT_SIZE,
        },
        "buy_and_hold_pct_by_year": bh_by_year,
        "timeframe_physics": physics_table,
        "screen_results": screen_results,
        "top10_pre2026": [
            {"tf": r["tf"], "archetype": r["archetype"], "pre2026": r["pre2026"], "y2026_blind": r["per_year"].get("2026", {}), "pos_years": r["pos_years"]}
            for r in rank_pool[:10]
        ],
        "selected_for_stage2": selected,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[DONE] Saved Stage 1 report to {OUT_JSON} ({report['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
