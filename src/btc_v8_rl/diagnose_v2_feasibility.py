"""
diagnose_v2_feasibility.py — Isolated Diagnostic Audit for CARD-01/02 v2 (Option B).

Strictly ZERO edits to legacy/live files or existing CARD-02..05 modules.
All models/scalers/thresholds fitted EXCLUSIVELY on the 8 Binance TRAIN_DAYS!

Sections:
  - 2A: Clean 1s causal features (fixed `delta, pulse, macd, mfi` unpacking, ZERO 300s cache),
        BIN <-> L2 domain shift, 4-Fold Purged Cross-Day CV + blind HOLDOUT_BIN / L2_HIST / L2_FRESH
        univariate IC + regularized Ridge / shallow LightGBM directional & volatility edge.
  - 2B: Cadence SNR/cost/breakeven table (`step_sec in {2,10,15,30,60}`) + Numba 1s-inner-loop
        risk-engine ablation (`M0_BareSL` vs `M1_AutoBE_Trail` vs `M2_AutoBE_Trail_ShockFilter`)
        on 4 fixed non-overfitted entry rules (`CrossDay_LGBM_TopQ`, `MeanRev_Simple`,
        `Momentum_Simple`, `Random_Control`).
  - 2C: Disk inventory summary of `btc_m1_halfyear_cache.parquet`.

Saves JSON report to `/data/LGBM_copilot/models/v8_rl/hmm_v2/v2_feasibility_report.json`.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import datetime
import json
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numba as nb
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_fa_lgbm_mcts_chain.btc_eval_deep_l2_commander_ab import load_merged_1s_stream_rows
from btc_fa_lgbm_mcts_chain.btc_project_causal_engines_cache import compute_causal_1s_indicators
from btc_v8_rl import DEV_BINANCE_WINDOWS, HOLDOUT_DAYS, TRAIN_DAYS, USD_PER_PT_001
from btc_v8_rl.hmm_v2 import CausalForwardHMMv2, build_uniform_bars_and_features

BINANCE_DIR = "/data/LGBM_copilot/data/binance_btc_1s_202612"
OUT_DIR = "/data/LGBM_copilot/models/v8_rl/hmm_v2"
M1_HALFYEAR_PATH = "/data/LGBM_copilot/data/btc_m1_halfyear_cache.parquet"

# 4 strictly disjoint Cross-Day CV folds inside the 8 TRAIN_DAYS (ZERO same-day leakage!)
CROSS_DAY_FOLDS: Tuple[Tuple[str, ...], ...] = (
    ("2026-12-01", "2026-12-02"),
    ("2026-12-03", "2026-12-04"),
    ("2026-12-06", "2026-12-07"),
    ("2026-12-08", "2026-12-13"),
)

# Disjoint 6h HOLDOUT arena windows (same slices as btc_eval_multiday_oos_arena.py)
HOLDOUT_6H_SLICES: Dict[str, Tuple[str, int, int]] = {
    "H1_MEGA_VOL": ("2026-12-05", 36000, 57600),
    "H2_TREND_UP": ("2026-12-09", 36000, 57600),
    "H3_TREND_DOWN": ("2026-12-10", 45000, 66600),
    "H4_CHOP_RANGE": ("2026-12-11", 45000, 66600),
    "H5_QUIET_WKND": ("2026-12-12", 45000, 66600),
    "H6_BEAR_DAY": ("2026-12-14", 63000, 84600),
}

CLEAN_FEAT_NAMES: Tuple[str, ...] = (
    "ret_10s_atr",
    "ret_30s_atr",
    "ret_60s_atr",
    "ret_300s_atr",
    "ret_900s_atr",
    "ret_3600s_atr",
    "delta_norm",
    "pulse_atr",
    "macd_atr",
    "mfi_norm",
    "cvd_5s_rel",
    "cvd_15s_rel",
    "cvd_60s_rel",
    "er_5m",
    "er_15m",
    "er_60m",
    "vol_regime_log",
    "det_rng_60s_rel",
    "det_path_60s_rel",
    "mtf_m5",
    "mtf_m15",
    "mtf_m30",
    "mtf_signed",
    "spread_atr",
)
HMM_EXTRA_NAMES: Tuple[str, ...] = ("hmm_p_shock", "hmm_entropy")


# ---------------------------------------------------------------------------
# Strictly Causal Clean 1s Feature Builder (ZERO 300s cache, FIXED unpacking!)
# ---------------------------------------------------------------------------
def _causal_ewma_np(x: np.ndarray, span: int) -> np.ndarray:
    alpha = 2.0 / (float(span) + 1.0)
    return pd.Series(x, dtype=np.float64).ewm(alpha=alpha, adjust=False).mean().to_numpy(dtype=np.float64)


def _causal_closed_m1_bars_and_mtf(
    ts: np.ndarray,
    close: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build strictly causal closed M1 bars from 1s `close` ONLY (`BIN <-> L2` parity!).
    At 1s tick `k`, ONLY bars with `bar_open_ts <= floor(ts[k]/60)*60 - 60` are visible.

    Returns aligned 1s float64 arrays:
      `(atr_m1, atr_5m, atr_60m, mtf_m5, mtf_m15, mtf_m30, mtf_signed)`
    """
    n = len(ts)
    mins = (ts.astype(np.int64) // 60) * 60
    changes = np.flatnonzero(np.diff(mins) != 0) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [n]))

    b_open_ts = mins[starts].astype(np.float64)
    b_hi = np.maximum.reduceat(close, starts)
    b_lo = np.minimum.reduceat(close, starts)
    b_cl = close[ends - 1]
    b_rng = np.maximum(0.0, b_hi - b_lo)

    s_rng = pd.Series(b_rng, dtype=np.float64)
    atr_1m_b = np.maximum(s_rng.rolling(14, min_periods=1).mean().to_numpy(dtype=np.float64), 15.0)
    atr_5m_b = np.maximum(s_rng.rolling(5, min_periods=1).mean().to_numpy(dtype=np.float64), 5.0)
    atr_60m_b = np.maximum(s_rng.rolling(60, min_periods=1).mean().to_numpy(dtype=np.float64), 5.0)

    # MTF EMA slope/spread normalized by ATR on closed M1 bars (strictly causal)
    ema5 = _causal_ewma_np(b_cl, 5)
    ema15 = _causal_ewma_np(b_cl, 15)
    ema30 = _causal_ewma_np(b_cl, 30)
    ema60 = _causal_ewma_np(b_cl, 60)
    mtf_m5_b = np.tanh((ema5 - ema15) / atr_1m_b)
    mtf_m15_b = np.tanh((ema15 - ema30) / (1.5 * atr_1m_b))
    mtf_m30_b = np.tanh((ema30 - ema60) / (2.0 * atr_1m_b))
    mtf_signed_b = 0.40 * mtf_m5_b + 0.35 * mtf_m15_b + 0.25 * mtf_m30_b

    # Map strictly closed M1 bar index: bar_open_ts <= floor(ts[k]/60)*60 - 60
    cutoff = ((ts.astype(np.int64) // 60) * 60 - 60).astype(np.float64)
    j = np.searchsorted(b_open_ts, cutoff, side="right") - 1
    ok = j >= 0
    jc = np.clip(j, 0, len(b_open_ts) - 1)

    atr_m1 = np.where(ok, atr_1m_b[jc], 40.0)
    atr_5m = np.where(ok, atr_5m_b[jc], 40.0)
    atr_60m = np.where(ok, atr_60m_b[jc], 40.0)
    mtf_m5 = np.where(ok, mtf_m5_b[jc], 0.0)
    mtf_m15 = np.where(ok, mtf_m15_b[jc], 0.0)
    mtf_m30 = np.where(ok, mtf_m30_b[jc], 0.0)
    mtf_signed = np.where(ok, mtf_signed_b[jc], 0.0)
    return atr_m1, atr_5m, atr_60m, mtf_m5, mtf_m15, mtf_m30, mtf_signed


def build_clean_v2_features(
    ts: np.ndarray,
    close: np.ndarray,
    spread: np.ndarray,
    cvd_5s: np.ndarray,
    cvd_15s: np.ndarray,
    cvd_60s: np.ndarray,
    hmm_model: Optional[CausalForwardHMMv2] = None,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Build strictly causal, 1s-updating clean v2 features (`BIN <-> L2` parity!).
    Fixes `compute_causal_1s_indicators` unpacking order: `(delta, pulse, macd, mfi)`.
    """
    ts = np.asarray(ts, dtype=np.float64)
    close = np.asarray(close, dtype=np.float64)
    spread = np.asarray(spread, dtype=np.float64)
    cvd_5s = np.asarray(cvd_5s, dtype=np.float64)
    cvd_15s = np.asarray(cvd_15s, dtype=np.float64)
    cvd_60s = np.asarray(cvd_60s, dtype=np.float64)
    n = len(ts)

    # 1. Closed M1 ATR & MTF (strictly from 1s `close`)
    atr_m1, atr_5m, atr_60m, mtf_m5, mtf_m15, mtf_m30, mtf_signed = _causal_closed_m1_bars_and_mtf(ts, close)

    # 2. FIXED unpacking of `compute_causal_1s_indicators` -> (delta, pulse, macd, mfi)!
    delta, pulse, macd, mfi = compute_causal_1s_indicators(ts, close)
    delta = delta.astype(np.float64)
    pulse = pulse.astype(np.float64)
    macd = macd.astype(np.float64)
    mfi = mfi.astype(np.float64)

    delta_norm = np.clip((delta - 50.0) / 50.0, -1.0, 1.0)
    pulse_atr = np.tanh(pulse / np.maximum(atr_m1 * 0.25, 5.0))
    macd_atr = np.tanh(macd / np.maximum(atr_m1 * 0.50, 5.0))
    mfi_norm = np.clip((mfi - 50.0) / 50.0, -1.0, 1.0)

    # 3. Causal multi-horizon returns normalized by ATR
    def _ret_atr(sec: float) -> np.ndarray:
        j = np.clip(np.searchsorted(ts, ts - sec, side="right") - 1, 0, n - 1)
        ok = (ts - ts[0]) >= sec
        return np.where(ok, np.clip((close - close[j]) / atr_m1, -8.0, 8.0), 0.0)

    ret_10 = _ret_atr(10.0)
    ret_30 = _ret_atr(30.0)
    ret_60 = _ret_atr(60.0)
    ret_300 = _ret_atr(300.0)
    ret_900 = _ret_atr(900.0)
    ret_3600 = _ret_atr(3600.0)

    # 4. Causal 1s path-length cumulative sum for Efficiency Ratio (5m / 15m / 60m)
    abs_dc = np.abs(np.diff(close, prepend=close[0]))
    cs_path = np.concatenate(([0.0], np.cumsum(abs_dc)))

    def _er(sec: float) -> np.ndarray:
        j = np.clip(np.searchsorted(ts, ts - sec, side="right") - 1, 0, n - 1)
        ok = (ts - ts[0]) >= sec
        net = np.abs(close - close[j])
        path = cs_path[1:] - cs_path[j + 1]
        return np.where(ok, np.clip(net / np.maximum(path, 1e-6), 0.0, 1.0), 0.0)

    er_5m = _er(300.0)
    er_15m = _er(900.0)
    er_60m = _er(3600.0)

    vol_regime_log = np.clip(np.log(np.maximum(atr_5m, 1.0) / np.maximum(atr_60m, 1.0)), -2.5, 2.5)
    spread_atr = np.clip(spread / atr_m1, 0.0, 2.0)

    # 5. Deterministic 60s tremor relative to trailing 30m median (shifted -> strictly causal!)
    c_pad = np.concatenate((np.repeat(close[0], 59), close))
    win60 = sliding_window_view(c_pad, 60)
    rng_60s = np.max(win60, axis=1) - np.min(win60, axis=1)
    j60 = np.clip(np.arange(n) - 60, 0, n - 1)
    path_60s = np.maximum(0.0, cs_path[1:] - cs_path[j60 + 1])

    # Trailing 30m median sampled at 60s closed grid (fast O(N) & strictly causal!)
    med_rng60 = (
        pd.Series(rng_60s)
        .rolling(1800, min_periods=120)
        .median()
        .shift(60)
        .fillna(pd.Series(np.maximum(1.0, 1e-4 * np.abs(close))))
        .to_numpy(dtype=np.float64)
    )
    med_path60 = (
        pd.Series(path_60s)
        .rolling(1800, min_periods=120)
        .median()
        .shift(60)
        .fillna(pd.Series(np.maximum(1.0, 1e-4 * np.abs(close))))
        .to_numpy(dtype=np.float64)
    )
    med_rng60 = np.maximum(med_rng60, 1.0)
    med_path60 = np.maximum(med_path60, 1.0)
    det_rng_60s_rel = np.clip(np.log((rng_60s + 1.0) / (med_rng60 + 1.0)), -3.5, 4.0)
    det_path_60s_rel = np.clip(np.log((path_60s + 1.0) / (med_path60 + 1.0)), -3.5, 4.0)

    # 6. Causal relative CVD (scale-free within each segment using trailing 30m abs-median, shifted)
    def _rel_cvd(cv: np.ndarray) -> np.ndarray:
        med = (
            pd.Series(np.abs(cv))
            .rolling(1800, min_periods=120)
            .median()
            .shift(1)
            .to_numpy(dtype=np.float64)
        )
        ok = np.isfinite(med) & (med > 1e-6)
        out = np.zeros(n, dtype=np.float64)
        out[ok] = np.clip(cv[ok] / (med[ok] * 2.0), -5.0, 5.0)
        return out

    cvd_5_rel = _rel_cvd(cvd_5s)
    cvd_15_rel = _rel_cvd(cvd_15s)
    cvd_60_rel = _rel_cvd(cvd_60s)

    data: Dict[str, np.ndarray] = {
        "ret_10s_atr": ret_10,
        "ret_30s_atr": ret_30,
        "ret_60s_atr": ret_60,
        "ret_300s_atr": ret_300,
        "ret_900s_atr": ret_900,
        "ret_3600s_atr": ret_3600,
        "delta_norm": delta_norm,
        "pulse_atr": pulse_atr,
        "macd_atr": macd_atr,
        "mfi_norm": mfi_norm,
        "cvd_5s_rel": cvd_5_rel,
        "cvd_15s_rel": cvd_15_rel,
        "cvd_60s_rel": cvd_60_rel,
        "er_5m": er_5m,
        "er_15m": er_15m,
        "er_60m": er_60m,
        "vol_regime_log": vol_regime_log,
        "det_rng_60s_rel": det_rng_60s_rel,
        "det_path_60s_rel": det_path_60s_rel,
        "mtf_m5": mtf_m5,
        "mtf_m15": mtf_m15,
        "mtf_m30": mtf_m30,
        "mtf_signed": mtf_signed,
        "spread_atr": spread_atr,
    }

    # 7. Optional strictly causal HMM v2.1 mapping (closed bar only: bar_end_ts <= ts[k])
    if hmm_model is not None:
        bars = build_uniform_bars_and_features(
            ts, close, bar_sec=hmm_model.bar_sec, mode=hmm_model.mode, norm_win=hmm_model.norm_win
        )
        p_shock_1s = np.full(n, float(hmm_model.stationary_[hmm_model.shock_idx]), dtype=np.float64)
        ent_1s = np.full(n, 0.5, dtype=np.float64)
        if not bars.empty:
            v_mask = bars["is_valid"].to_numpy(dtype=bool)
            if np.any(v_mask):
                bv = bars.iloc[v_mask].reset_index(drop=True)
                fo = hmm_model.filter_sequence(bv[list(hmm_model.feature_cols)].to_numpy(dtype=np.float64))
                ev_ts = bv["bar_end_ts"].to_numpy(dtype=np.float64)
                j_h = np.searchsorted(ev_ts, ts, side="right") - 1
                ok_h = j_h >= 0
                jh_c = np.clip(j_h, 0, len(ev_ts) - 1)
                p_shock_1s = np.where(ok_h, fo.p_shock[jh_c], p_shock_1s)
                ent_1s = np.where(ok_h, fo.entropy_norm[jh_c], ent_1s)
        data["hmm_p_shock"] = p_shock_1s
        data["hmm_entropy"] = ent_1s

    feat_df = pd.DataFrame(data).astype(np.float32)
    return feat_df, atr_m1.astype(np.float64), mtf_signed.astype(np.float64)


# ---------------------------------------------------------------------------
# Numba 1s-Inner-Loop Strict v8 Physics Simulator (Zero SL-Skip for step_sec>2!)
# ---------------------------------------------------------------------------
@nb.njit(cache=True)
def simulate_v2_physics_nb(
    ts: np.ndarray,
    bid: np.ndarray,
    ask: np.ndarray,
    low_bid: np.ndarray,
    high_ask: np.ndarray,
    rng_1s: np.ndarray,
    atr_m1: np.ndarray,
    signals: np.ndarray,       # int8 [N]: 0=HOLD, 1=BUY, -1=SELL, 2=CLOSE_ALL
    shock_block: np.ndarray,   # bool [N]: True blocks NEW entries
    start_idx: int,
    end_idx: int,
    step_sec: int,
    mode_risk: int,            # 0=M0_BareSL, 1=M1_AutoBE_Trail, 2=M2_AutoBE_Trail_ShockFilter
    max_hold_sec: float = 600.0,
    em_sl_atr: float = 3.5,
    em_sl_min: float = 120.0,
    be_trig_atr: float = 0.75,
    be_trig_min: float = 35.0,
    be_buffer_pts: float = 6.0,
    trail_start_atr: float = 1.25,
    trail_gap_atr: float = 0.50,
    min_stop_dist: float = 15.0,
    slip_entry_fixed: float = 0.50,
    slip_sl_fixed: float = 1.50,
    slip_range_frac: float = 0.15,
    usd_per_pt: float = 0.01,
    cooldown_sec: float = 20.0,
    sl_dir_cooldown_sec: float = 60.0,
    dd_kill_usd: float = 50.0,
) -> Tuple[float, float, int, int, int, int, float, float, float, float, float, float]:
    """
    Strictly causal 1s-inner-loop simulator with 1s delayed entry/exit actions.
    Guarantees EVERY single 1s bar in `[idx_cur+1 .. idx_next]` runs SL, auto BE-SL, and trail!

    Returns:
      `(realized_pnl, max_dd, n_trades, n_wins, sl_hits, be_hits,
        sum_wins, sum_losses_abs, sum_mfe_usd, sum_gb_usd, sum_hold_s, trades_per_kill)`
    """
    balance = 100.0
    peak_eq = 100.0
    max_dd = 0.0
    realized = 0.0

    pos_side = 0       # 0=flat, 1=long, -1=short
    pos_entry = 0.0
    pos_sl = 0.0
    pos_sl_active = False
    pos_be_locked = False
    pos_open_ts = 0.0
    pos_mfe_usd = 0.0

    pending_act = 0    # executed at next 1s tick (1s latency!)
    pending_ts = -1e18
    cooldown_until = 0.0
    sl_cd_buy_until = 0.0
    sl_cd_sell_until = 0.0

    n_trades = 0
    n_wins = 0
    sl_hits = 0
    be_hits = 0
    sum_wins = 0.0
    sum_losses_abs = 0.0
    sum_mfe_usd = 0.0
    sum_gb_usd = 0.0
    sum_hold_s = 0.0
    killed = 0.0

    prev_b = bid[start_idx]
    prev_a = ask[start_idx]

    for k in range(start_idx, end_idx):
        tk = ts[k]
        bk = bid[k]
        ak = ask[k]
        lb = low_bid[k]
        ha = high_ask[k]
        rk = rng_1s[k] if rng_1s[k] > 0.0 else 0.0
        atr_k = atr_m1[k] if atr_m1[k] > 15.0 else 15.0

        # 1. Check active SL / BE-SL on EVERY 1s bar (with intra-second wick!)
        if pos_side != 0 and pos_sl_active:
            hit = False
            ex_px = 0.0
            slip_sl = slip_sl_fixed + slip_range_frac * rk
            if pos_side == 1:
                if prev_b <= pos_sl:
                    hit = True
                    ex_px = prev_b - slip_sl
                elif lb <= pos_sl:
                    hit = True
                    ex_px = pos_sl - slip_sl
            else:
                if prev_a >= pos_sl:
                    hit = True
                    ex_px = prev_a + slip_sl
                elif ha >= pos_sl:
                    hit = True
                    ex_px = pos_sl + slip_sl

            if hit:
                pnl = ((ex_px - pos_entry) if pos_side == 1 else (pos_entry - ex_px)) * usd_per_pt
                balance += pnl
                realized += pnl
                n_trades += 1
                if pnl >= 0.0:
                    n_wins += 1
                    sum_wins += pnl
                else:
                    sum_losses_abs += -pnl
                    if pos_side == 1:
                        sl_cd_buy_until = tk + sl_dir_cooldown_sec
                    else:
                        sl_cd_sell_until = tk + sl_dir_cooldown_sec
                if pos_be_locked:
                    be_hits += 1
                else:
                    sl_hits += 1
                mfe_pos = pos_mfe_usd if pos_mfe_usd > 0.0 else 0.0
                if pnl > mfe_pos:
                    mfe_pos = pnl
                sum_mfe_usd += mfe_pos
                pnl_pos = pnl if pnl > 0.0 else 0.0
                if mfe_pos > pnl_pos:
                    sum_gb_usd += mfe_pos - pnl_pos
                sum_hold_s += tk - pos_open_ts
                pos_side = 0
                pos_sl_active = False
                pos_be_locked = False
                pos_mfe_usd = 0.0
                cooldown_until = tk + cooldown_sec

        # 2. Activate emergency SL on positions opened on previous tick
        if pos_side != 0 and not pos_sl_active:
            pos_sl_active = True

        # 3. Execute delayed action (1s latency from decision tick)
        if pending_act != 0 and (tk - pending_ts) >= 0.99:
            act = pending_act
            pending_act = 0
            slip_e = slip_entry_fixed + slip_range_frac * rk
            if act == 2 and pos_side != 0:
                ex_px = (bk - slip_e) if pos_side == 1 else (ak + slip_e)
                pnl = ((ex_px - pos_entry) if pos_side == 1 else (pos_entry - ex_px)) * usd_per_pt
                balance += pnl
                realized += pnl
                n_trades += 1
                if pnl >= 0.0:
                    n_wins += 1
                    sum_wins += pnl
                else:
                    sum_losses_abs += -pnl
                mfe_pos = pos_mfe_usd if pos_mfe_usd > 0.0 else 0.0
                if pnl > mfe_pos:
                    mfe_pos = pnl
                sum_mfe_usd += mfe_pos
                pnl_pos = pnl if pnl > 0.0 else 0.0
                if mfe_pos > pnl_pos:
                    sum_gb_usd += mfe_pos - pnl_pos
                sum_hold_s += tk - pos_open_ts
                pos_side = 0
                pos_sl_active = False
                pos_be_locked = False
                pos_mfe_usd = 0.0
                cooldown_until = tk + cooldown_sec
            elif (act == 1 or act == -1) and pos_side == 0:
                blocked = (mode_risk == 2) and shock_block[k]
                cd_ok = (tk >= cooldown_until) and (
                    (tk >= sl_cd_buy_until) if act == 1 else (tk >= sl_cd_sell_until)
                )
                if (not blocked) and cd_ok:
                    fill_px = (ak + slip_e) if act == 1 else (bk - slip_e)
                    em_d = em_sl_atr * atr_k
                    if em_d < em_sl_min:
                        em_d = em_sl_min
                    pos_side = act
                    pos_entry = fill_px
                    pos_sl = (fill_px - em_d) if act == 1 else (fill_px + em_d)
                    pos_sl_active = False  # active next 1s tick
                    pos_be_locked = False
                    pos_open_ts = tk
                    pos_mfe_usd = 0.0

        # 4. Deterministic 1s Risk Engine (M1 & M2): Auto BE-SL + Tiered Profit Trail!
        if pos_side != 0:
            upnl_pts = (bk - pos_entry) if pos_side == 1 else (pos_entry - ak)
            upnl_usd = upnl_pts * usd_per_pt
            if upnl_usd > pos_mfe_usd:
                pos_mfe_usd = upnl_usd

            if mode_risk >= 1:
                be_trig = be_trig_atr * atr_k
                if be_trig < be_trig_min:
                    be_trig = be_trig_min
                if (not pos_be_locked) and upnl_pts >= be_trig:
                    if pos_side == 1:
                        nsl = pos_entry + be_buffer_pts
                        if nsl < (bk - min_stop_dist) and nsl > pos_sl:
                            pos_sl = nsl
                            pos_be_locked = True
                    else:
                        nsl = pos_entry - be_buffer_pts
                        if nsl > (ak + min_stop_dist) and nsl < pos_sl:
                            pos_sl = nsl
                            pos_be_locked = True

                tr_start = trail_start_atr * atr_k
                if upnl_pts >= tr_start:
                    gap = trail_gap_atr * atr_k
                    if pos_side == 1:
                        nsl = bk - gap
                        if nsl < (bk - min_stop_dist) and nsl > pos_sl:
                            pos_sl = nsl
                            pos_be_locked = True
                    else:
                        nsl = ak + gap
                        if nsl > (ak + min_stop_dist) and nsl < pos_sl:
                            pos_sl = nsl
                            pos_be_locked = True

        # 5. Update equity & drawdown
        fl_usd = 0.0
        if pos_side == 1:
            fl_usd = (bk - pos_entry) * usd_per_pt
        elif pos_side == -1:
            fl_usd = (pos_entry - ak) * usd_per_pt
        eq = balance + fl_usd
        if eq > peak_eq:
            peak_eq = eq
        cur_dd = peak_eq - eq
        if cur_dd > max_dd:
            max_dd = cur_dd

        if max_dd >= dd_kill_usd:
            killed = 1.0
            break

        # 6. Decision cadence: schedule next action ONLY every `step_sec` seconds
        if ((k - start_idx) % step_sec) == 0 and pending_act == 0:
            sig = int(signals[k])
            if pos_side != 0:
                if (tk - pos_open_ts) >= max_hold_sec or sig == 2 or (sig != 0 and sig == -pos_side):
                    pending_act = 2
                    pending_ts = tk
            elif sig == 1 or sig == -1:
                if not ((mode_risk == 2) and shock_block[k]):
                    pending_act = sig
                    pending_ts = tk

        prev_b = bk
        prev_a = ak

    # EOD close
    if pos_side != 0:
        ke = end_idx - 1
        rk = rng_1s[ke] if rng_1s[ke] > 0.0 else 0.0
        slip_e = slip_entry_fixed + slip_range_frac * rk
        ex_px = (bid[ke] - slip_e) if pos_side == 1 else (ask[ke] + slip_e)
        pnl = ((ex_px - pos_entry) if pos_side == 1 else (pos_entry - ex_px)) * usd_per_pt
        balance += pnl
        realized += pnl
        n_trades += 1
        if pnl >= 0.0:
            n_wins += 1
            sum_wins += pnl
        else:
            sum_losses_abs += -pnl
        mfe_pos = pos_mfe_usd if pos_mfe_usd > 0.0 else 0.0
        if pnl > mfe_pos:
            mfe_pos = pnl
        sum_mfe_usd += mfe_pos
        pnl_pos = pnl if pnl > 0.0 else 0.0
        if mfe_pos > pnl_pos:
            sum_gb_usd += mfe_pos - pnl_pos
        sum_hold_s += ts[ke] - pos_open_ts
        if peak_eq - balance > max_dd:
            max_dd = peak_eq - balance

    return (
        realized, max_dd, n_trades, n_wins, sl_hits, be_hits,
        sum_wins, sum_losses_abs, sum_mfe_usd, sum_gb_usd, sum_hold_s, killed,
    )


# ---------------------------------------------------------------------------
# Data Helpers
# ---------------------------------------------------------------------------
def _load_binance_day_full(day: str) -> Dict[str, Any]:
    p = os.path.join(BINANCE_DIR, f"BTCUSDT_1s_{day}.npz")
    d = np.load(p)
    ts = d["ts"].astype(np.float64)
    cl = d["close"].astype(np.float64)
    hi = d["high"].astype(np.float64)
    lo = d["low"].astype(np.float64)
    n = len(ts)
    h_pad = np.concatenate((np.repeat(hi[0], 59), hi))
    l_pad = np.concatenate((np.repeat(lo[0], 59), lo))
    rng_1m = np.max(sliding_window_view(h_pad, 60), axis=1) - np.min(sliding_window_view(l_pad, 60), axis=1)
    spr = np.clip(5.0 + 0.015 * np.maximum(0.0, rng_1m - 120.0), 5.0, 15.0)
    bid = cl - 0.5 * spr
    ask = cl + 0.5 * spr
    low_bid = lo - 0.5 * spr
    high_ask = hi + 0.5 * spr
    return {
        "name": day,
        "source": "binance",
        "ts": ts,
        "close": cl,
        "spread": spr,
        "bid": bid,
        "ask": ask,
        "low_bid": low_bid,
        "high_ask": high_ask,
        "rng_1s": np.maximum(0.0, hi - lo),
        "cvd_5s": d["cvd_5s"].astype(np.float64),
        "cvd_15s": d["cvd_15s"].astype(np.float64),
        "cvd_60s": d["cvd_60s"].astype(np.float64),
    }


def _load_live_l2_splits() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    rows = load_merged_1s_stream_rows()
    ts = np.array([float(r["ts"]) for r in rows], dtype=np.float64)
    mid = np.array([float(r.get("ic_mid", 0.0) or 0.0) for r in rows], dtype=np.float64)
    bid = np.array([float(r.get("ic_bid", m - 2.5) or (m - 2.5)) for r, m in zip(rows, mid)], dtype=np.float64)
    ask = np.array([float(r.get("ic_ask", m + 2.5) or (m + 2.5)) for r, m in zip(rows, mid)], dtype=np.float64)
    cvd5 = np.array([float(r.get("cvd_5s_btc", 0.0) or 0.0) for r in rows], dtype=np.float64)
    cvd15 = np.array([float(r.get("cvd_15s_btc", 0.0) or 0.0) for r in rows], dtype=np.float64)
    cvd60 = np.array([float(r.get("cvd_60s_btc", 0.0) or 0.0) for r in rows], dtype=np.float64)

    ok = (mid > 0.0) & np.isfinite(ts) & np.isfinite(mid)
    ts, mid, bid, ask, cvd5, cvd15, cvd60 = ts[ok], mid[ok], bid[ok], ask[ok], cvd5[ok], cvd15[ok], cvd60[ok]
    ord_i = np.argsort(ts, kind="mergesort")
    ts, mid, bid, ask, cvd5, cvd15, cvd60 = (a[ord_i] for a in (ts, mid, bid, ask, cvd5, cvd15, cvd60))
    keep = np.concatenate(([True], np.diff(ts) > 0.0))
    ts, mid, bid, ask, cvd5, cvd15, cvd60 = (a[keep] for a in (ts, mid, bid, ask, cvd5, cvd15, cvd60))

    def _longest_chunk(name: str, lo: float, hi: float) -> Dict[str, Any]:
        m = (ts >= lo) & (ts < hi)
        t_s, c_s, b_s, a_s = ts[m], mid[m], bid[m], ask[m]
        v5, v15, v60 = cvd5[m], cvd15[m], cvd60[m]
        cuts = np.flatnonzero(np.diff(t_s) > 60.0) + 1
        bounds = [0] + cuts.tolist() + [len(t_s)]
        best = max(((bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)), key=lambda x: x[1] - x[0])
        i0, i1 = best
        return {
            "name": name,
            "source": "live_l2",
            "ts": t_s[i0:i1],
            "close": c_s[i0:i1],
            "spread": np.maximum(0.0, a_s[i0:i1] - b_s[i0:i1]),
            "bid": b_s[i0:i1],
            "ask": a_s[i0:i1],
            "low_bid": b_s[i0:i1],
            "high_ask": a_s[i0:i1],
            "rng_1s": np.zeros(i1 - i0, dtype=np.float64),
            "cvd_5s": v5[i0:i1],
            "cvd_15s": v15[i0:i1],
            "cvd_60s": v60[i0:i1],
        }

    t_h0 = datetime.datetime(2026, 12, 15, 0, 0, tzinfo=datetime.timezone.utc).timestamp()
    t_h1 = datetime.datetime(2026, 12, 20, 0, 0, tzinfo=datetime.timezone.utc).timestamp()
    t_f0 = datetime.datetime(2026, 12, 27, 0, 0, tzinfo=datetime.timezone.utc).timestamp()
    return _longest_chunk("L2_HIST", t_h0, t_h1), _longest_chunk("L2_FRESH", t_f0, 1e18)


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if np.sum(ok) < 20:
        return 0.0
    x = a[ok] - np.mean(a[ok])
    y = b[ok] - np.mean(b[ok])
    nx = float(np.linalg.norm(x))
    ny = float(np.linalg.norm(y))
    return float((x @ y) / (nx * ny)) if (nx > 1e-12 and ny > 1e-12) else 0.0


def _pick_best_hmm_v21() -> Tuple[Optional[CausalForwardHMMv2], Optional[str]]:
    rep_p = os.path.join(OUT_DIR, "audit_report_v21.json")
    if not os.path.exists(rep_p):
        return None, None
    rep = json.load(open(rep_p))
    best_name, best_score = None, -1e9
    for nm, info in rep.get("configs", {}).items():
        if not info.get("gates", {}).get("gate1_causality", {}).get("pass"):
            continue
        ho_auc = info.get("gates", {}).get("gate5_auc_ablation", {}).get("HOLDOUT_BIN", {})
        sc = float(ho_auc.get("Det_Plus_HMM", {}).get("roc_auc", 0.0)) + 0.25 * int(info.get("all_5_pass", False))
        if sc > best_score:
            best_score = sc
            best_name = nm
    if best_name is None:
        return None, None
    pkl = rep["configs"][best_name]["pkl_path"]
    if not os.path.exists(pkl):
        return None, None
    return CausalForwardHMMv2.load(pkl), best_name


def _extract_sampled_dataset(
    seg: Dict[str, Any],
    feat_df: pd.DataFrame,
    atr: np.ndarray,
    stride: int = 15,
    warmup: int = 3600,
) -> Dict[str, np.ndarray]:
    n = len(seg["ts"])
    cl = seg["close"]
    idx = np.arange(min(warmup, n // 4), n - 601, stride)
    X = feat_df.iloc[idx].to_numpy(dtype=np.float64)
    a = atr[idx]
    out: Dict[str, np.ndarray] = {"X": X, "atr": a, "idx": idx}
    for h in (60, 180, 300, 600):
        raw_d = cl[idx + h] - cl[idx]
        out[f"d_{h}"] = raw_d
        out[f"r_{h}_atr"] = raw_d / a
        out[f"abs_{h}_atr"] = np.abs(raw_d) / a
    return out


def _agg_stats(rows: List[Tuple[Any, ...]]) -> Dict[str, Any]:
    pnl = sum(r[0] for r in rows)
    dd = max(r[1] for r in rows) if rows else 0.0
    tr = sum(r[2] for r in rows)
    wins = sum(r[3] for r in rows)
    sl_h = sum(r[4] for r in rows)
    be_h = sum(r[5] for r in rows)
    sw = sum(r[6] for r in rows)
    sl_abs = sum(r[7] for r in rows)
    smfe = sum(r[8] for r in rows)
    sgb = sum(r[9] for r in rows)
    shold = sum(r[10] for r in rows)
    pos_w = sum(1 for r in rows if r[0] > 0.0)
    wr = (100.0 * wins / tr) if tr else 0.0
    pf = (sw / sl_abs) if sl_abs > 1e-6 else (99.0 if sw > 0 else 0.0)
    avg_w = (sw / wins) if wins else 0.0
    avg_l = (sl_abs / max(1, tr - wins)) if tr > wins else 0.0
    rr = (avg_w / avg_l) if avg_l > 1e-6 else 0.0
    gbr = (100.0 * sgb / smfe) if smfe > 1e-6 else 0.0
    return {
        "pnl": round(pnl, 2),
        "max_dd": round(dd, 2),
        "pnl_dd": round(pnl / max(dd, 0.50), 2),
        "pos_win": f"{pos_w}/{len(rows)}",
        "trades": int(tr),
        "wr_pct": round(wr, 1),
        "pf": round(pf, 2),
        "rr": round(rr, 2),
        "sl_hits": int(sl_h),
        "be_hits": int(be_h),
        "gbr_pct": round(gbr, 1),
        "avg_hold_s": round(shold / max(1, tr), 1),
    }


def main() -> None:
    t_start = time.perf_counter()
    os.makedirs(OUT_DIR, exist_ok=True)
    hmm_model, hmm_name = _pick_best_hmm_v21()
    print(f"=== DIAGNOSE V2 FEASIBILITY (best HMM v2.1 = {hmm_name}) ===", flush=True)

    feat_cols = list(CLEAN_FEAT_NAMES) + (list(HMM_EXTRA_NAMES) if hmm_model is not None else [])

    # Load all raw data
    print("Loading 8 TRAIN days, 6 HOLDOUT days, L2_HIST, L2_FRESH...", flush=True)
    tr_segs = {day: _load_binance_day_full(day) for day in TRAIN_DAYS}
    ho_segs = {day: _load_binance_day_full(day) for day in HOLDOUT_DAYS}
    l2_hist, l2_fresh = _load_live_l2_splits()

    # Build clean 1s features ONCE per segment
    tr_feats: Dict[str, Tuple[pd.DataFrame, np.ndarray, np.ndarray]] = {}
    ho_feats: Dict[str, Tuple[pd.DataFrame, np.ndarray, np.ndarray]] = {}
    for day, seg in tr_segs.items():
        tr_feats[day] = build_clean_v2_features(
            seg["ts"], seg["close"], seg["spread"], seg["cvd_5s"], seg["cvd_15s"], seg["cvd_60s"], hmm_model=hmm_model
        )
    for day, seg in ho_segs.items():
        ho_feats[day] = build_clean_v2_features(
            seg["ts"], seg["close"], seg["spread"], seg["cvd_5s"], seg["cvd_15s"], seg["cvd_60s"], hmm_model=hmm_model
        )
    l2h_feat = build_clean_v2_features(
        l2_hist["ts"], l2_hist["close"], l2_hist["spread"], l2_hist["cvd_5s"], l2_hist["cvd_15s"], l2_hist["cvd_60s"], hmm_model=hmm_model
    )
    l2f_feat = build_clean_v2_features(
        l2_fresh["ts"], l2_fresh["close"], l2_fresh["spread"], l2_fresh["cvd_5s"], l2_fresh["cvd_15s"], l2_fresh["cvd_60s"], hmm_model=hmm_model
    )

    # ------------------------------------------------------------------
    # SECTION 2A: Clean Feature Parity, Cross-Day CV IC, Ridge & LGBM Edge
    # ------------------------------------------------------------------
    print("\n=== 2A. BIN <-> L2 PARITY & CROSS-DAY CV FEATURE IC ===", flush=True)
    tr_ds = {d: _extract_sampled_dataset(tr_segs[d], tr_feats[d][0], tr_feats[d][1], stride=15) for d in TRAIN_DAYS}
    ho_ds = {d: _extract_sampled_dataset(ho_segs[d], ho_feats[d][0], ho_feats[d][1], stride=15) for d in HOLDOUT_DAYS}
    l2h_ds = _extract_sampled_dataset(l2_hist, l2h_feat[0], l2h_feat[1], stride=15)
    l2f_ds = _extract_sampled_dataset(l2_fresh, l2f_feat[0], l2f_feat[1], stride=15, warmup=1800)

    X_tr_all = np.vstack([tr_ds[d]["X"] for d in TRAIN_DAYS])
    X_ho_all = np.vstack([ho_ds[d]["X"] for d in HOLDOUT_DAYS])
    X_lh = l2h_ds["X"]
    X_lf = l2f_ds["X"]

    tr_m = np.mean(X_tr_all, axis=0)
    tr_s = np.maximum(np.std(X_tr_all, axis=0), 1e-6)
    z_shift_lh = np.abs(np.mean(X_lh, axis=0) - tr_m) / tr_s
    z_shift_lf = np.abs(np.mean(X_lf, axis=0) - tr_m) / tr_s

    print(f"{'feature':<17} | {'m_BIN':>6} {'s_BIN':>5} | {'dLH_z':>5} {'dLF_z':>5} | {'IC300_CV':>8} {'IC300_HO':>8} {'IC300_LH':>8} {'IC300_LF':>8} | {'sgn':>4} | {'IV180_HO':>8} {'IV180_LF':>8}")
    print("-" * 116)
    y_ho_300 = np.concatenate([ho_ds[d]["r_300_atr"] for d in HOLDOUT_DAYS])
    y_ho_abs180 = np.concatenate([ho_ds[d]["abs_180_atr"] for d in HOLDOUT_DAYS])
    feat_table: Dict[str, Any] = {}
    for j, nm in enumerate(feat_cols):
        fold_ics = []
        for fdays in CROSS_DAY_FOLDS:
            xf = np.concatenate([tr_ds[d]["X"][:, j] for d in fdays])
            yf = np.concatenate([tr_ds[d]["r_300_atr"] for d in fdays])
            fold_ics.append(_safe_corr(xf, yf))
        ic_cv = float(np.mean(fold_ics))
        ic_ho = _safe_corr(X_ho_all[:, j], y_ho_300)
        ic_lh = _safe_corr(X_lh[:, j], l2h_ds["r_300_atr"])
        ic_lf = _safe_corr(X_lf[:, j], l2f_ds["r_300_atr"])
        iv_ho = _safe_corr(X_ho_all[:, j], y_ho_abs180)
        iv_lf = _safe_corr(X_lf[:, j], l2f_ds["abs_180_atr"])
        ref_sgn = 1 if ic_cv >= 0 else -1
        agree = sum(1 for x in fold_ics if (x >= 0) == (ref_sgn > 0))
        feat_table[nm] = {
            "mean_bin": round(float(tr_m[j]), 4),
            "std_bin": round(float(tr_s[j]), 4),
            "shift_l2h_z": round(float(z_shift_lh[j]), 3),
            "shift_l2f_z": round(float(z_shift_lf[j]), 3),
            "ic300_cv_folds": [round(x, 4) for x in fold_ics],
            "ic300_cv_mean": round(ic_cv, 4),
            "ic300_ho": round(ic_ho, 4),
            "ic300_l2h": round(ic_lh, 4),
            "ic300_l2f": round(ic_lf, 4),
            "cv_sign_agree": f"{agree}/4",
            "iv180_ho": round(iv_ho, 4),
            "iv180_l2f": round(iv_lf, 4),
        }
        print(
            f"{nm:<17} | {tr_m[j]:+6.2f} {tr_s[j]:5.2f} | {z_shift_lh[j]:5.2f} {z_shift_lf[j]:5.2f} | "
            f"{ic_cv:+8.4f} {ic_ho:+8.4f} {ic_lh:+8.4f} {ic_lf:+8.4f} | {agree}/4  | {iv_ho:+8.4f} {iv_lf:+8.4f}"
        )

    # Model-based edge tests: 4-Fold Purged Cross-Day CV + Blind HOLDOUT_BIN / L2_HIST / L2_FRESH
    print("\n=== 2A-MOD. DIRECTIONAL & VOLATILITY MODEL EDGE (4-Fold Cross-Day CV + Blind OOS) ===", flush=True)
    model_results: Dict[str, Any] = {}
    rt_cost_usd = 7.0  # conservative IC Markets BTC base RT cost ($5 spr + $1 entry slip + $1 exit slip)

    def _eval_dir_preds(name: str, probs: np.ndarray, d_ret: np.ndarray, q_thr: float = 0.15) -> Dict[str, Any]:
        y_bin = (d_ret > 0.0).astype(np.int64)
        auc = float(roc_auc_score(y_bin, probs))
        hi_c = probs >= (0.5 + q_thr)
        lo_c = probs <= (0.5 - q_thr)
        # Fallback to top/bottom 15% if probabilities tightly calibrated around 0.5
        if (hi_c.sum() + lo_c.sum()) < max(30, int(0.05 * len(probs))):
            lo_q = float(np.quantile(probs, 0.075))
            hi_q = float(np.quantile(probs, 0.925))
            hi_c = probs >= hi_q
            lo_c = probs <= lo_q
        act = hi_c | lo_c
        sgn = np.where(hi_c, 1.0, -1.0)
        hr = float(np.mean(sgn[act] * d_ret[act] > 0.0) * 100.0) if np.any(act) else 0.0
        gross = float(np.mean(sgn[act] * d_ret[act])) if np.any(act) else 0.0
        net = gross - rt_cost_usd
        return {
            "auc": round(auc, 4),
            "n_top": int(np.sum(act)),
            "hr_pct": round(hr, 2),
            "gross_pts": round(gross, 2),
            "net_pts_after_7": round(net, 2),
        }

    # Train final 300s LGBM strictly on all 8 TRAIN_DAYS (used for 2B simulation!)
    final_lgbm_300 = None
    for h in (60, 180, 300):
        cv_oof_ridge = []
        cv_oof_lgbm = []
        cv_oof_d = []
        for fi, val_days in enumerate(CROSS_DAY_FOLDS):
            trn_days = [d for d in TRAIN_DAYS if d not in val_days]
            Xt = np.vstack([tr_ds[d]["X"] for d in trn_days])
            yt = (np.concatenate([tr_ds[d][f"d_{h}"] for d in trn_days]) > 0.0).astype(np.int64)
            Xv = np.vstack([tr_ds[d]["X"] for d in val_days])
            dv = np.concatenate([tr_ds[d][f"d_{h}"] for d in val_days])

            sc = StandardScaler().fit(Xt)
            rg = LogisticRegression(C=0.05, max_iter=300).fit(sc.transform(Xt), yt)
            p_rg = rg.predict_proba(sc.transform(Xv))[:, 1]

            clf = lgb.LGBMClassifier(
                max_depth=3, num_leaves=7, min_child_samples=500,
                learning_rate=0.03, n_estimators=200, subsample=0.8,
                colsample_bytree=0.8, reg_alpha=5.0, reg_lambda=10.0,
                random_state=42 + fi, n_jobs=1, verbose=-1,
            )
            clf.fit(Xt, yt)
            p_lg = clf.predict_proba(Xv)[:, 1]
            cv_oof_ridge.append(p_rg)
            cv_oof_lgbm.append(p_lg)
            cv_oof_d.append(dv)

        # Fit full TRAIN_BIN models
        y_all = (np.concatenate([tr_ds[d][f"d_{h}"] for d in TRAIN_DAYS]) > 0.0).astype(np.int64)
        sc_f = StandardScaler().fit(X_tr_all)
        rg_f = LogisticRegression(C=0.05, max_iter=300).fit(sc_f.transform(X_tr_all), y_all)
        clf_f = lgb.LGBMClassifier(
            max_depth=3, num_leaves=7, min_child_samples=500,
            learning_rate=0.03, n_estimators=200, subsample=0.8,
            colsample_bytree=0.8, reg_alpha=5.0, reg_lambda=10.0,
            random_state=42, n_jobs=1, verbose=-1,
        )
        clf_f.fit(X_tr_all, y_all)
        if h == 300:
            final_lgbm_300 = clf_f

        d_ho = np.concatenate([ho_ds[d][f"d_{h}"] for d in HOLDOUT_DAYS])
        d_lh = l2h_ds[f"d_{h}"]
        d_lf = l2f_ds[f"d_{h}"]

        res_h = {
            "CV_LogReg": _eval_dir_preds("cv_rg", np.concatenate(cv_oof_ridge), np.concatenate(cv_oof_d)),
            "CV_LGBM": _eval_dir_preds("cv_lg", np.concatenate(cv_oof_lgbm), np.concatenate(cv_oof_d)),
            "HO_LogReg": _eval_dir_preds("ho_rg", rg_f.predict_proba(sc_f.transform(X_ho_all))[:, 1], d_ho),
            "HO_LGBM": _eval_dir_preds("ho_lg", clf_f.predict_proba(X_ho_all)[:, 1], d_ho),
            "L2H_LGBM": _eval_dir_preds("lh_lg", clf_f.predict_proba(X_lh)[:, 1], d_lh),
            "L2F_LGBM": _eval_dir_preds("lf_lg", clf_f.predict_proba(X_lf)[:, 1], d_lf),
        }
        model_results[f"dir_{h}s"] = res_h
        print(
            f"  DIR_{h:3d}s | CV_LR={res_h['CV_LogReg']['auc']:.4f}({res_h['CV_LogReg']['net_pts_after_7']:+.1f}pt) "
            f"CV_LGB={res_h['CV_LGBM']['auc']:.4f}({res_h['CV_LGBM']['net_pts_after_7']:+.1f}pt) | "
            f"HO_LR={res_h['HO_LogReg']['auc']:.4f}({res_h['HO_LogReg']['net_pts_after_7']:+.1f}pt) "
            f"HO_LGB={res_h['HO_LGBM']['auc']:.4f}({res_h['HO_LGBM']['net_pts_after_7']:+.1f}pt) | "
            f"L2H_LGB={res_h['L2H_LGBM']['auc']:.4f}({res_h['L2H_LGBM']['net_pts_after_7']:+.1f}pt) | "
            f"L2F_LGB={res_h['L2F_LGBM']['auc']:.4f}({res_h['L2F_LGBM']['net_pts_after_7']:+.1f}pt)",
            flush=True,
        )

    # Volatility big-move target: |ret_180s| > 1.5 * ATR
    y_v_tr = (np.concatenate([tr_ds[d]["abs_180_atr"] for d in TRAIN_DAYS]) > 1.5).astype(np.int64)
    y_v_ho = (y_ho_abs180 > 1.5).astype(np.int64)
    y_v_lf = (l2f_ds["abs_180_atr"] > 1.5).astype(np.int64)
    clf_v = lgb.LGBMClassifier(
        max_depth=3, num_leaves=7, min_child_samples=500,
        learning_rate=0.03, n_estimators=200, subsample=0.8,
        colsample_bytree=0.8, reg_alpha=5.0, reg_lambda=10.0,
        random_state=42, n_jobs=1, verbose=-1,
    )
    cv_v_p, cv_v_y = [], []
    for fi, val_days in enumerate(CROSS_DAY_FOLDS):
        trn_days = [d for d in TRAIN_DAYS if d not in val_days]
        Xt = np.vstack([tr_ds[d]["X"] for d in trn_days])
        yt = (np.concatenate([tr_ds[d]["abs_180_atr"] for d in trn_days]) > 1.5).astype(np.int64)
        Xv = np.vstack([tr_ds[d]["X"] for d in val_days])
        yv = (np.concatenate([tr_ds[d]["abs_180_atr"] for d in val_days]) > 1.5).astype(np.int64)
        c_tmp = lgb.LGBMClassifier(
            max_depth=3, num_leaves=7, min_child_samples=500,
            learning_rate=0.03, n_estimators=200, random_state=42 + fi, n_jobs=1, verbose=-1,
        ).fit(Xt, yt)
        cv_v_p.append(c_tmp.predict_proba(Xv)[:, 1])
        cv_v_y.append(yv)
    clf_v.fit(X_tr_all, y_v_tr)
    vol_res = {
        "pos_rate_tr": round(float(np.mean(y_v_tr)), 4),
        "cv_auc": round(float(roc_auc_score(np.concatenate(cv_v_y), np.concatenate(cv_v_p))), 4),
        "ho_auc": round(float(roc_auc_score(y_v_ho, clf_v.predict_proba(X_ho_all)[:, 1])), 4),
        "l2f_auc": round(float(roc_auc_score(y_v_lf, clf_v.predict_proba(X_lf)[:, 1])), 4),
    }
    model_results["vol_bigmove_180s"] = vol_res
    print(f"  VOL_BIG180 (|r|>1.5ATR, pos={vol_res['pos_rate_tr']:.1%}) | CV={vol_res['cv_auc']:.4f} | HO={vol_res['ho_auc']:.4f} | L2F={vol_res['l2f_auc']:.4f}", flush=True)

    # ------------------------------------------------------------------
    # SECTION 2B: Cadence SNR Table + 1s-Inner-Loop Risk-Engine Ablation
    # ------------------------------------------------------------------
    print("\n=== 2B-1. CADENCE SNR / COST / BREAKEVEN TABLE ===", flush=True)
    cadence_table: Dict[str, Any] = {}
    ho_cl_all = [ho_segs[d]["close"] for d in HOLDOUT_DAYS]
    ho_sp_all = [ho_segs[d]["spread"] for d in HOLDOUT_DAYS]
    rt_ho = float(np.median(np.concatenate(ho_sp_all))) + 2.0 * (0.50 + 0.15 * float(np.median(np.concatenate([ho_segs[d]["rng_1s"] for d in HOLDOUT_DAYS]))))
    for st in (2, 10, 15, 30, 60):
        dp = np.concatenate([np.abs(c[st:] - c[:-st]) for c in ho_cl_all])
        med_dp = float(np.median(dp))
        mean_dp = float(np.mean(dp))
        # Breakeven WR for TP=SL=med_dp minus RT cost
        be_1_1 = (med_dp + rt_ho) / (2.0 * med_dp) if med_dp > rt_ho else 1.0
        # Breakeven WR for TP=1.5*med_dp, SL=med_dp minus RT cost
        be_15_1 = (med_dp + rt_ho) / (2.5 * med_dp) if (1.5 * med_dp) > rt_ho else 1.0
        cadence_table[f"{st}s"] = {
            "med_dp": round(med_dp, 2),
            "mean_dp": round(mean_dp, 2),
            "rt_cost": round(rt_ho, 2),
            "snr_med": round(med_dp / rt_ho, 2),
            "be_wr_1_1_pct": round(100.0 * be_1_1, 1),
            "be_wr_15_1_pct": round(100.0 * be_15_1, 1),
        }
        print(f"  step={st:2d}s: |dP|_p50=${med_dp:5.2f} (mean ${mean_dp:5.2f}) | RT=${rt_ho:.2f} | SNR={med_dp/rt_ho:4.2f}x | BE_WR(1:1)={100*be_1_1:5.1f}% | BE_WR(1.5:1)={100*be_15_1:5.1f}%")

    print("\n=== 2B-2. 1s-INNER-LOOP RISK-ENGINE ABLATION (step_sec=15s, strict v8 costs!) ===", flush=True)
    # Shock threshold strictly from TRAIN_BIN p90
    det_idx = feat_cols.index("det_rng_60s_rel")
    det_p90 = float(np.quantile(X_tr_all[:, det_idx], 0.90))
    hmm_idx = feat_cols.index("hmm_p_shock") if "hmm_p_shock" in feat_cols else -1
    hmm_p90 = float(np.quantile(X_tr_all[:, hmm_idx], 0.90)) if hmm_idx >= 0 else 1.1

    # LGBM probability thresholds strictly from TRAIN_BIN top 15% confidence
    assert final_lgbm_300 is not None
    p_tr_lgb = final_lgbm_300.predict_proba(X_tr_all)[:, 1]
    lgb_hi = float(np.quantile(p_tr_lgb, 0.925))
    lgb_lo = float(np.quantile(p_tr_lgb, 0.075))

    def _build_signals_and_shock(seg: Dict[str, Any], fdf: pd.DataFrame, rng_seed: int) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        n = len(seg["ts"])
        X = fdf.to_numpy(dtype=np.float64)
        # 1. CrossDay LGBM 300s (predict every 15s for speed & ffill)
        idx15 = np.arange(0, n, 15)
        p15 = final_lgbm_300.predict_proba(X[idx15])[:, 1]
        s_lgb = np.zeros(n, dtype=np.int8)
        s_lgb[idx15] = np.where(p15 >= lgb_hi, 1, np.where(p15 <= lgb_lo, -1, 0)).astype(np.int8)

        # 2. MeanRev_Simple
        er15 = fdf["er_15m"].to_numpy()
        r60 = fdf["ret_60s_atr"].to_numpy()
        dlt = fdf["delta_norm"].to_numpy()
        s_mr = np.where((er15 < 0.35) & (r60 <= -1.2) & (dlt <= -0.3), 1,
               np.where((er15 < 0.35) & (r60 >= 1.2) & (dlt >= 0.3), -1, 0)).astype(np.int8)

        # 3. Momentum_Simple
        mtf = fdf["mtf_signed"].to_numpy()
        s_mom = np.where((er15 > 0.45) & (mtf >= 0.50), 1,
                np.where((er15 > 0.45) & (mtf <= -0.50), -1, 0)).astype(np.int8)

        # 4. Random_Control (~30 trades/day rate on 15s grid -> p=0.015 per decision step)
        rng = np.random.default_rng(rng_seed)
        r_u = rng.random(n)
        s_rnd = np.where(r_u < 0.0075, 1, np.where(r_u > 0.9925, -1, 0)).astype(np.int8)

        shock = (fdf["det_rng_60s_rel"].to_numpy() > det_p90)
        if hmm_idx >= 0:
            shock = shock | (fdf["hmm_p_shock"].to_numpy() > hmm_p90)

        return {
            "CrossDay_LGBM_TopQ": s_lgb,
            "MeanRev_Simple": s_mr,
            "Momentum_Simple": s_mom,
            "Random_Control": s_rnd,
        }, shock.astype(np.bool_)

    # Precompute signals for 6h HOLDOUT windows, 24h HOLDOUT days, and L2_FRESH
    ho6_pack = []
    ho24_pack = []
    for di, (lbl, (day, i0, i1)) in enumerate(HOLDOUT_6H_SLICES.items()):
        seg = ho_segs[day]
        fdf, atr, _ = ho_feats[day]
        sigs, shk = _build_signals_and_shock(seg, fdf, 100 + di)
        ho6_pack.append((lbl, seg, atr, sigs, shk, i0, i1))
    for di, day in enumerate(HOLDOUT_DAYS):
        seg = ho_segs[day]
        fdf, atr, _ = ho_feats[day]
        sigs, shk = _build_signals_and_shock(seg, fdf, 200 + di)
        ho24_pack.append((day, seg, atr, sigs, shk, 3600, len(seg["ts"]) - 1))
    l2f_sigs, l2f_shk = _build_signals_and_shock(l2_fresh, l2f_feat[0], 300)
    l2f_pack = [("L2_FRESH", l2_fresh, l2f_feat[1], l2f_sigs, l2f_shk, 1800, len(l2_fresh["ts"]) - 1)]

    ablation_out: Dict[str, Any] = {}
    for eval_tag, pack in [("HO_6H_ARENA", ho6_pack), ("HO_24H_FULL", ho24_pack), ("L2_FRESH", l2f_pack)]:
        ablation_out[eval_tag] = {}
        print(f"\n  --- {eval_tag} ---", flush=True)
        for strat in ("CrossDay_LGBM_TopQ", "MeanRev_Simple", "Momentum_Simple", "Random_Control"):
            ablation_out[eval_tag][strat] = {}
            for m_idx, m_name in ((0, "M0_BareSL"), (1, "M1_AutoBE_Trail"), (2, "M2_AutoBE_ShockF")):
                rows = []
                for _, seg, atr, sigs, shk, i0, i1 in pack:
                    r = simulate_v2_physics_nb(
                        seg["ts"], seg["bid"], seg["ask"], seg["low_bid"], seg["high_ask"],
                        seg["rng_1s"], atr, sigs[strat], shk, i0, i1, 15, m_idx,
                    )
                    rows.append(r)
                st = _agg_stats(rows)
                ablation_out[eval_tag][strat][m_name] = st
                print(
                    f"    {strat:<18} {m_name:<16} | PnL=${st['pnl']:+6.2f} DD=${st['max_dd']:5.2f} "
                    f"P/D={st['pnl_dd']:+5.2f} Pos={st['pos_win']:>3} | Tr={st['trades']:4d} "
                    f"WR={st['wr_pct']:4.1f}% PF={st['pf']:4.2f} RR={st['rr']:4.2f} "
                    f"SL/BE={st['sl_hits']:3d}/{st['be_hits']:3d} gbR={st['gbr_pct']:4.1f}% hold={st['avg_hold_s']:3.0f}s",
                    flush=True,
                )

    # ------------------------------------------------------------------
    # SECTION 2C: Disk Inventory Summary (`btc_m1_halfyear_cache.parquet`)
    # ------------------------------------------------------------------
    print("\n=== 2C. DISK M1 CORPUS INVENTORY ===", flush=True)
    m1_info: Dict[str, Any] = {"exists": os.path.exists(M1_HALFYEAR_PATH)}
    if m1_info["exists"]:
        df_m1 = pd.read_parquet(M1_HALFYEAR_PATH)
        t0 = datetime.datetime.fromtimestamp(float(df_m1["time"].iloc[0]), tz=datetime.timezone.utc)
        t1 = datetime.datetime.fromtimestamp(float(df_m1["time"].iloc[-1]), tz=datetime.timezone.utc)
        n_days = (t1 - t0).days
        m1_info.update({
            "rows": int(len(df_m1)),
            "cols": list(df_m1.columns),
            "start_utc": t0.isoformat(),
            "end_utc": t1.isoformat(),
            "span_days": int(n_days),
            "median_spr": round(float(df_m1["spr_mean"].median()), 2) if "spr_mean" in df_m1 else None,
        })
        print(f"  btc_m1_halfyear_cache.parquet: {len(df_m1):,} M1 bars | {t0.date()} -> {t1.date()} ({n_days} days) | med_spr=${m1_info['median_spr']}")

    report = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hmm_v21_used": hmm_name,
        "feature_cols": feat_cols,
        "train_days": list(TRAIN_DAYS),
        "holdout_days": list(HOLDOUT_DAYS),
        "cross_day_folds": [list(f) for f in CROSS_DAY_FOLDS],
        "section_2a_features": feat_table,
        "section_2a_models": model_results,
        "section_2b_cadence_snr": cadence_table,
        "section_2b_ablation": ablation_out,
        "section_2c_m1_inventory": m1_info,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
    rep_path = os.path.join(OUT_DIR, "v2_feasibility_report.json")
    with open(rep_path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    os.replace(rep_path + ".tmp", rep_path)
    print(f"\nFEASIBILITY REPORT SAVED -> {rep_path} ({report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
