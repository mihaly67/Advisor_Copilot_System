"""
data_loader.py
==============
Zero-leakage, strictly causal BTCUSD 1s data loader & feature precomputer for `btc_v8_rl`.

Guarantees (V8_RL_SPEC.md §3 & §5 v1.1):
  - HOLDOUT_DAYS are strictly locked behind `allow_holdout=True` (raises PermissionError otherwise).
  - TRAIN_DAYS carve out all 5 DEV Binance 6.5h slices with +/-1800s purge/embargo (12 disjoint segments, 155.00h).
  - LIVE_DEEP_L2 is deterministically pinned to `ts <= engine_cache_live_deep_l2["ts"][-1]`
    (2026-12-19T14:50:22.013Z) so newer appended JSONL rows never shift datasets or overlap Holdout.
  - Closed-M1 500-bar `MTFDriftAnalyzer` parity fix computed strictly within each segment.
  - Zero orderbook/DOM/TCN30 features, zero dead `polars_*` features, zero `basis_dev` skew.
  - Train-only `RobustFeatureScaler` fitted strictly on heavy-tailed CVD + HMM columns.
"""
from __future__ import annotations

from dataclasses import dataclass
import datetime
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_fa_lgbm_mcts_chain.btc_eval_deep_l2_commander_ab import load_merged_1s_stream_rows
from btc_fa_lgbm_mcts_chain.btc_project_causal_engines_cache import (
    BINANCE_CORPUS_DIR,
    LIVE_DEEP_CACHE_PATH,
    compute_causal_1s_indicators,
)
from mtf_drift_mcts import MTFDriftAnalyzer

from . import (
    DEV_BINANCE_SLICES,
    DEV_BINANCE_WINDOWS,
    HOLDOUT_DAYS,
    HOLDOUT_WINDOWS,
    MARKET_FEAT_DIM,
    SCALED_MARKET_COLS,
    TRAIN_DAYS,
)

# Minimum causal warmup inside every training segment before episodes may start (1 hour)
MIN_TRAIN_WARMUP_SEC: int = 3600
# Hard gap assertion threshold for contiguous training segments
MAX_CONTIGUOUS_GAP_SEC: float = 10.0
# First clean UTC timestamp after Holdout H6_BEAR_DAY (2026-12-14) + 30m embargo
LIVE_L2_CLEAN_START_UTC: float = datetime.datetime(
    2026, 12, 15, 0, 30, 0, tzinfo=datetime.timezone.utc
).timestamp()
# DEV6 window length (5h OOS, 2h causal warmup prefix)
DEV6_OOS_HOURS: float = 5.0
DEV6_WARMUP_SEC: float = 7200.0
# Warmup ATR/box floors (V8_RL_SPEC.md §5 v1.1)
ATR_M1_FLOOR: float = 15.0
ATR_M15_FLOOR: float = 20.0
BOX_WIDTH_FLOOR: float = 15.0


@dataclass
class MarketSegment:
    """Contiguous, strictly causal 1s market segment ready for `BtcRlEnv` / `VecBtcRlEnv`."""

    name: str
    source: str  # "binance" | "live_l2" | "synthetic"
    day: str
    is_holdout: bool
    first_valid_idx: int
    eval_start_idx: int
    eval_end_idx: int
    # Execution arrays (float64)
    ts: np.ndarray
    close: np.ndarray
    high: np.ndarray
    low: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    low_bid: np.ndarray
    high_ask: np.ndarray
    spread: np.ndarray
    # Fast causal lookups (float32)
    atr_m1_f: np.ndarray
    mtf_signed: np.ndarray
    # Precomputed strictly-causal Stream A + Stream B market features (shape: [N, 41], float32)
    market_feats: np.ndarray

    @property
    def n_rows(self) -> int:
        return int(len(self.ts))

    def validate(self) -> None:
        n = len(self.ts)
        assert n > 0, f"{self.name}: empty segment"
        assert self.market_feats.shape == (n, MARKET_FEAT_DIM), (
            f"{self.name}: bad market_feats shape {self.market_feats.shape}"
        )
        assert np.all(np.isfinite(self.market_feats)), f"{self.name}: non-finite market_feats"
        assert np.all(np.isfinite(self.bid)) and np.all(np.isfinite(self.ask)), (
            f"{self.name}: non-finite bid/ask"
        )
        assert np.all(self.ask >= self.bid), f"{self.name}: crossed book (ask < bid)"
        assert np.all(np.diff(self.ts) > 0.0), f"{self.name}: non-strictly-increasing timestamps"
        assert 0 <= self.first_valid_idx < n, f"{self.name}: invalid first_valid_idx"
        assert 0 <= self.eval_start_idx < self.eval_end_idx <= n, (
            f"{self.name}: invalid eval bounds [{self.eval_start_idx}, {self.eval_end_idx}]/{n}"
        )


class RobustFeatureScaler:
    """
    Train-only median/IQR robust scaler fitted strictly on heavy-tailed columns
    (CVD + HMM), clipping outputs to `[-5.0, 5.0]` (aurum/rl/train.py:242-259).
    """

    def __init__(
        self,
        cols: Sequence[int] = SCALED_MARKET_COLS,
        clip_abs: float = 5.0,
        min_scale: float = 1e-3,
    ) -> None:
        self.cols: Tuple[int, ...] = tuple(int(c) for c in cols)
        self.clip_abs: float = float(clip_abs)
        self.min_scale: float = float(min_scale)
        self.medians: np.ndarray = np.zeros(len(self.cols), dtype=np.float32)
        self.scales: np.ndarray = np.ones(len(self.cols), dtype=np.float32)
        self.fitted: bool = False

    def fit(self, segments: Sequence[MarketSegment]) -> "RobustFeatureScaler":
        if not segments:
            raise ValueError("Cannot fit RobustFeatureScaler on empty segments")
        for seg in segments:
            assert not seg.is_holdout and seg.day not in HOLDOUT_DAYS, (
                f"LEAKAGE BLOCKED: attempted to fit scaler on holdout segment {seg.name}"
            )
        chunks = [
            seg.market_feats[seg.first_valid_idx :, list(self.cols)].astype(np.float64)
            for seg in segments
            if seg.first_valid_idx < seg.n_rows
        ]
        mat = np.vstack(chunks)
        q25 = np.percentile(mat, 25.0, axis=0)
        q50 = np.percentile(mat, 50.0, axis=0)
        q75 = np.percentile(mat, 75.0, axis=0)
        iqr = q75 - q25
        std = np.std(mat, axis=0)
        scale = np.where(iqr > 1e-6, iqr, np.where(std > 1e-6, std, 1.0))
        scale = np.maximum(scale, self.min_scale)
        self.medians = q50.astype(np.float32)
        self.scales = scale.astype(np.float32)
        self.fitted = True
        return self

    def transform_inplace(self, market_feats: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("RobustFeatureScaler must be fitted before transform")
        c_idx = list(self.cols)
        vals = (market_feats[:, c_idx] - self.medians) / self.scales
        market_feats[:, c_idx] = np.clip(vals, -self.clip_abs, self.clip_abs).astype(np.float32)
        return market_feats

    def transform_segment(self, seg: MarketSegment) -> MarketSegment:
        self.transform_inplace(seg.market_feats)
        return seg

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cols": list(self.cols),
            "clip_abs": self.clip_abs,
            "min_scale": self.min_scale,
            "medians": [float(x) for x in self.medians],
            "scales": [float(x) for x in self.scales],
            "fitted": self.fitted,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RobustFeatureScaler":
        sc = cls(cols=d["cols"], clip_abs=d["clip_abs"], min_scale=d["min_scale"])
        sc.medians = np.asarray(d["medians"], dtype=np.float32)
        sc.scales = np.asarray(d["scales"], dtype=np.float32)
        sc.fitted = bool(d["fitted"])
        return sc


def _ewma_causal(x: np.ndarray, span: int) -> np.ndarray:
    """Strictly causal O(N) EWMA matching pandas ewm(span=span, adjust=False)."""
    n = len(x)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    alpha = 2.0 / (float(span) + 1.0)
    one_m = 1.0 - alpha
    cur = float(x[0])
    out[0] = cur
    for i in range(1, n):
        cur = alpha * float(x[i]) + one_m * cur
        out[i] = cur
    return out


def _causal_rolling_range_60(high: np.ndarray, low: np.ndarray) -> np.ndarray:
    """Strictly causal trailing 60-tick high-low range using left-padding."""
    n = len(high)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    h_pad = np.concatenate((np.repeat(float(high[0]), 59), high))
    l_pad = np.concatenate((np.repeat(float(low[0]), 59), low))
    h_max = np.max(sliding_window_view(h_pad, 60), axis=1)
    l_min = np.min(sliding_window_view(l_pad, 60), axis=1)
    return np.maximum(0.0, h_max - l_min)


def _compute_causal_closed_m1_mtf(
    ts: np.ndarray,
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build closed M1 bars strictly within the segment and evaluate
    `MTFDriftAnalyzer.analyze(bars[-500:], close_bar)` per closed M1 bar.

    Also computes strictly causal trailing 60-closed-M1-bar path length and
    last closed M1 close for exact signed Kaufman efficiency (`eff_60m`).

    At every 1s tick `k`, ONLY closed bars with `bar_open_time <= floor(ts[k]/60)*60 - 60`
    are visible — zero intra-minute lookahead and exact parity with live M1 bars.
    """
    n = len(ts)
    bar_mins = (np.asarray(ts, dtype=np.int64) // 60) * 60
    # Group contiguous/sorted timestamps by minute via pure NumPy
    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = bar_mins[1:] != bar_mins[:-1]
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], n)
    m_bars = len(starts)

    uniq_mins = bar_mins[starts]
    b_open = close[starts]
    b_close = close[ends - 1]
    b_high = np.maximum.reduceat(high, starts)
    b_low = np.minimum.reduceat(low, starts)

    records: List[Dict[str, float]] = [
        {
            "time": int(uniq_mins[i]),
            "open": float(b_open[i]),
            "high": float(b_high[i]),
            "low": float(b_low[i]),
            "close": float(b_close[i]),
        }
        for i in range(m_bars)
    ]

    mtf_m5_b = np.zeros(m_bars, dtype=np.float32)
    mtf_m15_b = np.zeros(m_bars, dtype=np.float32)
    mtf_m30_b = np.zeros(m_bars, dtype=np.float32)
    mtf_signed_b = np.zeros(m_bars, dtype=np.float32)
    atr_m15_b = np.zeros(m_bars, dtype=np.float32)

    for i in range(29, m_bars):
        win_start = max(0, i - 499)
        res = MTFDriftAnalyzer.analyze(records[win_start : i + 1], float(b_close[i]))
        bias = str(res.get("bias", "NEUTRAL")).upper()
        strength = float(res.get("strength", 0.0) or 0.0)
        mtf_m5_b[i] = float(res.get("m5", 0.0) or 0.0)
        mtf_m15_b[i] = float(res.get("m15", 0.0) or 0.0)
        mtf_m30_b[i] = float(res.get("m30", 0.0) or 0.0)
        mtf_signed_b[i] = strength if bias == "BULLISH" else (-strength if bias == "BEARISH" else 0.0)
        atr_m15_b[i] = float(res.get("atr_m15", 0.0) or 0.0)

    # Trailing 60-minute absolute close-to-close path length on closed M1 bars
    abs_dc = np.abs(np.diff(b_close, prepend=b_close[0]))
    cs_dc = np.concatenate(([0.0], np.cumsum(abs_dc)))
    idx_arr = np.arange(m_bars)
    lo60 = np.maximum(0, idx_arr + 1 - 60)
    path60_b = cs_dc[1:] - cs_dc[lo60]

    # Map every 1s tick to the latest CLOSED M1 bar (bar_open_time <= cur_min - 60)
    cur_min_k = (np.asarray(ts, dtype=np.int64) // 60) * 60
    cutoff_k = cur_min_k - 60
    bar_idx_k = np.searchsorted(uniq_mins, cutoff_k, side="right") - 1
    valid_k = bar_idx_k >= 0
    safe_idx = np.clip(bar_idx_k, 0, m_bars - 1)

    mtf_m5 = np.where(valid_k, mtf_m5_b[safe_idx], 0.0).astype(np.float32)
    mtf_m15 = np.where(valid_k, mtf_m15_b[safe_idx], 0.0).astype(np.float32)
    mtf_m30 = np.where(valid_k, mtf_m30_b[safe_idx], 0.0).astype(np.float32)
    mtf_signed = np.where(valid_k, mtf_signed_b[safe_idx], 0.0).astype(np.float32)
    atr_m15 = np.where(valid_k, atr_m15_b[safe_idx], 0.0).astype(np.float32)

    # Compute causal eff_60m using lookback price at ts - 3600 and trailing 60-bar path
    j3600 = np.clip(np.searchsorted(ts, ts - 3600.0, side="right") - 1, 0, n - 1)
    net_60m = close - close[j3600]
    last_bar_close = np.where(valid_k, b_close[safe_idx], close)
    path_60m = np.where(valid_k, path60_b[safe_idx], 0.0) + np.abs(close - last_bar_close)
    eff_60m = np.where(
        (ts - ts[0]) >= 60.0,
        np.clip(net_60m / np.maximum(path_60m, 1e-6), -1.0, 1.0),
        0.0,
    ).astype(np.float32)

    return mtf_m5, mtf_m15, mtf_m30, mtf_signed, atr_m15, eff_60m


def compute_market_features_from_arrays(
    ts: np.ndarray,
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    spread: np.ndarray,
    cvd_5s: np.ndarray,
    cvd_15s: np.ndarray,
    cvd_60s: np.ndarray,
    ec_eval_ts: Optional[np.ndarray] = None,
    ec_engine_mat: Optional[np.ndarray] = None,
    ec_ts: Optional[np.ndarray] = None,
    ec_flow_delta: Optional[np.ndarray] = None,
    ec_flow_mfi: Optional[np.ndarray] = None,
    ec_df_curve: Optional[np.ndarray] = None,
    ec_macd_hist: Optional[np.ndarray] = None,
    recompute_1s_indicators: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build strictly causal `(market_feats [N, 41], atr_m1_f [N], mtf_signed [N])`.

    All features at tick `k` depend ONLY on data with timestamp `<= ts[k]`
    (and M1 engine/MTF bars strictly closed at `<= floor(ts[k]/60)*60 - 60`).
    """
    ts = np.asarray(ts, dtype=np.float64)
    close = np.asarray(close, dtype=np.float64)
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    spread = np.asarray(spread, dtype=np.float64)
    cvd_5s = np.asarray(cvd_5s, dtype=np.float64)
    cvd_15s = np.asarray(cvd_15s, dtype=np.float64)
    cvd_60s = np.asarray(cvd_60s, dtype=np.float64)
    n = len(ts)
    feats = np.zeros((n, MARKET_FEAT_DIM), dtype=np.float32)

    # 1. Causal 1s momentum/flow indicators
    if recompute_1s_indicators or ec_ts is None or ec_flow_delta is None:
        fd, fm, dc, mc = compute_causal_1s_indicators(ts, close)
        fd = fd.astype(np.float64)
        fm = fm.astype(np.float64)
        dc = dc.astype(np.float64)
        mc = mc.astype(np.float64)
    else:
        ec_ts_arr = np.asarray(ec_ts, dtype=np.float64)
        j_ind = np.searchsorted(ec_ts_arr, ts, side="right") - 1
        ok_ind = j_ind >= 0
        s_ind = np.clip(j_ind, 0, max(0, len(ec_ts_arr) - 1))
        fd = np.where(ok_ind, np.asarray(ec_flow_delta, dtype=np.float64)[s_ind], 50.0)
        fm = np.where(ok_ind, np.asarray(ec_flow_mfi, dtype=np.float64)[s_ind], 50.0)
        dc = np.where(ok_ind, np.asarray(ec_df_curve, dtype=np.float64)[s_ind], 0.0)
        mc = np.where(ok_ind, np.asarray(ec_macd_hist, dtype=np.float64)[s_ind], 0.0)

    # 2. Causal engine_cache mapping (strictly ec_eval_ts <= ts[k])
    box_lo = close - 40.0
    box_hi = close + 40.0
    smc_bias = np.zeros(n, dtype=np.float64)
    chart_dir = np.zeros(n, dtype=np.float64)
    chart_prob = np.full(n, 50.0, dtype=np.float64)
    zone_imb = np.zeros(n, dtype=np.float64)
    sweep_dir = np.zeros(n, dtype=np.float64)
    tcn_pl = np.full(n, 0.33, dtype=np.float64)
    tcn_ps = np.full(n, 0.33, dtype=np.float64)
    tcn_pn = np.full(n, 0.34, dtype=np.float64)
    atr_m1 = np.full(n, ATR_M1_FLOOR, dtype=np.float64)
    hmm_6 = np.zeros((n, 6), dtype=np.float64)

    if ec_eval_ts is not None and ec_engine_mat is not None and len(ec_eval_ts) > 0:
        ev_ts = np.asarray(ec_eval_ts, dtype=np.float64)
        ev_mat = np.asarray(ec_engine_mat, dtype=np.float64)
        j_ev = np.searchsorted(ev_ts, ts, side="right") - 1
        ok_ev = j_ev >= 0
        s_ev = np.clip(j_ev, 0, len(ev_ts) - 1)
        # ENGINE_COLS: 0=box_lo,1=box_hi,2=smc_bias,3=polars_dir(DEAD),4=polars_conf(DEAD),
        # 5=chart_dir,6=chart_prob,7=zone_imb,8=sweep_dir,9=mtf_signed(REPLACED),
        # 10=tcn_p_long,11=tcn_p_short,12=tcn_p_noise,13=atr_m1,14..19=hmm_*
        box_lo = np.where(ok_ev, ev_mat[s_ev, 0], box_lo)
        box_hi = np.where(ok_ev, ev_mat[s_ev, 1], box_hi)
        smc_bias = np.where(ok_ev, ev_mat[s_ev, 2], 0.0)
        chart_dir = np.where(ok_ev, ev_mat[s_ev, 5], 0.0)
        chart_prob = np.where(ok_ev, ev_mat[s_ev, 6], 50.0)
        zone_imb = np.where(ok_ev, ev_mat[s_ev, 7], 0.0)
        sweep_dir = np.where(ok_ev, ev_mat[s_ev, 8], 0.0)
        tcn_pl = np.where(ok_ev, ev_mat[s_ev, 10], 0.33)
        tcn_ps = np.where(ok_ev, ev_mat[s_ev, 11], 0.33)
        tcn_pn = np.where(ok_ev, ev_mat[s_ev, 12], 0.34)
        atr_m1 = np.where(ok_ev, ev_mat[s_ev, 13], ATR_M1_FLOOR)
        hmm_6 = np.where(ok_ev[:, None], ev_mat[s_ev, 14:20], 0.0)

    # Apply v1.1 warmup floors
    atr_m1_f = np.maximum(np.nan_to_num(atr_m1, nan=ATR_M1_FLOOR), ATR_M1_FLOOR)
    box_w_f = np.maximum(box_hi - box_lo, BOX_WIDTH_FLOOR)
    atr_60m_ema = np.maximum(_ewma_causal(atr_m1_f, span=3600), ATR_M1_FLOOR)
    rng_1m = _causal_rolling_range_60(high, low)

    # 3. Closed-M1 500-bar causal MTFDriftAnalyzer parity fix
    mtf_m5, mtf_m15, mtf_m30, mtf_signed, atr_m15, eff_60m = _compute_causal_closed_m1_mtf(
        ts, close, high, low
    )
    atr_m15_f = np.where(atr_m15 > 1.0, np.maximum(atr_m15, ATR_M15_FLOOR), 3.0 * atr_m1_f)

    # 4. Stream A — Micro Market, Trade-Flow & Causal Signals [0..25]
    horizons = (2.0, 10.0, 30.0, 60.0, 300.0, 900.0)
    for col_i, h_sec in enumerate(horizons):
        j_h = np.clip(np.searchsorted(ts, ts - h_sec, side="right") - 1, 0, n - 1)
        ret_atr = (close - close[j_h]) / atr_m1_f
        feats[:, col_i] = np.clip(ret_atr, -6.0, 6.0).astype(np.float32)

    feats[:, 6] = np.clip((fd - 50.0) / 50.0, -2.0, 2.0).astype(np.float32)
    feats[:, 7] = np.clip((fm - 50.0) / 50.0, -2.0, 2.0).astype(np.float32)
    feats[:, 8] = np.tanh(dc / atr_m1_f).astype(np.float32)
    feats[:, 9] = np.tanh(mc / atr_m1_f).astype(np.float32)
    # Raw CVD stored here; train-only RobustFeatureScaler scales & clips cols [10,11,12]
    feats[:, 10] = np.nan_to_num(cvd_5s, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    feats[:, 11] = np.nan_to_num(cvd_15s, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    feats[:, 12] = np.nan_to_num(cvd_60s, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    feats[:, 13] = np.clip(spread / atr_m1_f, 0.0, 2.0).astype(np.float32)
    feats[:, 14] = np.clip(rng_1m / atr_m1_f, 0.0, 5.0).astype(np.float32)
    feats[:, 15] = np.clip(np.log(atr_m1_f / atr_60m_ema), -3.0, 3.0).astype(np.float32)
    feats[:, 16] = np.clip((close - box_lo) / box_w_f, -0.5, 1.5).astype(np.float32)
    feats[:, 17] = np.clip(box_w_f / atr_m1_f, 0.0, 10.0).astype(np.float32)
    feats[:, 18] = np.clip(smc_bias, -1.0, 1.0).astype(np.float32)
    feats[:, 19] = np.clip(chart_dir, -1.0, 1.0).astype(np.float32)
    feats[:, 20] = np.clip((chart_prob - 50.0) / 50.0, -1.0, 1.0).astype(np.float32)
    feats[:, 21] = np.clip(zone_imb, -1.0, 1.0).astype(np.float32)
    feats[:, 22] = np.clip(sweep_dir, -1.0, 1.0).astype(np.float32)
    feats[:, 23] = np.clip(tcn_pl, 0.0, 1.0).astype(np.float32)
    feats[:, 24] = np.clip(tcn_ps, 0.0, 1.0).astype(np.float32)
    feats[:, 25] = np.clip(tcn_pn, 0.0, 1.0).astype(np.float32)

    # 5. Stream B — Macro Regime, MTF Alignment & HMM Context [26..40]
    feats[:, 26] = np.clip(mtf_m5, -1.0, 1.0)
    feats[:, 27] = np.clip(mtf_m15, -1.0, 1.0)
    feats[:, 28] = np.clip(mtf_m30, -1.0, 1.0)
    feats[:, 29] = np.clip(mtf_signed, -1.0, 1.0)
    feats[:, 30] = np.clip(np.log(atr_m15_f / atr_m1_f), -3.0, 3.0).astype(np.float32)
    j3600 = np.clip(np.searchsorted(ts, ts - 3600.0, side="right") - 1, 0, n - 1)
    feats[:, 31] = np.clip((close - close[j3600]) / atr_m15_f, -5.0, 5.0).astype(np.float32)
    feats[:, 32] = eff_60m
    feats[:, 33] = np.clip(mtf_signed * feats[:, 18], -1.0, 1.0)
    feats[:, 34] = np.clip(mtf_signed * (feats[:, 23] - feats[:, 24]), -1.0, 1.0)
    # Raw HMM stored here; train-only RobustFeatureScaler scales & clips cols [35..40]
    feats[:, 35:41] = np.nan_to_num(hmm_6, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    assert np.all(np.isfinite(feats)), "Non-finite value produced in compute_market_features_from_arrays"
    return feats, atr_m1_f.astype(np.float32), mtf_signed.astype(np.float32)


def _dynamic_ic_spread(high: np.ndarray, low: np.ndarray) -> np.ndarray:
    """Exact dynamic spread model from btc_eval_multiday_oos_arena.py:216."""
    rng_1m = _causal_rolling_range_60(high, low)
    return np.clip(5.0 + 0.015 * np.maximum(0.0, rng_1m - 120.0), 5.0, 15.0)


def _build_binance_segment(
    name: str,
    day: str,
    d_raw: Any,
    d_ec: Any,
    s_idx: int,
    e_idx: int,
    eval_start_rel: int,
    eval_end_rel: int,
    is_holdout: bool,
    first_valid_rel: int,
) -> MarketSegment:
    ts = np.asarray(d_raw["ts"][s_idx:e_idx], dtype=np.float64)
    close = np.asarray(d_raw["close"][s_idx:e_idx], dtype=np.float64)
    high = np.asarray(d_raw["high"][s_idx:e_idx], dtype=np.float64)
    low = np.asarray(d_raw["low"][s_idx:e_idx], dtype=np.float64)
    cvd5 = np.asarray(d_raw["cvd_5s"][s_idx:e_idx], dtype=np.float64)
    cvd15 = np.asarray(d_raw["cvd_15s"][s_idx:e_idx], dtype=np.float64)
    cvd60 = np.asarray(d_raw["cvd_60s"][s_idx:e_idx], dtype=np.float64)

    spread = _dynamic_ic_spread(high, low)
    half_sp = 0.5 * spread
    bid = close - half_sp
    ask = close + half_sp
    low_bid = low - half_sp
    high_ask = high + half_sp

    # Filter engine_cache eval_ts strictly to within [ts[0], ts[-1]]
    ev_ts_all = np.asarray(d_ec["eval_ts"], dtype=np.float64)
    ev_mat_all = np.asarray(d_ec["engine_mat"], dtype=np.float32)
    m_ev = (ev_ts_all >= ts[0]) & (ev_ts_all <= ts[-1])

    feats, atr_m1_f, mtf_signed = compute_market_features_from_arrays(
        ts=ts,
        close=close,
        high=high,
        low=low,
        spread=spread,
        cvd_5s=cvd5,
        cvd_15s=cvd15,
        cvd_60s=cvd60,
        ec_eval_ts=ev_ts_all[m_ev],
        ec_engine_mat=ev_mat_all[m_ev],
        recompute_1s_indicators=True,
    )

    seg = MarketSegment(
        name=name,
        source="binance",
        day=day,
        is_holdout=is_holdout,
        first_valid_idx=int(first_valid_rel),
        eval_start_idx=int(eval_start_rel),
        eval_end_idx=int(eval_end_rel),
        ts=ts,
        close=close,
        high=high,
        low=low,
        bid=bid,
        ask=ask,
        low_bid=low_bid,
        high_ask=high_ask,
        spread=spread,
        atr_m1_f=atr_m1_f,
        mtf_signed=mtf_signed,
        market_feats=feats,
    )
    seg.validate()
    return seg


def _load_pinned_live_deep_l2() -> Tuple[List[Dict[str, Any]], np.ndarray, np.ndarray, float]:
    """Load merged 1s live stream strictly pinned to `engine_cache_live_deep_l2.npz` end ts."""
    ec = np.load(LIVE_DEEP_CACHE_PATH, allow_pickle=True)
    ec_ts_end = float(ec["ts"][-1])
    ec_eval_ts = np.asarray(ec["eval_ts"], dtype=np.float64)
    ec_engine_mat = np.asarray(ec["engine_mat"], dtype=np.float32)

    all_rows = load_merged_1s_stream_rows()
    pinned_rows = [r for r in all_rows if float(r["ts"]) <= ec_ts_end + 1e-6]
    if not pinned_rows:
        raise RuntimeError("No LIVE_DEEP_L2 rows remained after pinning to cache end timestamp")
    return pinned_rows, ec_eval_ts, ec_engine_mat, ec_ts_end


def _build_live_l2_segment(
    name: str,
    rows: List[Dict[str, Any]],
    ec_eval_ts: np.ndarray,
    ec_engine_mat: np.ndarray,
    first_valid_idx: int,
    eval_start_idx: int,
    eval_end_idx: int,
) -> MarketSegment:
    n = len(rows)
    ts = np.array([float(r["ts"]) for r in rows], dtype=np.float64)
    # Sort and de-duplicate strictly increasing timestamps just in case
    order = np.argsort(ts, kind="mergesort")
    ts = ts[order]
    rows = [rows[i] for i in order]
    keep = np.empty(n, dtype=bool)
    keep[0] = True
    keep[1:] = ts[1:] > ts[:-1]
    if not np.all(keep):
        ts = ts[keep]
        rows = [r for r, k in zip(rows, keep) if k]

    ic_mid = np.array([float(r["ic_mid"]) for r in rows], dtype=np.float64)
    ic_spr = np.array([max(0.5, float(r.get("ic_spread", 5.0) or 5.0)) for r in rows], dtype=np.float64)
    ic_bid = np.array(
        [float(r.get("ic_bid") or (ic_mid[i] - 0.5 * ic_spr[i])) for i, r in enumerate(rows)],
        dtype=np.float64,
    )
    ic_ask = np.array(
        [float(r.get("ic_ask") or (ic_mid[i] + 0.5 * ic_spr[i])) for i, r in enumerate(rows)],
        dtype=np.float64,
    )
    # Ensure non-crossed book
    ic_ask = np.maximum(ic_ask, ic_bid + 0.01)
    ic_spr = ic_ask - ic_bid
    # v1.1 fix: LIVE_DEEP_L2 lacks 1s high/low -> high_ask = ic_ask, low_bid = ic_bid; rng_1m uses ic_mid
    cvd5 = np.array([float(r.get("cvd_5s_btc", 0.0) or 0.0) for r in rows], dtype=np.float64)
    cvd15 = np.array([float(r.get("cvd_15s_btc", 0.0) or 0.0) for r in rows], dtype=np.float64)
    cvd60 = np.array([float(r.get("cvd_60s_btc", 0.0) or 0.0) for r in rows], dtype=np.float64)

    m_ev = (ec_eval_ts >= ts[0]) & (ec_eval_ts <= ts[-1])
    feats, atr_m1_f, mtf_signed = compute_market_features_from_arrays(
        ts=ts,
        close=ic_mid,
        high=ic_mid,
        low=ic_mid,
        spread=ic_spr,
        cvd_5s=cvd5,
        cvd_15s=cvd15,
        cvd_60s=cvd60,
        ec_eval_ts=ec_eval_ts[m_ev],
        ec_engine_mat=ec_engine_mat[m_ev],
        recompute_1s_indicators=True,
    )

    seg = MarketSegment(
        name=name,
        source="live_l2",
        day="2026-12-15_19",
        is_holdout=False,
        first_valid_idx=int(first_valid_idx),
        eval_start_idx=int(eval_start_idx),
        eval_end_idx=int(eval_end_idx),
        ts=ts,
        close=ic_mid,
        high=ic_mid,
        low=ic_mid,
        bid=ic_bid,
        ask=ic_ask,
        low_bid=ic_bid,
        high_ask=ic_ask,
        spread=ic_spr,
        atr_m1_f=atr_m1_f,
        mtf_signed=mtf_signed,
        market_feats=feats,
    )
    seg.validate()
    return seg


def load_train_segments(
    include_live_l2: bool = True,
    embargo_sec: int = 1800,
    min_warmup_sec: int = MIN_TRAIN_WARMUP_SEC,
    fit_scaler: bool = True,
) -> Tuple[List[MarketSegment], RobustFeatureScaler]:
    """
    Load all strictly clean, disjoint training segments (12 Binance TRAIN_DAYS segments
    with DEV+/-embargo carved out + optionally 1 pinned clean LIVE_DEEP_L2 segment).

    NEVER loads any HOLDOUT_DAYS file.
    """
    segments: List[MarketSegment] = []

    for day in TRAIN_DAYS:
        assert day not in HOLDOUT_DAYS, f"FATAL: {day} is in HOLDOUT_DAYS!"
        raw_path = os.path.join(BINANCE_CORPUS_DIR, f"BTCUSDT_1s_{day}.npz")
        ec_path = os.path.join(BINANCE_CORPUS_DIR, f"engine_cache_{day}.npz")
        d_raw = np.load(raw_path)
        d_ec = np.load(ec_path)
        n = int(len(d_raw["ts"]))

        if day not in DEV_BINANCE_SLICES:
            ranges = [(day, 0, n)]
        else:
            i0, i1 = DEV_BINANCE_SLICES[day]
            c0 = max(0, i0 - embargo_sec)
            c1 = min(n, i1 + embargo_sec)
            ranges = []
            if c0 >= min_warmup_sec + 3600:
                ranges.append((f"{day}_pre", 0, c0))
            if (n - c1) >= min_warmup_sec + 3600:
                ranges.append((f"{day}_post", c1, n))

        for seg_name, s_idx, e_idx in ranges:
            # Verify zero overlap with DEV slice +/- embargo_sec
            if day in DEV_BINANCE_SLICES:
                i0, i1 = DEV_BINANCE_SLICES[day]
                c0 = max(0, i0 - embargo_sec)
                c1 = min(n, i1 + embargo_sec)
                assert e_idx <= c0 or s_idx >= c1, (
                    f"LEAKAGE DETECTED: {seg_name} [{s_idx}:{e_idx}] overlaps DEV embargo [{c0}:{c1}]"
                )
            seg = _build_binance_segment(
                name=seg_name,
                day=day,
                d_raw=d_raw,
                d_ec=d_ec,
                s_idx=s_idx,
                e_idx=e_idx,
                eval_start_rel=min_warmup_sec,
                eval_end_rel=e_idx - s_idx,
                is_holdout=False,
                first_valid_rel=min_warmup_sec,
            )
            max_dt = float(np.max(np.diff(seg.ts)))
            assert max_dt <= MAX_CONTIGUOUS_GAP_SEC, (
                f"{seg_name}: gap {max_dt:.2f}s exceeds {MAX_CONTIGUOUS_GAP_SEC}s"
            )
            segments.append(seg)

    if include_live_l2:
        pinned_rows, ec_eval_ts, ec_engine_mat, ec_ts_end = _load_pinned_live_deep_l2()
        t_dev6_start = ec_ts_end - DEV6_OOS_HOURS * 3600.0
        t_clean_hi = t_dev6_start - float(embargo_sec)
        clean_rows = [
            r for r in pinned_rows if LIVE_L2_CLEAN_START_UTC <= float(r["ts"]) <= t_clean_hi
        ]
        assert len(clean_rows) >= min_warmup_sec + 3600, "Insufficient clean LIVE_DEEP_L2 rows"
        seg_lv = _build_live_l2_segment(
            name="live_deep_l2_clean",
            rows=clean_rows,
            ec_eval_ts=ec_eval_ts,
            ec_engine_mat=ec_engine_mat,
            first_valid_idx=min_warmup_sec,
            eval_start_idx=min_warmup_sec,
            eval_end_idx=len(clean_rows),
        )
        max_dt = float(np.max(np.diff(seg_lv.ts)))
        assert max_dt <= MAX_CONTIGUOUS_GAP_SEC, (
            f"live_deep_l2_clean: gap {max_dt:.2f}s exceeds {MAX_CONTIGUOUS_GAP_SEC}s"
        )
        assert float(seg_lv.ts[-1]) <= t_dev6_start - float(embargo_sec) + 1e-6, (
            "LEAKAGE DETECTED: live_deep_l2_clean violates DEV6 embargo"
        )
        segments.append(seg_lv)

    scaler = RobustFeatureScaler()
    if fit_scaler:
        scaler.fit(segments)
        for seg in segments:
            scaler.transform_segment(seg)

    return segments, scaler


def load_eval_window(
    label: str,
    scaler: RobustFeatureScaler,
    allow_holdout: bool = False,
) -> MarketSegment:
    """
    Load a single deterministic OOS evaluation window (6 DEV or 6 HOLDOUT).

    HARD GUARD: Accessing any HOLDOUT window without `allow_holdout=True` raises PermissionError.
    """
    if label in HOLDOUT_WINDOWS or label.startswith("H"):
        if not allow_holdout:
            raise PermissionError(
                f"HOLDOUT window '{label}' is strictly locked until CARD-05 Blind OOS evaluation!"
            )
        day = HOLDOUT_WINDOWS[label]
        raw_path = os.path.join(BINANCE_CORPUS_DIR, f"BTCUSDT_1s_{day}.npz")
        ec_path = os.path.join(BINANCE_CORPUS_DIR, f"engine_cache_{day}.npz")
        d_raw = np.load(raw_path)
        d_ec = np.load(ec_path)
        # Match btc_eval_multiday_oos_arena.py `_pick_6h_slice(d, hours=6.0, warmup_s=1800)`
        from btc_fa_lgbm_mcts_chain.btc_eval_multiday_oos_arena import _pick_6h_slice

        i0, i1 = _pick_6h_slice(d_raw, hours=6.0, warmup_s=1800)
        # Build causal prefix from start of same day up to i1 (strictly zero future data)
        seg = _build_binance_segment(
            name=label,
            day=day,
            d_raw=d_raw,
            d_ec=d_ec,
            s_idx=0,
            e_idx=i1,
            eval_start_rel=i0 + 1800,
            eval_end_rel=i1,
            is_holdout=True,
            first_valid_rel=min(i0, MIN_TRAIN_WARMUP_SEC),
        )
        return scaler.transform_segment(seg)

    if label in DEV_BINANCE_WINDOWS:
        day, i0, i1 = DEV_BINANCE_WINDOWS[label]
        assert day not in HOLDOUT_DAYS
        raw_path = os.path.join(BINANCE_CORPUS_DIR, f"BTCUSDT_1s_{day}.npz")
        ec_path = os.path.join(BINANCE_CORPUS_DIR, f"engine_cache_{day}.npz")
        d_raw = np.load(raw_path)
        d_ec = np.load(ec_path)
        # Strictly same-day causal prefix [0 : i1], OOS scored on [i0 + 1800 : i1]
        seg = _build_binance_segment(
            name=label,
            day=day,
            d_raw=d_raw,
            d_ec=d_ec,
            s_idx=0,
            e_idx=i1,
            eval_start_rel=i0 + 1800,
            eval_end_rel=i1,
            is_holdout=False,
            first_valid_rel=min(i0, MIN_TRAIN_WARMUP_SEC),
        )
        return scaler.transform_segment(seg)

    if label == "6_LIVE_DEC15_L2":
        pinned_rows, ec_eval_ts, ec_engine_mat, ec_ts_end = _load_pinned_live_deep_l2()
        t_oos_start = ec_ts_end - DEV6_OOS_HOURS * 3600.0
        t_pref = t_oos_start - DEV6_WARMUP_SEC
        win_rows = [r for r in pinned_rows if float(r["ts"]) >= t_pref]
        ts_arr = np.array([float(r["ts"]) for r in win_rows], dtype=np.float64)
        idx_oos = int(np.searchsorted(ts_arr, t_oos_start, side="left"))
        seg = _build_live_l2_segment(
            name=label,
            rows=win_rows,
            ec_eval_ts=ec_eval_ts,
            ec_engine_mat=ec_engine_mat,
            first_valid_idx=min(idx_oos, MIN_TRAIN_WARMUP_SEC),
            eval_start_idx=idx_oos,
            eval_end_idx=len(win_rows),
        )
        return scaler.transform_segment(seg)

    raise KeyError(f"Unknown eval window label: {label}")


def _save_segments_npz(path: str, segments: Sequence[MarketSegment]) -> None:
    arrays: Dict[str, Any] = {}
    meta: List[Dict[str, Any]] = []
    for i, s in enumerate(segments):
        assert not s.is_holdout and s.day not in HOLDOUT_DAYS, (
            f"LEAKAGE BLOCKED: refused to cache holdout segment {s.name}"
        )
        p = f"s{i}_"
        for k in (
            "ts", "close", "high", "low", "bid", "ask",
            "low_bid", "high_ask", "spread", "atr_m1_f", "mtf_signed", "market_feats",
        ):
            arrays[p + k] = getattr(s, k)
        meta.append({
            "name": s.name,
            "source": s.source,
            "day": s.day,
            "is_holdout": False,
            "first_valid_idx": int(s.first_valid_idx),
            "eval_start_idx": int(s.eval_start_idx),
            "eval_end_idx": int(s.eval_end_idx),
        })
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)
    meta_path = path + ".meta.json"
    with open(meta_path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(meta, f)
    os.replace(meta_path + ".tmp", meta_path)


def _load_segments_npz(path: str) -> List[MarketSegment]:
    with open(path + ".meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    d = np.load(path)
    out: List[MarketSegment] = []
    for i, m in enumerate(meta):
        assert not m.get("is_holdout", False) and m["day"] not in HOLDOUT_DAYS, (
            f"LEAKAGE BLOCKED: holdout segment found in cache: {m}"
        )
        p = f"s{i}_"
        seg = MarketSegment(
            name=str(m["name"]),
            source=str(m["source"]),
            day=str(m["day"]),
            is_holdout=False,
            first_valid_idx=int(m["first_valid_idx"]),
            eval_start_idx=int(m["eval_start_idx"]),
            eval_end_idx=int(m["eval_end_idx"]),
            ts=np.asarray(d[p + "ts"], dtype=np.float64),
            close=np.asarray(d[p + "close"], dtype=np.float64),
            high=np.asarray(d[p + "high"], dtype=np.float64),
            low=np.asarray(d[p + "low"], dtype=np.float64),
            bid=np.asarray(d[p + "bid"], dtype=np.float64),
            ask=np.asarray(d[p + "ask"], dtype=np.float64),
            low_bid=np.asarray(d[p + "low_bid"], dtype=np.float64),
            high_ask=np.asarray(d[p + "high_ask"], dtype=np.float64),
            spread=np.asarray(d[p + "spread"], dtype=np.float64),
            atr_m1_f=np.asarray(d[p + "atr_m1_f"], dtype=np.float32),
            mtf_signed=np.asarray(d[p + "mtf_signed"], dtype=np.float32),
            market_feats=np.asarray(d[p + "market_feats"], dtype=np.float32),
        )
        seg.validate()
        out.append(seg)
    return out


def load_or_build_train_dev_cache(
    cache_dir: str = "/data/LGBM_copilot/data/v8_rl_cache",
    include_live_l2: bool = True,
    embargo_sec: int = 1800,
) -> Tuple[List[MarketSegment], List[MarketSegment], RobustFeatureScaler]:
    """
    Build or load a checksum-locked cache of TRAIN segments + 6 DEV windows + train-only scaler.

    STRICTLY EXCLUDES all HOLDOUT_DAYS from both saving and loading.
    """
    from . import OBS_SCHEMA_HASH

    os.makedirs(cache_dir, exist_ok=True)
    tag = f"v8_{OBS_SCHEMA_HASH}_live{int(bool(include_live_l2))}_emb{int(embargo_sec)}"
    tr_path = os.path.join(cache_dir, f"train_{tag}.npz")
    dv_path = os.path.join(cache_dir, f"dev_{tag}.npz")
    sc_path = os.path.join(cache_dir, f"scaler_{tag}.json")

    if (
        os.path.exists(tr_path)
        and os.path.exists(tr_path + ".meta.json")
        and os.path.exists(dv_path)
        and os.path.exists(dv_path + ".meta.json")
        and os.path.exists(sc_path)
    ):
        with open(sc_path, "r", encoding="utf-8") as f:
            sc_dict = json.load(f)
        assert sc_dict.get("obs_schema_hash") == OBS_SCHEMA_HASH, "Scaler cache schema mismatch"
        scaler = RobustFeatureScaler.from_dict(sc_dict["scaler"])
        train_segs = _load_segments_npz(tr_path)
        dev_segs = _load_segments_npz(dv_path)
        return train_segs, dev_segs, scaler

    train_segs, scaler = load_train_segments(
        include_live_l2=include_live_l2, embargo_sec=embargo_sec, fit_scaler=True
    )
    dev_labels = list(DEV_BINANCE_WINDOWS.keys()) + (["6_LIVE_DEC15_L2"] if include_live_l2 else [])
    dev_segs = [load_eval_window(lbl, scaler, allow_holdout=False) for lbl in dev_labels]

    _save_segments_npz(tr_path, train_segs)
    _save_segments_npz(dv_path, dev_segs)
    with open(sc_path + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"obs_schema_hash": OBS_SCHEMA_HASH, "scaler": scaler.to_dict()}, f, indent=2)
    os.replace(sc_path + ".tmp", sc_path)
    return train_segs, dev_segs, scaler
