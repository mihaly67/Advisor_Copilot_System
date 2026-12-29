"""
data_5m_1m.py — Strictly causal 5m/1m data pipeline, HMM v2.1 filtering, and exact 1m multi-horizon labels.

Zero leakage invariants:
  - 27 domain-portable OHLC + UTC time features (NO volume/dollar_val).
  - HMM v2.1 (`vol_only_k3`, `diag`, Rabiner forward filter) fit strictly on `ts < fit_end_ts`.
  - Exact 1m-based labels for +1m, +2m, +3m, +5m, +7m, +10m strictly AFTER 5m bar close (`ts_i + 300`).
  - Phase-interleaved rolling 5m builder (`phase 0..4`) for apples-to-apples intra-bar evaluation.
"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v8_rl.alpha_lab.stage1_timeframe_physics import compute_atr14, load_tf_df
from btc_v8_rl.alpha_lab.stage3_guerrilla_scalp_audit import load_m1_arrays
from btc_v8_rl.hmm_v2 import CausalForwardHMMv2, fit_hmm_v2
from btc_v9_guerrilla.features import BAR_PRICE_COLS, build_v9_5m_features

from wingman_academy import BAR_SEC, HORIZONS_ALL, M1_SEC, MFE_HORIZONS

HMM_STATE_NAMES: Tuple[str, ...] = ("calm", "active", "shock")
HMM_FEATURE_COLS: Tuple[str, ...] = ("hmm_p_shock", "hmm_entropy", "hmm_kl", "hmm_dq_speed")


def load_5m_and_1m() -> Tuple[pd.DataFrame, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    df_5m = load_tf_df("5m").reset_index(drop=True)
    m1 = load_m1_arrays()
    return df_5m, m1


def build_price_features_causal(df: pd.DataFrame) -> pd.DataFrame:
    """Build 27 strictly causal OHLC + UTC time features (works on both 5m and 1m)."""
    return build_v9_5m_features(df, include_volume=False)


def fit_hmm_5m_train_only(
    feat_df: pd.DataFrame,
    ts: np.ndarray,
    fit_end_ts: int,
    max_fit_bars: int = 60_000,
) -> CausalForwardHMMv2:
    """Fit native-TF CausalForwardHMMv2 (`vol_only_k3`, `diag`) strictly on `ts < fit_end_ts`."""
    m_tr = np.asarray(ts, dtype=np.int64) < int(fit_end_ts)
    tr_df = pd.DataFrame({
        "log_rng_rel": feat_df["log_rng_rel"].to_numpy(dtype=np.float64)[m_tr],
        "log_path_rel": feat_df["log_path_rel"].to_numpy(dtype=np.float64)[m_tr],
        "is_valid": feat_df["is_valid_hmm"].to_numpy(dtype=bool)[m_tr],
        "dead_feed": feat_df["dead_feed"].to_numpy(dtype=bool)[m_tr],
    })
    if len(tr_df) > max_fit_bars:
        tr_df = tr_df.iloc[-max_fit_bars:].reset_index(drop=True)
    return fit_hmm_v2(
        [tr_df],
        mode="vol_only_k3",
        bar_sec=60,
        norm_win=30,
        n_restarts=4,
        base_seed=42,
        force_cov_type="diag",
        filter_dead_feed=True,
    )


def filter_hmm_7col(hmm_model: CausalForwardHMMv2, feat_df: pd.DataFrame) -> np.ndarray:
    """
    Strictly causal forward filtering returning `(N, 7)` float64:
      [p_shock, entropy_norm, kl_stationary, dq_speed, p_calm, p_active, state_idx]
    """
    x_hmm = np.column_stack([
        feat_df["log_rng_rel"].to_numpy(dtype=np.float64),
        feat_df["log_path_rel"].to_numpy(dtype=np.float64),
    ])
    fo = hmm_model.filter_sequence(x_hmm)
    alphas = np.asarray(fo.alphas, dtype=np.float64)
    p_calm = alphas[:, 0] if alphas.shape[1] >= 1 else np.zeros(len(x_hmm), dtype=np.float64)
    p_active = alphas[:, 1] if alphas.shape[1] >= 2 else np.zeros(len(x_hmm), dtype=np.float64)
    states = np.asarray(fo.states, dtype=np.float64)
    return np.column_stack([
        fo.p_shock,
        fo.entropy_norm,
        fo.kl_stationary,
        fo.dq_speed,
        p_calm,
        p_active,
        states,
    ])


def compute_exact_1m_labels(
    bar_ts: np.ndarray,
    bar_close: np.ndarray,
    bar_atr: np.ndarray,
    m1_ts: np.ndarray,
    m1_h: np.ndarray,
    m1_l: np.ndarray,
    m1_c: np.ndarray,
    bar_sec: int = BAR_SEC,
    horizons: Sequence[int] = HORIZONS_ALL,
    mfe_horizons: Sequence[int] = MFE_HORIZONS,
) -> Dict[str, np.ndarray]:
    """
    Compute exact 1m-based forward direction & MFE labels strictly AFTER bar close (`bar_ts + bar_sec`).

    Convention verified on Master CSVs:
      - A bar with `Start_Timestamp = t0` covers `[t0, t0 + bar_sec)` and closes at `t0 + bar_sec`.
      - The first future 1m bar strictly after close has `Start_Timestamp = t0 + bar_sec`,
        closing at `t0 + bar_sec + 60` (+1m).
    """
    n = len(bar_ts)
    n_h = len(horizons)
    n_mfe = len(mfe_horizons)
    max_h = max(max(horizons), max(mfe_horizons))
    n_m1 = len(m1_ts)

    close_ts = bar_ts.astype(np.int64) + int(bar_sec)
    k0 = np.searchsorted(m1_ts, close_ts, side="left")

    # Sanity invariant: zero overlap between signal bar and future 1m bars
    valid_k0 = k0 < n_m1
    if np.any(valid_k0):
        assert np.all(m1_ts[k0[valid_k0]] >= close_ts[valid_k0]), "Overlap detected in 1m label start!"

    ret_pts = np.full((n, n_h), np.nan, dtype=np.float32)
    y_dir = np.full((n, n_h), np.nan, dtype=np.float32)
    valid_dir = np.zeros((n, n_h), dtype=bool)

    for j, h in enumerate(horizons):
        k_end = k0 + (h - 1)
        ok = (k_end < n_m1) & (k0 < n_m1)
        if np.any(ok):
            idx_ok = np.flatnonzero(ok)
            s_ok = m1_ts[k0[idx_ok]] == close_ts[idx_ok]
            e_ok = m1_ts[k_end[idx_ok]] == (close_ts[idx_ok] + (h - 1) * M1_SEC)
            full_ok = idx_ok[s_ok & e_ok]
            if len(full_ok) > 0:
                rp = m1_c[k0[full_ok] + (h - 1)] - bar_close[full_ok]
                ret_pts[full_ok, j] = rp.astype(np.float32)
                y_dir[full_ok, j] = (rp > 0.0).astype(np.float32)
                valid_dir[full_ok, j] = True

    # Exact forward MFE (max favorable move in either direction) normalized by ATR
    mfe_max_atr = np.full((n, n_mfe), np.nan, dtype=np.float32)
    mfe_up_atr = np.full((n, n_mfe), np.nan, dtype=np.float32)
    mfe_dn_atr = np.full((n, n_mfe), np.nan, dtype=np.float32)
    valid_mfe = np.zeros((n, n_mfe), dtype=bool)

    atr_safe = np.maximum(bar_atr.astype(np.float64), 1e-6)
    for j, h in enumerate(mfe_horizons):
        k_end = k0 + (h - 1)
        ok = (k_end < n_m1) & (k0 < n_m1) & np.isfinite(bar_atr) & (bar_atr > 0.0)
        idx_ok = np.flatnonzero(ok)
        if len(idx_ok) == 0:
            continue
        s_ok = m1_ts[k0[idx_ok]] == close_ts[idx_ok]
        e_ok = m1_ts[k_end[idx_ok]] == (close_ts[idx_ok] + (h - 1) * M1_SEC)
        full_ok = idx_ok[s_ok & e_ok]
        if len(full_ok) == 0:
            continue
        ks = k0[full_ok]
        # Vectorized window max/min over small horizon h (5 or 10)
        offsets = np.arange(h, dtype=np.int64)[None, :]
        win_idx = ks[:, None] + offsets
        hi_max = m1_h[win_idx].max(axis=1)
        lo_min = m1_l[win_idx].min(axis=1)
        bc = bar_close[full_ok]
        up_m = np.maximum(0.0, hi_max - bc) / atr_safe[full_ok]
        dn_m = np.maximum(0.0, bc - lo_min) / atr_safe[full_ok]
        mx_m = np.maximum(up_m, dn_m)
        mfe_up_atr[full_ok, j] = np.clip(up_m, 0.0, 20.0).astype(np.float32)
        mfe_dn_atr[full_ok, j] = np.clip(dn_m, 0.0, 20.0).astype(np.float32)
        mfe_max_atr[full_ok, j] = np.clip(mx_m, 0.0, 20.0).astype(np.float32)
        valid_mfe[full_ok, j] = True

    label_end_ts = close_ts + max_h * M1_SEC
    return {
        "close_ts": close_ts,
        "label_end_ts": label_end_ts,
        "ret_pts": ret_pts,
        "y_dir": y_dir,
        "valid_dir": valid_dir,
        "mfe_up_atr": mfe_up_atr,
        "mfe_dn_atr": mfe_dn_atr,
        "mfe_max_atr": mfe_max_atr,
        "valid_mfe": valid_mfe,
        "all_valid": np.all(valid_dir, axis=1) & np.all(valid_mfe, axis=1),
    }


def build_phase_shifted_5m_streams(
    m1_ts: np.ndarray,
    m1_o: np.ndarray,
    m1_h: np.ndarray,
    m1_l: np.ndarray,
    m1_c: np.ndarray,
    start_ts: int,
    end_ts: int,
    warmup_sec: int = 86400 * 5,
) -> Dict[int, pd.DataFrame]:
    """
    Build 5 strictly causal phase-interleaved 5m OHLC DataFrames from 1m bars.
    Phase `p in {0,1,2,3,4}` groups contiguous 5-minute buckets shifted by `p*60s`.
    Phase 0 matches native Master CSV 5m bars (`Start_Timestamp % 300 == 0`).
    """
    i0 = int(np.searchsorted(m1_ts, start_ts - warmup_sec, side="left"))
    i1 = int(np.searchsorted(m1_ts, end_ts, side="right"))
    ts = m1_ts[i0:i1]
    o = m1_o[i0:i1]
    h = m1_h[i0:i1]
    l = m1_l[i0:i1]
    c = m1_c[i0:i1]

    out: Dict[int, pd.DataFrame] = {}
    for p in range(5):
        shift = p * M1_SEC
        bar_id = ((ts - shift) // BAR_SEC) * BAR_SEC + shift
        changes = np.flatnonzero(np.diff(bar_id) != 0) + 1
        starts = np.concatenate(([0], changes))
        ends = np.concatenate((changes, [len(ts)]))
        counts = ends - starts
        # Require full 5m bars (at least 1 tick; keep all closed buckets strictly inside range)
        b_ts = bar_id[starts]
        keep = (b_ts + BAR_SEC <= end_ts) & (counts >= 1)
        starts = starts[keep]
        ends = ends[keep]
        b_ts = b_ts[keep]
        dt = pd.to_datetime(b_ts, unit="s", utc=True)
        out[p] = pd.DataFrame({
            "dt": dt,
            "ts": b_ts.astype(np.int64),
            "year": dt.year.astype(np.int32),
            "open": o[starts].astype(np.float64),
            "high": np.maximum.reduceat(h, starts).astype(np.float64),
            "low": np.minimum.reduceat(l, starts).astype(np.float64),
            "close": c[ends - 1].astype(np.float64),
            "n_1m": (ends - starts).astype(np.int32),
        })
    return out


def make_expanding_splits(
    entry_ts: np.ndarray,
    label_end_ts: np.ndarray,
    test_year: int,
    embargo_sec: int,
    fit_frac: float = 0.85,
) -> Dict[str, np.ndarray]:
    """
    Strictly purged + embargoed expanding walk-forward split with inner validation.
      - Test window: `[test_year-01-01, (test_year+1)-01-01)`
      - Train pool: `label_end_ts < test_start_ts - embargo_sec`
      - Inside train pool: chronological `fit` (first `fit_frac`) and `inner_val` (rest),
        separated by an ADDITIONAL `embargo_sec` purge+embargo gap!
    """
    test_start_ts = int(pd.Timestamp(f"{test_year}-01-01T00:00:00Z").timestamp())
    test_end_ts = int(pd.Timestamp(f"{test_year + 1}-01-01T00:00:00Z").timestamp())
    return make_cutoff_split(entry_ts, label_end_ts, test_start_ts, test_end_ts, embargo_sec, fit_frac)


def make_cutoff_split(
    entry_ts: np.ndarray,
    label_end_ts: np.ndarray,
    test_start_ts: int,
    test_end_ts: int,
    embargo_sec: int,
    fit_frac: float = 0.85,
) -> Dict[str, np.ndarray]:
    """General purged+embargoed chronological split with internal `fit` / `inner_val` gap."""
    train_pool_mask = (entry_ts < test_start_ts - embargo_sec) & (label_end_ts < test_start_ts - embargo_sec)
    test_mask = (entry_ts >= test_start_ts) & (entry_ts < test_end_ts)
    tr_idx = np.flatnonzero(train_pool_mask)
    if len(tr_idx) == 0:
        empty = np.zeros_like(train_pool_mask, dtype=bool)
        return {
            "fit_mask": empty,
            "val_mask": empty,
            "test_mask": test_mask,
            "fit_end_ts": int(test_start_ts - embargo_sec),
            "val_start_ts": int(test_start_ts - embargo_sec),
            "test_start_ts": int(test_start_ts),
            "test_end_ts": int(test_end_ts),
        }

    split_pos = int(len(tr_idx) * fit_frac)
    val_start_ts = int(entry_ts[tr_idx[min(split_pos, len(tr_idx) - 1)]])
    fit_end_ts = val_start_ts - int(embargo_sec)
    fit_mask = train_pool_mask & (entry_ts < fit_end_ts) & (label_end_ts < fit_end_ts)
    val_mask = train_pool_mask & (entry_ts >= val_start_ts)

    return {
        "fit_mask": fit_mask,
        "val_mask": val_mask,
        "test_mask": test_mask,
        "fit_end_ts": int(fit_end_ts),
        "val_start_ts": int(val_start_ts),
        "test_start_ts": int(test_start_ts),
        "test_end_ts": int(test_end_ts),
    }


def compute_atr_array(df: pd.DataFrame) -> np.ndarray:
    return compute_atr14(
        df["high"].to_numpy(dtype=np.float64),
        df["low"].to_numpy(dtype=np.float64),
        df["close"].to_numpy(dtype=np.float64),
    )


def get_base_feature_cols() -> List[str]:
    return list(BAR_PRICE_COLS) + list(HMM_FEATURE_COLS)
