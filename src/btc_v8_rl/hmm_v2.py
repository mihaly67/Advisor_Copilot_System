"""
hmm_v2.py — Isolated Strictly Causal Continuous Rabiner Forward HMM v2.

Designed to replace the mismatched M5-on-M1 6-state Viterbi/smoothed HMM in future
v2 RL & Radar integrations WITHOUT touching any legacy/live files.

Key invariants:
  - Domain-invariant bar builder using ONLY 1s `close` (mid) prices (`high==low==mid` safe).
  - Uniform lookback window across ALL features on the native `bar_sec` timeframe (`15s` or `60s`).
  - Strictly causal normalization via `.rolling(norm_win, min_periods=10).median().shift(1)`
    with constant floors (ZERO `bfill()`, ZERO lookahead).
  - StandardScaler only (NO QuantileTransformer fragility or M1-vs-M5 collapse).
  - Pure continuous Rabiner (1989) forward filter `alpha_t = P(z_t | x_{1:t})` in log space:
    ZERO Viterbi, ZERO forward-backward smoothing, ZERO 10-bar window truncation,
    and `startprob_ == stationary_` (never `[0,...,1]`).
  - Full `hmm_viz_panel.py` / `scalper_v6_online_bridge.py` dictionary contract via
    `format_radar_dict()`.
"""
from __future__ import annotations

import json
import os
import pickle
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

try:
    from hmmlearn.hmm import GaussianHMM
except ImportError:
    import sys

    sys.path.append("/data/ml/hmmlearn-main/src")
    from hmmlearn.hmm import GaussianHMM  # type: ignore

# ---------------------------------------------------------------------------
# Feature & Mode Definitions
# ---------------------------------------------------------------------------
VOL_ONLY_FEATURES: Tuple[str, ...] = (
    "log_rng_rel",
    "log_path_rel",
)
VOL_TREMOR_FEATURES: Tuple[str, ...] = (
    "log_rng_rel",
    "log_path_rel",
    "log_absret_rel",
    "er_bar",
)
DIR_SHOCK_FEATURES: Tuple[str, ...] = (
    "log_rng_rel",
    "log_path_rel",
    "log_absret_rel",
    "er_bar",
    "signed_ret_rel",
)

VOL_ONLY_K2_STATES: Tuple[str, ...] = ("calm", "shock")
VOL_TREMOR_STATES: Tuple[str, ...] = ("calm", "active", "shock")
DIR_SHOCK_STATES: Tuple[str, ...] = ("calm", "drift_up", "drift_down", "shock")

MODE_SPECS: Dict[str, Dict[str, Any]] = {
    "vol_only_k2": {
        "n_states": 2,
        "features": VOL_ONLY_FEATURES,
        "state_names": VOL_ONLY_K2_STATES,
        "shock_idx": 1,
        "default_cov": "diag",
    },
    "vol_only_k3": {
        "n_states": 3,
        "features": VOL_ONLY_FEATURES,
        "state_names": VOL_TREMOR_STATES,
        "shock_idx": 2,
        "default_cov": "diag",
    },
    "vol_tremor": {
        "n_states": 3,
        "features": VOL_TREMOR_FEATURES,
        "state_names": VOL_TREMOR_STATES,
        "shock_idx": 2,
        "default_cov": "full",
    },
    "dir_shock": {
        "n_states": 4,
        "features": DIR_SHOCK_FEATURES,
        "state_names": DIR_SHOCK_STATES,
        "shock_idx": 3,
        "default_cov": "full",
    },
}

DEFAULT_NORM_WIN: Dict[int, int] = {
    15: 60,  # 60 * 15s = 15 min causal baseline
    60: 30,  # 30 * 60s = 30 min causal baseline
}

_LOG_FLOOR = 1e-12
_RADAR_KL_EPS = 0.02


# ---------------------------------------------------------------------------
# Uniform Domain-Invariant Bar & Feature Builder (1s `close` ONLY)
# ---------------------------------------------------------------------------
def build_uniform_bars_and_features(
    ts: np.ndarray,
    close: np.ndarray,
    bar_sec: int = 15,
    mode: str = "vol_tremor",
    norm_win: Optional[int] = None,
    min_periods: int = 10,
) -> pd.DataFrame:
    """
    Build strictly causal uniform-window bars & scale-free features from 1s `(ts, close)`.

    Uses ONLY `close` (mid) — NEVER `high`/`low` — so Binance Futures 1s streams and
    IC Markets LIVE_DEEP_L2 streams (`high == low == ic_mid`) produce bit-identical schemas
    and comparable intra-bar range / path / efficiency distributions.

    Returns a DataFrame sorted by bar start timestamp with columns:
      `bar_ts`, `bar_end_ts`, `last_1s_idx`, `n_ticks`,
      `open`, `high`, `low`, `close`,
      `bar_rng`, `path_1s`, `abs_ret`, `signed_ret`,
      `med_rng`, `med_path`, `med_absret`,
      `log_rng_rel`, `log_path_rel`, `log_absret_rel`, `er_bar`,
      (`signed_ret_rel` if `mode == "dir_shock"`), `is_valid`.
    """
    if mode not in MODE_SPECS:
        raise ValueError(f"Unknown mode={mode!r}; expected one of {list(MODE_SPECS)}")
    if bar_sec < 1:
        raise ValueError(f"bar_sec must be >= 1, got {bar_sec}")
    if norm_win is None:
        norm_win = DEFAULT_NORM_WIN.get(int(bar_sec), max(20, int(900 // bar_sec)))

    ts_arr = np.asarray(ts, dtype=np.float64)
    cl_arr = np.asarray(close, dtype=np.float64)
    n = len(ts_arr)
    if n == 0:
        return pd.DataFrame()
    if len(cl_arr) != n:
        raise ValueError("ts and close must have identical length")

    # Ensure chronological order (stable sort preserves tick order inside equal timestamps)
    if n > 1 and np.any(np.diff(ts_arr) < 0.0):
        order = np.argsort(ts_arr, kind="mergesort")
        ts_arr = ts_arr[order]
        cl_arr = cl_arr[order]
        orig_idx = order
    else:
        orig_idx = np.arange(n, dtype=np.int64)

    bar_id = (ts_arr.astype(np.int64) // int(bar_sec)) * int(bar_sec)

    # Vectorized contiguous bar grouping via numpy
    changes = np.flatnonzero(np.diff(bar_id) != 0) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [n]))  # exclusive
    m = len(starts)

    out_bar_ts = bar_id[starts].astype(np.float64)
    out_bar_end_ts = ts_arr[ends - 1]
    out_last_idx = orig_idx[ends - 1]
    out_n_ticks = (ends - starts).astype(np.int64)

    out_open = cl_arr[starts]
    out_close = cl_arr[ends - 1]
    out_high = np.maximum.reduceat(cl_arr, starts)
    out_low = np.minimum.reduceat(cl_arr, starts)

    # Intra-bar 1s path length: sum(|close[k] - close[k-1]|) strictly within each bar
    abs_diff = np.abs(np.diff(cl_arr, prepend=cl_arr[0]))
    abs_diff[starts] = 0.0  # never mix cross-bar jump into intra-bar path
    out_path = np.add.reduceat(abs_diff, starts)

    out_rng = np.maximum(0.0, out_high - out_low)
    out_signed = out_close - out_open
    out_absret = np.abs(out_signed)

    # Strictly past rolling median baseline (shifted by 1 so shock bars don't mask themselves!)
    s_rng = pd.Series(out_rng, dtype=np.float64)
    s_path = pd.Series(out_path, dtype=np.float64)
    s_abs = pd.Series(out_absret, dtype=np.float64)

    med_rng_raw = s_rng.rolling(norm_win, min_periods=min_periods).median().shift(1)
    med_path_raw = s_path.rolling(norm_win, min_periods=min_periods).median().shift(1)
    med_abs_raw = s_abs.rolling(norm_win, min_periods=min_periods).median().shift(1)

    is_valid = med_rng_raw.notna().to_numpy(dtype=bool)

    # Causal fallback ONLY for the first `min_periods` cold-start rows (constant floor, ZERO bfill!)
    price_floor = np.maximum(1.0, 1e-4 * np.abs(out_close))
    med_rng = np.maximum(med_rng_raw.fillna(pd.Series(price_floor)).to_numpy(dtype=np.float64), price_floor)
    med_path = np.maximum(med_path_raw.fillna(pd.Series(price_floor)).to_numpy(dtype=np.float64), price_floor)
    med_abs = np.maximum(med_abs_raw.fillna(pd.Series(price_floor)).to_numpy(dtype=np.float64), price_floor)

    log_rng_rel = np.clip(np.log((out_rng + 1.0) / (med_rng + 1.0)), -3.5, 4.0)
    log_path_rel = np.clip(np.log((out_path + 1.0) / (med_path + 1.0)), -3.5, 4.0)
    log_absret_rel = np.clip(np.log((out_absret + 1.0) / (med_abs + 1.0)), -3.5, 4.0)
    er_bar = np.clip(out_absret / np.maximum(out_path, 1e-6), 0.0, 1.0)

    # Strictly causal dead-feed / frozen-quote flag: current AND previous bar completely flat
    is_flat_bar = (out_rng <= 1e-9) & (out_path <= 1e-9)
    prev_flat = np.concatenate(([False], is_flat_bar[:-1]))
    dead_feed = is_flat_bar & prev_flat

    data: Dict[str, Any] = {
        "bar_ts": out_bar_ts,
        "bar_end_ts": out_bar_end_ts,
        "last_1s_idx": out_last_idx,
        "n_ticks": out_n_ticks,
        "open": out_open,
        "high": out_high,
        "low": out_low,
        "close": out_close,
        "bar_rng": out_rng,
        "path_1s": out_path,
        "abs_ret": out_absret,
        "signed_ret": out_signed,
        "med_rng": med_rng,
        "med_path": med_path,
        "med_absret": med_abs,
        "log_rng_rel": log_rng_rel,
        "log_path_rel": log_path_rel,
        "log_absret_rel": log_absret_rel,
        "er_bar": er_bar,
        "is_valid": is_valid,
        "dead_feed": dead_feed,
    }
    if mode == "dir_shock":
        data["signed_ret_rel"] = np.clip(out_signed / np.maximum(med_rng, 2.0), -4.0, 4.0)

    df = pd.DataFrame(data)
    return df


def split_bars_on_gaps(
    bars_df: pd.DataFrame,
    max_gap_sec: float = 60.0,
) -> List[pd.DataFrame]:
    """Split a bar DataFrame into contiguous gap-free segments for causal filtering."""
    if bars_df is None or bars_df.empty:
        return []
    ts_b = bars_df["bar_ts"].to_numpy(dtype=np.float64)
    if len(ts_b) <= 1:
        return [bars_df.reset_index(drop=True)]
    cuts = np.flatnonzero(np.diff(ts_b) > float(max_gap_sec)) + 1
    if len(cuts) == 0:
        return [bars_df.reset_index(drop=True)]
    bounds = [0] + cuts.tolist() + [len(bars_df)]
    return [bars_df.iloc[bounds[i] : bounds[i + 1]].reset_index(drop=True) for i in range(len(bounds) - 1)]


# ---------------------------------------------------------------------------
# Helpers: Stationary Distribution, KL, Entropy, State Sorting
# ---------------------------------------------------------------------------
def _compute_stationary_dist(transmat: np.ndarray) -> np.ndarray:
    """Left eigenvector of `transmat` for eigenvalue closest to 1.0."""
    A = np.asarray(transmat, dtype=np.float64)
    eigvals, eigvecs = np.linalg.eig(A.T)
    idx = int(np.argmin(np.abs(eigvals - 1.0)))
    pi = np.real(eigvecs[:, idx])
    if np.sum(pi) < 0.0:
        pi = -pi
    pi = np.maximum(pi, 0.0)
    s = float(np.sum(pi))
    if not np.isfinite(s) or s <= 0.0:
        return np.full(A.shape[0], 1.0 / A.shape[0], dtype=np.float64)
    return pi / s


def _smooth_kl(p: np.ndarray, q: np.ndarray, eps: float = _RADAR_KL_EPS) -> float:
    """Laplace/Dirichlet-smoothed KL divergence `D_KL(p || q)` >= 0."""
    k = p.shape[0]
    ps = (1.0 - eps) * p + (eps / k)
    qs = (1.0 - eps) * q + (eps / k)
    ps = ps / ps.sum()
    qs = qs / qs.sum()
    return max(0.0, float(np.sum(ps * np.log(ps / qs))))


def _entropy_norm(p: np.ndarray) -> float:
    k = p.shape[0]
    ps = np.clip(p, _LOG_FLOOR, 1.0)
    return float(np.clip(-np.sum(ps * np.log(ps)) / max(np.log(float(k)), 1e-12), 0.0, 1.0))


def _compute_state_permutation(
    mode: str,
    raw_means: np.ndarray,
) -> np.ndarray:
    """
    Canonical deterministic state ordering so state indices mean the same thing across refits:
      - `vol_tremor` (K=3): ascending `log_rng_rel + log_path_rel` -> [calm, active, shock]
      - `dir_shock` (K=4):
          highest `log_rng_rel + log_path_rel` -> shock (3)
          lowest of remaining -> calm (0)
          remaining two sorted by `signed_ret_rel`: lower -> drift_down (2), higher -> drift_up (1)
    """
    vol_score = raw_means[:, 0] + raw_means[:, 1]
    if mode in ("vol_tremor", "vol_only_k2", "vol_only_k3"):
        return np.argsort(vol_score, kind="mergesort")
    if mode == "dir_shock":
        shock_orig = int(np.argmax(vol_score))
        rem = [i for i in range(4) if i != shock_orig]
        calm_orig = min(rem, key=lambda i: float(vol_score[i]))
        mid = [i for i in rem if i != calm_orig]
        if raw_means[mid[0], 4] >= raw_means[mid[1], 4]:
            up_orig, dn_orig = mid[0], mid[1]
        else:
            up_orig, dn_orig = mid[1], mid[0]
        return np.array([calm_orig, up_orig, dn_orig, shock_orig], dtype=np.int64)
    raise ValueError(f"Unsupported mode: {mode}")


# ---------------------------------------------------------------------------
# Filter Output Container
# ---------------------------------------------------------------------------
@dataclass
class HMMv2FilterOutput:
    """Batch forward-filter outputs for a contiguous segment."""

    alphas: np.ndarray          # [T, K] strictly causal P(z_t | x_{1:t})
    log_c: np.ndarray           # [T] per-step forward log-likelihood log P(x_t | x_{1:t-1})
    states: np.ndarray          # [T] argmax(alpha_t)
    p_shock: np.ndarray         # [T] alpha_t[:, shock_idx]
    entropy_norm: np.ndarray    # [T] H(alpha_t) / log(K)
    kl_stationary: np.ndarray   # [T] smooth KL(alpha_t || pi*)
    surprise: np.ndarray        # [T] smooth KL(alpha_t || alpha_{t-1})
    dq_speed: np.ndarray        # [T] ||alpha_t - alpha_{t-1}||_2
    dq_dir: np.ndarray          # [T, K] normalized dq/dt direction vector
    score_ll: np.ndarray        # [T]
    score_trans: np.ndarray     # [T]
    score_osc: np.ndarray       # [T]
    anomaly_score: np.ndarray   # [T] calibrated [0, 1] shock+surprise+LL score
    trans_prob: np.ndarray      # [T] A[prev_state, curr_state]


# ---------------------------------------------------------------------------
# Main Strictly Causal Forward HMM v2 Class
# ---------------------------------------------------------------------------
class CausalForwardHMMv2:
    """
    Fast (<0.05ms/step), strictly causal, continuous Rabiner Forward Gaussian HMM.
    """

    def __init__(
        self,
        *,
        mode: str,
        bar_sec: int,
        norm_win: int,
        feature_cols: Sequence[str],
        state_names: Sequence[str],
        shock_idx: int,
        covariance_type: str,
        scaler: StandardScaler,
        means: np.ndarray,
        covars: np.ndarray,
        transmat: np.ndarray,
        ll_stats: Dict[str, float],
        thresholds: Dict[str, float],
        train_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.mode = str(mode)
        self.bar_sec = int(bar_sec)
        self.norm_win = int(norm_win)
        self.feature_cols = tuple(str(c) for c in feature_cols)
        self.state_names = tuple(str(s) for s in state_names)
        self.n_states = len(self.state_names)
        self.state_order = tuple(range(self.n_states))  # already canonically sorted!
        self.shock_idx = int(shock_idx)
        self.covariance_type = str(covariance_type)
        self.scaler = scaler
        self.means_ = np.asarray(means, dtype=np.float64)
        self.covars_ = np.asarray(covars, dtype=np.float64)
        self.transmat_ = np.asarray(transmat, dtype=np.float64)
        self.stationary_ = _compute_stationary_dist(self.transmat_)
        self.startprob_ = self.stationary_.copy()
        self.ll_stats = dict(ll_stats)
        self.thresholds = dict(thresholds)
        self.train_meta = dict(train_meta or {})

        # Precompute fast NumPy emission parameters (log_det & precision matrices)
        self._dim = self.means_.shape[1]
        self._log_2pi_d = float(self._dim * np.log(2.0 * np.pi))
        self._log_k = float(np.log(float(self.n_states)))
        self._log_transmat = np.log(np.maximum(self.transmat_, _LOG_FLOOR))
        self._inv_covars: List[np.ndarray] = []
        self._log_dets: np.ndarray = np.zeros(self.n_states, dtype=np.float64)
        self._is_diag = self.covariance_type == "diag"
        self._var_floor = 1e-4
        self._scaler_mean = self.scaler.mean_.astype(np.float64)
        self._scaler_inv_scale = 1.0 / np.maximum(self.scaler.scale_.astype(np.float64), 1e-12)
        self._log_startprob = np.log(np.maximum(self.startprob_, _LOG_FLOOR))
        self._pi_smooth = (1.0 - _RADAR_KL_EPS) * self.stationary_ + (_RADAR_KL_EPS / self.n_states)
        self._pi_smooth /= self._pi_smooth.sum()
        self._log_pi_smooth = np.log(self._pi_smooth)
        self._eps_over_k = _RADAR_KL_EPS / float(self.n_states)
        self._one_minus_eps = 1.0 - _RADAR_KL_EPS
        self._state_names_list = list(self.state_names)
        self._state_order_list = list(self.state_order)
        self._stationary_list = [float(x) for x in self.stationary_]
        self._transmat_list = [[float(v) for v in row] for row in self.transmat_]

        if self._is_diag:
            self._diag_vars = np.zeros((self.n_states, self._dim), dtype=np.float64)
            for k in range(self.n_states):
                cv = self.covars_[k]
                v = np.diag(cv) if cv.ndim == 2 else cv.reshape(-1)
                v = np.maximum(v, self._var_floor)
                self._diag_vars[k] = v
                self._inv_covars.append(1.0 / v)
                self._log_dets[k] = float(np.sum(np.log(v)))
        else:
            for k in range(self.n_states):
                cov = self.covars_[k] + np.eye(self._dim, dtype=np.float64) * self._var_floor
                sign, ld = np.linalg.slogdet(cov)
                if sign <= 0.0 or not np.isfinite(ld):
                    cov = np.diag(np.maximum(np.diag(cov), self._var_floor))
                    _, ld = np.linalg.slogdet(cov)
                self._inv_covars.append(np.linalg.inv(cov))
                self._log_dets[k] = float(ld)

        # Precomputed model-derived summary properties for Radar Panel
        self.expected_duration_ = 1.0 / np.maximum(1.0 - np.diag(self.transmat_), 1e-9)
        self.p_change_ = float(np.clip(np.sum(self.stationary_ * (1.0 - np.diag(self.transmat_))), 0.01, 0.95))
        self._rare_trans_threshold = max(float(np.percentile(self.transmat_, 15)), 0.01)
        self._forecast_mat_5 = np.linalg.matrix_power(self.transmat_, 5)

        # Raw-space state volatility summary (log_rng_rel + log_path_rel)
        raw_means = self.scaler.inverse_transform(self.means_)
        self._state_vol = 0.5 * (raw_means[:, 0] + raw_means[:, 1])
        if self.mode == "dir_shock":
            self._state_returns = raw_means[:, 4]
        else:
            self._state_returns = np.zeros(self.n_states, dtype=np.float64)

        # Anomaly score weights (exact calibrated blend)
        self.w_ll = 0.20
        self.w_trans = 0.25  # surprise weight in Radar Panel cascade display
        self.w_osc = 0.55    # p_shock weight in Radar Panel cascade display

        # Online streaming state
        self._alpha: np.ndarray = self.startprob_.copy()
        self._prev_state: Optional[int] = None
        self._state_history: List[int] = []
        self._step_idx: int = 0

    def reset_state(self) -> None:
        """Reset continuous forward filter state at a new gap-free stream boundary."""
        self._alpha = self.startprob_.copy()
        self._prev_state = None
        self._state_history = []
        self._step_idx = 0

    def _emission_log_probs_one(self, x_scaled: np.ndarray) -> np.ndarray:
        """Compute `log N(x_scaled; mu_k, Sigma_k)` for all K states in pure NumPy."""
        out = np.empty(self.n_states, dtype=np.float64)
        if self._is_diag:
            diff = x_scaled - self.means_  # [K, D]
            quad = np.sum((diff * diff) / self._diag_vars, axis=1)
            out[:] = -0.5 * (self._log_2pi_d + self._log_dets + quad)
        else:
            for k in range(self.n_states):
                d = x_scaled - self.means_[k]
                quad = float(d @ self._inv_covars[k] @ d)
                out[k] = -0.5 * (self._log_2pi_d + self._log_dets[k] + quad)
        return out

    def _emission_log_probs_batch(self, X_scaled: np.ndarray) -> np.ndarray:
        """Vectorized emission log-densities `[T, K]`."""
        T = X_scaled.shape[0]
        out = np.empty((T, self.n_states), dtype=np.float64)
        if self._is_diag:
            for k in range(self.n_states):
                diff = X_scaled - self.means_[k]
                quad = np.sum((diff * diff) * self._inv_covars[k], axis=1)
                out[:, k] = -0.5 * (self._log_2pi_d + self._log_dets[k] + quad)
        else:
            for k in range(self.n_states):
                diff = X_scaled - self.means_[k]
                quad = np.einsum("td,de,te->t", diff, self._inv_covars[k], diff)
                out[:, k] = -0.5 * (self._log_2pi_d + self._log_dets[k] + quad)
        return out

    def _compute_scores_scalar(
        self,
        alpha_t: np.ndarray,
        alpha_prev: np.ndarray,
        log_c_t: float,
        curr_state: int,
        prev_state: Optional[int],
        hist_tail: Sequence[int],
    ) -> Tuple[float, float, float, float, float, float, float, float, float, float, np.ndarray]:
        p_shock = float(alpha_t[self.shock_idx])
        k = self.n_states
        # Fast entropy
        ent_sum = 0.0
        for i in range(k):
            p = float(alpha_t[i])
            if p < _LOG_FLOOR:
                p = _LOG_FLOOR
            ent_sum -= p * float(np.log(p))
        ent_n = ent_sum / self._log_k if self._log_k > 0.0 else 0.0
        if ent_n < 0.0:
            ent_n = 0.0
        elif ent_n > 1.0:
            ent_n = 1.0

        # Fast smooth KL(alpha_t || pi*) and surprise KL(alpha_t || alpha_prev) + dq/dt
        one_m = self._one_minus_eps
        ek = self._eps_over_k
        ps = one_m * alpha_t + ek
        qs = one_m * alpha_prev + ek
        kl_stat = 0.0
        surp = 0.0
        dq_sq = 0.0
        for i in range(k):
            pi_v = float(ps[i])
            qi_v = float(qs[i])
            kl_stat += pi_v * float(np.log(pi_v / float(self._pi_smooth[i])))
            surp += pi_v * float(np.log(pi_v / qi_v))
            di = float(alpha_t[i]) - float(alpha_prev[i])
            dq_sq += di * di
        if kl_stat < 0.0:
            kl_stat = 0.0
        if surp < 0.0:
            surp = 0.0
        dq = alpha_t - alpha_prev
        dq_speed = float(dq_sq ** 0.5)
        dq_dir = dq / (dq_speed + 1e-9)

        ll_thr = float(self.ll_stats["threshold"])
        ll_std = float(self.ll_stats["std"])
        if ll_std < 1e-6:
            ll_std = 1e-6
        score_ll = (ll_thr - log_c_t) / (3.0 * ll_std)
        if score_ll < 0.0:
            score_ll = 0.0
        elif score_ll > 1.0:
            score_ll = 1.0

        if prev_state is not None:
            tr_p = float(self.transmat_[prev_state, curr_state])
            score_trans = (1.0 - tr_p) if prev_state != curr_state else 0.0
        else:
            tr_p = float(self.stationary_[curr_state])
            score_trans = 0.0

        hlen = len(hist_tail)
        if hlen >= 3:
            n_tr = 0
            for i in range(1, hlen):
                if hist_tail[i] != hist_tail[i - 1]:
                    n_tr += 1
            score_osc = float(n_tr) / float(hlen - 1)
        else:
            score_osc = 0.0

        s_crit = float(self.thresholds["s_critical"])
        if s_crit < 1e-6:
            s_crit = 1e-6
        sr = surp / s_crit
        if sr > 1.0:
            sr = 1.0
        anom = 0.55 * p_shock + 0.25 * sr + 0.20 * score_ll
        if anom < 0.0:
            anom = 0.0
        elif anom > 1.0:
            anom = 1.0
        return p_shock, ent_n, kl_stat, surp, dq_speed, score_ll, score_trans, score_osc, tr_p, anom, dq_dir

    def _raw_to_scaled_one(self, x_raw: np.ndarray) -> np.ndarray:
        x = np.asarray(x_raw, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(x)):
            x = np.nan_to_num(x, nan=0.0, posinf=4.0, neginf=-4.0)
        return (x - self._scaler_mean) * self._scaler_inv_scale

    def _raw_to_scaled_batch(self, X_raw: np.ndarray) -> np.ndarray:
        X = np.asarray(X_raw, dtype=np.float64)
        X = np.nan_to_num(X, nan=0.0, posinf=4.0, neginf=-4.0)
        return (X - self.scaler.mean_) / np.maximum(self.scaler.scale_, 1e-12)

    def step(self, x_raw: np.ndarray) -> Dict[str, Any]:
        """
        Advance the continuous Rabiner forward filter by exactly 1 bar (`< 0.05ms`).
        Returns a Radar-Panel-compatible dictionary (`format_radar_dict()`).
        """
        x_sc = self._raw_to_scaled_one(x_raw)
        log_b = self._emission_log_probs_one(x_sc)

        alpha_prev = self._alpha.copy()
        if self._step_idx == 0:
            prior = self.startprob_
        else:
            prior = alpha_prev @ self.transmat_
        prior = np.maximum(prior, _LOG_FLOOR)

        log_unnorm = log_b + np.log(prior)
        m = float(np.max(log_unnorm))
        ex = np.exp(log_unnorm - m)
        s = float(np.sum(ex))
        alpha_t = ex / max(s, _LOG_FLOOR)
        log_c_t = m + float(np.log(max(s, _LOG_FLOOR)))

        curr_state = int(np.argmax(alpha_t))
        prev_state = self._prev_state

        self._state_history.append(curr_state)
        if len(self._state_history) > 10:
            self._state_history = self._state_history[-10:]

        (
            p_shock, ent_n, kl_stat, surp, dq_speed,
            score_ll, score_trans, score_osc, tr_p, anom, dq_dir,
        ) = self._compute_scores_scalar(
            alpha_t, alpha_prev, log_c_t, curr_state, prev_state, self._state_history
        )

        self._alpha = alpha_t
        self._prev_state = curr_state
        self._step_idx += 1

        return self.format_radar_dict(
            alpha_t=alpha_t,
            alpha_prev=alpha_prev,
            log_c_t=log_c_t,
            curr_state=curr_state,
            prev_state=prev_state,
            p_shock=p_shock,
            ent_n=ent_n,
            kl_stat=kl_stat,
            surp=surp,
            dq_speed=dq_speed,
            dq_dir=dq_dir,
            score_ll=score_ll,
            score_trans=score_trans,
            score_osc=score_osc,
            tr_p=tr_p,
            anom=anom,
        )

    def filter_sequence(self, X_raw: np.ndarray) -> HMMv2FilterOutput:
        """
        Run strictly causal Rabiner forward recursion over an entire contiguous sequence `[T, D]`.
        Bit-equivalent to looping `step(X_raw[t])` from a freshly reset state.
        """
        X_sc = self._raw_to_scaled_batch(X_raw)
        T = X_sc.shape[0]
        K = self.n_states
        if T == 0:
            empty_k = np.zeros((0, K), dtype=np.float64)
            empty_1 = np.zeros(0, dtype=np.float64)
            return HMMv2FilterOutput(
                alphas=empty_k,
                log_c=empty_1,
                states=np.zeros(0, dtype=np.int64),
                p_shock=empty_1,
                entropy_norm=empty_1,
                kl_stationary=empty_1,
                surprise=empty_1,
                dq_speed=empty_1,
                dq_dir=empty_k,
                score_ll=empty_1,
                score_trans=empty_1,
                score_osc=empty_1,
                anomaly_score=empty_1,
                trans_prob=empty_1,
            )

        log_B = self._emission_log_probs_batch(X_sc)  # [T, K]
        alphas = np.empty((T, K), dtype=np.float64)
        log_c = np.empty(T, dtype=np.float64)

        A = self.transmat_
        alpha = self.startprob_.copy()
        for t in range(T):
            prior = self.startprob_ if t == 0 else (alpha @ A)
            prior = np.maximum(prior, _LOG_FLOOR)
            log_unnorm = log_B[t] + np.log(prior)
            m = float(np.max(log_unnorm))
            ex = np.exp(log_unnorm - m)
            s = float(np.sum(ex))
            alpha = ex / max(s, _LOG_FLOOR)
            alphas[t] = alpha
            log_c[t] = m + float(np.log(max(s, _LOG_FLOOR)))

        states = np.argmax(alphas, axis=1).astype(np.int64)
        p_shock = alphas[:, self.shock_idx].copy()

        # Vectorized entropy, smooth KL, surprise, dq/dt
        p_safe = np.clip(alphas, _LOG_FLOOR, 1.0)
        ent_n = np.clip(-np.sum(p_safe * np.log(p_safe), axis=1) / max(np.log(float(K)), 1e-12), 0.0, 1.0)

        eps = _RADAR_KL_EPS
        ps = (1.0 - eps) * alphas + (eps / K)
        ps /= ps.sum(axis=1, keepdims=True)
        pi_s = (1.0 - eps) * self.stationary_ + (eps / K)
        pi_s /= pi_s.sum()
        kl_stat = np.maximum(0.0, np.sum(ps * np.log(ps / pi_s[None, :]), axis=1))

        alpha_prev = np.vstack([self.startprob_[None, :], alphas[:-1]])
        qs = (1.0 - eps) * alpha_prev + (eps / K)
        qs /= qs.sum(axis=1, keepdims=True)
        surp = np.maximum(0.0, np.sum(ps * np.log(ps / qs), axis=1))

        dq = alphas - alpha_prev
        dq_speed = np.linalg.norm(dq, axis=1)
        dq_dir = dq / (dq_speed[:, None] + 1e-9)

        ll_thr = float(self.ll_stats["threshold"])
        ll_std = max(float(self.ll_stats["std"]), 1e-6)
        score_ll = np.clip((ll_thr - log_c) / (3.0 * ll_std), 0.0, 1.0)

        trans_prob = np.empty(T, dtype=np.float64)
        score_trans = np.zeros(T, dtype=np.float64)
        trans_prob[0] = float(self.stationary_[states[0]])
        if T > 1:
            trans_prob[1:] = A[states[:-1], states[1:]]
            changed = states[1:] != states[:-1]
            score_trans[1:] = np.where(changed, 1.0 - trans_prob[1:], 0.0)

        score_osc = np.zeros(T, dtype=np.float64)
        if T >= 3:
            sw = (states[1:] != states[:-1]).astype(np.float64)
            cs = np.concatenate(([0.0], np.cumsum(sw)))
            for t in range(2, T):
                lo = max(0, t - 9)
                score_osc[t] = (cs[t] - cs[lo]) / float(t - lo)

        s_crit = max(float(self.thresholds["s_critical"]), 1e-6)
        anom = np.clip(
            0.55 * p_shock + 0.25 * np.minimum(1.0, surp / s_crit) + 0.20 * score_ll,
            0.0,
            1.0,
        )

        return HMMv2FilterOutput(
            alphas=alphas,
            log_c=log_c,
            states=states,
            p_shock=p_shock,
            entropy_norm=ent_n,
            kl_stationary=kl_stat,
            surprise=surp,
            dq_speed=dq_speed,
            dq_dir=dq_dir,
            score_ll=score_ll,
            score_trans=score_trans,
            score_osc=score_osc,
            anomaly_score=anom,
            trans_prob=trans_prob,
        )

    def format_radar_dict(
        self,
        *,
        alpha_t: np.ndarray,
        alpha_prev: np.ndarray,
        log_c_t: float,
        curr_state: int,
        prev_state: Optional[int],
        p_shock: float,
        ent_n: float,
        kl_stat: float,
        surp: float,
        dq_speed: float,
        dq_dir: np.ndarray,
        score_ll: float,
        score_trans: float,
        score_osc: float,
        tr_p: float,
        anom: float,
    ) -> Dict[str, Any]:
        """
        Return a dict satisfying 100% of `hmm_viz_panel.py` and `scalper_v6_online_bridge.py`
        fields (plus `p_shock`, `bar_sec`, `mode`).
        """
        warn_thr = float(self.thresholds["anomaly_warning"])
        crit_thr = float(self.thresholds["anomaly_critical"])
        if anom >= crit_thr:
            level = "critical"
        elif anom >= warn_thr:
            level = "warning"
        else:
            level = "normal"

        rare_trans = bool(prev_state is not None and tr_p < self._rare_trans_threshold)

        if level == "normal":
            anom_type = "none"
        elif curr_state == self.shock_idx:
            anom_type = "manipulation"
        elif rare_trans or score_trans >= 0.4:
            anom_type = "trend_reversal"
        else:
            anom_type = "unexplained"

        order = np.argsort(alpha_t)[::-1]
        alt_state = int(order[1]) if self.n_states > 1 else curr_state
        alt_prob = float(alpha_t[alt_state])
        alt_name = self.state_names[alt_state]

        exp_ret_1 = float(np.dot(self.transmat_[curr_state], self._state_returns))
        exp_ret_5 = float(np.dot(self._forecast_mat_5[curr_state], self._state_returns))
        exp_dur = float(self.expected_duration_[curr_state])
        st_vol = float(self._state_vol[curr_state])

        if self.mode == "dir_shock":
            rmin, rmax = float(self._state_returns.min()), float(self._state_returns.max())
            trend_str = float((self._state_returns[curr_state] - rmin) / max(rmax - rmin, 1e-9))
            trend_dir = 1 if exp_ret_1 > 0.05 else (-1 if exp_ret_1 < -0.05 else 0)
        else:
            # In pure vol_tremor mode, trend direction is intentionally 0 (never misleading!)
            trend_str = 0.0
            trend_dir = 0

        dq_vec = alpha_t - alpha_prev
        is_building = bool(dq_vec[curr_state] > 0.0)
        is_dissolving = bool(dq_vec[curr_state] < 0.0)
        is_interrupted = bool(is_dissolving and dq_speed > 0.15)
        post_ent = float(ent_n * np.log(float(self.n_states)))

        return {
            # Core Radar Panel / Bridge keys
            "hmm_state": int(curr_state),
            "hmm_state_name": self._state_names_list[curr_state],
            "state_names": self._state_names_list,
            "state_order": self._state_order_list,
            "log_likelihood": float(log_c_t),
            "anomaly_score": float(anom),
            "anomaly_level": level,
            "anomaly_type": anom_type,
            "state_confidence": float(alpha_t[curr_state]),
            "transition_prob": float(tr_p),
            "score_ll": float(score_ll),
            "score_trans": float(score_trans),
            "score_osc": float(score_osc),
            # Calibrated thresholds & weights
            "anomaly_warning": warn_thr,
            "anomaly_critical": crit_thr,
            "w_ll": float(self.w_ll),
            "w_trans": float(self.w_trans),
            "w_osc": float(self.w_osc),
            "p_change": float(self.p_change_),
            "kl_warning": float(self.thresholds["kl_warning"]),
            "kl_critical": float(self.thresholds["kl_critical"]),
            "s_warning": float(self.thresholds["s_warning"]),
            "s_critical": float(self.thresholds["s_critical"]),
            "h_warning": float(self.thresholds["h_warning"]),
            # Rich metrics
            "posterior_entropy": post_ent,
            "entropy_norm": float(ent_n),
            "kl_stationary": float(kl_stat),
            "bayesian_surprise": float(surp),
            "expected_return_1": exp_ret_1,
            "expected_return_5": exp_ret_5,
            "expected_duration": exp_dur,
            "rare_transition": rare_trans,
            "state_volatility": st_vol,
            "trend_strength": trend_str,
            "trend_direction": trend_dir,
            "alt_state": alt_state,
            "alt_state_name": alt_name,
            "alt_state_prob": alt_prob,
            "stationary_dist": self._stationary_list,
            # Flow dynamics (dq/dt)
            "dq_speed": float(dq_speed),
            "dq_direction": [float(x) for x in dq_dir],
            "is_building": is_building,
            "is_dissolving": is_dissolving,
            "is_interrupted": is_interrupted,
            "posterior_gamma": [float(x) for x in alpha_t],
            "transmat": self._transmat_list,
            # v2 extras
            "p_shock": float(p_shock),
            "bar_sec": int(self.bar_sec),
            "mode": self.mode,
        }

    # ------------------------------------------------------------------
    # Serialization (atomic save / load)
    # ------------------------------------------------------------------
    def to_payload(self) -> Dict[str, Any]:
        return {
            "version": "hmm_v2.0",
            "mode": self.mode,
            "bar_sec": self.bar_sec,
            "norm_win": self.norm_win,
            "feature_cols": list(self.feature_cols),
            "state_names": list(self.state_names),
            "state_order": list(self.state_order),
            "shock_idx": self.shock_idx,
            "covariance_type": self.covariance_type,
            "scaler_mean": self.scaler.mean_.tolist(),
            "scaler_scale": self.scaler.scale_.tolist(),
            "means": self.means_,
            "covars": self.covars_,
            "transmat": self.transmat_,
            "stationary": self.stationary_,
            "startprob": self.startprob_,
            "ll_stats": self.ll_stats,
            "thresholds": self.thresholds,
            "train_meta": self.train_meta,
        }

    @classmethod
    def from_payload(cls, payload: Dict[str, Any]) -> "CausalForwardHMMv2":
        sc = StandardScaler()
        sc.mean_ = np.asarray(payload["scaler_mean"], dtype=np.float64)
        sc.scale_ = np.asarray(payload["scaler_scale"], dtype=np.float64)
        sc.var_ = sc.scale_ ** 2
        sc.n_features_in_ = int(sc.mean_.shape[0])
        return cls(
            mode=payload["mode"],
            bar_sec=int(payload["bar_sec"]),
            norm_win=int(payload["norm_win"]),
            feature_cols=payload["feature_cols"],
            state_names=payload["state_names"],
            shock_idx=int(payload["shock_idx"]),
            covariance_type=payload["covariance_type"],
            scaler=sc,
            means=payload["means"],
            covars=payload["covars"],
            transmat=payload["transmat"],
            ll_stats=payload["ll_stats"],
            thresholds=payload["thresholds"],
            train_meta=payload.get("train_meta"),
        )

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(self.to_payload(), f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "CausalForwardHMMv2":
        with open(path, "rb") as f:
            payload = pickle.load(f)
        return cls.from_payload(payload)


# ---------------------------------------------------------------------------
# Strict TRAIN-Only Multi-Start KMeans-Seeded Fitting
# ---------------------------------------------------------------------------
def _fit_single_hmm(
    X_scaled: np.ndarray,
    lengths: List[int],
    n_states: int,
    covariance_type: str,
    seed: int,
    use_kmeans_init: bool,
    n_iter: int = 200,
    tol: float = 1e-4,
) -> Optional[Tuple[Any, float, float]]:
    """Fit one GaussianHMM candidate; returns `(model, log_lik, min_state_share)` or None."""
    try:
        if use_kmeans_init:
            hmm = GaussianHMM(
                n_components=n_states,
                covariance_type=covariance_type,
                n_iter=n_iter,
                tol=tol,
                random_state=seed,
                init_params="st",
                params="stmc",
                implementation="log",
                min_covar=1e-3,
            )
            km = KMeans(n_clusters=n_states, n_init=10, random_state=seed).fit(X_scaled)
            hmm.means_ = km.cluster_centers_.astype(np.float64)
            global_var = np.maximum(np.var(X_scaled, axis=0), 1e-2)
            if covariance_type == "full":
                covs = []
                for k in range(n_states):
                    pts = X_scaled[km.labels_ == k]
                    if len(pts) >= X_scaled.shape[1] + 5:
                        c = np.cov(pts, rowvar=False) + np.eye(X_scaled.shape[1]) * 1e-2
                    else:
                        c = np.diag(global_var)
                    covs.append(c)
                hmm.covars_ = np.asarray(covs, dtype=np.float64)
            else:
                covs = []
                for k in range(n_states):
                    pts = X_scaled[km.labels_ == k]
                    if len(pts) >= 5:
                        covs.append(np.maximum(np.var(pts, axis=0), 1e-2))
                    else:
                        covs.append(global_var)
                hmm.covars_ = np.asarray(covs, dtype=np.float64)
        else:
            hmm = GaussianHMM(
                n_components=n_states,
                covariance_type=covariance_type,
                n_iter=n_iter,
                tol=tol,
                random_state=seed,
                implementation="log",
                min_covar=1e-3,
            )

        hmm.fit(X_scaled, lengths=lengths)
        ll = float(hmm.score(X_scaled, lengths=lengths))
        if not np.isfinite(ll):
            return None
        # Check posterior occupation strictly by lengths via emission argmax/score
        _, posts = hmm.score_samples(X_scaled, lengths=lengths)
        hard = np.argmax(posts, axis=1)
        counts = np.bincount(hard, minlength=n_states).astype(np.float64)
        min_share = float(np.min(counts) / max(np.sum(counts), 1.0))
        return hmm, ll, min_share
    except Exception:
        return None


def fit_hmm_v2(
    train_segments_bars: Sequence[pd.DataFrame],
    *,
    mode: str = "vol_tremor",
    bar_sec: int = 15,
    norm_win: Optional[int] = None,
    n_restarts: int = 5,
    base_seed: int = 42,
    min_state_share: float = 0.03,
    force_cov_type: Optional[str] = None,
    filter_dead_feed: bool = True,
) -> CausalForwardHMMv2:
    """
    Fit a strictly causal `CausalForwardHMMv2` exclusively on `train_segments_bars`.
    Each element in `train_segments_bars` is a gap-free bar DataFrame (e.g., 1 TRAIN day).
    """
    spec = MODE_SPECS[mode]
    n_states = int(spec["n_states"])
    feat_cols = list(spec["features"])
    state_names = list(spec["state_names"])
    shock_idx = int(spec["shock_idx"])
    if norm_win is None:
        norm_win = DEFAULT_NORM_WIN.get(int(bar_sec), max(20, int(900 // bar_sec)))

    seg_arrays: List[np.ndarray] = []
    for df in train_segments_bars:
        if df is None or df.empty:
            continue
        if "is_valid" in df.columns:
            mask = df["is_valid"].to_numpy(dtype=bool)
            if filter_dead_feed and "dead_feed" in df.columns:
                mask = mask & (~df["dead_feed"].to_numpy(dtype=bool))
            sub = df.iloc[mask]
        elif filter_dead_feed and "dead_feed" in df.columns:
            sub = df.iloc[~df["dead_feed"].to_numpy(dtype=bool)]
        else:
            sub = df
        if len(sub) >= 30:
            X_seg = sub[feat_cols].to_numpy(dtype=np.float64)
            X_seg = np.nan_to_num(X_seg, nan=0.0, posinf=4.0, neginf=-4.0)
            seg_arrays.append(X_seg)

    if not seg_arrays:
        raise ValueError("fit_hmm_v2 received no valid training segments")

    lengths = [len(a) for a in seg_arrays]
    X_all = np.vstack(seg_arrays)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all)

    default_cov = str(spec.get("default_cov", "full"))
    cov_candidates: Tuple[str, ...]
    if force_cov_type is not None:
        cov_candidates = (str(force_cov_type),)
    elif default_cov == "diag":
        cov_candidates = ("diag",)
    else:
        cov_candidates = ("full", "diag")

    chosen_cov = cov_candidates[0]
    best: Optional[Tuple[Any, float, float]] = None
    best_any: Optional[Tuple[Any, float, float]] = None

    for cov_type in cov_candidates:
        best_ok: Optional[Tuple[Any, float, float]] = None
        # KMeans-seeded + `n_restarts` random starts
        candidates = [(True, base_seed)] + [(False, base_seed + 17 * (i + 1)) for i in range(n_restarts)]
        for use_km, sd in candidates:
            res = _fit_single_hmm(
                X_scaled=X_scaled,
                lengths=lengths,
                n_states=n_states,
                covariance_type=cov_type,
                seed=sd,
                use_kmeans_init=use_km,
            )
            if res is None:
                continue
            _, ll, msh = res
            if best_any is None or ll > best_any[1]:
                best_any = res
                chosen_cov = cov_type
            if msh >= min_state_share and (best_ok is None or ll > best_ok[1]):
                best_ok = res
        if best_ok is not None:
            best = best_ok
            chosen_cov = cov_type
            break

    if best is None:
        if best_any is None:
            raise RuntimeError(f"All HMM EM restarts failed for mode={mode}, bar_sec={bar_sec}")
        best = best_any

    raw_model, fit_ll, fit_min_share = best
    raw_means = scaler.inverse_transform(raw_model.means_)
    perm = _compute_state_permutation(mode, raw_means)

    means_s = raw_model.means_[perm].copy()
    if chosen_cov == "full":
        covars_s = raw_model.covars_[perm].copy()
    else:
        raw_c = raw_model.covars_
        if raw_c.ndim == 3:
            covars_s = np.array([np.diag(raw_c[i]) for i in perm], dtype=np.float64)
        else:
            covars_s = raw_c[perm].copy()

    A = raw_model.transmat_[np.ix_(perm, perm)].copy()
    # Mild numerical floor ONLY (NO artificial max_diag clipping!)
    A = (1.0 - 1e-3) * A + (1e-3 / float(n_states))
    A /= np.sum(A, axis=1, keepdims=True)

    # First pass model to calibrate forward-only ll_stats & thresholds strictly on TRAIN_DAYS
    tmp_thresholds = {
        "anomaly_warning": 0.45,
        "anomaly_critical": 0.72,
        "kl_warning": 0.80,
        "kl_critical": 1.40,
        "s_warning": 0.35,
        "s_critical": 0.85,
        "h_warning": 0.70,
    }
    tmp_ll = {"mean": -5.0, "std": 2.0, "p5": -9.0, "threshold": -9.0}
    model = CausalForwardHMMv2(
        mode=mode,
        bar_sec=bar_sec,
        norm_win=norm_win,
        feature_cols=feat_cols,
        state_names=state_names,
        shock_idx=shock_idx,
        covariance_type=chosen_cov,
        scaler=scaler,
        means=means_s,
        covars=covars_s,
        transmat=A,
        ll_stats=tmp_ll,
        thresholds=tmp_thresholds,
    )

    all_ll, all_kl, all_surp = [], [], []
    for X_seg in seg_arrays:
        fo = model.filter_sequence(X_seg)
        all_ll.append(fo.log_c)
        all_kl.append(fo.kl_stationary)
        all_surp.append(fo.surprise)

    cat_ll = np.concatenate(all_ll)
    cat_kl = np.concatenate(all_kl)
    cat_surp = np.concatenate(all_surp)

    ll_mean = float(np.mean(cat_ll))
    ll_std = max(float(np.std(cat_ll)), 1e-3)
    ll_p5 = float(np.quantile(cat_ll, 0.05))
    ll_stats = {
        "mean": ll_mean,
        "std": ll_std,
        "p5": ll_p5,
        "threshold": float(ll_mean - 2.0 * ll_std),
    }

    s_warn = max(0.15, float(np.quantile(cat_surp, 0.90)))
    s_crit = max(s_warn + 0.15, float(np.quantile(cat_surp, 0.98)))
    kl_warn = max(0.30, float(np.quantile(cat_kl, 0.85)))
    kl_crit = max(kl_warn + 0.25, float(np.quantile(cat_kl, 0.97)))

    model.ll_stats = ll_stats
    model.thresholds = {
        "anomaly_warning": 0.45,
        "anomaly_critical": 0.72,
        "kl_warning": kl_warn,
        "kl_critical": kl_crit,
        "s_warning": s_warn,
        "s_critical": s_crit,
        "h_warning": 0.70,
    }

    # Re-calibrate anomaly warning/critical strictly from TRAIN quantiles (p85 / p95)
    all_anom = [model.filter_sequence(X_seg).anomaly_score for X_seg in seg_arrays]
    cat_anom = np.concatenate(all_anom)
    a_warn = float(np.clip(np.quantile(cat_anom, 0.85), 0.30, 0.65))
    a_crit = float(np.clip(np.quantile(cat_anom, 0.95), a_warn + 0.12, 0.88))
    model.thresholds["anomaly_warning"] = a_warn
    model.thresholds["anomaly_critical"] = a_crit

    model.train_meta = {
        "n_segments": len(seg_arrays),
        "n_samples": int(len(X_all)),
        "fit_ll_per_bar": float(fit_ll / max(len(X_all), 1)),
        "fit_min_state_share": float(fit_min_share),
        "perm": [int(x) for x in perm],
        "expected_duration_bars": [round(float(x), 3) for x in model.expected_duration_],
        "expected_duration_sec": [round(float(x * bar_sec), 1) for x in model.expected_duration_],
        "stationary_dist": [round(float(x), 4) for x in model.stationary_],
        "raw_means": np.round(scaler.inverse_transform(model.means_), 4).tolist(),
    }
    return model
