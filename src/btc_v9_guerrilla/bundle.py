"""
bundle.py — Versioned, atomic frozen production bundle for BTCUSD v9 5m Guerrilla.

Encapsulates:
  - Native 5m CausalForwardHMMv2 (`vol_only_k3`, `diag`) payload + TRAIN p90 shock gate
  - StandardScaler + L2 LogisticRegression meta-labeler
  - Inner-val calibrated probability threshold
  - Tactic parameters (T6_CappedSupport_20m default)

Provides a single `score_bars()` entry point reused by both TICKET-01 replays and
TICKET-02 shadow execution.
"""
from __future__ import annotations

import json
import os
import pickle
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from btc_v8_rl.alpha_lab.stage1_timeframe_physics import (
    LOT_SIZE as S1_LOT_SIZE,
    MIN_RT_COST_USD,
    REF_PRICE,
    REF_RT_COST_USD,
    compute_atr14,
)
from btc_v8_rl.alpha_lab.stage2_metalabel_models import (
    _select_threshold_inner_val,
    filter_hmm_features,
    fit_fold_hmm_train_only,
    purged_embargo_masks,
)
from btc_v8_rl.alpha_lab.stage3_guerrilla_scalp_audit import _sim_guerrilla_m1_kernel
from btc_v8_rl.hmm_v2 import CausalForwardHMMv2

from . import BAR_SEC, BUNDLE_VERSION, DEFAULT_TACTIC_PARAMS, EMBARGO_SEC, TF
from .features import (
    BAR_VOL_COLS,
    V9_EVENT_COLS,
    assemble_event_matrix,
    build_v9_5m_features,
    compute_donchian_fade_signal,
    get_bar_cols,
)


@dataclass
class Guerrilla5mBundle:
    version: str
    created_utc: str
    train_start_ts: int
    train_end_ts: int
    bar_feature_cols: List[str]
    event_feature_cols: List[str]
    hmm_payload: Dict[str, Any]
    hmm_p90: float
    scaler: StandardScaler
    logreg: LogisticRegression
    prob_threshold: float
    tactic_params: Dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_TACTIC_PARAMS))
    metadata: Dict[str, Any] = field(default_factory=dict)
    _hmm_cache: Optional[CausalForwardHMMv2] = field(default=None, init=False, repr=False, compare=False)

    def get_hmm(self) -> CausalForwardHMMv2:
        if self._hmm_cache is None:
            self._hmm_cache = CausalForwardHMMv2.from_payload(self.hmm_payload)
        return self._hmm_cache

    @property
    def uses_volume(self) -> bool:
        return any(c in self.bar_feature_cols for c in BAR_VOL_COLS)

    def score_bars(
        self,
        df_5m: pd.DataFrame,
        min_warmup_bars: int = 40,
    ) -> Dict[str, np.ndarray]:
        """
        Score strictly causal 5m OHLC bars. Returns aligned arrays for every bar:
          ts, sig_close_ts, close, atr, signal_side, p_shock, is_shock, p_logreg, allowed.
        """
        n = len(df_5m)
        if n == 0:
            return {
                "ts": np.zeros(0, dtype=np.int64),
                "sig_close_ts": np.zeros(0, dtype=np.int64),
                "close": np.zeros(0, dtype=np.float64),
                "atr": np.zeros(0, dtype=np.float64),
                "signal_side": np.zeros(0, dtype=np.int8),
                "p_shock": np.zeros(0, dtype=np.float64),
                "is_shock": np.zeros(0, dtype=bool),
                "p_logreg": np.zeros(0, dtype=np.float64),
                "allowed": np.zeros(0, dtype=bool),
            }

        ts = df_5m["ts"].to_numpy(dtype=np.int64)
        sig_close_ts = ts + BAR_SEC - 1
        h = df_5m["high"].to_numpy(dtype=np.float64)
        l = df_5m["low"].to_numpy(dtype=np.float64)
        c = df_5m["close"].to_numpy(dtype=np.float64)
        atr = compute_atr14(h, l, c)
        sig = compute_donchian_fade_signal(df_5m)

        feat_df = build_v9_5m_features(df_5m, include_volume=self.uses_volume)
        hmm_bar = filter_hmm_features(self.get_hmm(), feat_df)
        p_shock = hmm_bar[:, 0].astype(np.float64)
        is_shock = p_shock > float(self.hmm_p90)

        p_logreg = np.full(n, np.nan, dtype=np.float64)
        ev_idx = np.flatnonzero(sig != 0)
        if len(ev_idx) > 0:
            x_ev = assemble_event_matrix(feat_df, self.bar_feature_cols, ev_idx, sig[ev_idx], hmm_bar)
            x_sc = np.clip(self.scaler.transform(x_ev), -5.0, 5.0)
            p_logreg[ev_idx] = self.logreg.predict_proba(x_sc)[:, 1]

        bar_idx = np.arange(n, dtype=np.int64)
        allowed = (
            (sig != 0)
            & (bar_idx >= int(min_warmup_bars))
            & (~is_shock)
            & np.isfinite(p_logreg)
            & (p_logreg >= float(self.prob_threshold))
        )

        return {
            "ts": ts,
            "sig_close_ts": sig_close_ts,
            "close": c,
            "atr": atr,
            "signal_side": sig,
            "p_shock": p_shock,
            "is_shock": is_shock,
            "p_logreg": p_logreg,
            "allowed": allowed,
        }

    def to_meta_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "tf": TF,
            "bar_sec": BAR_SEC,
            "created_utc": self.created_utc,
            "train_start_ts": int(self.train_start_ts),
            "train_end_ts": int(self.train_end_ts),
            "train_start_utc": datetime.fromtimestamp(self.train_start_ts, tz=timezone.utc).isoformat(),
            "train_end_utc": datetime.fromtimestamp(self.train_end_ts, tz=timezone.utc).isoformat(),
            "n_bar_features": len(self.bar_feature_cols),
            "n_event_features": len(self.event_feature_cols),
            "n_total_features": len(self.bar_feature_cols) + len(self.event_feature_cols),
            "uses_volume": self.uses_volume,
            "bar_feature_cols": list(self.bar_feature_cols),
            "event_feature_cols": list(self.event_feature_cols),
            "hmm_mode": self.hmm_payload.get("mode", "unknown"),
            "hmm_n_states": int(self.hmm_payload.get("n_states", 0)),
            "hmm_p90": float(self.hmm_p90),
            "prob_threshold": float(self.prob_threshold),
            "logreg_c": float(getattr(self.logreg, "C", 0.05)),
            "tactic_params": dict(self.tactic_params),
            "metadata": dict(self.metadata),
        }

    def save(self, path: Union[str, Path]) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Clear transient HMM instance cache before pickling
        payload = Guerrilla5mBundle(
            version=self.version,
            created_utc=self.created_utc,
            train_start_ts=self.train_start_ts,
            train_end_ts=self.train_end_ts,
            bar_feature_cols=list(self.bar_feature_cols),
            event_feature_cols=list(self.event_feature_cols),
            hmm_payload=self.hmm_payload,
            hmm_p90=float(self.hmm_p90),
            scaler=self.scaler,
            logreg=self.logreg,
            prob_threshold=float(self.prob_threshold),
            tactic_params=dict(self.tactic_params),
            metadata=dict(self.metadata),
        )
        tmp_path = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
        with open(tmp_path, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, out_path)

        meta_path = out_path.with_name(f"{out_path.stem}_meta.json")
        tmp_meta = meta_path.with_name(f"{meta_path.name}.tmp.{os.getpid()}")
        with open(tmp_meta, "w", encoding="utf-8") as f:
            json.dump(self.to_meta_dict(), f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_meta, meta_path)
        return out_path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Guerrilla5mBundle":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected Guerrilla5mBundle in {path}, got {type(obj)}")
        obj._hmm_cache = None
        return obj


def fit_v9_bundle(
    df_5m: pd.DataFrame,
    m1_ts: np.ndarray,
    m1_o: np.ndarray,
    m1_h: np.ndarray,
    m1_l: np.ndarray,
    m1_c: np.ndarray,
    *,
    include_volume: bool = False,
    train_end_ts: Optional[int] = None,
    tactic_params: Optional[Dict[str, Any]] = None,
    label_hold_min: int = 20,
    metadata: Optional[Dict[str, Any]] = None,
) -> Guerrilla5mBundle:
    """
    Fit a complete frozen Guerrilla5mBundle strictly on bars `< train_end_ts`
    with an 80/20 purged+embargoed inner validation split for threshold selection.
    """
    if train_end_ts is not None:
        df = df_5m.loc[df_5m["ts"] < int(train_end_ts)].reset_index(drop=True)
    else:
        df = df_5m.reset_index(drop=True)

    if len(df) < 1000:
        raise ValueError(f"Need at least 1000 5m bars to fit v9 bundle, got {len(df)}")

    ts = df["ts"].to_numpy(dtype=np.int64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    atr = compute_atr14(h, l, c)
    sig = compute_donchian_fade_signal(df)

    ev_bar_idx = np.flatnonzero(sig != 0)
    sig_close_ts = ts[ev_bar_idx] + BAR_SEC - 1
    ev_m1_start = np.searchsorted(m1_ts, sig_close_ts, side="right").astype(np.int64)
    ev_side = sig[ev_bar_idx].astype(np.int8)
    ev_ref_px = c[ev_bar_idx]
    ev_atr = atr[ev_bar_idx]

    tp_cfg = dict(DEFAULT_TACTIC_PARAMS if tactic_params is None else tactic_params)
    dummy_all = np.ones(len(ev_bar_idx), dtype=np.int8)
    dummy_sh = np.zeros(len(ev_bar_idx), dtype=np.int8)
    lab = _sim_guerrilla_m1_kernel(
        m1_ts, m1_o, m1_h, m1_l, m1_c,
        sig_close_ts, ev_m1_start, ev_side, ev_ref_px, ev_atr,
        dummy_all, dummy_sh, ts[:1], np.zeros(1, dtype=np.int8),
        0.0, 1, int(label_hold_min), float(tp_cfg["sl_mult"]), float(tp_cfg["tp_mult"]),
        0.0, 0.0, False, float(tp_cfg["support_offset_atr"]),
        False, REF_RT_COST_USD, REF_PRICE, MIN_RT_COST_USD, S1_LOT_SIZE, False,
    )
    lab_filled = lab[1] == 1
    lab_net_ret = lab[2]
    lab_exit_ts = lab[9]
    lab_y = (lab_net_ret > 0.0).astype(np.int32)

    valid_idx = np.flatnonzero(lab_filled)
    if len(valid_idx) < 400:
        raise ValueError(f"Too few filled primary events: {len(valid_idx)}")

    t_max_bound = int(train_end_ts) if train_end_ts is not None else int(ts[-1] + BAR_SEC)
    iv_cut = int(sig_close_ts[valid_idx[int(len(valid_idx) * 0.80)]])
    itr_m, iv_m = purged_embargo_masks(
        sig_close_ts[valid_idx], lab_exit_ts[valid_idx], iv_cut, t_max_bound + 1, EMBARGO_SEC
    )
    itr_idx = valid_idx[itr_m]
    iv_idx = valid_idx[iv_m]
    if len(itr_idx) < 200 or len(iv_idx) < 50:
        raise ValueError(f"Inner split too small: itr={len(itr_idx)}, iv={len(iv_idx)}")
    assert int(lab_exit_ts[itr_idx].max()) + EMBARGO_SEC <= int(sig_close_ts[iv_idx].min())

    bar_cols = get_bar_cols(include_volume=include_volume)
    feat_df = build_v9_5m_features(df, include_volume=include_volume)
    hmm_model = fit_fold_hmm_train_only(feat_df, ts, t_max_bound)
    hmm_bar = filter_hmm_features(hmm_model, feat_df)
    p_shock_bar = hmm_bar[:, 0]
    hmm_p90 = float(np.quantile(p_shock_bar, 0.90))

    X_itr = assemble_event_matrix(feat_df, bar_cols, ev_bar_idx[itr_idx], ev_side[itr_idx], hmm_bar)
    X_iv = assemble_event_matrix(feat_df, bar_cols, ev_bar_idx[iv_idx], ev_side[iv_idx], hmm_bar)

    sc = StandardScaler()
    X_itr_sc = np.clip(sc.fit_transform(X_itr), -5.0, 5.0)
    X_iv_sc = np.clip(sc.transform(X_iv), -5.0, 5.0)

    lr = LogisticRegression(C=0.05, max_iter=300, solver="lbfgs")
    lr.fit(X_itr_sc, lab_y[itr_idx])
    piv = lr.predict_proba(X_iv_sc)[:, 1]
    thr = float(_select_threshold_inner_val(piv, lab_net_ret[iv_idx], min_cov=0.15, min_n=30))

    meta = dict(metadata or {})
    meta.update({
        "n_bars_train": int(len(df)),
        "n_events_filled": int(len(valid_idx)),
        "n_inner_train": int(len(itr_idx)),
        "n_inner_val": int(len(iv_idx)),
        "embargo_sec": int(EMBARGO_SEC),
        "inner_val_cut_utc": datetime.fromtimestamp(iv_cut, tz=timezone.utc).isoformat(),
        "inner_val_pass_rate_pct": round(float(np.mean(piv >= thr) * 100.0), 1),
        "label_hold_min": int(label_hold_min),
    })

    return Guerrilla5mBundle(
        version=BUNDLE_VERSION,
        created_utc=datetime.now(timezone.utc).isoformat(),
        train_start_ts=int(ts[0]),
        train_end_ts=int(ts[-1] + BAR_SEC - 1),
        bar_feature_cols=bar_cols,
        event_feature_cols=list(V9_EVENT_COLS),
        hmm_payload=hmm_model.to_payload(),
        hmm_p90=hmm_p90,
        scaler=sc,
        logreg=lr,
        prob_threshold=thr,
        tactic_params=tp_cfg,
        metadata=meta,
    )
