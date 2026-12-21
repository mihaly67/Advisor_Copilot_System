#!/usr/bin/env python3
"""
btc_project_causal_engines_cache.py
===================================
Zero-Leakage Causal Real-Engine Projector (`SMC + GPU TRA-TCN + HMM + MTF + 1s Indicators`)
for Binance Futures 1s daily `.npz` files and the merged Live Deep-L2 1s stream.

Causality Guarantee:
  - At every evaluation timestamp `t_eval`, ONLY closed M1 bars with
    `bar_open_time <= (int(t_eval // 60) * 60) - 60` are visible to
    `SMCEngine`, `MTFDriftAnalyzer`, `MultiTimeframeTRATCN(symbol="BTCUSD")`,
    and `HMMAnomalyDetector(instrument="BTCUSD")`.
  - Per-second indicators (`flow_delta`, `flow_mfi`, `df_curve`, `macd_hist`)
    are strictly causal EWM / trailing 15s filters over `ts <= t_k`.
  - TRAIN days NEVER read any HOLDOUT day file even for M1 warmup.
"""
import argparse
import datetime
import json
import os
import sys
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HTF_DIR = os.path.join(SRC_DIR, "htf_advisor")
for _p in (SRC_DIR, HTF_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from advisor.tra_tcn_mtf import MultiTimeframeTRATCN
from btc_fa_lgbm_mcts_chain.btc_build_50_50_corpus_fa_lgbm_mcts import (
    ENGINE_COLS,
    _extract_smc_summary,
)
from btc_fa_lgbm_mcts_chain.btc_eval_deep_l2_commander_ab import load_merged_1s_stream_rows
from hmm_anomaly_detector import HMMAnomalyDetector
from mtf_drift_mcts import MTFDriftAnalyzer
from smc_engine import SMCEngine

BINANCE_CORPUS_DIR = "/data/LGBM_copilot/data/binance_btc_1s_202612"
LIVE_DEEP_CACHE_PATH = "/data/LGBM_copilot/data/engine_cache_live_deep_l2.npz"

TRAIN_DAYS: tuple[str, ...] = (
    "2026-12-01",
    "2026-12-02",
    "2026-12-03",
    "2026-12-04",
    "2026-12-06",
    "2026-12-07",
    "2026-12-08",
    "2026-12-13",
)
HOLDOUT_DAYS: tuple[str, ...] = (
    "2026-12-05",
    "2026-12-09",
    "2026-12-10",
    "2026-12-11",
    "2026-12-12",
    "2026-12-14",
)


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


def compute_causal_1s_indicators(
    ts: np.ndarray,
    price: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Causal per-second indicator proxies matching corpus builder formulas."""
    n = len(price)
    if n == 0:
        e = np.zeros(0, dtype=np.float32)
        return e, e, e, e
    p = np.asarray(price, dtype=np.float64)
    t = np.asarray(ts, dtype=np.float64)

    diffs = np.diff(p, prepend=p[0])
    pos = np.maximum(diffs, 0.0)
    neg = np.maximum(-diffs, 0.0)

    # 15-tick trailing sums (strictly causal)
    cs_p = np.concatenate(([0.0], np.cumsum(pos)))
    cs_n = np.concatenate(([0.0], np.cumsum(neg)))
    lo_idx = np.maximum(0, np.arange(n) + 1 - 15)
    up = cs_p[1:] - cs_p[lo_idx]
    dn = cs_n[1:] - cs_n[lo_idx]
    mfi = np.where((up + dn) > 1e-6, 100.0 * up / np.maximum(1e-6, up + dn), 50.0)

    # 15-second lookback return (causal searchsorted on ts <= t_k - 15)
    j15 = np.clip(np.searchsorted(t, t - 15.0, side="right") - 1, 0, n - 1)
    r15 = np.where((t - t[0]) >= 5.0, p - p[j15], 0.0)

    macd = _ewma_causal(p, 8) - _ewma_causal(p, 24)
    delta = 50.0 + 45.0 * np.tanh(r15 / 35.0)
    pulse = r15 * 0.40

    return (
        delta.astype(np.float32),
        pulse.astype(np.float32),
        macd.astype(np.float32),
        mfi.astype(np.float32),
    )


def _bars_from_1s(ts: np.ndarray, close: np.ndarray, high: np.ndarray, low: np.ndarray) -> pd.DataFrame:
    """Aggregate 1s OHLC arrays into closed M1 DataFrame keyed by minute start."""
    mins = (np.asarray(ts, dtype=np.int64) // 60) * 60
    df = pd.DataFrame({
        "time": mins,
        "open": np.asarray(close, dtype=np.float64),
        "high": np.asarray(high, dtype=np.float64),
        "low": np.asarray(low, dtype=np.float64),
        "close": np.asarray(close, dtype=np.float64),
    })
    bars = df.groupby("time", as_index=False).agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
    })
    return bars.sort_values("time").reset_index(drop=True)


def project_causal_engine_track(
    ts_stream: np.ndarray,
    bars_df: pd.DataFrame,
    tcn_engine: MultiTimeframeTRATCN,
    hmm_det: HMMAnomalyDetector,
    eval_stride_sec: int = 300,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluate SMC + GPU TRA-TCN + HMM + MTF strictly causally over `ts_stream`
    at >= `eval_stride_sec` spacing. Only bars with `time <= cur_min - 60` are used.
    Returns `(eval_ts [M], engine_mat [M, 20])`.
    """
    bars_df = bars_df.sort_values("time").drop_duplicates(subset=["time"], keep="last").reset_index(drop=True)
    m1_times = bars_df["time"].to_numpy(dtype=np.int64)
    m1_records = bars_df.to_dict("records")

    eval_ts_list: List[float] = []
    rows_20: List[np.ndarray] = []
    last_eval_t = -1e18

    for k in range(len(ts_stream)):
        t_k = float(ts_stream[k])
        if (t_k - last_eval_t) < float(eval_stride_sec):
            continue
        cur_min = int(t_k // 60) * 60
        cutoff_bar_ts = cur_min - 60
        end_pos = int(np.searchsorted(m1_times, cutoff_bar_ts, side="right"))
        start_pos = max(0, end_pos - 240)
        if (end_pos - start_pos) < 30:
            continue

        last_eval_t = t_k
        sub = bars_df.iloc[start_pos:end_pos].reset_index(drop=True)
        px_ref = float(sub["close"].iloc[-1])
        atr_m1 = max(15.0, float((sub["high"] - sub["low"]).tail(14).mean()))

        try:
            smc_res = SMCEngine.analyze_micro(sub.tail(140), window_bars=140, swing_len=3, detail_level="normal")
            lo, hi, smc_b, pp_d, pp_c, sp_d, sp_p, zimb, sw_d = _extract_smc_summary(smc_res, px_ref, atr_m1)
        except Exception:
            lo, hi, smc_b, pp_d, pp_c, sp_d, sp_p, zimb, sw_d = px_ref - 40.0, px_ref + 40.0, 0.0, 0.0, 50.0, 0.0, 50.0, 0.0, 0.0

        try:
            mtf_res = MTFDriftAnalyzer.analyze(m1_records[start_pos:end_pos], px_ref)
            mtf_b = str(mtf_res.get("bias", "NEUTRAL")).upper()
            mtf_s = float(mtf_res.get("strength", 0.0) or 0.0)
            mtf_signed = mtf_s if mtf_b == "BULLISH" else (-mtf_s if mtf_b == "BEARISH" else 0.0)
        except Exception:
            mtf_signed = 0.0

        try:
            tcn_res = tcn_engine.evaluate_all(sub)
            cf = tcn_res.get("confluence", {}) or {}
            t_pl = float(cf.get("p_long_weighted", 0.33) or 0.33)
            t_ps = float(cf.get("p_short_weighted", 0.33) or 0.33)
            t_pn = max(0.0, 1.0 - t_pl - t_ps)
        except Exception:
            t_pl, t_ps, t_pn = 0.33, 0.33, 0.34

        try:
            hr = hmm_det.detect(sub.tail(120))
            if hr and hr.get("anomaly_level") != "insufficient_data":
                h_anom = float(hr.get("anomaly_score", 0.0) or 0.0)
                h_ent = float(hr.get("entropy_norm", 0.0) or 0.0)
                h_kl = float(hr.get("kl_stationary", 0.0) or 0.0)
                h_surp = float(hr.get("bayesian_surprise", 0.0) or 0.0)
                h_dqs = float(hr.get("dq_speed", 0.0) or 0.0)
                h_ret1 = float(hr.get("expected_return_1", 0.0) or 0.0)
            else:
                h_anom = h_ent = h_kl = h_surp = h_dqs = h_ret1 = 0.0
        except Exception:
            h_anom = h_ent = h_kl = h_surp = h_dqs = h_ret1 = 0.0

        vec20 = np.array([
            lo, hi, smc_b, pp_d, pp_c, sp_d, sp_p, zimb, sw_d, mtf_signed,
            t_pl, t_ps, t_pn, atr_m1, h_anom, h_ent, h_kl, h_surp, h_dqs, h_ret1,
        ], dtype=np.float32)
        eval_ts_list.append(t_k)
        rows_20.append(vec20)

    if not eval_ts_list:
        return np.zeros(0, dtype=np.float64), np.zeros((0, 20), dtype=np.float32)
    return np.asarray(eval_ts_list, dtype=np.float64), np.vstack(rows_20).astype(np.float32)


def audit_engine_cache_causality(
    tcn_engine: MultiTimeframeTRATCN,
    hmm_det: HMMAnomalyDetector,
    day: str = "2026-12-01",
) -> float:
    """Prove future price corruption (+/-$5000) causes 0.0 diff on past cache values."""
    npz_path = os.path.join(BINANCE_CORPUS_DIR, f"BTCUSDT_1s_{day}.npz")
    d = np.load(npz_path)
    ts = d["ts"][:7200].astype(np.float64)
    cl = d["close"][:7200].astype(np.float64)
    hi = d["high"][:7200].astype(np.float64)
    lo = d["low"][:7200].astype(np.float64)

    t_cut_min = (int(ts[len(ts) // 2]) // 60) * 60
    safe_1s = ts < float(t_cut_min)

    bars_orig = _bars_from_1s(ts, cl, hi, lo)
    ev_t0, mat0 = project_causal_engine_track(ts, bars_orig, tcn_engine, hmm_det, eval_stride_sec=600)
    fd0, fm0, dc0, mc0 = compute_causal_1s_indicators(ts, cl)

    rng = np.random.default_rng(777)
    fut_mask = ts >= float(t_cut_min)
    cl_c = cl.copy(); hi_c = hi.copy(); lo_c = lo.copy()
    shk = rng.uniform(-5000.0, 5000.0, size=int(np.sum(fut_mask)))
    cl_c[fut_mask] += shk
    hi_c[fut_mask] += np.abs(shk)
    lo_c[fut_mask] -= np.abs(shk)

    bars_c = _bars_from_1s(ts, cl_c, hi_c, lo_c)
    ev_t1, mat1 = project_causal_engine_track(ts, bars_c, tcn_engine, hmm_det, eval_stride_sec=600)
    fd1, fm1, dc1, mc1 = compute_causal_1s_indicators(ts, cl_c)

    safe_ev = ev_t0 < float(t_cut_min)
    assert np.array_equal(ev_t0[safe_ev], ev_t1[ev_t1 < float(t_cut_min)])
    diff_mat = float(np.max(np.abs(mat0[safe_ev] - mat1[ev_t1 < float(t_cut_min)])))
    diff_ind = float(max(
        np.max(np.abs(fd0[safe_1s] - fd1[safe_1s])),
        np.max(np.abs(fm0[safe_1s] - fm1[safe_1s])),
        np.max(np.abs(dc0[safe_1s] - dc1[safe_1s])),
        np.max(np.abs(mc0[safe_1s] - mc1[safe_1s])),
    ))
    max_diff = max(diff_mat, diff_ind)
    assert max_diff <= 1e-9, f"CAUSALITY BREACH in engine cache: {max_diff}"
    return max_diff


def _warmup_bars_for_day(day: str) -> pd.DataFrame:
    """Load up to 5 hours of closed prior-day M1 bars; TRAIN days NEVER read HOLDOUT files."""
    dt_day = datetime.datetime.strptime(day, "%Y-%m-%d")
    prev_day = (dt_day - datetime.timedelta(days=1)).strftime("%Y-%m-%d")
    if day in TRAIN_DAYS and prev_day in HOLDOUT_DAYS:
        return pd.DataFrame(columns=["time", "open", "high", "low", "close"])
    prev_path = os.path.join(BINANCE_CORPUS_DIR, f"BTCUSDT_1s_{prev_day}.npz")
    if not os.path.exists(prev_path):
        return pd.DataFrame(columns=["time", "open", "high", "low", "close"])
    dp = np.load(prev_path)
    n_tail = min(len(dp["ts"]), 5 * 3600)
    return _bars_from_1s(
        dp["ts"][-n_tail:],
        dp["close"][-n_tail:],
        dp["high"][-n_tail:],
        dp["low"][-n_tail:],
    )


def build_binance_day_cache(
    day: str,
    tcn_engine: MultiTimeframeTRATCN,
    hmm_det: HMMAnomalyDetector,
    eval_stride_sec: int = 300,
    overwrite: bool = False,
) -> str:
    out_path = os.path.join(BINANCE_CORPUS_DIR, f"engine_cache_{day}.npz")
    if os.path.exists(out_path) and not overwrite:
        return out_path

    t0 = time.time()
    in_path = os.path.join(BINANCE_CORPUS_DIR, f"BTCUSDT_1s_{day}.npz")
    d = np.load(in_path)
    ts = d["ts"].astype(np.float64)
    cl = d["close"].astype(np.float64)
    hi = d["high"].astype(np.float64)
    lo = d["low"].astype(np.float64)

    bars_warm = _warmup_bars_for_day(day)
    bars_day = _bars_from_1s(ts, cl, hi, lo)
    bars_all = pd.concat([bars_warm, bars_day], ignore_index=True) if not bars_warm.empty else bars_day

    eval_ts, eng_mat = project_causal_engine_track(
        ts_stream=ts,
        bars_df=bars_all,
        tcn_engine=tcn_engine,
        hmm_det=hmm_det,
        eval_stride_sec=eval_stride_sec,
    )
    fd, fm, dc, mc = compute_causal_1s_indicators(ts, cl)

    tmp = out_path + ".tmp.npz"
    np.savez_compressed(
        tmp,
        day=np.array([day]),
        engine_cols=np.array(list(ENGINE_COLS[:20])),
        eval_ts=eval_ts,
        engine_mat=eng_mat,
        ts=ts,
        flow_delta=fd,
        flow_mfi=fm,
        df_curve=dc,
        macd_hist=mc,
    )
    os.replace(tmp, out_path)
    nz_smc = float(np.mean(np.abs(eng_mat[:, 2]) > 0.01)) * 100.0 if len(eng_mat) else 0.0
    nz_tcn = float(np.mean(np.abs(eng_mat[:, 10] - eng_mat[:, 11]) > 0.01)) * 100.0 if len(eng_mat) else 0.0
    print(
        f"[CACHE] {day}: evals={len(eval_ts):4d} | smc_nz={nz_smc:5.1f}% | tcn_nz={nz_tcn:5.1f}% | "
        f"{time.time() - t0:.1f}s -> {os.path.basename(out_path)}",
        flush=True,
    )
    return out_path


def build_live_deep_l2_cache(
    tcn_engine: MultiTimeframeTRATCN,
    hmm_det: HMMAnomalyDetector,
    eval_stride_sec: int = 300,
    overwrite: bool = False,
) -> str:
    if os.path.exists(LIVE_DEEP_CACHE_PATH) and not overwrite:
        return LIVE_DEEP_CACHE_PATH
    t0 = time.time()
    rows = load_merged_1s_stream_rows()
    ts = np.array([float(r["ts"]) for r in rows], dtype=np.float64)
    ic_mid = np.array([float(r["ic_mid"]) for r in rows], dtype=np.float64)
    bars_all = _bars_from_1s(ts, ic_mid, ic_mid, ic_mid)

    eval_ts, eng_mat = project_causal_engine_track(
        ts_stream=ts,
        bars_df=bars_all,
        tcn_engine=tcn_engine,
        hmm_det=hmm_det,
        eval_stride_sec=eval_stride_sec,
    )
    fd, fm, dc, mc = compute_causal_1s_indicators(ts, ic_mid)

    tmp = LIVE_DEEP_CACHE_PATH + ".tmp.npz"
    np.savez_compressed(
        tmp,
        day=np.array(["LIVE_DEEP_L2"]),
        engine_cols=np.array(list(ENGINE_COLS[:20])),
        eval_ts=eval_ts,
        engine_mat=eng_mat,
        ts=ts,
        flow_delta=fd,
        flow_mfi=fm,
        df_curve=dc,
        macd_hist=mc,
    )
    os.replace(tmp, LIVE_DEEP_CACHE_PATH)
    print(
        f"[CACHE] LIVE_DEEP_L2: rows={len(ts):,} | evals={len(eval_ts):4d} | "
        f"{time.time() - t0:.1f}s -> {os.path.basename(LIVE_DEEP_CACHE_PATH)}",
        flush=True,
    )
    return LIVE_DEEP_CACHE_PATH


def load_day_engine_cache(day: str) -> Optional[Dict[str, np.ndarray]]:
    p = os.path.join(BINANCE_CORPUS_DIR, f"engine_cache_{day}.npz")
    if not os.path.exists(p):
        return None
    d = np.load(p)
    return {k: d[k] for k in ("eval_ts", "engine_mat", "ts", "flow_delta", "flow_mfi", "df_curve", "macd_hist")}


def load_live_deep_l2_engine_cache() -> Optional[Dict[str, np.ndarray]]:
    if not os.path.exists(LIVE_DEEP_CACHE_PATH):
        return None
    d = np.load(LIVE_DEEP_CACHE_PATH)
    return {k: d[k] for k in ("eval_ts", "engine_mat", "ts", "flow_delta", "flow_mfi", "df_curve", "macd_hist")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", nargs="*", default=[])
    parser.add_argument("--include-live", action="store_true")
    parser.add_argument("--stride", type=int, default=300)
    parser.add_argument("--shard", type=str, default="0/1", help="worker shard idx/total e.g. 0/2")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()

    tcn_engine = MultiTimeframeTRATCN(symbol="BTCUSD")
    hmm_det = HMMAnomalyDetector(instrument="BTCUSD")

    max_diff = audit_engine_cache_causality(tcn_engine, hmm_det)
    print(f"🔒 [ENGINE CACHE CAUSALITY AUDIT OK] max_abs_diff={max_diff:.1e}", flush=True)
    if args.audit_only:
        return

    all_days = list(args.days) if args.days else list(TRAIN_DAYS + HOLDOUT_DAYS)
    sh_idx, sh_tot = (int(x) for x in args.shard.split("/"))
    my_days = [d for i, d in enumerate(all_days) if (i % sh_tot) == sh_idx]

    for day in my_days:
        build_binance_day_cache(
            day=day,
            tcn_engine=tcn_engine,
            hmm_det=hmm_det,
            eval_stride_sec=int(args.stride),
            overwrite=bool(args.overwrite),
        )

    if args.include_live and sh_idx == (sh_tot - 1):
        build_live_deep_l2_cache(
            tcn_engine=tcn_engine,
            hmm_det=hmm_det,
            eval_stride_sec=int(args.stride),
            overwrite=bool(args.overwrite),
        )


if __name__ == "__main__":
    main()
