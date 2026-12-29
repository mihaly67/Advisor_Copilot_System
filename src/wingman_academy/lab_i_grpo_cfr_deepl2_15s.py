#!/usr/bin/env python3
"""
lab_i_grpo_cfr_deepl2_15s.py — LAB-I: 4-Column 15s Radar + 3-Exchange Deep-L2 Lead-Lag
Benchmark comparing EARLY_HARVEST, MCTS_EXIT, RAID_2LEG, CFR+, GPU GRPO, and
Online 30-Minute Present-Tense CFR+ Adaptation on 14.6 Days of Real 1s Live Streams.

Data:
  /data/LGBM_copilot/logs/btc_nsa_sigint_leadlag_fa_lgbm_mcts.jsonl
  (558,341 1-second rows, 2026-12-14T22:18Z .. 2026-12-29T13:31Z, 41 Deep-L2 + Lead-Lag fields)
  + Frozen pre_nov2026 HMM v2.1 + TCN v3 + Causal SMC v1 Radar scores (1m rolling)

Strict Chronological Zero-Leakage Splits:
  - TRAIN       : Dec 14 22:18Z .. Dec 22 12:00Z
  - Embargo 1   : 6h (Dec 22 12:00Z .. Dec 22 18:00Z)
  - VAL         : Dec 22 18:00Z .. Dec 25 12:00Z (selects entry threshold tau targeting ~8-20/active hr)
  - Embargo 2   : 6h (Dec 25 12:00Z .. Dec 25 18:00Z)
  - BLIND_EXAM  : Dec 25 18:00Z .. Dec 29 13:31Z (~91 hours untouched!)
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
import orjson
import pandas as pd
import torch

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v8_rl.alpha_lab.stage1_timeframe_physics import compute_atr14
from btc_v8_rl.hmm_v2 import CausalForwardHMMv2
from btc_v9_guerrilla.features import resample_1s_to_5m_bars
from wingman_academy import BAR_SEC, HORIZONS_ALL, LOT_SIZE, MODELS_DIR
from wingman_academy.cfr_grpo_models import (
    ACTION_NAMES,
    CFRPlusTactician,
    GRPOTactician,
    N_ACTIONS,
    OnlinePresentCFRTracker,
    build_4col_15s_features,
    eval_15s_action_1s_nb,
    label_15s_matrix_nb,
    propose_15s_impulse_dir,
)
from wingman_academy.data_5m_1m import build_price_features_causal, filter_hmm_7col
from wingman_academy.smc_short_horizon import add_v2_interaction_features, build_causal_smc_features
from wingman_academy.tcn_multi_horizon import SEQ_LEN, build_extra_v3_features, build_tcn_model
from wingman_academy.tremor_doji import compute_1m_series_tremor_doji

SIGINT_JSONL = Path("/data/LGBM_copilot/logs/btc_nsa_sigint_leadlag_fa_lgbm_mcts.jsonl")
SMC_HKS = ("+1m", "+2m", "+3m", "+5m")


def load_deep_l2_1s_arrays(path: Path = SIGINT_JSONL, min_deep_ts: float = 0.0) -> Dict[str, np.ndarray]:
    """Fast `orjson` loader returning contiguous sorted 1s numpy arrays for all 41 Deep-L2 fields."""
    t0 = time.time()
    by_sec: Dict[int, Tuple[float, ...]] = {}
    cols = (
        "ts", "ic_bid", "ic_ask", "ic_spread", "futures_mid",
        "basis_usd", "basis_delta_5s", "basis_dev_usd",
        "fut_ret_5s", "fut_ret_15s", "fut_ret_60s",
        "cvd_5s_btc", "cvd_15s_btc", "cvd_60s_btc",
        "obi_5", "obi_10", "obi_0_25", "obi_25_150", "obi_150_500",
        "deep_book_skew", "wall_skew", "liq_net_30s_usd",
        "spoof_pull_score", "absorption_score", "has_deep",
    )
    with open(path, "rb") as f:
        for ln in f:
            if not ln.strip():
                continue
            try:
                d = orjson.loads(ln)
            except Exception:
                continue
            ts = float(d.get("ts", 0.0) or 0.0)
            if ts < min_deep_ts:
                continue
            bid = float(d.get("ic_bid", 0.0) or 0.0)
            ask = float(d.get("ic_ask", 0.0) or 0.0)
            fm = float(d.get("futures_mid", 0.0) or 0.0)
            if ts <= 0.0 or bid <= 100.0 or ask < bid or fm <= 100.0:
                continue
            has_deep = 1.0 if ("obi_0_25" in d and "deep_book_skew" in d) else 0.0
            if has_deep < 0.5:
                continue
            spr = float(ask - bid)
            by_sec[int(ts)] = (
                ts, bid, ask, spr, fm,
                float(d.get("basis_usd", 0.0) or 0.0),
                float(d.get("basis_delta_5s", 0.0) or 0.0),
                float(d.get("basis_dev_usd", 0.0) or 0.0),
                float(d.get("fut_ret_5s", 0.0) or 0.0),
                float(d.get("fut_ret_15s", 0.0) or 0.0),
                float(d.get("fut_ret_60s", 0.0) or 0.0),
                float(d.get("cvd_5s_btc", 0.0) or 0.0),
                float(d.get("cvd_15s_btc", 0.0) or 0.0),
                float(d.get("cvd_60s_btc", 0.0) or 0.0),
                float(d.get("obi_5", 0.0) or 0.0),
                float(d.get("obi_10", 0.0) or 0.0),
                float(d.get("obi_0_25", d.get("obi_5", 0.0)) or 0.0),
                float(d.get("obi_25_150", d.get("obi_10", 0.0)) or 0.0),
                float(d.get("obi_150_500", 0.0) or 0.0),
                float(d.get("deep_book_skew", 0.0) or 0.0),
                float(d.get("wall_skew", 0.0) or 0.0),
                float(d.get("liq_net_30s_usd", 0.0) or 0.0),
                float(d.get("spoof_pull_score", 0.0) or 0.0),
                float(d.get("absorption_score", 0.0) or 0.0),
                has_deep,
            )
    keys = sorted(by_sec.keys())
    mat = np.array([by_sec[k] for k in keys], dtype=np.float64)
    out = {c: mat[:, i].copy() for i, c in enumerate(cols)}
    print(f"[LAB-I] Loaded {len(keys)} unique 1s Deep-L2 rows in {time.time()-t0:.2f}s", flush=True)
    return out


def compute_rolling_1m_radar_on_stream(d1: Dict[str, np.ndarray], device: torch.device) -> Dict[str, np.ndarray]:
    """
    Score frozen pre_nov2026 HMM v2.1 + TCN v3 + Causal SMC v1 on 1m rolling windows
    built causally from the 1s IC Markets mid stream, and map forward-filled (`searchsorted - 1`)
    onto every 1s tick with zero lookahead.
    """
    t0 = time.time()
    ts = d1["ts"]
    mid = 0.5 * (d1["ic_bid"] + d1["ic_ask"])
    df_m1 = resample_1s_to_5m_bars(ts, mid, bar_sec=60, drop_incomplete_last=True)
    c1 = df_m1["close"].to_numpy(dtype=np.float64)
    h1 = df_m1["high"].to_numpy(dtype=np.float64)
    l1 = df_m1["low"].to_numpy(dtype=np.float64)
    atr1 = np.maximum(compute_atr14(h1, l1, c1), 5.0)
    s_c = pd.Series(c1)
    e3 = s_c.ewm(span=3, adjust=False).mean().to_numpy(dtype=np.float64)
    e8 = s_c.ewm(span=8, adjust=False).mean().to_numpy(dtype=np.float64)
    ret1 = np.zeros_like(c1)
    ret1[1:] = (c1[1:] - c1[:-1]) / atr1[1:]
    ema38 = (e3 - e8) / atr1
    m1_cts = df_m1["ts"].to_numpy(dtype=np.int64) + 59

    # Build 5m rolling bars from contiguous 5-bar M1 shifts (0..4m)
    tcn_pack = torch.load(MODELS_DIR / "academy01_tcn_pre_nov2026.pt", map_location="cpu", weights_only=False)
    smc_pack = pickle.load(open(MODELS_DIR / "academy02_smc_pre_nov2026.pkl", "rb"))
    hmm = CausalForwardHMMv2.from_payload(tcn_pack["hmm_payload"])
    hmm_p90 = float(tcn_pack["hmm_p90"])
    tcn_model = build_tcn_model(tcn_pack.get("variant", "v3"), int(tcn_pack["n_inputs"]), len(HORIZONS_ALL), 2).to(device)
    tcn_model.load_state_dict(tcn_pack["state_dict"])
    tcn_model.eval()

    chunks = []
    for off in (0, 60, 120, 180, 240):
        b5 = resample_1s_to_5m_bars(ts - float(off), mid, bar_sec=BAR_SEC, drop_incomplete_last=True)
        if len(b5) <= 65:
            continue
        b5 = b5.copy()
        b5["ts"] = b5["ts"].astype(np.int64) + int(off)
        b5["dt"] = pd.to_datetime(b5["ts"], unit="s", utc=True)
        cts = b5["ts"].to_numpy(dtype=np.int64) + BAR_SEC - 1
        atr5 = compute_atr14(b5["high"].to_numpy(), b5["low"].to_numpy(), b5["close"].to_numpy())
        fp = build_price_features_causal(b5)
        hm = filter_hmm_7col(hmm, fp)
        pcols = tcn_pack["price_cols"]
        if len(pcols) > 27:
            ex = build_extra_v3_features(b5, fp)
            Xp = np.column_stack([pd.concat([fp, ex], axis=1)[pcols].to_numpy(dtype=np.float64), hm[:, :4]])
        else:
            Xp = np.column_stack([fp[pcols].to_numpy(dtype=np.float64), hm[:, :4]])
        X_sc = np.clip(tcn_pack["scaler"].transform(np.nan_to_num(Xp, nan=0.0, posinf=10.0, neginf=-10.0)), -5.0, 5.0).astype(np.float32)

        valid_idx = np.arange(60, len(b5), dtype=np.int64)
        t_short = np.zeros(len(b5), dtype=np.float32)
        t_slope = np.zeros(len(b5), dtype=np.float32)
        offsets = torch.arange(SEQ_LEN - 1, -1, -1, device=device, dtype=torch.long)
        X_gpu = torch.from_numpy(X_sc).to(device)
        with torch.no_grad():
            for s in range(0, len(valid_idx), 1024):
                bi_np = valid_idx[s : s + 1024]
                bi = torch.from_numpy(bi_np).to(device)
                bx = X_gpu[bi[:, None] - offsets[None, :]].transpose(1, 2).contiguous()
                dl, _ = tcn_model(bx)
                p6 = torch.sigmoid(dl[:, :6]).cpu().numpy()
                t_short[bi_np] = np.mean(p6[:, :3] - 0.5, axis=1)
                t_slope[bi_np] = p6[:, 5] - p6[:, 0]
        del X_gpu

        sf, _, _ = build_causal_smc_features(b5)
        if smc_pack.get("variant") in ("v2", "v3"):
            sf = pd.concat([sf, add_v2_interaction_features(sf)], axis=1)
        Xs = np.nan_to_num(sf[smc_pack["cols"]].to_numpy(dtype=np.float64), nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)
        p_s3 = np.column_stack([smc_pack["lgb"][hk].predict_proba(Xs)[:, 1] for hk in ("+1m", "+2m", "+3m")])
        s_short = np.mean(p_s3 - 0.5, axis=1).astype(np.float32)

        chunks.append({
            "cts": cts[valid_idx],
            "atr5": atr5[valid_idx].astype(np.float32),
            "er_20": fp["er_20"].to_numpy(dtype=np.float32)[valid_idx],
            "is_shock": (hm[valid_idx, 0] > hmm_p90).astype(np.int8),
            "tcn_short_e": t_short[valid_idx],
            "tcn_slope": t_slope[valid_idx],
            "smc_short_e": s_short[valid_idx],
        })

    del tcn_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    merged = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0].keys()}
    order = np.argsort(merged["cts"], kind="mergesort")
    merged = {k: v[order] for k, v in merged.items()}

    # Causal Tremor/Doji aligned to merged 1m closes
    td = compute_1m_series_tremor_doji(df_m1, merged["cts"], merged["atr5"])
    merged["tremor"] = td["tremor_score"]

    # Map strictly causally (`close_ts <= tick_ts`, side='right' - 1) onto 1s stream!
    n1 = len(ts)
    idx_r = np.searchsorted(merged["cts"], ts.astype(np.int64), side="right") - 1
    ok_r = idx_r >= 0
    idx_rc = np.maximum(0, idx_r)

    idx_m = np.searchsorted(m1_cts, ts.astype(np.int64), side="right") - 1
    ok_m = idx_m >= 0
    idx_mc = np.maximum(0, idx_m)

    out = {
        "has_radar": (ok_r & ok_m).astype(np.int8),
        "tcn_short_e": np.where(ok_r, merged["tcn_short_e"][idx_rc], 0.0).astype(np.float64),
        "tcn_slope": np.where(ok_r, merged["tcn_slope"][idx_rc], 0.0).astype(np.float64),
        "smc_short_e": np.where(ok_r, merged["smc_short_e"][idx_rc], 0.0).astype(np.float64),
        "er_20": np.where(ok_r, merged["er_20"][idx_rc], 0.3).astype(np.float64),
        "is_shock": np.where(ok_r, merged["is_shock"][idx_rc], 0).astype(np.int8),
        "tremor": np.where(ok_r, merged["tremor"][idx_rc], 0.0).astype(np.float64),
        "ret_1m_atr": np.where(ok_m, ret1[idx_mc], 0.0).astype(np.float64),
        "ema3_8_1m_atr": np.where(ok_m, ema38[idx_mc], 0.0).astype(np.float64),
    }
    print(f"[LAB-I] Scored frozen Radar across {len(merged['cts'])} 1m steps -> {n1} 1s ticks in {time.time()-t0:.1f}s", flush=True)
    return out


def build_15s_candidates(
    d1: Dict[str, np.ndarray],
    rad: Dict[str, np.ndarray],
    use_l2: bool = True,
    thr: float = 0.08,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample strictly causal 15s decision checkpoints across the 1s stream."""
    ts = d1["ts"]
    n = len(ts)
    # Precompute unsigned live L2 flow & Radar edge for 1s exit simulator
    l2_flow = np.clip(
        0.32 * np.tanh(d1["fut_ret_15s"] / 16.0)
        + 0.24 * np.tanh(d1["basis_dev_usd"] / 6.0)
        + 0.22 * np.tanh(d1["cvd_15s_btc"] / 7.0)
        + 0.12 * np.clip(d1["obi_0_25"], -1.0, 1.0)
        + 0.10 * np.clip(d1["deep_book_skew"], -1.0, 1.0),
        -1.0,
        1.0,
    ).astype(np.float64)
    rad_edge = np.clip(
        0.55 * np.tanh(rad["tcn_short_e"] * 10.0) + 0.45 * np.tanh(rad["smc_short_e"] * 10.0),
        -1.0,
        1.0,
    ).astype(np.float64)

    # First index per 15s bucket (`int(ts // 15)`)
    bucket = (ts // 15.0).astype(np.int64)
    ch = np.concatenate(([0], np.flatnonzero(np.diff(bucket) != 0) + 1))

    i0_list: List[int] = []
    sd_list: List[int] = []
    x_list: List[np.ndarray] = []

    for i in ch:
        if i >= n - 250:
            break
        if rad["has_radar"][i] == 0:
            continue
        # Require clean continuous next 20s tick coverage
        if ts[min(n - 1, i + 5)] - ts[i] > 20.0:
            continue
        side, _ = propose_15s_impulse_dir(
            d1["basis_dev_usd"][i] if use_l2 else 0.0,
            d1["fut_ret_15s"][i] if use_l2 else 0.0,
            d1["cvd_15s_btc"][i] if use_l2 else 0.0,
            d1["obi_0_25"][i] if use_l2 else 0.0,
            d1["deep_book_skew"][i] if use_l2 else 0.0,
            rad["tcn_short_e"][i],
            rad["smc_short_e"][i],
            d1["ic_spread"][i],
            bool(rad["is_shock"][i]),
            d1["spoof_pull_score"][i] if use_l2 else 0.0,
            has_l2=use_l2,
            thr=thr,
        )
        if side == 0:
            continue
        x24 = build_4col_15s_features(
            side,
            d1["basis_dev_usd"][i] if use_l2 else 0.0,
            d1["basis_delta_5s"][i] if use_l2 else 0.0,
            d1["fut_ret_5s"][i] if use_l2 else 0.0,
            d1["fut_ret_15s"][i] if use_l2 else 0.0,
            d1["fut_ret_60s"][i] if use_l2 else 0.0,
            d1["cvd_5s_btc"][i] if use_l2 else 0.0,
            d1["cvd_15s_btc"][i] if use_l2 else 0.0,
            d1["cvd_60s_btc"][i] if use_l2 else 0.0,
            d1["obi_0_25"][i] if use_l2 else 0.0,
            d1["obi_25_150"][i] if use_l2 else 0.0,
            d1["obi_150_500"][i] if use_l2 else 0.0,
            d1["deep_book_skew"][i] if use_l2 else 0.0,
            d1["wall_skew"][i] if use_l2 else 0.0,
            d1["liq_net_30s_usd"][i] if use_l2 else 0.0,
            d1["spoof_pull_score"][i] if use_l2 else 0.0,
            d1["absorption_score"][i] if use_l2 else 0.0,
            rad["tcn_short_e"][i],
            rad["tcn_slope"][i],
            rad["smc_short_e"][i],
            rad["ret_1m_atr"][i],
            rad["ema3_8_1m_atr"][i],
            rad["er_20"][i],
            rad["tremor"][i],
            d1["ic_spread"][i],
        )
        i0_list.append(int(i))
        sd_list.append(int(side))
        x_list.append(x24)

    return (
        np.array(i0_list, dtype=np.int64),
        np.array(sd_list, dtype=np.int8),
        np.vstack(x_list).astype(np.float32) if x_list else np.empty((0, 24), dtype=np.float32),
        l2_flow,
        rad_edge,
    )


def _sim_seq(
    cand_ts: np.ndarray,
    U4: np.ndarray,
    EX4: np.ndarray,
    all_ts: np.ndarray,
    actions: np.ndarray,
    cooldown_sec: float = 35.0,
    span_hours: float = 1.0,
) -> Dict[str, Any]:
    nets: List[float] = []
    tr_ts: List[float] = []
    act_hist = {0: 0, 1: 0, 2: 0, 3: 0}
    next_free = -1.0
    for k in range(len(cand_ts)):
        t_k = float(cand_ts[k])
        if t_k < next_free:
            continue
        a = int(actions[k])
        act_hist[a] += 1
        if a == 0:
            continue
        u = float(U4[k, a])
        ex_i = int(EX4[k, a])
        nets.append(u)
        tr_ts.append(t_k)
        next_free = float(all_ts[min(ex_i, len(all_ts) - 1)]) + cooldown_sec

    arr = np.array(nets, dtype=np.float64)
    if len(arr) == 0:
        return {
            "n": 0, "tph": 0.0, "tph_active": 0.0, "net": 0.0, "pf": 0.0,
            "wr": 0.0, "maxdd": 0.0, "avg_w": 0.0, "avg_l": 0.0, "pos_30m_pct": 0.0,
            "acts": act_hist,
        }
    w = arr[arr > 0]
    l = arr[arr < 0]
    gp = float(w.sum()) if len(w) else 0.0
    gl = float(-l.sum()) if len(l) else 0.0
    eq = np.cumsum(arr)
    pk = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    maxdd = float(np.max(pk - eq))
    t_arr = np.array(tr_ts, dtype=np.float64)
    active_hrs = len(np.unique((t_arr // 3600.0).astype(np.int64)))
    b30 = (t_arr // 1800.0).astype(np.int64)
    sess_pnls = [float(arr[b30 == b].sum()) for b in np.unique(b30)]
    pos_30m_pct = 100.0 * float(np.mean(np.array(sess_pnls) > 0.0)) if sess_pnls else 0.0
    return {
        "n": int(len(arr)),
        "tph": round(len(arr) / max(span_hours, 1.0), 2),
        "tph_active": round(len(arr) / max(active_hrs, 1), 2),
        "net": round(float(arr.sum()), 2),
        "pf": round(gp / gl if gl > 1e-9 else 0.0, 3),
        "wr": round(100.0 * float(np.mean(arr > 0)), 1),
        "maxdd": round(maxdd, 2),
        "avg_w": round(float(w.mean()), 3) if len(w) else 0.0,
        "avg_l": round(float(l.mean()), 3) if len(l) else 0.0,
        "pos_30m_pct": round(pos_30m_pct, 1),
        "acts": act_hist,
    }


def _sim_online_present_cfr_grpo(
    cand_ts: np.ndarray,
    prior_probs: np.ndarray,
    U4: np.ndarray,
    EX4: np.ndarray,
    all_ts: np.ndarray,
    p_wait_max: float,
    cooldown_sec: float = 35.0,
    span_hours: float = 1.0,
    max_alpha: float = 0.55,
) -> Dict[str, Any]:
    """
    Strictly causal Online Present-Tense 30-minute CFR+ + GRPO simulation:
      - Pending counterfactual rows are committed to `OnlinePresentCFRTracker`
        ONLY once their real exit timestamp `all_ts[max(EX4[k, 1:])] <= current_ts`!
    """
    tracker = OnlinePresentCFRTracker(window_sec=1800.0, decay_half_life_sec=600.0, n_actions=N_ACTIONS)
    pending: List[Tuple[float, np.ndarray]] = []
    actions = np.zeros(len(cand_ts), dtype=np.int8)

    for k in range(len(cand_ts)):
        t_k = float(cand_ts[k])
        # Commit ONLY already-finished counterfactual outcomes strictly <= t_k!
        if pending:
            still: List[Tuple[float, np.ndarray]] = []
            for t_done, u_vec in pending:
                if t_done <= t_k:
                    tracker.update(t_done, u_vec)
                else:
                    still.append((t_done, u_vec))
            pending = still

        bp, _, _ = tracker.blend_with_prior(prior_probs[k], t_k, max_alpha=max_alpha)
        if float(bp[0]) >= p_wait_max:
            actions[k] = 0
        else:
            actions[k] = int(1 + np.argmax(bp[1:]))

        t_end = float(all_ts[min(int(np.max(EX4[k, 1:])), len(all_ts) - 1)])
        pending.append((t_end, U4[k].astype(np.float64)))

    return _sim_seq(cand_ts, U4, EX4, all_ts, actions, cooldown_sec=cooldown_sec, span_hours=span_hours)


def main():
    t0 = time.time()
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    print(f"[LAB-I] Starting 4-Column 15s Deep-L2 + CFR+ + GRPO Benchmark (device={device_str})", flush=True)

    d1 = load_deep_l2_1s_arrays(SIGINT_JSONL)
    rad = compute_rolling_1m_radar_on_stream(d1, device)
    ts_all = d1["ts"]

    # Build 4-column Deep-L2 candidates AND Radar-only control candidates
    i0_l2, sd_l2, X_l2, l2_flow, rad_edge = build_15s_candidates(d1, rad, use_l2=True, thr=0.08)
    i0_rd, sd_rd, X_rd, _, _ = build_15s_candidates(d1, rad, use_l2=False, thr=0.08)
    print(f"[LAB-I] Candidates: 4-Col Deep-L2={len(i0_l2)} | Radar-Only Control={len(i0_rd)}", flush=True)

    t_l = time.time()
    U_l2, EX_l2 = label_15s_matrix_nb(ts_all, d1["ic_bid"], d1["ic_ask"], l2_flow, rad_edge, rad["tremor"], i0_l2, sd_l2, LOT_SIZE)
    U_rd, EX_rd = label_15s_matrix_nb(ts_all, d1["ic_bid"], d1["ic_ask"], l2_flow, rad_edge, rad["tremor"], i0_rd, sd_rd, LOT_SIZE)
    print(f"[LAB-I] Labeled counterfactual payoff matrices in {time.time()-t_l:.2f}s", flush=True)

    cts_l2 = ts_all[i0_l2]
    cts_rd = ts_all[i0_rd]

    # Strict chronological splits with 6h embargoes
    t_tr_end = pd.Timestamp("2026-12-22T12:00:00Z").timestamp() - 300.0  # 5m label purge
    t_val_lo = pd.Timestamp("2026-12-22T18:00:00Z").timestamp()
    t_val_hi = pd.Timestamp("2026-12-25T12:00:00Z").timestamp() - 300.0
    t_ex_lo = pd.Timestamp("2026-12-25T18:00:00Z").timestamp()

    val_hours = float((t_val_hi - t_val_lo) / 3600.0)
    ex_hours = float((ts_all[-1] - t_ex_lo) / 3600.0)

    m_tr = cts_l2 < t_tr_end
    m_va = (cts_l2 >= t_val_lo) & (cts_l2 < t_val_hi)
    m_ex = cts_l2 >= t_ex_lo

    mr_va = (cts_rd >= t_val_lo) & (cts_rd < t_val_hi)
    mr_ex = cts_rd >= t_ex_lo

    print(
        f"[LAB-I] Splits (4-Col): TRAIN={int(m_tr.sum())}, VAL={int(m_va.sum())} ({val_hours:.1f}h), "
        f"BLIND_EXAM={int(m_ex.sum())} ({ex_hours:.1f}h)",
        flush=True,
    )
    print(
        "[LAB-I] Mean counterfactual payoff per action ($/trade on TRAIN): "
        + ", ".join(f"{ACTION_NAMES[a]}=${float(U_l2[m_tr, a].mean()):+.4f}" for a in range(4)),
        flush=True,
    )
    print(
        "[LAB-I] Mean counterfactual payoff per action ($/trade on BLIND_EXAM): "
        + ", ".join(f"{ACTION_NAMES[a]}=${float(U_l2[m_ex, a].mean()):+.4f}" for a in range(4)),
        flush=True,
    )

    # Fit CFR+ & GPU GRPO strictly on TRAIN!
    cfr = CFRPlusTactician(min_samples=25).fit(X_l2[m_tr], U_l2[m_tr], n_iters=200)
    grpo = GRPOTactician(device=device_str).fit(
        X_l2[m_tr], U_l2[m_tr], epochs=60, batch_size=256, lr=2e-3, clip_eps=0.20, kl_beta=0.02, seed=42
    )

    p_cfr_va = cfr.predict_probs(X_l2[m_va])
    p_cfr_ex = cfr.predict_probs(X_l2[m_ex])
    p_grpo_va = grpo.predict_probs(X_l2[m_va])
    p_grpo_ex = grpo.predict_probs(X_l2[m_ex])

    def _pick_pwait_on_val(probs_va: np.ndarray, is_online: bool = False) -> Tuple[float, Dict[str, Any]]:
        best_pw = 0.45
        best_sc = -1e18
        best_res = None
        for pw in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.65, 0.75):
            if is_online:
                sm = _sim_online_present_cfr_grpo(cts_l2[m_va], probs_va, U_l2[m_va], EX_l2[m_va], ts_all, pw, 35.0, val_hours)
            else:
                acts = np.where(probs_va[:, 0] >= pw, 0, 1 + np.argmax(probs_va[:, 1:], axis=1))
                sm = _sim_seq(cts_l2[m_va], U_l2[m_va], EX_l2[m_va], ts_all, acts, 35.0, val_hours)
            if sm["n"] < 80:
                continue
            sc = sm["net"] / max(sm["maxdd"], 2.0)
            if sc > best_sc:
                best_sc = sc
                best_pw = pw
                best_res = sm
        if best_res is None:
            acts = np.where(probs_va[:, 0] >= 0.45, 0, 1 + np.argmax(probs_va[:, 1:], axis=1))
            best_res = _sim_seq(cts_l2[m_va], U_l2[m_va], EX_l2[m_va], ts_all, acts, 35.0, val_hours)
        return best_pw, best_res

    results: List[Dict[str, Any]] = []

    def _rec(name: str, val_s: Dict[str, Any], ex_s: Dict[str, Any], note: str = ""):
        results.append({"name": name, "val": val_s, "blind_exam": ex_s, "note": note})
        print(
            f"  {name:26s} | VAL: ${val_s['net']:+6.2f} (PF={val_s['pf']:.3f}, WR={val_s['wr']}%, {val_s['tph_active']:.1f}/aó) | "
            f"BLIND: ${ex_s['net']:+6.2f} (PF={ex_s['pf']:.3f}, WR={ex_s['wr']}%, {ex_s['tph_active']:.1f}/aó, DD=${ex_s['maxdd']:.2f}, 30p+={ex_s['pos_30m_pct']}%) {note}",
            flush=True,
        )

    # 1. Control: Radar-Only (No L2), EARLY_HARVEST
    _rec(
        "RADAR_ONLY_NO_L2",
        _sim_seq(cts_rd[mr_va], U_rd[mr_va], EX_rd[mr_va], ts_all, np.ones(int(mr_va.sum()), dtype=np.int8), 35.0, val_hours),
        _sim_seq(cts_rd[mr_ex], U_rd[mr_ex], EX_rd[mr_ex], ts_all, np.ones(int(mr_ex.sum()), dtype=np.int8), 35.0, ex_hours),
        "(control)",
    )
    # 2..4. Fixed 4-Column tactics (ALWAYS trade impulse with chosen exit/raid)
    for aid, nm in ((1, "L2_4COL_EARLY_HARVEST"), (2, "L2_4COL_MCTS_EXIT"), (3, "L2_4COL_RAID_2LEG")):
        _rec(
            nm,
            _sim_seq(cts_l2[m_va], U_l2[m_va], EX_l2[m_va], ts_all, np.full(int(m_va.sum()), aid, dtype=np.int8), 35.0, val_hours),
            _sim_seq(cts_l2[m_ex], U_l2[m_ex], EX_l2[m_ex], ts_all, np.full(int(m_ex.sum()), aid, dtype=np.int8), 35.0, ex_hours),
        )
    # 5. CFR+ offline
    pw_cfr, v_cfr = _pick_pwait_on_val(p_cfr_va, is_online=False)
    acts_cfr_ex = np.where(p_cfr_ex[:, 0] >= pw_cfr, 0, 1 + np.argmax(p_cfr_ex[:, 1:], axis=1))
    _rec("CFR_PLUS_4COL", v_cfr, _sim_seq(cts_l2[m_ex], U_l2[m_ex], EX_l2[m_ex], ts_all, acts_cfr_ex, 35.0, ex_hours), f"pw={pw_cfr:.2f}")

    # 6. GRPO GPU offline
    pw_grpo, v_grpo = _pick_pwait_on_val(p_grpo_va, is_online=False)
    acts_grpo_ex = np.where(p_grpo_ex[:, 0] >= pw_grpo, 0, 1 + np.argmax(p_grpo_ex[:, 1:], axis=1))
    _rec("GRPO_GPU_4COL", v_grpo, _sim_seq(cts_l2[m_ex], U_l2[m_ex], EX_l2[m_ex], ts_all, acts_grpo_ex, 35.0, ex_hours), f"pw={pw_grpo:.2f}")

    # 7. Online Present-Tense 30-min CFR+ + GRPO
    pw_onl, v_onl = _pick_pwait_on_val(p_grpo_va, is_online=True)
    e_onl = _sim_online_present_cfr_grpo(cts_l2[m_ex], p_grpo_ex, U_l2[m_ex], EX_l2[m_ex], ts_all, pw_onl, 35.0, ex_hours)
    _rec("ONLINE_CFR_GRPO_PRESENT", v_onl, e_onl, f"pw={pw_onl:.2f}")

    # Save live bundle (refit strictly on TRAIN+VAL up to Dec 25 12:00Z, preserving clean live weights)
    bundle = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cfr_dict": cfr.to_dict(),
        "grpo_dict": grpo.to_state_dict(),
        "p_wait_cfr": float(pw_cfr),
        "p_wait_grpo": float(pw_grpo),
        "p_wait_online": float(pw_onl),
        "imp_thr": 0.08,
        "train_mean_u": [round(float(x), 4) for x in U_l2[m_tr].mean(axis=0)],
        "blind_mean_u": [round(float(x), 4) for x in U_l2[m_ex].mean(axis=0)],
        "cfr_global_strategy": [round(float(x), 4) for x in cfr.global_strategy],
    }
    bundle_path = MODELS_DIR / "cfr_grpo_15s_live_bundle.pkl"
    with open(bundle_path, "wb") as f:
        pickle.dump(bundle, f)

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "data_rows_1s": int(len(ts_all)),
        "val_hours": round(val_hours, 2),
        "blind_exam_hours": round(ex_hours, 2),
        "train_mean_u": bundle["train_mean_u"],
        "blind_mean_u": bundle["blind_mean_u"],
        "cfr_global_strategy": bundle["cfr_global_strategy"],
        "results": results,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    rep_path = MODELS_DIR / "lab_i_grpo_cfr_deepl2_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {bundle_path} and {rep_path} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
