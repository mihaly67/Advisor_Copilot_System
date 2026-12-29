#!/usr/bin/env python3
"""
lab_g_pilot_radar_clone_1m.py — LAB-G: Translating the Pilot's Rolling 1-Minute Radar Tactic
into a Strict Leak-Free LightGBM Decision Tree ("Pilóta-Klón / Radar-Taktikus Fa") on 167M Real Ticks.

What changed vs demo_exam (LAB-E):
  1. Clock:  Rolling 1-MINUTE Radar updates (5 exact phase-shifted 5m streams matching
             academy_radar_panel._build_rolling_5m_from_m1) instead of checking once every 5m.
  2. Signal: All 6 TCN horizons (+1..+10m) + 4 SMC horizons (+1..+5m) + HMM v2.1 + 1m compass.
  3. Exec:   Immediate 0.01 scout (or scout + 1 pullback LIMIT rung) + quick emotionless
             profit-harvesting (micro-stall trail in chop, wider runner in momentum).

Strict zero-leakage chronological splits:
  - CAL_TRAIN     : 2026-04-01 .. 2026-06-30 (15m label purge at end) -> fits LGBM_PILOT_TREE
  - Embargo 1     : 2026-07-01 .. 2026-07-03 (dropped)
  - CAL_VAL_JUL   : 2026-07-04 .. 2026-07-31 (28d) -> selects ONLY probability cutoff p_cut
  - Embargo 2     : 2026-08-01 .. 2026-08-03 (dropped)
  - OOS_AUG_OCT   : 2026-08-04 .. 2026-10-29 (87d, blind, pre2026 frozen models)
  - OOS_AUG_OCT_S1: +$1.00/side slippage stress (blind)
  - OOS_NOV       : November 870 MB (blind, pre_nov2026 frozen models)
  - OOS_DEC       : December LIVE_L2 (blind, pre_nov2026 frozen models)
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
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from numba import njit

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v8_rl.alpha_lab.stage1_timeframe_physics import compute_atr14
from btc_v8_rl.hmm_v2 import CausalForwardHMMv2
from btc_v9_guerrilla.features import resample_1s_to_5m_bars
from wingman_academy import (
    BAR_SEC,
    CACHE_APR_OCT_NPZ,
    CACHE_NOV_EXAM_NPZ,
    HORIZONS_ALL,
    LOT_SIZE,
    MODELS_DIR,
)
from wingman_academy.academy_final_exam_ticks import (
    load_1s_npz,
    load_dec_live_l2_as_1s,
    normalize_spread_to_today,
)
from wingman_academy.data_5m_1m import build_price_features_causal, filter_hmm_7col
from wingman_academy.smc_short_horizon import add_v2_interaction_features, build_causal_smc_features
from wingman_academy.tcn_multi_horizon import SEQ_LEN, build_extra_v3_features, build_tcn_model

SMC_HKS = ("+1m", "+2m", "+3m", "+5m")

SYM_FEATURE_NAMES: Tuple[str, ...] = (
    # TCN signed edges (+1,+2,+3,+5,+7,+10m)
    "tcn_e1", "tcn_e2", "tcn_e3", "tcn_e5", "tcn_e7", "tcn_e10",
    "tcn_mean_e", "tcn_curve_slope", "tcn_same_cnt",
    # SMC signed edges (+1,+2,+3,+5m)
    "smc_e1", "smc_e2", "smc_e3", "smc_e5",
    "smc_mean_e", "smc_same_cnt", "agree_tot_cnt",
    # Causal 1m fast compass (signed)
    "ret_1m_atr_s", "ret_2m_atr_s", "ret_3m_atr_s",
    "ema3_8_1m_atr_s", "ema8_20_1m_atr_s", "close_pos_1m_s",
    # Zone asymmetry (support closer vs opposing wall closer)
    "zone_asym_atr",
    # Regime / volatility (unsigned)
    "er_20", "mfe5", "mfe10", "p_shock", "hmm_ent", "hmm_dq", "atr_5m",
    "er_m1_10", "range_1m_atr",
)


def build_phase_shifted_5m_bars(ts_1s: np.ndarray, mid_1s: np.ndarray, offset_sec: int) -> pd.DataFrame:
    """Build causal 5m bars shifted by offset_sec (0, 60, 120, 180, 240) so closes land on every 1m."""
    ts_sh = ts_1s.astype(np.float64) - float(offset_sec)
    df = resample_1s_to_5m_bars(ts_sh, mid_1s, bar_sec=BAR_SEC, drop_incomplete_last=True)
    if not df.empty:
        df = df.copy()
        df["ts"] = df["ts"].astype(np.int64) + int(offset_sec)
        df["dt"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    return df


def compute_m1_compass_features(df_m1: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal 1-minute fast reaction compass features aligned to m1 close_ts = ts + 59."""
    c = df_m1["close"].to_numpy(dtype=np.float64)
    h = df_m1["high"].to_numpy(dtype=np.float64)
    l = df_m1["low"].to_numpy(dtype=np.float64)
    atr_m1 = np.maximum(compute_atr14(h, l, c), 5.0)
    s_c = pd.Series(c)
    e3 = s_c.ewm(span=3, adjust=False).mean().to_numpy(dtype=np.float64)
    e8 = s_c.ewm(span=8, adjust=False).mean().to_numpy(dtype=np.float64)
    e20 = s_c.ewm(span=20, adjust=False).mean().to_numpy(dtype=np.float64)
    ret1 = np.zeros_like(c)
    ret2 = np.zeros_like(c)
    ret3 = np.zeros_like(c)
    ret1[1:] = (c[1:] - c[:-1]) / atr_m1[1:]
    ret2[2:] = (c[2:] - c[:-2]) / atr_m1[2:]
    ret3[3:] = (c[3:] - c[:-3]) / atr_m1[3:]
    # 10-bar efficiency ratio
    abs_diff = np.abs(np.diff(c, prepend=c[0]))
    path10 = pd.Series(abs_diff).rolling(10, min_periods=1).sum().to_numpy(dtype=np.float64)
    net10 = np.zeros_like(c)
    net10[10:] = np.abs(c[10:] - c[:-10])
    er10 = np.clip(net10 / np.maximum(path10, 1e-6), 0.0, 1.0)
    rng = np.maximum(h - l, 1e-6)
    close_pos = np.clip((c - l) / rng, 0.0, 1.0) * 2.0 - 1.0  # [-1, +1]
    return pd.DataFrame({
        "close_ts": df_m1["ts"].to_numpy(dtype=np.int64) + 59,
        "ret_1m_atr": ret1.astype(np.float32),
        "ret_2m_atr": ret2.astype(np.float32),
        "ret_3m_atr": ret3.astype(np.float32),
        "ema3_8_1m_atr": ((e3 - e8) / atr_m1).astype(np.float32),
        "ema8_20_1m_atr": ((e8 - e20) / atr_m1).astype(np.float32),
        "er_m1_10": er10.astype(np.float32),
        "range_1m_atr": (rng / atr_m1).astype(np.float32),
        "close_pos_1m": close_pos.astype(np.float32),
    })


def _score_one_5m_phase(df_5m: pd.DataFrame, tcn_pack, smc_pack, model, device: torch.device) -> Dict[str, np.ndarray]:
    n = len(df_5m)
    close_ts = df_5m["ts"].to_numpy(dtype=np.int64) + BAR_SEC - 1
    c_px = df_5m["close"].to_numpy(dtype=np.float64)
    atr = compute_atr14(df_5m["high"].to_numpy(), df_5m["low"].to_numpy(), c_px)
    fp = build_price_features_causal(df_5m)
    hmm = CausalForwardHMMv2.from_payload(tcn_pack["hmm_payload"])
    hm = filter_hmm_7col(hmm, fp)
    pcols = tcn_pack["price_cols"]
    if len(pcols) > 27:
        ex = build_extra_v3_features(df_5m, fp)
        Xp = np.column_stack([pd.concat([fp, ex], axis=1)[pcols].to_numpy(dtype=np.float64), hm[:, :4]])
    else:
        Xp = np.column_stack([fp[pcols].to_numpy(dtype=np.float64), hm[:, :4]])
    X_sc = np.clip(tcn_pack["scaler"].transform(np.nan_to_num(Xp, nan=0.0, posinf=10.0, neginf=-10.0)), -5.0, 5.0).astype(np.float32)

    valid_idx = np.arange(60, n, dtype=np.int64)
    tcn_p6 = np.full((n, 6), 0.5, dtype=np.float32)
    mfe5 = np.zeros(n, dtype=np.float32)
    mfe10 = np.zeros(n, dtype=np.float32)
    if len(valid_idx) > 0:
        offsets = torch.arange(SEQ_LEN - 1, -1, -1, device=device, dtype=torch.long)
        X_gpu = torch.from_numpy(X_sc).to(device)
        with torch.no_grad():
            for s in range(0, len(valid_idx), 2048):
                bi_np = valid_idx[s : s + 2048]
                bi = torch.from_numpy(bi_np).to(device)
                bx = X_gpu[bi[:, None] - offsets[None, :]].transpose(1, 2).contiguous()
                dl, mp = model(bx)
                tcn_p6[bi_np] = torch.sigmoid(dl[:, :6]).cpu().numpy()
                mfe5[bi_np] = np.expm1(np.clip(mp[:, 0].cpu().numpy(), 0.0, 4.0))
                if mp.shape[1] > 1:
                    mfe10[bi_np] = np.expm1(np.clip(mp[:, 1].cpu().numpy(), 0.0, 4.0))
                else:
                    mfe10[bi_np] = mfe5[bi_np]
        del X_gpu

    sf, _, z4 = build_causal_smc_features(df_5m)
    if smc_pack.get("variant") in ("v2", "v3"):
        sf = pd.concat([sf, add_v2_interaction_features(sf)], axis=1)
    Xs = np.nan_to_num(sf[smc_pack["cols"]].to_numpy(dtype=np.float64), nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)
    smc_p4 = np.column_stack([smc_pack["lgb"][hk].predict_proba(Xs)[:, 1].astype(np.float32) for hk in SMC_HKS])

    atr_safe = np.maximum(atr, 10.0)
    bull_d = np.where((z4[:, 1] > 0) & (z4[:, 1] < c_px), np.clip((c_px - z4[:, 1]) / atr_safe, 0.0, 8.0), 8.0)
    bear_d = np.where(z4[:, 2] > c_px, np.clip((z4[:, 2] - c_px) / atr_safe, 0.0, 8.0), 8.0)

    keep = valid_idx
    return {
        "close_ts": close_ts[keep],
        "atr": atr[keep].astype(np.float32),
        "er_20": fp["er_20"].to_numpy(dtype=np.float32)[keep],
        "mfe5": mfe5[keep],
        "mfe10": mfe10[keep],
        "p_shock": hm[keep, 0].astype(np.float32),
        "hmm_ent": hm[keep, 1].astype(np.float32),
        "hmm_dq": hm[keep, 3].astype(np.float32),
        "is_shock": (hm[keep, 0] > float(tcn_pack["hmm_p90"])).astype(np.int8),
        "tcn_p6": tcn_p6[keep],
        "smc_p4": smc_p4[keep],
        "bull_dist_atr": bull_d[keep].astype(np.float32),
        "bear_dist_atr": bear_d[keep].astype(np.float32),
    }


def score_1m_rolling_radar(s1: Dict[str, np.ndarray], tcn_pack, smc_pack, q_run: float, device: torch.device) -> Dict[str, Any]:
    ts = s1["ts"].astype(np.int64)
    mid = 0.5 * (s1["bid_last"] + s1["ask_last"])
    df_m1 = resample_1s_to_5m_bars(ts.astype(np.float64), mid, bar_sec=60, drop_incomplete_last=True)
    m1_feat = compute_m1_compass_features(df_m1)

    model = build_tcn_model(tcn_pack.get("variant", "v3"), int(tcn_pack["n_inputs"]), len(HORIZONS_ALL), 2).to(device)
    model.load_state_dict(tcn_pack["state_dict"])
    model.eval()

    chunks: List[Dict[str, np.ndarray]] = []
    for off in (0, 60, 120, 180, 240):
        b5 = build_phase_shifted_5m_bars(ts, mid, off)
        if len(b5) > 65:
            chunks.append(_score_one_5m_phase(b5, tcn_pack, smc_pack, model, device))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    merged: Dict[str, np.ndarray] = {}
    for k in chunks[0].keys():
        merged[k] = np.concatenate([c[k] for c in chunks], axis=0)
    order = np.argsort(merged["close_ts"], kind="mergesort")
    for k in merged.keys():
        merged[k] = merged[k][order]

    # Exact alignment to 1m fast compass features (only rows with matching exact close_ts!)
    m1_ts = m1_feat["close_ts"].to_numpy(dtype=np.int64)
    idx_m1 = np.searchsorted(m1_ts, merged["close_ts"])
    ok = (idx_m1 < len(m1_ts)) & (m1_ts[np.minimum(idx_m1, len(m1_ts) - 1)] == merged["close_ts"])
    for k in merged.keys():
        merged[k] = merged[k][ok]
    idx_m1 = idx_m1[ok]
    for col in ("ret_1m_atr", "ret_2m_atr", "ret_3m_atr", "ema3_8_1m_atr", "ema8_20_1m_atr", "er_m1_10", "range_1m_atr", "close_pos_1m"):
        merged[col] = m1_feat[col].to_numpy(dtype=np.float32)[idx_m1]

    merged["thr_t6"] = np.array(tcn_pack["val_confs_20"][:6], dtype=np.float32)
    merged["thr_s4"] = np.array([smc_pack["thr20_lgb"][hk] for hk in SMC_HKS], dtype=np.float32)
    merged["q_run"] = float(q_run)
    return merged


def build_candidates_and_sym_features(sc: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build symmetrical signed feature matrix `X_sym` aligned to candidate direction `dir_cand` (+1/-1).
    Candidate minutes: non-shock, mean TCN and mean SMC edges share same sign (!=0), zero hard top-20 conflict.
    Returns: (cand_row_idxs, dir_cand, X_sym, rule_full_align_mask)
    """
    tcn_e = sc["tcn_p6"] - 0.5  # (N, 6)
    smc_e = sc["smc_p4"] - 0.5  # (N, 4)
    tt = sc["thr_t6"][None, :]
    ts = sc["thr_s4"][None, :]
    t_mean = np.mean(tcn_e, axis=1)
    s_mean = np.mean(smc_e, axis=1)
    t_up = (tcn_e >= tt).sum(axis=1)
    t_dn = (tcn_e <= -tt).sum(axis=1)
    s_up = (smc_e >= ts).sum(axis=1)
    s_dn = (smc_e <= -ts).sum(axis=1)

    buy_c = (sc["is_shock"] == 0) & (t_mean > 0.0) & (s_mean > 0.0) & (t_dn == 0) & (s_dn == 0)
    sel_c = (sc["is_shock"] == 0) & (t_mean < 0.0) & (s_mean < 0.0) & (t_up == 0) & (s_up == 0)
    cand_dir_all = np.where(buy_c, 1, np.where(sel_c, -1, 0)).astype(np.int8)
    idx = np.nonzero(cand_dir_all != 0)[0]
    d = cand_dir_all[idx].astype(np.float32)

    te_s = tcn_e[idx] * d[:, None]
    se_s = smc_e[idx] * d[:, None]
    t_same = np.where(d > 0, t_up[idx], t_dn[idx]).astype(np.float32)
    s_same = np.where(d > 0, s_up[idx], s_dn[idx]).astype(np.float32)
    opp_cnt = np.where(d > 0, t_dn[idx] + s_dn[idx], t_up[idx] + s_up[idx]).astype(np.float32)
    zone_asym = np.where(d > 0, sc["bear_dist_atr"][idx] - sc["bull_dist_atr"][idx], sc["bull_dist_atr"][idx] - sc["bear_dist_atr"][idx]).astype(np.float32)

    ret1_s = sc["ret_1m_atr"][idx] * d
    X_sym = np.column_stack([
        te_s[:, 0], te_s[:, 1], te_s[:, 2], te_s[:, 3], te_s[:, 4], te_s[:, 5],
        np.mean(te_s, axis=1),
        (te_s[:, 5] - te_s[:, 0]),
        t_same,
        se_s[:, 0], se_s[:, 1], se_s[:, 2], se_s[:, 3],
        np.mean(se_s, axis=1),
        s_same,
        t_same + s_same,
        ret1_s,
        sc["ret_2m_atr"][idx] * d,
        sc["ret_3m_atr"][idx] * d,
        sc["ema3_8_1m_atr"][idx] * d,
        sc["ema8_20_1m_atr"][idx] * d,
        sc["close_pos_1m"][idx] * d,
        zone_asym,
        sc["er_20"][idx],
        sc["mfe5"][idx],
        sc["mfe10"][idx],
        sc["p_shock"][idx],
        sc["hmm_ent"][idx],
        sc["hmm_dq"][idx],
        sc["atr"][idx],
        sc["er_m1_10"][idx],
        sc["range_1m_atr"][idx],
    ]).astype(np.float32)

    rule_mask = (t_same >= 3.0) & (s_same >= 2.0) & (opp_cnt == 0.0) & (ret1_s >= -0.35)
    return idx, cand_dir_all[idx], X_sym, rule_mask


# ---------------------------------------------------------------------------
# Numba 1s Pessimistic Pilot Execution Kernels
# ---------------------------------------------------------------------------
@njit(cache=False)
def _eval_one_pilot_trade_1s(
    s1_ts: np.ndarray,
    bid_last: np.ndarray,
    ask_last: np.ndarray,
    bid_min: np.ndarray,
    bid_max: np.ndarray,
    ask_min: np.ndarray,
    ask_max: np.ndarray,
    i0: int,
    side: int,
    atr: float,
    is_mom: int,
    exec_style: int,  # 0=INSTANT_1U_GUERRILLA, 1=PILOT_SCOUT_PLUS_1LIMIT, 2=PB_025_1M_CLOCK
    lot_size: float = LOT_SIZE,
    extra_slip_per_side: float = 0.0,
    max_spread_usd: float = 10.0,
    max_gap_sec: int = 60,
) -> Tuple[int, float, int, int]:
    """
    Returns (filled, net_usd, exit_ts, legs_filled).
    Strictly pessimistic: SL checked before LIMIT fill, TP, and trail arming.
    """
    n_s1 = len(s1_ts)
    if i0 >= n_s1:
        return 0, 0.0, -1, 0
    if (ask_last[i0] - bid_last[i0]) > max_spread_usd:
        return 0, 0.0, -1, 0

    atr_eff = atr if atr >= 20.0 else 90.0
    i_ent = i0

    if exec_style == 2:
        # 0.25xATR pullback entry within 120s
        pb_pts = 0.25 * atr_eff
        if pb_pts < 15.0:
            pb_pts = 15.0
        elif pb_pts > 60.0:
            pb_pts = 60.0
        m0 = 0.5 * (bid_last[i0] + ask_last[i0])
        dl = s1_ts[i0] + 120
        found = False
        j = i0 + 1
        while j < n_s1 and s1_ts[j] <= dl:
            if s1_ts[j] - s1_ts[j - 1] > max_gap_sec:
                break
            if (0.5 * (bid_last[j] + ask_last[j]) - m0) * side <= -pb_pts:
                if (ask_last[j] - bid_last[j]) <= 12.0:
                    i_ent = j
                    found = True
                    break
            j += 1
        if not found:
            return 0, 0.0, -1, 0

    t_ent = s1_ts[i_ent]
    ent1 = (ask_last[i_ent] + extra_slip_per_side) if side == 1 else (bid_last[i_ent] - extra_slip_per_side)

    if exec_style == 0:
        # INSTANT_1U_GUERRILLA: 1 x 0.01 immediate, quick stall-harvest trail
        if is_mom == 1:
            tp_pts, sl_pts, c_sec, c_pts, tr_arm, tr_dist, max_h = 140.0, 150.0, 120, 70.0, 45.0, 22.0, 600
        else:
            tp_pts, sl_pts, c_sec, c_pts, tr_arm, tr_dist, max_h = 45.0, 135.0, 90, 65.0, 26.0, 13.0, 240
        peak_pts = 0.0
        stop_pts = -sl_pts
        c_done = False
        j = i_ent + 1
        while j < n_s1:
            if s1_ts[j] - s1_ts[j - 1] > max_gap_sec:
                px_c = bid_last[j - 1] if side == 1 else ask_last[j - 1]
                return 1, ((px_c - ent1) * side - extra_slip_per_side) * lot_size, s1_ts[j - 1], 1
            dt = s1_ts[j] - t_ent
            if side == 1:
                adv_pts = bid_min[j] - ent1
                fav_pts = bid_max[j] - ent1
                cur_pts = bid_last[j] - ent1
            else:
                adv_pts = ent1 - ask_max[j]
                fav_pts = ent1 - ask_min[j]
                cur_pts = ent1 - ask_last[j]

            # 1) Pessimistic SL / locked trail BEFORE TP & BEFORE arming!
            if adv_pts <= stop_pts:
                return 1, (stop_pts - extra_slip_per_side) * lot_size, s1_ts[j], 1
            # 2) Early Pattern C cut
            if (not c_done) and dt >= c_sec:
                c_done = True
                if cur_pts <= -c_pts:
                    return 1, (cur_pts - extra_slip_per_side) * lot_size, s1_ts[j], 1
            # 3) TP
            if fav_pts >= tp_pts:
                return 1, (tp_pts - extra_slip_per_side) * lot_size, s1_ts[j], 1
            # 4) Timeout
            if dt >= max_h:
                return 1, (cur_pts - extra_slip_per_side) * lot_size, s1_ts[j], 1
            # 5) Update peak & arm micro-stall trail AFTER checks
            if fav_pts > peak_pts:
                peak_pts = fav_pts
            if peak_pts >= tr_arm:
                cand_stop = peak_pts - tr_dist
                if cand_stop > stop_pts:
                    stop_pts = cand_stop
            j += 1
        return 1, 0.0, s1_ts[-1], 1

    elif exec_style == 1:
        # PILOT_SCOUT_PLUS_1LIMIT: 0.01 immediate + 0.01 pullback LIMIT (-clamp(0.30*ATR,22,48), 90s)
        d_lim = 0.30 * atr_eff
        if d_lim < 22.0:
            d_lim = 22.0
        elif d_lim > 48.0:
            d_lim = 48.0
        lim_px = (ent1 - d_lim) if side == 1 else (ent1 + d_lim)
        lim_dl = t_ent + 90
        has_l2 = False
        ent2 = 0.0
        if is_mom == 1:
            tp_usd, arm_usd, give_usd, max_h = 1.15, 0.42, 0.20, 600
        else:
            tp_usd, arm_usd, give_usd, max_h = 0.38, 0.24, 0.11, 240
        sl_usd = -1.80
        c_usd = -0.85
        stop_usd = sl_usd
        peak_usd = 0.0
        c_done = False
        j = i_ent + 1
        while j < n_s1:
            if s1_ts[j] - s1_ts[j - 1] > max_gap_sec:
                px_c = bid_last[j - 1] if side == 1 else ask_last[j - 1]
                u = ((px_c - ent1) * side - extra_slip_per_side) * lot_size
                if has_l2:
                    u += ((px_c - ent2) * side - extra_slip_per_side) * lot_size
                return 1, u, s1_ts[j - 1], 2 if has_l2 else 1
            dt = s1_ts[j] - t_ent
            if side == 1:
                adv_u = (bid_min[j] - ent1) * lot_size + ((bid_min[j] - ent2) * lot_size if has_l2 else 0.0)
                fav_u = (bid_max[j] - ent1) * lot_size + ((bid_max[j] - ent2) * lot_size if has_l2 else 0.0)
                cur_u = (bid_last[j] - ent1) * lot_size + ((bid_last[j] - ent2) * lot_size if has_l2 else 0.0)
            else:
                adv_u = (ent1 - ask_max[j]) * lot_size + ((ent2 - ask_max[j]) * lot_size if has_l2 else 0.0)
                fav_u = (ent1 - ask_min[j]) * lot_size + ((ent2 - ask_min[j]) * lot_size if has_l2 else 0.0)
                cur_u = (ent1 - ask_last[j]) * lot_size + ((ent2 - ask_last[j]) * lot_size if has_l2 else 0.0)

            n_legs = 2 if has_l2 else 1
            # 1) Pessimistic basket SL / locked trail FIRST
            if adv_u <= stop_usd:
                return 1, stop_usd - n_legs * extra_slip_per_side * lot_size, s1_ts[j], n_legs
            # 2) Early wrong-way basket cut @ 120s
            if (not c_done) and dt >= 120:
                c_done = True
                if cur_u <= c_usd:
                    return 1, cur_u - n_legs * extra_slip_per_side * lot_size, s1_ts[j], n_legs
            # 3) Basket TP harvest
            if fav_u >= tp_usd:
                return 1, tp_usd - n_legs * extra_slip_per_side * lot_size, s1_ts[j], n_legs
            # 4) Timeout
            if dt >= max_h:
                return 1, cur_u - n_legs * extra_slip_per_side * lot_size, s1_ts[j], n_legs
            # 5) Check realistic LIMIT fill (BUY_LIMIT fills on ask_min <= lim_px; SELL_LIMIT on bid_max >= lim_px)
            if (not has_l2) and s1_ts[j] <= lim_dl:
                filled_lim = (ask_min[j] <= lim_px) if side == 1 else (bid_max[j] >= lim_px)
                if filled_lim:
                    has_l2 = True
                    ent2 = lim_px
            # 6) Update peak & arm basket profit-lock trail
            if fav_u > peak_usd:
                peak_usd = fav_u
            if peak_usd >= arm_usd:
                cand_s = peak_usd - give_usd
                if cand_s > stop_usd:
                    stop_usd = cand_s
            j += 1
        return 1, 0.0, s1_ts[-1], 2 if has_l2 else 1

    else:
        # exec_style == 2: LAB-E exit on 1m clock (TP=120, SL=180, C=-70@120s, 360s/900s)
        max_h = 900 if is_mom == 1 else 360
        c_done = False
        j = i_ent + 1
        while j < n_s1:
            if s1_ts[j] - s1_ts[j - 1] > max_gap_sec:
                px_c = bid_last[j - 1] if side == 1 else ask_last[j - 1]
                return 1, ((px_c - ent1) * side - extra_slip_per_side) * lot_size, s1_ts[j - 1], 1
            dt = s1_ts[j] - t_ent
            if side == 1:
                adv_pts = bid_min[j] - ent1
                fav_pts = bid_max[j] - ent1
                cur_pts = bid_last[j] - ent1
            else:
                adv_pts = ent1 - ask_max[j]
                fav_pts = ent1 - ask_min[j]
                cur_pts = ent1 - ask_last[j]
            if adv_pts <= -180.0:
                return 1, (-180.0 - extra_slip_per_side) * lot_size, s1_ts[j], 1
            if (not c_done) and dt >= 120:
                c_done = True
                if cur_pts <= -70.0:
                    return 1, (cur_pts - extra_slip_per_side) * lot_size, s1_ts[j], 1
            if fav_pts >= 120.0:
                return 1, (120.0 - extra_slip_per_side) * lot_size, s1_ts[j], 1
            if dt >= max_h:
                return 1, (cur_pts - extra_slip_per_side) * lot_size, s1_ts[j], 1
            j += 1
        return 1, 0.0, s1_ts[-1], 1


@njit(cache=False)
def label_candidate_outcomes_1s(
    s1_ts, bid_last, ask_last, bid_min, bid_max, ask_min, ask_max,
    ev_i0, ev_side, ev_atr, ev_is_mom, exec_style, lot_size=LOT_SIZE,
):
    n = len(ev_side)
    filled = np.zeros(n, dtype=np.int8)
    net = np.zeros(n, dtype=np.float64)
    for k in range(n):
        f, u, _, _ = _eval_one_pilot_trade_1s(
            s1_ts, bid_last, ask_last, bid_min, bid_max, ask_min, ask_max,
            ev_i0[k], ev_side[k], ev_atr[k], ev_is_mom[k], exec_style, lot_size, 0.0, 10.0, 60,
        )
        filled[k] = f
        net[k] = u
    return filled, net


@njit(cache=False)
def sim_pilot_portfolio_1s(
    s1_ts, bid_last, ask_last, bid_min, bid_max, ask_min, ask_max,
    ev_close_ts, ev_i0, ev_side, ev_atr, ev_is_mom, exec_style,
    lot_size=LOT_SIZE, extra_slip_per_side=0.0, cooldown_sec=30,
):
    n = len(ev_side)
    nets = np.zeros(n, dtype=np.float64)
    filled = np.zeros(n, dtype=np.int8)
    legs_arr = np.zeros(n, dtype=np.int8)
    cnt = 0
    next_free_ts = -1
    for k in range(n):
        c_ts = ev_close_ts[k]
        if c_ts < next_free_ts:
            continue
        f, u, ex_ts, nl = _eval_one_pilot_trade_1s(
            s1_ts, bid_last, ask_last, bid_min, bid_max, ask_min, ask_max,
            ev_i0[k], ev_side[k], ev_atr[k], ev_is_mom[k], exec_style, lot_size, extra_slip_per_side, 10.0, 60,
        )
        if f == 1:
            filled[cnt] = 1
            nets[cnt] = u
            legs_arr[cnt] = nl
            cnt += 1
            next_free_ts = ex_ts + cooldown_sec
    return nets[:cnt], legs_arr[:cnt]


def _summ(nets: np.ndarray, days: float) -> Dict[str, Any]:
    if len(nets) == 0:
        return {"n": 0, "tpd": 0.0, "net": 0.0, "pf": 0.0, "wr": 0.0, "maxdd": 0.0, "avg_w": 0.0, "avg_l": 0.0}
    w = nets[nets > 0]
    l = nets[nets < 0]
    gp = float(w.sum()) if len(w) else 0.0
    gl = float(-l.sum()) if len(l) else 0.0
    eq = np.cumsum(nets)
    peak = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    maxdd = float(np.max(peak - eq)) if len(eq) else 0.0
    return {
        "n": int(len(nets)),
        "tpd": round(len(nets) / max(days, 1.0), 2),
        "net": round(float(nets.sum()), 2),
        "pf": round(gp / gl if gl > 1e-9 else 0.0, 3),
        "wr": round(100.0 * float(np.mean(nets > 0)), 1),
        "maxdd": round(maxdd, 2),
        "avg_w": round(float(w.mean()), 3) if len(w) else 0.0,
        "avg_l": round(float(l.mean()), 3) if len(l) else 0.0,
    }


def _eval_config(s1, sc, idx_c, d_c, mask, exec_style: int, days: float, slip: float = 0.0):
    sel = np.nonzero(mask)[0]
    if len(sel) == 0:
        return _summ(np.empty(0), days)
    ri = idx_c[sel]
    cts = sc["close_ts"][ri]
    i0 = np.searchsorted(s1["ts"], cts, side="right").astype(np.int64)
    sd = d_c[sel].astype(np.int8)
    atr = sc["atr"][ri].astype(np.float64)
    is_mom = ((sc["er_20"][ri] >= 0.28) & (sc["mfe5"][ri] >= sc["q_run"]) & (sc["is_shock"][ri] == 0)).astype(np.int8)
    nets, _ = sim_pilot_portfolio_1s(
        s1["ts"], s1["bid_last"], s1["ask_last"], s1["bid_min"], s1["bid_max"], s1["ask_min"], s1["ask_max"],
        cts, i0, sd, atr, is_mom, exec_style, LOT_SIZE, slip, 30,
    )
    return _summ(nets, days)


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[LAB-G] Loading cached 167M real IC Markets 1s ticks & frozen models...", flush=True)
    apr_1s, _ = load_1s_npz(CACHE_APR_OCT_NPZ)
    nov_1s, _ = load_1s_npz(CACHE_NOV_EXAM_NPZ)
    dec_1s = load_dec_live_l2_as_1s()
    apr_s5 = normalize_spread_to_today(apr_1s, 5.0)
    nov_s5 = normalize_spread_to_today(nov_1s, 5.0)

    wc = json.loads((MODELS_DIR / "academy03_winner_config.json").read_text())
    q_run = float(wc.get("q_mfe_run", 0.77))
    tcn26 = torch.load(MODELS_DIR / "academy01_tcn_pre2026.pt", map_location="cpu", weights_only=False)
    tcnN = torch.load(MODELS_DIR / "academy01_tcn_pre_nov2026.pt", map_location="cpu", weights_only=False)
    smc26 = pickle.load(open(MODELS_DIR / "academy02_smc_pre2026.pkl", "rb"))
    smcN = pickle.load(open(MODELS_DIR / "academy02_smc_pre_nov2026.pkl", "rb"))

    t_sc = time.time()
    sc_apr = score_1m_rolling_radar(apr_s5, tcn26, smc26, q_run, device)
    sc_nov = score_1m_rolling_radar(nov_s5, tcnN, smcN, q_run, device)
    sc_dec = score_1m_rolling_radar(dec_1s, tcnN, smcN, q_run, device)
    print(f"[LAB-G] Scored 1m rolling Radar: apr={len(sc_apr['close_ts'])}, nov={len(sc_nov['close_ts'])}, dec={len(sc_dec['close_ts'])} in {time.time()-t_sc:.1f}s", flush=True)

    idx_a, d_a, X_a, rule_a = build_candidates_and_sym_features(sc_apr)
    idx_n, d_n, X_n, rule_n = build_candidates_and_sym_features(sc_nov)
    idx_d, d_d, X_d, rule_d = build_candidates_and_sym_features(sc_dec)
    cts_a = sc_apr["close_ts"][idx_a]
    cts_n = sc_nov["close_ts"][idx_n]
    cts_d = sc_dec["close_ts"][idx_d]

    t_tr_end = int(pd.Timestamp("2026-07-01T00:00:00Z").timestamp()) - 900  # 15m label purge
    t_val_lo = int(pd.Timestamp("2026-07-04T00:00:00Z").timestamp())        # 3d embargo
    t_val_hi = int(pd.Timestamp("2026-08-01T00:00:00Z").timestamp())
    t_oos_lo = int(pd.Timestamp("2026-08-04T00:00:00Z").timestamp())        # 3d embargo
    nov_days = float((nov_1s["ts"][-1] - nov_1s["ts"][0]) / 86400.0)
    dec_days = float((dec_1s["ts"][-1] - dec_1s["ts"][0]) / 86400.0)

    m_tr = cts_a < t_tr_end
    m_va = (cts_a >= t_val_lo) & (cts_a < t_val_hi)
    m_oo = cts_a >= t_oos_lo
    print(f"[LAB-G] Candidates: train(Apr-Jun)={int(m_tr.sum())}, val(Jul)={int(m_va.sum())}, oos(Aug-Oct)={int(m_oo.sum())}, nov={len(idx_n)}, dec={len(idx_d)}", flush=True)

    style_names = {0: "INSTANT_1U_GUERRILLA", 1: "PILOT_SCOUT_PLUS_1LIMIT", 2: "PB_025_1M_CLOCK"}
    report: Dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "results": [],
        "feature_importances": {},
    }

    for exec_style in (0, 1, 2):
        sname = style_names[exec_style]
        # 1) Brain A: RULE_FULL_ALIGN (zero ML fitting)
        r_va = _eval_config(apr_s5, sc_apr, idx_a, d_a, m_va & rule_a, exec_style, 28.0, 0.0)
        r_oo = _eval_config(apr_s5, sc_apr, idx_a, d_a, m_oo & rule_a, exec_style, 87.0, 0.0)
        r_s1 = _eval_config(apr_s5, sc_apr, idx_a, d_a, m_oo & rule_a, exec_style, 87.0, 1.0)
        r_nv = _eval_config(nov_s5, sc_nov, idx_n, d_n, rule_n, exec_style, nov_days, 0.0)
        r_dc = _eval_config(dec_1s, sc_dec, idx_d, d_d, rule_d, exec_style, dec_days, 0.0)
        rec_r = {"brain": "RULE_FULL_ALIGN", "exec": sname, "p_cut": None, "val_jul": r_va, "oos_aug_oct": r_oo, "slip1": r_s1, "nov": r_nv, "dec": r_dc}
        report["results"].append(rec_r)
        print(
            f"  RULE_FULL_ALIGN | {sname:23s} | JUL={r_va['pf']:.3f}(${r_va['net']:+6.2f},{r_va['tpd']}/d) | "
            f"AUG-OCT={r_oo['pf']:.3f}(${r_oo['net']:+6.2f},{r_oo['tpd']}/d,WR={r_oo['wr']}%) | "
            f"SLIP1=${r_s1['net']:+6.2f} | NOV=${r_nv['net']:+5.2f} | DEC=${r_dc['net']:+5.2f}",
            flush=True,
        )

        # 2) Brain B: LGBM_PILOT_TREE (trained ONLY on Apr-Jun 1s net outcomes!)
        ri_tr = idx_a[m_tr]
        i0_tr = np.searchsorted(apr_s5["ts"], sc_apr["close_ts"][ri_tr], side="right").astype(np.int64)
        mom_tr = ((sc_apr["er_20"][ri_tr] >= 0.28) & (sc_apr["mfe5"][ri_tr] >= sc_apr["q_run"]) & (sc_apr["is_shock"][ri_tr] == 0)).astype(np.int8)
        f_tr, u_tr = label_candidate_outcomes_1s(
            apr_s5["ts"], apr_s5["bid_last"], apr_s5["ask_last"],
            apr_s5["bid_min"], apr_s5["bid_max"], apr_s5["ask_min"], apr_s5["ask_max"],
            i0_tr, d_a[m_tr].astype(np.int8), sc_apr["atr"][ri_tr].astype(np.float64), mom_tr, exec_style, LOT_SIZE,
        )
        ok_f = f_tr == 1
        X_tr_f = X_a[m_tr][ok_f]
        y_tr = (u_tr[ok_f] > 0.05).astype(np.int32)
        w_tr = np.clip(np.abs(u_tr[ok_f]), 0.05, 1.80)

        clf = lgb.LGBMClassifier(
            n_estimators=120, max_depth=4, num_leaves=12, min_child_samples=250,
            learning_rate=0.04, subsample=0.8, colsample_bytree=0.8,
            random_state=42, n_jobs=1, verbose=-1,
        )
        clf.fit(X_tr_f, y_tr, sample_weight=w_tr)
        imps = sorted(zip(SYM_FEATURE_NAMES, [int(x) for x in clf.feature_importances_]), key=lambda kv: kv[1], reverse=True)
        report["feature_importances"][sname] = imps[:10]

        p_va = clf.predict_proba(X_a[m_va])[:, 1]
        p_oo = clf.predict_proba(X_a[m_oo])[:, 1]
        p_nv = clf.predict_proba(X_n)[:, 1]
        p_dc = clf.predict_proba(X_d)[:, 1]

        # Select probability cutoff ONLY on CAL_VAL_JUL (require >= 2.0 trades/day -> >= 55 trades in July)
        best_pc = 0.50
        best_score = -1e18
        best_va = None
        for pc in np.arange(0.38, 0.72, 0.02):
            pc_f = float(round(pc, 2))
            sm = _eval_config(apr_s5, sc_apr, idx_a, d_a, m_va & (np.zeros(len(cts_a), dtype=bool) | False), exec_style, 28.0) if False else None
            va_mask = np.zeros(len(cts_a), dtype=bool)
            va_mask[m_va] = p_va >= pc_f
            sm = _eval_config(apr_s5, sc_apr, idx_a, d_a, va_mask, exec_style, 28.0, 0.0)
            if sm["n"] < 55:
                continue
            sc_v = sm["net"] / max(sm["maxdd"], 4.0)
            if sc_v > best_score:
                best_score = sc_v
                best_pc = pc_f
                best_va = sm
        if best_va is None:
            va_mask = np.zeros(len(cts_a), dtype=bool)
            va_mask[m_va] = p_va >= 0.50
            best_va = _eval_config(apr_s5, sc_apr, idx_a, d_a, va_mask, exec_style, 28.0, 0.0)
            best_pc = 0.50

        oo_mask = np.zeros(len(cts_a), dtype=bool)
        oo_mask[m_oo] = p_oo >= best_pc
        l_oo = _eval_config(apr_s5, sc_apr, idx_a, d_a, oo_mask, exec_style, 87.0, 0.0)
        l_s1 = _eval_config(apr_s5, sc_apr, idx_a, d_a, oo_mask, exec_style, 87.0, 1.0)
        l_nv = _eval_config(nov_s5, sc_nov, idx_n, d_n, p_nv >= best_pc, exec_style, nov_days, 0.0)
        l_dc = _eval_config(dec_1s, sc_dec, idx_d, d_d, p_dc >= best_pc, exec_style, dec_days, 0.0)

        rec_l = {"brain": "LGBM_PILOT_TREE", "exec": sname, "p_cut": best_pc, "val_jul": best_va, "oos_aug_oct": l_oo, "slip1": l_s1, "nov": l_nv, "dec": l_dc}
        report["results"].append(rec_l)
        print(
            f"  LGBM_PILOT_TREE | {sname:23s} | cut={best_pc:.2f} JUL={best_va['pf']:.3f}(${best_va['net']:+6.2f},{best_va['tpd']}/d) | "
            f"AUG-OCT={l_oo['pf']:.3f}(${l_oo['net']:+6.2f},{l_oo['tpd']}/d,WR={l_oo['wr']}%) | "
            f"SLIP1=${l_s1['net']:+6.2f} | NOV=${l_nv['net']:+5.2f} | DEC=${l_dc['net']:+5.2f}",
            flush=True,
        )
        print(f"    Top features ({sname}): {imps[:6]}", flush=True)

    report["elapsed_sec"] = round(time.time() - t0, 2)
    out = MODELS_DIR / "lab_g_pilot_clone_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
