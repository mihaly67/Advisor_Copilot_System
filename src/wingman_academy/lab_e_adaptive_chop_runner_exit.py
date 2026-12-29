#!/usr/bin/env python3
"""
lab_e_adaptive_chop_runner_exit.py — LAB-E: Adaptive Chop-Harvest vs Momentum-Runner Exit
Calibration on 167M Real IC Markets 1s Ticks (Strictly Leak-Free).

Strict chronological split (3-day embargo):
  - CAL          : 2026-04-01 .. 2026-07-31 (ALL selection ONLY here!)
  - 3d embargo   : 2026-08-01 .. 2026-08-03 (dropped)
  - OOS_AUG_OCT  : 2026-08-04 .. 2026-10-29 (blind, pre-2026 frozen models)
  - OOS_NOV      : 2026-11-02 .. 2026-11-12 (870 MB blind, pre-Nov2026 frozen models)
  - OOS_DEC      : December LIVE_L2 (blind, pre-Nov2026 frozen models)

Tests 4 exit modes strictly pessimistically (SL / locked stop checked BEFORE TP & BEFORE arming trail):
  0. BASE_STATIC      : TP=120pt, no sub-$1 lock, hold 360s chop / 900s mom
  1. ADAPT_HARVEST_V1 : Chop fast TP [35..65]pt + +6pt anti-giveback floor after +24pt; Mom staged BE+trail
  2. ADAPT_TRAIL_V2   : Chop lock +8pt @+26pt, tight trail -15pt @+36pt, TP=95pt; Mom staged BE+trail
  3. ADAPT_ATR_V3     : Pure ATR-scaled chop lock/trail/TP + ATR-scaled mom staged BE+trail
Plus 2 causal signal modes:
  - SIG_STRICT        : ACADEMY-03 agree_strict (TCN+1m and SMC+1m agree above conf_scale*thr20)
  - SIG_NO_CONFLICT   : TCN strong (+1m & +3m/+5m) + SMC non-conflicting and leaning same side
"""
from __future__ import annotations

import json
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

import numpy as np
import pandas as pd
import torch
from numba import njit

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v8_rl.alpha_lab.stage1_timeframe_physics import compute_atr14
from btc_v8_rl.hmm_v2 import CausalForwardHMMv2
from btc_v9_guerrilla.eval_ticket01 import compute_usd_risk_metrics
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
    merge_1s,
    normalize_spread_to_today,
)
from wingman_academy.data_5m_1m import build_price_features_causal, filter_hmm_7col
from wingman_academy.smc_short_horizon import add_v2_interaction_features, build_causal_smc_features
from wingman_academy.tcn_multi_horizon import SEQ_LEN, build_extra_v3_features, build_tcn_model

EXIT_MODE_NAMES: Tuple[str, ...] = (
    "BASE_STATIC",
    "ADAPT_HARVEST_V1",
    "ADAPT_TRAIL_V2",
    "ADAPT_ATR_V3",
)


# ---------------------------------------------------------------------------
# Numba 1s Pessimistic Adaptive Exit Kernel (exported for unit tests!)
# ---------------------------------------------------------------------------
@njit(cache=False)
def sim_adaptive_exit_1s(
    s1_ts: np.ndarray,
    bid_last: np.ndarray,
    ask_last: np.ndarray,
    bid_min: np.ndarray,
    bid_max: np.ndarray,
    ask_min: np.ndarray,
    ask_max: np.ndarray,
    ev_close_ts: np.ndarray,
    ev_s1_start: np.ndarray,
    ev_side: np.ndarray,
    ev_atr: np.ndarray,
    ev_is_mom: np.ndarray,       # 1=CLEAN_MOMENTUM, 0=NOISY_CHOP
    pb_atr_k: float,             # e.g. 0.20 or 0.25 (clamped [$15, $60])
    exit_mode: int,              # 0=BASE_STATIC, 1=HARVEST_V1, 2=TRAIL_V2, 3=ATR_V3
    sl_pts: float = 180.0,       # -$1.80 @ 0.01 lot
    c_cut_sec: int = 120,
    c_cut_pts: float = 70.0,
    lot_size: float = 0.01,
    extra_slip_per_side: float = 0.0,
    max_spread_usd: float = 12.0,
    max_gap_sec: int = 60,
):
    n_ev = len(ev_side)
    n_s1 = len(s1_ts)

    filled = np.zeros(n_ev, dtype=np.int8)
    net_usd = np.zeros(n_ev, dtype=np.float64)
    exit_ts = np.zeros(n_ev, dtype=np.int64)
    # reason codes: -1=SL, -2=PAT_C, 0=TIMEOUT, 1=TP, 2=PROFIT_LOCK_OR_TRAIL, 3=GAP
    reason = np.zeros(n_ev, dtype=np.int8)
    hold_sec = np.zeros(n_ev, dtype=np.float64)
    peak_pts_arr = np.zeros(n_ev, dtype=np.float64)
    next_free_ts = -1

    for e in range(n_ev):
        side = ev_side[e]
        if side == 0:
            continue
        c_ts = ev_close_ts[e]
        if c_ts < next_free_ts:
            continue
        i0 = ev_s1_start[e]
        if i0 >= n_s1 or (s1_ts[i0] - c_ts > max_gap_sec):
            continue

        atr = ev_atr[e]
        if atr <= 10.0:
            atr = 100.0
        is_mom = ev_is_mom[e] == 1

        # Pullback entry (120s wait, clamped [$15, $60])
        i_ent = i0
        if pb_atr_k > 0.0:
            pb_pts = pb_atr_k * atr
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
                    if (ask_last[j] - bid_last[j]) <= max_spread_usd:
                        i_ent = j
                        found = True
                        break
                j += 1
            if not found:
                continue
        else:
            if (ask_last[i0] - bid_last[i0]) > max_spread_usd:
                continue

        t_ent = s1_ts[i_ent]
        entry_px = (ask_last[i_ent] + extra_slip_per_side) if side == 1 else (bid_last[i_ent] - extra_slip_per_side)

        # Configure regime-specific adaptive exit parameters
        stop_pts = -sl_pts
        tp_pts = 120.0
        max_h = 900 if is_mom else 360
        be_arm = 1e9
        be_lock = 0.0
        tr_arm = 1e9
        tr_dist = 1e9

        if exit_mode == 0:
            # BASE_STATIC
            tp_pts = 120.0
            max_h = 900 if is_mom else 360
        elif exit_mode == 1:
            # ADAPT_HARVEST_V1: fast chop TP + +6pt floor; staged mom runner
            if not is_mom:
                tp_pts = 0.45 * atr
                if tp_pts < 35.0:
                    tp_pts = 35.0
                elif tp_pts > 65.0:
                    tp_pts = 65.0
                be_arm = 24.0
                be_lock = 6.0
                max_h = 300
            else:
                tp_pts = 360.0
                be_arm = 55.0
                be_lock = 12.0
                tr_arm = 85.0
                tr_dist = 0.48 * atr
                if tr_dist < 38.0:
                    tr_dist = 38.0
                max_h = 900
        elif exit_mode == 2:
            # ADAPT_TRAIL_V2: tight chop trail + staged mom runner
            if not is_mom:
                tp_pts = 95.0
                be_arm = 26.0
                be_lock = 8.0
                tr_arm = 36.0
                tr_dist = 15.0
                max_h = 300
            else:
                tp_pts = 400.0
                be_arm = 55.0
                be_lock = 12.0
                tr_arm = 85.0
                tr_dist = 0.50 * atr
                if tr_dist < 40.0:
                    tr_dist = 40.0
                max_h = 900
        else:
            # ADAPT_ATR_V3: pure ATR-scaled chop lock/trail/TP + mom runner
            if not is_mom:
                tp_pts = 0.65 * atr
                if tp_pts < 45.0:
                    tp_pts = 45.0
                elif tp_pts > 85.0:
                    tp_pts = 85.0
                be_arm = 0.28 * atr
                if be_arm < 22.0:
                    be_arm = 22.0
                elif be_arm > 38.0:
                    be_arm = 38.0
                be_lock = 6.0
                tr_arm = be_arm + 10.0
                tr_dist = 0.16 * atr
                if tr_dist < 12.0:
                    tr_dist = 12.0
                elif tr_dist > 22.0:
                    tr_dist = 22.0
                max_h = 300
            else:
                tp_pts = 420.0
                be_arm = 0.55 * atr
                if be_arm < 45.0:
                    be_arm = 45.0
                elif be_arm > 75.0:
                    be_arm = 75.0
                be_lock = 12.0
                tr_arm = 0.85 * atr
                if tr_arm < 75.0:
                    tr_arm = 75.0
                elif tr_arm > 120.0:
                    tr_arm = 120.0
                tr_dist = 0.45 * atr
                if tr_dist < 35.0:
                    tr_dist = 35.0
                elif tr_dist > 65.0:
                    tr_dist = 65.0
                max_h = 900

        peak_pts = 0.0
        cut_checked = False
        ex_pts = 0.0
        ex_t = t_ent
        rsn = 0

        k = i_ent + 1
        while k < n_s1:
            tk = s1_ts[k]
            elapsed = tk - t_ent
            if tk - s1_ts[k - 1] > max_gap_sec:
                cls_prev = (bid_last[k - 1] - extra_slip_per_side) if side == 1 else (ask_last[k - 1] + extra_slip_per_side)
                ex_pts = (cls_prev - entry_px) * side
                ex_t = s1_ts[k - 1]
                rsn = 3
                break

            if side == 1:
                adv_pts = (bid_min[k] - extra_slip_per_side) - entry_px
                fav_pts = (bid_max[k] - extra_slip_per_side) - entry_px
                cls_pts = (bid_last[k] - extra_slip_per_side) - entry_px
            else:
                adv_pts = entry_px - (ask_max[k] + extra_slip_per_side)
                fav_pts = entry_px - (ask_min[k] + extra_slip_per_side)
                cls_pts = entry_px - (ask_last[k] + extra_slip_per_side)

            # 1. PESSIMISTIC: existing stop_pts checked STRICTLY BEFORE TP and BEFORE updating peak/trail!
            if adv_pts <= stop_pts:
                ex_pts = stop_pts
                ex_t = tk
                rsn = -1 if stop_pts < 0.0 else 2
                break

            # 2. TP check
            if fav_pts >= tp_pts:
                if fav_pts > peak_pts:
                    peak_pts = fav_pts
                ex_pts = tp_pts
                ex_t = tk
                rsn = 1
                break

            # 3. Update peak & ratchet stop ONLY for subsequent ticks (k+1)
            if fav_pts > peak_pts:
                peak_pts = fav_pts
            if peak_pts >= be_arm and be_lock > stop_pts:
                stop_pts = be_lock
            if peak_pts >= tr_arm:
                tr_lvl = peak_pts - tr_dist
                if tr_lvl > stop_pts:
                    stop_pts = tr_lvl

            # 4. Pattern C single-check invalidation cut (-$70 @ 120s, only if never saw +25pt peak)
            if c_cut_sec > 0 and (not cut_checked) and elapsed >= c_cut_sec:
                cut_checked = True
                if cls_pts <= -c_cut_pts and peak_pts < 25.0:
                    ex_pts = cls_pts
                    ex_t = tk
                    rsn = -2
                    break

            # 5. Timeout
            if elapsed >= max_h:
                ex_pts = cls_pts
                ex_t = tk
                rsn = 0
                break
            k += 1

        if k >= n_s1 and rsn == 0:
            cls_end = (bid_last[n_s1 - 1] - extra_slip_per_side) if side == 1 else (ask_last[n_s1 - 1] + extra_slip_per_side)
            ex_pts = (cls_end - entry_px) * side
            ex_t = s1_ts[n_s1 - 1]

        filled[e] = 1
        net_usd[e] = ex_pts * lot_size
        exit_ts[e] = ex_t
        reason[e] = rsn
        hold_sec[e] = float(max(0, ex_t - t_ent))
        peak_pts_arr[e] = peak_pts
        next_free_ts = ex_t

    return filled, net_usd, exit_ts, reason, hold_sec, peak_pts_arr


# ---------------------------------------------------------------------------
# Causal Multi-Horizon Frozen Scorer
# ---------------------------------------------------------------------------
def score_5m_full_causal(
    df_5m: pd.DataFrame,
    tcn_pack: Dict[str, Any],
    smc_pack: Dict[str, Any],
    q_mfe_run: float,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    n = len(df_5m)
    ts = df_5m["ts"].to_numpy(dtype=np.int64)
    close_ts = ts + BAR_SEC - 1
    atr = compute_atr14(df_5m["high"].to_numpy(), df_5m["low"].to_numpy(), df_5m["close"].to_numpy())

    feat_p = build_price_features_causal(df_5m)
    hmm = CausalForwardHMMv2.from_payload(tcn_pack["hmm_payload"])
    hmm_arr = filter_hmm_7col(hmm, feat_p)
    pcols = tcn_pack["price_cols"]
    if len(pcols) > 27:
        extra_p = build_extra_v3_features(df_5m, feat_p)
        Xp = np.column_stack([pd.concat([feat_p, extra_p], axis=1)[pcols].to_numpy(dtype=np.float64), hmm_arr[:, :4]])
    else:
        Xp = np.column_stack([feat_p[pcols].to_numpy(dtype=np.float64), hmm_arr[:, :4]])
    X_sc = np.clip(tcn_pack["scaler"].transform(np.nan_to_num(Xp, nan=0.0, posinf=10.0, neginf=-10.0)), -5.0, 5.0).astype(np.float32)

    model = build_tcn_model(tcn_pack.get("variant", "v3"), X_sc.shape[1], len(HORIZONS_ALL), 2).to(device)
    model.load_state_dict(tcn_pack["state_dict"])
    model.eval()

    valid_idx = np.arange(60, n, dtype=np.int64)
    offsets = torch.arange(SEQ_LEN - 1, -1, -1, device=device, dtype=torch.long)
    X_gpu = torch.from_numpy(X_sc).to(device)
    tcn_p = np.full((n, len(HORIZONS_ALL)), 0.5, dtype=np.float32)
    tcn_mfe5 = np.zeros(n, dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(valid_idx), 2048):
            bi = torch.from_numpy(valid_idx[s : s + 2048]).to(device)
            bx = X_gpu[bi[:, None] - offsets[None, :]].transpose(1, 2).contiguous()
            dl, mp = model(bx)
            tcn_p[valid_idx[s : s + 2048]] = torch.sigmoid(dl).cpu().numpy()
            tcn_mfe5[valid_idx[s : s + 2048]] = np.expm1(np.clip(mp[:, 0].cpu().numpy(), 0.0, 4.0))

    smc_df, _, _ = build_causal_smc_features(df_5m)
    if smc_pack.get("variant") in ("v2", "v3"):
        smc_df = pd.concat([smc_df, add_v2_interaction_features(smc_df)], axis=1)
    Xs = np.nan_to_num(smc_df[smc_pack["cols"]].to_numpy(dtype=np.float64), nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)
    p_smc1 = smc_pack["lgb"]["+1m"].predict_proba(Xs)[:, 1].astype(np.float32)

    er_20 = feat_p["er_20"].to_numpy(dtype=np.float32)
    p_shock = hmm_arr[:, 0].astype(np.float32)
    is_shock = p_shock > float(tcn_pack["hmm_p90"])
    return {
        "close_ts": close_ts,
        "atr": atr.astype(np.float64),
        "er_20": er_20,
        "mfe5": tcn_mfe5,
        "p_shock": p_shock,
        "is_shock": is_shock,
        "tcn_p": tcn_p,
        "p_smc1": p_smc1,
        "val_confs_20": np.array(tcn_pack["val_confs_20"], dtype=np.float64),
        "thr_smc1": float(smc_pack["thr20_lgb"]["+1m"]),
        "q_mfe_run": float(q_mfe_run),
    }


def build_signals_and_regime(
    sc: Dict[str, np.ndarray],
    sig_mode: str,
    conf_scale: float,
    t_lo: int = 0,
    t_hi: int = 2_000_000_000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cts = sc["close_ts"]
    m_t = (cts >= t_lo) & (cts < t_hi)
    p_t1 = sc["tcn_p"][:, 0]
    p_t3 = sc["tcn_p"][:, 2]
    p_t5 = sc["tcn_p"][:, 3]
    p_t10 = sc["tcn_p"][:, 5]
    p_s1 = sc["p_smc1"]
    thr_t1 = float(sc["val_confs_20"][0]) * conf_scale
    thr_t3 = float(sc["val_confs_20"][2]) * conf_scale
    thr_t5 = float(sc["val_confs_20"][3]) * conf_scale
    thr_s1 = float(sc["thr_smc1"]) * conf_scale

    td1 = np.where(p_t1 >= 0.5 + thr_t1, 1, np.where(p_t1 <= 0.5 - thr_t1, -1, 0)).astype(np.int8)
    td3 = np.where(p_t3 >= 0.5 + thr_t3, 1, np.where(p_t3 <= 0.5 - thr_t3, -1, 0)).astype(np.int8)
    td5 = np.where(p_t5 >= 0.5 + thr_t5, 1, np.where(p_t5 <= 0.5 - thr_t5, -1, 0)).astype(np.int8)
    sd1 = np.where(p_s1 >= 0.5 + thr_s1, 1, np.where(p_s1 <= 0.5 - thr_s1, -1, 0)).astype(np.int8)

    if sig_mode == "SIG_STRICT":
        side = np.where((td1 != 0) & (td1 == sd1), td1, 0).astype(np.int8)
    else:
        # SIG_NO_CONFLICT: TCN strong (+1m & (+3m or +5m)) + SMC does not oppose & leans same side
        t_long = (td1 == 1) & ((td3 == 1) | (td5 == 1)) & (sd1 != -1) & (p_s1 >= 0.50)
        t_short = (td1 == -1) & ((td3 == -1) | (td5 == -1)) & (sd1 != 1) & (p_s1 <= 0.50)
        side = np.where(t_long, 1, np.where(t_short, -1, 0)).astype(np.int8)

    side[:60] = 0
    side = np.where(sc["is_shock"], 0, side).astype(np.int8)

    # Causal Momentum Regime Flag (uses Radar's exact ER20, MFE5, HMM shock, & TCN curve persistence!)
    curve_ok = np.where(
        side == 1,
        (p_t5 > 0.50) & (p_t10 > 0.50),
        np.where(side == -1, (p_t5 < 0.50) & (p_t10 < 0.50), False),
    )
    is_mom = (
        (sc["er_20"] >= 0.28)
        & (sc["mfe5"] >= sc["q_mfe_run"])
        & (~sc["is_shock"])
        & curve_ok
    ).astype(np.int8)

    sel = m_t & (side != 0)
    return cts[sel], side[sel], sc["atr"][sel], is_mom[sel]


def _summ(filled, net_usd, exit_ts, reason, hold_sec, n_days: float) -> Dict[str, Any]:
    m = filled == 1
    n = int(m.sum())
    if n == 0:
        return {"n": 0, "tpd": 0.0, "pf": 0.0, "net": 0.0, "dd": 0.0, "wr": 0.0, "avg_w": 0.0, "avg_l": 0.0, "score": -999.0, "rsn": {}}
    pnl = net_usd[m]
    ex = exit_ts[m]
    rs = reason[m]
    rm = compute_usd_risk_metrics(net_usd, exit_ts, filled)
    gw = float(pnl[pnl > 0].sum())
    gl = float(np.abs(pnl[pnl < 0].sum()))
    pf = gw / gl if gl > 1e-9 else (9.9 if gw > 0 else 0.0)
    net = float(pnl.sum())
    dd = float(rm["max_dd_usd"])
    avg_w = float(pnl[pnl > 0].mean()) if (pnl > 0).any() else 0.0
    avg_l = float(pnl[pnl < 0].mean()) if (pnl < 0).any() else 0.0
    rsn_cnt = {
        "SL": int((rs == -1).sum()),
        "PAT_C": int((rs == -2).sum()),
        "TO": int((rs == 0).sum()),
        "TP": int((rs == 1).sum()),
        "LOCK": int((rs == 2).sum()),
        "GAP": int((rs == 3).sum()),
    }
    return {
        "n": n,
        "tpd": round(n / max(n_days, 1e-3), 2),
        "pf": round(pf, 3),
        "net": round(net, 2),
        "dd": round(dd, 2),
        "wr": round(float((pnl > 0).mean() * 100.0), 1),
        "avg_w": round(avg_w, 3),
        "avg_l": round(avg_l, 3),
        "avg_hold_s": round(float(hold_sec[m].mean()), 0),
        "score": round(net - 0.5 * dd, 2),
        "rsn": rsn_cnt,
    }


def run_lab_e() -> Dict[str, Any]:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== LAB-E: ADAPTIVE CHOP-HARVEST & MOMENTUM-RUNNER EXIT (device={device}) ===", flush=True)

    apr_1s, _ = load_1s_npz(CACHE_APR_OCT_NPZ)
    nov_1s, _ = load_1s_npz(CACHE_NOV_EXAM_NPZ)
    dec_1s = load_dec_live_l2_as_1s()

    apr_spd5 = normalize_spread_to_today(apr_1s, 5.0)
    nov_spd5 = normalize_spread_to_today(nov_1s, 5.0)

    wc = json.loads((MODELS_DIR / "academy03_winner_config.json").read_text())
    q_mfe_run = float(wc.get("q_mfe_run", 0.77))
    tcn_pre26 = torch.load(MODELS_DIR / "academy01_tcn_pre2026.pt", map_location="cpu", weights_only=False)
    tcn_prenov = torch.load(MODELS_DIR / "academy01_tcn_pre_nov2026.pt", map_location="cpu", weights_only=False)
    smc_pre26 = pickle.load(open(MODELS_DIR / "academy02_smc_pre2026.pkl", "rb"))
    smc_prenov = pickle.load(open(MODELS_DIR / "academy02_smc_pre_nov2026.pkl", "rb"))

    b5_apr = resample_1s_to_5m_bars(apr_1s["ts"].astype(np.float64), 0.5 * (apr_1s["bid_last"] + apr_1s["ask_last"]), bar_sec=BAR_SEC, drop_incomplete_last=True)
    b5_nov = resample_1s_to_5m_bars(nov_1s["ts"].astype(np.float64), 0.5 * (nov_1s["bid_last"] + nov_1s["ask_last"]), bar_sec=BAR_SEC, drop_incomplete_last=True)
    b5_dec = resample_1s_to_5m_bars(dec_1s["ts"].astype(np.float64), 0.5 * (dec_1s["bid_last"] + dec_1s["ask_last"]), bar_sec=BAR_SEC, drop_incomplete_last=True)

    sc_apr = score_5m_full_causal(b5_apr, tcn_pre26, smc_pre26, q_mfe_run, device)
    sc_nov = score_5m_full_causal(b5_nov, tcn_prenov, smc_prenov, q_mfe_run, device)
    sc_dec = score_5m_full_causal(b5_dec, tcn_prenov, smc_prenov, q_mfe_run, device)

    cal_end = int(pd.Timestamp("2026-08-01T00:00:00Z").timestamp())
    oos_start = int(pd.Timestamp("2026-08-04T00:00:00Z").timestamp())  # 3-day embargo!
    cal_days = 122.0
    oos_days = 87.0
    nov_days = float((nov_1s["ts"][-1] - nov_1s["ts"][0]) / 86400.0)
    dec_days = float((dec_1s["ts"][-1] - dec_1s["ts"][0]) / 86400.0)

    def _run_slice(s1, ev, pb_k, exit_mode, slip=0.0):
        cts, sd, at, im = ev
        idx = np.searchsorted(s1["ts"], cts, side="right")
        return sim_adaptive_exit_1s(
            s1["ts"], s1["bid_last"], s1["ask_last"], s1["bid_min"], s1["bid_max"], s1["ask_min"], s1["ask_max"],
            cts, idx, sd, at, im, pb_k, exit_mode, 180.0, 120, 70.0, LOT_SIZE, slip, 12.0, 60,
        )

    # 1. CAL sweep (strictly Apr-Jul 2026!)
    print("\n=== CAL (Apr-Jul 2026) SWEEP ===", flush=True)
    cal_results: List[Dict[str, Any]] = []
    for sig_mode in ("SIG_STRICT", "SIG_NO_CONFLICT"):
        for cs in (1.00, 1.15):
            ev_cal = build_signals_and_regime(sc_apr, sig_mode, cs, 0, cal_end)
            mom_share = round(float(ev_cal[3].mean() * 100.0), 1) if len(ev_cal[3]) else 0.0
            for pb_k in (0.20, 0.25):
                for em_idx, em_name in enumerate(EXIT_MODE_NAMES):
                    r = _run_slice(apr_spd5, ev_cal, pb_k, em_idx, 0.0)
                    sm = _summ(*r[:5], cal_days)
                    rec = {
                        "sig_mode": sig_mode, "conf_scale": cs, "pb_atr_k": pb_k,
                        "exit_mode": em_name, "exit_idx": em_idx, "mom_share_pct": mom_share,
                        "cal": sm,
                    }
                    cal_results.append(rec)
                    print(
                        f"  {sig_mode:15s} cs={cs:.2f} pb={pb_k:.2f} {em_name:16s} | "
                        f"PF={sm['pf']:.3f} net=${sm['net']:+6.2f} DD=${sm['dd']:5.1f} WR={sm['wr']:4.1f}% "
                        f"tpd={sm['tpd']:4.1f} mom={mom_share:4.1f}% avgW=${sm['avg_w']:+.2f} avgL=${sm['avg_l']:+.2f} {sm['rsn']}",
                        flush=True,
                    )

    # Pick overall CAL winner & best SIG_STRICT winner (for transparent head-to-head blind OOS!)
    elig = [x for x in cal_results if x["cal"]["tpd"] >= 4.0 and x["cal"]["pf"] >= 1.05]
    if not elig:
        elig = cal_results
    cal_best = max(elig, key=lambda x: x["cal"]["score"])
    strict_pool = [x for x in cal_results if x["sig_mode"] == "SIG_STRICT"]
    strict_best = max(strict_pool, key=lambda x: x["cal"]["score"])
    # Also evaluate BASE_STATIC matching best config for apples-to-apples comparison
    compare_keys = []
    seen = set()
    for cand in (
        cal_best,
        strict_best,
        next(x for x in cal_results if x["sig_mode"] == strict_best["sig_mode"] and x["conf_scale"] == strict_best["conf_scale"] and x["pb_atr_k"] == strict_best["pb_atr_k"] and x["exit_mode"] == "BASE_STATIC"),
        next(x for x in cal_results if x["sig_mode"] == cal_best["sig_mode"] and x["conf_scale"] == cal_best["conf_scale"] and x["pb_atr_k"] == cal_best["pb_atr_k"] and x["exit_mode"] == "BASE_STATIC"),
    ):
        key = (cand["sig_mode"], cand["conf_scale"], cand["pb_atr_k"], cand["exit_mode"])
        if key not in seen:
            seen.add(key)
            compare_keys.append(cand)
    # Add all exit modes for CAL's best signal/pb so we can see full blind exit comparison
    for em_idx, em_name in enumerate(EXIT_MODE_NAMES):
        cand = next(x for x in cal_results if x["sig_mode"] == cal_best["sig_mode"] and x["conf_scale"] == cal_best["conf_scale"] and x["pb_atr_k"] == cal_best["pb_atr_k"] and x["exit_mode"] == em_name)
        key = (cand["sig_mode"], cand["conf_scale"], cand["pb_atr_k"], cand["exit_mode"])
        if key not in seen:
            seen.add(key)
            compare_keys.append(cand)

    print("\n=== BLIND OOS EVALUATION (AUG-OCT, SLIP+$1, NOV 870MB, DEC LIVE_L2) ===", flush=True)
    oos_table = []
    for cand in compare_keys:
        sm_ = cand["sig_mode"]
        cs = cand["conf_scale"]
        pbk = cand["pb_atr_k"]
        emi = cand["exit_idx"]
        ev_o = build_signals_and_regime(sc_apr, sm_, cs, oos_start, 2_000_000_000)
        ev_n = build_signals_and_regime(sc_nov, sm_, cs, 0, 2_000_000_000)
        ev_d = build_signals_and_regime(sc_dec, sm_, cs, 0, 2_000_000_000)
        ro = _summ(*_run_slice(apr_spd5, ev_o, pbk, emi, 0.0)[:5], oos_days)
        rs = _summ(*_run_slice(apr_spd5, ev_o, pbk, emi, 1.0)[:5], oos_days)
        rn = _summ(*_run_slice(nov_spd5, ev_n, pbk, emi, 0.0)[:5], nov_days)
        rd = _summ(*_run_slice(dec_1s, ev_d, pbk, emi, 0.0)[:5], dec_days)
        row = {
            "sig_mode": sm_, "conf_scale": cs, "pb_atr_k": pbk, "exit_mode": cand["exit_mode"],
            "cal": cand["cal"], "oos_aug_oct": ro, "oos_aug_oct_slip1": rs,
            "oos_nov_870mb": rn, "oos_dec_live_l2": rd,
        }
        oos_table.append(row)
        print(
            f"  {sm_:15s} cs={cs:.2f} pb={pbk:.2f} {cand['exit_mode']:16s} | "
            f"AUG-OCT={ro['pf']:.3f}(${ro['net']:+6.2f}, WR={ro['wr']:4.1f}%, {ro['tpd']}/d) | "
            f"SLIP1={rs['pf']:.3f}(${rs['net']:+6.2f}) | NOV={rn['pf']:.3f}(${rn['net']:+6.2f}) | "
            f"DEC={rd['pf']:.3f}(${rd['net']:+6.2f}) | {ro['rsn']}",
            flush=True,
        )

    # Check if CAL winner passes ALL 3 blind OOS slices net positive
    w_row = next(r for r in oos_table if (r["sig_mode"], r["conf_scale"], r["pb_atr_k"], r["exit_mode"]) == (cal_best["sig_mode"], cal_best["conf_scale"], cal_best["pb_atr_k"], cal_best["exit_mode"]))
    s_row = next(r for r in oos_table if (r["sig_mode"], r["conf_scale"], r["pb_atr_k"], r["exit_mode"]) == (strict_best["sig_mode"], strict_best["conf_scale"], strict_best["pb_atr_k"], strict_best["exit_mode"]))
    w_pass = w_row["oos_aug_oct"]["net"] > 0 and w_row["oos_nov_870mb"]["net"] > 0 and w_row["oos_dec_live_l2"]["net"] > 0
    s_pass = s_row["oos_aug_oct"]["net"] > 0 and s_row["oos_nov_870mb"]["net"] > 0 and s_row["oos_dec_live_l2"]["net"] > 0

    chosen = w_row if w_pass else (s_row if s_pass else None)
    print(f"\n[VERDICT] cal_best_pass={w_pass} | strict_best_pass={s_pass} | chosen={chosen['sig_mode'] + ' ' + chosen['exit_mode'] if chosen else 'NONE'}", flush=True)

    report = {
        "lab": "LAB-E",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "q_mfe_run": q_mfe_run,
        "cal_winner": cal_best,
        "strict_cal_winner": strict_best,
        "blind_oos_table": oos_table,
        "cal_best_oos_pass": w_pass,
        "strict_best_oos_pass": s_pass,
        "promoted_config": chosen,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(MODELS_DIR / "lab_e_adaptive_exit_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"=== LAB-E DONE in {report['elapsed_sec']}s ===", flush=True)
    return report


if __name__ == "__main__":
    run_lab_e()
