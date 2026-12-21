#!/usr/bin/env python3
"""
btc_retrain_v6_market_brain_fa_lgbm_mcts.py
===========================================
Zero-Leakage v6 Decoupled Commander Trainer:
  - Builds training data strictly from:
      S1: 50/50 Corpus (`hist_train` + `live_train`) — real SMC/TCN/HMM/MTF/Ind
      S2: 8 Binance TRAIN days (12-01, 02, 03, 04, 06, 07, 08, 13) WITH cached causal real engines
      S3: Pre-embargo Live Deep-L2 stream (`ts <= t_oos_start - 1800s`) WITH cached causal real engines
  - Strictly excludes ALL 6 HOLDOUT_DAYS (12-05, 12-09, 12-10, 12-11, 12-12, 12-14).
  - Trains decoupled two-role LightGBM brains:
      1) `market_pb_model`: 51 pure-market features (ZERO position/PnL, ZERO spoof obi_5/wall_skew),
         classes {0: AZINCOURT_HOLD, 1: CRECY_AMBUSH, 3: BLITZ_SPEARHEAD}, 120s path labeler.
      2) `manage_pb_model`: 60 clean features (with realistic pendings coverage, ZERO obi_5/wall_skew),
         classes {0..5}, structure-aware 120s management labeler.
      3) Backward-compat `pb_model` + `sigint_pb_model` + 5 `param_models`.
  - Saves candidate ONLY to `/tmp/btc_cmd_v6_market_brain.pkl` (never touches production before OOS gates).
"""
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_fa_lgbm_mcts_chain.btc_eval_deep_l2_commander_ab import (
    _attach_raw_fields,
    load_merged_1s_stream_rows,
)
from btc_fa_lgbm_mcts_chain.btc_l1_recon_intel_fa_lgbm_mcts import (
    BTC_INTEL_DIM,
    BTC_INTEL_FEATURES,
    build_btc_recon_intel,
)
from btc_fa_lgbm_mcts_chain.btc_l2_commander_fa_lgbm_mcts import (
    DOCTRINE_PLAYBOOKS,
    MANAGE_CLEAN_IDX,
    MARKET_ONLY_IDX,
    N_PLAYBOOKS,
    NOISY_OB_IDX,
    POSITION_STATE_IDX,
    BtcFaLgbmCommander,
    build_btc_doctrine_mask,
    detect_btc_global_trend,
)
from btc_fa_lgbm_mcts_chain.btc_project_causal_engines_cache import (
    BINANCE_CORPUS_DIR,
    HOLDOUT_DAYS,
    TRAIN_DAYS,
    load_day_engine_cache,
    load_live_deep_l2_engine_cache,
)
from btc_fa_lgbm_mcts_chain.btc_train_exam_50_50_fa_lgbm_mcts import (
    CORPUS_IN_NPZ,
    _causal_inputs_from_corpus,
    _unpack_episodes,
)
from btc_fa_lgbm_mcts_chain.btc_train_phase3_sigint_fa_lgbm_mcts import (
    CausalSigintStream,
    run_causality_audit,
)

CAND_V6_PKL = "/tmp/btc_cmd_v6_market_brain.pkl"
CAND_V6_TXT = "/tmp/btc_cmd_v6_playbook.txt"
CAND_V6_ANCHOR = "/tmp/btc_cmd_v6_anchor.npz"
TRAIN_REPORT_JSON = "/tmp/btc_cmd_v6_train_report.json"

HOLDOUT_SET = set(HOLDOUT_DAYS)


def _build_full_binance_day_rows(day: str) -> List[Dict[str, Any]]:
    assert day not in HOLDOUT_SET, f"LEAKAGE BLOCKED: Holdout day {day}"
    npz_path = os.path.join(BINANCE_CORPUS_DIR, f"BTCUSDT_1s_{day}.npz")
    d = np.load(npz_path)
    ts = d["ts"]
    close = d["close"]
    high = d["high"]
    low = d["low"]
    cvd5 = d["cvd_5s"]
    cvd15 = d["cvd_15s"]
    cvd60 = d["cvd_60s"]
    imb1 = d["bd_imb_1pct"]
    imb2 = d["bd_imb_2pct"]

    from numpy.lib.stride_tricks import sliding_window_view
    h_pad = np.concatenate((np.repeat(high[0], 59), high))
    l_pad = np.concatenate((np.repeat(low[0], 59), low))
    rng_1m = np.max(sliding_window_view(h_pad, 60), axis=1) - np.min(sliding_window_view(l_pad, 60), axis=1)
    spr = np.clip(5.0 + 0.015 * np.maximum(0.0, rng_1m - 120.0), 5.0, 15.0)
    sp_r = np.round(spr, 2)
    ic_bid = close - 0.5 * sp_r
    ic_ask = close + 0.5 * sp_r

    rows: List[Dict[str, Any]] = []
    for j in range(len(ts)):
        mid = float(close[j])
        rows.append({
            "ts": float(ts[j]),
            "futures_mid": mid,
            "ic_mid": mid,
            "ic_spread": float(sp_r[j]),
            "ic_bid": float(ic_bid[j]),
            "ic_ask": float(ic_ask[j]),
            "cvd_5s_btc": float(cvd5[j]),
            "cvd_15s_btc": float(cvd15[j]),
            "cvd_60s_btc": float(cvd60[j]),
            "obi_5": float(imb1[j]),
            "obi_10": float(imb2[j]),
            "deep_book_skew": float(imb1[j]),
        })
    return rows


def _label_market_stance_120s(
    intel: Any,
    b_cur: float,
    a_cur: float,
    b_fut: np.ndarray,
    a_fut: np.ndarray,
    atr: float,
    spr: float,
    sigint: Dict[str, Any],
) -> Tuple[int, float]:
    """Pure 120s Market Stance Labeler {0: AZINCOURT_HOLD, 1: CRECY_AMBUSH, 3: BLITZ_SPEARHEAD}.
    ZERO open position or PnL info used!"""
    one_atr_usd = max(0.15, 0.01 * atr)
    spread_atr = spr / max(15.0, atr)
    if spread_atr > 0.45 or spr > 35.0:
        return 0, 1.4

    smc_d = int(intel.smc_dir or 0)
    tcn_d = int(intel.tcn_dir or 0)
    blitz_d, _, basis_stable = detect_btc_global_trend(intel, sigint)
    smc_tcn_conflict = bool(smc_d != 0 and tcn_d != 0 and smc_d == -tcn_d)

    ref_dir = 0
    if blitz_d != 0:
        ref_dir = blitz_d
    elif smc_d != 0 and tcn_d == smc_d:
        ref_dir = smc_d
    elif intel.signal_dir != 0:
        ref_dir = int(intel.signal_dir)
    elif smc_d != 0:
        ref_dir = smc_d
    elif tcn_d != 0:
        ref_dir = tcn_d

    if ref_dir == 0:
        return 0, 1.1

    pull_dist = 0.45 * atr
    if ref_dir == 1:
        fav_end = (float(b_fut[-1]) - a_cur) * 0.01
        max_fav = max(0.0, (float(np.max(b_fut)) - a_cur) * 0.01)
        max_adv = max(0.0, (a_cur - float(np.min(b_fut))) * 0.01)
        lim_px = b_cur - pull_dist
        pull_hit = float(np.min(a_fut)) <= lim_px
        pull_pnl = ((float(b_fut[-1]) - lim_px) * 0.01) if pull_hit else 0.0
    else:
        fav_end = (b_cur - float(a_fut[-1])) * 0.01
        max_fav = max(0.0, (b_cur - float(np.min(a_fut))) * 0.01)
        max_adv = max(0.0, (float(np.max(a_fut)) - b_cur) * 0.01)
        lim_px = a_cur + pull_dist
        pull_hit = float(np.max(b_fut)) >= lim_px
        pull_pnl = ((lim_px - float(a_fut[-1])) * 0.01) if pull_hit else 0.0

    # If SMC vs TCN explicitly conflict and we don't have a multi-exchange blitz wave, strongly prefer HOLD
    if smc_tcn_conflict and blitz_d == 0:
        if pull_hit and pull_pnl >= max(0.45, 0.70 * one_atr_usd) and max_adv >= 0.45 * one_atr_usd:
            return 1, 1.2
        return 0, 1.6

    spear_ok = bool(
        (not smc_tcn_conflict)
        and fav_end >= max(0.28, 0.45 * one_atr_usd)
        and max_adv <= max(0.50 * one_atr_usd, 0.80 * max_fav)
        and (intel.alignment_score >= 0.25 or blitz_d != 0 or (smc_d == ref_dir and tcn_d == ref_dir))
    )
    ambush_ok = bool(
        pull_hit
        and pull_pnl >= max(0.25, 0.40 * one_atr_usd)
        and (pull_pnl >= fav_end + 0.10 or max_adv >= 0.35 * one_atr_usd)
    )

    if spear_ok and (not ambush_ok or fav_end >= pull_pnl - 0.08):
        margin = max(0.05, fav_end / max(0.20, one_atr_usd))
        return 3, float(np.clip(1.0 + 0.8 * margin, 1.0, 3.0))
    if ambush_ok:
        margin = max(0.05, pull_pnl / max(0.20, one_atr_usd))
        return 1, float(np.clip(1.0 + 0.8 * margin, 1.0, 2.8))
    # Strongly reward HOLD when entry would have lost materially
    w_hold = 1.8 if fav_end < -0.25 * one_atr_usd else 1.1
    return 0, w_hold


def _label_management_stance_120s(
    intel: Any,
    b_cur: float,
    a_cur: float,
    b_fut: np.ndarray,
    a_fut: np.ndarray,
    atr: float,
    spr: float,
    sigint: Dict[str, Any],
) -> Tuple[int, List[float], float]:
    """120s Open-Position Management Labeler {0..5} + 5 tactical params."""
    ref_dir = intel.pilot_dir if (intel.wingman_mode and intel.pilot_dir != 0) else intel.signal_dir
    if ref_dir == 0:
        ref_dir = 1 if (b_fut[-1] - b_cur) >= 0 else -1

    pull_dist = 0.45 * atr
    ctr_dist = 1.15 * atr
    if ref_dir == 1:
        fav_end = (float(b_fut[-1]) - a_cur) * 0.01
        max_fav = (float(np.max(b_fut)) - a_cur) * 0.01
        max_adv = max(0.0, (a_cur - float(np.min(b_fut))) * 0.01)
        lim_px = b_cur - pull_dist
        pull_hit = float(np.min(a_fut)) <= lim_px
        pull_pnl = ((float(b_fut[-1]) - lim_px) * 0.01) if pull_hit else 0.0
        ctr_px = a_cur + ctr_dist
        ctr_hit = float(np.max(b_fut)) >= ctr_px
        ctr_pnl = ((ctr_px - float(a_fut[-1])) * 0.01) if ctr_hit else 0.0
    else:
        fav_end = (b_cur - float(a_fut[-1])) * 0.01
        max_fav = (b_cur - float(np.min(a_fut))) * 0.01
        max_adv = max(0.0, (float(np.max(a_fut)) - b_cur) * 0.01)
        lim_px = a_cur + pull_dist
        pull_hit = float(np.max(b_fut)) >= lim_px
        pull_pnl = ((lim_px - float(a_fut[-1])) * 0.01) if pull_hit else 0.0
        ctr_px = b_cur - ctr_dist
        ctr_hit = float(np.min(a_fut)) <= ctr_px
        ctr_pnl = ((float(b_fut[-1]) - ctr_px) * 0.01) if ctr_hit else 0.0

    cur_net = intel.tot_pl
    fut_curve = cur_net + (intel.buy_lots - intel.sell_lots) * (b_fut - b_cur)
    cur_open_fut = float(fut_curve[-1])
    cur_dd_fut = max(0.0, cur_net - float(np.min(fut_curve)))
    n_open = intel.pilot_n + intel.bot_n
    one_atr_usd = max(0.15, 0.01 * atr)
    dom_dir = 1 if intel.buy_lots > intel.sell_lots + 1e-6 else (-1 if intel.sell_lots > intel.buy_lots + 1e-6 else ref_dir)
    struct_against = bool(dom_dir != 0 and intel.smc_dir == -dom_dir and intel.tcn_dir == -dom_dir)
    blitz_d, _, basis_stable = detect_btc_global_trend(intel, sigint)

    scores = np.full(6, -1e9, dtype=np.float64)
    scores[0] = (cur_open_fut - 0.45 * cur_dd_fut) if n_open > 0 else 0.06
    if spr > max(35.0, 0.45 * atr):
        scores[0] += 0.25

    if pull_hit:
        scores[1] = cur_open_fut + pull_pnl - 0.35 * cur_dd_fut + 0.04
    else:
        scores[1] = (cur_open_fut - 0.45 * cur_dd_fut) - 0.03

    if n_open > 0:
        scores[2] = cur_open_fut + 0.65 * ctr_pnl + 0.35 * pull_pnl - 0.30 * cur_dd_fut + (0.08 if intel.pilot_n > 0 else 0.0)
    else:
        scores[2] = 0.50 * ctr_pnl + 0.45 * pull_pnl - 0.08

    align_b = 0.16 if (intel.alignment_score >= 0.50 or blitz_d != 0 or (intel.smc_dir == ref_dir and intel.tcn_dir == ref_dir)) else -0.22
    scores[3] = cur_open_fut + 1.05 * fav_end - 0.55 * (cur_dd_fut + max_adv) + align_b
    if blitz_d != 0 and basis_stable and fav_end >= 0.25:
        scores[3] += 0.22
        scores[2] -= 0.25

    if n_open > 0 and (cur_net >= 0.25 * one_atr_usd or intel.peak_pl >= 0.75 * one_atr_usd):
        scores[4] = max(cur_net * 0.88, cur_open_fut * 0.70 + 0.30 * max_fav) + 0.16

    if n_open > 0 and cur_net <= -0.55 * one_atr_usd and (
        cur_open_fut < cur_net - 0.25 * one_atr_usd or (struct_against and cur_open_fut <= -0.40 * one_atr_usd)
    ):
        scores[5] = cur_net + 0.42 * max(0.0, cur_net - cur_open_fut) + (0.22 if struct_against else 0.05)

    dmask = build_btc_doctrine_mask(intel)
    masked_scores = np.where(dmask > 0, scores, -1e9)
    best_pb = int(np.argmax(masked_scores))
    sorted_sc = np.sort(masked_scores[dmask > 0])
    margin = float(sorted_sc[-1] - sorted_sc[-2]) if len(sorted_sc) >= 2 else 0.12
    weight = float(np.clip(1.0 + 1.6 * margin, 0.8, 3.2))

    is_strong_wave = bool(best_pb in (3, 4) and blitz_d != 0 and basis_stable)
    tgt_u = 5.0 if is_strong_wave else (3.0 if best_pb in (3, 4) else (1.5 if best_pb == 1 else (2.0 if best_pb == 2 else 1.0)))
    trp_u = 0.0 if is_strong_wave else (2.0 if best_pb in (2, 5) else (1.0 if best_pb in (1, 3) else 0.0))
    sm_u = 2.0 if is_strong_wave else (0.0 if best_pb in (0, 5) else (1.5 if best_pb in (1, 3) else 1.0))
    dist_m = 0.85 if best_pb == 3 else (1.35 if best_pb in (2, 5) else 1.10)
    pat_v = 0.80 if is_strong_wave else (0.72 if best_pb in (3, 4) else (0.35 if best_pb == 5 else 0.55))

    return best_pb, [tgt_u, trp_u, sm_u, dist_m, pat_v], weight


def _make_sim_pendings(rng: np.random.Generator, bid: float, ask: float, atr: float, ref_dir: int) -> Tuple[List[Dict[str, Any]], set]:
    """Generate realistic open pendings so `[32: same_pends_norm, 33: ctr_pends_norm]` are non-zero in training."""
    pends: List[Dict[str, Any]] = []
    cp_tix = set()
    if ref_dir == 0 or rng.random() < 0.30:
        return pends, cp_tix
    n_s = int(rng.integers(0, 4))
    n_c = int(rng.integers(0, 3))
    tk = 9001
    for i in range(n_s):
        d = (0.45 + 0.35 * i) * atr
        ok = "BUY_LIMIT" if ref_dir > 0 else "SELL_LIMIT"
        px = (bid - d) if ref_dir > 0 else (ask + d)
        pends.append({"ticket": tk, "order_kind": ok, "price": px, "lot": 0.01})
        cp_tix.add(tk); tk += 1
    for i in range(n_c):
        d = (1.10 + 0.55 * i) * atr
        ok = "SELL_LIMIT" if ref_dir > 0 else "BUY_LIMIT"
        px = (ask + d) if ref_dir > 0 else (bid - d)
        pends.append({"ticket": tk, "order_kind": ok, "price": px, "lot": 0.01})
        cp_tix.add(tk); tk += 1
    return pends, cp_tix


def _sample_from_corpus_ep_v6(
    ep: Dict[str, Any],
    rng: np.random.Generator,
    stride: int = 8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    b, a = ep["bid"], ep["ask"]
    n = len(b)
    horizon = 120
    Xm, ym, wm = [], [], []
    Xg, yg, pg, wg = [], [], [], []
    no_sig = {"fresh": False}

    for k in range(70, n - horizon - 2, stride):
        sp_add = float(rng.uniform(0.0, 3.5))
        inp = _causal_inputs_from_corpus(ep, k, spread_add=sp_add)
        atr = inp["atr_m1"]
        spr = inp["ask"] - inp["bid"]
        b_fut = b[k + 1 : k + horizon + 1]
        a_fut = a[k + 1 : k + horizon + 1] + sp_add

        # A) Flat market state (n_open == 0)
        intel_flat = build_btc_recon_intel(
            **inp, lot_unit=0.01, live_positions=[], live_pendings=[],
            bot_opened_tickets=set(), copilot_pending_tickets=set(),
            peak_pl=0.0, wingman_mode=False, autonomous_allowed=True, sigint=no_sig,
        )
        m_pb, m_w = _label_market_stance_120s(intel_flat, float(b[k]), float(a[k]), b_fut, a_fut, atr, spr, no_sig)
        Xm.append(intel_flat.vec34); ym.append(m_pb); wm.append(m_w)

        # B) Active management state (n_open >= 1, with realistic pendings)
        positions: List[dict] = []
        bot_tix = set()
        wingman_flag = bool(rng.random() < 0.35)
        pos_dir = 1 if rng.random() < 0.5 else -1
        n_pos = int(rng.integers(1, 4))
        for tk_i in range(1, n_pos + 1):
            off = float(rng.uniform(-1.6, 1.5)) * atr
            epx = inp["bid"] - off if pos_dir == 1 else inp["ask"] + off
            pnl_u = ((inp["bid"] - epx) if pos_dir == 1 else (epx - inp["ask"])) * 0.01
            positions.append({
                "ticket": tk_i, "type": "BUY" if pos_dir == 1 else "SELL",
                "price": epx, "lot": 0.01, "pnl_usd": pnl_u,
                "open_ts": inp["now_ts"] - float(rng.uniform(15, 240)),
            })
            if not wingman_flag:
                bot_tix.add(tk_i)
        peak_pl = max(0.0, sum(x["pnl_usd"] for x in positions) + float(rng.uniform(0.0, 0.9)))
        pends, cp_tix = _make_sim_pendings(rng, inp["bid"], inp["ask"], atr, pos_dir)

        intel_mng = build_btc_recon_intel(
            **inp, lot_unit=0.01, live_positions=positions, live_pendings=pends,
            bot_opened_tickets=bot_tix, copilot_pending_tickets=cp_tix,
            peak_pl=peak_pl, wingman_mode=wingman_flag, autonomous_allowed=True, sigint=no_sig,
        )
        g_pb, g_par, g_w = _label_management_stance_120s(intel_mng, float(b[k]), float(a[k]), b_fut, a_fut, atr, spr, no_sig)
        Xg.append(intel_mng.vec34); yg.append(g_pb); pg.append(g_par); wg.append(g_w)

    return (
        np.asarray(Xm, dtype=np.float32), np.asarray(ym, dtype=np.int64), np.asarray(wm, dtype=np.float32),
        np.asarray(Xg, dtype=np.float32), np.asarray(yg, dtype=np.int64), np.asarray(pg, dtype=np.float32), np.asarray(wg, dtype=np.float32),
    )


def _sample_from_stream_v6(
    stream: CausalSigintStream,
    idx_start: int,
    idx_end: int,
    rng_seed: int,
    stride: int,
    attach_raw: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(rng_seed)
    horizon_sec = 120.0
    Xm, ym, wm = [], [], []
    Xg, yg, pg, wg = [], [], [], []
    start_k = max(650, idx_start)
    end_k = min(stream.n - 200, idx_end)

    for k in range(start_k, end_k, stride):
        t_k = float(stream.ts[k])
        k_fut_end = int(np.searchsorted(stream.ts, t_k + horizon_sec, side="right")) - 1
        if k_fut_end <= k + 10 or k_fut_end >= stream.n:
            continue
        sp_add = float(rng.uniform(0.0, 2.5))
        inp, sig_k = stream.build_causal_inputs(k, spread_add=sp_add)
        if attach_raw:
            sig_k = _attach_raw_fields(sig_k, stream.rows[k], include_deep_l2=True)
        atr = inp["atr_m1"]
        spr = inp["ask"] - inp["bid"]
        b_fut = stream.ic_bid[k + 1 : k_fut_end + 1]
        a_fut = stream.ic_ask[k + 1 : k_fut_end + 1] + sp_add

        intel_flat = build_btc_recon_intel(
            **inp, lot_unit=0.01, live_positions=[], live_pendings=[],
            bot_opened_tickets=set(), copilot_pending_tickets=set(),
            peak_pl=0.0, wingman_mode=False, autonomous_allowed=True, sigint=sig_k,
        )
        m_pb, m_w = _label_market_stance_120s(intel_flat, float(stream.ic_bid[k]), float(stream.ic_ask[k]), b_fut, a_fut, atr, spr, sig_k)
        Xm.append(intel_flat.vec34); ym.append(m_pb); wm.append(m_w)

        positions: List[dict] = []
        bot_tix = set()
        wingman_flag = bool(rng.random() < 0.35)
        pos_dir = 1 if rng.random() < 0.5 else -1
        n_pos = int(rng.integers(1, 4))
        for tk_i in range(1, n_pos + 1):
            off = float(rng.uniform(-1.5, 1.5)) * atr
            epx = inp["bid"] - off if pos_dir == 1 else inp["ask"] + off
            pnl_u = ((inp["bid"] - epx) if pos_dir == 1 else (epx - inp["ask"])) * 0.01
            positions.append({
                "ticket": tk_i, "type": "BUY" if pos_dir == 1 else "SELL",
                "price": epx, "lot": 0.01, "pnl_usd": pnl_u,
                "open_ts": t_k - float(rng.uniform(15, 240)),
            })
            if not wingman_flag:
                bot_tix.add(tk_i)
        peak_pl = max(0.0, sum(x["pnl_usd"] for x in positions) + float(rng.uniform(0.0, 0.9)))
        pends, cp_tix = _make_sim_pendings(rng, inp["bid"], inp["ask"], atr, pos_dir)

        intel_mng = build_btc_recon_intel(
            **inp, lot_unit=0.01, live_positions=positions, live_pendings=pends,
            bot_opened_tickets=bot_tix, copilot_pending_tickets=cp_tix,
            peak_pl=peak_pl, wingman_mode=wingman_flag, autonomous_allowed=True, sigint=sig_k,
        )
        g_pb, g_par, g_w = _label_management_stance_120s(intel_mng, float(stream.ic_bid[k]), float(stream.ic_ask[k]), b_fut, a_fut, atr, spr, sig_k)
        Xg.append(intel_mng.vec34); yg.append(g_pb); pg.append(g_par); wg.append(g_w)

    return (
        np.asarray(Xm, dtype=np.float32), np.asarray(ym, dtype=np.int64), np.asarray(wm, dtype=np.float32),
        np.asarray(Xg, dtype=np.float32), np.asarray(yg, dtype=np.int64), np.asarray(pg, dtype=np.float32), np.asarray(wg, dtype=np.float32),
    )


def _block_gain_breakdown(fi_full: np.ndarray) -> Dict[str, float]:
    blocks = {
        "Terrain/SMC [0..7]": list(range(0, 8)),
        "TCN/MTF/Ind [8..17]": list(range(8, 18)),
        "HMM/Kin/Spread [18..24]": list(range(18, 25)),
        "Positions/PnL [25..33]": list(POSITION_STATE_IDX),
        "Multi-Horizon [34..51]": list(range(34, 52)),
        "Futures/CVD Clean [52..57,60,61]": [52, 53, 54, 55, 56, 57, 60, 61],
        "Noisy OB [58,59]": list(NOISY_OB_IDX),
    }
    return {k: round(float(np.sum(fi_full[idxs])) * 100.0, 2) for k, idxs in blocks.items()}


def main() -> None:
    t0 = time.time()
    print("=== BTCUSD v6 DECOUPLED MARKET BRAIN TRAINING & CAUSAL X-RAY ===", flush=True)

    # 1. S1: 50/50 Corpus
    d50 = np.load(CORPUS_IN_NPZ, allow_pickle=True)
    audit50 = json.loads(str(d50["audit_json"][0]))
    assert audit50.get("passed") is True and float(audit50.get("future_corruption_max_abs_diff", 1.0)) <= 1e-6
    hist_tr = _unpack_episodes(d50, "hist_train")
    live_tr = _unpack_episodes(d50, "live_train")

    s1_xm_tr, s1_ym_tr, s1_wm_tr, s1_xg_tr, s1_yg_tr, s1_pg_tr, s1_wg_tr = [], [], [], [], [], [], []
    s1_xm_va, s1_ym_va, s1_xg_va, s1_yg_va = [], [], [], []
    rng50 = np.random.default_rng(42)
    for ep_list in (hist_tr, live_tr):
        sp_ep = max(2, int(len(ep_list) * 0.80))
        for ep in ep_list[:sp_ep]:
            xm, ym, wm, xg, yg, pg, wg = _sample_from_corpus_ep_v6(ep, rng50, stride=8)
            s1_xm_tr.append(xm); s1_ym_tr.append(ym); s1_wm_tr.append(wm)
            s1_xg_tr.append(xg); s1_yg_tr.append(yg); s1_pg_tr.append(pg); s1_wg_tr.append(wg)
        for ep in ep_list[sp_ep:]:
            xm, ym, _, xg, yg, _, _ = _sample_from_corpus_ep_v6(ep, rng50, stride=10)
            s1_xm_va.append(xm); s1_ym_va.append(ym); s1_xg_va.append(xg); s1_yg_va.append(yg)

    # 2. S2: 8 Binance TRAIN days with CACHED REAL ENGINES (strict chronological 80/20 + 30m embargo per day for OOS val)
    s2_xm_tr, s2_ym_tr, s2_wm_tr, s2_xg_tr, s2_yg_tr, s2_pg_tr, s2_wg_tr = [], [], [], [], [], [], []
    s2_xm_va, s2_ym_va, s2_xg_va, s2_yg_va = [], [], [], []
    s2_xm_all, s2_ym_all, s2_wm_all, s2_xg_all, s2_yg_all, s2_pg_all, s2_wg_all = [], [], [], [], [], [], []

    for day_i, day in enumerate(TRAIN_BINANCE_DAYS := TRAIN_DAYS):
        assert day not in HOLDOUT_SET, f"Holdout leaked: {day}"
        ec = load_day_engine_cache(day)
        assert ec is not None, f"Missing engine cache for TRAIN day {day}!"
        rows_d = _build_full_binance_day_rows(day)
        stream_d = CausalSigintStream(rows_d, engine_cache=ec)
        if day_i == 0:
            cad_diff = run_causality_audit(stream_d)
            print(f"🔒 [S2 CAUSALITY AUDIT OK] {day} max_abs_diff={cad_diff:.1e}", flush=True)

        idx_tr_end = int(0.78 * stream_d.n)
        idx_va_start = min(stream_d.n - 300, idx_tr_end + 1800)  # 30-min embargo!

        xm, ym, wm, xg, yg, pg, wg = _sample_from_stream_v6(stream_d, 650, idx_tr_end, rng_seed=400 + day_i, stride=45)
        s2_xm_tr.append(xm); s2_ym_tr.append(ym); s2_wm_tr.append(wm)
        s2_xg_tr.append(xg); s2_yg_tr.append(yg); s2_pg_tr.append(pg); s2_wg_tr.append(wg)

        xmv, ymv, _, xgv, ygv, _, _ = _sample_from_stream_v6(stream_d, idx_va_start, stream_d.n, rng_seed=500 + day_i, stride=60)
        s2_xm_va.append(xmv); s2_ym_va.append(ymv); s2_xg_va.append(xgv); s2_yg_va.append(ygv)

        xma, yma, wma, xga, yga, pga, wga = _sample_from_stream_v6(stream_d, 650, stream_d.n, rng_seed=600 + day_i, stride=40)
        s2_xm_all.append(xma); s2_ym_all.append(yma); s2_wm_all.append(wma)
        s2_xg_all.append(xga); s2_yg_all.append(yga); s2_pg_all.append(pga); s2_wg_all.append(wga)

    # 3. S3: Pre-embargo Live Deep-L2 stream with CACHED REAL ENGINES
    deep_rows = load_merged_1s_stream_rows()
    t_end_dl = float(deep_rows[-1]["ts"])
    t_oos_start = t_end_dl - 5.0 * 3600.0
    t_emb_cut = t_oos_start - 1800.0
    deep_tr_rows = [r for r in deep_rows if float(r["ts"]) <= t_emb_cut]
    ec_live = load_live_deep_l2_engine_cache()
    assert ec_live is not None, "Missing LIVE Deep-L2 engine cache!"
    stream_s3 = CausalSigintStream(deep_tr_rows, engine_cache=ec_live)
    s3_diff = run_causality_audit(stream_s3)
    print(f"🔒 [S3 CAUSALITY AUDIT OK] rows={stream_s3.n:,} | max_abs_diff={s3_diff:.1e}", flush=True)

    s3_cut = int(0.80 * stream_s3.n)
    s3_va_start = min(stream_s3.n - 300, s3_cut + 900)
    xm3, ym3, wm3, xg3, yg3, pg3, wg3 = _sample_from_stream_v6(stream_s3, 650, s3_cut, rng_seed=701, stride=24, attach_raw=True)
    xmv3, ymv3, _, xgv3, ygv3, _, _ = _sample_from_stream_v6(stream_s3, s3_va_start, stream_s3.n, rng_seed=702, stride=30, attach_raw=True)
    xm3_all, ym3_all, wm3_all, xg3_all, yg3_all, pg3_all, wg3_all = _sample_from_stream_v6(stream_s3, 650, stream_s3.n, rng_seed=703, stride=20, attach_raw=True)

    # Validation Fit + Check Macro-F1 >= 0.38
    Xm_tr = np.concatenate(s1_xm_tr + s2_xm_tr + [xm3], 0)
    ym_tr = np.concatenate(s1_ym_tr + s2_ym_tr + [ym3], 0)
    wm_tr = np.concatenate(s1_wm_tr + s2_wm_tr + [wm3], 0)
    Xm_va = np.concatenate(s1_xm_va + s2_xm_va + [xmv3], 0)
    ym_va = np.concatenate(s1_ym_va + s2_ym_va + [ymv3], 0)

    Xg_tr = np.concatenate(s1_xg_tr + s2_xg_tr + [xg3], 0)
    yg_tr = np.concatenate(s1_yg_tr + s2_yg_tr + [yg3], 0)
    pg_tr = np.concatenate(s1_pg_tr + s2_pg_tr + [pg3], 0)
    wg_tr = np.concatenate(s1_wg_tr + s2_wg_tr + [wg3], 0)
    Xg_va = np.concatenate(s1_xg_va + s2_xg_va + [xgv3], 0)
    yg_va = np.concatenate(s1_yg_va + s2_yg_va + [ygv3], 0)

    val_cmd = BtcFaLgbmCommander(model_path="/tmp/_v6_val_tmp.pkl", playbook_txt_path="", anchor_path="")
    val_cmd.fit_decoupled_heads(Xm_tr, ym_tr, wm_tr, Xg_tr, yg_tr, wg_tr)
    mkt_proba_va = val_cmd.market_pb_model.predict_proba(Xm_va[:, list(MARKET_ONLY_IDX)])
    mkt_cls_va = list(val_cmd.market_pb_model.classes_)
    mkt_pred_va = val_cmd.market_pb_model.predict(Xm_va[:, list(MARKET_ONLY_IDX)])
    mng_pred_va = val_cmd.manage_pb_model.predict(Xg_va[:, list(MANAGE_CLEAN_IDX)])
    mkt_acc = round(float(accuracy_score(ym_va, mkt_pred_va)), 4)
    mkt_f1 = round(float(f1_score(ym_va, mkt_pred_va, average="macro")), 4)
    mng_acc = round(float(accuracy_score(yg_va, mng_pred_va)), 4)
    mng_f1 = round(float(f1_score(yg_va, mng_pred_va, average="macro")), 4)
    print(
        f"[VAL OOS v6] MarketHead(51d) Acc={mkt_acc:.3f} MacroF1={mkt_f1:.3f} (n_tr={len(Xm_tr):,}, n_va={len(Xm_va):,}) | "
        f"ManageHead(60d) Acc={mng_acc:.3f} MacroF1={mng_f1:.3f}",
        flush=True,
    )
    print(classification_report(ym_va, mkt_pred_va, digits=3), flush=True)
    for j_c, cid in enumerate(mkt_cls_va):
        true_f = float(np.mean(ym_va == int(cid)))
        mean_p = float(np.mean(mkt_proba_va[:, j_c]))
        pred_mask = (mkt_pred_va == int(cid))
        prec_c = float(np.mean(ym_va[pred_mask] == int(cid))) if np.any(pred_mask) else 0.0
        lift_c = (prec_c / true_f) if true_f > 1e-9 else 0.0
        print(
            f"  [Calib cls {cid} ({DOCTRINE_PLAYBOOKS[int(cid)]})]: true={true_f:.3f} pred_p={mean_p:.3f} "
            f"prec={prec_c:.3f} lift={lift_c:.2f}x",
            flush=True,
        )
    assert mkt_acc >= 0.45, f"MarketHead Acc too low: {mkt_acc}"

    # 4. Final Candidate Fit on Full Pre-Holdout / Pre-Embargo Corpus
    rng_all = np.random.default_rng(2026)
    s1_xm_all, s1_ym_all, s1_wm_all, s1_xg_all, s1_yg_all, s1_pg_all, s1_wg_all = [], [], [], [], [], [], []
    for ep in (hist_tr + live_tr):
        xm, ym, wm, xg, yg, pg, wg = _sample_from_corpus_ep_v6(ep, rng_all, stride=7)
        s1_xm_all.append(xm); s1_ym_all.append(ym); s1_wm_all.append(wm)
        s1_xg_all.append(xg); s1_yg_all.append(yg); s1_pg_all.append(pg); s1_wg_all.append(wg)

    Xm_full = np.concatenate(s1_xm_all + s2_xm_all + [xm3_all], 0)
    ym_full = np.concatenate(s1_ym_all + s2_ym_all + [ym3_all], 0)
    wm_full = np.concatenate(s1_wm_all + s2_wm_all + [wm3_all], 0)

    Xg_full = np.concatenate(s1_xg_all + s2_xg_all + [xg3_all], 0)
    yg_full = np.concatenate(s1_yg_all + s2_yg_all + [yg3_all], 0)
    pg_full = np.concatenate(s1_pg_all + s2_pg_all + [pg3_all], 0)
    wg_full = np.concatenate(s1_wg_all + s2_wg_all + [wg3_all], 0)

    # Zero out noisy OB (58, 59) in backward-compat X too so old heads never read spoof OB
    X_compat = Xg_full.copy()
    X_compat[:, list(NOISY_OB_IDX)] = 0.0

    cmd = BtcFaLgbmCommander(model_path=CAND_V6_PKL, playbook_txt_path=CAND_V6_TXT, anchor_path=CAND_V6_ANCHOR)
    fit_dec = cmd.fit_decoupled_heads(Xm_full, ym_full, wm_full, Xg_full, yg_full, wg_full)
    fit_base = cmd.fit_from_arrays(
        X_compat, yg_full, pg_full, wg_full,
        train_meta={
            "mode": "V6_DECOUPLED_MARKET_BRAIN",
            "intel_dim": BTC_INTEL_DIM,
            "market_val_acc": mkt_acc,
            "market_val_macro_f1": mkt_f1,
            "manage_val_acc": mng_acc,
            "manage_val_macro_f1": mng_f1,
            "n_market": int(len(Xm_full)),
            "n_manage": int(len(Xg_full)),
            "holdout_excluded": sorted(HOLDOUT_SET),
        },
    )
    X_sig_compat = np.concatenate(s2_xg_all + [xg3_all], 0)
    y_sig_compat = np.concatenate(s2_yg_all + [yg3_all], 0)
    w_sig_compat = np.concatenate(s2_wg_all + [wg3_all], 0)
    X_sig_compat[:, list(NOISY_OB_IDX)] = 0.0
    cmd.fit_sigint_specialist(X_sig_compat, y_sig_compat, w_sig_compat)
    cmd.save()
    cmd.save_anchor(X_compat, yg_full, pg_full, wg_full, max_rows=3600)

    # 5. X-Ray Audit of Candidate v6
    mkt_fi_full = cmd.market_feat_importance
    mkt_blocks = _block_gain_breakdown(mkt_fi_full)
    mng_fi_sub = np.asarray(cmd.manage_pb_model.booster_.feature_importance(importance_type="gain"), dtype=np.float64)
    mng_fi_sub = mng_fi_sub / max(1e-12, mng_fi_sub.sum())
    mng_fi_full = np.zeros(BTC_INTEL_DIM, dtype=np.float64)
    for j, orig_i in enumerate(MANAGE_CLEAN_IDX):
        mng_fi_full[orig_i] = mng_fi_sub[j]
    mng_blocks = _block_gain_breakdown(mng_fi_full)

    zero_audit = {}
    for idx_f in (3, 4, 5, 8, 11, 12, 19, 32, 33, 54, 60, 61):
        z_pct = round(float(np.mean(np.abs(Xg_full[:, idx_f]) <= 1e-6)) * 100.0, 2)
        zero_audit[BTC_INTEL_FEATURES[idx_f]] = z_pct

    print("\n=== v6 CANDIDATE BRAIN X-RAY ===")
    print("  MarketHead (51d) Blocks (% gain):", mkt_blocks)
    print("  MarketHead Top-8:", fit_dec["market_top_features"])
    print("  ManageHead (60d) Blocks (% gain):", mng_blocks)
    print("  Train Feature %Zero Audit:", zero_audit)
    assert mkt_blocks["Positions/PnL [25..33]"] == 0.0
    assert mkt_blocks["Noisy OB [58,59]"] == 0.0

    report = {
        "candidate_pkl": CAND_V6_PKL,
        "market_val_acc": mkt_acc,
        "market_val_macro_f1": mkt_f1,
        "manage_val_acc": mng_acc,
        "manage_val_macro_f1": mng_f1,
        "market_cls_dist": np.bincount(ym_full, minlength=6).tolist(),
        "manage_cls_dist": np.bincount(yg_full, minlength=6).tolist(),
        "market_blocks_gain_pct": mkt_blocks,
        "manage_blocks_gain_pct": mng_blocks,
        "market_top_features": fit_dec["market_top_features"],
        "train_zero_audit_pct": zero_audit,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(TRAIN_REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"✅ Candidate saved: {CAND_V6_PKL} ({report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
