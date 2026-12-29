#!/usr/bin/env python3
"""
btc_retrain_v7_battle_academy.py
================================
Zero-Leakage, Orderbook-Free, Zero-Forgetting v7 Battle-Academy Commander Trainer:
  - S1: 50/50 Corpus (`hist_train` + `live_train`)
  - S2: 8 Binance TRAIN days (12-01, 02, 03, 04, 06, 07, 08, 13) WITH cached causal real engines
  - S3: Pre-embargo Live Deep-L2 stream (`ts <= t_oos_start - 1800s`) WITH cached causal real engines
  - S4: Dec 22-23 live `commander_lab.db` battles (1s price_tape + hud_audit, zero HOLDOUT overlap!)
  - Strictly excludes ALL 6 HOLDOUT_DAYS (12-05, 12-09, 12-10, 12-11, 12-12, 12-14).
  - Strictly zeroes/excludes noisy order-book features `NOISY_OB_IDX [58, 59]`.
  - Upgrades open-position management oracle to **180s Counterfactual Battle-Academy**:
      * Overrun (LEROHANÁS) -> decisive `DUNKIRK_EVACUATE (5)`
      * Reversal (VISSZAFORDULÁS) -> decisive `PURSUIT_EXPLOIT (4)` (profit-harvest / BE-SL)
      * Battlefield-shift flank -> rewards `CANNAE_FLANK (2)` when opposing -0.85 ATR breakout
        genuinely turns net positive over 180s
      * Balanced regime sample weighting (`1.35x` on LEROHANÁS & VISSZAFORDULÁS)
  - Saves candidate ONLY to `/tmp/btc_cmd_v7_battle_academy.pkl`.
"""
import json
import os
import sqlite3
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
    NOISY_OB_IDX,
    BtcFaLgbmCommander,
    build_btc_doctrine_mask,
    detect_btc_global_trend,
)
from btc_fa_lgbm_mcts_chain.btc_project_causal_engines_cache import (
    HOLDOUT_DAYS,
    TRAIN_DAYS,
    load_day_engine_cache,
    load_live_deep_l2_engine_cache,
)
from btc_fa_lgbm_mcts_chain.btc_retrain_v6_market_brain_fa_lgbm_mcts import (
    _block_gain_breakdown,
    _build_full_binance_day_rows,
    _label_market_stance_120s,
    _make_sim_pendings,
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

CAND_V7_PKL = "/tmp/btc_cmd_v7_battle_academy.pkl"
CAND_V7_TXT = "/tmp/btc_cmd_v7_playbook.txt"
CAND_V7_ANCHOR = "/tmp/btc_cmd_v7_anchor.npz"
TRAIN_REPORT_JSON = "/tmp/btc_cmd_v7_train_report.json"
LAB_DB_PATH = "/data/LGBM_copilot/lab/commander_lab.db"

HOLDOUT_SET = set(HOLDOUT_DAYS)


def _label_manage_v7_180s(
    intel: Any,
    b_cur: float,
    a_cur: float,
    b_fut: np.ndarray,
    a_fut: np.ndarray,
    atr: float,
    spr: float,
    sigint: Dict[str, Any],
) -> Tuple[int, List[float], float]:
    """180s Counterfactual Battle-Academy Oracle Labeler {0..5} + 5 tactical params."""
    ref_dir = intel.pilot_dir if (intel.wingman_mode and intel.pilot_dir != 0) else intel.signal_dir
    if ref_dir == 0:
        ref_dir = 1 if (b_fut[-1] - b_cur) >= 0 else -1

    pull_dist = 0.45 * atr
    shift_stop_dist = 0.85 * atr
    if ref_dir == 1:
        fav_end = (float(b_fut[-1]) - a_cur) * 0.01
        max_fav = (float(np.max(b_fut)) - a_cur) * 0.01
        max_adv = max(0.0, (a_cur - float(np.min(b_fut))) * 0.01)
        lim_px = b_cur - pull_dist
        pull_hit = float(np.min(a_fut)) <= lim_px
        pull_pnl = ((float(b_fut[-1]) - lim_px) * 0.01) if pull_hit else 0.0
        # Hátrálás/ellen-breakout stop (-0.85 ATR) -> áttevődő csatatér szimulációja!
        sh_px = b_cur - shift_stop_dist
        sh_idx = np.where(b_fut <= sh_px)[0]
        if len(sh_idx) > 0:
            i0 = int(sh_idx[0])
            sh_end_pnl = ((sh_px - float(a_fut[-1])) * 0.01) - (spr * 0.01)
            sh_best_pnl = ((sh_px - float(np.min(a_fut[i0:]))) * 0.01) - (spr * 0.01)
            sh_hit = True
        else:
            sh_end_pnl, sh_best_pnl, sh_hit = 0.0, 0.0, False
    else:
        fav_end = (b_cur - float(a_fut[-1])) * 0.01
        max_fav = (b_cur - float(np.min(a_fut))) * 0.01
        max_adv = max(0.0, (float(np.max(a_fut)) - b_cur) * 0.01)
        lim_px = a_cur + pull_dist
        pull_hit = float(np.max(b_fut)) >= lim_px
        pull_pnl = ((lim_px - float(a_fut[-1])) * 0.01) if pull_hit else 0.0
        sh_px = a_cur + shift_stop_dist
        sh_idx = np.where(a_fut >= sh_px)[0]
        if len(sh_idx) > 0:
            i0 = int(sh_idx[0])
            sh_end_pnl = ((float(b_fut[-1]) - sh_px) * 0.01) - (spr * 0.01)
            sh_best_pnl = ((float(np.max(b_fut[i0:])) - sh_px) * 0.01) - (spr * 0.01)
            sh_hit = True
        else:
            sh_end_pnl, sh_best_pnl, sh_hit = 0.0, 0.0, False

    cur_net = intel.tot_pl
    fut_curve = cur_net + (intel.buy_lots - intel.sell_lots) * (b_fut - b_cur)
    cur_open_fut = float(fut_curve[-1])
    cur_min_fut = float(np.min(fut_curve))
    cur_max_fut = float(np.max(fut_curve))
    cur_dd_fut = max(0.0, cur_net - cur_min_fut)
    n_open = intel.pilot_n + intel.bot_n
    one_atr_usd = max(0.15, 0.01 * atr)
    dom_dir = 1 if intel.buy_lots > intel.sell_lots + 1e-6 else (-1 if intel.sell_lots > intel.buy_lots + 1e-6 else ref_dir)
    struct_against = bool(dom_dir != 0 and intel.smc_dir == -dom_dir and intel.tcn_dir == -dom_dir)
    blitz_d, _, basis_stable = detect_btc_global_trend(intel, sigint)

    # Csatatér-diagnózis a súlyozáshoz és az orákulumhoz
    is_overrun = bool(
        n_open > 0
        and cur_net <= -0.45 * one_atr_usd
        and (cur_open_fut <= cur_net - 0.30 * one_atr_usd or (struct_against and cur_open_fut < cur_net))
    )
    is_reversal = bool(
        n_open > 0
        and (intel.peak_pl >= 0.60 * one_atr_usd or cur_max_fut >= 0.60 * one_atr_usd)
        and (cur_min_fut <= max(intel.peak_pl, cur_max_fut) - 0.50 * one_atr_usd)
    )
    is_shift_flank = bool(
        n_open > 0 and sh_hit and (sh_end_pnl >= 0.25 * one_atr_usd or sh_best_pnl >= 0.85 * one_atr_usd)
    )

    scores = np.full(6, -1e9, dtype=np.float64)
    scores[0] = (cur_open_fut - 0.45 * cur_dd_fut) if n_open > 0 else 0.06
    if spr > max(35.0, 0.45 * atr):
        scores[0] += 0.25

    if pull_hit:
        scores[1] = cur_open_fut + pull_pnl - 0.35 * cur_dd_fut + 0.04
    else:
        scores[1] = (cur_open_fut - 0.45 * cur_dd_fut) - 0.03

    # CANNAE_FLANK (2): csak valódi csatatér-áttevődésnél kap erősebb jutalmat (-0.85 ATR breakout!)
    if n_open > 0:
        flank_val = (0.85 * sh_end_pnl + 0.25 * sh_best_pnl) if sh_hit else (0.35 * pull_pnl - 0.06)
        scores[2] = cur_open_fut + flank_val - 0.28 * cur_dd_fut + (0.08 if intel.pilot_n > 0 else 0.0)
        if is_shift_flank:
            scores[2] += 0.26 * one_atr_usd
    else:
        scores[2] = (0.60 * sh_end_pnl + 0.30 * pull_pnl - 0.08) if sh_hit else (0.35 * pull_pnl - 0.12)

    align_b = 0.16 if (intel.alignment_score >= 0.50 or blitz_d != 0 or (intel.smc_dir == ref_dir and intel.tcn_dir == ref_dir)) else -0.22
    scores[3] = cur_open_fut + 1.05 * fav_end - 0.55 * (cur_dd_fut + max_adv) + align_b
    if blitz_d != 0 and basis_stable and fav_end >= 0.25:
        scores[3] += 0.22
        scores[2] -= 0.20

    # PURSUIT_EXPLOIT (4): VISSZAFORDULÁS-érzékeny profitkimentés / BE-SL pajzs!
    if n_open > 0 and (cur_net >= 0.25 * one_atr_usd or intel.peak_pl >= 0.60 * one_atr_usd):
        scores[4] = max(cur_net * 0.90, cur_open_fut * 0.65 + 0.35 * max_fav) + 0.18
        if is_reversal:
            scores[4] += 0.30 * one_atr_usd

    # DUNKIRK_EVACUATE (5): LEROHANÁS-érzékeny vágás + áttevődés!
    if n_open > 0 and cur_net <= -0.45 * one_atr_usd and (
        cur_open_fut < cur_net - 0.25 * one_atr_usd or (struct_against and cur_open_fut <= -0.35 * one_atr_usd)
    ):
        scores[5] = cur_net + 0.52 * max(0.0, cur_net - cur_open_fut) + (0.28 if struct_against else 0.08)
        if is_overrun:
            scores[5] += 0.25 * one_atr_usd

    dmask = build_btc_doctrine_mask(intel)
    masked_scores = np.where(dmask > 0, scores, -1e9)
    best_pb = int(np.argmax(masked_scores))
    sorted_sc = np.sort(masked_scores[dmask > 0])
    margin = float(sorted_sc[-1] - sorted_sc[-2]) if len(sorted_sc) >= 2 else 0.12
    weight = float(np.clip(1.0 + 1.6 * margin, 0.8, 3.2))
    # Kiegyensúlyozott súlyozás: LEROHANÁS & VISSZAFORDULÁS ne vesszen el a CHOP zajában!
    if is_overrun or is_reversal:
        weight = min(4.2, weight * 1.35)

    is_strong_wave = bool(best_pb in (3, 4) and blitz_d != 0 and basis_stable)
    tgt_u = 5.0 if is_strong_wave else (3.0 if best_pb in (3, 4) else (1.5 if best_pb == 1 else (2.0 if best_pb == 2 else 1.0)))
    trp_u = 0.0 if is_strong_wave else (2.0 if best_pb in (2, 5) else (1.0 if best_pb in (1, 3) else 0.0))
    sm_u = 2.0 if is_strong_wave else (0.0 if best_pb in (0, 5) else (1.5 if best_pb in (1, 3) else 1.0))
    dist_m = 0.85 if best_pb == 3 else (1.20 if best_pb in (2, 5) else 1.05)
    pat_v = 0.80 if is_strong_wave else (0.72 if best_pb in (3, 4) else (0.30 if best_pb == 5 else 0.55))

    return best_pb, [tgt_u, trp_u, sm_u, dist_m, pat_v], weight


def _sample_from_corpus_ep_v7(
    ep: Dict[str, Any],
    rng: np.random.Generator,
    stride: int = 8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    b, a = ep["bid"], ep["ask"]
    n = len(b)
    horizon_mkt = 120
    horizon_mng = 180
    Xm, ym, wm = [], [], []
    Xg, yg, pg, wg = [], [], [], []
    no_sig = {"fresh": False}

    for k in range(70, n - horizon_mng - 2, stride):
        sp_add = float(rng.uniform(0.0, 3.5))
        inp = _causal_inputs_from_corpus(ep, k, spread_add=sp_add)
        atr = inp["atr_m1"]
        spr = inp["ask"] - inp["bid"]
        b_fut_120 = b[k + 1 : k + horizon_mkt + 1]
        a_fut_120 = a[k + 1 : k + horizon_mkt + 1] + sp_add
        b_fut_180 = b[k + 1 : k + horizon_mng + 1]
        a_fut_180 = a[k + 1 : k + horizon_mng + 1] + sp_add

        intel_flat = build_btc_recon_intel(
            **inp, lot_unit=0.01, live_positions=[], live_pendings=[],
            bot_opened_tickets=set(), copilot_pending_tickets=set(),
            peak_pl=0.0, wingman_mode=False, autonomous_allowed=True, sigint=no_sig,
        )
        m_pb, m_w = _label_market_stance_120s(intel_flat, float(b[k]), float(a[k]), b_fut_120, a_fut_120, atr, spr, no_sig)
        Xm.append(intel_flat.vec34); ym.append(m_pb); wm.append(m_w)

        positions: List[dict] = []
        bot_tix = set()
        wingman_flag = bool(rng.random() < 0.25)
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
        g_pb, g_par, g_w = _label_manage_v7_180s(intel_mng, float(b[k]), float(a[k]), b_fut_180, a_fut_180, atr, spr, no_sig)
        Xg.append(intel_mng.vec34); yg.append(g_pb); pg.append(g_par); wg.append(g_w)

    return (
        np.asarray(Xm, dtype=np.float32), np.asarray(ym, dtype=np.int64), np.asarray(wm, dtype=np.float32),
        np.asarray(Xg, dtype=np.float32), np.asarray(yg, dtype=np.int64), np.asarray(pg, dtype=np.float32), np.asarray(wg, dtype=np.float32),
    )


def _sample_from_stream_v7(
    stream: CausalSigintStream,
    idx_start: int,
    idx_end: int,
    rng_seed: int,
    stride: int,
    attach_raw: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(rng_seed)
    horizon_mkt = 120.0
    horizon_mng = 180.0
    Xm, ym, wm = [], [], []
    Xg, yg, pg, wg = [], [], [], []
    start_k = max(650, idx_start)
    end_k = min(stream.n - 260, idx_end)

    for k in range(start_k, end_k, stride):
        t_k = float(stream.ts[k])
        k_120 = int(np.searchsorted(stream.ts, t_k + horizon_mkt, side="right")) - 1
        k_180 = int(np.searchsorted(stream.ts, t_k + horizon_mng, side="right")) - 1
        if k_120 <= k + 10 or k_180 <= k_120 or k_180 >= stream.n:
            continue
        sp_add = float(rng.uniform(0.0, 2.5))
        inp, sig_k = stream.build_causal_inputs(k, spread_add=sp_add)
        if attach_raw:
            sig_k = _attach_raw_fields(sig_k, stream.rows[k], include_deep_l2=True)
        # Orderbook-mentes mód: zajos OB mezők nullázása
        sig_k = dict(sig_k)
        sig_k["obi_5"] = 0.0
        sig_k["wall_skew"] = 0.0

        atr = inp["atr_m1"]
        spr = inp["ask"] - inp["bid"]
        b_fut_120 = stream.ic_bid[k + 1 : k_120 + 1]
        a_fut_120 = stream.ic_ask[k + 1 : k_120 + 1] + sp_add
        b_fut_180 = stream.ic_bid[k + 1 : k_180 + 1]
        a_fut_180 = stream.ic_ask[k + 1 : k_180 + 1] + sp_add

        intel_flat = build_btc_recon_intel(
            **inp, lot_unit=0.01, live_positions=[], live_pendings=[],
            bot_opened_tickets=set(), copilot_pending_tickets=set(),
            peak_pl=0.0, wingman_mode=False, autonomous_allowed=True, sigint=sig_k,
        )
        m_pb, m_w = _label_market_stance_120s(intel_flat, float(stream.ic_bid[k]), float(stream.ic_ask[k]), b_fut_120, a_fut_120, atr, spr, sig_k)
        Xm.append(intel_flat.vec34); ym.append(m_pb); wm.append(m_w)

        positions: List[dict] = []
        bot_tix = set()
        wingman_flag = bool(rng.random() < 0.25)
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
        g_pb, g_par, g_w = _label_manage_v7_180s(intel_mng, float(stream.ic_bid[k]), float(stream.ic_ask[k]), b_fut_180, a_fut_180, atr, spr, sig_k)
        Xg.append(intel_mng.vec34); yg.append(g_pb); pg.append(g_par); wg.append(g_w)

    return (
        np.asarray(Xm, dtype=np.float32), np.asarray(ym, dtype=np.int64), np.asarray(wm, dtype=np.float32),
        np.asarray(Xg, dtype=np.float32), np.asarray(yg, dtype=np.int64), np.asarray(pg, dtype=np.float32), np.asarray(wg, dtype=np.float32),
    )


def _sample_s4_live_lab_db(db_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """S4: Dec 22-23 valódi élő csaták a commander_lab.db-ből (orderbook-mentesen, nulla HOLDOUT átfedéssel!)."""
    if not os.path.exists(db_path):
        empty_f = np.zeros((0, BTC_INTEL_DIM), dtype=np.float32)
        empty_i = np.zeros((0,), dtype=np.int64)
        empty_1 = np.zeros((0,), dtype=np.float32)
        empty_p = np.zeros((0, 5), dtype=np.float32)
        return empty_f, empty_i, empty_1, empty_f, empty_i, empty_p, empty_1

    con = sqlite3.connect(db_path)
    px_rows = con.execute("SELECT ts, mid FROM price_tape WHERE mid > 0 ORDER BY ts ASC").fetchall()
    aud_rows = con.execute(
        "SELECT ts, mid, atr, smc, mtf_b, comp, align, raw_json FROM hud_audit WHERE mid > 0 ORDER BY ts ASC"
    ).fetchall()
    con.close()
    if len(px_rows) < 500 or len(aud_rows) < 200:
        empty_f = np.zeros((0, BTC_INTEL_DIM), dtype=np.float32)
        empty_i = np.zeros((0,), dtype=np.int64)
        empty_1 = np.zeros((0,), dtype=np.float32)
        empty_p = np.zeros((0, 5), dtype=np.float32)
        return empty_f, empty_i, empty_1, empty_f, empty_i, empty_p, empty_1

    pts = np.array([float(r[0]) for r in px_rows], dtype=np.float64)
    pmid = np.array([float(r[1]) for r in px_rows], dtype=np.float64)
    rng = np.random.default_rng(20261223)
    no_sig = {"fresh": False}

    Xm, ym, wm = [], [], []
    Xg, yg, pg, wg = [], [], [], []
    step = max(1, len(aud_rows) // 2500)
    for r in aud_rows[::step]:
        t_k = float(r[0])
        i0 = int(np.searchsorted(pts, t_k, side="left"))
        i120 = int(np.searchsorted(pts, t_k + 120.0, side="right")) - 1
        i180 = int(np.searchsorted(pts, t_k + 180.0, side="right")) - 1
        if i0 < 60 or i120 <= i0 + 15 or i180 <= i120 or i180 >= len(pts):
            continue
        mid = float(r[1] or pmid[i0])
        atr = max(20.0, min(250.0, float(r[2] or 60.0)))
        spr = 5.0
        bid = mid - 0.5 * spr
        ask = mid + 0.5 * spr
        smc_b = str(r[3] or "NEUTRAL").upper()
        mtf_b = str(r[4] or "NEUTRAL").upper()
        r15 = float(pmid[i0] - pmid[max(0, i0 - 15)])
        r60 = float(pmid[i0] - pmid[max(0, i0 - 60)])
        mtf_s = 0.70 if mtf_b in ("BULLISH", "BEARISH") else 0.0
        tcn_d = {"p_long": 0.34, "p_short": 0.33, "p_noise": 0.33, "ts": t_k}
        try:
            rj = json.loads(str(r[7] or "{}"))
            td = rj.get("tcn") or {}
            if isinstance(td, dict) and "pl" in td and "ps" in td:
                pl_v = float(td["pl"]); ps_v = float(td["ps"])
                tcn_d = {"p_long": pl_v, "p_short": ps_v, "p_noise": max(0.0, 1.0 - pl_v - ps_v), "ts": t_k}
        except Exception:
            pass

        b_fut_120 = pmid[i0 + 1 : i120 + 1] - 0.5 * spr
        a_fut_120 = pmid[i0 + 1 : i120 + 1] + 0.5 * spr
        b_fut_180 = pmid[i0 + 1 : i180 + 1] - 0.5 * spr
        a_fut_180 = pmid[i0 + 1 : i180 + 1] + 0.5 * spr

        base_kw = dict(
            bid=bid, ask=ask, atr_m1=atr, sigma=max(2.0, atr * 0.14), cur_v=r15 / 15.0,
            r_15s=r15, r_1m=r60, ema_rtt_sec=0.55, smc_bias=smc_b, tra_tcn=tcn_d,
            mtf_drift={"bias": mtf_b, "strength": mtf_s}, now_ts=t_k,
        )
        intel_flat = build_btc_recon_intel(
            **base_kw, lot_unit=0.01, live_positions=[], live_pendings=[],
            bot_opened_tickets=set(), copilot_pending_tickets=set(),
            peak_pl=0.0, wingman_mode=False, autonomous_allowed=True, sigint=no_sig,
        )
        m_pb, m_w = _label_market_stance_120s(intel_flat, bid, ask, b_fut_120, a_fut_120, atr, spr, no_sig)
        Xm.append(intel_flat.vec34); ym.append(m_pb); wm.append(m_w)

        pos_dir = 1 if rng.random() < 0.5 else -1
        off = float(rng.uniform(-1.5, 1.5)) * atr
        epx = bid - off if pos_dir == 1 else ask + off
        pnl_u = ((bid - epx) if pos_dir == 1 else (epx - ask)) * 0.01
        positions = [{
            "ticket": 1, "type": "BUY" if pos_dir == 1 else "SELL",
            "price": epx, "lot": 0.01, "pnl_usd": pnl_u,
            "open_ts": t_k - float(rng.uniform(15, 180)),
        }]
        peak_pl = max(0.0, pnl_u + float(rng.uniform(0.0, 0.85)))
        pends, cp_tix = _make_sim_pendings(rng, bid, ask, atr, pos_dir)
        intel_mng = build_btc_recon_intel(
            **base_kw, lot_unit=0.01, live_positions=positions, live_pendings=pends,
            bot_opened_tickets={1}, copilot_pending_tickets=cp_tix,
            peak_pl=peak_pl, wingman_mode=False, autonomous_allowed=True, sigint=no_sig,
        )
        g_pb, g_par, g_w = _label_manage_v7_180s(intel_mng, bid, ask, b_fut_180, a_fut_180, atr, spr, no_sig)
        Xg.append(intel_mng.vec34); yg.append(g_pb); pg.append(g_par); wg.append(g_w)

    return (
        np.asarray(Xm, dtype=np.float32), np.asarray(ym, dtype=np.int64), np.asarray(wm, dtype=np.float32),
        np.asarray(Xg, dtype=np.float32), np.asarray(yg, dtype=np.int64), np.asarray(pg, dtype=np.float32), np.asarray(wg, dtype=np.float32),
    )


def main() -> None:
    t0 = time.time()
    print("=== BTCUSD v7 BATTLE-ACADEMY COMMANDER TRAINING (ZERO-OB, ZERO-LEAKAGE) ===", flush=True)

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
            xm, ym, wm, xg, yg, pg, wg = _sample_from_corpus_ep_v7(ep, rng50, stride=8)
            s1_xm_tr.append(xm); s1_ym_tr.append(ym); s1_wm_tr.append(wm)
            s1_xg_tr.append(xg); s1_yg_tr.append(yg); s1_pg_tr.append(pg); s1_wg_tr.append(wg)
        for ep in ep_list[sp_ep:]:
            xm, ym, _, xg, yg, _, _ = _sample_from_corpus_ep_v7(ep, rng50, stride=10)
            s1_xm_va.append(xm); s1_ym_va.append(ym); s1_xg_va.append(xg); s1_yg_va.append(yg)

    # 2. S2: 8 Binance TRAIN days (zero HOLDOUT_DAYS)
    s2_xm_tr, s2_ym_tr, s2_wm_tr, s2_xg_tr, s2_yg_tr, s2_pg_tr, s2_wg_tr = [], [], [], [], [], [], []
    s2_xm_va, s2_ym_va, s2_xg_va, s2_yg_va = [], [], [], []
    s2_xm_all, s2_ym_all, s2_wm_all, s2_xg_all, s2_yg_all, s2_pg_all, s2_wg_all = [], [], [], [], [], [], []

    for day_i, day in enumerate(TRAIN_DAYS):
        assert day not in HOLDOUT_SET, f"Holdout leaked: {day}"
        ec = load_day_engine_cache(day)
        assert ec is not None, f"Missing engine cache for TRAIN day {day}!"
        rows_d = _build_full_binance_day_rows(day)
        stream_d = CausalSigintStream(rows_d, engine_cache=ec)
        if day_i == 0:
            cad_diff = run_causality_audit(stream_d)
            print(f"🔒 [S2 CAUSALITY AUDIT OK] {day} max_abs_diff={cad_diff:.1e}", flush=True)

        idx_tr_end = int(0.78 * stream_d.n)
        idx_va_start = min(stream_d.n - 350, idx_tr_end + 1800)

        xm, ym, wm, xg, yg, pg, wg = _sample_from_stream_v7(stream_d, 650, idx_tr_end, rng_seed=400 + day_i, stride=45)
        s2_xm_tr.append(xm); s2_ym_tr.append(ym); s2_wm_tr.append(wm)
        s2_xg_tr.append(xg); s2_yg_tr.append(yg); s2_pg_tr.append(pg); s2_wg_tr.append(wg)

        xmv, ymv, _, xgv, ygv, _, _ = _sample_from_stream_v7(stream_d, idx_va_start, stream_d.n, rng_seed=500 + day_i, stride=60)
        s2_xm_va.append(xmv); s2_ym_va.append(ymv); s2_xg_va.append(xgv); s2_yg_va.append(ygv)

        xma, yma, wma, xga, yga, pga, wga = _sample_from_stream_v7(stream_d, 650, stream_d.n, rng_seed=600 + day_i, stride=40)
        s2_xm_all.append(xma); s2_ym_all.append(yma); s2_wm_all.append(wma)
        s2_xg_all.append(xga); s2_yg_all.append(yga); s2_pg_all.append(pga); s2_wg_all.append(wga)

    # 3. S3: Pre-embargo Live Deep-L2 stream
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
    s3_va_start = min(stream_s3.n - 350, s3_cut + 900)
    xm3, ym3, wm3, xg3, yg3, pg3, wg3 = _sample_from_stream_v7(stream_s3, 650, s3_cut, rng_seed=701, stride=24, attach_raw=True)
    xmv3, ymv3, _, xgv3, ygv3, _, _ = _sample_from_stream_v7(stream_s3, s3_va_start, stream_s3.n, rng_seed=702, stride=30, attach_raw=True)
    xm3_all, ym3_all, wm3_all, xg3_all, yg3_all, pg3_all, wg3_all = _sample_from_stream_v7(stream_s3, 650, stream_s3.n, rng_seed=703, stride=20, attach_raw=True)

    # 4. S4: Dec 22-23 live commander_lab.db battles
    xm4, ym4, wm4, xg4, yg4, pg4, wg4 = _sample_s4_live_lab_db(LAB_DB_PATH)
    print(f"📚 [S4 LIVE LAB DB] samples={len(xm4):,} (Dec 22-23, zero holdout overlap)", flush=True)

    # Validation Fit (80/20 + embargo)
    Xm_tr = np.concatenate(s1_xm_tr + s2_xm_tr + [xm3], 0)
    ym_tr = np.concatenate(s1_ym_tr + s2_ym_tr + [ym3], 0)
    wm_tr = np.concatenate(s1_wm_tr + s2_wm_tr + [wm3], 0)
    Xm_va = np.concatenate(s1_xm_va + s2_xm_va + [xmv3], 0)
    ym_va = np.concatenate(s1_ym_va + s2_ym_va + [ymv3], 0)

    Xg_tr = np.concatenate(s1_xg_tr + s2_xg_tr + [xg3], 0)
    yg_tr = np.concatenate(s1_yg_tr + s2_yg_tr + [yg3], 0)
    wg_tr = np.concatenate(s1_wg_tr + s2_wg_tr + [wg3], 0)
    Xg_va = np.concatenate(s1_xg_va + s2_xg_va + [xgv3], 0)
    yg_va = np.concatenate(s1_yg_va + s2_yg_va + [ygv3], 0)

    val_cmd = BtcFaLgbmCommander(model_path="/tmp/_v7_val_tmp.pkl", playbook_txt_path="", anchor_path="")
    val_cmd.fit_decoupled_heads(Xm_tr, ym_tr, wm_tr, Xg_tr, yg_tr, wg_tr)
    mkt_pred_va = val_cmd.market_pb_model.predict(Xm_va[:, list(MARKET_ONLY_IDX)])
    mng_pred_va = val_cmd.manage_pb_model.predict(Xg_va[:, list(MANAGE_CLEAN_IDX)])
    mkt_acc = round(float(accuracy_score(ym_va, mkt_pred_va)), 4)
    mkt_f1 = round(float(f1_score(ym_va, mkt_pred_va, average="macro")), 4)
    mng_acc = round(float(accuracy_score(yg_va, mng_pred_va)), 4)
    mng_f1 = round(float(f1_score(yg_va, mng_pred_va, average="macro")), 4)
    print(
        f"[VAL OOS v7] MarketHead(51d) Acc={mkt_acc:.3f} MacroF1={mkt_f1:.3f} | "
        f"ManageHead(60d) Acc={mng_acc:.3f} MacroF1={mng_f1:.3f}",
        flush=True,
    )
    print(classification_report(yg_va, mng_pred_va, digits=3), flush=True)
    assert mkt_acc >= 0.45, f"MarketHead Acc too low: {mkt_acc}"

    # 5. Full-Corpus Fit (Zero-Forgetting: S1 + S2 + S3 + S4)
    rng_all = np.random.default_rng(2026)
    s1_xm_all, s1_ym_all, s1_wm_all, s1_xg_all, s1_yg_all, s1_pg_all, s1_wg_all = [], [], [], [], [], [], []
    for ep in (hist_tr + live_tr):
        xm, ym, wm, xg, yg, pg, wg = _sample_from_corpus_ep_v7(ep, rng_all, stride=7)
        s1_xm_all.append(xm); s1_ym_all.append(ym); s1_wm_all.append(wm)
        s1_xg_all.append(xg); s1_yg_all.append(yg); s1_pg_all.append(pg); s1_wg_all.append(wg)

    extra_m = [xm3_all] + ([xm4] if len(xm4) else [])
    extra_ym = [ym3_all] + ([ym4] if len(ym4) else [])
    extra_wm = [wm3_all] + ([wm4] if len(wm4) else [])
    extra_g = [xg3_all] + ([xg4] if len(xg4) else [])
    extra_yg = [yg3_all] + ([yg4] if len(yg4) else [])
    extra_pg = [pg3_all] + ([pg4] if len(pg4) else [])
    extra_wg = [wg3_all] + ([wg4] if len(wg4) else [])

    Xm_full = np.concatenate(s1_xm_all + s2_xm_all + extra_m, 0)
    ym_full = np.concatenate(s1_ym_all + s2_ym_all + extra_ym, 0)
    wm_full = np.concatenate(s1_wm_all + s2_wm_all + extra_wm, 0)

    Xg_full = np.concatenate(s1_xg_all + s2_xg_all + extra_g, 0)
    yg_full = np.concatenate(s1_yg_all + s2_yg_all + extra_yg, 0)
    pg_full = np.concatenate(s1_pg_all + s2_pg_all + extra_pg, 0)
    wg_full = np.concatenate(s1_wg_all + s2_wg_all + extra_wg, 0)

    # Zajos order-book mezők szigorú nullázása minden fejben
    Xm_full[:, list(NOISY_OB_IDX)] = 0.0
    Xg_full[:, list(NOISY_OB_IDX)] = 0.0
    X_compat = Xg_full.copy()

    cmd = BtcFaLgbmCommander(model_path=CAND_V7_PKL, playbook_txt_path=CAND_V7_TXT, anchor_path=CAND_V7_ANCHOR)
    fit_dec = cmd.fit_decoupled_heads(Xm_full, ym_full, wm_full, Xg_full, yg_full, wg_full)
    cmd.fit_from_arrays(
        X_compat, yg_full, pg_full, wg_full,
        train_meta={
            "mode": "V7_BATTLE_ACADEMY_ZERO_OB",
            "intel_dim": BTC_INTEL_DIM,
            "market_val_acc": mkt_acc,
            "market_val_macro_f1": mkt_f1,
            "manage_val_acc": mng_acc,
            "manage_val_macro_f1": mng_f1,
            "n_market": int(len(Xm_full)),
            "n_manage": int(len(Xg_full)),
            "s4_live_samples": int(len(xm4)),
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

    # X-Ray audit
    mkt_blocks = _block_gain_breakdown(cmd.market_feat_importance)
    mng_fi_sub = np.asarray(cmd.manage_pb_model.booster_.feature_importance(importance_type="gain"), dtype=np.float64)
    mng_fi_sub = mng_fi_sub / max(1e-12, mng_fi_sub.sum())
    mng_fi_full = np.zeros(BTC_INTEL_DIM, dtype=np.float64)
    for j, orig_i in enumerate(MANAGE_CLEAN_IDX):
        mng_fi_full[orig_i] = mng_fi_sub[j]
    mng_blocks = _block_gain_breakdown(mng_fi_full)

    assert mkt_blocks["Positions/PnL [25..33]"] == 0.0
    assert mkt_blocks["Noisy OB [58,59]"] == 0.0
    assert mng_blocks["Noisy OB [58,59]"] == 0.0

    report = {
        "candidate_pkl": CAND_V7_PKL,
        "market_val_acc": mkt_acc,
        "market_val_macro_f1": mkt_f1,
        "manage_val_acc": mng_acc,
        "manage_val_macro_f1": mng_f1,
        "n_market_full": int(len(Xm_full)),
        "n_manage_full": int(len(Xg_full)),
        "s4_live_samples": int(len(xm4)),
        "market_cls_dist": np.bincount(ym_full, minlength=6).tolist(),
        "manage_cls_dist": np.bincount(yg_full, minlength=6).tolist(),
        "market_blocks_gain_pct": mkt_blocks,
        "manage_blocks_gain_pct": mng_blocks,
        "market_top_features": fit_dec["market_top_features"],
        "holdout_excluded": sorted(HOLDOUT_SET),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(TRAIN_REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\n=== v7 BATTLE-ACADEMY X-RAY ===")
    print("  MarketHead Blocks (% gain):", mkt_blocks)
    print("  ManageHead Blocks (% gain):", mng_blocks)
    print("  Manage Class Dist {0..5}:", report["manage_cls_dist"])
    print(f"✅ Candidate saved: {CAND_V7_PKL} ({report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
