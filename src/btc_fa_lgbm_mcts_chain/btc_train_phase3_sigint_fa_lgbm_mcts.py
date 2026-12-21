#!/usr/bin/env python3
"""
btc_train_phase3_sigint_fa_lgbm_mcts.py
========================================
PHASE 3 SIGINT (90k+ sor) + 50/50 KORPUSZ ZERO-LEAKAGE ÚJRATANÍTÁS & HÁRMAS VAK OOS VIZSGA.

Szerep a parancsnoki láncban:
  [btc_50_50_corpus_fa_lgbm_mcts.npz] + [btc_nsa_sigint_leadlag_fa_lgbm_mcts.jsonl]
      ├──▶ Kauzális Jövő-Korrupció Audit (max_abs_diff == 0.0)
      ├──▶ 62-dim Fa-LGBM Parancsnok (52 bázis + 10 Phase 3 SIGINT/Global-Trend) + 62-dim Horgony
      └──▶ Hármas Vak OOS Tick-Aréna (EXAM_RAW + EXAM_LIVE + EXAM_SIGINT_LIVE_DEC14)
"""
import copy
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_fa_lgbm_mcts_chain.btc_l1_recon_intel_fa_lgbm_mcts import (
    BTC_INTEL_DIM,
    BTC_INTEL_FEATURES,
    build_btc_recon_intel,
    compute_btc_multi_horizon_intel,
)
from btc_fa_lgbm_mcts_chain.btc_l2_commander_fa_lgbm_mcts import (
    DEFAULT_ANCHOR_NPZ,
    DEFAULT_COMMANDER_PKL,
    DEFAULT_PLAYBOOK_TXT,
    DOCTRINE_PLAYBOOKS,
    BtcFaLgbmCommander,
    build_btc_doctrine_mask,
    detect_btc_global_trend,
)
from btc_fa_lgbm_mcts_chain.btc_l5_orchestrator_fa_lgbm_mcts import BtcFaLgbmMctsChain
from btc_fa_lgbm_mcts_chain.btc_train_exam_50_50_fa_lgbm_mcts import (
    CORPUS_IN_NPZ,
    USD_PER_PT_001,
    _ArenaCfg,
    _BtcArena5050Broker,
    _causal_inputs_from_corpus,
    _unpack_episodes,
)

SIGINT_JSONL = "/data/LGBM_copilot/logs/btc_nsa_sigint_leadlag_fa_lgbm_mcts.jsonl"
REPORT_OUT_JSON = "/data/LGBM_copilot/state/btc_fa_lgbm_mcts_phase3_sigint_exam_report.json"


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _compute_tiered_floor(peak_usd: float) -> float:
    """+$3 / +$8 / +$18 Lépcsős Csúcsvédelem tükör az OOS arénához."""
    pk = max(0.0, float(peak_usd))
    if pk >= 18.00:
        return round(max(16.50, pk - pk * 0.10), 2)
    if pk >= 8.00:
        return round(max(7.00, pk - min(1.50, pk * 0.15)), 2)
    if pk >= 3.00:
        return round(max(2.20, pk - min(1.00, pk * 0.22)), 2)
    return round(max(0.25, pk - max(0.30, pk * 0.25)), 2)


def _label_counterfactual_sample(
    intel: Any,
    b_cur: float,
    a_cur: float,
    b_fut: np.ndarray,
    a_fut: np.ndarray,
    atr: float,
    spr: float,
    sigint: Dict[str, Any],
) -> Tuple[int, List[float], float]:
    """Közös, szigorúan kauzális 60s kontrafaktuális Playbook & Offenzív paraméter címkéző."""
    ref_dir = intel.pilot_dir if (intel.wingman_mode and intel.pilot_dir != 0) else intel.signal_dir
    if ref_dir == 0:
        ref_dir = 1 if (b_fut[-1] - b_cur) >= 0 else -1

    pull_dist = 0.65 * atr
    ctr_dist = 1.15 * atr
    if ref_dir == 1:
        fav_end = (b_fut[-1] - a_cur) * 0.01
        max_fav = (float(np.max(b_fut)) - a_cur) * 0.01
        max_adv = max(0.0, (a_cur - float(np.min(b_fut))) * 0.01)
        lim_px = b_cur - pull_dist
        pull_hit = float(np.min(a_fut)) <= lim_px
        pull_pnl = ((b_fut[-1] - lim_px) * 0.01) if pull_hit else 0.0
        ctr_px = a_cur + ctr_dist
        ctr_hit = float(np.max(b_fut)) >= ctr_px
        ctr_pnl = ((ctr_px - a_fut[-1]) * 0.01) if ctr_hit else 0.0
    else:
        fav_end = (b_cur - a_fut[-1]) * 0.01
        max_fav = (b_cur - float(np.min(a_fut))) * 0.01
        max_adv = max(0.0, (float(np.max(a_fut)) - b_cur) * 0.01)
        lim_px = a_cur + pull_dist
        pull_hit = float(np.max(b_fut)) >= lim_px
        pull_pnl = ((lim_px - a_fut[-1]) * 0.01) if pull_hit else 0.0
        ctr_px = b_cur - ctr_dist
        ctr_hit = float(np.min(a_fut)) <= ctr_px
        ctr_pnl = ((b_fut[-1] - ctr_px) * 0.01) if ctr_hit else 0.0

    cur_net = intel.tot_pl
    fut_curve = cur_net + (intel.buy_lots - intel.sell_lots) * (b_fut - b_cur)
    cur_open_fut = float(fut_curve[-1])
    cur_dd_fut = max(0.0, cur_net - float(np.min(fut_curve)))
    n_open = intel.pilot_n + intel.bot_n
    one_atr_usd = max(0.15, 0.01 * atr)

    blitz_dir, _, basis_stable = detect_btc_global_trend(intel, sigint)
    scores = np.full(6, -1e9, dtype=np.float64)
    scores[0] = (cur_open_fut - 0.45 * cur_dd_fut) if n_open > 0 else 0.05
    if spr > max(35.0, 0.45 * atr) or (n_open == 0 and intel.alignment_score < 0.25 and blitz_dir == 0):
        scores[0] += 0.22

    if pull_hit:
        scores[1] = cur_open_fut + pull_pnl - 0.35 * cur_dd_fut + 0.06
    else:
        scores[1] = (cur_open_fut - 0.45 * cur_dd_fut) + (0.04 if abs(float(intel.vec34[0])) >= 0.45 else -0.02)

    if n_open > 0:
        scores[2] = cur_open_fut + 0.70 * ctr_pnl + 0.40 * pull_pnl - 0.32 * cur_dd_fut + (0.06 if intel.pilot_n > 0 else 0.0)
    else:
        scores[2] = 0.55 * ctr_pnl + 0.50 * pull_pnl - 0.06

    align_b = 0.14 if (intel.alignment_score >= 0.50 or blitz_dir != 0) else -0.18
    scores[3] = cur_open_fut + 1.12 * fav_end - 0.52 * (cur_dd_fut + max_adv) + align_b
    if blitz_dir != 0 and basis_stable and fav_end >= 0.25:
        scores[3] += 0.22
        scores[2] -= 0.30

    if n_open > 0 and (cur_net >= 0.25 * one_atr_usd or intel.peak_pl >= 0.75 * one_atr_usd):
        scores[4] = max(cur_net * 0.88, cur_open_fut * 0.72 + 0.28 * max_fav) + 0.14

    if n_open > 0 and cur_net <= -0.60 * one_atr_usd and cur_open_fut < cur_net - 0.35 * one_atr_usd:
        scores[5] = cur_net + 0.35 * (cur_net - cur_open_fut)

    dmask = build_btc_doctrine_mask(intel)
    masked_scores = np.where(dmask > 0, scores, -1e9)
    best_pb = int(np.argmax(masked_scores))
    sorted_sc = np.sort(masked_scores[dmask > 0])
    margin = float(sorted_sc[-1] - sorted_sc[-2]) if len(sorted_sc) >= 2 else 0.12
    weight = float(np.clip(1.0 + 1.8 * margin, 0.8, 3.5))

    is_strong_wave = bool(
        best_pb in (3, 4)
        and blitz_dir != 0
        and basis_stable
    )
    tgt_u = 5.0 if is_strong_wave else (3.0 if best_pb in (3, 4) else (1.5 if best_pb == 1 else (2.0 if best_pb == 2 else 1.0)))
    trp_u = 0.0 if is_strong_wave else (2.0 if best_pb in (2, 5) else (1.0 if best_pb in (1, 3) else 0.0))
    sm_u = 2.0 if is_strong_wave else (0.0 if best_pb in (0, 5) else (1.5 if best_pb in (1, 3) else 1.0))
    dist_m = 0.85 if best_pb == 3 else (1.35 if best_pb in (2, 5) else 1.10)
    pat_v = 0.80 if is_strong_wave else (0.72 if best_pb in (3, 4) else (0.35 if best_pb == 5 else 0.55))

    return best_pb, [tgt_u, trp_u, sm_u, dist_m, pat_v], weight


def _sample_corpus_episode_62(
    ep: Dict[str, Any],
    rng: np.random.Generator,
    stride: int = 8,
    spread_stress_max: float = 4.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    b, a = ep["bid"], ep["ask"]
    n = len(b)
    horizon = 60
    X_l, y_pb_l, y_par_l, w_l = [], [], [], []
    no_sigint = {"fresh": False}

    for k in range(70, n - horizon - 2, stride):
        sp_add = float(rng.uniform(0.0, spread_stress_max))
        inp = _causal_inputs_from_corpus(ep, k, spread_add=sp_add)
        atr = inp["atr_m1"]
        spr = inp["ask"] - inp["bid"]
        b_fut = b[k + 1 : k + horizon + 1]
        a_fut = a[k + 1 : k + horizon + 1] + sp_add

        rec_pos_cnt = int(ep["pos_count"][k])
        rec_dir = int(ep["lot_dir"][k])
        positions: List[dict] = []
        bot_tix = set()
        peak_pl = 0.0
        wingman_flag = False
        tk_id = 1

        if rec_pos_cnt > 0 and rec_dir != 0 and rng.random() < 0.70:
            wingman_flag = True
            n_p = min(4, rec_pos_cnt)
            tot_l = max(0.01 * n_p, float(ep["total_lots"][k]))
            lot_each = round(max(0.01, tot_l / n_p), 2)
            pnl_each = float(ep["floating_pl"][k]) / n_p
            for _ in range(n_p):
                positions.append({
                    "ticket": tk_id,
                    "type": "BUY" if rec_dir == 1 else "SELL",
                    "price": inp["bid"] - (pnl_each / lot_each) if rec_dir == 1 else inp["ask"] + (pnl_each / lot_each),
                    "lot": lot_each,
                    "pnl_usd": pnl_each,
                    "open_ts": inp["now_ts"] - float(rng.uniform(20, 200)),
                })
                tk_id += 1
            peak_pl = max(0.0, float(ep["floating_pl"][k]) + float(rng.uniform(0.0, 0.7)))
        else:
            scen = float(rng.random())
            if scen < 0.42:
                pass
            elif scen < 0.72:
                wingman_flag = True
                p_dir = 1 if rng.random() < 0.5 else -1
                n_p = int(rng.integers(1, 4))
                for _ in range(n_p):
                    off = float(rng.uniform(-1.5, 1.4)) * atr
                    epx = inp["bid"] - off if p_dir == 1 else inp["ask"] + off
                    pnl_u = ((inp["bid"] - epx) if p_dir == 1 else (epx - inp["ask"])) * 0.01
                    positions.append({
                        "ticket": tk_id, "type": "BUY" if p_dir == 1 else "SELL",
                        "price": epx, "lot": 0.01, "pnl_usd": pnl_u,
                        "open_ts": inp["now_ts"] - float(rng.uniform(15, 220)),
                    })
                    tk_id += 1
                peak_pl = max(0.0, sum(x["pnl_usd"] for x in positions) + float(rng.uniform(0.0, 0.8)))
            else:
                b_dir = 1 if rng.random() < 0.5 else -1
                n_b = int(rng.integers(1, 4))
                for _ in range(n_b):
                    off = float(rng.uniform(-1.5, 1.5)) * atr
                    epx = inp["bid"] - off if b_dir == 1 else inp["ask"] + off
                    pnl_u = ((inp["bid"] - epx) if b_dir == 1 else (epx - inp["ask"])) * 0.01
                    positions.append({
                        "ticket": tk_id, "type": "BUY" if b_dir == 1 else "SELL",
                        "price": epx, "lot": 0.01, "pnl_usd": pnl_u,
                        "open_ts": inp["now_ts"] - float(rng.uniform(20, 220)),
                    })
                    bot_tix.add(tk_id)
                    tk_id += 1
                peak_pl = max(0.0, sum(x["pnl_usd"] for x in positions) + float(rng.uniform(0.0, 0.9)))

        intel = build_btc_recon_intel(
            **inp,
            lot_unit=0.01,
            live_positions=positions,
            live_pendings=[],
            bot_opened_tickets=bot_tix,
            copilot_pending_tickets=set(),
            peak_pl=peak_pl,
            wingman_mode=wingman_flag,
            autonomous_allowed=True,
            sigint=no_sigint,
        )
        pb, pars, w = _label_counterfactual_sample(intel, float(b[k]), float(a[k]), b_fut, a_fut, atr, spr, no_sigint)
        X_l.append(intel.vec34)
        y_pb_l.append(pb)
        y_par_l.append(pars)
        w_l.append(w)

    return (
        np.asarray(X_l, dtype=np.float32),
        np.asarray(y_pb_l, dtype=np.int64),
        np.asarray(y_par_l, dtype=np.float32),
        np.asarray(w_l, dtype=np.float32),
    )


def load_sigint_rows(path: str = SIGINT_JSONL) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                d = json.loads(ln)
                if (
                    float(d.get("ic_mid", 0.0) or 0.0) > 0.0
                    and float(d.get("futures_mid", 0.0) or 0.0) > 0.0
                    and int(d.get("exchanges_live", 0) or 0) >= 1
                ):
                    rows.append(d)
            except Exception:
                continue
    rows.sort(key=lambda r: float(r["ts"]))
    return rows


class CausalSigintStream:
    """Szigorúan kauzális SIGINT + 1m gyertya jellemző-számító (csak ts <= t_k adatokból)."""

    def __init__(self, rows: List[Dict[str, Any]], engine_cache: Optional[Dict[str, np.ndarray]] = None):
        self.rows = rows
        self.n = len(rows)
        self.engine_cache = engine_cache
        if engine_cache is not None and len(engine_cache.get("eval_ts", ())) > 0:
            self._ec_eval_ts = np.asarray(engine_cache["eval_ts"], dtype=np.float64)
            self._ec_mat = np.asarray(engine_cache["engine_mat"], dtype=np.float32)
            self._ec_ts = np.asarray(engine_cache["ts"], dtype=np.float64)
            self._ec_fd = np.asarray(engine_cache["flow_delta"], dtype=np.float32)
            self._ec_fm = np.asarray(engine_cache["flow_mfi"], dtype=np.float32)
            self._ec_dc = np.asarray(engine_cache["df_curve"], dtype=np.float32)
            self._ec_mc = np.asarray(engine_cache["macd_hist"], dtype=np.float32)
        else:
            self._ec_eval_ts = None
            self._ec_mat = None
            self._ec_ts = None
            self._ec_fd = None
            self._ec_fm = None
            self._ec_dc = None
            self._ec_mc = None
        self.ts = np.array([float(r["ts"]) for r in rows], dtype=np.float64)
        self.ic_mid = np.array([float(r["ic_mid"]) for r in rows], dtype=np.float64)
        self.ic_spr = np.array([max(0.5, float(r.get("ic_spread", 5.0) or 5.0)) for r in rows], dtype=np.float64)
        self.ic_bid = np.array(
            [float(r.get("ic_bid") or (self.ic_mid[i] - 0.5 * self.ic_spr[i])) for i, r in enumerate(rows)],
            dtype=np.float64,
        )
        self.ic_ask = np.array(
            [float(r.get("ic_ask") or (self.ic_mid[i] + 0.5 * self.ic_spr[i])) for i, r in enumerate(rows)],
            dtype=np.float64,
        )
        self.fut_mid = np.array([float(r["futures_mid"]) for r in rows], dtype=np.float64)
        self.basis = np.array([float(r.get("basis_usd", 0.0) or 0.0) for r in rows], dtype=np.float64)

        # Előre felépített ZÁRT 1-perces gyertyák (szigorúan lezárt percek, a futó percet k-nál külön számoljuk!)
        self.closed_bar_end: List[float] = []
        self.closed_h: List[float] = []
        self.closed_l: List[float] = []
        self.closed_c: List[float] = []
        if self.n > 0:
            cur_min = int(self.ts[0] // 60.0)
            hi = self.ic_mid[0]
            lo = self.ic_mid[0]
            cl = self.ic_mid[0]
            for i in range(self.n):
                m = int(self.ts[i] // 60.0)
                px = self.ic_mid[i]
                if m != cur_min:
                    self.closed_bar_end.append(float((cur_min + 1) * 60))
                    self.closed_h.append(hi)
                    self.closed_l.append(lo)
                    self.closed_c.append(cl)
                    cur_min = m
                    hi, lo, cl = px, px, px
                else:
                    if px > hi:
                        hi = px
                    if px < lo:
                        lo = px
                    cl = px
        self.cb_end = np.asarray(self.closed_bar_end, dtype=np.float64)
        self.cb_h = np.asarray(self.closed_h, dtype=np.float64)
        self.cb_l = np.asarray(self.closed_l, dtype=np.float64)
        self.cb_c = np.asarray(self.closed_c, dtype=np.float64)
        self._mh_cache: Dict[Tuple[int, int], Dict[str, float]] = {}

    def build_causal_inputs(self, k: int, spread_add: float = 0.0) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Kizárólag idx <= k sorokból állítja elő az L1 és SIGINT bemeneteket (zéró jövőszivárgás!)."""
        t_k = float(self.ts[k])
        bid = float(self.ic_bid[k])
        ask = float(self.ic_ask[k]) + float(spread_add)
        mid = 0.5 * (bid + ask)
        r = self.rows[k]

        def _idx_ago(sec: float) -> int:
            idx = int(np.searchsorted(self.ts[: k + 1], t_k - sec, side="right")) - 1
            return max(0, min(k, idx))

        i5 = _idx_ago(5.0)
        i15 = _idx_ago(15.0)
        i60 = _idx_ago(60.0)
        i300 = _idx_ago(300.0)
        i900 = _idx_ago(900.0)
        i1200 = _idx_ago(1200.0)

        r_15s = float(self.ic_bid[k] - self.ic_bid[i15])
        r_1m = float(self.ic_bid[k] - self.ic_bid[i60])
        r_5m = float(self.ic_bid[k] - self.ic_bid[i300])
        r_15m = float(self.ic_bid[k] - self.ic_bid[i900])
        dt_v = max(1.0, float(t_k - self.ts[i5]))
        cur_v = float(self.ic_bid[k] - self.ic_bid[i5]) / dt_v

        win_b = self.ic_bid[max(0, k - 60) : k + 1]
        sigma = float(np.std(np.diff(win_b))) if len(win_b) >= 6 else 5.0

        # Kauzális lezárt gyertyák t_k-ig + aktuális félkész perc
        n_cb = int(np.searchsorted(self.cb_end, t_k, side="right"))
        cur_min_start = float(int(t_k // 60.0) * 60)
        i_cur_m = int(np.searchsorted(self.ts[: k + 1], cur_min_start, side="left"))
        cur_h = float(np.max(self.ic_mid[i_cur_m : k + 1]))
        cur_l = float(np.min(self.ic_mid[i_cur_m : k + 1]))
        cur_c = float(self.ic_mid[k])

        if n_cb > 0:
            h_arr = np.append(self.cb_h[max(0, n_cb - 10079) : n_cb], cur_h)
            l_arr = np.append(self.cb_l[max(0, n_cb - 10079) : n_cb], cur_l)
            c_arr = np.append(self.cb_c[max(0, n_cb - 10079) : n_cb], cur_c)
        else:
            h_arr = np.array([cur_h], dtype=np.float64)
            l_arr = np.array([cur_l], dtype=np.float64)
            c_arr = np.array([cur_c], dtype=np.float64)

        tr_recent = np.maximum(10.0, h_arr[-min(14, len(h_arr)) :] - l_arr[-min(14, len(l_arr)) :])
        atr_m1 = max(15.0, float(np.mean(tr_recent)))
        mh_key = (n_cb, int(t_k // 15.0))
        mh_dict = self._mh_cache.get(mh_key)
        if mh_dict is None:
            mh_dict = compute_btc_multi_horizon_intel((h_arr, l_arr, c_arr), mid, atr_m1=atr_m1)
            self._mh_cache[mh_key] = mh_dict

        box_lo = float(np.min(self.ic_mid[i1200 : k + 1]))
        box_hi = float(np.max(self.ic_mid[i1200 : k + 1]))
        if box_hi - box_lo < 0.8 * atr_m1:
            box_lo = min(box_lo, mid - 0.5 * atr_m1)
            box_hi = max(box_hi, mid + 0.5 * atr_m1)

        mtf_signed = _clamp(0.50 * math.tanh(r_5m / max(20.0, 2.0 * atr_m1)) + 0.50 * math.tanh(r_15m / max(35.0, 3.5 * atr_m1)), -1.0, 1.0)
        mtf_bias = "BULLISH" if mtf_signed > 0.12 else ("BEARISH" if mtf_signed < -0.12 else "NEUTRAL")

        obi5 = float(r.get("obi_5", 0.0) or 0.0)
        obi10 = float(r.get("obi_10", 0.0) or 0.0)
        wskew = float(r.get("wall_skew", 0.0) or 0.0)
        dpull = float(r.get("depth_pull_delta", 0.0) or 0.0)
        cvd15 = float(r.get("cvd_15s_btc", 0.0) or 0.0)
        liq30 = float(r.get("liq_net_30s_usd", 0.0) or 0.0)
        bas_d5 = float(r.get("basis_delta_5s", 0.0) or 0.0)

        # Kauzális 60s/300s futures hozam és 5m gördülő bázis-eltérés
        fut_r5 = float(r.get("fut_ret_5s", self.fut_mid[k] - self.fut_mid[i5]) or 0.0)
        fut_r15 = float(r.get("fut_ret_15s", self.fut_mid[k] - self.fut_mid[i15]) or 0.0)
        fut_r60 = float(self.fut_mid[k] - self.fut_mid[i60]) if (t_k - self.ts[0]) >= 55.0 else 0.0
        fut_r300 = float(self.fut_mid[k] - self.fut_mid[i300]) if (t_k - self.ts[0]) >= 280.0 else 0.0

        bas_med_5m = float(np.median(self.basis[i300 : k + 1]))
        bas_dev = float(self.basis[k] - bas_med_5m)
        bas_stable = bool(abs(bas_dev) < 15.0 and abs(bas_d5) < 15.0)

        short_lead = _clamp(0.42 * math.tanh(bas_d5 / 4.0) + 0.30 * obi5 + 0.18 * wskew + 0.10 * dpull, -1.0, 1.0)
        ex_fade = _clamp(-0.45 * math.tanh(cvd15 / 12.0) - 0.35 * math.tanh(fut_r15 / 25.0) + 0.20 * math.tanh(liq30 / 150000.0), -1.0, 1.0)
        gtrend = _clamp((0.45 * math.tanh(fut_r60 / 35.0) + 0.55 * math.tanh(fut_r300 / 85.0)) * (1.0 if bas_stable else 0.25), -1.0, 1.0)

        sigint = {
            "fresh": True,
            "exchanges_live": int(r.get("exchanges_live", 3) or 3),
            "basis_usd": round(float(self.basis[k]), 2),
            "basis_delta_5s": round(bas_d5, 2),
            "basis_dev_usd": round(bas_dev, 2),
            "basis_stable": bas_stable,
            "fut_ret_5s": round(fut_r5, 2),
            "fut_ret_15s": round(fut_r15, 2),
            "fut_ret_60s": round(fut_r60, 2),
            "fut_ret_300s": round(fut_r300, 2),
            "obi_5": round(obi5, 4),
            "obi_10": round(obi10, 4),
            "wall_skew": round(wskew, 4),
            "depth_pull_delta": round(dpull, 4),
            "cvd_15s_btc": round(cvd15, 3),
            "liq_net_30s_usd": round(liq30, 1),
            "sigint_score": round(float(r.get("sigint_score", 0.0) or 0.0), 4),
            "short_lead_signal": round(short_lead, 4),
            "exhaustion_fade_signal": round(ex_fade, 4),
            "global_trend_score": round(gtrend, 4),
            "bait_threat_dir": 1 if bas_d5 >= 3.5 else (-1 if bas_d5 <= -3.5 else 0),
            "age_s": 0.5,
        }

        smc_ctx_out = {"box_low": box_lo, "box_high": box_hi, "atr": atr_m1, "zone_imb": 0.0, "sweep_dir": 0.0}
        smc_bias_out = "NEUTRAL"
        polars_out: Optional[Dict[str, Any]] = None
        state_out: Optional[Dict[str, Any]] = None
        tcn_out: Optional[Dict[str, Any]] = None
        mtf_out = {"bias": mtf_bias, "strength": abs(mtf_signed)}
        ind_out: Optional[Dict[str, Any]] = None
        hmm_out: Optional[Dict[str, Any]] = None

        if self._ec_eval_ts is not None:
            e_idx = int(np.searchsorted(self._ec_eval_ts, t_k, side="right")) - 1
            if e_idx >= 0:
                em = self._ec_mat[e_idx]
                atr_m1 = max(15.0, float(em[13]))
                smc_ctx_out = {
                    "box_low": float(em[0]),
                    "box_high": float(em[1]),
                    "atr": atr_m1,
                    "zone_imb": float(em[7]),
                    "sweep_dir": float(em[8]),
                }
                smc_bias_out = "BULLISH" if em[2] > 0.5 else ("BEARISH" if em[2] < -0.5 else "NEUTRAL")
                pol_sig = "BUY" if em[3] > 0.5 else ("SELL" if em[3] < -0.5 else "WAIT")
                st_dir = "LONG" if em[5] > 0.5 else ("SHORT" if em[5] < -0.5 else "WAIT")
                polars_out = {"signal": pol_sig, "confidence": float(em[4])}
                state_out = {"direction": st_dir, "probability": float(em[6])}
                t_pl, t_ps, t_pn = float(em[10]), float(em[11]), float(em[12])
                t_cons = "BUY" if (t_pl - t_ps) >= 0.06 else ("SELL" if (t_ps - t_pl) >= 0.06 else "HOLD")
                tcn_out = {
                    "p_long": t_pl,
                    "p_short": t_ps,
                    "p_noise": t_pn,
                    "consensus": t_cons,
                    "ts": t_k,
                }
                mtf_e_b = "BULLISH" if em[9] > 0.12 else ("BEARISH" if em[9] < -0.12 else "NEUTRAL")
                mtf_out = {"bias": mtf_e_b, "strength": float(abs(em[9]))}
                hmm_out = {
                    "score": float(em[14]),
                    "entropy": float(em[15]),
                    "kl": float(em[16]),
                    "surprise": float(em[17]),
                    "dq_speed": float(em[18]),
                    "ret1": float(em[19]),
                    "ts": t_k,
                }
            if self._ec_ts is not None and len(self._ec_ts) > 0:
                i_ind = int(np.searchsorted(self._ec_ts, t_k, side="right")) - 1
                if i_ind >= 0 and abs(float(self._ec_ts[i_ind]) - t_k) <= 5.0:
                    ind_out = {
                        "ind_delta": float(self._ec_fd[i_ind]),
                        "ind_pulse": float(self._ec_dc[i_ind]),
                        "ind_macd": float(self._ec_mc[i_ind]),
                        "ind_mfi": float(self._ec_fm[i_ind]),
                    }

        inp = {
            "bid": bid,
            "ask": ask,
            "atr_m1": atr_m1,
            "sigma": max(1.0, sigma),
            "cur_v": cur_v,
            "r_15s": r_15s,
            "r_1m": r_1m,
            "ema_rtt_sec": 0.55,
            "smc_ctx": smc_ctx_out,
            "smc_bias": smc_bias_out,
            "polars_pred": polars_out,
            "state_pred": state_out,
            "tra_tcn": tcn_out,
            "mtf_drift": mtf_out,
            "live_indicators": ind_out,
            "live_hmm": hmm_out,
            "multi_horizon": mh_dict,
            "now_ts": t_k,
        }
        return inp, sigint


def run_causality_audit(stream: CausalSigintStream) -> float:
    """Szigorú Jövő-Korrupció Audit: minden k utáni adat +$5000-rel elrontva sem változtathatja meg a k-beli vektort!"""
    k_test = max(100, min(stream.n - 100, stream.n // 2))
    inp_c, sig_c = stream.build_causal_inputs(k_test)
    intel_c = build_btc_recon_intel(**inp_c, sigint=sig_c)

    corrupt_rows = copy.deepcopy(stream.rows)
    for j in range(k_test + 1, len(corrupt_rows)):
        for fld in ("ic_bid", "ic_ask", "ic_mid", "futures_mid", "basis_usd"):
            if fld in corrupt_rows[j]:
                corrupt_rows[j][fld] = float(corrupt_rows[j][fld]) + 5000.0
        for fld in ("obi_5", "obi_10", "wall_skew", "cvd_15s_btc"):
            if fld in corrupt_rows[j]:
                corrupt_rows[j][fld] = -99.0
    corrupt_stream = CausalSigintStream(corrupt_rows, engine_cache=stream.engine_cache)
    inp_x, sig_x = corrupt_stream.build_causal_inputs(k_test)
    intel_x = build_btc_recon_intel(**inp_x, sigint=sig_x)

    max_diff = float(np.max(np.abs(intel_c.vec34 - intel_x.vec34)))
    assert max_diff <= 1e-9, f"JÖVŐSZIVÁRGÁS ÉSZLELVE: max_abs_diff={max_diff}"
    return max_diff


def sample_sigint_dataset(
    stream: CausalSigintStream,
    idx_start: int,
    idx_end: int,
    rng_seed: int = 42,
    stride: int = 20,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(rng_seed)
    horizon_sec = 60.0
    X_l, y_pb_l, y_par_l, w_l = [], [], [], []
    start_k = max(650, idx_start)
    end_k = min(stream.n - 150, idx_end)

    for k in range(start_k, end_k, stride):
        t_k = float(stream.ts[k])
        k_fut_end = int(np.searchsorted(stream.ts, t_k + horizon_sec, side="right")) - 1
        if k_fut_end <= k + 5 or k_fut_end >= stream.n:
            continue
        sp_add = float(rng.uniform(0.0, 3.0))
        inp, sigint = stream.build_causal_inputs(k, spread_add=sp_add)
        atr = inp["atr_m1"]
        spr = inp["ask"] - inp["bid"]
        b_fut = stream.ic_bid[k + 1 : k_fut_end + 1]
        a_fut = stream.ic_ask[k + 1 : k_fut_end + 1] + sp_add

        positions: List[dict] = []
        bot_tix = set()
        peak_pl = 0.0
        wingman_flag = False
        scen = float(rng.random())
        if scen < 0.45:
            pass
        elif scen < 0.70:
            wingman_flag = True
            p_dir = 1 if rng.random() < 0.5 else -1
            for tk_i in range(1, int(rng.integers(2, 4))):
                off = float(rng.uniform(-1.3, 1.3)) * atr
                epx = inp["bid"] - off if p_dir == 1 else inp["ask"] + off
                pnl_u = ((inp["bid"] - epx) if p_dir == 1 else (epx - inp["ask"])) * 0.01
                positions.append({
                    "ticket": tk_i, "type": "BUY" if p_dir == 1 else "SELL",
                    "price": epx, "lot": 0.01, "pnl_usd": pnl_u,
                    "open_ts": t_k - float(rng.uniform(15, 220)),
                })
            peak_pl = max(0.0, sum(x["pnl_usd"] for x in positions) + float(rng.uniform(0.0, 0.8)))
        else:
            b_dir = 1 if rng.random() < 0.5 else -1
            for tk_i in range(1, int(rng.integers(2, 4))):
                off = float(rng.uniform(-1.3, 1.3)) * atr
                epx = inp["bid"] - off if b_dir == 1 else inp["ask"] + off
                pnl_u = ((inp["bid"] - epx) if b_dir == 1 else (epx - inp["ask"])) * 0.01
                positions.append({
                    "ticket": tk_i, "type": "BUY" if b_dir == 1 else "SELL",
                    "price": epx, "lot": 0.01, "pnl_usd": pnl_u,
                    "open_ts": t_k - float(rng.uniform(15, 220)),
                })
                bot_tix.add(tk_i)
            peak_pl = max(0.0, sum(x["pnl_usd"] for x in positions) + float(rng.uniform(0.0, 0.9)))

        intel = build_btc_recon_intel(
            **inp,
            lot_unit=0.01,
            live_positions=positions,
            live_pendings=[],
            bot_opened_tickets=bot_tix,
            copilot_pending_tickets=set(),
            peak_pl=peak_pl,
            wingman_mode=wingman_flag,
            autonomous_allowed=True,
            sigint=sigint,
        )
        pb, pars, w = _label_counterfactual_sample(intel, float(stream.ic_bid[k]), float(stream.ic_ask[k]), b_fut, a_fut, atr, spr, sigint)
        X_l.append(intel.vec34)
        y_pb_l.append(pb)
        y_par_l.append(pars)
        w_l.append(w)

    return (
        np.asarray(X_l, dtype=np.float32),
        np.asarray(y_pb_l, dtype=np.int64),
        np.asarray(y_par_l, dtype=np.float32),
        np.asarray(w_l, dtype=np.float32),
    )


def _run_corpus_blind_suite_62(
    episodes: List[Dict[str, Any]],
    chain: BtcFaLgbmMctsChain,
    wingman_mode: bool,
    autonomous_allowed: bool,
    force_fallback: bool,
    simulate_pilot: bool,
    pilot_only: bool = False,
) -> Dict[str, Any]:
    cfg = _ArenaCfg(wingman_mode=wingman_mode, btc_wingman_autonomous=autonomous_allowed, max_pos=10)
    ep_results = []
    l2_lats, l3_lats = [], []
    pb_counts = {pb: 0 for pb in DOCTRINE_PLAYBOOKS}
    no_sig = {"fresh": False}

    for ep in episodes:
        brk = _BtcArena5050Broker()
        b_arr, a_arr, t_arr = ep["bid"], ep["ask"], ep["t"]
        peak_float = 0.0
        trail_active = False
        trail_start_realized = 0.0
        pilot_entered_steps = set()

        chain.unit_spearhead.last_exec_ts = 0.0
        chain.unit_ambush.last_place_ts = 0.0
        chain.unit_ambush.last_pull_ts = 0.0
        chain.unit_ambush.last_clean_ts = 0.0
        chain.unit_flank.last_trap_ts = 0.0
        chain.unit_flank.last_prune_ts = 0.0
        chain.unit_flank.last_hard_cut_ts = 0.0
        chain.unit_flank.last_hard_cut_dir = 0
        chain.unit_harvest.last_close_ts = 0.0
        chain.unit_harvest.be_protected_tks.clear()
        chain.unit_harvest.last_sl_by_tk.clear()

        for k in range(70, len(b_arr) - 1, 2):
            now_t = float(t_arr[k])
            lat_s = max(0.20, float(ep["ping_ms"][k]) / 1000.0)
            _, float_pl, bot_float_pl = brk.step_market(float(b_arr[k]), float(a_arr[k]), now_t)
            if not brk.positions:
                peak_float = 0.0
                trail_active = False
                trail_start_realized = brk.realized
            else:
                eff_pl = float_pl + (max(0.0, brk.realized - trail_start_realized) if trail_active else 0.0)
                peak_float = max(peak_float, eff_pl)

            if simulate_pilot and k in (70, 380, 780) and k not in pilot_entered_steps and len(brk.positions) < 5:
                inp_p = _causal_inputs_from_corpus(ep, k)
                p_op = "MARKET_SELL" if inp_p["r_1m"] < 0 else "MARKET_BUY"
                brk.enqueue(f"{p_op}|0.01", now_t, latency_sec=lat_s, is_bot=False)
                pilot_entered_steps.add(k)

            if pilot_only:
                continue

            inp = _causal_inputs_from_corpus(ep, k)
            res = chain.step(
                **inp,
                lot_unit=0.01,
                live_positions=brk.positions,
                live_pendings=brk.pendings,
                bot_opened_tickets=brk.bot_tickets,
                copilot_pending_tickets=brk.cp_pend_tickets,
                peak_pl=peak_float,
                cfg=cfg,
                n_rollouts=64,
                force_fallback=force_fallback,
                sigint=no_sig,
            )
            l2_lats.append(float(res["cmd_out"]["latency_ms"]))
            l3_lats.append(float(res["mcts_plan"]["latency_ms"]))
            pb_counts[res["cmd_out"]["playbook"]] += 1
            for c in res["commands"]:
                brk.enqueue(c, now_t, latency_sec=lat_s, is_bot=True)

            if wingman_mode:
                if brk.bot_tickets and bot_float_pl >= 0.90:
                    brk.close_bot_only()
            else:
                if brk.positions:
                    blitz_on = int(res["cmd_out"].get("blitz_trend_dir", 0) or 0) != 0
                    if not trail_active and (not blitz_on) and float_pl >= 0.90 and float_pl < 3.00:
                        brk.close_all()
                        peak_float = 0.0
                        trail_active = False
                    elif not trail_active and (float_pl >= 3.00 or (blitz_on and float_pl >= 0.90)):
                        trail_active = True
                        trail_start_realized = brk.realized
                        peak_float = float_pl
                    elif trail_active:
                        eff_pl = float_pl + max(0.0, brk.realized - trail_start_realized)
                        if eff_pl <= _compute_tiered_floor(peak_float) and float_pl > 0.0:
                            brk.close_all()
                            peak_float = 0.0
                            trail_active = False

        brk.step_market(float(b_arr[-1]), float(a_arr[-1]), float(t_arr[-1]))
        brk.close_all()
        ep_results.append({
            "id": ep["id"],
            "regime": ep["regime"],
            "pnl": round(brk.realized, 3),
            "max_dd": round(brk.max_dd, 3),
            "trades": brk.trades,
        })

    return {
        "total_pnl": round(sum(r["pnl"] for r in ep_results), 3),
        "mean_dd": round(float(np.mean([r["max_dd"] for r in ep_results])), 3),
        "max_dd": round(max(r["max_dd"] for r in ep_results), 3),
        "win_eps": f"{sum(1 for r in ep_results if r['pnl'] >= 0.0)}/{len(ep_results)}",
        "trades": sum(r["trades"] for r in ep_results),
        "l2_mean_ms": round(float(np.mean(l2_lats)), 3) if l2_lats else 0.0,
        "l3_mean_ms": round(float(np.mean(l3_lats)), 3) if l3_lats else 0.0,
        "playbook_dist": pb_counts,
        "episodes": ep_results,
    }


def _run_sigint_blind_suite(
    stream: CausalSigintStream,
    exam_start_idx: int,
    chain: BtcFaLgbmMctsChain,
    wingman_mode: bool,
    autonomous_allowed: bool,
    force_fallback: bool,
    simulate_pilot: bool,
    pilot_only: bool = False,
) -> Dict[str, Any]:
    """Embargózott élő SIGINT epizódok (~45 perces szeletek) vak tick-aréna vizsgája."""
    cfg = _ArenaCfg(wingman_mode=wingman_mode, btc_wingman_autonomous=autonomous_allowed, max_pos=10)
    t_s = stream.ts[exam_start_idx:]
    slices: List[Tuple[int, int]] = []
    cur_s = exam_start_idx
    t0_s = float(stream.ts[cur_s])
    for i in range(exam_start_idx, stream.n):
        if (stream.ts[i] - t0_s) >= 2700.0:
            if (i - cur_s) >= 300:
                slices.append((cur_s, i))
            cur_s = i
            t0_s = float(stream.ts[i])
    if (stream.n - cur_s) >= 300:
        slices.append((cur_s, stream.n))
    if len(slices) > 6:
        step_s = max(1, len(slices) // 6)
        slices = slices[::step_s][:6]

    ep_results = []
    l2_lats, l3_lats = [], []
    pb_counts = {pb: 0 for pb in DOCTRINE_PLAYBOOKS}

    for ep_id, (i_lo, i_hi) in enumerate(slices):
        brk = _BtcArena5050Broker()
        peak_float = 0.0
        trail_active = False
        trail_start_realized = 0.0
        pilot_steps = set()

        chain.unit_spearhead.last_exec_ts = 0.0
        chain.unit_ambush.last_place_ts = 0.0
        chain.unit_ambush.last_pull_ts = 0.0
        chain.unit_ambush.last_clean_ts = 0.0
        chain.unit_flank.last_trap_ts = 0.0
        chain.unit_flank.last_prune_ts = 0.0
        chain.unit_flank.last_hard_cut_ts = 0.0
        chain.unit_flank.last_hard_cut_dir = 0
        chain.unit_harvest.last_close_ts = 0.0
        chain.unit_harvest.be_protected_tks.clear()
        chain.unit_harvest.last_sl_by_tk.clear()

        span = max(1, i_hi - i_lo)
        p_marks = {i_lo + 20, i_lo + span // 3, i_lo + (2 * span) // 3}
        for k in range(i_lo + 10, i_hi - 1, 2):
            now_t = float(stream.ts[k])
            b_k = float(stream.ic_bid[k])
            a_k = float(stream.ic_ask[k])
            _, float_pl, bot_float_pl = brk.step_market(b_k, a_k, now_t)
            if not brk.positions:
                peak_float = 0.0
                trail_active = False
                trail_start_realized = brk.realized
            else:
                eff_pl = float_pl + (max(0.0, brk.realized - trail_start_realized) if trail_active else 0.0)
                peak_float = max(peak_float, eff_pl)

            if simulate_pilot and k in p_marks and k not in pilot_steps and len(brk.positions) < 5:
                inp_p, _ = stream.build_causal_inputs(k)
                p_op = "MARKET_SELL" if inp_p["r_1m"] < 0 else "MARKET_BUY"
                brk.enqueue(f"{p_op}|0.01", now_t, latency_sec=0.55, is_bot=False)
                pilot_steps.add(k)

            if pilot_only:
                continue

            inp, sig_k = stream.build_causal_inputs(k)
            res = chain.step(
                **inp,
                lot_unit=0.01,
                live_positions=brk.positions,
                live_pendings=brk.pendings,
                bot_opened_tickets=brk.bot_tickets,
                copilot_pending_tickets=brk.cp_pend_tickets,
                peak_pl=peak_float,
                cfg=cfg,
                n_rollouts=64,
                force_fallback=force_fallback,
                sigint=sig_k,
            )
            l2_lats.append(float(res["cmd_out"]["latency_ms"]))
            l3_lats.append(float(res["mcts_plan"]["latency_ms"]))
            pb_counts[res["cmd_out"]["playbook"]] += 1
            for c in res["commands"]:
                brk.enqueue(c, now_t, latency_sec=0.55, is_bot=True)

            if wingman_mode:
                if brk.bot_tickets and bot_float_pl >= 0.90:
                    brk.close_bot_only()
            else:
                if brk.positions:
                    blitz_on = int(res["cmd_out"].get("blitz_trend_dir", 0) or 0) != 0
                    if not trail_active and (not blitz_on) and float_pl >= 0.90 and float_pl < 3.00:
                        brk.close_all()
                        peak_float = 0.0
                        trail_active = False
                    elif not trail_active and (float_pl >= 3.00 or (blitz_on and float_pl >= 0.90)):
                        trail_active = True
                        trail_start_realized = brk.realized
                        peak_float = float_pl
                    elif trail_active:
                        eff_pl = float_pl + max(0.0, brk.realized - trail_start_realized)
                        if eff_pl <= _compute_tiered_floor(peak_float) and float_pl > 0.0:
                            brk.close_all()
                            peak_float = 0.0
                            trail_active = False

        brk.step_market(float(stream.ic_bid[i_hi - 1]), float(stream.ic_ask[i_hi - 1]), float(stream.ts[i_hi - 1]))
        brk.close_all()
        ep_results.append({
            "id": ep_id,
            "dur_min": round((stream.ts[i_hi - 1] - stream.ts[i_lo]) / 60.0, 1),
            "pnl": round(brk.realized, 3),
            "max_dd": round(brk.max_dd, 3),
            "trades": brk.trades,
        })

    return {
        "total_pnl": round(sum(r["pnl"] for r in ep_results), 3),
        "mean_dd": round(float(np.mean([r["max_dd"] for r in ep_results])), 3) if ep_results else 0.0,
        "max_dd": round(max(r["max_dd"] for r in ep_results), 3) if ep_results else 0.0,
        "win_eps": f"{sum(1 for r in ep_results if r['pnl'] >= 0.0)}/{len(ep_results)}",
        "trades": sum(r["trades"] for r in ep_results),
        "l2_mean_ms": round(float(np.mean(l2_lats)), 3) if l2_lats else 0.0,
        "l3_mean_ms": round(float(np.mean(l3_lats)), 3) if l3_lats else 0.0,
        "playbook_dist": pb_counts,
        "episodes": ep_results,
    }


def main():
    t0 = time.time()
    print("=== PHASE 3 SIGINT (90k+ sor) + 50/50 KORPUSZ 62-DIM KIKÉPZÉS & HÁRMAS VAK VIZSGA ===", flush=True)
    assert BTC_INTEL_DIM == 62, f"Elvárt 62-dim L1, kapott: {BTC_INTEL_DIM}"

    # 1. Meglévő 50/50 korpusz szivárgás-ellenőrzése
    d = np.load(CORPUS_IN_NPZ, allow_pickle=True)
    audit = json.loads(str(d["audit_json"][0]))
    assert audit.get("passed") is True, "Korpusz szivárgás-audit sikertelen!"
    assert float(audit.get("future_corruption_max_abs_diff", 1.0)) <= 1e-6, "Kauzalitási hiba a korpuszban!"
    hist_train = _unpack_episodes(d, "hist_train")
    live_train = _unpack_episodes(d, "live_train")
    exam_raw = _unpack_episodes(d, "exam_raw")
    exam_live = _unpack_episodes(d, "exam_live")

    # 2. Élő NSA/SIGINT napló betöltése, szigorú kronologikus vágása (30 perc embargó) & Kauzalitási Audit
    sig_rows = load_sigint_rows(SIGINT_JSONL)
    assert len(sig_rows) >= 5000, f"Kevés SIGINT sor: {len(sig_rows)}"
    stream = CausalSigintStream(sig_rows)
    max_corr_diff = run_causality_audit(stream)
    t_span = float(stream.ts[-1] - stream.ts[0])
    train_end_ts = float(stream.ts[0] + 0.70 * t_span)
    exam_start_ts = train_end_ts + 1800.0  # 30 perc szigorú embargó!
    sig_tr_end = int(np.searchsorted(stream.ts, train_end_ts, side="right"))
    sig_ex_start = int(np.searchsorted(stream.ts, exam_start_ts, side="left"))
    print(
        f"🔒 [SIGINT AUDIT OK] Sorok={stream.n:,} ({t_span/3600:.2f}h) | Train={sig_tr_end:,} | "
        f"Embargó=30m | BlindExam={stream.n - sig_ex_start:,} | FutCorruptDiff={max_corr_diff:.1e}",
        flush=True,
    )

    # 3. Validációs split (Epizód-OOS + Embargózott SIGINT-OOS)
    h_sp = max(2, int(len(hist_train) * 0.8))
    l_sp = max(2, int(len(live_train) * 0.8))
    rng = np.random.default_rng(42)

    def _collect_62(eps, seed):
        r_loc = np.random.default_rng(seed)
        xs, ys, ps, ws = [], [], [], []
        for ep in eps:
            xe, ye, pe, we = _sample_corpus_episode_62(ep, r_loc, stride=8)
            if len(xe) > 0:
                xs.append(xe); ys.append(ye); ps.append(pe); ws.append(we)
        return np.concatenate(xs, 0), np.concatenate(ys, 0), np.concatenate(ps, 0), np.concatenate(ws, 0)

    X_h_tr, y_h_tr, p_h_tr, w_h_tr = _collect_62(hist_train[:h_sp], 42)
    X_l_tr, y_l_tr, p_l_tr, w_l_tr = _collect_62(live_train[:l_sp], 43)
    X_h_va, y_h_va, _, _ = _collect_62(hist_train[h_sp:], 98)
    X_l_va, y_l_va, _, _ = _collect_62(live_train[l_sp:], 99)

    # SIGINT belső 80/20 validáció 15 perces embargóval
    sig_tr_span = float(stream.ts[sig_tr_end - 1] - stream.ts[0])
    sig_i_tr_end = int(np.searchsorted(stream.ts, stream.ts[0] + 0.80 * sig_tr_span, side="right"))
    sig_i_va_start = int(np.searchsorted(stream.ts, stream.ts[sig_i_tr_end - 1] + 900.0, side="left"))

    X_s_tr, y_s_tr, p_s_tr, w_s_tr = sample_sigint_dataset(stream, 650, sig_i_tr_end, rng_seed=101, stride=18)
    X_s_va, y_s_va, _, _ = sample_sigint_dataset(stream, sig_i_va_start, sig_tr_end, rng_seed=102, stride=18)

    n_half_tr = min(len(X_h_tr), len(X_l_tr))
    ih = rng.choice(len(X_h_tr), size=n_half_tr, replace=False)
    il = rng.choice(len(X_l_tr), size=n_half_tr, replace=False)
    X_corp_tr = np.concatenate([X_h_tr[ih], X_l_tr[il]], axis=0)
    y_corp_tr = np.concatenate([y_h_tr[ih], y_l_tr[il]], axis=0)
    p_corp_tr = np.concatenate([p_h_tr[ih], p_l_tr[il]], axis=0)
    w_corp_tr = np.concatenate([w_h_tr[ih], w_l_tr[il]], axis=0)

    X_corp_va = np.concatenate([X_h_va, X_l_va], axis=0)
    y_corp_va = np.concatenate([y_h_va, y_l_va], axis=0)
    y_va = np.concatenate([y_corp_va, y_s_va], axis=0)

    val_cmd = BtcFaLgbmCommander(model_path="/tmp/_btc_p3_val.pkl", playbook_txt_path="", anchor_path="")
    val_cmd.fit_from_arrays(X_corp_tr, y_corp_tr, p_corp_tr, w_corp_tr)
    val_cmd.fit_sigint_specialist(X_s_tr, y_s_tr, w_s_tr)
    corp_preds = val_cmd.pb_model.predict(X_corp_va)
    sig_preds = val_cmd.sigint_pb_model.predict(X_s_va)
    va_preds = np.concatenate([corp_preds, sig_preds], axis=0)
    corp_val_acc = round(float(accuracy_score(y_corp_va, corp_preds)), 4)
    sig_val_acc = round(float(accuracy_score(y_s_va, sig_preds)), 4)
    ep_val_acc = round(float(accuracy_score(y_va, va_preds)), 4)
    ep_val_f1 = round(float(f1_score(y_va, va_preds, average="macro")), 4)
    if os.path.exists("/tmp/_btc_p3_val.pkl"):
        os.remove("/tmp/_btc_p3_val.pkl")
    print(
        f"[VAL 62-DIM DUAL-HEAD OOS] BaseTrain={len(X_corp_tr):,} (50/50={n_half_tr}+{n_half_tr}) | SigTrain={len(X_s_tr):,} | "
        f"CorpusValAcc={corp_val_acc:.3f} | SigValAcc={sig_val_acc:.3f} | "
        f"EpValAcc={ep_val_acc:.3f} | MacroF1={ep_val_f1:.3f}",
        flush=True,
    )

    # 4. Végső 62-dim Dual-Head tanítás: 50/50 Korpusz bázis fej + Dedikált SIGINT specialista fej
    X_h_all, y_h_all, p_h_all, w_h_all = _collect_62(hist_train, 2026)
    X_l_all, y_l_all, p_l_all, w_l_all = _collect_62(live_train, 2027)
    X_s_all, y_s_all, p_s_all, w_s_all = sample_sigint_dataset(stream, 650, sig_tr_end, rng_seed=2028, stride=14)

    n_half_all = min(len(X_h_all), len(X_l_all))
    rng_f = np.random.default_rng(2026)
    iha = rng_f.choice(len(X_h_all), size=n_half_all, replace=False)
    ila = rng_f.choice(len(X_l_all), size=n_half_all, replace=False)
    X_corp_all = np.concatenate([X_h_all[iha], X_l_all[ila]], axis=0)
    y_corp_all = np.concatenate([y_h_all[iha], y_l_all[ila]], axis=0)
    p_corp_all = np.concatenate([p_h_all[iha], p_l_all[ila]], axis=0)
    w_corp_all = np.concatenate([w_h_all[iha], w_l_all[ila]], axis=0)
    cls_dist = np.bincount(y_corp_all, minlength=6).tolist()
    sig_cls_dist = np.bincount(y_s_all, minlength=6).tolist()

    cmd = BtcFaLgbmCommander(model_path=DEFAULT_COMMANDER_PKL, playbook_txt_path=DEFAULT_PLAYBOOK_TXT, anchor_path=DEFAULT_ANCHOR_NPZ)
    fit_info = cmd.fit_from_arrays(
        X_corp_all, y_corp_all, p_corp_all, w_corp_all,
        train_meta={
            "mode": "PHASE3_DUAL_HEAD_62DIM",
            "intel_dim": BTC_INTEL_DIM,
            "corpus_val_acc": corp_val_acc,
            "ep_val_acc": ep_val_acc,
            "sig_val_acc": sig_val_acc,
            "ep_val_macro_f1": ep_val_f1,
            "n_samples": int(len(X_corp_all)),
            "n_sigint_samples": int(len(X_s_all)),
        },
    )
    sig_info = cmd.fit_sigint_specialist(X_s_all, y_s_all, w_s_all)
    cmd.save()
    cmd.save_anchor(X_corp_all, y_corp_all, p_corp_all, w_corp_all, max_rows=3600)
    print(
        f"[MODEL MENTVE 62-DIM DUAL-HEAD] {DEFAULT_COMMANDER_PKL} | BaseCls={cls_dist} | SigCls={sig_cls_dist} | "
        f"BaseTop5={fit_info['top_features']} | SigTop5={sig_info['top_features']}",
        flush=True,
    )

    # 5. Hármas Vak OOS Tick-Aréna Vizsga
    chain = BtcFaLgbmMctsChain(symbol="BTCUSD", model_path=DEFAULT_COMMANDER_PKL, playbook_txt_path=DEFAULT_PLAYBOOK_TXT)
    suites: Dict[str, Any] = {}
    for s_name, eps_s in (("EXAM_RAW_NOV02_12", exam_raw), ("EXAM_LIVE_DEC11_13", exam_live)):
        print(f"\n─── {s_name} ({len(eps_s)} VAK Epizód) ───", flush=True)
        r_a1 = _run_corpus_blind_suite_62(eps_s, chain, False, True, True, False)
        r_a2 = _run_corpus_blind_suite_62(eps_s, chain, False, True, False, False)
        r_b1 = _run_corpus_blind_suite_62(eps_s, chain, True, False, False, True, pilot_only=True)
        r_b2 = _run_corpus_blind_suite_62(eps_s, chain, True, False, False, True, pilot_only=False)
        suites[s_name] = {"auto_fallback": r_a1, "auto_fa_lgbm_mcts": r_a2, "pilot_unassisted": r_b1, "wingman_fa_lgbm_mcts": r_b2}
        for lbl, r in (
            ("A1. Önálló Szabály-Fallback + MCTS", r_a1),
            ("A2. Önálló 62-dim Fa-LGBM + MCTS  ", r_a2),
            ("B1. Védtelen Emberi Pilóta        ", r_b1),
            ("B2. 62-dim Fa-LGBM + MCTS Szárnysegéd", r_b2),
        ):
            print(f"  {lbl}: PnL=${r['total_pnl']:+7.2f} | MaxDD=${r['max_dd']:5.2f} | Win={r['win_eps']} | Trades={r['trades']:3d} | L2={r['l2_mean_ms']:.3f}ms", flush=True)

    print(f"\n─── EXAM_SIGINT_LIVE_DEC14 (Embargózott Élő SIGINT Farok) ───", flush=True)
    rs_a1 = _run_sigint_blind_suite(stream, sig_ex_start, chain, False, True, True, False)
    rs_a2 = _run_sigint_blind_suite(stream, sig_ex_start, chain, False, True, False, False)
    rs_b1 = _run_sigint_blind_suite(stream, sig_ex_start, chain, True, False, False, True, pilot_only=True)
    rs_b2 = _run_sigint_blind_suite(stream, sig_ex_start, chain, True, False, False, True, pilot_only=False)
    suites["EXAM_SIGINT_LIVE_DEC14"] = {"auto_fallback": rs_a1, "auto_fa_lgbm_mcts": rs_a2, "pilot_unassisted": rs_b1, "wingman_fa_lgbm_mcts": rs_b2}
    for lbl, r in (
        ("A1. Önálló Szabály-Fallback + MCTS", rs_a1),
        ("A2. Önálló 62-dim Fa-LGBM + MCTS  ", rs_a2),
        ("B1. Védtelen Emberi Pilóta        ", rs_b1),
        ("B2. 62-dim Fa-LGBM + MCTS Szárnysegéd", rs_b2),
    ):
        print(f"  {lbl}: PnL=${r['total_pnl']:+7.2f} | MaxDD=${r['max_dd']:5.2f} | Win={r['win_eps']} | Trades={r['trades']:3d} | L2={r['l2_mean_ms']:.3f}ms", flush=True)

    report = {
        "causality_audit": {
            "corpus_audit": audit,
            "sigint_rows_total": int(stream.n),
            "sigint_span_hours": round(t_span / 3600.0, 2),
            "sigint_embargo_min": 30,
            "sigint_future_corruption_max_abs_diff": max_corr_diff,
            "passed": bool(max_corr_diff <= 1e-9),
        },
        "train_62dim": {
            "total_samples": int(len(X_corp_all) + len(X_s_all)),
            "corpus_hist_samples": int(n_half_all),
            "corpus_live_samples": int(n_half_all),
            "sigint_samples": int(len(X_s_all)),
            "class_dist": cls_dist,
            "sigint_class_dist": sig_cls_dist,
            "corpus_val_acc": corp_val_acc,
            "ep_val_acc": ep_val_acc,
            "sig_val_acc": sig_val_acc,
            "ep_val_macro_f1": ep_val_f1,
            "top_features": fit_info["top_features"],
            "sigint_top_features": sig_info["top_features"],
            "features": list(BTC_INTEL_FEATURES),
        },
        "blind_exams": suites,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    os.makedirs(os.path.dirname(REPORT_OUT_JSON), exist_ok=True)
    with open(REPORT_OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n✅ Kész! Jelentés: {REPORT_OUT_JSON} ({report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
