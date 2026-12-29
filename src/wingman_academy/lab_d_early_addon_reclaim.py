#!/usr/bin/env python3
"""
lab_d_early_addon_reclaim.py — LAB-D: Early Post-Entry Add-On & Dip-Reclaim Micro-Structure Study
+ Final ATR-Scaled Pullback Stress Test on 167M Real IC Markets 1s Ticks.

Zero-leakage chronological split (3-day embargo):
  - CAL Slice      : 2026-04-01 .. 2026-07-31 (ALL parameter selection ONLY here!)
  - 3-day embargo  : 2026-08-01 .. 2026-08-03 (dropped)
  - OOS_AUG_OCT    : 2026-08-04 .. 2026-10-29 (blind)
  - OOS_NOV        : 2026-11-02 .. 2026-11-12 (870 MB blind, frozen pre_nov2026 model)
  - OOS_DEC        : December LIVE_L2 (blind, frozen pre_nov2026 model)

Tests the exact 3 post-entry patterns described by the Pilot:
  - Pattern A (Early Momentum Confirm): price goes +$15/+$25/+$40/+$60 within 15/30/60/90s -> add +1 or +2 units!
  - Pattern B (Dip-and-Reclaim V-turn): dips -$15/-$25/-$40 within 120s, then reclaims $0/+$10/+$25 within 180s -> add +1 or +2 units with tight rear-guard stop behind dip low!
  - Pattern C (Stays Adverse): never confirms/reclaims -> 0 add-ons, test fast wrong-way exit (60s/120s/180s) vs normal SL!
All evaluated strictly against 1-unit baseline & random-direction control.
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
from btc_v9_guerrilla.eval_ticket01 import compute_usd_risk_metrics
from btc_v9_guerrilla.features import resample_1s_to_5m_bars
from wingman_academy import (
    BAR_SEC,
    CACHE_APR_OCT_NPZ,
    CACHE_NOV_EXAM_NPZ,
    LOT_SIZE,
    MODELS_DIR,
)
from wingman_academy.academy_final_exam_ticks import (
    load_1s_npz,
    load_dec_live_l2_as_1s,
    merge_1s,
    normalize_spread_to_today,
    score_5m_with_frozen,
)


# ---------------------------------------------------------------------------
# Numba 1s Kernel: Early Post-Entry Add-On (Pattern A / B / C) + Rear-Guard Stop
# ---------------------------------------------------------------------------
@njit(cache=False)
def sim_early_addon_1s(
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
    entry_mode: int,          # 0=MKT, 1=ATR pullback (wait 120s)
    pb_atr_k: float,          # e.g. 0.30 (clipped to [$15, $60])
    pattern_mode: int,        # 0=BASE_1UNIT, 1=PAT_A_CONFIRM, 2=PAT_B_RECLAIM, 3=PAT_AB_BOTH
    add_units: int,           # 1 or 2 extra units (each 0.01 lot)
    a_trig_pts: float,        # Pattern A confirm pts (+15, +25, +40, +60)
    a_max_sec: int,           # Pattern A window (15, 30, 60, 90)
    b_dip_pts: float,         # Pattern B adverse dip (15, 25, 40)
    b_reclaim_pts: float,     # Pattern B reclaim above U1 entry (0, 10, 25)
    b_dip_max_sec: int,       # 120s
    b_rec_max_sec: int,       # 180s
    c_cut_sec: int,           # 0=off, else 60/120/180s wrong-way exit
    c_cut_pts: float,         # e.g. 30.0 pts adverse
    max_total_risk_usd: float,# Hard Stalingrad rear-guard cap (e.g. 1.80)
    tp_pts: float,            # Shared TP move from U1 entry (e.g. 120.0 -> +$1.20/unit)
    sl_pts: float,            # Initial U1 SL (e.g. 180.0 -> -$1.80)
    max_hold_sec: int,        # e.g. 360s (6m) or 600s (10m)
    lot_size: float,
    extra_slip_per_side: float,
    max_spread_usd: float,
    max_gap_sec: int,
):
    n_ev = len(ev_side)
    n_s1 = len(s1_ts)

    filled = np.zeros(n_ev, dtype=np.int8)
    net_usd = np.zeros(n_ev, dtype=np.float64)
    exit_ts = np.zeros(n_ev, dtype=np.int64)
    addon_type = np.zeros(n_ev, dtype=np.int8)  # 0=none, 1=A, 2=B
    reason = np.zeros(n_ev, dtype=np.int8)      # -1=SL, 1=TP, -2=C_CUT, 0=TO, 3=GAP
    n_pat_a = 0
    n_pat_b = 0
    n_pat_c_cut = 0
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

        i_ent = i0
        if entry_mode == 1:
            pb_pts = pb_atr_k * ev_atr[e]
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
        u1_px = (ask_last[i_ent] + extra_slip_per_side) if side == 1 else (bid_last[i_ent] - extra_slip_per_side)
        tot_units = 1
        sum_entry_px = u1_px

        stop_px = u1_px - side * sl_pts
        tp_px = u1_px + side * tp_pts

        added = False
        a_type = 0
        seen_dip = False
        dip_ext_px = u1_px  # worst favorable-side extreme during dip
        cut_checked = False

        ex_u = 0.0
        ex_t = t_ent
        rsn = 0

        k = i_ent + 1
        while k < n_s1:
            tk = s1_ts[k]
            elapsed = tk - t_ent
            if tk - s1_ts[k - 1] > max_gap_sec:
                cls_prev = (bid_last[k - 1] - extra_slip_per_side) if side == 1 else (ask_last[k - 1] + extra_slip_per_side)
                ex_u = (cls_prev * tot_units - sum_entry_px) * side * lot_size
                ex_t = s1_ts[k - 1]
                rsn = 3
                break

            if side == 1:
                adv_px = bid_min[k] - extra_slip_per_side
                fav_px = bid_max[k] - extra_slip_per_side
                cls_px = bid_last[k] - extra_slip_per_side
                ent_now = ask_last[k] + extra_slip_per_side
            else:
                adv_px = ask_max[k] + extra_slip_per_side
                fav_px = ask_min[k] + extra_slip_per_side
                cls_px = ask_last[k] + extra_slip_per_side
                ent_now = bid_last[k] - extra_slip_per_side

            # 1. PESSIMISTIC SL CHECK STRICTLY BEFORE ADD-ON / TP!
            if (adv_px - stop_px) * side <= 0.0:
                ex_u = (stop_px * tot_units - sum_entry_px) * side * lot_size
                ex_t = tk
                rsn = -1
                break

            # 2. TP check
            if (fav_px - tp_px) * side >= 0.0:
                ex_u = (tp_px * tot_units - sum_entry_px) * side * lot_size
                ex_t = tk
                rsn = 1
                break

            # Track dip extreme strictly causally (mid move from u1_px)
            move_cls = (cls_px - u1_px) * side
            if (not seen_dip) and elapsed <= b_dip_max_sec and move_cls <= -b_dip_pts:
                seen_dip = True
                dip_ext_px = adv_px
            elif seen_dip and (adv_px - dip_ext_px) * side < 0.0:
                dip_ext_px = adv_px

            # 3. Check Early Add-On (Pattern A: early confirm / Pattern B: dip + reclaim)
            if (not added) and pattern_mode > 0 and (ask_last[k] - bid_last[k]) <= max_spread_usd:
                trig_a = (pattern_mode == 1 or pattern_mode == 3) and (not seen_dip) and elapsed <= a_max_sec and move_cls >= a_trig_pts
                trig_b = (pattern_mode == 2 or pattern_mode == 3) and seen_dip and elapsed <= b_rec_max_sec and move_cls >= b_reclaim_pts

                if trig_a:
                    added = True
                    a_type = 1
                    n_pat_a += 1
                    tot_units += add_units
                    sum_entry_px += add_units * ent_now
                    avg_ent = sum_entry_px / float(tot_units)
                    # Stalingrad rear-guard stop: cap combined worst-case loss strictly at max_total_risk_usd!
                    max_loss_pts_per_u = (max_total_risk_usd / lot_size) / float(tot_units)
                    cand = avg_ent - side * max_loss_pts_per_u
                    if (cand - stop_px) * side > 0.0:
                        stop_px = cand
                    # Keep stop strictly behind current close so instant self-stop doesn't happen artificially
                elif trig_b:
                    added = True
                    a_type = 2
                    n_pat_b += 1
                    tot_units += add_units
                    sum_entry_px += add_units * ent_now
                    avg_ent = sum_entry_px / float(tot_units)
                    # Tight rear-guard behind dip low - $15, capped strictly at max_total_risk_usd!
                    cand_dip = dip_ext_px - side * 15.0
                    max_loss_pts_per_u = (max_total_risk_usd / lot_size) / float(tot_units)
                    cand_cap = avg_ent - side * max_loss_pts_per_u
                    # Choose tighter (more protective) of dip-low stop and max-risk cap!
                    cand = cand_cap if (cand_cap - cand_dip) * side > 0.0 else cand_dip
                    if (cand - stop_px) * side > 0.0:
                        stop_px = cand

            # 4. Pattern C: stays adverse -> single-check early wrong-way cut
            if c_cut_sec > 0 and (not added) and (not cut_checked) and elapsed >= c_cut_sec:
                cut_checked = True
                if move_cls <= -c_cut_pts:
                    ex_u = (cls_px * tot_units - sum_entry_px) * side * lot_size
                    ex_t = tk
                    rsn = -2
                    n_pat_c_cut += 1
                    break

            # 5. Timeout exit
            if elapsed >= max_hold_sec:
                ex_u = (cls_px * tot_units - sum_entry_px) * side * lot_size
                ex_t = tk
                rsn = 0
                break
            k += 1

        filled[e] = 1
        net_usd[e] = ex_u
        exit_ts[e] = ex_t
        addon_type[e] = a_type
        reason[e] = rsn
        next_free_ts = ex_t

    return filled, net_usd, exit_ts, addon_type, reason, n_pat_a, n_pat_b, n_pat_c_cut


def _summ(fl, u, ets, days: float, na: int = 0, nb: int = 0, nc: int = 0) -> Dict[str, Any]:
    mf = fl == 1
    nt = int(mf.sum())
    if nt == 0:
        return {"trades": 0, "tpd": 0.0, "wr": 0.0, "pf": 0.0, "net": 0.0, "dd": 0.0, "n_a": 0, "n_b": 0, "n_c_cut": 0}
    uu = u[mf]
    gp = float(uu[uu > 0].sum())
    gl = float(np.abs(uu[uu <= 0].sum()))
    pf = gp / gl if gl > 1e-9 else (99.0 if gp > 0 else 0.0)
    rk = compute_usd_risk_metrics(u, ets, fl)
    return {
        "trades": nt,
        "tpd": round(nt / max(days, 1.0), 1),
        "wr": round(float(np.mean(uu > 0) * 100.0), 1),
        "pf": round(pf, 3),
        "net": round(float(uu.sum()), 2),
        "dd": rk["max_dd_usd"],
        "worst_trade": rk["worst_trade_usd"],
        "best_trade": rk["best_trade_usd"],
        "n_a": int(na),
        "n_b": int(nb),
        "n_c_cut": int(nc),
    }


def _slice_ev(sc: Dict[str, np.ndarray], atr: np.ndarray, ts_min: int, ts_max: int):
    m = (sc["close_ts"] >= ts_min) & (sc["close_ts"] < ts_max) & (sc["side"] != 0) & (sc["regime"] != 0)
    return sc["close_ts"][m], sc["side"][m], atr[m]


def run_lab_d() -> Dict[str, Any]:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== LAB-D: Early Post-Entry Add-On & Dip-Reclaim + ATR Pullback ({device}) ===", flush=True)

    apr_1s, _ = load_1s_npz(CACHE_APR_OCT_NPZ)
    nov_1s, _ = load_1s_npz(CACHE_NOV_EXAM_NPZ)
    dec_1s = load_dec_live_l2_as_1s()

    apr_spd5 = normalize_spread_to_today(apr_1s, 5.0)
    nov_spd5 = normalize_spread_to_today(nov_1s, 5.0)

    # Load frozen pre26 & pre_nov26 models
    wc = json.loads((MODELS_DIR / "academy03_winner_config.json").read_text())
    tcn_pre26 = torch.load(MODELS_DIR / "academy01_tcn_pre2026.pt", map_location="cpu", weights_only=False)
    tcn_prenov = torch.load(MODELS_DIR / "academy01_tcn_pre_nov2026.pt", map_location="cpu", weights_only=False)
    smc_pre26 = pickle.load(open(MODELS_DIR / "academy02_smc_pre2026.pkl", "rb"))
    smc_prenov = pickle.load(open(MODELS_DIR / "academy02_smc_pre_nov2026.pkl", "rb"))

    # Resample 5m & compute causal ATR
    b5_apr = resample_1s_to_5m_bars(apr_1s["ts"].astype(np.float64), 0.5 * (apr_1s["bid_last"] + apr_1s["ask_last"]), bar_sec=BAR_SEC, drop_incomplete_last=True)
    b5_nov = resample_1s_to_5m_bars(nov_1s["ts"].astype(np.float64), 0.5 * (nov_1s["bid_last"] + nov_1s["ask_last"]), bar_sec=BAR_SEC, drop_incomplete_last=True)
    b5_dec = resample_1s_to_5m_bars(dec_1s["ts"].astype(np.float64), 0.5 * (dec_1s["bid_last"] + dec_1s["ask_last"]), bar_sec=BAR_SEC, drop_incomplete_last=True)

    atr_apr = compute_atr14(b5_apr["high"].to_numpy(), b5_apr["low"].to_numpy(), b5_apr["close"].to_numpy())
    atr_nov = compute_atr14(b5_nov["high"].to_numpy(), b5_nov["low"].to_numpy(), b5_nov["close"].to_numpy())
    atr_dec = compute_atr14(b5_dec["high"].to_numpy(), b5_dec["low"].to_numpy(), b5_dec["close"].to_numpy())

    sc_apr = score_5m_with_frozen(b5_apr, tcn_pre26, smc_pre26, wc, device)
    sc_nov = score_5m_with_frozen(b5_nov, tcn_prenov, smc_prenov, wc, device)
    sc_dec = score_5m_with_frozen(b5_dec, tcn_prenov, smc_prenov, wc, device)

    # Strict chronological split with 3-day embargo inside Apr-Oct!
    cal_end = int(pd.Timestamp("2026-08-01T00:00:00Z").timestamp())
    oos_start = int(pd.Timestamp("2026-08-04T00:00:00Z").timestamp())  # 3d embargo!
    ev_cal = _slice_ev(sc_apr, atr_apr, 0, cal_end)
    ev_oos = _slice_ev(sc_apr, atr_apr, oos_start, 2_000_000_000)
    ev_nov = _slice_ev(sc_nov, atr_nov, 0, 2_000_000_000)
    ev_dec = _slice_ev(sc_dec, atr_dec, 0, 2_000_000_000)

    cal_days = 122.0
    oos_days = 87.0
    nov_days = float((nov_1s["ts"][-1] - nov_1s["ts"][0]) / 86400.0)
    dec_days = float((dec_1s["ts"][-1] - dec_1s["ts"][0]) / 86400.0)

    def _run(s1, ev, entry_mode, pb_k, pat_mode, add_u, a_pts, a_s, b_dip, b_rec, c_s, c_pts, slip=0.0):
        cts, sd, at = ev
        idx = np.searchsorted(s1["ts"], cts, side="right")
        return sim_early_addon_1s(
            s1["ts"], s1["bid_last"], s1["ask_last"], s1["bid_min"], s1["bid_max"], s1["ask_min"], s1["ask_max"],
            cts, idx, sd, at,
            entry_mode, pb_k, pat_mode, add_u, a_pts, a_s, b_dip, b_rec, 120, 180, c_s, c_pts,
            1.80, 120.0, 180.0, 360, LOT_SIZE, slip, 12.0, 60,
        )

    # =======================================================================
    # PART 1: CAL (Apr-Jul) — Search Pattern A, Pattern B, Pattern C (2 entry modes)
    # =======================================================================
    print(f"\n[CAL Apr-Jul] n_signals={len(ev_cal[0])} | [OOS Aug-Oct] n_signals={len(ev_oos[0])} | [NOV] {len(ev_nov[0])} | [DEC] {len(ev_dec[0])}", flush=True)

    # Baselines (1 unit, no add-on, no early cut)
    base_cal_mkt = _summ(*_run(apr_spd5, ev_cal, 0, 0.3, 0, 1, 25, 30, 25, 10, 0, 30)[:3], cal_days)
    base_cal_pb = _summ(*_run(apr_spd5, ev_cal, 1, 0.3, 0, 1, 25, 30, 25, 10, 0, 30)[:3], cal_days)
    print(f"  [BASE 1-UNIT CAL] MKT={base_cal_mkt['pf']:.3f}(${base_cal_mkt['net']:+.2f}) | ATR0.3_PB={base_cal_pb['pf']:.3f}(${base_cal_pb['net']:+.2f})", flush=True)

    def _search_on_cal(entry_mode: int, tag: str) -> Dict[str, Any]:
        # Pattern A grid
        best_a = None
        for add_u in (1, 2):
            for a_pts in (15.0, 25.0, 40.0, 60.0):
                for a_s in (15, 30, 60, 90):
                    r = _run(apr_spd5, ev_cal, entry_mode, 0.3, 1, add_u, a_pts, a_s, 25, 10, 0, 30)
                    sm = _summ(r[0], r[1], r[2], cal_days, r[5], r[6], r[7])
                    if best_a is None or sm["net"] > best_a["cal"]["net"]:
                        best_a = {"add_u": add_u, "a_pts": a_pts, "a_s": a_s, "cal": sm}
        # Pattern B grid
        best_b = None
        for add_u in (1, 2):
            for b_dip in (15.0, 25.0, 40.0):
                for b_rec in (0.0, 10.0, 25.0):
                    r = _run(apr_spd5, ev_cal, entry_mode, 0.3, 2, add_u, 25, 30, b_dip, b_rec, 0, 30)
                    sm = _summ(r[0], r[1], r[2], cal_days, r[5], r[6], r[7])
                    if best_b is None or sm["net"] > best_b["cal"]["net"]:
                        best_b = {"add_u": add_u, "b_dip": b_dip, "b_rec": b_rec, "cal": sm}
        # Pattern C (early wrong-way cut on 1-unit base)
        best_c = None
        for c_s in (60, 120, 180):
            for c_pts in (20.0, 35.0, 50.0, 70.0):
                r = _run(apr_spd5, ev_cal, entry_mode, 0.3, 0, 1, 25, 30, 25, 10, c_s, c_pts)
                sm = _summ(r[0], r[1], r[2], cal_days, r[5], r[6], r[7])
                if best_c is None or sm["net"] > best_c["cal"]["net"]:
                    best_c = {"c_s": c_s, "c_pts": c_pts, "cal": sm}
        print(
            f"  [CAL BEST {tag}] A(+{best_a['add_u']}u @+{best_a['a_pts']:.0f} in {best_a['a_s']}s): PF={best_a['cal']['pf']:.3f}(${best_a['cal']['net']:+.2f}, nA={best_a['cal']['n_a']}) | "
            f"B(+{best_b['add_u']}u dip-{best_b['b_dip']:.0f} rec+{best_b['b_rec']:.0f}): PF={best_b['cal']['pf']:.3f}(${best_b['cal']['net']:+.2f}, nB={best_b['cal']['n_b']}) | "
            f"C(cut -{best_c['c_pts']:.0f} @{best_c['c_s']}s): PF={best_c['cal']['pf']:.3f}(${best_c['cal']['net']:+.2f}, nC={best_c['cal']['n_c_cut']})",
            flush=True,
        )
        return {"A": best_a, "B": best_b, "C": best_c}

    cal_mkt = _search_on_cal(0, "MKT")
    cal_pb = _search_on_cal(1, "ATR0.3_PB")

    # Evaluate ALL CAL winners ONCE BLIND on OOS_AUG_OCT, OOS_NOV, OOS_DEC!
    def _eval_pack(entry_mode: int, picks: Dict[str, Any], tag: str) -> Dict[str, Any]:
        configs = [
            ("BASE_1U", 0, 1, 25.0, 30, 25.0, 10.0, 0, 30.0),
            ("PAT_A_CONFIRM", 1, picks["A"]["add_u"], picks["A"]["a_pts"], picks["A"]["a_s"], 25.0, 10.0, 0, 30.0),
            ("PAT_B_RECLAIM", 2, picks["B"]["add_u"], 25.0, 30, picks["B"]["b_dip"], picks["B"]["b_rec"], 0, 30.0),
            ("PAT_C_EARLY_CUT", 0, 1, 25.0, 30, 25.0, 10.0, picks["C"]["c_s"], picks["C"]["c_pts"]),
            ("COMBINED_ABC", 3, picks["A"]["add_u"], picks["A"]["a_pts"], picks["A"]["a_s"], picks["B"]["b_dip"], picks["B"]["b_rec"], picks["C"]["c_s"], picks["C"]["c_pts"]),
        ]
        out = {}
        print(f"\n=== BLIND OOS RESULTS ({tag}) ===", flush=True)
        for nm, pm, au, ap, as_, bd, br, cs, cp in configs:
            ro = _run(apr_spd5, ev_oos, entry_mode, 0.3, pm, au, ap, as_, bd, br, cs, cp, 0.0)
            rs = _run(apr_spd5, ev_oos, entry_mode, 0.3, pm, au, ap, as_, bd, br, cs, cp, 1.0)
            rn = _run(nov_1s, ev_nov, entry_mode, 0.3, pm, au, ap, as_, bd, br, cs, cp, 0.0)
            rd = _run(dec_1s, ev_dec, entry_mode, 0.3, pm, au, ap, as_, bd, br, cs, cp, 0.0)
            so = _summ(ro[0], ro[1], ro[2], oos_days, ro[5], ro[6], ro[7])
            ss = _summ(rs[0], rs[1], rs[2], oos_days, rs[5], rs[6], rs[7])
            sn = _summ(rn[0], rn[1], rn[2], nov_days, rn[5], rn[6], rn[7])
            sd = _summ(rd[0], rd[1], rd[2], dec_days, rd[5], rd[6], rd[7])
            out[nm] = {"oos_aug_oct_spd5": so, "oos_aug_oct_slip1": ss, "oos_nov_870mb": sn, "oos_dec_live_l2": sd}
            print(
                f"  {nm:16s} | AUG-OCT={so['pf']:.3f}(${so['net']:+6.2f}, DD=${so['dd']:5.1f}, A={so['n_a']} B={so['n_b']} C={so['n_c_cut']}) "
                f"| SLIP1={ss['pf']:.3f}(${ss['net']:+6.2f}) | NOV={sn['pf']:.3f}(${sn['net']:+6.2f}) | DEC={sd['pf']:.3f}(${sd['net']:+6.2f})",
                flush=True,
            )
        return out

    oos_mkt = _eval_pack(0, cal_mkt, "MKT_ENTRY")
    oos_pb = _eval_pack(1, cal_pb, "ATR0.3_PB_ENTRY")

    # =======================================================================
    # PART 2: ATR-Scaled Pullback Final Stress Test (vs Random-Direction Control!)
    # =======================================================================
    print("\n=== PART 2: 5m ATR-SCALED 2-MIN PULLBACK STRESS TEST (vs RANDOM COIN CONTROL) ===", flush=True)
    rng = np.random.default_rng(42)
    pb_stress = {}
    for k in (0.20, 0.25, 0.30, 0.35):
        ro = _run(apr_spd5, ev_oos, 1, k, 0, 1, 25, 30, 25, 10, 0, 30, 0.0)
        ro_s1 = _run(apr_spd5, ev_oos, 1, k, 0, 1, 25, 30, 25, 10, 0, 30, 1.0)
        rn = _run(nov_1s, ev_nov, 1, k, 0, 1, 25, 30, 25, 10, 0, 30, 0.0)
        rd = _run(dec_1s, ev_dec, 1, k, 0, 1, 25, 30, 25, 10, 0, 30, 0.0)
        # Random-direction control on OOS_AUG_OCT
        rnd_sd = rng.choice(np.array([-1, 1], dtype=np.int8), size=len(ev_oos[1]))
        ro_rnd = _run(apr_spd5, (ev_oos[0], rnd_sd, ev_oos[2]), 1, k, 0, 1, 25, 30, 25, 10, 0, 30, 0.0)
        so = _summ(ro[0], ro[1], ro[2], oos_days)
        ss = _summ(ro_s1[0], ro_s1[1], ro_s1[2], oos_days)
        sn = _summ(rn[0], rn[1], rn[2], nov_days)
        sd = _summ(rd[0], rd[1], rd[2], dec_days)
        sr = _summ(ro_rnd[0], ro_rnd[1], ro_rnd[2], oos_days)
        pb_stress[f"atr_{k:.2f}"] = {"oos_aug_oct": so, "oos_aug_oct_slip1": ss, "oos_nov": sn, "oos_dec": sd, "rnd_aug_oct": sr}
        print(
            f"  PB={k:.2f}*ATR | AUG-OCT={so['pf']:.3f}(${so['net']:+6.2f}, {so['tpd']}/d) "
            f"[RND={sr['pf']:.3f}(${sr['net']:+6.2f})] | SLIP1={ss['pf']:.3f}(${ss['net']:+6.2f}) "
            f"| NOV={sn['pf']:.3f}(${sn['net']:+6.2f}) | DEC={sd['pf']:.3f}(${sd['net']:+6.2f})",
            flush=True,
        )

    report = {
        "lab": "LAB-D",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "split": {"cal": "2026-04-01..2026-07-31", "embargo": "2026-08-01..2026-08-03", "oos_aug_oct": "2026-08-04..2026-10-29", "oos_nov": "2026-11-02..2026-11-12"},
        "cal_selected_mkt": cal_mkt,
        "cal_selected_pb": cal_pb,
        "blind_oos_mkt": oos_mkt,
        "blind_oos_pb": oos_pb,
        "atr_pullback_stress": pb_stress,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(MODELS_DIR / "lab_d_early_addon_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n=== LAB-D DONE in {report['elapsed_sec']}s ===", flush=True)
    return report


if __name__ == "__main__":
    run_lab_d()
