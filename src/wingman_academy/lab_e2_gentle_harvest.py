#!/usr/bin/env python3
"""
lab_e2_gentle_harvest.py — Quick follow-up to LAB-E testing spread-aware GENTLE
chop harvest (never micro-tight +$0.06 stops!) vs BASE_STATIC on 167M ticks.

Same strict split: CAL (Apr-Jul) -> 3d embargo -> blind AUG-OCT, NOV 870MB, DEC LIVE_L2.
"""
from __future__ import annotations

import json
import pickle
import sys
import time
import warnings
from datetime import datetime, timezone

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from numba import njit

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy import BAR_SEC, CACHE_APR_OCT_NPZ, CACHE_NOV_EXAM_NPZ, LOT_SIZE, MODELS_DIR
from wingman_academy.academy_final_exam_ticks import load_1s_npz, load_dec_live_l2_as_1s, normalize_spread_to_today
from btc_v9_guerrilla.features import resample_1s_to_5m_bars
from wingman_academy.lab_e_adaptive_chop_runner_exit import _summ, build_signals_and_regime, score_5m_full_causal


@njit(cache=False)
def sim_gentle_exit_1s(
    s1_ts, bid_last, ask_last, bid_min, bid_max, ask_min, ask_max,
    ev_close_ts, ev_s1_start, ev_side, ev_atr, ev_is_mom,
    pb_atr_k, chop_tp, chop_be_arm, chop_be_lock, chop_hold_s,
    mom_tp, mom_be_arm, mom_tr_arm, mom_tr_dist,
    c_cut_sec=120, c_cut_pts=70.0, sl_pts=180.0, lot_size=0.01,
    extra_slip=0.0, max_spread=12.0, max_gap_sec=60,
):
    n_ev = len(ev_side)
    n_s1 = len(s1_ts)
    filled = np.zeros(n_ev, dtype=np.int8)
    net_usd = np.zeros(n_ev, dtype=np.float64)
    exit_ts = np.zeros(n_ev, dtype=np.int64)
    reason = np.zeros(n_ev, dtype=np.int8)
    hold_sec = np.zeros(n_ev, dtype=np.float64)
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
        atr = ev_atr[e] if ev_atr[e] > 10.0 else 100.0
        is_mom = ev_is_mom[e] == 1

        pb_pts = pb_atr_k * atr
        if pb_pts < 15.0:
            pb_pts = 15.0
        elif pb_pts > 60.0:
            pb_pts = 60.0
        m0 = 0.5 * (bid_last[i0] + ask_last[i0])
        dl = s1_ts[i0] + 120
        found = False
        i_ent = i0
        j = i0 + 1
        while j < n_s1 and s1_ts[j] <= dl:
            if s1_ts[j] - s1_ts[j - 1] > max_gap_sec:
                break
            if (0.5 * (bid_last[j] + ask_last[j]) - m0) * side <= -pb_pts:
                if (ask_last[j] - bid_last[j]) <= max_spread:
                    i_ent = j
                    found = True
                    break
            j += 1
        if not found:
            continue

        t_ent = s1_ts[i_ent]
        entry_px = (ask_last[i_ent] + extra_slip) if side == 1 else (bid_last[i_ent] - extra_slip)
        stop_pts = -sl_pts
        tp_pts = mom_tp if is_mom else chop_tp
        max_h = 900 if is_mom else chop_hold_s
        be_arm = mom_be_arm if is_mom else chop_be_arm
        be_lock = 15.0 if is_mom else chop_be_lock
        tr_arm = mom_tr_arm if is_mom else 1e9
        tr_dist = mom_tr_dist if is_mom else 1e9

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
                cls_prev = (bid_last[k - 1] - extra_slip) if side == 1 else (ask_last[k - 1] + extra_slip)
                ex_pts = (cls_prev - entry_px) * side
                ex_t = s1_ts[k - 1]
                rsn = 3
                break
            if side == 1:
                adv_pts = (bid_min[k] - extra_slip) - entry_px
                fav_pts = (bid_max[k] - extra_slip) - entry_px
                cls_pts = (bid_last[k] - extra_slip) - entry_px
            else:
                adv_pts = entry_px - (ask_max[k] + extra_slip)
                fav_pts = entry_px - (ask_min[k] + extra_slip)
                cls_pts = entry_px - (ask_last[k] + extra_slip)
            if adv_pts <= stop_pts:
                ex_pts = stop_pts
                ex_t = tk
                rsn = -1 if stop_pts < 0.0 else 2
                break
            if fav_pts >= tp_pts:
                ex_pts = tp_pts
                ex_t = tk
                rsn = 1
                break
            if fav_pts > peak_pts:
                peak_pts = fav_pts
            if peak_pts >= be_arm and be_lock > stop_pts:
                stop_pts = be_lock
            if peak_pts >= tr_arm:
                lvl = peak_pts - tr_dist
                if lvl > stop_pts:
                    stop_pts = lvl
            if c_cut_sec > 0 and (not cut_checked) and elapsed >= c_cut_sec:
                cut_checked = True
                if cls_pts <= -c_cut_pts and peak_pts < 25.0:
                    ex_pts = cls_pts
                    ex_t = tk
                    rsn = -2
                    break
            if elapsed >= max_h:
                ex_pts = cls_pts
                ex_t = tk
                rsn = 0
                break
            k += 1
        if k >= n_s1 and rsn == 0:
            cls_end = (bid_last[n_s1 - 1] - extra_slip) if side == 1 else (ask_last[n_s1 - 1] + extra_slip)
            ex_pts = (cls_end - entry_px) * side
            ex_t = s1_ts[n_s1 - 1]
        filled[e] = 1
        net_usd[e] = ex_pts * lot_size
        exit_ts[e] = ex_t
        reason[e] = rsn
        hold_sec[e] = float(max(0, ex_t - t_ent))
        next_free_ts = ex_t
    return filled, net_usd, exit_ts, reason, hold_sec


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    apr_1s, _ = load_1s_npz(CACHE_APR_OCT_NPZ)
    nov_1s, _ = load_1s_npz(CACHE_NOV_EXAM_NPZ)
    dec_1s = load_dec_live_l2_as_1s()
    apr_spd5 = normalize_spread_to_today(apr_1s, 5.0)
    nov_spd5 = normalize_spread_to_today(nov_1s, 5.0)
    wc = json.loads((MODELS_DIR / "academy03_winner_config.json").read_text())
    q_run = float(wc.get("q_mfe_run", 0.77))
    tcn26 = torch.load(MODELS_DIR / "academy01_tcn_pre2026.pt", map_location="cpu", weights_only=False)
    tcnN = torch.load(MODELS_DIR / "academy01_tcn_pre_nov2026.pt", map_location="cpu", weights_only=False)
    smc26 = pickle.load(open(MODELS_DIR / "academy02_smc_pre2026.pkl", "rb"))
    smcN = pickle.load(open(MODELS_DIR / "academy02_smc_pre_nov2026.pkl", "rb"))

    b5_apr = resample_1s_to_5m_bars(apr_1s["ts"].astype(np.float64), 0.5 * (apr_1s["bid_last"] + apr_1s["ask_last"]), bar_sec=BAR_SEC, drop_incomplete_last=True)
    b5_nov = resample_1s_to_5m_bars(nov_1s["ts"].astype(np.float64), 0.5 * (nov_1s["bid_last"] + nov_1s["ask_last"]), bar_sec=BAR_SEC, drop_incomplete_last=True)
    b5_dec = resample_1s_to_5m_bars(dec_1s["ts"].astype(np.float64), 0.5 * (dec_1s["bid_last"] + dec_1s["ask_last"]), bar_sec=BAR_SEC, drop_incomplete_last=True)
    sc_apr = score_5m_full_causal(b5_apr, tcn26, smc26, q_run, device)
    sc_nov = score_5m_full_causal(b5_nov, tcnN, smcN, q_run, device)
    sc_dec = score_5m_full_causal(b5_dec, tcnN, smcN, q_run, device)

    cal_end = int(pd.Timestamp("2026-08-01T00:00:00Z").timestamp())
    oos_start = int(pd.Timestamp("2026-08-04T00:00:00Z").timestamp())
    ev_cal = build_signals_and_regime(sc_apr, "SIG_STRICT", 1.15, 0, cal_end)
    ev_oos = build_signals_and_regime(sc_apr, "SIG_STRICT", 1.15, oos_start, 2_000_000_000)
    ev_nov = build_signals_and_regime(sc_nov, "SIG_STRICT", 1.15, 0, 2_000_000_000)
    ev_dec = build_signals_and_regime(sc_dec, "SIG_STRICT", 1.15, 0, 2_000_000_000)
    nov_days = float((nov_1s["ts"][-1] - nov_1s["ts"][0]) / 86400.0)
    dec_days = float((dec_1s["ts"][-1] - dec_1s["ts"][0]) / 86400.0)

    # Candidate gentle spread-aware policies: (name, chop_tp, chop_be_arm, chop_be_lock, chop_hold, mom_tp, mom_be_arm, mom_tr_arm, mom_tr_dist)
    cands = [
        ("BASE_120_NOLOCK", 120.0, 1e9, 0.0, 360, 120.0, 1e9, 1e9, 1e9),
        ("BASE_PLUS_MOM_RUNNER", 120.0, 1e9, 0.0, 360, 350.0, 90.0, 120.0, 55.0),
        ("GENTLE_CHOP90_LOCK60", 90.0, 60.0, 18.0, 360, 350.0, 85.0, 115.0, 50.0),
        ("GENTLE_CHOP100_LOCK75", 100.0, 75.0, 28.0, 360, 350.0, 90.0, 120.0, 55.0),
        ("GENTLE_CHOP120_LOCK80", 120.0, 80.0, 30.0, 360, 350.0, 90.0, 120.0, 55.0),
        ("GENTLE_CHOP120_LOCK65", 120.0, 65.0, 15.0, 360, 350.0, 90.0, 120.0, 55.0),
        ("HOLD480_NOLOCK", 120.0, 1e9, 0.0, 480, 350.0, 90.0, 120.0, 55.0),
        ("HOLD480_LOCK80", 120.0, 80.0, 30.0, 480, 350.0, 90.0, 120.0, 55.0),
    ]

    def _ev(s1, ev, cfg, days, slip=0.0):
        cts, sd, at, im = ev
        idx = np.searchsorted(s1["ts"], cts, side="right")
        r = sim_gentle_exit_1s(
            s1["ts"], s1["bid_last"], s1["ask_last"], s1["bid_min"], s1["bid_max"], s1["ask_min"], s1["ask_max"],
            cts, idx, sd, at, im, 0.25, *cfg[1:], 120, 70.0, 180.0, LOT_SIZE, slip, 12.0, 60,
        )
        return _summ(*r, days)

    print("=== LAB-E2: GENTLE SPREAD-AWARE HARVEST + MOMENTUM RUNNER (SIG_STRICT cs=1.15 pb=0.25) ===", flush=True)
    rows = []
    for cfg in cands:
        sc_ = _ev(apr_spd5, ev_cal, cfg, 122.0, 0.0)
        so = _ev(apr_spd5, ev_oos, cfg, 87.0, 0.0)
        ss = _ev(apr_spd5, ev_oos, cfg, 87.0, 1.0)
        sn = _ev(nov_spd5, ev_nov, cfg, nov_days, 0.0)
        sd = _ev(dec_1s, ev_dec, cfg, dec_days, 0.0)
        rows.append({"name": cfg[0], "params": cfg[1:], "cal": sc_, "oos_aug_oct": so, "slip1": ss, "nov": sn, "dec": sd})
        print(
            f"  {cfg[0]:22s} | CAL={sc_['pf']:.3f}(${sc_['net']:+6.2f},WR={sc_['wr']:4.1f}%) | "
            f"AUG-OCT={so['pf']:.3f}(${so['net']:+6.2f},WR={so['wr']:4.1f}%) | SLIP1={ss['pf']:.3f}(${ss['net']:+5.2f}) | "
            f"NOV={sn['pf']:.3f}(${sn['net']:+5.2f}) | DEC={sd['pf']:.3f}(${sd['net']:+5.2f})",
            flush=True,
        )
    # Pick strictly by CAL score (net - 0.5 * dd)
    best_cal = max(rows, key=lambda x: x["cal"]["score"])
    print(f"\n[CAL WINNER] {best_cal['name']} -> AUG-OCT=${best_cal['oos_aug_oct']['net']:+.2f} NOV=${best_cal['nov']['net']:+.2f} DEC=${best_cal['dec']['net']:+.2f}", flush=True)
    with open(MODELS_DIR / "lab_e2_gentle_harvest_report.json", "w", encoding="utf-8") as f:
        json.dump({"generated_utc": datetime.now(timezone.utc).isoformat(), "rows": rows, "cal_winner": best_cal, "elapsed_sec": round(time.time() - t0, 2)}, f, indent=2)


if __name__ == "__main__":
    main()
