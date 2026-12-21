#!/usr/bin/env python3
"""
btc_rr_reversal_research_oos.py
===============================
2. körös kvantitatív OOS bizonyítás: R:R >= 0.75 + Zuhanó-kés Kapu + Intézményi Abszorpció.

Összehasonlított stratégiák (0.01 lot / egység, valós IC Markets spread + késleltetés):
  R0_OLD_S2_KNIFE_CATCH     : Régi S2 (vakon belépés túlnyúlásnál, korai +$1.20 aratás -> R:R=0.39)
  R1_REVERSAL_GATE_MEAN_TGT : Zuhanó-kés kapu (várja az 5m megállást/fordulót) + EMA60/+$2.20 cél (R:R>=0.75)
  R2_24H_TREND_TURN_RUNNER  : 24h intézményi trend + H4 stop-hunt 5m forduló + szimmetrikus -$2.40/+$2.40 runner
  R3_LIVE_ABSORPTION_GATE   : Élő adaton: R1 + SIGINT Abszorpció/Toporgás (cvd_60s vs fut_ret_60s + fordulat)
"""
import datetime
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_fa_lgbm_mcts_chain.btc_eval_tonight_battlefield_oos import _MetricsBroker
from btc_fa_lgbm_mcts_chain.btc_macro_ambush_research_oos import (
    PARQUET_PATH,
    _build_causal_tick_macro,
    _compute_stats,
    _prepare_m1_arrays,
)
from btc_fa_lgbm_mcts_chain.btc_train_phase3_sigint_fa_lgbm_mcts import (
    SIGINT_JSONL,
    CausalSigintStream,
    _compute_tiered_floor,
    load_sigint_rows,
)

REPORT_OUT = "/data/LGBM_copilot/state/btc_rr_reversal_research_report.json"


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _signal_m1_rr(
    strat: str,
    ema240: float,
    ema1440: float,
    std60: float,
    std240: float,
    z60: float,
    z240: float,
    r5: float,
) -> Tuple[int, str, float]:
    if strat == "R0_OLD_S2_KNIFE_CATCH":
        dbl = abs(z60) >= 2.5 and abs(z240) >= 1.8 and (z60 * z240) > 0.0
        if dbl or abs(z60) >= 2.8:
            return (-1 if z60 > 0 else 1), "OLD_FADE", round(0.9 * std60, 2)
        return 0, "", 0.0

    if strat in ("R1_REVERSAL_GATE_MEAN_TGT", "R3_LIVE_ABSORPTION_GATE"):
        armed_dir = 0
        if abs(z60) >= 2.4 or abs(z240) >= 2.0:
            z_ref = z60 if abs(z60) >= abs(z240) else z240
            armed_dir = -1 if z_ref > 0 else 1
        # Zuhanó-kés kapu: CSAK ha az 5m lendület már megfordult irányba!
        if armed_dir != 0 and (r5 * armed_dir) >= 0.15 * std60:
            return armed_dir, "REV_MEAN", round(0.8 * std60, 2)
        return 0, "", 0.0

    if strat == "R2_24H_TREND_TURN_RUNNER":
        diff_m = ema240 - ema1440
        trend24 = (1 if diff_m > 0 else -1) if abs(diff_m) >= max(180.0, 1.2 * std240) else 0
        if trend24 != 0 and (z240 * trend24) <= -1.3 and (r5 * trend24) >= 0.15 * std60:
            return trend24, "TREND_TURN", round(1.0 * std60, 2)
        return 0, "", 0.0

    return 0, "", 0.0


def run_m1_rr(data: Dict[str, np.ndarray], i_start: int, i_end: int, strat: str) -> Dict[str, Any]:
    h, l, c, spr = data["h"], data["l"], data["c"], data["spr"]
    is_gap, cont_1440 = data["is_gap"], data["cont_1440"]
    ema60, ema240, ema1440 = data["ema60"], data["ema240"], data["ema1440"]
    std60, std240 = data["std60"], data["std240"]
    z60, z240, r_5m = data["z60"], data["z240"], data["r_5m"]

    positions: List[Dict[str, Any]] = []
    pendings: List[Dict[str, Any]] = []
    realized = 0.0
    peak_eq = 0.0
    max_dd = 0.0
    basket_pnls: List[float] = []
    trades = 0
    cooldown_until = 0
    trail_active = False
    trail_peak = 0.0

    def _close_basket(bid_p: float, ask_p: float) -> None:
        nonlocal realized, trail_active, trail_peak
        pnl = 0.0
        for p in positions:
            lm = p["lot"] / 0.01
            pnl += ((bid_p - p["price"]) if p["dir"] == 1 else (p["price"] - ask_p)) * 0.01 * lm
        realized += pnl
        if positions:
            basket_pnls.append(pnl)
        positions.clear()
        pendings.clear()
        trail_active = False
        trail_peak = 0.0

    for i in range(max(1445, i_start), min(len(c), i_end)):
        sp_i = spr[i]
        bid_c, ask_c = c[i], c[i] + sp_i
        bid_hi, bid_lo = h[i], l[i]
        ask_hi, ask_lo = h[i] + sp_i, l[i] + sp_i

        if is_gap[i]:
            if positions:
                _close_basket(c[i - 1], c[i - 1] + spr[i - 1])
            pendings.clear()
            cooldown_until = i + 10
            continue

        if pendings and len(positions) < 2:
            rem_p = []
            for o in pendings:
                filled = (o["dir"] == 1 and ask_lo <= o["price"]) or (o["dir"] == -1 and bid_hi >= o["price"])
                if filled:
                    positions.append({"dir": o["dir"], "price": o["price"], "lot": o["lot"], "open_i": i})
                    trades += 1
                else:
                    o["age"] += 1
                    if o["age"] <= 60:
                        rem_p.append(o)
            pendings = rem_p

        if positions:
            p_dir = positions[0]["dir"]
            worst_pl = best_pl = close_pl = 0.0
            for p in positions:
                lm = p["lot"] / 0.01
                if p_dir == 1:
                    worst_pl += (bid_lo - p["price"]) * 0.01 * lm
                    best_pl += (bid_hi - p["price"]) * 0.01 * lm
                    close_pl += (bid_c - p["price"]) * 0.01 * lm
                else:
                    worst_pl += (p["price"] - ask_hi) * 0.01 * lm
                    best_pl += (p["price"] - ask_lo) * 0.01 * lm
                    close_pl += (p["price"] - ask_c) * 0.01 * lm

            n_legs = len(positions)
            if strat == "R0_OLD_S2_KNIFE_CATCH":
                sl_cap = -2.00 if n_legs == 1 else -3.20
                trail_thr = 1.20
                floor_min = 0.90
                max_hold = 180
            elif strat == "R1_REVERSAL_GATE_MEAN_TGT":
                sl_cap = -2.20 if n_legs == 1 else -3.20
                trail_thr = 2.20
                floor_min = 1.80
                max_hold = 240
            else:
                sl_cap = -2.40 if n_legs == 1 else -3.40
                trail_thr = 2.40
                floor_min = 1.95
                max_hold = 360

            age_bars = i - positions[0]["open_i"]
            if worst_pl <= sl_cap:
                realized += sl_cap
                basket_pnls.append(sl_cap)
                positions.clear(); pendings.clear()
                trail_active = False; trail_peak = 0.0
                cooldown_until = i + 15
            elif age_bars >= max_hold:
                _close_basket(bid_c, ask_c)
                cooldown_until = i + 10
            else:
                # EMA60/EMA240 egyensúly elérése jó plusznál (>= $1.40) -> trail aktiválása / célár
                at_eq = (
                    strat == "R1_REVERSAL_GATE_MEAN_TGT"
                    and ((p_dir == 1 and bid_hi >= ema60[i]) or (p_dir == -1 and ask_lo <= ema60[i]))
                    and close_pl >= 1.50
                )
                if not trail_active and (best_pl >= trail_thr or at_eq):
                    trail_active = True
                    trail_peak = max(best_pl, close_pl)
                if trail_active:
                    trail_peak = max(trail_peak, best_pl)
                    fl = _compute_tiered_floor(trail_peak) if trail_peak >= 3.00 else round(max(floor_min if trail_peak >= trail_thr else 1.20, trail_peak * 0.80), 2)
                    if close_pl <= fl or worst_pl <= fl - 0.15:
                        exit_pl = max(fl - 0.10, min(close_pl, fl))
                        realized += exit_pl
                        basket_pnls.append(exit_pl)
                        positions.clear(); pendings.clear()
                        trail_active = False; trail_peak = 0.0
                        cooldown_until = i + 10

        float_c = 0.0
        for p in positions:
            lm = p["lot"] / 0.01
            float_c += ((bid_c - p["price"]) if p["dir"] == 1 else (p["price"] - ask_c)) * 0.01 * lm
        eq = realized + float_c
        if eq > peak_eq:
            peak_eq = eq
        max_dd = max(max_dd, peak_eq - eq)

        if positions or not cont_1440[i] or i < cooldown_until:
            continue

        s_dir, _, l2_dist = _signal_m1_rr(
            strat, ema240[i], ema1440[i], std60[i], std240[i], z60[i], z240[i], r_5m[i]
        )
        if s_dir != 0:
            epx = ask_c if s_dir == 1 else bid_c
            positions.append({"dir": s_dir, "price": epx, "lot": 0.01, "open_i": i})
            trades += 1
            if l2_dist > 0.0:
                l2_px = round((epx - l2_dist) if s_dir == 1 else (epx + l2_dist), 2)
                pendings.append({"dir": s_dir, "price": l2_px, "lot": 0.01, "age": 0})

    if positions:
        last_i = min(len(c) - 1, i_end - 1)
        _close_basket(c[last_i], c[last_i] + spr[last_i])

    return _compute_stats(basket_pnls, max_dd, trades, strat)


def _compute_absorption_arr(stream: CausalSigintStream) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kiszámolja minden tickre az élő abszorpciós jelet (cvd_60s vs fut_ret_60s + obi10), r_15s-t és cvd_15s-t."""
    n = stream.n
    abs_arr = np.zeros(n, dtype=np.float64)
    r15_arr = np.zeros(n, dtype=np.float64)
    cvd15_arr = np.zeros(n, dtype=np.float64)
    for k, r in enumerate(stream.rows):
        cvd60 = float(r.get("cvd_60s_btc", 0.0) or 0.0)
        cvd15 = float(r.get("cvd_15s_btc", 0.0) or 0.0)
        fut60 = float(r.get("fut_ret_60s", 0.0) or 0.0)
        fut15 = float(r.get("fut_ret_15s", 0.0) or 0.0)
        obi10 = float(r.get("obi_10", 0.0) or 0.0)
        cvd15_arr[k] = cvd15
        r15_arr[k] = fut15
        if abs(cvd60) >= 20.0:
            fd = 1.0 if cvd60 > 0.0 else -1.0
            px_eff = _clamp((fut60 * fd) / max(15.0, abs(cvd60) * 0.80), -1.0, 2.0)
            if px_eff < 0.35:
                mag = math.tanh(abs(cvd60) / 45.0) * _clamp((0.35 - px_eff) / 0.50, 0.0, 1.0) * (1.0 + 0.35 * max(0.0, obi10 * (-fd)))
                abs_arr[k] = _clamp(-fd * mag, -1.0, 1.0)
    return abs_arr, r15_arr, cvd15_arr


def run_tick_rr(
    stream: CausalSigintStream,
    macro: Dict[str, np.ndarray],
    abs_arr: np.ndarray,
    r15_arr: np.ndarray,
    cvd15_arr: np.ndarray,
    idx_start: int,
    strat: str,
) -> Dict[str, Any]:
    brk = _MetricsBroker()
    e240, emac = macro["ema240"], macro["ema_macro"]
    s60, s240 = macro["std60"], macro["std240"]
    z60, z240, r5, ready = macro["z60"], macro["z240"], macro["r5"], macro["ready"]

    basket_pnls: List[float] = []
    cooldown_until = 0.0
    trail_active = False
    trail_peak = 0.0
    pos_open_ts = 0.0
    pend_age: Dict[int, float] = {}

    for k in range(idx_start, stream.n - 1, 2):
        now_t = float(stream.ts[k])
        b_k = float(stream.ic_bid[k])
        a_k = float(stream.ic_ask[k])
        _, float_pl, _ = brk.step_market(b_k, a_k, now_t)

        for o in list(brk.pendings):
            otk = o["ticket"]
            if otk not in pend_age:
                pend_age[otk] = now_t
            elif (now_t - pend_age[otk]) > 3600.0:
                brk.enqueue(f"CANCEL|{otk}", now_t, latency_sec=0.55, is_bot=True)
                pend_age.pop(otk, None)

        if brk.positions:
            n_legs = len(brk.positions)
            if strat == "R0_OLD_S2_KNIFE_CATCH":
                sl_cap, trail_thr, floor_min, max_hold_s = (-2.00 if n_legs == 1 else -3.20), 1.20, 0.90, 180 * 60.0
            elif strat in ("R1_REVERSAL_GATE_MEAN_TGT", "R3_LIVE_ABSORPTION_GATE"):
                sl_cap, trail_thr, floor_min, max_hold_s = (-2.20 if n_legs == 1 else -3.20), 2.20, 1.80, 240 * 60.0
            else:
                sl_cap, trail_thr, floor_min, max_hold_s = (-2.40 if n_legs == 1 else -3.40), 2.40, 1.95, 360 * 60.0

            if float_pl <= sl_cap or (pos_open_ts > 0.0 and (now_t - pos_open_ts) >= max_hold_s):
                brk.realized += float_pl
                basket_pnls.append(float_pl)
                brk.positions.clear(); brk.pendings.clear(); brk.queue.clear()
                trail_active = False; trail_peak = 0.0; pos_open_ts = 0.0
                cooldown_until = now_t + 900.0
            else:
                if not trail_active and float_pl >= trail_thr:
                    trail_active = True
                    trail_peak = float_pl
                elif trail_active:
                    trail_peak = max(trail_peak, float_pl)
                    fl = _compute_tiered_floor(trail_peak) if trail_peak >= 3.00 else round(max(floor_min, trail_peak * 0.80), 2)
                    if float_pl <= fl:
                        brk.realized += float_pl
                        basket_pnls.append(float_pl)
                        brk.positions.clear(); brk.pendings.clear(); brk.queue.clear()
                        trail_active = False; trail_peak = 0.0; pos_open_ts = 0.0
                        cooldown_until = now_t + 600.0
            continue

        if (not ready[k]) or now_t < cooldown_until or brk.queue or brk.pendings:
            continue

        s_dir, _, l2_dist = _signal_m1_rr(
            strat, e240[k], emac[k], s60[k], s240[k], z60[k], z240[k], r5[k]
        )
        if strat == "R3_LIVE_ABSORPTION_GATE" and s_dir != 0:
            abs_ok = (abs_arr[k] * s_dir) >= 0.25
            flow_turn = (r15_arr[k] * s_dir > 0.0) and (cvd15_arr[k] * s_dir > 0.0)
            if not (abs_ok or flow_turn):
                s_dir = 0
        if s_dir != 0:
            pos_open_ts = now_t
            op = "MARKET_BUY" if s_dir == 1 else "MARKET_SELL"
            brk.enqueue(f"{op}|0.01", now_t, latency_sec=0.55, is_bot=True)
            if l2_dist > 0.0:
                okind = "BUY_LIMIT" if s_dir == 1 else "SELL_LIMIT"
                px_l = round((a_k - l2_dist) if s_dir == 1 else (b_k + l2_dist), 2)
                brk.enqueue(f"{okind}|{px_l:.2f}|0.01", now_t, latency_sec=0.55, is_bot=True)

    b_end, a_end = float(stream.ic_bid[-1]), float(stream.ic_ask[-1])
    _, f_end, _ = brk.step_market(b_end, a_end, float(stream.ts[-1]))
    if brk.positions:
        brk.realized += f_end
        basket_pnls.append(f_end)
        brk.positions.clear()

    return _compute_stats(basket_pnls, brk.max_dd, brk.trades, strat)


def _print_table(title: str, rows: List[Dict[str, Any]]) -> None:
    print(f"\n─── {title} ───")
    for r in rows:
        print(
            f"  {r['strategy']:27s} | PnL=${r['pnl']:+7.2f} | DD=${r['max_dd']:6.2f} | PnL/DD={r['pnl_dd']:+5.2f} | "
            f"PF={r['pf']:4.2f} | W%={r['win_rate']:4.1f}% ({r['baskets']:3d} kosár, {r['trades']:4d} köt) | "
            f"AvgW=${r['avg_win']:+5.2f} AvgL=${r['avg_loss']:+5.2f} (R:R={r['rr']:4.2f}) | Worst=${r['worst']:+6.2f}"
        )


def main() -> None:
    t0 = time.perf_counter()
    m1_strats = [
        "R0_OLD_S2_KNIFE_CATCH",
        "R1_REVERSAL_GATE_MEAN_TGT",
        "R2_24H_TREND_TURN_RUNNER",
    ]
    tick_strats = m1_strats + ["R3_LIVE_ABSORPTION_GATE"]

    df = pd.read_parquet(PARQUET_PATH)
    m1 = _prepare_m1_arrays(df)
    n_m1 = len(m1["c"])
    i_tr_end = int(0.60 * n_m1)
    i_oos_start = i_tr_end + 1440

    res_m1_is = [run_m1_rr(m1, 1445, i_tr_end, s) for s in m1_strats]
    res_m1_oos = [run_m1_rr(m1, i_oos_start, n_m1, s) for s in m1_strats]
    _print_table(f"PART A1: 7.5-Month M1 IN-SAMPLE ({i_tr_end:,} bars)", res_m1_is)
    _print_table(f"PART A2: 3-Month M1 BLIND OOS ({n_m1 - i_oos_start:,} bars)", res_m1_oos)

    rows_sig = load_sigint_rows(SIGINT_JSONL)
    stream = CausalSigintStream(rows_sig)
    macro_tick = _build_causal_tick_macro(stream)
    abs_arr, r15_arr, cvd15_arr = _compute_absorption_arr(stream)
    idx_ready = int(np.argmax(macro_tick["ready"]))
    tz = datetime.timezone(datetime.timedelta(hours=1))
    t_tonight = float(datetime.datetime(2026, 12, 14, 21, 50, 0, tzinfo=tz).timestamp())
    idx_tonight = int(np.searchsorted(stream.ts, t_tonight, side="left"))

    res_tick_all = [run_tick_rr(stream, macro_tick, abs_arr, r15_arr, cvd15_arr, idx_ready, s) for s in tick_strats]
    res_tonight = [run_tick_rr(stream, macro_tick, abs_arr, r15_arr, cvd15_arr, idx_tonight, s) for s in tick_strats]
    _print_table(f"PART B1: Live 0.5s Tick Stream ({stream.n - idx_ready:,} ticks)", res_tick_all)
    _print_table(f"PART B2: Tonight Battlefield 21:50->end ({stream.n - idx_tonight:,} ticks)", res_tonight)

    report = {
        "m1_in_sample": res_m1_is,
        "m1_blind_oos": res_m1_oos,
        "live_ticks_all": res_tick_all,
        "tonight_battlefield_2150": res_tonight,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    os.makedirs(os.path.dirname(REPORT_OUT), exist_ok=True)
    with open(REPORT_OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n✅ Kész ({report['elapsed_sec']}s) -> {REPORT_OUT}")


if __name__ == "__main__":
    main()
