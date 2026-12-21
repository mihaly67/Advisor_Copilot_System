#!/usr/bin/env python3
"""
btc_macro_ambush_research_oos.py
================================
Szigorúan ok-okozati (zero-leakage) kvantitatív kutatás és vak OOS bizonyítás:
A 2 empirikusan felfedezett intézményi BTCUSD él tesztelése 7.5 hónapos M1 + 26.6h élő tick adaton.

Stratégiák (mind 0.01 lot / egység):
  S0_MICRO_CHASE           : Kisember / régi bot (5m kitörés üldözése, szűk -$0.90 SL, +$1.00 TP)
  S1_24H_TREND_H4_PULLBACK : 24h intézményi trend (EMA240 vs EMA1440) + H4 stop-hunt visszahúzásba lépés (+2. láb diszkonton)
  S2_EXHAUSTION_DISCOUNT   : Túlnyúlt H1/H4 kifulladás megvétele/eladása (|z60|>=2.5 & |z240|>=1.8 vagy |z60|>=2.8) + 2. limit láb
  S3_INSTITUTIONAL_HYBRID  : S1 prioritással (24h trend + H4 sweep), különben S2 (extrém kifulladás), széles SL & lépcsős runner
"""
import datetime
import json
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
from btc_fa_lgbm_mcts_chain.btc_train_phase3_sigint_fa_lgbm_mcts import (
    SIGINT_JSONL,
    CausalSigintStream,
    _compute_tiered_floor,
    load_sigint_rows,
)

PARQUET_PATH = "/data/LGBM_copilot/data/btc_m1_halfyear_cache.parquet"
REPORT_OUT = "/data/LGBM_copilot/state/btc_macro_ambush_research_report.json"


def _compute_stats(pnls: List[float], max_dd: float, trades: int, name: str) -> Dict[str, Any]:
    total = float(sum(pnls))
    wins = [x for x in pnls if x >= 0.0]
    losses = [x for x in pnls if x < 0.0]
    gw = float(sum(wins))
    gl = abs(float(sum(losses)))
    pf = (gw / gl) if gl > 1e-9 else (10.0 if gw > 0 else 0.0)
    avg_w = float(np.mean(wins)) if wins else 0.0
    avg_l = float(np.mean(losses)) if losses else 0.0
    rr = abs(avg_w / avg_l) if avg_l < -1e-9 else 0.0
    wr = (100.0 * len(wins) / len(pnls)) if pnls else 0.0
    worst = float(min(pnls)) if pnls else 0.0
    return {
        "strategy": name,
        "pnl": round(total, 2),
        "max_dd": round(float(max_dd), 2),
        "pnl_dd": round(total / max(0.5, float(max_dd)), 2),
        "pf": round(pf, 2),
        "baskets": int(len(pnls)),
        "trades": int(trades),
        "win_rate": round(wr, 1),
        "avg_win": round(avg_w, 2),
        "avg_loss": round(avg_l, 2),
        "rr": round(rr, 2),
        "worst": round(worst, 2),
    }


def _trail_floor(peak_usd: float, base_thr: float, tiered: bool = False) -> float:
    if tiered and peak_usd >= 3.00:
        return _compute_tiered_floor(peak_usd)
    return round(max(0.75 * base_thr, peak_usd - max(0.25, 0.22 * peak_usd)), 2)


def _prepare_m1_arrays(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    t = df["time"].to_numpy(dtype=np.int64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    spr = np.maximum(5.0, df["spr_mean"].to_numpy(dtype=np.float64)) if "spr_mean" in df.columns else np.full(len(c), 6.0)

    n = len(c)
    s = pd.Series(c)
    ema60 = s.ewm(span=60, adjust=False).mean().to_numpy(dtype=np.float64)
    ema240 = s.ewm(span=240, adjust=False).mean().to_numpy(dtype=np.float64)
    ema1440 = s.ewm(span=1440, adjust=False).mean().to_numpy(dtype=np.float64)
    std60 = np.maximum(20.0, s.rolling(60).std().bfill().to_numpy(dtype=np.float64))
    std240 = np.maximum(40.0, s.rolling(240).std().bfill().to_numpy(dtype=np.float64))

    z60 = (c - ema60) / std60
    z240 = (c - ema240) / std240
    r_5m = np.zeros(n, dtype=np.float64)
    r_5m[5:] = c[5:] - c[:-5]

    dt = np.diff(t, prepend=t[0] - 60)
    is_gap = (dt > 120).astype(np.int32)
    gap_cs = np.cumsum(is_gap)
    cont_1440 = np.zeros(n, dtype=bool)
    cont_1440[1445:] = (gap_cs[1445:] - gap_cs[5:-1440]) == 0

    return {
        "t": t, "h": h, "l": l, "c": c, "spr": spr,
        "is_gap": is_gap.astype(bool), "cont_1440": cont_1440,
        "ema60": ema60, "ema240": ema240, "ema1440": ema1440,
        "std60": std60, "std240": std240,
        "z60": z60, "z240": z240, "r_5m": r_5m,
    }


def _signal_for_bar(
    strat: str,
    ema240: float,
    ema_macro: float,
    std60: float,
    std240: float,
    z60: float,
    z240: float,
    r5: float,
) -> Tuple[int, str, float]:
    """Visszaadja (irány, mód ['TREND_PB'|'FADE'|'CHASE'], limit_lépés_táv)."""
    if strat == "S0_MICRO_CHASE":
        if abs(r5) >= 1.5 * std60:
            return (1 if r5 > 0 else -1), "CHASE", 0.0
        return 0, "", 0.0

    diff_m = ema240 - ema_macro
    trend_dir = (1 if diff_m > 0 else -1) if abs(diff_m) >= max(200.0, 1.5 * std240) else 0

    if strat in ("S1_24H_TREND_H4_PULLBACK", "S3_INSTITUTIONAL_HYBRID"):
        if trend_dir != 0 and (z240 * trend_dir) <= -1.4 and (r5 * trend_dir) >= -0.3 * std60:
            return trend_dir, "TREND_PB", round(1.2 * std60, 2)
        if strat == "S1_24H_TREND_H4_PULLBACK":
            return 0, "", 0.0

    if strat in ("S2_EXHAUSTION_DISCOUNT", "S3_INSTITUTIONAL_HYBRID"):
        dbl_ext = (abs(z60) >= 2.5 and abs(z240) >= 1.8 and (z60 * z240) > 0.0)
        extreme_h1 = abs(z60) >= 2.8
        if dbl_ext or extreme_h1:
            f_dir = -1 if z60 > 0 else 1
            return f_dir, "FADE", round(0.9 * std60, 2)

    return 0, "", 0.0


def run_m1_strategy(data: Dict[str, np.ndarray], i_start: int, i_end: int, strat: str) -> Dict[str, Any]:
    h, l, c, spr = data["h"], data["l"], data["c"], data["spr"]
    is_gap, cont_1440 = data["is_gap"], data["cont_1440"]
    ema240, ema1440 = data["ema240"], data["ema1440"]
    std60, std240 = data["std60"], data["std240"]
    z60, z240, r_5m = data["z60"], data["z240"], data["r_5m"]

    positions: List[Dict[str, Any]] = []  # {dir, price, lot, open_i}
    pendings: List[Dict[str, Any]] = []   # {dir, price, lot, age}
    realized = 0.0
    peak_eq = 0.0
    max_dd = 0.0
    basket_pnls: List[float] = []
    trades = 0
    cooldown_until = 0
    trail_active = False
    trail_peak = 0.0
    active_mode = ""

    def _close_basket(close_bid: float, close_ask: float) -> None:
        nonlocal realized, trail_active, trail_peak, active_mode
        pnl = 0.0
        for p in positions:
            lm = p["lot"] / 0.01
            pnl += ((close_bid - p["price"]) if p["dir"] == 1 else (p["price"] - close_ask)) * 0.01 * lm
        realized += pnl
        if positions:
            basket_pnls.append(pnl)
        positions.clear()
        pendings.clear()
        trail_active = False
        trail_peak = 0.0
        active_mode = ""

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

        # 1) 2. limit láb teljesülése bar-on belül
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

        # 2) Nyitott pozíciók kezelése
        if positions:
            p_dir = positions[0]["dir"]
            if strat == "S0_MICRO_CHASE":
                e = positions[0]["price"]
                if p_dir == 1:
                    if (bid_lo - e) * 0.01 <= -0.90:
                        realized -= 0.90; basket_pnls.append(-0.90); positions.clear(); cooldown_until = i + 5
                    elif (bid_hi - e) * 0.01 >= 1.00:
                        realized += 1.00; basket_pnls.append(1.00); positions.clear(); cooldown_until = i + 5
                else:
                    if (e - ask_hi) * 0.01 <= -0.90:
                        realized -= 0.90; basket_pnls.append(-0.90); positions.clear(); cooldown_until = i + 5
                    elif (e - ask_lo) * 0.01 >= 1.00:
                        realized += 1.00; basket_pnls.append(1.00); positions.clear(); cooldown_until = i + 5
            else:
                worst_pl = 0.0
                best_pl = 0.0
                close_pl = 0.0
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
                if active_mode == "FADE":
                    sl_cap = -2.00 if n_legs == 1 else -3.20
                    max_hold = 180
                    base_thr = 1.20
                else:
                    sl_cap = -2.40 if n_legs == 1 else -3.80
                    max_hold = 360
                    base_thr = 1.80 if strat == "S1_24H_TREND_H4_PULLBACK" else 1.50

                age_bars = i - positions[0]["open_i"]
                if worst_pl <= sl_cap:
                    realized += sl_cap
                    basket_pnls.append(sl_cap)
                    positions.clear(); pendings.clear()
                    trail_active = False; trail_peak = 0.0; active_mode = ""
                    cooldown_until = i + 15
                elif age_bars >= max_hold:
                    _close_basket(bid_c, ask_c)
                    cooldown_until = i + 10
                else:
                    if not trail_active and best_pl >= base_thr:
                        trail_active = True
                        trail_peak = best_pl
                    if trail_active:
                        trail_peak = max(trail_peak, best_pl)
                        fl = _trail_floor(trail_peak, base_thr, tiered=(strat == "S3_INSTITUTIONAL_HYBRID"))
                        if close_pl <= fl or worst_pl <= fl - 0.15:
                            exit_pl = max(fl - 0.10, min(close_pl, fl))
                            realized += exit_pl
                            basket_pnls.append(exit_pl)
                            positions.clear(); pendings.clear()
                            trail_active = False; trail_peak = 0.0; active_mode = ""
                            cooldown_until = i + 10

        # Equity DD frissítés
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

        s_dir, s_mode, l2_dist = _signal_for_bar(
            strat, ema240[i], ema1440[i], std60[i], std240[i], z60[i], z240[i], r_5m[i]
        )
        if s_dir != 0:
            active_mode = s_mode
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


def _build_causal_tick_macro(stream: CausalSigintStream) -> Dict[str, np.ndarray]:
    """
    Minden egyes tick indexhez (k = 0..n-1) szigorúan ok-okozati lezárt M1 + aktuális mid alapú
    ema60, ema240, ema480, std60, std240, z60, z240, r_5m értékek számítása.
    """
    n = stream.n
    ts = stream.ts
    cb_end = stream.cb_end
    cb_c = stream.cb_c
    n_cb_tot = len(cb_c)

    # Előszámítjuk a lezárt M1 gyertyákra a gördülő EMA-kat és szórásokat (100% ok-okozati!)
    s_cb = pd.Series(cb_c)
    cb_ema60 = s_cb.ewm(span=60, adjust=False).mean().to_numpy(dtype=np.float64)
    cb_ema240 = s_cb.ewm(span=240, adjust=False).mean().to_numpy(dtype=np.float64)
    cb_ema480 = s_cb.ewm(span=480, adjust=False).mean().to_numpy(dtype=np.float64)
    cb_std60 = np.maximum(20.0, s_cb.rolling(60, min_periods=10).std().bfill().to_numpy(dtype=np.float64))
    cb_std240 = np.maximum(40.0, s_cb.rolling(240, min_periods=30).std().bfill().to_numpy(dtype=np.float64))

    ema240_arr = np.zeros(n, dtype=np.float64)
    ema_mac_arr = np.zeros(n, dtype=np.float64)
    std60_arr = np.full(n, 30.0, dtype=np.float64)
    std240_arr = np.full(n, 60.0, dtype=np.float64)
    z60_arr = np.zeros(n, dtype=np.float64)
    z240_arr = np.zeros(n, dtype=np.float64)
    r5_arr = np.zeros(n, dtype=np.float64)
    ready_arr = np.zeros(n, dtype=bool)

    idx_cb = 0
    idx_5m = 0
    a60 = 2.0 / 61.0
    a240 = 2.0 / 241.0
    a480 = 2.0 / 481.0

    for k in range(n):
        t_k = float(ts[k])
        mid_k = float(stream.ic_mid[k])
        while idx_cb < n_cb_tot and cb_end[idx_cb] <= t_k:
            idx_cb += 1
        while idx_5m + 1 < k and ts[idx_5m + 1] <= t_k - 300.0:
            idx_5m += 1
        if (t_k - ts[idx_5m]) >= 240.0 and (t_k - ts[idx_5m]) <= 380.0:
            r5_arr[k] = mid_k - float(stream.ic_mid[idx_5m])

        if idx_cb >= 60:
            last_c = idx_cb - 1
            # Valósidejű utolsó félkész M1 gyertya beleszámítása szigorúan csak mid_k-val
            e60 = a60 * mid_k + (1.0 - a60) * cb_ema60[last_c]
            e240 = a240 * mid_k + (1.0 - a240) * cb_ema240[last_c]
            e480 = a480 * mid_k + (1.0 - a480) * cb_ema480[last_c]
            s60 = cb_std60[last_c]
            s240 = cb_std240[last_c]
            ema240_arr[k] = e240
            ema_mac_arr[k] = e480
            std60_arr[k] = s60
            std240_arr[k] = s240
            z60_arr[k] = (mid_k - e60) / s60
            z240_arr[k] = (mid_k - e240) / s240
            ready_arr[k] = True

    return {
        "ema240": ema240_arr,
        "ema_macro": ema_mac_arr,
        "std60": std60_arr,
        "std240": std240_arr,
        "z60": z60_arr,
        "z240": z240_arr,
        "r5": r5_arr,
        "ready": ready_arr,
    }


def run_tick_strategy(
    stream: CausalSigintStream,
    macro: Dict[str, np.ndarray],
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
    active_mode = ""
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
            if strat == "S0_MICRO_CHASE":
                if float_pl <= -0.90 or float_pl >= 1.00:
                    brk.realized += float_pl
                    basket_pnls.append(float_pl)
                    brk.positions.clear(); brk.pendings.clear(); brk.queue.clear()
                    cooldown_until = now_t + 300.0
            else:
                n_legs = len(brk.positions)
                if active_mode == "FADE":
                    sl_cap = -2.00 if n_legs == 1 else -3.20
                    max_hold_s = 180 * 60.0
                    base_thr = 1.20
                else:
                    sl_cap = -2.40 if n_legs == 1 else -3.80
                    max_hold_s = 360 * 60.0
                    base_thr = 1.80 if strat == "S1_24H_TREND_H4_PULLBACK" else 1.50

                if float_pl <= sl_cap or (pos_open_ts > 0.0 and (now_t - pos_open_ts) >= max_hold_s):
                    brk.realized += float_pl
                    basket_pnls.append(float_pl)
                    brk.positions.clear(); brk.pendings.clear(); brk.queue.clear()
                    trail_active = False; trail_peak = 0.0; pos_open_ts = 0.0; active_mode = ""
                    cooldown_until = now_t + 900.0
                else:
                    if not trail_active and float_pl >= base_thr:
                        trail_active = True
                        trail_peak = float_pl
                    elif trail_active:
                        trail_peak = max(trail_peak, float_pl)
                        fl = _trail_floor(trail_peak, base_thr, tiered=(strat == "S3_INSTITUTIONAL_HYBRID"))
                        if float_pl <= fl:
                            brk.realized += float_pl
                            basket_pnls.append(float_pl)
                            brk.positions.clear(); brk.pendings.clear(); brk.queue.clear()
                            trail_active = False; trail_peak = 0.0; pos_open_ts = 0.0; active_mode = ""
                            cooldown_until = now_t + 600.0
            continue

        if (not ready[k]) or now_t < cooldown_until or brk.queue or brk.pendings:
            continue

        s_dir, s_mode, l2_dist = _signal_for_bar(
            strat, e240[k], emac[k], s60[k], s240[k], z60[k], z240[k], r5[k]
        )
        if s_dir != 0:
            active_mode = s_mode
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
            f"  {r['strategy']:26s} | PnL=${r['pnl']:+7.2f} | DD=${r['max_dd']:6.2f} | PnL/DD={r['pnl_dd']:+5.2f} | "
            f"PF={r['pf']:4.2f} | W%={r['win_rate']:4.1f}% ({r['baskets']:3d} kosár, {r['trades']:4d} köt) | "
            f"AvgW=${r['avg_win']:+5.2f} AvgL=${r['avg_loss']:+5.2f} (R:R={r['rr']:4.2f}) | Worst=${r['worst']:+6.2f}"
        )


def main() -> None:
    t0 = time.perf_counter()
    strats = [
        "S0_MICRO_CHASE",
        "S1_24H_TREND_H4_PULLBACK",
        "S2_EXHAUSTION_DISCOUNT",
        "S3_INSTITUTIONAL_HYBRID",
    ]

    print("1. Loading 7.5-month M1 dataset (btc_m1_halfyear_cache.parquet)...")
    df = pd.read_parquet(PARQUET_PATH)
    m1 = _prepare_m1_arrays(df)
    n_m1 = len(m1["c"])
    i_tr_end = int(0.60 * n_m1)
    i_oos_start = i_tr_end + 1440  # 24h embargo
    print(f"   Bars={n_m1:,} | IN_SAMPLE=[1445..{i_tr_end:,}] | EMBARGO=1440 | BLIND_OOS=[{i_oos_start:,}..{n_m1:,}] (~{(n_m1-i_oos_start)/1440:.1f} days)")

    res_m1_is = [run_m1_strategy(m1, 1445, i_tr_end, s) for s in strats]
    res_m1_oos = [run_m1_strategy(m1, i_oos_start, n_m1, s) for s in strats]
    _print_table(f"PART A1: 7.5-Month M1 IN-SAMPLE Reference ({i_tr_end:,} bars)", res_m1_is)
    _print_table(f"PART A2: 3-Month M1 BLIND OOS ({n_m1 - i_oos_start:,} bars)", res_m1_oos)

    print("\n2. Loading 26.6h live 0.5s tick stream (SIGINT + IC Markets)...")
    rows_sig = load_sigint_rows(SIGINT_JSONL)
    stream = CausalSigintStream(rows_sig)
    macro_tick = _build_causal_tick_macro(stream)

    idx_ready = int(np.argmax(macro_tick["ready"]))
    tz = datetime.timezone(datetime.timedelta(hours=1))
    t_tonight = float(datetime.datetime(2026, 12, 14, 21, 50, 0, tzinfo=tz).timestamp())
    idx_tonight = int(np.searchsorted(stream.ts, t_tonight, side="left"))

    res_tick_all = [run_tick_strategy(stream, macro_tick, idx_ready, s) for s in strats]
    res_tonight = [run_tick_strategy(stream, macro_tick, idx_tonight, s) for s in strats]
    _print_table(f"PART B1: Live 0.5s Tick Stream (H1/H4+H8 active, {stream.n - idx_ready:,} ticks)", res_tick_all)
    _print_table(f"PART B2: Tonight Exact Battlefield 21:50->end ({stream.n - idx_tonight:,} ticks)", res_tonight)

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
    print(f"\n✅ Kutatás kész ({report['elapsed_sec']}s) -> {REPORT_OUT}")


if __name__ == "__main__":
    main()
