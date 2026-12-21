#!/usr/bin/env python3
"""
overnight_leakfree_exam.py
==========================
Szivárgásmentes (strictly causal) múltbeli éjszakai tesztpálya + Optuna önálló betanítás ($20,000):
  - Csak (timestamp, bid, ask) tickeket olvas időrendben; 0% jövő-szivárgás.
  - A kauzális Csartelemző (SMCEngine) + MTFDriftAnalyzer jelek tickre pontosan,
    kizárólag <= now_ts gyertyákból egyszer előszámolhatók, így Optuna gyorsan
    képes betanítani a belépési időzítést (min_score, min_vel, cooldown, TP, vágó).
  - Szigorú In-Sample (2026-12-01 éjszaka) -> Out-of-Sample (2026-12-02 éjszaka) vizsga!
"""

import argparse
import json
import os
import sys
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, "/data/LGBM_copilot/src")
sys.path.insert(0, "/data/LGBM_copilot/src/htf_advisor")

from avellaneda_bait_engine import AvellanedaBaitEngine
from mtf_drift_mcts import MTFDriftAnalyzer, MCTSTacticalSimulator
from replay_walkforward_exam import SimulatedMT5Broker, monte_carlo_bootstrap
from smc_engine import SMCEngine


def prepare_causal_night_data(
    df_all: pd.DataFrame,
    start_ts_str: str,
    end_ts_str: str,
    symbol: str = "XAUUSD",
) -> Dict:
    """Előállítja a szigorúan kauzális (<= now_ts) Csartelemző + MTF jelfolyamot az adott éjszakára."""
    df = df_all[df_all["symbol"] == symbol].sort_values("timestamp").reset_index(drop=True)
    ts_dt = pd.to_datetime(df["timestamp"])
    t_start = pd.to_datetime(start_ts_str)
    t_end = pd.to_datetime(end_ts_str)
    t_warmup = t_start - pd.Timedelta(hours=6)

    df_sub = df[(ts_dt >= t_warmup) & (ts_dt <= t_end)].reset_index(drop=True)
    ts_arr = pd.to_datetime(df_sub["timestamp"]).dt.as_unit("ms").astype("int64").to_numpy() / 1e3
    bids = df_sub["bid"].to_numpy(dtype=float)
    asks = df_sub["ask"].to_numpy(dtype=float)
    start_sec = float(pd.Series([t_start]).dt.as_unit("ms").astype("int64").iloc[0]) / 1e3

    n = len(df_sub)
    scores = np.zeros(n, dtype=float)
    chart_probs = np.full(n, 50, dtype=int)
    in_sweeps = np.zeros(n, dtype=bool)
    has_ssls = np.zeros(n, dtype=bool)
    has_bsls = np.zeros(n, dtype=bool)
    mtf_biases = ["NEUTRAL"] * n
    mtf_strengths = np.zeros(n, dtype=float)

    bars_m1: List[Dict] = []
    cur_bar_bkt = -1
    last_smc_ts = 0.0
    last_mtf_ts = 0.0
    chart_dir, chart_prob, smc_bias = "WAIT", 50, "NEUTRAL"
    has_ssl, has_bsl, in_sweep = False, False, False
    mtf_b, mtf_s = "NEUTRAL", 0.0

    for i in range(n):
        now_ts = float(ts_arr[i])
        mid = 0.5 * (float(bids[i]) + float(asks[i]))
        bkt = int(now_ts // 60.0)
        if bkt != cur_bar_bkt:
            cur_bar_bkt = bkt
            bars_m1.append({"time": bkt * 60, "open": mid, "high": mid, "low": mid, "close": mid})
            if len(bars_m1) > 480:
                bars_m1.pop(0)
        else:
            cb = bars_m1[-1]
            cb["high"] = max(cb["high"], mid)
            cb["low"] = min(cb["low"], mid)
            cb["close"] = mid

        if now_ts >= start_sec:
            if (now_ts - last_smc_ts >= 15.0) and len(bars_m1) >= 25:
                last_smc_ts = now_ts
                try:
                    smc_res = SMCEngine.analyze_micro(pd.DataFrame(bars_m1[-240:]))
                    smc_bias = smc_res.get("local_bias", "NEUTRAL")
                    sp = smc_res.get("state_prediction", {}) or {}
                    chart_dir = str(sp.get("direction", "WAIT"))
                    chart_prob = int(sp.get("probability", 50))
                    sweeps = smc_res.get("sweeps", []) or []
                    has_ssl = any("SSL" in str(s.get("type", "")) for s in sweeps[-2:])
                    has_bsl = any("BSL" in str(s.get("type", "")) for s in sweeps[-2:])
                    in_sweep = has_ssl or has_bsl
                except Exception:
                    pass
            if (now_ts - last_mtf_ts >= 5.0) and len(bars_m1) >= 20:
                last_mtf_ts = now_ts
                md = MTFDriftAnalyzer.analyze(bars_m1, mid)
                mtf_b = str(md.get("bias", "NEUTRAL"))
                mtf_s = float(md.get("strength", 0.0))

        sc = 0.0
        if chart_dir == "BUY":
            sc += max(0.25, (chart_prob - 45) / 100.0)
        elif chart_dir == "SELL":
            sc -= max(0.25, (chart_prob - 45) / 100.0)
        if mtf_b == "BULLISH":
            sc += mtf_s * 0.8
        elif mtf_b == "BEARISH":
            sc -= mtf_s * 0.8
        if smc_bias == "BULLISH":
            sc += 0.25
        elif smc_bias == "BEARISH":
            sc -= 0.25

        scores[i] = sc
        chart_probs[i] = chart_prob
        in_sweeps[i] = in_sweep
        has_ssls[i] = has_ssl
        has_bsls[i] = has_bsl
        mtf_biases[i] = mtf_b
        mtf_strengths[i] = mtf_s

    return {
        "ts_arr": ts_arr,
        "bids": bids,
        "asks": asks,
        "start_sec": start_sec,
        "scores": scores,
        "chart_probs": chart_probs,
        "in_sweeps": in_sweeps,
        "has_ssls": has_ssls,
        "has_bsls": has_bsls,
        "mtf_biases": mtf_biases,
        "mtf_strengths": mtf_strengths,
    }


def run_cached_night(
    cdata: Dict,
    mode: str = "assisted",
    symbol: str = "XAUUSD",
    initial_balance: float = 20000.0,
    rtt_ms: float = 500.0,
    basket_tp: float = 3.50,
    lot_min: float = 0.01,
    lot_max: float = 0.03,
    max_pos: int = 4,
    max_pend: int = 4,
    instant_cooldown: float = 90.0,
    min_stack_gap: float = 1.50,
    still_range_thr: float = 0.35,
    still_vel_thr: float = 0.04,
    min_score: float = 0.50,
    min_vel: float = 0.30,
    wrong_cut_usd: float = 6.00,
    hard_cut_usd: float = 14.00,
    trail_giveback_pct: float = 0.25,
) -> Dict:
    ts_arr = cdata["ts_arr"]
    bids = cdata["bids"]
    asks = cdata["asks"]
    start_sec = cdata["start_sec"]
    scores = cdata["scores"]
    chart_probs = cdata["chart_probs"]
    in_sweeps = cdata["in_sweeps"]
    has_ssls = cdata["has_ssls"]
    has_bsls = cdata["has_bsls"]

    broker = SimulatedMT5Broker(symbol=symbol, initial_balance=initial_balance, rtt_ms=rtt_ms)
    bait = AvellanedaBaitEngine(symbol=symbol, lot_size=lot_min)

    last_instant_entry_ts = 0.0
    last_basket_close_ts = 0.0
    last_wcut_ts = 0.0
    post_wait_until = 0.0
    closed_cd: Dict[int, float] = {}
    recent_mids: List[tuple] = []

    peak_eq = initial_balance
    peak_bal = initial_balance
    max_eq_dd = 0.0
    max_bal_dd = 0.0
    trail_active = False
    trail_peak = 0.0
    instant_entries = 0
    trail_closes = 0
    normal_tp_closes = 0
    mcts_vetoes = 0
    still_skips = 0
    eval_ticks = 0

    for i in range(len(ts_arr)):
        now_ts = float(ts_arr[i])
        bid = float(bids[i])
        ask = float(asks[i])
        mid = 0.5 * (bid + ask)

        recent_mids.append((now_ts, mid))
        while recent_mids and (now_ts - recent_mids[0][0] > 20.0):
            recent_mids.pop(0)
        if now_ts < start_sec:
            bait.record_tick(bid, ask, now_ts)
            continue

        eval_ticks += 1
        broker.on_tick(now_ts, bid, ask)
        live_pos, live_pend, tot_pl, equity = broker.snapshot(bid, ask)

        peak_eq = max(peak_eq, equity)
        peak_bal = max(peak_bal, broker.balance)
        max_eq_dd = max(max_eq_dd, peak_eq - equity)
        max_bal_dd = max(max_bal_dd, peak_bal - broker.balance)

        if len(live_pos) == 0:
            trail_active = False
            trail_peak = 0.0

        sc = float(scores[i])
        if mode == "assisted":
            bias = "BULLISH" if sc >= min_score else ("BEARISH" if sc <= -min_score else "NEUTRAL")
        else:
            bias = "NEUTRAL"

        # 1. Kosár TP + Trend Trailing
        if len(live_pos) >= 1:
            buy_lots = sum(p["lot"] for p in live_pos if p["type"] == "BUY")
            sell_lots = sum(p["lot"] for p in live_pos if p["type"] == "SELL")
            net_dir = "BULLISH" if buy_lots > sell_lots + 1e-6 else ("BEARISH" if sell_lots > buy_lots + 1e-6 else "NEUTRAL")
            aligned_trend = (mode == "assisted" and bias != "NEUTRAL" and net_dir == bias)

            should_close = False
            if tot_pl >= basket_tp and aligned_trend:
                if not trail_active:
                    trail_active = True
                    trail_peak = tot_pl
                else:
                    trail_peak = max(trail_peak, tot_pl)
            elif trail_active:
                trail_peak = max(trail_peak, tot_pl)
                giveback = max(0.80, trail_peak * trail_giveback_pct)
                floor = max(basket_tp * 0.85, trail_peak - giveback)
                if tot_pl <= floor or (bias != "NEUTRAL" and bias != net_dir):
                    should_close = True
                    trail_closes += 1
            elif tot_pl >= basket_tp:
                should_close = True
                normal_tp_closes += 1

            if should_close and (now_ts - last_basket_close_ts >= 2.5):
                last_basket_close_ts = now_ts
                for cmd in ("CEASE_FIRE", "CLOSE_PENDINGS", "CLOSE_PROFIT", "CLOSE_LOSSES"):
                    broker.enqueue_command(cmd, now_ts)
                trail_active = False
                trail_peak = 0.0
                post_wait_until = now_ts + (8.0 if bias != "NEUTRAL" else 15.0)
                continue

        if now_ts < post_wait_until:
            bait.record_tick(bid, ask, now_ts)
            continue

        # 2. Bróker-csend figyelés + Impulzus + Konfluencia Instant Belépő
        v, _, cur_sigma = bait.compute_micro_kinematics()
        range_20s = (
            max(x[1] for x in recent_mids) - min(x[1] for x in recent_mids)
            if len(recent_mids) >= 2
            else 0.0
        )
        if (range_20s < still_range_thr) and (abs(v) < still_vel_thr):
            still_skips += 1
            bait.record_tick(bid, ask, now_ts)
            continue

        in_sw = bool(in_sweeps[i])
        if len(live_pos) < max_pos and (now_ts - last_instant_entry_ts >= instant_cooldown):
            if mode == "blind":
                if abs(v) >= 0.35:
                    i_side = "BUY" if v > 0 else "SELL"
                    ref_p = ask if i_side == "BUY" else bid
                    if all(abs(ref_p - p["price"]) >= min_stack_gap for p in live_pos if p["type"] == i_side):
                        broker.enqueue_command(f"MARKET_{i_side}|{lot_min:.2f}", now_ts)
                        last_instant_entry_ts = now_ts
                        instant_entries += 1
            else:
                # ASSISTED: Csak ha irány-konfluencia ÉS valódi árimpulzus (v a megfelelő irányba >= min_vel) együtt áll fenn!
                vel_aligned = (bias == "BULLISH" and v >= min_vel) or (bias == "BEARISH" and v <= -min_vel)
                if bias in ("BULLISH", "BEARISH") and (vel_aligned or in_sw):
                    i_side = "BUY" if bias == "BULLISH" else "SELL"
                    opp_count = sum(1 for p in live_pos if p["type"] != i_side)
                    ref_p = ask if i_side == "BUY" else bid
                    if opp_count == 0 and all(abs(ref_p - p["price"]) >= min_stack_gap for p in live_pos if p["type"] == i_side):
                        i_lot = lot_max if (abs(sc) >= min_score + 0.20 and (int(chart_probs[i]) >= 60 or in_sw)) else lot_min
                        broker.enqueue_command(f"MARKET_{i_side}|{i_lot:.2f}", now_ts)
                        last_instant_entry_ts = now_ts
                        instant_entries += 1

        # 3. AvellanedaBaitEngine (külön max_pos és max_pend korláttal)
        buy_pl = sum(p["pnl_usd"] for p in live_pos if p["type"] == "BUY")
        sell_pl = sum(p["pnl_usd"] for p in live_pos if p["type"] == "SELL")
        bait_cmds, _ = bait.evaluate_tick(
            bid=bid,
            ask=ask,
            now_ts=now_ts,
            live_positions=live_pos,
            live_pendings=live_pend,
            total_pl=tot_pl,
            local_bias=bias,
            has_ssl_sweep=bool(has_ssls[i]),
            has_bsl_sweep=bool(has_bsls[i]),
            buy_pl=buy_pl,
            sell_pl=sell_pl,
            pending_only=False,
        )
        for bc in bait_cmds:
            parts_bc = bc.split("|")
            op_bc = parts_bc[0]
            if mode == "assisted" and bias in ("BULLISH", "BEARISH"):
                cmd_side = "BUY" if (op_bc == "MARKET_BUY" or op_bc.startswith("BUY_")) else (
                    "SELL" if (op_bc == "MARKET_SELL" or op_bc.startswith("SELL_")) else None
                )
                if (bias == "BEARISH" and cmd_side == "BUY") or (bias == "BULLISH" and cmd_side == "SELL"):
                    mcts_vetoes += 1
                    continue
            if op_bc in ("MARKET_BUY", "MARKET_SELL"):
                if len(live_pos) >= max_pos or (now_ts - last_instant_entry_ts < instant_cooldown):
                    continue
                i_side = "BUY" if op_bc == "MARKET_BUY" else "SELL"
                if mode == "assisted" and ((i_side == "BUY" and v < min_vel * 0.5) or (i_side == "SELL" and v > -min_vel * 0.5)):
                    continue
                ref_p = ask if i_side == "BUY" else bid
                if any(abs(ref_p - p["price"]) < min_stack_gap for p in live_pos if p["type"] == i_side):
                    continue
                last_instant_entry_ts = now_ts
                instant_entries += 1
            if op_bc in ("BUY_LIMIT", "SELL_LIMIT", "BUY_STOP", "SELL_STOP") and (
                len(live_pos) >= max_pos or len(live_pend) >= max_pend
            ):
                continue
            broker.enqueue_command(bc, now_ts)

        # 4. Vágók
        has_both = any(x["type"] == "BUY" for x in live_pos) and any(x["type"] == "SELL" for x in live_pos)
        hedge_protected = has_both and tot_pl > -35.0
        for p in live_pos:
            tk = p["ticket"]
            if now_ts - closed_cd.get(tk, 0.0) < 6.0:
                continue
            age = now_ts - p["open_ts"]
            pnl_u = p["pnl_usd"]
            is_wrong = (
                not hedge_protected
                and age >= 60.0
                and (now_ts - last_wcut_ts >= 45.0)
                and (
                    (p["type"] == "SELL" and bias == "BULLISH" and pnl_u <= -abs(wrong_cut_usd))
                    or (p["type"] == "BUY" and bias == "BEARISH" and pnl_u <= -abs(wrong_cut_usd))
                )
            )
            is_hard = (pnl_u <= -abs(hard_cut_usd)) and (tot_pl <= -15.0)
            if is_wrong or is_hard:
                broker.enqueue_command(f"CLOSE_POS|{tk}", now_ts)
                closed_cd[tk] = now_ts
                if is_wrong:
                    last_wcut_ts = now_ts

    _, _, _, final_eq = broker.snapshot(float(bids[-1]), float(asks[-1]))
    trades = broker.closed_trades
    wins = [t["pnl_usd"] for t in trades if t["pnl_usd"] > 0]
    losses = [t["pnl_usd"] for t in trades if t["pnl_usd"] < 0]
    pf = round(sum(wins) / abs(sum(losses)), 2) if losses else (99.0 if wins else 0.0)
    win_rate = round((len(wins) / len(trades)) * 100.0, 1) if trades else 0.0
    mc = monte_carlo_bootstrap([t["pnl_usd"] for t in trades], initial_balance=initial_balance, n_sims=500)

    return {
        "mode": mode,
        "ticks": eval_ticks,
        "net_pl": round(final_eq - initial_balance, 2),
        "final_balance": round(broker.balance, 2),
        "final_equity": round(final_eq, 2),
        "max_eq_dd": round(max_eq_dd, 2),
        "max_bal_dd": round(max_bal_dd, 2),
        "trades": len(trades),
        "win_rate": win_rate,
        "pf": pf,
        "instant_entries": instant_entries,
        "trail_closes": trail_closes,
        "normal_tp_closes": normal_tp_closes,
        "vetoes": mcts_vetoes,
        "still_skips": still_skips,
        "mc_p_profit": mc["p_profit"],
        "mc_median_pl": mc["median_pl"],
    }


def main():
    ap = argparse.ArgumentParser(description="Szivárgásmentes Éjszakai Tesztpálya + Optuna Betanítás ($20,000)")
    ap.add_argument("--csv", default="/data/LGBM_copilot/logs/grid55_analytics.csv")
    ap.add_argument("--symbol", default="XAUUSD")
    ap.add_argument("--balance", type=float, default=20000.0)
    ap.add_argument("--rtt-ms", type=float, default=500.0)
    ap.add_argument("--optuna-trials", type=int, default=40)
    args = ap.parse_args()

    df_all = pd.read_csv(args.csv)
    print("⏳ Kauzális Csartelemző + MTF jelfolyam előkészítése (0% szivárgás)...")
    c_n1 = prepare_causal_night_data(df_all, "2026-12-01 00:00:00", "2026-12-01 06:00:00", args.symbol)
    c_n2 = prepare_causal_night_data(df_all, "2026-12-02 00:00:00", "2026-12-02 06:00:00", args.symbol)

    best_params = {
        "min_score": 0.50,
        "min_vel": 0.35,
        "instant_cooldown": 90.0,
        "basket_tp": 3.50,
        "wrong_cut_usd": 6.00,
        "trail_giveback_pct": 0.25,
        "max_pos": 4,
        "max_pend": 4,
    }

    if args.optuna_trials > 0:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial):
            p = {
                "min_score": trial.suggest_float("min_score", 0.35, 0.85),
                "min_vel": trial.suggest_float("min_vel", 0.20, 0.65),
                "instant_cooldown": trial.suggest_float("instant_cooldown", 45.0, 180.0),
                "basket_tp": trial.suggest_float("basket_tp", 2.0, 7.5),
                "wrong_cut_usd": trial.suggest_float("wrong_cut_usd", 3.5, 10.0),
                "trail_giveback_pct": trial.suggest_float("trail_giveback_pct", 0.15, 0.35),
                "max_pos": trial.suggest_int("max_pos", 2, 5),
                "max_pend": trial.suggest_int("max_pend", 2, 5),
            }
            r = run_cached_night(c_n1, mode="assisted", symbol=args.symbol, initial_balance=args.balance, rtt_ms=args.rtt_ms, **p)
            if r["trades"] < 4:
                return -100.0
            return r["net_pl"] - 0.60 * r["max_eq_dd"] + (0.20 * r["mc_p_profit"])

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=args.optuna_trials)
        best_params.update(study.best_params)
        out_p = "/data/LGBM_copilot/state/optuna_sniper_params.json"
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(best_params, f, indent=2)
        print(f"🎓 [OPTUNA IN-SAMPLE BETANÍTÁS ({args.optuna_trials} trial, 12-01)] Legjobb: {best_params}")

    for label, cdata, tag in [
        ("2026-12-01 Éjszaka (IN-SAMPLE)", c_n1, "IS"),
        ("2026-12-02 Éjszaka (OUT-OF-SAMPLE)", c_n2, "OOS"),
    ]:
        print(f"\n=== {label} (${args.balance:,.0f}, RTT={args.rtt_ms:.0f}ms, 0% szivárgás) ===")
        for m in ("blind", "assisted"):
            kw = best_params if m == "assisted" else {}
            r = run_cached_night(cdata, mode=m, symbol=args.symbol, initial_balance=args.balance, rtt_ms=args.rtt_ms, **kw)
            print(
                f"  [{m.upper():8s}] Ticks:{r['ticks']} | NetPL:${r['net_pl']:+.2f} | "
                f"Bal:${r['final_balance']:,.2f} (BalDD:${r['max_bal_dd']:.2f}) | EqDD:${r['max_eq_dd']:.2f} | "
                f"Trades:{r['trades']} (Inst:{r['instant_entries']}) | WinR:{r['win_rate']}% | PF:{r['pf']} | "
                f"TrailTP:{r['trail_closes']} | NormTP:{r['normal_tp_closes']} | Still:{r['still_skips']} | "
                f"MC_Profit:{r['mc_p_profit']}% (Med:${r['mc_median_pl']:+.2f})"
            )


if __name__ == "__main__":
    main()
