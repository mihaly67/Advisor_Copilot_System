#!/usr/bin/env python3
"""
Szivárgásmentes éjszakai A/B vizsga: Qwen NÉLKÜL vs QWEN MTF Meta-Kontrollerrel.
Ugyanazokon az adatfolyamokon (2026-12-01 és 2026-12-02, $20,000, 500 ms RTT, 0% jövőbelátás).
"""
import argparse
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from avellaneda_bait_engine import AvellanedaBaitEngine
from htf_advisor.smc_engine import SMCEngine
from overnight_leakfree_exam import prepare_causal_night_data, run_cached_night
from qwen_meta_controller import QwenMetaController, SMCFeatureExtractor
from replay_walkforward_exam import SimulatedMT5Broker, monte_carlo_bootstrap


def run_qwen_assisted_night(
    cdata: Dict,
    qwen_ctrl: QwenMetaController,
    params: Dict,
    symbol: str = "XAUUSD",
    initial_balance: float = 20000.0,
    rtt_ms: float = 500.0,
    qwen_cache_sec: float = 180.0,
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
    mtf_biases = cdata["mtf_biases"]
    mtf_strengths = cdata["mtf_strengths"]

    min_score = float(params.get("min_score", 0.354))
    min_vel = float(params.get("min_vel", 0.269))
    instant_cooldown = float(params.get("instant_cooldown", 57.7))
    basket_tp = float(params.get("basket_tp", 2.38))
    wrong_cut_usd = float(params.get("wrong_cut_usd", 7.64))
    trail_giveback_pct = float(params.get("trail_giveback_pct", 0.287))
    max_pos = int(params.get("max_pos", 5))
    max_pend = int(params.get("max_pend", 5))

    lot_min, lot_max = 0.01, 0.01
    min_stack_gap = 1.50
    still_range_thr, still_vel_thr = 0.35, 0.04
    hard_cut_usd = 14.00
    disable_trail = True

    broker = SimulatedMT5Broker(symbol=symbol, initial_balance=initial_balance, rtt_ms=rtt_ms)
    bait = AvellanedaBaitEngine(symbol=symbol, lot_size=lot_min)
    extractor = SMCFeatureExtractor(cache_ttl_m5=30.0, cache_ttl_htf=120.0)

    bars_m1: List[Dict] = []
    # Szivárgásmentes (< start_sec) 1 hetes M1 előzmény betöltése a Qwen MTF HTF kontextushoz
    hist_csv = "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/history_init.csv"
    if os.path.exists(hist_csv):
        try:
            hdf = pd.read_csv(hist_csv)
            hdf = hdf[hdf["time"] < int(start_sec)].tail(10080)
            for _, r in hdf.iterrows():
                bars_m1.append({
                    "time": int(r["time"]),
                    "open": float(r["open"]),
                    "high": float(r["high"]),
                    "low": float(r["low"]),
                    "close": float(r["close"]),
                })
        except Exception:
            pass
    cur_bar_bkt = -1
    recent_mids: List[tuple] = []
    closed_cd: Dict[int, float] = {}

    last_instant_entry_ts = 0.0
    last_basket_close_ts = 0.0
    last_wcut_ts = 0.0
    post_wait_until = 0.0
    last_qwen_ts = -1e9
    cached_policy = None
    cached_mask = {"allow_buy": True, "allow_sell": True, "allow_market": True, "risk_w": 1.0, "recovery_mode": False}

    peak_eq = initial_balance
    peak_bal = initial_balance
    max_eq_dd = 0.0
    max_bal_dd = 0.0
    trail_active = False
    trail_peak = 0.0

    instant_entries = 0
    trail_closes = 0
    normal_tp_closes = 0
    still_skips = 0
    qwen_calls = 0
    qwen_vetoes = 0
    latencies: List[float] = []

    for i in range(len(ts_arr)):
        now_ts = float(ts_arr[i])
        bid = float(bids[i])
        ask = float(asks[i])
        mid = 0.5 * (bid + ask)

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

        recent_mids.append((now_ts, mid))
        while recent_mids and (now_ts - recent_mids[0][0] > 20.0):
            recent_mids.pop(0)

        if now_ts < start_sec:
            bait.record_tick(bid, ask, now_ts)
            continue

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
        bias = "BULLISH" if sc >= min_score else ("BEARISH" if sc <= -min_score else "NEUTRAL")

        # 1. Kosár TP + Trend Trailing
        if len(live_pos) >= 1:
            buy_lots = sum(p["lot"] for p in live_pos if p["type"] == "BUY")
            sell_lots = sum(p["lot"] for p in live_pos if p["type"] == "SELL")
            net_dir = "BULLISH" if buy_lots > sell_lots + 1e-6 else ("BEARISH" if sell_lots > buy_lots + 1e-6 else "NEUTRAL")
            aligned_trend = (bias != "NEUTRAL" and net_dir == bias) and (not disable_trail)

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

        # 2. Bróker-csend figyelés
        v, _, cur_sigma = bait.compute_micro_kinematics()
        range_20s = (max(x[1] for x in recent_mids) - min(x[1] for x in recent_mids)) if len(recent_mids) >= 2 else 0.0
        if (range_20s < still_range_thr) and (abs(v) < still_vel_thr):
            still_skips += 1
            bait.record_tick(bid, ask, now_ts)
            continue

        in_sw = bool(in_sweeps[i])
        vel_aligned = (bias == "BULLISH" and v >= min_vel) or (bias == "BEARISH" and v <= -min_vel)
        candidate_entry = (
            len(live_pos) < max_pos
            and (now_ts - last_instant_entry_ts >= instant_cooldown)
            and bias in ("BULLISH", "BEARISH")
            and (vel_aligned or in_sw)
        )
        in_drawdown = (len(live_pos) > 0 and tot_pl <= -3.0)

        # Qwen Meta-Kontroller lekérdezés döntési pontokon (max qwen_cache_sec gyakorisággal)
        if (candidate_entry or in_drawdown) and (now_ts - last_qwen_ts >= qwen_cache_sec):
            last_qwen_ts = now_ts
            buys_n = sum(1 for p in live_pos if p["type"] == "BUY")
            sells_n = len(live_pos) - buys_n
            net_int = 1 if buys_n > sells_n else (-1 if sells_n > buys_n else 0)
            mtf_d = {"bias": str(mtf_biases[i]), "strength": float(mtf_strengths[i]), "atr_m15": 2.0}
            q_json = extractor.extract_mtf_json(
                smc_engine=SMCEngine,
                symbol=symbol,
                bars_m1=bars_m1,
                bid=bid,
                ask=ask,
                cur_v=v,
                cur_sigma=cur_sigma,
                mtf_drift=mtf_d,
                open_pos_count=len(live_pos),
                net_pos_dir=net_int,
                unrealized_usd=tot_pl,
                pending_count=len(live_pend),
                now_ts=now_ts,
            )
            cached_policy = qwen_ctrl.infer_sync(q_json)
            cached_mask = qwen_ctrl.build_mcts_action_mask(cached_policy)
            qwen_calls += 1
            latencies.append(float(cached_policy.get("latency_ms", 0.0)))

        if candidate_entry:
            i_side = "BUY" if bias == "BULLISH" else "SELL"
            qwen_blocks = cached_policy is not None and (
                not cached_policy.get("run", True)
                or (len(live_pos) >= 3 and not cached_policy.get("add_allowed", True))
                or (abs(sc) < min_score + 0.35 and (
                    (i_side == "BUY" and not cached_mask["allow_buy"])
                    or (i_side == "SELL" and not cached_mask["allow_sell"])
                ))
            )
            if qwen_blocks:
                qwen_vetoes += 1
            else:
                opp_count = sum(1 for p in live_pos if p["type"] != i_side)
                ref_p = ask if i_side == "BUY" else bid
                if opp_count == 0 and all(abs(ref_p - p["price"]) >= min_stack_gap for p in live_pos if p["type"] == i_side):
                    eff_risk = float(cached_mask.get("risk_w", 1.0)) if cached_policy else 1.0
                    aligned_qwen_dir = cached_policy is not None and cached_policy.get("dir") == i_side and eff_risk >= 1.1
                    i_lot = 0.02 if aligned_qwen_dir else lot_min
                    broker.enqueue_command(f"MARKET_{i_side}|{i_lot:.2f}", now_ts)
                    last_instant_entry_ts = now_ts
                    instant_entries += 1

        # 3. AvellanedaBaitEngine (Qwen action_mask-kal szűrve)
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
            op_bc = bc.split("|")[0]
            if bias in ("BULLISH", "BEARISH"):
                cmd_side = "BUY" if (op_bc == "MARKET_BUY" or op_bc.startswith("BUY_")) else (
                    "SELL" if (op_bc == "MARKET_SELL" or op_bc.startswith("SELL_")) else None
                )
                if (bias == "BEARISH" and cmd_side == "BUY") or (bias == "BULLISH" and cmd_side == "SELL"):
                    continue
            if op_bc in ("MARKET_BUY", "MARKET_SELL"):
                continue
            if op_bc in ("BUY_LIMIT", "SELL_LIMIT", "BUY_STOP", "SELL_STOP", "FIREGRID"):
                if len(live_pos) >= max_pos or (len(live_pos) + len(live_pend) >= max_pos + max_pend):
                    continue
                if cached_policy is not None and not cached_policy.get("run", True) and len(live_pos) == 0:
                    continue
            broker.enqueue_command(bc, now_ts)

        # 4. Tick-szintű veszteségvágó (Optuna baseline: wrong_cut_usd=7.64)
        if now_ts - last_wcut_ts >= 1.5:
            for p in live_pos:
                tk = int(p["ticket"])
                if now_ts - closed_cd.get(tk, 0.0) < 3.0:
                    continue
                pnl_u = float(p["pnl_usd"])
                is_wrong = (bias == "BULLISH" and p["type"] == "SELL") or (bias == "BEARISH" and p["type"] == "BUY")
                is_hard = (pnl_u <= -abs(hard_cut_usd)) and (tot_pl <= -15.0)
                if is_hard or (is_wrong and pnl_u <= -wrong_cut_usd):
                    broker.enqueue_command(f"CLOSE_POS|{tk}", now_ts)
                    closed_cd[tk] = now_ts
                    last_wcut_ts = now_ts
                    break

        bait.record_tick(bid, ask, now_ts)

    last_bid = float(bids[-1])
    last_ask = float(asks[-1])
    _, _, rem_pl, final_eq = broker.snapshot(last_bid, last_ask)
    net_pl = round(final_eq - initial_balance, 2)
    pnls = [t["pnl_usd"] for t in broker.closed_trades]
    wins = [x for x in pnls if x > 0]
    losses = [x for x in pnls if x < 0]
    win_rate = round(100.0 * len(wins) / len(pnls), 1) if pnls else 0.0
    pf = round(sum(wins) / abs(sum(losses)), 2) if losses and sum(losses) < 0 else (99.0 if wins else 0.0)
    mc = monte_carlo_bootstrap(pnls, initial_balance=initial_balance, n_sims=500)

    return {
        "net_pl": net_pl,
        "final_bal": round(broker.balance, 2),
        "max_eq_dd": round(max_eq_dd, 2),
        "trades": len(pnls),
        "inst": instant_entries,
        "win_rate": win_rate,
        "pf": pf,
        "qwen_calls": qwen_calls,
        "qwen_vetoes": qwen_vetoes,
        "avg_lat_ms": round(float(np.mean(latencies)), 1) if latencies else 0.0,
        "mc_prob": mc["p_profit"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="/data/LGBM_copilot/logs/grid55_analytics.csv")
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--balance", type=float, default=20000.0)
    parser.add_argument("--rtt-ms", type=float, default=500.0)
    parser.add_argument("--qwen-cache-sec", type=float, default=180.0)
    args = parser.parse_args()

    params_path = "/data/LGBM_copilot/state/optuna_sniper_params.json"
    with open(params_path, "r", encoding="utf-8") as f:
        params = json.load(f)

    df_all = pd.read_csv(args.csv)
    print("⏳ Qwen2.5-Coder-7B betöltése a Quadro P4000 GPU-ra...")
    qwen_ctrl = QwenMetaController(load_local=True)
    if qwen_ctrl._llm is None:
        print("❌ Nem sikerült betölteni a Qwen modellt!")
        sys.exit(1)

    nights = [
        ("2026-12-01", "2026-12-01 00:00:00", "2026-12-01 06:00:00"),
        ("2026-12-02", "2026-12-02 00:00:00", "2026-12-02 06:00:00"),
        ("2026-12-03", "2026-12-03 00:00:00", "2026-12-03 06:00:00"),
    ]

    tot_base = 0.0
    tot_qwen = 0.0

    for label, s_dt, e_dt in nights:
        cdata = prepare_causal_night_data(df_all, s_dt, e_dt, args.symbol)
        base_r = run_cached_night(
            cdata,
            mode="assisted",
            symbol=args.symbol,
            initial_balance=args.balance,
            rtt_ms=args.rtt_ms,
            **params,
        )
        qwen_r = run_qwen_assisted_night(
            cdata,
            qwen_ctrl=qwen_ctrl,
            params=params,
            symbol=args.symbol,
            initial_balance=args.balance,
            rtt_ms=args.rtt_ms,
            qwen_cache_sec=args.qwen_cache_sec,
        )
        tot_base += base_r["net_pl"]
        tot_qwen += qwen_r["net_pl"]

        print(f"\n=== {label} Éjszaka ({args.symbol}, ${args.balance:,.0f}, RTT={args.rtt_ms:.0f}ms, 0% szivárgás) ===")
        print(
            f"  [QWEN NÉLKÜL ] NetPL:${base_r['net_pl']:+.2f} | EqDD:${base_r['max_eq_dd']:.2f} | "
            f"Trades:{base_r['trades']} (Inst:{base_r['instant_entries']}) | WinR:{base_r['win_rate']}% | PF:{base_r['pf']} | MC:{base_r['mc_p_profit']}%"
        )
        print(
            f"  [QWEN META   ] NetPL:${qwen_r['net_pl']:+.2f} | EqDD:${qwen_r['max_eq_dd']:.2f} | "
            f"Trades:{qwen_r['trades']} (Inst:{qwen_r['inst']}) | WinR:{qwen_r['win_rate']}% | PF:{qwen_r['pf']} | MC:{qwen_r['mc_prob']}% | "
            f"Calls:{qwen_r['qwen_calls']} (Veto:{qwen_r['qwen_vetoes']}, AvgLat:{qwen_r['avg_lat_ms']}ms)"
        )

    print(f"\n=== ÖSSZESÍTÉS (2 éjszaka) ===")
    print(f"  QWEN NÉLKÜL összesen : ${tot_base:+.2f}")
    print(f"  QWEN META   összesen : ${tot_qwen:+.2f}")
    if tot_qwen > tot_base:
        print("  ✅ ÍTÉLET: A Qwen Meta-Kontroller JAVÍTOTT az eredményen!")
    else:
        print("  ❌ ÍTÉLET: A Qwen Meta-Kontroller ROSSZABB volt mint nélküle — ebben a formában NEM járható út!")


if __name__ == "__main__":
    main()
