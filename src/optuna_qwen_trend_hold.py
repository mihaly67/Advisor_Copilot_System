#!/usr/bin/env python3
"""
Közös (Joint) Optuna Profit-Maximalizáló Betanító: Qwen Trend-Hold + SMC Live Trader együtt!
Cél: Összprofit maximalizálása (sum(PL)) mind a 3 éjszakán (2026-12-01, 12-02, 12-03),
úgy hogy Qwen és az smc_live_trader paraméterei egymásra legyenek hangolva.
"""
import json
import os
import sys
import time
from typing import Dict, List

import optuna
import pandas as pd

optuna.logging.set_verbosity(optuna.logging.WARNING)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from avellaneda_bait_engine import AvellanedaBaitEngine
from htf_advisor.smc_engine import SMCEngine
from overnight_leakfree_exam import prepare_causal_night_data
from qwen_meta_controller import SMCFeatureExtractor
from replay_walkforward_exam import SimulatedMT5Broker


def eval_night(
    lbl: str,
    cdata: Dict,
    hist_bars: List[Dict],
    smc_cache: Dict,
    cfg: Dict,
) -> tuple:
    ts_arr, bids, asks, start_sec = cdata["ts_arr"], cdata["bids"], cdata["asks"], cdata["start_sec"]
    scores, in_sweeps = cdata["scores"], cdata["in_sweeps"]
    has_ssls, has_bsls = cdata["has_ssls"], cdata["has_bsls"]

    min_score = float(cfg["min_score"])
    min_vel = float(cfg["min_vel"])
    instant_cd = float(cfg["instant_cooldown"])
    basket_tp = float(cfg["basket_tp"])
    wrong_cut_usd = float(cfg["wrong_cut_usd"])
    hold_min_t = float(cfg["hold_min_t"])
    hold_min_er = float(cfg["hold_min_er"])
    tp_mult = float(cfg["tp_mult"])
    trail_gb = float(cfg["trail_gb"])
    protect_frac = float(cfg["protect_frac"])
    hold_lot = float(cfg["hold_lot"])
    max_pos, max_pend = 5, 5

    broker = SimulatedMT5Broker(symbol="XAUUSD", initial_balance=20000.0, rtt_ms=500.0)
    bait = AvellanedaBaitEngine(symbol="XAUUSD", lot_size=0.01)
    extractor = SMCFeatureExtractor(cache_ttl_m5=30.0, cache_ttl_htf=120.0)

    bars_m1 = list(hist_bars)
    cur_bar_bkt = -1
    recent_mids, closed_cd = [], {}
    last_inst = last_bclose = last_wcut = post_wait = 0.0
    last_qwen_ts = -1e9
    cached_pol = None
    trail_active, trail_peak = False, 0.0
    peak_eq, max_dd = 20000.0, 0.0

    for i in range(len(ts_arr)):
        now_ts, bid, ask = float(ts_arr[i]), float(bids[i]), float(asks[i])
        mid = 0.5 * (bid + ask)
        bkt = int(now_ts // 60.0)
        if bkt != cur_bar_bkt:
            cur_bar_bkt = bkt
            bars_m1.append({"time": bkt * 60, "open": mid, "high": mid, "low": mid, "close": mid})
            if len(bars_m1) > 10500:
                bars_m1.pop(0)
        else:
            cb = bars_m1[-1]
            cb["high"], cb["low"], cb["close"] = max(cb["high"], mid), min(cb["low"], mid), mid

        recent_mids.append((now_ts, mid))
        while recent_mids and now_ts - recent_mids[0][0] > 20.0:
            recent_mids.pop(0)

        if now_ts < start_sec:
            bait.record_tick(bid, ask, now_ts)
            continue

        broker.on_tick(now_ts, bid, ask)
        live_pos, live_pend, tot_pl, eq = broker.snapshot(bid, ask)
        peak_eq = max(peak_eq, eq)
        max_dd = max(max_dd, peak_eq - eq)
        if not live_pos:
            trail_active, trail_peak = False, 0.0

        sc = float(scores[i])
        bias = "BULLISH" if sc >= min_score else ("BEARISH" if sc <= -min_score else "NEUTRAL")

        if live_pos:
            buy_lots = sum(p["lot"] for p in live_pos if p["type"] == "BUY")
            sell_lots = sum(p["lot"] for p in live_pos if p["type"] == "SELL")
            net_dir = "BULLISH" if buy_lots > sell_lots + 1e-6 else ("BEARISH" if sell_lots > buy_lots + 1e-6 else "NEUTRAL")
            q_hold = bool(cached_pol and cached_pol.get("hold_trend", False))
            q_dir = cached_pol.get("dir", "BOTH") if cached_pol else "BOTH"
            q_aligned = (q_dir == "BUY" and net_dir == "BULLISH") or (q_dir == "SELL" and net_dir == "BEARISH")
            eff_tp = basket_tp * tp_mult if (q_hold and q_aligned) else basket_tp

            should_close = False
            if tot_pl >= basket_tp and q_hold and q_aligned:
                trail_active = True
                trail_peak = max(trail_peak, tot_pl)
                if tot_pl >= eff_tp:
                    should_close = True
            elif trail_active:
                trail_peak = max(trail_peak, tot_pl)
                giveback = max(0.80, trail_peak * trail_gb)
                floor = max(basket_tp * protect_frac, trail_peak - giveback)
                if tot_pl <= floor or (not q_hold) or (bias != "NEUTRAL" and bias != net_dir and not q_aligned):
                    should_close = True
            elif tot_pl >= basket_tp:
                should_close = True

            if should_close and now_ts - last_bclose >= 2.5:
                last_bclose = now_ts
                for cmd in ("CEASE_FIRE", "CLOSE_PENDINGS", "CLOSE_PROFIT", "CLOSE_LOSSES"):
                    broker.enqueue_command(cmd, now_ts)
                trail_active, trail_peak = False, 0.0
                post_wait = now_ts + (8.0 if bias != "NEUTRAL" else 15.0)
                continue

        if now_ts < post_wait:
            bait.record_tick(bid, ask, now_ts)
            continue

        v, _, _ = bait.compute_micro_kinematics()
        r20 = (max(x[1] for x in recent_mids) - min(x[1] for x in recent_mids)) if len(recent_mids) >= 2 else 0.0
        if r20 < 0.35 and abs(v) < 0.04:
            bait.record_tick(bid, ask, now_ts)
            continue

        in_sw = bool(in_sweeps[i])
        vel_al = (bias == "BULLISH" and v >= min_vel) or (bias == "BEARISH" and v <= -min_vel)
        cand = len(live_pos) < max_pos and (now_ts - last_inst >= instant_cd) and bias in ("BULLISH", "BEARISH") and (vel_al or in_sw)
        in_dd = (len(live_pos) > 0 and tot_pl <= -3.0)

        if (cand or in_dd or (len(live_pos) > 0 and tot_pl >= basket_tp * 0.8)) and (now_ts - last_qwen_ts >= 180.0):
            last_qwen_ts = now_ts
            bkt_q = int(now_ts // 180.0)
            ck = (lbl, bkt_q)
            if ck not in smc_cache:
                df_all = pd.DataFrame(bars_m1[-720:])
                atr_m1 = extractor._compute_atr(bars_m1[-30:], period=14)
                atr_m15 = max(atr_m1 * 3.5, 1e-5)
                extractor._tf_cache.clear()
                m1_s = extractor._extract_tf_summary(SMCEngine, df_all, "1min", mid, atr_m15, now_ts, lookback_override=60, cache_prefix="q")
                m5_s = extractor._extract_tf_summary(SMCEngine, df_all, "5min", mid, atr_m15, now_ts, lookback_override=360, cache_prefix="q")
                m15_s = extractor._extract_tf_summary(SMCEngine, df_all, "15min", mid, atr_m15, now_ts, lookback_override=720, cache_prefix="q")
                smc_cache[ck] = (atr_m15, m1_s, m5_s, m15_s)
            atr_m15, m1_s, m5_s, m15_s = smc_cache[ck]
            sp_atr = (ask - bid) / atr_m15
            pnl_atr = tot_pl / max(atr_m15, 0.5)
            m15_b, m5_b = int(m15_s["bias"]), int(m5_s["bias"])
            m15_t, m15_er = float(m15_s["t_stat"]), float(m15_s["er"])
            if sp_atr > 0.50:
                cached_pol = {"run": False, "dir": "HOLD", "add_allowed": False, "risk_w": 0.2, "hold_trend": False}
            elif len(live_pos) >= 4 and pnl_atr <= -5.0:
                cached_pol = {"run": True, "dir": "HOLD", "add_allowed": False, "risk_w": 0.4, "hold_trend": False}
            elif m15_b != 0 and m15_b == m5_b and abs(m15_t) >= hold_min_t and m15_er >= hold_min_er:
                cached_pol = {"run": True, "dir": ("BUY" if m15_b > 0 else "SELL"), "add_allowed": True, "risk_w": 1.2, "hold_trend": True}
            elif m15_b != 0 and m15_b == m5_b:
                cached_pol = {"run": True, "dir": ("BUY" if m15_b > 0 else "SELL"), "add_allowed": True, "risk_w": 1.0, "hold_trend": False}
            else:
                cached_pol = {"run": True, "dir": "BOTH", "add_allowed": True, "risk_w": 0.9, "hold_trend": False}

        if cand:
            i_side = "BUY" if bias == "BULLISH" else "SELL"
            qdir = cached_pol.get("dir", "BOTH") if cached_pol else "BOTH"
            ab, as_ = qdir in ("BUY", "BOTH"), qdir in ("SELL", "BOTH")
            qblk = cached_pol is not None and (
                not cached_pol.get("run", True)
                or (len(live_pos) >= 3 and not cached_pol.get("add_allowed", True))
                or (abs(sc) < min_score + 0.35 and ((i_side == "BUY" and not ab) or (i_side == "SELL" and not as_)))
            )
            if not qblk:
                opp = sum(1 for p in live_pos if p["type"] != i_side)
                ref_p = ask if i_side == "BUY" else bid
                if opp == 0 and all(abs(ref_p - p["price"]) >= 1.50 for p in live_pos if p["type"] == i_side):
                    eff_risk = float(cached_pol.get("risk_w", 1.0)) if cached_pol else 1.0
                    i_lot = hold_lot if (cached_pol and qdir == i_side and eff_risk >= 1.1) else 0.01
                    broker.enqueue_command(f"MARKET_{i_side}|{i_lot:.2f}", now_ts)
                    last_inst = now_ts

        buy_pl = sum(p["pnl_usd"] for p in live_pos if p["type"] == "BUY")
        sell_pl = sum(p["pnl_usd"] for p in live_pos if p["type"] == "SELL")
        bcmds, _ = bait.evaluate_tick(bid=bid, ask=ask, now_ts=now_ts, live_positions=live_pos, live_pendings=live_pend, total_pl=tot_pl, local_bias=bias, has_ssl_sweep=bool(has_ssls[i]), has_bsl_sweep=bool(has_bsls[i]), buy_pl=buy_pl, sell_pl=sell_pl, pending_only=False)
        for bc in bcmds:
            op = bc.split("|")[0]
            if bias in ("BULLISH", "BEARISH"):
                cs = "BUY" if (op == "MARKET_BUY" or op.startswith("BUY_")) else ("SELL" if (op == "MARKET_SELL" or op.startswith("SELL_")) else None)
                if (bias == "BEARISH" and cs == "BUY") or (bias == "BULLISH" and cs == "SELL"):
                    continue
            if op in ("MARKET_BUY", "MARKET_SELL"):
                continue
            if op in ("BUY_LIMIT", "SELL_LIMIT", "BUY_STOP", "SELL_STOP", "FIREGRID"):
                if len(live_pos) >= max_pos or (len(live_pos) + len(live_pend) >= max_pos + max_pend):
                    continue
                if cached_pol is not None and not cached_pol.get("run", True) and len(live_pos) == 0:
                    continue
            broker.enqueue_command(bc, now_ts)

        if now_ts - last_wcut >= 1.5:
            for p in live_pos:
                tk = int(p["ticket"])
                if now_ts - closed_cd.get(tk, 0.0) < 3.0:
                    continue
                pu = float(p["pnl_usd"])
                iw = (bias == "BULLISH" and p["type"] == "SELL") or (bias == "BEARISH" and p["type"] == "BUY")
                ih = (pu <= -14.0) and (tot_pl <= -15.0)
                if ih or (iw and pu <= -wrong_cut_usd):
                    broker.enqueue_command(f"CLOSE_POS|{tk}", now_ts)
                    closed_cd[tk] = now_ts
                    last_wcut = now_ts
                    break
        bait.record_tick(bid, ask, now_ts)

    _, _, _, feq = broker.snapshot(float(bids[-1]), float(asks[-1]))
    return round(feq - 20000.0, 2), round(max_dd, 2), len(broker.closed_trades)


def main():
    t0 = time.time()
    with open("/data/LGBM_copilot/state/optuna_sniper_params.json") as f:
        base_p = json.load(f)
    df_all = pd.read_csv("/data/LGBM_copilot/logs/grid55_analytics.csv")
    hist_df = pd.read_csv("/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/history_init.csv")
    nights = [
        ("2026-12-01", "2026-12-01 00:00:00", "2026-12-01 06:00:00"),
        ("2026-12-02", "2026-12-02 00:00:00", "2026-12-02 06:00:00"),
        ("2026-12-03", "2026-12-03 00:00:00", "2026-12-03 06:00:00"),
    ]
    cdatas, hbars = {}, {}
    for lbl, s_dt, e_dt in nights:
        print(f"  Előkészítés: {lbl}...", flush=True)
        cd = prepare_causal_night_data(df_all, s_dt, e_dt, "XAUUSD")
        cdatas[lbl] = cd
        hbars[lbl] = hist_df[hist_df["time"] < int(cd["start_sec"])].tail(10080)[["time", "open", "high", "low", "close"]].to_dict("records")

    smc_cache: Dict = {}
    print(f"Adatok betöltve ({time.time()-t0:.1f}s). Közös Profit-Max Optuna (40 próba)...", flush=True)

    def obj(trial: optuna.Trial) -> float:
        cfg = {
            "hold_min_t": trial.suggest_float("hold_min_t", 1.5, 3.5, step=0.25),
            "hold_min_er": trial.suggest_float("hold_min_er", 0.20, 0.50, step=0.05),
            "tp_mult": trial.suggest_float("tp_mult", 1.5, 4.0, step=0.25),
            "trail_gb": trial.suggest_float("trail_gb", 0.12, 0.35, step=0.03),
            "protect_frac": trial.suggest_float("protect_frac", 0.80, 1.10, step=0.05),
            "hold_lot": trial.suggest_categorical("hold_lot", [0.01, 0.02, 0.03]),
            "basket_tp": trial.suggest_float("basket_tp", 2.0, 4.5, step=0.25),
            "wrong_cut_usd": trial.suggest_float("wrong_cut_usd", 5.5, 10.5, step=0.5),
            "min_score": trial.suggest_float("min_score", 0.28, 0.48, step=0.04),
            "min_vel": trial.suggest_float("min_vel", 0.18, 0.34, step=0.04),
            "instant_cooldown": trial.suggest_float("instant_cooldown", 35.0, 75.0, step=10.0),
        }
        pls, dds = [], []
        for lbl, _, _ in nights:
            pl, dd, _ = eval_night(lbl, cdatas[lbl], hbars[lbl], smc_cache, cfg)
            pls.append(pl)
            dds.append(dd)
        # Cél: tiszta profitmaximalizálás (sum(PL)), enyhe védőkorlát csak ha valamelyik éjszaka nagyon mínuszos
        sum_pl = sum(pls)
        worst_pl = min(pls)
        guard = 0.0 if worst_pl >= -10.0 else (worst_pl + 10.0) * 0.5
        score = sum_pl + guard
        trial.set_user_attr("pls", pls)
        trial.set_user_attr("dds", dds)
        print(f"  [J#{trial.number:02d}] sumPL=${sum_pl:+7.2f} | PL={pls} | DD={dds} | lot={cfg['hold_lot']} btp={cfg['basket_tp']} mult={cfg['tp_mult']} wc={cfg['wrong_cut_usd']}", flush=True)
        return score

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=2026))
    study.enqueue_trial({
        "hold_min_t": 2.0, "hold_min_er": 0.25, "tp_mult": 2.5, "trail_gb": 0.18,
        "protect_frac": 0.90, "hold_lot": 0.02, "basket_tp": round(float(base_p.get("basket_tp", 2.38)) * 4) / 4,
        "wrong_cut_usd": 7.5, "min_score": 0.36, "min_vel": 0.26, "instant_cooldown": 55.0,
    })
    study.optimize(obj, n_trials=40)
    bt = study.best_trial
    out = {
        "best_params": bt.params,
        "pls": bt.user_attrs["pls"],
        "sum_pl": round(sum(bt.user_attrs["pls"]), 2),
        "dds": bt.user_attrs["dds"],
        "score": round(bt.value, 2),
    }
    with open("/data/LGBM_copilot/state/optuna_joint_qwen_trader.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[KÖZÖS PROFIT-MAX OPTUNA VÉGEREDMÉNY] sumPL=${out['sum_pl']:+.2f} | PL={out['pls']} | DD={out['dds']}")
    print("  Params:", out["best_params"])


if __name__ == "__main__":
    main()
