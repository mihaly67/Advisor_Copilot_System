#!/usr/bin/env python3
"""
2-lépcsős Optuna optimalizáló Qwen MTF visszatekintési ablakaihoz (1m, 5m, 15m, 1h, opcionális 4h):
  1. szakasz: Durva, széles tartomány (Coarse TPE search)
  2. szakasz: Leszűkített, finom tartomány az 1. szakasz legjobbja körül (Narrow TPE search)
Mind a 3 szivárgásmentes éjszakán (2026-12-01, 12-02, 12-03) mérve.
"""
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import optuna
import pandas as pd

optuna.logging.set_verbosity(optuna.logging.WARNING)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from avellaneda_bait_engine import AvellanedaBaitEngine
from htf_advisor.smc_engine import SMCEngine
from overnight_leakfree_exam import prepare_causal_night_data
from qwen_meta_controller import SMCFeatureExtractor
from replay_walkforward_exam import SimulatedMT5Broker


def qwen_policy_from_json(q_json: Dict, h4_bias: int = 0) -> Dict:
    """A QwenMetaController SYSTEM_PROMPT pontos determinisztikus leképezése gyors Optuna kereséshez."""
    spread_atr = float(q_json.get("spread_atr", 0.0))
    pos = q_json.get("pos", {})
    mtf = q_json.get("mtf", {})
    m15_b = int(mtf.get("M15", {}).get("bias", 0))
    h1_b = int(mtf.get("H1", {}).get("bias", 0))

    if spread_atr > 0.50:
        return {"run": False, "dir": "HOLD", "mode": "FREEZE", "add_allowed": False, "risk_w": 0.2}
    if int(pos.get("n", 0)) >= 4 and float(pos.get("pnl_atr", 0.0)) <= -5.0:
        return {"run": True, "dir": "HOLD", "mode": "RECOVERY", "add_allowed": False, "risk_w": 0.4}

    macro_b = h1_b if h4_bias == 0 else (h1_b if h1_b == h4_bias else 0)
    if m15_b == 1 and macro_b == 1:
        return {"run": True, "dir": "BUY", "mode": "SNIPER", "add_allowed": True, "risk_w": 1.2}
    if m15_b == -1 and macro_b == -1:
        return {"run": True, "dir": "SELL", "mode": "SNIPER", "add_allowed": True, "risk_w": 1.2}
    return {"run": True, "dir": "BOTH", "mode": "SNIPER", "add_allowed": True, "risk_w": 0.9}


def eval_night_with_lookbacks(
    night_lbl: str,
    cdata: Dict,
    hist_bars: List[Dict],
    params: Dict,
    lb_1m: int,
    lb_5m: int,
    lb_15m: int,
    lb_1h: int,
    use_4h: bool,
    smc_cache: Dict,
    qwen_cache_sec: float = 180.0,
) -> Tuple[float, float, int]:
    ts_arr = cdata["ts_arr"]
    bids = cdata["bids"]
    asks = cdata["asks"]
    start_sec = cdata["start_sec"]
    scores = cdata["scores"]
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
    max_pos = int(params.get("max_pos", 5))
    max_pend = int(params.get("max_pend", 5))

    lot_min = 0.01
    min_stack_gap = 1.50
    still_range_thr, still_vel_thr = 0.35, 0.04
    hard_cut_usd = 14.00

    broker = SimulatedMT5Broker(symbol="XAUUSD", initial_balance=20000.0, rtt_ms=500.0)
    bait = AvellanedaBaitEngine(symbol="XAUUSD", lot_size=lot_min)
    extractor = SMCFeatureExtractor(cache_ttl_m5=30.0, cache_ttl_htf=120.0)

    bars_m1 = list(hist_bars)
    cur_bar_bkt = -1
    recent_mids: List[tuple] = []
    closed_cd: Dict[int, float] = {}

    last_instant_entry_ts = 0.0
    last_basket_close_ts = 0.0
    last_wcut_ts = 0.0
    post_wait_until = 0.0
    last_qwen_ts = -1e9
    cached_policy = None

    peak_eq = 20000.0
    max_eq_dd = 0.0

    for i in range(len(ts_arr)):
        now_ts = float(ts_arr[i])
        bid = float(bids[i])
        ask = float(asks[i])
        mid = 0.5 * (bid + ask)

        bkt = int(now_ts // 60.0)
        if bkt != cur_bar_bkt:
            cur_bar_bkt = bkt
            bars_m1.append({"time": bkt * 60, "open": mid, "high": mid, "low": mid, "close": mid})
            if len(bars_m1) > 10500:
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
        max_eq_dd = max(max_eq_dd, peak_eq - equity)

        sc = float(scores[i])
        bias = "BULLISH" if sc >= min_score else ("BEARISH" if sc <= -min_score else "NEUTRAL")

        if len(live_pos) >= 1 and tot_pl >= basket_tp and (now_ts - last_basket_close_ts >= 2.5):
            last_basket_close_ts = now_ts
            for cmd in ("CEASE_FIRE", "CLOSE_PENDINGS", "CLOSE_PROFIT", "CLOSE_LOSSES"):
                broker.enqueue_command(cmd, now_ts)
            post_wait_until = now_ts + (8.0 if bias != "NEUTRAL" else 15.0)
            continue

        if now_ts < post_wait_until:
            bait.record_tick(bid, ask, now_ts)
            continue

        v, _, cur_sigma = bait.compute_micro_kinematics()
        range_20s = (max(x[1] for x in recent_mids) - min(x[1] for x in recent_mids)) if len(recent_mids) >= 2 else 0.0
        if (range_20s < still_range_thr) and (abs(v) < still_vel_thr):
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

        if (candidate_entry or in_drawdown) and (now_ts - last_qwen_ts >= qwen_cache_sec):
            last_qwen_ts = now_ts
            bkt_q = int(now_ts // qwen_cache_sec)
            atr_m1 = extractor._compute_atr(bars_m1[-30:], period=14)
            atr_m15 = max(atr_m1 * 3.5, 1e-5)

            df_all_lazy = None
            def _get_tf(tf_s: str, lb_n: int) -> Dict:
                nonlocal df_all_lazy
                ck = (night_lbl, bkt_q, tf_s, lb_n)
                if ck in smc_cache:
                    return smc_cache[ck]
                if df_all_lazy is None:
                    df_all_lazy = pd.DataFrame(bars_m1)
                extractor._tf_cache.pop(tf_s, None)
                s = extractor._extract_tf_summary(SMCEngine, df_all_lazy.iloc[-lb_n:], tf_s, mid, atr_m15, now_ts)
                smc_cache[ck] = s
                return s

            m1_s = _get_tf("1min", lb_1m)
            m5_s = _get_tf("5min", lb_5m)
            m15_s = _get_tf("15min", lb_15m)
            h1_s = _get_tf("1h", lb_1h)
            h4_b = int(_get_tf("4h", 10080).get("bias", 0)) if use_4h else 0
            q_json = {
                "spread_atr": round((ask - bid) / atr_m15, 3),
                "mtf": {"M1": m1_s, "M5": m5_s, "M15": m15_s, "H1": h1_s},
                "pos": {"n": len(live_pos), "pnl_atr": round(tot_pl / max(atr_m15, 0.5), 2)},
            }
            cached_policy = qwen_policy_from_json(q_json, h4_bias=h4_b)

        if candidate_entry:
            i_side = "BUY" if bias == "BULLISH" else "SELL"
            qdir = cached_policy.get("dir", "BOTH") if cached_policy else "BOTH"
            allow_buy = qdir in ("BUY", "BOTH")
            allow_sell = qdir in ("SELL", "BOTH")
            qwen_blocks = cached_policy is not None and (
                not cached_policy.get("run", True)
                or (len(live_pos) >= 3 and not cached_policy.get("add_allowed", True))
                or (abs(sc) < min_score + 0.35 and ((i_side == "BUY" and not allow_buy) or (i_side == "SELL" and not allow_sell)))
            )
            if not qwen_blocks:
                opp_count = sum(1 for p in live_pos if p["type"] != i_side)
                ref_p = ask if i_side == "BUY" else bid
                if opp_count == 0 and all(abs(ref_p - p["price"]) >= min_stack_gap for p in live_pos if p["type"] == i_side):
                    eff_risk = float(cached_policy.get("risk_w", 1.0)) if cached_policy else 1.0
                    i_lot = 0.02 if (cached_policy is not None and qdir == i_side and eff_risk >= 1.1) else lot_min
                    broker.enqueue_command(f"MARKET_{i_side}|{i_lot:.2f}", now_ts)
                    last_instant_entry_ts = now_ts

        buy_pl = sum(p["pnl_usd"] for p in live_pos if p["type"] == "BUY")
        sell_pl = sum(p["pnl_usd"] for p in live_pos if p["type"] == "SELL")
        bait_cmds, _ = bait.evaluate_tick(
            bid=bid, ask=ask, now_ts=now_ts, live_positions=live_pos, live_pendings=live_pend,
            total_pl=tot_pl, local_bias=bias, has_ssl_sweep=bool(has_ssls[i]), has_bsl_sweep=bool(has_bsls[i]),
            buy_pl=buy_pl, sell_pl=sell_pl, pending_only=False,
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

        if now_ts - last_wcut_ts >= 1.5:
            for p in live_pos:
                tk = int(p["ticket"])
                if now_ts - closed_cd.get(tk, 0.0) < 3.0:
                    continue
                pnl_u = float(p["pnl_usd"])
                is_wrong = (bias == "BULLISH" and p["type"] == "SELL") or (bias == "BEARISH" and p["type"] == "BUY")
                is_hard = (pnl_u <= -hard_cut_usd) and (tot_pl <= -15.0)
                if is_hard or (is_wrong and pnl_u <= -wrong_cut_usd):
                    broker.enqueue_command(f"CLOSE_POS|{tk}", now_ts)
                    closed_cd[tk] = now_ts
                    last_wcut_ts = now_ts
                    break

        bait.record_tick(bid, ask, now_ts)

    _, _, _, final_eq = broker.snapshot(float(bids[-1]), float(asks[-1]))
    return round(final_eq - 20000.0, 2), round(max_eq_dd, 2), len(broker.closed_trades)


def main():
    t0 = time.time()
    with open("/data/LGBM_copilot/state/optuna_sniper_params.json") as f:
        params = json.load(f)
    df_all = pd.read_csv("/data/LGBM_copilot/logs/grid55_analytics.csv")
    hist_df = pd.read_csv("/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/history_init.csv")

    nights = [
        ("2026-12-01", "2026-12-01 00:00:00", "2026-12-01 06:00:00"),
        ("2026-12-02", "2026-12-02 00:00:00", "2026-12-02 06:00:00"),
        ("2026-12-03", "2026-12-03 00:00:00", "2026-12-03 06:00:00"),
    ]
    cdatas = {}
    hbars = {}
    for lbl, s_dt, e_dt in nights:
        print(f"  Előkészítés: {lbl}...", flush=True)
        cd = prepare_causal_night_data(df_all, s_dt, e_dt, "XAUUSD")
        cdatas[lbl] = cd
        sub_h = hist_df[hist_df["time"] < int(cd["start_sec"])].tail(10080)[["time", "open", "high", "low", "close"]]
        hbars[lbl] = sub_h.to_dict("records")

    smc_cache: Dict = {}
    print(f"Adatok betöltve ({time.time() - t0:.1f}s). 1. SZAKASZ: Durva széles Optuna keresés (25 próba)...", flush=True)

    def run_eval(lb_1m, lb_5m, lb_15m, lb_1h, use_4h):
        pls, dds = [], []
        for lbl, _, _ in nights:
            pl, dd, _ = eval_night_with_lookbacks(lbl, cdatas[lbl], hbars[lbl], params, lb_1m, lb_5m, lb_15m, lb_1h, use_4h, smc_cache)
            pls.append(pl)
            dds.append(dd)
        neg_pen = sum(abs(min(0.0, p)) * 0.5 for p in pls)
        score = sum(pls) - neg_pen - 0.10 * max(dds)
        return score, pls, dds

    def obj_coarse(trial: optuna.Trial) -> float:
        lb_1m = trial.suggest_int("lb_1m", 30, 480, step=30)
        lb_5m = trial.suggest_int("lb_5m", 180, 2880, step=180)
        lb_15m = trial.suggest_int("lb_15m", 720, 7200, step=720)
        lb_1h = trial.suggest_int("lb_1h", 2880, 10080, step=1440)
        use_4h = trial.suggest_categorical("use_4h", [False, True])
        score, pls, dds = run_eval(lb_1m, lb_5m, lb_15m, lb_1h, use_4h)
        trial.set_user_attr("pls", pls)
        trial.set_user_attr("dds", dds)
        print(f"  [C#{trial.number:02d}] score={score:+7.2f} | PL={pls} | 1m={lb_1m} 5m={lb_5m} 15m={lb_15m} 1h={lb_1h} 4h={use_4h}", flush=True)
        return score

    study1 = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study1.optimize(obj_coarse, n_trials=25)
    b1 = study1.best_trial
    print(f"\n[1. SZAKASZ LEGJOBB] Score={b1.value:.2f} | PL={b1.user_attrs['pls']} (sum={sum(b1.user_attrs['pls']):+.2f}) | DD={b1.user_attrs['dds']}")
    print("  Params:", b1.params)

    # 2. szakasz: leszűkített finom tartomány az 1. szakasz legjobbja körül
    bp = b1.params
    r_1m_lo, r_1m_hi = max(30, bp["lb_1m"] - 60), min(480, bp["lb_1m"] + 60)
    r_5m_lo, r_5m_hi = max(120, bp["lb_5m"] - 360), min(2880, bp["lb_5m"] + 360)
    r_15m_lo, r_15m_hi = max(480, bp["lb_15m"] - 720), min(7200, bp["lb_15m"] + 720)
    r_1h_lo, r_1h_hi = max(1440, bp["lb_1h"] - 1440), min(10080, bp["lb_1h"] + 1440)

    print(f"\n2. SZAKASZ: Leszűkített finom Optuna keresés (25 próba)...")
    print(f"  Tartományok: 1m=[{r_1m_lo}..{r_1m_hi}], 5m=[{r_5m_lo}..{r_5m_hi}], 15m=[{r_15m_lo}..{r_15m_hi}], 1h=[{r_1h_lo}..{r_1h_hi}], 4h={bp['use_4h']}")

    def obj_fine(trial: optuna.Trial) -> float:
        lb_1m = trial.suggest_int("lb_1m", r_1m_lo, r_1m_hi, step=15)
        lb_5m = trial.suggest_int("lb_5m", r_5m_lo, r_5m_hi, step=60)
        lb_15m = trial.suggest_int("lb_15m", r_15m_lo, r_15m_hi, step=180)
        lb_1h = trial.suggest_int("lb_1h", r_1h_lo, r_1h_hi, step=360)
        score, pls, dds = run_eval(lb_1m, lb_5m, lb_15m, lb_1h, bp["use_4h"])
        trial.set_user_attr("pls", pls)
        trial.set_user_attr("dds", dds)
        print(f"  [F#{trial.number:02d}] score={score:+7.2f} | PL={pls} | 1m={lb_1m} 5m={lb_5m} 15m={lb_15m} 1h={lb_1h}", flush=True)
        return score

    study2 = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=101))
    study2.enqueue_trial({k: bp[k] for k in ("lb_1m", "lb_5m", "lb_15m", "lb_1h")})
    study2.optimize(obj_fine, n_trials=25)
    b2 = study2.best_trial
    best_all = b2 if b2.value >= b1.value else b1
    out = {
        "best_params": {**best_all.params, "use_4h": bp["use_4h"]},
        "pls": best_all.user_attrs["pls"],
        "sum_pl": round(sum(best_all.user_attrs["pls"]), 2),
        "dds": best_all.user_attrs["dds"],
        "score": round(best_all.value, 2),
    }
    os.makedirs("/data/LGBM_copilot/state", exist_ok=True)
    with open("/data/LGBM_copilot/state/optuna_qwen_lookbacks.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"\n[2. SZAKASZ VÉGEREDMÉNY] Score={out['score']} | PL={out['pls']} (Összesen: ${out['sum_pl']:+.2f}) | DD={out['dds']}")
    print("  Optimális ablakok (M1 percben):", out["best_params"])
    print(f"  Mentve: /data/LGBM_copilot/state/optuna_qwen_lookbacks.json ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
