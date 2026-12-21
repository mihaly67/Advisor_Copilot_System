#!/usr/bin/env python3
"""
Offline Walk-Forward Replay & Monte Carlo Vizsgapad ($20,000 profil)
Valós grid55_analytics.csv piaci adatokon (500ms RTT szimulációval) teszteli
a Sniper + Bunker-szűrő + Trend Trailing + Anti-Adversarial vágó rendszert.
"""
import argparse
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from avellaneda_bait_engine import AvellanedaBaitEngine
from mtf_drift_mcts import MTFDriftAnalyzer, MCTSTacticalSimulator


@dataclass
class SimPos:
    ticket: int
    side: str  # "BUY" | "SELL"
    open_price: float
    lot: float
    open_ts: float


@dataclass
class SimPending:
    ticket: int
    order_kind: str  # BUY_LIMIT, SELL_LIMIT, BUY_STOP, SELL_STOP
    price: float
    lot: float
    created_ts: float


class SimulatedMT5Broker:
    """Valósághű MT5 bróker-szimulátor tick-szintű töltéssel, valós lot-számítással és RTT késleltetéssel."""

    def __init__(self, symbol: str = "XAUUSD", initial_balance: float = 20000.0, rtt_ms: float = 500.0):
        self.symbol = symbol
        self.balance = float(initial_balance)
        self.initial_balance = float(initial_balance)
        self.rtt_sec = max(0.0, rtt_ms / 1000.0)
        self.mult = 1.0 if "BTC" in symbol else (10.0 if ("US500" in symbol or "SP500" in symbol) else 100.0)

        self.positions: List[SimPos] = []
        self.pendings: List[SimPending] = []
        self.closed_trades: List[Dict] = []
        self._next_ticket = 100000

        # EA paraméterek (SET_MODE / SET_PARAMS)
        self.ea_mode = "LIMIT"
        self.ea_lot = 0.01
        self.ea_dist = 12.0

        # Késleltetett parancssor (RTT szimuláció)
        self._cmd_queue: List[Tuple[float, str]] = []

    def enqueue_command(self, cmd: str, now_ts: float):
        self._cmd_queue.append((now_ts + self.rtt_sec, cmd))

    def process_due_commands(self, now_ts: float, bid: float, ask: float):
        due = [item for item in self._cmd_queue if item[0] <= now_ts]
        if not due:
            return
        self._cmd_queue = [item for item in self._cmd_queue if item[0] > now_ts]
        for _, cmd in due:
            self._exec_command(cmd, now_ts, bid, ask)

    def _pos_pnl(self, p: SimPos, bid: float, ask: float) -> float:
        pts = (bid - p.open_price) if p.side == "BUY" else (p.open_price - ask)
        return round(pts * p.lot * self.mult, 2)

    def _close_pos(self, p: SimPos, now_ts: float, bid: float, ask: float, reason: str = ""):
        pnl = self._pos_pnl(p, bid, ask)
        self.balance = round(self.balance + pnl, 2)
        self.closed_trades.append(
            {
                "ticket": p.ticket,
                "side": p.side,
                "lot": p.lot,
                "open_price": p.open_price,
                "close_price": bid if p.side == "BUY" else ask,
                "open_ts": p.open_ts,
                "close_ts": now_ts,
                "pnl_usd": pnl,
                "reason": reason,
            }
        )

    def _exec_command(self, cmd: str, now_ts: float, bid: float, ask: float):
        parts = cmd.split("|")
        op = parts[0]

        if op == "SET_MODE" and len(parts) >= 2:
            self.ea_mode = parts[1].upper()
        elif op == "SET_PARAMS" and len(parts) >= 6:
            self.ea_lot = max(0.01, float(parts[1]))
            self.ea_dist = float(parts[5])
        elif op in ("MARKET_BUY", "MARKET_SELL"):
            side = "BUY" if op == "MARKET_BUY" else "SELL"
            lot = round(float(parts[1]), 2) if len(parts) >= 2 else self.ea_lot
            px = ask if side == "BUY" else bid
            self._next_ticket += 1
            self.positions.append(SimPos(self._next_ticket, side, px, lot, now_ts))
        elif op in ("BUY_LIMIT", "SELL_LIMIT", "BUY_STOP", "SELL_STOP") and len(parts) >= 3:
            px = float(parts[1])
            lot = round(float(parts[2]), 2)
            self._next_ticket += 1
            self.pendings.append(SimPending(self._next_ticket, op, px, lot, now_ts))
        elif op == "FIREGRID" and len(parts) >= 3:
            side = parts[1].upper()
            lot = round(float(parts[2]), 2)
            dist = max(0.5, self.ea_dist if self.ea_dist < 30.0 else self.ea_dist * 0.1)
            if self.ea_mode == "LIMIT":
                kind = "BUY_LIMIT" if side == "BUY" else "SELL_LIMIT"
                px = (bid - dist) if side == "BUY" else (ask + dist)
            else:
                kind = "BUY_STOP" if side == "BUY" else "SELL_STOP"
                px = (ask + dist) if side == "BUY" else (bid - dist)
            self._next_ticket += 1
            self.pendings.append(SimPending(self._next_ticket, kind, round(px, 2), lot, now_ts))
        elif op == "MODIFY" and len(parts) >= 3:
            try:
                tk = int(float(parts[1]))
                new_px = float(parts[2])
                for o in self.pendings:
                    if o.ticket == tk:
                        o.price = new_px
                        break
            except ValueError:
                pass
        elif op == "CANCEL" and len(parts) >= 2:
            try:
                tk = int(float(parts[1]))
                self.pendings = [o for o in self.pendings if o.ticket != tk]
            except ValueError:
                pass
        elif op == "CLOSE_PENDINGS":
            self.pendings.clear()
        elif op == "CEASE_FIRE":
            self.pendings.clear()
        elif op == "CLOSE_POS" and len(parts) >= 2:
            tk = int(parts[1])
            for i, p in enumerate(self.positions):
                if p.ticket == tk:
                    self._close_pos(p, now_ts, bid, ask, "CLOSE_POS")
                    self.positions.pop(i)
                    break
        elif op == "CLOSE_PROFIT":
            rem = []
            for p in self.positions:
                if self._pos_pnl(p, bid, ask) >= 0:
                    self._close_pos(p, now_ts, bid, ask, "CLOSE_PROFIT")
                else:
                    rem.append(p)
            self.positions = rem
        elif op == "CLOSE_LOSSES":
            rem = []
            for p in self.positions:
                if self._pos_pnl(p, bid, ask) < 0:
                    self._close_pos(p, now_ts, bid, ask, "CLOSE_LOSSES")
                else:
                    rem.append(p)
            self.positions = rem

    def on_tick(self, now_ts: float, bid: float, ask: float):
        # 1. Esedékes parancsok végrehajtása (RTT után)
        self.process_due_commands(now_ts, bid, ask)

        # 2. Pending teljesülések ellenőrzése
        rem_pend = []
        for o in self.pendings:
            filled = False
            fill_px = o.price
            if o.order_kind == "BUY_LIMIT" and ask <= o.price:
                filled = True
                fill_px = ask
            elif o.order_kind == "SELL_LIMIT" and bid >= o.price:
                filled = True
                fill_px = bid
            elif o.order_kind == "BUY_STOP" and ask >= o.price:
                filled = True
                fill_px = ask
            elif o.order_kind == "SELL_STOP" and bid <= o.price:
                filled = True
                fill_px = bid

            if filled:
                side = "BUY" if o.order_kind.startswith("BUY") else "SELL"
                self.positions.append(SimPos(o.ticket, side, fill_px, o.lot, now_ts))
            else:
                rem_pend.append(o)
        self.pendings = rem_pend

    def snapshot(self, bid: float, ask: float) -> Tuple[List[Dict], List[Dict], float, float]:
        live_pos = []
        tot_pl = 0.0
        for p in self.positions:
            pnl = self._pos_pnl(p, bid, ask)
            tot_pl += pnl
            live_pos.append(
                {
                    "ticket": p.ticket,
                    "type": p.side,
                    "price": p.open_price,
                    "lot": p.lot,
                    "pnl_usd": pnl,
                    "open_ts": p.open_ts,
                }
            )
        live_pend = [
            {"ticket": o.ticket, "order_kind": o.order_kind, "price": o.price, "lot": o.lot}
            for o in self.pendings
        ]
        equity = round(self.balance + tot_pl, 2)
        return live_pos, live_pend, round(tot_pl, 2), equity


def run_replay(
    df: pd.DataFrame,
    symbol: str = "XAUUSD",
    initial_balance: float = 20000.0,
    rtt_ms: float = 500.0,
    basket_tp: float = 3.50,
    lot_min: float = 0.01,
    lot_max: float = 0.03,
    bunker_min_sigma: float = 0.12,
    trail_giveback_pct: float = 0.25,
    wrong_cut_usd: float = 6.00,
    hard_cut_usd: float = 14.00,
    max_pos: int = 6,
    use_mcts: bool = True,
) -> Dict:
    broker = SimulatedMT5Broker(symbol=symbol, initial_balance=initial_balance, rtt_ms=rtt_ms)
    bait = AvellanedaBaitEngine(symbol=symbol, lot_size=lot_min)
    if use_mcts:
        MCTSTacticalSimulator.warmup()

    peak_eq = initial_balance
    peak_bal = initial_balance
    max_dd = 0.0
    max_dd_pct = 0.0
    max_bal_dd = 0.0
    balance_guard_active = False
    is_micro = initial_balance <= 300.0
    eq_dd_lim = 3.0 if is_micro else 40.0
    bal_pl_lim = -2.0 if is_micro else -25.0
    trail_active = False
    trail_peak = 0.0
    deployed = False
    post_wait_until = 0.0
    last_basket_close_ts = 0.0
    last_wcut_ts = 0.0
    closed_cd: Dict[int, float] = {}
    bunker_skips = 0
    trail_closes = 0
    normal_tp_closes = 0
    mcts_vetoes = 0
    mcts_prunes = 0

    bars_m1: List[Dict] = []
    cur_bar_bkt = -1
    last_mtf_ts = 0.0
    last_mcts_prune_ts = 0.0
    mtf_drift = {"bias": "NEUTRAL", "strength": 0.0}
    mcts_decision = {"best_action": "ALLOW_BOTH", "veto_counter": False, "prune_counter": False, "prune_tickets": []}

    ts_arr = pd.to_datetime(df["timestamp"]).dt.as_unit("ms").astype("int64").to_numpy() / 1e3
    bids = df["bid"].to_numpy(dtype=float)
    asks = df["ask"].to_numpy(dtype=float)
    biases = df["bias"].astype(str).to_numpy()
    sweeps = df["sweep_zone"].astype(str).to_numpy()

    for i in range(len(df)):
        now_ts = float(ts_arr[i])
        bid = float(bids[i])
        ask = float(asks[i])
        mid = 0.5 * (bid + ask)
        bkt = int(now_ts // 60.0)
        if bkt != cur_bar_bkt:
            cur_bar_bkt = bkt
            bars_m1.append({"time": bkt * 60, "open": mid, "high": mid, "low": mid, "close": mid})
            if len(bars_m1) > 520:
                bars_m1.pop(0)
        else:
            cb = bars_m1[-1]
            if mid > cb["high"]:
                cb["high"] = mid
            if mid < cb["low"]:
                cb["low"] = mid
            cb["close"] = mid

        raw_bias = biases[i] if biases[i] in ("BULLISH", "BEARISH") else "NEUTRAL"
        sw = sweeps[i]
        has_ssl = "SSL" in sw
        has_bsl = "BSL" in sw
        in_sweep = has_ssl or has_bsl

        broker.on_tick(now_ts, bid, ask)
        live_pos, live_pend, tot_pl, equity = broker.snapshot(bid, ask)

        if use_mcts and (now_ts - last_mtf_ts >= 5.0):
            last_mtf_ts = now_ts
            mtf_drift = MTFDriftAnalyzer.analyze(bars_m1, mid)
            _, _, cur_sig_mtf = bait.compute_micro_kinematics()
            b_lots = sum(p["lot"] for p in live_pos if p["type"] == "BUY")
            s_lots = sum(p["lot"] for p in live_pos if p["type"] == "SELL")
            b_pl = sum(p["pnl_usd"] for p in live_pos if p["type"] == "BUY")
            s_pl = sum(p["pnl_usd"] for p in live_pos if p["type"] == "SELL")
            c_side = "SELL" if mtf_drift["bias"] == "BULLISH" else ("BUY" if mtf_drift["bias"] == "BEARISH" else "")
            c_pos = [p for p in live_pos if p["type"] == c_side] if c_side else []
            mcts_decision = MCTSTacticalSimulator.evaluate(
                mtf_bias=mtf_drift["bias"],
                mtf_strength=mtf_drift["strength"],
                buy_lots=b_lots,
                sell_lots=s_lots,
                buy_pl=b_pl,
                sell_pl=s_pl,
                sigma=cur_sig_mtf,
                symbol=symbol,
                counter_positions=c_pos,
                now_ts=now_ts,
            )
            if (
                mcts_decision.get("prune_counter", False)
                and mcts_decision.get("prune_tickets")
                and (now_ts - last_mcts_prune_ts >= 30.0)
            ):
                pruned = False
                for ptk in mcts_decision["prune_tickets"]:
                    if now_ts - closed_cd.get(ptk, 0.0) < 10.0:
                        continue
                    broker.enqueue_command(f"CLOSE_POS|{ptk}", now_ts)
                    closed_cd[ptk] = now_ts
                    mcts_prunes += 1
                    pruned = True
                if pruned:
                    last_mcts_prune_ts = now_ts

        bias = mtf_drift["bias"] if (use_mcts and mtf_drift.get("strength", 0.0) >= 0.48 and mtf_drift.get("bias") in ("BULLISH", "BEARISH")) else raw_bias

        if equity > peak_eq:
            peak_eq = equity
        if broker.balance > peak_bal:
            peak_bal = broker.balance
        dd = peak_eq - equity
        bal_dd = peak_bal - broker.balance
        if dd > max_dd:
            max_dd = dd
            max_dd_pct = (dd / peak_eq) * 100.0 if peak_eq > 0 else 0.0
        if bal_dd > max_bal_dd:
            max_bal_dd = bal_dd
        balance_guard_active = (
            dd >= eq_dd_lim
            or bal_dd >= eq_dd_lim
            or (broker.balance - initial_balance) <= bal_pl_lim
        )

        if len(live_pos) == 0:
            trail_active = False
            trail_peak = 0.0
            deployed = False

        # 1. Kosár TP + Trend Trailing
        if deployed and len(live_pos) >= 1:
            buy_lots = sum(p["lot"] for p in live_pos if p["type"] == "BUY")
            sell_lots = sum(p["lot"] for p in live_pos if p["type"] == "SELL")
            net_dir = "BULLISH" if buy_lots > sell_lots + 1e-6 else ("BEARISH" if sell_lots > buy_lots + 1e-6 else "NEUTRAL")
            aligned_trend = (bias != "NEUTRAL" and net_dir == bias)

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
                deployed = False
                trail_active = False
                trail_peak = 0.0
                post_wait_until = now_ts + (8.0 if bias != "NEUTRAL" else 15.0)
                continue

        if now_ts < post_wait_until:
            continue

        # 2. Bunker-szűrő + Sniper indulás
        if not deployed and len(live_pos) == 0:
            bait.record_tick(bid, ask, now_ts)
            _, _, cur_sigma = bait.compute_micro_kinematics()
            if (bias == "NEUTRAL" and not in_sweep) or (cur_sigma < bunker_min_sigma and not in_sweep):
                bunker_skips += 1
                continue
            sniper_dir = "BUY" if bias == "BULLISH" else ("SELL" if bias == "BEARISH" else "BUY")
            s_lot = lot_min if (is_micro or balance_guard_active) else (lot_max if (bias != "NEUTRAL" and in_sweep) else lot_min)
            opp_dir = "SELL" if sniper_dir == "BUY" else "BUY"
            broker.enqueue_command(f"MARKET_{sniper_dir}|{s_lot:.2f}", now_ts)
            strong_one_way = (bias != "NEUTRAL") and (
                balance_guard_active or (use_mcts and mtf_drift.get("strength", 0.0) >= 0.48)
            )
            if not strong_one_way:
                broker.enqueue_command("SET_MODE|LIMIT", now_ts)
                broker.enqueue_command(f"SET_PARAMS|{lot_min:.2f}|1.00|1.20|1|12.00", now_ts)
                broker.enqueue_command(f"FIREGRID|{opp_dir}|{lot_min:.2f}", now_ts)
            deployed = True
            continue

        # 3. Avellaneda Bait Engine értékelése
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
            has_ssl_sweep=has_ssl,
            has_bsl_sweep=has_bsl,
            buy_pl=buy_pl,
            sell_pl=sell_pl,
        )
        veto_c = bool(use_mcts and mcts_decision.get("veto_counter", False))
        mtf_b = mtf_drift.get("bias", "NEUTRAL")
        active_block_bias = mtf_b if (veto_c and mtf_b in ("BULLISH", "BEARISH")) else (
            bias if bias in ("BULLISH", "BEARISH") else "NEUTRAL"
        )
        for bc in bait_cmds:
            parts_bc = bc.split("|")
            op_bc = parts_bc[0]
            if active_block_bias in ("BULLISH", "BEARISH"):
                cmd_side = None
                if op_bc == "MARKET_BUY" or op_bc.startswith("BUY_"):
                    cmd_side = "BUY"
                elif op_bc == "MARKET_SELL" or op_bc.startswith("SELL_"):
                    cmd_side = "SELL"
                elif op_bc == "FIREGRID" and len(parts_bc) >= 2:
                    cmd_side = parts_bc[1].upper()
                if (active_block_bias == "BEARISH" and cmd_side == "BUY") or (active_block_bias == "BULLISH" and cmd_side == "SELL"):
                    mcts_vetoes += 1
                    continue
            if op_bc in ("MARKET_BUY", "MARKET_SELL") and len(live_pos) >= max_pos:
                continue
            if op_bc in ("BUY_LIMIT", "SELL_LIMIT", "BUY_STOP", "SELL_STOP", "FIREGRID") and (
                len(live_pos) >= max_pos or (len(live_pos) + len(live_pend) >= max_pos + 2)
            ):
                continue
            broker.enqueue_command(bc, now_ts)

        # 4. Zaj- és Hedge-védett vágók ($20k profil)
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

    # Záró egyenleg
    _, _, final_float, final_eq = broker.snapshot(float(bids[-1]), float(asks[-1]))
    trades = broker.closed_trades
    wins = [t["pnl_usd"] for t in trades if t["pnl_usd"] > 0]
    losses = [t["pnl_usd"] for t in trades if t["pnl_usd"] < 0]
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)
    win_rate = round((len(wins) / len(trades)) * 100.0, 1) if trades else 0.0
    net_pl = round(final_eq - initial_balance, 2)

    return {
        "net_pl": net_pl,
        "final_balance": round(broker.balance, 2),
        "final_equity": final_eq,
        "max_dd": round(max_dd, 2),
        "max_bal_dd": round(max_bal_dd, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "trades": len(trades),
        "win_rate": win_rate,
        "profit_factor": pf,
        "bunker_skips": bunker_skips,
        "trail_closes": trail_closes,
        "normal_tp_closes": normal_tp_closes,
        "mcts_vetoes": mcts_vetoes,
        "mcts_prunes": mcts_prunes,
        "trade_pnls": [t["pnl_usd"] for t in trades],
    }


def monte_carlo_bootstrap(trade_pnls: List[float], initial_balance: float = 20000.0, n_sims: int = 500, seed: int = 42) -> Dict:
    if not trade_pnls:
        return {"p_profit": 0.0, "median_pl": 0.0, "var95_dd": 0.0, "worst_dd": 0.0}
    rng = np.random.default_rng(seed)
    arr = np.array(trade_pnls, dtype=float)
    n = len(arr)
    final_pls = []
    max_dds = []
    for _ in range(n_sims):
        sample = rng.choice(arr, size=n, replace=True)
        eq_curve = initial_balance + np.cumsum(sample)
        peaks = np.maximum.accumulate(np.insert(eq_curve, 0, initial_balance))[1:]
        dds = peaks - eq_curve
        final_pls.append(float(eq_curve[-1] - initial_balance))
        max_dds.append(float(np.max(dds)))
    return {
        "p_profit": round(float(np.mean(np.array(final_pls) > 0) * 100.0), 1),
        "median_pl": round(float(np.median(final_pls)), 2),
        "p05_pl": round(float(np.percentile(final_pls, 5)), 2),
        "var95_dd": round(float(np.percentile(max_dds, 95)), 2),
        "worst_dd": round(float(np.max(max_dds)), 2),
    }


def main():
    ap = argparse.ArgumentParser(description="LGBM Copilot Offline Walk-Forward Replay Vizsgapad ($20,000)")
    ap.add_argument("--csv", default="/data/LGBM_copilot/logs/grid55_analytics.csv")
    ap.add_argument("--symbol", default="XAUUSD")
    ap.add_argument("--balance", type=float, default=20000.0)
    ap.add_argument("--rtt-ms", type=float, default=500.0)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--mc-sims", type=int, default=500)
    ap.add_argument("--max-pos", type=int, default=6)
    ap.add_argument("--optuna-trials", type=int, default=0)
    ap.add_argument("--no-mcts", action="store_true")
    ap.add_argument("--start", default=None, help="Kezdő timestamp szűrő (pl. '2026-12-02 00:30:00')")
    ap.add_argument("--end", default=None, help="Záró timestamp szűrő (pl. '2026-12-02 05:05:00')")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df = df[df["symbol"] == args.symbol].sort_values("timestamp").reset_index(drop=True)
    if args.start:
        df = df[df["timestamp"] >= args.start].reset_index(drop=True)
    if args.end:
        df = df[df["timestamp"] <= args.end].reset_index(drop=True)
    if len(df) < 100:
        print(f"Kevés adat ({len(df)} sor) a(z) {args.symbol} szimbólumhoz!")
        return

    is_micro = args.balance <= 300.0
    best_params = {
        "basket_tp": 0.90 if is_micro else 3.50,
        "bunker_min_sigma": 0.12,
        "trail_giveback_pct": 0.25,
        "wrong_cut_usd": 1.20 if is_micro else 6.00,
        "hard_cut_usd": 2.50 if is_micro else 14.00,
        "max_pos": min(args.max_pos, 4) if is_micro else args.max_pos,
    }

    if args.optuna_trials > 0:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        split_idx = len(df) // 2
        df_is = df.iloc[:split_idx].reset_index(drop=True)

        def objective(trial):
            p = {
                "basket_tp": trial.suggest_float("basket_tp", 2.0, 8.0),
                "bunker_min_sigma": trial.suggest_float("bunker_min_sigma", 0.05, 0.45),
                "trail_giveback_pct": trial.suggest_float("trail_giveback_pct", 0.15, 0.40),
                "wrong_cut_usd": trial.suggest_float("wrong_cut_usd", 4.0, 10.0),
                "hard_cut_usd": trial.suggest_float("hard_cut_usd", 10.0, 24.0),
                "max_pos": trial.suggest_int("max_pos", 4, 8),
            }
            r = run_replay(df_is, symbol=args.symbol, initial_balance=args.balance, rtt_ms=args.rtt_ms, use_mcts=not args.no_mcts, **p)
            # Calmar-szerű célfüggvény: Nettó P&L jutalmazása, MaxDD büntetése
            return r["net_pl"] - 0.65 * r["max_dd"]

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=args.optuna_trials)
        best_params.update(study.best_params)
        print(f"🔬 [OPTUNA IS-TUNING ({args.optuna_trials} trial)] Legjobb paraméterek: {best_params}")

    print(f"=== OFFLINE WALK-FORWARD REPLAY ({args.symbol}, ${args.balance:,.0f}, RTT={args.rtt_ms:.0f}ms, MaxPos={best_params['max_pos']}, {len(df)} tick) ===")
    fold_size = len(df) // args.folds
    all_trade_pnls = []
    tot_net = 0.0

    for f in range(args.folds):
        start_idx = f * fold_size
        end_idx = (f + 1) * fold_size if f < args.folds - 1 else len(df)
        sub = df.iloc[start_idx:end_idx].reset_index(drop=True)
        res = run_replay(sub, symbol=args.symbol, initial_balance=args.balance, rtt_ms=args.rtt_ms, use_mcts=not args.no_mcts, **best_params)
        all_trade_pnls.extend(res["trade_pnls"])
        tot_net += res["net_pl"]
        t0, t1 = sub["timestamp"].iloc[0], sub["timestamp"].iloc[-1]
        tag = " (OOS)" if (args.optuna_trials > 0 and f >= args.folds // 2) else ""
        print(
            f"Fold {f+1}/{args.folds}{tag} [{t0} → {t1}] | Net: ${res['net_pl']:+.2f} | "
            f"Bal: ${res['final_balance']:,.2f} (BalDD: ${res['max_bal_dd']:.2f}) | "
            f"MaxDD: ${res['max_dd']:.2f} ({res['max_dd_pct']:.2f}%) | Trades: {res['trades']} | "
            f"WinR: {res['win_rate']}% | PF: {res['profit_factor']} | "
            f"Bunker: {res['bunker_skips']} | TrailTP: {res['trail_closes']} | NormTP: {res['normal_tp_closes']} | "
            f"Veto: {res['mcts_vetoes']} | Prune: {res['mcts_prunes']}"
        )

    mc = monte_carlo_bootstrap(all_trade_pnls, initial_balance=args.balance, n_sims=args.mc_sims)
    print("\n=== ÖSSZESÍTÉS & MONTE CARLO ({} szimuláció) ===".format(args.mc_sims))
    print(f"Összesített Walk-Forward Nettó P&L: ${tot_net:+.2f} | Összes zárás: {len(all_trade_pnls)}")
    print(
        f"MC Profit Valószínűség: {mc['p_profit']}% | Medián P&L: ${mc['median_pl']:+.2f} | "
        f"5% P&L: ${mc['p05_pl']:+.2f} | 95% VaR DD: ${mc['var95_dd']:.2f} | Worst DD: ${mc['worst_dd']:.2f}"
    )


if __name__ == "__main__":
    main()
