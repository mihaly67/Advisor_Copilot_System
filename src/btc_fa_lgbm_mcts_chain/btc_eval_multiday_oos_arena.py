#!/usr/bin/env python3
"""
btc_eval_multiday_oos_arena.py
==============================
Multi-regime Blind OOS Arena for the BTCUSD Autonomous Commander (L1 -> L2 -> L3 -> L4):
  - Evaluates 5 diverse Binance Futures 1s regime windows (MEGA_VOL, TREND_UP, TREND_DOWN,
    CHOP_RANGE, QUIET_WKND) with honest simulated IC Markets spread + 0.55s execution latency.
  - Evaluates 1 recent live-broker Dec 15 Deep-L2 window (real IC bid/ask + Deep-L2 + 30d TCN).
  - Produces rich exit-cause & R:R diagnostics (`SL_HIT`, `HARD_COUNTER_CUT`, `HARVEST_CLOSE`,
    `SACRIFICE_DETACHED`, `T0_WAVE`, `BASKET_TRAIL`, hold durations) in
    `/data/LGBM_copilot/state/btc_multiday_oos_baseline.json`.
"""
import argparse
from collections import Counter, defaultdict
import concurrent.futures
import datetime
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("COPILOT_OFFLINE_EVAL", "1")

import numpy as np

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_fa_lgbm_mcts_chain.btc_eval_deep_l2_commander_ab import (
    _attach_raw_fields,
    load_merged_1s_stream_rows,
)
from btc_fa_lgbm_mcts_chain.btc_eval_tonight_battlefield_oos import _MetricsBroker
from btc_fa_lgbm_mcts_chain.btc_project_causal_engines_cache import (
    load_day_engine_cache,
    load_live_deep_l2_engine_cache,
)
from btc_fa_lgbm_mcts_chain.btc_l2_commander_fa_lgbm_mcts import (
    DEFAULT_COMMANDER_PKL,
    DEFAULT_PLAYBOOK_TXT,
)
from btc_fa_lgbm_mcts_chain.btc_l5_orchestrator_fa_lgbm_mcts import BtcFaLgbmMctsChain
from btc_fa_lgbm_mcts_chain.btc_train_exam_50_50_fa_lgbm_mcts import (
    USD_PER_PT_001,
    _ArenaCfg,
)
from btc_fa_lgbm_mcts_chain.btc_train_phase3_sigint_fa_lgbm_mcts import (
    CausalSigintStream,
    _compute_tiered_floor,
)

CORPUS_DIR = "/data/LGBM_copilot/data/binance_btc_1s_202612"
MANIFEST_PATH = os.path.join(CORPUS_DIR, "manifest.json")
DEFAULT_REPORT_OUT = "/data/LGBM_copilot/state/btc_multiday_oos_baseline.json"


class _DiagBroker(_MetricsBroker):
    """_MetricsBroker with per-close reason and holding-duration attribution."""

    def __init__(self):
        super().__init__()
        self.exit_events: List[Tuple[float, str, float]] = []
        self.entry_events: List[Tuple[float, str]] = []
        self.pending_close_tags: Dict[int, str] = {}
        self.ticket_entry_tags: Dict[int, str] = {}
        self._pend_open_tags: Dict[Tuple[str, float], str] = {}
        self._mkt_tag_fifo: List[str] = []

    def enqueue_tagged(self, cmd: str, tag: str, now_ts: float, latency_sec: float, is_bot: bool):
        up = cmd.split("|")[0].upper()
        if up.startswith("MARKET_"):
            self._mkt_tag_fifo.append(tag)
        elif up.endswith("_LIMIT") or up.endswith("_STOP"):
            try:
                px = round(float(cmd.split("|")[1]), 2)
                self._pend_open_tags[(up, px)] = tag
            except Exception:
                pass
        self.enqueue(cmd, now_ts, latency_sec=latency_sec, is_bot=is_bot)

    def step_market(self, bid: float, ask: float, now_ts: float):
        rem_q = []
        for exec_t, cmd, is_bot in self.queue:
            if exec_t <= now_ts + 1e-9:
                self._exec_diag(cmd, bid, ask, now_ts, is_bot)
            else:
                rem_q.append((exec_t, cmd, is_bot))
        self.queue = rem_q

        rem_p = []
        for o in self.pendings:
            ok, px = o["order_kind"], o["price"]
            filled = (
                (ok == "BUY_LIMIT" and ask <= px)
                or (ok == "SELL_LIMIT" and bid >= px)
                or (ok == "BUY_STOP" and ask >= px)
                or (ok == "SELL_STOP" and bid <= px)
            )
            if filled and len(self.positions) < 12:
                side = "BUY" if ok.startswith("BUY") else "SELL"
                tk = self.next_tk
                self.next_tk += 1
                self.positions.append(
                    {"ticket": tk, "type": side, "price": px, "lot": o["lot"], "pnl_usd": 0.0, "open_ts": now_ts}
                )
                self.ticket_entry_tags[tk] = self._pend_open_tags.pop((ok, round(float(px), 2)), ok)
                if o["is_bot"]:
                    self.bot_tickets.add(tk)
                self.trades += 1
            else:
                rem_p.append(o)
        self.pendings = rem_p

        rem_pos = []
        float_pl = 0.0
        bot_float_pl = 0.0
        for p in self.positions:
            lot_m = p["lot"] / 0.01
            if p["type"] == "BUY":
                pnl = (bid - p["price"]) * USD_PER_PT_001 * lot_m
                sl_hit = p["ticket"] in self.pos_sl and bid <= self.pos_sl[p["ticket"]]
            else:
                pnl = (p["price"] - ask) * USD_PER_PT_001 * lot_m
                sl_hit = p["ticket"] in self.pos_sl and ask >= self.pos_sl[p["ticket"]]
            p["pnl_usd"] = pnl
            if sl_hit:
                self.realized += pnl
                self.closed_pnls.append(round(float(pnl), 4))
                hold_s = max(0.0, float(now_ts) - float(p.get("open_ts", now_ts)))
                tag = "SL_HIT_WIN" if pnl >= 0.0 else "SL_HIT_LOSS"
                self.exit_events.append((round(float(pnl), 4), tag, round(hold_s, 1)))
                self.entry_events.append((round(float(pnl), 4), self.ticket_entry_tags.pop(p["ticket"], "UNKNOWN")))
                self.pos_sl.pop(p["ticket"], None)
            else:
                float_pl += pnl
                if p["ticket"] in self.bot_tickets:
                    bot_float_pl += pnl
                rem_pos.append(p)
        self.positions = rem_pos

        eq = self.realized + float_pl
        if eq > self.peak_eq:
            self.peak_eq = eq
        self.max_dd = max(self.max_dd, self.peak_eq - eq)
        return eq, float_pl, bot_float_pl

    def _exec_diag(self, cmd: str, bid: float, ask: float, now_ts: float, is_bot: bool):
        p = cmd.split("|")
        op = p[0].upper()
        prev_max_tk = self.next_tk
        if op == "CLOSE_POS" and len(p) >= 2:
            tk = int(p[1])
            for pos in self.positions:
                if pos["ticket"] == tk:
                    lot_m = pos["lot"] / 0.01
                    pnl = ((bid - pos["price"]) if pos["type"] == "BUY" else (pos["price"] - ask)) * USD_PER_PT_001 * lot_m
                    self.closed_pnls.append(round(float(pnl), 4))
                    hold_s = max(0.0, float(now_ts) - float(pos.get("open_ts", now_ts)))
                    r_tag = self.pending_close_tags.pop(tk, "CMD_CLOSE")
                    self.exit_events.append((round(float(pnl), 4), r_tag, round(hold_s, 1)))
                    self.entry_events.append((round(float(pnl), 4), self.ticket_entry_tags.pop(tk, "UNKNOWN")))
                    break
        super()._exec(cmd, bid, ask, now_ts, is_bot)
        if op.startswith("MARKET_") and self.next_tk > prev_max_tk:
            e_tag = self._mkt_tag_fifo.pop(0) if self._mkt_tag_fifo else op
            self.ticket_entry_tags[prev_max_tk] = e_tag

    def close_all_tagged(self, reason: str, now_ts: float):
        for pos in self.positions:
            pnl = float(pos.get("pnl_usd", 0.0) or 0.0)
            self.closed_pnls.append(round(pnl, 4))
            hold_s = max(0.0, float(now_ts) - float(pos.get("open_ts", now_ts)))
            self.exit_events.append((round(pnl, 4), reason, round(hold_s, 1)))
            self.entry_events.append((round(pnl, 4), self.ticket_entry_tags.pop(pos["ticket"], "UNKNOWN")))
        super(_MetricsBroker, self).close_all()


def _pick_6h_slice(d: Any, hours: float, warmup_s: int = 1800) -> Tuple[int, int]:
    """Select the highest-activity `hours`-long slice on the day with >= warmup_s prefix."""
    n = int(len(d["ts"]))
    win_s = int(round(hours * 3600))
    if n <= win_s + warmup_s + 60:
        return min(warmup_s, max(400, n // 10)), n
    close = d["close"]
    best_i = warmup_s
    best_score = -1.0
    for s_idx in range(warmup_s, n - win_s + 1, 1800):
        sl = close[s_idx : s_idx + win_s]
        rng = float(np.max(sl) - np.min(sl))
        # Path length captures chop+trend activity evenly
        path = float(np.sum(np.abs(np.diff(sl[::60]))))
        score = rng + 0.25 * path
        if score > best_score:
            best_score = score
            best_i = s_idx
    return max(0, best_i - warmup_s), best_i + win_s


def _build_binance_window_rows(day: str, hours: float, warmup_s: int = 1800) -> Tuple[List[Dict[str, Any]], int, str]:
    npz_path = os.path.join(CORPUS_DIR, f"BTCUSDT_1s_{day}.npz")
    d = np.load(npz_path)
    i0, i1 = _pick_6h_slice(d, hours=hours, warmup_s=warmup_s)

    ts = d["ts"][i0:i1]
    close = d["close"][i0:i1]
    high = d["high"][i0:i1]
    low = d["low"][i0:i1]
    cvd5 = d["cvd_5s"][i0:i1]
    cvd15 = d["cvd_15s"][i0:i1]
    cvd60 = d["cvd_60s"][i0:i1]
    imb1 = d["bd_imb_1pct"][i0:i1]
    imb2 = d["bd_imb_2pct"][i0:i1]

    # Causal rolling 1m range for honest simulated IC Markets CFD spread
    m = len(ts)
    # 60s rolling max/min causally via padded numpy stride
    h_pad = np.concatenate((np.repeat(high[0], 59), high))
    l_pad = np.concatenate((np.repeat(low[0], 59), low))
    from numpy.lib.stride_tricks import sliding_window_view
    rng_1m = np.max(sliding_window_view(h_pad, 60), axis=1) - np.min(sliding_window_view(l_pad, 60), axis=1)
    spr = np.clip(5.0 + 0.015 * np.maximum(0.0, rng_1m - 120.0), 5.0, 15.0)

    rows: List[Dict[str, Any]] = []
    for j in range(m):
        mid = float(close[j])
        sp = float(spr[j])
        rows.append({
            "ts": float(ts[j]),
            "futures_mid": mid,
            "ic_mid": mid,
            "ic_spread": round(sp, 2),
            "ic_bid": mid - 0.5 * sp,
            "ic_ask": mid + 0.5 * sp,
            "cvd_5s_btc": float(cvd5[j]),
            "cvd_15s_btc": float(cvd15[j]),
            "cvd_60s_btc": float(cvd60[j]),
            "obi_5": float(imb1[j]),
            "obi_10": float(imb2[j]),
            "obi_0_25": 0.0,
            "obi_25_150": 0.0,
            "obi_150_500": 0.0,
            "obi_500_1200": 0.0,
            "deep_book_skew": float(imb1[j]),
            "deep_wall_skew": 0.0,
            "deep_bid_btc_500": 0.0,
            "deep_ask_btc_500": 0.0,
            "whale_bid_usd": 0.0,
            "whale_ask_usd": 0.0,
            "whale_bid_dist_usd": 0.0,
            "whale_ask_dist_usd": 0.0,
            "absorption_score": 0.0,
            "spoof_pull_score": 0.0,
            "max_depth_usd": 0.0,
        })

    idx_oos = min(warmup_s, max(400, m // 8))
    dt0 = datetime.datetime.fromtimestamp(float(ts[idx_oos]), tz=datetime.timezone.utc).strftime("%m-%d %H:%M")
    dt1 = datetime.datetime.fromtimestamp(float(ts[-1]), tz=datetime.timezone.utc).strftime("%m-%d %H:%M UTC")
    return rows, idx_oos, f"{dt0} -> {dt1}"


def _pick_regime_windows(manifest: Dict[str, Any]) -> List[Tuple[str, str]]:
    days = manifest["days"]
    used = set()
    picks: List[Tuple[str, str]] = []

    # 1. Highest volatility day (MEGA_VOL)
    d_vol = max(days, key=lambda x: x["range_pct"])
    picks.append(("1_MEGA_VOL", d_vol["day"]))
    used.add(d_vol["day"])

    # 2. Strongest Bull Trend day
    bull_cand = [x for x in days if x["day"] not in used and x["ret_pct"] > 0]
    d_bull = max(bull_cand or [x for x in days if x["day"] not in used], key=lambda x: x["ret_pct"])
    picks.append(("2_TREND_UP", d_bull["day"]))
    used.add(d_bull["day"])

    # 3. Strongest Bear Trend day
    bear_cand = [x for x in days if x["day"] not in used and x["ret_pct"] < 0]
    d_bear = min(bear_cand or [x for x in days if x["day"] not in used], key=lambda x: x["ret_pct"])
    picks.append(("3_TREND_DOWN", d_bear["day"]))
    used.add(d_bear["day"])

    # 4. Tightest Sideways / Chop day (weekday preferred)
    chop_cand = [x for x in days if x["day"] not in used and not x.get("is_weekend", False)]
    d_chop = min(chop_cand or [x for x in days if x["day"] not in used], key=lambda x: x["range_pct"])
    picks.append(("4_CHOP_RANGE", d_chop["day"]))
    used.add(d_chop["day"])

    # 5. Quiet Weekend day
    wk_cand = [x for x in days if x["day"] not in used and x.get("is_weekend", False)]
    d_wk = min(wk_cand or [x for x in days if x["day"] not in used], key=lambda x: x["range_pct"])
    picks.append(("5_QUIET_WKND", d_wk["day"]))
    used.add(d_wk["day"])
    return picks


def _pick_holdout_windows() -> List[Tuple[str, str]]:
    """Disjoint 6-day holdout regimes (completely separate dates from dev suite)."""
    return [
        ("H1_MEGA_VOL", "2026-12-05"),
        ("H2_TREND_UP", "2026-12-09"),
        ("H3_TREND_DOWN", "2026-12-10"),
        ("H4_CHOP_RANGE", "2026-12-11"),
        ("H5_QUIET_WKND", "2026-12-12"),
        ("H6_BEAR_DAY", "2026-12-14"),
    ]


def _evaluate_window_task(task: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    label = task["label"]
    source = task["source"]
    step_s = int(task["step"])
    rollouts = int(task["rollouts"])

    if source == "binance":
        rows, idx_oos, span_str = _build_binance_window_rows(task["day"], hours=float(task["hours"]), warmup_s=1800)
        use_nn_ob = False
        include_deep = False
        ec = load_day_engine_cache(task["day"])
    else:
        all_rows = load_merged_1s_stream_rows()
        # Take last ~5.5 hours (0.5h warmup + 5h live OOS)
        t_end = float(all_rows[-1]["ts"])
        t_cut = t_end - min(float(task["hours"]) * 3600.0, 5.0 * 3600.0)
        t_pref = t_cut - 1800.0
        rows = [r for r in all_rows if float(r["ts"]) >= t_pref]
        if len(rows) < 1000:
            rows = all_rows
            idx_oos = min(400, len(rows) // 4)
        else:
            ts_arr = np.array([float(r["ts"]) for r in rows], dtype=np.float64)
            idx_oos = max(400, int(np.searchsorted(ts_arr, t_cut, side="left")))
        use_nn_ob = True
        include_deep = True
        ec = load_live_deep_l2_engine_cache()
        tz = datetime.timezone(datetime.timedelta(hours=1))
        dt0 = datetime.datetime.fromtimestamp(float(rows[idx_oos]["ts"]), tz=tz).strftime("%m-%d %H:%M")
        dt1 = datetime.datetime.fromtimestamp(float(rows[-1]["ts"]), tz=tz).strftime("%m-%d %H:%M CET")
        span_str = f"{dt0} -> {dt1}"

    stream = CausalSigintStream(rows, engine_cache=ec)
    chain = BtcFaLgbmMctsChain(
        symbol="BTCUSD",
        model_path=str(task.get("model_path") or DEFAULT_COMMANDER_PKL),
        playbook_txt_path=DEFAULT_PLAYBOOK_TXT,
        experience_path="/tmp/_btc_arena_discard_exp.jsonl",
    )
    chain.nn_ob_use_in_decisions = bool(use_nn_ob)
    chain.nn_ob_engine.buffer.reset()
    if use_nn_ob:
        for k_seed in range(max(0, idx_oos - 400), idx_oos):
            _, sig_seed = stream.build_causal_inputs(k_seed)
            sig_seed = _attach_raw_fields(sig_seed, stream.rows[k_seed], include_deep_l2=include_deep)
            chain.nn_ob_engine.update_and_predict(
                sig_seed,
                float(stream.ts[k_seed]),
                ic_bid=float(stream.ic_bid[k_seed]),
                ic_ask=float(stream.ic_ask[k_seed]),
                fut_mid=float(stream.fut_mid[k_seed]),
            )

    cfg = _ArenaCfg(wingman_mode=False, btc_wingman_autonomous=True, max_pos=10)
    brk = _DiagBroker()
    peak_float = 0.0
    trail_active = False
    trail_start_realized = 0.0
    below_since = 0.0
    hard_cuts = 0
    last_pb_sw = 0
    pb_counts: Counter = Counter()

    for k in range(idx_oos, stream.n - 1, max(1, step_s)):
        now_t = float(stream.ts[k])
        b_k = float(stream.ic_bid[k])
        a_k = float(stream.ic_ask[k])
        _, float_pl, _ = brk.step_market(b_k, a_k, now_t)

        if not brk.positions:
            peak_float = 0.0
            trail_active = False
            trail_start_realized = brk.realized
            below_since = 0.0
        else:
            eff_pl = float_pl + (max(0.0, brk.realized - trail_start_realized) if trail_active else 0.0)
            peak_float = max(peak_float, eff_pl)

        inp, sig_k = stream.build_causal_inputs(k)
        sig_use = _attach_raw_fields(sig_k, stream.rows[k], include_deep_l2=include_deep)

        res = chain.step(
            **inp,
            lot_unit=0.01,
            live_positions=brk.positions,
            live_pendings=brk.pendings,
            bot_opened_tickets=brk.bot_tickets,
            copilot_pending_tickets=brk.cp_pend_tickets,
            peak_pl=peak_float,
            cfg=cfg,
            n_rollouts=rollouts,
            force_fallback=False,
            sigint=sig_use,
        )
        pb_counts[str(res["cmd_out"].get("playbook", "UNKNOWN"))] += 1
        last_pb_sw = int(res["cmd_out"].get("pb_switches", last_pb_sw) or last_pb_sw)
        cmds = list(res["commands"])
        active_u = list(res["telemetry"].get("l4_units", {}).get("active", []))
        close_unit_tag = next(
            (u for u in active_u if u in ("HARD_COUNTER_CUT", "HARVEST_CLOSE", "SACRIFICE_DETACHED", "EVAC_PRUNE", "FLANK_PRUNE", "BAIT_FILL_EXIT", "FORCE_PROFIT_FLOOR")),
            active_u[0] if active_u else "CMD_CLOSE",
        )
        open_unit_tag = next(
            (
                u for u in active_u
                if u not in (
                    "HARD_COUNTER_CUT", "HARVEST_CLOSE", "SACRIFICE_DETACHED", "EVAC_PRUNE", "FLANK_PRUNE",
                    "SL_SHIELD_BE", "SL_TRAIL", "AMBUSH_TRIM", "AMBUSH_CANCEL", "AMBUSH_STALE_CLEAN",
                    "BAIT_ABORT", "BAIT_RECENTER", "BAIT_PULL", "HARVEST_SL", "BAIT_FILL_CUT", "BAIT_FILL_EXIT",
                )
            ),
            active_u[0] if active_u else "UNKNOWN",
        )
        if "HARD_COUNTER_CUT" in active_u:
            hard_cuts += sum(1 for c in cmds if c.startswith("CLOSE_POS|"))
        for c in cmds:
            if c.startswith("CLOSE_POS|"):
                try:
                    brk.pending_close_tags[int(c.split("|")[1])] = f"CMD_{close_unit_tag}"
                except Exception:
                    pass
            brk.enqueue_tagged(c, open_unit_tag, now_t, latency_sec=0.55, is_bot=True)

        if brk.positions:
            blitz_on = int(res["cmd_out"].get("blitz_trend_dir", 0) or 0) != 0
            slow_tr_d = int(res["cmd_out"].get("slow_trend_dir", 0) or 0)
            net_lots_a = sum(
                (float(p.get("lot", 0.01) or 0.01) if p.get("type") == "BUY" else -float(p.get("lot", 0.01) or 0.01))
                for p in brk.positions
            )
            net_pos_d = 1 if net_lots_a > 1e-6 else (-1 if net_lots_a < -1e-6 else 0)
            slow_aligned = (slow_tr_d != 0 and net_pos_d == slow_tr_d)
            if not trail_active and (not blitz_on) and (not slow_aligned) and float_pl >= 0.90 and float_pl < 3.00:
                brk.close_all_tagged("T0_WAVE_TP", now_t)
                peak_float = 0.0
                trail_active = False
                below_since = 0.0
            elif not trail_active and (float_pl >= 3.00 or (blitz_on and float_pl >= 0.90) or (slow_aligned and float_pl >= 2.00)):
                trail_active = True
                trail_start_realized = brk.realized
                peak_float = float_pl
                below_since = 0.0
            elif trail_active:
                eff_pl = float_pl + max(0.0, brk.realized - trail_start_realized)
                fl = _compute_tiered_floor(peak_float)
                if eff_pl > fl:
                    below_since = 0.0
                elif float_pl > 0.0:
                    if peak_float >= 3.00 and blitz_on and eff_pl >= max(1.80, fl - 0.90):
                        if below_since <= 0.0:
                            below_since = now_t
                        elif (now_t - below_since) >= 1.2:
                            brk.close_all_tagged("BASKET_TRAIL", now_t)
                            peak_float = 0.0
                            trail_active = False
                            below_since = 0.0
                    else:
                        brk.close_all_tagged("BASKET_TRAIL", now_t)
                        peak_float = 0.0
                        trail_active = False
                        below_since = 0.0

    last_t = float(stream.ts[-1])
    brk.step_market(float(stream.ic_bid[-1]), float(stream.ic_ask[-1]), last_t)
    brk.close_all_tagged("EOD_CLOSE", last_t)

    wins = [x for x in brk.closed_pnls if x >= 0.0]
    losses = [x for x in brk.closed_pnls if x < 0.0]
    avg_w = float(np.mean(wins)) if wins else 0.0
    avg_l = float(np.mean(losses)) if losses else 0.0
    rr = abs(avg_w / avg_l) if avg_l < -1e-9 else (avg_w * 10.0 if avg_w > 0 else 0.0)
    worst = float(min(brk.closed_pnls)) if brk.closed_pnls else 0.0
    wr = (len(wins) / len(brk.closed_pnls)) if brk.closed_pnls else 0.0

    # Breakdown by exit reason + average hold seconds
    by_reason: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    hold_wins, hold_losses = [], []
    for pnl_v, r_tag, h_s in brk.exit_events:
        by_reason[r_tag].append((pnl_v, h_s))
        if pnl_v >= 0.0:
            hold_wins.append(h_s)
        else:
            hold_losses.append(h_s)

    exit_summary = {}
    for r_tag, items in sorted(by_reason.items(), key=lambda x: sum(v[0] for v in x[1])):
        pnls = [v[0] for v in items]
        holds = [v[1] for v in items]
        exit_summary[r_tag] = {
            "n": len(items),
            "sum_pnl": round(float(sum(pnls)), 3),
            "avg_pnl": round(float(np.mean(pnls)), 3),
            "win_pct": round(100.0 * sum(1 for x in pnls if x >= 0.0) / len(pnls), 1),
            "avg_hold_s": round(float(np.mean(holds)), 1),
        }

    by_entry: Dict[str, List[float]] = defaultdict(list)
    for pnl_v, e_tag in brk.entry_events:
        by_entry[e_tag].append(pnl_v)
    entry_summary = {
        e_tag: {
            "n": len(vals),
            "sum_pnl": round(float(sum(vals)), 3),
            "avg_pnl": round(float(np.mean(vals)), 3),
            "win_pct": round(100.0 * sum(1 for x in vals if x >= 0.0) / len(vals), 1),
        }
        for e_tag, vals in sorted(by_entry.items(), key=lambda x: sum(x[1]))
    }

    btc_slice = stream.ic_bid[idx_oos:]
    return {
        "label": label,
        "source": source,
        "day": task.get("day", "2026-12-15"),
        "span": span_str,
        "real_engines": bool(ec is not None),
        "btc_range_usd": [round(float(np.min(btc_slice)), 1), round(float(np.max(btc_slice)), 1)],
        "btc_move_usd": round(float(btc_slice[-1] - btc_slice[0]), 1),
        "n_1s_oos": int(stream.n - idx_oos),
        "pnl": round(brk.realized, 3),
        "max_dd": round(brk.max_dd, 3),
        "risk_adj_pnl": round(brk.realized / max(0.50, brk.max_dd), 3),
        "trades": int(brk.trades),
        "closed_n": int(len(brk.closed_pnls)),
        "win_rate": round(wr * 100.0, 1),
        "avg_win": round(avg_w, 3),
        "avg_loss": round(avg_l, 3),
        "rr_ratio": round(rr, 2),
        "worst_trade": round(worst, 3),
        "hard_cuts": int(hard_cuts),
        "pb_switches": int(last_pb_sw),
        "avg_hold_win_s": round(float(np.mean(hold_wins)), 1) if hold_wins else 0.0,
        "avg_hold_loss_s": round(float(np.mean(hold_losses)), 1) if hold_losses else 0.0,
        "playbook_counts": dict(pb_counts.most_common()),
        "entry_breakdown": entry_summary,
        "exit_breakdown": exit_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("dev", "holdout"), default="dev")
    parser.add_argument("--hours", type=float, default=6.0)
    parser.add_argument("--step", type=int, default=2)
    parser.add_argument("--rollouts", type=int, default=48)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--model", type=str, default=DEFAULT_COMMANDER_PKL)
    parser.add_argument("--out", type=str, default=DEFAULT_REPORT_OUT)
    args = parser.parse_args()

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    if args.suite == "holdout":
        tasks: List[Dict[str, Any]] = [
            {"label": lbl, "source": "binance", "day": day, "hours": args.hours, "step": args.step, "rollouts": args.rollouts, "model_path": args.model}
            for lbl, day in _pick_holdout_windows()
        ]
    else:
        regime_picks = _pick_regime_windows(manifest)
        tasks = [
            {"label": lbl, "source": "binance", "day": day, "hours": args.hours, "step": args.step, "rollouts": args.rollouts, "model_path": args.model}
            for lbl, day in regime_picks
        ]
        tasks.append({"label": "6_LIVE_DEC15_L2", "source": "live_l2", "day": "2026-12-15", "hours": 5.0, "step": args.step, "rollouts": args.rollouts, "model_path": args.model})

    t0 = time.perf_counter()
    print(f"=== BTCUSD Multi-Regime Blind OOS Arena [suite={args.suite}] ({len(tasks)} windows, step={args.step}s, rollouts={args.rollouts}) ===", flush=True)

    results: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, min(3, int(args.workers)))) as ex:
        futs = [ex.submit(_evaluate_window_task, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())

    results.sort(key=lambda x: x["label"])

    print("\n--- REGIME-BY-REGIME RESULTS ---")
    agg_exits: Dict[str, List[float]] = defaultdict(list)
    all_wins, all_losses = [], []
    for r in results:
        print(
            f"  {r['label']:16s} ({r['span']:24s}) | Move=${r['btc_move_usd']:+6.0f} | "
            f"PnL=${r['pnl']:+6.2f} | DD=${r['max_dd']:5.2f} | W%={r['win_rate']:4.1f}% | "
            f"AvgW=${r['avg_win']:+.2f} AvgL=${r['avg_loss']:+.2f} RR={r['rr_ratio']:.2f} | "
            f"Worst=${r['worst_trade']:+.2f} | Tr={r['trades']:3d} | Hold W/L={r['avg_hold_win_s']:.0f}s/{r['avg_hold_loss_s']:.0f}s"
        )
        for k_ex, v_ex in r["exit_breakdown"].items():
            agg_exits[k_ex].append(v_ex["sum_pnl"])

    tot_pnl = round(sum(r["pnl"] for r in results), 3)
    worst_dd = round(max(r["max_dd"] for r in results), 3)
    mean_rr = round(float(np.mean([r["rr_ratio"] for r in results])), 2)
    mean_wr = round(float(np.mean([r["win_rate"] for r in results])), 1)
    pos_windows = sum(1 for r in results if r["pnl"] > 0.0)

    print("\n--- AGGREGATE EXIT ATTRIBUTION (Sum across all windows) ---")
    exit_totals: Dict[str, Dict[str, Any]] = {}
    all_tags = sorted({k for r in results for k in r["exit_breakdown"].keys()})
    for tag in all_tags:
        n_t = sum(r["exit_breakdown"].get(tag, {}).get("n", 0) for r in results)
        s_t = sum(r["exit_breakdown"].get(tag, {}).get("sum_pnl", 0.0) for r in results)
        exit_totals[tag] = {"n": n_t, "sum_pnl": round(s_t, 2), "avg_pnl": round(s_t / max(1, n_t), 3)}
    for tag, st in sorted(exit_totals.items(), key=lambda x: x[1]["sum_pnl"]):
        print(f"  {tag:24s}: n={st['n']:4d} | Sum=${st['sum_pnl']:+7.2f} | Avg=${st['avg_pnl']:+.3f}")

    summary = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_pnl": tot_pnl,
        "positive_windows": f"{pos_windows}/{len(results)}",
        "worst_window_dd": worst_dd,
        "mean_win_rate": mean_wr,
        "mean_rr_ratio": mean_rr,
        "exit_totals": exit_totals,
        "windows": results,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"\nSUMMARY: PosWindows={pos_windows}/{len(results)} | TotalPnL=${tot_pnl:+.2f} | "
        f"WorstDD=${worst_dd:.2f} | MeanWR={mean_wr:.1f}% | MeanRR={mean_rr:.2f} | Report={args.out} ({summary['elapsed_sec']}s)"
    )


if __name__ == "__main__":
    main()
