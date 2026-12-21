#!/usr/bin/env python3
"""
btc_eval_tonight_battlefield_oos.py
===================================
Szigorúan érintetlen (OOS) harctéri replay vizsga a ma esti élő csatára:
  2026-12-14 21:50:00 CET -> JSONL vége (-$445 zuhanás + +$279 V-forduló)

Fej-fej melletti összehasonlítás (valós IC Markets bid/ask + 0.55s latencia + SL):
  - M1: Pre-Upgrade Szimulált Bázis (régi szűk bázis-kapu, nincs HARD_COUNTER_CUT)
  - M2: Tiszta 62-dim Dual-Head Fa + Új L2/L4 Aszimmetrikus R:R (nn_ob OFF)
  - M3: Teljes Fúzió: Fa + Pure-TCN Neural OB Engine + Új L2/L4 (nn_ob ON)
"""
import datetime
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_fa_lgbm_mcts_chain.btc_l2_commander_fa_lgbm_mcts import (
    DEFAULT_COMMANDER_PKL,
    DEFAULT_PLAYBOOK_TXT,
)
from btc_fa_lgbm_mcts_chain.btc_l5_orchestrator_fa_lgbm_mcts import BtcFaLgbmMctsChain
from btc_fa_lgbm_mcts_chain.btc_neural_ob_seq_net import DEFAULT_OB_MODEL_PT
from btc_fa_lgbm_mcts_chain.btc_train_exam_50_50_fa_lgbm_mcts import (
    USD_PER_PT_001,
    _ArenaCfg,
    _BtcArena5050Broker,
)
from btc_fa_lgbm_mcts_chain.btc_train_phase3_sigint_fa_lgbm_mcts import (
    SIGINT_JSONL,
    CausalSigintStream,
    _compute_tiered_floor,
    load_sigint_rows,
)

REPORT_OUT = "/data/LGBM_copilot/state/btc_tonight_oos_battlefield_report.json"


class _MetricsBroker(_BtcArena5050Broker):
    """Kibővített IC Markets szimulátor egyedi zárt pozíció PnL-naplózással (R:R & WinRate)."""

    def __init__(self):
        super().__init__()
        self.closed_pnls: List[float] = []

    def step_market(self, bid: float, ask: float, now_ts: float):
        prev_len = len(self.positions)
        prev_realized = self.realized
        # Megkeressük mely pozíciók esnek ki SL-en
        rem_q = []
        for exec_t, cmd, is_bot in self.queue:
            if exec_t <= now_ts + 1e-9:
                self._exec_tracked(cmd, bid, ask, now_ts, is_bot)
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
                self.positions.append({"ticket": tk, "type": side, "price": px, "lot": o["lot"], "pnl_usd": 0.0, "open_ts": now_ts})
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

    def _exec_tracked(self, cmd: str, bid: float, ask: float, now_ts: float, is_bot: bool):
        p = cmd.split("|")
        op = p[0].upper()
        if op == "CLOSE_POS" and len(p) >= 2:
            tk = int(p[1])
            for pos in self.positions:
                if pos["ticket"] == tk:
                    lot_m = pos["lot"] / 0.01
                    pnl = ((bid - pos["price"]) if pos["type"] == "BUY" else (pos["price"] - ask)) * USD_PER_PT_001 * lot_m
                    self.closed_pnls.append(round(float(pnl), 4))
                    break
        super()._exec(cmd, bid, ask, now_ts, is_bot)

    def close_all(self):
        for pos in self.positions:
            self.closed_pnls.append(round(float(pos.get("pnl_usd", 0.0) or 0.0), 4))
        super().close_all()


def _run_mode(
    stream: CausalSigintStream,
    idx_seed_start: int,
    idx_oos_start: int,
    mode_name: str,
    use_nn_ob: bool,
    simulate_prefix: bool = False,
) -> Dict[str, Any]:
    chain = BtcFaLgbmMctsChain(
        symbol="BTCUSD",
        model_path=DEFAULT_COMMANDER_PKL,
        playbook_txt_path=DEFAULT_PLAYBOOK_TXT,
    )
    chain.nn_ob_use_in_decisions = bool(use_nn_ob)
    # Tiszta ok-okozati NN bemelegítés kizárólag az OOS határ ELŐTTI tickekkel!
    chain.nn_ob_engine.buffer.reset()
    for k_seed in range(max(0, idx_oos_start - 400), idx_oos_start):
        _, sig_seed = stream.build_causal_inputs(k_seed)
        chain.nn_ob_engine.update_and_predict(
            sig_seed,
            float(stream.ts[k_seed]),
            ic_bid=float(stream.ic_bid[k_seed]),
            ic_ask=float(stream.ic_ask[k_seed]),
            fut_mid=float(stream.fut_mid[k_seed]),
        )

    cfg = _ArenaCfg(wingman_mode=False, btc_wingman_autonomous=True, max_pos=10)
    brk = _MetricsBroker()
    peak_float = 0.0
    trail_active = False
    trail_start_realized = 0.0
    below_since = 0.0

    l2_lats: List[float] = []
    nn_lats: List[float] = []
    hard_cuts = 0
    blitz_ticks = 0

    for k in range(idx_oos_start, stream.n - 1, 2):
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
        if simulate_prefix:
            # Régi M1 szűk bázis-szabály szimulálása (< $15 báziseltérés nélkül nem ad jelet)
            sig_mod = dict(sig_k)
            if not sig_mod.get("basis_stable", False):
                sig_mod["fut_ret_60s"] = 0.0
                sig_mod["fut_ret_300s"] = 0.0
            sig_use = sig_mod
        else:
            sig_use = sig_k

        res = chain.step(
            **inp,
            lot_unit=0.01,
            live_positions=brk.positions,
            live_pendings=brk.pendings,
            bot_opened_tickets=brk.bot_tickets,
            copilot_pending_tickets=brk.cp_pend_tickets,
            peak_pl=peak_float,
            cfg=cfg,
            n_rollouts=64,
            force_fallback=False,
            sigint=sig_use,
        )
        l2_lats.append(float(res["cmd_out"]["latency_ms"]))
        nn_tel = res["telemetry"].get("nn_ob") or {}
        if nn_tel.get("nn_fresh") and float(nn_tel.get("latency_ms", 0.0) or 0.0) > 0.0:
            nn_lats.append(float(nn_tel["latency_ms"]))
        if int(res["cmd_out"].get("blitz_trend_dir", 0) or 0) != 0:
            blitz_ticks += 1

        cmds = list(res["commands"])
        active_u = list(res["telemetry"].get("l4_units", {}).get("active", []))
        if simulate_prefix:
            # Régi M1-ben nem volt HARD_COUNTER_CUT
            if "HARD_COUNTER_CUT" in active_u:
                cmds = [c for c in cmds if not c.startswith("CLOSE_POS|")]
        else:
            if "HARD_COUNTER_CUT" in active_u:
                hard_cuts += sum(1 for c in cmds if c.startswith("CLOSE_POS|"))

        for c in cmds:
            brk.enqueue(c, now_t, latency_sec=0.55, is_bot=True)

        if brk.positions:
            blitz_on = int(res["cmd_out"].get("blitz_trend_dir", 0) or 0) != 0
            if not trail_active and (not blitz_on) and float_pl >= 0.90 and float_pl < 3.00:
                brk.close_all()
                peak_float = 0.0
                trail_active = False
                below_since = 0.0
            elif not trail_active and (float_pl >= 3.00 or (blitz_on and float_pl >= 0.90)):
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
                            brk.close_all()
                            peak_float = 0.0
                            trail_active = False
                            below_since = 0.0
                    else:
                        brk.close_all()
                        peak_float = 0.0
                        trail_active = False
                        below_since = 0.0

    brk.step_market(float(stream.ic_bid[-1]), float(stream.ic_ask[-1]), float(stream.ts[-1]))
    brk.close_all()

    wins = [x for x in brk.closed_pnls if x >= 0.0]
    losses = [x for x in brk.closed_pnls if x < 0.0]
    avg_w = float(np.mean(wins)) if wins else 0.0
    avg_l = float(np.mean(losses)) if losses else 0.0
    rr = abs(avg_w / avg_l) if avg_l < -1e-9 else (avg_w * 10.0 if avg_w > 0 else 0.0)
    worst = float(min(brk.closed_pnls)) if brk.closed_pnls else 0.0
    wr = (len(wins) / len(brk.closed_pnls)) if brk.closed_pnls else 0.0

    return {
        "mode": mode_name,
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
        "blitz_ticks": int(blitz_ticks),
        "mean_l2_ms": round(float(np.mean(l2_lats)), 3) if l2_lats else 0.0,
        "mean_nn_ms": round(float(np.mean(nn_lats)), 3) if nn_lats else 0.0,
    }


def main() -> None:
    print("=== EXAM_LIVE_TONIGHT_DEC14 (21:50:00 -> vege, szigoruan OOS!) ===")
    rows_all = load_sigint_rows(SIGINT_JSONL)
    stream = CausalSigintStream(rows_all)
    tz = datetime.timezone(datetime.timedelta(hours=1))
    t_oos_start = float(datetime.datetime(2026, 12, 14, 21, 50, 0, tzinfo=tz).timestamp())
    idx_oos = int(np.searchsorted(stream.ts, t_oos_start, side="left"))
    t0_s = datetime.datetime.fromtimestamp(float(stream.ts[idx_oos]), tz=tz).strftime("%H:%M:%S")
    t1_s = datetime.datetime.fromtimestamp(float(stream.ts[-1]), tz=tz).strftime("%H:%M:%S")
    print(f"OOS ablak: {t0_s} -> {t1_s} ({stream.n - idx_oos} raw tick | min_bid={float(np.min(stream.ic_bid[idx_oos:])):.1f}, max_bid={float(np.max(stream.ic_bid[idx_oos:])):.1f})")

    m1 = _run_mode(stream, max(0, idx_oos - 500), idx_oos, "M1. Pre-Fix Bázis (62d, nincs HardCut/LeadLag)", use_nn_ob=False, simulate_prefix=True)
    m2 = _run_mode(stream, max(0, idx_oos - 500), idx_oos, "M2. Fa Dual-Head + Új L2/L4 (nn_ob OFF)", use_nn_ob=False, simulate_prefix=False)
    m3 = _run_mode(stream, max(0, idx_oos - 500), idx_oos, "M3. Fúzió: Fa + Pure-TCN Neural OB (nn_ob ON)", use_nn_ob=True, simulate_prefix=False)

    for r in (m1, m2, m3):
        print(
            f"  {r['mode']:50s} | PnL=${r['pnl']:+6.2f} | DD=${r['max_dd']:5.2f} | RAdj={r['risk_adj_pnl']:+5.2f} | "
            f"W%={r['win_rate']:4.1f}% | AvgW=${r['avg_win']:+.2f} AvgL=${r['avg_loss']:+.2f} (R:R={r['rr_ratio']:.2f}) | "
            f"Worst=${r['worst_trade']:+.2f} | Tr={r['trades']:3d} | Cuts={r['hard_cuts']:2d} | Blitz={r['blitz_ticks']:3d} | L2={r['mean_l2_ms']:.2f}ms NN={r['mean_nn_ms']:.2f}ms"
        )

    nn_beats_m2 = (m3["pnl"] > m2["pnl"]) or (m3["risk_adj_pnl"] > m2["risk_adj_pnl"] and m3["pnl"] >= m2["pnl"] - 0.15)
    verdict = "ENABLE_NN_OB_FUSION" if nn_beats_m2 else "SHADOW_ONLY_NN_OB"
    print(f"\n⚖️ TUDOMÁNYOS KAPU DÖNTÉS: {verdict} (M3 PnL=${m3['pnl']:+.2f}/RAdj={m3['risk_adj_pnl']:+.2f} vs M2 PnL=${m2['pnl']:+.2f}/RAdj={m2['risk_adj_pnl']:+.2f})")

    out = {
        "window": f"{t0_s} -> {t1_s}",
        "ticks": int(stream.n - idx_oos),
        "m1_prefix": m1,
        "m2_tree_upgraded": m2,
        "m3_fusion_nn": m3,
        "verdict": verdict,
        "nn_ob_use_in_decisions": bool(nn_beats_m2),
    }
    os.makedirs(os.path.dirname(REPORT_OUT), exist_ok=True)
    with open(REPORT_OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Jelentés mentve: {REPORT_OUT}")


if __name__ == "__main__":
    main()
