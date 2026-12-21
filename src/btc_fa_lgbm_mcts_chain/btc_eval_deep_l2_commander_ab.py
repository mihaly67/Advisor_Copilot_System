#!/usr/bin/env python3
"""
btc_eval_deep_l2_commander_ab.py
==================================
End-to-End Blind OOS (untouched 05:16–07:31) Commander + Unit + Broker A/B Gate:
  - A : Baseline Pre-Deep-L2 (nn_ob_use_in_decisions=False, Deep-L2 fields zeroed)
  - B1: Deep-L2 Raw Anti-Trap Veto Only (nn_ob_use_in_decisions=False, Deep-L2 fields ON)
  - B2: Full Deep-L2 Fusion (nn_ob_use_in_decisions=True with 30-dim TCN + Deep-L2 fields ON)

Honest IC Markets bid/ask + 0.55s latency + tiered trailing simulation via _MetricsBroker.
Saves structured report to /data/LGBM_copilot/state/btc_deep_l2_commander_ab_report.json.
"""
import datetime
import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_fa_lgbm_mcts_chain.btc_eval_tonight_battlefield_oos import _MetricsBroker
from btc_fa_lgbm_mcts_chain.btc_l2_commander_fa_lgbm_mcts import DEFAULT_COMMANDER_PKL, DEFAULT_PLAYBOOK_TXT
from btc_fa_lgbm_mcts_chain.btc_l5_orchestrator_fa_lgbm_mcts import BtcFaLgbmMctsChain
from btc_fa_lgbm_mcts_chain.btc_neural_ob_seq_net import (
    DEFAULT_OB_MODEL_PT,
    DEFAULT_SIGINT_JSONL,
    DEFAULT_VPS_DEEP_JSONL,
)
from btc_fa_lgbm_mcts_chain.btc_train_exam_50_50_fa_lgbm_mcts import _ArenaCfg
from btc_fa_lgbm_mcts_chain.btc_train_phase3_sigint_fa_lgbm_mcts import (
    CausalSigintStream,
    _compute_tiered_floor,
)

REPORT_OUT = "/data/LGBM_copilot/state/btc_deep_l2_commander_ab_report.json"

DEEP_L2_KEYS = (
    "obi_0_25",
    "obi_25_150",
    "obi_150_500",
    "obi_500_1200",
    "deep_book_skew",
    "deep_wall_skew",
    "deep_bid_btc_500",
    "deep_ask_btc_500",
    "whale_bid_usd",
    "whale_ask_usd",
    "whale_bid_dist_usd",
    "whale_ask_dist_usd",
    "absorption_score",
    "spoof_pull_score",
    "max_depth_usd",
)

NN_AUX_KEYS = (
    "ts",
    "futures_mid",
    "ic_mid",
    "ic_bid",
    "ic_ask",
    "ic_spread",
    "cvd_5s_btc",
    "cvd_60s_btc",
)


def load_merged_1s_stream_rows() -> List[Dict[str, Any]]:
    by_sec: Dict[int, Dict[str, Any]] = {}
    for p in (DEFAULT_VPS_DEEP_JSONL, DEFAULT_SIGINT_JSONL):
        if not os.path.exists(p):
            continue
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                s = ln.strip()
                if not s:
                    continue
                try:
                    d = json.loads(s)
                except Exception:
                    continue
                if not d or float(d.get("max_depth_usd", 0.0) or 0.0) <= 0.0:
                    continue
                ts = float(d.get("ts", 0.0) or 0.0)
                if ts <= 0.0 or float(d.get("futures_mid", 0.0) or 0.0) <= 100.0 or float(d.get("ic_mid", 0.0) or 0.0) <= 100.0:
                    continue
                by_sec[int(ts)] = d
    return [by_sec[k] for k in sorted(by_sec)]


def _attach_raw_fields(sig_k: Dict[str, Any], raw: Dict[str, Any], include_deep_l2: bool) -> Dict[str, Any]:
    out = dict(sig_k)
    for k in NN_AUX_KEYS:
        if k in raw:
            out[k] = raw[k]
    for k in DEEP_L2_KEYS:
        out[k] = float(raw.get(k, 0.0) or 0.0) if include_deep_l2 else 0.0
    return out


def _run_ab_mode(
    stream: CausalSigintStream,
    idx_oos_start: int,
    mode_name: str,
    use_nn_ob: bool,
    include_deep_l2: bool,
) -> Dict[str, Any]:
    chain = BtcFaLgbmMctsChain(
        symbol="BTCUSD",
        model_path=DEFAULT_COMMANDER_PKL,
        playbook_txt_path=DEFAULT_PLAYBOOK_TXT,
    )
    chain.nn_ob_use_in_decisions = bool(use_nn_ob)
    chain.nn_ob_engine.buffer.reset()

    for k_seed in range(max(0, idx_oos_start - 400), idx_oos_start):
        _, sig_seed = stream.build_causal_inputs(k_seed)
        sig_seed = _attach_raw_fields(sig_seed, stream.rows[k_seed], include_deep_l2=include_deep_l2)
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
        sig_use = _attach_raw_fields(sig_k, stream.rows[k], include_deep_l2=include_deep_l2)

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
    t0 = time.perf_counter()
    rows = load_merged_1s_stream_rows()
    stream = CausalSigintStream(rows)
    span_s = float(stream.ts[-1] - stream.ts[0])
    t_tr_end = float(stream.ts[0] + 0.55 * span_s)
    t_va_end = float(t_tr_end + 300.0 + 0.15 * span_s)
    t_oos_start = float(t_va_end + 300.0)
    idx_oos = int(np.searchsorted(stream.ts, t_oos_start, side="left"))

    tz = datetime.timezone(datetime.timedelta(hours=1))
    t0_s = datetime.datetime.fromtimestamp(float(stream.ts[idx_oos]), tz=tz).strftime("%H:%M:%S")
    t1_s = datetime.datetime.fromtimestamp(float(stream.ts[-1]), tz=tz).strftime("%H:%M:%S")
    print(f"=== Deep-L2 End-to-End Blind OOS A/B Gate ({t0_s} -> {t1_s} CET, n_1s={stream.n - idx_oos}) ===")
    print(f"    Model: {DEFAULT_OB_MODEL_PT} | BTC range: ${float(np.min(stream.ic_bid[idx_oos:])):.1f}..${float(np.max(stream.ic_bid[idx_oos:])):.1f}")

    res_a = _run_ab_mode(stream, idx_oos, "A. Baseline Pre-Deep-L2 (nn_ob OFF, Deep-L2 0)", use_nn_ob=False, include_deep_l2=False)
    res_b1 = _run_ab_mode(stream, idx_oos, "B1. Deep-L2 Veto Only (nn_ob OFF, Deep-L2 ON)", use_nn_ob=False, include_deep_l2=True)
    res_b2 = _run_ab_mode(stream, idx_oos, "B2. Full Deep-L2 (30d TCN ON + Deep-L2 ON)", use_nn_ob=True, include_deep_l2=True)

    for r in (res_a, res_b1, res_b2):
        print(
            f"  {r['mode']:50s} | PnL=${r['pnl']:+6.2f} | DD=${r['max_dd']:5.2f} | RAdj={r['risk_adj_pnl']:+5.2f} | "
            f"W%={r['win_rate']:4.1f}% | AvgW=${r['avg_win']:+.2f} AvgL=${r['avg_loss']:+.2f} (R:R={r['rr_ratio']:.2f}) | "
            f"Worst=${r['worst_trade']:+.2f} | Tr={r['trades']:3d} | Cuts={r['hard_cuts']:2d} | L2={r['mean_l2_ms']:.2f}ms NN={r['mean_nn_ms']:.2f}ms"
        )

    promote_nn_ob = bool(
        res_b2["pnl"] > max(res_a["pnl"], res_b1["pnl"])
        and (res_b2["max_dd"] <= res_a["max_dd"] + 1e-9 or res_b2["rr_ratio"] >= res_a["rr_ratio"])
    )
    report = {
        "window_cet": f"{t0_s} -> {t1_s}",
        "n_1s_oos": int(stream.n - idx_oos),
        "A_baseline": res_a,
        "B1_deep_l2_veto_only": res_b1,
        "B2_full_deep_l2_nn_on": res_b2,
        "promote_nn_ob_use_in_decisions": promote_nn_ob,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    os.makedirs(os.path.dirname(REPORT_OUT), exist_ok=True)
    with open(REPORT_OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Promotion decision -> nn_ob_use_in_decisions={promote_nn_ob} | Elapsed={report['elapsed_sec']}s")


if __name__ == "__main__":
    main()
