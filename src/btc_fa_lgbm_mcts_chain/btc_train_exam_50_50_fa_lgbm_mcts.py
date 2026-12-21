#!/usr/bin/env python3
"""
btc_train_exam_50_50_fa_lgbm_mcts.py
====================================
BTCUSD 50% MÚLTBELI RAW CSV + 50% VALÓDI ÉLŐ MERKAVA CSV
KIKÉPZÉS ÉS KETTŐS VAK OOS TICK-ARÉNA VIZSGA.

Szerep a parancsnoki láncban:
  [btc_50_50_corpus_fa_lgbm_mcts.npz] ──▶ [50/50 Fa-LGBM Kiképzés + Horgony]
                                               ├──▶ EXAM_RAW  (Nov 2–12 Nyers Tick, VAK)
                                               └──▶ EXAM_LIVE (Dec 11–13 Élő Merkava, VAK)

Szivárgásmentességi garanciák:
  - Betöltéskor asserteli az audit_json['passed'] == True és future_corruption_max_abs_diff == 0.0 feltételeket.
  - Belső validáció szigorúan epizód-szinten történik (10+10 tanító vs 2+2 validációs epizód — nulla közös epizód!).
  - A Szárnysegéd vizsgában a pilóta nyitott pozícióit NEM csapja le korán a $0.90-es bot kosár-TP (pilóta-védett fizika).
"""
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_fa_lgbm_mcts_chain.btc_l1_recon_intel_fa_lgbm_mcts import (
    BTC_INTEL_FEATURES,
    BTC_MH_FEATURES,
    build_btc_recon_intel,
)
from btc_fa_lgbm_mcts_chain.btc_l2_commander_fa_lgbm_mcts import (
    DEFAULT_ANCHOR_NPZ,
    DEFAULT_COMMANDER_PKL,
    DEFAULT_PLAYBOOK_TXT,
    DOCTRINE_PLAYBOOKS,
    BtcFaLgbmCommander,
    build_btc_doctrine_mask,
)
from btc_fa_lgbm_mcts_chain.btc_l5_orchestrator_fa_lgbm_mcts import BtcFaLgbmMctsChain

CORPUS_IN_NPZ = "/data/LGBM_copilot/data/btc_50_50_corpus_fa_lgbm_mcts.npz"
REPORT_OUT_JSON = "/data/LGBM_copilot/state/btc_fa_lgbm_mcts_50_50_exam_report.json"

USD_PER_PT_001 = 0.01


def _unpack_episodes(d: Any, prefix: str) -> List[Dict[str, Any]]:
    n = int(d[f"{prefix}_n"])
    eps: List[Dict[str, Any]] = []
    for i in range(n):
        meta = json.loads(str(d[f"{prefix}_{i}_meta"][0]))
        ep: Dict[str, Any] = {
            "id": i,
            "regime": meta.get("regime", "MIXED"),
            "source": meta.get("source", prefix),
            "range": float(meta.get("range", 0.0)),
        }
        for key in (
            "t", "bid", "ask", "flow_delta", "flow_mfi", "df_curve", "macd_hist",
            "ping_ms", "pos_count", "lot_dir", "total_lots", "floating_pl", "engine_mat",
        ):
            ep[key] = d[f"{prefix}_{i}_{key}"]
        eps.append(ep)
    return eps


def _causal_inputs_from_corpus(ep: Dict[str, Any], k: int, spread_add: float = 0.0) -> Dict[str, Any]:
    """Összerakja az L1 bemeneteket kizárólag k-ig bezárólagos adatokból + kauzális engine_mat[k]-ból."""
    t = ep["t"]
    b = ep["bid"]
    a = ep["ask"] + float(spread_add)
    em = ep["engine_mat"][k]

    k_15 = max(0, k - 15)
    k_60 = max(0, k - 60)
    k_5 = max(0, k - 5)
    r_15s = float(b[k] - b[k_15])
    r_1m = float(b[k] - b[k_60])
    dt_v = max(1.0, float(t[k] - t[k_5]))
    cur_v = float(b[k] - b[k_5]) / dt_v
    b_win = b[max(0, k - 30) : k + 1]
    sigma = float(np.std(np.diff(b_win))) if len(b_win) >= 6 else max(4.0, 0.15 * float(em[13]))

    # engine_mat oszlopok:
    # 0:box_lo, 1:box_hi, 2:smc_bias, 3:polars_dir, 4:polars_conf,
    # 5:chart_dir, 6:chart_prob, 7:zone_imb, 8:sweep_dir, 9:mtf_signed,
    # 10:tcn_p_long, 11:tcn_p_short, 12:tcn_p_noise, 13:atr_m1,
    # 14:hmm_anom, 15:hmm_entropy, 16:hmm_kl, 17:hmm_surprise, 18:hmm_dq_speed, 19:hmm_ret1
    atr_m1 = max(15.0, float(em[13]))
    smc_bias = "BULLISH" if em[2] > 0.5 else ("BEARISH" if em[2] < -0.5 else "NEUTRAL")
    pol_sig = "BUY" if em[3] > 0.5 else ("SELL" if em[3] < -0.5 else "WAIT")
    st_dir = "LONG" if em[5] > 0.5 else ("SHORT" if em[5] < -0.5 else "WAIT")
    mtf_b = "BULLISH" if em[9] > 0.12 else ("BEARISH" if em[9] < -0.12 else "NEUTRAL")
    t_pl, t_ps, t_pn = float(em[10]), float(em[11]), float(em[12])
    t_cons = "BUY" if (t_pl - t_ps) >= 0.06 else ("SELL" if (t_ps - t_pl) >= 0.06 else "HOLD")

    return {
        "bid": float(b[k]),
        "ask": float(a[k]),
        "atr_m1": atr_m1,
        "sigma": sigma,
        "cur_v": cur_v,
        "r_15s": r_15s,
        "r_1m": r_1m,
        "ema_rtt_sec": max(0.10, float(ep["ping_ms"][k]) / 1000.0),
        "smc_ctx": {
            "box_low": float(em[0]),
            "box_high": float(em[1]),
            "atr": atr_m1,
            "zone_imb": float(em[7]),
            "sweep_dir": float(em[8]),
        },
        "smc_bias": smc_bias,
        "polars_pred": {"signal": pol_sig, "confidence": float(em[4])},
        "state_pred": {"direction": st_dir, "probability": float(em[6])},
        "tra_tcn": {
            "p_long": t_pl,
            "p_short": t_ps,
            "p_noise": t_pn,
            "consensus": t_cons,
            "ts": float(t[k]),
        },
        "mtf_drift": {"bias": mtf_b, "strength": float(abs(em[9]))},
        "live_indicators": {
            "ind_delta": float(ep["flow_delta"][k]),
            "ind_pulse": float(ep["df_curve"][k]),
            "ind_macd": float(ep["macd_hist"][k]),
            "ind_mfi": float(ep["flow_mfi"][k]),
        },
        "live_hmm": {
            "score": float(em[14]),
            "entropy": float(em[15]),
            "kl": float(em[16]),
            "surprise": float(em[17]),
            "dq_speed": float(em[18]),
            "ret1": float(em[19]),
            "ts": float(t[k]),
        },
        "multi_horizon": (
            {name: float(em[20 + i]) for i, name in enumerate(BTC_MH_FEATURES)}
            if len(em) >= 20 + len(BTC_MH_FEATURES)
            else None
        ),
        "now_ts": float(t[k]),
    }


def _sample_episode_rows(
    ep: Dict[str, Any],
    rng: np.random.Generator,
    stride: int = 8,
    spread_stress_max: float = 4.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Egy epizódból kauzális állapotokat és 60s kontrafaktuális Playbook-címkéket gyárt."""
    b = ep["bid"]
    a = ep["ask"]
    n = len(b)
    horizon = 60
    X_l, y_pb_l, y_par_l, w_l = [], [], [], []

    for k in range(70, n - horizon - 2, stride):
        sp_add = float(rng.uniform(0.0, spread_stress_max))
        inp = _causal_inputs_from_corpus(ep, k, spread_add=sp_add)
        atr = inp["atr_m1"]
        spr = inp["ask"] - inp["bid"]
        b_fut = b[k + 1 : k + horizon + 1]
        a_fut = a[k + 1 : k + horizon + 1] + sp_add

        # Valódi élő Merkava pozíció használata ha volt pilóta az adott ticken, különben változatos forgatókönyv
        rec_pos_cnt = int(ep["pos_count"][k])
        rec_dir = int(ep["lot_dir"][k])
        positions: List[dict] = []
        bot_tix = set()
        peak_pl = 0.0
        wingman_flag = False
        tk_id = 1

        if rec_pos_cnt > 0 and rec_dir != 0 and rng.random() < 0.70:
            # Valódi élő kereskedésből vett pilóta helyzet!
            wingman_flag = True
            n_p = min(4, rec_pos_cnt)
            tot_l = max(0.01 * n_p, float(ep["total_lots"][k]))
            lot_each = round(max(0.01, tot_l / n_p), 2)
            pnl_each = float(ep["floating_pl"][k]) / n_p
            for _ in range(n_p):
                positions.append({
                    "ticket": tk_id,
                    "type": "BUY" if rec_dir == 1 else "SELL",
                    "price": inp["bid"] - (pnl_each / lot_each) if rec_dir == 1 else inp["ask"] + (pnl_each / lot_each),
                    "lot": lot_each,
                    "pnl_usd": pnl_each,
                    "open_ts": inp["now_ts"] - float(rng.uniform(20, 200)),
                })
                tk_id += 1
            peak_pl = max(0.0, float(ep["floating_pl"][k]) + float(rng.uniform(0.0, 0.7)))
        else:
            scen = float(rng.random())
            if scen < 0.42:
                pass  # Önálló Parancsnok üres mezőn
            elif scen < 0.72:
                wingman_flag = True
                p_dir = 1 if rng.random() < 0.5 else -1
                n_p = int(rng.integers(1, 4))
                for _ in range(n_p):
                    off = float(rng.uniform(-1.5, 1.4)) * atr
                    epx = inp["bid"] - off if p_dir == 1 else inp["ask"] + off
                    pnl_u = ((inp["bid"] - epx) if p_dir == 1 else (epx - inp["ask"])) * 0.01
                    positions.append({
                        "ticket": tk_id,
                        "type": "BUY" if p_dir == 1 else "SELL",
                        "price": epx, "lot": 0.01, "pnl_usd": pnl_u,
                        "open_ts": inp["now_ts"] - float(rng.uniform(15, 220)),
                    })
                    tk_id += 1
                peak_pl = max(0.0, sum(x["pnl_usd"] for x in positions) + float(rng.uniform(0.0, 0.8)))
            else:
                b_dir = 1 if rng.random() < 0.5 else -1
                n_b = int(rng.integers(1, 4))
                for _ in range(n_b):
                    off = float(rng.uniform(-1.5, 1.5)) * atr
                    epx = inp["bid"] - off if b_dir == 1 else inp["ask"] + off
                    pnl_u = ((inp["bid"] - epx) if b_dir == 1 else (epx - inp["ask"])) * 0.01
                    positions.append({
                        "ticket": tk_id,
                        "type": "BUY" if b_dir == 1 else "SELL",
                        "price": epx, "lot": 0.01, "pnl_usd": pnl_u,
                        "open_ts": inp["now_ts"] - float(rng.uniform(20, 220)),
                    })
                    bot_tix.add(tk_id)
                    tk_id += 1
                peak_pl = max(0.0, sum(x["pnl_usd"] for x in positions) + float(rng.uniform(0.0, 0.9)))

        intel = build_btc_recon_intel(
            **inp,
            lot_unit=0.01,
            live_positions=positions,
            live_pendings=[],
            bot_opened_tickets=bot_tix,
            copilot_pending_tickets=set(),
            peak_pl=peak_pl,
            wingman_mode=wingman_flag,
            autonomous_allowed=True,
        )

        ref_dir = intel.pilot_dir if (intel.wingman_mode and intel.pilot_dir != 0) else intel.signal_dir
        if ref_dir == 0:
            ref_dir = 1 if (b_fut[-1] - b[k]) >= 0 else -1

        pull_dist = 0.65 * atr
        ctr_dist = 1.15 * atr
        if ref_dir == 1:
            fav_end = (b_fut[-1] - a[k]) * 0.01
            max_fav = (float(np.max(b_fut)) - a[k]) * 0.01
            max_adv = max(0.0, (a[k] - float(np.min(b_fut))) * 0.01)
            lim_px = inp["bid"] - pull_dist
            pull_hit = float(np.min(a_fut)) <= lim_px
            pull_pnl = ((b_fut[-1] - lim_px) * 0.01) if pull_hit else 0.0
            ctr_px = inp["ask"] + ctr_dist
            ctr_hit = float(np.max(b_fut)) >= ctr_px
            ctr_pnl = ((ctr_px - a_fut[-1]) * 0.01) if ctr_hit else 0.0
        else:
            fav_end = (b[k] - a_fut[-1]) * 0.01
            max_fav = (b[k] - float(np.min(a_fut))) * 0.01
            max_adv = max(0.0, (float(np.max(a_fut)) - b[k]) * 0.01)
            lim_px = inp["ask"] + pull_dist
            pull_hit = float(np.max(b_fut)) >= lim_px
            pull_pnl = ((lim_px - a_fut[-1]) * 0.01) if pull_hit else 0.0
            ctr_px = inp["bid"] - ctr_dist
            ctr_hit = float(np.min(a_fut)) <= ctr_px
            ctr_pnl = ((b_fut[-1] - ctr_px) * 0.01) if ctr_hit else 0.0

        cur_net = intel.tot_pl
        fut_curve = cur_net + (intel.buy_lots - intel.sell_lots) * (b_fut - b[k])
        cur_open_fut = float(fut_curve[-1])
        cur_dd_fut = max(0.0, cur_net - float(np.min(fut_curve)))
        n_open = intel.pilot_n + intel.bot_n
        one_atr_usd = max(0.15, 0.01 * atr)

        scores = np.full(6, -1e9, dtype=np.float64)
        # 0: AZINCOURT_HOLD (kivárás zajban / túlárazott spreadben)
        scores[0] = (cur_open_fut - 0.45 * cur_dd_fut) if n_open > 0 else 0.05
        if spr > max(35.0, 0.45 * atr) or (n_open == 0 and intel.alignment_score < 0.25):
            scores[0] += 0.22

        # 1: CRECY_AMBUSH (visszahúzódásos LIMIT lesállás — jobb ár a spread spórolásával)
        if pull_hit:
            scores[1] = cur_open_fut + pull_pnl - 0.35 * cur_dd_fut + 0.06
        else:
            scores[1] = (cur_open_fut - 0.45 * cur_dd_fut) + (0.04 if abs(float(intel.vec34[0])) >= 0.45 else -0.02)

        # 2: CANNAE_FLANK (kétoldali pajzs + ellenoldali csapda)
        if n_open > 0:
            scores[2] = cur_open_fut + 0.70 * ctr_pnl + 0.40 * pull_pnl - 0.32 * cur_dd_fut + (0.06 if intel.pilot_n > 0 else 0.0)
        else:
            scores[2] = 0.55 * ctr_pnl + 0.50 * pull_pnl - 0.06

        # 3: BLITZ_SPEARHEAD (összehangolt piaci ék)
        align_b = 0.14 if intel.alignment_score >= 0.50 else -0.18
        scores[3] = cur_open_fut + 1.12 * fav_end - 0.52 * (cur_dd_fut + max_adv) + align_b

        # 4: PURSUIT_EXPLOIT (nyerő kosár futtatása / aratása)
        if n_open > 0 and (cur_net >= 0.25 * one_atr_usd or peak_pl >= 0.75 * one_atr_usd):
            scores[4] = max(cur_net * 0.88, cur_open_fut * 0.72 + 0.28 * max_fav) + 0.14

        # 5: DUNKIRK_EVACUATE (csak ha a pozíció ténylegesen mély veszteség felé sodródik!)
        if n_open > 0 and cur_net <= -0.60 * one_atr_usd and cur_open_fut < cur_net - 0.35 * one_atr_usd:
            scores[5] = cur_net + 0.35 * (cur_net - cur_open_fut)

        dmask = build_btc_doctrine_mask(intel)
        masked_scores = np.where(dmask > 0, scores, -1e9)
        best_pb = int(np.argmax(masked_scores))
        sorted_sc = np.sort(masked_scores[dmask > 0])
        margin = float(sorted_sc[-1] - sorted_sc[-2]) if len(sorted_sc) >= 2 else 0.12
        weight = float(np.clip(1.0 + 1.8 * margin, 0.8, 3.5))

        tgt_u = 3.0 if best_pb in (3, 4) else (1.5 if best_pb == 1 else (2.0 if best_pb == 2 else 1.0))
        trp_u = 2.0 if best_pb in (2, 5) else (1.0 if best_pb in (1, 3) else 0.0)
        sm_u = 0.0 if best_pb in (0, 5) else (1.5 if best_pb in (1, 3) else 1.0)
        dist_m = 0.85 if best_pb == 3 else (1.35 if best_pb in (2, 5) else 1.10)
        pat_v = 0.72 if best_pb in (3, 4) else (0.35 if best_pb == 5 else 0.55)

        X_l.append(intel.vec34)
        y_pb_l.append(best_pb)
        y_par_l.append([tgt_u, trp_u, sm_u, dist_m, pat_v])
        w_l.append(weight)

    return (
        np.asarray(X_l, dtype=np.float32),
        np.asarray(y_pb_l, dtype=np.int64),
        np.asarray(y_par_l, dtype=np.float32),
        np.asarray(w_l, dtype=np.float32),
    )


def build_balanced_50_50_dataset(
    hist_eps: List[Dict[str, Any]],
    live_eps: List[Dict[str, Any]],
    rng_seed: int = 42,
):
    """Pontos 50% Múltbeli Raw + 50% Valódi Élő Merkava mintaösszeállítás (epizód-szintű splithez)."""
    rng = np.random.default_rng(rng_seed)

    def _collect(eps_list: List[Dict[str, Any]]):
        xs, ys, ps, ws = [], [], [], []
        for ep in eps_list:
            x_e, y_e, p_e, w_e = _sample_episode_rows(ep, rng, stride=8)
            if len(x_e) > 0:
                xs.append(x_e)
                ys.append(y_e)
                ps.append(p_e)
                ws.append(w_e)
        return np.concatenate(xs, 0), np.concatenate(ys, 0), np.concatenate(ps, 0), np.concatenate(ws, 0)

    Xh, yh, ph, wh = _collect(hist_eps)
    Xl, yl, pl, wl = _collect(live_eps)

    # Pontos 50/50 egyensúlyozás a kisebb halmaz méretéhez
    n_half = min(len(Xh), len(Xl))
    ih = rng.choice(len(Xh), size=n_half, replace=False) if len(Xh) > n_half else np.arange(len(Xh))
    il = rng.choice(len(Xl), size=n_half, replace=False) if len(Xl) > n_half else np.arange(len(Xl))

    X = np.concatenate([Xh[ih], Xl[il]], axis=0)
    y_pb = np.concatenate([yh[ih], yl[il]], axis=0)
    y_par = np.concatenate([ph[ih], pl[il]], axis=0)
    w = np.concatenate([wh[ih], wl[il]], axis=0)
    return X, y_pb, y_par, w, n_half


class _ArenaCfg:
    def __init__(self, wingman_mode: bool, btc_wingman_autonomous: bool, max_pos: int = 8):
        self.wingman_mode = wingman_mode
        self.btc_wingman_autonomous = btc_wingman_autonomous
        self.entry_mode = "hybrid"
        self.max_pos = max_pos
        self.speed_mult = 2.0
        self.auto_basket_close = True


class _BtcArena5050Broker:
    """0.70s / valós Ping_MS késleltetésű IC Markets BTCUSD szimulátor pilóta-védett fizikával."""

    def __init__(self):
        self.positions: List[Dict[str, Any]] = []
        self.pendings: List[Dict[str, Any]] = []
        self.bot_tickets: set = set()
        self.cp_pend_tickets: set = set()
        self.queue: List[Tuple[float, str, bool]] = []
        self.next_tk = 1000
        self.realized = 0.0
        self.peak_eq = 0.0
        self.max_dd = 0.0
        self.trades = 0
        self.pos_sl: Dict[int, float] = {}

    def enqueue(self, cmd: str, now_ts: float, latency_sec: float = 0.70, is_bot: bool = True):
        self.queue.append((now_ts + max(0.10, float(latency_sec)), cmd, is_bot))

    def step_market(self, bid: float, ask: float, now_ts: float):
        rem_q = []
        for exec_t, cmd, is_bot in self.queue:
            if exec_t <= now_ts + 1e-9:
                self._exec(cmd, bid, ask, now_ts, is_bot)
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

    def _exec(self, cmd: str, bid: float, ask: float, now_ts: float, is_bot: bool):
        p = cmd.split("|")
        op = p[0].upper()
        if op in ("MARKET_BUY", "MARKET_SELL"):
            if len(self.positions) >= 12:
                return
            lot = float(p[1]) if len(p) >= 2 else 0.01
            side = "BUY" if op == "MARKET_BUY" else "SELL"
            px = ask if side == "BUY" else bid
            tk = self.next_tk
            self.next_tk += 1
            self.positions.append({"ticket": tk, "type": side, "price": px, "lot": lot, "pnl_usd": 0.0, "open_ts": now_ts})
            if is_bot:
                self.bot_tickets.add(tk)
            self.trades += 1
        elif op in ("BUY_LIMIT", "SELL_LIMIT", "BUY_STOP", "SELL_STOP"):
            if len(self.pendings) >= 14:
                return
            px, lot = float(p[1]), (float(p[2]) if len(p) >= 3 else 0.01)
            tk = self.next_tk
            self.next_tk += 1
            self.pendings.append({"ticket": tk, "order_kind": op, "price": px, "lot": lot, "is_bot": is_bot})
            if is_bot:
                self.cp_pend_tickets.add(tk)
        elif op == "MODIFY" and len(p) >= 3:
            tk, npx = int(p[1]), float(p[2])
            for o in self.pendings:
                if o["ticket"] == tk:
                    o["price"] = npx
        elif op == "CANCEL" and len(p) >= 2:
            tk = int(p[1])
            self.pendings = [o for o in self.pendings if o["ticket"] != tk]
        elif op == "CLOSE_POS" and len(p) >= 2:
            tk = int(p[1])
            kept = []
            for pos in self.positions:
                if pos["ticket"] == tk:
                    self.realized += float(pos["pnl_usd"])
                    self.pos_sl.pop(tk, None)
                else:
                    kept.append(pos)
            self.positions = kept
        elif op == "MODIFY_POS_SL" and len(p) >= 3:
            self.pos_sl[int(p[1])] = float(p[2])

    def close_bot_only(self):
        kept = []
        for pos in self.positions:
            if pos["ticket"] in self.bot_tickets:
                self.realized += float(pos["pnl_usd"])
                self.pos_sl.pop(pos["ticket"], None)
            else:
                kept.append(pos)
        self.positions = kept
        self.pendings = [o for o in self.pendings if not o["is_bot"]]

    def close_all(self):
        for pos in self.positions:
            self.realized += float(pos["pnl_usd"])
        self.positions.clear()
        self.pendings.clear()
        self.pos_sl.clear()


def _run_blind_oos_suite(
    episodes: List[Dict[str, Any]],
    chain: BtcFaLgbmMctsChain,
    wingman_mode: bool,
    autonomous_allowed: bool,
    force_fallback: bool,
    simulate_pilot: bool,
    pilot_only: bool = False,
) -> Dict[str, Any]:
    cfg = _ArenaCfg(wingman_mode=wingman_mode, btc_wingman_autonomous=autonomous_allowed)
    ep_results = []
    l2_lats, l3_lats = [], []
    pb_counts = {pb: 0 for pb in DOCTRINE_PLAYBOOKS}

    for ep in episodes:
        brk = _BtcArena5050Broker()
        b_arr, a_arr, t_arr = ep["bid"], ep["ask"], ep["t"]
        peak_float = 0.0
        pilot_entered_steps = set()

        chain.unit_spearhead.last_exec_ts = 0.0
        chain.unit_ambush.last_place_ts = 0.0
        chain.unit_ambush.last_pull_ts = 0.0
        chain.unit_ambush.last_clean_ts = 0.0
        chain.unit_flank.last_trap_ts = 0.0
        chain.unit_flank.last_prune_ts = 0.0
        chain.unit_harvest.last_close_ts = 0.0

        for k in range(70, len(b_arr) - 1, 2):
            now_t = float(t_arr[k])
            lat_s = max(0.20, float(ep["ping_ms"][k]) / 1000.0)
            _, float_pl, bot_float_pl = brk.step_market(float(b_arr[k]), float(a_arr[k]), now_t)
            peak_float = max(peak_float, float_pl) if brk.positions else 0.0

            if simulate_pilot and k in (70, 380, 780) and k not in pilot_entered_steps and len(brk.positions) < 5:
                inp_p = _causal_inputs_from_corpus(ep, k)
                p_op = "MARKET_SELL" if inp_p["r_1m"] < 0 else "MARKET_BUY"
                brk.enqueue(f"{p_op}|0.01", now_t, latency_sec=lat_s, is_bot=False)
                pilot_entered_steps.add(k)

            if pilot_only:
                continue

            inp = _causal_inputs_from_corpus(ep, k)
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
                force_fallback=force_fallback,
                sigint={"fresh": False},
            )
            l2_lats.append(float(res["cmd_out"]["latency_ms"]))
            l3_lats.append(float(res["mcts_plan"]["latency_ms"]))
            pb_counts[res["cmd_out"]["playbook"]] += 1
            for c in res["commands"]:
                brk.enqueue(c, now_t, latency_sec=lat_s, is_bot=True)

            # Pilóta-védett zárás: Szárnysegéd módban NEM csapja le $0.90-nál a pilóta nyerő hullámait!
            if wingman_mode:
                if brk.bot_tickets and bot_float_pl >= 0.90:
                    brk.close_bot_only()
            else:
                if brk.positions and float_pl >= 0.90:
                    brk.close_all()
                    peak_float = 0.0

        brk.step_market(float(b_arr[-1]), float(a_arr[-1]), float(t_arr[-1]))
        brk.close_all()
        ep_results.append({
            "id": ep["id"],
            "regime": ep["regime"],
            "pnl": round(brk.realized, 3),
            "max_dd": round(brk.max_dd, 3),
            "trades": brk.trades,
        })

    return {
        "total_pnl": round(sum(r["pnl"] for r in ep_results), 3),
        "mean_dd": round(float(np.mean([r["max_dd"] for r in ep_results])), 3),
        "max_dd": round(max(r["max_dd"] for r in ep_results), 3),
        "win_eps": f"{sum(1 for r in ep_results if r['pnl'] >= 0.0)}/{len(ep_results)}",
        "trades": sum(r["trades"] for r in ep_results),
        "l2_mean_ms": round(float(np.mean(l2_lats)), 3) if l2_lats else 0.0,
        "l3_mean_ms": round(float(np.mean(l3_lats)), 3) if l3_lats else 0.0,
        "playbook_dist": pb_counts,
        "episodes": ep_results,
    }


def main():
    t0 = time.time()
    print("=== BTCUSD 50/50 (Raw + Élő Merkava) Fa-LGBM+MCTS Kiképzés & Kettős Vak Vizsga ===", flush=True)
    d = np.load(CORPUS_IN_NPZ, allow_pickle=True)
    audit = json.loads(str(d["audit_json"][0]))
    assert audit.get("passed") is True, "Korpusz szivárgás-audit sikertelen!"
    assert float(audit.get("future_corruption_max_abs_diff", 1.0)) <= 1e-6, "Kauzalitási hiba a korpuszban!"
    print(f"🔒 [AUDIT OK] Embargók(ó): HIST->RAW={audit['embargo_hist_to_exam_raw_hours']}h | LIVE->RAW={audit['embargo_live_to_exam_raw_hours']}h | TRAIN->LIVE_EXAM={audit['embargo_train_to_exam_live_hours']}h | FutCorruptDiff={audit['future_corruption_max_abs_diff']}", flush=True)

    hist_train = _unpack_episodes(d, "hist_train")
    live_train = _unpack_episodes(d, "live_train")
    exam_raw = _unpack_episodes(d, "exam_raw")
    exam_live = _unpack_episodes(d, "exam_live")

    # 1. Szigorú epizód-szintű 80/20 validáció (0 közös epizód!)
    h_sp = max(2, int(len(hist_train) * 0.8))
    l_sp = max(2, int(len(live_train) * 0.8))
    X_tr, y_tr, p_tr, w_tr, n_half_tr = build_balanced_50_50_dataset(hist_train[:h_sp], live_train[:l_sp], rng_seed=42)
    X_va, y_va, _, _, n_half_va = build_balanced_50_50_dataset(hist_train[h_sp:], live_train[l_sp:], rng_seed=99)

    val_cmd = BtcFaLgbmCommander(model_path="/tmp/_btc_5050_val.pkl", playbook_txt_path="", anchor_path="")
    val_cmd.fit_from_arrays(X_tr, y_tr, p_tr, w_tr)
    va_preds = val_cmd.pb_model.predict(X_va)
    ep_val_acc = round(float(accuracy_score(y_va, va_preds)), 4)
    ep_val_f1 = round(float(f1_score(y_va, va_preds, average="macro")), 4)
    if os.path.exists("/tmp/_btc_5050_val.pkl"):
        os.remove("/tmp/_btc_5050_val.pkl")
    print(f"[VAL Epizód-OOS] Train={len(X_tr):,} (50/50={n_half_tr}+{n_half_tr}) | Val={len(X_va):,} | EpValAcc={ep_val_acc:.3f} | MacroF1={ep_val_f1:.3f}", flush=True)

    # 2. Végső 50/50 tanítás mind a 24 TRAIN epizódon + 50/50 horgony mentése
    X_all, y_all, p_all, w_all, n_half_all = build_balanced_50_50_dataset(hist_train, live_train, rng_seed=2026)
    cls_dist = np.bincount(y_all, minlength=6).tolist()
    cmd = BtcFaLgbmCommander(model_path=DEFAULT_COMMANDER_PKL, playbook_txt_path=DEFAULT_PLAYBOOK_TXT, anchor_path=DEFAULT_ANCHOR_NPZ)
    fit_info = cmd.fit_from_arrays(
        X_all, y_all, p_all, w_all,
        train_meta={
            "mode": "50_50_HIST_LIVE",
            "ep_val_acc": ep_val_acc,
            "ep_val_macro_f1": ep_val_f1,
            "n_samples": int(len(X_all)),
            "n_hist_half": int(n_half_all),
            "n_live_half": int(n_half_all),
        },
    )
    cmd.save()
    cmd.save_anchor(X_all, y_all, p_all, w_all, max_rows=3600)
    print(f"[MODEL MENTVE] {DEFAULT_COMMANDER_PKL} | Osztályok={cls_dist} | Top5={fit_info['top_features']}", flush=True)

    # 3. Kettős Vak OOS Tick-Aréna Vizsga
    chain = BtcFaLgbmMctsChain(symbol="BTCUSD", model_path=DEFAULT_COMMANDER_PKL, playbook_txt_path=DEFAULT_PLAYBOOK_TXT)
    suites = {}
    for s_name, eps_s in (("EXAM_RAW_NOV02_12", exam_raw), ("EXAM_LIVE_DEC11_13", exam_live)):
        print(f"\n─── {s_name} ({len(eps_s)} VAK Epizód) ───", flush=True)
        r_a1 = _run_blind_oos_suite(eps_s, chain, wingman_mode=False, autonomous_allowed=True, force_fallback=True, simulate_pilot=False)
        r_a2 = _run_blind_oos_suite(eps_s, chain, wingman_mode=False, autonomous_allowed=True, force_fallback=False, simulate_pilot=False)
        r_b1 = _run_blind_oos_suite(eps_s, chain, wingman_mode=True, autonomous_allowed=False, force_fallback=False, simulate_pilot=True, pilot_only=True)
        r_b2 = _run_blind_oos_suite(eps_s, chain, wingman_mode=True, autonomous_allowed=False, force_fallback=False, simulate_pilot=True, pilot_only=False)
        suites[s_name] = {
            "auto_fallback": r_a1,
            "auto_fa_lgbm_mcts": r_a2,
            "pilot_unassisted": r_b1,
            "wingman_fa_lgbm_mcts": r_b2,
        }
        for lbl, r in (
            ("A1. Önálló Szabály-Fallback + MCTS", r_a1),
            ("A2. Önálló 50/50 Fa-LGBM + MCTS   ", r_a2),
            ("B1. Védtelen Emberi Pilóta        ", r_b1),
            ("B2. 50/50 Fa-LGBM + MCTS Szárnysegéd", r_b2),
        ):
            print(
                f"  {lbl}: PnL=${r['total_pnl']:+7.2f} | MaxDD=${r['max_dd']:5.2f} | MeanDD=${r['mean_dd']:5.2f} "
                f"| Win={r['win_eps']} | Trades={r['trades']:3d} | L2={r['l2_mean_ms']:.3f}ms L3={r['l3_mean_ms']:.3f}ms",
                flush=True,
            )

    report = {
        "leakage_audit": audit,
        "train_50_50": {
            "total_samples": int(len(X_all)),
            "hist_samples": int(n_half_all),
            "live_samples": int(n_half_all),
            "class_dist": cls_dist,
            "ep_val_acc": ep_val_acc,
            "ep_val_macro_f1": ep_val_f1,
            "top_features": fit_info["top_features"],
            "features": list(BTC_INTEL_FEATURES),
        },
        "blind_exams": suites,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    os.makedirs(os.path.dirname(REPORT_OUT_JSON), exist_ok=True)
    with open(REPORT_OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n✅ Kész! Jelentés: {REPORT_OUT_JSON} ({report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
