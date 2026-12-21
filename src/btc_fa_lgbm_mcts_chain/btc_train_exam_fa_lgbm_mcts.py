#!/usr/bin/env python3
"""
btc_train_exam_fa_lgbm_mcts.py
==============================
BTCUSD Fa-LGBM Parancsnok + BTC Taktikai MCTS:
  1. Adatépítés (szivárgásmentes L1 34-dim állapotok + előretekintő hadműveleti Playbook címkék)
     a `data/btc_full_spectrum_train.npz` (24 valódi BTCUSD tick epizód) alapján.
  2. LightGBM Parancsnok (osztályozó + 5 regresszor) tanítása + belső kronologikus validáció.
  3. Szigorúan érintetlen VAK OOS Tick-Aréna Vizsga (`data/btc_full_spectrum_eval.npz`, 12 epizód,
     0.70s késleltetés, valós IC Markets BTCUSD spread és $0.01/pt fizika):
     - A) Önálló Parancsnok mód: Szabály-Fallback + BTC MCTS vs. Fa-LGBM + BTC MCTS
     - B) Szárnysegéd mód: Védtelen emberi pilóta vs. Fa-LGBM + BTC MCTS Szárnysegéd
"""
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_fa_lgbm_mcts_chain.btc_l1_recon_intel_fa_lgbm_mcts import (
    BTC_INTEL_FEATURES,
    BtcReconIntelSnapshot,
    build_btc_recon_intel,
)
from btc_fa_lgbm_mcts_chain.btc_l2_commander_fa_lgbm_mcts import (
    DEFAULT_COMMANDER_PKL,
    DEFAULT_PLAYBOOK_TXT,
    DOCTRINE_PLAYBOOKS,
    BtcFaLgbmCommander,
)
from btc_fa_lgbm_mcts_chain.btc_l3_tactical_mcts_fa_lgbm import BtcTacticalMctsPlanner
from btc_fa_lgbm_mcts_chain.btc_l5_orchestrator_fa_lgbm_mcts import BtcFaLgbmMctsChain

TRAIN_NPZ = "/data/LGBM_copilot/data/btc_full_spectrum_train.npz"
EVAL_NPZ = "/data/LGBM_copilot/data/btc_full_spectrum_eval.npz"
EXAM_REPORT_JSON = "/data/LGBM_copilot/state/btc_fa_lgbm_mcts_exam_report.json"

LATENCY_SEC = 0.70
USD_PER_PT_001 = 0.01


def _load_episodes(path: str) -> List[Dict[str, Any]]:
    d = np.load(path)
    n = int(d["n"])
    eps: List[Dict[str, Any]] = []
    for i in range(n):
        reg = "BUNKER" if i < n // 3 else ("NORMAL" if i < 2 * (n // 3) else "BLOODBATH")
        eps.append(
            {
                "id": i,
                "regime": reg,
                "t": d[f"t_{i}"].astype(np.float64),
                "bid": d[f"bid_{i}"].astype(np.float64),
                "ask": d[f"ask_{i}"].astype(np.float64),
                "feats": d[f"feats_{i}"].astype(np.float32),
                "range": float(d[f"range_{i}"][0]),
            }
        )
    return eps


def _causal_inputs_at(ep: Dict[str, Any], k: int) -> Dict[str, Any]:
    """Kauzális BTC piaci jellemzők kinyerése a múltbeli tick-ablakból (nincs jövőbeli szivárgás)."""
    t = ep["t"]
    b = ep["bid"]
    a = ep["ask"]
    f = ep["feats"][k]

    b_win = b[max(0, k - 120) : k + 1]
    a_win = a[max(0, k - 120) : k + 1]
    t_win = t[max(0, k - 120) : k + 1]
    mid_now = 0.5 * (float(b[k]) + float(a[k]))

    # Valós M1-ekvivalens ATR (60s ablakok max-min medián/átlag)
    atr_from_feat = max(15.0, float(f[13]) * 500.0)
    if len(b_win) >= 60:
        r1 = float(np.max(b_win[-60:]) - np.min(b_win[-60:]))
        r2 = float(np.max(b_win[-120:-60]) - np.min(b_win[-120:-60])) if len(b_win) >= 120 else r1
        atr_m1 = max(15.0, 0.5 * (r1 + r2), 0.35 * atr_from_feat)
    else:
        atr_m1 = max(15.0, float(np.max(b_win) - np.min(b_win)), atr_from_feat)

    box_lo = float(np.min(b_win[-90:])) if len(b_win) >= 10 else float(b[k]) - 0.5 * atr_m1
    box_hi = float(np.max(a_win[-90:])) if len(a_win) >= 10 else float(a[k]) + 0.5 * atr_m1

    k_15 = max(0, k - 15)
    k_60 = max(0, k - 60)
    r_15s = float(b[k] - b[k_15])
    r_1m = float(b[k] - b[k_60])
    dt_v = max(1.0, float(t[k] - t[max(0, k - 5)]))
    cur_v = float(b[k] - b[max(0, k - 5)]) / dt_v
    sigma = float(np.std(np.diff(b_win[-30:]))) if len(b_win) >= 10 else max(3.0, 0.15 * atr_m1)

    # Kauzális indikátor-proxy (Delta/Pulse/MACD/MFI) a múltbeli tickekből
    diffs = np.diff(b_win[-20:]) if len(b_win) >= 5 else np.array([0.0])
    up_s = float(np.sum(np.maximum(diffs, 0.0)))
    dn_s = float(np.sum(np.maximum(-diffs, 0.0)))
    mfi_val = 100.0 * up_s / max(1e-6, up_s + dn_s) if (up_s + dn_s) > 1e-6 else 50.0
    delta_val = 50.0 + 45.0 * float(np.tanh(r_15s / max(10.0, 0.6 * atr_m1)))
    ema_fast = float(np.mean(b_win[-6:])) if len(b_win) >= 6 else mid_now
    ema_slow = float(np.mean(b_win[-18:])) if len(b_win) >= 18 else mid_now
    macd_val = ema_fast - ema_slow

    # Meta / HMM / SMC proxyk a tárolt feats-ből
    meta_d = float(f[0])
    smc_bias = "BULLISH" if meta_d > 0.2 else ("BEARISH" if meta_d < -0.2 else ("BULLISH" if r_1m > 0.35 * atr_m1 else ("BEARISH" if r_1m < -0.35 * atr_m1 else "NEUTRAL")))
    tcn_edge = float(np.clip(0.55 * meta_d + 0.45 * np.tanh(r_1m / max(15.0, atr_m1)), -0.9, 0.9))
    p_l = max(0.05, min(0.90, 0.36 + 0.45 * tcn_edge))
    p_s = max(0.05, min(0.90, 0.36 - 0.45 * tcn_edge))
    p_n = max(0.05, 1.0 - p_l - p_s)

    mtf_str = float(min(1.0, abs(r_1m) / max(15.0, 1.5 * atr_m1)))
    mtf_bias = "BULLISH" if r_1m > 0.25 * atr_m1 else ("BEARISH" if r_1m < -0.25 * atr_m1 else "NEUTRAL")

    zone_imb = float(np.clip((0.5 * (box_lo + box_hi) - mid_now) / max(10.0, 0.5 * (box_hi - box_lo)), -1.0, 1.0))
    sweep_dir = 0.0
    if len(b_win) >= 30:
        prev_lo = float(np.min(b_win[:-10]))
        prev_hi = float(np.max(a_win[:-10]))
        if float(np.min(b_win[-10:])) < prev_lo and b[k] > prev_lo:
            sweep_dir = 1.0
        elif float(np.max(a_win[-10:])) > prev_hi and a[k] < prev_hi:
            sweep_dir = -1.0

    return {
        "bid": float(b[k]),
        "ask": float(a[k]),
        "atr_m1": atr_m1,
        "sigma": sigma,
        "cur_v": cur_v,
        "r_15s": r_15s,
        "r_1m": r_1m,
        "smc_ctx": {"box_low": box_lo, "box_high": box_hi, "atr": atr_m1, "zone_imb": zone_imb, "sweep_dir": sweep_dir},
        "smc_bias": smc_bias,
        "polars_pred": {"signal": "BUY" if r_15s > 0.2 * atr_m1 else ("SELL" if r_15s < -0.2 * atr_m1 else "WAIT"), "confidence": 65.0},
        "state_pred": {"direction": smc_bias, "probability": 62.0},
        "tra_tcn": {"p_long": p_l, "p_short": p_s, "p_noise": p_n, "consensus": "BUY" if tcn_edge > 0.1 else ("SELL" if tcn_edge < -0.1 else "HOLD"), "ts": float(t[k])},
        "mtf_drift": {"bias": mtf_bias, "strength": mtf_str},
        "live_indicators": {"ind_delta": delta_val, "ind_pulse": r_15s * 0.4, "ind_macd": macd_val, "ind_mfi": mfi_val},
        "live_hmm": {
            "score": float(f[5]),
            "entropy": float(f[6]),
            "kl": float(f[6]) * 1.8,
            "surprise": float(f[5]) * 1.4,
            "dq_speed": float(f[7]),
            "ret1": float(np.tanh(r_15s / max(15.0, atr_m1))),
            "ts": float(t[k]),
        },
        "now_ts": float(t[k]),
    }


def _build_training_dataset(episodes: List[Dict[str, Any]], rng_seed: int = 42):
    """
    Szivárgásmentes adatépítés: minden mintaponton kizárólag a jövőbeli 60s szegmensből számított
    kontrafaktuális (PnL - 0.45*DD) alapján választ optimális Playbookot és paramétereket.
    """
    rng = np.random.default_rng(rng_seed)
    X_list, y_pb_list, y_par_list, w_list = [], [], [], []
    horizon = 60

    for ep in episodes:
        b = ep["bid"]
        a = ep["ask"]
        n = len(b)
        for k in range(130, n - horizon - 5, 10):
            inp = _causal_inputs_at(ep, k)
            atr = inp["atr_m1"]
            spr = inp["ask"] - inp["bid"]
            b_fut = b[k + 1 : k + horizon + 1]
            a_fut = a[k + 1 : k + horizon + 1]

            # Szintetikus harctéri forgatókönyv variálása (45% üres önálló, 30% pilóta szárnysegéd, 25% aktív bot pozíció)
            scen = float(rng.random())
            positions: List[dict] = []
            pendings: List[dict] = []
            bot_tix = set()
            cp_pend = set()
            peak_pl = 0.0
            tk_id = 100

            if scen < 0.45:
                # Önálló Parancsnok, üres harctér (0 pozíció)
                pass
            elif scen < 0.75:
                # Pilóta Szárnysegéd forgatókönyv (1..3 emberi pozíció)
                p_dir = 1 if rng.random() < 0.5 else -1
                n_p = int(rng.integers(1, 4))
                for _ in range(n_p):
                    offset = float(rng.uniform(-1.8, 1.4)) * atr
                    epx = inp["bid"] - offset if p_dir == 1 else inp["ask"] + offset
                    pnl_u = ((inp["bid"] - epx) if p_dir == 1 else (epx - inp["ask"])) * 0.01
                    positions.append({"ticket": tk_id, "type": "BUY" if p_dir == 1 else "SELL", "price": epx, "lot": 0.01, "pnl_usd": pnl_u, "open_ts": inp["now_ts"] - float(rng.uniform(15, 220))})
                    tk_id += 1
                peak_pl = max(0.0, sum(x["pnl_usd"] for x in positions) + float(rng.uniform(0.0, 0.8)))
            else:
                # Önálló aktív bot hullám (1..3 bot pozíció)
                b_dir = 1 if rng.random() < 0.5 else -1
                n_b = int(rng.integers(1, 4))
                for _ in range(n_b):
                    offset = float(rng.uniform(-1.6, 1.6)) * atr
                    epx = inp["bid"] - offset if b_dir == 1 else inp["ask"] + offset
                    pnl_u = ((inp["bid"] - epx) if b_dir == 1 else (epx - inp["ask"])) * 0.01
                    positions.append({"ticket": tk_id, "type": "BUY" if b_dir == 1 else "SELL", "price": epx, "lot": 0.01, "pnl_usd": pnl_u, "open_ts": inp["now_ts"] - float(rng.uniform(20, 240))})
                    bot_tix.add(tk_id)
                    tk_id += 1
                peak_pl = max(0.0, sum(x["pnl_usd"] for x in positions) + float(rng.uniform(0.0, 1.0)))

            intel = build_btc_recon_intel(
                **inp,
                lot_unit=0.01,
                live_positions=positions,
                live_pendings=pendings,
                bot_opened_tickets=bot_tix,
                copilot_pending_tickets=cp_pend,
                peak_pl=peak_pl,
                wingman_mode=(scen >= 0.45 and scen < 0.75),
                autonomous_allowed=True,
            )

            # Kontrafaktuális 60s eredmény kiszámítása minden Playbookra
            ref_dir = intel.pilot_dir if (intel.wingman_mode and intel.pilot_dir != 0) else intel.signal_dir
            if ref_dir == 0:
                ref_dir = 1 if (b_fut[-1] - b[k]) >= 0 else -1

            # Jövőbeli árfolyam elmozdulás + visszahúzás
            if ref_dir == 1:
                fav_end = (b_fut[-1] - a[k]) * 0.01
                max_fav = (float(np.max(b_fut)) - a[k]) * 0.01
                max_adv = max(0.0, (a[k] - float(np.min(b_fut))) * 0.01)
                pull_hit = float(np.min(a_fut)) <= (inp["bid"] - 0.85 * atr)
                pull_pnl = ((b_fut[-1] - (inp["bid"] - 0.85 * atr)) * 0.01) if pull_hit else 0.0
                ctr_hit = float(np.max(b_fut)) >= (inp["ask"] + 1.25 * atr)
                ctr_pnl = (((inp["ask"] + 1.25 * atr) - a_fut[-1]) * 0.01) if ctr_hit else 0.0
            else:
                fav_end = (b[k] - a_fut[-1]) * 0.01
                max_fav = (b[k] - float(np.min(a_fut))) * 0.01
                max_adv = max(0.0, (float(np.max(a_fut)) - b[k]) * 0.01)
                pull_hit = float(np.max(b_fut)) >= (inp["ask"] + 0.85 * atr)
                pull_pnl = (((inp["ask"] + 0.85 * atr) - a_fut[-1]) * 0.01) if pull_hit else 0.0
                ctr_hit = float(np.min(a_fut)) <= (inp["bid"] - 1.25 * atr)
                ctr_pnl = ((b_fut[-1] - (inp["bid"] - 1.25 * atr)) * 0.01) if ctr_hit else 0.0

            cur_net = intel.tot_pl
            cur_open_fut = cur_net + ((intel.buy_lots - intel.sell_lots) * (b_fut[-1] - b[k]))
            cur_dd_fut = max(0.0, cur_net - float(np.min(cur_net + (intel.buy_lots - intel.sell_lots) * (b_fut - b[k]))))
            n_open = intel.pilot_n + intel.bot_n

            # 6 Playbook értékelése:
            scores = np.full(6, -1e9, dtype=np.float64)
            # 0: AZINCOURT_HOLD (kivárás / nulla extra kockázat)
            scores[0] = (cur_open_fut - 0.45 * cur_dd_fut) if n_open > 0 else 0.04
            if spr > max(45.0, 0.55 * atr):
                scores[0] += 0.60

            # 1: CRECY_AMBUSH (visszahúzódásos LIMIT lesállás)
            scores[1] = cur_open_fut + pull_pnl - 0.40 * (cur_dd_fut + (0.25 * max_adv if pull_hit else 0.0))

            # 2: CANNAE_FLANK (kétoldali pajzs + ellenoldali csapda)
            if n_open > 0 or intel.pilot_n > 0:
                scores[2] = cur_open_fut + 0.65 * ctr_pnl + 0.45 * pull_pnl - 0.35 * cur_dd_fut
            else:
                scores[2] = 0.55 * ctr_pnl + 0.55 * pull_pnl - 0.08

            # 3: BLITZ_SPEARHEAD (irányított piaci ék + tartalék)
            if intel.signal_dir != 0 or intel.pilot_n > 0:
                align_b = 0.12 if intel.alignment_score >= 0.50 else -0.15
                scores[3] = cur_open_fut + 1.15 * fav_end - 0.50 * (cur_dd_fut + max_adv) + align_b

            # 4: PURSUIT_EXPLOIT (nyerő kosár biztosítása / learatása)
            if n_open > 0 and (cur_net >= 0.25 * atr * 0.01 or peak_pl >= 0.60 * atr * 0.01):
                harvest_val = max(cur_net * 0.85, cur_open_fut * 0.70 + 0.30 * max_fav)
                scores[4] = harvest_val + 0.15

            # 5: DUNKIRK_EVACUATE (vesztő szárny megvágása további vérzés előtt)
            if n_open > 0 and cur_net < 0.0:
                # Ha tartva tovább esik a pozíció, a korai vágás megkímél a további veszteségtől
                scores[5] = cur_net + 0.25 * max(0.0, cur_net - cur_open_fut) - 0.10

            # Doktrína maszk tiszteletben tartása címkézéskor
            from btc_fa_lgbm_mcts_chain.btc_l2_commander_fa_lgbm_mcts import build_btc_doctrine_mask
            dmask = build_btc_doctrine_mask(intel)
            masked_scores = np.where(dmask > 0, scores, -1e9)
            best_pb = int(np.argmax(masked_scores))
            sorted_sc = np.sort(masked_scores[dmask > 0])
            margin = float(sorted_sc[-1] - sorted_sc[-2]) if len(sorted_sc) >= 2 else 0.15
            weight = float(np.clip(1.0 + 1.8 * margin, 0.8, 3.5))

            # Optimális MCTS paraméter célok
            tgt_u = 3.0 if best_pb in (3, 4) else (1.5 if best_pb == 1 else (2.0 if best_pb == 2 else 1.0))
            trp_u = 2.0 if best_pb in (2, 5) else (1.0 if best_pb in (1, 3) else 0.0)
            sm_u = 0.0 if best_pb in (0, 5) else (1.5 if best_pb in (1, 3) else 1.0)
            dist_m = 0.85 if best_pb == 3 else (1.35 if best_pb in (2, 5) else 1.10)
            pat_v = 0.72 if best_pb in (3, 4) else (0.35 if best_pb == 5 else 0.55)

            X_list.append(intel.vec34)
            y_pb_list.append(best_pb)
            y_par_list.append([tgt_u, trp_u, sm_u, dist_m, pat_v])
            w_list.append(weight)

    return (
        np.asarray(X_list, dtype=np.float32),
        np.asarray(y_pb_list, dtype=np.int64),
        np.asarray(y_par_list, dtype=np.float32),
        np.asarray(w_list, dtype=np.float32),
    )


class _DummyCfg:
    def __init__(self, wingman_mode: bool, btc_wingman_autonomous: bool, max_pos: int = 8):
        self.wingman_mode = wingman_mode
        self.btc_wingman_autonomous = btc_wingman_autonomous
        self.entry_mode = "hybrid"
        self.max_pos = max_pos
        self.speed_mult = 2.0
        self.auto_basket_close = True


class _BtcArenaBroker:
    """0.70s késleltetésű, valós IC Markets BTCUSD ($0.01 / $1.00 mozgás) tick-bróker emulátor."""

    def __init__(self):
        self.positions: List[Dict[str, Any]] = []
        self.pendings: List[Dict[str, Any]] = []
        self.bot_tickets: set = set()
        self.cp_pend_tickets: set = set()
        self.queue: List[Tuple[float, str]] = []
        self.next_tk = 1000
        self.realized = 0.0
        self.peak_eq = 0.0
        self.max_dd = 0.0
        self.trades = 0
        self.pos_sl: Dict[int, float] = {}

    def enqueue(self, cmd: str, now_ts: float, is_bot: bool = True):
        self.queue.append((now_ts + LATENCY_SEC, cmd, is_bot))

    def step_market(self, bid: float, ask: float, now_ts: float):
        # 1. Késleltetett parancsok végrehajtása
        rem_q = []
        for exec_t, cmd, is_bot in self.queue:
            if exec_t <= now_ts + 1e-9:
                self._exec(cmd, bid, ask, now_ts, is_bot)
            else:
                rem_q.append((exec_t, cmd, is_bot))
        self.queue = rem_q

        # 2. Pending megbízások teljesülése
        rem_p = []
        for o in self.pendings:
            ok = o["order_kind"]
            px = o["price"]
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

        # 3. Nyitott pozíciók mark-to-market & bróker SL check
        rem_pos = []
        float_pl = 0.0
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
                rem_pos.append(p)
        self.positions = rem_pos

        eq = self.realized + float_pl
        if eq > self.peak_eq:
            self.peak_eq = eq
        self.max_dd = max(self.max_dd, self.peak_eq - eq)
        return eq, float_pl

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
            px = float(p[1])
            lot = float(p[2]) if len(p) >= 3 else 0.01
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
            tk, slp = int(p[1]), float(p[2])
            self.pos_sl[tk] = slp

    def close_all(self):
        for pos in self.positions:
            self.realized += float(pos["pnl_usd"])
        self.positions.clear()
        self.pendings.clear()
        self.pos_sl.clear()


def _run_oos_exam(
    episodes: List[Dict[str, Any]],
    chain: BtcFaLgbmMctsChain,
    wingman_mode: bool,
    autonomous_allowed: bool,
    force_fallback: bool,
    simulate_pilot: bool,
    pilot_only: bool = False,
) -> Dict[str, Any]:
    cfg = _DummyCfg(wingman_mode=wingman_mode, btc_wingman_autonomous=autonomous_allowed)
    ep_results = []
    l2_lats: List[float] = []
    l3_lats: List[float] = []
    pb_counts = {pb: 0 for pb in DOCTRINE_PLAYBOOKS}

    for ep in episodes:
        brk = _BtcArenaBroker()
        b_arr, a_arr, t_arr = ep["bid"], ep["ask"], ep["t"]
        peak_float = 0.0
        pilot_entered = False
        # Minden epizódban nullázzuk az L4 időzítőket a független méréshez
        chain.unit_spearhead.last_exec_ts = 0.0
        chain.unit_ambush.last_place_ts = 0.0
        chain.unit_ambush.last_pull_ts = 0.0
        chain.unit_ambush.last_clean_ts = 0.0
        chain.unit_flank.last_trap_ts = 0.0
        chain.unit_flank.last_prune_ts = 0.0
        chain.unit_harvest.last_close_ts = 0.0

        for k in range(130, len(b_arr) - 1, 2):
            now_t = float(t_arr[k])
            _, float_pl = brk.step_market(float(b_arr[k]), float(a_arr[k]), now_t)
            peak_float = max(peak_float, float_pl) if brk.positions else 0.0

            # Szimulált emberi pilóta belépések (Test B-hez: azonos belépő mindkét ágon!)
            if simulate_pilot and (not pilot_entered or (k in (450, 950) and len(brk.positions) < 4)):
                inp_p = _causal_inputs_at(ep, k)
                # Pilóta belép az aktuális 1m irányba (vagy BUY ha semleges)
                p_op = "MARKET_SELL" if inp_p["r_1m"] < 0 else "MARKET_BUY"
                brk.enqueue(f"{p_op}|0.01", now_t, is_bot=False)
                pilot_entered = True

            if pilot_only:
                continue

            if k % 2 == 0:
                inp = _causal_inputs_at(ep, k)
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
                )
                l2_lats.append(float(res["cmd_out"]["latency_ms"]))
                l3_lats.append(float(res["mcts_plan"]["latency_ms"]))
                pb_counts[res["cmd_out"]["playbook"]] += 1
                for c in res["commands"]:
                    brk.enqueue(c, now_t, is_bot=True)

            # Kosár TP / Vészfék az epizód közben is (valós robot ciklushoz hűen)
            if brk.positions and float_pl >= 0.90:
                brk.close_all()
                peak_float = 0.0

        brk.step_market(float(b_arr[-1]), float(a_arr[-1]), float(t_arr[-1]))
        brk.close_all()
        ep_results.append(
            {
                "id": ep["id"],
                "regime": ep["regime"],
                "pnl": round(brk.realized, 3),
                "max_dd": round(brk.max_dd, 3),
                "trades": brk.trades,
            }
        )

    tot_pnl = round(sum(r["pnl"] for r in ep_results), 3)
    mean_dd = round(float(np.mean([r["max_dd"] for r in ep_results])), 3)
    max_dd = round(max(r["max_dd"] for r in ep_results), 3)
    win_eps = sum(1 for r in ep_results if r["pnl"] >= 0.0)
    by_reg = {}
    for reg in ("BUNKER", "NORMAL", "BLOODBATH"):
        sub = [r for r in ep_results if r["regime"] == reg]
        if sub:
            by_reg[reg] = {
                "pnl": round(sum(x["pnl"] for x in sub), 3),
                "max_dd": round(max(x["max_dd"] for x in sub), 3),
                "trades": sum(x["trades"] for x in sub),
            }

    return {
        "total_pnl": tot_pnl,
        "mean_dd": mean_dd,
        "max_dd": max_dd,
        "win_eps": f"{win_eps}/{len(ep_results)}",
        "trades": sum(r["trades"] for r in ep_results),
        "by_regime": by_reg,
        "l2_mean_ms": round(float(np.mean(l2_lats)), 3) if l2_lats else 0.0,
        "l3_mean_ms": round(float(np.mean(l3_lats)), 3) if l3_lats else 0.0,
        "playbook_dist": pb_counts,
        "episodes": ep_results,
    }


def main():
    t_start = time.time()
    print("=== BTCUSD Fa-LGBM Parancsnok + BTC Taktikai MCTS — Képzés & Vak OOS Vizsga ===", flush=True)
    train_eps = _load_episodes(TRAIN_NPZ)
    eval_eps = _load_episodes(EVAL_NPZ)
    print(f"[1/4] Epizódok betöltve: Train={len(train_eps)} ({TRAIN_NPZ}), Eval={len(eval_eps)} ({EVAL_NPZ})", flush=True)

    X, y_pb, y_par, w = _build_training_dataset(train_eps)
    print(f"[2/4] Szivárgásmentes adathalmaz kész: {len(X):,} állapot, {X.shape[1]} jellemző | osztályeloszlás={np.bincount(y_pb, minlength=6).tolist()}", flush=True)

    # Kronologikus 80/20 validáció a tanító halmazon belül
    sp = int(len(X) * 0.80)
    val_cmd = BtcFaLgbmCommander(model_path="/tmp/_btc_val_tmp.pkl", playbook_txt_path="")
    val_cmd.fit_from_arrays(X[:sp], y_pb[:sp], y_par[:sp], w[:sp])
    val_preds = val_cmd.pb_model.predict(X[sp:])
    val_acc = float(np.mean(val_preds == y_pb[sp:]))
    if os.path.exists("/tmp/_btc_val_tmp.pkl"):
        os.remove("/tmp/_btc_val_tmp.pkl")

    # Végső modell tanítása a teljes train halmazon & mentése
    cmd = BtcFaLgbmCommander(model_path=DEFAULT_COMMANDER_PKL, playbook_txt_path=DEFAULT_PLAYBOOK_TXT)
    fit_info = cmd.fit_from_arrays(
        X, y_pb, y_par, w,
        train_meta={"val_acc_80_20": round(val_acc, 4), "train_samples": int(len(X))},
    )
    cmd.save()
    print(f"[3/4] L2 Fa-LGBM Parancsnok mentve: {DEFAULT_COMMANDER_PKL} | ValAcc(80/20)={val_acc:.3f} | Top5={fit_info['top_features']}", flush=True)

    chain = BtcFaLgbmMctsChain(symbol="BTCUSD", model_path=DEFAULT_COMMANDER_PKL, playbook_txt_path=DEFAULT_PLAYBOOK_TXT)

    print("[4/4] Vak OOS Tick-Aréna Vizsga (12 érintetlen epizód, 0.70s késleltetés)...", flush=True)
    res_auto_fb = _run_oos_exam(eval_eps, chain, wingman_mode=False, autonomous_allowed=True, force_fallback=True, simulate_pilot=False)
    res_auto_lgb = _run_oos_exam(eval_eps, chain, wingman_mode=False, autonomous_allowed=True, force_fallback=False, simulate_pilot=False)
    res_pilot_only = _run_oos_exam(eval_eps, chain, wingman_mode=True, autonomous_allowed=False, force_fallback=False, simulate_pilot=True, pilot_only=True)
    res_wing_lgb = _run_oos_exam(eval_eps, chain, wingman_mode=True, autonomous_allowed=False, force_fallback=False, simulate_pilot=True, pilot_only=False)

    report = {
        "train_samples": int(len(X)),
        "val_acc_80_20": round(val_acc, 4),
        "top_features": fit_info["top_features"],
        "features": list(BTC_INTEL_FEATURES),
        "oos_autonomous_fallback": res_auto_fb,
        "oos_autonomous_fa_lgbm_mcts": res_auto_lgb,
        "oos_pilot_unassisted": res_pilot_only,
        "oos_wingman_fa_lgbm_mcts": res_wing_lgb,
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    os.makedirs(os.path.dirname(EXAM_REPORT_JSON), exist_ok=True)
    with open(EXAM_REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n─── VAK OOS EREDMÉNYEK (12 BTCUSD Epizód, 0.70s késleltetés) ───")
    for lbl, r in (
        ("A1. Önálló Szabály-Fallback + MCTS", res_auto_fb),
        ("A2. Önálló Fa-LGBM + BTC MCTS     ", res_auto_lgb),
        ("B1. Védtelen Emberi Pilóta        ", res_pilot_only),
        ("B2. Fa-LGBM + BTC MCTS Szárnysegéd", res_wing_lgb),
    ):
        print(
            f"  {lbl}: PnL=${r['total_pnl']:+.2f} | MaxDD=${r['max_dd']:.2f} | MeanDD=${r['mean_dd']:.2f} "
            f"| Win={r['win_eps']} | Trades={r['trades']} | L2={r['l2_mean_ms']:.3f}ms L3={r['l3_mean_ms']:.3f}ms"
        )
        print(f"     Rezsim bontás: {r['by_regime']}")
    print(f"Mentve: {EXAM_REPORT_JSON} ({report['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
