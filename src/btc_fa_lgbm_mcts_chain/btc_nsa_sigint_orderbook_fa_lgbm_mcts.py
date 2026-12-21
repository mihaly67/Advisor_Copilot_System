#!/usr/bin/env python3
"""
btc_nsa_sigint_orderbook_fa_lgbm_mcts.py
========================================
NSA / SIGINT 10-SZINTŰ MULTI-EXCHANGE BTC ORDER BOOK + CVD + LIKVIDÁCIÓS FELDERÍTŐ.

Szerep a parancsnoki láncban (Phase 1 — Csak Megfigyelő / Mérés):
  [Binance Futures + Bybit Perp + OKX Swap (API-kulcs nélkül)]
      + [ZMQ 5557 Élő IC Markets BTCUSD]
      ──▶ Valós 10-szintű DOM OBI, Falak, Kötés-Delta (CVD), Likvidációk, Bázis-rés
      ──▶ Atomikus állapot: /data/LGBM_copilot/state/btc_nsa_sigint_orderbook_fa_lgbm_mcts.json
      ──▶ Szinkron lead-lag napló: /data/LGBM_copilot/logs/btc_nsa_sigint_leadlag_fa_lgbm_mcts.jsonl
"""
import asyncio
from collections import deque
import json
import math
import os
import signal
import sys
import threading
import time
import urllib.request
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import websockets
import zmq

STATE_OUT_JSON = "/data/LGBM_copilot/state/btc_nsa_sigint_orderbook_fa_lgbm_mcts.json"
LEADLAG_OUT_JSONL = "/data/LGBM_copilot/logs/btc_nsa_sigint_leadlag_fa_lgbm_mcts.jsonl"
ZMQ_HUD_ADDR = "tcp://127.0.0.1:5557"

BINANCE_REST_DEPTH_URL = "https://fapi.binance.com/fapi/v1/depth?symbol=BTCUSDT&limit=1000"
BINANCE_WS_URL = (
    "wss://fstream.binance.com/stream?streams="
    "btcusdt@depth@100ms/btcusdt@aggTrade/btcusdt@forceOrder"
)
BINANCE_WS_FALLBACK_URL = (
    "wss://fstream.binance.com/stream?streams="
    "btcusdt@depth20@100ms/btcusdt@aggTrade/btcusdt@forceOrder"
)
BYBIT_WS_URL = "wss://stream.bybit.com/v5/public/linear"
OKX_WS_URL = "wss://ws.okx.com:8443/ws/v5/public"

OKX_CONTRACT_BTC = 0.01  # BTC-USDT-SWAP 1 kontraktus = 0.01 BTC


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


class LocalOrderBook:
    """Könnyű, szálbiztos (asyncio event-loopon belüli) L2 könyv-kezelő."""

    def __init__(self, name: str):
        self.name = name
        self.bids: Dict[float, float] = {}
        self.asks: Dict[float, float] = {}
        self.last_update_ts: float = 0.0
        self.updates: int = 0

    def apply_snapshot(self, bid_rows: List[Any], ask_rows: List[Any], qty_scale: float = 1.0):
        self.bids.clear()
        self.asks.clear()
        for row in bid_rows:
            px, q = float(row[0]), float(row[1]) * qty_scale
            if px > 0.0 and q > 0.0:
                self.bids[px] = q
        for row in ask_rows:
            px, q = float(row[0]), float(row[1]) * qty_scale
            if px > 0.0 and q > 0.0:
                self.asks[px] = q
        self.last_update_ts = time.time()
        self.updates += 1

    def apply_delta(self, bid_rows: List[Any], ask_rows: List[Any], qty_scale: float = 1.0):
        for row in bid_rows:
            px, q = float(row[0]), float(row[1]) * qty_scale
            if q <= 0.0:
                self.bids.pop(px, None)
            else:
                self.bids[px] = q
        for row in ask_rows:
            px, q = float(row[0]), float(row[1]) * qty_scale
            if q <= 0.0:
                self.asks.pop(px, None)
            else:
                self.asks[px] = q
        # Méret-korlát nagy könyvnél (1000+ szint $500-$1,500+ intézményi mélységhez)
        if len(self.bids) > 1500:
            keep = sorted(self.bids.keys(), reverse=True)[:1000]
            min_k = keep[-1]
            self.bids = {k: v for k, v in self.bids.items() if k >= min_k}
        if len(self.asks) > 1500:
            keep = sorted(self.asks.keys())[:1000]
            max_k = keep[-1]
            self.asks = {k: v for k, v in self.asks.items() if k <= max_k}
        self.last_update_ts = time.time()
        self.updates += 1

    def summary(self, now_ts: float, max_age_s: float = 5.0) -> Optional[Dict[str, Any]]:
        if (now_ts - self.last_update_ts) > max_age_s or not self.bids or not self.asks:
            return None
        sorted_bids = sorted(self.bids.items(), key=lambda x: x[0], reverse=True)
        sorted_asks = sorted(self.asks.items(), key=lambda x: x[0])
        top_bids = sorted_bids[:20]
        top_asks = sorted_asks[:20]
        if not top_bids or not top_asks:
            return None
        b0, a0 = top_bids[0][0], top_asks[0][0]
        if a0 < b0:
            return None
        mid = 0.5 * (b0 + a0)
        b5 = sum(q for _, q in top_bids[:5])
        a5 = sum(q for _, q in top_asks[:5])
        b10 = sum(q for _, q in top_bids[:10])
        a10 = sum(q for _, q in top_asks[:10])
        obi_5 = (b5 - a5) / max(1e-9, b5 + a5)
        obi_10 = (b10 - a10) / max(1e-9, b10 + a10)

        # Top-10 falak (visszafelé kompatibilis kulcsokhoz)
        bw_px, bw_q = max(top_bids[:10], key=lambda x: x[0] * x[1])
        aw_px, aw_q = max(top_asks[:10], key=lambda x: x[0] * x[1])
        bw_usd = bw_px * bw_q
        aw_usd = aw_px * aw_q

        # Mély intézményi sávok ($0-25, $25-150, $150-500, $500-1200 + 5 finom létrás sáv) + $10-es bálnafal klaszterek
        b_0_25 = b_25_150 = b_150_500 = b_500_1200 = 0.0
        a_0_25 = a_25_150 = a_150_500 = a_500_1200 = 0.0
        b_25_75 = b_75_150 = b_150_300 = b_300_600 = 0.0
        a_25_75 = a_75_150 = a_150_300 = a_300_600 = 0.0
        bid_buckets: Dict[float, float] = {}
        ask_buckets: Dict[float, float] = {}

        for px, q in sorted_bids:
            d = mid - px
            if d < 0.0:
                continue
            if d > 1200.0:
                break
            if d < 25.0:
                b_0_25 += q
            elif d < 150.0:
                b_25_150 += q
                if d < 75.0:
                    b_25_75 += q
                else:
                    b_75_150 += q
            elif d < 500.0:
                b_150_500 += q
                if d < 300.0:
                    b_150_300 += q
                else:
                    b_300_600 += q
            else:
                b_500_1200 += q
                if d < 600.0:
                    b_300_600 += q
            if 20.0 <= d <= 600.0:
                bk_px = round(px / 10.0) * 10.0
                bid_buckets[bk_px] = bid_buckets.get(bk_px, 0.0) + (px * q)

        for px, q in sorted_asks:
            d = px - mid
            if d < 0.0:
                continue
            if d > 1200.0:
                break
            if d < 25.0:
                a_0_25 += q
            elif d < 150.0:
                a_25_150 += q
                if d < 75.0:
                    a_25_75 += q
                else:
                    a_75_150 += q
            elif d < 500.0:
                a_150_500 += q
                if d < 300.0:
                    a_150_300 += q
                else:
                    a_300_600 += q
            else:
                a_500_1200 += q
                if d < 600.0:
                    a_300_600 += q
            if 20.0 <= d <= 600.0:
                ak_px = round(px / 10.0) * 10.0
                ask_buckets[ak_px] = ask_buckets.get(ak_px, 0.0) + (px * q)

        if bid_buckets:
            wb_px, wb_usd = max(bid_buckets.items(), key=lambda x: x[1])
            wb_dist = max(0.0, mid - wb_px)
        else:
            wb_dist, wb_usd = max(0.0, mid - bw_px), bw_usd
        if ask_buckets:
            wa_px, wa_usd = max(ask_buckets.items(), key=lambda x: x[1])
            wa_dist = max(0.0, wa_px - mid)
        else:
            wa_dist, wa_usd = max(0.0, aw_px - mid), aw_usd

        max_depth_usd = min(max(0.0, mid - sorted_bids[-1][0]), max(0.0, sorted_asks[-1][0] - mid))

        return {
            "mid": mid,
            "b0": b0,
            "a0": a0,
            "lvls": min(len(sorted_bids), len(sorted_asks)),
            "obi_5": obi_5,
            "obi_10": obi_10,
            "b10_qty": b10,
            "a10_qty": a10,
            "bid_wall_dist": max(0.0, mid - bw_px),
            "ask_wall_dist": max(0.0, aw_px - mid),
            "wall_skew": (bw_usd - aw_usd) / max(1.0, bw_usd + aw_usd),
            "b_0_25": b_0_25,
            "a_0_25": a_0_25,
            "b_25_150": b_25_150,
            "a_25_150": a_25_150,
            "b_150_500": b_150_500,
            "a_150_500": a_150_500,
            "b_500_1200": b_500_1200,
            "a_500_1200": a_500_1200,
            "b_25_75": b_25_75,
            "a_25_75": a_25_75,
            "b_75_150": b_75_150,
            "a_75_150": a_75_150,
            "b_150_300": b_150_300,
            "a_150_300": a_150_300,
            "b_300_600": b_300_600,
            "a_300_600": a_300_600,
            "whale_bid_dist": wb_dist,
            "whale_bid_usd": wb_usd,
            "whale_ask_dist": wa_dist,
            "whale_ask_usd": wa_usd,
            "max_depth_usd": max_depth_usd,
            "bid_clusters": sorted(bid_buckets.items(), key=lambda x: x[1], reverse=True)[:12],
            "ask_clusters": sorted(ask_buckets.items(), key=lambda x: x[1], reverse=True)[:12],
        }


class SigintSharedHub:
    """Összefogja a ZMQ 5557 IC Markets árat és a 3 futures tőzsde könyveit / kötéseit."""

    def __init__(self):
        self.lock = threading.Lock()
        self.ic_bid: float = 0.0
        self.ic_ask: float = 0.0
        self.ic_mid: float = 0.0
        self.ic_ts: float = 0.0
        self.ic_msgs: int = 0

        self.books: Dict[str, LocalOrderBook] = {
            "binance": LocalOrderBook("binance"),
            "bybit": LocalOrderBook("bybit"),
            "okx": LocalOrderBook("okx"),
        }
        # (ts, signed_btc_qty)
        self.trades_dq: Deque[Tuple[float, float]] = deque(maxlen=15000)
        # (ts, is_short_liq, notional_usd)
        self.liqs_dq: Deque[Tuple[float, bool, float]] = deque(maxlen=2000)

        self.fut_mid_hist: Deque[Tuple[float, float]] = deque(maxlen=900)
        self.basis_hist: Deque[Tuple[float, float]] = deque(maxlen=900)
        self.obi10_hist: Deque[Tuple[float, float]] = deque(maxlen=900)
        self.band2_hist: Deque[Tuple[float, float, float]] = deque(maxlen=900)

    def seed_from_jsonl(self, path: str = LEADLAG_OUT_JSONL, max_age_s: float = 400.0):
        """Induláskor visszatölti az utolsó max_age_s mp történetét, hogy a 60s/300s ablak azonnal meleg legyen."""
        if not path or not os.path.exists(path):
            return
        now_ts = time.time()
        cutoff = now_ts - max_age_s
        rows: List[Tuple[float, float, float, float]] = []
        try:
            with open(path, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                offset = max(0, size - 350000)
                f.seek(offset, os.SEEK_SET)
                if offset > 0:
                    f.readline()
                for raw_ln in f:
                    ln = raw_ln.decode("utf-8", errors="ignore").strip()
                    if not ln:
                        continue
                    try:
                        d = json.loads(ln)
                        t_i = float(d.get("ts", 0.0) or 0.0)
                        if t_i < cutoff or t_i > now_ts + 5.0:
                            continue
                        fm = float(d.get("futures_mid", 0.0) or 0.0)
                        bs = float(d.get("basis_usd", 0.0) or 0.0)
                        ob = float(d.get("obi_10", 0.0) or 0.0)
                        if fm > 0.0:
                            rows.append((t_i, fm, bs, ob))
                    except Exception:
                        continue
        except Exception:
            return
        rows.sort(key=lambda r: r[0])
        for t_i, fm, bs, ob in rows[-900:]:
            self.fut_mid_hist.append((t_i, fm))
            self.basis_hist.append((t_i, bs))
            self.obi10_hist.append((t_i, ob))

    def update_ic_tick(self, bid: float, ask: float, ts: float):
        if bid <= 0.0 and ask <= 0.0:
            return
        b = bid if bid > 0.0 else ask
        a = ask if ask >= b else b
        with self.lock:
            self.ic_bid = b
            self.ic_ask = a
            self.ic_mid = 0.5 * (b + a)
            self.ic_ts = ts
            self.ic_msgs += 1

    def record_trade(self, signed_btc: float):
        if abs(signed_btc) <= 0.0:
            return
        self.trades_dq.append((time.time(), signed_btc))

    def record_liquidation(self, is_short_liq: bool, notional_usd: float):
        if notional_usd <= 0.0:
            return
        self.liqs_dq.append((time.time(), is_short_liq, notional_usd))

    def build_snapshot(self) -> Dict[str, Any]:
        now_ts = time.time()
        with self.lock:
            ic_bid = self.ic_bid
            ic_ask = self.ic_ask
            ic_mid = self.ic_mid
            ic_ts = self.ic_ts
            ic_msgs = self.ic_msgs

        ic_age_s = round(now_ts - ic_ts, 2) if ic_ts > 0.0 else 9999.0
        ic_spread = max(0.0, ic_ask - ic_bid) if (ic_bid > 0.0 and ic_ask > 0.0) else 0.0

        sums: Dict[str, Dict[str, Any]] = {}
        for name, bk in self.books.items():
            s = bk.summary(now_ts, max_age_s=6.0)
            if s is not None:
                sums[name] = s

        exchanges_live = len(sums)
        mids = [s["mid"] for s in sums.values()]
        futures_mid = float(np.median(mids)) if mids else 0.0

        obi_5 = float(np.mean([s["obi_5"] for s in sums.values()])) if sums else 0.0
        obi_10 = float(np.mean([s["obi_10"] for s in sums.values()])) if sums else 0.0
        wall_skew = float(np.mean([s["wall_skew"] for s in sums.values()])) if sums else 0.0
        bid_wall_dist = float(np.mean([s["bid_wall_dist"] for s in sums.values()])) if sums else 0.0
        ask_wall_dist = float(np.mean([s["ask_wall_dist"] for s in sums.values()])) if sums else 0.0

        # Mély intézményi sávok & bálnafalak összesítése
        def _band_obi(bk_k: str, ak_k: str) -> Tuple[float, float, float]:
            bs = [s[bk_k] for s in sums.values()]
            aks = [s[ak_k] for s in sums.values()]
            tot_b = float(sum(bs))
            tot_a = float(sum(aks))
            obis = [(b - a) / (b + a) for b, a in zip(bs, aks) if (b + a) > 1e-6]
            return tot_b, tot_a, (float(np.mean(obis)) if obis else 0.0)

        tot_b_0_25, tot_a_0_25, obi_0_25 = _band_obi("b_0_25", "a_0_25")
        tot_b_25_150, tot_a_25_150, obi_25_150 = _band_obi("b_25_150", "a_25_150")
        tot_b_150_500, tot_a_150_500, obi_150_500 = _band_obi("b_150_500", "a_150_500")
        tot_b_500_1200, tot_a_500_1200, obi_500_1200 = _band_obi("b_500_1200", "a_500_1200")
        deep_bid_btc_500 = tot_b_0_25 + tot_b_25_150 + tot_b_150_500
        deep_ask_btc_500 = tot_a_0_25 + tot_a_25_150 + tot_a_150_500
        deep_book_skew = _clamp(0.45 * obi_25_150 + 0.40 * obi_150_500 + 0.15 * obi_500_1200, -1.0, 1.0)

        whale_bid_usd = float(sum(s["whale_bid_usd"] for s in sums.values())) if sums else 0.0
        whale_ask_usd = float(sum(s["whale_ask_usd"] for s in sums.values())) if sums else 0.0
        whale_bid_dist_usd = (
            float(sum(s["whale_bid_dist"] * s["whale_bid_usd"] for s in sums.values()) / whale_bid_usd)
            if whale_bid_usd > 1.0 else bid_wall_dist
        )
        whale_ask_dist_usd = (
            float(sum(s["whale_ask_dist"] * s["whale_ask_usd"] for s in sums.values()) / whale_ask_usd)
            if whale_ask_usd > 1.0 else ask_wall_dist
        )
        deep_wall_skew = (
            (whale_bid_usd - whale_ask_usd) / max(1.0, whale_bid_usd + whale_ask_usd)
            if (whale_bid_usd + whale_ask_usd) > 1.0 else wall_skew
        )
        max_depth_usd = float(max((s["max_depth_usd"] for s in sums.values()), default=0.0))

        basis_usd = (futures_mid - ic_mid) if (futures_mid > 0.0 and ic_mid > 0.0 and ic_age_s <= 10.0) else 0.0

        if futures_mid > 0.0:
            self.fut_mid_hist.append((now_ts, futures_mid))
        if futures_mid > 0.0 and ic_mid > 0.0 and ic_age_s <= 10.0:
            self.basis_hist.append((now_ts, basis_usd))
        if sums:
            self.obi10_hist.append((now_ts, obi_10))
            self.band2_hist.append((now_ts, tot_b_25_150, tot_a_25_150))

        def _val_ago(dq: Deque[Tuple[float, float]], sec: float) -> Optional[float]:
            tgt = now_ts - sec
            cand = None
            for t_i, v_i in dq:
                if t_i <= tgt:
                    cand = v_i
                else:
                    break
            return cand

        fut_5 = _val_ago(self.fut_mid_hist, 5.0)
        fut_15 = _val_ago(self.fut_mid_hist, 15.0)
        fut_60 = _val_ago(self.fut_mid_hist, 60.0)
        fut_300 = _val_ago(self.fut_mid_hist, 300.0)
        fut_ret_5s = (futures_mid - fut_5) if (futures_mid > 0.0 and fut_5 is not None) else 0.0
        fut_ret_15s = (futures_mid - fut_15) if (futures_mid > 0.0 and fut_15 is not None) else 0.0
        fut_ret_60s = (futures_mid - fut_60) if (futures_mid > 0.0 and fut_60 is not None) else 0.0
        fut_ret_300s = (futures_mid - fut_300) if (futures_mid > 0.0 and fut_300 is not None) else 0.0

        bas_5 = _val_ago(self.basis_hist, 5.0)
        basis_delta_5s = (basis_usd - bas_5) if (bas_5 is not None and ic_age_s <= 10.0) else 0.0
        b_vals = [v for t_i, v in self.basis_hist if t_i >= now_ts - 300.0]
        basis_med_5m = float(np.median(b_vals)) if b_vals else basis_usd
        basis_dev_usd = (basis_usd - basis_med_5m) if (futures_mid > 0.0 and ic_mid > 0.0 and ic_age_s <= 10.0) else 0.0
        basis_stable = bool(ic_age_s <= 10.0 and abs(basis_dev_usd) < 15.0 and abs(basis_delta_5s) < 15.0)

        obi_5ago = _val_ago(self.obi10_hist, 5.0)
        depth_pull_delta = (obi_10 - obi_5ago) if (obi_5ago is not None and sums) else 0.0

        # Régi kötések és likvidációk vágása (>65s)
        cutoff_60 = now_ts - 60.0
        while self.trades_dq and self.trades_dq[0][0] < cutoff_60 - 5.0:
            self.trades_dq.popleft()
        while self.liqs_dq and self.liqs_dq[0][0] < cutoff_60 - 5.0:
            self.liqs_dq.popleft()

        cvd_5s = 0.0
        cvd_15s = 0.0
        cvd_60s = 0.0
        t_5 = now_ts - 5.0
        t_15 = now_ts - 15.0
        for t_tr, q_tr in self.trades_dq:
            if t_tr >= cutoff_60:
                cvd_60s += q_tr
                if t_tr >= t_15:
                    cvd_15s += q_tr
                    if t_tr >= t_5:
                        cvd_5s += q_tr

        liq_short_30s = 0.0
        liq_long_30s = 0.0
        t_30 = now_ts - 30.0
        for t_lq, is_short, not_usd in self.liqs_dq:
            if t_lq >= t_30:
                if is_short:
                    liq_short_30s += not_usd
                else:
                    liq_long_30s += not_usd
        liq_net_30s = liq_short_30s - liq_long_30s

        # 2. Kamu-fal elrántás mérő (spoof_pull_score: >0 = ask falat rántottak el, <0 = bid falat rántottak el)
        spoof_pull_score = 0.0
        prev_band2 = None
        tgt_b2 = now_ts - 5.0
        for t_i, pb_i, pa_i in self.band2_hist:
            if t_i <= tgt_b2:
                prev_band2 = (pb_i, pa_i)
            else:
                break
        if prev_band2 is not None and sums:
            prev_b, prev_a = prev_band2
            b_chg = (tot_b_25_150 - prev_b) / max(1.0, prev_b)
            a_chg = (tot_a_25_150 - prev_a) / max(1.0, prev_a)
            spoof_pull_score = _clamp(
                (-a_chg if a_chg < -0.20 else 0.0) - (-b_chg if b_chg < -0.20 else 0.0),
                -1.0,
                1.0,
            )

        # 1. Intézményi abszorpció / toporgás-mérő (nagy |cvd_60s| ellenére megálló fut_ret_60s + ellentétes fal)
        absorption_score = 0.0
        if abs(cvd_60s) >= 20.0:
            flow_dir = 1.0 if cvd_60s > 0.0 else -1.0
            px_eff = _clamp((fut_ret_60s * flow_dir) / max(15.0, abs(cvd_60s) * 0.80), -1.0, 2.0)
            if px_eff < 0.35:
                mag = (
                    math.tanh(abs(cvd_60s) / 45.0)
                    * _clamp((0.35 - px_eff) / 0.50, 0.0, 1.0)
                    * (1.0 + 0.35 * max(0.0, obi_25_150 * (-flow_dir)))
                )
                absorption_score = _clamp(-flow_dir * mag, -1.0, 1.0)

        # Kompozit megfigyelő SIGINT score [-1..1]
        cvd_norm = math.tanh(cvd_15s / 25.0)
        bas_norm = math.tanh(basis_delta_5s / 8.0)
        sigint_score = _clamp(
            0.30 * obi_10 + 0.18 * deep_book_skew + 0.15 * wall_skew + 0.22 * cvd_norm + 0.15 * bas_norm,
            -1.0,
            1.0,
        )

        # Emberi 10-sávos Order Book létra + Top-3 bálnafalak (kizárólag STATE_OUT_JSON számára)
        ref_m = futures_mid if futures_mid > 0.0 else ic_mid
        band_specs_ask = (
            ("+$300..600", 300, 600, "a_300_600"),
            ("+$150..300", 150, 300, "a_150_300"),
            ("+$75..150", 75, 150, "a_75_150"),
            ("+$25..75", 25, 75, "a_25_75"),
            ("+$0..25", 0, 25, "a_0_25"),
        )
        band_specs_bid = (
            ("-$0..25", 0, 25, "b_0_25"),
            ("-$25..75", 25, 75, "b_25_75"),
            ("-$75..150", 75, 150, "b_75_150"),
            ("-$150..300", 150, 300, "b_150_300"),
            ("-$300..600", 300, 600, "b_300_600"),
        )
        asks_ladder = []
        for lbl, d_lo, d_hi, key in band_specs_ask:
            btc = float(sum(s.get(key, 0.0) for s in sums.values())) if sums else 0.0
            asks_ladder.append({
                "band": lbl,
                "lo": int(round(ref_m + d_lo)) if ref_m > 0.0 else 0,
                "hi": int(round(ref_m + d_hi)) if ref_m > 0.0 else 0,
                "btc": round(btc, 1),
                "usd_m": round(btc * ref_m / 1e6, 2) if ref_m > 0.0 else 0.0,
            })
        bids_ladder = []
        for lbl, d_lo, d_hi, key in band_specs_bid:
            btc = float(sum(s.get(key, 0.0) for s in sums.values())) if sums else 0.0
            bids_ladder.append({
                "band": lbl,
                "lo": int(round(ref_m - d_hi)) if ref_m > 0.0 else 0,
                "hi": int(round(ref_m - d_lo)) if ref_m > 0.0 else 0,
                "btc": round(btc, 1),
                "usd_m": round(btc * ref_m / 1e6, 2) if ref_m > 0.0 else 0.0,
            })

        agg_bid_cl: Dict[float, float] = {}
        agg_ask_cl: Dict[float, float] = {}
        for s in sums.values():
            for px_c, usd_c in s.get("bid_clusters", ()) or ():
                bk = round(float(px_c) / 10.0) * 10.0
                agg_bid_cl[bk] = agg_bid_cl.get(bk, 0.0) + float(usd_c)
            for px_c, usd_c in s.get("ask_clusters", ()) or ():
                ak = round(float(px_c) / 10.0) * 10.0
                agg_ask_cl[ak] = agg_ask_cl.get(ak, 0.0) + float(usd_c)

        top_ask_walls = [
            {
                "px": int(round(px)),
                "dist": int(round(abs(px - ref_m))) if ref_m > 0.0 else 0,
                "usd_m": round(usd / 1e6, 1),
                "btc": round(usd / max(1.0, px), 1),
            }
            for px, usd in sorted(agg_ask_cl.items(), key=lambda x: x[1], reverse=True)
            if usd >= 1e5
        ][:3]
        top_bid_walls = [
            {
                "px": int(round(px)),
                "dist": int(round(abs(ref_m - px))) if ref_m > 0.0 else 0,
                "usd_m": round(usd / 1e6, 1),
                "btc": round(usd / max(1.0, px), 1),
            }
            for px, usd in sorted(agg_bid_cl.items(), key=lambda x: x[1], reverse=True)
            if usd >= 1e5
        ][:3]
        dom_ladder = {
            "mid": round(ref_m, 2),
            "asks": asks_ladder,
            "bids": bids_ladder,
            "top_ask_walls": top_ask_walls,
            "top_bid_walls": top_bid_walls,
        }

        return {
            "ts": round(now_ts, 3),
            "exchanges_live": exchanges_live,
            "binance_lvls": sums["binance"]["lvls"] if "binance" in sums else 0,
            "bybit_lvls": sums["bybit"]["lvls"] if "bybit" in sums else 0,
            "okx_lvls": sums["okx"]["lvls"] if "okx" in sums else 0,
            "binance_mid": round(sums["binance"]["mid"], 2) if "binance" in sums else 0.0,
            "bybit_mid": round(sums["bybit"]["mid"], 2) if "bybit" in sums else 0.0,
            "okx_mid": round(sums["okx"]["mid"], 2) if "okx" in sums else 0.0,
            "futures_mid": round(futures_mid, 2),
            "ic_bid": round(ic_bid, 2),
            "ic_ask": round(ic_ask, 2),
            "ic_mid": round(ic_mid, 2),
            "ic_spread": round(ic_spread, 2),
            "ic_age_s": ic_age_s,
            "ic_msgs": ic_msgs,
            "basis_usd": round(basis_usd, 2),
            "basis_delta_5s": round(basis_delta_5s, 2),
            "basis_dev_usd": round(basis_dev_usd, 2),
            "basis_stable": basis_stable,
            "fut_ret_5s": round(fut_ret_5s, 2),
            "fut_ret_15s": round(fut_ret_15s, 2),
            "fut_ret_60s": round(fut_ret_60s, 2),
            "fut_ret_300s": round(fut_ret_300s, 2),
            "obi_5": round(obi_5, 4),
            "obi_10": round(obi_10, 4),
            "obi_0_25": round(obi_0_25, 4),
            "obi_25_150": round(obi_25_150, 4),
            "obi_150_500": round(obi_150_500, 4),
            "obi_500_1200": round(obi_500_1200, 4),
            "deep_book_skew": round(deep_book_skew, 4),
            "deep_bid_btc_500": round(deep_bid_btc_500, 2),
            "deep_ask_btc_500": round(deep_ask_btc_500, 2),
            "wall_skew": round(wall_skew, 4),
            "bid_wall_dist_usd": round(bid_wall_dist, 2),
            "ask_wall_dist_usd": round(ask_wall_dist, 2),
            "whale_bid_dist_usd": round(whale_bid_dist_usd, 2),
            "whale_bid_usd": round(whale_bid_usd, 0),
            "whale_ask_dist_usd": round(whale_ask_dist_usd, 2),
            "whale_ask_usd": round(whale_ask_usd, 0),
            "deep_wall_skew": round(deep_wall_skew, 4),
            "max_depth_usd": round(max_depth_usd, 1),
            "depth_pull_delta": round(depth_pull_delta, 4),
            "absorption_score": round(absorption_score, 4),
            "spoof_pull_score": round(spoof_pull_score, 4),
            "cvd_5s_btc": round(cvd_5s, 3),
            "cvd_15s_btc": round(cvd_15s, 3),
            "cvd_60s_btc": round(cvd_60s, 3),
            "liq_short_30s_usd": round(liq_short_30s, 1),
            "liq_long_30s_usd": round(liq_long_30s, 1),
            "liq_net_30s_usd": round(liq_net_30s, 1),
            "sigint_score": round(sigint_score, 4),
            "dom_ladder": dom_ladder,
        }


def _zmq_ic_listener(hub: SigintSharedHub, stop_evt: threading.Event):
    ctx = zmq.Context()
    sub = ctx.socket(zmq.SUB)
    sub.connect(ZMQ_HUD_ADDR)
    sub.setsockopt(zmq.SUBSCRIBE, b"")
    sub.setsockopt(zmq.RCVTIMEO, 1000)
    try:
        while not stop_evt.is_set():
            try:
                raw = sub.recv_string()
                idx = raw.find("{")
                if idx < 0:
                    continue
                d = json.loads(raw[idx:])
                sym = str(d.get("symbol", "") or "").upper()
                if sym and "BTC" not in sym:
                    continue
                bid = float(d.get("bid", 0.0) or 0.0)
                ask = float(d.get("ask", 0.0) or 0.0)
                px = float(d.get("price", 0.0) or 0.0)
                if bid <= 0.0 and px > 0.0:
                    bid = px
                if ask <= 0.0 and px > 0.0:
                    ask = px
                hub.update_ic_tick(bid, ask, time.time())
            except zmq.Again:
                continue
            except Exception:
                time.sleep(0.05)
    finally:
        sub.close()
        ctx.term()


def _fetch_binance_depth_snapshot() -> Optional[Dict[str, Any]]:
    req = urllib.request.Request(BINANCE_REST_DEPTH_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=6.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


async def _binance_loop(hub: SigintSharedHub, stop_evt: threading.Event):
    bk = hub.books["binance"]
    backoff = 1.0
    use_fallback_ws = False
    while not stop_evt.is_set():
        ws_url = BINANCE_WS_FALLBACK_URL if use_fallback_ws else BINANCE_WS_URL
        try:
            async with websockets.connect(ws_url, ping_interval=20, ping_timeout=15, open_timeout=8) as ws:
                backoff = 1.0
                snap_id = 0
                diff_buf: List[Dict[str, Any]] = []
                last_resync_ts = 0.0
                if not use_fallback_ws:
                    try:
                        snap = await asyncio.to_thread(_fetch_binance_depth_snapshot)
                        if snap and snap.get("bids") and snap.get("asks"):
                            bk.apply_snapshot(snap["bids"], snap["asks"], qty_scale=1.0)
                            snap_id = int(snap.get("lastUpdateId", 0) or 0)
                            last_resync_ts = time.time()
                        else:
                            raise RuntimeError("empty snapshot")
                    except Exception as se:
                        print(f"[SIGINT BINANCE] REST depth1000 hiba ({se}), fallback depth20-ra", file=sys.stderr, flush=True)
                        use_fallback_ws = True
                        break

                while not stop_evt.is_set():
                    if (not use_fallback_ws) and ((time.time() - last_resync_ts) >= 300.0 or (bk.bids and bk.asks and bk.summary(time.time()) is None)):
                        try:
                            snap = await asyncio.to_thread(_fetch_binance_depth_snapshot)
                            if snap and snap.get("bids") and snap.get("asks"):
                                bk.apply_snapshot(snap["bids"], snap["asks"], qty_scale=1.0)
                                snap_id = int(snap.get("lastUpdateId", 0) or 0)
                                last_resync_ts = time.time()
                        except Exception:
                            pass

                    raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
                    msg = json.loads(raw)
                    st = msg.get("stream", "")
                    dat = msg.get("data", {})
                    if "depth20" in st or "depth10" in st:
                        bk.apply_snapshot(dat.get("b", []), dat.get("a", []), qty_scale=1.0)
                    elif "@depth" in st:
                        u_end = int(dat.get("u", 0) or 0)
                        if u_end >= snap_id:
                            bk.apply_delta(dat.get("b", []), dat.get("a", []), qty_scale=1.0)
                    elif "aggTrade" in st:
                        q = float(dat.get("q", 0.0) or 0.0)
                        is_maker_buyer = bool(dat.get("m", False))
                        hub.record_trade(-q if is_maker_buyer else q)
                    elif "forceOrder" in st:
                        o = dat.get("o", {}) or {}
                        not_usd = float(o.get("q", 0.0) or 0.0) * float(o.get("p", 0.0) or 0.0)
                        is_short_liq = (str(o.get("S", "")).upper() == "BUY")
                        hub.record_liquidation(is_short_liq, not_usd)
        except Exception as e:
            print(f"[SIGINT BINANCE] reconnect in {backoff:.1f}s ({e})", file=sys.stderr, flush=True)
            await asyncio.sleep(backoff)
            backoff = min(20.0, backoff * 1.7)


async def _bybit_loop(hub: SigintSharedHub, stop_evt: threading.Event):
    bk = hub.books["bybit"]
    backoff = 1.0
    sub_msg = json.dumps({
        "op": "subscribe",
        "args": ["orderbook.200.BTCUSDT", "publicTrade.BTCUSDT", "allLiquidation.BTCUSDT"],
    })
    while not stop_evt.is_set():
        try:
            async with websockets.connect(BYBIT_WS_URL, ping_interval=None, open_timeout=8) as ws:
                await ws.send(sub_msg)
                backoff = 1.0
                last_ping = time.time()
                while not stop_evt.is_set():
                    if (time.time() - last_ping) >= 18.0:
                        await ws.send(json.dumps({"op": "ping"}))
                        last_ping = time.time()
                    raw = await asyncio.wait_for(ws.recv(), timeout=10.0)
                    msg = json.loads(raw)
                    topic = str(msg.get("topic", ""))
                    if not topic:
                        continue
                    dat = msg.get("data")
                    if topic.startswith("orderbook.") and isinstance(dat, dict):
                        if msg.get("type") == "snapshot":
                            bk.apply_snapshot(dat.get("b", []), dat.get("a", []), qty_scale=1.0)
                        else:
                            bk.apply_delta(dat.get("b", []), dat.get("a", []), qty_scale=1.0)
                    elif topic.startswith("publicTrade.") and isinstance(dat, list):
                        for tr in dat:
                            v = float(tr.get("v", 0.0) or 0.0)
                            s_up = str(tr.get("S", "")).upper()
                            hub.record_trade(v if s_up == "BUY" else -v)
                    elif topic.startswith("allLiquidation."):
                        items = dat if isinstance(dat, list) else ([dat] if isinstance(dat, dict) else [])
                        for lq in items:
                            not_usd = float(lq.get("v", 0.0) or 0.0) * float(lq.get("p", 0.0) or 0.0)
                            # Bybit allLiquidation "S" a kényszerzárás oldalát adja (Buy = long lezárva Sell-ként, v. fordítva -> tároljuk következetesen)
                            is_short_liq = (str(lq.get("S", "")).upper() == "BUY")
                            hub.record_liquidation(is_short_liq, not_usd)
        except asyncio.TimeoutError:
            continue
        except Exception as e:
            print(f"[SIGINT BYBIT] reconnect in {backoff:.1f}s ({e})", file=sys.stderr, flush=True)
            await asyncio.sleep(backoff)
            backoff = min(20.0, backoff * 1.7)


async def _okx_loop(hub: SigintSharedHub, stop_evt: threading.Event):
    bk = hub.books["okx"]
    backoff = 1.0
    sub_msg = json.dumps({
        "op": "subscribe",
        "args": [
            {"channel": "books", "instId": "BTC-USDT-SWAP"},
            {"channel": "trades", "instId": "BTC-USDT-SWAP"},
        ],
    })
    while not stop_evt.is_set():
        try:
            async with websockets.connect(OKX_WS_URL, ping_interval=None, open_timeout=8) as ws:
                await ws.send(sub_msg)
                backoff = 1.0
                last_ping = time.time()
                while not stop_evt.is_set():
                    if (time.time() - last_ping) >= 20.0:
                        await ws.send("ping")
                        last_ping = time.time()
                    raw = await asyncio.wait_for(ws.recv(), timeout=12.0)
                    if raw == "pong":
                        continue
                    msg = json.loads(raw)
                    arg = msg.get("arg", {}) or {}
                    ch = str(arg.get("channel", ""))
                    dat_list = msg.get("data") or []
                    if not dat_list:
                        continue
                    if ch == "books":
                        act = str(msg.get("action", "snapshot")).lower()
                        row = dat_list[0]
                        if act == "snapshot":
                            bk.apply_snapshot(row.get("bids", []), row.get("asks", []), qty_scale=OKX_CONTRACT_BTC)
                        else:
                            bk.apply_delta(row.get("bids", []), row.get("asks", []), qty_scale=OKX_CONTRACT_BTC)
                    elif ch == "trades":
                        for tr in dat_list:
                            sz_btc = float(tr.get("sz", 0.0) or 0.0) * OKX_CONTRACT_BTC
                            side = str(tr.get("side", "")).lower()
                            hub.record_trade(sz_btc if side == "buy" else -sz_btc)
        except asyncio.TimeoutError:
            continue
        except Exception as e:
            print(f"[SIGINT OKX] reconnect in {backoff:.1f}s ({e})", file=sys.stderr, flush=True)
            await asyncio.sleep(backoff)
            backoff = min(20.0, backoff * 1.7)


async def _emitter_loop(hub: SigintSharedHub, stop_evt: threading.Event):
    os.makedirs(os.path.dirname(STATE_OUT_JSON), exist_ok=True)
    os.makedirs(os.path.dirname(LEADLAG_OUT_JSONL), exist_ok=True)
    tmp_json = STATE_OUT_JSON + ".tmp"
    while not stop_evt.is_set():
        await asyncio.sleep(0.5)
        snap = hub.build_snapshot()
        try:
            with open(tmp_json, "w", encoding="utf-8") as f:
                json.dump(snap, f)
            os.replace(tmp_json, STATE_OUT_JSON)
        except Exception:
            pass
        if snap["exchanges_live"] >= 1 and snap["ic_mid"] > 0.0 and snap["ic_age_s"] <= 10.0:
            try:
                compact = {
                    k: snap[k]
                    for k in (
                        "ts", "exchanges_live", "futures_mid", "ic_bid", "ic_ask", "ic_mid",
                        "ic_spread", "basis_usd", "basis_delta_5s", "basis_dev_usd", "basis_stable",
                        "fut_ret_5s", "fut_ret_15s", "fut_ret_60s", "fut_ret_300s",
                        "obi_5", "obi_10", "obi_0_25", "obi_25_150", "obi_150_500", "obi_500_1200",
                        "deep_book_skew", "deep_bid_btc_500", "deep_ask_btc_500",
                        "wall_skew", "bid_wall_dist_usd", "ask_wall_dist_usd",
                        "whale_bid_dist_usd", "whale_bid_usd", "whale_ask_dist_usd", "whale_ask_usd",
                        "deep_wall_skew", "max_depth_usd", "depth_pull_delta",
                        "absorption_score", "spoof_pull_score",
                        "cvd_5s_btc", "cvd_15s_btc", "cvd_60s_btc",
                        "liq_net_30s_usd", "sigint_score",
                    )
                }
                with open(LEADLAG_OUT_JSONL, "a", encoding="utf-8") as f:
                    f.write(json.dumps(compact, separators=(",", ":")) + "\n")
            except Exception:
                pass


async def _async_main():
    hub = SigintSharedHub()
    hub.seed_from_jsonl()
    stop_evt = threading.Event()

    def _on_sig(*_):
        stop_evt.set()

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    t_zmq = threading.Thread(target=_zmq_ic_listener, args=(hub, stop_evt), daemon=True)
    t_zmq.start()
    print("🛰️ [NSA/SIGINT Deep-L2] 200-1000 szintű intézményi BTC Order Book + Abszorpció + ZMQ 5557 elindult.", flush=True)

    tasks = [
        asyncio.create_task(_binance_loop(hub, stop_evt)),
        asyncio.create_task(_bybit_loop(hub, stop_evt)),
        asyncio.create_task(_okx_loop(hub, stop_evt)),
        asyncio.create_task(_emitter_loop(hub, stop_evt)),
    ]
    while not stop_evt.is_set():
        await asyncio.sleep(0.5)
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


def main():
    asyncio.run(_async_main())


if __name__ == "__main__":
    main()
