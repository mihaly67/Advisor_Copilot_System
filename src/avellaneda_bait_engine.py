#!/usr/bin/env python3
"""
avellaneda_bait_engine.py
=========================
Kereszttudományi Tick-Szintű Taktikai Motor:
  1. Avellaneda-Stoikov (AS) Reservation Price & Inventory Skew:
     r(s, q) = s - q * gamma * sigma^2
  2. Pursuit-Evasion Time-to-Go (T_go) + Változó Késleltetés-Kompenzáció (RTT):
     Méri a Python -> ZMQ -> Bridge -> MT5 -> Bróker valós oda-vissza késleltetést (tau_RTT),
     és még becsapódás ELŐTT elrántja a csali pendinget (MODIFY), majd ellenkező irányba üt.
  3. Nettó Profit Cél (TotPL >= +$0.75): minden ciklus fő célja a pozitív nettó zárás.
"""

import logging
import math
import random
from collections import deque
from typing import Any

logger = logging.getLogger("ASBaitEngine")


class AvellanedaBaitEngine:
    def __init__(self, symbol: str = "BTCUSD", lot_size: float = 0.01):
        self.symbol = symbol.upper()
        self.is_btc = "BTC" in self.symbol
        self.is_eur = "EUR" in self.symbol or "GBP" in self.symbol
        self.is_xau = (not self.is_btc) and (not self.is_eur)
        self.lot_size = lot_size

        # Tick ring buffer: (timestamp, bid, ask) — BTC 7-12 tick/s mellett >=100s ablakhoz 1200 elem
        self.ticks: deque = deque(maxlen=1200)

        # Valós oda-vissza késleltetés (RTT) becslő (Python + ZMQ + MT5 + Bróker)
        self.ema_rtt: float = 0.25  # Induló konzervatív becslés: 250 ms
        self.rtt_samples: int = 0
        self.in_flight_mods: dict[
            int, tuple[float, float]
        ] = {}  # ticket -> (t_sent, target_price)

        # Avellaneda-Stoikov & Dinamikus Csali paraméterek
        self.gamma: float = 0.35 if self.is_btc else 0.50
        if self.is_btc:
            self.min_dist, self.bait_dist, self.pull_jump, self.safety_min_gap, self.max_pend_dist = 18.0, 16.0, 34.0, 9.5, 75.0
        elif self.is_eur:
            self.min_dist, self.bait_dist, self.pull_jump, self.safety_min_gap, self.max_pend_dist = 0.00025, 0.00022, 0.00045, 0.00015, 0.0012
        else:
            # XAUUSD szűk küzdőtér ($) távolságok ($0.07 spread mellett 10x = $0.75, ne üljön $4-re!)
            self.min_dist, self.bait_dist, self.pull_jump, self.safety_min_gap, self.max_pend_dist = 0.75, 0.90, 1.40, 0.70, 2.40

        # Időzítők (sub-second tick kontroll + anti-spam + kaotikus jitter)
        self.last_eval_ts: float = 0.0
        self._next_eval_interval: float = 0.11
        self.last_bait_ts: float = 0.0
        self.last_pull_ts: float = 0.0
        self._next_pull_cooldown: float = 0.85
        self.last_shuffle_ts: float = 0.0
        self._next_shuffle_interval: float = 6.50
        self.speed_mult: float = 1.0
        self.last_counter_ts: float = 0.0
        self.pull_count: int = 0
        self.cancel_count: int = 0
        self.shuffle_count: int = 0
        self.counter_count: int = 0
        self.pullback_count: int = 0
        self.spike_dir: int = 0
        self.spike_ts: float = 0.0
        self.last_pullback_ts: float = 0.0

        # Online RL / Twin PPO által állított paraméterek + ticket-szintű MODIFY anti-spam
        self.rl_arm: int = 1
        self.rl_pull_vel: float = 8.5 if self.is_btc else 0.55
        self.rl_inner_min: float = 10.0 if self.is_btc else 0.75
        self.rl_inner_max: float = 22.0 if self.is_btc else 1.45
        self.last_instant_ts: float = 0.0
        self.last_mod_ts_by_ticket: dict[int, float] = {}
        self.per_ticket_mod_cooldown: float = 8.5 if self.is_xau else (2.0 if self.is_btc else 6.0)

    def set_speed_mult(self, speed_mult: float):
        """Döntési & belépési sebesség-szorzó (UI 1..5 -> belső 2x..10x duplázott reakció)."""
        self.speed_mult = max(0.5, min(10.0, float(speed_mult) * 2.0))

    def set_rl_policy(
        self,
        pull_vel: float,
        inner_min: float,
        inner_max: float,
        arm: int = 1,
        max_dist: float = None,
        native_units: bool = False,
    ):
        self.rl_arm = int(arm)
        if self.is_btc or native_units:
            if self.is_xau:
                self.rl_pull_vel = max(0.25, float(pull_vel))
                self.rl_inner_min = max(0.65, float(inner_min))
                self.rl_inner_max = max(self.rl_inner_min + 0.30, float(inner_max))
                if max_dist is not None:
                    self.max_pend_dist = max(2.00, float(max_dist))
            else:
                self.rl_pull_vel = float(pull_vel)
                self.rl_inner_min = float(inner_min)
                self.rl_inner_max = float(inner_max)
                if max_dist is not None:
                    self.max_pend_dist = float(max_dist)
        elif not self.is_eur:
            # Régi BTC-s RL egységek fallback leképezése XAUUSD $0.75-$2.40 sávra
            self.rl_pull_vel = max(0.35, float(pull_vel) / 20.0)
            self.rl_inner_min = max(0.75, float(inner_min) / 20.0)
            self.rl_inner_max = max(self.rl_inner_min + 0.35, float(inner_max) / 22.0)
            if max_dist is not None:
                self.max_pend_dist = max(2.20, float(max_dist) / 25.0)

    def _stagger_target(
        self, raw_px: float, existing_same_side: list[float], upward: bool
    ) -> float:
        """Minimális távolság-jitter és lépcsőzés, hogy ne torlódjanak egy pontra a pendingek."""
        min_gap = 7.5 if self.is_btc else 0.35
        px = raw_px
        for _ in range(4):
            if all(abs(px - ep) >= min_gap for ep in existing_same_side):
                break
            nudge = (
                random.uniform(6.0, 14.0) if self.is_btc else random.uniform(0.25, 0.65)
            )
            px = px + nudge if upward else px - nudge
        return round(px, 2)

    def _is_in_near_cluster(self, px: float, same_side_prices: list[float], mid: float) -> bool:
        """Ha >=2 pending van egymás mellett az ár közelében, az szándékos felhalmozás — ne szórjuk szét!"""
        near_zone = 80.0 if self.is_btc else (0.0010 if self.is_eur else 2.20)
        cluster_rad = 50.0 if self.is_btc else (0.00060 if self.is_eur else 0.90)
        if abs(px - mid) > near_zone:
            return False
        neighbors = sum(1 for p in same_side_prices if abs(p - px) <= cluster_rad)
        return neighbors >= 2

    def _meaningful_move(self, old_px: float, new_px: float) -> bool:
        """Tiltja a felesleges mikromozgatást (XAUUSD-n min. $0.45 elmozdulás kell)."""
        min_delta = 15.0 if self.is_btc else (0.00030 if self.is_eur else 0.45)
        return abs(float(new_px) - float(old_px)) >= min_delta

    def _emit_modify(
        self,
        tk: int,
        old_px: float,
        new_px: float,
        now_ts: float,
        cmds: list[str],
        notes: list[str],
        note: str,
        dec: int = 2,
    ) -> bool:
        """Egységes MODIFY kibocsátó anti-spam és cooldown védelemmel."""
        if not self._meaningful_move(old_px, new_px):
            return False
        cmds.append(f"MODIFY|{tk}|{new_px:.{dec}f}")
        self.in_flight_mods[tk] = (now_ts, new_px)
        self.last_mod_ts_by_ticket[tk] = now_ts
        self.last_pull_ts = now_ts
        notes.append(note)
        return True

    def _park_in_reserve_pool(
        self,
        tk: int,
        kind: str,
        old_px: float,
        bid: float,
        ask: float,
        upper_prices: list[float],
        lower_prices: list[float],
        now_ts: float,
        cmds: list[str],
        notes: list[str],
        reason_tag: str,
    ) -> bool:
        """Ellenirányú / tartalék pending eltolása külső védősávba (XAUUSD-n 1.6-2.2$, feszes küzdőtérben!)."""
        pool_dist = 200.0 if self.is_btc else (0.0020 if self.is_eur else min(2.25, max(1.60, self.max_pend_dist * 0.78)))
        upward = kind in ("SELL_LIMIT", "BUY_STOP")
        cur_dist = (old_px - ask) if upward else (bid - old_px)
        if cur_dist >= pool_dist * 0.85:
            return False
        dec = 5 if self.is_eur else 2
        raw_px = (ask + pool_dist) if upward else (bid - pool_dist)
        same_side = upper_prices if upward else lower_prices
        far_px = self._stagger_target(
            raw_px,
            [p for p in same_side if abs(p - old_px) > 0.01],
            upward=upward,
        )
        if self._emit_modify(tk, old_px, far_px, now_ts, cmds, notes, f"POOL_{kind}#{tk}", dec=dec):
            self.pull_count += 1
            logger.info(
                f"📦 [KÜLSŐ PAJZS PARK] {kind} #{tk} ({old_px:.{dec}f} ➔ {far_px:.{dec}f}, táv≈{pool_dist:.2f}$) | {reason_tag}"
            )
            return True
        return False

    def record_tick(self, bid: float, ask: float, now_ts: float):
        self.ticks.append((now_ts, bid, ask))

    def update_rtt_from_pendings(self, pendings: list[dict[str, Any]], now_ts: float):
        """Méri a kiküldött MODIFY parancsok valós MT5 visszaigazolási idejét (tau_RTT)."""
        if not self.in_flight_mods:
            return
        pend_map = {int(o["ticket"]): float(o["price"]) for o in pendings}
        done = []
        for tk, (t_sent, target_p) in self.in_flight_mods.items():
            if tk not in pend_map:
                # Vagy törlődött/teljesült — töröljük az in-flight listából
                if now_ts - t_sent > 1.5:
                    done.append(tk)
                continue
            cur_p = pend_map[tk]
            if abs(cur_p - target_p) < (1.0 if self.is_btc else 0.05):
                rtt = max(0.03, min(1.5, now_ts - t_sent))
                self.ema_rtt = 0.70 * self.ema_rtt + 0.30 * rtt
                self.rtt_samples += 1
                done.append(tk)
            elif now_ts - t_sent > 2.5:
                done.append(tk)
        for tk in done:
            self.in_flight_mods.pop(tk, None)

    def get_safe_latency_sec(self) -> float:
        """Konzervatív késleltetési ablak: EMA(RTT) + 0.25s biztonsági puffer."""
        return min(1.0, self.ema_rtt + 0.25)

    def compute_micro_kinematics(self) -> tuple[float, float, float]:
        """
        Visszaadja a tick-szintű sebességet (v $/sec), gyorsulást és volatilitást (sigma).
        Pozitív v = felfelé száguld az algo; negatív v = lefelé száguld.
        """
        if len(self.ticks) < 4:
            return 0.0, 0.0, (12.0 if self.is_btc else 0.5)

        t_now, b_now, _ = self.ticks[-1]
        # Keressük meg a ~1.0-2.0 másodperccel ezelőtti ticket
        ref_t, ref_b = self.ticks[0][0], self.ticks[0][1]
        for t_i, b_i, _ in reversed(self.ticks):
            if t_now - t_i >= 0.8:
                ref_t, ref_b = t_i, b_i
                break

        dt = max(0.15, t_now - ref_t)
        v = (b_now - ref_b) / dt  # $/sec

        # Volatilitás az utolsó 25 tickből
        recent_bids = [x[1] for x in list(self.ticks)[-25:]]
        mean_b = sum(recent_bids) / len(recent_bids)
        var_b = sum((x - mean_b) ** 2 for x in recent_bids) / len(recent_bids)
        sigma = max(4.0 if self.is_btc else 0.2, math.sqrt(var_b))

        return v, dt, sigma

    def evaluate_tick(
        self,
        bid: float,
        ask: float,
        now_ts: float,
        live_positions: list[dict[str, Any]],
        live_pendings: list[dict[str, Any]],
        total_pl: float,
        local_bias: str = "NEUTRAL",
        has_ssl_sweep: bool = False,
        has_bsl_sweep: bool = False,
        rtt_vel_mult: float = 1.6,
        opp_skew_mult: float = 1.65,
        buy_pl: float = 0.0,
        sell_pl: float = 0.0,
        realized_bank: float = 0.0,
        pending_only: bool = False,
        min_safe_dist_override: float = 0.0,
    ) -> tuple[list[str], str]:
        """
        100 ms-os tick-szintű döntési motor:
          - Avellaneda-Stoikov készlet-eltolás (q = BUY - SELL)
          - Csali (Bait) figyelése -> T_go + tau_RTT alapján elrántás (Pull) -> Ellenütés (Counter)
        """
        self.record_tick(bid, ask, now_ts)
        self.update_rtt_from_pendings(live_pendings, now_ts)

        # Jitterelt kiértékelési ütem (~80-170 ms) a gépies ritmus elkerülésére
        if now_ts - self.last_eval_ts < self._next_eval_interval:
            return [], ""
        self.last_eval_ts = now_ts
        self._next_eval_interval = max(0.015, random.uniform(0.08, 0.17) / self.speed_mult)

        cmds: list[str] = []
        notes: list[str] = []
        cancelled_tickets: set[int] = set()

        mid = (bid + ask) / 2.0
        buys = [p for p in live_positions if p["type"] == "BUY"]
        sells = [p for p in live_positions if p["type"] == "SELL"]
        q = len(buys) - len(sells)  # Nettó készlet (Inventory Skew)

        v, dt, sigma = self.compute_micro_kinematics()
        tau_safe = self.get_safe_latency_sec()

        # 1. Avellaneda-Stoikov Reservation Price: r = mid - q * gamma * sigma
        # (Ha sok a BUY (q > 0), r lejjebb tolódik -> lefelé húzza a limiteket, hogy SELL-t adjon és csökkentse a BUY túlsúlyt!)
        skew_shift = max(
            -25.0 if self.is_btc else -1.0,
            min(25.0 if self.is_btc else 1.0, q * self.gamma * (sigma * 0.4)),
        )
        r_price = mid - skew_shift

        # 2. CSALI ELRÁNTÁS + ELLENÜTÉS + DINAMIKUS RTT VÉDŐPUFFER
        jitter_buf = (
            random.uniform(4.2, 8.8) if self.is_btc else (
                random.uniform(0.00006, 0.00014) if self.is_eur else random.uniform(0.18, 0.42)
            )
        )
        dyn_safe_gap = max(
            self.safety_min_gap,
            abs(v) * tau_safe * rtt_vel_mult + (ask - bid) * 1.5,
        )
        if pending_only:
            min_po_gap = 25.0 if self.is_btc else (0.00040 if self.is_eur else 2.50)
            dyn_safe_gap = max(dyn_safe_gap, min_po_gap, float(min_safe_dist_override or 0.0))
        trigger_dist = max(
            dyn_safe_gap * random.uniform(0.90, 1.25),
            abs(v) * tau_safe * rtt_vel_mult + jitter_buf,
        )
        upper_prices = [
            float(o["price"])
            for o in live_pendings
            if o["order_kind"] in ("SELL_LIMIT", "BUY_STOP")
        ]
        lower_prices = [
            float(o["price"])
            for o in live_pendings
            if o["order_kind"] in ("BUY_LIMIT", "SELL_STOP")
        ]

        for pend in live_pendings:
            tk = int(pend["ticket"])
            kind = pend["order_kind"]
            px = float(pend["price"])

            # Ne nyúljunk olyan tickethez, ami épp in-flight MODIFY vagy per-ticket cooldown alatt van
            if tk in self.in_flight_mods:
                continue
            if now_ts - self.last_mod_ts_by_ticket.get(tk, 0.0) < self.per_ticket_mod_cooldown:
                continue
            if now_ts - self.last_pull_ts < self._next_pull_cooldown:
                continue

            # 2a-bis. Rossz irányú belépők (pendingek): SOHA nem töröljük, hanem a 20$-os tartalék kupacba parkoljuk!
            # Ha a pending szándékos közeli kupacban (>=2 db) van, NEM nyúlunk hozzá!
            same_side_px = upper_prices if kind in ("SELL_LIMIT", "BUY_STOP") else lower_prices
            if self._is_in_near_cluster(px, same_side_px, mid):
                continue

            opp_min = dyn_safe_gap * opp_skew_mult
            dec = 5 if self.is_eur else 2
            if local_bias == "BULLISH" and kind in ("SELL_LIMIT", "SELL_STOP"):
                if kind == "SELL_STOP" and len(buys) > len(sells) and buy_pl <= -2.0:
                    continue
                if abs(px - mid) < dyn_safe_gap * 1.25 or sell_pl < -0.35:
                    if self._park_in_reserve_pool(
                        tk, kind, px, bid, ask, upper_prices, lower_prices, now_ts, cmds, notes,
                        f"BULLISH,sell_pl=${sell_pl:+.2f}"
                    ):
                        self.last_pull_ts = now_ts
                        break
                if abs(px - mid) < opp_min:
                    far_gap = max(opp_min * 1.2, dyn_safe_gap * 1.8) if pending_only else opp_min * 1.2
                    far_px = self._stagger_target(
                        (ask + far_gap) if kind == "SELL_LIMIT" else (bid - far_gap),
                        upper_prices if kind == "SELL_LIMIT" else lower_prices,
                        upward=(kind == "SELL_LIMIT"),
                    )
                    if self._emit_modify(tk, px, far_px, now_ts, cmds, notes, f"TREND_SKEW_PULL_{kind}#{tk}", dec=dec):
                        self.pull_count += 1
                        break
            if local_bias == "BEARISH" and kind in ("BUY_LIMIT", "BUY_STOP"):
                if kind == "BUY_STOP" and len(sells) > len(buys) and sell_pl <= -2.0:
                    continue
                if abs(px - mid) < dyn_safe_gap * 1.25 or buy_pl < -0.35:
                    if self._park_in_reserve_pool(
                        tk, kind, px, bid, ask, upper_prices, lower_prices, now_ts, cmds, notes,
                        f"BEARISH,buy_pl=${buy_pl:+.2f}"
                    ):
                        break
                if abs(px - mid) < opp_min:
                    far_gap = max(opp_min * 1.2, dyn_safe_gap * 1.8) if pending_only else opp_min * 1.2
                    far_px = self._stagger_target(
                        (bid - far_gap) if kind == "BUY_LIMIT" else (ask + far_gap),
                        lower_prices if kind == "BUY_LIMIT" else upper_prices,
                        upward=(kind == "BUY_STOP"),
                    )
                    if self._emit_modify(tk, px, far_px, now_ts, cmds, notes, f"TREND_SKEW_PULL_{kind}#{tk}", dec=dec):
                        self.pull_count += 1
                        break

            # 2a. Lassú csorgás elleni védelem: ha egy oldal már túlterhelt (>= 4 pozíció) és közeli pending van,
            # sebességtől függetlenül kijjebb húzzuk (XAUUSD-n 2.5-3.5$ sávba, ne 28-58$-ra!)
            prox_limit = 6.5 if self.is_btc else 0.90
            sb_min_gap = 0.5 if self.is_btc else 0.15
            sb_far_lo, sb_far_hi = (28.0, 58.0) if self.is_btc else (1.45, 2.20)
            if (
                kind in ("BUY_LIMIT", "SELL_STOP")
                and len(buys) >= 4
                and sb_min_gap < (bid - px) <= prox_limit
            ):
                new_px = self._stagger_target(
                    bid - random.uniform(sb_far_lo, sb_far_hi),
                    [p for p in lower_prices if abs(p - px) > 0.01],
                    upward=False,
                )
                if self._emit_modify(tk, px, new_px, now_ts, cmds, notes, f"SLOWBLEED_PULL_{kind}#{tk}", dec=dec):
                    self._next_pull_cooldown = max(
                        0.65, tau_safe * random.uniform(0.95, 1.40)
                    )
                    self.pull_count += 1
                    logger.info(
                        f"🛡️ [LASSÚ CSORGÁS VÉDŐ #{self.pull_count}] {kind} #{tk} elhúzva {px:.2f} ➔ {new_px:.2f} (BUY={len(buys)}db, táv={bid - px:.2f}$)"
                    )
                    break
            if (
                kind in ("SELL_LIMIT", "BUY_STOP")
                and len(sells) >= 4
                and sb_min_gap < (px - ask) <= prox_limit
            ):
                new_px = self._stagger_target(
                    ask + random.uniform(sb_far_lo, sb_far_hi),
                    [p for p in upper_prices if abs(p - px) > 0.01],
                    upward=True,
                )
                if self._emit_modify(tk, px, new_px, now_ts, cmds, notes, f"SLOWBLEED_PULL_{kind}#{tk}", dec=dec):
                    self._next_pull_cooldown = max(
                        0.65, tau_safe * random.uniform(0.95, 1.40)
                    )
                    self.pull_count += 1
                    logger.info(
                        f"🛡️ [LASSÚ CSORGÁS VÉDŐ #{self.pull_count}] {kind} #{tk} elhúzva {px:.2f} ➔ {new_px:.2f} (SELL={len(sells)}db, táv={px - ask:.2f}$)"
                    )
                    break

            # Ha felfelé rohan az algo (v > rl_pull_vel $/sec) és közel van egy felső SELL_LIMIT / BUY_STOP csalihoz:
            pull_v_thr = self.rl_pull_vel if self.is_btc else max(0.35, self.rl_pull_vel)
            min_pull_dist = 1.0 if self.is_btc else 0.35
            if v > pull_v_thr and kind in (
                "SELL_LIMIT",
                "BUY_STOP",
            ):
                dist = px - ask
                if min_pull_dist < dist <= trigger_dist:
                    vel_boost = min(28.0 if self.is_btc else 1.10, abs(v) * 0.25)
                    dyn_jump = (self.pull_jump + vel_boost) * random.uniform(0.85, 1.20)
                    raw_px = ask + dyn_jump
                    new_px = self._stagger_target(
                        raw_px,
                        [p for p in upper_prices if abs(p - px) > 0.01],
                        upward=True,
                    )
                    if self._emit_modify(
                        tk, px, new_px, now_ts, cmds, notes,
                        f"PULL_{kind}#{tk}({px:.2f}->{new_px:.2f},v={v:+.2f},rtt={tau_safe:.2f}s)",
                        dec=dec,
                    ):
                        self._next_pull_cooldown = max(
                            0.65, tau_safe * random.uniform(0.95, 1.45)
                        )
                        self.pull_count += 1
                        logger.info(
                            f"🎣 [CSALI ELRÁNTÁS #{self.pull_count}] {kind} #{tk} elrántva {px:.2f} ➔ {new_px:.2f} "
                            f"(v={v:+.2f}$/s, dist={dist:.2f}$, tau_safe={tau_safe:.2f}s)"
                        )
                        if (not pending_only) and len(live_positions) < 8 and (
                            now_ts - self.last_counter_ts >= random.uniform(5.2, 8.5)
                        ):
                            if has_bsl_sweep and len(sells) < 5:
                                cmds.append(f"MARKET_SELL|{self.lot_size:.2f}")
                                self.last_counter_ts = now_ts
                                self.counter_count += 1
                                notes.append("COUNTER_SELL")
                                logger.info(
                                    f"⚡ [CSŐBEHÚZÁS] BSL_SWEEP csali-elrántás után éles MARKET_SELL ({self.lot_size:.2f})!"
                                )
                        break

            # Ha lefelé rohan az algo (v < -pull_v_thr $/sec) és közel van egy alsó BUY_LIMIT / SELL_STOP csalihoz:
            elif v < -pull_v_thr and kind in (
                "BUY_LIMIT",
                "SELL_STOP",
            ):
                dist = bid - px
                if min_pull_dist < dist <= trigger_dist:
                    vel_boost = min(28.0 if self.is_btc else 1.10, abs(v) * 0.25)
                    dyn_jump = (self.pull_jump + vel_boost) * random.uniform(0.85, 1.20)
                    raw_px = bid - dyn_jump
                    new_px = self._stagger_target(
                        raw_px,
                        [p for p in lower_prices if abs(p - px) > 0.01],
                        upward=False,
                    )
                    if self._emit_modify(
                        tk, px, new_px, now_ts, cmds, notes,
                        f"PULL_{kind}#{tk}({px:.2f}->{new_px:.2f},v={v:+.2f},rtt={tau_safe:.2f}s)",
                        dec=dec,
                    ):
                        self._next_pull_cooldown = max(
                            0.65, tau_safe * random.uniform(0.95, 1.45)
                        )
                        self.pull_count += 1
                        logger.info(
                            f"🎣 [CSALI ELRÁNTÁS #{self.pull_count}] {kind} #{tk} elrántva {px:.2f} ➔ {new_px:.2f} "
                            f"(v={v:+.2f}$/s, dist={dist:.2f}$, tau_safe={tau_safe:.2f}s)"
                        )
                        if (not pending_only) and len(live_positions) < 8 and (
                            now_ts - self.last_counter_ts >= random.uniform(5.2, 8.5)
                        ):
                            if has_ssl_sweep and len(buys) < 5:
                                cmds.append(f"MARKET_BUY|{self.lot_size:.2f}")
                                self.last_counter_ts = now_ts
                                self.counter_count += 1
                                notes.append("COUNTER_BUY")
                                logger.info(
                                    f"⚡ [CSŐBEHÚZÁS] SSL_SWEEP csali-elrántás után éles MARKET_BUY ({self.lot_size:.2f})!"
                                )
                        break

        # 3. REAKTÍV MOZGATÁS & TÚL TÁVOLI PENDING VISSZAHÚZÁS (anti-spam cooldownnal)
        if live_pendings and (
            now_ts - self.last_shuffle_ts >= self._next_shuffle_interval
        ):
            self.last_shuffle_ts = now_ts
            self._next_shuffle_interval = max(
                1.5 if self.is_btc else 8.0,
                random.uniform(4.5, 12.0) / (self.speed_mult if self.is_btc else min(2.0, self.speed_mult)),
            )
            eligible = [
                o for o in live_pendings
                if int(o["ticket"]) not in self.in_flight_mods
                and int(o["ticket"]) not in cancelled_tickets
                and (now_ts - self.last_mod_ts_by_ticket.get(int(o["ticket"]), 0.0) >= self.per_ticket_mod_cooldown)
            ]
            if eligible:
                over_limit = []
                over_thr = self.max_pend_dist * (1.0 if self.is_btc else 1.25)
                for o in eligible:
                    opx = float(o["price"])
                    okind = o["order_kind"]
                    odist = (
                        (opx - ask)
                        if okind in ("SELL_LIMIT", "BUY_STOP")
                        else (bid - opx)
                    )
                    # BTC tartalék kupac (~200$) védve van a ping-pong visszahúzástól
                    if self.is_btc and abs(odist - 200.0) <= 50.0:
                        continue
                    if odist > over_thr:
                        over_limit.append((o, odist))

                if over_limit:
                    target_o, odist = random.choice(over_limit)
                    tk = int(target_o["ticket"])
                    kind = target_o["order_kind"]
                    old_px_o = float(target_o["price"])
                    if self.is_btc and random.random() < 0.35:
                        self._park_in_reserve_pool(
                            tk, kind, old_px_o, bid, ask, upper_prices, lower_prices, now_ts, cmds, notes,
                            f"OVER_LIMIT({odist:.1f}$)"
                        )
                    else:
                        new_d = (
                            random.uniform(max(25.0, float(min_safe_dist_override or 0.0)), 62.0)
                            if self.is_btc
                            else random.uniform(
                                max(1.40, float(min_safe_dist_override or 0.0)) if pending_only else max(0.70, self.rl_inner_min),
                                max(2.20, float(min_safe_dist_override or 0.0) * 1.4) if pending_only else min(self.max_pend_dist * 0.78, 1.95),
                            )
                        )
                        raw_px = (
                            (ask + new_d)
                            if kind in ("SELL_LIMIT", "BUY_STOP")
                            else (bid - new_d)
                        )
                        upward = kind in ("SELL_LIMIT", "BUY_STOP")
                        same_side = upper_prices if upward else lower_prices
                        new_px = self._stagger_target(
                            raw_px,
                            [p for p in same_side if abs(p - old_px_o) > 0.01],
                            upward=upward,
                        )
                        if self._emit_modify(tk, old_px_o, new_px, now_ts, cmds, notes, f"PULLBACK_{kind}#{tk}->{new_px:.2f}", dec=5 if self.is_eur else 2):
                            self.shuffle_count += 1
                            logger.info(
                                f"🔀 [REAKTÍV MOZGATÁS #{self.shuffle_count}] Távoli {kind} #{tk} visszahúzva ({odist:.2f}$ ➔ {new_d:.2f}$): {new_px:.2f}"
                            )
                else:
                    non_cluster = [
                        o for o in eligible
                        if not self._is_in_near_cluster(
                            float(o["price"]),
                            upper_prices if o["order_kind"] in ("SELL_LIMIT", "BUY_STOP") else lower_prices,
                            mid,
                        )
                    ]
                    if non_cluster:
                        target_o = random.choice(non_cluster)
                        tk = int(target_o["ticket"])
                        kind = target_o["order_kind"]
                        old_px = float(target_o["price"])
                        same_side_cnt = sum(
                            1
                            for o in live_pendings
                            if (o["order_kind"] in ("SELL_LIMIT", "BUY_STOP"))
                            == (kind in ("SELL_LIMIT", "BUY_STOP"))
                        )
                        can_pool = self.is_btc and same_side_cnt >= 2
                        if can_pool and random.random() < (
                            0.45 if len(live_pendings) > 8 else 0.22
                        ):
                            self._park_in_reserve_pool(
                                tk, kind, old_px, bid, ask, upper_prices, lower_prices, now_ts, cmds, notes,
                                "ritmus-parkolás"
                            )
                        else:
                            upward = kind in ("SELL_LIMIT", "BUY_STOP")
                            same_side_dists = [
                                (
                                    (float(o["price"]) - ask)
                                    if upward
                                    else (bid - float(o["price"]))
                                )
                                for o in live_pendings
                                if (o["order_kind"] in ("SELL_LIMIT", "BUY_STOP")) == upward
                            ]
                            has_inner_pin = any(
                                d <= (26.0 if self.is_btc else 1.45) for d in same_side_dists
                            )
                            if not has_inner_pin:
                                new_d = (
                                    random.uniform(self.rl_inner_min, self.rl_inner_max)
                                    if self.is_btc
                                    else random.uniform(max(0.70, self.rl_inner_min), max(1.20, self.rl_inner_max))
                                )
                            elif self.is_btc:
                                cap = self.max_pend_dist
                                band = random.random()
                                if band < 0.35:
                                    new_d = random.uniform(self.rl_inner_min, min(cap * 0.45, 28.0))
                                elif band < 0.75:
                                    new_d = random.uniform(min(cap * 0.40, 22.0), min(cap * 0.75, 48.0))
                                else:
                                    new_d = random.uniform(min(cap * 0.65, 36.0), max(min(cap * 0.96, 72.0), 18.0))
                            else:
                                # XAUUSD: feszes külső réteg ($1.25 - $2.20)
                                new_d = random.uniform(max(1.25, self.rl_inner_max * 0.90), min(self.max_pend_dist * 0.90, 2.25))
                            if pending_only:
                                new_d = max(new_d, dyn_safe_gap)
                            raw_px = (ask + new_d) if upward else (bid - new_d)
                            same_side = upper_prices if upward else lower_prices
                            new_px = self._stagger_target(
                                raw_px,
                                [p for p in same_side if abs(p - old_px) > 0.01],
                                upward=upward,
                            )
                            if upward and (new_px - ask) > self.max_pend_dist:
                                new_px = round(ask + self.max_pend_dist * random.uniform(0.78, 0.96), 5 if self.is_eur else 2)
                            elif (not upward) and (bid - new_px) > self.max_pend_dist:
                                new_px = round(bid - self.max_pend_dist * random.uniform(0.78, 0.96), 5 if self.is_eur else 2)
                            if self._emit_modify(tk, old_px, new_px, now_ts, cmds, notes, f"SHUFFLE_{kind}#{tk}->{new_px:.2f}", dec=5 if self.is_eur else 2):
                                self.shuffle_count += 1
                                logger.info(
                                    f"🔀 [REAKTÍV MOZGATÁS #{self.shuffle_count}] {kind} #{tk} átdobva {old_px:.2f} ➔ {new_px:.2f} (táv≈{new_d:.2f}$)"
                                )

        # 4b. HIRTÉLEN KITÖRÉS + VISSZAHÚZÓDÁS (SPIKE PULLBACK) AZONNALI BELÉPÉS
        spike_v_thr = 18.0 if self.is_btc else (0.00040 if self.is_eur else 0.85)
        if (not pending_only) and self.spike_dir != 0:
            if now_ts - self.spike_ts > 12.0:
                self.spike_dir = 0
            else:
                pb_cd = (
                    max(4.0, 9.0 / max(1.0, self.speed_mult))
                    if self.is_btc
                    else max(12.0, 18.0 / max(1.0, self.speed_mult * 0.5))
                )
                is_pullback_down = (self.spike_dir == 1 and v <= -0.30 * spike_v_thr)
                is_pullback_up = (self.spike_dir == -1 and v >= 0.30 * spike_v_thr)
                if (is_pullback_down or is_pullback_up) and (now_ts - self.last_pullback_ts >= pb_cd) and len(live_positions) < 10:
                    pb_side = "SELL" if is_pullback_down else "BUY"
                    # Oldal-korlát: egy oldalra ne halmozzon fel 3+ pozíciót vagy >=2 túlsúlyt
                    side_blocked = (
                        (pb_side == "BUY" and (len(buys) >= 3 or len(buys) - len(sells) >= 2))
                        or (pb_side == "SELL" and (len(sells) >= 3 or len(sells) - len(buys) >= 2))
                    )
                    # Irány-védelem: ellentrendbe csak extrém (1.5x) spike visszahúzódásnál lépünk be
                    allow_pb = (not side_blocked) and (
                        local_bias == "NEUTRAL"
                        or (pb_side == "BUY" and local_bias == "BULLISH")
                        or (pb_side == "SELL" and local_bias == "BEARISH")
                        or abs(v) >= 1.5 * spike_v_thr
                    )
                    if allow_pb:
                        cmds.append(f"MARKET_{pb_side}|{self.lot_size:.2f}")
                        self.last_pullback_ts = now_ts
                        self.pullback_count += 1
                        self.spike_dir = 0
                        notes.append(f"SPIKE_PULLBACK_{pb_side}")
                        logger.info(f"🪃 [KITÖRÉS VISSZAHÚZÓDÁS #{self.pullback_count}] Azonnali MARKET_{pb_side} (v={v:+.3f}, bias={local_bias})")
        if self.spike_dir == 0 and abs(v) >= spike_v_thr:
            self.spike_dir = 1 if v > 0 else -1
            self.spike_ts = now_ts

        # 4. SZABAD KÉZ — IRÁNYTUDATOS INSTANT MARKET BELÉPÉS (SOHA nem nyit ellentrendbe vakon!)
        _inst_floor = 6.0 if self.is_btc else 12.0
        inst_cd = max(_inst_floor, random.uniform(14.0, 24.0) / max(1.0, self.speed_mult * 0.5))
        if (not pending_only) and self.rl_arm in (0, 1) and len(live_positions) < 10 and (now_ts - self.last_instant_ts >= inst_cd):
            instant_side = None
            reason = ""
            allow_buy = (local_bias != "BEARISH")
            allow_sell = (local_bias != "BULLISH")
            if len(sells) - len(buys) >= 2 and len(buys) < 4 and allow_buy:
                instant_side = "BUY"
                reason = f"INSTANT_BALANCE(S:{len(sells)}>B:{len(buys)},bias={local_bias})"
            elif len(buys) - len(sells) >= 2 and len(sells) < 4 and allow_sell:
                instant_side = "SELL"
                reason = f"INSTANT_BALANCE(B:{len(buys)}>S:{len(sells)},bias={local_bias})"
            elif self.rl_arm in (0, 1):
                _sw_rej_v = 2.0 if self.is_btc else (0.00008 if self.is_eur else 0.08)
                if has_ssl_sweep and v >= _sw_rej_v and len(buys) <= len(sells) and len(buys) < 5 and allow_buy:
                    instant_side = "BUY"
                    reason = "INSTANT_SSL_STRIKE"
                elif has_bsl_sweep and v <= -_sw_rej_v and len(sells) <= len(buys) and len(sells) < 5 and allow_sell:
                    instant_side = "SELL"
                    reason = "INSTANT_BSL_STRIKE"
                elif v > (5.5 if self.is_btc else 0.30) and len(buys) <= len(sells) and len(buys) < 5 and allow_buy:
                    instant_side = "BUY"
                    reason = f"INSTANT_MOMENTUM(v={v:+.2f})"
                elif v < (-5.5 if self.is_btc else -0.30) and len(sells) <= len(buys) and len(sells) < 5 and allow_sell:
                    instant_side = "SELL"
                    reason = f"INSTANT_MOMENTUM(v={v:+.2f})"
                elif (
                    local_bias == "BULLISH"
                    and len(buys) <= len(sells)
                    and len(buys) < 3
                    and len(live_positions) < 5
                    and (self.is_btc or len(sells) > len(buys) or v >= 0.05)
                ):
                    instant_side = "BUY"
                    reason = f"INSTANT_TREND_BREAK(BULLISH,B={len(buys)},S={len(sells)})"
                elif (
                    local_bias == "BEARISH"
                    and len(sells) <= len(buys)
                    and len(sells) < 3
                    and len(live_positions) < 5
                    and (self.is_btc or len(buys) > len(sells) or v <= -0.05)
                ):
                    instant_side = "SELL"
                    reason = f"INSTANT_TREND_BREAK(BEARISH,B={len(buys)},S={len(sells)})"

            if instant_side:
                cmds.append(f"MARKET_{instant_side}|{self.lot_size:.2f}")
                self.last_instant_ts = now_ts
                self.counter_count += 1
                notes.append(reason)
                logger.info(f"⚡ [INSTANT BELÉPÉS #{self.counter_count}] Arm:{self.rl_arm} → MARKET_{instant_side} ({self.lot_size:.2f}) | {reason}")

        return cmds, ";".join(notes)
