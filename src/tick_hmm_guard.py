#!/usr/bin/env python3
"""
Tick-Event HMM & Mikro-Rezdülés / Bróker-Blokk Vészfék (Copilot Live Guard).

Valós BTCUSD tick-csoport (N=25 tick) empirikus tanulságaira építve:
- Irányított Tick-Burst (ER >= 0.60, >= 3 sigma): 62.6% visszafordulás +1..+3 csoporton belül -> azonnali burst cooldown.
- Ping-Pong Sweep (ER < 0.25, nagy range): +32% várható volatilitás -> új grid tiltás.
- Spread-Ugrás (> med + 3*MAD): +34% várható volatilitás -> azonnali fék.
- Tick-Fagyás / Kapcsolatvesztés (gap > 10s) vagy bróker zárás-blokk -> bank-égetés és vak nyitás tiltása.
"""
from collections import deque
from typing import Dict, Iterable, Tuple
import numpy as np


class TickHMMGuard:
    """Könnyűsúlyú (<0.1ms) tick-csoport HMM és bróker-blokk vészfék."""

    def __init__(self, symbol: str = "BTCUSD", cluster_size: int = 25, max_cluster_sec: float = 8.0):
        self.symbol = symbol.upper()
        self.is_btc = "BTC" in self.symbol
        self.is_xau = ("XAU" in self.symbol) or ("GOLD" in self.symbol)
        self.cluster_size = int(cluster_size)
        self.max_cluster_sec = float(max_cluster_sec)
        # XAUUSD-n az M1 HMM nem fagyasztja le a belépést 60s-ra (csak naplózza), és a spread/pingpong vészfék a 104.7M tick profilhoz igazodik
        self.enforce_m1_hmm = bool(self.is_btc)

        self._cur_ticks: list = []  # [(ts, bid, ask), ...]
        self._last_ts: float = 0.0
        self._last_bid: float = 0.0

        # Gördülő bázisok (utolsó 120 tick-csoport)
        self._hist_rng = deque(maxlen=120)
        self._hist_net = deque(maxlen=120)
        self._hist_spr = deque(maxlen=120)
        self._hist_tick_jump = deque(maxlen=250)

        # Állapotok és fék-időzítők
        self.state: str = "QUIET"
        self.last_event_reason: str = ""
        self.burst_dir: int = 0  # +1 fel, -1 le
        self.burst_until: float = 0.0
        self.freeze_until: float = 0.0
        self.frozen_until: float = 0.0
        self.m1_emergency_until: float = 0.0

        # Bróker zárás-blokk követés
        self._close_attempts: Dict[int, float] = {}
        self._close_blocked_until: Dict[int, float] = {}

    @staticmethod
    def _med_mad(vals: Iterable[float], floor: float = 1e-4) -> Tuple[float, float]:
        arr = np.asarray(list(vals), dtype=np.float64)
        if len(arr) < 5:
            return (float(np.median(arr)) if len(arr) else 0.0), floor
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med))) * 1.4826
        return med, max(mad, floor)

    def on_tick(self, bid: float, ask: float, now_ts: float) -> str:
        """Minden beérkező ticken (<0.1ms) frissíti a tick-csoportot és a vészfékeket."""
        if bid <= 0 or ask <= 0:
            return self.state

        spr = max(0.0, ask - bid)
        if self._last_ts > 0:
            gap = max(0.0, now_ts - self._last_ts)
            d_bid = bid - self._last_bid
            self._hist_tick_jump.append(abs(d_bid))

            # 1. Tick-fagyás / kapcsolat-akadás detektálás
            if gap >= 10.0:
                self.state = "FROZEN_ILLIQUID"
                self.frozen_until = max(self.frozen_until, now_ts + 10.0)
                self.last_event_reason = f"TICK_GAP={gap:.1f}s"

            # 2. Azonnali 1-tickes sokk-védelem (pl. BTC +/-45$, XAUUSD +/-2.00$)
            if len(self._hist_tick_jump) >= 20:
                med_j, mad_j = self._med_mad(self._hist_tick_jump, floor=1.0 if self.is_btc else 0.05)
                shock_thr = max(med_j + (4.5 if self.is_btc else 5.0) * mad_j, 45.0 if self.is_btc else 2.0)
                if abs(d_bid) >= shock_thr:
                    self.state = "IMPULSE_BURST"
                    self.burst_dir = 1 if d_bid > 0 else -1
                    self.burst_until = max(self.burst_until, now_ts + (6.0 if self.is_btc else 4.0))
                    self.last_event_reason = f"TICK_SHOCK={d_bid:+.2f}$"

        # 3. Azonnali spread-ugrás detektálás (XAUUSD p99=$0.26 -> csak >= $0.45 valódi spread-sokk tilt!)
        if len(self._hist_spr) >= 10:
            med_s, mad_s = self._med_mad(self._hist_spr, floor=0.5 if self.is_btc else 0.03)
            spr_thr = max(med_s + 3.0 * mad_s, med_s * 1.8) if self.is_btc else max(med_s + 5.0 * mad_s, 0.65)
            if spr > spr_thr:
                self.state = "SPREAD_JUMP"
                self.freeze_until = max(self.freeze_until, now_ts + (15.0 if self.is_btc else 5.0))
                self.last_event_reason = f"SPREAD={spr:.2f}>thr({spr_thr:.2f})"

        self._last_ts = now_ts
        self._last_bid = bid
        self._cur_ticks.append((now_ts, bid, ask))

        # Ha lezárult egy N-tickes csoport (vagy eltelt max_cluster_sec)
        if len(self._cur_ticks) >= self.cluster_size or (
            len(self._cur_ticks) >= 4 and (now_ts - self._cur_ticks[0][0]) >= self.max_cluster_sec
        ):
            self._finalize_cluster(now_ts)

        return self.state

    def _finalize_cluster(self, now_ts: float) -> None:
        ts_arr = np.array([x[0] for x in self._cur_ticks], dtype=np.float64)
        b_arr = np.array([x[1] for x in self._cur_ticks], dtype=np.float64)
        sp_arr = np.array([max(0.0, x[2] - x[1]) for x in self._cur_ticks], dtype=np.float64)
        self._cur_ticks.clear()

        dur = max(0.05, float(ts_arr[-1] - ts_arr[0]))
        db = np.diff(b_arr)
        net = float(b_arr[-1] - b_arr[0])
        path = float(np.sum(np.abs(db)))
        rng = float(np.max(b_arr) - np.min(b_arr))
        eff = abs(net) / max(path, 1e-6)
        spr_max = float(np.max(sp_arr))

        self._hist_rng.append(rng)
        self._hist_net.append(abs(net))
        self._hist_spr.append(float(np.mean(sp_arr)))

        if len(self._hist_rng) < 12:
            self.state = "QUIET"
            return

        med_r, mad_r = self._med_mad(self._hist_rng, floor=2.0 if self.is_btc else 0.12)
        med_n, mad_n = self._med_mad(self._hist_net, floor=1.5 if self.is_btc else 0.10)
        med_s, mad_s = self._med_mad(self._hist_spr, floor=0.5 if self.is_btc else 0.03)

        big_rng = rng >= max(med_r + (3.0 if self.is_btc else 4.5) * mad_r, 15.0 if self.is_btc else 2.50)
        big_net = abs(net) >= max(med_n + (3.0 if self.is_btc else 4.0) * mad_n, 12.0 if self.is_btc else 1.50)
        cl_spr_thr = max(med_s + 3.0 * mad_s, med_s * 1.8) if self.is_btc else max(med_s + 5.0 * mad_s, 0.65)

        if spr_max > cl_spr_thr:
            self.state = "SPREAD_JUMP"
            self.freeze_until = max(self.freeze_until, now_ts + (15.0 if self.is_btc else 5.0))
            self.last_event_reason = f"CL_SPREAD={spr_max:.2f}"
        elif big_rng and eff < (0.25 if self.is_btc else 0.22):
            self.state = "PINGPONG_SWEEP"
            self.freeze_until = max(self.freeze_until, now_ts + (15.0 if self.is_btc else 8.0))
            self.last_event_reason = f"PINGPONG rng={rng:.2f}$ ER={eff:.2f}"
        elif big_net and eff >= 0.60:
            self.state = "IMPULSE_BURST"
            self.burst_dir = 1 if net > 0 else -1
            self.burst_until = max(self.burst_until, now_ts + 4.0)
            self.last_event_reason = f"BURST net={net:+.2f}$ dur={dur:.1f}s ER={eff:.2f}"
        elif rng >= med_r + 1.8 * mad_r:
            self.state = "MICRO_TREMOR"
            self.last_event_reason = f"TREMOR rng={rng:.2f}$"
        else:
            self.state = "QUIET"

    def update_m1_hmm(self, hmm_dict: dict, now_ts: float) -> Tuple[bool, str]:
        """M1 HMM vészhelyzeti feltételek (Surprise, dq_speed, is_interrupted, rare_trans)."""
        if not hmm_dict:
            return (now_ts < self.m1_emergency_until), ""
        surp = float(hmm_dict.get("surprise", 0.0))
        dq = float(hmm_dict.get("dq_speed", 0.0))
        interr = bool(hmm_dict.get("is_interrupted", False))
        rare = bool(hmm_dict.get("rare_trans", False))
        level = str(hmm_dict.get("level", "normal")).lower()
        kl = float(hmm_dict.get("kl_div", 0.0))

        reasons = []
        if surp >= 1.08:
            reasons.append(f"Surp={surp:.2f}")
        if dq >= 0.70:
            reasons.append(f"dq={dq:.2f}")
        if interr:
            reasons.append("INTERRUPTED")
        if rare:
            reasons.append("RARE_TRANS")
        if level == "critical":
            reasons.append("CRITICAL")
        if kl >= 2.55:
            reasons.append(f"KL={kl:.2f}")

        if not self.enforce_m1_hmm:
            return False, "+".join(reasons) if reasons else ""
        if reasons:
            self.m1_emergency_until = max(self.m1_emergency_until, now_ts + 60.0)
            return True, "+".join(reasons)
        if now_ts < self.m1_emergency_until:
            if dq < 0.15 and surp < 0.54:
                self.m1_emergency_until = 0.0
                return False, ""
            return True, "M1_COOLDOWN"
        return False, ""

    def should_block_new_entries(self, now_ts: float, hmm_dict: dict = None) -> Tuple[bool, str]:
        """Eldönti, hogy tick- vagy M1-HMM vészhelyzet miatt tiltandó-e az új grid/piaci nyitás."""
        m1_em, m1_rsn = self.update_m1_hmm(hmm_dict or {}, now_ts)
        if now_ts < self.frozen_until:
            return True, f"TICK_FROZEN({self.last_event_reason})"
        if now_ts < self.freeze_until:
            return True, f"TICK_{self.state}({self.last_event_reason})"
        if now_ts < self.burst_until:
            return True, f"TICK_BURST_SNAPBACK_WAIT({self.last_event_reason})"
        if m1_em:
            return True, f"M1_HMM_EMERGENCY({m1_rsn})"
        return False, ""

    def sync_open_tickets(self, open_tickets: Iterable[int], now_ts: float) -> None:
        """Figyeli, hogy a CLOSE_POS parancs ténylegesen zárta-e a jegyet; ha 15s után is nyitva van, bróker-blokkot jelez."""
        open_set = set(int(t) for t in open_tickets)
        for tk in list(self._close_attempts.keys()):
            if tk not in open_set:
                self._close_attempts.pop(tk, None)
                self._close_blocked_until.pop(tk, None)
            elif (now_ts - self._close_attempts[tk]) >= 15.0:
                self._close_blocked_until[tk] = now_ts + 60.0
                self._close_attempts.pop(tk, None)

    def record_close_attempt(self, ticket: int, now_ts: float) -> None:
        self._close_attempts.setdefault(int(ticket), now_ts)

    def is_close_blocked(self, ticket: int, now_ts: float) -> bool:
        return now_ts < self._close_blocked_until.get(int(ticket), 0.0)
