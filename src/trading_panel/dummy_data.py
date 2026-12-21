#!/usr/bin/env python3
"""
Dummy Data Generator — Szimulált pozíciók és P/L adatok a panel teszteléséhez.
Bekötés nélküli dummy mód — később ZMQ/MT5 bridge váltja fel.
"""
import random
import time
from dataclasses import dataclass
from typing import List

SYMBOLS = ["XAUUSD", "BTCUSD", "US500", "EURUSD", "GBPUSD", "USDJPY"]
PRICE_BASE = {"XAUUSD": 3985.50, "BTCUSD": 92500.0, "US500": 5880.00, "EURUSD": 1.0850,
              "GBPUSD": 1.2720, "USDJPY": 152.30}
PRICE_DECIMALS = {"XAUUSD": 2, "BTCUSD": 2, "US500": 2, "EURUSD": 5,
                  "GBPUSD": 5, "USDJPY": 3}
# Dummy spread (ask-bid) szimbólumonként — live mode-ban a bridge ask-bid-jából számolódik
SPREAD = {"XAUUSD": 0.30, "BTCUSD": 5.0, "US500": 0.50, "EURUSD": 0.00010,
          "GBPUSD": 0.00012, "USDJPY": 0.015}


def normalize_symbol(sym: str) -> str:
    """Brókerenként eltérő jelölések (US500, SP500, SPX500, USA500, US500.cash stb.) egységesítése."""
    if not sym:
        return "XAUUSD"
    s = str(sym).upper().strip()
    if any(k in s for k in ["US500", "SP500", "SPX500", "USA500", "SPX"]):
        return "US500"
    if "BTC" in s:
        return "BTCUSD"
    if "EUR" in s and "USD" in s:
        return "EURUSD"
    if "XAU" in s or "GOLD" in s:
        return "XAUUSD"
    return s


def detect_active_symbol_from_mt5() -> str:
    """Megvizsgálja a futó MT5 környezetet (Files könyvtár csv fájljai és history_init.csv)."""
    import os
    import glob
    files_dir = "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files"

    # 1. Ellenőrizzük a legfrissebb Merkava_*.csv fájlt
    try:
        csv_pattern = os.path.join(files_dir, "Merkava_*_v1.10_*.csv")
        csv_files = glob.glob(csv_pattern)
        if csv_files:
            csv_files.sort(key=os.path.getmtime, reverse=True)
            newest = os.path.basename(csv_files[0])
            parts = newest.split("_")
            if len(parts) >= 2:
                norm = normalize_symbol(parts[1])
                if norm in SYMBOLS:
                    return norm
    except Exception:
        pass

    # 2. Ellenőrizzük a history_init.csv tartalmát
    hpath = os.path.join(files_dir, "history_init.csv")
    if os.path.exists(hpath):
        try:
            with open(hpath, 'r', encoding='utf-8', errors='ignore') as f:
                lines = [l.strip() for l in f if l.strip()]
            if len(lines) > 1:
                parts = lines[-1].split(',')
                if len(parts) >= 5:
                    close_p = float(parts[4])
                    if close_p > 10000.0:
                        return "BTCUSD"
                    elif 4000.0 <= close_p <= 9000.0:
                        return "US500"
                    elif close_p < 20.0:
                        return "EURUSD"
                    else:
                        return "XAUUSD"
        except Exception:
            pass
    return "XAUUSD"



@dataclass
class Position:
    ticket: int
    symbol: str
    order_type: str          # "BUY" / "SELL"
    volume: float
    open_price: float
    current_price: float
    profit: float
    stop_loss: float
    take_profit: float
    trailing_enabled: bool = False
    trailing_percent: float = 0.0
    open_time: str = ""
    is_pending: bool = False       # True = előrefoglalt (pending) pozíció
    layer_idx: int = 0             # Grid layer index (0 = első, 1 = második, ...)
    # ── Order típus (trigger logikához) ──
    order_kind: str = "MARKET"     # MARKET_BUY/MARKET_SELL/BUY_STOP/SELL_STOP/BUY_LIMIT/SELL_LIMIT

    @property
    def decimals(self) -> int:
        return PRICE_DECIMALS.get(self.symbol, 5)

    @property
    def sl_display(self) -> str:
        return f"{self.stop_loss:.{self.decimals}f}" if self.stop_loss else "—"

    @property
    def tp_display(self) -> str:
        return f"{self.take_profit:.{self.decimals}f}" if self.take_profit else "—"

    def is_triggered(self, current_price: float) -> bool:
        """Visszaadja hogy a pending order triggerelődött-e az adott árnál."""
        if not self.is_pending:
            return False
        kind = self.order_kind
        if kind == "BUY_STOP":
            # Ár felfelé kitör: current >= open_price → long lesz
            return current_price >= self.open_price
        elif kind == "SELL_STOP":
            # Ár lefelé kitör: current <= open_price → short lesz
            return current_price <= self.open_price
        elif kind == "BUY_LIMIT":
            # Ár leesett (aláért): current <= open_price → visszapattan → long lesz
            return current_price <= self.open_price
        elif kind == "SELL_LIMIT":
            # Ár felszaladt (felett): current >= open_price → visszapattan → short lesz
            return current_price >= self.open_price
        return False


@dataclass
class PanelStats:
    total_pl: float = 0.0
    floating_pl: float = 0.0
    realized_pl: float = 0.0
    win_rate: float = 0.0
    total_trades: int = 0
    winning_trades: int = 0
    positions_count: int = 0       # AKTÍV pozíciók (triggerelődött vagy market)
    pending_count: int = 0         # VÁRAKOZÓ pending order-ek (még nem aktiválódtak)
    losing_positions: int = 0
    max_drawdown: float = 0.0
    equity: float = 10000.0
    balance: float = 10000.0
    margin_used: float = 0.0
    free_margin: float = 10000.0
    margin_level: float = 0.0    # equity/margin*100 (%) — MT5 ACCOUNT_MARGIN_LEVEL
    spread: float = 0.0          # ask-bid (ár-egység, MT5 SymbolInfoInteger(SPREAD) vagy ask-bid)
    session_pl: float = 0.0      # g_session_realized_pl — session akkumulált realized profit
    total_pl: float = 0.0        # session_pl + floating_pl — teljes P/L (realized + unrealized)


@dataclass
class EAParams:
    lot_size: float = 0.01
    mult_start: float = 1.0
    mult_step: float = 1.0
    layers: int = 5
    min_dist: float = 100.0       # 100 pts = $1.00 XAUUSD alatt (5 layer = $5.00)
    # Strategy toggles (eredeti EA szerint)
    fire_mode: str = "STOP"       # "STOP" (Breakout) vagy "LIMIT" (Revert) — EA default: STOP
    entry_mode: str = "MARKET"    # "PENDING" vagy "MARKET" (Instant) — EA default: MARKET
    # Virtual SL/TP — CURRENCY ($-ban, 0=kikapcsolva)
    virt_tp: float = 0.0
    virt_sl: float = 0.0
    is_firing: bool = False


class DummyDataGenerator:
    """Generál szimulált pozíciókat és statisztikákat."""

    def __init__(self):
        self._ticket_counter = 500000
        self._price_jitter = {sym: 0.0 for sym in SYMBOLS}
        self.positions: List[Position] = []          # AKTÍV pozíciók (market vagy triggerelődött)
        self.pending_orders: List[Position] = []      # VÁRAKOZÓ pending order-ek (még nem aktiválódtak)
        self.stats = PanelStats()
        self.ea_params = EAParams()
        self._init_positions()

    def _next_ticket(self) -> int:
        self._ticket_counter += 1
        return self._ticket_counter

    def _init_positions(self):
        configs = [
            ("XAUUSD", "BUY",  0.10, 3980.20, 3950.0, 4020.0, False),
            ("XAUUSD", "SELL", 0.05, 3995.80, 4020.0, 3950.0, True),
            ("BTCUSD", "BUY",  0.01, 92100.0, 90000.0, 95000.0, False),
            ("EURUSD", "BUY",  0.20, 1.0842,  1.0790, 1.0890, False),
            ("GBPUSD", "SELL", 0.10, 1.2735,  1.2780, 1.2680, True),
        ]
        for sym, otype, vol, entry, sl, tp, trail in configs:
            base = PRICE_BASE[sym]
            # Symbol-appropriate jitter
            if sym == "XAUUSD":
                j = random.uniform(-2, 5)
            elif sym == "BTCUSD":
                j = random.uniform(-100, 400)
            elif "JPY" in sym:
                j = random.uniform(-0.5, 0.3)
            else:
                j = random.uniform(-0.003, 0.005)
            if otype == "BUY":
                curr = base + j
            else:
                curr = base + random.uniform(-j, j) * 0.6
            mult = 100 if sym == "XAUUSD" else (
                   1 if sym == "BTCUSD" else (
                   100 if "JPY" in sym else 100000))
            if otype == "BUY":
                pnl = (curr - entry) * vol * mult
            else:
                pnl = (entry - curr) * vol * mult
            self.positions.append(Position(
                ticket=self._next_ticket(), symbol=sym, order_type=otype,
                volume=vol, open_price=entry,
                current_price=round(curr, PRICE_DECIMALS[sym]),
                profit=round(pnl, 2), stop_loss=sl, take_profit=tp,
                trailing_enabled=trail,
                trailing_percent=0.3 if trail else 0.0,
                open_time=time.strftime("%H:%M:%S",
                    time.localtime(time.time() - random.randint(60, 3600))),
            ))
        self._recalc_stats()

    def _recalc_stats(self):
        s = self.stats
        # Csak AKTÍV pozíciók P/L-je (pending order-eknek nincs P/L-jük)
        s.floating_pl = round(sum(p.profit for p in self.positions), 2)
        s.positions_count = len(self.positions)
        s.pending_count = len(self.pending_orders)
        s.losing_positions = sum(1 for p in self.positions if p.profit < 0)
        s.total_pl = round(s.realized_pl + s.floating_pl, 2)
        s.equity = round(s.balance + s.floating_pl, 2)
        # Margin csak aktív pozíciókon (pending order-ek nem foglalnak margin-t dummy mode-ban)
        s.margin_used = round(sum(p.volume * 1000 for p in self.positions), 2)
        s.free_margin = round(s.equity - s.margin_used, 2)
        s.win_rate = (s.winning_trades / s.total_trades * 100) if s.total_trades > 0 else 0.0
        s.max_drawdown = round(min(0, s.floating_pl * 0.3), 2)
        # Margin level: equity / margin_used * 100 (nincs margin → 0, MT5 konvenció)
        s.margin_level = round((s.equity / s.margin_used * 100) if s.margin_used > 0 else 0.0, 1)
        # Spread: fix dummy érték szimbólumonként (XAUUSD alapértelmezett, panel induláskor)
        s.spread = SPREAD.get("XAUUSD", 0.0)
        # Session P/L = akkumulált realized profit (g_session_realized_pl EA-ban)
        # Total P/L = session realized + current floating (teljes P/L most)
        s.session_pl = round(s.realized_pl, 2)
        s.total_pl = round(s.realized_pl + s.floating_pl, 2)

    def tick(self):
        """Egy tick frissítés — mozgatja az árakat, P/L-t, és ellenőrzi a pending trigger-eket."""
        # Minden symbol jitter-ét frissítjük (nem csak pozíciósakat)
        for sym in SYMBOLS:
            if sym == "XAUUSD":
                j = random.uniform(-1.0, 1.0)
            elif sym == "BTCUSD":
                j = random.uniform(-25, 25)
            elif "JPY" in sym:
                j = random.uniform(-0.15, 0.15)
            else:
                j = random.uniform(-0.0003, 0.0003)
            self._price_jitter[sym] = self._price_jitter.get(sym, 0) + j

        # ── 1. PENDING ORDER TRIGGER ELLENŐRZÉS ──
        # Ha az ár eléri a pending order szintjét → aktiválódik → positions-ba kerül
        triggered = []
        for order in self.pending_orders:
            base = PRICE_BASE[order.symbol]
            curr_price = base + self._price_jitter[order.symbol]
            if order.is_triggered(curr_price):
                # Aktiválódik: belépési ár = open_price, P/L = 0 (épp most nyílt)
                order.is_pending = False
                order.current_price = order.open_price
                order.profit = 0.0
                order.open_time = time.strftime("%H:%M:%S")
                triggered.append(order)

        for order in triggered:
            self.pending_orders.remove(order)
            self.positions.append(order)

        # ── 2. AKTÍV POZÍCIÓK P/L FRISSÍTÉSE ──
        for pos in self.positions:
            base = PRICE_BASE[pos.symbol]
            curr = base + self._price_jitter[pos.symbol]
            dec = pos.decimals
            pos.current_price = round(curr, dec)
            if pos.order_type == "BUY":
                raw_pnl = (curr - pos.open_price) * pos.volume
            else:
                raw_pnl = (pos.open_price - curr) * pos.volume
            mult = 100 if pos.symbol == "XAUUSD" else (
                   1 if pos.symbol == "BTCUSD" else (
                   100 if "JPY" in pos.symbol else 100000))
            pos.profit = round(raw_pnl * mult, 2)
            if pos.trailing_enabled and pos.profit > 0:
                if pos.order_type == "BUY" and pos.stop_loss < pos.current_price:
                    new_sl = pos.current_price - (pos.current_price - pos.open_price) * (pos.trailing_percent / 100)
                    pos.stop_loss = round(new_sl, dec)
                elif pos.order_type == "SELL" and (pos.stop_loss == 0 or pos.stop_loss > pos.current_price):
                    new_sl = pos.current_price + (pos.open_price - pos.current_price) * (pos.trailing_percent / 100)
                    pos.stop_loss = round(new_sl, dec)

        # ── 3. SL/TP HIT ELLENŐRZÉS (ProfitManager.Check() megfelelője) ──
        # Position SL/TP (price-based) és Virtual SL/TP (currency-based) ellenőrzés
        to_close = []
        for pos in self.positions:
            hit_sl = False
            hit_tp = False
            reason = ""

            # --- Position SL (price-based) ---
            if pos.stop_loss > 0:
                if pos.order_type == "BUY" and pos.current_price <= pos.stop_loss:
                    hit_sl = True
                    reason = "SL hit (price)"
                elif pos.order_type == "SELL" and pos.current_price >= pos.stop_loss:
                    hit_sl = True
                    reason = "SL hit (price)"

            # --- Position TP (price-based) ---
            if pos.take_profit > 0:
                if pos.order_type == "BUY" and pos.current_price >= pos.take_profit:
                    hit_tp = True
                    reason = "TP hit (price)"
                elif pos.order_type == "SELL" and pos.current_price <= pos.take_profit:
                    hit_tp = True
                    reason = "TP hit (price)"

            # --- Virtual SL (currency-based) — profit <= -virt_sl ---
            if self.ea_params.virt_sl > 0 and pos.profit <= -self.ea_params.virt_sl:
                hit_sl = True
                reason = f"VirtSL hit ({pos.profit:.2f} <= -{self.ea_params.virt_sl:.2f})"

            # --- Virtual TP (currency-based) — profit >= virt_tp ---
            if self.ea_params.virt_tp > 0 and pos.profit >= self.ea_params.virt_tp:
                hit_tp = True
                reason = f"VirtTP hit ({pos.profit:.2f} >= {self.ea_params.virt_tp:.2f})"

            if hit_sl or hit_tp:
                to_close.append((pos.ticket, reason))

        for ticket, reason in to_close:
            self.close_position(ticket)
            print(f"[SLTP] Position {ticket} closed: {reason}")

        self._recalc_stats()

    def close_position(self, ticket: int) -> bool:
        for i, pos in enumerate(self.positions):
            if pos.ticket == ticket:
                self.stats.realized_pl += pos.profit
                self.stats.total_trades += 1
                if pos.profit > 0:
                    self.stats.winning_trades += 1
                self.stats.balance = round(self.stats.balance + pos.profit, 2)
                self.positions.pop(i)
                self._recalc_stats()
                return True
        return False

    def close_losses(self) -> int:
        to_close = [p.ticket for p in self.positions if p.profit < 0]
        closed = 0
        for ticket in to_close:
            if self.close_position(ticket):
                closed += 1
        return closed

    def close_profit(self) -> int:
        """Bezárja az összes nyereséges pozíciót (CLOSE PROFIT)."""
        to_close = [p.ticket for p in self.positions if p.profit > 0]
        closed = 0
        for ticket in to_close:
            if self.close_position(ticket):
                closed += 1
        return closed

    def close_filtered(self, profit_only: bool, order_type: str) -> int:
        """Bezárja a profit/loss + BUY/SELL szűrőnek megfelelő pozíciókat."""
        target_type = order_type.upper()
        to_close = [
            p.ticket for p in self.positions
            if p.order_type == target_type and (p.profit > 0 if profit_only else p.profit < 0)
        ]
        closed = 0
        for ticket in to_close:
            if self.close_position(ticket):
                closed += 1
        return closed

    def close_all(self) -> int:
        """Bezárja az összes pozíciót ÉS törli a pending order-eket (CEASE FIRE)."""
        count = len(self.positions) + len(self.pending_orders)
        # 1. Pending order-ek törlése (OrderDelete)
        self.pending_orders.clear()
        # 2. Aktív pozíciók zárása (PositionClose)
        for pos in list(self.positions):
            self.close_position(pos.ticket)
        return count

    def delete_pending_order(self, ticket: int) -> bool:
        """Töröl egyetlen pending order-t (OrderDelete)."""
        for i, order in enumerate(self.pending_orders):
            if order.ticket == ticket:
                self.pending_orders.pop(i)
                self._recalc_stats()
                return True
        return False

    def close_pendings(self) -> int:
        """Minden pending order törlése."""
        count = len(self.pending_orders)
        self.pending_orders.clear()
        self._recalc_stats()
        return count

    def close_pending_short(self) -> int:
        """Short irányú minden pending order törlése (CPS)."""
        before = len(self.pending_orders)
        self.pending_orders = [
            o for o in self.pending_orders if o.order_type != "SELL"
        ]
        removed = before - len(self.pending_orders)
        if removed:
            self._recalc_stats()
        return removed

    def close_pending_long(self) -> int:
        """Long irányú minden pending order törlése (CPL)."""
        before = len(self.pending_orders)
        self.pending_orders = [
            o for o in self.pending_orders if o.order_type != "BUY"
        ]
        removed = before - len(self.pending_orders)
        if removed:
            self._recalc_stats()
        return removed

    def modify_position(self, ticket: int, sl: float, tp: float) -> bool:
        for pos in self.positions:
            if pos.ticket == ticket:
                pos.stop_loss = sl
                pos.take_profit = tp
                return True
        return False

    def toggle_trailing(self, ticket: int, enabled: bool, percent: float = 0.3) -> bool:
        for pos in self.positions:
            if pos.ticket == ticket:
                pos.trailing_enabled = enabled
                pos.trailing_percent = percent if enabled else 0.0
                return True
        return False

    def add_position(self, symbol: str, order_type: str, volume: float) -> Position:
        base = PRICE_BASE[symbol]
        dec = PRICE_DECIMALS[symbol]
        entry = round(base + random.uniform(-1, 1), dec)
        if order_type == "BUY":
            sl = round(entry - 5.0, dec) if "JPY" not in symbol else round(entry - 0.5, dec)
            tp = round(entry + 10.0, dec) if "JPY" not in symbol else round(entry + 1.0, dec)
            curr = round(entry + random.uniform(-0.5, 0.5), dec)
        else:
            sl = round(entry + 5.0, dec) if "JPY" not in symbol else round(entry + 0.5, dec)
            tp = round(entry - 10.0, dec) if "JPY" not in symbol else round(entry - 1.0, dec)
            curr = round(entry + random.uniform(-0.5, 0.5), dec)
        mult = 100 if symbol == "XAUUSD" else (
               1 if symbol == "BTCUSD" else (
               100 if "JPY" in symbol else 100000))
        raw = (curr - entry) if order_type == "BUY" else (entry - curr)
        pnl = round(raw * volume * mult, 2)
        pos = Position(
            ticket=self._next_ticket(), symbol=symbol, order_type=order_type,
            volume=volume, open_price=entry, current_price=curr, profit=pnl,
            stop_loss=sl, take_profit=tp, trailing_enabled=False,
            trailing_percent=0.0, open_time=time.strftime("%H:%M:%S"),
        )
        self.positions.append(pos)
        self._recalc_stats()
        return pos

    def add_grid_positions(self, attack_dir: str = "BOTH", bracket_pts: float = 0.0) -> int:
        """
        Grid pozíciók elhelyezése — PONTOSAN az EA FireGrid() logikáját követi.
        (FireControl_v2_25.mqh sor 59-176)

        Kulcs logika az EA-ból:
        - lot_size FIX — minden layer UGYANAZ a lot (nem növekszik!)
        - Csak a TÁVOLSÁG növekszik: current_mult = mult_start + (i-1) * mult_step
        - effective_spread = max(real_spread, min_dist * point)
        - dist = effective_spread * current_mult
        - SL=0, TP=0 minden orderen (virtual SL/TP külön mechanizmus — ProfitManager)

        ENTRY_MARKET: L1 = market (azonnali), L2..Ln = pending → loop_layers = layers-1
        ENTRY_PENDING: L1..Ln = pending → loop_layers = layers

        MODE STOP:  BUY_STOP  @ ask+dist,  SELL_STOP @ bid-dist  (Breakout)
        MODE LIMIT: BUY_LIMIT @ bid-dist,  SELL_LIMIT @ ask+dist (Revert)

        attack_dir: "BOTH" (TRAP), "BUY", "SELL"
        """
        p = self.ea_params
        symbol = getattr(self, 'current_symbol', 'XAUUSD')
        base = PRICE_BASE.get(symbol, 2650.0)
        dec = PRICE_DECIMALS.get(symbol, 2)
        point = 10 ** -dec

        # Szimulált tick (ask/bid) — dummy mode
        curr = base + self._price_jitter.get(symbol, 0.0)
        spread = SPREAD.get(symbol, 0.30)
        ask = curr + spread / 2
        bid = curr - spread / 2

        # effective_spread = max(real_spread, min_dist * point)
        real_spread = ask - bid
        effective_spread = max(real_spread, p.min_dist * point)

        # min_safety: 1 point
        min_safety = point

        created = 0

        # Irányok attack_dir szerint  ← EA sor 98-104, 139-145, 164-170
        dirs = []
        if attack_dir in ("BOTH", "BUY"):
            dirs.append("BUY")
        if attack_dir in ("BOTH", "SELL"):
            dirs.append("SELL")

        # ── 1. MARKET ENTRY (L1) — ha entry_mode == MARKET ──  ← EA sor 96-109
        loop_layers = p.layers

        if p.entry_mode == "MARKET":
            for direction in dirs:
                # L1 = market order, lot_size FIX, SL=0, TP=0  ← EA sor 100/104
                if direction == "BUY":
                    entry = round(ask, dec)  # market buy @ ask
                    kind = "MARKET_BUY"
                else:
                    entry = round(bid, dec)  # market sell @ bid
                    kind = "MARKET_SELL"
                curr = round(base + random.uniform(-0.5, 0.5), dec)

                # P/L számítás
                mult = 100  # XAUUSD multiplier
                raw = (curr - entry) if direction == "BUY" else (entry - curr)
                pnl = round(raw * p.lot_size * mult, 2)

                pos = Position(
                    ticket=self._next_ticket(),
                    symbol=symbol,
                    order_type=direction,
                    volume=p.lot_size,   # FIX! Nem növekszik!
                    open_price=entry,
                    current_price=curr,
                    profit=pnl,
                    stop_loss=0.0,       # EA: SL=0
                    take_profit=0.0,     # EA: TP=0
                    trailing_enabled=False,
                    trailing_percent=0.0,
                    open_time=time.strftime("%H:%M:%S"),
                    is_pending=False,    # market = azonnali belépés
                    layer_idx=0,         # L1
                    order_kind=kind,     # MARKET_BUY / MARKET_SELL
                )
                self.positions.append(pos)   # AKTÍV pozíció (azonnali)
                created += 1

            loop_layers = p.layers  # Mind a p.layers pending réteg kihelyezése (1 market + 5 pending)

        # ── 2. PENDING GRID (L2..Ln vagy L1..Ln) ──  ← EA sor 112-173
        for i in range(1, loop_layers + 1):
            # current_mult = mult_start + (i-1) * mult_step  ← EA sor 115
            current_mult = p.mult_start + (i - 1) * p.mult_step
            # dist = effective_spread * current_mult  ← EA sor 116
            dist = effective_spread * current_mult

            # Safety: if dist < min_safety  ← EA sor 118
            if dist < min_safety:
                dist = min_safety + (i * 10 * point)

            for direction in dirs:
                # Árszint + order_kind MODE szerint  ← EA sor 123-171
                if p.fire_mode == "STOP":
                    # BREAKOUT: BUY_STOP @ ask+dist (ár felfelé tör), SELL_STOP @ bid-dist (ár lefelé tör)
                    if direction == "BUY":
                        entry = round(ask + dist, dec)
                        kind = "BUY_STOP"
                    else:
                        entry = round(bid - dist, dec)
                        kind = "SELL_STOP"
                else:
                    # REVERT: BUY_LIMIT @ bid-dist (ár leesik, visszapattan), SELL_LIMIT @ ask+dist (ár felszalad, visszapattan)
                    if direction == "BUY":
                        entry = round(bid - dist, dec)
                        kind = "BUY_LIMIT"
                    else:
                        entry = round(ask + dist, dec)
                        kind = "SELL_LIMIT"

                # Pending order: P/L = 0, NEM pozíció — vár amíg ár triggereli
                pos = Position(
                    ticket=self._next_ticket(),
                    symbol=symbol,
                    order_type=direction,
                    volume=p.lot_size,   # FIX! Nem növekszik!
                    open_price=entry,
                    current_price=entry,  # pending: current = entry (még nincs P/L)
                    profit=0.0,           # pending: nincs P/L
                    stop_loss=0.0,        # EA: SL=0
                    take_profit=0.0,      # EA: TP=0
                    trailing_enabled=False,
                    trailing_percent=0.0,
                    open_time=time.strftime("%H:%M:%S"),
                    is_pending=True,      # várakozik
                    layer_idx=i,          # EA layer sorszáma
                    order_kind=kind,      # BUY_STOP / SELL_STOP / BUY_LIMIT / SELL_LIMIT
                )
                self.pending_orders.append(pos)   # VÁRAKOZÓ order (nem pozíció!)
                created += 1

        self._recalc_stats()
        return created

    def get_grid_params(self) -> dict:
        p = self.ea_params
        grid_vol = p.lot_size * sum(p.mult_start * (p.mult_step ** i) for i in range(p.layers))
        return {
            "Lot Size":    f"{p.lot_size:.2f}",
            "Mult Start":  f"{p.mult_start:.1f}",
            "Mult Step":   f"{p.mult_step:.1f}",
            "Layers":      f"{p.layers}",
            "Min Dist":    f"{p.min_dist:.0f} pts",
            "Fire Mode":   p.fire_mode,
            "Entry Mode":  p.entry_mode,
            "Virt TP": f"{p.virt_tp:.2f}" if p.virt_tp > 0 else "OFF",
            "Virt SL": f"{p.virt_sl:.2f}" if p.virt_sl > 0 else "OFF",
            "Status":      "FIRING" if p.is_firing else "CEASED",
            "Grid Volume": f"{grid_vol:.2f} lots",
        }

    def get_symbol_price(self, symbol: str) -> float:
        """Visszaadja egy symbol aktuális árát (pozícióból vagy base-ból)."""
        for pos in self.positions:
            if pos.symbol == symbol:
                return pos.current_price
        base = PRICE_BASE.get(symbol, 0)
        jitter = self._price_jitter.get(symbol, 0)
        return round(base + jitter, PRICE_DECIMALS.get(symbol, 5))

    def get_all_prices(self) -> dict:
        """Összes symbol aktuális ára."""
        return {sym: self.get_symbol_price(sym) for sym in SYMBOLS}