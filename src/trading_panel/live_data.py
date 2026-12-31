#!/usr/bin/env python3
"""
Live Data Source — ZMQ 5557 subscriber a scalper_v6_online_bridge-ből.
Valós MT5/EA pozíciók, pending orderek, árak, statisztikák, predikciók.

Ugyanaz az interfész mint DummyDataGenerator:
  .positions, .pending_orders, .stats, .ea_params
  .tick(), .close_position(), .get_symbol_price(), .get_grid_params(), stb.

Adatfolyam:
  EA (MT5) ──TCP 5556──> Bridge ──ZMQ PUB 5557──> LiveDataSource (panel thread)
"""

import json
import logging
import os
import threading
import time

import zmq

from dummy_data import (
    PRICE_BASE,
    PRICE_DECIMALS,
    SYMBOLS,
    EAParams,
    PanelStats,
    Position,
    detect_active_symbol_from_mt5,
    normalize_symbol,
)
from session_state import (
    SessionState,
    audit_summary,
    load_session_state,
    read_active_tickets,
    save_session_state,
)

logger = logging.getLogger(__name__)

ZMQ_SUB_PORT = 5557
ZMQ_REQ_PORT = 5558
MT5_ALERT_FILE = "/tmp/mt5_trade_alert.json"

PENDING_TYPE_MAP = {
    2: ("BUY", "BUY_LIMIT"),
    3: ("SELL", "SELL_LIMIT"),
    4: ("BUY", "BUY_STOP"),
    5: ("SELL", "SELL_STOP"),
}

CONTRACT_SIZES = {
    "XAUUSD": 100,
    "BTCUSD": 1,
    "US500": 1,
    "EURUSD": 100000,
    "GBPUSD": 100000,
    "USDJPY": 100,
}

SIGNAL_NAMES = {1: "LONG", -1: "SHORT", 0: "FLAT"}


class LiveDataSource:
    """Élő adatforrás — ZMQ 5557 subscriber.

    Háttér thread folyamatosan fogadja a bridge JSON üzeneteket,
    frissíti a positions/pending/stats adatokat.
    A Qt main thread a meglévő timer-eken keresztül olvassa.
    """

    def __init__(self, zmq_host="127.0.0.1", zmq_port=ZMQ_SUB_PORT, default_lot=0.01):
        self._zmq_host = zmq_host
        self._zmq_port = zmq_port
        self._default_lot = default_lot

        # Ticket management — stabil ticket-ek (price+type alapján)
        self._ticket_counter = 900000
        self._ticket_pool: dict[tuple, list[int]] = {}

        # Data (ugyanaz interface mint DummyDataGenerator)
        self.positions: list[Position] = []
        self.pending_orders: list[Position] = []
        self.stats = PanelStats()
        self.ea_params = EAParams()
        self.current_broker: str = os.environ.get("BROKER", "").upper()
        self.current_symbol: str = (
            os.environ.get("INSTRUMENT") or detect_active_symbol_from_mt5()
        ).upper()

        # ── Session state registry — resume előző session-ből ──
        # Ha a panel korábban futott (JSON létezik), betöltjük a realized_pl,
        # total_trades, winning_trades, balance, max_drawdown értékeket,
        # így megszakítás után a panel ismeri az előzményeket.
        self.session: SessionState = load_session_state()
        self.stats.realized_pl = self.session.realized_pl
        self.stats.total_trades = self.session.total_trades
        self.stats.winning_trades = self.session.winning_trades
        if self.session.balance != 10000.0:  # csak ha volt korábbi session
            self.stats.balance = self.session.balance
        self.stats.max_drawdown = self.session.max_drawdown
        logger.info(
            f"LiveDataSource: session resume — "
            f"realized={self.stats.realized_pl:.2f}, trades={self.stats.total_trades}"
        )

        # EA registry pillanatkép (ActiveTickets.csv + audit summary)
        self._refresh_ea_registry()

        # Bridge data cache
        self._latest: dict = {}
        self._connected = False
        self._last_update = 0.0
        self._msg_count = 0

        # ZMQ command client (PUSH → bridge PULL 5558)
        self._cmd_lock = threading.Lock()
        self._last_cmd_ok = True
        self._last_cmd_ts = 0.0
        self._cmd_fail_count = 0
        self._last_cmd_error = ""
        self._mt5_alert_mtime = 0.0
        self._mt5_alert_data = None
        self._mt5_alert_last_check = 0.0
        self._cmd_ctx = zmq.Context()
        self._cmd_socket = None
        self._connect_cmd_socket()

        # Start ZMQ subscriber thread
        self._running = True
        self._thread = threading.Thread(
            target=self._zmq_loop, daemon=True, name="LiveZMQSub"
        )
        self._thread.start()
        logger.info("LiveDataSource: ZMQ SUB thread started")

    # ── Broker & Execution Mode Helper ──

    def is_admirals_broker(self) -> bool:
        b = getattr(self, 'current_broker', None) or os.environ.get("BROKER", "")
        if "ADMIRAL" in b.upper():
            return True
        bsym = os.environ.get("BROKER_SYMBOL", "")
        adm_syms = ("XAUUSD-Z", "[SP500]-Z", "EURUSD-Z", "[SP500]")
        if bsym in adm_syms or any(s in self.current_symbol for s in adm_syms):
            return True
        if os.environ.get("BRACKET_MODE", "").upper() == "OFF":
            return True
        return False

    def is_direct_market_execution(self) -> bool:
        """Admirals brókernél MINDEN instrumentumon kötelezően Direct Market (Bracket OFF a nagy Stops távolság miatt).
        IC Markets esetén EURUSD, BTCUSD és forex devizák Direct Market, US500 és XAUUSD Bracket."""
        if self.is_admirals_broker():
            return True
        return self.current_symbol in ("EURUSD", "BTCUSD", "GBPUSD", "USDJPY", "AUDUSD")

    # ── Ticket Management ──

    def _next_ticket(self) -> int:
        self._ticket_counter += 1
        return self._ticket_counter

    def _get_or_create_ticket(self, price: float, order_type: str) -> int:
        """Stabil ticket: ugyanaz a (price, type) → ugyanaz a ticket."""
        key = (round(price, 5), order_type)
        pool = self._ticket_pool.get(key)
        if pool:
            return pool.pop(0)
        return self._next_ticket()

    # ── EA Command Channel (ZMQ PUSH → bridge PULL 5558 → EA TCP) ──

    def _connect_cmd_socket(self):
        """ZMQ PUSH 5558 parancscsatorna (újra)létrehozása biztonságos paraméterekkel."""
        if self._cmd_socket is not None:
            try:
                self._cmd_socket.close(linger=0)
            except Exception:
                pass
            self._cmd_socket = None
        sock = self._cmd_ctx.socket(zmq.PUSH)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.SNDHWM, 50)
        sock.setsockopt(zmq.RECONNECT_IVL, 500)
        sock.setsockopt(zmq.RECONNECT_IVL_MAX, 3000)
        sock.connect(f"tcp://{self._zmq_host}:{ZMQ_REQ_PORT}")
        self._cmd_socket = sock
        logger.info(f"LiveDataSource: ZMQ PUSH → tcp://{self._zmq_host}:{ZMQ_REQ_PORT}")

    def send_command(self, cmd: str) -> bool:
        """Parancs küldése az EA-nak: panel → ZMQ PUSH 5558 → bridge → TCP → EA.

        Parancs formátumok (| tagolt string):
          CLOSE_POS|ticket       — pozíció bracket zárása (SL/TP az ár köré)
          CLOSE_LOSSES           — minden veszteséges pozíció bracket zárása (batch)
          CLOSE_PROFIT           — minden nyereséges pozíció bracket zárása (batch)
          FIRE|BUY|lot           — bracket entry (BUY_STOP + BUY_LIMIT, very tight)
          FIRE|SELL|lot          — bracket entry (SELL_STOP + SELL_LIMIT)
          FIRE|BOTH|lot          — bracket entry (mindkét irány)
          CEASE_FIRE             — bracket close ALL + cancel ALL pending
          CANCEL|price           — pending order törlése
          SET_PARAMS|lot|mstart|mstep|layers
          SET_MODE|STOP|LIMIT
          SET_ENTRY|MARKET|PENDING
          SET_VSLTP|vtp|vsl
          MODIFY_POS_SL|ticket|sl
          MODIFY_POS_TP|ticket|tp

        Non-blocking (PUSH), nem vár választ. Hiba esetén 1x automatikusan újracsatlakozik és újraküldi.
        """
        with self._cmd_lock:
            try:
                if self._cmd_socket is None:
                    self._connect_cmd_socket()
                self._cmd_socket.send_string(cmd, zmq.DONTWAIT)
                self._last_cmd_ok = True
                self._cmd_fail_count = 0
                self._last_cmd_error = ""
                self._last_cmd_ts = time.time()
                logger.info(f"LiveDataSource: → EA: {cmd}")
                return True
            except Exception as first_err:
                logger.warning(
                    f"LiveDataSource: send_command({cmd}) első hiba: {first_err} — ZMQ 5558 újracsatlakozás..."
                )
                try:
                    self._connect_cmd_socket()
                    self._cmd_socket.send_string(cmd, zmq.DONTWAIT)
                    self._last_cmd_ok = True
                    self._cmd_fail_count = 0
                    self._last_cmd_error = ""
                    self._last_cmd_ts = time.time()
                    logger.info(f"LiveDataSource: → EA (retry OK): {cmd}")
                    return True
                except Exception as e:
                    self._last_cmd_ok = False
                    self._cmd_fail_count += 1
                    self._last_cmd_error = str(e)
                    logger.error(f"LiveDataSource: send_command({cmd}) error: {e}")
                    return False

    @property
    def cmd_channel_ok(self) -> bool:
        return self._last_cmd_ok and self._cmd_fail_count == 0

    def get_mt5_trade_alert(self, max_age_sec: float = 35.0) -> dict | None:
        """Friss MT5 bróker elutasítás beolvasása (pl. [Market closed], [AutoTrading disabled])."""
        now = time.time()
        if now - self._mt5_alert_last_check >= 1.0:
            self._mt5_alert_last_check = now
            try:
                st = os.stat(MT5_ALERT_FILE)
                if st.st_mtime != self._mt5_alert_mtime:
                    self._mt5_alert_mtime = st.st_mtime
                    with open(MT5_ALERT_FILE, "r", encoding="utf-8") as f:
                        self._mt5_alert_data = json.load(f)
            except FileNotFoundError:
                self._mt5_alert_data = None
                self._mt5_alert_mtime = 0.0
            except Exception:
                pass
        data = self._mt5_alert_data
        if not isinstance(data, dict):
            return None
        if now - float(data.get("ts", 0.0)) <= max_age_sec:
            return data
        return None

    # ── ZMQ Subscriber Thread ──

    def _zmq_loop(self):
        """ZMQ SUB loop — background thread, auto-reconnect."""
        ctx = zmq.Context()
        sock = None
        while self._running:
            try:
                if sock is not None:
                    sock.close(linger=0)
                sock = ctx.socket(zmq.SUB)
                sock.connect(f"tcp://{self._zmq_host}:{self._zmq_port}")
                sock.setsockopt_string(zmq.SUBSCRIBE, "")
                sock.setsockopt(zmq.RCVTIMEO, 2000)
                logger.info(
                    f"LiveDataSource: ZMQ SUB → tcp://{self._zmq_host}:{self._zmq_port}"
                )
                while self._running:
                    try:
                        msg = sock.recv_string()
                        while True:
                            try:
                                msg = sock.recv_string(flags=zmq.NOBLOCK)
                            except zmq.Again:
                                break
                        msg = msg.removeprefix("HUD ")
                        data = json.loads(msg)
                        self._process_bridge_data(data)
                    except zmq.error.Again:
                        continue
                    except json.JSONDecodeError as e:
                        logger.warning(f"LiveDataSource: JSON error: {e}")
                        continue
            except zmq.error.ZMQError as e:
                logger.warning(f"LiveDataSource: ZMQ error: {e}, retry 3s")
                self._connected = False
                time.sleep(3)
            except Exception as e:
                logger.error(f"LiveDataSource: {e}", exc_info=True)
                self._connected = False
                time.sleep(3)
        try:
            if sock:
                sock.close(linger=0)
            ctx.term()
        except Exception:
            pass

    def _process_bridge_data(self, data: dict):
        """Bridge JSON → Position lista + stats frissítés (atomic swap)."""
        bid = data.get("bid", 0.0)
        ask = data.get("ask", 0.0)
        # Szigorú automata árfolyam-szinkron és szimbólum felismerés
        if bid > 10000.0 or ask > 10000.0:
            symbol = "BTCUSD"
        elif (1500.0 <= bid < 4000.0) or (1500.0 <= ask < 4000.0):
            symbol = "XAUUSD"
        elif (4000.0 <= bid <= 9000.0) or (4000.0 <= ask <= 9000.0):
            symbol = "US500"
        elif (0.1 < bid < 20.0) or (0.1 < ask < 20.0):
            symbol = "EURUSD"
        else:
            raw_sym = (
                data.get("symbol")
                or self.current_symbol
                or detect_active_symbol_from_mt5()
            )
            symbol = normalize_symbol(raw_sym)
        self.current_symbol = symbol
        data["symbol"] = symbol
        if data.get("broker"):
            self.current_broker = str(data["broker"]).upper()
        dec = PRICE_DECIMALS.get(symbol, 2)
        contract = CONTRACT_SIZES.get(symbol, 100000)
        lot = self._default_lot

        # ── Parse aktív pozíciók ──
        pos_types = data.get("pos_types", [])
        pos_prices = data.get("pos_prices", [])
        pos_tickets = data.get("pos_tickets", [])
        bridge_total_pl = data.get("pos_profit", 0.0)

        new_positions: list[Position] = []
        calculated_pls: list[float] = []

        for i, (ptype, pprice) in enumerate(zip(pos_types, pos_prices)):
            if ptype == 0 and pprice == 0.0:
                continue
            order_type = "BUY" if ptype == 1 else "SELL"
            # BUY:  P/L = (bid - entry) * lot * contract
            # SELL: P/L = (entry - ask) * lot * contract
            if order_type == "BUY":
                pnl = (bid - pprice) * lot * contract
                curr_price = bid
            else:
                pnl = (pprice - ask) * lot * contract
                curr_price = ask
            calculated_pls.append(pnl)
            ticket = (
                pos_tickets[i]
                if i < len(pos_tickets) and pos_tickets[i] > 0
                else self._get_or_create_ticket(pprice, order_type)
            )
            new_positions.append(
                Position(
                    ticket=ticket,
                    symbol=symbol,
                    order_type=order_type,
                    volume=lot,
                    open_price=pprice,
                    current_price=round(curr_price, dec),
                    profit=round(pnl, 2),
                    stop_loss=0.0,
                    take_profit=0.0,
                    trailing_enabled=False,
                    trailing_percent=0.0,
                    open_time=data.get("timestamp", ""),
                    is_pending=False,
                    layer_idx=i,
                    order_kind="MARKET",
                )
            )

        # ── P/L skálázás: egyezés a bridge total-lal ──
        total_calc = sum(calculated_pls)
        if abs(total_calc) > 0.01 and abs(bridge_total_pl) > 0.01:
            scale = bridge_total_pl / total_calc
            if 0.1 < abs(scale) < 10:
                for pos, raw_pl in zip(new_positions, calculated_pls):
                    pos.profit = round(raw_pl * scale, 2)

        # ── Parse pending orderek ──
        pend_types = data.get("pending_types", [])
        pend_prices = data.get("pending_prices", [])
        pend_tickets = data.get("pending_tickets", [])
        pend_sl = data.get("pending_sl", [])
        pend_tp = data.get("pending_tp", [])

        new_pending: list[Position] = []
        for i, (ptype, pprice) in enumerate(zip(pend_types, pend_prices)):
            if ptype not in PENDING_TYPE_MAP:
                continue
            direction, kind = PENDING_TYPE_MAP[ptype]
            sl = pend_sl[i] if i < len(pend_sl) else 0.0
            tp = pend_tp[i] if i < len(pend_tp) else 0.0
            ticket = (
                pend_tickets[i]
                if i < len(pend_tickets) and pend_tickets[i] > 0
                else self._get_or_create_ticket(pprice, direction)
            )
            new_pending.append(
                Position(
                    ticket=ticket,
                    symbol=symbol,
                    order_type=direction,
                    volume=lot,
                    open_price=pprice,
                    current_price=pprice,
                    profit=0.0,
                    stop_loss=sl,
                    take_profit=tp,
                    trailing_enabled=False,
                    trailing_percent=0.0,
                    open_time="",
                    is_pending=True,
                    layer_idx=i,
                    order_kind=kind,
                )
            )

        # ── Stats frissítés ──
        new_stats = PanelStats()
        new_stats.floating_pl = round(bridge_total_pl, 2)
        new_stats.balance = data.get("balance", self.stats.balance)
        new_stats.equity = data.get("equity", self.stats.equity)
        new_stats.positions_count = len(new_positions)
        new_stats.pending_count = len(new_pending)
        new_stats.losing_positions = sum(1 for p in new_positions if p.profit < 0)
        # Margin adatok — közvetlenül az EA/MT5-ből (ACCOUNT_MARGIN, ACCOUNT_MARGIN_FREE, ACCOUNT_MARGIN_LEVEL)
        # Ha az EA még régi (nem küld margin-t), a bridge 0.0-ot küld — fallback: equity-balance
        _raw_margin = data.get("margin", 0.0)
        new_stats.margin_used = (
            _raw_margin
            if _raw_margin > 0
            else max(0, new_stats.equity - new_stats.balance)
        )
        _raw_free_margin = data.get("free_margin", 0.0)
        new_stats.free_margin = (
            _raw_free_margin
            if _raw_free_margin > 0
            else max(0.0, new_stats.equity - new_stats.margin_used)
        )
        # Margin level: equity / margin_used * 100 (MT5 ACCOUNT_MARGIN_LEVEL konvenció)
        _raw_margin_level = data.get("margin_level", 0.0)
        new_stats.margin_level = (
            _raw_margin_level
            if _raw_margin_level > 0
            else round(
                (new_stats.equity / new_stats.margin_used * 100)
                if new_stats.margin_used > 0
                else 0.0,
                1,
            )
        )
        # Spread: ask - bid (ár-egység, MT5 SymbolInfoInteger(SPREAD) = point-ban, itt ár-egység)
        new_stats.spread = round(ask - bid, PRICE_DECIMALS.get(symbol, 5))
        # Session P/L + Total P/L — MT5-ből közvetlenül (ha az EA küldi)
        # session_pl = g_session_realized_pl = CSAK ebben a session-ben zárt deal-ek profit-ja
        # total_pl = CalculateTotalHistoryProfit() = Összes deal profit (DEAL_PROFIT+SWAP+COMMISSION) a teljes history-ban
        _raw_total_pl = data.get("total_pl", 0.0)
        _raw_session_pl = data.get("session_pl", 0.0)
        if abs(_raw_total_pl) > 0.001 or abs(_raw_session_pl) > 0.001:
            # EA küldi az MT5 értékeket — használjuk ezeket (pontosabb, mint a Python kalkuláció)
            new_stats.total_pl = round(_raw_total_pl, 2)
            new_stats.session_pl = round(_raw_session_pl, 2)
            new_stats.realized_pl = round(_raw_session_pl, 2)
        else:
            # Régi EA (nem küld total_pl/session_pl) — fallback kalkuláció
            new_stats.session_pl = new_stats.realized_pl
            new_stats.total_pl = round(new_stats.realized_pl + new_stats.floating_pl, 2)
        if self.stats.total_trades > 0:
            new_stats.total_trades = self.stats.total_trades
            new_stats.winning_trades = self.stats.winning_trades
            new_stats.realized_pl = self.stats.realized_pl
        if new_stats.positions_count > 0:
            wins = sum(1 for p in new_positions if p.profit > 0)
            new_stats.win_rate = round(wins / new_stats.positions_count * 100, 1)
        new_stats.max_drawdown = max(
            self.stats.max_drawdown,
            abs(new_stats.floating_pl) if new_stats.floating_pl < 0 else 0,
        )

        # ── Atomic swap ──
        # Preserve prediction fields from last message if current has zeros
        # (tick update messages don't include predictions, only bar-close msgs do)
        old = self._latest
        for k in (
            "p_long",
            "p_short",
            "p_noise",
            "signal",
            "regime",
            "hurst",
            "trend_str",
            "trend_dir",
            "hmm_state_name",
            "hmm_level",
            "hmm_anomaly_warning",
            "hmm_state",
            "hmm_score",
            "hmm_confidence",
        ):
            if not data.get(k) and old.get(k):
                data[k] = old[k]

        self.positions = new_positions
        self.pending_orders = new_pending
        self.stats = new_stats
        self._latest = data
        self._connected = True
        self._last_update = time.time()
        self._msg_count += 1

        # ── Session state perzisztencia (throttled, max 5s-enként) ──
        # Így megszakítás után a realized_pl / total_trades / balance túlélik.
        self.session.realized_pl = new_stats.realized_pl
        self.session.total_trades = new_stats.total_trades
        self.session.winning_trades = new_stats.winning_trades
        self.session.balance = new_stats.balance
        self.session.max_drawdown = new_stats.max_drawdown
        save_session_state(self.session)

    def _refresh_ea_registry(self):
        """Frissíti az EA registry pillanatképet (ActiveTickets.csv + audit summary).
        A panel induláskor és periodikusan hívható — így ismeri az EA által
        nyilvántartott stealth ticketeket."""
        try:
            self.session.ea_active_tickets = read_active_tickets()
            summary = audit_summary()
            self.session.ea_last_audit_rows = summary.get("total_events", 0)
            logger.info(
                f"EA Registry: {len(self.session.ea_active_tickets)} aktív ticket, "
                f"audit: {summary.get('registers', 0)} reg / "
                f"{summary.get('unregisters', 0)} unreg"
            )
        except Exception as e:
            logger.warning(f"EA Registry: refresh hiba ({e})")

    def get_registry_info(self) -> dict:
        """Visszaadja az EA registry info-t a panel UI számára."""
        tickets = self.session.ea_active_tickets
        summary = audit_summary()
        return {
            "active_ticket_count": len(tickets),
            "active_tickets": tickets[:20],  # csak első 20 (UI limit)
            "audit_registers": summary.get("registers", 0),
            "audit_unregisters": summary.get("unregisters", 0),
            "audit_net_active": summary.get("net_active", 0),
            "audit_total_events": summary.get("total_events", 0),
        }

    # ── Interface (ugyanaz mint DummyDataGenerator) ──

    def tick(self):
        """No-op — adatot a ZMQ thread frissíti folyamatosan."""

    def get_symbol_price(self, symbol: str) -> float:
        bid = self._latest.get("bid", 0.0)
        ask = self._latest.get("ask", 0.0)
        if bid > 0 and ask > 0:
            live_p = round((bid + ask) / 2, PRICE_DECIMALS.get(symbol, 2))
            if symbol == self.current_symbol or symbol == self._latest.get("symbol"):
                return live_p
            # Ha az árfolyam alapján azonosítható a kért szimbólum:
            if live_p > 10000.0 and symbol == "BTCUSD":
                return live_p
            if 1500.0 <= live_p < 4000.0 and symbol == "XAUUSD":
                return live_p
            if 4000.0 <= live_p <= 7500.0 and symbol == "US500":
                return live_p
            if live_p < 20.0 and symbol in ["EURUSD", "GBPUSD"]:
                return live_p
        return PRICE_BASE.get(symbol, 0.0)

    def get_all_prices(self) -> dict:
        prices = {}
        live_sym = self._latest.get("symbol")
        for sym in SYMBOLS:
            if sym == live_sym:
                bid = self._latest.get("bid", 0)
                ask = self._latest.get("ask", 0)
                prices[sym] = round((bid + ask) / 2, PRICE_DECIMALS.get(sym, 5))
            else:
                prices[sym] = PRICE_BASE.get(sym, 0)
        return prices

    def close_position(self, ticket: int) -> bool:
        """Pozíció bracket zárása — CLOSE_POS|ticket → EA → BracketClosePosition (SL/TP az ár köré)."""
        pos = next((p for p in self.positions if p.ticket == ticket), None)
        if pos is None:
            logger.warning(f"LiveDataSource: close_position({ticket}) — not found")
            return False
        sent = self.send_command(f"CLOSE_POS|{ticket}")
        return sent

    def close_losses(self) -> int:
        """Minden veszteséges pozíció bracket zárása — egyetlen CLOSE_LOSSES parancs.
        EA oldalon BracketCloseBatch("LOSSES") async PositionModify végzi."""
        sent = self.send_command("CLOSE_LOSSES")
        count = sum(1 for p in self.positions if p.profit < 0) if sent else 0
        logger.info(
            f"LiveDataSource: close_losses() → CLOSE_LOSSES (covers {count} positions)"
        )
        return count

    def close_profit(self) -> int:
        """Minden nyereséges pozíció bracket zárása — egyetlen CLOSE_PROFIT parancs."""
        sent = self.send_command("CLOSE_PROFIT")
        count = sum(1 for p in self.positions if p.profit > 0) if sent else 0
        logger.info(
            f"LiveDataSource: close_profit() → CLOSE_PROFIT (covers {count} positions)"
        )
        return count

    def close_filtered(self, profit_only: bool, order_type: str) -> int:
        """Szűrt pozíciók tömeges bracket zárása — egyetlen batch parancs az EA-nak."""
        target_type = order_type.upper()
        kind = "PROFIT" if profit_only else "LOSS"
        cmd = f"CLOSE_{kind}_{target_type}"
        sent = self.send_command(cmd)
        count = sum(
            1 for p in self.positions
            if p.order_type == target_type and (p.profit > 0 if profit_only else p.profit < 0)
        ) if sent else 0
        logger.info(
            f"LiveDataSource: close_filtered({kind}, {target_type}) → {cmd} (covers {count} positions)"
        )
        return count

    def close_pendings(self) -> int:
        """Minden pending order törlése — egyetlen CLOSE_PENDINGS parancs.
        EA oldalon CancelAllPendingOrders() async OrderDelete végzi."""
        sent = self.send_command("CLOSE_PENDINGS")
        count = len(self.pending_orders) if sent else 0
        logger.info(
            f"LiveDataSource: close_pendings() → CLOSE_PENDINGS (covers {count} pending orders)"
        )
        return count

    def close_pending_short(self) -> int:
        """Short irányú minden pending order törlése — CLOSE_PENDING_SHORT."""
        sent = self.send_command("CLOSE_PENDING_SHORT")
        count = sum(1 for o in self.pending_orders if o.order_type == "SELL") if sent else 0
        logger.info(
            f"LiveDataSource: close_pending_short() → CLOSE_PENDING_SHORT (covers {count} pending orders)"
        )
        return count

    def close_pending_long(self) -> int:
        """Long irányú minden pending order törlése — CLOSE_PENDING_LONG."""
        sent = self.send_command("CLOSE_PENDING_LONG")
        count = sum(1 for o in self.pending_orders if o.order_type == "BUY") if sent else 0
        logger.info(
            f"LiveDataSource: close_pending_long() → CLOSE_PENDING_LONG (covers {count} pending orders)"
        )
        return count

    def close_all(self) -> int:
        """Összes pozíció + pending zárása — CEASE_FIRE parancs (bracket close ALL + cancel ALL)."""
        now = time.time()
        if hasattr(self, '_last_cease_cmd_ts') and now - self._last_cease_cmd_ts < 1.0:
            logger.info("LiveDataSource: close_all() skipped (debounced 1.0s)")
            return 0
        self._last_cease_cmd_ts = now
        sent = self.send_command("CEASE_FIRE")
        count = len(self.positions) + len(self.pending_orders) if sent else 0
        self.ea_params.is_firing = False
        logger.info(f"LiveDataSource: close_all() → CEASE_FIRE (covers {count} items)")
        return count

    def delete_pending_order(self, ticket: int) -> bool:
        """Pending order törlése — CANCEL|price → EA → OrderDelete()."""
        pend = next((p for p in self.pending_orders if p.ticket == ticket), None)
        if pend is None:
            logger.warning(f"LiveDataSource: delete_pending({ticket}) — not found")
            return False
        price = pend.open_price
        sent = self.send_command(f"CANCEL|{price}")
        return sent

    def modify_position(self, ticket: int, sl: float, tp: float) -> bool:
        """Pozíció SL/TP módosítása — MODIFY_POS_SL / MODIFY_POS_TP → EA PositionModify."""
        ok = True
        if sl >= 0:
            ok &= self.send_command(f"MODIFY_POS_SL|{ticket}|{sl}")
        if tp >= 0:
            ok &= self.send_command(f"MODIFY_POS_TP|{ticket}|{tp}")
        logger.info(
            f"LiveDataSource: modify_position({ticket}, sl={sl}, tp={tp}) → sent={ok}"
        )
        return ok

    def toggle_trailing(self, ticket: int, enabled: bool, percent: float = 0.3) -> bool:
        logger.info(
            f"LiveDataSource: toggle_trailing({ticket}, {enabled}) — trailing managed by EA ProfitManager"
        )
        return True

    def fire_grid(self, params) -> int:
        """FIRE TRAP BOTH — bracket entry (STOP+LIMIT both directions, very tight).
        Bracket gomb: egyszerű FIRE parancs, lot méret az ea_params-ból."""
        lot = self.ea_params.lot_size
        sent = self.send_command(f"FIRE|BOTH|{lot}")
        self.ea_params.is_firing = True
        logger.info(f"LiveDataSource: fire_grid() → FIRE|BOTH|{lot} sent={sent}")
        return 2 if sent else 0

    def fire_buy(self, params) -> int:
        """FIRE BUY — direct market entry EURUSD-re és Admiralsra, bracket entry IC Markets US500/XAUUSD-re."""
        lot = self.ea_params.lot_size
        b_val = params.get("bracket_pts", 0.0) if isinstance(params, dict) else 0.0
        force_instant = False
        try:
            force_instant = float(b_val) < 0.0
        except (ValueError, TypeError):
            force_instant = False
        if force_instant or self.is_direct_market_execution():
            sent = self.send_command(f"MARKET_BUY|{lot}")
            self.ea_params.is_firing = True
            logger.info(f"LiveDataSource: fire_buy() DIRECT MARKET BUY ({self.current_symbol}, broker={self.current_broker}) sent={sent}")
            return 1 if sent else 0

        try:
            bracket_dist = float(b_val)
        except (ValueError, TypeError):
            bracket_dist = 0.0
        dec = PRICE_DECIMALS.get(self.current_symbol, 2)
        if bracket_dist > 1e-6:
            sent = self.send_command(f"FIRE|BUY|{lot}|{bracket_dist:.{dec}f}")
        else:
            sent = self.send_command(f"FIRE|BUY|{lot}|0.0")
        self.ea_params.is_firing = True
        logger.info(f"LiveDataSource: fire_buy() bracket_dist={bracket_dist:.{dec}f} sent={sent}")
        return 1 if sent else 0

    def fire_sell(self, params) -> int:
        """FIRE SELL — direct market entry EURUSD-re és Admiralsra, bracket entry IC Markets US500/XAUUSD-re."""
        lot = self.ea_params.lot_size
        b_val = params.get("bracket_pts", 0.0) if isinstance(params, dict) else 0.0
        force_instant = False
        try:
            force_instant = float(b_val) < 0.0
        except (ValueError, TypeError):
            force_instant = False
        if force_instant or self.is_direct_market_execution():
            sent = self.send_command(f"MARKET_SELL|{lot}")
            self.ea_params.is_firing = True
            logger.info(f"LiveDataSource: fire_sell() DIRECT MARKET SELL ({self.current_symbol}, broker={self.current_broker}) sent={sent}")
            return 1 if sent else 0

        try:
            bracket_dist = float(b_val)
        except (ValueError, TypeError):
            bracket_dist = 0.0
        dec = PRICE_DECIMALS.get(self.current_symbol, 2)
        if bracket_dist > 1e-6:
            sent = self.send_command(f"FIRE|SELL|{lot}|{bracket_dist:.{dec}f}")
        else:
            sent = self.send_command(f"FIRE|SELL|{lot}|0.0")
        self.ea_params.is_firing = True
        logger.info(
            f"LiveDataSource: fire_sell() bracket_dist={bracket_dist:.{dec}f} sent={sent}"
        )
        return 1 if sent else 0

    def _sync_ea_params_before_fire(self):
        """EA paraméterek szinkronizálása FIRE előtt — SET_PARAMS + SET_MODE + SET_ENTRY.
        Ez biztosítja, hogy az EA g_panel_xxx változói naprakészek legyenek,
        mielőtt a FIRE parancs feldolgozásra kerül.
        Fontos: a SET_* parancsok a g_panel_xxx globális változókat frissítik,
        amiket a BracketEntry() / FireGrid() használhat."""
        p = self.ea_params
        # SET_PARAMS — lot, mult_start, mult_step, layers, min_dist ($)
        self.send_command(
            f"SET_PARAMS|{p.lot_size}|{p.mult_start}|{p.mult_step}|{p.layers}|{p.min_dist:.2f}"
        )
        # SET_MODE — STOP (BREAKOUT) vagy LIMIT (REVERT)
        self.send_command(f"SET_MODE|{p.fire_mode}")
        # SET_ENTRY — MARKET (INSTANT) vagy PENDING
        self.send_command(f"SET_ENTRY|{p.entry_mode}")
        logger.info(
            f"LiveDataSource: _sync_ea_params_before_fire() — "
            f"lot={p.lot_size} mstart={p.mult_start} mstep={p.mult_step} "
            f"layers={p.layers} mindist={p.min_dist} mode={p.fire_mode} entry={p.entry_mode}"
        )

    def add_grid_positions(self, attack_dir="BOTH", bracket_pts=0.0) -> int:
        """FIRE parancs küldése EA-nak — Admirals és EURUSD/BTCUSD esetén Direct Market, IC Markets US500/XAUUSD-re BRACKET entry."""
        lot = self.ea_params.lot_size
        force_instant = False
        try:
            force_instant = float(bracket_pts) < 0.0
        except (ValueError, TypeError):
            force_instant = False
        if force_instant or self.is_direct_market_execution():
            if attack_dir == "BUY":
                sent = self.send_command(f"MARKET_BUY|{lot}")
                self.ea_params.is_firing = True
                logger.info(f"LiveDataSource: add_grid_positions(BUY) DIRECT MARKET ({self.current_symbol}, broker={self.current_broker}) sent={sent}")
                return 1 if sent else 0
            elif attack_dir == "SELL":
                sent = self.send_command(f"MARKET_SELL|{lot}")
                self.ea_params.is_firing = True
                logger.info(f"LiveDataSource: add_grid_positions(SELL) DIRECT MARKET ({self.current_symbol}, broker={self.current_broker}) sent={sent}")
                return 1 if sent else 0
            else:
                # Direct Market módú instrumentumoknál a BOTH trap nem támogatott (nincs bracket)
                logger.warning(f"LiveDataSource: TRAP BOTH ignored on Direct Market symbol ({self.current_symbol}, broker={self.current_broker})")
                return 0

        try:
            bracket_dist = float(bracket_pts)
        except (ValueError, TypeError):
            bracket_dist = 0.0
        dec = PRICE_DECIMALS.get(self.current_symbol, 2)
        min_threshold = 0.5 * (10 ** -dec)
        if bracket_dist >= min_threshold:
            dist_str = f"{bracket_dist:.{dec}f}".rstrip('0').rstrip('.')
            if not dist_str or dist_str == '0':
                dist_str = f"{bracket_dist:.{dec}f}"
            sent = self.send_command(f"FIRE|{attack_dir}|{lot}|{dist_str}")
        else:
            sent = self.send_command(f"FIRE|{attack_dir}|{lot}|0.0")
        self.ea_params.is_firing = True
        logger.info(
            f"LiveDataSource: add_grid_positions({attack_dir}, bracket_dist={bracket_dist}) sent={sent}"
        )
        return 2 if attack_dir == "BOTH" and sent else (1 if sent else 0)

    def add_strategy_positions(self, attack_dir="BUY") -> int:
        """STRATEGY FIRE — EA eredeti FireGrid() hívás.
        Ez az ALSÓ Strategy BUY/SELL és TRAP BOTH gombok útja:
        SET_PARAMS + SET_MODE + SET_ENTRY, majd FIREGRID|{attack_dir}|{lot}.
        Az EA FireGrid()-et hívja — teljes grid layer-ekkel (pending rétegek a
        beállított layers, mult_start, mult_step, min_dist és MODE/ENTRY szerint).
        Minden instrumentumon (EURUSD, US500, XAUUSD stb.) és mindkét brókernél
        érvényes, az EA belső FireControl modulja automatikusan kezeli a stops_level távolságot."""
        p = self.ea_params
        # Szinkronizáljuk az EA-t — SET_PARAMS + SET_MODE + SET_ENTRY
        self._sync_ea_params_before_fire()
        # FIREGRID parancs — az EA FireGrid()-et hívja g_panel_xxx értékekkel
        lot = p.lot_size
        sent = self.send_command(f"FIREGRID|{attack_dir}|{lot}")
        self.ea_params.is_firing = True
        logger.info(
            f"LiveDataSource: add_strategy_positions({attack_dir}) "
            f"lot={lot} mode={p.fire_mode} entry={p.entry_mode} "
            f"mstart={p.mult_start} mstep={p.mult_step} layers={p.layers} sent={sent}"
        )
        return 1 if sent else 0

    def cease_fire(self):
        """CEASE FIRE — bracket close ALL + cancel ALL pending."""
        self.send_command("CEASE_FIRE")
        self.ea_params.is_firing = False
        logger.info("LiveDataSource: cease_fire() → CEASE_FIRE sent")

    def set_mode(self, mode: str):
        """SET_MODE|STOP vagy SET_MODE|LIMIT."""
        self.ea_params.fire_mode = mode
        self.send_command(f"SET_MODE|{mode}")
        logger.info(f"LiveDataSource: set_mode({mode}) → SET_MODE|{mode}")

    def set_entry(self, entry: str):
        """SET_ENTRY|MARKET vagy SET_ENTRY|PENDING."""
        self.ea_params.entry_mode = entry
        self.send_command(f"SET_ENTRY|{entry}")
        logger.info(f"LiveDataSource: set_entry({entry}) → SET_ENTRY|{entry}")

    def set_params(self, lot: float, mstart: float, mstep: float, layers: int, min_dist: float = None):
        """SET_PARAMS|lot|mstart|mstep|layers|mindist — grid params szinkron EA-val."""
        self.ea_params.lot_size = lot
        self.ea_params.mult_start = mstart
        self.ea_params.mult_step = mstep
        self.ea_params.layers = layers
        if min_dist is not None:
            self.ea_params.min_dist = float(min_dist)
        self.send_command(f"SET_PARAMS|{lot}|{mstart}|{mstep}|{layers}|{self.ea_params.min_dist:.2f}")
        logger.info(f"LiveDataSource: set_params({lot},{mstart},{mstep},{layers},{self.ea_params.min_dist})")

    def set_vsltp(self, vtp: float, vsl: float):
        """SET_VSLTP|vtp|vsl — virtual SL/TP szinkron EA ProfitManager-rel."""
        self.ea_params.virt_tp = vtp
        self.ea_params.virt_sl = vsl
        self.send_command(f"SET_VSLTP|{vtp}|{vsl}")
        logger.info(f"LiveDataSource: set_vsltp({vtp},{vsl})")

    def get_grid_params(self) -> dict:
        p = self.ea_params
        grid_vol = p.lot_size * sum(
            p.mult_start * (p.mult_step**i) for i in range(p.layers)
        )
        return {
            "Lot Size": f"{p.lot_size:.2f}",
            "Mult Start": f"{p.mult_start:.1f}",
            "Mult Step": f"{p.mult_step:.1f}",
            "Layers": f"{p.layers}",
            "Min Dist": f"{p.min_dist:.0f} pts",
            "Fire Mode": p.fire_mode,
            "Entry Mode": p.entry_mode,
            "Virt TP": f"{p.virt_tp:.2f}" if p.virt_tp > 0 else "OFF",
            "Virt SL": f"{p.virt_sl:.2f}" if p.virt_sl > 0 else "OFF",
            "Status": "FIRING" if p.is_firing else "CEASED",
            "Grid Volume": f"{grid_vol:.2f} lots",
        }

    # ── Predikció / Bridge adat lekérdezés ──

    @property
    def is_connected(self) -> bool:
        return self._connected and (time.time() - self._last_update < 10)

    @property
    def connection_status(self) -> str:
        if not self._connected:
            return "OFFLINE"
        age = time.time() - self._last_update
        if age > 10:
            return f"STALE ({age:.0f}s)"
        return "LIVE"

    @property
    def msg_count(self) -> int:
        return self._msg_count

    def get_prediction(self) -> dict:
        """Bridge predikció adatok a panel kijelzéséhez."""
        d = self._latest
        return {
            "signal": SIGNAL_NAMES.get(d.get("signal", 0), "FLAT"),
            "p_long": d.get("p_long", 0.0),
            "p_short": d.get("p_short", 0.0),
            "p_noise": d.get("p_noise", 0.0),
            "regime": d.get("regime", "—"),
            "hurst": d.get("hurst", 0.5),
            "trend_str": d.get("trend_str", 0.0),
            "trend_dir": d.get("trend_dir", 0),
            "hmm_state": d.get("hmm_state_name", "—"),
            "hmm_level": d.get("hmm_level", "normal"),
            "hmm_anomaly": d.get("hmm_anomaly_warning", 0.3),
            "symbol": d.get("symbol", "—"),
            "bid": d.get("bid", 0.0),
            "ask": d.get("ask", 0.0),
            "timestamp": d.get("timestamp", "—"),
        }

    def get_pivots(self) -> dict:
        """Pivot szintek (micro/sec/ter — res/sup)."""
        d = self._latest
        return {
            "res_micro": d.get("res_micro", 0),
            "sup_micro": d.get("sup_micro", 0),
            "res_sec": d.get("res_sec", 0),
            "sup_sec": d.get("sup_sec", 0),
            "res_ter": d.get("res_ter", 0),
            "sup_ter": d.get("sup_ter", 0),
        }

    def shutdown(self):
        self._running = False
        with self._cmd_lock:
            if self._cmd_socket is not None:
                try:
                    self._cmd_socket.close(linger=0)
                except Exception:
                    pass
                self._cmd_socket = None
            if self._cmd_ctx is not None:
                try:
                    self._cmd_ctx.term()
                except Exception:
                    pass
                self._cmd_ctx = None
        logger.info("LiveDataSource: shutting down ZMQ thread")
