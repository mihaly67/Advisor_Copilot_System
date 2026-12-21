#!/usr/bin/env python3
"""
Positions Window — Pozíció kezelő ablak QTableWidget-tel.
Oszlopok: Ticket | Symbol | Type | Volume | Entry | Current | P/L | SL | TP | Trail | Close
"""
import os
os.environ.setdefault('PYQTGRAPH_QT_LIB', 'PyQt6')

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QTableWidget, QTableWidgetItem, QHeaderView, QPushButton,
    QCheckBox, QDoubleSpinBox, QFrame, QAbstractItemView, QAbstractSpinBox,
)
from PyQt6.QtCore import Qt, pyqtSignal, QTimer
from PyQt6.QtGui import QColor

from breeze_theme import BreezeColors, wrap_spinbox_plus_minus
from dummy_data import Position, DummyDataGenerator

COL_TICKET, COL_SYMBOL, COL_TYPE = 0, 1, 2
COL_VOLUME, COL_ENTRY, COL_CURRENT = 3, 4, 5
COL_PL, COL_SL, COL_TP = 6, 7, 8
COL_TRAIL, COL_CLOSE, COL_COUNT = 9, 10, 11
HEADERS = ["Ticket", "Symbol", "Type", "Vol", "Entry", "Current",
           "P/L", "SL", "TP", "Trail", "Close"]


class PositionsWindow(QMainWindow):
    position_closed = pyqtSignal(int)
    position_modified = pyqtSignal(int, float, float)
    trailing_toggled = pyqtSignal(int, bool)

    def __init__(self, data_gen: DummyDataGenerator, parent=None):
        super().__init__(parent)
        self.data_gen = data_gen
        self.setWindowTitle("Positions — Merkava EA")
        self.setMinimumSize(960, 812)
        self.resize(960, 812)
        self._row_ticket_map = {}
        self._pending_rows = set()  # pending sorok sorszámai (nem frissítjük)
        self._sltp_mode = "PRICE"  # "PRICE" vagy "CURRENCY"
        self._init_ui()
        self._refresh_timer = QTimer(self)
        self._refresh_timer.timeout.connect(self._update_prices_only)
        self._refresh_timer.start(100)

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        header_row = QHBoxLayout()
        header_row.setSpacing(8)
        title = QLabel("Open Positions")
        title.setProperty("cssClass", "section")
        header_row.addWidget(title)
        header_row.addStretch()

        # SL/TP mode toggle buttons
        lbl_sltp_mode = QLabel("SL/TP:")
        lbl_sltp_mode.setProperty("cssClass", "dim")
        header_row.addWidget(lbl_sltp_mode)
        self.btn_sltp_price = QPushButton("PRICE")
        self.btn_sltp_price.setCheckable(True)
        self.btn_sltp_price.setChecked(True)
        self.btn_sltp_price.setProperty("cssClass", "btn_sltp")
        self.btn_sltp_price.clicked.connect(lambda: self._on_sltp_mode("PRICE"))
        header_row.addWidget(self.btn_sltp_price)
        self.btn_sltp_currency = QPushButton("CUR")
        self.btn_sltp_currency.setCheckable(True)
        self.btn_sltp_currency.setChecked(False)
        self.btn_sltp_currency.setProperty("cssClass", "btn_sltp")
        self.btn_sltp_currency.clicked.connect(lambda: self._on_sltp_mode("CURRENCY"))
        header_row.addWidget(self.btn_sltp_currency)
        header_row.addSpacing(12)

        self.lbl_count = QLabel("0 positions")
        self.lbl_count.setProperty("cssClass", "dim")
        header_row.addWidget(self.lbl_count)
        layout.addLayout(header_row)

        self.table = QTableWidget(0, COL_COUNT)
        self.table.setHorizontalHeaderLabels(HEADERS)
        self._update_sltp_headers()  # inicializálás: "SL (ár)" / "TP (ár)"
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(30)
        self.table.setShowGrid(False)

        hdr = self.table.horizontalHeader()
        for c in (COL_TICKET, COL_SYMBOL, COL_TYPE, COL_VOLUME,
                  COL_ENTRY, COL_CURRENT, COL_PL, COL_TRAIL, COL_CLOSE):
            hdr.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(COL_SL, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(COL_TP, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table, stretch=1)

        footer = QHBoxLayout()
        sep = QFrame()
        sep.setProperty("cssClass", "separator")
        footer.addWidget(sep)
        self.lbl_total_pl = QLabel("0.00")
        self.lbl_total_pl.setProperty("cssClass", "value")
        footer.addWidget(QLabel("Total P/L:"))
        footer.addWidget(self.lbl_total_pl)
        footer.addSpacing(20)
        self.lbl_pending = QLabel("0 pending")
        self.lbl_pending.setProperty("cssClass", "dim")
        footer.addWidget(QLabel("Pending:"))
        footer.addWidget(self.lbl_pending)
        footer.addSpacing(20)
        self.lbl_losses = QLabel("0 losing")
        self.lbl_losses.setProperty("cssClass", "dim")
        footer.addWidget(QLabel("Losing:"))
        footer.addWidget(self.lbl_losses)
        footer.addStretch()
        btn_close_pendings = QPushButton("CLOSE PENDINGS")
        btn_close_pendings.setProperty("cssClass", "btn_danger")
        btn_close_pendings.setMinimumWidth(140)
        btn_close_pendings.clicked.connect(self._on_close_pendings)
        footer.addWidget(btn_close_pendings)
        btn_close_losses = QPushButton("CLOSE LOSSES")
        btn_close_losses.setProperty("cssClass", "btn_danger")
        btn_close_losses.setMinimumWidth(140)
        btn_close_losses.clicked.connect(self._on_close_losses)
        footer.addWidget(btn_close_losses)
        btn_close_profit = QPushButton("CLOSE PROFIT")
        btn_close_profit.setProperty("cssClass", "btn_close_profit")
        btn_close_profit.setMinimumWidth(140)
        btn_close_profit.clicked.connect(self._on_close_profit)
        footer.addWidget(btn_close_profit)
        layout.addLayout(footer)
        if hasattr(self.data_gen, 'connection_status'):
            self.statusBar().showMessage("🟢 LIVE mode — ZMQ 5557 (bridge → EA/MT5)")
        else:
            self.statusBar().showMessage("Dummy mode — no MT5 connection")

        # ── EMBOSS: drop shadow a fix gombokra (PRICE, CUR, CLOSE PENDINGS, CLOSE LOSSES, CLOSE PROFIT) ──
        self._apply_emboss()

    def _apply_emboss(self):
        """Emboss (domború) effekt: erős drop shadow a fix QPushButton-ekre.
        Qt Style Sheets nem támogatja a box-shadow-t, ezért QGraphicsDropShadowEffect.
        Paraméterek a modern_ui.py referenciából (pyqt-trading-app-ui).
        A kis 'btn_close_row' gombokat (DEL, X) kihagyja — azokat a
        _apply_emboss_small kezeli a rebuild_table-ben."""
        from PyQt6.QtWidgets import QGraphicsDropShadowEffect
        for btn in self.findChildren(QPushButton):
            css_class = btn.property("cssClass")
            if btn.property("noEmboss") or css_class in ("btn_close_row", "btn_spin_step"):
                continue
            effect = QGraphicsDropShadowEffect(btn)
            effect.setBlurRadius(15)
            effect.setOffset(0, 4)
            effect.setColor(QColor(0, 0, 0, 160))
            btn.setGraphicsEffect(effect)

    def _apply_emboss_small(self, btn):
        """Kis gombok (DEL, X — 36×24px) emboss effektje: kisebb árnyék."""
        from PyQt6.QtWidgets import QGraphicsDropShadowEffect
        effect = QGraphicsDropShadowEffect(btn)
        effect.setBlurRadius(6)
        effect.setOffset(0, 2)
        effect.setColor(QColor(0, 0, 0, 120))
        btn.setGraphicsEffect(effect)

    def rebuild_table(self):
        """Teljes tábla újraépítése: aktív pozíciók + elválasztó + pending order-ek."""
        self.table.setRowCount(0)
        self._row_ticket_map.clear()
        self._pending_rows.clear()

        positions = self.data_gen.positions
        pending = self.data_gen.pending_orders

        # Total rows = active + separator(if pending) + pending
        total = len(positions) + (1 if pending else 0) + len(pending)
        self.table.setRowCount(total)

        row = 0
        # 1. Aktív pozíciók
        for pos in positions:
            self._populate_row(row, pos)
            row += 1

        # 2. Elválasztó sor (csak ha van pending)
        if pending:
            self._populate_separator(row, len(pending))
            row += 1

        # 3. Pending order-ek
        for order in pending:
            self._populate_pending_row(row, order)
            self._pending_rows.add(row)
            row += 1

        self._update_summary()

    def _populate_separator(self, row: int, count: int):
        """Elválasztó sor: '── PENDING ORDERS (N) ──' háttér BG_ALT."""
        self._row_ticket_map[row] = None  # nem pozíció
        sep_item = QTableWidgetItem(f"  ⏳ PENDING ORDERS ({count})  ")
        sep_item.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        sep_item.setForeground(QColor(BreezeColors.WARNING))
        f = sep_item.font()
        f.setBold(True)
        f.setItalic(True)
        sep_item.setFont(f)
        sep_item.setBackground(QColor(BreezeColors.BG_ALT))
        # Span az összes oszlopon
        self.table.setSpan(row, 0, 1, COL_COUNT)
        self.table.setItem(row, 0, sep_item)

    def _populate_pending_row(self, row: int, order: Position):
        """Pending order sor — order_kind a Type-ban, DELETE gomb, szürke színek."""
        self._row_ticket_map[row] = order.ticket
        dec = order.decimals

        def make_item(text, color=BreezeColors.TEXT_DIM, bold=False):
            item = QTableWidgetItem(text)
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            item.setForeground(QColor(color))
            if bold:
                f = item.font()
                f.setBold(True)
                item.setFont(f)
            return item

        # Ticket (halvány)
        self.table.setItem(row, COL_TICKET, make_item(str(order.ticket), color=BreezeColors.TEXT_MUTED))
        # Symbol
        self.table.setItem(row, COL_SYMBOL, make_item(order.symbol, color=BreezeColors.TEXT_DIM))
        # Type = order_kind (BUY_STOP / SELL_STOP / BUY_LIMIT / SELL_LIMIT)
        # BUY = erőzöld (#228B22), SELL = téglavörös (#B22222) — irány szerint
        kind_colors = {
            "BUY_STOP":    BreezeColors.FIRE_BUY_C,    # erőzöld
            "BUY_LIMIT":   BreezeColors.FIRE_BUY_C,    # erőzöld
            "SELL_STOP":   BreezeColors.FIRE_SELL_C,   # téglavörös
            "SELL_LIMIT":  BreezeColors.FIRE_SELL_C,   # téglavörös
            "MARKET_BUY":  BreezeColors.FIRE_BUY_C,    # erőzöld
            "MARKET_SELL": BreezeColors.FIRE_SELL_C,   # téglavörös
        }
        type_color = kind_colors.get(order.order_kind, BreezeColors.TEXT_DIM)
        self.table.setItem(row, COL_TYPE, make_item(order.order_kind, color=type_color, bold=True))
        # Volume
        self.table.setItem(row, COL_VOLUME, make_item(f"{order.volume:.2f}"))
        # Entry = open_price (a trigger szint)
        self.table.setItem(row, COL_ENTRY, make_item(f"{order.open_price:.{dec}f}"))
        # Current = "—" (még nem aktiválódott)
        self.table.setItem(row, COL_CURRENT, make_item("—", color=BreezeColors.TEXT_MUTED))
        # P/L = "—" (még nincs)
        self.table.setItem(row, COL_PL, make_item("—", color=BreezeColors.TEXT_MUTED))
        # SL = "—" (EA: SL=0)
        self.table.setItem(row, COL_SL, make_item("—", color=BreezeColors.TEXT_MUTED))
        # TP = "—" (EA: TP=0)
        self.table.setItem(row, COL_TP, make_item("—", color=BreezeColors.TEXT_MUTED))
        # Trail = kikapcsolva (nem szerkeszthető)
        trail_cb = QCheckBox()
        trail_cb.setEnabled(False)
        trail_cb.setChecked(False)
        trail_widget = QWidget()
        trail_layout = QHBoxLayout(trail_widget)
        trail_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        trail_layout.setContentsMargins(0, 0, 0, 0)
        trail_layout.addWidget(trail_cb)
        self.table.setCellWidget(row, COL_TRAIL, trail_widget)
        # Delete gomb (nem Close! — pending order törlése)
        btn_del = QPushButton("DEL")
        btn_del.setProperty("cssClass", "btn_close_row")
        btn_del.setFixedSize(36, 24)
        btn_del.clicked.connect(lambda _, t=order.ticket: self._on_delete_pending(t))
        self._apply_emboss_small(btn_del)
        del_widget = QWidget()
        del_layout = QHBoxLayout(del_widget)
        del_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        del_layout.setContentsMargins(0, 0, 0, 0)
        del_layout.addWidget(btn_del)
        self.table.setCellWidget(row, COL_CLOSE, del_widget)

    def _on_delete_pending(self, ticket: int):
        """Pending order törlése (OrderDelete)."""
        pend = next((p for p in self.data_gen.pending_orders if p.ticket == ticket), None)
        ok = self.data_gen.delete_pending_order(ticket)
        self.rebuild_table()
        if ok and hasattr(self.data_gen, 'send_command'):
            price = pend.open_price if pend else 0
            self.statusBar().showMessage(f"📤 CANCEL|{price} sent to EA (ticket={ticket})", 4000)
        else:
            self.statusBar().showMessage(f"Pending order {ticket} deleted (local)", 3000)

    def _on_sltp_mode(self, mode: str):
        """SL/TP megjelenítési mód váltása: PRICE vagy CURRENCY ($)."""
        self._sltp_mode = mode
        if mode == "PRICE":
            self.btn_sltp_price.setChecked(True)
            self.btn_sltp_currency.setChecked(False)
        else:
            self.btn_sltp_price.setChecked(False)
            self.btn_sltp_currency.setChecked(True)
        self._update_sltp_headers()
        self.rebuild_table()
        self.statusBar().showMessage(f"SL/TP mode → {mode}", 2000)

    def _update_sltp_headers(self):
        """SL/TP oszlopfejlécek frissítése a jelenlegi mód szerint."""
        if self._sltp_mode == "PRICE":
            sl_hdr = "SL (ár)"
            tp_hdr = "TP (ár)"
        else:
            sl_hdr = "SL (cur)"
            tp_hdr = "TP (cur)"
        self.table.setHorizontalHeaderItem(COL_SL, QTableWidgetItem(sl_hdr))
        self.table.setHorizontalHeaderItem(COL_TP, QTableWidgetItem(tp_hdr))

    def _populate_row(self, row: int, pos: Position):
        self._row_ticket_map[row] = pos.ticket
        dec = pos.decimals

        def make_item(text, align=Qt.AlignmentFlag.AlignCenter, color=None, bold=False):
            item = QTableWidgetItem(text)
            item.setTextAlignment(align)
            if color:
                item.setForeground(QColor(color))
            if bold:
                f = item.font()
                f.setBold(True)
                item.setFont(f)
            return item

        self.table.setItem(row, COL_TICKET,
            make_item(str(pos.ticket), color=BreezeColors.TEXT_DIM))
        self.table.setItem(row, COL_SYMBOL, make_item(pos.symbol))
        type_color = BreezeColors.SUCCESS if pos.order_type == "BUY" else BreezeColors.DANGER
        self.table.setItem(row, COL_TYPE, make_item(pos.order_type, color=type_color, bold=True))
        self.table.setItem(row, COL_VOLUME, make_item(f"{pos.volume:.2f}"))
        self.table.setItem(row, COL_ENTRY, make_item(f"{pos.open_price:.{dec}f}"))
        self.table.setItem(row, COL_CURRENT, make_item(f"{pos.current_price:.{dec}f}"))
        pl_color = BreezeColors.SUCCESS if pos.profit >= 0 else BreezeColors.DANGER
        self.table.setItem(row, COL_PL, make_item(f"{pos.profit:+.2f}", color=pl_color, bold=True))

        # SL/TP — mode szerint: PRICE (editable spinbox) vagy CURRENCY ($ spinbox)
        if self._sltp_mode == "PRICE":
            # SL editable spinbox — árszint, suffix jelzi
            sl_spin = QDoubleSpinBox()
            sl_spin.setDecimals(dec)
            sl_spin.setRange(0, 999999)
            sl_spin.setSingleStep(0.01 if dec <= 2 else 0.00001)
            sl_spin.setSuffix("")  # ár módban nincs suffix — sima szám
            sl_spin.setValue(pos.stop_loss if pos.stop_loss else 0)
            sl_spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
            sl_spin.setKeyboardTracking(True)
            sl_spin.valueChanged.connect(lambda v, t=pos.ticket: self._on_sl_changed(t, v))
            self.table.setCellWidget(row, COL_SL, wrap_spinbox_plus_minus(sl_spin, btn_w=20, btn_h=20))

            # TP editable spinbox — árszint
            tp_spin = QDoubleSpinBox()
            tp_spin.setDecimals(dec)
            tp_spin.setRange(0, 999999)
            tp_spin.setSingleStep(0.01 if dec <= 2 else 0.00001)
            tp_spin.setSuffix("")  # ár módban nincs suffix
            tp_spin.setValue(pos.take_profit if pos.take_profit else 0)
            tp_spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
            tp_spin.setKeyboardTracking(True)
            tp_spin.valueChanged.connect(lambda v, t=pos.ticket: self._on_tp_changed(t, v))
            self.table.setCellWidget(row, COL_TP, wrap_spinbox_plus_minus(tp_spin, btn_w=20, btn_h=20))
        else:
            # CURRENCY mode — szerkeszthető spinbox, csak szám (nincs $ prefix)
            sl_dist = self._calc_sl_distance(pos)
            tp_dist = self._calc_tp_distance(pos)

            # SL spinbox (negatív = veszteség küszöb, 0 = OFF)
            sl_spin = QDoubleSpinBox()
            sl_spin.setRange(-10000.0, 0.0)
            sl_spin.setSingleStep(1.0)
            sl_spin.setDecimals(2)
            sl_spin.setSuffix("")   # nincs suffix — sima szám
            sl_spin.setValue(sl_dist)
            sl_spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
            sl_spin.setKeyboardTracking(True)
            sl_spin.valueChanged.connect(lambda v, t=pos.ticket: self._on_sl_currency_changed(t, v))
            self.table.setCellWidget(row, COL_SL, wrap_spinbox_plus_minus(sl_spin, btn_w=20, btn_h=20))

            # TP spinbox (pozitív = profit küszöb, 0 = OFF)
            tp_spin = QDoubleSpinBox()
            tp_spin.setRange(0.0, 10000.0)
            tp_spin.setSingleStep(1.0)
            tp_spin.setDecimals(2)
            tp_spin.setSuffix("")   # nincs suffix — sima szám
            tp_spin.setValue(tp_dist)
            tp_spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
            tp_spin.setKeyboardTracking(True)
            tp_spin.valueChanged.connect(lambda v, t=pos.ticket: self._on_tp_currency_changed(t, v))
            self.table.setCellWidget(row, COL_TP, wrap_spinbox_plus_minus(tp_spin, btn_w=20, btn_h=20))

        # Trail checkbox
        trail_cb = QCheckBox()
        trail_cb.setChecked(pos.trailing_enabled)
        trail_cb.toggled.connect(lambda v, t=pos.ticket: self._on_trail_toggled(t, v))
        trail_widget = QWidget()
        trail_layout = QHBoxLayout(trail_widget)
        trail_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        trail_layout.setContentsMargins(0, 0, 0, 0)
        trail_layout.addWidget(trail_cb)
        self.table.setCellWidget(row, COL_TRAIL, trail_widget)

        # Close button
        btn_close = QPushButton("X")
        btn_close.setProperty("cssClass", "btn_close_row")
        btn_close.setFixedSize(36, 24)
        btn_close.clicked.connect(lambda _, t=pos.ticket: self._on_close_one(t))
        self._apply_emboss_small(btn_close)
        close_widget = QWidget()
        close_layout = QHBoxLayout(close_widget)
        close_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        close_layout.setContentsMargins(2, 2, 2, 2)
        close_layout.addWidget(btn_close)
        self.table.setCellWidget(row, COL_CLOSE, close_widget)

    def _on_close_one(self, ticket: int):
        ok = self.data_gen.close_position(ticket)
        self.position_closed.emit(ticket)
        self.rebuild_table()
        if ok and hasattr(self.data_gen, 'send_command'):
            self.statusBar().showMessage(f"📤 CLOSE_POS|{ticket} sent to EA", 4000)
        else:
            self.statusBar().showMessage(f"Position {ticket} closed (local)", 3000)

    def _on_close_pendings(self):
        closed = self.data_gen.close_pendings()
        self.rebuild_table()
        if hasattr(self.data_gen, 'send_command'):
            self.statusBar().showMessage(f"📤 {closed} CLOSE_PENDINGS commands sent to EA", 4000)
        else:
            self.statusBar().showMessage(f"Closed {closed} pending orders", 3000)

    def _on_close_losses(self):
        closed = self.data_gen.close_losses()
        self.rebuild_table()
        if hasattr(self.data_gen, 'send_command'):
            self.statusBar().showMessage(f"📤 {closed} CLOSE_POS commands sent to EA (losses)", 4000)
        else:
            self.statusBar().showMessage(f"Closed {closed} losing positions", 3000)

    def _on_close_profit(self):
        closed = self.data_gen.close_profit()
        self.rebuild_table()
        if hasattr(self.data_gen, 'send_command'):
            self.statusBar().showMessage(f"📤 {closed} CLOSE_POS commands sent to EA (profit)", 4000)
        else:
            self.statusBar().showMessage(f"Closed {closed} profitable positions", 3000)

    def _on_sl_changed(self, ticket: int, value: float):
        pos = next((p for p in self.data_gen.positions if p.ticket == ticket), None)
        if pos:
            pos.stop_loss = value
            if hasattr(self.data_gen, 'modify_position'):
                self.data_gen.modify_position(ticket, value, -1.0)
            self.position_modified.emit(ticket, value, pos.take_profit)

    def _on_tp_changed(self, ticket: int, value: float):
        pos = next((p for p in self.data_gen.positions if p.ticket == ticket), None)
        if pos:
            pos.take_profit = value
            if hasattr(self.data_gen, 'modify_position'):
                self.data_gen.modify_position(ticket, -1.0, value)
            self.position_modified.emit(ticket, pos.stop_loss, value)

    def _on_sl_currency_changed(self, ticket: int, dollar_value: float):
        """CURRENCY mód: $ érték → árszint konvertálás és tárolás + EA-nak küldés."""
        pos = next((p for p in self.data_gen.positions if p.ticket == ticket), None)
        if pos:
            if dollar_value == 0.0:
                pos.stop_loss = 0.0  # OFF
            else:
                pos.stop_loss = self._sl_currency_to_price(pos, dollar_value)
            if hasattr(self.data_gen, 'modify_position'):
                self.data_gen.modify_position(ticket, pos.stop_loss, -1.0)
            self.position_modified.emit(ticket, pos.stop_loss, pos.take_profit)

    def _on_tp_currency_changed(self, ticket: int, dollar_value: float):
        """CURRENCY mód: $ érték → árszint konvertálás és tárolás + EA-nak küldés."""
        pos = next((p for p in self.data_gen.positions if p.ticket == ticket), None)
        if pos:
            if dollar_value == 0.0:
                pos.take_profit = 0.0  # OFF
            else:
                pos.take_profit = self._tp_currency_to_price(pos, dollar_value)
            if hasattr(self.data_gen, 'modify_position'):
                self.data_gen.modify_position(ticket, -1.0, pos.take_profit)
            self.position_modified.emit(ticket, pos.stop_loss, pos.take_profit)

    def _on_trail_toggled(self, ticket: int, enabled: bool):
        self.data_gen.toggle_trailing(ticket, enabled)
        self.trailing_toggled.emit(ticket, enabled)

    def _calc_sl_distance(self, pos: Position) -> float:
        """SL távolság $-ban (current price-tól)."""
        if not pos.stop_loss:
            return 0.0
        mult = self._get_symbol_mult(pos.symbol)
        if pos.order_type == "BUY":
            raw = (pos.stop_loss - pos.current_price) * pos.volume
        else:
            raw = (pos.current_price - pos.stop_loss) * pos.volume
        return round(raw * mult, 2)

    def _calc_tp_distance(self, pos: Position) -> float:
        """TP távolság $-ban (current price-tól)."""
        if not pos.take_profit:
            return 0.0
        mult = self._get_symbol_mult(pos.symbol)
        if pos.order_type == "BUY":
            raw = (pos.take_profit - pos.current_price) * pos.volume
        else:
            raw = (pos.current_price - pos.take_profit) * pos.volume
        return round(raw * mult, 2)

    def _sl_currency_to_price(self, pos: Position, dollar_sl: float) -> float:
        """$ SL érték → árszint konvertálás (dollar_sl mindig ≤ 0)."""
        mult = self._get_symbol_mult(pos.symbol)
        if pos.order_type == "BUY":
            return round(pos.current_price + (dollar_sl / (pos.volume * mult)), 5)
        else:
            return round(pos.current_price - (dollar_sl / (pos.volume * mult)), 5)

    def _tp_currency_to_price(self, pos: Position, dollar_tp: float) -> float:
        """$ TP érték → árszint konvertálás (dollar_tp mindig ≥ 0)."""
        mult = self._get_symbol_mult(pos.symbol)
        if pos.order_type == "BUY":
            return round(pos.current_price + (dollar_tp / (pos.volume * mult)), 5)
        else:
            return round(pos.current_price - (dollar_tp / (pos.volume * mult)), 5)

    @staticmethod
    def _get_symbol_mult(symbol: str) -> float:
        if symbol == "XAUUSD":
            return 100.0
        elif symbol == "BTCUSD":
            return 1.0
        elif "JPY" in symbol:
            return 100.0
        else:
            return 100000.0

    def _update_prices_only(self):
        """Timer callback — csak árak/P/L frissítése, nem építi újra a táblát.
        DE: ha pending triggerelődött, pending törlődött, vagy ticket set
        változott (live mode: pozíció cserélődött) → rebuild kell!"""
        active = len(self.data_gen.positions)
        pending = len(self.data_gen.pending_orders)
        # Expected rows = active + separator(if pending>0) + pending
        expected = active + (1 if pending > 0 else 0) + pending
        if self.table.rowCount() != expected:
            self.rebuild_table()
            return
        # Live mode: ticket set változás → pozíció cserélődött → rebuild
        if hasattr(self.data_gen, 'connection_status'):
            current_tickets = {p.ticket for p in self.data_gen.positions}
            current_tickets.update(o.ticket for o in self.data_gen.pending_orders)
            row_tickets = {t for t in self._row_ticket_map.values() if t is not None}
            if current_tickets != row_tickets:
                self.rebuild_table()
                return
        if not active:
            self._update_summary()
            return
        for row in range(self.table.rowCount()):
            # Pending sorokat és elválasztót átugorjuk
            if row in self._pending_rows:
                continue
            ticket = self._row_ticket_map.get(row)
            if ticket is None:
                continue  # elválasztó sor
            pos = next((p for p in self.data_gen.positions if p.ticket == ticket), None)
            if pos is None:
                continue
            dec = pos.decimals
            item = self.table.item(row, COL_CURRENT)
            if item:
                item.setText(f"{pos.current_price:.{dec}f}")
            item = self.table.item(row, COL_PL)
            if item:
                item.setText(f"{pos.profit:+.2f}")
                pl_color = BreezeColors.SUCCESS if pos.profit >= 0 else BreezeColors.DANGER
                item.setForeground(QColor(pl_color))
            # SL/TP spinbox frissítése — CSAK PRICE módban, CSAK trailing esetén!
            # CURRENCY módban SOHA nem írjuk felül — a felhasználó által beírt $ érték FIX.
            if self._sltp_mode == "PRICE" and pos.trailing_enabled:
                sl_widget = self.table.cellWidget(row, COL_SL)
                sl_spin = getattr(sl_widget, "_spin", sl_widget)
                if sl_spin and isinstance(sl_spin, QDoubleSpinBox):
                    if abs(sl_spin.value() - pos.stop_loss) > 1e-6:
                        sl_spin.blockSignals(True)
                        sl_spin.setValue(pos.stop_loss)
                        sl_spin.blockSignals(False)
        self._update_summary()

    def _update_summary(self):
        s = self.data_gen.stats
        self.lbl_count.setText(f"{s.positions_count} positions")
        self.lbl_pending.setText(f"{s.pending_count} pending")
        self.lbl_losses.setText(f"{s.losing_positions} losing")
        pl_text = f"{s.floating_pl:+.2f}"
        self.lbl_total_pl.setText(pl_text)
        css = "value_pos" if s.floating_pl >= 0 else "value_neg"
        self.lbl_total_pl.setProperty("cssClass", css)
        self.lbl_total_pl.style().unpolish(self.lbl_total_pl)
        self.lbl_total_pl.style().polish(self.lbl_total_pl)

    def refresh(self):
        self.rebuild_table()

    def closeEvent(self, event):
        """Close gomb → csak elrejtjük, nem zárjuk be teljesen."""
        event.ignore()
        self.hide()
