#!/usr/bin/env python3
"""
Control Panel — Merkava EA kompakt vezérlőpult (Breeze Dark).
Toggle gombok: MODE (STOP/LIMIT) + ENTRY (PENDING/MARKET).
Fire actions: TRAP/BUY/SELL/CEASE/CLOSE PROFIT.
Grid params: QDoubleSpinBox (nem pyqtgraph).
Virtual SL/TP: currency ($-ban).
"""
import os
import time
os.environ.setdefault('PYQTGRAPH_QT_LIB', 'PyQt6')

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QFormLayout,
    QLabel, QPushButton, QGroupBox, QFrame,
    QDoubleSpinBox, QSpinBox, QComboBox, QAbstractSpinBox,
    QDialog, QTableWidget, QTableWidgetItem, QHeaderView,
    QAbstractItemView, QSizePolicy,
)
from PyQt6.QtCore import Qt, pyqtSignal, QTimer
from PyQt6.QtGui import QColor, QShortcut, QKeySequence

from breeze_theme import BreezeColors, wrap_spinbox_plus_minus
from dummy_data import DummyDataGenerator


class ControlPanel(QMainWindow):
    """Kompakt Merkava EA vezérlőpult — Breeze Dark."""

    # ── Strategy toggles ──
    mode_changed = pyqtSignal(str)        # "STOP" vagy "LIMIT"
    entry_changed = pyqtSignal(str)       # "PENDING" vagy "MARKET"
    # ── Fire actions ──
    fire_clicked = pyqtSignal()           # FIRE TRAP (ATTACK_BOTH)
    fire_buy_clicked = pyqtSignal()       # FIRE BUY
    fire_sell_clicked = pyqtSignal()      # FIRE SELL
    cease_clicked = pyqtSignal()          # CEASE FIRE
    close_profit_clicked = pyqtSignal()   # CLOSE PROFIT
    close_profit_sell_clicked = pyqtSignal()
    close_profit_buy_clicked = pyqtSignal()
    close_loss_sell_clicked = pyqtSignal()
    close_loss_buy_clicked = pyqtSignal()
    close_pending_short_clicked = pyqtSignal()
    close_pending_long_clicked = pyqtSignal()
    # ── Parameters ──
    params_changed = pyqtSignal(dict)
    sltp_changed = pyqtSignal(float, float)  # (virt_tp, virt_sl)
    # ── Navigation ──
    show_positions = pyqtSignal()
    # ── Strategy Buy/Sell ──
    strat_buy_clicked = pyqtSignal()
    strat_sell_clicked = pyqtSignal()

    def __init__(self, data_gen: DummyDataGenerator, parent=None):
        super().__init__(parent)
        self.data_gen = data_gen
        self._last_fire_ts = 0.0
        self.setWindowTitle("Merkava Control Panel — Breeze Dark")
        self.setMinimumSize(499, 826)
        self.resize(499, 826)
        self._init_ui()
        init_sym = (os.environ.get("INSTRUMENT") or getattr(self.data_gen, "current_symbol", None) or "EURUSD").upper()
        self._update_symbol_ui_mode(init_sym)
        self._tick_timer = QTimer(self)
        self._tick_timer.timeout.connect(self._on_tick)
        self._tick_timer.start(100)
        self._setup_shortcuts()

    def _setup_shortcuts(self):
        sc = QShortcut(QKeySequence("Ctrl+T"), self)
        sc.activated.connect(self._on_fire_trap)
        sc = QShortcut(QKeySequence("Ctrl+B"), self)
        sc.activated.connect(self._on_fire_buy)
        sc = QShortcut(QKeySequence("Ctrl+S"), self)
        sc.activated.connect(self._on_fire_sell)
        sc = QShortcut(QKeySequence("Ctrl+C"), self)
        sc.activated.connect(self._on_cease)
        sc = QShortcut(QKeySequence("Ctrl+P"), self)
        sc.activated.connect(self.show_positions.emit)
        sc = QShortcut(QKeySequence("Ctrl+M"), self)
        sc.activated.connect(self._on_mode_toggle)
        sc = QShortcut(QKeySequence("Ctrl+E"), self)
        sc.activated.connect(self._on_entry_toggle)
        sc = QShortcut(QKeySequence("Esc"), self)
        sc.activated.connect(lambda: self.statusBar().showMessage(
            "Ctrl+T TRAP Ctrl+B BUY Ctrl+S SELL Ctrl+C CEASE Ctrl+M MODE Ctrl+E ENTRY Ctrl+P POS", 3000))

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(2)  # kicsi spacing = Live Price közel a header-hez

        # ── Header (kompakt: title + mode badge + status badge egy sorban) ──
        header = QHBoxLayout()
        header.setSpacing(8)
        title = QLabel("MERKAVA EA")
        title.setProperty("cssClass", "title")
        header.addWidget(title)
        header.addStretch()
        main_layout.addLayout(header)

        # ── Live Price (csak aktuális instrumentum) ──
        ticker_group = QGroupBox("Live Price")
        ticker_group.setMaximumHeight(54)  # kompakt = Buy Long/Sell Short feljebb kerül
        ticker_layout = QHBoxLayout(ticker_group)
        ticker_layout.setSpacing(8)
        ticker_layout.setContentsMargins(4, 2, 4, 2)
        from dummy_data import (
            PRICE_BASE, PRICE_DECIMALS, SYMBOLS, detect_active_symbol_from_mt5
        )
        self._price_labels = {}
        init_sym = (os.environ.get("INSTRUMENT") or getattr(self.data_gen, "current_symbol", None) or detect_active_symbol_from_mt5()).upper()
        # Instrument selector (szabadon választható / ZMQ szinkron)
        self.cmb_symbol = QComboBox()
        for sym in SYMBOLS:
            self.cmb_symbol.addItem(sym)
        self.cmb_symbol.setCurrentText(init_sym)
        self.cmb_symbol.setEnabled(True)
        self.cmb_symbol.setToolTip("Instrumentum választó — szabadon átkapcsolható")
        self.cmb_symbol.currentTextChanged.connect(self._on_symbol_changed)
        ticker_layout.addWidget(QLabel("Symbol:"))
        ticker_layout.addWidget(self.cmb_symbol)
        ticker_layout.addStretch()
        # Price label (csak a kiválasztott instrumentum)
        _init_dec = PRICE_DECIMALS.get(init_sym, 2)
        _init_base = self.data_gen.get_symbol_price(init_sym) or PRICE_BASE.get(init_sym, 0.0)
        self.lbl_live_price = QLabel(f"{_init_base:.{_init_dec}f}")
        self.lbl_live_price.setProperty("cssClass", "value")
        self.lbl_live_price.setStyleSheet(
            f"font-size: 16px; font-weight: bold; color: {BreezeColors.ACCENT};")
        ticker_layout.addWidget(self.lbl_live_price)
        self._price_labels[init_sym] = self.lbl_live_price
        main_layout.addWidget(ticker_group)

        # ── Fire BUY / SELL (nagy gombok + bracket pts / INSTANT választó) ──
        self.fire_bs_group = QGroupBox("Buy/Sell Bracket / Instant")
        self.fire_bs_group.setMinimumHeight(182)
        self.fire_bs_group.setMaximumHeight(182)  # FIX magasság = nem tolja el a Strategy-t
        fire_bs_outer = QVBoxLayout(self.fire_bs_group)
        fire_bs_outer.setSpacing(4)
        fire_bs_outer.setContentsMargins(6, 2, 6, 6)

        exec_mode_row = QHBoxLayout()
        exec_mode_row.setSpacing(4)
        self.btn_top_bracket = QPushButton("📌 BRACKET")
        self.btn_top_bracket.setCheckable(True)
        self.btn_top_bracket.setChecked(True)
        self.btn_top_bracket.setFixedHeight(22)
        self.btn_top_instant = QPushButton("⚡ INSTANT")
        self.btn_top_instant.setCheckable(True)
        self.btn_top_instant.setFixedHeight(22)
        self.btn_top_bracket.clicked.connect(lambda: self._set_top_exec_mode(False))
        self.btn_top_instant.clicked.connect(lambda: self._set_top_exec_mode(True))
        exec_mode_row.addWidget(self.btn_top_bracket)
        exec_mode_row.addWidget(self.btn_top_instant)
        fire_bs_outer.addLayout(exec_mode_row)

        fire_bs_layout = QHBoxLayout()
        fire_bs_layout.setSpacing(6)
        fire_bs_layout.setContentsMargins(0, 0, 0, 0)
        fire_bs_outer.addLayout(fire_bs_layout)

        # BUY column: Expanding container kitölti a GroupBox-ot
        # FONTOS: ID szelektor (#fire_buy_container) csak a container-re vonatkozik,
        # NEM kaszkádol a gyerek gombokra! (ugyanez a trükk mint a strat_bs_container-nél)
        buy_widget = QWidget()
        buy_widget.setObjectName("fire_buy_container")
        buy_widget.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        buy_widget.setMinimumHeight(121)  # kényszeríti a container-t hogy kitöltse a layout teret
        buy_widget.setStyleSheet("#fire_buy_container { background: transparent; }")
        buy_col = QVBoxLayout(buy_widget)
        buy_col.setSpacing(4)
        buy_col.setContentsMargins(0, 0, 0, 0)  # 0px margin = gomb teljes szélességben (mint strat_bs_row)
        self.btn_fire_buy = QPushButton("BUY")
        self.btn_fire_buy.setProperty("cssClass", "btn_fire_buy")
        self.btn_fire_buy.setMinimumHeight(56)
        self.btn_fire_buy.clicked.connect(self._on_fire_buy)
        buy_col.addWidget(self.btn_fire_buy)
        buy_col.addStretch()  # stretch gomb UTÁN → gomb fent, bracket pts lent
        lbl_bracket_buy = QLabel("Bracket ($):")
        lbl_bracket_buy.setProperty("cssClass", "dim")
        lbl_bracket_buy.setAlignment(Qt.AlignmentFlag.AlignCenter)
        buy_col.addWidget(lbl_bracket_buy)
        self.spin_bracket_buy = QDoubleSpinBox()
        self.spin_bracket_buy.setRange(0.00, 999999.00)
        self.spin_bracket_buy.setSingleStep(0.01)
        self.spin_bracket_buy.setDecimals(2)
        self.spin_bracket_buy.setValue(0.00)  # 0.00 = AUTO
        self.spin_bracket_buy.setSpecialValueText("AUTO")
        self.spin_bracket_buy.setSuffix(" $")
        self.spin_bracket_buy.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.spin_bracket_buy.setKeyboardTracking(True)
        buy_col.addWidget(wrap_spinbox_plus_minus(self.spin_bracket_buy, btn_w=22, btn_h=20))
        fire_bs_layout.addWidget(buy_widget)

        # SELL column: Expanding container kitölti a GroupBox-ot
        # FONTOS: ID szelektor (#fire_sell_container) csak a container-re vonatkozik
        sell_widget = QWidget()
        sell_widget.setObjectName("fire_sell_container")
        sell_widget.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        sell_widget.setMinimumHeight(121)  # kényszeríti a container-t hogy kitöltse a layout teret
        sell_widget.setStyleSheet("#fire_sell_container { background: transparent; }")
        sell_col = QVBoxLayout(sell_widget)
        sell_col.setSpacing(4)
        sell_col.setContentsMargins(0, 0, 0, 0)  # 0px margin = gomb teljes szélességben
        self.btn_fire_sell = QPushButton("SELL")
        self.btn_fire_sell.setProperty("cssClass", "btn_fire_sell")
        self.btn_fire_sell.setMinimumHeight(56)
        self.btn_fire_sell.clicked.connect(self._on_fire_sell)
        sell_col.addWidget(self.btn_fire_sell)
        sell_col.addStretch()  # stretch gomb UTÁN → gomb fent, bracket pts lent
        lbl_bracket_sell = QLabel("Bracket ($):")
        lbl_bracket_sell.setProperty("cssClass", "dim")
        lbl_bracket_sell.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sell_col.addWidget(lbl_bracket_sell)
        self.spin_bracket_sell = QDoubleSpinBox()
        self.spin_bracket_sell.setRange(0.00, 999999.00)
        self.spin_bracket_sell.setSingleStep(0.01)
        self.spin_bracket_sell.setDecimals(2)
        self.spin_bracket_sell.setValue(0.00)  # 0.00 = AUTO
        self.spin_bracket_sell.setSpecialValueText("AUTO")
        self.spin_bracket_sell.setSuffix(" $")
        self.spin_bracket_sell.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.spin_bracket_sell.setKeyboardTracking(True)
        sell_col.addWidget(wrap_spinbox_plus_minus(self.spin_bracket_sell, btn_w=22, btn_h=20))
        fire_bs_layout.addWidget(sell_widget)
        main_layout.addWidget(self.fire_bs_group)

        # ── Strategy: Buy/Sell + MODE + ENTRY toggle ──
        # RAG optimalizált: QSizePolicy(Preferred, Maximum) = nem nyomja össze a Fire Actions-t
        # Gombok a pad felső széléhez emelve: minimális felső margin + AlignTop + padding override
        strategy_group = QGroupBox("Strategy")
        strategy_group.setObjectName("strategy_group")
        strategy_group.setMinimumHeight(150)
        strategy_group.setMaximumHeight(150)
        strategy_group.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        # Padding-top override: csak a title (margin-top 14px) alatti részt minimalizálja
        # ID szelektor = nem kaszkádol a gyerekekre
        strategy_group.setStyleSheet(
            "#strategy_group { padding: 2px 8px 6px 8px; }"
        )
        strategy_outer = QVBoxLayout(strategy_group)
        strategy_outer.setSpacing(2)
        strategy_outer.setContentsMargins(6, 2, 6, 6)

        # Buy/Sell container — gombmagasság = nincs üres hely felettük
        # FONTOS: ID szelektor (#strat_bs_container) csak a container-re vonatkozik,
        # NEM kaszkádol a gyerek gombokra! A "background: transparent;" (sima)
        # Qt-ban ekvivalens * { background: transparent; }-vel → felülírja a gombok
        # background-color: qlineargradient(...)-jét → csak keret látszik!
        strat_bs_widget = QWidget()
        strat_bs_widget.setObjectName("strat_bs_container")
        strat_bs_widget.setFixedHeight(72)
        strat_bs_widget.setStyleSheet("#strat_bs_container { background: transparent; }")
        strat_bs_row = QHBoxLayout(strat_bs_widget)
        strat_bs_row.setContentsMargins(0, 0, 0, 0)
        strat_bs_row.setSpacing(6)
        self.btn_strat_buy = QPushButton("BUY")
        self.btn_strat_buy.setProperty("cssClass", "btn_strat_buy")
        self.btn_strat_buy.setToolTip("Alsó gomb: Strategy Grid indítása BUY irányba (pending rétegek a gridnek megfelelően)")
        self.btn_strat_buy.clicked.connect(self._on_strat_buy)
        strat_bs_row.addWidget(self.btn_strat_buy)
        self.btn_strat_sell = QPushButton("SELL")
        self.btn_strat_sell.setProperty("cssClass", "btn_strat_sell")
        self.btn_strat_sell.setToolTip("Alsó gomb: Strategy Grid indítása SELL irányba (pending rétegek a gridnek megfelelően)")
        self.btn_strat_sell.clicked.connect(self._on_strat_sell)
        strat_bs_row.addWidget(self.btn_strat_sell)
        strategy_outer.addWidget(strat_bs_widget)

        # Stretch → MODE/ENTRY lejjebb kerül, BUY/SELL fent marad
        strategy_outer.addStretch()

        # MODE + ENTRY sor (eredeti)
        strategy_layout = QHBoxLayout()
        strategy_layout.setSpacing(8)

        mode_col = QVBoxLayout()
        mode_col.setSpacing(2)
        lbl_mode = QLabel("MODE")
        lbl_mode.setProperty("cssClass", "dim")
        lbl_mode.setAlignment(Qt.AlignmentFlag.AlignCenter)
        mode_col.addWidget(lbl_mode)
        self.btn_mode = QPushButton("BREAKOUT")
        self.btn_mode.setCheckable(True)
        self.btn_mode.setChecked(False)  # unchecked = BREAKOUT (STOP)
        self.btn_mode.setProperty("cssClass", "btn_mode")
        self.btn_mode.setFixedHeight(22)
        self.btn_mode.clicked.connect(self._on_mode_toggle)
        mode_col.addWidget(self.btn_mode)
        strategy_layout.addLayout(mode_col)

        entry_col = QVBoxLayout()
        entry_col.setSpacing(2)
        lbl_entry = QLabel("ENTRY")
        lbl_entry.setProperty("cssClass", "dim")
        lbl_entry.setAlignment(Qt.AlignmentFlag.AlignCenter)
        entry_col.addWidget(lbl_entry)
        self.btn_entry = QPushButton("INSTANT")
        self.btn_entry.setCheckable(True)
        self.btn_entry.setChecked(True)  # checked = INSTANT (MARKET, EA default)
        self.btn_entry.setProperty("cssClass", "btn_entry")
        self.btn_entry.setFixedHeight(22)
        self.btn_entry.clicked.connect(self._on_entry_toggle)
        entry_col.addWidget(self.btn_entry)
        strategy_layout.addLayout(entry_col)
        strategy_outer.addLayout(strategy_layout)
        main_layout.addWidget(strategy_group)

        # ── Fire Actions: TRAP + CEASE + CLOSE PROFIT (egy sor) ──
        fire_group = QGroupBox("Fire Actions")
        fire_layout = QHBoxLayout(fire_group)
        fire_layout.setSpacing(4)
        fire_layout.setContentsMargins(4, 6, 4, 4)

        self.btn_fire_trap = QPushButton("TRAP BOTH")
        self.btn_fire_trap.setProperty("cssClass", "btn_fire_trap")
        self.btn_fire_trap.clicked.connect(self._on_fire_trap)
        fire_layout.addWidget(self.btn_fire_trap)

        self.btn_cease = QPushButton("CEASE")
        self.btn_cease.setProperty("cssClass", "btn_cease_fire")
        self.btn_cease.clicked.connect(self._on_cease)
        fire_layout.addWidget(self.btn_cease)

        self.btn_close_profit = QPushButton("CLOSE PROFIT")
        self.btn_close_profit.setProperty("cssClass", "btn_close_profit")
        self.btn_close_profit.clicked.connect(self._on_close_profit)
        fire_layout.addWidget(self.btn_close_profit)
        main_layout.addWidget(fire_group)

        # ── Grid Params + Virt SL/TP (side-by-side) ──
        param_container = QHBoxLayout()
        param_container.setSpacing(3)

        # Grid Parameters (QDoubleSpinBox/QSpinBox — nem pyqtgraph!)
        grid_group = QGroupBox("Grid Parameters")
        grid_layout = QFormLayout(grid_group)
        grid_layout.setSpacing(2)
        grid_layout.setContentsMargins(3, 5, 3, 3)
        grid_layout.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self.spin_lot = QDoubleSpinBox()
        self.spin_lot.setRange(0.01, 1000.0)
        self.spin_lot.setSingleStep(0.01)
        self.spin_lot.setDecimals(2)
        self.spin_lot.setValue(self.data_gen.ea_params.lot_size)
        self.spin_lot.setSuffix(" lots")
        self.spin_lot.valueChanged.connect(self._on_params_changed)
        grid_layout.addRow("Lot Size:", wrap_spinbox_plus_minus(self.spin_lot, btn_w=20, btn_h=18))

        self.spin_mult_start = QDoubleSpinBox()
        self.spin_mult_start.setRange(0.0, 1000.0)
        self.spin_mult_start.setSingleStep(0.1)
        self.spin_mult_start.setDecimals(1)
        self.spin_mult_start.setValue(self.data_gen.ea_params.mult_start)
        self.spin_mult_start.setSuffix("x")
        self.spin_mult_start.valueChanged.connect(self._on_params_changed)
        grid_layout.addRow("Mult Start:", wrap_spinbox_plus_minus(self.spin_mult_start, btn_w=20, btn_h=18))

        self.spin_mult_step = QDoubleSpinBox()
        self.spin_mult_step.setRange(0.0, 1000.0)
        self.spin_mult_step.setSingleStep(0.1)
        self.spin_mult_step.setDecimals(1)
        self.spin_mult_step.setValue(self.data_gen.ea_params.mult_step)
        self.spin_mult_step.setSuffix("x")
        self.spin_mult_step.valueChanged.connect(self._on_params_changed)
        grid_layout.addRow("Mult Step:", wrap_spinbox_plus_minus(self.spin_mult_step, btn_w=20, btn_h=18))

        self.spin_layers = QSpinBox()
        self.spin_layers.setRange(1, 100)
        self.spin_layers.setSingleStep(1)
        self.spin_layers.setValue(self.data_gen.ea_params.layers)
        self.spin_layers.setSuffix(" L")
        self.spin_layers.valueChanged.connect(self._on_params_changed)
        grid_layout.addRow("Layers:", wrap_spinbox_plus_minus(self.spin_layers, btn_w=20, btn_h=18))

        self.spin_min_dist = QSpinBox()
        self.spin_min_dist.setRange(1, 999999)
        self.spin_min_dist.setSingleStep(1)
        self.spin_min_dist.setValue(int(self.data_gen.ea_params.min_dist))
        self.spin_min_dist.setSuffix(" pts")
        self.spin_min_dist.valueChanged.connect(self._on_params_changed)
        grid_layout.addRow("Min Dist:", wrap_spinbox_plus_minus(self.spin_min_dist, btn_w=20, btn_h=18))
        param_container.addWidget(grid_group, 58)

        # Virt SL/TP (currency-based — $-ban, 0=OFF)
        virt_group = QGroupBox("Virtual SL/TP")
        virt_layout = QFormLayout(virt_group)
        virt_layout.setSpacing(2)
        virt_layout.setContentsMargins(3, 5, 3, 3)
        virt_layout.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self.spin_vtp = QDoubleSpinBox()
        self.spin_vtp.setRange(0.0, 10000.0)
        self.spin_vtp.setSingleStep(1.0)
        self.spin_vtp.setDecimals(2)
        self.spin_vtp.setValue(self.data_gen.ea_params.virt_tp)
        self.spin_vtp.setKeyboardTracking(True)
        self.spin_vtp.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.spin_vtp.valueChanged.connect(self._on_sltp_changed)
        lbl_vtp = QLabel("TP:")
        lbl_vtp.setStyleSheet(f"color: {BreezeColors.SUCCESS}; font-weight: bold; font-size: 10px;")
        virt_layout.addRow(lbl_vtp, wrap_spinbox_plus_minus(self.spin_vtp, btn_w=20, btn_h=18))

        self.spin_vsl = QDoubleSpinBox()
        self.spin_vsl.setRange(0.0, 10000.0)
        self.spin_vsl.setSingleStep(1.0)
        self.spin_vsl.setDecimals(2)
        self.spin_vsl.setValue(self.data_gen.ea_params.virt_sl)
        self.spin_vsl.setKeyboardTracking(True)
        self.spin_vsl.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.spin_vsl.valueChanged.connect(self._on_sltp_changed)
        lbl_vsl = QLabel("SL:")
        lbl_vsl.setStyleSheet(f"color: {BreezeColors.DANGER}; font-weight: bold; font-size: 10px;")
        virt_layout.addRow(lbl_vsl, wrap_spinbox_plus_minus(self.spin_vsl, btn_w=20, btn_h=18))

        param_container.addWidget(virt_group, 42)
        main_layout.addLayout(param_container)

        # Positions + quick filtered close grid (közvetlenül az Account doboz felett)
        pos_grid = QGridLayout()
        pos_grid.setSpacing(4)
        pos_grid.setContentsMargins(0, 0, 0, 0)
        pos_grid.setColumnStretch(0, 0)
        for col in range(1, 5):
            pos_grid.setColumnStretch(col, 1)

        # Row 0 (CLL SELL és CLL BUY fölött): CPS és CPL ugyanakkora méretben
        pending_specs = [
            (3, "CPS", "btn_danger", "Close Pending Short (all SELL pendings)", self._on_close_pending_short),
            (4, "CPL", "btn_close_profit", "Close Pending Long (all BUY pendings)", self._on_close_pending_long),
        ]
        for col, label, css_cls, tip, handler in pending_specs:
            btn = QPushButton(label)
            btn.setProperty("cssClass", css_cls)
            btn.setProperty("compactShadow", True)
            btn.setMinimumHeight(22)
            btn.setStyleSheet("padding: 4px 4px;")
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            btn.setToolTip(tip)
            btn.clicked.connect(handler)
            pos_grid.addWidget(btn, 0, col)

        # Row 1: POS + CLP SELL, CLP BUY, CLL SELL, CLL BUY
        btn_positions = QPushButton("POS")
        btn_positions.setProperty("cssClass", "btn_accent")
        btn_positions.setProperty("compactShadow", True)
        btn_positions.setFixedWidth(48)
        btn_positions.setMinimumHeight(22)
        btn_positions.setStyleSheet("padding: 3px 4px; font-size: 11px;")
        btn_positions.setToolTip("Positions (Ctrl+P)")
        btn_positions.clicked.connect(self.show_positions.emit)
        pos_grid.addWidget(btn_positions, 1, 0)

        close_specs = [
            ("CLP SELL", "btn_close_profit", "Close Profit Sell", True, "SELL", self.close_profit_sell_clicked),
            ("CLP BUY", "btn_close_profit", "Close Profit Buy", True, "BUY", self.close_profit_buy_clicked),
            ("CLL SELL", "btn_danger", "Close Loss Sell", False, "SELL", self.close_loss_sell_clicked),
            ("CLL BUY", "btn_danger", "Close Loss Buy", False, "BUY", self.close_loss_buy_clicked),
        ]
        for idx, (label, css_cls, tip, profit_only, order_type, sig) in enumerate(close_specs, start=1):
            btn = QPushButton(label)
            btn.setProperty("cssClass", css_cls)
            btn.setProperty("compactShadow", True)
            btn.setMinimumHeight(22)
            btn.setStyleSheet("padding: 4px 4px;")
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            btn.setToolTip(tip)
            btn.clicked.connect(
                lambda _checked=False, p=profit_only, ot=order_type, s=sig: self._on_close_filtered(p, ot, s)
            )
            pos_grid.addWidget(btn, 1, idx)

        main_layout.addLayout(pos_grid)

        # ── Account Stats (kompakt 6×2 grid — 13px betű hogy elférjen) ──
        stats_group = QGroupBox("Account")
        stats_layout = QGridLayout(stats_group)
        stats_layout.setSpacing(1)
        stats_layout.setContentsMargins(4, 4, 4, 2)

        self.lbl_floating_pl = self._add_stat(stats_layout, "Floating P/L", 0, 0)
        self.lbl_realized_pl = self._add_stat(stats_layout, "Realized P/L", 0, 2)
        self.lbl_equity = self._add_stat(stats_layout, "Equity", 1, 0)
        self.lbl_balance = self._add_stat(stats_layout, "Balance", 1, 2)
        self.lbl_margin_used = self._add_stat(stats_layout, "Margin Used", 2, 0)
        self.lbl_free_margin = self._add_stat(stats_layout, "Free Margin", 2, 2)
        self.lbl_positions = self._add_stat(stats_layout, "Positions", 3, 0)
        self.lbl_level = self._add_stat(stats_layout, "Level", 3, 2)
        self.lbl_winrate = self._add_stat(stats_layout, "Win Rate", 4, 0)
        self.lbl_spread = self._add_stat(stats_layout, "Spread", 4, 2)
        self.lbl_session_pl = self._add_stat(stats_layout, "Session P/L", 5, 0)
        self.lbl_total_pl = self._add_stat(stats_layout, "Total P/L", 5, 2)
        main_layout.addWidget(stats_group)

        # Status bar
        if hasattr(self.data_gen, 'connection_status'):
            self.statusBar().showMessage("🟢 Connecting to ZMQ 5557...", 0)
        else:
            self.statusBar().showMessage("Dummy mode — no MT5 connection", 0)
        main_layout.addStretch()

        # ── EMBOSS: drop shadow minden gombra (QGraphicsDropShadowEffect) ──
        # Qt Style Sheets nem támogatja a box-shadow-t, ezért programozottan
        # alkalmazzuk a QGraphicsDropShadowEffect-et minden QPushButton-re.
        self.apply_symbol_scaling(init_sym)
        self._apply_emboss()

    def _apply_emboss(self):
        """Emboss (domború) effekt: erős drop shadow minden QPushButton-re.
        A gombok kiemelkednek a háttérből — 3D megjelenés.
        Qt Style Sheets nem támogatja a box-shadow-t, ezért QGraphicsDropShadowEffect.
        Paraméterek a modern_ui.py referenciából (pyqt-trading-app-ui).
        A Positions gomb (btn_accent) kisebb árnyékot kap, mert közvetlenül
        az Account GroupBox felett van — a nagy árnyék takarná az "Account" szöveget."""
        from PyQt6.QtWidgets import QGraphicsDropShadowEffect
        for btn in self.findChildren(QPushButton):
            css_class = btn.property("cssClass")
            if btn.property("noEmboss") or css_class == "btn_spin_step":
                continue
            effect = QGraphicsDropShadowEffect(btn)
            if css_class == "btn_accent" or btn.property("compactShadow"):
                # Positions sor gombok: kisebb árnyék, nehogy az "Account" címet takarja
                effect.setBlurRadius(6)
                effect.setOffset(0, 2)
                effect.setColor(QColor(0, 0, 0, 120))
            else:
                # Minden más gomb: erős árnyék
                effect.setBlurRadius(15)
                effect.setOffset(0, 4)
                effect.setColor(QColor(0, 0, 0, 160))
            btn.setGraphicsEffect(effect)

    def _add_stat(self, layout, label, row, col):
        lbl_name = QLabel(label)
        lbl_name.setProperty("cssClass", "stat_dim")
        layout.addWidget(lbl_name, row, col)
        lbl_val = QLabel("—")
        lbl_val.setProperty("cssClass", "stat_value")
        layout.addWidget(lbl_val, row, col + 1)
        return lbl_val

    # ── Strategy Toggle Handlers ──
    def _on_mode_toggle(self):
        """MODE toggle: unchecked=BREAKOUT (STOP), checked=REVERT (LIMIT)."""
        is_revert = self.btn_mode.isChecked()
        mode = "LIMIT" if is_revert else "STOP"  # EA belső logika
        display = "REVERT" if is_revert else "BREAKOUT"
        self.btn_mode.setText(display)
        self.data_gen.ea_params.fire_mode = mode
        if hasattr(self.data_gen, 'set_mode'):
            self.data_gen.set_mode(mode)
        self.mode_changed.emit(mode)
        self._update_mode_badge()
        self.statusBar().showMessage(f"MODE → {display} ({mode})", 2000)

    def _on_entry_toggle(self):
        """ENTRY toggle: unchecked=PENDING (előre lefoglalt), checked=INSTANT (MARKET, azonnali)."""
        is_instant = self.btn_entry.isChecked()
        entry = "MARKET" if is_instant else "PENDING"  # EA belső logika
        display = "INSTANT" if is_instant else "PENDING"
        self.btn_entry.setText(display)
        self.data_gen.ea_params.entry_mode = entry
        if hasattr(self.data_gen, 'set_entry'):
            self.data_gen.set_entry(entry)
        self.entry_changed.emit(entry)
        self._update_mode_badge()
        self.statusBar().showMessage(f"ENTRY → {display} ({entry})", 2000)

    # ── Strategy Buy/Sell Handlers ──
    def _on_strat_buy(self):
        """Strategy BUY — teljes grid elhelyezés BUY irányba."""
        now = time.time()
        if now - self._last_fire_ts < 1.0:
            self.statusBar().showMessage("⏳ Cooldown aktív — kérem várjon egy pillanatot!", 1500)
            return
        self._last_fire_ts = now
        self.data_gen.ea_params.is_firing = True
        if hasattr(self.data_gen, 'add_strategy_positions'):
            created = self.data_gen.add_strategy_positions("BUY")
        else:
            created = self.data_gen.add_grid_positions("BUY")
        self._set_firing_status(True)
        self.strat_buy_clicked.emit()
        self._update_stats()
        p = self.data_gen.ea_params
        market_n = len([x for x in self.data_gen.positions if x.ticket > 500000])
        pending_n = len(self.data_gen.pending_orders)
        if pending_n > 0:
            kinds = set(o.order_kind for o in self.data_gen.pending_orders)
            kind_str = ", ".join(sorted(kinds))
        else:
            kind_str = "MARKET only"
        mode_str = "BREAKOUT" if p.fire_mode == "STOP" else "REVERT"
        entry_str = "INSTANT" if p.entry_mode == "MARKET" else "PENDING"
        layers_str = f"L{p.layers}"
        self.statusBar().showMessage(
            f"STRAT BUY — {mode_str} {entry_str} {layers_str} | {market_n} market + {pending_n} pending ({kind_str})", 5000)

    def _on_strat_sell(self):
        """Strategy SELL — teljes grid elhelyezés SELL irányba."""
        now = time.time()
        if now - self._last_fire_ts < 1.0:
            self.statusBar().showMessage("⏳ Cooldown aktív — kérem várjon egy pillanatot!", 1500)
            return
        self._last_fire_ts = now
        self.data_gen.ea_params.is_firing = True
        if hasattr(self.data_gen, 'add_strategy_positions'):
            created = self.data_gen.add_strategy_positions("SELL")
        else:
            created = self.data_gen.add_grid_positions("SELL")
        self._set_firing_status(True)
        self.strat_sell_clicked.emit()
        self._update_stats()
        p = self.data_gen.ea_params
        market_n = len([x for x in self.data_gen.positions if x.ticket > 500000])
        pending_n = len(self.data_gen.pending_orders)
        if pending_n > 0:
            kinds = set(o.order_kind for o in self.data_gen.pending_orders)
            kind_str = ", ".join(sorted(kinds))
        else:
            kind_str = "MARKET only"
        mode_str = "BREAKOUT" if p.fire_mode == "STOP" else "REVERT"
        entry_str = "INSTANT" if p.entry_mode == "MARKET" else "PENDING"
        layers_str = f"L{p.layers}"
        self.statusBar().showMessage(
            f"STRAT SELL — {mode_str} {entry_str} {layers_str} | {market_n} market + {pending_n} pending ({kind_str})", 5000)

    def _update_mode_badge(self):
        """Frissíti a mode·entry badge-t a header-ben (eltávolítva)."""
        pass

    # ── Fire Action Handlers ──
    def _on_fire_trap(self):
        """TRAP BOTH — BUY + SELL irányba grid elhelyezés (attack_dir=BOTH)."""
        now = time.time()
        if now - self._last_fire_ts < 1.0:
            self.statusBar().showMessage("⏳ Cooldown aktív — kérem várjon egy pillanatot!", 1500)
            return
        self._last_fire_ts = now
        self.data_gen.ea_params.is_firing = True
        if hasattr(self.data_gen, 'add_strategy_positions'):
            created = self.data_gen.add_strategy_positions("BOTH")
        else:
            created = self.data_gen.add_grid_positions("BOTH")
        self._set_firing_status(True)
        self.fire_clicked.emit()
        self._update_stats()
        p = self.data_gen.ea_params
        market_n = len([x for x in self.data_gen.positions if x.ticket > 500000])
        pending_n = len(self.data_gen.pending_orders)
        mode_str = "BREAKOUT (STOP)" if p.fire_mode == "STOP" else "REVERT (LIMIT)"
        entry_str = "INSTANT" if p.entry_mode == "MARKET" else "PENDING"
        self.statusBar().showMessage(
            f"TRAP BOTH — {mode_str} {entry_str} | {market_n} market + {pending_n} pending", 5000)

    def _set_top_exec_mode(self, is_instant: bool):
        """Felső BUY/SELL végrehajtási mód váltása: BRACKET (pending/auto) vs INSTANT (azonnali piaci)."""
        self.btn_top_instant.setChecked(is_instant)
        self.btn_top_bracket.setChecked(not is_instant)
        self.spin_bracket_buy.setEnabled(not is_instant)
        self.spin_bracket_sell.setEnabled(not is_instant)
        mode_lbl = "⚡ INSTANT (piaci belépő)" if is_instant else "📌 BRACKET ($)"
        self.statusBar().showMessage(f"Felső BUY/SELL mód: {mode_lbl}", 3000)

    def _on_fire_buy(self):
        """BUY LONG — INSTANT választás esetén azonnali piaci vétel, egyébként bracket/auto."""
        now = time.time()
        if now - self._last_fire_ts < 1.0:
            self.statusBar().showMessage("⏳ Cooldown aktív — kérem várjon egy pillanatot!", 1500)
            return
        self._last_fire_ts = now
        force_instant = hasattr(self, "btn_top_instant") and self.btn_top_instant.isChecked()
        bracket_dist = -1.0 if force_instant else float(self.spin_bracket_buy.value())
        self.data_gen.ea_params.is_firing = True
        created = self.data_gen.add_grid_positions("BUY", bracket_dist)
        self._set_firing_status(True)
        self.fire_buy_clicked.emit()
        self._update_stats()
        p = self.data_gen.ea_params
        market_n = len([x for x in self.data_gen.positions if x.ticket > 500000])
        pending_n = len(self.data_gen.pending_orders)
        if pending_n > 0:
            kinds = set(o.order_kind for o in self.data_gen.pending_orders)
            kind_str = ", ".join(sorted(kinds))
        else:
            kind_str = "MARKET only"
        mode_str = "BREAKOUT" if p.fire_mode == "STOP" else "REVERT"
        dec = getattr(self, '_decimals', 2)
        unit = "p" if dec == 5 else "$"
        is_direct = force_instant or self.is_direct_market_mode()
        dist_str = "INSTANT" if is_direct else ("AUTO" if bracket_dist <= 0.0 else f"{bracket_dist:.{dec}f} {unit}")
        self.statusBar().showMessage(
            f"BUY LONG ({dist_str}) — {mode_str} | {market_n} market + {pending_n} pending ({kind_str})", 5000)

    def _on_fire_sell(self):
        """SELL SHORT — INSTANT választás esetén azonnali piaci eladás, egyébként bracket/auto."""
        now = time.time()
        if now - self._last_fire_ts < 1.0:
            self.statusBar().showMessage("⏳ Cooldown aktív — kérem várjon egy pillanatot!", 1500)
            return
        self._last_fire_ts = now
        force_instant = hasattr(self, "btn_top_instant") and self.btn_top_instant.isChecked()
        bracket_dist = -1.0 if force_instant else float(self.spin_bracket_sell.value())
        self.data_gen.ea_params.is_firing = True
        created = self.data_gen.add_grid_positions("SELL", bracket_dist)
        self._set_firing_status(True)
        self.fire_sell_clicked.emit()
        self._update_stats()
        p = self.data_gen.ea_params
        market_n = len([x for x in self.data_gen.positions if x.ticket > 500000])
        pending_n = len(self.data_gen.pending_orders)
        if pending_n > 0:
            kinds = set(o.order_kind for o in self.data_gen.pending_orders)
            kind_str = ", ".join(sorted(kinds))
        else:
            kind_str = "MARKET only"
        mode_str = "BREAKOUT" if p.fire_mode == "STOP" else "REVERT"
        dec = getattr(self, '_decimals', 2)
        unit = "p" if dec == 5 else "$"
        is_direct = force_instant or self.is_direct_market_mode()
        dist_str = "INSTANT" if is_direct else ("AUTO" if bracket_dist <= 0.0 else f"{bracket_dist:.{dec}f} {unit}")
        self.statusBar().showMessage(
            f"SELL SHORT ({dist_str}) — {mode_str} | {market_n} market + {pending_n} pending ({kind_str})", 5000)

    def _on_cease(self):
        """CEASE FIRE — grid leállítás + összes pozíció zárása + pending törlése."""
        now = time.time()
        if hasattr(self, '_last_cease_ts') and now - self._last_cease_ts < 1.0:
            self.statusBar().showMessage("⚠️ CEASE folyamatban van (debounce 1.0s)...", 1500)
            return
        self._last_cease_ts = now
        self.data_gen.ea_params.is_firing = False
        closed = self.data_gen.close_all()
        self._set_firing_status(False)
        self.cease_clicked.emit()
        self._update_stats()
        self.statusBar().showMessage(f"CEASE FIRE — closed {closed} positions/orders", 3000)

    def _on_close_profit(self):
        """CLOSE PROFIT — csak nyereséges pozíciók zárása."""
        closed = self.data_gen.close_profit()
        self.close_profit_clicked.emit()
        self._update_stats()
        self.statusBar().showMessage(f"CLOSE PROFIT — closed {closed} positions", 3000)

    def _on_close_filtered(self, profit_only: bool, order_type: str, signal):
        """Szűrt zárás (CLP/CLL + BUY/SELL)."""
        closed = self.data_gen.close_filtered(profit_only, order_type)
        signal.emit()
        self._update_stats()
        kind = "PROFIT" if profit_only else "LOSS"
        self.statusBar().showMessage(
            f"CLOSE {kind} {order_type} — closed {closed} positions", 3000
        )

    def _on_close_pending_short(self):
        """CPS — short irányú minden pending order törlése."""
        closed = self.data_gen.close_pending_short()
        self.close_pending_short_clicked.emit()
        self._update_stats()
        self.statusBar().showMessage(f"CPS — deleted {closed} short pending orders", 3000)

    def _on_close_pending_long(self):
        """CPL — long irányú minden pending order törlése."""
        closed = self.data_gen.close_pending_long()
        self.close_pending_long_clicked.emit()
        self._update_stats()
        self.statusBar().showMessage(f"CPL — deleted {closed} long pending orders", 3000)

    def _set_firing_status(self, is_firing: bool):
        """Firing status badge (eltávolítva a header-ből)."""
        pass

    # ── Parameter Handlers ──
    def _on_params_changed(self):
        """Grid paraméterek változása — frissíti EAParams + emitál + szinkron EA-val."""
        p = self.data_gen.ea_params
        p.lot_size = self.spin_lot.value()
        p.mult_start = self.spin_mult_start.value()
        p.mult_step = self.spin_mult_step.value()
        p.layers = self.spin_layers.value()
        p.min_dist = float(self.spin_min_dist.value())
        if hasattr(self.data_gen, 'set_params'):
            self.data_gen.set_params(p.lot_size, p.mult_start, p.mult_step, p.layers, p.min_dist)
        params = {
            "lot_size": p.lot_size,
            "mult_start": p.mult_start,
            "mult_step": p.mult_step,
            "layers": p.layers,
            "min_dist": p.min_dist,
            "fire_mode": p.fire_mode,
            "entry_mode": p.entry_mode,
            "is_firing": p.is_firing,
        }
        self.params_changed.emit(params)

    def _on_sltp_changed(self):
        """Virtual SL/TP változása — currency-based ($) + szinkron EA ProfitManager-rel."""
        vtp = self.spin_vtp.value()
        vsl = self.spin_vsl.value()
        self.data_gen.ea_params.virt_tp = vtp
        self.data_gen.ea_params.virt_sl = vsl
        if hasattr(self.data_gen, 'set_vsltp'):
            self.data_gen.set_vsltp(vtp, vsl)
        self.sltp_changed.emit(vtp, vsl)
        tp_str = f"{vtp:.2f}" if vtp > 0 else "OFF"
        sl_str = f"{vsl:.2f}" if vsl > 0 else "OFF"
        self.statusBar().showMessage(f"Virt TP={tp_str}  Virt SL={sl_str}", 2000)

    def _on_ea_grid(self):
        """EA GRID paraméter dialog megjelenítése."""
        params = self.data_gen.get_grid_params()
        dlg = QDialog(self)
        dlg.setWindowTitle("EA Grid Parameters")
        dlg.setMinimumSize(380, 460)
        layout = QVBoxLayout(dlg)
        layout.setContentsMargins(12, 12, 12, 12)
        title = QLabel("V3 EA Grid Configuration")
        title.setProperty("cssClass", "section")
        layout.addWidget(title)

        table = QTableWidget(len(params), 2)
        table.setHorizontalHeaderLabels(["Parameter", "Value"])
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for i, (k, v) in enumerate(params.items()):
            ki = QTableWidgetItem(k)
            ki.setForeground(QColor(BreezeColors.TEXT_DIM))
            vi = QTableWidgetItem(str(v))
            f = vi.font()
            f.setBold(True)
            vi.setFont(f)
            if k == "Status" and "FIRING" in str(v):
                vi.setForeground(QColor(BreezeColors.SUCCESS))
            elif k == "Status":
                vi.setForeground(QColor(BreezeColors.DANGER))
            table.setItem(i, 0, ki)
            table.setItem(i, 1, vi)
        layout.addWidget(table, stretch=1)

        btn_close = QPushButton("Close")
        btn_close.clicked.connect(dlg.accept)
        layout.addWidget(btn_close)
        dlg.exec()

    def _on_refresh(self):
        self.data_gen._recalc_stats()
        self._update_stats()
        self.statusBar().showMessage("Panel refreshed", 2000)

    def apply_symbol_scaling(self, symbol: str):
        """BTCUSD, XAUUSD, US500 és EURUSD teljesen nyitott, szabad skálázás — 0.01 $ finomhangolás."""
        s = str(symbol).upper()
        if any(k in s for k in ["US500", "SP500", "SPX", "USA500"]):
            sym_key = "US500"
        elif "BTC" in s:
            sym_key = "BTCUSD"
        elif "EUR" in s and "USD" in s:
            sym_key = "EURUSD"
        elif "GBP" in s:
            sym_key = "GBPUSD"
        else:
            sym_key = "XAUUSD"

        if sym_key == "BTCUSD":
            self._decimals = 2
            # BTCUSD: 1 point = $0.01. Teljesen szabad 0.01 $-os finomhangolás!
            self.spin_bracket_buy.setDecimals(2)
            self.spin_bracket_buy.setRange(0.00, 999999.00)
            self.spin_bracket_buy.setSingleStep(0.01)  # 0.01 $ finom lépésköz!
            self.spin_bracket_buy.setSuffix(" $")
            self.spin_bracket_buy.setValue(0.00)  # AUTO
            self.spin_bracket_sell.setDecimals(2)
            self.spin_bracket_sell.setRange(0.00, 999999.00)
            self.spin_bracket_sell.setSingleStep(0.01)  # 0.01 $ finom lépésköz!
            self.spin_bracket_sell.setSuffix(" $")
            self.spin_bracket_sell.setValue(0.00)  # AUTO

            self.spin_min_dist.setRange(1, 999999)
            self.spin_min_dist.setSingleStep(1)   # 1 pont lépésköz, szabadon állítható!
            self.spin_min_dist.setValue(4000)     # 4000 pts = $40.00
            self.spin_mult_start.setRange(0.0, 1000.0)
            self.spin_mult_start.setSingleStep(0.1)
            self.spin_mult_start.setValue(1.0)
            self.spin_mult_step.setRange(0.0, 1000.0)
            self.spin_mult_step.setSingleStep(0.1)
            self.spin_mult_step.setValue(1.0)
            self.spin_layers.setRange(1, 100)
            self.spin_layers.setSingleStep(1)
            self.spin_layers.setValue(5)
            self.spin_lot.setRange(0.01, 1000.0)
            self.spin_lot.setSingleStep(0.01)
            self.spin_lot.setValue(0.01)
        elif sym_key == "US500":
            self._decimals = 2
            # US500 (SPX 500 CFD): 1 pont = 0.01 index pont ($0.01). Min trade méret: 0.10 lot! Szabad 0.01 pt lépésköz!
            self.spin_bracket_buy.setDecimals(2)
            self.spin_bracket_buy.setRange(0.00, 999999.00)
            self.spin_bracket_buy.setSingleStep(0.01)  # 0.01 pt szabad finomhangolás!
            self.spin_bracket_buy.setSuffix(" pt")
            self.spin_bracket_buy.setValue(0.00)  # AUTO
            self.spin_bracket_sell.setDecimals(2)
            self.spin_bracket_sell.setRange(0.00, 999999.00)
            self.spin_bracket_sell.setSingleStep(0.01)  # 0.01 pt szabad finomhangolás!
            self.spin_bracket_sell.setSuffix(" pt")
            self.spin_bracket_sell.setValue(0.00)  # AUTO

            self.spin_min_dist.setRange(1, 999999)
            self.spin_min_dist.setSingleStep(1)
            self.spin_min_dist.setValue(50)       # 50 pts = 0.50 index pont (spread szint)
            self.spin_mult_start.setRange(0.0, 1000.0)
            self.spin_mult_start.setSingleStep(0.1)
            self.spin_mult_start.setValue(1.0)
            self.spin_mult_step.setRange(0.0, 1000.0)
            self.spin_mult_step.setSingleStep(0.1)
            self.spin_mult_step.setValue(1.0)
            self.spin_layers.setRange(1, 100)
            self.spin_layers.setSingleStep(1)
            self.spin_layers.setValue(5)
            self.spin_lot.setRange(0.01, 1000.0)
            self.spin_lot.setSingleStep(0.01)
            self.spin_lot.setValue(0.10)          # Broker minimum lot méret: 0.10 lot!
        elif sym_key in ["EURUSD", "GBPUSD"]:
            self._decimals = 5
            # Forex: 5 tizedes, 1 pont = 0.00001, 1 pip = 10 pont = 0.00010. Szabad 0.00001 pt lépésköz!
            self.spin_bracket_buy.setDecimals(5)
            self.spin_bracket_buy.setRange(0.00000, 999.00000)
            self.spin_bracket_buy.setSingleStep(0.00001)  # 1 pont (0.00001) szabad lépésköz!
            self.spin_bracket_buy.setSuffix(" pt")
            self.spin_bracket_buy.setValue(0.00000)  # AUTO
            self.spin_bracket_sell.setDecimals(5)
            self.spin_bracket_sell.setRange(0.00000, 999.00000)
            self.spin_bracket_sell.setSingleStep(0.00001)  # 1 pont (0.00001) szabad lépésköz!
            self.spin_bracket_sell.setSuffix(" pt")
            self.spin_bracket_sell.setValue(0.00000)  # AUTO

            self.spin_min_dist.setRange(1, 999999)
            self.spin_min_dist.setSingleStep(1)
            self.spin_min_dist.setValue(20)       # 20 pts = 2.0 pips (0.00020)
            self.spin_mult_start.setRange(0.0, 1000.0)
            self.spin_mult_start.setSingleStep(0.1)
            self.spin_mult_start.setValue(1.0)
            self.spin_mult_step.setRange(0.0, 1000.0)
            self.spin_mult_step.setSingleStep(0.1)
            self.spin_mult_step.setValue(1.0)
            self.spin_layers.setRange(1, 100)
            self.spin_layers.setSingleStep(1)
            self.spin_layers.setValue(5)
            self.spin_lot.setRange(0.01, 1000.0)
            self.spin_lot.setSingleStep(0.01)
            self.spin_lot.setValue(0.01)
        else:
            self._decimals = 2
            # XAUUSD: 1 point = $0.01.
            self.spin_bracket_buy.setDecimals(2)
            self.spin_bracket_buy.setRange(0.00, 999999.00)
            self.spin_bracket_buy.setSingleStep(0.01)
            self.spin_bracket_buy.setSuffix(" $")
            self.spin_bracket_buy.setValue(0.00)  # AUTO mód alapértelmezettként
            self.spin_bracket_sell.setDecimals(2)
            self.spin_bracket_sell.setRange(0.00, 999999.00)
            self.spin_bracket_sell.setSingleStep(0.01)
            self.spin_bracket_sell.setSuffix(" $")
            self.spin_bracket_sell.setValue(0.00)  # AUTO mód alapértelmezettként

            self.spin_min_dist.setRange(1, 999999)
            self.spin_min_dist.setSingleStep(1)
            self.spin_min_dist.setValue(100)      # 100 pts = $1.00
            self.spin_mult_start.setRange(0.0, 1000.0)
            self.spin_mult_start.setSingleStep(0.1)
            self.spin_mult_start.setValue(1.0)
            self.spin_mult_step.setRange(0.0, 1000.0)
            self.spin_mult_step.setSingleStep(0.1)
            self.spin_mult_step.setValue(1.0)
            self.spin_layers.setRange(1, 100)
            self.spin_layers.setSingleStep(1)
            self.spin_layers.setValue(5)
            self.spin_lot.setRange(0.01, 1000.0)
            self.spin_lot.setSingleStep(0.01)
            self.spin_lot.setValue(0.01)
        # Frissítjük az ea_params belső min_dist és egyéb értékeit is
        if hasattr(self.data_gen, 'ea_params'):
            p = self.data_gen.ea_params
            p.min_dist = float(self.spin_min_dist.value())
            p.mult_start = float(self.spin_mult_start.value())
            p.mult_step = float(self.spin_mult_step.value())
            p.layers = int(self.spin_layers.value())
            p.lot_size = float(self.spin_lot.value())
            if hasattr(self.data_gen, 'set_params'):
                self.data_gen.set_params(p.lot_size, p.mult_start, p.mult_step, p.layers, p.min_dist)

    def _on_tick(self):
        """Periodikus frissítés — live mode: ZMQ frissíti az adatot."""
        if not hasattr(self.data_gen, 'connection_status'):
            self.data_gen.tick()  # dummy mode only
        # Automata szimbólum-érzékelés a data_gen-ből
        curr_sym = getattr(self.data_gen, 'current_symbol', None)
        if curr_sym and self.cmb_symbol.currentText() != curr_sym:
            self.cmb_symbol.setCurrentText(curr_sym)
            self._on_symbol_changed(curr_sym)
        self._update_stats()
        self._update_live_status()

    def _update_live_status(self):
        """Live mode: connection status + CMD 5558 + MT5 rejection alert frissítés."""
        if not hasattr(self.data_gen, 'connection_status'):
            return
        status = self.data_gen.connection_status
        msg_count = self.data_gen.msg_count
        alert = (
            self.data_gen.get_mt5_trade_alert(max_age_sec=35.0)
            if hasattr(self.data_gen, 'get_mt5_trade_alert')
            else None
        )
        cmd_ok = getattr(self.data_gen, 'cmd_channel_ok', True)
        sb = self.statusBar()
        if alert:
            reason = alert.get("reason", "Hiba")
            mt5_time = alert.get("mt5_time", "")
            sb.setStyleSheet("background-color: #7c2d12; color: #fef08a; font-weight: bold;")
            sb.showMessage(
                f"⚠️ MT5 ELUTASÍTOTTA: [{reason}] ({mt5_time}) | ZMQ 5557/5558", 0)
        elif not cmd_ok:
            sb.setStyleSheet("background-color: #7f1d1d; color: #fecaca; font-weight: bold;")
            sb.showMessage("🔴 CMD 5558 HIBA — újracsatlakozás...", 0)
        elif status == "LIVE":
            sb.setStyleSheet("")
            sb.showMessage(
                f"🟢 LIVE | CMD 5558 OK | msgs: {msg_count}", 0)
        else:
            sb.setStyleSheet("background-color: #7f1d1d; color: #fecaca; font-weight: bold;")
            sb.showMessage(
                f"🔴 {status} | ZMQ 5557 disconnected", 0)

    def _set_stat(self, label, value_str, positive=None):
        label.setText(value_str)
        if positive is not None:
            css = "stat_value_pos" if positive else "stat_value_neg"
        else:
            css = "stat_value"
        label.setProperty("cssClass", css)
        label.style().unpolish(label)
        label.style().polish(label)

    def _update_stats(self):
        s = self.data_gen.stats
        self._set_stat(self.lbl_floating_pl,
            f"{s.floating_pl:+.2f}", positive=(s.floating_pl >= 0))
        self._set_stat(self.lbl_realized_pl,
            f"{s.realized_pl:+.2f}", positive=(s.realized_pl >= 0))
        self._set_stat(self.lbl_equity, f"{s.equity:.2f}")
        self._set_stat(self.lbl_balance, f"{s.balance:.2f}")
        self._set_stat(self.lbl_margin_used, f"{s.margin_used:.2f}")
        self._set_stat(self.lbl_free_margin, f"{s.free_margin:.2f}")
        # Positions + Pending count egy mezőben
        if s.pending_count > 0:
            self._set_stat(self.lbl_positions, f"{s.positions_count} ({s.pending_count} pending)")
        else:
            self._set_stat(self.lbl_positions, f"{s.positions_count}")
        # Level (margin_level %) + Spread (ask-bid, szimbólum decimálisaival)
        self._set_stat(self.lbl_level, f"{s.margin_level:.1f}%")
        self._set_stat(self.lbl_winrate, f"{s.win_rate:.1f}%")
        from dummy_data import PRICE_DECIMALS
        _dec = PRICE_DECIMALS.get(self.cmb_symbol.currentText(), 5)
        self._set_stat(self.lbl_spread, f"{s.spread:.{_dec}f}")
        # Session P/L (g_session_realized_pl) + Total P/L (realized + floating)
        self._set_stat(self.lbl_session_pl,
            f"{s.session_pl:+.2f}", positive=(s.session_pl >= 0))
        self._set_stat(self.lbl_total_pl,
            f"{s.total_pl:+.2f}", positive=(s.total_pl >= 0))
        self._update_price_ticker()

    def is_direct_market_mode(self, symbol: str = None) -> bool:
        """Közvetlen piaci végrehajtás (Direct Market / Bracket OFF) meghatározása:
        - Ha a bróker Admirals (minden instrumentumon Bracket OFF a túl nagy Stops Level miatt)
        - Vagy BRACKET_MODE == 'OFF' környezeti változó
        - Vagy Admirals brókerszimbólum (pl. XAUUSD-Z, [SP500])
        - Vagy IC Marketsen közvetlen piaci párok (EURUSD, BTCUSD, GBPUSD, USDJPY, AUDUSD)
        """
        if hasattr(self.data_gen, "is_direct_market_execution"):
            return self.data_gen.is_direct_market_execution()
        broker = os.environ.get("BROKER", "").upper()
        if "ADMIRAL" in broker or os.environ.get("BRACKET_MODE", "").upper() == "OFF":
            return True
        sym = (symbol or getattr(self.data_gen, "current_symbol", "") or os.environ.get("INSTRUMENT", "")).upper()
        bsym = os.environ.get("BROKER_SYMBOL", "").upper()
        adm_syms = ("XAUUSD-Z", "[SP500]-Z", "EURUSD-Z", "[SP500]")
        if any(s in bsym for s in adm_syms) or any(s in sym for s in adm_syms):
            return True
        return sym in ("EURUSD", "BTCUSD", "GBPUSD", "USDJPY", "AUDUSD")

    def _update_symbol_ui_mode(self, symbol: str):
        """Instrumentum- és bróker-függő UI testreszabás:
        Admirals brókernél MINDEN instrumentumon, IC Marketsen pedig EURUSD/BTCUSD esetén
        DIRECT / INSTANT mód (Bracket OFF a piaci végrehajtás és Stops Level miatt)."""
        is_direct = self.is_direct_market_mode(symbol)
        is_adm = False
        if hasattr(self.data_gen, "is_admirals_broker"):
            is_adm = self.data_gen.is_admirals_broker()
        elif "ADMIRAL" in os.environ.get("BROKER", "").upper() or os.environ.get("BRACKET_MODE", "").upper() == "OFF":
            is_adm = True

        if is_direct:
            self.spin_bracket_buy.setEnabled(False)
            self.spin_bracket_sell.setEnabled(False)
            self.spin_bracket_buy.setSpecialValueText("INSTANT")
            self.spin_bracket_sell.setSpecialValueText("INSTANT")
            self.spin_bracket_buy.setValue(0.00)
            self.spin_bracket_sell.setValue(0.00)
            self.btn_fire_buy.setText("BUY (INSTANT)")
            self.btn_fire_sell.setText("SELL (INSTANT)")
            if is_adm:
                reason = "Admirals: A távoli Stops Level miatt a Bracket inaktív (Instant Market mód)"
            else:
                reason = f"{symbol}: Direct Market végrehajtás (Bracket OFF)"
            self.btn_fire_buy.setToolTip(f"Azonnali piaci vétel ({reason})")
            self.btn_fire_sell.setToolTip(f"Azonnali piaci eladás ({reason})")
            self.btn_fire_trap.setEnabled(True)
            self.btn_fire_trap.setToolTip("Kétirányú Strategy Grid trap (BUY + SELL rétegek)")
            if hasattr(self, 'fire_bs_group'):
                self.fire_bs_group.setTitle("Instant Market Execution (Bracket OFF)")
        else:
            self.spin_bracket_buy.setEnabled(True)
            self.spin_bracket_sell.setEnabled(True)
            self.spin_bracket_buy.setSpecialValueText("AUTO")
            self.spin_bracket_sell.setSpecialValueText("AUTO")
            self.btn_fire_buy.setText("BUY")
            self.btn_fire_sell.setText("SELL")
            self.btn_fire_buy.setToolTip("Kétirányú Bracket vétel")
            self.btn_fire_sell.setToolTip("Kétirányú Bracket eladás")
            self.btn_fire_trap.setEnabled(True)
            self.btn_fire_trap.setToolTip("Kétirányú trap (BUY STOP + SELL STOP)")
            if hasattr(self, 'fire_bs_group'):
                self.fire_bs_group.setTitle("Buy/Sell Bracket Strategy")

    def _on_symbol_changed(self, symbol: str):
        """Instrumentum váltás — frissíti a price label-t és skálázást."""
        if hasattr(self.data_gen, 'current_symbol'):
            self.data_gen.current_symbol = symbol
        self.apply_symbol_scaling(symbol)
        self._update_symbol_ui_mode(symbol)
        from dummy_data import PRICE_DECIMALS
        dec = PRICE_DECIMALS.get(symbol, 2)
        price = self.data_gen.get_symbol_price(symbol)
        self.lbl_live_price.setText(f"{price:.{dec}f}")
        # Swap key in _price_labels dict
        old_keys = [k for k in self._price_labels if self._price_labels[k] is self.lbl_live_price]
        for k in old_keys:
            del self._price_labels[k]
        self._price_labels[symbol] = self.lbl_live_price
        self.statusBar().showMessage(f"Symbol auto-sync → {symbol}", 2000)

    def _update_price_ticker(self):
        """Árfolyam frissítése — csak a kiválasztott instrumentum."""
        from dummy_data import PRICE_DECIMALS
        symbol = self.cmb_symbol.currentText()
        price = self.data_gen.get_symbol_price(symbol)
        dec = PRICE_DECIMALS.get(symbol, 5)
        self.lbl_live_price.setText(f"{price:.{dec}f}")

    def closeEvent(self, event):
        """Close to tray — nem lépünk ki, csak elrejtjük az ablakot."""
        event.ignore()
        self.hide()
