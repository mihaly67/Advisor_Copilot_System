#!/usr/bin/env python3
"""
Trading Panel Main — Entry point.
Breeze Dark tematizált PyQt6 kereskedési panel.

Indítás:
    python3 main.py            # GUI indítása
    python3 main.py --check    # Syntax/import ellenőrzés

Architektúra:
    ControlPanel  — fő ablak (V3 EA mirror, gombok, spinboxok, stats)
    PositionsWindow — külön ablak (QTableWidget pozíciók, SL/TP, close, trail)
    DummyDataGenerator — szimulált adatok (később ZMQ/MT5 bridge váltja)
"""
import sys
import os
import logging

os.environ.setdefault('PYQTGRAPH_QT_LIB', 'PyQt6')
os.environ.setdefault('QTWEBENGINE_DISABLE_GPU', '0')

# OpenGL desktop backend (NVIDIA GPU)
os.environ.setdefault('QT_OPENGL', 'desktop')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PyQt6.QtWidgets import (
    QApplication, QSystemTrayIcon, QMenu,
)
from PyQt6.QtGui import (
    QAction, QIcon, QPixmap, QPainter, QColor, QBrush, QLinearGradient,
    QFont, QPen, QPolygonF,
)
from PyQt6.QtCore import Qt, QPointF, QRect

from breeze_theme import apply_breeze_theme, BreezeColors
from dummy_data import DummyDataGenerator
from live_data import LiveDataSource
from control_panel import ControlPanel
from positions_window import PositionsWindow


def _create_app_icon() -> QIcon:
    """Készít egy egyszerű kereskedési ikont QPainter-rel (nincs külső fájl)."""
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.GlobalColor.transparent)
    p = QPainter(pixmap)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    # Háttér: Breeze blue gradiens
    grad = QLinearGradient(0, 0, 0, 64)
    grad.setColorAt(0, QColor(BreezeColors.ACCENT))
    grad.setColorAt(1, QColor(BreezeColors.ACCENT_PRESSED))
    p.setBrush(QBrush(grad))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawRoundedRect(4, 4, 56, 56, 10, 10)
    # Fel/le nyilak (kereskedés szimbólum)
    p.setPen(QPen(QColor("#ffffff"), 3))
    # Up arrow (BUY)
    p.drawPolyline(QPolygonF([QPointF(20, 38), QPointF(28, 22), QPointF(36, 38)]))
    # Down arrow (SELL)
    p.drawPolyline(QPolygonF([QPointF(20, 46), QPointF(28, 62), QPointF(36, 46)]))
    p.end()
    return QIcon(pixmap)


class TradingPanelApp:
    """Fő alkalmazás — összeköti a control panelt és a positions ablakot."""

    def __init__(self, live=False):
        self.app = QApplication(sys.argv)
        self.app.setApplicationName("Scalper Trading Panel")
        self.app.setOrganizationName("ScalperCopilot")
        self.app.setWindowIcon(_create_app_icon())
        self.live = live

        # Breeze Dark téma alkalmazása
        apply_breeze_theme(self.app)

        # Data source: LiveDataSource (ZMQ 5557) vagy DummyDataGenerator
        if live:
            self.data_gen = LiveDataSource()
            print("🟢 LIVE mode — connecting to ZMQ 5557 (bridge → EA/MT5)")
        else:
            self.data_gen = DummyDataGenerator()
            print("⚪ DUMMY mode — simulated data")

        # Control panel (fő ablak)
        self.control_panel = ControlPanel(self.data_gen)
        self.control_panel.setWindowIcon(_create_app_icon())

        # Positions window (külön ablak)
        self.positions_window = PositionsWindow(self.data_gen)
        self.positions_window.setWindowIcon(_create_app_icon())

        # System tray icon (KDE Plasma native)
        self._setup_tray_icon()

        # Signal connections
        self._connect_signals()

        # Initial population
        self.positions_window.rebuild_table()
        self.control_panel._update_stats()

    def _setup_tray_icon(self):
        """KDE Plasma system tray ikon + context menu."""
        self.tray = QSystemTrayIcon(_create_app_icon(), self.app)
        self.tray.setToolTip("Scalper Trading Panel")
        menu = QMenu()
        menu.setStyleSheet(f"QMenu {{ background-color: {BreezeColors.BG_CARD}; "
                          f"color: {BreezeColors.TEXT}; border: 1px solid {BreezeColors.BORDER}; }}"
                          f"QMenu::item:selected {{ background-color: {BreezeColors.ACCENT}; }}")

        act_show_cp = QAction("Show Control Panel", menu)
        act_show_cp.triggered.connect(self._show_control_panel)
        menu.addAction(act_show_cp)

        act_show_pw = QAction("Show Positions", menu)
        act_show_pw.triggered.connect(self._show_positions)
        menu.addAction(act_show_pw)

        menu.addSeparator()

        act_fire = QAction("FIRE TRAP", menu)
        act_fire.triggered.connect(self.control_panel._on_fire_trap)
        menu.addAction(act_fire)

        act_cease = QAction("CEASE FIRE", menu)
        act_cease.triggered.connect(self.control_panel._on_cease)
        menu.addAction(act_cease)

        menu.addSeparator()

        act_quit = QAction("Quit", menu)
        act_quit.triggered.connect(self._quit_app)
        menu.addAction(act_quit)

        self.tray.setContextMenu(menu)
        self.tray.activated.connect(self._on_tray_activated)
        self.tray.show()

    def _on_tray_activated(self, reason):
        """Tray ikon kattintás — bal katt = toggle control panel."""
        if reason == QSystemTrayIcon.ActivationReason.Trigger:
            self._show_control_panel()

    def _show_control_panel(self):
        self.control_panel.show()
        self.control_panel.raise_()
        self.control_panel.activateWindow()

    def _show_positions(self):
        self.positions_window.show()
        self.positions_window.raise_()
        self.positions_window.activateWindow()
        self.positions_window.rebuild_table()

    def _quit_app(self):
        self.tray.hide()
        self.app.quit()

    def _connect_signals(self):
        cp = self.control_panel
        pw = self.positions_window
        cp.show_positions.connect(self._toggle_positions)
        cp.mode_changed.connect(self._on_mode_changed)
        cp.entry_changed.connect(self._on_entry_changed)
        cp.fire_clicked.connect(self._on_fire_trap)
        cp.fire_buy_clicked.connect(self._on_fire_buy)
        cp.fire_sell_clicked.connect(self._on_fire_sell)
        cp.cease_clicked.connect(self._on_cease)
        cp.close_profit_clicked.connect(self._on_close_profit)
        cp.close_profit_sell_clicked.connect(lambda: self._on_close_filtered("CLOSE PROFIT SELL"))
        cp.close_profit_buy_clicked.connect(lambda: self._on_close_filtered("CLOSE PROFIT BUY"))
        cp.close_loss_sell_clicked.connect(lambda: self._on_close_filtered("CLOSE LOSS SELL"))
        cp.close_loss_buy_clicked.connect(lambda: self._on_close_filtered("CLOSE LOSS BUY"))
        cp.close_pending_short_clicked.connect(lambda: self._on_close_filtered("CLOSE PENDING SHORT"))
        cp.close_pending_long_clicked.connect(lambda: self._on_close_filtered("CLOSE PENDING LONG"))
        cp.strat_buy_clicked.connect(self._on_strat_buy)
        cp.strat_sell_clicked.connect(self._on_strat_sell)
        cp.params_changed.connect(self._on_params_changed)
        cp.sltp_changed.connect(self._on_sltp_changed)
        pw.position_closed.connect(self._on_position_closed)

    def _on_mode_changed(self, mode: str):
        self.tray.setToolTip(
            f"Scalper Trading Panel — MODE={mode}")
        self.tray.showMessage("Strategy", f"MODE → {mode}",
            QSystemTrayIcon.MessageIcon.Information, 1500)

    def _on_entry_changed(self, entry: str):
        self.tray.showMessage("Strategy", f"ENTRY → {entry}",
            QSystemTrayIcon.MessageIcon.Information, 1500)

    def _on_fire_trap(self):
        self.positions_window.rebuild_table()
        self.tray.showMessage("Fire", "FIRE TRAP — ATTACK_BOTH",
            QSystemTrayIcon.MessageIcon.Information, 2000)

    def _on_close_profit(self):
        self.positions_window.rebuild_table()
        self.tray.showMessage("Close", "CLOSE PROFIT — profitable positions closed",
            QSystemTrayIcon.MessageIcon.Information, 2000)

    def _on_close_filtered(self, label: str):
        self.positions_window.rebuild_table()
        self.tray.showMessage("Close", f"{label} — matching positions closed",
            QSystemTrayIcon.MessageIcon.Information, 2000)

    def _on_sltp_changed(self, vtp: float, vsl: float):
        """Virtual SL/TP változás — logolás."""
        tp_str = f"${vtp:.2f}" if vtp > 0 else "OFF"
        sl_str = f"${vsl:.2f}" if vsl > 0 else "OFF"
        self.tray.setToolTip(
            f"Scalper Trading Panel — VTP={tp_str} VSL={sl_str}")

    def _on_params_changed(self, params):
        """EA grid paraméterek változása — logolás (később TCP küldés)."""
        if params.get("is_firing"):
            mode = params.get("fire_mode", "?")
            entry = params.get("entry_mode", "?")
            self.tray.setToolTip(
                f"Scalper Trading Panel — {mode}/{entry}, FIRING")

    def _on_fire_buy(self):
        self.positions_window.rebuild_table()
        self.tray.showMessage(
            "Fire", "FIRE BUY — XAUUSD (dummy)",
            QSystemTrayIcon.MessageIcon.Information, 2000)

    def _on_fire_sell(self):
        self.positions_window.rebuild_table()
        self.tray.showMessage(
            "Fire", "FIRE SELL — XAUUSD (dummy)",
            QSystemTrayIcon.MessageIcon.Information, 2000)

    def _on_strat_buy(self):
        """Strategy BUY — positions tábla frissítés + tray értesítés."""
        self.positions_window.rebuild_table()
        cp = self.control_panel
        p = cp.data_gen.ea_params
        mode_str = "BREAKOUT" if p.fire_mode == "STOP" else "REVERT"
        entry_str = "INSTANT" if p.entry_mode == "MARKET" else "PENDING"
        self.tray.showMessage(
            "Strategy", f"STRAT BUY — {mode_str} {entry_str}",
            QSystemTrayIcon.MessageIcon.Information, 2000)

    def _on_strat_sell(self):
        """Strategy SELL — positions tábla frissítés + tray értesítés."""
        self.positions_window.rebuild_table()
        cp = self.control_panel
        p = cp.data_gen.ea_params
        mode_str = "BREAKOUT" if p.fire_mode == "STOP" else "REVERT"
        entry_str = "INSTANT" if p.entry_mode == "MARKET" else "PENDING"
        self.tray.showMessage(
            "Strategy", f"STRAT SELL — {mode_str} {entry_str}",
            QSystemTrayIcon.MessageIcon.Information, 2000)

    def _on_cease(self):
        self.positions_window.rebuild_table()
        self.tray.showMessage(
            "EA Status", "CEASE FIRE — all positions closed",
            QSystemTrayIcon.MessageIcon.Warning, 2000)

    def _on_position_closed(self, ticket):
        self.control_panel.statusBar().showMessage(f"Position #{ticket} closed (dummy)", 3000)
        self.tray.showMessage(
            "Position Closed", f"Ticket #{ticket} closed",
            QSystemTrayIcon.MessageIcon.Information, 2000)

    def _toggle_positions(self):
        if self.positions_window.isVisible():
            self.positions_window.hide()
        else:
            self._show_positions()

    def _position_windows(self):
        """Ablakok pozicionálása — rögzített méretek és pozíciók (2026-11-04 mérés).

        Control Panel:  499×826 client area, frame pozíció (20, 29)
        Positions:      960×812 client area, frame pozíció (283, 59)
        _NET_FRAME_EXTENTS = 0,0,29,0 (KWin Breeze title bar = 29px)
        """
        # Control panel — bal felső
        self.control_panel.setGeometry(20, 29, 499, 826)
        # Positions — a CP jobb oldalán, feljebb csúsztatva (áttekervesztett layout)
        self.positions_window.setGeometry(283, 59, 960, 812)

    def run(self):
        self._position_windows()
        self.control_panel.show()
        # Positions ablak induláskor rejtve marad — csak a POSITIONS gombra kattintva nyílik meg
        self.positions_window.rebuild_table()
        # Tray notification
        mode_str = "LIVE (ZMQ 5557)" if self.live else "DUMMY"
        self.tray.showMessage(
            "Merkava Trading Panel",
            f"Panel started in {mode_str} mode. FIRE TRAP/BUY/SELL, CEASE, MODE/ENTRY toggles ready.",
            QSystemTrayIcon.MessageIcon.Information, 3000)
        return self.app.exec()


def main():
    if '--check' in sys.argv:
        print("✅ Import check passed:")
        print(f"   PyQt6: {sys.modules.get('PyQt6') is not None}")
        print(f"   pyqtgraph: {sys.modules.get('pyqtgraph') is not None}")
        from breeze_theme import BreezeColors
        print(f"   BreezeColors: {len([a for a in dir(BreezeColors) if not a.startswith('_')])} colors")
        from dummy_data import DummyDataGenerator
        dg = DummyDataGenerator()
        print(f"   DummyDataGenerator: {len(dg.positions)} positions, "
              f"floating P/L: ${dg.stats.floating_pl:+.2f}")
        from live_data import LiveDataSource
        print(f"   LiveDataSource: imported OK")
        print("✅ All modules OK — ready to launch GUI")
        return 0

    live = '--live' in sys.argv

    # Opcionális --symbol / -s argumentum támogatás
    for i, arg in enumerate(sys.argv):
        if arg in ('--symbol', '-s') and i + 1 < len(sys.argv):
            os.environ["INSTRUMENT"] = sys.argv[i + 1].upper()
            break
        elif arg.startswith('--symbol='):
            os.environ["INSTRUMENT"] = arg.split('=', 1)[1].upper()
            break

    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
            stream=sys.stdout,
            force=False,
        )

    pid_file = None
    if live:
        sym = (os.environ.get("INSTRUMENT") or "BTCUSD").upper()
        pid_file = f"/tmp/trading_panel_{sym}.pid"
        try:
            with open(pid_file, "w", encoding="utf-8") as f:
                f.write(str(os.getpid()))
        except Exception:
            pid_file = None

    app = TradingPanelApp(live=live)
    try:
        rc = app.run()
    finally:
        if pid_file and os.path.exists(pid_file):
            try:
                os.remove(pid_file)
            except Exception:
                pass
    sys.exit(rc)


if __name__ == "__main__":
    main()
