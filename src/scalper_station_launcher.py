#!/usr/bin/env python3
"""
scalper_station_launcher.py — Jules Scalper Station Pro Univerzális Vezérlőközpont
=================================================================================
Mindentudó intelligens vezérlőpult a teljes kereskedési és elemzési infrastruktúrához:
- Bróker profil választás (IC Markets EU vs Admirals CFD) dinamikus útvonalakkal
- XAUUSD / US500 / EURUSD / BTCUSD instrumentum választás (BTCUSD Admirals profilon kizárva)
- Mind a 7 komponens élő státuszfigyelése (Bridge, Chart, HMM, Panel, Indikátor, Advisor, Watchdog)
- Valós idejű log és folyamatvezérlés (Indítás, Leállítás, Újraindítás, Nuke)
- Beépített Gazdasági Naptár gyorsindító
"""

import sys
import os
import json
import signal
import subprocess
import time
from pathlib import Path

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFrame, QGridLayout, QTextEdit,
    QProgressBar, QScrollArea, QMessageBox, QSplitter
)
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QIcon, QColor, QPalette, QTextCursor

sys.path.insert(0, "/data/LGBM_copilot/src")
from instrument_profiles import get_instrument_profile, normalize_symbol


START_SCRIPT = "/data/LGBM_copilot/tv_hmm_start.sh"
CALENDAR_BIN = "/usr/bin/scalper-calendar"
ICON_PATH = "/opt/scalper-economic-calendar/icons/app_icon_256.png"
PREFS_PATH = "/data/LGBM_copilot/state/launcher_prefs.json"

# ─── BRÓKER PROFIL DEFINÍCIÓK ÉS MAPPING ───
BROKER_PROFILES = {
    "ADMIRALS": {
        "id": "ADMIRALS",
        "name": "Admirals (CFD)",
        "company": "Admirals Group AS",
        "tagline": "5 hagyományos CFD (XAUUSD, EURUSD, GBPUSD, US500, US100) • BTCUSD kizárva",
        "terminal_path": os.environ.get(
            "MT5_ADMIRALS_PATH",
            "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/terminal64.exe"
        ),
        "mql5_dir": os.environ.get(
            "MT5_ADMIRALS_FILES",
            "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files"
        ),
        "symbols": ["XAUUSD", "EURUSD", "GBPUSD", "US500", "US100"],
        "symbol_mapping": {
            "XAUUSD": "XAUUSD-Z",
            "EURUSD": "EURUSD-Z",
            "GBPUSD": "GBPUSD-Z",
            "US500": "[SP500]-Z",
            "US100": "[NQ100]-Z",
        },
        "symbol_labels": {
            "XAUUSD": "🥇 ARANY (XAUUSD-Z)",
            "EURUSD": "💶 EUR/USD (EURUSD-Z)",
            "GBPUSD": "💷 GBP/USD (GBPUSD-Z)",
            "US500": "📈 S&P 500 ([SP500]-Z)",
            "US100": "🚀 NASDAQ 100 ([NQ100]-Z)",
        },
        "color_accent": "#e67e22",
        "allow_btc": False,
        "bracket_mode": "OFF",
        "execution_mode": "DIRECT_MARKET",
    },
    "IC_MARKETS": {
        "id": "IC_MARKETS",
        "name": "IC Markets EU",
        "company": "IC Markets (EU) Ltd",
        "tagline": "Teljes 6-os univerzum (BTCUSD, XAUUSD/GOLD, EURUSD, GBPUSD, US500, US100/USTEC)",
        "terminal_path": os.environ.get(
            "MT5_ICMARKETS_PATH",
            "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/terminal64.exe"
        ),
        "mql5_dir": os.environ.get(
            "MT5_ICMARKETS_FILES",
            "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files"
        ),
        "symbols": ["BTCUSD", "XAUUSD", "EURUSD", "GBPUSD", "US500", "US100"],
        "symbol_mapping": {
            "BTCUSD": "BTCUSD",
            "XAUUSD": "XAUUSD",
            "EURUSD": "EURUSD",
            "GBPUSD": "GBPUSD",
            "US500": "US500",
            "US100": "USTEC",
        },
        "symbol_labels": {
            "BTCUSD": "₿ BITCOIN (BTCUSD)",
            "XAUUSD": "🥇 ARANY (XAUUSD)",
            "EURUSD": "💶 EUR/USD (EURUSD)",
            "GBPUSD": "💷 GBP/USD (GBPUSD)",
            "US500": "📈 S&P 500 (US500)",
            "US100": "🚀 NASDAQ 100 (USTEC)",
        },
        "color_accent": "#3498db",
        "allow_btc": True,
        "bracket_mode": "ON",
        "execution_mode": "BRACKET",
    }
}


class CommandWorker(QThread):
    """Háttérszál parancsok futtatásához és valós idejű kimenet küldéséhez."""
    output_signal = pyqtSignal(str)
    finished_signal = pyqtSignal(int)

    def __init__(self, command, env=None):
        super().__init__()
        self.command = command
        self.env = env or os.environ.copy()

    def run(self):
        try:
            proc = subprocess.Popen(
                self.command,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=self.env
            )
            for line in iter(proc.stdout.readline, ''):
                self.output_signal.emit(line)
            proc.stdout.close()
            ret = proc.wait()
            self.finished_signal.emit(ret)
        except Exception as e:
            self.output_signal.emit(f"❌ Hiba a futtatás során: {e}\n")
            self.finished_signal.emit(-1)


class ScalperStationGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        # Kezdeti bróker és szimbólum automatikus detektálása
        self.current_broker, self.current_symbol = self.detect_initial_broker_and_symbol()
        os.environ["BROKER"] = self.current_broker
        os.environ["INSTRUMENT"] = self.current_symbol
        os.environ["SYMBOL"] = self.current_symbol
        os.environ["BROKER_SYMBOL"] = self.get_broker_symbol()
        os.environ["HISTORY_INIT_PATH"] = self.get_history_init_path()
        os.environ["MT5_TERMINAL_PATH"] = self.get_terminal_path()
        profile = BROKER_PROFILES.get(self.current_broker, {})
        os.environ["BRACKET_MODE"] = profile.get("bracket_mode", "ON")
        os.environ["EXECUTION_MODE"] = profile.get("execution_mode", "BRACKET")

        self.launcher_prefs = self._load_launcher_prefs()
        self.worker = None
        self.init_ui()

        # Állapotfrissítő timer (1.5 másodpercenként)
        self.status_timer = QTimer(self)
        self.status_timer.timeout.connect(self.update_services_status)
        self.status_timer.start(1500)
        self.update_services_status()

    def detect_initial_broker_and_symbol(self):
        """Intelligens detektálás: környezeti változók, futó MT5 és a legfrissebb fájlok alapján."""
        broker = None
        env_b = os.environ.get("BROKER")
        if env_b:
            b_clean = env_b.upper().strip()
            if "ADMIRAL" in b_clean:
                broker = "ADMIRALS"
            elif "IC" in b_clean or "MARKET" in b_clean:
                broker = "IC_MARKETS"

        # Ha nincs env változó, megvizsgáljuk a futó MT5 terminál nyitott fájljait
        if not broker:
            try:
                out = subprocess.check_output("lsof -c terminal64 2>/dev/null", shell=True, text=True, errors="ignore")
                if "AdmiralsGroup" in out or "XAUUSD-Z" in out or "Admirals" in out:
                    broker = "ADMIRALS"
                elif "ICMarkets" in out:
                    broker = "IC_MARKETS"
            except Exception:
                pass

        # Ha még mindig nincs, a legfrissebb MQL5 fájlok alapján döntünk
        if not broker:
            try:
                mql5_dir = Path("/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files")
                if mql5_dir.exists():
                    recent_csv = sorted(mql5_dir.glob("Merkava_*.csv"), key=lambda f: f.stat().st_mtime, reverse=True)
                    if recent_csv:
                        if "XAUUSD-Z" in recent_csv[0].name or "Admirals" in recent_csv[0].name:
                            broker = "ADMIRALS"
                    if not broker and any((mql5_dir / f"BrokerInfo_{s}.json").exists() for s in ("XAUUSD-Z", "[SP500]-Z", "EURUSD-Z")):
                        broker = "ADMIRALS"
            except Exception:
                pass

        if not broker:
            broker = "ADMIRALS"  # Alapértelmezés: Admirals

        # Szimbólum felismerés
        sym = os.environ.get("INSTRUMENT")
        if not sym:
            try:
                mql5_dir = Path("/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files")
                recent_csv = sorted(mql5_dir.glob("Merkava_*.csv"), key=lambda f: f.stat().st_mtime, reverse=True)
                if recent_csv and (time.time() - recent_csv[0].stat().st_mtime < 86400):
                    fname = recent_csv[0].name.upper()
                if "XAUUSD" in fname or "GOLD" in fname:
                    sym = "XAUUSD"
                elif "BTC" in fname:
                    sym = "BTCUSD"
                elif any(k in fname for k in ("US100", "USTEC", "NAS100", "NDX100", "NQ100")):
                    sym = "US100"
                elif "US500" in fname or "SP500" in fname:
                    sym = "US500"
                elif "GBPUSD" in fname:
                    sym = "GBPUSD"
                elif "EURUSD" in fname:
                    sym = "EURUSD"
            except Exception:
                pass

        if not sym:
            hpath = "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/history_init.csv"
            if os.path.exists(hpath):
                try:
                    with open(hpath, 'r', encoding='utf-8', errors='ignore') as f:
                        lines = [l.strip() for l in f if l.strip()]
                    if len(lines) > 1:
                        close_p = float(lines[-1].split(',')[4])
                        if close_p > 30000.0 and broker != "ADMIRALS":
                            sym = "BTCUSD"
                        elif 12000.0 <= close_p <= 30000.0:
                            sym = "US100"
                        elif 4500.0 <= close_p < 12000.0:
                            sym = "US500"
                        elif close_p < 20.0:
                            sym = "EURUSD"
                        else:
                            sym = "XAUUSD"
                except Exception:
                    sym = "XAUUSD"
            else:
                sym = "XAUUSD"

        sym = normalize_symbol(sym)
        # BTCUSD kizárása Admirals profilon
        if broker == "ADMIRALS" and sym == "BTCUSD":
            sym = "XAUUSD"

        return broker, sym

    def get_broker_name(self):
        return BROKER_PROFILES.get(self.current_broker, {}).get("name", self.current_broker)

    def get_broker_symbol(self, sym: str = None):
        s = (sym or self.current_symbol).upper()
        mapping = BROKER_PROFILES.get(self.current_broker, {}).get("symbol_mapping", {})
        return mapping.get(s, s)

    def get_terminal_path(self):
        return BROKER_PROFILES.get(self.current_broker, {}).get(
            "terminal_path",
            "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/terminal64.exe"
        )

    def get_mql5_files_dir(self):
        return BROKER_PROFILES.get(self.current_broker, {}).get(
            "mql5_dir",
            "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files"
        )

    def get_history_init_path(self):
        return os.path.join(self.get_mql5_files_dir(), "history_init.csv")

    def init_ui(self):
        self.setWindowTitle("⚡ Scalper Station Pro — Univerzális Vezérlőközpont")
        screen = QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            target_w = min(960, max(860, avail.width() - 40))
            target_h = min(740, max(620, avail.height() - 45))
        else:
            target_w, target_h = 960, 720
        self.resize(target_w, target_h)
        self.setMinimumSize(860, min(620, target_h))
        if os.path.exists(ICON_PATH):
            self.setWindowIcon(QIcon(ICON_PATH))

        # Modern sötét téma Breeze Dark stílusban
        self.setStyleSheet("""
            QMainWindow {
                background-color: #181b1f;
            }
            QWidget {
                color: #e0e6ed;
                font-family: 'Noto Sans', 'Segoe UI', sans-serif;
            }
            QFrame.card {
                background-color: #21252b;
                border: 1px solid #31363f;
                border-radius: 8px;
            }
            QPushButton {
                background-color: #2b303c;
                border: 1px solid #3e4451;
                border-radius: 5px;
                padding: 3px 8px;
                font-weight: bold;
                font-size: 11px;
                color: #f0f0f0;
            }
            QPushButton:hover {
                background-color: #3b4252;
                border-color: #5294e2;
            }
            QPushButton:pressed {
                background-color: #1f232a;
            }
            QTextEdit {
                background-color: #121417;
                border: 1px solid #282c34;
                border-radius: 5px;
                font-family: 'Consolas', 'Monospace', monospace;
                font-size: 11px;
                color: #abb2bf;
                padding: 4px;
            }
        """)

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(10, 6, 10, 6)
        main_layout.setSpacing(5)

        # ─── 1. FEJLÉC ───
        header_card = QFrame()
        header_card.setProperty("class", "card")
        header_card.setStyleSheet("""
            QFrame {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #1a222d, stop:1 #212836);
                border: 1px solid #2c384a;
                border-radius: 6px;
                padding: 2px;
            }
        """)
        h_layout = QHBoxLayout(header_card)
        h_layout.setContentsMargins(10, 5, 10, 5)

        title_box = QVBoxLayout()
        title_box.setSpacing(1)
        lbl_title = QLabel("⚡ JULES SCALPER STATION PRO")
        lbl_title.setStyleSheet("font-size: 16px; font-weight: bold; color: #3daee9; letter-spacing: 1px;")
        title_box.addWidget(lbl_title)
        lbl_sub = QLabel("Univerzális vezérlőközpont: Bróker Bridge, TV Chart, HMM, Panel, Indikátor, Scalper Advisor")
        lbl_sub.setStyleSheet("font-size: 10px; color: #8fa0b3;")
        title_box.addWidget(lbl_sub)
        h_layout.addLayout(title_box)
        h_layout.addStretch()

        self.btn_mt5 = QPushButton("📈 MT5 Indítása")
        self.btn_mt5.setCursor(Qt.PointingHandCursor)
        self.btn_mt5.setFixedHeight(28)
        self.btn_mt5.setStyleSheet("""
            QPushButton {
                background-color: #1e3d59;
                border: 1px solid #17b978;
                color: #ffffff;
                padding: 4px 10px;
                font-size: 11px;
            }
            QPushButton:hover {
                background-color: #17b978;
            }
        """)
        self.btn_mt5.clicked.connect(self.launch_mt5)
        h_layout.addWidget(self.btn_mt5)

        self.btn_logs = QPushButton("📋 Hibanapló")
        self.btn_logs.setCursor(Qt.PointingHandCursor)
        self.btn_logs.setFixedHeight(28)
        self.btn_logs.setStyleSheet("""
            QPushButton {
                background-color: #3b2e2e;
                border: 1px solid #c0392b;
                color: #ffffff;
                padding: 4px 10px;
                font-size: 11px;
            }
            QPushButton:hover {
                background-color: #5a282c;
            }
        """)
        self.btn_logs.clicked.connect(self.show_error_logs)
        h_layout.addWidget(self.btn_logs)

        self.btn_calendar = QPushButton("📅 Gazdasági Naptár")
        self.btn_calendar.setCursor(Qt.PointingHandCursor)
        self.btn_calendar.setFixedHeight(28)
        self.btn_calendar.setStyleSheet("""
            QPushButton {
                background-color: #4b367c;
                border: 1px solid #6c4ca8;
                color: #ffffff;
                padding: 4px 10px;
                font-size: 11px;
            }
            QPushButton:hover {
                background-color: #5d439b;
                border-color: #8a63d2;
            }
        """)
        self.btn_calendar.clicked.connect(self.launch_calendar)
        h_layout.addWidget(self.btn_calendar)

        main_layout.addWidget(header_card)

        # ─── 2. BRÓKER VÁLASZTÓ KÁRTYA ───
        broker_card = QFrame()
        broker_card.setProperty("class", "card")
        broker_card.setStyleSheet("""
            QFrame {
                background-color: #1b1f24;
                border: 1px solid #2d333b;
                border-radius: 6px;
            }
        """)
        broker_layout = QVBoxLayout(broker_card)
        broker_layout.setContentsMargins(10, 5, 10, 5)
        broker_layout.setSpacing(4)

        broker_head = QHBoxLayout()
        lbl_broker_title = QLabel("🏢 AKTÍV BRÓKER KÖRNYEZET (CFD PROFIL):")
        lbl_broker_title.setStyleSheet("font-size: 11px; font-weight: bold; color: #8fa0b3;")
        broker_head.addWidget(lbl_broker_title)
        broker_head.addStretch()

        self.lbl_broker_badge = QLabel("")
        broker_head.addWidget(self.lbl_broker_badge)
        broker_layout.addLayout(broker_head)

        b_btn_layout = QHBoxLayout()
        b_btn_layout.setSpacing(8)

        # IC Markets gomb
        self.btn_broker_ic = QPushButton("🌐 IC Markets EU\nCFD & Crypto (BTCUSD, XAUUSD, EURUSD, GBPUSD, US500, US100)")
        self.btn_broker_ic.setCheckable(True)
        self.btn_broker_ic.setCursor(Qt.PointingHandCursor)
        self.btn_broker_ic.setFixedHeight(38)
        self.btn_broker_ic.clicked.connect(lambda: self.set_broker("IC_MARKETS"))
        b_btn_layout.addWidget(self.btn_broker_ic)

        # Admirals gomb
        self.btn_broker_adm = QPushButton("🛡️ Admirals Group\nCFD Profil (XAUUSD, EURUSD, GBPUSD, US500, US100 • BTC kizárva)")
        self.btn_broker_adm.setCheckable(True)
        self.btn_broker_adm.setCursor(Qt.PointingHandCursor)
        self.btn_broker_adm.setFixedHeight(38)
        self.btn_broker_adm.clicked.connect(lambda: self.set_broker("ADMIRALS"))
        b_btn_layout.addWidget(self.btn_broker_adm)

        broker_layout.addLayout(b_btn_layout)

        self.lbl_broker_info = QLabel("")
        self.lbl_broker_info.setStyleSheet("font-size: 10px; color: #8fa0b3; padding: 0px 2px;")
        broker_layout.addWidget(self.lbl_broker_info)

        main_layout.addWidget(broker_card)

        # ─── 3. INSTRUMENTUM VÁLASZTÓ KÁRTYA (6 Fő Univerzum: 2x3 rács) ───
        instr_card = QFrame()
        instr_card.setProperty("class", "card")
        instr_card.setStyleSheet("""
            QFrame {
                background-color: #1e2227;
                border: 1px solid #2d333b;
                border-radius: 6px;
            }
        """)
        instr_outer = QVBoxLayout(instr_card)
        instr_outer.setContentsMargins(10, 5, 10, 5)
        instr_outer.setSpacing(4)

        lbl_instr_title = QLabel("CÉL INSTRUMENTUM (6 FŐ UNIVERZUM):")
        lbl_instr_title.setStyleSheet("font-size: 10px; font-weight: bold; color: #8fa0b3;")
        instr_outer.addWidget(lbl_instr_title)

        instr_grid = QGridLayout()
        instr_grid.setSpacing(5)

        # 1. sor: BTCUSD, XAUUSD, EURUSD
        self.btn_btc = QPushButton("₿ BITCOIN (BTCUSD)")
        self.btn_btc.setCheckable(True)
        self.btn_btc.setCursor(Qt.PointingHandCursor)
        self.btn_btc.setFixedHeight(28)
        self.btn_btc.clicked.connect(lambda: self.set_symbol("BTCUSD"))
        instr_grid.addWidget(self.btn_btc, 0, 0)

        self.btn_xau = QPushButton("🥇 ARANY (XAUUSD)")
        self.btn_xau.setCheckable(True)
        self.btn_xau.setCursor(Qt.PointingHandCursor)
        self.btn_xau.setFixedHeight(28)
        self.btn_xau.clicked.connect(lambda: self.set_symbol("XAUUSD"))
        instr_grid.addWidget(self.btn_xau, 0, 1)

        self.btn_eur = QPushButton("💶 EUR/USD (EURUSD)")
        self.btn_eur.setCheckable(True)
        self.btn_eur.setCursor(Qt.PointingHandCursor)
        self.btn_eur.setFixedHeight(28)
        self.btn_eur.clicked.connect(lambda: self.set_symbol("EURUSD"))
        instr_grid.addWidget(self.btn_eur, 0, 2)

        # 2. sor: GBPUSD, US500, US100
        self.btn_gbp = QPushButton("💷 GBP/USD (GBPUSD)")
        self.btn_gbp.setCheckable(True)
        self.btn_gbp.setCursor(Qt.PointingHandCursor)
        self.btn_gbp.setFixedHeight(28)
        self.btn_gbp.clicked.connect(lambda: self.set_symbol("GBPUSD"))
        instr_grid.addWidget(self.btn_gbp, 1, 0)

        self.btn_sp500 = QPushButton("📈 S&P 500 (US500)")
        self.btn_sp500.setCheckable(True)
        self.btn_sp500.setCursor(Qt.PointingHandCursor)
        self.btn_sp500.setFixedHeight(28)
        self.btn_sp500.clicked.connect(lambda: self.set_symbol("US500"))
        instr_grid.addWidget(self.btn_sp500, 1, 1)

        self.btn_us100 = QPushButton("🚀 NASDAQ 100 (US100)")
        self.btn_us100.setCheckable(True)
        self.btn_us100.setCursor(Qt.PointingHandCursor)
        self.btn_us100.setFixedHeight(28)
        self.btn_us100.clicked.connect(lambda: self.set_symbol("US100"))
        instr_grid.addWidget(self.btn_us100, 1, 2)

        instr_outer.addLayout(instr_grid)

        self.update_broker_ui()
        self.update_symbol_buttons()
        main_layout.addWidget(instr_card)

        # ─── 4. KOMPONENSEK ÉLŐ ÁLLAPOTA (STATUS GRID) ───
        status_card = QFrame()
        status_card.setProperty("class", "card")
        status_card.setStyleSheet("""
            QFrame {
                background-color: #1e2227;
                border: 1px solid #2d333b;
                border-radius: 6px;
            }
        """)
        status_vbox = QVBoxLayout(status_card)
        status_vbox.setContentsMargins(10, 6, 10, 6)
        status_vbox.setSpacing(4)

        lbl_services = QLabel("KOMPONENSEK VALÓS IDEJŰ ÁLLAPOTA:")
        lbl_services.setStyleSheet("font-size: 11px; font-weight: bold; color: #8fa0b3;")
        status_vbox.addWidget(lbl_services)

        self.lbl_tick_status = QLabel("📡 MT5 Adatfolyam állapota: Inicializálás...")
        self.lbl_tick_status.setStyleSheet("font-size: 10px; color: #3daee9; padding: 3px 8px; background: #172331; border: 1px solid #234165; border-radius: 4px;")
        status_vbox.addWidget(self.lbl_tick_status)

        self.grid_layout = QGridLayout()
        self.grid_layout.setHorizontalSpacing(12)
        self.grid_layout.setVerticalSpacing(3)

        self.service_labels = {}
        self.service_name_labels = {}
        self.mode_buttons = {}
        services_def = [
            ("mt5",       "📈 MetaTrader 5 (Wine)",    "terminal64.exe [MT5 Terminal]"),
            ("ealink",    "📡 MT5 EA Adatfolyam",      "TCP 5556 (EA Socket)"),
            ("bridge",    "🌐 Online Bridge",          "TCP 5556 → ZMQ PUB 5557"),
            ("tvchart",   "📈 TradingView Chart",       "Lightweight Charts + Parancsnok HUD"),
            ("hmm",       "🔮 HMM Regime Panel",       "Markov valószínűségek (5557)"),
            ("panel",     "🎛️ Trading Panel",         "Merkava EA élő vezérlőpult"),
            ("indicator", "📊 Hybrid Flow & Momentum", "Indikátor motor"),
            ("advisor",   "🧠 Scalper Advisor",        "Instrumentum-adaptív 3 oszlop"),
            ("copilot",   "🌲⚔️ Parancsnok & Copilot",  "Választott instrumentum modul"),
            ("watchdog",  "🛡️ Rendszer & Chart Watchdog", "Hibafigyelő & Auto-Recovery"),
        ]

        for idx, (s_key, s_name, s_sub) in enumerate(services_def):
            row = idx // 2
            col = (idx % 2) * 2

            name_lbl = QLabel(f"<span style='font-size:11px;'><b>{s_name}</b></span><br><span style='font-size:9px; color:#788390;'>{s_sub}</span>")
            self.service_name_labels[s_key] = name_lbl
            pill_lbl = QLabel("🔴 LEÁLLÍTVA")
            pill_lbl.setAlignment(Qt.AlignCenter)
            pill_lbl.setFixedSize(124, 24)
            pill_lbl.setStyleSheet("""
                background-color: #2e1c1e;
                color: #ff6b6b;
                border: 1px solid #5a282c;
                border-radius: 4px;
                font-size: 10px;
                font-weight: bold;
                padding: 1px 4px;
            """)

            self.grid_layout.addWidget(name_lbl, row, col, Qt.AlignVCenter)
            if s_key in ("hmm", "indicator"):
                cell_w = QWidget()
                cell_w.setFixedHeight(25)
                cell_l = QHBoxLayout(cell_w)
                cell_l.setContentsMargins(0, 0, 0, 0)
                cell_l.setSpacing(4)

                mode_btn = QPushButton()
                mode_btn.setFixedSize(102, 24)
                mode_btn.setCursor(Qt.PointingHandCursor)
                mode_btn.setToolTip(
                    "Váltás az Asztalon (látható ablak) és a Háttérben (rejtve fut) mód között.\n"
                    "A beállítás mentésre kerül és a következő induláskor öröklődik."
                )
                mode_btn.clicked.connect(lambda checked=False, k=s_key: self.toggle_panel_mode(k))
                self.mode_buttons[s_key] = mode_btn
                self._update_mode_button_ui(s_key)

                cell_l.addWidget(mode_btn, 0, Qt.AlignVCenter)
                cell_l.addWidget(pill_lbl, 0, Qt.AlignVCenter)
                self.grid_layout.addWidget(cell_w, row, col + 1, Qt.AlignRight | Qt.AlignVCenter)
            else:
                self.grid_layout.addWidget(pill_lbl, row, col + 1, Qt.AlignRight | Qt.AlignVCenter)
            self.service_labels[s_key] = pill_lbl

        status_vbox.addLayout(self.grid_layout)
        self._update_instrument_service_labels()
        main_layout.addWidget(status_card)

        # ─── 5. VEZÉRLŐ GOMBOK ───
        action_layout = QHBoxLayout()
        action_layout.setSpacing(8)

        self.btn_start = QPushButton("🚀 TELJES INDÍTÁS")
        self.btn_start.setFixedHeight(34)
        self.btn_start.setCursor(Qt.PointingHandCursor)
        self.btn_start.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #27ae60, stop:1 #1e8449);
                border: 1px solid #2ecc71;
                font-size: 12px;
                font-weight: bold;
                color: #ffffff;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #2ecc71, stop:1 #27ae60);
                border-color: #ffffff;
            }
        """)
        self.btn_start.clicked.connect(self.action_start)
        action_layout.addWidget(self.btn_start, 2)

        self.btn_stop = QPushButton("⏹️ LEÁLLÍTÁS")
        self.btn_stop.setFixedHeight(34)
        self.btn_stop.setCursor(Qt.PointingHandCursor)
        self.btn_stop.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #c0392b, stop:1 #962d22);
                border: 1px solid #e74c3c;
                font-size: 12px;
                font-weight: bold;
                color: #ffffff;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #e74c3c, stop:1 #c0392b);
                border-color: #ffffff;
            }
        """)
        self.btn_stop.clicked.connect(self.action_stop)
        action_layout.addWidget(self.btn_stop, 1)

        self.btn_restart = QPushButton("🔄 ÚJRAINDÍTÁS")
        self.btn_restart.setFixedHeight(34)
        self.btn_restart.setCursor(Qt.PointingHandCursor)
        self.btn_restart.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #2980b9, stop:1 #1f618d);
                border: 1px solid #3498db;
                font-size: 12px;
                font-weight: bold;
                color: #ffffff;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #3498db, stop:1 #2980b9);
                border-color: #ffffff;
            }
        """)
        self.btn_restart.clicked.connect(self.action_restart)
        action_layout.addWidget(self.btn_restart, 1)

        self.btn_nuke = QPushButton("☢️ NUKE")
        self.btn_nuke.setFixedHeight(34)
        self.btn_nuke.setCursor(Qt.PointingHandCursor)
        self.btn_nuke.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #d35400, stop:1 #a04000);
                border: 1px solid #e67e22;
                font-size: 12px;
                font-weight: bold;
                color: #ffffff;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #e67e22, stop:1 #d35400);
                border-color: #ffffff;
            }
        """)
        self.btn_nuke.clicked.connect(self.action_nuke)
        action_layout.addWidget(self.btn_nuke, 1)

        main_layout.addLayout(action_layout)

        # ─── 6. ÉLŐ VÉGREHAJTÁSI LOG KONZOL ───
        log_card = QFrame()
        log_card.setProperty("class", "card")
        log_card.setStyleSheet("""
            QFrame {
                background-color: #1a1d21;
                border: 1px solid #2d333b;
                border-radius: 6px;
            }
        """)
        log_vbox = QVBoxLayout(log_card)
        log_vbox.setContentsMargins(10, 5, 10, 5)
        log_vbox.setSpacing(4)

        log_head = QHBoxLayout()
        lbl_console = QLabel("RENDSZERNAPLÓ ÉS MŰVELETI KIMENET:")
        lbl_console.setStyleSheet("font-size: 10px; font-weight: bold; color: #8fa0b3;")
        log_head.addWidget(lbl_console)
        log_head.addStretch()

        btn_clear = QPushButton("Napló törlése")
        btn_clear.setFixedHeight(20)
        btn_clear.setStyleSheet("font-size: 10px; padding: 1px 6px;")
        btn_clear.clicked.connect(self.clear_log)
        log_head.addWidget(btn_clear)
        log_vbox.addLayout(log_head)

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMinimumHeight(85)
        log_vbox.addWidget(self.log_text)

        main_layout.addWidget(log_card, 1)

        broker_name = self.get_broker_name()
        broker_sym = self.get_broker_symbol()
        self.append_log(f"✨ Scalper Station Pro inicializálva.\n   🏢 Bróker: {broker_name} | Instrumentum: {self.current_symbol} (MT5: {broker_sym})\n")

    def set_broker(self, broker_id: str):
        if broker_id not in BROKER_PROFILES or broker_id == self.current_broker:
            # Csak a gomb státuszát biztosítjuk
            self.update_broker_ui()
            return
        self.current_broker = broker_id
        os.environ["BROKER"] = self.current_broker
        os.environ["MT5_TERMINAL_PATH"] = self.get_terminal_path()
        os.environ["HISTORY_INIT_PATH"] = self.get_history_init_path()
        profile = BROKER_PROFILES.get(self.current_broker, {})
        os.environ["BRACKET_MODE"] = profile.get("bracket_mode", "ON")
        os.environ["EXECUTION_MODE"] = profile.get("execution_mode", "BRACKET")

        # Ha Admiralsra váltunk és a BTCUSD volt aktív, azonnal XAUUSD-re váltunk
        if not BROKER_PROFILES[self.current_broker]["allow_btc"] and self.current_symbol == "BTCUSD":
            self.current_symbol = "XAUUSD"
            os.environ["INSTRUMENT"] = "XAUUSD"
            os.environ["SYMBOL"] = "XAUUSD"
            self.append_log("⚠️ Admirals profil aktiválva: A BTCUSD kizárva ezen a brókeren! Automatikus váltás XAUUSD-re.\n")

        os.environ["BROKER_SYMBOL"] = self.get_broker_symbol()

        self.update_broker_ui()
        self.update_symbol_buttons()
        self.append_log(f"🏢 Bróker váltás: {self.get_broker_name()} | Cél: {self.current_symbol} (MT5: {self.get_broker_symbol()})\n")
        self.update_services_status()

    def update_broker_ui(self):
        is_adm = (self.current_broker == "ADMIRALS")
        if is_adm:
            self.btn_broker_adm.setChecked(True)
            self.btn_broker_adm.setStyleSheet("""
                QPushButton {
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #d35400, stop:1 #962d22);
                    color: #ffffff;
                    border: 2px solid #e67e22;
                    border-radius: 5px;
                    font-size: 11px;
                    font-weight: bold;
                    text-align: left;
                    padding: 2px 10px;
                }
            """)
            self.btn_broker_ic.setChecked(False)
            self.btn_broker_ic.setStyleSheet("""
                QPushButton {
                    background-color: #2b303c;
                    color: #8fa0b3;
                    border: 1px solid #3e4451;
                    border-radius: 5px;
                    font-size: 11px;
                    font-weight: normal;
                    text-align: left;
                    padding: 2px 10px;
                }
                QPushButton:hover {
                    background-color: #3b4252;
                    border-color: #5294e2;
                    color: #ffffff;
                }
            """)
            self.lbl_broker_badge.setText("🛡️ Admirals Group AS (CFD)")
            self.lbl_broker_badge.setStyleSheet("color: #f39c12; background: #2e2213; border: 1px solid #7e4b10; font-size: 10px; font-weight: bold; padding: 2px 6px; border-radius: 4px;")
            self.lbl_broker_info.setText("📌 Profil: 5 hagyományos CFD instrumentum (XAUUSD, EURUSD, GBPUSD, US500, US100) • BTCUSD kizárva • MT5: AdmiralsGroup-Demo")

            # BTCUSD gomb elrejtése Admirals profilon
            self.btn_btc.setVisible(False)
            self.btn_btc.setEnabled(False)

            # Szimbólum gombok feliratai Admirals MT5 szimbólumnevekkel
            self.btn_xau.setText("🥇 ARANY (XAUUSD-Z)")
            self.btn_eur.setText("💶 EUR/USD (EURUSD-Z)")
            self.btn_gbp.setText("💷 GBP/USD (GBPUSD-Z)")
            self.btn_sp500.setText("📈 S&P 500 ([SP500]-Z)")
            self.btn_us100.setText("🚀 NASDAQ 100 ([NQ100]-Z)")
        else:
            self.btn_broker_ic.setChecked(True)
            self.btn_broker_ic.setStyleSheet("""
                QPushButton {
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #2980b9, stop:1 #1a5276);
                    color: #ffffff;
                    border: 2px solid #3498db;
                    border-radius: 5px;
                    font-size: 11px;
                    font-weight: bold;
                    text-align: left;
                    padding: 2px 10px;
                }
            """)
            self.btn_broker_adm.setChecked(False)
            self.btn_broker_adm.setStyleSheet("""
                QPushButton {
                    background-color: #2b303c;
                    color: #8fa0b3;
                    border: 1px solid #3e4451;
                    border-radius: 5px;
                    font-size: 11px;
                    font-weight: normal;
                    text-align: left;
                    padding: 2px 10px;
                }
                QPushButton:hover {
                    background-color: #3b4252;
                    border-color: #e67e22;
                    color: #ffffff;
                }
            """)
            self.lbl_broker_badge.setText("🌐 IC Markets EU (CFD & Crypto)")
            self.lbl_broker_badge.setStyleSheet("color: #3daee9; background: #132433; border: 1px solid #1f4f7a; font-size: 10px; font-weight: bold; padding: 2px 6px; border-radius: 4px;")
            self.lbl_broker_info.setText("📌 Profil: Teljes 6-os univerzum (BTCUSD, XAUUSD, EURUSD, GBPUSD, US500, US100/USTEC) • MT5: ICMarketsEU-Demo")

            # BTCUSD gomb megjelenítése IC Markets profilon
            self.btn_btc.setVisible(True)
            self.btn_btc.setEnabled(True)

            # Szimbólum gombok feliratai IC Markets MT5 szimbólumnevekkel
            self.btn_btc.setText("₿ BITCOIN (BTCUSD)")
            self.btn_xau.setText("🥇 ARANY (XAUUSD)")
            self.btn_eur.setText("💶 EUR/USD (EURUSD)")
            self.btn_gbp.setText("💷 GBP/USD (GBPUSD)")
            self.btn_sp500.setText("📈 S&P 500 (US500)")
            self.btn_us100.setText("🚀 NASDAQ 100 (USTEC)")

    def _update_instrument_service_labels(self):
        if not hasattr(self, "service_name_labels") or not self.service_name_labels:
            return
        prof = get_instrument_profile(getattr(self, "current_symbol", "XAUUSD"))
        adv_lbl = self.service_name_labels.get("advisor")
        if adv_lbl:
            adv_lbl.setText(
                f"<span style='font-size:11px;'><b>🧠 Scalper Advisor ({prof['symbol']})</b></span><br>"
                f"<span style='font-size:9px; color:#788390;'>{prof['advisor_service_sub']}</span>"
            )
        cop_lbl = self.service_name_labels.get("copilot")
        if cop_lbl:
            cop_lbl.setText(
                f"<span style='font-size:11px;'><b>{prof['copilot_service_name']}</b></span><br>"
                f"<span style='font-size:9px; color:#788390;'>{prof['copilot_service_sub']}</span>"
            )

    def set_symbol(self, symbol: str):
        sym_clean = normalize_symbol(symbol)
        # Ha Admirals profilon vagyunk, a BTCUSD nem választható
        if not BROKER_PROFILES[self.current_broker]["allow_btc"] and sym_clean == "BTCUSD":
            QMessageBox.warning(self, "Tiltott instrumentum", "Az Admirals brókerprofilon a BTCUSD kizárásra került! Csak az 5 hagyományos CFD futhat.")
            return

        self.current_symbol = sym_clean
        os.environ["INSTRUMENT"] = self.current_symbol
        os.environ["SYMBOL"] = self.current_symbol
        os.environ["BROKER_SYMBOL"] = self.get_broker_symbol()

        self.update_symbol_buttons()
        self._update_instrument_service_labels()
        self.append_log(f"🎯 Választott instrumentum: {self.current_symbol} (MT5: {self.get_broker_symbol()})\n")
        self.update_services_status()

    def update_symbol_buttons(self):
        buttons = {
            "BTCUSD": (self.btn_btc, "#f39c12", "#b9770e", "#f39c12"),
            "XAUUSD": (self.btn_xau, "#d4af37", "#997d26", "#ffd700"),
            "EURUSD": (self.btn_eur, "#8e44ad", "#5b2c6f", "#9b59b6"),
            "GBPUSD": (self.btn_gbp, "#16a085", "#0e6251", "#1abc9c"),
            "US500":  (self.btn_sp500, "#2980b9", "#1a5276", "#3498db"),
            "US100":  (self.btn_us100, "#c0392b", "#78281f", "#e74c3c"),
        }
        for sym, (btn, col1, col2, border) in buttons.items():
            if self.current_symbol == sym:
                btn.setChecked(True)
                btn.setStyleSheet(f"""
                    QPushButton {{
                        background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {col1}, stop:1 {col2});
                        color: #ffffff;
                        border: 2px solid {border};
                        border-radius: 5px;
                        font-size: 11px;
                        font-weight: bold;
                        padding: 2px 6px;
                    }}
                """)
            else:
                btn.setChecked(False)
                btn.setStyleSheet("""
                    QPushButton {
                        background-color: #2b303c;
                        color: #a0a6ac;
                        border: 1px solid #3e4451;
                        border-radius: 5px;
                        font-size: 11px;
                        padding: 2px 6px;
                    }
                    QPushButton:hover {
                        background-color: #3b4252;
                        border-color: #5294e2;
                        color: #ffffff;
                    }
                """)

    def is_proc_alive(self, pattern: str):
        try:
            out = subprocess.check_output(["pgrep", "-f", pattern], text=True).strip()
            my_pid = os.getpid()
            pids = [int(p) for p in out.split() if p.isdigit() and int(p) != my_pid]
            if pids:
                return True, pids[0]
        except Exception:
            pass
        return False, None

    def set_pill(self, lbl, alive, text, bg=None, col=None, border=None):
        if not lbl:
            return
        if alive is True:
            bg = bg or "#1b3323"
            col = col or "#2ecc71"
            border = border or "#27ae60"
            prefix = "🟢 "
        elif alive == "warn":
            bg = bg or "#3d2c14"
            col = col or "#f39c12"
            border = border or "#e67e22"
            prefix = "🟡 "
        else:
            bg = bg or "#2e1c1e"
            col = col or "#ff6b6b"
            border = border or "#5a282c"
            prefix = "🔴 "

        lbl.setText(f"{prefix}{text}")
        lbl.setStyleSheet(f"""
            background-color: {bg};
            color: {col};
            border: 1px solid {border};
            border-radius: 4px;
            font-size: 10px;
            font-weight: bold;
            padding: 1px 4px;
        """)

    def update_services_status(self):
        """Megvizsgálja a folyamatok élő állapotát és frissíti a státusz-címkéket."""
        # 1. MT5 ellenőrzés
        mt5_alive, mt5_pid = self.is_proc_alive("terminal64.exe")
        lbl_mt5 = self.service_labels.get("mt5")
        if lbl_mt5:
            if mt5_alive:
                self.set_pill(lbl_mt5, True, f"FUT (PID {mt5_pid})")
            else:
                self.set_pill(lbl_mt5, False, "LEÁLLÍTVA")

        # 2. MT5 EA TCP kapcsolat ellenőrzés
        ea_connected = False
        try:
            ss_out = subprocess.check_output("ss -tn | grep ESTAB | grep ':5556'", shell=True, text=True)
            ea_connected = ":5556" in ss_out
        except Exception:
            pass

        # 3. Komponensek PID ellenőrzése
        checks = {
            "bridge":    ('scalper_v6_online_bridge.py', f'/tmp/scalper_v6_bridge_{self.current_symbol}.pid'),
            "tvchart":   ('tv_chart_standalone.py',      f'/tmp/tv_chart_standalone_{self.current_symbol}.pid'),
            "hmm":       ('hmm_viz_panel.py',           f'/tmp/hmm_viz_panel_{self.current_symbol}.pid'),
            "panel":     ('trading_panel/main.py',         f'/tmp/trading_panel_{self.current_symbol}.pid'),
            "indicator": ('indicator_panel.py',         f'/tmp/indicator_panel_{self.current_symbol}.pid'),
            "advisor":   ('advisor_window.py',          f'/tmp/scalper_advisor_{self.current_symbol}.pid'),
            "copilot":   ('copilot_panel.py',           f'/tmp/copilot_panel_{self.current_symbol}.pid'),
            "watchdog":  ('scalper_watchdog.py',        f'/tmp/scalper_watchdog_{self.current_symbol}.pid'),
        }

        bridge_alive = False
        for s_key, (proc_pattern, pid_file) in checks.items():
            pid = None
            if os.path.exists(pid_file):
                try:
                    with open(pid_file, 'r') as f:
                        f_pid = int(f.read().strip())
                    if os.path.exists(f"/proc/{f_pid}"):
                        pid = f_pid
                except Exception:
                    pass

            if pid is None:
                alive, found_pid = self.is_proc_alive(proc_pattern)
                if alive:
                    pid = found_pid

            if s_key == "bridge" and pid:
                bridge_alive = True

            lbl = self.service_labels.get(s_key)
            if lbl:
                if pid:
                    if s_key in ("hmm", "indicator") and self.launcher_prefs.get(f"{s_key}_mode", "desktop") == "background":
                        self.set_pill(lbl, True, f"HÁTTÉR ({pid})")
                    else:
                        self.set_pill(lbl, True, f"FUT (PID {pid})")
                else:
                    self.set_pill(lbl, False, "LEÁLLÍTVA")

        # EA link pill frissítése
        lbl_ea = self.service_labels.get("ealink")
        if lbl_ea:
            if ea_connected:
                self.set_pill(lbl_ea, True, "CSATLAKOZVA")
            elif bridge_alive:
                self.set_pill(lbl_ea, "warn", "VÁRAKOZÁS EA-RA")
            else:
                self.set_pill(lbl_ea, False, "NINCS ADAT")

        # 4. Élő Tick szöveg kiolvasása a bridge logból
        bridge_log = f"/tmp/scalper_v6_bridge_{self.current_symbol}.log"
        tick_info = "Nincs aktív adatfolyam"
        if os.path.exists(bridge_log):
            try:
                out = subprocess.check_output(f"tail -n 10 '{bridge_log}'", shell=True, text=True, errors="ignore")
                for line in reversed(out.strip().splitlines()):
                    if "tick=" in line and "price=" in line:
                        parts = line.split()
                        price_part = next((p for p in parts if p.startswith("price=")), "")
                        time_part = next((p for p in parts if p.startswith("m1=")), "")
                        tick_info = f"Ár: {price_part.replace('price=', '')} USD | M1: {time_part.replace('m1=', '')}"
                        break
            except Exception:
                pass

        broker_name = self.get_broker_name()
        broker_sym = self.get_broker_symbol()
        sym_disp = f"{self.current_symbol} ({broker_sym})" if broker_sym != self.current_symbol else self.current_symbol
        if ea_connected:
            self.lbl_tick_status.setText(f"📡 Élő MT5 Adatfolyam [{broker_name} • {sym_disp}]: 🟢 {tick_info} (ZMQ PUB 5557 Aktív)")
            self.lbl_tick_status.setStyleSheet("font-size: 11px; color: #2ecc71; padding: 5px 10px; background: #15291e; border: 1px solid #27ae60; border-radius: 4px;")
        elif bridge_alive:
            self.lbl_tick_status.setText(f"📡 Élő MT5 Adatfolyam [{broker_name} • {sym_disp}]: 🟡 Várakozás MT5 EA kapcsolatra a TCP 5556 porton...")
            self.lbl_tick_status.setStyleSheet("font-size: 11px; color: #f39c12; padding: 5px 10px; background: #332613; border: 1px solid #d35400; border-radius: 4px;")
        else:
            self.lbl_tick_status.setText(f"📡 Élő MT5 Adatfolyam [{broker_name} • {sym_disp}]: 🔴 A Bridge és a háttérrendszer nem fut.")
            self.lbl_tick_status.setStyleSheet("font-size: 11px; color: #e74c3c; padding: 5px 10px; background: #2b1819; border: 1px solid #c0392b; border-radius: 4px;")

    def launch_mt5(self):
        alive, pid = self.is_proc_alive("terminal64.exe")
        if alive:
            self.append_log(f"ℹ️ MetaTrader 5 már fut (PID {pid}).\n")
            return
        term_path = self.get_terminal_path()
        broker_name = self.get_broker_name()
        self.append_log(f"🚀 MetaTrader 5 indítása Wine alatt ({broker_name})...\n   Útvonal: {term_path}\n")
        cmd = f'env WINEPREFIX=/home/Jules/.wine setsid nohup wine "{term_path}" >/dev/null 2>&1 &'
        subprocess.run(cmd, shell=True)
        time.sleep(1)
        self.update_services_status()

    def show_error_logs(self):
        self.append_log("\n══════════════════════════════════════════════════════════\n")
        self.append_log("📋 RENDSZER & CHART HIBANAPLÓK (Központi diagnosztika)\n")
        self.append_log("══════════════════════════════════════════════════════════\n")
        for log_file in [
            "/data/LGBM_copilot/logs/chart_errors.log",
            "/data/LGBM_copilot/logs/watchdog_errors.log",
            "/data/LGBM_copilot/logs/bridge_errors.log",
        ]:
            if os.path.exists(log_file):
                self.append_log(f"\n--- {log_file} ---\n")
                try:
                    out = subprocess.check_output(f"tail -n 20 '{log_file}'", shell=True, text=True, errors="ignore")
                    self.append_log(out if out.strip() else "(A fájl üres, nincs rögzített hiba)\n")
                except Exception as e:
                    self.append_log(f"Nem sikerült olvasni: {e}\n")
            else:
                self.append_log(f"\n--- {log_file} nem létezik (nincs hiba) ---\n")
        self.append_log("══════════════════════════════════════════════════════════\n")

    def execute_command(self, cmd_action: str):
        if self.worker and self.worker.isRunning():
            QMessageBox.warning(self, "Folyamatban lévő művelet", "Egy művelet már fut! Kérlek várd meg a befejezését.")
            return

        self.set_buttons_enabled(False)
        cmd = f"bash {START_SCRIPT} {cmd_action}"
        env = os.environ.copy()
        env["BROKER"] = self.current_broker
        env["INSTRUMENT"] = self.current_symbol
        env["SYMBOL"] = self.current_symbol
        env["BROKER_SYMBOL"] = self.get_broker_symbol()
        env["HISTORY_INIT_PATH"] = self.get_history_init_path()
        env["MT5_TERMINAL_PATH"] = self.get_terminal_path()
        profile = BROKER_PROFILES.get(self.current_broker, {})
        env["BRACKET_MODE"] = profile.get("bracket_mode", "ON")
        env["EXECUTION_MODE"] = profile.get("execution_mode", "BRACKET")

        broker_name = self.get_broker_name()
        broker_sym = self.get_broker_symbol()
        bracket_info = "Bracket: OFF (Instant Market)" if env["BRACKET_MODE"] == "OFF" else "Bracket: ON"
        self.append_log(f"\n══════════════════════════════════════════════════════════\n")
        self.append_log(f"▶ Művelet: {cmd_action.upper()} | Bróker: {broker_name} | {bracket_info} | Instrumentum: {self.current_symbol} (MT5: {broker_sym})\n")
        self.append_log(f"══════════════════════════════════════════════════════════\n")

        self.worker = CommandWorker(cmd, env=env)
        self.worker.output_signal.connect(self.append_log)
        self.worker.finished_signal.connect(self.on_command_finished)
        self.worker.start()

    def on_command_finished(self, return_code):
        self.set_buttons_enabled(True)
        self.update_services_status()
        if return_code == 0:
            self.append_log(f"\n✅ Művelet sikeresen befejeződött (kód 0).\n")
        else:
            self.append_log(f"\n⚠️ Művelet befejeződött kilépési kóddal: {return_code}\n")

    def set_buttons_enabled(self, enabled: bool):
        self.btn_start.setEnabled(enabled)
        self.btn_stop.setEnabled(enabled)
        self.btn_restart.setEnabled(enabled)
        self.btn_nuke.setEnabled(enabled)

    def action_start(self):
        alive, _ = self.is_proc_alive("terminal64.exe")
        if not alive:
            self.append_log("ℹ️ MetaTrader 5 (terminal64.exe) nem fut — automatikus indítás Wine alatt...\n")
            self.launch_mt5()
        self.execute_command("start")

    def action_stop(self):
        self.execute_command("stop")

    def action_restart(self):
        self.execute_command("restart")

    def action_nuke(self):
        self.execute_command("nuke")

    def launch_calendar(self):
        if os.path.exists(CALENDAR_BIN):
            subprocess.Popen([CALENDAR_BIN])
            self.append_log("📅 Gazdasági Naptár elindítva.\n")
        else:
            QMessageBox.warning(self, "Naptár nem található", f"Nem található a futtatható állomány: {CALENDAR_BIN}")

    def append_log(self, text: str):
        self.log_text.moveCursor(QTextCursor.End)
        self.log_text.insertPlainText(text)
        self.log_text.moveCursor(QTextCursor.End)

    def _load_launcher_prefs(self) -> dict:
        defaults = {"hmm_mode": "desktop", "indicator_mode": "desktop"}
        try:
            if os.path.exists(PREFS_PATH):
                with open(PREFS_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    defaults.update({k: v for k, v in data.items() if v in ("desktop", "background")})
        except Exception:
            pass
        return defaults

    def _save_launcher_prefs(self):
        try:
            os.makedirs(os.path.dirname(PREFS_PATH), exist_ok=True)
            tmp_path = f"{PREFS_PATH}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(self.launcher_prefs, f, indent=2)
            os.replace(tmp_path, PREFS_PATH)
        except Exception as e:
            self.append_log(f"⚠️ Preferencia mentési hiba: {e}\n")

    def _update_mode_button_ui(self, s_key: str):
        btn = self.mode_buttons.get(s_key)
        if not btn:
            return
        mode = self.launcher_prefs.get(f"{s_key}_mode", "desktop")
        if mode == "background":
            btn.setText("🕶️ Háttérben")
            btn.setStyleSheet("""
                QPushButton {
                    background-color: #2b2438;
                    color: #c3b1e1;
                    border: 1px solid #6c5ce7;
                    border-radius: 4px;
                    font-size: 10px;
                    font-weight: bold;
                    padding: 1px 6px;
                }
                QPushButton:hover {
                    background-color: #3a3052;
                    border-color: #a29bfe;
                    color: #ffffff;
                }
            """)
        else:
            btn.setText("🖥️ Asztalon")
            btn.setStyleSheet("""
                QPushButton {
                    background-color: #163047;
                    color: #63b3ed;
                    border: 1px solid #3182ce;
                    border-radius: 4px;
                    font-size: 10px;
                    font-weight: bold;
                    padding: 1px 6px;
                }
                QPushButton:hover {
                    background-color: #1f4363;
                    border-color: #63b3ed;
                    color: #ffffff;
                }
            """)

    def toggle_panel_mode(self, s_key: str):
        pref_key = f"{s_key}_mode"
        curr = self.launcher_prefs.get(pref_key, "desktop")
        new_mode = "background" if curr == "desktop" else "desktop"
        self.launcher_prefs[pref_key] = new_mode
        self._save_launcher_prefs()
        self._update_mode_button_ui(s_key)

        proc_map = {
            "hmm": ("hmm_viz_panel.py", f"/tmp/hmm_viz_panel_{self.current_symbol}.pid", "🔮 HMM Regime Panel"),
            "indicator": ("indicator_panel.py", f"/tmp/indicator_panel_{self.current_symbol}.pid", "📊 Flow & Momentum Indikátor"),
        }
        proc_pattern, pid_file, label = proc_map[s_key]
        pid = None
        if os.path.exists(pid_file):
            try:
                with open(pid_file, "r") as f:
                    f_pid = int(f.read().strip())
                if os.path.exists(f"/proc/{f_pid}"):
                    pid = f_pid
            except Exception:
                pass
        if pid is None:
            alive, found_pid = self.is_proc_alive(proc_pattern)
            if alive:
                pid = found_pid

        sig_msg = "következő indulástól érvényes"
        if pid:
            try:
                sig = signal.SIGUSR2 if new_mode == "background" else signal.SIGUSR1
                os.kill(pid, sig)
                sig_msg = f"élő folyamat (PID {pid}) azonnal átkapcsolva"
            except Exception as e:
                sig_msg = f"élő jelzés hiba ({e}), induláskor érvényes"

        mode_txt = "🕶️ Háttérben (rejtve)" if new_mode == "background" else "🖥️ Asztalon (látható)"
        self.append_log(f"{label} mód: {mode_txt} — {sig_msg}.\n")
        self.update_services_status()

    def clear_log(self):
        self.log_text.clear()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Scalper Station Pro")
    window = ScalperStationGUI()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
