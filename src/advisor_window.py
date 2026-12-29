#!/usr/bin/env python3
"""
Scalper Advisor Önálló GUI Vezérlőpult — Kétoszlopos + Alsó Szinergia Kiadás
=============================================================================
Kifejezetten 1600x900 és többmonitoros elrendezésre tervezve:
- Kétoszlopos elrendezés (Bal: HMM Okosságok, Jobb: TRA-TCN 5 idősík + Konfluencia)
- Párhuzamos Kétsávos (DualBar: ZÖLD Long + PIROS Short) megjelenítés minden sorban
- Dinamikus színintenzitás: ÉLÉNK smaragdzöld/kárminvörös dominanciánál, SZÜRKÍTETT tompa árnyalat zajban/vesztesnél
- Dinamikus szöveg- és bárelem méretezés egérrel történő ablakméretezéskor (Minimum: 960x640)
- Golyóálló valós idejű MT5 pozícióérzékelés (pos_types, pos_prices, margin, pos_profit)
"""

import sys
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import time
import json
import threading
import collections
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, Any, Optional

import zmq
import pandas as pd
import numpy as np

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QFrame, QProgressBar, QTextEdit, QGridLayout,
    QTabWidget, QTextBrowser, QScrollArea, QSizePolicy
)
from PyQt5.QtCore import QThread, pyqtSignal, Qt, QTimer, QRectF
from PyQt5.QtGui import QColor, QFont, QPainter, QBrush, QPen

# Moduláris Advisor import
sys.path.insert(0, '/data/LGBM_copilot/src')
from advisor import ScalperAdvisor, AdvisorConfig
from instrument_profiles import (
    normalize_symbol,
    get_instrument_profile,
    build_tcn_guide_html,
    format_hmm_micro_contrast,
)
from commander_hud_formatter import (
    extract_commander_snapshot,
    format_commander_hud_html,
    resolve_btc_hmm_truth,
)


# KDE Breeze Dark Színpaletta és Alap Stíluslap
BREEZE_DARK_QSS = """
QMainWindow {
    background-color: #1a1c1e;
}

QWidget {
    background-color: #1a1c1e;
    color: #eff0f1;
    font-family: 'Noto Sans', 'Segoe UI', sans-serif;
    font-size: 13px;
}

QTextEdit {
    background-color: #131517;
    border: 1px solid #2d3136;
    border-radius: 4px;
    color: #eff0f1;
    font-size: 11px;
    padding: 4px;
    line-height: 1.3;
}

QFrame.card-outer {
    background-color: #232629;
    border: 1px solid #3e444a;
    border-radius: 5px;
    padding: 4px;
}

QFrame.card-inner {
    background-color: #202326;
    border: 1px solid #31363b;
    border-radius: 4px;
    padding: 3px;
}

QFrame.column-box {
    background-color: #202326;
    border: 1px solid #3a3f44;
    border-radius: 5px;
    padding: 4px;
}

QFrame.bottom-box {
    background-color: #1c2024;
    border: 1px solid #00aaff;
    border-radius: 5px;
    padding: 4px;
}

QFrame.veto-banner-safe {
    background-color: #162a1c;
    border: 1px solid #27ae60;
    border-radius: 4px;
    padding: 4px 8px;
}

QFrame.veto-banner-alert {
    background-color: #3d1718;
    border: 1px solid #da4453;
    border-radius: 4px;
    padding: 4px 8px;
}

QProgressBar {
    background-color: #131517;
    border: 1px solid #31363b;
    border-radius: 3px;
    height: 24px;
    text-align: center;
    color: #ffffff;
    font-size: 11px;
    font-weight: bold;
}

QProgressBar::chunk {
    border-radius: 2px;
}

QTabWidget::pane {
    border: 1px solid #3a3f44;
    background-color: #202326;
    border-radius: 6px;
    top: -1px;
}

QTabBar::tab {
    background-color: #16181b;
    color: #90a4ae;
    border: 1px solid #2d3136;
    border-bottom: none;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    padding: 3px 8px;
    font-size: 11px;
    font-weight: bold;
    margin-right: 2px;
}

QTabBar::tab:selected {
    background-color: #202326;
    color: #00E5FF;
    border: 1px solid #3a3f44;
    border-bottom: 2px solid #00E5FF;
}

QTabBar::tab:hover:!selected {
    background-color: #26292d;
    color: #ffffff;
}

QTextBrowser {
    background-color: #131517;
    border: 1px solid #2d3136;
    border-radius: 5px;
    color: #d1d4dc;
    font-size: 12px;
    padding: 10px;
    line-height: 1.5;
}
"""


class ZMQFeedWorker(QThread):
    """Háttérszál a ZMQ 5557 portról érkező élő MT5 adatok fogadására."""
    new_data_signal = pyqtSignal(dict)
    connection_status_signal = pyqtSignal(bool)

    def __init__(self, port=5557):
        super().__init__()
        self.port = port
        self.running = True

    def run(self):
        context = zmq.Context()
        context.setsockopt(zmq.LINGER, 0)
        socket = context.socket(zmq.SUB)
        socket.setsockopt_string(zmq.SUBSCRIBE, "")
        socket.setsockopt(zmq.RCVTIMEO, 1000)

        endpoint = f"tcp://127.0.0.1:{self.port}"
        try:
            socket.connect(endpoint)
            print(f"[Advisor ZMQ] Csatlakozva: {endpoint}")
        except Exception as e:
            print(f"[Advisor ZMQ] Hiba a csatlakozáskor: {e}")
            self.connection_status_signal.emit(False)
            return

        connected = False
        last_recv_time = time.time()
        while self.running:
            try:
                # Read latest message, draining any queue backlog to keep GUI responsive
                msg = socket.recv_string()
                last_recv_time = time.time()
                while True:
                    try:
                        msg = socket.recv_string(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        break

                if not connected:
                    connected = True
                    self.connection_status_signal.emit(True)
                if msg.startswith("HUD "):
                    msg = msg[4:]
                data = json.loads(msg)
                self.new_data_signal.emit(data)
                self.msleep(35)  # Max ~28 Hz rate limit (reduces CPU overhead)
            except zmq.Again:
                # Stabil kapcsolat: csak akkor tekintjük lekapcsoltnak, ha 10 mp-ig egyetlen tick sem érkezik
                # Ezzel megszűnik a piaci csendek (2-5 mp) alatti indokolatlan "🔴 Nincs jel" villogás
                if connected and (time.time() - last_recv_time > 10.0):
                    connected = False
                    self.connection_status_signal.emit(False)
            except Exception:
                pass

        socket.close()
        context.term()

    def stop(self):
        self.running = False
        self.wait(1000)


class AdvisorEvalWorker(QThread):
    """Háttérszál a nehéz ML/HMM/TRA-TCN kiértékeléshez a GUI blokkolása nélkül."""
    eval_ready_signal = pyqtSignal(dict, float, dict)

    def __init__(self, advisor):
        super().__init__()
        self.advisor = advisor
        self.running = True
        self._pending_task = None
        self._lock = threading.Lock()

    def trigger_eval(self, bars_list: list, spread: float, price: float, raw_data: dict):
        with self._lock:
            self._pending_task = (bars_list, spread, price, raw_data)

    def run(self):
        while self.running:
            task = None
            with self._lock:
                if self._pending_task is not None:
                    task = self._pending_task
                    self._pending_task = None

            if task is not None:
                bars_list, spread, price, raw_data = task
                try:
                    df_bars = pd.DataFrame(bars_list)
                    df_bars['Timestamp'] = pd.to_datetime(df_bars['Timestamp'])
                    df_bars.set_index('Timestamp', inplace=True)

                    eval_res = self.advisor.evaluate_bar(
                        bars_df=df_bars,
                        current_spread_pts=spread,
                        in_news_blackout=False,
                        mt5_hud_data=raw_data
                    )
                    self.eval_ready_signal.emit(eval_res, price, raw_data)
                except Exception as e:
                    print(f"[AdvisorEvalWorker] ⚠️ Hiba a kiértékeléskor: {e}")

            self.msleep(100)

    def stop(self):
        self.running = False
        self.wait(1000)


class DualBarRow(QWidget):
    """Kétsávos (Zöld Long + Piros Short) párhuzamos sáv színintenzitással és szürkítéssel."""

    def __init__(self, label: str, role_desc: str, parent=None, compact: bool = False):
        super().__init__(parent)
        self.role_desc = role_desc
        self._compact = bool(compact)
        self._scale = 1.0

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        # 1. Név
        self.lbl_name = QLabel(f"<b>{label}</b>")
        self.lbl_name.setFixedWidth(46 if self._compact else 56)
        self.lbl_name.setStyleSheet("color: #3daee9; font-size: 10px; font-weight: bold;")
        self.lbl_name.setToolTip(role_desc)

        # 2. Badge
        self.lbl_badge = QLabel("FLAT")
        self.lbl_badge.setFixedWidth(38 if self._compact else 44)
        self.lbl_badge.setFixedHeight(17)
        self.lbl_badge.setAlignment(Qt.AlignCenter)
        self.lbl_badge.setStyleSheet(
            "background-color: #31363b; color: #bdc3c7; border: 1px solid #4d545b; "
            "border-radius: 3px; font-weight: bold; font-size: 9px; padding: 0px;"
        )

        # 3. ZÖLD SÁV (LONG)
        self.bar_long = QProgressBar()
        self.bar_long.setFixedHeight(17)
        self.bar_long.setMinimumWidth(30 if self._compact else 36)
        self.bar_long.setStyleSheet(
            "QProgressBar { background-color: #101e14; border: 1px solid #2e7d32; border-radius: 3px; text-align: center; color: #c8e6c9; font-size: 9px; font-weight: bold; } "
            "QProgressBar::chunk { background-color: #2e7d32; border-radius: 2px; }"
        )

        # 4. PIROS SÁV (SHORT)
        self.bar_short = QProgressBar()
        self.bar_short.setFixedHeight(17)
        self.bar_short.setMinimumWidth(30 if self._compact else 36)
        self.bar_short.setStyleSheet(
            "QProgressBar { background-color: #211214; border: 1px solid #c62828; border-radius: 3px; text-align: center; color: #ffcdd2; font-size: 9px; font-weight: bold; } "
            "QProgressBar::chunk { background-color: #c62828; border-radius: 2px; }"
        )

        # 5. Delta (Különbség)
        self.lbl_details = QLabel("Δ 0%")
        self.lbl_details.setFixedWidth(34 if self._compact else 38)
        self.lbl_details.setAlignment(Qt.AlignCenter)
        self.lbl_details.setStyleSheet("color: #eff0f1; font-size: 9px; font-family: monospace;")

        # 6. Extra / Küszöb
        self.lbl_extra = QLabel("---")
        self.lbl_extra.setFixedWidth(32 if self._compact else 44)
        self.lbl_extra.setStyleSheet("color: #a0a6ac; font-size: 9px;")

        layout.addWidget(self.lbl_name)
        layout.addWidget(self.lbl_badge)
        layout.addWidget(self.bar_long, stretch=1)
        layout.addWidget(self.bar_short, stretch=1)
        layout.addWidget(self.lbl_details)
        layout.addWidget(self.lbl_extra)

    def set_scale(self, scale: float):
        """Dinamikus méretezés az ablak méretével arányosan, kliplés és görgetés nélkül."""
        self._scale = scale
        bar_h = max(15, min(19, int(round(17 * scale))))
        f_name = max(9, min(11, int(round(10 * scale))))
        f_det = max(9, min(10, int(round(9.5 * scale))))

        base_w_name = 46 if self._compact else 56
        base_w_badge = 38 if self._compact else 44
        base_w_det = 34 if self._compact else 38
        base_w_ext = 32 if self._compact else 44

        self.lbl_name.setFixedWidth(max(base_w_name, int(round(base_w_name * min(scale, 1.10)))))
        self.lbl_name.setStyleSheet(f"color: #3daee9; font-size: {f_name}px; font-weight: bold;")
        self.lbl_badge.setFixedWidth(max(base_w_badge, int(round(base_w_badge * min(scale, 1.10)))))
        self.lbl_badge.setFixedHeight(bar_h)
        self.bar_long.setFixedHeight(bar_h)
        self.bar_short.setFixedHeight(bar_h)
        self.lbl_details.setFixedWidth(max(base_w_det, int(round(base_w_det * min(scale, 1.10)))))
        self.lbl_details.setStyleSheet(f"color: #eff0f1; font-size: {f_det}px; font-family: monospace;")
        self.lbl_extra.setFixedWidth(max(base_w_ext, int(round(base_w_ext * min(scale, 1.10)))))

    def update_values(self, signal: str, conf: int, p_long: float, p_short: float, p_neutral: float, extra_str: str = "", threshold: float = 0.36):
        delta = p_long - p_short
        delta_pct = int(round(delta * 100))
        f_sz = max(9, min(10, int(round(9.5 * self._scale))))

        p_l_pct = int(round(p_long * 100))
        p_s_pct = int(round(p_short * 100))

        self.bar_long.setValue(p_l_pct)
        self.bar_short.setValue(p_s_pct)

        # ── SZÍNINTENZITÁS: FINOMAN SZÜRKÍTETT, SZEMKÍMÉLŐ ÁRNYALATOK ──
        # ZÖLD (LONG) SÁV:
        if "LONG" in signal or "BUY" in signal:
            # ÉLÉNK SLATE-ZÖLD (Erős dominancia, szürkével tompítva, nem vakít)
            l_style = (
                f"QProgressBar {{ background-color: #122017; border: 1.5px solid #389b5c; border-radius: 3px; text-align: center; color: #e2f5ea; font-size: {f_sz}px; font-weight: bold; }} "
                "QProgressBar::chunk {{ background-color: #389b5c; border-radius: 2px; }}"
            )
            l_fmt = f"L:{p_l_pct}%*"
        elif delta >= 0.025:
            # MÉRSÉKELT ZÖLD (Enyhe tilt)
            l_style = (
                f"QProgressBar {{ background-color: #101c14; border: 1px solid #2a613b; border-radius: 3px; text-align: center; color: #b7dfc5; font-size: {f_sz}px; font-weight: bold; }} "
                "QProgressBar::chunk {{ background-color: #2a613b; border-radius: 2px; }}"
            )
            l_fmt = f"L:{p_l_pct}%"
        else:
            # SZÜRKÍTETT / TOMPA SÖTÉTZÖLD (Semleges / zaj)
            l_style = (
                f"QProgressBar {{ background-color: #131517; border: 1px solid #2d3830; border-radius: 3px; text-align: center; color: #78909c; font-size: {f_sz}px; font-weight: normal; }} "
                "QProgressBar::chunk {{ background-color: #233d28; border-radius: 2px; }}"
            )
            l_fmt = f"L:{p_l_pct}%"

        if getattr(self, '_last_l_style', None) != l_style:
            self.bar_long.setStyleSheet(l_style)
            self._last_l_style = l_style
        self.bar_long.setFormat(l_fmt)

        # PIROS (SHORT) SÁV:
        if "SHORT" in signal or "SELL" in signal:
            # ÉLÉNK SLATE-CRIMSON (Erős dominancia, finoman szürkítve a szem kímélésére)
            s_style = (
                f"QProgressBar {{ background-color: #261416; border: 1.5px solid #b84040; border-radius: 3px; text-align: center; color: #fde8e8; font-size: {f_sz}px; font-weight: bold; }} "
                "QProgressBar::chunk {{ background-color: #b84040; border-radius: 2px; }}"
            )
            s_fmt = f"S:{p_s_pct}%*"
        elif delta <= -0.025:
            # MÉRSÉKELT PIROS (Enyhe tilt)
            s_style = (
                f"QProgressBar {{ background-color: #1f1214; border: 1px solid #8c3030; border-radius: 3px; text-align: center; color: #f3c4c4; font-size: {f_sz}px; font-weight: bold; }} "
                "QProgressBar::chunk {{ background-color: #8c3030; border-radius: 2px; }}"
            )
            s_fmt = f"S:{p_s_pct}%"
        else:
            # SZÜRKÍTETT / TOMPA SÖTÉTPIROS (Semleges / zaj)
            s_style = (
                f"QProgressBar {{ background-color: #131517; border: 1px solid #38282a; border-radius: 3px; text-align: center; color: #78909c; font-size: {f_sz}px; font-weight: normal; }} "
                "QProgressBar::chunk {{ background-color: #402024; border-radius: 2px; }}"
            )
            s_fmt = f"S:{p_s_pct}%"

        if getattr(self, '_last_s_style', None) != s_style:
            self.bar_short.setStyleSheet(s_style)
            self._last_s_style = s_style
        self.bar_short.setFormat(s_fmt)

        # Badge és Delta formázása
        det_pfx = "" if self._compact else "Δ"
        if "LONG" in signal or "BUY" in signal or "BULL" in signal:
            self.lbl_badge.setText(signal)
            b_style = f"background-color: #14281b; color: #86efac; border: 1.5px solid #389b5c; border-radius: 3px; font-weight: bold; font-size: {f_sz}px; padding: 0px;"
            self.lbl_details.setText(f"<b style='color:#389b5c;'>{det_pfx}+{delta_pct}%</b>")
        elif "SHORT" in signal or "SELL" in signal or "BEAR" in signal:
            self.lbl_badge.setText(signal)
            b_style = f"background-color: #2c1619; color: #fca5a5; border: 1.5px solid #b84040; border-radius: 3px; font-weight: bold; font-size: {f_sz}px; padding: 0px;"
            self.lbl_details.setText(f"<b style='color:#b84040;'>{det_pfx}{delta_pct}%</b>")
        elif "FLAT-U" in signal:
            self.lbl_badge.setText("FL ↗" if self._compact else "FLAT ↗")
            b_style = f"background-color: #15241a; color: #81c784; border: 1px solid #2e7d32; border-radius: 3px; font-weight: bold; font-size: {f_sz}px; padding: 0px;"
            self.lbl_details.setText(f"<span style='color:#81c784;'>{det_pfx}+{delta_pct}%</span>")
        elif "FLAT-D" in signal:
            self.lbl_badge.setText("FL ↘" if self._compact else "FLAT ↘")
            b_style = f"background-color: #291618; color: #e57373; border: 1px solid #8c3030; border-radius: 3px; font-weight: bold; font-size: {f_sz}px; padding: 0px;"
            self.lbl_details.setText(f"<span style='color:#e57373;'>{det_pfx}{delta_pct}%</span>")
        else:
            if delta >= 0.025:
                self.lbl_badge.setText("CH↗" if self._compact else "CHOP↗")
                b_style = f"background-color: #15241a; color: #81c784; border: 1px solid #2e7d32; border-radius: 3px; font-weight: bold; font-size: {f_sz}px; padding: 0px;"
                self.lbl_details.setText(f"<span style='color:#81c784;'>{det_pfx}+{delta_pct}%</span>")
            elif delta <= -0.025:
                self.lbl_badge.setText("CH↘" if self._compact else "CHOP↘")
                b_style = f"background-color: #291618; color: #e57373; border: 1px solid #8c3030; border-radius: 3px; font-weight: bold; font-size: {f_sz}px; padding: 0px;"
                self.lbl_details.setText(f"<span style='color:#e57373;'>{det_pfx}{delta_pct}%</span>")
            else:
                self.lbl_badge.setText("FLAT")
                b_style = f"background-color: #26292c; color: #9e9e9e; border: 1px solid #4d545b; border-radius: 3px; font-weight: bold; font-size: {f_sz}px; padding: 0px;"
                self.lbl_details.setText(f"<span style='color:#7f8c8d;'>{det_pfx}0%</span>")

        if getattr(self, '_last_b_style', None) != b_style:
            self.lbl_badge.setStyleSheet(b_style)
            self._last_b_style = b_style

        if extra_str:
            self.lbl_extra.setText(extra_str)


class OrderBookLadderRow(QWidget):
    """Emberi Order Book sávsor: ársáv, arányos színes mélységi csík és BTC/$M volumen."""

    def __init__(self, is_ask: bool = True, parent=None):
        super().__init__(parent)
        self._is_ask = bool(is_ask)
        self.setFixedHeight(19)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 0, 2, 0)
        layout.setSpacing(4)

        self.lbl_band = QLabel("+0..25")
        self.lbl_band.setFixedWidth(122)
        self.lbl_band.setStyleSheet(
            f"color: {'#fca5a5' if self._is_ask else '#86efac'}; "
            "font-size: 9px; font-family: monospace; font-weight: bold;"
        )

        self.bar_vol = QProgressBar()
        self.bar_vol.setFixedHeight(15)
        self.bar_vol.setRange(0, 100)
        self.bar_vol.setTextVisible(True)
        self.bar_vol.setFormat("")
        if self._is_ask:
            self.bar_vol.setStyleSheet(
                "QProgressBar { background-color: #181113; border: 1px solid #4c1d24; border-radius: 2px; text-align: center; color: #fee2e2; font-size: 9px; font-weight: bold; } "
                "QProgressBar::chunk { background-color: #b84040; border-radius: 1px; }"
            )
        else:
            self.bar_vol.setStyleSheet(
                "QProgressBar { background-color: #101914; border: 1px solid #1e4d2b; border-radius: 2px; text-align: center; color: #dcfce7; font-size: 9px; font-weight: bold; } "
                "QProgressBar::chunk { background-color: #2f855a; border-radius: 1px; }"
            )

        self.lbl_vol = QLabel("0 B | $0.0M")
        self.lbl_vol.setFixedWidth(96)
        self.lbl_vol.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.lbl_vol.setStyleSheet(
            f"color: {'#f87171' if self._is_ask else '#4ade80'}; "
            "font-size: 9px; font-family: monospace; font-weight: bold;"
        )

        layout.addWidget(self.lbl_band)
        layout.addWidget(self.bar_vol, stretch=1)
        layout.addWidget(self.lbl_vol)

    def set_data(self, band_lbl: str, px_lo: int, px_hi: int, btc: float, usd_m: float, pct: int, is_wall: bool = False):
        if px_lo > 0 and px_hi > 0:
            self.lbl_band.setText(f"{band_lbl:10s} {px_lo}-{px_hi}")
        else:
            self.lbl_band.setText(band_lbl)
        self.bar_vol.setValue(max(2, min(100, int(pct))) if btc > 0.0 else 0)
        star = "★" if is_wall else ""
        self.bar_vol.setFormat(f"{star}{int(pct)}%" if pct >= 15 else "")
        self.lbl_vol.setText(f"{btc:5.0f}B · ${usd_m:.1f}M")



HMM_GUIDE_HTML = """
<div style="font-family: 'Segoe UI', -apple-system, sans-serif; color: #d1d4dc; line-height: 1.5; padding: 4px;">
    <h2 style="color: #00E5FF; margin-top: 0; margin-bottom: 6px;">🔮 HMM (Hidden Markov Model) Intel Rendszer</h2>
    <p style="color: #90a4ae; font-size: 12px; margin-bottom: 10px;">
        A HMM nem a múltbeli árak késleltetett átlaga (mint az RSI vagy MACD), hanem egy <b>nemlineáris valószínűségi állapotgép</b>, 
        amely a piac láthatatlan belső "időjárását" azonosítja a gyertyák hozam- és szórás-eloszlásából.
    </p>

    <h3 style="color: #48bb78; margin-bottom: 4px; font-size: 13px;">1. A 6 HMM Állapot (Posterior γ<sub>t</sub> Eloszlás)</h3>
    <ul style="margin-top: 2px; margin-bottom: 10px; padding-left: 18px; font-size: 12px;">
        <li><b style="color: #e57373;">Bear (Erős Medve):</b> Szisztematikus intézményi eladás, nagy lefelé tartó lendület.</li>
        <li><b style="color: #ffb74d;">Mild Bear (Mérsékelt Esés):</b> Lefelé sodródó piac, visszatesztekkel tarkítva.</li>
        <li><b style="color: #78909C;">Flat Down / Flat Up (Oldalazó / Chop):</b> Egyensúlyi zóna. Tilos trendet kereskedni!</li>
        <li><b style="color: #81c784;">Mild Bull (Mérsékelt Emelkedés):</b> Vételi nyomás, de óvatos lépésekkel.</li>
        <li><b style="color: #48bb78;">Bull (Erős Bika):</b> Intézményi vételi dominancia, tiszta trendkövető környezet.</li>
    </ul>

    <h3 style="color: #00E5FF; margin-bottom: 4px; font-size: 13px;">2. dq/dt Dinamika (Sebesség és Fázis)</h3>
    <p style="margin-top: 2px; margin-bottom: 10px; font-size: 12px;">
        Mutatja a valószínűségi vektor elmozdulásának irányát és sebességét:<br>
        • <b style="color: #48bb78;">⬆B Felépülő (Building):</b> A rezsim most erősödik és terjed ki → <i>Ideális belépési fázis!</i><br>
        • <b style="color: #ffb74d;">⬇D Felbomló (Dissolving):</b> A lendület kimerülőben → <i>Ne lépj be, zárd a profitot!</i><br>
        • <b style="color: #e57373;">⚠T Megtört (Interrupted / Trap):</b> A folyamat hirtelen megtört → <i>Csapda! Azonnali stop!</i>
    </p>

    <h3 style="color: #ffb74d; margin-bottom: 4px; font-size: 13px;">3. Anomália, Meglepetés (S) & Csapda Detektor</h3>
    <p style="margin-top: 2px; margin-bottom: 10px; font-size: 12px;">
        • <b>Meglepetés S = D<sub>KL</sub>(γ<sub>t</sub> ‖ γ<sub>t-1</sub>):</b> A rezsimváltás hirtelensége. Ha S &gt; 1.08, hirtelen sokk érte a piacot.<br>
        • <b>KL Eltérés = D<sub>KL</sub>(γ<sub>t</sub> ‖ π*):</b> Eltérés a hosszú távú stacionárius egyensúlytól.<br>
        • <b>Anomália Dekompozíció:</b><br>
        &nbsp;&nbsp;- <i>LL (Likelihood):</i> Hírhatás, váratlanul nagy gyertya.<br>
        &nbsp;&nbsp;- <i>Trans (Átmenet):</i> Strukturális rezsimugrás történt.<br>
        &nbsp;&nbsp;- <i>Osc (Oszcilláció):</i> Intézményi stop hunting, csapkodó rángatás.<br>
        • <b style="color: #e57373;">🚨 RITKA ÁTMENET (Rare Trans):</b> Ha a jelzés bekapcsol, az algoritmus intézményi likviditássöprést észlelt. <u>Új pozíció tiltott!</u>
    </p>

    <h3 style="color: #00E5FF; margin-bottom: 4px; font-size: 13px;">4. Gyakorlati Kereskedési Példák</h3>
    <div style="background-color: #161b22; border-left: 3px solid #389b5c; padding: 6px 10px; margin-bottom: 8px; font-size: 12px;">
        <b style="color: #48bb78;">Példa 1 — A+ Trend Belépő:</b><br>
        HMM: <b>BULL (85%+)</b> + dq/dt: <b>⬆B Felépülő</b> + Anomália: <b>NORMÁL</b> + Csapda: <b>Mentes</b>.<br>
        <i>Cselekvés:</i> Nyugodtan nyitható agresszív Long scalp a trend irányában.
    </div>
    <div style="background-color: #161b22; border-left: 3px solid #b84040; padding: 6px 10px; margin-bottom: 8px; font-size: 12px;">
        <b style="color: #e57373;">Példa 2 — A Klasszikus Bull-Trap Elkerülése:</b><br>
        Az árfolyam hirtelen kilő felfelé, de a HMM-en kigyullad a <b>🚨 RITKA ÁTMENET</b>, a Meglepetés <b>S &gt; 1.0</b>, és az <b>Osc (Choppy)</b> dominál.<br>
        <i>Cselekvés:</i> <b>TILOS VENNI!</b> Intézményi stop vadászat zajlik a vevők berántására. Várj, amíg a ritka átmenet megszűnik!
    </div>
</div>
"""

TCN_GUIDE_HTML = """
<div style="font-family: 'Segoe UI', -apple-system, sans-serif; color: #d1d4dc; line-height: 1.5; padding: 4px;">
    <h2 style="color: #00E5FF; margin-top: 0; margin-bottom: 6px;">⚡ Multi-Timeframe TRA-TCN Intel Rendszer</h2>
    <p style="color: #90a4ae; font-size: 12px; margin-bottom: 10px;">
        Microsoft Qlib Temporal Routing Adaptor + Dilatált Kauzális TCN hálózatok 5 idősíkon (1m, 2m, 3m, 5m, 15m), 
        valós idejű inferenciával Nvidia Quadro P4000 GPU-n.
    </p>

    <h3 style="color: #48bb78; margin-bottom: 4px; font-size: 13px;">1. A Rideg OOS Matematikai Valóság (Semmi Szépítés)</h3>
    <ul style="margin-top: 2px; margin-bottom: 10px; padding-left: 18px; font-size: 12px;">
        <li><b style="color: #48bb78;">5M Trend:</b> Profit Factor: <b>1.51x</b> 🏆 (Winrate: 42.9%, Nettó hozam: +20.6 ATR). <i>A rendszer aranybányája!</i></li>
        <li><b style="color: #00E5FF;">3M Swing:</b> Profit Factor: <b>1.12x</b> ⭐ (Winrate: 39.3%, Nettó hozam: +21.8 ATR). <i>Stabil kísérő horizont.</i></li>
        <li><b style="color: #90a4ae;">1M & 2M Scalp:</b> Profit Factor: <b>0.94x</b>. Önmagukban veszteségesek a spread és a mikrozaj miatt!</li>
        <li><b style="color: #90a4ae;">15M Macro:</b> Profit Factor: <b>0.91x</b>. Makró horgony, a piac tehetetlenségét méri.</li>
    </ul>

    <h3 style="color: #00E5FF; margin-bottom: 4px; font-size: 13px;">2. Az "Arany Szinergia" Szabály (5M + 3M)</h3>
    <p style="margin-top: 2px; margin-bottom: 10px; font-size: 12px;">
        • <b>A szigorú törvény:</b> Csak akkor van pozitív matematikai várható értékünk, ha az <b>5M és a 3M EGYETÉRT</b> (mindkettő Long vagy mindkettő Short).<br>
        • Az 1M és 2M feladata <u>nem az iránykijelölés</u>, hanem a pontos mikroidőzítés (pullback beszálló a megerősített 5M trendbe).
    </p>

    <h3 style="color: #ffb74d; margin-bottom: 4px; font-size: 13px;">3. Neurális Zajszint (P<sub>neutral</sub>) & TRA Router</h3>
    <p style="margin-top: 2px; margin-bottom: 10px; font-size: 12px;">
        • <b>P<sub>neutral</sub> (Zajszűrő):</b> A 3 osztályos softmax semleges valószínűsége. Ha P<sub>neutral</sub> &gt; 50%, a hálózat aktívan mondja: <i>"A gyertya csak zaj, ne köss!"</i><br>
        • <b>TRA Router (S1 vs S2):</b><br>
        &nbsp;&nbsp;- <i>S1 fej:</i> Erős momentumos, kitörési piaci viselkedésre kapcsol.<br>
        &nbsp;&nbsp;- <i>S2 fej:</i> Visszatesztelős (Mean-Reversion), sávos piaci dinamikára vált.
    </p>

    <h3 style="color: #00E5FF; margin-bottom: 4px; font-size: 13px;">4. Aszimmetrikus Célárak és Időstop (Max Bars)</h3>
    <p style="margin-top: 2px; margin-bottom: 10px; font-size: 12px;">
        • <b>5M Modell:</b> PT = 1.9×ATR | SL = 1.1×ATR → <b>RR = 1.73</b>.<br>
        • <b>3M Modell:</b> PT = 1.5×ATR | SL = 0.9×ATR → <b>RR = 1.67</b>.<br>
        • <b>Időstop Törvény:</b> 5M-en maximum <b>8 bár (40 perc)</b>, 3M-en <b>8 bár (24 perc)</b> a megengedett tartási idő. Ha ennyi idő alatt nem éri el a célt, zárni kell, mert az edge elpárolog!
    </p>

    <h3 style="color: #00E5FF; margin-bottom: 4px; font-size: 13px;">5. Gyakorlati Kereskedési Példák</h3>
    <div style="background-color: #161b22; border-left: 3px solid #389b5c; padding: 6px 10px; margin-bottom: 8px; font-size: 12px;">
        <b style="color: #48bb78;">Példa 1 — A+ Arany Setup:</b><br>
        5M Trend: <b>LONG (PF 1.51x)</b> + 3M Swing: <b>LONG</b> + Konfluencia: <b>≥ 4/5</b> + Zajszint: <b>&lt; 30%</b>.<br>
        <i>Cselekvés:</i> <b>Maximális konfidenciájú belépés!</b> Célár a kiírt dinamikus PT, szigorú SL-lel.
    </div>
    <div style="background-color: #161b22; border-left: 3px solid #b84040; padding: 6px 10px; margin-bottom: 8px; font-size: 12px;">
        <b style="color: #e57373;">Példa 2 — Zajos Fakeout Elkerülése:</b><br>
        1M hirtelen 75%-os Longot mutat, DE az 5M Semleges/CHOP, és a Neurális Zajszint <b>&gt; 55%</b>.<br>
        <i>Cselekvés:</i> <b>TILOS BELÉPNI!</b> Az 1M önmagában veszteséges (PF 0.94x), és magas zajban a kitörés elvérzik. Várj az 5M megerősítésre!
    </div>
</div>
"""

COMMANDER_MTF_GUIDE_HTML = """
<div style="font-family: 'Segoe UI', -apple-system, sans-serif; color: #d1d4dc; line-height: 1.5; padding: 4px;">
    <h2 style="color: #FFD600; margin-top: 0; margin-bottom: 6px;">🎖️ 62d Parancsnok, Mély-L2 TCN & Meta MTF Rendszer</h2>
    <p style="color: #90a4ae; font-size: 12px; margin-bottom: 10px;">
        Ez az oszlop fogja össze a <b>62-dimenziós Fa-LGBM Parancsnok</b> taktikai döntéseit, a <b>30-dimenziós Mély-L2 Pure-TCN</b>
        orderbook-hálót és az 5 idősíkos <b>Meta MTF / SMC</b> gyertyás konfluenciát.
    </p>

    <h3 style="color: #FFD600; margin-bottom: 4px; font-size: 13px;">1. A 62d Fa-LGBM Parancsnok & a 6 Hadtudományi Playbook</h3>
    <ul style="margin-top: 2px; margin-bottom: 10px; padding-left: 18px; font-size: 12px;">
        <li><b style="color: #94a3b8;">AZINCOURT_HOLD:</b> Tüzelési tilalom — kedvezőtlen terep, széles spread, magas zaj vagy ellenséges HMM sokk.</li>
        <li><b style="color: #38bdf8;">CRECY_AMBUSH:</b> Visszahúzódási lesállás — az ár elé kihelyezett, ATR-távolságú LIMIT csapdák.</li>
        <li><b style="color: #f59e0b;">CANNAE_FLANK:</b> Kétoldali szárny-átkarolás / Szárnysegéd pajzs — nyitott pilóta/hídfő védelme ellenoldali csapdákkal.</li>
        <li><b style="color: #48bb78;">BLITZ_SPEARHEAD:</b> Összpontosított Schwerpunkt áttörés — SMC + TRA-TCN + L2 lendület összhangnál ék + tartalék.</li>
        <li><b style="color: #a7f3d0;">PURSUIT_EXPLOIT:</b> Megvert ellenség üldözése — nyerő hullám megtámogatása és szoros trailing/aratás.</li>
        <li><b style="color: #e57373;">DUNKIRK_EVACUATE:</b> Rendezett kiürítés — elakadt vagy HMM-sokkal sújtott vesztes láb vágása.</li>
    </ul>
    <p style="margin-top: 2px; margin-bottom: 10px; font-size: 12px;">
        • <b>Színjelzés (javítva!):</b> a Playbook neve mostantól <b>fix szerepszínű</b> (a fenti lista szerint), az irányt pedig külön jelzi mellette:
        <b style="color:#2ecc71;">▲LONG</b> / <b style="color:#ff6b6b;">▼SHORT</b> / <b style="color:#facc15;">●SEMLEGES</b>.<br>
        • <b>Zárójeles jelzők:</b> konfidencia <b>%</b> | <b>🚀BLITZ</b> (aktív trend-áttörés) vs <b>🧭STD</b> (normál rezsim) |
        <b>🔒Xs</b> hiszterézis-zár (ennyi másodpercig nem hagyja tickről tickre ugrálni a playbookot).
    </p>

    <h3 style="color: #00E5FF; margin-bottom: 4px; font-size: 13px;">2. MCTS Taktikai Karok, DEFCON, SL-Pajzs & exec_status</h3>
    <ul style="margin-top: 2px; margin-bottom: 10px; padding-left: 18px; font-size: 12px;">
        <li><b>MCTS kar (arm):</b> <code>HOLD_FORMATION</code> (0 — tartás), <code>SPEARHEAD_MARKET</code> (1 — éles piaci támadás),
        <code>AMBUSH_LIMIT</code> (2 — lesállás), <code>FLANK_SHIELD</code> (3 — szárnyvédelem), <code>HARVEST_SECURE</code> (4 — profitbiztosítás),
        <code>EVAC_PRUNE</code> (5 — vágás/kiürítés).</li>
        <li><b>DEFCON (1–3):</b> <b>1</b> = normál készültség; <b>2</b> = fokozott védelem és ellencsapda engedélyezve; <b>3</b> = vészhelyzet / védekező kiürítés.</li>
        <li><b>SL-Pajzs:</b> ennyi nyitott lábon van már aktív bróker-oldali <b>BE / profit-záró SL</b> (<code>MODIFY_POS_SL</code>).</li>
        <li><b>Pilóta/Bot:</b> <i>kézi (pilóta) pozíciók száma / bot pozíciók száma</i>.</li>
        <li><b>exec_status (sor vége):</b> a végrehajtó L4 egység aktuális állapota vagy blokk-oka — pl. <i>VÁR: 1. láb BE-SL pajzsra</i>
        (új hullám előtt megvárja az 1. láb nullás/nyerő BE-SL védelmét), <i>STRIKE_WAVE_W2..W5</i>, <i>L5_BAIT</i>.</li>
    </ul>

    <h3 style="color: #48bb78; margin-bottom: 4px; font-size: 13px;">3. 30-dim Mély-L2 Pure-TCN Sávok (Orderbook Neurális Háló)</h3>
    <ul style="margin-top: 2px; margin-bottom: 10px; padding-left: 18px; font-size: 12px;">
        <li><b>1p OB (60s):</b> rövid orderbook mikro-hullám.</li>
        <li><b style="color: #48bb78;">3p OB⭐ (180s):</b> a legerősebb fő L2 irányjelzés (OOS AUC 0.598). Küszöb: <b>E ≥ +0.14</b> → LONG, <b>E ≤ -0.14</b> → SHORT, közötte HOLD.</li>
        <li><b>5p OB⭐ (300s):</b> középtávú orderbook-trend.</li>
        <li><b>Forduló:</b> kimerülés / fordulópont detektor (<b>Alj</b> = LONG forduló vs <b>Tető</b> = SHORT forduló, küszöb <b>±0.25</b>; jobb oldalon az inferencia idő <i>ms</i>-ben).</li>
    </ul>

    <h3 style="color: #00E5FF; margin-bottom: 4px; font-size: 13px;">4. Meta MTF / SMC Gyertyás Blokk & Összhang</h3>
    <p style="margin-top: 2px; margin-bottom: 10px; font-size: 12px;">
        • <b>5 idősík (1m 60m → 15m12h⭐):</b> gyertyás Smart Money Concepts (BOS / FVG / OB) + ER/t-stat erősség; a <b>15m12h⭐</b> a fő intraday horgony.<br>
        • <b>📐 SMC KONFL.:</b> az 5 idősík súlyozott szavazata (<code>L | S | H</code>).<br>
        • <b>🤝 TRA-TCN & META MTF ÖSSZHANG:</b> összeveti a 2. oszlop TRA-TCN motorját a 3. oszlop Meta MTF/SMC irányával
        (<b style="color:#48bb78;">✅ EGYEZÉS</b>, <b style="color:#e57373;">⚠️ KONFLIKTUS</b>, <span style="color:#bdc3c7;">⚪ KIEGÉSZÍTŐ</span>).<br>
        • <b>⚡ META MTF TÖMÖR ELEMZÉS & ZÓNÁK:</b> kulcs SMC likviditási/FVG zónák kivonata.
    </p>

    <h3 style="color: #ffb74d; margin-bottom: 4px; font-size: 13px;">5. ⚔️ Parancsnoki Taktikai Napló & Rajtaütés Kártya</h3>
    <p style="margin-top: 2px; margin-bottom: 10px; font-size: 12px;">
        • <b>Rajtaütés sor:</b> aktuális <i>exec_status</i> | <b>Raid</b> & <b>Blitz</b> irány | <b>Cél</b> (tervezett egységszám) |
        <b>BE-SL</b> (védett lábak) | <b>Trap S/C</b> (irányba mutató / ellenoldali tervezett csapdák száma).<br>
        • <b>Okok & Kockázat sor:</b> a Parancsnok fő indokai | <b>CVaR95</b> (95%-os farokkockázat <i>$</i>-ban — minél kisebb, annál tisztább a terep) |
        <b>Állás</b> (stagnálás <i>mp</i>-ben) | <b>⏳Csapda:Xs</b> (ha aktív L2 fal-elrántás miatti kivárás fut).<br>
        • <b>30d Mély-L2 TCN sor:</b> az 1p/3p/5p <i>Edge</i> értékek és a Forduló státusz (<i>Tető!</i>, <i>Alj!</i>, <i>Normál</i>).
    </p>

    <h3 style="color: #48bb78; margin-bottom: 4px; font-size: 13px;">6. Fejléc <i>Bank</i> vs Parancsnoki Hadikassza (Miért $0.00 a Bank?)</h3>
    <p style="margin-top: 2px; margin-bottom: 10px; font-size: 12px;">
        • A fejléc <b>Bank</b> mezője a régebbi, grid-alapú „Nyereségbank / Bunker” (<code>realized_grid_bank</code>) tartalékot mutatja,
        amiből a régi grid-daráló nettó veszteség nélkül vágott ki beragadt lábakat.<br>
        • <b>BTCUSD Parancsnok módban ez szándékosan $0.00 marad</b>, mert a BTC Parancsnok saját <code>CLOSE_POS</code> és
        bróker-oldali <code>MODIFY_POS_SL</code> (BE-SL / trailing) útvonalon zár — nem tölti a régi grid perselyt.<br>
        • Helyette a Parancsnok a saját <b>Hadikasszájából</b> (<code>balance_war_chest_usd = max(0, balance - session_start_balance)</code>)
        gazdálkodik: beragadt lábat csak akkor áldoz be a profitból, ha a hadikassza <b>≥ $2.50</b> és a vágás legfeljebb a kassza <b>35%</b>-a.
        A valódi session-nyereséget a fejlécben a <b>Sess</b> és a terminál/telemetria <b>balance_pl</b> értéke mutatja.
    </p>

    <h3 style="color: #00E5FF; margin-bottom: 4px; font-size: 13px;">7. Gyakorlati Kereskedési Példák</h3>
    <div style="background-color: #161b22; border-left: 3px solid #389b5c; padding: 6px 10px; margin-bottom: 8px; font-size: 12px;">
        <b style="color: #48bb78;">Példa 1 — A+ Parancsnoki Áttörés (Multi-Hullám):</b><br>
        Playbook: <b>BLITZ_SPEARHEAD (🚀BLITZ)</b> + <b>3p OB⭐ E ≥ +0.14</b> + <b>✅ TRA-TCN & META EGYEZÉS</b> + az 1. lábon már aktív a <b>BE-SL pajzs</b>.<br>
        <i>Cselekvés:</i> A végrehajtó kiengedi a következő éles csapáshullámot (<code>STRIKE_WAVE_W2..W5</code>) és sűríti a nyomásgyakorló pending létrát.
    </div>
    <div style="background-color: #161b22; border-left: 3px solid #f59e0b; padding: 6px 10px; margin-bottom: 8px; font-size: 12px;">
        <b style="color: #f59e0b;">Példa 2 — Miért csak 1-2 lábbal van bent a bot?</b><br>
        Playbook: <b>BLITZ_SPEARHEAD</b>, de az <i>exec_status</i> jelzi: <b>VÁR: 1. láb BE-SL pajzsra</b>, és <b>SL-Pajzs: 0</b>.<br>
        <i>Magyarázat:</i> Az 1. láb még nem fordult át a biztosított BE-SL zónába (vagy enyhe mínuszban van), ezért a védelmi szabály tudatosan blokkolja az rányitást, amíg az első láb nincs bebiztosítva!
    </div>
</div>
"""

META_MTF_GUIDE_HTML = """
<div style="font-family: 'Segoe UI', -apple-system, sans-serif; color: #d1d4dc; line-height: 1.5; padding: 4px;">
    <h2 style="color: #FFD600; margin-top: 0; margin-bottom: 6px;">📐 Meta MTF & SMC Konfluencia Radar</h2>
    <p style="color: #90a4ae; font-size: 12px; margin-bottom: 10px;">
        Gyertya- és Smart Money Concepts (SMC) alapú multi-timeframe megerősítő oszlop az aktuális instrumentumhoz.
    </p>
    <h3 style="color: #00E5FF; margin-bottom: 4px; font-size: 13px;">1. Az 5 Idősík & SMC Konfluencia</h3>
    <ul style="margin-top: 2px; margin-bottom: 10px; padding-left: 18px; font-size: 12px;">
        <li><b>1m 60m → 15m12h⭐:</b> gyertyás SMC struktúra (BOS, FVG, Order Block) + hatékonysági ráta (ER/t-stat); a <b>15m12h⭐</b> adja a fő intraday irányt.</li>
        <li><b>📐 SMC KONFL.:</b> az 5 idősík súlyozott szavazata (<code>L | S | H</code>) és százalékos erőssége.</li>
    </ul>
    <h3 style="color: #48bb78; margin-bottom: 4px; font-size: 13px;">2. Összhang & Taktikai Összefoglaló</h3>
    <p style="margin-top: 2px; margin-bottom: 10px; font-size: 12px;">
        • <b>🤝 TRA-TCN & META MTF ÖSSZHANG:</b> összeveti a 2. oszlop TRA-TCN irányát a Meta MTF irányával
        (<b style="color:#48bb78;">✅ EGYEZÉS</b> = legerősebb belépési konfluencia, <b style="color:#e57373;">⚠️ KONFLIKTUS</b> = kivárás).<br>
        • <b>⚡ META MTF TÖMÖR ELEMZÉS & ZÓNÁK:</b> közeli támasz/ellenállás zónák ATR-távolsággal.
    </p>
</div>
"""

ORDERBOOK_L2_GUIDE_HTML = """
<div style="font-family: 'Segoe UI', -apple-system, sans-serif; color: #d1d4dc; line-height: 1.5; padding: 4px;">
    <h2 style="color: #38bdf8; margin-top: 0; margin-bottom: 6px;">📚 Élő Intézményi Orderbook (Mély-L2 DOM)</h2>
    <p style="color: #90a4ae; font-size: 12px; margin-bottom: 10px;">
        A <b>3 nagy kriptotőzsde (Binance + Bybit + OKX)</b> összevont mély ajánlati könyvét (L2 DOM) fordítja le
        ember számára azonnal olvasható likviditási térképre és csapda-detektorra.
    </p>

    <h3 style="color: #38bdf8; margin-bottom: 4px; font-size: 13px;">1. Tőzsdei Fejléc & Lead-Lag Bázis</h3>
    <ul style="margin-top: 2px; margin-bottom: 10px; padding-left: 18px; font-size: 12px;">
        <li><b>X tőzsde | Y szint:</b> hány aktív élő tőzsde és hány összesített árszint érkezik valós időben.</li>
        <li><b>Fut vs IC:</b> a kriptotőzsdék összevont futures középára (<i>Fut</i>) szemben az IC Markets CFD középárával (<i>IC</i>).</li>
        <li><b>Bázis (Fut − IC):</b> a futures és a bróker közötti prémium/diszkont. Hirtelen megnyúló <b>dev</b> eltérés gyakran jelzi, merre fogja utánahúzni a CFD árat a bróker.</li>
    </ul>

    <h3 style="color: #f9a8d4; margin-bottom: 4px; font-size: 13px;">2. 🧭 Piaci Nyomás & Csapda Radar (Prioritási Badge)</h3>
    <ul style="margin-top: 2px; margin-bottom: 10px; padding-left: 18px; font-size: 12px;">
        <li><b style="color: #f9a8d4;">⏳ FÉLREVEZETÉS (Xs):</b> egy <b>≥ $15M</b>-os bálnafalt hirtelen legalább <b>45%</b>-kal visszarántottak → <b>15 mp kivárás</b> (kamu likviditás / csapda!).</li>
        <li><b style="color: #fde047;">🎭 VILLOGÓ FAL (N×/5p):</b> az elmúlt 5 percben legalább <b>2×</b> rángatták ki-be a nagy falakat (algoritmikus manipuláció).</li>
        <li><b style="color: #fca5a5;">🚨 SPOOF VETO!:</b> <code>|Spoof| ≥ 0.35</code> — erős kamu ajánlati fal gyanú, ne állj az útjába!</li>
        <li><b style="color: #fde047;">⚠️ SEKÉLY-VS-MÉLY:</b> az ár közvetlen közelében (<code>$0–25</code>) más az erőviszony, mint mélyebben (<code>$150–500</code>), vagy erős abszorpció (<code>≥ 0.35</code>) fut — tipikus csali.</li>
        <li><b style="color: #86efac;">✅ DOM TISZTA:</b> nincs aktív spoof/villogás/csapda jel. Alatta egy mondatos magyar ítélet olvasható.</li>
    </ul>

    <h3 style="color: #48bb78; margin-bottom: 4px; font-size: 13px;">3. 10-Soros Vizuális Orderbook Létra & Top Bálnafalak</h3>
    <p style="margin-top: 2px; margin-bottom: 10px; font-size: 12px;">
        • <b style="color: #fca5a5;">Felső 5 sor (ASK — Ellenállás):</b> <code>+$300..600</code>-tól lefelé a <code>+$0..25</code> sávig.<br>
        • <b style="color: #38bdf8;">Kék középár sáv:</b> <code>IC ár | Spread ($) | B/A: X/Y B</code> (a teljes ±<b>$500</b>-as mélységben álló vevői vs eladói BTC volumen).<br>
        • <b style="color: #86efac;">Alsó 5 sor (BID — Támasz):</b> <code>-$0..25</code>-től lefelé a <code>-$300..600</code> sávig.<br>
        • A csíkok a legerősebb sávhoz (<i>100%</i>) viszonyított volument mutatják; <b>≥ 75%</b> esetén kiemelt <b>bálnafalként (★)</b> világít.<br>
        • <b>Top 3 Vevői / Eladói Fal:</b> konkrét árszint, dollártávolság (<code>-$/+$</code>), dollárméret (<code>$M</code>) és <code>BTC</code> volumen — ne nyiss közvetlenül egy hatalmas ellenfal elé!
    </p>

    <h3 style="color: #00E5FF; margin-bottom: 4px; font-size: 13px;">4. Intézményi Áramlás & Mélységi Metrikák</h3>
    <ul style="margin-top: 2px; margin-bottom: 10px; padding-left: 18px; font-size: 12px;">
        <li><b>CVD 5/15/60s:</b> agresszív piaci (MARKET) vételek mínusz eladások BTC-ben az utolsó 5 / 15 / 60 mp-ben. Pozitív = ténylegesen veszik az askot; negatív = ütik a bidet.</li>
        <li><b>Liq30s S/L:</b> az utolsó 30 mp-ben likvidált Short / Long pozíciók (<code>$k</code>). Nagy <b>S</b> = short-squeeze felfelé; nagy <b>L</b> = long-kaszálás lefelé.</li>
        <li><b>OBI(0-25 / 150-500):</b> Order Book Imbalance (<code>-1.0</code> tiszta eladó → <code>+1.0</code> tiszta vevő). Ha <code>0-25</code> pozitív, de <code>150-500</code> erősen negatív → alul csak csali van, fent valódi eladás!</li>
        <li><b>BTC500:</b> nettó egyensúly a teljes ±$500-as mélységben: <code>(Bid − Ask) / (Bid + Ask)</code>.</li>
        <li><b>Spoof & Abs (Abszorpció):</b> pozitív <i>Abs</i> = a vevők alul „felszívják” az eladásokat ár-esés nélkül; negatív <i>Abs</i> = az eladók fent elnyelik a vételeket.</li>
    </ul>

    <h3 style="color: #FFD600; margin-bottom: 4px; font-size: 13px;">5. 🔬 Elemző Kártya & Gyors 3 Másodperces Élő Rutin</h3>
    <p style="margin-top: 2px; margin-bottom: 8px; font-size: 12px;">
        1. <b>Csapda-badge fent:</b> ha rózsaszín vagy piros (<i>FÉLREVEZETÉS / SPOOF VETO</i>), várj, ne kergetd a gyertyát.<br>
        2. <b>Összhang a 3. oszloppal:</b> ha <b>✅ DOM TISZTA</b>, a <b>3p OB⭐</b> erős (<code>|E| ≥ 0.14</code>) és a <b>Parancsnok Playbook</b> iránya egyezik → legnagyobb matematikai él.<br>
        3. <b>Bálnafalak ellenőrzése:</b> ha $20–30-ra az ár előtt hatalmas fal áll, várj, amíg átrágják vagy elrántják.
    </p>
    <div style="background-color: #161b22; border-left: 3px solid #389b5c; padding: 6px 10px; margin-bottom: 8px; font-size: 12px;">
        <b style="color: #48bb78;">Példa 1 — Valódi Vevői Erőfölény + Abszorpció:</b><br>
        Badge: <b>✅ DOM TISZTA</b> + <b>BTC500 ≥ +0.12</b> + <b>Abs ≥ +0.15</b> + <b>CVD15/60 pozitív</b> + alul erős BID falak.<br>
        <i>Cselekvés:</i> A piaci eladásokat alul felszívják — a LONG rajtaütés intézményi oldalon támogatott.
    </div>
    <div style="background-color: #161b22; border-left: 3px solid #b84040; padding: 6px 10px; margin-bottom: 8px; font-size: 12px;">
        <b style="color: #e57373;">Példa 2 — Sekély Csali / Kamu Fal Csapda:</b><br>
        Badge: <b>⏳ FÉLREVEZETÉS</b> vagy <b>⚠️ SEKÉLY-VS-MÉLY</b> (<code>OBI 0-25 = +0.45</code>, miközben <code>OBI 150-500 = -0.35</code>).<br>
        <i>Cselekvés:</i> <b>KIVÁRÁS!</b> A közvetlen vételi fal valószínűleg csak csali a mélyebb eladói nyomás elfedésére.
    </div>
</div>
"""


class HMMPosteriorBar(QWidget):
    """6 állapotú HMM posterior (gamma_t) vízszintes szegmentált eloszlási sáv."""
    STATE_NAMES = ['Bear', 'M-Bear', 'Flat-D', 'Flat-U', 'M-Bull', 'Bull']
    STATE_COLORS = ['#b84040', '#c27142', '#607274', '#748587', '#4a8b64', '#389b5c']

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(18)
        self.setMinimumWidth(130)
        self._gamma = [1/6] * 6
        self._curr_rank = 0
        self._state_order = [5, 0, 3, 2, 4, 1]

    def set_data(self, gamma: list, curr_state: int = 0, state_order: list = None):
        if state_order and len(state_order) == 6:
            self._state_order = list(state_order)
        if gamma and len(gamma) == 6:
            # Rendezzük a posterior valószínűségeket a state_order (Bear -> Bull) szerint
            self._gamma = [float(gamma[st]) for st in self._state_order]
        if curr_state is not None and curr_state in self._state_order:
            self._curr_rank = self._state_order.index(int(curr_state))
        else:
            self._curr_rank = int(curr_state) if curr_state is not None and 0 <= curr_state < 6 else 0
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w = self.width()
        h = self.height()

        painter.setBrush(QBrush(QColor('#101214')))
        painter.setPen(QPen(QColor('#31363b'), 1))
        painter.drawRoundedRect(0, 0, w, h, 3, 3)

        total_g = sum(self._gamma)
        if total_g <= 0:
            total_g = 1.0

        font = QFont("DejaVu Sans", 8, QFont.Bold)
        painter.setFont(font)

        x = 1.0
        avail_w = w - 2.0
        for i in range(6):
            frac = self._gamma[i] / total_g
            seg_w = frac * avail_w
            if seg_w >= 1.0:
                rect = QRectF(x, 1, seg_w, h - 2)
                color = QColor(self.STATE_COLORS[i])
                if i != self._curr_rank:
                    color.setAlpha(170)
                else:
                    color.setAlpha(255)
                painter.setBrush(QBrush(color))
                painter.setPen(Qt.NoPen)
                painter.drawRect(rect)

                pct = int(round(frac * 100))
                text_col = QColor('#ffffff') if i in [0, 1, 4, 5] else QColor('#101214')
                painter.setPen(QPen(text_col))
                if seg_w > 46:
                    painter.drawText(rect, Qt.AlignCenter, f"{self.STATE_NAMES[i]} {pct}%")
                elif seg_w > 18 and pct > 0:
                    painter.drawText(rect, Qt.AlignCenter, f"{pct}%")

                x += seg_w
        painter.end()


class AdvisorMainWindow(QMainWindow):
    """A Scalper Advisor Kétoszlopos + Alsó Szinergia Vezérlőpultja."""

    def __init__(self, symbol: str = "XAUUSD"):
        super().__init__()
        self.symbol = normalize_symbol(symbol)
        try:
            import torch as _torch_init
            if not _torch_init.cuda.is_available():
                _torch_init.set_num_threads(2)
        except Exception:
            pass
        self._has_cuda = False
        try:
            import torch as _torch_c
            self._has_cuda = bool(_torch_c.cuda.is_available())
        except Exception:
            self._has_cuda = False
        self.profile = get_instrument_profile(self.symbol)
        self._decimals = 5 if any(k in self.symbol for k in ['EUR', 'GBP']) else (3 if 'JPY' in self.symbol else 2)
        self.setWindowTitle(self.profile["advisor_title"])
        self.resize(1580, 850)
        self.setMinimumSize(1080, 640)
        self.setGeometry(10, 10, 1580, 850)
        self.setStyleSheet(BREEZE_DARK_QSS)

        self.cfg = AdvisorConfig(symbol=self.symbol)
        self.advisor = ScalperAdvisor(self.cfg)

        self.bars_buffer = collections.deque(maxlen=10500)
        self._last_raw_data = {}
        self._last_eval_time = 0.0
        self._current_scale = 0.0
        self._cached_eval_res = None
        self._last_tcn_conf_dir = "HOLD"
        self._last_nn_ob_edge180 = 0.0
        self._init_history_buffer()

        self.eval_worker = AdvisorEvalWorker(self.advisor)
        self.eval_worker.eval_ready_signal.connect(self._on_eval_ready)
        self.eval_worker.start()

        self._init_ui()
        self._start_feed()
        if self.profile.get("has_deep_l2_commander"):
            self._btc_radar_timer = QTimer(self)
            self._btc_radar_timer.timeout.connect(self._refresh_btc_deep_l2_radar)
            self._btc_radar_timer.start(1000)
            self._refresh_btc_deep_l2_radar()

    def resizeEvent(self, event):
        """Egérrel történő ablakméretezéskor dinamikusan skálázza a szövegeket és bárelemeket."""
        super().resizeEvent(event)
        w = self.width()
        h = self.height()
        # Referencia bázisméret: 1440 x 850
        scale = max(0.80, min(min(w / 1440.0, h / 850.0), 1.45))
        # Küszöbölés: csak érdemi méretváltozásnál számoljuk újra a CSS stílusokat, hogy a resize sima maradjon
        if abs(scale - getattr(self, '_current_scale', 1.0)) >= 0.03:
            self._current_scale = scale
            self._apply_dynamic_scale(scale)

    def _apply_dynamic_scale(self, scale: float):
        """Alkalmazza az arányos szöveg- és komponensméreteket."""
        f_base = max(10, min(12, int(round(11 * scale))))
        f_price = max(18, min(24, int(round(21 * scale))))
        f_hdr = max(10, min(13, int(round(12 * scale))))
        f_lbl = max(10, min(11, int(round(11 * scale))))

        self.lbl_price.setStyleSheet(f"font-size: {f_price}px; font-weight: bold; color: #3daee9;")
        self.lbl_status_text.setStyleSheet(f"color: #bdc3c7; font-size: {f_base}px; font-weight: bold;")
        self.lbl_spread.setStyleSheet(f"font-size: {f_base}px; color: #bdc3c7;")
        self.lbl_bar_status.setStyleSheet(f"background-color: #26292c; color: #3daee9; padding: 2px 6px; border-radius: 4px; font-size: {f_lbl}px; font-weight: bold;")

        self.lbl_acc_balance.setStyleSheet(f"font-size: {f_base}px;")
        self.lbl_acc_equity.setStyleSheet(f"color: #3daee9; font-size: {f_base}px;")
        self.lbl_acc_margin.setStyleSheet(f"font-size: {f_base}px;")
        self.lbl_acc_exposure.setStyleSheet(f"color: #f67400; font-weight: bold; font-size: {f_base}px;")
        if hasattr(self, 'lbl_acc_result'):
            self.lbl_acc_result.setStyleSheet(
                f"background-color: #131820; color: #e2e8f0; border: 1px solid #2b4c6f; "
                f"border-radius: 4px; padding: 1px 8px; font-size: {f_base}px;"
            )

        self.lbl_hmm_header.setStyleSheet(f"color: #00E5FF; font-size: {max(10, f_hdr - 1)}px; letter-spacing: 0.2px;")
        self.lbl_tcn_header.setStyleSheet(f"color: #00E5FF; font-size: {f_hdr}px; letter-spacing: 0.3px;")
        if hasattr(self, 'lbl_cp_header'):
            self.lbl_cp_header.setStyleSheet(f"color: #FFD600; font-size: {f_hdr}px; letter-spacing: 0.3px;")
        if hasattr(self, 'lbl_ob_header'):
            self.lbl_ob_header.setStyleSheet(f"color: #38bdf8; font-size: {f_hdr}px; letter-spacing: 0.3px;")
        self.lbl_b_title.setStyleSheet(f"color: #00E5FF; font-size: {f_hdr}px; font-weight: bold;")

        # Vízszintes bárok dinamikus skálázása
        all_bars = [
            self.row_hmm_conf, self.row_hmm_5m, self.row_hmm_10m, self.row_hmm_15m,
            self.row_tcn_1, self.row_tcn_2, self.row_tcn_3, self.row_tcn_4, self.row_tcn_5
        ]
        if hasattr(self, 'row_ob_60s'):
            all_bars.extend([self.row_ob_60s, self.row_ob_180s, self.row_ob_300s, self.row_ob_rev])
        if hasattr(self, 'row_cp_1'):
            all_bars.extend([self.row_cp_1, self.row_cp_2, self.row_cp_3, self.row_cp_4, self.row_cp_5])
        for b in all_bars:
            b.set_scale(scale)

        bar_sub_h = max(16, min(20, int(round(18 * scale))))
        if hasattr(self, 'card_hmm_anom'):
            self.card_hmm_anom.setMinimumHeight(max(100, min(118, int(round(108 * scale)))))
        if hasattr(self, 'bar_hmm_surprise'):
            self.bar_hmm_surprise.setFixedHeight(bar_sub_h)
            self.bar_hmm_kl.setFixedHeight(bar_sub_h)
            self.bar_hmm_entropy.setFixedHeight(bar_sub_h)
        if hasattr(self, 'bar_anom_ll'):
            self.bar_anom_ll.setFixedHeight(bar_sub_h)
            self.bar_anom_trans.setFixedHeight(bar_sub_h)
            self.bar_anom_osc.setFixedHeight(bar_sub_h)
        if hasattr(self, 'bar_posterior'):
            self.bar_posterior.setFixedHeight(max(16, min(20, int(round(18 * scale)))))
        if hasattr(self, 'bar_tcn_router'):
            self.bar_tcn_router.setFixedHeight(bar_sub_h)
            self.bar_tcn_noise.setFixedHeight(bar_sub_h)
        if hasattr(self, 'frame_veto'):
            self.frame_veto.setFixedHeight(max(24, min(28, int(round(26 * scale)))))
            self.lbl_veto_text.setStyleSheet(f"font-weight: bold; font-size: {f_lbl}px; background: transparent;")

        self.bar_confluence.setFixedHeight(max(16, min(20, int(round(18 * scale)))))
        if hasattr(self, 'bar_cp_confluence'):
            self.bar_cp_confluence.setFixedHeight(max(16, min(20, int(round(18 * scale)))))
        self.txt_synergy_opinion.setStyleSheet(f"font-size: {f_base}px; line-height: 1.25;")

    def _init_history_buffer(self):
        csv_path = Path(os.environ.get(
            "HISTORY_INIT_PATH",
            "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/history_init.csv"
        ))
        if not csv_path.exists():
            return
        try:
            df = pd.read_csv(csv_path)
            col_map = {c: c.lower() for c in df.columns}
            df.rename(columns=col_map, inplace=True)
            last600 = df.tail(10080).copy()
            for _, row in last600.iterrows():
                try:
                    dt = datetime.fromtimestamp(int(row['time']), tz=timezone.utc) - timedelta(hours=1)
                    ts_str = dt.strftime('%Y-%m-%d %H:%M:%S')
                except Exception:
                    ts_str = str(row.get('time', ''))
                self.bars_buffer.append({
                    'Timestamp': ts_str,
                    'open': float(row['open']),
                    'high': float(row['high']),
                    'low': float(row['low']),
                    'close': float(row['close']),
                    'TickVolume': int(row.get('tickvolume', row.get('volume', 10)))
                })
            if len(self.bars_buffer) > 0:
                last_c = self.bars_buffer[-1]['close']
                if 0.0 < last_c < 20.0:
                    self._decimals = 5
            print(f"[Advisor] ✅ {len(self.bars_buffer)} db valós M1 előzménygyertya betöltve MT5-ből (dec={self._decimals}).")
        except Exception as e:
            print(f"[Advisor] ⚠️ Hiba a history_init betöltésekor: {e}")

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(3, 2, 3, 2)
        root_layout.setSpacing(2)

        # ======================================================================
        # 1. FEJLÉC ÉS SZÁMLA SÁV (Kompakt és Valós adatok)
        # ======================================================================
        top_frame = QFrame()
        top_frame.setProperty("class", "card-inner")
        top_layout = QVBoxLayout(top_frame)
        top_layout.setContentsMargins(5, 2, 5, 2)
        top_layout.setSpacing(2)

        # 1. sor: Piac státusz, ár, spread, gyertya
        row1 = QHBoxLayout()
        self.lbl_status_dot = QLabel("●")
        self.lbl_status_dot.setStyleSheet("color: #da4453; font-size: 13px;")
        self.lbl_status_text = QLabel("Csatlakozás...")
        self.lbl_status_text.setStyleSheet("color: #bdc3c7; font-size: 11px; font-weight: bold;")

        self.lbl_bar_status = QLabel("📊 M1: FORMÁLÓDÓ")
        self.lbl_bar_status.setStyleSheet("background-color: #26292c; color: #3daee9; padding: 2px 6px; border-radius: 4px; font-size: 11px; font-weight: bold;")

        self.lbl_price = QLabel("---.--")
        self.lbl_price.setStyleSheet("font-size: 21px; font-weight: bold; color: #3daee9;")
        self.lbl_price.setMinimumWidth(110)
        self.lbl_price.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        self.lbl_spread = QLabel("Bid: --- | Ask: --- | Spr: ---")
        self.lbl_spread.setStyleSheet("font-size: 11px; color: #bdc3c7;")
        self.lbl_spread.setMinimumWidth(195)

        row1.addWidget(self.lbl_status_dot)
        row1.addWidget(self.lbl_status_text)
        row1.addSpacing(8)
        row1.addWidget(self.lbl_bar_status)
        row1.addStretch()
        row1.addWidget(self.lbl_price)
        row1.addSpacing(12)
        row1.addWidget(self.lbl_spread)
        top_layout.addLayout(row1)

        # 2. sor: Valós MT5 számlaegyenleg & Vétó sáv
        row2 = QHBoxLayout()
        self.lbl_acc_balance = QLabel("Egyenleg: <b>$0.00</b>")
        self.lbl_acc_balance.setStyleSheet("font-size: 11px;")
        self.lbl_acc_balance.setMinimumWidth(115)

        self.lbl_acc_equity = QLabel("Tőke: <b>$0.00</b>")
        self.lbl_acc_equity.setStyleSheet("color: #3daee9; font-size: 11px;")
        self.lbl_acc_equity.setMinimumWidth(115)

        self.lbl_acc_margin = QLabel("Fedezet: <b>$0 (---%)</b>")
        self.lbl_acc_margin.setStyleSheet("font-size: 11px;")
        self.lbl_acc_margin.setMinimumWidth(140)

        self.lbl_acc_exposure = QLabel("Kitettség: <b>0.00 lot</b> (0 db)")
        self.lbl_acc_exposure.setStyleSheet("color: #f67400; font-weight: bold; font-size: 11px;")
        self.lbl_acc_exposure.setMinimumWidth(150)

        self.lbl_acc_result = QLabel("Lebegő: <b>$0.00</b> | Sess: <b>$0.00</b> | Bank: <b>$0.00</b> | 0W/0L")
        self.lbl_acc_result.setTextFormat(Qt.RichText)
        self.lbl_acc_result.setStyleSheet(
            "background-color: #131820; color: #e2e8f0; border: 1px solid #2b4c6f; "
            "border-radius: 4px; padding: 1px 8px; font-size: 11px;"
        )

        self.frame_veto = QFrame()
        self.frame_veto.setObjectName("frame_veto")
        self.frame_veto.setFixedHeight(26)
        self.frame_veto.setMinimumWidth(210)
        self.frame_veto.setStyleSheet(
            "#frame_veto { background-color: #122818; border: 1.5px solid #00E676; border-radius: 4px; }"
        )
        v_box = QHBoxLayout(self.frame_veto)
        v_box.setContentsMargins(8, 0, 8, 0)
        self.lbl_veto_text = QLabel("🟢 VÉTÓ: PIAC KERESKEDHETŐ")
        self.lbl_veto_text.setAlignment(Qt.AlignCenter)
        self.lbl_veto_text.setStyleSheet("font-weight: bold; font-size: 11px; color: #00E676; background: transparent;")
        v_box.addWidget(self.lbl_veto_text)

        row2.addWidget(self.lbl_acc_balance)
        row2.addSpacing(12)
        row2.addWidget(self.lbl_acc_equity)
        row2.addSpacing(12)
        row2.addWidget(self.lbl_acc_margin)
        row2.addSpacing(12)
        row2.addWidget(self.lbl_acc_exposure)
        row2.addSpacing(12)
        row2.addWidget(self.lbl_acc_result)
        row2.addStretch()
        row2.addWidget(self.frame_veto)
        top_layout.addLayout(row2)

        # 3. sor: Parancsnok Szemüveg HUD (fix magasságú, nem ugrál)
        self.lbl_top_cmd_hud = QLabel("🎖️ <b>PARANCSNOK:</b> Várakozás élő adatra...")
        self.lbl_top_cmd_hud.setTextFormat(Qt.RichText)
        self.lbl_top_cmd_hud.setWordWrap(True)
        self.lbl_top_cmd_hud.setMinimumWidth(0)
        self.lbl_top_cmd_hud.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.lbl_top_cmd_hud.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.lbl_top_cmd_hud.setFixedHeight(78)
        self.lbl_top_cmd_hud.setStyleSheet(
            "color: #cbd5e1; font-size: 10.5px; padding: 3px 8px; "
            "background-color: #0d1117; border: 1px solid #1e3a5f; border-radius: 4px;"
        )
        if not self.profile.get("has_deep_l2_commander"):
            self.lbl_top_cmd_hud.hide()
        top_layout.addWidget(self.lbl_top_cmd_hud)

        root_layout.addWidget(top_frame)

        # ======================================================================
        # 2. KÉT OSZLOPOS ELRENDEZÉS (Bal: HMM Tabs, Jobb: TRA-TCN Tabs)
        # ======================================================================
        columns_layout = QHBoxLayout()
        columns_layout.setSpacing(3)

        # ----------------------------------------------------------------------
        # 1. OSZLOP: HMM MAKRO REZSIM & STATISZTIKAI OKOSSÁGOK
        # ----------------------------------------------------------------------
        self.tabs_hmm = QTabWidget()
        self.tabs_hmm.setMinimumWidth(0)

        tab_hmm_live = QWidget()
        layout_hmm = QVBoxLayout(tab_hmm_live)
        layout_hmm.setContentsMargins(3, 3, 3, 3)
        layout_hmm.setSpacing(4)

        self.lbl_hmm_header = QLabel(self.profile["col1_header"])
        self.lbl_hmm_header.setWordWrap(True)
        self.lbl_hmm_header.setStyleSheet("color: #00E5FF; font-size: 11px; letter-spacing: 0.2px;")
        layout_hmm.addWidget(self.lbl_hmm_header)

        # HMM Status Kártya (Állapot & Dinamika + Makro vs Mikro Kontraszt)
        card_hmm_stat = QFrame()
        card_hmm_stat.setProperty("class", "card-inner")
        c_h_layout = QVBoxLayout(card_hmm_stat)
        c_h_layout.setContentsMargins(4, 2, 4, 2)
        c_h_layout.setSpacing(2)

        h_stat1 = QHBoxLayout()
        h_stat1.setSpacing(4)
        self.lbl_hmm_state = QLabel("HMM: <b>INDÍTÁS...</b>")
        self.lbl_hmm_state.setStyleSheet("background-color: #31363b; color: #3daee9; padding: 1px 5px; border-radius: 3px; font-weight: bold; font-size: 10px;")
        self.lbl_hmm_dq = QLabel("dq/dt: <b>0.00</b>")
        self.lbl_hmm_dq.setStyleSheet("color: #3daee9; font-size: 10px;")
        self.lbl_hmm_alt = QLabel("Alt: --- 0%")
        self.lbl_hmm_alt.setStyleSheet("color: #a0a6ac; font-size: 10px;")
        h_stat1.addWidget(self.lbl_hmm_state)
        h_stat1.addWidget(self.lbl_hmm_dq)
        h_stat1.addWidget(self.lbl_hmm_alt)
        h_stat1.addStretch()
        c_h_layout.addLayout(h_stat1)

        self.lbl_hmm_micro_contrast = QLabel("🧭 Makro vs Mikro: Várakozás...")
        self.lbl_hmm_micro_contrast.setWordWrap(True)
        self.lbl_hmm_micro_contrast.setStyleSheet(
            "color: #94a3b8; font-size: 10px; font-weight: bold; background-color: #161b22; "
            "border: 1px solid #2d333b; border-radius: 3px; padding: 1px 4px;"
        )
        c_h_layout.addWidget(self.lbl_hmm_micro_contrast)
        layout_hmm.addWidget(card_hmm_stat)

        # 🚨 ANOMÁLIA, MEGLEPETÉS & PROCESS DINAMIKA SÁVOK (Kompakt elrendezés)
        self.card_hmm_anom = QFrame()
        self.card_hmm_anom.setProperty("class", "card-inner")
        self.card_hmm_anom.setMinimumHeight(105)
        anom_layout = QVBoxLayout(self.card_hmm_anom)
        anom_layout.setContentsMargins(4, 2, 4, 2)
        anom_layout.setSpacing(2)

        row_badges = QHBoxLayout()
        row_badges.setSpacing(4)
        self.lbl_anom_badge = QLabel("🟢 NORMÁL (0.00)")
        self.lbl_anom_badge.setWordWrap(True)
        self.lbl_anom_badge.setStyleSheet("background-color: #142319; color: #86efac; border: 1px solid #2d5e3c; padding: 1px 4px; border-radius: 3px; font-weight: bold; font-size: 9px;")
        self.lbl_trap_badge = QLabel("🛡️ RENDEZETT")
        self.lbl_trap_badge.setWordWrap(True)
        self.lbl_trap_badge.setStyleSheet("background-color: #162438; color: #80deea; padding: 1px 4px; border-radius: 3px; font-weight: bold; font-size: 9px;")
        row_badges.addWidget(self.lbl_anom_badge, stretch=1)
        row_badges.addWidget(self.lbl_trap_badge, stretch=1)
        anom_layout.addLayout(row_badges)

        # 6 Fő HMM Vízszintes Sáv (2 oszlopos kompakt rács)
        grid_bars = QGridLayout()
        grid_bars.setHorizontalSpacing(4)
        grid_bars.setVerticalSpacing(3)
        grid_bars.setRowMinimumHeight(0, 18)
        grid_bars.setRowMinimumHeight(1, 18)
        grid_bars.setRowMinimumHeight(2, 18)

        # 1. Meglepetés S
        self.bar_hmm_surprise = QProgressBar()
        self.bar_hmm_surprise.setFixedHeight(18)
        self.bar_hmm_surprise.setRange(0, 100)
        self.bar_hmm_surprise.setTextVisible(True)
        self.bar_hmm_surprise.setFormat("S: 0.00")
        self.bar_hmm_surprise.setStyleSheet("QProgressBar { background-color: #16241a; border: 1px solid #2d7a46; border-radius: 3px; text-align: center; color: #ffffff; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #389b5c; }")
        self.bar_hmm_surprise.setToolTip("Meglepetés Index S = D_KL(γ_t || γ_t-1): rezsimváltás hirtelensége")
        grid_bars.addWidget(self.bar_hmm_surprise, 0, 0)

        # 2. KL Divergencia
        self.bar_hmm_kl = QProgressBar()
        self.bar_hmm_kl.setFixedHeight(18)
        self.bar_hmm_kl.setRange(0, 100)
        self.bar_hmm_kl.setTextVisible(True)
        self.bar_hmm_kl.setFormat("KL: 0.00")
        self.bar_hmm_kl.setStyleSheet("QProgressBar { background-color: #12242c; border: 1px solid #208098; border-radius: 3px; text-align: center; color: #ffffff; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #2b8296; }")
        self.bar_hmm_kl.setToolTip("KL Divergencia = D_KL(γ_t || π*): rezsim eltérés a stacionárius egyensúlytól")
        grid_bars.addWidget(self.bar_hmm_kl, 0, 1)

        # 3. Normalizált Entrópia H
        self.bar_hmm_entropy = QProgressBar()
        self.bar_hmm_entropy.setFixedHeight(18)
        self.bar_hmm_entropy.setRange(0, 100)
        self.bar_hmm_entropy.setTextVisible(True)
        self.bar_hmm_entropy.setFormat("H: 0%")
        self.bar_hmm_entropy.setStyleSheet("QProgressBar { background-color: #16241a; border: 1px solid #2d7a46; border-radius: 3px; text-align: center; color: #ffffff; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #389b5c; }")
        self.bar_hmm_entropy.setToolTip("Normalizált Entrópia H in [0, 1]: bizonytalanság (magas = zavaros zajpiac)")
        grid_bars.addWidget(self.bar_hmm_entropy, 1, 0)

        # 4. LL Minta Illeszkedés
        self.bar_anom_ll = QProgressBar()
        self.bar_anom_ll.setFixedHeight(18)
        self.bar_anom_ll.setRange(0, 100)
        self.bar_anom_ll.setTextVisible(True)
        self.bar_anom_ll.setFormat("LL: 0%")
        self.bar_anom_ll.setStyleSheet("QProgressBar { background-color: #16241a; border: 1px solid #2d7a46; border-radius: 3px; text-align: center; color: #ffffff; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #389b5c; }")
        self.bar_anom_ll.setToolTip("Log-Likelihood minta illeszkedés & szokatlan gyertya")
        grid_bars.addWidget(self.bar_anom_ll, 1, 1)

        # 5. Transition Perzisztencia (A_ii)
        self.bar_anom_trans = QProgressBar()
        self.bar_anom_trans.setFixedHeight(18)
        self.bar_anom_trans.setRange(0, 100)
        self.bar_anom_trans.setTextVisible(True)
        self.bar_anom_trans.setFormat("A_ii: 0%")
        self.bar_anom_trans.setStyleSheet("QProgressBar { background-color: #12242c; border: 1px solid #208098; border-radius: 3px; text-align: center; color: #ffffff; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #2b8296; }")
        self.bar_anom_trans.setToolTip("Transition perzisztencia A_ii: rezsim stabilitás")
        grid_bars.addWidget(self.bar_anom_trans, 2, 0)

        # 6. Process Simaság (1 - Osc)
        self.bar_anom_osc = QProgressBar()
        self.bar_anom_osc.setFixedHeight(18)
        self.bar_anom_osc.setRange(0, 100)
        self.bar_anom_osc.setTextVisible(True)
        self.bar_anom_osc.setFormat("Sim: 100%")
        self.bar_anom_osc.setStyleSheet("QProgressBar { background-color: #241830; border: 1px solid #7c4bb5; border-radius: 3px; text-align: center; color: #ffffff; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #9c5cdb; }")
        self.bar_anom_osc.setToolTip("Process simaság (1 - Oszcilláció): magas = tiszta mozgás, alacsony = choppy rángatás")
        grid_bars.addWidget(self.bar_anom_osc, 2, 1)

        anom_layout.addLayout(grid_bars)

        self.lbl_anom_dominant = QLabel("Domináns: Tiszta — Nincs anomália")
        self.lbl_anom_dominant.setWordWrap(True)
        self.lbl_anom_dominant.setStyleSheet("color: #a0a6ac; font-size: 10px; margin-top: 1px;")
        anom_layout.addWidget(self.lbl_anom_dominant)

        layout_hmm.addWidget(self.card_hmm_anom)

        # 🧬 HMM 6 ÁLLAPOTÚ VALÓS ELOSZLÁS (γt Posterior)
        lbl_post_header = QLabel("🧬 <b>HMM Posterior Eloszlás (γt):</b>")
        lbl_post_header.setWordWrap(True)
        lbl_post_header.setStyleSheet("color: #bdc3c7; font-size: 10px; margin-top: 1px; font-weight: bold;")
        layout_hmm.addWidget(lbl_post_header)

        self.bar_posterior = HMMPosteriorBar()
        layout_hmm.addWidget(self.bar_posterior)

        # HMM Vízszintes Kétsávos Bárok (DualBarRow — keskeny 1. oszlophoz kompakt)
        lbl_hmm_bars = QLabel("📊 <b>Markov Horizontok (Bull | Bear):</b>")
        lbl_hmm_bars.setWordWrap(True)
        lbl_hmm_bars.setStyleSheet("color: #bdc3c7; font-size: 10px; margin-top: 2px; font-weight: bold;")
        layout_hmm.addWidget(lbl_hmm_bars)

        self.row_hmm_conf = DualBarRow("HMM Fő", "Azonnali HMM állapot konfidencia (Bull vs Bear)", compact=True)
        self.row_hmm_5m = DualBarRow("5m Mrk", "T+5 perc Markov rezsim állapot eloszlás", compact=True)
        self.row_hmm_10m = DualBarRow("10m Mrk", "T+10 perc trendkiterjedés és stabilitás", compact=True)
        self.row_hmm_15m = DualBarRow("15m Mrk", "T+15 perc makró egyensúlyi horizont", compact=True)

        layout_hmm.addWidget(self.row_hmm_conf)
        layout_hmm.addWidget(self.row_hmm_5m)
        layout_hmm.addWidget(self.row_hmm_10m)
        layout_hmm.addWidget(self.row_hmm_15m)

        # HMM Kvantitatív Okosságok Doboz
        card_hmm_rich = QFrame()
        card_hmm_rich.setProperty("class", "card-inner")
        rich_layout = QVBoxLayout(card_hmm_rich)
        rich_layout.setContentsMargins(4, 2, 4, 2)
        rich_layout.setSpacing(1)

        self.lbl_hmm_r1 = QLabel("E[r1]: <b>0.000</b> | Tartam: <b>0.0b</b>")
        self.lbl_hmm_r1.setWordWrap(True)
        self.lbl_hmm_r1.setStyleSheet("color: #eff0f1; font-size: 10px; font-family: monospace;")
        self.lbl_hmm_stats_extra = QLabel("Erő: <b>0.00</b> | Vol: <b>0.0σ</b> | LL: <b>0</b>")
        self.lbl_hmm_stats_extra.setWordWrap(True)
        self.lbl_hmm_stats_extra.setStyleSheet("color: #bdc3c7; font-size: 10px; font-family: monospace;")
        self.lbl_hmm_tactic = QLabel("Taktika: <i>Rezsim azonosítás...</i>")
        self.lbl_hmm_tactic.setWordWrap(True)
        self.lbl_hmm_tactic.setMinimumHeight(26)
        self.lbl_hmm_tactic.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.lbl_hmm_tactic.setStyleSheet("color: #00E5FF; font-size: 10px; line-height: 1.25;")

        rich_layout.addWidget(self.lbl_hmm_r1)
        rich_layout.addWidget(self.lbl_hmm_stats_extra)
        rich_layout.addWidget(self.lbl_hmm_tactic)
        layout_hmm.addWidget(card_hmm_rich)

        # HMM Rezsim-Elemzés & Kockázati Keret Kártya
        card_hmm_analysis = QFrame()
        card_hmm_analysis.setProperty("class", "card-inner")
        ha_l = QVBoxLayout(card_hmm_analysis)
        ha_l.setContentsMargins(5, 4, 5, 4)
        ha_l.setSpacing(2)
        lbl_ha_ttl = QLabel("🧭 <b>HMM REZSIM-ELEMZÉS & KOCKÁZAT:</b>")
        lbl_ha_ttl.setStyleSheet("color: #00E5FF; font-size: 10px; font-weight: bold;")
        ha_l.addWidget(lbl_ha_ttl)
        self.lbl_hmm_analysis = QLabel("Várakozás a Markov rezsim-diagnosztikára...")
        self.lbl_hmm_analysis.setWordWrap(True)
        self.lbl_hmm_analysis.setTextFormat(Qt.RichText)
        self.lbl_hmm_analysis.setStyleSheet("color: #cbd5e1; font-size: 10px; line-height: 1.25;")
        ha_l.addWidget(self.lbl_hmm_analysis)
        layout_hmm.addWidget(card_hmm_analysis)

        layout_hmm.addStretch()

        scroll_hmm = QScrollArea()
        scroll_hmm.setWidgetResizable(True)
        scroll_hmm.setFrameShape(QFrame.NoFrame)
        scroll_hmm.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll_hmm.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll_hmm.setStyleSheet("QScrollArea { background-color: transparent; border: none; } QScrollBar:vertical { width: 6px; background: #16181b; } QScrollBar::handle:vertical { background: #3e444a; border-radius: 3px; }")
        scroll_hmm.setWidget(tab_hmm_live)
        self.scroll_hmm = scroll_hmm

        tab_hmm_guide = QTextBrowser()
        tab_hmm_guide.setHtml(HMM_GUIDE_HTML)

        self.tabs_hmm.addTab(scroll_hmm, "🔮 HMM")
        self.tabs_hmm.addTab(tab_hmm_guide, "📖 Guide")
        hmm_stretch = 19 if self.profile.get("has_deep_l2_commander") else 24
        columns_layout.addWidget(self.tabs_hmm, stretch=hmm_stretch)

        # ----------------------------------------------------------------------
        # 2. KÖZÉP OSZLOP: TRA-TCN MTF ENSEMBLE (Instrumentum-specifikus)
        # ----------------------------------------------------------------------
        self.tabs_tcn = QTabWidget()
        self.tabs_tcn.setMinimumWidth(0)

        tab_tcn_live = QWidget()
        layout_tcn = QVBoxLayout(tab_tcn_live)
        layout_tcn.setContentsMargins(3, 3, 3, 3)
        layout_tcn.setSpacing(4)

        self.lbl_tcn_header = QLabel(self.profile["col2_header"])
        self.lbl_tcn_header.setWordWrap(True)
        self.lbl_tcn_header.setStyleSheet("color: #00E5FF; font-size: 12px; letter-spacing: 0.2px;")
        layout_tcn.addWidget(self.lbl_tcn_header)

        # 5 db Idősík Vízszintes Kétsávos Bárok (Zöld: Long, Piros: Short)
        self.tf_keys = ["1m", "2m", "3m", "5m", "10m"]
        self.row_tcn_1 = DualBarRow("1m Scalp", "Horizont: 6 bár | HMM Sinkhorn TRA (RF=15)")
        self.row_tcn_2 = DualBarRow("2m Scalp", "Horizont: 5 bár | HMM Sinkhorn TRA (RF=15)")
        self.row_tcn_3 = DualBarRow("3m Swing", "Horizont: 5 bár | HMM Sinkhorn TRA (RF=15)")
        self.row_tcn_4 = DualBarRow("5m Trend", "Horizont: 5 bár | HMM Sinkhorn TRA (RF=15)")
        self.row_tcn_5 = DualBarRow("10m Mac⭐", "Horizont: 5 bár | Makró Horgony (RF=15)")

        self.row_tcn_1m = self.row_tcn_1
        self.row_tcn_2m = self.row_tcn_2
        self.row_tcn_3m = self.row_tcn_3
        self.row_tcn_5m = self.row_tcn_4
        self.row_tcn_10m = self.row_tcn_5
        self.row_tcn_15m = self.row_tcn_5

        layout_tcn.addWidget(self.row_tcn_1)
        layout_tcn.addWidget(self.row_tcn_2)
        layout_tcn.addWidget(self.row_tcn_3)
        layout_tcn.addWidget(self.row_tcn_4)
        layout_tcn.addWidget(self.row_tcn_5)

        # KÜLÖN KONFLUENCIA SÁV
        frame_conf = QFrame()
        frame_conf.setStyleSheet("background-color: #161b22; border: 1px solid #00E5FF; border-radius: 4px; padding: 2px;")
        c_box = QVBoxLayout(frame_conf)
        c_box.setContentsMargins(4, 2, 4, 2)
        c_box.setSpacing(2)

        c_top = QHBoxLayout()
        lbl_c_tag = QLabel("🌟 <b>MTF KONFL.:</b>")
        lbl_c_tag.setStyleSheet("color: #00E5FF; font-size: 11px; font-weight: bold;")
        self.lbl_confluence_badge = QLabel("⚪ VÁRAKOZÁS...")
        self.lbl_confluence_badge.setStyleSheet("font-weight: bold; font-size: 11px; color: #ffffff;")
        c_top.addWidget(lbl_c_tag)
        c_top.addWidget(self.lbl_confluence_badge)
        c_top.addStretch()
        self.lbl_confluence_votes = QLabel("0L | 0S | 0H")
        self.lbl_confluence_votes.setStyleSheet("color: #bdc3c7; font-size: 10px; font-family: monospace;")
        c_top.addWidget(self.lbl_confluence_votes)
        c_box.addLayout(c_top)

        self.bar_confluence = QProgressBar()
        self.bar_confluence.setFixedHeight(18)
        self.bar_confluence.setStyleSheet(
            "QProgressBar { background-color: #0c0e12; border: 1px solid #00E5FF; border-radius: 3px; text-align: center; color: #ffffff; font-size: 10px; font-weight: bold; } "
            "QProgressBar::chunk { background-color: #00E5FF; border-radius: 2px; }"
        )
        c_box.addWidget(self.bar_confluence)
        layout_tcn.addWidget(frame_conf)

        # 💎 1. 5M + 3M ARANY SZINERGIA KÁRTYA
        card_tcn_syn = QFrame()
        card_tcn_syn.setProperty("class", "card-inner")
        syn_layout = QVBoxLayout(card_tcn_syn)
        syn_layout.setContentsMargins(4, 2, 4, 2)
        syn_layout.setSpacing(1)

        syn_head = QHBoxLayout()
        lbl_syn_title = QLabel(self.profile["col2_synergy_title"])
        lbl_syn_title.setStyleSheet("color: #FFD600; font-size: 10px; font-weight: bold;")
        self.lbl_syn_badge = QLabel("⚪ SEMLEGES / CHOP")
        self.lbl_syn_badge.setStyleSheet("background-color: #232629; color: #90a4ae; border: 1px solid #4d545b; padding: 1px 5px; border-radius: 3px; font-weight: bold; font-size: 9px;")
        syn_head.addWidget(lbl_syn_title)
        syn_head.addStretch()
        syn_head.addWidget(self.lbl_syn_badge)
        syn_layout.addLayout(syn_head)

        self.lbl_syn_desc = QLabel("⚪ Nincs nyereséges 5M+3M szinkron. 1M/2M belépés tiltott.")
        self.lbl_syn_desc.setWordWrap(True)
        self.lbl_syn_desc.setStyleSheet("color: #d1d4dc; font-size: 10px;")
        syn_layout.addWidget(self.lbl_syn_desc)
        layout_tcn.addWidget(card_tcn_syn)

        # 🎯 2. ASZIMMETRIKUS KOCKÁZAT-HOZAM & DINAMIKUS CÉLÁRAK
        card_tcn_targets = QFrame()
        card_tcn_targets.setProperty("class", "card-inner")
        tgt_layout = QVBoxLayout(card_tcn_targets)
        tgt_layout.setContentsMargins(4, 2, 4, 2)
        tgt_layout.setSpacing(1)

        self.lbl_tcn_pt_sl = QLabel("5M Célárak: PT: <b>---.--</b> | SL: <b>---.--</b> | RR: <b>1.73</b>")
        self.lbl_tcn_pt_sl.setWordWrap(True)
        self.lbl_tcn_pt_sl.setStyleSheet("color: #00E676; font-size: 10px; font-family: monospace; font-weight: bold;")
        self.lbl_tcn_timestop = QLabel("Időstop (Max Holding): <b>8 bár (40p)</b> | ATR: <b>---</b>")
        self.lbl_tcn_timestop.setWordWrap(True)
        self.lbl_tcn_timestop.setStyleSheet("color: #eff0f1; font-size: 10px; font-family: monospace;")
        tgt_layout.addWidget(self.lbl_tcn_pt_sl)
        tgt_layout.addWidget(self.lbl_tcn_timestop)
        layout_tcn.addWidget(card_tcn_targets)

        # 🧠 3. TRA ROUTER & NEURÁLIS ZAJ (SNR) SÁVOK
        card_tcn_router = QFrame()
        card_tcn_router.setProperty("class", "card-inner")
        r_layout = QVBoxLayout(card_tcn_router)
        r_layout.setContentsMargins(4, 2, 4, 2)
        r_layout.setSpacing(2)

        self.bar_tcn_router = QProgressBar()
        self.bar_tcn_router.setFixedHeight(17)
        self.bar_tcn_router.setRange(0, 100)
        self.bar_tcn_router.setTextVisible(True)
        self.bar_tcn_router.setFormat("TRA Router (5M): S1 Momentum (50%)")
        self.bar_tcn_router.setStyleSheet("QProgressBar { background-color: #0c1c11; border: 1px solid #2e7d32; border-radius: 3px; text-align: center; color: #c8e6c9; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #00E676; }")

        self.bar_tcn_noise = QProgressBar()
        self.bar_tcn_noise.setFixedHeight(17)
        self.bar_tcn_noise.setRange(0, 100)
        self.bar_tcn_noise.setTextVisible(True)
        self.bar_tcn_noise.setFormat("Zaj P_neut: 34% (Tiszta jel)")
        self.bar_tcn_noise.setStyleSheet("QProgressBar { background-color: #101e14; border: 1px solid #2e7d32; border-radius: 3px; text-align: center; color: #c8e6c9; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #00E676; }")

        r_layout.addWidget(self.bar_tcn_router)
        r_layout.addWidget(self.bar_tcn_noise)

        self.lbl_tcn_perf = QLabel(self.profile["tcn_perf_note"])
        self.lbl_tcn_perf.setWordWrap(True)
        self.lbl_tcn_perf.setStyleSheet("color: #a0a6ac; font-size: 9px; font-family: monospace;")
        r_layout.addWidget(self.lbl_tcn_perf)
        layout_tcn.addWidget(card_tcn_router)

        if self.profile.get("has_tcn30"):
            self.lbl_tcn_dom_sync = QLabel("🤝 <b>GYERTYA (TRA-TCN) ↔ ORDERBOOK:</b> várakozás élő adatra...")
            self.lbl_tcn_dom_sync.setWordWrap(True)
            self.lbl_tcn_dom_sync.setStyleSheet(
                "color: #cbd5e1; font-size: 10px; padding: 2px 5px; "
                "background-color: #121822; border: 1px solid #1e3a5f; border-radius: 4px;"
            )
            layout_tcn.addWidget(self.lbl_tcn_dom_sync)

        # TRA-TCN Belépési & Időzítési Elemző Kártya
        card_tcn_analysis = QFrame()
        card_tcn_analysis.setProperty("class", "card-inner")
        ta_l = QVBoxLayout(card_tcn_analysis)
        ta_l.setContentsMargins(5, 4, 5, 4)
        ta_l.setSpacing(2)
        lbl_ta_ttl = QLabel("📋 <b>TRA-TCN BELÉPÉSI & IDŐZÍTÉSI ELEMZŐ:</b>")
        lbl_ta_ttl.setStyleSheet("color: #00E5FF; font-size: 10px; font-weight: bold;")
        ta_l.addWidget(lbl_ta_ttl)
        self.lbl_tcn_analysis = QLabel("Várakozás az 1m–10m MTF szinkron elemzésre...")
        self.lbl_tcn_analysis.setWordWrap(True)
        self.lbl_tcn_analysis.setTextFormat(Qt.RichText)
        self.lbl_tcn_analysis.setStyleSheet("color: #cbd5e1; font-size: 10px; line-height: 1.25;")
        ta_l.addWidget(self.lbl_tcn_analysis)
        layout_tcn.addWidget(card_tcn_analysis)

        layout_tcn.addStretch()

        scroll_tcn = QScrollArea()
        scroll_tcn.setWidgetResizable(True)
        scroll_tcn.setFrameShape(QFrame.NoFrame)
        scroll_tcn.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll_tcn.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll_tcn.setStyleSheet("QScrollArea { background-color: transparent; border: none; } QScrollBar:vertical { width: 6px; background: #16181b; } QScrollBar::handle:vertical { background: #3e444a; border-radius: 3px; }")
        scroll_tcn.setWidget(tab_tcn_live)
        self.scroll_tcn = scroll_tcn

        tab_tcn_guide = QTextBrowser()
        tab_tcn_guide.setHtml(build_tcn_guide_html(self.profile))

        self.tabs_tcn.addTab(scroll_tcn, "⚡ TRA-TCN MTF")
        self.tabs_tcn.addTab(tab_tcn_guide, "📖 TCN Guide")
        tcn_stretch = 27 if self.profile.get("has_deep_l2_commander") else 38
        columns_layout.addWidget(self.tabs_tcn, stretch=tcn_stretch)

        # ----------------------------------------------------------------------
        # 3. OSZLOP: INSTRUMENTUM-ADAPTÍV RADAR + KOMPAKT META MTF
        # ----------------------------------------------------------------------
        self.tabs_chart_pred = QTabWidget()
        self.tabs_chart_pred.setMinimumWidth(0)
        tab_cp_live = QWidget()
        layout_cp = QVBoxLayout(tab_cp_live)
        layout_cp.setContentsMargins(3, 3, 3, 3)
        layout_cp.setSpacing(4)

        self.lbl_cp_header = QLabel(self.profile["col3_header"])
        self.lbl_cp_header.setWordWrap(True)
        self.lbl_cp_header.setStyleSheet("color: #FFD600; font-size: 12px; letter-spacing: 0.2px;")
        layout_cp.addWidget(self.lbl_cp_header)

        if self.profile.get("has_deep_l2_commander"):
            # FELSŐ BLOKK: 62d Fa-LGBM Parancsnok + 30d Mély-L2 Pure-TCN (DOM részletek a 4. oszlopban!)
            card_btc_cmd = QFrame()
            card_btc_cmd.setProperty("class", "card-inner")
            cmd_l = QVBoxLayout(card_btc_cmd)
            cmd_l.setContentsMargins(4, 2, 4, 2)
            cmd_l.setSpacing(1)
            self.lbl_btc_cmd_status = QLabel("🎖️ <b>PARANCSNOK:</b> <span style='color:#94a3b8;'>várakozás telemetriára...</span>")
            self.lbl_btc_cmd_status.setTextFormat(Qt.RichText)
            self.lbl_btc_cmd_status.setWordWrap(True)
            self.lbl_btc_cmd_status.setStyleSheet("color: #e2e8f0; font-size: 10px;")
            self.lbl_btc_cmd_meta = QLabel("MCTS: — | DEFCON: — | SL-Pajzs: 0 | Pilóta/Bot: —")
            self.lbl_btc_cmd_meta.setTextFormat(Qt.RichText)
            self.lbl_btc_cmd_meta.setWordWrap(True)
            self.lbl_btc_cmd_meta.setStyleSheet("color: #94a3b8; font-size: 10px; font-family: monospace;")
            cmd_l.addWidget(self.lbl_btc_cmd_status)
            cmd_l.addWidget(self.lbl_btc_cmd_meta)
            layout_cp.addWidget(card_btc_cmd)

            self.row_ob_60s = DualBarRow("1p OB", "30-dim Mély-L2 Pure-TCN (60s rövid hullám)")
            self.row_ob_180s = DualBarRow("3p OB⭐", "30-dim Mély-L2 Pure-TCN (180s fő irány: OOS AUC 0.598)")
            self.row_ob_300s = DualBarRow("5p OB⭐", "30-dim Mély-L2 Pure-TCN (300s trend irány)")
            self.row_ob_rev = DualBarRow("Forduló", "Kimerülés / Reversal detektor (Alj vs Tető)")
            layout_cp.addWidget(self.row_ob_60s)
            layout_cp.addWidget(self.row_ob_180s)
            layout_cp.addWidget(self.row_ob_300s)
            layout_cp.addWidget(self.row_ob_rev)
        else:
            self.lbl_nonbtc_profile_info = QLabel(
                f"🧭 <b>{self.symbol} Profil Aktív:</b> {self.profile['advisor_service_sub']} "
                f"(Orderbook/Mély-L2 csak BTCUSD-n fut)"
            )
            self.lbl_nonbtc_profile_info.setWordWrap(True)
            self.lbl_nonbtc_profile_info.setStyleSheet(
                "color: #a5b4fc; font-size: 10px; padding: 2px 6px; "
                "background-color: #151b26; border: 1px solid #334155; border-radius: 4px;"
            )
            layout_cp.addWidget(self.lbl_nonbtc_profile_info)

        lbl_cp_sub = QLabel(self.profile["col3_sub_header"])
        lbl_cp_sub.setStyleSheet("color: #cbd5e1; font-size: 10px; margin-top: 1px;")
        layout_cp.addWidget(lbl_cp_sub)

        self.row_cp_1 = DualBarRow("1m 60m", "60 db 1m gyertya + H1 DOL horgony | SMC + ER/t-stat")
        self.row_cp_2 = DualBarRow("2m 2h", "60 db 2m gyertya | SMC + ER/t-stat")
        self.row_cp_3 = DualBarRow("3m 3h", "60 db 3m gyertya | SMC + ER/t-stat")
        self.row_cp_4 = DualBarRow("5m 6h", "72 db 5m gyertya | SMC + BOS + ER/t-stat")
        self.row_cp_5 = DualBarRow("15m12h⭐", "48 db 15m gyertya | Fő Intraday Trend + ATR")

        layout_cp.addWidget(self.row_cp_1)
        layout_cp.addWidget(self.row_cp_2)
        layout_cp.addWidget(self.row_cp_3)
        layout_cp.addWidget(self.row_cp_4)
        layout_cp.addWidget(self.row_cp_5)

        # CSARTELEMZŐ KONFLUENCIA SÁV
        frame_cp_conf = QFrame()
        frame_cp_conf.setStyleSheet("background-color: #161b22; border: 1px solid #FFD600; border-radius: 4px; padding: 2px;")
        cp_c_box = QVBoxLayout(frame_cp_conf)
        cp_c_box.setContentsMargins(4, 2, 4, 2)
        cp_c_box.setSpacing(1)

        cp_c_top = QHBoxLayout()
        lbl_cp_c_tag = QLabel("📐 <b>SMC KONFL.:</b>")
        lbl_cp_c_tag.setStyleSheet("color: #FFD600; font-size: 11px; font-weight: bold;")
        self.lbl_cp_confluence_badge = QLabel("⚪ VÁRAKOZÁS...")
        self.lbl_cp_confluence_badge.setStyleSheet("font-weight: bold; font-size: 11px; color: #ffffff;")
        cp_c_top.addWidget(lbl_cp_c_tag)
        cp_c_top.addWidget(self.lbl_cp_confluence_badge)
        cp_c_top.addStretch()
        self.lbl_cp_confluence_votes = QLabel("0L | 0S | 0H")
        self.lbl_cp_confluence_votes.setStyleSheet("color: #bdc3c7; font-size: 10px; font-family: monospace;")
        cp_c_top.addWidget(self.lbl_cp_confluence_votes)
        cp_c_box.addLayout(cp_c_top)

        self.bar_cp_confluence = QProgressBar()
        self.bar_cp_confluence.setFixedHeight(18)
        self.bar_cp_confluence.setStyleSheet(
            "QProgressBar { background-color: #0c0e12; border: 1px solid #FFD600; border-radius: 3px; text-align: center; color: #ffffff; font-size: 10px; font-weight: bold; } "
            "QProgressBar::chunk { background-color: #FFD600; border-radius: 2px; }"
        )
        cp_c_box.addWidget(self.bar_cp_confluence)
        layout_cp.addWidget(frame_cp_conf)

        # TRA-TCN & CSARTELEMZŐ ÖSSZHANG KÁRTYA
        card_cp_sync = QFrame()
        card_cp_sync.setProperty("class", "card-inner")
        cp_s_layout = QVBoxLayout(card_cp_sync)
        cp_s_layout.setContentsMargins(4, 2, 4, 2)
        cp_s_layout.setSpacing(1)

        cp_s_head = QHBoxLayout()
        lbl_cp_sync_title = QLabel("🤝 <b>TRA-TCN & META MTF ÖSSZHANG:</b>")
        lbl_cp_sync_title.setStyleSheet("color: #00E5FF; font-size: 10px; font-weight: bold;")
        self.lbl_cp_sync_badge = QLabel("⚪ VÁRAKOZÁS")
        self.lbl_cp_sync_badge.setStyleSheet("background-color: #232629; color: #90a4ae; border: 1px solid #4d545b; padding: 1px 6px; border-radius: 3px; font-weight: bold; font-size: 9px;")
        cp_s_head.addWidget(lbl_cp_sync_title)
        cp_s_head.addStretch()
        cp_s_head.addWidget(self.lbl_cp_sync_badge)
        cp_s_layout.addLayout(cp_s_head)

        self.lbl_cp_sync_desc = QLabel("SMC kontextus: várakozás az élő adatokra...")
        self.lbl_cp_sync_desc.setWordWrap(True)
        self.lbl_cp_sync_desc.setStyleSheet("color: #d1d4dc; font-size: 10px;")
        cp_s_layout.addWidget(self.lbl_cp_sync_desc)
        layout_cp.addWidget(card_cp_sync)

        # META MTF TÖMÖR CHART & BELÉPÉSI ELEMZÉS KÁRTYA
        card_qwen_brief = QFrame()
        card_qwen_brief.setProperty("class", "card-inner")
        qb_layout = QVBoxLayout(card_qwen_brief)
        qb_layout.setContentsMargins(4, 2, 4, 2)
        qb_layout.setSpacing(1)
        lbl_qb_title = QLabel("⚡ <b>META MTF TÖMÖR ELEMZÉS & ZÓNÁK:</b>")
        lbl_qb_title.setStyleSheet("color: #FFD600; font-size: 10px; font-weight: bold;")
        qb_layout.addWidget(lbl_qb_title)
        self.lbl_qwen_brief = QLabel("Várakozás a Meta MTF adatokra...")
        self.lbl_qwen_brief.setWordWrap(True)
        self.lbl_qwen_brief.setTextFormat(Qt.RichText)
        self.lbl_qwen_brief.setMaximumHeight(68)
        self.lbl_qwen_brief.setStyleSheet("color: #e0e6ed; font-size: 10px; line-height: 1.2;")
        qb_layout.addWidget(self.lbl_qwen_brief)
        layout_cp.addWidget(card_qwen_brief)

        # Parancsnoki Taktikai Napló & Rajtaütés Elemző Kártya
        card_cp_analysis = QFrame()
        card_cp_analysis.setProperty("class", "card-inner")
        cpa_l = QVBoxLayout(card_cp_analysis)
        cpa_l.setContentsMargins(5, 4, 5, 4)
        cpa_l.setSpacing(2)
        cp_ana_ttl = (
            "⚔️ <b>PARANCSNOKI TAKTIKAI NAPLÓ & RAJTAÜTÉS:</b>"
            if self.profile.get("has_deep_l2_commander")
            else "📐 <b>META MTF TAKTIKAI ÖSSZEFOGLALÓ:</b>"
        )
        lbl_cpa_ttl = QLabel(cp_ana_ttl)
        lbl_cpa_ttl.setStyleSheet("color: #FFD600; font-size: 10px; font-weight: bold;")
        cpa_l.addWidget(lbl_cpa_ttl)
        self.lbl_cp_analysis = QLabel("Várakozás a taktikai telemetriára...")
        self.lbl_cp_analysis.setWordWrap(True)
        self.lbl_cp_analysis.setTextFormat(Qt.RichText)
        self.lbl_cp_analysis.setStyleSheet("color: #cbd5e1; font-size: 10px; line-height: 1.25;")
        cpa_l.addWidget(self.lbl_cp_analysis)
        layout_cp.addWidget(card_cp_analysis)

        layout_cp.addStretch()

        scroll_cp = QScrollArea()
        scroll_cp.setWidgetResizable(True)
        scroll_cp.setFrameShape(QFrame.NoFrame)
        scroll_cp.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll_cp.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll_cp.setStyleSheet("QScrollArea { background-color: transparent; border: none; } QScrollBar:vertical { width: 6px; background: #16181b; } QScrollBar::handle:vertical { background: #3e444a; border-radius: 3px; }")
        scroll_cp.setWidget(tab_cp_live)
        self.scroll_cp = scroll_cp

        col3_tab = "🎖️ Parancsnok & MTF" if self.profile.get("has_deep_l2_commander") else self.profile["col3_tab_title"]
        tab_cp_guide = QTextBrowser()
        tab_cp_guide.setHtml(
            COMMANDER_MTF_GUIDE_HTML
            if self.profile.get("has_deep_l2_commander")
            else META_MTF_GUIDE_HTML
        )
        self.tabs_chart_pred.addTab(scroll_cp, col3_tab)
        self.tabs_chart_pred.addTab(tab_cp_guide, "📖 Guide")
        cp_stretch = 27 if self.profile.get("has_deep_l2_commander") else 38
        columns_layout.addWidget(self.tabs_chart_pred, stretch=cp_stretch)

        # ----------------------------------------------------------------------
        # 4. OSZLOP: EMBER SZÁMÁRA ÉRTELMEZHETŐ ÉLŐ ORDERBOOK (BTCUSD Mély-L2)
        # ----------------------------------------------------------------------
        if self.profile.get("has_deep_l2_commander"):
            self.tabs_orderbook = QTabWidget()
            self.tabs_orderbook.setMinimumWidth(0)
            tab_ob_live = QWidget()
            layout_ob = QVBoxLayout(tab_ob_live)
            layout_ob.setContentsMargins(3, 3, 3, 3)
            layout_ob.setSpacing(4)

            self.lbl_ob_header = QLabel("📚 <b>INTÉZMÉNYI ORDERBOOK (BINANCE+BYBIT+OKX)</b>")
            self.lbl_ob_header.setWordWrap(True)
            self.lbl_ob_header.setStyleSheet("color: #38bdf8; font-size: 12px; letter-spacing: 0.2px;")
            layout_ob.addWidget(self.lbl_ob_header)

            self.lbl_ob_exch = QLabel("3 tőzsde: várakozás élő L2 könyvre...")
            self.lbl_ob_exch.setWordWrap(True)
            self.lbl_ob_exch.setStyleSheet(
                "color: #cbd5e1; font-size: 10px; font-family: monospace; "
                "background-color: #131820; border: 1px solid #263244; border-radius: 3px; padding: 2px 5px;"
            )
            layout_ob.addWidget(self.lbl_ob_exch)

            # Emberi Értelmezés & Csapda/Félrevezetés Jelző Kártya
            card_ob_read = QFrame()
            card_ob_read.setProperty("class", "card-inner")
            ob_r_l = QVBoxLayout(card_ob_read)
            ob_r_l.setContentsMargins(4, 2, 4, 2)
            ob_r_l.setSpacing(2)
            ob_r_head = QHBoxLayout()
            lbl_ob_p_ttl = QLabel("🧭 <b>PIACI NYOMÁS & CSAPDA:</b>")
            lbl_ob_p_ttl.setStyleSheet("color: #38bdf8; font-size: 10px; font-weight: bold;")
            self.lbl_dom_trap_badge = QLabel("⚪ VÁRAKOZÁS")
            self.lbl_dom_trap_badge.setStyleSheet("background-color: #232629; color: #94a3b8; border: 1px solid #4d545b; padding: 1px 6px; border-radius: 3px; font-weight: bold; font-size: 10px;")
            ob_r_head.addWidget(lbl_ob_p_ttl)
            ob_r_head.addStretch()
            ob_r_head.addWidget(self.lbl_dom_trap_badge)
            ob_r_l.addLayout(ob_r_head)

            self.lbl_ob_human_verdict = QLabel("⚪ Várakozás az orderbook adatokra...")
            self.lbl_ob_human_verdict.setWordWrap(True)
            self.lbl_ob_human_verdict.setStyleSheet("color: #e2e8f0; font-size: 10px; font-weight: bold;")
            ob_r_l.addWidget(self.lbl_ob_human_verdict)
            layout_ob.addWidget(card_ob_read)

            # 10-Soros Vizuális Orderbook Létra (5 Eladó fentről -> Középár -> 5 Vevő lentre)
            card_ob_ladder = QFrame()
            card_ob_ladder.setProperty("class", "card-inner")
            lad_l = QVBoxLayout(card_ob_ladder)
            lad_l.setContentsMargins(4, 2, 4, 2)
            lad_l.setSpacing(1)

            lbl_ask_cap = QLabel("🔴 <b>ELADÓK (ASK — Ellenállás fentről)</b>          Sáv (%)         Volumen")
            lbl_ask_cap.setStyleSheet("color: #fca5a5; font-size: 9px; font-family: monospace;")
            lad_l.addWidget(lbl_ask_cap)

            self.ob_ask_rows = [OrderBookLadderRow(is_ask=True) for _ in range(5)]
            for rw in self.ob_ask_rows:
                lad_l.addWidget(rw)

            self.lbl_ob_mid_bar = QLabel("═══ IC: --- | Spr: --- | $500 B/A: --- / --- BTC ═══")
            self.lbl_ob_mid_bar.setAlignment(Qt.AlignCenter)
            self.lbl_ob_mid_bar.setStyleSheet(
                "background-color: #162231; color: #38bdf8; border: 1px solid #0284c7; "
                "border-radius: 3px; font-size: 10px; font-family: monospace; font-weight: bold; padding: 1px;"
            )
            lad_l.addWidget(self.lbl_ob_mid_bar)

            self.ob_bid_rows = [OrderBookLadderRow(is_ask=False) for _ in range(5)]
            for rw in self.ob_bid_rows:
                lad_l.addWidget(rw)

            lbl_bid_cap = QLabel("🟢 <b>VEVŐK (BID — Támasz alulról)</b>")
            lbl_bid_cap.setStyleSheet("color: #86efac; font-size: 9px; font-family: monospace;")
            lad_l.addWidget(lbl_bid_cap)
            layout_ob.addWidget(card_ob_ladder)

            # Top Bálna Falak (Bal: BID Támasz, Jobb: ASK Ellenállás)
            card_ob_whales = QFrame()
            card_ob_whales.setProperty("class", "card-inner")
            wh_grid = QHBoxLayout(card_ob_whales)
            wh_grid.setContentsMargins(4, 2, 4, 2)
            wh_grid.setSpacing(6)

            self.lbl_ob_bid_walls = QLabel("🟢 <b>VEVŐI FALAK</b><br>—")
            self.lbl_ob_bid_walls.setWordWrap(True)
            self.lbl_ob_bid_walls.setAlignment(Qt.AlignTop | Qt.AlignLeft)
            self.lbl_ob_bid_walls.setStyleSheet("color: #86efac; font-size: 10px; font-family: monospace;")

            self.lbl_ob_ask_walls = QLabel("🔴 <b>ELADÓI FALAK</b><br>—")
            self.lbl_ob_ask_walls.setWordWrap(True)
            self.lbl_ob_ask_walls.setAlignment(Qt.AlignTop | Qt.AlignLeft)
            self.lbl_ob_ask_walls.setStyleSheet("color: #fca5a5; font-size: 10px; font-family: monospace;")

            wh_grid.addWidget(self.lbl_ob_bid_walls, stretch=1)
            wh_grid.addWidget(self.lbl_ob_ask_walls, stretch=1)
            layout_ob.addWidget(card_ob_whales)

            # Intézményi Áramlás (CVD, Likvidáció, Spoof, Abszorpció)
            card_ob_flow = QFrame()
            card_ob_flow.setProperty("class", "card-inner")
            fl_l = QVBoxLayout(card_ob_flow)
            fl_l.setContentsMargins(4, 2, 4, 2)
            fl_l.setSpacing(1)
            self.lbl_ob_flow = QLabel("CVD(5s/15s/60s): — | Liq30s: —")
            self.lbl_ob_flow.setWordWrap(True)
            self.lbl_ob_flow.setStyleSheet("color: #e2e8f0; font-size: 10px; font-family: monospace;")
            self.lbl_dom_metrics = QLabel("OBI(0-25/150-500): — | Spoof: — | Abszorpció: —")
            self.lbl_dom_metrics.setWordWrap(True)
            self.lbl_dom_metrics.setStyleSheet("color: #94a3b8; font-size: 10px; font-family: monospace;")
            fl_l.addWidget(self.lbl_ob_flow)
            fl_l.addWidget(self.lbl_dom_metrics)
            layout_ob.addWidget(card_ob_flow)

            # Intézményi Orderbook Elemző Kártya
            card_ob_analysis = QFrame()
            card_ob_analysis.setProperty("class", "card-inner")
            oba_l = QVBoxLayout(card_ob_analysis)
            oba_l.setContentsMargins(5, 4, 5, 4)
            oba_l.setSpacing(2)
            lbl_oba_ttl = QLabel("🔬 <b>INTÉZMÉNYI ORDERBOOK ELEMZŐ:</b>")
            lbl_oba_ttl.setStyleSheet("color: #38bdf8; font-size: 10px; font-weight: bold;")
            oba_l.addWidget(lbl_oba_ttl)
            self.lbl_ob_analysis = QLabel("Várakozás a Mély-L2 struktúra elemzésére...")
            self.lbl_ob_analysis.setWordWrap(True)
            self.lbl_ob_analysis.setTextFormat(Qt.RichText)
            self.lbl_ob_analysis.setStyleSheet("color: #cbd5e1; font-size: 10px; line-height: 1.25;")
            oba_l.addWidget(self.lbl_ob_analysis)
            layout_ob.addWidget(card_ob_analysis)

            layout_ob.addStretch()

            scroll_ob = QScrollArea()
            scroll_ob.setWidgetResizable(True)
            scroll_ob.setFrameShape(QFrame.NoFrame)
            scroll_ob.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            scroll_ob.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
            scroll_ob.setStyleSheet("QScrollArea { background-color: transparent; border: none; } QScrollBar:vertical { width: 6px; background: #16181b; } QScrollBar::handle:vertical { background: #3e444a; border-radius: 3px; }")
            scroll_ob.setWidget(tab_ob_live)
            self.scroll_ob = scroll_ob

            tab_ob_guide = QTextBrowser()
            tab_ob_guide.setHtml(ORDERBOOK_L2_GUIDE_HTML)
            self.tabs_orderbook.addTab(scroll_ob, "📚 Élő Orderbook (L2)")
            self.tabs_orderbook.addTab(tab_ob_guide, "📖 L2 Guide")
            columns_layout.addWidget(self.tabs_orderbook, stretch=27)

        root_layout.addLayout(columns_layout, stretch=1)

        # ======================================================================
        # 3. ALSÓ SÁV: MIT GONDOL AZ AGYA TRA-TCN-NEK HMM-MEL EGYÜTT
        # ======================================================================
        bottom_frame = QFrame()
        bottom_frame.setProperty("class", "bottom-box")
        b_layout = QVBoxLayout(bottom_frame)
        b_layout.setContentsMargins(5, 2, 5, 2)
        b_layout.setSpacing(2)

        b_head = QHBoxLayout()
        self.lbl_b_title = QLabel("🧠 <b>MIT GONDOL AZ AGY: TRA-TCN & HMM KÖZÖS DÖNTÉSI FÚZIÓ</b>")
        self.lbl_b_title.setStyleSheet("color: #00E5FF; font-size: 12px; font-weight: bold;")
        self.lbl_synergy_badge = QLabel("⚪ ELEMZÉS FOLYAMATBAN...")
        self.lbl_synergy_badge.setStyleSheet("background-color: #232629; color: #eff0f1; padding: 1px 6px; border-radius: 4px; font-weight: bold; font-size: 10px;")
        b_head.addWidget(self.lbl_b_title)
        b_head.addStretch()
        b_head.addWidget(self.lbl_synergy_badge)
        b_layout.addLayout(b_head)

        # Szöveges indoklás
        self.txt_synergy_opinion = QTextEdit()
        self.txt_synergy_opinion.setReadOnly(True)
        self.txt_synergy_opinion.setFixedHeight(44)
        self.txt_synergy_opinion.setHtml("<span style='color: #7f8c8d;'>Várakozás valós idejű M1 gyertya adatokra a neurális és statisztikai fúzióhoz...</span>")
        b_layout.addWidget(self.txt_synergy_opinion)

        # Kulcsszintek és Pozíció Őr lábléc
        b_foot = QHBoxLayout()
        self.lbl_sr_falak = QLabel("Támasz: <b>---</b> | Ellenállás: <b>---</b>")
        self.lbl_sr_falak.setStyleSheet("color: #eff0f1; font-size: 11px;")
        self.lbl_guardian_status = QLabel("🛡️ Pozíció Őr: Nincs nyitott kötés | Kelly: <b>0.50 lot</b>")
        self.lbl_guardian_status.setStyleSheet("color: #27ae60; font-size: 11px; font-weight: bold;")
        b_foot.addWidget(self.lbl_sr_falak)
        b_foot.addStretch()
        b_foot.addWidget(self.lbl_guardian_status)
        b_layout.addLayout(b_foot)

        root_layout.addWidget(bottom_frame)

    def _start_feed(self):
        self.worker = ZMQFeedWorker(port=5557)
        self.worker.new_data_signal.connect(self._on_live_data)
        self.worker.connection_status_signal.connect(self._on_connection_change)
        self.worker.start()

    def _on_connection_change(self, is_connected: bool):
        if is_connected:
            self.lbl_status_dot.setStyleSheet("color: #27ae60; font-size: 14px;")
            self.lbl_status_text.setText("🟢 MT5 Online")
        else:
            self.lbl_status_dot.setStyleSheet("color: #da4453; font-size: 14px;")
            self.lbl_status_text.setText("🔴 Nincs jel (5557)")

    def _on_live_data(self, data: dict):
        self._last_raw_data = data
        price = float(data.get("price", 0.0))
        bid = float(data.get("bid", 0.0))
        ask = float(data.get("ask", 0.0))
        spread = ask - bid
        ts_str = data.get("timestamp", str(datetime.now().strftime("%Y-%m-%d %H:%M:00")))
        sym = data.get("symbol", "")
        if sym and sym != self.symbol:
            self.symbol = sym.upper()
            self._decimals = 5 if any(k in self.symbol for k in ['EUR', 'GBP']) else (3 if 'JPY' in self.symbol else 2)
        elif 0.0 < price < 20.0 and self._decimals != 5:
            self._decimals = 5

        self.lbl_price.setText(f"{price:.{self._decimals}f}")
        if self._decimals == 5:
            pip_spr = spread * 10000.0
            self.lbl_spread.setText(f"Bid:{bid:.5f} | Ask:{ask:.5f} | Spr:{pip_spr:.1f}p ({spread:.5f})")
        elif self._decimals == 3:
            pip_spr = spread * 100.0
            self.lbl_spread.setText(f"Bid:{bid:.3f} | Ask:{ask:.3f} | Spr:{pip_spr:.1f}p ({spread:.3f})")
        else:
            self.lbl_spread.setText(f"Bid:{bid:.1f} | Ask:{ask:.1f} | Spr:{spread:.2f}")

        # Valós M1 gyertya-aggregáció
        c_open = float(data.get('open', price))
        c_high = float(data.get('high', price))
        c_low = float(data.get('low', price))

        # Szimbólum váltás / nagymértékű árugrás intelligens kezelése
        if len(self.bars_buffer) > 0 and abs(price - self.bars_buffer[-1]['close']) / max(self.bars_buffer[-1]['close'], 1.0) > 0.8:
            print(f"[Advisor] 🔄 Szimbólum vagy léptékváltás detektálva ({self.bars_buffer[-1]['close']:.1f} -> {price:.1f})! Puffer frissítése...")
            self.bars_buffer.clear()
            self._init_history_buffer()

        bar_closed = False
        if len(self.bars_buffer) > 0 and self.bars_buffer[-1]['Timestamp'] == ts_str:
            curr_bar = self.bars_buffer[-1]
            curr_bar['high'] = max(curr_bar['high'], c_high, price)
            curr_bar['low'] = min(curr_bar['low'], c_low, price)
            curr_bar['close'] = price
            curr_bar['TickVolume'] = curr_bar.get('TickVolume', 1) + 1
            vol = curr_bar['TickVolume']
            self.lbl_bar_status.setText(f"📊 M1: #{vol} tick")
            self.lbl_bar_status.setStyleSheet("background-color: #26292c; color: #3daee9; padding: 3px 8px; border-radius: 4px; font-size: 12px; font-weight: bold;")
        else:
            new_bar = {
                'Timestamp': ts_str,
                'open': c_open,
                'high': max(c_high, price),
                'low': min(c_low, price),
                'close': price,
                'TickVolume': 1
            }
            self.bars_buffer.append(new_bar)
            bar_closed = True
            self.lbl_bar_status.setText("✅ M1 LEZÁRULT")
            self.lbl_bar_status.setStyleSheet("background-color: #1b3a24; color: #27ae60; padding: 3px 8px; border-radius: 4px; font-size: 12px; font-weight: bold;")

        # Gyors fejléc és pozíció frissítés (azonnali tick-válasz mikromásodpercek alatt)
        self._update_fast_account(data, current_price=price)
        # Gyors valós idejű HMM frissítés (azonnali tick-válasz a ZMQ 5557 HMM adatokból, zéró késleltetés)
        self._update_fast_hmm(data)

        # Aszinkron háttér kiértékelés a GUI és az élő tick-adatfolyam blokkolása nélkül (Reszponzív 1.0s ráta, 200 bar)
        now_ts = time.time()
        _eval_iv = 1.0 if getattr(self, "_has_cuda", False) else 3.0
        if len(self.bars_buffer) >= 20:
            if bar_closed or (now_ts - self._last_eval_time >= _eval_iv) or (self._cached_eval_res is None):
                self._last_eval_time = now_ts
                self.eval_worker.trigger_eval(
                    list(self.bars_buffer), spread, price, data
                )

    def _on_eval_ready(self, eval_res: dict, price: float, raw_data: dict):
        """Aszinkron háttérszálból érkező ML/HMM/TRA-TCN eredmények feldolgozása a GUI szálon."""
        self._cached_eval_res = eval_res
        self._update_display(eval_res, current_price=price, raw_data=raw_data)

    def _update_fast_account(self, raw_data: dict, current_price: float = 0.0, guard: Optional[dict] = None):
        """Könnyűsúlyú, villámgyors számla- és pozíciófrissítő tickenként."""
        if guard is None and self._cached_eval_res:
            guard = self._cached_eval_res.get('guardian', {})
        elif guard is None:
            guard = {}

        bal = float(raw_data.get('balance', guard.get('balance', 30000.0)))
        eq = float(raw_data.get('equity', guard.get('equity', bal)))
        mrg = float(raw_data.get('margin', guard.get('margin', 0.0)))
        mrg_lvl = float(raw_data.get('margin_level', guard.get('margin_level', 999.0)))

        self.lbl_acc_balance.setText(f"Egyenleg: <b>${bal:,.0f}</b>")
        self.lbl_acc_equity.setText(f"Tőke: <b>${eq:,.0f}</b>")
        mrg_color = "#da4453" if (0 < mrg_lvl < 150) else ("#f67400" if (0 < mrg_lvl < 250) else "#eff0f1")
        self.lbl_acc_margin.setText(f"Fedezet: <b>${mrg:,.0f}</b> (<span style='color:{mrg_color};font-weight:bold;'>{mrg_lvl:.0f}%</span>)")

        raw_types = raw_data.get('pos_types', [0])
        raw_prices = raw_data.get('pos_prices', [0.0])
        raw_profit = float(raw_data.get('pos_profit', 0.0))
        active_indices = [i for i, t in enumerate(raw_types) if t != 0]

        has_pos = (guard.get('has_open_trade', False) or bool(active_indices) or mrg > 0.0)
        safe_lots = guard.get('recommended_lots', 0.50) if guard else 0.50

        if has_pos:
            active_cnt = max(guard.get('active_tickets_count', 0), len(active_indices), 1 if mrg > 0 else 0)
            if active_indices:
                first_t = raw_types[active_indices[0]]
                first_p = raw_prices[active_indices[0]] if active_indices[0] < len(raw_prices) else current_price
                pos_dir = "BUY" if first_t == 1 else ("SELL" if first_t == -1 else "POZ")
                summary_str = f"{active_cnt} db {pos_dir} @ {first_p:.{self._decimals}f} | PnL: ${raw_profit:+.2f}"
            elif guard.get('trade_summaries'):
                summary_str = guard.get('trade_summaries')[0]
            else:
                summary_str = f"{active_cnt} db POZ | Fedezet: ${mrg:.0f} | PnL: ${raw_profit:+.2f}"

            tot_lots = max(guard.get('total_est_lots', 0.0), round(active_cnt * 0.01, 2))
            self.lbl_acc_exposure.setText(f"Kitettség: <b>{tot_lots:.2f} lot</b> ({active_cnt} db)")
            self.lbl_guardian_status.setText(f"🛡️ Pozíció Őr: KÖTÉS AKTÍV ({summary_str})")
            self.lbl_guardian_status.setStyleSheet("color: #48bb78; font-weight: bold; font-size: 12px;")
        else:
            self.lbl_acc_exposure.setText("Kitettség: <b>0.00 lot</b> (0 db)")
            self.lbl_guardian_status.setText(f"🛡️ Pozíció Őr: Nincs nyitott pozíció | Biztonságos Kelly: <b>{safe_lots:.2f} lot</b>")
            self.lbl_guardian_status.setStyleSheet("color: #27ae60; font-size: 12px; font-weight: bold;")
        self._update_header_trading_result(floating_pl=raw_profit)

    def _update_header_trading_result(self, floating_pl: Optional[float] = None, tel: Optional[dict] = None):
        """Frissíti a fejléc 2. sorában az élő lebegő P/L, session P/L, realizált bank és W/L statisztikát."""
        if not hasattr(self, "lbl_acc_result"):
            return
        if floating_pl is not None:
            self._last_header_float_pl = float(floating_pl)
        if tel is not None:
            self._last_header_tel = tel
        tel_d = getattr(self, "_last_header_tel", None) or {}
        tel_fresh = bool(tel_d and (time.time() - float(tel_d.get("timestamp", 0.0) or 0.0)) <= 30.0)
        flt = float(getattr(self, "_last_header_float_pl", 0.0) or 0.0)
        flt_col = "#4ade80" if flt >= 0.0 else "#f87171"
        if tel_fresh:
            sess_pl = float(tel_d.get("session_pl", 0.0) or 0.0)
            rbank = float(tel_d.get("realized_bank", 0.0) or 0.0)
            doc = ((tel_d.get("btc_fa_lgbm_mcts") or {}).get("doctrine") or {})
            iw = int(doc.get("ind_wins", 0) or 0)
            il = int(doc.get("ind_losses", 0) or 0)
            s_col = "#4ade80" if sess_pl >= 0.0 else "#f87171"
            b_col = "#4ade80" if rbank >= 0.0 else "#f87171"
            self.lbl_acc_result.setText(
                f"Lebegő:<b style='color:{flt_col};'>${flt:+.2f}</b> | "
                f"Sess:<b style='color:{s_col};'>${sess_pl:+.2f}</b> | "
                f"Bank:<b style='color:{b_col};'>${rbank:+.2f}</b> | "
                f"<b>{iw}W/{il}L</b>"
            )
        else:
            self.lbl_acc_result.setText(f"Lebegő:<b style='color:{flt_col};'>${flt:+.2f}</b> | Sess:<b>—</b> | Bank:<b>—</b>")

    def _update_fast_hmm(self, raw_data: dict, hmm_fallback: Optional[dict] = None):
        """Valós idejű HMM állapot-, rezsim- és anomália frissítő zéró késleltetéssel minden beérkező ticknél."""
        if not raw_data:
            return
        hmm = hmm_fallback or {}

        regime_name = str(raw_data.get('hmm_state_name') or hmm.get('regime', 'neutral')).upper()
        curr_state = raw_data.get('hmm_state') if raw_data.get('hmm_state', -1) not in (-1, None) else hmm.get('state_id', 0)
        h_conf = float(raw_data.get('hmm_confidence') if raw_data.get('hmm_confidence') is not None else hmm.get('confidence', 0.5))

        self.lbl_hmm_state.setText(f"HMM: <b>{regime_name}</b>")
        if 'BULL' in regime_name:
            self.lbl_hmm_state.setStyleSheet("background-color: #1b3a24; color: #00E676; padding: 1px 5px; border-radius: 3px; font-weight: bold; font-size: 10px;")
        elif 'BEAR' in regime_name:
            self.lbl_hmm_state.setStyleSheet("background-color: #4a1c1d; color: #FF1744; padding: 1px 5px; border-radius: 3px; font-weight: bold; font-size: 10px;")
        else:
            self.lbl_hmm_state.setStyleSheet("background-color: #31363b; color: #3daee9; padding: 1px 5px; border-radius: 3px; font-weight: bold; font-size: 10px;")

        # dq/dt dinamika & Alt állapot
        dq_speed = float(raw_data.get('hmm_dq_speed') if raw_data.get('hmm_dq_speed') is not None else hmm.get('dq_speed', 0.0))
        is_b = bool(raw_data.get('hmm_is_building') if raw_data.get('hmm_is_building') is not None else hmm.get('is_building', False))
        is_d = bool(raw_data.get('hmm_is_dissolving') if raw_data.get('hmm_is_dissolving') is not None else hmm.get('is_dissolving', False))
        is_i = bool(raw_data.get('hmm_is_interrupted') if raw_data.get('hmm_is_interrupted') is not None else hmm.get('is_interrupted', False))
        dq_tag = "⬆B Épül" if is_b else ("⬇D Bomlik" if is_d else ("⚠T Csapda!" if is_i else "· Stabil"))
        dq_col = "#00E676" if is_b else ("#f67400" if is_d else ("#FF1744" if is_i else "#3daee9"))
        self.lbl_hmm_dq.setText(f"dq:<b>{dq_speed:.2f}</b> <span style='color:{dq_col};font-weight:bold;'>{dq_tag}</span>")

        alt_name = str(raw_data.get('hmm_alt_name') or hmm.get('alt_name', '---'))
        alt_prob = float(raw_data.get('hmm_alt_prob') if raw_data.get('hmm_alt_prob') is not None else hmm.get('alt_prob', 0.0))
        self.lbl_hmm_alt.setText(f"Alt:<b>{alt_name[:6]}</b>({int(alt_prob*100)}%)")

        # ANOMÁLIA & CSAPDA DETEKTOR BADGE
        hmm_score = float(raw_data.get('hmm_score') if raw_data.get('hmm_score') is not None else hmm.get('score', 0.0))
        hmm_level = str(raw_data.get('hmm_level') or hmm.get('level', 'normal')).lower()
        anom_warn = raw_data.get('hmm_anomaly_warning') if raw_data.get('hmm_anomaly_warning') is not None else hmm.get('anomaly_warning')
        anom_crit = raw_data.get('hmm_anomaly_critical') if raw_data.get('hmm_anomaly_critical') is not None else hmm.get('anomaly_critical')
        anom_type = str(raw_data.get('hmm_type') or hmm.get('type', 'none'))
        type_labels = {
            'none': 'Normál',
            'manipulation': '🚨 Manipuláció',
            'trend_reversal': '🔄 Forduló',
            'unexplained': '❓ Hír/Ugrás'
        }
        type_str = type_labels.get(anom_type, anom_type)

        if hmm_level == 'critical' or (anom_crit is not None and hmm_score >= float(anom_crit)):
            self.lbl_anom_badge.setText(f"🔴 ANOM!({hmm_score:.2f})|{type_str}")
            self.lbl_anom_badge.setStyleSheet("background-color: #2b1719; color: #fca5a5; border: 1px solid #7a2b2f; padding: 1px 4px; border-radius: 3px; font-weight: bold; font-size: 9px;")
        elif hmm_level == 'warning' or (anom_warn is not None and hmm_score >= float(anom_warn)):
            self.lbl_anom_badge.setText(f"🟡 FIGY.({hmm_score:.2f})|{type_str}")
            self.lbl_anom_badge.setStyleSheet("background-color: #2e2114; color: #ffd54f; border: 1px solid #8c5b23; padding: 1px 4px; border-radius: 3px; font-weight: bold; font-size: 9px;")
        else:
            self.lbl_anom_badge.setText(f"🟢 NORMÁL({hmm_score:.2f})|{type_str}")
            self.lbl_anom_badge.setStyleSheet("background-color: #142319; color: #86efac; border: 1px solid #2d5e3c; padding: 1px 4px; border-radius: 3px; font-weight: bold; font-size: 9px;")

        rare_trans = bool(raw_data.get('hmm_rare_trans') if raw_data.get('hmm_rare_trans') is not None else hmm.get('rare_trans', hmm.get('rare', False)))
        if rare_trans:
            self.lbl_trap_badge.setText("🚨 RITKA ÁTMENET!")
            self.lbl_trap_badge.setStyleSheet("background-color: #3d1519; color: #fde8e8; border: 1px solid #b84040; padding: 1px 4px; border-radius: 3px; font-weight: bold; font-size: 9px;")
        elif is_i:
            self.lbl_trap_badge.setText("⚠️ MEGTÖRT (Stop!)")
            self.lbl_trap_badge.setStyleSheet("background-color: #3b2216; color: #ffb74d; border: 1px solid #b36224; padding: 1px 4px; border-radius: 3px; font-weight: bold; font-size: 9px;")
        elif alt_prob >= 0.30:
            self.lbl_trap_badge.setText(f"⚡ CSAPDA(Alt:{int(alt_prob*100)}%)")
            self.lbl_trap_badge.setStyleSheet("background-color: #302414; color: #ffe082; border: 1px solid #73531b; padding: 1px 4px; border-radius: 3px; font-weight: bold; font-size: 9px;")
        else:
            self.lbl_trap_badge.setText("🛡️ RENDEZETT")
            self.lbl_trap_badge.setStyleSheet("background-color: #121e29; color: #80deea; border: 1px solid #1f5060; padding: 1px 4px; border-radius: 3px; font-weight: bold; font-size: 9px;")

        # Hang- és vizuális riasztás kritikus anomália vagy manipuláció esetén
        is_crit_alert = (hmm_level == 'critical' or (anom_crit is not None and hmm_score >= float(anom_crit)) or is_i or rare_trans or alt_prob >= 0.30)
        if is_crit_alert:
            now_ts = time.time()
            if now_ts - getattr(self, '_last_alert_beep_ts', 0) > 4.0:
                self._last_alert_beep_ts = now_ts
                try:
                    QApplication.beep()
                except Exception:
                    pass
            self.card_hmm_anom.setStyleSheet(".QFrame { background-color: #1e1315; border: 1.5px solid #b84040; border-radius: 6px; }")
        else:
            self.card_hmm_anom.setStyleSheet("")

        # MEGLEPETÉS (S), KL, ENTRÓPIA (H), LL FIT, TRANS ÉS OSC SIMASÁG SÁVOK
        surprise = float(raw_data.get('hmm_surprise') if raw_data.get('hmm_surprise') is not None else hmm.get('surprise', 0.0))
        s_w = float(raw_data.get('hmm_s_warning') if raw_data.get('hmm_s_warning') is not None else hmm.get('s_warning', 0.54))
        s_c = float(raw_data.get('hmm_s_critical') if raw_data.get('hmm_s_critical') is not None else hmm.get('s_critical', 1.08))
        s_pct = int(min(100, max(0, (surprise / max(s_c, 0.01)) * 100)))
        if surprise >= 0.001:
            s_str = f"{surprise:.3f}"
        elif surprise > 0.0:
            s_str = f"{surprise:.4f}"
        else:
            s_str = "0.000"

        if surprise >= s_c:
            self.bar_hmm_surprise.setValue(max(20, s_pct))
            self.bar_hmm_surprise.setFormat(f"S: {s_str} 🔴")
            self.bar_hmm_surprise.setStyleSheet("QProgressBar { background-color: #2b1618; border: 1px solid #b84040; border-radius: 3px; text-align: center; color: #ffffff; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #b84040; }")
        elif surprise >= s_w:
            self.bar_hmm_surprise.setValue(max(20, s_pct))
            self.bar_hmm_surprise.setFormat(f"S: {s_str} 🟡")
            self.bar_hmm_surprise.setStyleSheet("QProgressBar { background-color: #2b2014; border: 1px solid #d4882c; border-radius: 3px; text-align: center; color: #ffffff; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #d4882c; }")
        else:
            gauge_val = max(15, min(40, int(round((surprise / max(s_w, 0.001)) * 25 + 15))))
            self.bar_hmm_surprise.setValue(gauge_val)
            self.bar_hmm_surprise.setFormat(f"S: {s_str} ✅")
            self.bar_hmm_surprise.setStyleSheet("QProgressBar { background-color: #122419; border: 1px solid #2d7a46; border-radius: 3px; text-align: center; color: #ffffff; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #389b5c; }")
        self.bar_hmm_surprise.setToolTip(f"Meglepetés Index S = {surprise:.6f} | WARN: {s_w:.3f} | CRIT: {s_c:.3f}")

        kl = float(raw_data.get('hmm_kl') if raw_data.get('hmm_kl') is not None else hmm.get('kl', 0.0))
        kl_w = float(raw_data.get('hmm_kl_warning') if raw_data.get('hmm_kl_warning') is not None else hmm.get('kl_warning', 1.78))
        kl_c = float(raw_data.get('hmm_kl_critical') if raw_data.get('hmm_kl_critical') is not None else hmm.get('kl_critical', 2.67))
        kl_pct = int(min(100, max(0, round((kl / max(kl_c, 0.01)) * 100))))
        self.bar_hmm_kl.setValue(max(15, kl_pct))
        if kl >= kl_c:
            self.bar_hmm_kl.setFormat(f"KL: {kl:.2f} ({kl_pct}%) 🔴")
            self.bar_hmm_kl.setStyleSheet("QProgressBar { background-color: #2b1618; border: 1px solid #b84040; border-radius: 3px; text-align: center; color: #ffffff; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #b84040; }")
        elif kl >= kl_w:
            self.bar_hmm_kl.setFormat(f"KL: {kl:.2f} ({kl_pct}%) 🟡")
            self.bar_hmm_kl.setStyleSheet("QProgressBar { background-color: #2b2014; border: 1px solid #d4882c; border-radius: 3px; text-align: center; color: #ffffff; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #d4882c; }")
        else:
            self.bar_hmm_kl.setFormat(f"KL: {kl:.2f} ({kl_pct}%)")
            self.bar_hmm_kl.setStyleSheet("QProgressBar { background-color: #10242e; border: 1px solid #208098; border-radius: 3px; text-align: center; color: #ffffff; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #2b8296; }")
        self.bar_hmm_kl.setToolTip(f"KL Divergencia = {kl:.3f} ({kl_pct}% a stacionárius szinthez képest, Krit: {kl_c:.2f})")

        ent = float(raw_data.get('hmm_entropy_norm') if raw_data.get('hmm_entropy_norm') is not None else hmm.get('entropy_norm', 0.0))
        h_w = float(raw_data.get('hmm_h_warning') if raw_data.get('hmm_h_warning') is not None else hmm.get('h_warning', 0.70))
        ent_pct = int(min(100, max(0, round(ent * 100))))
        ent_str = f"{ent*100:.1f}%" if ent >= 0.005 else (f"{ent*100:.2f}%" if ent > 0 else "0.0%")
        if ent >= h_w:
            self.bar_hmm_entropy.setValue(max(15, ent_pct))
            self.bar_hmm_entropy.setFormat(f"H: {ent_str} ⚠")
            self.bar_hmm_entropy.setStyleSheet("QProgressBar { background-color: #2b1618; border: 1px solid #b84040; border-radius: 3px; text-align: center; color: #ffffff; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #b84040; }")
        elif ent >= 0.40:
            self.bar_hmm_entropy.setValue(max(15, ent_pct))
            self.bar_hmm_entropy.setFormat(f"H: {ent_str} 🟡")
            self.bar_hmm_entropy.setStyleSheet("QProgressBar { background-color: #2b2014; border: 1px solid #d4882c; border-radius: 3px; text-align: center; color: #ffffff; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #d4882c; }")
        else:
            self.bar_hmm_entropy.setValue(max(15, ent_pct))
            self.bar_hmm_entropy.setFormat(f"H: {ent_str} ✅")
            self.bar_hmm_entropy.setStyleSheet("QProgressBar { background-color: #122419; border: 1px solid #2d7a46; border-radius: 3px; text-align: center; color: #ffffff; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #389b5c; }")
        self.bar_hmm_entropy.setToolTip(f"Normalizált Entrópia: {ent*100:.2f}% (Bizonytalanság, WARN küszöb: {h_w*100:.0f}%)")

        # SCORE ÉS HMM KOMPONENSEK (LL, Trans, Osc)
        s_ll = float(raw_data.get('hmm_score_ll') if raw_data.get('hmm_score_ll') is not None else hmm.get('score_ll', 0.0))
        s_tr = float(raw_data.get('hmm_score_trans') if raw_data.get('hmm_score_trans') is not None else hmm.get('score_trans', 0.0))
        s_osc = float(raw_data.get('hmm_score_osc') if raw_data.get('hmm_score_osc') is not None else hmm.get('score_osc', 0.0))
        h_ll = float(raw_data.get('hmm_ll') if raw_data.get('hmm_ll') is not None else hmm.get('logl', 0.0))
        trans_prob = float(raw_data.get('hmm_transition_prob') if raw_data.get('hmm_transition_prob') is not None else hmm.get('transition_prob', 0.90))

        w_ll = float(raw_data.get('hmm_w_ll') if raw_data.get('hmm_w_ll') is not None else hmm.get('w_ll', 0.35))
        w_tr = float(raw_data.get('hmm_w_trans') if raw_data.get('hmm_w_trans') is not None else hmm.get('w_trans', 0.30))
        w_osc = float(raw_data.get('hmm_w_osc') if raw_data.get('hmm_w_osc') is not None else hmm.get('w_osc', 0.35))
        ll_c = s_ll * w_ll
        tr_c = s_tr * w_tr
        osc_c = s_osc * w_osc
        tot_c = ll_c + tr_c + osc_c

        # LL sáv: Valós Log-Likelihood minta illeszkedés + Anomália (instrument-adaptív skála)
        ll_quality = max(0.05, min(1.0, (h_ll - (-650.0)) / ((-100.0) - (-650.0))))
        ll_pct = int(min(100, max(0, round(ll_quality * 100))))
        if s_ll > 0.3:
            self.bar_anom_ll.setValue(max(15, int(min(100, s_ll * 100))))
            self.bar_anom_ll.setFormat(f"LL! {s_ll:.2f}")
            self.bar_anom_ll.setStyleSheet("QProgressBar { background-color: #2b1618; border: 1px solid #b84040; border-radius: 3px; text-align: center; color: #ffffff; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #b84040; }")
        else:
            self.bar_anom_ll.setValue(max(15, ll_pct))
            self.bar_anom_ll.setFormat(f"LL: {h_ll:.0f} ({ll_pct}%)")
            self.bar_anom_ll.setStyleSheet("QProgressBar { background-color: #122419; border: 1px solid #2d7a46; border-radius: 3px; text-align: center; color: #ffffff; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #389b5c; }")
        self.bar_anom_ll.setToolTip(f"Log-Likelihood: {h_ll:.1f} (Minta Illeszkedés: {ll_pct}%, Anomália score: {s_ll:.2f})")

        # Trans sáv: Állapot stabilitás (TransProb persistence A_ii)
        tr_pct = int(min(100, max(0, round(trans_prob * 100))))
        if s_tr > 0.3:
            self.bar_anom_trans.setValue(max(15, int(min(100, s_tr * 100))))
            self.bar_anom_trans.setFormat(f"Tr! {s_tr:.2f}")
            self.bar_anom_trans.setStyleSheet("QProgressBar { background-color: #2b1618; border: 1px solid #b84040; border-radius: 3px; text-align: center; color: #ffffff; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #b84040; }")
        else:
            self.bar_anom_trans.setValue(max(15, tr_pct))
            self.bar_anom_trans.setFormat(f"A_ii: {tr_pct}%")
            self.bar_anom_trans.setStyleSheet("QProgressBar { background-color: #10242e; border: 1px solid #208098; border-radius: 3px; text-align: center; color: #ffffff; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #2b8296; }")
        self.bar_anom_trans.setToolTip(f"Transition Stabilitás A_ii = {tr_pct}% (Ritka ugrás score: {s_tr:.2f})")

        # Osc sáv: Process simaság / Choppy oszcilláció
        osc_smooth_pct = int(min(100, max(0, round((1.0 - s_osc) * 100))))
        if s_osc > 0.3:
            self.bar_anom_osc.setValue(max(15, int(min(100, s_osc * 100))))
            self.bar_anom_osc.setFormat(f"Osc! {s_osc:.2f}")
            self.bar_anom_osc.setStyleSheet("QProgressBar { background-color: #2b1618; border: 1px solid #b84040; border-radius: 3px; text-align: center; color: #ffffff; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #b84040; }")
        else:
            self.bar_anom_osc.setValue(max(15, osc_smooth_pct))
            self.bar_anom_osc.setFormat(f"Sim: {osc_smooth_pct}%")
            self.bar_anom_osc.setStyleSheet("QProgressBar { background-color: #241830; border: 1px solid #7c4bb5; border-radius: 3px; text-align: center; color: #ffffff; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #9c5cdb; }")
        self.bar_anom_osc.setToolTip(f"Process Simaság: {osc_smooth_pct}% (Oszcilláció score: {s_osc:.2f})")

        dom_item = max([('LL', ll_c, '#389b5c', 'Szokatlan árfolyamugrás / Híresemény hatás'),
                        ('Trans', tr_c, '#2b8296', 'Strukturális rezsimugrás történik'),
                        ('Osc', osc_c, '#ad5a47', 'Choppy rángatás — Intézményi Stop-vadászat!')],
                       key=lambda x: x[1])
        if tot_c > 0.05:
            self.lbl_anom_dominant.setText(f"Domináns tényező: <b style='color:{dom_item[2]};'>{dom_item[0]}</b> — {dom_item[3]}")
        else:
            self.lbl_anom_dominant.setText("Domináns tényező: <b style='color:#389b5c;'>Tiszta</b> — Nincs szignifikáns zavaró anomália")

        # 6-ÁLLAPOTÚ POSTERIOR SÁV FRISSÍTÉSE
        post_gamma = raw_data.get('hmm_posterior') or hmm.get('posterior', [])
        state_order = raw_data.get('hmm_state_order') or hmm.get('state_order', [5, 0, 3, 2, 4, 1])
        if not post_gamma or len(post_gamma) != 6:
            post_gamma = [1/6] * 6
            if curr_state is not None and 0 <= curr_state < 6:
                post_gamma = [0.08] * 6
                post_gamma[curr_state] = max(0.40, h_conf)
                rem = (1.0 - post_gamma[curr_state]) / 5.0
                for idx in range(6):
                    if idx != curr_state:
                        post_gamma[idx] = rem
        self.bar_posterior.set_data(post_gamma, curr_state, state_order=state_order)

        # HMM Fő Konfidencia Sáv
        if post_gamma and len(post_gamma) == 6 and state_order and len(state_order) == 6:
            so = state_order
            # so[0]=bear, so[1]=mild_bear, so[2]=flat_down, so[3]=flat_up, so[4]=mild_bull, so[5]=bull
            p_s_raw = float(post_gamma[so[0]] + post_gamma[so[1]] + 0.35 * post_gamma[so[2]])
            p_l_raw = float(post_gamma[so[5]] + post_gamma[so[4]] + 0.35 * post_gamma[so[3]])
            p_s_hmm = max(0.04, min(0.96, p_s_raw))
            p_l_hmm = max(0.04, min(0.96, p_l_raw))
            p_n_hmm = max(0.0, 1.0 - (p_s_hmm + p_l_hmm))
        else:
            p_l_hmm = h_conf if 'BULL' in regime_name else (0.20 if 'BEAR' in regime_name else 0.33)
            p_s_hmm = h_conf if 'BEAR' in regime_name else (0.20 if 'BULL' in regime_name else 0.33)
            p_n_hmm = max(0.0, 1.0 - (p_l_hmm + p_s_hmm))

        if 'BULL' in regime_name:
            badge_regime = 'M-BULL' if 'MILD' in regime_name else 'BULL'
        elif 'BEAR' in regime_name:
            badge_regime = 'M-BEAR' if 'MILD' in regime_name else 'BEAR'
        elif 'FLAT' in regime_name:
            badge_regime = 'FLAT-U' if 'UP' in regime_name else 'FLAT-D'
        else:
            badge_regime = regime_name[:6]

        self.row_hmm_conf.update_values(badge_regime, int(h_conf*100), p_l_hmm, p_s_hmm, p_n_hmm, f"{int(h_conf*100)}%", threshold=0.50)

        # HMM Rich Paraméterek & Taktika
        r1 = float(raw_data.get('hmm_ret_1') if raw_data.get('hmm_ret_1') is not None else hmm.get('r1', 0.0))
        dur = float(raw_data.get('hmm_duration') if raw_data.get('hmm_duration') is not None else hmm.get('duration', 0.0))
        vol = float(raw_data.get('hmm_vol') if raw_data.get('hmm_vol') is not None else hmm.get('vol', 0.0))
        tr_str = float(raw_data.get('hmm_trend_str') if raw_data.get('hmm_trend_str') is not None else hmm.get('trend_str', 0.0))
        self.lbl_hmm_r1.setText(f"E[r1]:<b>{r1:+.3f}</b> | Tartam:<b>{dur:.1f}b</b>")
        self.lbl_hmm_stats_extra.setText(f"Erő:<b>{tr_str:.2f}</b> | Vol:<b>{vol:.1f}σ</b> | LL:<b>{h_ll:.0f}</b>")

        _is_btc_cmd = bool(self.profile.get("has_deep_l2_commander"))
        _hmm_truth_adv = (
            resolve_btc_hmm_truth(self._get_cached_btc_tel()) if _is_btc_cmd else {"actual_blocked": True}
        )
        if rare_trans:
            if _is_btc_cmd and not _hmm_truth_adv.get("actual_blocked"):
                tactic = "🟡 HMM FIGYELMEZTETÉS (info): ritka átmenet — a BTC Parancsnok csak közvetlen ellen-sokknál fékez!"
            else:
                tactic = "🚨 RITKA ÁTMENET DETEKTÁLVA! Intézményi likviditási csapda veszély — Új pozíció tiltott!"
        elif is_i:
            if _is_btc_cmd and not _hmm_truth_adv.get("actual_blocked"):
                tactic = "🟡 MEGTÖRT REZSIM (info): helyi rántás gyanú — a BTC Parancsnok nincs letiltva!"
            else:
                tactic = "⚠️ MEGTÖRT REZSIM! Hirtelen ellenirányú rántás (Trap) — Zárd a veszélyeztetett skalpokat!"
        elif 'BULL' in regime_name and is_b:
            tactic = "🟢 Erős felépülő trend — Vételi momentum követése ajánlott."
        elif 'BEAR' in regime_name and is_b:
            tactic = "🔴 Erős letörési trend — Eladási nyomás követése ajánlott."
        elif is_d:
            tactic = "🟡 Rezsim felbomlás alatt — Szűkítsd a stopokat, profitrealizálás javasolt."
        elif ent >= h_w:
            tactic = "⚪ Magas entrópiájú zajpiac — Ne kereskedj irányt, várd meg a konszolidációt."
        else:
            tactic = "⚪ Stabil oldalazás — Csak szigorú támasz-ellenállás sávban skalpolj."
        self.lbl_hmm_tactic.setText(f"Ajánlott taktika: <i>{tactic}</i>")
        if hasattr(self, "lbl_hmm_analysis"):
            if rare_trans or is_i or hmm_level == "critical":
                if _is_btc_cmd and not _hmm_truth_adv.get("actual_blocked"):
                    terrain_s = "<b style='color:#fde047;'>🟡 HMM FIGYELMEZTETÉS (info):</b> helyi sokk/csapda gyanú — BTC Parancsnok nincs tiltva"
                else:
                    terrain_s = "<b style='color:#fca5a5;'>🔴 VÉSZFÉK (AKTÍV):</b> sokk/csapda gyanú, támadás tiltott"
            elif ent >= h_w or s_osc > 0.30 or "FLAT" in regime_name:
                terrain_s = "<b style='color:#fcd34d;'>🟡 Sávos / Óvatos:</b> gyenge él, szűk célár"
            else:
                terrain_s = "<b style='color:#4ade80;'>🟢 Tiszta trend-terep:</b> rajtaütés támogatott"
            dwell_txt = "hosszú fázis" if tr_pct >= 75 else ("közepes" if tr_pct >= 55 else "rövid/gyors")
            self.lbl_hmm_analysis.setText(
                f"• <b>Stabilitás:</b> A_ii=<b>{tr_pct}%</b> ({dwell_txt}) | Tartam:<b>{dur:.1f}b</b><br>"
                f"• <b>Piaci klíma:</b> Vol=<b>{vol:.1f}σ</b> | Entrópia H=<b>{ent*100:.0f}%</b> | Sim=<b>{osc_smooth_pct}%</b><br>"
                f"• <b>Rajtaütés-terep:</b> {terrain_s}"
            )

    def _get_cached_btc_tel(self) -> Optional[dict]:
        tel = getattr(self, "_last_btc_tel", None)
        if tel is not None:
            return tel
        for p in (
            "/data/LGBM_copilot/state/copilot_telemetry_BTCUSD.json",
            "/data/LGBM_copilot/state/copilot_telemetry.json",
        ):
            if os.path.exists(p):
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        tel = json.load(f)
                    self._last_btc_tel = tel
                    return tel
                except Exception:
                    continue
        return None

    def _apply_veto_banner(self, vetoes: list):
        self._last_vetoes = list(vetoes or [])
        if self.profile.get("has_deep_l2_commander"):
            hmm_truth = resolve_btc_hmm_truth(self._get_cached_btc_tel())
            if hmm_truth.get("actual_blocked"):
                self.frame_veto.setStyleSheet("#frame_veto { background-color: #2b1618; border: 1.5px solid #b84040; border-radius: 4px; }")
                self.lbl_veto_text.setText(f"🔴 PARANCSNOK FÉK: {hmm_truth['actual_reason']}")
                self.lbl_veto_text.setStyleSheet("font-weight: bold; font-size: 11px; color: #fca5a5; background: transparent;")
            elif self._last_vetoes or hmm_truth.get("advisory_warn"):
                short_v = "; ".join(self._last_vetoes) if self._last_vetoes else hmm_truth.get("advisory_reason", "HMM")
                self.frame_veto.setStyleSheet("#frame_veto { background-color: #2b2112; border: 1.5px solid #b36224; border-radius: 4px; }")
                self.lbl_veto_text.setText(f"🟡 RADAR FIGY. (BTC NEM TILTOTT): {short_v}")
                self.lbl_veto_text.setStyleSheet("font-weight: bold; font-size: 11px; color: #fde047; background: transparent;")
            else:
                self.frame_veto.setStyleSheet("#frame_veto { background-color: #142319; border: 1.5px solid #389b5c; border-radius: 4px; }")
                self.lbl_veto_text.setText("🟢 PARANCSNOK: KERESKEDHETŐ")
                self.lbl_veto_text.setStyleSheet("font-weight: bold; font-size: 11px; color: #86efac; background: transparent;")
            return
        if self._last_vetoes:
            self.frame_veto.setStyleSheet("#frame_veto { background-color: #2b1618; border: 1.5px solid #b84040; border-radius: 4px; }")
            self.lbl_veto_text.setText(f"🔴 VÉTÓ: {'; '.join(self._last_vetoes)}")
            self.lbl_veto_text.setStyleSheet("font-weight: bold; font-size: 11px; color: #fca5a5; background: transparent;")
        else:
            self.frame_veto.setStyleSheet("#frame_veto { background-color: #142319; border: 1.5px solid #389b5c; border-radius: 4px; }")
            self.lbl_veto_text.setText("🟢 VÉTÓ: PIAC KERESKEDHETŐ")
            self.lbl_veto_text.setStyleSheet("font-weight: bold; font-size: 11px; color: #86efac; background: transparent;")

    def _update_display(self, res: dict, current_price: float = 0.0, raw_data: Optional[dict] = None):
        if raw_data is None:
            raw_data = self._last_raw_data

        guard = res.get('guardian', {})
        self._update_fast_account(raw_data, current_price=current_price, guard=guard)

        # Vétó sáv (egységesített: BTC-nél csak valódi Parancsnok féknél piros)
        self._apply_veto_banner(res.get('vetoes', []))

        # ----------------------------------------------------------------------
        # 1. BAL OSZLOP: HMM Frissítés
        # ----------------------------------------------------------------------
        hmm = res.get('hmm_regime', {})
        regime_name = str(raw_data.get('hmm_state_name') or hmm.get('regime', 'neutral')).upper()
        is_b = bool(raw_data.get('hmm_is_building') if raw_data.get('hmm_is_building') is not None else hmm.get('is_building', False))
        is_d = bool(raw_data.get('hmm_is_dissolving') if raw_data.get('hmm_is_dissolving') is not None else hmm.get('is_dissolving', False))
        is_i = bool(raw_data.get('hmm_is_interrupted') if raw_data.get('hmm_is_interrupted') is not None else hmm.get('is_interrupted', False))
        self._update_fast_hmm(raw_data, hmm_fallback=hmm)

        # HMM Markov Horizontok (5m, 10m, 15m)
        horiz = res.get('horizons', {})
        h_5m = horiz.get('5m', {})
        self.row_hmm_5m.update_values(h_5m.get('recommendation', 'CHOP'), int(max(h_5m.get('p_long', 0.33), h_5m.get('p_short', 0.33))*100), h_5m.get('p_long', 0.33), h_5m.get('p_short', 0.33), h_5m.get('p_chop', 0.34), "T+5m", threshold=0.40)

        h_10m = horiz.get('10m', {})
        self.row_hmm_10m.update_values(h_10m.get('recommendation', 'CHOP'), int(max(h_10m.get('p_long', 0.33), h_10m.get('p_short', 0.33))*100), h_10m.get('p_long', 0.33), h_10m.get('p_short', 0.33), h_10m.get('p_chop', 0.34), "T+10m", threshold=0.40)

        h_15m = horiz.get('15m', {})
        self.row_hmm_15m.update_values(h_15m.get('recommendation', 'CHOP'), int(max(h_15m.get('p_long', 0.33), h_15m.get('p_short', 0.33))*100), h_15m.get('p_long', 0.33), h_15m.get('p_short', 0.33), h_15m.get('p_chop', 0.34), "T+15m", threshold=0.40)

        # ----------------------------------------------------------------------
        # 2. JOBB OSZLOP: TRA-TCN 5 Idősík + Konfluencia Frissítés
        # ----------------------------------------------------------------------
        tra = res.get('tra_tcn_mtf', {})
        tfs = tra.get('timeframes', {})
        conf_data = tra.get('confluence', {})

        tf_widgets = [
            (self.tf_keys[0], self.row_tcn_1),
            (self.tf_keys[1], self.row_tcn_2),
            (self.tf_keys[2], self.row_tcn_3),
            (self.tf_keys[3], self.row_tcn_4),
            (self.tf_keys[4], self.row_tcn_5)
        ]

        active_pt = None
        active_sl = None

        for tf_key, row_w in tf_widgets:
            td = tfs.get(tf_key, {})
            sig = td.get('signal', 'HOLD')
            conf_val = td.get('conf', 0)
            p_l = td.get('p_long', 0.0)
            p_s = td.get('p_short', 0.0)
            p_n = td.get('p_neutral', 1.0)
            pf = td.get('oos_pf', 1.0)
            th = td.get('threshold', 0.36)

            tag_extra = "Makró" if tf_key == "15m" else f"PF:{pf:.2f}x"
            row_w.update_values(sig, conf_val, p_l, p_s, p_n, f"{tag_extra}|Th:{th}", threshold=th)
            if active_pt is None and sig in ('LONG', 'SHORT'):
                active_pt = td.get('pt_price')
                active_sl = td.get('sl_price')

        # MTF Konfluencia Sáv (Élénkítő és szürkítő színekkel)
        conf_dir = conf_data.get('direction', 'HOLD')
        conf_score = conf_data.get('score', 0)
        conf_badge = conf_data.get('badge', '⚪ VÁRAKOZÁS...')
        p_l_w = conf_data.get('p_long_weighted', 0.0)
        p_s_w = conf_data.get('p_short_weighted', 0.0)

        self.lbl_confluence_badge.setText(conf_badge)
        self.lbl_confluence_votes.setText(conf_data.get('agreement', '0L | 0S'))

        if "LONG" in conf_dir:
            self.bar_confluence.setStyleSheet(
                "QProgressBar { background-color: #122017; border: 1.5px solid #389b5c; border-radius: 3px; text-align: center; color: #e2f5ea; font-size: 10px; font-weight: bold; } "
                "QProgressBar::chunk { background-color: #389b5c; border-radius: 2px; }"
            )
            self.bar_confluence.setValue(conf_score)
            self.bar_confluence.setFormat(f"{conf_badge} — L:{int(p_l_w*100)}% | S:{int(p_s_w*100)}%")
        elif "SHORT" in conf_dir:
            self.bar_confluence.setStyleSheet(
                "QProgressBar { background-color: #261416; border: 1.5px solid #b84040; border-radius: 3px; text-align: center; color: #fde8e8; font-size: 10px; font-weight: bold; } "
                "QProgressBar::chunk { background-color: #b84040; border-radius: 2px; }"
            )
            self.bar_confluence.setValue(conf_score)
            self.bar_confluence.setFormat(f"{conf_badge} — L:{int(p_l_w*100)}% | S:{int(p_s_w*100)}%")
        else:
            self.bar_confluence.setStyleSheet(
                "QProgressBar { background-color: #1a1d21; border: 1px solid #4a525d; border-radius: 3px; text-align: center; color: #bdc3c7; font-size: 10px; font-weight: bold; } "
                "QProgressBar::chunk { background-color: #4a525d; border-radius: 2px; }"
            )
            self.bar_confluence.setValue(conf_score)
            self.bar_confluence.setFormat(f"⚪ SEMLEGES / CHOP ({conf_score}%) — L:{int(p_l_w*100)}% | S:{int(p_s_w*100)}%")

        # ----------------------------------------------------------------------
        # 2.5. 3. OSZLOP: CSARTELEMZŐ MTF PREDIKTOR FRISSÍTÉS
        # ----------------------------------------------------------------------
        cp = res.get('chart_predictor_mtf', {})
        cp_tfs = cp.get('timeframes', {})
        cp_conf = cp.get('confluence', {})
        cp_widgets = [
            ("1m", self.row_cp_1),
            ("2m", self.row_cp_2),
            ("3m", self.row_cp_3),
            ("5m", self.row_cp_4),
            ("15m", self.row_cp_5),
        ]
        for tf_key, row_w in cp_widgets:
            td = cp_tfs.get(tf_key, {})
            sig = td.get('signal', 'HOLD')
            conf_val = td.get('conf', 0)
            p_l = td.get('p_long', 0.33)
            p_s = td.get('p_short', 0.33)
            p_n = td.get('p_neutral', 0.34)
            th = td.get('threshold', 0.42)
            tags = td.get('tags', 'SMC')
            row_w.update_values(sig, conf_val, p_l, p_s, p_n, f"{tags}", threshold=th)

        cp_dir = cp_conf.get('direction', 'HOLD')
        cp_score = cp_conf.get('score', 0)
        cp_badge = cp_conf.get('badge', '⚪ VÁRAKOZÁS...')
        cp_pl_w = cp_conf.get('p_long_weighted', 0.0)
        cp_ps_w = cp_conf.get('p_short_weighted', 0.0)
        self.lbl_cp_confluence_badge.setText(cp_badge)
        self.lbl_cp_confluence_votes.setText(cp_conf.get('agreement', '0L | 0S | 0H'))
        if "LONG" in cp_dir:
            self.bar_cp_confluence.setStyleSheet(
                "QProgressBar { background-color: #122017; border: 1.5px solid #389b5c; border-radius: 3px; text-align: center; color: #e2f5ea; font-size: 10px; font-weight: bold; } "
                "QProgressBar::chunk { background-color: #389b5c; border-radius: 2px; }"
            )
            self.bar_cp_confluence.setValue(cp_score)
            self.bar_cp_confluence.setFormat(f"{cp_badge} — L:{int(cp_pl_w*100)}% | S:{int(cp_ps_w*100)}%")
        elif "SHORT" in cp_dir:
            self.bar_cp_confluence.setStyleSheet(
                "QProgressBar { background-color: #261416; border: 1.5px solid #b84040; border-radius: 3px; text-align: center; color: #fde8e8; font-size: 10px; font-weight: bold; } "
                "QProgressBar::chunk { background-color: #b84040; border-radius: 2px; }"
            )
            self.bar_cp_confluence.setValue(cp_score)
            self.bar_cp_confluence.setFormat(f"{cp_badge} — L:{int(cp_pl_w*100)}% | S:{int(cp_ps_w*100)}%")
        else:
            self.bar_cp_confluence.setStyleSheet(
                "QProgressBar { background-color: #1a1d21; border: 1px solid #4a525d; border-radius: 3px; text-align: center; color: #bdc3c7; font-size: 10px; font-weight: bold; } "
                "QProgressBar::chunk { background-color: #4a525d; border-radius: 2px; }"
            )
            self.bar_cp_confluence.setValue(cp_score)
            self.bar_cp_confluence.setFormat(f"⚪ SEMLEGES ({cp_score}%) — L:{int(cp_pl_w*100)}% | S:{int(cp_ps_w*100)}%")

        # TRA-TCN & Csartelemző Összhang értékelése
        tcn_is_long = "LONG" in conf_dir
        tcn_is_short = "SHORT" in conf_dir
        cp_is_long = "LONG" in cp_dir
        cp_is_short = "SHORT" in cp_dir
        smc_ctx = cp_conf.get('smc_context', 'SMC')
        lat_ms = cp.get('latency_ms', 0.0)
        if (tcn_is_long and cp_is_long) or (tcn_is_short and cp_is_short):
            dir_txt = "LONG" if tcn_is_long else "SHORT"
            self.lbl_cp_sync_badge.setText(f"✅ EGYEZÉS ({dir_txt})")
            self.lbl_cp_sync_badge.setStyleSheet("background-color: #163020; color: #00E676; border: 1px solid #389b5c; padding: 1px 6px; border-radius: 3px; font-weight: bold; font-size: 9px;")
            self.lbl_cp_sync_desc.setText(f"TRA-TCN + Meta MTF {dir_txt} ({smc_ctx} | {lat_ms}ms).")
        elif (tcn_is_long and cp_is_short) or (tcn_is_short and cp_is_long):
            self.lbl_cp_sync_badge.setText("⚠️ KONFLIKTUS")
            self.lbl_cp_sync_badge.setStyleSheet("background-color: #3a1a1a; color: #ff6b6b; border: 1px solid #b84040; padding: 1px 6px; border-radius: 3px; font-weight: bold; font-size: 9px;")
            self.lbl_cp_sync_desc.setText(f"Ellentétes jelzés! TRA-TCN={conf_dir} vs Meta={cp_dir} ({smc_ctx}).")
        else:
            self.lbl_cp_sync_badge.setText("⚪ KIEGÉSZÍTŐ")
            self.lbl_cp_sync_badge.setStyleSheet("background-color: #232629; color: #bdc3c7; border: 1px solid #4d545b; padding: 1px 6px; border-radius: 3px; font-weight: bold; font-size: 9px;")
            self.lbl_cp_sync_desc.setText(f"SMC: {smc_ctx} | TRA-TCN: {conf_dir} | Meta: {cp_dir} ({lat_ms}ms).")

        if cp.get('brief_html') and hasattr(self, 'lbl_qwen_brief'):
            self.lbl_qwen_brief.setText(cp['brief_html'])

        # 1. oszlop Makro vs Mikro Kontraszt frissítése
        self._last_tcn_conf_dir = conf_dir
        if hasattr(self, 'lbl_hmm_micro_contrast'):
            c_txt, c_col = format_hmm_micro_contrast(regime_name, conf_dir, cp_dir)
            self.lbl_hmm_micro_contrast.setText(c_txt)
            self.lbl_hmm_micro_contrast.setStyleSheet(
                f"color: {c_col}; font-size: 10px; font-weight: bold; background-color: #161b22; "
                "border: 1px solid #2d333b; border-radius: 3px; padding: 1px 4px;"
            )
        self._update_tcn_dom_sync_label()

        # TRA-TCN Okosságok Doboz frissítés (Hierarchikus és Reszponzív Szinergia)
        res_1m = tfs.get('1m', {})
        res_2m = tfs.get('2m', {})
        res_3m = tfs.get('3m', {})
        res_5m = tfs.get('5m', {})
        sig_1m = res_1m.get('signal', 'HOLD')
        sig_2m = res_2m.get('signal', 'HOLD')
        sig_3m = res_3m.get('signal', 'HOLD')
        sig_5m = res_5m.get('signal', 'HOLD')

        p_l_5m = res_5m.get('p_long', 0.33)
        p_s_5m = res_5m.get('p_short', 0.33)
        p_l_3m = res_3m.get('p_long', 0.33)
        p_s_3m = res_3m.get('p_short', 0.33)
        p_l_1m = res_1m.get('p_long', 0.33)
        p_s_1m = res_1m.get('p_short', 0.33)

        _sym_tag = self.profile["short_label"]
        if sig_5m == 'LONG' and sig_3m == 'LONG':
            self.lbl_syn_badge.setText(f"💎 {_sym_tag} LONG SZINERGIA")
            self.lbl_syn_badge.setStyleSheet("background-color: #142a1b; color: #86efac; border: 1.5px solid #389b5c; padding: 2px 8px; border-radius: 4px; font-weight: bold; font-size: 11px;")
            self.lbl_syn_desc.setText(f"✅ <b>5M Trend ({int(p_l_5m*100)}%) ÉS 3M Swing ({int(p_l_3m*100)}%) egybehangzó LONG!</b> Erős matematikai él. 1M/2M belépés megerősítve.")
        elif sig_5m == 'SHORT' and sig_3m == 'SHORT':
            self.lbl_syn_badge.setText(f"💎 {_sym_tag} SHORT SZINERGIA")
            self.lbl_syn_badge.setStyleSheet("background-color: #2e1619; color: #fca5a5; border: 1.5px solid #b84040; padding: 2px 8px; border-radius: 4px; font-weight: bold; font-size: 11px;")
            self.lbl_syn_desc.setText(f"✅ <b>5M Trend ({int(p_s_5m*100)}%) ÉS 3M Swing ({int(p_s_3m*100)}%) egybehangzó SHORT!</b> Erős matematikai él. 1M/2M letörés megerősítve.")
        elif sig_1m == 'LONG' and sig_2m == 'LONG' and sig_5m != 'SHORT':
            self.lbl_syn_badge.setText("⚡ GYORS SKALP LENDÜLET LONG")
            self.lbl_syn_badge.setStyleSheet("background-color: #163321; color: #a7f3d0; border: 1.5px solid #10b981; padding: 2px 8px; border-radius: 4px; font-weight: bold; font-size: 11px;")
            self.lbl_syn_desc.setText(f"⚡ <b>1M ({int(p_l_1m*100)}%) ÉS 2M mikro-flow egybehangzó LONG!</b> Nincs felsőbb ellentrend. Kiváló lendület skalpoláshoz.")
        elif sig_1m == 'SHORT' and sig_2m == 'SHORT' and sig_5m != 'LONG':
            self.lbl_syn_badge.setText("⚡ GYORS SKALP LENDÜLET SHORT")
            self.lbl_syn_badge.setStyleSheet("background-color: #3b191d; color: #fecaca; border: 1.5px solid #ef4444; padding: 2px 8px; border-radius: 4px; font-weight: bold; font-size: 11px;")
            self.lbl_syn_desc.setText(f"⚡ <b>1M ({int(p_s_1m*100)}%) ÉS 2M mikro-flow egybehangzó SHORT!</b> Nincs felsőbb ellentrend. Kiváló eladási nyomás skalpoláshoz.")
        elif (sig_5m != 'HOLD' and sig_3m != 'HOLD' and sig_5m != sig_3m) or (sig_1m != 'HOLD' and sig_5m != 'HOLD' and sig_1m != sig_5m):
            self.lbl_syn_badge.setText("⚠️ SZÉTÁLLÓ TREND (Ütközés)")
            self.lbl_syn_badge.setStyleSheet("background-color: #3b2a1a; color: #ffb74d; border: 1px solid #b36224; padding: 2px 8px; border-radius: 4px; font-weight: bold; font-size: 11px;")
            self.lbl_syn_desc.setText("⚠️ <b>Idősíkok ellentmondanak egymásnak!</b> Veszélyes fázis: a mikro- és makró szintek ütköznek.")
        else:
            self.lbl_syn_badge.setText("⚪ SEMLEGES / CHOP (Kivárás)")
            self.lbl_syn_badge.setStyleSheet("background-color: #232629; color: #90a4ae; border: 1px solid #4d545b; padding: 2px 8px; border-radius: 4px; font-weight: bold; font-size: 11px;")
            self.lbl_syn_desc.setText("⚪ <b>Nincs domináns irány.</b> Várakozás a mikro- vagy makro-lendület felépülésére.")

        # Dinamikus PT / SL / RR & Időstop
        pt_5m = res_5m.get('pt_price', 0.0)
        sl_5m = res_5m.get('sl_price', 0.0)
        atr_5m = res_5m.get('atr', 2.0 if self._decimals == 2 else 0.00015)
        pt_diff = abs(pt_5m - current_price) if pt_5m > 0 and current_price > 0 else (1.9 * atr_5m)
        sl_diff = abs(sl_5m - current_price) if sl_5m > 0 and current_price > 0 else (1.1 * atr_5m)

        curr_pfx = "" if self._decimals == 5 else "$"
        if pt_5m > 0 and sl_5m > 0:
            self.lbl_tcn_pt_sl.setText(f"5M Célárak: <b>PT: {curr_pfx}{pt_5m:.{self._decimals}f} (+{pt_diff:.{self._decimals}f})</b> | <b>SL: {curr_pfx}{sl_5m:.{self._decimals}f} (-{sl_diff:.{self._decimals}f})</b> | RR: <b>1.73</b>")
        else:
            self.lbl_tcn_pt_sl.setText(f"Dinamikus Aszimmetrikus Célárak: <b>PT: 1.9x ATR (+{pt_diff:.{self._decimals}f})</b> | <b>SL: 1.1x ATR (-{sl_diff:.{self._decimals}f})</b> | RR: <b>1.73</b>")
        self.lbl_tcn_timestop.setText(f"Időstop (Max Holding): <b>8 bár (40 perc)</b> | Aktuális ATR(5M): <b>{atr_5m:.{self._decimals}f}</b> | 3M Tartás: <b>8 bár (24p)</b>")

        # TRA Router & Neurális Zaj (SNR) — Finom, szemkímélő színek
        top_router = res_5m.get('top_router_state', 'FastTrend (25%)')
        router_weights = res_5m.get('router_weights', {})
        r_pct = 50
        try:
            r_pct = int(top_router.split('(')[1].replace('%)', ''))
        except Exception:
            r_pct = 50
        self.bar_tcn_router.setValue(r_pct)
        if router_weights and 'FastTrend' in router_weights:
            ft = int(router_weights.get('FastTrend', 0) * 100)
            mr = int(router_weights.get('MeanRev', 0) * 100)
            ls = int(router_weights.get('LiqSweep', 0) * 100)
            sh = int(router_weights.get('Shock', 0) * 100)
            self.bar_tcn_router.setFormat(f"TRA 5M: FT:{ft}% MR:{mr}% LS:{ls}% SH:{sh}%")
            self.bar_tcn_router.setStyleSheet("QProgressBar { background-color: #122017; border: 1px solid #2d5c3c; border-radius: 3px; text-align: center; color: #c5e1cf; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #389b5c; }")
        elif 'S1' in top_router:
            self.bar_tcn_router.setFormat(f"TRA 5M: S1 Trend ({r_pct}%) | S2 ({100-r_pct}%)")
            self.bar_tcn_router.setStyleSheet("QProgressBar { background-color: #122017; border: 1px solid #2d5c3c; border-radius: 3px; text-align: center; color: #c5e1cf; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #389b5c; }")
        else:
            self.bar_tcn_router.setFormat(f"TRA 5M: {top_router}")
            self.bar_tcn_router.setStyleSheet("QProgressBar { background-color: #1c1826; border: 1px solid #513d69; border-radius: 3px; text-align: center; color: #d8cce8; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #7c639e; }")

        all_p_n = [tfs.get(tf, {}).get('p_neutral', 0.34) for tf in ['1m', '2m', '3m', '5m', '10m']]
        avg_noise = float(np.mean(all_p_n))
        noise_pct = int(round(avg_noise * 100))
        self.bar_tcn_noise.setValue(noise_pct)

        if noise_pct >= 50:
            self.bar_tcn_noise.setFormat(f"Zaj P_neut: {noise_pct}% (⚠️ ERŐS ZAJ — Tilalom)")
            self.bar_tcn_noise.setStyleSheet("QProgressBar { background-color: #261416; border: 1px solid #7a2b2f; border-radius: 3px; text-align: center; color: #fde8e8; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #b84040; }")
        elif noise_pct >= 38:
            self.bar_tcn_noise.setFormat(f"Zaj P_neut: {noise_pct}% (🟡 Vegyes zóna)")
            self.bar_tcn_noise.setStyleSheet("QProgressBar { background-color: #241c14; border: 1px solid #8c5b23; border-radius: 3px; text-align: center; color: #ffecb3; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #d4882c; }")
        else:
            self.bar_tcn_noise.setFormat(f"Zaj P_neut: {noise_pct}% (🟢 Tiszta / Magas SNR)")
            self.bar_tcn_noise.setStyleSheet("QProgressBar { background-color: #122017; border: 1px solid #2d5c3c; border-radius: 3px; text-align: center; color: #c5e1cf; font-size: 9px; font-weight: bold; } QProgressBar::chunk { background-color: #389b5c; }")

        if hasattr(self, "lbl_tcn_analysis"):
            sig_10m = tfs.get("10m", {}).get("signal", "HOLD")
            micro_pair = f"{sig_1m}/{sig_2m}"
            trend_pair = f"{sig_3m}/{sig_5m}"
            if sig_5m in ("LONG", "SHORT") and sig_3m == sig_5m:
                if sig_1m == sig_5m or sig_2m == sig_5m:
                    timing_txt = f"<b style='color:#4ade80;'>Összhang</b>: 1m/2m ({micro_pair}) együtt fut a {sig_5m} trenddel"
                elif sig_1m != "HOLD" and sig_1m != sig_5m:
                    timing_txt = f"<b style='color:#fcd34d;'>Visszateszt</b>: 1m/2m ({micro_pair}) ellenhúz a {sig_5m} trendben"
                else:
                    timing_txt = f"<b>{sig_5m} Trend</b> ({trend_pair}), mikro ({micro_pair}) kivár | 10m:{sig_10m}"
            elif sig_1m in ("LONG", "SHORT") and sig_1m == sig_2m:
                timing_txt = f"Mikro impulzus <b>{sig_1m}</b> ({micro_pair}), felső 3m/5m:{trend_pair} | 10m:{sig_10m}"
            else:
                timing_txt = f"Vegyes/kiváró MTF (1m/2m:{micro_pair} | 3m/5m:{trend_pair} | 10m:{sig_10m})"
            r_head_short = top_router.split("(")[0].strip() if top_router else "S1"
            snr_note = "TILTOTT (erős zaj)" if noise_pct >= 50 else ("szűrt óvatos" if noise_pct >= 38 else "tiszta jel")
            self.lbl_tcn_analysis.setText(
                f"• <b>Időzítés:</b> {timing_txt}<br>"
                f"• <b>Router & SNR:</b> <b>{r_head_short}</b> ({r_pct}%) | P_neut=<b>{noise_pct}%</b> ({snr_note})<br>"
                f"• <b>Kockázat-Hozam:</b> PT=<b>+{pt_diff:.{self._decimals}f}</b> / SL=<b>-{sl_diff:.{self._decimals}f}</b> (RR 1.73, max 8b)"
            )
        if hasattr(self, "lbl_cp_analysis") and not self.profile.get("has_deep_l2_commander"):
            self.lbl_cp_analysis.setText(
                f"• <b>Meta MTF & SMC:</b> {cp_dir} ({cp_score}%) | Kont.: <b>{smc_ctx}</b><br>"
                f"• <b>Összhang:</b> TRA-TCN=<b>{conf_dir}</b> vs Meta=<b>{cp_dir}</b> ({lat_ms}ms)<br>"
                f"• <b>Támasz/Ellenállás:</b> -{res.get('causal_sr', {}).get('dist_to_sup_atr', 0.0):.1f} / +{res.get('causal_sr', {}).get('dist_to_res_atr', 0.0):.1f} ATR"
            )

        # ----------------------------------------------------------------------
        # 3. ALSÓ SÁV: Mit gondol a TRA-TCN és HMM agya együtt
        # ----------------------------------------------------------------------
        sr = res.get('causal_sr', {})
        res_price = sr.get('micro_r', 0.0)
        sup_price = sr.get('micro_s', 0.0)
        dist_res = sr.get('dist_to_res_atr', 0.0)
        dist_sup = sr.get('dist_to_sup_atr', 0.0)
        self.lbl_sr_falak.setText(f"Támasz: <b>{curr_pfx}{sup_price:.{self._decimals}f}</b> (-{dist_sup:.1f} ATR) | Ellenállás: <b>{curr_pfx}{res_price:.{self._decimals}f}</b> (+{dist_res:.1f} ATR)")

        # Szinergia Fúzió Szöveg Generálása
        syn_badge, syn_html = self._generate_brain_synergy(
            regime_name, is_b, is_d, is_i, conf_dir, conf_score,
            bull_votes=conf_data.get('bull_votes', 0),
            bear_votes=conf_data.get('bear_votes', 0),
            sr_data=sr,
            tfs=tfs,
            hmm=hmm,
            raw_data=raw_data
        )
        self.lbl_synergy_badge.setText(syn_badge)
        self.txt_synergy_opinion.setHtml(syn_html)

    def _generate_brain_synergy(self, regime: str, is_b: bool, is_d: bool, is_i: bool, conf_dir: str, conf_score: int, bull_votes: int, bear_votes: int, sr_data: dict, tfs: dict, hmm: dict = None, raw_data: dict = None) -> tuple:
        if hmm is None:
            hmm = {}
        if raw_data is None:
            raw_data = self._last_raw_data or {}
        near_res = sr_data.get('near_res_warning', False)
        near_sup = sr_data.get('near_sup_warning', False)
        td_15m = tfs.get('15m', {})
        p_l_15 = td_15m.get('p_long', 0.33)
        p_s_15 = td_15m.get('p_short', 0.33)
        macro_sig_15 = td_15m.get('signal', 'HOLD')

        # 0. HMM VÉSZJELZÉS & LIKVIDITÁSI CSAPDA VÉDELEM (Legmagasabb prioritás)
        anom_level = str(raw_data.get('hmm_level') or hmm.get('level', 'normal')).lower()
        rare_trans = bool(raw_data.get('hmm_rare_trans') if raw_data.get('hmm_rare_trans') is not None else hmm.get('rare', False))
        is_interrupted = bool(raw_data.get('hmm_is_interrupted') if raw_data.get('hmm_is_interrupted') is not None else hmm.get('is_interrupted', False))
        surprise = float(raw_data.get('hmm_surprise') if raw_data.get('hmm_surprise') is not None else hmm.get('surprise', 0.0))
        s_c = float(raw_data.get('hmm_s_critical') if raw_data.get('hmm_s_critical') is not None else hmm.get('s_critical', 1.08))
        kl = float(raw_data.get('hmm_kl') if raw_data.get('hmm_kl') is not None else hmm.get('kl', 0.0))
        kl_c = float(raw_data.get('hmm_kl_critical') if raw_data.get('hmm_kl_critical') is not None else hmm.get('kl_critical', 2.67))
        hmm_ll = float(raw_data.get('hmm_ll') if raw_data.get('hmm_ll') is not None else hmm.get('logl', -200.0))
        ll_thresh = float(getattr(self.advisor.regime_tracker, 'll_threshold', -293.27))

        if anom_level == 'critical' or rare_trans or is_interrupted or (surprise >= s_c and surprise > 0.1) or hmm_ll < ll_thresh or (kl >= kl_c and kl > 0.1):
            badge = "🚨 HMM VÉSZJELZÉS: ANOMÁLIA / LIKVIDITÁSI CSAPDA!"
            if rare_trans:
                cause = "Hirtelen intézményi ritka átmenet (Stop-söprés vagy likviditási csapda)"
            elif is_interrupted:
                cause = "Megtört rezsimdinamika (Agresszív ellenirányú beavatkozás)"
            elif hmm_ll < ll_thresh:
                cause = f"Kritikus Log-Likelihood anomália (LL={hmm_ll:.1f} < {ll_thresh:.1f} — rendkívüli hírhatás/ugrás)"
            elif surprise >= s_c:
                cause = f"Extrém Bayes-i meglepetés (S={surprise:.2f} >= {s_c:.2f} — hirtelen piaci sokk)"
            elif kl >= kl_c:
                cause = f"Kritikus KL Eltérés (KL={kl:.2f} >= {kl_c:.2f} — extrém stacionárius anomália)"
            else:
                cause = "Magas szintű valószínűségi anomália a Markov láncon"

            html = (
                f"<b style='color:#FF1744;'>KERESKEDÉS KOCKÁZATOS / BLOKKOLVA:</b> A HMM detektor vészjelzést adott: <b>{cause}</b>. "
                f"Ilyen rezsimben a technikai szintek és a neurális predikciók megbízhatósága bezuhan. "
                f"<i>Taktika: Tilos az azonnali piacra lépés! Meglévő pozíciók azonnali védelme / trailing stop szűkítése javasolt a zóna kitisztulásáig.</i>"
            )
            return badge, html

        # 1. Erős Long Konfluencia
        if "LONG" in conf_dir and ("BULL" in regime or "UP" in regime):
            if near_res:
                badge = "⚠️ LONG FIGYELMEZTETÉS: ELLENÁLLÁS FAL"
                html = (
                    f"<b style='color:#FFD600;'>KONFLUENCIA ELLENÁLLÁSNÁL:</b> A TRA-TCN modell {bull_votes}/5 idősíkon Longot jelez ({conf_score}% konfluencia), "
                    f"és a HMM Bull rezsimben van. Azonban az ár közvetlenül az M15 Ellenállás fal alatt van (+{sr_data.get('dist_to_res_atr', 0):.1f} ATR). "
                    f"<i>Javaslat: Várd meg a fal áttörését és visszatesztjét a vétellel!</i>"
                )
            else:
                badge = "🟢 ERŐS LONG SZINERGIA (TCN + HMM EGYEZÉS)"
                html = (
                    f"<b style='color:#389b5c;'>TÖKÉLETES VÉTELI KONFLUENCIA:</b> A TRA-TCN MTF ensemble {bull_votes}/5 idősíkon megerősíti a Long irányt ({conf_score}% erősség). "
                    f"A HMM folyamatos Bull trendet igazol ({'felépülő' if is_b else 'stabil'}). "
                    f"A statisztikai és neurális motor egybehangzóan a Long kitörést támogatja. <i>Célár: +1.5 - +2.0 ATR.</i>"
                )
            return badge, html

        # 2. Erős Short Konfluencia
        elif "SHORT" in conf_dir and ("BEAR" in regime or "DOWN" in regime):
            if near_sup:
                badge = "⚠️ SHORT FIGYELMEZTETÉS: TÁMASZ FAL"
                html = (
                    f"<b style='color:#ffd54f;'>KONFLUENCIA TÁMASZNÁL:</b> A TRA-TCN {bear_votes}/5 idősíkon Shortot lát ({conf_score}% konfluencia), "
                    f"és a HMM Bear rezsimben van. Viszont az M15 Támasz közvetlen közelben van (-{sr_data.get('dist_to_sup_atr', 0):.1f} ATR). "
                    f"<i>Javaslat: Tilos falba shortolni, meg kell várni a letörést!</i>"
                )
            else:
                badge = "🔴 ERŐS SHORT SZINERGIA (TCN + HMM EGYEZÉS)"
                html = (
                    f"<b style='color:#b84040;'>TÖKÉLETES ELADÁSI KONFLUENCIA:</b> A TRA-TCN MTF ensemble {bear_votes}/5 idősíkon Short letörést jelez ({conf_score}% erősség). "
                    f"A HMM Bear rezsimje igazolja az eladási hullámot ({'felépülő' if is_b else 'stabil'}). "
                    f"A statisztikai és neurális motor egyirányú lejtmenetet jósol. <i>Célár: -1.5 - -2.0 ATR.</i>"
                )
            return badge, html

        # 3. Ütközés / Csapda veszély (Divergencia)
        elif ("LONG" in conf_dir and "BEAR" in regime) or ("SHORT" in conf_dir and "BULL" in regime):
            badge = "⚠️ CSAPDA VESZÉLY: TCN & HMM DIVERGENCIA"
            html = (
                f"<b style='color:#d4882c;'>FIGYELEM — DIVERGENS JELZÉS:</b> A TRA-TCN mikro kitörést jelez ({conf_dir}), "
                f"de a HMM makró állapota ellentétes ({regime}). Ez klasszikus intézményi likviditási csapda vagy fals kitörés gyanúja. "
                f"<i>Javaslat: Pozíció nyitása VÉTÓZVA. Meg kell várni a magasabb idősíkok (3m, 5m) rendeződését!</i>"
            )
            return badge, html

        # 4. Kifejezetten 15M Makró Horgony által vezérelt helyzet (amikor az 1-5M zaj/chop)
        elif macro_sig_15 in ('SHORT', 'LONG') or abs(p_l_15 - p_s_15) >= 0.15:
            macro_dir_name = "SHORT" if p_s_15 > p_l_15 else "LONG"
            macro_col = "#b84040" if macro_dir_name == "SHORT" else "#389b5c"
            badge = f"⚓ 15M MAKRÓ HORGONY VEZÉRELT ({macro_dir_name})"
            html = (
                f"<b style='color:{macro_col};'>15M MAKRÓ HORGONY IRÁNYADÁS:</b> A 15 perces makró hálózat nem lapos "
                f"(<b>{macro_dir_name} {int(max(p_l_15, p_s_15)*100)}%</b>, Δ={int((p_l_15 - p_s_15)*100)}%), míg az 1-5 perces mikró idősíkok "
                f"zajban és oldalazásban (chop) vannak. <i>Taktika: Csak a mikró idősíkok ellenirányú kimerülésekor nyiss pozíciót a 15M makró trend irányába!</i>"
            )
            return badge, html

        # 5. Chop / Oldalazás / Semlegesség
        else:
            badge = "⚪ PIACI EGYENSÚLY / CHOP (KIVÁRÁS)"
            html = (
                f"<b style='color:#3daee9;'>NINCS DOMINÁNS IRÁNY:</b> A TRA-TCN megoszló szavazatokkal áll ({bull_votes}L / {bear_votes}S), "
                f"a HMM piaci rezsim pedig semleges / chop. A piaci zaj jelenleg magasabb mint az előrejelzési él. "
                f"<i>Javaslat: Tőke megőrzése, kivárás amíg az 5m/3m idősík egyértelmű impulzust nem mutat.</i>"
            )
            return badge, html

    def _update_tcn_dom_sync_label(self):
        if not hasattr(self, "lbl_tcn_dom_sync"):
            return
        tcn_d = str(getattr(self, "_last_tcn_conf_dir", "HOLD") or "HOLD").upper()
        edge180 = float(getattr(self, "_last_nn_ob_edge180", 0.0) or 0.0)
        ob_d = "LONG" if edge180 >= 0.14 else ("SHORT" if edge180 <= -0.14 else "HOLD")
        if tcn_d == ob_d and tcn_d in ("LONG", "SHORT"):
            col = "#00E676" if tcn_d == "LONG" else "#ff6b6b"
            txt = f"🤝 <b>GYERTYA ↔ ORDERBOOK ÖSSZHANG:</b> Mindkettő <b>{tcn_d}</b> (TCN30={edge180:+.2f}) — legerősebb él!"
            bg, brd = "#14261c", "#2e7d32"
        elif tcn_d in ("LONG", "SHORT") and ob_d in ("LONG", "SHORT") and tcn_d != ob_d:
            col = "#facc15"
            txt = f"⚠️ <b>GYERTYA vs ORDERBOOK ÜTKÖZÉS:</b> TRA-TCN={tcn_d}, Mély-L2 TCN={ob_d} ({edge180:+.2f})"
            bg, brd = "#2b2112", "#b36224"
        else:
            col = "#cbd5e1"
            txt = f"🤝 <b>GYERTYA ↔ ORDERBOOK:</b> TRA-TCN=<b>{tcn_d}</b> | Mély-L2 3p=<b>{edge180:+.2f}</b> ({ob_d})"
            bg, brd = "#121822", "#1e3a5f"
        self.lbl_tcn_dom_sync.setText(txt)
        self.lbl_tcn_dom_sync.setStyleSheet(
            f"color: {col}; font-size: 11px; padding: 3px 6px; "
            f"background-color: {bg}; border: 1px solid {brd}; border-radius: 4px;"
        )

    def _refresh_btc_deep_l2_radar(self):
        """Élő 62d Parancsnok + 30d Mély-L2 Pure-TCN + DOM Csapda-Radar frissítés BTCUSD-re."""
        if not self.profile.get("has_deep_l2_commander") or not hasattr(self, "lbl_btc_cmd_status"):
            return
        tel = None
        for p in (
            "/data/LGBM_copilot/state/copilot_telemetry_BTCUSD.json",
            "/data/LGBM_copilot/state/copilot_telemetry.json",
        ):
            if os.path.exists(p):
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        tel = json.load(f)
                    break
                except Exception:
                    tel = None
        sig_live = None
        sig_p = "/data/LGBM_copilot/state/btc_nsa_sigint_orderbook_fa_lgbm_mcts.json"
        if os.path.exists(sig_p):
            try:
                with open(sig_p, "r", encoding="utf-8") as f:
                    sig_live = json.load(f)
            except Exception:
                sig_live = None

        now_ts = time.time()
        self._last_btc_tel = tel
        self._update_header_trading_result(tel=tel)
        self._apply_veto_banner(getattr(self, "_last_vetoes", []))
        btc = (tel or {}).get("btc_fa_lgbm_mcts") or {}
        tel_age = (now_ts - float((tel or {}).get("timestamp", 0.0) or 0.0)) if tel else 9999.0
        l2 = btc.get("l2_commander") or {}
        l3 = btc.get("l3_mcts") or {}
        l4 = btc.get("l4_units") or {}
        wm = (tel or {}).get("wingman") or {}
        nn = btc.get("nn_ob") or {}

        snap = extract_commander_snapshot(tel, now_ts=now_ts)
        if snap["state"] == "active":
            pb = snap["pb"]
            pb_col = snap["pb_col"]
            dir_pill = snap["dir_pill"]
            conf = snap["conf"]
            blitz_d = snap["blitz_d"]
            bt_s = snap["blitz_tag"]
            lock_badge = snap["lock_tag"]
            exec_hum = snap["exec_plain"]
            _e_col = snap["exec_col"]
            exec_tail = f" | {snap['exec_html']}" if exec_hum else ""
            self.lbl_btc_cmd_status.setText(
                f"<b style='color:{snap['mode_col']};'>{snap['mode_label']}</b> | "
                f"<b style='color:{pb_col};'>{pb}</b> {dir_pill} ({conf:.0f}% {bt_s}{lock_badge}) | "
                f"{snap['hmm_truth']['html_badge']}"
            )
            self.lbl_btc_cmd_meta.setText(
                f"MCTS:<b>{snap['mcts_arm']}</b> | DEFCON:<b>{snap['defcon_v']}</b> | "
                f"SL-Pajzs:<b>{snap['be_n']}</b> | "
                f"Pilóta/Bot:<b>{int(wm.get('pilot_n', 0) or 0)}/{int(wm.get('wing_n', 0) or 0)}</b>{exec_tail}"
            )
            if hasattr(self, "lbl_cp_analysis"):
                r_dir_v = int(l2.get("raid_dir", 0) or 0)
                r_lbl = "LONG▲" if r_dir_v > 0 else ("SHORT▼" if r_dir_v < 0 else "NINCS")
                b_lbl = "LONG▲" if blitz_d > 0 else ("SHORT▼" if blitz_d < 0 else "NINCS")
                be_n = snap["be_n"]
                tgt_u = float(l2.get("target_units", 0.0) or 0.0)
                trp_s = int(l3.get("same_traps_n", 0) or 0)
                trp_c = int(l3.get("ctr_traps_n", 0) or 0)
                cvar_v = float(l3.get("cvar95", 0.0) or 0.0)
                doc = btc.get("doctrine") or {}
                stale_s = int(round(float(doc.get("stalemate_sec", 0.0) or 0.0)))
                rsn_list = snap["rsns"]
                rsn_txt = ", ".join(rsn_list) if rsn_list else "alap rezsim"
                l1_d = btc.get("l1") or {}
                smc_b_cp = snap["smc_b"]
                tcn_d_cp = (tel or {}).get("tra_tcn") or {}
                tcn_cp_s = f"{tcn_d_cp.get('consensus', '—')}({float(tcn_d_cp.get('p_long', 0) or 0):.0f}/{float(tcn_d_cp.get('p_short', 0) or 0):.0f}%)" if tcn_d_cp else "—"
                dec_s = l4.get("deception") or {}
                dec_act = max(float(dec_s.get("active_buy_hold_s", 0.0) or 0.0), float(dec_s.get("active_sell_hold_s", 0.0) or 0.0))
                dec_note = f" | ⏳Csapda:{int(round(dec_act))}s" if dec_act > 0 else ""
                if nn and nn.get("nn_fresh"):
                    e60_n = float(nn.get("nn_edge_60s", 0.0) or 0.0)
                    e180_n = float(nn.get("nn_edge_180s", 0.0) or 0.0)
                    e300_n = float(nn.get("nn_edge_300s", 0.0) or 0.0)
                    p_top_n = float(nn.get("nn_p_top_rev", 0.0) or 0.0)
                    p_bot_n = float(nn.get("nn_p_bottom_rev", 0.0) or 0.0)
                    rev_note = "Tető!" if p_top_n >= 0.35 else ("Alj!" if p_bot_n >= 0.35 else "Normál")
                    nn_line = f"1p:<b>{e60_n:+.2f}</b> 3p:<b>{e180_n:+.2f}</b> 5p:<b>{e300_n:+.2f}</b> | Forduló:{rev_note}"
                else:
                    nn_line = "Mély-L2 TCN bemelegítés alatt"
                ob_lbl = "30d Mély-L2 TCN" if snap["ob_used_in_decision"] else "30d Mély-L2 TCN [INFO-ONLY]"
                self.lbl_cp_analysis.setText(
                    f"• <b>Aktív bemenet:</b> SMC:<b>{smc_b_cp}</b> | TRA-TCN:<b>{tcn_cp_s}</b> | "
                    f"Comp:<b>{snap['comp_v']:+.2f}</b> Align:<b>{snap['align_v']:.2f}</b> | "
                    f"ATR:<b>${snap['atr_v']:.0f}</b> Spr:<b>${snap['spr_v']:.1f}</b> | {snap['hmm_truth']['html_badge']}<br>"
                    f"• <b>Rajtaütés:</b> <span style='color:{_e_col};'>{exec_hum or 'Készenlét'}</span> | Raid:<b>{r_lbl}</b> Blitz:<b>{b_lbl}</b> | Cél:<b>{tgt_u:.1f}</b> BE-SL:<b>{be_n}</b> (Trap {trp_s}/{trp_c})<br>"
                    f"• <b>Fa-okok & Kockázat:</b> {rsn_txt} | CVaR95:<b>{cvar_v:+.2f}$</b> | Állás:<b>{stale_s}s</b>{dec_note}<br>"
                    f"• <b>{ob_lbl}:</b> {nn_line}"
                )
        elif snap["state"] == "stopped":
            self.lbl_btc_cmd_status.setText(
                f"<b style='color:{snap['mode_col']};'>{snap['mode_label']}</b> | {snap['hmm_truth']['html_badge']}"
            )
            self.lbl_btc_cmd_meta.setText(
                f"Parancsnok szünetel (kereskedés kikapcsolva) | SMC:<b>{snap['smc_b']}</b> | {snap['mtf_txt']}"
            )
            if hasattr(self, "lbl_cp_analysis"):
                self.lbl_cp_analysis.setText(
                    f"• <b>Állapot:</b> Kereskedés leállítva (STOP / FIGYELÉS).<br>"
                    f"• <b>Élő bemenet:</b> SMC:<b>{snap['smc_b']}</b> | {snap['tcn_txt']}{snap['mtf_txt']}"
                )
        else:
            age_lbl = f"régi ({int(tel_age)}s)" if tel else "nincs aktív trader JSON"
            self.lbl_btc_cmd_status.setText(
                f"🎖️ <b>62d PARANCSNOK:</b> <span style='color:#f59e0b;'>{age_lbl}</span>"
            )
            self.lbl_btc_cmd_meta.setText("Helyi trader leállítva vagy szünetel — DOM az élő Mély-L2 daemont olvassa, ha fut.")
            if hasattr(self, "lbl_cp_analysis"):
                self.lbl_cp_analysis.setText("• <b>Parancsnoki napló:</b> Várakozás aktív helyi trader telemetriára.")

        # 30-dim Mély-L2 TCN sávok
        if nn and nn.get("nn_fresh") and tel_age <= 30.0:
            p60_b = float(nn.get("nn_p_buy_60s", 0.33) or 0.33)
            p60_s = float(nn.get("nn_p_sell_60s", 0.33) or 0.33)
            e60 = float(nn.get("nn_edge_60s", p60_b - p60_s) or 0.0)
            s60 = "LONG" if e60 >= 0.14 else ("SHORT" if e60 <= -0.14 else "HOLD")
            self.row_ob_60s.update_values(s60, int(max(p60_b, p60_s) * 100), p60_b, p60_s, max(0.0, 1.0 - p60_b - p60_s), f"E:{e60:+.2f}", threshold=0.38)

            p180_b = float(nn.get("nn_p_buy_180s", 0.33) or 0.33)
            p180_s = float(nn.get("nn_p_sell_180s", 0.33) or 0.33)
            e180 = float(nn.get("nn_edge_180s", p180_b - p180_s) or 0.0)
            self._last_nn_ob_edge180 = e180
            s180 = "LONG" if e180 >= 0.14 else ("SHORT" if e180 <= -0.14 else "HOLD")
            self.row_ob_180s.update_values(s180, int(max(p180_b, p180_s) * 100), p180_b, p180_s, max(0.0, 1.0 - p180_b - p180_s), f"E:{e180:+.2f}", threshold=0.38)

            e300 = float(nn.get("nn_edge_300s", 0.0) or 0.0)
            p300_b = max(0.05, min(0.90, 0.35 + 0.5 * e300))
            p300_s = max(0.05, min(0.90, 0.35 - 0.5 * e300))
            s300 = "LONG" if e300 >= 0.14 else ("SHORT" if e300 <= -0.14 else "HOLD")
            self.row_ob_300s.update_values(s300, int(max(p300_b, p300_s) * 100), p300_b, p300_s, max(0.0, 1.0 - p300_b - p300_s), f"E:{e300:+.2f}", threshold=0.38)

            p_bot = float(nn.get("nn_p_bottom_rev", 0.0) or 0.0)
            p_top = float(nn.get("nn_p_top_rev", 0.0) or 0.0)
            rev_s = float(nn.get("nn_rev_signal", p_bot - p_top) or 0.0)
            srev = "LONG" if rev_s >= 0.25 else ("SHORT" if rev_s <= -0.25 else "HOLD")
            self.row_ob_rev.update_values(srev, int(max(p_bot, p_top) * 100), p_bot, p_top, max(0.0, 1.0 - p_bot - p_top), f"{nn.get('latency_ms', 0.0):.1f}ms", threshold=0.35)
        else:
            self._last_nn_ob_edge180 = 0.0
            for rw in (self.row_ob_60s, self.row_ob_180s, self.row_ob_300s, self.row_ob_rev):
                rw.update_values("HOLD", 33, 0.33, 0.33, 0.34, "n/a", threshold=0.40)

        # Mély-L2 DOM & 4. Oszlop Élő Orderbook frissítése (trader vagy élő SIGINT daemon)
        sig_live_fresh = bool(sig_live and (now_ts - float(sig_live.get("ts", 0.0) or 0.0)) <= 15.0)
        sig = (btc.get("nsa_sigint") or {}) if (tel and tel_age <= 30.0) else {}
        if (not sig.get("fresh")) and sig_live_fresh:
            sig = sig_live
        # Mindig a friss sig_live-ból vesszük a dom_ladder-t (mivel telemetry.json nem tartalmazza a 10 sávos létrát)
        ladder = (sig_live.get("dom_ladder") if (sig_live_fresh and isinstance(sig_live, dict)) else None) or sig.get("dom_ladder")

        # Magyarázó DOM string a felső Commander HUD fejléc sávba
        _dom_top_txt = "DOM:<span style='color:#94a3b8;'>—</span>"
        if sig and float(sig.get("futures_mid", 0.0) or 0.0) > 100.0:
            o0 = float(sig.get("obi_0_25", 0.0) or 0.0)
            o25 = float(sig.get("obi_25_150", 0.0) or 0.0)
            o150 = float(sig.get("obi_150_500", 0.0) or 0.0)
            o500 = float(sig.get("obi_500_1200", 0.0) or 0.0)
            db = max(0.0, float(sig.get("deep_bid_btc_500", 0.0) or 0.0))
            da = max(0.0, float(sig.get("deep_ask_btc_500", 0.0) or 0.0))
            imb500 = (db - da) / max(1.0, db + da + 1.0)
            spf = float(sig.get("spoof_pull_score", 0.0) or 0.0)
            abss = float(sig.get("absorption_score", 0.0) or 0.0)
            ic_m = float(sig.get("ic_mid", 0.0) or 0.0)
            fut_m = float(sig.get("futures_mid", 0.0) or 0.0)
            ref_mid_w = ic_m if ic_m > 100.0 else fut_m
            ic_spr = float(sig.get("ic_spread", 0.0) or 0.0)
            bas_u = float(sig.get("basis_usd", 0.0) or 0.0)
            wb_u = float(sig.get("whale_bid_usd", 0.0) or 0.0)
            wb_d = float(sig.get("whale_bid_dist_usd", 0.0) or 0.0)
            wa_u = float(sig.get("whale_ask_usd", 0.0) or 0.0)
            wa_d = float(sig.get("whale_ask_dist_usd", 0.0) or 0.0)
            prev_wa = float(getattr(self, "_prev_whale_ask_usd", 0.0) or 0.0)
            prev_wb = float(getattr(self, "_prev_whale_bid_usd", 0.0) or 0.0)
            wall_pulled = (
                (prev_wa >= 15e6 and 0.0 < wa_u <= 0.55 * prev_wa)
                or (prev_wb >= 15e6 and 0.0 < wb_u <= 0.55 * prev_wb)
            )
            self._prev_whale_ask_usd = wa_u
            self._prev_whale_bid_usd = wb_u
            if wall_pulled:
                self._local_wall_pull_until = max(float(getattr(self, "_local_wall_pull_until", 0.0) or 0.0), now_ts + 15.0)
            dec = l4.get("deception") or {}
            ui_pull_rem = max(
                max(0.0, float(getattr(self, "_local_wall_pull_until", 0.0) or 0.0) - now_ts),
                float(dec.get("ui_pull_hold_s", 0.0) or 0.0),
                float(dec.get("active_buy_hold_s", 0.0) or 0.0),
                float(dec.get("active_sell_hold_s", 0.0) or 0.0),
            )
            flk_cnt = max(int(dec.get("flicker_ask_5m", 0) or 0), int(dec.get("flicker_bid_5m", 0) or 0))

            # Csapda-badge
            if ui_pull_rem > 0.0:
                self.lbl_dom_trap_badge.setText(f"⏳ FÉLREVEZETÉS ({int(round(ui_pull_rem))}s)")
                self.lbl_dom_trap_badge.setStyleSheet("background-color: #3a1a2e; color: #f9a8d4; border: 1px solid #ec4899; padding: 1px 6px; border-radius: 3px; font-weight: bold; font-size: 10px;")
            elif flk_cnt >= 2:
                self.lbl_dom_trap_badge.setText(f"🎭 VILLOGÓ FAL ({flk_cnt}×/5p)")
                self.lbl_dom_trap_badge.setStyleSheet("background-color: #3b2a1a; color: #fde047; border: 1px solid #f59e0b; padding: 1px 6px; border-radius: 3px; font-weight: bold; font-size: 10px;")
            elif abs(spf) >= 0.35:
                self.lbl_dom_trap_badge.setText("🚨 SPOOF VETO!")
                self.lbl_dom_trap_badge.setStyleSheet("background-color: #3a1a1a; color: #fca5a5; border: 1px solid #ef4444; padding: 1px 6px; border-radius: 3px; font-weight: bold; font-size: 10px;")
            elif abs(o0 - o150) >= 0.35 or abs(abss) >= 0.35:
                self.lbl_dom_trap_badge.setText("⚠️ SEKÉLY-VS-MÉLY")
                self.lbl_dom_trap_badge.setStyleSheet("background-color: #3b2a1a; color: #fde047; border: 1px solid #f59e0b; padding: 1px 6px; border-radius: 3px; font-weight: bold; font-size: 10px;")
            else:
                self.lbl_dom_trap_badge.setText("✅ DOM TISZTA")
                self.lbl_dom_trap_badge.setStyleSheet("background-color: #142a1b; color: #86efac; border: 1px solid #22c55e; padding: 1px 6px; border-radius: 3px; font-weight: bold; font-size: 10px;")

            # 4. OSZLOP frissítése (Ha létrejött)
            if hasattr(self, "ob_ask_rows"):
                src_ex = sig_live if (sig_live_fresh and isinstance(sig_live, dict)) else sig
                ex_n = int(src_ex.get("exchanges_live", 0) or 0)
                tot_lv = int(src_ex.get("binance_lvls", 0) or 0) + int(src_ex.get("bybit_lvls", 0) or 0) + int(src_ex.get("okx_lvls", 0) or 0)
                lv_tag = f" | {tot_lv} szint" if tot_lv > 0 else ""
                self.lbl_ob_exch.setText(
                    f"<b>{ex_n} tőzsde</b>{lv_tag} | Fut:{fut_m:,.1f} | IC:{ic_m:,.1f} | Bázis:<b>{bas_u:+.1f}</b>"
                )

                # Közérthető magyar összefoglaló mondat
                diff_btc = db - da
                if ui_pull_rem > 0.0:
                    v_col, v_txt = "#f9a8d4", f"⏳ FAL ELRÁNTÁS! Kivárás ({int(round(ui_pull_rem))}s) — kamu likviditás gyanú!"
                elif abs(spf) >= 0.35:
                    side_sp = "ELADÓI (ASK)" if spf > 0 else "VEVŐI (BID)"
                    v_col, v_txt = "#fca5a5", f"🚨 {side_sp} SPOOFING ({spf:+.2f}) — Állj el az útból!"
                elif imb500 >= 0.14 or diff_btc >= 60.0:
                    v_col, v_txt = "#4ade80", f"🟢 VEVŐI TÚLSÚLY (+{diff_btc:.0f} BTC / $500) — Erős támasz alul"
                elif imb500 <= -0.14 or diff_btc <= -60.0:
                    v_col, v_txt = "#f87171", f"🔴 ELADÓI FALAK FENT ({diff_btc:+.0f} BTC / $500) — Ellenállás nyomja"
                elif abss >= 0.30:
                    v_col, v_txt = "#4ade80", f"🧱 VEVŐI ABSZORPCIÓ (+{abss:.2f}) — Alul felfogják az eladást"
                elif abss <= -0.30:
                    v_col, v_txt = "#f87171", f"🧱 ELADÓI ABSZORPCIÓ ({abss:.2f}) — Fent megfogják az árat"
                else:
                    v_col, v_txt = "#cbd5e1", f"⚖️ KIEGYENSÚLYOZOTT KÖNYV ({diff_btc:+.0f} BTC / $500)"
                self.lbl_ob_human_verdict.setText(v_txt)
                self.lbl_ob_human_verdict.setStyleSheet(f"color: {v_col}; font-size: 10px; font-weight: bold;")

                # 10-soros Orderbook Létra feltöltése (vagy szintetikus fallback ha dom_ladder még nem érkezett)
                if ladder and ladder.get("asks") and ladder.get("bids"):
                    asks_list = list(ladder.get("asks") or [])[:5]
                    bids_list = list(ladder.get("bids") or [])[:5]
                else:
                    # Szintetikus fallback a meglévő sávadatokból
                    tot_mid = max(1.0, db + da)
                    w_fracs = (0.35, 0.25, 0.20, 0.12, 0.08)
                    o_map = (o500, o150, o150, o25, o0)
                    asks_list, bids_list = [], []
                    a_specs = (("+$300..600", 300, 600), ("+$150..300", 150, 300), ("+$75..150", 75, 150), ("+$25..75", 25, 75), ("+$0..25", 0, 25))
                    b_specs = (("-$0..25", 0, 25), ("-$25..75", 25, 75), ("-$75..150", 75, 150), ("-$150..300", 150, 300), ("-$300..600", 300, 600))
                    for idx_b, (bl, lo_d, hi_d) in enumerate(a_specs):
                        btc_v = max(0.0, da * w_fracs[idx_b] * (1.0 - 0.3 * o_map[idx_b]))
                        asks_list.append({"band": bl, "lo": int(round(ref_mid_w + lo_d)), "hi": int(round(ref_mid_w + hi_d)), "btc": round(btc_v, 1), "usd_m": round(btc_v * ref_mid_w / 1e6, 2)})
                    for idx_b, (bl, lo_d, hi_d) in enumerate(b_specs):
                        o_b = (o0, o25, o150, o150, o500)[idx_b]
                        btc_v = max(0.0, db * w_fracs[4 - idx_b] * (1.0 + 0.3 * o_b))
                        bids_list.append({"band": bl, "lo": int(round(ref_mid_w - hi_d)), "hi": int(round(ref_mid_w - lo_d)), "btc": round(btc_v, 1), "usd_m": round(btc_v * ref_mid_w / 1e6, 2)})

                max_btc = max([float(x.get("btc", 0.0) or 0.0) for x in (asks_list + bids_list)] + [1.0])
                for i, rw in enumerate(self.ob_ask_rows):
                    it = asks_list[i] if i < len(asks_list) else {"band": "—", "lo": 0, "hi": 0, "btc": 0.0, "usd_m": 0.0}
                    b_v = float(it.get("btc", 0.0) or 0.0)
                    pct = int(round(100.0 * b_v / max_btc)) if max_btc > 0 else 0
                    rw.set_data(str(it.get("band", "—")), int(it.get("lo", 0) or 0), int(it.get("hi", 0) or 0), b_v, float(it.get("usd_m", 0.0) or 0.0), pct, is_wall=(pct >= 75))
                for i, rw in enumerate(self.ob_bid_rows):
                    it = bids_list[i] if i < len(bids_list) else {"band": "—", "lo": 0, "hi": 0, "btc": 0.0, "usd_m": 0.0}
                    b_v = float(it.get("btc", 0.0) or 0.0)
                    pct = int(round(100.0 * b_v / max_btc)) if max_btc > 0 else 0
                    rw.set_data(str(it.get("band", "—")), int(it.get("lo", 0) or 0), int(it.get("hi", 0) or 0), b_v, float(it.get("usd_m", 0.0) or 0.0), pct, is_wall=(pct >= 75))

                self.lbl_ob_mid_bar.setText(
                    f"══ IC: {ref_mid_w:,.1f} | Spr:${ic_spr:.1f} | B/A:{db:.0f}/{da:.0f}B ══"
                )

                top_b_w = (ladder.get("top_bid_walls") if ladder else None) or []
                top_a_w = (ladder.get("top_ask_walls") if ladder else None) or []
                if (not top_b_w) and ref_mid_w > 100.0 and wb_u > 0.0:
                    top_b_w = [{"px": int(round(ref_mid_w - wb_d)), "dist": int(round(wb_d)), "usd_m": round(wb_u / 1e6, 1), "btc": round(wb_u / max(1.0, ref_mid_w), 1)}]
                if (not top_a_w) and ref_mid_w > 100.0 and wa_u > 0.0:
                    top_a_w = [{"px": int(round(ref_mid_w + wa_d)), "dist": int(round(wa_d)), "usd_m": round(wa_u / 1e6, 1), "btc": round(wa_u / max(1.0, ref_mid_w), 1)}]
                b_lines = ["🟢 <b>VEVŐI FALAK (Támasz)</b>"]
                for w_i in top_b_w[:3]:
                    b_lines.append(f"• <b>{w_i['px']}</b> (-${w_i['dist']}) <b>${w_i['usd_m']:.1f}M</b> ({w_i['btc']:.0f}B)")
                a_lines = ["🔴 <b>ELADÓI FALAK (Ellen.)</b>"]
                for w_i in top_a_w[:3]:
                    a_lines.append(f"• <b>{w_i['px']}</b> (+${w_i['dist']}) <b>${w_i['usd_m']:.1f}M</b> ({w_i['btc']:.0f}B)")
                self.lbl_ob_bid_walls.setText("<br>".join(b_lines))
                self.lbl_ob_ask_walls.setText("<br>".join(a_lines))

                cvd5 = float(sig.get("cvd_5s_btc", 0.0) or 0.0)
                cvd15 = float(sig.get("cvd_15s_btc", 0.0) or 0.0)
                cvd60 = float(sig.get("cvd_60s_btc", 0.0) or 0.0)
                lq_s = float(src_ex.get("liq_short_30s_usd", 0.0) or 0.0) / 1e3
                lq_l = float(src_ex.get("liq_long_30s_usd", 0.0) or 0.0) / 1e3
                self.lbl_ob_flow.setText(
                    f"CVD 5/15/60s: <b>{cvd5:+.1f}/{cvd15:+.1f}/{cvd60:+.1f}B</b> | Liq30s S/L: <b>${lq_s:.0f}k/${lq_l:.0f}k</b>"
                )
            self.lbl_dom_metrics.setText(
                f"OBI(0-25/150-500):<b>{o0:+.2f}/{o150:+.2f}</b> | BTC500:<b>{imb500:+.2f}</b> | Spoof:<b>{spf:+.2f}</b> | Abs:<b>{abss:+.2f}</b>"
            )
            _trap_flg_top = "⚠️CSAPDA!" if (abs(o0 - o150) >= 0.35 or abs(spf) >= 0.35 or abs(abss) >= 0.35) else "✅TISZTA"
            _wall_top = ""
            if ref_mid_w > 100.0 and (wb_u > 0.0 or wa_u > 0.0):
                _bpx_t = int(round(ref_mid_w - wb_d))
                _apx_t = int(round(ref_mid_w + wa_d))
                _wall_top = (
                    f" <span style='color:#4ade80;'>🟢BID:{_bpx_t}(${wb_u/1e6:.1f}M)</span>"
                    f" <span style='color:#f87171;'>🔴ASK:{_apx_t}(${wa_u/1e6:.1f}M)</span>"
                )
            _dec_top = ""
            if ui_pull_rem > 0.0:
                _dec_top = f" <b style='color:#f472b6;'>⏳KIVÁR:{int(round(ui_pull_rem))}s</b>"
            elif flk_cnt >= 2:
                _dec_top = f" <b style='color:#fbbf24;'>🎭VILLOG:{flk_cnt}×/5p</b>"
            _dom_top_txt = (
                f"DOM(0-25/150-500):<b>{o0:+.2f}/{o150:+.2f}</b> BTC500:<b>{imb500:+.2f}</b> {_trap_flg_top}{_wall_top}{_dec_top}"
            )
            if hasattr(self, "lbl_ob_analysis"):
                b_dev = float(sig.get("basis_dev_usd", 0.0) or 0.0)
                div_val = o0 - o150
                if div_val >= 0.30 and imb500 <= -0.10:
                    div_s = "<b style='color:#f87171;'>Fent mély eladás</b>, alul csak sekély csali!"
                elif div_val <= -0.30 and imb500 >= 0.10:
                    div_s = "<b style='color:#4ade80;'>Alul mély támasz</b>, felül sekély eladó csali!"
                elif abs(div_val) >= 0.30:
                    div_s = f"<b style='color:#facc15;'>Eltérés</b> ({o0:+.2f} vs {o150:+.2f})"
                else:
                    div_s = f"Egységes mélység ({o0:+.2f} / {o150:+.2f})"
                diff_b_a = db - da
                if ui_pull_rem > 0.0 or flk_cnt >= 2 or abs(spf) >= 0.35:
                    ob_tact = "<b style='color:#f9a8d4;'>Kivárás!</b> Kamu fal / villogás — ne kergetd az árat"
                elif (imb500 >= 0.12 or diff_b_a >= 50.0) and abss >= 0.15:
                    ob_tact = "<b style='color:#4ade80;'>Vevői erőfölény + Abszorpció</b> — LONG rajtaütés támogatható"
                elif (imb500 <= -0.12 or diff_b_a <= -50.0) and abss <= -0.15:
                    ob_tact = "<b style='color:#f87171;'>Eladói fal + Felső elnyelés</b> — SHORT rajtaütés támogatható"
                else:
                    ob_tact = f"Semleges egyensúly (Villogás: {flk_cnt}×/5p, Bázis dev:{b_dev:+.1f}$)"
                cvd15_v = float(sig.get("cvd_15s_btc", 0.0) or 0.0)
                cvd60_v = float(sig.get("cvd_60s_btc", 0.0) or 0.0)
                src_ex_a = sig_live if (sig_live_fresh and isinstance(sig_live, dict)) else sig
                lqs_k = float(src_ex_a.get("liq_short_30s_usd", 0.0) or 0.0) / 1e3
                lql_k = float(src_ex_a.get("liq_long_30s_usd", 0.0) or 0.0) / 1e3
                self.lbl_ob_analysis.setText(
                    f"• <b>Sekély vs Mély:</b> {div_s} | Abs:<b>{abss:+.2f}</b> Spoof:<b>{spf:+.2f}</b><br>"
                    f"• <b>Lead-Lag & Liq:</b> Bázis:<b>{bas_u:+.1f}$</b> (dev:{b_dev:+.1f}$) | CVD15/60:<b>{cvd15_v:+.1f}/{cvd60_v:+.1f}B</b> | Lq:<b>${lqs_k:.0f}k/${lql_k:.0f}k</b><br>"
                    f"• <b>Taktikai Ítélet:</b> {ob_tact}"
                )
        else:
            if hasattr(self, "lbl_ob_human_verdict"):
                self.lbl_ob_exch.setText("Nincs aktív élő Mély-L2 könyv adat")
                self.lbl_ob_human_verdict.setText("⚪ Várakozás az élő tőzsdei L2 adatfolyamra...")
            if hasattr(self, "lbl_ob_analysis"):
                self.lbl_ob_analysis.setText("• <b>Intézményi Orderbook:</b> Várakozás az élő L2 adatokra.")
            self.lbl_dom_metrics.setText("OBI(0-25/150-500): — | BTC500: — | Spoof: — | Abs: —")
            self.lbl_dom_trap_badge.setText("⚪ NINCS ÉLŐ DOM")
            self.lbl_dom_trap_badge.setStyleSheet("background-color: #232629; color: #94a3b8; border: 1px solid #4d545b; padding: 1px 6px; border-radius: 3px; font-weight: bold; font-size: 10px;")
        if hasattr(self, "lbl_top_cmd_hud"):
            self.lbl_top_cmd_hud.setText(
                format_commander_hud_html(tel, now_ts=now_ts, dom_override_html=_dom_top_txt)
            )
        self._update_tcn_dom_sync_label()

    def closeEvent(self, event):
        if hasattr(self, '_btc_radar_timer'):
            self._btc_radar_timer.stop()
        if hasattr(self, 'eval_worker'):
            self.eval_worker.stop()
        if hasattr(self, 'worker'):
            self.worker.stop()
        event.accept()


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Scalper Advisor GUI")
    parser.add_argument("--symbol", type=str, default=os.environ.get("SYMBOL", "XAUUSD"), help="Trading symbol (e.g. XAUUSD, BTCUSD)")
    args, unknown = parser.parse_known_args()

    app = QApplication(sys.argv)
    window = AdvisorMainWindow(symbol=args.symbol)
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
