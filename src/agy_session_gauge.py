#!/usr/bin/env python3
"""
Antigravity Session & Token Terheltség Sávjelző (agy_session_gauge.py)
PyQt6 Breeze Dark, tálcaikonos (QSystemTrayIcon) + mindig felül lévő lebegő sávjelző.
Élőben olvassa az aktív Antigravity beszélgetés transcript.jsonl fájlját,
4 színzónás sávjelzőn mutatja a kontextus-méretet, és egygombos /compact másolást ad.
"""

import glob
import json
import os
import sys
import time

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QAction, QColor, QIcon, QPainter
from PyQt6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

BRAIN_ROOT = os.path.expanduser("~/.gemini/antigravity/brain")
ICON_PATH = os.path.expanduser("~/.local/share/icons/agy-session-gauge.svg")

ZONES = [
    (0.40, "#16a34a", "ZÖLD — OPTIMÁLIS"),
    (0.65, "#eab308", "SÁRGA — KÖZEPES (/compact közel)"),
    (0.85, "#f97316", "NARANCSSÁRGA — MAGAS (/compact ajánlott!)"),
    (1.01, "#dc2626", "PIROS — KRITIKUS (Új session ajánlott!)"),
]


def find_latest_transcript() -> tuple[str, str]:
    files = glob.glob(os.path.join(BRAIN_ROOT, "*", ".system_generated", "logs", "transcript.jsonl"))
    if not files:
        return "", ""
    files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    latest = files[0]
    conv_id = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(latest))))
    return conv_id[:8], latest


def read_token_stats(path: str) -> dict:
    stats = {
        "ctx_tokens": 0,
        "last_new_in": 0,
        "last_out": 0,
        "cum_new_in": 0,
        "cum_out": 0,
        "turns": 0,
        "model": "—",
    }
    if not path or not os.path.exists(path):
        return stats
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if '"PLANNER_RESPONSE"' not in line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                if d.get("type") != "PLANNER_RESPONSE":
                    continue
                in_t = int(d.get("input_tokens") or 0)
                cache_t = int(d.get("cache_read_tokens") or 0)
                out_t = int(d.get("output_tokens") or 0)
                if in_t or cache_t or out_t:
                    stats["ctx_tokens"] = in_t + cache_t
                    stats["last_new_in"] = in_t
                    stats["last_out"] = out_t
                    stats["cum_new_in"] += in_t
                    stats["cum_out"] += out_t
                    stats["turns"] += 1
                    if d.get("model"):
                        stats["model"] = str(d["model"])
    except Exception:
        pass
    return stats


class ZoneBar(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.ratio = 0.0
        self.bar_color = "#16a34a"
        self.setFixedHeight(14)

    def set_value(self, ratio: float, color: str):
        self.ratio = max(0.0, min(1.0, ratio))
        self.bar_color = color
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        w = self.width()
        h = self.height()
        p.fillRect(0, 0, w, h, QColor("#1f2937"))
        fill_w = max(2, int(w * self.ratio))
        p.fillRect(0, 0, fill_w, h, QColor(self.bar_color))
        p.setPen(QColor("#111827"))
        for mark in (0.40, 0.65, 0.85):
            mx = int(w * mark)
            p.drawLine(mx, 0, mx, h)


class SessionGaugeWindow(QWidget):
    def __init__(self, app: QApplication):
        super().__init__()
        self.app = app
        self.limit_tokens = 250_000
        self._compact_flash_until = 0.0

        icon = QIcon(ICON_PATH) if os.path.exists(ICON_PATH) else QIcon()
        self.setWindowIcon(icon)
        self.setWindowTitle("AGY Session Terheltség")
        self.setWindowFlags(Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.Tool)
        self.setStyleSheet("background-color: #111827; color: #e5e7eb;")
        self.setFixedSize(490, 80)
        self.move(24, 24)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 5, 8, 5)
        lay.setSpacing(3)

        top = QHBoxLayout()
        self.lbl_title = QLabel("AGY: —")
        self.lbl_title.setStyleSheet("font-family: monospace; font-size: 11px; font-weight: bold;")
        top.addWidget(self.lbl_title)
        top.addStretch()

        self.btn_compact = QPushButton("Session Compact")
        self.btn_compact.setToolTip("/compact parancs másolása vágólapra (Ctrl+V a chatben)")
        self.btn_compact.setStyleSheet(
            "background-color: #1e3a8a; color: #dbeafe; border: 1px solid #3b82f6; "
            "font-family: monospace; font-size: 10px; font-weight: bold; padding: 1px 7px;"
        )
        self.btn_compact.clicked.connect(self.copy_compact)
        top.addWidget(self.btn_compact)

        self.btn_scale = QPushButton("Skála: 250k")
        self.btn_scale.setStyleSheet(
            "background-color: #1f2937; color: #93c5fd; border: 1px solid #374151; "
            "font-family: monospace; font-size: 10px; font-weight: bold; padding: 1px 6px;"
        )
        self.btn_scale.clicked.connect(self.toggle_scale)
        top.addWidget(self.btn_scale)
        lay.addLayout(top)

        self.bar = ZoneBar(self)
        lay.addWidget(self.bar)

        self.lbl_status = QLabel("Betöltés...")
        self.lbl_status.setStyleSheet("font-family: monospace; font-size: 10px; font-weight: bold;")
        lay.addWidget(self.lbl_status)

        # Tálcaikon (System Tray)
        self.tray = QSystemTrayIcon(icon, self)
        tray_menu = QMenu()
        act_toggle = QAction("Mutat / Elrejt", self)
        act_toggle.triggered.connect(self.toggle_visibility)
        act_compact = QAction("Session Compact (/compact másolása)", self)
        act_compact.triggered.connect(self.copy_compact)
        act_scale = QAction("Skála váltás (250k / 1M)", self)
        act_scale.triggered.connect(self.toggle_scale)
        act_quit = QAction("Kilépés", self)
        act_quit.triggered.connect(self.app.quit)
        tray_menu.addAction(act_toggle)
        tray_menu.addAction(act_compact)
        tray_menu.addAction(act_scale)
        tray_menu.addSeparator()
        tray_menu.addAction(act_quit)
        self.tray.setContextMenu(tray_menu)
        self.tray.activated.connect(self._on_tray_activated)
        self.tray.show()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(1500)
        self.refresh()

    def _on_tray_activated(self, reason):
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.toggle_visibility()

    def toggle_visibility(self):
        if self.isVisible():
            self.hide()
        else:
            self.show()
            self.raise_()

    def closeEvent(self, event):
        event.ignore()
        self.hide()

    def copy_compact(self):
        QApplication.clipboard().setText("/compact")
        self._compact_flash_until = time.time() + 2.5
        self.lbl_status.setText("Vágólapra másolva: /compact -> Ctrl+V + Enter a chatben!")
        self.lbl_status.setStyleSheet(
            "font-family: monospace; font-size: 10px; font-weight: bold; color: #38bdf8;"
        )

    def toggle_scale(self):
        self.limit_tokens = 1_000_000 if self.limit_tokens == 250_000 else 250_000
        lbl = "1M" if self.limit_tokens == 1_000_000 else "250k"
        self.btn_scale.setText(f"Skála: {lbl}")
        self.refresh()

    def refresh(self):
        conv_short, path = find_latest_transcript()
        st = read_token_stats(path)
        ctx = st["ctx_tokens"]
        ratio = min(1.0, ctx / max(1, self.limit_tokens))
        pct = min(100.0, (ctx / max(1, self.limit_tokens)) * 100.0)

        color, zone_txt = ZONES[-1][1], ZONES[-1][2]
        for thr, col, zt in ZONES:
            if ratio <= thr:
                color, zone_txt = col, zt
                break

        self.lbl_title.setText(
            f"AGY [{conv_short}] | Ctx: {ctx/1000:.1f}k ({pct:.0f}%) | Körök: {st['turns']}"
        )
        if time.time() >= self._compact_flash_until:
            self.lbl_status.setText(
                f"{zone_txt} | Σ+{st['cum_new_in']/1000:.0f}k / -{st['cum_out']/1000:.1f}k tok"
            )
            self.lbl_status.setStyleSheet(
                f"font-family: monospace; font-size: 10px; font-weight: bold; color: {color};"
            )
        self.tray.setToolTip(f"AGY [{conv_short}]: {ctx/1000:.1f}k ({pct:.0f}%) — {zone_txt}")
        self.bar.set_value(ratio, color)


def main():
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    win = SessionGaugeWindow(app)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
