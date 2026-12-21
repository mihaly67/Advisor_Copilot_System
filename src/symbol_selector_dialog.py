#!/usr/bin/env python3
"""
symbol_selector_dialog.py — Scalper Advisor Instrumentum Választó Felugró Ablak
================================================================================
Modern, sötét témájú felugró ablak az asztali indítóhoz: XAUUSD vagy BTCUSD választás.
Kimenet standard kimenetre: "XAUUSD", "BTCUSD" vagy kilépés (exit code 1 ha Mégse).
"""

import sys
from PyQt5.QtWidgets import (
    QApplication, QDialog, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFrame
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QIcon


class SymbolSelectorDialog(QDialog):
    def __init__(self):
        super().__init__()
        self.selected_symbol = None
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle("Scalper Copilot Advisor — Indító")
        self.setFixedSize(480, 290)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)

        # Sötét téma modern stílussal
        self.setStyleSheet("""
            QDialog {
                background-color: #1a1d21;
                border: 2px solid #3daee9;
                border-radius: 8px;
            }
            QLabel {
                color: #eff0f1;
            }
            QPushButton {
                border-radius: 6px;
                padding: 10px;
                font-weight: bold;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(14)

        # Címsor
        lbl_title = QLabel("⚡ Scalper Copilot Advisor")
        lbl_title.setStyleSheet("font-size: 18px; font-weight: bold; color: #3daee9;")
        lbl_title.setAlignment(Qt.AlignCenter)
        layout.addWidget(lbl_title)

        lbl_desc = QLabel("Válaszd ki, melyik instrumentummal induljon el a valószínűségi döntéshozó:")
        lbl_desc.setStyleSheet("font-size: 12px; color: #bdc3c7;")
        lbl_desc.setAlignment(Qt.AlignCenter)
        lbl_desc.setWordWrap(True)
        layout.addWidget(lbl_desc)

        # Gombok konténere
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(14)

        # XAUUSD gomb
        self.btn_xau = QPushButton("🥇 ARANY\nXAUUSD")
        self.btn_xau.setFixedHeight(85)
        self.btn_xau.setCursor(Qt.PointingHandCursor)
        self.btn_xau.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #b8860b, stop:1 #8b6508);
                color: #ffffff;
                font-size: 15px;
                font-weight: bold;
                border: 2px solid #ffd700;
                border-radius: 8px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #d4af37, stop:1 #b8860b);
                border: 2px solid #ffffff;
            }
            QPushButton:pressed {
                background-color: #705306;
            }
        """)
        self.btn_xau.clicked.connect(lambda: self.select("XAUUSD"))
        btn_layout.addWidget(self.btn_xau)

        # BTCUSD gomb
        self.btn_btc = QPushButton("₿ BITCOIN\nBTCUSD")
        self.btn_btc.setFixedHeight(85)
        self.btn_btc.setCursor(Qt.PointingHandCursor)
        self.btn_btc.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #e67e22, stop:1 #d35400);
                color: #ffffff;
                font-size: 15px;
                font-weight: bold;
                border: 2px solid #f39c12;
                border-radius: 8px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #f39c12, stop:1 #e67e22);
                border: 2px solid #ffffff;
            }
            QPushButton:pressed {
                background-color: #a04000;
            }
        """)
        self.btn_btc.clicked.connect(lambda: self.select("BTCUSD"))
        btn_layout.addWidget(self.btn_btc)

        layout.addLayout(btn_layout)

        # Lábléc: Mégse gomb
        foot_layout = QHBoxLayout()
        foot_layout.addStretch()

        btn_cancel = QPushButton("Mégse")
        btn_cancel.setFixedWidth(100)
        btn_cancel.setCursor(Qt.PointingHandCursor)
        btn_cancel.setStyleSheet("""
            QPushButton {
                background-color: #31363b;
                color: #a0a6ac;
                border: 1px solid #4d545b;
                border-radius: 5px;
                padding: 6px;
                font-size: 11px;
            }
            QPushButton:hover {
                background-color: #4d545b;
                color: #ffffff;
            }
        """)
        btn_cancel.clicked.connect(self.reject)
        foot_layout.addWidget(btn_cancel)

        layout.addLayout(foot_layout)

    def select(self, symbol: str):
        self.selected_symbol = symbol
        self.accept()


def main():
    app = QApplication(sys.argv)
    dlg = SymbolSelectorDialog()
    if dlg.exec_() == QDialog.Accepted and dlg.selected_symbol:
        print(dlg.selected_symbol)
        sys.exit(0)
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
