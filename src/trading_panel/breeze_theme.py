#!/usr/bin/env python3
"""
Breeze Dark Theme — KDE Plasma 6 Breeze sötét téma PyQt6-hoz.
"""
from PyQt6.QtGui import QPalette, QColor
from PyQt6.QtCore import Qt, QObject, QEvent
from PyQt6.QtWidgets import (
    QWidget, QHBoxLayout, QPushButton, QAbstractSpinBox, QSizePolicy,
)


class BreezeColors:
    BG_WINDOW     = "#232629"
    BG_CARD       = "#2d3337"
    BG_BASE       = "#1b1e20"
    BG_BUTTON     = "#31363b"
    BG_BUTTON_HOV = "#3b4148"
    BG_ALT        = "#272b2e"
    ACCENT        = "#3daee9"
    ACCENT_HOV    = "#5cb4ea"
    ACCENT_PRESSED= "#2c92c9"
    TEXT          = "#eff0f1"
    TEXT_DIM      = "#bdc3c7"
    TEXT_MUTED    = "#898d91"
    SUCCESS       = "#27ae60"
    SUCCESS_HOV   = "#2ecc71"
    DANGER        = "#da4453"
    DANGER_HOV    = "#e74c3c"
    WARNING       = "#fdbc4b"
    WARNING_HOV   = "#f39c12"
    BUY_COLOR     = "#3daee9"
    SELL_COLOR    = "#f39c12"
    FIRE_COLOR    = "#27ae60"
    CEASE_COLOR   = "#da4453"
    BORDER        = "#454851"
    BORDER_LIGHT  = "#5a5e62"
    SEPARATOR     = "#31363b"

    # ── Strategy Toggle Colors (eredeti EA szerint) ──
    MODE_STOP       = "#da4453"   # STOP/Breakout (narancs-vörös, clrOrangeRed)
    MODE_STOP_HOV   = "#e74c3c"
    MODE_LIMIT      = "#3daee9"   # LIMIT/Revert (kék, clrCornflowerBlue → ACCENT)
    MODE_LIMIT_HOV  = "#5cb4ea"
    ENTRY_PENDING_C = "#31363b"   # PENDING (szürke, clrDimGray → BG_BUTTON)
    ENTRY_PENDING_H = "#3b4148"
    ENTRY_MARKET_C  = "#da4453"   # MARKET/Instant (piros, clrRed → DANGER)
    ENTRY_MARKET_H  = "#e74c3c"

    # ── Fire Action Colors (eredeti EA szerint — javítva!) ──
    FIRE_TRAP_C     = "#da4453"   # FIRE TRAP (piros, clrRed)
    FIRE_TRAP_H     = "#e74c3c"
    FIRE_BUY_C      = "#228B22"   # FIRE BUY (erdei zöld, ForestGreen)
    FIRE_BUY_H      = "#2E8B57"   # hover (SeaGreen — világosabb)
    FIRE_SELL_C     = "#B22222"   # FIRE SELL (téglavörös, FireBrick)
    FIRE_SELL_H     = "#CD5C5C"   # hover (IndianRed — világosabb)
    CEASE_FIRE_C    = "#f39c12"   # CEASE FIRE (narancs, clrOrange → WARNING)
    CEASE_FIRE_H    = "#fdbc4b"
    CLOSE_PROFIT_C  = "#228B22"   # CLOSE PROFIT (erdei zöld, ForestGreen)
    CLOSE_PROFIT_H  = "#2E8B57"

    # ── 3D / térhatású árnyalatok (gradient-ekhez) ──
    # Minden színhez egy világosabb (top highlight) és sötétebb (bottom shadow) verzió
    BG_BUTTON_TOP    = "#3a4045"   # gomb teteje (világosabb = kiemelkedik)
    BG_BUTTON_BOT    = "#282c30"   # gomb alja (sötétebb = árnyék)
    BG_BUTTON_HOV_TOP= "#444b51"
    BG_BUTTON_HOV_BOT= "#2e3338"
    BG_CARD_TOP      = "#32383d"   # kártya/panel teteje
    BG_CARD_BOT      = "#282d31"   # kártya/panel alja
    BG_BASE_INSET    = "#151718"   # spinbox beágyazott (mélyebb mint BG_BASE)
    # Accent gradient
    ACCENT_TOP       = "#4dbcf0"
    ACCENT_BOT       = "#2d96c2"
    ACCENT_PRESSED_TOP = "#2c92c9"
    ACCENT_PRESSED_BOT = "#1d709a"
    # Fire/Buy/Sell gradient-ek
    FIRE_BUY_TOP     = "#2ea33f"
    FIRE_BUY_BOT     = "#1a7a2c"
    FIRE_BUY_PRESSED_TOP = "#228B22"
    FIRE_BUY_PRESSED_BOT = "#155f1a"
    FIRE_SELL_TOP    = "#cc3333"
    FIRE_SELL_BOT    = "#991a1a"
    FIRE_SELL_PRESSED_TOP = "#B22222"
    FIRE_SELL_PRESSED_BOT = "#7a1414"
    FIRE_TRAP_TOP    = "#e85556"
    FIRE_TRAP_BOT    = "#b83334"
    FIRE_TRAP_PRESSED_TOP = "#da4453"
    FIRE_TRAP_PRESSED_BOT = "#a32f3a"
    CEASE_TOP        = "#f5a530"
    CEASE_BOT        = "#c2780f"
    CEASE_PRESSED_TOP = "#f39c12"
    CEASE_PRESSED_BOT = "#b3720c"
    # Kártya border (top highlight + bottom shadow)
    CARD_BORDER_TOP    = "#3d4348"
    CARD_BORDER_BOT    = "#1e2124"
    # Spinbox border (inset = sötétebb fent, világosabb lent = bemélyedő)
    SPIN_BORDER_TOP    = "#1a1d1f"
    SPIN_BORDER_BOT    = "#454851"


def get_breeze_palette() -> QPalette:
    p = QPalette()
    c = BreezeColors
    bg_win   = QColor(c.BG_WINDOW)
    bg_base  = QColor(c.BG_BASE)
    bg_btn   = QColor(c.BG_BUTTON)
    bg_card  = QColor(c.BG_CARD)
    text     = QColor(c.TEXT)
    text_dim = QColor(c.TEXT_DIM)
    accent   = QColor(c.ACCENT)
    border   = QColor(c.BORDER)
    for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
        p.setColor(group, QPalette.ColorRole.Window, bg_win)
        p.setColor(group, QPalette.ColorRole.WindowText, text)
        p.setColor(group, QPalette.ColorRole.Base, bg_base)
        p.setColor(group, QPalette.ColorRole.AlternateBase, bg_card)
        p.setColor(group, QPalette.ColorRole.Text, text)
        p.setColor(group, QPalette.ColorRole.Button, bg_btn)
        p.setColor(group, QPalette.ColorRole.ButtonText, text)
        p.setColor(group, QPalette.ColorRole.Highlight, accent)
        p.setColor(group, QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
        p.setColor(group, QPalette.ColorRole.ToolTipBase, bg_btn)
        p.setColor(group, QPalette.ColorRole.ToolTipText, text)
        p.setColor(group, QPalette.ColorRole.PlaceholderText, text_dim)
        p.setColor(group, QPalette.ColorRole.Link, accent)
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Window, bg_win)
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, text_dim)
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Base, bg_card)
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, text_dim)
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Button, bg_card)
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, text_dim)
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Highlight, border)
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.HighlightedText, text_dim)
    return p


# ─── QSS STYLESHEET ──────────────────────────────────────────────────────────

_BREEZE_QSS_PARTS = []

_BREEZE_QSS_PARTS.append(f"""
/* ══ BREEZE DARK QSS — KDE Plasma 6 ════════════════════════════════════════ */
QWidget {{
    background-color: {BreezeColors.BG_WINDOW};
    color: {BreezeColors.TEXT};
    font-family: "Noto Sans", "Sans Serif", "DejaVu Sans";
    font-size: 13px;
}}
QMainWindow {{ background-color: {BreezeColors.BG_WINDOW}; }}
QScrollArea {{ background-color: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background-color: transparent; }}
QScrollBar:vertical {{
    background: {BreezeColors.BG_WINDOW}; width: 10px; border: none; margin: 0;
}}
QScrollBar::handle:vertical {{
    background: {BreezeColors.BG_BUTTON}; min-height: 30px; border-radius: 5px;
}}
QScrollBar::handle:vertical:hover {{ background: {BreezeColors.BORDER_LIGHT}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar:horizontal {{
    background: {BreezeColors.BG_WINDOW}; height: 10px; border: none; margin: 0;
}}
QScrollBar::handle:horizontal {{
    background: {BreezeColors.BG_BUTTON}; min-width: 30px; border-radius: 5px;
}}
QScrollBar::handle:horizontal:hover {{ background: {BreezeColors.BORDER_LIGHT}; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}

QGroupBox {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.BG_CARD_TOP}, stop:1 {BreezeColors.BG_CARD_BOT});
    border: 1px solid {BreezeColors.BORDER};
    border-top: 1px solid {BreezeColors.CARD_BORDER_TOP};
    border-bottom: 1px solid {BreezeColors.CARD_BORDER_BOT};
    border-radius: 5px;
    margin-top: 14px; padding: 10px 8px 8px 8px;
    font-weight: bold; color: {BreezeColors.TEXT_DIM}; font-size: 11px;
}}
QGroupBox::title {{
    subcontrol-origin: margin; subcontrol-position: top left;
    left: 8px; padding: 0 4px;
    background-color: {BreezeColors.BG_WINDOW};
    color: {BreezeColors.ACCENT}; font-size: 11px;
}}
QLabel {{ background: transparent; color: {BreezeColors.TEXT}; }}
QLabel[cssClass="title"] {{
    font-size: 18px; font-weight: bold; color: {BreezeColors.TEXT}; padding: 4px 0;
}}
QLabel[cssClass="section"] {{
    font-size: 14px; font-weight: bold; color: {BreezeColors.ACCENT}; padding: 2px 0;
}}
QLabel[cssClass="dim"] {{ color: {BreezeColors.TEXT_DIM}; font-size: 12px; }}
QLabel[cssClass="value"] {{
    font-size: 16px; font-weight: bold;
    font-family: "Noto Sans Mono", "DejaVu Sans Mono", "Monospace";
}}
QLabel[cssClass="value_pos"] {{
    font-size: 16px; font-weight: bold; color: {BreezeColors.SUCCESS};
    font-family: "Noto Sans Mono", "DejaVu Sans Mono", "Monospace";
}}
QLabel[cssClass="value_neg"] {{
    font-size: 16px; font-weight: bold; color: {BreezeColors.DANGER};
    font-family: "Noto Sans Mono", "DejaVu Sans Mono", "Monospace";
}}
/* Account stats grid — kisebb betű (13px) hogy 6 sor elférjen */
QLabel[cssClass="stat_dim"] {{ color: {BreezeColors.TEXT_DIM}; font-size: 11px; }}
QLabel[cssClass="stat_value"] {{
    font-size: 13px; font-weight: bold;
    font-family: "Noto Sans Mono", "DejaVu Sans Mono", "Monospace";
}}
QLabel[cssClass="stat_value_pos"] {{
    font-size: 13px; font-weight: bold; color: {BreezeColors.SUCCESS};
    font-family: "Noto Sans Mono", "DejaVu Sans Mono", "Monospace";
}}
QLabel[cssClass="stat_value_neg"] {{
    font-size: 13px; font-weight: bold; color: {BreezeColors.DANGER};
    font-family: "Noto Sans Mono", "DejaVu Sans Mono", "Monospace";
}}
""")

_BREEZE_QSS_PARTS.append(f"""
/* ── QPushButton ──────────────────────────────────────────────────────────── */
/* EMBOSS (CSS bevel): világos felső border + sötét alsó border = 3D kiemelkedés.
   A drop shadow-t QGraphicsDropShadowEffect adja (_apply_emboss), mert a Qt
   Style Sheets nem támogatja a box-shadow tulajdonságot. */
QPushButton {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.BG_BUTTON_TOP}, stop:1 {BreezeColors.BG_BUTTON_BOT});
    color: {BreezeColors.TEXT};
    border: 1px solid {BreezeColors.BORDER};
    border-top: 3px solid {BreezeColors.CARD_BORDER_TOP};   /* világos = highlight fent */
    border-bottom: 3px solid {BreezeColors.CARD_BORDER_BOT}; /* sötét = shadow lent */
    border-radius: 5px; padding: 7px 18px; font-weight: bold; min-height: 18px;
}}
QPushButton:hover {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.BG_BUTTON_HOV_TOP}, stop:1 {BreezeColors.BG_BUTTON_HOV_BOT});
    border-color: {BreezeColors.BORDER_LIGHT};
    border-top-color: {BreezeColors.ACCENT};  /* hover = accent highlight fent */
}}
QPushButton:pressed {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.BG_BUTTON_BOT}, stop:1 {BreezeColors.BG_BUTTON_TOP});
    border-top: 3px solid {BreezeColors.CARD_BORDER_BOT};   /* pressed = invertál */
    border-bottom: 3px solid {BreezeColors.CARD_BORDER_TOP}; /* sötét fent = belenyomódik */
    padding-top: 9px; padding-bottom: 5px;  /* lenyomva = lejjebb csúszik */
}}
QPushButton:disabled {{
    background-color: {BreezeColors.BG_ALT}; color: {BreezeColors.TEXT_MUTED};
    border-color: {BreezeColors.SEPARATOR};
    border-top: 1px solid {BreezeColors.SEPARATOR};
    border-bottom: 1px solid {BreezeColors.SEPARATOR};
}}
QPushButton[cssClass="btn_fire"] {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.FIRE_BUY_TOP}, stop:1 {BreezeColors.FIRE_BUY_BOT});
    color: #ffffff;
    border: 1px solid {BreezeColors.FIRE_COLOR};
    border-top: 1px solid {BreezeColors.FIRE_BUY_TOP};
    border-bottom: 1px solid {BreezeColors.FIRE_BUY_PRESSED_BOT};
    border-radius: 5px; padding: 8px 24px; font-size: 14px; font-weight: bold;
}}
QPushButton[cssClass="btn_fire"]:hover {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #38b84a, stop:1 #20882f);
    border-top-color: #48c85a;
}}
QPushButton[cssClass="btn_fire"]:pressed {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.FIRE_BUY_PRESSED_BOT}, stop:1 {BreezeColors.FIRE_BUY_PRESSED_TOP});
    border-top: 1px solid {BreezeColors.FIRE_BUY_PRESSED_BOT};
    border-bottom: 1px solid {BreezeColors.FIRE_BUY_TOP};
    padding-top: 9px; padding-bottom: 7px;
}}
QPushButton[cssClass="btn_cease"] {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #e85556, stop:1 #b83334);
    color: #ffffff;
    border: 1px solid {BreezeColors.CEASE_COLOR};
    border-top: 1px solid #e85556;
    border-bottom: 1px solid #992020;
    border-radius: 5px; padding: 8px 24px; font-size: 14px; font-weight: bold;
}}
QPushButton[cssClass="btn_cease"]:hover {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #ef5d5e, stop:1 #c83a3b);
    border-top-color: #ff6060;
}}
QPushButton[cssClass="btn_cease"]:pressed {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #992020, stop:1 #b83334);
    border-top: 1px solid #992020; border-bottom: 1px solid #e85556;
    padding-top: 9px; padding-bottom: 7px;
}}
QPushButton[cssClass="btn_buy"] {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.ACCENT_TOP}, stop:1 {BreezeColors.ACCENT_BOT});
    color: #ffffff;
    border: 1px solid {BreezeColors.BUY_COLOR};
    border-top: 1px solid {BreezeColors.ACCENT_TOP};
    border-bottom: 1px solid {BreezeColors.ACCENT_PRESSED_BOT};
    border-radius: 5px; padding: 8px 24px; font-size: 14px; font-weight: bold;
}}
QPushButton[cssClass="btn_buy"]:hover {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #6cc4f2, stop:1 #3da6d2);
    border-top-color: #7dd0fa;
}}
QPushButton[cssClass="btn_buy"]:pressed {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.ACCENT_PRESSED_BOT}, stop:1 {BreezeColors.ACCENT_PRESSED_TOP});
    border-top: 1px solid {BreezeColors.ACCENT_PRESSED_BOT};
    border-bottom: 1px solid {BreezeColors.ACCENT_TOP};
    padding-top: 9px; padding-bottom: 7px;
}}
QPushButton[cssClass="btn_sell"] {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.CEASE_TOP}, stop:1 {BreezeColors.CEASE_BOT});
    color: #ffffff;
    border: 1px solid {BreezeColors.SELL_COLOR};
    border-top: 1px solid {BreezeColors.CEASE_TOP};
    border-bottom: 1px solid {BreezeColors.CEASE_PRESSED_BOT};
    border-radius: 5px; padding: 8px 24px; font-size: 14px; font-weight: bold;
}}
QPushButton[cssClass="btn_sell"]:hover {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #ffb840, stop:1 #d28810);
    border-top-color: #ffc850;
}}
QPushButton[cssClass="btn_sell"]:pressed {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.CEASE_PRESSED_BOT}, stop:1 {BreezeColors.CEASE_PRESSED_TOP});
    border-top: 1px solid {BreezeColors.CEASE_PRESSED_BOT};
    border-bottom: 1px solid {BreezeColors.CEASE_TOP};
    padding-top: 9px; padding-bottom: 7px;
}}
QPushButton[cssClass="btn_danger"] {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #e85556, stop:1 #b83334);
    color: #ffffff;
    border: 1px solid {BreezeColors.DANGER};
    border-top: 1px solid #e85556;
    border-bottom: 1px solid #992020;
    border-radius: 4px; padding: 4px 8px; font-size: 11px; font-weight: bold; min-height: 22px;
}}
QPushButton[cssClass="btn_danger"]:hover {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #ef5d5e, stop:1 #c83a3b);
    border-top-color: #ff6060;
}}
QPushButton[cssClass="btn_danger"]:pressed {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #b83334, stop:1 #e85556);
    border-top: 1px solid #992020; border-bottom: 1px solid #e85556;
    padding-top: 6px; padding-bottom: 4px;
}}
QPushButton[cssClass="btn_accent"] {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.ACCENT_TOP}, stop:1 {BreezeColors.ACCENT_BOT});
    color: #ffffff;
    border: 1px solid {BreezeColors.ACCENT};
    border-top: 2px solid {BreezeColors.ACCENT_TOP};
    border-bottom: 2px solid {BreezeColors.ACCENT_PRESSED_BOT};
    border-radius: 5px; padding: 3px 14px; font-weight: bold; min-height: 14px;
}}
QPushButton[cssClass="btn_accent"]:hover {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #6cc4f2, stop:1 #3da6d2);
    border-top-color: #7dd0fa;
}}
QPushButton[cssClass="btn_accent"]:pressed {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.ACCENT_PRESSED_BOT}, stop:1 {BreezeColors.ACCENT_PRESSED_TOP});
    border-top: 2px solid {BreezeColors.ACCENT_PRESSED_BOT};
    border-bottom: 2px solid {BreezeColors.ACCENT_TOP};
    padding-top: 4px; padding-bottom: 2px;
}}
QPushButton[cssClass="btn_close_row"] {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #e85556, stop:1 #b83334); color: #ffffff;
    border: 1px solid {BreezeColors.DANGER};
    border-top: 1px solid #e85556; border-bottom: 1px solid #992020;
    border-radius: 4px; padding: 3px 8px; font-size: 11px; font-weight: bold; min-width: 30px;
}}
QPushButton[cssClass="btn_close_row"]:hover {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #ef5d5e, stop:1 #c83a3b);
    border-top-color: #ff6060;
}}
QPushButton[cssClass="btn_close_row"]:pressed {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #992020, stop:1 #b83334);
    border-top: 1px solid #992020; border-bottom: 1px solid #e85556;
    padding-top: 4px; padding-bottom: 2px;
}}
""")

# ── Toggle buttons (MODE / ENTRY) + Fire action buttons + SL/TP toggle ──
_BREEZE_QSS_PARTS.append(f"""
/* MODE toggle — unchecked=STOP (piros), checked=LIMIT (kék) — térhatású */
QPushButton[cssClass="btn_mode"] {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #e85556, stop:1 #b83334);
    color: #ffffff;
    border: 2px solid {BreezeColors.MODE_STOP};
    border-top: 2px solid #e85556;
    border-bottom: 2px solid #992020;
    border-radius: 5px; padding: 3px 6px; font-size: 12px; font-weight: bold;
    min-width: 80px; min-height: 20px; max-height: 22px; text-align: center;
}}
QPushButton[cssClass="btn_mode"]:checked {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.ACCENT_TOP}, stop:1 {BreezeColors.ACCENT_BOT});
    border: 2px solid {BreezeColors.MODE_LIMIT};
    border-top: 2px solid {BreezeColors.ACCENT_TOP};
    border-bottom: 2px solid {BreezeColors.ACCENT_PRESSED_BOT};
}}
QPushButton[cssClass="btn_mode"]:hover {{ border-color: #ffffff; border-top-color: #ffffff; }}
QPushButton[cssClass="btn_mode"]:pressed {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #992020, stop:1 #b83334);
    padding-top: 4px; padding-bottom: 2px;
}}

/* ENTRY toggle — unchecked=PENDING (szürke), checked=MARKET (piros) — térhatású */
QPushButton[cssClass="btn_entry"] {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.ENTRY_PENDING_H}, stop:1 {BreezeColors.ENTRY_PENDING_C});
    color: {BreezeColors.TEXT};
    border: 2px solid {BreezeColors.BORDER_LIGHT};
    border-top: 2px solid {BreezeColors.BG_BUTTON_HOV};
    border-bottom: 2px solid {BreezeColors.BG_BASE};
    border-radius: 5px; padding: 3px 6px; font-size: 12px; font-weight: bold;
    min-width: 80px; min-height: 20px; max-height: 22px; text-align: center;
}}
QPushButton[cssClass="btn_entry"]:checked {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #e85556, stop:1 #b83334);
    border: 2px solid {BreezeColors.ENTRY_MARKET_C};
    border-top: 2px solid #e85556;
    border-bottom: 2px solid #992020;
    color: #ffffff;
}}
QPushButton[cssClass="btn_entry"]:hover {{ border-color: #ffffff; border-top-color: #ffffff; }}
QPushButton[cssClass="btn_entry"]:pressed {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.BG_BASE}, stop:1 {BreezeColors.BG_BUTTON});
    padding-top: 4px; padding-bottom: 2px;
}}

/* Fire action buttons (kompakt) — térhatású gradient */
QPushButton[cssClass="btn_fire_trap"] {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.FIRE_TRAP_TOP}, stop:1 {BreezeColors.FIRE_TRAP_BOT});
    color: #ffffff;
    border: 1px solid {BreezeColors.FIRE_TRAP_C};
    border-top: 1px solid {BreezeColors.FIRE_TRAP_TOP};
    border-bottom: 1px solid {BreezeColors.FIRE_TRAP_PRESSED_BOT};
    border-radius: 4px; padding: 4px 8px; font-size: 11px; font-weight: bold; min-height: 22px;
}}
QPushButton[cssClass="btn_fire_trap"]:hover {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #f06061, stop:1 #c83a3b);
    border-top-color: #ff7070;
}}
QPushButton[cssClass="btn_fire_trap"]:pressed {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.FIRE_TRAP_PRESSED_BOT}, stop:1 {BreezeColors.FIRE_TRAP_PRESSED_TOP});
    border-top: 1px solid {BreezeColors.FIRE_TRAP_PRESSED_BOT};
    border-bottom: 1px solid {BreezeColors.FIRE_TRAP_TOP};
    padding-top: 6px; padding-bottom: 4px;
}}
QPushButton[cssClass="btn_fire_buy"] {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.FIRE_BUY_TOP}, stop:1 {BreezeColors.FIRE_BUY_BOT});
    color: #ffffff;
    border: 1px solid {BreezeColors.FIRE_BUY_C};
    border-top: 1px solid {BreezeColors.FIRE_BUY_TOP};
    border-bottom: 1px solid {BreezeColors.FIRE_BUY_PRESSED_BOT};
    border-radius: 4px; padding: 4px 8px; font-size: 14px; font-weight: bold; min-height: 56px;
}}
QPushButton[cssClass="btn_fire_buy"]:hover {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #38b84a, stop:1 #20882f);
    border-top-color: #48c85a;
}}
QPushButton[cssClass="btn_fire_buy"]:pressed {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.FIRE_BUY_PRESSED_BOT}, stop:1 {BreezeColors.FIRE_BUY_PRESSED_TOP});
    border-top: 1px solid {BreezeColors.FIRE_BUY_PRESSED_BOT};
    border-bottom: 1px solid {BreezeColors.FIRE_BUY_TOP};
    padding-top: 11px; padding-bottom: 9px;
}}
QPushButton[cssClass="btn_fire_sell"] {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.FIRE_SELL_TOP}, stop:1 {BreezeColors.FIRE_SELL_BOT});
    color: #ffffff;
    border: 1px solid {BreezeColors.FIRE_SELL_C};
    border-top: 1px solid {BreezeColors.FIRE_SELL_TOP};
    border-bottom: 1px solid {BreezeColors.FIRE_SELL_PRESSED_BOT};
    border-radius: 4px; padding: 4px 8px; font-size: 14px; font-weight: bold; min-height: 56px;
}}
QPushButton[cssClass="btn_fire_sell"]:hover {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #d84343, stop:1 #a82020);
    border-top-color: #e85555;
}}
QPushButton[cssClass="btn_fire_sell"]:pressed {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.FIRE_SELL_PRESSED_BOT}, stop:1 {BreezeColors.FIRE_SELL_PRESSED_TOP});
    border-top: 1px solid {BreezeColors.FIRE_SELL_PRESSED_BOT};
    border-bottom: 1px solid {BreezeColors.FIRE_SELL_TOP};
    padding-top: 11px; padding-bottom: 9px;
}}
QPushButton[cssClass="btn_cease_fire"] {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.CEASE_TOP}, stop:1 {BreezeColors.CEASE_BOT});
    color: #ffffff;
    border: 1px solid {BreezeColors.CEASE_FIRE_C};
    border-top: 1px solid {BreezeColors.CEASE_TOP};
    border-bottom: 1px solid {BreezeColors.CEASE_PRESSED_BOT};
    border-radius: 4px; padding: 4px 8px; font-size: 11px; font-weight: bold; min-height: 22px;
}}
QPushButton[cssClass="btn_cease_fire"]:hover {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #ffb840, stop:1 #d28810);
    border-top-color: #ffc850;
}}
QPushButton[cssClass="btn_cease_fire"]:pressed {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.CEASE_PRESSED_BOT}, stop:1 {BreezeColors.CEASE_PRESSED_TOP});
    border-top: 1px solid {BreezeColors.CEASE_PRESSED_BOT};
    border-bottom: 1px solid {BreezeColors.CEASE_TOP};
    padding-top: 6px; padding-bottom: 4px;
}}
QPushButton[cssClass="btn_close_profit"] {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.FIRE_BUY_TOP}, stop:1 {BreezeColors.FIRE_BUY_BOT});
    color: #ffffff;
    border: 1px solid {BreezeColors.CLOSE_PROFIT_C};
    border-top: 1px solid {BreezeColors.FIRE_BUY_TOP};
    border-bottom: 1px solid {BreezeColors.FIRE_BUY_PRESSED_BOT};
    border-radius: 4px; padding: 4px 8px; font-size: 11px; font-weight: bold; min-height: 22px;
}}
QPushButton[cssClass="btn_close_profit"]:hover {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #38b84a, stop:1 #20882f);
    border-top-color: #48c85a;
}}
QPushButton[cssClass="btn_close_profit"]:pressed {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.FIRE_BUY_PRESSED_BOT}, stop:1 {BreezeColors.FIRE_BUY_PRESSED_TOP});
    border-top: 1px solid {BreezeColors.FIRE_BUY_PRESSED_BOT};
    border-bottom: 1px solid {BreezeColors.FIRE_BUY_TOP};
    padding-top: 6px; padding-bottom: 4px;
}}

/* Strategy Buy/Sell gombok (RAG optimalizált) — teljes gradient + 3D árnyék keret */
QPushButton[cssClass="btn_strat_buy"] {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.FIRE_BUY_TOP}, stop:1 {BreezeColors.FIRE_BUY_BOT});
    color: #ffffff;
    border: 1px solid {BreezeColors.FIRE_BUY_C};
    border-top: 2px solid {BreezeColors.FIRE_BUY_TOP};
    border-bottom: 2px solid {BreezeColors.FIRE_BUY_PRESSED_BOT};
    border-radius: 4px; padding: 4px 8px; font-size: 14px; font-weight: bold; min-height: 56px;
}}
QPushButton[cssClass="btn_strat_buy"]:hover {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #38b84a, stop:1 #20882f);
    border-top-color: #48c85a;
}}
QPushButton[cssClass="btn_strat_buy"]:pressed {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.FIRE_BUY_PRESSED_BOT}, stop:1 {BreezeColors.FIRE_BUY_PRESSED_TOP});
    border-top: 1px solid {BreezeColors.FIRE_BUY_PRESSED_BOT};
    border-bottom: 1px solid {BreezeColors.FIRE_BUY_TOP};
    padding-top: 6px; padding-bottom: 4px;
}}
QPushButton[cssClass="btn_strat_sell"] {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.FIRE_SELL_TOP}, stop:1 {BreezeColors.FIRE_SELL_BOT});
    color: #ffffff;
    border: 1px solid {BreezeColors.FIRE_SELL_C};
    border-top: 2px solid {BreezeColors.FIRE_SELL_TOP};
    border-bottom: 2px solid {BreezeColors.FIRE_SELL_PRESSED_BOT};
    border-radius: 4px; padding: 4px 8px; font-size: 14px; font-weight: bold; min-height: 56px;
}}
QPushButton[cssClass="btn_strat_sell"]:hover {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #d84343, stop:1 #a82020);
    border-top-color: #e85555;
}}
QPushButton[cssClass="btn_strat_sell"]:pressed {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.FIRE_SELL_PRESSED_BOT}, stop:1 {BreezeColors.FIRE_SELL_PRESSED_TOP});
    border-top: 1px solid {BreezeColors.FIRE_SELL_PRESSED_BOT};
    border-bottom: 1px solid {BreezeColors.FIRE_SELL_TOP};
    padding-top: 6px; padding-bottom: 4px;
}}

/* SL/TP mode toggle buttons (positions window) — térhatású */
QPushButton[cssClass="btn_sltp"] {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.BG_BUTTON_TOP}, stop:1 {BreezeColors.BG_BUTTON_BOT});
    color: {BreezeColors.TEXT_DIM};
    border: 1px solid {BreezeColors.BORDER};
    border-top: 1px solid {BreezeColors.CARD_BORDER_TOP};
    border-bottom: 1px solid {BreezeColors.CARD_BORDER_BOT};
    border-radius: 4px; padding: 3px 10px; font-size: 11px; font-weight: bold; min-height: 20px;
}}
QPushButton[cssClass="btn_sltp"]:checked {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.ACCENT_TOP}, stop:1 {BreezeColors.ACCENT_BOT});
    color: #ffffff;
    border: 1px solid {BreezeColors.ACCENT};
    border-top: 1px solid {BreezeColors.ACCENT_TOP};
    border-bottom: 1px solid {BreezeColors.ACCENT_PRESSED_BOT};
}}
QPushButton[cssClass="btn_sltp"]:hover {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.BG_BUTTON_HOV_TOP}, stop:1 {BreezeColors.BG_BUTTON_HOV_BOT});
    border-color: {BreezeColors.BORDER_LIGHT};
    border-top-color: {BreezeColors.ACCENT};
}}
QPushButton[cssClass="btn_sltp"]:pressed {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.BG_BUTTON_BOT}, stop:1 {BreezeColors.BG_BUTTON_TOP});
    border-top: 1px solid {BreezeColors.CARD_BORDER_BOT};
    border-bottom: 1px solid {BreezeColors.CARD_BORDER_TOP};
    padding-top: 4px; padding-bottom: 2px;
}}
""")

_BREEZE_QSS_PARTS.append(f"""
/* ── QAbstractSpinBox / QDoubleSpinBox / QSpinBox ────────────────────────── */
/* Beágyazott (inset) megjelenés — sötétebb fent, világosabb lent = bemélyedő */
QAbstractSpinBox {{
    background-color: {BreezeColors.BG_BASE_INSET}; color: {BreezeColors.TEXT};
    border: 1px solid {BreezeColors.BORDER}; border-radius: 4px; padding: 1px 18px 1px 4px;
    border-top: 1px solid {BreezeColors.SPIN_BORDER_TOP};
    border-bottom: 1px solid {BreezeColors.SPIN_BORDER_BOT};
    selection-background-color: {BreezeColors.ACCENT}; selection-color: #ffffff;
    min-height: 16px; font-size: 11px;
}}
QAbstractSpinBox:hover {{
    border-color: {BreezeColors.BORDER_LIGHT};
    border-top-color: {BreezeColors.BORDER};
}}
QAbstractSpinBox:focus {{
    border-color: {BreezeColors.ACCENT};
    border-top-color: {BreezeColors.ACCENT};
}}
/* UP button */
QAbstractSpinBox::up-button {{
    subcontrol-origin: border; subcontrol-position: top right; width: 18px;
    border: none; border-left: 1px solid {BreezeColors.BORDER};
    border-bottom: 1px solid {BreezeColors.BORDER}; border-top-right-radius: 3px;
    background: {BreezeColors.BG_BUTTON};
}}
QAbstractSpinBox::up-button:hover {{ background: {BreezeColors.BG_BUTTON_HOV}; }}
QAbstractSpinBox::up-button:pressed {{ background: {BreezeColors.BG_ALT}; }}
/* UP arrow — SVG fájlból (data URI # karakter problémát okozott) */
QAbstractSpinBox::up-arrow {{
    image: url(/data/LGBM_copilot/src/trading_panel/icons/arrow_up.svg);
    width: 7px; height: 7px;
}}
QAbstractSpinBox::up-arrow:hover {{
    image: url(/data/LGBM_copilot/src/trading_panel/icons/arrow_up_hover.svg);
}}
/* DOWN button */
QAbstractSpinBox::down-button {{
    subcontrol-origin: border; subcontrol-position: bottom right; width: 18px;
    border: none; border-left: 1px solid {BreezeColors.BORDER};
    border-top: 1px solid {BreezeColors.BORDER}; border-bottom-right-radius: 3px;
    background: {BreezeColors.BG_BUTTON};
}}
QAbstractSpinBox::down-button:hover {{ background: {BreezeColors.BG_BUTTON_HOV}; }}
QAbstractSpinBox::down-button:pressed {{ background: {BreezeColors.BG_ALT}; }}
/* DOWN arrow — SVG fájlból */
QAbstractSpinBox::down-arrow {{
    image: url(/data/LGBM_copilot/src/trading_panel/icons/arrow_down.svg);
    width: 7px; height: 7px;
}}
QAbstractSpinBox::down-arrow:hover {{
    image: url(/data/LGBM_copilot/src/trading_panel/icons/arrow_down_hover.svg);
}}
/* Spinbox vízszintes [-] / [+] gombokkal — jobb oldali nyíl-hely felszabadítva (Qt6 NoButtons 1px bug bypass) */
QAbstractSpinBox[cssClass="spin_no_arrows"] {{
    padding: 1px 4px 1px 4px;
}}
QAbstractSpinBox[cssClass="spin_no_arrows"]::up-button,
QAbstractSpinBox[cssClass="spin_no_arrows"]::down-button {{
    width: 0px;
    border: none;
    background: transparent;
}}
QAbstractSpinBox[cssClass="spin_no_arrows"]::up-arrow,
QAbstractSpinBox[cssClass="spin_no_arrows"]::down-arrow {{
    image: none;
    width: 0px;
    height: 0px;
}}
QAbstractSpinBox[cssClass="spin_no_arrows"] QLineEdit {{
    border: none;
    padding: 0px 2px;
    background: transparent;
    color: {BreezeColors.TEXT};
}}
QAbstractSpinBox[cssClass="spin_no_arrows"] QLineEdit:disabled {{
    background: transparent;
    color: {BreezeColors.TEXT_MUTED};
}}
QPushButton[cssClass="btn_spin_step"] {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.BG_BUTTON_TOP}, stop:1 {BreezeColors.BG_BUTTON_BOT});
    color: {BreezeColors.TEXT};
    border: 1px solid {BreezeColors.BORDER};
    border-top: 1px solid {BreezeColors.CARD_BORDER_TOP};
    border-bottom: 1px solid {BreezeColors.CARD_BORDER_BOT};
    border-radius: 3px;
    padding: 0px;
    min-height: 18px;
    min-width: 18px;
    font-size: 13px;
    font-weight: bold;
}}
QPushButton[cssClass="btn_spin_step"]:hover {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.BG_BUTTON_HOV_TOP}, stop:1 {BreezeColors.BG_BUTTON_HOV_BOT});
    border-color: {BreezeColors.ACCENT};
    color: #ffffff;
}}
QPushButton[cssClass="btn_spin_step"]:pressed {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.BG_BUTTON_BOT}, stop:1 {BreezeColors.BG_BUTTON_TOP});
    border-top: 1px solid {BreezeColors.CARD_BORDER_BOT};
    border-bottom: 1px solid {BreezeColors.CARD_BORDER_TOP};
    padding: 0px;
}}
QPushButton[cssClass="btn_spin_step"]:disabled {{
    background-color: {BreezeColors.BG_ALT};
    color: {BreezeColors.TEXT_MUTED};
    border-color: {BreezeColors.SEPARATOR};
}}
QLineEdit {{
    background-color: {BreezeColors.BG_BASE}; color: {BreezeColors.TEXT};
    border: 1px solid {BreezeColors.BORDER}; border-radius: 3px; padding: 5px 6px;
    selection-background-color: {BreezeColors.ACCENT}; selection-color: #ffffff;
}}
QLineEdit:focus {{ border-color: {BreezeColors.ACCENT}; }}
QLineEdit:disabled {{
    background-color: {BreezeColors.BG_ALT}; color: {BreezeColors.TEXT_MUTED};
}}
QCheckBox {{ background: transparent; color: {BreezeColors.TEXT}; spacing: 6px; padding: 2px; }}
QCheckBox::indicator {{
    width: 16px; height: 16px; border: 1px solid {BreezeColors.BORDER_LIGHT};
    border-radius: 3px; background: {BreezeColors.BG_BASE};
}}
QCheckBox::indicator:hover {{ border-color: {BreezeColors.ACCENT}; }}
QCheckBox::indicator:checked {{
    background: {BreezeColors.ACCENT}; border-color: {BreezeColors.ACCENT}; border-radius: 3px;
}}
""")

_BREEZE_QSS_PARTS.append(f"""
/* ── QTableWidget — beágyazott panel egység ─────────────────────────────────── */
QTableWidget {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.BG_CARD_TOP}, stop:1 {BreezeColors.BG_CARD_BOT});
    alternate-background-color: {BreezeColors.BG_ALT};
    color: {BreezeColors.TEXT};
    border: 1px solid {BreezeColors.BORDER}; border-radius: 5px;
    border-top: 1px solid {BreezeColors.CARD_BORDER_TOP};
    border-bottom: 1px solid {BreezeColors.CARD_BORDER_BOT};
    gridline-color: {BreezeColors.SEPARATOR};
    selection-background-color: {BreezeColors.ACCENT}; selection-color: #ffffff; outline: 0;
}}
QTableWidget::item {{ padding: 3px 6px; border: none; }}
QTableWidget::item:selected {{
    background-color: {BreezeColors.ACCENT}; color: #ffffff;
}}
QTableWidget::item:hover {{ background-color: {BreezeColors.BG_BUTTON_HOV}; }}
QHeaderView {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.BG_BUTTON_TOP}, stop:1 {BreezeColors.BG_BUTTON});
    border: none;
    border-bottom: 1px solid {BreezeColors.CARD_BORDER_BOT};
}}
QHeaderView::section {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.BG_BUTTON_TOP}, stop:1 {BreezeColors.BG_BUTTON_BOT});
    color: {BreezeColors.TEXT_DIM};
    padding: 6px 8px; border: none; border-right: 1px solid {BreezeColors.BORDER};
    border-bottom: 1px solid {BreezeColors.CARD_BORDER_BOT};
    font-weight: bold; font-size: 12px;
}}
QHeaderView::section:hover {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {BreezeColors.BG_BUTTON_HOV_TOP}, stop:1 {BreezeColors.BG_BUTTON_HOV_BOT});
    color: {BreezeColors.TEXT};
}}
QFrame[cssClass="separator"] {{
    background-color: {BreezeColors.SEPARATOR}; max-height: 1px; min-height: 1px;
    border: none; margin: 4px 0;
}}
QToolTip {{
    background-color: {BreezeColors.BG_BUTTON}; color: {BreezeColors.TEXT};
    border: 1px solid {BreezeColors.BORDER_LIGHT}; border-radius: 3px;
    padding: 4px 8px; font-size: 12px;
}}
QStatusBar {{
    background-color: {BreezeColors.BG_CARD}; color: {BreezeColors.TEXT_DIM};
    border-top: 1px solid {BreezeColors.BORDER}; font-size: 12px;
}}
QStatusBar::item {{ border: none; }}
""")

BREEZE_QSS = "".join(_BREEZE_QSS_PARTS)


def apply_breeze_theme(app):
    """Alkalmazza a Breeze Dark témát a QApplication-re."""
    app.setPalette(get_breeze_palette())
    app.setStyleSheet(BREEZE_QSS)


class _SpinEnabledSync(QObject):
    """Szinkronizálja a spinbox enabled állapotát a mellette lévő [-] / [+] gombokra."""

    def __init__(self, spin: QAbstractSpinBox, btn_minus: QPushButton, btn_plus: QPushButton):
        super().__init__(spin)
        self._spin = spin
        self._btn_minus = btn_minus
        self._btn_plus = btn_plus

    def eventFilter(self, obj, event):
        if obj is self._spin and event.type() == QEvent.Type.EnabledChange:
            en = self._spin.isEnabled()
            self._btn_minus.setEnabled(en)
            self._btn_plus.setEnabled(en)
        return super().eventFilter(obj, event)


def wrap_spinbox_plus_minus(
    spin: QAbstractSpinBox,
    btn_w: int = 20,
    btn_h: int = 18,
) -> QWidget:
    """Becsomagolja a QSpinBox/QDoubleSpinBox-ot rejtett nyilakkal, mellette vízszintes [-] és [+] gombokkal."""
    spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
    spin.setProperty("cssClass", "spin_no_arrows")
    spin.setMinimumHeight(btn_h)
    spin.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    container = QWidget()
    container.setObjectName("spin_stepper_wrap")
    container.setStyleSheet("#spin_stepper_wrap { background: transparent; }")
    container.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    row = QHBoxLayout(container)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(2)
    row.addWidget(spin, 1)

    btn_minus = QPushButton("-")
    btn_plus = QPushButton("+")
    for btn, tip in ((btn_minus, "Csökkentés (-)"), (btn_plus, "Növelés (+)")):
        btn.setProperty("cssClass", "btn_spin_step")
        btn.setProperty("noEmboss", True)
        btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        btn.setFixedSize(btn_w, btn_h)
        btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn.setAutoRepeat(True)
        btn.setAutoRepeatDelay(300)
        btn.setAutoRepeatInterval(60)
        btn.setToolTip(tip)
        btn.setEnabled(spin.isEnabled())

    btn_minus.clicked.connect(spin.stepDown)
    btn_plus.clicked.connect(spin.stepUp)
    row.addWidget(btn_minus)
    row.addWidget(btn_plus)

    sync_filter = _SpinEnabledSync(spin, btn_minus, btn_plus)
    spin.installEventFilter(sync_filter)
    container._spin = spin
    container.btn_minus = btn_minus
    container.btn_plus = btn_plus
    container._sync_filter = sync_filter
    spin._stepper_container = container
    return container