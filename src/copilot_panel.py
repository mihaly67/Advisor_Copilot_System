#!/usr/bin/env python3
"""
copilot_panel.py
================
PyQt6 Breeze Dark Copilot Vezérlő Panel (BTCUSD RL + SL Copilot):
  - Modell kapcsoló: Adv100 (100% ellenséges) vs Adv0 (tiszta piac)
  - Idősáv kapcsoló: Killzone Only vs 24h No-Killzone
  - Tanulás kapcsolók: SL (emberi MT5 tanulás) BE/KI, RL súlyfrissítés BE/KI
  - Belépési mód: Pending Only / Hybrid (Instant+Pending) / Instant Only
  - Teljes TP / SL / Kosár / Lot / Pending-geometria paraméterezés + Optuna presetek
  - Közvetlenül a /data/LGBM_copilot/state/copilot_config.json-t írja (újraindítás nélküli hot-reload)
"""

import json
import os
import signal
import subprocess
import sys
import time

V9_PREFS_PATH = "/data/LGBM_copilot/state/launcher_prefs.json"
V9_STATUS_PATH = "/data/LGBM_copilot/state/v9_guerrilla_status.json"
V9_RUNNER_PATH = "/data/LGBM_copilot/src/btc_v9_guerrilla/live_runner.py"
V9_PID_PATH = "/tmp/v9_guerrilla_BTCUSD.pid"
V9_LOG_PATH = "/tmp/v9_guerrilla_BTCUSD.log"

WM_ACAD_STATUS_PATH = "/data/LGBM_copilot/state/wingman_academy_status.json"
WM_ACAD_RUNNER_PATH = "/data/LGBM_copilot/src/wingman_academy/wingman_live_runner.py"
WM_ACAD_PID_PATH = "/tmp/wingman_academy_BTCUSD.pid"
WM_ACAD_LOG_PATH = "/tmp/wingman_academy_BTCUSD.log"

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSpinBox,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from copilot_config import (
    get_config_mtime,
    load_copilot_config,
    read_config_ack,
    save_copilot_config,
)
from commander_hud_formatter import (
    PLAYBOOK_ROLE_COLORS,
    extract_commander_snapshot,
    format_commander_hud_html,
    resolve_btc_hmm_truth,
)

DARK_QSS = """
QMainWindow, QWidget { background-color: #1b1e23; color: #eff0f1; font-family: 'Segoe UI', sans-serif; font-size: 11px; }
QGroupBox { border: 1px solid #3daee9; border-radius: 4px; margin-top: 4px; padding: 4px 4px 2px 4px; font-weight: bold; color: #3daee9; font-size: 10px; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 3px; }
QPushButton { background-color: #2a2e36; border: 1px solid #4d535e; border-radius: 3px; padding: 2px 6px; font-weight: bold; font-size: 11px; min-height: 17px; }
QPushButton:hover { border-color: #3daee9; }
QPushButton:checked { background-color: #2980b9; border-color: #3daee9; color: #ffffff; }
QDoubleSpinBox, QSpinBox { background-color: #23262d; border: 1px solid #4d535e; border-radius: 3px; padding: 0px 3px; color: #eff0f1; font-size: 11px; min-height: 17px; }
QComboBox { background-color: #23262d; border: 1px solid #4d535e; border-radius: 3px; padding: 1px 4px; color: #eff0f1; font-size: 11px; min-height: 18px; }
QCheckBox { spacing: 4px; font-weight: bold; font-size: 10px; }
QCheckBox::indicator { width: 12px; height: 12px; }
QScrollBar:vertical { background: #14161a; width: 10px; margin: 0px; border: 1px solid #31363b; }
QScrollBar::handle:vertical { background: #3daee9; min-height: 24px; border-radius: 4px; }
QScrollBar::handle:vertical:hover { background: #5dade2; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
"""


class CopilotControlPanel(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🎛️ BTCUSD Parancsnok & Copilot Vezérlő Panel (62d Fa-LGBM + 30d Mély-L2 TCN + MCTS)")
        self.setFixedSize(640, 788)
        self.cfg = load_copilot_config()
        # Alapértelmezetten STOP módban induljon, kivéve ha --preserve-state / COPILOT_PRESERVE_STATE=1 aktív
        preserve = ("--preserve-state" in sys.argv) or (os.environ.get("COPILOT_PRESERVE_STATE", "0") == "1")
        if (not preserve) and self.cfg.trading_enabled:
            self.cfg.trading_enabled = False
            save_copilot_config(self.cfg)
        self._cfg_mtime = get_config_mtime()
        self.active_symbol = self._detect_active_instrument()[0]
        self.v9_mode = self._load_v9_mode()
        self.wm_acad_mode = self._load_wm_acad_mode()
        self.wm_shield_mode = self._load_wm_shield_mode()
        self._build_ui()
        self._sync_from_cfg()
        self._update_instrument_banner()
        self._refresh_v9_stats(self.active_symbol)
        self._refresh_wm_acad_stats(self.active_symbol)

        self.status_timer = QTimer(self)
        self.status_timer.timeout.connect(self._refresh_status)
        self.status_timer.start(2500)

        self._ack_seq_pending = 0
        self._ack_sent_ts = 0.0
        self._ack_anim_step = 0
        self._ack_timer = QTimer(self)
        self._ack_timer.timeout.connect(self._poll_save_ack)
        self._reset_btn_timer = QTimer(self)
        self._reset_btn_timer.setSingleShot(True)
        self._reset_btn_timer.timeout.connect(self._reset_save_btn_style)

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        lay = QVBoxLayout(root)
        lay.setContentsMargins(7, 5, 7, 5)
        lay.setSpacing(3)

        # -1. AKTÍV INSTRUMENTUM ÉS MODELL KIJELZŐ (automatikus felismerés)
        self.lbl_instrument = QLabel("🎯 Aktív instrumentum: Érzékelés...")
        self.lbl_instrument.setStyleSheet(
            "background-color: #162433; color: #63b3ed; border: 1px solid #2b6cb0; "
            "border-radius: 4px; padding: 3px 8px; font-weight: bold; font-size: 11px;"
        )
        lay.addWidget(self.lbl_instrument)

        # -0.5. SZÁMLA & EREDMÉNY ÁLLAPOTSOR (közvetlenül a fejléc alatt)
        self.lbl_account_hud = QLabel("💰 Egyenleg: — | Tőke: — | P/L: — | Sess: — | Bank: — | Poz: 0 | 0W/0L")
        self.lbl_account_hud.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_account_hud.setStyleSheet(
            "background-color: #111827; color: #e2e8f0; border: 1px solid #38bdf8; "
            "border-radius: 4px; padding: 3px 8px; font-weight: bold; font-size: 11px;"
        )
        lay.addWidget(self.lbl_account_hud)

        # 0. FŐ BE / KI (START / STOP) KAPCSOLÓ + ÉBRESZTŐ GOMB
        h_top = QHBoxLayout()
        h_top.setSpacing(4)
        self.btn_master = QPushButton("⏸️ STOP — Kattints az INDÍTÁSHOZ")
        self.btn_master.setCheckable(True)
        self.btn_master.setFixedHeight(28)
        self.btn_master.clicked.connect(self._on_master_toggled)
        h_top.addWidget(self.btn_master, 3)

        self.btn_watch_only = QPushButton("👁️ Figyelés")
        self.btn_watch_only.setCheckable(True)
        self.btn_watch_only.setFixedHeight(28)
        self.btn_watch_only.setToolTip(
            "Csak Figyelés mód: a Trader fut és elemzi a piacot / naplóz, "
            "de nem nyit és nem módosít egyetlen pozíciót vagy pendinget sem."
        )
        self.btn_watch_only.clicked.connect(self._on_watch_only_toggled)
        h_top.addWidget(self.btn_watch_only, 1)

        self.btn_wake = QPushButton("⚡ ÉBRESZTŐ")
        self.btn_wake.setFixedHeight(28)
        self.btn_wake.setToolTip(
            "Azonnali ébresztő: bekapcsolja a Copilotot, elindítja a Tradert ha áll,\n"
            "és törli az összes belső várakozási időt (cooldown), hogy azonnal dolgozzon."
        )
        self.btn_wake.setStyleSheet(
            "QPushButton { background-color: #d35400; color: #ffffff; border: 2px solid #f39c12; border-radius: 4px; font-size: 11px; font-weight: bold; }"
            "QPushButton:hover { background-color: #e67e22; border-color: #ffffff; }"
        )
        self.btn_wake.clicked.connect(self._on_wake_clicked)
        h_top.addWidget(self.btn_wake, 1)
        lay.addLayout(h_top)

        # 0b. EMBERI KOSÁRFELÜGYELET (Auto Kosárzárás ON/OFF, Korai Vágás ON/OFF, Azonnali Kézi Kosárzárás)
        h_ovr = QHBoxLayout()
        h_ovr.setSpacing(4)
        self.btn_auto_basket = QPushButton("🔒 Auto Kosárzárás: BE")
        self.btn_auto_basket.setCheckable(True)
        self.btn_auto_basket.setFixedHeight(25)
        self.btn_auto_basket.setToolTip(
            "Bekapcsolva (BE): a robot / Trend Trailing / HARVEST_BASKET lezárja a kosárprofitot.\n"
            "Kikapcsolva (KI): NEM zárja le idő előtt a nyertes kosarat (emberi kontroll!), de a -$10 vészfék aktív marad."
        )
        self.btn_auto_basket.clicked.connect(self._on_auto_basket_toggled)
        h_ovr.addWidget(self.btn_auto_basket, 2)

        self.btn_abandon_early = QPushButton("✂️ Korai Vágás: BE")
        self.btn_abandon_early.setCheckable(True)
        self.btn_abandon_early.setFixedHeight(25)
        self.btn_abandon_early.setToolTip(
            "Bekapcsolva (BE): a Duelist vághat mély vesztő lábat (gyógyulás közben tiltva).\n"
            "Kikapcsolva (KI): teljes egyedi ABANDON_EARLY korai vágás tiltva."
        )
        self.btn_abandon_early.clicked.connect(self._on_abandon_early_toggled)
        h_ovr.addWidget(self.btn_abandon_early, 2)

        self.btn_manual_exit_only = QPushButton("✋ Csak Pilóta Zár (NO-SL): KI")
        self.btn_manual_exit_only.setCheckable(True)
        self.btn_manual_exit_only.setFixedHeight(25)
        self.btn_manual_exit_only.setToolTip(
            "Bekapcsolva (BE): a robot SEMMIT nem zárhat le önmagától (se nyerőben, se vesztőben),\n"
            "és Stop Loss / Take Profit módosítást sem tehet (NO-CLOSE + NO-SL).\n"
            "100% pilóta-kilépés (a 💰 Kosár Zárás Most gomb ettől még kézileg működik)."
        )
        self.btn_manual_exit_only.clicked.connect(self._on_manual_exit_only_toggled)
        h_ovr.addWidget(self.btn_manual_exit_only, 2)

        self.btn_wingman = QPushButton("🛡️ Szárnysegéd: BE")
        self.btn_wingman.setCheckable(True)
        self.btn_wingman.setFixedHeight(25)
        self.btn_wingman.setToolTip(
            "Bekapcsolva (BE): Szárnysegéd mód — 0 kézi pozíciónál csak készenlétben figyel;\n"
            "kézi belépésed esetén támogatja az irányod mozgó LIMIT-tel, védi a hátad ellen-STOP pajzzsal,\n"
            "és sosem zárja le a kézi pozícióidat!\n"
            "Kikapcsolva (KI): Önálló Parancsnok járőr mód."
        )
        self.btn_wingman.clicked.connect(self._on_wingman_toggled)
        h_ovr.addWidget(self.btn_wingman, 2)

        self.btn_manual_close = QPushButton("💰 Kosár Zárás Most")
        self.btn_manual_close.setFixedHeight(25)
        self.btn_manual_close.setToolTip(
            "Azonnali kézi kosárzárás! Lezárja a nyitott pozíciókat és a bot pendingeket,\n"
            "valamint szakértői tananyagként betáplálja a két RL agynak."
        )
        self.btn_manual_close.setStyleSheet(
            "QPushButton { background-color: #1f4e5f; color: #ffffff; border: 1px solid #38bdf8; border-radius: 4px; font-size: 11px; font-weight: bold; }"
            "QPushButton:hover { background-color: #0284c7; }"
        )
        self.btn_manual_close.clicked.connect(self._on_manual_close_clicked)
        h_ovr.addWidget(self.btn_manual_close, 2)
        lay.addLayout(h_ovr)

        # 0c. ELSZIGETELT SL DUELIST (KENTAUR) KÍSÉRLETI KAPCSOLÓ + ÉLŐ STATISZTIKA
        h_kentaur = QHBoxLayout()
        h_kentaur.setSpacing(4)
        self.btn_sl_duelist = QPushButton("🤺 SL Duelist (Kentaur): KI")
        self.btn_sl_duelist.setCheckable(True)
        self.btn_sl_duelist.setFixedHeight(24)
        self.btn_sl_duelist.setToolTip(
            "Elszigetelt Kentaur (Ember + MCTS Segéd) kísérlet!\n"
            "• 0 kézi pozíciónál NEM nyit önállóan.\n"
            "• Kézi pozíciód mellé csak támogatást + 1:1 hátvéd-pajzsot ad (a kézi jegy szent).\n"
            "• Külön naplóba írja a DD-büntetett csatákat (PnL - 0.5×MaxDD): sl_duelist_kentaur_<SYM>.jsonl.\n"
            "• Az autonóm V7B modell és tapasztalati fájl 100%-ban érintetlen marad!"
        )
        self.btn_sl_duelist.clicked.connect(self._on_sl_duelist_toggled)
        h_kentaur.addWidget(self.btn_sl_duelist, 3)

        self.lbl_kentaur_stats = QLabel("📊 Kentaur: 0 csata | Net: $0.00 | RiskAdj: +0.00")
        self.lbl_kentaur_stats.setStyleSheet(
            "background-color: #141720; color: #cbd5e1; border: 1px solid #475569; "
            "border-radius: 4px; padding: 2px 6px; font-size: 10px; font-weight: bold;"
        )
        self.lbl_kentaur_stats.setFixedHeight(24)
        h_kentaur.addWidget(self.lbl_kentaur_stats, 4)
        lay.addLayout(h_kentaur)

        # 0d. v9 GERILLA 5m (BTCUSD) — 3 KÖZVETLEN GOMB (KI / PAPÍR / DEMO) + ÉLŐ STÁTUSZ
        h_v9 = QHBoxLayout()
        h_v9.setSpacing(3)
        self.btn_v9_off = QPushButton("⚪ KI")
        self.btn_v9_off.setFixedHeight(24)
        self.btn_v9_off.setToolTip("v9 Gerilla 5m leállítása (alapértelmezett)")
        self.btn_v9_off.clicked.connect(lambda: self._set_v9_mode("off"))

        self.btn_v9_shadow = QPushButton("👁️ Papír")
        self.btn_v9_shadow.setFixedHeight(24)
        self.btn_v9_shadow.setToolTip("v9 Papír (Shadow): csak figyel és naplóz, 0 MT5 megbízás")
        self.btn_v9_shadow.clicked.connect(lambda: self._set_v9_mode("shadow"))

        self.btn_v9_demo = QPushButton("🧪 DEMO")
        self.btn_v9_demo.setFixedHeight(24)
        self.btn_v9_demo.setToolTip(
            "v9 DEMO (0.01 BTC/láb, max 2 láb): valódi MT5 Demo kereskedés.\n"
            "Automatikusan leállítja a régi smc_live_trader-t!\n"
            "Kemény fékek: $12 spread-kapu, -$35 napi limit, 20p időstop."
        )
        self.btn_v9_demo.clicked.connect(lambda: self._set_v9_mode("demo"))
        self.btn_v9_guerrilla = self.btn_v9_demo

        h_v9.addWidget(self.btn_v9_off, 1)
        h_v9.addWidget(self.btn_v9_shadow, 1)
        h_v9.addWidget(self.btn_v9_demo, 1)

        self.lbl_v9_stats = QLabel("⚔️ v9 5m: KI | Kattints: Papír / Demo")
        self.lbl_v9_stats.setStyleSheet(
            "background-color: #141720; color: #cbd5e1; border: 1px solid #475569; "
            "border-radius: 4px; padding: 2px 6px; font-size: 10px; font-weight: bold;"
        )
        self.lbl_v9_stats.setFixedHeight(24)
        h_v9.addWidget(self.lbl_v9_stats, 4)
        lay.addLayout(h_v9)

        # 0e. WINGMAN ACADEMY 5m+2m/3m — 4 GOMB (KI / Papír / Demo Vizsga / Demo Wingman)
        h_wm = QHBoxLayout()
        h_wm.setSpacing(3)
        self.btn_wm_off = QPushButton("⚪ KI")
        self.btn_wm_off.setFixedHeight(24)
        self.btn_wm_off.setToolTip("Wingman Academy leállítása (alapértelmezett)")
        self.btn_wm_off.clicked.connect(lambda: self._set_wm_acad_mode("off"))

        self.btn_wm_paper = QPushButton("👁️ Papír")
        self.btn_wm_paper.setFixedHeight(24)
        self.btn_wm_paper.setToolTip("Academy Papír: 0 MT5 megbízás, 5m+3m/2m iránytű és csapkodás-figyelés")
        self.btn_wm_paper.clicked.connect(lambda: self._set_wm_acad_mode("paper"))

        self.btn_wm_exam = QPushButton("🧪 Demo Vizsga")
        self.btn_wm_exam.setFixedHeight(24)
        self.btn_wm_exam.setToolTip(
            "Academy Demo Vizsga (0.01 BTC): 0.25xATR 2p visszahúzás + C (-$70@2p).\n"
            "A/B korai ráépítés CSAPKODÓ piacon AUTOMATIKUSAN TILTÓDVA!"
        )
        self.btn_wm_exam.clicked.connect(lambda: self._set_wm_acad_mode("demo_exam"))

        self.btn_wm_wingman = QPushButton("🛡️ Demo Wingman")
        self.btn_wm_wingman.setFixedHeight(24)
        self.btn_wm_wingman.setToolTip(
            "Academy Demo Wingman: 0 önálló első belépés, kézi pozíció SZENT!\n"
            "Támogatás + C figyelmeztetés + csapkodás-védett A/B segédlet."
        )
        self.btn_wm_wingman.clicked.connect(lambda: self._set_wm_acad_mode("demo_wingman"))

        for _b in (self.btn_wm_off, self.btn_wm_paper, self.btn_wm_exam, self.btn_wm_wingman):
            h_wm.addWidget(_b, 1)

        self.btn_wm_radar_v1 = QPushButton("📡 V1")
        self.btn_wm_radar_v1.setFixedHeight(24)
        self.btn_wm_radar_v1.setToolTip(
            "V1 régi Advisor Radar (összehasonlításra: advisor_window.py, csak olvasás)."
        )
        self.btn_wm_radar_v1.setStyleSheet(
            "QPushButton { background-color: #262a30; color: #cbd5e1; border: 1px solid #64748b; "
            "border-radius: 4px; font-size: 10px; font-weight: bold; }"
            "QPushButton:hover { background-color: #334155; color: #ffffff; }"
        )
        self.btn_wm_radar_v1.clicked.connect(self._on_open_radar_v1)

        self.btn_wm_radar_v2 = QPushButton("📡 V2")
        self.btn_wm_radar_v2.setFixedHeight(24)
        self.btn_wm_radar_v2.setToolTip(
            "V2 elmentett Academy / LGBM-PRO Radar archívum (összehasonlításra, csak olvasás)."
        )
        self.btn_wm_radar_v2.setStyleSheet(
            "QPushButton { background-color: #232032; color: #c4b5fd; border: 1px solid #7c3aed; "
            "border-radius: 4px; font-size: 10px; font-weight: bold; }"
            "QPushButton:hover { background-color: #5b21b6; color: #ffffff; }"
        )
        self.btn_wm_radar_v2.clicked.connect(self._on_open_radar_v2)

        self.btn_wm_radar_v3 = QPushButton("📡 V3⭐")
        self.btn_wm_radar_v3.setFixedHeight(24)
        self.btn_wm_radar_v3.setToolTip(
            "V3 Hibrid Radar (6-HMM + TRA-TCN L1:32 + Meta SMC 1-15m + L2 DOM, aktív híd, csak olvasás)."
        )
        self.btn_wm_radar_v3.setStyleSheet(
            "QPushButton { background-color: #13363d; color: #67e8f9; border: 1.5px solid #06b6d4; "
            "border-radius: 4px; font-size: 10px; font-weight: bold; }"
            "QPushButton:hover { background-color: #0891b2; color: #ffffff; }"
        )
        self.btn_wm_radar_v3.clicked.connect(self._on_open_radar_v3)
        self.btn_wm_radar = self.btn_wm_radar_v3

        h_wm.addWidget(self.btn_wm_radar_v1, 1)
        h_wm.addWidget(self.btn_wm_radar_v2, 1)
        h_wm.addWidget(self.btn_wm_radar_v3, 1)

        self.cmb_wm_shield = QComboBox()
        self.cmb_wm_shield.setFixedHeight(24)
        self.cmb_wm_shield.setToolTip(
            "Hibrid Pajzs–Légzsák mód a kézi pozícióid védelmére:\n"
            "• Hibrid: Pajzsból indul, csapkodásban Légzsákra tágul, +$0,75 felett Nyerő-Pajzsra zár.\n"
            "• Pajzs: feszesebb védelem (40–82 pt).\n"
            "• Légzsák: tágabb védelem (78–128 pt).\n"
            "• Pajzs KI: nincs automatikus ellen-STOP pending."
        )
        self.cmb_wm_shield.addItem("🛡️🎈 Hibrid", "hybrid")
        self.cmb_wm_shield.addItem("🛡️ Pajzs", "pajzs")
        self.cmb_wm_shield.addItem("🎈 Légzsák", "legzsak")
        self.cmb_wm_shield.addItem("⚪ Pajzs KI", "off")
        _sh_idx = max(0, self.cmb_wm_shield.findData(getattr(self, "wm_shield_mode", "hybrid")))
        self.cmb_wm_shield.setCurrentIndex(_sh_idx)
        self.cmb_wm_shield.setStyleSheet(
            "QComboBox { background-color: #1c2430; color: #e2e8f0; border: 1px solid #475569; "
            "border-radius: 4px; font-size: 10px; font-weight: bold; padding-left: 4px; }"
        )
        self.cmb_wm_shield.currentIndexChanged.connect(self._on_wm_shield_changed)
        h_wm.addWidget(self.cmb_wm_shield, 1)

        self.lbl_wm_acad_stats = QLabel("🎓 Academy 5m+2/3m: KI | Válassz: Papír / Vizsga / Wingman")
        self.lbl_wm_acad_stats.setStyleSheet(
            "background-color: #141720; color: #cbd5e1; border: 1px solid #475569; "
            "border-radius: 4px; padding: 2px 6px; font-size: 10px; font-weight: bold;"
        )
        self.lbl_wm_acad_stats.setFixedHeight(24)
        h_wm.addWidget(self.lbl_wm_acad_stats, 4)
        lay.addLayout(h_wm)

        # 1 + 2. Modell, Idősáv, Meta & Belépési mód (egymás mellett, tömör elrendezés)
        h_top_cfg = QHBoxLayout()
        h_top_cfg.setSpacing(4)

        gb_mod = QGroupBox("1. AI Modell, Idősáv & Meta")
        g1 = QGridLayout(gb_mod)
        g1.setContentsMargins(4, 2, 4, 2)
        g1.setSpacing(2)
        self.btn_adv100 = QPushButton("🛡️ Adv100")
        self.btn_adv0 = QPushButton("🌊 Adv0")
        for b in (self.btn_adv100, self.btn_adv0):
            b.setCheckable(True)
        self.grp_mod = QButtonGroup(self)
        self.grp_mod.addButton(self.btn_adv100)
        self.grp_mod.addButton(self.btn_adv0)

        self.btn_kz = QPushButton("⏰ Killzone")
        self.btn_24h = QPushButton("🌐 24h")
        for b in (self.btn_kz, self.btn_24h):
            b.setCheckable(True)
        self.grp_kz = QButtonGroup(self)
        self.grp_kz.addButton(self.btn_kz)
        self.grp_kz.addButton(self.btn_24h)

        self.chk_sl = QCheckBox("👁️ SL Tanulás")
        self.chk_rl = QCheckBox("🧠 RL Frissítés")
        self.chk_duelist = QCheckBox("⚔️ XAU Tactical Duelist")
        self.chk_duelist.setToolTip(
            "XAUUSD / örökölt ellenséges LP-MCTS aréna (PPO + PUCT-MCTS).\n"
            "BTCUSD-n a 🌲⚔️ BTC Fa-LGBM+MCTS veszi át az irányítást."
        )
        self.chk_btc_lgbm_mcts = QCheckBox("🌲⚔️ BTC Parancsnok (62d Fa + 30d Mély-L2)")
        self.chk_btc_lgbm_mcts.setToolTip(
            "Kizárólag BTCUSD 62-dim Dual-Head + 30-dim Mély-L2 parancsnoki lánc:\n"
            "L1 (52 bázis + 10 Phase 3 SIGINT) + 30-dim Mély-L2 Pure-TCN (180s/300s + Anti-Trap Veto) ➔ "
            "L2 Dual-Head Fa-LGBM (BLITZ_TREND/RAID) ➔ L3 MCTS+DEFCON ➔ L4 Bróker-SL Pajzs + +$3/+$8/+$18."
        )
        self.chk_btc_auto_cmd = QCheckBox("🎖️ Önálló Parancsnok")
        self.chk_btc_auto_cmd.setToolTip(
            "Ha BE van kapcsolva: a BTC Szárnysegéd 0 kézi pozíciónál is önálló parancsnokként támad/védekezik.\n"
            "Ha KI van kapcsolva: csak kézi (pilóta) pozíciók mellett lép akcióba."
        )

        self.lbl_meta_engine = QLabel("⚡ Meta Motor: Meta-NN+HMM (<3ms • BTC-n 62d Fa-LGBM + 30d Mély-L2 TCN aktív)")
        self.lbl_meta_engine.setStyleSheet(
            "color: #2ecc71; background-color: #16241d; border: 1px solid #27ae60; "
            "border-radius: 4px; padding: 4px 6px; font-size: 11px; font-weight: bold;"
        )
        self.lbl_meta_engine.setToolTip(
            "Alacsony latenciájú (<3ms) Meta-NN+HMM motor; BTCUSD-n a 62-dim Dual-Head Fa-LGBM + 30-dim Mély-L2 Pure-TCN lánc vezérel."
        )

        g1.addWidget(self.btn_adv100, 0, 0)
        g1.addWidget(self.btn_adv0, 0, 1)
        g1.addWidget(self.btn_kz, 1, 0)
        g1.addWidget(self.btn_24h, 1, 1)
        g1.addWidget(self.chk_sl, 2, 0)
        g1.addWidget(self.chk_rl, 2, 1)
        g1.addWidget(self.chk_duelist, 3, 0)
        g1.addWidget(self.chk_btc_lgbm_mcts, 3, 1)
        g1.addWidget(self.chk_btc_auto_cmd, 4, 0, 1, 2)
        g1.addWidget(self.lbl_meta_engine, 5, 0, 1, 2)
        lbl_fort = QLabel("🏰 Lab M Erőd Profil:")
        lbl_fort.setStyleSheet("color: #facc15; font-size: 11px; font-weight: bold;")
        self.cmb_fortress_profile = QComboBox()
        self.cmb_fortress_profile.addItem("⚪ Normál (Alap Parancsnok)", "normal")
        self.cmb_fortress_profile.addItem("🧠 1: GPU-TQC Homokszem (#1)", "rl_b_tqc")
        self.cmb_fortress_profile.addItem("🏜️ 2: Homokszem Erőd (Sticky-PB)", "sandgrain")
        self.cmb_fortress_profile.addItem("⚔️ 3: Hibrid + Póker Erőd (Router)", "hybrid_poker")
        self.cmb_fortress_profile.addItem("🃏 4: Pókermester Erőd (Pure Poker)", "poker")
        self.cmb_fortress_profile.addItem("👑 5: Villámkezű Pókermester v2", "pokermaster_v2")
        self.cmb_fortress_profile.addItem("🏆 6: Pókermester v3 (Zseton + 150M)", "pokermaster_v3")
        self.cmb_fortress_profile.addItem("🎯 7: Pókermester v5 (2-Lapos 30s+60s Sniper)", "pokermaster_v5")
        self.cmb_fortress_profile.setToolTip(
            "Lab M / N / O / W 3-Rétegű Erőd profilok éles DEMO összehasonlításra (1 kattintásos hot-reload):\n"
            "• Normál: jelenlegi BTC Parancsnok változatlanul.\n"
            "• 1 GPU-TQC: CPU-n futó tanított TQC (#1 legkisebb veszteség/DD valós ticken).\n"
            "• 2 Homokszem Erőd: Optuna #1 ragadós pullback + 1:1 hátvéd pajzs + A-S skew.\n"
            "• 3 Hibrid+Póker: kauzális váltó (nyugodt: Homokszem, zaj/DD: Póker).\n"
            "• 4 Pókermester Erőd: tiszta A_POKER_FORTRESS (7 gyűrű, sűrűbb létra, tágabb pajzs — legagresszívebb).\n"
            "• 5 Villámkezű Pókermester v2: Cápa-liga önjáték + CVaR + ~2ms MC Előretekintő Tanács + dinamikus tét (0.01..0.05).\n"
            "• 6 Pókermester v3: 150M tick + zseton/egyenleg-tudat + BANK_CHIPS nyeremény-eltevés (#1 NOV vak teszt).\n"
            "• 7 Pókermester v5: 2-Lapos Kézolvasó (30s+60s) + Profi Kilépő (3 hó össz. +$9.40, OCT +$9.84, DEC +$14.61; NOV még mínuszos — csak pilóta melletti demó!).\n"
            "A kézi (pilóta) pozíciók minden profilban 100% szentek!"
        )
        self.cmb_fortress_profile.activated.connect(self._on_fortress_profile_changed)
        g1.addWidget(lbl_fort, 6, 0)
        g1.addWidget(self.cmb_fortress_profile, 6, 1)
        h_top_cfg.addWidget(gb_mod, 2)

        # 2. Belépési mód
        gb_ent = QGroupBox("2. Belépési Mód")
        h_ent = QVBoxLayout(gb_ent)
        h_ent.setContentsMargins(4, 2, 4, 2)
        h_ent.setSpacing(2)
        self.btn_pend_only = QPushButton("📌 Csak Pending")
        self.btn_hybrid = QPushButton("⚡ Instant+Pending")
        self.btn_inst_only = QPushButton("🎯 Csak Instant")
        self.grp_ent = QButtonGroup(self)
        for b in (self.btn_pend_only, self.btn_hybrid, self.btn_inst_only):
            b.setCheckable(True)
            self.grp_ent.addButton(b)
            h_ent.addWidget(b)
        h_top_cfg.addWidget(gb_ent, 1)
        lay.addLayout(h_top_cfg)

        # 3. TP / SL / Kosár / Pozíció paraméterek
        gb_prm = QGroupBox("3. TP / SL / Lot / Pending Geometria")
        g3 = QGridLayout(gb_prm)
        g3.setContentsMargins(5, 3, 5, 3)
        g3.setVerticalSpacing(2)
        g3.setHorizontalSpacing(5)

        def _dspin(mn, mx, step, dec=2):
            sp = QDoubleSpinBox()
            sp.setRange(mn, mx)
            sp.setSingleStep(step)
            sp.setDecimals(dec)
            return sp

        self.sp_tp = _dspin(0.0, 10000.0, 0.05)
        self.sp_tp.setSpecialValueText("0 = AUTO (Modell)")
        self.sp_tp.setToolTip("0.00 = a Pókermester/modell maga zárja a nyerőt (vagy Kosár TP), >0 = fix egyedi TP ($/0.01 lot) bot pozíciókra.")
        self.sp_sl = _dspin(0.0, 10000.0, 0.25)
        self.sp_sl.setSpecialValueText("0 = AUTO (Modell)")
        self.sp_sl.setToolTip("0.00 = a Pókermester/modell maga vágja a rossz lapot (Korai Vágás: BE esetén; KI-nél tiltva), >0 = saját fix egyedi SL ($/0.01 lot) bot pozíciókra.")
        self.sp_basket = _dspin(0.0, 10000.0, 0.10)
        self.sp_basket.setSpecialValueText("0 = KI (Modell)")
        self.sp_basket.setToolTip("0.00 = fix Kosár TP kikapcsolva (modell dönt), >0 = saját Kosár TP ($).")
        self.sp_prune = _dspin(0.0, 1000.0, 0.05)
        self.sp_reset = _dspin(-100000.0, 0.0, 1.0)
        self.sp_reset.setSpecialValueText("0 = KI")
        self.sp_reset.setToolTip("0.00 = Kosár SL Reset kikapcsolva, negatív érték (pl. -10) = bot kosár vészfék ($).")
        self.sp_maxpos = QSpinBox()
        self.sp_maxpos.setRange(0, 999)
        self.sp_maxpos.setSpecialValueText("∞ (Szabad)")
        self.sp_maxpos.setToolTip("Max éles pozíció (0 = ∞ korlátlan/szabad)")
        self.sp_maxpend = QSpinBox()
        self.sp_maxpend.setRange(0, 999)
        self.sp_maxpend.setSpecialValueText("∞ (Szabad)")
        self.sp_maxpend.setToolTip("Max pending megbízás (0 = ∞ korlátlan/szabad)")
        self.sp_lotmin = _dspin(0.01, 10.0, 0.01)
        self.sp_lotmax = _dspin(0.01, 10.0, 0.01)
        self.sp_rings = QSpinBox()
        self.sp_rings.setRange(0, 100)
        self.sp_rings.setSpecialValueText("AUTO (Szabad)")
        self.sp_rings.setToolTip("Pending gyűrűk száma (0 = Parancsnok szabadon választja)")
        self.sp_dist = _dspin(0.0, 5000.0, 0.25, 2)
        self.sp_dist.setSpecialValueText("AUTO (Szabad)")
        self.sp_dist.setToolTip("Pending alap távolság az árfolyamtól (0 = Parancsnok szabadon választja)")
        self.sp_step = _dspin(0.0, 2000.0, 0.25, 2)
        self.sp_step.setSpecialValueText("AUTO (Szabad)")
        self.sp_step.setToolTip("Pendingek közti lépéstávolság (0 = Parancsnok szabadon választja)")
        self.sp_volm = _dspin(0.0, 10.0, 0.1)
        self.sp_speed = _dspin(1.0, 5.0, 0.05, 2)
        self.chk_cooldown = QCheckBox("⏱️ Cooldown:")
        self.chk_cooldown.setToolTip("Cooldown engedélyezése (0 = nincs megállás)")
        self.sp_cooldown = _dspin(0.0, 120.0, 1.0, 1)
        self.sp_cooldown.setSuffix(" p")

        fields = [
            ("TP ($/.01):", self.sp_tp, "SL ($/.01):", self.sp_sl, "Kosár TP ($):", self.sp_basket),
            ("Tisztítás ($):", self.sp_prune, "Reset (0=KI):", self.sp_reset, "Max Poz:", self.sp_maxpos),
            ("Lot Min:", self.sp_lotmin, "Lot Max:", self.sp_lotmax, "Gyűrűk (db):", self.sp_rings),
            ("Alap Táv ($):", self.sp_dist, "Lépés ($):", self.sp_step, "Vol. Szorzó:", self.sp_volm),
        ]
        for r, (l1, w1, l2, w2, l3, w3) in enumerate(fields):
            g3.addWidget(QLabel(l1), r, 0)
            g3.addWidget(w1, r, 1)
            g3.addWidget(QLabel(l2), r, 2)
            g3.addWidget(w2, r, 3)
            g3.addWidget(QLabel(l3), r, 4)
            g3.addWidget(w3, r, 5)
        g3.addWidget(QLabel("Max Pend:"), len(fields), 0)
        g3.addWidget(self.sp_maxpend, len(fields), 1)
        g3.addWidget(QLabel("Sebesség:"), len(fields), 2)
        g3.addWidget(self.sp_speed, len(fields), 3)
        g3.addWidget(self.chk_cooldown, len(fields), 4)
        g3.addWidget(self.sp_cooldown, len(fields), 5)
        lay.addWidget(gb_prm)

        # 4. Preset & Mentés gombok
        h_act = QHBoxLayout()
        btn_p1 = QPushButton("⚡ Optuna Adv100 Preset")
        btn_p2 = QPushButton("🌱 Optuna Adv0 Preset")
        self.btn_save = QPushButton("💾 Alkalmaz (Élő Hot-Reload)")
        self._reset_save_btn_style()
        btn_p1.clicked.connect(self._preset_adv100)
        btn_p2.clicked.connect(self._preset_adv0)
        self.btn_save.clicked.connect(self._apply_and_save)
        h_act.addWidget(btn_p1)
        h_act.addWidget(btn_p2)
        h_act.addWidget(self.btn_save)
        lay.addLayout(h_act)

        self.lbl_status = QLabel("Állapot: Várakozás...")
        self.lbl_status.setFixedHeight(22)
        self.lbl_status.setStyleSheet(
            "color: #2ecc71; padding: 2px 6px; background: #14161a; border-radius: 4px; font-size: 11px;"
        )
        lay.addWidget(self.lbl_status)

        # 4b. Bővített Élő Döntési, Súlyozási, MCTS, Meta-Vezérlő & Tanulási Monitor
        gb_mon = QGroupBox("📊 Élő Döntés • Súlyozás • MCTS & Meta-Vezérlő • Online Tanulás")
        mon_lay = QVBoxLayout(gb_mon)
        mon_lay.setContentsMargins(5, 3, 5, 3)
        mon_lay.setSpacing(3)
        self.lbl_mon_syms = QLabel("Instrumentumok: betöltés...")
        self.lbl_mon_syms.setStyleSheet("color: #cfd8dc; font-size: 11px; padding: 1px 2px;")
        mon_lay.addWidget(self.lbl_mon_syms)

        self.mon_browser = QTextBrowser()
        self.mon_browser.setOpenExternalLinks(False)
        self.mon_browser.setFixedHeight(112)
        self.mon_browser.setStyleSheet(
            "QTextBrowser { background-color: #111419; color: #e2e8f0; border: 1px solid #2d3748; "
            "border-radius: 4px; padding: 4px; font-family: 'Segoe UI', sans-serif; font-size: 11px; }"
        )
        mon_lay.addWidget(self.mon_browser)
        lay.addWidget(gb_mon)

        self.monitor_timer = QTimer(self)
        self.monitor_timer.timeout.connect(self._refresh_online_monitor)
        self.monitor_timer.start(1000)

        # 4c. Pending-specifikus RL Jutalmazás / Büntetés
        gb_rl_fb = QGroupBox("🎯 Pending & Döntés RL Visszajelzés")
        rl_fb_vbox = QVBoxLayout(gb_rl_fb)
        rl_fb_vbox.setContentsMargins(5, 3, 5, 3)
        rl_fb_vbox.setSpacing(3)
        rl_fb_lay = QHBoxLayout()
        rl_fb_lay.setSpacing(4)
        self.cmb_rl_pending = QComboBox()
        self.cmb_rl_pending.setMinimumWidth(240)
        self.cmb_rl_pending.setToolTip("Válaszd ki az aktuális hullámot vagy egy élő pending ordert.")
        self.btn_rl_reward = QPushButton("👍 +1")
        self.btn_rl_reward.setStyleSheet(
            "QPushButton { background-color: #1e6b3a; color: #ffffff; border: 1px solid #2ecc71; border-radius: 4px; padding: 3px 8px; font-weight: bold; }"
            "QPushButton:hover { background-color: #27ae60; }"
        )
        self.btn_rl_reward.clicked.connect(lambda: self._send_pending_rl_feedback(1.0))
        self.btn_rl_punish = QPushButton("👎 -1")
        self.btn_rl_punish.setStyleSheet(
            "QPushButton { background-color: #7b241c; color: #ffffff; border: 1px solid #e74c3c; border-radius: 4px; padding: 3px 8px; font-weight: bold; }"
            "QPushButton:hover { background-color: #c0392b; }"
        )
        self.btn_rl_punish.clicked.connect(lambda: self._send_pending_rl_feedback(-1.0))
        rl_fb_lay.addWidget(self.cmb_rl_pending, 3)
        rl_fb_lay.addWidget(self.btn_rl_reward, 1)
        rl_fb_lay.addWidget(self.btn_rl_punish, 1)
        rl_fb_vbox.addLayout(rl_fb_lay)
        self.lbl_rl_fb_ack = QLabel("Visszajelzés kész — jutalmazd/büntesd az aktuális hullámot vagy pendinget")
        self.lbl_rl_fb_ack.setStyleSheet("color: #94a3b8; font-size: 10px;")
        rl_fb_vbox.addWidget(self.lbl_rl_fb_ack)
        lay.addWidget(gb_rl_fb)

        self._refresh_online_monitor()

        # 5. Felugró Diagnosztika, Súgó, Modell Frissítés & Panel Újraindítás gombok
        h_pop = QHBoxLayout()
        h_pop.setSpacing(4)
        self.btn_diag = QPushButton("🩺 Diagnosztika")
        self.btn_diag.setStyleSheet(
            "background-color: #1c2e38; border-color: #1abc9c; color: #1abc9c;"
        )
        self.btn_diag.clicked.connect(self._open_diag_popup)
        h_pop.addWidget(self.btn_diag)

        self.btn_reload_model = QPushButton("🔄 Modell Frissítés")
        self.btn_reload_model.setToolTip("Leállás nélkül újratölti a legfrissebb Twin PPO / RL / Optuna modelleket a futó Traderbe.")
        self.btn_reload_model.setStyleSheet(
            "background-color: #1f3a2e; border-color: #2ecc71; color: #2ecc71;"
        )
        self.btn_reload_model.clicked.connect(self._on_reload_model_clicked)
        h_pop.addWidget(self.btn_reload_model)

        self.btn_restart_panel = QPushButton("♻️ Panel Újraindítás")
        self.btn_restart_panel.setToolTip("Újraindítja magát a panelt a legfrissebb verzióval (a háttérben futó Trader leállítása nélkül).")
        self.btn_restart_panel.setStyleSheet(
            "background-color: #3a2d1b; border-color: #f39c12; color: #f39c12;"
        )
        self.btn_restart_panel.clicked.connect(self._on_restart_panel_clicked)
        h_pop.addWidget(self.btn_restart_panel)

        self.btn_guide = QPushButton("📖 Súgó")
        self.btn_guide.setStyleSheet(
            "background-color: #24303c; border-color: #3daee9; color: #3daee9;"
        )
        self.btn_guide.clicked.connect(self._open_guide_popup)
        h_pop.addWidget(self.btn_guide)
        lay.addLayout(h_pop)
        self.guide_dialog = None
        self.diag_dialog = None
        self.diag_browser = None
        self.diag_timer = QTimer(self)
        self.diag_timer.timeout.connect(self._refresh_diag_popup)

    def _refresh_online_monitor(self):
        """Frissíti az Online Tanulás & Állapot Monitort mind a 4 instrumentumra."""
        active_sym, _ = self._detect_active_instrument()
        syms = ("BTCUSD", "XAUUSD", "EURUSD", "US500")
        now_t = time.time()
        badges = []
        for s in syms:
            tp = f"/data/LGBM_copilot/state/copilot_telemetry_{s}.json"
            has_opt = os.path.exists(f"/data/LGBM_copilot/models/optuna_safety_{s}.json")
            has_shp = os.path.exists(f"/data/LGBM_copilot/models/shap_features_{s}.json")
            live_dot = "⚪"
            if os.path.exists(tp):
                try:
                    age = now_t - os.path.getmtime(tp)
                    if age < 10.0:
                        live_dot = "🟢"
                    elif age < 120.0:
                        live_dot = "🟡"
                except Exception:
                    pass
            if s == active_sym and live_dot == "⚪":
                live_dot = "🔵"
            rdy = "✅" if (has_opt and has_shp) else "⚠️"
            badges.append(f"{live_dot} <b>{s}</b>{rdy}")
        self.lbl_mon_syms.setText(" | ".join(badges))
        self._refresh_kentaur_stats(active_sym)
        self._refresh_v9_stats(active_sym)
        self._refresh_wm_acad_stats(active_sym)

        # Aktív instrumentum telemetria betöltése
        t_data = {}
        for cand in (
            f"/data/LGBM_copilot/state/copilot_telemetry_{active_sym}.json",
            "/data/LGBM_copilot/state/copilot_telemetry.json",
        ):
            if os.path.exists(cand):
                try:
                    with open(cand, "r", encoding="utf-8") as f:
                        t_data = json.load(f)
                    break
                except Exception:
                    pass

        if not t_data:
            self.lbl_account_hud.setText(
                "💰 <b>Egyenleg:</b> — | <b>Tőke:</b> — | "
                "<span style='color:#94a3b8;'>Várakozás élő telemetriára...</span>"
            )
            self._refresh_pending_rl_combo([])
            shp_p = f"/data/LGBM_copilot/models/shap_features_{active_sym}.json"
            opt_p = f"/data/LGBM_copilot/models/optuna_safety_{active_sym}.json"
            shp_txt = "—"
            opt_txt = "—"
            if os.path.exists(shp_p):
                try:
                    with open(shp_p, "r", encoding="utf-8") as f:
                        topf = json.load(f).get("top_features", [])[:3]
                    shp_txt = ", ".join(f"{x['name']}({x['importance_pct']}%)" for x in topf)
                except Exception:
                    pass
            if os.path.exists(opt_p):
                try:
                    with open(opt_p, "r", encoding="utf-8") as f:
                        op = json.load(f)
                    opt_txt = f"Cut:-${op.get('wrong_dir_cut_usd', 0.45)} | Hard:-${op.get('hard_max_loss_usd', 1.80)} | Skew:{op.get('opp_skew_mult', 1.65)}x"
                except Exception:
                    pass
            self.mon_browser.setHtml(
                f"<div style='line-height:1.35;'>"
                f"🧭 <b>[{active_sym}]</b> Várakozás élő trader telemetriára...<br>"
                f"📐 <b>SHAP súlyok:</b> {shp_txt}<br>"
                f"⚙️ <b>Optuna védelem:</b> {opt_txt}"
                f"</div>"
            )
            return

        self._refresh_pending_rl_combo(t_data.get("live_pendings", []))
        fb_ack = t_data.get("human_rl_feedback", {}) or {}
        if int(fb_ack.get("seq", 0) or 0) > 0:
            fb_rew = float(fb_ack.get("reward", 0.0))
            fb_tk = int(fb_ack.get("ticket", 0))
            fb_d_rl = int(fb_ack.get("duelist_ep_rl", 0))
            fb_m_rl = int(fb_ack.get("meta_rl", 0))
            fb_cnt = int(fb_ack.get("count", 0))
            fb_icn = "👍 +1" if fb_rew > 0 else "👎 -1"
            fb_col = "#2ecc71" if fb_rew > 0 else "#ff6b6b"
            fb_tgt = f"#{fb_tk}" if fb_tk > 0 else "Általános hullám"
            fb_cxl = " | Pending törölve" if fb_ack.get("cancelled") else ""
            self.lbl_rl_fb_ack.setStyleSheet(f"color: {fb_col}; font-size: 10px; font-weight: bold;")
            self.lbl_rl_fb_ack.setText(
                f"✅ {fb_icn} feldolgozva ({fb_tgt}) | Duelist EpRL:{fb_d_rl} | Meta:{fb_m_rl} | Össz:{fb_cnt}{fb_cxl}"
            )
        sym_t = t_data.get("symbol", active_sym)
        dec = 5 if "EUR" in sym_t else 2
        c_st = t_data.get("chart_state", "—")
        c_dir = t_data.get("chart_dir", "WAIT")
        c_prob = t_data.get("chart_prob", 50)
        t_name = t_data.get("target_name", "—")
        t_px = float(t_data.get("target_price", 0.0))
        d_px = float(t_data.get("delta", 0.0))
        d_col = "#00e676" if c_dir == "LONG" else ("#ff5252" if c_dir == "SHORT" else "#ffd54f")
        tgt_s = f" → 🎯 {t_name} @ {t_px:.{dec}f} (Δ {d_px:+.{dec}f})" if t_px > 0 else ""

        upd = t_data.get("rl_updates", 0)
        avg_r = t_data.get("rl_avg_reward", 0.0)
        last_r = t_data.get("rl_last_reward", 0.0)
        r_tr = t_data.get("rl_reward_trend", "TANUL")
        tr_icon = "📈" if r_tr == "FEJLŐDIK" else ("📉" if r_tr == "ROMLIK" else "➖")
        arm = t_data.get("rl_arm", 1)
        arm_name = t_data.get("rl_arm_name", "—")
        win_p = t_data.get("rl_win_prob", 50.0)
        exp_q = t_data.get("rl_exp_rew", 0.0)
        eps = t_data.get("rl_epsilon", 0.0)
        reg = t_data.get("rl_regime", 0)
        sl_ev = t_data.get("sl_human_events", 0)
        rtt = t_data.get("ema_rtt_ms", 0.0)

        gym_on = "✅" if t_data.get("gym_ppo_active", False) else "⚪"
        gtp = t_data.get("gym_tp_cap", 0.0)
        g_allow = "IGEN" if t_data.get("gym_allow_new", True) else "<span style='color:#ff5252;'>BLOKK</span>"
        p_brk = int(t_data.get("profit_break_left_s", 0))
        brk_s = f" | ☕ Szünet: <b style='color:#ffd54f;'>{p_brk}s</b>" if p_brk > 0 else ""

        mcts = t_data.get("mcts", {}) or {}
        m_act = mcts.get("action", "HOLD")
        m_raw = mcts.get("raw_action", m_act)
        m_veto = "<span style='color:#ff5252;'>VETO</span>" if mcts.get("veto") else "OK"
        m_prn = mcts.get("prune_n", 0)
        m_cvar = float(mcts.get("cvar95", 0.0))
        m_lat = float(mcts.get("latency_ms", 0.0))

        duel = t_data.get("duelist", {}) or {}
        duel_on = bool(duel.get("enabled", False)) and bool(duel.get("ready", False))
        duel_ic = "✅" if duel_on else "⚪"
        duel_act = str(duel.get("action", "OFF"))
        duel_dir = int(duel.get("sig_dir", 0))
        duel_ds = "BUY" if duel_dir > 0 else ("SELL" if duel_dir < 0 else "WAIT")
        duel_edge = float(duel.get("edge_signed", 0.0))
        duel_val = float(duel.get("value", 0.0))
        duel_bc = "<span style='color:#2ecc71;'>BClose:BE</span>" if duel.get("auto_basket_close", True) else "<span style='color:#f59e0b;'>BClose:KI</span>"
        duel_cut = "Cut:BE" if duel.get("abandon_early_enabled", True) else "<span style='color:#f59e0b;'>Cut:KI</span>"
        duel_rl = duel.get("rl", {}) or {}
        duel_rl_s = (
            f"EpRL:{int(duel_rl.get('live_updates', 0))} "
            f"(Rep:{int(duel_rl.get('replay_steps', 0))}, KL:{float(duel_rl.get('kl_div', 0.0)):.3f}, "
            f"Ent:{float(duel_rl.get('entropy', 1.0)):.2f}, RB:{int(duel_rl.get('rollbacks', 0))})"
        )
        duel_col = "#2ecc71" if duel_act in ("PROBE_PENDING", "PROBE_MARKET", "PRESS_WAVE", "HARVEST_BASKET") else ("#ff5252" if duel_act == "ABANDON_EARLY" else "#3daee9")
        ttcn = t_data.get("tra_tcn", {}) or {}
        tt_c = str(ttcn.get("consensus", "—"))
        tt_l = float(ttcn.get("p_long", 0.0))
        tt_s = float(ttcn.get("p_short", 0.0))

        meta = t_data.get("meta", {}) or {}
        mt_eng = meta.get("engine", "meta_nn_hmm")
        mt_src = meta.get("source", "default")
        mt_dir = meta.get("dir", "BOTH")
        mt_run = "RUN" if meta.get("run", True) else "<span style='color:#ff5252;'>PAUSE</span>"
        mt_add = "ADD:OK" if meta.get("add_allowed", True) else "ADD:NO"
        mt_rm = float(meta.get("risk_mult", 1.0))
        mt_reg = meta.get("regime", "—")
        mt_rsn = meta.get("reason", "")

        mpb = t_data.get("meta_playbook", {}) or {}
        mpb_name = str(mpb.get("playbook", "—"))
        mpb_lots = float(mpb.get("target_lots", 0.0))
        mpb_trap = int(mpb.get("trap_target", 0))
        mpb_pat = float(mpb.get("trail_patience", 0.0))
        mtac = t_data.get("mcts_tactic", {}) or {}
        mtac_arm = str(mtac.get("tactical_arm", "—"))
        mtac_def = str(mtac.get("defcon_label", f"DEFCON_{mtac.get('defcon', 1)}"))
        mtac_cvar = float(mtac.get("cvar95", 0.0))
        mpb_col = "#ffd54f" if mpb_name == "STAND_DOWN" else ("#2ecc71" if "TREND" in mpb_name else "#3daee9")
        def_col = "#ff5252" if "3" in mtac_def else ("#f59e0b" if "2" in mtac_def else "#2ecc71")

        wm = t_data.get("wingman", {}) or {}
        if wm.get("enabled"):
            _wm_st = str(wm.get("state", "STANDBY"))
            _wm_pn = int(wm.get("pilot_n", 0))
            _wm_ppl = float(wm.get("pilot_pl", 0.0))
            _wm_wn = int(wm.get("wing_n", 0))
            _wm_wp = int(wm.get("wing_pends", 0))
            if _wm_st == "STANDBY" or _wm_pn == 0:
                _wm_lbl = "KÉSZENLÉT (0 kézi poz)"
                _wm_col = "#94a3b8"
            elif _wm_st == "SUPPORT_BUY":
                _wm_lbl = "BUY TÁMOGATÁS"
                _wm_col = "#2ecc71"
            elif _wm_st == "SUPPORT_SELL":
                _wm_lbl = "SELL TÁMOGATÁS"
                _wm_col = "#ff6b6b"
            else:
                _wm_lbl = "HEDGED TÁMOGATÁS"
                _wm_col = "#ffd54f"
            wm_line = (
                f"🛡️ <b>Szárnysegéd:</b> <b style='color:{_wm_col};'>{_wm_lbl}</b> | "
                f"Pilóta:<b>{_wm_pn}db</b> (${_wm_ppl:+.2f}) | Segéd:<b>{_wm_wn}db / {_wm_wp} pend</b><br>"
            )
        elif wm:
            wm_line = "🤖 <b>Szárnysegéd:</b> <span style='color:#f59e0b;'>KI (Önálló járőr)</span><br>"
        else:
            wm_line = ""

        smc_b = t_data.get("smc_bias", "NEUTRAL")
        auto_sz = t_data.get("auto_sizing", {}) or {}
        asz_txt = (
            f"AutoPos:<b>{auto_sz.get('max_pos', '-')}</b> Gyűrű:<b>{auto_sz.get('rings', '-')}</b> Táv:<b>{auto_sz.get('dist_mult', 1.0):.2f}x</b>"
            if auto_sz
            else "AutoSz:—"
        )
        btc_ch = t_data.get("btc_fa_lgbm_mcts", {}) or {}
        is_btc_sym = (
            ("BTC" in str(sym_t).upper())
            or bool(btc_ch.get("enabled"))
            or bool(t_data.get("btc_chain_enabled"))
        )
        hud_snap = extract_commander_snapshot(t_data) if is_btc_sym else None
        hmm_blk = t_data.get("hmm_block_new", False)
        hmm_rsn = t_data.get("hmm_block_reason", "")
        if is_btc_sym:
            hmm_s = resolve_btc_hmm_truth(t_data)["html_badge"]
        else:
            hmm_s = f"<span style='color:#ff5252;'>BLOKK ({hmm_rsn})</span>" if hmm_blk else "<span style='color:#2ecc71;'>OK</span>"

        opos = t_data.get("open_pos", 0)
        bc = t_data.get("buy_count", 0)
        sc = t_data.get("sell_count", 0)
        bpl = t_data.get("buy_pl", 0.0)
        spl = t_data.get("sell_pl", 0.0)
        npl = t_data.get("net_pl", 0.0)
        rbank = t_data.get("realized_bank", 0.0)
        bal_v = float(t_data.get("balance", 0.0) or 0.0)
        eq_v = float(t_data.get("equity", bal_v) or bal_v)
        sess_v = float(t_data.get("session_pl", 0.0) or 0.0)
        doc_hud = ((t_data.get("btc_fa_lgbm_mcts") or {}).get("doctrine") or {})
        iw_hud = int(doc_hud.get("ind_wins", 0) or 0)
        il_hud = int(doc_hud.get("ind_losses", 0) or 0)
        npl_c = "#2ecc71" if float(npl) >= 0.0 else "#ff6b6b"
        spl_c = "#2ecc71" if sess_v >= 0.0 else "#ff6b6b"
        bnk_c = "#2ecc71" if float(rbank) >= 0.0 else "#ff6b6b"
        bal_s = f"${bal_v:,.0f}" if abs(bal_v) >= 100000.0 else f"${bal_v:,.2f}"
        eq_s = f"${eq_v:,.0f}" if abs(eq_v) >= 100000.0 else f"${eq_v:,.2f}"
        self.lbl_account_hud.setText(
            f"💰 <b>Bal:</b><span style='color:#facc15;'>{bal_s}</span> "
            f"| <b>Eq:</b><span style='color:#38bdf8;'>{eq_s}</span> "
            f"| <b>P/L:</b><span style='color:{npl_c};'>${float(npl):+.2f}</span> "
            f"| <b>Sess:</b><span style='color:{spl_c};'>${sess_v:+.2f}</span> "
            f"| <b>Bank:</b><span style='color:{bnk_c};'>${float(rbank):+.2f}</span> "
            f"| <b>Poz:</b>{int(opos)}({int(bc)}B/{int(sc)}S) "
            f"| <b>{iw_hud}W/{il_hud}L</b>"
        )
        wdc = t_data.get("wrong_dir_closed", 0)
        sfc = t_data.get("safety_cuts", 0)
        pb_n = t_data.get("pullback_entries", 0)
        pen_t = t_data.get("wrong_dir_penalty", 0.0)

        topf = t_data.get("shap_top_features", [])[:3]
        shp_txt = ", ".join(f"{x['name']}({x['importance_pct']}%)" for x in topf) if topf else "—"
        op = t_data.get("optuna_params", {})
        opt_txt = f"Cut:-${op.get('wrong_dir_cut_usd', 0.45)} | Hard:-${op.get('hard_max_loss_usd', 1.80)} | RTT×{op.get('rtt_vel_mult', 1.6)}"

        btc_ch_line = ""
        if btc_ch.get("enabled") and hud_snap is not None:
            _l1 = btc_ch.get("l1", {}) or {}
            _l2 = btc_ch.get("l2_commander", {}) or {}
            _l3 = btc_ch.get("l3_mcts", {}) or {}
            _l4 = btc_ch.get("l4_units", {}) or {}
            _intel_dim = int(_l1.get("intel_dim", 62) or 62)
            _bt_dir = int(_l2.get("blitz_trend_dir", 0) or 0)
            _bt_str = float(_l2.get("blitz_trend_strength", 0.0) or 0.0)
            _bas_ok = bool(_l2.get("basis_stable", False))
            _be_n = int(_l4.get("be_protected_n", 0) or 0)
            _bt_badge = (
                f"<b style='color:#00e676;'>🚀 BLITZ_BUY ({_bt_str:.2f})</b>"
                if _bt_dir > 0
                else (
                    f"<b style='color:#ff5252;'>☄️ BLITZ_SELL ({_bt_str:.2f})</b>"
                    if _bt_dir < 0
                    else "<span style='color:#94a3b8;'>—</span>"
                )
            )
            _b_m_lbl = f"<span style='color:{hud_snap['mode_col']};'>{hud_snap['mode_label']}</span>"
            _b_pb = str(_l2.get("playbook", "—"))
            _b_pb_col = PLAYBOOK_ROLE_COLORS.get(_b_pb, hud_snap["pb_col"])
            _b_cf = float(_l2.get("confidence", 0.0)) * 100.0
            _b_rsn = ", ".join(_l2.get("reasons", [])[:2])
            _b_l2ms = float(_l2.get("latency_ms", 0.0))
            _b_arm = str(_l3.get("arm", "—"))
            _b_def = str(_l3.get("defcon_label", f"DEFCON_{_l3.get('defcon', 1)}"))
            _b_cvar = float(_l3.get("cvar95", 0.0))
            _b_l3ms = float(_l3.get("latency_ms", 0.0))
            _b_units = ", ".join(_l4.get("active", []) or ["—"])
            _fort = btc_ch.get("fortress", {}) or {}
            _fort_line = ""
            if _fort.get("active"):
                _f_prof = str(_fort.get("profile", "")).upper()
                _f_sub = str(_fort.get("sub_mode", "")).upper()
                _f_rings = int(_fort.get("pb_rings", 0) or 0)
                _f_base = float(_fort.get("pb_base_dist", 0.0) or 0.0)
                _f_step = float(_fort.get("pb_step_dist", 0.0) or 0.0)
                _f_rg = float(_fort.get("rg_dist", 0.0) or 0.0)
                _f_shk = "<span style='color:#ff5252;'>SOKK</span>" if _fort.get("extreme_shock") else "<span style='color:#2ecc71;'>RAGADÓS</span>"
                _f_extra = ""
                if _f_prof == "RL_B_TQC":
                    _f_int = float(_fort.get("intent", 0.0) or 0.0)
                    _f_lat = float(_fort.get("latency_ms", 0.0) or 0.0)
                    _f_extra = f" | TQC:<b>{_f_int:+.2f}</b> ({_f_lat:.1f}ms)"
                elif _f_prof in ("POKERMASTER_V2", "POKERMASTER_V3"):
                    _f_int = float(_fort.get("intent", 0.0) or 0.0)
                    _f_lat = float(_fort.get("latency_ms", 0.0) or 0.0)
                    _f_el = float(_fort.get("entry_lot", 0.0) or 0.0)
                    _f_pl = float(_fort.get("pb_lot", 0.0) or 0.0)
                    _f_extra = f" | Tét:<b>{_f_el:.2f}/{_f_pl:.2f}</b> | TQC:<b>{_f_int:+.2f}</b> ({_f_lat:.1f}ms)"
                _f_col = "#10b981" if _f_prof == "POKERMASTER_V3" else ("#f59e0b" if _f_prof == "POKERMASTER_V2" else ("#c084fc" if _f_sub == "POKER" else ("#38bdf8" if _f_prof == "RL_B_TQC" else "#facc15")))
                _fort_line = (
                    f"🏰 <b>Lab M Erőd (<span style='color:{_f_col};'>{_f_prof} → {_f_sub}</span>):</b> "
                    f"PB:<b>{_f_rings}×@{_f_base:.0f}$(+{_f_step:.0f}$)</b> | "
                    f"Hátvéd:<b>{_f_rg:.0f}$</b> | StickyPB:{_f_shk}{_f_extra}<br>"
                )
            _doc = btc_ch.get("doctrine", {}) or {}
            _d_cap = float(_doc.get("capital_delta_usd", 0.0))
            _d_net = float(_doc.get("net_score", 0.0))
            _d_crew = float(_doc.get("cap_reward", 0.0))
            _d_cpen = float(_doc.get("cap_penalty", 0.0))
            _d_isec = int(_doc.get("idle_sec", 0))
            _d_ipen = float(_doc.get("idle_penalty", 0.0))
            _d_ssec = int(_doc.get("stalemate_sec", 0))
            _d_spen = float(_doc.get("stalemate_penalty", 0.0))
            _d_iw = int(_doc.get("ind_wins", 0))
            _d_il = int(_doc.get("ind_losses", 0))
            _d_irew = float(_doc.get("ind_win_rew", 0.0))
            _d_ipen2 = float(_doc.get("ind_loss_pen", 0.0))
            _d_opos = int(_doc.get("open_pos", opos))
            _d_mpos = int(_doc.get("max_pos", 0))
            _d_npend = int(_doc.get("n_pends", len(t_data.get("live_pendings", []) or [])))
            _d_mpend = int(_doc.get("max_pend", 0))
            _d_mpos_s = "∞" if (_d_mpos <= 0 or _d_mpos >= 999) else str(_d_mpos)
            _d_mpend_s = "∞" if (_d_mpend <= 0 or _d_mpend >= 999) else str(_d_mpend)
            _cap_col = "#2ecc71" if _d_cap >= 0.0 else "#ff6b6b"
            _net_col = "#2ecc71" if _d_net >= 0.0 else "#f59e0b"
            btc_ch_line = (
                f"🌲⚔️ <b>BTC {_intel_dim}-dim Dual-Head ({_b_m_lbl}):</b> "
                f"<b style='color:{_b_pb_col};'>{_b_pb}</b> ({_b_cf:.0f}%, {_b_l2ms:.2f}ms) | "
                f"Trend:{_bt_badge} | SL-Pajzs:<b>{_be_n}</b> | "
                f"MCTS:<b>{_b_arm}</b> [{_b_def}, CVaR95:${_b_cvar:+.2f}, {_b_l3ms:.2f}ms] | "
                f"Egységek:<b>{_b_units}</b>"
                + (f" <span style='color:#94a3b8;'>({_b_rsn})</span>" if _b_rsn else "")
                + "<br>"
                + _fort_line
                + (
                    f"💰 <b>BTC Tőke-Doktrína:</b> TőkeΔ:<b style='color:{_cap_col};'>${_d_cap:+.2f}</b> | "
                    f"Pont:<b style='color:{_net_col};'>{_d_net:+.1f}</b> "
                    f"(Tőke:+{_d_crew:.1f}/-{_d_cpen:.1f}) | "
                    f"Tétlen:<b>{_d_isec}s</b>(-{_d_ipen:.1f}) | "
                    f"Állóháb:<b>{_d_ssec}s</b>(-{_d_spen:.1f}) | "
                    f"Egyedi:<b>{_d_iw}W/{_d_il}L</b> (+{_d_irew:.1f}/-{_d_ipen2:.1f}) | "
                    f"Kap:<b>Poz {_d_opos}/{_d_mpos_s} • Pend {_d_npend}/{_d_mpend_s}</b><br>"
                    if _doc else ""
                )
            )

        if is_btc_sym:
            _b_smp = int(btc_ch.get("samples", 0) or 0)
            _b_upd = int(btc_ch.get("live_updates", 0) or 0)
            _b_src = str(btc_ch.get("source", "fa_lgbm" if btc_ch.get("enabled") else "stop_standby"))
            _d_npend = int((btc_ch.get("doctrine") or {}).get("n_pends", len(t_data.get("live_pendings", []) or [])))
            _bas_ok = bool((btc_ch.get("l2_commander") or {}).get("basis_stable", False))
            _bt = btc_ch.get("l4_bait", {}) or {}
            if _bt.get("active"):
                _bt_s = (
                    f"🎣 <b>Csali(L5):</b> <b style='color:#38bdf8;'>{_bt.get('kind','—')}</b> "
                    f"{float(_bt.get('lot',0.0)):.2f}@<b>{float(_bt.get('dist_atr',0.0)):.2f}ATR</b> "
                    f"({float(_bt.get('dist_usd',0.0)):.0f}$) | Pull:{int(_bt.get('pulls',0))} Abort:{int(_bt.get('aborts',0))}"
                )
            else:
                _bt_s = f"🎣 <b>Csali(L5):</b> <span style='color:#94a3b8;'>készenlét</span> (Pull:{int(_bt.get('pulls',0))} Abort:{int(_bt.get('aborts',0))})"
            _sig = btc_ch.get("nsa_sigint", {}) or {}
            _usc = btc_ch.get("us_command", {}) or {}
            _man = str((_usc.get("stockcom", {}) or {}).get("maneuver", "—"))
            _defc = int((_usc.get("ccmd", {}) or {}).get("defcon", 1) or 1)
            _ob_tag_cp = hud_snap["ob_tag"] if hud_snap is not None else "[INFO-ONLY, döntésből ki]"
            _nn_ob = btc_ch.get("nn_ob", {}) or {}
            if _nn_ob.get("nn_fresh"):
                _e180 = float(_nn_ob.get("nn_edge_180s", 0.0) or 0.0)
                _e300 = float(_nn_ob.get("nn_edge_300s", 0.0) or 0.0)
                _n_ms = float(_nn_ob.get("latency_ms", 0.0) or 0.0)
                _ec = "#2ecc71" if _e180 >= 0.14 else ("#ff6b6b" if _e180 <= -0.14 else "#cbd5e1")
                _nn_s = f"TCN30(3p/5p):<b style='color:{_ec};'>{_e180:+.2f}/{_e300:+.2f}</b> ({_n_ms:.2f}ms)"
            else:
                _nn_s = "TCN30:<span style='color:#94a3b8;'>bemelegszik</span>"
            if _sig.get("fresh"):
                _f60 = float(_sig.get("fut_ret_60s", 0.0) or 0.0)
                _f300 = float(_sig.get("fut_ret_300s", 0.0) or 0.0)
                _bdev = float(_sig.get("basis_dev_usd", 0.0) or 0.0)
                _bstb = bool(_sig.get("basis_stable", _bas_ok))
                _bstb_lbl = "<span style='color:#2ecc71;'>OK</span>" if _bstb else "<span style='color:#f59e0b;'>ZAJ</span>"
                _o0 = float(_sig.get("obi_0_25", 0.0) or 0.0)
                _o150 = float(_sig.get("obi_150_500", 0.0) or 0.0)
                _spf = float(_sig.get("spoof_pull_score", 0.0) or 0.0)
                _abs_v = float(_sig.get("absorption_score", 0.0) or 0.0)
                _sig_s = (
                    f"🛰️ <b>Mély-L2 DOM {_ob_tag_cp} ({int(_sig.get('exchanges_live',0))}/3):</b> "
                    f"1m:<b>{_f60:+.0f}$</b> | 5m:<b>{_f300:+.0f}$</b> | "
                    f"BázisΔ:<b>{_bdev:+.1f}$</b> ({_bstb_lbl}) | "
                    f"OBI(0-25/150-500):<b>{_o0:+.2f}/{_o150:+.2f}</b> | "
                    f"Spoof:<b>{_spf:+.2f}</b> Abs:<b>{_abs_v:+.2f}</b> | "
                    f"🇺🇸 <b>{_man}</b> (D{_defc})"
                )
            else:
                _sig_s = (
                    f"🛰️ <b>Mély-L2 DOM {_ob_tag_cp}:</b> <span style='color:#94a3b8;'>várakozás</span> | "
                    f"🇺🇸 <b>STOCKCOM:</b> <b style='color:#facc15;'>{_man}</b> (D{_defc})"
                )
            _unified_banner = (
                "<div style='background-color:#0d1117; border:1px solid #1e3a5f; "
                "border-radius:4px; padding:4px 6px; margin-bottom:4px; font-size:10.5px;'>"
                f"{format_commander_hud_html(t_data)}"
                "</div>"
            )
            html = (
                f"<div style='line-height:1.35;'>"
                + _unified_banner
                + f"🧭 <b>[{sym_t}] {c_st}</b> | <b style='color:{d_col};'>{c_dir} ({c_prob}%)</b>{tgt_s}<br>"
                + btc_ch_line
                + f"📐 <b>Jelzés & Agy ({_b_src}):</b> <span style='color:#94a3b8;'>{_ob_tag_cp}</span> {_nn_s} | "
                f"SMC:<b>{smc_b}</b> | HMM:{hmm_s} | RTT:<b>{rtt:.0f}ms</b> | "
                f"Fa-LGBM:<b>{_b_upd}</b> (Minta:<b>{_b_smp}</b>)<br>"
                f"🛡️ <b>Poz({opos}/10 • Pend {_d_npend}/10):</b> B:{bc}(${bpl:+.2f}) / S:{sc}(${spl:+.2f}) | "
                f"Net:<b>${npl:+.2f}</b> | Bank:<b>${rbank:+.2f}</b> | {_bt_s}<br>"
                f"{_sig_s}"
                f"</div>"
            )
        else:
            html = (
                f"<div style='line-height:1.32;'>"
                f"🧭 <b>[{sym_t}] {c_st}</b> | <b style='color:{d_col};'>{c_dir} ({c_prob}%)</b>{tgt_s}<br>"
                + f"🎮 <b>Twin PPO {gym_on}:</b> <b>{arm_name}</b> (Kar {arm}) | TP_cap:<b>${gtp:.2f}</b> | Új:<b>{g_allow}</b>{brk_s}<br>"
                f"⚔️ <b>Tactical Duelist {duel_ic}:</b> <b style='color:{duel_col};'>{duel_act}</b> ({duel_ds}) | Fal:<b>{duel_edge:+.2f}</b> | V:<b>{duel_val:+.2f}</b> | {duel_bc} {duel_cut} | {duel_rl_s} | TRA-TCN:<b>{tt_c}</b> ({tt_l:.0f}/{tt_s:.0f}%)<br>"
                f"🌲 <b>MCTS:</b> <b>{m_act}</b> (raw:{m_raw}) | {m_veto} | Prune:<b>{m_prn}</b> | CVaR95:<b>${m_cvar:.2f}</b> | {m_lat:.1f}ms<br>"
                f"♟️ <b>Parancsnok:</b> <b style='color:{mpb_col};'>{mpb_name}</b> (Lot:{mpb_lots:.1f} Trap:{mpb_trap} Pat:{mpb_pat:.2f}) ➔ <b style='color:{def_col};'>{mtac_def}</b> | <b>{mtac_arm}</b> (CVaR95:${mtac_cvar:+.2f})<br>"
                + wm_line
                + f"🎛️ <b>Meta-Vezérlő ({mt_eng}/{mt_src}):</b> <b>{mt_dir}</b> | {mt_run} | {mt_add} | Risk:<b>{mt_rm:.2f}x</b> | Reg:{mt_reg}"
                + (f" <span style='color:#94a3b8;'>({mt_rsn})</span>" if mt_rsn else "")
                + f"<br>"
                f"🧠 <b>Tanulás:</b> Lépés:<b>{upd}</b> | WinP:<b>{win_p:.1f}%</b> | ExpQ:<b>{exp_q:+.3f}</b> | Last:<b>{last_r:+.2f}</b> | Átl:<b>{avg_r:+.3f}</b> {tr_icon}<b>{r_tr}</b> | ε:{eps:.2f} | SL:{sl_ev} | RTT:{rtt:.0f}ms<br>"
                f"📐 <b>Súlyok:</b> SMC:<b>{smc_b}</b> | {asz_txt} | HMM:{hmm_s} | SHAP:{shp_txt}<br>"
                f"🛡️ <b>Poz({opos}):</b> B:{bc}(${bpl:+.2f}) / S:{sc}(${spl:+.2f}) | Net:<b>${npl:+.2f}</b> | Bank:<b>${rbank:+.2f}</b> | Vág:{wdc} | Pajzs:{sfc} | PB:{pb_n} | Bün:-{pen_t:.1f}"
                f"</div>"
            )
        sb = self.mon_browser.verticalScrollBar()
        pos_s = sb.value()
        self.mon_browser.setHtml(html)
        sb.setValue(pos_s)

    def _update_master_style(self, active: bool):
        if active:
            self.btn_master.setText("▶️ AKTÍV — Kattints a LEÁLLÍTÁSHOZ")
            self.btn_master.setStyleSheet(
                "background-color: #1e8449; color: #ffffff; border: 2px solid #2ecc71; font-size: 11px; font-weight: bold;"
            )
        elif getattr(self, "v9_mode", "off") == "demo":
            self.btn_master.setText("⏸️ Régi Copilot: SZÜNETEL (🧪 v9 DEMO aktív)")
            self.btn_master.setStyleSheet(
                "background-color: #1f2d27; color: #86efac; border: 1px solid #22c55e; font-size: 11px; font-weight: bold;"
            )
        else:
            self.btn_master.setText("⏸️ STOP — Kattints az INDÍTÁSHOZ")
            self.btn_master.setStyleSheet(
                "background-color: #78281f; color: #f5b7b1; border: 2px solid #e74c3c; font-size: 11px; font-weight: bold;"
            )

    def _is_trader_running(self) -> bool:
        try:
            out = subprocess.check_output(["pgrep", "-f", "smc_live_trader.py"], text=True).strip()
            return bool(out)
        except Exception:
            return False

    def _ensure_trader_started(self):
        if not self._is_trader_running():
            subprocess.Popen(
                ["bash", "/data/LGBM_copilot/smc_trader_start.sh"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

    def _refresh_pending_rl_combo(self, pendings: list):
        cur_tk = self.cmb_rl_pending.currentData()
        self.cmb_rl_pending.blockSignals(True)
        self.cmb_rl_pending.clear()
        self.cmb_rl_pending.addItem(
            "⭐ Aktuális döntés / hullám (Általános)",
            {"ticket": 0, "order_kind": "GENERAL", "price": 0.0, "dist": 0.0},
        )
        for o in pendings:
            tk = int(o.get("ticket", 0))
            kind = str(o.get("order_kind", "PENDING"))
            px = float(o.get("price", 0.0))
            dist = float(o.get("dist", 0.0))
            lot = float(o.get("lot", 0.01))
            lbl = f"#{tk} | {kind} @ {px:.2f} (táv: {dist:+.2f}$) | {lot:.2f} lot"
            self.cmb_rl_pending.addItem(lbl, o)
        if isinstance(cur_tk, dict):
            target_tk = int(cur_tk.get("ticket", 0))
            for i in range(self.cmb_rl_pending.count()):
                d = self.cmb_rl_pending.itemData(i)
                if isinstance(d, dict) and int(d.get("ticket", -1)) == target_tk:
                    self.cmb_rl_pending.setCurrentIndex(i)
                    break
        self.cmb_rl_pending.blockSignals(False)

    def _send_pending_rl_feedback(self, reward: float):
        item = self.cmb_rl_pending.currentData()
        if not isinstance(item, dict):
            item = {"ticket": 0, "order_kind": "GENERAL", "price": 0.0, "dist": 0.0}
        fb = {
            "seq": int(time.time() * 1000),
            "ts": time.time(),
            "ticket": int(item.get("ticket", 0)),
            "order_kind": str(item.get("order_kind", "GENERAL")),
            "price": float(item.get("price", 0.0)),
            "dist": float(item.get("dist", 0.0)),
            "reward": float(reward),
        }
        fb_path = "/data/LGBM_copilot/state/rl_feedback.json"
        try:
            with open(fb_path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(fb, f)
            os.replace(fb_path + ".tmp", fb_path)
            tag = "👍 JUTALOM (+1)" if reward > 0 else "👎 BÜNTETÉS (-1)"
            self.lbl_rl_fb_ack.setStyleSheet("color: #ffd54f; font-size: 10px; font-weight: bold;")
            self.lbl_rl_fb_ack.setText(f"⏳ Küldés a Parancsnoknak ({tag})...")
            self.lbl_status.setText(
                f"{tag} elküldve → Pending #{fb['ticket']} ({fb['order_kind']} @ {fb['price']:.2f})"
            )
        except Exception as e:
            self.lbl_status.setText(f"⚠️ RL visszajelzés mentési hiba: {e}")

    def _update_watch_only_style(self, watching: bool):
        if watching:
            self.btn_watch_only.setText("👁️ FIGYELÉS AKTÍV")
            self.btn_watch_only.setStyleSheet(
                "QPushButton { background-color: #1f618d; color: #ffffff; border: 2px solid #5dade2; border-radius: 4px; font-size: 12px; font-weight: bold; }"
            )
        else:
            self.btn_watch_only.setText("👁️ Csak Figyelés")
            self.btn_watch_only.setStyleSheet(
                "QPushButton { background-color: #2a2e36; color: #cfd8dc; border: 1px solid #4d535e; border-radius: 4px; font-size: 12px; font-weight: bold; }"
                "QPushButton:hover { border-color: #5dade2; }"
            )

    def _on_watch_only_toggled(self):
        watching = self.btn_watch_only.isChecked()
        if watching:
            self.btn_master.setChecked(False)
            self.cfg.trading_enabled = False
            self._update_master_style(False)
            self._update_watch_only_style(True)
            self._apply_and_save()
            self._ensure_trader_started()
            self.lbl_status.setText("👁️ CSAK FIGYELÉS AKTÍV — Trader figyel/naplóz, de nem kereskedik!")
        else:
            self._update_watch_only_style(False)

    def _on_master_toggled(self):
        self.cfg.trading_enabled = self.btn_master.isChecked()
        if self.cfg.trading_enabled and hasattr(self, "btn_watch_only"):
            self.btn_watch_only.setChecked(False)
            self._update_watch_only_style(False)
        if self.cfg.trading_enabled:
            if getattr(self, "v9_mode", "off") == "demo" or self._is_v9_running_demo():
                self._stop_v9_runner()
                self.v9_mode = "off"
                self._save_v9_mode("off")
                self._refresh_v9_stats(self._detect_active_instrument()[0])
            if getattr(self, "wm_acad_mode", "off") in ("demo_exam", "demo_wingman"):
                self._stop_wm_acad_runner()
                self.wm_acad_mode = "off"
                self._save_wm_acad_mode("off")
                self._refresh_wm_acad_stats(self._detect_active_instrument()[0])
            self.cfg.reload_seq = int(time.time() * 1000)
        self._update_master_style(self.cfg.trading_enabled)
        self._apply_and_save()
        if self.cfg.trading_enabled:
            self._ensure_trader_started()

    def _on_reload_model_clicked(self):
        self.cfg.reload_seq = int(time.time() * 1000)
        self._apply_and_save()
        self.lbl_status.setText("🔄 Modell frissítés elküldve — leállás nélküli hot-reload...")

    def _on_restart_panel_clicked(self):
        self.lbl_status.setText("♻️ Panel újraindítása a legfrissebb verzióval...")
        QApplication.processEvents()
        os.execv(sys.executable, [sys.executable] + sys.argv)

    def _on_wake_clicked(self):
        self.btn_master.setChecked(True)
        if hasattr(self, "btn_watch_only"):
            self.btn_watch_only.setChecked(False)
            self._update_watch_only_style(False)
        self.cfg.trading_enabled = True
        self.cfg.wake_seq = int(time.time() * 1000)
        if getattr(self, "v9_mode", "off") == "demo" or self._is_v9_running_demo():
            self._stop_v9_runner()
            self.v9_mode = "off"
            self._save_v9_mode("off")
            self._refresh_v9_stats(self._detect_active_instrument()[0])
        if getattr(self, "wm_acad_mode", "off") in ("demo_exam", "demo_wingman"):
            self._stop_wm_acad_runner()
            self.wm_acad_mode = "off"
            self._save_wm_acad_mode("off")
            self._refresh_wm_acad_stats(self._detect_active_instrument()[0])
        self._update_master_style(True)
        if not self._is_trader_running():
            subprocess.Popen(
                ["bash", "/data/LGBM_copilot/smc_trader_start.sh"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        self._apply_and_save()
        self.lbl_status.setText("⚡ ÉBRESZTŐ elküldve — Trader kényszerített indulás / cooldown törlés!")

    def _update_human_override_styles(self):
        bc_on = self.btn_auto_basket.isChecked()
        if bc_on:
            self.btn_auto_basket.setText("🔒 Auto Kosárzárás: BE")
            self.btn_auto_basket.setStyleSheet(
                "QPushButton { background-color: #194d33; color: #d1fae5; border: 1px solid #2ecc71; border-radius: 4px; font-size: 11px; font-weight: bold; }"
            )
        else:
            self.btn_auto_basket.setText("🔓 Auto Kosárzárás: KI (Emberi)")
            self.btn_auto_basket.setStyleSheet(
                "QPushButton { background-color: #7c2d12; color: #fde68a; border: 2px solid #f59e0b; border-radius: 4px; font-size: 11px; font-weight: bold; }"
            )
        cut_on = self.btn_abandon_early.isChecked()
        if cut_on:
            self.btn_abandon_early.setText("✂️ Korai Vágás: BE")
            self.btn_abandon_early.setStyleSheet(
                "QPushButton { background-color: #24303c; color: #e2e8f0; border: 1px solid #475569; border-radius: 4px; font-size: 11px; font-weight: bold; }"
            )
        else:
            self.btn_abandon_early.setText("🛡️ Korai Vágás: KI (Tiltva)")
            self.btn_abandon_early.setStyleSheet(
                "QPushButton { background-color: #5b21b6; color: #ede9fe; border: 2px solid #a78bfa; border-radius: 4px; font-size: 11px; font-weight: bold; }"
            )
        if hasattr(self, "btn_manual_exit_only"):
            me_on = self.btn_manual_exit_only.isChecked()
            if me_on:
                self.btn_manual_exit_only.setText("🔒 CSAK PILÓTA ZÁR (NO-SL): BE")
                self.btn_manual_exit_only.setStyleSheet(
                    "QPushButton { background-color: #7f1d1d; color: #fecaca; border: 2px solid #ef4444; border-radius: 4px; font-size: 11px; font-weight: bold; }"
                )
            else:
                self.btn_manual_exit_only.setText("✋ Csak Pilóta Zár (NO-SL): KI")
                self.btn_manual_exit_only.setStyleSheet(
                    "QPushButton { background-color: #24303c; color: #e2e8f0; border: 1px solid #475569; border-radius: 4px; font-size: 11px; font-weight: bold; }"
                )
        wing_on = self.btn_wingman.isChecked()
        if wing_on:
            self.btn_wingman.setText("🛡️ Szárnysegéd: BE")
            self.btn_wingman.setStyleSheet(
                "QPushButton { background-color: #0e7490; color: #ecfeff; border: 1px solid #22d3ee; border-radius: 4px; font-size: 11px; font-weight: bold; }"
            )
        else:
            self.btn_wingman.setText("🤖 Önálló Mód")
            self.btn_wingman.setStyleSheet(
                "QPushButton { background-color: #7c2d12; color: #fde68a; border: 1px solid #f59e0b; border-radius: 4px; font-size: 11px; font-weight: bold; }"
            )
        if hasattr(self, "btn_sl_duelist"):
            kd_on = self.btn_sl_duelist.isChecked()
            if kd_on:
                self.btn_sl_duelist.setText("🤺 SL Duelist (Kentaur): BE")
                self.btn_sl_duelist.setStyleSheet(
                    "QPushButton { background-color: #6b21a8; color: #f5d0fe; border: 2px solid #c084fc; border-radius: 4px; font-size: 11px; font-weight: bold; }"
                )
            else:
                self.btn_sl_duelist.setText("🤺 SL Duelist (Kentaur): KI")
                self.btn_sl_duelist.setStyleSheet(
                    "QPushButton { background-color: #24303c; color: #94a3b8; border: 1px solid #475569; border-radius: 4px; font-size: 11px; font-weight: bold; }"
                    "QPushButton:hover { border-color: #c084fc; color: #f5d0fe; }"
                )

    def _on_fortress_profile_changed(self):
        if not hasattr(self, "cmb_fortress_profile"):
            return
        prof = str(self.cmb_fortress_profile.currentData() or "normal").lower()
        self.cfg.fortress_profile = prof
        self._apply_and_save()
        self._update_instrument_banner()
        self.lbl_status.setText(
            f"🏰 Lab M Erőd Profil váltva: {prof.upper()} → élő hot-reload elküldve!"
        )

    def _on_sl_duelist_toggled(self):
        self.cfg.sl_duelist_mode = self.btn_sl_duelist.isChecked()
        self._update_human_override_styles()
        self._apply_and_save()
        self._update_instrument_banner()
        self.lbl_status.setText(
            "🤺 SL Duelist (Kentaur) BE — 0 kézinél vár, külön DD-büntetett napló, V7B érintetlen!"
            if self.cfg.sl_duelist_mode
            else "🎖️ SL Duelist (Kentaur) KI — Visszaállt az autonóm V7B / Szárnysegéd mód!"
        )

    def _refresh_kentaur_stats(self, sym: str):
        if not hasattr(self, "lbl_kentaur_stats"):
            return
        k_path = f"/data/LGBM_copilot/state/sl_duelist_kentaur_{sym}.jsonl"
        n_ep, net_pl, radj_sum, wins, lucky_pen = 0, 0.0, 0.0, 0, 0
        if os.path.exists(k_path):
            try:
                with open(k_path, "r", encoding="utf-8") as f:
                    for ln in f:
                        ln = ln.strip()
                        if not ln:
                            continue
                        row = json.loads(ln)
                        n_ep += 1
                        pl = float(row.get("realized_pnl_usd", 0.0) or 0.0)
                        ra = float(row.get("risk_adj_score", 0.0) or 0.0)
                        net_pl += pl
                        radj_sum += ra
                        if pl > 0.0:
                            wins += 1
                        if row.get("verdict") == "LUCKY_DD_PENALTY":
                            lucky_pen += 1
            except Exception:
                pass
        active = bool(getattr(self.cfg, "sl_duelist_mode", False))
        col = "#c084fc" if active else "#cbd5e1"
        bdr = "#c084fc" if active else "#475569"
        bg = "#2e1065" if active else "#141720"
        self.lbl_kentaur_stats.setStyleSheet(
            f"background-color: {bg}; color: {col}; border: 1px solid {bdr}; "
            "border-radius: 4px; padding: 2px 6px; font-size: 10px; font-weight: bold;"
        )
        luck_s = f" | ⚠️DD:{lucky_pen}" if lucky_pen else ""
        self.lbl_kentaur_stats.setText(
            f"📊 Kentaur: {n_ep} csata ({wins}W) | Net: ${net_pl:+.2f} | RiskAdj: {radj_sum:+.2f}{luck_s}"
        )

    def _load_v9_mode(self) -> str:
        try:
            if os.path.exists(V9_PREFS_PATH):
                with open(V9_PREFS_PATH, "r", encoding="utf-8") as f:
                    d = json.load(f)
                m = str(d.get("v9_guerrilla_mode", "off")).lower()
                if m in ("off", "shadow", "demo"):
                    return m
        except Exception:
            pass
        return "off"

    def _save_v9_mode(self, mode: str) -> None:
        m = mode if mode in ("off", "shadow", "demo") else "off"
        data = {}
        try:
            if os.path.exists(V9_PREFS_PATH):
                with open(V9_PREFS_PATH, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, dict):
                    data = raw
        except Exception:
            data = {}
        data["v9_guerrilla_mode"] = m
        try:
            os.makedirs(os.path.dirname(V9_PREFS_PATH), exist_ok=True)
            tmp = f"{V9_PREFS_PATH}.tmp.{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp, V9_PREFS_PATH)
        except Exception:
            pass

    def _get_v9_pid(self):
        try:
            if os.path.exists(V9_PID_PATH):
                with open(V9_PID_PATH, "r", encoding="utf-8") as f:
                    pid = int(f.read().strip())
                if os.path.exists(f"/proc/{pid}"):
                    return pid
        except Exception:
            pass
        try:
            out = subprocess.check_output(
                ["pgrep", "-f", "btc_v9_guerrilla/live_runner.py"], text=True
            ).strip()
            for tok in out.splitlines():
                if tok.strip().isdigit():
                    return int(tok.strip())
        except Exception:
            pass
        return None

    def _read_v9_status(self) -> dict:
        try:
            if os.path.exists(V9_STATUS_PATH):
                with open(V9_STATUS_PATH, "r", encoding="utf-8") as f:
                    d = json.load(f)
                if isinstance(d, dict):
                    return d
        except Exception:
            pass
        return {}

    def _is_v9_running_demo(self) -> bool:
        pid = self._get_v9_pid()
        if not pid:
            return False
        st = self._read_v9_status()
        return str(st.get("mode", "")).lower() == "demo"

    def _stop_v9_runner(self) -> None:
        pid = self._get_v9_pid()
        if pid:
            try:
                os.kill(pid, signal.SIGTERM)
                time.sleep(0.4)
                if os.path.exists(f"/proc/{pid}"):
                    os.kill(pid, signal.SIGKILL)
            except Exception:
                pass
        try:
            subprocess.run(
                ["pkill", "-f", "btc_v9_guerrilla/live_runner.py"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            pass
        try:
            if os.path.exists(V9_PID_PATH):
                os.remove(V9_PID_PATH)
        except Exception:
            pass

    def _stop_legacy_trader(self) -> None:
        try:
            subprocess.run(
                ["pkill", "-f", "smc_live_trader.py"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            pass

    def _start_v9_runner(self, mode: str):
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["CUDA_VISIBLE_DEVICES"] = "0"
        env["TRA_TCN_DISABLED"] = "1"
        env["PYTHONPATH"] = "/data/LGBM_copilot/src"
        env["V9_GUERRILLA_MODE"] = mode
        py_bin = "/home/Jules/jules_venv/bin/python"
        if not os.path.exists(py_bin):
            py_bin = sys.executable
        # Régi status JSON törlése, hogy ne olvasson vissza elavult shadow/off állapotot!
        try:
            if os.path.exists(V9_STATUS_PATH):
                os.remove(V9_STATUS_PATH)
        except Exception:
            pass
        log_f = open(V9_LOG_PATH, "a", encoding="utf-8")
        proc = subprocess.Popen(
            [py_bin, "-u", V9_RUNNER_PATH, "--mode", mode, "--symbol", "BTCUSD"],
            env=env,
            stdout=log_f,
            stderr=log_f,
            start_new_session=True,
        )
        try:
            log_f.close()
        except Exception:
            pass
        try:
            with open(V9_PID_PATH, "w", encoding="utf-8") as f:
                f.write(str(proc.pid))
        except Exception:
            pass
        return proc.pid

    def _set_v9_mode(self, target_mode: str):
        sym, _ = self._detect_active_instrument()
        if target_mode != "off" and "BTC" not in str(sym).upper():
            self.lbl_status.setText("⚔️ v9 Gerilla 5m csak BTCUSD-n indítható!")
            return
        if target_mode not in ("off", "shadow", "demo"):
            target_mode = "off"

        if target_mode == "off":
            self._stop_v9_runner()
            self.v9_mode = "off"
            self._save_v9_mode("off")
            self._update_master_style(self.cfg.trading_enabled)
            self.lbl_status.setText("⚪ v9 Gerilla 5m LEÁLLÍTVA — alaprendszer aktív.")
        elif target_mode == "shadow":
            self._stop_v9_runner()
            self.v9_mode = "shadow"
            self._save_v9_mode("shadow")
            pid = self._start_v9_runner("shadow")
            self._update_master_style(self.cfg.trading_enabled)
            self.lbl_status.setText(f"👁️ v9 Gerilla 5m PAPÍR mód elindítva (PID {pid}) — 0 MT5 megbízás, csak naplóz!")
        else:
            # Szigorú kölcsönös kizárás: régi Copilot STOP + smc_live_trader + Academy demo leállítása!
            if getattr(self, "wm_acad_mode", "off") in ("demo_exam", "demo_wingman"):
                self._stop_wm_acad_runner()
                self.wm_acad_mode = "off"
                self._save_wm_acad_mode("off")
                self._refresh_wm_acad_stats(sym)
            self.v9_mode = "demo"
            self._save_v9_mode("demo")
            self.btn_master.setChecked(False)
            self.cfg.trading_enabled = False
            self._update_master_style(False)
            save_copilot_config(self.cfg)
            self._stop_legacy_trader()
            self._stop_v9_runner()
            pid = self._start_v9_runner("demo")
            self.lbl_status.setText(f"🧪 v9 Gerilla 5m DEMO mód elindítva (PID {pid}) — régi Trader leállítva!")

        self._refresh_v9_stats(sym)

    def _on_v9_guerrilla_clicked(self):
        order = ("off", "shadow", "demo")
        cur = getattr(self, "v9_mode", "off")
        nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else "shadow"
        self._set_v9_mode(nxt)

    def _refresh_v9_stats(self, sym: str):
        if not hasattr(self, "btn_v9_demo") or not hasattr(self, "lbl_v9_stats"):
            return
        is_btc = "BTC" in str(sym).upper()
        if not is_btc:
            for b in (self.btn_v9_off, self.btn_v9_shadow, self.btn_v9_demo):
                b.setEnabled(False)
                b.setStyleSheet(
                    "QPushButton { background-color: #20242a; color: #64748b; border: 1px solid #334155; border-radius: 4px; font-size: 10px; font-weight: bold; }"
                )
            self.lbl_v9_stats.setText("⚔️ v9 5m: csak BTCUSD-n aktív")
            return

        for b in (self.btn_v9_off, self.btn_v9_shadow, self.btn_v9_demo):
            b.setEnabled(True)

        mode = getattr(self, "v9_mode", "off")
        pid = self._get_v9_pid()
        st = self._read_v9_status()
        # Csak akkor fogadjuk el a státusz JSON-t, ha ugyanehhez a PID-hez tartozik!
        st_fresh = bool(pid and int(st.get("pid", 0) or 0) == int(pid))

        idle_qss = (
            "QPushButton { background-color: #24303c; color: #94a3b8; border: 1px solid #475569; border-radius: 4px; font-size: 10px; font-weight: bold; }"
            "QPushButton:hover { border-color: #64748b; color: #e2e8f0; }"
        )
        self.btn_v9_off.setStyleSheet(
            "QPushButton { background-color: #334155; color: #f8fafc; border: 2px solid #94a3b8; border-radius: 4px; font-size: 10px; font-weight: bold; }"
            if mode == "off" else idle_qss
        )
        self.btn_v9_shadow.setStyleSheet(
            "QPushButton { background-color: #0369a1; color: #e0f2fe; border: 2px solid #38bdf8; border-radius: 4px; font-size: 10px; font-weight: bold; }"
            if mode == "shadow" else idle_qss
        )
        self.btn_v9_demo.setStyleSheet(
            "QPushButton { background-color: #16a34a; color: #ffffff; border: 2px solid #4ade80; border-radius: 4px; font-size: 10px; font-weight: bold; }"
            if mode == "demo" else idle_qss
        )

        if mode == "demo":
            bdr, col, bg = "#22c55e", "#86efac", "#14291e"
        elif mode == "shadow":
            bdr, col, bg = "#38bdf8", "#7dd3fc", "#132231"
        else:
            bdr, col, bg = "#475569", "#cbd5e1", "#141720"

        self.lbl_v9_stats.setStyleSheet(
            f"background-color: {bg}; color: {col}; border: 1px solid {bdr}; "
            "border-radius: 4px; padding: 2px 6px; font-size: 10px; font-weight: bold;"
        )
        if pid:
            tag = "🧪 DEMO" if mode == "demo" else ("👁️ PAPÍR" if mode == "shadow" else "⚔️ v9")
            if st_fresh:
                legs = int(st.get("active_legs", 0) or 0)
                spd = float(st.get("spread_usd", 0.0) or 0.0)
                pnl = float(st.get("daily_realized_usd", 0.0) or 0.0)
                tr = int(st.get("daily_trades", 0) or 0)
                self.lbl_v9_stats.setText(
                    f"{tag} (PID {pid}) | Láb:{legs}/2 | Spd:${spd:.2f} | Napi:${pnl:+.2f} ({tr}tr)"
                )
            else:
                self.lbl_v9_stats.setText(f"{tag} (Indul... PID {pid}) | Bemelegítés...")
        elif mode in ("shadow", "demo"):
            self.lbl_v9_stats.setText(f"⚔️ v9 5m ({mode.upper()}): nem fut — kattints!")
        else:
            self.lbl_v9_stats.setText("⚔️ v9 5m: KI | Válassz: Papír / DEMO")

    # ------------------------------------------------------------------
    # Wingman Academy (5m + 2m/3m) Lifecycle & Status
    # ------------------------------------------------------------------
    def _load_wm_acad_mode(self) -> str:
        try:
            if os.path.exists(V9_PREFS_PATH):
                with open(V9_PREFS_PATH, "r", encoding="utf-8") as f:
                    d = json.load(f)
                m = str(d.get("wingman_academy_mode", "off")).lower()
                if m in ("off", "paper", "demo_exam", "demo_wingman"):
                    return m
        except Exception:
            pass
        return "off"

    def _save_wm_acad_mode(self, mode: str) -> None:
        m = mode if mode in ("off", "paper", "demo_exam", "demo_wingman") else "off"
        data = {}
        try:
            if os.path.exists(V9_PREFS_PATH):
                with open(V9_PREFS_PATH, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, dict):
                    data = raw
        except Exception:
            data = {}
        data["wingman_academy_mode"] = m
        try:
            os.makedirs(os.path.dirname(V9_PREFS_PATH), exist_ok=True)
            tmp = f"{V9_PREFS_PATH}.tmp.{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp, V9_PREFS_PATH)
        except Exception:
            pass

    def _get_wm_acad_pid(self):
        try:
            if os.path.exists(WM_ACAD_PID_PATH):
                with open(WM_ACAD_PID_PATH, "r", encoding="utf-8") as f:
                    pid = int(f.read().strip())
                if os.path.exists(f"/proc/{pid}"):
                    return pid
        except Exception:
            pass
        try:
            out = subprocess.check_output(
                ["pgrep", "-f", "wingman_academy/wingman_live_runner.py"], text=True
            ).strip()
            for tok in out.splitlines():
                if tok.strip().isdigit():
                    return int(tok.strip())
        except Exception:
            pass
        return None

    def _read_wm_acad_status(self) -> dict:
        try:
            if os.path.exists(WM_ACAD_STATUS_PATH):
                with open(WM_ACAD_STATUS_PATH, "r", encoding="utf-8") as f:
                    d = json.load(f)
                if isinstance(d, dict):
                    return d
        except Exception:
            pass
        return {}

    def _stop_wm_acad_runner(self) -> None:
        pid = self._get_wm_acad_pid()
        if pid:
            try:
                os.kill(pid, signal.SIGTERM)
                time.sleep(0.3)
                if os.path.exists(f"/proc/{pid}"):
                    os.kill(pid, signal.SIGKILL)
            except Exception:
                pass
        try:
            subprocess.run(
                ["pkill", "-f", "wingman_academy/wingman_live_runner.py"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except Exception:
            pass
        try:
            if os.path.exists(WM_ACAD_PID_PATH):
                os.remove(WM_ACAD_PID_PATH)
        except Exception:
            pass

    def _load_wm_shield_mode(self) -> str:
        try:
            if os.path.exists(V9_PREFS_PATH):
                with open(V9_PREFS_PATH, "r", encoding="utf-8") as f:
                    d = json.load(f)
                m = str(d.get("wingman_shield_mode", "hybrid")).lower()
                if m in ("hybrid", "pajzs", "legzsak", "off"):
                    return m
        except Exception:
            pass
        return "hybrid"

    def _save_wm_shield_mode(self, mode: str) -> None:
        m = mode if mode in ("hybrid", "pajzs", "legzsak", "off") else "hybrid"
        data = {}
        try:
            if os.path.exists(V9_PREFS_PATH):
                with open(V9_PREFS_PATH, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, dict):
                    data = raw
        except Exception:
            data = {}
        data["wingman_shield_mode"] = m
        try:
            os.makedirs(os.path.dirname(V9_PREFS_PATH), exist_ok=True)
            tmp = f"{V9_PREFS_PATH}.tmp.{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp, V9_PREFS_PATH)
        except Exception:
            pass

    def _on_wm_shield_changed(self):
        if not hasattr(self, "cmb_wm_shield"):
            return
        m = str(self.cmb_wm_shield.currentData() or "hybrid")
        self.wm_shield_mode = m
        self._save_wm_shield_mode(m)
        self.lbl_status.setText(f"🛡️🎈 Pajzs–Légzsák mód mentve: {m.upper()} (következő Wingman indításkor aktív).")

    def _start_wm_acad_runner(self, mode: str):
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["CUDA_VISIBLE_DEVICES"] = "0"
        env["TRA_TCN_DISABLED"] = "1"
        env["PYTHONPATH"] = "/data/LGBM_copilot/src"
        py_bin = "/home/Jules/jules_venv/bin/python"
        if not os.path.exists(py_bin):
            py_bin = sys.executable
        try:
            if os.path.exists(WM_ACAD_STATUS_PATH):
                os.remove(WM_ACAD_STATUS_PATH)
        except Exception:
            pass
        sh_mode = str(getattr(self, "wm_shield_mode", "hybrid") or "hybrid")
        log_f = open(WM_ACAD_LOG_PATH, "a", encoding="utf-8")
        proc = subprocess.Popen(
            [py_bin, "-u", WM_ACAD_RUNNER_PATH, "--mode", mode, "--symbol", "BTCUSD", "--shield-mode", sh_mode],
            env=env, stdout=log_f, stderr=log_f, start_new_session=True,
        )
        try:
            log_f.close()
        except Exception:
            pass
        try:
            with open(WM_ACAD_PID_PATH, "w", encoding="utf-8") as f:
                f.write(str(proc.pid))
        except Exception:
            pass
        return proc.pid

    def _set_wm_acad_mode(self, target_mode: str):
        sym, _ = self._detect_active_instrument()
        if target_mode != "off" and "BTC" not in str(sym).upper():
            self.lbl_status.setText("🎓 Wingman Academy csak BTCUSD-n indítható!")
            return
        if target_mode not in ("off", "paper", "demo_exam", "demo_wingman"):
            target_mode = "off"

        if target_mode == "off":
            self._stop_wm_acad_runner()
            self.wm_acad_mode = "off"
            self._save_wm_acad_mode("off")
            self.lbl_status.setText("⚪ Wingman Academy LEÁLLÍTVA.")
        elif target_mode == "paper":
            self._stop_wm_acad_runner()
            self.wm_acad_mode = "paper"
            self._save_wm_acad_mode("paper")
            pid = self._start_wm_acad_runner("paper")
            self.lbl_status.setText(f"👁️ Academy PAPÍR mód indul (PID {pid}) — 0 MT5 megbízás!")
        else:
            # Szigorú kölcsönös kizárás v9 DEMO és régi Trader ellen!
            self._stop_v9_runner()
            self.v9_mode = "off"
            self._save_v9_mode("off")
            self.btn_master.setChecked(False)
            self.cfg.trading_enabled = False
            self._update_master_style(False)
            save_copilot_config(self.cfg)
            self._stop_legacy_trader()
            self._stop_wm_acad_runner()
            self.wm_acad_mode = target_mode
            self._save_wm_acad_mode(target_mode)
            pid = self._start_wm_acad_runner(target_mode)
            lbl = "Demo Vizsga" if target_mode == "demo_exam" else "Demo Wingman"
            self.lbl_status.setText(f"🎓 Academy {lbl} indul (PID {pid}) — régi Trader/v9 DEMO leállítva!")
        self._refresh_v9_stats(sym)
        self._refresh_wm_acad_stats(sym)

    def _refresh_wm_acad_stats(self, sym: str):
        if not hasattr(self, "btn_wm_wingman") or not hasattr(self, "lbl_wm_acad_stats"):
            return
        is_btc = "BTC" in str(sym).upper()
        for b in (self.btn_wm_off, self.btn_wm_paper, self.btn_wm_exam, self.btn_wm_wingman):
            b.setEnabled(is_btc)
        if not is_btc:
            self.lbl_wm_acad_stats.setText("🎓 Academy: csak BTCUSD-n aktív")
            return
        mode = getattr(self, "wm_acad_mode", "off")
        pid = self._get_wm_acad_pid()
        st = self._read_wm_acad_status()
        st_fresh = bool(pid and int(st.get("pid", 0) or 0) == int(pid))
        idle_qss = (
            "QPushButton { background-color: #24303c; color: #94a3b8; border: 1px solid #475569; border-radius: 4px; font-size: 10px; font-weight: bold; }"
        )
        self.btn_wm_off.setStyleSheet(
            "QPushButton { background-color: #334155; color: #f8fafc; border: 2px solid #94a3b8; border-radius: 4px; font-size: 10px; font-weight: bold; }"
            if mode == "off" else idle_qss
        )
        self.btn_wm_paper.setStyleSheet(
            "QPushButton { background-color: #0369a1; color: #e0f2fe; border: 2px solid #38bdf8; border-radius: 4px; font-size: 10px; font-weight: bold; }"
            if mode == "paper" else idle_qss
        )
        self.btn_wm_exam.setStyleSheet(
            "QPushButton { background-color: #b45309; color: #fef3c7; border: 2px solid #f59e0b; border-radius: 4px; font-size: 10px; font-weight: bold; }"
            if mode == "demo_exam" else idle_qss
        )
        self.btn_wm_wingman.setStyleSheet(
            "QPushButton { background-color: #15803d; color: #dcfce7; border: 2px solid #4ade80; border-radius: 4px; font-size: 10px; font-weight: bold; }"
            if mode == "demo_wingman" else idle_qss
        )
        if pid and st_fresh:
            if st.get("feed_mismatch"):
                self.lbl_wm_acad_stats.setText(
                    f"⚠️ {st['feed_mismatch']} | PID {pid} várakozik BTC feedre"
                )
            else:
                sc = st.get("score", {}) or {}
                chop_tag = "⚠️A/B TILT" if sc.get("chop_blocked", True) else "🟢A/B OK"
                pnl = float(st.get("daily_realized_usd", 0.0) or 0.0)
                legs = int(st.get("active_legs", 0) or 0)
                spd = float(st.get("spread_usd", 0.0) or 0.0)
                adv = f" | {st['manual_alert']}" if st.get("manual_alert") else ""
                hs = st.get("hybrid_shield") or {}
                hs_badge = f" | {hs['state_badge']}" if hs.get("state_badge") else ""
                self.lbl_wm_acad_stats.setText(
                    f"5m:{sc.get('lbl_5m','—')} 3m:{sc.get('lbl_3m','—')} 2m:{sc.get('lbl_2m','—')} | {chop_tag} | Láb:{legs}/2 Spd:${spd:.1f} ${pnl:+.2f}{hs_badge}{adv}"
                )
        elif pid:
            self.lbl_wm_acad_stats.setText(f"🎓 Academy ({mode}) PID {pid} | Bemelegítés...")
        else:
            self.lbl_wm_acad_stats.setText("🎓 Academy 5m+2/3m: KI | Válassz: Papír / Vizsga / Wingman")

    def _launch_radar_script(self, script_path: str, label: str):
        try:
            subprocess.Popen(["bash", script_path], start_new_session=True)
            self.lbl_status.setText(f"📡 {label} elindítva.")
        except Exception as e:
            self.lbl_status.setText(f"⚠️ {label} indítási hiba: {e}")

    def _on_open_radar_v1(self):
        self._launch_radar_script("/data/LGBM_copilot/start_radar_v1.sh", "V1 Régi Advisor Radar")

    def _on_open_radar_v2(self):
        self._launch_radar_script("/data/LGBM_copilot/start_radar_v2.sh", "V2 Academy/LGBM-PRO Radar (archív)")

    def _on_open_radar_v3(self):
        self._launch_radar_script("/data/LGBM_copilot/start_radar_v3.sh", "V3 Hibrid Radar (6-HMM + TRA-TCN + Meta SMC)")

    def _on_open_academy_radar(self):
        self._on_open_radar_v3()

    def _on_auto_basket_toggled(self):
        self.cfg.auto_basket_close = self.btn_auto_basket.isChecked()
        self._update_human_override_styles()
        self._apply_and_save()
        self.lbl_status.setText(
            "🔒 Auto Kosárzárás BEKAPCSOLVA (robot/trailing/HARVEST arat)"
            if self.cfg.auto_basket_close
            else "🔓 Auto Kosárzárás KIKAPCSOLVA — emberi kézi kontroll (csak -$10 vészfék él!)"
        )

    def _on_abandon_early_toggled(self):
        self.cfg.abandon_early_enabled = self.btn_abandon_early.isChecked()
        self._update_human_override_styles()
        self._apply_and_save()
        self.lbl_status.setText(
            "✂️ Korai Vágás (ABANDON_EARLY) BEKAPCSOLVA"
            if self.cfg.abandon_early_enabled
            else "🛡️ Korai Vágás (ABANDON_EARLY) KIKAPCSOLVA"
        )

    def _on_manual_exit_only_toggled(self):
        self.cfg.manual_exit_only = self.btn_manual_exit_only.isChecked()
        self._update_human_override_styles()
        self._apply_and_save()
        self.lbl_status.setText(
            "🔒 CSAK PILÓTA ZÁR (NO-SL) BEKAPCSOLVA — sem nyerő/vesztő automata zárás, sem SL/TP módosítás nincs!"
            if self.cfg.manual_exit_only
            else "✋ Csak Pilóta Zár (NO-SL) kikapcsolva"
        )

    def _on_wingman_toggled(self):
        self.cfg.wingman_mode = self.btn_wingman.isChecked()
        self._update_human_override_styles()
        self._apply_and_save()
        self.lbl_status.setText(
            "🛡️ Szárnysegéd Mód BEKAPCSOLVA (0 kézi pozíciónál vár; kézinél támogat és fedez)"
            if self.cfg.wingman_mode
            else "🤖 Önálló Mód BEKAPCSOLVA (Config A Parancsnok járőr)"
        )

    def _on_manual_close_clicked(self):
        self.cfg.manual_close_seq = int(time.time() * 1000)
        self._apply_and_save()
        self.lbl_status.setText(
            f"💰 Kézi Kosár Zárás elküldve (seq={self.cfg.manual_close_seq}) → Pozíciók zárása & RL tanítás!"
        )

    def _sync_from_cfg(self):
        self.btn_master.setChecked(self.cfg.trading_enabled)
        self._update_master_style(self.cfg.trading_enabled)
        self.btn_auto_basket.setChecked(bool(getattr(self.cfg, "auto_basket_close", True)))
        self.btn_abandon_early.setChecked(bool(getattr(self.cfg, "abandon_early_enabled", True)))
        if hasattr(self, "btn_manual_exit_only"):
            self.btn_manual_exit_only.setChecked(bool(getattr(self.cfg, "manual_exit_only", False)))
        self.btn_wingman.setChecked(bool(getattr(self.cfg, "wingman_mode", True)))
        if hasattr(self, "btn_sl_duelist"):
            self.btn_sl_duelist.setChecked(bool(getattr(self.cfg, "sl_duelist_mode", False)))
        self._update_human_override_styles()
        self.btn_adv100.setChecked(self.cfg.nn_profile == "adv100")
        self.btn_adv0.setChecked(self.cfg.nn_profile == "adv0")
        self.btn_kz.setChecked(self.cfg.killzone_only)
        self.btn_24h.setChecked(not self.cfg.killzone_only)
        self.chk_sl.setChecked(self.cfg.sl_enabled)
        self.chk_rl.setChecked(self.cfg.rl_enabled)
        self.chk_duelist.setChecked(bool(getattr(self.cfg, "duelist_enabled", True)))
        self.chk_btc_lgbm_mcts.setChecked(bool(getattr(self.cfg, "btc_fa_lgbm_mcts_enabled", True)))
        self.chk_btc_auto_cmd.setChecked(bool(getattr(self.cfg, "btc_wingman_autonomous", True)))
        if hasattr(self, "cmb_fortress_profile"):
            _fp = str(getattr(self.cfg, "fortress_profile", "normal") or "normal").lower()
            _idx = self.cmb_fortress_profile.findData(_fp)
            if _idx < 0:
                _idx = 0
            self.cmb_fortress_profile.blockSignals(True)
            self.cmb_fortress_profile.setCurrentIndex(_idx)
            self.cmb_fortress_profile.blockSignals(False)

        self.btn_pend_only.setChecked(self.cfg.entry_mode == "pending_only")
        self.btn_hybrid.setChecked(self.cfg.entry_mode == "hybrid")
        self.btn_inst_only.setChecked(self.cfg.entry_mode == "instant_only")

        self.sp_tp.setValue(self.cfg.tp_per_001)
        self.sp_sl.setValue(self.cfg.sl_per_001)
        self.sp_basket.setValue(self.cfg.basket_tp)
        self.sp_prune.setValue(self.cfg.pair_prune_min)
        self.sp_reset.setValue(self.cfg.arena_reset_loss)
        self.sp_maxpos.setValue(max(0, min(999, int(self.cfg.max_pos if self.cfg.max_pos is not None else 0))))
        self.sp_maxpend.setValue(max(0, min(999, int(getattr(self.cfg, "max_pend", 0) if getattr(self.cfg, "max_pend", 0) is not None else 0))))
        self.sp_lotmin.setValue(self.cfg.lot_min)
        self.sp_lotmax.setValue(self.cfg.lot_max)
        self.sp_rings.setValue(max(0, min(100, int(self.cfg.pend_rings or 0))))
        self.sp_dist.setValue(max(0.0, float(self.cfg.pend_dist_min or 0.0)))
        self.sp_step.setValue(max(0.0, float(self.cfg.pend_ring_step or 0.0)))
        self.sp_volm.setValue(self.cfg.pend_vol_mult)
        self.sp_speed.setValue(max(1.0, float(self.cfg.speed_mult)))
        self.chk_cooldown.setChecked(bool(getattr(self.cfg, "cooldown_enabled", False)))
        self.sp_cooldown.setValue(max(0.0, float(getattr(self.cfg, "cooldown_min", 0.0))))

    def _detect_active_instrument(self):
        ack = read_config_ack()
        raw_sym = (ack.get("symbol") or os.environ.get("INSTRUMENT", os.environ.get("SYMBOL", "BTCUSD"))).upper()
        if "BTC" in raw_sym:
            sym = "BTCUSD"
        elif "XAU" in raw_sym or "GOLD" in raw_sym:
            sym = "XAUUSD"
        elif "US500" in raw_sym or "SP500" in raw_sym:
            sym = "US500"
        elif "EUR" in raw_sym:
            sym = "EURUSD"
        else:
            sym = raw_sym.replace("-Z", "")
        model_name = ack.get("model_name") or f"nn_actor_critic_{'' if sym == 'BTCUSD' else sym + '_'}{self.cfg.nn_profile}.pt"
        return sym, model_name

    def _update_instrument_banner(self):
        sym, model_name = self._detect_active_instrument()
        self.active_symbol = sym
        btc_on = bool(sym == "BTCUSD" and getattr(self.cfg, "btc_fa_lgbm_mcts_enabled", True))
        if btc_on and "btc_fa_lgbm_mcts_commander" not in str(model_name):
            model_name = "btc_fa_lgbm_mcts_commander.pkl [62d Fa-LGBM + 30d Mély-L2 TCN]"
        btc_tag = "   |   🌲⚔️ BLITZ_TREND/RAID + $3/$8/$18 (10/10)" if btc_on else ""
        if getattr(self.cfg, "sl_duelist_mode", False):
            btc_tag += "   |   🤺 SL DUELIST (KENTAUR)"
        _fp_b = str(getattr(self.cfg, "fortress_profile", "normal") or "normal").lower()
        if _fp_b != "normal":
            btc_tag += f"   |   🏰 ERŐD: {_fp_b.upper()}"
        self.lbl_instrument.setText(f"🎯 Aktív instrumentum: {sym}   |   🧠 Modell: {model_name}{btc_tag}")

    def _load_optuna_preset(self, profile: str) -> dict:
        sym = self._detect_active_instrument()[0]
        presets_path = "/data/LGBM_copilot/state/optuna_presets.json"
        if os.path.exists(presets_path):
            try:
                with open(presets_path, "r", encoding="utf-8") as f:
                    all_p = json.load(f)
                if sym in all_p and profile in all_p[sym]:
                    return all_p[sym][profile]
            except Exception:
                pass
        if profile == "adv100":
            return {
                "basket_tp": 0.50, "tp_per_001": 0.0, "pair_prune_min": 0.15,
                "pend_rings": 2, "pend_dist_min": 40.0, "pend_ring_step": 20.0,
                "pend_vol_mult": 0.60, "max_pos": 4,
            }
        return {
            "basket_tp": 2.50, "tp_per_001": 0.0, "pair_prune_min": 0.0,
            "pend_rings": 2, "pend_dist_min": 32.0, "pend_ring_step": 8.0,
            "pend_vol_mult": 0.0, "max_pos": 7,
        }

    def _apply_preset(self, profile: str):
        p = self._load_optuna_preset(profile)
        self.cfg.nn_profile = profile
        self.cfg.basket_tp = p["basket_tp"]
        self.cfg.tp_per_001 = p["tp_per_001"]
        self.cfg.pair_prune_min = p["pair_prune_min"]
        self.cfg.pend_rings = p["pend_rings"]
        self.cfg.pend_dist_min = p["pend_dist_min"]
        self.cfg.pend_ring_step = p["pend_ring_step"]
        self.cfg.pend_vol_mult = p["pend_vol_mult"]
        self.cfg.max_pos = p["max_pos"]
        self.cfg.arena_reset_loss = 0.0
        self._sync_from_cfg()
        self._apply_and_save()

    def _preset_adv100(self):
        self._apply_preset("adv100")

    def _preset_adv0(self):
        self._apply_preset("adv0")

    def _apply_and_save(self):
        self.cfg.trading_enabled = self.btn_master.isChecked()
        self._update_master_style(self.cfg.trading_enabled)
        self.cfg.nn_profile = "adv100" if self.btn_adv100.isChecked() else "adv0"
        self.cfg.killzone_only = self.btn_kz.isChecked()
        self.cfg.sl_enabled = self.chk_sl.isChecked()
        self.cfg.rl_enabled = self.chk_rl.isChecked()
        self.cfg.duelist_enabled = self.chk_duelist.isChecked()
        self.cfg.btc_fa_lgbm_mcts_enabled = self.chk_btc_lgbm_mcts.isChecked()
        self.cfg.btc_wingman_autonomous = self.chk_btc_auto_cmd.isChecked()
        if self.cfg.btc_fa_lgbm_mcts_enabled:
            self.cfg.use_btc_model = False
        self.cfg.meta_engine = "meta_nn_hmm"
        if self.btn_pend_only.isChecked():
            self.cfg.entry_mode = "pending_only"
        elif self.btn_inst_only.isChecked():
            self.cfg.entry_mode = "instant_only"
        else:
            self.cfg.entry_mode = "hybrid"

        for sp in (
            self.sp_tp,
            self.sp_sl,
            self.sp_basket,
            self.sp_prune,
            self.sp_reset,
            self.sp_maxpos,
            self.sp_maxpend,
            self.sp_lotmin,
            self.sp_lotmax,
            self.sp_rings,
            self.sp_dist,
            self.sp_step,
            self.sp_volm,
            self.sp_speed,
            self.sp_cooldown,
        ):
            sp.interpretText()

        self.cfg.tp_per_001 = round(self.sp_tp.value(), 2)
        self.cfg.sl_per_001 = round(self.sp_sl.value(), 2)
        self.cfg.basket_tp = round(self.sp_basket.value(), 2)
        self.cfg.pair_prune_min = round(self.sp_prune.value(), 2)
        self.cfg.arena_reset_loss = round(self.sp_reset.value(), 2)
        self.cfg.max_pos = max(0, int(self.sp_maxpos.value()))
        self.cfg.max_pend = max(0, int(self.sp_maxpend.value()))
        self.cfg.lot_min = round(self.sp_lotmin.value(), 2)
        self.cfg.lot_max = max(self.cfg.lot_min, round(self.sp_lotmax.value(), 2))
        self.cfg.pend_rings = max(0, int(self.sp_rings.value()))
        self.cfg.pend_dist_min = max(0.0, round(self.sp_dist.value(), 2))
        self.cfg.pend_ring_step = max(0.0, round(self.sp_step.value(), 2))
        self.cfg.pend_vol_mult = round(self.sp_volm.value(), 2)
        self.cfg.speed_mult = round(self.sp_speed.value(), 2)
        self.cfg.cooldown_enabled = self.chk_cooldown.isChecked()
        self.cfg.cooldown_min = round(self.sp_cooldown.value(), 1)
        self.cfg.auto_basket_close = self.btn_auto_basket.isChecked()
        self.cfg.abandon_early_enabled = self.btn_abandon_early.isChecked()
        if hasattr(self, "btn_manual_exit_only"):
            self.cfg.manual_exit_only = self.btn_manual_exit_only.isChecked()
        self.cfg.wingman_mode = self.btn_wingman.isChecked()
        if hasattr(self, "btn_sl_duelist"):
            self.cfg.sl_duelist_mode = self.btn_sl_duelist.isChecked()
        if hasattr(self, "cmb_fortress_profile"):
            self.cfg.fortress_profile = str(self.cmb_fortress_profile.currentData() or "normal").lower()
        self.cfg.config_seq = int(time.time() * 1000)

        save_copilot_config(self.cfg)
        self._update_human_override_styles()
        self._cfg_mtime = get_config_mtime()
        self._start_save_ack_animation(self.cfg.config_seq)
        st = "AKTÍV" if self.cfg.trading_enabled else "STOP"
        self.lbl_status.setText(
            f"📤 [{st}] Mentve (SEQ {self.cfg.config_seq}) → Várakozás Trader visszaigazolásra..."
        )

    def _reset_save_btn_style(self):
        self.btn_save.setText("💾 Alkalmaz (Élő Hot-Reload)")
        self.btn_save.setStyleSheet(
            "QPushButton { background-color: #27ae60; color: #ffffff; border: 1px solid #2ecc71; border-radius: 4px; padding: 7px 12px; font-weight: bold; }"
            "QPushButton:hover { background-color: #2ecc71; border-color: #ffffff; }"
        )

    def _start_save_ack_animation(self, seq: int):
        self._reset_btn_timer.stop()
        self._ack_seq_pending = seq
        self._ack_sent_ts = time.time()
        self._ack_anim_step = 0
        self._poll_save_ack()
        self._ack_timer.start(120)

    def _poll_save_ack(self):
        frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
        spin = frames[self._ack_anim_step % len(frames)]
        self._ack_anim_step += 1
        elapsed_ms = int((time.time() - self._ack_sent_ts) * 1000)

        ack = read_config_ack()
        if ack.get("ack_seq") == self._ack_seq_pending:
            self._ack_timer.stop()
            pid = ack.get("pid", "?")
            self.btn_save.setText(f"✅ VISSZAIGAZOLVA! ({elapsed_ms} ms)")
            self.btn_save.setStyleSheet(
                "QPushButton { background-color: #16a085; color: #ffffff; border: 2px solid #1abc9c; border-radius: 4px; padding: 7px 12px; font-weight: bold; }"
            )
            self.lbl_status.setText(
                f"✅ Oda-vissza ACK (PID {pid}, {elapsed_ms} ms): {ack.get('summary', '')}"
            )
            self._reset_btn_timer.start(2600)
            return

        if elapsed_ms >= 3500:
            self._ack_timer.stop()
            self.btn_save.setText("⚠️ Mentve (Trader nem válaszolt)")
            self.btn_save.setStyleSheet(
                "QPushButton { background-color: #b7791f; color: #ffffff; border: 2px solid #f6ad55; border-radius: 4px; padding: 7px 12px; font-weight: bold; }"
            )
            self.lbl_status.setText(
                "⚠️ Konfig elmentve, de a Trader (smc_live_trader.py) nem küldött ACK-t 3.5s alatt."
            )
            self._reset_btn_timer.start(3000)
            return

        bg = "#1f4e78" if (self._ack_anim_step % 2 == 0) else "#2563eb"
        self.btn_save.setText(f"{spin} Küldés → Trader ACK ({elapsed_ms} ms)...")
        self.btn_save.setStyleSheet(
            f"QPushButton {{ background-color: {bg}; color: #ffffff; border: 2px solid #63b3ed; border-radius: 4px; padding: 7px 12px; font-weight: bold; }}"
        )

    def _open_guide_popup(self):
        if self.guide_dialog is None:
            dlg = QDialog(self)
            dlg.setWindowTitle("📖 BTCUSD RL + SL Copilot — Használati Útmutató")
            dlg.resize(700, 650)
            dlg.setStyleSheet(DARK_QSS)
            v = QVBoxLayout(dlg)
            tb = QTextBrowser()
            tb.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
            tb.setStyleSheet(
                "QTextBrowser { background-color: #14161a; border: 1px solid #3daee9; border-radius: 4px; padding: 10px; color: #eff0f1; font-size: 13px; }"
                "QScrollBar:vertical { background: #1e2229; width: 16px; margin: 0px; border: 1px solid #4d535e; }"
                "QScrollBar::handle:vertical { background: #3daee9; min-height: 36px; border-radius: 6px; border: 1px solid #a9dcff; }"
                "QScrollBar::handle:vertical:hover { background: #64c2f4; }"
                "QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: #1e2229; }"
                "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }"
            )
            try:
                with open(
                    "/data/LGBM_copilot/docs/COPILOT_PANEL_GUIDE.md",
                    "r",
                    encoding="utf-8",
                ) as f:
                    tb.setMarkdown(f.read())
            except Exception:
                tb.setPlainText(
                    "Útmutató: /data/LGBM_copilot/docs/COPILOT_PANEL_GUIDE.md"
                )
            v.addWidget(tb)
            btn_close = QPushButton("Bezárás")
            btn_close.clicked.connect(dlg.close)
            v.addWidget(btn_close)
            self.guide_dialog = dlg
        self.guide_dialog.show()
        self.guide_dialog.raise_()
        self.guide_dialog.activateWindow()

    def _open_diag_popup(self):
        if self.diag_dialog is None:
            dlg = QDialog(self)
            dlg.setWindowTitle("🩺 Copilot Teljes Rendszer Diagnosztika (Élő)")
            dlg.resize(780, 720)
            dlg.setStyleSheet(DARK_QSS)
            v = QVBoxLayout(dlg)
            tb = QTextBrowser()
            tb.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
            tb.setStyleSheet(
                "QTextBrowser { background-color: #111317; border: 1px solid #1abc9c; border-radius: 4px; "
                "padding: 10px; color: #e2e8f0; font-family: 'Consolas', 'Monospace', monospace; font-size: 12px; }"
                "QScrollBar:vertical { background: #1e2229; width: 16px; margin: 0px; border: 1px solid #4d535e; }"
                "QScrollBar::handle:vertical { background: #1abc9c; min-height: 36px; border-radius: 6px; border: 1px solid #a3e4d7; }"
                "QScrollBar::handle:vertical:hover { background: #48c9b0; }"
                "QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: #1e2229; }"
                "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }"
            )
            v.addWidget(tb)
            hb = QHBoxLayout()
            btn_ref = QPushButton("🔄 Azonnali Frissítés")
            btn_ref.clicked.connect(self._refresh_diag_popup)
            btn_close = QPushButton("Bezárás")
            btn_close.clicked.connect(dlg.close)
            hb.addWidget(btn_ref)
            hb.addWidget(btn_close)
            v.addLayout(hb)
            dlg.finished.connect(lambda _: self.diag_timer.stop())
            self.diag_dialog = dlg
            self.diag_browser = tb
        self._refresh_diag_popup()
        self.diag_timer.start(1000)
        self.diag_dialog.show()
        self.diag_dialog.raise_()
        self.diag_dialog.activateWindow()

    def _refresh_diag_popup(self):
        if self.diag_browser is None or (self.diag_dialog is not None and not self.diag_dialog.isVisible() and self.sender() is self.diag_timer):
            return
        now_s = time.strftime("%Y-%m-%d %H:%M:%S")
        # 1. Folyamatok & TCP
        def _pgrep(pat: str) -> str:
            try:
                out = subprocess.check_output(["pgrep", "-f", pat], text=True).strip()
                pids = [p for p in out.split() if p.isdigit()]
                return f"🟢 FUT (PID {', '.join(pids)})" if pids else "🔴 NEM FUT"
            except Exception:
                return "🔴 NEM FUT"

        trader_st = _pgrep("smc_live_trader.py")
        bridge_st = _pgrep("scalper_v6_online_bridge.py")
        try:
            ss_out = subprocess.check_output("ss -tn | grep ESTAB | grep ':5556'", shell=True, text=True)
            ea_st = "🟢 CSATLAKOZVA (TCP 5556)" if ":5556" in ss_out else "🟡 NINCS EA KAPCSOLAT"
        except Exception:
            ea_st = "🟡 NINCS EA KAPCSOLAT"

        # 2. Instrumentum, Modell, Konfig, ACK
        sym, model_name = self._detect_active_instrument()
        model_path = f"/data/LGBM_copilot/models/{model_name}"
        model_ok = "🟢 LÉTEZIK" if os.path.exists(model_path) else "🔴 HIÁNYZIK"
        cfg = load_copilot_config()
        ack = read_config_ack()
        ack_seq = ack.get("ack_seq", 0)
        ack_age = f"{time.time() - float(ack.get('ack_ts', 0)):.1f}s" if ack.get("ack_ts") else "nincs"
        sync_st = "🟢 SZINKRONBAN" if ack_seq == cfg.config_seq else f"🟡 ELTÉRÉS (cfg={cfg.config_seq}, ack={ack_seq})"

        # 3. Log elemzés (/data/tmp/smc_live_trader.log)
        last_rl = "nincs adat"
        last_sl = "nincs adat"
        last_grid = "nincs adat"
        last_pos = ""
        tail_lines = []
        log_path = "/data/tmp/smc_live_trader.log"
        if os.path.exists(log_path):
            try:
                with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
                    lines = f.readlines()[-120:]
                tail_lines = [l.rstrip() for l in lines[-22:]]
                for ln in reversed(lines):
                    if last_rl == "nincs adat" and "[ONLINE RL]" in ln:
                        last_rl = ln.strip()
                    elif last_sl == "nincs adat" and "[SL TANULÁS]" in ln:
                        last_sl = ln.strip()
                    elif last_grid == "nincs adat" and "[GRID ANALYTICS]" in ln:
                        last_grid = ln.strip()
                    elif not last_pos and "📌 Pozíciók:" in ln:
                        last_pos = ln.strip()
            except Exception as e:
                tail_lines = [f"Log olvasási hiba: {e}"]

        txt = [
            f"══════════════════════════════════════════════════════════════════════════",
            f"🩺 COPILOT TELJES RENDSZER DIAGNOSZTIKA  |  Frissítve: {now_s}",
            f"══════════════════════════════════════════════════════════════════════════",
            f"",
            f"[1] FOLYAMATOK & KAPCSOLATOK",
            f"  • Copilot Trader (smc_live_trader.py) : {trader_st}",
            f"  • Online Bridge (5556 → ZMQ 5557)     : {bridge_st}",
            f"  • MT5 EA Socket (TCP 5556)            : {ea_st}",
            f"",
            f"[2] INSTRUMENTUM, AI MODELL & ONLINE TANULÁS",
            f"  • Aktív Instrumentum : {sym}",
            f"  • Aktív NN Modell    : {model_name} ({model_ok})",
            f"  • Online RL          : {last_rl}",
            f"  • Utolsó SL Tanulás  : {last_sl}",
            f"",
            f"[3] KONFIGURÁCIÓ & ODA-VISSZA ACK SZINKRON",
            f"  • Fő kapcsoló        : {'▶️ AKTÍV' if cfg.trading_enabled else '⏸️ STOP'} | Profil: {cfg.nn_profile.upper()} | Idősáv: {'Killzone' if cfg.killzone_only else '24h'}",
            f"  • Tanulás & Mód      : SL={'BE' if cfg.sl_enabled else 'KI'} | RL={'BE' if cfg.rl_enabled else 'KI'} | BTC_LGB_MCTS={'BE' if getattr(cfg, 'btc_fa_lgbm_mcts_enabled', True) else 'KI'} (Önálló={'BE' if getattr(cfg, 'btc_wingman_autonomous', True) else 'KI'}) | Meta={getattr(cfg, 'meta_engine', 'meta_nn_hmm').upper()} | Belépés: {cfg.entry_mode} | Sebesség: {cfg.speed_mult:.2f}x",
            f"  • Kockázat & TP/SL   : TP=${cfg.tp_per_001:.2f} | SL=${cfg.sl_per_001:.2f} | KosárTP=${cfg.basket_tp:.2f} | Páros=${cfg.pair_prune_min:.2f} | Reset=${cfg.arena_reset_loss:.2f}",
            f"  • Pozíció & Gyűrűk   : MaxPos={'∞' if int(cfg.max_pos or 0) <= 0 else cfg.max_pos} | MaxPend={'∞' if int(getattr(cfg, 'max_pend', 0) or 0) <= 0 else cfg.max_pend} | Lot={cfg.lot_min:.2f}-{cfg.lot_max:.2f} | Gyűrűk={'AUTO' if int(cfg.pend_rings or 0) <= 0 else cfg.pend_rings} | Táv={'AUTO' if float(cfg.pend_dist_min or 0.0) <= 0.0 else f'{cfg.pend_dist_min:.1f}$'} | Lépés={'AUTO' if float(cfg.pend_ring_step or 0.0) <= 0.0 else f'{cfg.pend_ring_step:.1f}$'} | Vol={cfg.pend_vol_mult:.2f}",
            f"  • ACK Állapot        : {sync_st} | Utolsó ACK kora: {ack_age} | WakeSeq: {cfg.wake_seq}",
            f"",
            f"[4] ÉLŐ MT5 POZÍCIÓK & GRID ANALITIKA",
            f"  • {last_grid}",
        ]
        if last_pos:
            txt.append(f"  • {last_pos}")
        txt.extend([
            f"",
            f"[5] UTOLSÓ TRADER NAPLÓBEJEGYZÉSEK (/data/tmp/smc_live_trader.log)",
            f"──────────────────────────────────────────────────────────────────────────",
        ])
        txt.extend(tail_lines)
        sb = self.diag_browser.verticalScrollBar()
        prev_pos = sb.value()
        self.diag_browser.setPlainText("\n".join(txt))
        sb.setValue(prev_pos)

    def _refresh_status(self):
        cur_mt = get_config_mtime()
        if cur_mt > getattr(self, "_cfg_mtime", 0.0):
            self._cfg_mtime = cur_mt
            self.cfg = load_copilot_config()
            self._sync_from_cfg()
        self._update_instrument_banner()
        if not self._is_trader_running():
            if getattr(self, "v9_mode", "off") == "demo" and self._get_v9_pid():
                self.lbl_status.setText(
                    "🧪 [v9 DEMO AKTÍV] 5m Gerilla fut — régi smc_live_trader szünetel"
                )
                return
            st = "AKTÍV" if self.cfg.trading_enabled else "STOP"
            self.lbl_status.setText(
                f"⚠️ [{st}] Trader motor (smc_live_trader.py) NEM FUT!"
            )
            return
        try:
            with open(
                "/data/tmp/smc_live_trader.log", "r", encoding="utf-8", errors="ignore"
            ) as f:
                lines = f.readlines()[-5:]
            for ln in reversed(lines):
                if (
                    "GRID ANALYTICS" in ln
                    or "SL TANULÁS" in ln
                    or "COPILOT CONFIG" in ln
                ):
                    self.lbl_status.setText(ln.strip()[-115:])
                    break
        except Exception:
            pass


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet(DARK_QSS)
    win = CopilotControlPanel()
    win.show()
    sys.exit(app.exec())
