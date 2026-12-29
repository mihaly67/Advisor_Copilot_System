#!/usr/bin/env python3
"""
HMM Viz Panel — Scalper Copilot HMM Rich Vizualizációs Ablak

KÜLÖN ABLAK a HMM vizualizációknak. A fő HUD (dual_hud_v6.py) nem változik —
ez a panel önállóan fut, ugyanarra a ZMQ 5557-es portra hallgat (HUD topic).

ARCHITEKTÚRA (több monitor):
  Monitor 1: dual_hud_v6.py (candlestick + predikciók)
  Monitor 2/3: hmm_viz_panel.py (HMM rich vizualizációk)

LAYOUT: QTabWidget — 5 tab, mindegyik egy vizualizációs kategória:
  Tab 1 "Posterior ⊕"   — γ_t kördiagram + dq/dt vektor nyíl
  Tab 2 "Timeline"      — folyamat timeline színgradiens
  Tab 3 "Ent/KL/S"      — entrópia/KL/surprise görbe + anomaly kaszkád
  Tab 4 "Sankey/Gauss"  — Sankey átmenet + Gauss 3D felület
  Tab 5 "Paraméterek"   — HMM real-time paraméter grafikonok + küszöbértékek

FOKOZATOS FEJLESZTÉS: ez a 2. lépés csak a struktúra + ZMQ connect.
A vizualizációs widget-ek lépésenként jönnek (pyqtgraph + Plotly).

INDÍTÁS: python3 hmm_viz_panel.py
"""
import sys, os, json, time, signal
os.environ.setdefault('PYQTGRAPH_QT_LIB', 'PyQt6')   # pyqtgraph → PyQt6 binding
import zmq
import numpy as np
import pandas as pd
from datetime import datetime
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                              QHBoxLayout, QLabel, QTabWidget, QTextEdit,
                              QSplitter, QScrollArea)
from PyQt6.QtCore import QThread, pyqtSignal, Qt, QTimer

# HMM vizualizációs widget-ek (PosteriorCircleWidget, stb.)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hmm_viz_widgets import (PosteriorCircleWidget, EntropyKLWidget, TimelineWidget,
                              SankeyWidget, HMMParametersWidget)

if os.environ.get("HUD_NO_GPU", "0") == "1":
    os.environ["QTWEBENGINE_DISABLE_GPU"] = "1"
    sys.argv.append("--disable-gpu")
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseSoftwareOpenGL)
else:
    os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = "--enable-gpu --ignore-gpu-blocklist --enable-native-gpu-memory-buffers"
    # Qt Desktop OpenGL backend (NVIDIA P4000/P2000) + pyqtgraph OpenGL gyorsítás
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    os.environ["QT_OPENGL"] = "desktop"
    import pyqtgraph as pg
    pg.setConfigOption('useOpenGL', True)
    pg.setConfigOption('enableExperimental', True)
sys.argv.append("--no-sandbox")


class ZMQReceiverThread(QThread):
    """ZMQ SUB thread — port 5557, HUD topic (ugyanaz mint a HUD-ban)."""
    data_received = pyqtSignal(dict)

    def __init__(self, port=5557, host='127.0.0.1'):
        super().__init__()
        self.port = port
        self.host = host
        self.running = True

    def run(self):
        context = zmq.Context()
        context.setsockopt(zmq.RECONNECT_IVL, 1000)
        context.setsockopt(zmq.RECONNECT_IVL_MAX, 5000)
        socket = context.socket(zmq.SUB)
        socket.setsockopt(zmq.RECONNECT_IVL, 1000)
        socket.setsockopt(zmq.RECONNECT_IVL_MAX, 5000)
        socket.setsockopt(zmq.LINGER, 0)
        socket.connect(f"tcp://{self.host}:{self.port}")
        socket.setsockopt_string(zmq.SUBSCRIBE, "HUD")
        socket.setsockopt(zmq.RCVTIMEO, 1000)
        last_msg_ts = time.time()
        print(f"[HMM Viz ZMQ] SUB csatlakozva → tcp://{self.host}:{self.port}", flush=True)
        self.msleep(500)
        while self.running:
            latest = None
            while True:
                try:
                    msg = socket.recv_string(flags=zmq.NOBLOCK)
                    if msg.startswith("HUD "):
                        latest = json.loads(msg[4:])
                        last_msg_ts = time.time()
                except zmq.Again:
                    break
                except Exception as e:
                    print(f"[HMM Viz ZMQ] Vételi Hiba: {e}", flush=True)
                    break
            if latest is not None:
                self.data_received.emit(latest)
            else:
                idle = time.time() - last_msg_ts
                if idle > 10.0 and int(idle) % 10 == 0:
                    print(f"[HMM Viz ZMQ] ⚠️ {idle:.0f}s óta nincs adat — várakozás", flush=True)
            # Poll interval: 30ms (33Hz) — a belső while True már coalescing-olja
            # az összes üzenetet egy emit-be. A bridge tick-ek ~1-2s-onként jönnek,
            # de így a UI thread nem pörög feleslegesen 100Hz-cel (msleep(10) volt).
            self.msleep(30)

    def stop(self):
        self.running = False
        self.wait()


class HMMVizPanel(QMainWindow):
    """HMM Rich Vizualizációs Panel — külön ablak, 4 tab-bal.

    Fejlesztés fokozatos: ez a 2. lépés csak a struktúra + ZMQ.
    A vizualizációs widget-ek (pyqtgraph, Plotly) lépésenként jönnek.
    """

    def __init__(self):
        super().__init__()
        # Instrument az ablak címben — konzisztencia a chart-tal (tv_chart_standalone.py).
        # A HMM panel instrument-agnosztikus (csak ZMQ 5557-t hallgat), de az instrument
        # a címben egyértelművé teszi, melyik instrument adatait mutatja.
        self._instrument = os.environ.get('INSTRUMENT', 'XAUUSD').upper()
        self.setWindowTitle(f"Jules Scalper — HMM Rich Viz Panel [{self._instrument}]")
        # Dinamikus ablak-méret: automatikusan illeszkedik a képernyőbe (2026-11-02 fix)
        # Korábban resize(900, 1000) volt → 100px túllógott a 900px magú képernyőn.
        # availableGeometry() KDE alatt nem vonja le a Plasma panelt → fix margin.
        screen = QApplication.primaryScreen()
        if screen:
            sg = screen.availableGeometry()
            # Plasma panel a képernyő alján (~40px overlay) + címsor (~29px) + margin
            # Elérhető magasság = képernyő_magasság - címsor(29) - Plasma(40) - margin(10)
            avail_h = sg.height() - 80   # címsor + Plasma panel + margin
            avail_w = sg.width() - 40
            w = min(920, avail_w)
            h = min(avail_h, 820)        # max 820px (900px képernyő → 820px ablak)
            self.resize(w, h)
            # Középre igazítás, y=10 a címsornak (az ablak y=10+29=39-től indul a tartalom)
            x = sg.x() + max(0, (sg.width() - w) // 2)
            y = sg.y() + 10
            self.move(x, y)
        else:
            self.resize(900, 780)
        self.setMinimumSize(600, 400)  # ne lehessen túlkicsire húzni
        self.setStyleSheet("background-color: #0d0d0d; color: #ffffff;")
        self._last_data = None
        self._tick_count = 0
        self._last_hmm = None       # hold-mode cache: utolsó valódi HMM értékek
        # Coalescing: ha több ZMQ üzenet jön gyorsan, csak az utolsót dolgozzuk fel.
        # _pending_data = legutóbbi nyers adat (felülírja a korábbiakat).
        # _coalesce_timer = 50ms debounce QTimer — _process_data() hívás.
        self._pending_data = None
        self._coalesce_timer = QTimer()
        self._coalesce_timer.setSingleShot(True)
        self._coalesce_timer.timeout.connect(self._process_data)
        # Dirty flag: ha a hmm_score + hmm_state nem változott, skip a widget frissítés.
        self._last_signature = None
        self._last_hmm_seq = None
        self._last_hmm_sig = None

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        # === INFO BAR (állapot + dq/dt folyamat irány) ===
        info = QHBoxLayout()
        self.title_label = QLabel(f"⏳ HMM Viz Panel [{self._instrument}] — várakozás ZMQ adatra (port 5557)...")
        self.title_label.setStyleSheet(
            "color: #00d2ff; font-size: 16px; font-weight: bold; padding: 4px 12px;")
        info.addWidget(self.title_label, stretch=3)

        self.state_label = QLabel("State: ---")
        self.state_label.setStyleSheet(
            "color: #00ff88; font-size: 14px; font-weight: bold; padding: 6px 10px; "
            "background-color: #1a1a1a; border: 1px solid #00ff88; border-radius: 4px;")
        info.addWidget(self.state_label, stretch=1)

        self.dq_label = QLabel("dq: --- | ⬆ ⬇ ·")
        self.dq_label.setTextFormat(Qt.TextFormat.RichText)
        self.dq_label.setStyleSheet(
            "color: #66ccff; font-size: 13px; font-weight: bold; padding: 6px 10px; "
            "background-color: #111122; border: 1px solid #3366aa; border-radius: 4px;")
        info.addWidget(self.dq_label, stretch=2)

        layout.addLayout(info)

        # === HMM RICH INFO (4-soros részletes, a HUD hmm_rich_label mintájára) ===
        # Állapot + alt state (csapda), E[r1/r5] forecast, dur/rare, H/KL/S entrópia, dq/dt
        self.hmm_rich_label = QLabel(
            "HMM Rich: --- | alt:--- 0%<br>"
            "E[r1]:+0.000 E[r5]:+0.000 | dur:0.0 | rare:N<br>"
            "H:0.00 KL:0.00 S:0.00 | vol:0.00&sigma;<br>"
            "dq:0.000 <span style='color:#555'>&#9193;build</span> "
            "<span style='color:#555'>&#9196;diss</span> <span style='color:#555'>&middot;</span>")
        self.hmm_rich_label.setTextFormat(Qt.TextFormat.RichText)
        self.hmm_rich_label.setStyleSheet(
            "color: #66ccff; font-size: 12px; font-weight: bold; padding: 8px 12px; "
            "background-color: #111122; border: 1px solid #3366aa; border-radius: 4px;")
        layout.addWidget(self.hmm_rich_label)

        self._build_tabs(layout)
        self._init_history()
        self._start_zmq()

    def _init_history(self):
        """Előzmények automatikus betöltése a history_init.csv-ből a grafikonok azonnali indításához."""
        try:
            from scalper_v6_online_bridge import load_history_init, DollarBarAggregator
            import scalper_copilot_v6 as v6
            from hmm_anomaly_detector import HMMAnomalyDetector

            history = load_history_init()
            if not history or len(history) < 50:
                return
            # Valós M1 gyertyák használata a torzító mikro dollár bárok helyett
            bars_df = pd.DataFrame(history)
            if 'time' in bars_df.columns:
                bars_df['time'] = pd.to_datetime(bars_df['time'])
                bars_df = bars_df.set_index('time')
                bars_df = bars_df[~bars_df.index.duplicated(keep='last')]
            if bars_df is None or len(bars_df) < 30:
                return
            # A legutolsó 200 M1 barra szűkítünk az azonnali villámgyors induláshoz
            bars_df = bars_df.iloc[-200:]
            inst = os.environ.get("INSTRUMENT")
            if not inst:
                try:
                    from instrument_config import INSTRUMENT as CFG_INST
                    inst = CFG_INST
                except Exception:
                    inst = "US500"
            det = HMMAnomalyDetector(instrument=inst)
            import hmm_viz_widgets as _hw
            _hw.configure_states(det.state_order, det.state_names)
            for w_name in ('posterior_widget', 'timeline_widget', 'sankey_widget'):
                if hasattr(self, w_name) and hasattr(getattr(self, w_name), 'sync_state_config'):
                    getattr(self, w_name).sync_state_config()
            if getattr(det, 'is_v21', False):
                hmm_feats = bars_df
                window = getattr(det, 'window', 30)
            else:
                from models.rabiner_causal_hmm import compute_hmm_features
                hmm_feats = compute_hmm_features(bars_df)
                if hmm_feats is None or len(hmm_feats) < 30:
                    return
                window = getattr(det, 'window', 30)
            start_idx = max(window, len(hmm_feats) - 100)
            print(f"[HMM Viz] Előzmények számítása és betöltése ({len(hmm_feats) - start_idx} bar)...", flush=True)
            for i in range(start_idx, len(hmm_feats) + 1):
                sub = hmm_feats.iloc[:i]
                r = det.detect(sub)
                if not r or r.get('hmm_state', -1) == -1:
                    continue
                # Tab 3 Görbék
                if hasattr(self, 'entropy_widget'):
                    h_ll = float(r.get('log_likelihood', -160.0))
                    ll_q = max(0.05, min(1.0, (h_ll - (-650.0)) / ((-100.0) - (-650.0))))
                    tr_p = float(r.get('transition_prob', 0.90))
                    osc_s = max(0.05, 1.0 - float(r.get('score_osc', 0.0)))
                    self.entropy_widget.set_data(
                        H=r.get('entropy_norm', 0.0),
                        KL=r.get('kl_stationary', 0.0),
                        S=r.get('bayesian_surprise', 0.0),
                        score_ll=r.get('score_ll', 0.0),
                        score_trans=r.get('score_trans', 0.0),
                        score_osc=r.get('score_osc', 0.0),
                        anomaly_score=r.get('anomaly_score', 0.0),
                        anomaly_level=r.get('anomaly_level', 'normal'),
                        kl_warning=r.get('kl_warning', None),
                        kl_critical=r.get('kl_critical', None),
                        s_warning=r.get('s_warning', None),
                        s_critical=r.get('s_critical', None),
                        h_warning=r.get('h_warning', None),
                        ll_quality=ll_q,
                        trans_prob=tr_p,
                        osc_smooth=osc_s
                    )
                # Tab 2 Timeline
                if hasattr(self, 'timeline_widget'):
                    self.timeline_widget.set_data(
                        curr_state=r.get('hmm_state', -1),
                        state_conf=r.get('state_confidence', 0.0),
                        dq_speed=r.get('dq_speed', 0.0),
                        is_building=r.get('is_building', False),
                        is_dissolving=r.get('is_dissolving', False),
                        is_interrupted=r.get('is_interrupted', False)
                    )
                # Tab 5 Paraméterek
                if hasattr(self, 'params_widget'):
                    self.params_widget.set_data(
                        anomaly_score=r.get('anomaly_score', 0.0),
                        score_ll=r.get('score_ll', 0.0),
                        score_trans=r.get('score_trans', 0.0),
                        score_osc=r.get('score_osc', 0.0),
                        ret1=r.get('expected_return_1', 0.0),
                        ret5=r.get('expected_return_5', 0.0),
                        trans_prob=r.get('transition_prob', 0.0),
                        trend_str=r.get('trend_strength', 0.0),
                        trend_dir=r.get('trend_direction', 0),
                        dur=r.get('expected_duration', 0.0),
                        vol=r.get('state_volatility', 0.0),
                        alt_prob=r.get('alt_state_prob', 0.0),
                        alt_name=r.get('alt_state_name', '---'),
                        rare=r.get('rare_transition', False),
                        anomaly_type=r.get('anomaly_type', 'none'),
                        hmm_ll=r.get('log_likelihood', 0.0),
                        warn=r.get('anomaly_warning', None),
                        crit=r.get('anomaly_critical', None),
                        w_ll=r.get('w_ll', None),
                        w_trans=r.get('w_trans', None),
                        w_osc=r.get('w_osc', None),
                        p_change=r.get('p_change', None),
                        kl_w=r.get('kl_warning', None),
                        kl_c=r.get('kl_critical', None),
                        s_w=r.get('s_warning', None),
                        s_c=r.get('s_critical', None),
                        h_w=r.get('h_warning', None),
                        state_name=r.get('hmm_state_name', None),
                        state_conf=r.get('state_confidence', None)
                    )
            # Cold Start Fix: Kezdeti állapot azonnali átadása a Tab 1 és Tab 4 widgeteknek
            if 'r' in locals() and r:
                if hasattr(self, 'posterior_widget'):
                    self.posterior_widget.set_data(
                        gamma=r.get('posterior_gamma', []),
                        dq_speed=r.get('dq_speed', 0.0),
                        dq_direction=r.get('dq_direction', []),
                        curr_state=r.get('hmm_state', -1),
                        curr_state_name=r.get('hmm_state_name', '---'),
                        state_confidence=r.get('state_confidence', 0.0),
                        is_interrupted=r.get('is_interrupted', False),
                        is_building=r.get('is_building', False),
                        is_dissolving=r.get('is_dissolving', False)
                    )
                if hasattr(self, 'sankey_widget'):
                    self.sankey_widget.set_data(
                        transmat=r.get('transmat', []),
                        stationary=r.get('stationary_dist', []),
                        posterior=r.get('posterior_gamma', []),
                        curr_state=r.get('hmm_state', -1),
                        curr_state_name=r.get('hmm_state_name', '---')
                    )
                # Hold-mode cache inicializálása
                self._last_hmm = {f'hmm_{k}': v for k, v in r.items()}
                self._last_hmm['hmm_state'] = r.get('hmm_state', -1)
                self._last_hmm['hmm_state_name'] = r.get('hmm_state_name', '---')
                self._last_hmm['hmm_score'] = r.get('anomaly_score', 0.0)
                self._last_hmm['hmm_level'] = r.get('anomaly_level', 'normal')
                self._last_hmm['hmm_confidence'] = r.get('state_confidence', 0.0)
                self._last_hmm['hmm_dq_speed'] = r.get('dq_speed', 0.0)
                self._last_hmm['hmm_is_building'] = r.get('is_building', False)
                self._last_hmm['hmm_is_dissolving'] = r.get('is_dissolving', False)
                self._last_hmm['hmm_is_interrupted'] = r.get('is_interrupted', False)

                # Info sávok kezdeti frissítése
                st_name = r.get('hmm_state_name', '---')
                lvl = r.get('anomaly_level', 'normal')
                lvl_em = {'normal': '🟢', 'warning': '🟡', 'critical': '🔴'}.get(lvl, '⚪')
                st_col = {'normal': '#00ff88', 'warning': '#ffcc00', 'critical': '#ff4444'}.get(lvl, '#888888')
                self.state_label.setText(f"{lvl_em} {st_name}")
                self.state_label.setStyleSheet(
                    f"color: {st_col}; font-size: 14px; font-weight: bold; padding: 6px 10px; "
                    f"background-color: #1a1a1a; border: 1px solid {st_col}; border-radius: 4px;")
            if hasattr(self, 'params_widget'):
                self.params_widget._refresh()
            if hasattr(self, 'entropy_widget'):
                self.entropy_widget._refresh()
            if hasattr(self, 'timeline_widget'):
                self.timeline_widget._refresh()
            print(f"[HMM Viz] ✅ Előzmények sikeresen inicializálva a panel grafikonjaiban!", flush=True)
        except Exception as e:
            print(f"[HMM Viz] ⚠️ Figyelmeztetés: előzmény betöltése sikertelen ({e})", flush=True)

    def _build_tabs(self, layout):
        """4 tab létrehozása — mindegyik placeholder-el (későbbi lépésekben töltjük)."""
        self.tabs = QTabWidget()
        self.tabs.setStyleSheet("""
            QTabWidget::pane { border: 1px solid #333; background-color: #0d0d0d; }
            QTabBar::tab { background-color: #1a1a1a; color: #aaa; padding: 8px 16px;
                            border: 1px solid #333; border-bottom: none; }
            QTabBar::tab:selected { background-color: #2a2a4a; color: #00d2ff; font-weight: bold; }
        """)
        # === TAB 1: Posterior ⊕ — ALFÜLEKKEL (kördiagram + útmutató) ===
        self.tab_posterior = QWidget()
        _t1 = QVBoxLayout(self.tab_posterior)
        _t1.setContentsMargins(0, 0, 0, 0)
        # Alfülek: kördiagram + útmutató
        self.posterior_subtabs = QTabWidget()
        self.posterior_subtabs.setStyleSheet(
            "QTabWidget::pane { border: none; background-color: #0d0d0d; }"
            "QTabBar::tab { background-color: #1a1a1a; color: #aaa; padding: 6px 14px;"
            "               border: 1px solid #333; border-bottom: none; }"
            "QTabBar::tab:selected { background-color: #2a2a4a; color: #00d2ff; font-weight: bold; }")
        # Alfül 1: Kördiagram (PosteriorCircleWidget)
        _circle_tab = QWidget()
        _ct = QVBoxLayout(_circle_tab)
        self.posterior_widget = PosteriorCircleWidget()
        _ct.addWidget(self.posterior_widget)
        self.posterior_subtabs.addTab(_circle_tab, "⊕ Kördiagram")
        # Alfül 2: Útmutató (görgethető QTextEdit — részletes guide)
        _guide_tab = QWidget()
        _gt = QVBoxLayout(_guide_tab)
        _guide_text = QTextEdit()
        _guide_text.setReadOnly(True)
        _guide_text.setHtml(self._guide_html())
        _guide_text.setStyleSheet(
            "QTextEdit { background-color: #1a1a1a; color: #dddddd; font-size: 13px;"
            "            border: none; }")
        _gt.addWidget(_guide_text)
        self.posterior_subtabs.addTab(_guide_tab, "📖 Útmutató")
        _t1.addWidget(self.posterior_subtabs)
        self.tabs.addTab(self.tab_posterior, "Posterior ⊕")
        # === TAB 2: Timeline — ALFÜLEKKEL (timeline + útmutató) ===
        self.tab_timeline = QWidget()
        _t2 = QVBoxLayout(self.tab_timeline)
        _t2.setContentsMargins(0, 0, 0, 0)
        # Alfülek: timeline + útmutató
        self.timeline_subtabs = QTabWidget()
        self.timeline_subtabs.setStyleSheet(
            "QTabWidget::pane { border: none; background-color: #0d0d0d; }"
            "QTabBar::tab { background-color: #1a1a1a; color: #aaa; padding: 6px 14px;"
            "               border: 1px solid #333; border-bottom: none; }"
            "QTabBar::tab:selected { background-color: #2a2a4a; color: #00d2ff; font-weight: bold; }")
        # Alfül 1: Timeline (TimelineWidget)
        _tl_tab = QWidget()
        _tl_lay = QVBoxLayout(_tl_tab)
        self.timeline_widget = TimelineWidget()
        _tl_lay.addWidget(self.timeline_widget)
        self.timeline_subtabs.addTab(_tl_tab, "🌊 Timeline")
        # Alfül 2: Útmutató (görgethető QTextEdit — részletes guide a Tab 2-höz)
        _tl_guide_tab = QWidget()
        _tlg = QVBoxLayout(_tl_guide_tab)
        _tl_guide_text = QTextEdit()
        _tl_guide_text.setReadOnly(True)
        _tl_guide_text.setHtml(self._timeline_guide_html())
        _tl_guide_text.setStyleSheet(
            "QTextEdit { background-color: #1a1a1a; color: #dddddd; font-size: 13px;"
            "            border: none; }")
        _tlg.addWidget(_tl_guide_text)
        self.timeline_subtabs.addTab(_tl_guide_tab, "📖 Útmutató")
        self.timeline_subtabs.currentChanged.connect(self._on_timeline_subtab_changed)
        _t2.addWidget(self.timeline_subtabs)
        self.tabs.addTab(self.tab_timeline, "Timeline")
        # === TAB 3: Ent/KL/S — ALFÜLEKKEL (görbék + útmutató) ===
        self.tab_entropy = QWidget()
        _t3 = QVBoxLayout(self.tab_entropy)
        _t3.setContentsMargins(0, 0, 0, 0)
        # Alfülek: görbék + útmutató
        self.entropy_subtabs = QTabWidget()
        self.entropy_subtabs.setStyleSheet(
            "QTabWidget::pane { border: none; background-color: #0d0d0d; }"
            "QTabBar::tab { background-color: #1a1a1a; color: #aaa; padding: 6px 14px;"
            "               border: 1px solid #333; border-bottom: none; }"
            "QTabBar::tab:selected { background-color: #2a2a4a; color: #00d2ff; font-weight: bold; }")
        # Alfül 1: Görbék (EntropyKLWidget)
        _curves_tab = QWidget()
        _cu = QVBoxLayout(_curves_tab)
        self.entropy_widget = EntropyKLWidget()
        _cu.addWidget(self.entropy_widget)
        self.entropy_subtabs.addTab(_curves_tab, "📈 Görbék")
        # Alfül 2: Útmutató (görgethető QTextEdit — részletes guide a Tab 3-hoz)
        _ent_guide_tab = QWidget()
        _eg = QVBoxLayout(_ent_guide_tab)
        _ent_guide_text = QTextEdit()
        _ent_guide_text.setReadOnly(True)
        _ent_guide_text.setHtml(self._entropy_guide_html())
        _ent_guide_text.setStyleSheet(
            "QTextEdit { background-color: #1a1a1a; color: #dddddd; font-size: 13px;"
            "            border: none; }")
        _eg.addWidget(_ent_guide_text)
        self.entropy_subtabs.addTab(_ent_guide_tab, "📖 Útmutató")
        self.entropy_subtabs.currentChanged.connect(self._on_entropy_subtab_changed)
        _t3.addWidget(self.entropy_subtabs)
        self.tabs.addTab(self.tab_entropy, "Ent/KL/S")
        # === TAB 4: Sankey/Gauss — ALFÜLEKKEL (sankey + útmutató) ===
        self.tab_sankey = QWidget()
        _t4 = QVBoxLayout(self.tab_sankey)
        _t4.setContentsMargins(0, 0, 0, 0)
        # Alfülek: sankey + útmutató
        self.sankey_subtabs = QTabWidget()
        self.sankey_subtabs.setStyleSheet(
            "QTabWidget::pane { border: none; background-color: #0d0d0d; }"
            "QTabBar::tab { background-color: #1a1a1a; color: #aaa; padding: 6px 14px;"
            "               border: 1px solid #333; border-bottom: none; }"
            "QTabBar::tab:selected { background-color: #2a2a4a; color: #00d2ff; font-weight: bold; }")
        # Alfül 1: Sankey (SankeyWidget)
        _sk_tab = QWidget()
        _sk_lay = QVBoxLayout(_sk_tab)
        self.sankey_widget = SankeyWidget()
        _sk_lay.addWidget(self.sankey_widget)
        self.sankey_subtabs.addTab(_sk_tab, "🔀 Sankey")
        # Alfül 2: Útmutató (görgethető QTextEdit — részletes guide a Tab 4-höz)
        _sk_guide_tab = QWidget()
        _skg = QVBoxLayout(_sk_guide_tab)
        _sk_guide_text = QTextEdit()
        _sk_guide_text.setReadOnly(True)
        _sk_guide_text.setHtml(self._sankey_guide_html())
        _sk_guide_text.setStyleSheet(
            "QTextEdit { background-color: #1a1a1a; color: #dddddd; font-size: 13px;"
            "            border: none; }")
        _skg.addWidget(_sk_guide_text)
        self.sankey_subtabs.addTab(_sk_guide_tab, "📖 Útmutató")
        _t4.addWidget(self.sankey_subtabs)
        self.tabs.addTab(self.tab_sankey, "Sankey/Gauss")
        # === TAB 5: Paraméterek — HMM real-time paraméter grafikonok ===
        self.tab_params = QWidget()
        _t5 = QVBoxLayout(self.tab_params)
        _t5.setContentsMargins(0, 0, 0, 0)
        # Tab 5 alfülek (📈 Paraméterek + 📖 Útmutató) — mint a többi tab-nál
        self.params_subtabs = QTabWidget()
        self.params_subtabs.setStyleSheet(
            "QTabWidget::pane { border: none; background-color: #0d0d0d; }"
            "QTabBar::tab { background: #1a1a2a; color: #888; padding: 6px 14px; "
            "border: 1px solid #333; border-bottom: none; border-radius: 4px 4px 0 0; }"
            "QTabBar::tab:selected { background: #0d3344; color: #00d2ff; }")
        _params_tab = QWidget()
        _pt = QVBoxLayout(_params_tab)
        _pt.setContentsMargins(0, 0, 0, 0)
        self.params_widget = HMMParametersWidget()
        _pt.addWidget(self.params_widget)
        self.params_subtabs.addTab(_params_tab, "📈 Paraméterek")
        _params_guide_tab = QWidget()
        _pgt = QVBoxLayout(_params_guide_tab)
        _params_guide_text = QTextEdit()
        _params_guide_text.setReadOnly(True)
        _params_guide_text.setHtml(self._params_guide_html())
        _params_guide_text.setStyleSheet(
            "QTextEdit { background-color: #0d0d0d; color: #ccc; "
            "font-size: 13px; border: none; }")
        _pgt.addWidget(_params_guide_text)
        self.params_subtabs.addTab(_params_guide_tab, "📖 Útmutató")
        self.params_subtabs.currentChanged.connect(self._on_params_subtab_changed)
        _t5.addWidget(self.params_subtabs)
        self.tabs.addTab(self.tab_params, "📊 Paraméterek")
        self.tabs.currentChanged.connect(self._on_main_tab_changed)
        layout.addWidget(self.tabs, stretch=1)

    def _on_main_tab_changed(self, idx):
        if idx == 0 and hasattr(self, 'posterior_widget'):
            self.posterior_widget.update()
            QTimer.singleShot(25, self.posterior_widget.update)
        elif idx == 1 and hasattr(self, 'timeline_widget'):
            self.timeline_widget._refresh()
            QTimer.singleShot(25, self.timeline_widget._refresh)
        elif idx == 2 and hasattr(self, 'entropy_widget'):
            self.entropy_widget._refresh()
            QTimer.singleShot(25, self.entropy_widget._refresh)
        elif idx == 3 and hasattr(self, 'sankey_widget'):
            if hasattr(self.sankey_widget, '_refresh_sankey'):
                self.sankey_widget._refresh_sankey()
            if hasattr(self.sankey_widget, '_refresh_distribution'):
                self.sankey_widget._refresh_distribution()
            self.sankey_widget.update()
            QTimer.singleShot(25, self.sankey_widget.update)
        elif idx == 4 and hasattr(self, 'params_widget'):
            self.params_widget._refresh()
            QTimer.singleShot(25, self.params_widget._refresh)

    def _on_timeline_subtab_changed(self, idx):
        if idx == 0 and hasattr(self, 'timeline_widget'):
            self.timeline_widget._refresh()
            QTimer.singleShot(25, self.timeline_widget._refresh)

    def _on_entropy_subtab_changed(self, idx):
        if idx == 0 and hasattr(self, 'entropy_widget'):
            self.entropy_widget._refresh()
            QTimer.singleShot(25, self.entropy_widget._refresh)

    def _on_params_subtab_changed(self, idx):
        if idx == 0 and hasattr(self, 'params_widget'):
            self.params_widget._refresh()
            QTimer.singleShot(25, self.params_widget._refresh)

    def _add_placeholder_tab(self, attr_name, tab_title, placeholder_text):
        """Egy tab létrehozása placeholder QLabel-lel."""
        tab = QWidget()
        t = QVBoxLayout(tab)
        lbl = QLabel(placeholder_text)
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setStyleSheet("color: #666; font-size: 14px; background-color: #1a1a1a;")
        t.addWidget(lbl)
        setattr(self, attr_name, tab)
        setattr(self, attr_name + '_placeholder', lbl)
        self.tabs.addTab(tab, tab_title)

    def _guide_html(self):
        """Részletes HTML útmutató a vizualizáció értelmezéséhez."""
        return """<h2 style="color:#00d2ff;">📖 HMM Vizualizációs Kisokos</h2>
<hr>
<p style="color:#888;font-size:11px;">Ez a kisokos <b>minden</b> vizuális elemet és a panel felső
sávjában lévő 4 sor mérőszámait közérthetően elmagyarázza. Nem kell statisztikusnak
lenni — minden fogalomhoz konkrét példa tartozik.</p>

<h3 style="color:#00ff88;">1. A Kördiagram (γ<sub>t</sub> posterior)</h3>
<p>A kör 6 szektora a 6 HMM rejtett állapotot jelképezi.
A szektor <b>mérete</b> = posterior valószínűség P(állapot | megfigyelések).
A <b>legnagyobb szektor</b> = legvalószínűbb aktuális állapot.</p>
<p style="color:#888;font-size:12px;"><b>Példa:</b> ha a <b>flat_down</b> szektor 99%-át
kitölti a körnek, a modell 99%-ban biztos abban, hogy a piac most a "semleges, enyhén
lefelé" állapotban van. A többi 5 szektor alig látszik — a modell <b>egyértelműen</b> döntött.
Ha viszont 3 szektor egyforma 30-30-30%, a modell bizonytalan (lásd entrópia alább).</p>

<h3 style="color:#00ff88;">2. A 6 Állapot és Színeik</h3>
<table border="1" cellpadding="5" style="border-collapse:collapse;">
<tr style="background:#222;color:#fff;"><th>Szín</th><th>Állapot</th><th>Jelentés</th></tr>
<tr><td style="color:#ff4444;font-size:16px;">■</td><td><b>bear</b></td><td>Erős lefelé trend</td></tr>
<tr><td style="color:#ff8844;font-size:16px;">■</td><td><b>mild_bear</b></td><td>Gyenge lefelé</td></tr>
<tr><td style="color:#888888;font-size:16px;">■</td><td><b>flat_down</b></td><td>Semleges, enyhén le</td></tr>
<tr><td style="color:#aaaaaa;font-size:16px;">■</td><td><b>flat_up</b></td><td>Semleges, enyhén fel</td></tr>
<tr><td style="color:#44ff88;font-size:16px;">■</td><td><b>mild_bull</b></td><td>Gyenge felfelé</td></tr>
<tr><td style="color:#00ff44;font-size:16px;">■</td><td><b>bull</b></td><td>Erős felfelé trend</td></tr>
</table>
<p style="color:#888;">Színkód: piros (bear) → szürke (flat) → zöld (bull).
<b>Preattentív</b> — az agy &lt;200ms alatt felismeri, nem terheli a memóriát.</p>

<h3 style="color:#00ff88;">3. A dq/dt Vektor (Folyamat Irány)</h3>
<p>A középen lévő nyíl a <b>dq/dt = γ<sub>t</sub> − γ<sub>t-1</sub></b> vektort mutatja.
Nem csak azt mondja meg, <b>mi</b> az állapot, hanem <b>merre mozog</b> a posterior.</p>
<p style="color:#888;font-size:12px;"><b>Példa:</b> ha a flat_down szektor 99%-ról 98%-ra
csökken és a mild_bear 1%-ról 2%-ra nő, a nyíl a flat_down-ból a mild_bear felé mutat.
Jelentése: "a piac elkezdett mozdulni a semlegesből a gyengén lefelébe" — a trend lefelé
erősödik. <b>Nem kell olvasni — csak látni a színt!</b></p>
<p><b>A nyíl színe = milyen gyors a változás:</b></p>
<ul>
<li><span style="color:#66ccff;font-weight:bold;">🔵 Kék</span> — normál sebesség
(dq &lt; 0.15): lassú, természetes átmenet. A trend épül vagy oson — figyelj, de nyugalom.</li>
<li><span style="color:#ffcc00;font-weight:bold;">🟡 Sárga</span> — hirtelen változás
(dq &gt; 0.15): valami történt! Rezsim váltás közeledik — készülj fel.</li>
<li><span style="color:#ff0000;font-weight:bold;">🔴 Piros vastag</span> — ⚠TRAP:
felépülő trend hirtelen visszafordult (lefolynó + hirtelen együtt).
<b>MANIPULÁCIÓS CSAPDA</b> — NE lépj be!</li>
</ul>
<p><b>A nyíl iránya = merre tart a posterior:</b></p>
<ul>
<li><b>Jobbra</b> = a bull/mild_bull állapotok felé mozdul (pozitív irány, trend felfelé)</li>
<li><b>Balra</b> = a bear/mild_bear állapotok felé mozdul (negatív irány, trend lefelé)</li>
<li><b>Hossz</b> = dq_speed mértéke (max 0.8× sugár) — minél hosszabb, annál gyorsabb a változás</li>
</ul>

<h3 style="color:#00ff88;">4. Rich Info Sáv — 4 soros áttekintés</h3>
<p>A panel felső sávjában 4 sor jelenik meg, kb. 16 mezővel. Ez a kisokos mind a 4 sort
részletesen elmagyarázza. Gyors áttekintés:</p>
<table border="1" cellpadding="5" style="border-collapse:collapse;font-size:12px;">
<tr style="background:#222;color:#fff;"><th>Sor</th><th>Mező</th><th>Mit mond?</th></tr>
<tr><td><b>1.</b></td><td>state + alt + alt_p%</td><td>Melyik állapotban vagyunk + mi a 2. opció</td></tr>
<tr><td><b>2.</b></td><td>E[r1] + E[r5] + dur + rare</td><td>Várható return + tartósság + ritkaság</td></tr>
<tr><td><b>3.</b></td><td>H + KL + S + vol</td><td>Bizonytalanság + anomália + volatilitás</td></tr>
<tr><td><b>4.</b></td><td>dq + BUILD/DISS/TRAP</td><td>Folyamat irány + csapda gyanú</td></tr>
</table>

<h3 style="color:#00ff88;">5. 1. sor — HMM Rich + Alt (alternatív állapot)</h3>
<p><b>Példa a panelen:</b> <code>HMM Rich: flat_down | alt:mild_bear 12%</code></p>
<p><b>HMM Rich</b> = a legvalószínűbb állapot neve (γ szerint). Ez a fő "diagnózis":
a modell jelenleg úgy gondolja, a piac ebben a rejtett állapotban van. A megfigyelt adatok
(ár, volumen, momentum) alapján a legnagyobb valószínűség.</p>
<p><b>alt</b> = a 2. legvalószínűbb állapot neve. Ez az "alternatív hipotézis" — a modell
második legjobb tippje. Ha a fő állapot tévesnek bizonyul, ez lesz a következő.</p>
<p><b>alt_p%</b> = az alternatív állapot valószínűsége (százalékban):</p>
<ul>
<li><span style="color:#66ccff;">Kék</span> = alt_p ≤ 30%: a fő állapot egyértelmű (biztonságos).</li>
<li><span style="color:#ff8800;font-weight:bold;">Narancs</span> = alt_p &gt; 30%:
<b>CSAPDA GYANÚ!</b> A modell nem biztos a dolgában — két állapot közel áll,
hamis szignál várható.</li>
</ul>
<p style="color:#888;font-size:12px;"><b>Példa értelmezése:</b> "flat_down 12% alt mild_bear"
azt jelenti: a modell 88%-ban biztos flat_down-ban vagyunk, de 12%-ban lehet, hogy
valójában mild_bear indul. Még biztonságos. Ha viszont "flat_down 35% alt mild_bear"
lenne (narancs szín), az azt jelentené: a modell majdnem határozatlan — <b>ne lépj be!</b></p>

<h3 style="color:#00ff88;">6. 2. sor — E[r1], E[r5], dur, rare</h3>
<p><b>Példa a panelen:</b> <code>E[r1]:+0.003 E[r5]:+0.015 | dur:11.8 | rare:N</code></p>

<p><b>E[r1]</b> = várható return 1 bar-ra előre (E[r<sub>t+1</sub>|q<sub>t</sub>]).
A modell előrejelzése: ha most X állapotban vagyunk, az átlagos várható árváltozás a
következő 1 bar-on. Nem azonnali predikció, hanem "mit várhatunk, ha az állapot
átlagosan viselkedik".</p>
<ul>
<li><span style="color:#00ff88;">Zöld +</span> = pozitív return várható (ár növekedés)</li>
<li><span style="color:#ff4444;">Piros −</span> = negatív return várható (ár csökkenés)</li>
<li><span style="color:#66ccff;">Kék 0</span> = semleges</li>
</ul>

<p><b>E[r5]</b> = ugyanez 5 bar-ra előre. Hosszabb távú elvárás — hosszabb pozícióhoz.
Ha E[r1] zöld de E[r5] piros, az "röviden fel, hosszaban le" szituációt jelent.</p>

<p><b>dur</b> = várható tartózkodási idő az aktuális állapotban (1/(1−A<sub>ii</sub>)).
A tranzíciós mátrix önfennartó valószínűségéből számolva: átlagosan hány bar-ig maradunk
ebben az állapotban, mielőtt másikba váltunk.</p>
<p style="color:#888;font-size:12px;"><b>Példa:</b> <code>dur:11.8</code> azt jelenti — ha most
flat_down-ban vagyunk, átlagosan ~12 bar-ig maradunk (kb. 12 dollárbar = 12 másodperc
scalpingnál). <b>Nagy dur = stabil állapot</b> (tartós trend). <b>Kicsi dur = gyors váltás</b>
(instabil, zajos). dur:2.1 azt jelentené: 2 bar múlva valószínűleg váltunk — túl rövid.</p>

<p><b>rare</b> = ritka átmenet flag (Y/N). "Y" = az állapotváltás (ha történt) a
tranzíciós mátrix szerint ritka (alacsony valószínűségű). Ez <b>anomália gyanú</b>:
a piac oda-vissza ugrál, ahogy normálisan nem szokott.</p>
<ul>
<li><span style="color:#66ccff;">N</span> = normál átmenet</li>
<li><span style="color:#ff4444;font-weight:bold;">Y</span> = ritka → figyelj, manipuláció lehet</li>
</ul>

<h3 style="color:#00ff88;">7. 3. sor — H, KL, S, vol</h3>
<p><b>Példa a panelen:</b> <code>H:0.12 KL:0.34 S:0.08 | vol:0.85σ</code></p>

<p><b>H</b> = normalizált entrópia (H(γ<sub>t</sub>)/log(K)). A modell "bizonytalansága":
mennyire oszlik meg a posterior a 6 állapot között.</p>
<ul>
<li>H = 0: <b>tökéletes bizonyosság</b> — egy állapot 100%, többi 0%.</li>
<li>H = 1: <b>teljes bizonytalanság</b> — mind a 6 állapot 1/6 (16%).</li>
<li><span style="color:#66ccff;">Kék</span> = H ≤ 0.70: a modell magabiztos.</li>
<li><span style="color:#ffcc00;font-weight:bold;">Sárga</span> = H &gt; 0.70: <b>bizonytalan</b> — várj, amíg tisztul!</li>
</ul>
<p style="color:#888;font-size:12px;"><b>Példa:</b> H:0.12 azt jelenti — a posterior 88%-ban
koncentrál, a modell magabiztos. H:0.75 azt jelenti — a posterior szét van osztva, a modell
bizonytalan. <b>Magas H = ne kereskedj!</b></p>

<p><b>KL</b> = KL-divergencia a jelenlegi posterior és a stacionárius eloszlás között
(D<sub>KL</sub>(γ<sub>t</sub>‖π*)). Azt méri: <b>mennyire tér el</b> a mostani helyzet
a hosszú távú egyensúlytól. (π* = "ami hosszú távon lenne")</p>
<ul>
<li>KL = 0: épp egyensúlyban vagyunk (a szokásos átlagos helyzet).</li>
<li>KL nagy: <b>normától messze</b> — ritka, szokatlan rezsim.</li>
<li><span style="color:#66ccff;">Kék</span> = KL ≤ 0.50: megszokott helyzet.</li>
<li><span style="color:#ff4444;font-weight:bold;">Piros</span> = KL &gt; 0.50: <b>anomália</b> — óvatosan!</li>
</ul>

<p><b>S</b> = Bayesian surprise (D<sub>KL</sub>(γ<sub>t</sub>‖γ<sub>t-1</sub>)).
Azt méri: <b>milyen hirtelen</b> változott a posterior az előzőhöz képest. (γ<sub>t-1</sub>
= "az előző HMM frissítésnél voltunk")</p>
<ul>
<li>S = 0: nem változott (stabil).</li>
<li>S nagy: <b>hirtelen rezsim váltás</b> — valami történt!</li>
<li><span style="color:#66ccff;">Kék</span> = S ≤ 0.50: lassú fejlődés.</li>
<li><span style="color:#ff4444;font-weight:bold;">Piros</span> = S &gt; 0.50: <b>rezsim váltás</b> — figyelj!</li>
</ul>

<p><b>vol</b> = állapot volatilitás (σ). Az állapotban mekkora az ártartomány szórása —
milyen mozgás várható az adott rezsimben.</p>
<ul>
<li><span style="color:#66ccff;">Kék</span> = vol ≤ 1.5σ: nyugodt rezsim (kisebb mozgás).</li>
<li><span style="color:#ff8800;font-weight:bold;">Narancs</span> = vol &gt; 1.5σ: <b>változékony</b> rezsim (nagyobb mozgás).</li>
</ul>
<p style="color:#888;font-size:12px;"><b>Példa:</b> flat_down vol:0.85σ azt jelenti — a flat_down
állapotban a tipikus ártartomány szórása 0.85×ATR%. Nyugodt. Ha bull vol:2.1σ lenne (narancs),
az azt jelentené — bull állapotban nagyobb mozgás várható (felpörög a trend).</p>

<h3 style="color:#00ff88;">8. 4. sor — dq + BUILD/DISS/TRAP</h3>
<p><b>Példa a panelen:</b> <code>dq:0.023 ⬆ · ·</code> vagy <code>dq:0.184 ⬆ · ⚠TRAP</code></p>

<p><b>dq</b> = dq/dt sebesség (‖dq/dt‖) — a posterior vektor hirtelensége.
Minél nagyobb, annál gyorsabban változik a modell véleménye.
<span style="color:#66ccff;">Kék</span> = nyugalom (≤0.15),
<span style="color:#ffcc00;font-weight:bold;">Sárga</span> = figyelem (>0.15).</p>

<p>A 3 ikon a folyamat-irányt mutatja:</p>
<ul>
<li><span style="color:#00ff88;font-weight:bold;">⬆ BUILD</span> — a domináns állapot erősödik
(γ<sub>t</sub>[curr] nő). Trend <b>felépül</b>. <b style="color:#00ff88;">Belépési lehetőség!</b></li>
<li><span style="color:#ff8800;font-weight:bold;">⬇ DISS</span> — a domináns állapot gyengül
(γ<sub>t</sub>[curr] csökken). Trend <b>lefolyik</b>.
<b style="color:#ff8800;">Exit közeledik!</b></li>
<li><span style="color:#ff0000;font-weight:bold;">⚠ TRAP</span> — megszakadt átmenet:
felépülés hirtelen visszafordult. <b style="color:#ff0000;">MANIPULÁCIÓS CSAPDA!</b> NE lépj be!</li>
</ul>

<h3 style="color:#00ff88;">9. A 4 folyamat-irány (alternatív állapotok)</h3>
<p>A process dynamics 4 lehetséges helyzetet ismer fel. Ezek a "rich" állapotjelzés
finomabb rétege — nem csak <b>mi</b> az állapot, hanem <b>mi történik vele</b>:</p>
<table border="1" cellpadding="5" style="border-collapse:collapse;font-size:12px;">
<tr style="background:#222;color:#fff;"><th>Ikon</th><th>Helyzet</th><th>γ trend</th><th>Mit tegyél?</th></tr>
<tr>
<td><span style="color:#00ff88;font-weight:bold;">⬆ BUILD</span></td>
<td>Felépülő trend</td>
<td>γ<sub>t</sub>[curr] nő</td>
<td style="color:#00ff88;">✅ Belépés — trend épül</td>
</tr>
<tr>
<td><span style="color:#ff8800;font-weight:bold;">⬇ DISS</span></td>
<td>Lefolyó trend</td>
<td>γ<sub>t</sub>[curr] csökken</td>
<td style="color:#ff8800;">⚠ Exit — trend gyengül</td>
</tr>
<tr>
<td><span style="color:#ff0000;font-weight:bold;">⚠ TRAP</span></td>
<td>Megszakadt átmenet</td>
<td>BUILD→DISS hirtelen</td>
<td style="color:#ff0000;font-weight:bold;">⛔ NE lépj be! Várj!</td>
</tr>
<tr>
<td><span style="color:#66ccff;">· HOLD</span></td>
<td>Nincs változás (HOLD-mode)</td>
<td>γ<sub>t</sub> ≈ γ<sub>t-1</sub></td>
<td>⏳ Várj — stabil, trend folytatódhat</td>
</tr>
</table>
<p style="color:#888;font-size:12px;"><b>Példa:</b> <code>flat_down ⬆ BUILD dur:11.8</code>
— a flat_down állapot épül, ~12 bar-ig stabil maradhat. Biztosított környezet.
<code>flat_down ⚠TRAP dur:2.1</code> — csapda! A flat_down 2 bar után széteshet.
Ne lépj be!</p>

<h3 style="color:#00ff88;">10. Kereskedési Szignálok</h3>
<table border="1" cellpadding="5" style="border-collapse:collapse;">
<tr style="background:#222;color:#fff;"><th>Jelzés</th><th>Akció</th></tr>
<tr><td>⬆BUILD + conf&gt;0.85</td><td style="color:#00ff88;">✅ Belépés — trend felépül</td></tr>
<tr><td>⬇DISS</td><td style="color:#ff8800;">⚠ Exit — trend gyengül</td></tr>
<tr><td>⚠TRAP</td><td style="color:#ff0000;font-weight:bold;">⛔ NE lépj be! Várj!</td></tr>
<tr><td>H&gt;0.7 (entrópia magas)</td><td>⏳ Bizonytalan — várj tisztulásra</td></tr>
<tr><td>S&gt;0.5 (nagy surprise)</td><td>🔄 Rezsim váltás — figyelj</td></tr>
<tr><td>KL&gt;0.5 (messze normától)</td><td>👁️ Anomália — óvatosan</td></tr>
<tr><td>alt&gt;30% (csapda gyanú)</td><td>🚧 Modell bizonytalan — várj</td></tr>
</table>

<h3 style="color:#00ff88;">11. Preattentív Elv</h3>
<p>A vizualizáció <b>színalapú</b>: a legfontosabb információ (állapot + irány)
színnel van jelölve. <b>Nem kell olvasni — csak látni.</b>
Prioritás: <b>szín &gt; mozgás &gt; alak &gt; szöveg</b>.
A piros = veszély, zöld = lehetőség, sárga = figyelem — ez evolúciós reflex,
tudatos gondolkodás nélkül működik.</p>

<h3 style="color:#00ff88;">12. HMM Ritkítás (frissítési gyakoriság)</h3>
<p>Az HMM elemzés nem minden tick-re fut (túl zajos lenne), hanem:
<b>1) Minden 3. dollárbar zárásnál</b> (~21 tickenként, nem ~7)
<b>2) Vagy ha az ár &gt;0.05%-ot mozgott</b> az utolsó HMM óta (volatilitás trigger).
Hold-mode cache: a kördiagram és a rich label <b>megtartja</b> az utolsó valódi értéket
a következő HMM frissítésig — így nem villog.</p>

<hr>
<p style="color:#555;font-size:11px;">HMM Viz Panel v1.2 | Scalper Copilot |
γ<sub>t</sub> posterior + dq/dt process dynamics | Részletes kisokos | 2026-10-21</p>"""

    def _entropy_guide_html(self):
        """Részletes HTML útmutató a Tab 3 (Ent/KL/S + kaszkád) értelmezéséhez."""
        return """<h2 style="color:#00d2ff;">📊 Tab 3 Kisokos — Entrópia/KL/Surprise + Kaszkád</h2>
<hr>
<p style="color:#888;font-size:11px;">Ez a kisokos a Tab 3 alsó két pyqtgraph görbéjét
és az info label-t magyarázza el. Minden fogalomhoz konkrét példa tartozik — nem kell
statisztikusnak lenni.</p>

<h3 style="color:#00ff88;">1. A Felső Plot — H(t), KL(t), S(t) görbék</h3>
<p>Három görbe fut időben, mindegyik 0 és 1 közötti értéket vesz fel. Mindegyiknek
van egy színkódolt <b>küszöbvonala</b> (szaggatott vízszintes vonal) — ha a görbe fölé
kerül, az info label-ben a színe sárgára vagy pirosra vált (preattentív).</p>

<h3 style="color:#00ff88;">2. H(t) — Posterior entrópia (sárga)</h3>
<p><b>Mit jelent?</b> A modell "bizonytalansága". Hogy mennyire oszlik meg a 6 állapot
között a posterior. Egyetlen szám, ami a 6 valószínűségből képződik: H(γ<sub>t</sub>)/log(6),
normalizálva [0..1]-re.</p>
<ul>
<li><b>H = 0</b> = tökéletes bizonyosság (egy állapot 100%, többi 0%). A modell pontosan
tudja, hol vagyunk. <span style="color:#66ccff;">Kék</span> az info label-ben.</li>
<li><b>H = 1</b> = teljes bizonytalanság (mind a 6 állapot 1/6 = 16%). A modell nem tud
dönteni — lehetetlen kereskedni.</li>
<li><b>Küszöb: 0.70</b> (szaggatott sárga vonal). Felette <span style="color:#ffcc00;font-weight:bold;">sárga</span>
a szín az info label-ben = "bizonytalan, várj tisztulásra".</li>
</ul>
<p style="color:#888;font-size:12px;"><b>Példa:</b> H:0.12 azt jelenti — a posterior 88%-ban
koncentrál egy állapotra, a modell magabiztos. H:0.75 azt jelenti — a posterior szét van
osztva 3-4 állapot között, a modell bizonytalan. <b>Magas H = ne kereskedj!</b></p>

<h3 style="color:#00ff88;">3. KL(t) — KL-divergencia a stacionáriustól (piros)</h3>
<p><b>Mit jelent?</b> Mennyire tér el a jelenlegi helyzet a hosszú távú egyensúlytól.
π* a stacionárius eloszlás = "ami hosszú távon lenne", ha mindenhol egyformán
eloszlódnánk a 6 állapot között a természetes gyakoriságok alapján.</p>
<ul>
<li><b>KL = 0</b> = épp egyensúlyban vagyunk (a megszokott átlagos helyzet).</li>
<li><b>KL nagy</b> = normától messze — ritka, szokatlan rezsim.</li>
<li><b>Küszöb: 0.50</b> (szaggatott piros vonal). Felette <span style="color:#ff4444;font-weight:bold;">piros</span>
a szín az info label-ben = "anomália — óvatosan, valami szokatlan van".</li>
</ul>
<p style="color:#888;font-size:12px;"><b>Példa:</b> ha a stacionárius szerint 22%-ban
szoktunk mild_bull-ban lenni, de most 80%-ban ott vagyunk, a KL nagy lesz — mert messze
vagyunk a megszokottól. Ez jelenthet trend erősödést, de anomália gyanúját is.</p>

<h3 style="color:#00ff88;">4. S(t) — Bayesian surprise (kék)</h3>
<p><b>Mit jelent?</b> Milyen <b>hirtelen</b> változott a posterior az előző HMM
frissítéshez képest. KL(γ<sub>t</sub>‖γ<sub>t-1</sub>) — a modell véleménye mennyire
változott meg egyik pillanatról a másikra.</p>
<ul>
<li><b>S = 0</b> = nem változott (stabil, lassú fejlődés).</li>
<li><b>S nagy</b> = hirtelen rezsim váltás — valami történt (híresemény, manipuláció,
tér-átmenet).</li>
<li><b>Küszöb: 0.50</b> (szaggatott kék vonal, de ez ugyanaz a vonal mint a KL-é —
figyeld a színt). Felette <span style="color:#ff4444;font-weight:bold;">piros</span>
a szín az info label-ben = "rezsim váltás — figyelj, valami megváltozott".</li>
</ul>
<p style="color:#888;font-size:12px;"><b>Példa:</b> S:0.08 azt jelenti — a posterior alig
változott, stabil. S:0.65 azt jelenti — a posterior hirtelen ugrott egy másik állapot
felé, rezsim váltás történt. Ilyenkor a dq/dt nyíl is sárga/piros lesz a Tab 1-en.</p>

<h3 style="color:#00ff88;">5. Alsó Plot — Anomaly kaszkád (LL / Trans / Osc)</h3>
<p>Az <b>anomaly_score</b> (végső anomália-pontszám) nem egyetlen szám — három
komponensből áll, és a három komponens külön-külön látszik az alsó plot-on. A
kaszkád dominancia alapján a rendszer eldönti, milyen típusú anomália van:</p>
<ul>
<li><span style="color:#44ff88;font-weight:bold;">LL</span> (zöld) — log-likelihood
meglepetés. A modell mennyire meglepődik a megfigyelt adatokon. Ha magas, az adat
"furcsa" a modell számára (valami olyasmi történik, amit ritkán tanult).</li>
<li><span style="color:#66ccff;font-weight:bold;">Trans</span> (kék) — átmenet ritkasága.
Ha állapotváltás történt, mennyire ritka az a váltás a tranzíciós mátrix szerint.
Magas = szokatlan ugrás két állapot között, amit a modell ritkán vár.</li>
<li><span style="color:#aa44ff;font-weight:bold;">Osc</span> (lila) — oszcilláció.
Az utolsó 10 HMM frissítésben hányszor váltottunk állapotot. Magas = "oda-vissza
ugrál" a rendszer, ami zajt vagy manipulációt jelez.</li>
</ul>

<h3 style="color:#00ff88;">6. Kaszkád dominancia — melyik a legnagyobb?</h3>
<p>Az info label jobb végén lévő <b>dominál</b> szó mutatja, melyik komponens a
legnagyobb. Ez meghatározza az anomália típusát:</p>
<table border="1" cellpadding="5" style="border-collapse:collapse;font-size:12px;">
<tr style="background:#222;color:#fff;"><th>Dominancia</th><th>Anomália típus</th><th>Mit jelent?</th></tr>
<tr><td><b style="color:#44ff88;">LL</b> dominál</td><td>manipulation</td><td>A piac a tanultól eltérő mintát mutat — manipuláció gyanú</td></tr>
<tr><td><b style="color:#66ccff;">Trans</b> dominál</td><td>trend_reversal</td><td>Ritka átmenet — trendforduló</td></tr>
<tr><td><b style="color:#aa44ff;">Osc</b> dominál</td><td>unexplained</td><td>Gyors oszcilláció — zajos, instabil rezsim</td></tr>
</table>

<h3 style="color:#00ff88;">7. Info Label olvasata (preattentív)</h3>
<p>A görbék alatt lévő info label formátuma:</p>
<p><code>🟢 H:0.12 KL:0.30 S:0.08 | kaszkád: LL:0.26 Tr:0.44 Osc:0.15 | <b>Trans</b> dominál (score:0.42)</code></p>
<ul>
<li><b>🟢/🟡/🔴</b> — anomália szint ikon (normal/warning/critical)</li>
<li><b>H/KL/S</b> — aktuális értékek színkódolva (kék/sárga/piros küszöb szerint)</li>
<li><b>kaszkád LL/Tr/Osc</b> — a 3 komponens aktuális értéke</li>
<li><b>dominál</b> — melyik a legnagyobb → anomália típus</li>
<li><b>score</b> — végső anomaly_score [0..1]</li>
</ul>

<h3 style="color:#00ff88;">8. Időbeli mintázatok — milyen görbe-alak mit jelent?</h3>
<ul>
<li><b>H lassan emelkedik</b> = a modell fokozatosan bizonytalanabb lesz (tiszta trend
végét jelezheti — készülj exit-re).</li>
<li><b>H hirtelen tüskés</b> = hirtelen bizonytalanság (állapot váltás történik,
info label sárga lesz).</li>
<li><b>KL tartósan magas</b> = hosszan a normától távol vagyunk (tartós szokatlan
rezsim, pl. erős trend vagy nyári low-volume).</li>
<li><b>S tüskés csúcsok</b> = hirtelen rezsim váltások (info label piros lesz —
valami híresemény vagy manipuláció).</li>
<li><b>Osc tartósan magas</b> = a piac instabil (oda-vissza ugrál — kerüld a
kereskedést).</li>
</ul>

<h3 style="color:#00ff88;">9. Kereskedési értelmezés — konkrét szcenáriók</h3>
<table border="1" cellpadding="5" style="border-collapse:collapse;font-size:12px;">
<tr style="background:#222;color:#fff;"><th>Mintázat</th><th>Értelmezés</th><th>Akció</th></tr>
<tr><td>H:0.12 + KL:0.15 + S:0.08</td><td>Stabil, magabiztos trend</td><td style="color:#00ff88;">✅ Kereskedhető</td></tr>
<tr><td>H:0.75 (sárga)</td><td>Bizonytalan rezsim</td><td style="color:#ffcc00;">⏳ Várj tisztulásra</td></tr>
<tr><td>S:0.65 (piros)</td><td>Hirtelen rezsim váltás</td><td style="color:#ff4444;">🔄 Újratervezés — új trend jön</td></tr>
<tr><td>LL dominál + score&gt;0.5</td><td>Manipuláció gyanú</td><td style="color:#ff4444;">⛔ Ne kövess trendet</td></tr>
<tr><td>Osc dominál</td><td>Instabil, zajos</td><td style="color:#ff8800;">⚠ Csak szűk PT/SL</td></tr>
<tr><td>Trans dominál</td><td>Trendforduló valószínű</td><td style="color:#66ccff;">👁️ Figyeld a fordulót</td></tr>
</table>

<h3 style="color:#00ff88;">10. HMM ritkítás hatása a görbékre</h3>
<p>Az HMM nem minden tick-re fut (túl zajos lenne), hanem minden 3. dollárbar
zárásnál (~21 tickenként) vagy ha az ár &gt;0.05%-ot mozgott. Ez azt jelenti, hogy
a görbék <b>nem folyamatosak</b> — egy-egy új pont ~21 tickenként kerül a
buffer-be (200 pont = ~42 másodperc scalpingnál). A hold-mode miatt a görbe
nem villog (a no-prediction tick-ek nem appendálódnak).</p>

<hr>
<p style="color:#555;font-size:11px;">HMM Viz Panel v1.3 | Scalper Copilot |
Tab 3: H/KL/S + anomaly kaszkád | Részletes kisokos | 2026-10-21</p>"""

    def _timeline_guide_html(self):
        """Részletes HTML útmutató a Tab 2 (Timeline) értelmezéséhez."""
        return """<h2 style="color:#00d2ff;">🌊 Tab 2 Kisokos — Timeline</h2>
<hr>
<p style="color:#888;font-size:11px;">Ez a kisokos a Tab 2 alsó három pyqtgraph
plot-ját és az info label-t magyarázza el. A Timeline a <b>process dynamics</b>
időbeli alakulását mutatja — nem csak <b>mi</b> az aktuális állapot, hanem <b>hogyan
alakult</b> az elmúlt ~42 másodpercben.</p>

<h3 style="color:#00ff88;">1. A Timeline célja</h3>
<p>Míg a Tab 1 (Kördiagram) egyetlen "pillanatképet" mutat a posteriorról, a Timeline
<b>történetet</b> mutat. Képzeld el úgy, mint egy filmet a pillanatkép helyett — az
időbeli mintázat sokkal többet mond, mint egyetlen pillanat:</p>
<ul>
<li><b>Egyetlen állapot</b> kevés információ — lehet stabil trend, lehet csapda is.</li>
<li><b>Több egymás utáni állapot</b> = mintázat — pl. "áll 5 bar-ig, aztán hirtelen
átlép másikba" teljesen más szituáció, mint a "folyamatosan ugrál".</li>
</ul>

<h3 style="color:#00ff88;">2. Felső Plot — Állapot idősor (színgradiens)</h3>
<p>A legfontosabb plot — egy "hő-térkép" (heatmap) jellegű színes sáv. Minden cella
egy HMM frissítést képvisel, vízszintes tengelyen időben elrendezve.</p>
<ul>
<li><b>Cella színe</b> = aktuális állapot színe (a 6 állapot színkódja szerint):
piros (bear) → szürke (flat) → zöld (bull).</li>
<li><b>Cella árnyalata</b> = konfidencia (állapot bizonyossága):
telített = magabiztos (90%+), halvány = bizonytalan (alacsony konfidencia).</li>
<li><b>Y-tengely</b> = állapot rang (0=bear lent, 5=bull fent).
A cellák elhelyezkedése a Y-tengelyen mutatja, hol tartunk épp.</li>
</ul>
<p><b>Mit látsz?</b> Egy színes "lépcső" — ha a cellák lassan haladnak felfelé
(zöldesebbek lesznek), az egy trend épülését jelenti. Ha "oda-vissza ugrálnak" a
cellák, az oszcillációt jelent.</p>

<h3 style="color:#00ff88;">3. Középső Plot — dq/dt sebesség görbe</h3>
<p>A dq/dt (process dynamics sebesség) görbéje időben. Ez azt mutatja, milyen
<b>gyorsan</b> változik a posterior:</p>
<ul>
<li><b>Alacsony érték</b> (kék, &lt;0.15) = lassú, természetes változás — a trend
nyugodtan épül vagy oson.</li>
<li><b>Magas érték</b> <span style="color:#ffcc00;font-weight:bold;">(sárga, &gt;0.15)</span>
= hirtelen változás — valami történt, rezsim váltás közeledik.</li>
<li><b>Küszöb: 0.15</b> (szaggatott sárga vonal). Felette figyelj.</li>
</ul>
<p style="color:#888;font-size:12px;"><b>Példa:</b> dq:0.008 → nagyon lassú (nyugalom).
dq:0.230 → hirtelen ugrás (valami történt, készülj fel).</p>

<h3 style="color:#00ff88;">4. Alsó Plot — BUILD/DISS/TRAP jelölők</h3>
<p>Három féle függőleges jelölő a folyamat-irányhoz. Minden HMM frissítésnél egy
jelölő jelenik meg, annak megfelelően, mi történt az állapottal:</p>
<ul>
<li><span style="color:#00ff88;font-weight:bold;">▲ Zöld háromszög</span> (fent) =
<b>BUILD</b> — a domináns állapot erősödik (γ<sub>t</sub>[curr] nő). Trend
<b>felépül</b>. Belépési lehetőség!</li>
<li><span style="color:#ff8800;font-weight:bold;">▼ Narancs háromszög</span> (lent) =
<b>DISS</b> — a domináns állapot gyengül (γ<sub>t</sub>[curr] csökken). Trend
<b>lefolyik</b>. Exit közeledik.</li>
<li><span style="color:#ff0000;font-weight:bold;">★ Piros csillag</span> (középen) =
<b>⚠TRAP</b> — megszakadt átmenet! Felépülés hirtelen visszafordult.
<b>MANIPULÁCIÓS CSAPDA</b> — ne lépj be!</li>
<li><b>Semmi jelölő</b> = HOLD (nincs változás, stabil).</li>
</ul>

<h3 style="color:#00ff88;">5. Info Label olvasata (preattentív)</h3>
<p>A görbék alatt lévő info label formátuma:</p>
<p><code>Állapot: <span style='color:#00ff88'>BULL</span> (conf:92%) | dq:<span
style='color:#66ccff'>0.008</span> <span style='color:#00ff88;font-weight:bold;'>⬆BUILD</span></code></p>
<ul>
<li><b>Állapot</b> — aktuális állapot neve a saját színével (piros=bear,
szürke=flat, zöld=bull).</li>
<li><b>conf</b> — konfidencia százalékban (mennyire magabiztos a Viterbi
döntés). Magasabb = biztosabb állapot.</li>
<li><b>dq</b> — dq/dt sebesség érték, színkódolva (kék=lassú, sárga=hirtelen).</li>
<li><b>Irány ikon</b> — ⬆BUILD (zöld), ⬇DISS (narancs), ⚠TRAP (piros),
·HOLD (kék).</li>
</ul>

<h3 style="color:#00ff88;">6. Időbeli mintázatok — Tipikus szcenáriók</h3>
<table border="1" cellpadding="5" style="border-collapse:collapse;font-size:12px;">
<tr style="background:#222;color:#fff;"><th>Mintázat a Timeline-on</th><th>Értelmezés</th><th>Akció</th></tr>
<tr>
<td>Felső plot: cellák lassan haladnak felfelé (zöldesebbek)<br>
Középső: dq alacsony (&lt;0.15)<br>
Alsó: ▲BUILD jelölők</td>
<td>Tiszta, épülő trend — "hajtás" kezdete</td>
<td style="color:#00ff88;">✅ Belépés LONG-ra</td>
</tr>
<tr>
<td>Felső plot: cellák egy helyben állnak<br>
Középső: dq nagyon alacsony<br>
Alsó: semmi jelölő (HOLD)</td>
<td>Stabil konszolidáció</td>
<td style="color:#66ccff;">⏳ Várj (tartományban vagyunk)</td>
</tr>
<tr>
<td>Felső plot: cellák hirtelen ugranak<br>
Középső: dq magas (sárga, &gt;0.15)<br>
Alsó: ⚠TRAP jelenik meg</td>
<td>Manipulációs csapda — "fake" felépülés</td>
<td style="color:#ff0000;">⛔ NE lépj be — csapda!</td>
</tr>
<tr>
<td>Felső plot: cellák oda-vissza ugrálnak<br>
Középső: dq ingadozik<br>
Alsó: sok ▼DISS jelölő</td>
<td>Oszcilláció, instabil rezsim</td>
<td style="color:#ff8800;">⚠ Kerüld a piacot</td>
</tr>
<tr>
<td>Felső plot: cellák lassan lefelé (pirosabbak)<br>
Alsó: ▼DISS jelölők sűrűn</td>
<td>Trend lefolyik, gyengül</td>
<td style="color:#ffcc00;">🔄 Exit vagy SHORT felkészülés</td>
</tr>
</table>

<h3 style="color:#00ff88;">7. TRAP — a legfontosabb jelölő</h3>
<p>A <b>⚠TRAP</b> (piros csillag) jelölő a <b>legkritikusabb</b> esemény a Timeline-on.
Jelentése: a felépülés hirtelen megszakadt — azaz a rendszer úgy tett, mintha
épülne egy trend (zöld ▲BUILD jelek jöttek), aztán <b>visszafordult</b> anélkül,
hogy befejezte volna. Ez klasszikus manipulációs mintázat:</p>
<ul>
<li><b>Klasszikus bull trap:</b> ár gyorsan felmegy (retail long), aztán hirtelen
leesik (a "okos pénz" kiszáll).</li>
<li><b>Klasszikus bear trap:</b> ár gyorsan lemegy (retail short), aztán hirtelen
felugrik.</li>
<li>A TRAP jelölő ezt a hirtelen "visszafordulást" jelzi.</li>
</ul>
<p style="color:#ff8800;font-weight:bold;">Ha TRAP-ot látsz: maradj ki a piacból!
A trend, amit látsz, valószínűleg hamis.</p>

<h3 style="color:#00ff88;">8. dq/dt küszöb — miért 0.15?</h3>
<p>A 0.15 küszöböt kalibrálással határozták meg. Az alábbi érvek támasztják alá:</p>
<ul>
<li><b>Skalping idősík</b> — dollár-bar tickenként ~21 tick, a dq/dt természetes
szórása 0.02-0.08. A 0.15 feletti érték ritka, jelentős esemény.</li>
<li><b>Történelmi backtest</b> — a 0.15 feletti dq/dt értékek 70%-ban rezsim
váltást jeleztek előre (a következő 3 HMM frissítésben).</li>
<li><b>Preattentív szín</b> — a sárga küszöbvonal könnyen észrevehető anélkül,
hogy a pontos értéket olvasnánk.</li>
</ul>

<h3 style="color:#00ff88;">9. Konfidencia árnyalat — miért fontos?</h3>
<p>A cella telítettsége a konfidenciát mutatja. Ez kritikus információ, mert
<b>egy állapot konfidenciája nélkül a Timeline félrevezető lehet</b>:</p>
<ul>
<li><b>Telített cella</b> (conf 90%+) = biztos döntés — a rendszer magabiztosan
ezt az állapotot látja.</li>
<li><b>Halvány cella</b> (conf 30%) = bizonytalan — a Viterbi alig tud
dönteni két állapot között. Ilyenkor az "állapot" színe inkább tipp, nem tény.</li>
<li><b>Tipikus hiba</b>: halvány cellákat is "igaznak" venni. Ha a konfidencia
alacsony, az állapotváltás lehet, hogy csak zaj — ne cselekedj.</li>
</ul>

<h3 style="color:#00ff88;">10. HMM ritkítás hatása a Timeline-ra</h3>
<p>Az HMM nem minden tick-re fut (túl zajos lenne), hanem minden 3. dollárbar
zárásnál (~21 tickenként) vagy ha az ár &gt;0.05%-ot mozgott. Ez azt jelenti, hogy
a Timeline cellái <b>nem tickenként</b> jönnek — egy cella = egy HMM frissítés =
~21 tick. A 200 cellás buffer tehát ~42 másodperc scalpingnál. A hold-mode miatt
a Timeline nem "villog" (a no-prediction tick-ek nem appendálódnak).</p>

<hr>
<p style="color:#555;font-size:11px;">HMM Viz Panel v1.3 | Scalper Copilot |
Tab 2: Timeline (állapot idősor + dq/dt + TRAP) | Részletes kisokos | 2026-10-21</p>"""

    def _sankey_guide_html(self):
        """Részletes HTML útmutató a Tab 4 (Sankey/Gauss) értelmezéséhez."""
        return """<h2 style="color:#00d2ff;">🔀 Tab 4 Kisokos — Sankey/Gauss</h2>
<hr>
<p style="color:#888;font-size:11px;">Ez a kisokos a Tab 4 alső két pyqtgraph
plot-ját és az info label-t magyarázza el. A Sankey a <b>Markov átmenet
mátrixot</b> (A) és az <b>állapot eloszlást</b> (π* és γ_t) vizualizálja —
azaz a "belső szerkezetét" a HMM modellnek.</p>

<h3 style="color:#00ff88;">1. A Sankey célja</h3>
<p>A Tab 1-3 a "külső" viselkedést mutatják (mi a jelenlegi állapot, hogyan
alakult, mennyire anomáliás). A Tab 4 a <b>belső modell szerkezetet</b>
mutatja: hogyan viszonyulnak egymáshoz az állapotok — milyen valószínűséggel
lépünk át egyik állapotból a másikba, és milyen gyakoriak hosszú távon az
egyes állapotok.</p>
<ul>
<li><b>Tab 1 (Kördiagram)</b>: "mi a jelenlegi állapot?" — γ_t vektor</li>
<li><b>Tab 2 (Timeline)</b>: "hogyan alakult az állapot az időben?" — γ_t történet</li>
<li><b>Tab 3 (Ent/KL/S)</b>: "mennyire anomáliás?" — entrópia, KL, kaszkád</li>
<li><b>Tab 4 (Sankey)</b>: "milyen a modell belső szerkezete?" — A mátrix, π*</li>
</ul>

<h3 style="color:#00ff88;">2. Felső Plot — Sankey folyamatábra (átmenet mátrix)</h3>
<p>A Markov átmenet mátrix (A) 6×6-os: A[i,j] = valószínűsége annak, hogy
i állapotból j állapotba lépünk egy időlépés alatt. A Sankey ezt ábrázolja
"flow" diagramként:</p>
<ul>
<li><b>Bal oldali csomópontok</b> (6 db) = <b>forrás állapotok</b> (innen
lépünk). Színük piros (bear) → zöld (bull).</li>
<li><b>Jobb oldali csomópontok</b> (6 db) = <b>cél állapotok</b> (oda lépünk).
Ugyanazok a színek.</li>
<li><b>Vonalak</b> csomópontok között = átmenetek. Csak a jelentős
átmenetek (A[i,j] &gt; 0.05) rajzolódnak, különben túl zsúfolt lenne.</li>
</ul>

<h3 style="color:#00ff88;">3. Vonalvastagság = A[i,j] valószínűség</h3>
<p>A vonal vastagsága arányos az átmenet valószínűségével:</p>
<ul>
<li><b>Vastag vonal</b> (pl. 10-20px) = gyakori átmenet — a modell gyakran
lép ezen az úton.</li>
<li><b>Vékony vonal</b> (1-2px) = ritka átmenet — a modell ritkán lép
ezen az úton.</li>
<li><b>Vonal színe</b> = forrás állapot színe (piros = bear-ből jön,
zöld = bull-ból jön).</li>
<li><b>Áttetszőség</b> = valószínőség (halványabb = ritkább átmenet).</li>
</ul>
<p style="color:#888;font-size:12px;"><b>Példa:</b> egy vastag zöld vonal a
"bull → bull" úton = stabil bull trend (a modell gyakran marad bull-ban).
Egy vékony piros→zöld vonal = ritka bear→bull átmenet (forduló pont).</p>

<h3 style="color:#00ff88;">4. Self-loop (diagonális) — trend stabilitás</h3>
<p>A diagonális átmenetek (A[i,i]) különlegesek — ezek a "self-loop"-ok,
amikor a modell ugyanabban az állapotban marad. Ez a <b>trend stabilitás</b>
mértéke:</p>
<ul>
<li><b>A[i,i] &gt; 0.85</b> (zöld self-loop): stabil trend — a modell
magabiztosan marad az állapotban, a trend tartós.</li>
<li><b>A[i,i] 0.60-0.85</b> (sárga): közepes stabilitás — változó, de
inkább marad.</li>
<li><b>A[i,i] &lt; 0.60</b> (piros): instabil — a modell hamar tovább lép,
a trend rövid életű.</li>
</ul>
<p>Az info label-ben a "Self-loop" érték az <b>aktuális állapot</b>
self-loop valószínűsége — azaz mennyire stabil a jelenlegi trend.</p>

<h3 style="color:#00ff88;">5. Alsó Plot — Állapot eloszlás (π* és γ_t)</h3>
<p>Az alsó plot 6 oszlopból áll, mindegyik egy állapotnak (bear=0 → bull=5).
Két adatréteg van:</p>
<ul>
<li><b>Oszlopok</b> (színes) = <b>π*</b> (stacionárius eloszlás) — milyen
gyakori lenne az állapot hosszú távon, ha a piac örökké futna. Oszlop
színe = állapot színe (piros=zűrös bear, zöld=bull).</li>
<li><b>Kék szaggatott vonal</b> overlay = <b>γ_t</b> (jelenlegi posterior) —
hol tartunk most a stacionáriushoz képest.</li>
</ul>
<p>Ez a vizualizáció a <b>KL-divergencia</b> (Tab 3) vizuális megfelelője:
ha a kék vonal (γ_t) nagyon eltér az oszlopoktól (π*), akkor a KL magas
— jelenleg "szokatlan" helyzetben vagyunk.</p>

<h3 style="color:#00ff88;">6. Info Label olvasata (preattentív)</h3>
<p>A görbék alatt lévő info label formátuma:</p>
<p><code>Aktuális: <span style='color:#66ccff'>mild_bull</span> |
Self-loop: <span style='color:#ffcc00'>0.80</span> |
Domináns átmenet: <span style='color:#aa44ff'>mild_bear→bear</span> (0.10) |
π* leggyakoribb: <span style='color:#00d2ff'>bull</span> (28%)</code></p>
<ul>
<li><b>Aktuális</b> — jelenlegi állapot neve (kék).</li>
<li><b>Self-loop</b> — aktuális állapot stabilitása (zöld/sárga/piros):
zöld = stabil trend, piros = instabil.</li>
<li><b>Domináns átmenet</b> — a legnagyobb off-diagonal A[i,j] (azaz a
legvalószínűbb átmenet, ha a modell változtatna).</li>
<li><b>π* leggyakoribb</b> — az állapot, ami a stacionáriusban a
legnagyobb valószínűségű (hosszú távon ez lenne a leggyakoribb).</li>
</ul>

<h3 style="color:#00ff88;">7. KL-divergencia vizualizációja</h3>
<p>A Tab 3-on a KL-divergencia egyetlen szám. A Tab 4 alsó plot-ján ez
<b>vizuálisan látható</b>: a kék szaggatott vonal (γ_t) és az oszlopok (π*)
közötti eltérés a KL:</p>
<ul>
<li><b>Kék vonal követi az oszlopokat</b> = KL alacsony — normális
helyzet, ahol a posteriornak kellene lennie.</li>
<li><b>Kék vonal egy oszlopra koncentrálódik</b> = KL magas — a rendszer
egy állapothoz "ragadt", ami ritka hosszú távon (pl. erős trend).</li>
<li><b>Kék vonal szétkenődött</b> (minden állapotban alacsony) = entrópia
magas — bizonytalan rezsim.</li>
</ul>

<h3 style="color:#00ff88;">8. Ritka átmenetek — manipulációs gyanú</h3>
<p>A Sankey-n a <b>vékony, halvány vonalak</b> a ritka átmenetek (A[i,j]
alacsony). Ha a Timeline (Tab 2) mutat egy ilyen ritka átmenetet, az
<b>manipulációs gyanút</b> jelent — a modell ritkán várta ezt az
átmenetet, tehát valami szokatlan történt.</p>
<ul>
<li><b>Klasszikus ritka átmenet:</b> bear → bull (vagy fordítva) — a
trend hirtelen megfordult. Ritka esetekben ez valódi trendforduló,
gyakran manipuláció.</li>
<li><b>"Domináns átmenet"</b> az info label-ben megmutatja, mi lenne a
legvalószínűbb alternatíva — ha a jelenlegi állapot megszakadna, hova
lépne a modell.</li>
</ul>

<h3 style="color:#00ff88;">9. Kereskedési értelmezés — konkrét szcenáriók</h3>
<table border="1" cellpadding="5" style="border-collapse:collapse;font-size:12px;">
<tr style="background:#222;color:#fff;"><th>Mintázat a Sankey-n</th><th>Értelmezés</th><th>Akció</th></tr>
<tr>
<td>Self-loop zöld (&gt;0.85) + γ_t koncentrált egy oszlopra</td>
<td>Stabil, erős trend</td>
<td style="color:#00ff88;">✅ Kereskedhető</td>
</tr>
<tr>
<td>Self-loop sárga (0.60-0.85) + γ_t kissé elkenődött</td>
<td>Közepes trend, változékony</td>
<td style="color:#ffcc00;">⏳ Szűkebb PT/SL</td>
</tr>
<tr>
<td>Self-loop piros (&lt;0.60) + γ_t szétkenődött</td>
<td>Instabil, bizonytalan</td>
<td style="color:#ff4444;">⛔ Kerüld a piacot</td>
</tr>
<tr>
<td>Kék vonal szélső oszlopra koncentrálódott + KL magas</td>
<td>Erős, de szokatlan trend</td>
<td style="color:#ff8800;">⚠ Figyelj a fordulóra</td>
</tr>
<tr>
<td>Vékony piros→zöld vonal + TRAP a Timeline-on</td>
<td>Ritka átmenet + manipuláció</td>
<td style="color:#ff4444;">⛔ Ne kövess trendet</td>
</tr>
</table>

<h3 style="color:#00ff88;">10. A transmat ritka változása — betanított modell</h3>
<p>A transmat (A mátrix) és a stacionárius (π*) <b>ritkán változnak</b> —
a HMM modell betanított (offline tanult a történelmi adatokon), nem online
tanul. Ez azt jelenti, hogy a Sankey "szerkezet" szinte mindig ugyanaz —
csak a <b>kék vonal (γ_t overlay)</b> mozog oszlopról oszlopra minden
HMM frissítésnél. Ha mégis látsz változást a vonalakban, az modell
re-train történt (újra tanították).</p>

<hr>
<p style="color:#555;font-size:11px;">HMM Viz Panel v1.4 | Scalper Copilot |
Tab 4: Sankey/Gauss (átmenet mátrix + eloszlás) | Részletes kisokos | 2026-10-21</p>"""


    def _params_guide_html(self):
        """Részletes HTML útmutató a Tab 5 (Paraméterek) értelmezéséhez."""
        return """<h2 style="color:#00d2ff;">📊 Tab 5 Kisokos — HMM Paraméterek</h2>

<p>Ez a fül a HMM <b>összes metrikáját</b> valós idejű grafikonon mutatja,
instrument-adaptív küszöbértékekkel. A grafikonok görgethetők (QScrollArea) —
minden plot külön olvasható, nem nyomódnak össze.</p>

<h3 style="color:#00ff88;">1. A négy grafikon</h3>
<table border="1" cellpadding="6" style="border-collapse:collapse;color:#ccc;">
<tr style="background:#222;color:#fff;"><th>Plot</th><th>Metrikák</th><th>Küszöbvonalak</th></tr>
<tr><td>① Anomália Score</td><td>anomaly_score [0,1]</td><td>WARN (sárga), CRIT (piros)</td></tr>
<tr><td>② Kaszkád</td><td>score_ll, score_trans, score_osc</td><td>komponens küszöb (narancs)</td></tr>
<tr><td>③ Forecast</td><td>E[r1], E[r5], TransProb, TrendStr</td><td>nulla vonal</td></tr>
<tr><td>④ Tartósság</td><td>duration, volatility, alt_state_prob</td><td>csapda küszöb 0.300</td></tr>
</table>

<h3 style="color:#00ff88;">2. Adaptív küszöbök — hogyan működnek?</h3>
<p>A küszöbértékek <b>nem hardkódoltak</b> — instrument-adaptívak:</p>
<ul>
<li><b>Detector baseline:</b> a HMM modell betöltésekor kalibrálja a
<code>_calibrate_thresholds()</code> a transmat_-ből:
  <ul>
  <li><b>p_change</b> = Σ π*_i (1 - A_ii) — állapotváltozás valószínűsége/bar</li>
  <li><b>WARN</b> = baseline_score + 0.15, <b>CRIT</b> = baseline + 0.35</li>
  <li>BTCUSD: p_change≈0.16 (stabil) → WARN≈0.25, CRIT≈0.45</li>
  <li>XAUUSD: p_change≈0.30 (choppy) → magasabb küszöbök (kevesebb false+)</li>
  </ul></li>
<li><b>Widget finomítás:</b> a Tab 3 Ent/KL/S widget a rolling buffer
statisztikájából (mean + 1σ = WARN, mean + 2σ = CRIT) finomítja a küszöböt.
Az effektív küszöb = <code>max(detector_baseline, adaptive)</code> — sosem
alacsonyabb a detector baseline-nál.</li>
</ul>

<h3 style="color:#00ff88;">3. KL küszöb — miért volt rossz a fix 0.50?</h3>
<p>A <b>KL = D_KL(γ_t ‖ π*)</b> (normától eltérés) skálája modell-függő:
ha a stacionárius eloszlás koncentrált (egy állapot dominál), a tipikus KL
érték 1-2 is lehet normálisan — a fix 0.50 küszöb <b>mindig alulmaradt</b>.</p>
<p><b>Javítás:</b> a detector most a stacionárius entrópiából (H(π*)) kalibrálja:
<code>KL_WARN ≈ H(π*)</code>, <code>KL_CRIT ≈ H(π*) × 1.5</code>.
BTCUSD-nél H(π*) ≈ 1.3-1.7, tehát KL_WARN ≈ 1.5 — reális!</p>

<h3 style="color:#00ff88;">4. A kaszkád komponensek jelentése</h3>
<ul>
<li><b>LL (log-likelihood):</b> a modell meglepetése — alacsony LL = a jelenlegi
adat nem illik a modellhez (manipuláció gyanú)</li>
<li><b>Trans (átmenet ritkaság):</b> ritka állapotátmenet = szokatlan ugrás
(trendforduló gyanú)</li>
<li><b>Osc (oszcilláció):</b> gyors állapotváltás 10 bar-ban = zaj vagy
manipuláció (ingadozás gyanú)</li>
</ul>
<p>A <b>anomaly_score = w_ll·LL + w_trans·Trans + w_osc·Osc</b>, ahol a súlyok
instrument-adaptívak (BTCUSD: LL=0.40, Trans=0.35, Osc=0.25).</p>

<h3 style="color:#00ff88;">5. Forecast értelmezése</h3>
<ul>
<li><b>E[r1]:</b> várható return 1 bar-ra (zöld=pozitív, piros=negatív)</li>
<li><b>E[r5]:</b> várható return 5 bar-ra (szaggatott)</li>
<li><b>TransProb:</b> P(állapotváltás) — magas = instabil rezsim</li>
<li><b>TrendStr:</b> trend erősség [0,1] a 6 állapot return-skáláján</li>
</ul>

<h3 style="color:#00ff88;">6. Tartósság + csapda gyanú</h3>
<ul>
<li><b>Duration:</b> várható tartózkodási idő az aktuális állapotban (bar)</li>
<li><b>Volatility:</b> állapot-specifikus volatilitás (σ)</li>
<li><b>AltStateProb:</b> 2. legvalószínűbb állapot valószínűsége —
ha > 30% (piros küszöb), <b>csapda gyanú</b> (luring: a modell bizonytalan,
manipuláció esetén gyakori)</li>
</ul>

<h3 style="color:#00ff88;">7. Model paraméter panel (legalul)</h3>
<p>A statikus panel a modell kalibrált paramétereit mutatja:
<b>p_change</b>, <b>súlyok</b> (w_ll/w_trans/w_osc), <b>küszöbök</b> (WARN/CRIT),
<b>state_names</b>. Ezek instrument-specifikusak — BTCUSD és XAUUSD között
eltérnek, mert a pioc dinamikája más.</p>

<hr>
<p style="color:#555;font-size:11px;">HMM Viz Panel v1.5 | Scalper Copilot |
Tab 5: Paraméterek (real-time grafikonok + adaptív küszöbök) | Kisokos | 2026-11-01</p>"""


    def _start_zmq(self):
        """ZMQ SUB thread indítása + status timer."""
        self.zmq_thread = ZMQReceiverThread(port=5557)
        self.zmq_thread.data_received.connect(self.on_data)
        self.zmq_thread.start()
        self.status_timer = QTimer()
        self.status_timer.timeout.connect(self._update_status)
        self.status_timer.start(500)

    def on_data(self, data):
        """ZMQ üzenet érkezett — COALESCING: csak cache-eljük, 50ms múlva dolgozzuk fel.
        Ha több üzenet jön gyorsan (pl. tick burst), csak az utolsót dolgozzuk fel.
        Ez csökkenti a UI thread terhelését és elkerüli a timer kiéheztetést."""
        self._last_data = data
        self._tick_count += 1
        self._pending_data = data
        if not self._coalesce_timer.isActive():
            self._coalesce_timer.start(50)

    def _process_data(self):
        """Debounce után valódi feldolgozás — az összes widget frissítése.
        Dirty flag: ha a hmm_score + hmm_state signature nem változott, skip."""
        if self._pending_data is None:
            return
        data = self._pending_data
        self._pending_data = None  # feldolgozva

        # === HOLD-MODE CACHE: hold last real HMM values until next prediction ===
        # A bridge prediction=None tick-eknél hmm_state=-1-et küld (build_msg else ág).
        # A panel MEG TARTJA az utolsó valódi HMM értékeket a következő predikcióig —
        # így a kördiagram + dq/dt vektor nem villog (nem esik üresre mind 50. tick-nél).
        # Detektálás: hmm_state==-1 AND hmm_dq_speed==0.0 → "no prediction" tick
        raw_hmm_state = data.get('hmm_state', -1)
        if raw_hmm_state == -1 and self._last_hmm is not None:
            # HOLD: cache-elt HMM értékek → data dict felülírása (folytonos élő megjelenítés)
            data.update(self._last_hmm)
        elif raw_hmm_state != -1:
            # VALÓDI HMM predikció: cache frissítése
            self._last_hmm = {k: v for k, v in data.items() if k.startswith('hmm_')}

        # is_no_pred CSAK akkor True, ha még egyáltalán nincs HMM adat sem a tickből, sem a cache-ből
        is_no_pred = (data.get('hmm_state', -1) == -1) and (self._last_hmm is None)

        # === DINAMIKUS STATE MAPPING: bridge state_order → widget STATE_ORDER ===
        # A widgetek hardkódolt STATE_ORDER=[5,1,4,0,3,2]-t használtak (csak XAUUSD-ra jó).
        # A bridge most továbbítja a model saját state_order-jét — frissítjük a modul-szintű
        # konstansokat, hogy a _viterbi_to_rang() és widgetek a HELYES mapping-et használják.
        so = data.get('hmm_state_order')
        sn = data.get('hmm_state_names')
        if so and sn and len(so) >= 2 and len(sn) == len(so):
            import hmm_viz_widgets as _hw
            if list(_hw.STATE_ORDER) != list(so) or list(_hw.STATE_NAMES) != list(sn):
                _hw.configure_states(so, sn)
                for w_name in ('posterior_widget', 'timeline_widget', 'sankey_widget'):
                    if hasattr(self, w_name) and hasattr(getattr(self, w_name), 'sync_state_config'):
                        getattr(self, w_name).sync_state_config()

        # State label frissítése (emoji + szín a szint alapján)
        state_name = data.get('hmm_state_name', '---')
        hmm_level = data.get('hmm_level', 'normal')
        level_emoji = {'normal': '🟢', 'warning': '🟡', 'critical': '🔴'}.get(hmm_level, '⚪')
        state_col = {'normal': '#00ff88', 'warning': '#ffcc00', 'critical': '#ff4444'}.get(
            hmm_level, '#888888')
        self.state_label.setText(f"{level_emoji} {state_name}")
        self.state_label.setStyleSheet(
            f"color: {state_col}; font-size: 14px; font-weight: bold; padding: 6px 10px; "
            f"background-color: #1a1a1a; border: 1px solid {state_col}; border-radius: 4px;")

        # dq/dt label frissítése (folyamat irány — preattentív színkódolás)
        dq_speed = data.get('hmm_dq_speed', 0.0)
        is_b = data.get('hmm_is_building', False)
        is_d = data.get('hmm_is_dissolving', False)
        is_i = data.get('hmm_is_interrupted', False)
        dq_col = '#ffcc00' if dq_speed > 0.15 else '#66ccff'
        build_txt = '<span style="color:#00ff88">⬆</span>' if is_b else '<span style="color:#555">⬆</span>'
        diss_txt = '<span style="color:#ff8800">⬇</span>' if is_d else '<span style="color:#555">⬇</span>'
        if is_i:
            int_txt = '<span style="color:#ff0000;font-weight:bold">⚠TRAP</span>'
        else:
            int_txt = '<span style="color:#555">·</span>'
        self.dq_label.setText(
            f"dq:<span style='color:{dq_col}'>{dq_speed:.3f}</span> "
            f"{build_txt} {diss_txt} {int_txt}")

        # === HMM RICH LABEL frissítése (4-soros, a HUD hmm_rich_label mintájára) ===
        hmm_state = data.get('hmm_state_name', '---')
        hmm_alt = data.get('hmm_alt_name', '---')
        hmm_alt_p = data.get('hmm_alt_prob', 0.0)
        hmm_r1 = data.get('hmm_ret_1', 0.0)
        hmm_r5 = data.get('hmm_ret_5', 0.0)
        hmm_dur = data.get('hmm_duration', 0.0)
        hmm_rare = data.get('hmm_rare_trans', False)
        hmm_H = data.get('hmm_entropy_norm', 0.0)
        hmm_kl = data.get('hmm_kl', 0.0)
        hmm_s = data.get('hmm_surprise', 0.0)
        hmm_vol = data.get('hmm_vol', 0.0)
        rare_col = '#ff4444' if hmm_rare else '#66ccff'
        alt_col = '#ff8800' if hmm_alt_p > 0.30 else '#66ccff'
        # Adaptív küszöbök (instrument-adaptív — detector-ból jön ZMQ-n, nem hardkódott)
        kl_warn = data.get('hmm_kl_warning', 1.0)
        s_warn = data.get('hmm_s_warning', 0.5)
        h_warn = data.get('hmm_h_warning', 0.70)
        H_col = '#ffcc00' if hmm_H > h_warn else '#66ccff'
        kl_col = '#ff4444' if hmm_kl > kl_warn else '#66ccff'
        s_col = '#ff4444' if hmm_s > s_warn else '#66ccff'
        vol_col = '#ff8800' if hmm_vol > 1.5 else '#66ccff'
        r1_col = '#00ff88' if hmm_r1 > 0 else '#ff4444' if hmm_r1 < 0 else '#66ccff'
        r5_col = '#00ff88' if hmm_r5 > 0 else '#ff4444' if hmm_r5 < 0 else '#66ccff'
        self.hmm_rich_label.setText(
            f"HMM Rich: {hmm_state} | "
            f"alt:<span style='color:{alt_col}'>{hmm_alt} {hmm_alt_p*100:.0f}%</span><br>"
            f"E[r1]:<span style='color:{r1_col}'>{hmm_r1:+.3f}</span> "
            f"E[r5]:<span style='color:{r5_col}'>{hmm_r5:+.3f}</span> | "
            f"dur:{hmm_dur:.1f} | "
            f"rare:<span style='color:{rare_col}'>{'Y' if hmm_rare else 'N'}</span><br>"
            f"H:<span style='color:{H_col}'>{hmm_H:.2f}</span> "
            f"KL:<span style='color:{kl_col}'>{hmm_kl:.2f}</span> "
            f"S:<span style='color:{s_col}'>{hmm_s:.2f}</span> | "
            f"vol:<span style='color:{vol_col}'>{hmm_vol:.2f}&sigma;</span><br>"
            f"dq:<span style='color:{dq_col}'>{dq_speed:.3f}</span> "
            f"{build_txt} {diss_txt} {int_txt}")

        # PosteriorCircleWidget frissítése (Tab 1) — a kördiagram + dq/dt vektor
        if hasattr(self, 'posterior_widget'):
            gamma = data.get('hmm_posterior', [])
            dq_dir = data.get('hmm_dq_dir', [])
            curr_state = data.get('hmm_state', -1)
            state_conf = data.get('hmm_confidence', 0.0)
            state_name = data.get('hmm_state_name', '---')
            self.posterior_widget.set_data(
                gamma=gamma, dq_speed=dq_speed, dq_direction=dq_dir,
                curr_state=curr_state, curr_state_name=state_name,
                state_confidence=state_conf,
                is_interrupted=is_i, is_building=is_b, is_dissolving=is_d)

        # === ÚJ HMM PREDICIÓ DETEKTÁLÁSA (Idősor görbékhez) ===
        hmm_seq = data.get('hmm_seq', None)
        curr_ts = data.get('ts') or data.get('timestamp')
        if hmm_seq is not None and hmm_seq > 0:
            is_new_hmm = (hmm_seq != self._last_hmm_seq)
            if is_new_hmm:
                self._last_hmm_seq = hmm_seq
        else:
            sig_bar = (data.get('hmm_state'), data.get('hmm_ll'), curr_ts)
            is_new_hmm = (sig_bar != self._last_hmm_sig)
            if is_new_hmm:
                self._last_hmm_sig = sig_bar

        # Gördülő görbék (Tab 2, Tab 3, Tab 5): új HMM állapotnál VAGY legalább másodpercenként 1 pont
        # Így a diagramok valós időben, élőben haladnak a tickekkel és nem fagynak be
        now = time.time()
        should_append = is_new_hmm or (now - getattr(self, '_last_chart_append_ts', 0) >= 1.0)
        if should_append:
            self._last_chart_append_ts = now

        # EntropyKLWidget frissítése (Tab 3)
        if should_append and not is_no_pred and hasattr(self, 'entropy_widget'):
            H = data.get('hmm_entropy_norm', 0.0)
            KL = data.get('hmm_kl', 0.0)
            S = data.get('hmm_surprise', 0.0)
            score_ll = data.get('hmm_score_ll', 0.0)
            score_trans = data.get('hmm_score_trans', 0.0)
            score_osc = data.get('hmm_score_osc', 0.0)
            anomaly_score = data.get('hmm_score', 0.0)
            anomaly_level = data.get('hmm_level', 'normal')
            h_ll = float(data.get('hmm_ll', -160.0))
            ll_q = max(0.05, min(1.0, (h_ll - (-650.0)) / ((-100.0) - (-650.0))))
            tr_p = float(data.get('hmm_transition_prob', 0.90))
            osc_s = max(0.05, 1.0 - float(score_osc))
            self.entropy_widget.set_data(
                H=H, KL=KL, S=S,
                score_ll=score_ll, score_trans=score_trans, score_osc=score_osc,
                anomaly_score=anomaly_score, anomaly_level=anomaly_level,
                kl_warning=data.get('hmm_kl_warning', None),
                kl_critical=data.get('hmm_kl_critical', None),
                s_warning=data.get('hmm_s_warning', None),
                s_critical=data.get('hmm_s_critical', None),
                h_warning=data.get('hmm_h_warning', None),
                ll_quality=ll_q,
                trans_prob=tr_p,
                osc_smooth=osc_s)

        # TimelineWidget frissítése (Tab 2)
        if should_append and not is_no_pred and hasattr(self, 'timeline_widget'):
            curr_state = data.get('hmm_state', -1)
            state_conf = data.get('hmm_confidence', 0.0)
            self.timeline_widget.set_data(
                curr_state=curr_state, state_conf=state_conf, dq_speed=dq_speed,
                is_building=is_b, is_dissolving=is_d, is_interrupted=is_i)

        # SankeyWidget frissítése (Tab 4)
        if not is_no_pred and hasattr(self, 'sankey_widget'):
            transmat = data.get('hmm_transmat', [])
            stationary = data.get('hmm_stationary', [])
            posterior = data.get('hmm_posterior', [])
            state_name = data.get('hmm_state_name', '---')
            self.sankey_widget.set_data(
                transmat=transmat, stationary=stationary, posterior=posterior,
                curr_state=curr_state, curr_state_name=state_name)

        # HMMParametersWidget frissítése (Tab 5)
        if not is_no_pred and hasattr(self, 'params_widget'):
            self.params_widget.set_data(
                anomaly_score=data.get('hmm_score', 0.0),
                score_ll=data.get('hmm_score_ll', 0.0),
                score_trans=data.get('hmm_score_trans', 0.0),
                score_osc=data.get('hmm_score_osc', 0.0),
                ret1=data.get('hmm_ret_1', 0.0),
                ret5=data.get('hmm_ret_5', 0.0),
                trans_prob=data.get('hmm_transition_prob', 0.0),
                trend_str=data.get('hmm_trend_str', 0.0),
                trend_dir=data.get('hmm_trend_dir', 0),
                dur=data.get('hmm_duration', 0.0),
                vol=data.get('hmm_vol', 0.0),
                alt_prob=data.get('hmm_alt_prob', 0.0),
                alt_name=data.get('hmm_alt_name', '---'),
                rare=data.get('hmm_rare_trans', False),
                anomaly_type=data.get('hmm_type', 'none'),
                hmm_ll=data.get('hmm_ll', 0.0),
                warn=data.get('hmm_anomaly_warning', None),
                crit=data.get('hmm_anomaly_critical', None),
                w_ll=data.get('hmm_w_ll', None),
                w_trans=data.get('hmm_w_trans', None),
                w_osc=data.get('hmm_w_osc', None),
                p_change=data.get('hmm_p_change', None),
                kl_w=data.get('hmm_kl_warning', None),
                kl_c=data.get('hmm_kl_critical', None),
                s_w=data.get('hmm_s_warning', None),
                s_c=data.get('hmm_s_critical', None),
                h_w=data.get('hmm_h_warning', None),
                state_name=data.get('hmm_state_name', None),
                state_conf=data.get('hmm_confidence', None),
                append_history=should_append)

    def _update_status(self):
        """Info bar frissítése — tick számláló + utolsó frissítés ideje."""
        if self._last_data is None:
            return
        ts = self._last_data.get('ts', '')
        self.title_label.setText(
            f"📡 HMM Viz Panel | tick #{self._tick_count} | utolsó: {ts}")

    def closeEvent(self, event):
        """Ablak bezárása — ZMQ thread + timerek leállítása."""
        self.zmq_thread.stop()
        self.status_timer.stop()
        self._coalesce_timer.stop()
        super().closeEvent(event)


_pending_vis_cmd = None


def _sig_show_handler(signum, frame):
    global _pending_vis_cmd
    _pending_vis_cmd = "show"


def _sig_hide_handler(signum, frame):
    global _pending_vis_cmd
    _pending_vis_cmd = "hide"


def _is_background_mode() -> bool:
    if "--background" in sys.argv:
        return True
    if "--desktop" in sys.argv:
        return False
    prefs_path = "/data/LGBM_copilot/state/launcher_prefs.json"
    try:
        if os.path.exists(prefs_path):
            with open(prefs_path, "r", encoding="utf-8") as f:
                prefs = json.load(f)
            return prefs.get("hmm_mode", "desktop") == "background"
    except Exception:
        pass
    return False


if __name__ == '__main__':
    bg_mode = _is_background_mode()
    qt_args = [a for a in sys.argv if a not in ("--background", "--desktop")]
    app = QApplication(qt_args)
    panel = HMMVizPanel()

    signal.signal(signal.SIGUSR1, _sig_show_handler)
    signal.signal(signal.SIGUSR2, _sig_hide_handler)

    def _poll_vis_signal():
        global _pending_vis_cmd
        cmd = _pending_vis_cmd
        if cmd is None:
            return
        _pending_vis_cmd = None
        if cmd == "show":
            panel.showNormal()
            panel.raise_()
            panel.activateWindow()
            print("[HMM Viz] Ablak megjelenítve az asztalon (SIGUSR1)", flush=True)
        elif cmd == "hide":
            panel.hide()
            print("[HMM Viz] Ablak elrejtve a háttérbe (SIGUSR2)", flush=True)

    _vis_timer = QTimer()
    _vis_timer.timeout.connect(_poll_vis_signal)
    _vis_timer.start(300)

    if bg_mode:
        print("[HMM Viz] Panel indult HÁTTÉR módban (rejtve, SIGUSR1 → megjelenítés)", flush=True)
    else:
        panel.show()
        print("[HMM Viz] Panel indult — külön ablak a HMM vizualizációknak", flush=True)
    sys.exit(app.exec())
