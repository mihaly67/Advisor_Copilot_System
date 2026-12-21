#!/usr/bin/env python3
"""
LGB Viz Panel — Scalper Copilot LGBM Predikció Vizualizációs Ablak

KÜLÖN ABLAK az LGBM predikciók vizualizációjának. Ugyanarra a ZMQ 5557-es
portra hallgat (HUD topic), mint a HUD és a HMM panel.

LAYOUT: QTabWidget — 3 tab, mindegyik pyqtgraph valós idejű grafikon:
  Tab 1 "Normal"   — P(Long) zöld, P(Short) piros, P(Noise) szürke + küszöb
  Tab 2 "Flip"     — P(Long)_Flip, P(Short)_Flip, P(Noise)_Flip + küszöb
  Tab 3 "Overlay"  — Normal vs Flip összehasonlítás

INDÍTÁS: python3 lgb_viz_panel.py
"""
import sys, os, json, time
import zmq
import numpy as np
from collections import deque
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                              QHBoxLayout, QLabel, QTabWidget)
from PyQt6.QtCore import QThread, pyqtSignal, Qt, QTimer
os.environ.setdefault('PYQTGRAPH_QT_LIB', 'PyQt6')   # pyqtgraph → PyQt6 binding
import pyqtgraph as pg

# ─── GPU / OpenGL beállítások (ugyanaz a minta, mint TV chart + HMM panel) ───
# Qt Desktop OpenGL backend: NVIDIA driver-ös GL context (P4000/P2000)
if os.environ.get("HUD_NO_GPU", "0") != "1":
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    os.environ["QT_OPENGL"] = "desktop"
else:
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseSoftwareOpenGL)

# pyqtgraph OpenGL gyorsítás: PlotWidget → QOpenGLWidget (PyOpenGL kell hozzá)
pg.setConfigOption('background', '#0d0d0d')
pg.setConfigOption('foreground', '#ffffff')
pg.setConfigOption('antialias', True)
if os.environ.get("HUD_NO_GPU", "0") != "1":
    pg.setConfigOption('useOpenGL', True)
    pg.setConfigOption('enableExperimental', True)

ZMQ_PORT = 5557
ZMQ_HOST = '127.0.0.1'
RING_SIZE = 500


class ZMQReceiverThread(QThread):
    data_received = pyqtSignal(dict)

    def __init__(self, port=ZMQ_PORT, host=ZMQ_HOST):
        super().__init__()
        self.port = port
        self.host = host
        self.running = True

    def run(self):
        context = zmq.Context()
        socket = context.socket(zmq.SUB)
        socket.setsockopt(zmq.LINGER, 0)
        socket.connect(f"tcp://{self.host}:{self.port}")
        socket.setsockopt_string(zmq.SUBSCRIBE, "HUD")
        socket.setsockopt(zmq.RCVTIMEO, 1000)
        print(f"[LGB Viz ZMQ] SUB → tcp://{self.host}:{self.port}", flush=True)
        self.msleep(500)
        while self.running:
            latest = None
            while True:
                try:
                    msg = socket.recv_string(flags=zmq.NOBLOCK)
                    if msg.startswith("HUD "):
                        latest = json.loads(msg[4:])
                except zmq.Again:
                    break
                except Exception as e:
                    print(f"[LGB Viz ZMQ] Hiba: {e}", flush=True)
                    break
            if latest is not None:
                self.data_received.emit(latest)
            self.msleep(10)

    def stop(self):
        self.running = False
        self.wait()


class LGBVizPanel(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Jules Scalper — LGBM Viz Panel")
        self.resize(1000, 700)
        self.setStyleSheet("background-color: #0d0d0d; color: #ffffff;")
        self._tick_count = 0
        self._last_pred = None

        self._p_long = deque(maxlen=RING_SIZE)
        self._p_short = deque(maxlen=RING_SIZE)
        self._p_noise = deque(maxlen=RING_SIZE)
        self._p_long_f = deque(maxlen=RING_SIZE)
        self._p_short_f = deque(maxlen=RING_SIZE)
        self._p_noise_f = deque(maxlen=RING_SIZE)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(2)

        self._build_info_bar(layout)
        self._build_tabs(layout)
        self._start_zmq()

    def _build_info_bar(self, layout):
        info = QHBoxLayout()
        self.title_label = QLabel("⏳ LGBM Viz Panel — várakozás ZMQ (port 5557)...")
        self.title_label.setTextFormat(Qt.TextFormat.RichText)
        self.title_label.setStyleSheet(
            "color: #fff; font-size: 16px; font-weight: bold; padding: 4px 10px; "
            "background-color: #0a0a0a; border: 1px solid #2962ff; border-radius: 4px;")
        info.addWidget(self.title_label, stretch=3)

        self.signal_label = QLabel("Signal: ---")
        self.signal_label.setTextFormat(Qt.TextFormat.RichText)
        self.signal_label.setStyleSheet(
            "color: #888; font-size: 14px; font-weight: bold; padding: 3px 10px; "
            "background-color: #0a0a0a; border: 1px solid #333; border-radius: 4px;")
        info.addWidget(self.signal_label, stretch=2)

        self.regime_label = QLabel("Regime: ---")
        self.regime_label.setTextFormat(Qt.TextFormat.RichText)
        self.regime_label.setStyleSheet(
            "color: #888; font-size: 14px; font-weight: bold; padding: 3px 10px; "
            "background-color: #0a0a0a; border: 1px solid #333; border-radius: 4px;")
        info.addWidget(self.regime_label, stretch=1)
        layout.addLayout(info)

    def _build_tabs(self, layout):
        self.tabs = QTabWidget()
        self.tabs.setStyleSheet("""
            QTabWidget::pane { border: 1px solid #333; background-color: #0d0d0d; }
            QTabBar::tab { background-color: #1a1a1a; color: #aaa; padding: 8px 16px;
                            border: 1px solid #333; border-bottom: none; }
            QTabBar::tab:selected { background-color: #2a2a4a; color: #00d2ff; font-weight: bold; }
        """)
        self._build_normal_tab()
        self._build_flip_tab()
        self._build_overlay_tab()
        layout.addWidget(self.tabs)

    def _make_plot(self, title):
        plot = pg.PlotWidget()
        plot.setBackground('#0d0d0d')
        plot.setTitle(f"<span style='color:#00d2ff;font-size:14px;font-weight:bold'>{title}</span>")
        plot.setLabel('left', 'Valószínűség')
        plot.setLabel('bottom', 'Tick')
        plot.showGrid(x=True, y=True, alpha=0.15)
        plot.setYRange(0.420, 0.500)
        plot.getAxis('left').setPen('#444')
        plot.getAxis('bottom').setPen('#444')
        # Küszöb vonal 0.45
        thr = pg.InfiniteLine(pos=0.45, angle=0, pen=pg.mkPen('#ffcc00', width=1, style=Qt.PenStyle.DashLine))
        plot.addItem(thr)
        # Semleges vonal 0.470 (közép a tartományon belül)
        mid = pg.InfiniteLine(pos=0.470, angle=0, pen=pg.mkPen('#333', width=1, style=Qt.PenStyle.DotLine))
        plot.addItem(mid)
        return plot

    def _build_normal_tab(self):
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(0, 0, 0, 0)
        self.normal_plot = self._make_plot("NORMAL — P(Long) P(Short) P(Noise)")
        self.n_long_curve = self.normal_plot.plot(pen=pg.mkPen('#00ff00', width=2), name='P(Long)')
        self.n_short_curve = self.normal_plot.plot(pen=pg.mkPen('#ff4444', width=2), name='P(Short)')
        self.n_noise_curve = self.normal_plot.plot(pen=pg.mkPen('#888888', width=1), name='P(Noise)')
        lay.addWidget(self.normal_plot)
        self.tabs.addTab(tab, "📊 Normal")

    def _build_flip_tab(self):
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(0, 0, 0, 0)
        self.flip_plot = self._make_plot("FLIP — P(Long)_F P(Short)_F P(Noise)_F")
        self.f_long_curve = self.flip_plot.plot(pen=pg.mkPen('#00ff00', width=2), name='P(Long)_F')
        self.f_short_curve = self.flip_plot.plot(pen=pg.mkPen('#ff4444', width=2), name='P(Short)_F')
        self.f_noise_curve = self.flip_plot.plot(pen=pg.mkPen('#888888', width=1), name='P(Noise)_F')
        lay.addWidget(self.flip_plot)
        self.tabs.addTab(tab, "🔄 Flip")

    def _build_overlay_tab(self):
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(0, 0, 0, 0)
        self.overlay_plot = self._make_plot("OVERLAY — Normal (vastag) vs Flip (vékony)")
        self.o_long_n = self.overlay_plot.plot(pen=pg.mkPen('#00ff00', width=2), name='P(Long) N')
        self.o_long_f = self.overlay_plot.plot(pen=pg.mkPen('#00ff00', width=1), name='P(Long) F')
        self.o_short_n = self.overlay_plot.plot(pen=pg.mkPen('#ff4444', width=2), name='P(Short) N')
        self.o_short_f = self.overlay_plot.plot(pen=pg.mkPen('#ff4444', width=1), name='P(Short) F')
        lay.addWidget(self.overlay_plot)
        self.tabs.addTab(tab, "🔀 Overlay")

    def _start_zmq(self):
        self.zmq_thread = ZMQReceiverThread()
        self.zmq_thread.data_received.connect(self.on_data)
        self.zmq_thread.start()
        QTimer.singleShot(5000, self._check_zmq)

    def _check_zmq(self):
        if self._tick_count == 0:
            self.title_label.setText("⚠️ Nincs ZMQ adat 5s óta — fut a bridge?")

    def on_data(self, data):
        """ZMQ tick handler — minden tick-nél appendál + gördülő ablak frissítés."""
        self._tick_count += 1

        # === Predikció cache (HOLD mode) ===
        raw_pL = float(data.get('p_long', 0.0))
        raw_pS = float(data.get('p_short', 0.0))
        is_no_pred = (raw_pL == 0.0 and raw_pS == 0.0)
        if is_no_pred and self._last_pred is not None:
            data.update(self._last_pred)
        elif not is_no_pred:
            self._last_pred = {
                'p_long': raw_pL, 'p_short': raw_pS,
                'p_noise': float(data.get('p_noise', 0.0)),
                'p_long_flip': float(data.get('p_long_flip', 0.0)),
                'p_short_flip': float(data.get('p_short_flip', 0.0)),
                'p_noise_flip': float(data.get('p_noise_flip', 0.0)),
            }

        # Értékek kinyerése (HOLD mode miatt lehet cached)
        pL = float(data.get('p_long', 0.0))
        pS = float(data.get('p_short', 0.0))
        pN = float(data.get('p_noise', 0.0))
        pLf = float(data.get('p_long_flip', 0.0))
        pSf = float(data.get('p_short_flip', 0.0))
        pNf = float(data.get('p_noise_flip', 0.0))
        sig = int(data.get('signal', 0))
        sig_f = int(data.get('signal_flip', 0))

        # MINDEN tick-nél appendálunk — gördülő ablak (deque maxlen eldobja a régit)
        self._p_long.append(pL)
        self._p_short.append(pS)
        self._p_noise.append(pN)
        self._p_long_f.append(pLf)
        self._p_short_f.append(pSf)
        self._p_noise_f.append(pNf)
        self._refresh_curves(sig, sig_f)

        # === Info bar frissítése (minden tick) ===
        price = float(data.get('price', 0.0))
        regime = data.get('regime', 'neutral')
        hurst = float(data.get('hurst', 0.5))
        trend_str = float(data.get('trend_str', 0.0))
        sig_txt = 'BUY' if sig == 1 else ('SELL' if sig == -1 else '---')
        sigf_txt = 'BUY' if sig_f == 1 else ('SELL' if sig_f == -1 else '---')
        sig_col = '#00ff00' if sig == 1 else ('#ff4444' if sig == -1 else '#888')
        sigf_col = '#00ff00' if sig_f == 1 else ('#ff4444' if sig_f == -1 else '#888')
        regime_col = '#ffcc00' if regime != 'neutral' else '#888'
        sym = data.get('symbol', '---')
        self.title_label.setText(
            f"<span style='color:#2962ff'>█</span> "
            f"<span style='color:#00d2ff;font-size:18px'>{sym}</span> "
            f"<span style='color:#fff;font-size:18px'>{price:.2f}</span> "
            f"<span style='color:#666;font-size:13px'>t:{self._tick_count}</span>")
        self.signal_label.setText(
            f"<span style='color:#666'>N:</span> "
            f"<span style='color:{sig_col};font-weight:bold'>{sig_txt}</span> "
            f"<span style='color:#666'>L:{pL:.2f} S:{pS:.2f}</span> "
            f"<span style='color:#666'>| F:</span> "
            f"<span style='color:{sigf_col};font-weight:bold'>{sigf_txt}</span> "
            f"<span style='color:#666'>L:{pLf:.2f} S:{pSf:.2f}</span>")
        self.regime_label.setText(
            f"<span style='color:{regime_col}'>{regime}</span> "
            f"<span style='color:#666'>| H:{hurst:.2f} TS:{trend_str:.1f}</span>")

    def _refresh_curves(self, sig=0, sig_f=0):
        """Görbék újrarajzolása — fix gördülő ablak, új adat jobbról, régi balra fut ki."""
        n = len(self._p_long)
        if n == 0:
            return
        # X tengely MINDIG 0..n-1 — amikor a deque eléri a maxot, a régi adat
        # kiesik (index 0 elhagyja az ablakot), új adat lép be a jobb oldalon (n-1)
        x = list(range(n))
        self.n_long_curve.setData(x, list(self._p_long))
        self.n_short_curve.setData(x, list(self._p_short))
        self.n_noise_curve.setData(x, list(self._p_noise))
        self.f_long_curve.setData(x, list(self._p_long_f))
        self.f_short_curve.setData(x, list(self._p_short_f))
        self.f_noise_curve.setData(x, list(self._p_noise_f))
        self.o_long_n.setData(x, list(self._p_long))
        self.o_long_f.setData(x, list(self._p_long_f))
        self.o_short_n.setData(x, list(self._p_short))
        self.o_short_f.setData(x, list(self._p_short_f))
        # Fix gördülő ablak + 15% üres tér jobb oldalon (adat balra toltva)
        x_max = RING_SIZE if n >= RING_SIZE else max(1, n)
        x_max_offset = x_max * 1.15
        for plot in (self.normal_plot, self.flip_plot, self.overlay_plot):
            plot.setXRange(0, x_max_offset, padding=0)

    def closeEvent(self, event):
        self.zmq_thread.stop()
        event.accept()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    panel = LGBVizPanel()
    panel.show()
    sys.exit(app.exec())
