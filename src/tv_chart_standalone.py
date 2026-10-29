#!/usr/bin/env python3
"""
TV Chart Standalone — önálló chart MT5 élő adatokból (ZMQ SUB 5557)
================================================================
Cél: a HUD ablakméretezési probléma izolálása és diagnosztizálása.

Architektúra:
  [MT5 EA] → [Bridge (TCP 5556 → ZMQ PUB 5557)] → [tv_chart_standalone.py (ZMQ SUB)]

Különbség a dual_hud_v6.py vs ez:
  - 1 fő chart (candlestick) — nincs subchart, nincs HMM, nincs DOM, nincs FLIP
  - scrollToRealTime() AZONNAL a history betöltés után (NE várj tick-re!)
  - SOHA: fit() / fitContent() (felülírná a barSpacing-ot!)
  - Fix barSpacing=8 JS injection EGYSZER az init-nél
  - ResizeObserver: instanceof Lib.Handler (javított — nem 'chart_' prefix)
  - Élő resize diagnosztika: barSpacing, visibleLogicalRange, widget/win/container méret

Használat:
  python3 tv_chart_standalone.py
  HUD_NO_GPU=1 python3 tv_chart_standalone.py   # software render (RDP/VNC)
"""
import sys, os, json, time
import asyncio
import threading
import websockets
import zmq
import pandas as pd
from datetime import datetime, timedelta, timezone

# ─── QtWebEngine GPU beállítások ───
# HUD_NO_GPU=1: SOFTWARE RENDER (GPU kikapcsolva, de software rasterizer BEKAPCSOLVA)
# MEGJEGYZÉS: korábban --disable-software-rasterizer is itt volt — az azonnali
# Zygote halálhoz vezetett (nincs GPU ÉS nincs software rasterizer = nincs
# renderelés = "Failed to send GetTerminationStatus message to zygote").
# MOST: csak --disable-gpu, a software compositing életben marad → stabil.
if os.environ.get("HUD_NO_GPU", "0") == "1":
    os.environ["QTWEBENGINE_DISABLE_GPU"] = "1"
    os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = (
        "--disable-gpu "
        "--disable-gpu-compositing "
        "--disable-software-rasterizer=false "
        "--in-process-gpu"
    )
    sys.argv.append("--disable-gpu")
else:
    os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = "--enable-gpu --ignore-gpu-blocklist --enable-native-gpu-memory-buffers"
sys.argv.append("--no-sandbox")

from PyQt5.QtWidgets import (QApplication, QMainWindow, QVBoxLayout,
                              QWidget, QHBoxLayout, QLabel, QPushButton)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QShortcut
from PyQt5.QtWebEngineWidgets import QWebEngineView
from lightweight_charts.widgets import QtChart

# ─── KONFIG ───
HISTORY_INIT_PATH = '/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/history_init.csv'
MT5_TZ_OFFSET = 1
DEBUG_LOG_PATH = '/tmp/tv_chart_debug.log'
ZMQ_PORT = 5557
ZMQ_HOST = '127.0.0.1'
# WebSocket hybrid: a per-tick runJavaScript IPC (~5,500/23p → Zygote crash)
# helyett a Chromium JS saját kontextusában nyit WebSocket-et, és a JS
# event loop frissíti a chartot — ZERO Python→Chromium IPC tick-enként.
WS_HOST = '127.0.0.1'
WS_PORT = int(os.environ.get('TV_WS_PORT', '8765'))


class ZMQReceiverThread(QThread):
    """ZMQ SUB thread — hallgat a bridge PUB 5557-es portjára.
    Drop intermediate ticks: csak a legutolsót küldi tovább.
    """
    data_received = pyqtSignal(dict)

    def __init__(self, port=ZMQ_PORT, host=ZMQ_HOST):
        super().__init__()
        self.port = port
        self.host = host
        self.running = True
        self.last_msg_ts = 0.0  # utolsó üzenet ideje (watchdog-diagnosztikához)
        # XAUUSD tick throttle: max 1 emit / throttle_s. A bridge minden
        # tick-ben elküldi a teljes M1 OHLC-t → köztes tick-ek eldobása
        # biztonságos (a következő feldolgozott tick friss OHLC-t hoz).
        # BTCUSD: ritka tick → nincs throttle. XAUUSD: sűrű tick (~10/s)
        # → 0.25s (4 emit/s) elég a vizuális frissítéshez, JS stabil.
        self._throttle_s = float(os.environ.get('TV_CHART_THROTTLE', '0.25'))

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
        print(f"[TV-Chart ZMQ] SUB csatlakozva → tcp://{self.host}:{self.port}", flush=True)
        self.msleep(500)
        last_emit = 0.0  # throttle: utolsó emit ideje
        while self.running:
            latest = None
            try:
                while True:
                    try:
                        msg = socket.recv_string(flags=zmq.NOBLOCK)
                        latest = msg
                    except zmq.Again:
                        break
            except Exception:
                pass
            if latest:
                self.last_msg_ts = time.time()  # watchdog számára (üzenet érkezett)
                now = time.time()
                if (now - last_emit) >= self._throttle_s:
                    try:
                        payload = latest[4:] if latest.startswith("HUD ") else latest
                        data = json.loads(payload)
                        self.data_received.emit(data)
                        last_emit = now
                    except (json.JSONDecodeError, ValueError) as e:
                        print(f"[TV-Chart ZMQ] JSON hiba: {e}", flush=True)
                # else: throttle drop — XAUUSD ~10 tick/s, max 4 emit/s elég
                # a vizuális frissítéshez. A bridge teljes M1 OHLC-t küld →
                # dropolt tick-ek nem veszítnek adatot. JS motor stabil marad.
            else:
                self.msleep(50)

    def stop(self):
        self.running = False
        self.wait(2000)


class WSBridgeThread:
    """WebSocket híd — ZMQ SUB 5557 → WS 8765 push böngészőbe.

    EZ A ZYGOTE CRASH VÉGSŐ FIXE. A per-tick runJavaScript IPC
    (~5,500/23p → Chromium heap → halál) helyett a Chromium JS saját
    kontextusában nyit WebSocket-et (böngésző natív hálózat, NEM IPC),
    és a JS event loop frissíti a chartot — ZERO Python→Chromium IPC
    tick-enként.

    Architektúra:
      [MT5 EA] → [Bridge (PUB 5557)] → ┬─ ZMQReceiverThread (Qt label + M1 cache)
                                       └─ WSBridgeThread (WS 8765 → JS chart)

    Független ZMQ SUB (nem osztozik a ZMQReceiverThread-tel):
      - A bridge PUB 5557-en, több SUB OK (ZMQ PUB/SUB N:1)
      - Timestamp konverzió: 'YYYY-MM-DD HH:MM:SS' → Unix epoch másodperc
        (konzisztens a lightweight_charts _single_datetime_format logikával)
      - Broadcast: csak új tick (epoch változás detektálás), ~33fps push limit

    Nem QThread — asyncio saját event loop-ot akar. Daemon threading.Thread.
    """
    def __init__(self, ws_port=WS_PORT, ws_host=WS_HOST,
                 zmq_port=ZMQ_PORT, zmq_host=ZMQ_HOST):
        self.ws_port = ws_port
        self.ws_host = ws_host
        self.zmq_port = zmq_port
        self.zmq_host = zmq_host
        self.running = True
        self.latest_data = {}
        self.connected_clients = set()
        self._thread = None
        self._loop = None

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self.running = False
        if self._loop is not None:
            try:
                self._loop.call_soon_threadsafe(self._loop.stop)
            except Exception:
                pass

    @staticmethod
    def _convert_timestamp(ts_raw):
        """Bridge timestamp (string vagy szám) → Unix epoch MÁSODPERCBEN.

        KONZISZTENS a lightweight_charts _single_datetime_format logikával
        (pd.to_datetime(str).timestamp()), így a JS series.update({time:
        epoch_sec}) pontosan ugyanazt a time-ot látja, mint a history setData().
        """
        if isinstance(ts_raw, (int, float)):
            return int(ts_raw)
        if isinstance(ts_raw, str):
            try:
                dt = datetime.strptime(ts_raw, '%Y-%m-%d %H:%M:%S')
                return int(dt.timestamp())
            except ValueError:
                pass
        return int(time.time())

    def _zmq_listener(self):
        """ZMQ SUB thread — hallgat a bridge PUB 5557-en (topic=HUD)."""
        context = zmq.Context()
        context.setsockopt(zmq.RECONNECT_IVL, 1000)
        context.setsockopt(zmq.RECONNECT_IVL_MAX, 5000)
        socket = context.socket(zmq.SUB)
        socket.setsockopt(zmq.RECONNECT_IVL, 1000)
        socket.setsockopt(zmq.RECONNECT_IVL_MAX, 5000)
        socket.setsockopt(zmq.LINGER, 0)
        socket.connect(f"tcp://{self.zmq_host}:{self.zmq_port}")
        socket.setsockopt_string(zmq.SUBSCRIBE, "HUD")
        socket.setsockopt(zmq.RCVTIMEO, 1000)
        print(f"[WS-Bridge ZMQ] SUB → tcp://{self.zmq_host}:{self.zmq_port}", flush=True)
        time.sleep(0.5)
        while self.running:
            latest = None
            try:
                while True:
                    try:
                        msg = socket.recv_string(flags=zmq.NOBLOCK)
                        latest = msg
                    except zmq.Again:
                        break
            except Exception:
                pass
            if latest:
                try:
                    payload = latest[4:] if latest.startswith("HUD ") else latest
                    data = json.loads(payload)
                    ts_raw = data.get('timestamp') or data.get('ts')
                    if ts_raw:
                        data['timestamp_epoch'] = self._convert_timestamp(ts_raw)
                    self.latest_data = data
                except (json.JSONDecodeError, ValueError) as e:
                    print(f"[WS-Bridge ZMQ] JSON hiba: {e}", flush=True)
            else:
                time.sleep(0.05)

    async def _ws_handler(self, websocket):
        """WebSocket handler — küldi az élő tick-eket a frontend-nek."""
        print(f"[WS-Bridge] Új WS kliens csatlakozott", flush=True)
        self.connected_clients.add(websocket)
        try:
            last_sent_epoch = 0
            while self.running:
                if self.latest_data and 'timestamp_epoch' in self.latest_data:
                    ts_epoch = self.latest_data['timestamp_epoch']
                    if ts_epoch != last_sent_epoch:
                        payload = json.dumps({"type": "update", "data": self.latest_data})
                        await websocket.send(payload)
                        last_sent_epoch = ts_epoch
                await asyncio.sleep(0.03)  # ~33fps
        except websockets.ConnectionClosed:
            print("[WS-Bridge] WS kliens lecsatlakozott", flush=True)
        except Exception as e:
            print(f"[WS-Bridge] WS hiba: {e}", flush=True)
        finally:
            self.connected_clients.discard(websocket)

    def _run(self):
        """Fő thread — ZMQ listener (sub-thread) + asyncio WS szerver."""
        zmq_t = threading.Thread(target=self._zmq_listener, daemon=True)
        zmq_t.start()
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        print(f"[WS-Bridge] WS szerver: ws://{self.ws_host}:{self.ws_port}", flush=True)

        async def serve():
            async with websockets.serve(self._ws_handler, self.ws_host, self.ws_port):
                await asyncio.Future()

        try:
            self._loop.run_until_complete(serve())
        except Exception as e:
            print(f"[WS-Bridge] Szerver leállt: {e}", flush=True)
        finally:
            self._loop.close()


class TimeframeAggregator:
    """M1 gyertyák → aggregált timeframe barok (M2/M3/M5/M15/M30/H1).

    Kliens oldali aggregáció: az M1 gyertyákat összevonjuk a megfelelő
    timeframe periódusra. Például M5: minden 5 M1 gyertya → 1 M5 bar.
    A bar time = az első M1 gyertya time-a, lefloor-olva a periódusra.
    """
    TIMEFRAMES = {'1m': 1, '2m': 2, '3m': 3, '5m': 5,
                  '15m': 15, '30m': 30, '1H': 60}

    def __init__(self, tf_key='1m'):
        self.tf_key = tf_key
        self.tf_minutes = self.TIMEFRAMES.get(tf_key, 1)
        self.bars = []
        self._current_bar = None
        self._bar_start_minute = None

    def _floor_minute(self, m1_ts_str):
        """M1 time string → timeframe-aligned unix minute."""
        dt = datetime.strptime(m1_ts_str, '%Y-%m-%d %H:%M:%S')
        dt_eest = dt.replace(tzinfo=timezone.utc) + timedelta(hours=MT5_TZ_OFFSET)
        total_minutes = int(dt_eest.timestamp() // 60)
        return (total_minutes // self.tf_minutes) * self.tf_minutes

    def _minute_to_ts_str(self, bar_minute):
        """Unix minute → local CEST time string."""
        dt = datetime.fromtimestamp(bar_minute * 60, tz=timezone.utc) - timedelta(hours=MT5_TZ_OFFSET)
        return dt.strftime('%Y-%m-%d %H:%M:%S')

    def add_bar(self, ts_str, ohlc):
        """Add an M1 bar. Returns (bar_ts_str, bar_ohlc, is_new_bar)."""
        bar_minute = self._floor_minute(ts_str)
        if self._current_bar is None or bar_minute != self._bar_start_minute:
            self._current_bar = {
                'time': self._minute_to_ts_str(bar_minute),
                'open': ohlc['open'], 'high': ohlc['high'],
                'low': ohlc['low'], 'close': ohlc['close'],
            }
            self._bar_start_minute = bar_minute
            self.bars.append(self._current_bar)
            return self._current_bar['time'], self._current_bar, True
        else:
            if ohlc['high'] > self._current_bar['high']:
                self._current_bar['high'] = ohlc['high']
            if ohlc['low'] < self._current_bar['low']:
                self._current_bar['low'] = ohlc['low']
            self._current_bar['close'] = ohlc['close']
            return self._current_bar['time'], self._current_bar, False

    def rebuild_from_m1(self, m1_bars):
        """Rebuild aggregated bars from M1 bars (timeframe váltáshoz)."""
        self.bars = []
        self._current_bar = None
        self._bar_start_minute = None
        for bar in m1_bars:
            self.add_bar(bar['time'], bar)
        return self.bars

    def get_df(self):
        return pd.DataFrame(self.bars) if self.bars else pd.DataFrame()


class TVChartStandalone(QMainWindow):
    """Önálló TV-mintájú chart — 1 fő candlestick chart, ZMQ élő adat.

    TV-style Dynamic Resize Pattern (végleges, a tudásgráfból):
    1. Chart létrehozás: QtChart(inner_width=1, inner_height=1.0)
    2. Fix TimeScale opciók JS injection-nel (EGYSZER, az init-nél):
       - barSpacing: 8 (fix gyertya-szélesség)
       - lockVisibleTimeRangeOnResize: false (KULCS — barSpacing fix marad)
       - shiftVisibleRangeOnNewBar: true (új gyertya → auto-scroll)
    3. History betöltés: chart.set(df) → scrollToRealTime() AZONNAL
    4. Resize: csak chart.resize(w,h) → Handler.reSize() → setWidth()
    5. ResizeObserver: instanceof Lib.Handler → minden chart reSize()
    6. SOHA: fit() / fitContent() (felülírná a barSpacing-ot!)
    """

    def __init__(self):
        super().__init__()
        self.setWindowTitle("TV Chart Standalone — MT5 élő (ZMQ 5557)")
        self.resize(1400, 950)
        self.setStyleSheet("background-color: #0d0d0d; color: #ffffff;")

        self.is_initialized = False
        self.last_m1_time = None
        self._tick_count = 0
        self._tf_key = '1m'
        self._tf_agg = TimeframeAggregator('1m')
        self._m1_bars = []  # M1 bar cache (timeframe váltáshoz)
        self._last_pred = None  # prediction cache (HOLD mode)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # === INFO PANEL (2 sor —TradingView-stílusú, csak chart-releváns adatok) ===
        info_layout = QVBoxLayout()
        info_layout.setContentsMargins(4, 4, 4, 4)
        info_layout.setSpacing(2)

        # 1. sor: ███ SZIMBÓLUM ███ ÁR | tf | tick
        self.info_label_1 = QLabel("⏳ Várakozás ZMQ adatra (port 5557)...")
        self.info_label_1.setTextFormat(Qt.RichText)
        self.info_label_1.setStyleSheet(
            "color: #ffffff; font-size: 16px; font-weight: bold; padding: 4px 10px; "
            "background-color: #0a0a0a; border: 1px solid #2962ff; border-radius: 4px;")
        self.info_label_1.setWordWrap(False)
        info_layout.addWidget(self.info_label_1)

        # 2. sor: BAL | EQ | P/L (számlainfó — MT5 EA küldi)
        self.info_label_2 = QLabel("BAL: --- | EQ: --- | P/L: ---")
        self.info_label_2.setTextFormat(Qt.RichText)
        self.info_label_2.setStyleSheet(
            "color: #ffcc00; font-size: 14px; font-weight: bold; padding: 3px 10px; "
            "background-color: #0a0a0a; border: 1px solid #ffcc00; border-radius: 4px;")
        self.info_label_2.setWordWrap(False)
        info_layout.addWidget(self.info_label_2)

        layout.addLayout(info_layout)

        # === TIMEFRAME GOMBSOR (TV-style) ===
        tf_bar = QHBoxLayout()
        tf_label = QLabel("Timeframe:")
        tf_label.setStyleSheet("color: #888; font-size: 12px; padding: 2px 8px;")
        tf_bar.addWidget(tf_label)
        self._tf_buttons = {}
        for tf_key in ['1m', '2m', '3m', '5m', '15m', '30m', '1H']:
            btn = QPushButton(tf_key)
            btn.setCheckable(True)
            btn.setFixedWidth(50)
            btn.setStyleSheet(
                "QPushButton { color: #ccc; background-color: #1a1a1a; border: 1px solid #333; "
                "border-radius: 3px; padding: 4px 8px; font-size: 12px; font-weight: bold; }"
                "QPushButton:checked { color: #fff; background-color: #2962ff; border: 1px solid #2962ff; }")
            btn.clicked.connect(lambda checked, k=tf_key: self._change_timeframe(k))
            self._tf_buttons[tf_key] = btn
            tf_bar.addWidget(btn)
        self._tf_buttons['1m'].setChecked(True)
        tf_bar.addStretch()
        hint = QLabel("🔑 End=Real-time  R=Reset zoom")
        hint.setStyleSheet("color: #555; font-size: 11px; padding: 2px 8px;")
        tf_bar.addWidget(hint)
        # Diag label (barSpacing, visible range — a tf_bar jobb végén, kis betűvel)
        self.resize_label = QLabel("")
        self.resize_label.setStyleSheet("color: #ffcc00; font-size: 10px; padding: 2px 8px;")
        self.resize_label.setWordWrap(False)
        tf_bar.addWidget(self.resize_label)
        layout.addLayout(tf_bar)

        # === FŐ CHART (100% magasság — nincs subchart) ===
        self.chart = QtChart(inner_width=1, inner_height=1.0)
        self.chart.layout(background_color='#0d0d0d', text_color='#ffffff')
        self.chart.grid(vert_enabled=False, horz_enabled=False)
        self.chart.candle_style(up_color='#26a69a', down_color='#ef5350',
                                border_up_color='#26a69a', border_down_color='#ef5350',
                                wick_up_color='#26a69a', wick_down_color='#ef5350')
        self.chart.time_scale(visible=True, right_offset=10)
        self.chart.get_webview().setStyleSheet("background-color: #0d0d0d;")
        layout.addWidget(self.chart.get_webview(), stretch=10)

        # === TV-style TimeScale + handleScale: zoom engedélyezve, auto-snap barSpacing ===
        # KULCSFELFEDEZÉS: a handleScale.mouseWheel (alapértelmezett: true) engedélyezi
        # a mouse wheel zoom-ot, ami FELÜLÍRJA a fix barSpacing-ot! A debug log
        # megmutatta, hogy görgetés után a barSpacing elszabadul (8 → 10 → 15 → 3 → 2...).
        #
        # MEGOLDÁS (zoom engedélyezve, de nem szabadul el):
        # 1. handleScale.mouseWheel: true — zoom BEKAPCSOLVA (user zoom-olhat)
        # 2. subscribeVisibleLogicalRangeChange callback — figyeli a zoom-ot
        # 3. Amikor a user befejezi a görgetést (500ms csend), a barSpacing
        #    visszapattan a legközelebbi "szép" értékre (4, 6, 8, 10, 12, 16, 20)
        #    Így a zoom működik, de a barSpacing nem "szabadul el" — mindig
        #    egy szabályos értéken landol.
        # 4. A visible range megmarad (csak a barSpacing lesz újra szabályos)
        _main_id = self.chart.id.replace('window.', '')
        self.chart.run_script(f'''
        window['{_main_id}'].chart.applyOptions({{
            timeScale: {{
                barSpacing: 8,
                rightOffset: 10,
                minBarSpacing: 2,
                fixLeftEdge: false,
                fixRightEdge: false,
                lockVisibleTimeRangeOnResize: false,
                rightBarStaysOnScroll: false,
                shiftVisibleRangeOnNewBar: true,
                uniformDistribution: false,
            }},
            handleScale: {{
                mouseWheel: true,
                pinch: true,
                axisDoubleClickReset: {{
                    time: true,
                    price: true,
                }},
            }},
            handleScroll: {{
                mouseWheel: true,
                pressedMouseMove: true,
                horzTouchDrag: true,
                vertTouchDrag: true,
            }},
        }});
        // === AUTO-SNAP barSpacing — zoom után visszapattan szép értékre ===
        // A zoom működik (handleScale.mouseWheel: true), de amikor a user
        // befejezi a görgetést, a barSpacing visszapattan a legközelebbi
        // "szép" értékre: [3, 4, 6, 8, 10, 12, 16, 20, 24, 32].
        // Így a barSpacing nem szabadul el (mint az eredeti HUD-ban),
        // hanem mindig egy szabályos értéken landol.
        (function() {{
            var mainId = '{_main_id}';
            var SNAP_VALUES = [3, 4, 6, 8, 10, 12, 16, 20, 24, 32];
            var DEFAULT_BS = 8;
            var snapTimer = null;
            var isSnapping = false;

            function findNearestSnap(bs) {{
                var nearest = SNAP_VALUES[0];
                var minDiff = Math.abs(bs - nearest);
                for (var i = 1; i < SNAP_VALUES.length; i++) {{
                    var diff = Math.abs(bs - SNAP_VALUES[i]);
                    if (diff < minDiff) {{
                        minDiff = diff;
                        nearest = SNAP_VALUES[i];
                    }}
                }}
                return nearest;
            }}

            function applySnap() {{
                isSnapping = true;
                try {{
                    var mainChart = window[mainId];
                    if (mainChart && mainChart.chart) {{
                        var ts = mainChart.chart.timeScale();
                        var currentBs = ts.options().barSpacing;
                        var snapBs = findNearestSnap(currentBs);
                        if (Math.abs(currentBs - snapBs) > 0.01) {{
                            // Csak a barSpacing-ot állítjuk, a visible range megmarad!
                            ts.applyOptions({{ barSpacing: snapBs }});
                            if (window._debugLog) {{
                                window._debugLog.push('AUTO-SNAP: barSpacing ' + currentBs.toFixed(2) + ' → ' + snapBs);
                            }}
                        }}
                    }}
                }} catch(e) {{
                    if (window._debugLog) {{
                        window._debugLog.push('AUTO-SNAP error: ' + e.message);
                    }}
                }}
                isSnapping = false;
            }}

            // Figyeljük a visibleLogicalRange változást (zoom/scroll)
            if (!window._zoomSnapSetup) {{
                window._zoomSnapSetup = true;
                window._isAttached = true;
                window._nBars = 0;
                var mainChart = window[mainId];
                if (mainChart && mainChart.chart) {{
                    var ts = mainChart.chart.timeScale();
                    ts.subscribeVisibleLogicalRangeChange(function() {{
                        if (isSnapping) return;
                        // === AUTO-SCROLL: attached/detached detektálás ===
                        var range = ts.getVisibleLogicalRange();
                        if (range) {{
                            var n = window._nBars || 0;
                            var rightBars = n - 1 - range.to + 10;
                            var wasAttached = window._isAttached;
                            window._isAttached = rightBars <= 5;
                            if (wasAttached && !window._isAttached) {{
                                mainChart.chart.applyOptions({{timeScale: {{shiftVisibleRangeOnNewBar: false}}}});
                                if (window._debugLog) window._debugLog.push('AUTO-SCROLL: DETACHED');
                            }} else if (!wasAttached && window._isAttached) {{
                                mainChart.chart.applyOptions({{timeScale: {{shiftVisibleRangeOnNewBar: true}}}});
                                if (window._debugLog) window._debugLog.push('AUTO-SCROLL: ATTACHED');
                            }}
                        }}
                        // Debounce: 500ms csend után snap-elünk
                        if (snapTimer) clearTimeout(snapTimer);
                        snapTimer = setTimeout(applySnap, 500);
                    }});
                }}
            }}
        }})();
        ''')
        print(f"[TV-Chart] ✅ TimeScale: barSpacing=8, lockVisibleRangeOnResize=false", flush=True)
        print(f"[TV-Chart] ✅ handleScale.mouseWheel=true (zoom BEKAPCSOLVA)", flush=True)
        print(f"[TV-Chart] ✅ AUTO-SNAP: zoom után barSpacing visszapattan [3,4,6,8,10,12,16,20,24,32]", flush=True)

        # === FŐ CHART VONALAK (bid, pivot, entry) ===
        PRICE_INIT = 1.0  # 0.0 → "Value is null" hiba elkerülés
        self.bid_line = self.chart.horizontal_line(PRICE_INIT, color='royalblue', width=1, style='dotted')
        self.res_micro_line = self.chart.horizontal_line(PRICE_INIT, color='firebrick', width=1, style='dotted', text='R1')
        self.sup_micro_line = self.chart.horizontal_line(PRICE_INIT, color='forestgreen', width=1, style='dotted', text='S1')
        self.res_sec_line = self.chart.horizontal_line(PRICE_INIT, color='firebrick', width=1, style='dashed', text='R2')
        self.sup_sec_line = self.chart.horizontal_line(PRICE_INIT, color='forestgreen', width=1, style='dashed', text='S2')
        self.res_ter_line = self.chart.horizontal_line(PRICE_INIT, color='firebrick', width=2, style='solid', text='R3')
        self.sup_ter_line = self.chart.horizontal_line(PRICE_INIT, color='forestgreen', width=2, style='solid', text='S3')
        # Pozíció vonalak (Entry — tényleges belépési árak)
        self.pos_long_lines = [
            self.chart.horizontal_line(0.0, color='forestgreen', width=2, style='solid', text=f'E{i+1}')
            for i in range(30)
        ]
        self.pos_short_lines = [
            self.chart.horizontal_line(0.0, color='firebrick', width=2, style='solid', text=f'E{i+1}')
            for i in range(30)
        ]
        # Pending LIMIT vonalak (PG — BUY_LIMIT/SELL_LIMIT)
        self.pending_limit_long = [
            self.chart.horizontal_line(0.0, color='forestgreen', width=1, style='dashed', text=f'PG{i+1}')
            for i in range(15)
        ]
        self.pending_limit_short = [
            self.chart.horizontal_line(0.0, color='firebrick', width=1, style='dashed', text=f'PG{i+1}')
            for i in range(15)
        ]
        # Pending STOP vonalak (PS — BUY_STOP/SELL_STOP)
        self.pending_stop_long = [
            self.chart.horizontal_line(0.0, color='forestgreen', width=1, style='dashed', text=f'PS{i+1}')
            for i in range(15)
        ]
        self.pending_stop_short = [
            self.chart.horizontal_line(0.0, color='firebrick', width=1, style='dashed', text=f'PS{i+1}')
            for i in range(15)
        ]
        # Price cache dict-ek ELTÁVOLÍTVA — a JS ws_client.js kezeli a price
        # cache-t (pcBid, pcSr, pcPos, pcPend) a böngésző saját kontextusában.
        # A Python on_data() nem hív line.update()-et — ZERO IPC tick-enként.



        # === LEGEND (OHLC) ===
        # Az INSTRUMENT env-ből vesszük a kezdő symbol-t (konzisztencia).
        # A bridge első tick-nél felülírja a valós symbol-lal (data['symbol']).
        # Korábban hardcoded 'XAUUSD' volt — BTCUSD chart tévesen XAUUSD-t mutatott.
        self._symbol = os.environ.get('INSTRUMENT', 'BTCUSD').upper()
        self.chart.legend(visible=True, ohlc=True, percent=False, lines=False,
                          color='rgb(191, 195, 203)', font_size=12, text=self._symbol)

        # === KEY BINDINGS ===
        self.shortcut_end = QShortcut(QKeySequence("End"), self)
        self.shortcut_end.activated.connect(self._scroll_to_realtime)
        self.shortcut_r = QShortcut(QKeySequence("R"), self)
        self.shortcut_r.activated.connect(self._reset_zoom)


        # === ZMQ THREAD (Qt label + M1 cache — NEM frissíti a chartot) ===
        self.zmq_thread = ZMQReceiverThread(port=ZMQ_PORT, host=ZMQ_HOST)
        self.zmq_thread.data_received.connect(self.on_data)

        # === WS BRIDGE THREAD (chart frissítés — ZERO IPC tick-enként) ===
        # A Chromium JS saját kontextusában nyit WebSocket-et, és a JS
        # event loop frissíti a chartot. Ez VÁLTJA KI a per-tick
        # runJavaScript IPC-t (~5,500/23p → Zygote crash).
        self.ws_bridge = WSBridgeThread()

        # === loadFinished: (1) ResizeObserver, (2) history, (3) ZMQ start, (4) diag ===
        def _on_load_finished():
            try:
                self.chart.run_script('''
                    var _lcContainer = document.getElementById('container');
                    if (_lcContainer && !window._lcContainerStyled) {
                        _lcContainer.style.width = '100%';
                        _lcContainer.style.height = '100%';
                        _lcContainer.style.overflow = 'hidden';
                        window._lcContainerStyled = true;
                    }
                    if (!window._lcResizeObserver) {
                        if (_lcContainer && typeof ResizeObserver !== 'undefined') {
                            window._lcResizeObserver = new ResizeObserver(function() {
                                if (typeof Lib !== 'undefined' && Lib.Handler) {
                                    for (var key in window) {
                                        try {
                                            var v = window[key];
                                            if (v && v instanceof Lib.Handler && typeof v.reSize === 'function') {
                                                v.reSize();
                                            }
                                        } catch(e) {}
                                    }
                                }
                            });
                            window._lcResizeObserver.observe(_lcContainer);
                        }
                    }
                ''')
            except Exception as e:
                print(f"[TV-Chart ResizeObserver] injektálás sikertelen: {e}", flush=True)
            # === WS KLIENT JS INJEKTÁLÁS (EGYSZER — utána ZERO IPC tick-enként) ===
            # Ez a kulcs: a Chromium JS saját kontextusában nyit WebSocket-et,
            # és az onmessage handler frissíti a chartot. A Python on_data()
            # NEM hív run_script()-et tick-enként — csak M1 cache + Qt label.
            QTimer.singleShot(200, self._inject_ws_client)
            QTimer.singleShot(500, self._load_history)
            QTimer.singleShot(1500, self.zmq_thread.start)
            QTimer.singleShot(1500, self.ws_bridge.start)  # WS szerver
            QTimer.singleShot(3000, self._periodic_diag)
            # Watchdog timer — 5s-onként figyeli hogy a chart él-e
            # (a 'chart eltűnik 5 perc múlta' hiba diagnosztikája)
            self.last_chart_update_ts = time.time()  # init = most
            self.watchdog_timer = QTimer(self)
            self.watchdog_timer.timeout.connect(self._watchdog)
            self.watchdog_timer.start(15000)  # 15s (callback timeout 10s-sel → max 25s detektálás)

        self.chart.get_webview().loadFinished.connect(_on_load_finished)


    def _inject_ws_client(self):
        """WS kliens JS injektálása — EGYSZER, a loadFinished után.

        EZ A ZYGOTE CRASH VÉGSŐ FIXE. A JS saját kontextusában nyit WebSocket-et
        (böngésző natív hálózat, NEM Python→Chromium IPC), és az onmessage handler
        frissíti a chartot (candle + vonalak). A Python on_data() NEM hív
        run_script()-et tick-enként — csak M1 cache + Qt label frissít.

        IPC profil: 1× run_script (injektálás) → utána 0 IPC/tick.
        JS fájl: ws_client.js (ugyanabban a mappában).
        """
        line_ids = {
            'bid': self.bid_line.id,
            'res_micro': self.res_micro_line.id,
            'sup_micro': self.sup_micro_line.id,
            'res_sec': self.res_sec_line.id,
            'sup_sec': self.sup_sec_line.id,
            'res_ter': self.res_ter_line.id,
            'sup_ter': self.sup_ter_line.id,
            'pos_long': [l.id for l in self.pos_long_lines],
            'pos_short': [l.id for l in self.pos_short_lines],
            'pend_limit_long': [l.id for l in self.pending_limit_long],
            'pend_limit_short': [l.id for l in self.pending_limit_short],
            'pend_stop_long': [l.id for l in self.pending_stop_long],
            'pend_stop_short': [l.id for l in self.pending_stop_short],
        }
        config_json = json.dumps({
            'chartId': self.chart.id,
            'lineMap': line_ids,
            'wsUrl': f'ws://{WS_HOST}:{WS_PORT}',
        })
        # JS betöltése fájlból (ws_client.js) + config behelyettesítés
        ws_js_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ws_client.js')
        try:
            with open(ws_js_path, 'r') as f:
                js = f.read().replace('__CONFIG__', config_json)
            self.chart.run_script(js)
            print(f"[TV-Chart] ✅ WS kliens JS injektálva (chartId={self.chart.id}, "
                  f"ws=ws://{WS_HOST}:{WS_PORT})", flush=True)
        except FileNotFoundError:
            print(f"[TV-Chart] ❌ ws_client.js nem található: {ws_js_path}", flush=True)
        except Exception as e:
            print(f"[TV-Chart] ❌ WS kliens injektálás hiba: {e}", flush=True)


    def _load_history(self):
        """History betöltése history_init.csv-ből (EA OnInit-ben írja).
        100 M1 gyertya → chart.set() → scrollToRealTime() AZONNAL.
        Ez biztosítja, hogy a chart a legutolsó gyertyához scrollozzon,
        MÉG ha nem jön tick is (ellentétben a HUD-dal, ami az első
        tick-nél hívta a scrollToRealTime()-ot).
        """
        if not os.path.exists(HISTORY_INIT_PATH):
            print(f"[TV-Chart] ⚠️ history_init.csv nem található: {HISTORY_INIT_PATH}", flush=True)
            self.info_label_1.setText("⚠️ Nincs history — tick adatra várakozás...")
            return
        try:
            df = pd.read_csv(HISTORY_INIT_PATH)
            bars = []
            for _, row in df.iterrows():
                dt = datetime.fromtimestamp(int(row['time']), tz=timezone.utc) - timedelta(hours=MT5_TZ_OFFSET)
                ts_str = dt.strftime('%Y-%m-%d %H:%M:%S')
                bars.append({
                    'time': ts_str,
                    'open': float(row['open']),
                    'high': float(row['high']),
                    'low': float(row['low']),
                    'close': float(row['close']),
                })
            if not bars:
                print(f"[TV-Chart] ⚠️ history_init.csv üres", flush=True)
                return
            history_df = pd.DataFrame(bars)
            # M1 bar cache + timeframe aggregátor
            self._m1_bars = list(bars)
            self._tf_agg = TimeframeAggregator(self._tf_key)
            if self._tf_key == '1m':
                chart_df = history_df
            else:
                agg_bars = self._tf_agg.rebuild_from_m1(bars)
                chart_df = pd.DataFrame(agg_bars)
            self.chart.set(chart_df)
            self.last_m1_time = bars[-1]['time']
            self._prev_bar_time = chart_df.iloc[-1]['time']
            print(f"[TV-Chart] ✅ History betöltve: {len(chart_df)} gyertya (tf={self._tf_key}) "
                  f"({chart_df.iloc[0]['time']} → {chart_df.iloc[-1]['time']})", flush=True)

            # window._nBars frissítése (auto-scrollhoz)
            _n_bars = len(chart_df)
            _main_id = self.chart.id.replace('window.', '')
            self.chart.run_script(f'window._nBars = {_n_bars};')

            # scrollToRealTime() AZONNAL (NE várj tick-re!)
            _n_bars = len(chart_df)
            _main_id = self.chart.id.replace('window.', '')
            self.chart.run_script(f'''
            (function() {{
                window._debugLog = window._debugLog || [];
                var log = window._debugLog;
                var mainId = '{_main_id}';
                setTimeout(function() {{
                    try {{
                        var mainChart = window[mainId];
                        if (mainChart && mainChart.chart) {{
                            var ts = mainChart.chart.timeScale();
                            log.push('barSpacing (before scrollToRealTime): ' + ts.options().barSpacing);
                            log.push('lockVisibleTimeRangeOnResize: ' + ts.options().lockVisibleTimeRangeOnResize);
                            ts.scrollToRealTime();
                            var range = ts.getVisibleLogicalRange();
                            log.push('visible range after scrollToRealTime: ' + JSON.stringify(range));
                            log.push('barSpacing (after scrollToRealTime): ' + ts.options().barSpacing);
                            log.push('n_bars: {_n_bars}');
                            if (range && range.to && range.to < {_n_bars} - 50) {{
                                log.push('scrollToRealTime FAILED — fallback setVisibleLogicalRange');
                                ts.setVisibleLogicalRange({{from: Math.max(0, {_n_bars} - 200), to: {_n_bars} - 1 + 10}});
                            }}
                        }}
                    }} catch(e) {{
                        log.push('EXCEPTION: ' + e.message);
                    }}
                }}, 500);
            }})();
            ''')
            QTimer.singleShot(1500, self._read_debug_log)
            self.info_label_1.setText(f"✅ History: {len(chart_df)} gyertya (tf={self._tf_key}) | Várakozás tick-re...")
        except Exception as e:
            print(f"[TV-Chart] History betöltés hiba: {e}", flush=True)
            self.info_label_1.setText(f"❌ History hiba: {e}")

    def on_data(self, data):
        """ZMQ tick handler — M1 gyertya + vonalak frissítése."""
        ts_str = data.get('ts') or data.get('timestamp')
        if not ts_str:
            return
        price = float(data.get('price', 0.0))
        if self.last_m1_time and ts_str < self.last_m1_time:
            return
        # Watchdog számára: ez egy érvényes (új) tick — frissítjük a chart_update időt
        self.last_chart_update_ts = time.time()
        o = data.get('open'); h = data.get('high')
        l = data.get('low'); c = data.get('close')
        m1_ohlc = {
            'open': float(o) if o is not None else price,
            'high': float(h) if h is not None else price,
            'low': float(l) if l is not None else price,
            'close': float(c) if c is not None else price,
        }
        if not self.is_initialized:
            self.is_initialized = True
            print(f"[TV-Chart] ✅ Első tick: {ts_str} price={price:.1f}", flush=True)

        # M1 cache + timeframe aggregáció
        # Csak ÚJ M1 bar-nál appendáljunk — egyébként frissítjük az utolsót.
        # Ez kritikus: ha duplikált timestamp-ek vannak, a chart.set() setData()
        # nem tudja megjeleníteni → üres chart visszaváltáskor!
        if self._m1_bars and self._m1_bars[-1]['time'] == ts_str:
            # Ugyanaz a perc — frissítsük az utolsó bar-t (mint a chart.update)
            last = self._m1_bars[-1]
            if m1_ohlc['high'] > last['high']:
                last['high'] = m1_ohlc['high']
            if m1_ohlc['low'] < last['low']:
                last['low'] = m1_ohlc['low']
            last['close'] = m1_ohlc['close']
        else:
            self._m1_bars.append({'time': ts_str, **m1_ohlc})
            if len(self._m1_bars) > 3000:
                self._m1_bars = self._m1_bars[-3000:]
        if self._tf_key == '1m':
            bar_time = ts_str
            candle_s = pd.Series({'time': ts_str, **m1_ohlc})
        else:
            bar_time, bar_ohlc, _ = self._tf_agg.add_bar(ts_str, m1_ohlc)
            candle_s = pd.Series({'time': bar_time, **bar_ohlc})
        candle_s.name = None
        # === CHART FRISSÍTÉS: WebSocket-en keresztül (ZERO IPC tick-enként) ===
        # A WSBridgeThread saját ZMQ SUB-jából push-olja a tick-et a böngészőbe,
        # a JS onmessage handler frissíti a chartot (candle + vonalak + price cache).
        # Itt NINCS run_script hívás — csak M1 cache + Qt label.
        # Lásd: _inject_ws_client() és ws_client.js
        # (A korábbi bulk_run blokk ~1 IPC/tick volt → ez is okozta a Zygote
        # crash-t. A WS hybrid ZERO IPC/tick — a JS saját event loop-ja frissít.)
        self.last_m1_time = ts_str
        self._prev_bar_time = bar_time

        # === PREDICTION CACHE (HOLD mode) ===
        # Az info_label_1 frissítéshez szükséges: ha nincs új prediction,
        # az utolsó érvényes értékeket használjuk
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


        self._tick_count += 1

        # === DYNAMIC LEGEND (symbol) — egyszer, első tick-nél ===
        sym = data.get('symbol', '')
        if sym and sym != self._symbol:
            self._symbol = sym
            self.chart.legend(visible=True, ohlc=True, percent=False, lines=False,
                              color='rgb(191, 195, 203)', font_size=12, text=self._symbol)

        # === INFO PANEL 1. SOR: SZIMBÓLUM + ÁR + tf + tick ===
        self.info_label_1.setText(
            f"<span style='color:#2962ff'>█</span> "
            f"<span style='color:#00d2ff;font-size:18px'>{self._symbol}</span> "
            f"<span style='color:#ffffff;font-size:18px'>{price:.2f}</span> "
            f"<span style='color:#666;font-size:13px'>{self._tf_key} | t:{self._tick_count}</span>"
        )

        # === INFO PANEL 2. SOR: BAL | EQ | P/L (számlainfó) ===
        balance = float(data.get('balance', 0.0))
        equity = float(data.get('equity', 0.0))
        pos_profit = float(data.get('pos_profit', 0.0))
        pl_sign = '+' if pos_profit >= 0 else ''
        pl_col = '#00ff00' if pos_profit >= 0 else '#ff4444'
        self.info_label_2.setText(
            f"<span style='color:#ffcc00'>BAL: ${balance:,.2f}</span> "
            f"<span style='color:#666'>|</span> "
            f"<span style='color:#ffcc00'>EQ: ${equity:,.2f}</span> "
            f"<span style='color:#666'>|</span> "
            f"<span style='color:{pl_col}'>P/L: {pl_sign}{pos_profit:.2f}</span>"
        )


    def _scroll_to_realtime(self):
        """End gomb — scrollToRealTime() + attached mode (auto-scroll be)."""
        _main_id = self.chart.id.replace('window.', '')
        self.chart.run_script(f'''
        (function() {{
            var mainChart = window['{_main_id}'];
            if (mainChart && mainChart.chart) {{
                var ts = mainChart.chart.timeScale();
                ts.scrollToRealTime();
                ts.applyOptions({{shiftVisibleRangeOnNewBar: true}});
            }}
            window._isAttached = true;
        }})();
        ''')
        self.info_label_1.setText("🟢 LIVE — real-time scroll (End)")

    def _reset_zoom(self):
        """R gomb — reset zoom (barSpacing=8) + scrollToRealTime + attached."""
        _main_id = self.chart.id.replace('window.', '')
        self.chart.run_script(f'''
        (function() {{
            var mainChart = window['{_main_id}'];
            if (mainChart && mainChart.chart) {{
                var ts = mainChart.chart.timeScale();
                ts.applyOptions({{barSpacing: 8}});
                ts.scrollToRealTime();
                ts.applyOptions({{shiftVisibleRangeOnNewBar: true}});
            }}
            window._isAttached = true;
        }})();
        ''')
        self.info_label_1.setText("🔄 RESET — barSpacing=8, real-time (R)")

    def _change_timeframe(self, tf_key):
        """Timeframe gombnyomás — kliens oldali M1 aggregáció."""
        if tf_key == self._tf_key:
            return
        self._tf_key = tf_key
        for k, btn in self._tf_buttons.items():
            btn.setChecked(k == tf_key)
        self._tf_agg = TimeframeAggregator(tf_key)
        if tf_key == '1m':
            chart_df = pd.DataFrame(self._m1_bars)
        else:
            agg_bars = self._tf_agg.rebuild_from_m1(self._m1_bars)
            chart_df = pd.DataFrame(agg_bars)
        if len(chart_df) == 0:
            return
        # Biztonsági deduplikáció: eltávolítjuk az ismétlődő timestamp-eket
        # (a setData() nem tudja kezelni a duplikált time-okat)
        chart_df = chart_df.drop_duplicates(subset='time', keep='last').reset_index(drop=True)
        self.chart.set(chart_df)
        self._prev_bar_time = chart_df.iloc[-1]['time']
        _n_bars = len(chart_df)
        _main_id = self.chart.id.replace('window.', '')
        # Timeframe váltás: chart.set() után fix barSpacing + scrollToRealTime
        # NEM fitContent() — az felülírja a barSpacing-ot és visszaváltáskor
        # üres chart-ot eredményez (100ms setTimeout nem elég idő a renderhez)
        self.chart.run_script(f'''
        (function() {{
            window._nBars = {_n_bars};
            window._tf_key = '{tf_key}';  // WS kliens: csak M1 módban frissít candle-t
            window._isAttached = true;
            var mainChart = window['{_main_id}'];
            if (mainChart && mainChart.chart) {{
                var ts = mainChart.chart.timeScale();
                ts.applyOptions({{
                    barSpacing: 8,
                    rightOffset: 10,
                    shiftVisibleRangeOnNewBar: true,
                }});
                ts.scrollToRealTime();
            }}
        }})();
        ''')
        self.info_label_1.setText(f"⏱️ Timeframe: {tf_key} | {len(chart_df)} gyertya")
        print(f"[TV-Chart] ⏱️ Timeframe váltás: {tf_key} → {len(chart_df)} gyertya", flush=True)


    def _periodic_diag(self):
        """Periodikus resize diagnosztika — 2s-onként.
        Lekérdezi JS-ből: barSpacing, visibleLogicalRange,
        window.innerWidth/Height, container offsetWidth/Height,
        wrapper offsetWidth/Height. Összehasonlítja a QWebEngineView
        widget méretével (Qt oldal), hogy lássuk: resize-nél a JS
        megkapja-e az új méretet.
        """
        _main_id = self.chart.id.replace('window.', '')
        js = f'''
        (function() {{
            var result = {{}};
            try {{
                var mainChart = window['{_main_id}'];
                if (mainChart && mainChart.chart) {{
                    var ts = mainChart.chart.timeScale();
                    var range = ts.getVisibleLogicalRange();
                    result.barSpacing = ts.options().barSpacing;
                    result.lockVisibleTimeRangeOnResize = ts.options().lockVisibleTimeRangeOnResize;
                    result.visibleRange = range;
                }}
                result.windowInnerWidth = window.innerWidth;
                result.windowInnerHeight = window.innerHeight;
                var container = document.getElementById('container');
                if (container) {{
                    result.containerWidth = container.offsetWidth;
                    result.containerHeight = container.offsetHeight;
                }}
                var wrapper = document.querySelector('.handler');
                if (wrapper) {{
                    result.wrapperWidth = wrapper.offsetWidth;
                    result.wrapperHeight = wrapper.offsetHeight;
                }}
            }} catch(e) {{
                result.error = e.message;
            }}
            return JSON.stringify(result);
        }})();
        '''
        def callback(result_str):
            try:
                r = json.loads(result_str) if result_str else {}
                w = self.chart.get_webview().width()
                h = self.chart.get_webview().height()
                bs = r.get('barSpacing', '?')
                vr = r.get('visibleRange', '?')
                wiw = r.get('windowInnerWidth', '?')
                wih = r.get('windowInnerHeight', '?')
                cw = r.get('containerWidth', '?')
                ch = r.get('containerHeight', '?')
                ww = r.get('wrapperWidth', '?')
                wh = r.get('wrapperHeight', '?')
                lock = r.get('lockVisibleTimeRangeOnResize', '?')
                txt = (f"W:{w} H:{h} | win:{wiw}x{wih} | ctr:{cw}x{ch} | "
                       f"wpr:{ww}x{wh} | bs:{bs} | lock:{lock}")
                self.resize_label.setText(txt)
                log_line = (f"[{datetime.now().strftime('%H:%M:%S')}] "
                            f"widget={w}x{h} win={wiw}x{wih} ctr={cw}x{ch} "
                            f"wpr={ww}x{wh} bs={bs} lock={lock} range={vr}")
                with open(DEBUG_LOG_PATH, 'a') as f:
                    f.write(log_line + '\n')
            except Exception as e:
                print(f"[TV-Chart diag] hiba: {e} | result: {result_str}", flush=True)
        try:
            self.chart.get_webview().page().runJavaScript(js, callback)
        except RuntimeError as e:
            # 'wrapped C/C++ object of type QWebEngineView has been deleted'
            # — a webview törölve (zygote crash).
            # BIZTONSÁGI HÁLÓ: exit kód 42 → shell restart loop újraindítja.
            if 'has been deleted' in str(e):
                print(f"[TV-Chart diag] ⚠️ QWebEngineView törölve — ZYGOTE CRASH!", flush=True)
                print(f"[TV-Chart diag] Auto-restart triggered (exit 42)...", flush=True)
                import time as _t; _t.sleep(0.5)
                sys.exit(42)
            print(f"[TV-Chart diag] runJavaScript RuntimeError: {e}", flush=True)
        except Exception as e:
            print(f"[TV-Chart diag] runJavaScript hiba: {e}", flush=True)
        QTimer.singleShot(5000, self._periodic_diag)  # 5s (régen 2s volt — túl gyakori volt, hozzájárult a zygote crash-hez)

    def _watchdog(self):
        """Watchdog — 30s-onként figyeli hogy a chart él-e.

        JS-ből lekérdezi a window._nBars-ot (a Python kód már frissíti) és
        window._isAttached-ot. A chart_idle a Python oldalon mért
        last_chart_update_ts alapján számolódik (on_data frissíti minden ticknél).
        A zmq_idle a ZMQ thread last_msg_ts alapján. Ha a QWebEngineView
        törölve lett (wrapped C/C++ object has been deleted), a watchdog
        leállítja magát — nem spameli a logot feleslegesen.
        """
        try:
            wv = self.chart.get_webview()
            if wv is None:
                self.watchdog_timer.stop()
                print('[TV-Chart watchdog] get_webview()=None — watchdog leállítva', flush=True)
                return
            page = wv.page()
            if page is None:
                self.watchdog_timer.stop()
                print('[TV-Chart watchdog] page()=None — watchdog leállítva', flush=True)
                return
            # JS: csak window._nBars + window._isAttached lekérdezése
            # (a chart.series() NEM létező metódus a lightweight-charts API-ban —
            # korábban ez okozta a 'c.chart.series is not a function' exception-t)
            js = '''(function(){var r={};try{
            r.bars=window._nBars||0;
            r.attached=window._isAttached;
            }catch(e){r.bars=-3;r.err=e.message;}return JSON.stringify(r);})();'''
            self._watchdog_callback_received = False  # flag a csendes Zygote halálhoz
            def _cb(rs):
                self._watchdog_callback_received = True  # callback megérkezett → él
                try:
                    r = json.loads(rs) if rs else {}
                    bars = r.get('bars', '?')
                    attached = r.get('attached', '?')
                    err = r.get('err', '')
                    zmq_age = ((time.time() - self.zmq_thread.last_msg_ts)
                               if self.zmq_thread and self.zmq_thread.last_msg_ts else 999)
                    chart_age = (time.time() - self.last_chart_update_ts
                                 if hasattr(self, 'last_chart_update_ts') else 999)
                    log_line = (f'[{datetime.now().strftime("%H:%M:%S")}] '
                                f'bars={bars} chart_idle={chart_age:.0f}s '
                                f'zmq_idle={zmq_age:.0f}s attached={attached} err={err}')
                    with open('/tmp/tv_chart_watchdog.log', 'a') as f:
                        f.write(log_line + '\n')
                    if chart_age > 300:
                        with open('/tmp/tv_chart_watchdog_ALERT.log', 'a') as f:
                            f.write(log_line + ' ALERT\n')
                        print(f'[TV-Chart watchdog] ALERT: chart_idle='
                              f'{chart_age:.0f}s bars={bars} zmq={zmq_age:.0f}s',
                              flush=True)
                except Exception as e:
                    print(f'[TV-Chart watchdog] callback hiba: {e}', flush=True)
            page.runJavaScript(js, _cb)
            # Csendes Zygote halál detektálás: 10s múlva ha a callback nem jött meg,
            # a Zygote halott → sys.exit(42) → auto-restart.
            def _check_callback_timeout():
                if not getattr(self, '_watchdog_callback_received', True):
                    print('[TV-Chart watchdog] ⚠️ CALLBACK TIMEOUT — Zygote halott '
                          '(runJavaScript csendben elbukott)!', flush=True)
                    print('[TV-Chart watchdog] Auto-restart triggered (exit 42)...',
                          flush=True)
                    self.watchdog_timer.stop()
                    sys.exit(42)
            QTimer.singleShot(10000, _check_callback_timeout)
        except RuntimeError as e:
            # 'wrapped C/C++ object of type QWebEngineView has been deleted'
            # — a webview törölve lett (zygote crash után).
            # BIZTONSÁGI HÁLÓ: exit kód 42 → a shell restart loop újraindítja.
            if 'has been deleted' in str(e):
                self.watchdog_timer.stop()
                print(f'[TV-Chart watchdog] ⚠️ QWebEngineView törölve — ZYGOTE CRASH!', flush=True)
                print(f'[TV-Chart watchdog] Auto-restart triggered (exit 42)...', flush=True)
                import time as _t; _t.sleep(0.5)  # log kiíródik
                sys.exit(42)  # 42 = "indíts újra" (shell restart loop)
            else:
                print(f'[TV-Chart watchdog] RuntimeError: {e}', flush=True)
        except Exception as e:
            print(f'[TV-Chart watchdog] hiba: {e}', flush=True)

    def _read_debug_log(self):
        """Olvassa ki a window._debugLog JS változót."""
        try:
            self.chart.get_webview().page().runJavaScript(
                "JSON.stringify(window._debugLog || [])",
                self._print_debug_log)
        except Exception as e:
            print(f"[TV-Chart] _read_debug_log hiba: {e}", flush=True)

    def _print_debug_log(self, result):
        """Callback a runJavaScript hívás eredményéhez."""
        try:
            lines = json.loads(result) if result else []
            for line in lines:
                print(f"[JS DEBUG] {line}", flush=True)
                with open(DEBUG_LOG_PATH, 'a') as f:
                    f.write(f"[JS DEBUG] {line}\n")
        except Exception as e:
            print(f"[TV-Chart] _print_debug_log hiba: {e}", flush=True)

    def resizeEvent(self, event):
        """Ablakméretezés (maximize/fullscreen/manual resize) kezelése.
        TV-style: csak chart.resize(w,h) → Handler.reSize() → setWidth()
        → újraszámolja a visible range-et (barSpacing fix marad!).
        NEM hívunk fit()/fitContent()-et!
        Dinamikus betűméret: info sáv betűmérete az ablak szélességéhez alkalmazkodik.
        """
        super().resizeEvent(event)
        try:
            # Dinamikus betűméret: ablak szélesség alapján (12-20px tartomány)
            win_w = self.width()
            font_px = max(12, min(20, int(win_w / 100)))
            font_px_2 = max(11, min(18, int(win_w / 110)))
            self.info_label_1.setStyleSheet(
                f"color: #ffffff; font-size: {font_px}px; font-weight: bold; "
                f"padding: 4px 10px; background-color: #0a0a0a; "
                f"border: 1px solid #2962ff; border-radius: 4px;")
            self.info_label_2.setStyleSheet(
                f"color: #ffcc00; font-size: {font_px_2}px; font-weight: bold; "
                f"padding: 3px 10px; background-color: #0a0a0a; "
                f"border: 1px solid #ffcc00; border-radius: 4px;")
            self.resize_label.setStyleSheet(
                f"color: #ffcc00; font-size: {max(9, font_px_2 - 3)}px; padding: 2px 8px;")
            wv = self.chart.get_webview()
            w = wv.width()
            h = wv.height()
            if w > 0 and h > 0:
                self.chart.resize(1.0, 1.0)
        except Exception as e:
            print(f"[TV-Chart resizeEvent] Hiba: {e}", flush=True)
        QTimer.singleShot(200, self._deferred_resize)

    def _deferred_resize(self):
        """Késleltetett resize a Qt layout véglegesítése után."""
        try:
            wv = self.chart.get_webview()
            w = wv.width()
            h = wv.height()
            if w > 0 and h > 0:
                self.chart.resize(1.0, 1.0)
        except Exception as e:
            print(f"[TV-Chart _deferred_resize] Hiba: {e}", flush=True)

    def closeEvent(self, event):
        self.zmq_thread.stop()
        self.ws_bridge.stop()
        event.accept()


if __name__ == '__main__':
    with open(DEBUG_LOG_PATH, 'w') as f:
        f.write(f"=== TV Chart Standalone Debug Log ===\n")
        f.write(f"Started: {datetime.now()}\n")
        f.write(f"Python: {sys.version.split()[0]}\n")
        f.write(f"ZMQ: {ZMQ_HOST}:{ZMQ_PORT}\n")
        f.write(f"History: {HISTORY_INIT_PATH}\n\n")
    app = QApplication(sys.argv)
    window = TVChartStandalone()
    window.show()
    sys.exit(app.exec_())

