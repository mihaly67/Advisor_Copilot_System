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
import sys, os, json, time, threading
from typing import Any, Dict, Optional
import zmq
import pandas as pd
from datetime import datetime, timedelta, timezone

# ─── QtWebEngine GPU beállítások ───
# HUD_NO_GPU=1: SOFTWARE RENDER (GPU kikapcsolva, de software rasterizer BEKAPCSOLVA)
# MEGJEGYZÉS: korábban --disable-software-rasterizer is itt volt — az azonnali
# Zygote halálhoz vezetett (nincs GPU ÉS nincs software rasterizer = nincs
# renderelés = "Failed to send GetTerminationStatus message to zygote").
# MOST: csak --disable-gpu, a software compositing életben marad → stabil.
# === ZYGOTE CRASH FIX (2026-11-02) ===
# A Chromium zygote folyamat(ok) ~10 perc után meghalnak (SIGSEGV/OOM).
# --no-zygote: COMPLETELY eliminates the zygote — a browser process
#   direkt fork-olja a renderer-t. Ez a "Failed to send GetTerminationStatus
#   message to zygote" hiba GYÖKÉROK-megoldása (nem symptom-masking).
# --renderer-process-limit=1: csak 1 renderer (kevesebb memória/IPC)
# --disable-renderer-backgrounding: renderer nem mehet háttérbe (nincs timeout)
# --disable-background-timer-throttling: JS timer-ek nem throttlálódnak
# --js-flags=--expose-gc: V8 gc() elérhető → periodikus garbage collection
_ZYGOTE_FIX = (
    "--no-zygote "
    "--no-sandbox "
    "--renderer-process-limit=1 "
    "--disable-renderer-backgrounding "
    "--disable-background-timer-throttling "
    "--js-flags=--expose-gc"
)
if os.environ.get("HUD_NO_GPU", "0") == "1":
    # === GPU CRASH FIX (2026-11-02) ===
    # --in-process-gpu ELTÁVOLÍTVA: konfliktus --disable-gpu-val →
    # "GPUInfo not initialized on GpuInfoUpdate" → renderer SIGSEGV.
    # --no-zygote már megvan → --in-process-gpu redundáns volt.
    # --use-gl=swiftshader NEM KOMPATIBILIS --disable-gpu-val (SIGABRT exit 134).
    # Megoldás: csak --disable-gpu + --disable-gpu-compositing →
    # software compositing (nincs GPU, de a renderer stabil).
    os.environ["QTWEBENGINE_DISABLE_GPU"] = "1"
    os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = (
        "--disable-gpu "
        "--disable-gpu-compositing "
        "--disable-software-rasterizer=false "
        + _ZYGOTE_FIX
    )
    sys.argv.append("--disable-gpu")
else:
    os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = (
        "--enable-gpu --ignore-gpu-blocklist --enable-native-gpu-memory-buffers "
        + _ZYGOTE_FIX
    )
sys.argv.append("--no-sandbox")

from PyQt6.QtWidgets import (QApplication, QMainWindow, QVBoxLayout,
                              QWidget, QHBoxLayout, QLabel, QPushButton, QMenu)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer, qInstallMessageHandler, QtMsgType
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWebEngineWidgets import QWebEngineView
from lightweight_charts.widgets import QtChart
import traceback

from htf_advisor.chart_overlay_layer import HTFChartOverlay
from htf_advisor.htf_coordinator import HTFMacroCoordinator

# ─── WATCHDOG & HIBA NAPLÓZÁS (Kifejezetten a csartnál) ───
CHART_ERROR_LOG_PATH = '/data/LGBM_copilot/logs/chart_errors.log'
WATCHDOG_ERROR_LOG_PATH = '/data/LGBM_copilot/logs/watchdog_errors.log'

def _log_chart_error(severity: str, message: str, details: str = None):
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    entry = f"[{ts}] [{severity}] [TV_CHART] {message}\n"
    if details:
        entry += f"--- TRACEBACK / RÉSZLETEK ---\n{details.strip()}\n-----------------------------\n"
    for log_path in [CHART_ERROR_LOG_PATH, WATCHDOG_ERROR_LOG_PATH]:
        try:
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            with open(log_path, 'a', encoding='utf-8') as f:
                f.write(entry)
        except Exception:
            pass

def chart_exception_hook(exctype, value, tb):
    err_msg = "".join(traceback.format_exception(exctype, value, tb))
    _log_chart_error("CRITICAL", f"Kezeletlen Python kivétel: {value}", err_msg)
    print(f"[TV-Chart CRITICAL EXCEPTION] {value}\n{err_msg}", file=sys.stderr, flush=True)
    sys.__excepthook__(exctype, value, tb)

sys.excepthook = chart_exception_hook

def qt_message_handler(mode: QtMsgType, context, message: str):
    # Jelentéktelen GUI warningok ignorálása
    if any(ign in message for ign in ['libpng warning', 'QFont::setPixelSize', 'qt.qpa', 'iCCP: known incorrect sRGB profile']):
        return
    log_type = "INFO"
    if mode == QtMsgType.QtWarningMsg:
        log_type = "WARNING"
    elif mode == QtMsgType.QtCriticalMsg:
        log_type = "CRITICAL"
    elif mode == QtMsgType.QtFatalMsg:
        log_type = "FATAL"

    if mode in (QtMsgType.QtCriticalMsg, QtMsgType.QtFatalMsg) or any(crit in message.lower() for crit in [
        'zygote', 'terminationstatus', 'sigsegv', 'sigabrt', 'oom', 'heap limit', 'crashed'
    ]):
        _log_chart_error(log_type, f"Qt/Chromium belső hiba: {message}")
    print(f"[Qt-{log_type}] {message}", flush=True)

qInstallMessageHandler(qt_message_handler)

# ─── KONFIG ───
HISTORY_INIT_PATH = os.environ.get(
    'HISTORY_INIT_PATH',
    '/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/history_init.csv'
)
MT5_TZ_OFFSET = 1
DEBUG_LOG_PATH = '/tmp/tv_chart_debug.log'
ZMQ_PORT = 5557
ZMQ_HOST = '127.0.0.1'
ZMQ_MODIFY_PORT = 5558   # Bridge PUSH→PULL (pending order drag modify)


def get_symbol_precision(sym: str, sample_price: float = 0.0) -> int:
    """Megállapítja az instrumentumhoz tartozó tizedesjegyek számát (precision)."""
    s = (sym or '').upper()
    if any(k in s for k in ['EURUSD', 'GBPUSD', 'AUDUSD', 'NZDUSD', 'USDCAD', 'USDCHF', 'EURGBP', 'EURCAD', 'EURAUD', 'GBPAUD', 'GBPCAD']):
        return 5
    if any(k in s for k in ['JPY']):
        return 3
    if any(k in s for k in ['BTC', 'ETH', 'SOL']):
        return 2
    if any(k in s for k in ['XAU', 'GOLD', 'US500', 'SPX', 'NAS', 'USTEC', 'US30', 'DJI', 'GER40', 'DAX']):
        return 2
    if 0.0 < sample_price < 20.0:
        return 5
    elif 20.0 <= sample_price < 300.0:
        return 3
    return 2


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
        # Tick throttle: max 1 emit / throttle_s. A bridge minden tick-ben
        # elküldi a teljes M1 OHLC-t → köztes tick-ek eldobása biztonságos
        # (a következő feldolgozott tick friss OHLC-t hoz).
        # 2026-11-02 FIX: 0.25s → 0.05s (max 20 emit/s). A Chromium renderer
        # 4 emit/s (0.25s throttle) szigorúan kötelező a Zygote és V8 heap védelemhez.
        # TV_CHART_THROTTLE env felülírhatja, alapértelmezett: 0.25s.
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
                    self.msleep(20)
                else:
                    # Throttle aktív: engedjük el a Python GIL-t (40% CPU pörgés ellen)
                    self.msleep(30)
            else:
                self.msleep(50)

    def stop(self):
        self.running = False
        self.wait(2000)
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
        vol = float(ohlc.get('volume', ohlc.get('tick_volume', 1.0)))
        if self._current_bar is None or bar_minute != self._bar_start_minute:
            self._current_bar = {
                'time': self._minute_to_ts_str(bar_minute),
                'open': ohlc['open'], 'high': ohlc['high'],
                'low': ohlc['low'], 'close': ohlc['close'],
                'volume': vol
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
            self._current_bar['volume'] = self._current_bar.get('volume', 0.0) + vol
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


def format_commander_hud_html(telemetry: Optional[Dict[str, Any]], now_ts: Optional[float] = None) -> str:
    """Egyetlen soros Parancsnok-kivonat (Playbook, MTF/SMC, 30d Mély-L2 TCN 3p/5p, Deep-L2 DOM)."""
    if not telemetry or not isinstance(telemetry, dict):
        return (
            "🎖️ <b>PARANCSNOK HUD:</b> <span style='color:#94a3b8;'>nincs aktív telemetria "
            "(copilot_telemetry_BTCUSD.json várakozás)</span>"
        )
    ts_val = float(telemetry.get("timestamp", 0.0) or 0.0)
    ref_now = float(time.time() if now_ts is None else now_ts)
    age_s = max(0.0, ref_now - ts_val) if ts_val > 0.0 else 9999.0
    if age_s > 30.0:
        return (
            f"🎖️ <b>PARANCSNOK HUD:</b> <span style='color:#f59e0b;'>régi telemetria ({int(age_s)}s)</span> "
            f"| SMC:<b>{telemetry.get('smc_bias', 'NEUTRAL')}</b>"
        )

    btc = telemetry.get("btc_fa_lgbm_mcts") or {}
    l2 = btc.get("l2_commander") or {}
    l4 = btc.get("l4_units") or {}
    l1 = btc.get("l1") or {}
    sig = btc.get("nsa_sigint") or {}
    nn = btc.get("nn_ob") or {}

    pb = str(l2.get("playbook", "—"))
    conf = float(l2.get("confidence", 0.0) or 0.0) * 100.0
    cmd_dir = int(l2.get("cmd_dir", 0) or 0)
    blitz_d = int(l2.get("blitz_trend_dir", 0) or 0)
    hyst_held = bool(l2.get("hysteresis_held", False))
    dwell_s = int(round(float(l2.get("dwell_sec", 0.0) or 0.0)))
    lock_tag = f" 🔒{dwell_s}s" if hyst_held else (f" {dwell_s}s" if dwell_s > 0 else "")
    exec_st = str(l4.get("exec_status", "") or "").strip()
    exec_part = f" | <span style='color:#e2e8f0;'>{exec_st}</span>" if exec_st else ""
    pb_col = "#2ecc71" if cmd_dir > 0 else ("#ff6b6b" if cmd_dir < 0 else "#facc15")
    blitz_tag = "🚀BLITZ" if blitz_d != 0 else "🧭STD"

    mtf = telemetry.get("mtf_drift") or {}
    if mtf and any(k in mtf for k in ("m5", "m15", "m30")):
        mtf_txt = (
            f"MTF:<b>{mtf.get('bias', 'NEUTRAL')}</b>"
            f"({float(mtf.get('m5', 0.0) or 0.0):+.2f}/"
            f"{float(mtf.get('m15', 0.0) or 0.0):+.2f}/"
            f"{float(mtf.get('m30', 0.0) or 0.0):+.2f})"
        )
    else:
        smc_b = str(telemetry.get("smc_bias", "NEUTRAL"))
        mh_vw = float(l1.get("mh_ret_vw", 0.0) or 0.0)
        mtf_txt = f"SMC:<b>{smc_b}</b> • MH:<b>{mh_vw:+.2f}</b>"

    if nn.get("nn_fresh"):
        e180 = float(nn.get("nn_edge_180s", 0.0) or 0.0)
        e300 = float(nn.get("nn_edge_300s", 0.0) or 0.0)
        n_ms = float(nn.get("latency_ms", 0.0) or 0.0)
        e_col = "#2ecc71" if e180 >= 0.14 else ("#ff6b6b" if e180 <= -0.14 else "#cbd5e1")
        nn_txt = f"TCN30(3p/5p):<b style='color:{e_col};'>{e180:+.2f}/{e300:+.2f}</b>({n_ms:.1f}ms)"
    else:
        nn_txt = "TCN30:<span style='color:#94a3b8;'>bemelegszik</span>"

    if sig.get("fresh"):
        o0 = float(sig.get("obi_0_25", 0.0) or 0.0)
        o150 = float(sig.get("obi_150_500", 0.0) or 0.0)
        db = max(0.0, float(sig.get("deep_bid_btc_500", 0.0) or 0.0))
        da = max(0.0, float(sig.get("deep_ask_btc_500", 0.0) or 0.0))
        imb500 = (db - da) / max(1.0, db + da + 1.0)
        spf = float(sig.get("spoof_pull_score", 0.0) or 0.0)
        abs_s = float(sig.get("absorption_score", 0.0) or 0.0)
        trap_flg = "⚠️CSAPDA!" if (abs(o0 - o150) >= 0.35 or abs(spf) >= 0.35 or abs(abs_s) >= 0.35) else "✅TISZTA"
        ref_mid = float(sig.get("ic_mid", 0.0) or sig.get("futures_mid", 0.0) or 0.0)
        wb_u = float(sig.get("whale_bid_usd", 0.0) or 0.0)
        wb_d = float(sig.get("whale_bid_dist_usd", 0.0) or 0.0)
        wa_u = float(sig.get("whale_ask_usd", 0.0) or 0.0)
        wa_d = float(sig.get("whale_ask_dist_usd", 0.0) or 0.0)
        wall_txt = ""
        if ref_mid > 100.0 and (wb_u > 0.0 or wa_u > 0.0):
            b_px = int(round(ref_mid - wb_d))
            a_px = int(round(ref_mid + wa_d))
            wall_txt = (
                f" | <span style='color:#4ade80;'>🟢BID:{b_px}(${wb_u/1e6:.1f}M)</span>"
                f" <span style='color:#f87171;'>🔴ASK:{a_px}(${wa_u/1e6:.1f}M)</span>"
            )
        dec = l4.get("deception") or {}
        ui_pull_s = float(dec.get("ui_pull_hold_s", 0.0) or 0.0)
        flk = max(int(dec.get("flicker_ask_5m", 0) or 0), int(dec.get("flicker_bid_5m", 0) or 0))
        dec_txt = ""
        if ui_pull_s > 0.0:
            dec_txt = f" <b style='color:#f472b6;'>⏳KIVÁR:{int(round(ui_pull_s))}s</b>"
        elif flk >= 2:
            dec_txt = f" <b style='color:#fbbf24;'>🎭VILLOGÓ FAL:{flk}×/5p</b>"
        dom_txt = (
            f"DOM(0-25/150-500):<b>{o0:+.2f}/{o150:+.2f}</b> • "
            f"BTC500:<b>{imb500:+.2f}</b> • Spoof:<b>{spf:+.2f}</b> {trap_flg}{wall_txt}{dec_txt}"
        )
    else:
        dom_txt = "DOM:<span style='color:#94a3b8;'>—</span>"

    return (
        f"🎖️ <b>PARANCSNOK HUD:</b> <b style='color:{pb_col};'>{pb}</b> ({conf:.0f}% {blitz_tag}{lock_tag})"
        f"{exec_part} | {mtf_txt} | {nn_txt} | {dom_txt}"
    )


class TVChartStandalone(QMainWindow):
    smc_overlay_ready = pyqtSignal(object)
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
        broker_info = os.environ.get('BROKER', '')
        b_sym = os.environ.get('BROKER_SYMBOL', '')
        title_suffix = f" [{broker_info}: {b_sym}]" if broker_info else ""
        self.setWindowTitle(f"TV Chart Standalone — MT5 élő (ZMQ 5557){title_suffix}")
        self.setMinimumSize(750, 450)
        screen = QApplication.primaryScreen()
        if screen:
            avail = screen.availableGeometry()
            target_w = min(1560, max(800, avail.width() - 20))
            target_h = min(840, max(500, avail.height() - 40))
            self.resize(target_w, target_h)
            self.move(avail.x() + (avail.width() - target_w) // 2,
                      avail.y() + (avail.height() - target_h) // 2)
        else:
            self.resize(1400, 800)
        self.setStyleSheet("background-color: #0d0d0d; color: #ffffff;")

        self.is_initialized = False
        self.last_m1_time = None
        self._tick_count = 0
        self._tf_key = '1m'
        self._tf_agg = TimeframeAggregator('1m')
        self._m1_bars = []  # M1 bar cache (timeframe váltáshoz)
        self._last_pred = None  # prediction cache (HOLD mode)
        self._last_mt5_acct = (0.0, 0.0, 0.0)
        self._last_tel_acct = {}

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
        self.info_label_1.setTextFormat(Qt.TextFormat.RichText)
        self.info_label_1.setStyleSheet(
            "color: #ffffff; font-size: 13px; font-weight: bold; padding: 3px 8px; "
            "background-color: #0a0a0a; border: 1px solid #2962ff; border-radius: 4px;")
        self.info_label_1.setWordWrap(False)
        self.info_label_1.setMinimumWidth(0)
        info_layout.addWidget(self.info_label_1)

        # 2. sor: BAL | EQ | P/L + Gyorsbillentyűk + Diag (egy sorban, kompakt elrendezés)
        info_row_2 = QHBoxLayout()
        info_row_2.setContentsMargins(0, 0, 0, 0)
        info_row_2.setSpacing(4)

        self.info_label_2 = QLabel("BAL: --- | EQ: --- | P/L: ---")
        self.info_label_2.setTextFormat(Qt.TextFormat.RichText)
        self.info_label_2.setStyleSheet(
            "color: #ffcc00; font-size: 11px; font-weight: bold; padding: 2px 8px; "
            "background-color: #0a0a0a; border: 1px solid #ffcc00; border-radius: 4px;")
        self.info_label_2.setWordWrap(False)
        self.info_label_2.setMinimumWidth(0)
        info_row_2.addWidget(self.info_label_2)

        info_row_2.addStretch()

        self.hint_label = QLabel("🔑 End:Live | R:Reset | S:SMC | D:Részlet | H:Horiz | P:Árak")
        self.hint_label.setStyleSheet("color: #777; font-size: 10px; padding: 2px 6px;")
        self.hint_label.setWordWrap(False)
        self.hint_label.setMinimumWidth(0)
        info_row_2.addWidget(self.hint_label)

        self.resize_label = QLabel("")
        self.resize_label.setStyleSheet("color: #ffcc00; font-size: 10px; padding: 2px 6px;")
        self.resize_label.setWordWrap(False)
        self.resize_label.setMinimumWidth(0)
        info_row_2.addWidget(self.resize_label)

        info_layout.addLayout(info_row_2)

        # 3. sor: Parancsnok Szemüveg HUD (62d Fa + MTF + 30d Mély-L2 TCN 3p/5p + DOM csapda státusz)
        self.cmd_hud_label = QLabel(format_commander_hud_html(None))
        self.cmd_hud_label.setTextFormat(Qt.TextFormat.RichText)
        self.cmd_hud_label.setStyleSheet(
            "color: #cbd5e1; font-size: 11px; padding: 2px 8px; "
            "background-color: #0d1117; border: 1px solid #1e3a5f; border-radius: 4px;"
        )
        self.cmd_hud_label.setWordWrap(False)
        self.cmd_hud_label.setMinimumWidth(0)
        info_layout.addWidget(self.cmd_hud_label)

        layout.addLayout(info_layout)

        # === TIMEFRAME GOMBSOR (TV-style, kompakt 16:9 sáv) ===
        tf_bar = QHBoxLayout()
        tf_bar.setContentsMargins(4, 2, 4, 2)
        tf_bar.setSpacing(3)

        tf_label = QLabel("TF:")
        tf_label.setStyleSheet("color: #888; font-size: 11px; padding: 1px 4px;")
        tf_label.setMinimumWidth(0)
        tf_bar.addWidget(tf_label)
        self._tf_buttons = {}
        for tf_key in ['1m', '2m', '3m', '5m', '15m', '30m', '1H']:
            btn = QPushButton(tf_key)
            btn.setCheckable(True)
            btn.setFixedWidth(36)
            btn.setStyleSheet(
                "QPushButton { color: #ccc; background-color: #1a1a1a; border: 1px solid #333; "
                "border-radius: 3px; padding: 3px 2px; font-size: 11px; font-weight: bold; }"
                "QPushButton:checked { color: #fff; background-color: #2962ff; border: 1px solid #2962ff; }")
            btn.clicked.connect(lambda checked, k=tf_key: self._change_timeframe(k))
            self._tf_buttons[tf_key] = btn
            tf_bar.addWidget(btn)
        self._tf_buttons['1m'].setChecked(True)

        # HTF Zónák és Sávok ki/bekapcsoló gomb
        self.btn_htf_toggle = QPushButton("🌐 SMC: KI")
        self.btn_htf_toggle.setCheckable(True)
        self.btn_htf_toggle.setMinimumWidth(0)
        self.btn_htf_toggle.setStyleSheet(
            "QPushButton { color: #aaa; background-color: #1a1a1a; border: 1px solid #444; "
            "border-radius: 3px; padding: 3px 6px; font-size: 11px; font-weight: bold; margin-left: 4px; }"
            "QPushButton:checked { color: #fff; background-color: #f57c00; border: 1px solid #ffa726; }"
        )
        self.btn_htf_toggle.clicked.connect(self._on_toggle_htf)
        tf_bar.addWidget(self.btn_htf_toggle)

        # Részletgazdagság / Zajszűrő kapcsoló gomb
        self.btn_detail_mode = QPushButton("🎚️ NORMÁL")
        self.btn_detail_mode.setMinimumWidth(0)
        self.btn_detail_mode.setStyleSheet(
            "QPushButton { color: #e0e0e0; background-color: #212121; border: 1px solid #555; "
            "border-radius: 3px; padding: 3px 6px; font-size: 11px; font-weight: bold; margin-left: 2px; }"
            "QPushButton:hover { background-color: #333; color: #fff; }"
        )
        self.btn_detail_mode.setToolTip("Részletgazdagság váltása (ALAP -> NORMÁL -> SZŰRT -> TELJES)\nJobb klikk: közvetlen választás (Gyorsbillentyű: D)")
        self.btn_detail_mode.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.btn_detail_mode.customContextMenuRequested.connect(self._show_detail_menu)
        self.btn_detail_mode.clicked.connect(self._cycle_detail_mode)
        tf_bar.addWidget(self.btn_detail_mode)

        # Visszakeresési Horizont / Időablak választó gomb (AUTO / 30m / 60m / 120m / 6h / 1d / 3d / week / max)
        self.btn_horizon_mode = QPushButton("⚡ AUTO")
        self.btn_horizon_mode.setMinimumWidth(0)
        self.btn_horizon_mode.setStyleSheet(
            "QPushButton { color: #fff; background-color: #1a2332; border: 1px solid #777; "
            "border-radius: 3px; padding: 3px 6px; font-size: 11px; font-weight: bold; margin-left: 2px; }"
        )
        self.btn_horizon_mode.setToolTip("Visszakeresési horizont (AUTO -> 30m -> 60m -> 120m -> 6h -> 1d -> 3d -> week -> max)\nAjánlott BTC M5-ön: ⚡ AUTO vagy ⏱️ 6ó\nJobb klikk: közvetlen választás (Gyorsbillentyű: H)")
        self.btn_horizon_mode.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.btn_horizon_mode.customContextMenuRequested.connect(self._show_horizon_menu)
        self.btn_horizon_mode.clicked.connect(self._cycle_horizon_mode)
        tf_bar.addWidget(self.btn_horizon_mode)

        # Árfolyam címkék ki/bekapcsoló gomb a szinteken és dobozokon
        self.btn_price_labels = QPushButton("🏷️ Árak: BE")
        self.btn_price_labels.setMinimumWidth(0)
        self.btn_price_labels.setStyleSheet(
            "QPushButton { color: #fff; background-color: #00695c; border: 1px solid #26a69a; "
            "border-radius: 3px; padding: 3px 6px; font-size: 11px; font-weight: bold; margin-left: 2px; }"
            "QPushButton:hover { background-color: #00897b; }"
        )
        self.btn_price_labels.setToolTip("Árfolyam címkék megjelenítése / elrejtése a szinteken és dobozokon (Gyorsbillentyű: P)")
        self.btn_price_labels.clicked.connect(self._toggle_price_labels)
        tf_bar.addWidget(self.btn_price_labels)

        # SMC Kézikönyv & Tankönyv megnyitása gomb
        self.btn_smc_guide = QPushButton("📖 Útmutató")
        self.btn_smc_guide.setMinimumWidth(0)
        self.btn_smc_guide.setStyleSheet(
            "QPushButton { color: #e0e0e0; background-color: #1a2332; border: 1px solid #2962ff; "
            "border-radius: 3px; padding: 3px 6px; font-size: 11px; font-weight: bold; margin-left: 2px; }"
            "QPushButton:hover { background-color: #2962ff; color: #ffffff; }"
        )
        self.btn_smc_guide.clicked.connect(self._open_smc_guide)
        tf_bar.addWidget(self.btn_smc_guide)

        tf_bar.addStretch()
        layout.addLayout(tf_bar)

        # === FŐ CHART (100% magasság — nincs subchart) ===
        # toolbox=False: a library ToolBox-át NE a konstruktorban hozzuk létre (az túl
        # korán hívja createToolBox()-ot, amikor commandFunctions még undefined → JS
        # hiba: s.push is not a function → minden későbbi JS hívás (applyOptions,
        # updatePoints) meghal. Helyette a chart inicializálása UTÁN JS-ben létrehozzuk
        # a ToolBox-ot (new Lib.ToolBox(...)), ami csak a _drawingTool drag motort
        # aktiválja — a toolbar UI div sosem adódik a DOM-hoz (nem kell elrejteni).
        self.chart = QtChart(inner_width=1, inner_height=1.0, toolbox=False)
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

        # === ToolBox drag motor aktiválása (pending vonalak drag-elhetősége) ===
        # A library toolbox=False (konstruktorban nem hozzuk létre, mert az túl korán
        # hívja createToolBox()-ot → commandFunctions undefined → JS crash).
        # Itt, a chart inicializálása UTÁN, JS-ben létrehozzuk a ToolBox-ot
        # (Lib.ToolBox = class P) üres [] commandFunctions-szal. Ez létrehozza a
        # _drawingTool (class y) objektumot, ami subscribeCrosshairMove-al figyeli
        # az egeret és _handleHoverInteraction-t hív minden horizontal_line-ra.
        # A toolbar UI div sosem adódik a DOM-hoz (csak a P példányt hozzuk létre,
        # nem hívjuk a createToolBox() metódust ami div.appendChild() -t csinálna).
        # A horizontal_line(func=...) hívások (drawings.py:110) toolBox?.addNewDrawing()
        # proxy-n keresztül hozzáadják a drawing-ot a _drawingTool._drawings tömbhöz.
        self.chart.run_script(f'''
        if (typeof Lib !== 'undefined' && Lib.ToolBox) {{
            window['{_main_id}'].toolBox = new Lib.ToolBox(
                'window.{_main_id}',
                window['{_main_id}'].chart,
                window['{_main_id}'].series,
                []
            );
            console.log('[ToolBox] ✅ Drag motor aktiválva (_drawingTool + subscribeCrosshairMove)');
        }} else {{
            console.error('[ToolBox] ❌ HIBA: Lib vagy Lib.ToolBox nem elérhető!');
        }}
        ''')
        print(f"[TV-Chart] ✅ ToolBox drag motor aktiválva (pending vonalak drag-elhetők)", flush=True)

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
            for i in range(100)
        ]
        self.pos_short_lines = [
            self.chart.horizontal_line(0.0, color='firebrick', width=2, style='solid', text=f'E{i+1}')
            for i in range(100)
        ]
        # Pending LIMIT vonalak (PG — BUY_LIMIT/SELL_LIMIT) — DRAG-ELHETŐ
        self.pending_limit_long = [
            self.chart.horizontal_line(0.0, color='forestgreen', width=1, style='dashed', text=f'PG{i+1}', func=self._on_pending_drag)
            for i in range(50)
        ]
        self.pending_limit_short = [
            self.chart.horizontal_line(0.0, color='firebrick', width=1, style='dashed', text=f'PG{i+1}', func=self._on_pending_drag)
            for i in range(50)
        ]
        # Pending STOP vonalak (PS — BUY_STOP/SELL_STOP) — DRAG-ELHETŐ
        self.pending_stop_long = [
            self.chart.horizontal_line(0.0, color='forestgreen', width=1, style='dashed', text=f'PS{i+1}', func=self._on_pending_drag)
            for i in range(50)
        ]
        self.pending_stop_short = [
            self.chart.horizontal_line(0.0, color='firebrick', width=1, style='dashed', text=f'PS{i+1}', func=self._on_pending_drag)
            for i in range(50)
        ]
        # Ár-változás követés (price cache) a pozíció/pending/bid/SR vonalakhoz.
        # Csak akkor hívunk line.update()-et, ha az ár ténylegesen MEGVÁLTOZOTT.
        # A belépési árak RÖGZÍTETTEK — nem változnak tick-ről tick-re.
        # Korábban _sync_lines minden aktív pozíciót frissített minden tick-nél
        # (még ha az ár nem is változott) → ~30,000 felesleges updatePoints JS
        # hívás 27 perc alatt → Chromium JS halom felhalmozódás → Zygote halál.
        # Most: price cache dict (index → utolsó küldött ár). Csak ár-változás =
        # IPC. Belépési árak fixek → első megjelenítés után 0 update/tick.
        self._pc_pos_long = {}
        self._pc_pos_short = {}
        self._pc_pend_limit_long = {}
        self._pc_pend_limit_short = {}
        self._pc_pend_stop_long = {}
        self._pc_pend_stop_short = {}
        self._ticket_to_line_pl = {}  # ticket -> line (pending limit long)
        self._ticket_to_line_ps = {}  # ticket -> line (pending limit short)
        self._ticket_to_line_sl = {}  # ticket -> line (pending stop long)
        self._ticket_to_line_ss = {}  # ticket -> line (pending stop short)
        self._pc_bid = 0.0
        self._pc_sr = {}  # SR vonal key → utolsó ár



        # === LEGEND (OHLC) & PRECISION ===
        # Az INSTRUMENT env-ből vesszük a kezdő symbol-t (konzisztencia).
        # A bridge első tick-nél felülírja a valós symbol-lal (data['symbol']).
        # Korábban hardcoded 'XAUUSD' volt — BTCUSD chart tévesen XAUUSD-t mutatott.
        self._symbol = os.environ.get('INSTRUMENT', 'XAUUSD').upper()
        self._decimals = get_symbol_precision(self._symbol)
        self._precision_applied = False
        self.chart.legend(visible=True, ohlc=True, percent=False, lines=False,
                          color='rgb(191, 195, 203)', font_size=12, text=self._symbol)

        # === HTF MACRO CHART OVERLAY RÉTEG ===
        self._htf_coordinator = HTFMacroCoordinator(symbol=self._symbol)
        self._htf_overlay = HTFChartOverlay(self, coordinator=self._htf_coordinator)
        self._smc_busy = False
        self._last_smc_refresh_ts = 0.0
        self.smc_overlay_ready.connect(self._apply_smc_overlay_result)

        # === KEY BINDINGS ===
        self.shortcut_end = QShortcut(QKeySequence("End"), self)
        self.shortcut_end.activated.connect(self._scroll_to_realtime)
        self.shortcut_r = QShortcut(QKeySequence("R"), self)
        self.shortcut_r.activated.connect(self._reset_zoom)
        self.shortcut_h = QShortcut(QKeySequence("H"), self)
        self.shortcut_h.activated.connect(self._cycle_horizon_mode)
        self.shortcut_d = QShortcut(QKeySequence("D"), self)
        self.shortcut_d.activated.connect(self._cycle_detail_mode)
        self.shortcut_p = QShortcut(QKeySequence("P"), self)
        self.shortcut_p.activated.connect(self._toggle_price_labels)
        self.shortcut_s = QShortcut(QKeySequence("S"), self)
        self.shortcut_s.activated.connect(self._on_toggle_htf)


        # === ZMQ THREAD ===
        self.zmq_thread = ZMQReceiverThread(port=ZMQ_PORT, host=ZMQ_HOST)
        self.zmq_thread.data_received.connect(self.on_data)

        # === ZMQ PUSH socket (pending order drag → bridge 5558 → EA TCP) ===
        # Aszinkron: PUSH non-blocking, nem blokkolja a UI-t.
        # A bridge ModifyOrderServer (PULL) fogadja és továbbítja az EA-nak.
        self._modify_ctx = zmq.Context()
        self._modify_socket = self._modify_ctx.socket(zmq.PUSH)
        self._modify_socket.setsockopt(zmq.LINGER, 0)
        self._modify_socket.connect(f'tcp://{ZMQ_HOST}:{ZMQ_MODIFY_PORT}')
        print(f'[Chart] ✅ Pending drag modify PUSH → {ZMQ_HOST}:{ZMQ_MODIFY_PORT}', flush=True)

        # === DRAG DEBOUNCE TIMER ===
        # Glitch-szűrés: a lightweight_charts JS callback mouseup-ra hívódik
        # (egyszer drag = egyszer callback). 50ms csak biztonsági rés a ritka
        # JS double-fire ellen. A korábbi 250ms túl sok volt — a drag-ok 1.7-11s
        # különbséggel jönnek, nincs mit egyesíteni. A 374ms broker round-trip
        # (IC Markets EU fix) nem csökkenthető, de a 250→50ms váltás ~200ms
        # javulást hoz a teljes élményen (724ms → ~524ms).
        self._drag_timer = QTimer(self)
        self._drag_timer.setSingleShot(True)
        self._drag_timer.setInterval(100)
        self._drag_timer.timeout.connect(self._flush_pending_drag)
        self._pending_drags = {}  # line -> (line, old_price, new_price, ticket) - multi-drag támogatás

        # === loadFinished: (1) ResizeObserver, (2) precision, (3) history, (4) ZMQ start, (5) diag ===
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
            self._apply_precision(self._decimals)
            QTimer.singleShot(500, self._load_history)
            QTimer.singleShot(1500, self.zmq_thread.start)
            QTimer.singleShot(3000, self._periodic_diag)
            # Watchdog timer — 5s-onként figyeli hogy a chart él-e
            # (a 'chart eltűnik 5 perc múlta' hiba diagnosztikája)
            self.last_chart_update_ts = time.time()  # init = most
            self.watchdog_timer = QTimer(self)
            self.watchdog_timer.timeout.connect(self._watchdog)
            self.watchdog_timer.start(15000)  # 15s (callback timeout 10s-sel → max 25s detektálás)
            # === V8 GARBAGE COLLECTION TIMER (zygote crash fix kiegészítés) ===
            # A V8 JS engine heap akkumulálódik (LW Charts cache + _debugLog).
            # Periodikus gc() 2 percenként tisztítja a felesleget.
            self._gc_timer = QTimer(self)
            self._gc_timer.timeout.connect(self._force_v8_gc)
            self._gc_timer.start(120000)  # 2 percenként V8 GC

            # === SMC & HTF PERIODIKUS AUTO-REFRESH IDŐZÍTŐ (45s) ===
            self._overlay_auto_timer = QTimer(self)
            self._overlay_auto_timer.timeout.connect(self._on_candle_close_refresh_overlay)
            self._overlay_auto_timer.start(45000)  # 45 másodpercenként háttérszálon történő frissítés

            # === PARANCSNOK SZEMÜVEG HUD IDŐZÍTŐ (1.5s) ===
            self._cmd_hud_timer = QTimer(self)
            self._cmd_hud_timer.timeout.connect(self._refresh_commander_hud)
            self._cmd_hud_timer.start(1500)
            self._refresh_commander_hud()

        self.chart.get_webview().loadFinished.connect(_on_load_finished)

    def _apply_precision(self, prec: int):
        """Beállítja a chart tizedesjegy-pontosságát és minMove értékét."""
        self._decimals = prec
        min_move = 1 / (10 ** prec)
        _main_id = self.chart.id.replace('window.', '')
        js = f'''
        (function() {{
            var mainChart = window['{_main_id}'];
            if (mainChart && mainChart.series) {{
                mainChart.series.applyOptions({{
                    priceFormat: {{
                        type: 'price',
                        precision: {prec},
                        minMove: {min_move}
                    }}
                }});
                return true;
            }}
            return false;
        }})();
        '''
        try:
            self.chart.run_script(js)
            self._precision_applied = True
            print(f"[TV-Chart] 🎯 Precision frissítve: {prec} tizedesjegy (minMove={min_move:.5f})", flush=True)
        except Exception as e:
            print(f"[TV-Chart] precision állítás hiba: {e}", flush=True)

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
                    'volume': float(row.get('tick_volume', row.get('volume', 1.0))),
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
            # Volume oszlop kizárása a chart megjelenítésből (nem kellenek alsó histogram oszlopok)
            self.chart.set(chart_df.drop(columns=['volume'], errors='ignore'))
            self.last_m1_time = bars[-1]['time']
            self._prev_bar_time = chart_df.iloc[-1]['time']
            sample_p = float(chart_df.iloc[-1]['close'])
            prec = get_symbol_precision(self._symbol, sample_p)
            self._apply_precision(prec)
            print(f"[TV-Chart] ✅ History betöltve: {len(chart_df)} gyertya (tf={self._tf_key}, dec={self._decimals}) "
                  f"({chart_df.iloc[0]['time']} → {chart_df.iloc[-1]['time']})", flush=True)

            # window._nBars frissítése (auto-scrollhoz)
            _n_bars = len(chart_df)
            _main_id = self.chart.id.replace('window.', '')
            self.chart.run_script(f'''
            window._nBars = {_n_bars};
            (function() {{
                var mainChart = window['{_main_id}'];
                if (mainChart && mainChart.volumeSeries) {{
                    mainChart.volumeSeries.applyOptions({{ visible: false }});
                    mainChart.volumeSeries.setData([]);
                }}
            }})();
            ''')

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
            # SMC & HTF Snapshot inicializálása a betöltött adatokból
            if hasattr(self, '_htf_overlay') and self._htf_overlay:
                self._htf_overlay.update_chart_data(chart_df, tf_key=self._tf_key)
        except Exception as e:
            print(f"[TV-Chart] History betöltés hiba: {e}", flush=True)
            self.info_label_1.setText(f"❌ History hiba: {e}")

    def get_current_chart_df(self) -> pd.DataFrame:
        """Visszaadja a charton jelenleg megjelenített gyertyák DataFrame-jét."""
        try:
            if self._tf_key == '1m':
                bars = getattr(self, '_m1_bars', [])
                return pd.DataFrame(bars) if bars else pd.DataFrame()
            else:
                if hasattr(self, '_tf_agg') and self._tf_agg and self._tf_agg.bars:
                    return pd.DataFrame(self._tf_agg.bars)
                bars = getattr(self, '_m1_bars', [])
                if bars and hasattr(self, '_tf_agg') and self._tf_agg:
                    return pd.DataFrame(self._tf_agg.rebuild_from_m1(bars))
        except Exception:
            pass
        return pd.DataFrame()

    # === HTF MACRO & SMC MIKRO OVERLAY VEZÉRLÉS ===
    def _on_toggle_htf(self):
        """SMC & HTF Sávok réteg ki- és bekapcsolása (Toggle)."""
        if not hasattr(self, '_htf_overlay') or not self._htf_overlay:
            return
        is_on = self._htf_overlay.toggle_visibility()
        if is_on:
            self.btn_htf_toggle.setText("🌐 SMC: BE")
            self.btn_htf_toggle.setChecked(True)
            chart_df = self.get_current_chart_df()
            if not chart_df.empty:
                self._htf_overlay.update_chart_data(chart_df, tf_key=self._tf_key)
            if self._htf_overlay.micro_snapshot:
                bias = self._htf_overlay.micro_snapshot.get('local_bias', '')
                fibo = self._htf_overlay.micro_snapshot.get('fibo', {})
                l_low = fibo.get('local_low', 0.0)
                l_high = fibo.get('local_high', 0.0)
                dec = getattr(self, '_decimals', 2)
                self.info_label_1.setText(f"🌐 [SMC {self._tf_key.upper()} BE] Bias: {bias} | Helyi sáv: {l_low:.{dec}f} - {l_high:.{dec}f}")
        else:
            self.btn_htf_toggle.setText("🌐 SMC: KI")
            self.btn_htf_toggle.setChecked(False)

    def _set_detail_mode(self, mode: str):
        """Közvetlenül beállítja a részletgazdagság / zajszűrő módot."""
        if not hasattr(self, '_htf_overlay') or not self._htf_overlay:
            return
        configs = {
            'alap': ("🎚️ ALAP", "#2e7d32"),
            'normal': ("🎚️ NORMÁL", "#1565c0"),
            'filtered': ("🎚️ SZŰRT", "#7b1fa2"),
            'micro': ("🎚️ TELJES", "#e65100")
        }
        btn_txt, btn_col = configs.get(mode, configs['normal'])
        self._htf_overlay.set_detail_mode(mode)
        self.btn_detail_mode.setText(btn_txt)
        self.btn_detail_mode.setStyleSheet(
            f"QPushButton {{ color: #fff; background-color: {btn_col}; border: 1px solid #777; "
            "border-radius: 3px; padding: 3px 6px; font-size: 11px; font-weight: bold; margin-left: 2px; }}"
        )
        self.info_label_1.setText(f"🎚️ [RÉSZLETGAZDAGSÁG] Módosítva: {mode.upper()} | Horizont: Adaptív")

    def _cycle_detail_mode(self):
        """Körkörösen váltja a részletgazdagság módját: ALAP -> NORMÁL -> SZŰRT -> TELJES."""
        if not hasattr(self, '_htf_overlay') or not self._htf_overlay:
            return
        curr_mode = getattr(self._htf_overlay, 'detail_mode', 'normal')
        cycle = {'alap': 'normal', 'normal': 'filtered', 'filtered': 'micro', 'micro': 'alap'}
        new_mode = cycle.get(curr_mode, 'normal')
        self._set_detail_mode(new_mode)

    def _show_detail_menu(self, pos):
        """Jobb klikkes közvetlen választó menü a részletgazdagsághoz."""
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background-color: #1e1e1e; color: #fff; border: 1px solid #555; padding: 4px; } "
            "QMenu::item { padding: 6px 20px; font-size: 11px; } "
            "QMenu::item:selected { background-color: #2962ff; }"
        )
        a_alap = menu.addAction("🟢 ALAP (Minimum belépési szintek & dobozok)")
        a_norm = menu.addAction("🔵 NORMÁL (Kiegyensúlyozott standard)")
        a_szurt = menu.addAction("🟣 SZŰRT (Intézményi zónák & H1 horgonyok)")
        a_teljes = menu.addAction("🟠 TELJES (Minden mikro fraktál és zaj)")

        action = menu.exec(self.btn_detail_mode.mapToGlobal(pos))
        if action == a_alap:
            self._set_detail_mode('alap')
        elif action == a_norm:
            self._set_detail_mode('normal')
        elif action == a_szurt:
            self._set_detail_mode('filtered')
        elif action == a_teljes:
            self._set_detail_mode('micro')

    def _set_horizon_mode(self, mode: str):
        """Közvetlenül beállítja a visszakeresési horizontot."""
        if not hasattr(self, '_htf_overlay') or not self._htf_overlay:
            return
        configs = {
            'auto': ("⚡ AUTO", "#1a2332"),
            '30m': ("⏱️ 30p", "#00838f"),
            '60m': ("⏱️ 60p", "#0097a7"),
            '120m': ("⏱️ 120p", "#00acc1"),
            '6h': ("⏱️ 6ó", "#00897b"),
            '1d': ("⏱️ 1n", "#00695c"),
            '3d': ("⏱️ 3n", "#e65100"),
            'week': ("⏱️ 1h", "#4a148c"),
            'max': ("⏱️ MAX", "#283593")
        }
        btn_txt, btn_col = configs.get(mode, configs['auto'])
        self._htf_overlay.set_lookback_mode(mode)
        self.btn_horizon_mode.setText(btn_txt)
        self.btn_horizon_mode.setStyleSheet(
            f"QPushButton {{ color: #fff; background-color: {btn_col}; border: 1px solid #777; "
            "border-radius: 3px; padding: 3px 6px; font-size: 11px; font-weight: bold; margin-left: 2px; }}"
        )
        self.info_label_1.setText(f"⏱️ [HORIZONT] Módosítva: {mode.upper()} | Ray-Casting szintek újraszámolva")

    def _cycle_horizon_mode(self):
        """Körkörösen váltja a visszakeresési horizontot: AUTO -> 30m -> 60m -> 120m -> 6h -> 1d -> 3d -> week -> max."""
        if not hasattr(self, '_htf_overlay') or not self._htf_overlay:
            return
        curr_mode = getattr(self._htf_overlay, 'lookback_mode', 'auto')
        cycle = {
            'auto': '30m',
            '30m': '60m',
            '60m': '120m',
            '120m': '6h',
            '6h': '1d',
            '1d': '3d',
            '3d': 'week',
            'week': 'max',
            'max': 'auto'
        }
        new_mode = cycle.get(curr_mode, 'auto')
        self._set_horizon_mode(new_mode)

    def _show_horizon_menu(self, pos):
        """Jobb klikkes közvetlen választó menü a visszakeresési horizonthoz."""
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background-color: #1e1e1e; color: #fff; border: 1px solid #555; padding: 4px; } "
            "QMenu::item { padding: 6px 20px; font-size: 11px; } "
            "QMenu::item:selected { background-color: #2962ff; }"
        )
        opts = [
            ("auto", "⚡ AUTO (Parancsnok: 1n–3n H1 + OB/FVG)"),
            ("30m", "⏱️ 30 PERC (Csak mikro skalp — H1 OB nélkül)"),
            ("60m", "⏱️ 60 PERC (Csak mikro skalp — H1 OB nélkül)"),
            ("120m", "⏱️ 120 PERC (2ó mikro + 12ó H1 OB/FVG)"),
            ("6h", "⏱️ 6 ÓRA (Ajánlott BTC M5: 72 bár + H1 OB/FVG)"),
            ("1d", "⏱️ 1 NAP (24 óra H1 likviditás)"),
            ("3d", "⏱️ 3 NAP (72 óra)"),
            ("week", "⏱️ 1 HÉT"),
            ("max", "🏛️ ARCHÍVUM (Összes adat)")
        ]
        actions = {}
        for key, label in opts:
            actions[menu.addAction(label)] = key

        action = menu.exec(self.btn_horizon_mode.mapToGlobal(pos))
        if action in actions:
            self._set_horizon_mode(actions[action])

    def _toggle_price_labels(self):
        """Ki- és bekapcsolja a szintekhez és dobozokhoz tartozó árfolyamok kijelzését."""
        if not hasattr(self, '_htf_overlay') or not self._htf_overlay:
            return
        curr_state = getattr(self._htf_overlay, 'show_price_labels', True)
        new_state = not curr_state
        self._htf_overlay.set_show_price_labels(new_state)
        if new_state:
            self.btn_price_labels.setText("🏷️ Árak: BE")
            self.btn_price_labels.setStyleSheet(
                "QPushButton { color: #fff; background-color: #00695c; border: 1px solid #26a69a; "
                "border-radius: 3px; padding: 3px 6px; font-size: 11px; font-weight: bold; margin-left: 2px; }"
                "QPushButton:hover { background-color: #00897b; }"
            )
            self.info_label_1.setText("🏷️ [ÁR CÍMKÉK] BEKAPCSOLVA: Minden szinten és dobozon látszik az árfolyam")
        else:
            self.btn_price_labels.setText("🏷️ Árak: KI")
            self.btn_price_labels.setStyleSheet(
                "QPushButton { color: #aaa; background-color: #263238; border: 1px solid #455a64; "
                "border-radius: 3px; padding: 3px 6px; font-size: 11px; font-weight: bold; margin-left: 2px; }"
                "QPushButton:hover { background-color: #37474f; }"
            )
            self.info_label_1.setText("🏷️ [ÁR CÍMKÉK] KIKAPCSOLVA: Tiszta grafikon, csak szintnevek és sávok")

    def _on_candle_close_refresh_overlay(self, force: bool = False):
        """Gyertyazáráskor és periodikusan hívódik: háttérszálon számolja újra az SMC réteget (UI fagyás nélkül)."""
        if not (hasattr(self, '_htf_overlay') and self._htf_overlay and self._htf_overlay.is_visible):
            return
        if getattr(self, '_smc_busy', False):
            return
        now = time.time()
        if (not force) and (now - getattr(self, '_last_smc_refresh_ts', 0.0)) < 12.0:
            return

        m1_bars = getattr(self, '_m1_bars', None) or []
        if not m1_bars:
            return
        tf_key = getattr(self, '_tf_key', '1m')
        if tf_key == '1m':
            chart_copy = list(m1_bars)
            m1_copy = chart_copy
        else:
            m1_copy = list(m1_bars)
            agg = getattr(self, '_tf_agg', None)
            chart_copy = list(agg.bars) if (agg and getattr(agg, 'bars', None)) else m1_copy
        if not chart_copy:
            return

        tf_bars_map = {'1m': 180, '2m': 140, '3m': 110, '5m': 90, '15m': 90, '30m': 70, '1H': 70}
        vis_bars = tf_bars_map.get(tf_key, 90)
        self._smc_busy = True
        self._last_smc_refresh_ts = now

        def _worker():
            payload = None
            try:
                payload = self._htf_overlay.compute_async_payload(
                    chart_copy, m1_copy, tf_key=tf_key, visible_bars=vis_bars
                )
            except Exception as e:
                print(f"[TV-Chart] ⚠️ SMC háttérszámítás hiba: {e}", flush=True)
            finally:
                self.smc_overlay_ready.emit(payload)

        threading.Thread(target=_worker, daemon=True).start()

    def _apply_smc_overlay_result(self, payload):
        """Főszálon alkalmazza az előszámolt SMC pillanatképet egyetlen JS batch-ben."""
        self._smc_busy = False
        if not payload:
            return
        try:
            self._htf_overlay.apply_computed_payload(payload)
            print(
                f"[TV-Chart] 🔄 SMC réteg frissítve ({str(payload.get('tf_key', self._tf_key)).upper()}, "
                f"{int(payload.get('n_bars', 0))} bars, ár: {float(payload.get('last_close', 0.0)):.2f})",
                flush=True,
            )
        except Exception as e:
            print(f"[TV-Chart] ⚠️ SMC apply hiba: {e}", flush=True)

    def _open_smc_guide(self):
        """Megnyitja a részletes SMC Intézményi Kereskedési Tankönyv és Rendszerkézikönyv ablakot (színes szimbólumokkal)."""
        from PyQt6.QtWidgets import QDialog, QVBoxLayout, QTextBrowser, QPushButton
        from PyQt6.QtCore import Qt
        if hasattr(self, '_guide_dialog') and self._guide_dialog is not None and self._guide_dialog.isVisible():
            self._guide_dialog.raise_()
            self._guide_dialog.activateWindow()
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("📚 Smart Money Concepts (SMC) Intézményi Kereskedési Tankönyv")
        dialog.resize(960, 760)
        dialog.setStyleSheet("background-color: #12151c; color: #d1d4dc;")
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        browser = QTextBrowser()
        browser.setOpenExternalLinks(True)
        browser.setStyleSheet("""
            QTextBrowser {
                background-color: #12151c;
                color: #d1d4dc;
                font-family: 'Segoe UI', 'Ubuntu', 'Roboto', sans-serif;
                font-size: 13px;
                line-height: 1.6;
                padding: 16px;
                border: 1px solid #2a2e39;
                border-radius: 6px;
            }
        """)
        guide_path = '/data/LGBM_copilot/docs/SMC_USER_GUIDE.md'
        if os.path.exists(guide_path):
            try:
                with open(guide_path, 'r', encoding='utf-8') as f:
                    md_text = f.read()
                try:
                    import markdown
                    body_html = markdown.markdown(md_text, extensions=['tables', 'fenced_code'])
                    full_html = f"""
                    <html><head><style>
                        body {{ background-color: #12151c; color: #d1d4dc; font-family: 'Segoe UI', 'Ubuntu', sans-serif; font-size: 13px; line-height: 1.55; }}
                        h1 {{ color: #ffffff; border-bottom: 1px solid #2a2e39; padding-bottom: 6px; font-size: 20px; }}
                        h2 {{ color: #e0e0e0; border-bottom: 1px solid #232834; padding-bottom: 4px; margin-top: 20px; font-size: 16px; }}
                        h3 {{ color: #cfd8dc; margin-top: 14px; font-size: 14px; }}
                        table {{ width: 100%; border-collapse: collapse; margin: 10px 0 16px 0; background-color: #161a23; }}
                        th {{ background-color: #1e2430; color: #e0e0e0; text-align: left; padding: 7px 10px; border: 1px solid #2a2e39; }}
                        td {{ padding: 6px 10px; border: 1px solid #232834; vertical-align: top; }}
                        code, pre {{ background-color: #1a1f2b; color: #b0bec5; padding: 2px 5px; border-radius: 3px; font-family: monospace; }}
                        pre {{ padding: 10px; border: 1px solid #2a2e39; }}
                        hr {{ border: none; border-top: 1px solid #2a2e39; margin: 16px 0; }}
                    </style></head><body>{body_html}</body></html>
                    """
                    browser.setHtml(full_html)
                except ImportError:
                    browser.setMarkdown(md_text)
            except Exception as e:
                browser.setText(f"Hiba az útmutató beolvasásakor: {e}")
        else:
            browser.setText("Az SMC_USER_GUIDE.md nem található.")

        layout.addWidget(browser)

        btn_close = QPushButton("Bezárás")
        btn_close.setStyleSheet("""
            QPushButton {
                background-color: #2a2e39;
                color: #ffffff;
                padding: 6px 18px;
                border: 1px solid #3b4252;
                border-radius: 4px;
                font-weight: bold;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #3b4252;
            }
        """)
        btn_close.clicked.connect(dialog.accept)
        layout.addWidget(btn_close, alignment=Qt.AlignmentFlag.AlignRight)

        dialog.show()
        self._guide_dialog = dialog

    # === PENDING ORDER DRAG → MT5 MODIFY ===
    # A felhasználó drag-eli a pending vonalat a chart-on.
    # A lightweight_charts JS meghívja a func callback-et az új árral.
    # A callback ZMQ PUSH → bridge (5558) → TCP → EA SocketRead → OrderModify.

    def _on_pending_drag(self, chart, line):
        """Drag callback — pending vonal áthúzásakor hívódik.
        line.price = új ár (a drag után)
        line._last_known_price = eredeti ár (az EA által küldött, a _sync_lines-ben beállítva)
        line._ticket = rendelés egyedi MT5 ticketje
        DEBOUNCE + MULTI-DRAG:
        Dictionary-ben tároljuk vonalanként, így több pozíció mozgatása nem írja felül egymást.
        Anti-Snapback Lock: a vonalat 2.5 másodpercig lezárjuk, hogy az MT5-ből érkező régebbi
        tick-ek ne ránthassák vissza az eredeti árára a megerősítés megérkezése előtt.
        """
        new_price = line.price
        old_price = getattr(line, '_last_known_price', 0.0)
        ticket = getattr(line, '_ticket', 0)
        if old_price <= 0 or new_price <= 0 or ticket <= 0:
            return  # 0.0 árú vagy gazdátlan vonal — ignore
        if abs(old_price - new_price) < 1e-9:
            return  # nem változott (float precision)

        # Optimistic Lock: az MT5 bejövő tickjei 3.0s-ig NEM írhatják felül a húzott új árat
        line._drag_lock_until = time.time() + 3.0
        line._target_price = new_price
        line._drag_old_price = old_price

        # Ha több egymáson fekvő vonal egyszerre kapná el ugyanazt az egéreseményt,
        # csak az elsőt módosítjuk, a többi marad a helyén!
        for ex_line, ex_old, ex_new, _ in self._pending_drags.values():
            if abs(ex_old - old_price) < 1e-9 and abs(ex_new - new_price) < 1e-9:
                return  # Ezt az egérmozgást már feldolgozzuk egy vonalra

        # Vonalankénti tárolás (több pozíció mozgatása nem veszik el)
        self._pending_drags[line] = (line, old_price, new_price, ticket)
        self._drag_timer.start()  # (re)start 50ms countdown (glitch filter)

    def _flush_pending_drag(self):
        """Debounce timer lejárt (50ms nyugalom) — küldjük a felhalmozott MODIFY-kat.
        Több pozíció együttes mozgatásakor mindegyik módosítás kiküldésre kerül.
        """
        if not self._pending_drags:
            return
        drags = list(self._pending_drags.values())
        self._pending_drags.clear()

        for line, old_price, new_price, ticket in drags:
            print(f'[Chart] 🖱️ Pending drag (debounced 50ms): ticket={ticket} {old_price:.{self._decimals}f} → {new_price:.{self._decimals}f} [ts={time.time():.3f}]', flush=True)
            self._send_modify(line, old_price, new_price, ticket)
            line._last_known_price = new_price

    def _send_modify(self, line, old_price, new_price, ticket=0):
        """MODIFY parancs küldése a bridge-nek (ZMQ PUSH, non-blocking).
        Ha elérhető a ticket (>0), közvetlenül ticket-alapú módosítást küldünk,
        így az MT5 a sűrű grideknél sem tévesztheti össze a közeli rendeléseket.
        """
        try:
            if ticket and ticket > 0:
                msg = f'MODIFY|{ticket}|{new_price:.{self._decimals}f}'
            else:
                msg = f'MODIFY|{old_price:.{self._decimals}f}|{new_price:.{self._decimals}f}'
            self._modify_socket.send_string(msg, flags=zmq.NOBLOCK)
        except zmq.Again:
            # PUSH buffer tele (bridge nem fut / lemaradt) — csendes skip
            print(f'[Chart] ⚠️ Modify PUSH dropped (buffer full): ticket={ticket} {old_price:.{self._decimals}f}→{new_price:.{self._decimals}f}', flush=True)
        except Exception as e:
            print(f'[Chart] ⚠️ Modify PUSH error: {e}', flush=True)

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
            last['volume'] = last.get('volume', 0.0) + 1.0
        else:
            vol = float(m1_ohlc.get('volume', m1_ohlc.get('tick_volume', 1.0)))
            self._m1_bars.append({'time': ts_str, **m1_ohlc, 'volume': vol})
            if len(self._m1_bars) > 10000:
                self._m1_bars = self._m1_bars[-10000:]
        if self._tf_key == '1m':
            bar_time = ts_str
            candle_s = pd.Series({'time': ts_str, **m1_ohlc})
        else:
            bar_time, bar_ohlc, _ = self._tf_agg.add_bar(ts_str, m1_ohlc)
            candle_s = pd.Series({'time': bar_time, **bar_ohlc})
        candle_s.name = None
        # === JS BATCH BUFFER (gyökérok fix: ~128 IPC/tick → 1 IPC/tick) ===
        # Korábban minden tick-nél ~128 külön runJavaScript IPC hívás történt
        # (1 candle + 6 SR + 100+100 pozíció + 50×4 pending = 407 vonal).
        # Ez okozta a ~10 perces Zygote crash-t (IPC sor telítődés).
        # Megoldás: bulk_run context manager — összes JS EGY IPC hívásban.
        # + skip 0.0: csak tényleges értékű vonalakat frissítünk (120 üres
        #   vonal update-je elhagyva = hatalmas pazarlás volt).
        self.last_m1_time = ts_str
        prev_bar = getattr(self, '_prev_bar_time', None)
        with self.bid_line.bulk_run:
            # 1) Candle update (Python DataFrame azonnal, JS batched, volume eldobva)
            candle_no_vol = candle_s.drop('volume', errors='ignore')
            if getattr(self.chart, '_last_bar', None) is None:
                self.chart.set(pd.DataFrame([candle_no_vol]))
            else:
                self.chart.update(candle_no_vol)
            # 2) Új bar detektálás (window._nBars auto-scroll & gyertyazáráskor azonnali SMC frissítés)
            if prev_bar is not None and bar_time != prev_bar:
                self.chart.run_script(f'window._nBars = window._nBars + 1;')
                if hasattr(self, '_htf_overlay') and self._htf_overlay and self._htf_overlay.is_visible:
                    # Gyertyazárás: az előző gyertya lezárult, új gyertya indult! Azonnali újraszámítás:
                    QTimer.singleShot(80, self._on_candle_close_refresh_overlay)
            # 3) Bid vonal — csak ár-változás esetén (price cache)
            bid_val = data.get('bid', price)
            if bid_val and float(bid_val) > 0:
                bv = float(bid_val)
                if self._pc_bid != bv:
                    self.bid_line.update(bv)
                    self._pc_bid = bv
            # 4) Pivot/SR vonalak — csak ár-változás esetén (price cache)
            for key, line in [('res_micro', self.res_micro_line),
                              ('sup_micro', self.sup_micro_line),
                              ('res_sec', self.res_sec_line),
                              ('sup_sec', self.sup_sec_line),
                              ('res_ter', self.res_ter_line),
                              ('sup_ter', self.sup_ter_line)]:
                pv = data.get(key, 0.0)
                if pv and float(pv) > 0:
                    pv = float(pv)
                    if self._pc_sr.get(key) != pv:
                        line.update(pv)
                        self._pc_sr[key] = pv
            # 5-6) Pozíció + Pending vonalak — ÁR-VÁLTOZÁS KÖVETÉS & ANTI-SNAPBACK
            def _sync_lines(lines, new_items, pc):
                n_lines = len(lines)
                new_idx = set(range(min(len(new_items), n_lines)))
                # Bezárult pozíciók elrejtése (csak ha eddig látható volt)
                for i in list(pc.keys()):
                    if i not in new_idx and pc[i] is not None:
                        if i < n_lines:
                            lines[i]._last_known_price = 0.0
                            lines[i]._ticket = 0
                            lines[i]._drag_lock_until = 0.0
                            lines[i].update(0.0)
                        pc[i] = None

                now = time.time()
                # Aktív pozíciók: csak ár-változás esetén update (+ Anti-Snapback Grace Period)
                for i in new_idx:
                    p, tk = new_items[i]
                    line = lines[i]
                    if tk > 0:
                        line._ticket = tk

                    # Anti-Snapback Lock: ha a felhasználó nemrég húzta el a vonalat,
                    # az MT5 bejövő tickjei még régi árat tartalmazhatnak (round-trip késés).
                    # Megakadályozzuk, hogy a régi tick visszarántsa a vonalat!
                    lock_until = getattr(line, '_drag_lock_until', 0.0)
                    if now < lock_until:
                        if abs(p - line.price) < 2e-4:
                            line._drag_lock_until = 0.0
                            line._last_known_price = p
                            pc[i] = p
                        else:
                            # Védelmi sáv aktív: megtartjuk a húzott új árat
                            continue

                    if pc.get(i) != p:
                        line._last_known_price = p
                        line.update(p)
                        pc[i] = p

            pos_types = data.get('pos_types', [0])
            pos_prices = data.get('pos_prices', [0.0])
            longs = [(float(pp), 0) for pt, pp in zip(pos_types, pos_prices) if pt == 1 and pp > 0]
            shorts = [(float(pp), 0) for pt, pp in zip(pos_types, pos_prices) if pt == -1 and pp > 0]
            _sync_lines(self.pos_long_lines, longs, self._pc_pos_long)
            _sync_lines(self.pos_short_lines, shorts, self._pc_pos_short)

            pending_types = data.get('pending_types', [0])
            pending_prices = data.get('pending_prices', [0.0])
            raw_tickets = data.get('pending_tickets', [])
            pending_tickets = [int(x) for x in raw_tickets] + [0] * max(0, len(pending_types) - len(raw_tickets))

            pend_limit_long = [(float(pp), tk) for pt, pp, tk in zip(pending_types, pending_prices, pending_tickets) if pt == 2 and pp > 0]
            pend_limit_short = [(float(pp), tk) for pt, pp, tk in zip(pending_types, pending_prices, pending_tickets) if pt == 3 and pp > 0]
            pend_stop_long = [(float(pp), tk) for pt, pp, tk in zip(pending_types, pending_prices, pending_tickets) if pt == 4 and pp > 0]
            pend_stop_short = [(float(pp), tk) for pt, pp, tk in zip(pending_types, pending_prices, pending_tickets) if pt == 5 and pp > 0]
            def _sync_pending_lines_by_ticket(pool_lines, new_items, ticket_map):
                now = time.time()
                active_tickets = {int(tk): float(p) for p, tk in new_items if tk > 0 and p > 0}

                # 1. Törölt / teljesült orderek vonalainak felszabadítása
                for tk in list(ticket_map.keys()):
                    if tk not in active_tickets:
                        line = ticket_map.pop(tk)
                        line._ticket = 0
                        line._last_known_price = 0.0
                        line._drag_lock_until = 0.0
                        line._target_price = 0.0
                        line.update(0.0)

                # 2. Szabad vonalak listája a pool-ból
                used_lines = set(ticket_map.values())
                free_lines = [l for l in pool_lines if l not in used_lines]

                # 3. Aktív orderek frissítése
                # Pontos megerősítési tolerancia bróker stops_level szerint
                stops_pts = 20 if 'XAU' in self._symbol else (15 if any(k in self._symbol for k in ['US500', 'SP500']) else 5)
                tol = max(0.00005, stops_pts * getattr(self, '_tick_size', 0.00001))
                for tk, p in active_tickets.items():
                    if tk in ticket_map:
                        line = ticket_map[tk]
                    else:
                        if not free_lines:
                            continue
                        line = free_lines.pop(0)
                        ticket_map[tk] = line
                        line._ticket = tk
                        line._last_known_price = 0.0
                        line._drag_lock_until = 0.0
                        line._target_price = 0.0
                        line._drag_old_price = 0.0

                    # Anti-Snapback Lock védelem
                    lock_until = getattr(line, '_drag_lock_until', 0.0)
                    target_p = getattr(line, '_target_price', 0.0)
                    drag_old_p = getattr(line, '_drag_old_price', 0.0)
                    if now < lock_until:
                        # 1) Ha az MT5 megerősítette a célárat (tolerancián belül)
                        # VAGY az MT5-ben az ár már elmozdult a drag előtti régi árról (MT5 elfogadta a módosítást, akár clampelve):
                        is_target = target_p > 0 and abs(p - target_p) <= tol
                        is_moved = drag_old_p > 0 and abs(p - drag_old_p) > tol
                        if is_target or is_moved:
                            line._drag_lock_until = 0.0
                            line._last_known_price = p
                            line.update(p)
                        else:
                            # Védelmi idő még tart és még a régi ár érkezik: megtartjuk a húzott célárat
                            continue

                    last_p = getattr(line, '_last_known_price', 0.0)
                    if abs(p - last_p) > 1e-9:
                        line._last_known_price = p
                        line.update(p)

            _sync_pending_lines_by_ticket(self.pending_limit_long, pend_limit_long, self._ticket_to_line_pl)
            _sync_pending_lines_by_ticket(self.pending_limit_short, pend_limit_short, self._ticket_to_line_ps)
            _sync_pending_lines_by_ticket(self.pending_stop_long, pend_stop_long, self._ticket_to_line_sl)
            _sync_pending_lines_by_ticket(self.pending_stop_short, pend_stop_short, self._ticket_to_line_ss)
        self._prev_bar_time = bar_time
        # === END JS BATCH ===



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

        # === DYNAMIC LEGEND (symbol) & PRECISION ===
        sym = data.get('symbol', '')
        if sym and sym != self._symbol:
            self._symbol = sym
            self.chart.legend(visible=True, ohlc=True, percent=False, lines=False,
                              color='rgb(191, 195, 203)', font_size=12, text=self._symbol)
            prec = get_symbol_precision(self._symbol, price)
            self._apply_precision(prec)
        elif 0.0 < price < 20.0 and self._decimals != 5:
            self._apply_precision(5)

        # === INFO PANEL 1. SOR: SZIMBÓLUM + ÁR + tf + tick ===
        tf_color = "#2962ff" if self._tf_key in ['1m', '2m', '3m'] else ("#f57c00" if self._tf_key in ['5m', '15m'] else "#9c27b0")
        self.info_label_1.setText(
            f"<span style='color:#2962ff'>█</span> "
            f"<span style='color:#00d2ff;font-size:18px'>{self._symbol}</span> "
            f"<span style='color:#ffffff;font-size:18px'>{price:.{self._decimals}f}</span> "
            f"<span style='background-color:{tf_color};color:#ffffff;border-radius:3px;padding:1px 6px;font-size:13px;font-weight:bold;margin-left:6px'>{self._tf_key.upper()}</span> "
            f"<span style='color:#777;font-size:12px;margin-left:4px'>t:{self._tick_count}</span>"
        )

        # === INFO PANEL 2. SOR: BAL | EQ | Lebegő P/L | Sess | Bank | Poz | W/L ===
        balance = float(data.get('balance', 0.0))
        equity = float(data.get('equity', 0.0))
        pos_profit = float(data.get('pos_profit', 0.0))
        self._last_mt5_acct = (balance, equity, pos_profit)
        self._render_account_row2()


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
        if 'volume' not in chart_df.columns:
            chart_df['volume'] = 1.0

        # Tisztítjuk a korábbi overlay rajzokat a chartról az új timeframe betöltése előtt
        if hasattr(self, '_htf_overlay') and self._htf_overlay:
            self._htf_overlay.clear_all_drawings()

        # Volume oszlop kizárása a chart megjelenítésből (nem kellenek alsó histogram oszlopok)
        self.chart.set(chart_df.drop(columns=['volume'], errors='ignore'))
        self._prev_bar_time = chart_df.iloc[-1]['time']
        _n_bars = len(chart_df)
        _main_id = self.chart.id.replace('window.', '')

        # Adaptív látható gyertyák száma a timeframe alapján (szép, scalper fókuszú mikroszintű zoom)
        tf_bars_map = {'1m': 65, '2m': 45, '3m': 35, '5m': 28, '15m': 20, '30m': 16, '1H': 14}
        vis_bars = tf_bars_map.get(tf_key, 28)
        from_bar = max(0, _n_bars - vis_bars)
        to_bar = _n_bars + 3

        # Timeframe váltás: chart.set() után pontos látható tartomány beállítása és volumeSeries elrejtése
        self.chart.run_script(f'''
        (function() {{
            window._nBars = {_n_bars};
            window._isAttached = true;
            var mainChart = window['{_main_id}'];
            if (mainChart) {{
                if (mainChart.volumeSeries) {{
                    mainChart.volumeSeries.applyOptions({{ visible: false }});
                    mainChart.volumeSeries.setData([]);
                }}
                if (mainChart.chart) {{
                    var ts = mainChart.chart.timeScale();
                    ts.applyOptions({{
                        rightOffset: 3,
                        shiftVisibleRangeOnNewBar: true,
                    }});
                    ts.setVisibleLogicalRange({{ from: {from_bar}, to: {to_bar} }});
                    setTimeout(function() {{
                        if (mainChart && mainChart.chart) {{
                            mainChart.chart.timeScale().setVisibleLogicalRange({{ from: {from_bar}, to: {to_bar} }});
                            window._isAttached = true;
                        }}
                    }}, 60);
                    setTimeout(function() {{
                        if (mainChart && mainChart.chart) {{
                            mainChart.chart.timeScale().setVisibleLogicalRange({{ from: {from_bar}, to: {to_bar} }});
                            window._isAttached = true;
                        }}
                    }}, 180);
                }}
            }}
        }})();
        ''')

        tf_color = "#2962ff" if tf_key in ['1m', '2m', '3m'] else ("#f57c00" if tf_key in ['5m', '15m'] else "#9c27b0")
        self.info_label_1.setText(
            f"<span style='color:#2962ff'>█</span> "
            f"<span style='color:#00d2ff;font-size:18px'>{self._symbol}</span> "
            f"<span style='background-color:{tf_color};color:#ffffff;border-radius:3px;padding:2px 8px;font-size:14px;font-weight:bold;margin-left:6px'>⏱️ {tf_key.upper()} ({len(chart_df)} bars)</span>"
        )
        print(f"[TV-Chart] ⏱️ Timeframe váltás: {tf_key} → {len(chart_df)} gyertya (zoom: {from_bar}..{to_bar})", flush=True)

        if hasattr(self, '_htf_overlay') and self._htf_overlay and self._htf_overlay.is_visible:
            QTimer.singleShot(100, lambda: self._htf_overlay.update_chart_data(chart_df, tf_key=tf_key, visible_bars=vis_bars))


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

        QTimer.singleShot(15000, self._periodic_diag)  # 15s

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
            # Clear after read → prevent V8 heap growth (zygote crash fix)
            if lines:
                self.chart.get_webview().page().runJavaScript("window._debugLog = [];")
        except Exception as e:
            print(f"[TV-Chart] _print_debug_log hiba: {e}", flush=True)

    def _force_v8_gc(self):
        """V8 garbage collection — megakadályozza a JS heap növekedést.

        A TradingView Lightweight Charts library és a window._debugLog
        akkumulálódhatnak a V8 heap-ben. Periodikus gc() hívás (2 percenként)
        tisztítja a felesleget, csökkentve a renderer memórianyomást.
        """
        try:
            self.chart.get_webview().page().runJavaScript('''
                if (window.gc) { window.gc(); }
                if (window._debugLog && window._debugLog.length > 200) {
                    window._debugLog = window._debugLog.slice(-100);
                }
            ''')
        except RuntimeError:
            pass  # a watchdog kezeli (QWebEngineView törölve)
        except Exception:
            pass

    def _render_account_row2(self):
        """Frissíti a fejléc alatti BAL / EQ / Lebegő / Sess / Bank / Poz / W-L eredmény sávot."""
        if not hasattr(self, "info_label_2"):
            return
        mt5_bal, mt5_eq, mt5_pl = getattr(self, "_last_mt5_acct", (0.0, 0.0, 0.0))
        tel = getattr(self, "_last_tel_acct", {}) or {}
        tel_fresh = bool(tel and (time.time() - float(tel.get("timestamp", 0.0) or 0.0)) <= 30.0)

        bal = mt5_bal if mt5_bal > 0.0 else float(tel.get("balance", 0.0) or 0.0)
        eq = mt5_eq if mt5_eq > 0.0 else float(tel.get("equity", bal) or bal)
        pos_profit = mt5_pl if mt5_bal > 0.0 else float(tel.get("net_pl", 0.0) or 0.0)
        bal_s = f"${bal:,.0f}" if abs(bal) >= 100000.0 else f"${bal:,.2f}"
        eq_s = f"${eq:,.0f}" if abs(eq) >= 100000.0 else f"${eq:,.2f}"
        pl_col = "#00ff88" if pos_profit >= 0.0 else "#ff5252"

        if tel_fresh:
            sess_pl = float(tel.get("session_pl", 0.0) or 0.0)
            rbank = float(tel.get("realized_bank", 0.0) or 0.0)
            bc = int(tel.get("buy_count", 0) or 0)
            sc = int(tel.get("sell_count", 0) or 0)
            opos = int(tel.get("open_pos", bc + sc) or 0)
            doc = ((tel.get("btc_fa_lgbm_mcts") or {}).get("doctrine") or {})
            iw = int(doc.get("ind_wins", 0) or 0)
            il = int(doc.get("ind_losses", 0) or 0)
            s_col = "#00ff88" if sess_pl >= 0.0 else "#ff5252"
            b_col = "#00ff88" if rbank >= 0.0 else "#ff5252"
            self.info_label_2.setText(
                f"<span style='color:#ffcc00;'>BAL: {bal_s}</span> "
                f"<span style='color:#666;'>|</span> "
                f"<span style='color:#38bdf8;'>EQ: {eq_s}</span> "
                f"<span style='color:#666;'>|</span> "
                f"<span style='color:{pl_col};'>Lebegő: ${pos_profit:+.2f}</span> "
                f"<span style='color:#666;'>|</span> "
                f"<span style='color:{s_col};'>Sess: ${sess_pl:+.2f}</span> "
                f"<span style='color:#666;'>|</span> "
                f"<span style='color:{b_col};'>Bank: ${rbank:+.2f}</span> "
                f"<span style='color:#666;'>|</span> "
                f"<span style='color:#e2e8f0;'>Poz: {opos} ({bc}B/{sc}S) · {iw}W/{il}L</span>"
            )
        else:
            self.info_label_2.setText(
                f"<span style='color:#ffcc00;'>BAL: {bal_s}</span> "
                f"<span style='color:#666;'>|</span> "
                f"<span style='color:#38bdf8;'>EQ: {eq_s}</span> "
                f"<span style='color:#666;'>|</span> "
                f"<span style='color:{pl_col};'>Lebegő: ${pos_profit:+.2f}</span>"
            )

    def _refresh_commander_hud(self):
        """Frissíti a Parancsnok Szemüveg HUD-sávot és a kereskedési eredményeket a live telemetria fájlból."""
        if not hasattr(self, "cmd_hud_label"):
            return
        sym_cur = str(getattr(self, "_symbol", "BTCUSD") or "BTCUSD").upper()
        tel = None
        for p in (
            f"/data/LGBM_copilot/state/copilot_telemetry_{sym_cur}.json",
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
        self._last_tel_acct = tel or {}
        self._render_account_row2()
        self.cmd_hud_label.setText(format_commander_hud_html(tel))

    def resizeEvent(self, event):
        """Ablakméretezés (maximize/fullscreen/manual resize) kezelése.
        TV-style: csak chart.resize(w,h) → Handler.reSize() → setWidth()
        → újraszámolja a visible range-et (barSpacing fix marad!).
        NEM hívunk fit()/fitContent()-et!
        Dinamikus betűméret: info sáv betűmérete az ablak szélességéhez alkalmazkodik.
        """
        super().resizeEvent(event)
        try:
            # Dinamikus betűméret: ablak szélesség alapján (11-14px tartomány, 16:9 kompakt)
            win_w = self.width()
            font_px = max(11, min(14, int(win_w / 120)))
            font_px_2 = max(10, min(12, int(win_w / 130)))
            self.info_label_1.setStyleSheet(
                f"color: #ffffff; font-size: {font_px}px; font-weight: bold; "
                f"padding: 3px 8px; background-color: #0a0a0a; "
                f"border: 1px solid #2962ff; border-radius: 4px;")
            self.info_label_2.setStyleSheet(
                f"color: #ffcc00; font-size: {font_px_2}px; font-weight: bold; "
                f"padding: 2px 8px; background-color: #0a0a0a; "
                f"border: 1px solid #ffcc00; border-radius: 4px;")
            self.resize_label.setStyleSheet(
                f"color: #ffcc00; font-size: {max(9, font_px_2 - 2)}px; padding: 2px 6px;")
            wv = self.chart.get_webview()
            w = wv.width()
            h = wv.height()
            if w > 0 and h > 0:
                self.chart.resize(1.0, 1.0)
        except Exception as e:
            print(f"[TV-Chart resizeEvent] Hiba: {e}", flush=True)
        QTimer.singleShot(150, self._deferred_resize)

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
        # ZMQ PUSH socket cleanup (pending drag modify)
        try:
            if self._modify_socket:
                self._modify_socket.close()
            if self._modify_ctx:
                self._modify_ctx.term()
        except Exception:
            pass
        event.accept()


if __name__ == '__main__':
    with open(DEBUG_LOG_PATH, 'w') as f:
        f.write(f"=== TV Chart Standalone Debug Log ===\n")
        f.write(f"Started: {datetime.now()}\n")
        f.write(f"Python: {sys.version.split()[0]}\n")
        f.write(f"ZMQ: {ZMQ_HOST}:{ZMQ_PORT}\n")
        f.write(f"History: {HISTORY_INIT_PATH}\n\n")
    app = QApplication(sys.argv)

    # === QWebEngineProfile memória optimalizáció (Zygote heap fix) ===
    # A default profile optimalizálása a QtChart létrehozása ELŐTT.
    # A QtChart a QWebEngineView létrehozásakor a default profile-t használja,
    # tehát ez GLOBÁLISAN érvényesül minden QWebEngineView-re.
    # Csökkenti a Chromium renderer heap felhalmozódását (a Zygote crash
    # gyökérokát):
    #   - MemoryHttpCache: HTTP cache memóriában (nem disk I/O torlódás)
    #   - NoPersistentCookies: nincs cookie/storage state felhalmozás
    #   - clearHttpCache: induláskor cache törlés (tiszta lap)
    # Ez a throttle (0.25s) MELLETTI valódi fix — nem akkumulál felesleges
    # state-et a renderer heap-jében.
    try:
        from PyQt6.QtWebEngineCore import QWebEngineProfile
        _prof = QWebEngineProfile.defaultProfile()
        _prof.setHttpCacheType(QWebEngineProfile.HttpCacheType.MemoryHttpCache)
        _prof.setPersistentCookiesPolicy(QWebEngineProfile.PersistentCookiesPolicy.NoPersistentCookies)
        _prof.clearHttpCache()
        print('[TV-Chart] ✅ QWebEngineProfile optimalizálva '
              '(MemoryHttpCache, NoPersistentCookies, cache cleared)', flush=True)
    except Exception as e:
        print(f'[TV-Chart] ⚠️ QWebEngineProfile optimalizálás hiba: {e}', flush=True)

    window = TVChartStandalone()
    window.show()
    sys.exit(app.exec())

