#!/usr/bin/env python3
"""
scalper_watchdog.py — Jules Scalper Station Rendszer és Chart Watchdog
=====================================================================
Folyamatosan monitorozza a teljes infrastruktúrát, kiemelt figyelemmel
a TradingView Chartra (tv_chart_standalone.py).
Minden hibát, összeomlást és kiesést strukturáltan naplóz a központi
és a dedikált hibanaplókba, valamint szükség esetén tiszta auto-recovery-t végez.
"""

import sys
import os
import re
import json
import time
import subprocess
import signal
import glob
from datetime import datetime
from pathlib import Path

try:
    import zmq
except ImportError:
    zmq = None

# ─── ÚTVONALAK ÉS KONFIGURÁCIÓ ───
BASE_DIR = Path("/data/LGBM_copilot")
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

WATCHDOG_ERROR_LOG = LOG_DIR / "watchdog_errors.log"
CHART_ERROR_LOG = LOG_DIR / "chart_errors.log"
BRIDGE_ERROR_LOG = LOG_DIR / "bridge_errors.log"
PANEL_ERROR_LOG = LOG_DIR / "panel_errors.log"

START_SCRIPT = BASE_DIR / "tv_hmm_start.sh"
VENV_PYTHON = "/home/Jules/jules_venv/bin/python3"
WINE_BIN = "/usr/bin/wine"
MT5_PATH = os.environ.get(
    "MT5_TERMINAL_PATH",
    "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/terminal64.exe"
)

CHECK_INTERVAL_SEC = 2.5
MAX_LOG_SIZE_MB = 10.0
MAX_RESTARTS_PER_WINDOW = 5
WINDOW_SECS = 600  # 10 perc

MT5_LOG_DIR = Path(MT5_PATH).parent / "logs"
MT5_ALERT_FILE = Path("/tmp/mt5_trade_alert.json")
CMD_PROBE_INTERVAL_SEC = 10.0
CMD_FAIL_THRESHOLD = 3

_REJECTION_REASON_RE = re.compile(r"\[([^\]]+)\]\s*$")


def parse_mt5_rejection_line(line: str) -> dict | None:
    """Kiszűri az MT5 bróker elutasításokat a terminál logjából (pl. [Market closed])."""
    parts = line.strip().split("\t")
    if len(parts) < 5:
        return None
    mt5_time = parts[2].strip()[:8]
    category = parts[3].strip()
    msg = parts[4].strip()
    if category != "Trades" or "failed " not in msg.lower():
        return None
    m = _REJECTION_REASON_RE.search(msg)
    if not m:
        return None
    reason = m.group(1).strip()
    if "position doesn't exist" in reason.lower():
        return None
    return {
        "mt5_time": mt5_time,
        "reason": reason,
        "raw": msg,
    }


def is_port_listening(port: int) -> bool:
    """Ellenőrzi, hogy a megadott TCP port LISTEN állapotban van-e."""
    try:
        out = subprocess.check_output("ss -ltn", shell=True, text=True)
        needle = f":{port}"
        return any(needle in line.split()[3] for line in out.splitlines()[1:] if len(line.split()) >= 4)
    except Exception:
        return False


def pid_has_estab_port(pid: int, port: int) -> bool:
    """Ellenőrzi, hogy az adott PID-nek van-e ESTABLISHED kapcsolata a cél TCP portra."""
    if not pid:
        return False
    try:
        out = subprocess.check_output("ss -tnp", shell=True, text=True)
        pid_tag = f"pid={pid},"
        pid_tag_end = f"pid={pid})"
        port_suffix = f":{port}"
        for line in out.splitlines():
            if "ESTAB" not in line or (pid_tag not in line and pid_tag_end not in line):
                continue
            cols = line.split()
            if len(cols) >= 5 and (cols[3].endswith(port_suffix) or cols[4].endswith(port_suffix)):
                return True
        return False
    except Exception:
        return False

RUNNING = True


def signal_handler(sig, frame):
    global RUNNING
    RUNNING = False
    print(f"\n[Watchdog] Leállítási szignál ({sig}) érkezett. Kilépés...", flush=True)


signal.signal(signal.SIGTERM, signal_handler)
signal.signal(signal.SIGINT, signal_handler)


def rotate_log_if_needed(file_path: Path):
    """Ha a naplófájl nagyobb a határértéknél, rotálja azt."""
    try:
        if file_path.exists() and file_path.stat().st_size > (MAX_LOG_SIZE_MB * 1024 * 1024):
            backup_path = file_path.with_name(f"{file_path.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
            file_path.rename(backup_path)
    except Exception as e:
        print(f"[Watchdog LogRotate] Hiba: {e}", flush=True)


def log_event(unit: str, severity: str, message: str, details: str = None):
    """
    Központi és célzott naplózás egységenként.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    header = f"[{timestamp}] [{severity.upper()}] [{unit.upper()}] {message}\n"
    body = ""
    if details:
        body = f"--- RÉSZLETEK ---\n{details.strip()}\n-----------------\n"
    full_entry = header + body

    rotate_log_if_needed(WATCHDOG_ERROR_LOG)
    try:
        with open(WATCHDOG_ERROR_LOG, "a", encoding="utf-8") as f:
            f.write(full_entry)
    except Exception:
        pass

    # Különösen a csartnál: dedikált hibanapló
    if "CHART" in unit.upper():
        rotate_log_if_needed(CHART_ERROR_LOG)
        try:
            with open(CHART_ERROR_LOG, "a", encoding="utf-8") as f:
                f.write(full_entry)
        except Exception:
            pass
    elif "BRIDGE" in unit.upper():
        rotate_log_if_needed(BRIDGE_ERROR_LOG)
        try:
            with open(BRIDGE_ERROR_LOG, "a", encoding="utf-8") as f:
                f.write(full_entry)
        except Exception:
            pass
    elif "PANEL" in unit.upper():
        rotate_log_if_needed(PANEL_ERROR_LOG)
        try:
            with open(PANEL_ERROR_LOG, "a", encoding="utf-8") as f:
                f.write(full_entry)
        except Exception:
            pass

    print(f"[Watchdog] {header.strip()}", flush=True)


class ComponentWatch:
    def __init__(self, key: str, name: str, proc_pattern: str, pid_file: str, log_file: str, is_chart: bool = False):
        self.key = key
        self.name = name
        self.proc_pattern = proc_pattern
        self.pid_file = pid_file
        self.log_file = log_file
        self.is_chart = is_chart
        self.was_running = False
        self.last_log_offset = 0
        self.restart_times = []

    def is_alive(self) -> (bool, int):
        # 1. PID fájlból ellenőrzés
        if os.path.exists(self.pid_file):
            try:
                with open(self.pid_file, "r") as f:
                    pid = int(f.read().strip())
                if os.path.exists(f"/proc/{pid}"):
                    try:
                        with open(f"/proc/{pid}/cmdline", "rb") as cf:
                            cmdline = cf.read().decode("utf-8", errors="ignore")
                        if self.proc_pattern in cmdline:
                            return True, pid
                    except Exception:
                        pass
            except Exception:
                pass
        # 2. pgrep patternből ellenőrzés
        try:
            cmd = f"pgrep -f '{self.proc_pattern}'"
            out = subprocess.check_output(cmd, shell=True, text=True).strip()
            pids = [int(p) for p in out.split() if p.isdigit()]
            if pids:
                return True, pids[0]
        except Exception:
            pass
        return False, None

    def get_recent_log_lines(self, n=25) -> str:
        if not os.path.exists(self.log_file):
            return "A komponens naplófájlja nem található."
        try:
            out = subprocess.check_output(f"tail -n {n} '{self.log_file}'", shell=True, text=True, errors="ignore")
            return out
        except Exception as e:
            return f"Nem sikerült olvasni a logot: {e}"

    def scan_for_crash_keywords(self):
        """Kifejezetten figyeli a logban megjelenő kritikus hibákat és crash jeleket."""
        if not os.path.exists(self.log_file):
            return
        try:
            current_size = os.path.getsize(self.log_file)
            if current_size < self.last_log_offset:
                self.last_log_offset = 0  # Log csonkolva vagy újraindítva

            if current_size > self.last_log_offset:
                with open(self.log_file, "r", encoding="utf-8", errors="ignore") as f:
                    f.seek(self.last_log_offset)
                    new_lines = f.readlines()
                    self.last_log_offset = f.tell()

                for line in new_lines:
                    l_lower = line.lower()
                    if any(kw in l_lower for kw in [
                        "zygote crash", "sigsegv", "sigabrt", "exit 134", "exit 42",
                        "heap limit", "failed to send getterminationstatus",
                        "out of memory", "render process crashed"
                    ]):
                        log_event(self.key, "CRITICAL", f"Kritikus Chromium/Zygote/V8 összeomlási jel észlelve: {line.strip()}", self.get_recent_log_lines(15))
                    elif "uncaught exception" in l_lower or "traceback (most recent call last)" in l_lower:
                        log_event(self.key, "ERROR", f"Kezeletlen Python kivétel észlelve a logban!", line.strip())
        except Exception as e:
            pass

    def can_restart(self) -> bool:
        now = time.time()
        self.restart_times = [t for t in self.restart_times if now - t < WINDOW_SECS]
        return len(self.restart_times) < MAX_RESTARTS_PER_WINDOW

    def record_restart(self):
        self.restart_times.append(time.time())


class ScalperSystemWatchdog:
    def __init__(self, symbol: str = None):
        self.symbol = symbol or os.environ.get("INSTRUMENT")
        broker = os.environ.get("BROKER", "").upper()
        if not self.symbol:
            hpath = os.environ.get(
                "HISTORY_INIT_PATH",
                "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/history_init.csv"
            )
            if os.path.exists(hpath):
                try:
                    with open(hpath, "r", encoding="utf-8", errors="ignore") as f:
                        lines = [l.strip() for l in f if l.strip()]
                    if len(lines) > 1:
                        close_p = float(lines[-1].split(",")[4])
                        if close_p > 15000.0 and broker != "ADMIRALS":
                            self.symbol = "BTCUSD"
                        elif 4000.0 <= close_p <= 12000.0:
                            self.symbol = "US500"
                        elif close_p < 20.0:
                            self.symbol = "EURUSD"
                        else:
                            self.symbol = "XAUUSD"
                except Exception:
                    self.symbol = "XAUUSD"
            else:
                self.symbol = "XAUUSD"
        self.symbol = self.symbol.upper()

        # Komponensek regisztrációja
        self.components = {
            "bridge": ComponentWatch("bridge", "Online Bridge", "scalper_v6_online_bridge.py",
                                     f"/tmp/scalper_v6_bridge_{self.symbol}.pid",
                                     f"/tmp/scalper_v6_bridge_{self.symbol}.log"),
            "tvchart": ComponentWatch("tvchart", "TV Chart Standalone", "tv_chart_standalone.py",
                                      f"/tmp/tv_chart_standalone_{self.symbol}.pid",
                                      f"/tmp/tv_chart_standalone_{self.symbol}.log", is_chart=True),
            "hmm": ComponentWatch("hmm", "HMM Regime Panel", "hmm_viz_panel.py",
                                  f"/tmp/hmm_viz_panel_{self.symbol}.pid",
                                  f"/tmp/hmm_viz_panel_{self.symbol}.log"),
            "panel": ComponentWatch("panel", "Trading Panel", "trading_panel/main.py",
                                    f"/tmp/trading_panel_{self.symbol}.pid",
                                    f"/tmp/trading_panel_{self.symbol}.log"),
            "indicator": ComponentWatch("indicator", "Indicator Panel", "indicator_panel.py",
                                        f"/tmp/indicator_panel_{self.symbol}.pid",
                                        f"/tmp/indicator_panel_{self.symbol}.log"),
            "advisor": ComponentWatch("advisor", "Scalper Advisor", "advisor_window.py",
                                      f"/tmp/scalper_advisor_{self.symbol}.pid",
                                      f"/tmp/scalper_advisor_{self.symbol}.log"),
            "smc_trader": ComponentWatch("smc_trader", "SMC Live Trader", "smc_live_trader.py",
                                         f"/tmp/smc_live_trader_{self.symbol}.pid",
                                         "/data/tmp/smc_live_trader.log"),
        }
        if self.symbol == "BTCUSD":
            self.components["btc_sigint"] = ComponentWatch(
                "btc_sigint",
                "BTC Deep-L2 SIGINT Collector",
                "btc_nsa_sigint_orderbook_fa_lgbm_mcts.py",
                "/tmp/btc_nsa_sigint.pid",
                "/tmp/btc_nsa_sigint.log",
            )

        self.last_tick_seen = time.time()
        self.last_tick_id = None
        self.mt5_was_running = False
        self.ea_was_connected = False
        self.ea_disconnected_since = None
        self.last_ea_alert_ts = 0.0
        self.last_sigint_fresh_check = 0.0

        # End-to-end parancscsatorna (5556/5557/5558) és MT5 elutasítás-figyelő állapot
        self.cmd_heartbeat_file = Path(f"/tmp/bridge_cmd_heartbeat_{self.symbol}.json")
        self.last_cmd_probe_ts = 0.0
        self.bridge_cmd_fail_streak = 0
        self.panel_link_fail_streak = 0
        self.bridge_tcp_listen_fail_streak = 0
        self.mt5_log_path = None
        self.mt5_log_offset = 0
        self.market_closed_until = 0.0
        self._last_mt5_alert_key = ""
        self._init_mt5_log_offset()

        log_event("WATCHDOG", "INFO", f"Watchdog elindult. Cél szimbólum: {self.symbol}, Ellenőrzési intervallum: {CHECK_INTERVAL_SEC}s")

    def _init_mt5_log_offset(self):
        """Induláskor a mai MT5 terminál log végére áll, hogy régi hibákat ne riasszon újra."""
        today_log = MT5_LOG_DIR / f"{datetime.now():%Y%m%d}.log"
        self.mt5_log_path = today_log
        if today_log.exists():
            try:
                self.mt5_log_offset = today_log.stat().st_size
            except Exception:
                self.mt5_log_offset = 0
        else:
            self.mt5_log_offset = 0

    def _write_mt5_alert(self, payload: dict):
        tmp_path = Path(f"{MT5_ALERT_FILE}.tmp")
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            os.replace(tmp_path, MT5_ALERT_FILE)
        except Exception:
            pass

    def check_mt5_trade_rejections(self):
        """Figyeli az MT5 terminál log új sorait bróker elutasításokért (UTF-16LE)."""
        today_log = MT5_LOG_DIR / f"{datetime.now():%Y%m%d}.log"
        if self.mt5_log_path != today_log:
            self.mt5_log_path = today_log
            self.mt5_log_offset = 0
        if not today_log.exists():
            return
        try:
            size = today_log.stat().st_size
            if size < self.mt5_log_offset:
                self.mt5_log_offset = 0
            if size <= self.mt5_log_offset:
                return
            pos = self.mt5_log_offset
            if pos % 2 == 1:
                pos -= 1
            with open(today_log, "rb") as f:
                f.seek(pos)
                raw = f.read()
                self.mt5_log_offset = f.tell()
            if len(raw) % 2 == 1:
                raw = raw[:-1]
                self.mt5_log_offset -= 1
            if not raw:
                return
            txt = raw.decode("utf-16-le", errors="replace")
            for line in txt.splitlines():
                parsed = parse_mt5_rejection_line(line)
                if not parsed:
                    continue
                reason = parsed["reason"]
                mt5_time = parsed["mt5_time"]
                if "market closed" in reason.lower():
                    self.market_closed_until = time.time() + 65.0
                alert_payload = {
                    "ts": time.time(),
                    "mt5_time": mt5_time,
                    "reason": reason,
                    "raw": parsed["raw"],
                }
                self._write_mt5_alert(alert_payload)
                dedupe_key = f"{mt5_time[:5]}|{reason}"
                if dedupe_key != self._last_mt5_alert_key:
                    self._last_mt5_alert_key = dedupe_key
                    log_event(
                        "PANEL",
                        "WARNING",
                        f"MT5 elutasított megbízás: [{reason}] ({mt5_time}) — {parsed['raw']}",
                    )
        except Exception:
            pass

    def probe_bridge_cmd_channel(self) -> tuple[bool, str]:
        """Biztonságos, kereskedésmentes életjel-próba a Bridge 5558 parancsszerverére."""
        if not is_port_listening(5558):
            return False, "5558 nem figyel (LISTEN hiányzik)"
        if zmq is None:
            return True, "OK (zmq nincs telepítve, LISTEN él)"
        send_ts = time.time()
        ctx = None
        sock = None
        try:
            ctx = zmq.Context.instance()
            sock = ctx.socket(zmq.PUSH)
            sock.setsockopt(zmq.LINGER, 500)
            sock.setsockopt(zmq.SNDTIMEO, 500)
            sock.connect("tcp://127.0.0.1:5558")
            sock.send_string("WATCHDOG_PING")

            deadline = send_ts + 1.5
            while time.time() < deadline:
                try:
                    if self.cmd_heartbeat_file.exists():
                        with open(self.cmd_heartbeat_file, "r", encoding="utf-8") as f:
                            hb = json.load(f)
                        if float(hb.get("ts", 0.0)) >= (send_ts - 0.05):
                            return True, "OK"
                except Exception:
                    pass
                time.sleep(0.1)
            return False, "5558 WATCHDOG_PING timeout"
        except Exception as e:
            return False, f"5558 WATCHDOG_PING küldési hiba: {e}"
        finally:
            if sock is not None:
                try:
                    sock.close(linger=500)
                except Exception:
                    pass

    def check_command_pipeline(self):
        """Ellenőrzi az end-to-end parancs-útvonalat (Panel → 5558 → Bridge → 5556)."""
        now = time.time()
        if (now - self.last_cmd_probe_ts) < CMD_PROBE_INTERVAL_SEC:
            return
        self.last_cmd_probe_ts = now

        bridge_alive, _ = self.components["bridge"].is_alive()
        if not bridge_alive:
            self.bridge_cmd_fail_streak = 0
            self.bridge_tcp_listen_fail_streak = 0
            return

        # 1. TCP 5556 LISTEN ellenőrzés
        if is_port_listening(5556):
            self.bridge_tcp_listen_fail_streak = 0
        else:
            self.bridge_tcp_listen_fail_streak += 1
            log_event(
                "BRIDGE",
                "WARNING",
                f"Bridge TCP 5556 nem figyel ({self.bridge_tcp_listen_fail_streak}/2)!",
            )
            if self.bridge_tcp_listen_fail_streak >= 2:
                self.bridge_tcp_listen_fail_streak = 0
                log_event("BRIDGE", "CRITICAL", "Bridge TCP 5556 tartósan nem figyel — újraindítás!")
                self.restart_component(self.components["bridge"])
                return

        # 2. ZMQ 5558 WATCHDOG_PING próba
        ok, reason = self.probe_bridge_cmd_channel()
        if ok:
            self.bridge_cmd_fail_streak = 0
        else:
            self.bridge_cmd_fail_streak += 1
            log_event(
                "BRIDGE",
                "WARNING",
                f"Bridge CMD 5558 próba sikertelen: {reason} ({self.bridge_cmd_fail_streak}/{CMD_FAIL_THRESHOLD})",
            )
            if self.bridge_cmd_fail_streak >= CMD_FAIL_THRESHOLD:
                self.bridge_cmd_fail_streak = 0
                log_event(
                    "BRIDGE",
                    "CRITICAL",
                    f"Bridge CMD 5558 {CMD_FAIL_THRESHOLD}x egymás után nem válaszolt — tiszta újraindítás!",
                )
                self.restart_component(self.components["bridge"])
                return

        # 3. Merkava Panel ZMQ 5557/5558 ESTAB kapcsolatok ellenőrzése
        panel_alive, panel_pid = self.components["panel"].is_alive()
        if not panel_alive or not panel_pid:
            self.panel_link_fail_streak = 0
            return
        has_5557 = pid_has_estab_port(panel_pid, 5557)
        has_5558 = pid_has_estab_port(panel_pid, 5558)
        if has_5557 and has_5558:
            self.panel_link_fail_streak = 0
        else:
            self.panel_link_fail_streak += 1
            log_event(
                "PANEL",
                "WARNING",
                f"Merkava Panel (PID {panel_pid}) ZMQ link hiányzik: 5557={has_5557}, 5558={has_5558} ({self.panel_link_fail_streak}/{CMD_FAIL_THRESHOLD})",
            )
            if self.panel_link_fail_streak >= CMD_FAIL_THRESHOLD:
                self.panel_link_fail_streak = 0
                log_event(
                    "PANEL",
                    "CRITICAL",
                    f"Merkava Panel (PID {panel_pid}) ZMQ link {CMD_FAIL_THRESHOLD}x megszakadt — tiszta újraindítás!",
                )
                self.restart_component(self.components["panel"])

    def check_mt5_status(self) -> bool:
        """Ellenőrzi, hogy a MetaTrader 5 (terminal64.exe) fut-e Wine alatt."""
        try:
            out = subprocess.check_output("pgrep -f 'terminal64.exe'", shell=True, text=True).strip()
            pids = [int(p) for p in out.split() if p.isdigit()]
            return len(pids) > 0
        except Exception:
            return False

    def check_ea_tcp_connection(self) -> bool:
        """Ellenőrzi, hogy van-e aktív ESTABLISHED kapcsolat a TCP 5556 porton (MT5 EA)."""
        try:
            out = subprocess.check_output("ss -tn | grep ESTAB | grep ':5556'", shell=True, text=True)
            return ":5556" in out
        except Exception:
            return False

    def check_zombie_renderers(self):
        """Figyeli és eltakarítja az elárvult vagy beragadt QtWebEngine renderer folyamatokat."""
        chart_alive, _ = self.components["tvchart"].is_alive()
        try:
            out = subprocess.check_output("pgrep -f 'QtWebEngineProcess.*tv_chart'", shell=True, text=True).strip()
            pids = [int(p) for p in out.split() if p.isdigit()]
            if not chart_alive and pids:
                log_event("TV_CHART", "WARNING", f"Árva QtWebEngineProcess(ek) találhatók miközben a chart nem fut: {pids}. Kényszerített kilövés...")
                for p in pids:
                    os.kill(p, signal.SIGKILL)
        except Exception:
            pass

    def check_tick_flow(self):
        """Ellenőrzi, hogy valóban friss, új tickek érkeznek-e a bridge-be."""
        bridge_log = self.components["bridge"].log_file
        if not os.path.exists(bridge_log):
            return
        try:
            out = subprocess.check_output(f"tail -n 8 '{bridge_log}'", shell=True, text=True, errors="ignore")
            lines = out.strip().splitlines()
            found_tick = None
            for l in reversed(lines):
                if "tick=" in l and "price=" in l:
                    parts = l.split()
                    tick_num = next((p for p in parts if p.startswith("tick=")), "")
                    price_num = next((p for p in parts if p.startswith("price=")), "")
                    if tick_num:
                        found_tick = f"{tick_num} {price_num}"
                        break

            # Csak akkor állítjuk vissza az időzítőt, ha VALÓJÁBAN ÚJ tick érkezett!
            if found_tick and found_tick != self.last_tick_id:
                self.last_tick_id = found_tick
                self.last_tick_seen = time.time()

            # Ha több mint 15 másodperce NEM érkezett új tick, és az EA kapcsolata elvileg él
            if time.time() - self.last_tick_seen > 15.0:
                if self.check_ea_tcp_connection():
                    if time.time() < self.market_closed_until:
                        log_event("DATA_STREAM", "INFO", f"Piac zárva / rollover (Market closed) — szünetelő tickfolyam. (Utolsó látott tick: {self.last_tick_id})")
                        self.last_tick_seen = time.time() + 10.0  # ne spammelje rollover alatt
                    else:
                        log_event("DATA_STREAM", "WARNING", f"15 másodperce NEM érkezett új tick az EA-tól a Bridge-be! (Utolsó látott tick: {self.last_tick_id})")
                        self.last_tick_seen = time.time() - 5.0  # 10s múlva újra figyelmeztet
        except Exception:
            pass

    def _get_panel_mode(self, key: str) -> str:
        prefs_path = BASE_DIR / "state" / "launcher_prefs.json"
        try:
            if prefs_path.exists():
                with open(prefs_path, "r", encoding="utf-8") as f:
                    return json.load(f).get(f"{key}_mode", "desktop")
        except Exception:
            pass
        return "desktop"

    def _is_v9_demo_active(self) -> bool:
        """True ha BTCUSD-n a v9 Gerilla 5m DEMO mód aktív (ilyenkor NEM indítjuk újra a régi smc_live_trader-t!)."""
        if self.symbol != "BTCUSD":
            return False
        prefs_path = BASE_DIR / "state" / "launcher_prefs.json"
        try:
            if prefs_path.exists():
                with open(prefs_path, "r", encoding="utf-8") as f:
                    if str(json.load(f).get("v9_guerrilla_mode", "off")).lower() == "demo":
                        return True
        except Exception:
            pass
        try:
            out = subprocess.check_output(
                ["pgrep", "-af", "btc_v9_guerrilla/live_runner.py"], text=True
            )
            for ln in out.splitlines():
                if "--mode demo" in ln:
                    return True
        except Exception:
            pass
        return False

    def restart_component(self, comp: ComponentWatch):
        if not comp.can_restart():
            log_event(comp.key, "ERROR", f"Túl sok újraindítás 10 percen belül ({len(comp.restart_times)}/{MAX_RESTARTS_PER_WINDOW})! Auto-restart felfüggesztve a végtelen ciklus elkerülésére.")
            return

        comp.record_restart()
        log_event(comp.key, "INFO", f"Auto-recovery indítása: {comp.name} újraindítása (Kísérlet {len(comp.restart_times)}/{MAX_RESTARTS_PER_WINDOW})...")

        if comp.key == "tvchart":
            # Kifejezetten a chartnál: először zombik kilövése
            subprocess.run("pkill -9 -f 'QtWebEngineProcess.*tv_chart'", shell=True)
            time.sleep(1)
            subprocess.run(f"setsid nohup bash /data/LGBM_copilot/tv_chart_runner.sh > '{comp.log_file}' 2>&1 &", shell=True)
        elif comp.key == "bridge":
            # Elakadt régi bridge tiszta leállítása, hogy a 5556/5557/5558 portok felszabaduljanak
            subprocess.run(["pkill", "-TERM", "-f", "scalper_v6_online_bridge.py"])
            for _ in range(6):
                time.sleep(0.5)
                chk = subprocess.run(["pgrep", "-f", "scalper_v6_online_bridge.py"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if chk.returncode != 0:
                    break
            else:
                subprocess.run(["pkill", "-KILL", "-f", "scalper_v6_online_bridge.py"])
                time.sleep(0.5)
            subprocess.run(
                f"INSTRUMENT='{self.symbol}' BROKER='{os.environ.get('BROKER', 'IC_MARKETS')}' "
                f"BROKER_SYMBOL='{os.environ.get('BROKER_SYMBOL', self.symbol)}' "
                f"setsid nohup {VENV_PYTHON} -u /data/LGBM_copilot/src/scalper_v6_online_bridge.py > '{comp.log_file}' 2>&1 &",
                shell=True,
            )
        elif comp.key == "panel":
            # Elakadt panel tiszta leállítása, majd újraindítás explicit desktop környezettel
            subprocess.run(["pkill", "-TERM", "-f", "trading_panel/main.py"])
            for _ in range(4):
                time.sleep(0.5)
                chk = subprocess.run(["pgrep", "-f", "trading_panel/main.py"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if chk.returncode != 0:
                    break
            display = os.environ.get("DISPLAY") or ":0"
            xauth = os.environ.get("XAUTHORITY") or "/home/Jules/.Xauthority"
            broker = os.environ.get("BROKER", "IC_MARKETS")
            bsym = os.environ.get("BROKER_SYMBOL", self.symbol)
            subprocess.run(
                f"DISPLAY='{display}' XAUTHORITY='{xauth}' INSTRUMENT='{self.symbol}' "
                f"BROKER='{broker}' BROKER_SYMBOL='{bsym}' "
                f"setsid nohup {VENV_PYTHON} -u /data/LGBM_copilot/src/trading_panel/main.py --live > '{comp.log_file}' 2>&1 &",
                shell=True,
            )
        elif comp.key == "hmm":
            flag = "--background" if self._get_panel_mode("hmm") == "background" else ""
            subprocess.run(f"setsid nohup {VENV_PYTHON} -u /data/LGBM_copilot/src/hmm_viz_panel.py {flag} > '{comp.log_file}' 2>&1 &", shell=True)
        elif comp.key == "indicator":
            flag = "--background" if self._get_panel_mode("indicator") == "background" else ""
            subprocess.run(f"setsid nohup {VENV_PYTHON} -u /data/vizualizácio/indicator_panel/indicator_panel.py {flag} > '{comp.log_file}' 2>&1 &", shell=True)
        elif comp.key == "advisor":
            subprocess.run(f"setsid nohup {VENV_PYTHON} -u /data/LGBM_copilot/src/advisor_window.py --symbol '{self.symbol}' > '{comp.log_file}' 2>&1 &", shell=True)
        elif comp.key == "smc_trader":
            if self._is_v9_demo_active():
                log_event("smc_trader", "INFO", "v9 Gerilla 5m DEMO aktív — régi smc_live_trader újraindítás kihagyva.")
                return
            subprocess.run(f"setsid nohup bash /data/LGBM_copilot/smc_trader_start.sh > '{comp.log_file}' 2>&1 &", shell=True)
        elif comp.key == "btc_sigint":
            subprocess.run(
                f"setsid nohup {VENV_PYTHON} -u /data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/btc_nsa_sigint_orderbook_fa_lgbm_mcts.py > '{comp.log_file}' 2>&1 &",
                shell=True,
            )

    def run_cycle(self):
        # 1. MT5 ellenőrzés
        mt5_running = self.check_mt5_status()
        if not mt5_running and self.mt5_was_running:
            log_event("MT5", "WARNING", "A MetaTrader 5 (terminal64.exe) váratlanul leállt vagy bezárták! Adatfolyam megszakadt.")
        elif mt5_running and not self.mt5_was_running:
            log_event("MT5", "INFO", "MetaTrader 5 (terminal64.exe) elindult és elérhető.")
        self.mt5_was_running = mt5_running

        # 2. MT5 EA TCP kapcsolat ellenőrzés
        ea_connected = self.check_ea_tcp_connection()
        now_w = time.time()
        if not ea_connected and self.ea_was_connected:
            log_event("BRIDGE", "WARNING", "A MetaTrader 5 EA kapcsolat megszakadt a TCP 5556 porton!")
        elif ea_connected and not self.ea_was_connected:
            log_event("BRIDGE", "INFO", "A MetaTrader 5 EA sikeresen csatlakozott a TCP 5556 portra.")
        if ea_connected:
            self.ea_disconnected_since = None
        elif mt5_running:
            if self.ea_disconnected_since is None:
                self.ea_disconnected_since = now_w
            elif (now_w - self.ea_disconnected_since) >= 60.0 and (now_w - self.last_ea_alert_ts) >= 60.0:
                log_event(
                    "BRIDGE",
                    "CRITICAL",
                    f"MT5 fut, de a TCP 5556 EA kapcsolat {int(now_w - self.ea_disconnected_since)}s ideje megszakadt!",
                )
                self.last_ea_alert_ts = now_w
        self.ea_was_connected = ea_connected

        # 2b. BTC Deep-L2 SIGINT korpusz frissesség őrzés (elakadt daemon auto-restart)
        if self.symbol == "BTCUSD" and (now_w - self.last_sigint_fresh_check) >= 30.0:
            self.last_sigint_fresh_check = now_w
            sig_jsonl = BASE_DIR / "logs" / "btc_nsa_sigint_leadlag_fa_lgbm_mcts.jsonl"
            if sig_jsonl.exists() and "btc_sigint" in self.components:
                try:
                    age_s = now_w - sig_jsonl.stat().st_mtime
                    alive_sig, _ = self.components["btc_sigint"].is_alive()
                    if alive_sig and age_s > 150.0:
                        log_event(
                            "btc_sigint",
                            "CRITICAL",
                            f"Deep-L2 SIGINT JSONL {int(age_s)}s ideje nem frissült — elakadt daemon újraindítása!",
                        )
                        subprocess.run("pkill -TERM -f 'btc_nsa_sigint_orderbook_fa_lgbm_mcts.py'", shell=True)
                        time.sleep(1)
                        self.restart_component(self.components["btc_sigint"])
                except Exception:
                    pass

        # 3. Különösen a csartnál: zombi és keyword scan
        self.check_zombie_renderers()
        self.components["tvchart"].scan_for_crash_keywords()

        # 4. Mind a 6 komponens élő állapotának ellenőrzése
        for key, comp in self.components.items():
            if key == "smc_trader" and self._is_v9_demo_active():
                comp.was_running = False
                continue
            alive, pid = comp.is_alive()
            if not alive:
                if comp.was_running:
                    recent_logs = comp.get_recent_log_lines(20)
                    log_event(comp.key, "CRITICAL", f"A komponens váratlanul leállt vagy összeomlott! ({comp.name})", recent_logs)
                else:
                    log_event(comp.key, "WARNING", f"A komponens nem fut ({comp.name})! Automatikus indítás...")
                # Auto-recovery
                self.restart_component(comp)
            comp.was_running = alive

        # 5. Adatfolyam ellenőrzése
        if ea_connected:
            self.check_tick_flow()

        # 6. MT5 bróker elutasítások és end-to-end parancscsatorna ellenőrzése (5556/5557/5558)
        self.check_mt5_trade_rejections()
        self.check_command_pipeline()


def main():
    symbol = sys.argv[1] if len(sys.argv) > 1 else None
    watchdog = ScalperSystemWatchdog(symbol=symbol)

    pid = os.getpid()
    pid_file = f"/tmp/scalper_watchdog_{watchdog.symbol}.pid"
    with open(pid_file, "w") as f:
        f.write(str(pid))

    try:
        while RUNNING:
            watchdog.run_cycle()
            time.sleep(CHECK_INTERVAL_SEC)
    finally:
        if os.path.exists(pid_file):
            try:
                os.remove(pid_file)
            except Exception:
                pass
        log_event("WATCHDOG", "INFO", "Watchdog leállt.")


if __name__ == "__main__":
    main()
