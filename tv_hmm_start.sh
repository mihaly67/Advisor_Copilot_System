#!/bin/bash
# ============================================================
# TV + HMM indító/leállító script (bridge → tv_chart_standalone → hmm → panel → indicator)
#
# Sorrend: 1) Bridge (TCP 5556 → ZMQ PUB 5557)
#          2) TV Chart (tv_chart_standalone.py, QWebEngineView, ZMQ SUB 5557)
#          3) HMM Panel (hmm_viz_panel.py, PyQt5, ZMQ SUB 5557)
#          4) Trading Panel (main.py --live, PyQt5, ZMQ SUB 5557)
#          5) Indicator Panel (indicator_panel.py, PyQt6, ZMQ SUB 5557)
#
# Használat:
#   ./tv_hmm_start.sh start    # indítás (mind sorban)
#   ./tv_hmm_start.sh stop     # leállítás + NUKLEÁRIS kill (ragadt QtWebEngine, árvák)
#   ./tv_hmm_start.sh restart  # újraindítás (stop + start)
#   ./tv_hmm_start.sh status   # státusz
# ============================================================

# set -e KIKAPCSOLVA — az orchestrator scriptnek NEM szabad megszakadnia
# ha egy komponens indítása elbukik; a többi komponenst akkor is meg kell próbálni!
# set -e

# ─── KONFIG ───
VENV="/home/Jules/jules_venv"
BRIDGE="/data/LGBM_copilot/src/scalper_v6_online_bridge.py"
TV_CHART="/data/LGBM_copilot/src/tv_chart_standalone.py"
HMM_PANEL="/data/LGBM_copilot/src/hmm_viz_panel.py"
TRADING_PANEL="/data/LGBM_copilot/src/trading_panel/main.py"
INDICATOR_PANEL="/data/vizualizácio/indicator_panel/indicator_panel.py"
ADVISOR="/data/LGBM_copilot/src/advisor_window.py"
COPILOT_PANEL="/data/LGBM_copilot/src/copilot_panel.py"
WATCHDOG="/data/LGBM_copilot/src/scalper_watchdog.py"

# ─── BRÓKER PROFIL ÉS ÚTVONALAK ───
export MT5_TERMINAL_PATH="${MT5_TERMINAL_PATH:-/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/terminal64.exe}"
export HISTORY_INIT_PATH="${HISTORY_INIT_PATH:-/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/history_init.csv}"

if [ -z "$BROKER" ]; then
    if lsof -c terminal64 2>/dev/null | grep -i -E "admirals|xauusd-z|sp500|eurusd-z" >/dev/null 2>&1; then
        BROKER="ADMIRALS"
    elif [ -f "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/BrokerInfo_XAUUSD-Z.json" ] || \
         [ -f "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/BrokerInfo_[SP500]-Z.json" ] || \
         [ -f "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/BrokerInfo_EURUSD-Z.json" ]; then
        BROKER="ADMIRALS"
    else
        BROKER="IC_MARKETS"
    fi
fi
export BROKER

# Ha Admirals a bróker, a BTCUSD szigorúan kizárva, és a BRACKET_MODE="OFF" kötelező (Instant Market végrehajtás)
if [ "$BROKER" = "ADMIRALS" ]; then
    export BRACKET_MODE="OFF"
    export EXECUTION_MODE="DIRECT_MARKET"
    if [ "$INSTRUMENT" = "BTCUSD" ]; then
        echo "⚠️ [Admirals] BTCUSD nem engedélyezett az Admirals profilon! Váltás XAUUSD-re..."
        INSTRUMENT="XAUUSD"
    fi
else
    export BRACKET_MODE="${BRACKET_MODE:-ON}"
    export EXECUTION_MODE="${EXECUTION_MODE:-BRACKET}"
fi

if [ -z "$INSTRUMENT" ]; then
    HINIT="$HISTORY_INIT_PATH"
    if [ -f "$HINIT" ]; then
        last_close=$(tail -n 1 "$HINIT" | cut -d, -f5)
        if awk "BEGIN {exit !($last_close > 30000)}"; then
            if [ "$BROKER" = "ADMIRALS" ]; then
                INSTRUMENT="XAUUSD"
            else
                INSTRUMENT="BTCUSD"
            fi
        elif awk "BEGIN {exit !($last_close >= 12000 && $last_close <= 30000)}"; then
            INSTRUMENT="US100"
        elif awk "BEGIN {exit !($last_close >= 4500 && $last_close < 12000)}"; then
            INSTRUMENT="US500"
        elif awk "BEGIN {exit !($last_close < 20)}"; then
            INSTRUMENT="EURUSD"
        else
            INSTRUMENT="XAUUSD"
        fi
    else
        INSTRUMENT="XAUUSD"
    fi
fi
# Szimbólum aliasok egységesítése (GOLD->XAUUSD, USTEC/NAS100->US100, stb.)
INSTRUMENT=$(echo "$INSTRUMENT" | tr '[:lower:]' '[:upper:]')
case "$INSTRUMENT" in
    BTC*|BITCOIN)                       INSTRUMENT="BTCUSD" ;;
    XAU*|GOLD*)                         INSTRUMENT="XAUUSD" ;;
    EURUSD*)                            INSTRUMENT="EURUSD" ;;
    GBPUSD*)                            INSTRUMENT="GBPUSD" ;;
    US100*|USTEC*|NAS100*|NDX100*|*NQ100*) INSTRUMENT="US100" ;;
    US500*|*SP500*|SPX500*)             INSTRUMENT="US500" ;;
esac
export INSTRUMENT
export SYMBOL="${INSTRUMENT}"

# Bróker-specifikus szimbólum mapping
if [ -z "$BROKER_SYMBOL" ]; then
    if [ "$BROKER" = "ADMIRALS" ]; then
        case "$INSTRUMENT" in
            "XAUUSD") BROKER_SYMBOL="XAUUSD-Z" ;;
            "EURUSD") BROKER_SYMBOL="EURUSD-Z" ;;
            "GBPUSD") BROKER_SYMBOL="GBPUSD-Z" ;;
            "US500")  BROKER_SYMBOL="[SP500]-Z" ;;
            "US100")  BROKER_SYMBOL="[NQ100]-Z" ;;
            *)        BROKER_SYMBOL="$INSTRUMENT" ;;
        esac
    else
        case "$INSTRUMENT" in
            "US100") BROKER_SYMBOL="USTEC" ;;
            *)       BROKER_SYMBOL="$INSTRUMENT" ;;
        esac
    fi
fi
export BROKER_SYMBOL

BRIDGE_LOG="/tmp/scalper_v6_bridge_${INSTRUMENT}.log"
TVCHART_LOG="/tmp/tv_chart_standalone_${INSTRUMENT}.log"
HMM_LOG="/tmp/hmm_viz_panel_${INSTRUMENT}.log"
PANEL_LOG="/tmp/trading_panel_${INSTRUMENT}.log"
INDICATOR_LOG="/tmp/indicator_panel_${INSTRUMENT}.log"
ADVISOR_LOG="/tmp/scalper_advisor_${INSTRUMENT}.log"
COPILOT_LOG="/tmp/copilot_panel_${INSTRUMENT}.log"
WATCHDOG_LOG="/data/LGBM_copilot/logs/watchdog.log"
BRIDGE_PID_FILE="/tmp/scalper_v6_bridge_${INSTRUMENT}.pid"
TVCHART_PID_FILE="/tmp/tv_chart_standalone_${INSTRUMENT}.pid"
HMM_PID_FILE="/tmp/hmm_viz_panel_${INSTRUMENT}.pid"
PANEL_PID_FILE="/tmp/trading_panel_${INSTRUMENT}.pid"
INDICATOR_PID_FILE="/tmp/indicator_panel_${INSTRUMENT}.pid"
ADVISOR_PID_FILE="/tmp/scalper_advisor_${INSTRUMENT}.pid"
COPILOT_PID_FILE="/tmp/copilot_panel_${INSTRUMENT}.pid"
WATCHDOG_PID_FILE="/tmp/scalper_watchdog_${INSTRUMENT}.pid"
V9_GUERRILLA_RUNNER="/data/LGBM_copilot/src/btc_v9_guerrilla/live_runner.py"
V9_GUERRILLA_LOG="/tmp/v9_guerrilla_${INSTRUMENT}.log"
V9_GUERRILLA_PID_FILE="/tmp/v9_guerrilla_${INSTRUMENT}.pid"

# ─── V9 GUERRILLA 5m (SZIGORÚAN OPCIONÁLIS, ALAPBÓL KI) ───
if [ -z "${V9_GUERRILLA_MODE:-}" ] && [ -f "/data/LGBM_copilot/state/launcher_prefs.json" ]; then
    V9_GUERRILLA_MODE=$(python3 -c '
import json
try:
    d = json.load(open("/data/LGBM_copilot/state/launcher_prefs.json", "r", encoding="utf-8"))
    print(d.get("v9_guerrilla_mode", "off"))
except Exception:
    print("off")
' 2>/dev/null || echo "off")
fi
V9_GUERRILLA_MODE=$(echo "${V9_GUERRILLA_MODE:-off}" | tr '[:upper:]' '[:lower:]')
case "$V9_GUERRILLA_MODE" in
    shadow|demo) ;;
    *) V9_GUERRILLA_MODE="off" ;;
esac
if [ "$INSTRUMENT" != "BTCUSD" ] || [ "$BROKER" = "ADMIRALS" ]; then
    V9_GUERRILLA_MODE="off"
fi
export V9_GUERRILLA_MODE

export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-}"
export DISPLAY="${DISPLAY:-:0}"
: "${HUD_NO_GPU:=1}"
export HUD_NO_GPU
: "${TV_CHART_THROTTLE:=0.25}"
export TV_CHART_THROTTLE

# ─── BRIDGE ───
is_bridge_running() {
    if [ -f "$BRIDGE_PID_FILE" ] && kill -0 "$(cat "$BRIDGE_PID_FILE")" 2>/dev/null; then
        return 0
    fi
    local pid=$(pgrep -f 'scalper_v6_online_bridge.py' | head -1)
    if [ -n "$pid" ]; then
        echo "$pid" > "$BRIDGE_PID_FILE"
        return 0
    fi
    return 1
}

start_bridge() {
    # Port 5556 és 5557 zombi ellenőrzés indulás előtt
    for port in 5556 5557; do
        local pids=$(ss -tulpn 2>/dev/null | grep ":$port " | grep -o 'pid=[0-9]*' | cut -d= -f2)
        if [ -n "$pids" ]; then
            for p in $pids; do
                if [ ! -f "$BRIDGE_PID_FILE" ] || [ "$p" != "$(cat "$BRIDGE_PID_FILE" 2>/dev/null)" ]; then
                    echo "⚠️ Port $port foglalt zombi process által (PID $p)! Felszámolás..."
                    kill -9 "$p" 2>/dev/null || true
                fi
            done
        fi
    done
    if is_bridge_running; then
        echo "✅ Bridge már fut (PID $(cat "$BRIDGE_PID_FILE"))"
        return 0
    fi
    echo "🚀 Bridge indítása... (TCP 5556 → ZMQ PUB 5557)"
    source "$VENV/bin/activate"
    setsid nohup python3 -u "$BRIDGE" > "$BRIDGE_LOG" 2>&1 &
    local pid=$!
    echo "$pid" > "$BRIDGE_PID_FILE"
    sleep 5
    if kill -0 $pid 2>/dev/null; then
        echo "   ✅ Bridge fut (PID $pid)"
        echo "   📝 Log: $BRIDGE_LOG"
    else
        echo "   ❌ Bridge indítás sikertelen!"
        tail -5 "$BRIDGE_LOG" 2>/dev/null
        rm -f "$BRIDGE_PID_FILE"
        return 1
    fi
}

stop_bridge() {
    if is_bridge_running; then
        local pid=$(cat "$BRIDGE_PID_FILE")
        echo "⏹️  Bridge leállítása (PID $pid)..."
        kill "$pid" 2>/dev/null || true
        sleep 2
        kill -9 "$pid" 2>/dev/null || true
        rm -f "$BRIDGE_PID_FILE"
        echo "   ✅ Bridge leállt"
    else
        echo "   ℹ️  Bridge nem futott"
        rm -f "$BRIDGE_PID_FILE"
    fi
}

# ─── NUKLEÁRIS KILL ───
# Megöl MINDEN ragadt folyamatot: QtWebEngine renderer, árvák, zombie python-ök
nuclear_kill() {
    echo "☢️  Nukleáris kill — minden ragadt folyamat kilövése..."
    local killed=0
    # QtWebEngine renderer (gyakran ragad, 50%+ CPU)
    for pid in $(pgrep -f 'QtWebEngineProcess.*renderer' 2>/dev/null); do
        kill -9 "$pid" 2>/dev/null && ((killed++))
    done
    # Árva bridge
    for pid in $(pgrep -f 'scalper_v6_online_bridge.py' 2>/dev/null); do
        kill -9 "$pid" 2>/dev/null && ((killed++))
    done
    # Árva tv_chart
    for pid in $(pgrep -f 'tv_chart_standalone.py' 2>/dev/null); do
        kill -9 "$pid" 2>/dev/null && ((killed++))
    done
    # Árva hmm_viz_panel
    for pid in $(pgrep -f 'hmm_viz_panel.py' 2>/dev/null); do
        kill -9 "$pid" 2>/dev/null && ((killed++))
    done
    # Árva trading panel
    for pid in $(pgrep -f 'trading_panel/main.py' 2>/dev/null); do
        kill -9 "$pid" 2>/dev/null && ((killed++))
    done
    # Árva tv_chart_runner wrapper
    for pid in $(pgrep -f 'tv_chart_runner.sh' 2>/dev/null); do
        kill -9 "$pid" 2>/dev/null && ((killed++))
    done
    # Árva indicator_panel
    for pid in $(pgrep -f 'indicator_panel.py' 2>/dev/null); do
        kill -9 "$pid" 2>/dev/null && ((killed++))
    done
    # Árva advisor
    for pid in $(pgrep -f 'advisor_window.py' 2>/dev/null); do
        kill -9 "$pid" 2>/dev/null && ((killed++))
    done
    # Árva copilot_panel
    for pid in $(pgrep -f 'copilot_panel.py' 2>/dev/null); do
        kill -9 "$pid" 2>/dev/null && ((killed++))
    done
    # Árva smc_live_trader
    for pid in $(pgrep -f 'smc_live_trader.py' 2>/dev/null); do
        kill -9 "$pid" 2>/dev/null && ((killed++))
    done
    # Árva v9_guerrilla
    for pid in $(pgrep -f 'btc_v9_guerrilla/live_runner.py' 2>/dev/null); do
        kill -9 "$pid" 2>/dev/null && ((killed++))
    done
    # Árva watchdog
    for pid in $(pgrep -f 'scalper_watchdog.py' 2>/dev/null); do
        kill -9 "$pid" 2>/dev/null && ((killed++))
    done
    # PID fájlok takarítása
    rm -f "$BRIDGE_PID_FILE" "$TVCHART_PID_FILE" "$HMM_PID_FILE" "$PANEL_PID_FILE" "$INDICATOR_PID_FILE" "$ADVISOR_PID_FILE" "$COPILOT_PID_FILE" "$WATCHDOG_PID_FILE" "$V9_GUERRILLA_PID_FILE" /tmp/smc_live_trader_*.pid
    sleep 1
    if [ "$killed" -gt 0 ]; then
        echo "   ✅ $killed ragadt folyamat kilőve"
    else
        echo "   ℹ️  Nem volt ragadt folyamat"
    fi
}

# ─── TV CHART (QWebEngineView, tv_chart_standalone.py) ───
is_tvchart_running() {
    if [ -f "$TVCHART_PID_FILE" ] && kill -0 "$(cat "$TVCHART_PID_FILE")" 2>/dev/null; then
        return 0
    fi
    # Keresse a runner scriptet VAGY a python tv_chart_standalone.py-t
    local pid=$(pgrep -f 'tv_chart_runner.sh\|tv_chart_standalone.py' | head -1)
    if [ -n "$pid" ]; then
        echo "$pid" > "$TVCHART_PID_FILE"
        return 0
    fi
    return 1
}

start_tvchart() {
    if is_tvchart_running; then
        echo "✅ TV Chart már fut (PID $(cat "$TVCHART_PID_FILE"))"
        return 0
    fi
    echo "📈 TV Chart indítása (tv_chart_standalone.py, HUD_NO_GPU=$HUD_NO_GPU)"
    source "$VENV/bin/activate"
    # Restart loop wrapper: a Python belső watchdogja sys.exit(42)-t hív
    # Zygote crash-nél → a runner újraindítja a chart-ot (max 5x / 10perc)
    setsid nohup bash /data/LGBM_copilot/tv_chart_runner.sh > "$TVCHART_LOG" 2>&1 &
    local pid=$!
    echo "$pid" > "$TVCHART_PID_FILE"
    sleep 3
    if kill -0 $pid 2>/dev/null; then
        echo "   ✅ TV Chart fut (runner PID $pid, auto-restart BE)"
        echo "   📝 Log: $TVCHART_LOG"
    else
        echo "   ❌ TV Chart indítás sikertelen!"
        tail -10 "$TVCHART_LOG" 2>/dev/null
        rm -f "$TVCHART_PID_FILE"
        return 1
    fi
}

stop_tvchart() {
    if is_tvchart_running; then
        local pid=$(cat "$TVCHART_PID_FILE")
        echo "⏹️  TV Chart leállítása (runner PID $pid)..."
        # 1) A PID fájl a runner bash PID-jét tartalmazza. A runner
        #    elindítja a python3 tv_chart_standalone.py-t (gyerek folyamat).
        #    Kill-eljük a teljes folyamatfát: runner + python + renderer.
        pkill -f 'tv_chart_runner.sh' 2>/dev/null || true
        pkill -f 'tv_chart_standalone.py' 2>/dev/null || true
        # Csak a tv_chart-hez tartozó QtWebEngineProcess-t öljük meg
        # (NE az összeset — az VS Code/Vivaldi renderer-eit is megölné!)
        pkill -f 'QtWebEngineProcess.*tv_chart_standalone' 2>/dev/null || true
        kill "$pid" 2>/dev/null || true
        sleep 2
        kill -9 "$pid" 2>/dev/null || true
        # Biztonsági takarítás: árva python gyerek ha maradt
        pkill -9 -f 'tv_chart_standalone.py' 2>/dev/null || true
        rm -f "$TVCHART_PID_FILE"
        echo "   ✅ TV Chart leállt"
    else
        echo "   ℹ️  TV Chart nem futott"
        rm -f "$TVCHART_PID_FILE"
    fi
}

# ─── PANEL MÓD PREFERENCIA (desktop / background) ───
LAUNCHER_PREFS="/data/LGBM_copilot/state/launcher_prefs.json"
get_panel_mode() {
    local key="$1"
    if [ -f "$LAUNCHER_PREFS" ]; then
        python3 -c "import json; d=json.load(open('$LAUNCHER_PREFS')); print(d.get('${key}_mode', 'desktop'))" 2>/dev/null || echo "desktop"
    else
        echo "desktop"
    fi
}

# ─── HMM PANEL ───
is_hmm_running() {
    if [ -f "$HMM_PID_FILE" ] && kill -0 "$(cat "$HMM_PID_FILE")" 2>/dev/null; then
        return 0
    fi
    local pid=$(pgrep -f 'hmm_viz_panel.py' | head -1)
    if [ -n "$pid" ]; then
        echo "$pid" > "$HMM_PID_FILE"
        return 0
    fi
    return 1
}

start_hmm() {
    local orphans=$(pgrep -f 'hmm_viz_panel.py' 2>/dev/null)
    if [ -n "$orphans" ]; then
        if [ ! -f "$HMM_PID_FILE" ] || ! grep -q "^$(cat "$HMM_PID_FILE" 2>/dev/null)$" <<< "$orphans"; then
            echo "⚠️ Zombi/árva HMM panel folyamat(ok) észlelve ($orphans) — felszámolás..."
            kill $orphans 2>/dev/null || true
            sleep 1
            kill -9 $orphans 2>/dev/null || true
            rm -f "$HMM_PID_FILE"
        fi
    fi
    if is_hmm_running; then
        echo "✅ HMM Panel már fut (PID $(cat "$HMM_PID_FILE"))"
        return 0
    fi
    local hmm_mode
    hmm_mode=$(get_panel_mode "hmm")
    local hmm_flag=""
    if [ "$hmm_mode" = "background" ]; then
        hmm_flag="--background"
        echo "🔮 HMM Panel indítása (HÁTTÉR mód)..."
    else
        echo "🔮 HMM Panel indítása (ASZTAL mód)..."
    fi
    source "$VENV/bin/activate"
    setsid nohup python3 -u "$HMM_PANEL" $hmm_flag > "$HMM_LOG" 2>&1 &
    local pid=$!
    echo "$pid" > "$HMM_PID_FILE"
    sleep 3
    if kill -0 $pid 2>/dev/null; then
        echo "   ✅ HMM Panel fut (PID $pid)"
        echo "   📝 Log: $HMM_LOG"
    else
        echo "   ❌ HMM Panel indítás sikertelen!"
        tail -5 "$HMM_LOG" 2>/dev/null
        rm -f "$HMM_PID_FILE"
        return 1
    fi
}

stop_hmm() {
    if is_hmm_running; then
        local pid=$(cat "$HMM_PID_FILE")
        echo "⏹️  HMM Panel leállítása (PID $pid)..."
        kill "$pid" 2>/dev/null || true
        sleep 2
        kill -9 "$pid" 2>/dev/null || true
        rm -f "$HMM_PID_FILE"
        echo "   ✅ HMM Panel leállt"
    else
        echo "   ℹ️  HMM Panel nem futott"
        rm -f "$HMM_PID_FILE"
    fi
}

# ─── TRADING PANEL (main.py --live) ───
is_panel_running() {
    if [ -f "$PANEL_PID_FILE" ] && kill -0 "$(cat "$PANEL_PID_FILE")" 2>/dev/null; then
        return 0
    fi
    local pid=$(pgrep -f 'trading_panel/main.py' | head -1)
    if [ -n "$pid" ]; then
        echo "$pid" > "$PANEL_PID_FILE"
        return 0
    fi
    return 1
}

start_panel() {
    if is_panel_running; then
        echo "✅ Trading Panel már fut (PID $(cat "$PANEL_PID_FILE"))"
        return 0
    fi
    echo "🎛️  Trading Panel indítása (main.py --live)..."
    source "$VENV/bin/activate"
    setsid nohup python3 -u "$TRADING_PANEL" --live > "$PANEL_LOG" 2>&1 &
    local pid=$!
    echo "$pid" > "$PANEL_PID_FILE"
    sleep 3
    if kill -0 $pid 2>/dev/null; then
        echo "   ✅ Trading Panel fut (PID $pid)"
        echo "   📝 Log: $PANEL_LOG"
    else
        echo "   ❌ Trading Panel indítás sikertelen!"
        tail -5 "$PANEL_LOG" 2>/dev/null
        rm -f "$PANEL_PID_FILE"
        return 1
    fi
}

stop_panel() {
    if is_panel_running; then
        local pid=$(cat "$PANEL_PID_FILE")
        echo "⏹️  Trading Panel leállítása (PID $pid)..."
        kill "$pid" 2>/dev/null || true
        sleep 2
        kill -9 "$pid" 2>/dev/null || true
        rm -f "$PANEL_PID_FILE"
        echo "   ✅ Trading Panel leállt"
    else
        echo "   ℹ️  Trading Panel nem futott"
        rm -f "$PANEL_PID_FILE"
    fi
}

# ─── INDICATOR PANEL (Hybrid Momentum + Flow, PyQt6, ZMQ SUB 5557) ───
is_indicator_running() {
    if [ -f "$INDICATOR_PID_FILE" ] && kill -0 "$(cat "$INDICATOR_PID_FILE")" 2>/dev/null; then
        return 0
    fi
    local pid=$(pgrep -f 'indicator_panel.py' | head -1)
    if [ -n "$pid" ]; then
        echo "$pid" > "$INDICATOR_PID_FILE"
        return 0
    fi
    return 1
}

start_indicator() {
    if is_indicator_running; then
        echo "✅ Indicator Panel már fut (PID $(cat "$INDICATOR_PID_FILE"))"
        return 0
    fi
    local ind_mode
    ind_mode=$(get_panel_mode "indicator")
    local ind_flag=""
    if [ "$ind_mode" = "background" ]; then
        ind_flag="--background"
        echo "📊 Indicator Panel indítása (HÁTTÉR mód, ZMQ SUB 5557)..."
    else
        echo "📊 Indicator Panel indítása (ASZTAL mód, Momentum Pulse + Hybrid Flow, ZMQ SUB 5557)..."
    fi
    source "$VENV/bin/activate"
    setsid nohup python3 -u "$INDICATOR_PANEL" $ind_flag > "$INDICATOR_LOG" 2>&1 &
    local pid=$!
    echo "$pid" > "$INDICATOR_PID_FILE"
    sleep 3
    if kill -0 $pid 2>/dev/null; then
        echo "   ✅ Indicator Panel fut (PID $pid)"
        echo "   📝 Log: $INDICATOR_LOG"
    else
        echo "   ❌ Indicator Panel indítás sikertelen!"
        tail -5 "$INDICATOR_LOG" 2>/dev/null
        rm -f "$INDICATOR_PID_FILE"
        return 1
    fi
}

stop_indicator() {
    if is_indicator_running; then
        local pid=$(cat "$INDICATOR_PID_FILE")
        echo "⏹️  Indicator Panel leállítása (PID $pid)..."
        kill "$pid" 2>/dev/null || true
        sleep 2
        kill -9 "$pid" 2>/dev/null || true
        rm -f "$INDICATOR_PID_FILE"
        echo "   ✅ Indicator Panel leállt"
    else
        echo "   ℹ️  Indicator Panel nem futott"
        rm -f "$INDICATOR_PID_FILE"
    fi
}

# ─── SCALPER ADVISOR (Dual-Column MTF TRA-TCN + HMM Fusion) ───
is_advisor_running() {
    if [ -f "$ADVISOR_PID_FILE" ] && kill -0 "$(cat "$ADVISOR_PID_FILE")" 2>/dev/null; then
        return 0
    fi
    local pid=$(pgrep -f 'advisor_window.py' | head -1)
    if [ -n "$pid" ]; then
        echo "$pid" > "$ADVISOR_PID_FILE"
        return 0
    fi
    return 1
}

start_advisor() {
    local orphans=$(pgrep -f 'advisor_window.py' 2>/dev/null)
    if [ -n "$orphans" ]; then
        if [ ! -f "$ADVISOR_PID_FILE" ] || ! grep -q "^$(cat "$ADVISOR_PID_FILE" 2>/dev/null)$" <<< "$orphans"; then
            echo "⚠️ Zombi/árva Advisor folyamat(ok) észlelve ($orphans) — felszámolás..."
            kill $orphans 2>/dev/null || true
            sleep 1
            kill -9 $orphans 2>/dev/null || true
            rm -f "$ADVISOR_PID_FILE"
        fi
    fi
    if is_advisor_running; then
        echo "✅ Scalper Advisor már fut (PID $(cat "$ADVISOR_PID_FILE"))"
        return 0
    fi
    echo "🧠 Scalper Advisor indítása (TRA-TCN + HMM, symbol=$INSTRUMENT)..."
    source "$VENV/bin/activate"
    setsid nohup python3 -u "$ADVISOR" --symbol "$INSTRUMENT" > "$ADVISOR_LOG" 2>&1 &
    local pid=$!
    echo "$pid" > "$ADVISOR_PID_FILE"
    sleep 3
    if kill -0 $pid 2>/dev/null; then
        echo "   ✅ Scalper Advisor fut (PID $pid)"
        echo "   📝 Log: $ADVISOR_LOG"
    else
        echo "   ❌ Scalper Advisor indítás sikertelen!"
        tail -5 "$ADVISOR_LOG" 2>/dev/null
        rm -f "$ADVISOR_PID_FILE"
        return 1
    fi
}

stop_advisor() {
    if is_advisor_running; then
        local pid=$(cat "$ADVISOR_PID_FILE")
        echo "⏹️  Scalper Advisor leállítása (PID $pid)..."
        kill "$pid" 2>/dev/null || true
        sleep 2
        kill -9 "$pid" 2>/dev/null || true
        rm -f "$ADVISOR_PID_FILE"
        echo "   ✅ Scalper Advisor leállt"
    else
        echo "   ℹ️  Scalper Advisor nem futott"
        rm -f "$ADVISOR_PID_FILE"
    fi
}

# ─── MT5 ELLENŐRZÉS ───
check_mt5() {
    if pgrep -f 'terminal64.exe' >/dev/null 2>&1; then
        return 0
    fi
    return 1
}

# ─── COPILOT PANEL (PyQt6 RL+SL Vezérlő Panel) ───
is_copilot_running() {
    if [ -f "$COPILOT_PID_FILE" ] && kill -0 "$(cat "$COPILOT_PID_FILE")" 2>/dev/null; then
        return 0
    fi
    local pid=$(pgrep -f 'copilot_panel.py' | head -1)
    if [ -n "$pid" ]; then
        echo "$pid" > "$COPILOT_PID_FILE"
        return 0
    fi
    return 1
}

start_copilot() {
    source "$VENV/bin/activate"
    # Feltétlenül STOP módban (trading_enabled=false) induljon minden újraindításkor!
    python3 -c "
import sys; sys.path.insert(0, '/data/LGBM_copilot/src')
from copilot_config import load_copilot_config, save_copilot_config
c = load_copilot_config()
c.trading_enabled = False
save_copilot_config(c)
" 2>/dev/null || true
    if is_copilot_running; then
        echo "✅ Copilot Panel már fut (PID $(cat "$COPILOT_PID_FILE"))"
    else
        echo "🎛️  RL+SL Copilot Panel indítása (PyQt6, instrument=$INSTRUMENT)..."
        PYTHONPATH=/data/LGBM_copilot/src INSTRUMENT="$INSTRUMENT" SYMBOL="$INSTRUMENT" setsid nohup python3 -u "$COPILOT_PANEL" > "$COPILOT_LOG" 2>&1 &
        local pid=$!
        echo "$pid" > "$COPILOT_PID_FILE"
        sleep 1
        if kill -0 $pid 2>/dev/null; then
            echo "   ✅ Copilot Panel aktív (PID $pid)"
        else
            echo "   ❌ Copilot Panel indítás sikertelen!"
            rm -f "$COPILOT_PID_FILE"
            return 1
        fi
    fi

    # BTCUSD esetén indítjuk a Mély-L2 Orderbook SIGINT gyűjtőt is
    if [ "$INSTRUMENT" = "BTCUSD" ]; then
        start_btc_sigint || true
    fi

    # Copilot Trader motor (smc_live_trader.py) indítása
    # Ütközés-védelem: ha v9 Demo mód aktív BTCUSD-n, NEM futtatjuk a régi smc_live_trader-t egyszerre!
    if [ "$INSTRUMENT" = "BTCUSD" ] && [ "$V9_GUERRILLA_MODE" = "demo" ]; then
        local old_tr=$(pgrep -f 'smc_live_trader.py' 2>/dev/null)
        if [ -n "$old_tr" ]; then
            echo "🛡️  [v9 Demo] Régi smc_live_trader leállítása ($old_tr) az ütközés elkerüléséért..."
            kill $old_tr 2>/dev/null || true
            sleep 1
            kill -9 $old_tr 2>/dev/null || true
        fi
        rm -f /tmp/smc_live_trader_*.pid
        echo "ℹ️  [v9 Demo] Régi smc_live_trader kihagyva — kizárólag a v9 Gerilla 5m Demo motor kereskedik!"
    else
        local trader_pid=$(pgrep -f 'smc_live_trader.py' | head -1)
        if [ -n "$trader_pid" ]; then
            echo "$trader_pid" > "/tmp/smc_live_trader_${INSTRUMENT}.pid"
            echo "✅ Copilot Trader (smc_live_trader.py) már fut (PID $trader_pid)"
        else
            echo "🤖 Copilot Trader (smc_live_trader.py) indítása..."
            bash /data/LGBM_copilot/smc_trader_start.sh
        fi
    fi
}

is_btc_sigint_running() {
    pgrep -f 'btc_nsa_sigint_orderbook_fa_lgbm_mcts.py' >/dev/null 2>&1
}

start_btc_sigint() {
    if [ "$INSTRUMENT" != "BTCUSD" ]; then
        return 0
    fi
    if is_btc_sigint_running; then
        echo "✅ BTC Mély-L2 Orderbook SIGINT már fut (PID $(pgrep -f 'btc_nsa_sigint_orderbook_fa_lgbm_mcts.py' | head -1))"
        return 0
    fi
    local sig_script="/data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/btc_nsa_sigint_orderbook_fa_lgbm_mcts.py"
    if [ -f "$sig_script" ]; then
        echo "🛰️  BTC Mély-L2 Orderbook SIGINT gyűjtő indítása..."
        source "$VENV/bin/activate"
        PYTHONPATH=/data/LGBM_copilot/src setsid nohup python3 -u "$sig_script" > /tmp/btc_sigint_daemon.log 2>&1 &
        sleep 1
    fi
}

stop_btc_sigint() {
    local sig_pids=$(pgrep -f 'btc_nsa_sigint_orderbook_fa_lgbm_mcts.py' 2>/dev/null)
    if [ -n "$sig_pids" ]; then
        echo "⏹️  BTC Mély-L2 Orderbook SIGINT leállítása ($sig_pids)..."
        kill $sig_pids 2>/dev/null || true
    fi
}

stop_copilot() {
    if is_copilot_running; then
        local pid=$(cat "$COPILOT_PID_FILE")
        echo "⏹️  Copilot Panel leállítása (PID $pid)..."
        kill "$pid" 2>/dev/null || true
        sleep 1
        kill -9 "$pid" 2>/dev/null || true
        rm -f "$COPILOT_PID_FILE"
    else
        rm -f "$COPILOT_PID_FILE"
    fi
    local trader_pids=$(pgrep -f 'smc_live_trader.py' 2>/dev/null)
    if [ -n "$trader_pids" ]; then
        echo "⏹️  Copilot Trader (smc_live_trader.py) leállítása ($trader_pids)..."
        kill $trader_pids 2>/dev/null || true
        sleep 1
        kill -9 $trader_pids 2>/dev/null || true
    fi
    rm -f /tmp/smc_live_trader_*.pid
}

# ─── V9 GUERRILLA 5m (SHADOW / DEMO) ───
is_v9_guerrilla_running() {
    if [ -f "$V9_GUERRILLA_PID_FILE" ] && kill -0 "$(cat "$V9_GUERRILLA_PID_FILE")" 2>/dev/null; then
        return 0
    fi
    local pid=$(pgrep -f 'btc_v9_guerrilla/live_runner.py' | head -1)
    if [ -n "$pid" ]; then
        echo "$pid" > "$V9_GUERRILLA_PID_FILE"
        return 0
    fi
    return 1
}

start_v9_guerrilla() {
    if [ "$V9_GUERRILLA_MODE" = "off" ] || [ "$INSTRUMENT" != "BTCUSD" ] || [ "$BROKER" = "ADMIRALS" ]; then
        echo "   ℹ️  v9 Gerilla 5m: KI (mód=${V9_GUERRILLA_MODE}, instrument=${INSTRUMENT})"
        return 0
    fi
    if is_v9_guerrilla_running; then
        echo "✅ v9 Gerilla 5m már fut (PID $(cat "$V9_GUERRILLA_PID_FILE"), mód=$V9_GUERRILLA_MODE)"
        return 0
    fi
    echo "⚔️  v9 Gerilla 5m indítása (mód=$V9_GUERRILLA_MODE, symbol=$INSTRUMENT, TRA_TCN_DISABLED=1)..."
    source "$VENV/bin/activate"
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 \
    TRA_TCN_DISABLED=1 \
    PYTHONPATH=/data/LGBM_copilot/src \
    HISTORY_INIT_PATH="$HISTORY_INIT_PATH" \
    V9_GUERRILLA_MODE="$V9_GUERRILLA_MODE" \
    setsid nohup "$VENV/bin/python" -u "$V9_GUERRILLA_RUNNER" \
        --mode "$V9_GUERRILLA_MODE" --symbol "$INSTRUMENT" \
        >> "$V9_GUERRILLA_LOG" 2>&1 &
    local pid=$!
    echo "$pid" > "$V9_GUERRILLA_PID_FILE"
    sleep 2
    if kill -0 $pid 2>/dev/null; then
        echo "   ✅ v9 Gerilla 5m fut (PID $pid, mód=$V9_GUERRILLA_MODE)"
        echo "   📝 Log: $V9_GUERRILLA_LOG"
    else
        echo "   ❌ v9 Gerilla 5m indítás sikertelen!"
        tail -10 "$V9_GUERRILLA_LOG" 2>/dev/null
        rm -f "$V9_GUERRILLA_PID_FILE"
        return 1
    fi
}

stop_v9_guerrilla() {
    if is_v9_guerrilla_running; then
        local pid=$(cat "$V9_GUERRILLA_PID_FILE")
        echo "⏹️  v9 Gerilla 5m leállítása (PID $pid)..."
        kill "$pid" 2>/dev/null || true
        sleep 1
        kill -9 "$pid" 2>/dev/null || true
    fi
    pkill -f 'btc_v9_guerrilla/live_runner.py' 2>/dev/null || true
    rm -f "$V9_GUERRILLA_PID_FILE"
}

# ─── WATCHDOG (Rendszer & Chart Watchdog) ───
is_watchdog_running() {
    if [ -f "$WATCHDOG_PID_FILE" ] && kill -0 "$(cat "$WATCHDOG_PID_FILE")" 2>/dev/null; then
        return 0
    fi
    local pid=$(pgrep -f 'scalper_watchdog.py' | head -1)
    if [ -n "$pid" ]; then
        echo "$pid" > "$WATCHDOG_PID_FILE"
        return 0
    fi
    return 1
}

start_watchdog() {
    if is_watchdog_running; then
        echo "✅ Watchdog már fut (PID $(cat "$WATCHDOG_PID_FILE"))"
        return 0
    fi
    echo "🛡️  Scalper Rendszer & Chart Watchdog indítása..."
    source "$VENV/bin/activate"
    setsid nohup python3 -u "$WATCHDOG" "$INSTRUMENT" > "$WATCHDOG_LOG" 2>&1 &
    local pid=$!
    echo "$pid" > "$WATCHDOG_PID_FILE"
    sleep 1
    if kill -0 $pid 2>/dev/null; then
        echo "   ✅ Watchdog aktív (PID $pid)"
        echo "   📝 Log: $WATCHDOG_LOG"
    else
        echo "   ❌ Watchdog indítás sikertelen!"
        tail -5 "$WATCHDOG_LOG" 2>/dev/null
        rm -f "$WATCHDOG_PID_FILE"
        return 1
    fi
}

stop_watchdog() {
    if is_watchdog_running; then
        local pid=$(cat "$WATCHDOG_PID_FILE")
        echo "⏹️  Watchdog leállítása (PID $pid)..."
        kill "$pid" 2>/dev/null || true
        sleep 1
        kill -9 "$pid" 2>/dev/null || true
        rm -f "$WATCHDOG_PID_FILE"
        echo "   ✅ Watchdog leállt"
    else
        echo "   ℹ️  Watchdog nem futott"
        rm -f "$WATCHDOG_PID_FILE"
    fi
}

# ─── STÁTUSZ ───
show_status() {
    echo "═══════════════════════════════════════════════════"
    echo "  Scalper TV+HMM — STÁTUSZ ($INSTRUMENT • $BROKER [$BROKER_SYMBOL] • Bracket: $BRACKET_MODE)"
    echo "═══════════════════════════════════════════════════"
    if check_mt5; then
        echo "  🟢 MetaTrader 5   PID $(pgrep -f 'terminal64.exe' | head -1)  (Wine terminal64.exe)"
    else
        echo "  🔴 MetaTrader 5   NEM FUT (terminal64.exe nincs elindítva!)"
    fi
    if ss -tn 2>/dev/null | grep ESTAB | grep -q ":5556"; then
        echo "  🟢 MT5 EA Link    CSATLAKOZVA (TCP 5556 aktív)"
    else
        echo "  🟡 MT5 EA Link    VÁRAKOZÁS (TCP 5556 nincs EA kliens)"
    fi
    if is_bridge_running; then
        echo "  🟢 Bridge         PID $(cat "$BRIDGE_PID_FILE")  (ZMQ PUB 5557)"
    else
        echo "  🔴 Bridge         nem fut"
    fi
    if is_tvchart_running; then
        echo "  🟢 TV Chart       PID $(cat "$TVCHART_PID_FILE")  (QWebEngineView, ZMQ SUB 5557)"
    else
        echo "  🔴 TV Chart       nem fut"
    fi
    if is_hmm_running; then
        echo "  🟢 HMM Panel      PID $(cat "$HMM_PID_FILE")  (PyQt5, ZMQ SUB 5557)"
    else
        echo "  🔴 HMM Panel      nem fut"
    fi
    if is_panel_running; then
        echo "  🟢 Trading Panel  PID $(cat "$PANEL_PID_FILE")  (main.py --live, ZMQ SUB 5557)"
    else
        echo "  🔴 Trading Panel  nem fut"
    fi
    if is_indicator_running; then
        echo "  🟢 Indicator      PID $(cat "$INDICATOR_PID_FILE")  (Momentum+Flow, ZMQ SUB 5557)"
    else
        echo "  🔴 Indicator      nem fut"
    fi
    if is_advisor_running; then
        echo "  🟢 Advisor        PID $(cat "$ADVISOR_PID_FILE")  (TRA-TCN+HMM, ZMQ SUB 5557)"
    else
        echo "  🔴 Advisor        nem fut"
    fi
    if is_copilot_running; then
        echo "  🟢 Copilot Panel  PID $(cat "$COPILOT_PID_FILE")  (PyQt6 RL+SL Vezérlő)"
    else
        echo "  🔴 Copilot Panel  nem fut"
    fi
    if [ "$INSTRUMENT" = "BTCUSD" ]; then
        if is_btc_sigint_running; then
            echo "  🟢 BTC Mély-L2    PID $(pgrep -f 'btc_nsa_sigint_orderbook_fa_lgbm_mcts.py' | head -1)  (Orderbook SIGINT)"
        else
            echo "  🔴 BTC Mély-L2    nem fut"
        fi
    fi
    if is_watchdog_running; then
        echo "  🟢 Watchdog       PID $(cat "$WATCHDOG_PID_FILE")  (Hibanapló + Auto-Recovery)"
    else
        echo "  🔴 Watchdog       nem fut"
    fi
    if [ "$INSTRUMENT" = "BTCUSD" ]; then
        if is_v9_guerrilla_running; then
            echo "  🟢 v9 Gerilla 5m  PID $(cat "$V9_GUERRILLA_PID_FILE")  (mód=$V9_GUERRILLA_MODE)"
        else
            echo "  ⚪ v9 Gerilla 5m  nem fut (mód=$V9_GUERRILLA_MODE)"
        fi
    fi
    # QtWebEngine renderer
    local renderer_pids=$(pgrep -f 'QtWebEngineProcess.*renderer' 2>/dev/null)
    if [ -n "$renderer_pids" ]; then
        echo "  ⚠️  QtWebEngine renderer(s): $(echo $renderer_pids | tr '\n' ' ')"
    fi
    echo "═══════════════════════════════════════════════════"
}

# ─── FŐ LOGIKA ───
case "${1:-start}" in
    start)
        if [ -n "$2" ]; then
            case "$2" in
                bridge)       start_bridge ;;
                tvchart)      start_tvchart ;;
                hmm)          start_hmm ;;
                panel)        start_panel ;;
                indicator)    start_indicator ;;
                advisor)      start_advisor ;;
                copilot)      start_copilot ;;
                v9_guerrilla) start_v9_guerrilla ;;
                watchdog)     start_watchdog ;;
                *) echo "❌ Ismeretlen modul: $2. Elérhető: bridge, tvchart, hmm, panel, indicator, advisor, copilot, v9_guerrilla, watchdog"; exit 1 ;;
            esac
            exit 0
        fi
        echo "╔═══════════════════════════════════════════════════╗"
        echo "║   TV + HMM — INDÍTÁS ($INSTRUMENT)                ║"
        echo "╚═══════════════════════════════════════════════════╝"
        nuclear_kill
        sleep 1

        if ! check_mt5; then
            echo "🚀 MetaTrader 5 (terminal64.exe) automatikus indítása Wine alatt [$BROKER]..."
            env WINEPREFIX=/home/Jules/.wine setsid nohup wine "$MT5_TERMINAL_PATH" >/dev/null 2>&1 &
            sleep 4
        fi

        FAILED=0
        start_bridge    || { echo "⚠️  Bridge indítás elbukott, de folytatjuk!"; FAILED=$((FAILED+1)); }
        start_tvchart   || { echo "⚠️  TV Chart indítás elbukott, de folytatjuk!"; FAILED=$((FAILED+1)); }
        start_hmm       || { echo "⚠️  HMM Panel indítás elbukott, de folytatjuk!"; FAILED=$((FAILED+1)); }
        start_panel     || { echo "⚠️  Trading Panel indítás elbukott, de folytatjuk!"; FAILED=$((FAILED+1)); }
        start_indicator || { echo "⚠️  Indicator Panel indítás elbukott, de folytatjuk!"; FAILED=$((FAILED+1)); }
        start_advisor   || { echo "⚠️  Scalper Advisor indítás elbukott, de folytatjuk!"; FAILED=$((FAILED+1)); }
        start_copilot      || { echo "⚠️  Copilot Panel indítás elbukott, de folytatjuk!"; FAILED=$((FAILED+1)); }
        start_v9_guerrilla || { echo "⚠️  v9 Gerilla 5m indítás elbukott, de folytatjuk!"; FAILED=$((FAILED+1)); }
        start_watchdog     || { echo "⚠️  Watchdog indítás elbukott, de folytatjuk!"; FAILED=$((FAILED+1)); }
        echo ""
        show_status
        echo ""
        if [ "$FAILED" -gt 0 ]; then
            echo "⚠️  $FAILED komponens indítása elbukott! Lásd fenti hibákat."
        else
            echo "🎉 Minden komponens sikeresen elindult!"
        fi
        echo "🎯 Leállítás: $0 stop"
        echo "📊 Státusz:   $0 status"
        ;;
    stop)
        if [ -n "$2" ]; then
            case "$2" in
                bridge)       stop_bridge ;;
                tvchart)      stop_tvchart ;;
                hmm)          stop_hmm ;;
                panel)        stop_panel ;;
                indicator)    stop_indicator ;;
                advisor)      stop_advisor ;;
                copilot)      stop_copilot ;;
                v9_guerrilla) stop_v9_guerrilla ;;
                watchdog)     stop_watchdog ;;
                *) echo "❌ Ismeretlen modul: $2. Elérhető: bridge, tvchart, hmm, panel, indicator, advisor, copilot, v9_guerrilla, watchdog"; exit 1 ;;
            esac
            exit 0
        fi
        echo "╔═══════════════════════════════════════════════════╗"
        echo "║   TV + HMM — LEÁLLÍTÁS ($INSTRUMENT)              ║"
        echo "╚═══════════════════════════════════════════════════╝"
        stop_watchdog
        stop_v9_guerrilla
        stop_copilot
        stop_btc_sigint
        stop_advisor
        stop_indicator
        stop_panel
        stop_hmm
        stop_tvchart
        stop_bridge
        nuclear_kill
        echo ""
        show_status
        ;;
    restart)
        if [ -n "$2" ]; then
            echo "🔄 Célzott modul-újraindítás: $2..."
            case "$2" in
                bridge)       stop_bridge; sleep 1; start_bridge ;;
                tvchart)      stop_tvchart; sleep 1; start_tvchart ;;
                hmm)          stop_hmm; sleep 1; start_hmm ;;
                panel)        stop_panel; sleep 1; start_panel ;;
                indicator)    stop_indicator; sleep 1; start_indicator ;;
                advisor)      stop_advisor; sleep 1; start_advisor ;;
                copilot)      stop_copilot; sleep 1; start_copilot ;;
                v9_guerrilla) stop_v9_guerrilla; sleep 1; start_v9_guerrilla ;;
                watchdog)     stop_watchdog; sleep 1; start_watchdog ;;
                *) echo "❌ Ismeretlen modul: $2. Elérhető: bridge, tvchart, hmm, panel, indicator, advisor, copilot, v9_guerrilla, watchdog"; exit 1 ;;
            esac
            echo "✅ Modul-újraindítás ($2) kész!"
            exit 0
        fi
        echo "╔═══════════════════════════════════════════════════╗"
        echo "║   TV + HMM — ÚJRAINDÍTÁS ($INSTRUMENT)            ║"
        echo "╚═══════════════════════════════════════════════════╝"
        stop_watchdog
        stop_v9_guerrilla
        stop_copilot
        stop_btc_sigint
        stop_advisor
        stop_indicator
        stop_panel
        stop_hmm
        stop_tvchart
        stop_bridge
        nuclear_kill
        sleep 2

        if ! check_mt5; then
            echo "🚀 MetaTrader 5 (terminal64.exe) automatikus indítása Wine alatt [$BROKER]..."
            env WINEPREFIX=/home/Jules/.wine setsid nohup wine "$MT5_TERMINAL_PATH" >/dev/null 2>&1 &
            sleep 4
        fi

        FAILED=0
        start_bridge    || { echo "⚠️  Bridge indítás elbukott, de folytatjuk!"; FAILED=$((FAILED+1)); }
        start_tvchart   || { echo "⚠️  TV Chart indítás elbukott, de folytatjuk!"; FAILED=$((FAILED+1)); }
        start_hmm       || { echo "⚠️  HMM Panel indítás elbukott, de folytatjuk!"; FAILED=$((FAILED+1)); }
        start_panel     || { echo "⚠️  Trading Panel indítás elbukott, de folytatjuk!"; FAILED=$((FAILED+1)); }
        start_indicator || { echo "⚠️  Indicator Panel indítás elbukott, de folytatjuk!"; FAILED=$((FAILED+1)); }
        start_advisor   || { echo "⚠️  Scalper Advisor indítás elbukott, de folytatjuk!"; FAILED=$((FAILED+1)); }
        start_copilot      || { echo "⚠️  Copilot Panel indítás elbukott, de folytatjuk!"; FAILED=$((FAILED+1)); }
        start_v9_guerrilla || { echo "⚠️  v9 Gerilla 5m indítás elbukott, de folytatjuk!"; FAILED=$((FAILED+1)); }
        start_watchdog     || { echo "⚠️  Watchdog indítás elbukott, de folytatjuk!"; FAILED=$((FAILED+1)); }
        echo ""
        show_status
        if [ "$FAILED" -gt 0 ]; then
            echo "⚠️  $FAILED komponens indítása elbukott!"
        else
            echo "🎉 Minden komponens sikeresen elindult!"
        fi
        ;;
    status)
        show_status
        ;;
    nuke)
        echo "╔═══════════════════════════════════════════════════╗"
        echo "║   ☢️  NUKLEÁRIS KILL — minden kilőve              ║"
        echo "╚═══════════════════════════════════════════════════╝"
        nuclear_kill
        echo ""
        show_status
        ;;
    *)
        echo "Használat: $0 {start|stop|restart|status|nuke}"
        exit 1
        ;;
esac
