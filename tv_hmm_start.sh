#!/bin/bash
# ============================================================
# TV + HMM indító/leállító script (bridge → tv_chart_standalone → hmm)
#
# Sorrend: 1) Bridge (TCP 5556 → ZMQ PUB 5557)
#          2) TV Chart (tv_chart_standalone.py, QWebEngineView, ZMQ SUB 5557)
#          3) HMM Panel (hmm_viz_panel.py, PyQt5, ZMQ SUB 5557)
#
# Használat:
#   ./tv_hmm_start.sh start    # indítás (mindhárom sorban)
#   ./tv_hmm_start.sh stop     # leállítás (hmm → tv → bridge)
#   ./tv_hmm_start.sh restart  # újraindítás
#   ./tv_hmm_start.sh status   # státusz
# ============================================================

set -e

# ─── KONFIG ───
VENV="/home/Jules/jules_venv"
BRIDGE="/data/LGBM_copilot/src/scalper_v6_online_bridge.py"
TV_CHART="/data/LGBM_copilot/src/tv_chart_standalone.py"
HMM_PANEL="/data/LGBM_copilot/src/hmm_viz_panel.py"

: "${INSTRUMENT:=BTCUSD}"
export INSTRUMENT

BRIDGE_LOG="/tmp/scalper_v6_bridge_${INSTRUMENT}.log"
TVCHART_LOG="/tmp/tv_chart_standalone_${INSTRUMENT}.log"
HMM_LOG="/tmp/hmm_viz_panel_${INSTRUMENT}.log"
BRIDGE_PID_FILE="/tmp/scalper_v6_bridge_${INSTRUMENT}.pid"
TVCHART_PID_FILE="/tmp/tv_chart_standalone_${INSTRUMENT}.pid"
HMM_PID_FILE="/tmp/hmm_viz_panel_${INSTRUMENT}.pid"

export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-}"
export DISPLAY="${DISPLAY:-:0}"
: "${HUD_NO_GPU:=1}"
export HUD_NO_GPU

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
    if is_bridge_running; then
        echo "✅ Bridge már fut (PID $(cat "$BRIDGE_PID_FILE"))"
        return 0
    fi
    echo "🚀 Bridge indítása... (TCP 5556 → ZMQ PUB 5557)"
    source "$VENV/bin/activate"
    nohup python3 "$BRIDGE" > "$BRIDGE_LOG" 2>&1 &
    local pid=$!
    echo "$pid" > "$BRIDGE_PID_FILE"
    sleep 2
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
    nohup bash /data/LGBM_copilot/tv_chart_runner.sh > "$TVCHART_LOG" 2>&1 &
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
    if is_hmm_running; then
        echo "✅ HMM Panel már fut (PID $(cat "$HMM_PID_FILE"))"
        return 0
    fi
    echo "🔮 HMM Panel indítása..."
    source "$VENV/bin/activate"
    nohup python3 "$HMM_PANEL" > "$HMM_LOG" 2>&1 &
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

# ─── STÁTUSZ ───
show_status() {
    echo "═══════════════════════════════════════════════════"
    echo "  Scalper TV+HMM — STÁTUSZ ($INSTRUMENT)"
    echo "═══════════════════════════════════════════════════"
    if is_bridge_running; then
        echo "  🟢 Bridge    PID $(cat "$BRIDGE_PID_FILE")  (ZMQ PUB 5557)"
    else
        echo "  🔴 Bridge    nem fut"
    fi
    if is_tvchart_running; then
        echo "  🟢 TV Chart   PID $(cat "$TVCHART_PID_FILE")  (QWebEngineView, ZMQ SUB 5557)"
    else
        echo "  🔴 TV Chart   nem fut"
    fi
    if is_hmm_running; then
        echo "  🟢 HMM Panel  PID $(cat "$HMM_PID_FILE")  (PyQt5, ZMQ SUB 5557)"
    else
        echo "  🔴 HMM Panel  nem fut"
    fi
    echo "═══════════════════════════════════════════════════"
}

# ─── FŐ LOGIKA ───
case "${1:-start}" in
    start)
        echo "╔═══════════════════════════════════════════════════╗"
        echo "║   TV + HMM — INDÍTÁS ($INSTRUMENT)                ║"
        echo "╚═══════════════════════════════════════════════════╝"
        start_bridge
        start_tvchart
        start_hmm
        echo ""
        show_status
        echo ""
        echo "🎯 Leállítás: $0 stop"
        echo "📊 Státusz:   $0 status"
        ;;
    stop)
        echo "╔═══════════════════════════════════════════════════╗"
        echo "║   TV + HMM — LEÁLLÍTÁS ($INSTRUMENT)              ║"
        echo "╚═══════════════════════════════════════════════════╝"
        stop_hmm
        stop_tvchart
        stop_bridge
        echo ""
        show_status
        ;;
    restart)
        echo "╔═══════════════════════════════════════════════════╗"
        echo "║   TV + HMM — ÚJRAINDÍTÁS ($INSTRUMENT)            ║"
        echo "╚═══════════════════════════════════════════════════╝"
        "$0" stop
        sleep 2
        "$0" start
        ;;
    status)
        show_status
        ;;
    *)
        echo "Használat: $0 {start|stop|restart|status}"
        exit 1
        ;;
esac
