#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════
# Scalper V6 Monitoring Indító Script
# ═══════════════════════════════════════════════════════════════════════
# Elindítja:
#   1. stability_monitor.sh — 60s-onként ellenőriz minden komponenst
#   2. hmm_watchdog.sh — 30s-onként HMM auto-restart
#
# Használat:
#   INSTRUMENT=XAUUSD ./monitor_start.sh
#   ./monitor_start.sh              # alapértelmezett: XAUUSD
# ═══════════════════════════════════════════════════════════════════════

INSTRUMENT="${INSTRUMENT:-XAUUSD}"
export INSTRUMENT
MONITOR_DIR="/data/LGBM_copilot/monitoring"
MON_PID_FILE="/tmp/stability_monitor_${INSTRUMENT}.pid"
HMM_WD_PID_FILE="/tmp/hmm_watchdog_${INSTRUMENT}.pid"

echo "╔═════════════════════════════════════════════════════╗"
echo "║   Scalper V6 Monitoring — INDÍTÁS ($INSTRUMENT)        ║"
echo "╚═════════════════════════════════════════════════════╝"

# 1. Stabilitás monitor
EXISTING_MON=$(cat "$MON_PID_FILE" 2>/dev/null)
if [ -n "$EXISTING_MON" ] && kill -0 "$EXISTING_MON" 2>/dev/null; then
    echo "⚠️  Stabilitás monitor már fut (PID $EXISTING_MON) — kihagyás"
else
    nohup "$MONITOR_DIR/stability_monitor.sh" > /tmp/stability_monitor_${INSTRUMENT}_stdout.log 2>&1 &
    MON_PID=$!
    echo "$MON_PID" > "$MON_PID_FILE"
    echo "🟢 Stabilitás monitor fut (PID $MON_PID) — 60s-onként ellenőriz"
    echo "   📝 Log:   /tmp/stability_monitor_${INSTRUMENT}.log"
    echo "   🚨 Alert: /tmp/stability_monitor_${INSTRUMENT}_ALERT.log"
fi

# 2. HMM watchdog
EXISTING_WD=$(cat "$HMM_WD_PID_FILE" 2>/dev/null)
if [ -n "$EXISTING_WD" ] && kill -0 "$EXISTING_WD" 2>/dev/null; then
    echo "⚠️  HMM watchdog már fut (PID $EXISTING_WD) — kihagyás"
else
    nohup "$MONITOR_DIR/hmm_watchdog.sh" > /tmp/hmm_watchdog_${INSTRUMENT}_stdout.log 2>&1 &
    WD_PID=$!
    echo "$WD_PID" > "$HMM_WD_PID_FILE"
    echo "🟢 HMM watchdog fut (PID $WD_PID) — 30s-onként auto-restart"
    echo "   📝 Log:   /tmp/hmm_watchdog_${INSTRUMENT}.log"
fi

echo ""
echo "═════════════════════════════════════════════════════"
echo "  Státusz lekérése:"
echo "    tail -f /tmp/stability_monitor_${INSTRUMENT}.log"
echo "  Csak alertek:"
echo "    cat /tmp/stability_monitor_${INSTRUMENT}_ALERT.log"
echo "  Leállítás:"
echo "    $MONITOR_DIR/monitor_stop.sh"
echo "═════════════════════════════════════════════════════"
