#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════
# Scalper V6 Monitoring Státusz Lekérdező
# ═══════════════════════════════════════════════════════════════════════
# Gyors áttekintés: monitor fut-e, utolsó státusz sor, alertek száma
#
# Használat:
#   INSTRUMENT=XAUUSD ./monitor_status.sh
#   ./monitor_status.sh
# ═══════════════════════════════════════════════════════════════════════

INSTRUMENT="${INSTRUMENT:-XAUUSD}"
MON_PID_FILE="/tmp/stability_monitor_${INSTRUMENT}.pid"
HMM_WD_PID_FILE="/tmp/hmm_watchdog_${INSTRUMENT}.pid"
MON_LOG="/tmp/stability_monitor_${INSTRUMENT}.log"
MON_ALERT="/tmp/stability_monitor_${INSTRUMENT}_ALERT.log"
HMM_WD_LOG="/tmp/hmm_watchdog_${INSTRUMENT}.log"

echo "═════════════════════════════════════════════════════"
echo "  Scalper V6 Monitoring Státusz ($INSTRUMENT)"
echo "═════════════════════════════════════════════════════"

# Monitor folyamatok
MON_PID=$(cat "$MON_PID_FILE" 2>/dev/null)
WD_PID=$(cat "$HMM_WD_PID_FILE" 2>/dev/null)

if [ -n "$MON_PID" ] && kill -0 "$MON_PID" 2>/dev/null; then
    echo "  🟢 Stabilitás monitor  PID $MON_PID (fut)"
else
    echo "  🔴 Stabilitás monitor  NEM FUT"
fi

if [ -n "$WD_PID" ] && kill -0 "$WD_PID" 2>/dev/null; then
    echo "  🟢 HMM watchdog        PID $WD_PID (fut)"
else
    echo "  🔴 HMM watchdog        NEM FUT"
fi

echo ""

# Rendszer komponensek
BRIDGE_PID=$(pgrep -f 'scalper_v6_online_bridge.py' | head -1)
TV_PID=$(pgrep -f 'tv_chart_standalone.py' | head -1)
HMM_PID=$(pgrep -f 'hmm_viz_panel.py' | head -1)
MT5_PID=$(pgrep -f 'terminal64.exe' | head -1)

echo "  Rendszer komponensek:"
echo "    Bridge:    ${BRIDGE_PID:-🔴 DOWN}"
echo "    TV Chart:  ${TV_PID:-🔴 DOWN}"
echo "    HMM Panel: ${HMM_PID:-🔴 DOWN}"
echo "    MT5:       ${MT5_PID:-🔴 DOWN}"

echo ""

# Utolsó 3 monitor log sor
if [ -f "$MON_LOG" ]; then
    echo "  Utolsó 3 monitor mérés:"
    tail -3 "$MON_LOG" | sed 's/^/    /'
else
    echo "  (nincs monitor log még)"
fi

echo ""

# Alertek
if [ -f "$MON_ALERT" ]; then
    ALERT_COUNT=$(wc -l < "$MON_ALERT")
    if [ "$ALERT_COUNT" -gt 0 ]; then
        echo "  🚨 Alertek száma: $ALERT_COUNT"
        echo "  Utolsó 5 alert:"
        tail -5 "$MON_ALERT" | sed 's/^/    /'
    else
        echo "  ✅ Nincs alert"
    fi
else
    echo "  ✅ Nincs alert (alert log nem létezik)"
fi

echo ""

# HMM watchdog restartok
if [ -f "$HMM_WD_LOG" ]; then
    RESTART_COUNT=$(grep -c 'auto-restart' "$HMM_WD_LOG" 2>/dev/null)
    echo "  HMM restartok (összes): $RESTART_COUNT"
    if [ "$RESTART_COUNT" -gt 0 ]; then
        echo "  Utolsó 3 restart:"
        tail -3 "$HMM_WD_LOG" | sed 's/^/    /'
    fi
else
    echo "  HMM watchdog log: (nincs még)"
fi

echo "═════════════════════════════════════════════════════"
