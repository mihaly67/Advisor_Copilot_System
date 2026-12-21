#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════
# Scalper V6 Monitoring Leállító Script
# ═══════════════════════════════════════════════════════════════════════
# Leállítja a stabilitás monitort és HMM watchdog-ot.
# A rendszert (Bridge/TV Chart/HMM Panel/MT5) NEM állítja le — csak a monitort!
#
# Használat:
#   INSTRUMENT=XAUUSD ./monitor_stop.sh
#   ./monitor_stop.sh              # alapértelmezett: XAUUSD
# ═══════════════════════════════════════════════════════════════════════

INSTRUMENT="${INSTRUMENT:-XAUUSD}"
MON_PID_FILE="/tmp/stability_monitor_${INSTRUMENT}.pid"
HMM_WD_PID_FILE="/tmp/hmm_watchdog_${INSTRUMENT}.pid"

echo "╔═════════════════════════════════════════════════════╗"
echo "║   Scalper V6 Monitoring — LEÁLLÍTÁS ($INSTRUMENT)      ║"
echo "╚═════════════════════════════════════════════════════╝"

# 1. Stabilitás monitor leállítása
MON_PID=$(cat "$MON_PID_FILE" 2>/dev/null)
if [ -n "$MON_PID" ] && kill -0 "$MON_PID" 2>/dev/null; then
    kill "$MON_PID" 2>/dev/null
    sleep 1
    echo "✅ Stabilitás monitor leállítva (PID $MON_PID)"
    rm -f "$MON_PID_FILE"
else
    echo "⚪ Stabilitás monitor nem fut"
fi

# 2. HMM watchdog leállítása
WD_PID=$(cat "$HMM_WD_PID_FILE" 2>/dev/null)
if [ -n "$WD_PID" ] && kill -0 "$WD_PID" 2>/dev/null; then
    kill "$WD_PID" 2>/dev/null
    sleep 1
    echo "✅ HMM watchdog leállítva (PID $WD_PID)"
    rm -f "$HMM_WD_PID_FILE"
else
    echo "⚪ HMM watchdog nem fut"
fi

echo ""
echo "📝 Megjegyzés: a log fájlok megmaradtak /tmp/-ben."
echo "   A rendszert (Bridge/TV/HMM/MT5) nem állítottam le."
