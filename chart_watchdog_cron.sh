#!/bin/bash
# chart_watchdog_cron.sh — 3 percenként figyeli a tv_chart_standalone.py chart-ot
# Cél: detektálja hogy a QWebEngineView chart gyertyákat rajzol-e,
#       és észlelje a 5-10 perces Zygote crash-t (fekete ablak).
#
# Log: /tmp/chart_watchdog_cron.log (cron-onként 1 sor)
# Alert log: /tmp/chart_watchdog_ALERT.log (csak crash/probléma esetén)
#
# Állapotok:
#   GYERTYA_RAJZOLAS_OK  = chart él, frissül (chart_idle < 60s), bars count > 0
#   CHART_IDLE           = chart él, de nem frissül (chart_idle 60-300s) — előjele a crash-nek
#   CRASH_GYANU          = chart_idle > 300s VAGY bars=? VAGY attached=False
#   PROCESSZ_HALOTT     = tv_chart_standalone.py nem fut — Zygote crash megtörtént
#
# Crontab: */3 * * * * /data/LGBM_copilot/chart_watchdog_cron.sh

TS=$(date '+%Y-%m-%d %H:%M:%S')
WATCHDOG_LOG="/tmp/tv_chart_watchdog.log"
CRON_LOG="/tmp/chart_watchdog_cron.log"
ALERT_LOG="/tmp/chart_watchdog_ALERT.log"
DEBUG_LOG="/tmp/tv_chart_debug.log"

# 1. Processz él-e?
PID=$(pgrep -f 'tv_chart_standalone.py' | head -1)
if [ -z "$PID" ]; then
    STATUS="PROCESSZ_HALOTT"
    BARS="?"
    CHART_IDLE="?"
    ATTACHED="?"
else
    # 2. Watchdog log utolsó sorának olvasása
    LAST_WD=""
    if [ -f "$WATCHDOG_LOG" ]; then
        LAST_WD=$(tail -1 "$WATCHDOG_LOG" 2>/dev/null)
    fi
    # Formátum: [HH:MM:SS] bars=1502 chart_idle=0s zmq_idle=0s attached=True err=
    BARS=$(echo "$LAST_WD" | grep -oP 'bars=\K[0-9?]+' 2>/dev/null || echo "?")
    CHART_IDLE=$(echo "$LAST_WD" | grep -oP 'chart_idle=\K[0-9]+' 2>/dev/null || echo "999")
    ATTACHED=$(echo "$LAST_WD" | grep -oP 'attached=\K\w+' 2>/dev/null || echo "?")

    # Debug log utolsó módosítási ideje (mennyire friss a diag?)
    DEBUG_AGE=999
    if [ -f "$DEBUG_LOG" ]; then
        DEBUG_AGE=$(( $(date +%s) - $(stat -c %Y "$DEBUG_LOG" 2>/dev/null || echo 0) ))
    fi

    # 3. Állapot meghatározása
    if [ "$CHART_IDLE" = "?" ] || [ "$CHART_IDLE" -gt 300 ]; then
        STATUS="CRASH_GYANU"
    elif [ "$BARS" = "?" ] || [ "$BARS" = "0" ]; then
        STATUS="CRASH_GYANU"
    elif [ "$ATTACHED" = "False" ]; then
        STATUS="CRASH_GYANU"
    elif [ "$CHART_IDLE" -gt 60 ]; then
        STATUS="CHART_IDLE"
    else
        STATUS="GYERTYA_RAJZOLAS_OK"
    fi
fi

# Log sor írása
LOG_LINE="[$TS] status=$STATUS pid=${PID:-NONE} bars=$BARS chart_idle=${CHART_IDLE}s attached=$ATTACHED"
echo "$LOG_LINE" >> "$CRON_LOG"

# Alert ha probléma van
if [ "$STATUS" != "GYERTYA_RAJZOLAS_OK" ]; then
    echo "$LOG_LINE" >> "$ALERT_LOG"
    # Debug log utolsó 10 sor is az alert-be (crash kontextus)
    echo "--- DEBUG LOG TAIL (crash kontextus) ---" >> "$ALERT_LOG"
    tail -10 "$DEBUG_LOG" >> "$ALERT_LOG" 2>/dev/null
    echo "--- WATCHDOG LOG TAIL ---" >> "$ALERT_LOG"
    tail -10 "$WATCHDOG_LOG" >> "$ALERT_LOG" 2>/dev/null
    echo "========================================" >> "$ALERT_LOG"
fi

# Log rotáció (ne nőjön végtelenül — max 5000 sor)
if [ -f "$CRON_LOG" ] && [ $(wc -l < "$CRON_LOG") -gt 5000 ]; then
    tail -3000 "$CRON_LOG" > "${CRON_LOG}.tmp" && mv "${CRON_LOG}.tmp" "$CRON_LOG"
fi
