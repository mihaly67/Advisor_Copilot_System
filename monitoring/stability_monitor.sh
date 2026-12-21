#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════
# Scalper V6 Stabilitás Monitor — 60s-onként ellenőriz minden komponenst
# ═══════════════════════════════════════════════════════════════════════
# Ellenőriz: Bridge, TV Chart, HMM Panel, MT5, TV Chart Runner
# Portok: 5556 (TCP EA→Bridge), 5557 (ZMQ PUB), 5558 (ZMQ REQ/REP modify)
# Stale: bridge log >120s, TV chart watchdog log >300s
# Alert log: /tmp/stability_monitor_ALERT.log (csak rendellenességek)
#
# Használat:
#   ./monitor_start.sh          # elindítja a monitort + HMM watchdog-ot
#   ./monitor_stop.sh           # leállítja
#   tail -f /tmp/stability_monitor.log          # élő státusz
#   cat /tmp/stability_monitor_ALERT.log         # csak alertek
#
# Tesztelve: 2026-11-06, 69 perc XAUUSD demo, Bridge tick=25563, 257 signal
# ═══════════════════════════════════════════════════════════════════════

INSTRUMENT="${INSTRUMENT:-XAUUSD}"
LOG="/tmp/stability_monitor_${INSTRUMENT}.log"
ALERT_LOG="/tmp/stability_monitor_${INSTRUMENT}_ALERT.log"
touch "$LOG" "$ALERT_LOG"

while true; do
    TS=$(date '+%H:%M:%S')
    ALERTS=""

    # 1. Process check — minden komponens
    BRIDGE_PID=$(pgrep -f 'scalper_v6_online_bridge.py' | head -1)
    TV_PID=$(pgrep -f 'tv_chart_standalone.py' | head -1)
    HMM_PID=$(pgrep -f 'hmm_viz_panel.py' | head -1)
    MT5_PID=$(pgrep -f 'terminal64.exe' | head -1)
    RUNNER_PID=$(pgrep -f 'tv_chart_runner.sh' | head -1)

    [ -z "$BRIDGE_PID" ] && ALERTS="$ALERTS BRIDGE_DOWN"
    [ -z "$TV_PID" ] && ALERTS="$ALERTS TV_CHART_DOWN"
    [ -z "$HMM_PID" ] && ALERTS="$ALERTS HMM_DOWN"
    [ -z "$MT5_PID" ] && ALERTS="$ALERTS MT5_DOWN"

    # 2. Port check — ZMQ + TCP
    P5556=$(ss -tlnp 2>/dev/null | grep -c ':5556 ')
    P5557=$(ss -tlnp 2>/dev/null | grep -c ':5557 ')
    P5558=$(ss -tlnp 2>/dev/null | grep -c ':5558 ')
    [ "$P5557" -eq 0 ] && ALERTS="$ALERTS ZMQ_5557_DOWN"

    # 3. Bridge tick flow — bridge log mtime (tick-enként frissül)
    BRIDGE_AGE=999
    if [ -f /tmp/scalper_v6_bridge_${INSTRUMENT}.log ]; then
        LAST_BRIDGE=$(stat -c %Y /tmp/scalper_v6_bridge_${INSTRUMENT}.log 2>/dev/null)
        BRIDGE_AGE=$(( $(date +%s) - LAST_BRIDGE ))
        [ $BRIDGE_AGE -gt 120 ] && ALERTS="$ALERTS BRIDGE_STALE_${BRIDGE_AGE}s"
    fi

    # 4. TV chart aktivitás — a SAJÁT watchdog log-ját nézzük (15s-onként frissül),
    #    NEM a standalone log-ot (az csak startup-nál ír sort → hamis stale alert)
    TV_AGE=999
    if [ -f /tmp/tv_chart_watchdog.log ]; then
        LAST_TV=$(stat -c %Y /tmp/tv_chart_watchdog.log 2>/dev/null)
        TV_AGE=$(( $(date +%s) - LAST_TV ))
        [ $TV_AGE -gt 300 ] && ALERTS="$ALERTS TV_STALE_${TV_AGE}s"
    fi

    # 5. TV chart watchdog alert log (Zygote crash, CALLBACK TIMEOUT, etc.)
    if [ -f /tmp/tv_chart_watchdog_ALERT.log ]; then
        WATCHDOG_ALERTS=$(tail -3 /tmp/tv_chart_watchdog_ALERT.log 2>/dev/null)
        [ -n "$WATCHDOG_ALERTS" ] && ALERTS="$ALERTS WATCHDOG_ALERT"
    fi

    # 6. Restart count (tv_chart_runner attempt — auto-restart történt?)
    RESTARTS=$(grep -c 'attempt' /tmp/tv_chart_standalone_${INSTRUMENT}.log 2>/dev/null)

    # Log line (minden ciklusban)
    STATUS_LINE="[$TS] B=${BRIDGE_PID:-DOWN} TV=${TV_PID:-DOWN} HMM=${HMM_PID:-DOWN} MT5=${MT5_PID:-DOWN} RNR=${RUNNER_PID:-DOWN} | ports:5556=$P5556 5557=$P5557 5558=$P5558 | bridge_age=${BRIDGE_AGE}s tv_age=${TV_AGE}s restarts=$RESTARTS"
    echo "$STATUS_LINE" >> "$LOG"

    # Alert (csak ha van rendellenesség)
    if [ -n "$ALERTS" ]; then
        ALERT_LINE="[$TS] ⚠️ ALERT:$ALERTS"
        echo "$ALERT_LINE" >> "$ALERT_LOG"
        echo "$ALERT_LINE" >> "$LOG"
        echo "$ALERT_LINE"  # stdout-ba is (ha nohup-pal fut, a stdout log-ba kerül)
    fi

    sleep 60
done
