#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════
# HMM Panel Auto-Restart Watchdog — 30s-onként ellenőriz, auto-restart
# ═══════════════════════════════════════════════════════════════════════
# A HMM vizualizációs panel (PyQt5) néha csendes segfault-okkal leáll.
# Ez a watchdog automatikusan újraindítja, max 5x/óra limit mellett
# (végtelen restart loop ellen).
#
# A HMM panel NEM része a kereskedési láncnak (Bridge→EA→TV Chart),
# csak vizualizáció — ha leáll, a kereskedés zavartalanul folytatódik.
#
# Használat:
#   ./monitor_start.sh          # elindítja a HMM watchdog-ot is
#   ./monitor_stop.sh           # leállítja
#   cat /tmp/hmm_watchdog.log   # restart történet
#
# Tesztelve: 2026-11-06, 2× crash auto-restartolva sikeresen
# ═══════════════════════════════════════════════════════════════════════

export DISPLAY=:0
export INSTRUMENT="${INSTRUMENT:-XAUUSD}"
source /home/Jules/jules_venv/bin/activate

LOG="/tmp/hmm_watchdog_${INSTRUMENT}.log"
RESTART_COUNT_FILE="/tmp/hmm_restart_count_${INSTRUMENT}"
MAX_RESTARTS_PER_HOUR=5
HMM_SCRIPT="/data/LGBM_copilot/src/hmm_viz_panel.py"
HMM_LOG="/tmp/hmm_viz_panel_${INSTRUMENT}.log"
HMM_PID_FILE="/tmp/hmm_viz_panel_${INSTRUMENT}.pid"

touch "$LOG" "$RESTART_COUNT_FILE"

while true; do
    TS=$(date '+%H:%M:%S')
    HMM_PID=$(pgrep -f 'hmm_viz_panel.py' | head -1)

    if [ -z "$HMM_PID" ]; then
        # Restart count ellenőrzés (utolsó 1 óra)
        NOW_TS=$(date +%s)
        HOUR_AGO=$((NOW_TS - 3600))
        RECENT_COUNT=0
        if [ -f "$RESTART_COUNT_FILE" ]; then
            RECENT_COUNT=$(awk -v cutoff=$HOUR_AGO '$1 > cutoff' "$RESTART_COUNT_FILE" | wc -l)
        fi

        if [ $RECENT_COUNT -lt $MAX_RESTARTS_PER_HOUR ]; then
            echo "[$NOW_TS]" >> "$RESTART_COUNT_FILE"
            echo "[$TS] 🔄 HMM leállt — auto-restart (restart #$((RECENT_COUNT+1))/$MAX_RESTARTS_PER_HOUR ezen órában)..." >> "$LOG"
            nohup python3 "$HMM_SCRIPT" > "$HMM_LOG" 2>&1 &
            NEW_PID=$!
            echo "$NEW_PID" > "$HMM_PID_FILE"
            sleep 5
            if kill -0 $NEW_PID 2>/dev/null; then
                echo "[$TS] ✅ HMM újraindítva (PID $NEW_PID)" >> "$LOG"
            else
                echo "[$TS] ❌ HMM restart sikertelen — log:" >> "$LOG"
                tail -5 "$HMM_LOG" >> "$LOG" 2>/dev/null
            fi
        else
            echo "[$TS] ⚠️ HMM leállt, de elérte a max restart limitet ($MAX_RESTARTS_PER_HOUR/óra) — várakozás" >> "$LOG"
        fi
    fi

    sleep 30
done
