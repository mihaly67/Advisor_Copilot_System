#!/bin/bash
# ============================================================
# TV Chart Runner — restart loop wrapper
# A tv_chart_standalone.py belső watchdogja sys.exit(42)-t hív
# ha a QWebEngineView/Zygote crashelik. Ez a wrapper újraindítja.
# Throttle: max 5 restart / 10 perc (hogy ne loopoljon végtelenül).
# ============================================================

export TV_CHART="/data/LGBM_copilot/src/tv_chart_standalone.py"
export HUD_NO_GPU="${HUD_NO_GPU:-1}"
export INSTRUMENT="${INSTRUMENT:-BTCUSD}"
export DISPLAY="${DISPLAY:-:0}"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-}"

RESTART_FILE="/tmp/tv_chart_restarts_${INSTRUMENT}.txt"
MAX_RESTARTS=5
WINDOW_SECS=600  # 10 perc

# Restart számláló inicializálása/tisztítása
now=$(date +%s)
if [ -f "$RESTART_FILE" ]; then
    # Törlünk 10 percnél régebbi bejegyzéseket
    cutoff=$((now - WINDOW_SECS))
    awk -v cut="$cutoff" '$1 > cut' "$RESTART_FILE" > "${RESTART_FILE}.tmp" 2>/dev/null
    mv "${RESTART_FILE}.tmp" "$RESTART_FILE" 2>/dev/null || echo "" > "$RESTART_FILE"
else
    echo "" > "$RESTART_FILE"
fi

restart_count=0
while true; do
    # Számoljuk a restart-okat az ablakon belül (nem üres sorok)
    if [ -f "$RESTART_FILE" ]; then
        restart_count=$(grep -c '.' "$RESTART_FILE" 2>/dev/null)
        restart_count=${restart_count:-0}
    else
        restart_count=0
    fi

    if [ "$restart_count" -ge "$MAX_RESTARTS" ]; then
        echo "[$(date '+%H:%M:%S')] ❌ TÚL SOK RESTART ($restart_count / $MAX_RESTARTS in $WINDOW_SECS s) — leállás."
        echo "A Zygote crash nem szűnt meg a flag fix után sem. Kézi beavatkozás kell."
        exit 1
    fi

    echo "[$(date '+%H:%M:%S')] 📈 TV Chart indítása (attempt $((restart_count + 1))/$MAX_RESTARTS, HUD_NO_GPU=$HUD_NO_GPU)..."
    python3 "$TV_CHART"
    rc=$?

    if [ "$rc" -eq 42 ]; then
        # Zygote crash → restart
        echo "$now" >> "$RESTART_FILE"
        now=$(date +%s)
        echo "[$(date '+%H:%M:%S')] ⚠️ Zygote crash (exit 42) — auto-restart 5s múlva..."
        # KRITIKUS: megöljük a maradék Chromium/QtWebEngine folyamatokat!
        # A Python sys.exit(42) után a QtWebEngineProcess gyerekfolyamatok
        # gyakran életben maradnak (zombie/örökölt shared memory + FD-k).
        # Ezek felhalmozódnak → 2. crash után RAPID degradáció (26mp → 26mp).
        # A pkill -9 + 5s várakozás biztosítja a tiszta Chromium környezetet.
        pkill -9 -f QtWebEngineProcess 2>/dev/null
        sleep 5
        continue
    elif [ "$rc" -eq 0 ]; then
        echo "[$(date '+%H:%M:%S')] ✅ TV Chart normál kilépés (exit 0)"
        break
    else
        echo "[$(date '+%H:%M:%S')] ❌ TV Chart hiba (exit $rc) — nem restartolunk"
        break
    fi
done