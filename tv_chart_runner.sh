#!/bin/bash
# ============================================================
# TV Chart Runner — restart loop wrapper
# A tv_chart_standalone.py belső watchdogja sys.exit(42)-t hív
# ha a QWebEngineView/Zygote crashelik. Ez a wrapper újraindítja.
# Throttle: max 5 restart / 10 perc (hogy ne loopoljon végtelenül).
# ============================================================

export TV_CHART="/data/LGBM_copilot/src/tv_chart_standalone.py"
export HUD_NO_GPU="${HUD_NO_GPU:-1}"
export INSTRUMENT="${INSTRUMENT:-XAUUSD}"
export DISPLAY="${DISPLAY:-:0}"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-}"
export TV_CHART_THROTTLE="${TV_CHART_THROTTLE:-0.25}"

# === Venv aktiválása — KRITIKUS! ===
# Asztali parancsikonból indítva NEM aktív a venv → a rendszer python3-át
# találná meg, ahol nincsenek telepítve a csomagok (PyQt5, zmq, lightweight_charts).
# Explicit aktiválás biztosítja, hogy a /home/Jules/jules_venv/bin/python3 fusson.
source /home/Jules/jules_venv/bin/activate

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

    if [ "$rc" -eq 0 ]; then
        echo "[$(date '+%H:%M:%S')] ✅ TV Chart normál kilépés (exit 0)"
        break
    else
        # Crash vagy hiba (exit 42, 134, stb.) → tiszta auto-restart
        echo "$now" >> "$RESTART_FILE"
        now=$(date +%s)
        msg="[$(date '+%Y-%m-%d %H:%M:%S')] [CRITICAL] [TV_CHART] tv_chart_standalone.py leállt/összeomlott (kilépési kód: $rc) — kísérlet: $((restart_count + 1))/$MAX_RESTARTS"
        echo "$msg" >> /data/LGBM_copilot/logs/chart_errors.log 2>/dev/null || true
        echo "$msg" >> /data/LGBM_copilot/logs/watchdog_errors.log 2>/dev/null || true
        echo "[$(date '+%H:%M:%S')] ⚠️ TV Chart hiba/crash (exit $rc) — auto-restart 4s múlva..."
        # === Zombie QtWebEngineProcess tisztítás ===
        pkill -9 -f 'QtWebEngineProcess.*tv_chart' 2>/dev/null || true
        sleep 4
        continue
    fi
done
