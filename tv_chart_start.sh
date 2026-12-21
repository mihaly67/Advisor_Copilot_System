#!/bin/bash
# ============================================================
# TV Chart indító — bridge + chart runner együtt
# Indítható az asztali parancsikonnal (TV_Chart.desktop).
#
# Indítja:
#   1. scalper_v6_online_bridge.py (ha nem fut) — MT5 EA → ZMQ PUB 5557
#   2. tv_chart_runner.sh — auto-restart wrapper (max 5 restart / 10p)
# ============================================================
set -u

# === Venv aktiválása — KRITIKUS! ===
# Asztali parancsikonból indítva NEM aktív a venv → a rendszer python3-át
# találná meg, ahol nincsenek telepítve a csomagok (PyQt5, zmq, lightweight_charts).
# Explicit aktiválás biztosítja, hogy a /home/Jules/jules_venv/bin/python3 fusson.
source /home/Jules/jules_venv/bin/activate

export INSTRUMENT="${INSTRUMENT:-XAUUSD}"
export HUD_NO_GPU="${HUD_NO_GPU:-1}"
export DISPLAY="${DISPLAY:-:0}"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-}"

BRIDGE="/data/LGBM_copilot/src/scalper_v6_online_bridge.py"
RUNNER="/data/LGBM_copilot/tv_chart_runner.sh"
BRIDGE_LOG="/data/tmp/tv_bridge.log"

echo "[$(date '+%H:%M:%S')] === TV Chart indító (INSTRUMENT=$INSTRUMENT, HUD_NO_GPU=$HUD_NO_GPU) ==="

# 1) Bridge indítása ha nem fut
BRIDGE_PID=$(pgrep -f 'scalper_v6_online_bridge.py' 2>/dev/null | head -1)
if [ -z "$BRIDGE_PID" ]; then
    echo "[$(date '+%H:%M:%S')] 🌉 Bridge indítása (scalper_v6_online_bridge.py)..."
    nohup python3 "$BRIDGE" > "$BRIDGE_LOG" 2>&1 &
    sleep 3
    BRIDGE_PID=$(pgrep -f 'scalper_v6_online_bridge.py' 2>/dev/null | head -1)
    if [ -n "$BRIDGE_PID" ]; then
        echo "[$(date '+%H:%M:%S')] ✅ Bridge elindítva (pid: $BRIDGE_PID, log: $BRIDGE_LOG)"
    else
        echo "[$(date '+%H:%M:%S')] ❌ Bridge nem indult el — lásd $BRIDGE_LOG"
    fi
else
    echo "[$(date '+%H:%M:%S')] ✅ Bridge már fut (pid: $BRIDGE_PID)"
fi

# 2) Runner indítása (auto-restart wrapper) — ez blokkol
echo "[$(date '+%H:%M:%S')] 📈 TV Chart runner indítása..."
exec "$RUNNER"
