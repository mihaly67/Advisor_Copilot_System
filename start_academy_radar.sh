#!/bin/bash
# =============================================================================
# Wingman Academy Radar Panel Indító (Read-Only, BTCUSD)
# Megtartja a régi advisor_window.py-t érintetlenül, külön új ablakként indul.
# =============================================================================

export DISPLAY="${DISPLAY:-:0}"
export XAUTHORITY="${XAUTHORITY:-/home/Jules/.Xauthority}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
export TRA_TCN_DISABLED=1
export PYTHONPATH="/data/LGBM_copilot/src"

VENV="/home/Jules/jules_venv"
APP="/data/LGBM_copilot/src/wingman_academy/academy_radar_panel.py"
LOG="/tmp/academy_radar_BTCUSD.log"

RESTART=0
for arg in "$@"; do
    if [ "$arg" = "--restart" ] || [ "$arg" = "-r" ]; then
        RESTART=1
    fi
done

if [ "$RESTART" -eq 1 ]; then
    pkill -f "wingman_academy/academy_radar_panel.py" 2>/dev/null || true
    sleep 0.5
elif pgrep -f "wingman_academy/academy_radar_panel.py" > /dev/null; then
    echo "ℹ️ Academy Radar már fut (PID: $(pgrep -f 'wingman_academy/academy_radar_panel.py' | tr '\n' ' '))"
    exit 0
fi

setsid -f "$VENV/bin/python3" -u "$APP" --symbol BTCUSD --device cpu >> "$LOG" 2>&1 < /dev/null
sleep 1
PID=$(pgrep -f "wingman_academy/academy_radar_panel.py" | head -1)
echo "📡 Academy Radar elindítva (PID $PID) -> $LOG"
