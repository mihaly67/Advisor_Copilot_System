#!/bin/bash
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
LOG="/data/LGBM_copilot/logs/academy_radar_panel.log"
mkdir -p /data/LGBM_copilot/logs

RESTART=0
for arg in "$@"; do
    if [ "$arg" = "--restart" ] || [ "$arg" = "-r" ]; then
        RESTART=1
    fi
done

if [ "$RESTART" -eq 1 ]; then
    OLD_PID=$(ps -eo pid,cmd | awk '/[w]ingman_academy\/academy_radar_panel\.py/ {print $1}')
    if [ -n "$OLD_PID" ]; then kill $OLD_PID 2>/dev/null || true; sleep 0.8; fi
elif pgrep -f "wingman_academy/academy_radar_panel\.py" > /dev/null; then
    echo "ℹ️ V2 Academy/LGBM-PRO Radar már fut (PID: $(pgrep -f 'wingman_academy/academy_radar_panel\.py' | tr '\n' ' '))"
    exit 0
fi

setsid -f "$VENV/bin/python3" -u "$APP" --symbol BTCUSD --device cpu >> "$LOG" 2>&1 < /dev/null
sleep 1
PID=$(pgrep -f "wingman_academy/academy_radar_panel\.py" | head -1)
echo "📡 V2 Academy/LGBM-PRO Radar elindítva (PID $PID) -> $LOG"
