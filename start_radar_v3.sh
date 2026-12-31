#!/bin/bash
export DISPLAY="${DISPLAY:-:0}"
export XAUTHORITY="${XAUTHORITY:-/home/Jules/.Xauthority}"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="/data/LGBM_copilot/src"
export TRA_TCN_DISABLED=0

VENV="/home/Jules/jules_venv"
APP="/data/LGBM_copilot/src/wingman_academy/radar_v3_panel.py"
LOG="/data/LGBM_copilot/logs/radar_v3_panel.log"
SYM="${1:-BTCUSD}"
if [ "$SYM" = "--restart" ] || [ "$SYM" = "-r" ]; then
    SYM="BTCUSD"
fi
mkdir -p /data/LGBM_copilot/logs

RESTART=0
for arg in "$@"; do
    if [ "$arg" = "--restart" ] || [ "$arg" = "-r" ]; then
        RESTART=1
    fi
done

if [ "$RESTART" -eq 1 ]; then
    OLD_PID=$(ps -eo pid,cmd | awk '/[w]ingman_academy\/radar_v3_panel\.py/ {print $1}')
    if [ -n "$OLD_PID" ]; then kill $OLD_PID 2>/dev/null || true; sleep 0.8; fi
elif pgrep -f "wingman_academy/radar_v3_panel\.py" > /dev/null; then
    echo "ℹ️ V3 Hibrid Radar már fut (PID: $(pgrep -f 'wingman_academy/radar_v3_panel\.py' | tr '\n' ' '))"
    exit 0
fi

setsid -f "$VENV/bin/python3" -u "$APP" --symbol "$SYM" >> "$LOG" 2>&1 < /dev/null
sleep 1
PID=$(pgrep -f "wingman_academy/radar_v3_panel\.py" | head -1)
echo "📡 V3 Hibrid Radar ($SYM) elindítva (PID $PID) -> $LOG"
