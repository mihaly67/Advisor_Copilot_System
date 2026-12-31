#!/bin/bash
export DISPLAY="${DISPLAY:-:0}"
export XAUTHORITY="${XAUTHORITY:-/home/Jules/.Xauthority}"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=0

APP="/data/LGBM_copilot/src/advisor_window.py"
LOG="/data/LGBM_copilot/logs/advisor_v1_panel.log"
mkdir -p /data/LGBM_copilot/logs

RESTART=0
for arg in "$@"; do
    if [ "$arg" = "--restart" ] || [ "$arg" = "-r" ]; then
        RESTART=1
    fi
done

if [ "$RESTART" -eq 1 ]; then
    OLD_PID=$(ps -eo pid,cmd | awk '/[p]ython3.*advisor_window\.py/ {print $1}')
    if [ -n "$OLD_PID" ]; then kill $OLD_PID 2>/dev/null || true; sleep 0.8; fi
elif pgrep -f "advisor_window\.py" > /dev/null; then
    echo "ℹ️ V1 Advisor Radar már fut (PID: $(pgrep -f 'advisor_window\.py' | tr '\n' ' '))"
    exit 0
fi

setsid -f python3 -u "$APP" --symbol BTCUSD >> "$LOG" 2>&1 < /dev/null
sleep 1
PID=$(pgrep -f "advisor_window\.py" | head -1)
echo "📡 V1 Advisor Radar elindítva (PID $PID) -> $LOG"
