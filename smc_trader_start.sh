#!/bin/bash
# smc_trader_start.sh
# Indító script a háttérben futó SMC Live Traderhez (RL+SL Copilot végrehajtó motor)

export TMPDIR=/data/tmp
export TEMP=/data/tmp
export TMP=/data/tmp
mkdir -p /data/tmp

VENV="/home/Jules/jules_venv"
if [ -f "$VENV/bin/activate" ]; then
    source "$VENV/bin/activate"
fi
export PYTHONPATH="/data/LGBM_copilot/src:${PYTHONPATH:-}"

pgrep -f "smc_live_trader.py" | xargs -r kill -9 2>/dev/null || true
sleep 1

SYM="${INSTRUMENT:-}"
if [ -z "$SYM" ]; then
    HINIT="/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/history_init.csv"
    if [ -f "$HINIT" ]; then
        last_c=$(tail -n 1 "$HINIT" | cut -d, -f5)
        if awk "BEGIN {exit !($last_c > 15000)}"; then SYM="BTCUSD"
        elif awk "BEGIN {exit !($last_c >= 4500 && $last_c <= 12000)}"; then SYM="US500"
        elif awk "BEGIN {exit !($last_c < 20)}"; then SYM="EURUSD"
        else SYM="XAUUSD"
        fi
    else
        SYM="XAUUSD"
    fi
fi
CS_FLAG=""
if [ "${CLEAN_SLATE:-0}" = "1" ] || [ "${1:-}" = "--clean-slate" ]; then
    CS_FLAG="--clean-slate"
fi
echo "SMC Live Trader (Twin PPO) indítása (INSTRUMENT=$SYM, strategy=as_bait, mode=sl $CS_FLAG)..."
PY_BIN="$VENV/bin/python"
if [ ! -x "$PY_BIN" ]; then
    PY_BIN="python3"
fi
setsid nohup "$PY_BIN" -u /data/LGBM_copilot/src/smc_live_trader.py --symbol "$SYM" --strategy as_bait --mode sl $CS_FLAG >> /data/tmp/smc_live_trader.log 2>&1 &
NEW_PID=$!
echo $NEW_PID > "/tmp/smc_live_trader_${SYM}.pid"
echo $NEW_PID > /tmp/smc_live_trader_XAUUSD.pid
echo $NEW_PID > /tmp/smc_live_trader_XAUUSD-Z.pid
echo "SMC Live Trader elindítva a háttérben. PID: $NEW_PID"
echo "Naplófájl: /data/tmp/smc_live_trader.log"
