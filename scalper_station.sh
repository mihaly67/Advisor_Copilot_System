#!/bin/bash
# =============================================================================
# Jules Scalper Station Pro — Univerzális Indító Script
# =============================================================================

export DISPLAY="${DISPLAY:-:0}"
export PATH="/home/Jules/jules_venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-}"
# Ha nincs explicit megadva, hagyjuk üresen, hogy a launcher és a rendszer automatikusan észlelje a futó MT5 instrumentumot
if [ -n "$BROKER" ]; then
    export BROKER
fi
if [ -n "$INSTRUMENT" ]; then
    export INSTRUMENT
    export SYMBOL="${SYMBOL:-$INSTRUMENT}"
fi

VENV="/home/Jules/jules_venv"
APP="/data/LGBM_copilot/src/scalper_station_launcher.py"

cd /data/LGBM_copilot || exit 1

source "$VENV/bin/activate"
exec "$VENV/bin/python" "$APP" "$@"
