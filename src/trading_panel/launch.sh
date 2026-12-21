#!/bin/bash
# Launch script — Merkava Trading Panel
# Használat:
#   ./launch.sh           # DUMMY mode (szimulált adatok)
#   ./launch.sh --live    # LIVE mode (ZMQ 5557 → bridge → EA/MT5 élő adatok)

cd "$(dirname "$0")"

# Kill existing instances
pkill -f "trading_panel/main.py" 2>/dev/null
sleep 1

# Environment
export PYQTGRAPH_QT_LIB=PyQt6
export QT_OPENGL=desktop
export QT_QPA_PLATFORM=xcb

# Launch
python3 main.py "$@"
