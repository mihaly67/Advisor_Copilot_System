#!/bin/bash
# =============================================================================
# Scalper Advisor (Dual-Column MTF TRA-TCN + HMM Fusion) Indító
# =============================================================================

export DISPLAY="${DISPLAY:-:0}"
export XAUTHORITY="${XAUTHORITY:-/home/Jules/.Xauthority}"
export CUDA_VISIBLE_DEVICES=0

VENV="/home/Jules/jules_venv"
export PATH="$VENV/bin:$PATH"
APP_DIR="/data/LGBM_copilot/src"

source "$VENV/bin/activate"
cd "$APP_DIR"

# 1. Argumentumok vizsgálata
GIVEN_SYMBOL=""
RESTART_FLAG=0

args=("$@")
for ((i=0; i<${#args[@]}; i++)); do
    if [ "${args[i]}" == "--symbol" ] || [ "${args[i]}" == "-s" ]; then
        GIVEN_SYMBOL="${args[i+1]}"
    elif [ "${args[i]}" == "--restart" ] || [ "${args[i]}" == "-r" ]; then
        RESTART_FLAG=1
    fi
done

if [ -n "$GIVEN_SYMBOL" ]; then
    SYMBOL="$GIVEN_SYMBOL"
elif [ -z "$SYMBOL" ]; then
    CHOSEN_SYMBOL=$(python3 "$APP_DIR/symbol_selector_dialog.py" 2>/dev/null)
    EXIT_CODE=$?
    if [ $EXIT_CODE -ne 0 ] || [ -z "$CHOSEN_SYMBOL" ]; then
        exit 0
    fi
    SYMBOL="$CHOSEN_SYMBOL"
fi

SYMBOL="${SYMBOL:-XAUUSD}"
export SYMBOL
export INSTRUMENT="$SYMBOL"

# 2. Kötelező háttér-szolgáltatások (Bridge, Trading Panel, HMM Panel) ellenőrzése
check_and_start_services() {
    local sym="$1"
    
    # 2a. Online Bridge ellenőrzése / indítása
    local bridge_pid=$(pgrep -f "scalper_v6_online_bridge.py" | head -1)
    local need_bridge_start=0
    if [ -n "$bridge_pid" ]; then
        local running_sym=$(cat /proc/$bridge_pid/environ 2>/dev/null | tr '\0' '\n' | grep '^INSTRUMENT=' | cut -d= -f2)
        if [ "$running_sym" != "$sym" ]; then
            echo "🔄 Bridge instrumentum váltás ($running_sym -> $sym)..."
            kill -9 "$bridge_pid" 2>/dev/null
            sleep 1
            need_bridge_start=1
        fi
    else
        need_bridge_start=1
    fi

    if [ $need_bridge_start -eq 1 ]; then
        echo "🚀 Bridge indítása ($sym)..."
        INSTRUMENT="$sym" nohup python3 "$APP_DIR/scalper_v6_online_bridge.py" > "/tmp/scalper_v6_bridge_${sym}.log" 2>&1 &
        sleep 3
    fi

    # 2b. Trading Panel ellenőrzése / indítása
    if ! pgrep -f "trading_panel/main.py" > /dev/null; then
        echo "🚀 Trading Panel indítása..."
        nohup python3 "$APP_DIR/trading_panel/main.py" --live > "/tmp/trading_panel_${sym}.log" 2>&1 &
        sleep 1
    fi

    # 2c. HMM Viz Panel ellenőrzése / indítása
    if ! pgrep -f "hmm_viz_panel.py" > /dev/null; then
        echo "🚀 HMM Viz Panel indítása..."
        nohup python3 "$APP_DIR/hmm_viz_panel.py" > "/tmp/hmm_viz_panel_${sym}.log" 2>&1 &
        sleep 1
    fi
}

check_and_start_services "$SYMBOL"

# 3. Ha már fut és létezik az adott szimbólum ablaka, hozzuk előtérbe (kivéve ha explicit restartot kérünk)
if [ $RESTART_FLAG -eq 1 ]; then
    pkill -9 -f "advisor_window.py.*${SYMBOL}" 2>/dev/null
    sleep 0.5
else
    if wmctrl -l | grep -q "Scalper Advisor.*${SYMBOL}"; then
        wmctrl -a "Scalper Advisor.*${SYMBOL}"
        exit 0
    fi
fi

exec python3 "$APP_DIR/advisor_window.py" --symbol "$SYMBOL"
