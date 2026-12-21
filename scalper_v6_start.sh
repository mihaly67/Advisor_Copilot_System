#!/bin/bash
# ============================================================
# Scalper V6 — Bridge + HUD indító/leállító script
# Használat:
#   ./scalper_v6_start.sh          # indítás (bridge háttérben + HUD előtér)
#   ./scalper_v6_start.sh stop     # leállítás (bridge + HUD)
#   ./scalper_v6_start.sh status   # státusz
#   ./scalper_v6_start.sh restart  # újraindítás
# ============================================================

set -e

# ─── KONFIG ───
VENV="/home/Jules/jules_venv"
export PATH="$VENV/bin:$PATH"
BRIDGE="/data/LGBM_copilot/src/scalper_v6_online_bridge.py"
HUD="/data/LGBM_copilot/src/dual_hud_v6.py"
TV_CHART="/data/LGBM_copilot/src/tv_chart_standalone.py"
LGB_PANEL="/data/LGBM_copilot/src/lgb_viz_panel.py"
HMM_PANEL="/data/LGBM_copilot/src/hmm_viz_panel.py"
GRU_DETECTOR="/data/GRU_Copilot/src/gru_online_detector.py"
GRU_PANEL="/data/GRU_Copilot/src/gru_dual_hud.py"
# INSTRUMENT: BTCUSD (alapértelmezett) vagy XAUUSD — a bridge/HUD instrument választó.
# A INSTRUMENT env változó határozza meg, melyik instrument modelljeit tölti be a
# bridge (BTCUSD_v6_*_shap.txt vagy XAUUSD_v6_*_shap.txt) és melyik chart symbol-t
# olvassa a HUD (copy_rates_from). Soha nem keverednek a két instrument modellek.
# Használat: INSTRUMENT=XAUUSD ./scalper_v6_start.sh start
: "${INSTRUMENT:=BTCUSD}"
export INSTRUMENT  # a nohup python3 alá is átöröklődik
# Instrument-specifikus log/PID fájlok (így a BTCUSD és XAUUSD bridge/HUD nem
# írják felül egymás logját/PID-jét — ha véletlenül mindkettő futna).
BRIDGE_LOG="/tmp/scalper_v6_bridge_${INSTRUMENT}.log"
HUD_LOG="/tmp/scalper_v6_hud_${INSTRUMENT}.log"
BRIDGE_PID_FILE="/tmp/scalper_v6_bridge_${INSTRUMENT}.pid"
HUD_PID_FILE="/tmp/scalper_v6_hud_${INSTRUMENT}.pid"
TVCHART_PID_FILE="/tmp/scalper_v6_tvchart_${INSTRUMENT}.pid"
LGB_PID_FILE="/tmp/scalper_v6_lgb_${INSTRUMENT}.pid"
HMM_PID_FILE="/tmp/scalper_v6_hmm_${INSTRUMENT}.pid"
TVCHART_LOG="/tmp/scalper_v6_tvchart_${INSTRUMENT}.log"
LGB_LOG="/tmp/scalper_v6_lgb_${INSTRUMENT}.log"
HMM_LOG="/tmp/scalper_v6_hmm_${INSTRUMENT}.log"
GRU_DET_PID_FILE="/tmp/scalper_v6_gru_det_${INSTRUMENT}.pid"
GRU_PANEL_PID_FILE="/tmp/scalper_v6_gru_panel_${INSTRUMENT}.pid"
GRU_DET_LOG="/tmp/scalper_v6_gru_det_${INSTRUMENT}.log"
GRU_PANEL_LOG="/tmp/scalper_v6_gru_panel_${INSTRUMENT}.log"
# ─── TV CHART (WEB MODE — böngésző, QWebEngineView nélkül) ──────────────
# A QWebEngineView (Chromium zygote) ~10 perc után crash-el (GPU-val ÉS
# software render-rel is). Megoldás: TradingView Charting Library valódi
# böngészőben, Python HTTP szerver (8000) + WebSocket híd (8765).
# A régi tv_chart_standalone.py (QWebEngineView) megmarad fallback-ként.
TV_WS_SERVER="/data/vizualizácio/tv_websocket_server.py"
TV_HTTP_SERVER="/data/vizualizácio/tv_python_server.py"
TV_WS_PID_FILE="/tmp/scalper_v6_tvws_${INSTRUMENT}.pid"
TV_HTTP_PID_FILE="/tmp/scalper_v6_tvhttp_${INSTRUMENT}.pid"
TV_WS_LOG="/tmp/scalper_v6_tvws_${INSTRUMENT}.log"
TV_HTTP_LOG="/tmp/scalper_v6_tvhttp_${INSTRUMENT}.log"
TV_CHART_URL="http://127.0.0.1:8000/?symbol=${INSTRUMENT}"
TV_BROWSER="${TV_BROWSER:-chromium}"   # chromium | firefox | google-chrome
# TCP szerver port (Merkava EA InpDomBridgePort=5556, kliensként csatlakozik)
# ZMQ PUB port 5557 (HUD SUB ide csatlakozik)

# QT_QPA_PLATFORM: üres = látható HUD ablak; 'offscreen' = láthatatlan (debug)
#   Alapértelmezett: látható ablak. Debug-hoz: QT_QPA_PLATFORM=offscreen ./scalper_v6_start.sh start
# ─── CHART MÓD (2026-10-28): WEB BÖNGÉSZŐ ALAPÉRTELMEZETT ──────────────────
# A TV chart (tv_chart_standalone.py) QtWebEngine/Chromium compositor-ja NEM
# stabil a P4000-n: GPU gyorsítással ÉS software render-rel is ~10 perc után
# zygote crash (Failed to send GetTerminationStatus message to zygote).
# MEGOLDÁS (2026-10-28): a chart TradingView Charting Library-ben fut valódi
# böngészőben (Chromium app mode), Python HTTP (8000) + WS (8765) szerverekkel.
# NINCS QWebEngineView — nincs Chromium zygote — nincs crash.
# A régi tv_chart_standalone.py (QWebEngineView) megmarad fallback-ként
# (manuálisan indítható). A HUD_NO_GPU változó csak arra hat.
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-}"
export DISPLAY="${DISPLAY:-:0}"
# Alapértelmezés: SOFTWARE RENDER (GPU KIKAPCSOLVA) — stabilabb, lassabb.
# A tv_chart_standalone.py ezt olvassa be (28. sor: HUD_NO_GPU=1 →
# QTWEBENGINE_DISABLE_GPU=1 + --disable-gpu). Csak HUD_NO_GPU=0 esetén
# kapcsol be hardveres GPU gyorsítást (instabil — csak teszteléshez).
: "${HUD_NO_GPU:=1}"
# PRIME render offload: HUD_USE_P4000=1 esetén a QtWebEngine a P4000-re (GPU 0)
# tereli a GL renderelést, nem a P2000-re (amelyik a primer/megjelenítési GPU,
# de csak ~250 MiB szabad VRAM — kevés a 3 chart-hoz, fagyást okozhat).
# A P4000 8GB VRAM-mal, 0%-on tétlenül áll. Csak akkor kapcsoljuk be, ha a
# P4000-hez van renderelési lehetőség (PRIME offload támogatott).
if [ "${HUD_USE_P4000:-1}" = "1" ]; then
    export __NV_PRIME_RENDER_OFFLOAD=1
    export __GLX_VENDOR_LIBRARY_NAME=nvidia
    echo "[start.sh] PRIME offload: P4000 (GPU 0) renderelés"
fi

# ─── SEGÉD FÜGGVÉNYEK ───
is_bridge_running() {
    # 1. Ellenőrizzük a PID fájlt
    if [ -f "$BRIDGE_PID_FILE" ] && kill -0 "$(cat $BRIDGE_PID_FILE)" 2>/dev/null; then
        return 0
    fi
    # 2. Ha PID fájl nincs, de a folyamat él — azonosítsuk pgrep-tel
    local pid=$(pgrep -f 'scalper_v6_online_bridge.py' | head -1)
    if [ -n "$pid" ]; then
        # Frissítjük a PID fájlt, hogy a későbbi stop működjön
        echo $pid > "$BRIDGE_PID_FILE"
        return 0
    fi
    return 1
}

is_hud_running() {
    if [ -f "$HUD_PID_FILE" ] && kill -0 "$(cat $HUD_PID_FILE)" 2>/dev/null; then
        return 0
    fi
    local pid=$(pgrep -f 'dual_hud_v6.py' | head -1)
    if [ -n "$pid" ]; then
        echo $pid > "$HUD_PID_FILE"
        return 0
    fi
    return 1
}

start_bridge() {
    if is_bridge_running; then
        echo "✅ Bridge már fut (PID $(cat $BRIDGE_PID_FILE))"
        return 0
    fi
    echo "🚀 Bridge indítása... (TCP szerver port 5556, ZMQ PUB 5557)"
    source "$VENV/bin/activate"
    nohup python3 "$BRIDGE" > "$BRIDGE_LOG" 2>&1 &
    local pid=$!
    echo $pid > "$BRIDGE_PID_FILE"
    sleep 2
    if kill -0 $pid 2>/dev/null; then
        echo "   ✅ Bridge fut (PID $pid)"
        echo "   📝 Log: $BRIDGE_LOG"
    else
        echo "   ❌ Bridge indítás sikertelen!"
        tail -5 "$BRIDGE_LOG" 2>/dev/null
        rm -f "$BRIDGE_PID_FILE"
        return 1
    fi
}

start_hud() {
    if is_hud_running; then
        echo "✅ HUD már fut (PID $(cat $HUD_PID_FILE))"
        return 0
    fi
    echo "🖥️  HUD indítása..."
    source "$VENV/bin/activate"
    nohup python3 "$HUD" > "$HUD_LOG" 2>&1 &
    local pid=$!
    echo $pid > "$HUD_PID_FILE"
    sleep 3
    if kill -0 $pid 2>/dev/null; then
        echo "   ✅ HUD fut (PID $pid)"
        echo "   📝 Log: $HUD_LOG"
    else
        echo "   ❌ HUD indítás sikertelen!"
        tail -10 "$HUD_LOG" 2>/dev/null
        rm -f "$HUD_PID_FILE"
        return 1
    fi
}

stop_bridge() {
    if is_bridge_running; then
        local pid=$(cat $BRIDGE_PID_FILE)
        echo "⏹️  Bridge leállítása (PID $pid)..."
        kill $pid 2>/dev/null || true
        sleep 2
        kill -9 $pid 2>/dev/null || true
        rm -f "$BRIDGE_PID_FILE"
        echo "   ✅ Bridge leállt"
    else
        echo "   ℹ️  Bridge nem futott"
        rm -f "$BRIDGE_PID_FILE"
    fi
}

stop_hud() {
    if is_hud_running; then
        local pid=$(cat $HUD_PID_FILE)
        echo "⏹️  HUD leállítása (PID $pid)..."
        kill $pid 2>/dev/null || true
        sleep 2
        kill -9 $pid 2>/dev/null || true
        rm -f "$HUD_PID_FILE"
        echo "   ✅ HUD leállt"
    else
        echo "   ℹ️  HUD nem futott"
        rm -f "$HUD_PID_FILE"
    fi
}

# ─── TV CHART (WEB MODE — böngésző, QWebEngineView nélkül) ───
# A QWebEngineView (Chromium zygote) ~10 perc után crash-el (Failed to send
# GetTerminationStatus message to zygote) — GPU-val ÉS software render-rel is.
# Megoldás: TradingView Charting Library valódi böngészőben (Chromium app mode),
# Python HTTP szerver (port 8000) + WebSocket híd (ZMQ 5557 → WS 8765).
# A régi tv_chart_standalone.py megmarad, manuálisan indítható fallback-ként.
is_tvchart_running() {
    if [ -f "$TV_WS_PID_FILE" ] && kill -0 "$(cat $TV_WS_PID_FILE)" 2>/dev/null; then
        return 0
    fi
    if [ -f "$TV_HTTP_PID_FILE" ] && kill -0 "$(cat $TV_HTTP_PID_FILE)" 2>/dev/null; then
        return 0
    fi
    local pid=$(pgrep -f 'tv_websocket_server.py|tv_python_server.py' | head -1)
    if [ -n "$pid" ]; then
        return 0
    fi
    return 1
}

start_tvchart() {
    if is_tvchart_running; then
        echo "✅ TV Chart (web) már fut"
        return 0
    fi
    echo "📈 TV Chart indítása (WEB MODE — böngésző, QWebEngineView nélkül)..."
    source "$VENV/bin/activate"

    # 1. WebSocket híd (ZMQ 5557 → WS 8765) — élő tick-ek a böngészőnek
    nohup python3 "$TV_WS_SERVER" > "$TV_WS_LOG" 2>&1 &
    local ws_pid=$!
    echo $ws_pid > "$TV_WS_PID_FILE"
    echo "   📡 WebSocket híd (PID $ws_pid) — ZMQ 5557 → WS 8765"

    # 2. HTTP szerver (port 8000 — frontend + /api/history)
    nohup python3 "$TV_HTTP_SERVER" > "$TV_HTTP_LOG" 2>&1 &
    local http_pid=$!
    echo $http_pid > "$TV_HTTP_PID_FILE"
    echo "   🌐 HTTP szerver (PID $http_pid) — http://127.0.0.1:8000/"

    # 3. Várakozás a szerverek indulására
    sleep 2

    if kill -0 $ws_pid 2>/dev/null && kill -0 $http_pid 2>/dev/null; then
        echo "   ✅ Szerverek futnak (WS=$ws_pid, HTTP=$http_pid)"
        # 4. Böngésző megnyitása app mode-ban (nincs címsor, nincs tab)
        case "$TV_BROWSER" in
            firefox)
                nohup firefox --new-instance "$TV_CHART_URL" > /dev/null 2>&1 &
                ;;
            google-chrome)
                nohup google-chrome --app="$TV_CHART_URL" > /dev/null 2>&1 &
                ;;
            chromium|*)
                nohup chromium --app="$TV_CHART_URL" > /dev/null 2>&1 &
                ;;
        esac
        echo "   🖥️  Böngésző: $TV_BROWSER → $TV_CHART_URL"
        echo "   📝 WS log:   $TV_WS_LOG"
        echo "   📝 HTTP log: $TV_HTTP_LOG"
    else
        echo "   ❌ TV Chart szerverek indítása sikertelen!"
        tail -5 "$TV_WS_LOG" 2>/dev/null
        tail -5 "$TV_HTTP_LOG" 2>/dev/null
        rm -f "$TV_WS_PID_FILE" "$TV_HTTP_PID_FILE"
        return 1
    fi
}

stop_tvchart() {
    local stopped=0
    # WebSocket híd
    if [ -f "$TV_WS_PID_FILE" ] && kill -0 "$(cat $TV_WS_PID_FILE)" 2>/dev/null; then
        local ws_pid=$(cat $TV_WS_PID_FILE)
        echo "⏹️  TV WebSocket híd leállítása (PID $ws_pid)..."
        kill $ws_pid 2>/dev/null || true
        sleep 1
        kill -9 $ws_pid 2>/dev/null || true
        rm -f "$TV_WS_PID_FILE"
        stopped=1
    fi
    # HTTP szerver
    if [ -f "$TV_HTTP_PID_FILE" ] && kill -0 "$(cat $TV_HTTP_PID_FILE)" 2>/dev/null; then
        local http_pid=$(cat $TV_HTTP_PID_FILE)
        echo "⏹️  TV HTTP szerver leállítása (PID $http_pid)..."
        kill $http_pid 2>/dev/null || true
        sleep 1
        kill -9 $http_pid 2>/dev/null || true
        rm -f "$TV_HTTP_PID_FILE"
        stopped=1
    fi
    # pgrep fallback (ha PID fájl hiányzik)
    pkill -f 'tv_websocket_server.py' 2>/dev/null || true
    pkill -f 'tv_python_server.py' 2>/dev/null || true
    # Régi QWebEngineView chart is, ha véletlenül fut
    pkill -f 'tv_chart_standalone.py' 2>/dev/null || true
    rm -f "$TV_WS_PID_FILE" "$TV_HTTP_PID_FILE" "$TVCHART_PID_FILE"
    if [ $stopped -eq 1 ]; then
        echo "   ✅ TV Chart (web) leállt"
    else
        echo "   ℹ️  TV Chart (web) nem futott"
    fi
}

# ─── LGB PANEL ───
is_lgb_running() {
    if [ -f "$LGB_PID_FILE" ] && kill -0 "$(cat $LGB_PID_FILE)" 2>/dev/null; then
        return 0
    fi
    local pid=$(pgrep -f 'lgb_viz_panel.py' | head -1)
    if [ -n "$pid" ]; then
        echo $pid > "$LGB_PID_FILE"
        return 0
    fi
    return 1
}

start_lgb() {
    if is_lgb_running; then
        echo "✅ LGB Panel már fut (PID $(cat $LGB_PID_FILE))"
        return 0
    fi
    echo "📊 LGB Panel indítása..."
    source "$VENV/bin/activate"
    nohup python3 "$LGB_PANEL" > "$LGB_LOG" 2>&1 &
    local pid=$!
    echo $pid > "$LGB_PID_FILE"
    sleep 3
    if kill -0 $pid 2>/dev/null; then
        echo "   ✅ LGB Panel fut (PID $pid)"
    else
        echo "   ❌ LGB Panel indítás sikertelen!"
        tail -5 "$LGB_LOG" 2>/dev/null
        rm -f "$LGB_PID_FILE"
        return 1
    fi
}

stop_lgb() {
    if is_lgb_running; then
        local pid=$(cat $LGB_PID_FILE)
        echo "⏹️  LGB Panel leállítása (PID $pid)..."
        kill $pid 2>/dev/null || true
        sleep 2
        kill -9 $pid 2>/dev/null || true
        rm -f "$LGB_PID_FILE"
        echo "   ✅ LGB Panel leállt"
    else
        echo "   ℹ️  LGB Panel nem futott"
        rm -f "$LGB_PID_FILE"
    fi
}

# ─── HMM PANEL ───
is_hmm_running() {
    if [ -f "$HMM_PID_FILE" ] && kill -0 "$(cat $HMM_PID_FILE)" 2>/dev/null; then
        return 0
    fi
    local pid=$(pgrep -f 'hmm_viz_panel.py' | head -1)
    if [ -n "$pid" ]; then
        echo $pid > "$HMM_PID_FILE"
        return 0
    fi
    return 1
}

start_hmm() {
    if is_hmm_running; then
        echo "✅ HMM Panel már fut (PID $(cat $HMM_PID_FILE))"
        return 0
    fi
    echo "🔮 HMM Panel indítása..."
    source "$VENV/bin/activate"
    nohup python3 "$HMM_PANEL" > "$HMM_LOG" 2>&1 &
    local pid=$!
    echo $pid > "$HMM_PID_FILE"
    sleep 3
    if kill -0 $pid 2>/dev/null; then
        echo "   ✅ HMM Panel fut (PID $pid)"
    else
        echo "   ❌ HMM Panel indítás sikertelen!"
        tail -5 "$HMM_LOG" 2>/dev/null
        rm -f "$HMM_PID_FILE"
        return 1
    fi
}

stop_hmm() {
    if is_hmm_running; then
        local pid=$(cat $HMM_PID_FILE)
        echo "⏹️  HMM Panel leállítása (PID $pid)..."
        kill $pid 2>/dev/null || true
        sleep 2
        kill -9 $pid 2>/dev/null || true
        rm -f "$HMM_PID_FILE"
        echo "   ✅ HMM Panel leállt"
    else
        echo "   ℹ️  HMM Panel nem futott"
        rm -f "$HMM_PID_FILE"
    fi
}

# ─── GRU DETECTOR ───
is_gru_det_running() {
    if [ -f "$GRU_DET_PID_FILE" ] && kill -0 "$(cat $GRU_DET_PID_FILE)" 2>/dev/null; then
        return 0
    fi
    local pid=$(pgrep -f 'gru_online_detector.py' | head -1)
    if [ -n "$pid" ]; then
        echo $pid > "$GRU_DET_PID_FILE"
        return 0
    fi
    return 1
}

start_gru_det() {
    if is_gru_det_running; then
        echo "✅ GRU Detector már fut (PID $(cat $GRU_DET_PID_FILE))"
        return 0
    fi
    echo "🧠 GRU Detector indítása... (h2c modell)"
    # h2c model (causal) — a primary GRU modell (nincs look-ahead bias)
    local model_path="/data/GRU_Copilot/models/${INSTRUMENT}_gru_v1_h2c.pt"
    if [ ! -f "$model_path" ]; then
        echo "   ⚠️  GRU h2c model nem található: $model_path"
        # Fallback: h2_usd modell (nagyobb, USD-specifikus)
        model_path="/data/GRU_Copilot/models/${INSTRUMENT}_gru_v1_h2_usd.pt"
        if [ ! -f "$model_path" ]; then
            echo "   ⚠️  GRU h2_usd model nem található: $model_path sem"
            echo "   ℹ️  Detector kimarad (még nincs betanítva)"
            return 0
        fi
        echo "   ℹ️  Visszaesés: $model_path"
    fi
    source "$VENV/bin/activate"
    nohup python3 "$GRU_DETECTOR" --instrument "$INSTRUMENT" --model "$model_path" > "$GRU_DET_LOG" 2>&1 &
    local pid=$!
    echo $pid > "$GRU_DET_PID_FILE"
    sleep 3
    if kill -0 $pid 2>/dev/null; then
        echo "   ✅ GRU Detector fut (PID $pid)"
        echo "   📝 Log: $GRU_DET_LOG"
    else
        echo "   ❌ GRU Detector indítás sikertelen!"
        tail -5 "$GRU_DET_LOG" 2>/dev/null
        rm -f "$GRU_DET_PID_FILE"
        return 1
    fi
}

stop_gru_det() {
    if is_gru_det_running; then
        local pid=$(cat $GRU_DET_PID_FILE)
        echo "⏹️  GRU Detector leállítása (PID $pid)..."
        kill $pid 2>/dev/null || true
        sleep 2
        kill -9 $pid 2>/dev/null || true
        rm -f "$GRU_DET_PID_FILE"
        echo "   ✅ GRU Detector leállt"
    else
        echo "   ℹ️  GRU Detector nem futott"
        rm -f "$GRU_DET_PID_FILE"
    fi
}

# ─── GRU PANEL ───
is_gru_panel_running() {
    if [ -f "$GRU_PANEL_PID_FILE" ] && kill -0 "$(cat $GRU_PANEL_PID_FILE)" 2>/dev/null; then
        return 0
    fi
    local pid=$(pgrep -f 'gru_dual_hud.py' | head -1)
    if [ -n "$pid" ]; then
        echo $pid > "$GRU_PANEL_PID_FILE"
        return 0
    fi
    return 1
}

start_gru_panel() {
    if is_gru_panel_running; then
        echo "✅ GRU Panel már fut (PID $(cat $GRU_PANEL_PID_FILE))"
        return 0
    fi
    echo "📊 GRU Panel indítása..."
    source "$VENV/bin/activate"
    nohup python3 "$GRU_PANEL" --instrument "$INSTRUMENT" > "$GRU_PANEL_LOG" 2>&1 &
    local pid=$!
    echo $pid > "$GRU_PANEL_PID_FILE"
    sleep 3
    if kill -0 $pid 2>/dev/null; then
        echo "   ✅ GRU Panel fut (PID $pid)"
        echo "   📝 Log: $GRU_PANEL_LOG"
    else
        echo "   ❌ GRU Panel indítás sikertelen!"
        tail -5 "$GRU_PANEL_LOG" 2>/dev/null
        rm -f "$GRU_PANEL_PID_FILE"
        return 1
    fi
}

stop_gru_panel() {
    if is_gru_panel_running; then
        local pid=$(cat $GRU_PANEL_PID_FILE)
        echo "⏹️  GRU Panel leállítása (PID $pid)..."
        kill $pid 2>/dev/null || true
        sleep 2
        kill -9 $pid 2>/dev/null || true
        rm -f "$GRU_PANEL_PID_FILE"
        echo "   ✅ GRU Panel leállt"
    else
        echo "   ℹ️  GRU Panel nem futott"
        rm -f "$GRU_PANEL_PID_FILE"
    fi
}

show_status() {
    echo "═══════════════════════════════════════════════════"
    echo "  Scalper V6 Bridge + HUD Státusz"
    echo "═══════════════════════════════════════════════════"
    if is_bridge_running; then
        echo "  🟢 Bridge: FUT (PID $(cat $BRIDGE_PID_FILE))"
        echo "     Log: $BRIDGE_LOG"
        echo "     Utolsó 3 sor:"
        tail -3 "$BRIDGE_LOG" 2>/dev/null | sed 's/^/       /'
    else
        echo "  🔴 Bridge: nem fut"
    fi
    echo "  ─────────────────────────────────────────────────"
    if is_hud_running; then
        echo "  🟢 HUD:       FUT (PID $(cat $HUD_PID_FILE))"
        echo "     Log: $HUD_LOG"
    else
        echo "  🔴 HUD:       nem fut"
    fi
    echo "  ─────────────────────────────────────────────────"
    if is_tvchart_running; then
        echo "  🟢 TV Chart:  FUT (WEB — WS:$(cat $TV_WS_PID_FILE 2>/dev/null || echo '?') HTTP:$(cat $TV_HTTP_PID_FILE 2>/dev/null || echo '?'))"
        echo "     URL: $TV_CHART_URL"
    else
        echo "  🔴 TV Chart:  nem fut (web mód)"
    fi
    if is_lgb_running; then
        echo "  🟢 LGB Panel: FUT (PID $(cat $LGB_PID_FILE))"
    else
        echo "  🔴 LGB Panel: nem fut"
    fi
    if is_hmm_running; then
        echo "  🟢 HMM Panel: FUT (PID $(cat $HMM_PID_FILE))"
    else
        echo "  🔴 HMM Panel: nem fut"
    fi
    # GRU DISABLED a start-ból (user kérés). Csak akkor jelenik meg "FUT",
    # ha valaki manuálisan indította a GRU detektort/panelt.
    if is_gru_det_running; then
        echo "  🟡 GRU Det:   FUT (PID $(cat $GRU_DET_PID_FILE)) — MANUÁLIS (auto-start DISABLED)"
    else
        echo "  ⚪ GRU Det:   leállítva (auto-start DISABLED — GPU verseny miatt)"
    fi
    if is_gru_panel_running; then
        echo "  🟡 GRU Panel: FUT (PID $(cat $GRU_PANEL_PID_FILE)) — MANUÁLIS (auto-start DISABLED)"
    else
        echo "  ⚪ GRU Panel: leállítva (auto-start DISABLED — 'két tv' probléma miatt)"
    fi
    echo "═══════════════════════════════════════════════════"
}

# ─── FŐ LOGIKA ───
case "${1:-start}" in
    start)
        echo "╔═══════════════════════════════════════════════════╗"
        echo "║   Scalper V6 — INDÍTÁS ($INSTRUMENT)               ║"
        echo "╚═══════════════════════════════════════════════════╝"
        start_bridge
        start_tvchart
        start_lgb
        start_hmm
        # ─── GRU DISABLED (user kérés 2026-10-27) ───────────────────────────
        # A GRU Detector (gru_online_detector.py) PyTorch-ot futtat a P4000
        # CUDA-ján (torch.device('cuda')) — 104 MiB GPU memóriát foglal, és
        # inferencia spike-okat okoz minden M1 bar close-nál, ami versenyez a
        # TV chart WebEngine compositor-ával a GPU memóriáért → hozzájárulhat a
        # chart fekete képernyő / zygote crash hibához.
        # A GRU Panel (gru_dual_hud.py) MÁSODIK QWebEngineView ablakot nyitna
        # (--enable-gpu flag-gel) — ez a "két tv fut egyszerre" probléma.
        # A függvények (start_gru_det / start_gru_panel) megmaradnak, manuálisan
        # indíthatók:  bash scalper_v6_start.sh start  helyett nincs subparancs,
        # de a scriptbe beírható kézzel ha újra kell.
        # start_gru_det
        # start_gru_panel
        echo ""
        show_status
        echo ""
        echo "🎯 Leállítás: $0 stop"
        echo "📊 Státusz:   $0 status"
        ;;
    stop)
        echo "╔═══════════════════════════════════════════════════╗"
        echo "║   Scalper V6 — LEÁLLÍTÁS ($INSTRUMENT)             ║"
        echo "╚═══════════════════════════════════════════════════╝"
        stop_gru_panel
        stop_gru_det
        stop_hmm
        stop_lgb
        stop_tvchart
        stop_bridge
        echo ""
        show_status
        ;;
    restart)
        echo "🔄 Újraindítás..."
        $0 stop
        sleep 2
        $0 start
        ;;
    status)
        show_status
        ;;
    *)
        echo "Használat: $0 {start|stop|restart|status}"
        echo "  start   (alapértelmezett) — Bridge + TV Chart (WEB) + LGB + HMM"
        echo "          TV Chart: böngésző (Chromium app mode), HTTP 8000 + WS 8765"
        echo "          (GRU Detector + Panel DISABLED — GPU/CUDA verseny a TV chart-tal)"
        echo "  stop    — minden leállítása (GRU is, ha fut)"
        echo "  restart — újraindítás"
        echo "  status  — státusz lekérdezése"
        echo ""
        echo "Architektúra (ÉLŐ):"
        echo "  TCP port 5556 — Merkava EA csatlakozik ide (kliens)"
        echo "  ZMQ port 5557 — HUD SUB ide csatlakozik (WS szerver is ide hallgat)"
        echo "  HTTP port 8000 — TV Chart frontend (Chromium app mode)"
        echo "  WS port 8765 — TV Chart élő tick-ek (ZMQ→WebSocket híd)"
        echo "  ZMQ port 5558 — GRU Detector PUB (csak ha manuálisan indítva)"
        echo "  LGBM modellek: ${INSTRUMENT}_v6_{long,short}_2min_shap.txt (INSTRUMENT=$INSTRUMENT)"
        echo "  GRU modellek:  /data/GRU_Copilot/models/${INSTRUMENT}_gru_v1_h2c.pt (DISABLED az auto-start-ból)"
        echo "  QT_QPA_PLATFORM=offscreen — láthatatlan HUD (debug)"
        exit 1
        ;;
esac
