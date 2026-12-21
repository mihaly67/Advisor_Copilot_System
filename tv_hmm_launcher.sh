#!/bin/bash
# ============================================================
# TV + HMM — KDE Indító wrapper (kdialog alapú)
# Megjelenít egy ablakot:
#   1) Instrument választás: BTCUSD (alapértelmezett) / XAUUSD
#   2) Művelet: Indítás / Leállítás / Újraindítás / Státusz
# A választott instrument + opciót továbbítja a tv_hmm_start.sh-nak.
# ============================================================

export DISPLAY="${DISPLAY:-:0}"
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/home/Jules/jules_venv/bin"

cd /data/LGBM_copilot || {
    kdialog --error "Nem található a projekt mappa: /data/LGBM_copilot"
    exit 1
}

# Ha nincs argumentum átadva, közvetlenül a modern univerzális GUI indul:
if [ -z "$1" ] && [ -x "/data/LGBM_copilot/scalper_station.sh" ]; then
    exec /data/LGBM_copilot/scalper_station.sh
fi

START_SCRIPT="/data/LGBM_copilot/tv_hmm_start.sh"

if [ ! -x "$START_SCRIPT" ]; then
    chmod +x "$START_SCRIPT"
fi

# ─── 1) INSTRUMENT VÁLASZTÁS ───
# XAUUSD az alapértelmezett (MT5 EA ezen fut). BTCUSD más modelleket használ
# (BTCUSD_v6_*_shap.txt) — az instrument_config.py garantálja a szigorú elválasztást.
INSTR_CHOICE=$(kdialog --title "Instrument választás" \
    --radiolist "Melyik instrumentet használjuk?" \
    XAUUSD "🥇 XAUUSD  (Arany ~\$4.3K, \$25K/bar)  ← MT5 EA"  on \
    BTCUSD "₿  BTCUSD  (Bitcoin ~\$83K, \$0.5M/bar)"        off)

if [ $? -ne 0 ] || [ -z "$INSTR_CHOICE" ]; then
    exit 0
fi
export INSTRUMENT="${INSTR_CHOICE}"
export SYMBOL="${INSTR_CHOICE}"

# ─── 2) MŰVELET VÁLASZTÁS ───
CHOICE=$(kdialog --title "TV + HMM Scalper ($INSTRUMENT)" \
    --radiolist "Mit szeretnél csinálni?  [$INSTRUMENT]" \
    start   "🚀 Indítás    (Bridge + TV + HMM + Panel + Ind + Adv)"    on \
    stop    "⏹️  Leállítás  (Minden + ragadt processzek)"    off \
    restart "🔄 Újraindítás (Nuke + Start)"                        off \
    nuke    "☢️  Nuke        (Csak kill, nem indít)"                 off \
    status  "📊 Státusz"                            off)

if [ $? -ne 0 ] || [ -z "$CHOICE" ]; then
    exit 0
fi

case "$CHOICE" in
    start|stop|restart|nuke|status)
        konsole --hold -e bash -c "export INSTRUMENT=$INSTRUMENT; export SYMBOL=$INSTRUMENT; $START_SCRIPT $CHOICE; echo; echo 'Ablak bezárása: Ctrl+C vagy X gomb'; sleep 600"
        ;;
    *)
        kdialog --error "Ismeretlen opció: $CHOICE"
        exit 1
        ;;
esac
