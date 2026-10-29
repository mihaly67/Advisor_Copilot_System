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

START_SCRIPT="/data/LGBM_copilot/tv_hmm_start.sh"

if [ ! -x "$START_SCRIPT" ]; then
    chmod +x "$START_SCRIPT"
fi

# ─── 1) INSTRUMENT VÁLASZTÁS ───
# BTCUSD alapértelmezett (backward compatible). XAUUSD más modelleket használ
# (XAUUSD_v6_*_shap.txt, XAUUSD_hmm_v1.pkl) — az instrument_config.py garantálja
# a szigorú elválasztást.
INSTR_CHOICE=$(kdialog --title "Instrument választás" \
    --radiolist "Melyik instrumentet használjuk?" \
    BTCUSD "₿  BTCUSD  (Bitcoin ~\$83K, \$0.5M/bar)"    on \
    XAUUSD "🥇 XAUUSD  (Arany ~\$4.3K, \$25K/bar)"        off)

if [ $? -ne 0 ] || [ -z "$INSTR_CHOICE" ]; then
    exit 0
fi
export INSTRUMENT="${INSTR_CHOICE}"

# ─── 2) MŰVELET VÁLASZTÁS ───
CHOICE=$(kdialog --title "TV + HMM Scalper ($INSTRUMENT)" \
    --radiolist "Mit szeretnél csinálni?  [$INSTRUMENT]" \
    start   "🚀 Indítás    (Bridge + TV + HMM)"    on \
    stop    "⏹️  Leállítás  (HMM + TV + Bridge)"    off \
    restart "🔄 Újraindítás"                        off \
    status  "📊 Státusz"                            off)

if [ $? -ne 0 ] || [ -z "$CHOICE" ]; then
    exit 0
fi

case "$CHOICE" in
    start|stop|restart|status)
        konsole --hold -e bash -c "export INSTRUMENT=$INSTRUMENT; $START_SCRIPT $CHOICE; echo; echo 'Ablak bezárása: Ctrl+C vagy X gomb'; sleep 600"
        ;;
    *)
        kdialog --error "Ismeretlen opció: $CHOICE"
        exit 1
        ;;
esac
