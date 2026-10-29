#!/bin/bash
# ============================================================
# TV + HMM — KDE Indító wrapper (kdialog alapú)
# Megjelenít egy ablakot: Indítás / Leállítás / Újraindítás / Státusz
# A választott opciót továbbítja a tv_hmm_start.sh-nak.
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

CHOICE=$(kdialog --title "TV + HMM Scalper" \
    --radiolist "Mit szeretnél csinálni?" \
    start   "🚀 Indítás    (Bridge + TV + HMM)"    on \
    stop    "⏹️  Leállítás  (HMM + TV + Bridge)"    off \
    restart "🔄 Újraindítás"                        off \
    status  "📊 Státusz"                            off)

if [ $? -ne 0 ] || [ -z "$CHOICE" ]; then
    exit 0
fi

case "$CHOICE" in
    start|stop|restart|status)
        konsole --hold -e bash -c "$START_SCRIPT $CHOICE; echo; echo 'Ablak bezárása: Ctrl+C vagy X gomb'; sleep 600"
        ;;
    *)
        kdialog --error "Ismeretlen opció: $CHOICE"
        exit 1
        ;;
esac
