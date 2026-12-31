#!/usr/bin/env python3
"""
radar_v3_panel.py — V3 Hibrid Pilóta-Radar Panel (BTCUSD / XAUUSD előkészítve).

A pilóta által élőben igazolt 4 leghasznosabb műszer egyetlen, tágas, betű-levágás
mentes (QSplitter) ablakban — teljes V1 szöveges magyarázatokkal, elemző kártyákkal,
Guide fülekkel és oszlopok közötti koherenciával:
  1. Régi 6-állapotú HMM (6 állapot + 6 fizikai/anomália sáv + Makro vs Mikro + Guide)
  2. Régi TRA-TCN MTF (BTC Gyertya, L1: 32% súly, 5 idősík + szinergia + célárak + Router/Zaj + Guide)
  3. Kompakt Meta MTF SMC Kontraszt (Parancsnok + 4 OB [INFO] + 5 Meta SMC + összhang + taktikai napló + Guide)
  4. Élő Mély-L2 Orderbook DOM (3 tőzsde + elemző kártya + Guide)

BIZTONSÁG: SZIGORÚAN CSAK OLVASÁS (Read-Only)!
  - Csak ZMQ SUB 5557 portra csatlakozik, soha nem küld megbízást.
  - A futó BTC Parancsnok és Szárnysegéd számára friss V3 híd JSON-okat ír ki.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import pandas as pd
import zmq

from PyQt5.QtCore import QRectF, QThread, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QPainter, QPen
from PyQt5.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QTextBrowser,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from advisor import AdvisorConfig, ScalperAdvisor
from btc_v9_guerrilla.live_runner import DEFAULT_HISTORY_INIT
from commander_hud_formatter import extract_commander_snapshot, resolve_btc_hmm_truth
from instrument_profiles import (
    build_tcn_guide_html,
    format_hmm_micro_contrast,
    get_instrument_profile,
)
from wingman_academy.academy_radar_panel import (
    MAX_SAFE_LOT_WARN,
    OrderBookLadderRow,
    SIGINT_PATH,
    ZMQFeedWorker,
    _compass_row_from_bias,
    _pb_qss,
    evaluate_lot_limit_warning,
    extract_hud_pendings_lots,
    extract_hud_positions,
)

# KRITIKUS: az academy_radar_panel importálásakor beállítja a TRA_TCN_DISABLED=1 környezeti változót,
# ami V3-ban kikapcsolná a régi TRA-TCN MTF modelleket! Itt azonnal visszaállítjuk 0-ra.
os.environ["TRA_TCN_DISABLED"] = "0"

from wingman_academy.copilot_radar_bridge import (
    ACADEMY_RADAR_BTC_FILENAME,
    STATE_DIR,
    TRA_TCN_BTC_FILENAME,
    _atomic_write_json,
)
from wingman_academy.wingman_live_runner import (
    STATUS_PATH as WINGMAN_STATUS_PATH,
    _aggregate_m1_df_to_tf,
    _fast_tf_bias,
    _load_history_init_m1,
)

try:
    from btc_fa_lgbm_mcts_chain.btc_neural_ob_seq_net import (
        BtcOrderbookSeqEngine,
        DEFAULT_OB_MODEL_PT,
    )
except Exception:
    BtcOrderbookSeqEngine = None
    DEFAULT_OB_MODEL_PT = ""

V3_MODEL_ENGINE = "radar_v3_tra_tcn_meta_smc"
TRA_TF_KEYS: Tuple[str, ...] = ("1m", "2m", "3m", "5m", "10m")
TRA_TF_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("1m", "1m Scp", "1m Scalp — mikroidőzítés"),
    ("2m", "2m Scp", "2m Scalp — gyors flow"),
    ("3m", "3m Swg⭐", "3m Swing — stabil kísérő horizont"),
    ("5m", "5m Trd⭐", "5m Trend — fő iránytartó pillér"),
    ("10m", "10m Mac", "10m Macro — makró tehetetlenség"),
)
META_TF_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("1m", "1m 60p", "60 db 1m gyertya + SMC / ER"),
    ("2m", "2m 2ó", "60 db 2m gyertya + SMC / ER"),
    ("3m", "3m 3ó", "60 db 3m gyertya + SMC / ER"),
    ("5m", "5m 6ó", "72 db 5m gyertya + BOS / ER"),
    ("15m", "15m 12ó⭐", "48 db 15m gyertya — fő intraday trend"),
)

TELEMETRY_PATHS: Tuple[Path, ...] = (
    STATE_DIR / "copilot_telemetry_BTCUSD.json",
    STATE_DIR / "copilot_telemetry.json",
)

# ---------------------------------------------------------------------------
# V1 Guide HTML-ek (advisor_window.py-ból tisztán átemelve, import-mentesen)
# ---------------------------------------------------------------------------
HMM_GUIDE_HTML = """
<div style="font-family: 'Segoe UI', -apple-system, sans-serif; color: #d1d4dc; line-height: 1.5; padding: 4px;">
    <h2 style="color: #00E5FF; margin-top: 0; margin-bottom: 6px;">🔮 HMM (Hidden Markov Model) Intel Rendszer</h2>
    <p style="color: #90a4ae; font-size: 12px; margin-bottom: 10px;">
        A HMM nem a múltbeli árak késleltetett átlaga (mint az RSI vagy MACD), hanem egy <b>nemlineáris valószínűségi állapotgép</b>,
        amely a piac láthatatlan belső "időjárását" azonosítja a gyertyák hozam- és szórás-eloszlásából.
    </p>

    <h3 style="color: #48bb78; margin-bottom: 4px; font-size: 13px;">1. A 6 HMM Állapot (Posterior γ<sub>t</sub> Eloszlás)</h3>
    <ul style="margin-top: 2px; margin-bottom: 10px; padding-left: 18px; font-size: 12px;">
        <li><b style="color: #e57373;">Bear (Erős Medve):</b> Szisztematikus intézményi eladás, nagy lefelé tartó lendület.</li>
        <li><b style="color: #ffb74d;">Mild Bear (Mérsékelt Esés):</b> Lefelé sodródó piac, visszatesztekkel tarkítva.</li>
        <li><b style="color: #78909C;">Flat Down / Flat Up (Oldalazó / Chop):</b> Egyensúlyi zóna. Tilos trendet kereskedni!</li>
        <li><b style="color: #81c784;">Mild Bull (Mérsékelt Emelkedés):</b> Vételi nyomás, de óvatos lépésekkel.</li>
        <li><b style="color: #48bb78;">Bull (Erős Bika):</b> Intézményi vételi dominancia, tiszta trendkövető környezet.</li>
    </ul>

    <h3 style="color: #00E5FF; margin-bottom: 4px; font-size: 13px;">2. dq/dt Dinamika (Sebesség és Fázis)</h3>
    <p style="margin-top: 2px; margin-bottom: 10px; font-size: 12px;">
        Mutatja a valószínűségi vektor elmozdulásának irányát és sebességét:<br>
        • <b style="color: #48bb78;">⬆B Felépülő (Building):</b> A rezsim most erősödik és terjed ki → <i>Ideális belépési fázis!</i><br>
        • <b style="color: #ffb74d;">⬇D Felbomló (Dissolving):</b> A lendület kimerülőben → <i>Ne lépj be, zárd a profitot!</i><br>
        • <b style="color: #e57373;">⚠T Megtört (Interrupted / Trap):</b> A folyamat hirtelen megtört → <i>Csapda! Azonnali stop!</i>
    </p>

    <h3 style="color: #ffb74d; margin-bottom: 4px; font-size: 13px;">3. Anomália, Meglepetés (S) &amp; Csapda Detektor</h3>
    <p style="margin-top: 2px; margin-bottom: 10px; font-size: 12px;">
        • <b>Meglepetés S = D<sub>KL</sub>(γ<sub>t</sub> ‖ γ<sub>t-1</sub>):</b> A rezsimváltás hirtelensége. Ha S &gt; 1.08, hirtelen sokk érte a piacot.<br>
        • <b>KL Eltérés = D<sub>KL</sub>(γ<sub>t</sub> ‖ π*):</b> Eltérés a hosszú távú stacionárius egyensúlytól.<br>
        • <b>Anomália Dekompozíció:</b><br>
        &nbsp;&nbsp;- <i>LL (Likelihood):</i> Hírhatás, váratlanul nagy gyertya.<br>
        &nbsp;&nbsp;- <i>Trans (Átmenet):</i> Strukturális rezsimugrás történt.<br>
        &nbsp;&nbsp;- <i>Osc (Oszcilláció):</i> Intézményi stop hunting, csapkodó rángatás.<br>
        • <b style="color: #e57373;">🚨 RITKA ÁTMENET (Rare Trans):</b> Ha a jelzés bekapcsol, az algoritmus intézményi likviditássöprést észlelt. <u>Új pozíció tiltott!</u>
    </p>

    <h3 style="color: #00E5FF; margin-bottom: 4px; font-size: 13px;">4. Gyakorlati Kereskedési Példák</h3>
    <div style="background-color: #161b22; border-left: 3px solid #389b5c; padding: 6px 10px; margin-bottom: 8px; font-size: 12px;">
        <b style="color: #48bb78;">Példa 1 — A+ Trend Belépő:</b><br>
        HMM: <b>BULL (85%+)</b> + dq/dt: <b>⬆B Felépülő</b> + Anomália: <b>NORMÁL</b> + Csapda: <b>Mentes</b>.<br>
        <i>Cselekvés:</i> Nyugodtan nyitható agresszív Long scalp a trend irányában.
    </div>
    <div style="background-color: #161b22; border-left: 3px solid #b84040; padding: 6px 10px; margin-bottom: 8px; font-size: 12px;">
        <b style="color: #e57373;">Példa 2 — A Klasszikus Bull-Trap Elkerülése:</b><br>
        Az árfolyam hirtelen kilő felfelé, de a HMM-en kigyullad a <b>🚨 RITKA ÁTMENET</b>, a Meglepetés <b>S &gt; 1.0</b>, és az <b>Osc (Choppy)</b> dominál.<br>
        <i>Cselekvés:</i> <b>TILOS VENNI!</b> Intézményi stop vadászat zajlik a vevők berántására. Várj, amíg a ritka átmenet megszűnik!
    </div>
</div>
"""

COMMANDER_MTF_GUIDE_HTML = """
<div style="font-family: 'Segoe UI', -apple-system, sans-serif; color: #d1d4dc; line-height: 1.5; padding: 4px;">
    <h2 style="color: #FFD600; margin-top: 0; margin-bottom: 6px;">🎖️ 62d Parancsnok, Mély-L2 TCN &amp; Meta MTF Rendszer</h2>
    <p style="color: #90a4ae; font-size: 12px; margin-bottom: 10px;">
        Ez az oszlop fogja össze a <b>62-dimenziós Fa-LGBM Parancsnok</b> taktikai döntéseit, a <b>30-dimenziós Mély-L2 Pure-TCN</b>
        orderbook-hálót (<i>[INFO]</i> megjelöléssel, mert futures könyv zajos lehet) és az 5 idősíkos <b>Meta MTF / SMC</b> gyertyás konfluenciát.
    </p>

    <h3 style="color: #FFD600; margin-bottom: 4px; font-size: 13px;">1. A 62d Fa-LGBM Parancsnok &amp; a 6 Hadtudományi Playbook</h3>
    <ul style="margin-top: 2px; margin-bottom: 10px; padding-left: 18px; font-size: 12px;">
        <li><b style="color: #94a3b8;">AZINCOURT_HOLD:</b> Tüzelési tilalom — kedvezőtlen terep, széles spread, magas zaj vagy ellenséges HMM sokk.</li>
        <li><b style="color: #38bdf8;">CRECY_AMBUSH:</b> Visszahúzódási lesállás — az ár elé kihelyezett, ATR-távolságú LIMIT csapdák.</li>
        <li><b style="color: #f59e0b;">CANNAE_FLANK:</b> Kétoldali szárny-átkarolás / Szárnysegéd pajzs — nyitott pilóta/hídfő védelme ellenoldali csapdákkal.</li>
        <li><b style="color: #48bb78;">BLITZ_SPEARHEAD:</b> Összpontosított Schwerpunkt áttörés — SMC + TRA-TCN + L2 lendület összhangnál ék + tartalék.</li>
        <li><b style="color: #a7f3d0;">PURSUIT_EXPLOIT:</b> Megvert ellenség üldözése — nyerő hullám megtámogatása és szoros trailing/aratás.</li>
        <li><b style="color: #e57373;">DUNKIRK_EVACUATE:</b> Rendezett kiürítés — elakadt vagy HMM-sokkal sújtott vesztes láb vágása.</li>
    </ul>
    <p style="margin-top: 2px; margin-bottom: 10px; font-size: 12px;">
        • <b>Színjelzés:</b> a Playbook neve <b>fix szerepszínű</b>, az irányt külön jelzi mellette:
        <b style="color:#2ecc71;">▲LONG</b> / <b style="color:#ff6b6b;">▼SHORT</b> / <b style="color:#facc15;">●SEMLEGES</b>.<br>
        • <b>Zárójeles jelzők:</b> konfidencia <b>%</b> | <b>🚀BLITZ</b> vs <b>🧭STD</b> | <b>🔒Xs</b> hiszterézis-zár.
    </p>

    <h3 style="color: #00E5FF; margin-bottom: 4px; font-size: 13px;">2. MCTS Taktikai Karok, DEFCON, SL-Pajzs &amp; exec_status</h3>
    <ul style="margin-top: 2px; margin-bottom: 10px; padding-left: 18px; font-size: 12px;">
        <li><b>MCTS kar (arm):</b> <code>HOLD_FORMATION</code>, <code>SPEARHEAD_MARKET</code>, <code>AMBUSH_LIMIT</code>, <code>FLANK_SHIELD</code>, <code>HARVEST_SECURE</code>, <code>EVAC_PRUNE</code>.</li>
        <li><b>DEFCON (1–3):</b> <b>1</b> = normál; <b>2</b> = fokozott védelem; <b>3</b> = vészhelyzet / védekező kiürítés.</li>
        <li><b>SL-Pajzs:</b> ennyi nyitott lábon van már aktív bróker-oldali <b>BE / profit-záró SL</b>.</li>
        <li><b>Pilóta/Bot:</b> <i>kézi (pilóta) pozíciók száma / bot pozíciók száma</i>.</li>
    </ul>

    <h3 style="color: #48bb78; margin-bottom: 4px; font-size: 13px;">3. 30-dim Mély-L2 Pure-TCN Sávok [INFO]</h3>
    <ul style="margin-top: 2px; margin-bottom: 10px; padding-left: 18px; font-size: 12px;">
        <li><b>1p OB (60s):</b> rövid orderbook mikro-hullám (futures, csak tájékoztató).</li>
        <li><b style="color: #48bb78;">3p OB⭐ (180s):</b> fő L2 irányjelzés (küszöb: <b>E ≥ +0.14</b> → LONG, <b>E ≤ -0.14</b> → SHORT).</li>
        <li><b>5p OB⭐ (300s):</b> középtávú orderbook-trend.</li>
        <li><b>Forduló:</b> kimerülés / fordulópont detektor (<b>Alj</b> = LONG vs <b>Tető</b> = SHORT, küszöb <b>±0.25</b>).</li>
    </ul>

    <h3 style="color: #00E5FF; margin-bottom: 4px; font-size: 13px;">4. Meta MTF / SMC Gyertyás Blokk &amp; Összhang</h3>
    <p style="margin-top: 2px; margin-bottom: 10px; font-size: 12px;">
        • <b>5 idősík (1m 60p → 15m 12ó⭐):</b> gyertyás Smart Money Concepts (BOS / FVG / OB) + ER erősség; a <b>15m 12ó⭐</b> a fő intraday horgony.<br>
        • <b>📐 SMC KONFL.:</b> az 5 idősík súlyozott szavazata (<code>L | S | H</code>).<br>
        • <b>🤝 TRA-TCN &amp; META MTF ÖSSZHANG:</b> összeveti a 2. oszlop TRA-TCN motorját a 3. oszlop Meta MTF/SMC irányával
        (<b style="color:#48bb78;">✅ EGYEZÉS</b>, <b style="color:#e57373;">⚠️ KONFLIKTUS</b>, <span style="color:#bdc3c7;">🟡 KIEGÉSZÍTŐ</span>).
    </p>

    <h3 style="color: #48bb78; margin-bottom: 4px; font-size: 13px;">5. Fejléc Bank vs Parancsnoki Hadikassza</h3>
    <p style="margin-top: 2px; margin-bottom: 10px; font-size: 12px;">
        • A BTC Parancsnok saját zárási és bróker-oldali <code>MODIFY_POS_SL</code> (BE-SL / trailing) útvonalon zár — nem tölti a régi grid perselyt.<br>
        • Helyette a <b>Hadikasszájából</b> gazdálkodik: beragadt lábat csak akkor áldoz be, ha a hadikassza <b>≥ $2.50</b> és a vágás max a kassza <b>35%</b>-a.
    </p>
</div>
"""

META_MTF_GUIDE_HTML = """
<div style="font-family: 'Segoe UI', -apple-system, sans-serif; color: #d1d4dc; line-height: 1.5; padding: 4px;">
    <h2 style="color: #FFD600; margin-top: 0; margin-bottom: 6px;">📐 Meta MTF &amp; SMC Konfluencia Radar</h2>
    <p style="color: #90a4ae; font-size: 12px; margin-bottom: 10px;">
        Gyertya- és Smart Money Concepts (SMC) alapú multi-timeframe megerősítő oszlop az aktuális instrumentumhoz.
    </p>
    <h3 style="color: #00E5FF; margin-bottom: 4px; font-size: 13px;">1. Az 5 Idősík &amp; SMC Konfluencia</h3>
    <ul style="margin-top: 2px; margin-bottom: 10px; padding-left: 18px; font-size: 12px;">
        <li><b>1m 60p → 15m 12ó⭐:</b> gyertyás SMC struktúra (BOS, FVG, Order Block) + hatékonysági ráta (ER/t-stat); a <b>15m 12ó⭐</b> adja a fő intraday irányt.</li>
        <li><b>📐 SMC KONFL.:</b> az 5 idősík súlyozott szavazata (<code>L | S | H</code>) és százalékos erőssége.</li>
    </ul>
    <h3 style="color: #48bb78; margin-bottom: 4px; font-size: 13px;">2. Összhang &amp; Taktikai Összefoglaló</h3>
    <p style="margin-top: 2px; margin-bottom: 10px; font-size: 12px;">
        • <b>🤝 TRA-TCN &amp; META MTF ÖSSZHANG:</b> összeveti a 2. oszlop TRA-TCN irányát a Meta MTF irányával
        (<b style="color:#48bb78;">✅ EGYEZÉS</b> = legerősebb belépési konfluencia, <b style="color:#e57373;">⚠️ KONFLIKTUS</b> = kivárás).<br>
        • <b>⚡ META MTF TÖMÖR ELEMZÉS &amp; ZÓNÁK:</b> közeli támasz/ellenállás zónák ATR-távolsággal.
    </p>
</div>
"""

ORDERBOOK_L2_GUIDE_HTML = """
<div style="font-family: 'Segoe UI', -apple-system, sans-serif; color: #d1d4dc; line-height: 1.5; padding: 4px;">
    <h2 style="color: #38bdf8; margin-top: 0; margin-bottom: 6px;">📚 Élő Intézményi Orderbook (Mély-L2 DOM)</h2>
    <p style="color: #90a4ae; font-size: 12px; margin-bottom: 10px;">
        A <b>3 nagy kriptotőzsde (Binance + Bybit + OKX)</b> összevont mély ajánlati könyvét (L2 DOM) fordítja le
        ember számára azonnal olvasható likviditási térképre és csapda-detektorra. <i>(Figyelem: futures könyvön sok a mozgó fal — tájékoztató adat!)</i>
    </p>

    <h3 style="color: #38bdf8; margin-bottom: 4px; font-size: 13px;">1. Tőzsdei Fejléc &amp; Lead-Lag Bázis</h3>
    <ul style="margin-top: 2px; margin-bottom: 10px; padding-left: 18px; font-size: 12px;">
        <li><b>X tőzsde | Y szint:</b> hány aktív élő tőzsde és hány összesített árszint érkezik valós időben.</li>
        <li><b>Fut vs IC:</b> a kriptotőzsdék összevont futures középára (<i>Fut</i>) szemben az IC Markets CFD középárával (<i>IC</i>).</li>
        <li><b>Bázis (Fut − IC):</b> a futures és a bróker közötti prémium/diszkont. Hirtelen megnyúló <b>dev</b> eltérés jelezheti a rövid távú eltérést.</li>
    </ul>

    <h3 style="color: #f9a8d4; margin-bottom: 4px; font-size: 13px;">2. 🧭 Piaci Nyomás &amp; Csapda Radar (Prioritási Badge)</h3>
    <ul style="margin-top: 2px; margin-bottom: 10px; padding-left: 18px; font-size: 12px;">
        <li><b style="color: #f9a8d4;">⏳ FÉLREVEZETÉS (Xs):</b> egy <b>≥ $15M</b>-os bálnafalt hirtelen legalább <b>45%</b>-kal visszarántottak → <b>15 mp kivárás</b> (kamu likviditás / csapda!).</li>
        <li><b style="color: #fde047;">🎭 VILLOGÓ FAL (N×/5p):</b> az elmúlt 5 percben legalább <b>2×</b> rángatták ki-be a nagy falakat.</li>
        <li><b style="color: #fca5a5;">🚨 SPOOF VETO!:</b> <code>|Spoof| ≥ 0.35</code> — erős kamu ajánlati fal gyanú!</li>
        <li><b style="color: #fde047;">⚠️ SEKÉLY-VS-MÉLY:</b> az ár közvetlen közelében (<code>$0–25</code>) más az erőviszony, mint mélyebben (<code>$150–500</code>), vagy erős abszorpció (<code>≥ 0.35</code>) fut.</li>
        <li><b style="color: #86efac;">✅ DOM TISZTA:</b> nincs aktív spoof/villogás/csapda jel.</li>
    </ul>

    <h3 style="color: #48bb78; margin-bottom: 4px; font-size: 13px;">3. 10-Soros Vizuális Orderbook Létra &amp; Top Bálnafalak</h3>
    <p style="margin-top: 2px; margin-bottom: 10px; font-size: 12px;">
        • <b style="color: #fca5a5;">Felső 5 sor (ASK — Ellenállás):</b> <code>+$300..600</code>-tól lefelé a <code>+$0..25</code> sávig.<br>
        • <b style="color: #38bdf8;">Kék középár sáv:</b> <code>IC ár | Spread ($) | B/A: X/Y B</code> (±<b>$500</b>-as mélység).<br>
        • <b style="color: #86efac;">Alsó 5 sor (BID — Támasz):</b> <code>-$0..25</code>-től lefelé a <code>-$300..600</code> sávig.<br>
        • <b>Top 3 Vevői / Eladói Fal:</b> konkrét árszint, dollártávolság, <code>$M</code> és <code>BTC</code> volumen.
    </p>

    <h3 style="color: #00E5FF; margin-bottom: 4px; font-size: 13px;">4. Intézményi Áramlás &amp; Mélységi Metrikák</h3>
    <ul style="margin-top: 2px; margin-bottom: 10px; padding-left: 18px; font-size: 12px;">
        <li><b>CVD 5/15/60s:</b> agresszív piaci vételek mínusz eladások BTC-ben.</li>
        <li><b>Liq30s S/L:</b> utolsó 30 mp-ben likvidált Short / Long pozíciók (<code>$k</code>).</li>
        <li><b>OBI(0-25 / 150-500):</b> Order Book Imbalance (<code>-1.0</code> eladó → <code>+1.0</code> vevő).</li>
        <li><b>BTC500:</b> nettó egyensúly a teljes ±$500-as mélységben.</li>
        <li><b>Spoof &amp; Abs (Abszorpció):</b> pozitív <i>Abs</i> = alul felszívják az eladásokat; negatív = fent elnyelik a vételeket.</li>
    </ul>

    <h3 style="color: #FFD600; margin-bottom: 4px; font-size: 13px;">5. 🔬 Gyakorlati Példák</h3>
    <div style="background-color: #161b22; border-left: 3px solid #389b5c; padding: 6px 10px; margin-bottom: 8px; font-size: 12px;">
        <b style="color: #48bb78;">Példa 1 — Valódi Vevői Erőfölény + Abszorpció:</b><br>
        Badge: <b>✅ DOM TISZTA</b> + <b>BTC500 ≥ +0.12</b> + <b>Abs ≥ +0.15</b> + <b>CVD15/60 pozitív</b> + alul erős BID falak.
    </div>
    <div style="background-color: #161b22; border-left: 3px solid #b84040; padding: 6px 10px; margin-bottom: 8px; font-size: 12px;">
        <b style="color: #e57373;">Példa 2 — Sekély Csali / Kamu Fal Csapda:</b><br>
        Badge: <b>⏳ FÉLREVEZETÉS</b> vagy <b>⚠️ SEKÉLY-VS-MÉLY</b> (<code>OBI 0-25 = +0.45</code>, miközben <code>OBI 150-500 = -0.35</code>). <i>Kivárás!</i>
    </div>
</div>
"""

BREEZE_DARK_V3_QSS = """
QMainWindow { background-color: #181a1d; }
QWidget {
    background-color: #181a1d;
    color: #eff0f1;
    font-family: 'Noto Sans', 'DejaVu Sans', sans-serif;
    font-size: 11px;
}
QSplitter::handle {
    background-color: #2f353d;
    width: 4px;
}
QSplitter::handle:hover { background-color: #00E5FF; }
QFrame.card-outer {
    background-color: #222529;
    border: 1px solid #3c424a;
    border-radius: 5px;
}
QFrame.card-inner {
    background-color: #1f2226;
    border: 1px solid #31363d;
    border-radius: 4px;
}
QFrame.bottom-box {
    background-color: #1b2025;
    border: 1px solid #00aaff;
    border-radius: 5px;
}
QTextEdit {
    background-color: #131518;
    border: 1px solid #2d3238;
    border-radius: 4px;
    color: #eff0f1;
    font-size: 11px;
    padding: 4px;
}
QTextBrowser {
    background-color: #131518;
    border: 1px solid #2d3238;
    border-radius: 5px;
    color: #d1d4dc;
    font-size: 12px;
    padding: 8px;
}
QTabWidget::pane {
    border: 1px solid #3a4047;
    background-color: #1f2226;
    border-radius: 5px;
    top: -1px;
}
QTabBar::tab {
    background-color: #15171a;
    color: #94a3b8;
    border: 1px solid #2d3238;
    border-bottom: none;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    padding: 4px 8px;
    font-size: 11px;
    font-weight: bold;
    margin-right: 2px;
}
QTabBar::tab:selected {
    background-color: #1f2226;
    color: #00E5FF;
    border-bottom: 2px solid #00E5FF;
}
QScrollArea { background-color: transparent; border: none; }
QScrollBar:vertical { width: 6px; background: #15171a; }
QScrollBar::handle:vertical { background: #3e444a; border-radius: 3px; }
"""


def _ff(v: Any, default: float = 0.0) -> float:
    try:
        fv = float(v)
        return fv if math.isfinite(fv) else float(default)
    except Exception:
        return float(default)


def _parse_hud_bar_ts(ts_str: Any, fallback_now_ts: float) -> int:
    """Parse MT5 local timestamp string ('YYYY-MM-DD HH:MM:SS') to UTC epoch floored to minute."""
    s = str(ts_str or "").strip()
    if s:
        try:
            dt = datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S")
            return (int(dt.timestamp()) // 60) * 60
        except Exception:
            pass
    return (int(fallback_now_ts) // 60) * 60


def _df_m1_to_advisor_df(
    df_m1_closed: pd.DataFrame,
    cur_m1_live: Optional[Dict[str, float]] = None,
    tail_n: int = 1500,
) -> pd.DataFrame:
    """Convert wingman `df_m1` (`ts, open, high, low, close`) to Advisor DatetimeIndex frame."""
    cols = ["open", "high", "low", "close", "volume"]
    if df_m1_closed is None or df_m1_closed.empty:
        return pd.DataFrame(columns=cols)
    base = df_m1_closed.tail(tail_n).copy().reset_index(drop=True)
    if "volume" not in base.columns:
        base["volume"] = 10.0
    if cur_m1_live is not None:
        cts = int(cur_m1_live.get("ts", 0) or 0)
        if cts > int(base["ts"].iloc[-1]):
            nr = pd.DataFrame([{
                "ts": cts,
                "open": float(cur_m1_live["open"]),
                "high": float(cur_m1_live["high"]),
                "low": float(cur_m1_live["low"]),
                "close": float(cur_m1_live["close"]),
                "volume": float(cur_m1_live.get("volume", 10.0)),
            }])
            base = pd.concat([base[["ts"] + cols], nr], ignore_index=True)
        elif cts == int(base["ts"].iloc[-1]):
            open_idx = base.columns.get_loc("open")
            high_idx = base.columns.get_loc("high")
            low_idx = base.columns.get_loc("low")
            close_idx = base.columns.get_loc("close")
            if float(cur_m1_live.get("open", 0.0) or 0.0) > 0.0:
                base.iloc[-1, open_idx] = float(cur_m1_live["open"])
            base.iloc[-1, high_idx] = max(float(base.iloc[-1, high_idx]), float(cur_m1_live["high"]))
            base.iloc[-1, low_idx] = min(float(base.iloc[-1, low_idx]), float(cur_m1_live["low"]))
            base.iloc[-1, close_idx] = float(cur_m1_live["close"])
    base = base.drop_duplicates(subset=["ts"], keep="last").sort_values("ts").reset_index(drop=True)
    idx = pd.to_datetime(base["ts"].to_numpy(dtype=np.int64), unit="s", utc=True)
    return pd.DataFrame(
        {
            "open": base["open"].to_numpy(dtype=np.float64),
            "high": base["high"].to_numpy(dtype=np.float64),
            "low": base["low"].to_numpy(dtype=np.float64),
            "close": base["close"].to_numpy(dtype=np.float64),
            "volume": base["volume"].to_numpy(dtype=np.float64),
        },
        index=idx,
    )


def _dir_from_label(lbl: Any) -> int:
    s = str(lbl or "").upper()
    if "LONG" in s or "BULL" in s or "BUY" in s:
        return 1
    if "SHORT" in s or "BEAR" in s or "SELL" in s:
        return -1
    return 0


def compute_v3_sync(tra_dir: int, meta_dir: int) -> Dict[str, Any]:
    if tra_dir != 0 and tra_dir == meta_dir:
        is_b = tra_dir == 1
        return {
            "code": "AGREE_BUY" if is_b else "AGREE_SELL",
            "dir": int(tra_dir),
            "votes": 2,
            "badge": "✅ EGYEZÉS BUY" if is_b else "✅ EGYEZÉS SELL",
            "desc": "TRA-TCN MTF és Meta MTF SMC egy irányba mutat!",
        }
    if tra_dir != 0 and meta_dir != 0 and tra_dir != meta_dir:
        return {
            "code": "CONFLICT_VETO",
            "dir": 0,
            "votes": 0,
            "badge": "⚠️ KONFLIKTUS (VÉTÓ)",
            "desc": "TRA-TCN és Meta SMC ellentétes irányt jelez — kivárás!",
        }
    if tra_dir != 0 or meta_dir != 0:
        d = tra_dir if tra_dir != 0 else meta_dir
        who = "TRA-TCN" if tra_dir != 0 else "Meta SMC"
        return {
            "code": "PARTIAL",
            "dir": int(d),
            "votes": 1,
            "badge": "🟡 KIEGÉSZÍTŐ",
            "desc": f"Csak a(z) {who} aktív ({'BUY' if d == 1 else 'SELL'}), másik semleges.",
        }
    return {
        "code": "NEUTRAL",
        "dir": 0,
        "votes": 0,
        "badge": "⚪ SEMLEGES",
        "desc": "Mindkét oszlop kivár — nincs tiszta irány.",
    }


def compute_v3_coherence(
    hmm: Dict[str, Any],
    tra: Dict[str, Any],
    meta: Dict[str, Any],
    sync: Dict[str, Any],
    sr_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Egységes, ellentmondásmentes értelmezés mind a 3 fő oszlophoz és az alsó összegzéshez.
    Kizárja, hogy az egyik oszlop "Tökéletes belépés"-t mondjon, míg a másik "Vétó / Csapda"-t.
    """
    sr = dict(sr_data or {})
    hmm_reg = str(hmm.get("regime", "NEUTRAL") or "NEUTRAL").upper()
    hmm_lvl = str(hmm.get("level", "normal") or "normal").lower()
    rare_t = bool(hmm.get("rare_trans", False))
    is_int = bool(hmm.get("is_interrupted", False))
    is_bld = bool(hmm.get("is_building", False))
    is_dis = bool(hmm.get("is_dissolving", False))
    osc = _ff(hmm.get("score_osc"), 0.0)
    ent = _ff(hmm.get("entropy_norm"), 0.0)
    sm_pct = int(round(_ff(hmm.get("smoothness"), 1.0 - osc) * 100))

    sc = str(sync.get("code", "NEUTRAL") or "NEUTRAL")
    tra_dir = int(tra.get("dir_int", 0) or 0)
    meta_dir = int(meta.get("dir_int", 0) or 0)
    noise_pct = int(round(_ff(tra.get("avg_noise_pct"), 34.0)))
    near_res = bool(sr.get("near_res_warning", False))
    near_sup = bool(sr.get("near_sup_warning", False))
    d_res = _ff(sr.get("dist_to_res_atr"), 0.0)
    d_sup = _ff(sr.get("dist_to_sup_atr"), 0.0)

    hmm_critical = hmm_lvl == "critical" or rare_t or is_int
    hmm_chop = osc >= 0.60 or ent >= 0.70 or "FLAT" in hmm_reg
    noise_high = noise_pct >= 50

    if hmm_critical:
        cause = "ritka átmenet" if rare_t else ("megtört rezsim" if is_int else "kritikus HMM anomália")
        status = "HMM_ALARM"
        badge = "🚨 HMM RIASZTÁS (KIVÁRÁS)"
        col1_tactic = f"🚨 {cause.upper()} — új belépésnél fokozott óvatosság / kivárás!"
        col1_terrain = "<b style='color:#fca5a5;'>🔴 ÓVATOS / RIASZTÁS:</b> sokk vagy csapda gyanú"
        col2_note = f"⚠️ <b>HMM riasztás ({cause})!</b> A TRA-TCN jelet most csak óvatosan kezeld — kivárás."
        col3_note = f"⚠️ <b>HMM riasztás ({cause})!</b> Ne erőltesd az irányt, amíg a rezsim kisimul."
        bot_html = (
            f"<b style='color:#f87171;'>KIVÁRÁS / VÉDELEM:</b> A 6-HMM <b>{cause}</b> állapotot jelez "
            f"(Rángatás {osc*100:.0f}%, Simaság {sm_pct}%). "
            f"TRA-TCN: <b>{tra.get('agreement', '—')}</b> | Meta SMC: <b>{meta.get('agreement', '—')}</b> — "
            f"<i>kivárás a kép tisztulásáig!</i>"
        )
        bg, fg, brd = "#361216", "#fecaca", "#ef4444"
    elif sc == "CONFLICT_VETO":
        status = "CONFLICT_VETO"
        badge = "⚠️ KONFLIKTUS (VÉTÓ)"
        col1_tactic = "⚠️ TRA-TCN és Meta SMC ellentmondanak egymásnak — kivárás javasolt!"
        col1_terrain = "<b style='color:#fde047;'>🟡 VEGYES / KONFLIKTUS:</b> két fő motor ütközik"
        col2_note = f"⚠️ <b>Konfliktus (VÉTÓ):</b> TRA-TCN ({tra.get('direction', 'HOLD')}) ütközik a Meta SMC-vel ({meta.get('direction', 'HOLD')}) — kivárás!"
        col3_note = f"⚠️ <b>Konfliktus (VÉTÓ):</b> Meta SMC ({meta.get('direction', 'HOLD')}) ellentétes a TRA-TCN-nel ({tra.get('direction', 'HOLD')}) — kivárás!"
        bot_html = (
            f"<b style='color:#facc15;'>KONFLIKTUS (VÉTÓ) — KIVÁRÁS:</b> A TRA-TCN (<b>{tra.get('agreement', '—')}</b>) "
            f"és a Meta SMC (<b>{meta.get('agreement', '—')}</b>) ellentétes irányt mutat! "
            f"6-HMM: <b>{hmm_reg}</b> (Simaság {sm_pct}%). <i>Ne lépj be, amíg nem állnak egy irányba!</i>"
        )
        bg, fg, brd = "#3a1a1a", "#fde047", "#b36224"
    elif hmm_chop and sc in ("AGREE_BUY", "AGREE_SELL"):
        d_txt = "LONG" if sc == "AGREE_BUY" else "SHORT"
        status = "CHOP_CAUTION"
        badge = f"🟡 {d_txt} (RÁNGATÓS PIAC)"
        col1_tactic = f"🟡 Zajos/oldalazó piac (Rángatás {osc*100:.0f}%) — {d_txt} egyezésnél is gyors profit-eltevés!"
        col1_terrain = "<b style='color:#fcd34d;'>🟡 Sávos / Rángatós:</b> szűk célár, gyors eltevés"
        col2_note = f"🟡 <b>{d_txt} egyezés, de rángatós a HMM ({osc*100:.0f}%):</b> ne hagyd sokáig nyitva!"
        col3_note = f"🟡 <b>{d_txt} egyezés, de csapkodó HMM:</b> kisebb célár és gyors védelem javasolt."
        bot_html = (
            f"<b style='color:#fde047;'>ÓVATOS {d_txt} (CHOP / RÁNGATÁS):</b> TRA-TCN ({tra.get('agreement', '—')}) "
            f"és Meta SMC ({meta.get('agreement', '—')}) egyezik, de a 6-HMM rángatást/oldalazást jelez "
            f"(<b>{hmm_reg}</b>, Rángatás {osc*100:.0f}%). <i>Gyors profit-eltevés, kapkodás nélkül!</i>"
        )
        bg, fg, brd = "#2b2112", "#fde047", "#b36224"
    elif noise_high and sc in ("AGREE_BUY", "AGREE_SELL"):
        d_txt = "LONG" if sc == "AGREE_BUY" else "SHORT"
        status = "NOISE_CAUTION"
        badge = f"🟡 {d_txt} (MAGAS ZAJ)"
        col1_tactic = f"🟡 TRA-TCN zajszint magas (P_neut {noise_pct}%) — kivárás vagy nagyon óvatos {d_txt}."
        col1_terrain = "<b style='color:#fcd34d;'>🟡 Magas neurális zaj:</b> gyenge jel/zaj arány"
        col2_note = f"🟡 <b>Magas zaj (P_neut {noise_pct}%):</b> a {d_txt} egyezés gyengített, kivárás ajánlott."
        col3_note = f"🟡 <b>Magas TRA-TCN zaj ({noise_pct}%):</b> a Meta SMC {d_txt} megerősítésre vár."
        bot_html = (
            f"<b style='color:#fde047;'>MAGAS ZAJ ({noise_pct}%):</b> Bár a TRA-TCN és a Meta SMC egyezik ({d_txt}), "
            f"a P_neut zajszint magas. <i>Türelem vagy csökkentett kockázat!</i>"
        )
        bg, fg, brd = "#2b2112", "#fde047", "#b36224"
    elif sc == "AGREE_BUY":
        if near_res:
            status = "AGREE_BUY_WALL"
            badge = "⚠️ BUY — ELLENÁLLÁS KÖZEL"
            col1_tactic = f"🟡 Egyező LONG, de közel az ellenállás (+{d_res:.1f} ATR) — várd meg az áttörést!"
            col1_terrain = "<b style='color:#fcd34d;'>🟡 Fal közelében:</b> áttörésre/visszatesztre vár"
            col2_note = f"⚠️ <b>LONG egyezés ellenállásnál (+{d_res:.1f} ATR):</b> ne vedd bele a falba!"
            col3_note = f"⚠️ <b>LONG egyezés, de ellenállás fal közelében (+{d_res:.1f} ATR).</b>"
            bot_html = (
                f"<b style='color:#fde047;'>LONG EGYEZÉS ELLENÁLLÁSNÁL:</b> TRA-TCN ({tra.get('agreement', '—')}) "
                f"+ Meta SMC ({meta.get('agreement', '—')}) BUY, de az M15 ellenállás csak <b>+{d_res:.1f} ATR</b>-re van."
            )
            bg, fg, brd = "#2b2112", "#fde047", "#b36224"
        else:
            status = "AGREE_BUY"
            badge = "✅ EGYEZÉS BUY"
            phase = "felépülő" if is_bld else ("gyengülő" if is_dis else "stabil")
            col1_tactic = f"🟢 Összhangban a LONG irány — {hmm_reg} ({phase}), tiszta követés."
            col1_terrain = "<b style='color:#4ade80;'>🟢 Tiszta terep:</b> LONG irány támogatott"
            col2_note = f"✅ <b>Összhangban (BUY):</b> TRA-TCN és Meta SMC is felfelé mutat ({phase} HMM)."
            col3_note = "✅ <b>Összhangban (BUY):</b> Meta SMC megerősíti a TRA-TCN LONG irányát."
            bot_html = (
                f"<b style='color:#4ade80;'>EGYEZÉS BUY:</b> TRA-TCN (<b>{tra.get('agreement', '—')}</b>) "
                f"és Meta SMC (<b>{meta.get('agreement', '—')}</b>) egybehangzóan <b>LONG</b>! "
                f"6-HMM: <b>{hmm_reg}</b> (Simaság {sm_pct}%). <i>Kézi pozíció szent, gyors/csúszó védelem!</i>"
            )
            bg, fg, brd = "#14281b", "#86efac", "#389b5c"
    elif sc == "AGREE_SELL":
        if near_sup:
            status = "AGREE_SELL_WALL"
            badge = "⚠️ SELL — TÁMASZ KÖZEL"
            col1_tactic = f"🟡 Egyező SHORT, de közel a támasz (-{d_sup:.1f} ATR) — várd meg a letörést!"
            col1_terrain = "<b style='color:#fcd34d;'>🟡 Fal közelében:</b> letörésre/visszatesztre vár"
            col2_note = f"⚠️ <b>SHORT egyezés támasznál (-{d_sup:.1f} ATR):</b> ne add bele a támaszba!"
            col3_note = f"⚠️ <b>SHORT egyezés, de támasz fal közelében (-{d_sup:.1f} ATR).</b>"
            bot_html = (
                f"<b style='color:#fde047;'>SHORT EGYEZÉS TÁMASZNÁL:</b> TRA-TCN ({tra.get('agreement', '—')}) "
                f"+ Meta SMC ({meta.get('agreement', '—')}) SELL, de az M15 támasz csak <b>-{d_sup:.1f} ATR</b>-re van."
            )
            bg, fg, brd = "#2b2112", "#fde047", "#b36224"
        else:
            status = "AGREE_SELL"
            badge = "✅ EGYEZÉS SELL"
            phase = "felépülő" if is_bld else ("gyengülő" if is_dis else "stabil")
            col1_tactic = f"🔴 Összhangban a SHORT irány — {hmm_reg} ({phase}), tiszta követés."
            col1_terrain = "<b style='color:#f87171;'>🔴 Tiszta lejtmenet:</b> SHORT irány támogatott"
            col2_note = f"✅ <b>Összhangban (SELL):</b> TRA-TCN és Meta SMC is lefelé mutat ({phase} HMM)."
            col3_note = "✅ <b>Összhangban (SELL):</b> Meta SMC megerősíti a TRA-TCN SHORT irányát."
            bot_html = (
                f"<b style='color:#f87171;'>EGYEZÉS SELL:</b> TRA-TCN (<b>{tra.get('agreement', '—')}</b>) "
                f"és Meta SMC (<b>{meta.get('agreement', '—')}</b>) egybehangzóan <b>SHORT</b>! "
                f"6-HMM: <b>{hmm_reg}</b> (Simaság {sm_pct}%). <i>Kézi pozíció szent, gyors/csúszó védelem!</i>"
            )
            bg, fg, brd = "#2c1619", "#fca5a5", "#b84040"
    elif sc == "PARTIAL":
        who = "TRA-TCN" if tra_dir != 0 else "Meta SMC"
        d_txt = "LONG" if int(sync.get("dir", 0) or 0) > 0 else "SHORT"
        status = "PARTIAL"
        badge = f"🟡 RÉSZLEGES ({d_txt})"
        chop_sfx = " (Rángatós!)" if hmm_chop else ""
        col1_tactic = f"🟡 Csak a(z) {who} ad {d_txt} jelet{chop_sfx} — várd a másik megerősítését."
        col1_terrain = "<b style='color:#fcd34d;'>🟡 Félig megerősített:</b> csak az egyik oszlop aktív"
        col2_note = f"🟡 <b>Részleges jel:</b> {who} mond <b>{d_txt}</b>-ot — a másik oszlop még kivár."
        col3_note = f"🟡 <b>Részleges jel:</b> {who} mond <b>{d_txt}</b>-ot — teljes egyezésre várunk."
        bot_html = (
            f"<b style='color:#fde047;'>RÉSZLEGES {d_txt}:</b> Csak a(z) <b>{who}</b> aktív, a másik oszlop kivár. "
            f"6-HMM: <b>{hmm_reg}</b> (Simaság {sm_pct}%). <i>Óvatos méret vagy kivárás a 2/2 egyezésig.</i>"
        )
        bg, fg, brd = "#25292e", "#e2e8f0", "#475569"
    else:
        status = "NEUTRAL"
        badge = "⚪ SEMLEGES (KIVÁRÁS)"
        col1_tactic = "⚪ Stabil oldalazás / kivárás — nincs erős kétoldali jelzés."
        col1_terrain = "<b style='color:#94a3b8;'>⚪ Semleges terep:</b> kivárás ajánlott"
        col2_note = "⚪ <b>Semleges:</b> mindkét fő motor kivár — ne erőltesd a belépést."
        col3_note = "⚪ <b>Semleges:</b> várakozás a TRA-TCN és Meta SMC egyirányú jelzésére."
        bot_html = (
            f"<b style='color:#cbd5e1;'>SEMLEGES / KIVÁRÁS:</b> TRA-TCN (<b>{tra.get('agreement', '—')}</b>) "
            f"és Meta SMC (<b>{meta.get('agreement', '—')}</b>) is kivár. "
            f"6-HMM: <b>{hmm_reg}</b> (Simaság {sm_pct}%). <i>Tőke védelme, tiszta hullámra várunk.</i>"
        )
        bg, fg, brd = "#26292c", "#cbd5e1", "#4d545b"

    return {
        "status": status,
        "badge": badge,
        "col1_tactic": col1_tactic,
        "col1_terrain": col1_terrain,
        "col2_note": col2_note,
        "col3_note": col3_note,
        "bottom_html": bot_html,
        "bg": bg,
        "fg": fg,
        "brd": brd,
    }


def _short_meta_tag(raw_tags: str) -> str:
    """Shorten verbose Meta SMC tag strings so fixed-width UI columns never clip."""
    s = str(raw_tags or "")
    parts: List[str] = []
    if "ER:" in s:
        try:
            er_v = s.split("ER:")[1].split()[0].strip("|")
            parts.append(f"ER:{er_v}")
        except Exception:
            pass
    if "BOS:+1" in s or "Bull BOS" in s:
        parts.append("BOS↗")
    elif "BOS:-1" in s or "Bear BOS" in s:
        parts.append("BOS↘")
    return " ".join(parts) if parts else "SMC"


def _human_hmm_badge(regime_name: str) -> str:
    rn = str(regime_name or "NEUTRAL").upper()
    if "BULL" in rn:
        return "M-BULL" if "MILD" in rn else "BULL"
    if "BEAR" in rn:
        return "M-BEAR" if "MILD" in rn else "BEAR"
    if "FLAT" in rn:
        return "FLAT-U" if "UP" in rn else "FLAT-D"
    return rn[:6]


def _extract_hmm_dict(
    hmm_raw: Dict[str, Any],
    raw_hud: Dict[str, Any],
    horiz: Dict[str, Any],
    detector: Any = None,
    df_eval: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Build complete 6-state directional HMM dict: OHLC 6-state direction + live MT5 HUD physics/anomaly merge."""
    merged = dict(hmm_raw or {})
    hud = raw_hud or {}
    hud_post = hud.get("hmm_posterior")
    hud_ord = hud.get("hmm_state_order")
    hud_has_post6 = isinstance(hud_post, (list, tuple)) and len(hud_post) == 6
    hud_has_ord6 = isinstance(hud_ord, (list, tuple)) and len(hud_ord) == 6
    hud_state_low = str(hud.get("hmm_state_name", "") or "").lower()
    hud_is_vol3 = (not (hud_has_post6 and hud_has_ord6)) and (
        hud_state_low in ("calm", "active", "shock")
        or (isinstance(hud_post, (list, tuple)) and len(hud_post) == 3)
    )

    reg_s = str(merged.get("regime", "") or "").lower()
    sid_raw = int(merged.get("state_id", -1) if merged.get("state_id") is not None else -1)
    need_dir6_det = (
        (not (hud_has_post6 and hud_has_ord6))
        and detector is not None
        and df_eval is not None
        and len(df_eval) >= 20
        and (
            reg_s in ("", "missing_features", "neutral", "insufficient_data", "calm", "active", "shock")
            or sid_raw < 0
            or len(merged.get("posterior") or []) != 6
            or hud_is_vol3
        )
    )
    if need_dir6_det:
        try:
            det_res = detector.detect(df_eval)
            if isinstance(det_res, dict) and int(det_res.get("hmm_state", -1)) >= 0:
                merged.update({
                    "regime": str(det_res.get("hmm_state_name", "neutral")),
                    "state_id": int(det_res.get("hmm_state", 0)),
                    "confidence": float(det_res.get("state_confidence", 0.5)),
                    "logl": float(det_res.get("log_likelihood", -200.0)),
                    "score": float(det_res.get("anomaly_score", 0.0)),
                    "level": str(det_res.get("anomaly_level", "normal")),
                    "type": str(det_res.get("anomaly_type", "none")),
                    "score_ll": float(det_res.get("score_ll", 0.0)),
                    "score_trans": float(det_res.get("score_trans", 0.0)),
                    "score_osc": float(det_res.get("score_osc", 0.0)),
                    "transition_prob": float(det_res.get("transition_prob", 0.80)),
                    "entropy_norm": float(det_res.get("entropy_norm", 0.0)),
                    "kl": float(det_res.get("kl_stationary", 0.0)),
                    "surprise": float(det_res.get("bayesian_surprise", 0.0)),
                    "dq_speed": float(det_res.get("dq_speed", 0.0)),
                    "rare_trans": bool(det_res.get("rare_transition", False)),
                    "is_building": bool(det_res.get("is_building", False)),
                    "is_dissolving": bool(det_res.get("is_dissolving", False)),
                    "is_interrupted": bool(det_res.get("is_interrupted", False)),
                    "r1": float(det_res.get("expected_return_1", 0.0)),
                    "duration": float(det_res.get("expected_duration", 0.0)),
                    "trend_str": float(det_res.get("trend_strength", 0.0)),
                    "vol": float(det_res.get("state_volatility", 0.0)),
                    "posterior": list(det_res.get("posterior_gamma") or []),
                    "state_order": list(getattr(detector, "state_order", [5, 0, 3, 2, 4, 1])),
                    "s_critical": float(det_res.get("s_critical", 1.08)),
                    "kl_critical": float(det_res.get("kl_critical", 2.67)),
                    "h_warning": float(det_res.get("h_warning", 0.70)),
                })
        except Exception:
            pass

    has_real_dir6 = (
        len(merged.get("posterior") or []) == 6
        and len(merged.get("state_order") or []) == 6
        and str(merged.get("regime", "") or "").upper()
        not in ("", "CALM", "ACTIVE", "SHOCK", "NEUTRAL", "MISSING_FEATURES", "INSUFFICIENT_DATA")
    )

    # Merge live MT5 HUD HMM fields (when live feed is 3-state vol-only calm/active/shock,
    # NEVER overwrite the 6-state directional Bear..Bull regime/state_id/confidence/r1/trend_str!)
    hud_dir_keys = {"regime", "state_id", "confidence", "r1", "trend_str"}
    hud_map = (
        ("hmm_state_name", "regime"),
        ("hmm_state", "state_id"),
        ("hmm_score", "score"),
        ("hmm_score_osc", "score_osc"),
        ("hmm_score_ll", "score_ll"),
        ("hmm_score_trans", "score_trans"),
        ("hmm_transition_prob", "transition_prob"),
        ("hmm_surprise", "surprise"),
        ("hmm_kl", "kl"),
        ("hmm_entropy_norm", "entropy_norm"),
        ("hmm_dq_speed", "dq_speed"),
        ("hmm_rare_trans", "rare_trans"),
        ("hmm_ll", "logl"),
        ("hmm_duration", "duration"),
        ("hmm_ret_1", "r1"),
        ("hmm_vol", "vol"),
        ("hmm_trend_str", "trend_str"),
        ("hmm_level", "level"),
        ("hmm_type", "type"),
        ("hmm_is_building", "is_building"),
        ("hmm_is_dissolving", "is_dissolving"),
        ("hmm_is_interrupted", "is_interrupted"),
        ("hmm_confidence", "confidence"),
        ("hmm_s_warning", "s_warning"),
        ("hmm_s_critical", "s_critical"),
        ("hmm_kl_warning", "kl_warning"),
        ("hmm_kl_critical", "kl_critical"),
        ("hmm_h_warning", "h_warning"),
        ("hmm_anomaly_warning", "anomaly_warning"),
        ("hmm_anomaly_critical", "anomaly_critical"),
        ("hmm_w_ll", "w_ll"),
        ("hmm_w_trans", "w_trans"),
        ("hmm_w_osc", "w_osc"),
        ("hmm_alt_name", "alt_name"),
        ("hmm_alt_prob", "alt_prob"),
    )
    for hk, mk in hud_map:
        if hud_is_vol3 and has_real_dir6 and mk in hud_dir_keys:
            continue
        if hk in hud and hud[hk] is not None:
            merged[mk] = hud[hk]
    if ("hmm_entropy_norm" not in hud or hud["hmm_entropy_norm"] is None) and hud.get("hmm_entropy") is not None:
        merged["entropy_norm"] = hud["hmm_entropy"]

    vol3_regime = hud_state_low.upper() if (hud_is_vol3 and hud_state_low) else ""
    hud_has_hmm = (hud.get("hmm_state_name") is not None) or isinstance(hud_post, (list, tuple))

    reg_upper = str(merged.get("regime", "neutral") or "neutral").upper()
    s_id = int(_ff(merged.get("state_id"), 2))
    h_conf = float(np.clip(_ff(merged.get("confidence"), 0.5), 0.0, 1.0))

    if hud_has_post6 and hud_has_ord6:
        post_raw = [_ff(x, 1.0 / 6.0) for x in hud_post]
        ptot = sum(post_raw) or 1.0
        post = [x / ptot for x in post_raw]
        s_ord = list(hud_ord)
        so = s_ord
        p_s_hmm = float(np.clip(post[so[0]] + post[so[1]] + 0.35 * post[so[2]], 0.04, 0.96))
        p_l_hmm = float(np.clip(post[so[5]] + post[so[4]] + 0.35 * post[so[3]], 0.04, 0.96))
    elif has_real_dir6:
        post_raw = [_ff(x, 1.0 / 6.0) for x in (merged.get("posterior") or [])]
        ptot = sum(post_raw) or 1.0
        post = [x / ptot for x in post_raw]
        s_ord = list(merged.get("state_order") or [5, 0, 3, 2, 4, 1])
        if len(s_ord) != 6:
            s_ord = [5, 0, 3, 2, 4, 1]
        so = s_ord
        p_s_hmm = float(np.clip(post[so[0]] + post[so[1]] + 0.35 * post[so[2]], 0.04, 0.96))
        p_l_hmm = float(np.clip(post[so[5]] + post[so[4]] + 0.35 * post[so[3]], 0.04, 0.96))
    elif hud_has_hmm:
        # Fallback when 3-state vol-only HMM (calm/active/shock) arrives before any 6-state eval:
        # place neutral weight on Flat-/Flat+ — NEVER map 0/1/2 onto Bear/M-Bear!
        s_ord = list(merged.get("state_order") or [5, 0, 3, 2, 4, 1])
        if len(s_ord) != 6:
            s_ord = [5, 0, 3, 2, 4, 1]
        if reg_upper in ("CALM", "ACTIVE", "SHOCK"):
            post = [0.05] * 6
            post[s_ord[2]] = 0.40
            post[s_ord[3]] = 0.40
            s_id = int(s_ord[3])
            p_l_hmm = 0.33
            p_s_hmm = 0.33
        elif 0 <= s_id < 6:
            peak = max(0.40, h_conf)
            rem = (1.0 - peak) / 5.0
            post = [rem] * 6
            post[s_id] = peak
            p_l_hmm = h_conf if "BULL" in reg_upper else (0.20 if "BEAR" in reg_upper else 0.33)
            p_s_hmm = h_conf if "BEAR" in reg_upper else (0.20 if "BULL" in reg_upper else 0.33)
        else:
            post = [1.0 / 6.0] * 6
            p_l_hmm = 0.33
            p_s_hmm = 0.33
    else:
        # Standalone fallback (raw_hud={}) — use 6-state OHLC detector posterior
        post_raw = [_ff(x, 1.0 / 6.0) for x in (merged.get("posterior") or [])]
        if len(post_raw) != 6 or sum(post_raw) <= 0.0:
            sid_f = s_id if 0 <= s_id < 6 else 2
            cf = float(np.clip(h_conf, 0.25, 0.90))
            post_raw = [(1.0 - cf) / 5.0] * 6
            post_raw[sid_f] = cf
        ptot = sum(post_raw)
        post = [x / ptot for x in post_raw]
        s_ord = list(merged.get("state_order") or [5, 0, 3, 2, 4, 1])
        if len(s_ord) != 6:
            s_ord = [5, 0, 3, 2, 4, 1]
        so = s_ord
        p_s_hmm = float(np.clip(post[so[0]] + post[so[1]] + 0.35 * post[so[2]], 0.04, 0.96))
        p_l_hmm = float(np.clip(post[so[5]] + post[so[4]] + 0.35 * post[so[3]], 0.04, 0.96))

    s_id = s_id if 0 <= s_id < 6 else 2
    osc_score = float(np.clip(_ff(merged.get("score_osc"), 0.0), 0.0, 1.0))

    horiz_rows: List[Dict[str, Any]] = []
    for hk, lbl, ex in (
        ("5m", "5m Mrk", "T+5m"),
        ("10m", "10m Mrk", "T+10m"),
        ("15m", "15m Mrk", "T+15m"),
    ):
        hd = dict(horiz.get(hk) or {})
        pl = float(np.clip(_ff(hd.get("p_long"), 0.33), 0.0, 1.0))
        ps = float(np.clip(_ff(hd.get("p_short"), 0.33), 0.0, 1.0))
        rec = str(hd.get("recommendation", "CHOP") or "CHOP").upper()
        sig = "LONG" if "LONG" in rec or "BULL" in rec else ("SHORT" if "SHORT" in rec or "BEAR" in rec else "HOLD")
        horiz_rows.append({"name": lbl, "signal": sig, "p_long": pl, "p_short": ps, "extra": ex})

    tr_prob = float(np.clip(_ff(merged.get("transition_prob"), 0.90), 0.0, 1.0))
    return {
        "regime": reg_upper,
        "vol3_regime": vol3_regime,
        "badge_regime": _human_hmm_badge(reg_upper),
        "state_id": s_id,
        "state_order": s_ord,
        "posterior": post,
        "p_long_main": p_l_hmm,
        "p_short_main": p_s_hmm,
        "score": float(np.clip(_ff(merged.get("score"), 0.0), 0.0, 1.0)),
        "score_ll": float(np.clip(_ff(merged.get("score_ll"), 0.0), 0.0, 1.0)),
        "score_trans": float(np.clip(_ff(merged.get("score_trans"), 0.0), 0.0, 1.0)),
        "transition_prob": tr_prob,
        "score_osc": osc_score,
        "smoothness": float(np.clip(1.0 - osc_score, 0.0, 1.0)),
        "surprise": float(max(0.0, _ff(merged.get("surprise"), 0.0))),
        "kl": float(max(0.0, _ff(merged.get("kl"), 0.0))),
        "entropy_norm": float(np.clip(_ff(merged.get("entropy_norm"), 0.0), 0.0, 1.0)),
        "dq_speed": float(_ff(merged.get("dq_speed"), 0.0)),
        "rare_trans": bool(merged.get("rare_trans", False)),
        "level": str(merged.get("level", "normal") or "normal"),
        "type": str(merged.get("type", "none") or "none"),
        "is_building": bool(merged.get("is_building", False)),
        "is_dissolving": bool(merged.get("is_dissolving", False)),
        "is_interrupted": bool(merged.get("is_interrupted", False)),
        "r1": _ff(merged.get("r1"), 0.0),
        "duration": _ff(merged.get("duration"), 0.0),
        "trend_str": _ff(merged.get("trend_str"), 0.0),
        "vol": _ff(merged.get("vol"), 0.0),
        "logl": _ff(merged.get("logl"), -200.0),
        "confidence": h_conf,
        "w_ll": _ff(merged.get("w_ll"), 0.35),
        "w_trans": _ff(merged.get("w_trans"), 0.30),
        "w_osc": _ff(merged.get("w_osc"), 0.35),
        "s_warning": _ff(merged.get("s_warning"), 0.54),
        "s_critical": _ff(merged.get("s_critical"), 1.08),
        "kl_warning": _ff(merged.get("kl_warning"), 1.78),
        "kl_critical": _ff(merged.get("kl_critical"), 2.67),
        "h_warning": _ff(merged.get("h_warning"), 0.70),
        "anomaly_warning": _ff(merged.get("anomaly_warning"), 0.30),
        "anomaly_critical": _ff(merged.get("anomaly_critical"), 0.60),
        "alt_name": str(merged.get("alt_name", "---") or "---"),
        "alt_prob": float(np.clip(_ff(merged.get("alt_prob"), 0.0), 0.0, 1.0)),
        "horizons": horiz_rows,
    }


# ---------------------------------------------------------------------------
# Fast Causal V3 Reaction Compasses (EMA3/EMA8 + Impulse + ER>=0.15 Chop Gate)
# ---------------------------------------------------------------------------
def _ema_last(arr: np.ndarray, alpha: float) -> float:
    val = float(arr[0])
    om = 1.0 - alpha
    for x in arr[1:]:
        val = alpha * float(x) + om * val
    return val


def _fast_v3_compass_arrays(h: np.ndarray, l: np.ndarray, c: np.ndarray) -> Dict[str, Any]:
    """Strictly causal pure-NumPy fast reaction compass (EMA3/EMA8 + impulse + ER>=0.15 chop gate)."""
    if len(c) < 15:
        return {"dir": 0, "er": 0.0, "ret_atr": 0.0, "impulse": False, "label": "—"}
    prev_c = np.empty_like(c)
    prev_c[0] = c[0]
    prev_c[1:] = c[:-1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr = _ema_last(tr, 1.0 / 14.0)
    e3 = _ema_last(c, 2.0 / 4.0)
    e8 = _ema_last(c, 2.0 / 9.0)
    ret1 = (float(c[-1]) - float(c[-2])) / max(atr, 1e-6)
    win = c[-9:]
    net = abs(float(win[-1]) - float(win[0]))
    path = float(np.abs(np.diff(win)).sum())
    er = net / max(path, 1e-6)

    strong_bull_imp = (ret1 >= 0.85) and (float(c[-1]) > e3)
    strong_bear_imp = (ret1 <= -0.85) and (float(c[-1]) < e3)
    trend_bull = (float(c[-1]) > e3) and (e3 > e8) and (ret1 > -0.35) and (er >= 0.15)
    trend_bear = (float(c[-1]) < e3) and (e3 < e8) and (ret1 < 0.35) and (er >= 0.15)

    if (trend_bull or strong_bull_imp) and (not strong_bear_imp):
        d = 1
    elif (trend_bear or strong_bear_imp) and (not strong_bull_imp):
        d = -1
    else:
        d = 0
    is_imp = bool((d == 1 and strong_bull_imp and not trend_bull) or (d == -1 and strong_bear_imp and not trend_bear))
    lbl = "UP" if d == 1 else ("DN" if d == -1 else "FLAT")
    return {
        "dir": d,
        "er": round(er, 3),
        "ret_atr": round(ret1, 3),
        "impulse": is_imp,
        "label": lbl,
    }


def _fast_v3_compass_bias(df_tf: pd.DataFrame) -> Dict[str, Any]:
    """Strictly causal fast reaction compass (EMA3/EMA8 + intra-bar impulse + ER>=0.15 chop gate)."""
    if df_tf is None or len(df_tf) < 15:
        return {"dir": 0, "er": 0.0, "ret_atr": 0.0, "impulse": False, "label": "—"}
    return _fast_v3_compass_arrays(
        df_tf["high"].to_numpy(dtype=np.float64),
        df_tf["low"].to_numpy(dtype=np.float64),
        df_tf["close"].to_numpy(dtype=np.float64),
    )


def _agg_hlc_numpy(ts: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, bar_sec: int, max_bars: int = 300):
    bucket = (ts // int(bar_sec)) * int(bar_sec)
    ch = np.flatnonzero(np.diff(bucket) != 0) + 1
    starts = np.concatenate(([0], ch))
    ends = np.concatenate((ch, [len(ts)]))
    hh = np.maximum.reduceat(h, starts)[-max_bars:]
    ll = np.minimum.reduceat(l, starts)[-max_bars:]
    cc = c[ends - 1][-max_bars:]
    return hh, ll, cc


def _v3_compass_row(name: str, bias: Dict[str, Any]) -> Dict[str, Any]:
    d = int(bias.get("dir", 0))
    er = float(bias.get("er", 0.0))
    ret1 = float(bias.get("ret_atr", 0.0))
    is_imp = bool(bias.get("impulse", False))
    if d == 0:
        return {
            "name": name,
            "signal": "HOLD",
            "dir": 0,
            "p_long": 0.50,
            "p_short": 0.50,
            "er": er,
            "ret_atr": ret1,
            "impulse": False,
            "label": "FLAT",
            "tag": f"CHOP:{er:.2f}" if er < 0.15 else f"ER:{er:.2f}",
        }
    strength = max(er, min(1.0, abs(ret1) / 1.5))
    mag = float(np.clip(0.08 + 0.32 * strength, 0.08, 0.40))
    p_l = 0.5 + d * mag
    p_s = 0.5 - d * mag
    return {
        "name": name,
        "signal": "LONG" if d == 1 else "SHORT",
        "dir": d,
        "p_long": p_l,
        "p_short": p_s,
        "er": er,
        "ret_atr": ret1,
        "impulse": is_imp,
        "label": "UP" if d == 1 else "DN",
        "tag": f"⚡{ret1:+.1f}A" if is_imp else f"ER:{er:.2f}",
    }


def _compute_v3_compass_rows(
    df_m1_closed: pd.DataFrame,
    cur_m1_live: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """Build strictly causal 1p/2p/3p/5p fast reaction compass rows in <1ms (pure NumPy)."""
    if df_m1_closed is None or len(df_m1_closed) < 15:
        return [
            _v3_compass_row(nm, {"dir": 0, "er": 0.0, "ret_atr": 0.0, "impulse": False})
            for nm in ("1p Mikro", "2p Gyors", "3p Swing⭐", "5p Trend⭐")
        ]
    tail = df_m1_closed.iloc[-600:]
    ts = tail["ts"].to_numpy(dtype=np.int64)
    h = tail["high"].to_numpy(dtype=np.float64)
    l = tail["low"].to_numpy(dtype=np.float64)
    c = tail["close"].to_numpy(dtype=np.float64)
    if cur_m1_live is not None and len(ts) > 0:
        cts_c = int(cur_m1_live.get("ts", 0) or 0)
        lh = float(cur_m1_live["high"])
        ll = float(cur_m1_live["low"])
        lc = float(cur_m1_live["close"])
        if cts_c > int(ts[-1]):
            ts = np.append(ts, cts_c)
            h = np.append(h, lh)
            l = np.append(l, ll)
            c = np.append(c, lc)
        elif cts_c == int(ts[-1]):
            h = h.copy()
            l = l.copy()
            c = c.copy()
            if lh > h[-1]:
                h[-1] = lh
            if ll < l[-1]:
                l[-1] = ll
            c[-1] = lc
    b2_h, b2_l, b2_c = _agg_hlc_numpy(ts, h, l, c, 120, max_bars=300)
    b3_h, b3_l, b3_c = _agg_hlc_numpy(ts, h, l, c, 180, max_bars=300)
    b5_h, b5_l, b5_c = _agg_hlc_numpy(ts, h, l, c, 300, max_bars=300)
    return [
        _v3_compass_row("1p Mikro", _fast_v3_compass_arrays(h[-120:], l[-120:], c[-120:])),
        _v3_compass_row("2p Gyors", _fast_v3_compass_arrays(b2_h, b2_l, b2_c)),
        _v3_compass_row("3p Swing⭐", _fast_v3_compass_arrays(b3_h, b3_l, b3_c)),
        _v3_compass_row("5p Trend⭐", _fast_v3_compass_arrays(b5_h, b5_l, b5_c)),
    ]


# ---------------------------------------------------------------------------
# Pure Testable Engine Backend (Reuses ScalperAdvisor — 6-HMM, TRA-TCN, Meta SMC)
# ---------------------------------------------------------------------------
class RadarV3Engine:
    """Causal V3 Hybrid Radar Engine wrapping legacy 6-HMM + TRA-TCN MTF + Meta MTF SMC."""

    def __init__(self, symbol: str = "BTCUSD") -> None:
        self.symbol = str(symbol or "BTCUSD").upper()
        self.advisor = ScalperAdvisor(AdvisorConfig(symbol=self.symbol))

    def evaluate_snapshot(
        self,
        df_m1_closed: pd.DataFrame,
        cur_m1_live: Optional[Dict[str, float]] = None,
        spread_usd: float = 5.0,
        raw_hud: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        df_eval = _df_m1_to_advisor_df(df_m1_closed, cur_m1_live=cur_m1_live, tail_n=1500)
        if len(df_eval) < 120:
            return {"ready": False, "latency_ms": 0.0}

        hud = dict(raw_hud or {})
        res = self.advisor.evaluate_bar(
            bars_df=df_eval,
            current_spread_pts=float(spread_usd),
            in_news_blackout=False,
            mt5_hud_data=hud,
        )
        cur_px = _ff(res.get("current_price"), float(df_eval["close"].iloc[-1]))

        # 1. 6-State HMM + 6 Informative Physics / Anomaly Bars (with OHLC detector fallback + live HUD merge)
        hmm_det = getattr(getattr(self.advisor, "regime_tracker", None), "detector", None)
        hmm_out = _extract_hmm_dict(
            hmm_raw=dict(res.get("hmm_regime") or {}),
            raw_hud=hud,
            horiz=dict(res.get("horizons") or {}),
            detector=hmm_det,
            df_eval=df_eval,
        )

        # 2. Legacy TRA-TCN MTF (L1: 32% BTC Candle weight) — full V1 per-TF metadata
        tra_raw = dict(res.get("tra_tcn_mtf") or {})
        tra_tfs = dict(tra_raw.get("timeframes") or {})
        tra_rows: List[Dict[str, Any]] = []
        for tk, disp, tip in TRA_TF_SPECS:
            td = dict(tra_tfs.get(tk) or {})
            pf = _ff(td.get("oos_pf"), 1.0)
            tra_rows.append({
                "tf": tk,
                "name": disp,
                "tip": tip,
                "signal": str(td.get("signal", "HOLD") or "HOLD").upper(),
                "p_long": float(np.clip(_ff(td.get("p_long"), 0.33), 0.0, 1.0)),
                "p_short": float(np.clip(_ff(td.get("p_short"), 0.33), 0.0, 1.0)),
                "p_neutral": float(np.clip(_ff(td.get("p_neutral"), 0.34), 0.0, 1.0)),
                "extra": f"PF:{pf:.2f}x",
                "oos_pf": pf,
                "threshold": _ff(td.get("threshold"), 0.36),
                "pt_price": _ff(td.get("pt_price"), 0.0),
                "sl_price": _ff(td.get("sl_price"), 0.0),
                "atr": _ff(td.get("atr"), 0.0),
                "top_router_state": str(td.get("top_router_state", "FastTrend (25%)") or "FastTrend (25%)"),
                "router_weights": dict(td.get("router_weights") or {}),
            })
        tra_conf = dict(tra_raw.get("confluence") or {})
        tra_dir = _dir_from_label(tra_conf.get("direction") or tra_raw.get("consensus"))
        tra_lv = sum(1 for r in tra_rows if "LONG" in r["signal"])
        tra_sv = sum(1 for r in tra_rows if "SHORT" in r["signal"])
        tra_hv = max(0, len(tra_rows) - tra_lv - tra_sv)
        avg_noise_pct = float(np.mean([r["p_neutral"] for r in tra_rows]) * 100.0) if tra_rows else 34.0
        tra_ag = str(tra_conf.get("agreement") or "")
        if not tra_ag or "DISABLED" in tra_ag.upper():
            tra_ag = str(tra_raw.get("status", "") if "DISABLED" in str(tra_raw.get("status", "")).upper() else f"{tra_lv}L | {tra_sv}S | {tra_hv}H")
        tra_out = {
            "status": str(tra_raw.get("status", "OK") or "OK"),
            "rows": tra_rows,
            "direction": str(tra_conf.get("direction", tra_raw.get("consensus", "HOLD")) or "HOLD"),
            "dir_int": tra_dir,
            "score": int(_ff(tra_conf.get("score"), 0)),
            "badge": str(tra_conf.get("badge", "⚪ SEMLEGES") or "⚪ SEMLEGES"),
            "agreement": tra_ag,
            "long_votes": tra_lv,
            "short_votes": tra_sv,
            "hold_votes": tra_hv,
            "avg_noise_pct": round(avg_noise_pct, 1),
            "p_long_w": float(np.clip(_ff(tra_conf.get("p_long_weighted"), np.mean([r["p_long"] for r in tra_rows])), 0.0, 1.0)),
            "p_short_w": float(np.clip(_ff(tra_conf.get("p_short_weighted"), np.mean([r["p_short"] for r in tra_rows])), 0.0, 1.0)),
        }

        # 3. Kompakt Meta MTF SMC Kontraszt (1m 60p -> 15m 12ó⭐)
        cp_raw = dict(res.get("chart_predictor_mtf") or {})
        cp_tfs = dict(cp_raw.get("timeframes") or {})
        meta_rows: List[Dict[str, Any]] = []
        for tk, disp, tip in META_TF_SPECS:
            cd = dict(cp_tfs.get(tk) or {})
            meta_rows.append({
                "tf": tk,
                "name": disp,
                "tip": tip,
                "signal": str(cd.get("signal", "HOLD") or "HOLD").upper(),
                "p_long": float(np.clip(_ff(cd.get("p_long"), 0.33), 0.0, 1.0)),
                "p_short": float(np.clip(_ff(cd.get("p_short"), 0.33), 0.0, 1.0)),
                "p_neutral": float(np.clip(_ff(cd.get("p_neutral"), 0.34), 0.0, 1.0)),
                "extra": _short_meta_tag(cd.get("tags", "")),
                "raw_tags": str(cd.get("tags", "") or ""),
            })
        cp_conf = dict(cp_raw.get("confluence") or {})
        meta_dir = _dir_from_label(cp_conf.get("direction"))
        meta_lv = sum(1 for r in meta_rows if "LONG" in r["signal"])
        meta_sv = sum(1 for r in meta_rows if "SHORT" in r["signal"])
        meta_hv = max(0, len(meta_rows) - meta_lv - meta_sv)
        meta_out = {
            "rows": meta_rows,
            "direction": str(cp_conf.get("direction", "HOLD") or "HOLD"),
            "dir_int": meta_dir,
            "score": int(_ff(cp_conf.get("score"), 0)),
            "badge": str(cp_conf.get("badge", "⚪ SEMLEGES") or "⚪ SEMLEGES"),
            "agreement": str(cp_conf.get("agreement", f"{meta_lv}L | {meta_sv}S | {meta_hv}H")),
            "long_votes": meta_lv,
            "short_votes": meta_sv,
            "hold_votes": meta_hv,
            "p_long_w": float(np.clip(_ff(cp_conf.get("p_long_weighted"), np.mean([r["p_long"] for r in meta_rows])), 0.0, 1.0)),
            "p_short_w": float(np.clip(_ff(cp_conf.get("p_short_weighted"), np.mean([r["p_short"] for r in meta_rows])), 0.0, 1.0)),
            "smc_context": str(cp_conf.get("smc_context", "SMC") or "SMC"),
            "latency_ms": round(_ff(cp_raw.get("latency_ms"), 0.0), 1),
            "brief_html": str(cp_raw.get("brief_html", "") or ""),
        }

        # 4. Fast V3 Reaction Compasses (1p/2p/3p/5p) — strictly causal EMA3/8 + impulse + ER>=0.15
        compass_rows = _compute_v3_compass_rows(df_m1_closed, cur_m1_live)

        sr_data = dict(res.get("causal_sr") or {})
        sync = compute_v3_sync(tra_dir, meta_dir)
        coherence = compute_v3_coherence(hmm_out, tra_out, meta_out, sync, sr_data=sr_data)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ready": True,
            "symbol": self.symbol,
            "latency_ms": round(lat_ms, 1),
            "price": cur_px,
            "spread_usd": float(spread_usd),
            "causal_sr": sr_data,
            "hmm": hmm_out,
            "compass": compass_rows,
            "tra_tcn": tra_out,
            "meta_smc": meta_out,
            "sync": sync,
            "coherence": coherence,
        }


# ---------------------------------------------------------------------------
# V3 Bridge Publisher -> Running Parancsnok (smc_live_trader) & Szárnysegéd
# ---------------------------------------------------------------------------
def build_v3_bridge_payloads(
    res: Dict[str, Any],
    symbol: str = "BTCUSD",
    now_ts: Optional[float] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if not res or not res.get("ready"):
        raise ValueError("V3 Radar snapshot is not ready")
    ts = float(now_ts if now_ts is not None else time.time())
    sym = "BTCUSD" if "BTC" in str(symbol or "").upper() else str(symbol or "BTCUSD").upper()

    hmm = res.get("hmm") or {}
    tra = res.get("tra_tcn") or {}
    meta = res.get("meta_smc") or {}
    sync = res.get("sync") or {}

    pl_w = float(np.clip(_ff(tra.get("p_long_w"), 0.33), 0.0, 1.0))
    ps_w = float(np.clip(_ff(tra.get("p_short_w"), 0.33), 0.0, 1.0))
    tot = pl_w + ps_w
    if tot > 1.0:
        pl_w /= tot
        ps_w /= tot
    p_long = round(pl_w, 4)
    p_short = round(ps_w, 4)
    p_noise_r = round(max(0.0, 1.0 - p_long - p_short), 4)
    p_long_raw = round(pl_w / max(1e-6, pl_w + ps_w), 4) if (pl_w + ps_w) > 1e-6 else 0.5

    sync_code = str(sync.get("code", "NEUTRAL") or "NEUTRAL")
    tra_dir = int(tra.get("dir_int", 0) or 0)
    meta_dir = int(meta.get("dir_int", 0) or 0)
    lv, sv, hv = int(tra.get("long_votes", 0)), int(tra.get("short_votes", 0)), int(tra.get("hold_votes", 0))

    if sync_code == "CONFLICT_VETO":
        tcn_cons = "HOLD / CONFLICT"
    elif sync_code == "AGREE_BUY":
        tcn_cons = "STRONG LONG"
    elif sync_code == "AGREE_SELL":
        tcn_cons = "STRONG SHORT"
    elif tra_dir == 1:
        tcn_cons = "SCALP FLOW LONG"
    elif tra_dir == -1:
        tcn_cons = "SCALP FLOW SHORT"
    else:
        tcn_cons = "HOLD / NEUTRAL"

    tra_payload: Dict[str, Any] = {
        "sym": sym,
        "ts": round(ts, 3),
        "status": "OK",
        "source": "academy_tcn_v3",
        "model_engine": V3_MODEL_ENGINE,
        "consensus": tcn_cons,
        "agreement": f"{lv}L | {sv}S | {hv}H",
        "p_long": p_long,
        "p_short": p_short,
        "p_noise": p_noise_r,
        "p_long_raw": p_long_raw,
        "mfe5_pts": 80.0,
        "mfe10_pts": 130.0,
        "curve_text": f"V3 TRA-TCN ({tra.get('agreement', '—')}) | Meta SMC ({meta.get('agreement', '—')})",
    }

    smc_bias = "BULLISH" if meta_dir == 1 else ("BEARISH" if meta_dir == -1 else "NEUTRAL")
    ml_sum = max(1e-6, _ff(meta.get("p_long_w"), 0.33) + _ff(meta.get("p_short_w"), 0.33))
    meta_edge = abs(_ff(meta.get("p_long_w"), 0.33) - _ff(meta.get("p_short_w"), 0.33)) / ml_sum
    meta_conf = round(float(np.clip(52.0 + 38.0 * meta_edge, 50.0, 94.0)), 1)
    polars_pred: Dict[str, Any] = {
        "signal": "LONG" if meta_dir == 1 else ("SHORT" if meta_dir == -1 else "WAIT"),
        "confidence": meta_conf if meta_dir != 0 else 50.0,
        "source": "radar_v3_meta_mtf_smc",
    }

    price = _ff(res.get("price"), 0.0)
    if sync_code == "AGREE_BUY":
        state_pred = {"direction": "LONG", "probability": int(round(np.clip(72 + 18 * meta_edge, 72, 92))), "target_price": round(price + 110.0, 2), "source": V3_MODEL_ENGINE}
        c3_code, c3_dir, c3_votes, c3_badge = "AGREE_2OF3_BUY", 1, 2, "✅ V3 EGYEZÉS BUY"
    elif sync_code == "AGREE_SELL":
        state_pred = {"direction": "SHORT", "probability": int(round(np.clip(72 + 18 * meta_edge, 72, 92))), "target_price": round(price - 110.0, 2), "source": V3_MODEL_ENGINE}
        c3_code, c3_dir, c3_votes, c3_badge = "AGREE_2OF3_SELL", -1, 2, "✅ V3 EGYEZÉS SELL"
    elif sync_code == "CONFLICT_VETO":
        state_pred = {"direction": "WAIT", "probability": 50, "target_price": 0.0, "source": V3_MODEL_ENGINE}
        c3_code, c3_dir, c3_votes, c3_badge = "CONFLICT_VETO", 0, 0, "⚠️ KONFLIKTUS (VÉTÓ)"
    elif sync_code == "PARTIAL":
        pd_int = int(sync.get("dir", 0) or 0)
        state_pred = {"direction": "LONG" if pd_int == 1 else "SHORT", "probability": 60, "target_price": round(price + 75.0 * pd_int, 2), "source": V3_MODEL_ENGINE}
        c3_code, c3_dir, c3_votes, c3_badge = "PARTIAL", pd_int, 1, "🟡 V3 RÉSZLEGES"
    else:
        state_pred = {"direction": "WAIT", "probability": 50, "target_price": 0.0, "source": V3_MODEL_ENGINE}
        c3_code, c3_dir, c3_votes, c3_badge = "NEUTRAL", 0, 0, "⚪ V3 SEMLEGES"

    hmm_score = float(np.clip(_ff(hmm.get("score"), 0.0), 0.0, 1.0))
    hmm_osc = float(np.clip(_ff(hmm.get("score_osc"), 0.0), 0.0, 1.0))
    hmm_crit = str(hmm.get("level", "")).lower() == "critical" or bool(hmm.get("rare_trans", False))
    hmm_overlay = {
        "p_shock": round(hmm_score, 4),
        "p_shock_raw": round(hmm_score, 4),
        "is_shock": bool(hmm_crit),
        "entropy": round(float(np.clip(_ff(hmm.get("entropy_norm"), 0.0), 0.0, 1.0)), 4),
        "dq_speed": round(_ff(hmm.get("dq_speed"), 0.0), 4),
        "score_osc": round(hmm_osc, 4),
        "rare_trans": bool(hmm.get("rare_trans", False)),
        "chop_blocked": bool(hmm_osc >= 0.65),
        "anom_score": round(max(hmm_score, hmm_osc), 4),
    }

    live_payload: Dict[str, Any] = {
        "sym": sym,
        "ts": round(ts, 3),
        "source": "academy_radar_v1",
        "schema_version": 2,
        "model_engine": V3_MODEL_ENGINE,
        "consensus": sync_code,
        "price": round(price, 2),
        "smc_bias": smc_bias,
        "polars_pred": polars_pred,
        "state_pred": state_pred,
        "smc_ctx_overlay": {
            "zone_imb": round(float(np.clip(_ff(meta.get("p_long_w"), 0.33) - _ff(meta.get("p_short_w"), 0.33), -1.0, 1.0)), 3),
            "sweep_dir": 0.0,
        },
        "hmm_overlay": hmm_overlay,
        "consensus_3way": {
            "code": c3_code,
            "dir": c3_dir,
            "votes": c3_votes,
            "t_dir": tra_dir,
            "s_dir": meta_dir,
            "p_dir": 0,
            "badge": c3_badge,
            "desc": str(sync.get("desc", "")),
        },
        "tra_tcn": tra_payload,
    }
    return tra_payload, live_payload


def publish_v3_bridge_files(
    res: Dict[str, Any],
    symbol: str = "BTCUSD",
    state_dir: Path = STATE_DIR,
    now_ts: Optional[float] = None,
) -> bool:
    if "BTC" not in str(symbol or "").upper():
        return False
    if not res or not res.get("ready"):
        return False
    try:
        tra_p, live_p = build_v3_bridge_payloads(res, symbol=symbol, now_ts=now_ts)
        sd = Path(state_dir)
        _atomic_write_json(sd / TRA_TCN_BTC_FILENAME, tra_p)
        _atomic_write_json(sd / ACADEMY_RADAR_BTC_FILENAME, live_p)
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Zero-Clipping Custom PyQt5 Widgets
# ---------------------------------------------------------------------------
class V3DualBarRow(QWidget):
    """V1 DualBarRow-val azonos 3-szintű színintenzitású (Zöld Long / Piros Short) + Δ% sor."""

    def __init__(self, label: str, role_desc: str = "", parent=None, compact: bool = False):
        super().__init__(parent)
        self._compact = bool(compact)
        self.setFixedHeight(18 if self._compact else 23)
        bar_h = 15 if self._compact else 19
        lay = QHBoxLayout(self)
        lay.setContentsMargins(1, 0 if self._compact else 1, 1, 0 if self._compact else 1)
        lay.setSpacing(2 if self._compact else 3)

        self.lbl_name = QLabel(f"<b>{label}</b>")
        self.lbl_name.setFixedWidth(68)
        self.lbl_name.setStyleSheet("color: #3daee9; font-size: 10px; font-weight: bold;")
        self.lbl_name.setToolTip(role_desc)

        self.lbl_badge = QLabel("FLAT")
        self.lbl_badge.setFixedWidth(48)
        self.lbl_badge.setFixedHeight(bar_h)
        self.lbl_badge.setAlignment(Qt.AlignCenter)

        self.bar_long = QProgressBar()
        self.bar_long.setFixedHeight(bar_h)
        self.bar_long.setRange(0, 100)
        self.bar_long.setMinimumWidth(44)

        self.bar_short = QProgressBar()
        self.bar_short.setFixedHeight(bar_h)
        self.bar_short.setRange(0, 100)
        self.bar_short.setMinimumWidth(44)

        self.lbl_details = QLabel("Δ 0%")
        self.lbl_details.setFixedWidth(38)
        self.lbl_details.setAlignment(Qt.AlignCenter)
        self.lbl_details.setTextFormat(Qt.RichText)
        self.lbl_details.setStyleSheet("color: #eff0f1; font-size: 9px; font-family: monospace;")

        self.lbl_extra = QLabel("—")
        self.lbl_extra.setFixedWidth(56)
        self.lbl_extra.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.lbl_extra.setStyleSheet("color: #cbd5e1; font-size: 9px; font-family: monospace;")

        lay.addWidget(self.lbl_name)
        lay.addWidget(self.lbl_badge)
        lay.addWidget(self.bar_long, stretch=1)
        lay.addWidget(self.bar_short, stretch=1)
        lay.addWidget(self.lbl_details)
        lay.addWidget(self.lbl_extra)
        self._last_l_style: Optional[str] = None
        self._last_s_style: Optional[str] = None
        self._last_b_style: Optional[str] = None
        self.update_values("HOLD", 0.33, 0.33, "—")

    def update_values(self, signal: str, p_long: float, p_short: float, extra_str: str = ""):
        pl_f = float(np.clip(p_long, 0.0, 1.0))
        ps_f = float(np.clip(p_short, 0.0, 1.0))
        delta = pl_f - ps_f
        delta_pct = int(round(delta * 100))
        pl_pct = int(round(pl_f * 100))
        ps_pct = int(round(ps_f * 100))
        sig_u = str(signal or "HOLD").upper()

        self.bar_long.setValue(pl_pct)
        self.bar_short.setValue(ps_pct)

        # V1-azonos 3-szintű ZÖLD (LONG) sáv
        if "LONG" in sig_u or "BUY" in sig_u:
            l_style = (
                "QProgressBar { background-color: #122017; border: 1.5px solid #389b5c; border-radius: 3px; text-align: center; color: #e2f5ea; font-size: 9px; font-weight: bold; } "
                "QProgressBar::chunk { background-color: #389b5c; border-radius: 2px; }"
            )
            l_fmt = f"L:{pl_pct}%*"
        elif delta >= 0.025:
            l_style = (
                "QProgressBar { background-color: #101c14; border: 1px solid #2a613b; border-radius: 3px; text-align: center; color: #b7dfc5; font-size: 9px; font-weight: bold; } "
                "QProgressBar::chunk { background-color: #2a613b; border-radius: 2px; }"
            )
            l_fmt = f"L:{pl_pct}%"
        else:
            l_style = (
                "QProgressBar { background-color: #131517; border: 1px solid #2d3830; border-radius: 3px; text-align: center; color: #78909c; font-size: 9px; font-weight: normal; } "
                "QProgressBar::chunk { background-color: #233d28; border-radius: 2px; }"
            )
            l_fmt = f"L:{pl_pct}%"
        if self._last_l_style != l_style:
            self.bar_long.setStyleSheet(l_style)
            self._last_l_style = l_style
        self.bar_long.setFormat(l_fmt)

        # V1-azonos 3-szintű PIROS (SHORT) sáv
        if "SHORT" in sig_u or "SELL" in sig_u:
            s_style = (
                "QProgressBar { background-color: #261416; border: 1.5px solid #b84040; border-radius: 3px; text-align: center; color: #fde8e8; font-size: 9px; font-weight: bold; } "
                "QProgressBar::chunk { background-color: #b84040; border-radius: 2px; }"
            )
            s_fmt = f"S:{ps_pct}%*"
        elif delta <= -0.025:
            s_style = (
                "QProgressBar { background-color: #1f1214; border: 1px solid #8c3030; border-radius: 3px; text-align: center; color: #f3c4c4; font-size: 9px; font-weight: bold; } "
                "QProgressBar::chunk { background-color: #8c3030; border-radius: 2px; }"
            )
            s_fmt = f"S:{ps_pct}%"
        else:
            s_style = (
                "QProgressBar { background-color: #131517; border: 1px solid #38282a; border-radius: 3px; text-align: center; color: #78909c; font-size: 9px; font-weight: normal; } "
                "QProgressBar::chunk { background-color: #402024; border-radius: 2px; }"
            )
            s_fmt = f"S:{ps_pct}%"
        if self._last_s_style != s_style:
            self.bar_short.setStyleSheet(s_style)
            self._last_s_style = s_style
        self.bar_short.setFormat(s_fmt)

        # V1-azonos Badge és Δ%
        if "LONG" in sig_u or "BUY" in sig_u or "BULL" in sig_u:
            badge_txt = sig_u[:6] if "BULL" in sig_u else "LONG"
            b_style = "background-color: #14281b; color: #86efac; border: 1.5px solid #389b5c; border-radius: 3px; font-weight: bold; font-size: 9px; padding: 0px;"
            self.lbl_details.setText(f"<b style='color:#389b5c;'>Δ{delta_pct:+d}%</b>")
        elif "SHORT" in sig_u or "SELL" in sig_u or "BEAR" in sig_u:
            badge_txt = sig_u[:6] if "BEAR" in sig_u else "SHORT"
            b_style = "background-color: #2c1619; color: #fca5a5; border: 1.5px solid #b84040; border-radius: 3px; font-weight: bold; font-size: 9px; padding: 0px;"
            self.lbl_details.setText(f"<b style='color:#b84040;'>Δ{delta_pct:+d}%</b>")
        elif "FLAT-U" in sig_u:
            badge_txt = "FLAT↗"
            b_style = "background-color: #15241a; color: #81c784; border: 1px solid #2e7d32; border-radius: 3px; font-weight: bold; font-size: 9px; padding: 0px;"
            self.lbl_details.setText(f"<span style='color:#81c784;'>Δ{delta_pct:+d}%</span>")
        elif "FLAT-D" in sig_u:
            badge_txt = "FLAT↘"
            b_style = "background-color: #291618; color: #e57373; border: 1px solid #8c3030; border-radius: 3px; font-weight: bold; font-size: 9px; padding: 0px;"
            self.lbl_details.setText(f"<span style='color:#e57373;'>Δ{delta_pct:+d}%</span>")
        elif delta >= 0.025:
            badge_txt = "CHOP↗"
            b_style = "background-color: #15241a; color: #81c784; border: 1px solid #2e7d32; border-radius: 3px; font-weight: bold; font-size: 9px; padding: 0px;"
            self.lbl_details.setText(f"<span style='color:#81c784;'>Δ+{delta_pct}%</span>")
        elif delta <= -0.025:
            badge_txt = "CHOP↘"
            b_style = "background-color: #291618; color: #e57373; border: 1px solid #8c3030; border-radius: 3px; font-weight: bold; font-size: 9px; padding: 0px;"
            self.lbl_details.setText(f"<span style='color:#e57373;'>Δ{delta_pct}%</span>")
        else:
            badge_txt = "CALM" if sig_u == "CALM" else "FLAT"
            b_style = "background-color: #26292c; color: #9e9e9e; border: 1px solid #4d545b; border-radius: 3px; font-weight: bold; font-size: 9px; padding: 0px;"
            self.lbl_details.setText("<span style='color:#7f8c8d;'>Δ0%</span>")

        self.lbl_badge.setText(badge_txt)
        if self._last_b_style != b_style:
            self.lbl_badge.setStyleSheet(b_style)
            self._last_b_style = b_style
        self.lbl_extra.setText(str(extra_str or "—")[:12])


class HMM6PosteriorBar(QWidget):
    """6-állapotú HMM posterior (Bear -> Bull) vízszintes szegmentált sáv."""

    STATE_NAMES = ["Bear", "M-Bear", "Flat-", "Flat+", "M-Bull", "Bull"]
    STATE_COLORS = ["#b84040", "#c27142", "#607274", "#748587", "#4a8b64", "#389b5c"]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(25)
        self.setMinimumWidth(200)
        self._gamma = [1.0 / 6.0] * 6
        self._curr_rank = 0
        self._state_order = [5, 0, 3, 2, 4, 1]

    def set_data(self, gamma: Sequence[float], curr_state: int = 0, state_order: Optional[Sequence[int]] = None):
        if state_order and len(state_order) == 6:
            self._state_order = list(state_order)
        if gamma and len(gamma) == 6:
            self._gamma = [max(0.0, _ff(gamma[st], 0.0)) for st in self._state_order]
        if curr_state in self._state_order:
            self._curr_rank = self._state_order.index(int(curr_state))
        else:
            self._curr_rank = 0
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w = max(10, self.width() - 2)
        h = max(12, self.height() - 2)
        tot = sum(self._gamma) or 1.0
        x = 1.0
        for i in range(6):
            frac = self._gamma[i] / tot
            seg_w = (w - x + 1.0) if i == 5 else max(0.0, w * frac)
            if seg_w <= 1.0:
                continue
            rect = QRectF(x, 1.0, seg_w, h)
            painter.fillRect(rect, QColor(self.STATE_COLORS[i]))
            if i == self._curr_rank:
                painter.setPen(QPen(QColor("#ffffff"), 1.5))
                painter.drawRect(rect.adjusted(0.5, 0.5, -0.5, -0.5))
            else:
                painter.setPen(QPen(QColor("#181a1d"), 1))
                painter.drawRect(rect)
            painter.setPen(QColor("#ffffff"))
            if seg_w >= 58:
                painter.setFont(QFont("DejaVu Sans", 8, QFont.Bold))
                painter.drawText(rect, Qt.AlignCenter, f"{self.STATE_NAMES[i]} {int(round(frac*100))}%")
            elif seg_w >= 28:
                painter.setFont(QFont("DejaVu Sans", 8, QFont.Bold))
                painter.drawText(rect, Qt.AlignCenter, f"{int(round(frac*100))}%")
            x += seg_w
        painter.end()


# ---------------------------------------------------------------------------
# Background Evaluation Worker (Thread-Safe)
# ---------------------------------------------------------------------------
class RadarV3EvalWorker(QThread):
    warmup_done_signal = pyqtSignal(object, bool, str)
    eval_ready_signal = pyqtSignal(dict)

    def __init__(self, symbol: str = "BTCUSD", history_csv: str = DEFAULT_HISTORY_INIT):
        super().__init__()
        self.symbol = symbol
        self.history_csv = history_csv
        self.engine: Optional[RadarV3Engine] = None
        self.running = True
        self._lock = threading.Lock()
        self._pending: Optional[Tuple[pd.DataFrame, Optional[Dict[str, float]], float, Dict[str, Any]]] = None

    def trigger_eval(
        self,
        df_m1_closed: pd.DataFrame,
        cur_m1_live: Optional[Dict[str, float]],
        spread_usd: float,
        raw_hud: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self._lock:
            self._pending = (
                df_m1_closed.tail(1500).copy(),
                dict(cur_m1_live) if cur_m1_live else None,
                float(spread_usd),
                dict(raw_hud or {}),
            )

    def run(self):
        try:
            self.engine = RadarV3Engine(symbol=self.symbol)
            bm1 = _load_history_init_m1(self.history_csv, max_bars=1500)
            self.warmup_done_signal.emit(bm1, True, "")
            if len(bm1) >= 120:
                res = self.engine.evaluate_snapshot(bm1, None, spread_usd=5.0, raw_hud={})
                if res.get("ready"):
                    self.eval_ready_signal.emit(res)
        except Exception as e:
            self.warmup_done_signal.emit(pd.DataFrame(), False, str(e))
            return

        while self.running:
            task = None
            with self._lock:
                if self._pending is not None:
                    task = self._pending
                    self._pending = None
            if task is not None and self.engine is not None:
                try:
                    res = self.engine.evaluate_snapshot(*task)
                    if res.get("ready"):
                        self.eval_ready_signal.emit(res)
                except Exception as e:
                    print(f"[RadarV3Eval] Hiba: {e}", flush=True)
            self.msleep(140)

    def stop(self):
        self.running = False
        self.wait(2500)


# ---------------------------------------------------------------------------
# Main Window — 4 Resizable Zero-Clipping Columns (Full V1 Content & Guides)
# ---------------------------------------------------------------------------
class RadarV3Window(QMainWindow):
    """V3 Hibrid Pilóta-Radar — 100% csak-olvasás, húzható 4 oszlopos elrendezés."""

    def __init__(self, symbol: str = "BTCUSD", start_workers: bool = True):
        super().__init__()
        self.symbol = str(symbol or "BTCUSD").upper()
        self.profile = get_instrument_profile(self.symbol)
        self._decimals = 2 if ("BTC" in self.symbol or "XAU" in self.symbol) else 5

        self.setWindowTitle(
            f"📡 V3 Hibrid Pilóta-Radar — {self.symbol} (6-HMM · TRA-TCN L1:32 · Meta SMC 1-15m · L2 DOM)"
        )
        self.setMinimumSize(1280, 680)
        self.resize(1820, 860)
        self.setStyleSheet(BREEZE_DARK_V3_QSS)

        self.bars_m1 = pd.DataFrame(columns=["dt", "ts", "year", "open", "high", "low", "close"])
        self.cur_m1: Optional[Dict[str, float]] = None
        self._last_eval_ts: float = 0.0
        self._last_compass_ts: float = 0.0
        self._last_eval_res: Optional[Dict[str, Any]] = None
        self._last_spread: float = 5.0
        self._last_raw_hud: Dict[str, Any] = {}
        self._last_tel: Optional[Dict[str, Any]] = None
        self._last_nn_ob: Dict[str, Any] = {}
        self._last_nn_ob_edge180: float = 0.0
        self._ob_seq_engine = None
        self._prev_whale_ask_usd: float = 0.0
        self._prev_whale_bid_usd: float = 0.0
        self._local_wall_pull_until: float = 0.0
        self._owned_tickets: Set[int] = set()
        self._manual_count: int = 0
        self._wing_count: int = 0
        self._lot_warn: Dict[str, Any] = {"alert": False}
        self._feed_mismatch: str = ""
        self._workers_started: bool = False

        if start_workers and "BTC" in self.symbol and BtcOrderbookSeqEngine is not None:
            try:
                eng = BtcOrderbookSeqEngine(model_path=DEFAULT_OB_MODEL_PT)
                if eng.loaded:
                    eng.seed_from_jsonl(max_sec=360)
                    self._ob_seq_engine = eng
            except Exception as e:
                print(f"[RadarV3] 30d OB engine init hiba: {e}", flush=True)
                self._ob_seq_engine = None

        self._build_ui()

        self.worker: Optional[ZMQFeedWorker] = None
        self.eval_worker: Optional[RadarV3EvalWorker] = None
        self.state_timer = QTimer(self)
        self.state_timer.timeout.connect(self._refresh_external_state)
        if start_workers:
            self._start_workers()
            self.state_timer.start(1000)
            self._refresh_external_state()

    def _wrap_scroll(self, widget: QWidget) -> QScrollArea:
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QFrame.NoFrame)
        sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        widget.setMinimumWidth(330)
        sc.setWidget(widget)
        return sc

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(6, 5, 6, 5)
        root.setSpacing(5)

        # Header
        hdr = QFrame()
        hdr.setProperty("class", "card-outer")
        hv = QVBoxLayout(hdr)
        hv.setContentsMargins(8, 5, 8, 5)
        hv.setSpacing(3)

        r1 = QHBoxLayout()
        r1.setSpacing(10)
        self.lbl_conn = QLabel("🟡 Kapcsolódás...")
        self.lbl_conn.setStyleSheet("color:#facc15;font-weight:bold;font-size:11px;")
        self.lbl_sym = QLabel(f"<b>{self.symbol} · V3</b>")
        self.lbl_sym.setStyleSheet("color:#00E5FF;font-size:14px;")
        self.lbl_price = QLabel("---.--")
        self.lbl_price.setStyleSheet("color:#ffffff;font-size:18px;font-weight:bold;font-family:monospace;")
        self.lbl_spread = QLabel("Bid: — | Ask: — | Spr: —")
        self.lbl_spread.setStyleSheet("color:#cbd5e1;font-size:11px;font-family:monospace;")
        self.lbl_acc = QLabel("Bal: — | Eq: — | Lebegő: —")
        self.lbl_acc.setStyleSheet("color:#e2e8f0;font-size:11px;font-family:monospace;")
        self.lbl_pos = QLabel("Kézi: <b>0 db</b> | Segéd: <b>0 db</b>")
        self.lbl_pos.setTextFormat(Qt.RichText)
        self.lbl_pos.setStyleSheet("color:#e2e8f0;font-size:11px;")
        self.lbl_lot_warn = QLabel("")
        self.lbl_lot_warn.setStyleSheet("background-color:#3a1216;color:#ffffff;border:1.5px solid #ef4444;border-radius:3px;padding:2px 6px;font-size:10px;font-weight:bold;")
        self.lbl_lot_warn.setVisible(False)
        self.lbl_bridge = QLabel("📡 Híd: V3 → Parancsnok")
        self.lbl_bridge.setStyleSheet("background-color:#13313d;color:#67e8f9;border:1px solid #06b6d4;border-radius:3px;padding:2px 6px;font-size:10px;font-weight:bold;")

        r1.addWidget(self.lbl_conn)
        r1.addWidget(self.lbl_sym)
        r1.addWidget(self.lbl_price)
        r1.addWidget(self.lbl_spread)
        r1.addStretch()
        r1.addWidget(self.lbl_acc)
        r1.addWidget(self.lbl_pos)
        r1.addWidget(self.lbl_lot_warn)
        r1.addWidget(self.lbl_bridge)
        hv.addLayout(r1)

        self.frame_veto = QFrame()
        self.frame_veto.setObjectName("frame_veto")
        self.frame_veto.setStyleSheet("#frame_veto { background-color: #2b2112; border: 1.5px solid #b36224; border-radius: 4px; }")
        fl = QHBoxLayout(self.frame_veto)
        fl.setContentsMargins(8, 3, 8, 3)
        self.lbl_veto = QLabel("⏳ V3 Bemelegítés — 6-állapotú HMM, TRA-TCN MTF (L1 32%) és Meta MTF SMC betöltése...")
        self.lbl_veto.setWordWrap(True)
        self.lbl_veto.setStyleSheet("color:#fde047;font-size:11px;font-weight:bold;background:transparent;")
        fl.addWidget(self.lbl_veto)
        hv.addWidget(self.frame_veto)
        root.addWidget(hdr)

        # 4 Resizable Columns via QSplitter
        self.splitter = QSplitter(Qt.Horizontal)
        self.col_tabs: List[QTabWidget] = [
            self._build_col1_hmm6(),
            self._build_col2_tra_tcn(),
            self._build_col3_meta_smc(),
            self._build_col4_orderbook(),
        ]
        for idx, (tw, str_f) in enumerate(zip(self.col_tabs, (25, 25, 26, 24))):
            tw.setMinimumWidth(345)
            self.splitter.addWidget(tw)
            self.splitter.setStretchFactor(idx, str_f)
        self.splitter.setSizes([455, 455, 470, 440])
        root.addWidget(self.splitter, stretch=1)

        # Bottom Synthesis Box
        bot = QFrame()
        bot.setProperty("class", "bottom-box")
        bl = QVBoxLayout(bot)
        bl.setContentsMargins(8, 4, 8, 4)
        bl.setSpacing(2)
        bh = QHBoxLayout()
        bh.addWidget(QLabel("🧠 <b>V3 PILÓTA-ÖSSZEGZÉS (CSAK OLVASÁS — KÉZI POZÍCIÓ SZENT)</b>"))
        self.lbl_sr_falak = QLabel("Támasz: — | Ellenállás: —")
        self.lbl_sr_falak.setTextFormat(Qt.RichText)
        self.lbl_sr_falak.setStyleSheet("color:#cbd5e1;font-size:10px;font-family:monospace;")
        bh.addSpacing(10)
        bh.addWidget(self.lbl_sr_falak)
        bh.addStretch()
        self.lbl_lat = QLabel("Inferencia: —")
        self.lbl_lat.setStyleSheet("color:#94a3b8;font-size:10px;font-family:monospace;")
        self.lbl_bot_badge = QLabel("⚪ VÁRAKOZÁS")
        self.lbl_bot_badge.setStyleSheet("background-color:#26292c;color:#cbd5e1;padding:2px 8px;border-radius:3px;font-size:10px;font-weight:bold;")
        bh.addWidget(self.lbl_lat)
        bh.addWidget(self.lbl_bot_badge)
        bl.addLayout(bh)

        self.txt_summary = QTextEdit()
        self.txt_summary.setReadOnly(True)
        self.txt_summary.setFixedHeight(64)
        self.txt_summary.setHtml("<span style='color:#94a3b8;'>Bemelegítés alatt — hamarosan megjelenik a V3 élő összefoglaló...</span>")
        bl.addWidget(self.txt_summary)
        root.addWidget(bot)

    def _mk_phys_bar(self, fmt: str, bg: str, brd: str, chk: str, height: int = 16) -> QProgressBar:
        b = QProgressBar()
        b.setFixedHeight(height)
        b.setRange(0, 100)
        b.setTextVisible(True)
        b.setFormat(fmt)
        b.setStyleSheet(_pb_qss(bg, brd, "#f8fafc", chk))
        return b

    def _build_col1_hmm6(self) -> QTabWidget:
        tabs = QTabWidget()
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(4, 3, 4, 3)
        lay.setSpacing(2)

        hdr = QLabel(str(self.profile.get("col1_header", "🔮 <b>RÉGI 6-ÁLLAPOTÚ HMM &amp; 6 SÁV</b>")))
        hdr.setWordWrap(True)
        hdr.setStyleSheet("color:#00E5FF;font-size:11px;")
        lay.addWidget(hdr)

        self.bar_hmm6 = HMM6PosteriorBar()
        self.bar_hmm6.setFixedHeight(20)
        lay.addWidget(self.bar_hmm6)

        self.lbl_hmm_state = QLabel("Állapot: <b>—</b> | Bizonyosság: <b>—</b>")
        self.lbl_hmm_state.setWordWrap(True)
        self.lbl_hmm_state.setTextFormat(Qt.RichText)
        self.lbl_hmm_state.setStyleSheet("color:#e2e8f0;font-size:9.5px;font-family:monospace;")
        lay.addWidget(self.lbl_hmm_state)

        badge_row = QHBoxLayout()
        badge_row.setSpacing(3)
        self.lbl_hmm_anom_badge = QLabel("🟢 NORMÁL(0.00)|Normál")
        self.lbl_hmm_anom_badge.setStyleSheet("background-color:#142319;color:#86efac;border:1px solid #2d5e3c;padding:0px 4px;border-radius:3px;font-weight:bold;font-size:9px;")
        self.lbl_hmm_trap_badge = QLabel("🛡️ RENDEZETT")
        self.lbl_hmm_trap_badge.setStyleSheet("background-color:#121e29;color:#80deea;border:1px solid #1f5060;padding:0px 4px;border-radius:3px;font-weight:bold;font-size:9px;")
        badge_row.addWidget(self.lbl_hmm_anom_badge)
        badge_row.addWidget(self.lbl_hmm_trap_badge)
        badge_row.addStretch()
        lay.addLayout(badge_row)

        card_g = QFrame()
        card_g.setProperty("class", "card-inner")
        gm = QGridLayout(card_g)
        gm.setContentsMargins(3, 2, 3, 2)
        gm.setSpacing(2)
        self.bar_hmm_surprise = self._mk_phys_bar("S: 0.000 ✅", "#122419", "#2d7a46", "#389b5c", height=16)
        self.bar_hmm_kl = self._mk_phys_bar("KL: 0.00 (0%)", "#10242e", "#208098", "#2b8296", height=16)
        self.bar_hmm_entropy = self._mk_phys_bar("H: 0.0% ✅", "#122419", "#2d7a46", "#389b5c", height=16)
        self.bar_anom_ll = self._mk_phys_bar("LL: —", "#122419", "#2d7a46", "#389b5c", height=16)
        self.bar_anom_trans = self._mk_phys_bar("A_ii: —", "#10242e", "#208098", "#2b8296", height=16)
        self.bar_anom_osc = self._mk_phys_bar("Sim: —", "#241830", "#7c4bb5", "#9c5cdb", height=16)
        gm.addWidget(self.bar_hmm_surprise, 0, 0)
        gm.addWidget(self.bar_hmm_kl, 0, 1)
        gm.addWidget(self.bar_hmm_entropy, 1, 0)
        gm.addWidget(self.bar_anom_ll, 1, 1)
        gm.addWidget(self.bar_anom_trans, 2, 0)
        gm.addWidget(self.bar_anom_osc, 2, 1)
        lay.addWidget(card_g)

        self.lbl_hmm_dom = QLabel("Domináns tényező: Tiszta — nincs anomália")
        self.lbl_hmm_dom.setWordWrap(True)
        self.lbl_hmm_dom.setTextFormat(Qt.RichText)
        self.lbl_hmm_dom.setStyleSheet("color:#cbd5e1;font-size:9.5px;")
        lay.addWidget(self.lbl_hmm_dom)

        # Makro vs Mikro Kontraszt (V1)
        self.lbl_hmm_micro_contrast = QLabel("⚪ Makro vs Mikro Kontraszt: várakozás...")
        self.lbl_hmm_micro_contrast.setWordWrap(True)
        self.lbl_hmm_micro_contrast.setStyleSheet(
            "color:#94a3b8;font-size:9.5px;font-weight:bold;background-color:#161b22;"
            "border:1px solid #2d333b;border-radius:3px;padding:2px 4px;"
        )
        lay.addWidget(self.lbl_hmm_micro_contrast)

        lbl_mrk = QLabel("<b>📊 HMM Fő &amp; Markov (5/10/15p):</b>")
        lbl_mrk.setStyleSheet("color:#cbd5e1;font-size:10px;")
        lay.addWidget(lbl_mrk)
        self.row_hmm_conf = V3DualBarRow("HMM Fő", "6-állapotú posterior összegzett Bika vs Medve esély", compact=True)
        lay.addWidget(self.row_hmm_conf)
        self.rows_hmm_h = [
            V3DualBarRow("5m Mrk", "T+5 perc Markov rezsim", compact=True),
            V3DualBarRow("10m Mrk", "T+10 perc Markov rezsim", compact=True),
            V3DualBarRow("15m Mrk", "T+15 perc Markov rezsim", compact=True),
        ]
        for rw in self.rows_hmm_h:
            lay.addWidget(rw)

        lbl_cmp = QLabel("🧭 <b>Gyors Reakció Iránytűk (1p/2p/3p/5p):</b>")
        lbl_cmp.setStyleSheet("color:#38bdf8;font-size:10px;margin-top:1px;")
        lay.addWidget(lbl_cmp)
        self.rows_compass: List[V3DualBarRow] = [
            V3DualBarRow("1p Mikro", "1p EMA3/8 + Impulzus + ER>=0.15 (0.25s tick frissítés)", compact=True),
            V3DualBarRow("2p Gyors", "2p EMA3/8 + Impulzus + ER>=0.15 (0.25s tick frissítés)", compact=True),
            V3DualBarRow("3p Swing⭐", "3p EMA3/8 + Impulzus + ER>=0.15 (0.25s tick frissítés)", compact=True),
            V3DualBarRow("5p Trend⭐", "5p EMA3/8 + Impulzus + ER>=0.15 (0.25s tick frissítés)", compact=True),
        ]
        for rw in self.rows_compass:
            lay.addWidget(rw)

        # Egyesített kompakt alsó elemző kártya (nincs gördülősáv!)
        card_i = QFrame()
        card_i.setProperty("class", "card-inner")
        il = QVBoxLayout(card_i)
        il.setContentsMargins(4, 3, 4, 3)
        il.setSpacing(1)
        self.lbl_hmm_r1 = QLabel("E[r1]: — | Tartam: —")
        self.lbl_hmm_r1.setTextFormat(Qt.RichText)
        self.lbl_hmm_r1.setStyleSheet("color:#e2e8f0;font-size:9.5px;font-family:monospace;")
        self.lbl_hmm_stats = QLabel("Erő: — | Vol: — | LL: — | KL: — | Entr.: — | dq: —")
        self.lbl_hmm_stats.setWordWrap(True)
        self.lbl_hmm_stats.setTextFormat(Qt.RichText)
        self.lbl_hmm_stats.setStyleSheet("color:#cbd5e1;font-size:9.5px;font-family:monospace;")
        self.lbl_hmm_tactic = QLabel("Ajánlott taktika: <i>várakozás...</i>")
        self.lbl_hmm_tactic.setWordWrap(True)
        self.lbl_hmm_tactic.setTextFormat(Qt.RichText)
        self.lbl_hmm_tactic.setStyleSheet("color:#00E5FF;font-size:9.5px;")
        self.lbl_hmm_analysis = QLabel("• Várakozás az élő HMM adatokra...")
        self.lbl_hmm_analysis.setWordWrap(True)
        self.lbl_hmm_analysis.setTextFormat(Qt.RichText)
        self.lbl_hmm_analysis.setStyleSheet("color:#cbd5e1;font-size:9.5px;")
        il.addWidget(self.lbl_hmm_r1)
        il.addWidget(self.lbl_hmm_stats)
        il.addWidget(self.lbl_hmm_tactic)
        il.addWidget(self.lbl_hmm_analysis)
        lay.addWidget(card_i)
        lay.addStretch()

        guide = QTextBrowser()
        guide.setHtml(HMM_GUIDE_HTML)
        tabs.addTab(tab, "🔮 6-HMM")
        tabs.addTab(guide, "📖 Guide")
        return tabs

    def _build_col2_tra_tcn(self) -> QTabWidget:
        tabs = QTabWidget()
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(6, 5, 6, 5)
        lay.setSpacing(5)

        hdr = QLabel(str(self.profile.get("col2_header", "⚡ <b>TRA-TCN MTF — L1: 32% SÚLY</b>")))
        hdr.setWordWrap(True)
        hdr.setStyleSheet("color:#00E5FF;font-size:12px;")
        lay.addWidget(hdr)

        self.rows_tra: List[V3DualBarRow] = []
        for tk, disp, tip in TRA_TF_SPECS:
            rw = V3DualBarRow(disp, tip)
            self.rows_tra.append(rw)
            lay.addWidget(rw)

        card_cf = QFrame()
        card_cf.setStyleSheet("background-color:#161b22;border:1.5px solid #00E5FF;border-radius:4px;")
        cfl = QVBoxLayout(card_cf)
        cfl.setContentsMargins(6, 5, 6, 5)
        cfl.setSpacing(3)
        top = QHBoxLayout()
        top.addWidget(QLabel("<b>📈 MTF KONFL.:</b>"))
        self.lbl_tra_votes = QLabel("0L | 0S | 5H")
        self.lbl_tra_votes.setStyleSheet("color:#cbd5e1;font-size:10px;font-family:monospace;font-weight:bold;")
        top.addStretch()
        top.addWidget(self.lbl_tra_votes)
        cfl.addLayout(top)
        self.bar_tra_conf = QProgressBar()
        self.bar_tra_conf.setFixedHeight(21)
        self.bar_tra_conf.setRange(0, 100)
        self.bar_tra_conf.setFormat("⚪ VÁRAKOZÁS...")
        cfl.addWidget(self.bar_tra_conf)
        lay.addWidget(card_cf)

        # V1: 5M + 3M Szinergia Detektor
        card_syn = QFrame()
        card_syn.setProperty("class", "card-inner")
        synl = QVBoxLayout(card_syn)
        synl.setContentsMargins(6, 5, 6, 5)
        synl.setSpacing(3)
        syn_hdr = QHBoxLayout()
        syn_hdr.addWidget(QLabel(str(self.profile.get("col2_synergy_title", "💎 <b>5M + 3M SZINERGIA DETEKTOR:</b>"))))
        syn_hdr.addStretch()
        synl.addLayout(syn_hdr)
        self.lbl_syn_badge = QLabel("⚪ SEMLEGES / CHOP")
        self.lbl_syn_badge.setStyleSheet("background-color:#232629;color:#90a4ae;border:1px solid #4d545b;padding:2px 6px;border-radius:4px;font-weight:bold;font-size:10px;")
        synl.addWidget(self.lbl_syn_badge)
        self.lbl_syn_desc = QLabel("Várakozás a mikro- vagy makro-lendület felépülésére.")
        self.lbl_syn_desc.setWordWrap(True)
        self.lbl_syn_desc.setTextFormat(Qt.RichText)
        self.lbl_syn_desc.setStyleSheet("color:#cbd5e1;font-size:10px;")
        synl.addWidget(self.lbl_syn_desc)
        lay.addWidget(card_syn)

        # V1: Dinamikus 5M Célárak (PT/SL/RR 1.73) & Időstop | ATR
        card_pt = QFrame()
        card_pt.setProperty("class", "card-inner")
        ptl = QVBoxLayout(card_pt)
        ptl.setContentsMargins(6, 5, 6, 5)
        ptl.setSpacing(2)
        self.lbl_tcn_pt_sl = QLabel("🎯 <b>5M Célárak:</b> PT: 1.9×ATR | SL: 1.1×ATR | RR: <b>1.73</b>")
        self.lbl_tcn_pt_sl.setWordWrap(True)
        self.lbl_tcn_pt_sl.setTextFormat(Qt.RichText)
        self.lbl_tcn_pt_sl.setStyleSheet("color:#e2e8f0;font-size:10px;")
        self.lbl_tcn_timestop = QLabel("⏱ Időstop: <b>8 bár (40p)</b> | ATR(5M): — | 3M: <b>8 bár (24p)</b>")
        self.lbl_tcn_timestop.setWordWrap(True)
        self.lbl_tcn_timestop.setTextFormat(Qt.RichText)
        self.lbl_tcn_timestop.setStyleSheet("color:#94a3b8;font-size:10px;")
        ptl.addWidget(self.lbl_tcn_pt_sl)
        ptl.addWidget(self.lbl_tcn_timestop)
        lay.addWidget(card_pt)

        # V1: TRA Router (5M) & Zaj P_neut (SNR) + tcn_perf_note
        card_rn = QFrame()
        card_rn.setProperty("class", "card-inner")
        rnl = QVBoxLayout(card_rn)
        rnl.setContentsMargins(6, 5, 6, 5)
        rnl.setSpacing(4)
        self.bar_tcn_router = self._mk_phys_bar("TRA 5M: —", "#122017", "#2d5c3c", "#389b5c")
        self.bar_tcn_noise = self._mk_phys_bar("Zaj P_neut: —", "#122017", "#2d5c3c", "#389b5c")
        self.lbl_tra_note = QLabel(str(self.profile.get("tcn_perf_note", "TRA-TCN MTF (L1: 32% BTC gyertya súly)")))
        self.lbl_tra_note.setWordWrap(True)
        self.lbl_tra_note.setStyleSheet("color:#94a3b8;font-size:9px;")
        rnl.addWidget(self.bar_tcn_router)
        rnl.addWidget(self.bar_tcn_noise)
        rnl.addWidget(self.lbl_tra_note)
        lay.addWidget(card_rn)

        # V1: Gyertya (TRA-TCN) ↔ Orderbook szinkron pill
        self.lbl_tcn_dom_sync = QLabel("🤝 <b>GYERTYA ↔ ORDERBOOK:</b> várakozás...")
        self.lbl_tcn_dom_sync.setWordWrap(True)
        self.lbl_tcn_dom_sync.setTextFormat(Qt.RichText)
        self.lbl_tcn_dom_sync.setStyleSheet(
            "color:#cbd5e1;font-size:10px;padding:3px 6px;background-color:#121822;"
            "border:1px solid #1e3a5f;border-radius:4px;"
        )
        lay.addWidget(self.lbl_tcn_dom_sync)

        # V1: TRA-TCN Belépési & Időzítési Elemző (koherens!)
        card_ta = QFrame()
        card_ta.setProperty("class", "card-inner")
        tal = QVBoxLayout(card_ta)
        tal.setContentsMargins(6, 5, 6, 5)
        tal.setSpacing(2)
        tal.addWidget(QLabel("<b>📋 TRA-TCN BELÉPÉSI &amp; IDŐZÍTÉSI ELEMZŐ</b>"))
        self.lbl_tcn_analysis = QLabel("• Várakozás az élő TRA-TCN jelekre...")
        self.lbl_tcn_analysis.setWordWrap(True)
        self.lbl_tcn_analysis.setTextFormat(Qt.RichText)
        self.lbl_tcn_analysis.setStyleSheet("color:#cbd5e1;font-size:10px;")
        tal.addWidget(self.lbl_tcn_analysis)
        lay.addWidget(card_ta)
        lay.addStretch()

        guide = QTextBrowser()
        guide.setHtml(build_tcn_guide_html(self.profile))
        tabs.addTab(self._wrap_scroll(tab), "⚡ TRA-TCN MTF")
        tabs.addTab(guide, "📖 Guide")
        return tabs

    def _build_col3_meta_smc(self) -> QTabWidget:
        tabs = QTabWidget()
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(6, 5, 6, 5)
        lay.setSpacing(5)

        hdr = QLabel(str(self.profile.get("col3_header", "🎖️ <b>PARANCSNOK &amp; META MTF SMC (1m–15m)</b>")))
        hdr.setWordWrap(True)
        hdr.setStyleSheet("color:#FFD600;font-size:12px;")
        lay.addWidget(hdr)

        # V1: Live 62d Parancsnok status card
        card_cmd = QFrame()
        card_cmd.setProperty("class", "card-inner")
        cml = QVBoxLayout(card_cmd)
        cml.setContentsMargins(6, 4, 6, 4)
        cml.setSpacing(2)
        self.lbl_btc_cmd_status = QLabel("🎖️ <b>PARANCSNOK:</b> <span style='color:#94a3b8;'>várakozás telemetriára...</span>")
        self.lbl_btc_cmd_status.setWordWrap(True)
        self.lbl_btc_cmd_status.setTextFormat(Qt.RichText)
        self.lbl_btc_cmd_status.setStyleSheet("font-size:10px;")
        self.lbl_btc_cmd_meta = QLabel("MCTS: — | DEFCON: — | SL-Pajzs: — | Pilóta/Bot: —")
        self.lbl_btc_cmd_meta.setWordWrap(True)
        self.lbl_btc_cmd_meta.setTextFormat(Qt.RichText)
        self.lbl_btc_cmd_meta.setStyleSheet("color:#cbd5e1;font-size:10px;")
        cml.addWidget(self.lbl_btc_cmd_status)
        cml.addWidget(self.lbl_btc_cmd_meta)
        lay.addWidget(card_cmd)

        # V1: 4 OB horizontal rows (futures OB marked [INFO] so never contradicts directional verdict)
        card_ob = QFrame()
        card_ob.setProperty("class", "card-inner")
        obl = QVBoxLayout(card_ob)
        obl.setContentsMargins(5, 4, 5, 4)
        obl.setSpacing(2)
        obl.addWidget(QLabel("<b>🧱 30d Mély-L2 OB Sávok <span style='color:#94a3b8;'>[INFO]</span></b>"))
        self.row_ob_60s = V3DualBarRow("1p OB", "60s orderbook mikro-hullám [INFO]")
        self.row_ob_180s = V3DualBarRow("3p OB⭐", "180s fő L2 irányjelzés [INFO]")
        self.row_ob_300s = V3DualBarRow("5p OB⭐", "300s középtávú L2 trend [INFO]")
        self.row_ob_rev = V3DualBarRow("Forduló", "Alj/Tető kimerülés detektor [INFO]")
        for rw in (self.row_ob_60s, self.row_ob_180s, self.row_ob_300s, self.row_ob_rev):
            obl.addWidget(rw)
        lay.addWidget(card_ob)

        lay.addWidget(QLabel("<b>📐 Kompakt Meta MTF SMC Kontraszt (1m–15m):</b>"))
        self.rows_meta: List[V3DualBarRow] = []
        for tk, disp, tip in META_TF_SPECS:
            rw = V3DualBarRow(disp, tip)
            self.rows_meta.append(rw)
            lay.addWidget(rw)

        card_mc = QFrame()
        card_mc.setStyleSheet("background-color:#161b22;border:1.5px solid #FFD600;border-radius:4px;")
        mcl = QVBoxLayout(card_mc)
        mcl.setContentsMargins(6, 4, 6, 4)
        mcl.setSpacing(3)
        top = QHBoxLayout()
        top.addWidget(QLabel("<b>📐 SMC KONFL.:</b>"))
        self.lbl_meta_votes = QLabel("0L | 0S | 5H")
        self.lbl_meta_votes.setStyleSheet("color:#cbd5e1;font-size:10px;font-family:monospace;font-weight:bold;")
        top.addStretch()
        top.addWidget(self.lbl_meta_votes)
        mcl.addLayout(top)
        self.bar_meta_conf = QProgressBar()
        self.bar_meta_conf.setFixedHeight(21)
        self.bar_meta_conf.setRange(0, 100)
        self.bar_meta_conf.setFormat("⚪ VÁRAKOZÁS...")
        mcl.addWidget(self.bar_meta_conf)
        lay.addWidget(card_mc)

        # V1: TRA-TCN & Meta MTF Összhang card (koherens!)
        card_sy = QFrame()
        card_sy.setProperty("class", "card-inner")
        syl = QVBoxLayout(card_sy)
        syl.setContentsMargins(6, 4, 6, 4)
        syh = QHBoxLayout()
        syh.addWidget(QLabel("<b>🤝 TRA-TCN &amp; META MTF ÖSSZHANG</b>"))
        self.lbl_sync_badge = QLabel("⚪ SEMLEGES")
        self.lbl_sync_badge.setStyleSheet("background-color:#26292c;color:#cbd5e1;padding:1px 6px;border-radius:3px;font-size:9px;font-weight:bold;")
        syh.addStretch()
        syh.addWidget(self.lbl_sync_badge)
        syl.addLayout(syh)
        self.lbl_sync_desc = QLabel("Várakozás az élő adatra...")
        self.lbl_sync_desc.setWordWrap(True)
        self.lbl_sync_desc.setTextFormat(Qt.RichText)
        self.lbl_sync_desc.setStyleSheet("color:#e2e8f0;font-size:10px;")
        syl.addWidget(self.lbl_sync_desc)
        lay.addWidget(card_sy)

        # V1: Meta MTF tömör elemzés & zónák (NO tight maxHeight clipping!)
        card_br = QFrame()
        card_br.setProperty("class", "card-inner")
        brl = QVBoxLayout(card_br)
        brl.setContentsMargins(6, 4, 6, 4)
        brl.addWidget(QLabel("<b>⚡ META MTF TÖMÖR ELEMZÉS &amp; ZÓNÁK</b>"))
        self.lbl_meta_brief = QLabel("—")
        self.lbl_meta_brief.setWordWrap(True)
        self.lbl_meta_brief.setTextFormat(Qt.RichText)
        self.lbl_meta_brief.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.lbl_meta_brief.setStyleSheet("color:#cbd5e1;font-size:10px;")
        brl.addWidget(self.lbl_meta_brief)
        lay.addWidget(card_br)

        # V1: Parancsnoki taktikai napló & rajtaütés kártya
        card_cp = QFrame()
        card_cp.setProperty("class", "card-inner")
        cpl = QVBoxLayout(card_cp)
        cpl.setContentsMargins(6, 4, 6, 4)
        cpl.addWidget(QLabel("<b>⚔️ PARANCSNOKI TAKTIKAI NAPLÓ &amp; RAJTAÜTÉS</b>"))
        self.lbl_cp_analysis = QLabel("• Várakozás aktív helyi trader telemetriára.")
        self.lbl_cp_analysis.setWordWrap(True)
        self.lbl_cp_analysis.setTextFormat(Qt.RichText)
        self.lbl_cp_analysis.setStyleSheet("color:#cbd5e1;font-size:10px;")
        cpl.addWidget(self.lbl_cp_analysis)
        lay.addWidget(card_cp)
        lay.addStretch()

        guide = QTextBrowser()
        guide.setHtml(COMMANDER_MTF_GUIDE_HTML + "<hr style='border:1px solid #2d3238;'>" + META_MTF_GUIDE_HTML)
        tabs.addTab(self._wrap_scroll(tab), "📐 Meta SMC 1-15m")
        tabs.addTab(guide, "📖 Guide")
        return tabs

    def _build_col4_orderbook(self) -> QTabWidget:
        tabs = QTabWidget()
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(6, 5, 6, 5)
        lay.setSpacing(5)

        hdr = QLabel("📚 <b>ÉLŐ ORDERBOOK (MÉLY-L2 — 3 TŐZSDE)</b> <span style='color:#94a3b8;font-size:10px;'>[INFO]</span>")
        hdr.setWordWrap(True)
        hdr.setStyleSheet("color:#38bdf8;font-size:12px;")
        lay.addWidget(hdr)

        self.lbl_ob_exch = QLabel("Várakozás élő L2 adatra...")
        self.lbl_ob_exch.setWordWrap(True)
        self.lbl_ob_exch.setStyleSheet("color:#cbd5e1;font-size:10px;font-family:monospace;background-color:#131820;border:1px solid #263244;border-radius:3px;padding:3px 5px;")
        lay.addWidget(self.lbl_ob_exch)

        card_v = QFrame()
        card_v.setProperty("class", "card-inner")
        vl = QVBoxLayout(card_v)
        vl.setContentsMargins(5, 4, 5, 4)
        vh = QHBoxLayout()
        vh.addWidget(QLabel("<b>🧭 Nyomás &amp; Csapda:</b>"))
        self.lbl_ob_trap = QLabel("⚪ VÁRAKOZÁS")
        self.lbl_ob_trap.setStyleSheet("background-color:#26292c;color:#94a3b8;padding:1px 6px;border-radius:3px;font-size:9px;font-weight:bold;")
        vh.addStretch()
        vh.addWidget(self.lbl_ob_trap)
        vl.addLayout(vh)
        self.lbl_ob_verdict = QLabel("—")
        self.lbl_ob_verdict.setWordWrap(True)
        self.lbl_ob_verdict.setStyleSheet("color:#e2e8f0;font-size:10px;font-weight:bold;")
        vl.addWidget(self.lbl_ob_verdict)
        lay.addWidget(card_v)

        card_lad = QFrame()
        card_lad.setProperty("class", "card-inner")
        ll = QVBoxLayout(card_lad)
        ll.setContentsMargins(4, 4, 4, 4)
        ll.setSpacing(2)
        ll.addWidget(QLabel("<span style='color:#fca5a5;font-size:10px;'>🔴 <b>ELADÓK (ASK — Ellenállás)</b></span>"))
        self.ob_ask_rows = [OrderBookLadderRow(is_ask=True) for _ in range(5)]
        for rw in self.ob_ask_rows:
            ll.addWidget(rw)
        self.lbl_ob_mid = QLabel("══ IC: --- | Spr: --- ══")
        self.lbl_ob_mid.setAlignment(Qt.AlignCenter)
        self.lbl_ob_mid.setStyleSheet("background-color:#162231;color:#38bdf8;border:1px solid #0284c7;border-radius:3px;font-size:10px;font-family:monospace;font-weight:bold;padding:2px;")
        ll.addWidget(self.lbl_ob_mid)
        self.ob_bid_rows = [OrderBookLadderRow(is_ask=False) for _ in range(5)]
        for rw in self.ob_bid_rows:
            ll.addWidget(rw)
        ll.addWidget(QLabel("<span style='color:#86efac;font-size:10px;'>🟢 <b>VEVŐK (BID — Támasz)</b></span>"))
        lay.addWidget(card_lad)

        card_w = QFrame()
        card_w.setProperty("class", "card-inner")
        wl = QHBoxLayout(card_w)
        wl.setContentsMargins(5, 4, 5, 4)
        self.lbl_bid_walls = QLabel("🟢 <b>VEVŐI FALAK</b><br>—")
        self.lbl_bid_walls.setWordWrap(True)
        self.lbl_bid_walls.setStyleSheet("color:#86efac;font-size:10px;font-family:monospace;")
        self.lbl_ask_walls = QLabel("🔴 <b>ELADÓI FALAK</b><br>—")
        self.lbl_ask_walls.setWordWrap(True)
        self.lbl_ask_walls.setStyleSheet("color:#fca5a5;font-size:10px;font-family:monospace;")
        wl.addWidget(self.lbl_bid_walls, 1)
        wl.addWidget(self.lbl_ask_walls, 1)
        lay.addWidget(card_w)

        card_fl = QFrame()
        card_fl.setProperty("class", "card-inner")
        fll = QVBoxLayout(card_fl)
        fll.setContentsMargins(5, 4, 5, 4)
        self.lbl_ob_flow = QLabel("CVD 5/15/60s: — | Liq30s S/L: —")
        self.lbl_ob_flow.setWordWrap(True)
        self.lbl_ob_flow.setTextFormat(Qt.RichText)
        self.lbl_ob_flow.setStyleSheet("color:#e2e8f0;font-size:10px;font-family:monospace;")
        self.lbl_ob_metrics = QLabel("OBI(0-25/150-500): — | BTC500: — | Spoof: — | Abs: —")
        self.lbl_ob_metrics.setWordWrap(True)
        self.lbl_ob_metrics.setTextFormat(Qt.RichText)
        self.lbl_ob_metrics.setStyleSheet("color:#94a3b8;font-size:10px;font-family:monospace;")
        fll.addWidget(self.lbl_ob_flow)
        fll.addWidget(self.lbl_ob_metrics)
        lay.addWidget(card_fl)

        # V1: DOM Elemző Kártya
        card_oa = QFrame()
        card_oa.setProperty("class", "card-inner")
        oal = QVBoxLayout(card_oa)
        oal.setContentsMargins(6, 5, 6, 5)
        oal.setSpacing(2)
        oal.addWidget(QLabel("<b>🔬 DOM ELEMZŐ KÁRTYA</b>"))
        self.lbl_ob_analysis = QLabel("• Várakozás az élő L2 adatokra.")
        self.lbl_ob_analysis.setWordWrap(True)
        self.lbl_ob_analysis.setTextFormat(Qt.RichText)
        self.lbl_ob_analysis.setStyleSheet("color:#cbd5e1;font-size:10px;")
        oal.addWidget(self.lbl_ob_analysis)
        lay.addWidget(card_oa)
        lay.addStretch()

        guide = QTextBrowser()
        guide.setHtml(ORDERBOOK_L2_GUIDE_HTML)
        tabs.addTab(self._wrap_scroll(tab), "📚 L2 Orderbook")
        tabs.addTab(guide, "📖 Guide")
        return tabs

    def _start_workers(self):
        self._workers_started = True
        self.eval_worker = RadarV3EvalWorker(symbol=self.symbol)
        self.eval_worker.warmup_done_signal.connect(self._on_warmup_done)
        self.eval_worker.eval_ready_signal.connect(self.apply_eval_result)
        self.eval_worker.start()

        self.worker = ZMQFeedWorker(port=5557)
        self.worker.new_data_signal.connect(self.apply_hud_data)
        self.worker.connection_status_signal.connect(self._on_conn_change)
        self.worker.start()

    def _on_conn_change(self, connected: bool):
        if connected:
            self.lbl_conn.setText("🟢 MT5 Online")
            self.lbl_conn.setStyleSheet("color:#4ade80;font-weight:bold;font-size:11px;")
        else:
            self.lbl_conn.setText("🔴 Nincs jel (5557)")
            self.lbl_conn.setStyleSheet("color:#f87171;font-weight:bold;font-size:11px;")

    def _on_warmup_done(self, bm1: object, ok: bool, err: str):
        if not ok:
            self.lbl_veto.setText(f"🔴 V3 bemelegítési hiba: {err}")
            self.frame_veto.setStyleSheet("#frame_veto { background-color:#2b1618;border:1.5px solid #b84040;border-radius:4px; }")
            return
        if isinstance(bm1, pd.DataFrame) and not bm1.empty:
            self.bars_m1 = bm1

    def apply_hud_data(self, data: Dict[str, Any]):
        if not isinstance(data, dict):
            return
        inc_sym = str(data.get("symbol", "") or "").upper()
        want_tag = "BTC" if "BTC" in self.symbol else ("XAU" if "XAU" in self.symbol else self.symbol)
        if inc_sym and want_tag not in inc_sym:
            self._feed_mismatch = f"Rossz feed: {inc_sym} ({self.symbol} kell!)"
            self._update_veto_banner()
            return
        self._feed_mismatch = ""
        self._last_raw_hud = data

        bid = _ff(data.get("bid"), 0.0)
        ask = _ff(data.get("ask"), 0.0)
        mid = 0.5 * (bid + ask) if (bid > 0 and ask >= bid) else _ff(data.get("price"), 0.0)
        price = _ff(data.get("price"), 0.0)
        if price <= 0:
            price = mid
        if price <= 0:
            return
        spread = max(0.0, ask - bid) if (bid > 0 and ask >= bid) else self._last_spread
        self._last_spread = spread
        self.lbl_price.setText(f"{price:,.{self._decimals}f}")
        self.lbl_spread.setText(f"Bid:{bid:,.1f} | Ask:{ask:,.1f} | Spr:${spread:.2f}")

        if "balance" in data or "equity" in data or "pos_profit" in data:
            bal = _ff(data.get("balance"), 0.0)
            eq = _ff(data.get("equity"), bal)
            pnl = _ff(data.get("pos_profit"), 0.0)
            pc = "#4ade80" if pnl >= 0 else "#f87171"
            self.lbl_acc.setText(f"Bal:<b>${bal:,.0f}</b> | Eq:<b>${eq:,.0f}</b> | Lebegő:<b style='color:{pc};'>${pnl:+.2f}</b>")

        positions = extract_hud_positions(data)
        pendings = extract_hud_pendings_lots(data)
        rel_pos = [p for p in positions if (want_tag in str(p.get("symbol", "")).upper() or not p.get("symbol"))]
        wn = sum(1 for p in rel_pos if int(p["ticket"]) in self._owned_tickets)
        mn = len(rel_pos) - wn
        self._wing_count, self._manual_count = wn, mn
        self.lbl_pos.setText(f"Kézi: <b style='color:{'#facc15' if mn > 0 else '#cbd5e1'};'>{mn} db</b> | Segéd: <b>{wn} db</b>")

        self._lot_warn = evaluate_lot_limit_warning(positions, pendings, max_lot=MAX_SAFE_LOT_WARN)
        if self._lot_warn.get("alert"):
            self.lbl_lot_warn.setText(self._lot_warn["badge_text"])
            self.lbl_lot_warn.setToolTip(self._lot_warn["banner_text"])
            self.lbl_lot_warn.setVisible(True)
        else:
            self.lbl_lot_warn.setVisible(False)

        now_ts = time.time()
        raw_open = _ff(data.get("open"), 0.0)
        raw_high = _ff(data.get("high"), 0.0)
        raw_low = _ff(data.get("low"), 0.0)
        c_open = raw_open if raw_open > 0.0 else price
        c_high = max(raw_high if raw_high > 0.0 else price, price)
        c_low = min(raw_low if raw_low > 0.0 else price, price)
        m1_id = _parse_hud_bar_ts(data.get("timestamp"), now_ts)
        bar_closed = False
        if self.cur_m1 is None:
            self.cur_m1 = {"ts": m1_id, "open": c_open, "high": c_high, "low": c_low, "close": price}
        elif m1_id > int(self.cur_m1["ts"]):
            closed1 = dict(self.cur_m1)
            self.cur_m1 = {"ts": m1_id, "open": c_open, "high": c_high, "low": c_low, "close": price}
            if self.bars_m1.empty or int(closed1["ts"]) > int(self.bars_m1["ts"].iloc[-1]):
                nr = pd.DataFrame([{
                    "dt": pd.to_datetime(int(closed1["ts"]), unit="s", utc=True),
                    "ts": int(closed1["ts"]),
                    "year": int(datetime.fromtimestamp(int(closed1["ts"]), tz=timezone.utc).year),
                    "open": closed1["open"], "high": closed1["high"],
                    "low": closed1["low"], "close": closed1["close"],
                }])
                self.bars_m1 = pd.concat([self.bars_m1, nr], ignore_index=True).tail(1500).reset_index(drop=True)
                bar_closed = True
        else:
            if raw_open > 0.0:
                self.cur_m1["open"] = raw_open
            self.cur_m1["high"] = max(self.cur_m1["high"], c_high, price)
            self.cur_m1["low"] = min(self.cur_m1["low"], c_low, price)
            self.cur_m1["close"] = price

        self._update_veto_banner()
        if "hmm_state_name" in data or "hmm_score" in data:
            try:
                fast_hmm = _extract_hmm_dict(
                    hmm_raw=dict((self._last_eval_res or {}).get("hmm") or {}),
                    raw_hud=data,
                    horiz={},
                )
                self._render_hmm_widgets(fast_hmm)
            except Exception:
                pass
        if len(self.bars_m1) >= 40 and (bar_closed or (now_ts - self._last_compass_ts >= 0.25)):
            self._last_compass_ts = now_ts
            try:
                cmp_rows = _compute_v3_compass_rows(self.bars_m1, self.cur_m1)
                for rw, cr in zip(self.rows_compass, cmp_rows):
                    rw.update_values(cr["signal"], cr["p_long"], cr["p_short"], cr.get("tag", "—"))
            except Exception:
                pass
        if self.eval_worker is not None and len(self.bars_m1) >= 120:
            if bar_closed or (now_ts - self._last_eval_ts >= 1.0):
                self._last_eval_ts = now_ts
                self.eval_worker.trigger_eval(self.bars_m1, self.cur_m1, spread, data)

    def _update_veto_banner(self):
        if self._feed_mismatch:
            self.frame_veto.setStyleSheet("#frame_veto { background-color:#2b1618;border:1.5px solid #b84040;border-radius:4px; }")
            self.lbl_veto.setText(f"🔴 {self._feed_mismatch}")
            self.lbl_veto.setStyleSheet("color:#fca5a5;font-size:11px;font-weight:bold;background:transparent;")
            return
        if self._lot_warn.get("alert"):
            self.frame_veto.setStyleSheet("#frame_veto { background-color:#3a0f14;border:2px solid #ef4444;border-radius:4px; }")
            self.lbl_veto.setText(str(self._lot_warn.get("banner_text", "🚨 TÚL NAGY LOT!")))
            self.lbl_veto.setStyleSheet("color:#ffffff;font-size:11px;font-weight:bold;background:transparent;")
            return
        res = self._last_eval_res
        if not res:
            return
        hmm = res["hmm"]
        coh = res.get("coherence") or {}
        if coh.get("status") == "HMM_ALARM":
            self.frame_veto.setStyleSheet("#frame_veto { background-color:#361216;border:1.5px solid #ef4444;border-radius:4px; }")
            self.lbl_veto.setText(f"🚨 6-HMM RIASZTÁS ({hmm['type']}) — Anomália {hmm['score']*100:.0f}% | Rángatás {hmm['score_osc']*100:.0f}% | Kivárás!")
            self.lbl_veto.setStyleSheet("color:#fecaca;font-size:11px;font-weight:bold;background:transparent;")
        elif coh.get("status") == "CONFLICT_VETO":
            self.frame_veto.setStyleSheet("#frame_veto { background-color:#2b2112;border:1.5px solid #b36224;border-radius:4px; }")
            self.lbl_veto.setText(f"⚠️ {coh['badge']} — TRA-TCN és Meta SMC ellentétes irányt mutat | 6-HMM: {hmm['regime']}")
            self.lbl_veto.setStyleSheet("color:#fde047;font-size:11px;font-weight:bold;background:transparent;")
        elif hmm["score_osc"] >= 0.60:
            self.frame_veto.setStyleSheet("#frame_veto { background-color:#2b2112;border:1.5px solid #b36224;border-radius:4px; }")
            self.lbl_veto.setText(f"⚠️ RÁNGATÁS ({hmm['score_osc']*100:.0f}%) — {coh.get('badge', res['sync']['badge'])} | Simaság {hmm['smoothness']*100:.0f}%")
            self.lbl_veto.setStyleSheet("color:#fde047;font-size:11px;font-weight:bold;background:transparent;")
        else:
            self.frame_veto.setStyleSheet("#frame_veto { background-color:#142319;border:1.5px solid #389b5c;border-radius:4px; }")
            self.lbl_veto.setText(f"🟢 V3 AKTÍV — {coh.get('badge', res['sync']['badge'])} | 6-HMM: {hmm['regime']} (Simaság {hmm['smoothness']*100:.0f}%)")
            self.lbl_veto.setStyleSheet("color:#86efac;font-size:11px;font-weight:bold;background:transparent;")

    def _update_tcn_dom_sync_label(self):
        tcn_d = str((self._last_eval_res or {}).get("tra_tcn", {}).get("direction", "HOLD") or "HOLD").upper()
        edge180 = float(self._last_nn_ob_edge180 or 0.0)
        ob_d = "LONG" if edge180 >= 0.14 else ("SHORT" if edge180 <= -0.14 else "HOLD")
        t_is_l, t_is_s = "LONG" in tcn_d, "SHORT" in tcn_d
        t_lbl = "LONG" if t_is_l else ("SHORT" if t_is_s else "HOLD")
        if t_lbl == ob_d and t_lbl in ("LONG", "SHORT"):
            col, bg, brd = ("#00E676" if t_lbl == "LONG" else "#ff6b6b"), "#14261c", "#2e7d32"
            txt = f"🤝 <b>GYERTYA ↔ ORDERBOOK:</b> Mindkettő <b>{t_lbl}</b> (TCN30={edge180:+.2f}) [INFO]"
        elif t_lbl in ("LONG", "SHORT") and ob_d in ("LONG", "SHORT") and t_lbl != ob_d:
            col, bg, brd = "#facc15", "#2b2112", "#b36224"
            txt = f"⚠️ <b>GYERTYA vs OB [INFO]:</b> TRA-TCN={t_lbl}, Mély-L2 3p={ob_d} ({edge180:+.2f})"
        else:
            col, bg, brd = "#cbd5e1", "#121822", "#1e3a5f"
            txt = f"🤝 <b>GYERTYA ↔ ORDERBOOK [INFO]:</b> TRA-TCN=<b>{t_lbl}</b> | Mély-L2 3p=<b>{edge180:+.2f}</b> ({ob_d})"
        self.lbl_tcn_dom_sync.setText(txt)
        self.lbl_tcn_dom_sync.setStyleSheet(
            f"color:{col};font-size:10px;padding:3px 6px;background-color:{bg};border:1px solid {brd};border-radius:4px;"
        )

    def _render_hmm_widgets(self, hmm: Dict[str, Any]):
        """V1 advisor_window.py-val azonos HMM 6 fizikai/anomália sáv, státusz jelvény és HMM Fő."""
        self.bar_hmm6.set_data(hmm["posterior"], hmm["state_id"], hmm["state_order"])
        st_flags = []
        if hmm.get("is_building"):
            st_flags.append("⬆B Épül")
        if hmm.get("is_dissolving"):
            st_flags.append("⬇D Bomlik")
        if hmm.get("is_interrupted"):
            st_flags.append("⚠T Csapda!")
        if hmm.get("rare_trans"):
            st_flags.append("🚨Ritka")
        ftxt = (" · " + " ".join(st_flags)) if st_flags else ""
        v3_r = str(hmm.get("vol3_regime") or "").upper()
        v3_txt = f" · 3-HMM:{v3_r}" if (v3_r and v3_r != hmm["regime"]) else ""
        self.lbl_hmm_state.setText(f"Állapot: <b>{hmm['regime']}</b> ({hmm['confidence']*100:.0f}%){v3_txt}{ftxt}")

        # V1 Anomália & Csapda státusz jelvények
        hmm_score = _ff(hmm.get("score"), 0.0)
        hmm_level = str(hmm.get("level", "normal") or "normal").lower()
        anom_warn = _ff(hmm.get("anomaly_warning"), 0.30)
        anom_crit = _ff(hmm.get("anomaly_critical"), 0.60)
        type_labels = {
            "none": "Normál",
            "manipulation": "🚨 Manipuláció",
            "trend_reversal": "🔄 Forduló",
            "unexplained": "❓ Hír/Ugrás",
        }
        anom_type = str(hmm.get("type", "none") or "none")
        type_str = type_labels.get(anom_type, anom_type)
        if hmm_level == "critical" or hmm_score >= anom_crit:
            self.lbl_hmm_anom_badge.setText(f"🔴 ANOM!({hmm_score:.2f})|{type_str}")
            self.lbl_hmm_anom_badge.setStyleSheet("background-color:#2b1719;color:#fca5a5;border:1px solid #7a2b2f;padding:1px 4px;border-radius:3px;font-weight:bold;font-size:9px;")
        elif hmm_level == "warning" or hmm_score >= anom_warn:
            self.lbl_hmm_anom_badge.setText(f"🟡 FIGY.({hmm_score:.2f})|{type_str}")
            self.lbl_hmm_anom_badge.setStyleSheet("background-color:#2e2114;color:#ffd54f;border:1px solid #8c5b23;padding:1px 4px;border-radius:3px;font-weight:bold;font-size:9px;")
        else:
            self.lbl_hmm_anom_badge.setText(f"🟢 NORMÁL({hmm_score:.2f})|{type_str}")
            self.lbl_hmm_anom_badge.setStyleSheet("background-color:#142319;color:#86efac;border:1px solid #2d5e3c;padding:1px 4px;border-radius:3px;font-weight:bold;font-size:9px;")

        alt_prob = _ff(hmm.get("alt_prob"), 0.0)
        if hmm.get("rare_trans"):
            self.lbl_hmm_trap_badge.setText("🚨 RITKA ÁTMENET!")
            self.lbl_hmm_trap_badge.setStyleSheet("background-color:#3d1519;color:#fde8e8;border:1px solid #b84040;padding:1px 4px;border-radius:3px;font-weight:bold;font-size:9px;")
        elif hmm.get("is_interrupted"):
            self.lbl_hmm_trap_badge.setText("⚠️ MEGTÖRT (Stop!)")
            self.lbl_hmm_trap_badge.setStyleSheet("background-color:#3b2216;color:#ffb74d;border:1px solid #b36224;padding:1px 4px;border-radius:3px;font-weight:bold;font-size:9px;")
        elif alt_prob >= 0.30:
            self.lbl_hmm_trap_badge.setText(f"⚡ CSAPDA(Alt:{int(alt_prob*100)}%)")
            self.lbl_hmm_trap_badge.setStyleSheet("background-color:#302414;color:#ffe082;border:1px solid #73531b;padding:1px 4px;border-radius:3px;font-weight:bold;font-size:9px;")
        else:
            self.lbl_hmm_trap_badge.setText("🛡️ RENDEZETT")
            self.lbl_hmm_trap_badge.setStyleSheet("background-color:#121e29;color:#80deea;border:1px solid #1f5060;padding:1px 4px;border-radius:3px;font-weight:bold;font-size:9px;")

        # 1. Meglepetés (S)
        surprise = _ff(hmm.get("surprise"), 0.0)
        s_w = _ff(hmm.get("s_warning"), 0.54)
        s_c = _ff(hmm.get("s_critical"), 1.08)
        s_pct = int(min(100, max(0, (surprise / max(s_c, 0.01)) * 100)))
        s_str = f"{surprise:.3f}" if surprise >= 0.001 else (f"{surprise:.4f}" if surprise > 0.0 else "0.000")
        if surprise >= s_c:
            self.bar_hmm_surprise.setValue(max(20, s_pct))
            self.bar_hmm_surprise.setFormat(f"S: {s_str} 🔴")
            self.bar_hmm_surprise.setStyleSheet(_pb_qss("#2b1618", "#b84040", "#ffffff", "#b84040"))
        elif surprise >= s_w:
            self.bar_hmm_surprise.setValue(max(20, s_pct))
            self.bar_hmm_surprise.setFormat(f"S: {s_str} 🟡")
            self.bar_hmm_surprise.setStyleSheet(_pb_qss("#2b2014", "#d4882c", "#ffffff", "#d4882c"))
        else:
            self.bar_hmm_surprise.setValue(max(15, min(40, int(round((surprise / max(s_w, 0.001)) * 25 + 15)))))
            self.bar_hmm_surprise.setFormat(f"S: {s_str} ✅")
            self.bar_hmm_surprise.setStyleSheet(_pb_qss("#122419", "#2d7a46", "#ffffff", "#389b5c"))

        # 2. KL Divergencia
        kl = _ff(hmm.get("kl"), 0.0)
        kl_w = _ff(hmm.get("kl_warning"), 1.78)
        kl_c = _ff(hmm.get("kl_critical"), 2.67)
        kl_pct = int(min(100, max(0, round((kl / max(kl_c, 0.01)) * 100))))
        self.bar_hmm_kl.setValue(max(15, kl_pct))
        if kl >= kl_c:
            self.bar_hmm_kl.setFormat(f"KL: {kl:.2f} ({kl_pct}%) 🔴")
            self.bar_hmm_kl.setStyleSheet(_pb_qss("#2b1618", "#b84040", "#ffffff", "#b84040"))
        elif kl >= kl_w:
            self.bar_hmm_kl.setFormat(f"KL: {kl:.2f} ({kl_pct}%) 🟡")
            self.bar_hmm_kl.setStyleSheet(_pb_qss("#2b2014", "#d4882c", "#ffffff", "#d4882c"))
        else:
            self.bar_hmm_kl.setFormat(f"KL: {kl:.2f} ({kl_pct}%)")
            self.bar_hmm_kl.setStyleSheet(_pb_qss("#10242e", "#208098", "#ffffff", "#2b8296"))

        # 3. Entrópia (H)
        ent = _ff(hmm.get("entropy_norm"), 0.0)
        h_w = _ff(hmm.get("h_warning"), 0.70)
        ent_pct = int(min(100, max(0, round(ent * 100))))
        ent_str = f"{ent*100:.1f}%" if ent >= 0.005 else (f"{ent*100:.2f}%" if ent > 0 else "0.0%")
        if ent >= h_w:
            self.bar_hmm_entropy.setValue(max(15, ent_pct))
            self.bar_hmm_entropy.setFormat(f"H: {ent_str} ⚠")
            self.bar_hmm_entropy.setStyleSheet(_pb_qss("#2b1618", "#b84040", "#ffffff", "#b84040"))
        elif ent >= 0.40:
            self.bar_hmm_entropy.setValue(max(15, ent_pct))
            self.bar_hmm_entropy.setFormat(f"H: {ent_str} 🟡")
            self.bar_hmm_entropy.setStyleSheet(_pb_qss("#2b2014", "#d4882c", "#ffffff", "#d4882c"))
        else:
            self.bar_hmm_entropy.setValue(max(15, ent_pct))
            self.bar_hmm_entropy.setFormat(f"H: {ent_str} ✅")
            self.bar_hmm_entropy.setStyleSheet(_pb_qss("#122419", "#2d7a46", "#ffffff", "#389b5c"))

        # 4. LL Fit / Anomália
        s_ll = _ff(hmm.get("score_ll"), 0.0)
        h_ll = _ff(hmm.get("logl"), -200.0)
        ll_quality = max(0.05, min(1.0, (h_ll - (-650.0)) / ((-100.0) - (-650.0))))
        ll_pct = int(min(100, max(0, round(ll_quality * 100))))
        if s_ll > 0.3:
            self.bar_anom_ll.setValue(max(15, int(min(100, s_ll * 100))))
            self.bar_anom_ll.setFormat(f"LL! {s_ll:.2f}")
            self.bar_anom_ll.setStyleSheet(_pb_qss("#2b1618", "#b84040", "#ffffff", "#b84040"))
        else:
            self.bar_anom_ll.setValue(max(15, ll_pct))
            self.bar_anom_ll.setFormat(f"LL: {h_ll:.0f} ({ll_pct}%)")
            self.bar_anom_ll.setStyleSheet(_pb_qss("#122419", "#2d7a46", "#ffffff", "#389b5c"))

        # 5. Trans stabilitás (A_ii)
        s_tr = _ff(hmm.get("score_trans"), 0.0)
        trans_prob = _ff(hmm.get("transition_prob"), 0.90)
        tr_pct = int(min(100, max(0, round(trans_prob * 100))))
        if s_tr > 0.3:
            self.bar_anom_trans.setValue(max(15, int(min(100, s_tr * 100))))
            self.bar_anom_trans.setFormat(f"Tr! {s_tr:.2f}")
            self.bar_anom_trans.setStyleSheet(_pb_qss("#2b1618", "#b84040", "#ffffff", "#b84040"))
        else:
            self.bar_anom_trans.setValue(max(15, tr_pct))
            self.bar_anom_trans.setFormat(f"A_ii: {tr_pct}%")
            self.bar_anom_trans.setStyleSheet(_pb_qss("#10242e", "#208098", "#ffffff", "#2b8296"))

        # 6. Osc / Process Simaság
        s_osc = _ff(hmm.get("score_osc"), 0.0)
        osc_smooth_pct = int(min(100, max(0, round((1.0 - s_osc) * 100))))
        if s_osc > 0.3:
            self.bar_anom_osc.setValue(max(15, int(min(100, s_osc * 100))))
            self.bar_anom_osc.setFormat(f"Osc! {s_osc:.2f}")
            self.bar_anom_osc.setStyleSheet(_pb_qss("#2b1618", "#b84040", "#ffffff", "#b84040"))
        else:
            self.bar_anom_osc.setValue(max(15, osc_smooth_pct))
            self.bar_anom_osc.setFormat(f"Sim: {osc_smooth_pct}%")
            self.bar_anom_osc.setStyleSheet(_pb_qss("#241830", "#7c4bb5", "#ffffff", "#9c5cdb"))

        # Domináns tényező (V1 súlyozott logika)
        ll_c = s_ll * _ff(hmm.get("w_ll"), 0.35)
        tr_c = s_tr * _ff(hmm.get("w_trans"), 0.30)
        osc_c = s_osc * _ff(hmm.get("w_osc"), 0.35)
        tot_c = ll_c + tr_c + osc_c
        dom_item = max(
            [("LL", ll_c, "#389b5c", "Szokatlan árfolyamugrás / Híresemény hatás"),
             ("Trans", tr_c, "#2b8296", "Strukturális rezsimugrás történik"),
             ("Osc", osc_c, "#ad5a47", "Choppy rángatás — Intézményi Stop-vadászat!")],
            key=lambda x: x[1],
        )
        if tot_c > 0.05:
            self.lbl_hmm_dom.setText(f"Domináns tényező: <b style='color:{dom_item[2]};'>{dom_item[0]}</b> — {dom_item[3]}")
        else:
            self.lbl_hmm_dom.setText("Domináns tényező: <b style='color:#389b5c;'>Tiszta</b> — Nincs szignifikáns zavaró anomália")

        self.row_hmm_conf.update_values(hmm["badge_regime"], hmm["p_long_main"], hmm["p_short_main"], f"{int(hmm['confidence']*100)}%")
        self.lbl_hmm_r1.setText(f"E[r1]:<b>{hmm['r1']:+.3f}</b> | Tartam:<b>{hmm['duration']:.1f}b</b>")
        self.lbl_hmm_stats.setText(
            f"Erő:<b>{hmm['trend_str']:.2f}</b> | Vol:<b>{hmm['vol']:.2f}σ</b> | LL:<b>{hmm['logl']:.0f}</b> | "
            f"KL:<b>{hmm['kl']:.2f}</b> | Entr:<b>{hmm['entropy_norm']*100:.0f}%</b> | dq:<b>{hmm['dq_speed']:.2f}</b>"
        )

    def apply_eval_result(self, res: Dict[str, Any]):
        if not res or not res.get("ready"):
            return
        self._last_eval_res = res
        if self._workers_started and "BTC" in self.symbol:
            try:
                publish_v3_bridge_files(res, symbol=self.symbol)
            except Exception:
                pass

        hmm = res["hmm"]
        tra = res["tra_tcn"]
        meta = res["meta_smc"]
        sync = res["sync"]
        coh = res.get("coherence") or compute_v3_coherence(hmm, tra, meta, sync, res.get("causal_sr"))
        res["coherence"] = coh
        sr = dict(res.get("causal_sr") or {})
        cur_px = _ff(res.get("price"), 0.0)
        self._update_veto_banner()

        # ---------------- Col 1: HMM (V1 exact bars + coherent tactic) ----------------
        self._render_hmm_widgets(hmm)

        c_txt, c_col = format_hmm_micro_contrast(hmm["regime"], tra["direction"], meta["direction"])
        self.lbl_hmm_micro_contrast.setText(c_txt)
        self.lbl_hmm_micro_contrast.setStyleSheet(
            f"color:{c_col};font-size:10px;font-weight:bold;background-color:#161b22;"
            "border:1px solid #2d333b;border-radius:3px;padding:3px 5px;"
        )

        for rw, hd in zip(self.rows_hmm_h, hmm["horizons"]):
            rw.update_values(hd["signal"], hd["p_long"], hd["p_short"], hd["extra"])
        for rw, cr in zip(self.rows_compass, res.get("compass") or []):
            rw.update_values(cr["signal"], cr["p_long"], cr["p_short"], cr.get("tag", "—"))

        self.lbl_hmm_tactic.setText(f"Ajánlott taktika: <i>{coh['col1_tactic']}</i>")
        tr_pct = int(round(hmm["transition_prob"] * 100))
        dwell_txt = "hosszú fázis" if tr_pct >= 75 else ("közepes" if tr_pct >= 55 else "rövid/gyors")
        self.lbl_hmm_analysis.setText(
            f"• <b>Stabilitás:</b> A_ii=<b>{tr_pct}%</b> ({dwell_txt}) | Vol=<b>{hmm['vol']:.2f}σ</b> | "
            f"Entr=<b>{hmm['entropy_norm']*100:.0f}%</b> | Sim=<b>{hmm['smoothness']*100:.0f}%</b><br>"
            f"• <b>Terep:</b> {coh['col1_terrain']}"
        )

        # ---------------- Col 2: TRA-TCN MTF (L1: 32%) ----------------
        for rw, r in zip(self.rows_tra, tra["rows"]):
            rw.update_values(r["signal"], r["p_long"], r["p_short"], r["extra"])
        self.lbl_tra_votes.setText(tra["agreement"])
        t_col = "#389b5c" if tra["dir_int"] == 1 else ("#b84040" if tra["dir_int"] == -1 else "#4a525d")
        self.bar_tra_conf.setValue(max(8, min(100, tra["score"])))
        self.bar_tra_conf.setFormat(f"{tra['badge']} — L:{int(tra['p_long_w']*100)}% | S:{int(tra['p_short_w']*100)}%")
        self.bar_tra_conf.setStyleSheet(_pb_qss("#131517", t_col, "#f8fafc", t_col))

        by_tf = {r["tf"]: r for r in tra["rows"]}
        r1m, r2m, r3m, r5m, r10m = by_tf["1m"], by_tf["2m"], by_tf["3m"], by_tf["5m"], by_tf["10m"]
        s1, s2, s3, s5, s10 = r1m["signal"], r2m["signal"], r3m["signal"], r5m["signal"], r10m["signal"]
        sym_tag = self.profile.get("short_label", "BTC")

        # Coherent synergy badge (respects global HMM alarm / Meta conflict!)
        if coh["status"] in ("HMM_ALARM", "CONFLICT_VETO"):
            self.lbl_syn_badge.setText(coh["badge"])
            self.lbl_syn_badge.setStyleSheet(f"background-color:{coh['bg']};color:{coh['fg']};border:1.5px solid {coh['brd']};padding:2px 6px;border-radius:4px;font-weight:bold;font-size:10px;")
            self.lbl_syn_desc.setText(coh["col2_note"])
        elif s5 == "LONG" and s3 == "LONG":
            self.lbl_syn_badge.setText(f"💎 {sym_tag} LONG SZINERGIA")
            self.lbl_syn_badge.setStyleSheet("background-color:#142a1b;color:#86efac;border:1.5px solid #389b5c;padding:2px 6px;border-radius:4px;font-weight:bold;font-size:10px;")
            self.lbl_syn_desc.setText(f"✅ <b>5M ({int(r5m['p_long']*100)}%) + 3M ({int(r3m['p_long']*100)}%) egybehangzó LONG!</b> {coh['col2_note']}")
        elif s5 == "SHORT" and s3 == "SHORT":
            self.lbl_syn_badge.setText(f"💎 {sym_tag} SHORT SZINERGIA")
            self.lbl_syn_badge.setStyleSheet("background-color:#2e1619;color:#fca5a5;border:1.5px solid #b84040;padding:2px 6px;border-radius:4px;font-weight:bold;font-size:10px;")
            self.lbl_syn_desc.setText(f"✅ <b>5M ({int(r5m['p_short']*100)}%) + 3M ({int(r3m['p_short']*100)}%) egybehangzó SHORT!</b> {coh['col2_note']}")
        elif s1 == "LONG" and s2 == "LONG" and s5 != "SHORT":
            self.lbl_syn_badge.setText("⚡ GYORS SKALP LONG")
            self.lbl_syn_badge.setStyleSheet("background-color:#163321;color:#a7f3d0;border:1px solid #10b981;padding:2px 6px;border-radius:4px;font-weight:bold;font-size:10px;")
            self.lbl_syn_desc.setText(f"⚡ 1M ({int(r1m['p_long']*100)}%) + 2M mikro-flow LONG. {coh['col2_note']}")
        elif s1 == "SHORT" and s2 == "SHORT" and s5 != "LONG":
            self.lbl_syn_badge.setText("⚡ GYORS SKALP SHORT")
            self.lbl_syn_badge.setStyleSheet("background-color:#3b191d;color:#fecaca;border:1px solid #ef4444;padding:2px 6px;border-radius:4px;font-weight:bold;font-size:10px;")
            self.lbl_syn_desc.setText(f"⚡ 1M ({int(r1m['p_short']*100)}%) + 2M mikro-flow SHORT. {coh['col2_note']}")
        elif (s5 != "HOLD" and s3 != "HOLD" and s5 != s3) or (s1 != "HOLD" and s5 != "HOLD" and s1 != s5):
            self.lbl_syn_badge.setText("⚠️ SZÉTÁLLÓ IDŐSÍKOK")
            self.lbl_syn_badge.setStyleSheet("background-color:#3b2a1a;color:#ffb74d;border:1px solid #b36224;padding:2px 6px;border-radius:4px;font-weight:bold;font-size:10px;")
            self.lbl_syn_desc.setText("⚠️ TRA-TCN idősíkok ellentmondanak egymásnak — kivárás javasolt.")
        else:
            self.lbl_syn_badge.setText("⚪ SEMLEGES / CHOP")
            self.lbl_syn_badge.setStyleSheet("background-color:#232629;color:#90a4ae;border:1px solid #4d545b;padding:2px 6px;border-radius:4px;font-weight:bold;font-size:10px;")
            self.lbl_syn_desc.setText(coh["col2_note"])

        pt_5m = _ff(r5m.get("pt_price"), 0.0)
        sl_5m = _ff(r5m.get("sl_price"), 0.0)
        atr_5m = _ff(r5m.get("atr"), 50.0 if "BTC" in self.symbol else 2.0)
        pt_diff = abs(pt_5m - cur_px) if (pt_5m > 0 and cur_px > 0) else (1.9 * atr_5m)
        sl_diff = abs(sl_5m - cur_px) if (sl_5m > 0 and cur_px > 0) else (1.1 * atr_5m)
        pfx = "$" if self._decimals == 2 else ""
        if pt_5m > 0 and sl_5m > 0:
            self.lbl_tcn_pt_sl.setText(f"🎯 <b>5M Célárak:</b> PT:<b>{pfx}{pt_5m:.{self._decimals}f}</b> (+{pt_diff:.{self._decimals}f}) | SL:<b>{pfx}{sl_5m:.{self._decimals}f}</b> (-{sl_diff:.{self._decimals}f}) | RR:<b>1.73</b>")
        else:
            self.lbl_tcn_pt_sl.setText(f"🎯 <b>5M Célárak:</b> PT:1.9×ATR (+{pt_diff:.{self._decimals}f}) | SL:1.1×ATR (-{sl_diff:.{self._decimals}f}) | RR:<b>1.73</b>")
        self.lbl_tcn_timestop.setText(f"⏱ Időstop: <b>8 bár (40p)</b> | ATR(5M):<b>{atr_5m:.{self._decimals}f}</b> | 3M: <b>8 bár (24p)</b>")

        top_router = str(r5m.get("top_router_state", "FastTrend (25%)") or "FastTrend (25%)")
        rw_dict = r5m.get("router_weights") or {}
        try:
            r_pct = int(top_router.split("(")[1].replace("%)", ""))
        except Exception:
            r_pct = 50
        self.bar_tcn_router.setValue(max(5, min(100, r_pct)))
        if rw_dict and "FastTrend" in rw_dict:
            self.bar_tcn_router.setFormat(
                f"TRA 5M: FT:{int(_ff(rw_dict.get('FastTrend'))*100)}% MR:{int(_ff(rw_dict.get('MeanRev'))*100)}% "
                f"LS:{int(_ff(rw_dict.get('LiqSweep'))*100)}% SH:{int(_ff(rw_dict.get('Shock'))*100)}%"
            )
            self.bar_tcn_router.setStyleSheet(_pb_qss("#122017", "#2d5c3c", "#c5e1cf", "#389b5c"))
        else:
            self.bar_tcn_router.setFormat(f"TRA 5M: {top_router}")
            self.bar_tcn_router.setStyleSheet(_pb_qss("#1c1826", "#513d69", "#d8cce8", "#7c639e"))

        noise_pct = int(round(_ff(tra.get("avg_noise_pct"), 34.0)))
        self.bar_tcn_noise.setValue(max(5, min(100, noise_pct)))
        if noise_pct >= 50:
            self.bar_tcn_noise.setFormat(f"Zaj P_neut: {noise_pct}% (⚠️ ERŐS ZAJ — Óvatos!)")
            self.bar_tcn_noise.setStyleSheet(_pb_qss("#261416", "#7a2b2f", "#fde8e8", "#b84040"))
        elif noise_pct >= 38:
            self.bar_tcn_noise.setFormat(f"Zaj P_neut: {noise_pct}% (🟡 Vegyes zóna)")
            self.bar_tcn_noise.setStyleSheet(_pb_qss("#241c14", "#8c5b23", "#ffecb3", "#d4882c"))
        else:
            self.bar_tcn_noise.setFormat(f"Zaj P_neut: {noise_pct}% (🟢 Tiszta / Magas SNR)")
            self.bar_tcn_noise.setStyleSheet(_pb_qss("#122017", "#2d5c3c", "#c5e1cf", "#389b5c"))

        snr_note = "TILTOTT / erős zaj" if noise_pct >= 50 else ("szűrt óvatos" if noise_pct >= 38 else "tiszta jel")
        self.lbl_tcn_analysis.setText(
            f"• <b>Álláspont:</b> {coh['col2_note']}<br>"
            f"• <b>MTF kép:</b> 1m/2m:{s1}/{s2} | 3m/5m:{s3}/{s5} | 10m:{s10}<br>"
            f"• <b>Router &amp; SNR:</b> <b>{top_router.split('(')[0].strip()}</b> | P_neut=<b>{noise_pct}%</b> ({snr_note}) | RR 1.73"
        )
        self._update_tcn_dom_sync_label()

        # ---------------- Col 3: Meta MTF SMC (1m-15m) ----------------
        for rw, r in zip(self.rows_meta, meta["rows"]):
            rw.update_values(r["signal"], r["p_long"], r["p_short"], r["extra"])
        self.lbl_meta_votes.setText(meta["agreement"])
        m_col = "#389b5c" if meta["dir_int"] == 1 else ("#b84040" if meta["dir_int"] == -1 else "#4a525d")
        self.bar_meta_conf.setValue(max(8, min(100, meta["score"])))
        self.bar_meta_conf.setFormat(f"{meta['badge']} — L:{int(meta['p_long_w']*100)}% | S:{int(meta['p_short_w']*100)}%")
        self.bar_meta_conf.setStyleSheet(_pb_qss("#131517", m_col, "#f8fafc", m_col))

        self.lbl_sync_badge.setText(coh["badge"])
        self.lbl_sync_badge.setStyleSheet(f"background-color:{coh['bg']};color:{coh['fg']};border:1px solid {coh['brd']};padding:1px 6px;border-radius:3px;font-size:9px;font-weight:bold;")
        self.lbl_sync_desc.setText(coh["col3_note"])

        if meta["brief_html"]:
            self.lbl_meta_brief.setText(meta["brief_html"])
        else:
            self.lbl_meta_brief.setText(f"SMC kontextus: <b>{meta.get('smc_context', 'SMC')}</b> | Inferencia: {meta.get('latency_ms', 0.0):.1f} ms")

        # ---------------- Bottom Synthesis ----------------
        sup_p = _ff(sr.get("micro_s"), 0.0)
        res_p = _ff(sr.get("micro_r"), 0.0)
        d_sup = _ff(sr.get("dist_to_sup_atr"), 0.0)
        d_res = _ff(sr.get("dist_to_res_atr"), 0.0)
        self.lbl_sr_falak.setText(f"Támasz: <b>{pfx}{sup_p:.{self._decimals}f}</b> (-{d_sup:.1f} ATR) | Ellenállás: <b>{pfx}{res_p:.{self._decimals}f}</b> (+{d_res:.1f} ATR)")
        self.lbl_lat.setText(f"Inferencia: {res['latency_ms']:.1f} ms")
        self.lbl_bot_badge.setText(coh["badge"])
        self.lbl_bot_badge.setStyleSheet(f"background-color:{coh['bg']};color:{coh['fg']};border:1px solid {coh['brd']};padding:2px 8px;border-radius:3px;font-size:10px;font-weight:bold;")
        self.txt_summary.setHtml(
            f"{coh['bottom_html']}<br>"
            f"<span style='color:#94a3b8;'>Élő híd: V3 → BTC Parancsnok &amp; Szárnysegéd | "
            f"Kézi (szent): <b>{self._manual_count} db</b> | Segéd: <b>{self._wing_count} db</b></span>"
        )

    def _refresh_commander_and_ob_cards(
        self,
        tel: Optional[Dict[str, Any]],
        now_ts: float,
        nn_override: Optional[Dict[str, Any]] = None,
    ):
        btc = (tel or {}).get("btc_fa_lgbm_mcts") or {}
        tel_age = (now_ts - _ff((tel or {}).get("timestamp"), 0.0)) if tel else 9999.0
        trading_on = bool((tel or {}).get("trading_enabled", False))
        l2 = btc.get("l2_commander") or {}
        l3 = btc.get("l3_mcts") or {}
        l4 = btc.get("l4_units") or {}
        wm = (tel or {}).get("wingman") or {}
        if nn_override and nn_override.get("nn_fresh"):
            nn = nn_override
            nn_is_live = True
        elif tel_age <= 30.0 and trading_on and isinstance(btc.get("nn_ob"), dict) and btc["nn_ob"].get("nn_fresh"):
            nn = btc.get("nn_ob") or {}
            nn_is_live = True
        else:
            nn = {}
            nn_is_live = False

        if nn_is_live:
            rev_n = "Tető!" if _ff(nn.get("nn_p_top_rev")) >= 0.35 else ("Alj!" if _ff(nn.get("nn_p_bottom_rev")) >= 0.35 else "Normál")
            nn_line = (
                f"1p:<b>{_ff(nn.get('nn_edge_60s')):+.2f}</b> "
                f"3p:<b>{_ff(nn.get('nn_edge_180s')):+.2f}</b> "
                f"5p:<b>{_ff(nn.get('nn_edge_300s')):+.2f}</b> | "
                f"Forduló:{rev_n} ({_ff(nn.get('latency_ms')):.1f}ms)"
            )
        else:
            nn_line = "Mély-L2 TCN bemelegítés alatt"

        snap = extract_commander_snapshot(tel, now_ts=now_ts)
        if snap["state"] == "active":
            exec_tail = f" | {snap['exec_html']}" if snap["exec_plain"] else ""
            self.lbl_btc_cmd_status.setText(
                f"<b style='color:{snap['mode_col']};'>{snap['mode_label']}</b> | "
                f"<b style='color:{snap['pb_col']};'>{snap['pb']}</b> {snap['dir_pill']} "
                f"({snap['conf']:.0f}% {snap['blitz_tag']}{snap['lock_tag']}) | {snap['hmm_truth']['html_badge']}"
            )
            self.lbl_btc_cmd_meta.setText(
                f"MCTS:<b>{snap['mcts_arm']}</b> | DEFCON:<b>{snap['defcon_v']}</b> | "
                f"SL-Pajzs:<b>{snap['be_n']}</b> | Pilóta/Bot:<b>{int(wm.get('pilot_n', 0) or 0)}/{int(wm.get('wing_n', 0) or 0)}</b>{exec_tail}"
            )
            r_dir_v = int(l2.get("raid_dir", 0) or 0)
            r_lbl = "LONG▲" if r_dir_v > 0 else ("SHORT▼" if r_dir_v < 0 else "NINCS")
            b_lbl = "LONG▲" if snap["blitz_d"] > 0 else ("SHORT▼" if snap["blitz_d"] < 0 else "NINCS")
            doc = btc.get("doctrine") or {}
            stale_s = int(round(_ff(doc.get("stalemate_sec"), 0.0)))
            cvar_v = _ff(l3.get("cvar95"), 0.0)
            rsn_txt = ", ".join(snap["rsns"]) if snap["rsns"] else "alap rezsim"
            dec_s = l4.get("deception") or {}
            dec_act = max(_ff(dec_s.get("active_buy_hold_s"), 0.0), _ff(dec_s.get("active_sell_hold_s"), 0.0))
            dec_note = f" | ⏳Csapda:{int(round(dec_act))}s" if dec_act > 0 else ""
            self.lbl_cp_analysis.setText(
                f"• <b>Aktív bemenet:</b> SMC:<b>{snap['smc_b']}</b> | Comp:<b>{snap['comp_v']:+.2f}</b> Align:<b>{snap['align_v']:.2f}</b> | ATR:<b>${snap['atr_v']:.0f}</b><br>"
                f"• <b>Rajtaütés:</b> <span style='color:{snap['exec_col']};'>{snap['exec_plain'] or 'Készenlét'}</span> | Raid:<b>{r_lbl}</b> Blitz:<b>{b_lbl}</b> | BE-SL:<b>{snap['be_n']}</b><br>"
                f"• <b>Okok &amp; Kockázat:</b> {rsn_txt} | CVaR95:<b>{cvar_v:+.2f}$</b> | Állás:<b>{stale_s}s</b>{dec_note}<br>"
                f"• <b>30d Mély-L2 [INFO]:</b> {nn_line}"
            )
        elif snap["state"] == "stopped":
            self.lbl_btc_cmd_status.setText(f"<b style='color:{snap['mode_col']};'>{snap['mode_label']}</b> | {snap['hmm_truth']['html_badge']}")
            self.lbl_btc_cmd_meta.setText(f"Parancsnok szünetel | SMC:<b>{snap['smc_b']}</b> | {snap['mtf_txt']}")
            self.lbl_cp_analysis.setText(
                f"• <b>Állapot:</b> STOP / FIGYELÉS | SMC:<b>{snap['smc_b']}</b><br>"
                f"• <b>30d Mély-L2 [INFO]:</b> {nn_line}"
            )
        else:
            age_lbl = f"régi ({int(tel_age)}s)" if tel else "nincs aktív trader JSON"
            self.lbl_btc_cmd_status.setText(f"🎖️ <b>62d PARANCSNOK:</b> <span style='color:#f59e0b;'>{age_lbl}</span>")
            self.lbl_btc_cmd_meta.setText("Várakozás aktív Parancsnok telemetriára — DOM az élő L2 daemont olvassa.")
            self.lbl_cp_analysis.setText(
                "• <b>Parancsnoki napló:</b> Várakozás aktív helyi trader telemetriára.<br>"
                f"• <b>30d Mély-L2 [INFO]:</b> {nn_line}"
            )

        if nn_is_live:
            p60_b, p60_s = _ff(nn.get("nn_p_buy_60s"), 0.33), _ff(nn.get("nn_p_sell_60s"), 0.33)
            e60 = _ff(nn.get("nn_edge_60s"), p60_b - p60_s)
            self.row_ob_60s.update_values("LONG" if e60 >= 0.14 else ("SHORT" if e60 <= -0.14 else "HOLD"), p60_b, p60_s, f"E:{e60:+.2f}")

            p180_b, p180_s = _ff(nn.get("nn_p_buy_180s"), 0.33), _ff(nn.get("nn_p_sell_180s"), 0.33)
            e180 = _ff(nn.get("nn_edge_180s"), p180_b - p180_s)
            self._last_nn_ob_edge180 = e180
            self.row_ob_180s.update_values("LONG" if e180 >= 0.14 else ("SHORT" if e180 <= -0.14 else "HOLD"), p180_b, p180_s, f"E:{e180:+.2f}")

            e300 = _ff(nn.get("nn_edge_300s"), 0.0)
            p300_b, p300_s = float(np.clip(0.35 + 0.5 * e300, 0.05, 0.90)), float(np.clip(0.35 - 0.5 * e300, 0.05, 0.90))
            self.row_ob_300s.update_values("LONG" if e300 >= 0.14 else ("SHORT" if e300 <= -0.14 else "HOLD"), p300_b, p300_s, f"E:{e300:+.2f}")

            p_bot, p_top = _ff(nn.get("nn_p_bottom_rev"), 0.0), _ff(nn.get("nn_p_top_rev"), 0.0)
            rev_s = _ff(nn.get("nn_rev_signal"), p_bot - p_top)
            self.row_ob_rev.update_values("LONG" if rev_s >= 0.25 else ("SHORT" if rev_s <= -0.25 else "HOLD"), p_bot, p_top, f"{_ff(nn.get('latency_ms')):.1f}ms")
        else:
            self._last_nn_ob_edge180 = 0.0
            for rw in (self.row_ob_60s, self.row_ob_180s, self.row_ob_300s, self.row_ob_rev):
                rw.update_values("HOLD", 0.33, 0.33, "n/a")
        self._update_tcn_dom_sync_label()

    def apply_orderbook_snapshot(self, sig: Optional[Dict[str, Any]], l4_deception: Optional[Dict[str, Any]] = None):
        if not sig or not isinstance(sig, dict):
            self.lbl_ob_exch.setText("⚪ Nincs friss L2 Orderbook adat.")
            self.lbl_ob_analysis.setText("• <b>Intézményi Orderbook:</b> Várakozás az élő L2 adatokra.")
            return
        now_ts = time.time()
        age = max(0.0, now_ts - _ff(sig.get("ts"), now_ts))
        ex = int(_ff(sig.get("exchanges_live"), 0))
        tot_lv = int(_ff(sig.get("binance_lvls"))) + int(_ff(sig.get("bybit_lvls"))) + int(_ff(sig.get("okx_lvls")))
        fut_m = _ff(sig.get("futures_mid"), 0.0)
        ic_m = _ff(sig.get("ic_mid"), fut_m)
        bas_u = _ff(sig.get("basis_usd"), 0.0)
        b_dev = _ff(sig.get("basis_dev_usd"), 0.0)
        self.lbl_ob_exch.setText(f"<b>{ex} tőzsde</b> | {tot_lv} szint | Fut:{fut_m:,.1f} | IC:{ic_m:,.1f} | Bázis:<b>{bas_u:+.1f}</b> ({age:.0f}s)")

        wa_u = _ff(sig.get("whale_ask_usd"), 0.0)
        wb_u = _ff(sig.get("whale_bid_usd"), 0.0)
        if (self._prev_whale_ask_usd >= 15e6 and 0.0 < wa_u <= 0.55 * self._prev_whale_ask_usd) or (
            self._prev_whale_bid_usd >= 15e6 and 0.0 < wb_u <= 0.55 * self._prev_whale_bid_usd
        ):
            self._local_wall_pull_until = max(self._local_wall_pull_until, now_ts + 15.0)
        self._prev_whale_ask_usd, self._prev_whale_bid_usd = wa_u, wb_u

        dec = l4_deception or {}
        ui_pull_rem = max(0.0, self._local_wall_pull_until - now_ts, _ff(dec.get("ui_pull_hold_s")), _ff(dec.get("active_buy_hold_s")), _ff(dec.get("active_sell_hold_s")))
        flk_cnt = max(int(_ff(dec.get("flicker_ask_5m"))), int(_ff(dec.get("flicker_bid_5m"))))
        spoof = _ff(sig.get("spoof_pull_score"), 0.0)
        abs_s = _ff(sig.get("absorption_score"), 0.0)
        obi_n = _ff(sig.get("obi_0_25"), 0.0)
        obi_f = _ff(sig.get("obi_150_500"), 0.0)
        db = max(0.0, _ff(sig.get("deep_bid_btc_500"), 0.0))
        da = max(0.0, _ff(sig.get("deep_ask_btc_500"), 0.0))
        imb500 = (db - da) / max(1.0, db + da + 1.0)
        diff_btc = db - da

        if ui_pull_rem > 0.0:
            self.lbl_ob_trap.setText(f"⏳ FÉLREVEZETÉS ({int(round(ui_pull_rem))}s)")
            self.lbl_ob_trap.setStyleSheet("background-color:#3a1a2e;color:#f9a8d4;border:1px solid #ec4899;padding:1px 6px;border-radius:3px;font-size:9px;font-weight:bold;")
            self.lbl_ob_verdict.setText("Kamu fal elrántás gyanú — kivárás!")
        elif flk_cnt >= 2:
            self.lbl_ob_trap.setText(f"🎭 VILLOGÓ FAL ({flk_cnt}×/5p)")
            self.lbl_ob_trap.setStyleSheet("background-color:#3b2a1a;color:#fde047;border:1px solid #f59e0b;padding:1px 6px;border-radius:3px;font-size:9px;font-weight:bold;")
            self.lbl_ob_verdict.setText("Gyakran mozgatott falak — zajos könyv!")
        elif abs(spoof) >= 0.35:
            self.lbl_ob_trap.setText("🚨 SPOOF VETO!")
            self.lbl_ob_trap.setStyleSheet("background-color:#3a1216;color:#fca5a5;border:1px solid #ef4444;padding:1px 6px;border-radius:3px;font-size:9px;font-weight:bold;")
            self.lbl_ob_verdict.setText(f"Erős kamu fal gyanú ({spoof:+.2f}) — ne ugorj utána!")
        elif abs(obi_n - obi_f) >= 0.35 or abs(abs_s) >= 0.35:
            self.lbl_ob_trap.setText("⚠️ SEKÉLY-VS-MÉLY")
            self.lbl_ob_trap.setStyleSheet("background-color:#3b2a1a;color:#fde047;border:1px solid #f59e0b;padding:1px 6px;border-radius:3px;font-size:9px;font-weight:bold;")
            self.lbl_ob_verdict.setText(f"Eltérés a sekély és mély könyv között ({diff_btc:+.0f} BTC)")
        else:
            self.lbl_ob_trap.setText("✅ DOM TISZTA")
            self.lbl_ob_trap.setStyleSheet("background-color:#14281b;color:#86efac;border:1px solid #389b5c;padding:1px 6px;border-radius:3px;font-size:9px;font-weight:bold;")
            self.lbl_ob_verdict.setText(
                f"🟢 Vevői túlsúly (+{diff_btc:.0f}B)" if imb500 >= 0.14 else (f"🔴 Eladói túlsúly ({diff_btc:+.0f}B)" if imb500 <= -0.14 else f"⚖️ Kiegyensúlyozott ({diff_btc:+.0f}B)")
            )

        self.lbl_ob_mid.setText(f"══ IC: {ic_m:,.1f} | Spr: ${_ff(sig.get('ic_spread')):.1f} | B/A: {db:.0f}/{da:.0f}B ══")
        lad = sig.get("dom_ladder") or {}
        asks = list(lad.get("asks") or [])
        bids = list(lad.get("bids") or [])
        max_b = max([_ff(x.get("btc"), 0.0) for x in asks + bids] + [1.0])
        for i, rw in enumerate(self.ob_ask_rows):
            if i < len(asks):
                it = asks[i]
                bt = _ff(it.get("btc"))
                rw.set_data(str(it.get("band", "")), int(_ff(it.get("lo"))), int(_ff(it.get("hi"))), bt, _ff(it.get("usd_m")), int(bt / max_b * 100), is_wall=bt >= 0.75 * max_b)
            else:
                rw.set_data("—", 0, 0, 0.0, 0.0, 0)
        for i, rw in enumerate(self.ob_bid_rows):
            if i < len(bids):
                it = bids[i]
                bt = _ff(it.get("btc"))
                rw.set_data(str(it.get("band", "")), int(_ff(it.get("lo"))), int(_ff(it.get("hi"))), bt, _ff(it.get("usd_m")), int(bt / max_b * 100), is_wall=bt >= 0.75 * max_b)
            else:
                rw.set_data("—", 0, 0, 0.0, 0.0, 0)

        bw = lad.get("top_bid_walls") or []
        aw = lad.get("top_ask_walls") or []
        self.lbl_bid_walls.setText("🟢 <b>VEVŐI FALAK</b><br>" + ("<br>".join(f"• {_ff(w.get('px')):,.0f} (${_ff(w.get('usd_m')):.1f}M)" for w in bw[:3]) or "—"))
        self.lbl_ask_walls.setText("🔴 <b>ELADÓI FALAK</b><br>" + ("<br>".join(f"• {_ff(w.get('px')):,.0f} (${_ff(w.get('usd_m')):.1f}M)" for w in aw[:3]) or "—"))

        cvd5, cvd15, cvd60 = _ff(sig.get("cvd_5s_btc")), _ff(sig.get("cvd_15s_btc")), _ff(sig.get("cvd_60s_btc"))
        lqs_k, lql_k = _ff(sig.get("liq_short_30s_usd")) / 1e3, _ff(sig.get("liq_long_30s_usd")) / 1e3
        self.lbl_ob_flow.setText(f"CVD 5/15/60s: <b>{cvd5:+.1f}/{cvd15:+.1f}/{cvd60:+.1f}B</b> | Liq S/L: <b>${lqs_k:.0f}k/${lql_k:.0f}k</b>")
        self.lbl_ob_metrics.setText(f"OBI: <b>{obi_n:+.2f}/{obi_f:+.2f}</b> | BTC500:<b>{imb500:+.2f}</b> | Spoof:<b>{spoof:+.2f}</b> | Abs:<b>{abs_s:+.2f}</b>")

        div_val = obi_n - obi_f
        if div_val >= 0.30 and imb500 <= -0.10:
            div_s = "<b style='color:#f87171;'>Fent mély eladás</b>, alul sekély csali!"
        elif div_val <= -0.30 and imb500 >= 0.10:
            div_s = "<b style='color:#4ade80;'>Alul mély támasz</b>, felül sekély csali!"
        else:
            div_s = f"Egységes mélység ({obi_n:+.2f} / {obi_f:+.2f})"
        self.lbl_ob_analysis.setText(
            f"• <b>Sekély vs Mély:</b> {div_s} | Abs:<b>{abs_s:+.2f}</b> Spoof:<b>{spoof:+.2f}</b><br>"
            f"• <b>Bázis &amp; Liq:</b> Bázis:<b>{bas_u:+.1f}$</b> (dev:{b_dev:+.1f}$) | Villogás:<b>{flk_cnt}×/5p</b><br>"
            f"• <b>Megjegyzés:</b> Futures könyv tájékoztató — fő irányt a 6-HMM + TRA-TCN + Meta SMC adja."
        )

    def _refresh_external_state(self):
        now_ts = time.time()
        if WINGMAN_STATUS_PATH.exists():
            try:
                st = json.loads(WINGMAN_STATUS_PATH.read_text(encoding="utf-8"))
                self._owned_tickets = {int(t) for t in (st.get("owned_tickets") or [])}
            except Exception:
                pass

        sig = None
        if SIGINT_PATH.exists():
            try:
                sig = json.loads(SIGINT_PATH.read_text(encoding="utf-8"))
            except Exception:
                sig = None

        live_nn: Optional[Dict[str, Any]] = None
        if (
            sig
            and isinstance(sig, dict)
            and (now_ts - _ff(sig.get("ts"), 0.0)) <= 10.0
            and self._ob_seq_engine is not None
            and getattr(self._ob_seq_engine, "loaded", False)
        ):
            try:
                sig_feed = dict(sig)
                sig_feed["fresh"] = True
                pred = self._ob_seq_engine.update_and_predict(
                    sig_feed,
                    now_ts=now_ts,
                    ic_bid=_ff(self._last_raw_hud.get("bid")),
                    ic_ask=_ff(self._last_raw_hud.get("ask")),
                )
                if isinstance(pred, dict) and pred.get("nn_fresh"):
                    live_nn = pred
                    self._last_nn_ob = pred
            except Exception as e:
                print(f"[RadarV3] 30d OB eval hiba: {e}", flush=True)

        tel = None
        for tp in TELEMETRY_PATHS:
            if tp.exists():
                try:
                    tel = json.loads(tp.read_text(encoding="utf-8"))
                    break
                except Exception:
                    continue
        self._last_tel = tel
        self._refresh_commander_and_ob_cards(tel, now_ts, nn_override=live_nn)

        l4_dec = (((tel or {}).get("btc_fa_lgbm_mcts") or {}).get("l4_units") or {}).get("deception") or {}
        self.apply_orderbook_snapshot(sig, l4_deception=l4_dec)

    def closeEvent(self, event):
        if self.state_timer.isActive():
            self.state_timer.stop()
        if self.worker is not None:
            self.worker.stop()
        if self.eval_worker is not None:
            self.eval_worker.stop()
        event.accept()


def main():
    parser = argparse.ArgumentParser(description="V3 Hibrid Pilóta-Radar Panel (csak olvasás)")
    parser.add_argument("--symbol", default="BTCUSD")
    args = parser.parse_args()
    app = QApplication(sys.argv)
    win = RadarV3Window(symbol=args.symbol, start_workers=True)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
