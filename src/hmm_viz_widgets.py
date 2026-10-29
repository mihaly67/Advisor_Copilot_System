#!/usr/bin/env python3
"""
HMM Vizualizációs Widget-ek — Scalper Copilot HMM Rich Panel-hez.

Ezek a widget-ek a hmm_viz_panel.py Tab-jait töltik ki.
Minden widget önálló QWidget, amit QPainter-rel rajzol (preattentív színkódolás).

FÁJLOK:
  hmm_viz_widgets.py   — widget osztályok (ez a fájl)
  hmm_viz_panel.py     — fő ablak, ami a widget-eket használja

WIDGET-EK (fokozatos fejlesztés):
  PosteriorCircleWidget — γ_t kördiagram + dq/dt vektor nyíl (Tab 1)
  TimelineWidget        — folyamat timeline színgradiens (Tab 2, jövő)
  EntropyWidget         — entrópia/KL/surprise görbe (Tab 3, jövő)
  SankeyWidget         — Sankey átmenet + Gauss 3D (Tab 4, jövő)
"""
import numpy as np
from PyQt5.QtWidgets import QWidget
from PyQt5.QtCore import Qt, QTimer, QRectF, QPointF
from PyQt5.QtGui import (QPainter, QColor, QPen, QBrush, QFont, QPainterPath,
                           QRadialGradient, QLinearGradient, QPolygonF)

# ─── ÁLLAPOT KONFIG (XAUUSD/BTCUSD azonos — 6 állapot, bear→bull skála) ───
# state_names: emberi nevek a rangsor szerint (bear=legtöbb return negatív → bull=legpozitívabb)
STATE_NAMES = ['bear', 'mild_bear', 'flat_down', 'flat_up', 'mild_bull', 'bull']
# state_order: Viterbi state index → rangsor pozíció (0=bear, 5=bull)
# A detector state_order-je: rang i → Viterbi state_order[i]
STATE_ORDER = [5, 1, 4, 0, 3, 2]
# Állapot színek a rangsor szerint (piros→szürke→zöld gradiens, preattentív)
STATE_COLORS = ['#ff4444', '#ff8844', '#888888', '#aaaaaa', '#44ff88', '#00ff44']
# bull_score: rang i → -1 (bear) ... +1 (bull), a dq/dt vektor vetítéséhez
BULL_SCORE = [-1.0, -0.6, -0.2, 0.2, 0.6, 1.0]


def _viterbi_to_rang(viterbi_idx):
    """Viterbi state index → rangsor pozíció (0=bear, 5=bull)."""
    try:
        return STATE_ORDER.index(viterbi_idx)
    except ValueError:
        return 0


class PosteriorCircleWidget(QWidget):
    """γ_t posterior kördiagram + dq/dt vektor nyíl.

    Preattentív vizualizáció a folyamat irányhoz:
    - 6 szektor kördiagram: γ_t valószínűségek (szög = valószínűség)
    - Színek: piros (bear) → szürke (flat) → zöld (bull)
    - dq/dt vektor nyíl a kör közepéről kifelé: MERRE MOZOG a posterior
    - Nyíl szín: kék (normál), sárga (hirtelen), PIROS (csapda/megszakadás)
    - Központi label: legvalószínűbb állapot neve + %
    - TRAP esetén: piros pulzáló keret (preattentív figyelmeztetés)
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(400, 400)
        self.setStyleSheet("background-color: #0d0d0d;")
        # Adat cache
        self._gamma = np.array([1/6] * 6)        # uniform default
        self._dq_speed = 0.0
        self._dq_direction = [0.0] * 6
        self._curr_state = 0
        self._curr_state_name = '---'
        self._state_confidence = 0.0
        self._is_interrupted = False
        self._is_building = False
        self._is_dissolving = False
        # Pulzálás a TRAP jelzéshez (QTimer animálja a keret átlátszóságát)
        self._pulse_phase = 0.0
        self._pulse_timer = QTimer(self)
        self._pulse_timer.timeout.connect(self._on_pulse)
        self._pulse_timer.start(50)  # 20fps pulzálás

    def _on_pulse(self):
        """Pulzálás frissítése — csak a TRAP esetén látható."""
        if self._is_interrupted:
            self._pulse_phase = (self._pulse_phase + 0.15) % (2 * np.pi)
            self.update()
        # Ha nincs TRAP, nem frissítünk (spórolunk)

    def set_data(self, gamma, dq_speed, dq_direction, curr_state,
                  curr_state_name, state_confidence,
                  is_interrupted=False, is_building=False, is_dissolving=False):
        """Adat frissítése a ZMQ üzenetből."""
        if gamma and len(gamma) == 6:
            self._gamma = np.array(gamma, dtype=float)
        self._dq_speed = float(dq_speed or 0.0)
        self._dq_direction = list(dq_direction) if dq_direction else [0.0] * 6
        self._curr_state = int(curr_state) if curr_state is not None else 0
        self._curr_state_name = curr_state_name or '---'
        self._state_confidence = float(state_confidence or 0.0)
        self._is_interrupted = bool(is_interrupted)
        self._is_building = bool(is_building)
        self._is_dissolving = bool(is_dissolving)
        self.update()

    def paintEvent(self, event):
        """Fő rajzolás — háttér + TRAP keret + kördiagram + vektor + címkék."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        cx, cy = w / 2, h / 2
        radius = min(w, h) * 0.38  # sugár a kördiagramhoz

        # 1. Háttér
        painter.fillRect(self.rect(), QColor('#0d0d0d'))

        # 2. TRAP pulzáló keret (preattentív figyelmeztetés)
        if self._is_interrupted:
            pulse = 0.5 + 0.5 * np.sin(self._pulse_phase)
            trap_alpha = int(120 + 100 * pulse)
            painter.setPen(QPen(QColor(255, 0, 0, trap_alpha), 4))
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(self.rect().adjusted(2, 2, -2, -2))

        # 3. Kördiagram szektorok
        self._draw_pie(painter, cx, cy, radius)

        # 4. dq/dt vektor nyíl
        self._draw_vector(painter, cx, cy, radius)

        # 5. Címkék (szektor nevek + központi)
        self._draw_labels(painter, cx, cy, radius)

    def _draw_pie(self, painter, cx, cy, radius):
        """6 szektor kördiagram — γ_t alapján, state_names sorrendjében (bear→bull)."""
        # A szektorokat a rangsor szerint rajzoljuk (bear=első, bull=utolsó)
        # gamma Viterbi index alapján van, state_order alapján rendeljük ranghoz
        total = float(self._gamma.sum())
        if total <= 0:
            total = 1.0
        # Kezdő szög: fent (90° a Qt-ban, de -90° a 0°-tól)
        # Óra járásával: bear fent, bull lent (bull = jó = fent konvenció miatt felcseréljük)
        start_angle = 90 * 16  # Qt 1/16 fok
        for rang in range(6):
            viterbi_idx = STATE_ORDER[rang]
            prob = float(self._gamma[viterbi_idx]) / total
            span = int(prob * 360 * 16)
            if span > 0:
                color = QColor(STATE_COLORS[rang])
                # Aktív állapot = telítettebb szín
                if viterbi_idx == self._curr_state:
                    color = color.lighter(130)
                else:
                    color = color.darker(150)
                painter.setBrush(QBrush(color))
                painter.setPen(QPen(QColor('#222'), 1))
                painter.drawPie(QRectF(cx - radius, cy - radius,
                                         2 * radius, 2 * radius),
                                 start_angle, -span)  # negatív = óra járás
            start_angle -= span

    def _draw_vector(self, painter, cx, cy, radius):
        """dq/dt vektor nyíl — a kör közepéről kifelé, preattentív színkódolás."""
        if self._dq_speed < 0.001:
            return  # nincs mozgás
        # A dq/dt vektor 6-dimenziós — vetítsük 2D-re a bull_score alapján
        # x = bull irányú mozgás (dq_dt * bull_score[rang]) súlyozott
        # y = változás nagysága (dq_speed)
        dx_total, dy_total = 0.0, 0.0
        for rang in range(6):
            viterbi_idx = STATE_ORDER[rang]
            dq_i = float(self._dq_direction[viterbi_idx]) if viterbi_idx < len(self._dq_direction) else 0.0
            # x: bull_score alapján (bear=bal, bull=jobb)
            dx_total += dq_i * BULL_SCORE[rang]
            # y: bármelyik állapot változása hozzájárul (de jellemzően 1-2 állapoté)
            dy_total += abs(dq_i) * 0.3  # kisebb súly
        # Normalizálás és skálázás a sugárhoz
        vec_len = np.sqrt(dx_total**2 + dy_total**2)
        if vec_len < 0.001:
            return
        # Irány: dx=jobb(bull), dy=le (mindig lefelé mutat a változás)
        # Skála: dq_speed * radius (max 0.8 * radius)
        arrow_len = min(0.8, self._dq_speed * 2.5) * radius
        dx = (dx_total / vec_len) * arrow_len
        dy = (dy_total / vec_len) * arrow_len
        # Szín: kék (normál), sárga (hirtelen > 0.15), PIROS (csapda)
        if self._is_interrupted:
            color = QColor('#ff0000')
            pen_width = 4
        elif self._dq_speed > 0.15:
            color = QColor('#ffcc00')
            pen_width = 3
        else:
            color = QColor('#66ccff')
            pen_width = 2.5
        # Nyíl rajzolása
        painter.setPen(QPen(color, pen_width, Qt.SolidLine, Qt.RoundCap))
        end_x, end_y = cx + dx, cy + dy
        painter.drawLine(QPointF(cx, cy), QPointF(end_x, end_y))
        # Nyílhegy (háromszög)
        head_size = 12
        angle = np.arctan2(dy, dx)
        head_path = QPainterPath()
        head_path.moveTo(end_x, end_y)
        head_path.lineTo(end_x - head_size * np.cos(angle - 0.5),
                          end_y - head_size * np.sin(angle - 0.5))
        head_path.lineTo(end_x - head_size * np.cos(angle + 0.5),
                          end_y - head_size * np.sin(angle + 0.5))
        head_path.closeSubpath()
        painter.setBrush(QBrush(color))
        painter.setPen(Qt.NoPen)
        painter.drawPath(head_path)

    def _draw_labels(self, painter, cx, cy, radius):
        """Szektor nevek a körön kívül + központi label (állapot + % + flag)."""
        # 1. Szektor nevek (6 állapot, a szektor közepén kívül)
        label_radius = radius + 28
        for rang in range(6):
            # Szektor közepének szöge: 90° - (rang + 0.5) * 60° (óra járás)
            angle_deg = 90 - (rang + 0.5) * 60
            angle_rad = np.radians(angle_deg)
            lx = cx + label_radius * np.cos(angle_rad)
            ly = cy - label_radius * np.sin(angle_rad)
            # Szöveg
            name = STATE_NAMES[rang]
            viterbi_idx = STATE_ORDER[rang]
            prob = float(self._gamma[viterbi_idx])
            color = QColor(STATE_COLORS[rang])
            if viterbi_idx == self._curr_state:
                color = color.lighter(140)
                font_size, weight = 11, QFont.Bold
            else:
                color = color.darker(180)
                font_size, weight = 9, QFont.Normal
            painter.setFont(QFont('DejaVu Sans', font_size, weight))
            painter.setPen(QPen(color))
            painter.drawText(QPointF(lx - 40, ly + 4),
                              f"{name} {prob*100:.0f}%")

        # 2. Központi kör (sötét háttér a label-nek)
        inner_r = radius * 0.32
        painter.setBrush(QBrush(QColor(13, 13, 13, 220)))
        painter.setPen(QPen(QColor('#333'), 1))
        painter.drawEllipse(QPointF(cx, cy), inner_r, inner_r)

        # 3. Központi label: állapot név + valószínűség
        curr_rang = _viterbi_to_rang(self._curr_state)
        curr_color = QColor(STATE_COLORS[curr_rang])
        painter.setFont(QFont('DejaVu Sans', 14, QFont.Bold))
        painter.setPen(QPen(curr_color))
        painter.drawText(QRectF(cx - inner_r, cy - inner_r - 5,
                                  2 * inner_r, 20),
                          Qt.AlignCenter, self._curr_state_name)
        painter.setFont(QFont('DejaVu Sans', 12, QFont.Bold))
        painter.setPen(QPen(QColor('#ffffff')))
        painter.drawText(QRectF(cx - inner_r, cy + 5,
                                  2 * inner_r, 20),
                          Qt.AlignCenter, f"{self._state_confidence*100:.0f}%")

        # 4. Build/Dissolving/TRAP indicator (kisebb, a név alatt)
        indicator = ''
        ind_color = QColor('#666')
        if self._is_interrupted:
            indicator = '⚠TRAP'
            ind_color = QColor('#ff0000')
        elif self._is_building:
            indicator = '⬆BUILD'
            ind_color = QColor('#00ff88')
        elif self._is_dissolving:
            indicator = '⬇DISS'
            ind_color = QColor('#ff8800')
        if indicator:
            painter.setFont(QFont('DejaVu Sans', 9, QFont.Bold))
            painter.setPen(QPen(ind_color))
            painter.drawText(QRectF(cx - inner_r, cy + 24,
                                      2 * inner_r, 16),
                              Qt.AlignCenter, indicator)


# ─── pyqtgraph alapú görbe widget-ek (Tab 3 — entrópia/KL/surprise + kaszkád) ───
import pyqtgraph as pg
from collections import deque
from PyQt5.QtWidgets import QVBoxLayout, QLabel


class EntropyKLWidget(QWidget):
    """Tab 3: H(t), KL(t), S(t) görbék + anomaly kaszkád (LL/trans/osc).

    pyqtgraph alapú scrolling görbék a process dynamics időbeli alakulásához.

    FELSŐ PLOT — 3 görbe (model bizonytalanság + anomália mutatók):
      • H(t) = posterior entrópia [0..1] — sárga, küszöb 0.70 (bizonytalan felett)
      • KL(t) = D_KL(γ_t‖π*) — piros, küszöb 0.50 (anomália felett)
      • S(t) = D_KL(γ_t‖γ_{t-1}) Bayesian surprise — kék, küszöb 0.50 (rezsim váltás felett)

    ALSÓ PLOT — anomaly kaszkád (3 komponens, amiből:
      anomaly_score = W_LL·LL + W_TRANS·TRANS + W_OSC·OSC):
      • LL score (zöld) — log-likelihood alapú (modell meglepetés)
      • Trans score (kék) — állapotátmenet ritkasága (ritka ugrás = gyanús)
      • Osc score (lila) — oszcilláció (gyors állapotváltás = zaj)

    Rolling buffer: 200 HMM frissítés (utolsó ~42 másodperc scalpingnál).
    Hold-mode: a panel csak valódi HMM frissítésnél hívja set_data-t.
    """
    BUF_SIZE = 200
    H_THRESHOLD = 0.70
    KL_THRESHOLD = 0.50
    S_THRESHOLD = 0.50

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet("background-color: #0d0d0d;")
        # Rolling buffer (deque maxlen → automatikusan eldobja a régit)
        self._H = deque(maxlen=self.BUF_SIZE)
        self._KL = deque(maxlen=self.BUF_SIZE)
        self._S = deque(maxlen=self.BUF_SIZE)
        self._ll = deque(maxlen=self.BUF_SIZE)
        self._trans = deque(maxlen=self.BUF_SIZE)
        self._osc = deque(maxlen=self.BUF_SIZE)
        self._level = 'normal'
        self._anomaly_score = 0.0
        pg.setConfigOptions(antialias=True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        # === FELSŐ plot — H/KL/S görbék ===
        self._plot1 = pg.PlotWidget(background='#0d0d0d')
        self._plot1.showGrid(x=True, y=True, alpha=0.15)
        self._plot1.setLabel('left', 'Érték [0..1]')
        self._plot1.setLabel('bottom', 'HMM frissítés sorszáma')
        self._plot1.setTitle('Posterior entrópia H(t) + KL + Surprise',
                              color='#00d2ff', size='10pt')
        self._plot1.addLegend(offset=(10, 10))
        self._H_curve = self._plot1.plot(pen=pg.mkPen('#ffcc00', width=2),
                                          name='H (entrópia/bizonytalanság)')
        self._KL_curve = self._plot1.plot(pen=pg.mkPen('#ff4444', width=2),
                                           name='KL (normától eltérés)')
        self._S_curve = self._plot1.plot(pen=pg.mkPen('#66ccff', width=2),
                                          name='S (Bayesian surprise)')
        self._plot1.addItem(pg.InfiniteLine(pos=self.H_THRESHOLD, angle=0,
                                            pen=pg.mkPen('#ffcc00', style=Qt.DashLine, width=1)))
        self._plot1.addItem(pg.InfiniteLine(pos=self.KL_THRESHOLD, angle=0,
                                            pen=pg.mkPen('#ff4444', style=Qt.DashLine, width=1)))
        self._plot1.setYRange(0, 1.05)
        layout.addWidget(self._plot1, stretch=3)
        # === ALSÓ plot — anomaly kaszkád (LL/Trans/Osc komponensek) ===
        self._plot2 = pg.PlotWidget(background='#0d0d0d')
        self._plot2.showGrid(x=True, y=True, alpha=0.15)
        self._plot2.setLabel('left', 'Komponens [0..1]')
        self._plot2.setLabel('bottom', 'HMM frissítés sorszáma')
        self._plot2.setTitle('Anomaly kaszkád — LL / Trans / Osc',
                              color='#00d2ff', size='10pt')
        self._plot2.addLegend(offset=(10, 10))
        self._ll_curve = self._plot2.plot(pen=pg.mkPen('#44ff88', width=2),
                                          name='LL (log-likelihood meglepetés)')
        self._trans_curve = self._plot2.plot(pen=pg.mkPen('#66ccff', width=2),
                                              name='Trans (átmenet ritkasága)')
        self._osc_curve = self._plot2.plot(pen=pg.mkPen('#aa44ff', width=2),
                                            name='Osc (oszcilláció)')
        self._plot2.setYRange(0, 1.05)
        layout.addWidget(self._plot2, stretch=2)
        # === Info label (aktuális értékek, preattentív színkódolás) ===
        self._info = QLabel('⏳ Várakozás ZMQ adatra...')
        self._info.setTextFormat(Qt.RichText)
        self._info.setStyleSheet(
            'color: #66ccff; font-size: 12px; font-weight: bold; padding: 6px 10px; '
            'background-color: #111122; border: 1px solid #3366aa; border-radius: 4px;')
        layout.addWidget(self._info)

    def set_data(self, H, KL, S, score_ll, score_trans, score_osc,
                  anomaly_score=0.0, anomaly_level='normal'):
        """Adat frissítése a ZMQ üzenetből (1 valódi HMM frissítés = 1 hívás).

        A panel csak `not is_no_pred` esetén hívja — no-prediction tick-eknél nem
        appendálunk (különben a görbe "felfújjuk" azonos értékekkel).
        """
        self._H.append(float(H))
        self._KL.append(float(KL))
        self._S.append(float(S))
        self._ll.append(float(score_ll))
        self._trans.append(float(score_trans))
        self._osc.append(float(score_osc))
        self._anomaly_score = float(anomaly_score)
        self._level = anomaly_level or 'normal'
        self._refresh()

    def _refresh(self):
        """Görbék újrarajzolása a rolling buffer-ből."""
        n = len(self._H)
        x = list(range(n))
        self._H_curve.setData(x, list(self._H))
        self._KL_curve.setData(x, list(self._KL))
        self._S_curve.setData(x, list(self._S))
        self._ll_curve.setData(x, list(self._ll))
        self._trans_curve.setData(x, list(self._trans))
        self._osc_curve.setData(x, list(self._osc))
        # Auto-scroll: az utolsó N pont mindig látható (az új adatok követik)
        visible = min(n, 100)
        x_min = max(0, n - visible)
        x_max = max(1, n - 1)
        self._plot1.setXRange(x_min, x_max, padding=0.02)
        self._plot2.setXRange(x_min, x_max, padding=0.02)
        self._update_info()

    def _update_info(self):
        """Info label frissítése — preattentív színkódolás a küszöbértékek szerint."""
        if not self._H:
            return
        H = self._H[-1]
        KL = self._KL[-1]
        S = self._S[-1]
        ll = self._ll[-1]
        tr = self._trans[-1]
        osc = self._osc[-1]
        # Színek küszöb szerint (kék=ok, sárga=figyelem, piros=veszély)
        H_col = '#ffcc00' if H > self.H_THRESHOLD else '#66ccff'
        KL_col = '#ff4444' if KL > self.KL_THRESHOLD else '#66ccff'
        S_col = '#ff4444' if S > self.S_THRESHOLD else '#66ccff'
        # Anomália szint ikon
        lvl_emoji = {'normal': '🟢', 'warning': '🟡', 'critical': '🔴'}.get(self._level, '⚪')
        # Kaszkád dominancia (melyik komponens a legnagyobb → anomália típus)
        scores = {'LL': ll, 'Trans': tr, 'Osc': osc}
        dominant = max(scores, key=scores.get)
        # HTML format — mind a 6 érték egy sorban
        self._info.setText(
            f"{lvl_emoji} "
            f"H:<span style='color:{H_col}'>{H:.2f}</span> "
            f"KL:<span style='color:{KL_col}'>{KL:.2f}</span> "
            f"S:<span style='color:{S_col}'>{S:.2f}</span> "
            f"| kaszkád: "
            f"LL:<span style='color:#44ff88'>{ll:.2f}</span> "
            f"Tr:<span style='color:#66ccff'>{tr:.2f}</span> "
            f"Osc:<span style='color:#aa44ff'>{osc:.2f}</span> "
            f"| <b style='color:#00d2ff'>{dominant}</b> dominál "
            f"(score:{self._anomaly_score:.2f})")


# ─── pyqtgraph alapú Timeline widget (Tab 2 — állapot idősor + dq/dt + TRAP) ───


class TimelineWidget(QWidget):
    """Tab 2: állapot idősor színgradiens + dq/dt sebesség + BUILD/DISS/TRAP jelölők.

    pyqtgraph alapú 3 szintű vizualizáció a process dynamics időbeli alakulásához:

    FELSŐ PLOT — állapot idősor (színgradiens heatmap, 1 sor, 6 szín):
      Minden HMM frissítés egy cella — cella színe = aktuális állapot színe
      (piros=bear → szürke=flat → zöld=bull), áttetszőség = konfidencia.
      Így egy pillantás alatt látod az állapotok időbeli egymásutánját.

    KÖZÉPSŐ PLOT — dq/dt sebesség görbe:
      dq_speed értékek időben, küszöb 0.15 felett sárga (hirtelen változás).

    ALSÓ PLOT — BUILD/DISS/TRAP jelölők (függőleges vonalak):
      • Zöld függőleges vonal = BUILD (felépülő trend)
      • Narancs függőleges vonal = DISS (lefolyó trend)
      • Piros vastag függőleges vonal = ⚠TRAP (megszakadó átmenet — manipuláció!)

    Rolling buffer: 200 HMM frissítés (~42 másodperc scalpingnál).
    Hold-mode: csak valódi HMM frissítésnél appendálunk.
    """
    BUF_SIZE = 200
    DQ_THRESHOLD = 0.15

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet("background-color: #0d0d0d;")
        # Rolling buffer
        self._state = deque(maxlen=self.BUF_SIZE)      # állapot rang index [0..5]
        self._conf = deque(maxlen=self.BUF_SIZE)       # konfidencia [0..1]
        self._dq_speed = deque(maxlen=self.BUF_SIZE)   # dq_speed érték
        self._is_building = deque(maxlen=self.BUF_SIZE)
        self._is_dissolving = deque(maxlen=self.BUF_SIZE)
        self._is_interrupted = deque(maxlen=self.BUF_SIZE)
        pg.setConfigOptions(antialias=True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        # === FELSŐ plot — állapot idősor színgradiens ===
        self._plot_state = pg.PlotWidget(background='#0d0d0d')
        self._plot_state.showGrid(x=True, y=False, alpha=0.15)
        self._plot_state.setLabel('bottom', 'HMM frissítés sorszáma')
        self._plot_state.setTitle('Állapot idősor (szín = állapot, árnyalat = konfidencia)',
                                    color='#00d2ff', size='10pt')
        self._plot_state.setYRange(-0.5, 5.5)
        # Y-tengely: állapot nevek (bear=0 → bull=5)
        ticks = [[(i, STATE_NAMES[i]) for i in range(6)]]
        self._plot_state.getAxis('left').setTicks(ticks)
        # Heatmap: ImageView nem jó ide (túl nagy), helyette ScatterPlotItem cellaként
        self._state_scatter = pg.ScatterPlotItem(size=20, pxMode=True)
        self._plot_state.addItem(self._state_scatter)
        # (háttérsávok eltávolítva — a cellák színei már mutatják az állapotokat)
        layout.addWidget(self._plot_state, stretch=3)
        # === KÖZÉPSŐ plot — dq/dt sebesség görbe ===
        self._plot_dq = pg.PlotWidget(background='#0d0d0d')
        self._plot_dq.showGrid(x=True, y=True, alpha=0.15)
        self._plot_dq.setLabel('left', 'dq/dt sebesség')
        self._plot_dq.setLabel('bottom', 'HMM frissítés sorszáma')
        self._plot_dq.setTitle('dq/dt folyamat-sebesség (sárga küszöb = hirtelen)',
                                 color='#00d2ff', size='10pt')
        self._dq_curve = self._plot_dq.plot(pen=pg.mkPen('#66ccff', width=2),
                                              name='dq_speed')
        self._plot_dq.addItem(pg.InfiniteLine(pos=self.DQ_THRESHOLD, angle=0,
                                                pen=pg.mkPen('#ffcc00',
                                                               style=Qt.DashLine, width=1)))
        self._plot_dq.setYRange(0, 0.5)
        layout.addWidget(self._plot_dq, stretch=2)
        # === ALSÓ plot — BUILD/DISS/TRAP jelölők ===
        self._plot_markers = pg.PlotWidget(background='#0d0d0d')
        self._plot_markers.showGrid(x=True, y=False, alpha=0.15)
        self._plot_markers.setLabel('bottom', 'HMM frissítés sorszáma')
        self._plot_markers.setTitle('Folyamat-irány jelölők (zöld=BUILD, narancs=DISS, piros=TRAP)',
                                       color='#00d2ff', size='10pt')
        self._plot_markers.setYRange(-1, 1)
        self._plot_markers.getAxis('left').setStyle(showValues=False)
        # ScatterPlotItem a jelölőknek (később set_data-ban töltjük)
        self._build_scatter = pg.ScatterPlotItem(size=15, pxMode=True, symbol='t1')  # felfelé háromszög
        self._diss_scatter = pg.ScatterPlotItem(size=15, pxMode=True, symbol='t')   # lefelé háromszög
        self._trap_scatter = pg.ScatterPlotItem(size=18, pxMode=True, symbol='star')  # csillag
        self._plot_markers.addItem(self._build_scatter)
        self._plot_markers.addItem(self._diss_scatter)
        self._plot_markers.addItem(self._trap_scatter)
        layout.addWidget(self._plot_markers, stretch=2)
        # === Info label (aktuális állapot + irány) ===
        self._info = QLabel('⏳ Várakozás ZMQ adatra...')
        self._info.setTextFormat(Qt.RichText)
        self._info.setStyleSheet(
            'color: #66ccff; font-size: 12px; font-weight: bold; padding: 6px 10px; '
            'background-color: #111122; border: 1px solid #3366aa; border-radius: 4px;')
        layout.addWidget(self._info)


    def set_data(self, curr_state, state_conf, dq_speed,
                  is_building=False, is_dissolving=False, is_interrupted=False):
        """Adat frissítése a ZMQ üzenetből (1 valódi HMM frissítés = 1 hívás).

        A panel csak `not is_no_pred` esetén hívja — no-prediction tick-eknél nem
        appendálunk (különben felfújjuk a görbét ismétlődő értékekkel).
        """
        # curr_state = Viterbi index → rang index konvertálás (a STATE_ORDER alapján)
        rang = _viterbi_to_rang(int(curr_state) if curr_state is not None else 0)
        self._state.append(rang)
        self._conf.append(float(state_conf) if state_conf is not None else 0.0)
        self._dq_speed.append(float(dq_speed) if dq_speed is not None else 0.0)
        self._is_building.append(bool(is_building))
        self._is_dissolving.append(bool(is_dissolving))
        self._is_interrupted.append(bool(is_interrupted))
        self._refresh()

    def _refresh(self):
        """Görbék + cellák újrarajzolása a rolling buffer-ből."""
        n = len(self._state)
        if n == 0:
            return
        x = list(range(n))
        # === FELSŐ plot — állapot idősor cellák (ScatterPlotItem) ===
        # Minden cella egy kis négyzet, színe = állapot színe,
        # áttetszőség = konfidencia (alacsonyabb conf → halványabb)
        spots = []
        for i in range(n):
            rang = self._state[i]
            conf = max(0.2, min(1.0, self._conf[i]))  # min 0.2 hogy látszódjon
            color = QColor(STATE_COLORS[rang])
            color.setAlpha(int(255 * conf))
            spots.append({'pos': (i, rang), 'brush': pg.mkBrush(color),
                            'pen': pg.mkPen('#222', width=0.5)})
        self._state_scatter.setData(spots)
        # === KÖZÉPSŐ plot — dq/dt sebesség görbe ===
        self._dq_curve.setData(x, list(self._dq_speed))
        # === ALSÓ plot — BUILD/DISS/TRAP jelölők ===
        build_spots = [{'pos': (i, 0.5), 'brush': pg.mkBrush('#00ff88')}
                        for i in range(n) if self._is_building[i]]
        diss_spots = [{'pos': (i, -0.5), 'brush': pg.mkBrush('#ff8800')}
                       for i in range(n) if self._is_dissolving[i]]
        trap_spots = [{'pos': (i, 0.0), 'brush': pg.mkBrush('#ff0000')}
                       for i in range(n) if self._is_interrupted[i]]
        self._build_scatter.setData(build_spots)
        self._diss_scatter.setData(diss_spots)
        self._trap_scatter.setData(trap_spots)
        # Auto-scroll: az utolsó N pont mindig látható (az új adatok követik)
        visible = min(n, 100)
        x_min = max(0, n - visible)
        x_max = max(1, n - 1)
        for plot in (self._plot_state, self._plot_dq, self._plot_markers):
            plot.setXRange(x_min, x_max, padding=0.02)
        self._update_info()

    def _update_info(self):
        """Info label frissítése — aktuális állapot + irány preattentív színkódolás."""
        if not self._state:
            return
        rang = self._state[-1]
        conf = self._conf[-1]
        dq = self._dq_speed[-1]
        state_name = STATE_NAMES[rang]
        state_col = STATE_COLORS[rang]
        # dq szín (kék/sárga/piros küszöb szerint)
        if self._is_interrupted[-1]:
            dq_col = '#ff0000'
            direction = '<span style="color:#ff0000;font-weight:bold;">⚠TRAP</span>'
        elif self._is_building[-1]:
            dq_col = '#00ff88'
            direction = '<span style="color:#00ff88;font-weight:bold;">⬆BUILD</span>'
        elif self._is_dissolving[-1]:
            dq_col = '#ff8800'
            direction = '<span style="color:#ff8800;font-weight:bold;">⬇DISS</span>'
        else:
            dq_col = '#ffcc00' if dq > self.DQ_THRESHOLD else '#66ccff'
            direction = '<span style="color:#66ccff;">·HOLD</span>'
        self._info.setText(
            f"Állapot: <span style='color:{state_col};font-weight:bold;'>{state_name}</span> "
            f"(conf:{conf*100:.0f}%) | "
            f"dq:<span style='color:{dq_col}'>{dq:.3f}</span> "
            f"{direction}")



# ─── pyqtgraph alapú Sankey widget (Tab 4 — átmenet mátrix + eloszlás) ───


class SankeyWidget(QWidget):
    """Tab 4: Sankey átmenet diagram + állapot eloszlás (stationary + γ_t overlay).

    pyqtgraph alapú 2 szintű vizualizáció a Markov átmenet mátrixhoz:

    FELSŐ PLOT — Sankey folyamatábra (állapot → állapot átmenetek):
      Bal oldalon 6 csomópont (forrás állapotok), jobb oldalon 6 csomópont
      (cél állapotok). A csomópontok között vonalak (flow lines), vastagság =
      A[i,j] valószínűség. Vonal színe = forrás állapot színe (piros=bear,
      zöld=bull). Így egy pillantás alatt látod a "legerősebb" átmeneteket
      és a "ritka" átmeneteket (amik manipulációt jelezhetnek).

      Megjelenítés: csak a jelentős átmenetek (A[i,j] > 0.05) rajzolódnak,
      különben túl zsúfolt lenne a 6×6 = 36 lehetséges vonal.

    ALSÓ PLOT — Állapot eloszlás (stationary + γ_t overlay):
      6 oszlop BarGraphItem, x = állapot rang (0-5), magasság = π*[rang]
      (stacionárius, "hosszú távú egyensúly"). Oszlop színe = állapot színe.
      Kék szaggatott vonal overlay: γ_t (jelenlegi posterior) — ez megmutatja,
      hol vagyunk most a stacionáriushoz képest (kl-divergencia vizualizációja).

    Nincs rolling buffer — a transmat és stationary ritkán változik (a modell
    betanított, nem online tanul), csak a γ_t overlay frissül minden HMM
    frissítésnél.

    Info label: domináns átmenet (legnagyobb off-diagonal A[i,j]) + leggyakoribb
    állapot a stacionáriusban.
    """
    MIN_FLOW = 0.05  # alsó küszöb a Sankey vonalakhoz (A[i,j] > 0.05)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet("background-color: #0d0d0d;")
        self._transmat = []          # 6×6 mátrix [[]]
        self._stationary = []        # 6 elemű vektor []
        self._posterior = []         # 6 elemű vektor [] (γ_t)
        self._curr_state = -1
        self._curr_state_name = '---'
        pg.setConfigOptions(antialias=True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        # === FELSŐ plot — Sankey átmenet diagram ===
        self._plot_sankey = pg.PlotWidget(background='#0d0d0d')
        self._plot_sankey.showGrid(x=False, y=True, alpha=0.15)
        self._plot_sankey.setLabel('bottom', 'bal = forrás állapot, jobb = cél állapot')
        self._plot_sankey.setTitle('Markov átmenet mátrix (Sankey) — vonalvastagság = A[i,j]',
                                     color='#00d2ff', size='10pt')
        self._plot_sankey.setLabel('left', 'állapot rang (0=bear → 5=bull)')
        self._plot_sankey.setXRange(-0.5, 10.5)
        self._plot_sankey.setYRange(-0.7, 5.7)
        # Y-tengely: állapot nevek
        ticks = [[(i, STATE_NAMES[i]) for i in range(6)]]
        self._plot_sankey.getAxis('left').setTicks(ticks)
        self._plot_sankey.getAxis('bottom').setStyle(showValues=False)
        # Csúcsok (csomópontok) — ScatterPlotItem
        self._nodes_left = pg.ScatterPlotItem(size=30, pxMode=True, symbol='o')
        self._nodes_right = pg.ScatterPlotItem(size=30, pxMode=True, symbol='o')
        self._plot_sankey.addItem(self._nodes_left)
        self._plot_sankey.addItem(self._nodes_right)
        # Vonalak listája — minden (i,j) párhoz egy PlotCurveItem (dinamikusan)
        self._flow_lines = []
        # (háttérsávok eltávolítva — a csomópontok színei már mutatják az állapotokat)
        layout.addWidget(self._plot_sankey, stretch=4)
        # === ALSÓ plot — állapot eloszlás (stationary + γ_t overlay) ===
        self._plot_dist = pg.PlotWidget(background='#0d0d0d')
        self._plot_dist.showGrid(x=True, y=True, alpha=0.15)
        self._plot_dist.setLabel('bottom', 'állapot rang (0=bear → 5=bull)')
        self._plot_dist.setLabel('left', 'valószínűség [0..1]')
        self._plot_dist.setTitle('Állapot eloszlás — oszlop = π* (stacionárius), '
                                  'kék szaggatott = γ_t (jelenlegi posterior)',
                                  color='#00d2ff', size='10pt')
        self._plot_dist.setYRange(0, 0.6)
        # Y-tengely: állapot nevek
        self._plot_dist.getAxis('bottom').setTicks(ticks)
        # BarGraphItem a stacionáriushoz
        self._bar_stat = pg.BarGraphItem(x=[], height=[], width=0.6,
                                           brush=pg.mkBrush('#444'))
        self._plot_dist.addItem(self._bar_stat)
        # Overlay: γ_t (kék szaggatott vonal, PlotCurveItem step módon)
        self._gamma_curve = self._plot_dist.plot(pen=pg.mkPen('#66ccff', width=2,
                                                                  style=Qt.DashLine),
                                                  name='γ_t (jelenlegi)')
        layout.addWidget(self._plot_dist, stretch=3)
        # === Info label ===
        self._info = QLabel('⏳ Várakozás ZMQ adatra...')
        self._info.setTextFormat(Qt.RichText)
        self._info.setStyleSheet(
            'color: #aa44ff; font-size: 12px; font-weight: bold; padding: 6px 10px; '
            'background-color: #1a1126; border: 1px solid #553388; border-radius: 4px;')
        layout.addWidget(self._info)


    def set_data(self, transmat, stationary, posterior,
                  curr_state=-1, curr_state_name='---'):
        """Adat frissítése a ZMQ üzenetből.

        A transmat és stationary ritkán változnak (betanított modell), de a
        γ_t (posterior) minden HMM frissítésnél új. A panel csak `not is_no_pred`
        esetén hívja — no-prediction tick-eknél nem hívjuk.
        """
        self._transmat = transmat if transmat else []
        self._stationary = stationary if stationary else []
        self._posterior = posterior if posterior else []
        self._curr_state = curr_state
        self._curr_state_name = curr_state_name
        self._refresh_sankey()
        self._refresh_distribution()
        self._update_info()

    def _refresh_sankey(self):
        """Sankey vonalak rajzolása a transmat alapján (A[i,j] > MIN_FLOW)."""
        # Régi vonalak törlése
        for line in self._flow_lines:
            self._plot_sankey.removeItem(line)
        self._flow_lines.clear()
        # Csomópontok (bal + jobb)
        left_spots, right_spots = [], []
        for rang in range(6):
            color = QColor(STATE_COLORS[rang])
            left_spots.append({'pos': (0, rang), 'brush': pg.mkBrush(color),
                                 'pen': pg.mkPen('#fff', width=1)})
            right_spots.append({'pos': (10, rang), 'brush': pg.mkBrush(color),
                                  'pen': pg.mkPen('#fff', width=1)})
        self._nodes_left.setData(left_spots)
        self._nodes_right.setData(right_spots)
        # Vonalak — csak ahol A[i,j] > MIN_FLOW
        if not self._transmat or len(self._transmat) < 6:
            return
        for rang_i in range(6):      # forrás rang
            vi = STATE_ORDER[rang_i]  # Viterbi index a rang_i-hez
            if vi >= len(self._transmat):
                continue
            row = self._transmat[vi]
            for rang_j in range(6):  # cél rang
                vj = STATE_ORDER[rang_j]
                if vj >= len(row):
                    continue
                aij = float(row[vj])
                if aij < self.MIN_FLOW:
                    continue
                # Vonal színe = forrás állapot színe (rang szerint!)
                color = QColor(STATE_COLORS[rang_i])
                # Áttetszőség = valószínőség (ritka átmenet halványabb)
                alpha = int(80 + 175 * min(1.0, aij / 0.5))
                color.setAlpha(alpha)
                # Vonalvastagság = A[i,j] * 20 (max ~20px a 0.5 feletti értékeknél)
                width = max(1.0, aij * 20)
                pen = pg.mkPen(color, width=width, style=Qt.SolidLine)
                # Vonal létrehozása: (0, rang_i) → (10, rang_j), kis görbítéssel
                t = [0, 5, 10]
                y_path = [rang_i, (rang_i + rang_j) / 2.0, rang_j]
                line = pg.PlotCurveItem(t, y_path, pen=pen)
                self._plot_sankey.addItem(line)
                self._flow_lines.append(line)

    def _refresh_distribution(self):
        """Oszlopdiagram (stacionárius) + γ_t overlay (posterior) frissítése."""
        if not self._stationary or len(self._stationary) < 6:
            self._bar_stat.setOpts(x=[], height=[])
            self._gamma_curve.setData([], [])
            return
        # Oszlopok: x = rang 0-5, height = π*[rang], szín = állapot színe
        # stationary Viterbi index sorrendben van → STATE_ORDER[rang] konverzió!
        xs = list(range(6))
        heights = [max(0.0, float(self._stationary[STATE_ORDER[rang]]))
                    for rang in range(6)]
        brushes = [pg.mkBrush(STATE_COLORS[rang]) for rang in range(6)]
        self._bar_stat.setOpts(x=xs, height=heights, width=0.6, brushes=brushes)
        # γ_t overlay (kék szaggatott vonal) — a posterior
        # posterior is Viterbi index sorrendben → STATE_ORDER[rang] konverzió!
        if self._posterior and len(self._posterior) >= 6:
            gammas = [max(0.0, float(self._posterior[STATE_ORDER[rang]]))
                       for rang in range(6)]
            self._gamma_curve.setData(xs, gammas)
        else:
            self._gamma_curve.setData([], [])

    def _update_info(self):
        """Info label — domináns átmenet + leggyakoribb állapot."""
        if not self._transmat or not self._stationary:
            return
        # Domináns off-diagonal átmenet (legnagyobb A[i,j], ahol i != j)
        dom_trans_name = '---'
        dom_trans_val = 0.0
        for i in range(min(6, len(self._transmat))):
            row = self._transmat[i]
            for j in range(min(6, len(row))):
                if i == j:
                    continue
                aij = float(row[j])
                if aij > dom_trans_val:
                    dom_trans_val = aij
                    ri = _viterbi_to_rang(i)
                    rj = _viterbi_to_rang(j)
                    dom_trans_name = f"{STATE_NAMES[ri]}→{STATE_NAMES[rj]}"
        # Self-loop (diagonális) az aktuális állapotra — trend stabilitás
        self_loop_val = 0.0
        if 0 <= self._curr_state < len(self._transmat):
            row = self._transmat[self._curr_state]
            if 0 <= self._curr_state < len(row):
                self_loop_val = float(row[self._curr_state])
        # Leggyakoribb állapot a stacionáriusban (stationary is Viterbi index sorrend!)
        most_common_idx = int(np.argmax(self._stationary)) if self._stationary else 0
        most_common_rang = _viterbi_to_rang(most_common_idx)
        most_common_name = STATE_NAMES[most_common_rang] if most_common_rang < 6 else '---'
        most_common_val = float(self._stationary[most_common_idx]) if most_common_idx < len(self._stationary) else 0.0
        # Self-loop szín (zöld = stabil trend, sárga = közepes, piros = instabil)
        if self_loop_val > 0.85:
            loop_col = '#00ff88'
        elif self_loop_val > 0.60:
            loop_col = '#ffcc00'
        else:
            loop_col = '#ff4444'
        self._info.setText(
            f"Aktuális: <span style='color:#66ccff;font-weight:bold;'>{self._curr_state_name}</span> "
            f"| Self-loop: <span style='color:{loop_col}'>{self_loop_val:.2f}</span> "
            f"| Domináns átmenet: <span style='color:#aa44ff'>{dom_trans_name}</span> "
            f"({dom_trans_val:.2f}) | "
            f"π* leggyakoribb: <span style='color:#00d2ff'>{most_common_name}</span> "
            f"({most_common_val*100:.0f}%)")

