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
import pyqtgraph as pg
from PyQt6.QtWidgets import QWidget, QScrollArea
from PyQt6.QtCore import Qt, QTimer, QRectF, QPointF
from PyQt6.QtGui import (QPainter, QColor, QPen, QBrush, QFont, QPainterPath,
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

# --- Teljesítmény-optimalizált gyorsítótár (Zéró GC mikrolag) ---
_BRUSH_CACHE = {}

_DEFAULT_PALETTE_6 = ['#ff4444', '#ff8844', '#888888', '#aaaaaa', '#44ff88', '#00ff44']
_VOL_PALETTE_3 = ['#00cc88', '#ffcc00', '#ff3344']
_GENERIC_PALETTE = ['#00cc88', '#44aaff', '#ffcc00', '#ff8844', '#ff3344', '#aa44ff', '#aaaaaa', '#00ff88']


def configure_states(state_order, state_names):
    """Dynamically reconfigure state schema for any K >= 2 (supports K=3 vol/shock and K=6 legacy)."""
    global STATE_ORDER, STATE_NAMES, STATE_COLORS, BULL_SCORE
    so = [int(x) for x in state_order]
    sn = [str(x) for x in state_names]
    k = len(sn)
    if k < 2 or len(so) != k:
        return
    STATE_ORDER = so
    STATE_NAMES = sn
    if k == 3 and tuple(s.lower() for s in sn) == ('calm', 'active', 'shock'):
        STATE_COLORS = list(_VOL_PALETTE_3)
        BULL_SCORE = [-1.0, 0.0, 1.0]
    elif k == 6:
        STATE_COLORS = list(_DEFAULT_PALETTE_6)
        BULL_SCORE = [-1.0, -0.6, -0.2, 0.2, 0.6, 1.0]
    else:
        STATE_COLORS = [_GENERIC_PALETTE[i % len(_GENERIC_PALETTE)] for i in range(k)]
        BULL_SCORE = np.linspace(-1.0, 1.0, k).tolist()
    _BRUSH_CACHE.clear()


def _get_cached_brush(rang, conf):
    rang_i = max(0, min(len(STATE_COLORS) - 1, int(rang)))
    alpha_lvl = int(max(0.3, min(1.0, float(conf))) * 10) * 25
    key = (rang_i, alpha_lvl)
    if key not in _BRUSH_CACHE:
        c = QColor(STATE_COLORS[rang_i])
        c.setAlpha(min(255, alpha_lvl))
        _BRUSH_CACHE[key] = pg.mkBrush(c)
    return _BRUSH_CACHE[key]

_WHITE_PEN_1PX = pg.mkPen('#ffffff', width=1.0)
_BUILD_BRUSH_CONST = pg.mkBrush('#00ff88')
_DISS_BRUSH_CONST = pg.mkBrush('#ff8800')
_TRAP_BRUSH_CONST = pg.mkBrush('#ff0000')
_TRAP_PEN_CONST = pg.mkPen('#ffff00', width=1.5)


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
        k_init = max(1, len(STATE_NAMES))
        self._gamma = np.array([1.0 / k_init] * k_init)        # uniform default
        self._dq_speed = 0.0
        self._dq_direction = [0.0] * k_init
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

    def sync_state_config(self):
        """Sync internal buffer size when dynamic state count K changes."""
        k = max(1, len(STATE_NAMES))
        if len(self._gamma) != k:
            self._gamma = np.full(k, 1.0 / k, dtype=float)
        if len(self._dq_direction) != k:
            self._dq_direction = [0.0] * k
        self.update()

    def set_data(self, gamma, dq_speed, dq_direction, curr_state,
                  curr_state_name, state_confidence,
                  is_interrupted=False, is_building=False, is_dissolving=False):
        """Adat frissítése a ZMQ üzenetből."""
        k = max(1, len(STATE_NAMES))
        if gamma and len(gamma) == k:
            self._gamma = np.array(gamma, dtype=float)
        elif gamma and len(gamma) >= 2:
            self._gamma = np.array(gamma, dtype=float)
            k = len(self._gamma)
        self._dq_speed = float(dq_speed or 0.0)
        if dq_direction:
            dq_list = list(dq_direction)
            if len(dq_list) < k:
                dq_list.extend([0.0] * (k - len(dq_list)))
            self._dq_direction = dq_list[:k]
        else:
            self._dq_direction = [0.0] * k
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
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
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
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(self.rect().adjusted(2, 2, -2, -2))

        # 3. Kördiagram szektorok
        self._draw_pie(painter, cx, cy, radius)

        # 4. dq/dt vektor nyíl
        self._draw_vector(painter, cx, cy, radius)

        # 5. Címkék (szektor nevek + központi)
        self._draw_labels(painter, cx, cy, radius)

    def _draw_pie(self, painter, cx, cy, radius):
        """K szektor kördiagram — γ_t alapján, state_names sorrendjében."""
        k = min(len(STATE_ORDER), len(STATE_NAMES), len(self._gamma))
        if k <= 0:
            return
        total = float(self._gamma.sum())
        if total <= 0:
            total = 1.0
        start_angle = 90 * 16  # Qt 1/16 fok
        for rang in range(k):
            viterbi_idx = STATE_ORDER[rang]
            if viterbi_idx >= len(self._gamma):
                continue
            prob = float(self._gamma[viterbi_idx]) / total
            span = int(prob * 360 * 16)
            if span > 0:
                color = QColor(STATE_COLORS[rang % len(STATE_COLORS)])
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
        k = min(len(STATE_ORDER), len(STATE_NAMES), len(BULL_SCORE))
        dx_total, dy_total = 0.0, 0.0
        for rang in range(k):
            viterbi_idx = STATE_ORDER[rang]
            dq_i = float(self._dq_direction[viterbi_idx]) if viterbi_idx < len(self._dq_direction) else 0.0
            dx_total += dq_i * BULL_SCORE[rang]
            dy_total += abs(dq_i) * 0.3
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
        painter.setPen(QPen(color, pen_width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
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
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawPath(head_path)

    def _draw_labels(self, painter, cx, cy, radius):
        """Szektor nevek a körön kívül + központi label (állapot + % + flag)."""
        k = min(len(STATE_ORDER), len(STATE_NAMES), len(self._gamma))
        if k <= 0:
            return
        step_deg = 360.0 / float(k)
        label_radius = radius + 28
        for rang in range(k):
            angle_deg = 90.0 - (rang + 0.5) * step_deg
            angle_rad = np.radians(angle_deg)
            lx = cx + label_radius * np.cos(angle_rad)
            ly = cy - label_radius * np.sin(angle_rad)
            name = STATE_NAMES[rang]
            viterbi_idx = STATE_ORDER[rang]
            prob = float(self._gamma[viterbi_idx]) if viterbi_idx < len(self._gamma) else 0.0
            color = QColor(STATE_COLORS[rang % len(STATE_COLORS)])
            if viterbi_idx == self._curr_state:
                color = color.lighter(140)
                font_size, weight = 11, QFont.Weight.Bold
            else:
                color = color.darker(180)
                font_size, weight = 9, QFont.Weight.Normal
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
        curr_rang = max(0, min(len(STATE_COLORS) - 1, _viterbi_to_rang(self._curr_state)))
        curr_color = QColor(STATE_COLORS[curr_rang])
        painter.setFont(QFont('DejaVu Sans', 14, QFont.Weight.Bold))
        painter.setPen(QPen(curr_color))
        painter.drawText(QRectF(cx - inner_r, cy - inner_r - 5,
                                  2 * inner_r, 20),
                          Qt.AlignmentFlag.AlignCenter, self._curr_state_name)
        painter.setFont(QFont('DejaVu Sans', 12, QFont.Weight.Bold))
        painter.setPen(QPen(QColor('#ffffff')))
        painter.drawText(QRectF(cx - inner_r, cy + 5,
                                  2 * inner_r, 20),
                          Qt.AlignmentFlag.AlignCenter, f"{self._state_confidence*100:.0f}%")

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
            painter.setFont(QFont('DejaVu Sans', 9, QFont.Weight.Bold))
            painter.setPen(QPen(ind_color))
            painter.drawText(QRectF(cx - inner_r, cy + 24,
                                      2 * inner_r, 16),
                              Qt.AlignmentFlag.AlignCenter, indicator)


# ─── pyqtgraph alapú görbe widget-ek (Tab 3 — entrópia/KL/surprise + kaszkád) ───
import os
os.environ.setdefault('PYQTGRAPH_QT_LIB', 'PyQt6')   # pyqtgraph → PyQt6 binding
import pyqtgraph as pg
from collections import deque
from PyQt6.QtWidgets import (QVBoxLayout, QLabel, QTabWidget,
                              QSplitter, QScrollArea, QSizePolicy)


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
    # Küszöbök instrument-adaptívak: detector baseline (ZMQ) + rolling buffer statisztika.
    # Lásd _update_adaptive_thresholds(). Régi statikus H/KL/S_THRESHOLD konstansok eltávolítva.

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
        # Detector-side baseline thresholds (ZMQ-ből — instrument-adaptív, H(π*) alapján kalibrált)
        self._kl_warn_det = 1.0
        self._kl_crit_det = 2.0
        self._s_warn_det = 0.5
        self._s_crit_det = 1.0
        self._h_warn_det = 0.70
        # Effektív küszöbök = max(detector, adaptive) — _refresh-ben számolva
        self._kl_warn_eff = 0.50
        self._kl_crit_eff = 1.00
        self._s_warn_eff = 0.50
        self._s_crit_eff = 1.00
        self._h_warn_eff = 0.70
        pg.setConfigOptions(antialias=True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        # === FELSŐ plot — H/KL/S görbék ===
        self._plot1 = pg.PlotWidget(background='#0d0d0d')
        self._plot1.showGrid(x=True, y=True, alpha=0.15)
        self._plot1.setLabel('left', 'Normalizált érték [0..1]')
        self._plot1.setLabel('bottom', 'HMM frissítés sorszáma')
        self._plot1.setTitle('Posterior entrópia H(t) + KL + Surprise [0..1 skála]',
                              color='#00d2ff', size='10pt')
        self._plot1.addLegend(offset=(10, 10))
        self._H_curve = self._plot1.plot(pen=pg.mkPen('#ffcc00', width=2),
                                          name='H (entrópia/bizonytalanság)')
        self._KL_curve = self._plot1.plot(pen=pg.mkPen('#ff4444', width=2),
                                           name='KL / KL_crit (normától eltérés)')
        self._S_curve = self._plot1.plot(pen=pg.mkPen('#66ccff', width=2),
                                          name='S / S_crit (Bayesian surprise)')
        # Küszöbvonalak (InfiniteLine — adaptív pozíció, stored ref a dinamikus frissítéshez)
        self._h_line = pg.InfiniteLine(pos=self._h_warn_eff, angle=0,
            pen=pg.mkPen('#ffcc00', style=Qt.PenStyle.DashLine, width=1),
            label=f'H WARN {self._h_warn_eff:.2f}',
            labelOpts={'position': 0.02, 'color': '#ffcc00', 'fill': '#332200',
                       'anchors': [(0, 1), (0, 1)]})
        self._kl_line = pg.InfiniteLine(pos=self._kl_warn_eff, angle=0,
            pen=pg.mkPen('#ff4444', style=Qt.PenStyle.DashLine, width=1),
            label=f'KL WARN {self._kl_warn_eff:.2f}',
            labelOpts={'position': 0.02, 'color': '#ff4444', 'fill': '#330000',
                       'anchors': [(0, 1), (0, 1)]})
        self._s_line = pg.InfiniteLine(pos=self._s_warn_eff, angle=0,
            pen=pg.mkPen('#66ccff', style=Qt.PenStyle.DashLine, width=1),
            label=f'S WARN {self._s_warn_eff:.2f}',
            labelOpts={'position': 0.02, 'color': '#66ccff', 'fill': '#001133',
                       'anchors': [(0, 1), (0, 1)]})
        self._plot1.addItem(self._h_line)
        self._plot1.addItem(self._kl_line)
        self._plot1.addItem(self._s_line)
        # Y-range adaptív (KL > 1 is lehet — lásd _refresh)
        layout.addWidget(self._plot1, stretch=3)
        # === ALSÓ plot — anomaly kaszkád (LL/Trans/Osc komponensek) ===
        self._plot2 = pg.PlotWidget(background='#0d0d0d')
        self._plot2.showGrid(x=True, y=True, alpha=0.15)
        self._plot2.setLabel('left', 'Folyamat minőség & stabilitás [0..1]')
        self._plot2.setLabel('bottom', 'HMM frissítés sorszáma')
        self._plot2.setTitle('Process Dinamika & Kaszkád — LL Quality / Trans / Osc',
                              color='#00d2ff', size='10pt')
        self._plot2.addLegend(offset=(10, 10))
        self._ll_curve = self._plot2.plot(pen=pg.mkPen('#44ff88', width=2),
                                          name='LL illeszkedés (minta minőség)')
        self._trans_curve = self._plot2.plot(pen=pg.mkPen('#66ccff', width=2),
                                              name='Trans stabilitás (A_ii persistence)')
        self._osc_curve = self._plot2.plot(pen=pg.mkPen('#aa44ff', width=2),
                                            name='Process simaság (1-choppy)')
        self._plot2.setYRange(0, 1.05)
        layout.addWidget(self._plot2, stretch=2)
        # === Info label (aktuális értékek, preattentív színkódolás) ===
        self._info = QLabel('⏳ Várakozás ZMQ adatra...')
        self._info.setTextFormat(Qt.TextFormat.RichText)
        self._info.setStyleSheet(
            'color: #66ccff; font-size: 12px; font-weight: bold; padding: 6px 10px; '
            'background-color: #111122; border: 1px solid #3366aa; border-radius: 4px;')
        layout.addWidget(self._info)

    def set_data(self, H, KL, S, score_ll=0.0, score_trans=0.0, score_osc=0.0,
                 anomaly_score=0.0, anomaly_level='normal',
                 kl_warning=None, kl_critical=None,
                 s_warning=None, s_critical=None, h_warning=None,
                 ll_quality=None, trans_prob=None, osc_smooth=None):
        """Adat frissítése a ZMQ üzenetből (1 valódi HMM frissítés = 1 hívás).

        A panel csak `not is_no_pred` esetén hívja — no-prediction tick-eknél nem
        appendálunk (különben a görbe "felfújjuk" azonos értékekkel).
        A kl_warning/critical, s_warning/critical, h_warning a detector-ból jön
        (instrument-adaptív baseline, H(π*) alapján kalibrált) — a widget ebből +
        rolling buffer statisztikából számolja az effektív küszöböt.
        """
        self._H.append(float(H))
        self._KL.append(float(KL))
        self._S.append(min(4.0, float(S)))

        # Minőségi és stabilitási folyamatgörbék a kaszkád plotra (mindig aktív, görbét rajzoló komponensek)
        val_ll = float(ll_quality) if ll_quality is not None else (float(score_ll) if score_ll > 0 else 0.75)
        val_tr = float(trans_prob) if trans_prob is not None else (float(score_trans) if score_trans > 0 else 0.90)
        val_osc = float(osc_smooth) if osc_smooth is not None else max(0.0, 1.0 - float(score_osc))

        self._ll.append(val_ll)
        self._trans.append(val_tr)
        self._osc.append(val_osc)
        self._anomaly_score = float(anomaly_score)
        self._level = anomaly_level or 'normal'
        # Detector baseline küszöbök frissítése (instrument-adaptív)
        if kl_warning is not None: self._kl_warn_det = float(kl_warning)
        if kl_critical is not None: self._kl_crit_det = float(kl_critical)
        if s_warning is not None: self._s_warn_det = float(s_warning)
        if s_critical is not None: self._s_crit_det = float(s_critical)
        if h_warning is not None: self._h_warn_det = float(h_warning)
        self._refresh()

    def _update_adaptive_thresholds(self):
        """Adaptív küszöbök: detector baseline + rolling buffer statisztika.

        A detector a modell transmat_-éből kalibrálja a baseline-t (H(π*) alapján).
        A widget a tényleges adatokból finomít: mean + 1*std = WARN, mean + 2*std = CRIT.
        Effektív = max(detector, adaptive) — sosem alacsonyabb a detector baseline-nál.
        Ez megoldja hogy a KL küszöb (korábban fix 0.50) mindig alacsonyabb legyen
        a tényleges értékeknél — most H(π*) ≈ 1.3-1.7 BTCUSD-nél, ami reális.
        """
        n = len(self._KL)
        if n >= 30:
            kl_a = np.array(self._KL); s_a = np.array(self._S); h_a = np.array(self._H)
            kl_m, kl_s = float(kl_a.mean()), float(kl_a.std())
            s_m, s_s = float(s_a.mean()), float(s_a.std())
            h_m, h_s = float(h_a.mean()), float(h_a.std())
            kl_w_a = kl_m + kl_s if kl_s > 1e-9 else kl_m
            kl_c_a = kl_m + 2 * kl_s if kl_s > 1e-9 else kl_m * 1.5
            s_w_a = s_m + s_s if s_s > 1e-9 else s_m
            s_c_a = s_m + 2 * s_s if s_s > 1e-9 else s_m * 1.5
            h_w_a = min(0.95, h_m + h_s) if h_s > 1e-9 else 0.70
        else:
            kl_w_a = kl_c_a = s_w_a = s_c_a = h_w_a = 0.0
        self._kl_warn_eff = max(self._kl_warn_det, kl_w_a)
        self._kl_crit_eff = max(self._kl_crit_det, kl_c_a)
        self._s_warn_eff = min(2.0, max(self._s_warn_det, s_w_a))
        self._s_crit_eff = min(3.0, max(self._s_crit_det, s_c_a))
        self._h_warn_eff = max(self._h_warn_det, h_w_a) if h_w_a > 0 else self._h_warn_det
        # Küszöbvonalak pozíciójának + label frissítése (normalizált 0..1 skála)
        kl_crit = max(self._kl_crit_eff, 0.01)
        s_crit = max(self._s_crit_eff, 0.01)
        self._h_line.setPos(min(1.0, self._h_warn_eff))
        self._h_line.label.setText(f'H WARN {self._h_warn_eff:.2f}')
        self._kl_line.setPos(min(1.0, self._kl_warn_eff / kl_crit))
        self._kl_line.label.setText(f'KL WARN {self._kl_warn_eff:.2f}')
        self._s_line.setPos(min(1.0, self._s_warn_eff / s_crit))
        self._s_line.label.setText(f'S WARN {self._s_warn_eff:.2f}')

    def _refresh(self):
        """Görbék újrarajzolása a rolling buffer-ből + adaptív küszöb/y-range frissítés."""
        n = len(self._H)
        if n == 0:
            return
        x = list(range(n))

        # Adaptív küszöbök frissítése (detector baseline + buffer statisztika)
        self._update_adaptive_thresholds()

        kl_crit = max(self._kl_crit_eff, 0.01)
        s_crit = max(self._s_crit_eff, 0.01)

        kl_disp = [min(1.15, max(0.0, v / kl_crit)) for v in self._KL]
        s_disp = [min(1.15, max(0.0, v / s_crit)) for v in self._S]
        h_disp = [min(1.15, max(0.0, v)) for v in self._H]

        self._H_curve.setData(x, h_disp)
        self._KL_curve.setData(x, kl_disp)
        self._S_curve.setData(x, s_disp)
        self._ll_curve.setData(x, list(self._ll))
        self._trans_curve.setData(x, list(self._trans))
        self._osc_curve.setData(x, list(self._osc))

        # Auto-scroll: a teljes buffer (max 200 pont) látható a dinamika áttekintéséhez
        visible = min(n, 200)
        x_min = max(0, n - visible)
        x_max = max(1, n - 1)
        self._plot1.setXRange(x_min, x_max, padding=0.02)
        self._plot2.setXRange(x_min, x_max, padding=0.02)

        self._plot1.setYRange(0, 1.15, padding=0.02)
        self._plot2.setYRange(0, 1.15, padding=0.02)
        self._plot1.replot()
        self._plot2.replot()
        self._update_info()

    def _update_info(self):
        """Info label frissítése — preattentív színkódolás az adaptív küszöbértékek szerint."""
        if not self._H:
            return
        H = self._H[-1]
        KL = self._KL[-1]
        S = self._S[-1]
        ll = self._ll[-1]
        tr = self._trans[-1]
        osc = self._osc[-1]
        # Színek adaptív küszöb szerint (kék=ok, sárga=figyelem, piros=veszély)
        H_col = '#ffcc00' if H > self._h_warn_eff else '#66ccff'
        KL_col = '#ff4444' if KL > self._kl_warn_eff else '#66ccff'
        S_col = '#ff4444' if S > self._s_warn_eff else '#66ccff'
        # Anomália szint ikon
        lvl_emoji = {'normal': '🟢', 'warning': '🟡', 'critical': '🔴'}.get(self._level, '⚪')
        # Kaszkád dominancia (melyik komponens a legnagyobb → anomália típus)
        scores = {'LL': ll, 'Trans': tr, 'Osc': osc}
        dominant = max(scores, key=scores.get)
        # HTML format — értékek + adaptív küszöb (sub) egy sorban
        self._info.setText(
            f"{lvl_emoji} "
            f"H:<span style='color:{H_col}'>{H:.2f}</span>"
            f"<sub style='color:#555'>/{self._h_warn_eff:.1f}</sub> "
            f"KL:<span style='color:{KL_col}'>{KL:.2f}</span>"
            f"<sub style='color:#555'>/{self._kl_warn_eff:.1f}</sub> "
            f"S:<span style='color:{S_col}'>{S:.2f}</span>"
            f"<sub style='color:#555'>/{self._s_warn_eff:.1f}</sub> "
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
        self._plot_state.showGrid(x=True, y=True, alpha=0.15)
        self._plot_state.setLabel('bottom', 'HMM frissítés sorszáma')
        self._plot_state.setTitle('Állapot idősor (folytonos rezsim trajektória + színkódolt pontok)',
                                    color='#00d2ff', size='10pt')
        k = max(1, len(STATE_NAMES))
        self._plot_state.setYRange(-0.5, k - 0.5)
        ticks = [[(i, STATE_NAMES[i]) for i in range(k)]]
        self._plot_state.getAxis('left').setTicks(ticks)
        # Folytonos állapot-trajektória görbe (összeköti az állapotváltásokat, azonnal látható menet)
        self._state_curve = self._plot_state.plot(
            pen=pg.mkPen('#00d2ff', width=2),
            name='Regime trajektória')
        # Aktuális állapot referenciaszint
        self._state_ref_line = pg.InfiniteLine(pos=0, angle=0,
            pen=pg.mkPen('#00ff88', width=1, style=Qt.PenStyle.DashLine),
            label='Aktuális szint',
            labelOpts={'position': 0.02, 'color': '#00ff88', 'fill': '#003311',
                       'anchors': [(0, 1), (0, 1)]})
        self._plot_state.addItem(self._state_ref_line)
        # Heatmap / cellák ScatterPlotItem-mel
        self._state_scatter = pg.ScatterPlotItem(size=16, pxMode=True)
        self._plot_state.addItem(self._state_scatter)
        layout.addWidget(self._plot_state, stretch=3)

        # === KÖZÉPSŐ plot — dq/dt sebesség görbe ===
        self._plot_dq = pg.PlotWidget(background='#0d0d0d')
        self._plot_dq.showGrid(x=True, y=True, alpha=0.15)
        self._plot_dq.setLabel('left', 'dq/dt sebesség')
        self._plot_dq.setLabel('bottom', 'HMM frissítés sorszáma')
        self._plot_dq.setTitle('dq/dt folyamat-sebesség (dinamikus skála + mikro-gyorsulás)',
                                 color='#00d2ff', size='10pt')
        self._dq_curve = self._plot_dq.plot(
            pen=pg.mkPen('#66ccff', width=2),
            fillLevel=0,
            brush=pg.mkBrush(102, 204, 255, 30),
            name='dq_speed')
        self._dq_thr_line = pg.InfiniteLine(pos=self.DQ_THRESHOLD, angle=0,
            pen=pg.mkPen('#ffcc00', style=Qt.PenStyle.DashLine, width=1),
            label='Hirtelen ugrás küszöb',
            labelOpts={'position': 0.02, 'color': '#ffcc00', 'fill': '#332200',
                       'anchors': [(0, 1), (0, 1)]})
        self._plot_dq.addItem(self._dq_thr_line)
        self._plot_dq.setYRange(0, 0.05)
        layout.addWidget(self._plot_dq, stretch=2)

        # === ALSÓ plot — BUILD/DISS/TRAP folyamat impulzus & jelölők ===
        self._plot_markers = pg.PlotWidget(background='#0d0d0d')
        self._plot_markers.showGrid(x=True, y=True, alpha=0.15)
        self._plot_markers.setLabel('left', 'impulzus [-1, +1]')
        self._plot_markers.setLabel('bottom', 'HMM frissítés sorszáma')
        self._plot_markers.setTitle('Folyamat-irány impulzus (zöld=BUILD, narancs=DISS, piros=TRAP)',
                                       color='#00d2ff', size='10pt')
        self._zero_impulse_line = pg.InfiniteLine(pos=0, angle=0,
            pen=pg.mkPen('#444444', width=1, style=Qt.PenStyle.DashLine))
        self._plot_markers.addItem(self._zero_impulse_line)
        self._impulse_curve = self._plot_markers.plot(
            pen=pg.mkPen('#00d2ff', width=1.5),
            fillLevel=0,
            brush=pg.mkBrush(0, 210, 255, 35))
        self._plot_markers.setYRange(-1.2, 1.2)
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
        self._info.setTextFormat(Qt.TextFormat.RichText)
        self._info.setStyleSheet(
            'color: #66ccff; font-size: 12px; font-weight: bold; padding: 6px 10px; '
            'background-color: #111122; border: 1px solid #3366aa; border-radius: 4px;')
        layout.addWidget(self._info)


    def sync_state_config(self):
        """Sync Timeline Y-axis range and ticks to active state schema."""
        k = max(1, len(STATE_NAMES))
        self._plot_state.setYRange(-0.5, k - 0.5)
        ticks = [[(i, STATE_NAMES[i]) for i in range(k)]]
        self._plot_state.getAxis('left').setTicks(ticks)
        self._refresh()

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
        """Görbék + cellák újrarajzolása a rolling buffer-ből — numpy optimalizáció."""
        n = len(self._state)
        if n == 0:
            return
        x = np.arange(n, dtype=np.int32)
        state_list = list(self._state)
        # === FELSŐ plot — állapot idősor cellák + folytonos trajektória görbe ===
        self._state_curve.setData(x, state_list)
        if hasattr(self, '_state_ref_line') and state_list:
            last_r = max(0, min(len(STATE_NAMES) - 1, int(state_list[-1])))
            self._state_ref_line.setPos(last_r)
            self._state_ref_line.label.setText(f"Aktuális: {STATE_NAMES[last_r]}")
        spots = [{'pos': (i, state_list[i]), 'brush': _get_cached_brush(state_list[i], self._conf[i]),
                  'pen': _WHITE_PEN_1PX} for i in range(n)]
        self._state_scatter.setData(spots)

        # === KÖZÉPSŐ plot — dq/dt sebesség görbe dinamikus Y-skálával ===
        dq_vals = np.array(self._dq_speed, dtype=np.float32)
        self._dq_curve.setData(x, dq_vals)
        max_dq = float(np.max(dq_vals)) if len(dq_vals) else 0.0
        dq_y_max = max(0.015, max_dq * 1.35)
        self._plot_dq.setYRange(0, dq_y_max, padding=0.02)
        if hasattr(self, '_dq_thr_line'):
            thr_pos = min(self.DQ_THRESHOLD, dq_y_max * 0.75)
            self._dq_thr_line.setPos(thr_pos)
            self._dq_thr_line.label.setText(f"Küszöb: {thr_pos:.3f}")

        # === ALSÓ plot — BUILD/DISS/TRAP folyamat impulzus sáv + jelölők ===
        impulse_vals = np.zeros(n, dtype=np.float32)
        b_mask = np.array(self._is_building, dtype=bool)
        d_mask = np.array(self._is_dissolving, dtype=bool)
        i_mask = np.array(self._is_interrupted, dtype=bool)
        impulse_vals[b_mask] = 0.8
        impulse_vals[d_mask] = -0.8
        impulse_vals[i_mask] = 1.0
        if hasattr(self, '_impulse_curve'):
            self._impulse_curve.setData(x, impulse_vals)

        build_spots = [{'pos': (int(i), 0.8), 'brush': _BUILD_BRUSH_CONST, 'pen': _WHITE_PEN_1PX} for i in np.where(b_mask)[0]]
        diss_spots = [{'pos': (int(i), -0.8), 'brush': _DISS_BRUSH_CONST, 'pen': _WHITE_PEN_1PX} for i in np.where(d_mask)[0]]
        trap_spots = [{'pos': (int(i), 0.0), 'brush': _TRAP_BRUSH_CONST, 'pen': _TRAP_PEN_CONST} for i in np.where(i_mask)[0]]
        self._build_scatter.setData(build_spots)
        self._diss_scatter.setData(diss_spots)
        self._trap_scatter.setData(trap_spots)

        # Auto-scroll: a teljes buffer (max 200 pont) látható
        visible = min(n, 200)
        x_min = max(0, n - visible)
        x_max = max(1, n - 1)
        for plot in (self._plot_state, self._plot_dq, self._plot_markers):
            plot.setXRange(x_min, x_max, padding=0.02)
            plot.replot()
        self._update_info()

    def _update_info(self):
        """Info label frissítése — aktuális állapot + irány preattentív színkódolás."""
        if not self._state:
            return
        rang = max(0, min(len(STATE_NAMES) - 1, int(self._state[-1])))
        conf = self._conf[-1]
        dq = self._dq_speed[-1]
        state_name = STATE_NAMES[rang]
        state_col = STATE_COLORS[rang % len(STATE_COLORS)]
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
        k = max(1, len(STATE_NAMES))
        self._plot_sankey.setLabel('left', f'állapot rang (0={STATE_NAMES[0]} → {k - 1}={STATE_NAMES[-1]})')
        self._plot_sankey.setXRange(-0.5, 10.5)
        self._plot_sankey.setYRange(-0.7, k - 0.3)
        ticks = [[(i, STATE_NAMES[i]) for i in range(k)]]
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
        self._plot_dist.setLabel('bottom', f'állapot rang (0={STATE_NAMES[0]} → {k - 1}={STATE_NAMES[-1]})')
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
                                                                  style=Qt.PenStyle.DashLine),
                                                  name='γ_t (jelenlegi)')
        layout.addWidget(self._plot_dist, stretch=3)
        # === Info label ===
        self._info = QLabel('⏳ Várakozás ZMQ adatra...')
        self._info.setTextFormat(Qt.TextFormat.RichText)
        self._info.setStyleSheet(
            'color: #aa44ff; font-size: 12px; font-weight: bold; padding: 6px 10px; '
            'background-color: #1a1126; border: 1px solid #553388; border-radius: 4px;')
        layout.addWidget(self._info)


    def sync_state_config(self):
        """Sync Sankey and distribution axes to active state schema."""
        k = max(1, len(STATE_NAMES))
        self._plot_sankey.setYRange(-0.7, k - 0.3)
        self._plot_sankey.setLabel('left', f'állapot rang (0={STATE_NAMES[0]} → {k - 1}={STATE_NAMES[-1]})')
        self._plot_dist.setLabel('bottom', f'állapot rang (0={STATE_NAMES[0]} → {k - 1}={STATE_NAMES[-1]})')
        ticks = [[(i, STATE_NAMES[i]) for i in range(k)]]
        self._plot_sankey.getAxis('left').setTicks(ticks)
        self._plot_dist.getAxis('bottom').setTicks(ticks)
        self._refresh_sankey()
        self._refresh_distribution()
        self._update_info()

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
        for line in self._flow_lines:
            self._plot_sankey.removeItem(line)
        self._flow_lines.clear()
        k = min(len(STATE_ORDER), len(STATE_NAMES))
        if k <= 0:
            return
        left_spots, right_spots = [], []
        for rang in range(k):
            color = QColor(STATE_COLORS[rang % len(STATE_COLORS)])
            left_spots.append({'pos': (0, rang), 'brush': pg.mkBrush(color),
                                 'pen': pg.mkPen('#fff', width=1)})
            right_spots.append({'pos': (10, rang), 'brush': pg.mkBrush(color),
                                  'pen': pg.mkPen('#fff', width=1)})
        self._nodes_left.setData(left_spots)
        self._nodes_right.setData(right_spots)
        if not self._transmat or len(self._transmat) < k:
            return
        for rang_i in range(k):
            vi = STATE_ORDER[rang_i]
            if vi >= len(self._transmat):
                continue
            row = self._transmat[vi]
            for rang_j in range(k):
                vj = STATE_ORDER[rang_j]
                if vj >= len(row):
                    continue
                aij = float(row[vj])
                if aij < self.MIN_FLOW:
                    continue
                color = QColor(STATE_COLORS[rang_i % len(STATE_COLORS)])
                alpha = int(80 + 175 * min(1.0, aij / 0.5))
                color.setAlpha(alpha)
                width = max(1.0, aij * 20)
                pen = pg.mkPen(color, width=width, style=Qt.PenStyle.SolidLine)
                t = [0, 5, 10]
                y_path = [rang_i, (rang_i + rang_j) / 2.0, rang_j]
                line = pg.PlotCurveItem(t, y_path, pen=pen)
                self._plot_sankey.addItem(line)
                self._flow_lines.append(line)

    def _refresh_distribution(self):
        """Oszlopdiagram (stacionárius) + γ_t overlay (posterior) frissítése."""
        k = min(len(STATE_ORDER), len(STATE_NAMES))
        if k <= 0 or not self._stationary or len(self._stationary) < k:
            self._bar_stat.setOpts(x=[], height=[])
            self._gamma_curve.setData([], [])
            return
        xs = list(range(k))
        heights = [max(0.0, float(self._stationary[STATE_ORDER[rang]]))
                    for rang in range(k)]
        brushes = [pg.mkBrush(STATE_COLORS[rang % len(STATE_COLORS)]) for rang in range(k)]
        self._bar_stat.setOpts(x=xs, height=heights, width=0.6, brushes=brushes)
        if self._posterior and len(self._posterior) >= k:
            gammas = [max(0.0, float(self._posterior[STATE_ORDER[rang]]))
                       for rang in range(k)]
            self._gamma_curve.setData(xs, gammas)
        else:
            self._gamma_curve.setData([], [])

    def _update_info(self):
        """Info label — domináns átmenet + leggyakoribb állapot."""
        if not self._transmat or not self._stationary:
            return
        k = min(len(STATE_ORDER), len(STATE_NAMES))
        dom_trans_name = '---'
        dom_trans_val = 0.0
        for i in range(min(k, len(self._transmat))):
            row = self._transmat[i]
            for j in range(min(k, len(row))):
                if i == j:
                    continue
                aij = float(row[j])
                if aij > dom_trans_val:
                    dom_trans_val = aij
                    ri = _viterbi_to_rang(i)
                    rj = _viterbi_to_rang(j)
                    if ri < len(STATE_NAMES) and rj < len(STATE_NAMES):
                        dom_trans_name = f"{STATE_NAMES[ri]}→{STATE_NAMES[rj]}"
        self_loop_val = 0.0
        if 0 <= self._curr_state < len(self._transmat):
            row = self._transmat[self._curr_state]
            if 0 <= self._curr_state < len(row):
                self_loop_val = float(row[self._curr_state])
        most_common_idx = int(np.argmax(self._stationary)) if self._stationary else 0
        most_common_rang = _viterbi_to_rang(most_common_idx)
        most_common_name = STATE_NAMES[most_common_rang] if 0 <= most_common_rang < len(STATE_NAMES) else '---'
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



# ─── Tab 5: HMM Paraméterek (real-time grafikon + küszöbértékek + magyarázat) ───


class HMMParametersWidget(QWidget):
    """Tab 5: HMM paraméterek valós idejű vizualizációja — minden metrika grafikonon.

    PLOT 1 — Anomália Score Timeline:
      anomaly_score [0,1] + küszöb vonalak (WARN sárga, CRIT piros).
      Formula: score = w_ll·LL + w_trans·Trans + w_osc·Osc.

    PLOT 2 — Kaszkád komponensek (LL/Trans/Osc) + component küszöb:
      score_ll, score_trans, score_osc görbék, küszöb = WARN·0.6.

    PLOT 3 — Forecast (E[r1]/E[r5]) + transition_prob + trend_strength:
      E[r1]/E[r5] oszlopok (zöld/piros), transition_prob görbe, trend_strength görbe.

    PLOT 4 — Tartósság (duration) + volatilitás + alt_state_prob:
      duration oszlop, vol görbe, alt_state_prob oszlop (csapda gyanú >30%).

    INFO PANEL — statikus model paraméterek: p_change, súlyok, küszöbök, state_names.
    MAGYARÁZÓ SZÖVEG — minden metrika és küszöb magyarázata.
    """
    BUF_SIZE = 200

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet("background-color: #0d0d0d;")
        # Rolling buffers (time-series)
        self._anomaly = deque(maxlen=self.BUF_SIZE)
        self._score_ll = deque(maxlen=self.BUF_SIZE)
        self._score_trans = deque(maxlen=self.BUF_SIZE)
        self._score_osc = deque(maxlen=self.BUF_SIZE)
        self._ll_quality = deque(maxlen=self.BUF_SIZE)
        self._osc_smooth = deque(maxlen=self.BUF_SIZE)
        self._ret1 = deque(maxlen=self.BUF_SIZE)
        self._ret5 = deque(maxlen=self.BUF_SIZE)
        self._trans_prob = deque(maxlen=self.BUF_SIZE)
        self._trend_str = deque(maxlen=self.BUF_SIZE)
        self._dur = deque(maxlen=self.BUF_SIZE)
        self._vol = deque(maxlen=self.BUF_SIZE)
        self._alt_prob = deque(maxlen=self.BUF_SIZE)
        # Static model params (updated from bridge — pontos küszöbértékek)
        self._warn = 0.3
        self._crit = 0.6
        self._w_ll = 0.4
        self._w_trans = 0.35
        self._w_osc = 0.25
        self._p_change = 0.0
        # Current values for info labels
        self._anomaly_type = 'none'
        self._trend_dir = 0
        self._alt_name = '---'
        self._rare = False
        self._hmm_ll = 0.0
        # KL/S/H thresholds (model-derived baseline — instrument-adaptív)
        self._kl_w = 1.0
        self._kl_c = 2.0
        self._s_w = 0.5
        self._s_c = 1.0
        self._h_w = 0.70
        # State info (Paraméterek fül ⑤ szekció)
        self._state_name = '---'
        self._state_conf = 0.0

        pg.setConfigOptions(antialias=True)
        # QTabWidget — minden plot és paraméter külön fülön, NINCS görgetés (2026-11-02 fix)
        self._plot_tabs = QTabWidget()
        self._plot_tabs.setUsesScrollButtons(False)
        self._plot_tabs.setStyleSheet(
            "QTabWidget::pane { border: 1px solid #333; background-color: #0d0d0d; }"
            "QTabBar::tab { background-color: #1a1a1a; color: #aaa; padding: 5px 10px; font-size: 11px;"
            "               border: 1px solid #333; border-bottom: none; }"
            "QTabBar::tab:selected { background-color: #2a2a4a; color: #00d2ff; font-weight: bold; }")

        # === PLOT 1: Anomália Score + küszöbök ===
        self._plot1 = pg.PlotWidget(background='#0d0d0d')
        self._plot1.showGrid(x=True, y=True, alpha=0.15)
        self._plot1.setLabel('left', 'anomália score [0,1]')
        self._plot1.setLabel('bottom', 'HMM frissítés #')
        self._plot1.setTitle('① Anomália Score + küszöbértékek', color='#00d2ff', size='10pt')
        self._plot1.setYRange(-0.05, 1.05, padding=0.02)
        self._plot1.addLegend(offset=(10, 10))
        self._anom_curve = self._plot1.plot(
            pen=pg.mkPen('#ffffff', width=2.5),
            fillLevel=-0.05,
            brush=pg.mkBrush(0, 210, 255, 35),
            name='Anomaly score')
        # Küszöb vonalak (InfiniteLine — pontos értékekkel)
        self._warn_line = pg.InfiniteLine(pos=self._warn, angle=0,
            pen=pg.mkPen('#ffcc00', width=1.5, style=Qt.PenStyle.DashLine),
            label=f'WARN {self._warn:.3f}',
            labelOpts={'position': 0.02, 'color': '#ffcc00', 'fill': '#332200',
                       'anchors': [(0, 1), (0, 1)]})
        self._crit_line = pg.InfiniteLine(pos=self._crit, angle=0,
            pen=pg.mkPen('#ff4444', width=1.5, style=Qt.PenStyle.DashLine),
            label=f'CRIT {self._crit:.3f}',
            labelOpts={'position': 0.02, 'color': '#ff4444', 'fill': '#330000',
                       'anchors': [(0, 1), (0, 1)]})
        self._plot1.addItem(self._warn_line)
        self._plot1.addItem(self._crit_line)
        self._plot1.setMinimumHeight(60)
        self._plot1.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        # Plot 1 → Tab 1 (külön fül, teljes magasság) — QSplitter: plot+info húzható!
        _tab1 = QWidget(); _t1l = QVBoxLayout(_tab1)
        _t1l.setContentsMargins(0, 0, 0, 0); _t1l.setSpacing(2)
        _split1 = QSplitter(Qt.Orientation.Vertical)
        _split1.addWidget(self._plot1)
        # Info label Plot 1
        self._info1 = QLabel('⏳ Várakozás ZMQ adatra...')
        self._info1.setTextFormat(Qt.TextFormat.RichText)
        self._info1.setWordWrap(True)
        self._info1.setMaximumHeight(80)
        self._info1.setStyleSheet(
            'color: #ffffff; font-size: 11px; padding: 4px 8px; '
            'background-color: #111122; border: 1px solid #3366aa; border-radius: 3px;')
        _split1.addWidget(self._info1)
        _split1.setStretchFactor(0, 5)  # plot: 5x
        _split1.setStretchFactor(1, 1)  # info: 1x
        _split1.setSizes([450, 75])
        _t1l.addWidget(_split1)
        self._plot_tabs.addTab(_tab1, "① Anomália")

        # === PLOT 2: Kaszkád komponensek (LL/Trans/Osc) ===
        self._plot2 = pg.PlotWidget(background='#0d0d0d')
        self._plot2.showGrid(x=True, y=True, alpha=0.15)
        self._plot2.setLabel('left', 'folyamat metrika [0,1]')
        self._plot2.setLabel('bottom', 'HMM frissítés #')
        self._plot2.setTitle('② Anomália kaszkád: LL Fit + Trans + Osc', color='#00d2ff', size='10pt')
        self._plot2.setYRange(-0.05, 1.05, padding=0.02)
        self._plot2.addLegend(offset=(10, 10))
        self._sll_curve = self._plot2.plot(pen=pg.mkPen('#44ff88', width=2), name='LL illeszkedés (minta minőség)')
        self._strans_curve = self._plot2.plot(pen=pg.mkPen('#66ccff', width=2), name='Trans perzisztencia (A_ii)')
        self._sosc_curve = self._plot2.plot(pen=pg.mkPen('#aa44ff', width=2), name='Process simaság (1-choppy)')
        self._scasc_curve = self._plot2.plot(pen=pg.mkPen('#ffffff', width=2, style=Qt.PenStyle.DashLine), name='Kaszkád score [0,1]')
        self._comp_line = pg.InfiniteLine(pos=self._warn * 0.6, angle=0,
            pen=pg.mkPen('#ff8800', width=1, style=Qt.PenStyle.DashLine),
            label=f'komponens küszöb {self._warn*0.6:.3f}',
            labelOpts={'position': 0.02, 'color': '#ff8800', 'fill': '#332200',
                       'anchors': [(0, 1), (0, 1)]})
        self._plot2.addItem(self._comp_line)
        self._warn_ref_line = pg.InfiniteLine(pos=self._warn, angle=0,
            pen=pg.mkPen('#ffcc00', width=1, style=Qt.PenStyle.DotLine),
            label=f'WARN ref {self._warn:.3f}',
            labelOpts={'position': 0.02, 'color': '#ffcc00', 'fill': '#332200',
                       'anchors': [(0, 1), (0, 1)]})
        self._plot2.addItem(self._warn_ref_line)
        self._plot2.setMinimumHeight(60)
        self._plot2.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        # Plot 2 → Tab 2 (külön fül, teljes magasság) — QSplitter: plot+info húzható!
        _tab2 = QWidget(); _t2l = QVBoxLayout(_tab2)
        _t2l.setContentsMargins(0, 0, 0, 0); _t2l.setSpacing(2)
        _split2 = QSplitter(Qt.Orientation.Vertical)
        _split2.addWidget(self._plot2)
        # Info label Plot 2
        self._info2 = QLabel('⏳...')
        self._info2.setTextFormat(Qt.TextFormat.RichText)
        self._info2.setWordWrap(True)
        self._info2.setMaximumHeight(80)
        self._info2.setStyleSheet(
            'color: #ffffff; font-size: 11px; padding: 4px 8px; '
            'background-color: #111122; border: 1px solid #3366aa; border-radius: 3px;')
        _split2.addWidget(self._info2)
        _split2.setStretchFactor(0, 5)
        _split2.setStretchFactor(1, 1)
        _split2.setSizes([450, 75])
        _t2l.addWidget(_split2)
        self._plot_tabs.addTab(_tab2, "② Kaszkád")

        # === PLOT 3: Forecast (E[r1]/E[r5]) + TransProb + TrendStrength (2 önálló plot) ===
        self._plot3_a = pg.PlotWidget(background='#0d0d0d')
        self._plot3_a.showGrid(x=True, y=True, alpha=0.15)
        self._plot3_a.setLabel('left', 'E[r] hozam')
        self._plot3_a.setTitle('③/A Hozam Előrejelzés: E[r1] (1 bar) & E[r5] (5 bar)', color='#00d2ff', size='10pt')
        self._ret_zero_line = pg.InfiniteLine(pos=0, angle=0,
            pen=pg.mkPen('#555555', width=1, style=Qt.PenStyle.DashLine),
            label='E[r]=0 semleges',
            labelOpts={'position': 0.02, 'color': '#888888', 'fill': '#222222',
                       'anchors': [(0, 1), (0, 1)]})
        self._plot3_a.addItem(self._ret_zero_line)
        self._plot3_a.addLegend(offset=(10, 10))
        self._ret1_curve = self._plot3_a.plot(pen=pg.mkPen('#00ff44', width=2), name='E[r1] (1 bar ahead)')
        self._ret5_curve = self._plot3_a.plot(pen=pg.mkPen('#44ff88', width=1.5, style=Qt.PenStyle.DashLine), name='E[r5] (5 bar ahead)')
        self._plot3_a.setYRange(-0.35, 0.35, padding=0.05)
        self._plot3_a.setMinimumHeight(60)

        self._plot3_b = pg.PlotWidget(background='#0d0d0d')
        self._plot3_b.showGrid(x=True, y=True, alpha=0.15)
        self._plot3_b.setLabel('left', 'dinamika [0,1]')
        self._plot3_b.setLabel('bottom', 'HMM frissítés #')
        self._plot3_b.setTitle('③/B Trend & Átmenet: TransProb + TrendStrength', color='#00d2ff', size='10pt')
        self._plot3_b.addLegend(offset=(10, 10))
        self._tprob_curve = self._plot3_b.plot(pen=pg.mkPen('#66ccff', width=2), name='TransProb [0,1]')
        self._tstr_curve = self._plot3_b.plot(pen=pg.mkPen('#ffcc00', width=2), name='TrendStrength [0,1]')
        self._plot3_b.setYRange(-0.05, 1.05, padding=0.02)
        self._plot3_b.setMinimumHeight(60)

        _tab3 = QWidget(); _t3l = QVBoxLayout(_tab3)
        _t3l.setContentsMargins(0, 0, 0, 0); _t3l.setSpacing(2)
        _split3 = QSplitter(Qt.Orientation.Vertical)
        _split3.addWidget(self._plot3_a)
        _split3.addWidget(self._plot3_b)
        self._info3 = QLabel('⏳...')
        self._info3.setTextFormat(Qt.TextFormat.RichText)
        self._info3.setWordWrap(True)
        self._info3.setMaximumHeight(80)
        self._info3.setStyleSheet(
            'color: #ffffff; font-size: 11px; padding: 4px 8px; '
            'background-color: #111122; border: 1px solid #3366aa; border-radius: 3px;')
        _split3.addWidget(self._info3)
        _split3.setStretchFactor(0, 3)
        _split3.setStretchFactor(1, 3)
        _split3.setStretchFactor(2, 1)
        _split3.setSizes([200, 200, 75])
        _t3l.addWidget(_split3)
        self._plot_tabs.addTab(_tab3, "③ Forecast")

        # === PLOT 4: Tartósság (dur) + Volatilitás (σ) + AltStateProb (2 önálló plot) ===
        self._plot4_a = pg.PlotWidget(background='#0d0d0d')
        self._plot4_a.showGrid(x=True, y=True, alpha=0.15)
        self._plot4_a.setLabel('left', 'tartósság (bar)')
        self._plot4_a.setTitle('④/A Rezsim Várható Tartóssága (Duration, bar)', color='#00d2ff', size='10pt')
        self._plot4_a.addLegend(offset=(10, 10))
        self._dur_curve = self._plot4_a.plot(pen=pg.mkPen('#00d2ff', width=2), name='Duration (bar)')
        self._dur_thr_line = pg.InfiniteLine(pos=3.0, angle=0,
            pen=pg.mkPen('#ffcc00', width=1.5, style=Qt.PenStyle.DashLine),
            label='dur küszöb 3 bar (instabil)',
            labelOpts={'position': 0.02, 'color': '#ffcc00', 'fill': '#332200',
                       'anchors': [(0, 1), (0, 1)]})
        self._plot4_a.addItem(self._dur_thr_line)
        self._plot4_a.setYRange(0, 35, padding=0.05)
        self._plot4_a.setMinimumHeight(60)

        self._plot4_b = pg.PlotWidget(background='#0d0d0d')
        self._plot4_b.showGrid(x=True, y=True, alpha=0.15)
        self._plot4_b.setLabel('left', 'érték [σ, prob]')
        self._plot4_b.setLabel('bottom', 'HMM frissítés #')
        self._plot4_b.setTitle('④/B Volatilitás (σ) + Csapda Valószínűség (AltStateProb)', color='#00d2ff', size='10pt')
        self._plot4_b.addLegend(offset=(10, 10))
        self._vol_curve = self._plot4_b.plot(pen=pg.mkPen('#ff8800', width=2), name='Volatility (σ)')
        self._alt_curve = self._plot4_b.plot(pen=pg.mkPen('#ff4444', width=2), name='AltStateProb [0,1]')
        self._alt_line = pg.InfiniteLine(pos=0.3, angle=0,
            pen=pg.mkPen('#ff4444', width=1.5, style=Qt.PenStyle.DashLine),
            label='csapda küszöb 0.300',
            labelOpts={'position': 0.02, 'color': '#ff4444', 'fill': '#330000',
                       'anchors': [(0, 1), (0, 1)]})
        self._plot4_b.addItem(self._alt_line)
        self._vol_thr_line = pg.InfiniteLine(pos=1.0, angle=0,
            pen=pg.mkPen('#ff8800', width=1, style=Qt.PenStyle.DashLine),
            label='vol küszöb 1.0σ',
            labelOpts={'position': 0.02, 'color': '#ff8800', 'fill': '#332200',
                       'anchors': [(0, 1), (0, 1)]})
        self._plot4_b.addItem(self._vol_thr_line)
        self._plot4_b.setYRange(-0.05, 2.0, padding=0.03)
        self._plot4_b.setMinimumHeight(60)

        _tab4 = QWidget(); _t4l = QVBoxLayout(_tab4)
        _t4l.setContentsMargins(0, 0, 0, 0); _t4l.setSpacing(2)
        _split4 = QSplitter(Qt.Orientation.Vertical)
        _split4.addWidget(self._plot4_a)
        _split4.addWidget(self._plot4_b)
        self._info4 = QLabel('⏳...')
        self._info4.setTextFormat(Qt.TextFormat.RichText)
        self._info4.setWordWrap(True)
        self._info4.setMaximumHeight(80)
        self._info4.setStyleSheet(
            'color: #ffffff; font-size: 11px; padding: 4px 8px; '
            'background-color: #111122; border: 1px solid #3366aa; border-radius: 3px;')
        _split4.addWidget(self._info4)
        _split4.setStretchFactor(0, 3)
        _split4.setStretchFactor(1, 3)
        _split4.setStretchFactor(2, 1)
        _split4.setSizes([200, 200, 75])
        _t4l.addWidget(_split4)
        self._plot_tabs.addTab(_tab4, "④ Tartósság & Vol")

        # === TAB 5 (PARAMÉTEREK & KÜSZÖBÖK): ⚙️ HMM Paraméterek & Küszöbök ===
        _tab5 = QWidget(); _tab5_outer = QVBoxLayout(_tab5)
        _tab5_outer.setContentsMargins(0, 0, 0, 0)
        _scroll5 = QScrollArea()
        _scroll5.setWidgetResizable(True)
        _scroll5.setStyleSheet(
            "QScrollArea { border: none; background-color: #0d0d0d; }"
            "QScrollBar:vertical { background: #1a1a1a; width: 10px; }"
            "QScrollBar::handle:vertical { background: #3366aa; border-radius: 5px; min-height: 30px; }"
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }"
            "QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: none; }")
        _scroll_content = QWidget()
        _t5l = QVBoxLayout(_scroll_content)
        _t5l.setContentsMargins(4, 4, 4, 4); _t5l.setSpacing(3)
        _ps = ('color: #ffffff; font-size: 11px; padding: 5px 8px; '
               'background-color: #111122; border: 1px solid #3366aa; border-radius: 3px;')
        # ① Score képlet
        self._param_formula = QLabel('📐 Anomália score képlet — várakozás adatra...')
        self._param_formula.setTextFormat(Qt.TextFormat.RichText)
        self._param_formula.setWordWrap(True)
        self._param_formula.setStyleSheet(_ps)
        _t5l.addWidget(self._param_formula)
        # ② Küszöbértékek
        self._param_thresholds = QLabel('🎚️ Küszöbértékek — várakozás adatra...')
        self._param_thresholds.setTextFormat(Qt.TextFormat.RichText)
        self._param_thresholds.setWordWrap(True)
        self._param_thresholds.setStyleSheet(_ps)
        _t5l.addWidget(self._param_thresholds)
        # ③ Kalibráció
        self._param_calibration = QLabel('🔄 Kalibráció — várakozás adatra...')
        self._param_calibration.setTextFormat(Qt.TextFormat.RichText)
        self._param_calibration.setWordWrap(True)
        self._param_calibration.setStyleSheet(_ps)
        _t5l.addWidget(self._param_calibration)
        # ④ KL/S/H küszöbök
        self._param_klsh = QLabel('📊 KL/S/H küszöbök — várakozás adatra...')
        self._param_klsh.setTextFormat(Qt.TextFormat.RichText)
        self._param_klsh.setWordWrap(True)
        self._param_klsh.setStyleSheet(_ps)
        _t5l.addWidget(self._param_klsh)
        # ⑤ Állapot információ
        self._param_state = QLabel('🏷️ Állapot információ — várakozás adatra...')
        self._param_state.setTextFormat(Qt.TextFormat.RichText)
        self._param_state.setWordWrap(True)
        self._param_state.setStyleSheet(_ps)
        _t5l.addWidget(self._param_state)
        # ⑥ Score hozzájárulás
        self._param_contrib = QLabel('📈 Score hozzájárulás — várakozás adatra...')
        self._param_contrib.setTextFormat(Qt.TextFormat.RichText)
        self._param_contrib.setWordWrap(True)
        self._param_contrib.setStyleSheet(_ps)
        _t5l.addWidget(self._param_contrib)
        _t5l.addStretch()
        _scroll5.setWidget(_scroll_content)
        _tab5_outer.addWidget(_scroll5)
        self._plot_tabs.addTab(_tab5, "⚙️ Küszöbök & Info")

        # Fülváltáskor frissíti az újonnan látható fül adatait
        self._plot_tabs.currentChanged.connect(self._on_tab_changed)
        # QTabWidget finalization — a tab widget a fő layout-ba
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self._plot_tabs)

    def set_data(self, anomaly_score, score_ll, score_trans, score_osc,
                 ret1, ret5, trans_prob, trend_str, trend_dir,
                 dur, vol, alt_prob, alt_name, rare,
                 anomaly_type, hmm_ll,
                 warn, crit, w_ll, w_trans, w_osc, p_change,
                 kl_w=None, kl_c=None, s_w=None, s_c=None, h_w=None,
                 state_name=None, state_conf=None, append_history=True):
        """Adat frissítése a ZMQ üzenetből (1 valódi HMM frissítés = 1 hívás).

        Csak  esetén hívják — hold-mode-ban nem appendálunk.
        A statikus paraméterek (warn/crit/weights/p_change) minden hívásnál frissülnek,
        de csak akkor kell a küszöbvonalakat mozgatni, ha értékük változott.
        """
        if append_history:
            self._anomaly.append(float(anomaly_score))
            self._score_ll.append(float(score_ll))
            self._score_trans.append(float(score_trans))
            self._score_osc.append(float(score_osc))
            # Folyamat minőség és perzisztencia görbék (mindig aktív, görbét rajzoló komponensek)
            ll_val = float(hmm_ll)
            ll_q = max(0.05, min(1.0, (ll_val - (-650.0)) / ((-100.0) - (-650.0))))
            osc_s = max(0.05, 1.0 - float(score_osc))
            self._ll_quality.append(ll_q)
            self._osc_smooth.append(osc_s)
            self._ret1.append(float(ret1))
            self._ret5.append(float(ret5))
            self._trans_prob.append(float(trans_prob))
            self._trend_str.append(float(trend_str))
            self._dur.append(float(dur))
            self._vol.append(float(vol))
            self._alt_prob.append(float(alt_prob))
        # Current values (info labelshez)
        self._last_anomaly_score = float(anomaly_score)
        self._last_alt_prob = float(alt_prob)
        self._anomaly_type = anomaly_type or 'none'
        self._trend_dir = int(trend_dir)
        self._alt_name = alt_name or '---'
        self._rare = bool(rare)
        self._hmm_ll = float(hmm_ll)
        # Static params frissítése + küszöbvonalak mozgatása ha változtak
        changed = False
        if warn is not None and abs(float(warn) - self._warn) > 1e-9:
            self._warn = float(warn); changed = True
        if crit is not None and abs(float(crit) - self._crit) > 1e-9:
            self._crit = float(crit); changed = True
        self._w_ll = float(w_ll) if w_ll is not None else self._w_ll
        self._w_trans = float(w_trans) if w_trans is not None else self._w_trans
        self._w_osc = float(w_osc) if w_osc is not None else self._w_osc
        self._p_change = float(p_change) if p_change is not None else self._p_change
        # KL/S/H küszöbök frissítése
        if kl_w is not None: self._kl_w = float(kl_w)
        if kl_c is not None: self._kl_c = float(kl_c)
        if s_w is not None: self._s_w = float(s_w)
        if s_c is not None: self._s_c = float(s_c)
        if h_w is not None: self._h_w = float(h_w)
        if state_name is not None: self._state_name = str(state_name)
        if state_conf is not None: self._state_conf = float(state_conf)
        if changed:
            self._warn_line.setPos(self._warn)
            self._warn_line.label.setText(f'WARN {self._warn:.3f}')
            self._crit_line.setPos(self._crit)
            self._crit_line.label.setText(f'CRIT {self._crit:.3f}')
            self._comp_line.setPos(self._warn * 0.6)
            self._comp_line.label.setText(f'komponens küszöb {self._warn*0.6:.3f}')
            self._warn_ref_line.setPos(self._warn)
            self._warn_ref_line.label.setText(f'WARN ref {self._warn:.3f}')
        self._update_params()
        self._refresh()

    def _refresh(self):
        """Minden al-fül adatainak frissítése a rolling buffer-ből (élő görbék minden fülön)."""
        for i in range(self._plot_tabs.count()):
            self._refresh_tab(i)

    def _refresh_tab(self, idx):
        """Egy adott fül adatainak frissítése a rolling buffer-ből — közvetlen numpy tömbökkel."""
        if idx == 4:  # ⚙️ Paraméterek & Info
            self._update_params()
            return
        n = len(self._anomaly)
        if n == 0:
            return
        x = np.arange(n, dtype=np.int32)
        visible = min(n, 200)
        x_min = max(0, n - visible)
        x_max = max(1, n - 1)
        if idx == 0:  # ① Anomália
            anom_arr = np.array(self._anomaly, dtype=np.float32)
            self._anom_curve.setData(x, anom_arr)
            self._plot1.setXRange(x_min, x_max, padding=0.02)
            y_max1 = max(1.05, float(np.max(anom_arr)) + 0.1) if n else 1.05
            self._plot1.setYRange(-0.05, y_max1, padding=0.02)
            self._plot1.replot()
            self._update_info(1)
        elif idx == 1:  # ② Kaszkád
            self._sll_curve.setData(x, np.array(self._ll_quality, dtype=np.float32))
            self._strans_curve.setData(x, np.array(self._trans_prob, dtype=np.float32))
            self._sosc_curve.setData(x, np.array(self._osc_smooth, dtype=np.float32))
            self._scasc_curve.setData(x, np.array(self._anomaly, dtype=np.float32))
            self._plot2.setXRange(x_min, x_max, padding=0.02)
            self._plot2.setYRange(-0.05, 1.05, padding=0.02)
            self._plot2.replot()
            self._update_info(2)
        elif idx == 2:  # ③ Forecast
            ret1_arr = np.array(self._ret1, dtype=np.float32)
            ret5_arr = np.array(self._ret5, dtype=np.float32)
            self._ret1_curve.setData(x, ret1_arr)
            self._ret5_curve.setData(x, ret5_arr)
            self._plot3_a.setXRange(x_min, x_max, padding=0.02)
            r_vals = np.concatenate([ret1_arr, ret5_arr]) if len(ret1_arr) else np.array([])
            r_abs_max = max(0.04, float(np.max(np.abs(r_vals))) * 1.35) if len(r_vals) else 0.10
            self._plot3_a.setYRange(-r_abs_max, r_abs_max, padding=0.05)
            self._plot3_a.replot()

            self._tprob_curve.setData(x, np.array(self._trans_prob, dtype=np.float32))
            self._tstr_curve.setData(x, np.array(self._trend_str, dtype=np.float32))
            self._plot3_b.setXRange(x_min, x_max, padding=0.02)
            self._plot3_b.setYRange(-0.05, 1.05, padding=0.02)
            self._plot3_b.replot()
            self._update_info(3)
        elif idx == 3:  # ④ Tartósság
            dur_arr = np.array(self._dur, dtype=np.float32)
            self._dur_curve.setData(x, dur_arr)
            self._plot4_a.setXRange(x_min, x_max, padding=0.02)
            d_max = max(10.0, float(np.max(dur_arr)) * 1.2) if n else 35.0
            self._plot4_a.setYRange(0, d_max, padding=0.05)
            self._plot4_a.replot()

            vol_arr = np.array(self._vol, dtype=np.float32)
            alt_arr = np.array(self._alt_prob, dtype=np.float32)
            self._vol_curve.setData(x, vol_arr)
            self._alt_curve.setData(x, alt_arr)
            self._plot4_b.setXRange(x_min, x_max, padding=0.02)
            v_max = max(1.2, float(np.max(vol_arr)) * 1.2) if n else 2.0
            self._plot4_b.setYRange(-0.05, v_max, padding=0.03)
            self._plot4_b.replot()
            self._update_info(4)

    def _on_tab_changed(self, idx):
        """Fülváltáskor frissíti és azonnal újrarajzolja a látható fül grafikonjait."""
        self._refresh_tab(idx)
        QTimer.singleShot(25, lambda: self._refresh_tab(idx))

    def _update_info(self, tab=None):
        if not self._anomaly:
            return
        a = self._anomaly[-1]
        sll = self._score_ll[-1]
        strans = self._score_trans[-1]
        sosc = self._score_osc[-1]
        r1 = self._ret1[-1]
        r5 = self._ret5[-1]
        tp = self._trans_prob[-1]
        ts = self._trend_str[-1]
        dur = self._dur[-1]
        vol = self._vol[-1]
        ap = self._alt_prob[-1]
        comp_thr = self._warn * 0.6

        # --- INFO 1: Anomália Score ---
        if a >= self._crit:
            a_emoji, a_col = '🔴', '#ff4444'
        elif a >= self._warn:
            a_emoji, a_col = '🟡', '#ffcc00'
        else:
            a_emoji, a_col = '🟢', '#00ff88'
        type_emoji = {'none': '·', 'manipulation': '⚠️manip', 'trend_reversal': '🔄forduló',
                      'unexplained': '❓magyarázatlan'}.get(self._anomaly_type, '?')
        self._info1.setText(
            f"{a_emoji} <b style='color:{a_col}'>score={a:.3f}</b> "
            f"| formula: <b>{self._w_ll:.2f}</b>·LL + <b>{self._w_trans:.2f}</b>·Trans + <b>{self._w_osc:.2f}</b>·Osc<br>"
            f"Küszöbök: <span style='color:#ffcc00'>WARN={self._warn:.3f}</span> "
            f"<span style='color:#ff4444'>CRIT={self._crit:.3f}</span> "
            f"| típus: <b style='color:#aa44ff'>{type_emoji}</b> "
            f"| LL={self._hmm_ll:.1f} (log-likelihood, alacsony=anomália)")

        # --- INFO 2: Kaszkád komponensek ---
        scores = {'LL': sll, 'Trans': strans, 'Osc': sosc}
        dominant = max(scores, key=scores.get)
        dom_col = {'LL': '#44ff88', 'Trans': '#66ccff', 'Osc': '#aa44ff'}[dominant]
        self._info2.setText(
            f"LL:<span style='color:#44ff88'>{sll:.3f}</span> "
            f"Trans:<span style='color:#66ccff'>{strans:.3f}</span> "
            f"Osc:<span style='color:#aa44ff'>{sosc:.3f}</span> "
            f"| domináns: <b style='color:{dom_col}'>{dominant}</b> "
            f"| komponens küszöb: <span style='color:#ff8800'>{comp_thr:.3f}</span><br>"
            f"<span style='color:#888;font-size:10px'>LL = log-likelihood meglepetés (alacsony LL → szokatlan) | "
            f"Trans = átmenet ritkasága (1−P(átmenet)) | Osc = oszcilláció (gyors állapotváltás gyakorisága)</span>")

        # --- INFO 3: Forecast + TransProb + TrendStrength ---
        r1_col = '#00ff44' if r1 > 0 else ('#ff4444' if r1 < 0 else '#66ccff')
        r5_col = '#00ff44' if r5 > 0 else ('#ff4444' if r5 < 0 else '#66ccff')
        dir_icon = '⬆LONG' if self._trend_dir > 0 else ('⬇SHORT' if self._trend_dir < 0 else '·NEUTRAL')
        dir_col = '#00ff44' if self._trend_dir > 0 else ('#ff4444' if self._trend_dir < 0 else '#66ccff')
        self._info3.setText(
            f"E[r1]:<span style='color:{r1_col}'>{r1:+.5f}</span> "
            f"E[r5]:<span style='color:{r5_col}'>{r5:+.5f}</span> "
            f"| TransProb:<span style='color:#66ccff'>{tp:.3f}</span> "
            f"TrendStr:<span style='color:#ffcc00'>{ts:.3f}</span> "
            f"dir:<b style='color:{dir_col}'>{dir_icon}</b><br>"
            f"<span style='color:#888;font-size:10px'>E[r1]=1 bar ahead return forecast (A·μ) | "
            f"E[r5]=5 bar (A⁵·μ) | TransProb=átmenet valószínűség [0,1] | "
            f"TrendStr=trend erősség [0=bear, 1=bull]</span>")

        # --- INFO 4: Tartósság + Vol + AltState ---
        alt_col = '#ff4444' if ap > 0.3 else ('#ffcc00' if ap > 0.15 else '#66ccff')
        rare_str = (f"<span style='color:#ff4444;font-weight:bold'>⚠rare</span>"
                    if self._rare else "<span style='color:#66ccff'>normál</span>")
        vol_col = '#ff8800' if vol > 1.5 else '#66ccff'
        dur_col = '#00ff88' if dur > 8 else ('#ffcc00' if dur > 3 else '#ff4444')
        self._info4.setText(
            f"Dur:<span style='color:{dur_col}'>{dur:.1f} bar</span> "
            f"Vol:<span style='color:{vol_col}'>{vol:.3f}σ</span> "
            f"| Alt:<span style='color:{alt_col}'>{self._alt_name} {ap*100:.0f}%</span> "
            f"| átmenet: {rare_str}<br>"
            f"<span style='color:#888;font-size:10px'>Dur=várható tartózkodási idő 1/(1−Aᵢᵢ) (nagy=stabil trend) | "
            f"Vol=állapot volatilitás (σ, >1.5=változékony) | "
            f"Alt=2. legvalószínűbb állapot (>30%=csapda gyanú, manipuláció!)</span>")

    def _update_params(self):
        """Paraméterek fül — 6 szekció frissítése rich HTML-ben (csak ha Tab 5 aktív)."""
        a = self._anomaly[-1] if self._anomaly else getattr(self, '_last_anomaly_score', 0.0)
        sll = self._score_ll[-1] if self._score_ll else 0.0
        strans = self._score_trans[-1] if self._score_trans else 0.0
        sosc = self._score_osc[-1] if self._score_osc else 0.0
        ap = self._alt_prob[-1] if self._alt_prob else getattr(self, '_last_alt_prob', 0.0)
        ll_c = self._w_ll * sll
        tr_c = self._w_trans * strans
        osc_c = self._w_osc * sosc
        total = ll_c + tr_c + osc_c
        comp_thr = self._warn * 0.6
        baseline = max(0.0, self._warn - 0.15)
        # ① Score képlet
        self._param_formula.setText(
            f"<b style='color:#00d2ff'>📐 ANOMÁLIA SCORE KÉPLET</b><br>"
            f"score = w_LL · LL + w_Trans · Trans + w_Osc · Osc<br><br>"
            f"<b style='color:#fff;font-size:13px'>{total:.3f}</b> = "
            f"<span style='color:#44ff88'>{self._w_ll:.2f}·{sll:.3f}</span> + "
            f"<span style='color:#66ccff'>{self._w_trans:.2f}·{strans:.3f}</span> + "
            f"<span style='color:#aa44ff'>{self._w_osc:.2f}·{sosc:.3f}</span><br>"
            f"&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;= "
            f"<span style='color:#44ff88'>{ll_c:.3f}</span> + "
            f"<span style='color:#66ccff'>{tr_c:.3f}</span> + "
            f"<span style='color:#aa44ff'>{osc_c:.3f}</span><br>"
            f"<span style='color:#888;font-size:9px'>"
            f"<b>Magyarázat:</b> A score [0,1] a három anomália-komponens súlyozott összege. "
            f"LL = log-likelihood meglepetés (alacsony LL → szokatlan minta, ritka megfigyelés). "
            f"Trans = átmenet ritkasága (1−P(átmenet), ritka átmenet → magas érték). "
            f"Osc = oszcilláció (gyors állapotváltás gyakorisága, choppy piac → magas).<br>"
            f"<b>Példa:</b> score=0.342, WARN=0.287 → a piac enyhén szokatlan. "
            f"Ha Osc dominál (mint itt), choppy/manipulált piac gyanú — óvatosan a pozícióval!"
            f"</span>")
        # ② Küszöbértékek
        pct = min(100, int(total * 100))
        bar = '█' * (pct // 5) + '░' * (20 - pct // 5)
        if total >= self._crit:
            st = "<span style='color:#ff4444;font-weight:bold'>🔴 CRIT felett!</span>"
        elif total >= self._warn:
            st = "<span style='color:#ffcc00;font-weight:bold'>⚠ WARN felett!</span>"
        else:
            st = "<span style='color:#44ff88'>✅ normál</span>"
        self._param_thresholds.setText(
            f"<b style='color:#00d2ff'>🎚️ KÜSZÖBÉRTÉKEK</b><br>"
            f"<span style='font-family:monospace;font-size:10px'>{bar}</span> "
            f"score={total:.3f} {st}<br>"
            f"WARN=<span style='color:#ffcc00'>{self._warn:.3f}</span> | "
            f"CRIT=<span style='color:#ff4444'>{self._crit:.3f}</span> | "
            f"komponens küszöb=<span style='color:#ff8800'>{comp_thr:.3f}</span> | "
            f"csapda küszöb=<span style='color:#ff4444'>0.300</span><br>"
            f"<span style='color:#888;font-size:9px'>"
            f"<b>Magyarázat:</b> WARN=baseline+0.15 (enyhe eltérés a normától). "
            f"CRIT=baseline+0.35 (erős, egyértelmű anomália). "
            f"Komponens küszöb=WARN·0.6 (egy komponens sem dominálhat túlságosan). "
            f"Csapda küszöb=0.300 (alt állapot >30% → manipuláció/csapda gyanú!).<br>"
            f"<b>Példa:</b> score=0.342 > WARN=0.287 → ⚠ figyelmeztetés, de < CRIT=0.487 → nem kritikus. "
            f"Pozíciót védeni, újat nem nyitni, amíg score vissza nem esik WARN alá."
            f"</span>")
        # ③ Kalibráció (p_change adaptáció)
        pc = self._p_change
        pcn = int(min(1.0, pc / 0.8) * 20)
        pc_bar = '█' * pcn + '░' * (20 - pcn)
        ridx = 0 if pc < 0.10 else (1 if pc < 0.20 else (2 if pc < 0.35 else 3))
        rnames = ["nagyon stabil", "alapértelmezett (BTCUSD)",
                  "közepesen choppy", "nagyon choppy (XAUUSD)"]
        rows = [(0.50, 0.30, 0.20, '&lt;0.10 stabil'),
                (0.40, 0.35, 0.25, '&lt;0.20 alapért.'),
                (0.35, 0.30, 0.35, '&lt;0.35 choppy'),
                (0.30, 0.25, 0.45, '≥0.35 v.choppy')]
        tbl = "<table style='font-size:10px;color:#aaa;border-spacing:4px 0'>"
        for i, (wl, wt, wo, lab) in enumerate(rows):
            mk = " ◀ AKTUÁLIS" if i == ridx else ""
            bg = "background-color:#223354;" if i == ridx else ""
            tbl += (f"<tr style='{bg}'><td style='padding:1px 6px'>{lab}</td>"
                    f"<td style='color:#44ff88;padding:1px 6px'>{wl:.2f}</td>"
                    f"<td style='color:#66ccff;padding:1px 6px'>{wt:.2f}</td>"
                    f"<td style='color:#aa44ff;padding:1px 6px'>{wo:.2f}</td>"
                    f"<td style='color:#ffcc00'>{mk}</td></tr>")
        tbl += "</table>"
        self._param_calibration.setText(
            f"<b style='color:#00d2ff'>🔄 KALIBRÁCIÓ (p_change adaptáció)</b><br>"
            f"p_change = <b style='color:#fff'>{pc:.3f}</b> → "
            f"<b style='color:#ffcc00'>{rnames[ridx]}</b><br>"
            f"<span style='font-family:monospace;font-size:10px'>{pc_bar}</span> [0, 0.8]<br>"
            f"{tbl}<br>"
            f"<span style='color:#888;font-size:10px'>Baseline E[score]={baseline:.3f} | "
            f"WARN=baseline+0.15={baseline+0.15:.3f} | "
            f"CRIT=baseline+0.35={baseline+0.35:.3f}</span><br>"
            f"<span style='color:#888;font-size:9px'>"
            f"<b>Magyarázat:</b> p_change=Σπᵢ(1−Aᵢᵢ)=várható állapotváltozás/bar. "
            f"Alacsony (&lt;0.10)=stabil trend (BTCUSD) → LL súly nagy, érzékenyebb detektor. "
            f"Magas (&gt;0.35)=choppy (XAUUSD) → Osc súly nagy, kevesebb false+. "
            f"A súlyok automatikusan adaptálódnak az instrumentum profiljához.<br>"
            f"<b>Példa:</b> p_change=0.32 → 'közepesen choppy', Osc súly=0.35. "
            f"Ez azt jelenti, hogy a choppy viselkedést az Osc komponens fogja leginkább jelzeni."
            f"</span>")
        # ④ KL/S/H küszöbök
        self._param_klsh.setText(
            f"<b style='color:#00d2ff'>📊 KL / S / H KÜSZÖBÖK</b><br>"
            f"KL (rezsim eltérés):  warn=<span style='color:#ffcc00'>{self._kl_w:.2f}</span>  "
            f"crit=<span style='color:#ff4444'>{self._kl_c:.2f}</span><br>"
            f"S  (rezsim váltás):   warn=<span style='color:#ffcc00'>{self._s_w:.2f}</span>  "
            f"crit=<span style='color:#ff4444'>{self._s_c:.2f}</span><br>"
            f"H  (entrópia [0,1]):  warn=<span style='color:#ffcc00'>{self._h_w:.2f}</span>  "
            f"(fix, instrument-független)<br>"
            f"<span style='color:#888;font-size:9px'>"
            f"<b>Magyarázat:</b> KL=D_KL(γ_t‖π*)=rezsim eltérés a stacionáriustól "
            f"(magas=új rezsim, pl. trend→range váltás). "
            f"S=D_KL(γ_t‖γ_(t-1))=rezsim váltás hirtelensége (magas=hirtelen váltás). "
            f"H=entrópia [0,1]=bizonytalanság (magas=nem egyértelmű állapot).<br>"
            f"<b>Példa:</b> KL=1.2 > warn=1.05 → rezsim eltérés történik. "
            f"S=0.4 > warn=0.33 → a váltás hirtelen. H=0.65 &lt; 0.70 → még azonosítható állapot."
            f"</span>")
        # ⑤ Állapot információ
        tm = {'none': '· normál', 'manipulation': '⚠️ manipuláció',
              'trend_reversal': '🔄 forduló', 'unexplained': '❓ magyarázatlan'}
        ts = tm.get(self._anomaly_type, '?')
        rs = ('<span style="color:#ff4444;font-weight:bold">⚠ rare</span>'
              if self._rare else '<span style="color:#66ccff">normál</span>')
        self._param_state.setText(
            f"<b style='color:#00d2ff'>🏷️ ÁLLAPOT INFORMÁCIÓ</b><br>"
            f"Aktuális: <b style='color:#00ff88'>{self._state_name}</b> "
            f"(conf=<span style='color:#66ccff'>{self._state_conf:.2f}</span>)<br>"
            f"Alt: <b style='color:#ffcc00'>{self._alt_name}</b> "
            f"(prob=<span style='color:#ff4444'>{ap*100:.0f}%</span>) | "
            f"átmenet: {rs}<br>"
            f"LL: <b style='color:#fff'>{self._hmm_ll:.1f}</b> "
            f"(alacsony=szokatlan) | típus: <b style='color:#aa44ff'>{ts}</b><br>"
            f"<span style='color:#888;font-size:9px'>"
            f"<b>Magyarázat:</b> Aktuális=legvalószínűbb HMM állapot (pl. bull_strong). "
            f"Alt=2. legvalószínűbb állapot (&gt;30%=csapda gyanú, manipuláció!). "
            f"LL=log-likelihood (alacsony=szokatlan megfigyelés). "
            f"Rare=ritka átmenet (anomália jel). Típus=anomália besorolás.<br>"
            f"<b>Példa:</b> bull_strong (conf=0.87) + alt=bear_weak 12% → stabil trend. "
            f"Ha alt >30% → watch out, lehetséges forduló/csapda. "
            f"Ha rare=True → ritka átmenet történt, fokozott figyelem!"
            f"</span>")
        # ⑥ Score hozzájárulás
        tsafe = total if total > 1e-9 else 1e-9
        lp, tp_, op = ll_c/tsafe*100, tr_c/tsafe*100, osc_c/tsafe*100
        lb, tb, ob = int(lp/5), int(tp_/5), int(op/5)
        dom = max([('LL', ll_c, '#44ff88'), ('Trans', tr_c, '#66ccff'),
                   ('Osc', osc_c, '#aa44ff')], key=lambda x: x[1])
        self._param_contrib.setText(
            f"<b style='color:#00d2ff'>📈 SCORE HOZZÁJÁRULÁS</b><br>"
            f"LL    <span style='font-family:monospace;color:#44ff88'>"
            f"{'█'*lb}{'░'*(20-lb)}</span> {ll_c:.3f} ({lp:.1f}%)<br>"
            f"Trans <span style='font-family:monospace;color:#66ccff'>"
            f"{'█'*tb}{'░'*(20-tb)}</span> {tr_c:.3f} ({tp_:.1f}%)<br>"
            f"Osc   <span style='font-family:monospace;color:#aa44ff'>"
            f"{'█'*ob}{'░'*(20-ob)}</span> {osc_c:.3f} ({op:.1f}%) "
            f"<b style='color:{dom[2]}'>◀ DOMINÁNS</b><br>"
            f"────────────────────────<br>"
            f"ÖSSZEN: <b style='color:#fff;font-size:13px'>{total:.3f}</b> → {st}<br>"
            f"<span style='color:#888;font-size:9px'>"
            f"<b>Magyarázat:</b> LL dominancia → szokatlan minta (hír/esemény hatás). "
            f"Trans dominancia → ritka átmenet (strukturális rezsim váltás). "
            f"Osc dominancia → choppy piac (manipuláció gyanú).<br>"
            f"<b>Példa:</b> Osc 32.7% domináns → a piac choppy/oszcilláló. "
            f"Ha LL dominálna → hír/esemény okozta az anomáliát. "
            f"Ha Trans → strukturális rezsim váltás történik (trend→range vagy fordítva)."
            f"</span>")

