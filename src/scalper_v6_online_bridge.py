#!/usr/bin/env python3
"""
Scalper V6 Online Bridge — TCP szerver a Merkava EA-nak + LGBM élő predikció

Architektúra:
  [Merkava EA (MT5)] --TCP socket 5556--> [Bridge: DollarBarAggregator + LGBM predict]
  [Bridge] --ZMQ PUB 5557--> [dual_hud_v6.py]

Protokoll (MQL5 Socket, port 5556 — InpDomBridgePort):
  - EA SocketConnect('127.0.0.1', 5556) — kliensként csatlakozik
  - TICK|time_msc|bid|ask|pos_type|pos_price|pos_profit|av1|av2|bv1|bv2|ap1|ap2|bp1|bp2|pivot_res_micro|pivot_sup_micro|pivot_res_sec|pivot_sup_sec|pivot_res_ter|pivot_sup_ter\n
  - HISTORY_START|N\n ... time_msc|bid|ask\n ... HISTORY_END\n
Pipeline:
  1. TCP szerver fogadja a tick-eket (MQL5 Socket protokoll)
  2. DollarBarAggregator: tick-ek → $0.5M dollar bars (ring buffer, 250 bar)
  3. Amikor új bar zár: build_features + regime_filter (scalper_copilot_v6.py)
  4. LGBM predict a v6 2min modellekkel (long + short)
  5. p_noise = min(p_long, p_short), signal = argmax + threshold
  6. Regime-aware filter (contra-trend suppress)
  7. FLIP: p_long<->p_short, signal csere
  8. ZMQ PUB 5557 a HUD-nak
"""
import sys, os, json, time, signal as sig_mod, threading, socket, io, contextlib, select
import numpy as np, pandas as pd
from datetime import datetime, timezone, timedelta

import zmq
import lightgbm as lgb

# scalper_copilot_v6 import (feature engineering + regime filter) — elnémítjuk a print-jét
sys.path.insert(0, '/data/LGBM_copilot/src')
_old_stdout = sys.stdout; sys.stdout = io.StringIO()
try:
    import scalper_copilot_v6 as v6
finally:
    sys.stdout = _old_stdout

# HMM anomália detektor (opcionális — ha a modell létezik, anomáliát jelez)
# Ha a modell nem található, a bridge továbbra is működik (csak LGBM predict)
try:
    from hmm_anomaly_detector import HMMAnomalyDetector
except Exception as _e:
    HMMAnomalyDetector = None
    print(f"[Bridge] HMM detektor nem elérhető (opcionális): {_e}", flush=True)

# ─── INSTRUMENT KONFIG (instrument_config.py-ból) ───
# A INSTRUMENT env változó választja: BTCUSD (alapértelmezett) vagy XAUUSD.
# Használat: INSTRUMENT=XAUUSD ./scalper_v6_start.sh start
# A modellek (LONG_MODEL/SHORT_MODEL), DOLLAR_THR, MT5_TZ_OFFSET instrument-specifikusak —
# soha nem keverednek a két instrument között (modellek prefix: BTCUSD_v6_* vagy XAUUSD_v6_*).
from instrument_config import (
    INSTRUMENT, MODEL_PREFIX, DOLLAR_THR, MT5_TZ_OFFSET,
    MODEL_DIR as _MODEL_DIR_PATH,
)
MODEL_DIR = str(_MODEL_DIR_PATH)  # string a kompatibilitásért (f-string használat)

# ─── BRIDGE KONFIG ───
LONG_MODEL = f'{MODEL_DIR}/{MODEL_PREFIX}_v6_long_2min_shap.txt'
SHORT_MODEL = f'{MODEL_DIR}/{MODEL_PREFIX}_v6_short_2min_shap.txt'
TCP_HOST = '0.0.0.0'
TCP_PORT = 5556          # Merkava EA InpDomBridgePort
ZMQ_PORT = 5557          # HUD SUB port
ZMQ_MODIFY_PORT = 5558   # Chart → Bridge REQ/REP (pending order modify)
CMD_HEARTBEAT_PATH = f'/tmp/bridge_cmd_heartbeat_{str(INSTRUMENT).upper()}.json'
RING_BUFFER_SIZE = 250   # bar ring buffer (100+ rolling window a regime-hez)
LONG_THR = 0.45          # fix threshold (XAUUSD 2min küszöbanalízis: 0.45 optimális)
SHORT_THR = 0.45         # fix threshold (XAUUSD 2min küszöbanalízis: 0.45 optimális)
MIN_BARS_FOR_PREDICT = 110  # minimum bar (rolling 100 + regime)
FORMING_BAR_PREDICT_EVERY = 50  # hány tickenként predikáljunk a formálódó bar-on
# EA által generált history_init.csv — 100 M1 bár (OnInit-ben írja)
# Instrument-független: az EA _Symbol-t használ, tehát a chart symbol-jának
# megfelelő M1 adatokat írja. Ha XAUUSD chart van, XAUUSD M1 adatok lesznek.
HISTORY_INIT_PATH = os.environ.get(
    'HISTORY_INIT_PATH',
    '/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/history_init.csv'
)
# MT5 szerver idő EEST (UTC+3), rendszer local CEST (UTC+2) → 1 óra eltolódás
# A timestamp-ek szerver EEST szerintiek, a chart-on local CEST-et mutatunk
# MT5_TZ_OFFSET az instrument_config-ból jön (jelenleg mindkét instrument-nél 1 óra).


_stdout_lock = threading.Lock()
_stdout_depth = 0
_stdout_orig = None


@contextlib.contextmanager
def suppress_stdout():
    """Thread-safe, ref-counted stdout suppression — prevents permanent StringIO hijack."""
    global _stdout_depth, _stdout_orig
    with _stdout_lock:
        if _stdout_depth == 0:
            _stdout_orig = sys.stdout
            sys.stdout = io.StringIO()
        _stdout_depth += 1
    try:
        yield
    finally:
        with _stdout_lock:
            _stdout_depth -= 1
            if _stdout_depth == 0 and _stdout_orig is not None:
                sys.stdout = _stdout_orig
                _stdout_orig = None


class DollarBarAggregator:
    """Tick-ek → $0.5M dollar bars (ring buffer)."""

    def __init__(self, dthr=DOLLAR_THR, max_bars=RING_BUFFER_SIZE):
        self.dthr = dthr
        self.max_bars = max_bars
        self.cum = 0.0
        self.vol = 0.0
        self.n = 0
        self.o = None; self.h = None; self.l = None
        self.t0 = None
        self.bars = []  # list of dicts (ring buffer)

    def add_tick(self, ts_ms, price):
        """Add a tick. Returns closed bar dict if a bar was closed, else None."""
        if hasattr(self, '_last_price') and self._last_price is not None and abs(price - self._last_price) / max(self._last_price, 0.0001) > 0.8:
            self.bars.clear()
            self.cum = 0.0; self.vol = 0.0; self.n = 0
            self.o = price; self.h = price; self.l = price
            self.t0 = ts_ms
        self._last_price = price

        if self.o is None:
            self.o = price; self.h = price; self.l = price
            self.t0 = ts_ms
        self.cum += price  # dollar volume proxy (price per tick)
        self.vol += 0.5
        self.n += 1
        if price > self.h: self.h = price
        if price < self.l: self.l = price
        if self.cum >= self.dthr:
            bar = {'ts': self.t0, 'open': self.o, 'high': self.h, 'low': self.l,
                   'close': price, 'dollar': self.cum, 'vol': self.vol, 'n': self.n}
            self.bars.append(bar)
            if len(self.bars) > self.max_bars:
                self.bars.pop(0)
            closed_bar = bar
            # Reset for next bar
            self.cum = 0.0; self.vol = 0.0; self.n = 0
            self.o = price; self.h = price; self.l = price
            self.t0 = ts_ms
            return closed_bar
        return None

    def get_bars_df(self):
        """Return bars as DataFrame with ATR, ret (for build_features)."""
        if len(self.bars) < 2:
            return None
        df = pd.DataFrame(self.bars)
        df['ts'] = pd.to_datetime(df['ts'], unit='ms', utc=True)
        df = df.set_index('ts')
        # Deduplikálás: history (init_from_history) + élő tick-ek átfedése
        # esetén duplikált timestamp lehet az index-ben → "cannot reindex on an
        # axis with duplicate labels" hiba a build_features/regime_filter-ben.
        # Ez XAUUSD-ra váltáskor is előfordulhat (history + élő timestamp átfedés).
        # Az utolsó érték marad (keep='last') — a legfrissebb bar a releváns.
        df = df[~df.index.duplicated(keep='last')]
        df['atr'] = df['high'] - df['low']
        df['atr_pct'] = df['atr'] / df['close']
        df['ret'] = df['close'].pct_change()
        return df

    def current_forming_bar(self, current_price):
        """Return the forming (unclosed) bar as a dict."""
        if self.o is None:
            return {'open': current_price, 'high': current_price, 'low': current_price}
        return {'open': self.o, 'high': self.h, 'low': self.l}

    def init_from_history(self, history_bars):
        """Rekonstruálja a dollár barokat az M1 history-ból (history_init.csv).

        Az M1 gyertyák close árával szimulálunk tick-eket. DOLLAR_THR=$0.5M és
        BTCUSD ár ~$83000 mellett ~6 M1 gyertya zár 1 dollár bart. 1500 M1
        gyertyából ~250 dollár bar adódik — bőven elég a MIN_BARS_FOR_PREDICT=110
        küszöbhöz, így a bridge újraindítás után azonnal prediktálhat (nem kell
        ~15 percet várni 110 élő dollar bar felépülésére).

        Megjegyzés: a rekonstruált barok szélesebbek az élő baroknál (M1 vs
        ~1min), így az első percekben a predikciók kissé out-of-distribution
        lehetnek. Ahogy az élő tick-ek érkeznek, a ring buffer (250) fokozatosan
        frissül élő barokkal, ~15 perc múlva teljesen friss a rolling ablak.
        """
        if not history_bars:
            return
        for bar in history_bars:
            # M1 time (CEST string) → EEST unix ms (szerver idő, mint az élő tick-ek)
            dt = datetime.strptime(bar['time'], '%Y-%m-%d %H:%M:%S').replace(tzinfo=timezone.utc) + timedelta(hours=MT5_TZ_OFFSET)
            ts_ms = int(dt.timestamp()) * 1000
            price = bar['close']
            self.add_tick(ts_ms, price)
        print(f"[Bridge] ✅ DollarBarAggregator inicializálva: {len(self.bars)} bar "
              f"(formálódó: {self.cum:.0f}/${self.dthr:.0f})", flush=True)


class M1BarAggregator:
    """Tick-ek → M1 (1 perces) gyertyák — MT5 chart pontos másolata + gördülő history a HMM-nek.

    Minden tick frissíti az aktuális perc gyertyáját (high/low/close).
    Amikor új perc kezdődik, új gyertya nyílik és a lezárt M1 gyertya bekerül a history bufferbe.
    """

    def __init__(self, max_history=500):
        self.max_history = max_history
        self.current_minute = None  # unix másodperc (perc kezdete)
        self.o = None; self.h = None; self.l = None; self.c = None
        self.v = 0
        self.history = []  # list of dicts: {'time', 'open', 'high', 'low', 'close', 'tick_volume'}

    def init_from_history(self, history_bars):
        """Inicializálás a history_init.csv gyertyáiból."""
        if not history_bars:
            return
        self.history = []
        for b in history_bars[-self.max_history:]:
            self.history.append({
                'time': b.get('time'),
                'open': float(b.get('open', 0)),
                'high': float(b.get('high', 0)),
                'low': float(b.get('low', 0)),
                'close': float(b.get('close', 0)),
                'tick_volume': float(b.get('vol', b.get('tick_volume', 10)))
            })
        if self.history:
            last_bar = self.history[-1]
            self.init_from_last_bar(last_bar['time'], last_bar)

    def add_tick(self, ts_ms, price):
        """Add a tick. Returns (m1_ts_str, OHLC dict)."""
        if self.c is not None and abs(price - self.c) / max(self.c, 0.0001) > 0.8:
            print(f"[M1BarAggregator] 🔄 Árugrás/szimbólum váltás detektálva ({self.c} -> {price})! Puffer tisztítása...", flush=True)
            self.history.clear()
            self.current_minute = None
            self.o = price; self.h = price; self.l = price; self.c = price
            self.v = 1

        sec = ts_ms // 1000
        minute_ts = sec - (sec % 60)  # perc kezdete (unix másodperc)
        dt = datetime.fromtimestamp(minute_ts, tz=timezone.utc) - timedelta(hours=MT5_TZ_OFFSET)
        ts_str = dt.strftime('%Y-%m-%d %H:%M:%S')

        if self.current_minute is None or minute_ts != self.current_minute:
            # Ha volt előző perc, elmentjük a lezárt M1 gyertyát a history bufferbe
            if self.current_minute is not None and self.c is not None:
                prev_dt = datetime.fromtimestamp(self.current_minute, tz=timezone.utc) - timedelta(hours=MT5_TZ_OFFSET)
                prev_ts_str = prev_dt.strftime('%Y-%m-%d %H:%M:%S')
                self.history.append({
                    'time': prev_ts_str,
                    'open': self.o,
                    'high': self.h,
                    'low': self.l,
                    'close': self.c,
                    'tick_volume': self.v
                })
                if len(self.history) > self.max_history:
                    self.history.pop(0)

            # Új perc → új gyertya indítása
            self.current_minute = minute_ts
            self.o = price; self.h = price; self.l = price; self.c = price
            self.v = 1
        else:
            # Ugyanaz a perc → frissítjük a formálódó gyertyát
            if price > self.h: self.h = price
            if price < self.l: self.l = price
            self.c = price
            self.v += 1

        return ts_str, {'open': self.o, 'high': self.h, 'low': self.l, 'close': self.c, 'volume': self.v}

    def get_bars_df(self):
        """Visszaadja a gördülő M1 gyertyákat tartalmazó DataFrame-et a HMM számára."""
        if not self.history and self.o is None:
            return None
        rows = list(self.history)
        if self.c is not None and self.current_minute is not None:
            curr_dt = datetime.fromtimestamp(self.current_minute, tz=timezone.utc) - timedelta(hours=MT5_TZ_OFFSET)
            rows.append({
                'time': curr_dt.strftime('%Y-%m-%d %H:%M:%S'),
                'open': self.o,
                'high': self.h,
                'low': self.l,
                'close': self.c,
                'tick_volume': self.v
            })
        df = pd.DataFrame(rows)
        df['time'] = pd.to_datetime(df['time'])
        df = df.set_index('time')
        df = df[~df.index.duplicated(keep='last')]
        return df

    def init_from_last_bar(self, m1_ts_str, candle):
        """Initialize the aggregator state from the last M1 bar (from history_init.csv).

        Úgy állítjuk be, hogy a következő tick ugyanabban a percben frissítse ezt a gyertyát,
        új percben pedig új gyertyát nyisson.
        """
        # m1_ts_str local CEST formátumú (a load_history_init konvertálta)
        # Visszaalakítás szerver EEST unix timestamp-re: +MT5_TZ_OFFSET óra
        dt = datetime.strptime(m1_ts_str, '%Y-%m-%d %H:%M:%S').replace(tzinfo=timezone.utc) + timedelta(hours=MT5_TZ_OFFSET)
        self.current_minute = int(dt.timestamp())
        self.o = candle['open']; self.h = candle['high']
        self.l = candle['low']; self.c = candle['close']
        self.v = int(candle.get('tick_volume', candle.get('volume', 1)))


class V6LivePredictor:
    """LGBM v6 2min live predictor."""

    def __init__(self):
        print(f"[Bridge] Loading v6 2min models...", flush=True)
        if os.path.exists(LONG_MODEL) and os.path.exists(SHORT_MODEL):
            self.model_long = lgb.Booster(model_file=LONG_MODEL)
            self.model_short = lgb.Booster(model_file=SHORT_MODEL)
            print(f"[Bridge] ✅ Models loaded: long={os.path.basename(LONG_MODEL)}, short={os.path.basename(SHORT_MODEL)}", flush=True)
        else:
            self.model_long = None
            self.model_short = None
            print(f"[Bridge] ℹ️ LGBM v6 modellek ({MODEL_PREFIX}) nem találhatók — bridge transzparens tick módban fut (MTF TRA-TCN az Advisorban)", flush=True)
        self.current_instrument = INSTRUMENT
        # HMM anomália detektor (opcionális — ha a modell létezik)
        self.hmm_detector = None
        if HMMAnomalyDetector is not None:
            try:
                self.hmm_detector = HMMAnomalyDetector(instrument=INSTRUMENT)
                print(f"[Bridge] ✅ HMM anomália detektor aktív ({INSTRUMENT})", flush=True)
            except FileNotFoundError:
                print(f"[Bridge] HMM modell nem található — anomália detekció kikapcsolva (futtasd: python3 hmm_train.py)", flush=True)
        # HMM ritkítás: bar-szám + volatilitás alapú trigger
        # (alapból minden bar-zárásnál futna ~7 tickenként — túl gyakori a felhasználónak)
        self._hmm_bar_count = 0
        self._last_hmm_close = None
        self._last_hmm_result = None      # Utolsó érvényes HMM állapot cache (sosem vész el)
        self._hmm_every_n_bars = 2        # 2 bar az HMM detekciók között
        self._hmm_vol_trigger = 0.0003    # 0.03% ármozgás → azonnali HMM (volatilitás trigger)
        self._hmm_seq = 0

    def switch_instrument(self, new_sym):
        """Dinamikus instrument váltás futás közben (pl. US500 -> EURUSD)."""
        if not new_sym or new_sym == self.current_instrument:
            return
        print(f"[Bridge] 🔄 V6LivePredictor váltás: {self.current_instrument} -> {new_sym}", flush=True)
        self.current_instrument = new_sym
        self._last_hmm_result = None
        self._hmm_seq = 0
        if HMMAnomalyDetector is not None:
            try:
                self.hmm_detector = HMMAnomalyDetector(instrument=new_sym)
                print(f"[Bridge] ✅ HMM detektor sikeresen újratöltve az új instrumentumhoz: {new_sym}", flush=True)
            except Exception as e:
                print(f"[Bridge] ⚠️ HMM detektor újratöltési hiba ({new_sym}): {e}", flush=True)

    def predict(self, bars_df, m1_df=None, symbol=None):
        """Predict on the last bar. Returns dict or None."""
        if symbol:
            self.switch_instrument(symbol)
        pL = 0.50
        pS = 0.50
        pN = 0.50
        sig = 0
        regime_val = 'neutral'
        trend_dir = 0.0
        trend_str = 0.0
        hurst = 0.5

        # 1. LGBM v6 2min és Dollar-bar Feature Engine (ha van elég dollar bar)
        if bars_df is not None and len(bars_df) >= MIN_BARS_FOR_PREDICT:
            try:
                with suppress_stdout():
                    feat_df, feat_cols = v6.build_features(bars_df)
                    regime = v6.regime_filter(bars_df, feat_df)
                if len(feat_df) > 0:
                    last_feat = feat_df.iloc[[-1]]
                    last_regime = regime.iloc[-1]
                    regime_val = str(last_regime['regime'])
                    trend_dir = float(last_regime['trend_dir'])
                    trend_str = float(last_regime['trend_str'])
                    hurst = float(last_regime['hurst'])

                    if self.model_long is not None and self.model_short is not None:
                        pL = float(self.model_long.predict(last_feat)[0])
                        pS = float(self.model_short.predict(last_feat)[0])
                        pN = min(pL, pS)
                        if pL > LONG_THR and pS > SHORT_THR:
                            sig = 1 if pL >= pS else -1
                        elif pL > LONG_THR:
                            sig = 1
                        elif pS > SHORT_THR:
                            sig = -1
                        if sig != 0:
                            is_trending = regime_val == 'trending'
                            is_contra = (sig == -1 and trend_dir > 0) or (sig == 1 and trend_dir < 0)
                            if is_contra and is_trending:
                                sig = 0
                            elif is_contra and trend_str > 1.5:
                                if sig == 1 and pL < LONG_THR + 0.08: sig = 0
                                elif sig == -1 and pS < SHORT_THR + 0.08: sig = 0
            except Exception:
                pass

        # 2. HMM Anomália és Állapot Detekció (függetlenítve a dollar bar modellektől!)
        hmm_result = None
        if self.hmm_detector is not None:
            try:
                # Szigorúan a legutolsó 180 gyertyát adjuk át a villámgyors (2ms) detekcióhoz
                if m1_df is not None and len(m1_df) >= 30:
                    source_df = m1_df.iloc[-180:]
                elif bars_df is not None and len(bars_df) >= 30:
                    source_df = bars_df.iloc[-180:]
                else:
                    source_df = None

                if source_df is not None:
                    res_hmm = self.hmm_detector.detect(source_df)
                    if res_hmm:
                        self._hmm_seq += 1
                        res_hmm['hmm_seq'] = self._hmm_seq
                        self._last_hmm_result = res_hmm
                        hmm_result = res_hmm
            except Exception as hmm_e:
                print(f"[Bridge] HMM detect hiba: {hmm_e}", flush=True)

        if hmm_result is None:
            hmm_result = self._last_hmm_result

        result = {'p_long': pL, 'p_short': pS, 'p_noise': pN, 'signal': sig,
                  'long_thr': LONG_THR, 'short_thr': SHORT_THR, 'regime': regime_val,
                  'hurst': hurst, 'trend_str': trend_str, 'trend_dir': trend_dir}
        if hmm_result:
            result['hmm_seq'] = hmm_result.get('hmm_seq', self._hmm_seq)
            result['hmm_state'] = hmm_result['hmm_state']
            result['hmm_state_name'] = hmm_result['hmm_state_name']
            result['hmm_ll'] = hmm_result['log_likelihood']
            result['hmm_score'] = hmm_result['anomaly_score']
            result['hmm_level'] = hmm_result['anomaly_level']
            result['hmm_type'] = hmm_result['anomaly_type']
            result['hmm_confidence'] = hmm_result['state_confidence']
            # ÚJ HMM mezők (gazdagabb kihasználás — 9 új metrika)
            result['hmm_entropy'] = hmm_result.get('posterior_entropy', 0.0)
            result['hmm_entropy_norm'] = hmm_result.get('entropy_norm', 0.0)
            result['hmm_kl'] = hmm_result.get('kl_stationary', 0.0)
            result['hmm_surprise'] = hmm_result.get('bayesian_surprise', 0.0)
            result['hmm_ret_1'] = hmm_result.get('expected_return_1', 0.0)
            result['hmm_ret_5'] = hmm_result.get('expected_return_5', 0.0)
            result['hmm_duration'] = hmm_result.get('expected_duration', 0.0)
            result['hmm_rare_trans'] = bool(hmm_result.get('rare_transition', False))
            result['hmm_vol'] = hmm_result.get('state_volatility', 0.0)
            result['hmm_trend_str'] = hmm_result.get('trend_strength', 0.0)
            result['hmm_trend_dir'] = hmm_result.get('trend_direction', 0)
            result['hmm_alt_state'] = hmm_result.get('alt_state', -1)
            result['hmm_alt_name'] = hmm_result.get('alt_state_name', '---')
            result['hmm_alt_prob'] = hmm_result.get('alt_state_prob', 0.0)
            # FOLYAMAT DINAMIKA (dq/dt) — új 6 mező
            result['hmm_dq_speed'] = hmm_result.get('dq_speed', 0.0)
            result['hmm_dq_dir'] = hmm_result.get('dq_direction', [])
            result['hmm_is_building'] = bool(hmm_result.get('is_building', False))
            result['hmm_is_dissolving'] = bool(hmm_result.get('is_dissolving', False))
            result['hmm_is_interrupted'] = bool(hmm_result.get('is_interrupted', False))
            result['hmm_posterior'] = hmm_result.get('posterior_gamma', [])
            # ÚJ: Sankey-hez (Tab 4) — átmenet mátrix + stacionárius eloszlás
            result['hmm_transmat'] = hmm_result.get('transmat', [])
            result['hmm_stationary'] = hmm_result.get('stationary_dist', [])
            # ÚJ: anomália kaszkád komponensek (Tab 3 vizualizációhoz)
            result['hmm_score_ll'] = float(hmm_result.get('score_ll', 0.0))
            result['hmm_score_trans'] = float(hmm_result.get('score_trans', 0.0))
            result['hmm_score_osc'] = float(hmm_result.get('score_osc', 0.0))
            # ÚJ: model paraméterek (küszöbértékek + súlyok — Tab 5 paraméter vizualizációhoz)
            result['hmm_transition_prob'] = float(hmm_result.get('transition_prob', 0.0))
            result['hmm_anomaly_warning'] = float(hmm_result.get('anomaly_warning', 0.3))
            result['hmm_anomaly_critical'] = float(hmm_result.get('anomaly_critical', 0.6))
            result['hmm_w_ll'] = float(hmm_result.get('w_ll', 0.4))
            result['hmm_w_trans'] = float(hmm_result.get('w_trans', 0.35))
            result['hmm_w_osc'] = float(hmm_result.get('w_osc', 0.25))
            result['hmm_p_change'] = float(hmm_result.get('p_change', 0.0))
            # ÚJ: KL/S/H küszöbök (instrument-adaptív baseline — Tab 3 küszöbvonalakhoz)
            result['hmm_kl_warning'] = float(hmm_result.get('kl_warning', 1.0))
            result['hmm_kl_critical'] = float(hmm_result.get('kl_critical', 2.0))
            result['hmm_s_warning'] = float(hmm_result.get('s_warning', 0.5))
            result['hmm_s_critical'] = float(hmm_result.get('s_critical', 1.0))
            result['hmm_h_warning'] = float(hmm_result.get('h_warning', 0.7))
        # Model meta (state mapping — dinamikus, nem hardkódolt a panelben)
        if self.hmm_detector is not None:
            result['hmm_state_order'] = list(self.hmm_detector.state_order)
            result['hmm_state_names'] = list(self.hmm_detector.state_names)
        return result


class TCPServerThread(threading.Thread):
    """TCP szerver a Merkava EA-nak (MQL5 Socket protokoll)."""

    # Stale connection timeout (s): megnövelve 60s-re, hogy lassabb
    # bróker megbízás-végrehajtás esetén se szakadjon le a kapcsolat.
    STALE_TIMEOUT = 60.0
    # select() poll ciklus (s) — ez a stale check időrés is egyben.
    SELECT_TIMEOUT = 1.0


    def __init__(self, host=TCP_HOST, port=TCP_PORT, on_tick_callback=None, on_connect_callback=None):
        super().__init__(daemon=True)
        self.host = host
        self.port = port
        self.on_tick_callback = on_tick_callback
        self.on_connect_callback = on_connect_callback
        self.server_socket = None
        self.client_socket = None
        self.running = False
        self.buffer = ''
        self.tick_count = 0
        self.history_mode = False

    def run(self):
        self.running = True
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((self.host, self.port))
        self.server_socket.listen(1)
        self.server_socket.setblocking(False)  # non-blocking → select-hez
        print(f"[Bridge] TCP szerver figyel: {self.host}:{self.port} (select-based, stale={int(self.STALE_TIMEOUT)}s)", flush=True)
        print(f"[Bridge] Várakozás Merkava EA kapcsolódására...", flush=True)
        while self.running:
            if self.server_socket is None:
                self._recreate_server_socket()
                if self.server_socket is None:
                    time.sleep(1.0)
                    continue
            # select: server (új kapcsolat) + client (adat) egyidejűleg
            readable = [self.server_socket]
            if self.client_socket is not None:
                readable.append(self.client_socket)
            try:
                rlist, _, xlist = select.select(readable, [], readable, self.SELECT_TIMEOUT)
            except (OSError, ValueError):
                self._close_client("select error")
                time.sleep(0.5)
                continue
            if xlist:
                if self.server_socket in xlist:
                    print(f"[Bridge] ⚠️ server_socket exception — recreating", flush=True)
                    self._recreate_server_socket()
                if self.client_socket is not None and self.client_socket in xlist:
                    self._close_client("socket exception (OOB/RST)")
                continue
            # Új kapcsolat?
            if self.server_socket in rlist:
                try:
                    new_sock, addr = self.server_socket.accept()
                except (BlockingIOError, OSError) as e:
                    print(f"[Bridge] ⚠️ accept hiba: {e}", flush=True)
                    new_sock = None
                if new_sock is not None:
                    if self.client_socket is not None:
                        idle = time.time() - getattr(self, '_last_data_time', time.time())
                        print(f"[Bridge] ℹ️ Új EA kapcsolat — régi force-close (idle={idle:.0f}s)", flush=True)
                        self._close_client("superseded by new connection")
                    new_sock.setblocking(False)
                    self.client_socket = new_sock
                    self.buffer = ''
                    # TCP keepalive: Wine TCP drop FIN nélkül → "data freeze".
                    # 10s idle → probe, 5s interval, 3 probes ≈ 25s.
                    new_sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                    if hasattr(socket, 'TCP_KEEPIDLE'):
                        new_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 10)
                        new_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 5)
                        new_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3)
                    self._last_data_time = time.time()
                    print(f"[Bridge] ✅ EA csatlakozott: {addr} (keepalive=ON)", flush=True)
                    if self.on_connect_callback:
                        try:
                            self.on_connect_callback()
                        except Exception as e:
                            print(f"[Bridge] ⚠️ on_connect_callback hiba: {e}", flush=True)
            # Adat a client_socket-ről? (Teljes socket buffer kiürítés / drain backlog nélkül)
            if self.client_socket is not None and self.client_socket in rlist:
                chunks = []
                disconnected = False
                while True:
                    try:
                        chunk = self.client_socket.recv(65536)
                        if chunk == b'':
                            if not chunks:
                                disconnected = True
                            break
                        chunks.append(chunk)
                    except (BlockingIOError, OSError):
                        break
                if disconnected:
                    print(f"[Bridge] ❌ EA lekapcsolódott (FIN)", flush=True)
                    self._close_client("clean disconnect (FIN)")
                elif chunks:
                    self._last_data_time = time.time()
                    self.buffer += b''.join(chunks).decode('utf-8', errors='replace')
                    if '\n' in self.buffer:
                        lines = self.buffer.split('\n')
                        self.buffer = lines[-1]
                        valid_lines = [l.strip() for l in lines[:-1] if l.strip()]
                        n_lines = len(valid_lines)
                        for idx, line in enumerate(valid_lines):
                            is_last = (idx == n_lines - 1)
                            try:
                                self.process_line(line, publish=is_last)
                            except Exception as e:
                                print(f"[Bridge] ⚠️ process_line hiba: {e}", flush=True)
            # Stale check: STALE_TIMEOUT-ig nincs adat → reconnect
            if self.client_socket is not None and hasattr(self, '_last_data_time'):
                idle = time.time() - self._last_data_time
                if idle > self.STALE_TIMEOUT:
                    print(f"[Bridge] ⚠️ Stale connection ({idle:.0f}s no data) — reconnecting", flush=True)
                    self._close_client(f"stale ({idle:.0f}s)")
        # Cleanup
        self._close_client("shutdown")
        if self.server_socket:
            try: self.server_socket.close()
            except OSError: pass

    def _close_client(self, reason=""):
        """Biztonságos client_socket lezárás — fd leak megelőzés."""
        if self.client_socket is not None:
            try:
                self.client_socket.close()
            except OSError:
                pass
            self.client_socket = None
            self.buffer = ''
            print(f"[Bridge] 🔌 client_socket closed ({reason})", flush=True)

    def _recreate_server_socket(self):
        """server_socket újraépítése, ha exception törölte."""
        if self.server_socket is not None:
            try: self.server_socket.close()
            except OSError: pass
            self.server_socket = None
            time.sleep(1.0)
        try:
            self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.server_socket.bind((self.host, self.port))
            self.server_socket.listen(1)
            self.server_socket.setblocking(False)
            print(f"[Bridge] ✅ server_socket újraépítve", flush=True)
        except OSError as e:
            print(f"[Bridge] ❌ server_socket recreate failed: {e} — retry next cycle", flush=True)
            self.server_socket = None

    def process_line(self, line, publish=True):
        if not line:
            return
        if line.startswith('HISTORY_START'):
            self.history_mode = True
            n = int(line.split('|')[1]) if '|' in line else 0
            print(f"[Bridge] History start ({n} ticks)", flush=True)
            return
        if line.startswith('HISTORY_END'):
            self.history_mode = False
            print(f"[Bridge] History end", flush=True)
            return
        if line.startswith('TICK|'):
            # Full EA payload: TICK|time_msc|bid|ask|pos_type|pos_price|pos_profit|av1|av2|bv1|bv2|ap1|ap2|bp1|bp2|res_mic|sup_mic|res_sec|sup_sec|res_ter|sup_ter
            parts = line.split('|')
            if len(parts) < 4: return
            try:
                time_msc = int(parts[1])
                bid = float(parts[2]); ask = float(parts[3])
                price = (bid + ask) / 2
                # Pozicio (comma-separated multi-pos)
                pos_types = [int(x) for x in parts[4].split(',')] if len(parts) > 4 and parts[4] != '0' else [0]
                pos_prices = [float(x) for x in parts[5].split(',')] if len(parts) > 5 and parts[5] != '0.0' else [0.0]
                pos_profit = float(parts[6]) if len(parts) > 6 else 0.0
                # DOM
                av1 = int(parts[7]) if len(parts) > 7 else 0
                av2 = int(parts[8]) if len(parts) > 8 else 0
                bv1 = int(parts[9]) if len(parts) > 9 else 0
                bv2 = int(parts[10]) if len(parts) > 10 else 0
                ap1 = float(parts[11]) if len(parts) > 11 else 0.0
                ap2 = float(parts[12]) if len(parts) > 12 else 0.0
                bp1 = float(parts[13]) if len(parts) > 13 else 0.0
                bp2 = float(parts[14]) if len(parts) > 14 else 0.0
                # Pivot/ZigZag (v3.0 EA küldi: NavSystem pivot szintek)
                res_mic = float(parts[15]) if len(parts) > 15 else 0.0
                sup_mic = float(parts[16]) if len(parts) > 16 else 0.0
                res_sec = float(parts[17]) if len(parts) > 17 else 0.0
                sup_sec = float(parts[18]) if len(parts) > 18 else 0.0
                res_ter = float(parts[19]) if len(parts) > 19 else 0.0
                sup_ter = float(parts[20]) if len(parts) > 20 else 0.0
                # Account info (v3.0 EA küldi a payload végén)
                balance = float(parts[21]) if len(parts) > 21 else 0.0
                equity = float(parts[22]) if len(parts) > 22 else 0.0
                # Backward compatible parser:
                #   régi EA <32 mező (nincs margin)  → _pi=23
                #   új EA >=32 mező (van margin)     → _pi=26
                #   legújabb EA >=34 mező (+total_pl,session_pl) → _pi=26, total_pl/session_pl a végén
                _n = len(parts)
                _has_margin = _n >= 32
                if _has_margin:
                    margin = float(parts[23])
                    free_margin = float(parts[24])
                    margin_level = float(parts[25])
                    _pi = 26  # pending index offset
                else:
                    margin = 0.0
                    free_margin = 0.0
                    margin_level = 0.0
                    _pi = 23  # régi EA: pending_types közvetlenül equity után
                # Pending orders (v3.1 EA küldi külön mezőként a payload végén)
                pending_types = [int(x) for x in parts[_pi].split(',')] if _n > _pi and parts[_pi] != '0' else [0]
                pending_prices = [float(x) for x in parts[_pi+1].split(',')] if _n > _pi+1 and parts[_pi+1] != '0.0' else [0.0]
                pending_sl = [float(x) for x in parts[_pi+2].split(',')] if _n > _pi+2 and parts[_pi+2] != '0.0' else [0.0]
                pending_tp = [float(x) for x in parts[_pi+3].split(',')] if _n > _pi+3 and parts[_pi+3] != '0.0' else [0.0]
                # Tickets (v3.2 EA küldi a payload végén — pos_tickets|pending_tickets)
                pos_tickets = [int(x) for x in parts[_pi+4].split(',')] if _n > _pi+4 and parts[_pi+4] != '0' else []
                pending_tickets = [int(x) for x in parts[_pi+5].split(',')] if _n > _pi+5 and parts[_pi+5] != '0' else []
                # Total P/L + Session P/L (v3.3 EA küldi a payload végén)
                # total_pl = CalculateTotalHistoryProfit() = Összes deal profit (DEAL_PROFIT+SWAP+COMMISSION)
                # session_pl = g_session_realized_pl = CSAK ebben a session-ben zárt deal-ek
                _tp_idx = _pi + 6  # total_pl index
                total_pl = float(parts[_tp_idx]) if _n > _tp_idx else 0.0
                session_pl = float(parts[_tp_idx+1]) if _n > _tp_idx+1 else 0.0
                # Real MT5 indicator values from EA
                ind_macd = float(parts[_tp_idx+2]) if _n > _tp_idx+2 else 0.0
                ind_pulse = float(parts[_tp_idx+3]) if _n > _tp_idx+3 else 0.0
                ind_mfi = float(parts[_tp_idx+4]) if _n > _tp_idx+4 else 50.0
                ind_delta = float(parts[_tp_idx+5]) if _n > _tp_idx+5 else 50.0
                self.tick_count += 1
                if self.on_tick_callback:
                    self.on_tick_callback(time_msc, price, bid, ask,
                        pos_types, pos_prices, pos_profit,
                        res_mic, sup_mic, res_sec, sup_sec, res_ter, sup_ter,
                        balance, equity, margin, free_margin, margin_level,
                        pending_types, pending_prices, pending_sl, pending_tp,
                        pos_tickets, pending_tickets,
                        total_pl, session_pl,
                        ind_macd=ind_macd, ind_pulse=ind_pulse, ind_mfi=ind_mfi, ind_delta=ind_delta,
                        publish=publish)
            except Exception as e:
                print(f"[Bridge Parse Error] {e}", flush=True)
            return
        if '|' in line and not line.startswith('TICK'):
            # History tick: time_msc|bid|ask
            parts = line.split('|')
            if len(parts) >= 3:
                try:
                    time_msc = int(parts[0])
                    bid = float(parts[1]); ask = float(parts[2])
                    price = (bid + ask) / 2
                    if self.on_tick_callback:
                        self.on_tick_callback(time_msc, price, bid, ask,
                            [0], [0.0], 0.0, 0,0,0,0,0,0,
                            publish=False)
                except (ValueError, IndexError):
                    pass
            return
    def send_to_ea(self, msg_str):
        """Adat küldése vissza az EA-nak a TCP socket-en (reverse channel).
        Thread-safe: tisztán non-blocking select(), nem módosítja a socket blocking módját,
        így nem okoz Linux alatt szálzárlatot a futó select() hurokkal.
        """
        if self.client_socket is None or not self.running:
            return False
        data = (msg_str if msg_str.endswith('\n') else msg_str + '\n').encode('utf-8')
        try:
            _, wlist, _ = select.select([], [self.client_socket], [], 0.5)
            if wlist:
                self.client_socket.sendall(data)
                return True
            else:
                print(f"[Bridge] ⚠️ send_to_ea timeout: socket nem írható", flush=True)
                return False
        except (OSError, BrokenPipeError) as e:
            print(f"[Bridge] ⚠️ send_to_ea failed: {e}", flush=True)
            self._close_client(f"send_to_ea error: {e}")
            return False

    def stop(self):
        self.running = False
        if self.client_socket:
            try: self.client_socket.close()
            except: pass
        if self.server_socket:
            try: self.server_socket.close()
            except: pass


class ModifyOrderServer(threading.Thread):
    """ZMQ PULL szerver — fogadja a chart drag parancsait és továbbítja az EA-nak.

    Protokoll (chart → bridge, ZMQ PUSH→PULL port 5558):
      PUSH: 'MODIFY|old_price|new_price'         — pending order áthúzása
      PUSH: 'MODIFY_SL|price|new_sl'             — pending order SL módosítás
      PUSH: 'MODIFY_TP|price|new_tp'             — pending order TP módosítás
      PUSH: 'CANCEL|price'                       — pending order törlése
      PUSH: 'PING'                                — keepalive

    A bridge továbbítja az EA-nak a meglévő TCP socket-en (send_to_ea),
    az EA CheckForPythonPredictions()-ben fogadja és végrehajtja.
    Aszinkron: a chart nem vár választ (PUSH non-blocking).
    """

    def __init__(self, tcp_server, port=ZMQ_MODIFY_PORT, heartbeat_path=None):
        super().__init__(daemon=True)
        self.tcp_server = tcp_server
        self.port = port
        self.heartbeat_path = heartbeat_path or CMD_HEARTBEAT_PATH
        self.running = False
        self.ctx = None
        self.pull_socket = None
        self._cmds_forwarded = 0
        self._last_cmd_ts = 0.0
        self._last_cmd_ok = None

    def _write_heartbeat(self, last_cmd_ok=None, source="bind"):
        """Atomikusan frissíti a 5558-as parancsszerver életjelét."""
        if last_cmd_ok is not None:
            self._last_cmd_ok = bool(last_cmd_ok)
        payload = {
            "ts": time.time(),
            "pid": os.getpid(),
            "port": self.port,
            "ea_connected": bool(
                self.tcp_server is not None
                and getattr(self.tcp_server, "client_socket", None) is not None
            ),
            "cmds_forwarded": self._cmds_forwarded,
            "last_cmd_ts": self._last_cmd_ts,
            "last_cmd_ok": self._last_cmd_ok,
            "source": source,
        }
        tmp_path = f"{self.heartbeat_path}.tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            os.replace(tmp_path, self.heartbeat_path)
        except Exception as e:
            print(f"[Bridge] ⚠️ cmd heartbeat írási hiba: {e}", flush=True)

    def _handle_command(self, req: str):
        """Egy beérkező parancs kezelése.
        A WATCHDOG_PING szigorúan belső életjel-próba — SOHA nem megy az MT5 EA felé!
        """
        if req.strip().startswith("WATCHDOG_PING"):
            self._write_heartbeat(source="watchdog_ping")
            return False

        if not self.tcp_server or not self.tcp_server.running:
            self._write_heartbeat(last_cmd_ok=False, source="cmd")
            return False

        sent = self.tcp_server.send_to_ea(req)
        self._cmds_forwarded += 1
        self._last_cmd_ts = time.time()
        self._write_heartbeat(last_cmd_ok=bool(sent), source="cmd")
        if sent:
            print(f"[Bridge] 📤 → EA: {req} [ts={time.time():.3f}]", flush=True)
        else:
            print(f"[Bridge] ⚠️ send_to_ea returned False for cmd: {req} (client_socket={self.tcp_server.client_socket is not None})", flush=True)
        return bool(sent)

    def run(self):
        self.running = True
        while self.running:
            try:
                self.ctx = zmq.Context()
                self.pull_socket = self.ctx.socket(zmq.PULL)
                self.pull_socket.setsockopt(zmq.LINGER, 0)
                self.pull_socket.bind(f'tcp://127.0.0.1:{self.port}')
                self.pull_socket.RCVTIMEO = 1000  # 1s timeout → periodic running check
                print(f"[Bridge] ✅ ModifyOrderServer (PULL) figyel: tcp://127.0.0.1:{self.port}", flush=True)
                self._write_heartbeat(source="bind")

                while self.running:
                    try:
                        req = self.pull_socket.recv_string()
                    except zmq.Again:
                        continue  # timeout — check self.running
                    except zmq.ZMQError as e:
                        print(f"[Bridge] ⚠️ ModifyOrderServer recv error: {e} — újracsatlakozás 1s múlva", flush=True)
                        break

                    self._handle_command(req)
            except zmq.ZMQError as e:
                print(f"[Bridge] ⚠️ ModifyOrderServer bind/socket error: {e} — újrapróbálás 1s múlva", flush=True)
            except Exception as e:
                print(f"[Bridge] ⚠️ ModifyOrderServer váratlan hiba: {e} — újrapróbálás 1s múlva", flush=True)
            finally:
                if self.pull_socket:
                    try:
                        self.pull_socket.close(linger=0)
                    except Exception:
                        pass
                    self.pull_socket = None
                if self.ctx:
                    try:
                        self.ctx.term()
                    except Exception:
                        pass
                    self.ctx = None

            if self.running:
                time.sleep(1.0)

    def stop(self):
        self.running = False


def load_history_init():
    """Load the 100 M1 bars from the EA's history_init.csv file.

    Az EA OnInit()-jében CopyRates(PERIOD_M1, 0, 100) → FileWrite.
    Formátum: time(unix sec),open,high,low,close
    Visszatér: list of dicts [{'time': 'YYYY-MM-DD HH:MM', 'open', 'high', 'low', 'close'}, ...]
    vagy None ha a fájl nem létezik/hibás.
    """
    if not os.path.exists(HISTORY_INIT_PATH):
        print(f"[Bridge] ⚠️ history_init.csv nem található: {HISTORY_INIT_PATH}", flush=True)
        return None
    try:
        df = pd.read_csv(HISTORY_INIT_PATH)
        bars = []
        for _, row in df.iterrows():
            dt = datetime.fromtimestamp(int(row['time']), tz=timezone.utc) - timedelta(hours=MT5_TZ_OFFSET)
            ts_str = dt.strftime('%Y-%m-%d %H:%M:%S')
            bar_dict = {
                'time': ts_str,
                'open': float(row['open']),
                'high': float(row['high']),
                'low': float(row['low']),
                'close': float(row['close']),
            }
            if 'tick_volume' in row:
                bar_dict['tick_volume'] = float(row['tick_volume'])
            if 'macd_hist' in row:
                bar_dict['macd_hist'] = float(row['macd_hist'])
                bar_dict['df_curve'] = float(row['df_curve'])
                bar_dict['flow_mfi'] = float(row['flow_mfi'])
                bar_dict['flow_delta'] = float(row['flow_delta'])
            bars.append(bar_dict)
        print(f"[Bridge] ✅ history_init.csv betöltve: {len(bars)} M1 gyertya "
              f"({bars[0]['time']} → {bars[-1]['time']})", flush=True)
        return bars
    except Exception as e:
        print(f"[Bridge] ⚠️ history_init.csv betöltési hiba: {e}", flush=True)
        return None


def detect_symbol_from_price(price, default_sym=INSTRUMENT):
    """Automatikus instrumentum-felismerés az élő piaci árszint alapján."""
    if price is None or price <= 0:
        return default_sym
    broker = os.environ.get("BROKER", "").upper()
    if price < 20.0:
        return "EURUSD"
    elif 1500.0 <= price <= 4200.0:
        return "XAUUSD"
    elif 4500.0 <= price <= 12000.0:
        return "US500"
    elif price > 15000.0:
        if broker == "ADMIRALS":
            return default_sym if default_sym != "BTCUSD" else "XAUUSD"
        return "BTCUSD"
    return default_sym


def build_msg(m1_ts_str, m1_candle, price, prediction, bid=None, ask=None, pos_types=None, pos_prices=None, pos_profit=0.0, res_mic=0.0, sup_mic=0.0, res_sec=0.0, sup_sec=0.0, res_ter=0.0, sup_ter=0.0, balance=0.0, equity=0.0, margin=0.0, free_margin=0.0, margin_level=0.0, pending_types=None, pending_prices=None, pending_sl=None, pending_tp=None, pos_tickets=None, pending_tickets=None, total_pl=0.0, session_pl=0.0, ts_ms=None, ind_macd=0.0, ind_pulse=0.0, ind_mfi=50.0, ind_delta=50.0):
    """Build the ZMQ JSON message for the HUD (normal + flip).

    m1_ts_str: M1 perc time ('YYYY-MM-DD HH:MM:SS') — a HUD chart time-ja
    m1_candle: {'open', 'high', 'low', 'close'} az aktuális M1 gyertya
    bid/ask: a tick bid/ask árak (a HUD bid_line-hoz)
    """
    p = bid if bid is not None and bid > 0 else price
    detected_sym = detect_symbol_from_price(p, default_sym=INSTRUMENT)
    broker = os.environ.get("BROKER", "IC_MARKETS")
    broker_sym = os.environ.get("BROKER_SYMBOL", detected_sym)
    msg = {'timestamp': m1_ts_str, 'ts': m1_ts_str, 'price': price,
           'symbol': detected_sym,
           'broker': broker,
           'broker_symbol': broker_sym,
           'time_msc': ts_ms,
           'bridge_time_msc': int(time.time() * 1000),
           'open': m1_candle['open'],
           'high': m1_candle['high'],
           'low': m1_candle['low'],
           'close': m1_candle['close'],
           'volume': float(m1_candle.get('volume', 1.0)),
           'bid': bid if bid is not None else price,
           'ask': ask if ask is not None else price,
           'pos_types': pos_types or [0], 'pos_prices': pos_prices or [0.0],
           'pos_profit': pos_profit,
           'balance': balance, 'equity': equity,
           'margin': margin, 'free_margin': free_margin, 'margin_level': margin_level,
           'res_micro': res_mic, 'sup_micro': sup_mic,
           'res_sec': res_sec, 'sup_sec': sup_sec,
           'res_ter': res_ter, 'sup_ter': sup_ter,
           'pending_types': pending_types or [0], 'pending_prices': pending_prices or [0.0],
           'pending_sl': pending_sl or [0.0], 'pending_tp': pending_tp or [0.0],
           'pos_tickets': pos_tickets or [], 'pending_tickets': pending_tickets or [],
           'total_pl': total_pl, 'session_pl': session_pl,
           'ind_macd': ind_macd, 'ind_pulse': ind_pulse,
           'ind_mfi': ind_mfi, 'ind_delta': ind_delta}
    if prediction:
        msg['p_long'] = prediction['p_long']
        msg['p_short'] = prediction['p_short']
        msg['p_noise'] = prediction['p_noise']
        msg['signal'] = prediction['signal']
        msg['long_thr'] = prediction['long_thr']
        msg['short_thr'] = prediction['short_thr']
        msg['regime'] = prediction['regime']
        msg['hurst'] = prediction['hurst']
        msg['trend_str'] = prediction['trend_str']
        msg['trend_dir'] = prediction['trend_dir']
        # FLIP: p_long<->p_short, signal csere, threshold csere
        msg['p_long_flip'] = prediction['p_short']
        msg['p_short_flip'] = prediction['p_long']
        msg['p_noise_flip'] = prediction['p_noise']
        msg['signal_flip'] = -prediction['signal']
        msg['long_thr_flip'] = prediction['short_thr']
        msg['short_thr_flip'] = prediction['long_thr']
        # HMM anomália mezők (opcionális — prediction.get, ha nincs HMM)
        msg['hmm_seq'] = prediction.get('hmm_seq', 0)
        msg['hmm_state'] = prediction.get('hmm_state', -1)
        msg['hmm_state_name'] = prediction.get('hmm_state_name', '---')
        msg['hmm_ll'] = prediction.get('hmm_ll', 0.0)
        msg['hmm_score'] = prediction.get('hmm_score', 0.0)
        msg['hmm_level'] = prediction.get('hmm_level', 'normal')
        msg['hmm_type'] = prediction.get('hmm_type', 'none')
        msg['hmm_confidence'] = prediction.get('hmm_confidence', 0.0)
        # ÚJ HMM mezők — gazdagabb metrikák (9 új)
        msg['hmm_entropy'] = prediction.get('hmm_entropy', 0.0)
        msg['hmm_entropy_norm'] = prediction.get('hmm_entropy_norm', 0.0)
        msg['hmm_kl'] = prediction.get('hmm_kl', 0.0)
        msg['hmm_surprise'] = prediction.get('hmm_surprise', 0.0)
        msg['hmm_ret_1'] = prediction.get('hmm_ret_1', 0.0)
        msg['hmm_ret_5'] = prediction.get('hmm_ret_5', 0.0)
        msg['hmm_duration'] = prediction.get('hmm_duration', 0.0)
        msg['hmm_rare_trans'] = bool(prediction.get('hmm_rare_trans', False))
        msg['hmm_vol'] = prediction.get('hmm_vol', 0.0)
        msg['hmm_trend_str'] = prediction.get('hmm_trend_str', 0.0)
        msg['hmm_trend_dir'] = prediction.get('hmm_trend_dir', 0)
        msg['hmm_alt_state'] = prediction.get('hmm_alt_state', -1)
        msg['hmm_alt_name'] = prediction.get('hmm_alt_name', '---')
        msg['hmm_alt_prob'] = prediction.get('hmm_alt_prob', 0.0)
        # FOLYAMAT DINAMIKA (dq/dt) — új 6 mező
        msg['hmm_dq_speed'] = prediction.get('hmm_dq_speed', 0.0)
        msg['hmm_dq_dir'] = prediction.get('hmm_dq_dir', [])
        msg['hmm_is_building'] = bool(prediction.get('hmm_is_building', False))
        msg['hmm_is_dissolving'] = bool(prediction.get('hmm_is_dissolving', False))
        msg['hmm_is_interrupted'] = bool(prediction.get('hmm_is_interrupted', False))
        msg['hmm_posterior'] = prediction.get('hmm_posterior', [])
        # ÚJ: Sankey-hez (Tab 4) — átmenet mátrix + stacionárius eloszlás
        msg['hmm_transmat'] = prediction.get('hmm_transmat', [])
        msg['hmm_stationary'] = prediction.get('hmm_stationary', [])
        # ÚJ: anomália kaszkád komponensek (Tab 3 vizualizációhoz)
        msg['hmm_score_ll'] = prediction.get('hmm_score_ll', 0.0)
        msg['hmm_score_trans'] = prediction.get('hmm_score_trans', 0.0)
        msg['hmm_score_osc'] = prediction.get('hmm_score_osc', 0.0)
        # ÚJ: model paraméterek (küszöbértékek + súlyok — Tab 5 paraméter vizualizációhoz)
        msg['hmm_transition_prob'] = prediction.get('hmm_transition_prob', 0.0)
        msg['hmm_anomaly_warning'] = prediction.get('hmm_anomaly_warning', 0.3)
        msg['hmm_anomaly_critical'] = prediction.get('hmm_anomaly_critical', 0.6)
        msg['hmm_w_ll'] = prediction.get('hmm_w_ll', 0.4)
        msg['hmm_w_trans'] = prediction.get('hmm_w_trans', 0.35)
        msg['hmm_w_osc'] = prediction.get('hmm_w_osc', 0.25)
        msg['hmm_p_change'] = prediction.get('hmm_p_change', 0.0)
        # ÚJ: KL/S/H küszöbök (instrument-adaptív — Tab 3 küszöbvonalakhoz)
        msg['hmm_kl_warning'] = prediction.get('hmm_kl_warning', 1.0)
        msg['hmm_kl_critical'] = prediction.get('hmm_kl_critical', 2.0)
        msg['hmm_s_warning'] = prediction.get('hmm_s_warning', 0.5)
        msg['hmm_s_critical'] = prediction.get('hmm_s_critical', 1.0)
        msg['hmm_h_warning'] = prediction.get('hmm_h_warning', 0.7)
        # Model meta (state mapping — dinamikus a panelben, nem hardkódott STATE_ORDER)
        msg['hmm_state_order'] = prediction.get('hmm_state_order', [])
        msg['hmm_state_names'] = prediction.get('hmm_state_names', [])
    else:
        msg.update({'p_long': 0.0, 'p_short': 0.0, 'p_noise': 0.0, 'signal': 0,
                   'long_thr': LONG_THR, 'short_thr': SHORT_THR,
                   'regime': 'neutral', 'hurst': 0.5, 'trend_str': 0.0, 'trend_dir': 0,
                   'p_long_flip': 0.0, 'p_short_flip': 0.0, 'p_noise_flip': 0.0,
                   'signal_flip': 0, 'long_thr_flip': SHORT_THR, 'short_thr_flip': LONG_THR,
                   'hmm_seq': 0,
                   'hmm_state': -1, 'hmm_state_name': '---', 'hmm_ll': 0.0,
                   'hmm_score': 0.0, 'hmm_level': 'normal', 'hmm_type': 'none',
                   'hmm_confidence': 0.0,
                   # ÚJ HMM mezők default (no-prediction / insufficient_data)
                   'hmm_entropy': 0.0, 'hmm_entropy_norm': 0.0, 'hmm_kl': 0.0,
                   'hmm_surprise': 0.0, 'hmm_ret_1': 0.0, 'hmm_ret_5': 0.0,
                   'hmm_duration': 0.0, 'hmm_rare_trans': False, 'hmm_vol': 0.0,
                   'hmm_trend_str': 0.0, 'hmm_trend_dir': 0,
                   'hmm_alt_state': -1, 'hmm_alt_name': '---', 'hmm_alt_prob': 0.0,
                   # FOLYAMAT DINAMIKA (dq/dt) — default (no-prediction)
                   'hmm_dq_speed': 0.0, 'hmm_dq_dir': [], 'hmm_is_building': False,
                   'hmm_is_dissolving': False, 'hmm_is_interrupted': False,
                   'hmm_posterior': [],
                   # ÚJ: anomália kaszkád default (no-prediction)
                   'hmm_score_ll': 0.0, 'hmm_score_trans': 0.0, 'hmm_score_osc': 0.0,
                   # ÚJ: Sankey default (no-prediction)
                   'hmm_transmat': [], 'hmm_stationary': [],
                    # model param default (Tab 5)
                    'hmm_transition_prob': 0.0, 'hmm_anomaly_warning': 0.3,
                    'hmm_anomaly_critical': 0.6, 'hmm_w_ll': 0.4, 'hmm_w_trans': 0.35,
                    'hmm_w_osc': 0.25, 'hmm_p_change': 0.0,
                    'hmm_state_order': [], 'hmm_state_names': [],
                     # KL/S/H küszöbök default (no-prediction)
                     'hmm_kl_warning': 1.0, 'hmm_kl_critical': 2.0,
                     'hmm_s_warning': 0.5, 'hmm_s_critical': 1.0,
                     'hmm_h_warning': 0.7})
    return msg


def main():
    print("=" * 60, flush=True)
    print("SCALPER V6 ONLINE BRIDGE — TCP szerver + LGBM élő predikció", flush=True)
    print("=" * 60, flush=True)
    try:
        predictor = V6LivePredictor()
    except Exception as e:
        print(f"[Bridge] ⚠️ LGBM modellek nem elérhetők: {e}", flush=True)
        print(f"[Bridge] ⚠️ Bridge fut predikció NÉLKÜL — csak adattovábbítás (chart + S/R + pozíciók)", flush=True)
        predictor = None
    aggregator = DollarBarAggregator()      # $0.5M dollar bars (v6 predikcióhoz)
    m1_aggregator = M1BarAggregator()       # M1 gyertyák (MT5 chart másolat a HUD-nak)
    ctx = zmq.Context()
    pub = ctx.socket(zmq.PUB)
    pub.bind(f'tcp://*:{ZMQ_PORT}')
    print(f"[Bridge] ZMQ PUB figyel: tcp://*:{ZMQ_PORT}", flush=True)
    pub_lock = threading.Lock()
    tick_count = [0]; bar_count = [0]
    last_prediction = [None]
    last_m1_ts = [None]
    last_msg = [None]
    last_tick_time = [time.time()]
    last_seen_sym = [None]

    def on_tick(ts_ms, price, bid, ask, pos_types, pos_prices, pos_profit, res_mic, sup_mic, res_sec, sup_sec, res_ter, sup_ter, balance=0.0, equity=0.0, margin=0.0, free_margin=0.0, margin_level=0.0, pending_types=None, pending_prices=None, pending_sl=None, pending_tp=None, pos_tickets=None, pending_tickets=None, total_pl=0.0, session_pl=0.0, ind_macd=0.0, ind_pulse=0.0, ind_mfi=50.0, ind_delta=50.0, publish=True):
        cur_sym = detect_symbol_from_price(price)
        if last_seen_sym[0] is not None and cur_sym != last_seen_sym[0]:
            print(f"[Bridge] 🔄 Instrument váltás detektálva: {last_seen_sym[0]} -> {cur_sym} (price={price})", flush=True)
            last_seen_sym[0] = cur_sym
            if predictor is not None:
                predictor.switch_instrument(cur_sym)
            try:
                from instrument_config import INSTRUMENT_CONFIG
                if cur_sym in INSTRUMENT_CONFIG:
                    aggregator.dthr = INSTRUMENT_CONFIG[cur_sym]['dollar_thr']
            except Exception:
                pass
            init_aggregators_from_history()
        elif last_seen_sym[0] is None:
            last_seen_sym[0] = cur_sym

        tick_count[0] += 1
        # M1 gyertya aggregáció (MT5 chart másolat) — MINDEN tick-re
        m1_ts_str, m1_candle = m1_aggregator.add_tick(ts_ms, price)
        # Dollar bar aggregáció (v6 predikcióhoz)
        closed_bar = aggregator.add_tick(ts_ms, price)
        if not publish:
            # Backlog tick gyors aggregálása — nem terheljük a gépet és a ZMQ-t elavult köztes adatokkal
            return
        is_new_m1 = (last_m1_ts[0] is not None and m1_ts_str != last_m1_ts[0])
        last_m1_ts[0] = m1_ts_str
        if closed_bar is not None or is_new_m1 or (predictor is not None and tick_count[0] % 10 == 0):
            if closed_bar is not None:
                bar_count[0] += 1
            bars_df = aggregator.get_bars_df()
            m1_df = m1_aggregator.get_bars_df()
            has_enough_bars = (bars_df is not None and len(bars_df) >= MIN_BARS_FOR_PREDICT)
            has_enough_m1 = (m1_df is not None and len(m1_df) >= 30)
            if predictor is not None and (has_enough_bars or has_enough_m1):
                pred = predictor.predict(bars_df, m1_df=m1_df, symbol=cur_sym)
                if pred is not None:
                    last_prediction[0] = pred
        prediction = last_prediction[0]
        # MINDEN tick-re küldjük a chart update-et (M1 gyertya frissítése, mint az MT5)
        msg = build_msg(m1_ts_str, m1_candle, price, prediction, bid=bid, ask=ask, pos_types=pos_types, pos_prices=pos_prices, pos_profit=pos_profit, res_mic=res_mic, sup_mic=sup_mic, res_sec=res_sec, sup_sec=sup_sec, res_ter=res_ter, sup_ter=sup_ter, balance=balance, equity=equity, margin=margin, free_margin=free_margin, margin_level=margin_level, pending_types=pending_types, pending_prices=pending_prices, pending_sl=pending_sl, pending_tp=pending_tp, pos_tickets=pos_tickets, pending_tickets=pending_tickets, total_pl=total_pl, session_pl=session_pl, ts_ms=ts_ms, ind_macd=ind_macd, ind_pulse=ind_pulse, ind_mfi=ind_mfi, ind_delta=ind_delta)
        msg['is_heartbeat'] = False
        last_msg[0] = msg
        last_tick_time[0] = time.time()
        with pub_lock:
            pub.send_string(f'HUD {json.dumps(msg)}')
        if tick_count[0] % 200 == 0 or closed_bar is not None:
            regime_str = prediction['regime'] if prediction else '---'
            print(f"[Bridge] tick={tick_count[0]} bar={bar_count[0]} "
                  f"price={price:.1f} m1={m1_ts_str} regime={regime_str} "
                  f"pL={msg.get('p_long',0):.3f} pS={msg.get('p_short',0):.3f} "
                  f"sig={msg.get('signal',0)}", flush=True)

    def init_aggregators_from_history():
        """Beolvassa a history_init.csv-t és inicializálja az aggregátorok állapotát.

        - M1BarAggregator: az utolsó M1 gyertyával (HUD chart másolat)
        - DollarBarAggregator: az összes M1 gyertyával rekonstruálva (azonnali predikció)

        A HUD maga olvassa a history_init.csv-t az első tick-nél (mint a v1.59 minta),
        így nincs ZMQ slow joiner probléma.
        """
        history_bars = load_history_init()
        if history_bars and len(history_bars) > 0:
            last_bar = history_bars[-1]
            m1_aggregator.init_from_history(history_bars)
            print(f"[Bridge] ✅ M1Aggregator inicializálva: {len(history_bars)} gyertya "
                  f"(utolsó: {last_bar['time']} close={last_bar['close']:.1f})", flush=True)
            # Dollar bar rekonstrukció M1 history-ből (cold start → azonnali predikció)
            aggregator.init_from_history(history_bars)
            bars_df = aggregator.get_bars_df()
            m1_df = m1_aggregator.get_bars_df()
            if predictor is not None and bars_df is not None and len(bars_df) >= MIN_BARS_FOR_PREDICT:
                pred = predictor.predict(bars_df, m1_df=m1_df)
                if pred is not None:
                    last_prediction[0] = pred
                    print(f"[Bridge] ✅ Kezdeti HMM állapot inicializálva: {pred.get('hmm_state_name')} (state {pred.get('hmm_state')})", flush=True)

            # Kezdeti szívverés állapotcsomag azonnali kiküldése ZMQ-ra (Cold Start védelem)
            try:
                c_close = float(last_bar['close'])
                c_candle = {
                    'open': float(last_bar.get('open', c_close)),
                    'high': float(last_bar.get('high', c_close)),
                    'low': float(last_bar.get('low', c_close)),
                    'close': c_close,
                    'volume': float(last_bar.get('tick_volume', last_bar.get('volume', 1.0)))
                }
                c_time_str = str(last_bar.get('time', datetime.now().strftime('%Y-%m-%d %H:%M:00')))
                init_msg = build_msg(c_time_str, c_candle, c_close, last_prediction[0])
                init_msg['is_heartbeat'] = True
                last_msg[0] = init_msg
                last_tick_time[0] = time.time()
                with pub_lock:
                    pub.send_string(f'HUD {json.dumps(init_msg)}')
                print(f"[Bridge] 💓 Kezdeti állapotcsomag azonnal kiküldve ZMQ PUB 5557-re", flush=True)
            except Exception as e_init_pub:
                print(f"[Bridge] ⚠️ Kezdeti csomag publikálás hiba: {e_init_pub}", flush=True)

    tcp_server = TCPServerThread(on_tick_callback=on_tick, on_connect_callback=init_aggregators_from_history)
    tcp_server.start()
    # ModifyOrderServer — ZMQ REP (chart drag parancsok → EA TCP)
    modify_server = ModifyOrderServer(tcp_server)
    modify_server.start()
    # Induláskor is inicializáljuk az aggregátorokat (ha a fájl már létezik)
    init_aggregators_from_history()

    def shutdown(sig, frame):
        print(f"\n[Bridge] Leállítás ({sig})...", flush=True)
        modify_server.stop()
        tcp_server.stop()
        pub.close()
        ctx.term()
        sys.exit(0)
    sig_mod.signal(sig_mod.SIGINT, shutdown)
    sig_mod.signal(sig_mod.SIGTERM, shutdown)
    print(f"\n[Bridge] 🚀 Készenlétben — várakozás EA tick-ekre...", flush=True)
    print(f"[Bridge] DOLLAR_THR=${DOLLAR_THR/1e6:.1f}M, RING={RING_BUFFER_SIZE}, "
          f"LONG_THR={LONG_THR}, SHORT_THR={SHORT_THR}", flush=True)
    print(f"[Bridge] TCP port={TCP_PORT} (EA), ZMQ port={ZMQ_PORT} (HUD)\n", flush=True)
    try:
        while True:
            time.sleep(1)
            now = time.time()
            if now - last_tick_time[0] >= 1.0 and last_msg[0] is not None:
                hb_msg = dict(last_msg[0])
                hb_msg['bridge_time_msc'] = int(now * 1000)
                hb_msg['is_heartbeat'] = True
                with pub_lock:
                    pub.send_string(f'HUD {json.dumps(hb_msg)}')
    except KeyboardInterrupt:
        shutdown(sig_mod.SIGINT, None)


if __name__ == '__main__':
    main()
