#!/usr/bin/env python3
"""
Instrument konfiguracio - BTCUSD es XAUUSD szigoru elvalasztasa.

Ez a modul garantalja, hogy a ket instrument (BTCUSD, XAUUSD) konfiguracioja
SOHA nem keveredik. A INSTRUMENT env valtozo hatarozza meg, melyik instrument
konfiguraciot hasznaljak a training/bridge/HUD scriptek. Minden fajl (modell,
training CSV, exam CSV, preds CSV) instrument-specifikus prefixet kap, igy a
modellek es adatok fizikailag is el vannak valasztva.

Hasznalat:
    # Python scriptben:
    from instrument_config import INSTRUMENT, DOLLAR_THR, PROFIT_MULT, ...
    from instrument_config import get_config
    cfg = get_config()

    # Shellben - BTCUSD (alapertelmezett, backward compatible):
    python3 scalper_shap_v6.py
    ./scalper_v6_start.sh start

    # Shellben - XAUUSD:
    INSTRUMENT=XAUUSD python3 scalper_shap_v6.py
    INSTRUMENT=XAUUSD ./scalper_v6_start.sh start

Instrument konfig tabla:
    BTCUSD: DOLLAR_THR=$0.5M (ar ~$83K -> ~6 M1/bar, ~9s/bar)
    XAUUSD: DOLLAR_THR=$25K  (ar ~$4300 -> ~6 M1/bar, ~9s/bar)
"""
import os
from pathlib import Path

# --- INSTRUMENT VALASZTAS ---
# Alapertelmezett: XAUUSD (Arany rendszer)
# Az ertek uppercase-re van normalizalva, hogy 'xauusd' es 'XAUUSD' is mukodjon.
INSTRUMENT = os.environ.get('INSTRUMENT', 'XAUUSD').upper()
_VALID_INSTRUMENTS = ('BTCUSD', 'XAUUSD', 'US500', 'EURUSD')
if INSTRUMENT not in _VALID_INSTRUMENTS:
    raise ValueError(
        f"Ismeretlen INSTRUMENT: {INSTRUMENT!r}. "
        f"Csak {', '.join(_VALID_INSTRUMENTS)} tamogatott. "
        f"Pelda: INSTRUMENT=US500 python3 scalper_shap_v6.py"
    )

# --- INSTRUMENT KONFIG TABLA ---
# Minden instrument-specifikus parameter egy helyen. Uj instrument hozzaadasahoz
# csak egy uj bejegyzest kell ide irni - minden script automatikusan hasznalja.
#
# Mezok:
#   name          - instrument szimbolum (pl. 'BTCUSD')
#   dollar_thr    - dollar bar kuszob (cum >= dollar_thr -> uj bar)
#   profit_mult   - PT = profit_mult x ATR (triple barrier profit target)
#   stop_mult     - SL = stop_mult x ATR (triple barrier stop loss)
#   price_init    - HUD horizontal_line kezdoertek (Value is null elkerules)
#   mt5_tz_offset - MT5 szerver EEST (UTC+3) -> rendszer local CEST (UTC+2)
#   training_file - training CSV fajlnev a data/raw/{name}/ mappaban
#   exam_file     - exam CSV fajlnev a data/exam/{name}/ mappaban (5 napos vizsga)
#   model_prefix  - modell fajl prefix: {model_prefix}_v6_{side}_{horizon}_shap.txt
INSTRUMENT_CONFIG = {
    'BTCUSD': {
        'name': 'BTCUSD',
        'dollar_thr': 500_000,      # $0.5M (ar ~$83K -> ~6 M1/bar, ~9s/bar)
        'profit_mult': 0.5,         # PT = 0.5xATR
        'stop_mult': 0.3,           # SL = 0.3xATR
        'price_init': 80000.0,      # BTCUSD tartany (~$77-83K)
        'mt5_tz_offset': 1,         # EEST -> CEST: -1 ora
        'training_file': 'BTCUSD_training_tick.csv',
        'exam_file': 'BTCUSD_exam_tick.csv',
        'model_prefix': 'BTCUSD',   # -> BTCUSD_v6_long_2min_shap.txt
    },
    'XAUUSD': {
        'name': 'XAUUSD',
        'dollar_thr': 25_000,       # ~$25K (ar ~$4300 -> ~6 M1/bar, ~9s/bar)
        'profit_mult': 0.5,         # PT = 0.5xATR (ATR adaptiv, instrument-agnostic)
        'stop_mult': 0.3,           # SL = 0.3xATR (ATR adaptiv, instrument-agnostic)
        'price_init': 2500.0,       # XAUUSD tartany (~$2600-4300)
        'mt5_tz_offset': 1,         # EEST -> CEST: -1 ora (ugyanaz a broker)
        'training_file': 'XAUUSD_training_tick.csv',
        'exam_file': 'XAUUSD_exam_tick.csv',
        'model_prefix': 'XAUUSD',   # -> XAUUSD_v6_long_2min_shap.txt
    },
    'US500': {
        'name': 'US500',
        'dollar_thr': 45_000,       # ~$45K (ar ~$7500 -> ~6 tick/bar)
        'profit_mult': 0.5,         # PT = 0.5xATR
        'stop_mult': 0.3,           # SL = 0.3xATR
        'price_init': 7500.0,       # US500 tartany (~6500-7800)
        'mt5_tz_offset': 1,
        'training_file': 'US500_training_tick.csv',
        'exam_file': 'US500_exam_tick.csv',
        'model_prefix': 'US500',    # -> US500_v6_long_2min_shap.txt
    },
    'EURUSD': {
        'name': 'EURUSD',
        'dollar_thr': 7.0,          # ~7.0 nyers osszegzes (ar ~1.12 -> ~6 tick/bar)
        'profit_mult': 0.5,         # PT = 0.5xATR
        'stop_mult': 0.3,           # SL = 0.3xATR
        'price_init': 1.12000,      # EURUSD tartany (~1.1000-1.1500)
        'mt5_tz_offset': 1,
        'training_file': 'EURUSD_training_tick.csv',
        'exam_file': 'EURUSD_exam_tick.csv',
        'model_prefix': 'EURUSD',   # -> EURUSD_v6_long_2min_shap.txt
    },
}


def get_config(instrument=None):
    """Visszaadja az instrument konfigjat.

    Args:
        instrument: 'BTCUSD' vagy 'XAUUSD'. Ha None, a INSTRUMENT env valtozot
                    hasznalja (a modul betoltesekor kiolvasott ertek).

    Returns:
        dict: instrument konfig
    """
    inst = (instrument or INSTRUMENT).upper()
    if inst not in INSTRUMENT_CONFIG:
        raise ValueError(
            f"Ismeretlen instrument: {inst!r}. "
            f"Csak {', '.join(_VALID_INSTRUMENTS)} tamogatott."
        )
    return INSTRUMENT_CONFIG[inst]


# --- KOZVETLEN KONSTANSOK ---
# A scriptek ezeket importaljak direkt (mint korabban a hardcoded ertekeket):
#   from instrument_config import DOLLAR_THR, PROFIT_MULT, ...
# Igy minimalis a modositas a scriptekben - csak a hardcoded konstansok
# helyettesitodnek instrument_config importtal.
_cfg = get_config()
NAME = _cfg['name']
DOLLAR_THR = _cfg['dollar_thr']
PROFIT_MULT = _cfg['profit_mult']
STOP_MULT = _cfg['stop_mult']
PRICE_INIT = _cfg['price_init']
MT5_TZ_OFFSET = _cfg['mt5_tz_offset']
TRAINING_FILE = _cfg['training_file']
EXAM_FILE = _cfg['exam_file']
MODEL_PREFIX = _cfg['model_prefix']

# Utvonalak (instrument-specifikus - a {name} alapjan a megfelelo mappaba mutat)
DATA_DIR = Path(f'/data/LGBM_copilot/data/raw/{NAME}')
EXAM_DIR = Path(f'/data/LGBM_copilot/data/exam/{NAME}')
MODEL_DIR = Path('/data/LGBM_copilot/models/scalper')
CHART_DIR = Path('/data/LGBM_copilot/charts')


if __name__ == '__main__':
    # Debug / sanity check: python3 instrument_config.py  [INSTRUMENT=XAUUSD]
    print("=" * 60)
    print(f"INSTRUMENT = {INSTRUMENT}")
    print("=" * 60)
    for k, v in _cfg.items():
        print(f"  {k:14} = {v}")
    print(f"  DATA_DIR       = {DATA_DIR}")
    print(f"  EXAM_DIR       = {EXAM_DIR}")
    print(f"  MODEL_DIR      = {MODEL_DIR}")
    print(f"  CHART_DIR      = {CHART_DIR}")
    print(f"  Modell pelda   = {MODEL_DIR}/{MODEL_PREFIX}_v6_long_2min_shap.txt")
    print(f"  Training CSV   = {DATA_DIR}/{TRAINING_FILE}")
    print(f"  Exam CSV       = {EXAM_DIR}/{EXAM_FILE}")
