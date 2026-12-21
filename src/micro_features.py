#!/usr/bin/env python3
"""
micro_features.py — Ultra-Fast Zero-Lag Micro-Scalp Feature Extraction (1m - 10m)
================================================================================
Kifejezetten 1-3 báros mikroszkopikus irányváltások azonnali (fáziskésés nélküli)
detektálására tervezett 10 feature-ös kvantitatív készlet.
Nem tartalmaz 14-20 báros tompító mozgóátlagokat, így 2-3 zöld/piros gyertya
után azonnal megfordítja a modell predikcióját.
"""

import numpy as np
import pandas as pd
from typing import List

FAST_MICRO_FEATURES: List[str] = [
    "ret_1",
    "ret_2",
    "ret_3",
    "body_ratio",
    "close_pos",
    "candle_streak_3",
    "instant_accel",
    "flow_delta",
    "laguerre_fast",
    "atr_pct"
]

def laguerre_filter(series: pd.Series, gamma: float = 0.50) -> pd.Series:
    """Ultra-reszponzív Laguerre szűrő alacsony fáziskéséssel (~1 bár)."""
    n = len(series)
    vals = series.values
    res = np.full(n, 0.5)
    l0 = l1 = l2 = l3 = 0.0
    for i in range(1, n):
        l0p, l1p, l2p, l3p = l0, l1, l2, l3
        l0 = gamma * l0p + (1.0 - gamma) * vals[i]
        l1 = -gamma * l0 + l0p + gamma * l1p
        l2 = -gamma * l1 + l1p + gamma * l2p
        l3 = -gamma * l2 + l2p + gamma * l3p
        cu = max(l0 - l1, 0.0) + max(l1 - l2, 0.0) + max(l2 - l3, 0.0)
        cd = max(l1 - l0, 0.0) + max(l2 - l1, 0.0) + max(l3 - l2, 0.0)
        res[i] = (cu / (cu + cd)) if (cu + cd > 0) else 0.5
    # Skálázás [-1.0, +1.0] tartományba
    return pd.Series(res * 2.0 - 1.0, index=series.index)


def compute_fast_micro_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Kiszámítja a 10 ultra-gyors mikroszkopikus skalpoló feature-t.
    Csak 1-3 báros memóriát használ, zéró fáziskéséssel.
    """
    c = df["Close"].astype(float)
    h = df["High"].astype(float)
    l = df["Low"].astype(float)
    o = df["Open"].astype(float)
    v = df.get("Volume", df.get("Num_Ticks", df.get("Total_Dollar_Value", pd.Series(1.0, index=df.index)))).astype(float)

    feat = pd.DataFrame(index=df.index)

    # 1. ret_1: 1-báros hozam
    feat["ret_1"] = c.pct_change(1).fillna(0.0)

    # 2. ret_2: 2-báros hozam
    feat["ret_2"] = c.pct_change(2).fillna(0.0)

    # 3. ret_3: 3-báros hozam
    feat["ret_3"] = c.pct_change(3).fillna(0.0)

    # 4. body_ratio: gyertya test aránya [-1.0, +1.0] (zöld: pozitív, piros: negatív)
    bar_range = (h - l).replace(0, np.nan).fillna(1e-5)
    feat["body_ratio"] = ((c - o) / bar_range).clip(-1.0, 1.0).fillna(0.0)

    # 5. close_pos: hol zárt a gyertya a saját sávján belül [-1.0, +1.0]
    feat["close_pos"] = (((c - l) / bar_range) * 2.0 - 1.0).clip(-1.0, 1.0).fillna(0.0)

    # 6. candle_streak_3: utolsó 3 gyertya színeinek összege [-3, +3] (pl. 3 egymást követő zöld = +3)
    c_sign = np.sign(c - o).fillna(0.0)
    feat["candle_streak_3"] = (c_sign + c_sign.shift(1).fillna(0.0) + c_sign.shift(2).fillna(0.0)).clip(-3.0, 3.0)

    # 7. instant_accel: azonnali árgyorsulás (második derivált)
    feat["instant_accel"] = (feat["ret_1"] - feat["ret_1"].shift(1).fillna(0.0)).fillna(0.0)

    # 8. flow_delta: volumen-súlyozott azonnali vételi/eladási nyomás
    vol_mean5 = v.rolling(5, min_periods=1).mean().replace(0, np.nan).fillna(1.0)
    feat["flow_delta"] = (feat["close_pos"] * (v / vol_mean5)).clip(-5.0, 5.0).fillna(0.0)

    # 9. laguerre_fast: ultra-reszponzív gamma=0.50 szűrő (~1 bár késés)
    feat["laguerre_fast"] = laguerre_filter(c, gamma=0.50)

    # 10. atr_pct: lokális sávméret az 5-báros ATR-hez képest
    tr = np.maximum(h - l, np.maximum(np.abs(h - c.shift(1)), np.abs(l - c.shift(1))))
    atr5 = tr.rolling(5, min_periods=1).mean().replace(0, np.nan).fillna(1.0)
    feat["atr_pct"] = (tr / atr5).clip(0.0, 5.0).fillna(1.0)

    return feat[FAST_MICRO_FEATURES]
