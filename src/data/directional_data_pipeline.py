#!/usr/bin/env python3
"""
directional_data_pipeline.py — Szigorú Zero-Leakage 3–7 Periódusos Mikro-Pipeline
================================================================================
Kiküszöböli az összes adatszivárgást:
1. Anti-Lookahead: shift(1) MINDEN feature-re és a makró irányra (csak lezárt bárok).
2. Nincs bfill(): kizárólag kauzális múltbeli ffill() és fillna(0.0).
3. Tiszta 3-7 báros mikro-indikátorok (Velocity, HMA_7, ZLEMA_5, RSI_3, LinReg_Slope_5).
4. Triple Barrier címkézés forward hozamokból (szivárgásmentes célváltozó).
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


FEATURE_NAMES = [
    "velocity_3",
    "velocity_5",
    "linreg_slope_5",
    "wpr_5",
    "rsi_3",
    "jules_pulse_3_6",
    "bar_delta",
    "zlema_5_slope",
    "hma_7_slope",
    "inflexion_1",
    "micro_atr_3",
    "ret_3"
]


def fast_wma(s: pd.Series, period: int) -> pd.Series:
    """Gyors kauzális súlyozott mozgóátlag (WMA) múltbeli ablakon."""
    weights = np.arange(1, period + 1)
    w_sum = weights.sum()
    return s.rolling(period).apply(lambda x: np.dot(x, weights) / w_sum, raw=True)


def compute_directional_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Kiszámítja a 3-7 periódusos mikro-indikátorokat szigorú ANTI-LOOKAHEAD shift(1)-el.
    A bar[t] döntése KIZÁRÓLAG a bar[t-1]-ig lezárt gyertyákból származhat!
    """
    df = df.copy()
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    open_p = df["Open"]

    # 1. Micro True Range & ATR (3 és 5 bár, zéró bfill!)
    tr = np.maximum(high - low, np.maximum(np.abs(high - close.shift(1)), np.abs(low - close.shift(1))))
    micro_atr_3 = tr.rolling(3, min_periods=1).mean().fillna(0.20)
    micro_atr_5 = tr.rolling(5, min_periods=1).mean().fillna(0.20)

    # 2. Micro Velocity (3 és 5 bár)
    df["velocity_3"] = (close - close.shift(3)) / (micro_atr_3 + 1e-5)
    df["velocity_5"] = (close - close.shift(5)) / (micro_atr_5 + 1e-5)

    # 3. LinReg Slope 5 (zárt alakú konvolúció [-0.2, -0.1, 0, 0.1, 0.2])
    slope_weights = np.array([-0.2, -0.1, 0.0, 0.1, 0.2])
    df["linreg_slope_5"] = (close.rolling(5).apply(lambda y: np.dot(y, slope_weights), raw=True) / (micro_atr_5 + 1e-5)).fillna(0.0)

    # 4. Micro WPR (5 bár, -50..+50 skálán)
    h5 = high.rolling(5, min_periods=1).max()
    l5 = low.rolling(5, min_periods=1).min()
    df["wpr_5"] = (((h5 - close) / (h5 - l5 + 1e-5) * -100.0) + 50.0).fillna(0.0)

    # 5. Micro RSI (3 bár, -50..+50 skálán)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(3, min_periods=1).mean()
    loss = (-delta.clip(upper=0)).rolling(3, min_periods=1).mean()
    rs = gain / (loss + 1e-5)
    df["rsi_3"] = ((100.0 - (100.0 / (1.0 + rs))) - 50.0).fillna(0.0)

    # 6. Jules NavSystem Pulse (3, 6)
    df["jules_pulse_3_6"] = ((close - close.shift(3)) / (close.shift(3) - close.shift(6) + 1e-5)).clip(-5.0, 5.0).fillna(0.0)

    # 7. Bar Delta (gyertya test és kanóc vételi/eladási nyomás)
    body_ratio = np.abs(close - open_p) / (high - low + 1e-5)
    df["bar_delta"] = (((close - low) / (high - low + 1e-5) - 0.5) * 2.0 * body_ratio).clip(-1.0, 1.0).fillna(0.0)

    # 8. Zero-Lag EMA 5 (ZLEMA_5) meredekség
    zlema_5 = close.ewm(span=5, adjust=False).mean() + (close - close.shift(2))
    df["zlema_5_slope"] = ((zlema_5 - zlema_5.shift(2)) / (micro_atr_3 + 1e-5)).fillna(0.0)

    # 9. Hull Moving Average 7 (HMA_7) meredekség
    wma_half = fast_wma(close, 3)
    wma_full = fast_wma(close, 7)
    diff_hma = 2 * wma_half - wma_full
    hma_7 = fast_wma(diff_hma, 3)
    df["hma_7_slope"] = ((hma_7 - hma_7.shift(2)) / (micro_atr_3 + 1e-5)).fillna(0.0)

    # 10. Inflexiós 1-2 báros azonnali forduló detektor
    df["inflexion_1"] = np.where(np.sign(close - close.shift(1)) != np.sign(close.shift(1) - close.shift(2)), 1.0, 0.0)

    # 11. Micro ATR normalizáló
    df["micro_atr_3"] = (micro_atr_3 / (close + 1e-5)).fillna(0.0)

    # 12. 3-báros log return
    df["ret_3"] = np.log(close / close.shift(3)).fillna(0.0)

    # Vizuális referencia szintek a grafikonhoz
    df["zlema5"] = zlema_5
    df["hma7"] = hma_7

    # Trend Erősség a mikro szögsebesség alapján
    df["trend_strength"] = (np.abs(df["velocity_3"]) + np.abs(df["hma_7_slope"])).clip(0.1, 5.0)

    # Mikró Forduló Irány (nyers érték)
    df["macro_trend"] = 0
    bull_cond = (df["velocity_3"] > 0) & (df["hma_7_slope"] > 0) & (df["zlema_5_slope"] > 0)
    bear_cond = (df["velocity_3"] < 0) & (df["hma_7_slope"] < 0) & (df["zlema_5_slope"] < 0)
    df.loc[bull_cond, "macro_trend"] = 1
    df.loc[bear_cond, "macro_trend"] = -1

    # =========================================================================
    # SZIGORÚ ANTI-LOOKAHEAD: SHIFT(1) MINDEN FEATURE-RE ÉS IRÁNYRA!
    # A bar[t] döntésekor csak a lezárt bar[t-1] adatai ismertek!
    # =========================================================================
    for col in FEATURE_NAMES:
        df[col] = df[col].shift(1).fillna(0.0)

    df["macro_trend"] = df["macro_trend"].shift(1).fillna(0.0)
    df["trend_strength"] = df["trend_strength"].shift(1).fillna(0.1)

    # NaN-ek tisztítása
    for col in FEATURE_NAMES:
        df[col] = df[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return df


def generate_macro_filtered_labels(
    df: pd.DataFrame, pt_mult: float = 1.0, sl_mult: float = 1.0, max_bars: int = 5
) -> np.ndarray:
    """
    Tiszta, Objektív Triple Barrier Címkézés (Marcos Lopez de Prado nyomán).
    KIZÁRÓLAG a jövőbeli árváltozást (High/Low i+1..i+max_bars) vizsgálja!
    ZÉRÓ TARGET LEAKAGE: Teljesen független a bemeneti feature-öktől és a makró trendtől!
    
    1: Sikeres Long (eléri a PT-t anélkül, hogy előtte elérte volna az SL-t)
    2: Sikeres Short (eléri a PT-t anélkül, hogy előtte elérte volna az SL-t)
    0: Noise / Hold (egyik sem, vagy SL-t ér el előbb)
    """
    close = df["Close"].values
    high = df["High"].values
    low = df["Low"].values
    atr = (df["High"] - df["Low"]).rolling(5, min_periods=1).mean().fillna(0.20).values
    n = len(close)
    labels = np.zeros(n, dtype=np.int64)

    for i in range(n - max_bars):
        entry = close[i]
        a = max(atr[i], 0.20)

        long_pt = entry + pt_mult * a
        long_sl = entry - sl_mult * a

        short_pt = entry - pt_mult * a
        short_sl = entry + sl_mult * a

        # 1. Long első érintés vizsgálat
        first_long = 0  # +1: PT nyert, -1: SL vesztett
        for f in range(1, max_bars + 1):
            h_f = high[i + f]
            l_f = low[i + f]
            if h_f >= long_pt and l_f <= long_sl:
                first_long = -1
                break
            if h_f >= long_pt:
                first_long = 1
                break
            if l_f <= long_sl:
                first_long = -1
                break

        # 2. Short első érintés vizsgálat
        first_short = 0  # +1: PT nyert, -1: SL vesztett
        for f in range(1, max_bars + 1):
            h_f = high[i + f]
            l_f = low[i + f]
            if l_f <= short_pt and h_f >= short_sl:
                first_short = -1
                break
            if l_f <= short_pt:
                first_short = 1
                break
            if h_f >= short_sl:
                first_short = -1
                break

        # Objektív osztályozás
        if first_long == 1 and first_short != 1:
            labels[i] = 1  # Valódi objektív Long lehetőség
        elif first_short == 1 and first_long != 1:
            labels[i] = 2  # Valódi objektív Short lehetőség
        else:
            labels[i] = 0  # Zaj / Oldalazás / Csapkodás

    return labels


class SequenceTradingDataset(Dataset):
    """Csúszóablakos Dataset a TCN+TRA modell számára (seq_len=10 a mikro-fordulókhoz)."""
    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        macro_dir: np.ndarray,
        trend_strength: np.ndarray,
        seq_len: int = 10,
    ):
        self.seq_len = seq_len
        self.features = features
        self.labels = labels
        self.macro_dir = macro_dir
        self.trend_strength = trend_strength
        self.n_samples = len(features) - seq_len

    def __len__(self):
        return max(self.n_samples, 0)

    def __getitem__(self, idx):
        x = self.features[idx: idx + self.seq_len]  # [seq_len, num_features]
        target_idx = idx + self.seq_len - 1
        y = self.labels[target_idx]
        m_dir = self.macro_dir[target_idx]
        t_str = self.trend_strength[target_idx]

        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long),
            torch.tensor(m_dir, dtype=torch.float32),
            torch.tensor(t_str, dtype=torch.float32),
        )
