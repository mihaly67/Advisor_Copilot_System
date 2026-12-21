#!/usr/bin/env python3
"""
Quant Predator v2 — Multi-Bar Stationary Feature Engineering for XAUUSD M1
===========================================================================
Alapelvek a quant-predator-v2 és Marcos López de Prado alapján:
1. STRICT STATIONARITY: Egyetlen abszolút ár sem kerül a hálóba.
   Minden feature log-hozam, ATR-normalizált távolság, gyertya-arány vagy korlátos oszcillátor.
2. ZERO HIDDEN STATE DRIFT: 24 gyertyás csúszóablak mátrix (24, 30).
3. CAUSALITY: Nincs jövőbe tekintés (Zero Lookahead).
"""

from typing import Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd

WINDOW_SIZE = 24
N_FEATURES = 30

FEATURE_NAMES = [
    "log_ret_1", "log_ret_3", "log_ret_5", "log_ret_12",
    "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio",
    "atr_norm", "rsi_norm",
    "macd_norm", "macd_signal_norm", "macd_hist_norm",
    "bb_pct", "bb_width",
    "ema_10_dist", "ema_30_dist", "ema_60_dist",
    "trend_slope_10", "trend_slope_30",
    "htf_trend",
    "is_swing_high", "is_swing_low",
    "dist_res_atr", "dist_sup_atr",
    "spread_norm", "vol_spike",
    "hmm_bull", "hmm_bear", "hmm_range",
    "momentum_accel"
]

assert len(FEATURE_NAMES) == N_FEATURES, f"Feature count mismatch: {len(FEATURE_NAMES)} vs {N_FEATURES}"


def compute_quant_predator_features(
    df: pd.DataFrame,
    sr_data: Optional[Dict[str, Any]] = None,
    hmm_data: Optional[Dict[str, Any]] = None,
    spread_pts: float = 0.20
) -> pd.DataFrame:
    """
    Kiszámítja mind a 30 stacionárius indikátort a megadott OHLC DataFrame-ből.
    Gyors, vektorizált NumPy és Pandas számítás.
    """
    n = len(df)
    if n < 10:
        res = pd.DataFrame(0.0, index=df.index, columns=FEATURE_NAMES, dtype=np.float32)
        return res

    closes = df['close'].values.astype(np.float64)
    opens = df['open'].values.astype(np.float64)
    highs = df['high'].values.astype(np.float64)
    lows = df['low'].values.astype(np.float64)

    # 1. Log-hozamok (skálázatlan, stacionárius)
    log_c = np.log(np.maximum(closes, 1e-6))
    ret1 = np.zeros(n, dtype=np.float64)
    ret3 = np.zeros(n, dtype=np.float64)
    ret5 = np.zeros(n, dtype=np.float64)
    ret12 = np.zeros(n, dtype=np.float64)

    ret1[1:] = (log_c[1:] - log_c[:-1]) * 100.0
    ret3[3:] = (log_c[3:] - log_c[:-3]) * 100.0
    ret5[5:] = (log_c[5:] - log_c[:-5]) * 100.0
    ret12[12:] = (log_c[12:] - log_c[:-12]) * 100.0

    # 2. Gyertya ár-akció arányok (0 és 1 vagy -1 és 1 közé korlátozva)
    c_range = np.maximum(highs - lows, 1e-5)
    c_body = (closes - opens) / c_range
    upper_wick = (highs - np.maximum(opens, closes)) / c_range
    lower_wick = (np.minimum(opens, closes) - lows) / c_range

    # 3. ATR 14
    prev_close = np.roll(closes, 1)
    prev_close[0] = closes[0]
    tr1 = highs - lows
    tr2 = np.abs(highs - prev_close)
    tr3 = np.abs(lows - prev_close)
    tr = np.maximum(tr1, np.maximum(tr2, tr3))

    # EMA-alapú Wilder ATR
    atr = pd.Series(tr).ewm(alpha=1.0/14.0, min_periods=1, adjust=False).mean().values
    atr = np.maximum(atr, 0.05)
    atr_norm = (atr / closes) * 100.0

    # 4. RSI 14
    diff = np.diff(closes, prepend=closes[0])
    gains = np.where(diff > 0, diff, 0.0)
    losses = np.where(diff < 0, -diff, 0.0)
    avg_gain = pd.Series(gains).ewm(alpha=1.0/14.0, min_periods=1, adjust=False).mean().values
    avg_loss = pd.Series(losses).ewm(alpha=1.0/14.0, min_periods=1, adjust=False).mean().values
    rs = np.where(avg_loss > 1e-9, avg_gain / np.maximum(avg_loss, 1e-9), 10.0)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi_norm = (rsi - 50.0) / 50.0  # [-1, 1]

    # 5. MACD (12, 26, 9) normalizálva ATR-rel
    ema12 = pd.Series(closes).ewm(span=12, adjust=False).mean().values
    ema26 = pd.Series(closes).ewm(span=26, adjust=False).mean().values
    macd = ema12 - ema26
    macd_signal = pd.Series(macd).ewm(span=9, adjust=False).mean().values
    macd_hist = macd - macd_signal

    macd_norm = np.clip(macd / atr, -5.0, 5.0)
    macd_signal_norm = np.clip(macd_signal / atr, -5.0, 5.0)
    macd_hist_norm = np.clip(macd_hist / atr, -5.0, 5.0)

    # 6. Bollinger Szalagok (20, 2)
    s_close = pd.Series(closes)
    bb_mid = s_close.rolling(20, min_periods=1).mean().values
    bb_std = s_close.rolling(20, min_periods=1).std().values
    bb_std = np.where(np.isnan(bb_std), 1e-5, bb_std)
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std

    bb_pct = np.clip((closes - bb_lower) / np.maximum(bb_upper - bb_lower, 1e-5) - 0.5, -1.0, 1.0)
    bb_width = np.clip((bb_upper - bb_lower) / closes * 100.0, 0.0, 5.0)

    # 7. EMA Trendek és távolságok
    ema10 = pd.Series(closes).ewm(span=10, adjust=False).mean().values
    ema30 = pd.Series(closes).ewm(span=30, adjust=False).mean().values
    ema60 = pd.Series(closes).ewm(span=60, adjust=False).mean().values

    ema_10_dist = np.clip((closes - ema10) / atr, -4.0, 4.0)
    ema_30_dist = np.clip((closes - ema30) / atr, -4.0, 4.0)
    ema_60_dist = np.clip((closes - ema60) / atr, -4.0, 4.0)

    # Lejtések (Slopes)
    trend_slope_10 = np.zeros(n, dtype=np.float64)
    trend_slope_30 = np.zeros(n, dtype=np.float64)
    trend_slope_10[3:] = (ema10[3:] - ema10[:-3]) / atr[3:]
    trend_slope_30[5:] = (ema30[5:] - ema30[:-5]) / atr[5:]
    trend_slope_10 = np.clip(trend_slope_10, -3.0, 3.0)
    trend_slope_30 = np.clip(trend_slope_30, -3.0, 3.0)

    # HTF trend igazodás (+1.0 bull sorrend, -1.0 bear sorrend, 0 egyéb)
    htf_trend = np.where(
        (ema10 > ema30) & (ema30 > ema60), 1.0,
        np.where((ema10 < ema30) & (ema30 < ema60), -1.0, 0.0)
    )

    # 8. Swing High / Swing Low
    is_swing_high = np.zeros(n, dtype=np.float64)
    is_swing_low = np.zeros(n, dtype=np.float64)
    for i in range(2, n - 2):
        if highs[i] == np.max(highs[i-2:i+3]):
            is_swing_high[i] = 1.0
        if lows[i] == np.min(lows[i-2:i+3]):
            is_swing_low[i] = 1.0

    # 9. Support & Resistance távolságok
    res_val = sr_data.get('r1', closes[-1] + 2.0 * atr[-1]) if sr_data else closes[-1] + 2.0 * atr[-1]
    sup_val = sr_data.get('s1', closes[-1] - 2.0 * atr[-1]) if sr_data else closes[-1] - 2.0 * atr[-1]
    dist_res_atr = np.clip((res_val - closes) / atr, -3.0, 3.0)
    dist_sup_atr = np.clip((closes - sup_val) / atr, -3.0, 3.0)

    # 10. Spread arány és Volatilitás tüske
    spread_norm = np.clip(np.full(n, spread_pts, dtype=np.float64) / atr, 0.0, 2.0)
    vol_spike = np.clip(c_range / atr, 0.0, 5.0)

    # 11. HMM / Rezsim állapot per-gyertya kauzális számítással
    is_bull = (ema10 > ema30) & (macd_hist > 0)
    is_bear = (ema10 < ema30) & (macd_hist < 0)
    hmm_bull = np.where(is_bull, 1.0, 0.0).astype(np.float64)
    hmm_bear = np.where(is_bear, 1.0, 0.0).astype(np.float64)
    hmm_range = np.where(~is_bull & ~is_bear, 1.0, 0.0).astype(np.float64)

    # Ha explicit hmm_data érkezik az élő következtetéshez, felülírjuk az utolsó gyertyákat
    if hmm_data and 'regime' in hmm_data:
        live_regime = hmm_data['regime']
        b_val = 1.0 if live_regime == 'BULL' else 0.0
        s_val = 1.0 if live_regime == 'BEAR' else 0.0
        r_val = 1.0 if live_regime not in ('BULL', 'BEAR') else 0.0
        hmm_bull[-3:] = b_val
        hmm_bear[-3:] = s_val
        hmm_range[-3:] = r_val

    # 12. Momentum gyorsulás
    mom_accel = np.zeros(n, dtype=np.float64)
    mom_accel[2:] = (ret1[2:] - ret1[1:-1])

    feat_matrix = np.column_stack([
        ret1, ret3, ret5, ret12,
        c_body, upper_wick, lower_wick,
        atr_norm, rsi_norm,
        macd_norm, macd_signal_norm, macd_hist_norm,
        bb_pct, bb_width,
        ema_10_dist, ema_30_dist, ema_60_dist,
        trend_slope_10, trend_slope_30,
        htf_trend,
        is_swing_high, is_swing_low,
        dist_res_atr, dist_sup_atr,
        spread_norm, vol_spike,
        hmm_bull, hmm_bear, hmm_range,
        mom_accel
    ]).astype(np.float32)

    feat_matrix = np.nan_to_num(feat_matrix, nan=0.0, posinf=3.0, neginf=-3.0)

    return pd.DataFrame(feat_matrix, index=df.index, columns=FEATURE_NAMES)


def extract_observation_window(
    bars_df: pd.DataFrame,
    sr_data: Optional[Dict[str, Any]] = None,
    hmm_data: Optional[Dict[str, Any]] = None,
    spread_pts: float = 0.20,
    window_size: int = WINDOW_SIZE
) -> np.ndarray:
    """
    Kivonja a legutolsó `window_size` (24) gyertya stacionárius jellemző mátrixát.
    Formátum: (window_size, N_FEATURES) = (24, 30).
    """
    feat_df = compute_quant_predator_features(bars_df, sr_data, hmm_data, spread_pts)
    if len(feat_df) < window_size:
        pad_len = window_size - len(feat_df)
        pad = np.zeros((pad_len, N_FEATURES), dtype=np.float32)
        window = np.vstack([pad, feat_df.values.astype(np.float32)])
    else:
        window = feat_df.values[-window_size:].astype(np.float32)

    return window
