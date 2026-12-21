#!/usr/bin/env python3
"""
rag_feature_pipeline.py — RAG-Alapú Strukturális Feature Pipeline & Aszimmetrikus Címkézés
==========================================================================================
Kinyerve a RAG tudásbázisból:
1. Irány & Momentum: Laguerre Zero-Lag RSI, Folytonos CUSUM, Vol-Adjusted Momentum, Ret3/Ret10
2. Order Flow & Volumen: Flow Delta, Delta Force 14, OBV Meredekség, Vol Ratio
3. Volatilitás & Mikrostruktúra: Garman-Klass Vol, Variancia-Arány (Lo-MacKinlay), Roll Spread, ATR%
4. ICT & Volume Profile: Fair Value Gap (FVG), Order Block (OB), Likviditási Sweep, POC Távolság

MINDEN feature szigorú ANTI-LOOKAHEAD shift(1)-el rendelkezik!
"""

import numpy as np
import pandas as pd


RAG_FEATURE_NAMES = [
    # 1. Irány és Momentum
    "laguerre_rsi_dir",     # Zero-lag Laguerre RSI [-1, +1]
    "df_curve_cont",        # Folytonos CUSUM akkumuláció
    "vol_adj_mom",          # Kockázattal korrigált 10-báros momentum
    "mom_persist_15",       # 15-báros trend perzisztencia (% pozitív)
    "ret_3",                # 3-báros hozam
    "ret_10",               # 10-báros hozam
    # 2. Order Flow és Volumen
    "flow_delta",           # Vételi/eladási gyertya-pozíció súlyozott forgalom
    "delta_force_14",       # Akkumulált delta force (14 bár)
    "obv_slope_14",         # OBV 14-báros meredekség / ATR
    "vol_ma_ratio",         # Forgalom aránya a 20-as átlaghoz
    # 3. Volatilitás, Mikrostruktúra & Rezsim
    "garman_klass_vol",     # Intrabar range-alapú volatilitás (8x hatékonyabb mint a Close std)
    "variance_ratio_1_4",   # Lo-MacKinlay variancia-arány (trend vs mean-reverting)
    "roll_spread",          # Roll-féle effektív spread becslés kovarianciából
    "atr_pct",              # ATR(14) / Close
    # 4. Strukturális Szintek (ICT & Volume Profile POC)
    "fvg_size_atr",         # Fair Value Gap nettó méret / ATR
    "ob_signal",            # Order Block jelenlét (+1 bull, -1 bear)
    "liq_sweep",            # Likviditási sweep forduló (+1 bull sweep, -1 bear sweep)
    "poc_dist"              # Távolság a rolling VWAP POC-tól / ATR
]


def laguerre_rsi(series: pd.Series, gamma: float = 0.8) -> pd.Series:
    """Zero-lag 4-stage Laguerre RSI. [-1, +1] skálára normálva."""
    n = len(series)
    v = series.values
    result = np.full(n, 0.5)
    l0 = l1 = l2 = l3 = 0.0
    for i in range(1, n):
        l0p, l1p, l2p, l3p = l0, l1, l2, l3
        l0 = gamma * l0p + (1.0 - gamma) * v[i]
        l1 = -gamma * l0 + l0p + gamma * l1p
        l2 = -gamma * l1 + l1p + gamma * l2p
        l3 = -gamma * l2 + l2p + gamma * l3p
        cu = max(l0 - l1, 0.0) + max(l1 - l2, 0.0) + max(l2 - l3, 0.0)
        cd = max(l1 - l0, 0.0) + max(l2 - l1, 0.0) + max(l3 - l2, 0.0)
        result[i] = (cu / (cu + cd)) if (cu + cd > 0) else 0.5
    return pd.Series(result * 2.0 - 1.0, index=series.index)


def compute_rag_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Kiszámítja a 18 RAG strukturális feature-t szigorú shift(1) zéró lookahead-del.
    """
    df = df.copy()
    c = df["Close"]
    h = df["High"]
    l = df["Low"]
    o = df["Open"]
    v = df.get("Volume", df.get("Num_Ticks", df.get("Total_Dollar_Value", pd.Series(1.0, index=df.index)))).astype(float)

    returns = c.pct_change().fillna(0.0)

    # ATR(14)
    tr = np.maximum(h - l, np.maximum(np.abs(h - c.shift(1)), np.abs(l - c.shift(1))))
    atr = tr.rolling(14, min_periods=1).mean().fillna(0.20)
    atr_safe = atr.replace(0, np.nan).fillna(0.20)

    feat = pd.DataFrame(index=df.index)

    # 1. Irány és Momentum
    feat["laguerre_rsi_dir"] = laguerre_rsi(c, gamma=0.8)

    # Folytonos CUSUM
    vol_ewm = returns.ewm(span=20).std().fillna(0.001)
    s_pos = 0.0; s_neg = 0.0
    cusum_cont = np.zeros(len(df))
    for i in range(1, len(df)):
        thr = vol_ewm.iloc[i] if not np.isnan(vol_ewm.iloc[i]) else 0.001
        ret_i = returns.iloc[i]
        s_pos = max(0.0, s_pos + ret_i - thr)
        s_neg = min(0.0, s_neg + ret_i + thr)
        cusum_cont[i] = s_pos + s_neg
    feat["df_curve_cont"] = pd.Series(cusum_cont, index=df.index)

    feat["vol_adj_mom"] = (c.pct_change(10) / (vol_ewm + 1e-7)).fillna(0.0)
    feat["mom_persist_15"] = (returns > 0).rolling(15, min_periods=1).mean().fillna(0.5)
    feat["ret_3"] = c.pct_change(3).fillna(0.0)
    feat["ret_10"] = c.pct_change(10).fillna(0.0)

    # 2. Order Flow és Volumen
    close_pos = ((c - l) / (h - l + 1e-7)).clip(0.0, 1.0)
    feat["flow_delta"] = v * (close_pos - 0.5) * 2.0
    feat["delta_force_14"] = feat["flow_delta"].rolling(14, min_periods=1).sum().fillna(0.0)
    
    obv_sign = np.sign(returns).fillna(0.0)
    obv = (v * obv_sign).cumsum()
    feat["obv_slope_14"] = (obv.diff(14) / (atr_safe * v.rolling(14).mean() + 1e-7)).fillna(0.0)
    feat["vol_ma_ratio"] = (v / (v.rolling(20, min_periods=1).mean() + 1e-7)).fillna(1.0)

    # 3. Volatilitás, Mikrostruktúra & Rezsim
    log_hl = np.log(np.maximum(h, 1e-5) / np.maximum(l, 1e-5))
    log_co = np.log(np.maximum(c, 1e-5) / np.maximum(o, 1e-5))
    gk_var = 0.5 * (log_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (log_co ** 2)
    feat["garman_klass_vol"] = np.sqrt(np.maximum(0.0, gk_var.rolling(14, min_periods=1).mean())).fillna(0.001)

    var_1 = returns.rolling(20, min_periods=5).var().fillna(1e-7)
    var_4 = c.pct_change(4).rolling(20, min_periods=5).var().fillna(1e-7)
    feat["variance_ratio_1_4"] = (var_4 / (4.0 * var_1 + 1e-7)).clip(0.0, 5.0).fillna(1.0)

    roll_cov = returns.rolling(20, min_periods=5).cov(returns.shift(1)).fillna(0.0)
    feat["roll_spread"] = (2.0 * np.sqrt(np.maximum(0.0, -roll_cov))).fillna(0.0)
    feat["atr_pct"] = (atr / c).fillna(0.001)

    # 4. Strukturális Szintek (ICT & POC)
    fvg_bull = ((l > h.shift(1)) & ((l - h.shift(1)) >= atr * 0.3)).astype(float)
    fvg_bear = ((h < l.shift(1)) & ((l.shift(1) - h) >= atr * 0.3)).astype(float)
    feat["fvg_size_atr"] = ((fvg_bull * (l - h.shift(1)) - fvg_bear * (l.shift(1) - h)) / atr_safe).rolling(5, min_periods=1).mean().fillna(0.0)

    # Order Block
    prev_bear = (c.shift(1) < o.shift(1))
    curr_bull = (c > o)
    curr_body = (c - o).abs()
    ob_bull = (prev_bear & curr_bull & (curr_body > atr * 0.8)).astype(float)

    prev_bull = (c.shift(1) > o.shift(1))
    curr_bear = (c < o)
    ob_bear = (prev_bull & curr_bear & (curr_body > atr * 0.8)).astype(float)
    feat["ob_signal"] = (ob_bull - ob_bear).rolling(5, min_periods=1).mean().fillna(0.0)

    # Liquidity Sweep
    swing_high = (h.shift(1) > h.shift(2)) & (h.shift(1) > h)
    swing_low = (l.shift(1) < l.shift(2)) & (l.shift(1) < l)
    sweep_high = (h > h.shift(1)) & (c < h.shift(1))  # Bearish sweep
    sweep_low = (l < l.shift(1)) & (c > l.shift(1))   # Bullish sweep
    feat["liq_sweep"] = (sweep_low.astype(float) - sweep_high.astype(float)).fillna(0.0)

    # Volume Profile POC (Rolling 20 VWAP)
    vol_sum = v.rolling(20, min_periods=1).sum()
    cv_sum = (c * v).rolling(20, min_periods=1).sum()
    vwap = np.where(vol_sum > 0, cv_sum / vol_sum, c)
    feat["poc_dist"] = ((c - vwap) / atr_safe).clip(-5.0, 5.0).fillna(0.0)

    # =========================================================================
    # SZIGORÚ ANTI-LOOKAHEAD: SHIFT(1) MINDEN FEATURE-RE!
    # Csak a bar[t-1]-ig lezárt adatokból kalkulálunk!
    # =========================================================================
    feat = feat.shift(1).fillna(0.0)

    for col in RAG_FEATURE_NAMES:
        feat[col] = feat[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return feat[RAG_FEATURE_NAMES]


def generate_asymmetric_labels(
    df: pd.DataFrame, pt_mult: float = 1.5, sl_mult: float = 1.0, max_bars: int = 15
) -> np.ndarray:
    """
    Aszimmetrikus Triple Barrier Címkézés (AFML Ch.3 nyomán):
    PT = 1.5 * ATR, SL = 1.0 * ATR (1.5:1 Risk-Reward)
    
    1: Sikeres Long (eléri a PT-t az SL előtt a max_bars horizonton belül)
    2: Sikeres Short (eléri a PT-t az SL előtt a max_bars horizonton belül)
    0: Hold / Zaj / Timeout
    """
    close = df["Close"].values
    high = df["High"].values
    low = df["Low"].values
    
    tr = np.maximum(high - low, np.maximum(np.abs(high - np.roll(close, 1)), np.abs(low - np.roll(close, 1))))
    tr[0] = high[0] - low[0]
    atr = pd.Series(tr).rolling(14, min_periods=1).mean().fillna(0.20).values

    n = len(close)
    labels = np.zeros(n, dtype=np.int64)

    for i in range(n - max_bars):
        entry = close[i]
        a = max(atr[i], 0.20)

        long_pt = entry + pt_mult * a
        long_sl = entry - sl_mult * a

        short_pt = entry - pt_mult * a
        short_sl = entry + sl_mult * a

        # 1. Long vizsgálat
        long_hit = 0  # +1: PT nyert, -1: SL vesztett
        for f in range(1, max_bars + 1):
            h_f = high[i + f]
            l_f = low[i + f]
            if h_f >= long_pt and l_f <= long_sl:
                long_hit = -1; break
            if h_f >= long_pt:
                long_hit = 1; break
            if l_f <= long_sl:
                long_hit = -1; break

        # 2. Short vizsgálat
        short_hit = 0  # +1: PT nyert, -1: SL vesztett
        for f in range(1, max_bars + 1):
            h_f = high[i + f]
            l_f = low[i + f]
            if l_f <= short_pt and h_f >= short_sl:
                short_hit = -1; break
            if l_f <= short_pt:
                short_hit = 1; break
            if h_f >= short_sl:
                short_hit = -1; break

        if long_hit == 1 and short_hit != 1:
            labels[i] = 1  # Tiszta aszimmetrikus Long lehetőség
        elif short_hit == 1 and long_hit != 1:
            labels[i] = 2  # Tiszta aszimmetrikus Short lehetőség
        else:
            labels[i] = 0  # Zaj / Timeout / Egyik sem érte el

    return labels


if __name__ == "__main__":
    test_df = pd.read_csv("/data/dev/projects/z-ai-copilot/Master_csv/processed/bars_2m_full.csv", nrows=1000)
    feats = compute_rag_features(test_df)
    labels = generate_asymmetric_labels(test_df, pt_mult=1.5, sl_mult=1.0, max_bars=15)
    print("✅ RAG Feature Pipeline sikeresen tesztelve!")
    print(f"Features shape: {feats.shape}")
    print(f"Labels eloszlás: Long={(labels==1).sum()}, Short={(labels==2).sum()}, Hold={(labels==0).sum()}")
