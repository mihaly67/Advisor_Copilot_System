#!/usr/bin/env python3
"""
chart_predictor_features.py
===========================
100% kauzális (jövő-szivárgás mentes) csartelemző feature-kinyerő a LightGBM (fa)
és PyTorch GPU (NN) skalp-prediktorhoz (1m–3m horizont).

Kinyert jellemzőcsoportok:
1. SMC Struktúra & Likviditás: kauzális Swing High/Low, BOS, CHoCH, SSL/BSL Sweep
2. Order Blockok (OB) & Fair Value Gapek (FVG): aktív, nem mitigált zónák távolsága
3. Fibonacci & OTE Golden Pocket (0.618–0.705) + Prémium/Diszkont (60m & 240m)
4. Mikro-Skalp Ármozgás & Volatilitás: ATR-normalizált hozamok, gyertya-kanócok, RSI, Killzone
"""

from typing import List, Tuple
import numpy as np
import pandas as pd


FEATURE_COLS: List[str] = [
    # 1. SMC Struktúra & BOS/CHoCH
    "smc_struct_bias",
    "bos_bull_decay",
    "bos_bear_decay",
    "choch_bull_decay",
    "choch_bear_decay",
    # 2. Likviditási Sweep-ek & Sáv-távolságok
    "ssl_sweep_20",
    "bsl_sweep_20",
    "ssl_sweep_decay",
    "bsl_sweep_decay",
    "ssl_sweep_60",
    "bsl_sweep_60",
    "dist_hi20_atr",
    "dist_lo20_atr",
    "dist_hi60_atr",
    "dist_lo60_atr",
    # 3. Order Blockok & Fair Value Gapek
    "in_bull_ob",
    "in_bear_ob",
    "dist_bull_ob_atr",
    "dist_bear_ob_atr",
    "in_bull_fvg",
    "in_bear_fvg",
    "dist_bull_fvg_atr",
    "dist_bear_fvg_atr",
    "fvg_imbalance",
    # 4. Fibonacci, Equilibrium & OTE
    "fibo_pos_60",
    "fibo_pos_240",
    "dist_eq60_atr",
    "in_ote_bull_60",
    "in_ote_bear_60",
    # 5. Mikro-skalp Momentum, Gyertya-elutasítás & Volatilitás
    "ret_1m_atr",
    "ret_2m_atr",
    "ret_3m_atr",
    "ret_5m_atr",
    "ret_15m_atr",
    "ema_diff_9_21_atr",
    "ema_diff_15_60_atr",
    "atr_bps",
    "atr_ratio_14_60",
    "body_ratio",
    "upper_wick_ratio",
    "lower_wick_ratio",
    "rsi_7_norm",
    "rsi_14_norm",
    # 6. Idő & Killzone kontextus
    "in_killzone",
    "hour_sin",
    "hour_cos",
    # 7. ICT Knowledge Library Bővítések (MT, RB, VI, BPR, Macro/SB, TDO, 2022 Model)
    "dist_bull_ob_mt_atr",
    "dist_bear_ob_mt_atr",
    "in_bull_rb",
    "in_bear_rb",
    "dist_bull_rb_atr",
    "dist_bear_rb_atr",
    "in_bull_vi",
    "in_bear_vi",
    "vi_imbalance",
    "in_bpr",
    "dist_bpr_atr",
    "in_ict_macro",
    "in_silver_bullet",
    "dist_tdo_atr",
    "ict_2022_bull",
    "ict_2022_bear",
    # 8. H1 Multi-Timeframe (MTF) Kauzális Kontextus (xaubot-ai minta)
    "h1_ema_diff_atr",
    "h1_rsi_norm",
    "h1_fibo_pos",
    "h1_smc_bias",
]


def _compute_rsi(close: pd.Series, period: int) -> np.ndarray:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False).mean()
    rs = gain / (loss + 1e-12)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return ((rsi - 50.0) / 50.0).fillna(0.0).values.astype(np.float32)


def _compute_causal_smc_state(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    atr: np.ndarray,
    swing_len: int = 3,
) -> dict:
    """
    Szigorúan kauzális (csak <= t bárokat használó) SMC állapotgép:
    - Pivot High/Low megerősítése kizárólag `swing_len` bár késleltetéssel (t - swing_len)
    - BOS / CHoCH események és strukturális bias
    - Aktív (nem mitigált) Bullish/Bearish Order Blockok és FVG-k nyilvántartása
    """
    n = len(c)
    k = swing_len
    win = 2 * k + 1

    s_h = pd.Series(h)
    s_l = pd.Series(l)
    # A t-k indexű csúcs/völgy kizárólag t-kor válik ismertté!
    roll_max = s_h.rolling(win, min_periods=win).max().values
    roll_min = s_l.rolling(win, min_periods=win).min().values

    is_piv_hi = np.zeros(n, dtype=bool)
    is_piv_lo = np.zeros(n, dtype=bool)
    if n > win:
        is_piv_hi[win - 1 :] = h[k : n - k] >= roll_max[win - 1 :]
        is_piv_lo[win - 1 :] = l[k : n - k] <= roll_min[win - 1 :]

    struct_bias = np.zeros(n, dtype=np.float32)
    bos_bull_decay = np.zeros(n, dtype=np.float32)
    bos_bear_decay = np.zeros(n, dtype=np.float32)
    choch_bull_decay = np.zeros(n, dtype=np.float32)
    choch_bear_decay = np.zeros(n, dtype=np.float32)

    in_bull_ob = np.zeros(n, dtype=np.float32)
    in_bear_ob = np.zeros(n, dtype=np.float32)
    dist_bull_ob_atr = np.full(n, 5.0, dtype=np.float32)
    dist_bear_ob_atr = np.full(n, 5.0, dtype=np.float32)

    in_bull_fvg = np.zeros(n, dtype=np.float32)
    in_bear_fvg = np.zeros(n, dtype=np.float32)
    dist_bull_fvg_atr = np.full(n, 5.0, dtype=np.float32)
    dist_bear_fvg_atr = np.full(n, 5.0, dtype=np.float32)
    fvg_imbalance = np.zeros(n, dtype=np.float32)

    # Új ICT jellemzők: OB Mean Threshold, Rejection Block, Volume Imbalance, BPR
    dist_bull_ob_mt_atr = np.full(n, 5.0, dtype=np.float32)
    dist_bear_ob_mt_atr = np.full(n, 5.0, dtype=np.float32)
    in_bull_rb = np.zeros(n, dtype=np.float32)
    in_bear_rb = np.zeros(n, dtype=np.float32)
    dist_bull_rb_atr = np.full(n, 5.0, dtype=np.float32)
    dist_bear_rb_atr = np.full(n, 5.0, dtype=np.float32)
    in_bull_vi = np.zeros(n, dtype=np.float32)
    in_bear_vi = np.zeros(n, dtype=np.float32)
    vi_imbalance = np.zeros(n, dtype=np.float32)
    in_bpr = np.zeros(n, dtype=np.float32)
    dist_bpr_atr = np.full(n, 5.0, dtype=np.float32)

    last_sh = h[0]
    last_sl = l[0]
    sh_broken = False
    sl_broken = False
    cur_bias = 1  # +1 bull, -1 bear

    last_bos_bull = -999
    last_bos_bear = -999
    last_choch_bull = -999
    last_choch_bear = -999

    # Aktív zónák: OB -> (bottom, top, born_idx, mt) | FVG -> (bottom, top, born_idx)
    bull_obs: List[Tuple[float, float, int, float]] = []
    bear_obs: List[Tuple[float, float, int, float]] = []
    bull_fvgs: List[Tuple[float, float, int]] = []
    bear_fvgs: List[Tuple[float, float, int]] = []
    bull_rbs: List[Tuple[float, float, int]] = []  # (rb_body_edge, wick_tip, born_idx)
    bear_rbs: List[Tuple[float, float, int]] = []
    bull_vis: List[Tuple[float, float, int]] = []  # (vi_bot, vi_top, born_idx)
    bear_vis: List[Tuple[float, float, int]] = []

    decay_tau = 15.0

    for t in range(n):
        px_c = c[t]
        px_o = o[t]
        px_h = h[t]
        px_l = l[t]
        cur_atr = max(atr[t], 1e-8)

        # 1. Új kauzális swing pivot rögzítése (t - k gyertya most vált megerősítetté)
        if is_piv_hi[t]:
            last_sh = h[t - k]
            sh_broken = False
            po, ph, pc = o[t - k], h[t - k], c[t - k]
            u_wick = ph - max(po, pc)
            if u_wick >= max(0.35 * cur_atr, 1.3 * abs(pc - po)):
                bear_rbs.append((float(max(po, pc)), float(ph), t))
                if len(bear_rbs) > 4:
                    bear_rbs.pop(0)
        if is_piv_lo[t]:
            last_sl = l[t - k]
            sl_broken = False
            po, pl, pc = o[t - k], l[t - k], c[t - k]
            l_wick = min(po, pc) - pl
            if l_wick >= max(0.35 * cur_atr, 1.3 * abs(pc - po)):
                bull_rbs.append((float(min(po, pc)), float(pl), t))
                if len(bull_rbs) > 4:
                    bull_rbs.pop(0)

        # 2. BOS / CHoCH detektálás
        if not sh_broken and px_c > last_sh and t > 0:
            sh_broken = True
            if cur_bias == -1:
                last_choch_bull = t
            else:
                last_bos_bull = t
            cur_bias = 1
            # Utolsó medve gyertya keresése Bullish OB-hoz (+ Mean Threshold: test közepe!)
            for j in range(t - 1, max(-1, t - 12), -1):
                if c[j] < o[j]:
                    mt_val = 0.5 * (float(o[j]) + float(c[j]))
                    bull_obs.append((float(l[j]), float(h[j]), t, mt_val))
                    if len(bull_obs) > 6:
                        bull_obs.pop(0)
                    break

        if not sl_broken and px_c < last_sl and t > 0:
            sl_broken = True
            if cur_bias == 1:
                last_choch_bear = t
            else:
                last_bos_bear = t
            cur_bias = -1
            # Utolsó bika gyertya keresése Bearish OB-hoz (+ Mean Threshold: test közepe!)
            for j in range(t - 1, max(-1, t - 12), -1):
                if c[j] > o[j]:
                    mt_val = 0.5 * (float(o[j]) + float(c[j]))
                    bear_obs.append((float(l[j]), float(h[j]), t, mt_val))
                    if len(bear_obs) > 6:
                        bear_obs.pop(0)
                    break

        # 3. FVG & Volume Imbalance (VI) detektálás
        if t >= 2:
            if px_l > h[t - 2] and c[t - 1] > o[t - 1] and (px_l - h[t - 2]) > 0.1 * cur_atr:
                bull_fvgs.append((float(h[t - 2]), float(px_l), t))
                if len(bull_fvgs) > 8:
                    bull_fvgs.pop(0)
            if px_h < l[t - 2] and c[t - 1] < o[t - 1] and (l[t - 2] - px_h) > 0.1 * cur_atr:
                bear_fvgs.append((float(px_h), float(l[t - 2]), t))
                if len(bear_fvgs) > 8:
                    bear_fvgs.pop(0)

        if t >= 1:
            vi_gap = px_o - c[t - 1]
            if vi_gap >= 0.08 * cur_atr:
                bull_vis.append((float(c[t - 1]), float(px_o), t))
                if len(bull_vis) > 6:
                    bull_vis.pop(0)
            elif -vi_gap >= 0.08 * cur_atr:
                bear_vis.append((float(px_o), float(c[t - 1]), t))
                if len(bear_vis) > 6:
                    bear_vis.pop(0)

        # 4. Zónák mitigációja és legközelebbi zónák mérése
        if bull_obs:
            bull_obs = [(lo, hi, bi, mt) for (lo, hi, bi, mt) in bull_obs if px_c >= lo and (t - bi) <= 120]
            if bull_obs:
                best_d = 5.0
                best_mt_d = 5.0
                for lo, hi, _, mt in bull_obs:
                    if lo <= px_c <= hi or (px_l <= hi and px_c >= lo):
                        in_bull_ob[t] = 1.0
                    mid = 0.5 * (lo + hi)
                    d = abs(px_c - mid) / cur_atr
                    d_mt = np.clip((px_c - mt) / cur_atr, -5.0, 5.0)
                    if d < best_d:
                        best_d = d
                        best_mt_d = d_mt
                dist_bull_ob_atr[t] = min(best_d, 5.0)
                dist_bull_ob_mt_atr[t] = best_mt_d

        if bear_obs:
            bear_obs = [(lo, hi, bi, mt) for (lo, hi, bi, mt) in bear_obs if px_c <= hi and (t - bi) <= 120]
            if bear_obs:
                best_d = 5.0
                best_mt_d = 5.0
                for lo, hi, _, mt in bear_obs:
                    if lo <= px_c <= hi or (px_h >= lo and px_c <= hi):
                        in_bear_ob[t] = 1.0
                    mid = 0.5 * (lo + hi)
                    d = abs(mid - px_c) / cur_atr
                    d_mt = np.clip((mt - px_c) / cur_atr, -5.0, 5.0)
                    if d < best_d:
                        best_d = d
                        best_mt_d = d_mt
                dist_bear_ob_atr[t] = min(best_d, 5.0)
                dist_bear_ob_mt_atr[t] = best_mt_d

        if bull_rbs:
            bull_rbs = [(rb, wt, bi) for (rb, wt, bi) in bull_rbs if px_c >= wt and (t - bi) <= 90]
            if bull_rbs:
                best_d = 5.0
                for rb, wt, _ in bull_rbs:
                    if wt <= px_l <= rb and px_c >= wt:
                        in_bull_rb[t] = 1.0
                    d = abs(px_c - rb) / cur_atr
                    if d < best_d:
                        best_d = d
                dist_bull_rb_atr[t] = min(best_d, 5.0)

        if bear_rbs:
            bear_rbs = [(rb, wt, bi) for (rb, wt, bi) in bear_rbs if px_c <= wt and (t - bi) <= 90]
            if bear_rbs:
                best_d = 5.0
                for rb, wt, _ in bear_rbs:
                    if rb <= px_h <= wt and px_c <= wt:
                        in_bear_rb[t] = 1.0
                    d = abs(rb - px_c) / cur_atr
                    if d < best_d:
                        best_d = d
                dist_bear_rb_atr[t] = min(best_d, 5.0)

        if bull_vis:
            b_lo_c = min(px_o, px_c)
            bull_vis = [(lo, hi, bi) for (lo, hi, bi) in bull_vis if b_lo_c > lo and (t - bi) <= 40]
            for lo, hi, _ in bull_vis:
                if lo <= px_c <= hi or (px_l <= hi and px_c >= lo):
                    in_bull_vi[t] = 1.0
                    break

        if bear_vis:
            b_hi_c = max(px_o, px_c)
            bear_vis = [(lo, hi, bi) for (lo, hi, bi) in bear_vis if b_hi_c < hi and (t - bi) <= 40]
            for lo, hi, _ in bear_vis:
                if lo <= px_c <= hi or (px_h >= lo and px_c <= hi):
                    in_bear_vi[t] = 1.0
                    break

        vi_imbalance[t] = float(len(bull_vis) - len(bear_vis))

        if bull_fvgs:
            bull_fvgs = [(lo, hi, bi) for (lo, hi, bi) in bull_fvgs if px_l > lo and (t - bi) <= 60]
            if bull_fvgs:
                best_d = 5.0
                for lo, hi, _ in bull_fvgs:
                    if lo <= px_c <= hi or (px_l <= hi and px_c >= lo):
                        in_bull_fvg[t] = 1.0
                    mid = 0.5 * (lo + hi)
                    d = abs(px_c - mid) / cur_atr
                    if d < best_d:
                        best_d = d
                dist_bull_fvg_atr[t] = min(best_d, 5.0)

        if bear_fvgs:
            bear_fvgs = [(lo, hi, bi) for (lo, hi, bi) in bear_fvgs if px_h < hi and (t - bi) <= 60]
            if bear_fvgs:
                best_d = 5.0
                for lo, hi, _ in bear_fvgs:
                    if lo <= px_c <= hi or (px_h >= lo and px_c <= hi):
                        in_bear_fvg[t] = 1.0
                    mid = 0.5 * (lo + hi)
                    d = abs(mid - px_c) / cur_atr
                    if d < best_d:
                        best_d = d
                dist_bear_fvg_atr[t] = min(best_d, 5.0)

        if bull_fvgs and bear_fvgs:
            best_bpr_d = 5.0
            for b_lo, b_hi, _ in bull_fvgs:
                for s_lo, s_hi, _ in bear_fvgs:
                    ov_lo = max(b_lo, s_lo)
                    ov_hi = min(b_hi, s_hi)
                    if ov_hi > ov_lo:
                        if ov_lo <= px_c <= ov_hi:
                            in_bpr[t] = 1.0
                        d_bpr = abs(px_c - 0.5 * (ov_lo + ov_hi)) / cur_atr
                        if d_bpr < best_bpr_d:
                            best_bpr_d = d_bpr
            dist_bpr_atr[t] = min(best_bpr_d, 5.0)

        fvg_imbalance[t] = float(len(bull_fvgs) - len(bear_fvgs))
        struct_bias[t] = float(cur_bias)
        bos_bull_decay[t] = np.exp(-(t - last_bos_bull) / decay_tau) if last_bos_bull >= 0 else 0.0
        bos_bear_decay[t] = np.exp(-(t - last_bos_bear) / decay_tau) if last_bos_bear >= 0 else 0.0
        choch_bull_decay[t] = np.exp(-(t - last_choch_bull) / decay_tau) if last_choch_bull >= 0 else 0.0
        choch_bear_decay[t] = np.exp(-(t - last_choch_bear) / decay_tau) if last_choch_bear >= 0 else 0.0

    return {
        "smc_struct_bias": struct_bias,
        "bos_bull_decay": bos_bull_decay,
        "bos_bear_decay": bos_bear_decay,
        "choch_bull_decay": choch_bull_decay,
        "choch_bear_decay": choch_bear_decay,
        "in_bull_ob": in_bull_ob,
        "in_bear_ob": in_bear_ob,
        "dist_bull_ob_atr": dist_bull_ob_atr,
        "dist_bear_ob_atr": dist_bear_ob_atr,
        "in_bull_fvg": in_bull_fvg,
        "in_bear_fvg": in_bear_fvg,
        "dist_bull_fvg_atr": dist_bull_fvg_atr,
        "dist_bear_fvg_atr": dist_bear_fvg_atr,
        "fvg_imbalance": fvg_imbalance,
        "dist_bull_ob_mt_atr": dist_bull_ob_mt_atr,
        "dist_bear_ob_mt_atr": dist_bear_ob_mt_atr,
        "in_bull_rb": in_bull_rb,
        "in_bear_rb": in_bear_rb,
        "dist_bull_rb_atr": dist_bull_rb_atr,
        "dist_bear_rb_atr": dist_bear_rb_atr,
        "in_bull_vi": in_bull_vi,
        "in_bear_vi": in_bear_vi,
        "vi_imbalance": vi_imbalance,
        "in_bpr": in_bpr,
        "dist_bpr_atr": dist_bpr_atr,
    }


def extract_chart_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    M1 OHLC(V) DataFrame-ből kinyeri a 46 dimenziós kauzális csartelemző feature mátrixot.
    Elvárt oszlopok (kis- vagy nagybetűs): Timestamp (vagy time), Open, High, Low, Close.
    """
    d = pd.DataFrame(index=df.index)
    cols_lower = {col.lower(): col for col in df.columns}
    o = df[cols_lower["open"]].values.astype(np.float64)
    h = df[cols_lower["high"]].values.astype(np.float64)
    l = df[cols_lower["low"]].values.astype(np.float64)
    c = df[cols_lower["close"]].values.astype(np.float64)

    ts_col = cols_lower.get("timestamp") or cols_lower.get("time") or cols_lower.get("datetime")
    if ts_col is not None:
        dt = pd.to_datetime(df[ts_col])
    elif isinstance(df.index, pd.DatetimeIndex):
        dt = df.index.to_series()
    else:
        dt = pd.Series(pd.date_range("2026-01-01", periods=len(df), freq="1min"))

    s_h = pd.Series(h)
    s_l = pd.Series(l)
    s_c = pd.Series(c)

    # Kauzális ATR(14) és ATR(60)
    prev_c = s_c.shift(1).bfill()
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c.values), np.abs(l - prev_c.values)))
    atr_14 = pd.Series(tr).ewm(alpha=1.0 / 14.0, adjust=False).mean().values
    atr_60 = pd.Series(tr).ewm(alpha=1.0 / 60.0, adjust=False).mean().values
    atr_safe = np.maximum(atr_14, np.maximum(c * 1e-5, 1e-8))

    # 1. Kauzális SMC állapotgép (BOS, CHoCH, OB, FVG)
    smc_state = _compute_causal_smc_state(o, h, l, c, atr_safe, swing_len=3)
    for k, v in smc_state.items():
        d[k] = v

    # 2. Likviditási Sweep-ek (20m és 60m)
    prev_hi20 = s_h.shift(1).rolling(20, min_periods=5).max().bfill().values
    prev_lo20 = s_l.shift(1).rolling(20, min_periods=5).min().bfill().values
    prev_hi60 = s_h.shift(1).rolling(60, min_periods=10).max().bfill().values
    prev_lo60 = s_l.shift(1).rolling(60, min_periods=10).min().bfill().values

    ssl20 = ((l < prev_lo20) & (c > prev_lo20)).astype(np.float32)
    bsl20 = ((h > prev_hi20) & (c < prev_hi20)).astype(np.float32)
    ssl60 = ((l < prev_lo60) & (c > prev_lo60)).astype(np.float32)
    bsl60 = ((h > prev_hi60) & (c < prev_hi60)).astype(np.float32)

    d["ssl_sweep_20"] = ssl20
    d["bsl_sweep_20"] = bsl20
    d["ssl_sweep_decay"] = pd.Series(ssl20).ewm(halflife=3.0, adjust=False).mean().values.astype(np.float32)
    d["bsl_sweep_decay"] = pd.Series(bsl20).ewm(halflife=3.0, adjust=False).mean().values.astype(np.float32)
    d["ssl_sweep_60"] = ssl60
    d["bsl_sweep_60"] = bsl60

    d["dist_hi20_atr"] = np.clip((prev_hi20 - c) / atr_safe, -5.0, 10.0).astype(np.float32)
    d["dist_lo20_atr"] = np.clip((c - prev_lo20) / atr_safe, -5.0, 10.0).astype(np.float32)
    d["dist_hi60_atr"] = np.clip((prev_hi60 - c) / atr_safe, -5.0, 15.0).astype(np.float32)
    d["dist_lo60_atr"] = np.clip((c - prev_lo60) / atr_safe, -5.0, 15.0).astype(np.float32)

    # 3. Fibonacci, Equilibrium & OTE Golden Pocket (60m és 240m)
    roll_hi60 = s_h.rolling(60, min_periods=5).max().bfill().values
    roll_lo60 = s_l.rolling(60, min_periods=5).min().bfill().values
    rng60 = np.maximum(roll_hi60 - roll_lo60, atr_safe * 0.5)
    eq60 = 0.5 * (roll_hi60 + roll_lo60)
    fibo_pos_60 = np.clip((c - roll_lo60) / rng60, 0.0, 1.0)

    roll_hi240 = s_h.rolling(240, min_periods=10).max().bfill().values
    roll_lo240 = s_l.rolling(240, min_periods=10).min().bfill().values
    rng240 = np.maximum(roll_hi240 - roll_lo240, atr_safe * 0.5)
    fibo_pos_240 = np.clip((c - roll_lo240) / rng240, 0.0, 1.0)

    d["fibo_pos_60"] = fibo_pos_60.astype(np.float32)
    d["fibo_pos_240"] = fibo_pos_240.astype(np.float32)
    d["dist_eq60_atr"] = np.clip((c - eq60) / atr_safe, -8.0, 8.0).astype(np.float32)

    bias_arr = smc_state["smc_struct_bias"]
    # Bullish trendben a 61.8%-70.5% visszahúzódás a sáv aljától 0.295..0.382-nél van
    d["in_ote_bull_60"] = ((bias_arr > 0) & (fibo_pos_60 >= 0.295) & (fibo_pos_60 <= 0.382)).astype(np.float32)
    # Bearish trendben a 61.8%-70.5% visszahúzódás a sáv aljától 0.618..0.705-nél van
    d["in_ote_bear_60"] = ((bias_arr < 0) & (fibo_pos_60 >= 0.618) & (fibo_pos_60 <= 0.705)).astype(np.float32)

    # 4. Mikro-skalp momentum & gyertya-elutasítás
    for k in (1, 2, 3, 5, 15):
        d[f"ret_{k}m_atr"] = np.clip((s_c - s_c.shift(k)).fillna(0.0).values / atr_safe, -6.0, 6.0).astype(np.float32)

    ema9 = s_c.ewm(span=9, adjust=False).mean().values
    ema21 = s_c.ewm(span=21, adjust=False).mean().values
    ema15 = s_c.ewm(span=15, adjust=False).mean().values
    ema60 = s_c.ewm(span=60, adjust=False).mean().values
    d["ema_diff_9_21_atr"] = np.clip((ema9 - ema21) / atr_safe, -5.0, 5.0).astype(np.float32)
    d["ema_diff_15_60_atr"] = np.clip((ema15 - ema60) / atr_safe, -6.0, 6.0).astype(np.float32)

    d["atr_bps"] = np.clip((atr_safe / np.maximum(c, 1e-8)) * 10000.0, 0.1, 200.0).astype(np.float32)
    d["atr_ratio_14_60"] = np.clip(atr_safe / np.maximum(atr_60, 1e-8), 0.2, 4.0).astype(np.float32)

    bar_rng = np.maximum(h - l, 1e-8)
    d["body_ratio"] = np.clip((c - o) / bar_rng, -1.0, 1.0).astype(np.float32)
    d["upper_wick_ratio"] = np.clip((h - np.maximum(o, c)) / bar_rng, 0.0, 1.0).astype(np.float32)
    d["lower_wick_ratio"] = np.clip((np.minimum(o, c) - l) / bar_rng, 0.0, 1.0).astype(np.float32)

    d["rsi_7_norm"] = _compute_rsi(s_c, 7)
    d["rsi_14_norm"] = _compute_rsi(s_c, 14)

    # 5. Idő & Killzone kontextus
    hhmm = dt.dt.hour * 60 + dt.dt.minute
    in_kz = (
        ((hhmm >= 8 * 60) & (hhmm < 11 * 60))
        | ((hhmm >= 13 * 60) & (hhmm < 17 * 60))
        | ((hhmm >= 19 * 60 + 30) & (hhmm < 22 * 60))
    ).values.astype(np.float32)
    d["in_killzone"] = in_kz
    hour_frac = (dt.dt.hour + dt.dt.minute / 60.0).values
    d["hour_sin"] = np.sin(2.0 * np.pi * hour_frac / 24.0).astype(np.float32)
    d["hour_cos"] = np.cos(2.0 * np.pi * hour_frac / 24.0).astype(np.float32)

    # 6. ICT Macro Windows, Silver Bullet, True Day Open (00:00 NY = 06:00 CET) & 2022 Model
    ny_dt = dt - pd.Timedelta(hours=6)
    ny_hhmm = (ny_dt.dt.hour * 60 + ny_dt.dt.minute).values
    in_macro = (
        ((ny_hhmm >= 50) & (ny_hhmm < 70))
        | ((ny_hhmm >= 170) & (ny_hhmm < 190))
        | ((ny_hhmm >= 590) & (ny_hhmm < 610))
        | ((ny_hhmm >= 830) & (ny_hhmm < 850))
        | ((ny_hhmm >= 890) & (ny_hhmm < 910))
    ).astype(np.float32)
    in_sb = (
        ((ny_hhmm >= 180) & (ny_hhmm < 240))
        | ((ny_hhmm >= 600) & (ny_hhmm < 660))
        | ((ny_hhmm >= 840) & (ny_hhmm < 900))
    ).astype(np.float32)
    d["in_ict_macro"] = in_macro
    d["in_silver_bullet"] = in_sb

    # True Day Open (00:00 NY) kauzális csoportosítással
    ny_dates = ny_dt.dt.date
    tdo_series = pd.Series(o, index=df.index).groupby(ny_dates).transform("first").values
    d["dist_tdo_atr"] = np.clip((c - tdo_series) / atr_safe, -10.0, 10.0).astype(np.float32)

    # ICT 2022 Model (Sweep + BOS/CHoCH + FVG szinergia)
    d["ict_2022_bull"] = (
        (d["ssl_sweep_decay"] > 0.25)
        & ((d["bos_bull_decay"] > 0.25) | (d["choch_bull_decay"] > 0.25))
        & (d["dist_bull_fvg_atr"] < 2.0)
    ).astype(np.float32)
    d["ict_2022_bear"] = (
        (d["bsl_sweep_decay"] > 0.25)
        & ((d["bos_bear_decay"] > 0.25) | (d["choch_bear_decay"] > 0.25))
        & (d["dist_bear_fvg_atr"] < 2.0)
    ).astype(np.float32)

    # 7. H1 MTF Kauzális Kontextus (időbélyeg-alapú 1h resample, 1 lezárt H1 bárral eltolva -> 0 szivárgás!)
    try:
        df_h1_src = pd.DataFrame({"open": o, "high": h, "low": l, "close": c}, index=pd.DatetimeIndex(dt))
        h1_ohlc = df_h1_src.resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        if len(h1_ohlc) >= 10:
            h1_c = h1_ohlc["close"]
            h1_ema10 = h1_c.ewm(span=10, adjust=False).mean()
            h1_ema30 = h1_c.ewm(span=30, adjust=False).mean()
            h1_tr = np.maximum(
                h1_ohlc["high"] - h1_ohlc["low"],
                np.maximum(
                    np.abs(h1_ohlc["high"] - h1_c.shift(1).bfill()),
                    np.abs(h1_ohlc["low"] - h1_c.shift(1).bfill()),
                ),
            )
            h1_atr = h1_tr.ewm(alpha=1.0 / 14.0, adjust=False).mean().clip(lower=1e-8)
            h1_ema_diff = ((h1_ema10 - h1_ema30) / h1_atr).clip(-5.0, 5.0)
            h1_rsi = pd.Series(_compute_rsi(h1_c, 14), index=h1_ohlc.index)
            h1_hi = h1_ohlc["high"].rolling(12, min_periods=1).max()
            h1_lo = h1_ohlc["low"].rolling(12, min_periods=1).min()
            h1_fibo = ((h1_c - h1_lo) / np.maximum(h1_hi - h1_lo, h1_atr * 0.5)).clip(0.0, 1.0)
            h1_bias = np.where(h1_ema10 >= h1_ema30, 1.0, -1.0)

            # Szigorúan 1 lezárt H1 bárral eltolva (shift(1)), majd forward-fill az aktuális TF-re
            h1_df = pd.DataFrame(
                {
                    "h1_ema_diff_atr": h1_ema_diff.shift(1).fillna(0.0),
                    "h1_rsi_norm": h1_rsi.shift(1).fillna(0.0),
                    "h1_fibo_pos": h1_fibo.shift(1).fillna(0.5),
                    "h1_smc_bias": pd.Series(h1_bias, index=h1_ohlc.index).shift(1).fillna(0.0),
                },
                index=h1_ohlc.index,
            )
            aligned = h1_df.reindex(pd.DatetimeIndex(dt).floor("1h"), method="ffill").fillna(0.0)
            d["h1_ema_diff_atr"] = aligned["h1_ema_diff_atr"].values.astype(np.float32)
            d["h1_rsi_norm"] = aligned["h1_rsi_norm"].values.astype(np.float32)
            d["h1_fibo_pos"] = aligned["h1_fibo_pos"].values.astype(np.float32)
            d["h1_smc_bias"] = aligned["h1_smc_bias"].values.astype(np.float32)
        else:
            raise ValueError("short h1")
    except Exception:
        d["h1_ema_diff_atr"] = np.float32(0.0)
        d["h1_rsi_norm"] = np.float32(0.0)
        d["h1_fibo_pos"] = np.float32(0.5)
        d["h1_smc_bias"] = np.float32(0.0)

    # Kiegészítő meta-oszlopok (backtesthez, nem feature!)
    d["_close"] = c
    d["_high"] = h
    d["_low"] = l
    d["_atr_14"] = atr_safe
    return d


def build_scalp_targets(
    df_feat: pd.DataFrame,
    horizon_bars: int = 12,
    atr_mult: float = 1.1,
    sl_mult: float = 1.0,
) -> pd.DataFrame:
    """
    Strukturális Triple Barrier (First-to-Hit TP vs. SL) célváltozó:
      0 = NEUTRAL (egyik irány TP-je sem teljesül SL előtt)
      1 = BUY  (+atr_mult * ATR TP előbb teljesül, mint a -sl_mult * ATR SL)
      2 = SELL (-atr_mult * ATR TP előbb teljesül, mint a +sl_mult * ATR SL)
    Konzervatív szabály: ha ugyanabban a gyertyában mindkettő sérül, SL nyer.
    """
    out = df_feat.copy()
    n = len(out)
    c = out["_close"].values
    h = out["_high"].values
    l = out["_low"].values
    atr = np.maximum(out["_atr_14"].values, 1e-8)

    target = np.zeros(n, dtype=np.int64)
    long_res = np.zeros(n, dtype=np.float32)
    short_res = np.zeros(n, dtype=np.float32)
    long_bars = np.full(n, horizon_bars, dtype=np.int32)
    short_bars = np.full(n, horizon_bars, dtype=np.int32)

    valid_n = max(0, n - horizon_bars)
    for t in range(valid_n):
        entry = c[t]
        a = atr[t]
        tp_b = entry + atr_mult * a
        sl_b = entry - sl_mult * a
        tp_s = entry - atr_mult * a
        sl_s = entry + sl_mult * a

        # Long kimenetel
        l_out = (c[t + horizon_bars] - entry) / a
        l_b = horizon_bars
        l_hit_tp = False
        for k in range(1, horizon_bars + 1):
            if l[t + k] <= sl_b:
                l_out = -sl_mult
                l_b = k
                break
            if h[t + k] >= tp_b:
                l_out = atr_mult
                l_b = k
                l_hit_tp = True
                break

        # Short kimenetel
        s_out = (entry - c[t + horizon_bars]) / a
        s_b = horizon_bars
        s_hit_tp = False
        for k in range(1, horizon_bars + 1):
            if h[t + k] >= sl_s:
                s_out = -sl_mult
                s_b = k
                break
            if l[t + k] <= tp_s:
                s_out = atr_mult
                s_b = k
                s_hit_tp = True
                break

        long_res[t] = l_out
        short_res[t] = s_out
        long_bars[t] = l_b
        short_bars[t] = s_b

        if l_hit_tp and not s_hit_tp:
            target[t] = 1
        elif s_hit_tp and not l_hit_tp:
            target[t] = 2

    out["_tbm_long_atr"] = long_res
    out["_tbm_short_atr"] = short_res
    out["_tbm_long_bars"] = long_bars
    out["_tbm_short_bars"] = short_bars
    out["_fwd_ret"] = pd.Series(c).shift(-horizon_bars).values - c
    out["_fwd_atr"] = out["_fwd_ret"].values / atr
    out["target"] = target
    return out.iloc[:valid_n].copy()
