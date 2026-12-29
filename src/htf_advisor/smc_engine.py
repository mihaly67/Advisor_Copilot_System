"""
smc_engine.py
=============
Smart Money Concepts (SMC) technikai elemző motor.
Integrálva a legújabb szakkönyvtárral (/data/tech_chart_elemzo/smart-money-concepts).

Felelőssége:
- M1 idősík resample-elése H1 / H4 / D1 idősíkokra
- Swing High és Swing Low pontok azonosítása
- BOS (Break of Structure) & CHoCH (Change of Character) detektálása
- Daily / HTF Bias meghatározása (BULLISH / BEARISH / NEUTRAL)
- Aktív (unmitigated) Order Blockok azonosítása (Top és Bottom sávhatárok)
- Nyitott Fair Value Gapek (FVG) kiszámítása (Top és Bottom sávhatárok)
"""

import sys
import os
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
from htf_advisor.polars_predictor import run_polars_prediction
from htf_advisor.state_predictor import evaluate_chart_state

# Szakkönyvtár elérési útvonalának hozzáadása
TECH_CHART_REPO = "/data/tech_chart_elemzo/smart-money-concepts"
if os.path.exists(TECH_CHART_REPO) and TECH_CHART_REPO not in sys.path:
    sys.path.append(TECH_CHART_REPO)

try:
    from smartmoneyconcepts.smc import smc as lib_smc
    HAS_SMC_LIB = True
except Exception as e:
    HAS_SMC_LIB = False
    print(f"[SMC-Engine] ⚠️ smartmoneyconcepts szakkönyvtár nem tölthető be, fallback aktív: {e}")


def _price_decimals(price: float) -> int:
    if price <= 0:
        return 2
    if price < 20.0:
        return 5
    if price < 500.0:
        return 3
    return 2


def _to_datetime_series(s: pd.Series) -> pd.Series:
    """Safely convert Unix epoch (s/ms) or string/datetime Series to pandas datetime."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    if pd.api.types.is_numeric_dtype(s):
        arr = pd.to_numeric(s, errors="coerce")
        non_na = arr.dropna()
        med = float(non_na.abs().median()) if not non_na.empty else 0.0
        unit = "ms" if med > 1e12 else "s"
        return pd.to_datetime(arr, unit=unit, errors="coerce")
    return pd.to_datetime(s, errors="coerce")


def _to_datetime_scalar(v: Any) -> pd.Timestamp:
    """Safely convert a Unix epoch (s/ms) scalar or timestamp string to pd.Timestamp."""
    if isinstance(v, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(v)
    if isinstance(v, (int, float, np.integer, np.floating)):
        unit = "ms" if abs(float(v)) > 1e12 else "s"
        return pd.to_datetime(v, unit=unit)
    return pd.to_datetime(v)


def _compute_realtime_trend_bias(df: pd.DataFrame, w_len: int, curr_price: float) -> str:
    """Valósidejű, nem-újrarajzoló trendfelismerő: ZLEMA(8)/EMA(21) + ATR-normalizált
    regressziós meredekség + Wilder +DI/-DI/ADX + aszimmetrikus pivot kitörés (left=3, right=1)."""
    if df is None or len(df) < 10:
        return "NEUTRAL"

    ctx = df.iloc[-max(w_len, 60):].copy().reset_index(drop=True)
    closes = ctx["close"].astype(float)
    highs = ctx["high"].astype(float)
    lows = ctx["low"].astype(float)
    n = len(ctx)

    # 1. ZLEMA(8) vs EMA(21)
    lag = 3
    zl_src = 2.0 * closes - closes.shift(lag).fillna(closes)
    zlema8 = float(zl_src.ewm(span=8, adjust=False).mean().iloc[-1])
    ema21 = float(closes.ewm(span=21, adjust=False).mean().iloc[-1])

    # 2. ATR(14) és Wilder +DI / -DI / ADX
    prev_c = closes.shift(1).fillna(closes.iloc[0])
    tr = np.maximum(highs - lows, np.maximum((highs - prev_c).abs(), (lows - prev_c).abs()))
    atr14 = float(tr.ewm(alpha=1.0 / 14.0, adjust=False).mean().iloc[-1])
    atr_safe = max(atr14, curr_price * 1e-5, 1e-6)

    up_move = highs.diff().fillna(0.0)
    down_move = (-lows.diff()).fillna(0.0)
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_di = float(pd.Series(plus_dm).ewm(alpha=1.0 / 14.0, adjust=False).mean().iloc[-1]) / atr_safe * 100.0
    minus_di = float(pd.Series(minus_dm).ewm(alpha=1.0 / 14.0, adjust=False).mean().iloc[-1]) / atr_safe * 100.0
    dx = abs(plus_di - minus_di) / max(plus_di + minus_di, 1e-6) * 100.0
    adx = dx

    # 3. ATR-normalizált lineáris regressziós meredekség az utolsó min(12, w_len) gyertyán
    k = min(12, w_len, n)
    slope = float(np.polyfit(np.arange(k, dtype=float), closes.iloc[-k:].values, 1)[0]) if k >= 3 else 0.0
    norm_slope = slope / atr_safe

    # 4. Aszimmetrikus valósidejű pivot kitörés (left=3, right=1 — csak 1 gyertya késleltetés)
    pivot_dir = 0
    last_ph = None
    last_pl = None
    h_vals = highs.values
    l_vals = lows.values
    for i in range(3, n - 1):
        if h_vals[i] >= np.max(h_vals[i - 3:i]) and h_vals[i] > h_vals[i + 1]:
            last_ph = h_vals[i]
        if l_vals[i] <= np.min(l_vals[i - 3:i]) and l_vals[i] < l_vals[i + 1]:
            last_pl = l_vals[i]
    if last_ph is not None and curr_price > last_ph:
        pivot_dir = 1
    elif last_pl is not None and curr_price < last_pl:
        pivot_dir = -1

    ema_dir = 1 if (curr_price > zlema8 and zlema8 > ema21) else (-1 if (curr_price < zlema8 and zlema8 < ema21) else 0)
    di_dir = 1 if plus_di > minus_di * 1.05 else (-1 if minus_di > plus_di * 1.05 else 0)
    slope_dir = 1 if norm_slope > 0.04 else (-1 if norm_slope < -0.04 else 0)

    bull_score = (ema_dir == 1) + (di_dir == 1) + (slope_dir == 1) + (pivot_dir == 1)
    bear_score = (ema_dir == -1) + (di_dir == -1) + (slope_dir == -1) + (pivot_dir == -1)

    if (bull_score >= 3 or (bull_score >= 2 and adx >= 18.0)) and bull_score > bear_score:
        return "BULLISH"
    if (bear_score >= 3 or (bear_score >= 2 and adx >= 18.0)) and bear_score > bull_score:
        return "BEARISH"
    if adx < 18.0 and abs(norm_slope) < 0.05:
        return "NEUTRAL"
    if curr_price > ema21 and norm_slope > 0.01:
        return "BULLISH"
    if curr_price < ema21 and norm_slope < -0.01:
        return "BEARISH"
    return "NEUTRAL"

class SMCEngine:
    """Smart Money Concepts tiszta számítási motor."""

    @staticmethod
    def resample_ohlc(df: pd.DataFrame, timeframe: str = "1h") -> pd.DataFrame:
        """
        OHLCV DataFrame resample-elése magasabb idősíkra.
        Bemenet: 'time' (unix timestamp vagy datetime), 'open', 'high', 'low', 'close', 'tick_volume'/'volume'
        """
        df_work = df.copy()
        if "time" in df_work.columns:
            if pd.api.types.is_numeric_dtype(df_work["time"]):
                df_work["datetime"] = pd.to_datetime(df_work["time"], unit="s")
            else:
                df_work["datetime"] = pd.to_datetime(df_work["time"])
            df_work = df_work.set_index("datetime")
        elif not isinstance(df_work.index, pd.DatetimeIndex):
            try:
                df_work.index = pd.to_datetime(df_work.index)
            except Exception:
                pass

        vol_col = "tick_volume" if "tick_volume" in df_work.columns else ("volume" if "volume" in df_work.columns else None)
        
        agg_rules = {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last"
        }
        if vol_col and vol_col in df_work.columns:
            agg_rules[vol_col] = "sum"

        resampled = df_work.resample(timeframe).agg(agg_rules).dropna()
        if vol_col and vol_col != "volume" and vol_col in resampled.columns:
            resampled = resampled.rename(columns={vol_col: "volume"})
        elif "volume" not in resampled.columns:
            resampled["volume"] = 1.0

        resampled = resampled.reset_index()
        if "datetime" in resampled.columns and "time" not in resampled.columns:
            resampled["time"] = resampled["datetime"]
        return resampled

    @classmethod
    def analyze_with_library(cls, df_htf: pd.DataFrame, swing_len: int = 5) -> Dict[str, Any]:
        """
        Elemzés futtatása a /data/tech_chart_elemzo/smart-money-concepts szakkönyvtár segítségével.
        """
        df_calc = df_htf.copy()
        df_calc = df_calc.rename(columns={c: c.lower() for c in df_calc.columns})
        if "volume" not in df_calc.columns:
            df_calc["volume"] = 1.0

        # 1. Swing pontok és BOS/CHoCH
        swing_df = lib_smc.swing_highs_lows(df_calc, swing_length=swing_len)
        bos_df = lib_smc.bos_choch(df_calc, swing_df, close_break=True)
        
        # 2. Order Blockok
        ob_df = lib_smc.ob(df_calc, swing_df, close_mitigation=False)
        
        # 3. Fair Value Gapek
        fvg_df = lib_smc.fvg(df_calc, join_consecutive=False)

        # Aktív (unmitigated) Order Blockok kinyerése
        order_blocks = []
        if ob_df is not None and not ob_df.empty:
            # Unmitigated OB: MitigatedIndex == 0 vagy NaN
            mask_unmit = (ob_df["MitigatedIndex"] == 0) | ob_df["MitigatedIndex"].isna()
            active_obs = ob_df[mask_unmit & (ob_df["OB"].notna()) & (ob_df["OB"] != 0)]
            
            for idx, row in active_obs.iterrows():
                b_type = "BULLISH_OB" if row["OB"] == 1 else "BEARISH_OB"
                top_val = float(row["Top"])
                bot_val = float(row["Bottom"])
                if top_val < bot_val:
                    top_val, bot_val = bot_val, top_val
                
                bar_time = str(df_calc["time"].iloc[idx]) if "time" in df_calc.columns else None
                order_blocks.append({
                    "type": b_type,
                    "index": int(idx),
                    "top": top_val,
                    "bottom": bot_val,
                    "time": bar_time,
                    "strength": float(round(row.get("Percentage", 50.0), 1)),
                    "mitigated": False
                })

        # Aktív Fair Value Gapek kinyerése
        fair_value_gaps = []
        if fvg_df is not None and not fvg_df.empty:
            mask_unmit_fvg = (fvg_df["MitigatedIndex"] == 0) | fvg_df["MitigatedIndex"].isna()
            active_fvgs = fvg_df[mask_unmit_fvg & (fvg_df["FVG"].notna()) & (fvg_df["FVG"] != 0)]
            
            for idx, row in active_fvgs.iterrows():
                f_type = "BULLISH_FVG" if row["FVG"] == 1 else "BEARISH_FVG"
                top_val = float(row["Top"])
                bot_val = float(row["Bottom"])
                if top_val < bot_val:
                    top_val, bot_val = bot_val, top_val
                
                bar_time = str(df_calc["time"].iloc[idx]) if "time" in df_calc.columns else None
                fair_value_gaps.append({
                    "type": f_type,
                    "index": int(idx),
                    "top": top_val,
                    "bottom": bot_val,
                    "gap_size": float(round(top_val - bot_val, 5)),
                    "time": bar_time,
                    "filled": False
                })

        # Daily Bias és struktúra események kinyerése
        bos_events = []
        choch_events = []
        bias = "NEUTRAL"
        
        if bos_df is not None and not bos_df.empty:
            for idx, row in bos_df.iterrows():
                b_val = row.get("BOS", 0)
                c_val = row.get("CHOCH", 0)
                lvl = float(row.get("Level", 0.0))
                
                if b_val != 0 and not np.isnan(b_val):
                    bos_events.append({
                        "index": int(idx),
                        "type": "BOS",
                        "direction": "BULLISH" if b_val == 1 else "BEARISH",
                        "level": lvl
                    })
                if c_val != 0 and not np.isnan(c_val):
                    choch_events.append({
                        "index": int(idx),
                        "type": "CHOCH",
                        "direction": "BULLISH" if c_val == 1 else "BEARISH",
                        "level": lvl
                    })

        all_events = sorted(bos_events + choch_events, key=lambda x: x["index"])
        if all_events:
            bias = all_events[-1]["direction"]
        else:
            # Ha nincs kitörési esemény, a legfrissebb gyertyák záró árából becsüljük
            closes = df_calc["close"].values
            if len(closes) >= 5:
                bias = "BULLISH" if closes[-1] > closes[-5] else "BEARISH"

        # Frissességi rendezés (legutolsó blokkok elöl)
        order_blocks = sorted(order_blocks, key=lambda x: x["index"], reverse=True)
        fair_value_gaps = sorted(fair_value_gaps, key=lambda x: x["index"], reverse=True)

        # 4. Previous Day High & Low (PDH / PDL)
        pdh_pdl = {}
        try:
            df_for_pdl = df_calc.copy()
            if "time" in df_for_pdl.columns:
                df_for_pdl["time"] = _to_datetime_series(df_for_pdl["time"])
                df_for_pdl = df_for_pdl.set_index("time")
            pdl_df = lib_smc.previous_high_low(df_for_pdl, time_frame="1D")
            if pdl_df is not None and not pdl_df.empty:
                valid_pdl = pdl_df.dropna(subset=["PreviousHigh", "PreviousLow"])
                if not valid_pdl.empty:
                    last_pdl = valid_pdl.iloc[-1]
                    pdh_pdl = {
                        "pdh": float(round(last_pdl["PreviousHigh"], 2)),
                        "pdl": float(round(last_pdl["PreviousLow"], 2))
                    }
        except Exception:
            pass

        # 5. Likviditási szintek (Equal Highs - EQH / Equal Lows - EQL)
        liquidity_zones = []
        try:
            liq_df = lib_smc.liquidity(df_calc, swing_df, range_percent=0.01)
            if liq_df is not None and not liq_df.empty:
                active_liq = liq_df[liq_df["Liquidity"].notna() & ((liq_df["Swept"] == 0) | liq_df["Swept"].isna())]
                for idx, row in active_liq.tail(3).iterrows():
                    l_type = "EQH" if row["Liquidity"] == 1 else "EQL"
                    liquidity_zones.append({
                        "type": l_type,
                        "level": float(round(row["Level"], 2)),
                        "index": int(idx)
                    })
        except Exception:
            pass

        return {
            "daily_bias": bias,
            "bos_events": bos_events[-5:],
            "choch_events": choch_events[-5:],
            "order_blocks": order_blocks[:5],
            "fair_value_gaps": fair_value_gaps[:5],
            "pdh_pdl": pdh_pdl,
            "liquidity": liquidity_zones
        }

    @classmethod
    def analyze_fallback(cls, df_htf: pd.DataFrame, swing_len: int = 5) -> Dict[str, Any]:
        """Beépített tartalék algoritmus, ha a szakkönyvtár csomag valamiért nem elérhető."""
        n = len(df_htf)
        highs = df_htf["high"].values
        lows = df_htf["low"].values
        closes = df_htf["close"].values
        opens = df_htf["open"].values
        
        # Egyszerűbb FVG
        fvgs = []
        for i in range(1, n - 1):
            if lows[i + 1] > highs[i - 1]:
                top = float(lows[i + 1])
                bot = float(highs[i - 1])
                # ellenőrizzük, mitigálva van-e
                sub_lows = lows[i + 2:] if i + 2 < n else np.array([])
                if len(sub_lows) == 0 or not np.any(sub_lows <= top):
                    fvgs.append({
                        "type": "BULLISH_FVG", "index": i, "top": top, "bottom": bot,
                        "gap_size": round(top - bot, 5), "filled": False
                    })
            elif highs[i + 1] < lows[i - 1]:
                top = float(lows[i - 1])
                bot = float(highs[i + 1])
                sub_highs = highs[i + 2:] if i + 2 < n else np.array([])
                if len(sub_highs) == 0 or not np.any(sub_highs >= bot):
                    fvgs.append({
                        "type": "BEARISH_FVG", "index": i, "top": top, "bottom": bot,
                        "gap_size": round(top - bot, 5), "filled": False
                    })

        # Egyszerűbb Order Block
        obs = []
        for i in range(swing_len, n - swing_len):
            if closes[i] < opens[i] and i + 1 < n and closes[i + 1] > highs[i]:
                # Bullish OB
                sub_lows = lows[i + 2:] if i + 2 < n else np.array([])
                if len(sub_lows) == 0 or not np.any(sub_lows < lows[i]):
                    obs.append({
                        "type": "BULLISH_OB", "index": i, "top": float(highs[i]),
                        "bottom": float(lows[i]), "strength": 50.0, "mitigated": False
                    })
            elif closes[i] > opens[i] and i + 1 < n and closes[i + 1] < lows[i]:
                # Bearish OB
                sub_highs = highs[i + 2:] if i + 2 < n else np.array([])
                if len(sub_highs) == 0 or not np.any(sub_highs > highs[i]):
                    obs.append({
                        "type": "BEARISH_OB", "index": i, "top": float(highs[i]),
                        "bottom": float(lows[i]), "strength": 50.0, "mitigated": False
                    })

        bias = "BULLISH" if closes[-1] >= closes[0] else "BEARISH"
        return {
            "daily_bias": bias,
            "bos_events": [],
            "choch_events": [],
            "order_blocks": sorted(obs, key=lambda x: x["index"], reverse=True)[:5],
            "fair_value_gaps": sorted(fvgs, key=lambda x: x["index"], reverse=True)[:5],
            "swap_zones": [],
            "inversion_fvgs": [],
            "breaker_blocks": [],
            "unicorns": [],
            "asian_range": {},
            "killzone_status": "OFF-HOURS",
            "displacements": []
        }

    @classmethod
    def analyze(cls, df_m1: pd.DataFrame, htf: str = "1h") -> Dict[str, Any]:
        """
        Teljes SMC elemzés futtatása az M1 adatokon.
        Automatikusan resample-el H1 idősíkra, majd alkalmazza a szakkönyvtár algoritmusait.
        """
        df_htf = cls.resample_ohlc(df_m1, timeframe=htf)
        if len(df_htf) < 10:
            swing_len = max(2, len(df_htf) // 4)
        else:
            swing_len = 5

        if HAS_SMC_LIB:
            try:
                res = cls.analyze_with_library(df_htf, swing_len=swing_len)
            except Exception as e:
                print(f"[SMC-Engine] ⚠️ Hiba a szakkönyvtár futtatásakor: {e}, fallbackre váltás...")
                res = cls.analyze_fallback(df_htf, swing_len=swing_len)
        else:
            res = cls.analyze_fallback(df_htf, swing_len=swing_len)

        res["timeframe"] = htf
        res["bars_analyzed"] = len(df_htf)
        return res

    @classmethod
    def scan_macro_anchors(
        cls,
        df_all: pd.DataFrame,
        curr_p: float,
        lookback_mode: str = "auto"
    ) -> Dict[str, Any]:
        """
        Szemantikus és szimmetrikus makroszintű horgonypont (Macro Anchor) szkenner.
        Akár több napos vagy hetes múltbeli támaszokat (Floors/SSL) és ellenállásokat (Ceilings/BSL) keres
        H1 resample és fraktál csúcs/mélypont azonosítással.
        Szimmetrikusan működik:
          - Zuhanásban (Bearish): keresi a mennyezeteket (kitörési szintek) és az abszolút padlókat.
          - Rallyban (Bullish): keresi a történelmi csúcsokat és a felfelé tartó hullám bázis támaszait.
        """
        if df_all.empty:
            return {"ceilings": [], "floors": [], "horizon_high": curr_p, "horizon_low": curr_p, "horizon_label": "N/A"}

        df_work = df_all.copy()
        df_work = df_work.rename(columns={c: c.lower() for c in df_work.columns})
        n = len(df_work)
        mode_str = lookback_mode.lower()
        p_dec = _price_decimals(curr_p)

        # 1. Villámgyors egyszeri H1 Resample az egész adathalmazon (vektorizált, ~8ms)
        if "time" in df_work.columns:
            if pd.api.types.is_numeric_dtype(df_work["time"]):
                df_work["dt"] = pd.to_datetime(df_work["time"], unit="s")
            else:
                df_work["dt"] = pd.to_datetime(df_work["time"])
            df_work = df_work.set_index("dt")

        df_h1 = df_work.resample("1h").agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last"
        }).dropna().reset_index()

        total_h1 = len(df_h1)

        # Segédfüggvény: H1 swing pivot kinyerés adott óraszámra
        def _get_pivots_from_h1(span_hours: int):
            sub_h1 = df_h1.iloc[-min(total_h1, span_hours):].copy()
            m = len(sub_h1)
            k = 2 if m >= 12 else 1
            h_vals = sub_h1["high"].values
            l_vals = sub_h1["low"].values
            t_vals = sub_h1["dt"].values

            shs = []
            sls = []
            for i in range(k, m - k):
                if all(h_vals[i] >= h_vals[i-j] for j in range(1, k+1)) and all(h_vals[i] > h_vals[i+j] for j in range(1, k+1)):
                    shs.append({
                        "time": str(pd.to_datetime(t_vals[i])),
                        "level": float(round(h_vals[i], p_dec)),
                        "age_hours": float(round((t_vals[-1] - t_vals[i]) / np.timedelta64(1, "h"), 1))
                    })
                if all(l_vals[i] <= l_vals[i-j] for j in range(1, k+1)) and all(l_vals[i] < l_vals[i+j] for j in range(1, k+1)):
                    sls.append({
                        "time": str(pd.to_datetime(t_vals[i])),
                        "level": float(round(l_vals[i], p_dec)),
                        "age_hours": float(round((t_vals[-1] - t_vals[i]) / np.timedelta64(1, "h"), 1))
                    })

            ceils = sorted([sh for sh in shs if sh["level"] > curr_p], key=lambda x: x["level"])
            flrs = sorted([sl for sl in sls if sl["level"] < curr_p], key=lambda x: x["level"], reverse=True)
            return ceils, flrs, sub_h1

        # Segédfüggvény: M1 / finom felbontású pivot kinyerés rövidebb idősíkokra (30m, 60m, 120m)
        def _get_pivots_from_minutes(span_minutes: int):
            sub_m = df_work.iloc[-min(n, span_minutes):].copy() if n > 0 else df_work
            m = len(sub_m)
            k = 3 if m >= 30 else 2
            h_vals = sub_m["high"].values
            l_vals = sub_m["low"].values
            
            shs = []
            sls = []
            for i in range(k, m - k):
                if all(h_vals[i] >= h_vals[i-j] for j in range(1, k+1)) and all(h_vals[i] > h_vals[i+j] for j in range(1, k+1)):
                    t_str = str(sub_m.index[i]) if hasattr(sub_m, "index") else ""
                    shs.append({
                        "time": t_str,
                        "level": float(round(h_vals[i], p_dec)),
                        "age_hours": float(round((m - 1 - i) / 60.0, 2))
                    })
                if all(l_vals[i] <= l_vals[i-j] for j in range(1, k+1)) and all(l_vals[i] < l_vals[i+j] for j in range(1, k+1)):
                    t_str = str(sub_m.index[i]) if hasattr(sub_m, "index") else ""
                    sls.append({
                        "time": t_str,
                        "level": float(round(l_vals[i], p_dec)),
                        "age_hours": float(round((m - 1 - i) / 60.0, 2))
                    })
            ceils = sorted([sh for sh in shs if sh["level"] > curr_p], key=lambda x: x["level"])
            flrs = sorted([sl for sl in sls if sl["level"] < curr_p], key=lambda x: x["level"], reverse=True)
            return ceils, flrs, sub_m

        if mode_str in ["30m", "30min", "30p"]:
            ceils, flrs, sub_h1 = _get_pivots_from_minutes(30)
            label = "30 PERC"
        elif mode_str in ["60m", "1h", "60min", "60p"]:
            ceils, flrs, sub_h1 = _get_pivots_from_minutes(60)
            label = "60 PERC (1h)"
        elif mode_str in ["120m", "2h", "120min", "120p"]:
            ceils, flrs, sub_h1 = _get_pivots_from_minutes(120)
            if len(ceils) < 2 or len(flrs) < 2:
                c6, f6, sub_h1_6 = _get_pivots_from_h1(6)
                if len(ceils) < 2:
                    ceils = c6
                if len(flrs) < 2:
                    flrs = f6
            h1_ob_src = df_h1.iloc[-min(total_h1, 12):].copy()
            label = "120 PERC (2ó + H1 OB)"
        elif mode_str in ["6h", "360m"]:
            ceils, flrs, sub_h1 = _get_pivots_from_h1(6)
            h1_ob_src = sub_h1
            label = "6 ÓRA"
        elif mode_str == "1d":
            ceils, flrs, sub_h1 = _get_pivots_from_h1(24)
            h1_ob_src = sub_h1
            label = "1 NAP (24h)"
        elif mode_str == "3d":
            ceils, flrs, sub_h1 = _get_pivots_from_h1(72)
            h1_ob_src = sub_h1
            label = "3 NAP (72h)"
        elif mode_str == "week":
            ceils, flrs, sub_h1 = _get_pivots_from_h1(168)
            h1_ob_src = sub_h1
            label = "1 HÉT"
        elif mode_str == "max":
            ceils, flrs, sub_h1 = _get_pivots_from_h1(total_h1)
            h1_ob_src = sub_h1
            label = f"ARCHÍVUM ({total_h1}h)"
        else:  # "auto": intelligens adaptív lépcsőzetes keresés
            # 1. fokozat: 1 nap (24 H1 gyertya)
            ceils, flrs, sub_h1 = _get_pivots_from_h1(24)
            label = "AUTO (1 NAP)"
            # Ha valamelyik irányban nincs elég szint (zuhanás vagy rally miatt), kiterjesztjük 3 napra
            if len(ceils) < 2 or len(flrs) < 2:
                ceils, flrs, sub_h1 = _get_pivots_from_h1(72)
                label = "AUTO (3 NAP)"
            # Ha még mindig kevés, kiterjesztjük a teljes heti / archív adatbázisra
            if len(ceils) < 2 or len(flrs) < 2:
                ceils, flrs, sub_h1 = _get_pivots_from_h1(total_h1)
                days_span = round(total_h1 / 24, 1)
                label = f"AUTO ({days_span} NAP)"
            h1_ob_src = sub_h1

        abs_high = float(round(sub_h1["high"].max(), p_dec)) if not sub_h1.empty else curr_p
        abs_low = float(round(sub_h1["low"].min(), p_dec)) if not sub_h1.empty else curr_p

        # 4. HTF (H1) Order Blockok és Fair Value Gapek kinyerése (30m/60m mikro módban kihagyva)
        htf_obs = []
        htf_fvgs = []
        try:
            # 120m+ és AUTO módban is aktív a H1 intézményi OB/FVG keresés
            if HAS_SMC_LIB and mode_str not in ["30m", "30min", "30p", "60m", "1h", "60min", "60p"] and len(h1_ob_src) >= 6:
                h1_calc = h1_ob_src.copy().reset_index(drop=True)
                if "volume" not in h1_calc.columns:
                    if "tick_volume" in h1_calc.columns:
                        h1_calc["volume"] = h1_calc["tick_volume"]
                    else:
                        h1_calc["volume"] = 1.0

                h1_sw = lib_smc.swing_highs_lows(h1_calc, swing_length=2)
                h1_ob = lib_smc.ob(h1_calc, h1_sw, close_mitigation=False)
                h1_fvg = lib_smc.fvg(h1_calc, join_consecutive=False)

                if h1_ob is not None and not h1_ob.empty:
                    unmit_ob = h1_ob[(h1_ob["OB"] != 0) & (h1_ob["OB"].notna())]
                    for idx, r in unmit_ob.iterrows():
                        top_v = float(r["Top"])
                        bot_v = float(r["Bottom"])
                        if top_v < bot_v:
                            top_v, bot_v = bot_v, top_v
                        b_type = "BEARISH_OB" if r["OB"] == -1 else "BULLISH_OB"
                        t_str = str(h1_calc.iloc[idx]["dt"]) if "dt" in h1_calc.columns else None
                        htf_obs.append({
                            "type": b_type,
                            "top": round(top_v, p_dec),
                            "bottom": round(bot_v, p_dec),
                            "time": t_str,
                            "tf": "H1",
                            "strength": float(round(r.get("Percentage", 65.0), 1))
                        })

                if h1_fvg is not None and not h1_fvg.empty:
                    unmit_fvg = h1_fvg[(h1_fvg["FVG"] != 0) & (h1_fvg["FVG"].notna())]
                    for idx, r in unmit_fvg.iterrows():
                        top_v = float(r["Top"])
                        bot_v = float(r["Bottom"])
                        if top_v < bot_v:
                            top_v, bot_v = bot_v, top_v
                        f_type = "BEARISH_FVG" if r["FVG"] == -1 else "BULLISH_FVG"
                        t_str = str(h1_calc.iloc[idx]["dt"]) if "dt" in h1_calc.columns else None
                        htf_fvgs.append({
                            "type": f_type,
                            "top": round(top_v, p_dec),
                            "bottom": round(bot_v, p_dec),
                            "time": t_str,
                            "tf": "H1"
                        })
        except Exception:
            pass

        return {
            "ceilings": ceils[:3],
            "floors": flrs[:3],
            "htf_order_blocks": htf_obs,
            "htf_fair_value_gaps": htf_fvgs,
            "horizon_high": abs_high,
            "horizon_low": abs_low,
            "horizon_label": label,
            "span_bars": len(sub_h1)
        }

    @classmethod
    def analyze_micro(
        cls,
        df_chart: pd.DataFrame,
        window_bars: int = 120,
        swing_len: int = 3,
        detail_level: str = "normal",
        lookback_mode: str = "auto",
        full_df: Optional[pd.DataFrame] = None
    ) -> Dict[str, Any]:
        """
        Mikroszintű (Intraday / Zoom / Chart-Timeframe) SMC elemzés közvetlenül a chart gyertyáin.
        Dinamikusan adaptív impulzus-horgonyzással és Draw on Liquidity (DOL) múltbeli szintkereséssel.
        
        Bemenet: Az aktuális chart gyertyái (pl. 1m, 3m, 5m, 15m, 30m).
        Kimenet: Lokális mikro Order Blockok, mikro FVGs, mikro BOS/CHoCH szintek és makro célpontok.
        """
        if df_chart.empty:
            return {}

        df_work = df_chart.copy()
        df_work = df_work.rename(columns={c: c.lower() for c in df_work.columns})

        if "volume" not in df_work.columns:
            if "tick_volume" in df_work.columns:
                df_work["volume"] = df_work["tick_volume"]
            else:
                df_work["volume"] = 1.0

        n_bars = len(df_work)
        curr_price = float(df_work["close"].iloc[-1])
        p_dec = _price_decimals(curr_price)

        # === 1. LOKÁLIS MIKROSZINTŰ ABLAKMEGHATÁROZÁS ===
        # Ha a felhasználó konkrét visszatekintési időt (30m, 60m, 120m, 6h, 1d, stb.) választott,
        # szigorúan azt az ablakot használjuk. "auto" módban adaptív impulzus-horgonyzás fut.
        if lookback_mode.lower() != "auto":
            effective_window = min(n_bars, max(15, window_bars))
        else:
            effective_window = min(n_bars, max(window_bars, 120))
            if n_bars > effective_window:
                # Finom helyi impulzus horgonyzás (max 220 bar), hogy azonnali, zökkenőmentes maradjon
                search_span = min(n_bars, 240)
                tail_df = df_work.iloc[-search_span:]
                recent_high = float(tail_df["high"].iloc[-effective_window:].max())
                recent_low = float(tail_df["low"].iloc[-effective_window:].min())

                if curr_price >= recent_high * 0.9995:
                    min_idx = int(tail_df["low"].values.argmin())
                    bars_since_low = search_span - min_idx
                    if bars_since_low > effective_window:
                        effective_window = min(220, bars_since_low + 15)
                elif curr_price <= recent_low * 1.0005:
                    max_idx = int(tail_df["high"].values.argmax())
                    bars_since_high = search_span - max_idx
                    if bars_since_high > effective_window:
                        effective_window = min(220, bars_since_high + 15)

        w = df_work.iloc[-effective_window:].copy().reset_index(drop=True) if n_bars > effective_window else df_work.copy().reset_index(drop=True)
        w_len = len(w)
        if w_len < 10:
            return {}

        local_high = float(w["high"].max())
        local_low = float(w["low"].min())
        t_chart_end = str(w["time"].iloc[-1]) if "time" in w.columns else ""

        # === 2. RÉSZLETGAZDAGSÁG / ZAJSZŰRŐ ILLESZTÉS ===
        eff_swing = swing_len
        if detail_level == "alap":
            eff_swing = swing_len + 4
        elif detail_level == "micro":
            eff_swing = max(2, swing_len - 1)
        elif detail_level == "filtered":
            eff_swing = swing_len + 3

        # Rövid ablakoknál (pl. 30m / 15m TF) a swing_length ne haladja meg az ablak befogadóképességét
        if w_len <= 25:
            eff_swing = 2
        elif w_len <= 45:
            eff_swing = min(eff_swing, 3)
        elif w_len <= 90:
            eff_swing = min(eff_swing, 4)

        if not HAS_SMC_LIB:
            # Fallback esetén
            fb = cls.analyze_fallback(w, swing_len=eff_swing)
            fb["local_high"] = local_high
            fb["local_low"] = local_low
            fb["current_price"] = curr_price
            fb["window_bars"] = w_len
            return fb

        try:
            # 1. Swing pontok és BOS/CHoCH a lokális ablakban
            sw_df = lib_smc.swing_highs_lows(w, swing_length=eff_swing)
            bos_df = lib_smc.bos_choch(w, sw_df, close_break=True)
            ob_df = lib_smc.ob(w, sw_df, close_mitigation=False)
            fvg_df = lib_smc.fvg(w, join_consecutive=False)
            liq_df = lib_smc.liquidity(w, sw_df)
        except Exception as e:
            print(f"[SMC-Engine] ⚠️ Hiba a mikroszintű szakkönyvtár elemzéskor: {e}")
            fb = cls.analyze_fallback(w, swing_len=eff_swing)
            fb["local_high"] = local_high
            fb["local_low"] = local_low
            fb["current_price"] = curr_price
            fb["window_bars"] = w_len
            return fb

        # Swing pontok kinyerése a generate_gif.py szerinti cikcakk vonalhoz
        swing_points = []
        if sw_df is not None and not sw_df.empty:
            for idx, row in sw_df.iterrows():
                hl = row.get("HighLow", np.nan)
                lvl = row.get("Level", np.nan)
                if not np.isnan(hl) and not np.isnan(lvl):
                    t_str = str(w["time"].iloc[idx]) if "time" in w.columns else ""
                    swing_points.append({
                        "index": int(idx),
                        "time": t_str,
                        "level": float(round(lvl, p_dec)),
                        "type": "HIGH" if hl == 1 else "LOW"
                    })

        # Order Blockok feldolgozása a generate_gif.py szerint
        micro_obs = []
        if ob_df is not None and not ob_df.empty:
            valid_obs = ob_df[ob_df["OB"].notna() & (ob_df["OB"] != 0)]
            for idx, row in valid_obs.iterrows():
                b_type = "BULLISH_OB" if row["OB"] == 1 else "BEARISH_OB"
                top_v = float(row["Top"])
                bot_v = float(row["Bottom"])
                if top_v < bot_v:
                    top_v, bot_v = bot_v, top_v

                mit_idx = int(row["MitigatedIndex"]) if row["MitigatedIndex"] > 0 else (w_len - 1)
                is_active = bool(row["MitigatedIndex"] == 0 or np.isnan(row["MitigatedIndex"]))

                t_start = str(w["time"].iloc[idx]) if "time" in w.columns else ""
                t_end = str(w["time"].iloc[min(mit_idx, w_len - 1)]) if ("time" in w.columns and mit_idx < w_len) else t_chart_end
                if t_start == t_end and idx < w_len - 1 and "time" in w.columns:
                    t_end = str(w["time"].iloc[idx + 1])
                elif t_start == t_end:
                    t_end = t_chart_end

                micro_obs.append({
                    "type": b_type,
                    "index": int(idx),
                    "top": float(round(top_v, p_dec)),
                    "bottom": float(round(bot_v, p_dec)),
                    "start_time": t_start,
                    "end_time": t_end,
                    "is_active": is_active,
                    "strength": float(round(row.get("Percentage", 50.0), 1))
                })

        # FVG rések feldolgozása a generate_gif.py szerint + Consequent Encroachment (C.E. 50%)
        micro_fvgs = []
        inversion_fvgs = []
        if fvg_df is not None and not fvg_df.empty:
            valid_fvgs = fvg_df[fvg_df["FVG"].notna() & (fvg_df["FVG"] != 0)]
            for idx, row in valid_fvgs.iterrows():
                f_type = "BULLISH_FVG" if row["FVG"] == 1 else "BEARISH_FVG"
                top_v = float(row["Top"])
                bot_v = float(row["Bottom"])
                if top_v < bot_v:
                    top_v, bot_v = bot_v, top_v

                ce_lvl = float(round((top_v + bot_v) / 2.0, p_dec))
                mit_idx = int(row["MitigatedIndex"]) if row["MitigatedIndex"] > 0 else (w_len - 1)
                is_active = bool(row["MitigatedIndex"] == 0 or np.isnan(row["MitigatedIndex"]))

                t_start = str(w["time"].iloc[idx]) if "time" in w.columns else ""
                t_end = str(w["time"].iloc[min(mit_idx, w_len - 1)]) if ("time" in w.columns and mit_idx < w_len) else t_chart_end
                if t_start == t_end and idx < w_len - 1 and "time" in w.columns:
                    t_end = str(w["time"].iloc[idx + 1])
                elif t_start == t_end:
                    t_end = t_chart_end

                micro_fvgs.append({
                    "type": f_type,
                    "index": int(idx),
                    "top": float(round(top_v, p_dec)),
                    "bottom": float(round(bot_v, p_dec)),
                    "ce": ce_lvl,
                    "start_time": t_start,
                    "end_time": t_end,
                    "is_active": is_active,
                    "gap_size": float(round(top_v - bot_v, p_dec))
                })

                # Inversion FVG (Swap Zóna):
                # Ha az FVG mitigálva lett egy gyertya záróárával, a szint polaritást vált (Support <-> Resistance)!
                if 0 < mit_idx < w_len:
                    mit_close = w["close"].iloc[mit_idx]
                    t_mit = str(w["time"].iloc[mit_idx]) if "time" in w.columns else t_start
                    if f_type == "BULLISH_FVG" and mit_close < bot_v:
                        inversion_fvgs.append({
                            "type": "BEARISH_SWAP_IFVG",
                            "name": "Bearish IFVG",
                            "index": int(mit_idx),
                            "top": float(round(top_v, p_dec)),
                            "bottom": float(round(bot_v, p_dec)),
                            "ce": ce_lvl,
                            "start_time": t_mit,
                            "end_time": t_chart_end,
                            "is_active": (curr_price <= top_v)
                        })
                    elif f_type == "BEARISH_FVG" and mit_close > top_v:
                        inversion_fvgs.append({
                            "type": "BULLISH_SWAP_IFVG",
                            "name": "Bullish IFVG",
                            "index": int(mit_idx),
                            "top": float(round(top_v, p_dec)),
                            "bottom": float(round(bot_v, p_dec)),
                            "ce": ce_lvl,
                            "start_time": t_mit,
                            "end_time": t_chart_end,
                            "is_active": (curr_price >= bot_v)
                        })

        # BOS és CHoCH események
        structure_events = []
        if bos_df is not None and not bos_df.empty:
            for idx, row in bos_df.iterrows():
                b_val = row.get("BOS", 0)
                c_val = row.get("CHOCH", 0)
                lvl = float(row.get("Level", 0.0))
                brk_idx = int(row.get("BrokenIndex", w_len - 1)) if not np.isnan(row.get("BrokenIndex", np.nan)) else (w_len - 1)

                t_start = str(w["time"].iloc[idx]) if "time" in w.columns else ""
                t_end = str(w["time"].iloc[min(brk_idx, w_len - 1)]) if "time" in w.columns else t_chart_end
                if t_start == t_end and idx < w_len - 1 and "time" in w.columns:
                    t_end = str(w["time"].iloc[idx + 1])
                elif t_start == t_end:
                    t_end = t_chart_end

                if b_val != 0 and not np.isnan(b_val):
                    structure_events.append({
                        "type": "BOS",
                        "direction": "BULLISH" if b_val == 1 else "BEARISH",
                        "level": float(round(lvl, p_dec)),
                        "index": int(idx),
                        "broken_index": brk_idx,
                        "start_time": t_start,
                        "end_time": t_end
                    })
                if c_val != 0 and not np.isnan(c_val):
                    structure_events.append({
                        "type": "CHOCH",
                        "direction": "BULLISH" if c_val == 1 else "BEARISH",
                        "level": float(round(lvl, p_dec)),
                        "index": int(idx),
                        "broken_index": brk_idx,
                        "start_time": t_start,
                        "end_time": t_end
                    })

        # Időrendbe rendezés a tényleges kitörés gyertyája (broken_index) szerint
        if structure_events:
            structure_events.sort(key=lambda x: (x.get("broken_index", x["index"]), x["index"]))

        # 4. Likviditás és Söprések (Liquidity Pools & Sweeps)
        liquidity = []
        sweeps = []
        if liq_df is not None and not liq_df.empty:
            valid_liq = liq_df[liq_df["Liquidity"].notna()]
            for idx, row in valid_liq.iterrows():
                l_type = "BSL" if row["Liquidity"] == 1 else "SSL"
                lvl = float(round(row["Level"], p_dec))
                end_idx = int(row["End"]) if (not np.isnan(row.get("End", np.nan)) and row.get("End", 0) > 0) else int(idx)
                swept_idx = int(row["Swept"]) if (not np.isnan(row.get("Swept", np.nan)) and row.get("Swept", 0) > 0) else None

                t_start = str(w["time"].iloc[idx]) if "time" in w.columns else ""
                t_end = str(w["time"].iloc[min(end_idx, w_len - 1)]) if "time" in w.columns else t_chart_end
                
                is_swept = swept_idx is not None and 0 < swept_idx < w_len
                t_swept = str(w["time"].iloc[swept_idx]) if (is_swept and "time" in w.columns) else None
                swept_price = float(w["high"].iloc[swept_idx] if row["Liquidity"] == 1 else w["low"].iloc[swept_idx]) if is_swept else None

                liq_item = {
                    "type": l_type,
                    "level": lvl,
                    "start_index": int(idx),
                    "end_index": end_idx,
                    "start_time": t_start,
                    "end_time": t_end,
                    "is_swept": is_swept,
                    "swept_index": swept_idx,
                    "swept_time": t_swept,
                    "swept_price": swept_price
                }
                liquidity.append(liq_item)
                if is_swept and t_swept and swept_price:
                    sweeps.append({
                        "type": f"{l_type}_SWEEP",
                        "level": lvl,
                        "start_time": t_start,
                        "swept_time": t_swept,
                        "swept_index": int(swept_idx),
                        "swept_price": swept_price,
                        "depth": round(abs(swept_price - lvl), p_dec)
                    })

        # 5. Turtle Soup Swing Sweep detektor (Single-Swing átszúrások)
        sw_high_indices = [p["index"] for p in swing_points if p["type"] == "HIGH"]
        sw_low_indices = [p["index"] for p in swing_points if p["type"] == "LOW"]
        highs = w["high"].values
        lows = w["low"].values
        closes = w["close"].values
        times = w["time"].values if "time" in w.columns else range(w_len)

        for i in range(max(0, w_len - 35), w_len):
            past_h = [idx for idx in sw_high_indices if idx < i]
            if past_h:
                last_h = past_h[-1]
                h_lvl = highs[last_h]
                if highs[i] > h_lvl and closes[i] < h_lvl and (i - last_h) <= 25:
                    sweeps.append({
                        "type": "BSL_SWEEP",
                        "level": float(round(h_lvl, p_dec)),
                        "start_time": str(times[last_h]),
                        "swept_time": str(times[i]),
                        "swept_index": int(i),
                        "swept_price": float(round(highs[i], p_dec)),
                        "depth": float(round(highs[i] - h_lvl, p_dec))
                    })
            past_l = [idx for idx in sw_low_indices if idx < i]
            if past_l:
                last_l = past_l[-1]
                l_lvl = lows[last_l]
                if lows[i] < l_lvl and closes[i] > l_lvl and (i - last_l) <= 25:
                    sweeps.append({
                        "type": "SSL_SWEEP",
                        "level": float(round(l_lvl, p_dec)),
                        "start_time": str(times[last_l]),
                        "swept_time": str(times[i]),
                        "swept_index": int(i),
                        "swept_price": float(round(lows[i], p_dec)),
                        "depth": float(round(l_lvl - lows[i], p_dec))
                    })

        if sweeps:
            sweeps.sort(key=lambda s: int(s.get("swept_index", -1)))
        sweep_dir = 0
        if sweeps:
            last_sw_item = sweeps[-1]
            sw_idx_last = int(last_sw_item.get("swept_index", -1))
            if sw_idx_last >= 0 and (w_len - 1 - sw_idx_last) <= 10:
                sw_t = str(last_sw_item.get("type", ""))
                if "SSL" in sw_t:
                    sweep_dir = 1
                elif "BSL" in sw_t:
                    sweep_dir = -1

        # 6. Previous Day High & Low (PDH / PDL) kinyerése a teljes adathalmazból
        pdh_pdl = {}
        try:
            if len(df_work) >= 120 and "time" in df_work.columns:
                df_ts = df_work.copy()
                df_ts["dt"] = _to_datetime_series(df_ts["time"])
                df_ts["date"] = df_ts["dt"].dt.date
                dates = df_ts["date"].unique()
                if len(dates) >= 2:
                    prev_date = dates[-2]
                    prev_day_df = df_ts[df_ts["date"] == prev_date]
                    if not prev_day_df.empty:
                        pdh_pdl = {
                            "pdh": float(round(prev_day_df["high"].max(), p_dec)),
                            "pdl": float(round(prev_day_df["low"].min(), p_dec))
                        }
        except Exception:
            pass

        # 7. Breaker Blocks (BB Swap Zónák) keresése a swing pontok és stop run-ok alapján
        breaker_blocks = []
        if len(swing_points) >= 4:
            for s_i in range(len(swing_points) - 3):
                p1 = swing_points[s_i]
                p2 = swing_points[s_i + 1]
                p3 = swing_points[s_i + 2]

                # Bullish Breaker: L1 -> H -> L2 (ahol L2 < L1: SSL sweep/stop run), majd az ár áttöri H-t
                if p1["type"] == "LOW" and p2["type"] == "HIGH" and p3["type"] == "LOW":
                    if p3["level"] < p1["level"]:  # Stop run
                        h_lvl = p2["level"]
                        h_idx = p2["index"]
                        p3_idx = p3["index"]
                        breaks = [bi for bi in range(p3_idx + 1, w_len) if w["close"].iloc[bi] > h_lvl]
                        if breaks:
                            brk_i = breaks[0]
                            b_top = float(w["high"].iloc[h_idx])
                            b_bot = float(w["low"].iloc[h_idx])
                            ce_lvl = float(round((b_top + b_bot) / 2.0, p_dec))
                            t_brk = str(w["time"].iloc[brk_i]) if "time" in w.columns else str(w["time"].iloc[h_idx])
                            breaker_blocks.append({
                                "type": "BULLISH_SWAP_BB",
                                "name": "Bullish Breaker",
                                "index": int(h_idx),
                                "top": float(round(b_top, p_dec)),
                                "bottom": float(round(b_bot, p_dec)),
                                "ce": ce_lvl,
                                "start_time": t_brk,
                                "end_time": t_chart_end,
                                "is_active": (curr_price >= b_bot)
                            })

                # Bearish Breaker: H1 -> L -> H2 (ahol H2 > H1: BSL sweep/stop run), majd az ár letöri L-t
                elif p1["type"] == "HIGH" and p2["type"] == "LOW" and p3["type"] == "HIGH":
                    if p3["level"] > p1["level"]:  # Stop run
                        l_lvl = p2["level"]
                        l_idx = p2["index"]
                        p3_idx = p3["index"]
                        breaks = [bi for bi in range(p3_idx + 1, w_len) if w["close"].iloc[bi] < l_lvl]
                        if breaks:
                            brk_i = breaks[0]
                            b_top = float(w["high"].iloc[l_idx])
                            b_bot = float(w["low"].iloc[l_idx])
                            ce_lvl = float(round((b_top + b_bot) / 2.0, p_dec))
                            t_brk = str(w["time"].iloc[brk_i]) if "time" in w.columns else str(w["time"].iloc[l_idx])
                            breaker_blocks.append({
                                "type": "BEARISH_SWAP_BB",
                                "name": "Bearish Breaker",
                                "index": int(l_idx),
                                "top": float(round(b_top, p_dec)),
                                "bottom": float(round(b_bot, p_dec)),
                                "ce": ce_lvl,
                                "start_time": t_brk,
                                "end_time": t_chart_end,
                                "is_active": (curr_price <= b_top)
                            })

        # Összesített Swap Zónák időrendben
        swap_zones = sorted(inversion_fvgs + breaker_blocks, key=lambda x: x["index"])

        # 8. UNICORN Modell Detektor (A++ Konfluencia: Breaker Block + Nested FVG)
        unicorns = []
        for bb in breaker_blocks:
            bb_top = bb["top"]
            bb_bot = bb["bottom"]
            bb_type = bb["type"]
            for fvg in micro_fvgs:
                f_top = fvg["top"]
                f_bot = fvg["bottom"]
                f_type = fvg["type"]
                overlap_top = min(bb_top, f_top)
                overlap_bot = max(bb_bot, f_bot)
                if overlap_top > overlap_bot:
                    is_bull = "BULLISH" in bb_type and "BULLISH" in f_type
                    is_bear = "BEARISH" in bb_type and "BEARISH" in f_type
                    if is_bull or is_bear:
                        ce_uni = float(round((overlap_top + overlap_bot) / 2.0, p_dec))
                        u_type = "BULLISH_UNICORN" if is_bull else "BEARISH_UNICORN"
                        unicorns.append({
                            "type": u_type,
                            "name": "Bullish Unicorn" if is_bull else "Bearish Unicorn",
                            "top": float(round(overlap_top, p_dec)),
                            "bottom": float(round(overlap_bot, p_dec)),
                            "ce": ce_uni,
                            "start_time": fvg["start_time"],
                            "end_time": t_chart_end,
                            "is_active": (curr_price >= overlap_bot if is_bull else curr_price <= overlap_top)
                        })

        # 9. Asian Range (Ázsiai Sáv: Asia High & Asia Low) kinyerése
        asian_range = {}
        try:
            if "time" in df_work.columns:
                df_work_ts = df_work.copy()
                df_work_ts["dt"] = _to_datetime_series(df_work_ts["time"])
                df_work_ts["date"] = df_work_ts["dt"].dt.date
                today = df_work_ts["date"].iloc[-1]
                asia_bars = df_work_ts[(df_work_ts["date"] == today) & (df_work_ts["dt"].dt.hour >= 0) & (df_work_ts["dt"].dt.hour < 6)]
                if len(asia_bars) < 5 and len(df_work_ts["date"].unique()) >= 2:
                    prev_day = df_work_ts["date"].unique()[-2]
                    asia_bars = df_work_ts[(df_work_ts["date"] == prev_day) & (df_work_ts["dt"].dt.hour >= 0) & (df_work_ts["dt"].dt.hour < 6)]

                if len(asia_bars) >= 5:
                    a_high = float(round(asia_bars["high"].max(), p_dec))
                    a_low = float(round(asia_bars["low"].min(), p_dec))
                    asian_range = {
                        "asia_high": a_high,
                        "asia_low": a_low,
                        "start_time": str(asia_bars["time"].iloc[0]),
                        "end_time": t_chart_end,
                        "swept_high": bool(curr_price > a_high or w["high"].max() > a_high),
                        "swept_low": bool(curr_price < a_low or w["low"].min() < a_low)
                    }
        except Exception:
            pass

        # 10. Killzone állapot az aktuális gyertya idejéből (CET / Szerver idő)
        killzone_status = "OFF-HOURS"
        try:
            if "time" in w.columns:
                last_dt = _to_datetime_scalar(w["time"].iloc[-1])
                hr = last_dt.hour
                minute = last_dt.minute
                t_float = hr + minute / 60.0
                if 8.0 <= t_float < 11.0:
                    killzone_status = "LONDON OPEN KZ"
                elif 11.0 <= t_float < 13.0:
                    killzone_status = "LONDON LUNCH"
                elif 13.0 <= t_float < 16.0:
                    killzone_status = "NY OPEN KZ"
                elif 16.0 <= t_float < 17.0:
                    killzone_status = "LONDON CLOSE KZ"
                elif 1.0 <= t_float < 6.0:
                    killzone_status = "ASIA KZ"
                else:
                    killzone_status = "OFF-HOURS"
        except Exception:
            pass

        # 11. Displacement detektor (Energetikus intézményi gyertya)
        displacements = []
        if w_len >= 15:
            body_sizes = np.abs(w["close"].values - w["open"].values)
            avg_body = float(np.mean(body_sizes[-20:])) if len(body_sizes) >= 20 else float(np.mean(body_sizes))
            for i in range(max(0, w_len - 15), w_len):
                if avg_body > 0 and body_sizes[i] >= 2.0 * avg_body:
                    is_bull = w["close"].iloc[i] > w["open"].iloc[i]
                    t_disp = str(w["time"].iloc[i]) if "time" in w.columns else ""
                    displacements.append({
                        "index": int(i),
                        "time": t_disp,
                        "direction": "BULLISH" if is_bull else "BEARISH",
                        "size": float(round(body_sizes[i], p_dec)),
                        "level": float(w["high"].iloc[i] if is_bull else w["low"].iloc[i])
                    })

        # Helyi bias meghatározása: valósidejű, nem-újrarajzoló ZLEMA+ADX+Slope+Pivot motor
        local_bias = _compute_realtime_trend_bias(df_work, w_len, curr_price)

        # Csak a releváns aktív (unmitigated) elemeket tartjuk meg a chartra
        active_obs = [ob for ob in micro_obs if ob["is_active"]]
        active_fvgs = [fvg for fvg in micro_fvgs if fvg["is_active"]]

        # Részletgazdagság szűrés
        high_low_diff = w["high"] - w["low"]
        local_atr = float(high_low_diff.rolling(14).mean().iloc[-1]) if len(high_low_diff) >= 14 else float(high_low_diff.mean())
        if local_atr <= 0 or np.isnan(local_atr):
            local_atr = max(float(w["high"].iloc[-1] - w["low"].iloc[-1]), curr_price * 0.0002, 1e-5)

        # Attach normalized width_atr metadata to OBs and FVGs (raw top/bottom kept intact)
        for _ob in micro_obs:
            _ob["width_atr"] = float(round(max(0.0, _ob["top"] - _ob["bottom"]) / max(local_atr, 1e-6), 2))
        for _fv in micro_fvgs:
            _fv["width_atr"] = float(round(max(0.0, _fv["top"] - _fv["bottom"]) / max(local_atr, 1e-6), 2))

        # === 12. ICT KNOWLEDGE LIBRARY BŐVÍTÉSEK (MT, RB, VI, BPR, Macro/SB, TDO, 2022 Model) ===
        # 12a. OB Mean Threshold (MT = (open + close) / 2 kizárólag a gyertyatestre!)
        for ob in micro_obs:
            ob_idx = ob.get("index", -1)
            if 0 <= ob_idx < w_len:
                ob_o = float(w["open"].iloc[ob_idx])
                ob_c = float(w["close"].iloc[ob_idx])
                ob["mt"] = float(round(0.5 * (ob_o + ob_c), 5))
            else:
                ob["mt"] = float(round(0.5 * (ob["bottom"] + ob["top"]), 5))

        # 12b. Rejection Blocks (RB — hosszú kanócú fordulópont, a szint a TEST széle, nem a kanóc!)
        rejection_blocks = []
        opens_arr = w["open"].values
        for p in swing_points[-6:]:
            p_idx = p.get("index", -1)
            if not (0 <= p_idx < w_len):
                continue
            po, ph, pl, pc = float(opens_arr[p_idx]), float(highs[p_idx]), float(lows[p_idx]), float(closes[p_idx])
            body = abs(pc - po)
            t_rb = str(times[p_idx]) if "time" in w.columns else t_chart_end
            if p.get("type") == "HIGH":
                u_wick = ph - max(po, pc)
                if u_wick >= max(0.35 * local_atr, 1.3 * body):
                    rb_lvl = max(po, pc)
                    # Csak ha azóta nem zárta át érdemben a test fölött, vagy friss
                    if curr_price <= ph:
                        rejection_blocks.append({
                            "type": "BEARISH_RB",
                            "rb_level": float(round(rb_lvl, 5)),
                            "wick_tip": float(round(ph, 5)),
                            "start_time": t_rb,
                            "end_time": t_chart_end,
                        })
            elif p.get("type") == "LOW":
                l_wick = min(po, pc) - pl
                if l_wick >= max(0.35 * local_atr, 1.3 * body):
                    rb_lvl = min(po, pc)
                    if curr_price >= pl:
                        rejection_blocks.append({
                            "type": "BULLISH_RB",
                            "rb_level": float(round(rb_lvl, 5)),
                            "wick_tip": float(round(pl, 5)),
                            "start_time": t_rb,
                            "end_time": t_chart_end,
                        })

        # 12c. Volume Imbalance (VI — test-test rés két szomszédos gyertya között)
        volume_imbalances = []
        for i in range(max(1, w_len - 25), w_len):
            c_prev = float(closes[i - 1])
            o_cur = float(opens_arr[i])
            gap = abs(o_cur - c_prev)
            if gap >= 0.08 * local_atr:
                vi_bot = min(c_prev, o_cur)
                vi_top = max(c_prev, o_cur)
                is_bull_vi = o_cur > c_prev
                # Aktív, ha a későbbi testek nem töltötték ki teljesen
                filled = False
                for j in range(i + 1, w_len):
                    b_lo = min(float(opens_arr[j]), float(closes[j]))
                    b_hi = max(float(opens_arr[j]), float(closes[j]))
                    if is_bull_vi and b_lo <= vi_bot:
                        filled = True
                        break
                    if (not is_bull_vi) and b_hi >= vi_top:
                        filled = True
                        break
                if not filled:
                    t_vi = str(times[i]) if "time" in w.columns else t_chart_end
                    volume_imbalances.append({
                        "type": "BULLISH_VI" if is_bull_vi else "BEARISH_VI",
                        "bottom": float(round(vi_bot, 5)),
                        "top": float(round(vi_top, 5)),
                        "start_time": t_vi,
                        "end_time": t_chart_end,
                    })

        # 12d. Balanced Price Range (BPR — egymást átfedő ellentétes FVG/IFVG zónák)
        bpr_zones = []
        bull_fvgs_all = [f for f in micro_fvgs if f.get("type") == "BULLISH_FVG"]
        bear_fvgs_all = [f for f in micro_fvgs if f.get("type") == "BEARISH_FVG"]
        for bf in bull_fvgs_all[-6:]:
            for sf in bear_fvgs_all[-6:]:
                ov_bot = max(bf["bottom"], sf["bottom"])
                ov_top = min(bf["top"], sf["top"])
                if ov_top > ov_bot and (ov_top - ov_bot) >= 0.1 * local_atr:
                    bpr_zones.append({
                        "bottom": float(round(ov_bot, 5)),
                        "top": float(round(ov_top, 5)),
                        "ce": float(round(0.5 * (ov_bot + ov_top), 5)),
                        "start_time": max(bf.get("start_time", ""), sf.get("start_time", "")) or t_chart_start,
                        "end_time": t_chart_end,
                    })

        # 12e. ICT Macro Times, Silver Bullet & True Day Open (00:00 NY = 06:00 CET)
        ict_time_context = {"macro_window": None, "silver_bullet": None, "tdo_price": None, "ny0830_price": None}
        try:
            if "time" in w.columns and len(w) > 0:
                last_dt = _to_datetime_scalar(w["time"].iloc[-1])
                # CET/CEST -> NY (CET - 6h)
                ny_dt = last_dt - pd.Timedelta(hours=6)
                ny_hhmm = ny_dt.hour * 60 + ny_dt.minute
                macros_ny = [
                    (50, 70, "London Early Macro (00:50-01:10 NY)"),
                    (170, 190, "London Open Macro (02:50-03:10 NY)"),
                    (590, 610, "NY Pre-Open Macro (09:50-10:10 NY)"),
                    (830, 850, "NY 1st PM Macro (13:50-14:10 NY)"),
                    (890, 910, "NY Mid PM Macro (14:50-15:10 NY)"),
                ]
                for s_m, e_m, m_name in macros_ny:
                    if s_m <= ny_hhmm < e_m:
                        ict_time_context["macro_window"] = m_name
                        break
                sb_ny = [
                    (180, 240, "London SB (03:00-04:00 NY)"),
                    (600, 660, "NY AM SB (10:00-11:00 NY)"),
                    (840, 900, "NY PM SB (14:00-15:00 NY)"),
                ]
                for s_m, e_m, sb_name in sb_ny:
                    if s_m <= ny_hhmm < e_m:
                        ict_time_context["silver_bullet"] = sb_name
                        break

                if "time" in df_work.columns and len(df_work) >= 30:
                    dt_all = _to_datetime_series(df_work["time"]) - pd.Timedelta(hours=6)
                    today_ny = ny_dt.date()
                    day_rows = df_work[dt_all.dt.date == today_ny]
                    if not day_rows.empty:
                        ict_time_context["tdo_price"] = float(round(day_rows["open"].iloc[0], 5))
                        dt_day = _to_datetime_series(day_rows["time"]) - pd.Timedelta(hours=6)
                        ny830 = day_rows[(dt_day.dt.hour == 8) & (dt_day.dt.minute >= 30)]
                        if not ny830.empty:
                            ict_time_context["ny0830_price"] = float(round(ny830["open"].iloc[0], 5))
        except Exception:
            pass

        # 12f. ICT 2022 Model Detektor (Sweep -> MSS/CHoCH + Displacement -> Aktív FVG)
        ict_2022_model = None
        if sweeps and structure_events and active_fvgs:
            last_sw = sweeps[-1]
            last_st = structure_events[-1]
            if ("SSL" in last_sw.get("type", "") and last_st.get("direction") == "BULLISH" and any(f.get("type") == "BULLISH_FVG" for f in active_fvgs)):
                ict_2022_model = {"direction": "BULLISH", "label": "🎯 2022 MODEL (SSL+MSS+FVG)"}
            elif ("BSL" in last_sw.get("type", "") and last_st.get("direction") == "BEARISH" and any(f.get("type") == "BEARISH_FVG" for f in active_fvgs)):
                ict_2022_model = {"direction": "BEARISH", "label": "🎯 2022 MODEL (BSL+MSS+FVG)"}

        if detail_level == "alap":
            # ALAP (Minimum): Csak a legfrissebb aktív bika és medve OB és 1 db legközelebbi aktív FVG
            b_active = [b for b in active_obs if b.get("type") == "BULLISH_OB"]
            m_active = [b for b in active_obs if b.get("type") == "BEARISH_OB"]
            active_obs = (b_active[:1] if b_active else []) + (m_active[:1] if m_active else [])
            active_fvgs = active_fvgs[:1] if active_fvgs else []
            sweeps = sweeps[-1:] if sweeps else []
            structure_events = structure_events[-2:] if structure_events else []
        elif detail_level == "filtered":
            active_obs = [ob for ob in active_obs if ob.get("strength", 50.0) >= 55.0]
            active_fvgs = [fvg for fvg in active_fvgs if fvg.get("gap_size", 0.0) >= 0.4 * local_atr]

        # === 10. MÚLTBELI MAKRO HORGONYOK (DRAW ON LIQUIDITY - DOL) RAY-CASTING ===
        # A teljes rendelkezésre álló történetből (full_df vagy df_work) származtatott szintek
        anchor_df = full_df if (full_df is not None and not full_df.empty) else df_work
        macro_anchors = cls.scan_macro_anchors(anchor_df, curr_p=curr_price, lookback_mode=lookback_mode)

        # Kompatibilitási és kiterjesztett macro_targets dict
        macro_targets = {
            "ceiling": macro_anchors["ceilings"][0] if macro_anchors["ceilings"] else None,
            "floor": macro_anchors["floors"][0] if macro_anchors["floors"] else None,
            "ceilings": macro_anchors["ceilings"],
            "floors": macro_anchors["floors"],
            "horizon_high": macro_anchors["horizon_high"],
            "horizon_low": macro_anchors["horizon_low"],
            "horizon_label": macro_anchors["horizon_label"],
        }

        polars_pred = run_polars_prediction(df_work, swing_length=eff_swing)

        out = {
            "local_bias": local_bias,
            "polars_prediction": polars_pred,
            "local_high": local_high,
            "local_low": local_low,
            "current_price": curr_price,
            "window_bars": w_len,
            "order_blocks": sorted(active_obs, key=lambda x: x["index"], reverse=True),
            "all_order_blocks": micro_obs,
            "fair_value_gaps": sorted(active_fvgs, key=lambda x: x["index"], reverse=True),
            "all_fair_value_gaps": micro_fvgs,
            "structure_events": structure_events[-5:],
            "swing_points": swing_points,
            "liquidity": liquidity,
            "sweeps": sweeps,
            "sweep_dir": int(sweep_dir),
            "pdh_pdl": pdh_pdl,
            "swap_zones": swap_zones[-6:],
            "inversion_fvgs": inversion_fvgs[-4:],
            "breaker_blocks": breaker_blocks[-4:],
            "unicorns": unicorns[-3:],
            "asian_range": asian_range,
            "killzone_status": killzone_status,
            "displacements": displacements[-3:],
            "rejection_blocks": rejection_blocks[-4:],
            "volume_imbalances": volume_imbalances[-4:],
            "bpr_zones": bpr_zones[-3:],
            "ict_time_context": ict_time_context,
            "ict_2022_model": ict_2022_model,
            "macro_targets": macro_targets,
            "macro_anchors": macro_anchors,
            "lookback_mode": lookback_mode,
            "detail_level": detail_level
        }
        state_pred = evaluate_chart_state(w, out, curr_price)
        out["state_prediction"] = state_pred
        out["chart_direction"] = state_pred.get("direction", "WAIT")
        # Keep out["local_bias"] decoupled as the structural _compute_realtime_trend_bias() output
        return out
