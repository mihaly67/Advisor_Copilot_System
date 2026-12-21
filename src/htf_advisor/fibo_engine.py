"""
fibo_engine.py
==============
Fibonacci szintek és heti/napi árfolyam-zónák tiszta számítási motorja.
A szakkönyvtár (Fibonacci_Retracement_in_Stockmarket és smartmoneyconcepts)
szabályai alapján, trendirány-tudatos (Bullish vs Bearish Retracement) modellben.

Felelőssége:
- Releváns aktív piaci swing azonosítása (az utolsó 24-48 óra vagy H1 strukturális swing)
- Irányfüggő Fibonacci szintek kalkulációja:
  * BULLISH TREND (felfelé impulzus után lefelé korrekció):
    0.0% = High, 50% = EQ, 61.8%-70.5% = Vételi OTE támasz a diszkontban (High - ratio * Range)
  * BEARISH TREND (lefelé impulzus után felfelé korrekció):
    0.0% = Low, 50% = EQ, 61.8%-70.5% = Eladási OTE ellenállás a prémiumban (Low + ratio * Range)
- Prémium / Diszkont sávok és határok meghatározása
- Golden Pocket OTE SÁV határok (0.618 - 0.705)
"""

from typing import Dict, Any, Optional
import numpy as np
import pandas as pd


class FibonacciEngine:
    """Fibonacci szintek és prémium/diszkont zónák kalkulátora."""

    FIBO_RATIOS = {
        "level_0": 0.0,
        "level_236": 0.236,
        "level_382": 0.382,
        "level_500": 0.500,       # Equilibrium (50%)
        "level_618_ote": 0.618,   # Golden Pocket / OTE
        "level_705_ote": 0.705,   # ICT Deep OTE
        "level_786": 0.786,
        "level_100": 1.0
    }

    @classmethod
    def calculate_weekly_fibo(
        cls,
        df: pd.DataFrame,
        lookback_bars: Optional[int] = None,
        current_price: Optional[float] = None,
        bias: str = "NEUTRAL"
    ) -> Dict[str, Any]:
        """
        Trendirány-tudatos Fibonacci szintek és sávok kiszámítása.
        Ha lookback_bars nincs megadva, az utolsó legfeljebb 2880 M1 gyertyát (48 óra)
        vizsgálja a legfrissebb aktív swing azonosításához.
        """
        if df.empty:
            return {}

        actual_lookback = lookback_bars if lookback_bars is not None else 2880
        df_target = df.iloc[-actual_lookback:] if len(df) > actual_lookback else df

        highest_high = float(df_target["high"].max())
        lowest_low = float(df_target["low"].min())
        price_range = highest_high - lowest_low

        if price_range <= 0:
            price_range = 1e-5

        curr_p = current_price if current_price is not None else float(df_target["close"].iloc[-1])
        eq_price = float(round((highest_high + lowest_low) / 2.0, 5))

        # Irányfüggő Fibonacci szintek számítása
        is_bearish = (bias == "BEARISH") or (bias == "NEUTRAL" and curr_p < eq_price)
        levels = {}

        if is_bearish:
            # Csökkenő trend (Downtrend): az ár a mélypontról korrigál felfelé az ellenállások felé
            # 0.0% = Low, 100.0% = High
            # OTE eladási szintek a Low felett vannak (Low + ratio * price_range)
            for name, ratio in cls.FIBO_RATIOS.items():
                price_at_ratio = lowest_low + (ratio * price_range)
                levels[name] = float(round(price_at_ratio, 5))
            ote_lower = levels["level_618_ote"]
            ote_upper = levels["level_705_ote"]
            retracement_direction = "BEARISH_PULLBACK"
        else:
            # Emelkedő trend (Uptrend): az ár a csúcsról korrigál lefelé a támaszok felé
            # 0.0% = High, 100.0% = Low
            # OTE vételi szintek a High alatt vannak (High - ratio * price_range)
            for name, ratio in cls.FIBO_RATIOS.items():
                price_at_ratio = highest_high - (ratio * price_range)
                levels[name] = float(round(price_at_ratio, 5))
            ote_lower = levels["level_705_ote"]
            ote_upper = levels["level_618_ote"]
            retracement_direction = "BULLISH_RETRACEMENT"

        # Zóna besorolás az aktuális ár alapján
        if curr_p > eq_price:
            market_zone = "PREMIUM"   # Eladási kedvezmény zóna
        elif curr_p < eq_price:
            market_zone = "DISCOUNT"  # Vételi kedvezmény zóna
        else:
            market_zone = "EQUILIBRIUM"

        # OTE zóna ellenőrzés
        ote_min = min(ote_lower, ote_upper)
        ote_max = max(ote_lower, ote_upper)
        in_golden_pocket = (ote_min <= curr_p <= ote_max)

        # Helyzet a tartományban százalékban (0-100%)
        range_pct = float(round(((curr_p - lowest_low) / price_range) * 100, 1))

        # Explicit SÁVOK (Zones) szótára
        zones = {
            "premium_zone": {
                "top": highest_high,
                "bottom": eq_price,
                "name": "Prémium Sáv (Eladás)"
            },
            "discount_zone": {
                "top": eq_price,
                "bottom": lowest_low,
                "name": "Diszkont Sáv (Vétel)"
            },
            "golden_pocket": {
                "top": ote_max,
                "bottom": ote_min,
                "name": f"Fibo OTE Sáv ({ote_min:.2f} - {ote_max:.2f})"
            }
        }

        return {
            "swing_high": highest_high,
            "swing_low": lowest_low,
            "weekly_high": highest_high,
            "weekly_low": lowest_low,
            "price_range": float(round(price_range, 5)),
            "current_price": curr_p,
            "levels": levels,
            "market_zone": market_zone,
            "in_golden_pocket": in_golden_pocket,
            "range_percentage": range_pct,
            "equilibrium": eq_price,
            "ote_618": levels["level_618_ote"],
            "ote_705": levels["level_705_ote"],
            "ote_min": ote_min,
            "ote_max": ote_max,
            "retracement_direction": retracement_direction,
            "zones": zones
        }

    @classmethod
    def calculate_micro_fibo(
        cls,
        df_window: pd.DataFrame,
        current_price: Optional[float] = None,
        bias: str = "NEUTRAL"
    ) -> Dict[str, Any]:
        """
        Mikroszintű (lokális ablak / chart-idősík) trendirány-tudatos Fibonacci kalkuláció.
        Kizárólag az aktuális grafikonablak (pl. 100-120 gyertya) helyi mozgástartományát vizsgálja!
        """
        if df_window.empty:
            return {}

        df_target = df_window.copy()
        df_target = df_target.rename(columns={c: c.lower() for c in df_target.columns})

        highest_high = float(df_target["high"].max())
        lowest_low = float(df_target["low"].min())
        price_range = max(1e-4, highest_high - lowest_low)

        curr_p = current_price if current_price is not None else float(df_target["close"].iloc[-1])
        eq_price = float(round((highest_high + lowest_low) / 2.0, 2))

        is_bearish = (bias == "BEARISH") or (bias == "NEUTRAL" and curr_p < eq_price)
        levels = {}

        if is_bearish:
            # Csökkenő trend (Downtrend): 0.0% = Low, 100.0% = High
            for name, ratio in cls.FIBO_RATIOS.items():
                price_at_ratio = lowest_low + (ratio * price_range)
                levels[name] = float(round(price_at_ratio, 2))
            ote_lower = levels["level_618_ote"]
            ote_upper = levels["level_705_ote"]
            retracement_direction = "BEARISH_PULLBACK"
        else:
            # Emelkedő trend (Uptrend): 0.0% = High, 100.0% = Low
            for name, ratio in cls.FIBO_RATIOS.items():
                price_at_ratio = highest_high - (ratio * price_range)
                levels[name] = float(round(price_at_ratio, 2))
            ote_lower = levels["level_705_ote"]
            ote_upper = levels["level_618_ote"]
            retracement_direction = "BULLISH_RETRACEMENT"

        ote_min = float(round(min(ote_lower, ote_upper), 2))
        ote_max = float(round(max(ote_lower, ote_upper), 2))

        market_zone = "PREMIUM" if curr_p > eq_price else ("DISCOUNT" if curr_p < eq_price else "EQUILIBRIUM")
        range_pct = float(round(((curr_p - lowest_low) / price_range) * 100, 1))

        return {
            "swing_high": highest_high,
            "swing_low": lowest_low,
            "local_high": highest_high,
            "local_low": lowest_low,
            "price_range": float(round(price_range, 2)),
            "current_price": curr_p,
            "levels": levels,
            "market_zone": market_zone,
            "range_percentage": range_pct,
            "equilibrium": eq_price,
            "ote_618": levels["level_618_ote"],
            "ote_705": levels["level_705_ote"],
            "ote_min": ote_min,
            "ote_max": ote_max,
            "retracement_direction": retracement_direction
        }
