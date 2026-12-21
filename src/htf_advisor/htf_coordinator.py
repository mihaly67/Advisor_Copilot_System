"""
htf_coordinator.py
==================
A HTF Macro Chart Advisor központi vezérlő és koordináló modulja.
Felelőssége:
- Adatok beolvasása (history_init.csv vagy élő bar stream)
- Az almotorok (SMC, Fibonacci, Retest) párhuzamos összehangolása
- Egységes HTF Snapshot adatcsomag előállítása a TV Chart és az Advisor számára
- Standalone CLI tesztelhetőség
"""

import os
import sys
import json
import time
from datetime import datetime
from typing import Dict, Any, Optional
import pandas as pd

from .smc_engine import SMCEngine
from .fibo_engine import FibonacciEngine
from .retest_watcher import RetestWatcher


class HTFMacroCoordinator:
    """A HTF makro elemzés központi koordinátora."""

    def __init__(self, symbol: str = "EURUSD", point_value: Optional[float] = None):
        self.symbol = symbol.upper()
        if point_value is not None:
            self.point_value = point_value
        elif "XAU" in self.symbol or "GOLD" in self.symbol:
            self.point_value = 0.1      # 1 pip = 0.10 USD
        elif any(k in self.symbol for k in ["US500", "SP500"]):
            self.point_value = 1.0      # 1 pont = 1.0 index pont
        elif "BTC" in self.symbol:
            self.point_value = 1.0
        else:
            self.point_value = 0.0001   # EURUSD 1 pip = 0.0001

    def run_analysis(
        self,
        df_m1: pd.DataFrame,
        current_price: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Teljes HTF makro analízis futtatása az M1 adatokon.
        """
        if df_m1.empty:
            return {"error": "Üres adathalmaz"}

        df_work = df_m1.copy()
        df_work.columns = [c.lower() for c in df_work.columns]

        curr_p = current_price if current_price is not None else float(df_work["close"].iloc[-1])

        # 1. SMC Elemzés (1 órás és 4 órás resample)
        smc_h1 = SMCEngine.analyze(df_work, htf="1h")
        bias = smc_h1.get("daily_bias", "NEUTRAL")

        # 2. Heti Fibonacci Elemzés trendirány-tudatosan (Bullish vs Bearish Retracement)
        fibo_data = FibonacciEngine.calculate_weekly_fibo(
            df_work,
            lookback_bars=None,  # 48 órás aktív swing
            current_price=curr_p,
            bias=bias
        )

        # 3. Visszatesztelés és közelség értékelése
        retest_data = RetestWatcher.evaluate(
            current_price=curr_p,
            order_blocks=smc_h1.get("order_blocks", []),
            fair_value_gaps=smc_h1.get("fair_value_gaps", []),
            fibo_data=fibo_data,
            point_value=self.point_value
        )

        # 4. Trader-barát szöveges összefoglaló készítése
        bias = smc_h1.get("daily_bias", "NEUTRAL")
        zone = fibo_data.get("market_zone", "EQUILIBRIUM")
        range_pct = fibo_data.get("range_percentage", 50.0)
        retest_st = retest_data.get("retest_state", "IDLE")
        zone_desc = retest_data.get("zone_description", "")
        supp = retest_data.get("nearest_support", {})
        res = retest_data.get("nearest_resistance", {})

        summary = (
            f"🌐 [HTF MACRO {self.symbol}]\n"
            f"• Daily Bias: {bias} (H1/D1 struktúra)\n"
            f"• Heti Sáv: {zone} ({range_pct}%-on, 50% EQ: {fibo_data.get('equilibrium', 0):.5f})\n"
            f"• Visszatesztelés: {retest_st} -> {zone_desc}\n"
            f"• Támasz: {supp.get('name', 'N/A')} (-{supp.get('distance_pips', 0)} pip)\n"
            f"• Ellenállás: {res.get('name', 'N/A')} (+{res.get('distance_pips', 0)} pip)"
        )

        snapshot = {
            "symbol": self.symbol,
            "timestamp": datetime.now().isoformat(),
            "current_price": curr_p,
            "daily_bias": bias,
            "smc": smc_h1,
            "fibo": fibo_data,
            "retest": retest_data,
            "summary_text": summary
        }

        return snapshot

    def run_micro_analysis(
        self,
        df_chart: pd.DataFrame,
        tf_key: str = "1m",
        window_bars: int = 120,
        current_price: Optional[float] = None,
        detail_level: str = "normal",
        lookback_mode: str = "auto",
        full_df: Optional[pd.DataFrame] = None
    ) -> Dict[str, Any]:
        """
        Mikroszintű (Intraday / Zoom / Chart-Timeframe) SMC és Fibo analízis.
        Kizárólag az aktuális idősík lokális ablakán (adaptív impulzus követéssel) fut!
        A makro horgonyokat a full_df-ből vagy a teljes előzményből számolja a megadott lookback_mode szerint.
        """
        if df_chart.empty:
            return {"error": "Üres adathalmaz"}

        df_work = df_chart.copy()
        df_work.columns = [c.lower() for c in df_work.columns]
        curr_p = current_price if current_price is not None else float(df_work["close"].iloc[-1])

        # 1. Mikroszintű SMC analízis a szakkönyvtár alapján (rövid ablaknál swing_len=2)
        swing_len = 2 if window_bars <= 35 else 3
        micro_smc = SMCEngine.analyze_micro(
            df_work,
            window_bars=window_bars,
            swing_len=swing_len,
            detail_level=detail_level,
            lookback_mode=lookback_mode,
            full_df=full_df
        )
        local_bias = micro_smc.get("local_bias", "NEUTRAL")

        # 2. Lokális mikroszintű Fibonacci számítás
        n_w = min(len(df_work), window_bars)
        w_df = df_work.iloc[-n_w:]
        micro_fibo = FibonacciEngine.calculate_micro_fibo(w_df, current_price=curr_p, bias=local_bias)

        # 3. Lokális visszatesztelés és távolságok
        micro_retest = RetestWatcher.evaluate(
            current_price=curr_p,
            order_blocks=micro_smc.get("order_blocks", []),
            fair_value_gaps=micro_smc.get("fair_value_gaps", []),
            fibo_data=micro_fibo,
            point_value=self.point_value
        )

        return {
            "symbol": self.symbol,
            "timeframe": tf_key,
            "timestamp": datetime.now().isoformat(),
            "current_price": curr_p,
            "local_bias": local_bias,
            "smc": micro_smc,
            "fibo": micro_fibo,
            "retest": micro_retest
        }

    @classmethod
    def from_csv(cls, csv_path: str, symbol: str = "EURUSD") -> Dict[str, Any]:
        """Elemzés futtatása közvetlenül egy CSV fájlból (pl. history_init.csv)."""
        if not os.path.exists(csv_path):
            return {"error": f"Fájl nem található: {csv_path}"}
        df = pd.read_csv(csv_path)
        coordinator = cls(symbol=symbol)
        return coordinator.run_analysis(df)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="HTF Macro Chart Advisor Tesztelő")
    parser.add_argument("--csv", type=str, default="/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/history_init.csv", help="history_init.csv útvonal")
    parser.add_argument("--symbol", type=str, default="EURUSD", help="Szimbólum neve")
    args = parser.parse_args()

    print(f"🚀 HTF Macro Advisor indítása: {args.symbol} ({args.csv})...")
    res = HTFMacroCoordinator.from_csv(args.csv, symbol=args.symbol)
    if "error" in res:
        print(f"❌ Hiba: {res['error']}")
        return

    print("\n" + "=" * 65)
    print(res["summary_text"])
    print("=" * 65 + "\n")
    print(f"📊 Aktív Order Blockok ({len(res['smc']['order_blocks'])} db):")
    for ob in res['smc']['order_blocks']:
        print(f"   • [{ob['type']}] {ob['bottom']:.5f} - {ob['top']:.5f} (Erősség: {ob['strength']})")

    print(f"\n📊 Nyitott FVG Rések ({len(res['smc']['fair_value_gaps'])} db):")
    for fvg in res['smc']['fair_value_gaps']:
        print(f"   • [{fvg['type']}] {fvg['bottom']:.5f} - {fvg['top']:.5f} (Méret: {fvg['gap_size']:.5f})")

    print(f"\n📐 Heti Fibonacci Szintek:")
    for k, v in res['fibo']['levels'].items():
        print(f"   • {k}: {v:.5f}")


if __name__ == "__main__":
    main()
