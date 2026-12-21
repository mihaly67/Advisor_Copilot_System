"""
test_htf_advisor.py
===================
Integrációs és egységteszt a HTF Macro Advisor modulcsomaghoz.
Teszteli az SMC szakkönyvtár integrációt, a Fibonacci sávokat és a koordinátort.
"""

import sys
import os
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, "/data/LGBM_copilot/src")

from htf_advisor.smc_engine import SMCEngine
from htf_advisor.fibo_engine import FibonacciEngine
from htf_advisor.retest_watcher import RetestWatcher
from htf_advisor.htf_coordinator import HTFMacroCoordinator


class TestHTFAdvisor(unittest.TestCase):

    def setUp(self):
        # 100 darab szintetikus gyertya generálása
        np.random.seed(42)
        n = 100
        dates = pd.date_range("2026-11-20", periods=n, freq="1h")
        
        t = np.linspace(0, 4 * np.pi, n)
        base = 1.0800 + 0.0050 * np.sin(t) + 0.0001 * np.arange(n)
        
        opens = base + np.random.uniform(-0.0005, 0.0005, n)
        closes = base + np.random.uniform(-0.0005, 0.0005, n)
        highs = np.maximum(opens, closes) + np.random.uniform(0.0001, 0.0010, n)
        lows = np.minimum(opens, closes) - np.random.uniform(0.0001, 0.0010, n)
        volumes = np.random.randint(100, 1000, n)
        
        self.df = pd.DataFrame({
            "datetime": dates,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes
        })

    def test_smc_engine_analyze(self):
        smc_res = SMCEngine.analyze(self.df, htf="1h")
        self.assertIn("daily_bias", smc_res)
        self.assertIn(smc_res["daily_bias"], ["BULLISH", "BEARISH", "NEUTRAL"])
        self.assertIn("order_blocks", smc_res)
        self.assertIn("fair_value_gaps", smc_res)
        self.assertIsInstance(smc_res["order_blocks"], list)
        self.assertIsInstance(smc_res["fair_value_gaps"], list)

    def test_fibo_engine_zones(self):
        fibo = FibonacciEngine.calculate_weekly_fibo(self.df)
        self.assertIn("weekly_high", fibo)
        self.assertIn("weekly_low", fibo)
        self.assertIn("levels", fibo)
        self.assertIn("zones", fibo)
        
        zones = fibo["zones"]
        self.assertIn("premium_zone", zones)
        self.assertIn("discount_zone", zones)
        self.assertIn("golden_pocket", zones)
        
        self.assertGreaterEqual(zones["premium_zone"]["top"], zones["premium_zone"]["bottom"])
        self.assertGreaterEqual(zones["discount_zone"]["top"], zones["discount_zone"]["bottom"])
        self.assertGreaterEqual(zones["golden_pocket"]["top"], zones["golden_pocket"]["bottom"])

    def test_retest_watcher(self):
        fibo = FibonacciEngine.calculate_weekly_fibo(self.df)
        obs = [{"type": "BULLISH_OB", "top": 1.0820, "bottom": 1.0800}]
        fvgs = [{"type": "BULLISH_FVG", "top": 1.0830, "bottom": 1.0825}]
        
        # 1. Teszt zónán belül (1.0810)
        retest_in = RetestWatcher.evaluate(
            current_price=1.0810,
            order_blocks=obs,
            fair_value_gaps=fvgs,
            fibo_data=fibo,
            point_value=0.0001
        )
        self.assertIn("retest_state", retest_in)
        self.assertTrue(retest_in["in_active_zone"])

        # 2. Teszt megközelítésre (1.0822 -> közel a támaszhoz)
        retest_app = RetestWatcher.evaluate(
            current_price=1.0822,
            order_blocks=obs,
            fair_value_gaps=fvgs,
            fibo_data=fibo,
            point_value=0.0001
        )
        self.assertIn("APPROACHING", retest_app["retest_state"])

    def test_coordinator_real_data(self):
        coordinator = HTFMacroCoordinator(symbol="EURUSD")
        snapshot = coordinator.run_analysis(self.df)
        self.assertIn("daily_bias", snapshot)
        self.assertIn("summary_text", snapshot)
        self.assertIn("🌐 [HTF MACRO EURUSD]", snapshot["summary_text"])
        print("\n✅ Koordinátor Snapshot Teszt SIKERES:\n" + snapshot["summary_text"])


if __name__ == "__main__":
    unittest.main()
