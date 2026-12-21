"""
htf_advisor csomag
==================
Diszkrecionális szemléletű, több-idősíkos (HTF: M15, H1, H4, D1) makro technikai döntéstámogató motor.
Részei:
- smc_engine: Smart Money Concepts (BOS, CHoCH, Order Blockok, Fair Value Gapek, Daily Bias)
- fibo_engine: Dinamikus heti/napi Fibonacci szintek (0.5 Equilibrium, 0.618 OTE)
- retest_watcher: Kulcsszintek visszatesztelésének valós idejű követése
- htf_coordinator: Központi vezérlő és snapshot készítő
- chart_overlay_layer: Vékony réteg a Python TradingView Charthoz (ki/bekapcsolható zónák)
"""

__version__ = "1.0.0"
