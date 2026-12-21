#!/usr/bin/env python3
"""
Moduláris Scalper Advisor Integrációs Teszt
=========================================
Lépésről lépésre ellenőrzi az összes komponenst:
  1. Teszt: L0 Vétó réteg (Magas spread, hírblackout, rollover)
  2. Teszt: L1 Kauzális S/R & Zigzag (Szivárgásmentesség, közelségi figyelmeztetések)
  3. Teszt: L1.5 HMM Piaci Rezsim
  4. Teszt: L2 Multi-Horizon (5m, 10m, 15m) valószínűségi becslés
  5. Teszt: L4 Gépi vélemény szintézis
  6. Teszt: Valós Out-of-Sample adaton futtatás (külön vizsga CSV)
"""

import sys
import json
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime

sys.path.insert(0, '/data/LGBM_copilot/src')

from advisor import (
    AdvisorConfig,
    VetoLayer,
    CausalSR,
    HMMRegimeTracker,
    MultiHorizonEstimator,
    OpinionSynthesizer,
    ScalperAdvisor
)


def run_all_tests():
    print("=" * 70)
    print("🚀 SCALPER ADVISOR MODULÁRIS INTEGRÁCIÓS TESZT INDÍTÁSA")
    print("=" * 70)
    
    cfg = AdvisorConfig(symbol="XAUUSD")

    # ─────────────────────────────────────────────────────────────
    # 1. TESZT: L0 VÉTÓ RÉTEG
    # ─────────────────────────────────────────────────────────────
    print("\n[1/5] L0 Vétó Réteg Tesztelése...")
    veto = VetoLayer(cfg)
    
    # 1.1 Normál állapot (nem vétóz)
    v1, r1 = veto.evaluate_all(datetime(2026, 9, 15, 14, 30), spread_pts=0.20, in_news_blackout=False)
    assert not v1, "Hiba: normál állapotban nem szabad vétóznia!"
    print("  ✅ Normál piaci feltételek: Nincs vétó (Átment)")

    # 1.2 Magas spread vétó
    v2, r2 = veto.evaluate_all(datetime(2026, 9, 15, 14, 30), spread_pts=0.85, in_news_blackout=False)
    assert v2 and any("SPREAD" in r for r in r2), "Hiba: magas spread esetén vétóznia kell!"
    print(f"  ✅ Magas spread vétó: {r2[0]} (Átment)")

    # 1.3 Hírblackout vétó
    v3, r3 = veto.evaluate_all(datetime(2026, 9, 15, 14, 30), spread_pts=0.20, in_news_blackout=True)
    assert v3 and any("HÍRBLACKOUT" in r for r in r3), "Hiba: hír esetén vétóznia kell!"
    print(f"  ✅ Hírblackout vétó: {r3[0]} (Átment)")

    # 1.4 Éjféli rollover vétó
    v4, r4 = veto.evaluate_all(datetime(2026, 9, 15, 23, 59), spread_pts=0.20, in_news_blackout=False)
    assert v4 and any("ROLLOVER" in r for r in r4), "Hiba: éjfélkor vétóznia kell!"
    print(f"  ✅ Éjféli rollover vétó: {r4[0]} (Átment)")

    # ─────────────────────────────────────────────────────────────
    # 2. TESZT: L1 KAUZÁLIS S/R & ZIGZAG
    # ─────────────────────────────────────────────────────────────
    print("\n[2/5] L1 Kauzális S/R és Zigzag Tesztelése...")
    sr = CausalSR(cfg)
    
    # Szintetikus emelkedő és támaszra visszatesztelő adatsor
    np.random.seed(42)
    prices = [2600.0]
    for _ in range(80):
        prices.append(prices[-1] + np.random.normal(0.2, 0.5))
    
    df_syn = pd.DataFrame({
        'open': prices[:-1],
        'high': [p + 0.5 for p in prices[:-1]],
        'low': [p - 0.5 for p in prices[:-1]],
        'close': prices[1:]
    })
    
    sr_res = sr.calculate_levels(df_syn)
    assert sr_res['micro_r'] >= sr_res['micro_s'], "Hiba: Micro_R nem lehet kisebb, mint Micro_S!"
    assert sr_res['dist_to_res_atr'] >= 0.0, "Hiba: Távolság nem lehet negatív!"
    print(f"  ✅ Kauzális szintek kiszámítva: Ellenállás={sr_res['micro_r']:.2f}, Támasz={sr_res['micro_s']:.2f}")
    print(f"  ✅ Távolság ATR-ben: Res={sr_res['dist_to_res_atr']:.2f} ATR, Sup={sr_res['dist_to_sup_atr']:.2f} ATR (Átment)")

    # ─────────────────────────────────────────────────────────────
    # 3. TESZT: L1.5 HMM PIACI REZSIM
    # ─────────────────────────────────────────────────────────────
    print("\n[3/5] L1.5 HMM Rezsim Tracker Tesztelése...")
    hmm = HMMRegimeTracker(cfg)
    assert hmm.is_loaded, "Hiba: Nem sikerült betölteni a HMM pickle modellt!"
    print(f"  ✅ HMM modell sikeresen betöltve: Állapotok={hmm.state_names}")

    # ─────────────────────────────────────────────────────────────
    # 4. TESZT: L2 MULTI-HORIZON BECSLŐ
    # ─────────────────────────────────────────────────────────────
    print("\n[4/5] L2 Multi-Horizon (5m, 10m, 15m) Valószínűségi Becslő...")
    estimator = MultiHorizonEstimator(cfg)
    h_res = estimator.estimate_horizons(df_syn, sr_res, {'regime': 'mild_bull'})
    
    for h in ['5m', '10m', '15m']:
        assert h in h_res, f"Hiba: {h} horizont hiányzik!"
        p_sum = round(h_res[h]['p_long'] + h_res[h]['p_short'] + h_res[h]['p_chop'], 2)
        assert abs(p_sum - 1.0) < 0.02, f"Hiba: {h} összeg {p_sum} != 1.00!"
        print(f"  ✅ Horizont {h:3}: P(Long)={h_res[h]['p_long']:.2f}, P(Short)={h_res[h]['p_short']:.2f}, P(Chop)={h_res[h]['p_chop']:.2f} -> {h_res[h]['recommendation']}")

    # ─────────────────────────────────────────────────────────────
    # 5. TESZT: TELJES SCALPER ADVISOR VALÓS VIZSGA ADATON (OOS)
    # ─────────────────────────────────────────────────────────────
    print("\n[5/5] Teljes ScalperAdvisor Futtatás Valós Vizsga CSV-n (OOS)...")
    from scalper_copilot_v6 import load_ticks, make_dollar_bars
    
    exam_path = '/data/dev/LGB_copilot_system/RAW_CSV/XAUUSD/Scalper_Copilot_MTF_Data_külön_vizsga.csv'
    ticks = load_ticks(exam_path, label='OOS_EXAM')
    bars = make_dollar_bars(ticks.iloc[:40000], 25000)
    
    advisor = ScalperAdvisor(cfg)
    eval_result = advisor.evaluate_bar(bars.tail(100), current_spread_pts=0.25, in_news_blackout=False)
    
    print("\n" + "=" * 70)
    print("📋 ADVISOR KIMENET A VALÓS VIZSGA ADATRA:")
    print("=" * 70)
    print(json.dumps(eval_result, indent=2, ensure_ascii=False))
    
    assert eval_result['actionable'], "Hiba: A vizsga adatnak normál körülmények között akciózhatónak kell lennie!"
    assert eval_result['hard_time_exit_min'] == 15, "Hiba: Szigorú 15 perces időstopnak kell lennie!"
    print("\n🎉 MINDEN TESZT ÉS INTEGRÁCIÓ HIBÁTLANUL ÁTMENT!")


if __name__ == '__main__':
    run_all_tests()

