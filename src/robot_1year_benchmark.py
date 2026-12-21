#!/usr/bin/env python3
"""
robot_1year_benchmark.py
========================
Párhuzamos (40 szálas) 1 éves (525,600 M1 bár) variáns-teszt az ellenséges Bróker-Algó ellen.
"""

import time
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from broker_algo_sim import SimConfig, load_1year_bars, run_1year_sim

_BARS = None


def _init_worker(bars):
    global _BARS
    _BARS = bars


def _run_one(cfg: SimConfig):
    return run_1year_sim(cfg, _BARS, seed=42)


def main():
    t0 = time.time()
    print("📊 1 év (525,600 M1 bár) betöltése a 4 éves BTCUSD CSV-ből...", flush=True)
    bars = load_1year_bars(n_bars=525600)
    print(f"✅ Betöltve {len(bars[0]):,} bár ({time.time()-t0:.2f}s). Variánsok indítása...", flush=True)

    variants = [
        # 1. Fix 0.01 lot + egyedi zárás variánsok (0.15, 0.30, 0.45)
        SimConfig("V1_Fix0.01_TP0.15_Max8", max_pos=8, lot_min=0.01, lot_max=0.01, entry_mode="hybrid", tp_per_001=0.15, basket_tp=0.95),
        SimConfig("V2_Fix0.01_TP0.30_Max8", max_pos=8, lot_min=0.01, lot_max=0.01, entry_mode="hybrid", tp_per_001=0.30, basket_tp=0.95),
        SimConfig("V3_Fix0.01_TP0.45_Max8", max_pos=8, lot_min=0.01, lot_max=0.01, entry_mode="hybrid", tp_per_001=0.45, basket_tp=0.95),

        # 2. Páros Nettó Zárás (nyerő + vesztes >= +$0.10..0.25) - aktív beragadt-tisztítás!
        SimConfig("V4_PairPrune0.10_TP0.25", max_pos=8, lot_min=0.01, lot_max=0.01, entry_mode="hybrid", tp_per_001=0.25, pair_prune_min=0.10, basket_tp=0.95),
        SimConfig("V5_PairPrune0.15_TP0.20", max_pos=10, lot_min=0.01, lot_max=0.01, entry_mode="hybrid", tp_per_001=0.20, pair_prune_min=0.15, basket_tp=1.50),
        SimConfig("V6_PairPrune_Only_Max6", max_pos=6, lot_min=0.01, lot_max=0.01, entry_mode="hybrid", tp_per_001=0.0, pair_prune_min=0.10, basket_tp=0.75),

        # 3. Dinamikus lot (0.01 - 0.05) + Szabad kéz
        SimConfig("V7_DynLot01_05_TP0.15", max_pos=8, lot_min=0.01, lot_max=0.05, entry_mode="hybrid", tp_per_001=0.15, pair_prune_min=0.15, basket_tp=1.50),
        SimConfig("V8_DynLot01_05_TP0.30", max_pos=10, lot_min=0.01, lot_max=0.05, entry_mode="hybrid", tp_per_001=0.30, pair_prune_min=0.20, basket_tp=2.50),
        SimConfig("V9_DynLot01_03_NoReset", max_pos=8, lot_min=0.01, lot_max=0.03, entry_mode="hybrid", tp_per_001=0.20, pair_prune_min=0.15, basket_tp=1.50, arena_reset_loss=0.0),

        # 4. Belépési mód összehasonlítás (Pending vs Hybrid vs Instant)
        SimConfig("V10_PendingOnly_TP0.15", max_pos=8, lot_min=0.01, lot_max=0.01, entry_mode="pending_only", tp_per_001=0.15, pair_prune_min=0.10, basket_tp=0.95),
        SimConfig("V11_InstantOnly_TP0.15", max_pos=8, lot_min=0.01, lot_max=0.01, entry_mode="instant_only", tp_per_001=0.15, pair_prune_min=0.10, basket_tp=0.95),
        SimConfig("V12_MaxPos4_Tight_TP0.15", max_pos=4, lot_min=0.01, lot_max=0.02, entry_mode="hybrid", tp_per_001=0.15, pair_prune_min=0.10, basket_tp=0.60),

        # 5. Online RL & SMC Csartelemző (Bias, EQ, SSL/BSL Sweep) variánsok!
        SimConfig("V13_SMC_Chart_TP0.15_Max8", max_pos=8, lot_min=0.01, lot_max=0.01, entry_mode="hybrid", tp_per_001=0.15, pair_prune_min=0.12, basket_tp=0.95, use_chart_smc=True),
        SimConfig("V14_SMC_Chart_TP0.45_Max8", max_pos=8, lot_min=0.01, lot_max=0.01, entry_mode="hybrid", tp_per_001=0.45, pair_prune_min=0.15, basket_tp=1.20, use_chart_smc=True),
        SimConfig("V15_SMC_PairPruneOnly_Max6", max_pos=6, lot_min=0.01, lot_max=0.01, entry_mode="hybrid", tp_per_001=0.0, pair_prune_min=0.10, basket_tp=0.75, use_chart_smc=True),
        SimConfig("V16_SMC_OnlineRL_DynLot01_03", max_pos=8, lot_min=0.01, lot_max=0.03, entry_mode="hybrid", tp_per_001=0.20, pair_prune_min=0.15, basket_tp=1.50, use_online_rl=True, use_chart_smc=True),
        SimConfig("V17_SMC_Only_NoPending_TP0.60", max_pos=6, lot_min=0.01, lot_max=0.02, entry_mode="instant_only", tp_per_001=0.60, pair_prune_min=0.15, basket_tp=1.20, use_chart_smc=True),
        SimConfig("V18_NoAdversarial_SMC_Ctrl", max_pos=8, lot_min=0.01, lot_max=0.01, entry_mode="hybrid", tp_per_001=0.30, pair_prune_min=0.10, basket_tp=0.95, use_chart_smc=True, adversarial_strength=0.0),

        # 6. Őszinte (auditált) Killzone + NoAdv kontrollok
        SimConfig("V19_NoAdv_PendingOnly_TP0.30", max_pos=8, lot_min=0.01, lot_max=0.01, entry_mode="pending_only", tp_per_001=0.30, pair_prune_min=0.10, basket_tp=0.95, adversarial_strength=0.0),
        SimConfig("V20_KZ_Pending_TP0.30_CloseEnd", max_pos=8, lot_min=0.01, lot_max=0.01, entry_mode="pending_only", tp_per_001=0.30, pair_prune_min=0.10, basket_tp=0.95, use_killzone_schedule=True, killzone_trade_only=True, close_on_kz_end=True),
        SimConfig("V21_KZ_SMC_TP0.30_CloseEnd", max_pos=8, lot_min=0.01, lot_max=0.01, entry_mode="pending_only", tp_per_001=0.30, pair_prune_min=0.10, basket_tp=0.95, use_chart_smc=True, use_killzone_schedule=True, killzone_trade_only=True, close_on_kz_end=True),
    ]

    t1 = time.time()
    with ProcessPoolExecutor(max_workers=15, initializer=_init_worker, initargs=(bars,)) as ex:
        results = list(ex.map(_run_one, variants))

    res_df = pd.DataFrame(results).sort_values("net_profit", ascending=False)
    print(f"\n🏆 === 1 ÉVES (525,600 M1 BÁR) SZIMULÁCIÓ EREDMÉNYEK ({time.time()-t1:.1f}s) ===")
    print(res_df.to_string(index=False))
    res_df.to_csv("/data/LGBM_copilot/logs/sim_1year_results.csv", index=False)


if __name__ == "__main__":
    main()
