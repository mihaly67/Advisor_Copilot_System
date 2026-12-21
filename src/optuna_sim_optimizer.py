#!/usr/bin/env python3
"""
optuna_sim_optimizer.py
=======================
Optuna (TPE) többparaméteres optimalizáló az auditált broker_algo_sim.py szimulátoron:
  - Lot méret (lot_min, lot_max)
  - Nyitott pozíciószám (max_pos)
  - Belépési mód & Pending távolságok (entry_mode, pend_dist_min, pend_dist_max, use_chart_smc)
  - Zárási szabályok (tp_per_001, pair_prune_min, basket_tp, arena_reset_loss)
  - Killzone kapcsoló (killzone_trade_only + close_on_kz_end)
  - Mindkét rezsimre külön: Adv100 (adv=1.0) és Adv0 (adv=0.0)

Gyors Train/Val szeleten (60,480 bár) futtat 60-60 Optuna próbát, majd a Top jelölteket
ellenőrzi a teljes OOS ablakon és elmenti a nyereség/veszteség listát:
  /data/LGBM_copilot/logs/optuna_sim_results.csv
"""

import os
import time
import json
import optuna
import numpy as np
import pandas as pd
from broker_algo_sim import SimConfig, load_1year_bars, run_1year_sim

optuna.logging.set_verbosity(optuna.logging.WARNING)
OUT_CSV = "/data/LGBM_copilot/logs/optuna_sim_results.csv"
BEST_JSON = "/data/LGBM_copilot/logs/optuna_best_params.json"


def slice_bars(bars: tuple, start: int, end: int) -> tuple:
    return tuple(arr[start:end] for arr in bars)


def optimize_regime(name: str, adv_strength: float, kz_only: bool, train_bars: tuple, oos_bars: tuple, n_trials: int = 60):
    print(f"\n🔎 Optuna indul: {name} (adv={adv_strength}, kz_only={kz_only}, trials={n_trials})...", flush=True)
    t0 = time.time()

    def objective(trial: optuna.Trial) -> float:
        max_pos = trial.suggest_int("max_pos", 2, 12)
        lot_min = trial.suggest_categorical("lot_min", [0.01, 0.02, 0.03])
        lot_mult = trial.suggest_int("lot_mult", 1, 4)
        lot_max = round(min(0.08, lot_min * lot_mult), 2)

        entry_mode = trial.suggest_categorical("entry_mode", ["pending_only", "hybrid", "instant_only"])
        use_chart_smc = trial.suggest_categorical("use_chart_smc", [True, False])

        pend_dist_min = trial.suggest_float("pend_dist_min", 6.0, 36.0, step=2.0)
        pend_span = trial.suggest_float("pend_span", 8.0, 50.0, step=2.0)
        pend_dist_max = pend_dist_min + pend_span

        tp_per_001 = trial.suggest_categorical("tp_per_001", [0.0, 0.15, 0.25, 0.35, 0.50, 0.70])
        pair_prune_min = trial.suggest_categorical("pair_prune_min", [0.0, 0.08, 0.15, 0.25])
        basket_tp = trial.suggest_categorical("basket_tp", [0.0, 0.50, 0.95, 1.50, 2.50])
        arena_reset_loss = trial.suggest_categorical("arena_reset_loss", [-10.0, -18.0, -25.0, -40.0, 0.0])

        # Legalább egy zárási mód legyen aktív
        if tp_per_001 == 0.0 and pair_prune_min == 0.0 and basket_tp == 0.0:
            return -5000.0

        cfg = SimConfig(
            name=f"{name}_t{trial.number}",
            max_pos=max_pos,
            lot_min=lot_min,
            lot_max=lot_max,
            entry_mode=entry_mode,
            tp_per_001=tp_per_001,
            pair_prune_min=pair_prune_min,
            basket_tp=basket_tp,
            pend_dist_min=pend_dist_min,
            pend_dist_max=pend_dist_max,
            arena_reset_loss=arena_reset_loss,
            use_chart_smc=use_chart_smc,
            use_killzone_schedule=False,
            killzone_trade_only=kz_only,
            close_on_kz_end=kz_only,
            adversarial_strength=adv_strength,
            use_bps_scaling=True,
        )
        res = run_1year_sim(cfg, train_bars, seed=42)
        # Célfüggvény: Net Profit - 0.35 * MaxDD (kockázattal kiigazított hozam)
        score = float(res["net_profit"]) - 0.35 * float(res["max_dd_usd"])
        return score

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, n_jobs=1)

    # Top 3 egyedi próba kiértékelése az OOS szetten!
    top_trials = sorted(study.trials, key=lambda t: t.value if t.value is not None else -1e9, reverse=True)[:3]
    oos_rows = []
    for rank, tr in enumerate(top_trials, 1):
        p = tr.params
        lot_max = round(min(0.08, p["lot_min"] * p["lot_mult"]), 2)
        cfg = SimConfig(
            name=f"{name}_Top{rank}",
            max_pos=p["max_pos"],
            lot_min=p["lot_min"],
            lot_max=lot_max,
            entry_mode=p["entry_mode"],
            tp_per_001=p["tp_per_001"],
            pair_prune_min=p["pair_prune_min"],
            basket_tp=p["basket_tp"],
            pend_dist_min=p["pend_dist_min"],
            pend_dist_max=p["pend_dist_min"] + p["pend_span"],
            arena_reset_loss=p["arena_reset_loss"],
            use_chart_smc=p["use_chart_smc"],
            use_killzone_schedule=False,
            killzone_trade_only=kz_only,
            close_on_kz_end=kz_only,
            adversarial_strength=adv_strength,
            use_bps_scaling=True,
        )
        oos_res = run_1year_sim(cfg, oos_bars, seed=42)
        oos_res["regime"] = name
        oos_res["params"] = json.dumps({**p, "lot_max": lot_max})
        oos_rows.append(oos_res)

    best_oos = max(oos_rows, key=lambda r: r["net_profit"])
    print(
        f"✅ {name} kész ({time.time()-t0:.1f}s) | Best OOS: Net=${best_oos['net_profit']:+.2f}, "
        f"DD=${best_oos['max_dd_usd']:.2f}, PF={best_oos['profit_factor']}, Trades={best_oos['trades']}",
        flush=True,
    )
    return oos_rows


def main():
    t0 = time.time()
    print("📊 1 év (525,600 bár) betöltése Optuna Train/OOS felosztáshoz...", flush=True)
    bars = load_1year_bars(n_bars=525600)
    # Train: 8 hét (80,640 bár), OOS: utolsó 12 hét (120,960 bár)
    train_bars = slice_bars(bars, 200000, 280640)
    oos_bars = slice_bars(bars, 404640, 525600)

    all_rows = []
    for name, adv, kz in [
        ("Optuna_Adv100_KZ", 1.0, True),
        ("Optuna_Adv100_24h", 1.0, False),
        ("Optuna_Adv0_KZ", 0.0, True),
        ("Optuna_Adv0_24h", 0.0, False),
    ]:
        all_rows.extend(optimize_regime(name, adv, kz, train_bars, oos_bars, n_trials=50))

    df = pd.DataFrame(all_rows).sort_values("net_profit", ascending=False)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    best_by_regime = {}
    for reg in df["regime"].unique():
        top = df[df["regime"] == reg].iloc[0]
        best_by_regime[reg] = {
            "net_profit": float(top["net_profit"]),
            "max_dd_usd": float(top["max_dd_usd"]),
            "profit_factor": float(top["profit_factor"]),
            "trades": int(top["trades"]),
            "params": json.loads(top["params"]),
        }
    with open(BEST_JSON, "w") as f:
        json.dump(best_by_regime, f, indent=2)

    print(f"\n🏆 === OPTUNA OOS NYERESÉG- ÉS VESZTESÉGLISTA ({time.time()-t0:.1f}s) ===")
    cols = ["name", "net_profit", "max_dd_usd", "max_dd_pct", "profit_factor", "sharpe", "trades", "resets", "kz_closes"]
    print(df[cols].to_string(index=False))
    print(f"\n💾 CSV: {OUT_CSV}\n💾 Best JSON: {BEST_JSON}", flush=True)


if __name__ == "__main__":
    main()
