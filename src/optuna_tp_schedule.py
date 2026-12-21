#!/usr/bin/env python3
"""
optuna_tp_schedule.py
=====================
Optuna profitzárási ütemezés optimalizáló:
  - Killzone vs Off-Hours külön egyedi TP (tp_kz, tp_off)
  - Killzone vs Off-Hours külön kosár-cél (basket_tp_kz, basket_tp_off)
  - Volatilitás-arányos TP skálázás (tp_vol_mult)
  - Páros nettó zárás küszöb & pozíciószám-küszöb (pair_prune_min, prune_min_pos)
  - Tesztelve Adv100 (adv=1.0) és Adv0 (adv=0.0) rezsimekre, $1,000 és $10,000 tőkével.
"""

import os
import json
import time
import optuna
import pandas as pd
from broker_algo_sim import SimConfig, load_1year_bars, run_1year_sim

optuna.logging.set_verbosity(optuna.logging.WARNING)
OUT_CSV = "/data/LGBM_copilot/logs/optuna_tp_schedule_results.csv"


def optimize_tp(name: str, adv_strength: float, entry_mode: str, max_pos: int, pend_min: float, pend_max: float, train_bars: tuple, oos_bars: tuple, n_trials: int = 50):
    print(f"\n🔎 Optuna TP-ütemezés: {name} (adv={adv_strength}, entry={entry_mode}, trials={n_trials})...", flush=True)
    t0 = time.time()

    def objective(trial: optuna.Trial) -> float:
        tp_kz = trial.suggest_categorical("tp_kz", [0.0, 0.25, 0.40, 0.60, 0.85, 1.20])
        tp_off = trial.suggest_categorical("tp_off", [0.0, 0.20, 0.35, 0.50, 0.80])
        basket_tp_kz = trial.suggest_categorical("basket_tp_kz", [0.0, 0.50, 0.95, 1.50, 2.50, 4.00])
        basket_tp_off = trial.suggest_categorical("basket_tp_off", [0.0, 0.40, 0.75, 1.20, 2.00])
        tp_vol_mult = trial.suggest_categorical("tp_vol_mult", [0.0, 0.25, 0.50, 0.80])
        pair_prune_min = trial.suggest_categorical("pair_prune_min", [0.0, 0.08, 0.15, 0.25])
        prune_min_pos = trial.suggest_int("prune_min_pos", 2, 5)
        arena_reset_loss = trial.suggest_categorical("arena_reset_loss", [-12.0, -20.0, -30.0])

        if (tp_kz == 0 and basket_tp_kz == 0 and pair_prune_min == 0) or (tp_off == 0 and basket_tp_off == 0 and pair_prune_min == 0):
            return -5000.0

        cfg = SimConfig(
            name=f"{name}_t{trial.number}",
            max_pos=max_pos,
            lot_min=0.01,
            lot_max=0.02,
            entry_mode=entry_mode,
            tp_per_001=0.0,
            tp_kz=tp_kz,
            tp_off=tp_off,
            basket_tp=0.0,
            basket_tp_kz=basket_tp_kz,
            basket_tp_off=basket_tp_off,
            tp_vol_mult=tp_vol_mult,
            pair_prune_min=pair_prune_min,
            prune_min_pos=prune_min_pos,
            pend_dist_min=pend_min,
            pend_dist_max=pend_max,
            arena_reset_loss=arena_reset_loss,
            adversarial_strength=adv_strength,
            use_bps_scaling=True,
            initial_balance=10000.0,
        )
        res = run_1year_sim(cfg, train_bars, seed=42)
        if res["trades"] < 15:
            return -2000.0
        return float(res["net_profit"]) - 0.35 * float(res["max_dd_usd"])

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, n_jobs=1)

    top_trials = sorted(study.trials, key=lambda t: t.value if t.value is not None else -1e9, reverse=True)[:2]
    oos_rows = []
    for rank, tr in enumerate(top_trials, 1):
        p = tr.params
        for cap in (1000.0, 10000.0):
            cfg = SimConfig(
                name=f"{name}_Top{rank}_Cap{int(cap)}",
                max_pos=max_pos,
                lot_min=0.01,
                lot_max=0.02,
                entry_mode=entry_mode,
                tp_per_001=0.0,
                tp_kz=p["tp_kz"],
                tp_off=p["tp_off"],
                basket_tp=0.0,
                basket_tp_kz=p["basket_tp_kz"],
                basket_tp_off=p["basket_tp_off"],
                tp_vol_mult=p["tp_vol_mult"],
                pair_prune_min=p["pair_prune_min"],
                prune_min_pos=p["prune_min_pos"],
                pend_dist_min=pend_min,
                pend_dist_max=pend_max,
                arena_reset_loss=p["arena_reset_loss"],
                adversarial_strength=adv_strength,
                use_bps_scaling=True,
                initial_balance=cap,
            )
            r = run_1year_sim(cfg, oos_bars, seed=42)
            r["capital"] = int(cap)
            r["schedule_params"] = json.dumps(p)
            oos_rows.append(r)

    best_10k = max([r for r in oos_rows if r["capital"] == 10000], key=lambda x: x["net_profit"])
    print(f"✅ {name} kész ({time.time()-t0:.1f}s) | Best OOS: Net=${best_10k['net_profit']:+.2f}, DD=${best_10k['max_dd_usd']:.2f}, PF={best_10k['profit_factor']}, Trades={best_10k['trades']}", flush=True)
    return oos_rows


def main():
    bars = load_1year_bars(n_bars=525600)
    train_bars = tuple(arr[200000:280640] for arr in bars)
    oos_bars = tuple(arr[404640:525600] for arr in bars)

    rows = []
    rows.extend(optimize_tp("TPSched_Adv100_Instant", 1.0, "instant_only", 3, 16.0, 62.0, train_bars, oos_bars, n_trials=45))
    rows.extend(optimize_tp("TPSched_Adv100_Hybrid",  1.0, "hybrid",       4, 34.0, 74.0, train_bars, oos_bars, n_trials=45))
    rows.extend(optimize_tp("TPSched_Adv0_Hybrid",    0.0, "hybrid",       7, 12.0, 56.0, train_bars, oos_bars, n_trials=45))

    df = pd.DataFrame(rows).sort_values(["net_profit", "capital"], ascending=[False, True])
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    cols = ["name", "capital", "net_profit", "max_dd_usd", "max_dd_pct", "profit_factor", "sharpe", "trades", "resets", "stopped_out"]
    print("\n🏆 === OPTUNA PROFITZÁRÁSI ÜTEMEZÉS (OOS 12 HÉT) ===")
    print(df[cols].to_string(index=False))
    print("\n=== NYERTES ÜTEMEZÉSEK (Cap10000) ===")
    for _, r in df[df["capital"] == 10000].head(4).iterrows():
        print(f"{r['name']}: Net=${r['net_profit']:+.2f}, DD=${r['max_dd_usd']:.2f}, PF={r['profit_factor']} -> {r['schedule_params']}")


if __name__ == "__main__":
    main()
