#!/usr/bin/env python3
"""
optuna_pending_geometry.py
==========================
Optuna pending-geometria optimalizáló:
  - Pendingek távolsága az árfolyamtól (pend_dist_min, pend_vol_mult)
  - Pendingek száma és egymáshoz viszonyított távolsága (pend_rings, pend_ring_step, pend_geo_mult)
  - Adv100 (adv=1.0) és Adv0 (adv=0.0) rezsimekre, $1,000 és $10,000 tőkével.
"""

import argparse
import os
import json
import time
import optuna
import pandas as pd
from broker_algo_sim import SimConfig, load_1year_bars, run_1year_sim

optuna.logging.set_verbosity(optuna.logging.WARNING)
OUT_CSV = "/data/LGBM_copilot/logs/optuna_pending_geometry_results.csv"
PRESETS_JSON = "/data/LGBM_copilot/state/optuna_presets.json"

OPTUNA_INSTRUMENTS = {
    "BTCUSD": {
        "csv": "/data/dev/LGB_copilot_system/RAW_CSV/BTCUSD/M1_BTCUSD_20220103_20261030.csv",
        "scale_to": 60000.0,
        "ref_px": 60000.0,
        "spread_usd": 5.0,
        "lot_mult": 1.0,
        "dist_scale": 1.0,
        "dist_range": (8.0, 40.0, 4.0),
        "span_range": (6.0, 30.0, 4.0),
        "step_range": (8.0, 40.0, 4.0),
    },
    "XAUUSD": {
        "csv": "/data/dev/LGB_copilot_system/RAW_CSV/XAUUSD/M1_XAUUSD_20220103_20261030.csv",
        "scale_to": 0.0,
        "ref_px": 2600.0,
        "spread_usd": 0.30,
        "lot_mult": 100.0,
        "dist_scale": 0.05,
        "dist_range": (5.0, 25.0, 2.0),
        "span_range": (2.0, 14.0, 2.0),
        "step_range": (2.0, 12.0, 2.0),
    },
    "US500": {
        "csv": "/data/dev/LGB_copilot_system/RAW_CSV/US500_SP500/M1_US500_20220401_20261030.csv",
        "scale_to": 0.0,
        "ref_px": 5800.0,
        "spread_usd": 0.50,
        "lot_mult": 10.0,
        "dist_scale": 0.15,
        "dist_range": (1.5, 10.0, 0.5),
        "span_range": (1.0, 8.0, 0.5),
        "step_range": (1.5, 10.0, 0.5),
    },
}


def optimize_geom(name: str, adv_strength: float, max_pos: int, basket_tp: float, pair_prune: float, train_bars: tuple, oos_bars: tuple, icfg: dict, n_trials: int = 45):
    print(f"\n🔎 Optuna Pending-Geometria: {name} (adv={adv_strength}, trials={n_trials})...", flush=True)
    t0 = time.time()
    d_lo, d_hi, d_st = icfg["dist_range"]
    s_lo, s_hi, s_st = icfg["span_range"]
    r_lo, r_hi, r_st = icfg["step_range"]

    def objective(trial: optuna.Trial) -> float:
        pend_dist_min = trial.suggest_float("pend_dist_min", d_lo, d_hi, step=d_st)
        pend_span = trial.suggest_float("pend_span", s_lo, s_hi, step=s_st)
        pend_rings = trial.suggest_int("pend_rings", 1, 4)
        pend_ring_step = trial.suggest_float("pend_ring_step", r_lo, r_hi, step=r_st)
        pend_geo_mult = trial.suggest_categorical("pend_geo_mult", [1.0, 1.25, 1.5, 1.8])
        pend_vol_mult = trial.suggest_categorical("pend_vol_mult", [0.0, 0.3, 0.6, 1.0])

        cfg = SimConfig(
            name=f"{name}_t{trial.number}",
            max_pos=max_pos,
            lot_min=0.01,
            lot_max=0.02,
            entry_mode="hybrid",
            tp_per_001=0.0,
            pair_prune_min=pair_prune,
            basket_tp=basket_tp,
            pend_dist_min=pend_dist_min,
            pend_dist_max=pend_dist_min + pend_span,
            pend_rings=pend_rings,
            pend_ring_step=pend_ring_step,
            pend_geo_mult=pend_geo_mult,
            pend_vol_mult=pend_vol_mult,
            arena_reset_loss=-25.0,
            adversarial_strength=adv_strength,
            spread_usd=icfg["spread_usd"],
            lot_mult=icfg["lot_mult"],
            ref_px=icfg["ref_px"],
            dist_scale=icfg["dist_scale"],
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
                entry_mode="hybrid",
                tp_per_001=0.0,
                pair_prune_min=pair_prune,
                basket_tp=basket_tp,
                pend_dist_min=p["pend_dist_min"],
                pend_dist_max=p["pend_dist_min"] + p["pend_span"],
                pend_rings=p["pend_rings"],
                pend_ring_step=p["pend_ring_step"],
                pend_geo_mult=p["pend_geo_mult"],
                pend_vol_mult=p["pend_vol_mult"],
                arena_reset_loss=-25.0,
                adversarial_strength=adv_strength,
                spread_usd=icfg["spread_usd"],
                lot_mult=icfg["lot_mult"],
                ref_px=icfg["ref_px"],
                dist_scale=icfg["dist_scale"],
                use_bps_scaling=True,
                initial_balance=cap,
            )
            r = run_1year_sim(cfg, oos_bars, seed=42)
            r["capital"] = int(cap)
            r["geom_params"] = json.dumps(p)
            oos_rows.append(r)

    best_10k = max([r for r in oos_rows if r["capital"] == 10000], key=lambda x: x["net_profit"])
    print(f"✅ {name} kész ({time.time()-t0:.1f}s) | Best OOS: Net=${best_10k['net_profit']:+.2f}, DD=${best_10k['max_dd_usd']:.2f}, PF={best_10k['profit_factor']}, Trades={best_10k['trades']}", flush=True)
    return oos_rows, json.loads(best_10k["geom_params"])


def main():
    parser = argparse.ArgumentParser(description="Optuna Pending Geometry Optimizer")
    parser.add_argument("--symbol", type=str, default="BTCUSD", choices=list(OPTUNA_INSTRUMENTS.keys()))
    parser.add_argument("--trials", type=int, default=45)
    args = parser.parse_args()
    sym = args.symbol.upper()
    icfg = OPTUNA_INSTRUMENTS[sym]

    bars = load_1year_bars(csv_path=icfg["csv"], n_bars=525600, scale_to=icfg["scale_to"])
    train_bars = tuple(arr[200000:280640] for arr in bars)
    oos_bars = tuple(arr[404640:525600] for arr in bars)

    rows = []
    r100, best100 = optimize_geom(f"{sym}_Geom_Adv100", 1.0, 4, 0.50, 0.15, train_bars, oos_bars, icfg, n_trials=args.trials)
    r0, best0 = optimize_geom(f"{sym}_Geom_Adv0", 0.0, 7, 2.50, 0.00, train_bars, oos_bars, icfg, n_trials=args.trials)
    rows.extend(r100)
    rows.extend(r0)

    df = pd.DataFrame(rows).sort_values(["net_profit", "capital"], ascending=[False, True])
    out_csv = OUT_CSV if sym == "BTCUSD" else f"/data/LGBM_copilot/logs/optuna_pending_geometry_{sym}_results.csv"
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)

    presets = {}
    if os.path.exists(PRESETS_JSON):
        try:
            with open(PRESETS_JSON, "r", encoding="utf-8") as f:
                presets = json.load(f)
        except Exception:
            presets = {}
    presets[sym] = {
        "adv100": {
            "basket_tp": 0.50, "tp_per_001": 0.0, "pair_prune_min": 0.15, "max_pos": 4,
            "pend_rings": int(best100["pend_rings"]),
            "pend_dist_min": float(best100["pend_dist_min"]),
            "pend_ring_step": float(best100["pend_ring_step"]),
            "pend_vol_mult": float(best100["pend_vol_mult"]),
        },
        "adv0": {
            "basket_tp": 2.50, "tp_per_001": 0.0, "pair_prune_min": 0.0, "max_pos": 7,
            "pend_rings": int(best0["pend_rings"]),
            "pend_dist_min": float(best0["pend_dist_min"]),
            "pend_ring_step": float(best0["pend_ring_step"]),
            "pend_vol_mult": float(best0["pend_vol_mult"]),
        },
    }
    os.makedirs(os.path.dirname(PRESETS_JSON), exist_ok=True)
    with open(PRESETS_JSON, "w", encoding="utf-8") as f:
        json.dump(presets, f, indent=2)

    cols = ["name", "capital", "net_profit", "max_dd_usd", "max_dd_pct", "profit_factor", "sharpe", "trades", "resets", "stopped_out"]
    print(f"\n🏆 === [{sym}] OPTUNA PENDING-GEOMETRIA (OOS 12 HÉT) ===")
    print(df[cols].to_string(index=False))
    for _, r in df[df["capital"] == 10000].head(4).iterrows():
        print(f"{r['name']}: Net=${r['net_profit']:+.2f}, DD=${r['max_dd_usd']:.2f} -> {r['geom_params']}")


if __name__ == "__main__":
    main()
