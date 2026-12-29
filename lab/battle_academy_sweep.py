#!/usr/bin/env python3
"""
battle_academy_sweep.py
=======================
1,500+ csata nagy Térképasztal-Akadémia sweep:
  - 8 Binance TRAIN nap (12-01, 02, 03, 04, 06, 07, 08, 13) — SZIGORÚAN NULLA HOLDOUT_DAYS!
  - + dec. 22–23 valódi élő csaták a commander_lab.db-ből.
  - Lefuttatja a T1..T6 doktrínákat ÉS a T6 leszakadt-láb áldozási távolság sweepet
    (sac_atr = 1.6 / 2.0 / 2.5 / 3.0 ATR) őszinte spread-költséggel.
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from typing import Any

import numpy as np

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = "/data/LGBM_copilot/src"
for p in (LAB_DIR, SRC_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import battle_wargame as bw
from btc_fa_lgbm_mcts_chain.btc_project_causal_engines_cache import (
    BINANCE_CORPUS_DIR,
    HOLDOUT_DAYS,
    TRAIN_DAYS,
    load_day_engine_cache,
)

HOLDOUT_SET = set(HOLDOUT_DAYS)
OUT_JSON = os.path.join(LAB_DIR, "battle_academy_1500_report.json")
SPREAD = 5.0
PT_USD = 0.01
HORIZON_S = 600


def _sample_day_battles(day: str, target_per_day: int = 210) -> list[dict[str, Any]]:
    assert day not in HOLDOUT_SET, f"LEAKAGE BLOCKED: {day}"
    npz_path = os.path.join(BINANCE_CORPUS_DIR, f"BTCUSDT_1s_{day}.npz")
    d = np.load(npz_path)
    ts = d["ts"].astype(np.float64)
    close = d["close"].astype(np.float64)
    high = d["high"].astype(np.float64)
    low = d["low"].astype(np.float64)
    n = len(ts)

    # 1m ATR kauzálisan (csúszó high-low 60s)
    from numpy.lib.stride_tricks import sliding_window_view
    h_pad = np.concatenate((np.repeat(high[0], 59), high))
    l_pad = np.concatenate((np.repeat(low[0], 59), low))
    rng_1m = np.max(sliding_window_view(h_pad, 60), axis=1) - np.min(sliding_window_view(l_pad, 60), axis=1)

    ec = load_day_engine_cache(day)
    smc_arr = ec["smc_dir"] if (ec is not None and "smc_dir" in ec) else None
    tcn_pl = ec["tcn_p_long"] if (ec is not None and "tcn_p_long" in ec) else None
    tcn_ps = ec["tcn_p_short"] if (ec is not None and "tcn_p_short" in ec) else None

    stride = max(200, (n - HORIZON_S - 600) // max(1, target_per_day))
    battles: list[dict[str, Any]] = []
    for k in range(300, n - HORIZON_S - 10, stride):
        # Valószerű irány-választás kauzális SMC/TCN/60s-momentum alapján
        p_dir = 0
        if smc_arr is not None and k < len(smc_arr):
            sd = int(smc_arr[k])
            if sd != 0:
                p_dir = sd
        if p_dir == 0 and tcn_pl is not None and tcn_ps is not None and k < len(tcn_pl):
            diff = float(tcn_pl[k]) - float(tcn_ps[k])
            if abs(diff) >= 0.08:
                p_dir = 1 if diff > 0 else -1
        if p_dir == 0:
            mom = close[k] - close[max(0, k - 60)]
            p_dir = 1 if mom >= 0 else -1

        atr = float(np.median(rng_1m[max(0, k - 300) : k + 1]))
        atr = max(20.0, min(250.0, atr))
        spr = max(5.0, min(15.0, 5.0 + 0.015 * max(0.0, float(rng_1m[k]) - 120.0)))
        entry_px = float(close[k])
        sim_ts = ts[k : k + HORIZON_S].tolist()
        sim_px = close[k : k + HORIZON_S].tolist()
        t0 = sim_ts[0]

        fav_exc = max((p - entry_px) * p_dir for p in sim_px)
        adv_exc = -min((p - entry_px) * p_dir for p in sim_px)
        net_60 = (sim_px[min(60, len(sim_px) - 1)] - entry_px) * p_dir
        if fav_exc >= 1.2 * atr and net_60 > 0.5 * atr:
            reg = "TREND_VELÜNK"
        elif adv_exc >= 1.2 * atr and net_60 < -0.5 * atr:
            reg = "LEROHANÁS"
        elif fav_exc >= 0.6 * atr and adv_exc >= 0.8 * atr:
            reg = "VISSZAFORDULÁS"
        else:
            reg = "OLDALAZÁS_CHOP"

        res = {
            "T1_HARAPOFOGO": bw._sim_t1_harapofogo(sim_ts, sim_px, t0, entry_px, p_dir, atr, spr, PT_USD)["pnl"],
            "T2_GYORS_VAGAS_FORDULAS": bw._sim_t2_gyors_vagas_fordulas(sim_ts, sim_px, t0, entry_px, p_dir, atr, spr, PT_USD)["pnl"],
            "T3_KORAI_BESL": bw._sim_t3_korai_besl(sim_ts, sim_px, t0, entry_px, p_dir, atr, spr, PT_USD)["pnl"],
            "T4_LEPCSOS_PIRAMIS": bw._sim_t4_lepcsos_piramis(sim_ts, sim_px, t0, entry_px, p_dir, atr, spr, PT_USD)["pnl"],
            "T5_KITARTAS_WIDE": bw._sim_t5_kitartas_wide(sim_ts, sim_px, t0, entry_px, p_dir, atr, spr, PT_USD)["pnl"],
            "T6_SAC_1.6": bw._sim_t6_hatralas_uj_csatater(sim_ts, sim_px, t0, entry_px, p_dir, atr, spr, PT_USD, sac_atr=1.6)["pnl"],
            "T6_SAC_2.0": bw._sim_t6_hatralas_uj_csatater(sim_ts, sim_px, t0, entry_px, p_dir, atr, spr, PT_USD, sac_atr=2.0)["pnl"],
            "T6_SAC_2.5": bw._sim_t6_hatralas_uj_csatater(sim_ts, sim_px, t0, entry_px, p_dir, atr, spr, PT_USD, sac_atr=2.5)["pnl"],
            "T6_SAC_3.0": bw._sim_t6_hatralas_uj_csatater(sim_ts, sim_px, t0, entry_px, p_dir, atr, spr, PT_USD, sac_atr=3.0)["pnl"],
        }
        battles.append({"src": day, "regime": reg, "atr": round(atr, 1), "dir": p_dir, "pnls": res})
    return battles


def _sample_live_db_battles() -> list[dict[str, Any]]:
    con = sqlite3.connect(os.path.join(LAB_DIR, "commander_lab.db"))
    min_ts, max_ts = con.execute("SELECT MIN(entry_ts), MAX(exit_ts) FROM trades").fetchone()
    if not min_ts:
        con.close()
        return []
    # Utolsó 48 óra (dec 22-23)
    since_ts = max(float(min_ts), float(max_ts) - 48 * 3600.0)
    raw = bw.segment_battles(con, since_ts, float(max_ts) + 1.0, SPREAD, PT_USD)
    con.close()
    out = []
    for b in raw:
        ts_arr = [pt[0] for pt in b["terrain"]]
        px_arr = [pt[1] for pt in b["terrain"]]
        if len(ts_arr) < 10:
            continue
        pnls = {
            "T1_HARAPOFOGO": b["doctrines"]["T1_HARAPOFOGO"]["pnl"],
            "T2_GYORS_VAGAS_FORDULAS": b["doctrines"]["T2_GYORS_VAGAS_FORDULAS"]["pnl"],
            "T3_KORAI_BESL": b["doctrines"]["T3_KORAI_BESL"]["pnl"],
            "T4_LEPCSOS_PIRAMIS": b["doctrines"]["T4_LEPCSOS_PIRAMIS"]["pnl"],
            "T5_KITARTAS_WIDE": b["doctrines"]["T5_KITARTAS_WIDE"]["pnl"],
        }
        for sa in (1.6, 2.0, 2.5, 3.0):
            pnls[f"T6_SAC_{sa:.1f}"] = bw._sim_t6_hatralas_uj_csatater(
                ts_arr, px_arr, b["start_ts"], b["entry_px"], b["dir"], b["atr"], SPREAD, PT_USD, sac_atr=sa
            )["pnl"]
        out.append({"src": "LIVE_DEC22_23", "regime": b["regime"], "atr": b["atr"], "dir": b["dir"], "pnls": pnls})
    return out


def main() -> None:
    t0 = time.time()
    all_b: list[dict[str, Any]] = []
    for day in TRAIN_DAYS:
        bs = _sample_day_battles(day, target_per_day=200)
        all_b.extend(bs)
        print(f"  [{day}] {len(bs)} csata szimulálva", flush=True)
    live_b = _sample_live_db_battles()
    all_b.extend(live_b)
    print(f"  [LIVE_DEC22_23] {len(live_b)} csata szimulálva", flush=True)

    keys = [
        "T1_HARAPOFOGO", "T2_GYORS_VAGAS_FORDULAS", "T3_KORAI_BESL",
        "T4_LEPCSOS_PIRAMIS", "T5_KITARTAS_WIDE",
        "T6_SAC_1.6", "T6_SAC_2.0", "T6_SAC_2.5", "T6_SAC_3.0",
    ]
    overall: dict[str, dict[str, Any]] = {}
    for k in keys:
        vals = np.array([b["pnls"][k] for b in all_b], dtype=np.float64)
        wins = vals[vals > 0]
        losses = vals[vals <= 0]
        avg_w = float(wins.mean()) if len(wins) else 0.0
        avg_l = float(losses.mean()) if len(losses) else 0.0
        overall[k] = {
            "total_pnl": round(float(vals.sum()), 2),
            "avg_pnl": round(float(vals.mean()), 4),
            "wr": round(100.0 * len(wins) / max(1, len(vals)), 1),
            "avg_w": round(avg_w, 2),
            "avg_l": round(avg_l, 2),
            "rr": round(abs(avg_w / avg_l), 2) if avg_l < -1e-6 else 0.0,
            "worst": round(float(vals.min()), 2),
        }

    by_reg: dict[str, dict[str, Any]] = {}
    for reg in bw.REGIMES:
        rb = [b for b in all_b if b["regime"] == reg]
        if not rb:
            continue
        by_reg[reg] = {"n": len(rb)}
        for k in keys:
            by_reg[reg][k] = round(float(sum(b["pnls"][k] for b in rb)), 2)

    best_sac = max(("T6_SAC_1.6", "T6_SAC_2.0", "T6_SAC_2.5", "T6_SAC_3.0"), key=lambda k: overall[k]["total_pnl"])
    report = {
        "n_battles": len(all_b),
        "train_days": list(TRAIN_DAYS),
        "holdout_excluded": list(HOLDOUT_DAYS),
        "live_battles": len(live_b),
        "best_t6_sacrifice": best_sac,
        "overall": overall,
        "by_regime": by_reg,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n=== 1,500+ CSATA AKADÉMIA EREDMÉNY ({len(all_b)} csata, {report['elapsed_sec']}s) ===")
    print(f"{'Doktrína':25s} | {'Össz PnL':>9s} | {'Átlag':>7s} | {'WR%':>5s} | {'AvgW / AvgL':>15s} | {'RR':>4s} | {'Worst':>7s}")
    for k in sorted(keys, key=lambda x: overall[x]["total_pnl"], reverse=True):
        s = overall[k]
        print(f"{k:25s} | ${s['total_pnl']:+8.2f} | ${s['avg_pnl']:+6.3f} | {s['wr']:4.1f}% | ${s['avg_w']:+6.2f} / ${s['avg_l']:+6.2f} | {s['rr']:4.2f} | ${s['worst']:+6.2f}")

    print("\n--- CSATATÉR MÁTRIX ---")
    print(f"{'Terep (db)':22s} | " + " | ".join(f"{k[:6]:>7s}" for k in keys[:6]))
    for reg in bw.REGIMES:
        rd = by_reg.get(reg)
        if not rd:
            continue
        lbl = f"{reg} ({rd['n']})"
        print(f"{lbl:22s} | " + " | ".join(f"${rd[k]:+6.1f}" for k in keys[:6]))
    print(f"\nOptimális T6 áldozási távolság: {best_sac} (${overall[best_sac]['total_pnl']:+.2f})")
    print(f"Mentve: {OUT_JSON}")


if __name__ == "__main__":
    main()
