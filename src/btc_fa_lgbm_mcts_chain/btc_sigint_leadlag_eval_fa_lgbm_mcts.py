#!/usr/bin/env python3
"""
btc_sigint_leadlag_eval_fa_lgbm_mcts.py
=======================================
NSA / SIGINT 10-szintű Futures Order Book vs. Élő IC Markets BTCUSD
SZIVÁRGÁSMENTES STATISZTIKAI LEAD-LAG KIÉRTÉKELŐ.

Minden összevetés szigorúan kauzális: t0 időpontban csak <= t0 SIGINT adatot használ,
és ezt veti össze a jövőbeli IC Markets (+2s, +5s, +10s, +15s, +30s, +60s) ármozgással.
"""
import json
import math
import os
import sys
from typing import Dict, List

import numpy as np
from scipy.stats import spearmanr

DEFAULT_LOG_JSONL = "/data/LGBM_copilot/logs/btc_nsa_sigint_leadlag_fa_lgbm_mcts.jsonl"

SIGINT_SIGNALS = (
    "basis_usd",
    "basis_delta_5s",
    "fut_ret_5s",
    "fut_ret_15s",
    "obi_5",
    "obi_10",
    "wall_skew",
    "depth_pull_delta",
    "cvd_5s_btc",
    "cvd_15s_btc",
    "liq_net_30s_usd",
    "sigint_score",
)

FWD_HORIZONS_SEC = (2.0, 5.0, 10.0, 15.0, 30.0, 60.0)


def load_rows(path: str) -> List[Dict[str, float]]:
    if not os.path.exists(path):
        return []
    rows: List[Dict[str, float]] = []
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                d = json.loads(ln)
                if float(d.get("ic_mid", 0.0) or 0.0) > 0.0 and float(d.get("futures_mid", 0.0) or 0.0) > 0.0:
                    rows.append(d)
            except Exception:
                continue
    rows.sort(key=lambda r: float(r["ts"]))
    return rows


def evaluate(path: str = DEFAULT_LOG_JSONL) -> int:
    rows = load_rows(path)
    n_raw = len(rows)
    if n_raw < 20:
        print(f"⏳ Kevés szinkron adat ({n_raw} sor) a statisztikai lead-lag kiértékeléshez.")
        return 0

    t_raw = np.array([float(r["ts"]) for r in rows], dtype=np.float64)
    dur_min = (t_raw[-1] - t_raw[0]) / 60.0
    ex_live = np.array([float(r.get("exchanges_live", 0)) for r in rows], dtype=np.float64)
    basis_raw = np.array([float(r.get("basis_usd", 0.0)) for r in rows], dtype=np.float64)

    print(f"=== NSA/SIGINT ORDER BOOK LEAD-LAG KIÉRTÉKELÉS ===")
    print(f"Sorok: {n_raw:,} | Időtartam: {dur_min:.1f} perc | Átlag élő tőzsde: {np.mean(ex_live):.2f}/3")
    print(f"Futures–IC Markets Bázis ($): átlag={np.mean(basis_raw):+.2f}, std={np.std(basis_raw):.2f}")

    if (t_raw[-1] - t_raw[0]) < 70.0:
        print("⏳ Még <70s adat áll rendelkezésre; a +60s forward statisztikához várj több adatot.")
        return 0

    # Szigorúan kauzális 0.5s egyenletes időrács (csak múltbeli vagy aktuális <= t_grid megfigyelés!)
    dt = 0.5
    t_grid = np.arange(t_raw[0] + 2.0, t_raw[-1] - 62.0, dt)
    idx_g = np.searchsorted(t_raw, t_grid, side="right") - 1
    valid = idx_g >= 0
    t_grid = t_grid[valid]
    idx_g = idx_g[valid]

    ic_mid = np.array([float(rows[i]["ic_mid"]) for i in idx_g], dtype=np.float64)
    fut_mid = np.array([float(rows[i]["futures_mid"]) for i in idx_g], dtype=np.float64)

    # 1. Lead-Lag keresztkorreláció 1s árváltozásokon (Futures_mid vs IC_mid)
    d_steps = 2  # 1.0s = 2 * 0.5s
    d_fut = fut_mid[d_steps:] - fut_mid[:-d_steps]
    d_ic = ic_mid[d_steps:] - ic_mid[:-d_steps]
    print("\n--- 1. Futures -> IC Markets Lead-Lag (1s árváltozás korreláció) ---")
    best_lag_s, best_r = 0.0, -1.0
    lags = list(range(-6, 11))  # -3.0s .. +5.0s
    for k_lag in lags:
        if k_lag < 0:
            x = d_fut[-k_lag:]
            y = d_ic[: len(d_ic) + k_lag]
        elif k_lag > 0:
            x = d_fut[:-k_lag]
            y = d_ic[k_lag:]
        else:
            x, y = d_fut, d_ic
        if len(x) < 30 or np.std(x) <= 1e-9 or np.std(y) <= 1e-9:
            continue
        r = float(np.corrcoef(x, y)[0, 1])
        lag_s = k_lag * dt
        if r > best_r:
            best_r, best_lag_s = r, lag_s
        if abs(k_lag) <= 6 or k_lag in (8, 10):
            tag = " <- Futures ELŐZ!" if lag_s > 0 else (" <- szinkron" if lag_s == 0 else "")
            print(f"  Lag {lag_s:+4.1f}s: r={r:+.4f}{tag}")
    print(f"  => Csúcs korreláció: lag={best_lag_s:+.1f}s (r={best_r:+.4f})")

    # 2. Spearman Rank IC & t-statisztika előrejelző jellemzőkre
    print("\n--- 2. Szivárgásmentes Spearman Rank IC (t-stat) vs. Jövőbeli IC Markets Hozam ---")
    hdr = f"  {'SIGINT Jellemző':<18s} | " + " | ".join(f"{f'+{int(h)}s':>12s}" for h in FWD_HORIZONS_SEC)
    print(hdr)

    promoted: List[str] = []
    # Forward IC Markets árak ugyanazon rácsról
    fwd_ret_map: Dict[float, np.ndarray] = {}
    for h_s in FWD_HORIZONS_SEC:
        sh = int(round(h_s / dt))
        # Előremutató hozam csak a kiértékelési rácson
        t_tgt = t_grid + h_s
        i_tgt = np.searchsorted(t_raw, t_tgt, side="right") - 1
        ic_fut_px = np.array([float(rows[i]["ic_mid"]) for i in i_tgt], dtype=np.float64)
        fwd_ret_map[h_s] = ic_fut_px - ic_mid

    for sig_name in SIGINT_SIGNALS:
        x_s = np.array([float(rows[i].get(sig_name, 0.0) or 0.0) for i in idx_g], dtype=np.float64)
        cells = []
        sig_prom = False
        for h_s in FWD_HORIZONS_SEC:
            y_s = fwd_ret_map[h_s]
            m = np.isfinite(x_s) & np.isfinite(y_s)
            if int(np.sum(m)) < 30 or np.std(x_s[m]) <= 1e-9 or np.std(y_s[m]) <= 1e-9:
                cells.append(f"{'n/a':>12s}")
                continue
            ic = float(spearmanr(x_s[m], y_s[m]).statistic)
            if not math.isfinite(ic):
                cells.append(f"{'nan':>12s}")
                continue
            t_st = ic * math.sqrt(max(1.0, float(np.sum(m)) - 2.0) / max(1e-6, 1.0 - ic * ic))
            mark = "*" if (abs(ic) >= 0.05 and abs(t_st) >= 2.5) else " "
            if mark == "*":
                sig_prom = True
            cells.append(f"{ic:+.3f}({t_st:+4.1f}){mark}")
        if sig_prom:
            promoted.append(sig_name)
        print(f"  {sig_name:<18s} | " + " | ".join(cells))

    # 3. Feltételes találati arány erős extrém jeleknél (+10s horizonton)
    print("\n--- 3. Erős Jelzések Feltételes Találati Aránya (+10s IC Markets mozgás) ---")
    y10 = fwd_ret_map[10.0]
    for s_name, thr in (("obi_10", 0.35), ("cvd_15s_btc", 10.0), ("basis_delta_5s", 4.0)):
        xv = np.array([float(rows[i].get(s_name, 0.0) or 0.0) for i in idx_g], dtype=np.float64)
        mp = (xv >= thr) & (y10 != 0.0)
        mn = (xv <= -thr) & (y10 != 0.0)
        n_tot = int(np.sum(mp) + np.sum(mn))
        if n_tot < 5:
            print(f"  {s_name:<16s} (|x|>={thr}): kevés extrém jel (n={n_tot})")
            continue
        hits = int(np.sum(y10[mp] > 0) + np.sum(y10[mn] < 0))
        avg_signed = float(np.mean(np.concatenate([y10[mp], -y10[mn]])))
        print(f"  {s_name:<16s} (|x|>={thr}): n={n_tot:4d} | Találat={100.0*hits/n_tot:5.1f}% | Átlag iránymozgás={avg_signed:+.2f}$")

    print(f"\n📌 Előléptetésre javasolt SIGINT csatornák (|IC|>=0.05 & |t|>=2.5): {promoted if promoted else 'Még nincs szignifikáns csatorna'}")
    return 0


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_LOG_JSONL
    raise SystemExit(evaluate(p))
