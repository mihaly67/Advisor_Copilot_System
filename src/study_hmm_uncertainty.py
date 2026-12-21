#!/usr/bin/env python3
"""
Tudományos megfigyelő vizsgálat (0% döntésbefolyásolás):
Van-e statisztikailag szignifikáns összefüggés a HMM bizonytalanság / anomália-score
és a következő 15-30 percben bekövetkező trendforduló, volatilitás-robbanás,
manipulációs kanóc/sweep, vagy a Meta-NN tévesztése között a féléves XAUUSD adaton?
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import pingouin as pg
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hmm_anomaly_detector import HMMAnomalyDetector
from meta_nn_controller import MetaNNController


def main():
    t0 = time.time()
    df = pd.read_parquet("/data/LGBM_copilot/data/xau_m1_halfyear_cache.parquet")
    ds = np.load("/data/LGBM_copilot/data/meta_nn_train_ds.npz")
    X_tf, X_glob, y_dir = ds["X_tf"], ds["X_glob"], ds["y_dir"]

    detector = HMMAnomalyDetector(instrument="XAUUSD")
    nn_ctrl = MetaNNController()
    nn_ctrl.model.eval()

    # Batch Meta-NN előrejelzés a 4,842 ponton (< 0.1s!)
    import torch
    with torch.no_grad():
        d_log, _, _, _ = nn_ctrl.model(
            torch.from_numpy(X_tf).to(nn_ctrl.device),
            torch.from_numpy(X_glob).to(nn_ctrl.device),
        )
        nn_pred = d_log.argmax(dim=-1).cpu().numpy()

    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)

    rows = []
    # Ugyanazok az indexek, mint train_meta_nn.py-ban: range(3000, len(df)-45, 60)
    indices = list(range(3000, len(df) - 45, 60))
    n_pts = min(len(indices), len(y_dir))
    print(f"[HMM Study] {n_pts:,} pont vizsgálata a féléves M1 adatbázison...", flush=True)

    for k in range(n_pts):
        idx = indices[k]
        w_df = df.iloc[idx - 120 : idx + 1][["time", "open", "high", "low", "close"]]
        res = detector.detect(w_df)
        if not res or res.get("anomaly_level") == "insufficient_data":
            continue

        mid = closes[idx]
        tr14 = np.maximum(
            highs[idx - 14 : idx] - lows[idx - 14 : idx],
            np.maximum(np.abs(highs[idx - 14 : idx] - closes[idx - 15 : idx - 1]), np.abs(lows[idx - 14 : idx] - closes[idx - 15 : idx - 1])),
        )
        atr_m1 = max(float(np.mean(tr14)), 0.05)
        atr_m15 = atr_m1 * 3.5

        past_15 = (mid - closes[idx - 15]) / atr_m15
        fut_15 = (closes[idx + 15] - mid) / atr_m15
        fut_30 = (closes[idx + 30] - mid) / atr_m15
        fut_hi = float(np.max(highs[idx + 1 : idx + 31]))
        fut_lo = float(np.min(lows[idx + 1 : idx + 31]))
        fut_range = (fut_hi - fut_lo) / atr_m15

        is_reversal = int((past_15 * fut_15 < 0) and (abs(past_15) >= 0.6) and (abs(fut_15) >= 0.7))
        # Manipuláció / kétirányú rángatás: nagy range (>= 2.2 ATR), de kicsi nettó elmozdulás (|fut_30| < 0.6 ATR)
        is_manip = int((fut_range >= 2.2) and (abs(fut_30) < 0.6))
        # Meta-NN iránytévesztés (amikor határozott BUY/SELL-t mondott, de az ellentétes irány jött be)
        nn_wrong = int((nn_pred[k] in (0, 1)) and (y_dir[k] in (0, 1)) and (nn_pred[k] != y_dir[k]))

        rows.append({
            "anom": float(res.get("anomaly_score", 0.0)),
            "uncert": 1.0 - float(res.get("state_confidence", 1.0)),
            "trans_p": float(res.get("transition_prob", 0.0)),
            "ll": float(res.get("log_likelihood", 0.0)),
            "lvl": str(res.get("anomaly_level", "NORMAL")),
            "fut_range": fut_range,
            "abs_fut_30": abs(fut_30),
            "is_reversal": is_reversal,
            "is_manip": is_manip,
            "nn_wrong": nn_wrong,
        })

    rdf = pd.DataFrame(rows)
    print(f"[HMM Study] Kész ({len(rdf):,} pont, {time.time()-t0:.1f}s).\n", flush=True)
    print("Eloszlás (anomaly_level):", rdf["lvl"].value_counts().to_dict())

    print("\n=== 1. SPEARMAN KORRELÁCIÓ (HMM metrikák vs Jövőbeli 15-30p események) ===")
    for x_col in ("anom", "uncert", "trans_p", "ll"):
        for y_col in ("fut_range", "abs_fut_30", "is_reversal", "is_manip", "nn_wrong"):
            rho, pval = stats.spearmanr(rdf[x_col], rdf[y_col])
            sig = "***" if pval < 0.001 else ("**" if pval < 0.01 else ("*" if pval < 0.05 else "n.s."))
            print(f"  {x_col:8s} vs {y_col:11s}: rho={rho:+.4f} | p={pval:.2e} ({sig})")

    print("\n=== 2. CSOPORTPRÓBA (Normál vs Figyelmeztető/Kritikus HMM anomália) ===")
    hi_anom = rdf[rdf["lvl"] != "normal"]
    lo_anom = rdf[rdf["lvl"] == "normal"]
    for target in ("fut_range", "abs_fut_30", "is_reversal", "is_manip", "nn_wrong"):
        u_stat, p_u = stats.mannwhitneyu(hi_anom[target], lo_anom[target], alternative="two-sided")
        print(
            f"  {target:11s}: Warn/Crit(n={len(hi_anom)})={hi_anom[target].mean():.3f} vs Normal(n={len(lo_anom)})={lo_anom[target].mean():.3f} | "
            f"p={p_u:.2e}"
        )


if __name__ == "__main__":
    main()
