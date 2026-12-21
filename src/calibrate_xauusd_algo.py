#!/usr/bin/env python3
"""
Calibrate XAUUSD Broker Algo Twin & Multi-Scale Market Profile from Merkava_XAUUSD_v1.10_*.csv.
Outputs /data/LGBM_copilot/state/broker_algo_profile_XAUUSD.json.
"""
import glob
import json
import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, "/data/LGBM_copilot/src")
from calibrate_broker_algo import time_ema, zigzag_swings

MT5_FILES = "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files"
OUT_PATH = "/data/LGBM_copilot/state/broker_algo_profile_XAUUSD.json"


def main():
    t0 = time.time()
    files = sorted(
        glob.glob(os.path.join(MT5_FILES, "Merkava_XAUUSD_v1.10_*.csv")),
        key=os.path.getmtime,
        reverse=True,
    )
    use_cols = ["TickMSC", "Bid", "Ask", "Spread", "PosCount", "TotalLots"]
    dfs = []
    total_rows = 0
    for f in files:
        sz = os.path.getsize(f)
        if sz < 1_000_000:
            continue
        print(f"Loading {os.path.basename(f)} ({sz/1e6:.1f} MB)...")
        df = pd.read_csv(f, usecols=use_cols, on_bad_lines="skip")
        df = df.dropna(subset=["TickMSC", "Bid", "Ask"])
        dfs.append(df)
        total_rows += len(df)
        if total_rows >= 1_200_000:
            break

    full = pd.concat(dfs, ignore_index=True)
    full = full.sort_values("TickMSC").reset_index(drop=True)
    ts_sec = full["TickMSC"].to_numpy(dtype=np.float64) / 1000.0
    bid = full["Bid"].to_numpy(dtype=np.float64)
    ask = full["Ask"].to_numpy(dtype=np.float64)
    mid = 0.5 * (bid + ask)
    spread = ask - bid
    pos_cnt = full["PosCount"].to_numpy(dtype=np.float64)

    dt = np.diff(ts_sec, prepend=ts_sec[0])
    valid_dt = dt[(dt > 0.0) & (dt < 30.0)]

    ema_10s = time_ema(ts_sec, mid, 10.0)
    ema_60s = time_ema(ts_sec, mid, 60.0)
    ema_300s = time_ema(ts_sec, mid, 300.0)
    ema_900s = time_ema(ts_sec, mid, 900.0)

    dev_10s = np.abs(mid - ema_10s)
    dev_60s = np.abs(mid - ema_60s)
    dev_300s = np.abs(mid - ema_300s)
    dev_900s = np.abs(mid - ema_900s)

    def stats(arr):
        return {
            "mean": round(float(np.mean(arr)), 4),
            "std": round(float(np.std(arr)), 4),
            "p50": round(float(np.percentile(arr, 50)), 4),
            "p75": round(float(np.percentile(arr, 75)), 4),
            "p90": round(float(np.percentile(arr, 90)), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
            "p99": round(float(np.percentile(arr, 99)), 4),
            "max": round(float(np.max(arr)), 4),
        }

    sdev_60 = mid - ema_60s
    p90_60 = np.percentile(dev_60s, 90)
    p95_60 = np.percentile(dev_60s, 95)
    snap_up = np.where((sdev_60[:-50] > p90_60) & (dt[:-50] < 5.0))[0]
    snap_dn = np.where((sdev_60[:-50] < -p90_60) & (dt[:-50] < 5.0))[0]
    rev_up = mid[snap_up] - mid[snap_up + 20] if len(snap_up) else np.array([0.0])
    rev_dn = mid[snap_dn + 20] - mid[snap_dn] if len(snap_dn) else np.array([0.0])
    snapback_prob = float((np.sum(rev_up > 0) + np.sum(rev_dn > 0)) / max(1, len(rev_up) + len(rev_dn)))
    snapback_mean = float(np.mean(np.concatenate([rev_up, rev_dn]))) if (len(rev_up) + len(rev_dn)) > 0 else 0.0

    # XAUUSD zigzag reversals: $1.00 micro, $3.50 meso, $10.00 macro
    sw_micro_a, sw_micro_d = zigzag_swings(ts_sec, mid, 1.0)
    sw_meso_a, sw_meso_d = zigzag_swings(ts_sec, mid, 3.5)
    sw_macro_a, sw_macro_d = zigzag_swings(ts_sec, mid, 10.0)

    sp_no_pos = spread[pos_cnt == 0]
    sp_with_pos = spread[pos_cnt > 0]

    profile = {
        "symbol": "XAUUSD",
        "ticks_analyzed": int(len(mid)),
        "price_mean": round(float(np.mean(mid)), 2),
        "dt_sec": stats(valid_dt),
        "spread_usd": stats(spread),
        "spread_no_pos_mean": round(float(np.mean(sp_no_pos)), 4) if len(sp_no_pos) else None,
        "spread_with_pos_mean": round(float(np.mean(sp_with_pos)), 4) if len(sp_with_pos) else None,
        "channel_dev_usd": {
            "micro_10s": stats(dev_10s),
            "meso_60s": stats(dev_60s),
            "macro_300s": stats(dev_300s),
            "macro_900s": stats(dev_900s),
        },
        "snapback_at_p90_60s": {
            "threshold_usd": round(float(p90_60), 4),
            "p95_usd": round(float(p95_60), 4),
            "prob_revert_20ticks": round(snapback_prob, 4),
            "mean_revert_usd": round(snapback_mean, 4),
        },
        "swings": {
            "micro_1": {"count": int(len(sw_micro_a)), "amp": stats(sw_micro_a) if len(sw_micro_a) else {}, "dur_s": stats(sw_micro_d) if len(sw_micro_d) else {}},
            "meso_3_5": {"count": int(len(sw_meso_a)), "amp": stats(sw_meso_a) if len(sw_meso_a) else {}, "dur_s": stats(sw_meso_d) if len(sw_meso_d) else {}},
            "macro_10": {"count": int(len(sw_macro_a)), "amp": stats(sw_macro_a) if len(sw_macro_a) else {}, "dur_s": stats(sw_macro_d) if len(sw_macro_d) else {}},
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }

    with open(OUT_PATH, "w") as f:
        json.dump(profile, f, indent=2)
    print(json.dumps(profile, indent=2))


if __name__ == "__main__":
    main()
