#!/usr/bin/env python3
"""
Calibrate Broker Algo Twin & Multi-Scale Market Profile from Merkava_BTCUSD_v1.10_*.csv.
Measures:
  1. Channel deviations from Micro (10s), Meso (60s), Macro (300s) fair mid (mean, p90, p95, p99, max).
  2. Conditional snapback probability & magnitude at p90/p95 channel boundaries.
  3. Spread distribution (USD) & jump rate.
  4. Multi-scale swing/shoulder amplitudes and regime transition stats.
  5. Outputs /data/LGBM_copilot/state/broker_algo_profile_BTCUSD.json.
"""
import glob
import json
import os
import time
import numpy as np
import pandas as pd

MT5_FILES = "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files"
OUT_PATH = "/data/LGBM_copilot/state/broker_algo_profile_BTCUSD.json"


def time_ema(ts_sec: np.ndarray, vals: np.ndarray, tau_sec: float) -> np.ndarray:
    """Fast causal time-weighted EMA."""
    out = np.empty_like(vals)
    out[0] = vals[0]
    for i in range(1, len(vals)):
        dt = max(0.0, ts_sec[i] - ts_sec[i - 1])
        alpha = 1.0 - np.exp(-dt / tau_sec) if dt < 600.0 else 1.0
        out[i] = out[i - 1] + alpha * (vals[i] - out[i - 1])
    return out


def zigzag_swings(ts_sec: np.ndarray, mid: np.ndarray, rev_usd: float):
    """Extract zigzag swing amplitudes ($) and durations (s)."""
    if len(mid) < 10:
        return np.array([]), np.array([])
    amps, durs = [], []
    last_p = mid[0]
    last_t = ts_sec[0]
    ext_p = mid[0]
    ext_t = ts_sec[0]
    direction = 0
    for i in range(1, len(mid)):
        p = mid[i]
        t = ts_sec[i]
        if direction == 0:
            if p - last_p >= rev_usd:
                direction = 1
                ext_p, ext_t = p, t
            elif last_p - p >= rev_usd:
                direction = -1
                ext_p, ext_t = p, t
        elif direction == 1:
            if p > ext_p:
                ext_p, ext_t = p, t
            elif ext_p - p >= rev_usd:
                amps.append(ext_p - last_p)
                durs.append(max(0.1, ext_t - last_t))
                last_p, last_t = ext_p, ext_t
                ext_p, ext_t = p, t
                direction = -1
        else:
            if p < ext_p:
                ext_p, ext_t = p, t
            elif p - ext_p >= rev_usd:
                amps.append(last_p - ext_p)
                durs.append(max(0.1, ext_t - last_t))
                last_p, last_t = ext_p, ext_t
                ext_p, ext_t = p, t
                direction = 1
    return np.array(amps), np.array(durs)


def main():
    t0 = time.time()
    files = sorted(
        glob.glob(os.path.join(MT5_FILES, "Merkava_BTCUSD_v1.10_*.csv")),
        key=os.path.getmtime,
        reverse=True,
    )
    # Pick newest files up to ~1.5M ticks for fast, representative calibration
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

    # Filter out huge multi-minute gaps for dt stats
    dt = np.diff(ts_sec, prepend=ts_sec[0])
    valid_dt = dt[(dt > 0.0) & (dt < 30.0)]

    # Multi-scale fair mid EMAs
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
            "mean": round(float(np.mean(arr)), 3),
            "std": round(float(np.std(arr)), 3),
            "p50": round(float(np.percentile(arr, 50)), 3),
            "p75": round(float(np.percentile(arr, 75)), 3),
            "p90": round(float(np.percentile(arr, 90)), 3),
            "p95": round(float(np.percentile(arr, 95)), 3),
            "p99": round(float(np.percentile(arr, 99)), 3),
            "max": round(float(np.max(arr)), 3),
        }

    # Snapback analysis when dev_60s > p90
    sdev_60 = mid - ema_60s
    p90_60 = np.percentile(dev_60s, 90)
    p95_60 = np.percentile(dev_60s, 95)
    # Approximate +15 tick and +50 tick snapback
    snap_events_up = np.where((sdev_60[:-50] > p90_60) & (dt[:-50] < 5.0))[0]
    snap_events_dn = np.where((sdev_60[:-50] < -p90_60) & (dt[:-50] < 5.0))[0]
    rev_up = mid[snap_events_up] - mid[snap_events_up + 20] if len(snap_events_up) else np.array([0.0])
    rev_dn = mid[snap_events_dn + 20] - mid[snap_events_dn] if len(snap_events_dn) else np.array([0.0])
    snapback_prob = float(
        (np.sum(rev_up > 0) + np.sum(rev_dn > 0)) / max(1, len(rev_up) + len(rev_dn))
    )
    snapback_mean_usd = float(np.mean(np.concatenate([rev_up, rev_dn]))) if (len(rev_up) + len(rev_dn)) > 0 else 0.0

    # Multi-scale zigzag swings
    sw_micro_a, sw_micro_d = zigzag_swings(ts_sec, mid, 25.0)
    sw_meso_a, sw_meso_d = zigzag_swings(ts_sec, mid, 80.0)
    sw_macro_a, sw_macro_d = zigzag_swings(ts_sec, mid, 250.0)

    # Spread stats (with/without open positions)
    sp_no_pos = spread[pos_cnt == 0]
    sp_with_pos = spread[pos_cnt > 0]

    profile = {
        "ticks_analyzed": int(len(mid)),
        "price_mean": round(float(np.mean(mid)), 2),
        "dt_sec": stats(valid_dt),
        "spread_usd": stats(spread),
        "spread_no_pos_mean": round(float(np.mean(sp_no_pos)), 3) if len(sp_no_pos) else None,
        "spread_with_pos_mean": round(float(np.mean(sp_with_pos)), 3) if len(sp_with_pos) else None,
        "channel_dev_usd": {
            "micro_10s": stats(dev_10s),
            "meso_60s": stats(dev_60s),
            "macro_300s": stats(dev_300s),
            "macro_900s": stats(dev_900s),
        },
        "snapback_at_p90_60s": {
            "threshold_usd": round(float(p90_60), 2),
            "p95_usd": round(float(p95_60), 2),
            "prob_revert_20ticks": round(snapback_prob, 4),
            "mean_revert_usd": round(snapback_mean_usd, 3),
        },
        "swings": {
            "micro_25": {"count": int(len(sw_micro_a)), "amp": stats(sw_micro_a) if len(sw_micro_a) else {}, "dur_s": stats(sw_micro_d) if len(sw_micro_d) else {}},
            "meso_80": {"count": int(len(sw_meso_a)), "amp": stats(sw_meso_a) if len(sw_meso_a) else {}, "dur_s": stats(sw_meso_d) if len(sw_meso_d) else {}},
            "macro_250": {"count": int(len(sw_macro_a)), "amp": stats(sw_macro_a) if len(sw_macro_a) else {}, "dur_s": stats(sw_macro_d) if len(sw_macro_d) else {}},
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(profile, f, indent=2)
    print(json.dumps(profile, indent=2))


if __name__ == "__main__":
    main()
