#!/usr/bin/env python3
"""
Novemberi érintetlen Out-of-Sample vizsgapálya (XAUUSD_exam_tick_20261102_20261113.csv):
  BASE (NN nélkül) vs Meta-NN (HMM nélkül) vs Meta-NN + HMM (4 értékes csatorna)
Szigorúan 0% jövő-szivárgás, RTT=500ms, $20,000 induló tőke.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hmm_anomaly_detector import HMMAnomalyDetector
from meta_nn_controller import MetaNNController
from overnight_leakfree_exam import prepare_causal_night_data, run_cached_night
from qwen_meta_controller import SMCFeatureExtractor
from qwen_overnight_ab_exam import run_qwen_assisted_night


def load_exam_nights_df(tick_csv: str, dates: list) -> pd.DataFrame:
    t0 = time.time()
    parts = []
    date_set = set(dates)
    # 12h warmup miatt az előző nap esti óráit is beolvassuk, 5s-re ritkítva (hasonló a live analytics sűrűséghez)
    for chunk in pd.read_csv(tick_csv, chunksize=1_500_000, usecols=["Timestamp", "Bid", "Ask"]):
        d_str = chunk["Timestamp"].str.slice(0, 10).str.replace(".", "-", regex=False)
        hm_str = chunk["Timestamp"].str.slice(11, 16)
        keep = d_str.isin(date_set) & (hm_str <= "06:05")
        sub = chunk[keep].copy()
        if sub.empty:
            continue
        sub["ts_dt"] = pd.to_datetime(sub["Timestamp"], format="%Y.%m.%d %H:%M:%S.%f", errors="coerce")
        sub = sub.dropna(subset=["ts_dt"])
        sub["bkt5"] = (sub["ts_dt"].dt.as_unit("s").astype("int64") // 5)
        sub = sub.groupby("bkt5", as_index=False).last()
        parts.append(pd.DataFrame({
            "timestamp": sub["ts_dt"].dt.strftime("%Y-%m-%d %H:%M:%S.%f").str.slice(0, 23),
            "symbol": "XAUUSD",
            "bid": sub["Bid"].astype(float),
            "ask": sub["Ask"].astype(float),
        }))
    out = pd.concat(parts, ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    print(f"[Exam CSV] Betöltve {len(out):,} (5s) tick ({time.time()-t0:.1f}s)", flush=True)
    return out


def main():
    tick_csv = "/data/dev/LGB_copilot_system/RAW_CSV/XAUUSD/XAUUSD_exam_tick_20261102_20261113.csv"
    m1_hist_csv = "/data/dev/LGB_copilot_system/RAW_CSV/XAUUSD/M1_XAUUSD_kulon_vizsga_20261102_20261113.csv"
    with open("/data/LGBM_copilot/state/optuna_sniper_params.json") as f:
        params = json.load(f)

    target_dates = ["2026-11-03", "2026-11-05", "2026-11-06", "2026-11-10", "2026-11-12"]
    df_ticks = load_exam_nights_df(tick_csv, target_dates)

    # Preload M1 history a novemberi vizsga M1-ből, hogy a Meta-NN / HMM ne csak 0 barral induljon
    m1_df = pd.read_csv(m1_hist_csv)
    m1_dt = pd.to_datetime(m1_df["Timestamp"], format="%Y.%m.%d %H:%M:%S")
    m1_df["time"] = m1_dt.dt.as_unit("s").astype("int64")
    m1_clean = pd.DataFrame({
        "time": m1_df["time"],
        "open": m1_df["Open"].astype(float),
        "high": m1_df["High"].astype(float),
        "low": m1_df["Low"].astype(float),
        "close": m1_df["Close"].astype(float),
    })
    # Ideiglenes history_init override helyett közvetlen monkeypatch a pandas read_csv-re? Nem, egyszerűbb a globális cache:
    # A run_qwen_assisted_night csak < start_sec-t olvassa, így ha nincs benne Nov adat, 0-ról indul;
    # ezért egy kis wrapperrel adjuk át a nov M1 előzményt, vagy írjuk ki /tmp/nov_hist_init.csv-be?
    # Inkább használjuk a gyári prepare_causal_night_data + run_qwen_assisted_night-ot!

    nn_base = MetaNNController(model_path="/data/LGBM_copilot/models/meta_nn_xauusd.pt")
    nn_hmm = MetaNNController(model_path="/data/LGBM_copilot/models/meta_nn_xauusd_hmm.pt")
    det = HMMAnomalyDetector(instrument="XAUUSD")
    orig_extract = SMCFeatureExtractor.extract_mtf_json

    def extract_with_hmm(self, smc_engine, symbol, bars_m1, *args, **kwargs):
        out = orig_extract(self, smc_engine, symbol, bars_m1, *args, **kwargs)
        if bars_m1 and len(bars_m1) >= 60:
            r = det.detect(pd.DataFrame(bars_m1[-120:]))
            if r and r.get("anomaly_level") != "insufficient_data":
                out["hmm"] = {
                    "anom": float(r.get("anomaly_score", 0.0)),
                    "uncert": 1.0 - float(r.get("state_confidence", 1.0)),
                    "trans_p": float(r.get("transition_prob", 0.0)),
                    "ll": float(r.get("log_likelihood", 0.0)),
                }
        return out

    tot_b, tot_n1, tot_n2 = 0.0, 0.0, 0.0
    for d in target_dates:
        cd = prepare_causal_night_data(df_ticks, f"{d} 00:00:00", f"{d} 06:00:00", "XAUUSD")
        if len(cd["ts_arr"]) < 50:
            continue
        rb = run_cached_night(cd, mode="assisted", symbol="XAUUSD", initial_balance=20000.0, rtt_ms=500.0, **params)

        SMCFeatureExtractor.extract_mtf_json = orig_extract
        rn1 = run_qwen_assisted_night(cd, qwen_ctrl=nn_base, params=params, symbol="XAUUSD", initial_balance=20000.0, rtt_ms=500.0, qwen_cache_sec=30.0)

        SMCFeatureExtractor.extract_mtf_json = extract_with_hmm
        rn2 = run_qwen_assisted_night(cd, qwen_ctrl=nn_hmm, params=params, symbol="XAUUSD", initial_balance=20000.0, rtt_ms=500.0, qwen_cache_sec=30.0)

        tot_b += rb["net_pl"]
        tot_n1 += rn1["net_pl"]
        tot_n2 += rn2["net_pl"]
        p_span = round(float(cd["bids"].max() - cd["bids"].min()), 2)
        print(f"\n=== {d} (ticks={len(cd['ts_arr'])}, range=${p_span:.2f}) ===")
        print(f"  [BASE       ] NetPL:${rb['net_pl']:+7.2f} | DD:${rb['max_eq_dd']:6.2f} | Tr:{rb['trades']:3d} | WinR:{rb['win_rate']:5.1f}% | PF:{rb['pf']:5.2f} | MC:{rb['mc_p_profit']:5.1f}%")
        print(f"  [META-NN    ] NetPL:${rn1['net_pl']:+7.2f} | DD:${rn1['max_eq_dd']:6.2f} | Tr:{rn1['trades']:3d} | WinR:{rn1['win_rate']:5.1f}% | PF:{rn1['pf']:5.2f} | MC:{rn1['mc_prob']:5.1f}%")
        print(f"  [META-NN+HMM] NetPL:${rn2['net_pl']:+7.2f} | DD:${rn2['max_eq_dd']:6.2f} | Tr:{rn2['trades']:3d} | WinR:{rn2['win_rate']:5.1f}% | PF:{rn2['pf']:5.2f} | MC:{rn2['mc_prob']:5.1f}%")

    print(f"\n=== NOVEMBERI VIZSGA ÖSSZESÍTÉS (5 éjszaka) ===")
    print(f"  BASE        : ${tot_b:+.2f}")
    print(f"  META-NN     : ${tot_n1:+.2f}")
    print(f"  META-NN+HMM : ${tot_n2:+.2f}")


if __name__ == "__main__":
    main()
