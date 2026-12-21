#!/usr/bin/env python3
"""
build_dec10_unseen_track.py — 100%-ban Érintetlen Dec 10 Élő Csatatér NPZ Építő
"""
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, "/data/LGBM_copilot/src")
sys.path.insert(0, "/data/LGBM_copilot/src/htf_advisor")

from smc_engine import SMCEngine
from advisor.tra_tcn_mtf import MultiTimeframeTRATCN
from mtf_drift_mcts import MTFDriftAnalyzer
from build_real_market_tracks import _extract_smc_features

CSV_PATH = "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/Merkava_XAUUSD_v1.10_20261210_185725.csv"
HIST_PATH = "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/history_init.csv"
OUT_PATH = "/data/LGBM_copilot/data/real_xauusd_dec10_unseen.npz"


def main():
    t0 = time.time()
    print("[1/4] Dec 10 valós 1s tickek + history_init betöltése...", flush=True)
    cols = ["TickMSC", "Bid", "Ask", "Hybrid_MACD", "Hybrid_DFCurve", "Flow_MFI", "Flow_Delta"]
    df = pd.read_csv(CSV_PATH, usecols=cols)
    df["sec"] = (df["TickMSC"] // 1000).astype("int64")
    ticks_df = df.groupby("sec", as_index=False).last().sort_values("sec").reset_index(drop=True)
    bars_df = pd.read_csv(HIST_PATH).sort_values("time").drop_duplicates(subset=["time"]).reset_index(drop=True)

    tick_secs = ticks_df["sec"].values.astype(np.int64)
    bucket_sec = 120
    tick_bkts = (tick_secs // bucket_sec) * bucket_sec
    unique_bkts = np.unique(tick_bkts)
    print(f"  Dec 10 1s tick: {len(ticks_df)} | Időtáv: {(tick_secs[-1] - tick_secs[0]) / 60.0:.1f} perc | Makró ablakok: {len(unique_bkts)}", flush=True)

    bar_times = bars_df["time"].values.astype(np.int64)
    bar_records = bars_df.to_dict("records")

    print("[2/4] MultiTimeframeTRATCN + SMC + MTF kauzális számítás...", flush=True)
    tcn_engine = MultiTimeframeTRATCN(symbol="XAUUSD")
    bkt_feats = {}
    t_loop = time.time()
    for idx_m, m_ep in enumerate(unique_bkts):
        end_pos = int(np.searchsorted(bar_times, m_ep, side="left"))
        start_pos = max(0, end_pos - 360)
        sub = bars_df.iloc[start_pos:end_pos].copy()
        if len(sub) < 60:
            continue

        px_ref = float(sub["close"].iloc[-1])
        atr_m1 = float((sub["high"] - sub["low"]).tail(14).mean())
        if not np.isfinite(atr_m1) or atr_m1 <= 0.05:
            atr_m1 = 1.0

        try:
            smc_res = SMCEngine.analyze_micro(sub.tail(140).copy(), window_bars=140, swing_len=3, detail_level="normal")
            lo, hi, smc_b, pp_d, pp_c, sp_d, sp_p, n_bull, n_bear, sw_d = _extract_smc_features(smc_res, px_ref, atr_m1)
        except Exception:
            lo, hi, smc_b, pp_d, pp_c, sp_d, sp_p, n_bull, n_bear, sw_d = (
                px_ref - 2.0, px_ref + 2.0, 0.0, 0.0, 50.0, 0.0, 50.0, 0.0, 0.0, 0.0
            )

        try:
            mtf_res = MTFDriftAnalyzer.analyze(bar_records[start_pos:end_pos], px_ref)
            mtf_b = str(mtf_res.get("bias", "NEUTRAL")).upper()
            mtf_s = float(mtf_res.get("strength", 0.0))
            mtf_signed = mtf_s if mtf_b == "BULLISH" else (-mtf_s if mtf_b == "BEARISH" else 0.0)
        except Exception:
            mtf_signed = 0.0

        try:
            tcn_res = tcn_engine.evaluate_all(sub)
            cf = tcn_res.get("confluence", {}) or {}
            t_pl = float(cf.get("p_long_weighted", 0.33))
            t_ps = float(cf.get("p_short_weighted", 0.33))
            t_bv = float(cf.get("bull_votes", 0))
            t_bv_s = float(cf.get("bear_votes", 0))
            tfs = tcn_res.get("timeframes", {}) or {}
            sig_1m = str(tfs.get("1m", {}).get("signal", "HOLD")).upper()
            sig_2m = str(tfs.get("2m", {}).get("signal", "HOLD")).upper()
            fast_d = (1.0 if sig_1m == "LONG" else (-1.0 if sig_1m == "SHORT" else 0.0)) * 0.5 + (
                1.0 if sig_2m == "LONG" else (-1.0 if sig_2m == "SHORT" else 0.0)
            ) * 0.5
        except Exception:
            t_pl, t_ps, t_bv, t_bv_s, fast_d = 0.33, 0.33, 0.0, 0.0, 0.0

        w15 = sub.tail(15)
        range_15m = float(w15["high"].max() - w15["low"].min()) if len(w15) > 0 else atr_m1

        bkt_feats[int(m_ep)] = np.array([
            lo, hi, smc_b, pp_d, pp_c, sp_d, sp_p, n_bull - n_bear, sw_d,
            mtf_signed, t_pl, t_ps, (t_bv - t_bv_s) / 5.0, fast_d, atr_m1, range_15m
        ], dtype=np.float32)

        if (idx_m + 1) % 30 == 0 or idx_m == len(unique_bkts) - 1:
            el = time.time() - t_loop
            print(f"    Ablak {idx_m + 1}/{len(unique_bkts)} ({el:.1f}s)", flush=True)

    print("[3/4] 1s szekvencia összefűzése & mentése...", flush=True)
    N = len(ticks_df)
    mat_min = np.zeros((N, 16), dtype=np.float32)
    default_row = np.array([3700.0, 3720.0, 0.0, 0.0, 50.0, 0.0, 50.0, 0.0, 0.0, 0.0, 0.33, 0.33, 0.0, 0.0, 1.5, 4.0], dtype=np.float32)
    last_good = default_row
    for i in range(N):
        r = bkt_feats.get(int(tick_bkts[i]))
        if r is not None:
            last_good = r
        mat_min[i] = last_good

    np.savez_compressed(
        OUT_PATH,
        ts=tick_secs,
        bid=ticks_df["Bid"].values.astype(np.float64),
        ask=ticks_df["Ask"].values.astype(np.float64),
        flow_delta=ticks_df["Flow_Delta"].values.astype(np.float32),
        flow_mfi=ticks_df["Flow_MFI"].values.astype(np.float32),
        df_curve=ticks_df["Hybrid_DFCurve"].values.astype(np.float32),
        macd_hist=ticks_df["Hybrid_MACD"].values.astype(np.float32),
        box_lo=mat_min[:, 0],
        box_hi=mat_min[:, 1],
        smc_bias=mat_min[:, 2],
        polars_dir=mat_min[:, 3],
        polars_conf=mat_min[:, 4],
        chart_dir=mat_min[:, 5],
        chart_prob=mat_min[:, 6],
        zone_imb=mat_min[:, 7],
        sweep_dir=mat_min[:, 8],
        mtf_signed=mat_min[:, 9],
        tcn_p_long=mat_min[:, 10],
        tcn_p_short=mat_min[:, 11],
        tcn_vote_norm=mat_min[:, 12],
        tcn_fast_dir=mat_min[:, 13],
        atr_m1=mat_min[:, 14],
        range_15m=mat_min[:, 15],
    )
    print(f"[4/4] ✅ Mentve: {OUT_PATH} ({N} tick, {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
