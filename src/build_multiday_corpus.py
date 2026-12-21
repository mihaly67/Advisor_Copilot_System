#!/usr/bin/env python3
"""
build_multiday_corpus.py — Többnapos Kauzális 1s Valós Korpusz Építő (Dec 01–04 XAUUSD)

Különböző napok & napszakok (Dec 01–04, 5 független piaci session, ~126k valós 1s tick)
összefűzése szigorú szegmens-határokkal (seg_starts / seg_ends), hogy a tanítás során
egyetlen epizód se lépjen át napközbeni/éjszakai szüneten, és a Dec 07–09 pályák
100%-ban érintetlen vak vizsga-csataterek maradjanak!
"""
import glob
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

HIST_PATH = "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/history_init.csv"
MT5_FILES_DIR = "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files"
OUT_PATH = "/data/LGBM_copilot/data/real_xauusd_dec01_04.npz"


def load_multiday_ticks() -> pd.DataFrame:
    pattern = os.path.join(MT5_FILES_DIR, "Merkava_XAUUSD_v1.10_2026120[1-4]*.csv")
    files = sorted(glob.glob(pattern))
    cols = ["TickMSC", "Bid", "Ask", "Hybrid_MACD", "Hybrid_DFCurve", "Flow_MFI", "Flow_Delta"]
    frames = []
    for p in files:
        if os.path.getsize(p) < 1_000_000:
            continue
        df = pd.read_csv(p, usecols=cols)
        df["sec"] = (df["TickMSC"] // 1000).astype("int64")
        sec_df = df.groupby("sec", as_index=False).last()
        frames.append(sec_df)
        print(f"  + {os.path.basename(p)}: {len(sec_df)} 1s tick", flush=True)
    full = pd.concat(frames, ignore_index=True)
    full = full.sort_values("sec").drop_duplicates(subset=["sec"], keep="last").reset_index(drop=True)
    return full


def main():
    t0 = time.time()
    print("[1/4] Dec 01-04 valós 1s tickek + history_init betöltése...", flush=True)
    ticks_df = load_multiday_ticks()
    bars_df = pd.read_csv(HIST_PATH).sort_values("time").drop_duplicates(subset=["time"]).reset_index(drop=True)

    tick_secs = ticks_df["sec"].values.astype(np.int64)
    # 2 perces kauzális makró-rács (120s), miközben az 1s árak/áramlás teljes 1s felbontású!
    bucket_sec = 120
    tick_bkts = (tick_secs // bucket_sec) * bucket_sec
    unique_bkts = np.unique(tick_bkts)
    print(f"  Összes 1s tick: {len(ticks_df)} | Egyedi 2m makró ablak: {len(unique_bkts)}", flush=True)

    bar_times = bars_df["time"].values.astype(np.int64)
    bar_records = bars_df.to_dict("records")

    print("[2/4] MultiTimeframeTRATCN GPU betöltése...", flush=True)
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

        if (idx_m + 1) % 100 == 0 or idx_m == len(unique_bkts) - 1:
            el = time.time() - t_loop
            eta = el / (idx_m + 1) * (len(unique_bkts) - idx_m - 1)
            print(f"    Ablak {idx_m + 1}/{len(unique_bkts)} ({el:.1f}s, ETA {eta:.0f}s)", flush=True)

    print("[3/4] 1s szekvencia & szegmens-határok (>60s szünetnél vágva) mentése...", flush=True)
    N = len(ticks_df)
    mat_min = np.zeros((N, 16), dtype=np.float32)
    default_row = np.array([4200.0, 4205.0, 0.0, 0.0, 50.0, 0.0, 50.0, 0.0, 0.0, 0.0, 0.33, 0.33, 0.0, 0.0, 1.5, 4.0], dtype=np.float32)
    last_good = default_row
    for i in range(N):
        r = bkt_feats.get(int(tick_bkts[i]))
        if r is not None:
            last_good = r
        mat_min[i] = last_good

    gaps = np.where(np.diff(tick_secs) > 60)[0]
    cuts = [0] + [int(g + 1) for g in gaps] + [N]
    seg_starts, seg_ends = [], []
    for s0, s1 in zip(cuts[:-1], cuts[1:]):
        if s1 - s0 >= 1200:
            seg_starts.append(s0)
            seg_ends.append(s1)
    print(f"  Érvényes összefüggő szegmensek (>=20 perc): {list(zip(seg_starts, seg_ends))}", flush=True)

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
        seg_starts=np.array(seg_starts, dtype=np.int64),
        seg_ends=np.array(seg_ends, dtype=np.int64),
    )
    print(f"[4/4] ✅ Mentve: {OUT_PATH} ({N} tick, {len(seg_starts)} szegmens, {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
