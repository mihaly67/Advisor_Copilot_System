#!/usr/bin/env python3
"""
build_real_market_tracks.py — Kauzális 1s Valós Piaci Pálya-Építő (Dec 08–09 XAUUSD)

Összefűzi a két valós IC Markets Merkava tick-naplót (Dec 8 éjjel 9.1h + Dec 9 este/rali/csendesedés 5.0h)
és a 10,000 báros M1 történetet (`history_init.csv`):
  1. Tick-szintű (1s) valós adatok (ZERO brókeri manipuláció, ZERO szintetikus zaj):
     ts, bid, ask, spread, flow_delta (valós Delta Force), flow_mfi (3-as MFI), df_curve (Pulse), macd_hist
  2. Percenkénti 100% kauzális (csak lezárt múltbeli M1 bárokból, zero lookahead) engine-kimenetek:
     - SMCEngine: box_lo, box_hi, box_eq, smc_bias, polars_dir, polars_conf, chart_dir, chart_prob,
                  near_bull_zone, near_bear_zone, sweep_dir, atr_m1
     - MultiTimeframeTRATCN (GPU 1m-10m): tcn_p_long, tcn_p_short, tcn_vote_diff, tcn_fast_dir, tcn_score
     - MTFDriftAnalyzer (M5/M15/M30): mtf_signed
Kimenet: /data/LGBM_copilot/data/real_xauusd_tracks_dec08_09.npz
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

HIST_PATH = "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/history_init.csv"
MERKAVA_FILES = [
    "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/Merkava_XAUUSD_v1.10_20261208_191004.csv",
    "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/Merkava_XAUUSD_v1.10_20261209_182547.csv",
]
OUT_PATH = "/data/LGBM_copilot/data/real_xauusd_tracks_dec08_09.npz"


def load_1s_ticks() -> pd.DataFrame:
    frames = []
    cols = ["TickMSC", "Bid", "Ask", "Hybrid_MACD", "Hybrid_DFCurve", "Flow_MFI", "Flow_Delta"]
    for p in MERKAVA_FILES:
        df = pd.read_csv(p, usecols=cols)
        df["sec"] = (df["TickMSC"] // 1000).astype("int64")
        # 1s záró állapot minden másodpercre (utolsó valós tick abban a másodpercben)
        sec_df = df.groupby("sec", as_index=False).last()
        frames.append(sec_df)
    full = pd.concat(frames, ignore_index=True)
    full = full.sort_values("sec").drop_duplicates(subset=["sec"], keep="last").reset_index(drop=True)
    return full


def _extract_smc_features(smc_res: dict, px: float, atr_val: float):
    lo = float(smc_res.get("local_low") or (px - 2.0 * atr_val))
    hi = float(smc_res.get("local_high") or (px + 2.0 * atr_val))
    if hi <= lo + 0.5:
        lo = px - max(2.0, atr_val)
        hi = px + max(2.0, atr_val)
    bias_s = str(smc_res.get("local_bias", "NEUTRAL")).upper()
    smc_bias = 1.0 if bias_s == "BULLISH" else (-1.0 if bias_s == "BEARISH" else 0.0)

    pp = smc_res.get("polars_prediction", {}) or {}
    pp_sig = str(pp.get("signal", "")).upper()
    pp_conf = float(pp.get("confidence", 50.0))
    pp_dir = 1.0 if ("BUY" in pp_sig or "LONG" in pp_sig) else (-1.0 if ("SELL" in pp_sig or "SHORT" in pp_sig) else 0.0)

    sp = smc_res.get("state_prediction", {}) or {}
    sp_dir_s = str(sp.get("direction", "WAIT")).upper()
    sp_prob = float(sp.get("probability", 50.0))
    sp_dir = 1.0 if ("LONG" in sp_dir_s or "BUY" in sp_dir_s) else (-1.0 if ("SHORT" in sp_dir_s or "SELL" in sp_dir_s) else 0.0)

    # Támasz / ellenállás zóna (FVG + OB + Swap) közelség az aktuális ár körül (<= 1.2 ATR)
    near_bull = 0.0
    near_bear = 0.0
    thr = max(0.8, 1.25 * atr_val)
    for lst_key in ("fair_value_gaps", "order_blocks", "swap_zones"):
        for z in (smc_res.get(lst_key) or []):
            t_s = str(z.get("type", "")).upper()
            z_top = float(z.get("top", 0.0))
            z_bot = float(z.get("bottom", 0.0))
            if z_top <= 0 or z_bot <= 0:
                continue
            dist = 0.0 if z_bot <= px <= z_top else min(abs(px - z_top), abs(px - z_bot))
            if dist <= thr:
                if "BULL" in t_s:
                    near_bull = max(near_bull, 1.0 - dist / thr)
                elif "BEAR" in t_s:
                    near_bear = max(near_bear, 1.0 - dist / thr)

    sweep_dir = 0.0
    sweeps = smc_res.get("sweeps") or []
    if sweeps:
        sw = sweeps[-1]
        sw_p = float(sw.get("swept_price", sw.get("level", 0.0)))
        if sw_p > 0 and abs(px - sw_p) <= max(1.5, 2.0 * atr_val):
            st_s = str(sw.get("type", "")).upper()
            sweep_dir = 1.0 if "SSL" in st_s else (-1.0 if "BSL" in st_s else 0.0)

    return lo, hi, smc_bias, pp_dir, pp_conf, sp_dir, sp_prob, near_bull, near_bear, sweep_dir


def main():
    t_start = time.time()
    print("[1/4] Valós 1s tickek és M1 historia betöltése...", flush=True)
    ticks_df = load_1s_ticks()
    bars_df = pd.read_csv(HIST_PATH).sort_values("time").drop_duplicates(subset=["time"]).reset_index(drop=True)
    print(f"  1s ticks: {len(ticks_df)} | M1 bars: {len(bars_df)}", flush=True)

    tick_secs = ticks_df["sec"].values.astype(np.int64)
    tick_mins = (tick_secs // 60) * 60
    unique_mins = np.unique(tick_mins)
    print(f"  Egyedi aktív percek causal engine kiértékeléshez: {len(unique_mins)}", flush=True)

    bar_times = bars_df["time"].values.astype(np.int64)
    bar_records = bars_df.to_dict("records")

    print("[2/4] MultiTimeframeTRATCN GPU motor betöltése...", flush=True)
    tcn_engine = MultiTimeframeTRATCN(symbol="XAUUSD")

    # Per-minute cache szótár: minute_epoch -> 16 float feature vector
    min_feats = {}
    t_loop = time.time()
    for idx_m, m_ep in enumerate(unique_mins):
        # Szigorúan kauzális: csak a lezárt előző percekig (`bar_times < m_ep`) nézünk vissza!
        end_pos = int(np.searchsorted(bar_times, m_ep, side="left"))
        start_pos = max(0, end_pos - 360)
        sub = bars_df.iloc[start_pos:end_pos].copy()
        if len(sub) < 60:
            continue

        px_ref = float(sub["close"].iloc[-1])
        atr_m1 = float((sub["high"] - sub["low"]).tail(14).mean())
        if not np.isfinite(atr_m1) or atr_m1 <= 0.05:
            atr_m1 = 1.0

        # 1. SMCEngine (utolsó 140 lezárt M1 bar)
        sub_smc = sub.tail(140).copy()
        try:
            smc_res = SMCEngine.analyze_micro(sub_smc, window_bars=140, swing_len=3, detail_level="normal")
            lo, hi, smc_b, pp_d, pp_c, sp_d, sp_p, n_bull, n_bear, sw_d = _extract_smc_features(smc_res, px_ref, atr_m1)
        except Exception:
            lo, hi, smc_b, pp_d, pp_c, sp_d, sp_p, n_bull, n_bear, sw_d = (
                px_ref - 2.0, px_ref + 2.0, 0.0, 0.0, 50.0, 0.0, 50.0, 0.0, 0.0, 0.0
            )

        # 2. MTFDriftAnalyzer
        try:
            sub_recs = bar_records[start_pos:end_pos]
            mtf_res = MTFDriftAnalyzer.analyze(sub_recs, px_ref)
            mtf_b = str(mtf_res.get("bias", "NEUTRAL")).upper()
            mtf_s = float(mtf_res.get("strength", 0.0))
            mtf_signed = mtf_s if mtf_b == "BULLISH" else (-mtf_s if mtf_b == "BEARISH" else 0.0)
        except Exception:
            mtf_signed = 0.0

        # 3. TRA-TCN MTF GPU (1m-10m)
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

        # Utolsó 15 perc ársáv / kitörés mértéke
        w15 = sub.tail(15)
        range_15m = float(w15["high"].max() - w15["low"].min()) if len(w15) > 0 else atr_m1

        min_feats[int(m_ep)] = np.array([
            lo, hi, smc_b, pp_d, pp_c, sp_d, sp_p, n_bull - n_bear, sw_d,
            mtf_signed, t_pl, t_ps, (t_bv - t_bv_s) / 5.0, fast_d, atr_m1, range_15m
        ], dtype=np.float32)

        if (idx_m + 1) % 100 == 0 or idx_m == len(unique_mins) - 1:
            el = time.time() - t_loop
            eta = el / (idx_m + 1) * (len(unique_mins) - idx_m - 1)
            print(f"    Perc {idx_m + 1}/{len(unique_mins)} kész ({el:.1f}s, ETA {eta:.0f}s)", flush=True)

    print("[3/4] 1s tick-sorozatra vetítés és pályaszeletek mentése...", flush=True)
    N = len(ticks_df)
    mat_min = np.zeros((N, 16), dtype=np.float32)
    default_row = np.array([3780.0, 3785.0, 0.0, 0.0, 50.0, 0.0, 50.0, 0.0, 0.0, 0.0, 0.33, 0.33, 0.0, 0.0, 1.5, 4.0], dtype=np.float32)
    last_good = default_row
    for i in range(N):
        r = min_feats.get(int(tick_mins[i]))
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
    print(f"[4/4] ✅ Mentve: {OUT_PATH} ({N} valós 1s lépés, {time.time() - t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
