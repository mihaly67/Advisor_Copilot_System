#!/usr/bin/env python3
"""
verify_blind_walkforward_dec07_08.py — Teljesen Érintetlen (Blind Walk-Forward) OOS Vizsga

Szigorúan érintetlen, sem tanításra, sem checkpoint-választásra, sem váltó-hangolásra
SOHA nem használt IC Markets felvételeken vizsgáztatja a mentett V2 modelleket:
  - Dec 07 (18:46 -> 22:32 MT5): 13,143 db 1s tick
  - Dec 08 (01:02 -> 06:24 MT5): 17,862 db 1s tick
Összesen 31,005 érintetlen valós másodperc (~8.6 óra), mind clean, mind +$0.16 harsh spread terheléssel!
"""
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")

sys.path.insert(0, "/data/LGBM_copilot/src")
sys.path.insert(0, "/data/LGBM_copilot/src/htf_advisor")

from build_real_market_tracks import _extract_smc_features
from smc_engine import SMCEngine
from advisor.tra_tcn_mtf import MultiTimeframeTRATCN
from mtf_drift_mcts import MTFDriftAnalyzer
from duelist_real_gym import (
    InformedDuelistNet,
    build_track_features,
    compute_regime_schedule_nb,
    extract_np_weights_v2,
    run_real_episode_nb,
)

HIST_PATH = "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/history_init.csv"
FILES = [
    ("DEC07_EVENING", "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/Merkava_XAUUSD_v1.10_20261207_184641.csv"),
    ("DEC08_NIGHT", "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/Merkava_XAUUSD_v1.10_20261208_004020.csv"),
]
NPZ_OUT = "/data/LGBM_copilot/data/real_xauusd_blind_dec07_08.npz"


def extract_or_load():
    if os.path.exists(NPZ_OUT):
        print(f"♻️ Meglévő érintetlen pálya betöltve: {NPZ_OUT}", flush=True)
        return dict(np.load(NPZ_OUT))

    cols = ["TickMSC", "Bid", "Ask", "Hybrid_MACD", "Hybrid_DFCurve", "Flow_MFI", "Flow_Delta"]
    frames = []
    bounds = {}
    offset = 0
    for name, path in FILES:
        df = pd.read_csv(path, usecols=cols)
        df["sec"] = (df["TickMSC"] // 1000).astype("int64")
        sec_df = df.groupby("sec", as_index=False).last().sort_values("sec").reset_index(drop=True)
        bounds[name] = (offset, offset + len(sec_df))
        offset += len(sec_df)
        frames.append(sec_df)
    ticks_df = pd.concat(frames, ignore_index=True)

    bars_df = pd.read_csv(HIST_PATH).sort_values("time").drop_duplicates(subset=["time"]).reset_index(drop=True)
    bar_times = bars_df["time"].values.astype(np.int64)
    bar_records = bars_df.to_dict("records")

    tick_secs = ticks_df["sec"].values.astype(np.int64)
    tick_mins = (tick_secs // 60) * 60
    unique_mins = np.unique(tick_mins)
    print(f"[BLIND DEC07-08] 1s ticks={len(ticks_df)}, egyedi percek={len(unique_mins)}", flush=True)

    tcn_engine = MultiTimeframeTRATCN(symbol="XAUUSD")
    min_feats = {}
    t0 = time.time()
    for idx_m, m_ep in enumerate(unique_mins):
        end_pos = int(np.searchsorted(bar_times, m_ep, side="left"))
        start_pos = max(0, end_pos - 360)
        sub = bars_df.iloc[start_pos:end_pos].copy()
        if len(sub) < 60:
            continue
        px_ref = float(sub["close"].iloc[-1])
        atr_m1 = max(0.05, float((sub["high"] - sub["low"]).tail(14).mean()))
        try:
            smc_res = SMCEngine.analyze_micro(sub.tail(140).copy(), window_bars=140, swing_len=3, detail_level="normal")
            lo, hi, smc_b, pp_d, pp_c, sp_d, sp_p, n_bull, n_bear, sw_d = _extract_smc_features(smc_res, px_ref, atr_m1)
        except Exception:
            lo, hi, smc_b, pp_d, pp_c, sp_d, sp_p, n_bull, n_bear, sw_d = px_ref-2.0, px_ref+2.0, 0.0, 0.0, 50.0, 0.0, 50.0, 0.0, 0.0, 0.0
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
            t_pl = float(cf.get("p_long_weighted", 0.33)); t_ps = float(cf.get("p_short_weighted", 0.33))
            t_bv = float(cf.get("bull_votes", 0)); t_bvs = float(cf.get("bear_votes", 0))
            tfs = tcn_res.get("timeframes", {}) or {}
            s1 = str(tfs.get("1m", {}).get("signal", "HOLD")).upper()
            s2 = str(tfs.get("2m", {}).get("signal", "HOLD")).upper()
            fast_d = (1.0 if s1=="LONG" else (-1.0 if s1=="SHORT" else 0.0))*0.5 + (1.0 if s2=="LONG" else (-1.0 if s2=="SHORT" else 0.0))*0.5
        except Exception:
            t_pl, t_ps, t_bv, t_bvs, fast_d = 0.33, 0.33, 0.0, 0.0, 0.0
        w15 = sub.tail(15)
        range_15m = float(w15["high"].max() - w15["low"].min()) if len(w15) > 0 else atr_m1
        min_feats[int(m_ep)] = np.array([
            lo, hi, smc_b, pp_d, pp_c, sp_d, sp_p, n_bull - n_bear, sw_d,
            mtf_signed, t_pl, t_ps, (t_bv - t_bvs) / 5.0, fast_d, atr_m1, range_15m
        ], dtype=np.float32)
        if (idx_m + 1) % 100 == 0 or idx_m == len(unique_mins) - 1:
            print(f"  Perc {idx_m+1}/{len(unique_mins)} ({time.time()-t0:.1f}s)", flush=True)

    N = len(ticks_df)
    mat_min = np.zeros((N, 16), dtype=np.float32)
    last_good = np.array([3760.0, 3765.0, 0.0, 0.0, 50.0, 0.0, 50.0, 0.0, 0.0, 0.0, 0.33, 0.33, 0.0, 0.0, 1.5, 4.0], dtype=np.float32)
    for i in range(N):
        r = min_feats.get(int(tick_mins[i]))
        if r is not None:
            last_good = r
        mat_min[i] = last_good

    payload = {
        "ts": tick_secs,
        "bid": ticks_df["Bid"].values.astype(np.float64),
        "ask": ticks_df["Ask"].values.astype(np.float64),
        "flow_delta": ticks_df["Flow_Delta"].values.astype(np.float32),
        "flow_mfi": ticks_df["Flow_MFI"].values.astype(np.float32),
        "df_curve": ticks_df["Hybrid_DFCurve"].values.astype(np.float32),
        "macd_hist": ticks_df["Hybrid_MACD"].values.astype(np.float32),
        "box_lo": mat_min[:, 0], "box_hi": mat_min[:, 1], "smc_bias": mat_min[:, 2],
        "polars_dir": mat_min[:, 3], "polars_conf": mat_min[:, 4],
        "chart_dir": mat_min[:, 5], "chart_prob": mat_min[:, 6],
        "zone_imb": mat_min[:, 7], "sweep_dir": mat_min[:, 8],
        "mtf_signed": mat_min[:, 9], "tcn_p_long": mat_min[:, 10],
        "tcn_p_short": mat_min[:, 11], "tcn_vote_norm": mat_min[:, 12],
        "tcn_fast_dir": mat_min[:, 13], "atr_m1": mat_min[:, 14], "range_15m": mat_min[:, 15],
        "b0": np.array([bounds["DEC07_EVENING"][0], bounds["DEC07_EVENING"][1]], dtype=np.int64),
        "b1": np.array([bounds["DEC08_NIGHT"][0], bounds["DEC08_NIGHT"][1]], dtype=np.int64),
    }
    np.savez_compressed(NPZ_OUT, **payload)
    print(f"✅ Mentve: {NPZ_OUT}", flush=True)
    return payload


def main():
    raw = extract_or_load()
    tr = build_track_features(raw)
    b0 = (int(raw["b0"][0]), int(raw["b0"][1]))
    b1 = (int(raw["b1"][0]), int(raw["b1"][1]))

    ck0 = torch.load("/data/LGBM_copilot/models/duelist_box_scalp_v2.pt", map_location="cpu", weights_only=False)
    ck1 = torch.load("/data/LGBM_copilot/models/duelist_rally_surf_v2.pt", map_location="cpu", weights_only=False)
    n0, n1 = InformedDuelistNet(), InformedDuelistNet()
    n0.load_state_dict(ck0["model_state"]); n1.load_state_dict(ck1["model_state"])
    wt0, wt1 = extract_np_weights_v2(n0), extract_np_weights_v2(n1)

    sched = compute_regime_schedule_nb(tr["rally_score"], 0.34, 0.20, 180)
    dummy = np.zeros(len(tr["ts"]), dtype=np.int64)

    tr_harsh = dict(tr)
    tr_harsh["bid"] = tr["bid"] - 0.08
    tr_harsh["ask"] = tr["ask"] + 0.08

    print("\n=== VAK WALK-FORWARD VIZSGA (SOHA NEM LÁTOTT DEC 07 + DEC 08 ADATOK!) ===")
    for name, s_i, e_i in [("DEC07_EVENING (3.8h)", b0[0], b0[1]), ("DEC08_NIGHT (5.4h)", b1[0], b1[1])]:
        print(f"\n📌 {name} | Rali-rezsim={100*np.mean(sched[s_i:e_i]):.1f}%")
        for strat, mode, reg, src in [
            ("BOX_ONLY (clean)", 1, 0, tr),
            ("RALLY_ONLY (clean)", 1, 1, tr),
            ("DUAL_SWITCHED (clean)", 2, 0, tr),
            ("DUAL_SWITCHED (+0.16$ spr)", 2, 0, tr_harsh),
        ]:
            _, _, _, _, _, _, m = run_real_episode_nb(
                mode, reg, s_i, e_i, 3, src["ts"], src["bid"], src["ask"], src["spr"],
                src["r15"], src["r60"], src["atr_m1"], src["mkt"], sched, wt0, wt1, 777
            )
            print(f"  {strat:26s}: PnL={m[0]:+7.2f}$ | DD={m[1]:5.2f}$ | Tr={int(m[2]):3d} | WR={m[3]:4.1f}% | PF={m[4]:5.2f} | Cut={int(m[5])} | SL={int(m[6])}")


if __name__ == "__main__":
    main()
