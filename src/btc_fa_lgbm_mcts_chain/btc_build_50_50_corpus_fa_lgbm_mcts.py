#!/usr/bin/env python3
"""
btc_build_50_50_corpus_fa_lgbm_mcts.py
======================================
100% SZIVÁRGÁSMENTES, AUDITÁLT 50% MÚLTBELI RAW CSV + 50% VALÓDI ÉLŐ MERKAVA CSV
BTCUSD KORPUSZ-ÉPÍTŐ ÉS KAUZÁLIS ENGINE VETÍTŐ.

Szerep a parancsnoki láncban:
  [Raw CSV + Merkava CSV] ──▶ [50/50 Kauzális Korpusz (SMC + GPU TRA-TCN + HMM + MTF + Zero-Lag)]
                                  └──▶ btc_train_exam_50_50_fa_lgbm_mcts.py

Szigorú szivárgásmentességi tűzfalak (automatikus assert-ekkel):
  1. HIST_TRAIN  (50%): RAW BTCUSD_training_tick (2026.04.01 .. 2026.09.30), 12 epizód (6 óra)
  2. LIVE_TRAIN  (50%): Valódi Merkava_BTCUSD (2026.10.09..10.30 és 2026.11.21..12.07), 12 epizód (6 óra)
     -> SOHA nem érinti a 2026.11.01..11.15 és a >=2026.12.08 időszakokat!
  3. EXAM_RAW   (VAK): RAW BTCUSD_exam_tick (2026.11.02 .. 2026.11.12), 6 epizód (3 óra)
  4. EXAM_LIVE  (VAK): Valódi Merkava_BTCUSD (2026.12.11 .. 2026.12.13), 6 epizód (3 óra)
  5. Jövő-Korrupciós Kauzalitás Bizonyítás: a félidő utáni tickek ±$5,000 összekuszálása
     ZERO (0.0) eltérést okozhat a félidő előtti engine + tick jellemzőkön!
"""
import glob
import json
import os
import sys
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HTF_DIR = os.path.join(SRC_DIR, "htf_advisor")
for p in (SRC_DIR, HTF_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from smc_engine import SMCEngine
from advisor.tra_tcn_mtf import MultiTimeframeTRATCN
from hmm_anomaly_detector import HMMAnomalyDetector
from mtf_drift_mcts import MTFDriftAnalyzer
from btc_fa_lgbm_mcts_chain.btc_l1_recon_intel_fa_lgbm_mcts import (
    BTC_MH_FEATURES,
    compute_btc_multi_horizon_intel,
)

RAW_TRAIN_TICK_CSV = "/data/dev/LGB_copilot_system/RAW_CSV/BTCUSD/BTCUSD_training_tick_20260105_20261030.csv"
RAW_EXAM_TICK_CSV = "/data/dev/LGB_copilot_system/RAW_CSV/BTCUSD/BTCUSD_exam_tick_20261102_20261113.csv"
RAW_TRAIN_M1_CSV = "/data/dev/LGB_copilot_system/RAW_CSV/BTCUSD/M1_BTCUSD_20220103_20261030.csv"
RAW_EXAM_M1_CSV = "/data/dev/LGB_copilot_system/RAW_CSV/BTCUSD/M1_BTCUSD_kulon_vizsga_20261102_20261113.csv"
MT5_FILES_DIR = "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files"

CORPUS_OUT_NPZ = "/data/LGBM_copilot/data/btc_50_50_corpus_fa_lgbm_mcts.npz"

# Szigorú időbeli tűzfalak (UTC / MT5 szerveridő UNIX másodpercben)
TS_HIST_MIN = int(pd.Timestamp("2026-04-01 00:00:00").timestamp())
TS_HIST_MAX = int(pd.Timestamp("2026-09-30 23:59:59").timestamp())

TS_EXAM_RAW_MIN = int(pd.Timestamp("2026-11-02 00:00:00").timestamp())
TS_EXAM_RAW_MAX = int(pd.Timestamp("2026-11-12 23:59:59").timestamp())

TS_NOV_FORBID_LO = int(pd.Timestamp("2026-11-01 00:00:00").timestamp())
TS_NOV_FORBID_HI = int(pd.Timestamp("2026-11-15 23:59:59").timestamp())
TS_LIVE_TRAIN_MAX = int(pd.Timestamp("2026-12-07 23:59:59").timestamp())
TS_EXAM_LIVE_MIN = int(pd.Timestamp("2026-12-11 00:00:00").timestamp())

ENGINE_COLS = (
    "box_lo", "box_hi", "smc_bias", "polars_dir", "polars_conf",
    "chart_dir", "chart_prob", "zone_imb", "sweep_dir", "mtf_signed",
    "tcn_p_long", "tcn_p_short", "tcn_p_noise", "atr_m1",
    "hmm_anom", "hmm_entropy", "hmm_kl", "hmm_surprise", "hmm_dq_speed", "hmm_ret1",
) + BTC_MH_FEATURES  # 20 + 18 = 38 oszlop


def _load_m1_csv_table(paths: List[str], max_ts: Optional[int] = None) -> pd.DataFrame:
    frames = []
    for p in paths:
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p)
        df.columns = [c.lower() for c in df.columns]
        ts = pd.to_datetime(df["timestamp"], format="%Y.%m.%d %H:%M:%S", errors="coerce")
        valid = ts.notna()
        df = df.loc[valid].copy()
        df["time"] = ((ts[valid] - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)).astype(np.int64)
        if max_ts is not None:
            df = df[df["time"] <= max_ts]
        frames.append(df[["time", "open", "high", "low", "close"]])
    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values("time").drop_duplicates(subset=["time"], keep="last").reset_index(drop=True)
    return out


def _ticks_to_closed_m1(t_sec: np.ndarray, bid: np.ndarray) -> pd.DataFrame:
    """1s tickekből lezárt M1 bárok építése (minden bar ideje a perc eleje)."""
    mins = (t_sec // 60).astype(np.int64) * 60
    df = pd.DataFrame({"time": mins, "bid": bid})
    g = df.groupby("time", as_index=False)["bid"]
    bars = pd.DataFrame({
        "time": g.first()["time"],
        "open": g.first()["bid"],
        "high": g.max()["bid"],
        "low": g.min()["bid"],
        "close": g.last()["bid"],
    })
    return bars.sort_values("time").reset_index(drop=True)


def _select_diverse_windows(
    candidates: List[Tuple[float, Dict[str, Any]]],
    n_target: int,
    min_gap_sec: float = 300.0,
) -> List[Tuple[str, Dict[str, Any]]]:
    """Volatilitás szerint 3 sávból (BUNKER / NORMAL / BLOODBATH) nem átfedő ablakokat választ."""
    candidates_sorted = sorted(candidates, key=lambda x: x[0])
    chosen: List[Tuple[str, float, Dict[str, Any]]] = []

    def _overlaps(item: Dict[str, Any]) -> bool:
        t0, t1 = float(item["t"][0]), float(item["t"][-1])
        for _, _, ex in chosen:
            if not (t1 + min_gap_sec <= float(ex["t"][0]) or t0 >= float(ex["t"][-1]) + min_gap_sec):
                return True
        return False

    n_each = max(1, n_target // 3)
    n_c = len(candidates_sorted)
    buckets = [
        ("BUNKER", candidates_sorted[: max(1, n_c // 3)]),
        ("NORMAL", candidates_sorted[max(1, n_c // 3) : max(2, (2 * n_c) // 3)]),
        ("BLOODBATH", candidates_sorted[max(2, (2 * n_c) // 3) :]),
    ]
    for reg_name, bkt in buckets:
        step = max(1, len(bkt) // (n_each + 1))
        picked = 0
        for idx in range(0, len(bkt), step):
            if picked >= n_each:
                break
            rng, item = bkt[idx]
            if not _overlaps(item):
                chosen.append((reg_name, rng, item))
                picked += 1
        if picked < n_each:
            for rng, item in bkt:
                if picked >= n_each:
                    break
                if not _overlaps(item):
                    chosen.append((reg_name, rng, item))
                    picked += 1

    # Ha még hiányzik, töltsük fel a maradékból
    for rng, item in candidates_sorted:
        if len(chosen) >= n_target:
            break
        if not _overlaps(item):
            chosen.append(("MIXED", rng, item))

    return [(reg, it) for reg, _, it in chosen[:n_target]]


def extract_raw_episodes(
    csv_path: str,
    ts_min: int,
    ts_max: int,
    n_episodes: int,
    ep_sec: float = 1800.0,
) -> List[Dict[str, Any]]:
    """Nyers CSV tickek szigorúan szűrt időablakokból 1s last-tick pályákká alakítása."""
    print(f"[RAW] Olvasás: {os.path.basename(csv_path)} [{pd.to_datetime(ts_min, unit='s')} .. {pd.to_datetime(ts_max, unit='s')}]", flush=True)
    candidates: List[Tuple[float, Dict[str, Any]]] = []
    carry_df = pd.DataFrame(columns=["sec", "Bid", "Ask"])

    for chunk in pd.read_csv(csv_path, usecols=["Timestamp", "Bid", "Ask"], chunksize=2_500_000):
        ts = pd.to_datetime(chunk["Timestamp"], format="%Y.%m.%d %H:%M:%S.%f", errors="coerce")
        valid = ts.notna()
        if not valid.any():
            continue
        secs = ((ts[valid] - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)).astype(np.int64).to_numpy()
        keep = (secs >= ts_min) & (secs <= ts_max)
        if not keep.any():
            continue
        sub = pd.DataFrame({
            "sec": secs[keep],
            "Bid": chunk.loc[valid, "Bid"].to_numpy(dtype=np.float64)[keep],
            "Ask": chunk.loc[valid, "Ask"].to_numpy(dtype=np.float64)[keep],
        })
        sub = sub.groupby("sec", as_index=False).last()
        if not carry_df.empty:
            sub = pd.concat([carry_df, sub], ignore_index=True).groupby("sec", as_index=False).last()
        sub = sub.sort_values("sec").reset_index(drop=True)

        t_arr = sub["sec"].to_numpy(dtype=np.float64)
        t_cur = float(t_arr[0])
        last_cut = 0
        while t_cur + ep_sec <= float(t_arr[-1]):
            i0 = int(np.searchsorted(t_arr, t_cur, side="left"))
            i1 = int(np.searchsorted(t_arr, t_cur + ep_sec, side="right"))
            if i1 - i0 >= 650:
                b_ep = sub["Bid"].to_numpy(dtype=np.float64)[i0:i1].copy()
                a_ep = sub["Ask"].to_numpy(dtype=np.float64)[i0:i1].copy()
                t_ep = t_arr[i0:i1].copy()
                rng = float(np.max(b_ep) - np.min(b_ep))
                if rng > 5.0:
                    # Kauzális 1s tick-származtatott indikátorok (mivel a raw CSV nem tartalmaz MT5 indikátor oszlopot)
                    diffs = np.diff(b_ep, prepend=b_ep[0])
                    up = pd.Series(np.maximum(diffs, 0.0)).rolling(15, min_periods=1).sum().to_numpy()
                    dn = pd.Series(np.maximum(-diffs, 0.0)).rolling(15, min_periods=1).sum().to_numpy()
                    mfi = np.where((up + dn) > 1e-6, 100.0 * up / np.maximum(1e-6, up + dn), 50.0).astype(np.float32)
                    r15 = (b_ep - np.roll(b_ep, 15))
                    r15[:15] = 0.0
                    s_b = pd.Series(b_ep)
                    macd = (s_b.ewm(span=8, adjust=False).mean() - s_b.ewm(span=24, adjust=False).mean()).to_numpy(dtype=np.float32)
                    delta = (50.0 + 45.0 * np.tanh(r15 / 35.0)).astype(np.float32)
                    pulse = (r15 * 0.40).astype(np.float32)

                    candidates.append((rng, {
                        "source": "RAW_HIST",
                        "t": t_ep,
                        "bid": b_ep,
                        "ask": a_ep,
                        "flow_delta": delta,
                        "flow_mfi": mfi,
                        "df_curve": pulse,
                        "macd_hist": macd,
                        "ping_ms": np.full(len(t_ep), 700.0, dtype=np.float32),
                        "pos_count": np.zeros(len(t_ep), dtype=np.int32),
                        "lot_dir": np.zeros(len(t_ep), dtype=np.int8),
                        "total_lots": np.zeros(len(t_ep), dtype=np.float32),
                        "floating_pl": np.zeros(len(t_ep), dtype=np.float32),
                        "range": rng,
                    }))
            t_cur += ep_sec
            last_cut = i1
        carry_df = sub.iloc[last_cut:].copy() if last_cut < len(sub) else pd.DataFrame(columns=["sec", "Bid", "Ask"])

    picked = _select_diverse_windows(candidates, n_target=n_episodes, min_gap_sec=1800.0)
    out = []
    for reg_name, item in picked:
        item["regime"] = reg_name
        out.append(item)
    print(f"   -> {len(out)} db RAW epizód kiválasztva (jelöltek={len(candidates)})", flush=True)
    return out


def extract_merkava_episodes(
    mode: str,
    n_episodes: int,
    ep_sec: float = 1800.0,
) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
    """
    Valódi Merkava_BTCUSD_v1.10_*.csv fájlok betöltése szigorú idő-szeparációval:
      - mode='LIVE_TRAIN': csak 2026.10.09..10.30 és 2026.11.21..12.07
      - mode='LIVE_EXAM':  csak 2026.12.11..12.13
    Visszaadja: (kiválasztott epizódok listája, lezárt M1 bárok táblája a saját splitből)
    """
    all_files = sorted(glob.glob(os.path.join(MT5_FILES_DIR, "Merkava_BTCUSD_v1.10_*.csv")))
    sel_files: List[str] = []
    for f in all_files:
        if os.path.getsize(f) < 10_000_000:
            continue
        bn = os.path.basename(f)
        # Merkava_BTCUSD_v1.10_YYYYMMDD_HHMMSS.csv
        parts = bn.split("_")
        ymd = parts[3] if len(parts) >= 5 else ""
        if not (len(ymd) == 8 and ymd.isdigit()):
            continue
        if mode == "LIVE_TRAIN":
            if ("20261009" <= ymd <= "20261030") or ("20261121" <= ymd <= "20261207"):
                sel_files.append(f)
        elif mode == "LIVE_EXAM":
            if "20261211" <= ymd <= "20261213":
                sel_files.append(f)

    use_cols = [
        "TickMSC", "Bid", "Ask", "Hybrid_MACD", "Hybrid_DFCurve", "Flow_MFI",
        "Flow_Delta", "Ping_MS", "PosCount", "LotDir", "TotalLots", "Floating_PL",
    ]
    candidates: List[Tuple[float, Dict[str, Any]]] = []
    m1_frames: List[pd.DataFrame] = []

    print(f"[MERKAVA {mode}] {len(sel_files)} fájl feldolgozása...", flush=True)
    for f in sel_files:
        try:
            df = pd.read_csv(f, usecols=use_cols, on_bad_lines="skip")
        except Exception:
            continue
        if df.empty:
            continue
        df["TickMSC"] = pd.to_numeric(df["TickMSC"], errors="coerce")
        df = df.dropna(subset=["TickMSC", "Bid", "Ask"])
        df["sec"] = (df["TickMSC"].astype(np.int64) // 1000).astype(np.int64)
        if mode == "LIVE_TRAIN":
            df = df[(df["sec"] <= TS_LIVE_TRAIN_MAX) & ((df["sec"] < TS_NOV_FORBID_LO) | (df["sec"] > TS_NOV_FORBID_HI))]
        else:
            df = df[df["sec"] >= TS_EXAM_LIVE_MIN]
        if df.empty:
            continue

        sec_df = df.sort_values("TickMSC").groupby("sec", as_index=False).last()
        sec_df = sec_df.sort_values("sec").reset_index(drop=True)
        t_arr = sec_df["sec"].to_numpy(dtype=np.float64)
        b_arr = sec_df["Bid"].to_numpy(dtype=np.float64)
        m1_frames.append(_ticks_to_closed_m1(t_arr.astype(np.int64), b_arr))

        ldir_map = {"BUY": 1, "LONG": 1, "SELL": -1, "SHORT": -1}
        ldir_arr = np.array([ldir_map.get(str(x).upper().strip(), 0) for x in sec_df["LotDir"]], dtype=np.int8)

        # Ablakok kivágása
        win_len = ep_sec if mode == "LIVE_TRAIN" else 1500.0
        t_cur = float(t_arr[0])
        while t_cur + win_len <= float(t_arr[-1]):
            i0 = int(np.searchsorted(t_arr, t_cur, side="left"))
            i1 = int(np.searchsorted(t_arr, t_cur + win_len, side="right"))
            if i1 - i0 >= 500:
                b_ep = b_arr[i0:i1].copy()
                rng = float(np.max(b_ep) - np.min(b_ep))
                if rng > 3.0:
                    candidates.append((rng, {
                        "source": "LIVE_MERKAVA",
                        "t": t_arr[i0:i1].copy(),
                        "bid": b_ep,
                        "ask": sec_df["Ask"].to_numpy(dtype=np.float64)[i0:i1].copy(),
                        "flow_delta": pd.to_numeric(sec_df["Flow_Delta"].iloc[i0:i1], errors="coerce").fillna(50.0).to_numpy(dtype=np.float32),
                        "flow_mfi": pd.to_numeric(sec_df["Flow_MFI"].iloc[i0:i1], errors="coerce").fillna(50.0).to_numpy(dtype=np.float32),
                        "df_curve": pd.to_numeric(sec_df["Hybrid_DFCurve"].iloc[i0:i1], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32),
                        "macd_hist": pd.to_numeric(sec_df["Hybrid_MACD"].iloc[i0:i1], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32),
                        "ping_ms": np.clip(pd.to_numeric(sec_df["Ping_MS"].iloc[i0:i1], errors="coerce").fillna(500.0).to_numpy(dtype=np.float32), 50.0, 2500.0),
                        "pos_count": pd.to_numeric(sec_df["PosCount"].iloc[i0:i1], errors="coerce").fillna(0).to_numpy(dtype=np.int32),
                        "lot_dir": ldir_arr[i0:i1].copy(),
                        "total_lots": pd.to_numeric(sec_df["TotalLots"].iloc[i0:i1], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32),
                        "floating_pl": pd.to_numeric(sec_df["Floating_PL"].iloc[i0:i1], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32),
                        "range": rng,
                    }))
            t_cur += max(900.0, win_len * 0.75)

    m1_all = pd.concat(m1_frames, ignore_index=True).sort_values("time").drop_duplicates(subset=["time"], keep="last").reset_index(drop=True) if m1_frames else pd.DataFrame(columns=["time", "open", "high", "low", "close"])
    picked = _select_diverse_windows(candidates, n_target=n_episodes, min_gap_sec=300.0)
    out = []
    for reg_name, item in picked:
        item["regime"] = reg_name
        out.append(item)
    print(f"   -> {len(out)} db MERKAVA {mode} epizód kiválasztva (jelöltek={len(candidates)}, M1 bárok={len(m1_all):,})", flush=True)
    return out, m1_all


def _extract_smc_summary(smc_res: dict, px: float, atr_val: float):
    lo = float(smc_res.get("local_low") or (px - 1.5 * atr_val))
    hi = float(smc_res.get("local_high") or (px + 1.5 * atr_val))
    if hi <= lo + 2.0:
        lo = px - max(15.0, atr_val)
        hi = px + max(15.0, atr_val)
    bias_s = str(smc_res.get("local_bias", "NEUTRAL")).upper()
    smc_b = 1.0 if bias_s == "BULLISH" else (-1.0 if bias_s == "BEARISH" else 0.0)

    pp = smc_res.get("polars_prediction", {}) or {}
    pp_sig = str(pp.get("signal", "")).upper()
    pp_conf = float(pp.get("confidence", 50.0) or 50.0)
    pp_dir = 1.0 if ("BUY" in pp_sig or "LONG" in pp_sig) else (-1.0 if ("SELL" in pp_sig or "SHORT" in pp_sig) else 0.0)

    sp = smc_res.get("state_prediction", {}) or {}
    sp_dir_s = str(sp.get("direction", "WAIT")).upper()
    sp_prob = float(sp.get("probability", 50.0) or 50.0)
    sp_dir = 1.0 if ("LONG" in sp_dir_s or "BUY" in sp_dir_s) else (-1.0 if ("SHORT" in sp_dir_s or "SELL" in sp_dir_s) else 0.0)

    nb, nbr = 0.0, 0.0
    thr = max(15.0, 1.25 * atr_val)
    for z_k in ("fair_value_gaps", "order_blocks", "swap_zones"):
        for z in (smc_res.get(z_k) or []):
            t_s = str(z.get("type", "")).upper()
            zt = float(z.get("top", 0.0) or 0.0)
            zb = float(z.get("bottom", 0.0) or 0.0)
            if zt > 0 and zb > 0:
                dz = 0.0 if zb <= px <= zt else min(abs(px - zt), abs(px - zb))
                if dz <= thr:
                    if "BULL" in t_s:
                        nb = max(nb, 1.0 - dz / thr)
                    elif "BEAR" in t_s:
                        nbr = max(nbr, 1.0 - dz / thr)

    sw_dir = 0.0
    sweeps = smc_res.get("sweeps") or []
    if sweeps:
        sw = sweeps[-1]
        swp = float(sw.get("swept_price", sw.get("level", 0.0)) or 0.0)
        if swp > 0 and abs(px - swp) <= max(20.0, 2.0 * atr_val):
            st_s = str(sw.get("type", "")).upper()
            sw_dir = 1.0 if "SSL" in st_s else (-1.0 if "BSL" in st_s else 0.0)

    return lo, hi, smc_b, pp_dir, pp_conf, sp_dir, sp_prob, nb - nbr, sw_dir


def compute_causal_engine_track(
    ep: Dict[str, Any],
    m1_history: pd.DataFrame,
    tcn_engine: MultiTimeframeTRATCN,
    hmm_det: HMMAnomalyDetector,
    eval_stride_sec: int = 180,
) -> np.ndarray:
    """
    100% kauzális (kizárólag bar_time <= current_min - 60 lezárt M1 bárok!)
    valódi SMCEngine + GPU TRA-TCN + HMMAnomalyDetector + MTFDriftAnalyzer vetítése az epizód tickjeire.
    """
    t_arr = ep["t"]
    b_arr = ep["bid"]
    n = len(t_arr)

    # Az epizód saját tickjeiből is építünk M1 bárokat, de szigorúan bar_time <= cur_min - 60 szűréssel használjuk
    ep_m1 = _ticks_to_closed_m1(t_arr.astype(np.int64), b_arr)
    combined_m1 = pd.concat([m1_history, ep_m1], ignore_index=True)
    combined_m1 = combined_m1.sort_values("time").drop_duplicates(subset=["time"], keep="last").reset_index(drop=True)
    m1_times = combined_m1["time"].to_numpy(dtype=np.int64)
    h_all = combined_m1["high"].to_numpy(dtype=np.float64)
    l_all = combined_m1["low"].to_numpy(dtype=np.float64)
    c_all = combined_m1["close"].to_numpy(dtype=np.float64)
    m1_records = combined_m1.to_dict("records")

    mat = np.zeros((n, len(ENGINE_COLS)), dtype=np.float32)
    mh_def = [0.5 if k == "vol_macro_weight" else 0.0 for k in BTC_MH_FEATURES]
    last_vec = np.array([
        b_arr[0] - 40.0, b_arr[0] + 40.0, 0.0, 0.0, 50.0, 0.0, 50.0, 0.0, 0.0, 0.0,
        0.33, 0.33, 0.34, 40.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ] + mh_def, dtype=np.float32)
    last_eval_t = -1e18

    for k in range(n):
        t_k = float(t_arr[k])
        if (t_k - last_eval_t) >= float(eval_stride_sec):
            last_eval_t = t_k
            cur_min = int(t_k // 60) * 60
            # SZIGORÚ KAUZALITÁS: kizárólag már lezárt múltbeli M1 bárok (open_time <= cur_min - 60)!
            cutoff_bar_ts = cur_min - 60
            end_pos = int(np.searchsorted(m1_times, cutoff_bar_ts, side="right"))
            start_pos = max(0, end_pos - 240)
            if end_pos - start_pos >= 30:
                sub = combined_m1.iloc[start_pos:end_pos].reset_index(drop=True)
                px_ref = float(sub["close"].iloc[-1])
                atr_m1 = max(15.0, float((sub["high"] - sub["low"]).tail(14).mean()))
                try:
                    smc_res = SMCEngine.analyze_micro(sub.tail(140), window_bars=140, swing_len=3, detail_level="normal")
                    lo, hi, smc_b, pp_d, pp_c, sp_d, sp_p, zimb, sw_d = _extract_smc_summary(smc_res, px_ref, atr_m1)
                except Exception:
                    lo, hi, smc_b, pp_d, pp_c, sp_d, sp_p, zimb, sw_d = px_ref - 40.0, px_ref + 40.0, 0.0, 0.0, 50.0, 0.0, 50.0, 0.0, 0.0

                try:
                    mtf_res = MTFDriftAnalyzer.analyze(m1_records[start_pos:end_pos], px_ref)
                    mtf_b = str(mtf_res.get("bias", "NEUTRAL")).upper()
                    mtf_s = float(mtf_res.get("strength", 0.0) or 0.0)
                    mtf_signed = mtf_s if mtf_b == "BULLISH" else (-mtf_s if mtf_b == "BEARISH" else 0.0)
                except Exception:
                    mtf_signed = 0.0

                try:
                    tcn_res = tcn_engine.evaluate_all(sub)
                    cf = tcn_res.get("confluence", {}) or {}
                    t_pl = float(cf.get("p_long_weighted", 0.33) or 0.33)
                    t_ps = float(cf.get("p_short_weighted", 0.33) or 0.33)
                    t_pn = max(0.0, 1.0 - t_pl - t_ps)
                except Exception:
                    t_pl, t_ps, t_pn = 0.33, 0.33, 0.34

                try:
                    hr = hmm_det.detect(sub.tail(120))
                    if hr and hr.get("anomaly_level") != "insufficient_data":
                        h_anom = float(hr.get("anomaly_score", 0.0) or 0.0)
                        h_ent = float(hr.get("entropy_norm", 0.0) or 0.0)
                        h_kl = float(hr.get("kl_stationary", 0.0) or 0.0)
                        h_surp = float(hr.get("bayesian_surprise", 0.0) or 0.0)
                        h_dqs = float(hr.get("dq_speed", 0.0) or 0.0)
                        h_ret1 = float(hr.get("expected_return_1", 0.0) or 0.0)
                    else:
                        h_anom = h_ent = h_kl = h_surp = h_dqs = h_ret1 = 0.0
                except Exception:
                    h_anom = h_ent = h_kl = h_surp = h_dqs = h_ret1 = 0.0

                mh_start = max(0, end_pos - 10080)
                mh_dict = compute_btc_multi_horizon_intel(
                    (h_all[mh_start:end_pos], l_all[mh_start:end_pos], c_all[mh_start:end_pos]),
                    px_ref,
                    atr_m1,
                )
                mh_vals = [float(mh_dict.get(k, 0.0)) for k in BTC_MH_FEATURES]

                last_vec = np.array([
                    lo, hi, smc_b, pp_d, pp_c, sp_d, sp_p, zimb, sw_d, mtf_signed,
                    t_pl, t_ps, t_pn, atr_m1, h_anom, h_ent, h_kl, h_surp, h_dqs, h_ret1,
                ] + mh_vals, dtype=np.float32)
        mat[k] = last_vec

    return mat


def run_leakage_audit(
    hist_train: List[Dict[str, Any]],
    live_train: List[Dict[str, Any]],
    exam_raw: List[Dict[str, Any]],
    exam_live: List[Dict[str, Any]],
    m1_raw_train: pd.DataFrame,
    tcn_engine: MultiTimeframeTRATCN,
    hmm_det: HMMAnomalyDetector,
) -> Dict[str, Any]:
    """Automatizált időbeli tűzfal + >=48h embargó + Jövő-Korrupciós Kauzalitás Bizonyítás."""
    ht_min, ht_max = min(float(e["t"][0]) for e in hist_train), max(float(e["t"][-1]) for e in hist_train)
    lt_times = [(float(e["t"][0]), float(e["t"][-1])) for e in live_train]
    er_min, er_max = min(float(e["t"][0]) for e in exam_raw), max(float(e["t"][-1]) for e in exam_raw)
    el_min, el_max = min(float(e["t"][0]) for e in exam_live), max(float(e["t"][-1]) for e in exam_live)

    # 1. Határértékek & Átfedés-mentesség
    assert ht_max <= TS_HIST_MAX, f"HIST_TRAIN túlnyúlás: {ht_max}"
    assert er_min >= TS_EXAM_RAW_MIN and er_max <= TS_EXAM_RAW_MAX, "EXAM_RAW határsértés"
    assert el_min >= TS_EXAM_LIVE_MIN, "EXAM_LIVE határsértés"

    for t0, t1 in lt_times:
        assert not (t0 <= TS_NOV_FORBID_HI and t1 >= TS_NOV_FORBID_LO), "LIVE_TRAIN érinti a Nov 1-15 vizsgaablakot!"
        assert t1 <= TS_LIVE_TRAIN_MAX, "LIVE_TRAIN érinti a Dec 8+ embargót!"

    # 2. Embargó számítása
    embargo_hist_to_exam_raw_h = (er_min - ht_max) / 3600.0
    lt_before_er = [t1 for _, t1 in lt_times if t1 < er_min]
    lt_after_er = [t0 for t0, _ in lt_times if t0 > er_max]
    embargo_live_to_exam_raw_h = min(
        ((er_min - max(lt_before_er)) / 3600.0) if lt_before_er else 999.0,
        ((min(lt_after_er) - er_max) / 3600.0) if lt_after_er else 999.0,
    )
    embargo_train_to_exam_live_h = (el_min - max(t1 for _, t1 in lt_times)) / 3600.0

    assert embargo_hist_to_exam_raw_h >= 48.0, f"HIST->EXAM_RAW embargó < 48h: {embargo_hist_to_exam_raw_h}"
    assert embargo_live_to_exam_raw_h >= 48.0, f"LIVE->EXAM_RAW embargó < 48h: {embargo_live_to_exam_raw_h}"
    assert embargo_train_to_exam_live_h >= 48.0, f"TRAIN->EXAM_LIVE embargó < 48h: {embargo_train_to_exam_live_h}"

    # 3. Jövő-Korrupciós Kauzalitás Bizonyítás
    ep_test = hist_train[0]
    k_cut = len(ep_test["t"]) // 2
    # Egy olyan pontig nézzük, ami szigorúan < az utolsó lezárt M1 perc előtt van, hogy a vágás utáni
    # azonos percben lévő tickek se érintsék a múltat: vágjunk az egész perc-határon!
    t_cut_min = (int(ep_test["t"][k_cut]) // 60) * 60
    safe_idx = np.where(ep_test["t"] < float(t_cut_min))[0]
    last_safe = int(safe_idx[-1]) if len(safe_idx) > 0 else k_cut

    eng_orig = ep_test["engine_mat"]
    ep_corrupt = dict(ep_test)
    rng = np.random.default_rng(123)
    b_c = ep_test["bid"].copy()
    a_c = ep_test["ask"].copy()
    mask_fut = ep_test["t"] >= float(t_cut_min)
    noise = rng.uniform(-5000.0, 5000.0, size=int(mask_fut.sum()))
    b_c[mask_fut] += noise
    a_c[mask_fut] += noise
    ep_corrupt["bid"] = b_c
    ep_corrupt["ask"] = a_c

    m1_safe = m1_raw_train[m1_raw_train["time"] < int(ep_test["t"][0] // 60) * 60]
    eng_corrupt = compute_causal_engine_track(ep_corrupt, m1_safe, tcn_engine, hmm_det, eval_stride_sec=180)
    max_diff = float(np.max(np.abs(eng_orig[: last_safe + 1] - eng_corrupt[: last_safe + 1])))
    assert max_diff <= 1e-6, f"KAUZALITÁS SÉRÜLÉS! Jövőbeli korrupció elszivárgott a múltba: diff={max_diff}"

    return {
        "passed": True,
        "embargo_hist_to_exam_raw_hours": round(embargo_hist_to_exam_raw_h, 1),
        "embargo_live_to_exam_raw_hours": round(embargo_live_to_exam_raw_h, 1),
        "embargo_train_to_exam_live_hours": round(embargo_train_to_exam_live_h, 1),
        "future_corruption_max_abs_diff": max_diff,
        "splits": {
            "hist_train_eps": len(hist_train),
            "live_train_eps": len(live_train),
            "exam_raw_eps": len(exam_raw),
            "exam_live_eps": len(exam_live),
        },
    }


def _pack_episodes(prefix: str, eps: List[Dict[str, Any]], store: Dict[str, Any]):
    store[f"{prefix}_n"] = np.array(len(eps), dtype=np.int64)
    for i, ep in enumerate(eps):
        for key in (
            "t", "bid", "ask", "flow_delta", "flow_mfi", "df_curve", "macd_hist",
            "ping_ms", "pos_count", "lot_dir", "total_lots", "floating_pl", "engine_mat",
        ):
            store[f"{prefix}_{i}_{key}"] = ep[key]
        store[f"{prefix}_{i}_meta"] = np.array([
            json.dumps({"regime": ep["regime"], "source": ep["source"], "range": float(ep["range"])})
        ])


def main():
    t0 = time.time()
    print("=== BTCUSD 50/50 Szivárgásmentes Korpusz Építése (SMC + GPU TRA-TCN + HMM + MTF) ===", flush=True)

    tcn_engine = MultiTimeframeTRATCN(symbol="BTCUSD")
    hmm_det = HMMAnomalyDetector(instrument="BTCUSD")

    m1_raw_train = _load_m1_csv_table([RAW_TRAIN_M1_CSV], max_ts=TS_HIST_MAX)
    m1_raw_exam = _load_m1_csv_table([RAW_TRAIN_M1_CSV, RAW_EXAM_M1_CSV], max_ts=TS_EXAM_RAW_MAX)

    hist_train = extract_raw_episodes(RAW_TRAIN_TICK_CSV, TS_HIST_MIN, TS_HIST_MAX, n_episodes=12)
    exam_raw = extract_raw_episodes(RAW_EXAM_TICK_CSV, TS_EXAM_RAW_MIN, TS_EXAM_RAW_MAX, n_episodes=6)
    live_train, m1_live_train = extract_merkava_episodes("LIVE_TRAIN", n_episodes=12)
    exam_live, m1_live_exam = extract_merkava_episodes("LIVE_EXAM", n_episodes=6)

    # M1 história egyesítése szigorúan saját tűzfalon belül
    m1_live_train_full = pd.concat([m1_raw_train, m1_live_train], ignore_index=True).sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True)
    m1_live_exam_full = pd.concat([m1_live_train, m1_live_exam], ignore_index=True).sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True)

    all_groups = [
        ("HIST_TRAIN", hist_train, m1_raw_train),
        ("LIVE_TRAIN", live_train, m1_live_train_full),
        ("EXAM_RAW", exam_raw, m1_raw_exam),
        ("EXAM_LIVE", exam_live, m1_live_exam_full),
    ]

    for g_name, eps, m1_tbl in all_groups:
        print(f"[ENGINE] {g_name} ({len(eps)} epizód) kauzális SMC + GPU TRA-TCN + HMM vetítése...", flush=True)
        for idx, ep in enumerate(eps):
            ep_start_min = (int(ep["t"][0]) // 60) * 60
            # Szigorúan az epizód előtti lezárt M1 bemelegítés + az epizód saját kauzális M1 bárjai
            m1_prior = m1_tbl[m1_tbl["time"] < ep_start_min]
            ep["engine_mat"] = compute_causal_engine_track(ep, m1_prior, tcn_engine, hmm_det, eval_stride_sec=180)
        print(f"   -> {g_name} kész ({time.time()-t0:.1f}s)", flush=True)

    audit = run_leakage_audit(hist_train, live_train, exam_raw, exam_live, m1_raw_train, tcn_engine, hmm_det)
    print(f"🔒 [SZIVÁRGÁS-AUDIT SIKERES] {audit}", flush=True)

    store: Dict[str, Any] = {
        "engine_cols": np.array(list(ENGINE_COLS)),
        "audit_json": np.array([json.dumps(audit)]),
    }
    _pack_episodes("hist_train", hist_train, store)
    _pack_episodes("live_train", live_train, store)
    _pack_episodes("exam_raw", exam_raw, store)
    _pack_episodes("exam_live", exam_live, store)

    os.makedirs(os.path.dirname(CORPUS_OUT_NPZ), exist_ok=True)
    np.savez_compressed(CORPUS_OUT_NPZ, **store)
    print(f"✅ Korpusz mentve: {CORPUS_OUT_NPZ} ({os.path.getsize(CORPUS_OUT_NPZ)/1e6:.2f} MB, {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
