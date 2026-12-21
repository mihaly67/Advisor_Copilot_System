#!/usr/bin/env python3
"""
IC Markets BTCUSD Teljes Képzési & Vizsga Pipeline (XAUUSD mintájára + Gymnasium PPO):
  Stage 1 (--stage meta): BTCUSD Meta-NN+HMM (models/meta_nn_btcusd_hmm.pt)
  Stage 2 (--stage gym) : Gymnasium Bloodbath-Killzone Env + PPO (models/btc_gym_ppo.zip)
  Stage 3 (--stage eval): Tiszta OOS Tick-szintű Vérfürdő Vizsga (2026-11-02..11-13)

Teljesen elszigetelt az élő XAUUSD rendszertől.
"""
import argparse
import os
import sys
import time
from typing import Dict, List, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hmm_anomaly_detector import HMMAnomalyDetector
from htf_advisor.smc_engine import SMCEngine
from meta_nn_controller import HierarchicalMetaNN, MetaNNController, state_json_to_tensors
from qwen_meta_controller import SMCFeatureExtractor

BTC_M1_TRAIN = "/data/dev/LGB_copilot_system/RAW_CSV/BTCUSD/M1_BTCUSD_20220103_20261030.csv"
BTC_TICK_TRAIN = "/data/dev/LGB_copilot_system/RAW_CSV/BTCUSD/BTCUSD_training_tick_20260105_20261030.csv"
BTC_TICK_EXAM = "/data/dev/LGB_copilot_system/RAW_CSV/BTCUSD/BTCUSD_exam_tick_20261102_20261113.csv"

BTC_M1_CACHE = "/data/LGBM_copilot/data/btc_m1_halfyear_cache.parquet"
BTC_META_NPZ = "/data/LGBM_copilot/data/meta_nn_btc_hmm_ds.npz"
BTC_META_MODEL = "/data/LGBM_copilot/models/meta_nn_btcusd_hmm.pt"
BTC_KILLER_CACHE = "/data/LGBM_copilot/data/btc_full_spectrum_train.npz"
BTC_EVAL_CACHE = "/data/LGBM_copilot/data/btc_full_spectrum_eval.npz"
BTC_GYM_MODEL = "/data/LGBM_copilot/models/btc_gym_ppo.zip"

# IC Markets BTCUSD specifikáció (BrokerInfo_BTCUSD.txt):
# Contract Size = 1.00 -> 0.01 lot = $0.01 / $1.00 árfolyammozgás
LOT_SIZE = 0.03
USD_PER_PT = LOT_SIZE * 1.0  # $0.03 / $1.00 elmozdulás
LATENCY_SEC = 0.70


def build_btc_m1_cache() -> pd.DataFrame:
    if os.path.exists(BTC_M1_CACHE):
        return pd.read_parquet(BTC_M1_CACHE)
    t0 = time.time()
    print(f"[BTC Cache] M1 betöltése: {BTC_M1_TRAIN}", flush=True)
    df = pd.read_csv(BTC_M1_TRAIN)
    df.columns = [c.lower() for c in df.columns]
    ts = pd.to_datetime(df["timestamp"], format="%Y.%m.%d %H:%M:%S", errors="coerce")
    df["time"] = ((ts - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)).astype(np.int64)
    # 2026-04-01-től 2026-10-30-ig (szinkronban a tick CSV-vel, plusz 20 nap warmup előttük)
    t_start = int(pd.Timestamp("2026-03-10 00:00:00").timestamp())
    df = df[df["time"] >= t_start][["time", "open", "high", "low", "close", "tickvolume"]].copy()
    df["spr_mean"] = 6.00  # IC Markets alap BTCUSD spread ($6.00)
    df = df.reset_index(drop=True)
    df.to_parquet(BTC_M1_CACHE, index=False)
    print(f"[BTC Cache] Mentve: {BTC_M1_CACHE} ({len(df):,} M1 bar, {time.time()-t0:.1f}s)", flush=True)
    return df


def build_btc_meta_dataset(step_bars: int = 60):
    if os.path.exists(BTC_META_NPZ):
        print(f"[BTC Meta DS] Cache betöltése: {BTC_META_NPZ}", flush=True)
        d = np.load(BTC_META_NPZ)
        return d["X_tf"], d["X_glob"], d["y_dir"], d["y_hold"], d["y_tp"], d["y_risk"], d["weights"]

    df = build_btc_m1_cache()
    n = len(df)
    t0 = time.time()
    print(f"[BTC Meta DS] {n:,} M1 bar feldolgozása (XAUUSD minta + BTCUSD HMM)...", flush=True)

    times = df["time"].to_numpy(dtype=np.int64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    sprs = df["spr_mean"].to_numpy(dtype=np.float64)

    ext = SMCFeatureExtractor(cache_ttl_m5=300.0, cache_ttl_htf=3600.0)
    detector = HMMAnomalyDetector(instrument="BTCUSD")
    tf_lb = {"1min": 60, "2min": 120, "3min": 180, "5min": 360, "15min": 720, "1h": 2880}

    X_tf_list, X_g_list = [], []
    y_dir_list, y_hold_list, y_tp_list, y_risk_list, w_list = [], [], [], [], []

    for idx in range(3000, n - 45, step_bars):
        now_ts = float(times[idx])
        c_win = closes[idx - 15 : idx + 1]
        cur_v = (c_win[-1] - c_win[0]) / max(1.0, len(c_win) - 1)
        cur_sigma = max(1.0, float(np.std(np.diff(c_win)))) if len(c_win) >= 3 else 12.0
        tr14 = np.maximum(
            highs[idx - 14 : idx] - lows[idx - 14 : idx],
            np.maximum(
                np.abs(highs[idx - 14 : idx] - closes[idx - 15 : idx - 1]),
                np.abs(lows[idx - 14 : idx] - closes[idx - 15 : idx - 1]),
            ),
        )
        atr_m15 = max(float(np.mean(tr14)) * 3.5, 25.0)
        df_sub = df.iloc[idx - 2880 : idx + 1][["time", "open", "high", "low", "close"]]
        mid = float(closes[idx])
        spr = float(sprs[idx])

        mtf_block = {}
        for label, tf in (("M1", "1min"), ("M2", "2min"), ("M3", "3min"), ("M5", "5min"), ("M15", "15min"), ("H1", "1h")):
            mtf_block[label] = ext._extract_tf_summary(
                SMCEngine, df_sub, tf, mid, atr_m15, now_ts,
                lookback_override=tf_lb[tf], cache_prefix="btc",
            )

        hmm_dict = {"anom": 0.0, "uncert": 0.0, "trans_p": 0.0, "ll": 0.0}
        h_res = detector.detect(df_sub.iloc[-121:])
        if h_res and h_res.get("anomaly_level") != "insufficient_data":
            hmm_dict = {
                "anom": float(np.clip(float(h_res.get("anomaly_score", 0.0)), 0.0, 1.0)),
                "uncert": float(np.clip(1.0 - float(h_res.get("state_confidence", 1.0)), 0.0, 1.0)),
                "trans_p": float(np.clip(float(h_res.get("transition_prob", 0.0)), 0.0, 1.0)),
                "ll": float(np.clip(float(h_res.get("log_likelihood", 0.0)), -150.0, 150.0)) / 50.0,
            }

        state_json = {
            "sym": "BTCUSD",
            "atr": atr_m15,
            "spread_atr": spr / atr_m15,
            "vel_z": cur_v / max(cur_sigma, 1e-4),
            "mtf_str": 0.0,
            "mtf": mtf_block,
            "pos": {"n": 0, "net": 0, "pnl_atr": 0.0},
            "hmm": hmm_dict,
        }
        xtf, xg = state_json_to_tensors(state_json)

        # Jövőbeli 15p / 45p strukturális hozam + kockázat címkék (XAUUSD mintájára)
        f15 = closes[idx + 1 : idx + 16]
        f45 = closes[idx + 1 : idx + 46]
        ret15 = (float(f15[-1]) - mid - spr) / atr_m15
        ret45 = (float(f45[-1]) - mid - spr) / atr_m15
        ret15_s = (mid - float(f15[-1]) - spr) / atr_m15
        ret45_s = (mid - float(f45[-1]) - spr) / atr_m15

        mae15_b = max(0.0, mid - float(np.min(highs[idx + 1 : idx + 16] * 0 + lows[idx + 1 : idx + 16]))) / atr_m15
        mae15_s = max(0.0, float(np.max(highs[idx + 1 : idx + 16])) - mid) / atr_m15
        mfe45_b = max(0.0, float(np.max(highs[idx + 1 : idx + 46])) - mid) / atr_m15
        mfe45_s = max(0.0, mid - float(np.min(lows[idx + 1 : idx + 46]))) / atr_m15

        sc_b = ret15 + 0.5 * ret45 - 0.75 * mae15_b
        sc_s = ret15_s + 0.5 * ret45_s - 0.75 * mae15_s

        if sc_b > 0.12 and sc_s > 0.12:
            y_d, best_sc, best_mfe, best_mae = 3, max(sc_b, sc_s), max(mfe45_b, mfe45_s), min(mae15_b, mae15_s)
        elif sc_b > sc_s + 0.06 and sc_b > 0.10:
            y_d, best_sc, best_mfe, best_mae = 1, sc_b, mfe45_b, mae15_b
        elif sc_s > sc_b + 0.06 and sc_s > 0.10:
            y_d, best_sc, best_mfe, best_mae = 2, sc_s, mfe45_s, mae15_s
        else:
            y_d, best_sc, best_mfe, best_mae = 0, 0.0, 0.0, max(mae15_b, mae15_s)

        y_h = 1.0 if ((y_d == 1 and ret45 > ret15 and mae15_b < 0.4) or (y_d == 2 and ret45_s > ret15_s and mae15_s < 0.4)) else 0.0
        y_tp = float(np.clip(1.0 + best_mfe * 1.4, 0.8, 3.5))
        y_r = float(np.clip(1.25 - 0.8 * best_mae, 0.35, 1.50))
        w = float(np.clip(1.0 + abs(best_sc), 0.6, 3.0))

        X_tf_list.append(xtf)
        X_g_list.append(xg)
        y_dir_list.append(y_d)
        y_hold_list.append(y_h)
        y_tp_list.append(y_tp)
        y_risk_list.append(y_r)
        w_list.append(w)

    X_tf = np.asarray(X_tf_list, dtype=np.float32)
    X_glob = np.asarray(X_g_list, dtype=np.float32)
    y_dir = np.asarray(y_dir_list, dtype=np.int64)
    y_hold = np.asarray(y_hold_list, dtype=np.float32)
    y_tp = np.asarray(y_tp_list, dtype=np.float32)
    y_risk = np.asarray(y_risk_list, dtype=np.float32)
    weights = np.asarray(w_list, dtype=np.float32)

    np.savez_compressed(
        BTC_META_NPZ, X_tf=X_tf, X_glob=X_glob, y_dir=y_dir, y_hold=y_hold, y_tp=y_tp, y_risk=y_risk, weights=weights
    )
    print(f"[BTC Meta DS] Mentve: {BTC_META_NPZ} ({len(X_tf):,} minta, {time.time()-t0:.1f}s)", flush=True)
    return X_tf, X_glob, y_dir, y_hold, y_tp, y_risk, weights


def train_btc_meta_nn():
    X_tf, X_glob, y_dir, y_hold, y_tp, y_risk, weights = build_btc_meta_dataset()
    n = len(X_tf)
    split = int(n * 0.85)
    uniq, cnts = np.unique(y_dir, return_counts=True)
    print(f"[BTC Meta-NN] Minták: {n:,} | Osztályok: {dict(zip(uniq.tolist(), cnts.tolist()))}", flush=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = HierarchicalMetaNN(glob_dim=10).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35)

    cls_w = torch.ones(4, dtype=torch.float32, device=device)
    for c_i, c_n in zip(uniq, cnts):
        cls_w[int(c_i)] = float(n) / (len(uniq) * float(c_n))
    cls_w = torch.clamp(cls_w, 0.5, 4.0)

    tr_loader = DataLoader(TensorDataset(
        torch.from_numpy(X_tf[:split]), torch.from_numpy(X_glob[:split]),
        torch.from_numpy(y_dir[:split]), torch.from_numpy(y_hold[:split]),
        torch.from_numpy(y_tp[:split]), torch.from_numpy(y_risk[:split]),
        torch.from_numpy(weights[:split]),
    ), batch_size=256, shuffle=True)
    va_loader = DataLoader(TensorDataset(
        torch.from_numpy(X_tf[split:]), torch.from_numpy(X_glob[split:]),
        torch.from_numpy(y_dir[split:]), torch.from_numpy(y_hold[split:]),
        torch.from_numpy(y_tp[split:]), torch.from_numpy(y_risk[split:]),
    ), batch_size=512, shuffle=False)

    best_val = 1e9
    for ep in range(1, 36):
        model.train()
        for b_tf, b_g, b_d, b_h, b_tp, b_r, b_w in tr_loader:
            b_tf, b_g = b_tf.to(device), b_g.to(device)
            b_d, b_h, b_tp, b_r, b_w = b_d.to(device), b_h.to(device), b_tp.to(device), b_r.to(device), b_w.to(device)
            d_log, h_log, p_tp, p_r = model(b_tf, b_g)
            loss = (F.cross_entropy(d_log, b_d, weight=cls_w, reduction="none") * b_w).mean() \
                 + 0.6 * F.binary_cross_entropy_with_logits(h_log.squeeze(-1), b_h) \
                 + 0.3 * F.smooth_l1_loss(p_tp.squeeze(-1), b_tp) \
                 + 0.3 * F.smooth_l1_loss(p_r.squeeze(-1), b_r)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        va_loss, va_n = 0.0, 0
        with torch.no_grad():
            for b_tf, b_g, b_d, b_h, b_tp, b_r in va_loader:
                b_tf, b_g = b_tf.to(device), b_g.to(device)
                b_d, b_h, b_tp, b_r = b_d.to(device), b_h.to(device), b_tp.to(device), b_r.to(device)
                d_log, h_log, p_tp, p_r = model(b_tf, b_g)
                l = F.cross_entropy(d_log, b_d, weight=cls_w) + 0.6 * F.binary_cross_entropy_with_logits(h_log.squeeze(-1), b_h) \
                    + 0.3 * F.smooth_l1_loss(p_tp.squeeze(-1), b_tp) + 0.3 * F.smooth_l1_loss(p_r.squeeze(-1), b_r)
                va_loss += float(l.item()) * len(b_tf); va_n += len(b_tf)
        va_loss /= max(1, va_n)
        if va_loss < best_val:
            best_val = va_loss
            torch.save({"model_state": model.state_dict(), "val_loss": va_loss}, BTC_META_MODEL)
    print(f"[BTC Meta-NN] Kész! Mentve: {BTC_META_MODEL} (best_val={best_val:.4f})", flush=True)


def extract_killerzone_episodes(
    tick_csv: str,
    m1_df: pd.DataFrame,
    meta_ctrl: MetaNNController,
    detector: HMMAnomalyDetector,
    max_episodes: int = 24,
    ep_sec: float = 1800.0,
) -> List[dict]:
    """
    Kiválasztja a legnagyobb kilengésű / vérfürdős Killzone tick-epizódokat (30p ablakok),
    és előszámolja hozzájuk a valós Meta-NN+HMM állapotvektorokat.
    """
    t0 = time.time()
    m1_times = m1_df["time"].to_numpy(dtype=np.int64)
    m1_highs = m1_df["high"].to_numpy(dtype=np.float64)
    m1_lows = m1_df["low"].to_numpy(dtype=np.float64)
    m1_closes = m1_df["close"].to_numpy(dtype=np.float64)
    ext = SMCFeatureExtractor(cache_ttl_m5=300.0, cache_ttl_htf=3600.0)
    tf_lb = {"1min": 60, "2min": 120, "3min": 180, "5min": 360, "15min": 720, "1h": 2880}

    candidates = []
    print(f"[KillerZone Extractor] Tickek pásztázása: {tick_csv} ...", flush=True)
    for chunk in pd.read_csv(tick_csv, usecols=["Timestamp", "Bid", "Ask"], chunksize=2_000_000):
        ts = pd.to_datetime(chunk["Timestamp"], format="%Y.%m.%d %H:%M:%S.%f", errors="coerce")
        valid = ts.notna()
        if not valid.any():
            continue
        t_arr = ((ts[valid] - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)).to_numpy(dtype=np.float64)
        b_arr = chunk.loc[valid, "Bid"].to_numpy(dtype=np.float64)
        a_arr = chunk.loc[valid, "Ask"].to_numpy(dtype=np.float64)

        # 30 perces ablakokra bontás, volatilitás-rangsorolás
        t_cursor = float(t_arr[0])
        while t_cursor + ep_sec < float(t_arr[-1]):
            i0 = int(np.searchsorted(t_arr, t_cursor, side="left"))
            i1 = int(np.searchsorted(t_arr, t_cursor + ep_sec, side="right"))
            if i1 - i0 >= 600:
                rng = float(np.max(b_arr[i0:i1]) - np.min(b_arr[i0:i1]))
                candidates.append((rng, t_arr[i0:i1].copy(), b_arr[i0:i1].copy(), a_arr[i0:i1].copy()))
            t_cursor += ep_sec
        # Teljes spektrum: unalom (bunker), normál BTC és pusztítás (vérfürdő) egyaránt!
        candidates.sort(key=lambda x: x[0])
        if len(candidates) > max_episodes * 3:
            # Tartunk alacsony, közepes és extrém ablakokat memóriában
            k_part = max_episodes
            candidates = candidates[:k_part] + candidates[len(candidates)//2 - k_part//2 : len(candidates)//2 + k_part//2] + candidates[-k_part:]

    candidates.sort(key=lambda x: x[0])
    n_c = len(candidates)
    n_each = max(1, max_episodes // 3)
    if n_c >= max_episodes:
        low_c = candidates[:n_each]
        mid_s = max(n_each, (n_c - n_each) // 2)
        mid_c = candidates[mid_s : mid_s + n_each]
        high_c = candidates[-(max_episodes - 2 * n_each) :]
        selected = [("BUNKER", x) for x in low_c] + [("NORMAL", x) for x in mid_c] + [("BLOODBATH", x) for x in high_c]
    else:
        selected = [("MIXED", x) for x in candidates]

    episodes = []
    for reg_name, (rng, t_ep, b_ep, a_ep) in selected:
        # 1 másodperces tick-lépésekre mintavételezzük az epizódot (~1800 lépés) gyors RL-hez,
        # de megőrizve a valós Bid/Ask spreadet és a kilengéseket!
        grid_t = np.arange(float(t_ep[0]), float(t_ep[-1]), 1.0, dtype=np.float64)
        idx_map = np.clip(np.searchsorted(t_ep, grid_t, side="left"), 0, len(t_ep) - 1)
        t_s = t_ep[idx_map]
        b_s = b_ep[idx_map]
        a_s = a_ep[idx_map]

        # Meta-NN + HMM jellemzők 60s-enként frissítve az epizódban
        n_steps = len(t_s)
        feats = np.zeros((n_steps, 14), dtype=np.float32)
        cached_meta = np.zeros(11, dtype=np.float32)
        last_meta_t = -1.0
        atr_ref = max(rng * 0.45, 40.0)

        for k in range(n_steps):
            tk = float(t_s[k])
            bk = float(b_s[k])
            ak = float(a_s[k])
            spr = max(0.5, ak - bk)
            lo_k = max(0, k - 10)
            vel = (bk - float(b_s[lo_k])) / max(1.0, tk - float(t_s[lo_k]))
            sig = max(1.5, float(np.std(b_s[max(0, k - 25) : k + 1])))

            if tk - last_meta_t >= 60.0:
                m1_idx = int(np.searchsorted(m1_times, int(tk), side="right")) - 1
                if m1_idx >= 3000:
                    last_meta_t = tk
                    df_sub = m1_df.iloc[m1_idx - 2880 : m1_idx + 1][["time", "open", "high", "low", "close"]]
                    mid = 0.5 * (bk + ak)
                    mtf_block = {}
                    for label, tf in (("M1", "1min"), ("M2", "2min"), ("M3", "3min"), ("M5", "5min"), ("M15", "15min"), ("H1", "1h")):
                        mtf_block[label] = ext._extract_tf_summary(
                            SMCEngine, df_sub, tf, mid, atr_ref, tk,
                            lookback_override=tf_lb[tf], cache_prefix="kz",
                        )
                    hmm_dict = {"anom": 0.0, "uncert": 0.0, "trans_p": 0.0, "ll": 0.0}
                    hr = detector.detect(df_sub.iloc[-121:])
                    if hr and hr.get("anomaly_level") != "insufficient_data":
                        hmm_dict = {
                            "anom": float(np.clip(float(hr.get("anomaly_score", 0.0)), 0.0, 1.0)),
                            "uncert": float(np.clip(1.0 - float(hr.get("state_confidence", 1.0)), 0.0, 1.0)),
                            "trans_p": float(np.clip(float(hr.get("transition_prob", 0.0)), 0.0, 1.0)),
                            "ll": float(np.clip(float(hr.get("log_likelihood", 0.0)), -150.0, 150.0)) / 50.0,
                        }
                    sjson = {
                        "sym": "BTCUSD", "atr": atr_ref, "spread_atr": spr / atr_ref,
                        "vel_z": vel / max(sig, 1e-4), "mtf_str": 0.0, "mtf": mtf_block,
                        "pos": {"n": 0, "net": 0, "pnl_atr": 0.0}, "hmm": hmm_dict,
                    }
                    pol = meta_ctrl.infer_sync(sjson)
                    d_str = pol.get("dir", "HOLD")
                    cached_meta[0] = 1.0 if d_str == "BUY" else (-1.0 if d_str == "SELL" else 0.0)
                    cached_meta[1] = 1.0 if pol.get("run", True) else 0.0
                    cached_meta[2] = 1.0 if pol.get("hold_trend", False) else 0.0
                    cached_meta[3] = float(pol.get("tp_mult", 1.0)) / 3.0
                    cached_meta[4] = float(pol.get("risk_w", 1.0))
                    cached_meta[5] = hmm_dict["anom"]
                    cached_meta[6] = hmm_dict["uncert"]
                    cached_meta[7] = hmm_dict["trans_p"]
                    cached_meta[8] = hmm_dict["ll"]
                    cached_meta[9] = float(np.tanh(vel / 25.0))
                    cached_meta[10] = float(np.clip(spr / 30.0, 0.0, 2.0))

            feats[k, :11] = cached_meta
            feats[k, 11] = float(np.tanh(vel / 25.0))
            feats[k, 12] = float(np.clip(sig / 150.0, 0.0, 2.0))
            feats[k, 13] = float(np.clip(atr_ref / 500.0, 0.1, 3.0))

        episodes.append({"t": t_s, "bid": b_s, "ask": a_s, "feats": feats, "range": rng, "regime": reg_name})
    print(f"[Full-Spectrum Extractor] {len(episodes)} epizód kész (Bunker->Normal->Bloodbath, max range: ${max(e['range'] for e in episodes):.1f}, {time.time()-t0:.1f}s)", flush=True)
    return episodes


class BTCKillerZoneEnv(gym.Env):
    """
    Gymnasium Taktikai Rezsim-Kontroller BTCUSD-re (0.7s késleltetés, IC Markets spread):
      Action 0 = BUNKER_VETO (nem nyit újat, kivárja a zajt)
      Action 1 = META_SNIPER (belép a Meta-NN irányába vagy követi a kitörést)
      Action 2 = GRID_SCALP_TIGHT (szűk pullback/grid ráépítés max 3 pozícióig)
      Action 3 = TRAIL_CLOSE (nyereség biztosítása / zárás)
    """
    metadata = {"render_modes": []}

    def __init__(self, episodes: List[dict]):
        super().__init__()
        self.episodes = episodes
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(19,), dtype=np.float32)
        self.ep_idx = 0
        self.step_idx = 0
        self.positions: List[Tuple[int, float]] = []
        self.realized_usd = 0.0
        self.peak_eq = 0.0
        self.last_eq = 0.0
        self.hold_steps = 0
        self.last_entry_step = -30
        self.trades_taken = 0

    def _cur_unrealized(self, bid: float, ask: float) -> float:
        u = 0.0
        for d, px in self.positions:
            u += ((bid - px) if d == 1 else (px - ask)) * USD_PER_PT
        return u

    def _obs(self) -> np.ndarray:
        ep = self.episodes[self.ep_idx]
        f = ep["feats"][self.step_idx]
        bid = float(ep["bid"][self.step_idx])
        ask = float(ep["ask"][self.step_idx])
        unr = self._cur_unrealized(bid, ask)
        net = sum(d for d, _ in self.positions)
        dd = max(0.0, self.peak_eq - (self.realized_usd + unr))
        p_vec = np.array([
            len(self.positions) / 6.0,
            np.clip(net / 6.0, -1.0, 1.0),
            np.tanh(unr / 5.0),
            np.clip(dd / 15.0, 0.0, 3.0),
            np.clip(self.hold_steps / 120.0, 0.0, 2.0),
        ], dtype=np.float32)
        return np.concatenate([f, p_vec]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.ep_idx = int(self.np_random.integers(0, len(self.episodes)))
        self.step_idx = 0
        self.positions = []
        self.realized_usd = 0.0
        self.peak_eq = 0.0
        self.last_eq = 0.0
        self.hold_steps = 0
        self.last_entry_step = -30
        self.trades_taken = 0
        return self._obs(), {}

    def step(self, action: int):
        ep = self.episodes[self.ep_idx]
        n = len(ep["t"])
        fill_i = min(n - 1, self.step_idx + 1)
        f_bid = float(ep["bid"][fill_i])
        f_ask = float(ep["ask"][fill_i])
        f_vec = ep["feats"][self.step_idx]
        m_dir = 1 if float(f_vec[0]) > 0.5 else (-1 if float(f_vec[0]) < -0.5 else 0)
        vel = float(f_vec[11])
        v_dir = 1 if vel > 0.08 else (-1 if vel < -0.08 else 0)
        sig_dir = m_dir if m_dir != 0 else v_dir

        prev_realized = self.realized_usd
        cur_unr = self._cur_unrealized(f_bid, f_ask)
        # Automatikus $2.50 kosár TP védelem (ahogy élesben is fut!)
        if len(self.positions) > 0 and cur_unr >= 2.50:
            self.realized_usd += cur_unr
            self.positions.clear()
            self.hold_steps = 0
        elif action == 3 and len(self.positions) > 0:
            self.realized_usd += cur_unr
            self.positions.clear()
            self.hold_steps = 0
        elif action == 1 and sig_dir != 0 and len(self.positions) == 0 and (self.step_idx - self.last_entry_step >= 10):
            self.positions.append((sig_dir, f_ask if sig_dir == 1 else f_bid))
            self.last_entry_step = self.step_idx
            self.trades_taken += 1
        elif action == 2 and sig_dir != 0 and 0 < len(self.positions) < 3 and (self.step_idx - self.last_entry_step >= 15):
            # Csak ha az ár kedvező távolságra elmozdult az utolsó belépőtől
            last_px = self.positions[-1][1]
            if abs((f_bid if sig_dir == 1 else f_ask) - last_px) >= 40.0:
                self.positions.append((sig_dir, f_ask if sig_dir == 1 else f_bid))
                self.last_entry_step = self.step_idx
                self.trades_taken += 1

        self.step_idx += 1
        done = self.step_idx >= n - 2
        bid = float(ep["bid"][self.step_idx])
        ask = float(ep["ask"][self.step_idx])
        if done and len(self.positions) > 0:
            self.realized_usd += self._cur_unrealized(bid, ask)
            self.positions.clear()

        if len(self.positions) > 0:
            self.hold_steps += 1
        else:
            self.hold_steps = 0

        eq = self.realized_usd + self._cur_unrealized(bid, ask)
        self.peak_eq = max(self.peak_eq, eq)
        dd = max(0.0, self.peak_eq - eq)
        d_eq = eq - self.last_eq
        self.last_eq = eq

        realized_gain = self.realized_usd - prev_realized
        close_bonus = 0.80 * realized_gain if realized_gain > 0 else 0.0
        opp_pen = -0.008 if (len(self.positions) == 0 and m_dir != 0 and abs(vel) > 0.10) else 0.0
        reward = float(d_eq + close_bonus - 0.004 * dd + opp_pen)
        return self._obs(), reward, done, False, {"eq": eq, "dd": dd}


def _save_episodes_npz(path: str, episodes: List[dict]):
    np.savez_compressed(
        path,
        n=len(episodes),
        **{f"t_{i}": ep["t"] for i, ep in enumerate(episodes)},
        **{f"bid_{i}": ep["bid"] for i, ep in enumerate(episodes)},
        **{f"ask_{i}": ep["ask"] for i, ep in enumerate(episodes)},
        **{f"feats_{i}": ep["feats"] for i, ep in enumerate(episodes)},
        **{f"range_{i}": np.array([ep["range"]], dtype=np.float64) for i, ep in enumerate(episodes)},
    )


def _load_episodes_npz(path: str) -> List[dict]:
    d = np.load(path)
    n = int(d["n"])
    return [
        {"t": d[f"t_{i}"], "bid": d[f"bid_{i}"], "ask": d[f"ask_{i}"], "feats": d[f"feats_{i}"], "range": float(d[f"range_{i}"][0])}
        for i in range(n)
    ]


def train_btc_gym_ppo():
    if os.path.exists(BTC_KILLER_CACHE):
        print(f"[BTC Gym PPO] Epizód cache betöltése: {BTC_KILLER_CACHE}", flush=True)
        episodes = _load_episodes_npz(BTC_KILLER_CACHE)
    else:
        m1_df = build_btc_m1_cache()
        det = HMMAnomalyDetector(instrument="BTCUSD")
        meta_ctrl = MetaNNController(model_path=BTC_META_MODEL, device="cpu")
        episodes = extract_killerzone_episodes(BTC_TICK_TRAIN, m1_df, meta_ctrl, det, max_episodes=24, ep_sec=1800.0)
        _save_episodes_npz(BTC_KILLER_CACHE, episodes)

    env = DummyVecEnv([lambda: BTCKillerZoneEnv(episodes)])
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=128,
        n_epochs=8,
        gamma=0.99,
        ent_coef=0.08,
        verbose=1,
        device="cpu",
    )
    print("[BTC Gym PPO] Tanítás indul (120,000 lépés a vérfürdős BTCUSD Killzone-okon)...", flush=True)
    model.learn(total_timesteps=120_000)
    model.save(BTC_GYM_MODEL)
    print(f"[BTC Gym PPO] Mentve: {BTC_GYM_MODEL}", flush=True)


def eval_oos_bloodbath():
    # OOS Exam M1 felépítése a nov 2-13 tickekből + M1 history
    m1_df = build_btc_m1_cache()
    m1_exam = pd.read_csv("/data/dev/LGB_copilot_system/RAW_CSV/BTCUSD/M1_BTCUSD_kulon_vizsga_20261102_20261113.csv")
    m1_exam.columns = [c.lower() for c in m1_exam.columns]
    ts = pd.to_datetime(m1_exam["timestamp"], format="%Y.%m.%d %H:%M:%S", errors="coerce")
    m1_exam["time"] = ((ts - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)).astype(np.int64)
    m1_exam["spr_mean"] = 6.00
    full_m1 = pd.concat([m1_df, m1_exam[["time", "open", "high", "low", "close", "tickvolume", "spr_mean"]]], ignore_index=True)

    det = HMMAnomalyDetector(instrument="BTCUSD")
    meta_ctrl = MetaNNController(model_path=BTC_META_MODEL, device="cpu")
    ppo_model = PPO.load(BTC_GYM_MODEL, device="cpu")

    if os.path.exists(BTC_EVAL_CACHE):
        oos_eps = _load_episodes_npz(BTC_EVAL_CACHE)
    else:
        oos_eps = extract_killerzone_episodes(BTC_TICK_EXAM, full_m1, meta_ctrl, det, max_episodes=12, ep_sec=1800.0)
        _save_episodes_npz(BTC_EVAL_CACHE, oos_eps)
    env = BTCKillerZoneEnv(oos_eps)

    def _run_policy(mode: str):
        tot_eq, max_dd, tot_trades, wins = 0.0, 0.0, 0, 0
        for ei in range(len(oos_eps)):
            env.ep_idx = ei
            env.step_idx = 0
            env.positions = []
            env.realized_usd = 0.0
            env.peak_eq = 0.0
            env.last_eq = 0.0
            env.hold_steps = 0
            env.last_entry_step = -30
            env.trades_taken = 0
            obs = env._obs()
            done = False
            while not done:
                if mode == "BASE":
                    act = 1 if abs(float(obs[11])) > 0.20 else 0
                elif mode == "META":
                    m_run = float(obs[1]) > 0.5
                    act = (1 if len(env.positions) == 0 else 2) if m_run else 0
                else:
                    act_a, _ = ppo_model.predict(obs, deterministic=True)
                    act = int(act_a)
                obs, _, done, _, info = env.step(act)
                max_dd = max(max_dd, float(info["dd"]))
            eq_f = float(info["eq"])
            tot_eq += eq_f
            tot_trades += env.trades_taken
            if eq_f > 0:
                wins += 1
        return tot_eq, max_dd, tot_trades, wins

    print("\n=== TISZTA OOS VÉRFÜRDŐ VIZSGA (BTCUSD 2026-11-02 .. 11-13, Top 10 legdurvább 30p ablak) ===", flush=True)
    for m in ("BASE", "META", "META+GYM_PPO"):
        eq, dd, tr, w = _run_policy(m)
        print(f"  {m:13s} | Net PnL: ${eq:+8.2f} | Max DD: ${dd:6.2f} | Nyerő ablak: {w}/{len(oos_eps)} | Belépők: {tr}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["meta", "gym", "eval", "all"], default="all")
    args = ap.parse_args()
    if args.stage in ("meta", "all"):
        train_btc_meta_nn()
    if args.stage in ("gym", "all"):
        train_btc_gym_ppo()
    if args.stage in ("eval", "all"):
        eval_oos_bloodbath()
