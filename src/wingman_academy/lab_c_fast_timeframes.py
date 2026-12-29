#!/usr/bin/env python3
"""
lab_c_fast_timeframes.py — LAB-C: Fast Timeframes Head-to-Head (1m, 2m, 3m, 4m, 5m)
+ 5m Anchor paired with Fast 2m/3m Reaction Trigger on 167M Real IC Markets Ticks.

Zero leakage:
  - 4 blind expanding walk-forward years (2023-2026), 3d purge+embargo.
  - Exact 1m forward targets (+1m, +2m, +3m, +5m & MFE5) strictly AFTER native bar close.
  - 4m bars constructed strictly causally from 1m CSV.
  - Pre-2026 frozen models scored blind on 167M IC Markets 1s ticks ($5 spread).
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v8_rl.alpha_lab.stage1_timeframe_physics import load_tf_df
from btc_v8_rl.alpha_lab.stage3_guerrilla_scalp_audit import load_m1_arrays
from btc_v9_guerrilla.features import BAR_PRICE_COLS, resample_1s_to_5m_bars
from wingman_academy import (
    BAR_SEC,
    CACHE_APR_OCT_NPZ,
    CACHE_NOV_EXAM_NPZ,
    EMBARGO_SEC,
    LOT_SIZE,
    MODELS_DIR,
    WF_YEARS,
)
from wingman_academy.academy_final_exam_ticks import (
    load_1s_npz,
    merge_1s,
    normalize_spread_to_today,
    score_5m_with_frozen,
)
from wingman_academy.data_5m_1m import (
    build_price_features_causal,
    compute_atr_array,
    compute_exact_1m_labels,
    filter_hmm_7col,
    fit_hmm_5m_train_only,
    make_cutoff_split,
    make_expanding_splits,
)
from wingman_academy.smc_short_horizon import MAX_ZONE_ATR, MIN_FVG_ATR, _causal_smc_kernel
from wingman_academy.tcn_multi_horizon import (
    MultiHorizonTightTCN,
    SEQ_LEN,
    train_and_predict_tcn_gpu,
)

FAST_TFS: Tuple[Tuple[str, int], ...] = (
    ("1m", 60),
    ("2m", 120),
    ("3m", 180),
    ("4m", 240),
    ("5m", 300),
)
FAST_HORIZONS: Tuple[int, ...] = (1, 2, 3, 5)
FAST_MFE_HORIZONS: Tuple[int, ...] = (5,)


# ---------------------------------------------------------------------------
# Strictly Causal 4m Bar Builder from 1m (exported for unit tests!)
# ---------------------------------------------------------------------------
def build_causal_4m_from_1m(
    m1_ts: np.ndarray,
    m1_o: np.ndarray,
    m1_h: np.ndarray,
    m1_l: np.ndarray,
    m1_c: np.ndarray,
) -> pd.DataFrame:
    return resample_bars_from_1m(m1_ts, m1_o, m1_h, m1_l, m1_c, bar_sec=240)


def resample_bars_from_1m(
    m1_ts: np.ndarray,
    m1_o: np.ndarray,
    m1_h: np.ndarray,
    m1_l: np.ndarray,
    m1_c: np.ndarray,
    bar_sec: int,
) -> pd.DataFrame:
    bucket = (m1_ts.astype(np.int64) // int(bar_sec)) * int(bar_sec)
    ch = np.flatnonzero(np.diff(bucket) != 0) + 1
    starts = np.concatenate(([0], ch))
    ends = np.concatenate((ch, [len(m1_ts)]))
    bts = bucket[starts]
    dt = pd.to_datetime(bts, unit="s", utc=True)
    return pd.DataFrame({
        "dt": dt,
        "ts": bts.astype(np.int64),
        "year": dt.year.astype(np.int32),
        "open": m1_o[starts].astype(np.float64),
        "high": np.maximum.reduceat(m1_h, starts).astype(np.float64),
        "low": np.minimum.reduceat(m1_l, starts).astype(np.float64),
        "close": m1_c[ends - 1].astype(np.float64),
    })


def load_native_tf(tf_name: str, bar_sec: int, m1_tuple) -> pd.DataFrame:
    if tf_name == "4m":
        return build_causal_4m_from_1m(*m1_tuple)
    df = load_tf_df(tf_name).reset_index(drop=True)
    return df[["dt", "ts", "year", "open", "high", "low", "close"]]


def compute_tf_physics(df: pd.DataFrame, tf_name: str, bar_sec: int) -> Dict[str, Any]:
    m_rec = df["year"].to_numpy() >= 2024
    sub = df[m_rec] if m_rec.sum() >= 500 else df
    atr = compute_atr_array(sub)
    cl = sub["close"].to_numpy(dtype=np.float64)
    dp = np.abs(np.diff(cl))
    lr = np.diff(np.log(np.maximum(cl, 1e-6)))
    var1 = float(np.var(lr, ddof=1)) if len(lr) > 10 else 1e-12
    vr2 = float(np.var(np.log(cl[2:] / cl[:-2]), ddof=1) / max(2.0 * var1, 1e-18))
    vr4 = float(np.var(np.log(cl[4:] / cl[:-4]), ddof=1) / max(4.0 * var1, 1e-18))
    ac1 = float(np.corrcoef(lr[:-1], lr[1:])[0, 1]) if len(lr) > 100 else 0.0
    med_atr = float(np.median(atr))
    return {
        "tf": tf_name,
        "bar_sec": bar_sec,
        "n_bars": int(len(df)),
        "med_atr_2024_2026": round(med_atr, 2),
        "med_abs_dp_2024_2026": round(float(np.median(dp)), 2),
        "snr_atr_vs_5usd": round(med_atr / 5.0, 2),
        "vr2": round(vr2, 4),
        "vr4": round(vr4, 4),
        "ac1": round(ac1, 4),
    }


def build_tf_features_with_smc(df: pd.DataFrame, pf: pd.DataFrame, hmm_arr: np.ndarray) -> np.ndarray:
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    atr = compute_atr_array(df)
    smc_f, _ = _causal_smc_kernel(o, h, l, c, atr, 3, MAX_ZONE_ATR, MIN_FVG_ATR, 120)
    return np.column_stack([
        pf[BAR_PRICE_COLS].to_numpy(dtype=np.float64),
        hmm_arr[:, :4],
        smc_f[:, :17],  # compact causal SMC core (k=3)
    ])


def _eval_fast_tick_strategy(
    s1: Dict[str, np.ndarray],
    close_ts: np.ndarray,
    sides: np.ndarray,
    use_pb: bool,
    pb_pts: float = 35.0,
    wait_s: int = 120,
    hold_s: int = 300,
    tp_u: float = 1.20,
    sl_u: float = 1.80,
) -> Dict[str, Any]:
    s1_ts = s1["ts"]
    bl, al = s1["bid_last"], s1["ask_last"]
    bn, bx, an, ax = s1["bid_min"], s1["bid_max"], s1["ask_min"], s1["ask_max"]
    n_s1 = len(s1_ts)
    idx_a = np.searchsorted(s1_ts, close_ts, side="right")
    pnls = []
    next_free = -1
    for e in range(len(sides)):
        sd = int(sides[e])
        if sd == 0:
            continue
        i0 = int(idx_a[e])
        if i0 >= n_s1 or s1_ts[i0] < next_free or (s1_ts[i0] - close_ts[e] > 60):
            continue
        i_ent = i0
        if use_pb:
            m0 = 0.5 * (bl[i0] + al[i0])
            dl = s1_ts[i0] + wait_s
            found = False
            j = i0 + 1
            while j < n_s1 and s1_ts[j] <= dl:
                if (0.5 * (bl[j] + al[j]) - m0) * sd <= -pb_pts and (al[j] - bl[j]) <= 12.0:
                    i_ent = j
                    found = True
                    break
                j += 1
            if not found:
                continue
        elif (al[i0] - bl[i0]) > 12.0:
            continue

        t0 = int(s1_ts[i_ent])
        ent = al[i_ent] if sd == 1 else bl[i_ent]
        pnl = 0.0
        ex_t = t0
        k = i_ent + 1
        while k < n_s1 and (s1_ts[k] - t0) <= hold_s:
            if s1_ts[k] - s1_ts[k - 1] > 60:
                px = bl[k - 1] if sd == 1 else al[k - 1]
                pnl = (px - ent) * sd * LOT_SIZE
                ex_t = int(s1_ts[k - 1])
                break
            adv = ((bn[k] - ent) if sd == 1 else (ent - ax[k])) * LOT_SIZE
            fav = ((bx[k] - ent) if sd == 1 else (ent - an[k])) * LOT_SIZE
            cls_ = ((bl[k] - ent) if sd == 1 else (ent - al[k])) * LOT_SIZE
            if adv <= -sl_u:
                pnl = -sl_u
                ex_t = int(s1_ts[k])
                break
            if fav >= tp_u:
                pnl = tp_u
                ex_t = int(s1_ts[k])
                break
            pnl = cls_
            ex_t = int(s1_ts[k])
            k += 1
        pnls.append(pnl)
        next_free = ex_t

    a = np.array(pnls, dtype=np.float64)
    days = float((s1_ts[-1] - s1_ts[0]) / 86400.0) if len(s1_ts) > 1 else 1.0
    if len(a) == 0:
        return {"trades": 0, "tpd": 0.0, "wr": 0.0, "pf": 0.0, "net": 0.0}
    gp = float(a[a > 0].sum())
    gl = float(np.abs(a[a <= 0].sum()))
    return {
        "trades": int(len(a)),
        "tpd": round(len(a) / max(days, 1.0), 1),
        "wr": round(float(np.mean(a > 0) * 100.0), 1),
        "pf": round(gp / max(gl, 1e-9), 3),
        "net": round(float(a.sum()), 2),
    }


def run_lab_c() -> Dict[str, Any]:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== LAB-C: Fast Timeframes (1m/2m/3m/4m/5m) + 5m-Anchor Combo on {device} ===", flush=True)

    m1_tuple = load_m1_arrays()
    m1_ts, m1_o, m1_h, m1_l, m1_c = m1_tuple

    # Load real IC Markets 1s ticks ($5 spread) ONCE
    apr_1s, _ = load_1s_npz(CACHE_APR_OCT_NPZ)
    nov_1s, _ = load_1s_npz(CACHE_NOV_EXAM_NPZ)
    full_1s = merge_1s([apr_1s, nov_1s])
    f5_spd5 = normalize_spread_to_today(full_1s, 5.0)
    f5_mid = 0.5 * (full_1s["bid_last"] + full_1s["ask_last"])

    # Load frozen 5m anchor predictions for combo test (5m anchor + fast 2m/3m trigger!)
    b5_ic = resample_1s_to_5m_bars(full_1s["ts"].astype(np.float64), f5_mid, bar_sec=BAR_SEC, drop_incomplete_last=True)
    wc = json.loads((MODELS_DIR / "academy03_winner_config.json").read_text())
    tcn_pre26 = torch.load(MODELS_DIR / "academy01_tcn_pre2026.pt", map_location="cpu", weights_only=False)
    smc_pre26 = pickle.load(open(MODELS_DIR / "academy02_smc_pre2026.pkl", "rb"))
    sc5_anchor = score_5m_with_frozen(b5_ic, tcn_pre26, smc_pre26, wc, device)
    # Build causal 5m directional bias lookup array mapped onto any timestamp via searchsorted(side='right') - 1
    anc_cts = sc5_anchor["close_ts"]
    anc_side = sc5_anchor["side"]

    tf_results: Dict[str, Any] = {}
    combo_results: Dict[str, Any] = {}

    for tf_name, bsec in FAST_TFS:
        t_tf = time.time()
        print(f"\n--- TIMEFRAME {tf_name} ({bsec}s) ---", flush=True)
        df = load_native_tf(tf_name, bsec, m1_tuple)
        phys = compute_tf_physics(df, tf_name, bsec)
        print(f"  [PHYSICS] ATR=${phys['med_atr_2024_2026']} SNR={phys['snr_atr_vs_5usd']}x VR2={phys['vr2']} VR4={phys['vr4']} AC1={phys['ac1']}", flush=True)

        ts_a = df["ts"].to_numpy(dtype=np.int64)
        c_a = df["close"].to_numpy(dtype=np.float64)
        atr_a = compute_atr_array(df)
        pf = build_price_features_causal(df)
        lbl = compute_exact_1m_labels(
            ts_a, c_a, atr_a, m1_ts, m1_h, m1_l, m1_c,
            bar_sec=bsec, horizons=FAST_HORIZONS, mfe_horizons=FAST_MFE_HORIZONS,
        )
        elig = (np.arange(len(df)) >= 60) & lbl["all_valid"]

        yr_out = {}
        pre26_bundle = None
        for yr in WF_YEARS:
            sp = make_expanding_splits(ts_a, lbl["label_end_ts"], yr, EMBARGO_SEC, fit_frac=0.85)
            hmm = fit_hmm_5m_train_only(pf, ts_a, sp["fit_end_ts"], max_fit_bars=60_000)
            hmm_arr = filter_hmm_7col(hmm, pf)
            X_all = build_tf_features_with_smc(df, pf, hmm_arr)
            X_f32 = np.nan_to_num(X_all, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)

            fi = np.flatnonzero(sp["fit_mask"] & elig)
            vi = np.flatnonzero(sp["val_mask"] & elig)
            ti = np.flatnonzero(sp["test_mask"] & elig)
            # Subsample fit for fast LightGBM on 1m/2m (trailing 300k preserves recent regime)
            fi_lgb = fi[-300_000:] if len(fi) > 300_000 else fi
            vi_es = vi[:: max(1, len(vi) // 40_000)] if len(vi) > 40_000 else vi

            # Fast GPU TCN (compact, zero leakage)
            tcn_r = train_and_predict_tcn_gpu(
                X_all, lbl["y_dir"], lbl["ret_pts"], atr_a, lbl["mfe_max_atr"],
                fi, vi_es, ti,
                variant="v1", seq_len=SEQ_LEN, batch_size=1024, max_epochs=15, patience=4,
                max_batches_per_epoch=128, seed=42, device=device, return_state=(yr == 2026),
            )
            # Fast LightGBM MFE5 regressor for regime/momentum sensing comparison
            reg_mfe = lgb.LGBMRegressor(
                n_estimators=200, learning_rate=0.04, num_leaves=31, min_child_samples=200,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=42, n_jobs=2, verbose=-1,
            )
            reg_mfe.fit(
                X_f32[fi_lgb], np.log1p(np.maximum(0.0, lbl["mfe_max_atr"][fi_lgb, 0])),
                eval_set=[(X_f32[vi_es], np.log1p(np.maximum(0.0, lbl["mfe_max_atr"][vi_es, 0])))],
                callbacks=[lgb.early_stopping(25, verbose=False)],
            )
            mfe_t_ic = float(spearmanr(tcn_r["test_mfe"][:, 0], lbl["mfe_max_atr"][ti, 0]).statistic)
            mfe_l_ic = float(spearmanr(reg_mfe.predict(X_f32[ti]), lbl["mfe_max_atr"][ti, 0]).statistic)

            h_m = {}
            for j, h in enumerate(FAST_HORIZONS):
                pv = tcn_r["val_p"][:, j]
                pt = tcn_r["test_p"][:, j]
                yt = lbl["y_dir"][ti, j]
                rp = lbl["ret_pts"][ti, j]
                thr10 = float(np.quantile(np.abs(pv - 0.5), 0.90))
                m10 = np.abs(pt - 0.5) >= thr10
                pd_ = np.where(pt >= 0.5, 1.0, -1.0)
                corr = (pd_ > 0) == (yt > 0.5)
                h_m[f"+{h}m"] = {
                    "auc": round(float(roc_auc_score(yt, pt)), 4),
                    "top10_wr": round(float(corr[m10].mean() * 100.0), 2) if m10.sum() else 0.0,
                    "top10_pts": round(float((pd_ * rp)[m10].mean()), 2) if m10.sum() else 0.0,
                }
            yr_out[str(yr)] = {
                "tcn_mfe5_ic": round(mfe_t_ic if np.isfinite(mfe_t_ic) else 0.0, 4),
                "lgb_mfe5_ic": round(mfe_l_ic if np.isfinite(mfe_l_ic) else 0.0, 4),
                "horizons": h_m,
            }
            if yr == 2026:
                pre26_bundle = {
                    "state_dict": tcn_r["state_dict"],
                    "scaler": tcn_r["scaler"],
                    "hmm_payload": hmm.to_payload(),
                    "thr10_1m": float(np.quantile(np.abs(tcn_r["val_p"][:, 0] - 0.5), 0.90)),
                    "thr20_1m": float(np.quantile(np.abs(tcn_r["val_p"][:, 0] - 0.5), 0.80)),
                    "n_in": int(X_all.shape[1]),
                }
            print(
                f"  [{tf_name} WF {yr}] +1m AUC={h_m['+1m']['auc']:.3f} top10={h_m['+1m']['top10_wr']}%({h_m['+1m']['top10_pts']:+.1f}) "
                f"| +3m top10={h_m['+3m']['top10_wr']}%({h_m['+3m']['top10_pts']:+.1f}) "
                f"| MFE5 IC TCN={yr_out[str(yr)]['tcn_mfe5_ic']:.3f} LGB={yr_out[str(yr)]['lgb_mfe5_ic']:.3f}",
                flush=True,
            )

        # Evaluate pre26 native-TF model on 167M real IC Markets 1s ticks ($5 spread)!
        ic_eval = {}
        if pre26_bundle is not None:
            ic_bars = resample_1s_to_5m_bars(full_1s["ts"].astype(np.float64), f5_mid, bar_sec=bsec, drop_incomplete_last=True)
            ic_pf = build_price_features_causal(ic_bars)
            from btc_v8_rl.hmm_v2 import CausalForwardHMMv2
            hmm_ic = CausalForwardHMMv2.from_payload(pre26_bundle["hmm_payload"])
            ic_hm = filter_hmm_7col(hmm_ic, ic_pf)
            ic_X = build_tf_features_with_smc(ic_bars, ic_pf, ic_hm)
            ic_sc = np.clip(pre26_bundle["scaler"].transform(np.nan_to_num(ic_X, nan=0.0, posinf=10.0, neginf=-10.0)), -5.0, 5.0).astype(np.float32)
            mdl = MultiHorizonTightTCN(pre26_bundle["n_in"], len(FAST_HORIZONS), len(FAST_MFE_HORIZONS)).to(device)
            mdl.load_state_dict(pre26_bundle["state_dict"])
            mdl.eval()
            offsets = torch.arange(SEQ_LEN - 1, -1, -1, device=device, dtype=torch.long)
            vidx = np.arange(60, len(ic_bars), dtype=np.int64)
            Xg = torch.from_numpy(ic_sc).to(device)
            p_ic = np.full((len(ic_bars), len(FAST_HORIZONS)), 0.5, dtype=np.float32)
            with torch.no_grad():
                for s in range(0, len(vidx), 2048):
                    bi = torch.from_numpy(vidx[s : s + 2048]).to(device)
                    bx = Xg[bi[:, None] - offsets[None, :]].transpose(1, 2).contiguous()
                    dl, _ = mdl(bx)
                    p_ic[vidx[s : s + 2048]] = torch.sigmoid(dl).cpu().numpy()

            ic_cts = ic_bars["ts"].to_numpy(dtype=np.int64) + bsec - 1
            t10 = pre26_bundle["thr10_1m"]
            sig_ic = np.where(p_ic[:, 0] >= 0.5 + t10, 1, np.where(p_ic[:, 0] <= 0.5 - t10, -1, 0)).astype(np.int8)
            sig_ic[:60] = 0
            ic_eval = {
                "mkt_5m": _eval_fast_tick_strategy(f5_spd5, ic_cts, sig_ic, use_pb=False, hold_s=300),
                "pb35_2m": _eval_fast_tick_strategy(f5_spd5, ic_cts, sig_ic, use_pb=True, pb_pts=35.0, wait_s=120, hold_s=300),
            }
            print(
                f"  [{tf_name} IC 7.5m $5] MKT={ic_eval['mkt_5m']['pf']:.3f}(${ic_eval['mkt_5m']['net']:+.2f}, {ic_eval['mkt_5m']['tpd']}/d) | "
                f"PB-$35={ic_eval['pb35_2m']['pf']:.3f}(${ic_eval['pb35_2m']['net']:+.2f}, {ic_eval['pb35_2m']['tpd']}/d)",
                flush=True,
            )

            # 5m-Anchor + fast 2m/3m/4m trigger combo! (keep 5m as anchor!)
            if tf_name in ("2m", "3m", "4m"):
                # Align latest STRICTLY CLOSED 5m anchor signal (`anc_cts <= ic_cts`)
                pos_a = np.searchsorted(anc_cts, ic_cts, side="right") - 1
                a_dir = np.where(pos_a >= 0, anc_side[np.maximum(pos_a, 0)], 0).astype(np.int8)
                t20 = pre26_bundle["thr20_1m"]
                fast_d = np.where(p_ic[:, 0] >= 0.5 + t20, 1, np.where(p_ic[:, 0] <= 0.5 - t20, -1, 0)).astype(np.int8)
                # Enter on fast TF bar when it AGREES with the active 5m anchor direction!
                # Also test standalone fast-TF top20 vs 5m-anchor-aligned!
                sig_combo = np.where((a_dir != 0) & (fast_d == a_dir), a_dir, 0).astype(np.int8)
                sig_combo[:60] = 0
                combo_results[f"5m_anchor+{tf_name}_trigger"] = {
                    "mkt_5m": _eval_fast_tick_strategy(f5_spd5, ic_cts, sig_combo, use_pb=False, hold_s=300),
                    "pb35_2m": _eval_fast_tick_strategy(f5_spd5, ic_cts, sig_combo, use_pb=True, pb_pts=35.0, wait_s=120, hold_s=300),
                }
                cm = combo_results[f"5m_anchor+{tf_name}_trigger"]
                print(
                    f"  [COMBO 5m+{tf_name}] MKT={cm['mkt_5m']['pf']:.3f}(${cm['mkt_5m']['net']:+.2f}, {cm['mkt_5m']['tpd']}/d) | "
                    f"PB-$35={cm['pb35_2m']['pf']:.3f}(${cm['pb35_2m']['net']:+.2f}, {cm['pb35_2m']['tpd']}/d)",
                    flush=True,
                )

        mean_auc1 = round(float(np.mean([yr_out[str(y)]["horizons"]["+1m"]["auc"] for y in WF_YEARS])), 4)
        mean_wr1 = round(float(np.mean([yr_out[str(y)]["horizons"]["+1m"]["top10_wr"] for y in WF_YEARS])), 2)
        mean_pts1 = round(float(np.mean([yr_out[str(y)]["horizons"]["+1m"]["top10_pts"] for y in WF_YEARS])), 2)
        mean_mfe_ic = round(float(np.mean([yr_out[str(y)]["tcn_mfe5_ic"] for y in WF_YEARS])), 4)
        tf_results[tf_name] = {
            "physics": phys,
            "summary_4y": {"auc_1m": mean_auc1, "top10_wr_1m": mean_wr1, "top10_pts_1m": mean_pts1, "tcn_mfe5_ic": mean_mfe_ic},
            "years": yr_out,
            "ic_markets_7_5m_spd5": ic_eval,
            "elapsed_sec": round(time.time() - t_tf, 1),
        }

    # Pick best fast TF strictly by 4y summary / IC results
    report = {
        "lab": "LAB-C",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "timeframes": tf_results,
        "anchor_5m_combos": combo_results,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(MODELS_DIR / "lab_c_fast_timeframes_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n=== LAB-C DONE in {report['elapsed_sec']}s ===", flush=True)
    return report


if __name__ == "__main__":
    run_lab_c()
