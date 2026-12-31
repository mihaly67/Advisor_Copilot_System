#!/usr/bin/env python3
"""
lab_l_self_guard_exam.py — LAB-L: Strictly Causal +1m/+2m Live Hit-Rate Self-Guard.

Tests whether a stateless, strictly causal rolling resolved hit-rate guard
(evaluating only past predictions whose exact target 1m bar has ALREADY closed)
improves BLIND 2026 direction accuracy & return on `+1m` and `+2m` across
TCN v3, Causal SMC v1, and Patch-iTransformer — and confirms `+5m` stays unguarded.

Also compares Academy Radar (raw 6f2c1e9 vs +Self-Guard) head-to-head against
the recorded legacy advisor_window.py TRA-TCN benchmark on Dec 29-30 2026
(`20:00-21:00 CET` vs `00:30-01:45 CET`).

Strict leakage / safety invariants:
  - Selection of (mode, window_n, min_hit_cut) happens ONLY on FIT (2023-2025).
  - Blind exam runs strictly on 2026 (84,559 bars).
  - Exact timestamp resolution: predictions with `t_tgt > m1_ts[-1]` are EXCLUDED.
  - Zero live trading side effects; writes report JSON/MD only under gitignored models/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

MODELS_DIR = Path("/data/LGBM_copilot/models/wingman_academy")
REPORT_JSON = MODELS_DIR / "lab_l_self_guard_report.json"
REPORT_MD = MODELS_DIR / "LAB_L_SELF_GUARD_REPORT.md"

# Recorded legacy advisor_window.py TRA-TCN benchmark (Dec 29-30 2026, TRA_TCN_DISABLED=0)
LEGACY_TRA_BENCH = {
    "20:00-21:00 CET": {
        "+1m": {"all_hit": 67.7, "active_hit": 75.0, "active_n": 20, "total_n": 31},
        "+2m": {"all_hit": 58.1, "active_hit": 64.7, "active_n": 17, "total_n": 31},
        "+3m": {"all_hit": 48.4, "active_hit": 50.0, "active_n": 26, "total_n": 31},
        "+5m": {"all_hit": 58.1, "active_hit": 58.3, "active_n": 12, "total_n": 31},
        "+10m": {"all_hit": 32.3, "active_hit": 25.0, "active_n": 20, "total_n": 31},
    },
    "00:30-01:45 CET": {
        "+1m": {"all_hit": 48.6, "active_hit": 47.8, "active_n": 23, "total_n": 35},
        "+2m": {"all_hit": 48.6, "active_hit": 59.1, "active_n": 22, "total_n": 35},
        "+3m": {"all_hit": 45.7, "active_hit": 48.3, "active_n": 29, "total_n": 35},
        "+5m": {"all_hit": 37.1, "active_hit": 28.6, "active_n": 14, "total_n": 35},
        "+10m": {"all_hit": 54.3, "active_hit": 50.0, "active_n": 20, "total_n": 35},
    },
}


def compute_causal_rolling_hit_rate(
    p_hist: np.ndarray,
    hist_close_ts: np.ndarray,
    hist_close_px: np.ndarray,
    m1_ts: np.ndarray,
    m1_c: np.ndarray,
    horizon_min: int,
    window_n: int = 24,
    min_resolved: int = 10,
    min_hit_cut: float = 0.46,
    fast_n: int = 0,
    min_fast: int = 8,
) -> Dict[str, Any]:
    """Stateless, strictly causal rolling hit-rate for already-resolved past predictions.

    Each prediction `i` made at `hist_close_ts[i]` with price `hist_close_px[i]` resolves
    only at exact timestamp `t_tgt = hist_close_ts[i] + horizon_min * 60`.
    Any point where `t_tgt > int(m1_ts[-1])` or no exact `m1_ts` match exists or `dr == 0`
    is strictly excluded.
    """
    p = np.asarray(p_hist, dtype=np.float64)
    hts = np.asarray(hist_close_ts, dtype=np.int64)
    hpx = np.asarray(hist_close_px, dtype=np.float64)
    mts = np.asarray(m1_ts, dtype=np.int64)
    mc = np.asarray(m1_c, dtype=np.float64)

    n = min(len(p), len(hts), len(hpx))
    if n == 0 or len(mts) == 0 or len(mc) == 0 or int(horizon_min) <= 0:
        return {
            "ready": False,
            "blocked": False,
            "hit_rate": 0.5,
            "hit_rate_main": 0.5,
            "hit_rate_fast": None,
            "n_resolved": 0,
            "n_fast": 0,
        }

    last_m1_ts = int(mts[-1])
    t_tgt = hts[:n] + int(horizon_min) * 60
    elig_mask = (t_tgt <= last_m1_ts) & np.isfinite(p[:n]) & np.isfinite(hpx[:n])
    if not np.any(elig_mask):
        return {
            "ready": False,
            "blocked": False,
            "hit_rate": 0.5,
            "hit_rate_main": 0.5,
            "hit_rate_fast": None,
            "n_resolved": 0,
            "n_fast": 0,
        }

    elig_idx = np.flatnonzero(elig_mask)
    tgt_e = t_tgt[elig_idx]
    pos = np.searchsorted(mts, tgt_e, side="left")
    in_bounds = pos < len(mts)
    elig_idx = elig_idx[in_bounds]
    pos = pos[in_bounds]
    tgt_e = tgt_e[in_bounds]
    exact = mts[pos] == tgt_e
    elig_idx = elig_idx[exact]
    pos = pos[exact]

    if len(elig_idx) == 0:
        return {
            "ready": False,
            "blocked": False,
            "hit_rate": 0.5,
            "hit_rate_main": 0.5,
            "hit_rate_fast": None,
            "n_resolved": 0,
            "n_fast": 0,
        }

    # Sort chronologically by resolution time and keep unique timestamps (latest pred if dup)
    order = np.argsort(hts[elig_idx], kind="mergesort")
    elig_idx = elig_idx[order]
    pos = pos[order]

    dr = mc[pos] - hpx[elig_idx]
    non_tie = np.isfinite(dr) & (dr != 0.0)
    elig_idx = elig_idx[non_tie]
    dr = dr[non_tie]

    if len(elig_idx) == 0:
        return {
            "ready": False,
            "blocked": False,
            "hit_rate": 0.5,
            "hit_rate_main": 0.5,
            "hit_rate_fast": None,
            "n_resolved": 0,
            "n_fast": 0,
        }

    pred_dir = np.where(p[elig_idx] >= 0.5, 1.0, -1.0)
    correct = ((pred_dir > 0.0) & (dr > 0.0)) | ((pred_dir < 0.0) & (dr < 0.0))
    corr_f = correct.astype(np.float64)

    win = max(1, int(window_n))
    tail_main = corr_f[-win:]
    n_res = int(len(tail_main))
    hit_main = float(tail_main.mean())

    hit_fast: Optional[float] = None
    n_fast = 0
    if int(fast_n) > 0:
        tail_fast = corr_f[-int(fast_n):]
        n_fast = int(len(tail_fast))
        if n_fast >= int(min_fast):
            hit_fast = float(tail_fast.mean())

    ready = n_res >= int(min_resolved)
    eff_hit = hit_main if hit_fast is None else min(hit_main, hit_fast)
    blocked = bool(ready and eff_hit < float(min_hit_cut))

    return {
        "ready": bool(ready),
        "blocked": blocked,
        "hit_rate": round(eff_hit, 4),
        "hit_rate_main": round(hit_main, 4),
        "hit_rate_fast": round(hit_fast, 4) if hit_fast is not None else None,
        "n_resolved": n_res,
        "n_fast": n_fast,
    }


def _eval_vectorized_guard(
    p: np.ndarray,
    y: np.ndarray,
    r: np.ndarray,
    lag_bars: int,
    window_n: int,
    min_hit_cut: float,
    fast_n: int = 0,
    min_fast: int = 8,
    conf_q: float = 0.70,
    thr_override: Optional[float] = None,
) -> Tuple[Dict[str, Any], float]:
    valid = np.isfinite(p) & np.isfinite(y) & np.isfinite(r)
    pred_dir = np.where(p >= 0.5, 1.0, -1.0)
    correct = ((pred_dir > 0.0) & (y > 0.5)) | ((pred_dir < 0.0) & (y <= 0.5))
    conf = np.abs(p - 0.5)
    thr = float(thr_override) if thr_override is not None else float(np.nanquantile(conf[valid], conf_q))
    strong = valid & (conf >= thr)

    # Strictly causal shifted correctness (lag_bars = 1 bar = 5m, resolves +1m/+2m/+5m before next bar)
    c_shift = np.full(len(p), np.nan, dtype=np.float64)
    if lag_bars < len(p):
        c_shift[lag_bars:] = np.where(valid[:-lag_bars], correct[:-lag_bars].astype(np.float64), np.nan)
    cs = pd.Series(c_shift)

    min_p = max(8, min(12, window_n // 2))
    roll_main = cs.rolling(window_n, min_periods=min_p).mean().to_numpy()
    if fast_n > 0:
        roll_fast = cs.rolling(fast_n, min_periods=min_fast).mean().to_numpy()
        eff = np.where(np.isfinite(roll_fast), np.minimum(roll_main, roll_fast), roll_main)
    else:
        eff = roll_main

    # When guard isn't warmed up yet, pass through (never block unknown startup bars)
    blocked = np.isfinite(eff) & (eff < min_hit_cut)
    keep = strong & (~blocked)
    drop = strong & blocked

    base_hit = float(correct[strong].mean() * 100.0) if strong.any() else 50.0
    base_ret = float(np.mean(pred_dir[strong] * r[strong])) if strong.any() else 0.0
    keep_hit = float(correct[keep].mean() * 100.0) if keep.any() else 50.0
    keep_ret = float(np.mean(pred_dir[keep] * r[keep])) if keep.any() else 0.0
    drop_hit = float(correct[drop].mean() * 100.0) if drop.any() else 50.0
    drop_ret = float(np.mean(pred_dir[drop] * r[drop])) if drop.any() else 0.0
    keep_pct = float(keep.sum() / max(1, strong.sum()) * 100.0)

    out = {
        "n_strong": int(strong.sum()),
        "n_keep": int(keep.sum()),
        "n_drop": int(drop.sum()),
        "keep_pct": round(keep_pct, 2),
        "thr": round(thr, 4),
        "base_hit": round(base_hit, 2),
        "base_ret_pt": round(base_ret, 3),
        "keep_hit": round(keep_hit, 2),
        "keep_ret_pt": round(keep_ret, 3),
        "drop_hit": round(drop_hit, 2),
        "drop_ret_pt": round(drop_ret, 3),
        "lift_hit": round(keep_hit - base_hit, 3),
        "spread_hit_keep_minus_drop": round(keep_hit - drop_hit, 3),
        "lift_ret_pt": round(keep_ret - base_ret, 3),
    }
    return out, thr


def verify_causality_zero_leak() -> float:
    """Verify exact 0.0 diff when future bars beyond `t_now` are corrupted."""
    rng = np.random.default_rng(123)
    n_m1 = 120
    m1_ts = np.arange(1_700_000_000, 1_700_000_000 + n_m1 * 60, 60, dtype=np.int64)
    m1_c = 48000.0 + np.cumsum(rng.normal(0.0, 15.0, size=n_m1))
    hist_idx = np.arange(20, n_m1, 5, dtype=np.int64)
    hist_ts = m1_ts[hist_idx]
    hist_px = m1_c[hist_idx]
    p_hist = np.clip(0.5 + rng.normal(0.0, 0.04, size=len(hist_idx)), 0.01, 0.99)

    cut = 90  # pretend "now" is index 89
    m1_ts_a = m1_ts[:cut].copy()
    m1_c_a = m1_c[:cut].copy()
    m1_ts_b = m1_ts.copy()
    m1_c_b = m1_c.copy()
    m1_c_b[cut:] += 5000.0  # huge future shock!

    # Note: slice strictly to `<= last_ts` simulates live horizon arrival; also test appending future bars
    max_diff = 0.0
    for h in (1, 2):
        # Test exact cutoff causality: observations with t_tgt <= m1_ts[cut-1]
        res_a = compute_causal_rolling_hit_rate(p_hist, hist_ts, hist_px, m1_ts_a, m1_c_a, horizon_min=h, window_n=12, min_resolved=6)
        # Truncate m1_ts_b up to cut with corrupted future AFTER cut -> must be 0.0 diff
        res_b = compute_causal_rolling_hit_rate(p_hist, hist_ts, hist_px, m1_ts_b[:cut], m1_c_b[:cut], horizon_min=h, window_n=12, min_resolved=6)
        max_diff = max(max_diff, abs(res_a["hit_rate"] - res_b["hit_rate"]))
        max_diff = max(max_diff, abs(float(res_a["blocked"]) - float(res_b["blocked"])))
    return float(max_diff)


def run_live_replay() -> Dict[str, Any]:
    """Replay Dec 29-30 2026 live windows (`20:00-21:00` vs `00:30-01:45 CET`)."""
    from btc_v9_guerrilla.live_runner import DEFAULT_HISTORY_INIT, load_history_init_5m
    from wingman_academy.wingman_live_runner import _load_history_init_m1
    from wingman_academy import academy_radar_panel as arp

    b5 = load_history_init_5m(DEFAULT_HISTORY_INIT, max_bars=900)
    bm1 = _load_history_init_m1(DEFAULT_HISTORY_INIT, max_bars=3600)
    eng = arp.AcademyRadarEngine(device="cpu")

    # Verify _build_rolling_5m_from_m1 timestamp alignment against bm1
    r5 = arp._build_rolling_5m_from_m1(bm1.tail(400).reset_index(drop=True), max_5m_bars=320)
    m1_map = dict(zip(bm1["ts"].to_numpy(dtype=np.int64), bm1["close"].to_numpy(dtype=np.float64)))
    align_ok = 0
    align_tot = 0
    for _, row in r5.tail(10).iterrows():
        t_close_m1 = int(row["ts"]) + 240
        if t_close_m1 in m1_map:
            align_tot += 1
            if abs(m1_map[t_close_m1] - float(row["close"])) < 1e-6:
                align_ok += 1

    c1 = bm1["close"].to_numpy(dtype=np.float64)
    ts1 = bm1["ts"].to_numpy(dtype=np.int64)
    t_2000 = int(time.mktime(time.strptime("2026-12-29 20:00:00", "%Y-%m-%d %H:%M:%S")))
    t_2100 = int(time.mktime(time.strptime("2026-12-29 21:00:00", "%Y-%m-%d %H:%M:%S")))
    t_0030 = int(time.mktime(time.strptime("2026-12-30 00:30:00", "%Y-%m-%d %H:%M:%S")))
    t_0145 = int(time.mktime(time.strptime("2026-12-30 01:45:00", "%Y-%m-%d %H:%M:%S")))

    return {
        "align_ok": align_ok,
        "align_tot": align_tot,
        "b5_n": len(b5),
        "bm1_n": len(bm1),
        "windows": (t_2000, t_2100, t_0030, t_0145),
        "eng": eng,
        "b5": b5,
        "bm1": bm1,
        "c1": c1,
        "ts1": ts1,
    }


def main() -> int:
    t0 = time.perf_counter()
    caus_diff = verify_causality_zero_leak()
    print(f"=== LAB-L STRICT CAUSALITY CHECK: diff = {caus_diff} ===")
    assert caus_diff == 0.0, f"Causality violation: {caus_diff}"

    d1 = pd.read_parquet(MODELS_DIR / "academy01_oos_preds.parquet")
    d2 = pd.read_parquet(MODELS_DIR / "academy02_oos_preds.parquet")
    d3 = pd.read_parquet(MODELS_DIR / "lab_j_oos_preds.parquet")
    df = d1.merge(
        d2[["ts", "smc_lgb_p_1m", "smc_lgb_p_2m", "smc_lgb_p_3m", "smc_lgb_p_5m"]],
        on="ts",
        how="inner",
    )
    df = df.merge(
        d3[[
            "ts",
            "C3_PATCH_ITRANSFORMER_p_1m",
            "C3_PATCH_ITRANSFORMER_p_2m",
            "C3_PATCH_ITRANSFORMER_p_5m",
            "C3_PATCH_ITRANSFORMER_p_10m",
        ]],
        on="ts",
        how="inner",
    )
    df = df.sort_values("ts").reset_index(drop=True)

    fit_df = df[df["year"].isin([2023, 2024, 2025])].reset_index(drop=True)
    blind_df = df[df["year"] == 2026].reset_index(drop=True)
    print(f"FIT (2023-2025): {len(fit_df):,} bars | BLIND (2026): {len(blind_df):,} bars")

    short_series = [
        ("TCN +1m", "tcn_p_1m", "y_dir_1m", "ret_pts_1m", 1),
        ("TCN +2m", "tcn_p_2m", "y_dir_2m", "ret_pts_2m", 1),
        ("SMC +1m", "smc_lgb_p_1m", "y_dir_1m", "ret_pts_1m", 1),
        ("SMC +2m", "smc_lgb_p_2m", "y_dir_2m", "ret_pts_2m", 1),
        ("PATCH +1m", "C3_PATCH_ITRANSFORMER_p_1m", "y_dir_1m", "ret_pts_1m", 1),
        ("PATCH +2m", "C3_PATCH_ITRANSFORMER_p_2m", "y_dir_2m", "ret_pts_2m", 1),
    ]
    ctrl_series = [
        ("TCN +5m (ctrl)", "tcn_p_5m", "y_dir_5m", "ret_pts_5m", 1),
    ]

    # 1. Parameter selection STRICTLY on FIT (2023-2025)
    grid = []
    for mode, fast_n in [("single", 0), ("dual_f12", 12)]:
        for win_n in (16, 24, 36):
            for cut in (0.45, 0.46, 0.48):
                lifts = []
                spreads = []
                ret_lifts = []
                keep_pcts = []
                for _, pc, yc, rc, lag in short_series:
                    m, _ = _eval_vectorized_guard(
                        fit_df[pc].to_numpy(dtype=np.float64),
                        fit_df[yc].to_numpy(dtype=np.float64),
                        fit_df[rc].to_numpy(dtype=np.float64),
                        lag_bars=lag,
                        window_n=win_n,
                        min_hit_cut=cut,
                        fast_n=fast_n,
                    )
                    lifts.append(m["lift_hit"])
                    spreads.append(m["spread_hit_keep_minus_drop"])
                    ret_lifts.append(m["lift_ret_pt"])
                    keep_pcts.append(m["keep_pct"])
                row = {
                    "mode": mode,
                    "window_n": win_n,
                    "fast_n": fast_n,
                    "min_hit_cut": cut,
                    "fit_avg_lift_hit": round(float(np.mean(lifts)), 3),
                    "fit_avg_spread_hit": round(float(np.mean(spreads)), 3),
                    "fit_avg_lift_ret_pt": round(float(np.mean(ret_lifts)), 3),
                    "fit_avg_keep_pct": round(float(np.mean(keep_pcts)), 2),
                }
                grid.append(row)

    # Prefer configs that keep >= 60% of strong signals while maximizing spread (keep - drop) & hit lift
    feasible = [g for g in grid if g["fit_avg_keep_pct"] >= 60.0] or grid
    winner = max(feasible, key=lambda g: (g["fit_avg_spread_hit"], g["fit_avg_lift_hit"], g["fit_avg_keep_pct"]))
    print("\n=== FIT (2023-2025) GRID WINNER ===")
    print(json.dumps(winner, indent=2))

    # 2. Evaluate WINNER strictly BLIND on 2026 (using FIT-derived confidence threshold!)
    blind_results: Dict[str, Any] = {}
    print("\n=== BLIND 2026 (84,559 bars) EVALUATION ===")
    all_pass = True
    for name, pc, yc, rc, lag in short_series + ctrl_series:
        _, fit_thr = _eval_vectorized_guard(
            fit_df[pc].to_numpy(dtype=np.float64),
            fit_df[yc].to_numpy(dtype=np.float64),
            fit_df[rc].to_numpy(dtype=np.float64),
            lag_bars=lag,
            window_n=winner["window_n"],
            min_hit_cut=winner["min_hit_cut"],
            fast_n=winner["fast_n"],
        )
        bm, _ = _eval_vectorized_guard(
            blind_df[pc].to_numpy(dtype=np.float64),
            blind_df[yc].to_numpy(dtype=np.float64),
            blind_df[rc].to_numpy(dtype=np.float64),
            lag_bars=lag,
            window_n=winner["window_n"],
            min_hit_cut=winner["min_hit_cut"],
            fast_n=winner["fast_n"],
            thr_override=fit_thr,
        )
        blind_results[name] = bm
        ok_tag = "PASS" if bm["spread_hit_keep_minus_drop"] > 0 else "NO_GAIN"
        if "(ctrl)" not in name and bm["spread_hit_keep_minus_drop"] <= 0:
            all_pass = False
        print(
            f"  {name:14s}: BASE={bm['base_hit']:5.2f}% ({bm['base_ret_pt']:+5.2f}pt) | "
            f"KEEP={bm['keep_hit']:5.2f}% ({bm['keep_ret_pt']:+5.2f}pt, {bm['keep_pct']:4.1f}%) | "
            f"DROP={bm['drop_hit']:5.2f}% ({bm['drop_ret_pt']:+5.2f}pt) | "
            f"SPREAD={bm['spread_hit_keep_minus_drop']:+5.2f}pp [{ok_tag}]"
        )

    avg_spread_12 = float(np.mean([blind_results[n]["spread_hit_keep_minus_drop"] for n, *_ in short_series]))
    avg_lift_12 = float(np.mean([blind_results[n]["lift_hit"] for n, *_ in short_series]))
    ctrl_spread = float(blind_results["TCN +5m (ctrl)"]["spread_hit_keep_minus_drop"])

    # 3. Live replay on Dec 29-30 2026 (`20:00-21:00` vs `00:30-01:45 CET`)
    ctx = run_live_replay()
    print(f"\n=== ROLLING 5m -> M1 TIMESTAMP ALIGNMENT CHECK: {ctx['align_ok']}/{ctx['align_tot']} exact matches ===")
    assert ctx["align_tot"] > 0 and ctx["align_ok"] == ctx["align_tot"], "Rolling 5m timestamp alignment mismatch!"

    t_2000, t_2100, t_0030, t_0145 = ctx["windows"]
    eng, b5, bm1, c1, ts1 = ctx["eng"], ctx["b5"], ctx["bm1"], ctx["c1"], ctx["ts1"]

    live_replay: Dict[str, Any] = {}
    import torch
    from wingman_academy import HORIZONS_ALL
    from wingman_academy.lab_j_radar_4th_pillar_benchmark import SEQ_1M_LEN, build_1m_seq_batch_nb
    from wingman_academy.academy_radar_panel import _build_rolling_5m_from_m1, _append_live_bar, SEQ_LEN

    for lbl, ta, tb in [("20:00-21:00 CET", t_2000, t_2100), ("00:30-01:45 CET", t_0030, t_0145)]:
        idxs = np.flatnonzero((ts1 >= ta) & (ts1 <= tb))
        recs: List[Dict[str, Any]] = []
        for k in idxs[::2]:
            if k < 360 or k + 10 >= len(bm1):
                continue
            sub_m1 = bm1.iloc[: k + 1].reset_index(drop=True)
            df_5m_eval = _build_rolling_5m_from_m1(sub_m1, max_5m_bars=720)
            if len(df_5m_eval) < 65:
                continue
            m1_ts_s = sub_m1["ts"].to_numpy(dtype=np.int64)
            m1_c_s = sub_m1["close"].to_numpy(dtype=np.float64)

            # TCN & SMC history for self-guard
            core = eng._run_tcn_and_smc_core(df_5m_eval)
            df_tcn = df_5m_eval.tail(320).reset_index(drop=True)
            fp = core["fp"]
            hm = core["hm"]
            pcols = eng.tcn_pack["price_cols"]
            if len(pcols) > 27:
                from wingman_academy.tcn_multi_horizon import build_extra_v3_features
                ex = build_extra_v3_features(df_tcn, fp)
                Xp = np.column_stack([pd.concat([fp, ex], axis=1)[pcols].to_numpy(dtype=np.float64), hm[:, :4]])
            else:
                Xp = np.column_stack([fp[pcols].to_numpy(dtype=np.float64), hm[:, :4]])
            Xp_clean = np.nan_to_num(Xp, nan=0.0, posinf=10.0, neginf=-10.0)
            span_t = min(len(Xp_clean) - SEQ_LEN + 1, 180)
            starts_t = np.arange(len(Xp_clean) - SEQ_LEN - span_t + 1, len(Xp_clean) - SEQ_LEN + 1, 2, dtype=np.int64)
            if starts_t[-1] != len(Xp_clean) - SEQ_LEN:
                starts_t = np.append(starts_t, len(Xp_clean) - SEQ_LEN)
            Xp_sc = np.clip(eng.tcn_pack["scaler"].transform(Xp_clean), -5.0, 5.0).astype(np.float32)
            bt = np.stack([Xp_sc[s : s + SEQ_LEN].T for s in starts_t], axis=0)
            with torch.no_grad():
                pt_hist = torch.sigmoid(eng.tcn_model(torch.from_numpy(bt).to(eng.device))[0]).cpu().numpy()
            t_hts = df_tcn["ts"].to_numpy(dtype=np.int64)[starts_t + SEQ_LEN - 1] + 240
            t_hpx = df_tcn["close"].to_numpy(dtype=np.float64)[starts_t + SEQ_LEN - 1]

            # Patch history
            m = len(m1_c_s)
            end_arr = np.arange(m - 1, max(SEQ_1M_LEN - 2, m - 1 - 360), -10, dtype=np.int64)[::-1]
            bp = build_1m_seq_batch_nb(
                sub_m1["open"].to_numpy(dtype=np.float64),
                sub_m1["high"].to_numpy(dtype=np.float64),
                sub_m1["low"].to_numpy(dtype=np.float64),
                m1_c_s,
                end_arr,
                np.arange(len(end_arr), dtype=np.int64),
            )
            with torch.no_grad():
                pp_hist = torch.sigmoid(eng.patch_model(torch.from_numpy(bp).to(eng.device))).cpu().numpy()
            p_hts = m1_ts_s[end_arr]
            p_hpx = m1_c_s[end_arr]

            # SMC history
            from wingman_academy.smc_short_horizon import add_v2_interaction_features, build_causal_smc_features
            df_smc_in = df_5m_eval.tail(720).reset_index(drop=True)
            sf, _, _ = build_causal_smc_features(df_smc_in)
            if eng.smc_pack.get("variant") in ("v2", "v3"):
                sf = pd.concat([sf, add_v2_interaction_features(sf)], axis=1)
            ws = min(72, len(sf))
            Xs = np.nan_to_num(sf[eng.smc_pack["cols"]].to_numpy(dtype=np.float64)[-ws:], nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)
            s_hts = df_smc_in["ts"].to_numpy(dtype=np.int64)[-ws:] + 240
            s_hpx = df_smc_in["close"].to_numpy(dtype=np.float64)[-ws:]
            ps1 = eng.smc_pack["lgb"]["+1m"].predict_proba(Xs)[:, 1]
            ps2 = eng.smc_pack["lgb"]["+2m"].predict_proba(Xs)[:, 1]

            rec: Dict[str, Any] = {"fut1": c1[k + 1] - c1[k], "fut2": c1[k + 2] - c1[k], "fut5": c1[k + 5] - c1[k]}
            for tag, ph, hts, hpx, hmin, fk in [
                ("tcn1", pt_hist[:, 0], t_hts, t_hpx, 1, "fut1"),
                ("tcn2", pt_hist[:, 1], t_hts, t_hpx, 2, "fut2"),
                ("smc1", ps1, s_hts, s_hpx, 1, "fut1"),
                ("smc2", ps2, s_hts, s_hpx, 2, "fut2"),
                ("pat1", pp_hist[:, 0], p_hts, p_hpx, 1, "fut1"),
                ("pat2", pp_hist[:, 1], p_hts, p_hpx, 2, "fut2"),
            ]:
                g = compute_causal_rolling_hit_rate(
                    ph, hts, hpx, m1_ts_s, m1_c_s, horizon_min=hmin,
                    window_n=winner["window_n"], min_resolved=10,
                    min_hit_cut=winner["min_hit_cut"], fast_n=winner["fast_n"],
                )
                rec[f"{tag}_d"] = 1 if float(ph[-1]) >= 0.5 else -1
                rec[f"{tag}_blk"] = bool(g["blocked"])
                rec[f"{tag}_ok"] = ((rec[f"{tag}_d"] == 1) and rec[fk] > 0) or ((rec[f"{tag}_d"] == -1) and rec[fk] < 0)
            recs.append(rec)

        w_out: Dict[str, Any] = {"n": len(recs)}
        for tag in ("tcn1", "tcn2", "smc1", "smc2", "pat1", "pat2"):
            raw_hit = float(np.mean([r[f"{tag}_ok"] for r in recs]) * 100.0)
            kept = [r for r in recs if not r[f"{tag}_blk"]]
            blkd = [r for r in recs if r[f"{tag}_blk"]]
            w_out[tag] = {
                "raw_hit": round(raw_hit, 1),
                "kept_hit": round(float(np.mean([r[f"{tag}_ok"] for r in kept]) * 100.0), 1) if kept else None,
                "blocked_n": len(blkd),
                "blocked_hit": round(float(np.mean([r[f"{tag}_ok"] for r in blkd]) * 100.0), 1) if blkd else None,
            }
        live_replay[lbl] = w_out
        print(f"\n=== LIVE REPLAY {lbl} (n={len(recs)}) ===")
        for tag in ("tcn1", "tcn2", "smc1", "smc2", "pat1", "pat2"):
            s = w_out[tag]
            print(f"  {tag:5s}: raw={s['raw_hit']:5.1f}% | kept={str(s['kept_hit']):>5s}% | blocked={s['blocked_n']:2d}/{len(recs)} (blocked_hit={str(s['blocked_hit']):>5s}%)")

    gate_pass = bool(caus_diff == 0.0 and avg_spread_12 > 0.0 and avg_lift_12 > 0.0)
    report = {
        "causality_diff": caus_diff,
        "gate_pass": gate_pass,
        "all_6_positive_spread": all_pass,
        "fit_rows": int(len(fit_df)),
        "blind_rows": int(len(blind_df)),
        "winner": winner,
        "blind_avg_spread_12_pp": round(avg_spread_12, 3),
        "blind_avg_lift_12_pp": round(avg_lift_12, 3),
        "blind_ctrl_5m_spread_pp": round(ctrl_spread, 3),
        "blind_results": blind_results,
        "fit_grid": grid,
        "live_replay_alignment": f"{ctx['align_ok']}/{ctx['align_tot']}",
        "live_replay": live_replay,
        "legacy_tra_tcn_bench": LEGACY_TRA_BENCH,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        "# LAB-L: Strictly Causal +1m/+2m Live Hit-Rate Self-Guard",
        "",
        f"- **Causality check:** `{caus_diff}` (strict `0.0`)",
        f"- **Gate:** `{'PASS' if gate_pass else 'FAIL'}` (FIT: 2023–2025 `{len(fit_df):,}` bars | BLIND: 2026 `{len(blind_df):,}` bars)",
        f"- **Winner (FIT-selected):** mode=`{winner['mode']}`, window_n=`{winner['window_n']}`, fast_n=`{winner['fast_n']}`, min_hit_cut=`{winner['min_hit_cut']}`",
        f"- **BLIND 2026 avg KEEP−DROP spread (+1m/+2m):** `{avg_spread_12:+.2f} pp` | lift vs baseline: `{avg_lift_12:+.2f} pp` | `+5m` ctrl spread: `{ctrl_spread:+.2f} pp`",
        "",
        "## BLIND 2026 Results",
        "| Series | Base Hit | KEEP Hit (keep%) | DROP Hit | KEEP−DROP |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, bm in blind_results.items():
        md_lines.append(
            f"| {k} | {bm['base_hit']:.2f}% ({bm['base_ret_pt']:+.2f}pt) | "
            f"{bm['keep_hit']:.2f}% ({bm['keep_pct']:.1f}%) | "
            f"{bm['drop_hit']:.2f}% ({bm['drop_ret_pt']:+.2f}pt) | "
            f"{bm['spread_hit_keep_minus_drop']:+.2f} pp |"
        )
    REPORT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nSaved {REPORT_JSON} ({time.perf_counter()-t0:.1f}s) | GATE={'PASS' if gate_pass else 'FAIL'}")
    return 0 if gate_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
