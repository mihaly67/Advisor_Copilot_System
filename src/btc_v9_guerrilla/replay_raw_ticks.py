#!/usr/bin/env python3
"""
replay_raw_ticks.py — Zero-Leakage Real IC Markets Raw Tick CSV Replay for BTCUSD v9 5m.

Streams raw IC Markets MT5 tick CSVs in bounded memory chunks (`chunksize=2_000_000`)
into exact 1-second pessimistic envelopes (`bid_last/min/max`, `ask_last/min/max`, `n_ticks`)
and evaluates the v9 5m Guerrilla recipe with full TICKET-03 hard guards:
  - Spread cap (`max_spread_usd=12.0`) blocking entries AND support add-ons
  - Daily UTC realized loss cap (`daily_loss_limit_usd=-35.0`)
  - HMM v2.1 shock gate blocking entries AND support add-ons
  - Pessimistic intra-second SL checked strictly BEFORE TP
  - Hard 20-minute timeout + >60s gap force-exit

Benchmarks:
  1. 870 MB Blind November Exam (`2026-11-02 .. 2026-11-12`):
     scored by frozen `v9_guerrilla_5m_bundle.pkl` (trained <= 2026-10-30).
  2. 8.2 GB Blind 7.5-Month 2026 Replay (`2026-04-01 .. 2026-11-12`):
     scored by a STRICTLY PRE-2026 bundle (trained < 2026-01-01 - 3d embargo).
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from numba import njit

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v8_rl.alpha_lab.stage1_timeframe_physics import LOT_SIZE, load_tf_df
from btc_v8_rl.alpha_lab.stage3_guerrilla_scalp_audit import load_m1_arrays
from btc_v9_guerrilla import BAR_SEC, DEFAULT_BUNDLE_PATH, EMBARGO_SEC, MODELS_DIR
from btc_v9_guerrilla.bundle import Guerrilla5mBundle, fit_v9_bundle
from btc_v9_guerrilla.eval_ticket01 import compute_usd_risk_metrics
from btc_v9_guerrilla.features import resample_1s_to_5m_bars

RAW_DIR = Path("/data/dev/LGB_copilot_system/RAW_CSV/BTCUSD")
TRAIN_RAW_CSV = RAW_DIR / "BTCUSD_training_tick_20260105_20261030.csv"
EXAM_RAW_CSV = RAW_DIR / "BTCUSD_exam_tick_20261102_20261113.csv"
REPORT_PATH = MODELS_DIR / "raw_tick_replay_report.json"


# ---------------------------------------------------------------------------
# Streaming Chunked Raw Tick CSV -> 1s Pessimistic Envelope
# ---------------------------------------------------------------------------
def _merge_1s_dicts(parts: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    if not parts:
        return {
            "ts": np.zeros(0, dtype=np.int64),
            "bid_last": np.zeros(0, dtype=np.float64),
            "ask_last": np.zeros(0, dtype=np.float64),
            "bid_min": np.zeros(0, dtype=np.float64),
            "bid_max": np.zeros(0, dtype=np.float64),
            "ask_min": np.zeros(0, dtype=np.float64),
            "ask_max": np.zeros(0, dtype=np.float64),
            "n_ticks": np.zeros(0, dtype=np.int32),
        }

    ts = np.concatenate([p["ts"] for p in parts])
    bl = np.concatenate([p["bid_last"] for p in parts])
    al = np.concatenate([p["ask_last"] for p in parts])
    bn = np.concatenate([p["bid_min"] for p in parts])
    bx = np.concatenate([p["bid_max"] for p in parts])
    an = np.concatenate([p["ask_min"] for p in parts])
    ax = np.concatenate([p["ask_max"] for p in parts])
    nt = np.concatenate([p["n_ticks"] for p in parts])

    if len(ts) <= 1 or np.all(ts[:-1] < ts[1:]):
        return {
            "ts": ts, "bid_last": bl, "ask_last": al,
            "bid_min": bn, "bid_max": bx, "ask_min": an, "ask_max": ax,
            "n_ticks": nt,
        }

    order = np.argsort(ts, kind="mergesort")
    ts = ts[order]
    bl, al = bl[order], al[order]
    bn, bx = bn[order], bx[order]
    an, ax = an[order], ax[order]
    nt = nt[order]

    # Merge duplicate boundary seconds cleanly
    changes = np.flatnonzero(np.diff(ts) != 0) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [len(ts)]))
    return {
        "ts": ts[starts],
        "bid_last": bl[ends - 1],
        "ask_last": al[ends - 1],
        "bid_min": np.minimum.reduceat(bn, starts),
        "bid_max": np.maximum.reduceat(bx, starts),
        "ask_min": np.minimum.reduceat(an, starts),
        "ask_max": np.maximum.reduceat(ax, starts),
        "n_ticks": np.add.reduceat(nt.astype(np.int64), starts).astype(np.int32),
    }


def stream_raw_tick_csv_to_1s(
    csv_paths: Sequence[Path],
    chunksize: int = 2_000_000,
    label: str = "RAW",
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    t0 = time.time()
    parts: List[Dict[str, np.ndarray]] = []
    raw_ticks = 0
    bad_ticks = 0
    chunk_idx = 0

    for p in csv_paths:
        p = Path(p)
        print(f"[STREAM {label}] Reading {p.name} ({p.stat().st_size / 1e6:.1f} MB)...", flush=True)
        for chunk in pd.read_csv(
            p,
            usecols=["Timestamp", "Bid", "Ask"],
            chunksize=chunksize,
            dtype={"Timestamp": "object", "Bid": "float64", "Ask": "float64"},
        ):
            chunk_idx += 1
            n_ch = len(chunk)
            raw_ticks += n_ch
            ts_str = chunk["Timestamp"]
            dt = pd.to_datetime(ts_str, format="%Y.%m.%d %H:%M:%S.%f", utc=True, errors="coerce")
            if dt.isna().any():
                m_na = dt.isna()
                dt_fb = pd.to_datetime(ts_str[m_na], format="%Y.%m.%d %H:%M:%S", utc=True, errors="coerce")
                dt = dt.copy()
                dt.loc[m_na] = dt_fb

            bid = chunk["Bid"].to_numpy(dtype=np.float64)
            ask = chunk["Ask"].to_numpy(dtype=np.float64)
            ok = dt.notna().to_numpy() & np.isfinite(bid) & np.isfinite(ask) & (bid > 0.0) & (ask >= bid)
            bad_ticks += int(n_ch - ok.sum())
            if not np.any(ok):
                continue

            ts_s = dt.loc[ok].dt.as_unit("s").astype("int64").to_numpy()
            b_ok = bid[ok]
            a_ok = ask[ok]

            # Fast contiguous numpy grouping (sort only if out of order)
            if len(ts_s) > 1 and np.any(ts_s[:-1] > ts_s[1:]):
                ord_i = np.argsort(ts_s, kind="mergesort")
                ts_s = ts_s[ord_i]
                b_ok = b_ok[ord_i]
                a_ok = a_ok[ord_i]

            changes = np.flatnonzero(np.diff(ts_s) != 0) + 1
            starts = np.concatenate(([0], changes))
            ends = np.concatenate((changes, [len(ts_s)]))
            parts.append({
                "ts": ts_s[starts],
                "bid_last": b_ok[ends - 1],
                "ask_last": a_ok[ends - 1],
                "bid_min": np.minimum.reduceat(b_ok, starts),
                "bid_max": np.maximum.reduceat(b_ok, starts),
                "ask_min": np.minimum.reduceat(a_ok, starts),
                "ask_max": np.maximum.reduceat(a_ok, starts),
                "n_ticks": (ends - starts).astype(np.int32),
            })

            if chunk_idx % 5 == 0:
                print(
                    f"  [STREAM {label}] chunks={chunk_idx} raw_ticks={raw_ticks:,} "
                    f"elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

    merged = _merge_1s_dicts(parts)
    spd = merged["ask_last"] - merged["bid_last"]
    n_s = len(merged["ts"])
    meta = {
        "label": label,
        "raw_ticks": int(raw_ticks),
        "bad_ticks_filtered": int(bad_ticks),
        "n_1s_bars": int(n_s),
        "hours": round(float(n_s / 3600.0), 2),
        "start_utc": datetime.datetime.fromtimestamp(int(merged["ts"][0]), tz=datetime.timezone.utc).isoformat() if n_s else "",
        "end_utc": datetime.datetime.fromtimestamp(int(merged["ts"][-1]), tz=datetime.timezone.utc).isoformat() if n_s else "",
        "n_gaps_gt_60s": int(np.sum(np.diff(merged["ts"]) > 60)) if n_s > 1 else 0,
        "spread_median": round(float(np.median(spd)), 2) if n_s else 0.0,
        "spread_mean": round(float(np.mean(spd)), 2) if n_s else 0.0,
        "spread_p90": round(float(np.quantile(spd, 0.90)), 2) if n_s else 0.0,
        "spread_p99": round(float(np.quantile(spd, 0.99)), 2) if n_s else 0.0,
        "spread_max": round(float(np.max(spd)), 2) if n_s else 0.0,
        "pct_spread_gt_12": round(float(np.mean(spd > 12.0) * 100.0), 3) if n_s else 0.0,
        "load_sec": round(time.time() - t0, 2),
    }
    print(
        f"[STREAM {label} DONE] ticks={raw_ticks:,} -> 1s={n_s:,} ({meta['hours']}h) "
        f"| spd med=${meta['spread_median']} p90=${meta['spread_p90']} p99=${meta['spread_p99']} "
        f"max=${meta['spread_max']} (>{12}$: {meta['pct_spread_gt_12']}%) in {meta['load_sec']}s",
        flush=True,
    )
    return merged, meta


# ---------------------------------------------------------------------------
# Numba Pessimistic 1s Guarded Kernel (Real Intra-Second Bid/Ask Extremes)
# ---------------------------------------------------------------------------
@njit(cache=False)
def _sim_raw_tick_1s_guarded_kernel(
    s1_ts: np.ndarray,
    bid_last: np.ndarray,
    ask_last: np.ndarray,
    bid_min: np.ndarray,
    bid_max: np.ndarray,
    ask_min: np.ndarray,
    ask_max: np.ndarray,
    sig_close_ts: np.ndarray,
    ev_s1_start: np.ndarray,
    ev_side: np.ndarray,
    ev_atr: np.ndarray,
    ev_allowed: np.ndarray,
    bar_ts: np.ndarray,
    bar_shock: np.ndarray,
    max_hold_min: int,
    sl_mult: float,
    tp_mult: float,
    enable_support: bool,
    support_offset_atr: float,
    lot_size: float,
    extra_slip_per_side: float,
    max_spread_usd: float,
    daily_loss_limit_usd: float,
    max_gap_sec: int,
):
    n_ev = len(ev_s1_start)
    n_s1 = len(s1_ts)
    n_b = len(bar_ts)

    out_filled = np.zeros(n_ev, dtype=np.int8)
    out_net_ret = np.zeros(n_ev, dtype=np.float64)
    out_net_usd = np.zeros(n_ev, dtype=np.float64)
    out_net_pts = np.zeros(n_ev, dtype=np.float64)
    out_hold_min = np.zeros(n_ev, dtype=np.float64)
    out_reason = np.zeros(n_ev, dtype=np.int8)  # -1=SL, 1=TP, 0=TO, 3=GAP_EXIT
    out_support = np.zeros(n_ev, dtype=np.int8)
    out_exit_ts = np.zeros(n_ev, dtype=np.int64)
    out_entry_spread = np.zeros(n_ev, dtype=np.float64)
    out_skip_spread = 0
    out_skip_daily = 0

    next_free_ts = -1
    sh_ptr = 0
    cur_day = -1
    daily_pnl = 0.0

    for e in range(n_ev):
        if ev_allowed[e] == 0:
            continue
        c_ts = sig_close_ts[e]
        if c_ts < next_free_ts:
            continue
        i0 = ev_s1_start[e]
        if i0 >= n_s1:
            continue
        if s1_ts[i0] - c_ts > max_gap_sec:
            continue

        t0 = s1_ts[i0]
        day0 = t0 // 86400
        if day0 != cur_day:
            cur_day = day0
            daily_pnl = 0.0

        # Hard Guard 1: Daily UTC realized loss limit
        if daily_pnl <= daily_loss_limit_usd:
            out_skip_daily += 1
            continue

        # Hard Guard 2: Live spread cap
        spd0 = ask_last[i0] - bid_last[i0]
        if spd0 > max_spread_usd:
            out_skip_spread += 1
            continue

        side = ev_side[e]
        atr_e = ev_atr[e]
        if atr_e <= 0.0:
            continue

        out_filled[e] = 1
        out_entry_spread[e] = max(0.0, spd0)

        if side == 1:
            entry_p = ask_last[i0] + extra_slip_per_side
            sl_p = entry_p - sl_mult * atr_e
            tp_p = entry_p + tp_mult * atr_e
            sup_px = entry_p - support_offset_atr * atr_e
        else:
            entry_p = bid_last[i0] - extra_slip_per_side
            sl_p = entry_p + sl_mult * atr_e
            tp_p = entry_p - tp_mult * atr_e
            sup_px = entry_p + support_offset_atr * atr_e

        has_sup = False
        sup_entry_p = 0.0
        exit_ts = t0
        exit_p = (bid_last[i0] - extra_slip_per_side) if side == 1 else (ask_last[i0] + extra_slip_per_side)
        reason = 0
        hard_end_ts = t0 + max_hold_min * 60

        k = i0 + 1
        if k >= n_s1:
            exit_ts = t0
            reason = 3
        else:
            while k < n_s1:
                ts_prev = s1_ts[k - 1]
                ts_k = s1_ts[k]
                if ts_k - ts_prev > max_gap_sec:
                    exit_p = (bid_last[k - 1] - extra_slip_per_side) if side == 1 else (ask_last[k - 1] + extra_slip_per_side)
                    exit_ts = ts_prev
                    reason = 3
                    break

                # A. Pessimistic intra-second SL checked strictly BEFORE TP!
                hit_sl = False
                hit_tp = False
                if side == 1:
                    if bid_min[k] <= sl_p:
                        hit_sl = True
                        ref_x = sl_p if sl_p < bid_last[k] else bid_last[k]
                        exit_p = ref_x - extra_slip_per_side
                    elif bid_max[k] >= tp_p:
                        hit_tp = True
                        exit_p = tp_p - extra_slip_per_side
                else:
                    if ask_max[k] >= sl_p:
                        hit_sl = True
                        ref_x = sl_p if sl_p > ask_last[k] else ask_last[k]
                        exit_p = ref_x + extra_slip_per_side
                    elif ask_min[k] <= tp_p:
                        hit_tp = True
                        exit_p = tp_p + extra_slip_per_side

                if hit_sl or hit_tp or ts_k >= hard_end_ts:
                    if hit_sl:
                        reason = -1
                    elif hit_tp:
                        reason = 1
                    else:
                        exit_p = (bid_last[k] - extra_slip_per_side) if side == 1 else (ask_last[k] + extra_slip_per_side)
                        reason = 0
                    exit_ts = ts_k
                    break

                # B. Capped 1 protected support add-on (calm, spread <= cap, daily PnL OK)
                if enable_support and (not has_sup):
                    while sh_ptr + 1 < n_b and bar_ts[sh_ptr + 1] <= ts_k:
                        sh_ptr += 1
                    cur_shock = bar_shock[sh_ptr] if n_b > 0 else 0
                    spd_k = ask_last[k] - bid_last[k]
                    if cur_shock == 0 and spd_k <= max_spread_usd and daily_pnl > daily_loss_limit_usd:
                        if side == 1 and (ask_min[k] + extra_slip_per_side) <= sup_px:
                            has_sup = True
                            sup_entry_p = sup_px
                            out_support[e] = 1
                        elif side == -1 and (bid_max[k] - extra_slip_per_side) >= sup_px:
                            has_sup = True
                            sup_entry_p = sup_px
                            out_support[e] = 1

                if k == n_s1 - 1:
                    exit_p = (bid_last[k] - extra_slip_per_side) if side == 1 else (ask_last[k] + extra_slip_per_side)
                    exit_ts = ts_k
                    reason = 0
                    break
                k += 1

        leg1_pts = (exit_p - entry_p) if side == 1 else (entry_p - exit_p)
        tot_pts = leg1_pts
        tot_ret = leg1_pts / entry_p
        if has_sup:
            leg2_pts = (exit_p - sup_entry_p) if side == 1 else (sup_entry_p - exit_p)
            tot_pts += leg2_pts
            tot_ret += leg2_pts / sup_entry_p
        tot_usd = tot_pts * lot_size

        out_net_pts[e] = tot_pts
        out_net_usd[e] = tot_usd
        out_net_ret[e] = tot_ret
        out_hold_min[e] = max(0.0, float(exit_ts - t0) / 60.0)
        out_reason[e] = reason
        out_exit_ts[e] = exit_ts

        # Update daily realized PnL on exit UTC day
        ex_day = exit_ts // 86400
        if ex_day != cur_day:
            cur_day = ex_day
            daily_pnl = tot_usd
        else:
            daily_pnl += tot_usd

        next_free_ts = exit_ts + 1

    return (
        out_filled, out_net_ret, out_net_usd, out_net_pts,
        out_hold_min, out_reason, out_support, out_exit_ts,
        out_entry_spread, out_skip_spread, out_skip_daily,
    )


def eval_bundle_on_1s(
    bundle: Guerrilla5mBundle,
    s1: Dict[str, np.ndarray],
    *,
    enable_support: bool,
    extra_slip_per_side: float = 0.0,
    max_spread_usd: float = 12.0,
    daily_loss_limit_usd: float = -35.0,
    min_warmup_bars: int = 40,
    scored_cache: Dict[str, np.ndarray] | None = None,
) -> Dict[str, Any]:
    s1_ts = s1["ts"]
    if scored_cache is None:
        mid = 0.5 * (s1["bid_last"] + s1["ask_last"])
        df_5m = resample_1s_to_5m_bars(s1_ts.astype(np.float64), mid, bar_sec=BAR_SEC, drop_incomplete_last=True)
        sc = bundle.score_bars(df_5m, min_warmup_bars=min_warmup_bars)
    else:
        sc = scored_cache

    sig = sc["signal_side"]
    ev_idx = np.flatnonzero(sig != 0)
    sig_close_ts = sc["sig_close_ts"][ev_idx]
    ev_s1_start = np.searchsorted(s1_ts, sig_close_ts, side="right").astype(np.int64)
    ev_side = sig[ev_idx].astype(np.int8)
    ev_atr = sc["atr"][ev_idx]
    ev_allowed = sc["allowed"][ev_idx].astype(np.int8)
    bar_shock = sc["is_shock"].astype(np.int8)

    res = _sim_raw_tick_1s_guarded_kernel(
        s1_ts, s1["bid_last"], s1["ask_last"],
        s1["bid_min"], s1["bid_max"], s1["ask_min"], s1["ask_max"],
        sig_close_ts, ev_s1_start, ev_side, ev_atr, ev_allowed,
        sc["ts"], bar_shock,
        20, 1.5, 2.0,
        bool(enable_support), 0.75,
        LOT_SIZE, float(extra_slip_per_side),
        float(max_spread_usd), float(daily_loss_limit_usd), 60,
    )
    filled, nret, nusd, npts, hmin, rsn, sup, ets, espd, skip_spd, skip_day = res
    mf = filled == 1
    nt = int(mf.sum())
    risk = compute_usd_risk_metrics(nusd, ets, filled)
    if nt == 0:
        return {
            "trades": 0, "wr_pct": 0.0, "pf": 0.0, "pnl_usd": 0.0, "avg_pts": 0.0,
            "avg_hold_m": 0.0, "support_fills": 0, "sl_hits": 0, "tp_hits": 0,
            "timeouts": 0, "gap_exits": 0, "skip_spread": int(skip_spd), "skip_daily": int(skip_day),
            "entry_spread_mean": 0.0, "entry_spread_p90": 0.0, "by_month": {}, "risk": risk,
        }
    uu = nusd[mf]
    pp = npts[mf]
    hm = hmin[mf]
    rs = rsn[mf]
    sp = espd[mf]
    wins = uu > 0.0
    gw = float(uu[wins].sum())
    gl = float(np.abs(uu[~wins]).sum())
    pf = (gw / gl) if gl > 1e-12 else (9.99 if gw > 0 else 0.0)

    # Monthly breakdown
    m_keys = pd.to_datetime(ets[mf], unit="s", utc=True).strftime("%Y-%m")
    by_month: Dict[str, Dict[str, Any]] = {}
    for mk in sorted(m_keys.unique()):
        mm = m_keys == mk
        mu = uu[mm]
        mw = mu > 0.0
        mgw = float(mu[mw].sum())
        mgl = float(np.abs(mu[~mw]).sum())
        by_month[str(mk)] = {
            "trades": int(mm.sum()),
            "wr_pct": round(float(mw.mean() * 100.0), 1),
            "pf": round((mgw / mgl) if mgl > 1e-12 else (9.99 if mgw > 0 else 0.0), 3),
            "pnl_usd": round(float(mu.sum()), 2),
        }

    return {
        "trades": nt,
        "wr_pct": round(float(wins.mean() * 100.0), 1),
        "pf": round(pf, 3),
        "pnl_usd": round(float(uu.sum()), 2),
        "avg_pts": round(float(pp.mean()), 2),
        "avg_hold_m": round(float(hm.mean()), 1),
        "support_fills": int(sup[mf].sum()),
        "sl_hits": int((rs == -1).sum()),
        "tp_hits": int((rs == 1).sum()),
        "timeouts": int((rs == 0).sum()),
        "gap_exits": int((rs == 3).sum()),
        "skip_spread": int(skip_spd),
        "skip_daily": int(skip_day),
        "entry_spread_mean": round(float(sp.mean()), 2),
        "entry_spread_p90": round(float(np.quantile(sp, 0.90)), 2),
        "by_month": by_month,
        "risk": risk,
    }


def _run_self_test() -> None:
    # 1. Verify spread cap skips entry when ask-bid > 12.0
    ts = np.array([100, 101, 102, 103], dtype=np.int64)
    bl = np.array([50000.0, 50000.0, 50000.0, 50000.0])
    al = np.array([50020.0, 50005.0, 50005.0, 50005.0])  # tick 0 spread = $20!
    r_sp = _sim_raw_tick_1s_guarded_kernel(
        ts, bl, al, bl, bl, al, al,
        np.array([99], dtype=np.int64), np.array([0], dtype=np.int64),
        np.array([1], dtype=np.int8), np.array([100.0]), np.array([1], dtype=np.int8),
        np.array([0], dtype=np.int64), np.array([0], dtype=np.int8),
        20, 1.5, 2.0, True, 0.75, 0.01, 0.0, 12.0, -35.0, 60,
    )
    assert int(r_sp[0][0]) == 0 and int(r_sp[9]) == 1, "Spread cap must skip $20 entry"

    # 2. Verify intra-second pessimistic SL strictly BEFORE TP
    al2 = np.array([50005.0, 50005.0, 50005.0, 50005.0])
    bn2 = np.array([50000.0, 49800.0, 50000.0, 50000.0])  # touches SL=49855
    bx2 = np.array([50000.0, 50300.0, 50000.0, 50000.0])  # AND touches TP=50205 same sec!
    r_sl = _sim_raw_tick_1s_guarded_kernel(
        ts, bl, al2, bn2, bx2, al2, al2,
        np.array([99], dtype=np.int64), np.array([0], dtype=np.int64),
        np.array([1], dtype=np.int8), np.array([100.0]), np.array([1], dtype=np.int8),
        np.array([0], dtype=np.int64), np.array([0], dtype=np.int8),
        20, 1.5, 2.0, False, 0.75, 0.01, 0.0, 12.0, -35.0, 60,
    )
    assert int(r_sl[5][0]) == -1, f"Ambiguous 1s bar must hit SL (-1), got {r_sl[5][0]}"

    # 3. Verify daily UTC loss limit stops 2nd trade on same day
    r_day = _sim_raw_tick_1s_guarded_kernel(
        np.array([100, 101, 102, 200, 201, 202], dtype=np.int64),
        np.array([50000.0, 45000.0, 45000.0, 50000.0, 50000.0, 50000.0]),
        np.array([50005.0, 45005.0, 45005.0, 50005.0, 50005.0, 50005.0]),
        np.array([50000.0, 45000.0, 45000.0, 50000.0, 50000.0, 50000.0]),
        np.array([50000.0, 45000.0, 45000.0, 50000.0, 50000.0, 50000.0]),
        np.array([50005.0, 45005.0, 45005.0, 50005.0, 50005.0, 50005.0]),
        np.array([50005.0, 45005.0, 45005.0, 50005.0, 50005.0, 50005.0]),
        np.array([99, 199], dtype=np.int64), np.array([0, 3], dtype=np.int64),
        np.array([1, 1], dtype=np.int8), np.array([100.0, 100.0]), np.array([1, 1], dtype=np.int8),
        np.array([0], dtype=np.int64), np.array([0], dtype=np.int8),
        20, 1.5, 2.0, False, 0.75, 0.01, 0.0, 12.0, -35.0, 60,
    )
    assert int(r_day[0][0]) == 1 and int(r_day[0][1]) == 0 and int(r_day[10]) == 1, "Daily loss cap must skip 2nd trade"
    print("PASS raw_tick_replay self-test (spread cap, intra-sec SL-before-TP, daily loss limit)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-leakage real IC Markets raw tick replay for v9 5m")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        _run_self_test()
        return

    t0_all = time.time()
    print("=" * 90)
    print("REAL IC MARKETS RAW TICK REPLAY — v9 GERILLA 5m (ZERO LEAKAGE)")
    print("=" * 90, flush=True)

    # ------------------------------------------------------------------
    # Benchmark 1: 870 MB Blind November Exam (2026-11-02 .. 2026-11-12)
    # ------------------------------------------------------------------
    exam_1s, exam_meta = stream_raw_tick_csv_to_1s([EXAM_RAW_CSV], chunksize=2_000_000, label="EXAM_NOV_870MB")
    frozen = Guerrilla5mBundle.load(DEFAULT_BUNDLE_PATH)
    exam_mid = 0.5 * (exam_1s["bid_last"] + exam_1s["ask_last"])
    exam_5m = resample_1s_to_5m_bars(exam_1s["ts"].astype(np.float64), exam_mid, bar_sec=BAR_SEC, drop_incomplete_last=True)
    exam_sc = frozen.score_bars(exam_5m, min_warmup_bars=40)

    print("\n--- BENCHMARK 1: Blind Nov 2026 Exam (870 MB, frozen <= 2026-10-30 bundle) ---", flush=True)
    b1: Dict[str, Any] = {"meta": exam_meta, "bars_5m": int(len(exam_5m)), "runs": {}}
    for tag, sup, slip, mspd, dlim in (
        ("T2_guarded_slip0", False, 0.0, 12.0, -35.0),
        ("T6_guarded_slip0", True, 0.0, 12.0, -35.0),
        ("T6_guarded_slip1", True, 1.0, 12.0, -35.0),
        ("T6_ungated_slip0", True, 0.0, 1e9, -1e9),
    ):
        r = eval_bundle_on_1s(
            frozen, exam_1s, enable_support=sup, extra_slip_per_side=slip,
            max_spread_usd=mspd, daily_loss_limit_usd=dlim, scored_cache=exam_sc,
        )
        b1["runs"][tag] = r
        print(
            f"  {tag:18s} | tr={r['trades']:4d} WR={r['wr_pct']:4.1f}% PF={r['pf']:.3f} "
            f"usd=${r['pnl_usd']:+7.2f} DD=${r['risk']['max_dd_usd']:6.2f} hold={r['avg_hold_m']:4.1f}m "
            f"sup={r['support_fills']:3d} skipSpd={r['skip_spread']} skipDay={r['skip_daily']} spd=${r['entry_spread_mean']:.2f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Benchmark 2: 8.2 GB Blind 7.5-Month 2026 (Apr–Nov, STRICTLY PRE-2026 bundle!)
    # ------------------------------------------------------------------
    print("\n--- BENCHMARK 2: Fitting STRICTLY PRE-2026 bundle (< 2026-01-01 - 3d embargo) ---", flush=True)
    df_5m = load_tf_df("5m")
    m1_ts, m1_o, m1_h, m1_l, m1_c = load_m1_arrays()
    cutoff_2026 = int(pd.Timestamp("2026-01-01T00:00:00Z").timestamp()) - EMBARGO_SEC
    pre26_bundle = fit_v9_bundle(
        df_5m, m1_ts, m1_o, m1_h, m1_l, m1_c,
        include_volume=False,
        train_end_ts=cutoff_2026,
        label_hold_min=20,
        metadata={"note": "strictly pre-2026 blind raw tick audit"},
    )
    print(
        f"[PRE-2026 BUNDLE] train_end={datetime.datetime.fromtimestamp(pre26_bundle.train_end_ts, tz=datetime.timezone.utc).isoformat()} "
        f"| thr={pre26_bundle.prob_threshold:.4f} | hmm_p90={pre26_bundle.hmm_p90:.4f}",
        flush=True,
    )

    train_1s, train_meta = stream_raw_tick_csv_to_1s([TRAIN_RAW_CSV], chunksize=2_000_000, label="TRAIN_RAW_7.3GB")
    full_1s = _merge_1s_dicts([train_1s, exam_1s])
    del train_1s, exam_1s

    full_mid = 0.5 * (full_1s["bid_last"] + full_1s["ask_last"])
    full_5m = resample_1s_to_5m_bars(full_1s["ts"].astype(np.float64), full_mid, bar_sec=BAR_SEC, drop_incomplete_last=True)
    full_sc = pre26_bundle.score_bars(full_5m, min_warmup_bars=40)

    print("\n--- BENCHMARK 2: Blind 2026 Apr–Nov (8.2 GB real IC Markets ticks, PRE-2026 bundle!) ---", flush=True)
    b2: Dict[str, Any] = {
        "train_raw_meta": train_meta,
        "exam_raw_meta": exam_meta,
        "total_1s_bars": int(len(full_1s["ts"])),
        "bars_5m": int(len(full_5m)),
        "pre2026_bundle_meta": pre26_bundle.to_meta_dict(),
        "runs": {},
    }
    for tag, sup, slip, mspd, dlim in (
        ("T2_guarded_slip0", False, 0.0, 12.0, -35.0),
        ("T6_guarded_slip0", True, 0.0, 12.0, -35.0),
        ("T6_guarded_slip1", True, 1.0, 12.0, -35.0),
        ("T6_ungated_slip0", True, 0.0, 1e9, -1e9),
    ):
        r = eval_bundle_on_1s(
            pre26_bundle, full_1s, enable_support=sup, extra_slip_per_side=slip,
            max_spread_usd=mspd, daily_loss_limit_usd=dlim, scored_cache=full_sc,
        )
        b2["runs"][tag] = r
        print(
            f"  {tag:18s} | tr={r['trades']:4d} WR={r['wr_pct']:4.1f}% PF={r['pf']:.3f} "
            f"usd=${r['pnl_usd']:+7.2f} DD=${r['risk']['max_dd_usd']:6.2f} hold={r['avg_hold_m']:4.1f}m "
            f"sup={r['support_fills']:3d} skipSpd={r['skip_spread']} skipDay={r['skip_daily']} spd=${r['entry_spread_mean']:.2f} "
            f"worstDay=${r['risk']['worst_day_usd']:+6.2f} worstWk=${r['risk']['worst_week_usd']:+6.2f}",
            flush=True,
        )

    print("\n  [MONTHLY BREAKDOWN — T6_guarded_slip0 (PRE-2026 BLIND)]", flush=True)
    for mk, mv in b2["runs"]["T6_guarded_slip0"]["by_month"].items():
        print(f"    {mk}: tr={mv['trades']:3d} WR={mv['wr_pct']:4.1f}% PF={mv['pf']:.3f} usd=${mv['pnl_usd']:+7.2f}", flush=True)

    report = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "benchmark1_blind_nov_exam_870mb": b1,
        "benchmark2_blind_2026_apr_nov_8_2gb": b2,
        "elapsed_sec": round(time.time() - t0_all, 2),
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[DONE] Saved report to {REPORT_PATH} ({report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
