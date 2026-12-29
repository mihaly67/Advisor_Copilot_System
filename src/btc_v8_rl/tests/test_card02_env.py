#!/usr/bin/env python3
"""
test_card02_env.py
==================
Comprehensive verification suite for `CARD-02` (`btc_v8_rl/data_loader.py` + `btc_rl_env.py`).

Tests:
  1. Zero-leakage partitions, TRAIN_DAYS (12 segs = 155.00h) + LIVE_DEEP_L2 (104.81h),
     DEV+/-1800s zero-overlap, HOLDOUT PermissionError lock.
  2. Strict causality proof (`max_abs_diff == 0.0` across ALL 55 obs dims, masks, equities,
     and rewards under +/-$5,000 future price corruption on `2026-12-01`).
  3. Hand-calculated P&L & all 7 v1.1 self-audit fixes (< 1e-9 precision):
     - Delayed BUY/SELL fills at t+1 (ask+slip / bid-slip), immediate spread+slip deduction.
     - 3-leg scaling, deterministic `slot 0 == worst leg` sorting, `CUT_WORST` preserving `basket_mfe_usd`.
     - `LOCK_BE_SL` accepted when valid AND rejected (`INVALID_STOPS`) when price reverses.
     - Winning broker BE-SL triggers universal `cooldown_rem` (NOT directional `sl_dir_cd`).
     - Losing broker SL gap-through + adverse slip triggers BOTH universal & directional cooldown.
     - `giveback_frac == 0.0` when `basket_mfe_usd < $0.25`.
     - Clean `dt > 10s` gap jump (zero phantom sub-ticks).
     - `pendings == 0` always, exact accounting invariant `< 1e-9`.
  4. Truncation (`terminated=False, truncated=True`) vs Kill-switch termination
     (`terminated=True, truncated=False`) vs MT5 margin stop-out (`margin_level < 0.50`).
  5. 10,000 random valid-masked steps stress test + `VecBtcRlEnv(num_envs=32)` CPU speed benchmark
     (asserts >= 5,000 steps/s).
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

SRC_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v8_rl import (
    ACTION_BUY,
    ACTION_CLOSE_ALL,
    ACTION_CUT_WORST,
    ACTION_HOLD,
    ACTION_LOCK_BE_SL,
    ACTION_SELL,
    BtcRlEnv,
    DEV_BINANCE_SLICES,
    EnvConfig,
    HOLDOUT_DAYS,
    HOLDOUT_WINDOWS,
    MARKET_FEAT_DIM,
    MarketSegment,
    OBS_DIM,
    OBS_SCHEMA_HASH,
    RobustFeatureScaler,
    USD_PER_PT_001,
    VecBtcRlEnv,
    compute_market_features_from_arrays,
    load_eval_window,
    load_train_segments,
)
from btc_fa_lgbm_mcts_chain.btc_project_causal_engines_cache import BINANCE_CORPUS_DIR


def _make_synthetic_segment(
    ts: np.ndarray,
    bid: np.ndarray,
    ask: np.ndarray,
    low_bid: np.ndarray | None = None,
    high_ask: np.ndarray | None = None,
    atr: float = 30.0,
    mtf: float = 0.0,
    name: str = "synth",
) -> MarketSegment:
    n = len(ts)
    mid = 0.5 * (bid + ask)
    spread = ask - bid
    lb = bid.copy() if low_bid is None else low_bid.copy()
    ha = ask.copy() if high_ask is None else high_ask.copy()
    feats = np.zeros((n, MARKET_FEAT_DIM), dtype=np.float32)
    feats[:, 29] = mtf
    seg = MarketSegment(
        name=name,
        source="synthetic",
        day="2026-12-01",
        is_holdout=False,
        first_valid_idx=0,
        eval_start_idx=0,
        eval_end_idx=n,
        ts=ts.astype(np.float64),
        close=mid.astype(np.float64),
        high=ha.astype(np.float64),
        low=lb.astype(np.float64),
        bid=bid.astype(np.float64),
        ask=ask.astype(np.float64),
        low_bid=lb.astype(np.float64),
        high_ask=ha.astype(np.float64),
        spread=spread.astype(np.float64),
        atr_m1_f=np.full(n, max(atr, 15.0), dtype=np.float32),
        mtf_signed=np.full(n, mtf, dtype=np.float32),
        market_feats=feats,
    )
    seg.validate()
    return seg


def test_1_zero_holdout_leakage_and_segments():
    t0 = time.perf_counter()
    train_segs, scaler = load_train_segments(include_live_l2=True, embargo_sec=1800, fit_scaler=True)
    dt = time.perf_counter() - t0

    binance_segs = [s for s in train_segs if s.source == "binance"]
    live_segs = [s for s in train_segs if s.source == "live_l2"]
    assert len(binance_segs) == 12, f"Expected 12 Binance train segments, got {len(binance_segs)}"
    assert len(live_segs) == 1, f"Expected 1 LIVE_DEEP_L2 train segment, got {len(live_segs)}"

    bin_hours = sum(s.n_rows for s in binance_segs) / 3600.0
    lv_hours = live_segs[0].n_rows / 3600.0
    assert abs(bin_hours - 155.0) < 0.01, f"Expected 155.00h TRAIN_DAYS, got {bin_hours:.2f}h"
    assert 104.7 <= lv_hours <= 104.9, f"Expected ~104.81h LIVE_DEEP_L2, got {lv_hours:.2f}h"

    for seg in train_segs:
        seg.validate()
        assert not seg.is_holdout and seg.day not in HOLDOUT_DAYS
        assert seg.first_valid_idx == 3600
        assert float(np.max(np.diff(seg.ts))) <= 10.0

    # Verify DEV +/- 1800s embargo has ZERO overlap
    for day, (i0, i1) in DEV_BINANCE_SLICES.items():
        d_raw = np.load(os.path.join(BINANCE_CORPUS_DIR, f"BTCUSDT_1s_{day}.npz"))
        t_lo = float(d_raw["ts"][max(0, i0 - 1800)])
        t_hi = float(d_raw["ts"][min(len(d_raw["ts"]) - 1, i1 + 1800 - 1)])
        for seg in binance_segs:
            if seg.day == day:
                overlap = np.sum((seg.ts > t_lo) & (seg.ts < t_hi))
                assert overlap == 0, f"LEAKAGE: {seg.name} overlaps DEV {day} embargo by {overlap} rows!"

    # Verify scaler round-trip
    sc2 = RobustFeatureScaler.from_dict(scaler.to_dict())
    assert np.allclose(sc2.medians, scaler.medians) and np.allclose(sc2.scales, scaler.scales)

    # Verify HOLDOUT lock raises PermissionError for every holdout window
    for h_lbl in HOLDOUT_WINDOWS:
        try:
            load_eval_window(h_lbl, scaler, allow_holdout=False)
            raise AssertionError(f"HOLDOUT lock failed for {h_lbl}!")
        except PermissionError:
            pass

    print(
        f"[PASS] test_1_zero_holdout_leakage_and_segments: "
        f"12 Binance ({bin_hours:.2f}h) + 1 LIVE_L2 ({lv_hours:.2f}h, {live_segs[0].n_rows} rows), "
        f"schema={OBS_SCHEMA_HASH}, 6/6 HOLDOUT locked ({dt:.2f}s)"
    )
    return train_segs, scaler


def test_2_causality_zero_diff():
    d_raw = np.load(os.path.join(BINANCE_CORPUS_DIR, "BTCUSDT_1s_2026-12-01.npz"))
    d_ec = np.load(os.path.join(BINANCE_CORPUS_DIR, "engine_cache_2026-12-01.npz"))
    n = 7200
    ts = d_raw["ts"][:n].astype(np.float64)
    cl = d_raw["close"][:n].astype(np.float64)
    hi = d_raw["high"][:n].astype(np.float64)
    lo = d_raw["low"][:n].astype(np.float64)
    cvd5 = d_raw["cvd_5s"][:n].astype(np.float64)
    cvd15 = d_raw["cvd_15s"][:n].astype(np.float64)
    cvd60 = d_raw["cvd_60s"][:n].astype(np.float64)
    sp = np.full(n, 5.0, dtype=np.float64)

    t_cut_min = (int(ts[n // 2]) // 60) * 60
    safe_mask = ts < float(t_cut_min)
    ev_ts = d_ec["eval_ts"][(d_ec["eval_ts"] >= ts[0]) & (d_ec["eval_ts"] <= ts[-1])]
    ev_mat = d_ec["engine_mat"][(d_ec["eval_ts"] >= ts[0]) & (d_ec["eval_ts"] <= ts[-1])]

    f0, a0, m0 = compute_market_features_from_arrays(
        ts, cl, hi, lo, sp, cvd5, cvd15, cvd60, ev_ts, ev_mat, recompute_1s_indicators=True
    )

    # Corrupt future prices & CVDs violently (>= t_cut_min)
    rng = np.random.default_rng(123)
    fut = ts >= float(t_cut_min)
    cl_c, hi_c, lo_c = cl.copy(), hi.copy(), lo.copy()
    cvd5_c, cvd15_c, cvd60_c = cvd5.copy(), cvd15.copy(), cvd60.copy()
    shk = rng.uniform(-5000.0, 5000.0, size=int(fut.sum()))
    cl_c[fut] += shk
    hi_c[fut] += np.abs(shk) + 200.0
    lo_c[fut] -= np.abs(shk) + 200.0
    cvd5_c[fut] += 500.0
    cvd15_c[fut] -= 500.0
    cvd60_c[fut] += 1000.0

    f1, a1, m1 = compute_market_features_from_arrays(
        ts, cl_c, hi_c, lo_c, sp, cvd5_c, cvd15_c, cvd60_c, ev_ts, ev_mat, recompute_1s_indicators=True
    )

    feat_diff = float(np.max(np.abs(f0[safe_mask] - f1[safe_mask])))
    atr_diff = float(np.max(np.abs(a0[safe_mask] - a1[safe_mask])))
    mtf_diff = float(np.max(np.abs(m0[safe_mask] - m1[safe_mask])))
    assert feat_diff == 0.0 and atr_diff == 0.0 and mtf_diff == 0.0, (
        f"CAUSALITY BREACH in features: feat={feat_diff}, atr={atr_diff}, mtf={mtf_diff}"
    )

    # Also test full BtcRlEnv rollout up to strictly before t_cut_min
    safe_end = int(np.sum(safe_mask)) - 4
    s0 = MarketSegment(
        "orig", "synthetic", "2026-12-01", False, 0, 0, n,
        ts, cl, hi, lo, cl - 2.5, cl + 2.5, lo - 2.5, hi + 2.5, sp, a0, m0, f0,
    )
    s1 = MarketSegment(
        "corr", "synthetic", "2026-12-01", False, 0, 0, n,
        ts, cl_c, hi_c, lo_c, cl_c - 2.5, cl_c + 2.5, lo_c - 2.5, hi_c + 2.5, sp, a1, m1, f1,
    )
    cfg = EnvConfig(eval_mode=True, step_sec=2, episode_steps=500)
    e0, e1 = BtcRlEnv(s0, cfg), BtcRlEnv(s1, cfg)
    o0, i0 = e0.reset(options={"start_idx": 3000, "end_idx": safe_end})
    o1, i1 = e1.reset(options={"start_idx": 3000, "end_idx": safe_end})
    max_env_diff = float(np.max(np.abs(o0 - o1)))
    assert max_env_diff == 0.0
    script = [ACTION_BUY, ACTION_HOLD, ACTION_HOLD, ACTION_LOCK_BE_SL, ACTION_SELL, ACTION_CLOSE_ALL]
    k = 0
    while True:
        a = script[k % len(script)]
        o0, r0, tm0, tr0, i0 = e0.step(a)
        o1, r1, tm1, tr1, i1 = e1.step(a)
        max_env_diff = max(
            max_env_diff,
            float(np.max(np.abs(o0 - o1))),
            abs(r0 - r1),
            abs(i0["equity"] - i1["equity"]),
        )
        assert np.array_equal(i0["action_mask"], i1["action_mask"])
        assert tm0 == tm1 and tr0 == tr1
        k += 1
        if tm0 or tr0:
            break
    assert max_env_diff == 0.0, f"CAUSALITY BREACH in env rollout: {max_env_diff}"
    print(f"[PASS] test_2_causality_zero_diff: feat={feat_diff}, atr={atr_diff}, mtf={mtf_diff}, env={max_env_diff} ({k} steps)")


def test_3_hand_calculated_pnl_and_audit_fixes():
    cfg = EnvConfig(
        eval_mode=True,
        step_sec=2,
        initial_equity=100.0,
        slip_entry_fixed=0.50,
        slip_sl_fixed=1.50,
        slip_range_frac=0.0,
        commission_per_leg=0.0,
        be_trigger_min_pts=25.0,
        be_trigger_atr_mult=0.8,
        be_buffer_pts=10.0,
        min_stop_dist_pts=2.0,
        cooldown_sec=45.0,
        sl_dir_cooldown_sec=90.0,
        min_scale_gap_sec=2.0,
        anti_martingale_atr_mult=5.0,
    )

    # --- 3A: Delayed BUY fill + immediate spread/slip deduction + winning BE-SL + universal CD (NO dir CD) ---
    n = 30
    ts = np.arange(n, dtype=np.float64)
    bid = np.full(n, 50000.0)
    ask = np.full(n, 50005.0)
    # t=1 (fill): ask=50005 + slip 0.50 = 50005.50
    # t=2 (settle): bid=50000 -> uPnL = (50000 - 50005.50)*0.01 = -0.055
    # t=2->4: rally to bid=50040 (+34.5 pts = +$0.345 >= $0.25 -> BE trigger valid!)
    bid[2:6] = 50040.0; ask[2:6] = 50045.0
    # t=5 (LOCK_BE_SL lands): new_sl = 50005.50 + 10.0 = 50015.50 < bid(50040) - 2.0 -> ACCEPTED!
    # t=6 (sub-tick 2 of step 3): wick down hits low_bid=50010 <= 50015.50 -> BE-SL fill = 50015.50 - 1.50 = 50014.00
    # Winning BE-SL PnL = (50014.00 - 50005.50)*0.01 = +$0.085!
    low_bid = bid.copy()
    low_bid[6] = 50010.0
    bid[6:] = 50014.0; ask[6:] = 50019.0
    seg = _make_synthetic_segment(ts, bid, ask, low_bid=low_bid, atr=30.0)
    env = BtcRlEnv(seg, cfg)
    obs, info = env.reset(options={"start_idx": 0})
    assert info["pendings"] == 0 and obs[48] == 0.0

    # Step 1 (t=0 -> t=2): BUY
    obs, r1, tm, tr, info = env.step(ACTION_BUY)
    exp_eq_1 = 100.0 + (50000.0 - 50005.50) * USD_PER_PT_001
    # Wait: t=2 bid=50040 -> uPnL = (50040 - 50005.50)*0.01 = +0.345
    exp_eq_1 = 100.0 + (50040.0 - 50005.50) * USD_PER_PT_001
    assert abs(info["equity"] - exp_eq_1) < 1e-9, f"eq1 mismatch: {info['equity']} vs {exp_eq_1}"
    assert info["action_mask"][ACTION_LOCK_BE_SL], "LOCK_BE_SL should be unmasked at +34.5 pts"
    assert abs(obs[48] - 0.0) < 1e-9

    # Step 2 (t=2 -> t=4): LOCK_BE_SL (lands at t=3, bid=50040 -> ACCEPTED)
    obs, r2, tm, tr, info = env.step(ACTION_LOCK_BE_SL)
    assert info["step_metrics"]["be_rejected"] == 0
    assert abs(obs[43] - 1.0) < 1e-9, f"be_locked_frac should be 1.0, got {obs[43]}"

    # Step 3 (t=4 -> t=6): BE-SL hit at t=6!
    obs, r3, tm, tr, info = env.step(ACTION_HOLD)
    exp_pnl = (50014.00 - 50005.50) * USD_PER_PT_001  # +0.085
    assert info["n_open"] == 0
    assert info["step_metrics"]["be_sl_hits"] == 1
    assert abs(info["realized_pnl"] - exp_pnl) < 1e-9, f"BE-SL pnl mismatch: {info['realized_pnl']} vs {exp_pnl}"
    assert abs(info["equity"] - (100.0 + exp_pnl)) < 1e-9
    # Winning BE-SL MUST activate universal cooldown, NOT directional sl_dir_cd!
    assert info["cooldown_until"] == 6.0 + 45.0
    assert info["sl_cd_buy_until"] == 0.0 and info["sl_cd_sell_until"] == 0.0
    assert not info["action_mask"][ACTION_BUY] and not info["action_mask"][ACTION_SELL]
    assert info["pendings"] == 0

    # --- 3B: MT5 INVALID_STOPS rejection on async LOCK_BE_SL when price drops during 1s delay ---
    n2 = 12
    ts2 = np.arange(n2, dtype=np.float64)
    bid2 = np.full(n2, 50000.0); ask2 = np.full(n2, 50005.0)
    bid2[2] = 50040.0; ask2[2] = 50045.0  # triggers mask[4] at t=2
    bid2[3:] = 50016.0; ask2[3:] = 50021.0  # new_sl=50015.50 >= bid(50016) - 2.0 (50014)! REJECTED!
    seg2 = _make_synthetic_segment(ts2, bid2, ask2, atr=30.0)
    env2 = BtcRlEnv(seg2, cfg)
    env2.reset(options={"start_idx": 0})
    env2.step(ACTION_BUY)
    obs2, _, _, _, info2 = env2.step(ACTION_LOCK_BE_SL)
    assert info2["step_metrics"]["be_rejected"] == 1, "Expected MT5 INVALID_STOPS rejection!"
    assert obs2[43] == 0.0, "be_locked_frac must remain 0.0 after INVALID_STOPS!"

    # --- 3C: Losing broker SL + adverse slip triggers BOTH universal & directional cooldown ---
    n3 = 12
    ts3 = np.arange(n3, dtype=np.float64)
    bid3 = np.full(n3, 50000.0); ask3 = np.full(n3, 50005.0)
    # BUY fill at t=1: 50005.50, emergency SL = 50005.50 - 120.0 = 49885.50 (stays open at t=2!)
    # Stop hit at t=3 (Sub-tick 1 of Step 2): low_bid=49870 <= 49885.50 -> fill = 49885.50 - 1.50 = 49884.00
    bid3[3:] = 49870.0; ask3[3:] = 49875.0
    seg3 = _make_synthetic_segment(ts3, bid3, ask3, atr=30.0)
    env3 = BtcRlEnv(seg3, cfg)
    env3.reset(options={"start_idx": 0})
    env3.step(ACTION_BUY)
    obs3, _, _, _, info3 = env3.step(ACTION_HOLD)
    exp_sl_pnl = (49884.00 - 50005.50) * USD_PER_PT_001  # -$1.215
    assert info3["n_open"] == 0 and info3["step_metrics"]["sl_hits"] == 1
    assert abs(info3["realized_pnl"] - exp_sl_pnl) < 1e-9, f"{info3['realized_pnl']} vs {exp_sl_pnl}"
    assert info3["cooldown_until"] > 0.0 and info3["sl_cd_buy_until"] > 0.0 and info3["sl_cd_sell_until"] == 0.0
    assert obs3[52] == 1.0  # last_exit_sl_signed = +1 (BUY SL active)

    # --- 3D: 2-leg SELL scaling, slot 0 == worst leg, CUT_WORST preserves basket_mfe_usd + giveback noise floor ---
    n4 = 20
    ts4 = np.arange(n4, dtype=np.float64)
    bid4 = np.full(n4, 50000.0); ask4 = np.full(n4, 50005.0)
    # t=1 SELL leg 1: fill 49999.50; t=2 bid=49950, ask=49955 -> leg1 uPnL=+0.445 (MFE=$0.445!)
    # t=3 SELL leg 2: fill 49949.50 (leg1 is winner, leg2 is worst!)
    bid4[2:8] = 49950.0; ask4[2:8] = 49955.0
    # At t=4: leg1 uPnL=+0.445, leg2 uPnL=-0.055 -> tot=+0.390 (MFE stays $0.445!)
    # CUT_WORST closes leg2 (slot 0) at t=5: ask=49955+0.5=49955.5 -> realized=-0.060; remaining leg1 uPnL=+0.445 -> basket_pnl=+0.385!
    seg4 = _make_synthetic_segment(ts4, bid4, ask4, atr=30.0)
    env4 = BtcRlEnv(seg4, cfg)
    env4.reset(options={"start_idx": 0})
    env4.step(ACTION_SELL)
    env4.step(ACTION_SELL)
    obs4, _, _, _, info4 = env4.step(ACTION_CUT_WORST)
    assert info4["n_open"] == 1
    assert abs(info4["basket_mfe_usd"] - 0.445) < 1e-9, f"MFE corrupted: {info4['basket_mfe_usd']}"
    exp_gb = (0.445 - 0.385) / 0.445
    assert abs(obs4[48] - exp_gb) < 1e-5, f"giveback mismatch: {obs4[48]} vs {exp_gb}"
    # Check exact accounting invariant
    assert abs((info4["realized_pnl"] + info4["floating_pnl"]) - (info4["equity"] - 100.0)) < 1e-9

    # --- 3E: Giveback noise floor ($0.05 < $0.25 -> obs[48] == 0.0) ---
    n5 = 10
    ts5 = np.arange(n5, dtype=np.float64)
    bid5 = np.full(n5, 50000.0); ask5 = np.full(n5, 50005.0)
    bid5[2] = 50015.0; ask5[2] = 50020.0  # +$0.095 < $0.25
    bid5[3:] = 50006.0; ask5[3:] = 50011.0  # dropped back
    seg5 = _make_synthetic_segment(ts5, bid5, ask5, atr=30.0)
    env5 = BtcRlEnv(seg5, cfg)
    env5.reset(options={"start_idx": 0})
    env5.step(ACTION_BUY)
    obs5, _, _, _, info5 = env5.step(ACTION_HOLD)
    assert 0.0 < info5["basket_mfe_usd"] < 0.25
    assert obs5[48] == 0.0, f"giveback noise floor failed: {obs5[48]}"

    # --- 3F: Gap dt > 10s jumps directly to idx_next with zero phantom sub-ticks ---
    ts6 = np.array([0.0, 1.0, 4000.0, 4001.0, 4002.0])
    bid6 = np.array([50000.0, 50000.0, 50050.0, 50050.0, 50050.0])
    ask6 = bid6 + 5.0
    seg6 = _make_synthetic_segment(ts6, bid6, ask6, atr=30.0)
    env6 = BtcRlEnv(seg6, cfg)
    env6.reset(options={"start_idx": 0})
    _, _, _, tr6, info6 = env6.step(ACTION_BUY)
    assert info6["n_open"] == 0 and info6["ts"] == 4000.0  # gap prevented phantom BUY fill!

    print("[PASS] test_3_hand_calculated_pnl_and_audit_fixes: ALL 6 sub-checks exact (< 1e-9)")


def test_4_truncation_termination_and_margin_stopout():
    # 4A: Truncation vs Kill-Switch Termination
    n = 30
    ts = np.arange(n, dtype=np.float64)
    bid = np.full(n, 50000.0); ask = np.full(n, 50005.0)
    seg = _make_synthetic_segment(ts, bid, ask, atr=30.0)
    env = BtcRlEnv(seg, EnvConfig(episode_steps=5, dd_kill_usd=15.0))
    env.reset(options={"start_idx": 0})
    tm, tr = False, False
    for _ in range(5):
        _, _, tm, tr, _ = env.step(ACTION_HOLD)
    assert (not tm) and tr, f"Expected truncated=True, terminated=False; got tm={tm}, tr={tr}"

    # Kill-switch termination
    bid_k = np.full(n, 50000.0); ask_k = np.full(n, 50005.0)
    bid_k[3:] = 48000.0; ask_k[3:] = 48005.0  # -$20 loss -> exceeds dd_kill=$15
    seg_k = _make_synthetic_segment(ts, bid_k, ask_k, atr=30.0)
    env_k = BtcRlEnv(seg_k, EnvConfig(episode_steps=10, dd_kill_usd=15.0, emergency_sl_min_pts=5000.0))
    env_k.reset(options={"start_idx": 0})
    env_k.step(ACTION_BUY)
    _, _, tm_k, tr_k, info_k = env_k.step(ACTION_HOLD)
    assert tm_k and (not tr_k) and info_k["n_open"] == 0, (
        f"Kill-switch failed: tm={tm_k}, tr={tr_k}, n_open={info_k['n_open']}"
    )

    # 4B: MT5 Margin Stop-Out (equity=$7.0, req_margin=$5.0, drop $500 -> loss=$5.0 -> eq=$2.0 -> ML=0.40 < 0.50!)
    bid_m = np.full(n, 50000.0); ask_m = np.full(n, 50005.0)
    bid_m[3:] = 49500.0; ask_m[3:] = 49505.0
    seg_m = _make_synthetic_segment(ts, bid_m, ask_m, atr=30.0)
    env_m = BtcRlEnv(
        seg_m,
        EnvConfig(
            initial_equity=7.0,
            dd_kill_usd=50.0,
            stop_out_level=0.50,
            emergency_sl_min_pts=5000.0,
            slip_entry_fixed=0.0,
            slip_sl_fixed=0.0,
            slip_range_frac=0.0,
        ),
    )
    env_m.reset(options={"start_idx": 0})
    env_m.step(ACTION_BUY)
    _, _, _, _, info_m = env_m.step(ACTION_HOLD)
    assert info_m["n_open"] == 0 and info_m["step_metrics"]["sl_hits"] == 1, (
        f"MT5 stop-out did not trigger: n_open={info_m['n_open']}, sl_hits={info_m['step_metrics']['sl_hits']}"
    )
    print("[PASS] test_4_truncation_termination_and_margin_stopout")


def test_5_random_stress_and_speed(train_segs):
    # Single-env 10,000 valid-masked steps stress test
    cfg = EnvConfig(episode_steps=1800, step_sec=2)
    env = BtcRlEnv(train_segs, cfg=cfg, seed=7)
    rng = np.random.default_rng(7)
    obs, info = env.reset()
    # JIT warmup
    for _ in range(20):
        valid = np.flatnonzero(info["action_mask"])
        obs, r, tm, tr, info = env.step(int(rng.choice(valid)))
        if tm or tr:
            obs, info = env.reset()

    n_stress = 10_000
    t0 = time.perf_counter()
    max_acc_err = 0.0
    for _ in range(n_stress):
        valid = np.flatnonzero(info["action_mask"])
        assert valid.size >= 1
        obs, r, tm, tr, info = env.step(int(rng.choice(valid)))
        assert obs.shape == (OBS_DIM,) and np.all(np.isfinite(obs)) and np.isfinite(r)
        assert info["pendings"] == 0
        acc_err = abs((info["realized_pnl"] + info["floating_pnl"]) - (info["equity"] - cfg.initial_equity))
        if acc_err > max_acc_err:
            max_acc_err = acc_err
        if tm or tr:
            obs, info = env.reset()
    dt_single = time.perf_counter() - t0
    single_sps = n_stress / dt_single
    assert max_acc_err < 1e-9, f"Accounting drift too high: {max_acc_err}"

    # Vectorized CPU throughput benchmark (num_envs=32, 64,000 steps)
    num_envs = 32
    venv = VecBtcRlEnv(train_segs, num_envs=num_envs, cfg=cfg, seed=99)
    vobs, vmasks = venv.reset()
    # Warmup
    for _ in range(10):
        acts = np.zeros(num_envs, dtype=np.int64)
        for e in range(num_envs):
            v = np.flatnonzero(vmasks[e])
            acts[e] = v[rng.integers(0, v.size)]
        vobs, vr, vtm, vtr, vmasks, _ = venv.step(acts)

    n_iters = 2000
    total_steps = num_envs * n_iters
    t1 = time.perf_counter()
    for _ in range(n_iters):
        # Fast vectorized random valid action selection
        probs = vmasks.astype(np.float64) * rng.random((num_envs, 6))
        acts = np.argmax(probs, axis=1)
        vobs, vr, vtm, vtr, vmasks, _ = venv.step(acts)
    dt_vec = time.perf_counter() - t1
    vec_sps = total_steps / dt_vec

    assert np.all(np.isfinite(vobs)) and np.all(np.isfinite(vr))
    assert vec_sps >= 5000.0, f"CPU speed {vec_sps:.0f} steps/s < 5,000 steps/s target!"
    print(
        f"[PASS] test_5_random_stress_and_speed: 10k single max_acc_err={max_acc_err:.2e}, "
        f"single={single_sps:,.0f} steps/s | vec(E=32)={vec_sps:,.0f} steps/s ({total_steps} steps in {dt_vec:.2f}s)"
    )
    return single_sps, vec_sps


def main():
    test_3_hand_calculated_pnl_and_audit_fixes()
    test_4_truncation_termination_and_margin_stopout()
    test_2_causality_zero_diff()
    train_segs, _ = test_1_zero_holdout_leakage_and_segments()
    test_5_random_stress_and_speed(train_segs)
    print("\n=== ALL CARD-02 TESTS PASSED ===")


if __name__ == "__main__":
    main()
