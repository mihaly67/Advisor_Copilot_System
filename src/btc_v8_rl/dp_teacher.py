#!/usr/bin/env python3
"""
dp_teacher.py
=============
EarnHFT Bidirectional Dynamic-Programming Q-Teacher (`V8_RL_SPEC.md` §8.4).

Computes exact discrete Bellman Q-advantages strictly on `TRAIN_DAYS` segments
(NEVER on `DEV` or `HOLDOUT` — enforced by runtime assertions!) over the 7
single-side inventory states `q in {-3, -2, -1, 0, +1, +2, +3}` and `Discrete(6)`
actions matching `btc_rl_env.py`'s 1-second execution delay, bid/ask fills,
slippage, commission, MTF hard-block, and max-spread rules.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from numba import njit

from . import (
    ACTION_BUY,
    ACTION_CLOSE_ALL,
    ACTION_CUT_WORST,
    ACTION_HOLD,
    ACTION_LOCK_BE_SL,
    ACTION_SELL,
    HOLDOUT_DAYS,
    MARKET_FEAT_DIM,
    N_ACTIONS,
    OBS_DIM,
)
from .btc_rl_env import EnvConfig
from .data_loader import MarketSegment
from .rewards_and_masks import MaskConfig


def _assert_dp_train_only(segments: Sequence[MarketSegment]) -> None:
    assert segments, "compute_dp_q_tables requires non-empty train_segs"
    for seg in segments:
        assert not seg.is_holdout and seg.day not in HOLDOUT_DAYS, (
            f"FATAL HOLDOUT LEAKAGE IN DP TEACHER: {seg.name} (day={seg.day})"
        )
        assert not seg.name.startswith(("1_", "2_", "3_", "4_", "5_", "6_", "H")), (
            f"FATAL DEV/HOLDOUT WINDOW IN DP TEACHER: {seg.name}"
        )


@njit(cache=True)
def _mtm_usd(q: int, bid: float, ask: float, usd_per_pt: float) -> float:
    if q > 0:
        return q * bid * usd_per_pt
    if q < 0:
        return q * ask * usd_per_pt
    return 0.0


@njit(cache=True)
def _step_rew_dp(
    q: int,
    q_new: int,
    bid_i: float,
    ask_i: float,
    bid_n: float,
    ask_n: float,
    bid_e: float,
    ask_e: float,
    slip_e: float,
    usd_per_pt: float,
    comm_per_leg: float,
    dp_extra_cost: float,
    dp_extra_cost_atr: float,
    atr_i: float,
    dp_inv_risk: float,
) -> float:
    dq = q_new - q
    cf = 0.0
    if dq > 0:
        cf = -dq * (ask_e + slip_e) * usd_per_pt - dq * comm_per_leg
    elif dq < 0:
        ndq = -dq
        cf = ndq * (bid_e - slip_e) * usd_per_pt - ndq * comm_per_leg
    # Entry-only selectivity cushion (ZERO extra penalty on exits CLOSE_ALL / CUT_WORST!)
    n_added = abs(q_new) - abs(q)
    if n_added > 0:
        entry_hurdle = dp_extra_cost + dp_extra_cost_atr * atr_i * usd_per_pt
        if entry_hurdle > 0.0:
            cf -= float(n_added) * entry_hurdle
    # Avellaneda-Stoikov quadratic ATR inventory holding risk
    inv_pen = 0.0
    if q_new != 0 and dp_inv_risk > 0.0:
        atr_s = atr_i / 60.0
        inv_pen = dp_inv_risk * float(q_new * q_new) * (atr_s * atr_s)
    return _mtm_usd(q_new, bid_n, ask_n, usd_per_pt) - _mtm_usd(q, bid_i, ask_i, usd_per_pt) + cf - inv_pen


@njit(cache=True)
def _compute_segment_dp_adv_nb(
    high: np.ndarray,
    low: np.ndarray,
    bid: np.ndarray,
    ask: np.ndarray,
    spread: np.ndarray,
    mtf_signed: np.ndarray,
    atr_m1_f: np.ndarray,
    step_sec: int,
    usd_per_pt: float,
    slip_entry_fixed: float,
    slip_range_frac: float,
    commission_per_leg: float,
    dp_extra_cost_usd: float,
    dp_extra_cost_atr: float,
    dp_inv_risk: float,
    dp_gamma: float,
    mtf_hard_block: float,
    max_spread_pts: float,
    max_legs: int,
) -> np.ndarray:
    """
    Backward Bellman DP over signed inventory q in {-3..+3} (s = q + 3).
    Returns `adv_out [N, 7, 6] float32` where `adv_out[i, s, a] = Q*(i,s,a) - V*(i,s)`
    for valid actions and `-1e9` for invalid actions.
    """
    n = len(bid)
    v_tab = np.zeros((n, 7), dtype=np.float64)
    adv_out = np.full((n, 7, N_ACTIONS), -1e9, dtype=np.float32)

    # Terminal boundary: already marked at bid/ask MTM; closing flat incurs slip + commission
    term_start = n - step_sec if n > step_sec else 0
    for i in range(term_start, n):
        for s in range(7):
            q = s - 3
            if q != 0:
                v_tab[i, s] = -abs(q) * (slip_entry_fixed * usd_per_pt + commission_per_leg)
            adv_out[i, s, ACTION_HOLD] = 0.0
            adv_out[i, s, ACTION_LOCK_BE_SL] = 0.0

    neg_inf = -1e18
    for i in range(n - step_sec - 1, -1, -1):
        i_next = i + step_sec
        i_ex = i + 1
        bid_i = bid[i]
        ask_i = ask[i]
        bid_n = bid[i_next]
        ask_n = ask[i_next]
        bid_e = bid[i_ex]
        ask_e = ask[i_ex]
        rng_e = high[i_ex] - low[i_ex]
        if rng_e < 0.0:
            rng_e = 0.0
        slip_e = slip_entry_fixed + slip_range_frac * rng_e
        mtf_i = float(mtf_signed[i])
        atr_i = float(atr_m1_f[i])
        spr_i = spread[i]

        can_spr = spr_i <= max_spread_pts
        can_buy_mtf = can_spr and (mtf_i > -mtf_hard_block)
        can_sell_mtf = can_spr and (mtf_i < mtf_hard_block)

        for s in range(7):
            q = s - 3
            q0 = _step_rew_dp(
                q, q, bid_i, ask_i, bid_n, ask_n, bid_e, ask_e,
                slip_e, usd_per_pt, commission_per_leg, dp_extra_cost_usd, dp_extra_cost_atr, atr_i, dp_inv_risk,
            ) + dp_gamma * v_tab[i_next, s]
            q1 = neg_inf
            q2 = neg_inf
            q3 = neg_inf
            q5 = neg_inf

            if 0 <= q < max_legs and can_buy_mtf:
                q1 = _step_rew_dp(
                    q, q + 1, bid_i, ask_i, bid_n, ask_n, bid_e, ask_e,
                    slip_e, usd_per_pt, commission_per_leg, dp_extra_cost_usd, dp_extra_cost_atr, atr_i, dp_inv_risk,
                ) + dp_gamma * v_tab[i_next, s + 1]

            if -max_legs < q <= 0 and can_sell_mtf:
                q2 = _step_rew_dp(
                    q, q - 1, bid_i, ask_i, bid_n, ask_n, bid_e, ask_e,
                    slip_e, usd_per_pt, commission_per_leg, dp_extra_cost_usd, dp_extra_cost_atr, atr_i, dp_inv_risk,
                ) + dp_gamma * v_tab[i_next, s - 1]

            if q != 0:
                q3 = _step_rew_dp(
                    q, 0, bid_i, ask_i, bid_n, ask_n, bid_e, ask_e,
                    slip_e, usd_per_pt, commission_per_leg, dp_extra_cost_usd, dp_extra_cost_atr, atr_i, dp_inv_risk,
                ) + dp_gamma * v_tab[i_next, 3]

            if abs(q) >= 2:
                q_new = (q - 1) if q > 0 else (q + 1)
                q5 = _step_rew_dp(
                    q, q_new, bid_i, ask_i, bid_n, ask_n, bid_e, ask_e,
                    slip_e, usd_per_pt, commission_per_leg, dp_extra_cost_usd, dp_extra_cost_atr, atr_i, dp_inv_risk,
                ) + dp_gamma * v_tab[i_next, q_new + 3]

            # Neutral copy for LOCK_BE_SL (excluded from Bellman max)
            q4 = q0

            v_best = q0
            if q1 > v_best:
                v_best = q1
            if q2 > v_best:
                v_best = q2
            if q3 > v_best:
                v_best = q3
            if q5 > v_best:
                v_best = q5
            v_tab[i, s] = v_best

            adv_out[i, s, ACTION_HOLD] = np.float32(q0 - v_best)
            adv_out[i, s, ACTION_BUY] = np.float32(q1 - v_best) if q1 > -1e17 else np.float32(-1e9)
            adv_out[i, s, ACTION_SELL] = np.float32(q2 - v_best) if q2 > -1e17 else np.float32(-1e9)
            adv_out[i, s, ACTION_CLOSE_ALL] = np.float32(q3 - v_best) if q3 > -1e17 else np.float32(-1e9)
            adv_out[i, s, ACTION_LOCK_BE_SL] = np.float32(q4 - v_best)
            adv_out[i, s, ACTION_CUT_WORST] = np.float32(q5 - v_best) if q5 > -1e17 else np.float32(-1e9)

    return adv_out


def compute_dp_q_tables(
    train_segs: Sequence[MarketSegment],
    env_cfg: EnvConfig,
    dp_extra_cost_usd: float = 0.25,
    dp_gamma: float = 0.9985,
    dp_inv_risk: float = 0.0,
    dp_extra_cost_atr: float = 0.0,
) -> np.ndarray:
    """
    Compute per-segment DP advantage tables strictly on `train_segs` (NEVER across
    segment boundaries, NEVER on DEV/HOLDOUT) and concatenate along axis 0 to match
    `VecBtcRlEnv.idx_cur` indexing (`[total_rows, 7, 6] float32`).
    """
    _assert_dp_train_only(train_segs)
    half_ex = 0.5 * float(env_cfg.extra_spread_usd)
    parts: List[np.ndarray] = []
    for seg in train_segs:
        bid_eff = np.asarray(seg.bid, dtype=np.float64) - half_ex
        ask_eff = np.asarray(seg.ask, dtype=np.float64) + half_ex
        spr_eff = ask_eff - bid_eff
        adv_seg = _compute_segment_dp_adv_nb(
            high=np.asarray(seg.high, dtype=np.float64),
            low=np.asarray(seg.low, dtype=np.float64),
            bid=bid_eff,
            ask=ask_eff,
            spread=spr_eff,
            mtf_signed=np.asarray(seg.mtf_signed, dtype=np.float32),
            atr_m1_f=np.asarray(seg.atr_m1_f, dtype=np.float64),
            step_sec=max(1, int(env_cfg.step_sec)),
            usd_per_pt=float(env_cfg.usd_per_pt_001),
            slip_entry_fixed=float(env_cfg.slip_entry_fixed),
            slip_range_frac=float(env_cfg.slip_range_frac),
            commission_per_leg=float(env_cfg.commission_per_leg),
            dp_extra_cost_usd=float(dp_extra_cost_usd),
            dp_extra_cost_atr=float(dp_extra_cost_atr),
            dp_inv_risk=float(dp_inv_risk),
            dp_gamma=float(dp_gamma),
            mtf_hard_block=float(env_cfg.mtf_hard_block),
            max_spread_pts=float(env_cfg.max_spread_pts),
            max_legs=min(3, int(env_cfg.max_legs)),
        )
        assert np.all(np.isfinite(adv_seg)), f"Non-finite DP advantage in {seg.name}"
        parts.append(adv_seg)
    return np.concatenate(parts, axis=0)


def dp_teacher_probs_torch(
    dp_adv: torch.Tensor,
    mask: torch.Tensor,
    temp: float,
) -> torch.Tensor:
    """
    Convert DP advantage values `[B, 6]` into strictly valid masked teacher probabilities.
    Guarantees `probs[~mask] == 0.0` and `probs.sum(dim=-1) == 1.0` in FP32.
    """
    t_val = max(float(temp), 1e-4)
    adv_f = dp_adv.to(dtype=torch.float32)
    mask_b = mask.to(dtype=torch.bool)
    valid = mask_b & (adv_f > -1e8)
    # Fallback to mask if a row somehow has no valid DP entry (impossible since HOLD is valid)
    has_valid = valid.any(dim=-1, keepdim=True)
    valid = torch.where(has_valid, valid, mask_b)

    scaled = torch.where(valid, adv_f / t_val, torch.full_like(adv_f, -1e8))
    row_max = scaled.max(dim=-1, keepdim=True).values
    shifted = torch.where(valid, scaled - row_max, torch.full_like(scaled, -1e8))
    exp_w = torch.where(valid, torch.exp(shifted.clamp(min=-80.0, max=0.0)), torch.zeros_like(shifted))
    denom = exp_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    probs = exp_w / denom
    return torch.where(mask_b, probs, torch.zeros_like(probs))


def diagnose_dp_oracle_on_train(
    train_segs: Sequence[MarketSegment],
    adv_concat: np.ndarray,
    env_cfg: EnvConfig,
) -> Dict[str, Any]:
    """
    Lightweight greedy DP oracle rollout (`argmax` over `{0,1,2,3,5}`) strictly on `train_segs`
    (NEVER on DEV/HOLDOUT!) to inspect trade frequency, hold time, HOLD%, B/S balance, and P&L.
    """
    _assert_dp_train_only(train_segs)
    step_sec = max(1, int(env_cfg.step_sec))
    usd_per_pt = float(env_cfg.usd_per_pt_001)
    slip_fix = float(env_cfg.slip_entry_fixed)
    slip_frac = float(env_cfg.slip_range_frac)
    comm = float(env_cfg.commission_per_leg)
    half_ex = 0.5 * float(env_cfg.extra_spread_usd)

    offset = 0
    total_steps = 0
    hold_steps = 0
    buy_entries = 0
    sell_entries = 0
    closed_trades = 0
    total_pnl_net = 0.0
    total_pnl_gross = 0.0
    worst_seg_dd = 0.0
    hold_secs: List[float] = []
    act_order = (ACTION_HOLD, ACTION_BUY, ACTION_SELL, ACTION_CLOSE_ALL, ACTION_CUT_WORST)

    for seg in train_segs:
        n = seg.n_rows
        adv_s = adv_concat[offset : offset + n]
        bid_a = np.asarray(seg.bid, dtype=np.float64) - half_ex
        ask_a = np.asarray(seg.ask, dtype=np.float64) + half_ex
        high_a = np.asarray(seg.high, dtype=np.float64)
        low_a = np.asarray(seg.low, dtype=np.float64)
        ts_a = np.asarray(seg.ts, dtype=np.float64)
        offset += n

        q = 0
        seg_real = 0.0
        seg_peak = 0.0
        seg_dd = 0.0
        entry_pxs: List[float] = []
        entry_tss: List[float] = []
        i = int(seg.first_valid_idx)
        end = int(seg.eval_end_idx) - step_sec - 1
        while i < end:
            s = q + 3
            best_a = ACTION_HOLD
            best_v = float(adv_s[i, s, ACTION_HOLD])
            for a in act_order[1:]:
                v = float(adv_s[i, s, a])
                if v > best_v:
                    best_v = v
                    best_a = a
            total_steps += 1
            if best_a == ACTION_HOLD:
                hold_steps += 1
            else:
                i_ex = i + 1
                slip_e = slip_fix + slip_frac * max(0.0, float(high_a[i_ex] - low_a[i_ex]))
                bid_e = float(bid_a[i_ex])
                ask_e = float(ask_a[i_ex])
                t_e = float(ts_a[i_ex])
                if best_a == ACTION_BUY and 0 <= q < 3:
                    px = ask_e + slip_e
                    entry_pxs.append(px)
                    entry_tss.append(t_e)
                    q += 1
                    buy_entries += 1
                    total_pnl_net -= comm
                    seg_real -= comm
                elif best_a == ACTION_SELL and -3 < q <= 0:
                    px = bid_e - slip_e
                    entry_pxs.append(px)
                    entry_tss.append(t_e)
                    q -= 1
                    sell_entries += 1
                    total_pnl_net -= comm
                    seg_real -= comm
                elif best_a == ACTION_CLOSE_ALL and q != 0:
                    sd = 1 if q > 0 else -1
                    ex_px = (bid_e - slip_e) if sd == 1 else (ask_e + slip_e)
                    for epx, ets in zip(entry_pxs, entry_tss):
                        p = ((ex_px - epx) if sd == 1 else (epx - ex_px)) * usd_per_pt
                        total_pnl_net += p - comm
                        seg_real += p - comm
                        total_pnl_gross += p + (ask_e - bid_e + 2.0 * slip_e) * usd_per_pt
                        hold_secs.append(max(0.0, t_e - ets))
                        closed_trades += 1
                    entry_pxs.clear()
                    entry_tss.clear()
                    q = 0
                elif best_a == ACTION_CUT_WORST and abs(q) >= 2:
                    sd = 1 if q > 0 else -1
                    ex_px = (bid_e - slip_e) if sd == 1 else (ask_e + slip_e)
                    epx = entry_pxs.pop(0)
                    ets = entry_tss.pop(0)
                    p = ((ex_px - epx) if sd == 1 else (epx - ex_px)) * usd_per_pt
                    total_pnl_net += p - comm
                    seg_real += p - comm
                    total_pnl_gross += p + (ask_e - bid_e + 2.0 * slip_e) * usd_per_pt
                    hold_secs.append(max(0.0, t_e - ets))
                    closed_trades += 1
                    q = (q - 1) if q > 0 else (q + 1)
            # Mark segment equity for peak-to-trough DD tracking
            mtm_f = 0.0
            if q > 0:
                bn = float(bid_a[i + step_sec])
                for epx in entry_pxs:
                    mtm_f += (bn - epx) * usd_per_pt
            elif q < 0:
                an = float(ask_a[i + step_sec])
                for epx in entry_pxs:
                    mtm_f += (epx - an) * usd_per_pt
            seg_eq = seg_real + mtm_f
            if seg_eq > seg_peak:
                seg_peak = seg_eq
            if seg_peak - seg_eq > seg_dd:
                seg_dd = seg_peak - seg_eq
            i += step_sec

        # Close remaining legs at segment end
        if q != 0:
            j = min(n - 1, end)
            sd = 1 if q > 0 else -1
            ex_px = (float(bid_a[j]) - slip_fix) if sd == 1 else (float(ask_a[j]) + slip_fix)
            t_e = float(ts_a[j])
            for epx, ets in zip(entry_pxs, entry_tss):
                p = ((ex_px - epx) if sd == 1 else (epx - ex_px)) * usd_per_pt
                total_pnl_net += p - comm
                seg_real += p - comm
                hold_secs.append(max(0.0, t_e - ets))
                closed_trades += 1
            if seg_peak - seg_real > seg_dd:
                seg_dd = seg_peak - seg_real
        if seg_dd > worst_seg_dd:
            worst_seg_dd = seg_dd

    hours = (total_steps * step_sec) / 3600.0
    return {
        "train_hours": round(hours, 2),
        "total_steps": int(total_steps),
        "hold_pct": round(100.0 * hold_steps / max(1, total_steps), 2),
        "buy_entries": int(buy_entries),
        "sell_entries": int(sell_entries),
        "closed_trades": int(closed_trades),
        "trades_per_hour": round(closed_trades / max(hours, 1e-6), 2),
        "avg_hold_sec": round(float(np.mean(hold_secs)) if hold_secs else 0.0, 1),
        "median_hold_sec": round(float(np.median(hold_secs)) if hold_secs else 0.0, 1),
        "worst_seg_dd_usd": round(float(worst_seg_dd), 2),
        "net_pnl_usd": round(float(total_pnl_net), 2),
    }


@dataclass
class OfflineBcPools:
    """
    Stratified full-corpus TRAIN-only pools for offline DP distillation (`Stage-1 OBC`).
    Never contains DEV or HOLDOUT rows (`_assert_dp_train_only` enforced at build time).
    """

    market_feats: np.ndarray  # [N, 41] float32
    atr_m1_f: np.ndarray  # [N] float32
    mtf_signed: np.ndarray  # [N] float32
    spread_eff: np.ndarray  # [N] float32
    dp_adv: np.ndarray  # [N, 7, 6] float32
    flat_buy_idx: np.ndarray  # [nb] int64
    flat_sell_idx: np.ndarray  # [ns] int64
    flat_hold_idx: np.ndarray  # [nh] int64
    open_exit_row: np.ndarray  # [ne] int64
    open_exit_q: np.ndarray  # [ne] int8
    open_add_row: np.ndarray  # [na] int64
    open_add_q: np.ndarray  # [na] int8
    open_hold_row: np.ndarray  # [no] int64
    open_hold_q: np.ndarray  # [no] int8
    max_legs: int
    usd_per_pt: float
    mtf_hard_block: float
    max_spread_pts: float
    be_trigger_min_pts: float
    be_trigger_atr_mult: float
    dd_budget_floor: float
    min_scale_gap_sec: float
    anti_martingale_atr_mult: float

    def stats(self) -> Dict[str, int]:
        return {
            "total_rows": int(self.market_feats.shape[0]),
            "flat_buy": int(self.flat_buy_idx.size),
            "flat_sell": int(self.flat_sell_idx.size),
            "flat_hold": int(self.flat_hold_idx.size),
            "open_exit": int(self.open_exit_row.size),
            "open_add": int(self.open_add_row.size),
            "open_hold": int(self.open_hold_row.size),
        }


def build_offline_bc_pools(
    train_segs: Sequence[MarketSegment],
    dp_adv_concat: np.ndarray,
    env_cfg: EnvConfig,
    mask_cfg: MaskConfig,
) -> OfflineBcPools:
    """
    Build stratified TRAIN-only flat (`BUY`/`SELL`/`HOLD`) and open (`EXIT`/`ADD`/`HOLD`)
    sampling pools directly from the full DP advantage table (`< 0.5s` on 935k rows).
    Strictly rejects HOLDOUT and DEV window names via `_assert_dp_train_only`.
    """
    _assert_dp_train_only(train_segs)
    step_sec = max(1, int(env_cfg.step_sec))
    max_legs = min(3, int(mask_cfg.max_legs))
    half_ex = 0.5 * float(env_cfg.extra_spread_usd)
    max_spr = float(mask_cfg.max_spread_pts)
    mtf_blk = float(mask_cfg.mtf_hard_block)

    feats_parts: List[np.ndarray] = []
    atr_parts: List[np.ndarray] = []
    mtf_parts: List[np.ndarray] = []
    spr_parts: List[np.ndarray] = []
    valid_parts: List[np.ndarray] = []

    for seg in train_segs:
        n = int(seg.n_rows)
        feats_parts.append(np.asarray(seg.market_feats, dtype=np.float32))
        atr_parts.append(np.asarray(seg.atr_m1_f, dtype=np.float32))
        mtf_parts.append(np.asarray(seg.mtf_signed, dtype=np.float32))
        spr_s = (
            np.asarray(seg.ask, dtype=np.float64)
            - np.asarray(seg.bid, dtype=np.float64)
            + 2.0 * half_ex
        ).astype(np.float32)
        spr_parts.append(spr_s)
        v = np.zeros(n, dtype=np.bool_)
        lo = max(0, int(seg.first_valid_idx))
        hi = min(n, int(seg.eval_end_idx) - step_sec - 1)
        if hi > lo:
            v[lo:hi] = True
        valid_parts.append(v)

    market_feats = np.concatenate(feats_parts, axis=0)
    atr_m1_f = np.concatenate(atr_parts, axis=0)
    mtf_signed = np.concatenate(mtf_parts, axis=0)
    spread_eff = np.concatenate(spr_parts, axis=0)
    valid_row = np.concatenate(valid_parts, axis=0)
    assert dp_adv_concat.shape[0] == market_feats.shape[0], (
        f"dp_adv_concat rows ({dp_adv_concat.shape[0]}) != train rows ({market_feats.shape[0]})"
    )

    spr_ok = spread_eff <= max_spr
    flat_valid = valid_row & spr_ok

    # Exclude LOCK_BE_SL (col 4) when classifying teacher argmax (neutral copy of HOLD)
    cmp_cols = (ACTION_HOLD, ACTION_BUY, ACTION_SELL, ACTION_CLOSE_ALL, ACTION_CUT_WORST)
    cmp_arr = np.asarray(cmp_cols, dtype=np.int64)

    # Flat inventory q=0 (slot s=3)
    flat_scores = dp_adv_concat[:, 3, cmp_cols]
    flat_best = cmp_arr[np.argmax(flat_scores, axis=-1)]
    flat_buy_idx = np.flatnonzero(
        flat_valid
        & (mtf_signed > -mtf_blk)
        & (flat_best == ACTION_BUY)
        & (dp_adv_concat[:, 3, ACTION_BUY] > -1e8)
    ).astype(np.int64)
    flat_sell_idx = np.flatnonzero(
        flat_valid
        & (mtf_signed < mtf_blk)
        & (flat_best == ACTION_SELL)
        & (dp_adv_concat[:, 3, ACTION_SELL] > -1e8)
    ).astype(np.int64)
    flat_hold_idx = np.flatnonzero(
        valid_row & (flat_best == ACTION_HOLD)
    ).astype(np.int64)

    # Open inventory q in {-max_legs..-1, +1..+max_legs}
    exit_rows: List[np.ndarray] = []
    exit_qs: List[np.ndarray] = []
    add_rows: List[np.ndarray] = []
    add_qs: List[np.ndarray] = []
    hold_rows: List[np.ndarray] = []
    hold_qs: List[np.ndarray] = []

    for q in range(-max_legs, max_legs + 1):
        if q == 0:
            continue
        s = q + 3
        scores = dp_adv_concat[:, s, cmp_cols]
        best_a = cmp_arr[np.argmax(scores, axis=-1)]

        ex_mask = valid_row & ((best_a == ACTION_CLOSE_ALL) | (best_a == ACTION_CUT_WORST))
        ex_r = np.flatnonzero(ex_mask).astype(np.int64)
        if ex_r.size > 0:
            exit_rows.append(ex_r)
            exit_qs.append(np.full(ex_r.size, q, dtype=np.int8))

        hd_mask = valid_row & (best_a == ACTION_HOLD)
        hd_r = np.flatnonzero(hd_mask).astype(np.int64)
        if hd_r.size > 0:
            hold_rows.append(hd_r)
            hold_qs.append(np.full(hd_r.size, q, dtype=np.int8))

        if abs(q) < max_legs:
            if q > 0:
                ad_mask = (
                    valid_row
                    & spr_ok
                    & (mtf_signed > -mtf_blk)
                    & (best_a == ACTION_BUY)
                    & (dp_adv_concat[:, s, ACTION_BUY] > -1e8)
                )
            else:
                ad_mask = (
                    valid_row
                    & spr_ok
                    & (mtf_signed < mtf_blk)
                    & (best_a == ACTION_SELL)
                    & (dp_adv_concat[:, s, ACTION_SELL] > -1e8)
                )
            ad_r = np.flatnonzero(ad_mask).astype(np.int64)
            if ad_r.size > 0:
                add_rows.append(ad_r)
                add_qs.append(np.full(ad_r.size, q, dtype=np.int8))

    def _cat_i64(parts: List[np.ndarray]) -> np.ndarray:
        return np.concatenate(parts, axis=0) if parts else np.zeros(0, dtype=np.int64)

    def _cat_i8(parts: List[np.ndarray]) -> np.ndarray:
        return np.concatenate(parts, axis=0) if parts else np.zeros(0, dtype=np.int8)

    return OfflineBcPools(
        market_feats=market_feats,
        atr_m1_f=atr_m1_f,
        mtf_signed=mtf_signed,
        spread_eff=spread_eff,
        dp_adv=dp_adv_concat,
        flat_buy_idx=flat_buy_idx,
        flat_sell_idx=flat_sell_idx,
        flat_hold_idx=flat_hold_idx,
        open_exit_row=_cat_i64(exit_rows),
        open_exit_q=_cat_i8(exit_qs),
        open_add_row=_cat_i64(add_rows),
        open_add_q=_cat_i8(add_qs),
        open_hold_row=_cat_i64(hold_rows),
        open_hold_q=_cat_i8(hold_qs),
        max_legs=max_legs,
        usd_per_pt=float(env_cfg.usd_per_pt_001),
        mtf_hard_block=mtf_blk,
        max_spread_pts=max_spr,
        be_trigger_min_pts=float(mask_cfg.be_trigger_min_pts),
        be_trigger_atr_mult=float(mask_cfg.be_trigger_atr_mult),
        dd_budget_floor=float(mask_cfg.dd_budget_floor),
        min_scale_gap_sec=float(mask_cfg.min_scale_gap_sec),
        anti_martingale_atr_mult=float(mask_cfg.anti_martingale_atr_mult),
    )


def sample_offline_bc_batch(
    pools: OfflineBcPools,
    batch_size: int,
    rng: np.random.Generator,
    flat_frac: float = 0.50,
    flat_act_share: float = 0.30,
    open_exit_share: float = 0.35,
    open_add_share: float = 0.10,
    obs_noise: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample a stratified `(obs [B, 55], mask [B, 6], dp_adv [B, 6])` minibatch directly
    from full-corpus `OfflineBcPools` with EXACT 50/50 `BUY`/`SELL` symmetry on flat
    active states, exact `obs[:, 49] = 6.0` on flat, realistic `Stream C` portfolio
    features on open states, and Gaussian `obs_noise` strictly on market cols `0..40`.
    """
    b = int(batch_size)
    n_flat = int(round(b * float(np.clip(flat_frac, 0.0, 1.0))))
    n_open = b - n_flat

    # Exact 50/50 BUY/SELL split on flat active states
    n_flat_act_half = int(round(0.5 * n_flat * float(np.clip(flat_act_share, 0.0, 1.0))))
    n_buy = n_flat_act_half if pools.flat_buy_idx.size > 0 else 0
    n_sell = n_flat_act_half if pools.flat_sell_idx.size > 0 else 0
    if n_buy == 0 or n_sell == 0:
        n_buy = 0
        n_sell = 0
    if n_buy + n_sell > n_flat:
        n_buy = n_flat // 2
        n_sell = n_buy
    n_fhold = n_flat - n_buy - n_sell

    # Open split: exit / add / hold
    n_oexit = int(round(n_open * float(np.clip(open_exit_share, 0.0, 1.0)))) if pools.open_exit_row.size > 0 else 0
    n_oadd = int(round(n_open * float(np.clip(open_add_share, 0.0, 1.0)))) if pools.open_add_row.size > 0 else 0
    if n_oexit + n_oadd > n_open:
        n_oadd = max(0, n_open - n_oexit)
    n_ohold = n_open - n_oexit - n_oadd

    rows = np.empty(b, dtype=np.int64)
    qs = np.zeros(b, dtype=np.int8)
    is_add_sample = np.zeros(b, dtype=np.bool_)
    cur = 0

    def _pick_idx(arr: np.ndarray, k: int) -> np.ndarray:
        return arr[rng.integers(0, arr.size, size=k)]

    if n_buy > 0:
        rows[cur : cur + n_buy] = _pick_idx(pools.flat_buy_idx, n_buy)
        cur += n_buy
    if n_sell > 0:
        rows[cur : cur + n_sell] = _pick_idx(pools.flat_sell_idx, n_sell)
        cur += n_sell
    if n_fhold > 0:
        src = pools.flat_hold_idx if pools.flat_hold_idx.size > 0 else pools.flat_buy_idx
        rows[cur : cur + n_fhold] = _pick_idx(src, n_fhold)
        cur += n_fhold

    if n_oexit > 0:
        sel = rng.integers(0, pools.open_exit_row.size, size=n_oexit)
        rows[cur : cur + n_oexit] = pools.open_exit_row[sel]
        qs[cur : cur + n_oexit] = pools.open_exit_q[sel]
        cur += n_oexit
    if n_oadd > 0:
        sel = rng.integers(0, pools.open_add_row.size, size=n_oadd)
        rows[cur : cur + n_oadd] = pools.open_add_row[sel]
        qs[cur : cur + n_oadd] = pools.open_add_q[sel]
        is_add_sample[cur : cur + n_oadd] = True
        cur += n_oadd
    if n_ohold > 0:
        if pools.open_hold_row.size > 0:
            sel = rng.integers(0, pools.open_hold_row.size, size=n_ohold)
            rows[cur : cur + n_ohold] = pools.open_hold_row[sel]
            qs[cur : cur + n_ohold] = pools.open_hold_q[sel]
        else:
            sel = rng.integers(0, pools.open_exit_row.size, size=n_ohold)
            rows[cur : cur + n_ohold] = pools.open_exit_row[sel]
            qs[cur : cur + n_ohold] = pools.open_exit_q[sel]
        cur += n_ohold

    obs = np.zeros((b, OBS_DIM), dtype=np.float32)
    mf = np.clip(pools.market_feats[rows], -10.0, 10.0)
    if obs_noise > 0.0:
        mf = mf + rng.normal(0.0, obs_noise, size=mf.shape).astype(np.float32)
        mf = np.clip(mf, -10.0, 10.0)
    obs[:, :MARKET_FEAT_DIM] = mf

    atr_v = np.maximum(pools.atr_m1_f[rows].astype(np.float64), 1e-6)
    mtf_v = pools.mtf_signed[rows].astype(np.float64)
    spr_v = pools.spread_eff[rows].astype(np.float64)
    spr_ok = spr_v <= pools.max_spread_pts

    dd_lo = max(pools.dd_budget_floor + 0.05, 0.25)
    dd_hi = 1.0
    rem_dd = rng.uniform(dd_lo, dd_hi, size=b)

    is_open = qs != 0
    is_flat = ~is_open
    side = np.sign(qs).astype(np.float64)
    n_legs = np.abs(qs).astype(np.float64)

    # Flat defaults matching `btc_rl_env._build_obs_nb` exactly!
    obs[:, 49] = 6.0  # min_sl_dist_atr when flat
    obs[:, 53] = rem_dd.astype(np.float32)

    mask = np.zeros((b, N_ACTIONS), dtype=np.bool_)
    mask[:, ACTION_HOLD] = True

    # Flat masks (dd_ok=True since rem_dd >= dd_lo > dd_budget_floor, cd_ok=True)
    mask[is_flat, ACTION_BUY] = spr_ok[is_flat] & (mtf_v[is_flat] > -pools.mtf_hard_block)
    mask[is_flat, ACTION_SELL] = spr_ok[is_flat] & (mtf_v[is_flat] < pools.mtf_hard_block)

    # Open Stream C synthesis & exact mask rules
    n_op_cnt = int(np.sum(is_open))
    if n_op_cnt > 0:
        op_idx = np.flatnonzero(is_open)
        sd_op = side[op_idx]
        nl_op = n_legs[op_idx]
        atr_op = atr_v[op_idx]
        mtf_op = mtf_v[op_idx]
        spr_ok_op = spr_ok[op_idx]
        add_op = is_add_sample[op_idx]

        # Realistic unrealized P&L in ATR units
        net_upnl = np.clip(rng.normal(0.0, 0.9, size=n_op_cnt), -3.5, 3.5)
        spread_leg = np.where(nl_op >= 2.0, rng.uniform(0.0, 0.8, size=n_op_cnt), 0.0)
        best_upnl = np.clip(net_upnl + spread_leg, -6.0, 6.0)
        worst_upnl = np.clip(net_upnl - spread_leg, -6.0, 6.0)
        # Ensure sampled ADD targets always satisfy anti-martingale mask
        if np.any(add_op):
            am_floor = -float(pools.anti_martingale_atr_mult) + 0.05
            shift = np.maximum(0.0, am_floor - worst_upnl[add_op])
            net_upnl[add_op] = np.clip(net_upnl[add_op] + shift, -6.0, 6.0)
            best_upnl[add_op] = np.clip(best_upnl[add_op] + shift, -6.0, 6.0)
            worst_upnl[add_op] = np.clip(worst_upnl[add_op] + shift, -6.0, 6.0)

        mfe_atr = np.clip(np.maximum(0.0, net_upnl) + rng.exponential(0.5, size=n_op_cnt), 0.0, 8.0)
        denom_pts = nl_op * atr_op
        mfe_usd = mfe_atr * denom_pts * pools.usd_per_pt
        curr_usd = net_upnl * denom_pts * pools.usd_per_pt
        gb_frac = np.where(
            mfe_usd >= 0.25,
            np.clip((mfe_usd - np.maximum(0.0, curr_usd)) / np.maximum(mfe_usd, 1e-9), 0.0, 1.0),
            0.0,
        )

        # Random BE-locked fraction consistent with n_legs
        be_k = np.floor(rng.uniform(0.0, nl_op + 0.99, size=n_op_cnt))
        # Keep most open states unlocked so LOCK_BE_SL / exits remain well covered
        unlock_mask = rng.random(size=n_op_cnt) < 0.70
        be_k = np.where(unlock_mask, 0.0, be_k)
        be_frac = np.clip(be_k / np.maximum(nl_op, 1.0), 0.0, 1.0)

        min_sl_atr = np.where(
            be_frac > 0.0,
            rng.uniform(0.15, 1.5, size=n_op_cnt),
            rng.uniform(0.30, 4.0, size=n_op_cnt),
        )
        age_sec = np.exp(rng.uniform(np.log(2.0), np.log(900.0), size=n_op_cnt))
        if np.any(add_op):
            min_gap = max(2.0, float(pools.min_scale_gap_sec))
            age_sec[add_op] = np.maximum(age_sec[add_op], min_gap)
        time_norm = np.minimum(2.0, np.log1p(age_sec) / np.log1p(1800.0))

        obs[op_idx, 41] = sd_op.astype(np.float32)
        obs[op_idx, 42] = (nl_op / max(float(pools.max_legs), 1.0)).astype(np.float32)
        obs[op_idx, 43] = be_frac.astype(np.float32)
        obs[op_idx, 44] = net_upnl.astype(np.float32)
        obs[op_idx, 45] = best_upnl.astype(np.float32)
        obs[op_idx, 46] = worst_upnl.astype(np.float32)
        obs[op_idx, 47] = mfe_atr.astype(np.float32)
        obs[op_idx, 48] = gb_frac.astype(np.float32)
        obs[op_idx, 49] = np.clip(min_sl_atr, 0.0, 6.0).astype(np.float32)
        obs[op_idx, 50] = time_norm.astype(np.float32)
        obs[op_idx, 51] = 0.0
        obs[op_idx, 52] = 0.0
        obs[op_idx, 54] = np.clip(sd_op * mtf_op, -1.0, 1.0).astype(np.float32)

        # Open masks matching `btc_rl_env._compute_mask_nb`
        scale_ok = (age_sec >= pools.min_scale_gap_sec) & (
            worst_upnl >= (-pools.anti_martingale_atr_mult)
        )
        can_add = (nl_op < pools.max_legs) & spr_ok_op & scale_ok
        mask[op_idx, ACTION_BUY] = can_add & (sd_op > 0.0) & (mtf_op > -pools.mtf_hard_block)
        mask[op_idx, ACTION_SELL] = can_add & (sd_op < 0.0) & (mtf_op < pools.mtf_hard_block)
        mask[op_idx, ACTION_CLOSE_ALL] = True
        be_trig = np.maximum(pools.be_trigger_min_pts, pools.be_trigger_atr_mult * atr_op)
        mask[op_idx, ACTION_LOCK_BE_SL] = (be_frac < 1.0) & ((best_upnl * atr_op) >= be_trig)
        mask[op_idx, ACTION_CUT_WORST] = nl_op >= 2.0

    q_idx = np.clip(qs.astype(np.int64) + 3, 0, 6)
    dp_adv_batch = pools.dp_adv[rows, q_idx].copy()
    return obs, mask, dp_adv_batch
