#!/usr/bin/env python3
"""
cfr_grpo_models.py — Shared 4-Column 15s Radar + Deep-L2 Lead-Lag Feature Engine,
Pessimistic 1s Action Simulator, CFR+ (Regret Matching+), Online Present-Tense CFR+ Tracker,
and PyTorch GPU GRPO (Group Relative Policy Optimization) Tactician.

Actions (4-way strategic choice at every 15s impulse):
  0 = WAIT           (skip toxic / choppy / low-edge impulse)
  1 = EARLY_HARVEST  (28-40c micro-harvest + early wrong-way cut)
  2 = MCTS_EXIT      (short-term Student-t(4) MCTS exit every 5s)
  3 = RAID_2LEG      (0.01 scout + Pattern A/B 2nd 0.01 leg + basket harvest, risk <= -$1.20)
"""
from __future__ import annotations

import collections
import math
import sys
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy import LOT_SIZE
from wingman_academy.lab_f_mcts_rearguard_shield import _cvar95_inplace, _rand_student_t4

ACTION_NAMES: Tuple[str, ...] = ("WAIT", "EARLY_HARVEST", "MCTS_EXIT", "RAID_2LEG")
N_ACTIONS = 4
N_FEATURES_4COL = 24
N_INFOSETS = 108  # lead[3] * flow[3] * radar[3] * tremor[2] * spread[2]

FEAT_NAMES_4COL: Tuple[str, ...] = (
    "lead_basis_dev_s",
    "basis_delta_5s_s",
    "fut_ret_5s_s",
    "fut_ret_15s_s",
    "fut_ret_60s_s",
    "cvd_5s_s",
    "cvd_15s_s",
    "cvd_60s_s",
    "obi_near_s",
    "obi_mid_s",
    "obi_deep_s",
    "deep_book_skew_s",
    "wall_skew_s",
    "liq_net_30s_s",
    "spoof_abs",
    "absorption_s",
    "tcn_short_e_s",
    "tcn_slope_s",
    "smc_short_e_s",
    "ret_1m_atr_s",
    "ema3_8_1m_s",
    "er_20",
    "tremor_score",
    "spread_norm",
)


def _sf(v: Any, default: float = 0.0) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except Exception:
        return default


def propose_15s_impulse_dir(
    basis_dev_usd: float,
    fut_ret_15s: float,
    cvd_15s_btc: float,
    obi_0_25: float,
    deep_book_skew: float,
    mean_tcn_short_e: float,
    mean_smc_short_e: float,
    ic_spread: float,
    is_shock: bool,
    spoof_pull_score: float,
    has_l2: bool = True,
    thr: float = 0.08,
) -> Tuple[int, float]:
    """
    Fast causal 4-column impulse direction proposal.
    Returns `(direction in {-1, 0, +1}, impulse_score)`.
    """
    if _sf(ic_spread, 99.0) > 8.5 or bool(is_shock) or abs(_sf(spoof_pull_score, 0.0)) >= 0.35:
        return (0, 0.0)

    rad_imp = 0.55 * math.tanh(_sf(mean_tcn_short_e) * 10.0) + 0.45 * math.tanh(_sf(mean_smc_short_e) * 10.0)
    if has_l2:
        l2_imp = (
            0.32 * math.tanh(_sf(fut_ret_15s) / 16.0)
            + 0.24 * math.tanh(_sf(basis_dev_usd) / 6.0)
            + 0.22 * math.tanh(_sf(cvd_15s_btc) / 7.0)
            + 0.12 * float(np.clip(_sf(obi_0_25), -1.0, 1.0))
            + 0.10 * float(np.clip(_sf(deep_book_skew), -1.0, 1.0))
        )
        imp = 0.70 * l2_imp + 0.30 * rad_imp
    else:
        imp = rad_imp

    if imp >= thr:
        return (1, float(imp))
    if imp <= -thr:
        return (-1, float(imp))
    return (0, float(imp))


def build_4col_15s_features(
    side: int,
    basis_dev_usd: float,
    basis_delta_5s: float,
    fut_ret_5s: float,
    fut_ret_15s: float,
    fut_ret_60s: float,
    cvd_5s_btc: float,
    cvd_15s_btc: float,
    cvd_60s_btc: float,
    obi_0_25: float,
    obi_25_150: float,
    obi_150_500: float,
    deep_book_skew: float,
    wall_skew: float,
    liq_net_30s_usd: float,
    spoof_pull_score: float,
    absorption_score: float,
    tcn_short_e: float,
    tcn_slope: float,
    smc_short_e: float,
    ret_1m_atr: float,
    ema3_8_1m_atr: float,
    er_20: float,
    tremor_score: float,
    ic_spread: float,
) -> np.ndarray:
    """
    Build exact 24-dim symmetrical feature vector aligned to candidate `side` (+1/-1).
    Shared identically between offline LAB-I and live 15s tactical runner.
    """
    d = 1.0 if int(side) >= 0 else -1.0
    vec = np.array(
        [
            (_sf(basis_dev_usd) * d) / 10.0,
            (_sf(basis_delta_5s) * d) / 5.0,
            (_sf(fut_ret_5s) * d) / 15.0,
            (_sf(fut_ret_15s) * d) / 25.0,
            (_sf(fut_ret_60s) * d) / 50.0,
            (_sf(cvd_5s_btc) * d) / 5.0,
            (_sf(cvd_15s_btc) * d) / 12.0,
            (_sf(cvd_60s_btc) * d) / 30.0,
            _sf(obi_0_25) * d,
            _sf(obi_25_150) * d,
            _sf(obi_150_500) * d,
            _sf(deep_book_skew) * d,
            _sf(wall_skew) * d,
            (_sf(liq_net_30s_usd) * d) / 50000.0,
            abs(_sf(spoof_pull_score)),
            _sf(absorption_score) * d,
            _sf(tcn_short_e) * d * 4.0,
            _sf(tcn_slope) * d * 4.0,
            _sf(smc_short_e) * d * 4.0,
            _sf(ret_1m_atr) * d,
            _sf(ema3_8_1m_atr) * d,
            _sf(er_20),
            _sf(tremor_score),
            _sf(ic_spread) / 10.0,
        ],
        dtype=np.float32,
    )
    return np.clip(np.nan_to_num(vec, nan=0.0, posinf=4.0, neginf=-4.0), -4.0, 4.0)


def compute_infoset_id(x24: np.ndarray) -> int:
    """
    Discretize 24-dim feature vector into `N_INFOSETS = 108` strategic CFR+ information sets:
      lead_tier[3] * flow_tier[3] * radar_tier[3] * tremor_tier[2] * spread_tier[2]
    """
    lead = 0.55 * float(x24[0]) + 0.45 * float(x24[3])
    flow = 0.50 * float(x24[6]) + 0.25 * float(x24[8]) + 0.25 * float(x24[11])
    radar = 0.50 * float(x24[16]) + 0.35 * float(x24[18]) + 0.15 * float(x24[19])
    trem = float(x24[22])
    spr = float(x24[23]) * 10.0

    lt = 2 if lead >= 0.30 else (1 if lead >= -0.10 else 0)
    ft = 2 if flow >= 0.25 else (1 if flow >= -0.10 else 0)
    rt = 2 if radar >= 0.10 else (1 if radar >= -0.05 else 0)
    tt = 1 if trem >= 0.55 else 0
    st = 1 if spr >= 6.0 else 0

    return ((((lt * 3 + ft) * 3 + rt) * 2 + tt) * 2 + st)


def compute_infoset_ids_batch(X: np.ndarray) -> np.ndarray:
    lead = 0.55 * X[:, 0] + 0.45 * X[:, 3]
    flow = 0.50 * X[:, 6] + 0.25 * X[:, 8] + 0.25 * X[:, 11]
    radar = 0.50 * X[:, 16] + 0.35 * X[:, 18] + 0.15 * X[:, 19]
    trem = X[:, 22]
    spr = X[:, 23] * 10.0

    lt = np.where(lead >= 0.30, 2, np.where(lead >= -0.10, 1, 0)).astype(np.int32)
    ft = np.where(flow >= 0.25, 2, np.where(flow >= -0.10, 1, 0)).astype(np.int32)
    rt = np.where(radar >= 0.10, 2, np.where(radar >= -0.05, 1, 0)).astype(np.int32)
    tt = (trem >= 0.55).astype(np.int32)
    st = (spr >= 6.0).astype(np.int32)
    return ((((lt * 3 + ft) * 3 + rt) * 2 + tt) * 2 + st).astype(np.int32)


# ---------------------------------------------------------------------------
# Fast Numba Student-t(4) Short-Term MCTS Exit Evaluator (shared live & offline)
# ---------------------------------------------------------------------------
@njit(cache=False)
def mcts_short_exit_decision_nb(
    cur_pts: float,
    stop_pts: float,
    sigma_5s: float,
    drift_5s: float,
    rem_steps: int,
    seed: int,
) -> int:
    """
    Fast 36-rollout × <=10-step (5s steps) Student-t(4) MCTS exit evaluator.
    Returns:
      0 = EXIT_NOW
      1 = TIGHT_LOCK (raise stop to cur_pts - 12 pt)
      2 = HOLD_RUN
    """
    n_steps = rem_steps if rem_steps >= 1 else 1
    if n_steps > 10:
        n_steps = 10
    n_roll = 36
    sig = sigma_5s if sigma_5s >= 4.0 else 4.0
    tp_run = 115.0
    tp_lock = 65.0
    lock_stop = cur_pts - 12.0
    if lock_stop < stop_pts:
        lock_stop = stop_pts
    if lock_stop > cur_pts - 4.0:
        lock_stop = cur_pts - 4.0

    r_lock = np.empty(n_roll, dtype=np.float64)
    r_hold = np.empty(n_roll, dtype=np.float64)
    state = seed if seed != 0 else 9001

    for k in range(n_roll):
        p_l = cur_pts
        p_h = cur_pts
        dl = False
        dh = False
        vl = cur_pts
        vh = cur_pts
        for _ in range(n_steps):
            z, state = _rand_student_t4(state)
            step = drift_5s + sig * z
            if not dl:
                p_l += step
                if p_l <= lock_stop:
                    vl = lock_stop
                    dl = True
                elif p_l >= tp_lock:
                    vl = tp_lock
                    dl = True
            if not dh:
                p_h += step
                if p_h <= stop_pts:
                    vh = stop_pts
                    dh = True
                elif p_h >= tp_run:
                    vh = tp_run
                    dh = True
            if dl and dh:
                break
        r_lock[k] = vl if dl else p_l
        r_hold[k] = vh if dh else p_h

    sum_l = 0.0
    sum_h = 0.0
    drop_l = np.empty(n_roll, dtype=np.float64)
    drop_h = np.empty(n_roll, dtype=np.float64)
    for k in range(n_roll):
        sum_l += r_lock[k]
        sum_h += r_hold[k]
        d1 = r_lock[k] - cur_pts
        d2 = r_hold[k] - cur_pts
        drop_l[k] = d1 if d1 < 0.0 else 0.0
        drop_h[k] = d2 if d2 < 0.0 else 0.0

    _, cvar_l = _cvar95_inplace(drop_l, n_roll)
    _, cvar_h = _cvar95_inplace(drop_h, n_roll)
    obj_exit = cur_pts
    obj_lock = (sum_l / float(n_roll)) - 0.30 * abs(cvar_l)
    obj_hold = (sum_h / float(n_roll)) - 0.30 * abs(cvar_h)

    if obj_exit > obj_lock and obj_exit > obj_hold:
        return 0
    if obj_lock >= obj_hold:
        return 1
    return 2


# ---------------------------------------------------------------------------
# Numba 1s Pessimistic Outcome Simulator for Actions 1, 2, 3
# ---------------------------------------------------------------------------
@njit(cache=False)
def eval_15s_action_1s_nb(
    ts: np.ndarray,
    bid: np.ndarray,
    ask: np.ndarray,
    l2_flow: np.ndarray,     # unsigned (+bull / -bear) L2 flow impulse [-1..1]
    rad_edge: np.ndarray,    # unsigned (+bull / -bear) Radar edge [-1..1]
    tremor: np.ndarray,      # [0..1]
    i0: int,
    side: int,
    act_id: int,             # 1=EARLY_HARVEST, 2=MCTS_EXIT, 3=RAID_2LEG
    lot_size: float = LOT_SIZE,
    max_gap_sec: int = 20,
) -> Tuple[float, int, int, int]:
    """
    Strictly pessimistic 1s simulation on real IC Markets `bid / ask`.
    SL / locked stop checked strictly BEFORE TP, add-on, and trail arming.

    Returns: `(net_usd, exit_idx, legs_filled, exit_code)`
      exit_code: 0=SL, 1=TP, 2=HARVEST/TRAIL, 3=EARLY_CUT, 4=MCTS_EXIT, 5=TIMEOUT, 6=GAP
    """
    n = len(ts)
    if i0 >= n - 1:
        return 0.0, i0, 1, 5
    ent1 = ask[i0] if side == 1 else bid[i0]
    t0 = ts[i0]
    fs = float(side)

    if act_id == 1:
        # EARLY_HARVEST: 28-40c micro-harvest + early wrong-way cut
        stop_pts = -85.0
        peak_pts = 0.0
        j = i0 + 1
        while j < n:
            if ts[j] - ts[j - 1] > max_gap_sec:
                px_c = bid[j - 1] if side == 1 else ask[j - 1]
                return (px_c - ent1) * fs * lot_size, j - 1, 1, 6
            dt = ts[j] - t0
            cur_pts = ((bid[j] - ent1) if side == 1 else (ent1 - ask[j]))
            # 1) Stop / locked micro-trail FIRST
            if cur_pts <= stop_pts:
                ec = 2 if stop_pts > 0.0 else 0
                return cur_pts * lot_size, j, 1, ec
            # 2) TP +$0.40
            if cur_pts >= 40.0:
                return cur_pts * lot_size, j, 1, 1
            # 3) Instant danger harvest (>= +26c + Doji/Tremor or L2 flow flip)
            flow_s = l2_flow[j] * fs
            if cur_pts >= 26.0 and (tremor[j] >= 0.65 or flow_s < -0.15):
                return cur_pts * lot_size, j, 1, 2
            # 4) Early wrong-way cut @ >= 45s
            if dt >= 45.0 and cur_pts <= -38.0 and flow_s < -0.20:
                return cur_pts * lot_size, j, 1, 3
            # 5) Timeout 180s
            if dt >= 180.0:
                return cur_pts * lot_size, j, 1, 5
            # 6) Arm tight 8pt micro-trail after >= +28pt
            if cur_pts > peak_pts:
                peak_pts = cur_pts
            if peak_pts >= 28.0:
                cand = peak_pts - 8.0
                if cand > stop_pts:
                    stop_pts = cand
            j += 1
        px_c = bid[n - 1] if side == 1 else ask[n - 1]
        return (px_c - ent1) * fs * lot_size, n - 1, 1, 5

    elif act_id == 2:
        # MCTS_EXIT: short-term Student-t(4) MCTS exit evaluated every 5s after 15s
        stop_pts = -95.0
        peak_pts = 0.0
        last_mcts_dt = 0.0
        j = i0 + 1
        while j < n:
            if ts[j] - ts[j - 1] > max_gap_sec:
                px_c = bid[j - 1] if side == 1 else ask[j - 1]
                return (px_c - ent1) * fs * lot_size, j - 1, 1, 6
            dt = ts[j] - t0
            cur_pts = ((bid[j] - ent1) if side == 1 else (ent1 - ask[j]))
            # 1) Stop FIRST
            if cur_pts <= stop_pts:
                ec = 2 if stop_pts > 0.0 else 0
                return cur_pts * lot_size, j, 1, ec
            # 2) Max TP +115pt
            if cur_pts >= 115.0:
                return cur_pts * lot_size, j, 1, 1
            # 3) Timeout 240s
            if dt >= 240.0:
                return cur_pts * lot_size, j, 1, 5
            # 4) MCTS every 5s (dt >= 15s)
            if dt >= 15.0 and (dt - last_mcts_dt) >= 5.0:
                last_mcts_dt = dt
                flow_s = l2_flow[j] * fs
                rad_s = rad_edge[j] * fs
                drift = (0.65 * flow_s + 0.35 * rad_s) * 14.0
                sig_5s = 12.0 * (1.0 + 0.55 * tremor[j])
                rem_s = int((240.0 - dt) // 5.0) + 1
                dec = mcts_short_exit_decision_nb(cur_pts, stop_pts, sig_5s, drift, rem_s, 3101 + i0 + int(dt))
                if dec == 0:
                    if cur_pts >= 22.0 or (dt >= 30.0 and cur_pts <= -32.0 and drift < 0.0):
                        return cur_pts * lot_size, j, 1, 4
                elif dec == 1 and cur_pts >= 24.0:
                    cand = cur_pts - 12.0
                    if cand > stop_pts:
                        stop_pts = cand
            # 5) Peak update
            if cur_pts > peak_pts:
                peak_pts = cur_pts
            j += 1
        px_c = bid[n - 1] if side == 1 else ask[n - 1]
        return (px_c - ent1) * fs * lot_size, n - 1, 1, 5

    else:
        # RAID_2LEG (act_id == 3): 0.01 scout + Pattern A/B 2nd 0.01 leg + basket harvest
        has_l2 = False
        ent2 = 0.0
        min1 = 0.0
        peak_u = 0.0
        stop_u = -0.95  # single leg cap; widened to -1.20 max when 2nd leg joins (<= -$1.80)
        j = i0 + 1
        while j < n:
            if ts[j] - ts[j - 1] > max_gap_sec:
                px_c = bid[j - 1] if side == 1 else ask[j - 1]
                u = (px_c - ent1) * fs * lot_size
                if has_l2:
                    u += (px_c - ent2) * fs * lot_size
                return u, j - 1, 2 if has_l2 else 1, 6
            dt = ts[j] - t0
            c1 = ((bid[j] - ent1) if side == 1 else (ent1 - ask[j]))
            c2 = ((bid[j] - ent2) if side == 1 else (ent2 - ask[j])) if has_l2 else 0.0
            cur_u = (c1 + c2) * lot_size
            nl = 2 if has_l2 else 1

            # 1) Basket stop FIRST (strictly bounded <= -$1.20!)
            if cur_u <= stop_u:
                ec = 2 if stop_u > 0.0 else 0
                return cur_u, j, nl, ec
            # 2) Basket TP
            tp_u = 0.75 if has_l2 else 0.45
            if cur_u >= tp_u:
                return cur_u, j, nl, 1
            # 3) Early basket cut
            flow_s = l2_flow[j] * fs
            if dt >= 50.0 and cur_u <= -0.55 and flow_s < -0.20:
                return cur_u, j, nl, 3
            # 4) Timeout 210s
            if dt >= 210.0:
                return cur_u, j, nl, 5
            # 5) 2nd leg add-on (Pattern A or Pattern B) within 45s in clean low-tremor state
            if (not has_l2) and dt <= 45.0 and tremor[j] < 0.55 and (ask[j] - bid[j]) <= 7.5:
                pat_a = c1 >= 16.0
                pat_b = (min1 <= -12.0) and (c1 >= 4.0) and (flow_s > 0.10)
                if pat_a or pat_b:
                    has_l2 = True
                    ent2 = ask[j] if side == 1 else bid[j]
                    stop_u = -1.20
            # 6) Track peak & tight basket profit lock
            if c1 < min1:
                min1 = c1
            if cur_u > peak_u:
                peak_u = cur_u
            arm_u = 0.44 if has_l2 else 0.28
            if peak_u >= arm_u:
                cand_u = peak_u - 0.14
                if cand_u > stop_u:
                    stop_u = cand_u
            j += 1
        px_c = bid[n - 1] if side == 1 else ask[n - 1]
        u = (px_c - ent1) * fs * lot_size
        if has_l2:
            u += (px_c - ent2) * fs * lot_size
        return u, n - 1, 2 if has_l2 else 1, 5


@njit(cache=False)
def label_15s_matrix_nb(
    ts: np.ndarray,
    bid: np.ndarray,
    ask: np.ndarray,
    l2_flow: np.ndarray,
    rad_edge: np.ndarray,
    tremor: np.ndarray,
    cand_i0: np.ndarray,
    cand_side: np.ndarray,
    lot_size: float = LOT_SIZE,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute exact counterfactual payoff matrix `U` of shape `(M, 4)`:
      col 0 = WAIT (0.0)
      col 1 = EARLY_HARVEST
      col 2 = MCTS_EXIT
      col 3 = RAID_2LEG
    and exit index matrix `EX` of shape `(M, 4)`.
    """
    m = len(cand_i0)
    U = np.zeros((m, 4), dtype=np.float32)
    EX = np.zeros((m, 4), dtype=np.int64)
    for k in range(m):
        i0 = cand_i0[k]
        sd = cand_side[k]
        EX[k, 0] = i0
        for a in range(1, 4):
            u, ej, _, _ = eval_15s_action_1s_nb(
                ts, bid, ask, l2_flow, rad_edge, tremor, i0, sd, a, lot_size, 20
            )
            U[k, a] = float(u)
            EX[k, a] = ej
    return U, EX


# ---------------------------------------------------------------------------
# CFR+ (Counterfactual Regret Minimization / Regret Matching+) Tactician
# ---------------------------------------------------------------------------
class CFRPlusTactician:
    """
    Tabular CFR+ over `108` 4-column strategic infosets + global marginal fallback.
    Learns equilibrium probability distribution over `{WAIT, EARLY_HARVEST, MCTS_EXIT, RAID_2LEG}`.
    """

    def __init__(self, n_infosets: int = N_INFOSETS, n_actions: int = N_ACTIONS, min_samples: int = 25) -> None:
        self.n_infosets = int(n_infosets)
        self.n_actions = int(n_actions)
        self.min_samples = int(min_samples)
        self.counts = np.zeros(self.n_infosets, dtype=np.int64)
        self.strategy = np.full((self.n_infosets, self.n_actions), 1.0 / self.n_actions, dtype=np.float64)
        self.global_strategy = np.full(self.n_actions, 1.0 / self.n_actions, dtype=np.float64)

    @staticmethod
    def _solve_cfr_plus_1d(u_mat: np.ndarray, n_iters: int = 200) -> np.ndarray:
        """Exact CFR+ (Regret Matching+ with linear iteration averaging) on `(N, A)` payoffs."""
        n_a = u_mat.shape[1]
        mean_u = np.mean(u_mat, axis=0).astype(np.float64)
        regrets = np.zeros(n_a, dtype=np.float64)
        strat_sum = np.zeros(n_a, dtype=np.float64)
        for t in range(1, n_iters + 1):
            pos = np.maximum(0.0, regrets)
            s = float(pos.sum())
            sigma = (pos / s) if s > 1e-12 else np.full(n_a, 1.0 / n_a, dtype=np.float64)
            ev = float(np.dot(sigma, mean_u))
            regrets = np.maximum(0.0, regrets + (mean_u - ev))
            strat_sum += float(t) * sigma
        tot = float(strat_sum.sum())
        return (strat_sum / tot) if tot > 1e-12 else np.full(n_a, 1.0 / n_a, dtype=np.float64)

    def fit(self, X24: np.ndarray, U4: np.ndarray, n_iters: int = 200) -> "CFRPlusTactician":
        ids = compute_infoset_ids_batch(X24)
        self.global_strategy = self._solve_cfr_plus_1d(U4, n_iters=n_iters)
        self.counts.fill(0)
        for i in range(self.n_infosets):
            m = ids == i
            cnt = int(m.sum())
            self.counts[i] = cnt
            if cnt >= self.min_samples:
                self.strategy[i] = self._solve_cfr_plus_1d(U4[m], n_iters=n_iters)
            else:
                # Empirical Bayes shrinkage towards global CFR+ strategy
                if cnt > 0:
                    local_pi = self._solve_cfr_plus_1d(U4[m], n_iters=n_iters)
                    w = float(cnt) / float(cnt + self.min_samples)
                    self.strategy[i] = w * local_pi + (1.0 - w) * self.global_strategy
                else:
                    self.strategy[i] = self.global_strategy.copy()
        return self

    def predict_probs(self, X24: np.ndarray) -> np.ndarray:
        if X24.ndim == 1:
            return self.strategy[compute_infoset_id(X24)].copy()
        ids = compute_infoset_ids_batch(X24)
        return self.strategy[ids].copy()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_infosets": self.n_infosets,
            "n_actions": self.n_actions,
            "min_samples": self.min_samples,
            "counts": self.counts.tolist(),
            "strategy": self.strategy.tolist(),
            "global_strategy": self.global_strategy.tolist(),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CFRPlusTactician":
        obj = cls(int(d["n_infosets"]), int(d["n_actions"]), int(d.get("min_samples", 25)))
        obj.counts = np.array(d["counts"], dtype=np.int64)
        obj.strategy = np.array(d["strategy"], dtype=np.float64)
        obj.global_strategy = np.array(d["global_strategy"], dtype=np.float64)
        return obj


class OnlinePresentCFRTracker:
    """
    Present-tense `30-minute` Online CFR+ (Regret Matching+) adapter.
    Tracks counterfactual payoffs `(ts, u_vec[4])` on the most recent 30 minutes of REAL market
    behavior so the Wingman shifts weight immediately toward whichever tactic works RIGHT NOW
    (or WAIT if the current terrain is toxic).
    """

    def __init__(self, window_sec: float = 1800.0, decay_half_life_sec: float = 600.0, n_actions: int = N_ACTIONS) -> None:
        self.window_sec = float(window_sec)
        self.decay_half_life_sec = float(decay_half_life_sec)
        self.n_actions = int(n_actions)
        self._buf: Deque[Tuple[float, np.ndarray]] = collections.deque(maxlen=400)

    def update(self, ts: float, u_vec4: np.ndarray) -> None:
        arr = np.asarray(u_vec4, dtype=np.float64)
        if arr.shape != (self.n_actions,) or not np.all(np.isfinite(arr)):
            return
        self._buf.append((float(ts), arr.copy()))
        self._prune(float(ts))

    def _prune(self, now_ts: float) -> None:
        cutoff = float(now_ts) - self.window_sec
        while self._buf and self._buf[0][0] < cutoff:
            self._buf.popleft()

    def live_weights(self, now_ts: float) -> Tuple[np.ndarray, int]:
        self._prune(float(now_ts))
        n = len(self._buf)
        if n < 3:
            return (np.full(self.n_actions, 1.0 / self.n_actions, dtype=np.float64), n)
        lam = math.log(2.0) / max(self.decay_half_life_sec, 60.0)
        ws = np.empty(n, dtype=np.float64)
        us = np.empty((n, self.n_actions), dtype=np.float64)
        for i, (t, u) in enumerate(self._buf):
            ws[i] = math.exp(-lam * max(0.0, float(now_ts) - t))
            us[i] = u
        ws_sum = float(ws.sum())
        if ws_sum <= 1e-12:
            return (np.full(self.n_actions, 1.0 / self.n_actions, dtype=np.float64), n)
        mean_u = np.sum(us * ws[:, None], axis=0) / ws_sum
        # Run 60 CFR+ iterations on recency-weighted present-tense counterfactual means
        regrets = np.zeros(self.n_actions, dtype=np.float64)
        strat_sum = np.zeros(self.n_actions, dtype=np.float64)
        for t in range(1, 61):
            pos = np.maximum(0.0, regrets)
            s = float(pos.sum())
            sigma = (pos / s) if s > 1e-12 else np.full(self.n_actions, 1.0 / self.n_actions, dtype=np.float64)
            ev = float(np.dot(sigma, mean_u))
            regrets = np.maximum(0.0, regrets + (mean_u - ev))
            strat_sum += float(t) * sigma
        tot = float(strat_sum.sum())
        pi = (strat_sum / tot) if tot > 1e-12 else np.full(self.n_actions, 1.0 / self.n_actions, dtype=np.float64)
        return (pi, n)

    def blend_with_prior(self, prior_probs: np.ndarray, now_ts: float, max_alpha: float = 0.55) -> Tuple[np.ndarray, int, float]:
        w_live, n = self.live_weights(now_ts)
        # Smoothly ramp alpha from 0 (0 samples) -> max_alpha (>= 12 recent counterfactuals)
        alpha = float(max_alpha) * min(1.0, float(max(0, n - 2)) / 10.0)
        p = (1.0 - alpha) * np.asarray(prior_probs, dtype=np.float64) + alpha * w_live
        s = float(p.sum())
        return ((p / s) if s > 1e-12 else np.full(self.n_actions, 1.0 / self.n_actions), n, alpha)


# ---------------------------------------------------------------------------
# PyTorch GPU GRPO (Group Relative Policy Optimization) Tactician
# ---------------------------------------------------------------------------
class _GRPONet(nn.Module):
    def __init__(self, in_dim: int = N_FEATURES_4COL, n_actions: int = N_ACTIONS) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Linear(32, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GRPOTactician:
    """
    Critic-free PyTorch GPU Group Relative Policy Optimization over the 4 actions
    `{WAIT, EARLY_HARVEST, MCTS_EXIT, RAID_2LEG}` using exact within-state group advantages.
    """

    def __init__(self, in_dim: int = N_FEATURES_4COL, n_actions: int = N_ACTIONS, device: str = "cuda") -> None:
        self.in_dim = int(in_dim)
        self.n_actions = int(n_actions)
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        self.model = _GRPONet(self.in_dim, self.n_actions).to(self.device)
        self.mean_ = np.zeros(self.in_dim, dtype=np.float32)
        self.std_ = np.ones(self.in_dim, dtype=np.float32)

    def fit(
        self,
        X24: np.ndarray,
        U4: np.ndarray,
        epochs: int = 60,
        batch_size: int = 256,
        lr: float = 2e-3,
        clip_eps: float = 0.20,
        kl_beta: float = 0.02,
        seed: int = 42,
    ) -> "GRPOTactician":
        torch.manual_seed(seed)
        np.random.seed(seed)

        X = np.asarray(X24, dtype=np.float32)
        U = np.asarray(U4, dtype=np.float32)
        self.mean_ = X.mean(axis=0).astype(np.float32)
        self.std_ = np.maximum(X.std(axis=0), 1e-3).astype(np.float32)
        Xs = np.clip((X - self.mean_) / self.std_, -5.0, 5.0)

        # Exact GRPO within-state group advantage normalization
        g_mean = U.mean(axis=1, keepdims=True)
        g_std = U.std(axis=1, keepdims=True) + 0.05
        A = ((U - g_mean) / g_std).astype(np.float32)

        xt = torch.from_numpy(Xs).to(self.device)
        at = torch.from_numpy(A).to(self.device)
        n = xt.shape[0]
        # Reference uniform log-policy
        log_ref = math.log(1.0 / float(self.n_actions))

        self.model.train()
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-3)
        # Snapshot old policy probs once per 10 epochs for PPO-style clipped ratio
        with torch.no_grad():
            old_probs = F.softmax(self.model(xt), dim=-1).detach()

        for ep in range(epochs):
            if ep > 0 and ep % 10 == 0:
                self.model.eval()
                with torch.no_grad():
                    old_probs = F.softmax(self.model(xt), dim=-1).detach()
                self.model.train()

            perm = torch.randperm(n, device=self.device)
            for s in range(0, n, batch_size):
                idx = perm[s : s + batch_size]
                bx = xt[idx]
                ba = at[idx]
                bp_old = torch.clamp(old_probs[idx], min=1e-6)

                logits = self.model(bx)
                log_p = F.log_softmax(logits, dim=-1)
                p = torch.exp(log_p)
                ratio = p / bp_old
                surr1 = ratio * ba
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * ba
                # Maximize clipped group objective minus KL(pi || uniform)
                pg_obj = torch.minimum(surr1, surr2).sum(dim=-1).mean()
                kl = (p * (log_p - log_ref)).sum(dim=-1).mean()
                loss = -(pg_obj - kl_beta * kl)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                opt.step()

        self.model.eval()
        return self

    def predict_probs(self, X24: np.ndarray) -> np.ndarray:
        single = X24.ndim == 1
        X = np.asarray(X24[None, :] if single else X24, dtype=np.float32)
        Xs = np.clip((X - self.mean_) / self.std_, -5.0, 5.0)
        self.model.eval()
        with torch.no_grad():
            bx = torch.from_numpy(Xs).to(self.device)
            probs = F.softmax(self.model(bx), dim=-1).detach().cpu().numpy().astype(np.float64)
        return probs[0] if single else probs

    def to_state_dict(self) -> Dict[str, Any]:
        return {
            "in_dim": self.in_dim,
            "n_actions": self.n_actions,
            "mean": self.mean_.tolist(),
            "std": self.std_.tolist(),
            "state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
        }

    @classmethod
    def from_state_dict(cls, d: Dict[str, Any], device: str = "cpu") -> "GRPOTactician":
        obj = cls(int(d["in_dim"]), int(d["n_actions"]), device=device)
        obj.mean_ = np.array(d["mean"], dtype=np.float32)
        obj.std_ = np.array(d["std"], dtype=np.float32)
        obj.model.load_state_dict(d["state_dict"])
        obj.model.eval()
        return obj
