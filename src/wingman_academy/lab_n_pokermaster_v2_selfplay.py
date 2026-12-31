#!/usr/bin/env python3
"""
lab_n_pokermaster_v2_selfplay.py
================================
Lab N — Villámkezű Pókermester v2:
  - 24-dim kauzális kéztörténet megfigyelés (16 alap+póker + 8 memória/delta)
  - 7-dim folyamatos póker-tétméret és geometria (entry_lot 0.01..0.05, pb_lot 0.01..0.04, 0..5 gyűrű)
  - 10s villámkezű ütem + Poker Blind ante (nem ülhet lefagyva aktív piacon!)
  - Batched <2.5ms CPU Look-Ahead Tanács (TQC 50-kvantilis kritikus + Numba 32-path Student-t MC)
  - 3-fordulós Kétjátékos Cápa-liga önjáték (Quadro P4000 CUDA:0) + CVaR-Lagrange költségvetés
  - Szigorú zéró-szivárgásos 4-arénás vak záróvizsga (NOV / DEC / Poker Stress / Shark Boss)
"""
from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
from numba import njit
from sb3_contrib import TQC
from stable_baselines3.common.callbacks import BaseCallback

torch.set_num_threads(8)

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy.academy_final_exam_ticks import (
    CACHE_APR_OCT_NPZ,
    CACHE_NOV_EXAM_NPZ,
    load_1s_npz,
    load_dec_live_l2_as_1s,
)
from wingman_academy.lab_m_fortress_battle import (
    MODELS_DIR,
    OCT1_2026_TS,
    _build_poker_episodes,
    _find_continuous_segments,
    _make_episode,
    _sample_stratified_slices,
)

LAB_M_HEAVY_REPORT_JSON = MODELS_DIR / "lab_m_heavy_iron_report.json"
PM2_MODEL_PATH = MODELS_DIR / "lab_n_pokermaster_v2_tqc.zip"
SHARK_BOSS_PATH = MODELS_DIR / "lab_n_shark_boss_tqc.zip"
REPORT_JSON = MODELS_DIR / "lab_n_pokermaster_v2_report.json"
REPORT_MD = MODELS_DIR / "LAB_N_POKERMASTER_V2_REPORT.md"

STEP_SEC = 10
ENTRY_CD_SEC = 10
LOT_UNIT = 0.01
MAX_POS = 12
MAX_PENDS = 8
CVAR_DD_BUDGET = 12.0

PLAY_NAMES: Tuple[str, ...] = (
    "TQC_CORE",
    "CHECK_TIGHT",
    "SNIPER_PROBE",
    "VALUE_RAISE",
    "MONSTER_PRESS",
)


@njit(cache=False)
def _advance_pokermaster_bars(
    t0: int,
    t1: int,
    bid_last: np.ndarray,
    ask_last: np.ndarray,
    bid_min: np.ndarray,
    bid_max: np.ndarray,
    ask_min: np.ndarray,
    ask_max: np.ndarray,
    atr_1m: np.ndarray,
    pos_dir: np.ndarray,
    pos_px: np.ndarray,
    pos_lot: np.ndarray,
    pos_open_t: np.ndarray,
    n_pos: int,
    pend_dir: np.ndarray,
    pend_px: np.ndarray,
    pend_lot: np.ndarray,
    n_pend: int,
    rg_active: int,
    rg_dir: int,
    rg_px: float,
    adversarial_lp: int,
    lp_skew: float,
    shark_skew_target: float,
    shark_spread_mult: float,
    shark_active: int,
) -> Tuple[int, int, int, int, float, float, float, float, float, int, int, int, int, float, float]:
    realized_d = 0.0
    gw_d = 0.0
    gl_d = 0.0
    ntr_d = 0
    nw_d = 0
    pbf_d = 0
    rgt_d = 0
    hold_d = 0.0
    max_adv_atr = 0.0

    for t in range(t0, t1):
        atr = max(12.0, atr_1m[t])
        if shark_active == 1:
            bound = 0.65 * atr
            tgt = shark_skew_target
            if tgt > bound:
                tgt = bound
            elif tgt < -bound:
                tgt = -bound
            lp_skew = 0.85 * lp_skew + 0.15 * tgt
        elif adversarial_lp == 1:
            net_lots = 0.0
            for i in range(n_pos):
                net_lots += pos_lot[i] if pos_dir[i] > 0 else -pos_lot[i]
            if abs(net_lots) > 1e-6:
                inv_sign = 1.0 if net_lots > 0.0 else -1.0
                target_sk = -inv_sign * min(0.55 * atr, 55.0) * min(1.5, abs(net_lots) / 0.04)
                lp_skew = 0.90 * lp_skew + 0.10 * target_sk
            else:
                lp_skew *= 0.85
        else:
            lp_skew *= 0.80

        base_spr = max(0.5, ask_last[t] - bid_last[t])
        extra_spr = 0.0
        if shark_active == 1 and shark_spread_mult > 1.0:
            sm = shark_spread_mult
            if sm > 1.8:
                sm = 1.8
            extra_spr = 0.5 * base_spr * (sm - 1.0)

        b_last = bid_last[t] + lp_skew - extra_spr
        a_last = ask_last[t] + lp_skew + extra_spr
        b_lo = bid_min[t] + lp_skew - extra_spr
        b_hi = bid_max[t] + lp_skew - extra_spr
        a_lo = ask_min[t] + lp_skew + extra_spr
        a_hi = ask_max[t] + lp_skew + extra_spr

        for i in range(n_pos):
            d_i = pos_dir[i]
            p_i = pos_px[i]
            adv_i = ((p_i - b_lo) if d_i > 0 else (a_hi - p_i)) / atr
            if adv_i > max_adv_atr:
                max_adv_atr = adv_i

        # 1) Rearguard 1:1 protective STOP
        if rg_active == 1 and n_pos > 0:
            trig = False
            fill_px = 0.0
            if rg_dir < 0 and b_lo <= rg_px:
                trig = True
                fill_px = min(rg_px, b_last) - 0.5
            elif rg_dir > 0 and a_hi >= rg_px:
                trig = True
                fill_px = max(rg_px, a_last) + 0.5
            if trig:
                rgt_d += 1
                for i in range(n_pos):
                    d_i = pos_dir[i]
                    l_i = pos_lot[i]
                    p_i = pos_px[i]
                    pnl_i = ((fill_px - p_i) if d_i > 0 else (p_i - fill_px)) * l_i
                    realized_d += pnl_i
                    ntr_d += 1
                    hold_d += float(t - pos_open_t[i])
                    if pnl_i >= 0.0:
                        gw_d += pnl_i
                        nw_d += 1
                    else:
                        gl_d += -pnl_i
                n_pos = 0
                n_pend = 0
                rg_active = 0

        # 2) Sticky Pullback LIMIT fills
        if n_pend > 0:
            i = 0
            while i < n_pend:
                pd_i = pend_dir[i]
                pp_i = pend_px[i]
                pl_i = pend_lot[i]
                filled = (pd_i > 0 and a_lo <= pp_i) or (pd_i < 0 and b_hi >= pp_i)
                if filled:
                    if n_pos < MAX_POS:
                        pos_dir[n_pos] = pd_i
                        pos_px[n_pos] = pp_i
                        pos_lot[n_pos] = pl_i
                        pos_open_t[n_pos] = t
                        n_pos += 1
                        pbf_d += 1
                    n_pend -= 1
                    pend_dir[i] = pend_dir[n_pend]
                    pend_px[i] = pend_px[n_pend]
                    pend_lot[i] = pend_lot[n_pend]
                else:
                    i += 1

    return (
        n_pos, n_pend, rg_active, rg_dir, rg_px, lp_skew,
        realized_d, gw_d, gl_d, ntr_d, nw_d, pbf_d, rgt_d, hold_d, max_adv_atr,
    )


@njit(cache=False)
def _mc_eval_5_plays(
    cand_acts: np.ndarray,
    atr: float,
    spr: float,
    sig_dir: float,
    er_5m: float,
    net_lots: float,
    tot_pl: float,
    vol_shock: float,
    seed_val: int,
) -> np.ndarray:
    """
    Ultra-fast Numba 32-path Student-t Jump-Diffusion 60s look-ahead rollout
    evaluating ALL 5 tactical poker plays in a single compiled call (<1ms CPU).
    Returns risk-adjusted score = mean - 0.50 * CVaR20_loss for each candidate.
    """
    np.random.seed(seed_val)
    n_cands = cand_acts.shape[0]
    n_paths = 32
    n_steps = 6  # 6 * 10s = 60s horizon
    scores = np.zeros(n_cands, dtype=np.float64)

    eff_atr = atr if atr > 12.0 else 12.0
    step_vol = eff_atr * 0.42 * (vol_shock if vol_shock > 0.5 else 0.5)
    drift_dir = sig_dir * eff_atr * 0.09 * (0.3 + 0.7 * er_5m)

    # Pre-sample shared Common Random Numbers (CRN) across all 5 plays for zero variance noise!
    dp_paths = np.zeros(n_paths, dtype=np.float64)
    min_paths = np.zeros(n_paths, dtype=np.float64)
    max_paths = np.zeros(n_paths, dtype=np.float64)

    for p in range(n_paths):
        dp = 0.0
        mn = 0.0
        mx = 0.0
        for _ in range(n_steps):
            z = np.random.normal(0.0, 1.0)
            c4 = (
                np.random.normal(0.0, 1.0) ** 2
                + np.random.normal(0.0, 1.0) ** 2
                + np.random.normal(0.0, 1.0) ** 2
                + np.random.normal(0.0, 1.0) ** 2
            )
            t_shk = z / math.sqrt(c4 * 0.25 if c4 > 1e-6 else 1e-6) * 0.68
            jmp = 0.0
            if np.random.random() < 0.07:
                jd = 1.0 if np.random.random() < 0.5 else -1.0
                jmp = jd * step_vol * (1.2 + np.random.random() * 1.1)
            dp += drift_dir + step_vol * t_shk + jmp
            if dp < mn:
                mn = dp
            if dp > mx:
                mx = dp
        dp_paths[p] = dp
        min_paths[p] = mn
        max_paths[p] = mx

    pnl_buf = np.zeros(n_paths, dtype=np.float64)
    k20 = 6  # worst ~20% tail of 32 paths

    for c in range(n_cands):
        intent = float(cand_acts[c, 0])
        entry_steps = 1 + int(round(0.5 * (float(cand_acts[c, 1]) + 1.0) * 4.0))  # 1..5 -> 0.01..0.05
        pb_steps = 1 + int(round(0.5 * (float(cand_acts[c, 2]) + 1.0) * 3.0))     # 1..4 -> 0.01..0.04
        pb_base_atr = 0.30 + 0.5 * (float(cand_acts[c, 3]) + 1.0) * 1.90
        rg_buf_atr = 0.40 + 0.5 * (float(cand_acts[c, 5]) + 1.0) * 2.40
        rings = int(round(0.5 * (float(cand_acts[c, 6]) + 1.0) * 5.0))

        e_lot = 0.01 * float(entry_steps)
        p_lot = 0.01 * float(pb_steps)
        add_dir = 0.0
        if intent > 0.48:
            add_dir = 1.0
        elif intent < -0.48:
            add_dir = -1.0
        is_harvest = (intent >= -0.48 and intent < -0.18)
        rg_cap_dist = (pb_base_atr + rg_buf_atr) * eff_atr
        pb_trig_dist = pb_base_atr * eff_atr

        s_sum = 0.0
        for p in range(n_paths):
            dp = dp_paths[p]
            if is_harvest:
                val = tot_pl - 0.5 * spr * abs(net_lots)
            else:
                new_lot = net_lots + add_dir * e_lot
                val = tot_pl + new_lot * dp - abs(add_dir) * e_lot * spr * 0.55
                # Model sticky pullback fill if adverse dip touches pb_trig_dist
                if add_dir > 0.0 and rings > 0 and min_paths[p] <= -pb_trig_dist:
                    val += p_lot * (dp + pb_trig_dist) * 0.65
                elif add_dir < 0.0 and rings > 0 and max_paths[p] >= pb_trig_dist:
                    val += p_lot * (-dp + pb_trig_dist) * 0.65
                # Rearguard stop cap on tail loss
                if abs(new_lot) > 1e-6:
                    max_loss = -abs(new_lot) * rg_cap_dist
                    if val < tot_pl + max_loss:
                        val = tot_pl + max_loss
            pnl_buf[p] = val
            s_sum += val

        mean_v = s_sum / float(n_paths)
        pnl_buf.sort()
        tail_sum = 0.0
        for j in range(k20):
            tail_sum += pnl_buf[j]
        cvar20 = tail_sum / float(k20)
        tail_pen = 0.50 * (-cvar20 if cvar20 < 0.0 else 0.0)
        scores[c] = mean_v - tail_pen

    return scores


def decode_pokermaster_action(act: np.ndarray) -> Dict[str, Any]:
    a = np.clip(np.asarray(act, dtype=np.float32).reshape(-1), -1.0, 1.0)
    if a.shape[0] < 7:
        pad = np.zeros(7, dtype=np.float32)
        pad[: a.shape[0]] = a
        a = pad
    intent = float(a[0])
    e_idx = int(round(0.5 * (float(a[1]) + 1.0) * 4.0))
    p_idx = int(round(0.5 * (float(a[2]) + 1.0) * 3.0))
    entry_lot = round(0.01 * float(1 + max(0, min(4, e_idx))), 2)  # 0.01..0.05
    pb_lot = round(0.01 * float(1 + max(0, min(3, p_idx))), 2)     # 0.01..0.04
    pb_base_atr = 0.30 + 0.5 * (float(a[3]) + 1.0) * (2.20 - 0.30)
    pb_step_atr = 0.25 + 0.5 * (float(a[4]) + 1.0) * (1.60 - 0.25)
    rg_buffer_atr = 0.40 + 0.5 * (float(a[5]) + 1.0) * (2.80 - 0.40)
    pb_rings = int(round(0.5 * (float(a[6]) + 1.0) * 5.0))         # 0..5 rings
    return {
        "intent": intent,
        "entry_lot": entry_lot,
        "pb_lot": pb_lot,
        "pb_base_atr": float(pb_base_atr),
        "pb_step_atr": float(pb_step_atr),
        "rg_buffer_atr": float(rg_buffer_atr),
        "pb_rings": max(0, min(5, pb_rings)),
    }


def _build_5_candidate_plays(raw_tqc_act: np.ndarray, sig_dir: float) -> np.ndarray:
    d_sign = 1.0 if sig_dir >= 0.0 else -1.0
    cands = np.zeros((5, 7), dtype=np.float32)
    # 0: TQC_CORE (raw actor proposal)
    cands[0] = np.clip(np.asarray(raw_tqc_act, dtype=np.float32).reshape(7), -1.0, 1.0)
    # 1: CHECK_TIGHT (patient wait / tighten shield, 0.01 lot, 1 ring)
    cands[1] = np.array([0.30, -1.0, -1.0, 0.30, 0.20, -0.35, -0.60], dtype=np.float32)
    # 2: SNIPER_PROBE (precision probe 0.01-0.02 lot, 2 rings)
    cands[2] = np.array([0.62 * d_sign, -0.50, -0.35, -0.25, -0.15, -0.15, -0.20], dtype=np.float32)
    # 3: VALUE_RAISE (confident pullback play 0.03 entry / 0.02 PB, 3 rings)
    cands[3] = np.array([0.78 * d_sign, 0.00, -0.35, -0.45, -0.10, 0.15, 0.20], dtype=np.float32)
    # 4: MONSTER_PRESS (high-conviction value raise 0.04-0.05 entry / 0.03 PB, 4 rings + deep shield)
    cands[4] = np.array([0.92 * d_sign, 0.75, 0.35, -0.55, 0.05, 0.45, 0.60], dtype=np.float32)
    return cands


def warmup_mc_council() -> None:
    dummy = np.zeros((5, 7), dtype=np.float32)
    _mc_eval_5_plays(dummy, 60.0, 8.0, 1.0, 0.4, 0.0, 0.0, 1.0, 1)


def select_best_poker_play(
    model: Any,
    obs24: np.ndarray,
    atr: float,
    spr: float,
    sig_dir: float,
    er_5m: float,
    net_lots: float,
    tot_pl: float,
    vol_shock: float,
    seed_val: int = 42,
) -> Tuple[np.ndarray, str, Dict[str, float]]:
    """
    Lightning-fast batched Look-Ahead Council (<2.5ms CPU):
      - Single batched (5, 24) / (5, 7) TQC distributional critic forward pass
      - Single compiled Numba 32-path Student-t jump-diffusion 60s rollout
    """
    obs_arr = np.asarray(obs24, dtype=np.float32).reshape(24)
    raw_act, _ = model.predict(obs_arr, deterministic=True)
    cands = _build_5_candidate_plays(raw_act, sig_dir)

    # 1) Batched TQC 50-quantile distributional critic score: Mean - 0.50 * CVaR20
    dev = model.device
    with torch.no_grad():
        obs_t = torch.as_tensor(np.repeat(obs_arr[None, :], 5, axis=0), dtype=torch.float32, device=dev)
        act_t = torch.as_tensor(cands, dtype=torch.float32, device=dev)
        q_out = model.critic(obs_t, act_t)  # (n_critics, batch=5, n_quantiles)
        q_flat = q_out.permute(1, 0, 2).reshape(5, -1)  # (5, n_critics*n_quantiles)
        q_sorted, _ = torch.sort(q_flat, dim=1)
        k20 = max(1, int(q_sorted.shape[1] * 0.20))
        q_mean = q_sorted.mean(dim=1)
        q_cvar20 = q_sorted[:, :k20].mean(dim=1)
        critic_scores = (q_mean - 0.50 * torch.clamp(-q_cvar20, min=0.0)).detach().cpu().numpy().astype(np.float64)

    # 2) Single compiled Numba 32-path Student-t jump-diffusion MC score
    mc_scores = _mc_eval_5_plays(
        cands,
        float(atr),
        float(spr),
        float(sig_dir),
        float(er_5m),
        float(net_lots),
        float(tot_pl),
        float(vol_shock),
        int(seed_val) & 0x7FFFFFFF,
    )

    # Z-normalize each lens gently so neither dominates blindly
    c_std = max(1e-3, float(np.std(critic_scores)))
    m_std = max(1e-3, float(np.std(mc_scores)))
    c_norm = (critic_scores - float(np.mean(critic_scores))) / c_std
    m_norm = (mc_scores - float(np.mean(mc_scores))) / m_std
    combined = 0.55 * c_norm + 0.45 * m_norm
    best_i = int(np.argmax(combined))

    return (
        cands[best_i].copy(),
        PLAY_NAMES[best_i],
        {
            "critic_best": round(float(critic_scores[best_i]), 4),
            "mc_best": round(float(mc_scores[best_i]), 4),
            "combined_best": round(float(combined[best_i]), 4),
            "best_idx": float(best_i),
        },
    )


class BtcPokerMasterV2Env(gym.Env):
    """
    24-dim causal hand-history obs, 7-dim full dynamic sizing action space.
    10s lightning-hand tempo + Poker Blind ante + CVaR-Lagrange discipline.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        episodes: List[Dict],
        modes: List[str],
        shark_pool: Optional[List[Any]] = None,
        fixed_eval: bool = False,
        max_ep_steps: int = 300,
        cvar_lambda: float = 0.15,
        seed: int = 42,
    ):
        super().__init__()
        self.episodes = episodes
        self.modes = list(modes)
        self.shark_pool = list(shark_pool or [])
        self.fixed_eval = fixed_eval
        self.max_ep_steps = max_ep_steps
        self.cvar_lambda = float(cvar_lambda)
        self._rng = np.random.default_rng(seed)

        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(24,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(7,), dtype=np.float32)

        self._pos_dir = np.zeros(MAX_POS, dtype=np.int8)
        self._pos_px = np.zeros(MAX_POS, dtype=np.float64)
        self._pos_lot = np.zeros(MAX_POS, dtype=np.float64)
        self._pos_open_t = np.zeros(MAX_POS, dtype=np.int64)

        self._pend_dir = np.zeros(MAX_PENDS, dtype=np.int8)
        self._pend_px = np.zeros(MAX_PENDS, dtype=np.float64)
        self._pend_lot = np.zeros(MAX_PENDS, dtype=np.float64)

        self._reset_counters()

    def set_cvar_lambda(self, val: float) -> None:
        self.cvar_lambda = float(np.clip(val, 0.05, 1.50))

    def _reset_counters(self) -> None:
        self._ep_idx = 0
        self._ep = None
        self._mode = "real"
        self._active_shark = None
        self._t = 300
        self._t_end = 300
        self._n_pos = 0
        self._n_pend = 0
        self._anchor_px = 0.0
        self._anchor_dir = 0
        self._rg_active = 0
        self._rg_dir = 0
        self._rg_px = 0.0
        self._lp_skew = 0.0
        self._adv_pressure = 0.0
        self._realized = 0.0
        self._gross_win = 0.0
        self._gross_loss = 0.0
        self._n_trades = 0
        self._n_wins = 0
        self._pb_fills = 0
        self._rg_triggers = 0
        self._max_open_pos = 0
        self._pos_sum = 0.0
        self._e_lot_sum = 0.0
        self._p_lot_sum = 0.0
        self._lot_cnt = 0
        self._max_entry_lot = 0.0
        self._step_cnt = 0
        self._hold_sum = 0.0
        self._eq_prev = 0.0
        self._eq_peak = 0.0
        self._dd_prev = 0.0
        self._max_dd = 0.0
        self._basket_peak = 0.0
        self._last_mkt_t = -9999
        # 8-dim causal temporal delta / hand-history state
        self._prev_r15s_atr = 0.0
        self._prev_er5m = 0.3
        self._prev_vol_sh = 1.0
        self._prev_fl_pl = 0.0
        self._last_intent = 0.0
        self._last_entry_lot = 0.01
        self._last_pb_lot = 0.01
        self._win_rate_ema = 0.50
        self._prev_n_trades = 0
        self._prev_n_wins = 0

    def _select_episode(self, ep_idx: int | None = None) -> None:
        if ep_idx is not None:
            self._ep_idx = ep_idx % len(self.episodes)
        else:
            self._ep_idx = int(self._rng.integers(0, len(self.episodes)))
        self._ep = self.episodes[self._ep_idx]
        self._mode = self.modes[self._ep_idx]
        if self._mode == "shark" and self.shark_pool:
            s_i = 0 if self.fixed_eval else int(self._rng.integers(0, len(self.shark_pool)))
            self._active_shark = self.shark_pool[s_i]
        else:
            self._active_shark = None

        n = len(self._ep["bid_last"])
        if self.fixed_eval:
            self._t = 300
            self._t_end = n - 2
        else:
            max_start = max(300, n - self.max_ep_steps * STEP_SEC - 20)
            self._t = int(self._rng.integers(300, max_start + 1)) if max_start > 300 else 300
            self._t_end = min(n - 2, self._t + self.max_ep_steps * STEP_SEC)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._reset_counters()
        self._pos_dir[:] = 0
        self._pend_dir[:] = 0
        ep_override = options.get("ep_idx") if options else None
        self._select_episode(ep_override)
        return self._obs(), {}

    def _floating_and_inv(self, b_last: float, a_last: float) -> Tuple[float, float]:
        fl = 0.0
        net = 0.0
        for i in range(self._n_pos):
            d_i = int(self._pos_dir[i])
            l_i = float(self._pos_lot[i])
            p_i = float(self._pos_px[i])
            if d_i > 0:
                fl += (b_last - p_i) * l_i
                net += l_i
            else:
                fl += (p_i - a_last) * l_i
                net -= l_i
        return fl, net

    def _close_all(self, b_last: float, a_last: float, t: int) -> None:
        for i in range(self._n_pos):
            d_i = int(self._pos_dir[i])
            l_i = float(self._pos_lot[i])
            p_i = float(self._pos_px[i])
            c_px = b_last if d_i > 0 else a_last
            pnl = ((c_px - p_i) if d_i > 0 else (p_i - c_px)) * l_i
            self._realized += pnl
            self._n_trades += 1
            self._hold_sum += float(t - self._pos_open_t[i])
            if pnl >= 0.0:
                self._gross_win += pnl
                self._n_wins += 1
            else:
                self._gross_loss += -pnl
        self._n_pos = 0
        self._n_pend = 0
        self._rg_active = 0
        self._anchor_dir = 0
        self._basket_peak = 0.0

    def _obs(self) -> np.ndarray:
        ep = self._ep
        t = min(self._t, len(ep["bid_last"]) - 1)
        b = float(ep["bid_last"][t]) + self._lp_skew
        a = float(ep["ask_last"][t]) + self._lp_skew
        atr = max(12.0, float(ep["atr_1m"][t]))
        spr = max(0.5, a - b)
        fl, net = self._floating_and_inv(b, a)
        sig_d = float(ep["sig_dir"][t])
        smc_d = float(ep["smc_dir"][t])
        er_5m = float(ep["er_5m"][t])
        vol_sh = float(ep["vol_shock"][t])
        r15_atr = float(ep["r_15s"][t]) / atr

        hand_strength = sig_d * (0.5 + 0.5 * er_5m) + 0.5 * smc_d
        adv_press = float(np.clip(self._adv_pressure, -3.0, 3.0))
        inv_heat = (float(self._n_pos) / 6.0) * vol_sh
        cur_dd = max(0.0, self._eq_peak - (self._realized + fl))
        cvar_headroom = float(np.clip((CVAR_DD_BUDGET - cur_dd) / CVAR_DD_BUDGET, -2.0, 2.0))

        # 8 temporal delta / memory dims (100% causal)
        d_r15s = r15_atr - self._prev_r15s_atr
        d_er5m = er_5m - self._prev_er5m
        d_vol = vol_sh - self._prev_vol_sh
        d_fl = (fl - self._prev_fl_pl) / 3.0

        o = np.array(
            [
                sig_d,
                smc_d,
                er_5m,
                vol_sh - 1.0,
                float(ep["ema_disp_atr"][t]),
                r15_atr,
                spr / atr,
                net / 0.10,
                fl / 3.0,
                self._basket_peak / 3.0,
                self._n_pend / 6.0,
                float(self._rg_active),
                hand_strength,
                adv_press,
                inv_heat,
                cvar_headroom,
                d_r15s,
                d_er5m,
                d_vol,
                d_fl,
                self._last_intent,
                self._last_entry_lot / 0.05,
                self._last_pb_lot / 0.04,
                self._win_rate_ema,
            ],
            dtype=np.float32,
        )
        o = np.nan_to_num(o, nan=0.0, posinf=5.0, neginf=-5.0)
        return np.clip(o, -5.0, 5.0)

    def _shark_obs(self) -> np.ndarray:
        ep = self._ep
        t = min(self._t, len(ep["bid_last"]) - 1)
        b = float(ep["bid_last"][t]) + self._lp_skew
        a = float(ep["ask_last"][t]) + self._lp_skew
        atr = max(12.0, float(ep["atr_1m"][t]))
        fl, net = self._floating_and_inv(b, a)
        o = np.array(
            [
                float(ep["sig_dir"][t]),
                float(ep["smc_dir"][t]),
                float(ep["er_5m"][t]),
                float(ep["vol_shock"][t]) - 1.0,
                float(ep["r_15s"][t]) / atr,
                net / 0.10,
                fl / 3.0,
                self._n_pos / 6.0,
                self._n_pend / 6.0,
                float(self._rg_active),
            ],
            dtype=np.float32,
        )
        return np.clip(np.nan_to_num(o, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0)

    def _apply_pokermaster_step(
        self,
        action: np.ndarray,
        shark_skew_target: float,
        shark_spread_mult: float,
        shark_active: int,
    ) -> Tuple[float, float, float, float, float]:
        ep = self._ep
        t = self._t
        b_now = float(ep["bid_last"][t]) + self._lp_skew
        a_now = float(ep["ask_last"][t]) + self._lp_skew
        spr = max(0.5, a_now - b_now)
        atr = max(12.0, float(ep["atr_1m"][t]))
        broker_min_d = max(1.05 * spr, 2.0)

        # Save previous market state for causal deltas
        self._prev_r15s_atr = float(ep["r_15s"][t]) / atr
        self._prev_er5m = float(ep["er_5m"][t])
        self._prev_vol_sh = float(ep["vol_shock"][t])
        fl_now, net_now = self._floating_and_inv(b_now, a_now)
        self._prev_fl_pl = fl_now

        dec = decode_pokermaster_action(action)
        intent = dec["intent"]
        entry_lot = dec["entry_lot"]
        pb_lot = dec["pb_lot"]
        pb_base_atr = dec["pb_base_atr"]
        pb_step_atr = dec["pb_step_atr"]
        rg_buf_atr = dec["rg_buffer_atr"]
        pb_rings = dec["pb_rings"]

        self._last_intent = intent
        self._last_entry_lot = entry_lot
        self._last_pb_lot = pb_lot

        pb_base_d = max(broker_min_d, pb_base_atr * atr)
        pb_step_d = max(max(0.5 * spr, 2.0), pb_step_atr * atr)
        deepest_pb_d = pb_base_d + max(0, pb_rings - 1) * pb_step_d if pb_rings > 0 else 0.0

        if fl_now > self._basket_peak:
            self._basket_peak = fl_now

        if spr <= 35.0:
            if -0.48 <= intent < -0.18 and self._n_pos > 0:
                self._close_all(b_now, a_now, t)
            elif intent > 0.48 or intent < -0.48:
                want_dir = 1 if intent > 0.48 else -1
                if self._n_pos < MAX_POS and (t - self._last_mkt_t) >= ENTRY_CD_SEC:
                    same_ok = (self._n_pos == 0) or (
                        (want_dir > 0 and net_now > 0.0) or (want_dir < 0 and net_now < 0.0)
                    )
                    if same_ok:
                        epx = a_now if want_dir > 0 else b_now
                        too_near = False
                        min_gap = max(broker_min_d, 0.40 * atr)
                        for i in range(self._n_pos):
                            if self._pos_dir[i] == want_dir and abs(epx - self._pos_px[i]) < min_gap:
                                too_near = True
                                break
                        if not too_near:
                            t_fill = min(t + 1, len(ep["bid_last"]) - 1)
                            fpx = float(ep["ask_last"][t_fill] if want_dir > 0 else ep["bid_last"][t_fill]) + self._lp_skew
                            self._pos_dir[self._n_pos] = want_dir
                            self._pos_px[self._n_pos] = fpx
                            self._pos_lot[self._n_pos] = entry_lot
                            self._pos_open_t[self._n_pos] = t_fill
                            self._n_pos += 1
                            self._last_mkt_t = t
                            self._e_lot_sum += entry_lot
                            self._p_lot_sum += pb_lot
                            self._lot_cnt += 1
                            if entry_lot > self._max_entry_lot:
                                self._max_entry_lot = entry_lot
                            if self._n_pos > self._max_open_pos:
                                self._max_open_pos = self._n_pos
                            if self._n_pos == 1:
                                self._anchor_dir = want_dir
                                self._anchor_px = b_now if want_dir > 0 else a_now

            # Layer 1: Sticky pullback LIMIT ladder with independent dynamic pb_lot!
            if self._n_pos > 0 and self._anchor_dir != 0 and pb_rings > 0:
                cur_ref = b_now if self._anchor_dir > 0 else a_now
                advanced = (self._anchor_dir > 0 and cur_ref > self._anchor_px + 0.35 * atr) or (
                    self._anchor_dir < 0 and cur_ref < self._anchor_px - 0.35 * atr
                )
                if advanced or (self._n_pend == 0 and (t - self._last_mkt_t) <= STEP_SEC):
                    if advanced:
                        self._anchor_px = cur_ref
                    self._n_pend = 0
                    for k in range(pb_rings):
                        if k >= MAX_PENDS or (self._n_pos + k) >= MAX_POS:
                            break
                        dk = pb_base_d + float(k) * pb_step_d
                        px_k = (self._anchor_px - dk) if self._anchor_dir > 0 else (self._anchor_px + dk)
                        self._pend_dir[self._n_pend] = self._anchor_dir
                        self._pend_px[self._n_pend] = px_k
                        self._pend_lot[self._n_pend] = pb_lot
                        self._n_pend += 1

            # Layer 3: 1:1 rearguard protective STOP strictly behind deepest pullback rung
            _fl_after, net_after = self._floating_and_inv(b_now, a_now)
            if abs(net_after) > 1e-6:
                want_rg_dir = -1 if net_after > 0.0 else 1
                rg_ref = (
                    self._anchor_px
                    if (self._anchor_dir == -want_rg_dir and self._anchor_px > 0.0)
                    else (b_now if want_rg_dir < 0 else a_now)
                )
                tight_mult = 0.65 if (0.18 < intent <= 0.48) else 1.0
                rg_d = max(broker_min_d * 1.5, deepest_pb_d + rg_buf_atr * atr * tight_mult)
                tgt_rg = (rg_ref - rg_d) if want_rg_dir < 0 else (rg_ref + rg_d)
                if self._rg_active == 0 or self._rg_dir != want_rg_dir:
                    self._rg_active = 1
                    self._rg_dir = want_rg_dir
                    self._rg_px = tgt_rg
                else:
                    if want_rg_dir < 0 and tgt_rg > self._rg_px + 3.0:
                        self._rg_px = tgt_rg
                    elif want_rg_dir > 0 and tgt_rg < self._rg_px - 3.0:
                        self._rg_px = tgt_rg
            else:
                self._rg_active = 0

        adv_lp = 1 if self._mode == "poker" else 0
        t_next = min(self._t_end, t + STEP_SEC)
        res = _advance_pokermaster_bars(
            t, t_next,
            ep["bid_last"], ep["ask_last"],
            ep["bid_min"], ep["bid_max"],
            ep["ask_min"], ep["ask_max"],
            ep["atr_1m"],
            self._pos_dir, self._pos_px, self._pos_lot, self._pos_open_t, self._n_pos,
            self._pend_dir, self._pend_px, self._pend_lot, self._n_pend,
            self._rg_active, self._rg_dir, self._rg_px,
            adv_lp, self._lp_skew,
            shark_skew_target, shark_spread_mult, shark_active,
        )
        (
            self._n_pos, self._n_pend, self._rg_active, self._rg_dir, self._rg_px, self._lp_skew,
            r_d, gw_d, gl_d, ntr_d, nw_d, pbf_d, rgt_d, hold_d, max_adv_atr,
        ) = res

        self._adv_pressure = 0.70 * self._adv_pressure + 0.30 * float(min(3.0, max_adv_atr))
        self._realized += r_d
        self._gross_win += gw_d
        self._gross_loss += gl_d
        self._n_trades += ntr_d
        self._n_wins += nw_d
        if self._n_trades > self._prev_n_trades:
            dt_n = self._n_trades - self._prev_n_trades
            dw_n = self._n_wins - self._prev_n_wins
            self._win_rate_ema = 0.85 * self._win_rate_ema + 0.15 * (float(dw_n) / float(dt_n))
            self._prev_n_trades = self._n_trades
            self._prev_n_wins = self._n_wins

        self._pb_fills += pbf_d
        self._rg_triggers += rgt_d
        self._hold_sum += hold_d
        self._pos_sum += float(self._n_pos)
        self._step_cnt += 1
        if self._n_pos > self._max_open_pos:
            self._max_open_pos = self._n_pos
        if self._n_pos == 0:
            self._anchor_dir = 0
            self._basket_peak = 0.0
        self._t = t_next

        terminated = self._t >= self._t_end
        b_end = float(ep["bid_last"][self._t]) + self._lp_skew
        a_end = float(ep["ask_last"][self._t]) + self._lp_skew
        if terminated and self._n_pos > 0:
            self._close_all(b_end, a_end, self._t)

        fl_end, net_end = self._floating_and_inv(b_end, a_end)
        eq = self._realized + fl_end
        delta_eq = eq - self._eq_prev
        if eq > self._eq_peak:
            self._eq_peak = eq
        dd = self._eq_peak - eq
        delta_dd = max(0.0, dd - self._dd_prev)
        if dd > self._max_dd:
            self._max_dd = dd

        vol_sh = float(ep["vol_shock"][self._t])
        er_now = float(ep["er_5m"][self._t])
        sig_now = float(ep["sig_dir"][self._t])

        # Poker Blind / Ante (anti-paralysis): cannot sit frozen folding every active hand!
        blind_ante = -0.008 if (self._n_pos == 0 and self._n_pend == 0 and sig_now != 0.0 and er_now > 0.15) else 0.0
        # Oversized bet in chop/hostile hand penalty
        chop_bet_pen = -0.012 * ((entry_lot / 0.01) - 1.0) * vol_sh * max(0.0, 1.0 - er_now)
        # Crowd penalty for blind ring/position spam
        crowd_pen = -0.006 * max(0, self._n_pos - 3) * vol_sh - 0.003 * max(0, self._n_pend - 3)

        reward = float(
            delta_eq
            - (0.18 + self.cvar_lambda) * delta_dd
            + blind_ante
            + chop_bet_pen
            + crowd_pen
            - 0.0015 * abs(net_end) * vol_sh
        )
        self._eq_prev = eq
        self._dd_prev = dd
        return delta_eq, delta_dd, reward, float(terminated), net_end

    def step(self, action: np.ndarray):
        shark_skew_target = 0.0
        shark_spread_mult = 1.0
        shark_active = 0
        if self._mode == "shark" and self._active_shark is not None:
            s_obs = self._shark_obs()
            s_act, _ = self._active_shark.predict(s_obs, deterministic=self.fixed_eval)
            sa = np.clip(np.asarray(s_act, dtype=np.float32).reshape(-1), -1.0, 1.0)
            atr_now = max(12.0, float(self._ep["atr_1m"][min(self._t, len(self._ep["atr_1m"]) - 1)]))
            shark_skew_target = float(sa[0]) * 0.65 * atr_now + float(sa[2]) * 0.25 * atr_now
            shark_spread_mult = 1.0 + 0.4 * (float(sa[1]) + 1.0)
            shark_active = 1

        _d_eq, _d_dd, reward, term_f, _net_end = self._apply_pokermaster_step(
            action, shark_skew_target, shark_spread_mult, shark_active
        )
        terminated = bool(term_f > 0.5)
        info = {}
        if terminated:
            info = {
                "net_pnl": self._realized,
                "gross_win": self._gross_win,
                "gross_loss": self._gross_loss,
                "n_trades": self._n_trades,
                "n_wins": self._n_wins,
                "max_dd": self._max_dd,
                "max_open_pos": self._max_open_pos,
                "avg_open_pos": (self._pos_sum / self._step_cnt) if self._step_cnt > 0 else 0.0,
                "avg_entry_lot": (self._e_lot_sum / self._lot_cnt) if self._lot_cnt > 0 else LOT_UNIT,
                "avg_pb_lot": (self._p_lot_sum / self._lot_cnt) if self._lot_cnt > 0 else LOT_UNIT,
                "max_entry_lot": self._max_entry_lot if self._lot_cnt > 0 else LOT_UNIT,
                "pb_fills": self._pb_fills,
                "rearguard_triggers": self._rg_triggers,
                "avg_hold_s": (self._hold_sum / self._n_trades) if self._n_trades > 0 else 0.0,
            }
        return self._obs(), reward, terminated, False, info


class SharkAdversaryEnv(gym.Env):
    """Two-player Shark Adversary hunting a frozen Pókermester v2."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        episodes: List[Dict],
        frozen_pokermaster: Any,
        max_ep_steps: int = 240,
        seed: int = 77,
    ):
        super().__init__()
        self._inner = BtcPokerMasterV2Env(
            episodes=episodes,
            modes=["poker"] * len(episodes),
            fixed_eval=False,
            max_ep_steps=max_ep_steps,
            seed=seed,
        )
        self._pm = frozen_pokermaster
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(10,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        self._inner.reset(seed=seed, options=options)
        return self._inner._shark_obs(), {}

    def step(self, shark_action: np.ndarray):
        sa = np.clip(np.asarray(shark_action, dtype=np.float32).reshape(-1), -1.0, 1.0)
        pm_obs = self._inner._obs()
        pm_act, _ = self._pm.predict(pm_obs, deterministic=True)
        atr_now = max(
            12.0,
            float(self._inner._ep["atr_1m"][min(self._inner._t, len(self._inner._ep["atr_1m"]) - 1)]),
        )
        skew_tgt = float(sa[0]) * 0.65 * atr_now + float(sa[2]) * 0.25 * atr_now
        spr_mult = 1.0 + 0.4 * (float(sa[1]) + 1.0)
        d_eq, _d_dd, _pm_rew, term_f, _net = self._inner._apply_pokermaster_step(
            pm_act, skew_tgt, spr_mult, shark_active=1
        )
        reward = float(-d_eq - 0.08 * float(np.dot(sa, sa)))
        terminated = bool(term_f > 0.5)
        return self._inner._shark_obs(), reward, terminated, False, {"pm_delta_eq": d_eq}


class CvarLagrangeCallback(BaseCallback):
    """CPPO / OmniSafe dual multiplier updater keeping tail DD within budget."""

    def __init__(
        self,
        env_ref: BtcPokerMasterV2Env,
        label: str,
        dd_budget: float = CVAR_DD_BUDGET,
        update_every_eps: int = 16,
        print_every: int = 10_000,
    ):
        super().__init__()
        self.env_ref = env_ref
        self.label = label
        self.dd_budget = float(dd_budget)
        self.update_every_eps = int(update_every_eps)
        self.print_every = int(print_every)
        self._ep_dds: List[float] = []
        self._last_print = 0
        self._t0 = time.time()
        self.lambda_history: List[float] = [float(env_ref.cvar_lambda)]

    def _on_step(self) -> bool:
        infos = self.locals.get("infos") or []
        for inf in infos:
            if isinstance(inf, dict) and "max_dd" in inf:
                self._ep_dds.append(float(inf["max_dd"]))
                if len(self._ep_dds) >= self.update_every_eps:
                    arr = np.sort(np.asarray(self._ep_dds, dtype=np.float64))
                    k = max(0, int(math.ceil(0.95 * len(arr))) - 1)
                    cvar95_dd = float(arr[k:].mean())
                    new_lam = float(
                        np.clip(
                            self.env_ref.cvar_lambda
                            + 0.03 * (cvar95_dd - self.dd_budget) / max(1.0, self.dd_budget),
                            0.05,
                            1.50,
                        )
                    )
                    self.env_ref.set_cvar_lambda(new_lam)
                    self.lambda_history.append(round(new_lam, 4))
                    self._ep_dds.clear()

        if self.num_timesteps - self._last_print >= self.print_every:
            self._last_print = self.num_timesteps
            print(
                f"    [{self.label}] step={self.num_timesteps:,} "
                f"lam_cvar={self.env_ref.cvar_lambda:.3f} elapsed={time.time()-self._t0:.1f}s",
                flush=True,
            )
        return True


def eval_pokermaster_on_episodes(
    model: Any,
    episodes: List[Dict],
    mode: str,
    shark_pool: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    env = BtcPokerMasterV2Env(
        episodes=episodes,
        modes=[mode] * len(episodes),
        shark_pool=shark_pool,
        fixed_eval=True,
    )
    tot_pnl = 0.0
    tot_gw = 0.0
    tot_gl = 0.0
    tot_tr = 0
    tot_w = 0
    ep_dds: List[float] = []
    max_open = 0
    avg_open_acc = 0.0
    avg_e_lot_acc = 0.0
    avg_p_lot_acc = 0.0
    max_e_lot = 0.0
    tot_pb = 0
    tot_rg = 0
    hold_wsum = 0.0
    tech_counts: Dict[str, int] = {n: 0 for n in PLAY_NAMES}
    council_ms_sum = 0.0
    council_calls = 0

    for ep_i in range(len(episodes)):
        obs, _ = env.reset(options={"ep_idx": ep_i})
        done = False
        info: Dict[str, Any] = {}
        step_i = 0
        while not done:
            ep = env._ep
            t = min(env._t, len(ep["bid_last"]) - 1)
            b = float(ep["bid_last"][t]) + env._lp_skew
            a = float(ep["ask_last"][t]) + env._lp_skew
            fl, net = env._floating_and_inv(b, a)

            tc0 = time.perf_counter()
            best_act, tech_name, _sc = select_best_poker_play(
                model=model,
                obs24=obs,
                atr=float(ep["atr_1m"][t]),
                spr=max(0.5, a - b),
                sig_dir=float(ep["sig_dir"][t]),
                er_5m=float(ep["er_5m"][t]),
                net_lots=float(net),
                tot_pl=float(fl),
                vol_shock=float(ep["vol_shock"][t]),
                seed_val=1000 * ep_i + step_i,
            )
            council_ms_sum += (time.perf_counter() - tc0) * 1000.0
            council_calls += 1
            tech_counts[tech_name] = tech_counts.get(tech_name, 0) + 1
            step_i += 1
            obs, _, done, _, info = env.step(best_act)

        tot_pnl += float(info.get("net_pnl", 0.0))
        tot_gw += float(info.get("gross_win", 0.0))
        tot_gl += float(info.get("gross_loss", 0.0))
        ntr = int(info.get("n_trades", 0))
        tot_tr += ntr
        tot_w += int(info.get("n_wins", 0))
        ep_dds.append(float(info.get("max_dd", 0.0)))
        max_open = max(max_open, int(info.get("max_open_pos", 0)))
        avg_open_acc += float(info.get("avg_open_pos", 0.0))
        avg_e_lot_acc += float(info.get("avg_entry_lot", LOT_UNIT))
        avg_p_lot_acc += float(info.get("avg_pb_lot", LOT_UNIT))
        max_e_lot = max(max_e_lot, float(info.get("max_entry_lot", LOT_UNIT)))
        tot_pb += int(info.get("pb_fills", 0))
        tot_rg += int(info.get("rearguard_triggers", 0))
        hold_wsum += float(info.get("avg_hold_s", 0.0)) * ntr

    arr_dd = np.sort(np.asarray(ep_dds, dtype=np.float64)) if ep_dds else np.array([0.0])
    k95 = max(0, int(math.ceil(0.95 * len(arr_dd))) - 1)
    cvar95_dd = float(arr_dd[k95:].mean())
    pf = (tot_gw / tot_gl) if tot_gl > 1e-9 else (99.0 if tot_gw > 0 else 0.0)
    wr = (100.0 * tot_w / tot_tr) if tot_tr > 0 else 0.0
    n_ep = max(1, len(episodes))
    return {
        "net_pnl": round(tot_pnl, 2),
        "gross_win": round(tot_gw, 2),
        "gross_loss": round(tot_gl, 2),
        "pf": round(min(99.0, pf), 3),
        "wr_pct": round(wr, 1),
        "n_trades": int(tot_tr),
        "max_dd": round(float(arr_dd.max()), 2),
        "cvar95_dd": round(cvar95_dd, 2),
        "max_open_pos": int(max_open),
        "avg_open_pos": round(avg_open_acc / n_ep, 2),
        "avg_entry_lot": round(avg_e_lot_acc / n_ep, 4),
        "avg_pb_lot": round(avg_p_lot_acc / n_ep, 4),
        "max_entry_lot": round(max_e_lot, 2),
        "pb_fills": int(tot_pb),
        "rearguard_triggers": int(tot_rg),
        "avg_hold_s": round((hold_wsum / tot_tr) if tot_tr > 0 else 0.0, 1),
        "council_ms": round(council_ms_sum / max(1, council_calls), 2),
        "techniques": tech_counts,
        "n_episodes": len(episodes),
    }


def _make_tqc(env, device: str, net_arch: List[int], seed: int) -> TQC:
    return TQC(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        batch_size=256,
        buffer_size=120_000,
        learning_starts=1_000,
        train_freq=16,
        gradient_steps=4,
        gamma=0.99,
        tau=0.005,
        top_quantiles_to_drop_per_net=2,
        policy_kwargs=dict(net_arch=net_arch, n_quantiles=25, n_critics=2),
        device=device,
        seed=seed,
        verbose=0,
    )


def _fmt_row(name: str, d: Dict[str, Any]) -> str:
    nov = d.get("nov_blind") or {}
    dec = d.get("dec_blind") or {}
    pkr = d.get("poker_stress") or {}
    shk = d.get("shark_boss") or {}

    def _c(m):
        if not m:
            return "—"
        return f"${m.get('net_pnl', 0):+.2f} (PF {m.get('pf', 0):.2f}, DD ${m.get('max_dd', 0):.1f}, {m.get('n_trades', 0)}tr)"

    return f"| `{name}` | {_c(nov)} | {_c(dec)} | {_c(pkr)} | {_c(shk)} |"


def main() -> None:
    t0_all = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    warmup_mc_council()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU"
    print(f"=== LAB N: VILLÁMKEZŰ PÓKERMESTER V2 (24d/7d + MC COUNCIL + SHARK LEAGUE) on {device} ({gpu_name}) ===", flush=True)

    apr_1s, _ = load_1s_npz(CACHE_APR_OCT_NPZ)
    nov_1s, _ = load_1s_npz(CACHE_NOV_EXAM_NPZ)
    dec_1s = load_dec_live_l2_as_1s()

    real_train = _sample_stratified_slices(apr_1s, 0, OCT1_2026_TS, n_slices=32, slice_len=7500)
    poker_train = _build_poker_episodes(list(range(200, 220)), n_sec=3900)
    poker_stress = _build_poker_episodes(list(range(920, 940)), n_sec=3900)
    nov_eps = [_make_episode(nov_1s, s, e, f"NOV_{i}") for i, (s, e) in enumerate(_find_continuous_segments(nov_1s["ts"], 1800, 60))]
    dec_eps = [_make_episode(dec_1s, s, e, f"DEC_{i}") for i, (s, e) in enumerate(_find_continuous_segments(dec_1s["ts"], 900, 60))]
    print(
        f"  Data ready | real_train={len(real_train)}x2h | poker_train={len(poker_train)} | "
        f"poker_stress={len(poker_stress)} | nov_blind={len(nov_eps)} | dec_blind={len(dec_eps)}",
        flush=True,
    )

    # ROUND 1: 50% Real Apr–Sep + 50% Casino Poker -> SHARK_1
    t_r1 = time.time()
    print("\n[ROUND 1] Training POKERMASTER_V2 (30,000 steps, 10s lightning cadence)...", flush=True)
    r1_eps = real_train[:20] + poker_train
    r1_modes = ["real"] * 20 + ["poker"] * len(poker_train)
    env_r1 = BtcPokerMasterV2Env(r1_eps, r1_modes, cvar_lambda=0.15, seed=101)
    pm = _make_tqc(env_r1, device, net_arch=[256, 256], seed=101)
    cb_r1 = CvarLagrangeCallback(env_r1, "PM2_R1")
    pm.learn(total_timesteps=30_000, callback=cb_r1)
    lam_carry = env_r1.cvar_lambda
    print(f"  Round 1 PM2 done in {time.time()-t_r1:.1f}s | lam_cvar={lam_carry:.3f}", flush=True)

    t_s1 = time.time()
    print("  [ROUND 1b] Training SHARK_1 (15,000 steps) against frozen PM2...", flush=True)
    s1_env = SharkAdversaryEnv(poker_train, pm, seed=201)
    shark_1 = _make_tqc(s1_env, device, net_arch=[128, 128], seed=201)
    shark_1.learn(total_timesteps=15_000)
    print(f"  SHARK_1 done in {time.time()-t_s1:.1f}s", flush=True)

    # ROUND 2: 40% Real + 20% Casino + 40% SHARK_1 -> SHARK_2
    t_r2 = time.time()
    print("\n[ROUND 2] Training POKERMASTER_V2 (+30,000 steps) vs SHARK_1 + Real + Casino...", flush=True)
    r2_eps = real_train[:16] + poker_train[:8] + poker_train[:16]
    r2_modes = ["real"] * 16 + ["poker"] * 8 + ["shark"] * 16
    env_r2 = BtcPokerMasterV2Env(r2_eps, r2_modes, shark_pool=[shark_1], cvar_lambda=lam_carry, seed=102)
    pm.set_env(env_r2)
    cb_r2 = CvarLagrangeCallback(env_r2, "PM2_R2")
    pm.learn(total_timesteps=30_000, callback=cb_r2, reset_num_timesteps=False)
    lam_carry = env_r2.cvar_lambda
    print(f"  Round 2 PM2 done in {time.time()-t_r2:.1f}s | lam_cvar={lam_carry:.3f}", flush=True)

    t_s2 = time.time()
    print("  [ROUND 2b] Training SHARK_2 (15,000 steps) against updated PM2...", flush=True)
    s2_env = SharkAdversaryEnv(poker_train, pm, seed=202)
    shark_2 = _make_tqc(s2_env, device, net_arch=[128, 128], seed=202)
    shark_2.learn(total_timesteps=15_000)
    shark_2.save(str(SHARK_BOSS_PATH))
    print(f"  SHARK_2 saved in {time.time()-t_s2:.1f}s -> {SHARK_BOSS_PATH.name}", flush=True)

    # ROUND 3: Full League Polish
    t_r3 = time.time()
    print("\n[ROUND 3] Championship Polish POKERMASTER_V2 (+35,000 steps) vs Full League...", flush=True)
    r3_eps = real_train[:18] + poker_train[:6] + poker_train[:16]
    r3_modes = ["real"] * 18 + ["poker"] * 6 + ["shark"] * 16
    env_r3 = BtcPokerMasterV2Env(
        r3_eps, r3_modes, shark_pool=[shark_1, shark_2], cvar_lambda=lam_carry, seed=103
    )
    pm.set_env(env_r3)
    cb_r3 = CvarLagrangeCallback(env_r3, "PM2_R3")
    pm.learn(total_timesteps=35_000, callback=cb_r3, reset_num_timesteps=False)
    pm.save(str(PM2_MODEL_PATH))
    print(f"  Round 3 PM2 saved in {time.time()-t_r3:.1f}s | lam_cvar={env_r3.cvar_lambda:.3f} -> {PM2_MODEL_PATH.name}", flush=True)

    # 4-Arena Strict Zero-Leakage Blind Final Exam WITH Batched Look-Ahead Council
    print("\n=== STRICT 4-ARENA BLIND FINAL EXAM (LOOK-AHEAD COUNCIL) ===", flush=True)
    pm2_res = {
        "nov_blind": eval_pokermaster_on_episodes(pm, nov_eps, mode="real"),
        "dec_blind": eval_pokermaster_on_episodes(pm, dec_eps, mode="real"),
        "poker_stress": eval_pokermaster_on_episodes(pm, poker_stress, mode="poker"),
        "shark_boss": eval_pokermaster_on_episodes(pm, poker_stress, mode="shark", shark_pool=[shark_2]),
    }
    for arena, m in pm2_res.items():
        print(
            f"  {arena:13s} | PnL=${m['net_pnl']:+7.2f} | PF={m['pf']:.3f} | WR={m['wr_pct']:.1f}% | "
            f"DD=${m['max_dd']:.2f} (CVaR95=${m['cvar95_dd']:.2f}) | TR={m['n_trades']} | "
            f"Lot={m['avg_entry_lot']:.3f}/{m['avg_pb_lot']:.3f}(max {m['max_entry_lot']:.2f}) | "
            f"Council={m['council_ms']:.2f}ms | Tech={m['techniques']}",
            flush=True,
        )

    baselines: Dict[str, Any] = {}
    if LAB_M_HEAVY_REPORT_JSON.exists():
        with open(LAB_M_HEAVY_REPORT_JSON, "r", encoding="utf-8") as f:
            lm = json.load(f)
        lb = lm.get("leaderboard", {})
        for k in ("A_POKER_FORTRESS", "RL_A_POKER_TQC", "RL_B_SANDGRAIN_TQC", "B_SANDGRAIN_FORTRESS", "C_HYBRID_FORTRESS"):
            if k in lb:
                baselines[k] = lb[k]

    all_rows = {"POKERMASTER_V2": pm2_res, **baselines}
    report = {
        "ticket": "LAB-N-POKERMASTER-V2-LIGHTNING-COUNCIL",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0_all, 1),
        "device": device,
        "gpu": gpu_name,
        "model_path": str(PM2_MODEL_PATH),
        "shark_boss_path": str(SHARK_BOSS_PATH),
        "step_sec": STEP_SEC,
        "entry_cd_sec": ENTRY_CD_SEC,
        "cvar_dd_budget": CVAR_DD_BUDGET,
        "cvar_lambda_final": round(float(env_r3.cvar_lambda), 4),
        "cvar_lambda_history": cb_r1.lambda_history + cb_r2.lambda_history + cb_r3.lambda_history,
        "results": pm2_res,
        "comparison": all_rows,
    }
    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    lines = [
        "# Lab N — Villámkezű Pókermester v2 (24d/7d + Look-Ahead Council + Shark League)",
        "",
        f"- **Generated (UTC):** `{report['generated_utc']}`",
        f"- **Device:** `{device}` ({gpu_name}) | **Elapsed:** `{report['elapsed_sec']}s`",
        f"- **Model:** `{PM2_MODEL_PATH}`",
        f"- **Cadence:** `{STEP_SEC}s` | **Entry CD:** `{ENTRY_CD_SEC}s` | **Final `λ_cvar`:** `{report['cvar_lambda_final']}`",
        "",
        "| Modell | NOV Vak (14 ep) | DEC Vak (6 ep) | Poker Stress (20 ep) | Shark Boss (20 ep) |",
        "|---|---|---|---|---|",
    ]
    for name in ("POKERMASTER_V2", "A_POKER_FORTRESS", "RL_A_POKER_TQC", "RL_B_SANDGRAIN_TQC", "B_SANDGRAIN_FORTRESS", "C_HYBRID_FORTRESS"):
        if name in all_rows:
            lines.append(_fmt_row(name, all_rows[name]))
    lines.append("")
    lines.append(
        "> **Őszinte megjegyzés:** A modell **felügyelt demo összehasonlításra** készült a pilóta mellé — "
        "a vak vizsga eredményei mutatják a valódi teljesítményt."
    )
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\nDONE in {report['elapsed_sec']}s -> {REPORT_JSON.name} & {REPORT_MD.name}", flush=True)


if __name__ == "__main__":
    main()
