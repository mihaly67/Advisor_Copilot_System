#!/usr/bin/env python3
"""
lab_w_pokermaster_v5_pocket_pair.py
===================================
Lab W — Pókermester v5 ("2-Card Pocket Pair 30s+60s + Pro-Exit Poker Master"):
  * Separates ENTRY edge from EXIT discipline:
      - Entry direction is locked to the pre-trained 2-Card Pocket Pair consensus:
        lab_s_reader_30s.pkl (Oct DirAUC = 0.5843) + lab_r_reader_60s.pkl (Oct DirAUC = 0.5554),
        requiring e30 * e60 > 0, |e30| >= thr30, |e60| >= thr60, spread <= $8.50.
      - The TQC Pro-Exit Poker Player (36-dim strictly causal obs, 6-dim action) focuses 100%
        on: PLAY vs PASS, bet size (0.01..0.04), pullback rings (0..2), stop/rearguard distance,
        dynamic peak-lock tightness, disciplined early FOLD, CHOP quick-bank, and RUNNER riding.
  * Identical 1s-flat-scan + 5s-in-hand physics in train and eval (strict t+1s fill delay,
    full IC Markets spread, hard max hold 300s, hard per-hand stop -$2.20).
  * 3 rounds x 40k = 120k dense hand steps on Quadro P4000 (cuda:0), winner checkpoint
    selected strictly on Oct OOS, blind final exam on NOV & DEC against fixed SL/TP baselines.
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
    _find_continuous_segments,
)
from wingman_academy.lab_o_pokermaster_v3_workshop import (
    CVAR_DD_BUDGET,
    _make_raw_ep,
    _sample_raw_slices,
    compute_causal_micro_features,
)
from wingman_academy.lab_v_pokermaster_v4_pro_exit import (
    READER_60S_PKL,
    Reader60sEnsemble,
)

READER_30S_PKL = MODELS_DIR / "lab_s_reader_30s.pkl"
PM5_MODEL_PATH = MODELS_DIR / "lab_w_pokermaster_v5_tqc.zip"
REPORT_JSON = MODELS_DIR / "lab_w_pokermaster_v5_report.json"
REPORT_MD = MODELS_DIR / "LAB_W_POKERMASTER_V5_REPORT.md"

MAX_POS_V5 = 3
IN_HAND_STEP = 5
MAX_HOLD_SEC = 300
HARD_HAND_STOP_USD = -2.20
FLAT_COOLDOWN_SEC = 15
MAX_SPR_USD = 8.50
CVAR_LAM_MAX_V5 = 0.45


def enrich_episode_pocket_pair(
    ep: Dict[str, Any], r30: Reader60sEnsemble, r60: Reader60sEnsemble
) -> Dict[str, Any]:
    feats, atr_1m = compute_causal_micro_features(
        ep["bid_last"], ep["ask_last"],
        ep["bid_min"], ep["bid_max"],
        ep["ask_min"], ep["ask_max"],
        stride=1,
    )
    p30 = r30.predict_proba(feats)
    p60 = r60.predict_proba(feats)

    e30 = (p30[:, 2] - p30[:, 0]).astype(np.float32)
    c30 = (np.maximum(p30[:, 2], p30[:, 0]) - p30[:, 1]).astype(np.float32)
    p_s60 = p60[:, 0].astype(np.float32)
    p_c60 = p60[:, 1].astype(np.float32)
    p_l60 = p60[:, 2].astype(np.float32)
    e60 = (p_l60 - p_s60).astype(np.float32)
    c60 = (np.maximum(p_l60, p_s60) - p_c60).astype(np.float32)

    out = dict(ep)
    out["atr_1m"] = atr_1m
    out["er_5m"] = feats[:, 14].astype(np.float32)
    out["vol_shock"] = feats[:, 20].astype(np.float32)
    out["ema_disp_atr"] = feats[:, 19].astype(np.float32)
    out["r_15s"] = (feats[:, 1] * atr_1m).astype(np.float32)
    out["sig_dir"] = np.where(e60 >= 0.10, 1.0, np.where(e60 <= -0.10, -1.0, 0.0)).astype(np.float32)
    out["smc_dir"] = np.where(feats[:, 5] >= 0.35, 1.0, np.where(feats[:, 5] <= -0.35, -1.0, 0.0)).astype(np.float32)
    out["p_long"] = p_l60
    out["p_short"] = p_s60
    out["hand_edge"] = e60
    out["hand_conf"] = c60
    out["e30"] = e30
    out["c30"] = c30
    return out


def decode_v5_action(action: np.ndarray) -> Dict[str, Any]:
    a = np.clip(np.asarray(action, dtype=np.float32).reshape(6), -1.0, 1.0)
    lot_raw = 0.01 + 0.03 * 0.5 * (float(a[1]) + 1.0)
    entry_lot = round(max(0.01, min(0.04, round(lot_raw / 0.01) * 0.01)), 2)
    pb_rings = int(np.clip(np.round(1.0 + float(a[2])), 0, 2))
    pb_base_atr = 0.55 + 1.25 * 0.5 * (float(a[3]) + 1.0)
    rg_buffer_atr = 0.80 + 1.40 * 0.5 * (float(a[4]) + 1.0)
    trail_tight = 0.35 + 0.50 * 0.5 * (float(a[5]) + 1.0)
    return {
        "play_or_exit": float(a[0]),
        "entry_lot": float(entry_lot),
        "pb_rings": pb_rings,
        "pb_base_atr": float(pb_base_atr),
        "rg_buffer_atr": float(rg_buffer_atr),
        "trail_tight": float(trail_tight),
    }


class BtcPokerMasterV5Env(gym.Env):
    """36-dim strictly causal 2-Card Pocket Pair + Pro-Exit Poker env."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        episodes: List[Dict[str, Any]],
        thr30: float = 0.18,
        thr60: float = 0.14,
        max_spr: float = MAX_SPR_USD,
        cvar_lambda: float = 0.15,
        fixed_eval: bool = False,
        max_hands_per_ep: int = 80,
        seed: int = 42,
    ):
        super().__init__()
        self.episodes = episodes
        self.thr30 = float(thr30)
        self.thr60 = float(thr60)
        self.max_spr = float(max_spr)
        self.cvar_lambda = float(min(CVAR_LAM_MAX_V5, max(0.0, cvar_lambda)))
        self.fixed_eval = bool(fixed_eval)
        self.max_hands_per_ep = int(max_hands_per_ep)
        self._rng = np.random.default_rng(seed)

        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(36,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32)

        self._pos_dir = np.zeros(MAX_POS_V5, dtype=np.int32)
        self._pos_px = np.zeros(MAX_POS_V5, dtype=np.float64)
        self._pos_lot = np.zeros(MAX_POS_V5, dtype=np.float64)
        self._pos_open_t = np.zeros(MAX_POS_V5, dtype=np.int64)
        self._pend_px = np.zeros(2, dtype=np.float64)
        self._pend_lot = np.zeros(2, dtype=np.float64)
        self._pend_active = np.zeros(2, dtype=np.int32)

        self._reset_counters()
        self._select_episode(0)

    def set_cvar_lambda(self, val: float) -> None:
        self.cvar_lambda = float(min(CVAR_LAM_MAX_V5, max(0.0, val)))

    def _reset_counters(self) -> None:
        self._n_pos = 0
        self._hand_dir = 0
        self._hand_stop_px = 0.0
        self._hand_open_t = 0
        self._last_close_t = -9999
        self._pend_active[:] = 0
        self._basket_peak = 0.0
        self._realized = 0.0
        self._gross_win = 0.0
        self._gross_loss = 0.0
        self._n_trades = 0
        self._n_wins = 0
        self._n_hands_seen = 0
        self._n_passes = 0
        self._hold_sum = 0.0
        self._eq_prev = 0.0
        self._eq_peak = 0.0
        self._dd_prev = 0.0
        self._max_dd = 0.0
        self._adv_pressure = 0.0
        self._prev_r15s_atr = 0.0
        self._prev_er5m = 0.30
        self._prev_vol_sh = 1.0
        self._prev_fl_pl = 0.0
        self._last_intent = 0.0
        self._last_entry_lot = 0.01
        self._last_pb_lot = 0.01
        self._e_lot_sum = 0.0
        self._lot_cnt = 0
        self._win_rate_ema = 0.50
        self._prev_n_trades = 0
        self._prev_n_wins = 0
        self._sum_giveback_pct = 0.0
        self._n_giveback_obs = 0
        self._n_penny_exits = 0
        self._n_tilt_losses = 0
        self._n_disc_folds = 0
        self._n_chop_banks = 0
        self._n_runner_locks = 0
        self._n_explicit_exits = 0
        self._n_stop_outs = 0
        self._n_pb_fills = 0
        self._hands_played = 0

    def _select_episode(self, ep_idx: Optional[int] = None) -> None:
        if ep_idx is not None:
            self._ep_idx = ep_idx % len(self.episodes)
        else:
            self._ep_idx = int(self._rng.integers(0, len(self.episodes)))
        self._ep = self.episodes[self._ep_idx]
        n = len(self._ep["bid_last"])
        self._t_end = n - 3
        if self.fixed_eval:
            self._t = min(300, max(1, n // 10))
        else:
            self._t = int(self._rng.integers(300, max(301, n - 1200))) if n > 1600 else min(300, max(1, n // 4))
        self._advance_to_next_hand()

    def _is_playable_hand(self, t: int) -> bool:
        ep = self._ep
        spr = float(ep["ask_last"][t] - ep["bid_last"][t])
        if spr > self.max_spr:
            return False
        e30 = float(ep["e30"][t])
        e60 = float(ep["hand_edge"][t])
        return abs(e30) >= self.thr30 and abs(e60) >= self.thr60 and (e30 * e60 > 0.0)

    def _advance_to_next_hand(self) -> None:
        while self._t < self._t_end - 5:
            if (self._t - self._last_close_t) >= FLAT_COOLDOWN_SEC and self._is_playable_hand(self._t):
                self._n_hands_seen += 1
                return
            self._t += 1
        self._t = self._t_end

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._reset_counters()
        self._pos_dir[:] = 0
        self._select_episode(options.get("ep_idx") if options else None)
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

    def _close_hand_at(self, t_fill: int) -> Tuple[float, float, float]:
        ep = self._ep
        tf = min(t_fill, len(ep["bid_last"]) - 1)
        b_f = float(ep["bid_last"][tf])
        a_f = float(ep["ask_last"][tf])
        hand_pnl = 0.0
        total_lot = 0.0
        for i in range(self._n_pos):
            d_i = int(self._pos_dir[i])
            l_i = float(self._pos_lot[i])
            p_i = float(self._pos_px[i])
            c_px = b_f if d_i > 0 else a_f
            hand_pnl += ((c_px - p_i) if d_i > 0 else (p_i - c_px)) * l_i
            total_lot += l_i
        hold_t = float(max(1, tf - self._hand_open_t))
        self._realized += hand_pnl
        self._n_trades += 1
        self._hold_sum += hold_t
        if hand_pnl >= 0.0:
            self._gross_win += hand_pnl
            self._n_wins += 1
        else:
            self._gross_loss += -hand_pnl
            if hand_pnl <= -2.0:
                self._n_tilt_losses += 1
        dt_n = self._n_trades - self._prev_n_trades
        if dt_n > 0:
            dw_n = self._n_wins - self._prev_n_wins
            self._win_rate_ema = 0.85 * self._win_rate_ema + 0.15 * (float(dw_n) / float(dt_n))
            self._prev_n_trades = self._n_trades
            self._prev_n_wins = self._n_wins
        prev_pk = self._basket_peak
        self._n_pos = 0
        self._pend_active[:] = 0
        self._hand_dir = 0
        self._last_close_t = tf
        self._basket_peak = 0.0
        return hand_pnl, prev_pk, total_lot

    def _obs(self) -> np.ndarray:
        ep = self._ep
        t = min(self._t, len(ep["bid_last"]) - 1)
        b = float(ep["bid_last"][t])
        a = float(ep["ask_last"][t])
        atr = max(12.0, float(ep["atr_1m"][t]))
        spr = max(0.5, a - b)
        fl, net = self._floating_and_inv(b, a)
        sig_d = float(ep["sig_dir"][t])
        smc_d = float(ep["smc_dir"][t])
        er_5m = float(ep["er_5m"][t])
        vol_sh = float(ep["vol_shock"][t])
        r15_atr = float(ep["r_15s"][t]) / atr
        p_long = float(ep["p_long"][t])
        p_short = float(ep["p_short"][t])
        h_edge = float(ep["hand_edge"][t])
        h_conf = float(ep["hand_conf"][t])
        e30 = float(ep["e30"][t])
        c30 = float(ep["c30"][t])

        hand_strength = 0.5 * (h_edge + e30) * (0.5 + 0.5 * er_5m) + 0.3 * smc_d
        adv_press = float(np.clip(self._adv_pressure, -3.0, 3.0))
        inv_heat = (float(self._n_pos) / float(MAX_POS_V5)) * vol_sh
        eq_now = self._realized + fl
        cur_dd = max(0.0, self._eq_peak - eq_now)
        cvar_headroom = float(np.clip((CVAR_DD_BUDGET - cur_dd) / CVAR_DD_BUDGET, -2.0, 2.0))
        session_stack_norm = float(np.clip(self._realized / 10.0, -5.0, 5.0))
        session_eq_vs_peak = float(np.clip((eq_now - self._eq_peak) / 5.0, -5.0, 0.0))
        profit_giveback_ratio = (
            float(np.clip((self._basket_peak - fl) / max(0.50, self._basket_peak), 0.0, 2.0))
            if self._basket_peak >= 0.30
            else 0.0
        )
        stack_stance = 1.0 if (self._realized > 1.0 and fl > 0.35) else (-1.0 if self._realized < -3.0 else 0.0)
        net_sign = 1.0 if net > 1e-6 else (-1.0 if net < -1e-6 else 0.0)
        pos_age_norm = float(min(3.0, (max(0, self._t - self._hand_open_t) / 180.0))) if self._n_pos > 0 else 0.0
        momentum_align = float(0.5 * (h_edge + e30) * net_sign * (0.5 + 0.5 * er_5m))
        n_pend = int(self._pend_active.sum())

        o = np.array(
            [
                sig_d, smc_d, er_5m, vol_sh - 1.0,
                float(ep["ema_disp_atr"][t]), r15_atr, spr / atr, net / 0.08,
                fl / 3.0, self._basket_peak / 3.0, n_pend / 2.0, 1.0 if self._n_pos > 0 else 0.0,
                hand_strength, adv_press, inv_heat, cvar_headroom,
                r15_atr - self._prev_r15s_atr, er_5m - self._prev_er5m,
                vol_sh - self._prev_vol_sh, (fl - self._prev_fl_pl) / 3.0,
                self._last_intent, self._last_entry_lot / 0.04, self._last_pb_lot / 0.04, self._win_rate_ema,
                p_long, p_short, h_edge, h_conf,
                session_stack_norm, session_eq_vs_peak, profit_giveback_ratio, stack_stance,
                pos_age_norm, momentum_align, e30, c30,
            ],
            dtype=np.float32,
        )
        return np.clip(np.nan_to_num(o, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0)

    def _exit_shaping(
        self, banked_win: float, prev_pk: float, net_lot: float, dir_sign: float,
        pos_age: float, spr: float, er_now: float, e30_now: float, e60_now: float,
    ) -> float:
        penny_thr = max(0.45, 3.0 * spr * max(0.01, net_lot))
        if prev_pk >= 0.60:
            gb = max(0.0, (prev_pk - banked_win) / max(0.60, prev_pk))
            self._sum_giveback_pct += float(min(2.0, gb))
            self._n_giveback_obs += 1
        # 1) Disciplined early fold
        if -1.50 <= banked_win <= -0.30 and (
            (e30_now * dir_sign) <= -0.05 or (e60_now * dir_sign) <= -0.05 or pos_age >= 25.0
        ):
            self._n_disc_folds += 1
            return 0.30 * min(1.2, abs(banked_win))
        # 2) Scared-penny penalty
        if 0.0 < banked_win < penny_thr and er_now >= 0.32 and (e60_now * dir_sign) >= 0.08:
            self._n_penny_exits += 1
            return -0.25
        # 3) Runner lock bonus
        if banked_win > 0.0 and prev_pk >= 1.50 and banked_win >= 0.65 * prev_pk:
            self._n_runner_locks += 1
            return 0.40 * banked_win
        # 4) Chop quick-bank bonus
        if banked_win >= 0.50 and (er_now < 0.28 or (e60_now * dir_sign) <= 0.02):
            self._n_chop_banks += 1
            return 0.35 * banked_win
        return 0.0

    def step(self, action: np.ndarray):
        ep = self._ep
        dec = decode_v5_action(action)
        t = min(self._t, self._t_end)
        if t >= self._t_end - 2:
            if self._n_pos > 0:
                self._close_hand_at(t)
            return self._obs(), 0.0, True, False, self._info()

        b_now = float(ep["bid_last"][t])
        a_now = float(ep["ask_last"][t])
        spr = max(0.5, a_now - b_now)
        atr = max(12.0, float(ep["atr_1m"][t]))
        er_now = float(ep["er_5m"][t])
        e30_now = float(ep["e30"][t])
        e60_now = float(ep["hand_edge"][t])
        vol_sh = float(ep["vol_shock"][t])

        self._prev_r15s_atr = float(ep["r_15s"][t]) / atr
        self._prev_er5m = er_now
        self._prev_vol_sh = vol_sh
        fl_now, _net_now = self._floating_and_inv(b_now, a_now)
        self._prev_fl_pl = fl_now
        self._last_intent = dec["play_or_exit"]

        extra_rew = 0.0
        explicit_exit = False

        if self._n_pos == 0:
            # Flat on playable 2-Card Pocket Pair hand!
            if dec["play_or_exit"] <= -0.10:
                # PASS / fold pre-flop
                self._n_passes += 1
                if abs(e30_now) >= 0.25 and abs(e60_now) >= 0.20 and er_now >= 0.30:
                    extra_rew -= 0.005
                self._t = min(self._t_end, t + 15)
                self._advance_to_next_hand()
            else:
                # PLAY locked to sign(e60[t]) with strict t+1s fill delay!
                d = 1 if e60_now >= 0.0 else -1
                t_in = min(t + 1, self._t_end)
                fpx = float(ep["ask_last"][t_in] if d > 0 else ep["bid_last"][t_in])
                e_lot = dec["entry_lot"]
                self._pos_dir[0] = d
                self._pos_px[0] = fpx
                self._pos_lot[0] = e_lot
                self._pos_open_t[0] = t_in
                self._n_pos = 1
                self._hand_dir = d
                self._hand_open_t = t_in
                self._basket_peak = 0.0
                self._hands_played += 1
                self._last_entry_lot = e_lot
                self._last_pb_lot = max(0.01, round(min(0.03, e_lot), 2))
                self._e_lot_sum += e_lot
                self._lot_cnt += 1

                # Hard protective stop/rearguard
                stop_d = max(1.2 * spr + 6.0, dec["rg_buffer_atr"] * atr)
                self._hand_stop_px = (fpx - stop_d) if d > 0 else (fpx + stop_d)

                # Pullback rings (0..2) behind entry
                self._pend_active[:] = 0
                pb_base_d = max(1.2 * spr + 4.0, dec["pb_base_atr"] * atr)
                for k in range(dec["pb_rings"]):
                    if k >= 2:
                        break
                    dk = pb_base_d + k * max(0.5 * atr, 20.0)
                    self._pend_px[k] = (fpx - dk) if d > 0 else (fpx + dk)
                    self._pend_lot[k] = self._last_pb_lot
                    self._pend_active[k] = 1
                self._t = t_in
                # Immediately advance 1 in-hand step (IN_HAND_STEP seconds)
                extra_rew += self._advance_in_hand(dec["trail_tight"], tight_mode=False)
        else:
            # In hand!
            d = self._hand_dir
            pos_age = float(max(0, t - self._hand_open_t))
            if dec["play_or_exit"] < -0.25:
                explicit_exit = True
                self._n_explicit_exits += 1
                banked, prev_pk, tot_lot = self._close_hand_at(t + 1)
                extra_rew += self._exit_shaping(banked, prev_pk, tot_lot, float(d), pos_age, spr, er_now, e30_now, e60_now)
                self._t = min(self._t_end, t + 1)
                self._advance_to_next_hand()
            else:
                tight_mode = dec["play_or_exit"] <= 0.25
                extra_rew += self._advance_in_hand(dec["trail_tight"], tight_mode=tight_mode)

        fl_end, _ = self._floating_and_inv(
            float(ep["bid_last"][min(self._t, self._t_end)]),
            float(ep["ask_last"][min(self._t, self._t_end)]),
        )
        eq = self._realized + fl_end
        delta_eq = eq - self._eq_prev
        if eq > self._eq_peak:
            self._eq_peak = eq
        dd = self._eq_peak - eq
        delta_dd = max(0.0, dd - self._dd_prev)
        if dd > self._max_dd:
            self._max_dd = dd

        tilt_pen = 0.0
        if (not explicit_exit) and self._n_pos > 0 and fl_end <= -1.30:
            tilt_pen = -0.35 * max(0.0, -fl_end - 1.10)

        giveback_pen = 0.0
        if (not explicit_exit) and self._n_pos > 0 and self._basket_peak >= 0.90 and fl_end < 0.68 * self._basket_peak:
            giveback_pen = -0.55 * max(0.0, self._prev_fl_pl - fl_end)

        reward = float(
            delta_eq
            - (0.12 + self.cvar_lambda) * delta_dd
            + extra_rew
            + tilt_pen
            + giveback_pen
        )
        self._eq_prev = eq
        self._dd_prev = dd

        done = (self._t >= self._t_end - 2) or ((not self.fixed_eval) and self._hands_played >= self.max_hands_per_ep and self._n_pos == 0)
        if done and self._n_pos > 0:
            self._close_hand_at(min(self._t, self._t_end))
        return self._obs(), reward, bool(done), False, (self._info() if done else {})

    def _advance_in_hand(self, trail_tight: float, tight_mode: bool) -> float:
        ep = self._ep
        d = self._hand_dir
        t_lim = min(self._t_end, self._t + IN_HAND_STEP)
        prev_pk = self._basket_peak
        eff_tight = max(0.55, trail_tight) if tight_mode else trail_tight
        extra = 0.0
        closed = False
        for k in range(self._t + 1, t_lim + 1):
            bk = float(ep["bid_last"][k])
            ak = float(ep["ask_last"][k])
            # Check pullback fills
            for pi in range(2):
                if self._pend_active[pi] == 1 and self._n_pos < MAX_POS_V5:
                    hit = (d > 0 and float(ep["ask_min"][k]) <= self._pend_px[pi]) or (
                        d < 0 and float(ep["bid_max"][k]) >= self._pend_px[pi]
                    )
                    if hit:
                        self._pos_dir[self._n_pos] = d
                        self._pos_px[self._n_pos] = self._pend_px[pi]
                        self._pos_lot[self._n_pos] = self._pend_lot[pi]
                        self._pos_open_t[self._n_pos] = k
                        self._n_pos += 1
                        self._pend_active[pi] = 0
                        self._n_pb_fills += 1

            fl_k, _ = self._floating_and_inv(bk, ak)
            if fl_k > self._basket_peak:
                self._basket_peak = fl_k
            self._adv_pressure = 0.70 * self._adv_pressure + 0.30 * float(min(3.0, max(0.0, -fl_k)))

            # Check hard stop, -$2.20 tilt ceiling, 300s max hold, or dynamic peak-lock trail
            hit_stop = (d > 0 and bk <= self._hand_stop_px) or (d < 0 and ak >= self._hand_stop_px)
            hit_tilt_cap = fl_k <= HARD_HAND_STOP_USD
            hit_max_hold = (k - self._hand_open_t) >= MAX_HOLD_SEC
            hit_trail = self._basket_peak >= 1.00 and fl_k <= eff_tight * self._basket_peak

            if hit_stop or hit_tilt_cap or hit_max_hold or hit_trail:
                banked, pk_b, tot_lot = self._close_hand_at(k)
                if hit_stop or hit_tilt_cap:
                    self._n_stop_outs += 1
                elif hit_trail and banked > 0.0:
                    self._n_runner_locks += 1
                    extra += 0.25 * banked
                if pk_b >= 0.60:
                    gb = max(0.0, (pk_b - banked) / max(0.60, pk_b))
                    self._sum_giveback_pct += float(min(2.0, gb))
                    self._n_giveback_obs += 1
                self._t = k
                self._advance_to_next_hand()
                closed = True
                break
        if not closed:
            self._t = t_lim
        return extra

    def _info(self) -> Dict[str, Any]:
        n_tr = self._n_trades
        n_l = max(1, n_tr - self._n_wins)
        return {
            "net_pnl": self._realized,
            "gross_win": self._gross_win,
            "gross_loss": self._gross_loss,
            "n_trades": n_tr,
            "n_wins": self._n_wins,
            "avg_win": (self._gross_win / max(1, self._n_wins)) if self._n_wins > 0 else 0.0,
            "avg_loss": (self._gross_loss / n_l) if (n_tr - self._n_wins) > 0 else 0.0,
            "max_dd": self._max_dd,
            "avg_entry_lot": (self._e_lot_sum / self._lot_cnt) if self._lot_cnt > 0 else 0.01,
            "avg_hold_s": (self._hold_sum / n_tr) if n_tr > 0 else 0.0,
            "avg_giveback_pct": (100.0 * self._sum_giveback_pct / max(1, self._n_giveback_obs)) if self._n_giveback_obs > 0 else 0.0,
            "n_penny_exits": self._n_penny_exits,
            "n_explicit_exits": self._n_explicit_exits,
            "n_tilt_losses": self._n_tilt_losses,
            "n_disc_folds": self._n_disc_folds,
            "n_chop_banks": self._n_chop_banks,
            "n_runner_locks": self._n_runner_locks,
            "n_hands_seen": self._n_hands_seen,
            "n_passes": self._n_passes,
            "n_pb_fills": self._n_pb_fills,
            "n_stop_outs": self._n_stop_outs,
        }


def eval_fixed_baseline(
    episodes: List[Dict[str, Any]], thr30: float, thr60: float, max_spr: float = MAX_SPR_USD
) -> Dict[str, Any]:
    tot_gw = tot_gl = 0.0
    tot_tr = tot_w = tot_tilt = 0
    dds: List[float] = []
    eq = peak = 0.0
    for ep in episodes:
        b, a, atr = ep["bid_last"], ep["ask_last"], ep["atr_1m"]
        e30, e60 = ep["e30"], ep["hand_edge"]
        n = len(b)
        t = min(300, max(1, n // 10))
        while t < n - 200:
            spr = float(a[t] - b[t])
            if spr <= max_spr and abs(float(e30[t])) >= thr30 and abs(float(e60[t])) >= thr60 and (float(e30[t]) * float(e60[t]) > 0.0):
                d = 1 if float(e60[t]) > 0.0 else -1
                t_in = t + 1
                epx = float(a[t_in] if d > 0 else b[t_in])
                at = max(12.0, float(atr[t]))
                sl_d = 1.10 * at
                tp_d = 1.40 * at
                exit_t = min(n - 1, t_in + 180)
                pnl = 0.0
                for k in range(t_in + 1, exit_t + 1):
                    cpx = float(b[k] if d > 0 else a[k])
                    mv = (cpx - epx) if d > 0 else (epx - cpx)
                    if mv <= -sl_d or mv >= tp_d or k == exit_t:
                        pnl = mv * 0.01
                        t = k + FLAT_COOLDOWN_SEC
                        break
                tot_tr += 1
                eq += pnl
                if eq > peak:
                    peak = eq
                dds.append(peak - eq)
                if pnl >= 0.0:
                    tot_w += 1
                    tot_gw += pnl
                else:
                    tot_gl += -pnl
                    if pnl <= -2.0:
                        tot_tilt += 1
            else:
                t += 1
    pf = (tot_gw / tot_gl) if tot_gl > 1e-9 else (99.0 if tot_gw > 0 else 0.0)
    n_l = max(1, tot_tr - tot_w)
    return {
        "net_pnl": round(tot_gw - tot_gl, 2),
        "pf": round(min(99.0, pf), 3),
        "wr_pct": round(100.0 * tot_w / max(1, tot_tr), 1),
        "n_trades": int(tot_tr),
        "avg_win": round(tot_gw / max(1, tot_w), 3),
        "avg_loss": round(tot_gl / n_l, 3) if (tot_tr - tot_w) > 0 else 0.0,
        "max_dd": round(max(dds) if dds else 0.0, 2),
        "avg_giveback_pct": 0.0,
        "penny_exits_pct": 0.0,
        "tilt_losses_over_2usd": int(tot_tilt),
        "disc_folds": 0,
        "chop_banks": 0,
        "runner_locks": 0,
        "pass_rate_pct": 0.0,
    }


def eval_v5(
    model: Any, episodes: List[Dict[str, Any]], thr30: float, thr60: float
) -> Dict[str, Any]:
    env = BtcPokerMasterV5Env(episodes=episodes, thr30=thr30, thr60=thr60, fixed_eval=True)
    tot_pnl = tot_gw = tot_gl = 0.0
    tot_tr = tot_w = tot_penny = tot_exp = tot_tilt = tot_fold = tot_bank = tot_run = 0
    tot_seen = tot_pass = tot_pb = tot_so = 0
    gb_sum = hw = ae = 0.0
    gb_n = 0
    dds: List[float] = []

    for ep_i in range(len(episodes)):
        obs, _ = env.reset(options={"ep_idx": ep_i})
        done = False
        info: Dict[str, Any] = {}
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, _, done, _, info = env.step(act)
        tot_pnl += float(info.get("net_pnl", 0.0))
        tot_gw += float(info.get("gross_win", 0.0))
        tot_gl += float(info.get("gross_loss", 0.0))
        ntr = int(info.get("n_trades", 0))
        tot_tr += ntr
        tot_w += int(info.get("n_wins", 0))
        dds.append(float(info.get("max_dd", 0.0)))
        ae += float(info.get("avg_entry_lot", 0.01))
        hw += float(info.get("avg_hold_s", 0.0)) * ntr
        tot_penny += int(info.get("n_penny_exits", 0))
        tot_exp += int(info.get("n_explicit_exits", 0))
        tot_tilt += int(info.get("n_tilt_losses", 0))
        tot_fold += int(info.get("n_disc_folds", 0))
        tot_bank += int(info.get("n_chop_banks", 0))
        tot_run += int(info.get("n_runner_locks", 0))
        tot_seen += int(info.get("n_hands_seen", 0))
        tot_pass += int(info.get("n_passes", 0))
        tot_pb += int(info.get("n_pb_fills", 0))
        tot_so += int(info.get("n_stop_outs", 0))
        if float(info.get("avg_giveback_pct", 0.0)) > 0.0:
            gb_sum += float(info["avg_giveback_pct"])
            gb_n += 1

    pf = (tot_gw / tot_gl) if tot_gl > 1e-9 else (99.0 if tot_gw > 0 else 0.0)
    n_l = max(1, tot_tr - tot_w)
    return {
        "net_pnl": round(tot_pnl, 2),
        "gross_win": round(tot_gw, 2),
        "gross_loss": round(tot_gl, 2),
        "pf": round(min(99.0, pf), 3),
        "wr_pct": round(100.0 * tot_w / max(1, tot_tr), 1),
        "n_trades": int(tot_tr),
        "avg_win": round(tot_gw / max(1, tot_w), 3),
        "avg_loss": round(tot_gl / n_l, 3) if (tot_tr - tot_w) > 0 else 0.0,
        "max_dd": round(max(dds) if dds else 0.0, 2),
        "avg_entry_lot": round(ae / max(1, len(episodes)), 4),
        "avg_hold_s": round(hw / max(1, tot_tr), 1),
        "avg_giveback_pct": round(gb_sum / max(1, gb_n), 1),
        "penny_exits_pct": round(100.0 * tot_penny / max(1, tot_exp), 1),
        "tilt_losses_over_2usd": int(tot_tilt),
        "disc_folds": int(tot_fold),
        "chop_banks": int(tot_bank),
        "runner_locks": int(tot_run),
        "pb_fills": int(tot_pb),
        "stop_outs": int(tot_so),
        "pass_rate_pct": round(100.0 * tot_pass / max(1, tot_seen), 1),
    }


class CvarLagrangeV5CB(BaseCallback):
    def __init__(self, env_ref: BtcPokerMasterV5Env, label: str, update_every: int = 16, print_every: int = 10_000):
        super().__init__()
        self.env_ref = env_ref
        self.label = label
        self.update_every = update_every
        self.print_every = print_every
        self._dds: List[float] = []
        self._last_p = 0
        self._t0 = time.time()

    def _on_step(self) -> bool:
        for inf in (self.locals.get("infos") or []):
            if isinstance(inf, dict) and "max_dd" in inf:
                self._dds.append(float(inf["max_dd"]))
                if len(self._dds) >= self.update_every:
                    arr = np.sort(np.asarray(self._dds, dtype=np.float64))
                    c95 = float(arr[max(0, int(math.ceil(0.95 * len(arr))) - 1):].mean())
                    self.env_ref.set_cvar_lambda(
                        self.env_ref.cvar_lambda + 0.02 * (c95 - CVAR_DD_BUDGET) / CVAR_DD_BUDGET
                    )
                    self._dds.clear()
        if self.num_timesteps - self._last_p >= self.print_every:
            self._last_p = self.num_timesteps
            print(
                f"    [{self.label}] step={self.num_timesteps:,} lam={self.env_ref.cvar_lambda:.3f} elapsed={time.time()-self._t0:.1f}s",
                flush=True,
            )
        return True


def main() -> None:
    t0_all = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU"
    print(f"=== LAB W: PÓKERMESTER V5 (2-CARD POCKET PAIR 30s+60s + PRO-EXIT) on {device} ({gpu_name}) ===", flush=True)

    r30 = Reader60sEnsemble.load(READER_30S_PKL)
    r60 = Reader60sEnsemble.load(READER_60S_PKL)
    print(f"  Readers loaded | r30 Oct DirAUC={r30.auc_oct:.4f} | r60 Oct DirAUC={r60.auc_oct:.4f}", flush=True)

    apr_1s, _ = load_1s_npz(CACHE_APR_OCT_NPZ)
    nov_1s, _ = load_1s_npz(CACHE_NOV_EXAM_NPZ)
    dec_1s = load_dec_live_l2_as_1s()

    t_e = time.time()
    raw_train = _sample_raw_slices(apr_1s, 0, OCT1_2026_TS, n_slices=240, slice_len=7500, seed=42)
    raw_oct = _sample_raw_slices(apr_1s, OCT1_2026_TS, int(apr_1s["ts"][-1]), n_slices=24, slice_len=7500, seed=99)
    raw_nov = [_make_raw_ep(nov_1s, s, e, f"NOV_{i}") for i, (s, e) in enumerate(_find_continuous_segments(nov_1s["ts"], 1800, 60))]
    raw_dec = [_make_raw_ep(dec_1s, s, e, f"DEC_{i}") for i, (s, e) in enumerate(_find_continuous_segments(dec_1s["ts"], 900, 60))]

    train_eps = [enrich_episode_pocket_pair(e, r30, r60) for e in raw_train]
    oct_eps = [enrich_episode_pocket_pair(e, r30, r60) for e in raw_oct]
    nov_eps = [enrich_episode_pocket_pair(e, r30, r60) for e in raw_nov]
    dec_eps = [enrich_episode_pocket_pair(e, r30, r60) for e in raw_dec]
    print(f"  Enriched in {time.time()-t_e:.1f}s | train={len(train_eps)}x2h | oct={len(oct_eps)}x2h | nov={len(nov_eps)} | dec={len(dec_eps)}", flush=True)

    # Baselines first (zero leakage!)
    fb_wide = {
        "oct_oos": eval_fixed_baseline(oct_eps, 0.18, 0.14),
        "nov_blind": eval_fixed_baseline(nov_eps, 0.18, 0.14),
        "dec_blind": eval_fixed_baseline(dec_eps, 0.18, 0.14),
    }
    fb_snip = {
        "oct_oos": eval_fixed_baseline(oct_eps, 0.22, 0.18),
        "nov_blind": eval_fixed_baseline(nov_eps, 0.22, 0.18),
        "dec_blind": eval_fixed_baseline(dec_eps, 0.22, 0.18),
    }
    print(f"  [BASE 0.18/0.14] OCT=${fb_wide['oct_oos']['net_pnl']:+.2f} | NOV=${fb_wide['nov_blind']['net_pnl']:+.2f} (PF {fb_wide['nov_blind']['pf']:.2f}, {fb_wide['nov_blind']['n_trades']}tr) | DEC=${fb_wide['dec_blind']['net_pnl']:+.2f} (PF {fb_wide['dec_blind']['pf']:.2f}, {fb_wide['dec_blind']['n_trades']}tr)", flush=True)
    print(f"  [BASE 0.22/0.18] OCT=${fb_snip['oct_oos']['net_pnl']:+.2f} | NOV=${fb_snip['nov_blind']['net_pnl']:+.2f} (PF {fb_snip['nov_blind']['pf']:.2f}, {fb_snip['nov_blind']['n_trades']}tr) | DEC=${fb_snip['dec_blind']['net_pnl']:+.2f} (PF {fb_snip['dec_blind']['pf']:.2f}, {fb_snip['dec_blind']['n_trades']}tr)", flush=True)

    print("\n=== STAGE B: 3-ROUND DENSE 2-CARD TQC TRAINING (120k steps) ===", flush=True)
    env_tr = BtcPokerMasterV5Env(train_eps, thr30=0.18, thr60=0.14, cvar_lambda=0.15, seed=701)
    pm = TQC(
        "MlpPolicy", env_tr, learning_rate=2.5e-4, batch_size=256, buffer_size=200_000,
        learning_starts=1_500, train_freq=16, gradient_steps=4, gamma=0.99, tau=0.005,
        top_quantiles_to_drop_per_net=2,
        policy_kwargs=dict(net_arch=[256, 256, 128], n_quantiles=25, n_critics=2),
        device=device, seed=701, verbose=0,
    )

    best_oct_sc = -1e18
    best_round = 0
    best_tmp = MODELS_DIR / "_lab_w_best_tmp.zip"
    round_log = []

    for r in (1, 2, 3):
        pm.learn(
            total_timesteps=40_000,
            callback=CvarLagrangeV5CB(env_tr, f"PM5_R{r}"),
            reset_num_timesteps=(r == 1),
        )
        m_w = eval_v5(pm, oct_eps, 0.18, 0.14)
        m_s = eval_v5(pm, oct_eps, 0.22, 0.18)
        sc = (m_w["net_pnl"] + m_s["net_pnl"]) - 0.20 * max(m_w["max_dd"], m_s["max_dd"])
        round_log.append({"round": r, "oct_score": round(sc, 2), "wide": m_w, "sniper": m_s})
        print(
            f"  [R{r} OCT OOS] WIDE=${m_w['net_pnl']:+.2f} (PF {m_w['pf']:.2f}, WR {m_w['wr_pct']:.1f}%, {m_w['n_trades']}tr, pass {m_w['pass_rate_pct']:.0f}%) | "
            f"SNIP=${m_s['net_pnl']:+.2f} (PF {m_s['pf']:.2f}, {m_s['n_trades']}tr) | Score={sc:+.2f}",
            flush=True,
        )
        if sc > best_oct_sc:
            best_oct_sc, best_round = sc, r
            pm.save(str(best_tmp))

    print(f"\n  WINNER CHECKPOINT: Round {best_round} (Oct OOS Score={best_oct_sc:+.2f})", flush=True)
    best_pm = TQC.load(str(best_tmp), device=device)
    best_pm.save(str(PM5_MODEL_PATH))

    print("\n=== STAGE C: ZERO-LEAKAGE BLIND FINAL EXAM (NOV & DEC) ===", flush=True)
    pm5_wide = {
        "oct_oos": eval_v5(best_pm, oct_eps, 0.18, 0.14),
        "nov_blind": eval_v5(best_pm, nov_eps, 0.18, 0.14),
        "dec_blind": eval_v5(best_pm, dec_eps, 0.18, 0.14),
    }
    pm5_snip = {
        "oct_oos": eval_v5(best_pm, oct_eps, 0.22, 0.18),
        "nov_blind": eval_v5(best_pm, nov_eps, 0.22, 0.18),
        "dec_blind": eval_v5(best_pm, dec_eps, 0.22, 0.18),
    }

    for tag, d in (
        ("FIXED_BASE_018_014", fb_wide),
        ("FIXED_BASE_022_018", fb_snip),
        ("PM5_WIDE_018_014", pm5_wide),
        ("PM5_SNIPER_022_018", pm5_snip),
    ):
        for k in ("oct_oos", "nov_blind", "dec_blind"):
            m = d[k]
            print(
                f"  {tag:19s} {k:10s} | PnL=${m['net_pnl']:+7.2f} | PF={m['pf']:.3f} | WR={m['wr_pct']:.1f}% | "
                f"AvgW=${m['avg_win']:.2f}/L=${m['avg_loss']:.2f} | DD=${m['max_dd']:.2f} | TR={m['n_trades']:3d} | "
                f"GB={m['avg_giveback_pct']:.1f}% | Penny={m['penny_exits_pct']:.1f}% | Tilt>$2={m['tilt_losses_over_2usd']}",
                flush=True,
            )

    def _passes_gate(d: Dict[str, Dict[str, Any]]) -> bool:
        nv, dc = d["nov_blind"], d["dec_blind"]
        return (
            nv["net_pnl"] > 0.0 and dc["net_pnl"] > 0.0
            and nv["pf"] >= 1.05 and dc["pf"] >= 1.05
            and nv["n_trades"] >= 20 and dc["n_trades"] >= 20
        )

    verdict = "PROMOTE_TO_WINGMAN" if (_passes_gate(pm5_wide) or _passes_gate(pm5_snip)) else "KEEP_TRAINING"

    report = {
        "ticket": "LAB-W-POKERMASTER-V5-POCKET-PAIR",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0_all, 1),
        "device": device,
        "gpu": gpu_name,
        "winner_round": best_round,
        "best_oct_score": round(best_oct_sc, 2),
        "round_log": round_log,
        "fixed_base_018_014": fb_wide,
        "fixed_base_022_018": fb_snip,
        "pm5_wide_018_014": pm5_wide,
        "pm5_sniper_022_018": pm5_snip,
        "verdict": verdict,
        "model_path": str(PM5_MODEL_PATH),
    }
    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    def _cell(m: Dict[str, Any]) -> str:
        return f"${m['net_pnl']:+.2f} (PF {m['pf']:.2f}, WR {m['wr_pct']:.1f}%, DD ${m['max_dd']:.1f}, {m['n_trades']}tr)"

    lines = [
        "# Lab W — Pókermester v5 (2-Lapos Kézolvasó `30s+60s` + Profi Kilépő)",
        "",
        f"- **Generated (UTC):** `{report['generated_utc']}` | **Elapsed:** `{report['elapsed_sec']}s`",
        f"- **GPU:** `{gpu_name}` | **Readers:** `30s (AUC {r30.auc_oct:.4f})` + `60s (AUC {r60.auc_oct:.4f})`",
        f"- **Winner Checkpoint:** Round `{best_round}` (Oct OOS Score `{best_oct_sc:+.2f}`)",
        f"- **Verdict:** **`{verdict}`**",
        "",
        "| Modell | OCT OOS | NOV Vak | DEC Vak |",
        "|---|---|---|---|",
        f"| `FIXED_BASE_018_014` | {_cell(fb_wide['oct_oos'])} | {_cell(fb_wide['nov_blind'])} | {_cell(fb_wide['dec_blind'])} |",
        f"| `FIXED_BASE_022_018` | {_cell(fb_snip['oct_oos'])} | {_cell(fb_snip['nov_blind'])} | {_cell(fb_snip['dec_blind'])} |",
        f"| `PM5_WIDE_018_014` | {_cell(pm5_wide['oct_oos'])} | {_cell(pm5_wide['nov_blind'])} | {_cell(pm5_wide['dec_blind'])} |",
        f"| `PM5_SNIPER_022_018` | {_cell(pm5_snip['oct_oos'])} | {_cell(pm5_snip['nov_blind'])} | {_cell(pm5_snip['dec_blind'])} |",
        "",
        "## Exit minőség (NOV vak)",
        "",
        "| Változat | AvgWin | AvgLoss | Giveback% | Penny% | Tilt>$2 | DiscFolds | ChopBanks | RunnerLocks | Pass% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, m in (
        ("PM5_WIDE_018_014", pm5_wide["nov_blind"]),
        ("PM5_SNIPER_022_018", pm5_snip["nov_blind"]),
        ("FIXED_BASE_018_014", fb_wide["nov_blind"]),
        ("FIXED_BASE_022_018", fb_snip["nov_blind"]),
    ):
        lines.append(
            f"| `{tag}` | ${m['avg_win']:.2f} | ${m['avg_loss']:.2f} | {m['avg_giveback_pct']:.1f}% | "
            f"{m['penny_exits_pct']:.1f}% | {m['tilt_losses_over_2usd']} | {m['disc_folds']} | "
            f"{m['chop_banks']} | {m['runner_locks']} | {m['pass_rate_pct']:.1f}% |"
        )
    lines.append("")
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nDONE ({verdict}) in {report['elapsed_sec']}s -> {REPORT_MD.name}", flush=True)


if __name__ == "__main__":
    main()
