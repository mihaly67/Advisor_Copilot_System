#!/usr/bin/env python3
"""
lab_v_pokermaster_v4_pro_exit.py
================================
Lab V — Pókermester v4 ("Pro Exit Poker Player"):
  * Reuses the 149.7M real IC Markets BTCUSD 1s dataset (Apr-Sep train, Oct OOS gate,
    blind Nov & Dec final exams) and pre-trained 60s Hand-Reader (lab_r_reader_60s.pkl,
    Oct DirAUC = 0.5554, 59-61% top-edge WR across Oct/Nov/Dec!).
  * 34-dim strictly causal pure Poker Table observation (v3's 32 dims + oldest position
    age + momentum alignment with 60s Hand-Reader).
  * Explicit 4-Regime Pro Poker Exit Shaping:
      1. DISCIPLINED_FOLD_BONUS: rewards folding losing hands early (-$0.35..-1.50)
         when the hand turns against us or stalls >=30s.
      2. TILT_HOLD_PENALTY: punishes holding losing pots <= -$1.40 without folding.
      3. SCARED_PENNY_PENALTY: punishes banking tiny crumbs (<max($0.45, 3*spr*lot))
         during strong alive momentum (ER >= 0.32 & reader aligned >= +0.08).
      4. ANTI_GREED_LOCK + CHOP_BANK + SHARP_GIVEBACK_PENALTY:
         - Chop quick-bank bonus (+0.35 * banked_win)
         - Runner lock bonus (+0.40 * banked_win when peak >= $1.50 & banked >= 65% peak)
         - Sharp giveback penalty (-0.55 * drop) when watching peak >= $0.90 drop < 68%.
  * Softer CVaR Lagrange ceiling (lam_cvar capped at 0.60, NEVER 1.46 paralysis!).
  * 4-Round Shark League Self-Play on Quadro P4000 (cuda:0): 160k TQC + 30k Shark steps.
"""
from __future__ import annotations

import json
import math
import pickle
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
    _build_poker_episodes,
    _find_continuous_segments,
)
from wingman_academy.lab_n_pokermaster_v2_selfplay import (
    MAX_PENDS,
    MAX_POS,
    _advance_pokermaster_bars,
    _mc_eval_5_plays,
    decode_pokermaster_action,
    warmup_mc_council,
)
from wingman_academy.lab_o_pokermaster_v3_workshop import (
    CVAR_DD_BUDGET,
    ENTRY_CD_SEC,
    LOT_UNIT,
    PLAY_NAMES_V3,
    STEP_SEC,
    _make_raw_ep,
    _sample_raw_slices,
    compute_causal_micro_features,
)

READER_60S_PKL = MODELS_DIR / "lab_r_reader_60s.pkl"
PM4_MODEL_PATH = MODELS_DIR / "lab_v_pokermaster_v4_tqc.zip"
SHARK_BOSS_V4_PATH = MODELS_DIR / "lab_v_shark_boss_v4_tqc.zip"
REPORT_JSON = MODELS_DIR / "lab_v_pokermaster_v4_report.json"
REPORT_MD = MODELS_DIR / "LAB_V_POKERMASTER_V4_REPORT.md"

CVAR_LAM_MAX = 0.60


class Reader60sEnsemble:
    """Wrapper for lab_r_reader_60s.pkl ({'lgb', 'cat', 'auc_oct'})."""

    def __init__(self, lgb_model: Any, cat_model: Any, auc_oct: float = 0.5554, best_thr: float = 0.25):
        self.lgb_model = lgb_model
        self.cat_model = cat_model
        self.auc_oct = float(auc_oct)
        self.best_thr = float(best_thr)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X32 = np.asarray(X, dtype=np.float32)
        p_lgb = np.asarray(self.lgb_model.predict_proba(X32), dtype=np.float32)
        p_cat = np.asarray(self.cat_model.predict_proba(X32), dtype=np.float32)
        return 0.5 * (p_lgb + p_cat)

    @classmethod
    def load(cls, path: Path = READER_60S_PKL) -> "Reader60sEnsemble":
        with open(path, "rb") as f:
            d = pickle.load(f)
        return cls(
            lgb_model=d["lgb"],
            cat_model=d["cat"],
            auc_oct=float(d.get("auc_oct", 0.5554)),
            best_thr=0.25,
        )


def enrich_episode_60s(ep: Dict[str, Any], reader: Reader60sEnsemble) -> Dict[str, Any]:
    feats, atr_1m = compute_causal_micro_features(
        ep["bid_last"], ep["ask_last"],
        ep["bid_min"], ep["bid_max"],
        ep["ask_min"], ep["ask_max"],
        stride=1,
    )
    probs = reader.predict_proba(feats)  # (n, 3): [p_short, p_chop, p_long]
    p_s = probs[:, 0].astype(np.float32)
    p_c = probs[:, 1].astype(np.float32)
    p_l = probs[:, 2].astype(np.float32)
    h_edge = (p_l - p_s).astype(np.float32)
    h_conf = (np.maximum(p_l, p_s) - p_c).astype(np.float32)

    out = dict(ep)
    out["atr_1m"] = atr_1m
    out["er_5m"] = feats[:, 14].astype(np.float32)
    out["vol_shock"] = feats[:, 20].astype(np.float32)
    out["ema_disp_atr"] = feats[:, 19].astype(np.float32)
    out["r_15s"] = (feats[:, 1] * atr_1m).astype(np.float32)
    out["sig_dir"] = np.where(h_edge >= 0.10, 1.0, np.where(h_edge <= -0.10, -1.0, 0.0)).astype(np.float32)
    out["smc_dir"] = np.where(feats[:, 5] >= 0.35, 1.0, np.where(feats[:, 5] <= -0.35, -1.0, 0.0)).astype(np.float32)
    out["p_long"] = p_l
    out["p_short"] = p_s
    out["hand_edge"] = h_edge
    out["hand_conf"] = h_conf
    return out


class BtcPokerMasterV4Env(gym.Env):
    """34-dim strictly causal Poker Table env with 4-Regime Pro Exit Shaping."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        episodes: List[Dict[str, Any]],
        modes: List[str],
        shark_pool: Optional[List[Any]] = None,
        cvar_lambda: float = 0.20,
        fixed_eval: bool = False,
        max_ep_steps: int = 240,
        selective_gate_thr: float = 0.0,
        seed: int = 42,
    ):
        super().__init__()
        self.episodes = episodes
        self.modes = modes
        self.shark_pool = shark_pool or []
        self.cvar_lambda = float(min(CVAR_LAM_MAX, max(0.0, cvar_lambda)))
        self.fixed_eval = bool(fixed_eval)
        self.max_ep_steps = int(max_ep_steps)
        self.selective_gate_thr = float(selective_gate_thr)
        self._rng = np.random.default_rng(seed)

        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(34,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(7,), dtype=np.float32)

        self._pos_dir = np.zeros(MAX_POS, dtype=np.int32)
        self._pos_px = np.zeros(MAX_POS, dtype=np.float64)
        self._pos_lot = np.zeros(MAX_POS, dtype=np.float64)
        self._pos_open_t = np.zeros(MAX_POS, dtype=np.int64)
        self._pend_dir = np.zeros(MAX_PENDS, dtype=np.int32)
        self._pend_px = np.zeros(MAX_PENDS, dtype=np.float64)
        self._pend_lot = np.zeros(MAX_PENDS, dtype=np.float64)

        self._reset_counters()
        self._select_episode(0)

    def set_cvar_lambda(self, val: float) -> None:
        self.cvar_lambda = float(min(CVAR_LAM_MAX, max(0.0, val)))

    def _reset_counters(self) -> None:
        self._n_pos = 0
        self._n_pend = 0
        self._rg_active = 0
        self._rg_dir = 0
        self._rg_px = 0.0
        self._anchor_dir = 0
        self._anchor_px = 0.0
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
        # Detailed exit telemetry
        self._sum_giveback_pct = 0.0
        self._n_giveback_obs = 0
        self._n_penny_exits = 0
        self._n_tilt_losses = 0
        self._n_disc_folds = 0
        self._n_chop_banks = 0
        self._n_runner_locks = 0
        self._n_explicit_exits = 0

    def _select_episode(self, ep_idx: Optional[int] = None) -> None:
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
            self._t = min(300, max(1, n // 10))
            self._t_end = n - 2
        else:
            max_start = max(300, n - self.max_ep_steps * STEP_SEC - 20)
            self._t = int(self._rng.integers(300, max_start + 1)) if max_start > 300 else 300
            self._t_end = min(n - 2, self._t + self.max_ep_steps * STEP_SEC)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._reset_counters()
        self._pos_dir[:] = 0
        self._pend_dir[:] = 0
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

    def _oldest_pos_age(self) -> float:
        if self._n_pos <= 0:
            return 0.0
        oldest = int(self._pos_open_t[0])
        for i in range(1, self._n_pos):
            if int(self._pos_open_t[i]) < oldest:
                oldest = int(self._pos_open_t[i])
        return float(max(0, self._t - oldest))

    def _close_all(self, b_last: float, a_last: float, t: int) -> Tuple[int, float, float]:
        n_closed = 0
        churn_pen = 0.0
        bonus = 0.0
        spr = max(0.5, a_last - b_last)
        for i in range(self._n_pos):
            d_i = int(self._pos_dir[i])
            l_i = float(self._pos_lot[i])
            p_i = float(self._pos_px[i])
            c_px = b_last if d_i > 0 else a_last
            pnl = ((c_px - p_i) if d_i > 0 else (p_i - c_px)) * l_i
            hold_t = float(t - self._pos_open_t[i])
            self._realized += pnl
            self._n_trades += 1
            n_closed += 1
            self._hold_sum += hold_t
            if pnl >= 0.0:
                self._gross_win += pnl
                self._n_wins += 1
                if pnl > 2.5 * spr * l_i:
                    bonus += 0.12 * pnl
            else:
                self._gross_loss += -pnl
                if pnl <= -2.0:
                    self._n_tilt_losses += 1
                if hold_t < 15.0:
                    churn_pen += 0.012
        self._n_pos = 0
        self._n_pend = 0
        self._rg_active = 0
        self._anchor_dir = 0
        self._basket_peak = 0.0
        return n_closed, bonus, churn_pen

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
        p_long = float(ep["p_long"][t])
        p_short = float(ep["p_short"][t])
        h_edge = float(ep["hand_edge"][t])
        h_conf = float(ep["hand_conf"][t])

        hand_strength = h_edge * (0.5 + 0.5 * er_5m) + 0.4 * smc_d
        adv_press = float(np.clip(self._adv_pressure, -3.0, 3.0))
        inv_heat = (float(self._n_pos) / 6.0) * vol_sh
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

        # 2 new Lab V Pro-Exit dims (strictly causal!)
        net_sign = 1.0 if net > 1e-6 else (-1.0 if net < -1e-6 else 0.0)
        pos_age_norm = float(min(3.0, self._oldest_pos_age() / 180.0))
        momentum_align = float(h_edge * net_sign * (0.5 + 0.5 * er_5m))

        o = np.array(
            [
                sig_d, smc_d, er_5m, vol_sh - 1.0,
                float(ep["ema_disp_atr"][t]), r15_atr, spr / atr, net / 0.10,
                fl / 3.0, self._basket_peak / 3.0, self._n_pend / 6.0, float(self._rg_active),
                hand_strength, adv_press, inv_heat, cvar_headroom,
                r15_atr - self._prev_r15s_atr, er_5m - self._prev_er5m,
                vol_sh - self._prev_vol_sh, (fl - self._prev_fl_pl) / 3.0,
                self._last_intent, self._last_entry_lot / 0.05, self._last_pb_lot / 0.04, self._win_rate_ema,
                p_long, p_short, h_edge, h_conf,
                session_stack_norm, session_eq_vs_peak, profit_giveback_ratio, stack_stance,
                pos_age_norm, momentum_align,
            ],
            dtype=np.float32,
        )
        return np.clip(np.nan_to_num(o, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0)

    def _shark_obs(self) -> np.ndarray:
        ep = self._ep
        t = min(self._t, len(ep["bid_last"]) - 1)
        b = float(ep["bid_last"][t]) + self._lp_skew
        a = float(ep["ask_last"][t]) + self._lp_skew
        atr = max(12.0, float(ep["atr_1m"][t]))
        fl, net = self._floating_and_inv(b, a)
        return np.clip(
            np.nan_to_num(
                np.array(
                    [
                        float(ep["hand_edge"][t]), float(ep["smc_dir"][t]), float(ep["er_5m"][t]),
                        float(ep["vol_shock"][t]) - 1.0, float(ep["r_15s"][t]) / atr,
                        net / 0.10, fl / 3.0, self._n_pos / 6.0, self._n_pend / 6.0, float(self._rg_active),
                    ],
                    dtype=np.float32,
                ),
                nan=0.0, posinf=5.0, neginf=-5.0,
            ),
            -5.0, 5.0,
        )

    def _apply_pokermaster_step(
        self, action: np.ndarray, shark_skew_target: float, shark_spread_mult: float, shark_active: int
    ) -> Tuple[float, float, float, float]:
        ep = self._ep
        t = self._t
        b_now = float(ep["bid_last"][t]) + self._lp_skew
        a_now = float(ep["ask_last"][t]) + self._lp_skew
        spr = max(0.5, a_now - b_now)
        atr = max(12.0, float(ep["atr_1m"][t]))
        broker_min_d = max(1.05 * spr, 2.0)

        self._prev_r15s_atr = float(ep["r_15s"][t]) / atr
        self._prev_er5m = float(ep["er_5m"][t])
        self._prev_vol_sh = float(ep["vol_shock"][t])
        fl_now, net_now = self._floating_and_inv(b_now, a_now)
        self._prev_fl_pl = fl_now
        pos_age_now = self._oldest_pos_age()

        dec = decode_pokermaster_action(action)
        intent = dec["intent"]
        entry_lot = dec["entry_lot"]
        pb_lot = dec["pb_lot"]
        pb_base_d = max(broker_min_d, dec["pb_base_atr"] * atr)
        pb_step_d = max(max(0.5 * spr, 2.0), dec["pb_step_atr"] * atr)
        pb_rings = dec["pb_rings"]
        deepest_pb_d = pb_base_d + max(0, pb_rings - 1) * pb_step_d if pb_rings > 0 else 0.0

        self._last_intent = intent
        self._last_entry_lot = entry_lot
        self._last_pb_lot = pb_lot
        if fl_now > self._basket_peak:
            self._basket_peak = fl_now

        h_edge = float(ep["hand_edge"][t])
        er_now = float(ep["er_5m"][t])
        close_bonus = 0.0
        exit_shaping = 0.0
        churn_pen = 0.0
        prev_fl_for_gb = fl_now
        prev_peak_for_gb = self._basket_peak
        net_dir_sign = 1.0 if net_now > 1e-6 else (-1.0 if net_now < -1e-6 else 0.0)
        net_abs_lot = abs(net_now)
        penny_thr = max(0.45, 3.0 * spr * max(0.01, net_abs_lot))
        explicitly_banked = False

        if spr <= 35.0:
            if -0.48 <= intent < -0.18 and self._n_pos > 0:
                realized_before = self._realized
                _nc, close_bonus, churn_pen = self._close_all(b_now, a_now, t)
                banked_win = self._realized - realized_before
                explicitly_banked = True
                self._n_explicit_exits += 1
                if prev_peak_for_gb >= 0.60:
                    gb = max(0.0, (prev_peak_for_gb - banked_win) / max(0.60, prev_peak_for_gb))
                    self._sum_giveback_pct += float(min(2.0, gb))
                    self._n_giveback_obs += 1

                # Regime 1: DISCIPLINED FOLD BONUS (cut bad hand early before -$5 tilt!)
                if -1.50 <= fl_now <= -0.35 and (
                    (net_dir_sign != 0.0 and (h_edge * net_dir_sign) <= -0.05) or pos_age_now >= 30.0
                ):
                    exit_shaping += 0.30 * min(1.2, abs(fl_now))
                    self._n_disc_folds += 1
                # Regime 3: SCARED-PENNY PENALTY (don't grab crumbs in strong aligned runner!)
                elif 0.0 < banked_win < penny_thr and er_now >= 0.32 and (
                    net_dir_sign != 0.0 and (h_edge * net_dir_sign) >= 0.08
                ):
                    exit_shaping -= 0.25
                    self._n_penny_exits += 1
                # Regime 4a: RUNNER LOCK BONUS
                elif banked_win > 0.0 and prev_peak_for_gb >= 1.50 and banked_win >= 0.65 * prev_peak_for_gb:
                    exit_shaping += 0.40 * banked_win
                    self._n_runner_locks += 1
                # Regime 4b: CHOP QUICK-BANK BONUS
                elif banked_win >= 0.50 and (
                    er_now < 0.28 or (net_dir_sign != 0.0 and (h_edge * net_dir_sign) <= 0.02)
                ):
                    exit_shaping += 0.35 * banked_win
                    self._n_chop_banks += 1
            elif intent > 0.48 or intent < -0.48:
                want_dir = 1 if intent > 0.48 else -1
                gate_ok = True
                if self.selective_gate_thr > 0.0 and self._n_pos == 0:
                    gate_ok = (h_edge * want_dir) >= self.selective_gate_thr
                if gate_ok and self._n_pos < MAX_POS and (t - self._last_mkt_t) >= ENTRY_CD_SEC:
                    same_ok = (self._n_pos == 0) or (
                        (want_dir > 0 and net_now > 0.0) or (want_dir < 0 and net_now < 0.0)
                    )
                    if same_ok:
                        epx = a_now if want_dir > 0 else b_now
                        min_gap = max(broker_min_d, 0.45 * atr)
                        too_near = any(
                            self._pos_dir[i] == want_dir and abs(epx - self._pos_px[i]) < min_gap
                            for i in range(self._n_pos)
                        )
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

            _fl_after, net_after = self._floating_and_inv(b_now, a_now)
            if abs(net_after) > 1e-6:
                want_rg_dir = -1 if net_after > 0.0 else 1
                rg_ref = (
                    self._anchor_px
                    if (self._anchor_dir == -want_rg_dir and self._anchor_px > 0.0)
                    else (b_now if want_rg_dir < 0 else a_now)
                )
                tight_mult = 0.65 if (0.18 < intent <= 0.48) else 1.0
                rg_d = max(broker_min_d * 1.5, deepest_pb_d + dec["rg_buffer_atr"] * atr * tight_mult)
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
            adv_lp, self._lp_skew, shark_skew_target, shark_spread_mult, shark_active,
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
            _nc2, b2, c2 = self._close_all(b_end, a_end, self._t)
            close_bonus += b2
            churn_pen += c2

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
        monster_ante = -0.004 if (
            self._n_pos == 0 and self._n_pend == 0 and abs(h_edge) > 0.25 and er_now > 0.30 and spr <= 15.0
        ) else 0.0
        chop_bet_pen = -0.012 * ((entry_lot / 0.01) - 1.0) * vol_sh * max(0.0, 1.0 - er_now)
        crowd_pen = -0.006 * max(0, self._n_pos - 3) * vol_sh - 0.003 * max(0, self._n_pend - 3)

        # Regime 2: TILT-HOLD PENALTY (punish holding losers past -$1.40 without folding!)
        tilt_pen = 0.0
        if (not explicitly_banked) and self._n_pos > 0 and fl_end <= -1.40:
            tilt_pen = -0.35 * max(0.0, -fl_end - 1.20)

        # Regime 4c: SHARP GREED-GIVEBACK PENALTY (peak >= $0.90 dropped below 68%!)
        giveback_pen = 0.0
        if (not explicitly_banked) and self._n_pos > 0 and prev_peak_for_gb >= 0.90 and fl_end < 0.68 * prev_peak_for_gb:
            giveback_pen = -0.55 * max(0.0, prev_fl_for_gb - fl_end)

        win_stack_cvar_extra = 0.15 if self._realized > 2.0 else 0.0
        reward = float(
            delta_eq
            - (0.15 + self.cvar_lambda + win_stack_cvar_extra) * delta_dd
            + monster_ante
            + close_bonus
            + exit_shaping
            + tilt_pen
            + giveback_pen
            - churn_pen
            + chop_bet_pen
            + crowd_pen
            - 0.0015 * abs(net_end) * vol_sh
        )
        self._eq_prev = eq
        self._dd_prev = dd
        return delta_eq, delta_dd, reward, float(terminated)

    def step(self, action: np.ndarray):
        sk_t, spr_m, sk_act = 0.0, 1.0, 0
        if self._mode == "shark" and self._active_shark is not None:
            s_act, _ = self._active_shark.predict(self._shark_obs(), deterministic=self.fixed_eval)
            sa = np.clip(np.asarray(s_act, dtype=np.float32).reshape(-1), -1.0, 1.0)
            atr_now = max(12.0, float(self._ep["atr_1m"][min(self._t, len(self._ep["atr_1m"]) - 1)]))
            sk_t = float(sa[0]) * 0.65 * atr_now + float(sa[2]) * 0.25 * atr_now
            spr_m = 1.0 + 0.4 * (float(sa[1]) + 1.0)
            sk_act = 1
        _deq, _ddd, rew, tf = self._apply_pokermaster_step(action, sk_t, spr_m, sk_act)
        terminated = bool(tf > 0.5)
        info = {}
        if terminated:
            n_tr = self._n_trades
            n_l = max(1, n_tr - self._n_wins)
            info = {
                "net_pnl": self._realized,
                "gross_win": self._gross_win,
                "gross_loss": self._gross_loss,
                "n_trades": n_tr,
                "n_wins": self._n_wins,
                "avg_win": (self._gross_win / max(1, self._n_wins)) if self._n_wins > 0 else 0.0,
                "avg_loss": (self._gross_loss / n_l) if (n_tr - self._n_wins) > 0 else 0.0,
                "max_dd": self._max_dd,
                "max_open_pos": self._max_open_pos,
                "avg_open_pos": (self._pos_sum / self._step_cnt) if self._step_cnt > 0 else 0.0,
                "avg_entry_lot": (self._e_lot_sum / self._lot_cnt) if self._lot_cnt > 0 else LOT_UNIT,
                "avg_pb_lot": (self._p_lot_sum / self._lot_cnt) if self._lot_cnt > 0 else LOT_UNIT,
                "max_entry_lot": self._max_entry_lot if self._lot_cnt > 0 else LOT_UNIT,
                "pb_fills": self._pb_fills,
                "rearguard_triggers": self._rg_triggers,
                "avg_hold_s": (self._hold_sum / n_tr) if n_tr > 0 else 0.0,
                "avg_giveback_pct": (100.0 * self._sum_giveback_pct / max(1, self._n_giveback_obs)) if self._n_giveback_obs > 0 else 0.0,
                "n_penny_exits": self._n_penny_exits,
                "n_explicit_exits": self._n_explicit_exits,
                "n_tilt_losses": self._n_tilt_losses,
                "n_disc_folds": self._n_disc_folds,
                "n_chop_banks": self._n_chop_banks,
                "n_runner_locks": self._n_runner_locks,
            }
        return self._obs(), rew, terminated, False, info


class SharkAdversaryV4Env(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, episodes: List[Dict], frozen_pm: Any, max_ep_steps: int = 240, seed: int = 77):
        super().__init__()
        self._inner = BtcPokerMasterV4Env(
            episodes=episodes, modes=["poker"] * len(episodes), fixed_eval=False, max_ep_steps=max_ep_steps, seed=seed
        )
        self._pm = frozen_pm
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(10,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        self._inner.reset(seed=seed, options=options)
        return self._inner._shark_obs(), {}

    def step(self, sa_in: np.ndarray):
        sa = np.clip(np.asarray(sa_in, dtype=np.float32).reshape(-1), -1.0, 1.0)
        pm_act, _ = self._pm.predict(self._inner._obs(), deterministic=True)
        atr_now = max(12.0, float(self._inner._ep["atr_1m"][min(self._inner._t, len(self._inner._ep["atr_1m"]) - 1)]))
        sk_t = float(sa[0]) * 0.65 * atr_now + float(sa[2]) * 0.25 * atr_now
        spr_m = 1.0 + 0.4 * (float(sa[1]) + 1.0)
        deq, _ddd, _pr, tf = self._inner._apply_pokermaster_step(pm_act, sk_t, spr_m, shark_active=1)
        return self._inner._shark_obs(), float(-deq - 0.08 * float(np.dot(sa, sa))), bool(tf > 0.5), False, {}


def _build_6_cands_v4(raw_act: np.ndarray, h_edge: float) -> np.ndarray:
    d_s = 1.0 if h_edge >= 0.0 else -1.0
    c = np.zeros((6, 7), dtype=np.float32)
    c[0] = np.clip(np.asarray(raw_act, dtype=np.float32).reshape(7), -1.0, 1.0)
    c[1] = np.array([0.30, -1.0, -1.0, 0.30, 0.20, -0.35, -0.60], dtype=np.float32)          # CHECK_TIGHT
    c[2] = np.array([0.62 * d_s, -0.50, -0.35, -0.25, -0.15, -0.15, -0.20], dtype=np.float32)  # SNIPER_PROBE
    c[3] = np.array([0.78 * d_s, 0.00, -0.35, -0.45, -0.10, 0.15, 0.20], dtype=np.float32)     # VALUE_RAISE
    c[4] = np.array([0.92 * d_s, 0.75, 0.35, -0.55, 0.05, 0.45, 0.60], dtype=np.float32)       # MONSTER_PRESS
    c[5] = np.array([-0.35, -1.0, -1.0, 0.30, 0.20, -0.35, -1.0], dtype=np.float32)            # BANK_CHIPS / FOLD
    return c


def select_best_poker_play_v4(
    model: Any, obs34: np.ndarray, atr: float, spr: float, h_edge: float,
    er_5m: float, net_lots: float, tot_pl: float, vol_shock: float, seed_val: int = 42,
) -> Tuple[np.ndarray, str]:
    oa = np.asarray(obs34, dtype=np.float32).reshape(34)
    raw_act, _ = model.predict(oa, deterministic=True)
    cands = _build_6_cands_v4(raw_act, h_edge)
    n_c = cands.shape[0]
    with torch.no_grad():
        obs_t = torch.as_tensor(np.repeat(oa[None, :], n_c, axis=0), dtype=torch.float32, device=model.device)
        act_t = torch.as_tensor(cands, dtype=torch.float32, device=model.device)
        q_out = model.critic(obs_t, act_t)
        q_flat = q_out.permute(1, 0, 2).reshape(n_c, -1)
        q_sorted, _ = torch.sort(q_flat, dim=1)
        k20 = max(1, int(q_sorted.shape[1] * 0.20))
        c_sc = (q_sorted.mean(dim=1) - 0.50 * torch.clamp(-q_sorted[:, :k20].mean(dim=1), min=0.0)).detach().cpu().numpy()
    m_sc = _mc_eval_5_plays(
        cands, float(atr), float(spr), float(np.sign(h_edge)),
        float(er_5m), float(net_lots), float(tot_pl), float(vol_shock), int(seed_val) & 0x7FFFFFFF,
    )
    cn = (c_sc - float(np.mean(c_sc))) / max(1e-3, float(np.std(c_sc)))
    mn = (m_sc - float(np.mean(m_sc))) / max(1e-3, float(np.std(m_sc)))
    bi = int(np.argmax(0.65 * cn + 0.35 * mn))
    return cands[bi].copy(), PLAY_NAMES_V3[bi]


class CvarLagrangeV4CB(BaseCallback):
    def __init__(self, env_ref: BtcPokerMasterV4Env, label: str, update_every: int = 16, print_every: int = 10_000):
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
                        self.env_ref.cvar_lambda + 0.025 * (c95 - CVAR_DD_BUDGET) / CVAR_DD_BUDGET
                    )
                    self._dds.clear()
        if self.num_timesteps - self._last_p >= self.print_every:
            self._last_p = self.num_timesteps
            print(
                f"    [{self.label}] step={self.num_timesteps:,} lam={self.env_ref.cvar_lambda:.3f} elapsed={time.time()-self._t0:.1f}s",
                flush=True,
            )
        return True


def eval_v4(
    model: Any, episodes: List[Dict], mode: str, shark_pool: Optional[List[Any]] = None,
    use_council: bool = False, selective_gate_thr: float = 0.0,
) -> Dict[str, Any]:
    env = BtcPokerMasterV4Env(
        episodes=episodes, modes=[mode] * len(episodes), shark_pool=shark_pool,
        fixed_eval=True, selective_gate_thr=selective_gate_thr,
    )
    tot_pnl = tot_gw = tot_gl = 0.0
    tot_tr = tot_w = tot_pb = tot_rg = max_open = 0
    tot_penny = tot_exp = tot_tilt = tot_fold = tot_bank = tot_run = 0
    gb_sum = 0.0
    gb_n = 0
    dds: List[float] = []
    ae_l = ap_l = ao_p = max_e_l = hw = ms_sum = 0.0
    n_calls = 0
    tech_c = {n: 0 for n in PLAY_NAMES_V3}

    for ep_i in range(len(episodes)):
        obs, _ = env.reset(options={"ep_idx": ep_i})
        done = False
        info: Dict[str, Any] = {}
        st = 0
        while not done:
            ep = env._ep
            t = min(env._t, len(ep["bid_last"]) - 1)
            b = float(ep["bid_last"][t]) + env._lp_skew
            a = float(ep["ask_last"][t]) + env._lp_skew
            fl, net = env._floating_and_inv(b, a)
            if use_council:
                tc0 = time.perf_counter()
                act, tname = select_best_poker_play_v4(
                    model, obs, float(ep["atr_1m"][t]), max(0.5, a - b), float(ep["hand_edge"][t]),
                    float(ep["er_5m"][t]), float(net), float(fl), float(ep["vol_shock"][t]), 1000 * ep_i + st,
                )
                ms_sum += (time.perf_counter() - tc0) * 1000.0
                n_calls += 1
                tech_c[tname] = tech_c.get(tname, 0) + 1
            else:
                act, _ = model.predict(obs, deterministic=True)
            obs, _, done, _, info = env.step(act)
            st += 1
        tot_pnl += float(info.get("net_pnl", 0.0))
        tot_gw += float(info.get("gross_win", 0.0))
        tot_gl += float(info.get("gross_loss", 0.0))
        ntr = int(info.get("n_trades", 0))
        tot_tr += ntr
        tot_w += int(info.get("n_wins", 0))
        dds.append(float(info.get("max_dd", 0.0)))
        max_open = max(max_open, int(info.get("max_open_pos", 0)))
        ao_p += float(info.get("avg_open_pos", 0.0))
        ae_l += float(info.get("avg_entry_lot", LOT_UNIT))
        ap_l += float(info.get("avg_pb_lot", LOT_UNIT))
        max_e_l = max(max_e_l, float(info.get("max_entry_lot", LOT_UNIT)))
        tot_pb += int(info.get("pb_fills", 0))
        tot_rg += int(info.get("rearguard_triggers", 0))
        hw += float(info.get("avg_hold_s", 0.0)) * ntr
        tot_penny += int(info.get("n_penny_exits", 0))
        tot_exp += int(info.get("n_explicit_exits", 0))
        tot_tilt += int(info.get("n_tilt_losses", 0))
        tot_fold += int(info.get("n_disc_folds", 0))
        tot_bank += int(info.get("n_chop_banks", 0))
        tot_run += int(info.get("n_runner_locks", 0))
        if float(info.get("avg_giveback_pct", 0.0)) > 0.0:
            gb_sum += float(info["avg_giveback_pct"])
            gb_n += 1

    arr = np.sort(np.asarray(dds, dtype=np.float64)) if dds else np.array([0.0])
    pf = (tot_gw / tot_gl) if tot_gl > 1e-9 else (99.0 if tot_gw > 0 else 0.0)
    ne = max(1, len(episodes))
    n_l = max(1, tot_tr - tot_w)
    return {
        "net_pnl": round(tot_pnl, 2),
        "gross_win": round(tot_gw, 2),
        "gross_loss": round(tot_gl, 2),
        "pf": round(min(99.0, pf), 3),
        "wr_pct": round((100.0 * tot_w / tot_tr) if tot_tr > 0 else 0.0, 1),
        "n_trades": int(tot_tr),
        "avg_win": round((tot_gw / tot_w) if tot_w > 0 else 0.0, 3),
        "avg_loss": round((tot_gl / n_l) if (tot_tr - tot_w) > 0 else 0.0, 3),
        "max_dd": round(float(arr.max()), 2),
        "max_open_pos": int(max_open),
        "avg_entry_lot": round(ae_l / ne, 4),
        "avg_pb_lot": round(ap_l / ne, 4),
        "avg_hold_s": round((hw / tot_tr) if tot_tr > 0 else 0.0, 1),
        "avg_giveback_pct": round((gb_sum / gb_n) if gb_n > 0 else 0.0, 1),
        "penny_exits_pct": round((100.0 * tot_penny / max(1, tot_exp)), 1),
        "tilt_losses_over_2usd": int(tot_tilt),
        "disc_folds": int(tot_fold),
        "chop_banks": int(tot_bank),
        "runner_locks": int(tot_run),
        "explicit_exits": int(tot_exp),
        "council_ms": round(ms_sum / max(1, n_calls), 2),
        "techniques": tech_c,
        "n_episodes": len(episodes),
    }


def _make_tqc_v4(env, device: str, net_arch: List[int], seed: int) -> TQC:
    return TQC(
        "MlpPolicy", env, learning_rate=2.5e-4, batch_size=256, buffer_size=250_000,
        learning_starts=1_500, train_freq=16, gradient_steps=4, gamma=0.99, tau=0.005,
        top_quantiles_to_drop_per_net=2,
        policy_kwargs=dict(net_arch=net_arch, n_quantiles=25, n_critics=2),
        device=device, seed=seed, verbose=0,
    )


def main() -> None:
    t0_all = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    warmup_mc_council()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU"
    print(f"=== LAB V: PÓKERMESTER V4 PRO-EXIT WORKSHOP on {device} ({gpu_name}) ===", flush=True)

    reader = Reader60sEnsemble.load(READER_60S_PKL)
    print(f"  Loaded 60s Hand-Reader (Oct DirAUC={reader.auc_oct:.4f}, gate_thr={reader.best_thr})", flush=True)

    apr_1s, _ = load_1s_npz(CACHE_APR_OCT_NPZ)
    nov_1s, _ = load_1s_npz(CACHE_NOV_EXAM_NPZ)
    dec_1s = load_dec_live_l2_as_1s()

    t_b = time.time()
    print("\n=== STAGE A: ENRICHING 240×2h REAL TICKS + OCT OOS + BLIND NOV/DEC ===", flush=True)
    raw_train = _sample_raw_slices(apr_1s, 0, OCT1_2026_TS, n_slices=240, slice_len=7500, seed=42)
    raw_oct = _sample_raw_slices(apr_1s, OCT1_2026_TS, int(apr_1s["ts"][-1]), n_slices=24, slice_len=7500, seed=99)
    raw_nov = [_make_raw_ep(nov_1s, s, e, f"NOV_{i}") for i, (s, e) in enumerate(_find_continuous_segments(nov_1s["ts"], 1800, 60))]
    raw_dec = [_make_raw_ep(dec_1s, s, e, f"DEC_{i}") for i, (s, e) in enumerate(_find_continuous_segments(dec_1s["ts"], 900, 60))]
    raw_pk_tr = _build_poker_episodes(list(range(200, 224)), n_sec=3900)
    raw_pk_st = _build_poker_episodes(list(range(920, 940)), n_sec=3900)

    real_train = [enrich_episode_60s(e, reader) for e in raw_train]
    oct_val = [enrich_episode_60s(e, reader) for e in raw_oct]
    nov_eps = [enrich_episode_60s(e, reader) for e in raw_nov]
    dec_eps = [enrich_episode_60s(e, reader) for e in raw_dec]
    poker_train = [enrich_episode_60s(e, reader) for e in raw_pk_tr]
    poker_stress = [enrich_episode_60s(e, reader) for e in raw_pk_st]
    print(f"  Enriched in {time.time()-t_b:.1f}s | train={len(real_train)}x2h | oct={len(oct_val)}x2h | nov={len(nov_eps)} | dec={len(dec_eps)}", flush=True)

    print("\n=== STAGE B: 4-ROUND SHARK LEAGUE PRO-EXIT TRAINING (160k PM4 + 30k SHARKS) ===", flush=True)
    best_oct_score = -1e18
    best_round = 0
    best_tmp = MODELS_DIR / "_lab_v_best_tmp.zip"
    round_log = []

    def _score_oct(m: Dict[str, Any]) -> float:
        return float(m["net_pnl"]) - 0.30 * float(m["max_dd"]) - 0.05 * float(m["tilt_losses_over_2usd"])

    r1_eps = real_train[:120] + poker_train
    r1_modes = ["real"] * 120 + ["poker"] * len(poker_train)
    env_r1 = BtcPokerMasterV4Env(r1_eps, r1_modes, cvar_lambda=0.15, seed=501)
    pm = _make_tqc_v4(env_r1, device, net_arch=[256, 256, 128], seed=501)
    pm.learn(total_timesteps=40_000, callback=CvarLagrangeV4CB(env_r1, "PM4_R1"))
    m_oct = eval_v4(pm, oct_val, mode="real", use_council=False)
    sc = _score_oct(m_oct)
    round_log.append({"round": 1, "oct_score": round(sc, 2), **m_oct})
    print(f"  [R1 OCT OOS] PnL=${m_oct['net_pnl']:+.2f} | DD=${m_oct['max_dd']:.1f} | TR={m_oct['n_trades']} | Folds={m_oct['disc_folds']} | Banks={m_oct['chop_banks']} | Tilt>{2}$={m_oct['tilt_losses_over_2usd']} | GB={m_oct['avg_giveback_pct']:.1f}%", flush=True)
    if sc > best_oct_score:
        best_oct_score, best_round = sc, 1
        pm.save(str(best_tmp))

    print("  [R1b] Training SHARK_1 (15k steps)...", flush=True)
    s1 = _make_tqc_v4(SharkAdversaryV4Env(poker_train, pm, seed=601), device, net_arch=[128, 128], seed=601)
    s1.learn(total_timesteps=15_000)

    r2_eps = real_train[60:200] + poker_train[:12] + poker_train[:20]
    r2_modes = ["real"] * 140 + ["poker"] * 12 + ["shark"] * 20
    env_r2 = BtcPokerMasterV4Env(r2_eps, r2_modes, shark_pool=[s1], cvar_lambda=env_r1.cvar_lambda, seed=502)
    pm.set_env(env_r2)
    pm.learn(total_timesteps=40_000, callback=CvarLagrangeV4CB(env_r2, "PM4_R2"), reset_num_timesteps=False)
    m_oct = eval_v4(pm, oct_val, mode="real", use_council=False)
    sc = _score_oct(m_oct)
    round_log.append({"round": 2, "oct_score": round(sc, 2), **m_oct})
    print(f"  [R2 OCT OOS] PnL=${m_oct['net_pnl']:+.2f} | DD=${m_oct['max_dd']:.1f} | TR={m_oct['n_trades']} | Folds={m_oct['disc_folds']} | Banks={m_oct['chop_banks']} | Tilt>{2}$={m_oct['tilt_losses_over_2usd']} | GB={m_oct['avg_giveback_pct']:.1f}%", flush=True)
    if sc > best_oct_score:
        best_oct_score, best_round = sc, 2
        pm.save(str(best_tmp))

    print("  [R2b] Training SHARK_2 (15k steps)...", flush=True)
    s2 = _make_tqc_v4(SharkAdversaryV4Env(poker_train, pm, seed=602), device, net_arch=[128, 128], seed=602)
    s2.learn(total_timesteps=15_000)
    s2.save(str(SHARK_BOSS_V4_PATH))

    r3_eps = real_train[:160] + poker_train[:12] + poker_train[:24]
    r3_modes = ["real"] * 160 + ["poker"] * 12 + ["shark"] * 24
    env_r3 = BtcPokerMasterV4Env(r3_eps, r3_modes, shark_pool=[s1, s2], cvar_lambda=env_r2.cvar_lambda, seed=503)
    pm.set_env(env_r3)
    pm.learn(total_timesteps=40_000, callback=CvarLagrangeV4CB(env_r3, "PM4_R3"), reset_num_timesteps=False)
    m_oct = eval_v4(pm, oct_val, mode="real", use_council=False)
    sc = _score_oct(m_oct)
    round_log.append({"round": 3, "oct_score": round(sc, 2), **m_oct})
    print(f"  [R3 OCT OOS] PnL=${m_oct['net_pnl']:+.2f} | DD=${m_oct['max_dd']:.1f} | TR={m_oct['n_trades']} | Folds={m_oct['disc_folds']} | Banks={m_oct['chop_banks']} | Tilt>{2}$={m_oct['tilt_losses_over_2usd']} | GB={m_oct['avg_giveback_pct']:.1f}%", flush=True)
    if sc > best_oct_score:
        best_oct_score, best_round = sc, 3
        pm.save(str(best_tmp))

    r4_eps = real_train[80:240] + poker_train[:24]
    r4_modes = ["real"] * 160 + ["shark"] * 24
    env_r4 = BtcPokerMasterV4Env(r4_eps, r4_modes, shark_pool=[s1, s2], cvar_lambda=min(CVAR_LAM_MAX, max(env_r3.cvar_lambda, 0.35)), seed=504)
    pm.set_env(env_r4)
    pm.learn(total_timesteps=40_000, callback=CvarLagrangeV4CB(env_r4, "PM4_R4"), reset_num_timesteps=False)
    m_oct = eval_v4(pm, oct_val, mode="real", use_council=False)
    sc = _score_oct(m_oct)
    round_log.append({"round": 4, "oct_score": round(sc, 2), **m_oct})
    print(f"  [R4 OCT OOS] PnL=${m_oct['net_pnl']:+.2f} | DD=${m_oct['max_dd']:.1f} | TR={m_oct['n_trades']} | Folds={m_oct['disc_folds']} | Banks={m_oct['chop_banks']} | Tilt>{2}$={m_oct['tilt_losses_over_2usd']} | GB={m_oct['avg_giveback_pct']:.1f}%", flush=True)
    if sc > best_oct_score:
        best_oct_score, best_round = sc, 4
        pm.save(str(best_tmp))

    print(f"\n  WINNER CHECKPOINT: Round {best_round} (Oct OOS Score={best_oct_score:+.2f})", flush=True)
    best_pm = TQC.load(str(best_tmp), device=device)
    best_pm.save(str(PM4_MODEL_PATH))

    print("\n=== STAGE C: ZERO-LEAKAGE BLIND FINAL EXAM (PM4_RAW & PM4_GATED) ===", flush=True)
    res_raw = {
        "oct_oos": eval_v4(best_pm, oct_val, mode="real", use_council=False),
        "nov_blind": eval_v4(best_pm, nov_eps, mode="real", use_council=False),
        "dec_blind": eval_v4(best_pm, dec_eps, mode="real", use_council=False),
        "poker_stress": eval_v4(best_pm, poker_stress, mode="poker", use_council=False),
        "shark_boss": eval_v4(best_pm, poker_stress, mode="shark", shark_pool=[s2], use_council=False),
    }
    res_gated = {
        "oct_oos": eval_v4(best_pm, oct_val, mode="real", use_council=False, selective_gate_thr=reader.best_thr),
        "nov_blind": eval_v4(best_pm, nov_eps, mode="real", use_council=False, selective_gate_thr=reader.best_thr),
        "dec_blind": eval_v4(best_pm, dec_eps, mode="real", use_council=False, selective_gate_thr=reader.best_thr),
    }
    res_council_gated = {
        "nov_blind": eval_v4(best_pm, nov_eps, mode="real", use_council=True, selective_gate_thr=reader.best_thr),
        "dec_blind": eval_v4(best_pm, dec_eps, mode="real", use_council=True, selective_gate_thr=reader.best_thr),
    }

    for tag, d in (("PM4_RAW", res_raw), ("PM4_GATED", res_gated), ("PM4_COUNCIL_GATED", res_council_gated)):
        for k, m in d.items():
            print(
                f"  {tag:17s} {k:12s} | PnL=${m['net_pnl']:+7.2f} | PF={m['pf']:.3f} | WR={m['wr_pct']:.1f}% | "
                f"AvgW=${m['avg_win']:.2f}/L=${m['avg_loss']:.2f} | DD=${m['max_dd']:.2f} | TR={m['n_trades']} | "
                f"GB={m['avg_giveback_pct']:.1f}% | Penny={m['penny_exits_pct']:.1f}% | Tilt>{2}$={m['tilt_losses_over_2usd']}",
                flush=True,
            )

    best_nov = max(res_raw["nov_blind"]["net_pnl"], res_gated["nov_blind"]["net_pnl"], res_council_gated["nov_blind"]["net_pnl"])
    best_dec = max(res_raw["dec_blind"]["net_pnl"], res_gated["dec_blind"]["net_pnl"], res_council_gated["dec_blind"]["net_pnl"])
    verdict = "PROMOTE_TO_WINGMAN" if (best_nov > 0.0 and best_dec > 0.0) else "KEEP_TRAINING"

    report = {
        "ticket": "LAB-V-POKERMASTER-V4-PRO-EXIT",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0_all, 1),
        "device": device,
        "gpu": gpu_name,
        "reader_60s_auc_oct": reader.auc_oct,
        "gate_thr": reader.best_thr,
        "winner_round": best_round,
        "best_oct_score": round(best_oct_score, 2),
        "round_log": round_log,
        "results_raw": res_raw,
        "results_gated": res_gated,
        "results_council_gated": res_council_gated,
        "verdict": verdict,
        "model_path": str(PM4_MODEL_PATH),
    }
    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    def _cell(m: Optional[Dict[str, Any]]) -> str:
        if not m:
            return "—"
        return f"${m['net_pnl']:+.2f} (PF {m['pf']:.2f}, WR {m['wr_pct']:.1f}%, DD ${m['max_dd']:.1f}, GB {m['avg_giveback_pct']:.0f}%, {m['n_trades']}tr)"

    lines = [
        "# Lab V — Pókermester v4 (Pro Exit: Anti-Kapzsiság + Anti-Rémült-Cent + Gyors-Dobás)",
        "",
        f"- **Generated (UTC):** `{report['generated_utc']}` | **Elapsed:** `{report['elapsed_sec']}s`",
        f"- **GPU:** `{gpu_name}` | **60s Reader Oct DirAUC:** `{reader.auc_oct:.4f}` | **Gate:** `{reader.best_thr}`",
        f"- **Winner Checkpoint:** Round `{best_round}` (Oct OOS Score `{best_oct_score:+.2f}`)",
        f"- **Verdict:** **`{verdict}`**",
        "",
        "| Modell | OCT OOS | NOV Vak | DEC Vak | Poker Stress | Shark Boss |",
        "|---|---|---|---|---|---|",
        f"| `PM4_RAW` | {_cell(res_raw['oct_oos'])} | {_cell(res_raw['nov_blind'])} | {_cell(res_raw['dec_blind'])} | {_cell(res_raw['poker_stress'])} | {_cell(res_raw['shark_boss'])} |",
        f"| `PM4_GATED` | {_cell(res_gated['oct_oos'])} | {_cell(res_gated['nov_blind'])} | {_cell(res_gated['dec_blind'])} | — | — |",
        f"| `PM4_COUNCIL_GATED` | — | {_cell(res_council_gated['nov_blind'])} | {_cell(res_council_gated['dec_blind'])} | — | — |",
        "",
        "## Exit minőség (NOV vak)",
        "",
        "| Változat | AvgWin | AvgLoss | Giveback% | Penny% | Tilt>$2 | DiscFolds | ChopBanks | RunnerLocks |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, m in (("PM4_RAW", res_raw["nov_blind"]), ("PM4_GATED", res_gated["nov_blind"]), ("PM4_COUNCIL_GATED", res_council_gated["nov_blind"])):
        lines.append(
            f"| `{tag}` | ${m['avg_win']:.2f} | ${m['avg_loss']:.2f} | {m['avg_giveback_pct']:.1f}% | "
            f"{m['penny_exits_pct']:.1f}% | {m['tilt_losses_over_2usd']} | {m['disc_folds']} | {m['chop_banks']} | {m['runner_locks']} |"
        )
    lines.append("")
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nDONE ({verdict}) in {report['elapsed_sec']}s -> {REPORT_MD.name}", flush=True)


if __name__ == "__main__":
    main()
