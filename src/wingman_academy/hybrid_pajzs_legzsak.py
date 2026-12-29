#!/usr/bin/env python3
"""
hybrid_pajzs_legzsak.py — Hybrid Dynamic Two-Way MCTS Pajzs–Légzsák Shield/Airbag System.

Combines tactical Pajzs (40–82 pt) and wide Légzsák (78–128 pt, capped <= 128 pt) into a single
adaptive opposite STOP pending (SELL_STOP below LONG, BUY_STOP above SHORT) managed by Depth-3
MCTS with CVaR95 tail-risk scoring and zero tug-of-war Pilot cooperation:
  - Starts in PAJZS (calm market).
  - Expands dynamically into LEGZSAK when chop/shock hits (never > 128 pt).
  - Contracts back into PAJZS when chop clears.
  - Locks profit (NYERO_PAJZS, >= entry + 18 pt) once Pilot reaches >= +75 pt profit.
  - Detects Pilot mouse-drag on MT5 chart -> 45s grace window (only safety pullback if dragged
    into immediate suicide zone < max(15, 2*spread) during chop).
  - Detects Pilot manual delete (after 1.5s HUD glitch guard) -> 90s re-arm pause.
  - NEVER touches or closes any manual Pilot position (manual_positions_closed_by_wingman == 0).
"""
from __future__ import annotations

import logging
import math
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from numba import njit

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy.lab_f_mcts_rearguard_shield import (
    _cvar95_inplace,
    _rand_student_t4,
    _rand_u01,
    first_passage_hit_prob,
)

logger = logging.getLogger("wingman_academy.hybrid")

REGIME_PAJZS = 0
REGIME_LEGZSAK = 1
REGIME_NYERO_PAJZS = 2

STYLE_HYBRID = 0
STYLE_PAJZS_ONLY = 1
STYLE_LEGZSAK_ONLY = 2

STYLE_NAME_TO_CODE = {
    "hybrid": STYLE_HYBRID,
    "pajzs": STYLE_PAJZS_ONLY,
    "legzsak": STYLE_LEGZSAK_ONLY,
}

REGIME_NAMES = {
    REGIME_PAJZS: "PAJZS",
    REGIME_LEGZSAK: "LEGZSAK",
    REGIME_NYERO_PAJZS: "NYERO_PAJZS",
}

KIND_MAP = {2: "BUY_LIMIT", 3: "SELL_LIMIT", 4: "BUY_STOP", 5: "SELL_STOP"}


def translate_ea_wire_commands(
    cmd: str,
    bid: float,
    ask: float,
    point: float = 0.01,
) -> List[str]:
    """
    Translate raw pending commands (`BUY_STOP|px|lot`, `SELL_STOP|px|lot`, `BUY_LIMIT`, `SELL_LIMIT`)
    into the Merkava MQL5 EA's actual FireGrid wire protocol (matching FireControl_v2_25.mqh and
    smc_live_trader.py), leaving EA global panel mode reset to LIMIT afterwards.
    Native commands (`MODIFY`, `CANCEL`, `CLOSE_POS`, `MARKET_BUY`, `MARKET_SELL`) pass through verbatim.
    """
    parts = str(cmd or "").split("|")
    op = parts[0].strip().upper() if parts else ""
    if op in ("BUY_STOP", "SELL_STOP", "BUY_LIMIT", "SELL_LIMIT") and len(parts) >= 3:
        target_px = float(parts[1])
        lot = round(max(0.01, float(parts[2])), 2)
        if op in ("BUY_STOP", "SELL_LIMIT"):
            raw_dist = (target_px - float(ask)) if float(ask) > 0.0 else 12.0
        else:
            raw_dist = (float(bid) - target_px) if float(bid) > 0.0 else 12.0
        eff_dist = max(12.0, float(raw_dist))
        pt = float(point) if float(point) > 0.0 else 0.01
        mindist_pts = int(round(eff_dist / pt))
        e_mode = "STOP" if "STOP" in op else "LIMIT"
        e_dir = "BUY" if "BUY" in op else "SELL"
        return [
            f"SET_MODE|{e_mode}",
            "SET_ENTRY|PENDING",
            f"SET_PARAMS|{lot:.2f}|1.00|1.00|1|{mindist_pts}",
            f"FIREGRID|{e_dir}|{lot:.2f}",
            "SET_MODE|LIMIT",
        ]
    return [cmd]


def extract_hud_pendings(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Parse real bridge parallel pending arrays (`pending_tickets/pending_types/pending_prices`)."""
    out: List[Dict[str, Any]] = []
    if "pending_tickets" in payload:
        tix = payload.get("pending_tickets") or []
        typs = payload.get("pending_types") or []
        prcs = payload.get("pending_prices") or []
        for idx, raw_tk in enumerate(tix):
            try:
                tk = int(raw_tk or 0)
            except Exception:
                continue
            if tk <= 0:
                continue
            try:
                ot = int(typs[idx]) if idx < len(typs) else 0
            except Exception:
                ot = 0
            okind = KIND_MAP.get(ot, str(typs[idx]) if idx < len(typs) else "")
            try:
                px = float(prcs[idx]) if idx < len(prcs) else 0.0
            except Exception:
                px = 0.0
            if px > 0.0:
                out.append({"ticket": tk, "order_kind": okind, "price": px})
        return out

    for p in (payload.get("pending_orders") or []):
        try:
            tk = int(p.get("ticket", 0) or 0)
            px = float(p.get("price", p.get("price_open", 0.0)) or 0.0)
        except Exception:
            continue
        if tk > 0 and px > 0.0:
            out.append({"ticket": tk, "order_kind": str(p.get("order_kind", p.get("type", ""))), "price": px})
    return out


def compute_fast_chop(
    er_20: float,
    is_shock: bool,
    dir_2m: int,
    dir_3m: int,
    m1_range: float,
    atr_5m: float,
    tremor_score: float = 0.0,
    prev_fast_chop: int = 0,
) -> int:
    atr = max(20.0, float(atr_5m))
    if float(er_20) < 0.30:
        return 1
    if bool(is_shock):
        return 1
    if float(tremor_score) >= 0.60:
        return 1
    if int(dir_2m) * int(dir_3m) < 0:
        return 1
    # Schmitt-trigger hysteresis on m1_range prevents jitter near 0.55*ATR
    m1_thr = 0.45 * atr if int(prev_fast_chop) == 1 else 0.55 * atr
    if float(m1_range) > m1_thr:
        return 1
    return 0


@njit(cache=False)
def _eval_hybrid_post_trigger(
    path: np.ndarray,
    trig_step: int,
    rel_lvl: float,
    horizon: int,
    spread_pts: float,
    rebound_arm: float,
    rebound_trail: float,
    unwind_loss: float,
    drift_favorable: int,
) -> float:
    """
    Post-trigger rollout evaluation:
      - NYERO_PAJZS (rel_lvl > 0): pure HOLD_HEDGE.
      - PAJZS / LEGZSAK (rel_lvl < 0): rebound harvest OR structural unwind (>= unwind_loss + favorable drift)
        — ZERO -20pt micro-whipsaw cuts!
    """
    if rel_lvl > 0.0:
        return rel_lvl - spread_pts
    final_rel = path[horizon]
    best_fav = 0.0
    arm_step = -1
    for k in range(trig_step + 1, horizon + 1):
        sh_fav = rel_lvl - path[k]
        if sh_fav > best_fav:
            best_fav = sh_fav
            if arm_step < 0 and best_fav >= rebound_arm:
                arm_step = k
        if arm_step >= 0 and k > arm_step:
            if (best_fav - sh_fav) >= rebound_trail:
                return final_rel + (best_fav - rebound_trail) - spread_pts
        # Structural unwind (anti-fakeout without -20pt micro-chop)
        if drift_favorable == 1 and sh_fav <= -unwind_loss:
            return final_rel - unwind_loss - spread_pts
    return rel_lvl - spread_pts


@njit(cache=False)
def mcts_choose_hybrid_dist_nb(
    cur_rel_pts: float,
    peak_pilot_pts: float,
    atr_5m: float,
    side: int,
    opp_zone_dist_pts: float,
    p_tcn_1m: float,
    p_tcn_3m: float,
    p_smc_3m: float,
    er_20: float,
    is_shock: int,
    fast_chop: int,
    shield_style: int,
    profit_arm_pts: float = 75.0,
    spread_pts: float = 5.0,
    n_rollouts: int = 80,
    horizon: int = 12,
    cvar_weight: float = 0.45,
    seed: int = 1337,
) -> Tuple[int, int, float, float, float]:
    """
    Depth-3 UCB1-Tuned MCTS selector for Hybrid Dynamic Two-Way Pajzs–Légzsák.
    Returns:
      (regime_code, best_action_idx, target_rel_pts_from_entry, target_dist_from_cur, best_obj)
    regime_code:
      0 = PAJZS (40..82 pt)
      1 = LEGZSAK (78..128 pt, capped <= 128 pt)
      2 = NYERO_PAJZS (>= entry + 18 pt, arms at peak >= +75 pt)
    """
    atr = atr_5m if atr_5m >= 20.0 else 80.0
    rebound_arm = max(38.0, 0.42 * atr)
    rebound_trail = max(16.0, 0.18 * atr)
    unwind_loss = max(42.0, 0.48 * atr)

    cands_rel = np.empty(5, dtype=np.float64)
    cands_dist = np.empty(5, dtype=np.float64)

    if peak_pilot_pts >= profit_arm_pts and cur_rel_pts >= 30.0:
        regime_code = REGIME_NYERO_PAJZS
        d0 = min(95.0, max(26.0, 0.28 * atr))
        d1 = min(95.0, max(35.0, 0.38 * atr))
        d2 = min(95.0, max(45.0, 0.50 * atr))
        d3 = min(95.0, max(56.0, 0.62 * atr))
        d4 = min(95.0, max(40.0, 0.44 * atr))
        ds = (d0, d1, d2, d3, d4)
        for a in range(5):
            lvl = max(18.0, peak_pilot_pts - ds[a])
            if lvl > cur_rel_pts - 12.0:
                lvl = cur_rel_pts - 12.0
            if lvl < 18.0:
                lvl = 18.0
            cands_rel[a] = lvl
            cands_dist[a] = cur_rel_pts - lvl
    elif shield_style == STYLE_LEGZSAK_ONLY or (shield_style == STYLE_HYBRID and fast_chop == 1):
        regime_code = REGIME_LEGZSAK
        d0 = min(128.0, max(78.0, 0.78 * atr))
        d1 = min(128.0, max(92.0, 0.94 * atr))
        d2 = min(128.0, max(106.0, 1.10 * atr))
        d3 = min(128.0, max(118.0, 1.22 * atr))
        if opp_zone_dist_pts > 15.0:
            z_leg = min(128.0, max(82.0, opp_zone_dist_pts + 14.0))
        else:
            z_leg = min(128.0, max(98.0, 1.00 * atr))
        ds = (d0, d1, d2, d3, z_leg)
        for a in range(5):
            lvl = cur_rel_pts - ds[a]
            if lvl > -35.0:
                lvl = -35.0
            cands_rel[a] = lvl
            cands_dist[a] = cur_rel_pts - lvl
    else:
        regime_code = REGIME_PAJZS
        d0 = min(82.0, max(40.0, 0.42 * atr))
        d1 = min(82.0, max(50.0, 0.54 * atr))
        d2 = min(82.0, max(60.0, 0.65 * atr))
        d3 = min(82.0, max(70.0, 0.75 * atr))
        if opp_zone_dist_pts > 15.0:
            z_paj = min(82.0, max(44.0, opp_zone_dist_pts + 10.0))
        else:
            z_paj = min(82.0, max(55.0, 0.58 * atr))
        ds = (d0, d1, d2, d3, z_paj)
        for a in range(5):
            lvl = cur_rel_pts - ds[a]
            if lvl > -25.0:
                lvl = -25.0
            cands_rel[a] = lvl
            cands_dist[a] = cur_rel_pts - lvl

    sigma_15s = (atr * 0.72) / math.sqrt(20.0)
    if sigma_15s < 4.0:
        sigma_15s = 4.0
    if is_shock == 1:
        sigma_15s *= 1.45

    hit_probs = np.empty(5, dtype=np.float64)
    for a in range(5):
        hit_probs[a] = first_passage_hit_prob(max(1.0, cands_dist[a]), sigma_15s, 6.0)

    sig_edge = (
        0.45 * (p_tcn_1m - 0.5)
        + 0.30 * (p_tcn_3m - 0.5)
        + 0.25 * (p_smc_3m - 0.5)
    ) * float(side)
    drift_15s = sig_edge * sigma_15s * (1.20 if er_20 >= 0.30 else 0.75)
    drift_fav = 1 if sig_edge > 0.005 else 0
    p_jump = 0.08 if is_shock == 1 else (0.04 if fast_chop == 1 else 0.025)
    jump_scale = sigma_15s * 2.4

    max_r = max(n_rollouts, 20)
    counts = np.zeros(5, dtype=np.int64)
    sum_r = np.zeros(5, dtype=np.float64)
    sum_r2 = np.zeros(5, dtype=np.float64)
    rewards = np.zeros((5, max_r), dtype=np.float64)
    path = np.empty(horizon + 1, dtype=np.float64)

    state = seed if seed != 0 else 1337
    total_pulls = 0
    for step_r in range(max_r):
        if step_r < 20:
            chosen_a = step_r % 5
        else:
            chosen_a = 0
            best_ucb = -1e18
            log_t = math.log(float(total_pulls) + 1.0)
            for a in range(5):
                n_a = counts[a]
                if n_a == 0:
                    chosen_a = a
                    break
                m_a = sum_r[a] / n_a
                var_a = max(0.0, (sum_r2[a] / n_a) - m_a * m_a)
                v_a = var_a + math.sqrt(2.0 * log_t / n_a)
                c_min = v_a if v_a < 0.25 else 0.25
                ucb = m_a + (atr * 0.40) * math.sqrt((log_t / n_a) * c_min)
                if ucb > best_ucb:
                    best_ucb = ucb
                    chosen_a = a

        path[0] = cur_rel_pts
        cur = cur_rel_pts
        for k in range(1, horizon + 1):
            t_shock, state = _rand_student_t4(state)
            step_move = drift_15s + (sigma_15s * 0.70710678) * t_shock
            uj, state = _rand_u01(state)
            if uj < p_jump:
                us, state = _rand_u01(state)
                sgn = 1.0 if us >= 0.5 else -1.0
                um, state = _rand_u01(state)
                step_move += sgn * jump_scale * (0.6 + 0.8 * um)
            cur += step_move
            path[k] = cur

        rel_lvl = cands_rel[chosen_a]
        trig_step = -1
        for k in range(1, horizon + 1):
            if path[k] <= rel_lvl:
                trig_step = k
                break
        if trig_step < 0:
            rew = path[horizon] - spread_pts
        else:
            rew = _eval_hybrid_post_trigger(
                path, trig_step, rel_lvl, horizon, spread_pts,
                rebound_arm, rebound_trail, unwind_loss, drift_fav,
            )

        idx_r = counts[chosen_a]
        if idx_r < max_r:
            rewards[chosen_a, idx_r] = rew
        counts[chosen_a] += 1
        sum_r[chosen_a] += rew
        sum_r2[chosen_a] += rew * rew
        total_pulls += 1

    best_a = 0
    best_obj = -1e18
    pen_mult = 5.0 if fast_chop == 1 else 2.2
    for a in range(5):
        n_a = counts[a]
        if n_a <= 0:
            continue
        mean_a, cvar_a = _cvar95_inplace(rewards[a], n_a)
        noise_pen = 0.0
        if hit_probs[a] > 0.42:
            noise_pen = (hit_probs[a] - 0.42) * spread_pts * pen_mult
        obj = mean_a + cvar_weight * cvar_a - noise_pen
        if obj > best_obj:
            best_obj = obj
            best_a = a

    return regime_code, best_a, cands_rel[best_a], cands_dist[best_a], best_obj


class HybridShieldAirbagManager:
    """
    Pure-Python stateful controller for the live MT5 Hybrid Pajzs–Légzsák opposite STOP pending.
    Strictly preserves: manual_positions_closed_by_wingman == 0 ALWAYS.
    """

    def __init__(
        self,
        mode: str = "hybrid",
        lot_cap: float = 0.03,
        pilot_grace_sec: float = 45.0,
        cancel_pause_sec: float = 90.0,
        modify_cooldown_sec: float = 3.0,
        max_shields_per_basket: int = 2,
        profit_arm_pts: float = 75.0,
        chop_hold_sec: float = 4.5,
    ) -> None:
        self.set_mode(mode)
        self.lot_cap = float(lot_cap)
        self.pilot_grace_sec = float(pilot_grace_sec)
        self.cancel_pause_sec = float(cancel_pause_sec)
        self.modify_cooldown_sec = float(modify_cooldown_sec)
        self.max_shields_per_basket = int(max_shields_per_basket)
        self.profit_arm_pts = float(profit_arm_pts)
        self.chop_hold_sec = float(chop_hold_sec)

        # Persisted ownership set so restarts never confuse a triggered shield with a manual leg
        self.shield_owned_tickets: Set[int] = set()

        # Live basket state
        self.pilot_side: int = 0
        self.avg_entry_px: float = 0.0
        self.n_manual_legs: int = 0
        self.shield_lot: float = 0.01
        self.peak_pilot_pts: float = 0.0

        # Active opposite STOP pending state
        self.pending_ticket: Optional[int] = None
        self.pending_kind: str = ""
        self.last_bot_px: float = 0.0
        self.last_bot_cmd_ts: float = 0.0
        self.pending_place_intent: Optional[Dict[str, Any]] = None
        self.last_regime_code: int = -1
        self.last_eval_ts: float = 0.0
        self.last_reason: str = "Várakozás kézi pozícióra"
        self.last_dist_pts: float = 0.0
        self._empty_pend_since_ts: float = 0.0
        self._empty_pos_since_ts: float = 0.0
        self._last_fast_chop: int = 0
        self._last_legzsak_expand_ts: float = 0.0

        # Pilot cooperative override state (zero tug-of-war!)
        self.pilot_override_px: Optional[float] = None
        self.pilot_override_until: float = 0.0
        self.override_start_ts: float = 0.0
        self._just_exited_override: bool = False

        # Triggered shield leg state
        self.shield_pos_ticket: Optional[int] = None
        self.shield_entry_px: float = 0.0
        self.shield_best_fav: float = 0.0
        self.shield_is_profit_lock: bool = False
        self.shield_closing_sent_ts: float = 0.0
        self.shield_close_intent: bool = False
        self.shields_used_in_basket: int = 0
        self.rearm_pause_until: float = 0.0
        self._pause_reason: str = ""
        self.manual_positions_closed_by_wingman: int = 0  # INVARIANT: ALWAYS 0!

        # Seed counter for reproducible live MCTS diversity
        self._seed_ctr: int = 1

    def set_mode(self, mode: str) -> None:
        m = str(mode or "hybrid").lower()
        if m not in ("hybrid", "pajzs", "legzsak", "off"):
            m = "hybrid"
        self.mode = m

    def export_state(self) -> Dict[str, Any]:
        return {
            "shield_owned_tickets": sorted(self.shield_owned_tickets),
            "shield_pending_ticket": int(self.pending_ticket) if self.pending_ticket else 0,
            "shield_pending_kind": self.pending_kind,
            "shield_last_bot_px": round(self.last_bot_px, 2),
        }

    def load_state(self, data: Dict[str, Any]) -> None:
        try:
            self.shield_owned_tickets = {int(t) for t in (data.get("shield_owned_tickets") or []) if int(t) > 0}
            ptk = int(data.get("shield_pending_ticket", 0) or 0)
            self.pending_ticket = ptk if ptk > 0 else None
            self.pending_kind = str(data.get("shield_pending_kind", "") or "")
            self.last_bot_px = float(data.get("shield_last_bot_px", 0.0) or 0.0)
        except Exception:
            pass

    def _reset_basket_state(self) -> None:
        self.pilot_side = 0
        self.avg_entry_px = 0.0
        self.n_manual_legs = 0
        self.peak_pilot_pts = 0.0
        self.pending_ticket = None
        self.pending_kind = ""
        self.last_bot_px = 0.0
        self.pending_place_intent = None
        self.last_regime_code = -1
        self.last_dist_pts = 0.0
        self._empty_pend_since_ts = 0.0
        self._empty_pos_since_ts = 0.0
        self._last_fast_chop = 0
        self._last_legzsak_expand_ts = 0.0
        self.pilot_override_px = None
        self.pilot_override_until = 0.0
        self.override_start_ts = 0.0
        self._just_exited_override = False
        self.shield_pos_ticket = None
        self.shield_entry_px = 0.0
        self.shield_best_fav = 0.0
        self.shield_is_profit_lock = False
        self.shield_close_intent = False
        self.shield_closing_sent_ts = 0.0
        self.shields_used_in_basket = 0
        self.rearm_pause_until = 0.0
        self._pause_reason = ""
        self.last_reason = "Várakozás kézi pozícióra"

    def _round_px(self, px: float) -> float:
        return round(float(px), 2)

    def _call_mcts(
        self,
        cur_rel_pts: float,
        atr: float,
        opp_zone_dist: float,
        score_ctx: Dict[str, Any],
        spread: float,
        fast_chop_override: Optional[int] = None,
    ) -> Tuple[int, float, float]:
        self._seed_ctr += 1
        fast_chop = (
            int(fast_chop_override)
            if fast_chop_override is not None
            else compute_fast_chop(
                float(score_ctx.get("er_20", 0.5)),
                bool(score_ctx.get("is_shock", False)),
                int(score_ctx.get("dir_2m", 0)),
                int(score_ctx.get("dir_3m", 0)),
                float(score_ctx.get("m1_range", 0.0)),
                atr,
                tremor_score=float(score_ctx.get("tremor_score", 0.0) or 0.0),
                prev_fast_chop=self._last_fast_chop,
            )
        )
        style_code = STYLE_NAME_TO_CODE.get(self.mode, STYLE_HYBRID)
        is_shock_eff = (
            1
            if (
                bool(score_ctx.get("is_shock", False))
                or float(score_ctx.get("tremor_score", 0.0) or 0.0) >= 0.60
            )
            else 0
        )
        reg_c, _, tgt_rel, tgt_dist, _ = mcts_choose_hybrid_dist_nb(
            float(cur_rel_pts),
            float(self.peak_pilot_pts),
            float(atr),
            int(self.pilot_side),
            float(opp_zone_dist),
            float(score_ctx.get("p_tcn_1m", 0.5)),
            float(score_ctx.get("p_tcn_3m", score_ctx.get("p_tcn_1m", 0.5))),
            float(score_ctx.get("p_smc_3m", score_ctx.get("p_smc_1m", 0.5))),
            float(score_ctx.get("er_20", 0.5)),
            is_shock_eff,
            fast_chop,
            style_code,
            self.profit_arm_pts,
            max(0.5, float(spread)),
            80,
            12,
            0.45,
            1337 + self._seed_ctr,
        )
        return int(reg_c), float(tgt_rel), float(tgt_dist)

    def step(
        self,
        manual_positions: List[Dict[str, Any]],
        all_positions: List[Dict[str, Any]],
        hud_pendings: List[Dict[str, Any]],
        bid: float,
        ask: float,
        now_ts: float,
        score_ctx: Dict[str, Any],
    ) -> List[str]:
        """
        Advance state machine by one HUD/tick snapshot.
        Returns list of EA command strings to send on port 5558 (empty in `off` mode).
        """
        cmds: List[str] = []
        if bid <= 0.0 or ask <= 0.0 or ask < bid:
            return cmds
        spread = max(0.5, float(ask - bid))
        atr = max(20.0, float(score_ctx.get("atr_5m", 100.0) or 100.0))
        opp_zone = float(score_ctx.get("opp_zone_dist_pts", 0.0) or 0.0)
        fast_chop_raw = compute_fast_chop(
            float(score_ctx.get("er_20", 0.5)),
            bool(score_ctx.get("is_shock", False)),
            int(score_ctx.get("dir_2m", 0)),
            int(score_ctx.get("dir_3m", 0)),
            float(score_ctx.get("m1_range", 0.0)),
            atr,
            tremor_score=float(score_ctx.get("tremor_score", 0.0) or 0.0),
            prev_fast_chop=self._last_fast_chop,
        )
        # Widening PAJZS -> LEGZSAK is instant; contracting LEGZSAK -> PAJZS respects chop_hold_sec
        if fast_chop_raw == 1:
            fast_chop = 1
        elif self._last_fast_chop == 1 and (now_ts - self._last_legzsak_expand_ts) < self.chop_hold_sec:
            fast_chop = 1
        else:
            fast_chop = 0
        self._last_fast_chop = fast_chop

        # Keep shield_owned_tickets synced with currently visible positions
        all_pos_map: Dict[int, Dict[str, Any]] = {int(p["ticket"]): p for p in all_positions if int(p.get("ticket", 0)) > 0}
        self.shield_owned_tickets.intersection_update(set(all_pos_map.keys()))

        # Instant cleanup if NO manual Pilot BTC positions remain open!
        # Guard against single-packet pos_tickets flicker ONLY when hud_pendings is still non-empty.
        if not manual_positions:
            if hud_pendings and (self.pending_ticket is not None or self.pending_place_intent is not None):
                if self._empty_pos_since_ts <= 0.0:
                    self._empty_pos_since_ts = now_ts
                if (now_ts - self._empty_pos_since_ts) < 1.0:
                    return cmds
            self._empty_pos_since_ts = 0.0
            if self.pending_ticket is not None:
                cmds.append(f"CANCEL|{self.pending_ticket}")
            if self.shield_pos_ticket is not None and self.shield_pos_ticket in all_pos_map:
                cmds.append(f"CLOSE_POS|{self.shield_pos_ticket}")
            elif self.shield_owned_tickets:
                for stk in sorted(self.shield_owned_tickets):
                    cmds.append(f"CLOSE_POS|{stk}")
            self._reset_basket_state()
            return cmds if self.mode != "off" else []
        else:
            self._empty_pos_since_ts = 0.0

        # Determine dominant manual basket side & average entry price
        longs = [p for p in manual_positions if int(p.get("side", 0)) == 1]
        shorts = [p for p in manual_positions if int(p.get("side", 0)) == -1]
        if len(longs) >= len(shorts) and longs:
            dom_side = 1
            dom_legs = longs
        elif shorts:
            dom_side = -1
            dom_legs = shorts
        else:
            return cmds

        valid_pxs = [float(p.get("price_open", 0.0) or 0.0) for p in dom_legs if float(p.get("price_open", 0.0) or 0.0) > 0.0]
        if not valid_pxs:
            return cmds
        avg_ent = sum(valid_pxs) / len(valid_pxs)
        n_legs = len(dom_legs)
        sh_kind = "SELL_STOP" if dom_side == 1 else "BUY_STOP"
        opp_side = -dom_side

        if self.pilot_side != 0 and self.pilot_side != dom_side:
            # Pilot flipped dominant basket direction -> clean old pending/shield first
            if self.pending_ticket is not None:
                cmds.append(f"CANCEL|{self.pending_ticket}")
            if self.shield_pos_ticket is not None and self.shield_pos_ticket in all_pos_map:
                cmds.append(f"CLOSE_POS|{self.shield_pos_ticket}")
            self._reset_basket_state()

        self.pilot_side = dom_side
        self.avg_entry_px = avg_ent
        self.n_manual_legs = n_legs
        self.shield_lot = min(self.lot_cap, max(0.01, round(n_legs * 0.01, 2)))

        cur_close_px = bid if dom_side == 1 else ask
        cur_rel_pts = (cur_close_px - avg_ent) * dom_side
        if cur_rel_pts > self.peak_pilot_pts:
            self.peak_pilot_pts = cur_rel_pts

        if self.mode == "off":
            self.last_reason = "Pajzs–Légzsák kikapcsolva"
            return []

        # Reconcile pending orders on HUD (with 1.5s empty-pending glitch guard!)
        pend_map: Dict[int, Dict[str, Any]] = {int(o["ticket"]): o for o in hud_pendings if int(o.get("ticket", 0)) > 0}
        if self.pending_ticket is not None and not hud_pendings:
            # Check if a matching opposite position JUST opened (trigger!)
            opp_new = [
                p for tk, p in all_pos_map.items()
                if int(p.get("side", 0)) == opp_side and tk not in {int(mp["ticket"]) for mp in manual_positions}
            ]
            if not opp_new:
                if self._empty_pend_since_ts <= 0.0:
                    self._empty_pend_since_ts = now_ts
                if (now_ts - self._empty_pend_since_ts) < 1.5:
                    # Wait through brief HUD empty glitch!
                    return cmds
        else:
            self._empty_pend_since_ts = 0.0
        self._empty_pos_since_ts = 0.0

        # Adopt newly placed opposite STOP pending ticket matching our intent
        if self.pending_place_intent is not None:
            intent = self.pending_place_intent
            if (now_ts - float(intent["ts"])) > 15.0:
                self.pending_place_intent = None
            else:
                for tk, o in pend_map.items():
                    if tk not in intent["pre_tix"] and o.get("order_kind") == intent["kind"]:
                        self.pending_ticket = tk
                        self.pending_kind = intent["kind"]
                        self.last_bot_px = float(o["price"])
                        self.last_bot_cmd_ts = now_ts
                        self.pending_place_intent = None
                        logger.info(f"[HYBRID ADOPTED PEND] {self.pending_kind} #{tk} @{self.last_bot_px:.2f}")
                        break

        # Detect triggered shield position (opposite side, newly appeared)
        if self.shield_pos_ticket is None:
            manual_tix = {int(mp["ticket"]) for mp in manual_positions}
            for tk, p in all_pos_map.items():
                if tk in self.shield_owned_tickets and int(p.get("side", 0)) == opp_side:
                    self.shield_pos_ticket = tk
                    self.shield_entry_px = float(p.get("price_open", cur_close_px) or cur_close_px)
                    break
                if (
                    self.pending_ticket is not None
                    and tk not in manual_tix
                    and tk not in (self.pending_place_intent["pre_pos"] if self.pending_place_intent else set())
                    and int(p.get("side", 0)) == opp_side
                    and tk not in pend_map
                ):
                    self.shield_pos_ticket = tk
                    self.shield_owned_tickets.add(tk)
                    self.shield_entry_px = float(p.get("price_open", cur_close_px) or cur_close_px)
                    self.shield_best_fav = 0.0
                    self.shield_is_profit_lock = self.last_regime_code == REGIME_NYERO_PAJZS
                    self.shields_used_in_basket += 1
                    self.pending_ticket = None
                    self.pending_kind = ""
                    self.pilot_override_px = None
                    self.pilot_override_until = 0.0
                    logger.info(
                        f"[HYBRID TRIGGERED] Shield #{tk} @ {self.shield_entry_px:.2f} "
                        f"({'NYERO_PAJZS' if self.shield_is_profit_lock else REGIME_NAMES.get(self.last_regime_code, 'PAJZS')})"
                    )
                    break

        # If shield_pos_ticket disappeared: either we closed it, or Pilot closed it manually!
        if self.shield_pos_ticket is not None and self.shield_pos_ticket not in all_pos_map:
            if not self.shield_close_intent:
                self.rearm_pause_until = now_ts + 60.0
                self._pause_reason = "✋ Pilóta kézzel lezárta a pajzsot (60s szünet)"
                logger.info(f"[HYBRID PAUSE] Shield #{self.shield_pos_ticket} closed externally -> 60s pause")
            self.shield_owned_tickets.discard(self.shield_pos_ticket)
            self.shield_pos_ticket = None
            self.shield_close_intent = False
            self.shield_best_fav = 0.0

        # Manage triggered shield position (NEVER touches manual tickets!)
        if self.shield_pos_ticket is not None:
            sh_close_px = ask if dom_side == 1 else bid
            sh_fav_pts = (self.shield_entry_px - sh_close_px) * dom_side
            if sh_fav_pts > self.shield_best_fav:
                self.shield_best_fav = sh_fav_pts
            if self.shield_is_profit_lock:
                self.last_reason = f"🔒 Nyerő-Pajzs aktív ({sh_fav_pts:+.0f} pt) — nyereség lezárva"
                return cmds

            rebound_arm = max(38.0, 0.42 * atr)
            rebound_trail = max(16.0, 0.18 * atr)
            unwind_loss = max(42.0, 0.48 * atr)
            p_tcn_1m = float(score_ctx.get("p_tcn_1m", 0.5))
            dir_2m = int(score_ctx.get("dir_2m", 0))
            is_shock = bool(score_ctx.get("is_shock", False))

            should_close = False
            close_why = ""
            if self.shield_best_fav >= rebound_arm and (self.shield_best_fav - sh_fav_pts) >= rebound_trail:
                should_close = True
                close_why = f"Visszapattanás-eltevés (+{sh_fav_pts:.0f} pt)"
            elif (
                sh_fav_pts <= -unwind_loss
                and dir_2m == dom_side
                and (p_tcn_1m - 0.5) * dom_side > 0.01
                and not is_shock
            ):
                should_close = True
                close_why = f"Strukturális kivezetés ({sh_fav_pts:.0f} pt, 2p+TCN visszatért)"

            if should_close and (now_ts - self.shield_closing_sent_ts) >= 2.5:
                cmds.append(f"CLOSE_POS|{self.shield_pos_ticket}")
                self.shield_close_intent = True
                self.shield_closing_sent_ts = now_ts
                self.rearm_pause_until = now_ts + 75.0
                self._pause_reason = f"Pajzs lezárva: {close_why} (75s szünet)"
                self.last_reason = self._pause_reason
                logger.info(f"[HYBRID CLOSE SHIELD] #{self.shield_pos_ticket} -> {close_why}")
            else:
                self.last_reason = f"Hedge aktív ({sh_fav_pts:+.0f} pt, csúcs {self.shield_best_fav:+.0f} pt)"
            return cmds

        # If pending_ticket disappeared (confirmed past glitch guard!) with NO shield trigger -> Pilot deleted it!
        if self.pending_ticket is not None and self.pending_ticket not in pend_map:
            logger.info(f"[HYBRID MANUAL CANCEL] Pending #{self.pending_ticket} deleted by Pilot -> {self.cancel_pause_sec:.0f}s pause")
            self.pending_ticket = None
            self.pending_kind = ""
            self.last_bot_px = 0.0
            self.pilot_override_px = None
            self.pilot_override_until = 0.0
            self.rearm_pause_until = now_ts + self.cancel_pause_sec
            self._pause_reason = f"✋ PILÓTA TÖRÖLTE ({int(self.cancel_pause_sec)}s szünet)"

        # Check active Pilot pause / max shield limit
        if now_ts < self.rearm_pause_until:
            self.last_reason = self._pause_reason or "Szünet aktív"
            return cmds
        if self.shields_used_in_basket >= self.max_shields_per_basket:
            self.last_reason = f"Elért limit ({self.shields_used_in_basket}/{self.max_shields_per_basket} pajzs)"
            return cmds

        # Pilot MT5 chart drag detection (ZERO tug-of-war!)
        if self.pending_ticket is not None and self.pending_ticket in pend_map:
            live_px = float(pend_map[self.pending_ticket]["price"])
            self.last_dist_pts = (cur_close_px - live_px) * dom_side
            # Sync bot px during first 2.0s after bot cmd so EA stops_level/fuzzy clamp isn't mistaken for drag
            if (now_ts - self.last_bot_cmd_ts) < 2.0:
                self.last_bot_px = live_px
            elif abs(live_px - self.last_bot_px) >= 3.5:
                self.pilot_override_px = live_px
                self.pilot_override_until = now_ts + self.pilot_grace_sec
                self.override_start_ts = now_ts
                self.last_bot_px = live_px
                self._just_exited_override = False
                self.last_reason = f"✋ Pilóta kézi szint ({live_px:.1f}) — tiszteletben {int(self.pilot_grace_sec)}s"
                logger.info(f"[HYBRID PILOT DRAG] #{self.pending_ticket} dragged to {live_px:.2f} -> grace {self.pilot_grace_sec:.0f}s")
                return cmds

            if self.pilot_override_px is not None:
                if now_ts < self.pilot_override_until:
                    # Only override Pilot early if dragged into immediate suicide zone during chop/shock!
                    min_safe = max(15.0, 2.0 * spread)
                    if (now_ts - self.override_start_ts) >= 6.0 and self.last_dist_pts < min_safe and fast_chop == 1:
                        safe_d = max(38.0, 0.42 * atr)
                        safe_px = self._round_px(cur_close_px - dom_side * safe_d)
                        cmds.append(f"MODIFY|{self.pending_ticket}|{safe_px:.2f}")
                        self.last_bot_px = safe_px
                        self.last_bot_cmd_ts = now_ts
                        self.pilot_override_px = None
                        self.pilot_override_until = 0.0
                        self.last_dist_pts = safe_d
                        self.last_reason = f"⚠️ Veszélyes közelség ({safe_px:.1f}-re visszahúzva!)"
                        logger.warning(f"[HYBRID OVERRIDE SAFETY PULLBACK] #{self.pending_ticket} -> {safe_px:.2f}")
                    else:
                        rem = int(max(0.0, self.pilot_override_until - now_ts))
                        self.last_reason = f"✋ Pilóta kézi szint ({live_px:.1f}) — {rem}s hátra"
                    return cmds
                else:
                    # Grace expired cleanly -> allow MCTS to resume smoothly (>= 15 pt threshold)
                    self.pilot_override_px = None
                    self._just_exited_override = True

        # Wait if a fresh placement is still awaiting MT5 confirmation
        if self.pending_ticket is None and self.pending_place_intent is not None:
            return cmds

        # Evaluate MCTS (every modify_cooldown_sec OR immediately on regime flip / profit-lock crossing)
        est_regime = (
            REGIME_NYERO_PAJZS if (self.peak_pilot_pts >= self.profit_arm_pts and cur_rel_pts >= 30.0)
            else (
                REGIME_LEGZSAK if (self.mode == "legzsak" or (self.mode == "hybrid" and fast_chop == 1))
                else REGIME_PAJZS
            )
        )
        regime_flipped = self.last_regime_code != -1 and est_regime != self.last_regime_code
        if (
            self.pending_ticket is not None
            and (not regime_flipped)
            and (now_ts - self.last_eval_ts) < self.modify_cooldown_sec
        ):
            return cmds

        self.last_eval_ts = now_ts
        reg_c, tgt_rel, tgt_dist = self._call_mcts(
            cur_rel_pts, atr, opp_zone, score_ctx, spread, fast_chop_override=fast_chop
        )
        cand_px = self._round_px(avg_ent + dom_side * tgt_rel)

        # Ensure safe buffer from live bid/ask
        min_buf = 12.0 if reg_c == REGIME_NYERO_PAJZS else 22.0
        if (dom_side == 1 and cand_px > bid - min_buf) or (dom_side == -1 and cand_px < ask + min_buf):
            cand_px = self._round_px((bid - min_buf) if dom_side == 1 else (ask + min_buf))
            tgt_dist = (cur_close_px - cand_px) * dom_side

        if self.pending_ticket is None:
            cmds.append(f"{sh_kind}|{cand_px:.2f}|{self.shield_lot:.2f}")
            self.pending_place_intent = {
                "ts": now_ts,
                "kind": sh_kind,
                "price": cand_px,
                "pre_tix": set(pend_map.keys()),
                "pre_pos": set(all_pos_map.keys()),
            }
            self.last_bot_px = cand_px
            self.last_bot_cmd_ts = now_ts
            self.last_regime_code = reg_c
            self.last_dist_pts = tgt_dist
            if reg_c == REGIME_LEGZSAK:
                self._last_legzsak_expand_ts = now_ts
            self.last_reason = f"{REGIME_NAMES.get(reg_c, 'PAJZS')} kihelyezve ({tgt_dist:.0f} pt)"
            logger.info(f"[HYBRID PLACE] {sh_kind} @{cand_px:.2f} lot={self.shield_lot:.2f} ({REGIME_NAMES.get(reg_c)})")
            return cmds

        # Existing pending -> Two-Way Dynamic MODIFY
        live_px = float(pend_map[self.pending_ticket]["price"])
        diff = cand_px - live_px
        abs_diff = abs(diff)
        favorable = (diff * dom_side) > 0.0
        min_step = 15.0 if self._just_exited_override else (4.0 if reg_c == REGIME_NYERO_PAJZS else (10.0 if (not favorable and reg_c == REGIME_LEGZSAK) else 6.0))

        do_mod = False
        why_mod = ""
        if reg_c == REGIME_NYERO_PAJZS:
            # Strictly monotonic in Pilot's favor!
            if favorable and abs_diff >= min_step:
                do_mod = True
                why_mod = f"🔒 Nyerő-Pajzs követés (+{tgt_rel:.0f} pt)"
        else:
            if (not favorable) and reg_c == REGIME_LEGZSAK and self.last_dist_pts < 120.0 and abs_diff >= min_step:
                # Two-way widening: Pajzs -> Légzsák during chop!
                do_mod = True
                why_mod = f"🎈 Légzsák tágítás ({tgt_dist:.0f} pt, csapkodás)"
                self._last_legzsak_expand_ts = now_ts
            elif favorable and abs_diff >= min_step:
                # Two-way tightening: Légzsák -> Pajzs or trailing up!
                do_mod = True
                why_mod = (
                    f"🎈 Légzsák követés ({tgt_dist:.0f} pt)"
                    if reg_c == REGIME_LEGZSAK
                    else f"🛡️ Pajzs igazítás ({tgt_dist:.0f} pt)"
                )
            elif (not favorable) and self._just_exited_override and abs_diff >= 15.0:
                do_mod = True
                why_mod = f"MCTS visszaigazítás ({tgt_dist:.0f} pt)"

        self.last_regime_code = reg_c
        if do_mod and (now_ts - self.last_bot_cmd_ts) >= self.modify_cooldown_sec:
            cmds.append(f"MODIFY|{self.pending_ticket}|{cand_px:.2f}")
            self.last_bot_px = cand_px
            self.last_bot_cmd_ts = now_ts
            self.last_dist_pts = (cur_close_px - cand_px) * dom_side
            self._just_exited_override = False
            self.last_reason = why_mod
            logger.info(f"[HYBRID MODIFY] #{self.pending_ticket} {live_px:.2f} -> {cand_px:.2f} ({why_mod})")

        return cmds

    def status_dict(self, now_ts: float) -> Dict[str, Any]:
        reg_name = REGIME_NAMES.get(self.last_regime_code, "IDLE") if self.last_regime_code >= 0 else "IDLE"
        ov_rem = int(max(0.0, self.pilot_override_until - now_ts)) if self.pilot_override_px is not None else 0
        pause_rem = int(max(0.0, self.rearm_pause_until - now_ts))
        if self.mode == "off":
            badge = "⚪ Pajzs: KI"
        elif pause_rem > 0:
            badge = f"✋ Szünet ({pause_rem}s)"
        elif ov_rem > 0:
            badge = f"✋ Pilóta kézi ({ov_rem}s)"
        elif self.shield_pos_ticket is not None:
            badge = "🔒 Nyerő-Hedge" if self.shield_is_profit_lock else "🛡️ Hedge aktív"
        elif self.pending_ticket is not None:
            if self.last_regime_code == REGIME_NYERO_PAJZS:
                badge = f"🔒 Nyerő-Pajzs ({self.last_dist_pts:.0f}pt)"
            elif self.last_regime_code == REGIME_LEGZSAK:
                badge = f"🎈 Légzsák ({self.last_dist_pts:.0f}pt)"
            else:
                badge = f"🛡️ Pajzs ({self.last_dist_pts:.0f}pt)"
        else:
            badge = f"🛡️🎈 Készen ({self.mode})"
        return {
            "enabled": self.mode != "off",
            "style": self.mode,
            "state_badge": badge,
            "regime": reg_name,
            "pending_ticket": int(self.pending_ticket) if self.pending_ticket else 0,
            "pending_kind": self.pending_kind,
            "pending_px": round(self.last_bot_px, 2) if self.pending_ticket else 0.0,
            "dist_pts": round(self.last_dist_pts, 1),
            "lot": round(self.shield_lot, 2),
            "shield_pos_ticket": int(self.shield_pos_ticket) if self.shield_pos_ticket else 0,
            "pilot_override_rem_sec": ov_rem,
            "pause_rem_sec": pause_rem,
            "reason": self.last_reason,
            "manual_positions_closed_by_wingman": self.manual_positions_closed_by_wingman,
        }
