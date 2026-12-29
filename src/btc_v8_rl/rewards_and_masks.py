"""
rewards_and_masks.py
====================
Unified RL Action Masking, Diagnostic Reason Attribution, and Composable
`RewardCombination` layer for BTCUSD v8 RL (`CARD-03`, V8_RL_SPEC.md §6-§7 v1.1).

Provenance tags:
  - `[RAG-IGAZOLT]` Composable per-component logged reward (`qlib/rl/reward.py:38-50`),
    quadratic burst-stacking penalty principle (`PAPenaltyReward`, `qlib/rl/reward.py:17-49`),
    incremental drawdown & turnover penalty (`aurum/rl/env.py:553-563`),
    kill-switch/bankruptcy floor penalty (`torchtrade/core/default_rewards.py:46-48`),
    NO constant negative idle/HOLD penalty (`RewardShifting` suicide trap).
  - `[KALIBRÁLANDÓ — CARD-03/04 ABLÁCIÓ]` All scalar lambda_* weights & mask thresholds.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numba as nb
import numpy as np


# Canonical indices into `metrics` buffer emitted by `btc_rl_env._step_one_env_nb`
METRIC_PREV_EQUITY: int = 0
METRIC_NEW_EQUITY: int = 1
METRIC_PREV_DD: int = 2
METRIC_NEW_DD: int = 3
METRIC_DELTA_QTY: int = 4
METRIC_IS_ADD: int = 5
METRIC_N_UNPROTECTED: int = 6
METRIC_PREV_GB_USD: int = 7
METRIC_CURR_GB_USD: int = 8
METRIC_STEP_MFE_USD: int = 9
METRIC_CLOSED_PNL_STEP: int = 10
METRIC_CLOSED_CNT_STEP: int = 11
METRIC_BE_SL_HITS: int = 12
METRIC_SL_HITS: int = 13
METRIC_BE_REJECTED: int = 14

# Component column order in `out_components[E, 5]`
COMP_NAMES: Tuple[str, ...] = ("pnl", "dd", "burst", "gb", "kill")


@dataclass
class MaskConfig:
    """Hard safety & anti-aliasing action-mask thresholds (V8_RL_SPEC.md §6 v1.1)."""

    max_legs: int = 3
    mtf_hard_block: float = 0.45
    max_spread_pts: float = 30.0
    dd_budget_floor: float = 0.15
    min_scale_gap_sec: float = 30.0
    anti_martingale_atr_mult: float = 1.0
    be_trigger_min_pts: float = 25.0
    be_trigger_atr_mult: float = 0.8
    be_buffer_pts: float = 10.0
    min_stop_dist_pts: float = 2.0
    cooldown_sec: float = 45.0
    sl_dir_cooldown_sec: float = 90.0

    def __post_init__(self) -> None:
        assert self.max_legs >= 1
        assert 0.0 < self.mtf_hard_block <= 1.0
        assert self.max_spread_pts > 0.0
        assert 0.0 <= self.dd_budget_floor < 1.0
        assert self.min_scale_gap_sec >= 0.0
        assert self.anti_martingale_atr_mult >= 0.0
        assert self.be_trigger_min_pts >= 0.0
        assert self.be_trigger_atr_mult >= 0.0
        assert self.min_stop_dist_pts >= 0.0
        assert self.cooldown_sec >= 0.0
        assert self.sl_dir_cooldown_sec >= 0.0

    def apply_to_env_cfg(self, env_cfg: Any) -> Any:
        """Copy mask thresholds onto an `EnvConfig` instance."""
        for k, v in asdict(self).items():
            if hasattr(env_cfg, k):
                setattr(env_cfg, k, v)
        return env_cfg

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MaskConfig":
        return cls(**d)


@dataclass
class RewardConfig:
    """
    Composable reward weights (V8_RL_SPEC.md §7 v1.1).

    NOTE: Constant negative idle/HOLD penalty (`b < 0`) is strictly forbidden
    (`[RAG-IGAZOLT] RewardShifting` early-termination suicide trap).
    """

    preset_name: str = "R2"
    pnl_mode: str = "linear"  # "linear" | "log"
    equity_unit: float = 1.0
    log_scale: float = 100.0

    # [KALIBRÁLANDÓ — CARD-03/04 ABLÁCIÓ]
    lambda_dd: float = 0.50
    lambda_turn: float = 0.02
    lambda_stack: float = 0.25
    stack_ref_legs: int = 3
    lambda_gb: float = 0.30
    gb_min_peak_usd: float = 0.50
    lambda_kill: float = 5.0

    def __post_init__(self) -> None:
        assert self.pnl_mode in ("linear", "log"), f"Invalid pnl_mode: {self.pnl_mode}"
        assert self.equity_unit > 0.0, "equity_unit must be > 0"
        assert self.log_scale > 0.0, "log_scale must be > 0"
        assert self.stack_ref_legs >= 1, "stack_ref_legs must be >= 1"
        assert self.gb_min_peak_usd >= 0.0, "gb_min_peak_usd must be >= 0"
        for name in ("lambda_dd", "lambda_turn", "lambda_stack", "lambda_gb", "lambda_kill"):
            val = getattr(self, name)
            assert val >= 0.0, f"{name} must be >= 0 (got {val})"

    @classmethod
    def preset_r0(
        cls,
        pnl_mode: str = "linear",
        equity_unit: float = 1.0,
        log_scale: float = 100.0,
        lambda_kill: float = 5.0,
    ) -> "RewardConfig":
        """R0 ablation: pure net-of-cost MTM delta minus kill-switch floor."""
        return cls(
            preset_name="R0",
            pnl_mode=pnl_mode,
            equity_unit=equity_unit,
            log_scale=log_scale,
            lambda_dd=0.0,
            lambda_turn=0.0,
            lambda_stack=0.0,
            lambda_gb=0.0,
            gb_min_peak_usd=0.50,
            lambda_kill=lambda_kill,
        )

    @classmethod
    def preset_r1(
        cls,
        pnl_mode: str = "linear",
        equity_unit: float = 1.0,
        log_scale: float = 100.0,
        lambda_dd: float = 0.50,
        lambda_turn: float = 0.02,
        lambda_stack: float = 0.25,
        stack_ref_legs: int = 3,
        lambda_kill: float = 5.0,
    ) -> "RewardConfig":
        """R1 ablation: R0 + incremental DD + turnover & quadratic unprotected burst penalty."""
        return cls(
            preset_name="R1",
            pnl_mode=pnl_mode,
            equity_unit=equity_unit,
            log_scale=log_scale,
            lambda_dd=lambda_dd,
            lambda_turn=lambda_turn,
            lambda_stack=lambda_stack,
            stack_ref_legs=stack_ref_legs,
            lambda_gb=0.0,
            gb_min_peak_usd=0.50,
            lambda_kill=lambda_kill,
        )

    @classmethod
    def preset_r2(
        cls,
        pnl_mode: str = "linear",
        equity_unit: float = 1.0,
        log_scale: float = 100.0,
        lambda_dd: float = 0.50,
        lambda_turn: float = 0.02,
        lambda_stack: float = 0.25,
        stack_ref_legs: int = 3,
        lambda_gb: float = 0.30,
        gb_min_peak_usd: float = 0.50,
        lambda_kill: float = 5.0,
    ) -> "RewardConfig":
        """R2 ablation (full): R1 + incremental basket giveback penalty above `gb_min_peak_usd`."""
        return cls(
            preset_name="R2",
            pnl_mode=pnl_mode,
            equity_unit=equity_unit,
            log_scale=log_scale,
            lambda_dd=lambda_dd,
            lambda_turn=lambda_turn,
            lambda_stack=lambda_stack,
            stack_ref_legs=stack_ref_legs,
            lambda_gb=lambda_gb,
            gb_min_peak_usd=gb_min_peak_usd,
            lambda_kill=lambda_kill,
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RewardConfig":
        return cls(**d)


@nb.njit(cache=True)
def compute_reward_components_nb(
    metrics: np.ndarray,
    terminated: bool,
    use_log_pnl: bool,
    equity_unit: float,
    log_scale: float,
    lambda_dd: float,
    lambda_turn: float,
    lambda_stack: float,
    stack_ref_legs: float,
    lambda_gb: float,
    gb_min_peak_usd: float,
    lambda_kill: float,
) -> Tuple[float, float, float, float, float, float]:
    """
    Compute `(r_total, r_pnl, r_dd, r_burst, r_gb, r_kill)` for a single step in float64.

    Exact decomposition identity:
        `r_total == r_pnl - r_dd - r_burst - r_gb - r_kill`
    """
    prev_eq = metrics[METRIC_PREV_EQUITY]
    new_eq = metrics[METRIC_NEW_EQUITY]
    prev_dd = metrics[METRIC_PREV_DD]
    new_dd = metrics[METRIC_NEW_DD]
    delta_qty = metrics[METRIC_DELTA_QTY]
    is_add = metrics[METRIC_IS_ADD]
    n_unprot = metrics[METRIC_N_UNPROTECTED]
    prev_gb = metrics[METRIC_PREV_GB_USD]
    curr_gb = metrics[METRIC_CURR_GB_USD]
    step_mfe = metrics[METRIC_STEP_MFE_USD]

    if use_log_pnl:
        p0 = prev_eq if prev_eq > 1e-6 else 1e-6
        p1 = new_eq if new_eq > 1e-6 else 1e-6
        r_pnl = log_scale * np.log(p1 / p0)
    else:
        r_pnl = (new_eq - prev_eq) / equity_unit

    dd_inc = new_dd - prev_dd
    if dd_inc < 0.0:
        dd_inc = 0.0
    r_dd = lambda_dd * (dd_inc / equity_unit)

    r_turn = lambda_turn * delta_qty
    r_stack = 0.0
    if is_add > 0.5 and n_unprot > 0.0:
        ratio = n_unprot / stack_ref_legs
        r_stack = lambda_stack * (ratio * ratio)
    r_burst = r_turn + r_stack

    r_gb = 0.0
    if lambda_gb > 0.0 and step_mfe >= gb_min_peak_usd:
        gb_inc = curr_gb - prev_gb
        if gb_inc > 0.0:
            r_gb = lambda_gb * (gb_inc / equity_unit)

    r_kill = lambda_kill if terminated else 0.0
    r_total = r_pnl - r_dd - r_burst - r_gb - r_kill
    return r_total, r_pnl, r_dd, r_burst, r_gb, r_kill


@nb.njit(cache=True)
def compute_reward_vec_nb(
    metrics_mat: np.ndarray,
    term_arr: np.ndarray,
    use_log_pnl: bool,
    equity_unit: float,
    log_scale: float,
    lambda_dd: float,
    lambda_turn: float,
    lambda_stack: float,
    stack_ref_legs: float,
    lambda_gb: float,
    gb_min_peak_usd: float,
    lambda_kill: float,
    out_rewards: np.ndarray,
    out_components: np.ndarray,
) -> None:
    """Vectorized Numba reward calculation across `E` parallel environments."""
    n_envs = metrics_mat.shape[0]
    for e in range(n_envs):
        r_tot, r_pnl, r_dd, r_burst, r_gb, r_kill = compute_reward_components_nb(
            metrics_mat[e],
            bool(term_arr[e]),
            use_log_pnl,
            equity_unit,
            log_scale,
            lambda_dd,
            lambda_turn,
            lambda_stack,
            stack_ref_legs,
            lambda_gb,
            gb_min_peak_usd,
            lambda_kill,
        )
        out_rewards[e] = r_tot
        out_components[e, 0] = r_pnl
        out_components[e, 1] = r_dd
        out_components[e, 2] = r_burst
        out_components[e, 3] = r_gb
        out_components[e, 4] = r_kill


class RewardCombination:
    """
    Composable multi-term reward with running per-component telemetry
    (`[RAG-IGAZOLT]` `qlib/rl/reward.py:38-50`).
    """

    def __init__(self, cfg: Optional[RewardConfig] = None) -> None:
        self.cfg: RewardConfig = cfg or RewardConfig.preset_r2()
        self._use_log_pnl: bool = self.cfg.pnl_mode == "log"
        self.reset_stats()

    def reset_stats(self) -> None:
        self.sum_pnl: float = 0.0
        self.sum_dd: float = 0.0
        self.sum_burst: float = 0.0
        self.sum_gb: float = 0.0
        self.sum_kill: float = 0.0
        self.sum_total: float = 0.0
        self.steps: int = 0

    def compute_step(
        self, metrics: np.ndarray, terminated: bool
    ) -> Tuple[float, Dict[str, float]]:
        c = self.cfg
        r_tot, r_pnl, r_dd, r_burst, r_gb, r_kill = compute_reward_components_nb(
            metrics,
            bool(terminated),
            self._use_log_pnl,
            c.equity_unit,
            c.log_scale,
            c.lambda_dd,
            c.lambda_turn,
            c.lambda_stack,
            float(c.stack_ref_legs),
            c.lambda_gb,
            c.gb_min_peak_usd,
            c.lambda_kill,
        )
        self.sum_pnl += r_pnl
        self.sum_dd += r_dd
        self.sum_burst += r_burst
        self.sum_gb += r_gb
        self.sum_kill += r_kill
        self.sum_total += r_tot
        self.steps += 1
        return r_tot, {
            "pnl": r_pnl,
            "dd": r_dd,
            "burst": r_burst,
            "gb": r_gb,
            "kill": r_kill,
            "total": r_tot,
        }

    def compute_vec(
        self,
        metrics_mat: np.ndarray,
        term_arr: np.ndarray,
        out_rewards: np.ndarray,
        out_components: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        c = self.cfg
        compute_reward_vec_nb(
            metrics_mat,
            term_arr,
            self._use_log_pnl,
            c.equity_unit,
            c.log_scale,
            c.lambda_dd,
            c.lambda_turn,
            c.lambda_stack,
            float(c.stack_ref_legs),
            c.lambda_gb,
            c.gb_min_peak_usd,
            c.lambda_kill,
            out_rewards,
            out_components,
        )
        self.sum_pnl += float(np.sum(out_components[:, 0]))
        self.sum_dd += float(np.sum(out_components[:, 1]))
        self.sum_burst += float(np.sum(out_components[:, 2]))
        self.sum_gb += float(np.sum(out_components[:, 3]))
        self.sum_kill += float(np.sum(out_components[:, 4]))
        self.sum_total += float(np.sum(out_rewards))
        self.steps += int(metrics_mat.shape[0])
        return out_rewards, out_components

    def summary(self) -> Dict[str, float]:
        s = max(1, self.steps)
        return {
            "preset": self.cfg.preset_name,
            "steps": float(self.steps),
            "sum_total": self.sum_total,
            "sum_pnl": self.sum_pnl,
            "sum_dd": self.sum_dd,
            "sum_burst": self.sum_burst,
            "sum_gb": self.sum_gb,
            "sum_kill": self.sum_kill,
            "mean_total": self.sum_total / s,
            "mean_pnl": self.sum_pnl / s,
            "mean_dd": self.sum_dd / s,
            "mean_burst": self.sum_burst / s,
            "mean_gb": self.sum_gb / s,
            "mean_kill": self.sum_kill / s,
        }


def explain_action_mask(
    *,
    now_ts: float,
    bid_px: float,
    ask_px: float,
    spread_px: float,
    atr_m1_f: float,
    mtf_signed: float,
    n_open: int,
    pos_side: Sequence[int],
    pos_entry: Sequence[float],
    pos_be_locked: Sequence[bool],
    pos_open_ts: Sequence[float],
    pos_pnl: Sequence[float],
    balance: float,
    floating_pnl: float,
    ep_dd: float,
    cooldown_until: float,
    sl_cd_buy_until: float,
    sl_cd_sell_until: float,
    mask_cfg: Optional[MaskConfig] = None,
    lot_unit: float = 0.01,
    contract_size: float = 1.0,
    usd_per_pt: float = 0.01,
    leverage: float = 100.0,
    dd_kill_usd: float = 15.0,
    slip_entry_fixed: float = 0.50,
    commission_per_leg: float = 0.0,
) -> Tuple[np.ndarray, Dict[int, List[str]]]:
    """
    Pure-Python diagnostic mirror of `_compute_mask_nb`.

    Returns `(mask [6, bool], reasons)` where `reasons[a]` lists every active block
    code explaining why action `a` is masked (empty list when allowed).
    """
    cfg = mask_cfg or MaskConfig()
    mask = np.zeros(6, dtype=np.bool_)
    reasons: Dict[int, List[str]] = {i: [] for i in range(6)}

    mask[0] = True  # HOLD always valid

    side_dir = int(pos_side[0]) if n_open > 0 else 0
    equity = float(balance + floating_pnl)
    used_margin = sum(
        (lot_unit * contract_size * float(pos_entry[i])) / leverage for i in range(n_open)
    )
    free_margin = equity - used_margin
    rem_dd_budget = float(np.clip(1.0 - ep_dd / max(dd_kill_usd, 1e-6), 0.0, 1.0))

    cd_blocked = now_ts < cooldown_until
    spr_blocked = spread_px > cfg.max_spread_pts
    dd_blocked = rem_dd_budget <= cfg.dd_budget_floor

    scale_gap_blocked = False
    anti_mart_blocked = False
    if n_open >= 1:
        last_entry_ts = max(float(pos_open_ts[i]) for i in range(n_open))
        worst_pnl_pts = min(float(pos_pnl[i]) / max(usd_per_pt, 1e-9) for i in range(n_open))
        if (now_ts - last_entry_ts) < cfg.min_scale_gap_sec:
            scale_gap_blocked = True
        if worst_pnl_pts < (-cfg.anti_martingale_atr_mult * atr_m1_f):
            anti_mart_blocked = True

    entry_cost_est = (spread_px + slip_entry_fixed) * usd_per_pt + commission_per_leg

    # Action 1: BUY +0.01
    r_buy = reasons[1]
    if n_open >= cfg.max_legs:
        r_buy.append("MAX_LEGS")
    if side_dir < 0:
        r_buy.append("SINGLE_SIDE_NO_HEDGE")
    if cd_blocked:
        r_buy.append("UNIVERSAL_COOLDOWN")
    if now_ts < sl_cd_buy_until:
        r_buy.append("SL_DIR_COOLDOWN")
    if mtf_signed <= -cfg.mtf_hard_block:
        r_buy.append("MTF_HARD_BLOCK")
    if spr_blocked:
        r_buy.append("MAX_SPREAD")
    if dd_blocked:
        r_buy.append("DD_BUDGET_FLOOR")
    if scale_gap_blocked:
        r_buy.append("MIN_SCALE_GAP")
    if anti_mart_blocked:
        r_buy.append("ANTI_MARTINGALE")
    req_m_buy = (lot_unit * contract_size * ask_px) / leverage
    if free_margin < (req_m_buy + entry_cost_est):
        r_buy.append("INSUFFICIENT_MARGIN")
    mask[1] = len(r_buy) == 0

    # Action 2: SELL +0.01
    r_sell = reasons[2]
    if n_open >= cfg.max_legs:
        r_sell.append("MAX_LEGS")
    if side_dir > 0:
        r_sell.append("SINGLE_SIDE_NO_HEDGE")
    if cd_blocked:
        r_sell.append("UNIVERSAL_COOLDOWN")
    if now_ts < sl_cd_sell_until:
        r_sell.append("SL_DIR_COOLDOWN")
    if mtf_signed >= cfg.mtf_hard_block:
        r_sell.append("MTF_HARD_BLOCK")
    if spr_blocked:
        r_sell.append("MAX_SPREAD")
    if dd_blocked:
        r_sell.append("DD_BUDGET_FLOOR")
    if scale_gap_blocked:
        r_sell.append("MIN_SCALE_GAP")
    if anti_mart_blocked:
        r_sell.append("ANTI_MARTINGALE")
    req_m_sell = (lot_unit * contract_size * bid_px) / leverage
    if free_margin < (req_m_sell + entry_cost_est):
        r_sell.append("INSUFFICIENT_MARGIN")
    mask[2] = len(r_sell) == 0

    # Action 3: CLOSE_ALL
    if n_open < 1:
        reasons[3].append("FLAT_NO_CLOSE")
    else:
        mask[3] = True

    # Action 4: LOCK_BE_SL (anti-aliased)
    if n_open < 1:
        reasons[4].append("FLAT_NO_CLOSE")
    else:
        be_trig = max(cfg.be_trigger_min_pts, cfg.be_trigger_atr_mult * atr_m1_f)
        eligible = any(
            (not bool(pos_be_locked[i]))
            and ((float(pos_pnl[i]) / max(usd_per_pt, 1e-9)) >= be_trig)
            for i in range(n_open)
        )
        if not eligible:
            reasons[4].append("NO_ELIGIBLE_BE_LEG")
        else:
            mask[4] = True

    # Action 5: CUT_WORST (anti-aliased: requires >= 2 legs)
    if n_open < 2:
        reasons[5].append("CUT_WORST_REQUIRES_2_LEGS")
    else:
        mask[5] = True

    assert mask.any(), "Action mask invariant violated: no valid action!"
    return mask, reasons
