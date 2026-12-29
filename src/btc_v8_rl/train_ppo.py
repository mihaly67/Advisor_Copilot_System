#!/usr/bin/env python3
"""
train_ppo.py
============
Offline CleanRL-style Masked Discrete PPO Trainer on Quadro P4000 (`CARD-04`).

Source-verified design (`V8_RL_SPEC.md` §8 v1.1):
  - Hard runtime `assert` blocks ANY `HOLDOUT_DAYS` segment and ANY `lot_unit != 0.01`.
  - `[RAG-IGAZOLT]` CleanRL PPO details (`cleanrl/cleanrl/ppo.py:L56-277`):
    `Adam(eps=1e-5)`, linear LR & entropy annealing, per-minibatch advantage norm,
    `clip_coef=0.2`, Schulman `k3` `approx_kl` early stopping, `max_grad_norm=0.5`.
  - `[RAG-IGAZOLT]` OmniSafe truncation-aware GAE (`onpolicy_adapter.py:L119-135`):
    bootstraps `V(final_obs)` on `truncated and not terminated` without bleeding GAE across reset!
  - `[RAG-IGAZOLT]` `norm_obs=False, norm_reward=True` via discounted-return Welford variance
    (`aurum/rl/train.py:474-476`).
  - `[RAG-IGAZOLT]` `EarnHFT` Risk-Bounded Inverse-KDE PES + 20% randomized starting positions.
  - Multi-seed via `np.random.SeedSequence(base_seed).spawn(K)` (`torchtrade/offline_base.py:72-83`).
  - Deterministic 6-window `DEV` evaluation & atomic `.pt` checkpointing (NEVER touches HOLDOUT!).
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v8_rl import (
    ACTION_BUY,
    ACTION_NAMES,
    ACTION_SELL,
    BtcRlEnv,
    EnvConfig,
    HOLDOUT_DAYS,
    MARKET_FEAT_DIM,
    MarketSegment,
    MaskConfig,
    N_ACTIONS,
    OBS_DIM,
    OBS_SCHEMA_HASH,
    OfflineBcPools,
    RewardConfig,
    RobustFeatureScaler,
    VecBtcRlEnv,
    build_offline_bc_pools,
    compute_dp_q_tables,
    dp_teacher_probs_torch,
    sample_offline_bc_batch,
)
from btc_v8_rl.btc_rl_env import _build_obs_nb, _compute_mask_nb
from btc_v8_rl.data_loader import load_or_build_train_dev_cache
from btc_v8_rl.ppo_agent import (
    MaskedCategorical,
    _BaseActorCritic,
    build_agent,
    save_checkpoint,
)


class RunningReturnNorm:
    """
    Discounted-return running std normalizer (`norm_obs=False, norm_reward=True`,
    `aurum/rl/train.py:474-476`). Scales raw step reward without shifting zero!
    """

    def __init__(self, num_envs: int, gamma: float = 0.995, clip_abs: float = 10.0) -> None:
        self.gamma = float(gamma)
        self.clip_abs = float(clip_abs)
        self.ret = np.zeros(num_envs, dtype=np.float64)
        self.mean = 0.0
        self.var = 1.0
        self.count = 1e-4

    def update_and_scale(self, rewards: np.ndarray, dones: np.ndarray) -> np.ndarray:
        self.ret = self.ret * self.gamma + rewards
        batch_mean = float(np.mean(self.ret))
        batch_var = float(np.var(self.ret))
        batch_count = float(len(self.ret))
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta * delta) * (self.count * batch_count / tot_count)
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count
        self.ret[dones] = 0.0
        scaled = rewards / np.sqrt(self.var + 1e-8)
        return np.clip(scaled, -self.clip_abs, self.clip_abs).astype(np.float32)


def compute_gae_with_truncation_bootstrap(
    rewards: torch.Tensor,  # [T, E]
    values: torch.Tensor,  # [T, E]
    terminated: torch.Tensor,  # [T, E] bool
    truncated: torch.Tensor,  # [T, E] bool
    next_value: torch.Tensor,  # [E] V(obs after T-1)
    final_values: torch.Tensor,  # [T, E] V(final_obs) for truncated steps
    gamma: float,
    gae_lambda: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact OmniSafe truncation-aware GAE (`onpolicy_adapter.py:L119-135`):
      - Normal step (`not term and not trunc`): bootstrap = `gamma * V(s_{t+1})`, `gae_cont = 1.0`.
      - Truncated step (`trunc and not term`): bootstrap = `gamma * V(final_obs_t)`, `gae_cont = 0.0`.
      - Terminated step (`term`): bootstrap = `0.0`, `gae_cont = 0.0`.
    """
    t_len, n_envs = rewards.shape
    advantages = torch.zeros_like(rewards)
    lastgaelam = torch.zeros(n_envs, dtype=rewards.dtype, device=rewards.device)

    for t in reversed(range(t_len)):
        term_t = terminated[t]
        trunc_t = truncated[t] & (~term_t)
        done_t = term_t | trunc_t

        if t == t_len - 1:
            seq_next_val = next_value
        else:
            seq_next_val = values[t + 1]

        bootstrap_val = torch.where(
            term_t,
            torch.zeros_like(seq_next_val),
            torch.where(trunc_t, final_values[t], seq_next_val),
        )
        gae_cont = (~done_t).to(rewards.dtype)
        delta = rewards[t] + gamma * bootstrap_val - values[t]
        lastgaelam = delta + gamma * gae_lambda * gae_cont * lastgaelam
        advantages[t] = lastgaelam

    returns = advantages + values
    return advantages, returns


def _assert_training_safety(
    train_segs: Sequence[MarketSegment],
    dev_segs: Sequence[MarketSegment],
    env_cfg: EnvConfig,
) -> None:
    assert train_segs, "train_segs must be non-empty"
    assert dev_segs, "dev_segs must be non-empty"
    for seg in train_segs:
        assert not seg.is_holdout and seg.day not in HOLDOUT_DAYS, (
            f"FATAL HOLDOUT LEAKAGE IN TRAIN: {seg.name} (day={seg.day})"
        )
    for seg in dev_segs:
        assert not seg.is_holdout and seg.day not in HOLDOUT_DAYS, (
            f"FATAL HOLDOUT LEAKAGE IN DEV: {seg.name} (day={seg.day})"
        )
    assert abs(float(env_cfg.lot_unit) - 0.01) < 1e-12, (
        f"Hard Rule #3 violated: lot_unit must be 0.01 (got {env_cfg.lot_unit})"
    )


@torch.no_grad()
def evaluate_dev_suite(
    agent: _BaseActorCritic,
    dev_segs: Sequence[MarketSegment],
    env_cfg: EnvConfig,
    mask_cfg: MaskConfig,
    reward_cfg: RewardConfig,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Deterministic batched actor-only CPU evaluation strictly across all DEV windows
    using `VecBtcRlEnv` (identical execution physics, zero auto-reset, ~15x faster).
    """
    del device  # always evaluate deterministically on 1-thread CPU for maximum speed
    n_win = len(dev_segs)
    for seg in dev_segs:
        assert not seg.is_holdout and seg.day not in HOLDOUT_DAYS

    # Preserve global PyTorch RNG so --eval-every NEVER perturbs training!
    cpu_rng_state = torch.random.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        # Mirror weights to a lightweight CPU copy
        eval_agent = build_agent(
            arch=agent.arch_name,
            obs_dim=agent.obs_dim,
            n_actions=agent.n_actions,
            hidden_dim=agent.hidden_dim,
            use_aux_vol=agent.use_aux_vol,
        ).cpu().eval()
        eval_agent.load_state_dict({k: v.detach().cpu() for k, v in agent.state_dict().items()})
    finally:
        torch.random.set_rng_state(cpu_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(cuda_rng_state)

    eval_cfg = EnvConfig(**asdict(env_cfg))
    eval_cfg.eval_mode = True
    eval_cfg.eod_close_on_truncation = True
    eval_cfg.dd_kill_usd = 1e9  # measure true full-window MaxDD
    eval_cfg.episode_steps = 200_000
    mask_cfg.apply_to_env_cfg(eval_cfg)

    eval_v = VecBtcRlEnv(
        segments=dev_segs,
        num_envs=n_win,
        cfg=eval_cfg,
        reward_cfg=reward_cfg,
        mask_cfg=mask_cfg,
        seed=0,
    )
    eval_v.reset()
    # Initialize each env e deterministically to its exact segment eval_start_idx..eval_end_idx
    offset = 0
    for e, seg in enumerate(dev_segs):
        idx = offset + int(seg.eval_start_idx)
        end = offset + int(seg.eval_end_idx)
        eval_v.idx_cur[e] = idx
        eval_v.end_idx[e] = end
        eval_v.step_count[e] = 0
        eval_v.n_open[e] = 0
        eval_v.pos_side[e].fill(0)
        eval_v.pos_entry[e].fill(0.0)
        eval_v.pos_sl[e].fill(0.0)
        eval_v.pos_sl_active[e].fill(False)
        eval_v.pos_be_locked[e].fill(False)
        eval_v.pos_open_ts[e].fill(0.0)
        eval_v.pos_pnl[e].fill(0.0)
        eval_v.balance[e] = eval_cfg.initial_equity
        eval_v.realized_pnl[e] = 0.0
        eval_v.floating_pnl[e] = 0.0
        eval_v.peak_equity[e] = eval_cfg.initial_equity
        eval_v.ep_dd[e] = 0.0
        eval_v.basket_realized[e] = 0.0
        eval_v.basket_mfe_usd[e] = 0.0
        eval_v.prev_gb_usd[e] = 0.0
        eval_v.cooldown_until[e] = 0.0
        eval_v.sl_cd_buy_until[e] = 0.0
        eval_v.sl_cd_sell_until[e] = 0.0
        eval_v.trades_opened[e] = 0
        eval_v.trades_closed[e] = 0
        half_ex = 0.5 * eval_cfg.extra_spread_usd
        bid_k = float(eval_v._bid[idx] - half_ex)
        ask_k = float(eval_v._ask[idx] + half_ex)
        _compute_mask_nb(
            float(eval_v._ts[idx]), bid_k, ask_k, ask_k - bid_k,
            float(eval_v._atr_m1_f[idx]), float(eval_v._mtf_signed[idx]),
            0, eval_v.pos_side[e], eval_v.pos_entry[e], eval_v.pos_be_locked[e],
            eval_v.pos_open_ts[e], eval_v.pos_pnl[e], eval_v.balance[e], 0.0, 0.0,
            0.0, 0.0, 0.0,
            eval_cfg.max_legs, eval_cfg.lot_unit, eval_cfg.contract_size,
            eval_cfg.usd_per_pt_001, eval_cfg.leverage, eval_cfg.dd_kill_usd,
            eval_cfg.be_trigger_min_pts, eval_cfg.be_trigger_atr_mult,
            eval_cfg.mtf_hard_block, eval_cfg.max_spread_pts,
            eval_cfg.dd_budget_floor, eval_cfg.min_scale_gap_sec,
            eval_cfg.anti_martingale_atr_mult, eval_cfg.slip_entry_fixed,
            eval_cfg.commission_per_leg, eval_v.masks_buf[e],
        )
        _build_obs_nb(
            eval_v._market_feats[idx], float(eval_v._ts[idx]), bid_k, ask_k,
            float(eval_v._atr_m1_f[idx]), float(eval_v._mtf_signed[idx]),
            0, eval_v.pos_side[e], eval_v.pos_sl[e], eval_v.pos_be_locked[e],
            eval_v.pos_open_ts[e], eval_v.pos_pnl[e], 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
            eval_cfg.max_legs, eval_cfg.usd_per_pt_001, eval_cfg.dd_kill_usd,
            eval_cfg.cooldown_sec, eval_v.obs_buf[e],
        )
        offset += seg.n_rows

    eval_v._reset_one = lambda e: None  # disable auto-reset; freeze finished windows
    finished = np.zeros(n_win, dtype=np.bool_)
    prev_open = np.zeros(n_win, dtype=np.int64)
    final_pnl = np.zeros(n_win, dtype=np.float64)
    final_dd = np.zeros(n_win, dtype=np.float64)
    win_be = np.zeros(n_win, dtype=np.int64)
    win_sl = np.zeros(n_win, dtype=np.int64)
    win_be_rej = np.zeros(n_win, dtype=np.int64)
    win_trades = np.zeros(n_win, dtype=np.int64)
    win_wins = np.zeros(n_win, dtype=np.int64)
    win_buy = np.zeros(n_win, dtype=np.int64)
    win_sell = np.zeros(n_win, dtype=np.int64)
    act_counts = np.zeros(N_ACTIONS, dtype=np.int64)
    all_win_pnls: List[float] = []
    all_loss_pnls: List[float] = []
    all_holds: List[float] = []
    win_holds: List[float] = []
    loss_holds: List[float] = []
    n_baskets = 0
    n_baskets_mfe25 = 0
    sum_mfe_all = 0.0
    sum_gb_all = 0.0
    sum_mfe25 = 0.0
    sum_gb25 = 0.0
    total_valid_ent = 0.0
    total_steps = 0

    obs_np = eval_v.obs_buf.copy()
    mask_np = eval_v.masks_buf.copy()

    while not bool(finished.all()):
        obs_t = torch.from_numpy(obs_np)
        mask_t = torch.from_numpy(mask_np)
        logits = eval_agent.actor_head(eval_agent._encode_actor(obs_t))
        dist = MaskedCategorical(logits, mask_t)
        acts = dist.mode().numpy()
        ents = dist.entropy().numpy()

        active_ids = np.flatnonzero(~finished)
        before_open_ts: Dict[int, np.ndarray] = {}
        for e in active_ids:
            ei = int(e)
            a_e = int(acts[ei])
            act_counts[a_e] += 1
            total_valid_ent += float(ents[ei])
            total_steps += 1
            before_open_ts[ei] = eval_v.pos_open_ts[ei, : int(eval_v.n_open[ei])].copy()
        # Feed HOLD to already-finished windows
        acts[finished] = 0

        obs_np, _, tm_np, tr_np, mask_np, _ = eval_v.step(acts)
        m_buf = eval_v.metrics_buf
        for e in active_ids:
            ei = int(e)
            a_e = int(acts[ei])
            cur_open = int(eval_v.n_open[ei])
            was_open = int(prev_open[ei])
            if a_e == ACTION_BUY and cur_open > was_open:
                win_buy[ei] += 1
            elif a_e == ACTION_SELL and cur_open > was_open:
                win_sell[ei] += 1
            prev_open[ei] = cur_open

            if was_open > 0 and cur_open == 0:
                step_gb = float(m_buf[ei, 8])
                step_mfe = float(m_buf[ei, 9])
                n_baskets += 1
                sum_mfe_all += step_mfe
                sum_gb_all += step_gb
                if step_mfe >= 0.25:
                    n_baskets_mfe25 += 1
                    sum_mfe25 += step_mfe
                    sum_gb25 += step_gb

            win_be[ei] += int(m_buf[ei, 12])
            win_sl[ei] += int(m_buf[ei, 13])
            win_be_rej[ei] += int(m_buf[ei, 14])
            c_cnt = int(m_buf[ei, 11])
            if c_cnt > 0:
                cur_ts = float(eval_v._ts[int(eval_v.idx_cur[ei])])
                rem_ts = list(eval_v.pos_open_ts[ei, :cur_open])
                closed_ts: List[float] = []
                for ts_b in before_open_ts[ei]:
                    ts_bf = float(ts_b)
                    matched = -1
                    for j, ts_r in enumerate(rem_ts):
                        if float(ts_r) == ts_bf:
                            matched = j
                            break
                    if matched >= 0:
                        rem_ts.pop(matched)
                    else:
                        closed_ts.append(ts_bf)
                while len(closed_ts) < c_cnt:
                    closed_ts.append(cur_ts - 0.5 * eval_cfg.step_sec)

                per_leg = float(m_buf[ei, 10]) / c_cnt
                for idx_c in range(c_cnt):
                    win_trades[ei] += 1
                    hs = max(0.0, cur_ts - float(closed_ts[idx_c]))
                    all_holds.append(hs)
                    if per_leg >= 0.0:
                        win_wins[ei] += 1
                        all_win_pnls.append(per_leg)
                        win_holds.append(hs)
                    else:
                        all_loss_pnls.append(per_leg)
                        loss_holds.append(hs)

            if tm_np[ei] or tr_np[ei]:
                finished[ei] = True
                final_pnl[ei] = float(eval_v.balance[ei] + eval_v.floating_pnl[ei] - eval_cfg.initial_equity)
                final_dd[ei] = float(eval_v.ep_dd[ei])

    win_results: List[Dict[str, Any]] = []
    for e, seg in enumerate(dev_segs):
        win_results.append({
            "label": seg.name,
            "pnl": round(float(final_pnl[e]), 3),
            "max_dd": round(float(final_dd[e]), 3),
            "trades": int(win_trades[e]),
            "wr_pct": round(100.0 * float(win_wins[e]) / max(1, int(win_trades[e])), 1),
            "buy": int(win_buy[e]),
            "sell": int(win_sell[e]),
            "be_hits": int(win_be[e]),
            "sl_hits": int(win_sl[e]),
            "be_rej": int(win_be_rej[e]),
        })

    tot_pnl = float(sum(w["pnl"] for w in win_results))
    worst_dd = float(max(w["max_dd"] for w in win_results))
    pos_wins = int(sum(1 for w in win_results if w["pnl"] > 0.0))
    total_trades = int(np.sum(win_trades))
    total_wins = int(np.sum(win_wins))
    total_buy_entries = int(np.sum(win_buy))
    total_sell_entries = int(np.sum(win_sell))
    wr_pct = 100.0 * total_wins / max(1, total_trades)
    avg_w = float(np.mean(all_win_pnls)) if all_win_pnls else 0.0
    avg_l = float(np.mean(all_loss_pnls)) if all_loss_pnls else 0.0
    rr = abs(avg_w / avg_l) if avg_l < -1e-9 else (10.0 if avg_w > 0 else 0.0)
    act_pcts = {
        ACTION_NAMES[i]: round(100.0 * float(act_counts[i]) / max(1, total_steps), 2)
        for i in range(N_ACTIONS)
    }
    tot_entries = total_buy_entries + total_sell_entries
    buy_share = float(total_buy_entries) / max(1, tot_entries)
    sell_share = float(total_sell_entries) / max(1, tot_entries)
    active_windows = int(sum(1 for w in win_results if w["trades"] > 0))
    avg_hold_s = float(np.mean(all_holds)) if all_holds else 0.0
    # Strict micro-account scalper validity guard (blocks 4h swing-lottery policies)
    non_collapsed = bool(
        total_trades >= 40
        and active_windows >= 4
        and min(total_buy_entries, total_sell_entries) >= 8
        and (tot_entries == 0 or max(buy_share, sell_share) < 0.88)
        and avg_hold_s <= 1200.0
    )
    dd_pen = 1.0 * max(0.0, worst_dd - 15.0) + 4.0 * max(0.0, worst_dd - 25.0)
    dev_score = (tot_pnl - dd_pen) if non_collapsed else -1e6

    return {
        "total_pnl": round(tot_pnl, 3),
        "worst_dd": round(worst_dd, 3),
        "pos_windows": pos_wins,
        "n_windows": len(win_results),
        "active_windows": active_windows,
        "trades": total_trades,
        "win_rate_pct": round(wr_pct, 1),
        "avg_win": round(avg_w, 3),
        "avg_loss": round(avg_l, 3),
        "rr": round(rr, 2),
        "buy_entries": total_buy_entries,
        "sell_entries": total_sell_entries,
        "be_sl_hits": int(np.sum(win_be)),
        "sl_hits": int(np.sum(win_sl)),
        "be_rejected": int(np.sum(win_be_rej)),
        "avg_hold_sec": round(float(np.mean(all_holds)) if all_holds else 0.0, 1),
        "avg_hold_win_sec": round(float(np.mean(win_holds)) if win_holds else 0.0, 1),
        "avg_hold_loss_sec": round(float(np.mean(loss_holds)) if loss_holds else 0.0, 1),
        "n_baskets": int(n_baskets),
        "n_baskets_mfe25": int(n_baskets_mfe25),
        "mean_giveback_usd": round(float(sum_gb_all / max(1, n_baskets)), 4),
        "giveback_ratio_pct": round(100.0 * float(sum_gb25 / sum_mfe25), 1) if sum_mfe25 > 1e-9 else 0.0,
        "action_pcts": act_pcts,
        "mean_valid_entropy": round(total_valid_ent / max(1, total_steps), 4),
        "non_collapsed": non_collapsed,
        "dev_score": round(dev_score, 3),
        "windows": win_results,
    }


def train_single_seed(
    *,
    seed: int,
    train_segs: Sequence[MarketSegment],
    dev_segs: Sequence[MarketSegment],
    scaler: RobustFeatureScaler,
    env_cfg: EnvConfig,
    mask_cfg: MaskConfig,
    reward_cfg: RewardConfig,
    args: argparse.Namespace,
    out_dir: str,
    device: torch.device,
    dp_adv_concat: Optional[np.ndarray] = None,
    bc_pools: Optional[OfflineBcPools] = None,
) -> Dict[str, Any]:
    _assert_training_safety(train_segs, dev_segs, env_cfg)
    batch_size = args.num_envs * args.n_steps
    offline_bc_steps = max(0, int(getattr(args, "offline_bc_steps", 0)))
    if args.total_steps > 0:
        assert batch_size % args.minibatch_size == 0, (
            f"(num_envs * n_steps)={batch_size} must be divisible by minibatch_size={args.minibatch_size}"
        )

    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    venv = VecBtcRlEnv(
        segments=train_segs,
        num_envs=args.num_envs,
        cfg=env_cfg,
        reward_cfg=reward_cfg,
        mask_cfg=mask_cfg,
        seed=seed,
        use_pes=args.use_pes,
        pes_beta=args.pes_beta,
        pes_max_ratio=getattr(args, "pes_max_ratio", 0.0),
        p_random_init_pos=args.p_random_init,
    )
    rew_norm = RunningReturnNorm(num_envs=args.num_envs, gamma=args.gamma)

    torch.set_num_threads(1)
    agent = build_agent(
        arch=args.arch,
        obs_dim=OBS_DIM,
        n_actions=N_ACTIONS,
        hidden_dim=args.hidden_dim,
        use_aux_vol=args.use_aux_vol,
    ).to(device)
    # Lightweight CPU actor-critic mirror for 1.5x faster rollout collection (`41k vs 27k sps`)
    roll_agent = build_agent(
        arch=args.arch,
        obs_dim=OBS_DIM,
        n_actions=N_ACTIONS,
        hidden_dim=args.hidden_dim,
        use_aux_vol=args.use_aux_vol,
    ).cpu().eval()
    wd = float(getattr(args, "weight_decay", 0.0))

    def _make_opt(params: Any, lr_val: float) -> optim.Optimizer:
        if wd > 0.0:
            return optim.AdamW(params, lr=lr_val, eps=1e-5, weight_decay=wd)
        return optim.Adam(params, lr=lr_val, eps=1e-5)

    optimizer: optim.Optimizer = _make_opt(agent.parameters(), args.lr)

    n_updates = 0 if args.total_steps <= 0 else max(1, args.total_steps // batch_size)
    t_steps, e_n = args.n_steps, args.num_envs
    obs_noise = float(getattr(args, "obs_noise", 0.0))
    dp_kl_start = float(getattr(args, "dp_kl_start", 0.0))
    dp_kl_end_frac = float(getattr(args, "dp_kl_end_frac", 0.65))
    dp_temp = float(getattr(args, "dp_temp", 0.10))
    dp_logit_adj = float(getattr(args, "dp_logit_adj", 0.0))
    dp_exit_raw = getattr(args, "dp_exit_logit_adj", None)
    dp_exit_logit_adj = dp_logit_adj if dp_exit_raw is None else float(dp_exit_raw)
    bc_end = 0 if offline_bc_steps > 0 else max(0, int(getattr(args, "bc_updates", 0)))
    cw_end = bc_end + max(0, int(getattr(args, "critic_warmup_updates", 0)))
    use_3stg = (bc_end > 0) or (offline_bc_steps > 0)
    ppo_lr0 = float(getattr(args, "ppo_lr", 0.0))
    stage3_lr0 = ppo_lr0 if ppo_lr0 > 0.0 else float(args.lr)
    ref_kl_coef = float(getattr(args, "ref_kl_coef", 0.0))
    ref_kl_open_raw = getattr(args, "ref_kl_open_coef", None)
    ref_kl_open_coef = ref_kl_coef if ref_kl_open_raw is None else float(ref_kl_open_raw)
    bc_logit_reg = float(getattr(args, "bc_logit_reg", 1e-3))
    bc_teacher_mix = float(getattr(args, "bc_teacher_mix", 0.50))
    bc_flat_act_share = float(getattr(args, "bc_flat_act_share", 0.30))
    bc_open_exit_share = float(getattr(args, "bc_open_exit_share", 0.35))
    bc_open_add_share = float(getattr(args, "bc_open_add_share", 0.10))
    obc_lr_end = float(getattr(args, "obc_lr_end", 2e-5))
    obc_ema_decay = float(getattr(args, "obc_ema_decay", 0.0))
    ppo_ema_decay = float(getattr(args, "ppo_ema_decay", 0.0))
    ppo_ema_sd: Optional[Dict[str, torch.Tensor]] = None
    use_dp = (dp_adv_concat is not None) and (dp_kl_start > 0.0 or bc_end > 0)
    dp_end_upd = max(1, int(round(max(1, n_updates) * dp_kl_end_frac)))
    dp_adj_vec = torch.tensor(
        [0.0, dp_logit_adj, dp_logit_adj, dp_exit_logit_adj, 0.0, dp_exit_logit_adj],
        dtype=torch.float32,
        device=device,
    )
    ref_agent: Optional[_BaseActorCritic] = None

    seed_dir = os.path.join(out_dir, f"seed_{seed}")
    os.makedirs(seed_dir, exist_ok=True)
    best_score = -1e9
    best_upd = 0
    best_dev: Dict[str, Any] = {}
    min_save_upd = min(int(getattr(args, "min_save_upd", 15)), max(1, n_updates))
    history: List[Dict[str, Any]] = []
    t_start = time.perf_counter()

    # ------------------------------------------------------------------
    # Stage 1 (Optional): Stratified Full-Corpus Offline DP Distillation
    # ------------------------------------------------------------------
    if offline_bc_steps > 0:
        assert bc_pools is not None, "offline_bc_steps > 0 requires bc_pools"
        bc_rng = np.random.default_rng(seed + 10_007)
        print(
            f"\n[TRAIN-OBC] seed={seed} arch={args.arch} H={args.hidden_dim} "
            f"obc_steps={offline_bc_steps} MB={args.minibatch_size} lr={args.lr:.1e}->{obc_lr_end:.1e} "
            f"ema={obc_ema_decay} wd={wd} noise={obs_noise} T={dp_temp} la={dp_logit_adj} laX={dp_exit_logit_adj} "
            f"shares=(f_act={bc_flat_act_share},o_exit={bc_open_exit_share},o_add={bc_open_add_share}) "
            f"refKL=(flat={ref_kl_coef},open={ref_kl_open_coef}) dev={device}",
            flush=True,
        )
        agent.train()
        obc_kls: List[float] = []
        obc_log_every = max(1, offline_bc_steps // 4)
        obc_ema_start = max(1, offline_bc_steps // 2)
        obc_ema_sd: Optional[Dict[str, torch.Tensor]] = None
        for st in range(1, offline_bc_steps + 1):
            cos_f = 0.5 * (
                1.0
                + float(
                    np.cos(
                        np.pi * float(st - 1) / max(1.0, float(max(1, offline_bc_steps - 1)))
                    )
                )
            )
            cur_lr = obc_lr_end + (args.lr - obc_lr_end) * cos_f
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            obs_b, mask_b, adv_b = sample_offline_bc_batch(
                bc_pools,
                args.minibatch_size,
                bc_rng,
                flat_frac=0.50,
                flat_act_share=bc_flat_act_share,
                open_exit_share=bc_open_exit_share,
                open_add_share=bc_open_add_share,
                obs_noise=obs_noise,
            )
            mb_obs = torch.from_numpy(obs_b).to(device)
            mb_mask = torch.from_numpy(mask_b).to(device)
            mb_adv = torch.from_numpy(adv_b).to(device)

            logits_s = agent.actor_head(agent._encode_actor(mb_obs))
            with torch.no_grad():
                pi_teacher = dp_teacher_probs_torch(mb_adv, mb_mask, dp_temp)
            if dp_logit_adj != 0.0 or dp_exit_logit_adj != 0.0:
                dist_kl = MaskedCategorical(logits_s - dp_adj_vec, mb_mask)
            else:
                dist_kl = MaskedCategorical(logits_s, mb_mask)
            log_pi_kl = torch.where(
                mb_mask, dist_kl.log_probs, torch.zeros_like(dist_kl.log_probs)
            )
            teacher_kl = torch.sum(
                pi_teacher * (torch.log(pi_teacher.clamp_min(1e-8)) - log_pi_kl),
                dim=-1,
            ).mean()
            valid_l2 = (logits_s.pow(2) * mb_mask.float()).sum() / mb_mask.float().sum().clamp_min(1.0)
            loss = teacher_kl + bc_logit_reg * valid_l2

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
            optimizer.step()
            if obc_ema_decay > 0.0 and st >= obc_ema_start:
                with torch.no_grad():
                    if obc_ema_sd is None:
                        obc_ema_sd = {k: v.detach().clone() for k, v in agent.state_dict().items()}
                    else:
                        for k, v in agent.state_dict().items():
                            if obc_ema_sd[k].is_floating_point():
                                obc_ema_sd[k].mul_(obc_ema_decay).add_(
                                    v.detach(), alpha=1.0 - obc_ema_decay
                                )
                            else:
                                obc_ema_sd[k].copy_(v.detach())
            obc_kls.append(float(teacher_kl.detach().item()))

            if st % obc_log_every == 0 or st == offline_bc_steps:
                recent_kl = float(np.mean(obc_kls[-min(len(obc_kls), obc_log_every):]))
                print(
                    f"  [OBC s={st:4d}/{offline_bc_steps}] lr={cur_lr:.2e} "
                    f"dpKL={recent_kl:.4f} validL2={float(valid_l2.detach().item()):.3f}",
                    flush=True,
                )

        if obc_ema_sd is not None:
            agent.load_state_dict(obc_ema_sd)
        agent.eval()
        dev_obc = evaluate_dev_suite(agent, dev_segs, env_cfg, mask_cfg, reward_cfg, device)
        obc_kl_tail = float(np.mean(obc_kls[-min(len(obc_kls), 50):]))
        rec_obc = {
            "upd": 0,
            "stage": "OBC",
            "global_step": 0,
            "obc_steps": offline_bc_steps,
            "dp_kl": round(obc_kl_tail, 4),
            "ref_kl": 0.0,
            "dev": dev_obc,
        }
        history.append(rec_obc)
        print(
            f"  [OBC done {time.perf_counter()-t_start:.1f}s] dpKL={obc_kl_tail:.4f} | "
            f"DEV: PnL=${dev_obc['total_pnl']:+6.2f} DD=${dev_obc['worst_dd']:5.2f} "
            f"Pos={dev_obc['pos_windows']}/{dev_obc['n_windows']} Tr={dev_obc['trades']:3d} "
            f"WR={dev_obc['win_rate_pct']:4.1f}% RR={dev_obc['rr']:.2f} "
            f"B/S={dev_obc['buy_entries']}/{dev_obc['sell_entries']} "
            f"H={dev_obc['action_pcts']['HOLD']:4.1f}% "
            f"hold={dev_obc['avg_hold_sec']:.0f}s gbR={dev_obc['giveback_ratio_pct']:.0f}% "
            f"nc={int(dev_obc['non_collapsed'])}",
            flush=True,
        )
        save_checkpoint(
            os.path.join(seed_dir, "stage1_bc.pt"),
            agent,
            scaler,
            env_cfg_dict=asdict(env_cfg),
            mask_cfg_dict=mask_cfg.to_dict(),
            reward_cfg_dict=reward_cfg.to_dict(),
            seed=seed,
            total_steps=0,
            dev_metrics=dev_obc,
        )
        ref_agent = copy.deepcopy(agent).to(device).eval()
        for p in ref_agent.parameters():
            p.requires_grad = False

        if n_updates == 0:
            save_checkpoint(
                os.path.join(seed_dir, "last.pt"),
                agent,
                scaler,
                env_cfg_dict=asdict(env_cfg),
                mask_cfg_dict=mask_cfg.to_dict(),
                reward_cfg_dict=reward_cfg.to_dict(),
                seed=seed,
                total_steps=0,
                dev_metrics=dev_obc,
            )
            seed_res = {
                "seed": seed,
                "elapsed_sec": round(time.perf_counter() - t_start, 2),
                "best_dev_score": round(float(dev_obc["dev_score"]), 3),
                "best_dev_upd": 0,
                "best_dev": dict(dev_obc),
                "last_dev": dict(dev_obc),
                "history": history,
            }
            with open(os.path.join(seed_dir, "train_log.json"), "w", encoding="utf-8") as f:
                json.dump(seed_res, f, indent=2)
            return seed_res

    obs_cpu = torch.zeros((t_steps, e_n, OBS_DIM), dtype=torch.float32)
    mask_cpu = torch.zeros((t_steps, e_n, N_ACTIONS), dtype=torch.bool)
    act_cpu = torch.zeros((t_steps, e_n), dtype=torch.long)
    logp_cpu = torch.zeros((t_steps, e_n), dtype=torch.float32)
    rew_cpu = torch.zeros((t_steps, e_n), dtype=torch.float32)
    val_cpu = torch.zeros((t_steps, e_n), dtype=torch.float32)
    term_cpu = torch.zeros((t_steps, e_n), dtype=torch.bool)
    trunc_cpu = torch.zeros((t_steps, e_n), dtype=torch.bool)
    final_val_cpu = torch.zeros((t_steps, e_n), dtype=torch.float32)
    dp_adv_cpu = torch.zeros((t_steps, e_n, N_ACTIONS), dtype=torch.float32) if use_dp else None

    obs_np, mask_np = venv.reset()
    global_step = 0

    print(
        f"\n[TRAIN] seed={seed} arch={args.arch} H={args.hidden_dim} reward={reward_cfg.preset_name} "
        f"steps={args.total_steps:,} updates={n_updates} E={e_n} T={t_steps} MB={args.minibatch_size} "
        f"PES={args.use_pes}(cap={getattr(args, 'pes_max_ratio', 0.0)}) wd={wd} noise={obs_noise} "
        f"dpKL={dp_kl_start}(end={dp_end_upd}u,T={dp_temp},la={dp_logit_adj},laX={dp_exit_logit_adj}) "
        f"3stg={use_3stg}(obc={offline_bc_steps},bc={bc_end},cw={cw_end-bc_end},ppo_lr={stage3_lr0:.1e},refKL={ref_kl_coef}/{ref_kl_open_coef}) "
        f"rand_init={args.p_random_init} dev={device}",
        flush=True,
    )

    for upd in range(1, n_updates + 1):
        stage = "BC" if upd <= bc_end else ("CW" if upd <= cw_end else "PPO")

        # Exact stage transitions (Stage 1 BC -> Stage 2 CW -> Stage 3 KL-anchored PPO)
        if use_3stg and upd == bc_end + 1:
            if ref_agent is None:
                ref_agent = copy.deepcopy(agent).to(device).eval()
                for p in ref_agent.parameters():
                    p.requires_grad = False
            if cw_end > bc_end:
                for mod_name in ("actor_trunk", "actor_head"):
                    if hasattr(agent, mod_name):
                        for p in getattr(agent, mod_name).parameters():
                            p.requires_grad = False
                trainable = [p for p in agent.parameters() if p.requires_grad]
                optimizer = _make_opt(trainable, args.lr)
        if use_3stg and upd == cw_end + 1:
            if ppo_ema_decay > 0.0 and ppo_ema_sd is None:
                ppo_ema_sd = {k: v.detach().clone() for k, v in agent.state_dict().items()}
            for p in agent.parameters():
                p.requires_grad = True
            optimizer = _make_opt(agent.parameters(), stage3_lr0)

        if use_3stg:
            if stage == "BC":
                cos_f = 0.5 * (
                    1.0 + float(np.cos(np.pi * float(upd - 1) / max(1.0, float(max(1, bc_end - 1)))))
                )
                cur_lr = 2e-5 + (args.lr - 2e-5) * cos_f
                cur_ent_coef = 0.0
                cur_dp_kl = 1.0
            elif stage == "CW":
                cur_lr = args.lr
                cur_ent_coef = 0.0
                cur_dp_kl = 0.0
            else:
                p_frac = 1.0 - float(upd - cw_end - 1) / max(1.0, float(n_updates - cw_end))
                cur_lr = args.lr_end + p_frac * (stage3_lr0 - args.lr_end)
                cur_ent_coef = args.ent_end + p_frac * (args.ent_start - args.ent_end)
                cur_dp_kl = 0.0
        else:
            frac = 1.0 - float(upd - 1) / max(1.0, float(n_updates))
            cur_lr = args.lr_end + frac * (args.lr - args.lr_end)
            cur_ent_coef = args.ent_end + frac * (args.ent_start - args.ent_end)
            cur_dp_kl = (
                dp_kl_start * max(0.0, 1.0 - float(upd - 1) / float(dp_end_upd))
                if use_dp
                else 0.0
            )
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        # DAgger teacher mixing fraction across Stage-1 BC
        if stage == "BC" and bc_teacher_mix > 0.0:
            mix_hi = min(0.85, bc_teacher_mix + 0.30)
            mix_lo = max(0.15, bc_teacher_mix - 0.30)
            bc_prog = float(upd - 1) / max(1.0, float(max(1, bc_end - 1)))
            p_teach = mix_hi + bc_prog * (mix_lo - mix_hi)
        else:
            p_teach = 0.0

        if venv._reward_fn is not None:
            venv._reward_fn.reset_stats()
        roll_be_rej = 0
        roll_be_hits = 0
        roll_sl_hits = 0
        roll_acts = np.zeros(N_ACTIONS, dtype=np.int64)

        # Sync latest weights to CPU rollout mirror once per update (~0.1 ms)
        roll_agent.load_state_dict({k: v.detach().cpu() for k, v in agent.state_dict().items()})
        roll_agent.eval()
        final_val_cpu.zero_()
        for t in range(t_steps):
            global_step += e_n
            obs_t = torch.from_numpy(obs_np)
            if obs_noise > 0.0:
                obs_t = obs_t.clone()
                obs_t[:, :MARKET_FEAT_DIM].add_(torch.randn((e_n, MARKET_FEAT_DIM)) * obs_noise)
            mask_t = torch.from_numpy(mask_np)
            obs_cpu[t] = obs_t
            mask_cpu[t] = mask_t

            # Record DP Q-teacher advantage BEFORE venv.step()!
            dp_adv_t: Optional[torch.Tensor] = None
            if use_dp and dp_adv_cpu is not None and dp_adv_concat is not None:
                idx_before = venv.idx_cur
                q_signed = np.where(
                    venv.n_open > 0,
                    venv.pos_side[:, 0].astype(np.int64) * venv.n_open,
                    0,
                )
                q_idx = np.clip(q_signed + 3, 0, 6)
                dp_adv_t = torch.from_numpy(dp_adv_concat[idx_before, q_idx])
                dp_adv_cpu[t] = dp_adv_t

            with torch.no_grad():
                act_t, logp_t, _, val_t, _ = roll_agent.get_action_and_value(obs_t, mask_t)
                if p_teach > 0.0 and dp_adv_t is not None:
                    pi_t_roll = dp_teacher_probs_torch(dp_adv_t, mask_t, dp_temp)
                    act_teach = torch.multinomial(pi_t_roll, num_samples=1).squeeze(-1)
                    use_t_mask = torch.rand(e_n) < p_teach
                    act_t = torch.where(use_t_mask, act_teach, act_t)
            act_np = act_t.numpy()
            roll_acts += np.bincount(act_np, minlength=N_ACTIONS)
            act_cpu[t] = act_t
            logp_cpu[t] = logp_t
            val_cpu[t] = val_t

            next_obs_np, raw_rew_np, term_np, trunc_np, next_mask_np, final_obs_np = venv.step(act_np)
            roll_be_rej += int(np.sum(venv.metrics_buf[:, 14]))
            roll_be_hits += int(np.sum(venv.metrics_buf[:, 12]))
            roll_sl_hits += int(np.sum(venv.metrics_buf[:, 13]))

            dones_np = term_np | trunc_np
            scaled_rew = rew_norm.update_and_scale(raw_rew_np, dones_np)
            rew_cpu[t] = torch.from_numpy(scaled_rew)
            term_cpu[t] = torch.from_numpy(term_np)
            trunc_cpu[t] = torch.from_numpy(trunc_np)

            trunc_only_ids = np.flatnonzero(trunc_np & (~term_np))
            if trunc_only_ids.size > 0:
                with torch.no_grad():
                    fobs_t = torch.from_numpy(final_obs_np[trunc_only_ids])
                    fvals_t = roll_agent.get_value(fobs_t)
                final_val_cpu[t, torch.from_numpy(trunc_only_ids)] = fvals_t

            obs_np = next_obs_np
            mask_np = next_mask_np

        with torch.no_grad():
            next_val = roll_agent.get_value(torch.from_numpy(obs_np))
            adv_cpu, ret_cpu = compute_gae_with_truncation_bootstrap(
                rewards=rew_cpu,
                values=val_cpu,
                terminated=term_cpu,
                truncated=trunc_cpu,
                next_value=next_val,
                final_values=final_val_cpu,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
            )

        # Single bulk transfer per update to Quadro P4000 for 6-epoch minibatch SGD
        b_obs = obs_cpu.reshape(-1, OBS_DIM).to(device)
        b_mask = mask_cpu.reshape(-1, N_ACTIONS).to(device)
        b_act = act_cpu.reshape(-1).to(device)
        b_logp = logp_cpu.reshape(-1).to(device)
        b_adv = adv_cpu.reshape(-1).to(device)
        b_ret = ret_cpu.reshape(-1).to(device)
        b_val = val_cpu.reshape(-1).to(device)
        b_dp_adv = (
            dp_adv_cpu.reshape(-1, N_ACTIONS).to(device)
            if (use_dp and cur_dp_kl > 0.0 and dp_adv_cpu is not None)
            else None
        )

        agent.train()
        b_inds = np.arange(batch_size)
        clipfracs: List[float] = []
        dp_kls: List[float] = []
        ref_kls: List[float] = []
        last_kl = 0.0
        early_stop = False

        for epoch in range(args.epochs):
            np.random.shuffle(b_inds)
            ep_kls: List[float] = []
            for start in range(0, batch_size, args.minibatch_size):
                mb_inds = b_inds[start : start + args.minibatch_size]
                mb_obs = b_obs[mb_inds]
                mb_mask = b_mask[mb_inds]

                if stage == "BC":
                    assert b_dp_adv is not None
                    logits_s = agent.actor_head(agent._encode_actor(mb_obs))
                    with torch.no_grad():
                        pi_teacher = dp_teacher_probs_torch(b_dp_adv[mb_inds], mb_mask, dp_temp)
                    if dp_logit_adj != 0.0:
                        dist_kl = MaskedCategorical(logits_s - dp_adj_vec, mb_mask)
                    else:
                        dist_kl = MaskedCategorical(logits_s, mb_mask)
                    log_pi_kl = torch.where(mb_mask, dist_kl.log_probs, torch.zeros_like(dist_kl.log_probs))
                    teacher_kl = torch.sum(
                        pi_teacher * (torch.log(pi_teacher.clamp_min(1e-8)) - log_pi_kl),
                        dim=-1,
                    ).mean()
                    valid_l2 = (logits_s.pow(2) * mb_mask.float()).sum() / mb_mask.float().sum().clamp_min(1.0)
                    loss = teacher_kl + bc_logit_reg * valid_l2
                    dp_kls.append(float(teacher_kl.detach().item()))
                elif stage == "CW":
                    new_val = agent.critic_head(agent._encode_critic(mb_obs)).squeeze(-1)
                    v_loss = 0.5 * ((new_val - b_ret[mb_inds]) ** 2).mean()
                    loss = args.vf_coef * v_loss
                else:
                    logits_s = agent.actor_head(agent._encode_actor(mb_obs))
                    dist_s = MaskedCategorical(logits_s, mb_mask)
                    new_logp = dist_s.log_prob(b_act[mb_inds])
                    ent = dist_s.entropy()
                    new_val = agent.critic_head(agent._encode_critic(mb_obs)).squeeze(-1)
                    logratio = new_logp - b_logp[mb_inds]
                    ratio = logratio.exp()
                    with torch.no_grad():
                        # Schulman unbiased k3 KL estimator (cleanrl/ppo.py:L238-242)
                        approx_kl = ((ratio - 1.0) - logratio).mean().item()
                        ep_kls.append(approx_kl)
                        clipfracs.append(((ratio - 1.0).abs() > args.clip_coef).float().mean().item())

                    mb_adv = b_adv[mb_inds]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    if args.clip_vloss:
                        v_clipped = b_val[mb_inds] + torch.clamp(
                            new_val - b_val[mb_inds], -args.clip_coef, args.clip_coef
                        )
                        v_loss = 0.5 * torch.max(
                            (new_val - b_ret[mb_inds]) ** 2, (v_clipped - b_ret[mb_inds]) ** 2
                        ).mean()
                    else:
                        v_loss = 0.5 * ((new_val - b_ret[mb_inds]) ** 2).mean()

                    ent_loss = ent.mean()
                    loss = pg_loss - cur_ent_coef * ent_loss + args.vf_coef * v_loss

                    if b_dp_adv is not None and cur_dp_kl > 0.0:
                        with torch.no_grad():
                            pi_teacher = dp_teacher_probs_torch(b_dp_adv[mb_inds], mb_mask, dp_temp)
                        if dp_logit_adj != 0.0:
                            dist_kl = MaskedCategorical(logits_s - dp_adj_vec, mb_mask)
                            log_pi_kl = torch.where(mb_mask, dist_kl.log_probs, torch.zeros_like(dist_kl.log_probs))
                        else:
                            log_pi_kl = torch.where(mb_mask, dist_s.log_probs, torch.zeros_like(dist_s.log_probs))
                        teacher_kl = torch.sum(
                            pi_teacher * (torch.log(pi_teacher.clamp_min(1e-8)) - log_pi_kl),
                            dim=-1,
                        ).mean()
                        loss = loss + cur_dp_kl * teacher_kl
                        dp_kls.append(float(teacher_kl.detach().item()))

                    if ref_agent is not None and (ref_kl_coef > 0.0 or ref_kl_open_coef > 0.0):
                        with torch.no_grad():
                            ref_logits = ref_agent.actor_head(ref_agent._encode_actor(mb_obs))
                            pi_ref = MaskedCategorical(ref_logits, mb_mask).probs
                        log_pi_s = torch.where(mb_mask, dist_s.log_probs, torch.zeros_like(dist_s.log_probs))
                        r_kl_row = torch.sum(
                            pi_ref * (torch.log(pi_ref.clamp_min(1e-8)) - log_pi_s),
                            dim=-1,
                        )
                        is_open_t = (mb_obs[:, 42] > 0.0).to(dtype=r_kl_row.dtype)
                        kl_w = is_open_t * ref_kl_open_coef + (1.0 - is_open_t) * ref_kl_coef
                        loss = loss + (kl_w * r_kl_row).mean()
                        ref_kls.append(float(r_kl_row.mean().detach().item()))

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if stage == "PPO":
                last_kl = float(np.mean(ep_kls)) if ep_kls else 0.0
                if args.target_kl is not None and last_kl > 1.5 * args.target_kl:
                    early_stop = True
                    break

        if ppo_ema_decay > 0.0 and stage == "PPO" and ppo_ema_sd is not None:
            with torch.no_grad():
                for k, v in agent.state_dict().items():
                    if ppo_ema_sd[k].is_floating_point():
                        ppo_ema_sd[k].mul_(ppo_ema_decay).add_(
                            v.detach(), alpha=1.0 - ppo_ema_decay
                        )
                    else:
                        ppo_ema_sd[k].copy_(v.detach())
        elif ppo_ema_decay > 0.0 and use_3stg and upd == cw_end:
            ppo_ema_sd = {k: v.detach().clone() for k, v in agent.state_dict().items()}

        # Explained variance & rollout diagnostics
        y_pred = b_val.detach().cpu().numpy()
        y_true = b_ret.detach().cpu().numpy()
        var_y = float(np.var(y_true))
        exp_var = float("nan") if var_y < 1e-8 else (1.0 - float(np.var(y_true - y_pred)) / var_y)

        do_eval = (
            upd == 1
            or (upd % args.eval_every == 0)
            or upd == n_updates
            or (use_3stg and (upd == bc_end or upd == cw_end))
        )
        if do_eval:
            eval_using_ema = (ppo_ema_sd is not None) and (stage == "PPO")
            live_sd: Optional[Dict[str, torch.Tensor]] = None
            if eval_using_ema:
                live_sd = {k: v.detach().clone() for k, v in agent.state_dict().items()}
                agent.load_state_dict(ppo_ema_sd)  # type: ignore[arg-type]
            dev_m = evaluate_dev_suite(agent, dev_segs, env_cfg, mask_cfg, reward_cfg, device)
            rw_sum = venv._reward_fn.summary() if venv._reward_fn is not None else {}
            elapsed = time.perf_counter() - t_start
            sps = global_step / max(elapsed, 1e-6)
            rec = {
                "upd": upd,
                "stage": stage,
                "global_step": global_step,
                "sps": round(sps, 0),
                "lr": round(cur_lr, 6),
                "ent_coef": round(cur_ent_coef, 5),
                "kl": round(last_kl, 5),
                "kl_es": early_stop,
                "dp_kl_coef": round(cur_dp_kl, 4),
                "dp_kl": round(float(np.mean(dp_kls)) if dp_kls else 0.0, 4),
                "ref_kl": round(float(np.mean(ref_kls)) if ref_kls else 0.0, 4),
                "clipfrac": round(float(np.mean(clipfracs)) if clipfracs else 0.0, 3),
                "exp_var": round(exp_var, 3) if np.isfinite(exp_var) else 0.0,
                "roll_mean_gb": round(float(rw_sum.get("mean_gb", 0.0)), 5),
                "roll_mean_burst": round(float(rw_sum.get("mean_burst", 0.0)), 5),
                "roll_be_hits": roll_be_hits,
                "roll_sl_hits": roll_sl_hits,
                "roll_be_rej": roll_be_rej,
                "dev": dev_m,
            }
            history.append(rec)
            print(
                f"  [{stage:3s} u={upd:3d}/{n_updates} step={global_step/1e6:4.2f}M sps={sps:6.0f}] "
                f"kl={last_kl:.4f}{'*' if early_stop else ' '} ev={rec['exp_var']:+.2f} "
                f"dpKL={rec['dp_kl']:.3f}({rec['dp_kl_coef']:.2f}) refKL={rec['ref_kl']:.3f} "
                f"beR={roll_be_rej:4d} | "
                f"DEV: PnL=${dev_m['total_pnl']:+6.2f} DD=${dev_m['worst_dd']:5.2f} "
                f"Pos={dev_m['pos_windows']}/{dev_m['n_windows']} Tr={dev_m['trades']:3d} "
                f"WR={dev_m['win_rate_pct']:4.1f}% RR={dev_m['rr']:.2f} "
                f"B/S={dev_m['buy_entries']}/{dev_m['sell_entries']} "
                f"H={dev_m['action_pcts']['HOLD']:4.1f}% "
                f"hold={dev_m['avg_hold_sec']:.0f}s gbR={dev_m['giveback_ratio_pct']:.0f}% "
                f"nc={int(dev_m['non_collapsed'])}",
                flush=True,
            )

            if use_3stg and bc_end > 0 and upd == bc_end:
                save_checkpoint(
                    os.path.join(seed_dir, "stage1_bc.pt"),
                    agent,
                    scaler,
                    env_cfg_dict=asdict(env_cfg),
                    mask_cfg_dict=mask_cfg.to_dict(),
                    reward_cfg_dict=reward_cfg.to_dict(),
                    seed=seed,
                    total_steps=global_step,
                    dev_metrics=dev_m,
                )

            if upd >= min_save_upd and dev_m["non_collapsed"] and dev_m["dev_score"] > best_score:
                best_score = float(dev_m["dev_score"])
                best_upd = int(upd)
                best_dev = dict(dev_m)
                save_checkpoint(
                    os.path.join(seed_dir, "best_dev.pt"),
                    agent,
                    scaler,
                    env_cfg_dict=asdict(env_cfg),
                    mask_cfg_dict=mask_cfg.to_dict(),
                    reward_cfg_dict=reward_cfg.to_dict(),
                    seed=seed,
                    total_steps=global_step,
                    dev_metrics=dev_m,
                )
            if eval_using_ema and live_sd is not None and upd < n_updates:
                agent.load_state_dict(live_sd)

    last_dev = history[-1]["dev"]
    save_checkpoint(
        os.path.join(seed_dir, "last.pt"),
        agent,
        scaler,
        env_cfg_dict=asdict(env_cfg),
        mask_cfg_dict=mask_cfg.to_dict(),
        reward_cfg_dict=reward_cfg.to_dict(),
        seed=seed,
        total_steps=global_step,
        dev_metrics=last_dev,
    )
    if not best_dev:
        best_dev = dict(last_dev)

    seed_res = {
        "seed": seed,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "best_dev_score": round(best_score, 3),
        "best_dev_upd": best_upd,
        "best_dev": best_dev,
        "last_dev": last_dev,
        "history": history,
    }
    with open(os.path.join(seed_dir, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump(seed_res, f, indent=2)
    return seed_res


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CARD-04 Offline Masked Discrete PPO Trainer")
    p.add_argument("--arch", choices=("v8_mlp", "v8_adaln"), default="v8_adaln")
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--use-aux-vol", action="store_true")
    p.add_argument("--reward-preset", choices=("R0", "R1", "R2"), default="R2")
    p.add_argument("--pnl-mode", choices=("linear", "log"), default="linear")
    p.add_argument("--lambda-dd", type=float, default=None)
    p.add_argument("--lambda-turn", type=float, default=None)
    p.add_argument("--lambda-stack", type=float, default=None)
    p.add_argument("--lambda-gb", type=float, default=None)
    p.add_argument("--gb-min-peak", type=float, default=None)
    p.add_argument("--lambda-kill", type=float, default=None)
    p.add_argument("--mtf-hard-block", type=float, default=0.45)
    p.add_argument("--max-legs", type=int, default=3)
    p.add_argument("--total-steps", type=int, default=2_000_000)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--n-steps", type=int, default=256)
    p.add_argument("--minibatch-size", type=int, default=512)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-end", type=float, default=1e-5)
    p.add_argument("--ent-start", type=float, default=0.025)
    p.add_argument("--ent-end", type=float, default=0.003)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--clip-vloss", action="store_true")
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=0.02)
    p.add_argument("--use-pes", action="store_true")
    p.add_argument("--pes-beta", type=float, default=0.0)
    p.add_argument("--pes-max-ratio", type=float, default=0.0)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--obs-noise", type=float, default=0.0)
    p.add_argument("--dp-kl-start", type=float, default=0.0)
    p.add_argument("--dp-kl-end-frac", type=float, default=0.65)
    p.add_argument("--dp-extra-cost", type=float, default=0.25)
    p.add_argument("--dp-extra-cost-atr", type=float, default=0.0)
    p.add_argument("--dp-inv-risk", type=float, default=0.0)
    p.add_argument("--dp-temp", type=float, default=0.10)
    p.add_argument("--dp-logit-adj", type=float, default=0.0)
    p.add_argument("--dp-exit-logit-adj", type=float, default=None)
    p.add_argument("--dp-gamma", type=float, default=0.9985)
    p.add_argument("--bc-updates", type=int, default=0)
    p.add_argument("--offline-bc-steps", type=int, default=0)
    p.add_argument("--obc-lr-end", type=float, default=2e-5)
    p.add_argument("--obc-ema-decay", type=float, default=0.0)
    p.add_argument("--ppo-ema-decay", type=float, default=0.0)
    p.add_argument("--bc-flat-act-share", type=float, default=0.30)
    p.add_argument("--bc-open-exit-share", type=float, default=0.35)
    p.add_argument("--bc-open-add-share", type=float, default=0.10)
    p.add_argument("--critic-warmup-updates", type=int, default=0)
    p.add_argument("--ppo-lr", type=float, default=0.0)
    p.add_argument("--ref-kl-coef", type=float, default=0.0)
    p.add_argument("--ref-kl-open-coef", type=float, default=None)
    p.add_argument("--bc-logit-reg", type=float, default=1e-3)
    p.add_argument("--bc-teacher-mix", type=float, default=0.50)
    p.add_argument("--p-random-init", type=float, default=0.20)
    p.add_argument("--episode-steps", type=int, default=1800)
    p.add_argument("--step-sec", type=int, default=2)
    p.add_argument("--base-seed", type=int, default=2026)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--eval-every", type=int, default=30)
    p.add_argument("--min-save-upd", type=int, default=15)
    p.add_argument("--no-live-l2", action="store_true")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--out-dir", type=str, default="/data/LGBM_copilot/models/v8_rl/dev_run")
    return p


def _make_reward_cfg(args: argparse.Namespace) -> RewardConfig:
    if args.reward_preset == "R0":
        rc = RewardConfig.preset_r0(pnl_mode=args.pnl_mode)
    elif args.reward_preset == "R1":
        rc = RewardConfig.preset_r1(pnl_mode=args.pnl_mode)
    else:
        rc = RewardConfig.preset_r2(pnl_mode=args.pnl_mode)
    overrides = {
        "lambda_dd": args.lambda_dd,
        "lambda_turn": args.lambda_turn,
        "lambda_stack": args.lambda_stack,
        "lambda_gb": args.lambda_gb,
        "gb_min_peak_usd": args.gb_min_peak,
        "lambda_kill": args.lambda_kill,
    }
    d = rc.to_dict()
    for k, v in overrides.items():
        if v is not None:
            d[k] = float(v)
    return RewardConfig.from_dict(d)


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[CACHE] Loading/building clean TRAIN + 6 DEV cache (schema={OBS_SCHEMA_HASH})...", flush=True)
    t0 = time.perf_counter()
    train_segs, dev_segs, scaler = load_or_build_train_dev_cache(
        include_live_l2=(not args.no_live_l2),
        embargo_sec=1800,
    )
    print(
        f"[CACHE] Ready in {time.perf_counter()-t0:.2f}s | "
        f"train_segs={len(train_segs)} ({sum(s.n_rows for s in train_segs)/3600:.2f}h) | "
        f"dev_segs={len(dev_segs)}",
        flush=True,
    )

    env_cfg = EnvConfig(
        step_sec=args.step_sec,
        episode_steps=args.episode_steps,
        max_legs=args.max_legs,
    )
    mask_cfg = MaskConfig(mtf_hard_block=args.mtf_hard_block, max_legs=args.max_legs)
    mask_cfg.apply_to_env_cfg(env_cfg)
    reward_cfg = _make_reward_cfg(args)
    _assert_training_safety(train_segs, dev_segs, env_cfg)

    dp_adv_concat: Optional[np.ndarray] = None
    bc_pools: Optional[OfflineBcPools] = None
    if args.dp_kl_start > 0.0 or args.bc_updates > 0 or args.offline_bc_steps > 0:
        t_dp = time.perf_counter()
        dp_adv_concat = compute_dp_q_tables(
            train_segs,
            env_cfg,
            dp_extra_cost_usd=args.dp_extra_cost,
            dp_gamma=args.dp_gamma,
            dp_inv_risk=args.dp_inv_risk,
            dp_extra_cost_atr=args.dp_extra_cost_atr,
        )
        print(
            f"[DP] Computed TRAIN-only Q-teacher table shape={dp_adv_concat.shape} "
            f"in {time.perf_counter()-t_dp:.2f}s "
            f"(extra_cost=${args.dp_extra_cost:.2f}, extra_atr={args.dp_extra_cost_atr:.2f}, "
            f"inv_risk={args.dp_inv_risk}, "
            f"gamma={args.dp_gamma}, temp={args.dp_temp}, "
            f"kl_start={args.dp_kl_start}, end_frac={args.dp_kl_end_frac})",
            flush=True,
        )
        if args.offline_bc_steps > 0:
            t_bp = time.perf_counter()
            bc_pools = build_offline_bc_pools(train_segs, dp_adv_concat, env_cfg, mask_cfg)
            print(
                f"[OBC-POOLS] Built in {time.perf_counter()-t_bp:.2f}s | {bc_pools.stats()}",
                flush=True,
            )

    # Spawn statistically independent seeds (torchtrade SeedSequence pattern)
    ss = np.random.SeedSequence(args.base_seed)
    seeds = [int(child.generate_state(1)[0] % (2**31 - 1)) for child in ss.spawn(args.seeds)]

    results = []
    for s in seeds:
        res = train_single_seed(
            seed=s,
            train_segs=train_segs,
            dev_segs=dev_segs,
            scaler=scaler,
            env_cfg=env_cfg,
            mask_cfg=mask_cfg,
            reward_cfg=reward_cfg,
            args=args,
            out_dir=args.out_dir,
            device=device,
            dp_adv_concat=dp_adv_concat,
            bc_pools=bc_pools,
        )
        results.append(res)

    best_pnls = [r["best_dev"]["total_pnl"] for r in results]
    best_dds = [r["best_dev"]["worst_dd"] for r in results]
    non_col = sum(1 for r in results if r["best_dev"]["non_collapsed"])
    summary = {
        "out_dir": args.out_dir,
        "obs_schema_hash": OBS_SCHEMA_HASH,
        "args": vars(args),
        "reward_cfg": reward_cfg.to_dict(),
        "mask_cfg": mask_cfg.to_dict(),
        "seeds": seeds,
        "non_collapsed_seeds": f"{non_col}/{len(seeds)}",
        "dev_pnl_median": round(float(np.median(best_pnls)), 3),
        "dev_pnl_mean": round(float(np.mean(best_pnls)), 3),
        "dev_pnl_min": round(float(np.min(best_pnls)), 3),
        "dev_pnl_max": round(float(np.max(best_pnls)), 3),
        "dev_dd_median": round(float(np.median(best_dds)), 3),
        "per_seed": [
            {
                "seed": r["seed"],
                "elapsed_sec": r["elapsed_sec"],
                "best_dev_score": r["best_dev_score"],
                "total_pnl": r["best_dev"]["total_pnl"],
                "worst_dd": r["best_dev"]["worst_dd"],
                "pos_windows": r["best_dev"]["pos_windows"],
                "trades": r["best_dev"]["trades"],
                "win_rate_pct": r["best_dev"]["win_rate_pct"],
                "rr": r["best_dev"]["rr"],
                "buy_entries": r["best_dev"]["buy_entries"],
                "sell_entries": r["best_dev"]["sell_entries"],
                "avg_hold_sec": r["best_dev"]["avg_hold_sec"],
                "avg_hold_win_sec": r["best_dev"]["avg_hold_win_sec"],
                "avg_hold_loss_sec": r["best_dev"]["avg_hold_loss_sec"],
                "mean_giveback_usd": r["best_dev"]["mean_giveback_usd"],
                "giveback_ratio_pct": r["best_dev"]["giveback_ratio_pct"],
                "hold_pct": r["best_dev"]["action_pcts"]["HOLD"],
                "non_collapsed": r["best_dev"]["non_collapsed"],
                "best_dev_upd": r["best_dev_upd"],
            }
            for r in results
        ],
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"\n=== SUMMARY ({args.out_dir}) ===\n"
        f"  non_collapsed={non_col}/{len(seeds)} | "
        f"DEV PnL median=${summary['dev_pnl_median']:+.2f} "
        f"(min=${summary['dev_pnl_min']:+.2f}, max=${summary['dev_pnl_max']:+.2f}) | "
        f"DEV DD median=${summary['dev_dd_median']:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
