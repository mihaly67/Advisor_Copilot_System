#!/usr/bin/env python3
"""
eval_v8_oos.py
==============
CARD-05 — Strict 12-Window Blind OOS Gate (`V8 RL` vs `V7B_GUERRILLA_ZERO_OB`).

Rules enforced programmatically:
  - `HOLDOUT_WINDOWS` (`H1_MEGA_VOL`..`H6_BEAR_DAY`) are strictly locked behind
    `--allow-holdout`. Without it, only `DEV` windows are loaded.
  - Zero scaler refitting: asserts all 5 checkpoints share identical `obs_schema_hash`,
    `RobustFeatureScaler` (`medians`/`scales`), and `MaskConfig`.
  - Exact canonical `EnvConfig` execution physics across 4 cost tiers:
      `BASE`           (extra_spread=0, extra_sl_slip=0  — IC $5-$15 + slip)
      `STRESS_A`       (extra_spread=3, extra_sl_slip=10 — ~$8 spread + $10 SL slip)
      `STRESS_B`       (extra_spread=5, extra_sl_slip=20 — ~$10 spread + $20 SL slip)
      `STRESS_EXTREME` (extra_spread=8, extra_sl_slip=10 — ~$13 spread + $10 SL slip)
  - Optional `--write-db` ONLY writes `exp_id` starting with `V8_RL_` (never touches
    `V7B_GUERRILLA_ZERO_OB` or any non-`V8_RL_` row).
  - Pre-committed PRIMARY verdict is evaluated on `ENS-ADD`; `ENS-MUL` and all 5
    individual seeds are also reported transparently.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import datetime
import json
import os
import sqlite3
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v8_rl import (
    DEV_BINANCE_WINDOWS,
    EnvConfig,
    HOLDOUT_WINDOWS,
    MaskConfig,
    MarketSegment,
    OBS_SCHEMA_HASH,
    RewardConfig,
    RobustFeatureScaler,
    VecBtcRlEnv,
    load_checkpoint,
    load_eval_window,
)
from btc_v8_rl.btc_rl_env import _build_obs_nb, _compute_mask_nb
from btc_v8_rl.ppo_agent import MaskedCategorical, _BaseActorCritic

DEV_LABELS: Tuple[str, ...] = tuple(DEV_BINANCE_WINDOWS.keys()) + ("6_LIVE_DEC15_L2",)
HOLDOUT_LABELS: Tuple[str, ...] = tuple(HOLDOUT_WINDOWS.keys())

COST_TIERS: Tuple[Tuple[str, float, float], ...] = (
    ("BASE", 0.0, 0.0),
    ("STRESS_A", 3.0, 10.0),
    ("STRESS_B", 5.0, 20.0),
    ("STRESS_EXTREME", 8.0, 10.0),
)

DEFAULT_DB_PATH = "/data/LGBM_copilot/lab/commander_lab.db"
V7B_EXP_ID = "V7B_GUERRILLA_ZERO_OB"
V7B_FALLBACK: Dict[str, float] = {
    "dev_pnl": 46.673,
    "dev_dd": 26.526,
    "dev_wr": 57.1,
    "dev_rr": 0.92,
    "ho_pnl": 26.009,
    "ho_dd": 14.011,
    "ho_wr": 55.4,
    "ho_rr": 0.88,
    "combined_pnl": 72.682,
}


def compute_profit_factor(win_pnls: Sequence[float], loss_pnls: Sequence[float]) -> float:
    gross_win = float(sum(p for p in win_pnls if p > 0.0))
    gross_loss = float(sum(-p for p in loss_pnls if p < 0.0))
    if gross_loss <= 1e-12:
        return 99.99 if gross_win > 0.0 else 0.0
    return round(gross_win / gross_loss, 2)


def summarize_block_from_trades(
    *,
    win_results: List[Dict[str, Any]],
    win_pnls: Sequence[float],
    loss_pnls: Sequence[float],
    holds: Sequence[float],
    win_holds: Sequence[float],
    loss_holds: Sequence[float],
    n_baskets: int,
    sum_gb_all: float,
    sum_gb25: float,
    sum_mfe25: float,
) -> Dict[str, Any]:
    tot_pnl = float(sum(w["pnl"] for w in win_results))
    worst_dd = float(max((w["max_dd"] for w in win_results), default=0.0))
    pos_windows = int(sum(1 for w in win_results if w["pnl"] > 0.0))
    n_win = len(win_results)
    trades = int(sum(w["trades"] for w in win_results))
    n_wins = int(len(win_pnls))
    buy_entries = int(sum(w["buy"] for w in win_results))
    sell_entries = int(sum(w["sell"] for w in win_results))
    be_hits = int(sum(w["be_hits"] for w in win_results))
    sl_hits = int(sum(w["sl_hits"] for w in win_results))
    avg_win = float(np.mean(win_pnls)) if win_pnls else 0.0
    avg_loss = float(np.mean(loss_pnls)) if loss_pnls else 0.0
    rr = abs(avg_win / avg_loss) if avg_loss < -1e-9 else (10.0 if avg_win > 0.0 else 0.0)
    pf = compute_profit_factor(win_pnls, loss_pnls)
    wr_pct = 100.0 * n_wins / max(1, trades)
    pd_ratio = tot_pnl / max(worst_dd, 1e-6)
    return {
        "total_pnl": round(tot_pnl, 3),
        "worst_dd": round(worst_dd, 3),
        "pnl_over_dd": round(pd_ratio, 3),
        "pos_windows": pos_windows,
        "n_windows": n_win,
        "trades": trades,
        "wr_pct": round(wr_pct, 1),
        "pf": round(pf, 2),
        "avg_win": round(avg_win, 3),
        "avg_loss": round(avg_loss, 3),
        "rr": round(rr, 2),
        "buy_entries": buy_entries,
        "sell_entries": sell_entries,
        "be_hits": be_hits,
        "sl_hits": sl_hits,
        "avg_hold_sec": round(float(np.mean(holds)) if holds else 0.0, 1),
        "avg_hold_win_sec": round(float(np.mean(win_holds)) if win_holds else 0.0, 1),
        "avg_hold_loss_sec": round(float(np.mean(loss_holds)) if loss_holds else 0.0, 1),
        "mean_giveback_usd": round(float(sum_gb_all / max(1, n_baskets)), 4),
        "giveback_ratio_pct": round(100.0 * sum_gb25 / sum_mfe25, 1) if sum_mfe25 > 1e-9 else 0.0,
        "windows": win_results,
    }


def load_v7b_baseline(db_path: str = DEFAULT_DB_PATH) -> Dict[str, float]:
    if not os.path.isfile(db_path):
        return dict(V7B_FALLBACK)
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = con.cursor()
        cur.execute(
            "SELECT dev_pnl, dev_dd, dev_wr, dev_rr, ho_pnl, ho_dd, ho_wr, ho_rr, combined_pnl "
            "FROM experiments WHERE exp_id = ?",
            (V7B_EXP_ID,),
        )
        row = cur.fetchone()
    finally:
        con.close()
    if row is None:
        return dict(V7B_FALLBACK)
    keys = (
        "dev_pnl",
        "dev_dd",
        "dev_wr",
        "dev_rr",
        "ho_pnl",
        "ho_dd",
        "ho_wr",
        "ho_rr",
        "combined_pnl",
    )
    return {k: float(v) for k, v in zip(keys, row)}


def load_ensemble_checkpoints(
    model_dir: str,
    ckpt_name: str = "last.pt",
) -> Tuple[List[int], List[_BaseActorCritic], RobustFeatureScaler, MaskConfig, Dict[str, Any]]:
    summary_path = os.path.join(model_dir, "summary.json")
    with open(summary_path, "r", encoding="utf-8") as f:
        sm = json.load(f)
    seeds: List[int] = [int(s) for s in sm["seeds"]]
    assert seeds, f"No seeds found in {summary_path}"

    agents: List[_BaseActorCritic] = []
    ref_scaler: Optional[RobustFeatureScaler] = None
    ref_mask_dict: Optional[Dict[str, Any]] = None
    ref_schema: Optional[str] = None
    ref_env_dict: Optional[Dict[str, Any]] = None

    for s in seeds:
        ckpt_path = os.path.join(model_dir, f"seed_{s}", ckpt_name)
        assert os.path.isfile(ckpt_path), f"Missing checkpoint: {ckpt_path}"
        ag, sc, meta = load_checkpoint(ckpt_path, device="cpu", verify_schema=True)
        ag.eval()
        schema = str(meta.get("obs_schema_hash", OBS_SCHEMA_HASH))
        m_dict = dict(meta["mask_cfg_dict"])
        e_dict = dict(meta.get("env_cfg_dict", {}))
        if ref_scaler is None:
            ref_scaler = sc
            ref_mask_dict = m_dict
            ref_schema = schema
            ref_env_dict = e_dict
        else:
            assert schema == ref_schema, f"Schema mismatch on seed {s}: {schema} != {ref_schema}"
            assert np.allclose(sc.medians, ref_scaler.medians, atol=1e-7), (
                f"Scaler median mismatch on seed {s}"
            )
            assert np.allclose(sc.scales, ref_scaler.scales, atol=1e-7), (
                f"Scaler scale mismatch on seed {s}"
            )
            assert m_dict == ref_mask_dict, (
                f"MaskConfig mismatch on seed {s}: {m_dict} != {ref_mask_dict}"
            )
        agents.append(ag)

    assert ref_scaler is not None and ref_mask_dict is not None
    mask_cfg = MaskConfig.from_dict(ref_mask_dict)
    meta_out = {
        "obs_schema_hash": ref_schema,
        "env_cfg": ref_env_dict or {},
        "mask_cfg": ref_mask_dict,
        "ckpt_name": ckpt_name,
        "seeds": seeds,
    }
    return seeds, agents, ref_scaler, mask_cfg, meta_out


@torch.no_grad()
def evaluate_segments_ensemble(
    agents: Sequence[_BaseActorCritic],
    segments: Sequence[MarketSegment],
    env_cfg: EnvConfig,
    mask_cfg: MaskConfig,
    mode: str = "ADD",
) -> Dict[str, Any]:
    """
    Deterministic 1-thread CPU evaluation of 1 or K agents (`ADD` = mean Boltzmann probs,
    `MUL` = sum log Boltzmann probs) across `segments` with zero auto-reset.
    """
    assert agents, "agents must be non-empty"
    assert segments, "segments must be non-empty"
    assert mode in ("ADD", "MUL"), f"Invalid ensemble mode: {mode}"

    n_win = len(segments)
    ev = EnvConfig(**asdict(env_cfg))
    ev.eval_mode = True
    ev.eod_close_on_truncation = True
    ev.dd_kill_usd = 1e9
    ev.episode_steps = 200_000
    mask_cfg.apply_to_env_cfg(ev)

    rcfg = RewardConfig.preset_r2()
    vv = VecBtcRlEnv(segments, num_envs=n_win, cfg=ev, reward_cfg=rcfg, mask_cfg=mask_cfg, seed=0)
    vv.reset()
    off = 0
    for e, seg in enumerate(segments):
        idx = off + int(seg.eval_start_idx)
        end = off + int(seg.eval_end_idx)
        vv.idx_cur[e] = idx
        vv.end_idx[e] = end
        vv.step_count[e] = 0
        vv.n_open[e] = 0
        vv.pos_side[e].fill(0)
        vv.pos_entry[e].fill(0.0)
        vv.pos_sl[e].fill(0.0)
        vv.pos_sl_active[e].fill(False)
        vv.pos_be_locked[e].fill(False)
        vv.pos_open_ts[e].fill(0.0)
        vv.pos_pnl[e].fill(0.0)
        vv.balance[e] = ev.initial_equity
        vv.realized_pnl[e] = 0.0
        vv.floating_pnl[e] = 0.0
        vv.peak_equity[e] = ev.initial_equity
        vv.ep_dd[e] = 0.0
        vv.basket_realized[e] = 0.0
        vv.basket_mfe_usd[e] = 0.0
        vv.prev_gb_usd[e] = 0.0
        vv.cooldown_until[e] = 0.0
        vv.sl_cd_buy_until[e] = 0.0
        vv.sl_cd_sell_until[e] = 0.0
        hx = 0.5 * ev.extra_spread_usd
        bk = float(vv._bid[idx] - hx)
        ak = float(vv._ask[idx] + hx)
        _compute_mask_nb(
            float(vv._ts[idx]), bk, ak, ak - bk,
            float(vv._atr_m1_f[idx]), float(vv._mtf_signed[idx]),
            0, vv.pos_side[e], vv.pos_entry[e], vv.pos_be_locked[e],
            vv.pos_open_ts[e], vv.pos_pnl[e], vv.balance[e], 0.0, 0.0,
            0.0, 0.0, 0.0,
            ev.max_legs, ev.lot_unit, ev.contract_size, ev.usd_per_pt_001,
            ev.leverage, ev.dd_kill_usd, ev.be_trigger_min_pts, ev.be_trigger_atr_mult,
            ev.mtf_hard_block, ev.max_spread_pts, ev.dd_budget_floor,
            ev.min_scale_gap_sec, ev.anti_martingale_atr_mult, ev.slip_entry_fixed,
            ev.commission_per_leg, vv.masks_buf[e],
        )
        _build_obs_nb(
            vv._market_feats[idx], float(vv._ts[idx]), bk, ak,
            float(vv._atr_m1_f[idx]), float(vv._mtf_signed[idx]),
            0, vv.pos_side[e], vv.pos_sl[e], vv.pos_be_locked[e],
            vv.pos_open_ts[e], vv.pos_pnl[e], 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
            ev.max_legs, ev.usd_per_pt_001, ev.dd_kill_usd, ev.cooldown_sec, vv.obs_buf[e],
        )
        off += seg.n_rows

    vv._reset_one = lambda e: None
    fin = np.zeros(n_win, dtype=np.bool_)
    prev_op = np.zeros(n_win, dtype=np.int64)
    fp = np.zeros(n_win, dtype=np.float64)
    fd = np.zeros(n_win, dtype=np.float64)
    wt = np.zeros(n_win, dtype=np.int64)
    ww = np.zeros(n_win, dtype=np.int64)
    wb = np.zeros(n_win, dtype=np.int64)
    ws = np.zeros(n_win, dtype=np.int64)
    w_be = np.zeros(n_win, dtype=np.int64)
    w_sl = np.zeros(n_win, dtype=np.int64)
    w_win_pnls: List[List[float]] = [[] for _ in range(n_win)]
    w_loss_pnls: List[List[float]] = [[] for _ in range(n_win)]
    w_gb_sum = np.zeros(n_win, dtype=np.float64)
    w_gb25_sum = np.zeros(n_win, dtype=np.float64)
    w_mfe25_sum = np.zeros(n_win, dtype=np.float64)

    all_win_pnls: List[float] = []
    all_loss_pnls: List[float] = []
    holds: List[float] = []
    win_holds: List[float] = []
    loss_holds: List[float] = []
    n_baskets = 0
    sum_gb_all = 0.0
    sum_gb25 = 0.0
    sum_mfe25 = 0.0

    obs_np = vv.obs_buf.copy()
    mask_np = vv.masks_buf.copy()

    while not bool(fin.all()):
        ot = torch.from_numpy(obs_np)
        mt = torch.from_numpy(mask_np)
        if len(agents) == 1:
            logits = agents[0].actor_head(agents[0]._encode_actor(ot))
            acts = MaskedCategorical(logits, mt).mode().numpy()
        else:
            probs = [MaskedCategorical(a.actor_head(a._encode_actor(ot)), mt).probs for a in agents]
            if mode == "ADD":
                comb = sum(probs) / float(len(probs))
            else:
                comb = sum(torch.log(p.clamp_min(1e-12)) for p in probs)
            acts = torch.argmax(torch.where(mt, comb, torch.full_like(comb, -1e9)), dim=-1).numpy()

        active = np.flatnonzero(~fin)
        before_ts = {int(e): vv.pos_open_ts[int(e), : int(vv.n_open[int(e)])].copy() for e in active}
        acts[fin] = 0
        obs_np, _, tm, tr, mask_np, _ = vv.step(acts)
        mb = vv.metrics_buf
        for e in active:
            ei = int(e)
            cur = int(vv.n_open[ei])
            was = int(prev_op[ei])
            if acts[ei] == 1 and cur > was:
                wb[ei] += 1
            elif acts[ei] == 2 and cur > was:
                ws[ei] += 1
            if was > 0 and cur == 0:
                step_gb = float(mb[ei, 8])
                step_mfe = float(mb[ei, 9])
                n_baskets += 1
                sum_gb_all += step_gb
                w_gb_sum[ei] += step_gb
                if step_mfe >= 0.25:
                    sum_mfe25 += step_mfe
                    sum_gb25 += step_gb
                    w_mfe25_sum[ei] += step_mfe
                    w_gb25_sum[ei] += step_gb
            prev_op[ei] = cur
            w_be[ei] += int(mb[ei, 12])
            w_sl[ei] += int(mb[ei, 13])
            c_cnt = int(mb[ei, 11])
            if c_cnt > 0:
                cur_ts = float(vv._ts[int(vv.idx_cur[ei])])
                rem = list(vv.pos_open_ts[ei, :cur])
                closed_ts: List[float] = []
                for ts_b in before_ts[ei]:
                    tf = float(ts_b)
                    hit = -1
                    for j, tr_ in enumerate(rem):
                        if float(tr_) == tf:
                            hit = j
                            break
                    if hit >= 0:
                        rem.pop(hit)
                    else:
                        closed_ts.append(tf)
                while len(closed_ts) < c_cnt:
                    closed_ts.append(cur_ts - 0.5 * ev.step_sec)
                pl = float(mb[ei, 10]) / float(c_cnt)
                for idx_c in range(c_cnt):
                    wt[ei] += 1
                    hs = max(0.0, cur_ts - closed_ts[idx_c])
                    holds.append(hs)
                    if pl >= 0.0:
                        ww[ei] += 1
                        all_win_pnls.append(pl)
                        w_win_pnls[ei].append(pl)
                        win_holds.append(hs)
                    else:
                        all_loss_pnls.append(pl)
                        w_loss_pnls[ei].append(pl)
                        loss_holds.append(hs)
            if tm[ei] or tr[ei]:
                fin[ei] = True
                fp[ei] = float(vv.balance[ei] + vv.floating_pnl[ei] - ev.initial_equity)
                fd[ei] = float(vv.ep_dd[ei])

    win_results: List[Dict[str, Any]] = []
    for e, seg in enumerate(segments):
        aw_e = float(np.mean(w_win_pnls[e])) if w_win_pnls[e] else 0.0
        al_e = float(np.mean(w_loss_pnls[e])) if w_loss_pnls[e] else 0.0
        rr_e = abs(aw_e / al_e) if al_e < -1e-9 else (10.0 if aw_e > 0.0 else 0.0)
        gb_r_e = (100.0 * w_gb25_sum[e] / w_mfe25_sum[e]) if w_mfe25_sum[e] > 1e-9 else 0.0
        win_results.append({
            "label": seg.name,
            "day": seg.day,
            "is_holdout": bool(seg.is_holdout),
            "pnl": round(float(fp[e]), 3),
            "max_dd": round(float(fd[e]), 3),
            "pnl_over_dd": round(float(fp[e]) / max(float(fd[e]), 1e-6), 3),
            "trades": int(wt[e]),
            "wr_pct": round(100.0 * int(ww[e]) / max(1, int(wt[e])), 1),
            "pf": compute_profit_factor(w_win_pnls[e], w_loss_pnls[e]),
            "avg_win": round(aw_e, 3),
            "avg_loss": round(al_e, 3),
            "rr": round(rr_e, 2),
            "buy": int(wb[e]),
            "sell": int(ws[e]),
            "be_hits": int(w_be[e]),
            "sl_hits": int(w_sl[e]),
            "giveback_ratio_pct": round(float(gb_r_e), 1),
        })

    return summarize_block_from_trades(
        win_results=win_results,
        win_pnls=all_win_pnls,
        loss_pnls=all_loss_pnls,
        holds=holds,
        win_holds=win_holds,
        loss_holds=loss_holds,
        n_baskets=n_baskets,
        sum_gb_all=sum_gb_all,
        sum_gb25=sum_gb25,
        sum_mfe25=sum_mfe25,
    )


def decide_go_nogo(
    base_dev: Dict[str, Any],
    base_ho: Dict[str, Any],
    stress_a_dev: Dict[str, Any],
    stress_a_ho: Dict[str, Any],
    stress_b_dev: Dict[str, Any],
    stress_b_ho: Dict[str, Any],
    v7b: Dict[str, float],
) -> Dict[str, Any]:
    """
    Exact CARD-05 DoD decision gate:
      1. `cond_combined`: combined 12w PnL > V7B combined AND Holdout 6w PnL > 0
      2. `cond_risk`:     Holdout DD <= V7B HO DD  OR  strictly higher P&L/DD on BOTH blocks
      3. `cond_stress_a`: STRESS_A (+$3 spread / +$10 SL slip) combined > 0 AND HO > 0
      4. `cond_stress_b`: STRESS_B (+$5 spread / +$20 SL slip) combined > 0 AND HO > 0
    """
    comb_base = float(base_dev["total_pnl"]) + float(base_ho["total_pnl"])
    comb_sa = float(stress_a_dev["total_pnl"]) + float(stress_a_ho["total_pnl"])
    comb_sb = float(stress_b_dev["total_pnl"]) + float(stress_b_ho["total_pnl"])

    v7b_dev_pd = float(v7b["dev_pnl"]) / max(float(v7b["dev_dd"]), 1e-6)
    v7b_ho_pd = float(v7b["ho_pnl"]) / max(float(v7b["ho_dd"]), 1e-6)
    v8_dev_pd = float(base_dev["total_pnl"]) / max(float(base_dev["worst_dd"]), 1e-6)
    v8_ho_pd = float(base_ho["total_pnl"]) / max(float(base_ho["worst_dd"]), 1e-6)

    cond_combined = (comb_base > float(v7b["combined_pnl"])) and (float(base_ho["total_pnl"]) > 0.0)
    cond_risk_dd = float(base_ho["worst_dd"]) <= float(v7b["ho_dd"])
    cond_risk_dual_pd = (v8_dev_pd > v7b_dev_pd) and (v8_ho_pd > v7b_ho_pd)
    cond_risk = cond_risk_dd or cond_risk_dual_pd
    cond_stress_a = (comb_sa > 0.0) and (float(stress_a_ho["total_pnl"]) > 0.0)
    cond_stress_b = (comb_sb > 0.0) and (float(stress_b_ho["total_pnl"]) > 0.0)

    is_go = bool(cond_combined and cond_risk and cond_stress_a and cond_stress_b)
    return {
        "verdict": "GO" if is_go else "NO-GO",
        "combined_base_pnl": round(comb_base, 3),
        "combined_stress_a_pnl": round(comb_sa, 3),
        "combined_stress_b_pnl": round(comb_sb, 3),
        "v7b_dev_pd": round(v7b_dev_pd, 3),
        "v7b_ho_pd": round(v7b_ho_pd, 3),
        "v8_dev_pd": round(v8_dev_pd, 3),
        "v8_ho_pd": round(v8_ho_pd, 3),
        "conditions": {
            "cond_combined_gt_v7b_and_ho_pos": bool(cond_combined),
            "cond_risk_ho_dd_or_dual_pd": bool(cond_risk),
            "cond_risk_ho_dd_le_v7b": bool(cond_risk_dd),
            "cond_risk_dual_pd_gt_v7b": bool(cond_risk_dual_pd),
            "cond_stress_a_comb_and_ho_pos": bool(cond_stress_a),
            "cond_stress_b_comb_and_ho_pos": bool(cond_stress_b),
        },
    }


def save_experiment_to_db(
    *,
    db_path: str,
    exp_id: str,
    description: str,
    dev_block: Dict[str, Any],
    ho_block: Dict[str, Any],
    tests_pass: int,
    verdict_str: str,
) -> None:
    assert exp_id.startswith("V8_RL_"), f"Refusing to write non-V8_RL_ exp_id: {exp_id}"
    assert exp_id != V7B_EXP_ID, "FATAL: refusing to overwrite V7B baseline!"
    created_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    combined_pnl = round(float(dev_block["total_pnl"]) + float(ho_block["total_pnl"]), 3)
    con = sqlite3.connect(db_path)
    try:
        con.execute(
            """
            INSERT INTO experiments (
                exp_id, created_utc, description,
                dev_pnl, dev_dd, dev_wr, dev_rr,
                ho_pnl, ho_dd, ho_wr, ho_rr,
                combined_pnl, tests_pass, verdict
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(exp_id) DO UPDATE SET
                created_utc=excluded.created_utc,
                description=excluded.description,
                dev_pnl=excluded.dev_pnl,
                dev_dd=excluded.dev_dd,
                dev_wr=excluded.dev_wr,
                dev_rr=excluded.dev_rr,
                ho_pnl=excluded.ho_pnl,
                ho_dd=excluded.ho_dd,
                ho_wr=excluded.ho_wr,
                ho_rr=excluded.ho_rr,
                combined_pnl=excluded.combined_pnl,
                tests_pass=excluded.tests_pass,
                verdict=excluded.verdict
            """,
            (
                exp_id,
                created_utc,
                description,
                float(dev_block["total_pnl"]),
                float(dev_block["worst_dd"]),
                float(dev_block["wr_pct"]),
                float(dev_block["rr"]),
                float(ho_block["total_pnl"]),
                float(ho_block["worst_dd"]),
                float(ho_block["wr_pct"]),
                float(ho_block["rr"]),
                combined_pnl,
                int(tests_pass),
                verdict_str,
            ),
        )
        con.commit()
    finally:
        con.close()


def _print_window_table(title: str, dev_b: Dict[str, Any], ho_b: Optional[Dict[str, Any]]) -> None:
    print(f"\n=== {title} ===")
    print(
        f"  {'WINDOW':16s} | {'P&L':>8s} | {'MaxDD':>7s} | {'P/D':>6s} | "
        f"{'WR%':>5s} | {'PF':>5s} | {'Tr':>3s} | {'B/S':>7s} | {'AvgW/AvgL':>12s} | {'BE/SL':>5s} | {'gbR%':>5s}"
    )
    print("  " + "-" * 107)
    for w in dev_b["windows"]:
        print(
            f"  {w['label']:16s} | ${w['pnl']:+7.2f} | ${w['max_dd']:6.2f} | {w['pnl_over_dd']:+6.2f} | "
            f"{w['wr_pct']:5.1f} | {w['pf']:5.2f} | {w['trades']:3d} | "
            f"{w['buy']:3d}/{w['sell']:<3d} | {w['avg_win']:+5.2f}/{w['avg_loss']:+6.2f} | "
            f"{w['be_hits']:2d}/{w['sl_hits']:<2d} | {w['giveback_ratio_pct']:5.1f}"
        )
    print(
        f"  {'DEV-6w TOTAL':16s} | ${dev_b['total_pnl']:+7.2f} | ${dev_b['worst_dd']:6.2f} | "
        f"{dev_b['pnl_over_dd']:+6.2f} | {dev_b['wr_pct']:5.1f} | {dev_b['pf']:5.2f} | "
        f"{dev_b['trades']:3d} | {dev_b['buy_entries']:3d}/{dev_b['sell_entries']:<3d} | "
        f"{dev_b['avg_win']:+5.2f}/{dev_b['avg_loss']:+6.2f} | "
        f"{dev_b['be_hits']:2d}/{dev_b['sl_hits']:<2d} | {dev_b['giveback_ratio_pct']:5.1f} "
        f"(pos={dev_b['pos_windows']}/{dev_b['n_windows']}, hold={dev_b['avg_hold_sec']:.0f}s)"
    )
    if ho_b is not None:
        print("  " + "-" * 107)
        for w in ho_b["windows"]:
            print(
                f"  {w['label']:16s} | ${w['pnl']:+7.2f} | ${w['max_dd']:6.2f} | {w['pnl_over_dd']:+6.2f} | "
                f"{w['wr_pct']:5.1f} | {w['pf']:5.2f} | {w['trades']:3d} | "
                f"{w['buy']:3d}/{w['sell']:<3d} | {w['avg_win']:+5.2f}/{w['avg_loss']:+6.2f} | "
                f"{w['be_hits']:2d}/{w['sl_hits']:<2d} | {w['giveback_ratio_pct']:5.1f}"
            )
        print(
            f"  {'HOLDOUT-6w TOT':16s} | ${ho_b['total_pnl']:+7.2f} | ${ho_b['worst_dd']:6.2f} | "
            f"{ho_b['pnl_over_dd']:+6.2f} | {ho_b['wr_pct']:5.1f} | {ho_b['pf']:5.2f} | "
            f"{ho_b['trades']:3d} | {ho_b['buy_entries']:3d}/{ho_b['sell_entries']:<3d} | "
            f"{ho_b['avg_win']:+5.2f}/{ho_b['avg_loss']:+6.2f} | "
            f"{ho_b['be_hits']:2d}/{ho_b['sl_hits']:<2d} | {ho_b['giveback_ratio_pct']:5.1f} "
            f"(pos={ho_b['pos_windows']}/{ho_b['n_windows']}, hold={ho_b['avg_hold_sec']:.0f}s)"
        )
        comb = dev_b["total_pnl"] + ho_b["total_pnl"]
        print(f"  {'COMBINED-12w':16s} | ${comb:+7.2f} | worstDD=${max(dev_b['worst_dd'], ho_b['worst_dd']):6.2f}")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CARD-05 12-Window Blind OOS Gate vs V7B")
    p.add_argument(
        "--model-dir",
        type=str,
        default="/data/LGBM_copilot/models/v8_rl/p11_obc_ema_5s",
    )
    p.add_argument("--ckpt-name", type=str, default="last.pt")
    p.add_argument("--allow-holdout", action="store_true")
    p.add_argument("--write-db", action="store_true")
    p.add_argument("--db-path", type=str, default=DEFAULT_DB_PATH)
    p.add_argument("--exp-id-prefix", type=str, default="V8_RL_P11_OBC_EMA")
    p.add_argument("--tests-pass", type=int, default=24)
    p.add_argument("--out-json", type=str, default=None)
    return p


def main() -> None:
    torch.set_num_threads(1)
    args = build_arg_parser().parse_args()
    t0 = time.perf_counter()

    seeds, agents, scaler, mask_cfg, meta = load_ensemble_checkpoints(
        args.model_dir, ckpt_name=args.ckpt_name
    )
    v7b = load_v7b_baseline(args.db_path)
    print(
        f"[LOAD] model_dir={args.model_dir} ckpt={args.ckpt_name} seeds={len(seeds)} "
        f"max_legs={mask_cfg.max_legs} schema={meta['obs_schema_hash']} allow_holdout={args.allow_holdout}",
        flush=True,
    )
    print(
        f"[V7B]  DEV=${v7b['dev_pnl']:+.3f} (DD=${v7b['dev_dd']:.3f}, P/D={v7b['dev_pnl']/v7b['dev_dd']:.3f}) | "
        f"HO=${v7b['ho_pnl']:+.3f} (DD=${v7b['ho_dd']:.3f}, P/D={v7b['ho_pnl']/v7b['ho_dd']:.3f}) | "
        f"Combined=${v7b['combined_pnl']:+.3f}",
        flush=True,
    )

    dev_segs = [load_eval_window(lbl, scaler, allow_holdout=False) for lbl in DEV_LABELS]
    ho_segs: Optional[List[MarketSegment]] = None
    if args.allow_holdout:
        ho_segs = [load_eval_window(lbl, scaler, allow_holdout=True) for lbl in HOLDOUT_LABELS]

    print(
        f"[DATA] Loaded {len(dev_segs)} DEV windows"
        + (f" + {len(ho_segs)} BLIND HOLDOUT windows" if ho_segs is not None else " (HOLDOUT LOCKED)")
        + f" in {time.perf_counter()-t0:.2f}s",
        flush=True,
    )

    # Evaluate ENS-ADD (PRIMARY) and ENS-MUL across all 4 cost tiers
    results_ens: Dict[str, Dict[str, Any]] = {"ADD": {}, "MUL": {}}
    for mode in ("ADD", "MUL"):
        for tier_name, ex_spr, ex_sl in COST_TIERS:
            ec = EnvConfig(
                step_sec=2,
                episode_steps=200_000,
                max_legs=mask_cfg.max_legs,
                extra_spread_usd=ex_spr,
                extra_sl_slip_pts=ex_sl,
            )
            mask_cfg.apply_to_env_cfg(ec)
            b_dev = evaluate_segments_ensemble(agents, dev_segs, ec, mask_cfg, mode=mode)
            b_ho = (
                evaluate_segments_ensemble(agents, ho_segs, ec, mask_cfg, mode=mode)
                if ho_segs is not None
                else None
            )
            results_ens[mode][tier_name] = {
                "extra_spread_usd": ex_spr,
                "extra_sl_slip_pts": ex_sl,
                "dev": b_dev,
                "holdout": b_ho,
            }
            if tier_name == "BASE":
                _print_window_table(f"ENS-{mode} BASE (canonical IC $5-$15 + slip)", b_dev, b_ho)
            else:
                ho_s = (
                    f" | HO ${b_ho['total_pnl']:+7.2f} DD=${b_ho['worst_dd']:5.2f} "
                    f"P/D={b_ho['pnl_over_dd']:+.2f} pos={b_ho['pos_windows']}/6 | "
                    f"COMB=${b_dev['total_pnl']+b_ho['total_pnl']:+7.2f}"
                    if b_ho is not None
                    else ""
                )
                print(
                    f"  [ENS-{mode} {tier_name:14s} +${ex_spr:.0f}spr/+${ex_sl:.0f}sl] "
                    f"DEV ${b_dev['total_pnl']:+7.2f} DD=${b_dev['worst_dd']:5.2f} "
                    f"P/D={b_dev['pnl_over_dd']:+.2f} pos={b_dev['pos_windows']}/6{ho_s}",
                    flush=True,
                )

    # Parity self-check against CARD-04 dev_5seed_audit.json if present
    audit_path = os.path.join(args.model_dir, "dev_5seed_audit.json")
    parity_diff_usd: Optional[float] = None
    if os.path.isfile(audit_path):
        with open(audit_path, "r", encoding="utf-8") as f:
            c4_audit = json.load(f)
        exp_pnl = float(c4_audit["ensembles"]["ADD"]["dev"]["total_pnl"])
        got_pnl = float(results_ens["ADD"]["BASE"]["dev"]["total_pnl"])
        parity_diff_usd = round(abs(got_pnl - exp_pnl), 4)
        print(
            f"\n[PARITY] DEV-6w ENS-ADD vs CARD-04 audit: got=${got_pnl:+.3f} vs exp=${exp_pnl:+.3f} "
            f"(diff=${parity_diff_usd:.4f})",
            flush=True,
        )
        assert parity_diff_usd <= 0.05, (
            f"DEV parity drift detected! got={got_pnl} vs audit={exp_pnl} (diff={parity_diff_usd})"
        )

    # Individual 5 seeds on BASE (transparency — zero hidden variance!)
    per_seed_base: List[Dict[str, Any]] = []
    ec_base = EnvConfig(step_sec=2, episode_steps=200_000, max_legs=mask_cfg.max_legs)
    mask_cfg.apply_to_env_cfg(ec_base)
    print("\n=== INDIVIDUAL 5 SEEDS (BASE) ===")
    for s, ag in zip(seeds, agents):
        sd_dev = evaluate_segments_ensemble([ag], dev_segs, ec_base, mask_cfg, mode="ADD")
        sd_ho = (
            evaluate_segments_ensemble([ag], ho_segs, ec_base, mask_cfg, mode="ADD")
            if ho_segs is not None
            else None
        )
        per_seed_base.append({"seed": s, "dev": sd_dev, "holdout": sd_ho})
        ho_s = (
            f" | HO ${sd_ho['total_pnl']:+7.2f} DD=${sd_ho['worst_dd']:5.2f} P/D={sd_ho['pnl_over_dd']:+.2f} "
            f"pos={sd_ho['pos_windows']}/6 | COMB=${sd_dev['total_pnl']+sd_ho['total_pnl']:+7.2f}"
            if sd_ho is not None
            else ""
        )
        print(
            f"  seed={s:10d} | DEV ${sd_dev['total_pnl']:+7.2f} DD=${sd_dev['worst_dd']:5.2f} "
            f"P/D={sd_dev['pnl_over_dd']:+.2f} pos={sd_dev['pos_windows']}/6{ho_s}",
            flush=True,
        )

    # GO / NO-GO decisions
    decisions: Dict[str, Any] = {}
    if ho_segs is not None:
        for mode in ("ADD", "MUL"):
            decisions[mode] = decide_go_nogo(
                base_dev=results_ens[mode]["BASE"]["dev"],
                base_ho=results_ens[mode]["BASE"]["holdout"],
                stress_a_dev=results_ens[mode]["STRESS_A"]["dev"],
                stress_a_ho=results_ens[mode]["STRESS_A"]["holdout"],
                stress_b_dev=results_ens[mode]["STRESS_B"]["dev"],
                stress_b_ho=results_ens[mode]["STRESS_B"]["holdout"],
                v7b=v7b,
            )
            d = decisions[mode]
            print(
                f"\n=== VERDICT ENS-{mode}{' (PRIMARY)' if mode=='ADD' else ''}: {d['verdict']} ===\n"
                f"  Combined BASE: ${d['combined_base_pnl']:+.3f} vs V7B ${v7b['combined_pnl']:+.3f}\n"
                f"  DEV P/D: {d['v8_dev_pd']:+.3f} vs V7B {d['v7b_dev_pd']:+.3f} | "
                f"HO P/D: {d['v8_ho_pd']:+.3f} vs V7B {d['v7b_ho_pd']:+.3f}\n"
                f"  STRESS_A comb: ${d['combined_stress_a_pnl']:+.3f} | "
                f"STRESS_B comb: ${d['combined_stress_b_pnl']:+.3f}\n"
                f"  Conditions: {d['conditions']}",
                flush=True,
            )

        if args.write_db:
            for mode in ("ADD", "MUL"):
                exp_id = f"{args.exp_id_prefix}_ENS_{mode}"
                b_dev = results_ens[mode]["BASE"]["dev"]
                b_ho = results_ens[mode]["BASE"]["holdout"]
                dec = decisions[mode]
                v_str = (
                    f"{dec['verdict']} (CARD-05 12w: Dev ${b_dev['total_pnl']:+.2f}/DD ${b_dev['worst_dd']:.2f}, "
                    f"HO ${b_ho['total_pnl']:+.2f}/DD ${b_ho['worst_dd']:.2f}, "
                    f"Comb ${dec['combined_base_pnl']:+.2f}, SA ${dec['combined_stress_a_pnl']:+.2f}, "
                    f"SB ${dec['combined_stress_b_pnl']:+.2f})"
                )
                desc = (
                    f"v8 RL p11_obc_ema_5s ENS-{mode} (5-seed AdaLN H=128 L2, DP c=0.25+1.20*ATR ir=0.0015, "
                    f"OBC-EMA 3000s, zero DEV peek)"
                )
                save_experiment_to_db(
                    db_path=args.db_path,
                    exp_id=exp_id,
                    description=desc,
                    dev_block=b_dev,
                    ho_block=b_ho,
                    tests_pass=args.tests_pass,
                    verdict_str=v_str,
                )
                print(f"[DB] Upserted {exp_id} -> {args.db_path}", flush=True)

    out_json = args.out_json or os.path.join(args.model_dir, "blind_oos_12w_report.json")
    report = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "model_dir": args.model_dir,
        "ckpt_name": args.ckpt_name,
        "allow_holdout": bool(args.allow_holdout),
        "primary_candidate": "ENS-ADD",
        "meta": meta,
        "v7b_baseline": v7b,
        "parity_diff_usd_vs_card04": parity_diff_usd,
        "ensembles": results_ens,
        "per_seed_base": per_seed_base,
        "decisions": decisions,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[SAVED] {out_json} (elapsed={report['elapsed_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
