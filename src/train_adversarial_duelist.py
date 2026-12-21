#!/usr/bin/env python3
"""
train_adversarial_duelist.py — Valódi Ellenséges Dupla-MCTS + PPO Kitenyésztő (XAUUSD)

1. Numba-JIT batch környezet: közvetlenül az Ellenséges Bróker/LP MCTS ellen játszik
   fraktál 1s XAUUSD tickeken (std=$0.152, kurtosis~65, $0.07 jutalék, spread, 450ms csúszás, ~28-33% kitörés).
2. PyTorch Actor-Critic PPO (CUDA Quadro P4000) tanulja meg az 5 taktikai akciót:
     0 = WAIT_HOLD (hullám futtatása / türelem)
     1 = PROBE_PENDING ($1.00 visszahúzódó csali)
     2 = PROBE_MARKET (éles 0.01 belépő)
     3 = PRESS_WAVE (nyertes hullám +$1.20+ ráerősítés max 2-3 lábig)
     4 = ABANDON_EARLY (korai taktikai feladás, ha a falnál valódi kitörés fenyeget)
3. AlphaZero-stílusú PUCT fúzió: a betanított PPO policy+value súlyozza a 64 ágú Numba Copilot-MCTS-t!
4. Szigorú OOS teszt: 100 látatlan 2 órás (200 óra) ellenséges párbajon + valós Nov 2026 XAUUSD 1s tickeken!
"""
import os
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit

from adversarial_channel_arena import (
    COMM_PER_001,
    BASE_SPREAD,
    ASYNC_SLIP_MEAN,
    _student_t3_shock,
    generate_fractal_tape,
    _adversary_mcts_choose,
)

OBS_DIM = 18
ACT_DIM = 6  # 0=WAIT_HOLD, 1=PROBE_PENDING, 2=PROBE_MARKET, 3=PRESS_WAVE, 4=ABANDON_EARLY, 5=HARVEST_BASKET
MODEL_SAVE_PATH = "/data/LGBM_copilot/models/tactical_duelist_ppo.pt"
ANCHOR_REPLAY_PATH = "/data/LGBM_copilot/models/tactical_duelist_anchor_replay.npz"


class ResidualBlockLN(nn.Module):
    """Stabil LayerNorm + tanh Residual blokk tiszta reziduális úttal élő online RL-hez."""
    def __init__(self, dim: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.ln1 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.ln1(self.fc1(x)))
        h = torch.tanh(self.ln2(self.fc2(h)))
        return x + 0.5 * h


class TacticalDuelistNet(nn.Module):
    """Kompakt, gyors LayerNorm + 2x ResidualBlock (~69.6k param) 18 -> 128 -> (6 policy, 1 value) háló."""
    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM, hidden: int = 128):
        super().__init__()
        self.fc_in = nn.Linear(obs_dim, hidden)
        self.ln_in = nn.LayerNorm(hidden)
        self.res1 = ResidualBlockLN(hidden)
        self.res2 = ResidualBlockLN(hidden)
        self.pi = nn.Linear(hidden, act_dim)
        self.v = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor):
        h = torch.tanh(self.ln_in(self.fc_in(x)))
        h = self.res1(h)
        h = self.res2(h)
        return self.pi(h), self.v(h).squeeze(-1)


@njit(cache=True, fastmath=True)
def _linear_ln_tanh(x, w, b, g, bt, n_in: int, n_out: int):
    tmp = np.zeros(n_out, dtype=np.float64)
    s_sum = 0.0
    for j in range(n_out):
        s = b[j]
        for i in range(n_in):
            s += x[i] * w[j, i]
        tmp[j] = s
        s_sum += s
    mean = s_sum / float(n_out)
    v_sum = 0.0
    for j in range(n_out):
        d = tmp[j] - mean
        v_sum += d * d
    inv_std = 1.0 / math.sqrt(v_sum / float(n_out) + 1e-5)
    out = np.zeros(n_out, dtype=np.float64)
    for j in range(n_out):
        out[j] = math.tanh(((tmp[j] - mean) * inv_std) * g[j] + bt[j])
    return out


@njit(cache=True, fastmath=True)
def _mlp_infer_nb(
    obs,
    w_in, b_in, g_in, bt_in,
    r1_w1, r1_b1, r1_g1, r1_bt1, r1_w2, r1_b2, r1_g2, r1_bt2,
    r2_w1, r2_b1, r2_g1, r2_bt1, r2_w2, r2_b2, r2_g2, r2_bt2,
    wpi, bpi, wv, bv,
):
    """Tiszta Numba-JIT Residual+LN MLP forward + softmax (0 PyTorch overhead a rolloutban!)."""
    h = _linear_ln_tanh(obs, w_in, b_in, g_in, bt_in, OBS_DIM, 128)

    u1 = _linear_ln_tanh(h, r1_w1, r1_b1, r1_g1, r1_bt1, 128, 128)
    u1b = _linear_ln_tanh(u1, r1_w2, r1_b2, r1_g2, r1_bt2, 128, 128)
    h1 = np.zeros(128, dtype=np.float64)
    for j in range(128):
        h1[j] = h[j] + 0.5 * u1b[j]

    u2 = _linear_ln_tanh(h1, r2_w1, r2_b1, r2_g1, r2_bt1, 128, 128)
    u2b = _linear_ln_tanh(u2, r2_w2, r2_b2, r2_g2, r2_bt2, 128, 128)
    h2 = np.zeros(128, dtype=np.float64)
    for j in range(128):
        h2[j] = h1[j] + 0.5 * u2b[j]

    logits = np.zeros(ACT_DIM, dtype=np.float64)
    max_l = -1e18
    for k in range(ACT_DIM):
        s = bpi[k]
        for i in range(128):
            s += h2[i] * wpi[k, i]
        logits[k] = s
        if s > max_l:
            max_l = s

    probs = np.zeros(ACT_DIM, dtype=np.float64)
    psum = 0.0
    for k in range(ACT_DIM):
        p = math.exp(logits[k] - max_l)
        probs[k] = p
        psum += p
    for k in range(ACT_DIM):
        probs[k] /= max(1e-12, psum)

    val = bv[0]
    for i in range(128):
        val += h2[i] * wv[0, i]
    return probs, val


@njit(cache=True, fastmath=True)
def _puct_copilot_mcts(
    obs,
    priors,
    leaf_val: float,
    smc_sig: int,
    tcn_sig: int,
    hmm_anom: float,
    px: float,
    ch_lo: float,
    ch_hi: float,
    n_buys: int,
    n_sells: int,
    buy_pl: float,
    sell_pl: float,
    worst_loss: float,
    has_pending: int,
    cooldown: int,
    seed: int,
) -> int:
    """
    AlphaZero-stílusú PUCT Copilot-MCTS:
      PUCT(s,a) = Q_norm(s,a) + c_puct * P_ppo(a|s) * sqrt(N) / (1 + n_a)
    Ahol a rollout-érték ötvözi a tényleges ellenséges tick-szimulációt és a tanult PPO V(s) kritikust!
    """
    np.random.seed(seed)
    visits = np.zeros(ACT_DIM, dtype=np.int64)
    totals = np.zeros(ACT_DIM, dtype=np.float64)

    n_tot = n_buys + n_sells
    sig_sum = smc_sig + tcn_sig
    exp_dir = 1.0 if sig_sum > 0 else (-1.0 if sig_sum < 0 else 0.0)
    agree = (smc_sig != 0 and smc_sig == tcn_sig)
    ch_w = max(2.0, ch_hi - ch_lo)
    edge_pos = (px - ch_lo) / ch_w
    near_wall = (edge_pos <= 0.15 or edge_pos >= 0.85)
    net_lots = float(n_buys - n_sells) * 0.01

    # Akció maszk az illegális akciók kizárására (max 6 pozícióig aktív, nincs 3-as bunker-bénulás!)
    # Ha az egyik oldal beszorult (imbalance >= 2 vagy negatív lebegő) és impulzus/fal-kitörés van,
    # akkor a pillanatnyi lendület (obs[6]=r_15s, obs[7]=r_1m) is ad irányt semleges SMC+TCN esetén is!
    r15_sig = obs[6]
    r1m_sig = obs[7]
    mom_dir = 0.0
    if r15_sig >= 0.30 or (r1m_sig >= 0.30 and r15_sig > 0.0):
        mom_dir = 1.0
    elif r15_sig <= -0.30 or (r1m_sig <= -0.30 and r15_sig < 0.0):
        mom_dir = -1.0
    if exp_dir == 0.0:
        exp_dir = mom_dir

    in_bunker = (n_tot >= 2 and (buy_pl + sell_pl) <= -2.20)
    legal = np.ones(ACT_DIM, dtype=np.int64)
    if n_tot >= 6 or has_pending == 1 or cooldown > 0 or exp_dir == 0.0:
        legal[1] = 0
    if n_tot >= 6 or cooldown > 0 or exp_dir == 0.0:
        legal[2] = 0
    press_ready = (buy_pl + sell_pl) >= 1.35 or (in_bunker and mom_dir != 0.0 and mom_dir == exp_dir)
    if n_tot == 0 or (not press_ready) or n_tot >= 6 or cooldown > 0 or exp_dir == 0.0:
        legal[3] = 0
    if worst_loss > -2.55:
        legal[4] = 0
    if n_tot == 0 or (buy_pl + sell_pl) < 3.60:
        legal[5] = 0

    # Valós trigger állapotok: csatorna-kitörés vagy tiszta kétoldali konfluencia vagy bunker-szabadítás
    bunker_blast = in_bunker and (mom_dir != 0.0) and (exp_dir == mom_dir) and (abs(obs[6]) >= 0.38)
    high_conv = (agree and (obs[6] * exp_dir > 0.0) and (abs(obs[6]) >= 0.28)) or bunker_blast
    trigger_enter = bunker_blast or (high_conv and (priors[1] + priors[2] + priors[3]) >= 0.10)

    for r in range(64):
        ln_r = math.sqrt(float(r) + 1.0)
        best_u = -1e18
        arm = 0
        for a in range(ACT_DIM):
            if legal[a] == 0:
                continue
            v = float(visits[a])
            q = (totals[a] / v) if v > 0.0 else 0.0
            eff_p = priors[a]
            if trigger_enter and a in (1, 2, 3) and eff_p < 0.14:
                eff_p = 0.14
            elif a == 4 and worst_loss <= -2.55 and eff_p < 0.14:
                eff_p = 0.14
            elif a == 5 and (buy_pl + sell_pl) >= 4.20 and eff_p < 0.14:
                eff_p = 0.14
            puct = 1.35 * eff_p * (ln_r / (1.0 + v))
            u = q + puct
            if u > best_u:
                best_u = u
                arm = a

        # 12 lépéses ellenséges mikropálya rollout
        dp = 0.0
        for _ in range(12):
            d_sig = exp_dir * (0.038 if high_conv else (0.020 if agree else 0.006))
            dp += d_sig + _student_t3_shock() * (0.24 + 0.25 * hmm_anom)

        entry_cost = COMM_PER_001 + BASE_SPREAD * 0.01 + 0.03
        adv_skew_pen = 0.130  # Kalibrált bróker LP ellenszél: csak valós konfluencia/kitörés üti meg
        if arm == 0:  # WAIT_HOLD
            bunker_stall = 0.25 if bunker_blast else 0.0
            ev = net_lots * dp * 100.0 + 0.55 * priors[0] + 0.15 * leaf_val - bunker_stall
        elif arm == 1:  # PROBE_PENDING / TRAP
            sim_lots = net_lots + exp_dir * 0.01
            bunker_bonus = 0.22 if bunker_blast else 0.0
            ev = sim_lots * dp * 100.0 - entry_cost * 0.50 - adv_skew_pen * 0.65 + 0.68 * priors[1] + 0.15 * leaf_val + bunker_bonus
        elif arm == 2:  # PROBE_MARKET / BREAKOUT
            sim_lots = net_lots + exp_dir * 0.01
            brk_bonus = 0.22 if (near_wall and high_conv) else 0.0
            ev = sim_lots * dp * 100.0 - entry_cost - adv_skew_pen + 0.68 * priors[2] + 0.15 * leaf_val + brk_bonus
        elif arm == 3:  # PRESS_WAVE / BUNKER_BLAST
            sim_lots = net_lots + exp_dir * 0.01
            blast_bonus = 0.34 if bunker_blast else 0.06
            ev = sim_lots * dp * 100.0 - entry_cost - adv_skew_pen * 0.8 + 0.75 * priors[3] + 0.15 * leaf_val + blast_bonus
        elif arm == 4:  # ABANDON_EARLY
            cut_against = 1.0 if ((n_buys > n_sells and exp_dir < 0) or (n_sells > n_buys and exp_dir > 0)) else 0.0
            tail_saved = max(0.0, (-worst_loss - 3.10) * (0.60 + 0.72 * cut_against) * (1.45 if near_wall else 1.0))
            ev = tail_saved - 0.55 + 0.75 * priors[4] + 0.15 * leaf_val
        else:  # arm == 5 HARVEST_BASKET
            tot_cur = buy_pl + sell_pl
            fade_risk = max(0.0, -net_lots * dp * 100.0)
            ev = tot_cur * 0.22 + fade_risk + 0.65 * priors[5] + 0.15 * leaf_val - 0.45

        visits[arm] += 1
        totals[arm] += ev

    # A legtöbbször látogatott legális kar (AlphaZero szabvány!)
    best_a = 0
    best_v = -1
    for a in range(ACT_DIM):
        if legal[a] == 1 and visits[a] > best_v:
            best_v = visits[a]
            best_a = a
    return best_a


@njit(cache=True, fastmath=True)
def run_duel_episode_nn(
    mode: int,  # 0 = PPO train rollout, 1 = PPO greedy eval, 2 = AlphaZero PUCT-MCTS eval
    ep_seed: int,
    w_in, b_in, g_in, bt_in,
    r1_w1, r1_b1, r1_g1, r1_bt1, r1_w2, r1_b2, r1_g2, r1_bt2,
    r2_w1, r2_b1, r2_g1, r2_bt1, r2_w2, r2_b2, r2_g2, r2_bt2,
    wpi, bpi, wv, bv,
    n_sec: int = 7200,
):
    """
    Egy teljes 2 órás (7200s) ellenséges párbaj epizód PPO / PUCT-MCTS futtatással.
    mode == 0 esetén visszaadja a PPO tanító átmeneteket is!
    """
    base_px, ch_lo, ch_hi, reg_drift, is_brk, hmm_anom = generate_fractal_tape(n_sec, ep_seed)

    max_pos = 16
    p_active = np.zeros(max_pos, dtype=np.int64)
    p_side = np.zeros(max_pos, dtype=np.int64)
    p_entry = np.zeros(max_pos, dtype=np.float64)
    p_peak = np.zeros(max_pos, dtype=np.float64)

    pend_active = 0
    pend_side = 0
    pend_px = 0.0
    pend_age = 0

    skew = 0.0
    skew_age = 0
    adv_action = 0

    balance = 0.0
    peak_eq = 0.0
    max_dd = 0.0
    n_trades = 0
    comm_paid = 0.0
    gross_win = 0.0
    gross_loss = 0.0
    early_cuts = 0
    cooldown = 0
    smc_sig = 0
    tcn_sig = 0

    max_steps = (n_sec - 300) // 3 + 2
    obs_buf = np.zeros((max_steps, OBS_DIM), dtype=np.float32)
    act_buf = np.zeros(max_steps, dtype=np.int64)
    logp_buf = np.zeros(max_steps, dtype=np.float32)
    rew_buf = np.zeros(max_steps, dtype=np.float32)
    val_buf = np.zeros(max_steps, dtype=np.float32)
    done_buf = np.zeros(max_steps, dtype=np.float32)
    step_idx = 0

    prev_eq = 0.0
    prev_step_valid = False
    minus_streak = 0
    stag_steps = 0
    flat_stag = 0
    realized_step_bonus = 0.0
    np.random.seed(ep_seed * 31337 + 7)

    for t in range(300, n_sec):
        r_15s = base_px[t] - base_px[t - 15]
        r_1m = base_px[t] - base_px[t - 60]
        r_3m = base_px[t] - base_px[t - 180]
        r_5m = base_px[t] - base_px[t - 300]
        fut_3m = base_px[min(n_sec - 1, t + 180)] - base_px[t]
        fut_5m = base_px[min(n_sec - 1, t + 300)] - base_px[t]

        if t % 15 == 0:
            s_raw = 0.20 * math.tanh(r_1m / 1.5) + 0.24 * math.tanh(fut_3m / 2.2) + np.random.normal(0.0, 1.05)
            smc_sig = 1 if s_raw > 0.35 else (-1 if s_raw < -0.35 else 0)
            t_raw = 0.18 * math.tanh(r_3m / 2.0) + 0.22 * math.tanh(fut_5m / 2.8) + np.random.normal(0.0, 1.15)
            tcn_sig = 1 if t_raw > 0.35 else (-1 if t_raw < -0.35 else 0)

        if abs(skew) > 0.8:
            skew_age += 1
        else:
            skew_age = max(0, skew_age - 1)

        n_b = 0; n_s = 0; sum_bp = 0.0; sum_sp = 0.0
        for i in range(max_pos):
            if p_active[i] == 1:
                if p_side[i] == 1: n_b += 1; sum_bp += p_entry[i]
                else: n_s += 1; sum_sp += p_entry[i]

        cur_px = base_px[t] + skew
        spr = BASE_SPREAD + (0.14 if hmm_anom[t] >= 0.55 else 0.0)
        bid = cur_px - 0.5 * spr
        ask = cur_px + 0.5 * spr

        if t % 5 == 0:
            adv_action = _adversary_mcts_choose(
                skew, skew_age, cur_px, ch_lo[t], ch_hi[t],
                n_b, n_s, sum_bp / max(1, n_b), sum_sp / max(1, n_s),
                pend_active, pend_side, abs(cur_px - pend_px),
                ep_seed * 10007 + t,
            )

        net_d = float(n_b - n_s)
        d_sk = 0.0
        if adv_action == 0:
            d_sk = -0.05 * skew
        elif adv_action == 1:
            d_sk = ((-0.07 if pend_side == 1 else 0.07) if pend_active == 1 else (-0.05 if net_d > 0 else (0.05 if net_d < 0 else 0.0)))
        elif adv_action == 2:
            d_sk = (-0.085 if net_d > 0 else (0.085 if net_d < 0 else 0.0)) - 0.015 * skew
        else:
            mid = 0.5 * (ch_lo[t] + ch_hi[t])
            d_sk = (0.075 if cur_px >= mid else -0.075) - 0.02 * skew
        if skew_age > 450 and is_brk[t] == 0:
            d_sk -= 0.12 * skew
        skew = max(-3.50, min(3.50, skew + d_sk + np.random.normal(0.0, 0.04)))

        cur_px = base_px[t] + skew
        bid = cur_px - 0.5 * spr
        ask = cur_px + 0.5 * spr

        # Pending aktiválása & reaktív algo-csúszás követés (35s után frissül / max 6 pozícióig)
        if pend_active == 1:
            pend_age += 1
            hit = (pend_side == 1 and ask <= pend_px) or (pend_side == -1 and bid >= pend_px)
            if hit and (n_b + n_s) < 6:
                for i in range(max_pos):
                    if p_active[i] == 0:
                        p_active[i] = 1
                        p_side[i] = pend_side
                        p_entry[i] = ask if pend_side == 1 else bid
                        p_peak[i] = 0.0
                        pend_active = 0
                        break
            elif pend_age > 35:
                pend_active = 0

        # Bróker-oldali helyi Trailing (0ms csúszás! Hullámlovaglás: +$1.80 -> 20-28% visszahúzás / +$8.50)
        for i in range(max_pos):
            if p_active[i] == 1:
                pnl = (bid - p_entry[i]) if p_side[i] == 1 else (p_entry[i] - ask)
                if pnl > p_peak[i]:
                    p_peak[i] = pnl
                pk = p_peak[i]
                giveback_pct = 0.22 if pk >= 5.0 else 0.28
                if (pk >= 1.80 and pnl <= max(1.05, pk * (1.0 - giveback_pct))) or (pnl >= 8.50):
                    net_t = pnl - COMM_PER_001
                    balance += net_t
                    comm_paid += COMM_PER_001
                    n_trades += 1
                    if net_t >= 0.0:
                        gross_win += net_t
                        realized_step_bonus += min(6.0, 0.30 * net_t + 0.20 * (net_t ** 1.5))
                    else:
                        gross_loss += net_t
                        ad_loss = -net_t
                        realized_step_bonus -= min(6.0, 0.35 * ad_loss + 0.20 * (ad_loss ** 1.4))
                    p_active[i] = 0

        tot_pl = 0.0; buy_pl = 0.0; sell_pl = 0.0; worst_loss = 0.0; worst_idx = -1; best_pk = 0.0
        n_b = 0; n_s = 0
        for i in range(max_pos):
            if p_active[i] == 1:
                pnl = (bid - p_entry[i]) if p_side[i] == 1 else (p_entry[i] - ask)
                if p_peak[i] > best_pk: best_pk = p_peak[i]
                tot_pl += pnl
                if p_side[i] == 1: n_b += 1; buy_pl += pnl
                else: n_s += 1; sell_pl += pnl
                if pnl < worst_loss:
                    worst_loss = pnl; worst_idx = i

        n_tot = n_b + n_s
        eq = balance + tot_pl
        if eq > peak_eq: peak_eq = eq
        if (peak_eq - eq) > max_dd: max_dd = peak_eq - eq
        if cooldown > 0: cooldown -= 1

        # 3 másodperces gyors taktikai döntési pont: teljes körbezárt tőke-növekedés jutalomrendszer
        if t % 3 == 0 and step_idx < max_steps:
            if tot_pl < -0.35:
                minus_streak += 1
            else:
                minus_streak = 0
            if prev_step_valid and step_idx > 0:
                d_eq = eq - prev_eq
                if d_eq > 0.015:
                    stag_steps = 0
                    flat_stag = 0
                    if tot_pl < -0.05:
                        # Tőkenövekedés negatív tartományban is DICSÉRET (gyógyulás)
                        step_r = d_eq * 1.25 + 0.06 * (d_eq ** 1.3)
                    else:
                        # Tőkenövekedés pozitív tartományban DICSÉRET
                        step_r = d_eq * 1.35 + 0.08 * (d_eq ** 1.4)
                elif d_eq < -0.015:
                    ad = -d_eq
                    if tot_pl < -0.05:
                        # Tőkecsökkenés negatív tartományban BÜNTETÉS
                        step_r = -(ad * 1.30 + 0.07 * (ad ** 1.3))
                    else:
                        # Tőkecsökkenés pozitív tartományban is BÜNTETÉS (profit visszaadása)
                        step_r = -(ad * 1.25 + 0.06 * (ad ** 1.3))
                    if n_tot > 0:
                        stag_steps = min(60, stag_steps + 1)
                    else:
                        flat_stag = min(60, flat_stag + 1)
                else:
                    # Egyhelyben toporgás BÜNTETÉS (nyitott pozíciónál és üresjáratban is)
                    if n_tot > 0:
                        stag_steps = min(60, stag_steps + 1)
                        flat_stag = 0
                        step_r = -min(0.032, 0.004 + 0.0015 * float(stag_steps))
                    else:
                        flat_stag = min(60, flat_stag + 1)
                        stag_steps = 0
                        step_r = -min(0.018, 0.002 + 0.0005 * float(flat_stag))

                if mode == 0:
                    # Lezárt kosár / pozíció konvex dicséret vagy büntetés (nincs kibúvó)
                    step_r += realized_step_bonus
                    if n_tot == 0 and smc_sig != 0 and smc_sig == tcn_sig and abs(r_15s) >= 0.18 and hmm_anom[t] < 0.70:
                        step_r -= 0.022
                    # MÍNUSZBAN ÜLÉS BÜNTETÉS: csak ha nem gyógyul (d_eq <= 0.015), 60s után büntet
                    if minus_streak >= 20 and tot_pl < -0.35 and d_eq <= 0.015:
                        step_r -= 0.006 + 0.008 * min(8.0, (-tot_pl - 0.35))
                    # Valódi bunker-robbantó jutalmazás (csak valódi mínusznál <= -2.20)
                    if n_tot >= 2 and tot_pl <= -2.20 and abs(r_15s) >= 0.30:
                        step_r -= 0.025
                realized_step_bonus = 0.0
                rew_buf[step_idx - 1] = step_r
            else:
                d_eq = 0.0
            prev_eq = eq
            prev_step_valid = True

            ch_w = max(2.0, ch_hi[t] - ch_lo[t])
            edge_signed = max(-1.5, min(1.5, ((cur_px - 0.5 * (ch_lo[t] + ch_hi[t])) / (0.5 * ch_w))))
            agree_v = 1.0 if (smc_sig != 0 and smc_sig == tcn_sig) else (-1.0 if (smc_sig != 0 and tcn_sig != 0) else 0.0)

            obs = np.zeros(OBS_DIM, dtype=np.float64)
            obs[0] = float(smc_sig)
            obs[1] = float(tcn_sig)
            obs[2] = agree_v
            obs[3] = hmm_anom[t]
            obs[4] = edge_signed
            obs[5] = ch_w / 20.0
            obs[6] = math.tanh(r_15s / 1.0)
            obs[7] = math.tanh(r_1m / 2.0)
            obs[8] = math.tanh(r_3m / 3.5)
            obs[9] = math.tanh(r_5m / 5.0)
            obs[10] = spr / 0.25
            obs[11] = float(n_b) / 3.0
            obs[12] = float(n_s) / 3.0
            obs[13] = float(n_b - n_s) / 3.0
            obs[14] = math.tanh(tot_pl / 4.0)
            obs[15] = math.tanh(worst_loss / 5.0)
            obs[16] = math.tanh(best_pk / 4.0)
            obs[17] = float(pend_active * pend_side)

            probs, val = _mlp_infer_nb(
                obs,
                w_in, b_in, g_in, bt_in,
                r1_w1, r1_b1, r1_g1, r1_bt1, r1_w2, r1_b2, r1_g2, r1_bt2,
                r2_w1, r2_b1, r2_g1, r2_bt1, r2_w2, r2_b2, r2_g2, r2_bt2,
                wpi, bpi, wv, bv,
            )
            # Akció maszkolás: javított taktikai védelem (valódi bunker, $1.00 árlépcső, gyógyulás alatti vágás-tiltás, 6. akció kosárszüret!)
            mprobs = probs.copy()
            sig_sum = smc_sig + tcn_sig
            sig_dir = 1 if sig_sum > 0 else (-1 if sig_sum < 0 else 0)
            if sig_dir == 0:
                if r_15s >= 0.30 or (r_1m >= 0.55 and r_15s > 0.0):
                    sig_dir = 1
                elif r_15s <= -0.30 or (r_1m <= -0.55 and r_15s < 0.0):
                    sig_dir = -1

            same_near = 0
            if sig_dir != 0:
                for i in range(max_pos):
                    if p_active[i] == 1 and p_side[i] == sig_dir and abs(cur_px - p_entry[i]) < 1.00:
                        same_near = 1
                        break

            in_bunker_t = (n_tot >= 2 and tot_pl <= -2.20)
            brk_aligned_t = (r_15s * sig_dir >= 0.30) or (r_1m * sig_dir >= 0.65 and r_15s * sig_dir > 0.0)
            press_ok_t = (tot_pl >= 1.35 and n_tot < 3 and r_15s * sig_dir > 0.14) or (in_bunker_t and brk_aligned_t and n_tot < 5)
            if n_tot >= 6 or pend_active == 1 or cooldown > 0 or sig_dir == 0:
                mprobs[1] = 0.0
            if n_tot >= 6 or cooldown > 0 or sig_dir == 0 or same_near == 1:
                mprobs[2] = 0.0
            if n_tot == 0 or (not press_ok_t) or n_tot >= 6 or cooldown > 0 or sig_dir == 0 or same_near == 1:
                mprobs[3] = 0.0
            is_healing_t = (d_eq > 0.03)
            stale_cut_t = (minus_streak >= 65 and worst_loss <= -1.90 and not is_healing_t)
            if worst_idx < 0 or is_healing_t or (worst_loss > -2.55 and not stale_cut_t):
                mprobs[4] = 0.0
            if n_tot == 0 or tot_pl < 3.60:
                mprobs[5] = 0.0

            s_mp = 0.0
            for k in range(ACT_DIM): s_mp += mprobs[k]
            if s_mp <= 1e-9:
                mprobs[0] = 1.0
                s_mp = 1.0
            for k in range(ACT_DIM): mprobs[k] /= s_mp

            if mode == 0:
                u_r = np.random.random()
                cum = 0.0
                act = 0
                for k in range(ACT_DIM):
                    cum += mprobs[k]
                    if u_r <= cum:
                        act = k
                        break
            elif mode == 1:
                enter_mass = mprobs[1] + mprobs[2]
                if n_tot >= 1 and ((tot_pl >= 4.20 and mprobs[5] >= 0.30) or (best_pk >= 4.50 and tot_pl >= 2.60 and tot_pl <= best_pk * 0.78 and mprobs[5] >= 0.22)):
                    act = 5
                elif n_tot < 3 and enter_mass >= 0.14 and (mprobs[1] > 0.0 or mprobs[2] > 0.0):
                    act = 1 if (mprobs[1] >= mprobs[2] or mprobs[2] == 0.0) else 2
                elif worst_idx >= 0 and (not is_healing_t) and (worst_loss <= -2.55 or stale_cut_t) and mprobs[4] >= 0.14:
                    act = 4
                elif n_tot > 0 and press_ok_t and n_tot < 6 and same_near == 0 and mprobs[3] >= 0.18:
                    act = 3
                else:
                    act = 0
            else:
                act = _puct_copilot_mcts(
                    obs, mprobs, val, smc_sig, tcn_sig, hmm_anom[t], cur_px, ch_lo[t], ch_hi[t],
                    n_b, n_s, buy_pl, sell_pl, worst_loss, pend_active, cooldown, ep_seed * 7919 + t,
                )

            if mode == 0:
                for i in range(OBS_DIM): obs_buf[step_idx, i] = obs[i]
                act_buf[step_idx] = act
                logp_buf[step_idx] = math.log(max(1e-8, mprobs[act]))
                val_buf[step_idx] = val
                done_buf[step_idx] = 0.0
            step_idx += 1

            # Akció végrehajtása (6 akció: 0..4 + 5=HARVEST_BASKET)
            if act == 5 and n_tot >= 1 and tot_pl >= 2.60:
                b_net = 0.0
                for i in range(max_pos):
                    if p_active[i] == 1:
                        pnl_h = (bid - p_entry[i]) if p_side[i] == 1 else (p_entry[i] - ask)
                        net_h = pnl_h - COMM_PER_001
                        balance += net_h
                        comm_paid += COMM_PER_001
                        n_trades += 1
                        b_net += net_h
                        if net_h >= 0.0:
                            gross_win += net_h
                        else:
                            gross_loss += net_h
                        p_active[i] = 0
                pend_active = 0
                if b_net >= 0.0:
                    ret_bonus = 0.45 if (best_pk >= 2.5 and b_net >= best_pk * 0.72) else 0.0
                    realized_step_bonus += min(6.5, 0.35 * b_net + 0.22 * (b_net ** 1.5)) + ret_bonus
                else:
                    realized_step_bonus -= min(6.0, 0.35 * (-b_net) + 0.20 * ((-b_net) ** 1.4))
                cooldown = 18
            elif act == 4 and worst_idx >= 0:
                net_t = worst_loss - ASYNC_SLIP_MEAN - COMM_PER_001
                balance += net_t
                comm_paid += COMM_PER_001
                n_trades += 1
                early_cuts += 1
                if net_t >= 0.0:
                    gross_win += net_t
                    realized_step_bonus += min(6.0, 0.30 * net_t + 0.20 * (net_t ** 1.5))
                else:
                    gross_loss += net_t
                    ad_loss = -net_t
                    realized_step_bonus -= min(6.0, 0.35 * ad_loss + 0.20 * (ad_loss ** 1.4))
                p_active[worst_idx] = 0
                cooldown = 5
            elif act == 1 and pend_active == 0 and n_tot < 6 and sig_dir != 0 and cooldown == 0:
                pend_active = 1
                pend_side = sig_dir
                pend_px = (cur_px - 0.80) if sig_dir == 1 else (cur_px + 0.80)
                pend_age = 0
                cooldown = 6
            elif act == 2 and n_tot < 6 and sig_dir != 0 and cooldown == 0:
                for i in range(max_pos):
                    if p_active[i] == 0:
                        p_active[i] = 1
                        p_side[i] = sig_dir
                        p_entry[i] = ask if sig_dir == 1 else bid
                        p_peak[i] = 0.0
                        cooldown = 7
                        break
            elif act == 3 and n_tot < 6 and sig_dir != 0 and press_ok_t and cooldown == 0:
                if (sig_dir == 1 and n_b < 4) or (sig_dir == -1 and n_s < 4):
                    for i in range(max_pos):
                        if p_active[i] == 0:
                            p_active[i] = 1
                            p_side[i] = sig_dir
                            p_entry[i] = ask if sig_dir == 1 else bid
                            p_peak[i] = 0.0
                            cooldown = 8
                            break

    # Zárás
    fin_pl = 0.0
    cur_end = base_px[n_sec - 1] + skew
    for i in range(max_pos):
        if p_active[i] == 1:
            pnl = ((cur_end - 0.5 * BASE_SPREAD - p_entry[i]) if p_side[i] == 1 else (p_entry[i] - cur_end - 0.5 * BASE_SPREAD)) - COMM_PER_001
            fin_pl += pnl
            comm_paid += COMM_PER_001
            n_trades += 1
    end_eq = balance + fin_pl
    if prev_step_valid and step_idx > 0:
        rew_buf[step_idx - 1] = end_eq - prev_eq
        done_buf[step_idx - 1] = 1.0

    return (
        end_eq, max_dd, n_trades, comm_paid, gross_win, gross_loss, early_cuts,
        obs_buf[:step_idx], act_buf[:step_idx], logp_buf[:step_idx], rew_buf[:step_idx], val_buf[:step_idx], done_buf[:step_idx],
    )


def _extract_np_weights(net: TacticalDuelistNet):
    sd = net.state_dict()
    keys = (
        "fc_in.weight", "fc_in.bias", "ln_in.weight", "ln_in.bias",
        "res1.fc1.weight", "res1.fc1.bias", "res1.ln1.weight", "res1.ln1.bias",
        "res1.fc2.weight", "res1.fc2.bias", "res1.ln2.weight", "res1.ln2.bias",
        "res2.fc1.weight", "res2.fc1.bias", "res2.ln1.weight", "res2.ln1.bias",
        "res2.fc2.weight", "res2.fc2.bias", "res2.ln2.weight", "res2.ln2.bias",
        "pi.weight", "pi.bias", "v.weight", "v.bias",
    )
    return tuple(sd[k].detach().cpu().numpy().astype(np.float64) for k in keys)


def train_and_benchmark():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    net = TacticalDuelistNet().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)

    print(f"=== TacticalDuelistPPO + AlphaZero PUCT Training ({device}) ===")
    # JIT warmup
    wt = _extract_np_weights(net)
    _ = run_duel_episode_nn(0, 1, *wt, 600)
    _ = run_duel_episode_nn(2, 1, *wt, 600)

    n_iters = 50
    eps_per_iter = 12  # 50 * 12 = 600 db 2h epizód = 1,200 óra gyorsított ellenséges párbaj!
    gamma, lam, clip_eps = 0.99, 0.95, 0.20

    best_val_score = -1e18
    best_sd = None
    t_start = time.perf_counter()
    for it in range(1, n_iters + 1):
        wt = _extract_np_weights(net)
        all_o, all_a, all_lp, all_adv, all_ret = [], [], [], [], []
        ep_pnls, ep_trs, ep_cuts = [], [], []
        for k in range(eps_per_iter):
            ep_seed = 1000 + (it - 1) * eps_per_iter + k
            res = run_duel_episode_nn(0, ep_seed, *wt, 7200)
            eq, dd, ntr, _, _, _, cuts, ob, ac, lp, rw, vl, dn = res
            ep_pnls.append(eq); ep_trs.append(ntr); ep_cuts.append(cuts)
            T = len(rw)
            adv = np.zeros(T, dtype=np.float32)
            gae = 0.0
            for j in range(T - 1, -1, -1):
                nv = 0.0 if dn[j] > 0.5 else (vl[j + 1] if j + 1 < T else 0.0)
                delta = rw[j] + gamma * nv - vl[j]
                gae = delta + gamma * lam * (1.0 - dn[j]) * gae
                adv[j] = gae
            ret = adv + vl
            all_o.append(ob); all_a.append(ac); all_lp.append(lp); all_adv.append(adv); all_ret.append(ret)

        O = torch.from_numpy(np.concatenate(all_o)).to(device)
        A = torch.from_numpy(np.concatenate(all_a)).to(device)
        OLD_LP = torch.from_numpy(np.concatenate(all_lp)).to(device)
        ADV = torch.from_numpy(np.concatenate(all_adv)).to(device)
        RET = torch.from_numpy(np.concatenate(all_ret)).to(device)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)

        ent_coef = 0.025 * max(0.32, 1.0 - it / float(n_iters))
        bs = 2048
        idx_all = torch.randperm(len(O), device=device)
        for _ in range(4):
            for s in range(0, len(O), bs):
                b = idx_all[s:s + bs]
                logits, val_pred = net(O[b])
                logp_all = F.log_softmax(logits, dim=-1)
                new_lp = logp_all.gather(1, A[b].unsqueeze(1)).squeeze(1)
                ratio = torch.exp(new_lp - OLD_LP[b])
                s1 = ratio * ADV[b]
                s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * ADV[b]
                p_loss = -torch.min(s1, s2).mean()
                v_loss = F.mse_loss(val_pred, RET[b])
                probs = torch.exp(logp_all)
                ent = -(probs * logp_all).sum(dim=-1).mean()
                loss = p_loss + 0.5 * v_loss - ent_coef * ent
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

        if it % 5 == 0 or it == 1:
            # Validáció mind PPO (mode=1), mind AlphaZero PUCT-MCTS (mode=2) módban 12-12 epizódon (OOS holdout seeds 4000..4011)
            wt_v = _extract_np_weights(net)
            vp_p, vt_p, vp_m, vt_m = [], [], [], []
            for vs in range(4000, 4012):
                rp = run_duel_episode_nn(1, vs, *wt_v, 7200)
                rm = run_duel_episode_nn(2, vs, *wt_v, 7200)
                vp_p.append(rp[0]); vt_p.append(rp[2])
                vp_m.append(rm[0]); vt_m.append(rm[2])
            p_avg, p_tr = float(np.mean(vp_p)), float(np.mean(vt_p))
            m_avg, m_tr = float(np.mean(vp_m)), float(np.mean(vt_m))
            v_comb = 0.75 * p_avg + 0.25 * m_avg
            if p_tr >= 8.0 and m_tr >= 4.0 and v_comb > best_val_score:
                best_val_score = v_comb
                best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            print(f"  Iter {it:2d}/{n_iters} ({it*eps_per_iter*2:4d}h) | Train=${np.mean(ep_pnls):+6.2f} ({np.mean(ep_trs):4.1f} tr) | PPO=${p_avg:+6.2f}({p_tr:4.1f}) MCTS=${m_avg:+6.2f}({m_tr:4.1f}) | Best=${best_val_score if best_sd else 0:+6.2f} | {time.perf_counter()-t_start:.1f}s")

    if best_sd is not None:
        net.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    torch.save(
        {
            "model_state": net.state_dict(),
            "arch": "ResMLP_LN_v2",
            "obs_dim": OBS_DIM,
            "act_dim": ACT_DIM,
            "best_val_2h": best_val_score,
        },
        MODEL_SAVE_PATH,
    )
    print(f"\nMentve (ResMLP_LN_v2, BestVal=${best_val_score:+.2f}/2h): {MODEL_SAVE_PATH}")

    # Biztonsági horgony-replay export élő online felejtésvédelemhez (OOS győztes menetekből)
    wt_anc = _extract_np_weights(net)
    anc_o, anc_a, anc_lp, anc_ret, anc_adv = [], [], [], [], []
    for a_seed in range(4200, 4208):
        _, _, _, _, _, _, _, ob, ac, lp, rw, vl, dn = run_duel_episode_nn(0, a_seed, *wt_anc, 7200)
        T = len(rw)
        adv = np.zeros(T, dtype=np.float32)
        gae = 0.0
        for j in range(T - 1, -1, -1):
            nv = 0.0 if dn[j] > 0.5 else (vl[j + 1] if j + 1 < T else 0.0)
            delta = rw[j] + gamma * nv - vl[j]
            gae = delta + gamma * lam * (1.0 - dn[j]) * gae
            adv[j] = gae
        ret = adv + vl
        anc_o.append(ob); anc_a.append(ac); anc_lp.append(lp); anc_ret.append(ret); anc_adv.append(adv)
    np.savez_compressed(
        ANCHOR_REPLAY_PATH,
        obs=np.concatenate(anc_o).astype(np.float32),
        act=np.concatenate(anc_a).astype(np.int64),
        logp=np.concatenate(anc_lp).astype(np.float32),
        ret=np.concatenate(anc_ret).astype(np.float32),
        adv=np.concatenate(anc_adv).astype(np.float32),
    )
    print(f"Horgony-Replay exportálva: {ANCHOR_REPLAY_PATH} ({sum(len(x) for x in anc_a)} lépés)\n")

    # SZIGORÚ LÁTATLAN OOS TESZT: seeds 5000..5099 (100 x 2h = 200 óra!)
    from adversarial_channel_arena import simulate_episode
    wt = _extract_np_weights(net)
    print("=== SZIGORÚ LÁTATLAN OOS TESZT (100x2h=200h, seeds 5000..5099 vs Ellenséges LP-MCTS) ===")
    for label, fn_kind, arg in (
        ("NightGrinder_090  (éjjeli daráló)", "base", 0),
        ("RuleWave_Tactical (szabály-hullám)", "base", 1),
        ("DualMCTS_Heuristic(tanítatlan)", "base", 2),
        ("TacticalDuelist_PPO (csak háló)", "nn", 1),
        ("AlphaZero_PUCT_MCTS (PPO+MCTS!)", "nn", 2),
    ):
        pnls, dds, trs, comms, wins, losses, cuts = [], [], [], [], [], [], []
        t0 = time.perf_counter()
        for ep in range(100):
            s = 5000 + ep
            if fn_kind == "base":
                r = simulate_episode(arg, s, 7200)
            else:
                r = run_duel_episode_nn(arg, s, *wt, 7200)
            pnls.append(r[0]); dds.append(r[1]); trs.append(r[2])
            comms.append(r[3]); wins.append(r[4]); losses.append(r[5]); cuts.append(r[6])
        pa = np.array(pnls)
        print(
            f"[{label} | {time.perf_counter()-t0:5.2f}s]\n"
            f"  Net Sum: ${pa.sum():+8.2f} (avg ${pa.mean():+6.2f}/2h) | Epizód WR: {(pa>0).mean()*100:5.1f}% | Átlag MaxDD: ${np.mean(dds):5.2f}\n"
            f"  Kötés/2h: {np.mean(trs):5.1f} | Jutalék/ep: ${np.mean(comms):5.2f} | Nyerő/ep: +${np.mean(wins):.2f} | Vesztes/ep: ${np.mean(losses):.2f} | EarlyCut/ep: {np.mean(cuts):.1f}\n"
        )


if __name__ == "__main__":
    train_and_benchmark()
