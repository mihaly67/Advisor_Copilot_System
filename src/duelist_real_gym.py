#!/usr/bin/env python3
"""
duelist_real_gym.py — Két-rezsimű (BOX_SCALP + RALLY_SURF) Valós Adatú Gymnasium + Numba Aréna (XAUUSD)

100% Valós IC Markets adatokon (ZERO brókeri manipuláció, ZERO 14-es periódusú lag, ZERO véletlen zaj):
  - Valós SMC Dobozok (local_low/high, EQ, FVG/OB/Swap egyensúlytalanság, Sweeps, Polars, Chart State)
  - Valós TRA-TCN MTF Ensemble (1m–10m valószínűségek + szavazati egyensúly)
  - Valós MTF Drift (M5/M15/M30) + Több-skálájú tick hozamok (15s, 1m, 3m, 5m)
  - Valós Zero-Lag MT5 megerősítők: Flow_Delta (Delta Force), Flow_MFI(3), Hybrid_DFCurve, Hybrid_MACD(3/6)

Két szakosított rezsim-modell + tanult/auditált Rezsim-Váltó:
  - BOX_SCALP (reg_mode=0): Éjjeli / oldalazó / kötött SMC dobozos szakaszok (doboz szélein valódi limit/mean-rev + védelem)
  - RALLY_SURF (reg_mode=1): Kitörés / beszakadás / rali szakaszok (SMC + TRA-TCN + MTF + Delta Force ráépítés, nyerő futtatás)
"""
import math
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces
from numba import njit

OBS_DIM_V2 = 30
ACT_DIM_V2 = 6  # 0=WAIT_HOLD, 1=PROBE_PENDING, 2=PROBE_MARKET, 3=PRESS_WAVE, 4=ABANDON_EARLY, 5=HARVEST_BASKET
COMM_PER_001 = 0.07

ACTION_NAMES_V2 = (
    "WAIT_HOLD",
    "PROBE_PENDING",
    "PROBE_MARKET",
    "PRESS_WAVE",
    "ABANDON_EARLY",
    "HARVEST_BASKET",
)


class ResBlockLN30(nn.Module):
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


class InformedDuelistNet(nn.Module):
    """30-dimenziós (SMC Doboz + TRA-TCN + MTF + Zero-Lag Delta Force/MFI/Pulse + Pozíció) Actor-Critic háló."""

    def __init__(self, obs_dim: int = OBS_DIM_V2, act_dim: int = ACT_DIM_V2, hidden: int = 128):
        super().__init__()
        self.fc_in = nn.Linear(obs_dim, hidden)
        self.ln_in = nn.LayerNorm(hidden)
        self.res1 = ResBlockLN30(hidden)
        self.res2 = ResBlockLN30(hidden)
        self.pi = nn.Linear(hidden, act_dim)
        self.v = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor):
        h = torch.tanh(self.ln_in(self.fc_in(x)))
        h = self.res1(h)
        h = self.res2(h)
        return self.pi(h), self.v(h).squeeze(-1)


def extract_np_weights_v2(net: InformedDuelistNet):
    sd = net.state_dict()
    return (
        sd["fc_in.weight"].detach().cpu().numpy().astype(np.float64),
        sd["fc_in.bias"].detach().cpu().numpy().astype(np.float64),
        sd["ln_in.weight"].detach().cpu().numpy().astype(np.float64),
        sd["ln_in.bias"].detach().cpu().numpy().astype(np.float64),
        sd["res1.fc1.weight"].detach().cpu().numpy().astype(np.float64),
        sd["res1.fc1.bias"].detach().cpu().numpy().astype(np.float64),
        sd["res1.ln1.weight"].detach().cpu().numpy().astype(np.float64),
        sd["res1.ln1.bias"].detach().cpu().numpy().astype(np.float64),
        sd["res1.fc2.weight"].detach().cpu().numpy().astype(np.float64),
        sd["res1.fc2.bias"].detach().cpu().numpy().astype(np.float64),
        sd["res1.ln2.weight"].detach().cpu().numpy().astype(np.float64),
        sd["res1.ln2.bias"].detach().cpu().numpy().astype(np.float64),
        sd["res2.fc1.weight"].detach().cpu().numpy().astype(np.float64),
        sd["res2.fc1.bias"].detach().cpu().numpy().astype(np.float64),
        sd["res2.ln1.weight"].detach().cpu().numpy().astype(np.float64),
        sd["res2.ln1.bias"].detach().cpu().numpy().astype(np.float64),
        sd["res2.fc2.weight"].detach().cpu().numpy().astype(np.float64),
        sd["res2.fc2.bias"].detach().cpu().numpy().astype(np.float64),
        sd["res2.ln2.weight"].detach().cpu().numpy().astype(np.float64),
        sd["res2.ln2.bias"].detach().cpu().numpy().astype(np.float64),
        sd["pi.weight"].detach().cpu().numpy().astype(np.float64),
        sd["pi.bias"].detach().cpu().numpy().astype(np.float64),
        sd["v.weight"].detach().cpu().numpy().astype(np.float64),
        sd["v.bias"].detach().cpu().numpy().astype(np.float64),
    )


@njit(cache=True, fastmath=True)
def _linear_ln_tanh30(x, w, b, g, bt, n_in: int, n_out: int):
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
def mlp_infer_v2_nb(
    obs,
    w_in, b_in, g_in, bt_in,
    r1_w1, r1_b1, r1_g1, r1_bt1, r1_w2, r1_b2, r1_g2, r1_bt2,
    r2_w1, r2_b1, r2_g1, r2_bt1, r2_w2, r2_b2, r2_g2, r2_bt2,
    wpi, bpi, wv, bv,
):
    h = _linear_ln_tanh30(obs, w_in, b_in, g_in, bt_in, OBS_DIM_V2, 128)
    u1 = _linear_ln_tanh30(h, r1_w1, r1_b1, r1_g1, r1_bt1, 128, 128)
    u1b = _linear_ln_tanh30(u1, r1_w2, r1_b2, r1_g2, r1_bt2, 128, 128)
    h1 = h + 0.5 * u1b
    u2 = _linear_ln_tanh30(h1, r2_w1, r2_b1, r2_g1, r2_bt1, 128, 128)
    u2b = _linear_ln_tanh30(u2, r2_w2, r2_b2, r2_g2, r2_bt2, 128, 128)
    h2 = h1 + 0.5 * u2b

    logits = np.zeros(ACT_DIM_V2, dtype=np.float64)
    max_l = -1e18
    for k in range(ACT_DIM_V2):
        s = bpi[k]
        for i in range(128):
            s += h2[i] * wpi[k, i]
        logits[k] = s
        if s > max_l:
            max_l = s

    probs = np.zeros(ACT_DIM_V2, dtype=np.float64)
    psum = 0.0
    for k in range(ACT_DIM_V2):
        p = math.exp(logits[k] - max_l)
        probs[k] = p
        psum += p
    for k in range(ACT_DIM_V2):
        probs[k] /= max(1e-12, psum)

    val = bv[0]
    for i in range(128):
        val += h2[i] * wv[0, i]
    return probs, val


def build_track_features(data: Dict[str, np.ndarray], idx_slice: Optional[slice] = None) -> Dict[str, np.ndarray]:
    """Valós NPZ adatból felépíti a 23-dimenziós kauzális piaci mátrixot + ártömböket (1s felbontás)."""
    sl = idx_slice if idx_slice is not None else slice(None)
    ts = data["ts"][sl].astype(np.int64)
    bid = data["bid"][sl].astype(np.float64)
    ask = data["ask"][sl].astype(np.float64)
    mid = 0.5 * (bid + ask)
    spr = np.maximum(0.01, ask - bid)
    N = len(mid)

    # Tick-hozamok (valós ts-különbséggel indexelve — nem omlik össze apró 2-3s szüneteknél sem)
    def _ret(look_sec: int) -> np.ndarray:
        tgt = ts - look_sec
        pos = np.searchsorted(ts, tgt, side="right") - 1
        pos = np.clip(pos, 0, N - 1)
        out = mid - mid[pos]
        out[ts - ts[pos] > look_sec * 3 + 30] = 0.0
        return out

    r15 = _ret(15)
    r60 = _ret(60)
    r180 = _ret(180)
    r300 = _ret(300)

    box_lo = data["box_lo"][sl].astype(np.float64)
    box_hi = data["box_hi"][sl].astype(np.float64)
    box_eq = 0.5 * (box_lo + box_hi)
    box_w = np.maximum(2.0, box_hi - box_lo)
    atr_m1 = np.maximum(0.4, data["atr_m1"][sl].astype(np.float64))
    range_15m = np.maximum(atr_m1, data["range_15m"][sl].astype(np.float64))

    box_pos = np.clip((mid - box_eq) / (0.5 * box_w), -2.0, 2.0)
    outside_box = np.clip(np.maximum(0.0, np.maximum(mid - box_hi, box_lo - mid)) / np.maximum(0.5, atr_m1), 0.0, 2.0)

    smc_bias = data["smc_bias"][sl].astype(np.float64)
    polars_dir = data["polars_dir"][sl].astype(np.float64)
    polars_conf = data["polars_conf"][sl].astype(np.float64)
    chart_dir = data["chart_dir"][sl].astype(np.float64)
    chart_prob = data["chart_prob"][sl].astype(np.float64)
    zone_imb = np.clip(data["zone_imb"][sl].astype(np.float64), -1.0, 1.0)
    sweep_dir = np.clip(data["sweep_dir"][sl].astype(np.float64), -1.0, 1.0)
    mtf_signed = np.clip(data["mtf_signed"][sl].astype(np.float64), -1.0, 1.0)
    tcn_pl = data["tcn_p_long"][sl].astype(np.float64)
    tcn_ps = data["tcn_p_short"][sl].astype(np.float64)
    tcn_vote = np.clip(data["tcn_vote_norm"][sl].astype(np.float64), -1.0, 1.0)
    tcn_fast = np.clip(data["tcn_fast_dir"][sl].astype(np.float64), -1.0, 1.0)

    flow_delta = data["flow_delta"][sl].astype(np.float64)
    flow_mfi = data["flow_mfi"][sl].astype(np.float64)
    df_curve = data["df_curve"][sl].astype(np.float64)
    macd_hist = data["macd_hist"][sl].astype(np.float64)

    mkt = np.zeros((N, 23), dtype=np.float64)
    mkt[:, 0] = box_pos
    mkt[:, 1] = np.tanh((box_w / atr_m1) / 8.0)
    mkt[:, 2] = outside_box
    mkt[:, 3] = smc_bias
    mkt[:, 4] = polars_dir * np.clip((polars_conf - 45.0) / 45.0, 0.0, 1.2)
    mkt[:, 5] = chart_dir * np.clip((chart_prob - 45.0) / 45.0, 0.0, 1.2)
    mkt[:, 6] = zone_imb
    mkt[:, 7] = sweep_dir
    mkt[:, 8] = np.tanh((tcn_pl - tcn_ps) * 5.0)
    mkt[:, 9] = tcn_vote
    mkt[:, 10] = tcn_fast
    mkt[:, 11] = mtf_signed
    mkt[:, 12] = np.tanh((flow_delta - 50.0) / 45.0)   # Valós zero-lag Delta Force
    mkt[:, 13] = np.tanh(df_curve / 0.35)              # Valós zero-lag DF Pulse
    mkt[:, 14] = np.clip((flow_mfi - 50.0) / 50.0, -1.0, 1.0)  # Valós 3-as MFI
    mkt[:, 15] = np.tanh(macd_hist / 0.55)             # Valós 3/6 EMA MACD
    mkt[:, 16] = np.tanh(r15 / np.maximum(0.4, 0.5 * atr_m1))
    mkt[:, 17] = np.tanh(r60 / np.maximum(0.6, atr_m1))
    mkt[:, 18] = np.tanh(r180 / np.maximum(1.0, 1.8 * atr_m1))
    mkt[:, 19] = np.tanh(r300 / np.maximum(1.5, 2.5 * atr_m1))
    mkt[:, 20] = np.tanh((range_15m / atr_m1) / 8.0)
    mkt[:, 21] = np.tanh(atr_m1 / 3.5)
    mkt[:, 22] = np.clip(spr / np.maximum(0.3, atr_m1), 0.0, 1.0)

    # Kontinuus rezsim-pontszám (0=BOX oldalazás/csatorna, 1=RALI/KITÖRÉS)
    # Magas range_15m_atr + magas atr + erős MTF + erős Delta Force / outside_box -> RALI rezsim
    rally_score = (
        0.30 * np.clip((range_15m / np.maximum(0.8, atr_m1) - 4.0) / 8.0, 0.0, 1.0)
        + 0.25 * np.clip((atr_m1 - 1.8) / 3.0, 0.0, 1.0)
        + 0.20 * np.clip(outside_box, 0.0, 1.0)
        + 0.15 * np.clip((np.abs(mtf_signed) - 0.55) / 0.45, 0.0, 1.0)
        + 0.10 * np.clip((np.abs(flow_delta - 50.0) - 25.0) / 50.0, 0.0, 1.0)
    )

    return {
        "ts": ts,
        "bid": bid,
        "ask": ask,
        "spr": spr,
        "r15": r15,
        "r60": r60,
        "atr_m1": atr_m1,
        "box_lo": box_lo,
        "box_hi": box_hi,
        "mkt": mkt,
        "rally_score": rally_score,
    }


@njit(cache=True, fastmath=True)
def compute_regime_schedule_nb(rally_score, enter_thr: float = 0.42, exit_thr: float = 0.24, min_hold_steps: int = 180):
    """Hiszterézis-védett kauzális rezsim-kapcsoló ütemterv (0=BOX_SCALP, 1=RALLY_SURF)."""
    N = len(rally_score)
    reg = np.zeros(N, dtype=np.int64)
    cur = 0
    hold = 0
    for i in range(N):
        rs = rally_score[i]
        hold += 1
        if cur == 0 and rs >= enter_thr and hold >= 30:
            cur = 1
            hold = 0
        elif cur == 1 and rs <= exit_thr and hold >= min_hold_steps:
            cur = 0
            hold = 0
        reg[i] = cur
    return reg


@njit(cache=True, fastmath=True)
def _signal_dir_from_mkt(m_row, reg_mode: int) -> int:
    """Két-rezsimű tiszta iránylogika SMC doboz + TRA-TCN + MTF + Zero-Lag Delta Force alapján."""
    box_pos = m_row[0]
    smc_b = m_row[3]
    polars_s = m_row[4]
    chart_s = m_row[5]
    zone_imb = m_row[6]
    sweep_d = m_row[7]
    tcn_e = m_row[8]
    tcn_v = m_row[9]
    tcn_f = m_row[10]
    mtf_s = m_row[11]
    df_real = m_row[12]
    df_pulse = m_row[13]
    fast_macd = m_row[15]

    outside_box = m_row[2]
    smc_comp = 0.45 * polars_s + 0.30 * chart_s + 0.25 * smc_b
    tcn_comp = 0.55 * tcn_e + 0.25 * tcn_v + 0.20 * tcn_f
    flow_comp = 0.50 * df_real + 0.25 * df_pulse + 0.25 * fast_macd

    if reg_mode == 0:
        # BOX_SCALP: SMC + TRA-TCN + Zero-Lag közepe; doboz-tetőn/alján csak valódi együttes kitörésre lép!
        sc = 0.32 * smc_comp + 0.30 * tcn_comp + 0.22 * flow_comp + 0.16 * mtf_s
        d = 1 if sc >= 0.16 else (-1 if sc <= -0.16 else 0)
        brk_push = (abs(sc) >= 0.32 and (flow_comp * d) >= 0.10 and (tcn_comp * d) >= 0.08)
        if d == 1 and box_pos >= 0.78 and outside_box < 0.05 and (not brk_push):
            return 0
        if d == -1 and box_pos <= -0.78 and outside_box < 0.05 and (not brk_push):
            return 0
        return d
    else:
        # RALLY_SURF: SMC + TRA-TCN + MTF + Delta Force szinergia (doboz-tetőn csak valós kitörésre!)
        sc = 0.28 * smc_comp + 0.26 * tcn_comp + 0.24 * mtf_s + 0.22 * flow_comp
        d = 1 if sc >= 0.16 else (-1 if sc <= -0.16 else 0)
        if d == 1 and box_pos >= 0.88 and outside_box < 0.05 and abs(tcn_e) < 0.25:
            return 0
        if d == -1 and box_pos <= -0.88 and outside_box < 0.05 and abs(tcn_e) < 0.25:
            return 0
        return d


@njit(cache=True, fastmath=True)
def run_real_episode_nb(
    mode: int,       # 0=PPO train (single net), 1=greedy eval (single net), 2=dual-regime switched eval
    reg_mode: int,   # 0=BOX_SCALP, 1=RALLY_SURF (használt ha mode != 2)
    start_idx: int,
    end_idx: int,
    step_sec: int,
    ts, bid, ask, spr, r15, r60, atr_m1, mkt,
    regime_sched,    # per-tick regime array (ha mode == 2)
    wt0,             # BOX_SCALP weights tuple (24 arrays)
    wt1,             # RALLY_SURF weights tuple (24 arrays)
    ep_seed: int,
    low_dd_mode: int = 0,
):
    """
    Valós tick-ről-tick-re szimuláció (ZERO szintetikus csalás / brókeri skálázás nélkül).
    Visszaadja: (obs_buf, act_buf, logp_buf, rew_buf, val_buf, step_count, metrics[8])
      metrics: [balance, max_dd, n_trades, win_rate, profit_factor, early_cuts, arena_resets, avg_win_basket]
    """
    np.random.seed(ep_seed)
    max_pos = 12
    p_active = np.zeros(max_pos, dtype=np.int64)
    p_side = np.zeros(max_pos, dtype=np.int64)
    p_entry = np.zeros(max_pos, dtype=np.float64)
    p_peak = np.zeros(max_pos, dtype=np.float64)
    p_age = np.zeros(max_pos, dtype=np.int64)
    p_sl = np.zeros(max_pos, dtype=np.float64)

    pend_active = 0
    pend_side = 0
    pend_px = 0.0
    pend_age = 0

    balance = 0.0
    peak_eq = 0.0
    max_dd = 0.0
    n_trades = 0
    n_wins = 0
    gross_win = 0.0
    gross_loss = 0.0
    early_cuts = 0
    arena_resets = 0
    cooldown = 0
    basket_peak = 0.0
    n_baskets_win = 0

    max_steps = (end_idx - start_idx) // step_sec + 2
    obs_buf = np.zeros((max_steps, OBS_DIM_V2), dtype=np.float32)
    act_buf = np.zeros(max_steps, dtype=np.int64)
    logp_buf = np.zeros(max_steps, dtype=np.float32)
    rew_buf = np.zeros(max_steps, dtype=np.float32)
    val_buf = np.zeros(max_steps, dtype=np.float32)

    step_idx = 0
    prev_eq = 0.0
    prev_dd = 0.0
    prev_valid = False
    minus_streak = 0
    stag_steps = 0
    realized_bonus = 0.0

    for t in range(start_idx, end_idx):
        # Szünet detektálása (>60s lyuk esetén időszámláló reset)
        if t > start_idx and (ts[t] - ts[t - 1]) > 60:
            pend_active = 0

        b = bid[t]
        a = ask[t]
        cur_mid = 0.5 * (b + a)
        active_reg = regime_sched[t] if mode == 2 else reg_mode

        # Pending Limit teljesülés valós áron
        if pend_active == 1:
            pend_age += 1
            filled = (pend_side == 1 and a <= pend_px) or (pend_side == -1 and b >= pend_px)
            if filled:
                for i in range(max_pos):
                    if p_active[i] == 0:
                        p_active[i] = 1
                        p_side[i] = pend_side
                        p_entry[i] = pend_px
                        p_peak[i] = -COMM_PER_001
                        p_age[i] = 0
                        p_sl[i] = 0.0
                        break
                pend_active = 0
                pend_age = 0
            elif pend_age > 180 or abs(cur_mid - pend_px) > 6.5:
                pend_active = 0
                pend_age = 0

        # Nyitott pozíciók frissítése + Valós Bróker Natív Trailing SL (+$2.20 -> 60%, +$4.00 -> 78%)
        n_b = 0; n_s = 0
        buy_pl = 0.0; sell_pl = 0.0
        worst_idx = -1; worst_loss = 0.0; worst_side = 0; worst_age = 0
        best_pk = 0.0

        for i in range(max_pos):
            if p_active[i] == 1:
                p_age[i] += 1
                pnl = (b - p_entry[i]) if p_side[i] == 1 else (p_entry[i] - a)
                if pnl > p_peak[i]:
                    p_peak[i] = pnl
                if p_peak[i] > best_pk:
                    best_pk = p_peak[i]

                # Natív egyedi SL védelem (nyertes futtatása zúzás nélkül)
                if p_peak[i] >= 2.20:
                    lock_r = 0.78 if p_peak[i] >= 4.00 else 0.60
                    lock_usd = p_peak[i] * lock_r
                    if p_side[i] == 1:
                        cand_sl = p_entry[i] + lock_usd
                        if p_sl[i] <= 0.0 or cand_sl > p_sl[i]:
                            p_sl[i] = cand_sl
                    else:
                        cand_sl = p_entry[i] - lock_usd
                        if p_sl[i] <= 0.0 or cand_sl < p_sl[i]:
                            p_sl[i] = cand_sl

                sl_hit = False
                if p_sl[i] > 0.0:
                    if (p_side[i] == 1 and b <= p_sl[i]) or (p_side[i] == -1 and a >= p_sl[i]):
                        sl_hit = True

                if sl_hit:
                    net_sl = pnl - COMM_PER_001
                    balance += net_sl
                    n_trades += 1
                    if net_sl >= 0.0:
                        n_wins += 1
                        gross_win += net_sl
                        realized_bonus += min(6.0, 0.35 * net_sl + 0.18 * (net_sl ** 1.35))
                    else:
                        gross_loss += net_sl
                    p_active[i] = 0
                    continue

                if p_side[i] == 1:
                    n_b += 1
                    buy_pl += pnl
                else:
                    n_s += 1
                    sell_pl += pnl
                if pnl < worst_loss:
                    worst_loss = pnl
                    worst_idx = i
                    worst_side = p_side[i]
                    worst_age = p_age[i]

        n_tot = n_b + n_s
        tot_pl = buy_pl + sell_pl
        if n_tot > 0 and tot_pl > basket_peak:
            basket_peak = tot_pl
        elif n_tot == 0:
            basket_peak = 0.0

        # Globális ARENA -$10 Kosár StopLoss
        if n_tot >= 1 and tot_pl <= -10.0:
            b_net = 0.0
            for i in range(max_pos):
                if p_active[i] == 1:
                    pnl_c = (b - p_entry[i]) if p_side[i] == 1 else (p_entry[i] - a)
                    net_c = pnl_c - COMM_PER_001
                    balance += net_c
                    n_trades += 1
                    if net_c >= 0.0:
                        n_wins += 1; gross_win += net_c
                    else:
                        gross_loss += net_c
                    b_net += net_c
                    p_active[i] = 0
            pend_active = 0
            arena_resets += 1
            realized_bonus -= 5.5
            cooldown = 35
            n_b = 0; n_s = 0; n_tot = 0; tot_pl = 0.0; buy_pl = 0.0; sell_pl = 0.0; basket_peak = 0.0

        eq = balance + tot_pl
        if eq > peak_eq:
            peak_eq = eq
        dd = peak_eq - eq
        if dd > max_dd:
            max_dd = dd

        if cooldown > 0:
            cooldown -= 1

        if (t - start_idx) % step_sec == 0:
            if tot_pl < -0.35:
                minus_streak += 1
            else:
                minus_streak = 0

            if prev_valid:
                d_eq = eq - prev_eq
                dd_inc = max(0.0, dd - prev_dd)
                # Zárt láncú tőke-célzott jutalom (minden +tőke nyereség, mínusz/toporgás büntetés)
                if d_eq > 0.02:
                    stag_steps = 0
                    step_r = d_eq * (0.48 if prev_eq < balance else 0.42)
                elif d_eq < -0.02:
                    stag_steps = 0
                    step_r = d_eq * 0.46
                else:
                    stag_steps = min(50, stag_steps + 1)
                    step_r = -0.010 if n_tot > 0 else -0.003
                if mode == 0:
                    step_r += realized_bonus
                    if low_dd_mode == 1:
                        step_r -= 0.35 * dd_inc
                        if dd > 3.0:
                            step_r -= 0.22 * dd_inc * min(5.0, dd - 3.0)
                    # Mínuszban ülés büntetése gyógyulás hiányában
                    if minus_streak >= 18 and tot_pl < -0.50 and d_eq <= 0.015:
                        step_r -= 0.008 + 0.006 * min(6.0, -tot_pl)
                    # Nyereséges / tiszta konfluens jelzés elszalasztásának büntetése (ne bújjon 0-trade bunkerbe!)
                    if n_tot == 0 and abs(mkt[t][8]) >= 0.12 and (abs(mkt[t][11]) >= 0.35 or abs(mkt[t][0]) >= 0.65):
                        step_r -= 0.018
                realized_bonus = 0.0
                rew_buf[step_idx - 1] = step_r
            prev_eq = eq
            prev_dd = dd
            prev_valid = True

            obs = np.zeros(OBS_DIM_V2, dtype=np.float64)
            m_row = mkt[t]
            for j in range(23):
                obs[j] = m_row[j]
            obs[23] = float(n_b) / 4.0
            obs[24] = float(n_s) / 4.0
            obs[25] = float(n_b - n_s) / 4.0
            obs[26] = math.tanh(tot_pl / 5.0)
            obs[27] = math.tanh(worst_loss / 5.0)
            obs[28] = math.tanh(basket_peak / 5.0)
            obs[29] = float(pend_active * pend_side)

            wt = wt1 if active_reg == 1 else wt0
            probs, val = mlp_infer_v2_nb(obs, *wt)
            mprobs = probs.copy()

            sig_dir = _signal_dir_from_mkt(m_row, active_reg)
            step_min = max(1.10, min(2.40, 0.70 * atr_m1[t]))
            same_near = 0
            if sig_dir != 0:
                for i in range(max_pos):
                    if p_active[i] == 1 and p_side[i] == sig_dir and abs(cur_mid - p_entry[i]) < step_min:
                        same_near = 1
                        break

            # Akció-maszkolás (SMC + TRA-TCN + Zero-Lag Delta Force védelemmel, zero 14-period lag)
            sp_s_ld = r15[t] * sig_dir if sig_dir != 0 else 0.0
            atr_sc_ld = min(1.25, max(1.0, atr_m1[t] / 1.2))
            ld_sp_opp = (low_dd_mode == 1) and (sig_dir != 0) and (sp_s_ld <= -0.90 * atr_sc_ld)
            ld_sp_chase = (low_dd_mode == 1) and (sig_dir != 0) and (sp_s_ld >= 1.50 * atr_sc_ld)
            ld_sp_pend = (low_dd_mode == 1) and (sig_dir != 0) and (sp_s_ld <= -1.50 * atr_sc_ld)
            ld_box_edge = (low_dd_mode == 1) and (active_reg == 0) and (m_row[2] < 0.05) and ((sig_dir == -1 and m_row[0] <= -0.82) or (sig_dir == 1 and m_row[0] >= 0.82))

            if n_tot >= 6 or pend_active == 1 or cooldown > 0 or sig_dir == 0 or ld_sp_pend:
                mprobs[1] = 0.0
            if n_tot >= 6 or cooldown > 0 or sig_dir == 0 or same_near == 1 or ld_sp_opp or ld_sp_chase:
                mprobs[2] = 0.0
            if low_dd_mode == 1:
                wave_ok = (n_tot > 0) and (not ld_box_edge) and (
                    (tot_pl >= 1.10 and active_reg == 1)
                    or (active_reg == 0 and tot_pl >= 1.15 * max(1, n_tot) and n_tot < 4)
                )
            else:
                wave_ok = (n_tot > 0) and (
                    (tot_pl >= 1.10 and active_reg == 1)
                    or (tot_pl <= -2.00 and abs(r15[t]) >= 0.25)
                    or (active_reg == 0 and tot_pl >= 0.80 and n_tot < 4)
                )
            if (not wave_ok) or n_tot >= 6 or cooldown > 0 or sig_dir == 0 or same_near == 1 or ld_sp_opp or ld_sp_chase:
                mprobs[3] = 0.0
            # ABANDON_EARLY csak >=45s kor után; 4+ perces pangó mínuszt vagy ellenkező irányt időben vág!
            with_tr_w = (worst_side != 0) and (
                (worst_side * m_row[11] >= 0.45 and worst_side * m_row[12] >= -0.10)
            )
            if low_dd_mode == 1:
                stale_bag = (worst_age >= 180) and (worst_loss <= -1.65) and (not with_tr_w)
                cut_lim = -3.60 if (active_reg == 1 and with_tr_w) else -2.30
                hard_backstop = -3.40
            else:
                stale_bag = (worst_age >= 240) and (worst_loss <= -2.40) and (not with_tr_w)
                cut_lim = -5.80 if (active_reg == 1 and with_tr_w) else -3.40
                hard_backstop = -4.80
            if worst_idx < 0 or worst_age < 45 or ((worst_loss > cut_lim) and (not stale_bag)):
                mprobs[4] = 0.0
            harv_min = 1.60 if active_reg == 0 else 3.20
            if n_tot == 0 or tot_pl < harv_min:
                mprobs[5] = 0.0

            s_mp = 0.0
            for k in range(ACT_DIM_V2):
                s_mp += mprobs[k]
            if s_mp <= 1e-9:
                mprobs[0] = 1.0
            else:
                for k in range(ACT_DIM_V2):
                    mprobs[k] /= s_mp

            if mode == 0:
                u = np.random.random()
                c = 0.0
                act = 0
                for k in range(ACT_DIM_V2):
                    c += mprobs[k]
                    if u <= c:
                        act = k
                        break
            else:
                # Taktikai Policy + Konfidencia Küszöb kiértékelés (nem fagy le 0-trade argmax-bunkerbe!)
                enter_mass = mprobs[1] + mprobs[2]
                if n_tot >= 1 and mprobs[5] >= 0.18 and tot_pl >= harv_min:
                    act = 5
                elif worst_idx >= 0 and worst_age >= 45 and ((worst_loss <= cut_lim and mprobs[4] >= 0.12) or stale_bag or worst_loss <= hard_backstop):
                    act = 4
                elif n_tot > 0 and wave_ok and mprobs[3] >= 0.14 and same_near == 0 and sig_dir != 0:
                    act = 3
                elif sig_dir != 0 and n_tot < (4 if active_reg == 0 else 6) and enter_mass >= 0.16:
                    if mprobs[2] >= mprobs[1] * 0.85 and mprobs[2] > 0.0 and same_near == 0:
                        act = 2
                    elif mprobs[1] > 0.0:
                        act = 1
                    elif mprobs[2] > 0.0 and same_near == 0:
                        act = 2
                    else:
                        act = 0
                else:
                    act = 0

            if mode == 0:
                for j in range(OBS_DIM_V2):
                    obs_buf[step_idx, j] = obs[j]
                act_buf[step_idx] = act
                logp_buf[step_idx] = math.log(max(1e-8, mprobs[act]))
                val_buf[step_idx] = val
            step_idx += 1

            # Végrehajtás
            if act == 5 and n_tot >= 1:
                b_net = 0.0
                for i in range(max_pos):
                    if p_active[i] == 1:
                        pnl_h = (b - p_entry[i]) if p_side[i] == 1 else (p_entry[i] - a)
                        net_h = pnl_h - COMM_PER_001
                        balance += net_h
                        n_trades += 1
                        if net_h >= 0.0:
                            n_wins += 1; gross_win += net_h
                        else:
                            gross_loss += net_h
                        b_net += net_h
                        p_active[i] = 0
                pend_active = 0
                if b_net >= 0.0:
                    n_baskets_win += 1
                    ret_b = 0.50 if (basket_peak >= 2.0 and b_net >= basket_peak * 0.72) else 0.0
                    realized_bonus += min(6.5, 0.40 * b_net + 0.20 * (b_net ** 1.4)) + ret_b
                else:
                    realized_bonus -= min(5.5, 0.40 * (-b_net))
                cooldown = 6 if active_reg == 0 else 8
            elif act == 4 and worst_idx >= 0:
                net_c = worst_loss - COMM_PER_001
                balance += net_c
                n_trades += 1
                early_cuts += 1
                if net_c >= 0.0:
                    n_wins += 1; gross_win += net_c
                else:
                    gross_loss += net_c
                # Ha valós ellenkező trendből mentett ki időben -> enyhe jutalom; ha felesleges vágás -> büntetés
                _cut_rew_thr = -2.0 if low_dd_mode == 1 else -3.0
                if not with_tr_w and worst_loss <= _cut_rew_thr:
                    realized_bonus += 0.25
                else:
                    realized_bonus -= 0.45
                p_active[worst_idx] = 0
                cooldown = 4
            elif act == 1 and sig_dir != 0 and pend_active == 0 and n_tot < 6:
                dist = max(0.85, min(2.40, 0.75 * atr_m1[t])) if active_reg == 0 else max(1.10, min(2.80, 0.85 * atr_m1[t]))
                pend_px = (b - dist) if sig_dir == 1 else (a + dist)
                pend_side = sig_dir
                pend_active = 1
                pend_age = 0
                cooldown = 3
            elif act in (2, 3) and sig_dir != 0 and n_tot < 6 and same_near == 0:
                t_exec = min(end_idx - 1, t + 1)
                fill_px = ask[t_exec] if sig_dir == 1 else bid[t_exec]
                for i in range(max_pos):
                    if p_active[i] == 0:
                        p_active[i] = 1
                        p_side[i] = sig_dir
                        p_entry[i] = fill_px
                        p_peak[i] = -COMM_PER_001
                        p_age[i] = 0
                        p_sl[i] = 0.0
                        break
                cooldown = 4 if active_reg == 1 else 6

    # Epizód végi nyitottak zárása valós záró áron
    if end_idx > start_idx:
        fb = bid[end_idx - 1]
        fa = ask[end_idx - 1]
        for i in range(max_pos):
            if p_active[i] == 1:
                pnl_f = (fb - p_entry[i]) if p_side[i] == 1 else (p_entry[i] - fa)
                net_f = pnl_f - COMM_PER_001
                balance += net_f
                n_trades += 1
                if net_f >= 0.0:
                    n_wins += 1; gross_win += net_f
                else:
                    gross_loss += net_f

    wr = (100.0 * n_wins / max(1, n_trades))
    pf = gross_win / max(0.01, -gross_loss)
    met = np.array([
        balance, max_dd, float(n_trades), wr, pf, float(early_cuts), float(arena_resets),
        balance / max(1.0, float(n_baskets_win))
    ], dtype=np.float64)
    return obs_buf[:step_idx], act_buf[:step_idx], logp_buf[:step_idx], rew_buf[:step_idx], val_buf[:step_idx], step_idx, met


class XAUUSDRealDuelistGymEnv(gym.Env):
    """
    Szabványos Gymnasium (`gymnasium.Env`) környezet két-rezsimű (BOX_SCALP / RALLY_SURF)
    XAUUSD valós 1s adatsorra — közvetlen `reset()` / `step()` API-val ellenőrzéshez és PPO-hoz.
    """
    metadata = {"render_modes": []}

    def __init__(self, track: Dict[str, np.ndarray], reg_mode: int = 0, start_idx: int = 0, end_idx: Optional[int] = None, step_sec: int = 3):
        super().__init__()
        self.track = track
        self.reg_mode = int(reg_mode)
        self.start_idx = int(start_idx)
        self.end_idx = int(len(track["bid"]) - 1 if end_idx is None else end_idx)
        self.step_sec = int(step_sec)
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(OBS_DIM_V2,), dtype=np.float32)
        self.action_space = spaces.Discrete(ACT_DIM_V2)
        self._reset_state()

    def _reset_state(self):
        self.t = self.start_idx
        self.positions: List[Dict] = []
        self.pend: Optional[Dict] = None
        self.balance = 0.0
        self.prev_eq = 0.0
        self.basket_peak = 0.0
        self.cooldown = 0

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self._reset_state()
        return self._get_obs(), {"t": self.t}

    def _get_obs(self) -> np.ndarray:
        obs = np.zeros(OBS_DIM_V2, dtype=np.float32)
        obs[:23] = self.track["mkt"][self.t].astype(np.float32)
        b = self.track["bid"][self.t]
        a = self.track["ask"][self.t]
        n_b = sum(1 for p in self.positions if p["side"] == 1)
        n_s = len(self.positions) - n_b
        tot_pl = sum((b - p["entry"]) if p["side"] == 1 else (p["entry"] - a) for p in self.positions)
        worst = min([0.0] + [(b - p["entry"]) if p["side"] == 1 else (p["entry"] - a) for p in self.positions])
        obs[23] = n_b / 4.0
        obs[24] = n_s / 4.0
        obs[25] = (n_b - n_s) / 4.0
        obs[26] = math.tanh(tot_pl / 5.0)
        obs[27] = math.tanh(worst / 5.0)
        obs[28] = math.tanh(self.basket_peak / 5.0)
        obs[29] = float(self.pend["side"] if self.pend else 0)
        return obs

    def step(self, action: int):
        b = self.track["bid"][self.t]
        a = self.track["ask"][self.t]
        m_row = self.track["mkt"][self.t]
        sig_dir = _signal_dir_from_mkt(m_row, self.reg_mode)

        if self.pend is not None:
            ps = self.pend["side"]
            ppx = self.pend["px"]
            if (ps == 1 and a <= ppx) or (ps == -1 and b >= ppx):
                self.positions.append({"side": ps, "entry": ppx, "age": 0})
                self.pend = None
            elif self.t - self.pend["t0"] > 180:
                self.pend = None

        if action == 5 and len(self.positions) > 0:
            for p in self.positions:
                pnl = (b - p["entry"]) if p["side"] == 1 else (p["entry"] - a)
                self.balance += pnl - COMM_PER_001
            self.positions.clear()
            self.pend = None
            self.basket_peak = 0.0
        elif action == 4 and len(self.positions) > 0:
            worst_i = min(range(len(self.positions)), key=lambda i: (b - self.positions[i]["entry"]) if self.positions[i]["side"] == 1 else (self.positions[i]["entry"] - a))
            pw = self.positions.pop(worst_i)
            pnl = (b - pw["entry"]) if pw["side"] == 1 else (pw["entry"] - a)
            self.balance += pnl - COMM_PER_001
        elif action == 1 and sig_dir != 0 and self.pend is None and len(self.positions) < 6:
            dist = 1.20
            self.pend = {"side": sig_dir, "px": (b - dist) if sig_dir == 1 else (a + dist), "t0": self.t}
        elif action in (2, 3) and sig_dir != 0 and len(self.positions) < 6:
            fill = a if sig_dir == 1 else b
            self.positions.append({"side": sig_dir, "entry": fill, "age": 0})

        self.t = min(self.end_idx, self.t + self.step_sec)
        nb = self.track["bid"][self.t]
        na = self.track["ask"][self.t]
        tot_pl = sum((nb - p["entry"]) if p["side"] == 1 else (p["entry"] - na) for p in self.positions)
        if tot_pl > self.basket_peak:
            self.basket_peak = tot_pl
        eq = self.balance + tot_pl
        rew = float((eq - self.prev_eq) * 0.45)
        self.prev_eq = eq
        terminated = self.t >= self.end_idx
        return self._get_obs(), rew, terminated, False, {"balance": self.balance, "equity": eq}
