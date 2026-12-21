#!/usr/bin/env python3
"""
MTF Drift Analyzer (M5 / M15 / M30) + Numba-JIT Fat-Tailed MCTS & Combinatorial Subset Pruner
Nem igényel M15/M30-ra átképzett neurális hálót: tiszta árszerkezet (HH/HL vs LH/LL),
EMA-lejtés és ATR-normalizált folyamatos elmozdulás alapján ismeri fel a hirtelen
és közepes erősségű trendeket, majd Numba-JIT UCB1-Tuned (Student-t + Jump-Diffusion)
MCTS rolloutokkal és egzakt 2^k kombinatorikai részhalmaz-optimalizálással dönt
az ellentrendű vétóról és a legoptimálisabb pozíció-metszésről.
"""
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from numba import njit
    HAS_NUMBA = True
except Exception:  # pragma: no cover
    HAS_NUMBA = False
    def njit(*args, **kwargs):
        def wrapper(fn):
            return fn
        return wrapper


@njit(cache=True, fastmath=True)
def _ema_nb(arr: np.ndarray, span: int) -> np.ndarray:
    alpha = 2.0 / (span + 1.0)
    res = np.empty_like(arr)
    res[0] = arr[0]
    for i in range(1, arr.shape[0]):
        res[i] = alpha * arr[i] + (1.0 - alpha) * res[i - 1]
    return res


@njit(cache=True, fastmath=True)
def _mcts_rollout_kernel(
    drift_sign: float,
    mtf_strength: float,
    step_vol: float,
    drift_per_step: float,
    counter_lots: float,
    counter_pl: float,
    trend_lots: float,
    mult: float,
    n_rollouts: int,
    horizon: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Numba-JIT gyorsított 4-karú UCB1-Tuned MCTS fat-tailed Student-t (df=4) + Jump-Diffusion ágpályákkal.
    Karok:
      0 = ALLOW_BOTH
      1 = TREND_ONLY
      2 = PRUNE_LIGHT (~35% ellentrend metszés)
      3 = PRUNE_HEAVY (~65% ellentrend metszés)
    Visszaadja: (mean_scores[4], cvar95_risks[4], visits[4])
    """
    np.random.seed(seed)
    visits = np.zeros(4, dtype=np.int64)
    totals = np.zeros(4, dtype=np.float64)
    sq_totals = np.zeros(4, dtype=np.float64)
    arm_evs = np.zeros((4, n_rollouts), dtype=np.float64)

    # Student-t (df=4) variancia-skálázás: std = sqrt(df / (df - 2)) = sqrt(2) -> osztás sqrt(2)-vel
    t_scale = 1.0 / math.sqrt(2.0)
    jump_prob = 0.04 + 0.06 * mtf_strength  # Erősebb driftben gyakoribb a trend-irányú megugrás

    for r in range(n_rollouts):
        if r < 4:
            arm = r
        else:
            ln_r = math.log(float(r))
            best_ucb = -1e18
            arm = 0
            for a in range(4):
                v = float(visits[a])
                mean_a = totals[a] / v
                var_a = max(0.0, (sq_totals[a] / v) - mean_a * mean_a)
                # UCB1-Tuned felső konfidenciakorlát
                v_term = var_a + math.sqrt(2.0 * ln_r / v)
                explore = math.sqrt((ln_r / v) * min(0.25, v_term))
                ucb = mean_a + 1.5 * explore
                if ucb > best_ucb:
                    best_ucb = ucb
                    arm = a

        # Fat-tailed Student-t(df=4) + Poisson Jump-Diffusion útvonal szimuláció
        dp = 0.0
        for _ in range(horizon):
            # Student-t(4) = N(0,1) / sqrt(Chi2(4)/4)
            z = np.random.normal(0.0, 1.0)
            chi2_4 = (
                np.random.normal(0.0, 1.0) ** 2
                + np.random.normal(0.0, 1.0) ** 2
                + np.random.normal(0.0, 1.0) ** 2
                + np.random.normal(0.0, 1.0) ** 2
            )
            t_shock = z / math.sqrt(max(1e-6, chi2_4 * 0.25)) * t_scale
            jump = 0.0
            if np.random.random() < jump_prob:
                # 75% eséllyel drift irányú ugrás, 25% ellentétes squeeze
                j_dir = drift_sign if np.random.random() < 0.75 else -drift_sign
                jump = j_dir * step_vol * (1.4 + np.random.random() * 1.2)
            dp += drift_per_step + step_vol * t_shock + jump

        signed_dp = drift_sign * dp

        carry_base = (
            max(0.0, -counter_pl) * 0.08 + max(0.0, counter_lots - 0.01) * 32.0
        ) * max(0.30, mtf_strength)
        unlock_trend = 0.01 if (counter_lots >= 0.02 and counter_pl <= -3.0) else 0.0

        if arm == 0:  # ALLOW_BOTH
            sim_counter = counter_lots + 0.02
            sim_trend = trend_lots + 0.01
            pen = 0.45 + carry_base * 1.15 if counter_lots > 0.0 else 0.0
            ev = (sim_trend * signed_dp - sim_counter * signed_dp) * mult - pen
        elif arm == 1:  # TREND_ONLY
            sim_counter = counter_lots
            sim_trend = trend_lots
            ev = (sim_trend * signed_dp - sim_counter * signed_dp) * mult - carry_base
        elif arm == 2:  # PRUNE_LIGHT
            cut_ratio = 0.38
            # Sunk-cost mentes opciós költség (korlátozva) + megmaradó tőkelekötési kockázat
            opt_cost = min(1.50, max(0.25, -counter_pl * 0.035)) if counter_pl < -0.8 else 0.25
            sim_counter = max(0.0, counter_lots * (1.0 - cut_ratio))
            sim_trend = trend_lots + unlock_trend
            ev = (
                (sim_trend * signed_dp - sim_counter * signed_dp) * mult
                - carry_base * (1.0 - cut_ratio)
                - opt_cost * cut_ratio
            )
        else:  # PRUNE_HEAVY
            cut_ratio = 0.68
            opt_cost = min(2.20, max(0.40, -counter_pl * 0.035)) if counter_pl < -1.5 else 0.40
            sim_counter = max(0.0, counter_lots * (1.0 - cut_ratio))
            sim_trend = trend_lots + (unlock_trend * 1.5)
            ev = (
                (sim_trend * signed_dp - sim_counter * signed_dp) * mult
                - carry_base * (1.0 - cut_ratio)
                - opt_cost * cut_ratio
            )

        idx_v = visits[arm]
        arm_evs[arm, idx_v] = ev
        visits[arm] = idx_v + 1
        totals[arm] += ev
        sq_totals[arm] += ev * ev

    means = np.zeros(4, dtype=np.float64)
    cvars = np.zeros(4, dtype=np.float64)
    for a in range(4):
        v = visits[a]
        if v > 0:
            means[a] = totals[a] / float(v)
            vals = np.sort(arm_evs[a, :v])
            tail_n = max(1, int(math.ceil(0.05 * float(v))))
            tail_sum = 0.0
            for k in range(tail_n):
                tail_sum += vals[k]
            cvars[a] = tail_sum / float(tail_n)

    return means, cvars, visits


@njit(cache=True, fastmath=True)
def _combinatorial_subset_prune_kernel(
    lots: np.ndarray,
    pnls: np.ndarray,
    ages: np.ndarray,
    trend_lots: float,
    expected_signed_dp: float,
    tail_signed_dp: float,
    mult: float,
    max_cut_frac: float,
    cvar_lambda: float,
) -> Tuple[int, float]:
    """
    Egzakt 2^N kombinatorikai részhalmaz-optimalizáló a nyitott ellentrendű pozíciókra.
    Megkeresi azt a lezárandó S részhalmazt (bitmaszk), amely maximalizálja a
    kockázattal korrigált várható értéket:
      Obj(S) = E[ΔEquity(S)] + λ * (CVaR_95(S) - CVaR_95(∅)) - CutPenalty(S) + MarginRelief(S)
    """
    n = lots.shape[0]
    if n == 0:
        return 0, 0.0

    total_lots = 0.0
    for i in range(n):
        total_lots += lots[i]

    # Alapérték (∅: semmit nem zárunk le)
    base_ev = (trend_lots - total_lots) * expected_signed_dp * mult
    base_tail = (trend_lots - total_lots) * tail_signed_dp * mult
    base_obj = base_ev + cvar_lambda * base_tail

    best_mask = 0
    best_obj = base_obj
    n_subsets = 1 << n

    for mask in range(1, n_subsets):
        cut_lots = 0.0
        cut_pnl = 0.0
        cut_cnt = 0
        age_bonus = 0.0
        for i in range(n):
            if (mask >> i) & 1:
                cut_lots += lots[i]
                cut_pnl += pnls[i]
                cut_cnt += 1
                if ages[i] >= 90.0:
                    age_bonus += 0.22

        if total_lots > 1e-6 and (cut_lots / total_lots) > max_cut_frac + 0.05:
            continue

        rem_lots = total_lots - cut_lots
        ev_rem = (trend_lots - rem_lots) * expected_signed_dp * mult
        tail_rem = (trend_lots - rem_lots) * tail_signed_dp * mult

        # Sunk-cost mentes opciós veszteség-korlát + stratégiai hely/margin felszabadító prémium
        realized_term = (
            -min(1.65 * float(cut_cnt), abs(cut_pnl) * 0.14)
            if cut_pnl < 0.0
            else cut_pnl * 0.65
        )
        relief = 0.55 * float(cut_cnt) + age_bonus

        obj = ev_rem + cvar_lambda * tail_rem + realized_term + relief
        if obj > best_obj:
            best_obj = obj
            best_mask = mask

    return best_mask, (best_obj - base_obj)


TACTICAL_ARMS = (
    "HOLD_WAVE",
    "SCALE_IN_TREND",
    "PLACE_PULLBACK_LIMIT",
    "DEPLOY_CTR_TRAPS",
    "HARVEST_KEEP_CTR",
    "PRUNE_LOSER",
)


@njit(cache=True, fastmath=True)
def _tactical_wave_mcts_kernel(
    playbook_id: int,
    target_lots_u: float,
    trap_target: float,
    trail_patience: float,
    sig_dir: int,
    comp_score: float,
    flow_score: float,
    mtf_strength: float,
    step_vol: float,
    spread_px: float,
    lot_unit: float,
    mult: float,
    buy_lots: float,
    sell_lots: float,
    buy_pl: float,
    sell_pl: float,
    tot_pl: float,
    peak_pl: float,
    n_trend: int,
    n_counter: int,
    same_near: int,
    has_trend_pend: int,
    n_ctr_pends: int,
    atr_px: float,
    n_rollouts: int,
    horizon: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Meta-NN Playbook által vezérelt 6-karú Numba-JIT UCB1-Tuned MCTS taktikai végrehajtó.
    Karok:
      0 = HOLD_WAVE
      1 = SCALE_IN_TREND (piaci ráépítés trendirányba)
      2 = PLACE_PULLBACK_LIMIT (visszahúzás-váró LIMIT trendirányba)
      3 = DEPLOY_CTR_TRAPS (1-2 ellenoldali visszapattanás-csapda LIMIT)
      4 = HARVEST_KEEP_CTR (nyerő oldal aratása, ellenoldali csapdák MEGTARTÁSA)
      5 = PRUNE_LOSER (toxikus ellentrendű pozíció vágása)
    """
    np.random.seed(seed)
    eligible = np.zeros(6, dtype=np.int64)
    eligible[0] = 1  # HOLD_WAVE mindig választható

    trend_lots = buy_lots if sig_dir >= 0 else sell_lots
    counter_lots = sell_lots if sig_dir >= 0 else buy_lots
    counter_pl = sell_pl if sig_dir >= 0 else buy_pl
    trend_pl = buy_pl if sig_dir >= 0 else sell_pl
    dir_sign = float(sig_dir)

    max_trend_u = max(1, min(4, int(round(target_lots_u))))
    if playbook_id == 0:  # STAND_DOWN
        if n_counter > 0 and counter_pl < -1.85:
            eligible[5] = 1
    else:
        # Szigoru pyramiding: piaci raepites csak valodi osszhang + pluszos kosar mellett (vege a vak Press=30 sorozasnak!)
        strong_align = (abs(comp_score) >= 0.34) and ((comp_score * dir_sign) > 0) and ((flow_score * dir_sign) >= 0.08 or mtf_strength >= 0.32)
        pyramid_ok = (n_trend == 0) or (trend_pl >= 1.15 * float(n_trend) and strong_align)
        if sig_dir != 0 and playbook_id in (2, 3) and pyramid_ok and n_trend < max_trend_u and same_near == 0 and (n_trend + n_counter) < 5:
            eligible[1] = 1
        elif sig_dir != 0 and playbook_id == 1 and (n_trend + n_counter) == 0 and same_near == 0 and abs(comp_score) >= 0.28:
            eligible[1] = 1

        if sig_dir != 0 and playbook_id in (1, 2, 3) and n_trend < 3 and has_trend_pend == 0 and (n_trend + n_counter) < 5:
            eligible[2] = 1

        # Barmilyen nyitott pozicional vagy belépésnel tamogatott ketoldali pending-vedelem (ha n_counter == 0)
        max_ctr_want = min(2 if playbook_id in (1, 4) else 1, max(0, int(round(trap_target))))
        if (n_trend > 0 or sig_dir != 0) and n_counter == 0 and max_ctr_want > 0 and n_ctr_pends < max_ctr_want:
            eligible[3] = 1

        # Korai aratas csak RANGE-ben (1.55+) vagy HARVEST playbooknal, trendben csak visszahuzasra
        drawdown_from_peak = max(0.0, peak_pl - tot_pl)
        retrace_hit = (peak_pl >= max(5.2, 2.3 * atr_px) and drawdown_from_peak >= max(1.6, (1.0 - trail_patience) * 0.48 * peak_pl))
        if (n_trend + n_counter) > 0:
            if playbook_id == 4 and tot_pl > 0.45:
                eligible[4] = 1
            elif playbook_id == 1 and tot_pl >= 1.55:
                eligible[4] = 1
            elif playbook_id in (2, 3) and retrace_hit:
                eligible[4] = 1

        if n_counter > 0 and counter_pl <= -1.75 and (abs(comp_score) >= 0.18 or mtf_strength >= 0.22):
            eligible[5] = 1

    visits = np.zeros(6, dtype=np.int64)
    totals = np.zeros(6, dtype=np.float64)
    sq_totals = np.zeros(6, dtype=np.float64)
    arm_evs = np.zeros((6, n_rollouts), dtype=np.float64)

    t_scale = 1.0 / math.sqrt(2.0)
    base_drift = dir_sign * max(0.0, abs(comp_score) * 0.60 + abs(flow_score) * 0.40) * step_vol * 0.68
    jump_prob = 0.05 + 0.08 * min(1.0, abs(comp_score))
    cost_open = spread_px * lot_unit * mult * 1.15

    for r in range(n_rollouts):
        arm = -1
        for a in range(6):
            if eligible[a] == 1 and visits[a] == 0:
                arm = a
                break
        if arm < 0:
            ln_r = math.log(float(max(2, r)))
            best_ucb = -1e18
            arm = 0
            for a in range(6):
                if eligible[a] == 0:
                    continue
                v = float(visits[a])
                mean_a = totals[a] / v
                var_a = max(0.0, (sq_totals[a] / v) - mean_a * mean_a)
                v_term = var_a + math.sqrt(2.0 * ln_r / v)
                explore = math.sqrt((ln_r / v) * min(0.50, v_term))
                ucb = mean_a + 1.45 * explore
                if ucb > best_ucb:
                    best_ucb = ucb
                    arm = a

        dp = 0.0
        max_up = 0.0
        max_dn = 0.0
        for s in range(horizon):
            z = np.random.normal(0.0, 1.0)
            chi2_4 = (
                np.random.normal(0.0, 1.0) ** 2
                + np.random.normal(0.0, 1.0) ** 2
                + np.random.normal(0.0, 1.0) ** 2
                + np.random.normal(0.0, 1.0) ** 2
            )
            t_shock = z / math.sqrt(max(1e-6, chi2_4 * 0.25)) * t_scale
            jump = 0.0
            if np.random.random() < jump_prob:
                j_dir = dir_sign if (dir_sign != 0.0 and np.random.random() < 0.78) else (-dir_sign if dir_sign != 0.0 else (1.0 if np.random.random() < 0.5 else -1.0))
                jump = j_dir * step_vol * (1.3 + np.random.random() * 1.4)
            step_move = base_drift + step_vol * t_shock + jump
            dp += step_move
            signed_cur = dir_sign * dp if sig_dir != 0 else dp
            if signed_cur > max_up:
                max_up = signed_cur
            if signed_cur < max_dn:
                max_dn = signed_cur

        signed_dp = dir_sign * dp if sig_dir != 0 else 0.0
        net_live_lots = trend_lots - counter_lots
        retrace_gap = max(0.0, max_up - signed_dp)

        if arm == 0:  # HOLD_WAVE
            ev = tot_pl + net_live_lots * signed_dp * mult
            if playbook_id == 3 and eligible[1] == 1 and n_trend < max_trend_u:
                ev -= 0.45
        elif arm == 1:  # SCALE_IN_TREND
            ev = tot_pl + (net_live_lots + lot_unit) * signed_dp * mult - cost_open
            if playbook_id == 3:
                ev += 0.35 * max(0.0, comp_score * dir_sign)
        elif arm == 2:  # PLACE_PULLBACK_LIMIT
            dip_thr = -max(0.75, 0.75 * atr_px)
            filled = 1.0 if max_dn <= dip_thr else 0.0
            ev = tot_pl + net_live_lots * signed_dp * mult + filled * max(0.0, signed_dp - dip_thr) * lot_unit * mult - 0.15 * filled * cost_open
        elif arm == 3:  # DEPLOY_CTR_TRAPS
            trap_dist = max(1.30, 1.35 * atr_px)
            bounce_gain = max(0.0, retrace_gap - spread_px) if max_up >= trap_dist else 0.0
            ctr_ev = bounce_gain * lot_unit * mult - 0.10 * cost_open
            if max_up >= trap_dist and signed_dp > max_up * 0.85:
                overshoot = max(0.0, signed_dp - trap_dist)
                ctr_ev -= overshoot * lot_unit * mult * 0.55
            ev = tot_pl + net_live_lots * signed_dp * mult + ctr_ev + (0.28 if playbook_id in (3, 4) else 0.05)
        elif arm == 4:  # HARVEST_KEEP_CTR
            trap_keep_ev = (0.35 * retrace_gap * lot_unit * mult) if n_ctr_pends > 0 else 0.0
            ev = tot_pl + trap_keep_ev - (0.30 if playbook_id in (2, 3) and tot_pl < 4.5 else 0.0)
        else:  # PRUNE_LOSER
            ev = (tot_pl - counter_pl * 0.5) + (trend_lots - 0.5 * counter_lots) * signed_dp * mult - abs(counter_pl) * 0.25

        idx_v = visits[arm]
        arm_evs[arm, idx_v] = ev
        visits[arm] = idx_v + 1
        totals[arm] += ev
        sq_totals[arm] += ev * ev

    means = np.full(6, -1e9, dtype=np.float64)
    cvars = np.zeros(6, dtype=np.float64)
    for a in range(6):
        v = visits[a]
        if eligible[a] == 1 and v > 0:
            means[a] = totals[a] / float(v)
            vals = np.sort(arm_evs[a, :v])
            tail_n = max(1, int(math.ceil(0.05 * float(v))))
            tsum = 0.0
            for k in range(tail_n):
                tsum += vals[k]
            cvars[a] = tsum / float(tail_n)
    return means, cvars, visits, eligible


def _resample_ohlc(bars: List[Dict], tf_minutes: int) -> List[Dict]:
    """M1 barok gyors összefogása M5/M15/M30 gyertyákba időbélyeg vagy index alapján."""
    if not bars or tf_minutes <= 1:
        return bars
    out: List[Dict] = []
    bucket_sec = tf_minutes * 60
    cur_bucket = None
    cur_bar = None

    for idx, b in enumerate(bars):
        t = b.get("time")
        if isinstance(t, (int, float)) and t > 1e8:
            bkt = int(t // bucket_sec)
        else:
            bkt = idx // tf_minutes

        o = float(b.get("open", b.get("close", 0.0)))
        h = float(b.get("high", o))
        l = float(b.get("low", o))
        c = float(b.get("close", o))
        if cur_bucket != bkt:
            if cur_bar is not None:
                out.append(cur_bar)
            cur_bucket = bkt
            cur_bar = {"open": o, "high": h, "low": l, "close": c}
        else:
            cur_bar["high"] = max(cur_bar["high"], h)
            cur_bar["low"] = min(cur_bar["low"], l)
            cur_bar["close"] = c
    if cur_bar is not None:
        out.append(cur_bar)
    return out


def _tf_drift_score(tf_bars: List[Dict], curr_price: float) -> Tuple[float, float]:
    """Visszaadja egy idősík irány-pontszámát (-1.0 .. +1.0) és az ATR-jét."""
    if len(tf_bars) < 8:
        return 0.0, 0.0

    closes = np.array([float(b["close"]) for b in tf_bars], dtype=np.float64)
    highs = np.array([float(b["high"]) for b in tf_bars], dtype=np.float64)
    lows = np.array([float(b["low"]) for b in tf_bars], dtype=np.float64)

    tr = np.maximum(
        highs[1:] - lows[1:],
        np.maximum(np.abs(highs[1:] - closes[:-1]), np.abs(lows[1:] - closes[:-1])),
    )
    atr = float(np.mean(tr[-10:])) if len(tr) >= 1 else 0.0
    eps = max(atr, curr_price * 1e-4, 1e-6)

    struct = 0.0
    if highs[-1] > highs[-2] and lows[-1] >= lows[-2]:
        struct += 0.35
    elif highs[-1] <= highs[-2] and lows[-1] < lows[-2]:
        struct -= 0.35
    if highs[-2] > highs[-3] and lows[-2] >= lows[-3]:
        struct += 0.25
    elif highs[-2] <= highs[-3] and lows[-2] < lows[-3]:
        struct -= 0.25

    ema_fast = _ema_nb(closes, 5)
    ema_slow = _ema_nb(closes, 13)
    ema_diff_atr = (ema_fast[-1] - ema_slow[-1]) / eps
    ema_slope_atr = (ema_fast[-1] - ema_fast[-3]) / eps
    ema_score = max(-0.45, min(0.45, ema_diff_atr * 0.35 + ema_slope_atr * 0.35))

    d3 = (curr_price - closes[-4]) / eps if len(closes) >= 4 else 0.0
    d6 = (curr_price - closes[-7]) / eps if len(closes) >= 7 else d3
    drift_score = max(-0.65, min(0.65, d3 * 0.22 + d6 * 0.18))

    total = max(-1.0, min(1.0, struct + ema_score + drift_score))
    return total, atr


class MTFDriftAnalyzer:
    """M5 / M15 / M30 folyamatos trend- és esés/emelkedés-detektor."""

    @staticmethod
    def analyze(bars: List[Dict], curr_price: float) -> Dict:
        if not bars or len(bars) < 30 or curr_price <= 0:
            return {
                "bias": "NEUTRAL",
                "strength": 0.0,
                "m5": 0.0,
                "m15": 0.0,
                "m30": 0.0,
                "atr_m15": 0.0,
            }

        m5_bars = _resample_ohlc(bars[-240:], 5)
        m15_bars = _resample_ohlc(bars[-420:], 15)
        m30_bars = _resample_ohlc(bars[-500:], 30)

        s_m5, _ = _tf_drift_score(m5_bars, curr_price)
        s_m15, atr_m15 = _tf_drift_score(m15_bars, curr_price)
        s_m30, _ = _tf_drift_score(m30_bars, curr_price)

        weights = 0.0
        weighted = 0.0
        if len(m5_bars) >= 8:
            weighted += 0.30 * s_m5
            weights += 0.30
        if len(m15_bars) >= 8:
            weighted += 0.40 * s_m15
            weights += 0.40
        if len(m30_bars) >= 8:
            weighted += 0.30 * s_m30
            weights += 0.30

        score = (weighted / weights) if weights > 0 else 0.0
        strength = min(1.0, abs(score))

        if score >= 0.18:
            bias = "BULLISH"
        elif score <= -0.18:
            bias = "BEARISH"
        else:
            bias = "NEUTRAL"

        return {
            "bias": bias,
            "strength": round(strength, 3),
            "m5": round(s_m5, 3),
            "m15": round(s_m15, 3),
            "m30": round(s_m30, 3),
            "atr_m15": round(atr_m15, 3),
        }


class MCTSTacticalSimulator:
    """
    Numba-JIT UCB1-Tuned MCTS + Kombinatorikai Részhalmaz Optimalizáló.
    """

    RAW_ACTIONS = ("ALLOW_BOTH", "TREND_ONLY", "PRUNE_LIGHT", "PRUNE_HEAVY")
    _WARMED_UP = False

    @classmethod
    def warmup(cls):
        if cls._WARMED_UP:
            return
        _ = _ema_nb(np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64), 3)
        _ = _mcts_rollout_kernel(1.0, 0.5, 0.2, 0.05, 0.03, -2.0, 0.02, 100.0, 16, 4, 42)
        _ = _combinatorial_subset_prune_kernel(
            np.array([0.01, 0.02], dtype=np.float64),
            np.array([-1.0, -2.0], dtype=np.float64),
            np.array([150.0, 90.0], dtype=np.float64),
            0.02,
            0.30,
            0.75,
            100.0,
            0.55,
            0.35,
        )
        _ = _tactical_wave_mcts_kernel(
            3, 3.0, 1.0, 0.70, 1, 0.55, 0.30, 0.60, 0.25, 0.12, 0.01, 100.0,
            0.01, 0.0, 2.0, 0.0, 2.0, 2.0, 1, 0, 0, 0, 0, 1.2, 32, 8, 42
        )
        cls._WARMED_UP = True

    @classmethod
    def evaluate(
        cls,
        mtf_bias: str,
        mtf_strength: float,
        buy_lots: float,
        sell_lots: float,
        buy_pl: float,
        sell_pl: float,
        sigma: float,
        symbol: str = "XAUUSD",
        n_rollouts: int = 256,
        counter_positions: Optional[List[Dict]] = None,
        now_ts: float = 0.0,
    ) -> Dict:
        t0 = time.perf_counter()
        if not cls._WARMED_UP:
            cls.warmup()

        if mtf_bias == "NEUTRAL" or mtf_strength < 0.18:
            return {
                "best_action": "ALLOW_BOTH",
                "raw_action": "ALLOW_BOTH",
                "veto_counter": False,
                "prune_counter": False,
                "prune_tickets": [],
                "cvar95": 0.0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "scores": {"ALLOW_BOTH": 0.0, "TREND_ONLY": 0.0, "PRUNE_COUNTER": 0.0},
            }

        mult = 1.0 if "BTC" in symbol else (10.0 if ("US500" in symbol or "SP500" in symbol) else 100.0)
        drift_sign = 1.0 if mtf_bias == "BULLISH" else -1.0
        step_vol = max(0.05, sigma * 1.5)
        drift_per_step = drift_sign * mtf_strength * step_vol * 0.55
        horizon = 8

        counter_lots = sell_lots if mtf_bias == "BULLISH" else buy_lots
        counter_pl = sell_pl if mtf_bias == "BULLISH" else buy_pl
        trend_lots = buy_lots if mtf_bias == "BULLISH" else sell_lots

        means, cvars, _ = _mcts_rollout_kernel(
            drift_sign=drift_sign,
            mtf_strength=float(mtf_strength),
            step_vol=float(step_vol),
            drift_per_step=float(drift_per_step),
            counter_lots=float(counter_lots),
            counter_pl=float(counter_pl),
            trend_lots=float(trend_lots),
            mult=float(mult),
            n_rollouts=int(max(32, n_rollouts)),
            horizon=horizon,
            seed=1337,
        )

        # Kockázatkorrigált hasznosság: E[EV] + 0.25 * CVaR95 (mivel CVaR negatív ha veszteséges)
        risk_adj = [float(means[a] + 0.25 * min(0.0, cvars[a])) for a in range(4)]
        best_idx = int(np.argmax(risk_adj))
        raw_action = cls.RAW_ACTIONS[best_idx]
        best_action = "PRUNE_COUNTER" if raw_action in ("PRUNE_LIGHT", "PRUNE_HEAVY") else raw_action

        prune_flag = (best_action == "PRUNE_COUNTER") and (mtf_strength >= 0.45)
        prune_tickets: List[int] = []
        if prune_flag and counter_positions:
            # Legfeljebb 12 jelölt (2^12 = 4096 részhalmaz < 0.3 ms Numba alatt)
            cands = sorted(counter_positions, key=lambda x: float(x.get("pnl_usd", 0.0)))[:12]
            lots_arr = np.array([float(p.get("lot", 0.01)) for p in cands], dtype=np.float64)
            pnls_arr = np.array([float(p.get("pnl_usd", 0.0)) for p in cands], dtype=np.float64)
            ages_arr = np.array(
                [max(0.0, (now_ts - float(p.get("open_ts", now_ts)))) if now_ts > 0 else 120.0 for p in cands],
                dtype=np.float64,
            )
            exp_signed_dp = abs(drift_per_step) * horizon
            tail_signed_dp = exp_signed_dp + 1.96 * step_vol * math.sqrt(horizon)
            max_frac = 0.45 if raw_action == "PRUNE_LIGHT" else 0.75
            mask, gain = _combinatorial_subset_prune_kernel(
                lots=lots_arr,
                pnls=pnls_arr,
                ages=ages_arr,
                trend_lots=float(trend_lots),
                expected_signed_dp=float(exp_signed_dp),
                tail_signed_dp=float(tail_signed_dp),
                mult=float(mult),
                max_cut_frac=max_frac,
                cvar_lambda=0.55,
            )
            if mask > 0 and gain > 0.10:
                for i in range(len(cands)):
                    if (mask >> i) & 1:
                        prune_tickets.append(int(cands[i]["ticket"]))

        scores = {
            "ALLOW_BOTH": round(risk_adj[0], 3),
            "TREND_ONLY": round(risk_adj[1], 3),
            "PRUNE_COUNTER": round(max(risk_adj[2], risk_adj[3]), 3),
        }
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return {
            "best_action": best_action,
            "raw_action": raw_action,
            "veto_counter": best_action in ("TREND_ONLY", "PRUNE_COUNTER") and mtf_strength >= 0.38,
            "prune_counter": bool(prune_flag and len(prune_tickets) > 0),
            "prune_tickets": prune_tickets,
            "cvar95": round(float(cvars[best_idx]), 2),
            "latency_ms": latency_ms,
            "scores": scores,
        }

    @classmethod
    def plan_tactical_execution(
        cls,
        playbook_id: int,
        target_lots: float,
        trap_target: float,
        trail_patience: float,
        bid: float,
        ask: float,
        sig_dir: int,
        comp_score: float,
        flow_score: float,
        mtf_strength: float,
        sigma: float,
        atr_m1: float,
        symbol: str = "XAUUSD",
        lot_unit: float = 0.01,
        buy_lots: float = 0.0,
        sell_lots: float = 0.0,
        buy_pl: float = 0.0,
        sell_pl: float = 0.0,
        tot_pl: float = 0.0,
        peak_pl: float = 0.0,
        n_trend: int = 0,
        n_counter: int = 0,
        same_near: int = 0,
        has_trend_pend: int = 0,
        n_ctr_pends: int = 0,
        target_price: float = 0.0,
        same_pend_target: float = 1.0,
        sens_dist_mult: float = 1.0,
        max_pend_slots: int = 5,
        n_same_pends: int = 0,
        n_rollouts: int = 192,
        rally_score: float = 0.0,
        worst_bad_age_sec: float = 0.0,
        r_15s: float = 0.0,
        hmm_shock_against: bool = False,
    ) -> Dict:
        """Meta-NN Playbook által utasított kétoldali kombinatorikai MCTS végrehajtó terv."""
        t0 = time.perf_counter()
        if not cls._WARMED_UP:
            cls.warmup()

        mult = 1.0 if "BTC" in symbol else (10.0 if ("US500" in symbol or "SP500" in symbol) else 100.0)
        px_s = 30.0 if "BTC" in symbol else (0.0008 if "EUR" in symbol else 1.0)
        atr_px = max(0.55, float(atr_m1))
        step_vol = max(0.08, float(sigma) * 1.45)
        spread_px = max(0.02, float(ask - bid))
        sens_m = max(0.60, min(1.85, float(sens_dist_mult)))

        means, cvars, visits, eligible = _tactical_wave_mcts_kernel(
            playbook_id=int(playbook_id),
            target_lots_u=float(target_lots),
            trap_target=float(trap_target),
            trail_patience=float(trail_patience),
            sig_dir=int(sig_dir),
            comp_score=float(comp_score),
            flow_score=float(flow_score),
            mtf_strength=float(mtf_strength),
            step_vol=float(step_vol),
            spread_px=float(spread_px),
            lot_unit=float(lot_unit),
            mult=float(mult),
            buy_lots=float(buy_lots),
            sell_lots=float(sell_lots),
            buy_pl=float(buy_pl),
            sell_pl=float(sell_pl),
            tot_pl=float(tot_pl),
            peak_pl=float(peak_pl),
            n_trend=int(n_trend),
            n_counter=int(n_counter),
            same_near=int(same_near),
            has_trend_pend=int(has_trend_pend),
            n_ctr_pends=int(n_ctr_pends),
            atr_px=float(atr_px),
            n_rollouts=int(max(48, n_rollouts)),
            horizon=8,
            seed=2026,
        )

        best_arm = 0
        best_score = -1e18
        scores_out = {}
        for a in range(6):
            if eligible[a] == 1 and visits[a] > 0:
                sc = float(means[a] + 0.18 * min(0.0, cvars[a] - tot_pl))
                scores_out[TACTICAL_ARMS[a]] = round(sc, 3)
                if sc > best_score:
                    best_score = sc
                    best_arm = a

        best_name = TACTICAL_ARMS[best_arm]
        # Kétoldali pending védelem szabad darabszám- és súlyozás-elosztással (érzékenységi távolság!)
        free_slots = max(0, int(max_pend_slots) - (int(n_same_pends) + int(n_ctr_pends)))
        n_open_tot = int(n_trend + n_counter)

        dom_dir = 1 if (buy_lots > sell_lots + 1e-6) else (-1 if (sell_lots > buy_lots + 1e-6) else int(sig_dir))
        dom_pl = buy_pl if dom_dir == 1 else (sell_pl if dom_dir == -1 else tot_pl)
        both_sides_open = (buy_lots > 1e-6 and sell_lots > 1e-6)
        flow_against_dom = (dom_dir != 0) and (
            (flow_score * dom_dir <= -0.10) or (comp_score * dom_dir <= -0.15) or (sig_dir == -dom_dir)
        )
        strong_align_m = (dom_dir != 0) and (
            (float(comp_score) * dom_dir >= 0.34)
            and ((float(flow_score) * dom_dir >= 0.08) or float(mtf_strength) >= 0.32)
        )
        atr_scale = min(1.25, max(1.0, (atr_px / px_s) / 1.2))
        spike_signed = float(r_15s) * float(sig_dir) if sig_dir != 0 else 0.0
        spike_opp_hard = (sig_dir != 0) and (spike_signed <= -0.90 * atr_scale)
        spike_chase_hard = (sig_dir != 0) and (spike_signed >= 1.50 * atr_scale)

        # DEFCON 1-2-3 Harcászati Védelmi Állapotgép (különbséget tesz éjjeli zaj és valós kitörés között)
        defcon = 1
        defcon_label = "DEFCON_1_OFFENSE"
        is_breakout_ctx = (float(rally_score) >= 0.30) or (int(playbook_id) == 4)
        # Korai visszavonás: ne álljon kint tartalék LIMIT, ha a meglévő előőrs elakadt vagy HMM rezsimsokk tört ellene!
        cancel_same_pends = bool(
            hmm_shock_against
            or (
                (not both_sides_open) and n_open_tot >= 1 and dom_dir != 0
                and ((dom_pl <= -0.75 and flow_against_dom) or (dom_pl <= -1.60))
            )
        )
        evacuate_bad_side = 0
        hedge_stop = None

        bad_wing_pl = min(buy_pl, sell_pl)
        win_wing_pl = max(buy_pl, sell_pl)
        if both_sides_open and bad_wing_pl <= -4.50 and win_wing_pl >= 0.80 and float(worst_bad_age_sec) >= 180.0:
            # DEFCON 3: Valódi szárny-átvétel (nyertes >= +$0.80, elakadt >= 3 perc és <= -$4.50)
            defcon = 3
            defcon_label = "DEFCON_3_EVACUATE_BAD_WING"
            cancel_same_pends = True
            evacuate_bad_side = 1 if buy_pl < sell_pl else -1
        elif (not both_sides_open) and n_open_tot >= 2 and dom_dir != 0 and (
            (dom_pl <= -3.40)
            or (is_breakout_ctx and dom_pl <= -2.40 and flow_against_dom)
        ):
            # DEFCON 2: Ék-fékezés -> azonos irányú rátöltés leállítása; STOP pajzs csak mély (-$5.80+, 4+ poz.) vészhelyzetben
            defcon = 2
            defcon_label = "DEFCON_2_WING_SHIFT"
            cancel_same_pends = True
            if n_open_tot >= 4 and dom_pl <= -5.80:
                stop_d = max(2.40, min(3.60, 2.00 * sens_m * atr_px))
                h_lot = round(lot_unit * 2.0, 2)
                if dom_dir == 1:
                    hedge_stop = ("SELL_STOP", round(bid - stop_d, 2), h_lot)
                else:
                    hedge_stop = ("BUY_STOP", round(ask + stop_d, 2), h_lot)

        want_ctr = min(2 if playbook_id in (1, 4) else 1, max(0, int(round(trap_target))))
        want_same = 0 if cancel_same_pends else min(2, max(0, int(round(same_pend_target))))
        # Doktrína: vesztő/megerősítetlen előőrs mögé NE rakjon új azonos oldali tartalékot!
        if n_open_tot >= 1 and dom_pl < 0.25 and (not strong_align_m):
            want_same = 0
        elif n_open_tot == 0:
            want_same = min(want_same, 1) if (playbook_id != 0 and sig_dir != 0) else 0
        if n_open_tot >= 3 and dom_dir != 0:
            want_same = min(want_same, 1)

        ctr_traps = []
        same_traps = []
        chop_trap_ok = (float(rally_score) >= 0.22) or (abs(float(comp_score)) >= 0.35) or (tot_pl >= 1.50) or (n_open_tot >= 2)
        if playbook_id != 0 and dom_dir != 0 and free_slots > 0:
            # 1) Ellenoldali védő pendingek: csak nyitott pozíció mellett (hídfő védelem / csapda)
            if n_open_tot > 0 and n_counter == 0 and want_ctr > n_ctr_pends and chop_trap_ok:
                c_dist1 = max(1.55, (1.35 if playbook_id == 1 else 1.75) * sens_m * atr_px)
                c_dist2 = c_dist1 + max(1.25, 1.05 * sens_m * atr_px)
                need_c = min(free_slots, want_ctr - n_ctr_pends)
                if dom_dir > 0:
                    px1 = float(target_price) if (ask + 1.15 <= target_price <= ask + 4.80) else (ask + c_dist1)
                    px2 = max(px1 + 1.05, ask + c_dist2)
                    c_kind, c_cands = "SELL_LIMIT", (px1, px2)
                else:
                    px1 = float(target_price) if (bid - 4.80 <= target_price <= bid - 1.15) else (bid - c_dist1)
                    px2 = min(px1 - 1.05, bid - c_dist2)
                    c_kind, c_cands = "BUY_LIMIT", (px1, px2)
                w_lot = round(lot_unit * (2.0 if (n_open_tot >= 2 and free_slots == 1 and want_ctr >= 2) else 1.0), 2)
                for p_c in c_cands[:need_c]:
                    ctr_traps.append((c_kind, round(p_c, 2), w_lot))
                    free_slots -= 1

            # 2) Azonos oldali támogató pendingek (DEFCON 1-ben; csak biztosított hídfőhöz vagy 0 pozíciós lesálláshoz!)
            _allow_same_traps = (
                (not cancel_same_pends)
                and free_slots > 0
                and sig_dir != 0
                and want_same > n_same_pends
                and n_open_tot < 4
                and (not (spike_signed <= -1.50 * atr_scale))
            )
            if _allow_same_traps:
                s_dist1 = max(0.85, (0.75 if playbook_id == 1 else 0.90) * sens_m * atr_px)
                s_dist2 = s_dist1 + max(0.95, 0.85 * sens_m * atr_px)
                need_s = min(free_slots, want_same - n_same_pends)
                if sig_dir > 0:
                    s_kind, s_cands = "BUY_LIMIT", (bid - s_dist1, bid - s_dist2)
                else:
                    s_kind, s_cands = "SELL_LIMIT", (ask + s_dist1, ask + s_dist2)
                for p_s in s_cands[:need_s]:
                    same_traps.append((s_kind, round(p_s, 2), round(lot_unit, 2)))
                    free_slots -= 1

        # Piaci ék-támadás csak ha nincs friss 15s szembe- vagy kifulladt tüske; különben visszahúzódási lesállás (LIMIT)!
        _spike_block_mkt = spike_opp_hard or spike_chase_hard
        scale_in_dir = 0 if (defcon >= 2 or _spike_block_mkt) else (int(sig_dir) if best_arm == 1 else 0)
        _want_pb_arm = (best_arm == 2) or (_spike_block_mkt and best_arm == 1 and not (spike_signed <= -1.50 * atr_scale))
        pullback_dir = 0 if (cancel_same_pends or want_same == 0) else (int(sig_dir) if (_want_pb_arm or len(same_traps) > 0) else 0)
        pullback_px = same_traps[0][1] if same_traps else (
            round((bid - max(0.85, 0.80 * sens_m * atr_px)) if sig_dir > 0 else (ask + max(0.85, 0.80 * sens_m * atr_px)), 2)
            if (pullback_dir != 0 and sig_dir != 0) else 0.0
        )

        return {
            "tactical_arm": best_name,
            "tactical_arm_id": best_arm,
            "defcon": defcon,
            "defcon_label": defcon_label,
            "cancel_same_pends": cancel_same_pends,
            "evacuate_bad_side": evacuate_bad_side,
            "hedge_stop": hedge_stop,
            "scale_in_dir": scale_in_dir,
            "pullback_dir": pullback_dir,
            "pullback_px": pullback_px,
            "same_traps": same_traps,
            "counter_traps": ctr_traps,
            "sens_dist_atr": round(sens_m, 3),
            "harvest_keep_ctr": bool(best_arm == 4),
            "prune_loser": bool(best_arm == 5 or defcon == 3),
            "cvar95": round(float(cvars[best_arm]), 2),
            "scores": scores_out,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
