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

        if arm == 0:  # ALLOW_BOTH
            sim_counter = counter_lots + 0.02
            sim_trend = trend_lots + 0.01
            pen = 0.40 if counter_lots > 0.0 else 0.0
            ev = (sim_trend * signed_dp - sim_counter * signed_dp) * mult - pen
        elif arm == 1:  # TREND_ONLY
            sim_counter = counter_lots
            sim_trend = trend_lots + 0.02
            ev = (sim_trend * signed_dp - sim_counter * signed_dp) * mult
        elif arm == 2:  # PRUNE_LIGHT
            cut_ratio = 0.38
            cut_cost = max(0.0, -counter_pl * cut_ratio) if counter_pl < -1.5 else 0.45
            sim_counter = max(0.0, counter_lots * (1.0 - cut_ratio))
            sim_trend = trend_lots + 0.02
            ev = (sim_trend * signed_dp - sim_counter * signed_dp) * mult - cut_cost * 0.30
        else:  # PRUNE_HEAVY
            cut_ratio = 0.68
            cut_cost = max(0.0, -counter_pl * cut_ratio) if counter_pl < -2.5 else 0.75
            sim_counter = max(0.0, counter_lots * (1.0 - cut_ratio))
            sim_trend = trend_lots + 0.025
            ev = (sim_trend * signed_dp - sim_counter * signed_dp) * mult - cut_cost * 0.35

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
                if ages[i] >= 120.0:
                    age_bonus += 0.12

        if total_lots > 1e-6 and (cut_lots / total_lots) > max_cut_frac + 0.05:
            continue

        rem_lots = total_lots - cut_lots
        ev_rem = (trend_lots - rem_lots) * expected_signed_dp * mult
        tail_rem = (trend_lots - rem_lots) * tail_signed_dp * mult

        # Realizált vágási költség súlya (veszteség esetén büntetés, nyereség esetén enyhe jutalom)
        realized_term = cut_pnl * 0.45 if cut_pnl < 0.0 else cut_pnl * 0.65
        # Margin/slot felszabadulási prémium túlzsúfolt könyvnél
        relief = 0.18 * float(cut_cnt) + age_bonus

        obj = ev_rem + cvar_lambda * tail_rem + realized_term + relief
        if obj > best_obj:
            best_obj = obj
            best_mask = mask

    return best_mask, (best_obj - base_obj)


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

        if score >= 0.32:
            bias = "BULLISH"
        elif score <= -0.32:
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

        if mtf_bias == "NEUTRAL" or mtf_strength < 0.35:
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

        prune_flag = (best_action == "PRUNE_COUNTER") and (mtf_strength >= 0.58)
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
                cvar_lambda=0.35,
            )
            if mask > 0 and gain > 0.15:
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
            "veto_counter": best_action in ("TREND_ONLY", "PRUNE_COUNTER") or mtf_strength >= 0.48,
            "prune_counter": bool(prune_flag and len(prune_tickets) > 0),
            "prune_tickets": prune_tickets,
            "cvar95": round(float(cvars[best_idx]), 2),
            "latency_ms": latency_ms,
            "scores": scores,
        }
