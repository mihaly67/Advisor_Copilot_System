#!/usr/bin/env python3
"""
btc_l3_tactical_mcts_fa_lgbm.py
===============================
L3 BTC-NATÍV TAKTIKAI MCTS + DEFCON 1-2-3 — Kizárólag BTCUSD-re!

Szerep a parancsnoki láncban:
  [L1 Recon Intel] ──▶ [L2 Fa-LGBM Parancsnok] ──▶ [L3 BTC Taktikai MCTS] ──▶ [L4 Egységek]

Egyetlen egyesített, BTC-fizikára (IC Markets: 0.01 lot = $0.01 / $1.00 mozgás,
valós BTC spread és M1 ATR dollárban) épített Numba-JIT MCTS motor:
  1. _btc_wave_mcts_kernel: 6 harcászati kar UCB1-Tuned fat-tailed Student-t(df=4)
     + Jump-Diffusion rolloutokkal + CVaR95 farokkockázat-becsléssel.
  2. _btc_subset_prune_kernel: Egzakt 2^k (k <= 12) kombinatorikus részhalmaz-kereső
     a toxikus / ellentrendű lábak sebészeti vágásához.
  3. DEFCON 1-2-3 védelmi állapotgép és 100%-ban ATR/spread-relatív pending geometria
     (ZERO arany $3.60 / $1.12 / $4.80 konstans!).
"""
import math
import time
from typing import Any, Dict, List, Optional, Tuple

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

from btc_fa_lgbm_mcts_chain.btc_l1_recon_intel_fa_lgbm_mcts import BtcReconIntelSnapshot


BTC_MCTS_ARMS: tuple[str, ...] = (
    "HOLD_FORMATION",
    "SPEARHEAD_MARKET",
    "AMBUSH_LIMIT",
    "FLANK_SHIELD",
    "HARVEST_SECURE",
    "EVAC_PRUNE",
)


@njit(cache=True, fastmath=True)
def _btc_wave_mcts_kernel(
    playbook_id: int,
    target_units: float,
    trap_units: float,
    trail_patience: float,
    cmd_dir: int,
    comp_score: float,
    alignment_score: float,
    mtf_drift: float,
    step_vol: float,
    spread_px: float,
    lot_unit: float,
    buy_lots: float,
    sell_lots: float,
    buy_pl: float,
    sell_pl: float,
    tot_pl: float,
    peak_pl: float,
    n_trend: int,
    n_counter: int,
    same_near: int,
    n_same_pends: int,
    n_ctr_pends: int,
    atr_px: float,
    blitz_trend_dir: int,
    n_rollouts: int,
    horizon: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    BTC-natív 6-karú UCB1-Tuned Taktikai MCTS (Student-t df=4 + Jump-Diffusion).
    IC Markets BTCUSD fizika: mult = 1.0 (1.0 lot = $1.00 / $1.00 elmozdulás).
    """
    np.random.seed(seed)
    eligible = np.zeros(6, dtype=np.int64)
    eligible[0] = 1  # HOLD_FORMATION mindig választható

    dir_sign = float(cmd_dir)
    trend_lots = buy_lots if cmd_dir >= 0 else sell_lots
    counter_lots = sell_lots if cmd_dir >= 0 else buy_lots
    trend_pl = buy_pl if cmd_dir >= 0 else sell_pl
    counter_pl = sell_pl if cmd_dir >= 0 else buy_pl
    n_tot = n_trend + n_counter
    one_atr_usd = max(0.15, lot_unit * atr_px)
    max_u = max(1, min(999, int(round(target_units))))

    if playbook_id == 0:  # AZINCOURT_HOLD
        if n_counter > 0 and counter_pl < -(1.5 * one_atr_usd):
            eligible[5] = 1
    else:
        strong_align = (alignment_score >= 0.50) and ((comp_score * dir_sign) > 0.15)
        pyramid_ok = (n_trend == 0) or (trend_pl >= 0.65 * one_atr_usd * float(n_trend) and strong_align) or (blitz_trend_dir != 0 and blitz_trend_dir == cmd_dir and trend_pl >= 0.25)
        if cmd_dir != 0 and playbook_id in (2, 3, 4) and pyramid_ok and n_trend < max_u and same_near == 0:
            eligible[1] = 1  # SPEARHEAD_MARKET
        elif cmd_dir != 0 and playbook_id == 1 and n_tot == 0 and same_near == 0 and abs(comp_score) >= 0.12:
            eligible[1] = 1

        if cmd_dir != 0 and playbook_id in (1, 2, 3, 4) and n_trend < max_u:
            eligible[2] = 1  # AMBUSH_LIMIT

        if (n_tot > 0 or playbook_id in (1, 2)) and cmd_dir != 0 and trap_units >= 0.5:
            eligible[3] = 1  # FLANK_SHIELD
        if blitz_trend_dir != 0 and blitz_trend_dir == cmd_dir:
            eligible[3] = 0  # Globális trendben TILOS ellenoldali csapdát tenni a vonat elé!

        if n_tot > 0 and (
            playbook_id == 4
            or (tot_pl >= max(0.35, 0.80 * one_atr_usd) and peak_pl >= tot_pl)
        ):
            eligible[4] = 1  # HARVEST_SECURE

        if n_tot > 0 and (
            playbook_id == 5
            or (n_counter > 0 and counter_pl <= -(1.35 * one_atr_usd))
            or (tot_pl <= -(2.10 * one_atr_usd))
        ):
            eligible[5] = 1  # EVAC_PRUNE

    visits = np.zeros(6, dtype=np.int64)
    totals = np.zeros(6, dtype=np.float64)
    sq_totals = np.zeros(6, dtype=np.float64)
    arm_evs = np.zeros((6, n_rollouts), dtype=np.float64)

    # Playbook szerinti előny-priorok
    pb_bonus = np.zeros(6, dtype=np.float64)
    if playbook_id == 0:
        pb_bonus[0] = 0.65
    elif playbook_id == 1:
        pb_bonus[2] = 0.70
        pb_bonus[3] = 0.35
    elif playbook_id == 2:
        pb_bonus[3] = 0.75
        pb_bonus[2] = 0.45
    elif playbook_id == 3:
        pb_bonus[1] = 0.80
        pb_bonus[2] = 0.40
    elif playbook_id == 4:
        pb_bonus[4] = 0.85
        pb_bonus[1] = 0.25
    elif playbook_id == 5:
        pb_bonus[5] = 0.90
        pb_bonus[3] = 0.35
    if blitz_trend_dir != 0 and blitz_trend_dir == cmd_dir:
        pb_bonus[1] += 0.25
        pb_bonus[2] += 0.20

    t_scale = 1.0 / math.sqrt(2.0)
    drift_per_step = (comp_score * 0.55 + mtf_drift * 0.45) * step_vol * 0.42
    jump_prob = 0.05 + 0.08 * min(1.0, abs(comp_score))
    spread_cost = spread_px * lot_unit
    fill_prob = min(0.75, max(0.20, 0.52 - 0.10 * (spread_px / max(10.0, atr_px))))

    for r in range(n_rollouts):
        arm = 0
        found_unvisited = False
        for a in range(6):
            if eligible[a] == 1 and visits[a] == 0:
                arm = a
                found_unvisited = True
                break
        if not found_unvisited:
            ln_r = math.log(float(max(2, r)))
            best_ucb = -1e18
            for a in range(6):
                if eligible[a] == 0:
                    continue
                v = float(visits[a])
                mean_a = totals[a] / v
                var_a = max(0.0, (sq_totals[a] / v) - mean_a * mean_a)
                v_term = var_a + math.sqrt(2.0 * ln_r / v)
                explore = math.sqrt((ln_r / v) * min(0.25, v_term))
                ucb = mean_a + 1.25 * explore
                if ucb > best_ucb:
                    best_ucb = ucb
                    arm = a

        # Fat-tailed Student-t(4) + Jump-Diffusion árszál szimuláció
        dp = 0.0
        min_dp = 0.0
        max_dp = 0.0
        for _ in range(horizon):
            z = np.random.normal(0.0, 1.0)
            chi2_4 = (
                np.random.normal(0.0, 1.0) ** 2
                + np.random.normal(0.0, 1.0) ** 2
                + np.random.normal(0.0, 1.0) ** 2
                + np.random.normal(0.0, 1.0) ** 2
            )
            t_shk = z / math.sqrt(max(1e-6, chi2_4 * 0.25)) * t_scale
            jmp = 0.0
            if np.random.random() < jump_prob:
                j_d = dir_sign if (cmd_dir != 0 and np.random.random() < 0.72) else -dir_sign
                if j_d == 0.0:
                    j_d = 1.0 if np.random.random() < 0.5 else -1.0
                jmp = j_d * step_vol * (1.35 + np.random.random() * 1.1)
            dp += drift_per_step + step_vol * t_shk + jmp
            if dp < min_dp:
                min_dp = dp
            if dp > max_dp:
                max_dp = dp

        signed_dp = dir_sign * dp
        base_ev = tot_pl + (buy_lots - sell_lots) * dp
        ev = base_ev

        if arm == 0:  # HOLD_FORMATION
            ev = base_ev + pb_bonus[0] * one_atr_usd
        elif arm == 1:  # SPEARHEAD_MARKET
            ev = base_ev + lot_unit * signed_dp - spread_cost * 1.15 + pb_bonus[1] * one_atr_usd
        elif arm == 2:  # AMBUSH_LIMIT
            pull_adv = 0.35 * atr_px if ((dir_sign > 0 and min_dp < -0.35 * atr_px) or (dir_sign < 0 and max_dp > 0.35 * atr_px)) else 0.0
            if pull_adv > 0.0:
                ev = base_ev + lot_unit * (signed_dp + pull_adv) - spread_cost * 0.45 + pb_bonus[2] * one_atr_usd
            else:
                ev = base_ev + fill_prob * (lot_unit * signed_dp - spread_cost * 0.5) + pb_bonus[2] * 0.5 * one_atr_usd
        elif arm == 3:  # FLANK_SHIELD
            ctr_fill = fill_prob * 0.85
            ev = base_ev + ctr_fill * (lot_unit * (-signed_dp + 0.55 * atr_px) - spread_cost * 0.5) + pb_bonus[3] * one_atr_usd
        elif arm == 4:  # HARVEST_SECURE
            lock_pnl = tot_pl * (0.78 + 0.16 * trail_patience)
            ev = max(tot_pl * 0.65, lock_pnl) - spread_cost * 0.30 + pb_bonus[4] * one_atr_usd
        elif arm == 5:  # EVAC_PRUNE
            cut_rel = abs(min(0.0, counter_pl if n_counter > 0 else tot_pl)) * 0.50
            ev = tot_pl + cut_rel * 0.30 - (counter_lots * 0.40 * abs(signed_dp)) + pb_bonus[5] * one_atr_usd

        k_idx = visits[arm]
        arm_evs[arm, k_idx] = ev
        visits[arm] = k_idx + 1
        totals[arm] += ev
        sq_totals[arm] += ev * ev

    means = np.zeros(6, dtype=np.float64)
    cvars = np.zeros(6, dtype=np.float64)
    for a in range(6):
        v = visits[a]
        if v > 0:
            means[a] = totals[a] / float(v)
            vals = np.sort(arm_evs[a, :v])
            k5 = max(1, int(math.ceil(0.05 * float(v))))
            c_sum = 0.0
            for j in range(k5):
                c_sum += vals[j]
            cvars[a] = c_sum / float(k5)

    return means, cvars, visits, eligible


@njit(cache=True, fastmath=True)
def _btc_subset_prune_kernel(
    lots: np.ndarray,
    pnls: np.ndarray,
    ages: np.ndarray,
    trend_lots: float,
    expected_signed_dp: float,
    tail_signed_dp: float,
    max_cut_frac: float,
    cvar_lambda: float,
) -> Tuple[int, float]:
    """Egzakt 2^k kombinatorikus részhalmaz-optimalizálás BTCUSD-re (mult = 1.0)."""
    k = lots.shape[0]
    if k == 0:
        return 0, 0.0
    total_c_lots = 0.0
    total_c_pl = 0.0
    for i in range(k):
        total_c_lots += lots[i]
        total_c_pl += pnls[i]

    def _score(rem_lots: float, rem_pl: float, age_pen: float) -> float:
        ev = (trend_lots - rem_lots) * expected_signed_dp + rem_pl
        tail_ev = (trend_lots - rem_lots) * tail_signed_dp + rem_pl
        return ev + cvar_lambda * min(0.0, tail_ev) - age_pen

    base_age_pen = 0.0
    for i in range(k):
        if pnls[i] < -0.50 and ages[i] > 180.0:
            base_age_pen += 0.08 * min(3.0, ages[i] / 180.0)

    best_score = _score(total_c_lots, total_c_pl, base_age_pen)
    base_score = best_score
    best_mask = 0

    n_masks = 1 << k
    for mask in range(1, n_masks):
        cut_lots = 0.0
        cut_pl = 0.0
        rem_age_pen = 0.0
        for i in range(k):
            if (mask >> i) & 1:
                cut_lots += lots[i]
                cut_pl += pnls[i]
            else:
                if pnls[i] < -0.50 and ages[i] > 180.0:
                    rem_age_pen += 0.08 * min(3.0, ages[i] / 180.0)
        if cut_lots > total_c_lots * max_cut_frac + 1e-9:
            continue
        sc = _score(total_c_lots - cut_lots, total_c_pl - cut_pl, rem_age_pen)
        if sc > best_score:
            best_score = sc
            best_mask = mask

    return best_mask, best_score - base_score


class BtcTacticalMctsPlanner:
    """Egységes BTC-natív Numba-JIT Taktikai MCTS + DEFCON 1-2-3 tervező."""

    _WARMED = False

    @classmethod
    def warmup(cls):
        if cls._WARMED:
            return
        _ = _btc_wave_mcts_kernel(
            3, 2.0, 1.0, 0.55, 1, 0.40, 0.75, 0.35, 18.0, 6.0, 0.01,
            0.01, 0.0, 0.20, 0.0, 0.20, 0.25, 1, 0, 0, 0, 0, 40.0, 0, 32, 8, 2026
        )
        _ = _btc_subset_prune_kernel(
            np.array([0.01, 0.02], dtype=np.float64),
            np.array([-0.8, -1.5], dtype=np.float64),
            np.array([150.0, 220.0], dtype=np.float64),
            0.02, 25.0, 65.0, 0.75, 0.50
        )
        cls._WARMED = True

    @classmethod
    def plan(
        cls,
        intel: BtcReconIntelSnapshot,
        cmd_dir_out: Dict[str, Any],
        n_rollouts: int = 128,
        evacuate_bot_only: bool = True,
        doctrine_pressure: Optional[Dict[str, float]] = None,
        be_protected_n: int = 0,
        cfg: Any = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if not cls._WARMED:
            cls.warmup()
        dp = doctrine_pressure or {}
        idle_sec = float(dp.get("idle_sec", 0.0) or 0.0)
        stalemate_sec = float(dp.get("stalemate_sec", 0.0) or 0.0)
        war_chest = max(0.0, float(dp.get("balance_war_chest_usd", 0.0) or 0.0))

        def _cfg_cap(field: str, default: int = 10) -> int:
            if cfg is None:
                return default
            raw = getattr(cfg, field, default)
            v = default if raw is None else int(raw)
            return 999 if v <= 0 else max(1, v)

        max_pos_cfg = _cfg_cap("max_pos", 10)
        max_pend_cfg = _cfg_cap("max_pend", 10)
        pend_rings_cfg = max(0, int(getattr(cfg, "pend_rings", 0) or 0)) if cfg is not None else 0
        cfg_dist_min = max(0.0, float(getattr(cfg, "pend_dist_min", 0.0) or 0.0)) if cfg is not None else 0.0
        cfg_ring_step = max(0.0, float(getattr(cfg, "pend_ring_step", 0.0) or 0.0)) if cfg is not None else 0.0
        cfg_vol_mult = max(0.0, float(getattr(cfg, "pend_vol_mult", 0.0) or 0.0)) if cfg is not None else 0.0
        entry_mode_cfg = str(getattr(cfg, "entry_mode", "hybrid")).lower() if cfg is not None else "hybrid"

        pb_id = int(cmd_dir_out.get("playbook_id", 0))
        cmd_dir = int(cmd_dir_out.get("cmd_dir", intel.signal_dir))
        blitz_trend_dir = int(cmd_dir_out.get("blitz_trend_dir", 0) or 0)
        target_units = float(cmd_dir_out.get("target_units", 2.0))
        trap_units = float(cmd_dir_out.get("trap_units", 1.0))
        same_pend_units = float(cmd_dir_out.get("same_pend_units", 1.0))
        dist_m = max(0.10, min(8.00, float(cmd_dir_out.get("dist_atr_mult", 1.15))))
        trail_pat = max(0.25, min(0.90, float(cmd_dir_out.get("trail_patience", 0.55))))

        atr = intel.atr_m1
        spr = intel.spread
        step_vol = max(8.0, float(intel.sigma) * 1.45, 0.28 * atr)
        mtf_drift = float(intel.vec34[11])

        n_trend = sum(
            1 for p in intel.live_positions
            if (p.get("type") == ("BUY" if cmd_dir >= 0 else "SELL"))
        )
        n_counter = len(intel.live_positions) - n_trend
        n_tot = len(intel.live_positions)

        min_same_gap = max(1.8 * spr, 0.35 * atr, 12.0)
        same_near = 1 if (
            cmd_dir != 0
            and any(
                abs(intel.mid - float(p.get("price", 0.0))) < min_same_gap
                for p in intel.live_positions
                if p.get("type") == ("BUY" if cmd_dir > 0 else "SELL")
            )
        ) else 0

        means, cvars, visits, eligible = _btc_wave_mcts_kernel(
            playbook_id=pb_id,
            target_units=target_units,
            trap_units=trap_units,
            trail_patience=trail_pat,
            cmd_dir=cmd_dir,
            comp_score=float(intel.composite_score),
            alignment_score=float(intel.alignment_score),
            mtf_drift=mtf_drift,
            step_vol=float(step_vol),
            spread_px=float(spr),
            lot_unit=float(intel.lot_unit),
            buy_lots=float(intel.buy_lots),
            sell_lots=float(intel.sell_lots),
            buy_pl=float(intel.buy_pl),
            sell_pl=float(intel.sell_pl),
            tot_pl=float(intel.tot_pl),
            peak_pl=float(intel.peak_pl),
            n_trend=int(n_trend),
            n_counter=int(n_counter),
            same_near=int(same_near),
            n_same_pends=int(intel.same_pends),
            n_ctr_pends=int(intel.ctr_pends),
            atr_px=float(atr),
            blitz_trend_dir=int(blitz_trend_dir),
            n_rollouts=int(max(32, n_rollouts)),
            horizon=8,
            seed=2026,
        )

        best_arm = 0
        best_score = -1e18
        scores_out: Dict[str, float] = {}
        unit_atr_usd = max(0.20, intel.lot_unit * atr)
        for a in range(6):
            if eligible[a] == 1 and visits[a] > 0:
                sc = float(means[a] + 0.22 * min(0.0, cvars[a] - intel.tot_pl))
                # Anti-tétlenség és anti-állóháború taktikai nyomás a HOLD_FORMATION ellen
                if a == 0:
                    if idle_sec >= 20.0 and n_tot == 0 and cmd_dir != 0 and pb_id in (1, 2, 3) and (intel.pilot_n > 0 or int(getattr(intel, "mh_bar_count", 0) or 0) < 25):
                        sc -= 0.14 * min(5.0, idle_sec / 20.0) * unit_atr_usd
                    elif stalemate_sec >= 150.0 and n_tot >= 1:
                        sc -= 0.12 * min(4.0, stalemate_sec / 60.0) * unit_atr_usd
                scores_out[BTC_MCTS_ARMS[a]] = round(sc, 3)
                if sc > best_score:
                    best_score = sc
                    best_arm = a

        # ── BTC-natív DEFCON 1-2-3 & Tüske-higiénia ──
        dom_dir = 1 if intel.buy_lots > intel.sell_lots + 1e-6 else (-1 if intel.sell_lots > intel.buy_lots + 1e-6 else cmd_dir)
        dom_lots = intel.buy_lots if dom_dir == 1 else (intel.sell_lots if dom_dir == -1 else max(intel.lot_unit, intel.buy_lots + intel.sell_lots))
        dom_pl = intel.buy_pl if dom_dir == 1 else (intel.sell_pl if dom_dir == -1 else intel.tot_pl)
        dom_one_atr_usd = max(0.20, max(intel.lot_unit, dom_lots) * atr)
        dom_pnl_atr = dom_pl / dom_one_atr_usd
        both_sides = (intel.buy_lots > 1e-6 and intel.sell_lots > 1e-6)
        flow_against_dom = (dom_dir != 0) and (
            (intel.composite_score * dom_dir <= -0.16) or (intel.signal_dir == -dom_dir)
        )

        spike_atr = ((intel.r_15s * cmd_dir) / atr) if cmd_dir != 0 else 0.0
        spike_opp_hard = (cmd_dir != 0) and (spike_atr <= -0.85)
        spike_chase_hard = (cmd_dir != 0) and (spike_atr >= 1.35)

        defcon = 1
        defcon_label = "DEFCON_1_OFFENSE"
        cancel_same_pends = bool(
            intel.hmm_shock_against
            or (
                (not both_sides) and n_tot >= 1 and dom_dir != 0
                and ((dom_pnl_atr <= -0.95 and flow_against_dom) or (dom_pnl_atr <= -1.40))
            )
        )
        if blitz_trend_dir != 0 and dom_dir == blitz_trend_dir and dom_pnl_atr >= -0.35 and not intel.hmm_shock_against:
            cancel_same_pends = False
        hedge_stop = None
        bad_wing_pl = min(intel.buy_pl, intel.sell_pl)
        win_wing_pl = max(intel.buy_pl, intel.sell_pl)

        if both_sides and bad_wing_pl <= -(1.80 * unit_atr_usd) and win_wing_pl >= (0.60 * unit_atr_usd) and intel.worst_bad_age_sec >= 120.0:
            defcon = 3
            defcon_label = "DEFCON_3_EVACUATE_BAD_WING"
            cancel_same_pends = True
        elif (not both_sides) and n_tot >= 2 and dom_dir != 0 and (
            (dom_pnl_atr <= -1.55) or (dom_pnl_atr <= -1.15 and flow_against_dom)
        ):
            defcon = 2
            defcon_label = "DEFCON_2_FLANK_SHIFT"
            cancel_same_pends = True
            stop_d = round(max(2.5 * spr, 0.65 * dist_m * atr, 20.0), 2)
            h_lot = round(intel.lot_unit * (2.0 if dom_pnl_atr <= -1.60 else 1.0), 2)
            if dom_dir == 1:
                hedge_stop = ("SELL_STOP", round(intel.bid - stop_d, 2), h_lot)
            else:
                hedge_stop = ("BUY_STOP", round(intel.ask + stop_d, 2), h_lot)
        elif (
            (not both_sides)
            and n_tot >= 1
            and dom_dir != 0
            and dom_pnl_atr <= -0.85
            and flow_against_dom
        ):
            stop_d = round(max(2.5 * spr, 0.65 * dist_m * atr, 20.0), 2)
            h_lot = round(intel.lot_unit, 2)
            if dom_dir == 1:
                hedge_stop = ("SELL_STOP", round(intel.bid - stop_d, 2), h_lot)
            else:
                hedge_stop = ("BUY_STOP", round(intel.ask + stop_d, 2), h_lot)

        # Proaktív távoli ellenoldali fedezés (DISTANT_FLANK_SHIELD) aktív több-lábas rajtaütés mögé:
        # Olyan távolságra (>=2.4x ATR, min $150), amelyre a normál zaj/visszateszt NEM reagál,
        # így NEM oltja ki a rajtaütést, de valódi ellentétes áttörésnél automatikusan fedez!
        ambush_imb = abs(intel.buy_lots - intel.sell_lots)
        if hedge_stop is None and dom_dir != 0 and ambush_imb >= 0.03 - 1e-6 and (not intel.hmm_shock_against):
            shield_dist = round(max(2.4 * atr, 150.0, 8.0 * spr), 2)
            shield_lot = round(min(0.03, max(intel.lot_unit, round(ambush_imb * 0.30, 2))), 2)
            if dom_dir == 1:
                hedge_stop = ("SELL_STOP", round(intel.bid - shield_dist, 2), shield_lot)
            else:
                hedge_stop = ("BUY_STOP", round(intel.ask + shield_dist, 2), shield_lot)

        if pb_id == 5:
            if defcon < 2:
                defcon = 2
                defcon_label = "DEFCON_2_DUNKIRK_EVAC"
            cancel_same_pends = True

        # ── Elvágott egység kimentése: 1) PAIR_RESCUE (nettó +$), 2) Hadi kassza fedezet, 3) Katasztrófafék ──
        pool_ext = intel.bot_pos if (evacuate_bot_only and intel.wingman_mode) else intel.live_positions
        pair_rescue_tickets: List[int] = []
        prune_tickets: List[int] = []

        # Út 1: Páros nettó pozitív kimentés (együttes lezárás >= +$0.15 realizált egyenleg-növekedéssel)
        if n_tot >= 2 and (
            best_arm == 5
            or defcon >= 2
            or pb_id == 5
            or stalemate_sec >= 180.0
            or (both_sides and stalemate_sec >= 120.0)
        ):
            lose_thr = -0.20 if stalemate_sec >= 150.0 else -0.45
            losing_legs = sorted(
                [p for p in pool_ext if float(p.get("pnl_usd", 0.0)) <= lose_thr],
                key=lambda x: float(x.get("pnl_usd", 0.0)),
            )
            winning_legs = sorted(
                [p for p in pool_ext if float(p.get("pnl_usd", 0.0)) >= 0.25],
                key=lambda x: float(x.get("pnl_usd", 0.0)),
                reverse=True,
            )
            if losing_legs and winning_legs:
                tgt_lose = losing_legs[0]
                lose_pl = float(tgt_lose.get("pnl_usd", 0.0))
                w_pick: List[int] = []
                w_sum = 0.0
                for wp in winning_legs[:3]:
                    w_pick.append(int(wp["ticket"]))
                    w_sum += float(wp.get("pnl_usd", 0.0))
                    if (w_sum + lose_pl) >= 0.15:
                        pair_rescue_tickets = [int(tgt_lose["ticket"])] + w_pick
                        break

        def _is_leg_recovering(pos: Dict[str, Any]) -> bool:
            leg_dir = 1 if str(pos.get("type", "")).upper() == "BUY" else -1
            return (intel.r_15s * leg_dir >= max(6.0, 0.15 * atr)) or (
                intel.cur_v * leg_dir >= max(4.0, 0.12 * atr)
            )

        # Út 1b: Valódi DUNKIRK_EVACUATE (pb_id == 5): ellenséges struktúrájú / vesztes bot láb azonnali kiürítése hadikassza-feltétel nélkül
        if (not pair_rescue_tickets) and pb_id == 5 and pool_ext:
            dunkirk_cands: List[int] = []
            for p_d in sorted(pool_ext, key=lambda x: float(x.get("pnl_usd", 0.0) or 0.0)):
                tk_d = int(p_d.get("ticket", 0) or 0)
                lot_d = max(0.01, float(p_d.get("lot", 0.01) or 0.01))
                if tk_d <= 0 or lot_d >= 0.029:
                    continue
                pnl_d = float(p_d.get("pnl_usd", 0.0) or 0.0)
                leg_d = 1 if str(p_d.get("type", "")).upper() == "BUY" else -1
                lot_sc_d = lot_d / 0.01
                one_atr_d = max(0.15, lot_d * atr)
                against_d = bool(
                    intel.hmm_shock_against
                    or (dom_dir == leg_d and flow_against_dom)
                    or ((intel.composite_score * leg_d) <= -0.14)
                    or (intel.smc_dir == -leg_d and intel.tcn_dir == -leg_d)
                )
                if (
                    against_d
                    and (not _is_leg_recovering(p_d))
                    and pnl_d <= -max(0.68 * lot_sc_d, 1.15 * one_atr_d)
                ):
                    dunkirk_cands.append(tk_d)
                    if len(dunkirk_cands) >= 2:
                        break
            if dunkirk_cands:
                prune_tickets = dunkirk_cands

        # Út 2 & 3: Hadi kasszából fedezett sebészeti metszés VAGY trend-ellenes vérzés / katasztrófafék
        one_sided_against = (not both_sides) and flow_against_dom
        if (not pair_rescue_tickets) and (not prune_tickets) and n_tot >= 2 and (
            best_arm == 5
            or defcon >= 3
            or (pb_id == 5 and both_sides)
            or stalemate_sec >= 240.0
            or (one_sided_against and defcon >= 2)
        ):
            opp_side = "BUY" if dom_dir == -1 else ("SELL" if dom_dir == 1 else "")
            cands = [
                p for p in pool_ext
                if (
                    float(p.get("pnl_usd", 0.0)) < -max(
                        1.25 * max(0.01, float(p.get("lot", 0.01))) * atr,
                        1.35 * (max(0.01, float(p.get("lot", 0.01))) / 0.01),
                    )
                )
                and (not opp_side or p.get("type") == opp_side or defcon >= 3 or stalemate_sec >= 240.0 or one_sided_against)
            ]
            cands = sorted(cands, key=lambda x: float(x.get("pnl_usd", 0.0)))[:12]
            if cands:
                lots_arr = np.array([max(0.01, float(p.get("lot", 0.01))) for p in cands], dtype=np.float64)
                pnls_arr = np.array([float(p.get("pnl_usd", 0.0)) for p in cands], dtype=np.float64)
                ages_arr = np.array([max(120.0, intel.worst_bad_age_sec) for _ in cands], dtype=np.float64)
                exp_dp = abs(intel.composite_score) * 0.55 * step_vol * 8.0
                tail_dp = exp_dp + 1.96 * step_vol * math.sqrt(8.0)
                max_cut_f = 1.0 if (len(cands) == 1 and n_tot >= 2) else (0.75 if defcon >= 3 else 0.50)
                mask_p, gain_p = _btc_subset_prune_kernel(
                    lots=lots_arr,
                    pnls=pnls_arr,
                    ages=ages_arr,
                    trend_lots=float(max(intel.buy_lots, intel.sell_lots)),
                    expected_signed_dp=float(exp_dp),
                    tail_signed_dp=float(tail_dp),
                    max_cut_frac=max_cut_f,
                    cvar_lambda=0.55,
                )
                if mask_p > 0 and gain_p > 0.05:
                    raw_cut = [cands[i] for i in range(len(cands)) if (mask_p >> i) & 1]
                    catastrophe_thr = -max(3.00, 3.50 * unit_atr_usd)
                    is_catastrophe = any(float(p.get("pnl_usd", 0.0)) <= catastrophe_thr for p in raw_cut)
                    if not is_catastrophe:
                        raw_cut = [p for p in raw_cut if not _is_leg_recovering(p)]
                    if raw_cut:
                        cut_pl_sum = sum(float(p.get("pnl_usd", 0.0)) for p in raw_cut)
                        is_catastrophe_eff = any(float(p.get("pnl_usd", 0.0)) <= catastrophe_thr for p in raw_cut)
                        trend_against_bleed = bool(
                            one_sided_against
                            and intel.worst_bad_age_sec >= 120.0
                            and any(float(p.get("pnl_usd", 0.0)) <= -max(2.10, 2.8 * unit_atr_usd) for p in raw_cut)
                        )
                        # Csak valódi hadikassza-többlet (>=+$2.50, max 35% vágás és >=+$1.50 maradék) vagy trend-ellenes vérzés / katasztrófa vághat!
                        war_chest_ok = bool(
                            flow_against_dom
                            and war_chest >= 2.50
                            and abs(cut_pl_sum) <= 0.35 * war_chest
                            and (war_chest + cut_pl_sum) >= 1.50
                        )
                        if war_chest_ok or is_catastrophe_eff or trend_against_bleed:
                            if (not is_catastrophe_eff) and (not war_chest_ok) and trend_against_bleed:
                                prune_tickets = [int(raw_cut[0]["ticket"])]
                            else:
                                prune_tickets = [int(p["ticket"]) for p in raw_cut]

        # Út 4: Egyedül ragadt láb evakuálása (>= 360s állóháború, ha már nem gyógyul és vagy katasztrófa, vagy a hadikassza +$0.15 pufferrel fedezi)
        if (
            (not pair_rescue_tickets)
            and (not prune_tickets)
            and n_tot == 1
            and len(pool_ext) == 1
            and stalemate_sec >= 360.0
            and (best_arm == 5 or pb_id == 5 or defcon >= 2)
        ):
            p0 = pool_ext[0]
            p0_pl = float(p0.get("pnl_usd", 0.0))
            p0_recovering = _is_leg_recovering(p0)
            catastrophe_thr = -max(3.00, 3.50 * unit_atr_usd)
            if p0_pl <= catastrophe_thr or (
                p0_pl <= -max(1.40, 1.30 * unit_atr_usd)
                and war_chest >= 2.50
                and abs(p0_pl) <= 0.35 * war_chest
                and (war_chest + p0_pl) >= 1.50
                and flow_against_dom
                and (not p0_recovering)
            ):
                prune_tickets = [int(p0["ticket"])]

        # ── BTC-natív ATR/spread-arányos Pending Csapda Geometria (valós oldal szerinti számlálás, L5 csali nélkül) ──
        cur_same_pends = (
            sum(
                1 for o in intel.live_pendings
                if float(o.get("lot", 0.01) or 0.01) < 0.029
                and str(o.get("order_kind", "")).upper().startswith("BUY" if cmd_dir > 0 else "SELL")
            )
            if cmd_dir != 0
            else intel.same_pends
        )
        cur_ctr_pends = (
            sum(
                1 for o in intel.live_pendings
                if float(o.get("lot", 0.01) or 0.01) < 0.029
                and str(o.get("order_kind", "")).upper().startswith("SELL" if dom_dir > 0 else "BUY")
            )
            if dom_dir != 0
            else intel.ctr_pends
        )
        cur_ctr_lots = (
            sum(
                float(o.get("lot", 0.01) or 0.01) for o in intel.live_pendings
                if float(o.get("lot", 0.01) or 0.01) < 0.029
                and str(o.get("order_kind", "")).upper().startswith("SELL" if dom_dir > 0 else "BUY")
            )
            if dom_dir != 0
            else float(intel.ctr_pends) * intel.lot_unit
        )

        # Fizikai bróker-spread padló (csak a bid/ask spreaden belüli elutasítás ellen)
        broker_min_d = max(1.05 * spr, 2.0)
        same_traps: List[Tuple[str, float, float]] = []
        counter_traps: List[Tuple[str, float, float]] = []
        raid_dir = int(cmd_dir_out.get("raid_dir", 0) or 0)
        strike_wave_dir = int(cmd_dir_out.get("strike_wave_dir", 0) or 0)
        pressure_level = int(cmd_dir_out.get("pressure_level", 0) or 0)
        blitz_same = bool(blitz_trend_dir != 0 and blitz_trend_dir == cmd_dir and defcon == 1 and (not spike_opp_hard))
        raid_active = bool((raid_dir != 0 and raid_dir == cmd_dir and defcon == 1 and (not spike_opp_hard) and pb_id in (1, 2, 3)) or blitz_same)
        pressure_active = bool(
            pressure_level >= 1
            and strike_wave_dir != 0
            and strike_wave_dir == cmd_dir
            and defcon == 1
            and (not spike_opp_hard)
            and (not cancel_same_pends)
            and pb_id in (1, 2, 3, 4)
        )
        raid_rescue = bool((raid_dir != 0 and raid_dir == cmd_dir or blitz_trend_dir != 0 and blitz_trend_dir == cmd_dir) and dom_dir == -cmd_dir and (not spike_opp_hard))
        pilot_support_active = bool(
            intel.pilot_n > 0
            and intel.pilot_dir != 0
            and intel.pilot_dir == cmd_dir
            and (not cancel_same_pends)
            and (not intel.hmm_shock_against)
            and (not spike_opp_hard)
            and intel.pilot_pnl_usd >= -0.45
            and (blitz_trend_dir == 0 or blitz_trend_dir == intel.pilot_dir)
        )

        # Szabad pending alap-távolság és lépésköz: 0.0 = Parancsnok AUTO választása, >0 = panel cél
        if cfg_dist_min > 0.0:
            pend_base_dist = max(
                broker_min_d,
                cfg_dist_min + (cfg_vol_mult * 0.25 * atr if cfg_vol_mult > 0.0 else 0.0),
            )
        else:
            auto_b_mult = (
                (0.32 if pressure_level >= 2 else 0.40)
                if (pressure_active or raid_active or blitz_same)
                else (0.65 if pb_id == 1 else 0.90)
            )
            pend_base_dist = max(broker_min_d, auto_b_mult * dist_m * atr)

        if cfg_ring_step > 0.0:
            pend_step_dist = max(
                1.0,
                cfg_ring_step + (cfg_vol_mult * 0.15 * atr if cfg_vol_mult > 0.0 else 0.0),
            )
        else:
            auto_s_mult = (
                0.30
                if (pressure_active or raid_active or blitz_same)
                else (0.50 if pb_id == 1 else 0.65)
            )
            pend_step_dist = max(max(0.5 * spr, 2.0), auto_s_mult * dist_m * atr)

        free_pend_mode = bool(cfg is not None and entry_mode_cfg != "instant_only")
        want_same = 0 if cancel_same_pends else max(2, int(round(same_pend_units)))
        if raid_active and not cancel_same_pends:
            want_same = max(want_same, 3, int(round(same_pend_units)))
        pressure_ladder_safe = bool(
            (pilot_support_active or intel.tot_pl >= 0.25 or free_pend_mode)
            and (be_protected_n >= 1 or blitz_same or pilot_support_active or free_pend_mode)
        )
        if pressure_active and pressure_ladder_safe:
            want_same = max(want_same, 5 if pressure_level >= 2 else 4, int(round(same_pend_units)))
        if pilot_support_active:
            want_same = max(want_same, 3 if not (pressure_active and pressure_ladder_safe) else 5)
        if (not cancel_same_pends) and pend_rings_cfg > 0:
            want_same = max(want_same, pend_rings_cfg)
        want_same = 0 if cancel_same_pends else min(max_pend_cfg, want_same)

        mtf_d_l3 = float(intel.vec34[11])
        r1m_atr_now = float(intel.vec34[17])
        macro_strong_dir = 0
        if mtf_d_l3 >= 0.48 and ((intel.fut_ret_300s >= max(110.0, 1.80 * atr)) if intel.sig_fresh else (r1m_atr_now >= 0.90)):
            macro_strong_dir = 1
        elif mtf_d_l3 <= -0.48 and ((intel.fut_ret_300s <= -max(110.0, 1.80 * atr)) if intel.sig_fresh else (r1m_atr_now <= -0.90)):
            macro_strong_dir = -1

        slow_trend_l3 = int(cmd_dir_out.get("slow_trend_dir", 0) or 0)
        chop_hour_l3 = bool(cmd_dir_out.get("chop_hour_active", False))
        high_vol_or_trend_auto = bool(
            intel.pilot_n == 0
            and (not free_pend_mode)
            and (atr >= 75.0 or blitz_trend_dir != 0 or abs(mtf_d_l3) >= 0.45 or slow_trend_l3 != 0 or chop_hour_l3)
        )
        if intel.pilot_n == 0 and pb_id in (0, 5):
            want_same = 0
        if high_vol_or_trend_auto and (not (pressure_active and pressure_ladder_safe)):
            want_same = 0
        if (not free_pend_mode) and (not raid_active) and (not pressure_active) and (not pilot_support_active):
            if n_tot >= 1 and dom_pnl_atr < 0.15 and intel.alignment_score < 0.50:
                want_same = 0
            elif intel.pilot_n == 0:
                want_same = min(want_same, 1)

        if (blitz_trend_dir != 0 and cmd_dir == -blitz_trend_dir) or (macro_strong_dir != 0 and cmd_dir == -macro_strong_dir):
            want_same = 0
        if pb_id != 0 and cmd_dir != 0 and want_same > cur_same_pends and n_tot < max_pos_cfg and (not spike_opp_hard):
            need_s = min(8, max(0, want_same - cur_same_pends))
            if cmd_dir > 0:
                s_kind = "BUY_LIMIT"
                s_cands = tuple(intel.bid - (pend_base_dist + k_s * pend_step_dist) for k_s in range(need_s))
            else:
                s_kind = "SELL_LIMIT"
                s_cands = tuple(intel.ask + (pend_base_dist + k_s * pend_step_dist) for k_s in range(need_s))
            for px_s in s_cands:
                same_traps.append((s_kind, round(px_s, 2), round(intel.lot_unit, 2)))

        # v6.4.2 Pilóta támogató pending-létra: szabad max_pend_cfg / pend_rings_cfg szerint
        if (
            intel.pilot_n > 0
            and intel.pilot_dir != 0
            and (not intel.hmm_shock_against)
        ):
            _p_kind = "BUY_LIMIT" if intel.pilot_dir > 0 else "SELL_LIMIT"
            _has_pw = bool(getattr(intel, "has_pend_whitelist", True))
            cur_pilot_pends = sum(
                1
                for o in intel.live_pendings
                if float(o.get("lot", 0.01) or 0.01) < 0.029
                and str(o.get("order_kind", "")).upper() == _p_kind
                and ((not _has_pw) or int(o.get("ticket", 0) or 0) in intel.copilot_pending_tickets)
            )
            want_pilot_p = min(
                max_pend_cfg,
                max(int(intel.pilot_n), pend_rings_cfg if pend_rings_cfg > 0 else int(intel.pilot_n)),
            )
            same_traps = [t for t in same_traps if t[0] == _p_kind]
            rem_cap = max(0, want_pilot_p - cur_pilot_pends)
            if len(same_traps) > rem_cap:
                same_traps = same_traps[:rem_cap]
            if cur_pilot_pends + len(same_traps) < want_pilot_p and n_tot < max_pos_cfg:
                d_base = pend_base_dist
                d_step = pend_step_dist
                min_col_p = max(1.0, min(0.45 * pend_step_dist, max(1.0 * spr, 2.0)))
                need_p = min(6, want_pilot_p - cur_pilot_pends - len(same_traps))
                added_p = 0
                for k_slot in range(want_pilot_p):
                    if added_p >= need_p:
                        break
                    dist_k = d_base + k_slot * d_step
                    px_k = round(
                        (intel.bid - dist_k) if intel.pilot_dir > 0 else (intel.ask + dist_k),
                        2,
                    )
                    coll_p = any(
                        abs(float(o.get("price", 0.0) or 0.0) - px_k) < min_col_p
                        for o in intel.live_pendings
                    ) or any(abs(float(t[1]) - px_k) < min_col_p for t in same_traps)
                    if not coll_p:
                        same_traps.append((_p_kind, px_k, round(intel.lot_unit, 2)))
                        added_p += 1

        want_ctr = min(2 if pb_id in (2, 5) else 1, max(0, int(round(trap_units))))
        if both_sides and n_tot >= 2:
            want_ctr = min(want_ctr, 1)
        if intel.pilot_n == 0 and pb_id in (0, 5):
            want_ctr = 0
        if high_vol_or_trend_auto:
            want_ctr = 0
        if intel.pilot_n == 0 and dom_dir != 0 and intel.smc_dir == dom_dir and (mtf_d_l3 * dom_dir) >= 0.15:
            want_ctr = 0  # Önálló módban TILOS trend-ellenes passzív csapda az SMC+MTF trend útjába!
        # Erős (>1.5 ATR/perc) összehangolt lendületnél vagy tiszta rajtaütésnél vagy BLITZ_TREND-nél vagy erős makró-trendnél ne szabotálja ellenoldali limittel!
        strong_momentum_same = (
            dom_dir != 0
            and intel.alignment_score >= 0.70
            and (r1m_atr_now * dom_dir >= 1.50 or (dom_dir == intel.signal_dir and abs(r1m_atr_now) >= 1.50))
        )
        if (
            (blitz_trend_dir != 0 and (dom_dir == blitz_trend_dir or n_tot == 0))
            or (macro_strong_dir != 0 and dom_dir == macro_strong_dir and dom_pnl_atr >= -0.40)
            or (strong_momentum_same and not (abs(intel.buy_lots - intel.sell_lots) > 1e-6 and dom_pnl_atr <= -1.2))
            or (raid_active and (not both_sides) and dom_dir == raid_dir and dom_pnl_atr >= -0.25)
            or (pressure_active and (not both_sides) and dom_dir == strike_wave_dir and dom_pnl_atr >= -0.25)
        ):
            want_ctr = 0
        lot_imbalance = abs(intel.buy_lots - intel.sell_lots)
        max_ctr_lots = max(2.0 * intel.lot_unit, lot_imbalance + intel.lot_unit)
        if pb_id != 0 and dom_dir != 0 and n_tot > 0 and want_ctr > cur_ctr_pends and cur_ctr_lots < (max_ctr_lots - 1e-6) and (best_arm == 3 or pb_id in (2, 5) or defcon >= 2):
            c_d1 = max(broker_min_d, pend_base_dist * 1.15)
            c_d2 = c_d1 + pend_step_dist
            need_c = min(2, want_ctr - cur_ctr_pends)
            if dom_dir > 0:
                c_kind, c_cands = "SELL_LIMIT", (intel.ask + c_d1, intel.ask + c_d2)
            else:
                c_kind, c_cands = "BUY_LIMIT", (intel.bid - c_d1, intel.bid - c_d2)
            allow_double_ctr = (
                (not both_sides or lot_imbalance >= (2.0 * intel.lot_unit - 1e-6))
                and cur_ctr_lots < (1.5 * intel.lot_unit)
                and dom_pnl_atr <= -0.80
                and n_tot >= 2
                and want_ctr >= 2
                and need_c == 1
            )
            c_lot = round(intel.lot_unit * (2.0 if allow_double_ctr else 1.0), 2)
            for px_c in c_cands[:need_c]:
                if blitz_trend_dir != 0:
                    c_opp_dir = -1 if c_kind.startswith("SELL") else 1
                    if c_opp_dir == -blitz_trend_dir:
                        continue
                counter_traps.append((c_kind, round(px_c, 2), c_lot))

        if blitz_trend_dir != 0:
            opp_prefix = "SELL_LIMIT" if blitz_trend_dir > 0 else "BUY_LIMIT"
            counter_traps = [t for t in counter_traps if str(t[0]).upper() != opp_prefix]

        spike_block_mkt = spike_opp_hard or spike_chase_hard
        allow_scale_in = (
            (not spike_block_mkt)
            and cmd_dir != 0
            and pb_id not in (0, 5)
            and n_trend < max_pos_cfg
            and (
                (defcon < 2 and best_arm == 1)
                or blitz_same
                or pressure_active
                or (raid_active and best_arm in (1, 2))
                or raid_rescue
                or pilot_support_active
                or (
                    pb_id in (2, 3, 4)
                    and defcon < 2
                    and (n_tot == 0 or n_trend >= 1)
                )
            )
        )
        scale_in_dir = cmd_dir if allow_scale_in else 0

        evac_actionable = bool(
            pair_rescue_tickets
            or prune_tickets
            or intel.hmm_shock_against
        )
        paper_dunkirk_demoted = bool(pb_id == 5 and (not evac_actionable))

        lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "tactical_arm": BTC_MCTS_ARMS[best_arm],
            "tactical_arm_id": int(best_arm),
            "defcon": int(defcon),
            "defcon_label": defcon_label,
            "cvar95": round(float(cvars[best_arm]), 2),
            "cancel_same_pends": bool(cancel_same_pends),
            "hedge_stop": hedge_stop,
            "pair_rescue_tickets": pair_rescue_tickets,
            "prune_tickets": prune_tickets,
            "same_traps": same_traps,
            "counter_traps": counter_traps,
            "scale_in_dir": int(scale_in_dir),
            "pressure_active": bool(pressure_active),
            "pressure_level": int(pressure_level),
            "blitz_trend_dir": int(blitz_trend_dir),
            "harvest_secure": bool(best_arm == 4 or pb_id == 4),
            "paper_dunkirk_demoted": bool(paper_dunkirk_demoted),
            "trail_patience": round(trail_pat, 3),
            "dist_atr_mult": round(dist_m, 3),
            "pend_base_dist": round(pend_base_dist, 2),
            "pend_step_dist": round(pend_step_dist, 2),
            "scores": scores_out,
            "latency_ms": lat_ms,
        }
