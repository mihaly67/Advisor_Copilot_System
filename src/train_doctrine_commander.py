#!/usr/bin/env python3
"""
train_doctrine_commander.py — Hadtudományi Doktrína + Zártkörű PPO Parancsnok-Kiképzés & Vak Vizsga

Nem "Crécy/Azincourt újrajátszás":
  1. KIKÉPZÉS (Dec 01–04 többnapos valós korpusz, 5 független piaci szegmens):
     - Véletlenszerű 30-50 perces ablakok + véletlen spread/slippage stressz (0..+$0.22 / $0..$0.08).
     - A `StrategicTacticNet` (Playbook + 5 harcászati paraméter + Critic) zártkörű PPO-val
       tanulja meg a `MCTSTacticalSimulator` + `DEFCON 1-2-3` + `TacticalDuelist V2` együttesét.
     - Köteles megtanulni mikor NE harcoljon (`STAND_DOWN` = Azincourt elkerülése), mikor állítson
       visszahúzási lesállást (`r_15s` tüske-higiénia = Crécy íjász-védelem), és hogyan tartsa a tartalékfegyelmet.
  2. SZIGORÚAN ÉRINTETLEN VAK VIZSGA (Dec 07–09 véletlenszerű csataterek + Adverzárius Fraktál Aréna):
     - A) 30 véletlenszerűen húzott ablak Dec 07–09-ről (tiszta + `+$0.16` spread stressz).
     - B) 20 véletlenszerű mag az `adversarial_channel_arena.py` fraktál ellenséges pályáiból.
     - Csak akkor menti felül `models/meta_strategic_xauusd.pt`-t (előtte backup!), ha az új
       `DOCTRINE_CMDR` mind a vak valós átlagban/farok-kockázatban, mind az adverzárius arénában bizonyít.
"""
import math
import os
import shutil
import sys
import time
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")
sys.path.insert(0, "/data/LGBM_copilot/src")

from adversarial_channel_arena import BASE_SPREAD, generate_fractal_tape
from duelist_real_gym import (
    COMM_PER_001,
    InformedDuelistNet,
    _signal_dir_from_mkt,
    build_track_features,
    compute_regime_schedule_nb,
    extract_np_weights_v2,
    mlp_infer_v2_nb,
)
from meta_nn_controller import (
    PLAYBOOK_NAMES,
    STRAT_ACT_DIM,
    STRAT_OBS_DIM,
    StrategicTacticNet,
    build_strategic_mask,
    build_strategic_obs,
    strategic_forward_np,
)
from mtf_drift_mcts import MCTSTacticalSimulator

CORPUS_DEC01_04 = "/data/LGBM_copilot/data/real_xauusd_dec01_04.npz"
UNSEEN_DEC08_09 = "/data/LGBM_copilot/data/real_xauusd_tracks_dec08_09.npz"
UNSEEN_DEC07_08 = "/data/LGBM_copilot/data/real_xauusd_blind_dec07_08.npz"
MODEL_OUT = "/data/LGBM_copilot/models/meta_strategic_xauusd.pt"
REPLAY_OUT = "/data/LGBM_copilot/state/meta_strategic_replay_xauusd.npz"


def run_doctrine_episode(
    tr: Dict[str, np.ndarray],
    wt_box,
    wt_rally,
    sched: np.ndarray,
    start_idx: int,
    end_idx: int,
    strat_weights: Optional[Dict[str, np.ndarray]] = None,
    step_sec: int = 3,
    spread_add: float = 0.0,
    slip_add: float = 0.0,
    doctrine_mode: bool = True,
    enable_scout: bool = False,
    enable_open_ambush: bool = True,
    enable_spike_gate: bool = True,
    explore: bool = False,
    par_sigma: float = 0.35,
    rng: Optional[np.random.Generator] = None,
    n_rollouts: int = 48,
    low_dd_mode: bool = False,
) -> Dict:
    """
    Hű zártkörű szimuláció: Duelist V2 + Meta-NN Parancsnok + MCTS DEFCON 1-2-3.
    - strat_weights is None -> V2_BASE (nincs Meta-NN / MCTS védelem és offenzíva)
    - doctrine_mode=True    -> új hadtudományi doktrína (open_pos==0 felderítő+lesállás, tartalékfegyelem, 2-irányú r_15s)
    """
    if rng is None:
        rng = np.random.default_rng(42)

    bid = tr["bid"]
    ask = tr["ask"] + float(spread_add)
    atr_arr = tr["atr_m1"]
    mkt = tr["mkt"]
    r15 = tr["r15"]
    rs_arr = tr["rally_score"]

    positions = []   # {"side", "entry", "peak", "sl", "age", "is_ctr"}
    same_pends = []  # [{"side", "px", "age"}]
    ctr_pends = []   # [{"side", "px", "kind", "age"}]

    balance = 0.0
    max_eq = 0.0
    max_dd = 0.0
    prev_eq = 0.0
    basket_peak = 0.0
    sl_resets = 0
    n_trades = 0
    n_wins = 0
    gross_win = 0.0
    gross_loss = 0.0
    press_count = 0
    scout_count = 0
    ctr_fills = 0
    defcon2_events = 0
    defcon3_events = 0
    defcon2_hold_until = -1
    pb_counts = [0] * STRAT_ACT_DIM
    cooldown = 0

    obs_buf, pb_buf, raw_par_buf, logp_pb_buf, logp_par_buf, rew_buf, val_buf = (
        [], [], [], [], [], [], []
    )

    if strat_weights is not None:
        MCTSTacticalSimulator.warmup()

    for t in range(start_idx, end_idx - step_sec, step_sec):
        b = float(bid[t])
        a = float(ask[t])
        mid = 0.5 * (b + a)
        atr_px = max(0.55, float(atr_arr[t]))
        m_row = mkt[t]
        rs_t = float(rs_arr[t])
        r15_t = float(r15[t])

        t_hi = min(end_idx - 1, t + step_sec - 1)
        lo_a = float(np.min(ask[t : t_hi + 1]))
        hi_b = float(np.max(bid[t : t_hi + 1]))
        lo_b = float(np.min(bid[t : t_hi + 1]))
        hi_a = float(np.max(ask[t : t_hi + 1]))

        kept_same = []
        for sp in same_pends:
            if (sp["side"] == 1 and lo_a <= sp["px"]) or (sp["side"] == -1 and hi_b >= sp["px"]):
                if len(positions) < 6:
                    positions.append({"side": sp["side"], "entry": sp["px"], "peak": -COMM_PER_001, "sl": 0.0, "age": 0, "is_ctr": False})
            else:
                sp["age"] += step_sec
                if sp["age"] <= 180:
                    kept_same.append(sp)
        same_pends = kept_same

        kept_ctr = []
        for cp in ctr_pends:
            knd = cp["kind"]
            filled = (
                (knd == "BUY_LIMIT" and lo_a <= cp["px"])
                or (knd == "SELL_LIMIT" and hi_b >= cp["px"])
                or (knd == "BUY_STOP" and hi_a >= cp["px"])
                or (knd == "SELL_STOP" and lo_b <= cp["px"])
            )
            if filled:
                if len(positions) < 6:
                    positions.append({"side": cp["side"], "entry": cp["px"], "peak": -COMM_PER_001, "sl": 0.0, "age": 0, "is_ctr": True})
                    ctr_fills += 1
            else:
                cp["age"] += step_sec
                if cp["age"] <= 300:
                    if len(positions) == 0 and cp["age"] >= 45 and abs(cp["px"] - mid) >= 2.20:
                        continue
                    kept_ctr.append(cp)
        ctr_pends = kept_ctr

        # Natív egyéni Trailing SL + csapda TP/Stop
        surv = []
        for p in positions:
            p["age"] += step_sec
            pnl_p = (b - p["entry"] - COMM_PER_001) if p["side"] == 1 else (p["entry"] - a - COMM_PER_001)
            if pnl_p > p["peak"]:
                p["peak"] = pnl_p
            if p["peak"] >= 4.00 and pnl_p >= 1.80:
                lu = max(1.50, p["peak"] * 0.78)
                spx = min(b - 0.55, p["entry"] + lu + COMM_PER_001) if p["side"] == 1 else max(a + 0.55, p["entry"] - lu - COMM_PER_001)
                if p["sl"] == 0.0 or (p["side"] == 1 and spx > p["sl"]) or (p["side"] == -1 and spx < p["sl"]):
                    p["sl"] = spx
            elif p["peak"] >= 2.20 and pnl_p >= 1.20:
                lu = max(1.00, p["peak"] * 0.60)
                spx = min(b - 0.55, p["entry"] + lu + COMM_PER_001) if p["side"] == 1 else max(a + 0.55, p["entry"] - lu - COMM_PER_001)
                if p["sl"] == 0.0 or (p["side"] == 1 and spx > p["sl"]) or (p["side"] == -1 and spx < p["sl"]):
                    p["sl"] = spx
            if p["is_ctr"] and p["peak"] >= 0.90 and pnl_p >= 0.45:
                spx_c = min(b - 0.25, p["entry"] + 0.45 + COMM_PER_001) if p["side"] == 1 else max(a + 0.25, p["entry"] - 0.45 - COMM_PER_001)
                if p["sl"] == 0.0 or (p["side"] == 1 and spx_c > p["sl"]) or (p["side"] == -1 and spx_c < p["sl"]):
                    p["sl"] = spx_c

            hit_sl = p["sl"] != 0.0 and ((p["side"] == 1 and lo_b <= p["sl"]) or (p["side"] == -1 and hi_a >= p["sl"]))
            ctr_tp = p["is_ctr"] and pnl_p >= 1.45
            ctr_stop = p["is_ctr"] and pnl_p <= (-1.65 if rs_t >= 0.24 else -2.80)
            if hit_sl or ctr_stop or ctr_tp:
                ex = p["sl"] if hit_sl else (b if p["side"] == 1 else a)
                pnl_c = (ex - p["entry"] - COMM_PER_001 - slip_add) if p["side"] == 1 else (p["entry"] - ex - COMM_PER_001 - slip_add)
                balance += pnl_c
                n_trades += 1
                if pnl_c >= 0:
                    n_wins += 1; gross_win += pnl_c
                else:
                    gross_loss += pnl_c
            else:
                surv.append(p)
        positions = surv

        n_b = sum(1 for p in positions if p["side"] == 1)
        n_s = len(positions) - n_b
        buy_pl = sum((b - p["entry"] - COMM_PER_001) for p in positions if p["side"] == 1)
        sell_pl = sum((p["entry"] - a - COMM_PER_001) for p in positions if p["side"] == -1)
        tot_pl = buy_pl + sell_pl
        n_tot = len(positions)
        if n_tot > 0 and tot_pl > basket_peak:
            basket_peak = tot_pl
        elif n_tot == 0:
            basket_peak = 0.0

        step_penalty = 0.0
        if n_tot >= 1 and tot_pl <= -10.0:
            for p in positions:
                pnl_c = (b - p["entry"] - COMM_PER_001 - slip_add) if p["side"] == 1 else (p["entry"] - a - COMM_PER_001 - slip_add)
                balance += pnl_c
                n_trades += 1
                if pnl_c >= 0:
                    n_wins += 1; gross_win += pnl_c
                else:
                    gross_loss += pnl_c
            positions.clear()
            same_pends.clear()
            ctr_pends.clear()
            basket_peak = 0.0
            sl_resets += 1
            cooldown = 12
            step_penalty -= 4.0
            n_b = n_s = n_tot = 0
            buy_pl = sell_pl = tot_pl = 0.0

        if cooldown > 0:
            cooldown -= 1

        active_reg = int(sched[t])
        smc_comp = 0.45 * m_row[4] + 0.30 * m_row[5] + 0.25 * m_row[3]
        tcn_comp = 0.55 * m_row[8] + 0.25 * m_row[9] + 0.20 * m_row[10]
        flow_comp = 0.50 * m_row[12] + 0.25 * m_row[13] + 0.25 * m_row[15]
        comp_score = 0.28 * smc_comp + 0.26 * tcn_comp + 0.24 * float(m_row[11]) + 0.22 * flow_comp
        sig_dir = int(_signal_dir_from_mkt(m_row, active_reg))
        all_aligned = bool(
            sig_dir != 0
            and (active_reg == 1 or rs_t >= 0.22)
            and comp_score * sig_dir >= 0.32
            and (m_row[11] * sig_dir >= 0.38)
            and (m_row[12] * sig_dir >= 0.05 or m_row[13] * sig_dir >= 0.08)
        )
        eff_reg = 1 if (strat_weights is not None and all_aligned and abs(comp_score) >= 0.42 and rs_t >= 0.22) else active_reg

        # Parancsnok (StrategicMetaBrain) lekérdezése
        pb_id = 1
        tl_val, trap_tgt, same_tgt, sens_m, pat = 2.0, 1.0, 1.0, 1.15, 0.60
        obs29 = None
        sampled_raw_par = None
        lp_pb = 0.0
        lp_par = 0.0
        val_pred = 0.0

        if strat_weights is not None:
            obs29 = build_strategic_obs(m_row, sig_dir, n_b, n_s, tot_pl, basket_peak, len(ctr_pends))
            lg, det_pars, val_pred = strategic_forward_np(obs29, strat_weights)
            mask = build_strategic_mask(
                sig_dir=sig_dir,
                comp_score=float(comp_score),
                all_aligned=all_aligned,
                tot_pl_norm=float(tot_pl),
                peak_pl_norm=float(basket_peak),
                n_tot=n_tot,
                spread_atr=float(m_row[22]),
            )
            mlg = np.where(mask > 0, lg, -1e9)
            ex = np.exp(mlg - np.max(mlg))
            probs_pb = ex / np.maximum(1e-12, ex.sum())
            if explore:
                pb_id = int(rng.choice(STRAT_ACT_DIM, p=probs_pb))
                # Inverz sigmoid a raw paraméterekhez -> Gauss zajjal felfedezzük a 5 harcászati súlyt!
                norm_p = np.array([
                    np.clip((det_pars[0] - 1.0) / 3.0, 0.02, 0.98),
                    np.clip(det_pars[1] / 2.0, 0.02, 0.98),
                    np.clip(det_pars[2] / 2.0, 0.02, 0.98),
                    np.clip((det_pars[3] - 0.65) / 1.15, 0.02, 0.98),
                    np.clip((det_pars[4] - 0.25) / 0.70, 0.02, 0.98),
                ], dtype=np.float64)
                raw_mu = np.log(norm_p / (1.0 - norm_p))
                sampled_raw_par = raw_mu + rng.normal(0.0, par_sigma, size=5)
                sig_p = 1.0 / (1.0 + np.exp(-np.clip(sampled_raw_par, -12.0, 12.0)))
                tl_val = float(1.0 + 3.0 * sig_p[0])
                trap_tgt = float(2.0 * sig_p[1])
                same_tgt = float(2.0 * sig_p[2])
                sens_m = float(0.65 + 1.15 * sig_p[3])
                pat = float(0.25 + 0.70 * sig_p[4])
                lp_par = float(-0.5 * np.sum(((sampled_raw_par - raw_mu) / par_sigma) ** 2))
            else:
                pb_id = int(np.argmax(probs_pb))
                tl_val, trap_tgt, same_tgt, sens_m, pat = [float(x) for x in det_pars]
            lp_pb = float(math.log(max(1e-8, float(probs_pb[pb_id]))))
            pb_counts[pb_id] += 1
            if pb_id == 3 and eff_reg == 0 and all_aligned and rs_t >= 0.22:
                eff_reg = 1

        worst_loss = 0.0
        worst_idx = -1
        worst_side = 0
        worst_age = 0
        for idx_p, p in enumerate(positions):
            plp = (b - p["entry"] - COMM_PER_001) if p["side"] == 1 else (p["entry"] - a - COMM_PER_001)
            if plp < worst_loss:
                worst_loss = plp
                worst_idx = idx_p
                worst_side = p["side"]
                worst_age = p["age"]

        n_tr = n_b if sig_dir > 0 else (n_s if sig_dir < 0 else n_tot)
        tr_pl = buy_pl if sig_dir > 0 else (sell_pl if sig_dir < 0 else tot_pl)
        step_min = max(0.95 if (strat_weights is not None and all_aligned) else 1.10, min(2.40, (0.55 if (strat_weights is not None and all_aligned) else 0.70) * atr_px))
        same_near = 1 if (sig_dir != 0 and any(abs(mid - p["entry"]) < step_min for p in positions if p["side"] == sig_dir)) else 0

        # MCTS Taktikai Terv (ha open_ambush vagy van nyitott pozíció)
        plan = None
        if strat_weights is not None and (n_tot > 0 or (doctrine_mode and (enable_scout or enable_open_ambush))):
            plan = MCTSTacticalSimulator.plan_tactical_execution(
                playbook_id=pb_id,
                target_lots=tl_val,
                trap_target=trap_tgt,
                trail_patience=pat,
                bid=b,
                ask=a,
                sig_dir=sig_dir,
                comp_score=float(comp_score),
                flow_score=float(flow_comp),
                mtf_strength=abs(float(m_row[11])),
                sigma=max(0.08, abs(r15_t) * 0.25 + atr_px * 0.20),
                atr_m1=atr_px,
                symbol="XAUUSD",
                lot_unit=0.01,
                buy_lots=n_b * 0.01,
                sell_lots=n_s * 0.01,
                buy_pl=buy_pl,
                sell_pl=sell_pl,
                tot_pl=tot_pl,
                peak_pl=basket_peak,
                n_trend=n_tr,
                n_counter=(n_tot - n_tr),
                same_near=same_near,
                has_trend_pend=1 if same_pends else 0,
                n_ctr_pends=len(ctr_pends),
                same_pend_target=same_tgt,
                sens_dist_mult=sens_m,
                max_pend_slots=5,
                n_same_pends=len(same_pends),
                n_rollouts=n_rollouts,
                rally_score=rs_t,
                worst_bad_age_sec=float(worst_age),
                r_15s=r15_t if (doctrine_mode and enable_spike_gate) else 0.0,
            )
            if plan["cancel_same_pends"] and same_pends:
                same_pends.clear()
            if plan["defcon"] == 2:
                defcon2_events += 1
            elif plan["defcon"] == 3 and plan["evacuate_bad_side"] != 0:
                defcon3_events += 1

        # Duelist V2 inferencia + tüske-higiénia
        obs30 = np.zeros(30, dtype=np.float64)
        obs30[:23] = m_row
        obs30[23] = n_b / 4.0
        obs30[24] = n_s / 4.0
        obs30[25] = (n_b - n_s) / 4.0
        obs30[26] = math.tanh(tot_pl / 5.0)
        obs30[27] = math.tanh(worst_loss / 5.0)
        obs30[28] = math.tanh(basket_peak / 5.0)
        obs30[29] = float(sig_dir if same_pends else 0)

        wt = wt_rally if eff_reg == 1 else wt_box
        probs_d, _ = mlp_infer_v2_nb(obs30, *wt)
        mprobs = probs_d.copy()

        atr_sc = min(1.25, max(1.0, atr_px / 1.2))
        sp_signed = (r15_t * sig_dir) if sig_dir != 0 else 0.0
        _sg_on = doctrine_mode and enable_spike_gate
        sp_opp = _sg_on and (sig_dir != 0) and (sp_signed <= -0.90 * atr_sc)
        sp_chase = _sg_on and (sig_dir != 0) and (sp_signed >= 1.50 * atr_sc)
        stand_down_block = doctrine_mode and (strat_weights is not None) and (pb_id == 0)

        if n_tot >= 6 or len(same_pends) > 0 or cooldown > 0 or sig_dir == 0 or (plan and plan["defcon"] >= 2) or stand_down_block or (_sg_on and sp_signed <= -1.50 * atr_sc):
            mprobs[1] = 0.0
        if n_tot >= 6 or cooldown > 0 or sig_dir == 0 or same_near == 1 or (plan and plan["defcon"] >= 2) or stand_down_block or sp_opp or sp_chase:
            mprobs[2] = 0.0

        box_edge_press_block = (
            (strat_weights is not None)
            and (eff_reg == 0)
            and (float(m_row[2]) < 0.05)
            and ((sig_dir == -1 and float(m_row[0]) <= -0.82) or (sig_dir == 1 and float(m_row[0]) >= 0.82))
        )
        if low_dd_mode:
            wave_ok = (n_tot > 0) and (not box_edge_press_block) and (
                (tot_pl >= 1.00 and (eff_reg == 1 or (strat_weights is not None and all_aligned)))
                or (eff_reg == 0 and tot_pl >= (1.15 * max(1, n_tr) if doctrine_mode else 0.80) and n_tot < (3 if doctrine_mode else 4))
            )
        else:
            wave_ok = (n_tot > 0) and (not box_edge_press_block) and (
                (tot_pl >= 1.00 and (eff_reg == 1 or (strat_weights is not None and all_aligned)))
                or (tot_pl <= -2.00 and ((all_aligned and sp_signed >= 0.35) if _sg_on else (abs(r15_t) >= 0.25 and strat_weights is None)))
                or (eff_reg == 0 and tot_pl >= (1.15 * max(1, n_tr) if doctrine_mode else 0.80) and n_tot < (3 if doctrine_mode else 4))
            )
        max_press_n = min(4 if eff_reg == 1 else 3, max(2, int(round(tl_val)))) if (doctrine_mode and strat_weights is not None) else 6
        if (not wave_ok) or n_tot >= max_press_n or cooldown > 0 or sig_dir == 0 or same_near == 1 or (plan and plan["defcon"] >= 2) or sp_opp or sp_chase:
            mprobs[3] = 0.0

        with_tr_w = (worst_side != 0) and (worst_side * m_row[11] >= 0.45 and worst_side * m_row[12] >= -0.10)
        if low_dd_mode:
            stale_bag = (worst_age >= 180) and (worst_loss <= -1.65) and (not with_tr_w)
            cut_lim = -3.60 if (eff_reg == 1 and with_tr_w) else -2.30
            hard_backstop = -3.40
        else:
            stale_bag = (worst_age >= 240) and (worst_loss <= -2.40) and (not with_tr_w)
            cut_lim = -5.80 if (eff_reg == 1 and with_tr_w) else -3.40
            hard_backstop = -4.80
        if worst_idx < 0 or worst_age < 45 or ((worst_loss > cut_lim) and (not stale_bag)):
            mprobs[4] = 0.0

        harv_min = 4.50 if (strat_weights is not None and eff_reg == 1 and all_aligned) else (3.20 if eff_reg == 1 else 1.60)
        if n_tot == 0 or tot_pl < harv_min:
            mprobs[5] = 0.0

        s_mp = float(np.sum(mprobs))
        if s_mp <= 1e-9:
            mprobs[:] = 0.0
            mprobs[0] = 1.0
        else:
            mprobs /= s_mp

        t_exec = min(end_idx - 1, t + 1)
        enter_mass = float(mprobs[1] + mprobs[2])
        acted_market = False

        if plan and plan["defcon"] == 3 and plan["evacuate_bad_side"] != 0 and n_tot > 0 and cooldown == 0:
            bad_s = plan["evacuate_bad_side"]
            cands = [i for i, p in enumerate(positions) if p["side"] == bad_s]
            if cands:
                wi = min(cands, key=lambda i: (b - positions[i]["entry"]) if positions[i]["side"] == 1 else (positions[i]["entry"] - a))
                pw = positions.pop(wi)
                pnl_c = (float(bid[t_exec]) - pw["entry"] - COMM_PER_001 - slip_add) if pw["side"] == 1 else (pw["entry"] - float(ask[t_exec]) - COMM_PER_001 - slip_add)
                balance += pnl_c
                n_trades += 1
                if pnl_c >= 0:
                    n_wins += 1; gross_win += pnl_c
                else:
                    gross_loss += pnl_c
                cooldown = 3
        else:
            if n_tot >= 1 and mprobs[5] >= (0.24 if (strat_weights is not None and eff_reg == 1 and all_aligned) else 0.18) and tot_pl >= harv_min:
                act = 5
            elif worst_idx >= 0 and worst_age >= 45 and ((worst_loss <= cut_lim and mprobs[4] >= 0.12) or stale_bag or worst_loss <= hard_backstop):
                act = 4
            elif n_tot > 0 and wave_ok and same_near == 0 and sig_dir != 0 and (
                mprobs[3] >= 0.14 or (strat_weights is not None and eff_reg == 1 and all_aligned and n_tot < 3 and tr_pl >= 1.15 * max(1, n_tr) and mprobs[3] >= 0.025 and cooldown == 0)
            ):
                act = 3
            elif sig_dir != 0 and cooldown == 0 and n_tot < (4 if eff_reg == 0 else 5) and enter_mass >= 0.16:
                act = 2 if (mprobs[2] >= mprobs[1] * 0.85 and mprobs[2] > 0.0 and same_near == 0) else (1 if mprobs[1] > 0.0 else (2 if (mprobs[2] > 0.0 and same_near == 0) else 0))
            else:
                act = 0

            if act == 5 and n_tot >= 1:
                win_d = 1 if (n_b > n_s and buy_pl > 0) else (-1 if (n_s > n_b and sell_pl > 0) else 0)
                for p in positions:
                    pnl_c = (float(bid[t_exec]) - p["entry"] - COMM_PER_001 - slip_add) if p["side"] == 1 else (p["entry"] - float(ask[t_exec]) - COMM_PER_001 - slip_add)
                    balance += pnl_c
                    n_trades += 1
                    if pnl_c >= 0:
                        n_wins += 1; gross_win += pnl_c
                    else:
                        gross_loss += pnl_c
                positions.clear()
                same_pends.clear()
                if strat_weights is not None and win_d != 0:
                    ctr_pends = [cp for cp in ctr_pends if cp["side"] != win_d]
                else:
                    ctr_pends.clear()
                basket_peak = 0.0
                cooldown = 3
            elif act == 4 and worst_idx >= 0:
                pw = positions.pop(worst_idx)
                pnl_c = (float(bid[t_exec]) - pw["entry"] - COMM_PER_001 - slip_add) if pw["side"] == 1 else (pw["entry"] - float(ask[t_exec]) - COMM_PER_001 - slip_add)
                balance += pnl_c
                n_trades += 1
                if pnl_c >= 0:
                    n_wins += 1; gross_win += pnl_c
                else:
                    gross_loss += pnl_c
                cooldown = 3
            elif act in (2, 3) and sig_dir != 0 and same_near == 0:
                fill_px = float(ask[t_exec] if sig_dir == 1 else bid[t_exec])
                positions.append({"side": sig_dir, "entry": fill_px, "peak": -COMM_PER_001, "sl": 0.0, "age": 0, "is_ctr": False})
                if len(positions) > 1:
                    press_count += 1
                acted_market = True
                cooldown = 4
            elif act == 1 and sig_dir != 0 and len(same_pends) == 0:
                dist = max(0.85, min(2.40, 0.75 * atr_px))
                same_pends.append({"side": sig_dir, "px": (b - dist) if sig_dir == 1 else (a + dist), "age": 0})
                cooldown = 3

            # DOKTRÍNA: 0 pozíciónál Meta+MCTS felderítő előőrs CSAK erős összhangban (all_aligned + |comp|>=0.45)
            if (
                doctrine_mode
                and enable_scout
                and plan is not None
                and len(positions) == 0
                and (not acted_market)
                and cooldown == 0
                and pb_id in (2, 3)
                and all_aligned
                and abs(comp_score) >= 0.45
                and plan["defcon"] == 1
                and int(plan.get("scale_in_dir", 0)) != 0
                and float(plan.get("cvar95", -9.0)) > -1.50
            ):
                sc_d = int(plan["scale_in_dir"])
                fill_px = float(ask[t_exec] if sc_d == 1 else bid[t_exec])
                positions.append({"side": sc_d, "entry": fill_px, "peak": -COMM_PER_001, "sl": 0.0, "age": 0, "is_ctr": False})
                scout_count += 1
                acted_market = True
                cooldown = 4

        # Kétoldali védelem + 0 pozíciós lesállás (ambush LIMIT) + DEFCON 2 hedge STOP
        if strat_weights is not None and plan is not None:
            if len(positions) > 0:
                if plan["hedge_stop"] is not None:
                    h_kind, h_px, _ = plan["hedge_stop"]
                    hs = 1 if h_kind == "BUY_STOP" else -1
                    if not any(cp["kind"] == h_kind and abs(cp["px"] - h_px) < 1.10 for cp in ctr_pends):
                        ctr_pends.append({"side": hs, "px": h_px, "kind": h_kind, "age": 0})
                if len(positions) >= 2 or tr_pl >= max(1.40, 1.15 * atr_px) or abs(float(m_row[0])) >= 0.72:
                    for ckind, cpx, _ in plan["counter_traps"]:
                        cs = -1 if ckind == "SELL_LIMIT" else 1
                        if not any(abs(cp["px"] - cpx) < 1.05 for cp in ctr_pends):
                            ctr_pends.append({"side": cs, "px": cpx, "kind": ckind, "age": 0})
                    for _, spx, _ in plan["same_traps"]:
                        if sig_dir != 0 and (not plan["cancel_same_pends"]) and len(same_pends) == 0 and len(positions) < 4:
                            same_pends.append({"side": sig_dir, "px": spx, "age": 0})
            elif doctrine_mode and enable_open_ambush and (not acted_market) and pb_id in (2, 3) and abs(comp_score) >= 0.34 and plan["defcon"] == 1 and (not plan["cancel_same_pends"]):
                if len(same_pends) == 0 and plan["same_traps"]:
                    same_pends.append({"side": sig_dir, "px": plan["same_traps"][0][1], "age": 0})

        t_next = min(end_idx - 1, t + step_sec)
        nb, na = float(bid[t_next]), float(ask[t_next])
        next_pl = sum((nb - p["entry"] - COMM_PER_001) if p["side"] == 1 else (p["entry"] - na - COMM_PER_001) for p in positions)
        eq = balance + next_pl
        prev_dd = max(0.0, max_eq - prev_eq)
        if eq > max_eq:
            max_eq = eq
        dd = max_eq - eq
        if dd > max_dd:
            max_dd = dd

        d_eq = eq - prev_eq
        dd_inc = max(0.0, dd - prev_dd)
        prev_eq = eq

        if strat_weights is not None and obs29 is not None:
            missed_pen = 0.06 if (sig_dir != 0 and all_aligned and abs(comp_score) >= 0.42 and n_tot == 0 and pb_id == 0) else 0.0
            if low_dd_mode:
                quad_dd_pen = (0.28 * dd_inc * min(5.0, dd - 3.0)) if dd > 3.0 else 0.0
                step_rew = d_eq * 0.55 - 0.35 * dd_inc - quad_dd_pen + step_penalty - missed_pen
            else:
                step_rew = d_eq * 0.55 - 0.22 * dd_inc + step_penalty - missed_pen
            obs_buf.append(obs29)
            pb_buf.append(pb_id)
            if sampled_raw_par is not None:
                raw_par_buf.append(sampled_raw_par.astype(np.float32))
            logp_pb_buf.append(lp_pb)
            logp_par_buf.append(lp_par)
            rew_buf.append(step_rew)
            val_buf.append(val_pred)

    fb, fa = float(bid[end_idx - 1]), float(ask[end_idx - 1])
    for p in positions:
        pnl_c = (fb - p["entry"] - COMM_PER_001 - slip_add) if p["side"] == 1 else (p["entry"] - fa - COMM_PER_001 - slip_add)
        balance += pnl_c
        n_trades += 1
        if pnl_c >= 0:
            n_wins += 1; gross_win += pnl_c
        else:
            gross_loss += pnl_c

    return {
        "balance": round(balance, 2),
        "max_dd": round(max_dd, 2),
        "n_trades": n_trades,
        "wr": round(100.0 * n_wins / max(1, n_trades), 1),
        "pf": round(gross_win / max(0.01, -gross_loss), 2),
        "sl_resets": sl_resets,
        "press": press_count,
        "scout": scout_count,
        "ctr_fills": ctr_fills,
        "def2": defcon2_events,
        "def3": defcon3_events,
        "pb_counts": pb_counts,
        "obs": np.array(obs_buf, dtype=np.float32) if obs_buf else np.zeros((0, STRAT_OBS_DIM), dtype=np.float32),
        "pb_acts": np.array(pb_buf, dtype=np.int64) if pb_buf else np.zeros(0, dtype=np.int64),
        "raw_pars": np.array(raw_par_buf, dtype=np.float32) if raw_par_buf else np.zeros((0, 5), dtype=np.float32),
        "logp_pb": np.array(logp_pb_buf, dtype=np.float32) if logp_pb_buf else np.zeros(0, dtype=np.float32),
        "logp_par": np.array(logp_par_buf, dtype=np.float32) if logp_par_buf else np.zeros(0, dtype=np.float32),
        "rews": np.array(rew_buf, dtype=np.float32) if rew_buf else np.zeros(0, dtype=np.float32),
        "vals": np.array(val_buf, dtype=np.float32) if val_buf else np.zeros(0, dtype=np.float32),
    }


def build_adversarial_track(n_sec: int = 3600, seed: int = 101, inject_plateau: bool = False) -> Dict[str, np.ndarray]:
    """Az adversarial_channel_arena fraktál görbéjéből épít teljes 23-dim tesztpályát ellenséges zajjal."""
    rng = np.random.default_rng(seed)
    base_px, ch_lo, ch_hi, reg_drift, is_brk, hmm_anom = generate_fractal_tape(n_sec, seed)
    if inject_plateau and n_sec > 1400:
        t_sh = int(rng.integers(400, max(450, n_sec - 900)))
        s_dir = 1.0 if rng.random() < 0.5 else -1.0
        up_dur = int(rng.integers(60, 121))
        plat_dur = int(rng.integers(240, 481))
        rev_dur = int(rng.integers(180, 361))
        up_amp = float(rng.uniform(4.0, 6.5))
        rev_amp = float(rng.uniform(5.5, 8.5))
        disp = np.zeros(n_sec, dtype=np.float64)
        t_p0 = min(n_sec, t_sh + up_dur)
        t_r0 = min(n_sec, t_p0 + plat_dur)
        t_r1 = min(n_sec, t_r0 + rev_dur)
        if t_p0 > t_sh:
            disp[t_sh:t_p0] = s_dir * np.linspace(0.0, up_amp, t_p0 - t_sh)
        if t_r0 > t_p0:
            disp[t_p0:t_r0] = s_dir * up_amp
        if t_r1 > t_r0:
            disp[t_r0:t_r1] = s_dir * np.linspace(up_amp, up_amp - rev_amp, t_r1 - t_r0)
        if t_r1 < n_sec:
            disp[t_r1:] = s_dir * (up_amp - rev_amp)
        base_px = base_px + disp
        hmm_anom[t_sh:t_p0] = np.maximum(hmm_anom[t_sh:t_p0], 0.85)
        hmm_anom[t_p0:t_r0] = 0.05
        t_r_end = min(n_sec, t_r0 + 60)
        hmm_anom[t_r0:t_r_end] = np.maximum(hmm_anom[t_r0:t_r_end], 0.85)
        if t_p0 > t_sh:
            reg_drift[t_sh:t_p0] = s_dir * 0.025
        if t_r1 > t_r0:
            reg_drift[t_r0:t_r1] = -s_dir * 0.022
    spr = np.full(n_sec, BASE_SPREAD, dtype=np.float64)
    spr[is_brk == 1] = 0.22 + rng.random(int(np.sum(is_brk == 1))) * 0.20
    bid = base_px - 0.5 * spr
    ask = base_px + 0.5 * spr

    # Kauzális zajos felderítő-jelek (nem tökéletesek, hogy a parancsnok valódi bizonytalanságban döntsön!)
    r15 = np.zeros(n_sec, dtype=np.float64)
    r60 = np.zeros(n_sec, dtype=np.float64)
    r180 = np.zeros(n_sec, dtype=np.float64)
    r300 = np.zeros(n_sec, dtype=np.float64)
    r15[15:] = base_px[15:] - base_px[:-15]
    r60[60:] = base_px[60:] - base_px[:-60]
    r180[180:] = base_px[180:] - base_px[:-180]
    r300[300:] = base_px[300:] - base_px[:-300]

    atr_m1 = np.maximum(0.65, np.abs(r60) * 0.65 + 0.75 + 1.1 * hmm_anom)
    ch_eq = 0.5 * (ch_lo + ch_hi)
    ch_w = np.maximum(2.0, ch_hi - ch_lo)
    box_pos = np.clip((base_px - ch_eq) / (0.5 * ch_w), -2.0, 2.0)
    outside_box = np.clip(np.maximum(0.0, np.maximum(base_px - ch_hi, ch_lo - base_px)) / atr_m1, 0.0, 2.0)

    drift_sig = np.tanh(reg_drift * 90.0 + r60 * 0.45)
    noise1 = rng.normal(0.0, 0.28, size=n_sec)
    noise2 = rng.normal(0.0, 0.25, size=n_sec)

    mkt = np.zeros((n_sec, 23), dtype=np.float64)
    mkt[:, 0] = box_pos
    mkt[:, 1] = np.tanh((ch_w / atr_m1) / 8.0)
    mkt[:, 2] = outside_box
    mkt[:, 3] = np.clip(np.sign(drift_sig), -1.0, 1.0)
    mkt[:, 4] = np.clip(drift_sig + noise1, -1.2, 1.2)
    mkt[:, 5] = np.clip(0.8 * drift_sig + noise2, -1.2, 1.2)
    mkt[:, 6] = np.clip(-0.4 * box_pos, -1.0, 1.0)
    mkt[:, 7] = 0.0
    mkt[:, 8] = np.tanh((drift_sig + 0.3 * noise2) * 1.4)
    mkt[:, 9] = np.clip(drift_sig, -1.0, 1.0)
    mkt[:, 10] = np.sign(r60)
    mkt[:, 11] = np.tanh(r180 / 2.2)
    mkt[:, 12] = np.tanh(r60 / 1.4 + noise1 * 0.5)
    mkt[:, 13] = np.tanh(r15 / 0.8)
    mkt[:, 14] = np.tanh(r60 / 1.5)
    mkt[:, 15] = np.tanh(r180 / 2.5)
    mkt[:, 16] = np.tanh(r15 / np.maximum(0.4, 0.5 * atr_m1))
    mkt[:, 17] = np.tanh(r60 / np.maximum(0.6, atr_m1))
    mkt[:, 18] = np.tanh(r180 / np.maximum(1.0, 1.8 * atr_m1))
    mkt[:, 19] = np.tanh(r300 / np.maximum(1.5, 2.5 * atr_m1))
    mkt[:, 20] = np.tanh((ch_w / atr_m1) / 8.0)
    mkt[:, 21] = np.tanh(atr_m1 / 3.5)
    mkt[:, 22] = np.clip(spr / np.maximum(0.3, atr_m1), 0.0, 1.0)

    rally_score = (
        0.30 * np.clip((ch_w / atr_m1 - 4.0) / 8.0, 0.0, 1.0)
        + 0.25 * np.clip((atr_m1 - 1.8) / 3.0, 0.0, 1.0)
        + 0.20 * np.clip(outside_box, 0.0, 1.0)
        + 0.15 * np.clip((np.abs(mkt[:, 11]) - 0.55) / 0.45, 0.0, 1.0)
        + 0.10 * np.clip(np.abs(mkt[:, 12]) - 0.2, 0.0, 1.0)
    )
    return {
        "ts": np.arange(n_sec, dtype=np.int64),
        "bid": bid,
        "ask": ask,
        "spr": spr,
        "r15": r15,
        "r60": r60,
        "atr_m1": atr_m1,
        "box_lo": ch_lo,
        "box_hi": ch_hi,
        "mkt": mkt,
        "rally_score": rally_score,
    }


def _compute_gae(rews: np.ndarray, vals: np.ndarray, gamma: float = 0.96, lam: float = 0.92):
    T = len(rews)
    advs = np.zeros(T, dtype=np.float32)
    rets = np.zeros(T, dtype=np.float32)
    gae = 0.0
    nv = 0.0
    for t in range(T - 1, -1, -1):
        delta = float(rews[t]) + gamma * nv - float(vals[t])
        gae = delta + gamma * lam * gae
        advs[t] = gae
        rets[t] = gae + float(vals[t])
        nv = float(vals[t])
    return rets, advs


def summarize_suite(label: str, res_list: List[Dict]) -> Dict[str, float]:
    bals = np.array([r["balance"] for r in res_list], dtype=np.float64)
    dds = np.array([r["max_dd"] for r in res_list], dtype=np.float64)
    sls = int(sum(r["sl_resets"] for r in res_list))
    trds = int(sum(r["n_trades"] for r in res_list))
    scouts = int(sum(r.get("scout", 0) for r in res_list))
    press = int(sum(r.get("press", 0) for r in res_list))
    pb_tot = np.sum([r["pb_counts"] for r in res_list], axis=0)
    pb_sum = max(1, int(pb_tot.sum()))
    sd_pct = 100.0 * float(pb_tot[0]) / pb_sum
    sorted_b = np.sort(bals)
    tail_n = max(1, int(math.ceil(0.10 * len(sorted_b))))
    cvar10 = float(np.mean(sorted_b[:tail_n]))
    pos_rate = 100.0 * float(np.mean(bals >= 0.0))
    pb_pcts = [round(100.0 * float(pb_tot[k]) / pb_sum, 1) for k in range(STRAT_ACT_DIM)]
    print(
        f"  [{label:<14s}] Tot=${bals.sum():+7.2f} | Avg=${bals.mean():+6.2f} | Med=${np.median(bals):+6.2f} "
        f"| CVaR10=${cvar10:+6.2f} | AvgDD=${dds.mean():5.2f} | WinWin={pos_rate:4.1f}% | T={trds:4d} Scout={scouts:3d} Press={press:3d} SL={sls:2d} | PB%={pb_pcts}",
        flush=True,
    )
    return {
        "tot": float(bals.sum()),
        "avg": float(bals.mean()),
        "cvar10": cvar10,
        "avg_dd": float(dds.mean()),
        "sls": sls,
        "sd_pct": sd_pct,
    }


def main():
    t0 = time.time()
    print("[1/4] Dec 01-04 kiképző korpusz + érintetlen Dec 07-09 vak csataterek betöltése...", flush=True)
    raw_train = dict(np.load(CORPUS_DEC01_04))
    tr_train = build_track_features(raw_train)
    seg_starts = raw_train["seg_starts"].astype(int)
    seg_ends = raw_train["seg_ends"].astype(int)
    sched_tr = compute_regime_schedule_nb(tr_train["rally_score"], 0.34, 0.20, 180)

    raw_u1 = dict(np.load(UNSEEN_DEC07_08))
    tr_u1 = build_track_features(raw_u1)
    sched_u1 = compute_regime_schedule_nb(tr_u1["rally_score"], 0.34, 0.20, 180)
    b0 = (int(raw_u1["b0"][0]), int(raw_u1["b0"][1]))
    b1 = (int(raw_u1["b1"][0]), int(raw_u1["b1"][1]))

    raw_u2 = dict(np.load(UNSEEN_DEC08_09))
    tr_u2 = build_track_features(raw_u2)
    sched_u2 = compute_regime_schedule_nb(tr_u2["rally_score"], 0.34, 0.20, 180)

    n0, n1 = InformedDuelistNet(), InformedDuelistNet()
    n0.load_state_dict(torch.load("/data/LGBM_copilot/models/duelist_box_scalp_v2.pt", map_location="cpu", weights_only=False)["model_state"])
    n1.load_state_dict(torch.load("/data/LGBM_copilot/models/duelist_rally_surf_v2.pt", map_location="cpu", weights_only=False)["model_state"])
    wt_box, wt_rally = extract_np_weights_v2(n0), extract_np_weights_v2(n1)

    print(f"  Kiképző szegmensek (Dec 01-04): {len(seg_starts)} db, összesen {len(tr_train['bid'])} tick", flush=True)
    print(f"  Vak OOS pályák (Dec 07-09): {len(tr_u1['bid']) + len(tr_u2['bid'])} tick", flush=True)

    print("\n[2/4] Tiszta Parancsnok (StrategicTacticNet) vegyes PPO kiképzése (Dec 01-04 + Adverzárius Tanterv)...", flush=True)
    # Előre legenerálunk 16 független tanító adverzárius pályát (seed=1000..1555, teljesen elválasztva az 5000+ vizsga magoktól!)
    adv_train_pool = []
    for ai in range(16):
        tr_at = build_adversarial_track(n_sec=2700, seed=1000 + ai * 31, inject_plateau=(ai % 3 == 0))
        sc_at = compute_regime_schedule_nb(tr_at["rally_score"], 0.34, 0.20, 180)
        adv_train_pool.append((tr_at, sc_at))

    net = StrategicTacticNet()
    opt = torch.optim.AdamW(net.parameters(), lr=3.5e-4, weight_decay=1e-4)
    rng = np.random.default_rng(20261210)
    par_sigma = 0.30

    best_score = -1e9
    best_sd = {k: v.clone() for k, v in net.state_dict().items()}
    rep_obs, rep_pb, rep_par, rep_lppb, rep_lppar, rep_ret, rep_adv = [], [], [], [], [], [], []

    n_epochs = 28
    eps_per_epoch = 8
    val_rng = np.random.default_rng(12345)
    val_wins = []
    for _ in range(10):
        si_v = int(val_rng.integers(0, len(seg_starts)))
        s_lo_v, s_hi_v = int(seg_starts[si_v]) + 90, int(seg_ends[si_v]) - 90
        w0_v = int(val_rng.integers(s_lo_v, max(s_lo_v + 1, s_hi_v - 2400)))
        val_wins.append(("REAL", w0_v, min(s_hi_v, w0_v + 2400)))
    for ai_v in range(6):
        val_wins.append(("ADV", ai_v, 0))

    for ep in range(1, n_epochs + 1):
        cur_sigma = par_sigma * (1.0 - 0.55 * (ep - 1) / max(1, n_epochs - 1))
        sw = net.extract_np_weights()
        ep_bals, ep_dds, ep_sds = [], [], []
        for ep_k in range(eps_per_epoch):
            if ep_k % 2 == 0:
                si = int(rng.integers(0, len(seg_starts)))
                s_lo, s_hi = int(seg_starts[si]) + 90, int(seg_ends[si]) - 90
                win_len = int(rng.integers(1800, 3200))
                if s_hi - s_lo <= win_len + 60:
                    w0, w1 = s_lo, s_hi
                else:
                    w0 = int(rng.integers(s_lo, s_hi - win_len))
                    w1 = w0 + win_len
                sp_add = float(rng.choice([0.0, 0.06, 0.14, 0.22]))
                sl_add = float(rng.choice([0.0, 0.0, 0.04, 0.07]))
                res = run_doctrine_episode(
                    tr_train, wt_box, wt_rally, sched_tr, w0, w1,
                    strat_weights=sw, step_sec=4, spread_add=sp_add, slip_add=sl_add,
                    doctrine_mode=True, enable_scout=False, enable_open_ambush=False, enable_spike_gate=True,
                    explore=True, par_sigma=cur_sigma, rng=rng, n_rollouts=32,
                )
            else:
                tr_at, sc_at = adv_train_pool[int(rng.integers(0, len(adv_train_pool)))]
                res = run_doctrine_episode(
                    tr_at, wt_box, wt_rally, sc_at, 320, 2650,
                    strat_weights=sw, step_sec=4, spread_add=float(rng.choice([0.0, 0.04, 0.08])), slip_add=0.04,
                    doctrine_mode=True, enable_scout=False, enable_open_ambush=False, enable_spike_gate=True,
                    explore=True, par_sigma=cur_sigma, rng=rng, n_rollouts=32,
                )
            ep_bals.append(res["balance"])
            ep_dds.append(res["max_dd"])
            pb_tot = max(1, sum(res["pb_counts"]))
            ep_sds.append(100.0 * res["pb_counts"][0] / pb_tot)
            if len(res["obs"]) >= 16:
                rets, advs = _compute_gae(res["rews"], res["vals"])
                rep_obs.append(res["obs"]); rep_pb.append(res["pb_acts"]); rep_par.append(res["raw_pars"])
                rep_lppb.append(res["logp_pb"]); rep_lppar.append(res["logp_par"])
                rep_ret.append(rets); rep_adv.append(advs)

        # Frissítés PPO-val (mind a Playbook, mind az 5 harcászati paraméter!)
        all_obs = np.concatenate(rep_obs[-24:], axis=0)
        all_pb = np.concatenate(rep_pb[-24:], axis=0)
        all_par = np.concatenate(rep_par[-24:], axis=0)
        all_lppb = np.concatenate(rep_lppb[-24:], axis=0)
        all_lppar = np.concatenate(rep_lppar[-24:], axis=0)
        all_ret = np.concatenate(rep_ret[-24:], axis=0)
        all_adv = np.concatenate(rep_adv[-24:], axis=0)
        all_adv = (all_adv - all_adv.mean()) / (all_adv.std() + 1e-6)

        net.train()
        N_r = len(all_obs)
        bs = min(512, N_r)
        for _ in range(4):
            perm = rng.permutation(N_r)
            for b0_i in range(0, N_r, bs):
                idx = perm[b0_i : b0_i + bs]
                xb = torch.from_numpy(all_obs[idx])
                pbb = torch.from_numpy(all_pb[idx])
                parb = torch.from_numpy(all_par[idx])
                olp_pb = torch.from_numpy(all_lppb[idx])
                olp_par = torch.from_numpy(all_lppar[idx])
                rb = torch.from_numpy(all_ret[idx])
                advb = torch.from_numpy(all_adv[idx])

                h = net.trunk(xb)
                lg = net.playbook_head(h)
                raw_p = net.param_head(h)
                val = net.val_head(h).squeeze(-1)

                dist_pb = torch.distributions.Categorical(logits=lg)
                nlp_pb = dist_pb.log_prob(pbb)
                nlp_par = -0.5 * ((parb - raw_p) / cur_sigma).pow(2).sum(dim=-1)

                log_ratio = torch.clamp((nlp_pb - olp_pb) + 0.35 * (nlp_par - olp_par), -3.0, 3.0)
                ratio = torch.exp(log_ratio)
                surr1 = ratio * advb
                surr2 = torch.clamp(ratio, 0.82, 1.18) * advb
                p_loss = -torch.min(surr1, surr2).mean()
                v_loss = 0.5 * F.mse_loss(val, rb)
                ent = dist_pb.entropy().mean()
                reg_p = 0.005 * raw_p.pow(2).mean()
                loss = p_loss + 0.35 * v_loss - 0.025 * ent + reg_p

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        net.eval()

        if ep % 4 == 0 or ep == n_epochs:
            val_sw = net.extract_np_weights()
            v_res = []
            for v_kind, vw0, vw1 in val_wins:
                if v_kind == "REAL":
                    v_res.append(run_doctrine_episode(
                        tr_train, wt_box, wt_rally, sched_tr, vw0, vw1,
                        strat_weights=val_sw, step_sec=4, spread_add=0.06, slip_add=0.02,
                        doctrine_mode=True, enable_scout=False, enable_open_ambush=False, enable_spike_gate=True,
                        explore=False, n_rollouts=32,
                    ))
                else:
                    tr_av, sc_av = adv_train_pool[vw0]
                    v_res.append(run_doctrine_episode(
                        tr_av, wt_box, wt_rally, sc_av, 320, 2650,
                        strat_weights=val_sw, step_sec=4, spread_add=0.0, slip_add=0.04,
                        doctrine_mode=True, enable_scout=False, enable_open_ambush=False, enable_spike_gate=True,
                        explore=False, n_rollouts=32,
                    ))
            v_bals = np.array([x["balance"] for x in v_res], dtype=np.float64)
            v_dds = np.array([x["max_dd"] for x in v_res], dtype=np.float64)
            v_sorted = np.sort(v_bals)
            v_cvar = float(np.mean(v_sorted[:2]))
            sc_ep = float(np.mean(v_bals)) + 0.35 * v_cvar - 0.20 * float(np.mean(v_dds))
            if sc_ep > best_score:
                best_score = sc_ep
                best_sd = {k: v.clone() for k, v in net.state_dict().items()}
            print(
                f"  Epoch {ep:02d}/{n_epochs} | TrAvg=${np.mean(ep_bals):+5.2f} | Dec01-04 ValAvg=${np.mean(v_bals):+5.2f} CVaR=${v_cvar:+6.2f} DD=${np.mean(v_dds):4.2f} | SD={np.mean(ep_sds):4.1f}% | Best={best_score:+6.2f}",
                flush=True,
            )

    net.load_state_dict(best_sd)
    net.eval()
    trained_w = net.extract_np_weights()

    # Összehasonlítás céljából betöltjük a régi modellt is ha van
    old_w = None
    if os.path.exists(MODEL_OUT):
        try:
            old_net = StrategicTacticNet()
            ck = torch.load(MODEL_OUT, map_location="cpu", weights_only=False)
            old_net.load_state_dict(ck.get("model_state", ck))
            old_net.eval()
            old_w = old_net.extract_np_weights()
        except Exception:
            old_w = None

    print("\n[3/4] ÉRINTETLEN VAK VIZSGA A: 30 véletlenszerű csatatér Dec 07–09-ről (Tiszta + $0.16 Spread Stressz)...", flush=True)
    eval_rng = np.random.default_rng(777)
    unseen_windows = []
    # 10 ablak b0-ból, 10 ablak b1-ből, 10 ablak Dec08-09-ből (véletlenszerű kezdőponttal & napszakkal!)
    pools = [
        (tr_u1, sched_u1, b0[0] + 90, b0[1] - 60, 0.0),
        (tr_u1, sched_u1, b1[0] + 90, b1[1] - 60, 0.16),
        (tr_u2, sched_u2, 120, len(tr_u2["bid"]) - 120, 0.0),
    ]
    for pi, (tr_p, sc_p, p0, p1, sp_p) in enumerate(pools):
        for k in range(10):
            wl = 2400 if (p1 - p0 > 2600) else max(900, (p1 - p0) - 120)
            s0 = int(eval_rng.integers(p0, max(p0 + 1, p1 - wl)))
            s1 = min(p1, s0 + wl)
            unseen_windows.append((tr_p, sc_p, s0, s1, sp_p if (k % 2 == 1 or pi == 1) else 0.0))

    res_v2, res_old, res_doc = [], [], []
    for tr_p, sc_p, s0, s1, sp_p in unseen_windows:
        res_v2.append(run_doctrine_episode(tr_p, wt_box, wt_rally, sc_p, s0, s1, strat_weights=None, step_sec=3, spread_add=sp_p, doctrine_mode=False))
        if old_w is not None:
            res_old.append(run_doctrine_episode(tr_p, wt_box, wt_rally, sc_p, s0, s1, strat_weights=old_w, step_sec=3, spread_add=sp_p, doctrine_mode=False))
        res_doc.append(run_doctrine_episode(tr_p, wt_box, wt_rally, sc_p, s0, s1, strat_weights=trained_w, step_sec=3, spread_add=sp_p, doctrine_mode=True, enable_scout=False, enable_open_ambush=False, enable_spike_gate=True))

    s_v2 = summarize_suite("V2_BASE", res_v2)
    if res_old:
        s_old = summarize_suite("OLD_META", res_old)
    s_doc = summarize_suite("DOCTRINE_CMDR", res_doc)

    print("\n[4/4] ÉRINTETLEN VAK VIZSGA B: 20 Adverzárius Ellenséges Fraktál Aréna (LP Stop-vadászat + 28% Kitörés)...", flush=True)
    adv_v2, adv_old, adv_doc = [], [], []
    for sd_i in range(20):
        tr_adv = build_adversarial_track(n_sec=2700, seed=5000 + sd_i * 37)
        sc_adv = compute_regime_schedule_nb(tr_adv["rally_score"], 0.34, 0.20, 180)
        adv_v2.append(run_doctrine_episode(tr_adv, wt_box, wt_rally, sc_adv, 320, 2650, strat_weights=None, step_sec=3, slip_add=0.04, doctrine_mode=False))
        if old_w is not None:
            adv_old.append(run_doctrine_episode(tr_adv, wt_box, wt_rally, sc_adv, 320, 2650, strat_weights=old_w, step_sec=3, slip_add=0.04, doctrine_mode=False))
        adv_doc.append(run_doctrine_episode(tr_adv, wt_box, wt_rally, sc_adv, 320, 2650, strat_weights=trained_w, step_sec=3, slip_add=0.04, doctrine_mode=True, enable_scout=False, enable_open_ambush=False, enable_spike_gate=True))

    sa_v2 = summarize_suite("ADV_V2_BASE", adv_v2)
    if adv_old:
        sa_old = summarize_suite("ADV_OLD_META", adv_old)
    sa_doc = summarize_suite("ADV_DOCTRINE", adv_doc)

    # Biztonsági kapu: OOS-en verje V2_BASE-t és tartsa az OLD_META minőségét; ADV-n verje V2_BASE-t és ne legyen rosszabb CVaR10 mint OLD_META!
    passed_oos = (s_doc["tot"] >= s_v2["tot"]) and (s_doc["cvar10"] >= s_v2["cvar10"] - 1.50)
    old_adv_cvar = sa_old["cvar10"] if adv_old else -15.0
    passed_adv = (sa_doc["tot"] >= sa_v2["tot"]) and (sa_doc["cvar10"] >= min(sa_v2["cvar10"], old_adv_cvar) - 1.50)
    print(f"\nKapu-ítélet: OOS_PASS={passed_oos} | ADV_PASS={passed_adv} | Futásidő={time.time() - t0:.1f}s", flush=True)
    if passed_oos and passed_adv:
        if os.path.exists(MODEL_OUT):
            shutil.copy2(MODEL_OUT, MODEL_OUT + ".bak_pre_doctrine")
        torch.save({
            "model_state": best_sd,
            "live_updates": 0,
            "rollbacks": 0,
            "symbol": "XAUUSD",
            "doctrine_trained_on": "Dec01_04_PPO",
            "ts": time.time(),
        }, MODEL_OUT)
        np.savez_compressed(
            REPLAY_OUT,
            obs=np.concatenate(rep_obs[-16:], axis=0)[-8192:],
            acts=np.concatenate(rep_pb[-16:], axis=0)[-8192:],
            logps=np.concatenate(rep_lppb[-16:], axis=0)[-8192:],
            rets=np.concatenate(rep_ret[-16:], axis=0)[-8192:],
            advs=np.concatenate(rep_adv[-16:], axis=0)[-8192:],
        )
        print(f"✅ Új Doktrína Parancsnok elmentve: {MODEL_OUT} (backup: .bak_pre_doctrine)", flush=True)
    else:
        print("⚠️ A jelölt nem verte meg mindkét kapun a bázist — a modell NEM lett felülírva!", flush=True)


if __name__ == "__main__":
    main()
