#!/usr/bin/env python3
"""
train_strategic_meta_pretrain.py — 5-paraméteres StrategicMetaBrain előtanítás + DEFCON 1-2-3 A/B Vizsga

Valós Dec 08-09 (`real_xauusd_tracks_dec08_09.npz`) pályán összegyűjti a 29-dim harctéri állapotokat,
megtanítja a `StrategicTacticNet` Playbook + 5 stratégiai paraméter + Critic fejeit, elmenti
`/data/LGBM_copilot/models/meta_strategic_xauusd.pt`-be, majd lefuttatja a vak BLIND Dec 07-08 +
$12-$90 hullám A/B vizsgát DEFCON 1-2-3 védekezéssel.
"""
import math
import os
import sys
import time
import warnings
import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")
sys.path.insert(0, "/data/LGBM_copilot/src")

from duelist_real_gym import (
    InformedDuelistNet,
    build_track_features,
    compute_regime_schedule_nb,
    _signal_dir_from_mkt,
    extract_np_weights_v2,
    mlp_infer_v2_nb,
    COMM_PER_001,
)
from meta_nn_controller import (
    PLAYBOOK_NAMES,
    STRAT_OBS_DIM,
    StrategicTacticNet,
    build_strategic_obs,
    strategic_forward_np,
)
from mtf_drift_mcts import MCTSTacticalSimulator

TRAIN_NPZ = "/data/LGBM_copilot/data/real_xauusd_tracks_dec08_09.npz"
BLIND_NPZ = "/data/LGBM_copilot/data/real_xauusd_blind_dec07_08.npz"
MODEL_OUT = "/data/LGBM_copilot/models/meta_strategic_xauusd.pt"
REPLAY_OUT = "/data/LGBM_copilot/state/meta_strategic_replay_xauusd.npz"


def collect_teacher_dataset(tr: dict, wt_box, wt_rally, sched: np.ndarray, step_sec: int = 3):
    """Valós pályán futtatja az egyesített V2 + MCTS DEFCON tanító pályát és naplózza a (obs29, target_pb, target_params, target_val) adatokat."""
    bid = tr["bid"]
    ask = tr["ask"]
    atr_arr = tr["atr_m1"]
    mkt = tr["mkt"]
    rs_arr = tr["rally_score"]
    N = len(bid)

    obs_list, pb_list, par_list, ret_list = [], [], [], []
    positions = []
    balance = 0.0
    basket_peak = 0.0
    cooldown = 0
    reg = 0

    for t in range(60, N - 60, step_sec):
        b = float(bid[t]); a = float(ask[t]); mid = 0.5 * (b + a)
        atr_px = max(0.55, float(atr_arr[t]))
        m_row = mkt[t]

        n_b = sum(1 for p in positions if p["side"] == 1)
        n_s = len(positions) - n_b
        buy_pl = sum((b - p["entry"] - COMM_PER_001) for p in positions if p["side"] == 1)
        sell_pl = sum((p["entry"] - a - COMM_PER_001) for p in positions if p["side"] == -1)
        tot_pl = buy_pl + sell_pl
        n_tot = len(positions)
        if n_tot == 0:
            basket_peak = 0.0
        elif tot_pl > basket_peak:
            basket_peak = tot_pl

        # Egyszerű egyéni trailing lock
        surv = []
        for p in positions:
            p["age"] += step_sec
            pnl_p = (b - p["entry"] - COMM_PER_001) if p["side"] == 1 else (p["entry"] - a - COMM_PER_001)
            if pnl_p > p["peak"]:
                p["peak"] = pnl_p
            if (p["peak"] >= 2.20 and pnl_p <= max(1.00, p["peak"] * 0.65)) or pnl_p <= -3.50:
                balance += pnl_p
            else:
                surv.append(p)
        positions = surv
        if len(positions) >= 1 and sum((b - p["entry"] - COMM_PER_001) if p["side"] == 1 else (p["entry"] - a - COMM_PER_001) for p in positions) <= -10.0:
            positions.clear(); basket_peak = 0.0

        n_b = sum(1 for p in positions if p["side"] == 1)
        n_s = len(positions) - n_b
        buy_pl = sum((b - p["entry"] - COMM_PER_001) for p in positions if p["side"] == 1)
        sell_pl = sum((p["entry"] - a - COMM_PER_001) for p in positions if p["side"] == -1)
        tot_pl = buy_pl + sell_pl
        n_tot = len(positions)

        reg = int(sched[t])
        smc_comp = 0.45 * m_row[4] + 0.30 * m_row[5] + 0.25 * m_row[3]
        tcn_comp = 0.55 * m_row[8] + 0.25 * m_row[9] + 0.20 * m_row[10]
        flow_comp = 0.50 * m_row[12] + 0.25 * m_row[13] + 0.25 * m_row[15]
        comp_score = 0.30 * smc_comp + 0.28 * tcn_comp + 0.22 * flow_comp + 0.20 * m_row[11]
        sig_dir = int(_signal_dir_from_mkt(m_row, reg))
        rs_t = float(rs_arr[t])
        all_aligned = bool(
            sig_dir != 0 and comp_score * sig_dir >= 0.32
            and (reg == 1 or rs_t >= 0.22)
            and (m_row[11] * sig_dir >= 0.38)
            and (m_row[12] * sig_dir >= 0.05 or m_row[13] * sig_dir >= 0.08)
        )
        eff_reg = 1 if (all_aligned and abs(comp_score) >= 0.42 and rs_t >= 0.22) else reg

        # Jövőbeli 180s hullám-irányú hozam kizárólag tanítási célpontként (runtime sosem látja!)
        fwd_b = float(bid[min(N - 1, t + 180)])
        fwd_a = float(ask[min(N - 1, t + 180)])
        fwd_move = (fwd_b - a) if sig_dir >= 0 else (b - fwd_a)

        # Optimális hadműveleti Playbook + 5 stratégiai paraméter tanítási címke
        if m_row[22] > 0.60 or (sig_dir == 0 and n_tot == 0 and abs(comp_score) < 0.14):
            pb_t = 0  # STAND_DOWN
            par_t = [1.0, 0.0, 0.0, 1.00, 0.35]
        elif n_tot > 0 and basket_peak >= 4.20 and tot_pl <= basket_peak * 0.60:
            pb_t = 4  # HARVEST_KEEP_CTR
            par_t = [1.5, 2.0, 0.0, 1.15, 0.30]
        elif (eff_reg == 1 or (all_aligned and rs_t >= 0.22)) and fwd_move >= 1.80:
            pb_t = 3  # TREND_PRESS_TRAP
            par_t = [3.5, 1.5, 1.0, 1.35, 0.85]
        elif sig_dir != 0 and (abs(comp_score) >= 0.26 or fwd_move >= 0.60):
            pb_t = 2  # TREND_SURF_SINGLE
            par_t = [2.2, 1.0, 1.0, 1.15, 0.65]
        else:
            pb_t = 1  # RANGE_SCALP_TRAP
            par_t = [1.5, 1.2, 1.0, 0.90, 0.42]

        obs29 = build_strategic_obs(m_row, sig_dir, n_b, n_s, tot_pl, basket_peak, 1 if n_tot > 0 else 0)
        obs_list.append(obs29)
        pb_list.append(pb_t)
        par_list.append(par_t)
        ret_list.append(float(np.tanh(fwd_move / 3.5)))

        # V2 állapotléptetés
        if cooldown > 0:
            cooldown -= 1
        elif sig_dir != 0 and n_tot < 3 and abs(comp_score) >= 0.28:
            if not any(abs(mid - p["entry"]) < 1.25 for p in positions if p["side"] == sig_dir):
                positions.append({"side": sig_dir, "entry": a if sig_dir == 1 else b, "peak": -COMM_PER_001, "age": 0})
                cooldown = 6

    return (
        np.array(obs_list, dtype=np.float32),
        np.array(pb_list, dtype=np.int64),
        np.array(par_list, dtype=np.float32),
        np.array(ret_list, dtype=np.float32),
    )


def run_defcon_ab_episode(
    tr: dict,
    wt_box,
    wt_rally,
    sched: np.ndarray,
    start_idx: int,
    end_idx: int,
    strat_weights: dict = None,
    step_sec: int = 3,
    spread_add: float = 0.0,
    enable_defcon: bool = True,
):
    bid = tr["bid"]
    ask = tr["ask"] + spread_add
    atr_arr = tr["atr_m1"]
    mkt = tr["mkt"]
    r15 = tr["r15"]

    positions = []  # {"side", "entry", "peak", "sl", "age", "is_ctr"}
    same_pends = [] # [{"side", "px", "age"}]
    ctr_pends = []  # [{"side", "px", "kind", "age"}]

    balance = 0.0; max_eq = 0.0; max_dd = 0.0; basket_peak = 0.0
    sl_resets = 0; n_trades = 0; n_wins = 0; gross_win = 0.0; gross_loss = 0.0
    press_count = 0; ctr_fills = 0; defcon2_events = 0; defcon3_events = 0
    cooldown = 0

    if enable_defcon:
        MCTSTacticalSimulator.warmup()

    for t in range(start_idx, end_idx, step_sec):
        b = float(bid[t]); a = float(ask[t]); mid = 0.5 * (b + a)
        atr_px = max(0.55, float(atr_arr[t]))
        m_row = mkt[t]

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
                    kept_ctr.append(cp)
        ctr_pends = kept_ctr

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
            ctr_stop = p["is_ctr"] and pnl_p <= -1.60
            if hit_sl or ctr_stop or ctr_tp:
                ex = p["sl"] if hit_sl else (b if p["side"] == 1 else a)
                pnl_c = (ex - p["entry"] - COMM_PER_001) if p["side"] == 1 else (p["entry"] - ex - COMM_PER_001)
                balance += pnl_c; n_trades += 1
                if pnl_c >= 0: n_wins += 1; gross_win += pnl_c
                else: gross_loss += pnl_c
            else:
                surv.append(p)
        positions = surv

        n_b = sum(1 for p in positions if p["side"] == 1)
        n_s = len(positions) - n_b
        buy_pl = sum((b - p["entry"] - COMM_PER_001) for p in positions if p["side"] == 1)
        sell_pl = sum((p["entry"] - a - COMM_PER_001) for p in positions if p["side"] == -1)
        tot_pl = buy_pl + sell_pl
        n_tot = len(positions)
        if n_tot > 0 and tot_pl > basket_peak: basket_peak = tot_pl
        elif n_tot == 0: basket_peak = 0.0

        if n_tot >= 1 and tot_pl <= -10.0:
            for p in positions:
                pnl_c = (b - p["entry"] - COMM_PER_001) if p["side"] == 1 else (p["entry"] - a - COMM_PER_001)
                balance += pnl_c; n_trades += 1
                if pnl_c >= 0: n_wins += 1; gross_win += pnl_c
                else: gross_loss += pnl_c
            positions.clear(); same_pends.clear(); ctr_pends.clear()
            basket_peak = 0.0; sl_resets += 1; cooldown = 12
            continue

        if cooldown > 0:
            cooldown -= 1

        active_reg = int(sched[t])
        smc_comp = 0.45 * m_row[4] + 0.30 * m_row[5] + 0.25 * m_row[3]
        tcn_comp = 0.55 * m_row[8] + 0.25 * m_row[9] + 0.20 * m_row[10]
        flow_comp = 0.50 * m_row[12] + 0.25 * m_row[13] + 0.25 * m_row[15]
        comp_score = 0.30 * smc_comp + 0.28 * tcn_comp + 0.22 * flow_comp + 0.20 * m_row[11]
        sig_dir = int(_signal_dir_from_mkt(m_row, active_reg))
        rs_t = float(tr["rally_score"][t])
        all_aligned = bool(
            sig_dir != 0 and comp_score * sig_dir >= 0.32
            and (active_reg == 1 or rs_t >= 0.22)
            and (m_row[11] * sig_dir >= 0.38)
            and (m_row[12] * sig_dir >= 0.05 or m_row[13] * sig_dir >= 0.08)
        )
        eff_reg = 1 if (enable_defcon and all_aligned and abs(comp_score) >= 0.42 and rs_t >= 0.22) else active_reg

        # Tanított Meta-NN lekérdezése ha be van kapcsolva
        pb_id = 1; tl_val = 2.0; trap_tgt = 1.0; same_tgt = 1.0; sens_m = 1.15; pat = 0.60
        if enable_defcon and strat_weights is not None:
            obs29 = build_strategic_obs(m_row, sig_dir, n_b, n_s, tot_pl, basket_peak, len(ctr_pends))
            lg, pars, _ = strategic_forward_np(obs29, strat_weights)
            mask = np.ones(5, dtype=np.float64)
            if m_row[22] > 0.60: mask[1:] = 0.0
            elif (n_tot > 0) or (sig_dir != 0 and abs(comp_score) >= 0.22): mask[0] = 0.0
            if n_tot == 0: mask[4] = 0.0
            if sig_dir == 0 and n_tot == 0: mask[2] = 0.0; mask[3] = 0.0
            if tot_pl < 0.40 and basket_peak < 1.00: mask[4] = 0.0
            if mask.sum() <= 0: mask[0] = 1.0
            pb_id = int(np.argmax(np.where(mask > 0, lg, -1e9)))
            tl_val, trap_tgt, same_tgt, sens_m, pat = [float(x) for x in pars]
            if pb_id == 3 and eff_reg == 0 and all_aligned and rs_t >= 0.22:
                eff_reg = 1

        worst_loss = 0.0; worst_idx = -1; worst_side = 0; worst_age = 0
        for idx_p, p in enumerate(positions):
            plp = (b - p["entry"] - COMM_PER_001) if p["side"] == 1 else (p["entry"] - a - COMM_PER_001)
            if plp < worst_loss:
                worst_loss = plp; worst_idx = idx_p; worst_side = p["side"]; worst_age = p["age"]

        obs = np.zeros(30, dtype=np.float64)
        obs[:23] = m_row
        obs[23] = n_b / 4.0; obs[24] = n_s / 4.0; obs[25] = (n_b - n_s) / 4.0
        obs[26] = math.tanh(tot_pl / 5.0); obs[27] = math.tanh(worst_loss / 5.0)
        obs[28] = math.tanh(basket_peak / 5.0); obs[29] = float(sig_dir if same_pends else 0)

        wt = wt_rally if eff_reg == 1 else wt_box
        probs, _ = mlp_infer_v2_nb(obs, *wt)
        mprobs = probs.copy()

        step_min = max(0.95 if (enable_defcon and all_aligned) else 1.10, min(2.40, (0.55 if (enable_defcon and all_aligned) else 0.70) * atr_px))
        same_near = 1 if (sig_dir != 0 and any(abs(mid - p["entry"]) < step_min for p in positions if p["side"] == sig_dir)) else 0
        n_tr = n_b if sig_dir > 0 else (n_s if sig_dir < 0 else n_tot)
        tr_pl = buy_pl if sig_dir > 0 else (sell_pl if sig_dir < 0 else tot_pl)

        # DEFCON MCTS terv előbb, mert felülírhatja az ék-támadást ha megakadt!
        plan = None
        if enable_defcon and n_tot > 0:
            plan = MCTSTacticalSimulator.plan_tactical_execution(
                playbook_id=pb_id, target_lots=tl_val, trap_target=trap_tgt, trail_patience=pat,
                bid=b, ask=a, sig_dir=sig_dir, comp_score=float(comp_score), flow_score=float(flow_comp),
                mtf_strength=abs(float(m_row[11])), sigma=max(0.08, abs(float(r15[t])) * 0.25 + atr_px * 0.20),
                atr_m1=atr_px, symbol="XAUUSD", lot_unit=0.01,
                buy_lots=n_b * 0.01, sell_lots=n_s * 0.01, buy_pl=buy_pl, sell_pl=sell_pl,
                tot_pl=tot_pl, peak_pl=basket_peak, n_trend=n_tr, n_counter=(n_tot - n_tr),
                same_near=same_near, has_trend_pend=1 if same_pends else 0, n_ctr_pends=len(ctr_pends),
                same_pend_target=same_tgt if tr_pl >= -0.35 else 0.0, sens_dist_mult=sens_m,
                max_pend_slots=4, n_same_pends=len(same_pends), n_rollouts=64,
                rally_score=rs_t, worst_bad_age_sec=float(worst_age),
            )
            if plan["cancel_same_pends"] and same_pends:
                same_pends.clear()
            if plan["defcon"] == 2:
                defcon2_events += 1
            elif plan["defcon"] == 3 and plan["evacuate_bad_side"] != 0:
                defcon3_events += 1

        if n_tot >= 6 or len(same_pends) > 0 or cooldown > 0 or sig_dir == 0 or (plan and plan["defcon"] >= 2):
            mprobs[1] = 0.0
        if n_tot >= 6 or cooldown > 0 or sig_dir == 0 or same_near == 1 or (plan and plan["defcon"] >= 2):
            mprobs[2] = 0.0
        wave_ok = (n_tot > 0) and (
            (tot_pl >= 1.00 and (eff_reg == 1 or (enable_defcon and all_aligned)))
            or (tot_pl <= -2.00 and abs(float(r15[t])) >= 0.25 and not enable_defcon)
            or (eff_reg == 0 and tot_pl >= 0.80 and n_tot < 4)
        )
        if (not wave_ok) or n_tot >= 6 or cooldown > 0 or sig_dir == 0 or same_near == 1 or (plan and plan["defcon"] >= 2):
            mprobs[3] = 0.0

        with_tr_w = (worst_side != 0) and (worst_side * m_row[11] >= 0.45 and worst_side * m_row[12] >= -0.10)
        stale_bag = (worst_age >= 240) and (worst_loss <= -2.40) and (not with_tr_w)
        cut_lim = -5.80 if (eff_reg == 1 and with_tr_w) else -3.40
        if worst_idx < 0 or worst_age < 45 or ((worst_loss > cut_lim) and (not stale_bag)):
            mprobs[4] = 0.0
        harv_min = 4.50 if (enable_defcon and eff_reg == 1 and all_aligned) else (3.20 if eff_reg == 1 else 1.60)
        if n_tot == 0 or tot_pl < harv_min:
            mprobs[5] = 0.0

        s_mp = float(np.sum(mprobs))
        if s_mp <= 1e-9:
            mprobs[:] = 0.0; mprobs[0] = 1.0
        else:
            mprobs /= s_mp

        enter_mass = float(mprobs[1] + mprobs[2])
        if plan and plan["defcon"] == 3 and plan["evacuate_bad_side"] != 0 and n_tot > 0 and cooldown == 0:
            # DEFCON 3 azonnali szárny-evakuálás
            bad_s = plan["evacuate_bad_side"]
            cands = [i for i, p in enumerate(positions) if p["side"] == bad_s]
            if cands:
                wi = min(cands, key=lambda i: (b - positions[i]["entry"]) if positions[i]["side"] == 1 else (positions[i]["entry"] - a))
                pw = positions.pop(wi)
                t_exec = min(end_idx - 1, t + 1)
                pnl_c = (float(bid[t_exec]) - pw["entry"] - COMM_PER_001) if pw["side"] == 1 else (pw["entry"] - float(ask[t_exec]) - COMM_PER_001)
                balance += pnl_c; n_trades += 1
                if pnl_c >= 0: n_wins += 1; gross_win += pnl_c
                else: gross_loss += pnl_c
                cooldown = 3
        else:
            if n_tot >= 1 and mprobs[5] >= (0.24 if (enable_defcon and eff_reg == 1 and all_aligned) else 0.18) and tot_pl >= harv_min:
                act = 5
            elif worst_idx >= 0 and worst_age >= 45 and ((worst_loss <= cut_lim and mprobs[4] >= 0.12) or stale_bag or worst_loss <= -4.80):
                act = 4
            elif n_tot > 0 and wave_ok and same_near == 0 and sig_dir != 0 and (
                mprobs[3] >= 0.14 or (enable_defcon and eff_reg == 1 and all_aligned and n_tot < 3 and tr_pl >= 1.15 * max(1, n_tr) and mprobs[3] >= 0.025 and cooldown == 0)
            ):
                act = 3
            elif sig_dir != 0 and cooldown == 0 and n_tot < (4 if eff_reg == 0 else 5) and enter_mass >= 0.16:
                act = 2 if (mprobs[2] >= mprobs[1] * 0.85 and mprobs[2] > 0.0 and same_near == 0) else (1 if mprobs[1] > 0.0 else (2 if (mprobs[2] > 0.0 and same_near == 0) else 0))
            else:
                act = 0

            t_exec = min(end_idx - 1, t + 1)
            if act == 5 and n_tot >= 1:
                win_d = 1 if (n_b > n_s and buy_pl > 0) else (-1 if (n_s > n_b and sell_pl > 0) else 0)
                for p in positions:
                    pnl_c = (float(bid[t_exec]) - p["entry"] - COMM_PER_001) if p["side"] == 1 else (p["entry"] - float(ask[t_exec]) - COMM_PER_001)
                    balance += pnl_c; n_trades += 1
                    if pnl_c >= 0: n_wins += 1; gross_win += pnl_c
                    else: gross_loss += pnl_c
                positions.clear(); same_pends.clear()
                if enable_defcon and win_d != 0:
                    ctr_pends = [cp for cp in ctr_pends if cp["side"] != win_d]
                else:
                    ctr_pends.clear()
                basket_peak = 0.0; cooldown = 3
            elif act == 4 and worst_idx >= 0:
                pw = positions.pop(worst_idx)
                pnl_c = (float(bid[t_exec]) - pw["entry"] - COMM_PER_001) if pw["side"] == 1 else (pw["entry"] - float(ask[t_exec]) - COMM_PER_001)
                balance += pnl_c; n_trades += 1
                if pnl_c >= 0: n_wins += 1; gross_win += pnl_c
                else: gross_loss += pnl_c
                cooldown = 3
            elif act in (2, 3) and sig_dir != 0 and same_near == 0:
                fill_px = float(ask[t_exec] if sig_dir == 1 else bid[t_exec])
                positions.append({"side": sig_dir, "entry": fill_px, "peak": -COMM_PER_001, "sl": 0.0, "age": 0, "is_ctr": False})
                if len(positions) > 1: press_count += 1
                cooldown = 4
            elif act == 1 and sig_dir != 0 and len(same_pends) == 0:
                dist = max(0.85, min(2.40, 0.75 * atr_px))
                same_pends.append({"side": sig_dir, "px": (b - dist) if sig_dir == 1 else (a + dist), "age": 0})
                cooldown = 3

        # Kétoldali védelem & DEFCON 2 hedge STOP kihelyezés
        if enable_defcon and plan is not None and len(positions) > 0:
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
                    if sig_dir != 0 and not plan["cancel_same_pends"] and len(same_pends) == 0 and len(positions) < 3:
                        same_pends.append({"side": sig_dir, "px": spx, "age": 0})

        eq = balance + sum((b - p["entry"] - COMM_PER_001) if p["side"] == 1 else (p["entry"] - a - COMM_PER_001) for p in positions)
        if eq > max_eq: max_eq = eq
        dd = max_eq - eq
        if dd > max_dd: max_dd = dd

    fb, fa = float(bid[end_idx - 1]), float(ask[end_idx - 1])
    for p in positions:
        pnl_c = (fb - p["entry"] - COMM_PER_001) if p["side"] == 1 else (p["entry"] - fa - COMM_PER_001)
        balance += pnl_c; n_trades += 1
        if pnl_c >= 0: n_wins += 1; gross_win += pnl_c
        else: gross_loss += pnl_c

    return {
        "balance": round(balance, 2), "max_dd": round(max_dd, 2),
        "n_trades": n_trades, "wr": round(100.0 * n_wins / max(1, n_trades), 1),
        "pf": round(gross_win / max(0.01, -gross_loss), 2),
        "sl_resets": sl_resets, "press": press_count, "ctr_fills": ctr_fills,
        "def2": defcon2_events, "def3": defcon3_events,
    }


def main():
    t0 = time.time()
    print("[1/3] Valós pályák & V2 hálók betöltése...", flush=True)
    tr_train = build_track_features(dict(np.load(TRAIN_NPZ)))
    raw_blind = dict(np.load(BLIND_NPZ))
    tr_blind = build_track_features(raw_blind)
    b0 = (int(raw_blind["b0"][0]), int(raw_blind["b0"][1]))
    b1 = (int(raw_blind["b1"][0]), int(raw_blind["b1"][1]))

    sched_tr = compute_regime_schedule_nb(tr_train["rally_score"], 0.34, 0.20, 180)
    sched_bl = compute_regime_schedule_nb(tr_blind["rally_score"], 0.34, 0.20, 180)

    n0, n1 = InformedDuelistNet(), InformedDuelistNet()
    n0.load_state_dict(torch.load("/data/LGBM_copilot/models/duelist_box_scalp_v2.pt", map_location="cpu", weights_only=False)["model_state"])
    n1.load_state_dict(torch.load("/data/LGBM_copilot/models/duelist_rally_surf_v2.pt", map_location="cpu", weights_only=False)["model_state"])
    wt_box, wt_rally = extract_np_weights_v2(n0), extract_np_weights_v2(n1)

    print("[2/3] 5-paraméteres StrategicMetaBrain előtanítása valós Dec 08-09 pályán...", flush=True)
    obs_x, pb_y, par_y, ret_y = collect_teacher_dataset(tr_train, wt_box, wt_rally, sched_tr, step_sec=3)
    counts = {PLAYBOOK_NAMES[i]: int((pb_y == i).sum()) for i in range(5)}
    print(f"  Adathalmaz: {len(obs_x)} minta | Eloszlás: {counts}", flush=True)

    # Osztály-kiegyensúlyozott súlyok, hogy ne nyomja el a kisebb osztályokat (TREND_PRESS_TRAP / HARVEST)
    cls_w = np.ones(5, dtype=np.float32)
    for i in range(5):
        c = max(10, int((pb_y == i).sum()))
        cls_w[i] = min(4.0, len(obs_x) / (5.0 * c))
    cls_w_t = torch.from_numpy(cls_w)

    net = StrategicTacticNet()
    opt = torch.optim.Adam(net.parameters(), lr=1.2e-3, weight_decay=1e-5)
    xb = torch.from_numpy(obs_x); yb_pb = torch.from_numpy(pb_y)
    yb_par = torch.from_numpy(par_y); yb_ret = torch.from_numpy(ret_y)

    net.train()
    for ep in range(1, 36):
        perm = torch.randperm(len(xb))
        tot_l = 0.0
        for i in range(0, len(xb), 512):
            idx = perm[i : i + 512]
            lg, pars, val = net(xb[idx])
            l_ce = F.cross_entropy(lg, yb_pb[idx], weight=cls_w_t)
            l_par = F.smooth_l1_loss(pars, yb_par[idx])
            l_val = F.mse_loss(val, yb_ret[idx])
            loss = l_ce + 0.65 * l_par + 0.40 * l_val
            opt.zero_grad(); loss.backward(); opt.step()
            tot_l += float(loss.item())
        if ep in (1, 15, 35):
            with torch.no_grad():
                acc = float((net(xb)[0].argmax(dim=-1) == yb_pb).float().mean().item()) * 100.0
            print(f"  Epoch {ep:02d}/35 | Loss={tot_l:.3f} | Playbook Acc={acc:.1f}%", flush=True)

    net.eval()
    torch.save({"model_state": net.state_dict(), "live_updates": 0, "rollbacks": 0, "symbol": "XAUUSD", "ts": time.time()}, MODEL_OUT)
    np.savez_compressed(
        REPLAY_OUT,
        obs=obs_x[-4096:],
        acts=pb_y[-4096:],
        logps=np.zeros(min(4096, len(obs_x)), dtype=np.float32),
        rets=ret_y[-4096:],
        advs=np.zeros(min(4096, len(obs_x)), dtype=np.float32),
    )
    sw = net.extract_np_weights()
    print(f"💾 Mentve harcedzett Meta-NN: {MODEL_OUT}", flush=True)

    print("\n[3/3] TELJES A/B VIZSGA: V2_BASE vs META_NN + DEFCON 1-2-3 MCTS:", flush=True)
    N_tr = len(tr_train["bid"])
    split_pt = max(15000, min(N_tr - 8000, int(np.searchsorted(tr_train["ts"], tr_train["ts"][0] + 35000))))
    cases = [
        ("TRAIN_NIGHT (Dec08)", tr_train, sched_tr, 60, split_pt, 0.0),
        ("TRAIN_RALLY (Dec09)", tr_train, sched_tr, split_pt, N_tr - 1, 0.0),
        ("BLIND_DEC07_EVE (clean)", tr_blind, sched_bl, b0[0] + 60, b0[1], 0.0),
        ("BLIND_DEC07_EVE (+$0.16)", tr_blind, sched_bl, b0[0] + 60, b0[1], 0.16),
        ("BLIND_DEC08_NIGHT (clean)", tr_blind, sched_bl, b1[0] + 60, b1[1], 0.0),
        ("BLIND_DEC08_NIGHT (+$0.16)", tr_blind, sched_bl, b1[0] + 60, b1[1], 0.16),
    ]
    for name, tr_d, sc, s0, s1, sp in cases:
        rb = run_defcon_ab_episode(tr_d, wt_box, wt_rally, sc, s0, s1, None, step_sec=3, spread_add=sp, enable_defcon=False)
        rh = run_defcon_ab_episode(tr_d, wt_box, wt_rally, sc, s0, s1, sw, step_sec=3, spread_add=sp, enable_defcon=True)
        print(f"[{name}]", flush=True)
        print(f"  V2_BASE     : Bal=${rb['balance']:+7.2f} | DD=${rb['max_dd']:5.2f} | T={rb['n_trades']:3d} WR={rb['wr']:4.1f}% PF={rb['pf']:4.2f} SL={rb['sl_resets']}", flush=True)
        print(f"  META_DEFCON : Bal=${rh['balance']:+7.2f} | DD=${rh['max_dd']:5.2f} | T={rh['n_trades']:3d} WR={rh['wr']:4.1f}% PF={rh['pf']:4.2f} Press={rh['press']:2d} Ctr={rh['ctr_fills']:2d} D2={rh['def2']:3d} D3={rh['def3']:2d} SL={rh['sl_resets']}", flush=True)

    from train_meta_mcts_strategic import find_big_waves
    for lbl, tr_d, sc, wlist in [("TRAIN_WAVES", tr_train, sched_tr, find_big_waves(tr_train, 12.0, 2400)), ("BLIND_WAVES", tr_blind, sched_bl, find_big_waves(tr_blind, 12.0, 2400))]:
        b_tot = h_tot = m_tot = 0.0
        for idx, (s0, s1, sp_u, wd) in enumerate(wlist):
            rb = run_defcon_ab_episode(tr_d, wt_box, wt_rally, sc, max(60, s0), s1, None, step_sec=3, enable_defcon=False)
            rh = run_defcon_ab_episode(tr_d, wt_box, wt_rally, sc, max(60, s0), s1, sw, step_sec=3, enable_defcon=True)
            b_tot += rb["balance"]; h_tot += rh["balance"]; m_tot += sp_u
            print(f"  [{lbl} #{idx+1:02d}] Move=${sp_u:5.2f}({'UP' if wd>0 else 'DN'}) | 50%=${0.5*sp_u:5.2f} | V2=${rb['balance']:+6.2f} | META_DEFCON=${rh['balance']:+6.2f} ({100*rh['balance']/sp_u:5.1f}%, Press={rh['press']}, Ctr={rh['ctr_fills']}, D2={rh['def2']}, D3={rh['def3']}, SL={rh['sl_resets']})", flush=True)
        print(f"  >> {lbl} ÖSSZESÍTÉS: Elmozdulás=${m_tot:.1f} (50%=${0.5*m_tot:.1f}) | V2=${b_tot:+.2f} ({100*b_tot/m_tot:.1f}%) | META_DEFCON=${h_tot:+.2f} ({100*h_tot/m_tot:.1f}%)", flush=True)

    print(f"✅ Kész ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
