#!/usr/bin/env python3
"""
train_meta_mcts_strategic.py — Stratégiai Meta-NN (Playbook) ➔ MCTS Végrehajtó PPO Tréning & Hullámbefogás Teszt

Valós 1s adatokon (`real_xauusd_tracks_dec08_09.npz`) tanítja a Meta-NN-t arra, hogy
mikor válasszon STAND_DOWN / RANGE_SCALP_TRAP / TREND_SURF_SINGLE / TREND_PRESS_TRAP / HARVEST_KEEP_CTR
játékmódot, amelyet közvetlenül az `_tactical_wave_mcts_kernel` hajt végre (piaci ráépítés,
ellenoldali LIMIT csapdák kihelyezése és megtartása aratásnál).

Érintetlen vak (Blind Walk-Forward) teszt: `real_xauusd_blind_dec07_08.npz` +
direkt $15-$40 kitörési hullám mérés (cél >= 50% hullám-befogás!).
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

from duelist_real_gym import build_track_features, _signal_dir_from_mkt, COMM_PER_001
from meta_nn_controller import (
    PLAYBOOK_NAMES,
    STRAT_ACT_DIM,
    STRAT_OBS_DIM,
    StrategicTacticNet,
    build_strategic_obs,
    strategic_forward_np,
)
from mtf_drift_mcts import MCTSTacticalSimulator, _tactical_wave_mcts_kernel

TRAIN_NPZ = "/data/LGBM_copilot/data/real_xauusd_tracks_dec08_09.npz"
BLIND_NPZ = "/data/LGBM_copilot/data/real_xauusd_blind_dec07_08.npz"
MODEL_OUT = "/data/LGBM_copilot/models/meta_strategic_xauusd.pt"
REPLAY_OUT = "/data/LGBM_copilot/state/meta_strategic_replay_xauusd.npz"


def run_meta_mcts_episode(
    tr: dict,
    weights: dict,
    start_idx: int,
    end_idx: int,
    step_sec: int = 5,
    greedy: bool = False,
    spread_add: float = 0.0,
    n_rollouts: int = 48,
    rng=None,
):
    if rng is None:
        rng = np.random.default_rng(42)

    ts = tr["ts"]
    bid = tr["bid"]
    ask = tr["ask"] + spread_add
    atr_arr = tr["atr_m1"]
    mkt = tr["mkt"]
    r15_arr = tr["r15"]

    positions = []  # {"side": +1/-1, "entry": px, "peak": -0.07}
    trend_pend = None
    ctr_pends = []  # [{"side": +1/-1, "px": px, "age": 0}]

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
    ctr_fills = 0
    press_count = 0
    early_harvest_count = 0

    obs_buf = []
    act_buf = []
    logp_buf = []
    rew_buf = []
    val_buf = []
    pb_counts = [0] * STRAT_ACT_DIM

    # Warmup JIT
    MCTSTacticalSimulator.warmup()

    for t in range(start_idx, end_idx, step_sec):
        b = float(bid[t])
        a = float(ask[t])
        spr = max(0.04, a - b)
        m_row = mkt[t]
        atr_px = max(0.55, float(atr_arr[t]))

        # Pending csapdák és trend-pullback telítődése köztes másodpercekben (szigorú kauzális)
        t_hi = min(end_idx - 1, t + step_sec - 1)
        sub_b = bid[t : t_hi + 1]
        sub_a = ask[t : t_hi + 1]
        lo_a = float(np.min(sub_a))
        hi_b = float(np.max(sub_b))

        if trend_pend is not None:
            ps = trend_pend["side"]
            ppx = trend_pend["px"]
            if (ps == 1 and lo_a <= ppx) or (ps == -1 and hi_b >= ppx):
                if len(positions) < 5:
                    positions.append({"side": ps, "entry": ppx, "peak": -COMM_PER_001, "sl": 0.0, "is_ctr": False})
                trend_pend = None
            else:
                trend_pend["age"] += step_sec
                if trend_pend["age"] > 360:
                    trend_pend = None

        kept_ctr = []
        for cp in ctr_pends:
            cs = cp["side"]
            cpx = cp["px"]
            if (cs == 1 and lo_a <= cpx) or (cs == -1 and hi_b >= cpx):
                if len(positions) < 5:
                    positions.append({"side": cs, "entry": cpx, "peak": -COMM_PER_001, "sl": 0.0, "is_ctr": True})
                    ctr_fills += 1
            else:
                cp["age"] += step_sec
                if cp["age"] <= 480:
                    kept_ctr.append(cp)
        ctr_pends = kept_ctr

        # Jegyenkénti profit-záró Trailing SL + korai csapda-stop (-$1.95 ha átüti)
        step_penalty = 0.0
        surviving = []
        lo_b = float(np.min(sub_b))
        hi_a = float(np.max(sub_a))
        for p in positions:
            pnl_p = (b - p["entry"] - COMM_PER_001) if p["side"] == 1 else (p["entry"] - a - COMM_PER_001)
            if pnl_p > p["peak"]:
                p["peak"] = pnl_p
            # Dinamikus profit-lock XAUUSD valós skálán ($1 elmozdulás = $1 / 0.01 lot!):
            # RANGE pozíciónál +$1.20-tól +$0.55 védelem; TREND-nél +$2.10->62%, +$4.50->78%
            if p["peak"] >= 4.50 and pnl_p >= 2.00:
                lock_usd = max(1.60, p["peak"] * 0.78)
                sl_px = min(b - 0.45, p["entry"] + lock_usd + COMM_PER_001) if p["side"] == 1 else max(a + 0.45, p["entry"] - lock_usd - COMM_PER_001)
                if p["sl"] == 0.0 or (p["side"] == 1 and sl_px > p["sl"]) or (p["side"] == -1 and sl_px < p["sl"]):
                    p["sl"] = sl_px
            elif p["peak"] >= 2.10 and pnl_p >= 1.15:
                lock_usd = max(1.05, p["peak"] * 0.62)
                sl_px = min(b - 0.45, p["entry"] + lock_usd + COMM_PER_001) if p["side"] == 1 else max(a + 0.45, p["entry"] - lock_usd - COMM_PER_001)
                if p["sl"] == 0.0 or (p["side"] == 1 and sl_px > p["sl"]) or (p["side"] == -1 and sl_px < p["sl"]):
                    p["sl"] = sl_px
            elif (not p.get("is_trend", True)) and p["peak"] >= 1.20 and pnl_p >= 0.65:
                sl_px = min(b - 0.35, p["entry"] + 0.55 + COMM_PER_001) if p["side"] == 1 else max(a + 0.35, p["entry"] - 0.55 - COMM_PER_001)
                if p["sl"] == 0.0 or (p["side"] == 1 and sl_px > p["sl"]) or (p["side"] == -1 and sl_px < p["sl"]):
                    p["sl"] = sl_px
            hit_sl = False
            if p["sl"] != 0.0:
                if (p["side"] == 1 and lo_b <= p["sl"]) or (p["side"] == -1 and hi_a >= p["sl"]):
                    hit_sl = True
            # Csapda vagy egyéni ellentrendű hard cut (csapda: -$1.95, sáv-pozíció: -$2.20, trend: -$3.40)
            hard_cut = pnl_p <= (-1.95 if p.get("is_ctr", False) else (-2.20 if not p.get("is_trend", True) else -3.40))
            if hit_sl or hard_cut:
                exit_px = p["sl"] if hit_sl else (b if p["side"] == 1 else a)
                pnl_c = (exit_px - p["entry"] - COMM_PER_001) if p["side"] == 1 else (p["entry"] - exit_px - COMM_PER_001)
                balance += pnl_c
                n_trades += 1
                if pnl_c >= 0:
                    n_wins += 1; gross_win += pnl_c
                else:
                    gross_loss += pnl_c
            else:
                surviving.append(p)
        positions = surviving

        # Kosár PnL & ARENA SL védelem (-$10.00 reset)
        n_b = sum(1 for p in positions if p["side"] == 1)
        n_s = len(positions) - n_b
        buy_pl = sum((b - p["entry"] - COMM_PER_001) for p in positions if p["side"] == 1)
        sell_pl = sum((p["entry"] - a - COMM_PER_001) for p in positions if p["side"] == -1)
        tot_pl = buy_pl + sell_pl
        if len(positions) == 0:
            basket_peak = 0.0
        elif tot_pl > basket_peak:
            basket_peak = tot_pl

        if tot_pl <= -10.0 and len(positions) > 0:
            balance += tot_pl
            for p in positions:
                pnl_c = (b - p["entry"] - COMM_PER_001) if p["side"] == 1 else (p["entry"] - a - COMM_PER_001)
                n_trades += 1
                if pnl_c >= 0:
                    n_wins += 1; gross_win += pnl_c
                else:
                    gross_loss += pnl_c
            positions.clear()
            trend_pend = None
            ctr_pends.clear()
            basket_peak = 0.0
            sl_resets += 1
            step_penalty -= 4.0
            n_b = n_s = 0
            buy_pl = sell_pl = tot_pl = 0.0

        # Irány és áramlás összhang
        smc_comp = 0.45 * m_row[4] + 0.30 * m_row[5] + 0.25 * m_row[3]
        tcn_comp = 0.55 * m_row[8] + 0.25 * m_row[9] + 0.20 * m_row[10]
        flow_comp = 0.50 * m_row[12] + 0.25 * m_row[13] + 0.25 * m_row[15]
        comp_score = 0.30 * smc_comp + 0.28 * tcn_comp + 0.22 * flow_comp + 0.20 * m_row[11]
        reg_hint = 1 if (abs(comp_score) >= 0.32 or m_row[20] >= 0.50) else 0
        sig_dir = int(_signal_dir_from_mkt(m_row, reg_hint))

        if sig_dir > 0:
            n_tr, n_ctr = n_b, n_s
            same_prices = [p["entry"] for p in positions if p["side"] == 1]
        elif sig_dir < 0:
            n_tr, n_ctr = n_s, n_b
            same_prices = [p["entry"] for p in positions if p["side"] == -1]
        else:
            n_tr, n_ctr = max(n_b, n_s), min(n_b, n_s)
            same_prices = []

        mid_px = 0.5 * (b + a)
        min_grid_step = max(1.25, min(2.20, 0.85 * atr_px))
        same_near = 1 if any(abs(mid_px - ep) < min_grid_step for ep in same_prices) else 0

        obs29 = build_strategic_obs(
            m_row, sig_dir, n_b, n_s, tot_pl, basket_peak, len(ctr_pends)
        )
        logits, params, val = strategic_forward_np(obs29, weights)

        # Strukturális maszk (STAND_DOWN csak valódi veszély / holt zaj esetén)
        mask = np.ones(STRAT_ACT_DIM, dtype=np.float64)
        if m_row[22] > 0.60:
            mask[1:] = 0.0
        elif (len(positions) > 0) or (sig_dir != 0 and abs(comp_score) >= 0.22):
            mask[0] = 0.0
        if len(positions) == 0:
            mask[4] = 0.0
        if sig_dir == 0 and len(positions) == 0:
            mask[2] = 0.0; mask[3] = 0.0
        if tot_pl < 0.40 and basket_peak < 1.00:
            mask[4] = 0.0
        if mask.sum() <= 0:
            mask[0] = 1.0

        mlg = np.where(mask > 0, logits, -1e9)
        ex = np.exp(mlg - np.max(mlg))
        probs = ex / np.maximum(1e-12, ex.sum())
        if greedy:
            pb_id = int(np.argmax(probs))
        else:
            pb_id = int(rng.choice(STRAT_ACT_DIM, p=probs))
        pb_counts[pb_id] += 1
        logp = float(math.log(max(1e-8, float(probs[pb_id]))))

        # Közvetlen kétoldali MCTS végrehajtás Meta-NN parancsára (5 stratégiai súly + érzékenységi távolság)!
        sigma_est = max(0.08, abs(float(r15_arr[t])) * 0.25 + atr_px * 0.22)
        sens_m = float(params[3])
        trail_pat = float(params[4])
        means, cvars, visits, elig = _tactical_wave_mcts_kernel(
            playbook_id=pb_id,
            target_lots_u=float(params[0]),
            trap_target=float(params[1]),
            trail_patience=trail_pat,
            sig_dir=sig_dir,
            comp_score=float(comp_score),
            flow_score=float(flow_comp),
            mtf_strength=abs(float(m_row[11])),
            step_vol=sigma_est,
            spread_px=spr,
            lot_unit=0.01,
            mult=100.0,
            buy_lots=n_b * 0.01,
            sell_lots=n_s * 0.01,
            buy_pl=buy_pl,
            sell_pl=sell_pl,
            tot_pl=tot_pl,
            peak_pl=basket_peak,
            n_trend=n_tr,
            n_counter=n_ctr,
            same_near=same_near,
            has_trend_pend=1 if trend_pend is not None else 0,
            n_ctr_pends=len(ctr_pends),
            atr_px=atr_px,
            n_rollouts=n_rollouts,
            horizon=8,
            seed=(t * 17 + pb_id + 13) % 100000,
        )

        best_arm = 0
        best_sc = -1e18
        for arm_i in range(6):
            if elig[arm_i] == 1 and visits[arm_i] > 0:
                sc = float(means[arm_i] + 0.18 * min(0.0, cvars[arm_i] - tot_pl))
                if sc > best_sc:
                    best_sc = sc
                    best_arm = arm_i

        t_exec = min(end_idx - 1, t + 1)
        is_tr_pb = pb_id in (2, 3)
        if best_arm == 1 and sig_dir != 0 and len(positions) < 5 and same_near == 0:
            fill_px = float(ask[t_exec] if sig_dir == 1 else bid[t_exec])
            positions.append({"side": sig_dir, "entry": fill_px, "peak": -COMM_PER_001, "sl": 0.0, "is_ctr": False, "is_trend": is_tr_pb})
            if len(positions) > 1:
                press_count += 1
        elif best_arm == 2 and sig_dir != 0 and trend_pend is None and len(positions) < 4:
            dist_pb = max(0.85, min(2.60, (0.75 if pb_id == 1 else 0.90) * sens_m * atr_px))
            trend_pend = {"side": sig_dir, "px": (b - dist_pb) if sig_dir == 1 else (a + dist_pb), "age": 0}
        elif best_arm == 4 and len(positions) > 0:
            win_dir_c = 1 if (n_b > n_s and buy_pl > 0) else (-1 if (n_s > n_b and sell_pl > 0) else 0)
            if tot_pl < 4.5 and abs(comp_score) >= 0.35 and (comp_score * sig_dir > 0):
                early_harvest_count += 1
                step_penalty -= 0.40
            for p in positions:
                pnl_c = (float(bid[t_exec]) - p["entry"] - COMM_PER_001) if p["side"] == 1 else (p["entry"] - float(ask[t_exec]) - COMM_PER_001)
                balance += pnl_c
                n_trades += 1
                if pnl_c >= 0:
                    n_wins += 1; gross_win += pnl_c
                else:
                    gross_loss += pnl_c
            positions.clear()
            trend_pend = None
            if win_dir_c != 0:
                ctr_pends = [cp for cp in ctr_pends if cp["side"] != win_dir_c]
            else:
                ctr_pends.clear()
            basket_peak = 0.0
        elif best_arm == 5 and len(positions) > 0:
            worst_i = min(range(len(positions)), key=lambda i: (b - positions[i]["entry"]) if positions[i]["side"] == 1 else (positions[i]["entry"] - a))
            pw = positions.pop(worst_i)
            pnl_c = (float(bid[t_exec]) - pw["entry"] - COMM_PER_001) if pw["side"] == 1 else (pw["entry"] - float(ask[t_exec]) - COMM_PER_001)
            balance += pnl_c
            n_trades += 1
            if pnl_c >= 0:
                n_wins += 1; gross_win += pnl_c
            else:
                gross_loss += pnl_c

        # Kétoldali pending-védelem bármely nyitott pozíciónál / belépésnél (szabad darabszám & érzékenységi távolság!)
        free_slots = max(0, 5 - (len(ctr_pends) + (1 if trend_pend is not None else 0)))
        dom_dir = 1 if (n_b > n_s) else (-1 if (n_s > n_b) else sig_dir)
        want_ctr = min(2 if pb_id in (1, 4) else 1, max(0, int(round(params[1]))))
        want_same = min(1 if len(positions) >= 3 else 2, max(0, int(round(params[2]))))

        if pb_id != 0 and dom_dir != 0 and free_slots > 0:
            # Ellenoldali védő LIMIT érzékenységi távolságban (`n_ctr == 0`-nál, bármilyen belépésnél!)
            if n_ctr == 0 and (len(positions) > 0 or best_arm == 3) and want_ctr > len(ctr_pends):
                c_side = -dom_dir
                d1 = max(1.15, (1.05 if pb_id == 1 else 1.45) * sens_m * atr_px)
                d2 = d1 + max(1.05, 0.90 * sens_m * atr_px)
                cpxs = [a + d1, a + d2] if c_side == -1 else [b - d1, b - d2]
                for cpx in cpxs[: min(free_slots, want_ctr - len(ctr_pends))]:
                    if not any(abs(cp["px"] - cpx) < 0.95 for cp in ctr_pends):
                        ctr_pends.append({"side": c_side, "px": cpx, "age": 0})
                        free_slots -= 1

            # Azonos oldali támogató LIMIT érzékenységi távolságban, ha még van szabad hely
            if free_slots > 0 and sig_dir != 0 and trend_pend is None and want_same >= 1 and len(positions) < 4:
                s_dist = max(0.85, (0.75 if pb_id == 1 else 0.90) * sens_m * atr_px)
                trend_pend = {"side": sig_dir, "px": (b - s_dist) if sig_dir == 1 else (a + s_dist), "age": 0}

        # Következő lépés tőke-reward
        t_next = min(end_idx - 1, t + step_sec)
        nb = float(bid[t_next])
        na = float(ask[t_next])
        next_pl = sum((nb - p["entry"] - COMM_PER_001) if p["side"] == 1 else (p["entry"] - na - COMM_PER_001) for p in positions)
        eq = balance + next_pl
        if eq > max_eq:
            max_eq = eq
        dd = max_eq - eq
        if dd > max_dd:
            max_dd = dd

        d_eq = eq - prev_eq
        prev_eq = eq

        # Hullámbefogás-alakítás: ha egyértelmű erős mozgásban van (`|r60|` vagy `comp_score`) és lapos/alulméretezett vagy
        missed_pen = 0.0
        if sig_dir != 0 and abs(comp_score) >= 0.38 and n_tr == 0 and pb_id in (0, 1):
            missed_pen = 0.08  # Kihagyott kitörés büntetés

        step_rew = d_eq * 0.45 + step_penalty - missed_pen
        obs_buf.append(obs29)
        act_buf.append(pb_id)
        logp_buf.append(logp)
        rew_buf.append(step_rew)
        val_buf.append(val)

    # Epizód végi nyitott pozíciók zárása valós áron
    fb, fa = float(bid[end_idx - 1]), float(ask[end_idx - 1])
    for p in positions:
        pnl_c = (fb - p["entry"] - COMM_PER_001) if p["side"] == 1 else (p["entry"] - fa - COMM_PER_001)
        balance += pnl_c
        n_trades += 1
        if pnl_c >= 0:
            n_wins += 1; gross_win += pnl_c
        else:
            gross_loss += pnl_c

    wr = 100.0 * n_wins / max(1, n_trades)
    pf = gross_win / max(0.01, -gross_loss)
    return {
        "balance": round(balance, 2),
        "max_dd": round(max_dd, 2),
        "n_trades": n_trades,
        "wr": round(wr, 1),
        "pf": round(pf, 2),
        "sl_resets": sl_resets,
        "press_count": press_count,
        "ctr_fills": ctr_fills,
        "early_harvest": early_harvest_count,
        "pb_counts": pb_counts,
        "obs": np.array(obs_buf, dtype=np.float32),
        "acts": np.array(act_buf, dtype=np.int64),
        "logps": np.array(logp_buf, dtype=np.float32),
        "rews": np.array(rew_buf, dtype=np.float32),
        "vals": np.array(val_buf, dtype=np.float32),
    }


def find_big_waves(tr: dict, min_move_usd: float = 12.0, win_bars: int = 3600):
    """Megkeresi a valós $12-$40-os kitörési / esési hullám-ablakokat a pályán."""
    bid = tr["bid"]
    N = len(bid)
    waves = []
    i = 0
    while i + win_bars < N:
        sub = bid[i : i + win_bars]
        i_min = int(np.argmin(sub))
        i_max = int(np.argmax(sub))
        span = float(sub[i_max] - sub[i_min])
        if span >= min_move_usd:
            s0 = max(0, i + min(i_min, i_max) - 60)
            s1 = min(N - 1, i + max(i_min, i_max) + 180)
            if s1 - s0 >= 300:
                waves.append((s0, s1, round(span, 2), 1 if i_max > i_min else -1))
                i = s1 + 120
                continue
        i += 900
    return waves


def main():
    t0 = time.time()
    print("[1/4] Valós Dec 08-09 tanító + Dec 07-08 érintetlen BLIND pályák betöltése...", flush=True)
    tr_train = build_track_features(dict(np.load(TRAIN_NPZ)))
    raw_blind = dict(np.load(BLIND_NPZ))
    tr_blind = build_track_features(raw_blind)
    b0 = (int(raw_blind["b0"][0]), int(raw_blind["b0"][1]))
    b1 = (int(raw_blind["b1"][0]), int(raw_blind["b1"][1]))

    N_tr = len(tr_train["bid"])
    # Dec 08 night = első ~32,500s; Dec 09 Monster Rally + Chop = 32,500..N_tr
    split_pt = int(np.searchsorted(tr_train["ts"], tr_train["ts"][0] + 35000))
    split_pt = max(15000, min(N_tr - 8000, split_pt))
    print(f"  Train track: {N_tr}s (Night=0..{split_pt}, Rally/Chop={split_pt}..{N_tr}) | Blind: {len(tr_blind['bid'])}s", flush=True)

    waves_tr = find_big_waves(tr_train, min_move_usd=12.0, win_bars=2400)
    waves_bl = find_big_waves(tr_blind, min_move_usd=12.0, win_bars=2400)
    print(f"  Talált nagy ($12+) kitörési hullámok: Train={len(waves_tr)} {[(round(w[2],1), w[3]) for w in waves_tr]}, Blind={len(waves_bl)} {[(round(w[2],1), w[3]) for w in waves_bl]}", flush=True)

    net = StrategicTacticNet()
    opt = torch.optim.Adam(net.parameters(), lr=2.0e-4, weight_decay=1e-5)
    rng = np.random.default_rng(2026)

    wg0 = net.extract_np_weights()
    ev_n0 = run_meta_mcts_episode(tr_train, wg0, 60, split_pt, step_sec=6, greedy=True, n_rollouts=64)
    ev_r0 = run_meta_mcts_episode(tr_train, wg0, split_pt, N_tr - 1, step_sec=6, greedy=True, n_rollouts=64)
    best_score = (1.5 * ev_n0["balance"] + ev_r0["balance"]) - 0.10 * (ev_n0["max_dd"] + ev_r0["max_dd"]) - 4.0 * (ev_n0["sl_resets"] + ev_r0["sl_resets"])
    best_state = {k: v.clone() for k, v in net.state_dict().items()}
    print(f"  Epoch 00 (init): Night=${ev_n0['balance']:+.2f}(SL={ev_n0['sl_resets']}) | Rally=${ev_r0['balance']:+.2f}(SL={ev_r0['sl_resets']})", flush=True)

    print("[2/4] Meta-NN + MCTS PPO tréning indítása (24 epizódkör KL-fékkel, step=6s)...", flush=True)
    for epoch in range(1, 25):
        w_np = net.extract_np_weights()
        all_obs, all_acts, all_lps, all_rets, all_advs = [], [], [], [], []
        ep_bals = []
        for b_i in range(8):
            if b_i < 2:
                # Kifejezetten az éjszakai/oldalazó tartomány (RANGE_SCALP_TRAP) gyakorlására
                win_n = int(rng.integers(2400, min(6000, max(2500, split_pt - 120))))
                s0 = int(rng.integers(60, max(61, split_pt - win_n - 60)))
                s1 = min(split_pt, s0 + win_n)
            elif b_i < 5 and waves_tr:
                w = waves_tr[(epoch + b_i) % len(waves_tr)]
                s0 = max(60, w[0] - int(rng.integers(0, 120)))
                s1 = min(N_tr - 1, w[1] + 120)
            else:
                win = int(rng.integers(2400, 4800))
                s0 = int(rng.integers(60, max(61, N_tr - win - 60)))
                s1 = min(N_tr - 1, s0 + win)

            res = run_meta_mcts_episode(tr_train, w_np, s0, s1, step_sec=6, greedy=False, n_rollouts=48, rng=rng)
            T = len(res["obs"])
            if T < 8:
                continue
            ep_bals.append(res["balance"])
            gamma, lam = 0.97, 0.93
            advs = np.zeros(T, dtype=np.float32)
            rets = np.zeros(T, dtype=np.float32)
            gae = 0.0
            nv = 0.0
            for k in range(T - 1, -1, -1):
                delta = float(res["rews"][k]) + gamma * nv - float(res["vals"][k])
                gae = delta + gamma * lam * gae
                advs[k] = gae
                rets[k] = gae + float(res["vals"][k])
                nv = float(res["vals"][k])
            all_obs.append(res["obs"]); all_acts.append(res["acts"]); all_lps.append(res["logps"])
            all_rets.append(rets); all_advs.append(advs)

        if not all_obs:
            continue
        xb = torch.from_numpy(np.concatenate(all_obs, axis=0))
        ab = torch.from_numpy(np.concatenate(all_acts, axis=0))
        olp = torch.from_numpy(np.concatenate(all_lps, axis=0))
        rb = torch.from_numpy(np.concatenate(all_rets, axis=0))
        advb = torch.from_numpy(np.concatenate(all_advs, axis=0))
        advb = (advb - advb.mean()) / (advb.std() + 1e-6)

        net.train()
        for _ in range(3):
            lg, params, val = net(xb)
            dist = torch.distributions.Categorical(logits=lg)
            nlp = dist.log_prob(ab)
            ratio = torch.exp(torch.clamp(nlp - olp, -4.0, 4.0))
            p_loss = -torch.min(ratio * advb, torch.clamp(ratio, 0.85, 1.15) * advb).mean()
            v_loss = 0.5 * F.mse_loss(val, rb)
            ent = dist.entropy().mean()
            loss = p_loss + 0.35 * v_loss - 0.025 * ent
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            with torch.no_grad():
                approx_kl = float((olp - nlp).mean().abs().item())
            if approx_kl > 0.025:
                break
        net.eval()

        if epoch % 6 == 0 or epoch == 24:
            wg = net.extract_np_weights()
            ev_n = run_meta_mcts_episode(tr_train, wg, 60, split_pt, step_sec=6, greedy=True, n_rollouts=64)
            ev_r = run_meta_mcts_episode(tr_train, wg, split_pt, N_tr - 1, step_sec=6, greedy=True, n_rollouts=64)
            sc = (1.5 * ev_n["balance"] + ev_r["balance"]) - 0.10 * (ev_n["max_dd"] + ev_r["max_dd"]) - 4.0 * (ev_n["sl_resets"] + ev_r["sl_resets"])
            if sc > best_score:
                best_score = sc
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            print(
                f"  Epoch {epoch:02d}/40 | MeanTrain:${np.mean(ep_bals):+.2f} | "
                f"Night:${ev_n['balance']:+.2f}(DD=${ev_n['max_dd']:.2f},SL={ev_n['sl_resets']}) | "
                f"Rally:${ev_r['balance']:+.2f}(DD=${ev_r['max_dd']:.2f},Press={ev_r['press_count']},Ctr={ev_r['ctr_fills']},SL={ev_r['sl_resets']})",
                flush=True,
            )

    net.load_state_dict(best_state)
    net.eval()
    torch.save({"model_state": net.state_dict(), "live_updates": 0, "rollbacks": 0, "symbol": "XAUUSD", "ts": time.time()}, MODEL_OUT)
    np.savez_compressed(REPLAY_OUT, obs=xb.numpy()[-4096:], acts=ab.numpy()[-4096:], logps=olp.numpy()[-4096:], rets=rb.numpy()[-4096:], advs=advb.numpy()[-4096:])
    print(f"💾 Mentve: {MODEL_OUT}", flush=True)

    print("\n[3/4] TELJES OOS & ÉRINTETLEN BLIND KIÉRTÉKELÉS:", flush=True)
    wg = net.extract_np_weights()
    for name, tr_d, s0, s1, sp_add in [
        ("TRAIN_NIGHT (Dec08)", tr_train, 60, split_pt, 0.0),
        ("TRAIN_RALLY (Dec09)", tr_train, split_pt, N_tr - 1, 0.0),
        ("BLIND_DEC07_EVE (clean)", tr_blind, b0[0] + 60, b0[1], 0.0),
        ("BLIND_DEC07_EVE (+$0.16)", tr_blind, b0[0] + 60, b0[1], 0.16),
        ("BLIND_DEC08_NIGHT (clean)", tr_blind, b1[0] + 60, b1[1], 0.0),
        ("BLIND_DEC08_NIGHT (+$0.16)", tr_blind, b1[0] + 60, b1[1], 0.16),
    ]:
        r = run_meta_mcts_episode(tr_d, wg, s0, s1, step_sec=6, greedy=True, spread_add=sp_add, n_rollouts=96)
        pbs = {PLAYBOOK_NAMES[i]: r["pb_counts"][i] for i in range(STRAT_ACT_DIM)}
        print(
            f"  {name:26s}: Bal=${r['balance']:+7.2f} | DD=${r['max_dd']:5.2f} | Trades={r['n_trades']:3d} | "
            f"WR={r['wr']:5.1f}% | PF={r['pf']:5.2f} | Press={r['press_count']:3d} CtrFill={r['ctr_fills']:2d} SL={r['sl_resets']} | PB={pbs}",
            flush=True,
        )

    print("\n[4/4] NAGY KITÖRÉSI HULLÁMOK ($12+) — >= 50% BENCHMARK ELLENŐRZÉS:", flush=True)
    for label, tr_d, wlist in [("TRAIN_WAVES", tr_train, waves_tr), ("BLIND_WAVES", tr_blind, waves_bl)]:
        for idx_w, (s0, s1, span_usd, wdir) in enumerate(wlist):
            rw = run_meta_mcts_episode(tr_d, wg, max(60, s0), s1, step_sec=5, greedy=True, n_rollouts=96)
            half_1lot = span_usd * 0.50
            pct_1lot = 100.0 * rw["balance"] / max(1e-6, span_usd)
            print(
                f"  [{label} #{idx_w+1}] Move=${span_usd:5.2f} ({'UP' if wdir>0 else 'DN'}) | "
                f"50%_1lot=${half_1lot:5.2f} | Realized=${rw['balance']:+6.2f} ({pct_1lot:5.1f}% of 1-lot) | "
                f"Press={rw['press_count']} Ctr={rw['ctr_fills']} DD=${rw['max_dd']:.2f} SL={rw['sl_resets']}",
                flush=True,
            )

    print(f"✅ Kész ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
