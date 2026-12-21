#!/usr/bin/env python3
"""
eval_hybrid_meta_mcts.py — Valódi V2_BASE vs META-NN ➔ MCTS Kétoldali Stratégiai Vezérlő (A/B Vizsga)

Pontosan a duelist_real_gym.py valódi maszkjával, enter_mass küszöbével és ABANDON_EARLY védelmével futtatja:
  - V2_BASE: eredeti Dual-Regime V2 (BOX_SCALP + RALLY_SURF, SL=0 minden érintetlen napon)
  - META_MCTS: Meta-NN Taktikai Playbook ➔ MCTS Kétoldali Támogatás & Ráépítés
      1. Azonnali összehangolt kitörés felismerés (nem vár 180s késleltetésre, ha SMC+TCN+ZeroLag együttes!)
      2. PRESS_WAVE ráépítés nyereséges erős hullámban + korai $2-$3 aratás felfüggesztése
      3. MCTS kétoldali pending-védelem érzékenységi távolságban (max 1 azonos támogatás + 1-2 ellenoldali csapda,
         szabad pozícióhelyhez igazítva; ellenoldali fillnél feszes -$1.85 csapda-stop!)
      4. Aratáskor az ellenoldali csapdák MEGTARTÁSA (`HARVEST_KEEP_CTR`).
"""
import math
import sys
import warnings
import numpy as np
import torch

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
from mtf_drift_mcts import MCTSTacticalSimulator

TRAIN_NPZ = "/data/LGBM_copilot/data/real_xauusd_tracks_dec08_09.npz"
BLIND_NPZ = "/data/LGBM_copilot/data/real_xauusd_blind_dec07_08.npz"


def run_ab_episode(
    tr: dict,
    wt_box,
    wt_rally,
    sched: np.ndarray,
    start_idx: int,
    end_idx: int,
    step_sec: int = 3,
    spread_add: float = 0.0,
    enable_meta_mcts: bool = True,
):
    bid = tr["bid"]
    ask = tr["ask"] + spread_add
    atr_arr = tr["atr_m1"]
    mkt = tr["mkt"]
    r15 = tr["r15"]

    positions = []  # {"side", "entry", "peak", "sl", "age", "is_ctr"}
    same_pends = [] # [{"side", "px", "age"}]
    ctr_pends = []  # [{"side", "px", "age"}]

    balance = 0.0
    max_eq = 0.0
    max_dd = 0.0
    basket_peak = 0.0
    sl_resets = 0
    n_trades = 0
    n_wins = 0
    gross_win = 0.0
    gross_loss = 0.0
    press_count = 0
    ctr_fills = 0
    cooldown = 0

    if enable_meta_mcts:
        MCTSTacticalSimulator.warmup()

    for t in range(start_idx, end_idx, step_sec):
        b = float(bid[t])
        a = float(ask[t])
        mid = 0.5 * (b + a)
        atr_px = max(0.55, float(atr_arr[t]))
        m_row = mkt[t]

        # Pendingek teljesülése köztes másodpercekben (valós Bid/Ask)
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
            if (cp["side"] == 1 and lo_a <= cp["px"]) or (cp["side"] == -1 and hi_b >= cp["px"]):
                if len(positions) < 6:
                    positions.append({"side": cp["side"], "entry": cp["px"], "peak": -COMM_PER_001, "sl": 0.0, "age": 0, "is_ctr": True})
                    ctr_fills += 1
            else:
                cp["age"] += step_sec
                if cp["age"] <= 300:
                    kept_ctr.append(cp)
        ctr_pends = kept_ctr

        # Jegyenkénti Trailing SL (ugyanaz, mint duelist_real_gym.py!) + csapda stop (-$1.85)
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

            hit_sl = p["sl"] != 0.0 and ((p["side"] == 1 and lo_b <= p["sl"]) or (p["side"] == -1 and hi_a >= p["sl"]))
            # Csapda gyors visszapattanás-profitzárás (+$0.90-nél +$0.45 lock, +$1.45-nél azonnali aratás) és feszes -$1.60 stop
            if p["is_ctr"] and p["peak"] >= 0.90 and pnl_p >= 0.45:
                spx_c = min(b - 0.25, p["entry"] + 0.45 + COMM_PER_001) if p["side"] == 1 else max(a + 0.25, p["entry"] - 0.45 - COMM_PER_001)
                if p["sl"] == 0.0 or (p["side"] == 1 and spx_c > p["sl"]) or (p["side"] == -1 and spx_c < p["sl"]):
                    p["sl"] = spx_c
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
        if n_tot > 0 and tot_pl > basket_peak:
            basket_peak = tot_pl
        elif n_tot == 0:
            basket_peak = 0.0

        # Arena -$10 SL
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

        # Rezsim & összhang
        active_reg = int(sched[t])
        smc_comp = 0.45 * m_row[4] + 0.30 * m_row[5] + 0.25 * m_row[3]
        tcn_comp = 0.55 * m_row[8] + 0.25 * m_row[9] + 0.20 * m_row[10]
        flow_comp = 0.50 * m_row[12] + 0.25 * m_row[13] + 0.25 * m_row[15]
        comp_score = 0.30 * smc_comp + 0.28 * tcn_comp + 0.22 * flow_comp + 0.20 * m_row[11]
        sig_dir = int(_signal_dir_from_mkt(m_row, active_reg))
        all_aligned = bool(
            sig_dir != 0
            and comp_score * sig_dir >= 0.32
            and (m_row[11] * sig_dir >= 0.38 or active_reg == 0)
            and (m_row[12] * sig_dir >= 0.05 or m_row[13] * sig_dir >= 0.08)
        )
        # Meta-NN rezsim gyorsító: csak ha már valódi rali/kitörés van (`rs >= 0.24` + együttes irány)
        eff_reg = 1 if (enable_meta_mcts and all_aligned and abs(comp_score) >= 0.42 and float(tr["rally_score"][t]) >= 0.22) else active_reg

        worst_loss = 0.0
        worst_idx = -1
        worst_side = 0
        worst_age = 0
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

        step_min = max(0.95 if (enable_meta_mcts and all_aligned) else 1.10, min(2.40, (0.55 if (enable_meta_mcts and all_aligned) else 0.70) * atr_px))
        same_near = 1 if (sig_dir != 0 and any(abs(mid - p["entry"]) < step_min for p in positions if p["side"] == sig_dir)) else 0

        # Pontos duelist_real_gym maszkolás
        if n_tot >= 6 or len(same_pends) > 0 or cooldown > 0 or sig_dir == 0:
            mprobs[1] = 0.0
        if n_tot >= 6 or cooldown > 0 or sig_dir == 0 or same_near == 1:
            mprobs[2] = 0.0
        wave_ok = (n_tot > 0) and (
            (tot_pl >= 1.00 and (eff_reg == 1 or (enable_meta_mcts and all_aligned)))
            or (tot_pl <= -2.00 and abs(float(r15[t])) >= 0.25 and not enable_meta_mcts)
            or (eff_reg == 0 and tot_pl >= 0.80 and n_tot < 4)
        )
        if (not wave_ok) or n_tot >= 6 or cooldown > 0 or sig_dir == 0 or same_near == 1:
            mprobs[3] = 0.0

        with_tr_w = (worst_side != 0) and (worst_side * m_row[11] >= 0.45 and worst_side * m_row[12] >= -0.10)
        stale_bag = (worst_age >= 240) and (worst_loss <= -2.40) and (not with_tr_w)
        cut_lim = -5.80 if (eff_reg == 1 and with_tr_w) else -3.40
        if worst_idx < 0 or worst_age < 45 or ((worst_loss > cut_lim) and (not stale_bag)):
            mprobs[4] = 0.0

        harv_min = (7.50 if (enable_meta_mcts and eff_reg == 1 and all_aligned) else (4.20 if (enable_meta_mcts and eff_reg == 1) else (1.60 if eff_reg == 0 else 3.20)))
        if n_tot == 0 or tot_pl < harv_min:
            mprobs[5] = 0.0

        s_mp = float(np.sum(mprobs))
        if s_mp <= 1e-9:
            mprobs[:] = 0.0; mprobs[0] = 1.0
        else:
            mprobs /= s_mp

        # Döntés: BOX-ban V2 fegyelem; RALLY + összhangban Meta->MCTS irányít (ráépítés 3 lotig + hullám-trailing!)
        n_tr = n_b if sig_dir > 0 else (n_s if sig_dir < 0 else n_tot)
        tr_pl = buy_pl if sig_dir > 0 else (sell_pl if sig_dir < 0 else tot_pl)
        enter_mass = float(mprobs[1] + mprobs[2])
        if n_tot >= 1 and mprobs[5] >= (0.28 if (enable_meta_mcts and eff_reg == 1 and all_aligned) else 0.18) and tot_pl >= harv_min:
            act = 5
        elif worst_idx >= 0 and worst_age >= 45 and ((worst_loss <= cut_lim and mprobs[4] >= 0.12) or stale_bag or worst_loss <= -4.80):
            act = 4
        elif n_tot > 0 and wave_ok and same_near == 0 and sig_dir != 0 and (
            mprobs[3] >= 0.14 or (enable_meta_mcts and eff_reg == 1 and all_aligned and n_tot < 3 and tr_pl >= 1.15 * max(1, n_tr) and mprobs[3] >= 0.020 and cooldown == 0)
        ):
            act = 3
        elif sig_dir != 0 and cooldown == 0 and n_tot < (4 if eff_reg == 0 else 5) and enter_mass >= 0.16:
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

        t_exec = min(end_idx - 1, t + 1)
        if act == 5 and n_tot >= 1:
            win_d = 1 if (n_b > n_s and buy_pl > 0) else (-1 if (n_s > n_b and sell_pl > 0) else 0)
            for p in positions:
                pnl_c = (float(bid[t_exec]) - p["entry"] - COMM_PER_001) if p["side"] == 1 else (p["entry"] - float(ask[t_exec]) - COMM_PER_001)
                balance += pnl_c; n_trades += 1
                if pnl_c >= 0: n_wins += 1; gross_win += pnl_c
                else: gross_loss += pnl_c
            positions.clear(); same_pends.clear()
            if enable_meta_mcts and win_d != 0:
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

        # Meta-NN -> MCTS kétoldali pending támogatás:
        # 1) Ellenoldali védő LIMIT csapda bármely nyereséges / csatornaszéli pozíciónál (n_ctr == 0!)
        # 2) Azonos oldali pullback támogatás CSAK ha a trend oldal még nem veszteséges (`tr_pl2 >= -0.40`) és max 2 db
        if enable_meta_mcts and len(positions) > 0:
            n_b2 = sum(1 for p in positions if p["side"] == 1)
            n_s2 = len(positions) - n_b2
            bpl2 = sum((b - p["entry"] - COMM_PER_001) for p in positions if p["side"] == 1)
            spl2 = sum((p["entry"] - a - COMM_PER_001) for p in positions if p["side"] == -1)
            n_tr2 = n_b2 if sig_dir >= 0 else n_s2
            n_ctr2 = n_s2 if sig_dir >= 0 else n_b2
            tr_pl2 = bpl2 if sig_dir >= 0 else spl2
            need_edge_ctr = (n_ctr2 == 0) and (tr_pl2 >= max(1.40, 1.15 * atr_px) or (eff_reg == 0 and abs(float(m_row[0])) >= 0.65 and len(positions) == 1))
            if need_edge_ctr and len(ctr_pends) < (2 if all_aligned else 1):
                pb_m = 3 if all_aligned else 1
                sens_m = 1.40 if eff_reg == 1 else 1.15
                plan = MCTSTacticalSimulator.plan_tactical_execution(
                    playbook_id=pb_m, target_lots=3.5 if pb_m == 3 else 1.5,
                    trap_target=2.0 if all_aligned else 1.0, trail_patience=0.80,
                    bid=b, ask=a, sig_dir=sig_dir, comp_score=float(comp_score),
                    flow_score=float(flow_comp), mtf_strength=abs(float(m_row[11])),
                    sigma=max(0.08, abs(float(r15[t])) * 0.25 + atr_px * 0.20),
                    atr_m1=atr_px, symbol="XAUUSD", lot_unit=0.01,
                    buy_lots=n_b2 * 0.01, sell_lots=n_s2 * 0.01,
                    buy_pl=bpl2, sell_pl=spl2, tot_pl=bpl2 + spl2, peak_pl=basket_peak,
                    n_trend=n_tr2, n_counter=n_ctr2, same_near=same_near,
                    has_trend_pend=1 if same_pends else 0, n_ctr_pends=len(ctr_pends),
                    same_pend_target=1.0 if (len(positions) < 2 and tr_pl2 >= -0.40) else 0.0,
                    sens_dist_mult=sens_m, max_pend_slots=3, n_same_pends=len(same_pends),
                    n_rollouts=64,
                )
                for ckind, cpx, _ in plan["counter_traps"]:
                    cs = -1 if ckind == "SELL_LIMIT" else 1
                    if not any(abs(cp["px"] - cpx) < 1.05 for cp in ctr_pends):
                        ctr_pends.append({"side": cs, "px": cpx, "age": 0})
                for _, spx, _ in plan["same_traps"]:
                    if sig_dir != 0 and tr_pl2 >= -0.40 and len(same_pends) == 0 and len(positions) < 2:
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
    }


def main():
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

    N_tr = len(tr_train["bid"])
    split_pt = int(np.searchsorted(tr_train["ts"], tr_train["ts"][0] + 35000))
    split_pt = max(15000, min(N_tr - 8000, split_pt))

    cases = [
        ("TRAIN_NIGHT (Dec08)", tr_train, sched_tr, 60, split_pt, 0.0),
        ("TRAIN_RALLY (Dec09)", tr_train, sched_tr, split_pt, N_tr - 1, 0.0),
        ("BLIND_DEC07_EVE (clean)", tr_blind, sched_bl, b0[0] + 60, b0[1], 0.0),
        ("BLIND_DEC07_EVE (+$0.16)", tr_blind, sched_bl, b0[0] + 60, b0[1], 0.16),
        ("BLIND_DEC08_NIGHT (clean)", tr_blind, sched_bl, b1[0] + 60, b1[1], 0.0),
        ("BLIND_DEC08_NIGHT (+$0.16)", tr_blind, sched_bl, b1[0] + 60, b1[1], 0.16),
    ]

    print("=== PONTOS A/B ÖSSZEHASONLÍTÁS: V2_BASE vs META_MCTS ===", flush=True)
    for name, tr_d, sc, s0, s1, sp in cases:
        r_b = run_ab_episode(tr_d, wt_box, wt_rally, sc, s0, s1, step_sec=3, spread_add=sp, enable_meta_mcts=False)
        r_h = run_ab_episode(tr_d, wt_box, wt_rally, sc, s0, s1, step_sec=3, spread_add=sp, enable_meta_mcts=True)
        print(f"[{name}]", flush=True)
        print(f"  V2_BASE  : Bal=${r_b['balance']:+7.2f} | DD=${r_b['max_dd']:5.2f} | T={r_b['n_trades']:3d} WR={r_b['wr']:4.1f}% PF={r_b['pf']:4.2f} Press={r_b['press']:2d} SL={r_b['sl_resets']}", flush=True)
        print(f"  META_MCTS: Bal=${r_h['balance']:+7.2f} | DD=${r_h['max_dd']:5.2f} | T={r_h['n_trades']:3d} WR={r_h['wr']:4.1f}% PF={r_h['pf']:4.2f} Press={r_h['press']:2d} Ctr={r_h['ctr_fills']:2d} SL={r_h['sl_resets']}", flush=True)

    from train_meta_mcts_strategic import find_big_waves
    w_tr = find_big_waves(tr_train, 12.0, 2400)
    w_bl = find_big_waves(tr_blind, 12.0, 2400)
    print("\n=== NAGY KITÖRÉSI HULLÁMOK ($12+) V2_BASE vs META_MCTS ===", flush=True)
    for lbl, tr_d, sc, wlist in [("TRAIN_WAVES", tr_train, sched_tr, w_tr), ("BLIND_WAVES", tr_blind, sched_bl, w_bl)]:
        b_tot = h_tot = m_tot = 0.0
        for idx, (s0, s1, sp_u, wd) in enumerate(wlist):
            rb = run_ab_episode(tr_d, wt_box, wt_rally, sc, max(60, s0), s1, step_sec=3, enable_meta_mcts=False)
            rh = run_ab_episode(tr_d, wt_box, wt_rally, sc, max(60, s0), s1, step_sec=3, enable_meta_mcts=True)
            b_tot += rb["balance"]; h_tot += rh["balance"]; m_tot += sp_u
            print(f"  [{lbl} #{idx+1:02d}] Move=${sp_u:5.2f}({'UP' if wd>0 else 'DN'}) | 50%=${0.5*sp_u:5.2f} | V2=${rb['balance']:+6.2f} | META_MCTS=${rh['balance']:+6.2f} ({100*rh['balance']/sp_u:5.1f}%, Press={rh['press']}, Ctr={rh['ctr_fills']}, SL={rh['sl_resets']})", flush=True)
        print(f"  >> {lbl} ÖSSZESÍTÉS: Elmozdulás=${m_tot:.1f} (50%=${0.5*m_tot:.1f}) | V2=${b_tot:+.2f} ({100*b_tot/m_tot:.1f}%) | META_MCTS=${h_tot:+.2f} ({100*h_tot/m_tot:.1f}%)", flush=True)


if __name__ == "__main__":
    main()
