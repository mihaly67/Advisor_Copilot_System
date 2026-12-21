#!/usr/bin/env python3
"""
train_lowdd_full_stack.py — Teljes kétlépcsős Low-DD / Calmar kiképzés & 3-csatatér vak vizsga

Szakasz 1: Két új Duelist V2 katona (`BOX_SCALP` és `RALLY_SURF`) kiképzése Dec 01–04 + adverzárius
           pályákon `low_dd_mode=1` mellett (szigorú aszimmetrikus vágás + négyzetes DD-büntetés).
Szakasz 2: Új Low-DD Parancsnok (`StrategicTacticNet`) kiképzése az új katonákra.
Szakasz 3: Szigorú 3-csatatér vak összehasonlítás (`OLD_STACK` vs `LOWDD_CAND` vs `HYBRID_OLD_CMDR_NEW_DUEL`):
           A) Dec 07–09 (30 ablak + spread stressz)
           B) Dec 10 mai élő felvétel (teljes futás + csúszó ablakok)
           C) 20 Adverzárius + 20 Plató-csapda Adverzárius pálya
"""
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/data/LGBM_copilot/src")

from duelist_real_gym import (
    ACT_DIM_V2,
    OBS_DIM_V2,
    InformedDuelistNet,
    build_track_features,
    compute_regime_schedule_nb,
    extract_np_weights_v2,
    run_real_episode_nb,
)
from meta_nn_controller import StrategicTacticNet
from train_doctrine_commander import (
    CORPUS_DEC01_04,
    UNSEEN_DEC07_08,
    UNSEEN_DEC08_09,
    build_adversarial_track,
    run_doctrine_episode,
)

UNSEEN_DEC10 = "/data/LGBM_copilot/data/real_xauusd_dec10_unseen.npz"

PROD_BOX = "/data/LGBM_copilot/models/duelist_box_scalp_v2.pt"
PROD_RALLY = "/data/LGBM_copilot/models/duelist_rally_surf_v2.pt"
PROD_META = "/data/LGBM_copilot/models/meta_strategic_xauusd.pt"

CAND_BOX = "/data/LGBM_copilot/models/cand_duelist_box_scalp_v2.pt"
CAND_RALLY = "/data/LGBM_copilot/models/cand_duelist_rally_surf_v2.pt"
CAND_META = "/data/LGBM_copilot/models/cand_meta_strategic_xauusd.pt"
REPORT_PATH = "/data/LGBM_copilot/state/lowdd_qualification_report.json"


def _load_duelist_weights(path: str):
    n = InformedDuelistNet()
    ck = torch.load(path, map_location="cpu", weights_only=False)
    n.load_state_dict(ck.get("model_state", ck))
    n.eval()
    return extract_np_weights_v2(n)


def _load_meta_weights(path: str):
    n = StrategicTacticNet()
    ck = torch.load(path, map_location="cpu", weights_only=False)
    n.load_state_dict(ck.get("model_state", ck))
    n.eval()
    return n.extract_np_weights()


def train_lowdd_duelist_expert(
    name: str,
    reg_mode: int,
    train_specs: list,
    val_specs: list,
    save_path: str,
    n_epochs: int = 60,
):
    dev = torch.device("cpu")
    net = InformedDuelistNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=3.5e-4, weight_decay=1e-4)

    best_score = -1e9
    best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    best_met = None

    print(f"\n🚀 [{name}] Low-DD PPO tanítás indul ({n_epochs} epoch, train_wins={len(train_specs)}, val_wins={len(val_specs)})", flush=True)
    for ep in range(1, n_epochs + 1):
        net.eval()
        wt = extract_np_weights_v2(net)
        all_o, all_a, all_lp, all_ret, all_adv = [], [], [], [], []
        ep_pnls = []

        for w_idx, (tr_d, sc_d, s_i, e_i) in enumerate(train_specs):
            if e_i - s_i < 120:
                continue
            o, a, lp, rw, val, cnt, met = run_real_episode_nb(
                0, reg_mode, s_i, e_i, 3,
                tr_d["ts"], tr_d["bid"], tr_d["ask"], tr_d["spr"],
                tr_d["r15"], tr_d["r60"], tr_d["atr_m1"], tr_d["mkt"],
                sc_d, wt, wt, ep * 137 + w_idx, 1,
            )
            if cnt < 16:
                continue
            ep_pnls.append(float(met[0]))
            T = cnt
            gamma, lam = 0.97, 0.94
            adv = np.zeros(T, dtype=np.float32)
            gae = 0.0
            for j in range(T - 1, -1, -1):
                nv = 0.0 if j == T - 1 else float(val[j + 1])
                delta = float(rw[j]) + gamma * nv - float(val[j])
                gae = delta + gamma * lam * (0.0 if j == T - 1 else 1.0) * gae
                adv[j] = gae
            ret = adv + val
            all_o.append(o); all_a.append(a); all_lp.append(lp); all_ret.append(ret); all_adv.append(adv)

        O = torch.from_numpy(np.concatenate(all_o)).to(dev)
        A = torch.from_numpy(np.concatenate(all_a)).to(dev)
        OLD_LP = torch.from_numpy(np.concatenate(all_lp)).to(dev)
        RET = torch.from_numpy(np.concatenate(all_ret)).to(dev)
        ADV = torch.from_numpy(np.concatenate(all_adv)).to(dev)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-6)

        net.train()
        bs = min(1024, len(A))
        n_samp = len(A)
        ent_coef = 0.025 if ep < 30 else 0.012
        for _ in range(4):
            perm = torch.randperm(n_samp, device=dev)
            for b0 in range(0, n_samp, bs):
                idx = perm[b0:b0 + bs]
                logits, vp = net(O[idx])
                logp_all = F.log_softmax(logits, dim=-1)
                probs = torch.exp(logp_all)
                nlp = logp_all.gather(1, A[idx].unsqueeze(1)).squeeze(1)
                ratio = torch.clamp(torch.exp(nlp - OLD_LP[idx]), 0.2, 4.0)
                s1 = ratio * ADV[idx]
                s2 = torch.clamp(ratio, 0.85, 1.15) * ADV[idx]
                p_loss = -torch.min(s1, s2).mean()
                v_loss = F.mse_loss(vp, RET[idx])
                ent = -(probs * logp_all).sum(dim=-1).mean()
                loss = p_loss + 0.5 * v_loss - ent_coef * ent
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

        if ep % 5 == 0 or ep == n_epochs:
            net.eval()
            wt_e = extract_np_weights_v2(net)
            v_pnls, v_dds, v_trs, v_resets = [], [], [], []
            for v_i, (tr_d, sc_d, s_i, e_i) in enumerate(val_specs):
                _, _, _, _, _, _, m_v = run_real_episode_nb(
                    1, reg_mode, s_i, e_i, 3,
                    tr_d["ts"], tr_d["bid"], tr_d["ask"], tr_d["spr"],
                    tr_d["r15"], tr_d["r60"], tr_d["atr_m1"], tr_d["mkt"],
                    sc_d, wt_e, wt_e, 9000 + v_i, 1,
                )
                v_pnls.append(float(m_v[0])); v_dds.append(float(m_v[1])); v_trs.append(int(m_v[2])); v_resets.append(int(m_v[6]))
            tot_vpnl = float(np.sum(v_pnls))
            max_vdd = float(np.max(v_dds))
            tot_trs = int(np.sum(v_trs))
            tot_rst = int(np.sum(v_resets))
            score = (-999.0 + tot_trs * 10.0) if tot_trs < 10 else (tot_vpnl - 0.85 * max_vdd - 3.0 * tot_rst)
            if score > best_score or best_met is None:
                best_score = score
                best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                best_met = {
                    "epoch": ep,
                    "val_pnl": round(tot_vpnl, 2),
                    "val_max_dd": round(max_vdd, 2),
                    "val_trades": tot_trs,
                    "val_resets": tot_rst,
                }
            if ep % 15 == 0 or ep == n_epochs:
                print(f"  [{name}] ep={ep:2d} | TrSum={sum(ep_pnls):+6.2f}$ | ValPnL={tot_vpnl:+6.2f}$ MaxDD={max_vdd:5.2f}$ Tr={tot_trs:3d} SL={tot_rst} | Best@{best_met['epoch']}={best_met['val_pnl']:+.2f}$", flush=True)

    torch.save({
        "model_state": best_sd,
        "arch": "InformedDuelistNet_v2",
        "obs_dim": OBS_DIM_V2,
        "act_dim": ACT_DIM_V2,
        "reg_mode": reg_mode,
        "name": name,
        "best_val": best_met,
    }, save_path)
    print(f"  ✅ [{name}] Jelölt elmentve: {save_path} | Best={best_met}", flush=True)
    net.load_state_dict(best_sd)
    net.eval()
    return extract_np_weights_v2(net)


def train_lowdd_commander(tr_train, seg_starts, seg_ends, sched_tr, adv_train_pool, wt_box, wt_rally, save_path: str, n_epochs: int = 30):
    net = StrategicTacticNet()
    opt = torch.optim.AdamW(net.parameters(), lr=3.5e-4, weight_decay=1e-4)
    rng = np.random.default_rng(20261211)
    par_sigma = 0.30

    best_score = -1e9
    best_sd = {k: v.clone() for k, v in net.state_dict().items()}

    train_segs = [(int(s0), int(s0 + int(0.75 * (s1 - s0)))) for s0, s1 in zip(seg_starts, seg_ends) if (s1 - s0) >= 2400]
    val_segs = [(int(s0 + int(0.75 * (s1 - s0))), int(s1)) for s0, s1 in zip(seg_starts, seg_ends) if (s1 - s0) >= 2400]

    print(f"\n🚀 [LOWDD_CMDR] PPO tanítás indul ({n_epochs} epoch, real_segs={len(train_segs)}, adv_pool={len(adv_train_pool)})", flush=True)
    for ep in range(1, n_epochs + 1):
        net.eval()
        sw = net.extract_np_weights()
        obs_all, pb_all, rpar_all, lppb_all, lppar_all, ret_all, adv_all = [], [], [], [], [], [], []
        ep_bals = []

        for k in range(14):
            use_adv = (k % 2 == 1)
            if not use_adv:
                s0, s1 = train_segs[k % len(train_segs)]
                wl = min(2100, s1 - s0 - 60)
                w0 = int(rng.integers(s0 + 30, max(s0 + 31, s1 - wl)))
                res = run_doctrine_episode(
                    tr_train, wt_box, wt_rally, sched_tr, w0, w0 + wl,
                    strat_weights=sw, step_sec=4, spread_add=0.06, slip_add=0.02,
                    doctrine_mode=True, enable_scout=False, enable_open_ambush=False,
                    enable_spike_gate=True, explore=True, par_sigma=par_sigma, rng=rng,
                    n_rollouts=24, low_dd_mode=True,
                )
            else:
                tr_av, sc_av = adv_train_pool[(ep * 7 + k) % 12]
                res = run_doctrine_episode(
                    tr_av, wt_box, wt_rally, sc_av, 320, 2650,
                    strat_weights=sw, step_sec=4, spread_add=0.0, slip_add=0.04,
                    doctrine_mode=True, enable_scout=False, enable_open_ambush=False,
                    enable_spike_gate=True, explore=True, par_sigma=par_sigma, rng=rng,
                    n_rollouts=24, low_dd_mode=True,
                )
            if len(res["obs"]) < 12:
                continue
            ep_bals.append(res["balance"])
            rews, vals = res["rews"], res["vals"]
            T = len(rews)
            advs = np.zeros(T, dtype=np.float32)
            rets = np.zeros(T, dtype=np.float32)
            gae, nv = 0.0, 0.0
            for j in range(T - 1, -1, -1):
                d = float(rews[j]) + 0.96 * nv - float(vals[j])
                gae = d + 0.96 * 0.92 * gae
                advs[j] = gae
                rets[j] = gae + float(vals[j])
                nv = float(vals[j])
            obs_all.append(res["obs"]); pb_all.append(res["pb_acts"]); rpar_all.append(res["raw_pars"])
            lppb_all.append(res["logp_pb"]); lppar_all.append(res["logp_par"]); ret_all.append(rets); adv_all.append(advs)

        xb = torch.from_numpy(np.concatenate(obs_all, axis=0))
        pbb = torch.from_numpy(np.concatenate(pb_all, axis=0))
        rpb = torch.from_numpy(np.concatenate(rpar_all, axis=0))
        olp_pb = torch.from_numpy(np.concatenate(lppb_all, axis=0))
        olp_par = torch.from_numpy(np.concatenate(lppar_all, axis=0))
        rb = torch.from_numpy(np.concatenate(ret_all, axis=0))
        advb = torch.from_numpy(np.concatenate(adv_all, axis=0))
        advb = (advb - advb.mean()) / (advb.std() + 1e-6)

        net.train()
        n_samp = len(xb)
        bs = min(512, n_samp)
        for _ in range(4):
            perm = torch.randperm(n_samp)
            for b0 in range(0, n_samp, bs):
                idx = perm[b0:b0 + bs]
                lg, rmu, val = net(xb[idx])
                dist = torch.distributions.Categorical(logits=lg)
                nlp_pb = dist.log_prob(pbb[idx])
                nlp_par = -0.5 * torch.sum(((rpb[idx] - rmu) / par_sigma) ** 2, dim=-1)
                ratio = torch.exp(torch.clamp((nlp_pb + nlp_par) - (olp_pb[idx] + olp_par[idx]), -3.5, 3.5))
                s1 = ratio * advb[idx]
                s2 = torch.clamp(ratio, 0.85, 1.15) * advb[idx]
                loss = -torch.min(s1, s2).mean() + 0.45 * F.mse_loss(val, rb[idx]) - 0.025 * dist.entropy().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

        if ep % 5 == 0 or ep == n_epochs:
            net.eval()
            val_sw = net.extract_np_weights()
            v_bals, v_dds, v_rsts = [], [], []
            for vs0, vs1 in val_segs:
                v_bals_r = run_doctrine_episode(
                    tr_train, wt_box, wt_rally, sched_tr, vs0, vs1,
                    strat_weights=val_sw, step_sec=4, spread_add=0.06, slip_add=0.02,
                    doctrine_mode=True, enable_scout=False, enable_open_ambush=False,
                    enable_spike_gate=True, explore=False, n_rollouts=24, low_dd_mode=True,
                )
                v_bals.append(v_bals_r["balance"]); v_dds.append(v_bals_r["max_dd"]); v_rsts.append(v_bals_r["sl_resets"])
            for av_i in range(12, 16):
                tr_av, sc_av = adv_train_pool[av_i]
                v_bals_a = run_doctrine_episode(
                    tr_av, wt_box, wt_rally, sc_av, 320, 2650,
                    strat_weights=val_sw, step_sec=4, spread_add=0.0, slip_add=0.04,
                    doctrine_mode=True, enable_scout=False, enable_open_ambush=False,
                    enable_spike_gate=True, explore=False, n_rollouts=24, low_dd_mode=True,
                )
                v_bals.append(v_bals_a["balance"]); v_dds.append(v_bals_a["max_dd"]); v_rsts.append(v_bals_a["sl_resets"])
            v_arr = np.array(v_bals, dtype=np.float64)
            v_cvar = float(np.mean(np.sort(v_arr)[:2]))
            sc_ep = float(np.mean(v_arr)) + 0.55 * v_cvar - 0.50 * float(np.mean(v_dds)) - 3.0 * float(np.sum(v_rsts))
            if sc_ep > best_score:
                best_score = sc_ep
                best_sd = {k: v.clone() for k, v in net.state_dict().items()}
            print(f"  [CMDR] ep={ep:2d}/{n_epochs} | TrAvg=${np.mean(ep_bals):+5.2f} | ValAvg=${np.mean(v_arr):+5.2f} CVaR=${v_cvar:+6.2f} AvgDD=${np.mean(v_dds):4.2f} SL={int(np.sum(v_rsts))} | Best={best_score:+6.2f}", flush=True)

    torch.save({
        "model_state": best_sd,
        "live_updates": 0,
        "rollbacks": 0,
        "symbol": "XAUUSD",
        "doctrine_trained_on": "Dec01_04_LowDD_FullStack",
        "ts": time.time(),
    }, save_path)
    print(f"  ✅ [LOWDD_CMDR] Jelölt elmentve: {save_path}", flush=True)
    net.load_state_dict(best_sd)
    net.eval()
    return net.extract_np_weights()


def eval_suite(label: str, res_list: list) -> dict:
    bals = np.array([r["balance"] for r in res_list], dtype=np.float64)
    dds = np.array([r["max_dd"] for r in res_list], dtype=np.float64)
    trs = int(sum(r["n_trades"] for r in res_list))
    sl = int(sum(r["sl_resets"] for r in res_list))
    press = int(sum(r["press"] for r in res_list))
    n_tail = max(1, int(np.ceil(0.10 * len(bals))))
    cvar10 = float(np.mean(np.sort(bals)[:n_tail]))
    tot = float(np.sum(bals))
    max_dd = float(np.max(dds)) if len(dds) else 0.0
    avg_dd = float(np.mean(dds)) if len(dds) else 0.0
    calmar = tot / max(1.0, max_dd)
    med = float(np.median(bals))
    winwin = float(100.0 * np.mean(bals > 0))
    print(
        f"  [{label:26s}] Tot=${tot:+7.2f} | Med=${med:+6.2f} | AvgDD=${avg_dd:5.2f} MaxDD=${max_dd:5.2f} | CVaR10=${cvar10:+6.2f} | Calmar={calmar:+5.2f} | Win={winwin:5.1f}% | T={trs:3d} Press={press:3d} SL={sl}",
        flush=True,
    )
    return {
        "tot": round(tot, 2),
        "avg": round(float(np.mean(bals)), 2),
        "med": round(med, 2),
        "avg_dd": round(avg_dd, 2),
        "max_dd": round(max_dd, 2),
        "cvar10": round(cvar10, 2),
        "calmar": round(calmar, 2),
        "win_pct": round(winwin, 1),
        "trades": trs,
        "press": press,
        "sl": sl,
    }


def main():
    t0 = time.time()
    print("=== TELJES KÉTLÉPCSŐS LOW-DD KIKÉPZÉS & 3-CSATATÉR VAK VIZSGA ===", flush=True)

    raw_train = dict(np.load(CORPUS_DEC01_04))
    tr_train = build_track_features(raw_train)
    seg_starts = raw_train["seg_starts"].astype(int)
    seg_ends = raw_train["seg_ends"].astype(int)
    sched_tr = compute_regime_schedule_nb(tr_train["rally_score"], 0.34, 0.20, 180)

    # Adv train pool (seed=1000..)
    adv_train_pool = []
    for ai in range(16):
        tr_at = build_adversarial_track(n_sec=2700, seed=1000 + ai * 31, inject_plateau=(ai % 3 == 0))
        sc_at = compute_regime_schedule_nb(tr_at["rally_score"], 0.34, 0.20, 180)
        adv_train_pool.append((tr_at, sc_at))

    # Build train & val specs for Duelist Stage 1
    train_specs, val_specs = [], []
    for s0, s1 in zip(seg_starts, seg_ends):
        L = int(s1 - s0)
        if L < 2400:
            continue
        s_mid = int(s0 + 0.75 * L)
        for p in range(int(s0), s_mid - 1600, 1100):
            train_specs.append((tr_train, sched_tr, p, min(s_mid, p + 1800)))
        if s_mid + 1800 <= int(s1):
            val_specs.append((tr_train, sched_tr, s_mid, int(s1)))
    for ai in range(12):
        tr_a, sc_a = adv_train_pool[ai]
        train_specs.append((tr_a, sc_a, 320, 2650))
    for ai in range(12, 16):
        tr_a, sc_a = adv_train_pool[ai]
        val_specs.append((tr_a, sc_a, 320, 2650))

    # Stage 1: Train Low-DD Duelist V2 Soldiers
    cand_wt_box = train_lowdd_duelist_expert("LOWDD_BOX_V2", 0, train_specs, val_specs, CAND_BOX, n_epochs=60)
    cand_wt_rally = train_lowdd_duelist_expert("LOWDD_RALLY_V2", 1, train_specs, val_specs, CAND_RALLY, n_epochs=60)

    # Stage 2: Train Low-DD Strategic Commander
    cand_wt_cmdr = train_lowdd_commander(tr_train, seg_starts, seg_ends, sched_tr, adv_train_pool, cand_wt_box, cand_wt_rally, CAND_META, n_epochs=30)

    # Load production weights for side-by-side comparison
    old_wt_box = _load_duelist_weights(PROD_BOX)
    old_wt_rally = _load_duelist_weights(PROD_RALLY)
    old_wt_cmdr = _load_meta_weights(PROD_META)

    # Load 3 Strictly Unseen Battlefields
    raw_u1 = dict(np.load(UNSEEN_DEC07_08))
    tr_u1 = build_track_features(raw_u1)
    sched_u1 = compute_regime_schedule_nb(tr_u1["rally_score"], 0.34, 0.20, 180)
    b0 = (int(raw_u1["b0"][0]), int(raw_u1["b0"][1]))
    b1 = (int(raw_u1["b1"][0]), int(raw_u1["b1"][1]))
    raw_u2 = dict(np.load(UNSEEN_DEC08_09))
    tr_u2 = build_track_features(raw_u2)
    sched_u2 = compute_regime_schedule_nb(tr_u2["rally_score"], 0.34, 0.20, 180)

    eval_rng = np.random.default_rng(777)
    unseen_dec07_09 = []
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
            unseen_dec07_09.append((tr_p, sc_p, s0, s1, sp_p if (k % 2 == 1 or pi == 1) else 0.0))

    raw_d10 = dict(np.load(UNSEEN_DEC10))
    tr_d10 = build_track_features(raw_d10)
    sc_d10 = compute_regime_schedule_nb(tr_d10["rally_score"], 0.34, 0.20, 180)
    N10 = len(tr_d10["bid"])
    dec10_wins = [(120, N10 - 60)]
    step10 = max(600, (N10 - 2400) // 7)
    for w0 in range(120, max(121, N10 - 2160), step10):
        dec10_wins.append((w0, min(N10 - 60, w0 + 2100)))

    adv_std, adv_plat = [], []
    for sd_i in range(20):
        tr_s = build_adversarial_track(n_sec=2700, seed=5000 + sd_i * 37, inject_plateau=False)
        sc_s = compute_regime_schedule_nb(tr_s["rally_score"], 0.34, 0.20, 180)
        adv_std.append((tr_s, sc_s))
        tr_p = build_adversarial_track(n_sec=2700, seed=7000 + sd_i * 37, inject_plateau=True)
        sc_p = compute_regime_schedule_nb(tr_p["rally_score"], 0.34, 0.20, 180)
        adv_plat.append((tr_p, sc_p))

    configs = [
        ("OLD_STACK", old_wt_box, old_wt_rally, old_wt_cmdr, False),
        ("LOWDD_CAND", cand_wt_box, cand_wt_rally, cand_wt_cmdr, True),
        ("HYBRID_OLD_CMDR_NEW_DUEL", cand_wt_box, cand_wt_rally, old_wt_cmdr, True),
    ]

    report = {"elapsed_sec": 0.0, "suites": {}}
    print("\n=== [3/3] ÉRINTETLEN 3-CSATATÉR VAK ÖSSZEHASONLÍTÁS ===", flush=True)
    for cname, wb, wr, wc, ld_flag in configs:
        print(f"\n--- {cname} (low_dd={ld_flag}) ---", flush=True)
        r_oos = [run_doctrine_episode(tr_p, wb, wr, sc_p, s0, s1, strat_weights=wc, step_sec=3, spread_add=sp_p, doctrine_mode=True, enable_scout=False, enable_open_ambush=False, enable_spike_gate=True, low_dd_mode=ld_flag) for tr_p, sc_p, s0, s1, sp_p in unseen_dec07_09]
        r_d10_full = [run_doctrine_episode(tr_d10, wb, wr, sc_d10, dec10_wins[0][0], dec10_wins[0][1], strat_weights=wc, step_sec=3, doctrine_mode=True, enable_scout=False, enable_open_ambush=False, enable_spike_gate=True, low_dd_mode=ld_flag)]
        r_d10_sl = [run_doctrine_episode(tr_d10, wb, wr, sc_d10, s0, s1, strat_weights=wc, step_sec=3, doctrine_mode=True, enable_scout=False, enable_open_ambush=False, enable_spike_gate=True, low_dd_mode=ld_flag) for s0, s1 in dec10_wins[1:]]
        r_adv = [run_doctrine_episode(tr_s, wb, wr, sc_s, 320, 2650, strat_weights=wc, step_sec=3, slip_add=0.04, doctrine_mode=True, enable_scout=False, enable_open_ambush=False, enable_spike_gate=True, low_dd_mode=ld_flag) for tr_s, sc_s in adv_std]
        r_plt = [run_doctrine_episode(tr_p, wb, wr, sc_p, 320, 2650, strat_weights=wc, step_sec=3, slip_add=0.04, doctrine_mode=True, enable_scout=False, enable_open_ambush=False, enable_spike_gate=True, low_dd_mode=ld_flag) for tr_p, sc_p in adv_plat]

        report["suites"][cname] = {
            "dec07_09_oos": eval_suite("A) Dec07-09 OOS (30)", r_oos),
            "dec10_full": eval_suite("B1) Dec10 Full (~3.8h)", r_d10_full),
            "dec10_slices": eval_suite("B2) Dec10 Slices", r_d10_sl),
            "adv_std": eval_suite("C1) ADV Std (20)", r_adv),
            "adv_plateau": eval_suite("C2) ADV Plateau (20)", r_plt),
        }

    # Evaluate strict gate on LOWDD_CAND & HYBRID_OLD_CMDR_NEW_DUEL
    for cname in ("LOWDD_CAND", "HYBRID_OLD_CMDR_NEW_DUEL"):
        s = report["suites"][cname]
        all_pos = (
            s["dec07_09_oos"]["tot"] > 0
            and s["dec10_full"]["tot"] > 0
            and s["adv_std"]["tot"] > 0
            and s["adv_plateau"]["tot"] > 0
        )
        zero_sl = (
            s["dec07_09_oos"]["sl"] == 0
            and s["dec10_full"]["sl"] == 0
            and s["adv_std"]["sl"] == 0
            and s["adv_plateau"]["sl"] == 0
        )
        low_dd = (
            s["dec07_09_oos"]["avg_dd"] <= 4.50
            and s["dec10_full"]["max_dd"] <= 5.50
            and s["dec07_09_oos"]["cvar10"] >= -4.00
            and s["adv_std"]["cvar10"] >= -7.00
        )
        s["ALL_POS"] = all_pos
        s["ZERO_SL"] = zero_sl
        s["LOW_DD"] = low_dd
        s["QUALIFIED"] = bool(all_pos and zero_sl and low_dd)
        print(f"\nKapu [{cname}]: ALL_POS={all_pos} | ZERO_SL={zero_sl} | LOW_DD={low_dd} => QUALIFIED={s['QUALIFIED']}", flush=True)

    report["elapsed_sec"] = round(time.time() - t0, 1)
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n📊 Jelentés mentve: {REPORT_PATH} | Össz futásidő: {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
