#!/usr/bin/env python3
"""
train_commander_overnight.py — Melegen indított, KL-horgonyzott autonóm éjszakai kiképzés
és 3-csatatér vak vizsga a Szárnysegéd Parancsnok (StrategicTacticNet) + Duelist V2 katonák számára.

Fő különbség a korábbi `train_lowdd_full_stack.py`-tól:
  - Produkciós súlyokról melegen indul (`warm-start`), fagyasztott KL-horgonnyal (`--kl`)
    és aktív `low_dd_mode=False` epizódokkal -> nem bénul le 0-trade bunkerbe!
  - Epizód-szintű Calmar/DD jutalomformálás (`--dd-weight`) + minimum aktivitási kapu.
  - Csak szigorú vak vizsga átmenetel esetén léptet elő és növeli a `reload_seq` értéket.
"""
import argparse
import json
import os
import shutil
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
from train_lowdd_full_stack import (
    PROD_BOX,
    PROD_META,
    PROD_RALLY,
    UNSEEN_DEC10,
    _load_duelist_weights,
    _load_meta_weights,
    eval_suite,
)

BASELINE_CACHE = "/data/LGBM_copilot/state/overnight_baseline_old_stack.json"
LOG_JSONL = "/data/LGBM_copilot/state/overnight_commander_log.jsonl"
CONFIG_PATH = "/data/LGBM_copilot/state/copilot_config.json"


def _atomic_write_json(path: str, data: dict):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def _bump_reload_seq():
    if not os.path.exists(CONFIG_PATH):
        return False
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    now_ms = int(time.time() * 1000)
    cfg["reload_seq"] = now_ms
    cfg["config_seq"] = now_ms
    _atomic_write_json(CONFIG_PATH, cfg)
    return True


def _build_blind_suites():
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
    n10 = len(tr_d10["bid"])
    dec10_wins = [(120, n10 - 60)]
    step10 = max(600, (n10 - 2400) // 7)
    for w0 in range(120, max(121, n10 - 2160), step10):
        dec10_wins.append((w0, min(n10 - 60, w0 + 2100)))

    adv_std, adv_plat = [], []
    for sd_i in range(20):
        tr_s = build_adversarial_track(n_sec=2700, seed=5000 + sd_i * 37, inject_plateau=False)
        sc_s = compute_regime_schedule_nb(tr_s["rally_score"], 0.34, 0.20, 180)
        adv_std.append((tr_s, sc_s))
        tr_p = build_adversarial_track(n_sec=2700, seed=7000 + sd_i * 37, inject_plateau=True)
        sc_p = compute_regime_schedule_nb(tr_p["rally_score"], 0.34, 0.20, 180)
        adv_plat.append((tr_p, sc_p))

    return unseen_dec07_09, (tr_d10, sc_d10, dec10_wins), adv_std, adv_plat


def evaluate_stack(label: str, wb, wr, wc, suites_tuple) -> dict:
    unseen_dec07_09, (tr_d10, sc_d10, dec10_wins), adv_std, adv_plat = suites_tuple
    print(f"\n--- {label} ---", flush=True)
    r_oos = [
        run_doctrine_episode(
            tr_p, wb, wr, sc_p, s0, s1, strat_weights=wc, step_sec=3, spread_add=sp_p,
            doctrine_mode=True, enable_scout=False, enable_open_ambush=False, enable_spike_gate=True, low_dd_mode=False,
        )
        for tr_p, sc_p, s0, s1, sp_p in unseen_dec07_09
    ]
    r_d10_full = [
        run_doctrine_episode(
            tr_d10, wb, wr, sc_d10, dec10_wins[0][0], dec10_wins[0][1], strat_weights=wc, step_sec=3,
            doctrine_mode=True, enable_scout=False, enable_open_ambush=False, enable_spike_gate=True, low_dd_mode=False,
        )
    ]
    r_d10_sl = [
        run_doctrine_episode(
            tr_d10, wb, wr, sc_d10, s0, s1, strat_weights=wc, step_sec=3,
            doctrine_mode=True, enable_scout=False, enable_open_ambush=False, enable_spike_gate=True, low_dd_mode=False,
        )
        for s0, s1 in dec10_wins[1:]
    ]
    r_adv = [
        run_doctrine_episode(
            tr_s, wb, wr, sc_s, 320, 2650, strat_weights=wc, step_sec=3, slip_add=0.04,
            doctrine_mode=True, enable_scout=False, enable_open_ambush=False, enable_spike_gate=True, low_dd_mode=False,
        )
        for tr_s, sc_s in adv_std
    ]
    r_plt = [
        run_doctrine_episode(
            tr_p, wb, wr, sc_p, 320, 2650, strat_weights=wc, step_sec=3, slip_add=0.04,
            doctrine_mode=True, enable_scout=False, enable_open_ambush=False, enable_spike_gate=True, low_dd_mode=False,
        )
        for tr_p, sc_p in adv_plat
    ]
    return {
        "dec07_09_oos": eval_suite("A) Dec07-09 OOS (30)", r_oos),
        "dec10_full": eval_suite("B1) Dec10 Full (~3.8h)", r_d10_full),
        "dec10_slices": eval_suite("B2) Dec10 Slices", r_d10_sl),
        "adv_std": eval_suite("C1) ADV Std (20)", r_adv),
        "adv_plateau": eval_suite("C2) ADV Plateau (20)", r_plt),
    }


def check_promotion_gate(s: dict) -> dict:
    checks = {
        "oos_tot_ge_110": s["dec07_09_oos"]["tot"] >= 110.0,
        "oos_avgdd_le_6": s["dec07_09_oos"]["avg_dd"] <= 6.0,
        "oos_sl_0": s["dec07_09_oos"]["sl"] == 0,
        "oos_tr_ge_100": s["dec07_09_oos"]["trades"] >= 100,
        "d10_full_pos": s["dec10_full"]["tot"] > 0.0,
        "d10_full_dd_le_14": s["dec10_full"]["max_dd"] <= 14.0,
        "d10_full_sl_0": s["dec10_full"]["sl"] == 0,
        "d10_slices_pos": s["dec10_slices"]["tot"] > 0.0,
        "d10_slices_sl_0": s["dec10_slices"]["sl"] == 0,
        "adv_std_tot_ge_40": s["adv_std"]["tot"] >= 40.0,
        "adv_std_sl_0": s["adv_std"]["sl"] == 0,
        "adv_std_tr_ge_120": s["adv_std"]["trades"] >= 120,
        "adv_plat_tot_ge_40": s["adv_plateau"]["tot"] >= 40.0,
        "adv_plat_sl_0": s["adv_plateau"]["sl"] == 0,
        "adv_plat_tr_ge_120": s["adv_plateau"]["trades"] >= 120,
    }
    return {"passed": all(checks.values()), "checks": checks}


def train_duelist_warm_kl(
    name: str,
    reg_mode: int,
    init_path: str,
    save_path: str,
    train_specs: list,
    val_specs: list,
    n_epochs: int,
    lr: float,
    kl_coef: float,
    dd_weight: float,
    seed: int,
    wt_other=None,
    wt_meta=None,
):
    dev = torch.device("cpu")
    torch.manual_seed(seed + reg_mode)
    net = InformedDuelistNet().to(dev)
    ck = torch.load(init_path, map_location="cpu", weights_only=False)
    net.load_state_dict(ck.get("model_state", ck))

    anchor = InformedDuelistNet().to(dev)
    anchor.load_state_dict({k: v.detach().clone() for k, v in net.state_dict().items()})
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    eff_train_specs = train_specs
    if reg_mode == 1:
        r_specs = [
            sp for sp in train_specs
            if int(np.sum(sp[1][sp[2]:sp[3]])) >= 120
        ]
        if len(r_specs) >= 4:
            eff_train_specs = r_specs

    def _eval_val(wt_e):
        v_pnls, v_dds, v_trs, v_rsts = [], [], [], []
        if wt_other is not None and wt_meta is not None:
            wb_ev = wt_e if reg_mode == 0 else wt_other
            wr_ev = wt_other if reg_mode == 0 else wt_e
            for v_i, (tr_d, sc_d, s_i, e_i) in enumerate(val_specs):
                is_adv_v = (tr_d is not train_specs[0][0])
                r_v = run_doctrine_episode(
                    tr_d, wb_ev, wr_ev, sc_d, s_i, e_i,
                    strat_weights=wt_meta, step_sec=3,
                    spread_add=(0.0 if is_adv_v else 0.06),
                    slip_add=(0.04 if is_adv_v else 0.02),
                    doctrine_mode=True, enable_scout=False, enable_open_ambush=False,
                    enable_spike_gate=True, low_dd_mode=False,
                )
                v_pnls.append(float(r_v["balance"])); v_dds.append(float(r_v["max_dd"]))
                v_trs.append(int(r_v["n_trades"])); v_rsts.append(int(r_v["sl_resets"]))
        else:
            for v_i, (tr_d, sc_d, s_i, e_i) in enumerate(val_specs):
                _, _, _, _, _, _, m_v = run_real_episode_nb(
                    1, reg_mode, s_i, e_i, 3,
                    tr_d["ts"], tr_d["bid"], tr_d["ask"], tr_d["spr"],
                    tr_d["r15"], tr_d["r60"], tr_d["atr_m1"], tr_d["mkt"],
                    sc_d, wt_e, wt_e, 9000 + v_i, 0,
                )
                v_pnls.append(float(m_v[0])); v_dds.append(float(m_v[1])); v_trs.append(int(m_v[2])); v_rsts.append(int(m_v[6]))
        tot_vpnl = float(np.sum(v_pnls))
        avg_vdd = float(np.mean(v_dds))
        max_vdd = float(np.max(v_dds))
        tot_trs = int(np.sum(v_trs))
        tot_rst = int(np.sum(v_rsts))
        sc_v = (-999.0 + tot_trs) if tot_trs < 20 else (tot_vpnl - (0.60 + dd_weight) * avg_vdd - 0.15 * max_vdd - 3.0 * tot_rst)
        return sc_v, tot_vpnl, avg_vdd, max_vdd, tot_trs, tot_rst

    print(f"\n🚀 [{name}] Melegindításos KL-PPO Duelist ({n_epochs} ep, specs={len(eff_train_specs)}/{len(train_specs)}, lr={lr:.1e}, kl={kl_coef}, dd={dd_weight})", flush=True)
    net.eval()
    best_score, v0_pnl, v0_add, v0_mdd, v0_tr, v0_sl = _eval_val(extract_np_weights_v2(net))
    best_met = {
        "epoch": 0,
        "val_pnl": round(v0_pnl, 2),
        "val_avg_dd": round(v0_add, 2),
        "val_max_dd": round(v0_mdd, 2),
        "val_trades": v0_tr,
        "val_resets": v0_sl,
    }
    print(f"  [{name}] ep= 0/{n_epochs} | INIT | ValPnL={v0_pnl:+6.2f}$ AvgDD={v0_add:4.2f}$ MaxDD={v0_mdd:5.2f}$ Tr={v0_tr:3d} SL={v0_sl}", flush=True)

    for ep in range(1, n_epochs + 1):
        net.eval()
        wt = extract_np_weights_v2(net)
        all_o, all_a, all_lp, all_ret, all_adv = [], [], [], [], []
        ep_pnls = []

        for w_idx, (tr_d, sc_d, s_i, e_i) in enumerate(eff_train_specs):
            if e_i - s_i < 120:
                continue
            o, a, lp, rw, val, cnt, met = run_real_episode_nb(
                0, reg_mode, s_i, e_i, 3,
                tr_d["ts"], tr_d["bid"], tr_d["ask"], tr_d["spr"],
                tr_d["r15"], tr_d["r60"], tr_d["atr_m1"], tr_d["mkt"],
                sc_d, wt, wt, seed + ep * 137 + w_idx, 0,
            )
            if cnt < 16:
                continue
            ep_pnls.append(float(met[0]))
            rw_adj = rw.copy()
            ep_dd = float(met[1])
            if ep_dd > 4.0:
                rw_adj = rw_adj - (dd_weight * (ep_dd - 4.0) / float(cnt))
            T = cnt
            gamma, lam = 0.97, 0.94
            adv = np.zeros(T, dtype=np.float32)
            gae = 0.0
            for j in range(T - 1, -1, -1):
                nv = 0.0 if j == T - 1 else float(val[j + 1])
                delta = float(rw_adj[j]) + gamma * nv - float(val[j])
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
        for _ in range(3):
            perm = torch.randperm(n_samp, device=dev)
            for b0 in range(0, n_samp, bs):
                idx = perm[b0:b0 + bs]
                logits, vp = net(O[idx])
                with torch.no_grad():
                    anc_logits, _ = anchor(O[idx])
                    anc_lp = F.log_softmax(anc_logits, dim=-1)
                logp_all = F.log_softmax(logits, dim=-1)
                probs = torch.exp(logp_all)
                nlp = logp_all.gather(1, A[idx].unsqueeze(1)).squeeze(1)
                ratio = torch.clamp(torch.exp(nlp - OLD_LP[idx]), 0.25, 3.5)
                s1 = ratio * ADV[idx]
                s2 = torch.clamp(ratio, 0.85, 1.15) * ADV[idx]
                p_loss = -torch.min(s1, s2).mean()
                v_loss = F.mse_loss(vp, RET[idx])
                ent = -(probs * logp_all).sum(dim=-1).mean()
                kl_pen = torch.sum(probs * (logp_all - anc_lp), dim=-1).mean()
                loss = p_loss + 0.5 * v_loss + kl_coef * kl_pen - 0.015 * ent
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

        if ep % 4 == 0 or ep == n_epochs:
            net.eval()
            score, tot_vpnl, avg_vdd, max_vdd, tot_trs, tot_rst = _eval_val(extract_np_weights_v2(net))
            if score > best_score:
                best_score = score
                best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                best_met = {
                    "epoch": ep,
                    "val_pnl": round(tot_vpnl, 2),
                    "val_avg_dd": round(avg_vdd, 2),
                    "val_max_dd": round(max_vdd, 2),
                    "val_trades": tot_trs,
                    "val_resets": tot_rst,
                }
            print(f"  [{name}] ep={ep:2d}/{n_epochs} | TrSum={sum(ep_pnls):+6.2f}$ | ValPnL={tot_vpnl:+6.2f}$ AvgDD={avg_vdd:4.2f}$ MaxDD={max_vdd:5.2f}$ Tr={tot_trs:3d} SL={tot_rst}", flush=True)

    torch.save({
        "model_state": best_sd,
        "arch": "InformedDuelistNet_v2",
        "obs_dim": OBS_DIM_V2,
        "act_dim": ACT_DIM_V2,
        "reg_mode": reg_mode,
        "name": name,
        "best_val": best_met,
    }, save_path)
    net.load_state_dict(best_sd)
    net.eval()
    return extract_np_weights_v2(net), best_met


def train_commander_warm_kl(
    tr_train,
    seg_starts,
    seg_ends,
    sched_tr,
    adv_train_pool,
    wt_box,
    wt_rally,
    init_path: str,
    save_path: str,
    n_epochs: int,
    lr: float,
    kl_coef: float,
    dd_weight: float,
    seed: int,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = StrategicTacticNet()
    ck = torch.load(init_path, map_location="cpu", weights_only=False)
    net.load_state_dict(ck.get("model_state", ck))

    anchor = StrategicTacticNet()
    anchor.load_state_dict({k: v.detach().clone() for k, v in net.state_dict().items()})
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    par_sigma = 0.25
    best_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}

    train_segs = [(int(s0), int(s0 + int(0.75 * (s1 - s0)))) for s0, s1 in zip(seg_starts, seg_ends) if (s1 - s0) >= 2400]
    val_segs = [(int(s0 + int(0.75 * (s1 - s0))), int(s1)) for s0, s1 in zip(seg_starts, seg_ends) if (s1 - s0) >= 2400]

    def _eval_cmdr_val(val_sw):
        v_bals, v_dds, v_rsts, v_trs = [], [], [], []
        for vs0, vs1 in val_segs:
            r = run_doctrine_episode(
                tr_train, wt_box, wt_rally, sched_tr, vs0, vs1,
                strat_weights=val_sw, step_sec=4, spread_add=0.06, slip_add=0.02,
                doctrine_mode=True, enable_scout=False, enable_open_ambush=False,
                enable_spike_gate=True, explore=False, n_rollouts=24, low_dd_mode=False,
            )
            v_bals.append(r["balance"]); v_dds.append(r["max_dd"]); v_rsts.append(r["sl_resets"]); v_trs.append(r["n_trades"])
        for av_i in range(12, 16):
            tr_av, sc_av = adv_train_pool[av_i]
            r = run_doctrine_episode(
                tr_av, wt_box, wt_rally, sc_av, 320, 2650,
                strat_weights=val_sw, step_sec=4, spread_add=0.0, slip_add=0.04,
                doctrine_mode=True, enable_scout=False, enable_open_ambush=False,
                enable_spike_gate=True, explore=False, n_rollouts=24, low_dd_mode=False,
            )
            v_bals.append(r["balance"]); v_dds.append(r["max_dd"]); v_rsts.append(r["sl_resets"]); v_trs.append(r["n_trades"])
        v_arr = np.array(v_bals, dtype=np.float64)
        v_cvar = float(np.mean(np.sort(v_arr)[:2]))
        tot_vtr = int(sum(v_trs))
        avg_vdd = float(np.mean(v_dds))
        sum_vrst = int(np.sum(v_rsts))
        sc_ep = (-999.0 + tot_vtr) if tot_vtr < 40 else (float(np.mean(v_arr)) + 0.55 * v_cvar - dd_weight * avg_vdd - 3.0 * sum_vrst)
        return sc_ep, float(np.mean(v_arr)), v_cvar, avg_vdd, tot_vtr, sum_vrst

    print(f"\n🚀 [CMDR_KL] Melegindításos KL-PPO Parancsnok ({n_epochs} ep, lr={lr:.1e}, kl={kl_coef}, dd={dd_weight})", flush=True)
    net.eval()
    best_score, v0_avg, v0_cvar, v0_dd, v0_tr, v0_rst = _eval_cmdr_val(net.extract_np_weights())
    best_met = {
        "epoch": 0,
        "val_avg": round(v0_avg, 2),
        "val_cvar": round(v0_cvar, 2),
        "val_avg_dd": round(v0_dd, 2),
        "val_trades": v0_tr,
        "val_resets": v0_rst,
    }
    print(f"  [CMDR] ep= 0/{n_epochs} | INIT     | ValAvg=${v0_avg:+5.2f} CVaR=${v0_cvar:+6.2f} AvgDD=${v0_dd:4.2f} Tr={v0_tr:3d} SL={v0_rst}", flush=True)
    for ep in range(1, n_epochs + 1):
        net.eval()
        sw = net.extract_np_weights()
        obs_all, pb_all, rpar_all, lppb_all, lppar_all, ret_all, adv_all = [], [], [], [], [], [], []
        ep_bals, ep_dds, ep_trs = [], [], []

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
                    n_rollouts=24, low_dd_mode=False,
                )
            else:
                tr_av, sc_av = adv_train_pool[(ep * 7 + k) % 12]
                res = run_doctrine_episode(
                    tr_av, wt_box, wt_rally, sc_av, 320, 2650,
                    strat_weights=sw, step_sec=4, spread_add=0.0, slip_add=0.04,
                    doctrine_mode=True, enable_scout=False, enable_open_ambush=False,
                    enable_spike_gate=True, explore=True, par_sigma=par_sigma, rng=rng,
                    n_rollouts=24, low_dd_mode=False,
                )
            if len(res["obs"]) < 12:
                continue
            ep_bals.append(res["balance"]); ep_dds.append(res["max_dd"]); ep_trs.append(res["n_trades"])
            rews = res["rews"].copy()
            vals = res["vals"]
            T = len(rews)
            if res["max_dd"] > 4.0:
                rews = rews - (dd_weight * (res["max_dd"] - 4.0) / float(max(1, T)))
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
        for _ in range(3):
            perm = torch.randperm(n_samp)
            for b0 in range(0, n_samp, bs):
                idx = perm[b0:b0 + bs]
                lg, rmu, val = net(xb[idx])
                with torch.no_grad():
                    anc_lg, anc_rmu, _ = anchor(xb[idx])
                dist = torch.distributions.Categorical(logits=lg)
                anc_dist = torch.distributions.Categorical(logits=anc_lg)
                nlp_pb = dist.log_prob(pbb[idx])
                nlp_par = -0.5 * torch.sum(((rpb[idx] - rmu) / par_sigma) ** 2, dim=-1)
                ratio = torch.exp(torch.clamp((nlp_pb + nlp_par) - (olp_pb[idx] + olp_par[idx]), -3.0, 3.0))
                s1 = ratio * advb[idx]
                s2 = torch.clamp(ratio, 0.85, 1.15) * advb[idx]
                kl_pb = torch.distributions.kl_divergence(dist, anc_dist).mean()
                kl_par = F.mse_loss(rmu, anc_rmu)
                loss = (
                    -torch.min(s1, s2).mean()
                    + 0.45 * F.mse_loss(val, rb[idx])
                    + kl_coef * (kl_pb + 0.5 * kl_par)
                    - 0.015 * dist.entropy().mean()
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

        if ep % 4 == 0 or ep == n_epochs:
            net.eval()
            sc_ep, v_avg_e, v_cvar, avg_vdd, tot_vtr, sum_vrst = _eval_cmdr_val(net.extract_np_weights())
            if sc_ep > best_score:
                best_score = sc_ep
                best_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
                best_met = {
                    "epoch": ep,
                    "val_avg": round(v_avg_e, 2),
                    "val_cvar": round(v_cvar, 2),
                    "val_avg_dd": round(avg_vdd, 2),
                    "val_trades": tot_vtr,
                    "val_resets": sum_vrst,
                }
            print(
                f"  [CMDR] ep={ep:2d}/{n_epochs} | TrAvg=${np.mean(ep_bals):+5.2f} Tr={sum(ep_trs):3d} | "
                f"ValAvg=${v_avg_e:+5.2f} CVaR=${v_cvar:+6.2f} AvgDD=${avg_vdd:4.2f} Tr={tot_vtr:3d} SL={sum_vrst}",
                flush=True,
            )

    torch.save({
        "model_state": best_sd,
        "live_updates": 0,
        "rollbacks": 0,
        "symbol": "XAUUSD",
        "doctrine_trained_on": "Overnight_WarmKL",
        "best_val": best_met,
        "ts": time.time(),
    }, save_path)
    net.load_state_dict(best_sd)
    net.eval()
    return net.extract_np_weights(), best_met


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycle", type=int, default=1)
    ap.add_argument("--stage", choices=["cmdr", "duelist", "rally", "box", "joint"], default="cmdr")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--kl", type=float, default=0.10)
    ap.add_argument("--dd-weight", type=float, default=0.15)
    ap.add_argument("--plateau-mod", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--init-box", default=PROD_BOX)
    ap.add_argument("--init-rally", default=PROD_RALLY)
    ap.add_argument("--init-meta", default=PROD_META)
    ap.add_argument("--promote", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    print(f"=== OVERNIGHT COMMANDER CYCLE {args.cycle} | stage={args.stage} | epochs={args.epochs} lr={args.lr} kl={args.kl} dd={args.dd_weight} ===", flush=True)

    raw_train = dict(np.load(CORPUS_DEC01_04))
    tr_train = build_track_features(raw_train)
    seg_starts = raw_train["seg_starts"].astype(int)
    seg_ends = raw_train["seg_ends"].astype(int)
    sched_tr = compute_regime_schedule_nb(tr_train["rally_score"], 0.34, 0.20, 180)

    # Adversarial training pool (plateau share controlled by --plateau-mod)
    adv_train_pool = []
    for ai in range(16):
        tr_at = build_adversarial_track(n_sec=2700, seed=args.seed + ai * 31, inject_plateau=(ai % max(1, args.plateau_mod) == 0))
        sc_at = compute_regime_schedule_nb(tr_at["rally_score"], 0.34, 0.20, 180)
        adv_train_pool.append((tr_at, sc_at))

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

    cand_box = f"/data/LGBM_copilot/models/cand_c{args.cycle}_duelist_box_v2.pt"
    cand_rally = f"/data/LGBM_copilot/models/cand_c{args.cycle}_duelist_rally_v2.pt"
    cand_meta = f"/data/LGBM_copilot/models/cand_c{args.cycle}_meta_strategic.pt"

    wt_box = _load_duelist_weights(args.init_box)
    wt_rally = _load_duelist_weights(args.init_rally)
    wt_meta = _load_meta_weights(args.init_meta)

    val_logs = {}
    if args.stage in ("duelist", "box", "joint"):
        wt_box, val_logs["box"] = train_duelist_warm_kl(
            f"C{args.cycle}_BOX", 0, args.init_box, cand_box, train_specs, val_specs,
            args.epochs, args.lr, args.kl, args.dd_weight, args.seed,
            wt_other=wt_rally, wt_meta=wt_meta,
        )
    if args.stage in ("duelist", "rally", "joint"):
        wt_rally, val_logs["rally"] = train_duelist_warm_kl(
            f"C{args.cycle}_RALLY", 1, args.init_rally, cand_rally, train_specs, val_specs,
            args.epochs, args.lr, args.kl, args.dd_weight, args.seed + 17,
            wt_other=wt_box, wt_meta=wt_meta,
        )
    if args.stage in ("cmdr", "joint"):
        cmdr_ep = max(12, args.epochs // 2) if args.stage == "joint" else args.epochs
        wt_meta, val_logs["cmdr"] = train_commander_warm_kl(
            tr_train, seg_starts, seg_ends, sched_tr, adv_train_pool,
            wt_box, wt_rally, args.init_meta, cand_meta,
            cmdr_ep, args.lr, args.kl, args.dd_weight, args.seed + 53,
        )

    suites_tuple = _build_blind_suites()
    if os.path.exists(BASELINE_CACHE):
        with open(BASELINE_CACHE, "r", encoding="utf-8") as f:
            old_eval = json.load(f)
    else:
        old_eval = evaluate_stack("OLD_STACK (PROD BASELINE)", _load_duelist_weights(PROD_BOX), _load_duelist_weights(PROD_RALLY), _load_meta_weights(PROD_META), suites_tuple)
        _atomic_write_json(BASELINE_CACHE, old_eval)

    cand_eval = evaluate_stack(f"CAND_CYCLE_{args.cycle}", wt_box, wt_rally, wt_meta, suites_tuple)
    gate = check_promotion_gate(cand_eval)

    promoted = False
    reloaded = False
    ts_tag = int(time.time())
    if args.promote and gate["passed"]:
        pairs = []
        if args.stage in ("duelist", "box", "joint"):
            pairs.append((cand_box, PROD_BOX))
        elif args.init_box != PROD_BOX:
            pairs.append((args.init_box, PROD_BOX))
        if args.stage in ("duelist", "rally", "joint"):
            pairs.append((cand_rally, PROD_RALLY))
        elif args.init_rally != PROD_RALLY:
            pairs.append((args.init_rally, PROD_RALLY))
        if args.stage in ("cmdr", "joint"):
            pairs.append((cand_meta, PROD_META))
        elif args.init_meta != PROD_META:
            pairs.append((args.init_meta, PROD_META))
        for src_p, dst_p in pairs:
            if os.path.exists(dst_p):
                shutil.copy2(dst_p, f"{dst_p}.bak_pre_cycle{args.cycle}_{ts_tag}")
            tmp_dst = f"{dst_p}.tmp.{os.getpid()}"
            shutil.copy2(src_p, tmp_dst)
            os.replace(tmp_dst, dst_p)
        promoted = True
        reloaded = _bump_reload_seq()
        print(f"\n🏆 [PROMOTED Cycle {args.cycle}] Új súlyok élesítve + reload_seq frissítve ({reloaded})!", flush=True)
    else:
        print(f"\n🛡️ [NOT PROMOTED Cycle {args.cycle}] Gate={gate['passed']} | Checks={gate['checks']}", flush=True)

    elapsed = round(time.time() - t0, 1)
    report_path = f"/data/LGBM_copilot/state/overnight_cycle_{args.cycle}_report.json"
    report = {
        "cycle": args.cycle,
        "timestamp": ts_tag,
        "elapsed_sec": elapsed,
        "args": vars(args),
        "val_logs": val_logs,
        "baseline_old_stack": old_eval,
        "candidate": cand_eval,
        "gate": gate,
        "promoted": promoted,
        "reload_seq_bumped": reloaded,
    }
    _atomic_write_json(report_path, report)
    with open(LOG_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "cycle": args.cycle,
            "ts": ts_tag,
            "stage": args.stage,
            "elapsed_sec": elapsed,
            "promoted": promoted,
            "gate_passed": gate["passed"],
            "oos_tot": cand_eval["dec07_09_oos"]["tot"],
            "oos_dd": cand_eval["dec07_09_oos"]["avg_dd"],
            "d10_full": cand_eval["dec10_full"]["tot"],
            "d10_sl": cand_eval["dec10_slices"]["tot"],
            "adv_std": cand_eval["adv_std"]["tot"],
            "adv_plt": cand_eval["adv_plateau"]["tot"],
        }) + "\n")
    print(f"📊 Riport mentve: {report_path} ({elapsed}s)", flush=True)


if __name__ == "__main__":
    main()
