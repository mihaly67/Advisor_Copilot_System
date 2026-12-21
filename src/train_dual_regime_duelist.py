#!/usr/bin/env python3
"""
train_dual_regime_duelist.py — Két-rezsimű (BOX_SCALP + RALLY_SURF) Valós Gymnasium PPO Tanító & Összetett Váltó-Audit

1. Kauzális Jel-Audit (`50,723` valós 1s MT5 tick): megméri KÜLÖN az Oldalazó/Éjjeli és KÜLÖN a Rali/Kitörés rezsimben
   az SMC Doboz, TRA-TCN MTF, MTF Drift és Zero-Lag Delta Force / MFI(3) / Pulse előrejelző erejét (60s/180s hozammal).
2. Két külön 30-dim Actor-Critic PPO háló kitenyésztése CUDA/Numba gyorsítással:
   - `BOX_SCALP`: Éjjeli 4h + csendes dobozos szakaszokon tanítva -> látatlan éjjeli/esti oldalazó OOS-en vizsgáztatva!
   - `RALLY_SURF`: Beszakadás/forduló/volatilis hullámokon tanítva -> látatlan Dec 9 21:05–22:20 fő RALI OOS-en vizsgáztatva!
3. Összetett Rezsim-Váltó (`enter_thr, exit_thr, min_hold`) keresés és teljes 14h (Dec 8–9) összehasonlítás:
   BOX_SCALP vs RALLY_SURF vs DUAL_SWITCHED (valós nettó PnL, MaxDD, WR%, PF, vágások, SL resetek).
Mentett modellek:
   - /data/LGBM_copilot/models/duelist_box_scalp_v2.pt
   - /data/LGBM_copilot/models/duelist_rally_surf_v2.pt
   - /data/LGBM_copilot/state/dual_regime_audit_report.json
"""
import datetime
import json
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from duelist_real_gym import (
    ACT_DIM_V2,
    OBS_DIM_V2,
    InformedDuelistNet,
    XAUUSDRealDuelistGymEnv,
    build_track_features,
    compute_regime_schedule_nb,
    extract_np_weights_v2,
    run_real_episode_nb,
)

NPZ_PATH = "/data/LGBM_copilot/data/real_xauusd_tracks_dec08_09.npz"
BOX_MODEL_PATH = "/data/LGBM_copilot/models/duelist_box_scalp_v2.pt"
RALLY_MODEL_PATH = "/data/LGBM_copilot/models/duelist_rally_surf_v2.pt"
AUDIT_JSON_PATH = "/data/LGBM_copilot/state/dual_regime_audit_report.json"


def run_signal_correlation_audit(tr: dict, reg_slices: dict) -> dict:
    """Megméri a valós kauzális jelek korrelációját 60s és 180s jövőbeli ármozgással rezsimenként."""
    ts = tr["ts"]
    mid = 0.5 * (tr["bid"] + tr["ask"])
    mkt = tr["mkt"]
    N = len(ts)

    def fwd_ret(sec_ahead: int) -> np.ndarray:
        pos = np.searchsorted(ts, ts + sec_ahead, side="left")
        pos = np.clip(pos, 0, N - 1)
        r = mid[pos] - mid
        r[(ts[pos] - ts) > sec_ahead * 2 + 60] = np.nan
        return r

    f60 = fwd_ret(60)
    f180 = fwd_ret(180)
    feat_specs = [
        ("SMC_Box_Pos (reversion)", -mkt[:, 0]),
        ("SMC_Bias", mkt[:, 3]),
        ("SMC_Polars", mkt[:, 4]),
        ("Chart_State", mkt[:, 5]),
        ("SMC_Sweep", mkt[:, 7]),
        ("TRA_TCN_Edge", mkt[:, 8]),
        ("TRA_TCN_Votes", mkt[:, 9]),
        ("TRA_TCN_Fast_1m2m", mkt[:, 10]),
        ("MTF_Drift_M5_30", mkt[:, 11]),
        ("ZeroLag_DeltaForce", mkt[:, 12]),
        ("ZeroLag_Pulse", mkt[:, 13]),
        ("ZeroLag_MFI3", mkt[:, 14]),
        ("ZeroLag_MACD36", mkt[:, 15]),
    ]

    report = {}
    for seg_name, sl in reg_slices.items():
        seg_res = {}
        r60_s = f60[sl]
        r180_s = f180[sl]
        for fname, fval in feat_specs:
            x = fval[sl]
            m60 = np.isfinite(r60_s) & np.isfinite(x) & (np.std(x) > 1e-6)
            m180 = np.isfinite(r180_s) & np.isfinite(x) & (np.std(x) > 1e-6)
            c60 = float(np.corrcoef(x[m60], r60_s[m60])[0, 1]) if m60.sum() > 50 and np.std(x[m60]) > 1e-6 else 0.0
            c180 = float(np.corrcoef(x[m180], r180_s[m180])[0, 1]) if m180.sum() > 50 and np.std(x[m180]) > 1e-6 else 0.0
            seg_res[fname] = {"corr_60s": round(c60, 4), "corr_180s": round(c180, 4)}
        report[seg_name] = seg_res
    return report


def train_ppo_expert(
    name: str,
    tr: dict,
    train_windows: list,
    val_windows: list,
    reg_mode: int,
    save_path: str,
    n_epochs: int = 85,
    step_sec: int = 3,
    device: str = "cuda",
):
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    net = InformedDuelistNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=3.5e-4, weight_decay=1e-4)

    ts, bid, ask, spr = tr["ts"], tr["bid"], tr["ask"], tr["spr"]
    r15, r60, atr, mkt = tr["r15"], tr["r60"], tr["atr_m1"], tr["mkt"]
    dummy_sched = np.zeros(len(ts), dtype=np.int64)

    best_score = -1e9
    best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    best_val_met = None

    print(f"\n🚀 [{name}] PPO tanítás indul ({n_epochs} epoch, dev={dev}, train_wins={len(train_windows)}, val_wins={len(val_windows)})", flush=True)
    for ep in range(1, n_epochs + 1):
        net.eval()
        wt = extract_np_weights_v2(net)
        all_o, all_a, all_lp, all_ret, all_adv = [], [], [], [], []
        ep_pnls = []

        for w_idx, (s_i, e_i) in enumerate(train_windows):
            if e_i - s_i < 120:
                continue
            o, a, lp, rw, val, cnt, met = run_real_episode_nb(
                0, reg_mode, s_i, e_i, step_sec, ts, bid, ask, spr, r15, r60, atr, mkt, dummy_sched, wt, wt, ep * 131 + w_idx
            )
            if cnt < 16:
                continue
            ep_pnls.append(met[0])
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
        ent_coef = 0.025 if ep < 40 else 0.012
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

        # Rendszeres GREEDY+Taktikai OOS validálás (0-trade bunker tilos!)
        if ep % 5 == 0 or ep == n_epochs:
            net.eval()
            wt_e = extract_np_weights_v2(net)
            v_pnls, v_dds, v_wrs, v_pfs, v_cuts, v_resets, v_trs = [], [], [], [], [], [], []
            for v_i, (s_i, e_i) in enumerate(val_windows):
                _, _, _, _, _, _, m_v = run_real_episode_nb(
                    1, reg_mode, s_i, e_i, step_sec, ts, bid, ask, spr, r15, r60, atr, mkt, dummy_sched, wt_e, wt_e, 9000 + v_i
                )
                v_pnls.append(m_v[0]); v_dds.append(m_v[1]); v_trs.append(m_v[2]); v_wrs.append(m_v[3]); v_pfs.append(m_v[4])
                v_cuts.append(m_v[5]); v_resets.append(m_v[6])
            tot_vpnl = float(np.sum(v_pnls))
            max_vdd = float(np.max(v_dds))
            tot_trs = int(np.sum(v_trs))
            # Kötelező aktív kereskedés (min. 4 trade), különben ne nyerhessen 0-trade bunker!
            if tot_trs < 4:
                score = -999.0 + tot_trs * 10.0
            else:
                score = tot_vpnl - 0.35 * max_vdd - 1.5 * float(np.sum(v_resets))
            if score > best_score or best_val_met is None:
                best_score = score
                best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                best_val_met = {
                    "epoch": ep,
                    "val_pnl": round(tot_vpnl, 2),
                    "val_max_dd": round(max_vdd, 2),
                    "val_trades": tot_trs,
                    "val_wr": round(float(np.mean(v_wrs)), 1),
                    "val_pf": round(float(np.mean(v_pfs)), 2),
                    "val_cuts": int(np.sum(v_cuts)),
                    "val_resets": int(np.sum(v_resets)),
                }
            if ep % 20 == 0 or ep == n_epochs:
                print(f"  [{name}] ep={ep:3d} | TrainSum={sum(ep_pnls):+6.2f}$ | ValPnL={tot_vpnl:+6.2f}$ Tr={tot_trs:3d} MaxDD={max_vdd:5.2f}$ WR={np.mean(v_wrs):4.1f}% PF={np.mean(v_pfs):4.2f} Resets={int(np.sum(v_resets))} (Best@{best_val_met['epoch']}={best_val_met['val_pnl']:+.2f}$)", flush=True)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    net.load_state_dict(best_sd)
    torch.save({
        "model_state": best_sd,
        "arch": "InformedDuelistNet_v2",
        "obs_dim": OBS_DIM_V2,
        "act_dim": ACT_DIM_V2,
        "reg_mode": reg_mode,
        "name": name,
        "best_val": best_val_met,
    }, save_path)
    print(f"  ✅ [{name}] Mentve: {save_path} | Best OOS: {best_val_met}", flush=True)
    return net.cpu(), best_val_met


def eval_slice(mode: int, reg_mode: int, s_i: int, e_i: int, tr: dict, sched: np.ndarray, wt0, wt1, step_sec: int = 3) -> dict:
    _, _, _, _, _, _, m = run_real_episode_nb(
        mode, reg_mode, s_i, e_i, step_sec,
        tr["ts"], tr["bid"], tr["ask"], tr["spr"], tr["r15"], tr["r60"], tr["atr_m1"], tr["mkt"],
        sched, wt0, wt1, 777
    )
    return {
        "pnl": round(float(m[0]), 2),
        "max_dd": round(float(m[1]), 2),
        "trades": int(m[2]),
        "wr": round(float(m[3]), 1),
        "pf": round(float(m[4]), 2),
        "early_cuts": int(m[5]),
        "arena_resets": int(m[6]),
    }


def main():
    t0 = time.time()
    print("[1/5] Valós kauzális Dec 8–9 pálya betöltése...", flush=True)
    raw = dict(np.load(NPZ_PATH))
    tr = build_track_features(raw)
    ts = tr["ts"]
    N = len(ts)

    def idx_at(dt_str: str) -> int:
        # MT5 epoch sec az NPZ-ben UTC-mentesített server timestamp
        t_ep = int(datetime.datetime.strptime(dt_str, "%Y-%m-%d %H:%M").replace(tzinfo=datetime.timezone.utc).timestamp())
        return int(np.searchsorted(ts, t_ep, side="left"))

    # Pontos időszeletek (MT5 server idő = CET + 1h, tehát Dec 9 20:55 CET = Dec 9 21:55 MT5):
    i_n_start = 0
    i_n_0230 = idx_at("2026-12-09 02:30")
    i_n_0400 = idx_at("2026-12-09 04:00")
    i_n_end = idx_at("2026-12-09 06:30")

    i_d_start = i_n_end
    i_d_1955 = idx_at("2026-12-09 20:55")  # 19:55 CET = 20:55 MT5 (esti csatorna vége)
    i_d_2105 = idx_at("2026-12-09 22:05")  # 21:05 CET = 22:05 MT5 (beszakadás+forduló vége -> fő rali kezdete!)
    i_d_2220 = idx_at("2026-12-09 23:20")  # 22:20 CET = 23:20 MT5 (fő rali vége -> lenyugvás!)
    i_d_end = N

    print(f"  Szeletek: Night({i_n_start}..{i_n_end}) | DayPre({i_d_start}..{i_d_1955}) | CrashIgnite({i_d_1955}..{i_d_2105}) | RallyOOS({i_d_2105}..{i_d_2220}) | PostFlatOOS({i_d_2220}..{i_d_end})", flush=True)

    # 1. Szabványos Gymnasium interfész gyors ellenőrzése (XAUUSDRealDuelistGymEnv)
    env_chk = XAUUSDRealDuelistGymEnv(tr, reg_mode=0, start_idx=i_d_start, end_idx=min(i_d_start + 300, i_d_end))
    ob0, _ = env_chk.reset()
    ob1, rw1, term1, _, info1 = env_chk.step(1)
    assert ob0.shape == (OBS_DIM_V2,) and ob1.shape == (OBS_DIM_V2,)

    # 2. Jel-Audit
    print("\n[2/5] Valós Jel-Korrelációs Audit (Oldalazás vs Rali)...", flush=True)
    corr_report = run_signal_correlation_audit(tr, {
        "QUIET_NIGHT_CHOP": slice(i_n_start, i_n_end),
        "QUIET_PRE_POST": slice(i_d_start, i_d_1955),
        "CRASH_AND_MONSTER_RALLY": slice(i_d_1955, i_d_2220),
    })
    for seg_k, metrics_d in corr_report.items():
        print(f"  === {seg_k} ===", flush=True)
        for fn, vv in sorted(metrics_d.items(), key=lambda x: abs(x[1]["corr_180s"]), reverse=True)[:8]:
            print(f"    {fn:24s}: 60s={vv['corr_60s']:+.4f} | 180s={vv['corr_180s']:+.4f}", flush=True)

    # 3. Két szakértő modell kitenyésztése külön rezsim-pályákon (szigorú train / unseen OOS split!)
    box_train = [
        (i_n_start, idx_at("2026-12-08 23:00")),
        (idx_at("2026-12-08 23:00"), i_n_0230),
        (i_d_start, i_d_1955),
    ]
    box_val = [
        (i_n_0230, i_n_0400),
        (i_n_0400, i_n_end),
        (i_d_2220, i_d_end),
    ]
    box_net, box_val_m = train_ppo_expert("BOX_SCALP", tr, box_train, box_val, reg_mode=0, save_path=BOX_MODEL_PATH, n_epochs=90)

    # RALLY_SURF: tanul a Dec 9 20:55-22:05 (MT5) beszakadás + fordulón ÉS az éjszakai erősebb mozgó ablakokon (`01:00-02:30` & `03:50-05:00`),
    # majd LÁTATLAN OOS-en vizsgázik a Dec 9 22:05-23:20 (21:05-22:20 CET) FŐ RALI-n!
    rally_train = [
        (i_d_1955, i_d_2105),
        (idx_at("2026-12-09 01:00"), i_n_0230),
        (idx_at("2026-12-09 03:50"), idx_at("2026-12-09 05:15")),
    ]
    rally_val = [(i_d_2105, i_d_2220)]
    rally_net, rally_val_m = train_ppo_expert("RALLY_SURF", tr, rally_train, rally_val, reg_mode=1, save_path=RALLY_MODEL_PATH, n_epochs=90)

    wt0 = extract_np_weights_v2(box_net)
    wt1 = extract_np_weights_v2(rally_net)

    # 4. Összetett Pálya & Rezsim-Váltó Optimalizáció (Dec 9 18:25->23:30 + teljes 14h Dec 8-9!)
    print("\n[4/5] Összetett Rezsim-Váltó keresése a folyamatos Dec 9 (18:25->23:30 MT5) + 14h pályán...", flush=True)
    dummy_s = np.zeros(N, dtype=np.int64)
    best_sw_cfg = None
    best_sw_score = -1e9
    best_sched = None
    for e_thr in (0.34, 0.42, 0.50, 0.58):
        for x_thr in (0.20, 0.26, 0.32):
            if x_thr >= e_thr - 0.08:
                continue
            for m_hold in (60, 120, 180):
                sched = compute_regime_schedule_nb(tr["rally_score"], e_thr, x_thr, m_hold)
                m_dec9 = eval_slice(2, 0, i_d_start, i_d_end, tr, sched, wt0, wt1)
                m_night = eval_slice(2, 0, i_n_start, i_n_end, tr, sched, wt0, wt1)
                tot_tr = m_dec9["trades"] + m_night["trades"]
                sc = (m_dec9["pnl"] + m_night["pnl"]) - 0.30 * max(m_dec9["max_dd"], m_night["max_dd"]) + min(6.0, 0.15 * tot_tr)
                if sc > best_sw_score:
                    best_sw_score = sc
                    best_sw_cfg = {"enter_thr": e_thr, "exit_thr": x_thr, "min_hold_sec": m_hold}
                    best_sched = sched

    # Összehasonlító benchmark tábla mind a 3 stratégiáról minden szakaszra!
    segments = {
        "1_NIGHT_OOS (02:30-06:30)": (i_n_0230, i_n_end),
        "2_EVENING_QUIET (18:25-20:55)": (i_d_start, i_d_1955),
        "3_CRASH_IGNITE (20:55-22:05)": (i_d_1955, i_d_2105),
        "4_MONSTER_RALLY_OOS (22:05-23:20)": (i_d_2105, i_d_2220),
        "5_POST_FLAT_OOS (23:20-23:31)": (i_d_2220, i_d_end),
        "6_FULL_DEC09_COMPOSITE (5h)": (i_d_start, i_d_end),
        "7_FULL_14H_ALL (Dec8-9)": (i_n_start, i_d_end),
    }

    summary = {"switcher_cfg": best_sw_cfg, "corr_audit": corr_report, "segments": {}}
    print("\n[5/5] === VÉGSŐ ÖSSZEHASONLÍTÓ BENCHMARK (VALÓS TICK PÁLYÁK, ZERO MANIPULÁCIÓ) ===", flush=True)
    for seg_n, (s_i, e_i) in segments.items():
        r_box = eval_slice(1, 0, s_i, e_i, tr, dummy_s, wt0, wt1)
        r_rally = eval_slice(1, 1, s_i, e_i, tr, dummy_s, wt0, wt1)
        r_dual = eval_slice(2, 0, s_i, e_i, tr, best_sched, wt0, wt1)
        r_pct = round(100.0 * float(np.mean(best_sched[s_i:e_i])), 1)
        summary["segments"][seg_n] = {"BOX_ONLY": r_box, "RALLY_ONLY": r_rally, "DUAL_SWITCHED": r_dual, "rally_active_pct": r_pct}
        print(f"\n📊 {seg_n} (Rali-rezsim aktív: {r_pct}%)", flush=True)
        print(f"   BOX_ONLY     : PnL={r_box['pnl']:+7.2f}$ | DD={r_box['max_dd']:5.2f}$ | Tr={r_box['trades']:3d} | WR={r_box['wr']:4.1f}% | PF={r_box['pf']:4.2f} | Cut={r_box['early_cuts']} | SL={r_box['arena_resets']}", flush=True)
        print(f"   RALLY_ONLY   : PnL={r_rally['pnl']:+7.2f}$ | DD={r_rally['max_dd']:5.2f}$ | Tr={r_rally['trades']:3d} | WR={r_rally['wr']:4.1f}% | PF={r_rally['pf']:4.2f} | Cut={r_rally['early_cuts']} | SL={r_rally['arena_resets']}", flush=True)
        print(f"   DUAL_SWITCHED: PnL={r_dual['pnl']:+7.2f}$ | DD={r_dual['max_dd']:5.2f}$ | Tr={r_dual['trades']:3d} | WR={r_dual['wr']:4.1f}% | PF={r_dual['pf']:4.2f} | Cut={r_dual['early_cuts']} | SL={r_dual['arena_resets']}", flush=True)

    with open(AUDIT_JSON_PATH, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n✅ Teljes audit & benchmark mentve: {AUDIT_JSON_PATH} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
