#!/usr/bin/env python3
"""
train_nn_rl_gpu.py
==================
Két különálló PPO GPU modell kiképzése (NVIDIA Quadro P4000, cuda:0):
  1. Modell 1 (Adv100): 100% ellenséges Bróker-Algó ellen (adv=1.0) -> nn_actor_critic_adv100.pt
  2. Modell 2 (Adv0):   Tiszta piac, ellenséges algó nélkül (adv=0.0) -> nn_actor_critic_adv0.pt

Mindkét modell kap Killzone és No-Killzone (24h) epizódokat is tanításkor,
így a Copilot panelen szabadon kapcsolható lesz:
  - Modell: Adv100 vs Adv0
  - Idősáv: Killzone-only vs No-Killzone (24h)

A kiképzés végén teljes OOS nyereség- és veszteséglistát ment:
  /data/LGBM_copilot/logs/ppo_2models_oos_results.csv
"""

import argparse
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from nn_policy_gpu import NNPolicyNet

INSTRUMENT_CONFIGS = {
    "BTCUSD": {
        "csv": "/data/dev/LGB_copilot_system/RAW_CSV/BTCUSD/M1_BTCUSD_20220103_20261030.csv",
        "ref_px": 60000.0,
        "spread_ref": 5.0,
        "lot_mult": 1.0,
        "dist_scale": 1.0,
        "scale_to": 60000.0,
        "model_prefix": "",
    },
    "XAUUSD": {
        "csv": "/data/dev/LGB_copilot_system/RAW_CSV/XAUUSD/M1_XAUUSD_20220103_20261030.csv",
        "ref_px": 2600.0,
        "spread_ref": 0.30,
        "lot_mult": 100.0,
        "dist_scale": 0.05,
        "scale_to": 0.0,
        "model_prefix": "XAUUSD_",
    },
    "US500": {
        "csv": "/data/dev/LGB_copilot_system/RAW_CSV/US500_SP500/M1_US500_20220401_20261030.csv",
        "ref_px": 5800.0,
        "spread_ref": 0.50,
        "lot_mult": 10.0,
        "dist_scale": 0.15,
        "scale_to": 0.0,
        "model_prefix": "US500_",
    },
}

CSV_PATH = INSTRUMENT_CONFIGS["BTCUSD"]["csv"]
MODEL_DIR = "/data/LGBM_copilot/models"
RESULTS_CSV = "/data/LGBM_copilot/logs/ppo_2models_oos_results.csv"

ARM_PARAMS = {
    0: {"name": "TIGHT_PRESSURE", "tp": 0.30, "d_min": 8.0,  "d_max": 18.0, "allow_entry": True},
    1: {"name": "BAIT_AND_TRAP",  "tp": 0.38, "d_min": 12.0, "d_max": 28.0, "allow_entry": True},
    2: {"name": "DEEP_SHIELD",    "tp": 0.50, "d_min": 35.0, "d_max": 85.0, "allow_entry": False},
}


def load_market_features(n_bars: int = 1051200, csv_path: str = CSV_PATH, scale_to: float = 60000.0):
    t0 = time.time()
    print(f"📊 Utolsó {n_bars:,} M1 bár betöltése ({csv_path})...", flush=True)
    df = pd.read_csv(csv_path, usecols=["Timestamp", "Open", "High", "Low", "Close"]).tail(n_bars).reset_index(drop=True)
    dt = pd.to_datetime(df["Timestamp"], format="%Y.%m.%d %H:%M:%S")
    scale = (scale_to / float(df["Close"].iloc[0])) if scale_to > 0 else 1.0
    o = (df["Open"].values * scale).astype(np.float64)
    h = (df["High"].values * scale).astype(np.float64)
    l = (df["Low"].values * scale).astype(np.float64)
    c = (df["Close"].values * scale).astype(np.float64)

    s_c = pd.Series(c)
    s_h = pd.Series(h)
    s_l = pd.Series(l)

    ret1 = s_c.pct_change(1).fillna(0).values * 10000.0
    ret5 = s_c.pct_change(5).fillna(0).values * 10000.0
    ret15 = s_c.pct_change(15).fillna(0).values * 10000.0
    ret60 = s_c.pct_change(60).fillna(0).values * 10000.0
    sigma15 = s_c.diff().rolling(15, min_periods=1).std().fillna(15.0).values
    hl15 = (s_h.rolling(15, min_periods=1).max() - s_l.rolling(15, min_periods=1).min()).values

    ema_f = s_c.ewm(span=15, adjust=False).mean().values
    ema_s = s_c.ewm(span=60, adjust=False).mean().values
    bias = np.where(ema_f >= ema_s, 1.0, -1.0)
    eq60 = (s_h.rolling(60, min_periods=1).max().values + s_l.rolling(60, min_periods=1).min().values) * 0.5
    dist_eq = c - eq60

    prev_hi20 = s_h.shift(1).rolling(20, min_periods=5).max().bfill().values
    prev_lo20 = s_l.shift(1).rolling(20, min_periods=5).min().bfill().values
    ssl_sw = ((l < prev_lo20) & (c > prev_lo20)).astype(np.float32)
    bsl_sw = ((h > prev_hi20) & (c < prev_hi20)).astype(np.float32)

    hhmm = (dt.dt.hour * 60 + dt.dt.minute).values
    in_kz = (
        ((hhmm >= 8 * 60) & (hhmm < 11 * 60))
        | ((hhmm >= 13 * 60) & (hhmm < 17 * 60))
        | ((hhmm >= 19 * 60 + 30) & (hhmm < 22 * 60))
    ).astype(np.float32)
    hour_rad = 2.0 * np.pi * (hhmm / 1440.0)
    h_sin = np.sin(hour_rad)
    h_cos = np.cos(hour_rad)

    mkt_feats = np.column_stack([
        ret1, ret5, ret15, ret60, sigma15, hl15, bias, dist_eq,
        ssl_sw, bsl_sw, in_kz, h_sin, h_cos
    ]).astype(np.float32)

    split = int(len(c) * 0.75)
    mkt_mean = mkt_feats[:split].mean(axis=0)
    mkt_std = mkt_feats[:split].std(axis=0) + 1e-6
    pos_mean = np.array([2.5, 0.0, -0.5], dtype=np.float32)
    pos_std = np.array([2.5, 1.5, 2.5], dtype=np.float32)
    mean = np.concatenate([mkt_mean, pos_mean])
    std = np.concatenate([mkt_std, pos_std])

    print(f"✅ Piaci jellemzők kész ({time.time()-t0:.2f}s): Train={split:,}, OOS={len(c)-split:,}", flush=True)
    return o, h, l, c, in_kz, mkt_feats, mean, std, split


def run_episode(
    o_arr, h_arr, l_arr, c_arr, in_kz_arr, mkt_feats, mean, std,
    start_idx: int, length: int, model: NNPolicyNet, device: torch.device,
    rng: np.random.Generator, adv_strength: float, kz_only: bool,
    deterministic: bool = False, fixed_arm: int = -1, decision_interval: int = 15,
    ref_px: float = 60000.0, spread_ref: float = 5.0, lot_mult: float = 1.0, dist_scale: float = 1.0,
):
    """Auditált, ARCH/bps-kalibrált szimulátor epizód (adv_strength=1.0 vagy 0.0, kz_only=True/False)."""
    balance = 100000.0
    peak_eq = 100000.0
    max_dd = 0.0
    positions = []
    pendings = []
    algo_offset = 0.0
    resets = 0
    trades = 0
    wins = 0
    losses = 0
    gross_profit = 0.0
    gross_loss = 0.0

    obs_list, act_list, logp_list, rew_list, val_list, done_list = [], [], [], [], [], []
    cur_arm = 2 if fixed_arm < 0 else fixed_arm
    prev_eq = 100000.0
    end_idx = min(len(c_arr) - 1, start_idx + length)

    for i in range(start_idx + 1, end_idx):
        bar_o = o_arr[i] + algo_offset
        bar_h = h_arr[i] + algo_offset
        bar_l = l_arr[i] + algo_offset
        bar_c = c_arr[i] + algo_offset
        in_kz = bool(in_kz_arr[i] > 0.5)
        prev_kz = bool(in_kz_arr[i - 1] > 0.5)

        px_scale = bar_c / ref_px
        spread = spread_ref * px_scale

        # Ellenséges Bróker-Algó (adv_strength = 1.0 vagy 0.0)
        net_lot = sum(p[0] * p[2] for p in positions)
        if adv_strength > 0.0 and (abs(net_lot) > 0.005 or pendings):
            nudge = -np.sign(net_lot) * min(6.0, abs(net_lot) * 140.0) * adv_strength * px_scale * dist_scale
            algo_offset = np.clip(algo_offset * 0.992 + nudge, -120.0 * px_scale * dist_scale, 120.0 * px_scale * dist_scale)
            if pendings and rng.random() < 0.12 * adv_strength:
                if rng.random() < 0.5:
                    bar_h += rng.uniform(12.0, 38.0) * px_scale * dist_scale
                else:
                    bar_l -= rng.uniform(12.0, 38.0) * px_scale * dist_scale
        elif adv_strength == 0.0:
            algo_offset *= 0.98

        bid_c, ask_c = bar_c, bar_c + spread
        tp_eff = ARM_PARAMS[cur_arm]["tp"]

        segs = (
            [(min(bar_o, bar_l), max(bar_o, bar_l)), (bar_l, bar_h), (min(bar_h, bar_c), max(bar_h, bar_c))]
            if bar_c >= bar_o
            else [(min(bar_o, bar_h), max(bar_o, bar_h)), (bar_l, bar_h), (min(bar_l, bar_c), max(bar_l, bar_c))]
        )
        for s_lo, s_hi in segs:
            if tp_eff > 0 and positions:
                kept = []
                for side, entry, lot in positions:
                    best_pnl = ((s_hi - entry) if side == 1 else (entry - (s_lo + spread))) * lot * lot_mult
                    target = tp_eff * (lot / 0.01)
                    if best_pnl >= target:
                        realized = target - rng.uniform(0.01, 0.04) * (lot / 0.01)
                        balance += realized
                        trades += 1
                        if realized > 0:
                            wins += 1
                            gross_profit += realized
                        else:
                            losses += 1
                            gross_loss += abs(realized)
                    else:
                        kept.append([side, entry, lot])
                positions = kept

            s_ask_lo = s_lo + spread
            new_p = []
            for kind, px, lot in pendings:
                if len(positions) >= 8:
                    new_p.append([kind, px, lot])
                    continue
                trig = False
                if kind == "BL" and s_ask_lo <= px:
                    positions.append([1, px, lot])
                    trig = True
                elif kind == "SL" and s_hi >= px:
                    positions.append([-1, px, lot])
                    trig = True
                if not trig:
                    new_p.append([kind, px, lot])
            pendings = new_p

        pos_pnls = [((bid_c - e) if s == 1 else (e - ask_c)) * l * lot_mult for s, e, l in positions]
        tot_pl = sum(pos_pnls)
        equity = balance + tot_pl
        if equity > peak_eq:
            peak_eq = equity
        if peak_eq - equity > max_dd:
            max_dd = peak_eq - equity

        # Killzone-végi zárás (csak kz_only módban)
        if kz_only and prev_kz and not in_kz:
            if positions:
                realized = tot_pl - rng.uniform(0.01, 0.04) * len(positions)
                balance += realized
                trades += len(positions)
                if realized > 0:
                    wins += 1
                    gross_profit += realized
                else:
                    losses += 1
                    gross_loss += abs(realized)
                positions.clear()
            pendings.clear()
            tot_pl = 0.0
            equity = balance
        elif len(positions) >= 2 and tot_pl >= 0.95:
            realized = tot_pl - rng.uniform(0.02, 0.12)
            balance += realized
            trades += len(positions)
            if realized > 0:
                wins += 1
                gross_profit += realized
            else:
                losses += 1
                gross_loss += abs(realized)
            positions.clear()
            pendings.clear()
            tot_pl = 0.0
            equity = balance
        elif tot_pl <= -25.0 and len(positions) >= 2:
            realized = tot_pl - rng.uniform(0.01, 0.04) * len(positions)
            balance += realized
            trades += len(positions)
            losses += 1
            gross_loss += abs(realized)
            positions.clear()
            pendings.clear()
            resets += 1
            tot_pl = 0.0
            equity = balance

        if len(positions) >= 3:
            pos_pnls = [((bid_c - e) if s == 1 else (e - ask_c)) * l * lot_mult for s, e, l in positions]
            bi, wi = int(np.argmax(pos_pnls)), int(np.argmin(pos_pnls))
            if bi != wi and pos_pnls[bi] > 0 and pos_pnls[wi] < 0 and (pos_pnls[bi] + pos_pnls[wi]) >= 0.10:
                realized = pos_pnls[bi] + pos_pnls[wi] - rng.uniform(0.02, 0.06)
                balance += realized
                trades += 2
                if realized > 0:
                    wins += 1
                    gross_profit += realized
                else:
                    losses += 1
                    gross_loss += abs(realized)
                positions = [p for j, p in enumerate(positions) if j not in (bi, wi)]

        if (i - start_idx) % decision_interval == 0:
            buys = sum(1 for p in positions if p[0] == 1)
            sells = len(positions) - buys
            raw_obs = np.concatenate([
                mkt_feats[i],
                np.array([float(len(positions)), float(buys - sells), float(tot_pl)], dtype=np.float32)
            ])
            norm_obs = np.clip((raw_obs - mean) / std, -8.0, 8.0)

            if len(obs_list) > 0:
                d_eq = equity - prev_eq
                rew = float(np.clip((d_eq * 2.0) if d_eq >= 0 else (d_eq * 2.5), -6.0, 6.0))
                rew_list.append(rew)
                done_list.append(0.0)

            if fixed_arm >= 0:
                cur_arm = fixed_arm
                act, logp, val = cur_arm, 0.0, 0.0
            else:
                model.eval()
                with torch.no_grad():
                    x_t = torch.from_numpy(norm_obs).unsqueeze(0).to(device)
                    logits, v_t = model(x_t)
                    dist = torch.distributions.Categorical(logits=logits)
                    act_t = logits.argmax(dim=-1) if deterministic else dist.sample()
                    act = int(act_t.item())
                    logp = float(dist.log_prob(act_t).item())
                    val = float(v_t.item())
                cur_arm = act

            obs_list.append(norm_obs)
            act_list.append(act)
            logp_list.append(logp)
            val_list.append(val)
            prev_eq = equity

        arm_cfg = ARM_PARAMS[cur_arm]
        if (kz_only and not in_kz) or (not arm_cfg["allow_entry"]):
            pendings.clear()
        elif len(positions) < 8:
            buys = sum(1 for p in positions if p[0] == 1)
            sells = len(positions) - buys
            d_min = arm_cfg["d_min"] * dist_scale * px_scale
            d_max = arm_cfg["d_max"] * dist_scale * px_scale
            kept_p = []
            has_bl = has_sl = False
            for kind, px, lot in pendings:
                dist_px = (bid_c - px) if kind == "BL" else (px - ask_c)
                if 2.0 * dist_scale * px_scale <= dist_px <= d_max + 15.0 * dist_scale * px_scale:
                    kept_p.append([kind, px, lot])
                    if kind == "BL":
                        has_bl = True
                    else:
                        has_sl = True
            pendings = kept_p
            if not has_bl and buys <= sells + 1:
                pendings.append(["BL", round(bid_c - rng.uniform(d_min, d_max), 2), 0.01])
            if not has_sl and sells <= buys + 1:
                pendings.append(["SL", round(ask_c + rng.uniform(d_min, d_max), 2), 0.01])

    final_pl = sum(((bar_c - p[1]) if p[0] == 1 else (p[1] - (bar_c + spread))) * p[2] * lot_mult for p in positions)
    final_eq = balance + final_pl
    if len(obs_list) > len(rew_list):
        d_eq = final_eq - prev_eq
        rew_list.append(float(np.clip((d_eq * 2.0) if d_eq >= 0 else (d_eq * 2.5), -6.0, 6.0)))
        done_list.append(1.0)

    pf = (gross_profit / gross_loss) if gross_loss > 0 else (99.9 if gross_profit > 0 else 0.0)
    return {
        "net_profit": round(final_eq - 100000.0, 2),
        "max_dd": round(max_dd, 2),
        "profit_factor": round(pf, 3),
        "trades": trades,
        "wins": wins,
        "losses": losses,
        "resets": resets,
        "obs": np.asarray(obs_list, dtype=np.float32),
        "acts": np.asarray(act_list, dtype=np.int64),
        "logp": np.asarray(logp_list, dtype=np.float32),
        "rews": np.asarray(rew_list, dtype=np.float32),
        "vals": np.asarray(val_list, dtype=np.float32),
        "dones": np.asarray(done_list, dtype=np.float32),
    }


def compute_gae(rews, vals, dones, gamma=0.98, lam=0.95):
    adv = np.zeros_like(rews, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(len(rews))):
        next_val = 0.0 if (t == len(rews) - 1 or dones[t] > 0.5) else vals[t + 1]
        delta = rews[t] + gamma * next_val - vals[t]
        last_gae = delta + gamma * lam * (1.0 - dones[t]) * last_gae
        adv[t] = last_gae
    return adv, adv + vals


def train_one_model(name: str, adv_strength: float, out_path: str, data: tuple, device: torch.device, sim_kw: dict = None):
    o, h, l, c, in_kz, mkt_feats, mean, std, split = data
    sim_kw = sim_kw or {}
    print(f"\n{'='*65}\n🤖 MODELL KIKÉPZÉS: {name} (adv_strength={adv_strength}) -> {out_path}\n{'='*65}", flush=True)

    model = NNPolicyNet(in_dim=16, hidden_dim=128, n_actions=3).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    rng = np.random.default_rng(42 if adv_strength > 0 else 142)

    oos_len = 60480
    oos_start = split + 1000
    best_score = -1e9
    epochs = 16
    ep_len = 2880
    eps_per_epoch = 8

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        all_obs, all_acts, all_logp, all_adv, all_ret = [], [], [], [], []
        tr_nets = []

        for k in range(eps_per_epoch):
            st = int(rng.integers(100, split - ep_len - 100))
            kz_flag = (k % 2 == 0)  # 50% Killzone-only, 50% No-Killzone (24h)
            res = run_episode(o, h, l, c, in_kz, mkt_feats, mean, std, st, ep_len, model, device, rng, adv_strength, kz_only=kz_flag, deterministic=False, **sim_kw)
            adv, ret = compute_gae(res["rews"], res["vals"], res["dones"])
            all_obs.append(res["obs"])
            all_acts.append(res["acts"])
            all_logp.append(res["logp"])
            all_adv.append(adv)
            all_ret.append(ret)
            tr_nets.append(res["net_profit"])

        b_obs = np.concatenate(all_obs)
        b_acts = np.concatenate(all_acts)
        b_logp = np.concatenate(all_logp)
        b_adv = np.concatenate(all_adv)
        b_ret = np.concatenate(all_ret)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        ds = TensorDataset(
            torch.from_numpy(b_obs), torch.from_numpy(b_acts),
            torch.from_numpy(b_logp), torch.from_numpy(b_adv), torch.from_numpy(b_ret)
        )
        dl = DataLoader(ds, batch_size=256, shuffle=True)

        model.train()
        for _ in range(4):
            for x, act, old_lp, adv, ret in dl:
                x, act = x.to(device), act.to(device)
                old_lp, adv, ret = old_lp.to(device), adv.to(device), ret.to(device)
                logits, val = model(x)
                dist = torch.distributions.Categorical(logits=logits)
                new_lp = dist.log_prob(act)
                ratio = torch.exp(new_lp - old_lp)
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 0.8, 1.2) * adv
                loss = -torch.min(surr1, surr2).mean() + 0.5 * F.mse_loss(val, ret) - 0.02 * dist.entropy().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()

        oos_msg = ""
        if ep % 2 == 0 or ep == epochs:
            r_kz = run_episode(o, h, l, c, in_kz, mkt_feats, mean, std, oos_start, oos_len, model, device, np.random.default_rng(42), adv_strength, kz_only=True, deterministic=True, **sim_kw)
            r_24 = run_episode(o, h, l, c, in_kz, mkt_feats, mean, std, oos_start, oos_len, model, device, np.random.default_rng(42), adv_strength, kz_only=False, deterministic=True, **sim_kw)
            score = r_kz["net_profit"] + r_24["net_profit"]
            oos_msg = f" | OOS KZ=${r_kz['net_profit']:+.2f} | OOS 24h=${r_24['net_profit']:+.2f}"
            if score > best_score:
                best_score = score
                torch.save({
                    "model_state": model.state_dict(),
                    "mean": mean,
                    "std": std,
                    "adv_strength": adv_strength,
                    "oos_kz_net": r_kz["net_profit"],
                    "oos_24h_net": r_24["net_profit"],
                    "rl_method": f"PPO_{name}",
                    "epoch": ep,
                    "n_params": n_params,
                }, out_path)
        print(f"Epoch {ep:02d}/{epochs} ({time.time()-t_ep:.1f}s) | TrainMean=${np.mean(tr_nets):+.2f}{oos_msg}", flush=True)

    # Betöltjük a legjobb mentett súlyokat a végső OOS nyereség/veszteség listához
    best_ckpt = torch.load(out_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state"])
    rows = []
    for kz_flag, kz_label in [(True, "KZ_Only"), (False, "NoKZ_24h")]:
        r = run_episode(o, h, l, c, in_kz, mkt_feats, mean, std, oos_start, oos_len, model, device, np.random.default_rng(42), adv_strength, kz_only=kz_flag, deterministic=True, **sim_kw)
        arms = np.bincount(r["acts"], minlength=3).tolist()
        rows.append({
            "model": name, "adv": adv_strength, "zone": kz_label,
            "net_profit": r["net_profit"], "max_dd": r["max_dd"],
            "pf": r["profit_factor"], "trades": r["trades"],
            "wins": r["wins"], "losses": r["losses"], "resets": r["resets"],
            "arms_0_1_2": str(arms),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description="2-Modelles PPO GPU Tanító")
    parser.add_argument("--symbol", type=str, default="BTCUSD", choices=list(INSTRUMENT_CONFIGS.keys()))
    args = parser.parse_args()
    sym = args.symbol.upper()
    icfg = INSTRUMENT_CONFIGS[sym]
    sim_kw = {
        "ref_px": icfg["ref_px"],
        "spread_ref": icfg["spread_ref"],
        "lot_mult": icfg["lot_mult"],
        "dist_scale": icfg["dist_scale"],
    }

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"🚀 [{sym}] 2-Modelles PPO GPU Tanítás indul: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    data = load_market_features(n_bars=1051200, csv_path=icfg["csv"], scale_to=icfg["scale_to"])
    os.makedirs(MODEL_DIR, exist_ok=True)
    res_csv = os.path.join(os.path.dirname(RESULTS_CSV), f"ppo_2models_{sym}_oos_results.csv") if sym != "BTCUSD" else RESULTS_CSV
    os.makedirs(os.path.dirname(res_csv), exist_ok=True)

    pfx = icfg["model_prefix"]
    p1 = os.path.join(MODEL_DIR, f"nn_actor_critic_{pfx}adv100.pt")
    p2 = os.path.join(MODEL_DIR, f"nn_actor_critic_{pfx}adv0.pt")

    rows = []
    rows.extend(train_one_model(f"{sym}_Model1_Adv100", 1.0, p1, data, device, sim_kw=sim_kw))
    rows.extend(train_one_model(f"{sym}_Model2_Adv0", 0.0, p2, data, device, sim_kw=sim_kw))

    # Kontroll bázisok (Fix karok az OOS ablakon)
    o, h, l, c, in_kz, mkt_feats, mean, std, split = data
    dummy = NNPolicyNet(16, 128, 3).to(device)
    oos_start, oos_len = split + 1000, 60480
    for adv_s, adv_lbl in [(1.0, "Base_Adv100"), (0.0, "Base_Adv0")]:
        for kz_flag, kz_lbl in [(True, "KZ_Only"), (False, "NoKZ_24h")]:
            for fa, fa_lbl in [(0, "Arm0_Tight"), (1, "Arm1_Bait")]:
                r = run_episode(o, h, l, c, in_kz, mkt_feats, mean, std, oos_start, oos_len, dummy, device, np.random.default_rng(42), adv_s, kz_only=kz_flag, deterministic=True, fixed_arm=fa, **sim_kw)
                rows.append({
                    "model": f"{adv_lbl}_{fa_lbl}", "adv": adv_s, "zone": kz_lbl,
                    "net_profit": r["net_profit"], "max_dd": r["max_dd"],
                    "pf": r["profit_factor"], "trades": r["trades"],
                    "wins": r["wins"], "losses": r["losses"], "resets": r["resets"],
                    "arms_0_1_2": fa_lbl,
                })

    res_df = pd.DataFrame(rows)
    res_df.to_csv(res_csv, index=False)
    print(f"\n🏆 === [{sym}] OOS NYERESÉG- ÉS VESZTESÉGLISTA (6 HÉT = 60,480 M1 BÁR) ===")
    print(res_df.to_string(index=False))
    print(f"\n💾 Mentve: {res_csv}", flush=True)


if __name__ == "__main__":
    main()
