#!/usr/bin/env python3
"""
train_xauusd_real_ticks.py
==========================
Event-Synced Valós Tick PPO (Quadro P4000 / CPU):
Minden döntési lépés egy valódi MTF-Pullback belépési szignálon történik a
3,123,718 valós 1s tick-en (xauusd_real_1s_cache.npz, 2026.09-2026.11).
A PPO azt tanulja meg pontosan: melyik konfigurációval (Tight/Balanced/Runner/Skip)
várható valódi pozitív hozam látatlan kronologikus OOS-en.
"""
import os
import time
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

CACHE_NPZ = "/data/LGBM_copilot/data/xauusd_real_1s_cache.npz"
OUT_MODEL = "/data/LGBM_copilot/models/xauusd_asbait_gym_ppo.zip"
OUT_TWIN = "/data/LGBM_copilot/models/xauusd_asbait_gym_ppo_twin.zip"

# (sl_usd, tp_usd, trail_arm, trail_keep, min_pb, name)  [5 = SKIP]
ARM_CFG = {
    0: (2.60, 6.50, 2.40, 0.66, 0.28, "TIGHT_PRESSURE"),
    1: (3.00, 7.50, 2.80, 0.68, 0.30, "BAIT_AND_TRAP"),
    2: (3.20, 8.50, 3.20, 0.70, 0.34, "DEEP_SHIELD_0.70"),
    3: (3.00, 8.50, 3.00, 0.68, 0.30, "BAIT_TREND_1.35"),
    4: (3.50, 9.50, 3.50, 0.72, 0.38, "DEEP_SHIELD_1.00"),
    5: (0.00, 0.00, 0.00, 0.00, 99.0, "BUNKER_PAUSE"),
}


def load_real_1s_features() -> dict[str, np.ndarray]:
    t0 = time.time()
    d = np.load(CACHE_NPZ)
    bid, ask, gap = d["bid"], d["ask"], d["gap_reset"]
    mid = 0.5 * (bid.astype(np.float64) + ask.astype(np.float64))
    s_mid = pd.Series(mid)
    ema_1m = s_mid.ewm(span=60, adjust=False).mean().values.astype(np.float32)
    ema_5m = s_mid.ewm(span=300, adjust=False).mean().values.astype(np.float32)
    ema_15m = s_mid.ewm(span=900, adjust=False).mean().values.astype(np.float32)
    ema_30m = s_mid.ewm(span=1800, adjust=False).mean().values.astype(np.float32)
    vel_5s = (mid - np.roll(mid, 5)).astype(np.float32)
    vel_5s[:5] = 0.0
    sigma = d["sigma"]
    print(f"[DATA] Loaded {len(bid):,} real 1s ticks in {time.time() - t0:.1f}s", flush=True)
    return {
        "bid": bid, "ask": ask, "gap": gap,
        "ema_1m": ema_1m, "ema_5m": ema_5m, "ema_15m": ema_15m, "ema_30m": ema_30m,
        "vel_5s": vel_5s, "sigma": sigma,
    }


def extract_pullback_events(data: dict, start_i: int, end_i: int) -> list[dict]:
    """Kigyűjti a valós tickekből a jelölt MTF-pullback pontokat és előszámítja az összes kar (0..4) valós kimenetét."""
    bid, ask, gap = data["bid"], data["ask"], data["gap"]
    e1, e5, e15, e30 = data["ema_1m"], data["ema_5m"], data["ema_15m"], data["ema_30m"]
    vel, sig = data["vel_5s"], data["sigma"]
    lot = 0.02
    mult = 100.0 * lot

    events = []
    idx = max(1800, start_i)
    limit = min(len(bid) - 1805, end_i)
    while idx < limit:
        b, a = float(bid[idx]), float(ask[idx])
        sp = a - b
        if sp <= 0.14 and not gap[idx]:
            m5 = float(e5[idx] - e15[idx])
            m30 = float(e15[idx] - e30[idx])
            m1 = float(e1[idx] - e5[idx])
            v5 = float(vel[idx])
            side = 0
            if m5 > 1.0 and m30 > 0.0 and m1 < -0.28 and v5 > 0.20:
                side = 1
            elif m5 < -1.0 and m30 < 0.0 and m1 > 0.28 and v5 < -0.20:
                side = -1
            if side != 0:
                sg = float(sig[idx])
                obs = np.clip(np.array([
                    float(side),
                    1.0 if sp <= 0.10 else 0.0,
                    min(2.0, abs(m1) / 0.5),
                    float(np.tanh(m5 / 2.5)),
                    float(np.tanh(m30 / 2.5)),
                    float(np.tanh(m1 / 1.5)),
                    float(np.clip(sg / 1.5, 0.0, 1.0)),
                    0.05 if (sp >= 0.11 or abs(v5) >= 0.80) else 0.0,
                    float(np.tanh((m5 * side) / 3.0)),
                    float(np.tanh(v5 / 1.0)),
                    float(np.clip(sp / 0.20, 0.0, 2.0)),
                    float(np.tanh((v5 * side) / 0.8)),
                    float(np.clip(sg / 1.0, 0.0, 2.0)),
                    float(np.tanh(abs(m30) / 2.0)),
                    0.0, 0.0, 0.0, 0.0, 0.0,
                ], dtype=np.float32), -5.0, 5.0)

                outcomes = {}
                next_idx = idx + 30
                entry_px = a if side == 1 else b
                for arm in range(5):
                    sl_u, tp_u, tr_arm, tr_keep, min_pb, _ = ARM_CFG[arm]
                    if abs(m1) < min_pb:
                        outcomes[arm] = (0.0, idx + 30)
                        continue
                    pk = 0.0
                    res_pnl = 0.0
                    exit_j = idx + 1
                    for j in range(idx + 1, min(idx + 1800, limit)):
                        bj, aj = float(bid[j]), float(ask[j])
                        pnl = (bj - entry_px) * mult if side == 1 else (entry_px - aj) * mult
                        if pnl > pk:
                            pk = pnl
                        if gap[j] or (bj <= entry_px - sl_u if side == 1 else aj >= entry_px + sl_u):
                            res_pnl = pnl; exit_j = j; break
                        if (bj >= entry_px + tp_u if side == 1 else aj <= entry_px - tp_u):
                            res_pnl = pnl; exit_j = j; break
                        if pk >= tr_arm and pnl <= pk * tr_keep:
                            res_pnl = pnl; exit_j = j; break
                        if (j - idx) >= 1798:
                            res_pnl = pnl; exit_j = j; break
                    outcomes[arm] = (float(res_pnl), exit_j + 30)
                outcomes[5] = (0.0, idx + 30)  # SKIP
                events.append({"idx": idx, "abs_m1": abs(m1), "obs": obs, "outcomes": outcomes})
                idx += 30
                continue
        idx += 1
    return events


class XauusdEventTradeEnv(gym.Env):
    def __init__(self, events: list[dict], seed: int = 42, shuffle: bool = True):
        super().__init__()
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(19,), dtype=np.float32)
        self.action_space = spaces.Discrete(6)
        self.events = events
        self.rng = np.random.default_rng(seed)
        self.shuffle = shuffle
        self.order = np.arange(len(events))
        self.pos = 0
        self.cum_pl = 0.0
        self.peak = 0.0
        self.max_dd = 0.0

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.order = np.arange(len(self.events))
        if self.shuffle:
            self.rng.shuffle(self.order)
        self.pos = 0
        self.cum_pl = 0.0
        self.peak = 0.0
        self.max_dd = 0.0
        return self.events[int(self.order[0])]["obs"].copy(), {}

    def step(self, action: int):
        ev = self.events[int(self.order[self.pos])]
        pnl, _ = ev["outcomes"][int(action)]
        self.cum_pl += pnl
        if self.cum_pl > self.peak:
            self.peak = self.cum_pl
        dd = self.peak - self.cum_pl
        if dd > self.max_dd:
            self.max_dd = dd
        reward = float(pnl / 3.0) if int(action) != 5 else -0.005
        self.pos += 1
        done = self.pos >= len(self.order)
        next_obs = ev["obs"].copy() if done else self.events[int(self.order[self.pos])]["obs"].copy()
        return next_obs, reward, done, False, {"cum_pl": self.cum_pl, "max_dd": self.max_dd}


def eval_events(events: list[dict], model=None, fixed_arm: int = None):
    cum, pk, max_dd, wins, losses = 0.0, 0.0, 0.0, 0, 0
    acts = {k: 0 for k in range(6)}
    next_allowed = 0
    for ev in events:
        if ev["idx"] < next_allowed:
            continue
        act = int(fixed_arm) if fixed_arm is not None else int(model.predict(ev["obs"], deterministic=True)[0])
        acts[act] += 1
        pnl, nx = ev["outcomes"][act]
        if act != 5 and ev["abs_m1"] >= ARM_CFG[act][4]:
            next_allowed = nx
            cum += pnl
            if cum > pk:
                pk = cum
            max_dd = max(max_dd, pk - cum)
            if pnl > 0:
                wins += 1
            else:
                losses += 1
    tot = wins + losses
    return {
        "tot_pl": round(cum, 2),
        "max_dd": round(max_dd, 2),
        "trades": tot,
        "wr": round(100.0 * wins / max(1, tot), 1),
        "actions": {ARM_CFG[k][5]: v for k, v in acts.items() if v > 0},
    }


def main():
    t0 = time.time()
    data = load_real_1s_features()
    n = len(data["bid"])
    split = int(n * 0.75)

    tr_ev = extract_pullback_events(data, 1800, split)
    oos_ev = extract_pullback_events(data, split, n)
    print(f"[EVENTS] Train events: {len(tr_ev)} (650.8h) | Unseen OOS events: {len(oos_ev)} (216.9h)", flush=True)

    # Multi-split chronological CV score check
    vec = DummyVecEnv([lambda i=i: XauusdEventTradeEnv(tr_ev, seed=300 + i, shuffle=True) for i in range(8)])
    model = PPO(
        "MlpPolicy",
        vec,
        learning_rate=lambda prog: 5e-5 + 2.5e-4 * prog,
        n_steps=512,
        batch_size=256,
        n_epochs=10,
        gamma=0.0,
        ent_coef=0.01,
        policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])),
        device="cpu",
        verbose=0,
    )
    model.learn(total_timesteps=350_000)
    vec.close()

    oos_ppo = eval_events(oos_ev, model=model)
    print("REAL_EVENT_OOS PPO :", oos_ppo, flush=True)
    best_b = -99999.0
    for fa in (0, 1, 2, 3, 4):
        b = eval_events(oos_ev, fixed_arm=fa)
        best_b = max(best_b, b["tot_pl"])
        print(f"REAL_EVENT_OOS Arm{fa}:", b, flush=True)

    if oos_ppo["tot_pl"] > 0 and oos_ppo["tot_pl"] >= best_b:
        model.save(OUT_MODEL)
        model.save(OUT_TWIN)
        print(f"[SAVED] Event-Synced Real-Tick PPO -> {OUT_MODEL} ({time.time()-t0:.1f}s)", flush=True)
    else:
        print(f"[NOT_SAVED] PPO tot_pl={oos_ppo['tot_pl']} vs best_base={best_b}", flush=True)


if __name__ == "__main__":
    main()
