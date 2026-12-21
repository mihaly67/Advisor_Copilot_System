#!/usr/bin/env python3
"""
Train a drop-in Gym PPO model (19-dim obs, 6 discrete actions) on the
calibrated Broker Algo Twin + Multi-Scale Market Simulator, then A/B test
against the backed-up baseline model.
"""
import os
import sys
import time
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO

sys.path.insert(0, "/data/LGBM_copilot/src")
from broker_twin_sim import generate_twin_market

G_PARAMS = {
    0: (22.0, 20.0, 1.50, True, "TIGHT_PRESSURE"),
    1: (14.0, 40.0, 1.50, True, "BAIT_AND_TRAP"),
    2: (8.0,  80.0, 0.90, True, "DEEP_SHIELD_0.90"),
    3: (14.0, 40.0, 2.50, True, "BAIT_TREND_2.50"),
    4: (8.0,  80.0, 1.50, True, "DEEP_SHIELD_1.50"),
    5: (8.0, 100.0, 0.90, False, "BUNKER_PAUSE"),
}


class BrokerTwinAsBaitEnv(gym.Env):
    """19-dim obs, 6-action Gym environment matching smc_live_trader.py."""

    def __init__(self, episode_steps: int = 14400, seed: int = 100):
        super().__init__()
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(19,), dtype=np.float32)
        self.action_space = spaces.Discrete(6)
        self.episode_steps = episode_steps
        self.rng = np.random.default_rng(seed)
        self.lot = 0.03
        self.max_pos = 12
        self._init_episode(seed)

    def _init_episode(self, seed: int):
        self.bid, self.ask, self.fair, self.reg = generate_twin_market(
            self.episode_steps + 20, 0.5, seed=seed
        )
        self.idx = 5
        self.bal = 20000.0
        self.peak_eq = 20000.0
        self.max_eq_dd = 0.0
        self.positions = []
        self.buy_bait = None
        self.sell_bait = None
        mid0 = 0.5 * (self.bid[0] + self.ask[0])
        self.ema_fast = mid0
        self.ema_slow = mid0
        self.prev_eq = 20000.0
        self.baskets_closed = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        s = int(self.rng.integers(1, 1_000_000)) if seed is None else seed
        self._init_episode(s)
        return self._get_obs(), {}

    def _get_obs(self):
        i = self.idx
        b, a = self.bid[i], self.ask[i]
        mid = 0.5 * (b + a)
        sp = a - b
        vel = mid - 0.5 * (self.bid[i - 2] + self.ask[i - 2])
        sigma = float(np.std(self.bid[max(0, i - 20):i + 1]))
        bias = 1.0 if self.ema_fast > self.ema_slow else -1.0
        anom = float(np.clip(abs(mid - self.ema_fast) / 60.0 + max(0.0, sp - 5.0) / 20.0, 0.0, 2.0))
        buys = sum(1 for d, _, _ in self.positions if d == 1)
        sells = len(self.positions) - buys
        float_pl = sum(((b - px) * l if d == 1 else (px - a) * l) for d, px, l in self.positions)
        eq = self.bal + float_pl
        eq_dd = max(0.0, self.peak_eq - eq)
        n_pend = (1 if self.buy_bait is not None else 0) + (1 if self.sell_bait is not None else 0)

        obs = np.array([
            bias,
            1.0 if sp < 15.0 else 0.0,
            1.0 if self.reg[i] in (1, 2) else 0.0,
            1.0 / 3.0,
            1.0,
            anom,
            float(np.clip(sigma / 40.0, 0.0, 1.0)),
            0.05 if self.reg[i] == 3 else 0.0,
            0.0,
            float(np.tanh(vel / 25.0)),
            float(np.clip(sp / 30.0, 0.0, 2.0)),
            float(np.tanh(vel / 25.0)),
            float(np.clip(sigma / 150.0, 0.0, 2.0)),
            0.5,
            len(self.positions) / 10.0,
            float(np.clip((buys - sells) / 10.0, -1.0, 1.0)),
            float(np.tanh(float_pl / 3.0)),
            float(np.clip(eq_dd / 10.0, 0.0, 3.0)),
            n_pend / 10.0,
        ], dtype=np.float32)
        return np.clip(obs, -5.0, 5.0)

    def step(self, action: int):
        pv, inner_dist, tp_cap, allow_new, _ = G_PARAMS[int(action)]
        scale = self.lot / 0.01
        tp_target = tp_cap * scale

        # Advance 6 steps (3 seconds per PPO decision, matching live trader!)
        for _ in range(6):
            self.idx += 1
            if self.idx >= self.episode_steps:
                break
            b = self.bid[self.idx]
            a = self.ask[self.idx]
            mid = 0.5 * (b + a)
            sp = a - b
            self.ema_fast = 0.85 * self.ema_fast + 0.15 * mid
            self.ema_slow = 0.98 * self.ema_slow + 0.02 * mid

            if allow_new and sp <= 12.0:
                if self.buy_bait is not None and a <= self.buy_bait and len(self.positions) < self.max_pos:
                    self.positions.append([1, a, self.lot])
                    self.buy_bait = None
                if self.sell_bait is not None and b >= self.sell_bait and len(self.positions) < self.max_pos:
                    self.positions.append([-1, b, self.lot])
                    self.sell_bait = None

            float_pl = sum(((b - px) * l if d == 1 else (px - a) * l) for d, px, l in self.positions)
            if len(self.positions) >= 2 and float_pl >= tp_target:
                self.bal += float_pl
                self.positions.clear()
                self.buy_bait = None
                self.sell_bait = None
                self.baskets_closed += 1

            if allow_new and sp <= 12.0 and len(self.positions) < self.max_pos:
                bias = 1 if self.ema_fast > self.ema_slow else -1
                b_d = inner_dist * 0.45 if bias == 1 else inner_dist * 0.75
                s_d = inner_dist * 0.45 if bias == -1 else inner_dist * 0.75
                self.buy_bait = b - b_d
                self.sell_bait = a + s_d
            else:
                self.buy_bait = None
                self.sell_bait = None

        b = self.bid[self.idx]
        a = self.ask[self.idx]
        float_pl = sum(((b - px) * l if d == 1 else (px - a) * l) for d, px, l in self.positions)
        eq = self.bal + float_pl
        if eq > self.peak_eq:
            self.peak_eq = eq
        eq_dd = self.peak_eq - eq
        if eq_dd > self.max_eq_dd:
            self.max_eq_dd = eq_dd

        delta_eq = eq - self.prev_eq
        self.prev_eq = eq
        pos_pen = 0.05 * max(0, len(self.positions) - 6)
        dd_pen = 0.02 * max(0.0, eq_dd - 15.0)
        reward = float(delta_eq - pos_pen - dd_pen)

        done = self.idx >= self.episode_steps - 1
        return self._get_obs(), reward, done, False, {
            "eq": eq, "bal": self.bal, "dd": self.max_eq_dd, "baskets": self.baskets_closed
        }


def eval_model(model, seeds=(101, 202, 303, 404, 505)):
    env = BrokerTwinAsBaitEnv(episode_steps=14400)
    pls, dds, bsk = [], [], []
    actions = {k: 0 for k in range(6)}
    for s in seeds:
        obs, _ = env.reset(seed=s)
        done = False
        info = {}
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            actions[int(act)] += 1
            obs, _, done, _, info = env.step(int(act))
        pls.append(info["eq"] - 20000.0)
        dds.append(info["dd"])
        bsk.append(info["baskets"])
    return {
        "avg_pl": round(float(np.mean(pls)), 2),
        "min_pl": round(float(np.min(pls)), 2),
        "max_dd": round(float(np.max(dds)), 2),
        "avg_baskets": round(float(np.mean(bsk)), 1),
        "actions": {G_PARAMS[k][4]: v for k, v in actions.items() if v > 0},
    }


def main():
    t0 = time.time()
    env = BrokerTwinAsBaitEnv(episode_steps=14400, seed=42)
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=128,
        n_epochs=6,
        gamma=0.99,
        ent_coef=0.02,
        device="cpu",
        verbose=0,
    )
    print("Training Twin PPO (180,000 steps)...")
    model.learn(total_timesteps=180_000)
    out_twin = "/data/LGBM_copilot/models/btc_asbait_gym_ppo_twin.zip"
    model.save(out_twin)
    print(f"Trained & saved {out_twin} in {time.time()-t0:.1f}s")

    old_m = PPO.load("/data/LGBM_copilot/backup_copilot_20261206/btc_asbait_gym_ppo.zip", device="cpu")
    print("=== OOS A/B (5 x 2h Twin Episodes) ===")
    print("BASELINE:", eval_model(old_m))
    print("TWIN_PPO:", eval_model(model))


if __name__ == "__main__":
    main()
