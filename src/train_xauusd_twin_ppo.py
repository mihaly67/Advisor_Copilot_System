#!/usr/bin/env python3
"""
Train XAUUSD drop-in Gym PPO model (19-dim obs, 6 discrete actions) on the
calibrated XAUUSD Broker Algo Twin + Multi-Scale Market Simulator.
Saves to /data/LGBM_copilot/models/xauusd_asbait_gym_ppo.zip.
"""
import sys
import time
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO

sys.path.insert(0, "/data/LGBM_copilot/src")
from xauusd_adversarial_twin import (
    AdversarialBrokerOpponent,
    generate_adversarial_xauusd_market,
)

# XAUUSD szűk küzdőtér $0.65-$2.60 karok (spread ~$0.07 mellett ~10x táv), MCTS trend-védelemmel
G_PARAMS = {
    0: (0.85, 0.65, 0.80, True, "TIGHT_PRESSURE"),
    1: (0.65, 0.80, 0.95, True, "BAIT_AND_TRAP"),
    2: (0.45, 1.20, 0.70, True, "DEEP_SHIELD_0.70"),
    3: (0.65, 0.85, 1.35, True, "BAIT_TREND_1.35"),
    4: (0.45, 1.40, 1.00, True, "DEEP_SHIELD_1.00"),
    5: (0.40, 1.90, 0.65, False, "BUNKER_PAUSE"),
}


class XauusdTwinAsBaitEnv(gym.Env):
    """19-dim obs, 6-action Gym environment matching smc_live_trader.py for XAUUSD."""

    def __init__(self, episode_steps: int = 14400, seed: int = 100):
        super().__init__()
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(19,), dtype=np.float32)
        self.action_space = spaces.Discrete(6)
        self.episode_steps = episode_steps
        self.rng = np.random.default_rng(seed)
        self.lot = 0.02
        self.mult = 100.0 * self.lot
        self.max_pos = 6
        self._init_episode(seed)

    def _init_episode(self, seed: int):
        self.bid, self.ask, self.fair, self.reg = generate_adversarial_xauusd_market(
            self.episode_steps + 20, 0.5, seed=seed
        )
        self.opponent = AdversarialBrokerOpponent(seed=seed + 99)
        self.idx = 5
        self.bal = 20000.0
        self.peak_eq = 20000.0
        self.max_eq_dd = 0.0
        self.positions = []  # [dir, entry_px, mult, open_step]
        self.buy_bait = None
        self.sell_bait = None
        self.last_mod_step = -100
        self.realized_bank = 0.0
        self.grinds_done = 0
        self.modifies_done = 0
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
        anom = float(np.clip(abs(vel) / 1.5 + max(0.0, sp - 0.10) / 0.30, 0.0, 2.0))
        buys = sum(1 for d, _, _, _ in self.positions if d == 1)
        sells = len(self.positions) - buys
        float_pl = sum(((b - px) * m if d == 1 else (px - a) * m) for d, px, m, _ in self.positions)
        eq = self.bal + float_pl
        eq_dd = max(0.0, self.peak_eq - eq)
        n_pend = (1 if self.buy_bait is not None else 0) + (1 if self.sell_bait is not None else 0)

        obs = np.array([
            bias,
            1.0 if sp < 0.30 else 0.0,
            1.0 if abs(vel) >= 0.45 else 0.0,
            1.0 / 3.0,
            1.0,
            anom,
            float(np.clip(sigma / 1.5, 0.0, 1.0)),
            0.05 if (sp >= 0.30 or abs(vel) >= 0.90) else 0.0,
            0.0,
            float(np.tanh(vel / 1.0)),
            float(np.clip(sp / 0.40, 0.0, 2.0)),
            float(np.tanh(vel / 1.0)),
            float(np.clip(sigma / 5.0, 0.0, 2.0)),
            0.5,
            len(self.positions) / 10.0,
            float(np.clip((buys - sells) / 10.0, -1.0, 1.0)),
            float(np.tanh(float_pl / 3.0)),
            float(np.clip(eq_dd / 10.0, 0.0, 3.0)),
            n_pend / 10.0,
        ], dtype=np.float32)
        return np.clip(obs, -5.0, 5.0)

    def step(self, action: int):
        _, inner_dist, tp_cap, allow_new, _ = G_PARAMS[int(action)]
        scale = self.lot / 0.01
        tp_target = tp_cap * scale

        for _ in range(6):
            self.idx += 1
            if self.idx >= self.episode_steps:
                break
            buys_n = sum(1 for d, _, _, _ in self.positions if d == 1)
            sells_n = len(self.positions) - buys_n
            net_d = 1 if buys_n > sells_n else (-1 if sells_n > buys_n else 0)
            opp_off, opp_sp = self.opponent.step_against(net_d, len(self.positions), int(self.reg[self.idx]))
            b = self.bid[self.idx] + opp_off - 0.5 * opp_sp
            a = self.ask[self.idx] + opp_off + 0.5 * opp_sp
            mid = 0.5 * (b + a)
            sp = a - b
            self.ema_fast = 0.85 * self.ema_fast + 0.15 * mid
            self.ema_slow = 0.98 * self.ema_slow + 0.02 * mid

            if allow_new and sp <= 0.35:
                if self.buy_bait is not None and a <= self.buy_bait and len(self.positions) < self.max_pos:
                    self.positions.append([1, a, self.mult, self.idx])
                    self.buy_bait = None
                if self.sell_bait is not None and b >= self.sell_bait and len(self.positions) < self.max_pos:
                    self.positions.append([-1, b, self.mult, self.idx])
                    self.sell_bait = None

            # MCTS + Küzdőtér-Daráló (Arena Grinder) lot-arányos küszöbbel
            if len(self.positions) >= 2:
                scale_lot = self.lot / 0.01
                trend_diff = self.ema_fast - self.ema_slow
                pnls = [((b - px) * m if d == 1 else (px - a) * m) for d, px, m, _ in self.positions]
                # MCTS ellentrend metszés erős trendnél (ha > 120s-es és -$2.20*scale alatt van)
                if abs(trend_diff) >= 0.70 and len(self.positions) >= 3:
                    c_dir = -1 if trend_diff > 0 else 1
                    cands = [
                        (k, pnls[k])
                        for k, (d, _, _, stp) in enumerate(self.positions)
                        if d == c_dir and (self.idx - stp) >= 160 and pnls[k] <= -2.20 * scale_lot
                    ]
                    if cands:
                        ck, cpnl = min(cands, key=lambda x: x[1])
                        self.bal += cpnl
                        self.positions.pop(ck)
                        self.grinds_done += 1
                        pnls = [((b - px) * m if d == 1 else (px - a) * m) for d, px, m, _ in self.positions]

            if len(self.positions) >= 3:
                scale_lot = self.lot / 0.01
                pnls = [((b - px) * m if d == 1 else (px - a) * m) for d, px, m, _ in self.positions]
                trapped = [
                    (k, pnls[k])
                    for k, (_, _, _, stp) in enumerate(self.positions)
                    if (pnls[k] <= -0.50 * scale_lot and (self.idx - stp) >= 180) or pnls[k] <= -2.00 * scale_lot
                ]
                if trapped:
                    wins = [(k, pnls[k]) for k in range(len(self.positions)) if pnls[k] >= 0.25 * scale_lot]
                    if wins:
                        wk, wpnl = max(wins, key=lambda x: x[1])
                        self.bal += wpnl
                        self.realized_bank += wpnl
                        self.positions.pop(wk)
                        pnls = [((b - px) * m if d == 1 else (px - a) * m) for d, px, m, _ in self.positions]
                        trapped = [
                            (k, pnls[k])
                            for k, (_, _, _, stp) in enumerate(self.positions)
                            if (pnls[k] <= -0.50 * scale_lot and (self.idx - stp) >= 180) or pnls[k] <= -2.00 * scale_lot
                        ]
                    if trapped:
                        tk_i, tpnl = min(trapped, key=lambda x: x[1])
                        if self.realized_bank >= abs(tpnl) * 0.65:
                            self.bal += tpnl
                            self.realized_bank = max(0.0, self.realized_bank - abs(tpnl))
                            self.positions.pop(tk_i)
                            self.grinds_done += 1

            float_pl = sum(((b - px) * m if d == 1 else (px - a) * m) for d, px, m, _ in self.positions)
            if len(self.positions) >= 2 and float_pl >= tp_target:
                self.bal += float_pl
                self.positions.clear()
                self.buy_bait = None
                self.sell_bait = None
                self.realized_bank = 0.0
                self.baskets_closed += 1

            # XAUUSD anti-spam MODIFY + MCTS trend-veto: erős trendben csak trendirányú csali marad közel, az ellentétes kintebb / tiltva!
            if allow_new and sp <= 0.35 and len(self.positions) < self.max_pos:
                trend_diff = self.ema_fast - self.ema_slow
                strong_trend = abs(trend_diff) >= 0.55
                bias = 1 if trend_diff > 0 else -1
                b_d = max(0.65, inner_dist * 0.85) if bias == 1 else min(2.40, max(1.30, inner_dist * 1.45))
                s_d = max(0.65, inner_dist * 0.85) if bias == -1 else min(2.40, max(1.30, inner_dist * 1.45))
                new_bb = (b - b_d) if (not strong_trend or bias == 1) else None
                new_sb = (a + s_d) if (not strong_trend or bias == -1) else None
                if new_bb is None:
                    self.buy_bait = None
                elif self.buy_bait is None:
                    self.buy_bait = new_bb
                elif (self.idx - self.last_mod_step) >= 17 and abs(new_bb - self.buy_bait) >= 0.45:
                    self.buy_bait = new_bb
                    self.last_mod_step = self.idx
                    self.modifies_done += 1
                if new_sb is None:
                    self.sell_bait = None
                elif self.sell_bait is None:
                    self.sell_bait = new_sb
                elif (self.idx - self.last_mod_step) >= 17 and abs(new_sb - self.sell_bait) >= 0.45:
                    self.sell_bait = new_sb
                    self.last_mod_step = self.idx
                    self.modifies_done += 1
            else:
                self.buy_bait = None
                self.sell_bait = None

        b, a = self.bid[self.idx], self.ask[self.idx]
        float_pl = sum(((b - px) * m if d == 1 else (px - a) * m) for d, px, m, _ in self.positions)
        eq = self.bal + float_pl
        if eq > self.peak_eq:
            self.peak_eq = eq
        eq_dd = self.peak_eq - eq
        if eq_dd > self.max_eq_dd:
            self.max_eq_dd = eq_dd

        delta_eq = eq - self.prev_eq
        self.prev_eq = eq
        pos_pen = 0.05 * max(0, len(self.positions) - 5)
        dd_pen = 0.025 * max(0.0, eq_dd - 10.0)
        buys_end = sum(1 for d, _, _, _ in self.positions if d == 1)
        sells_end = len(self.positions) - buys_end
        pause_pen = 0.0
        if int(action) == 5 and len(self.positions) < 5:
            pause_pen = 0.08 + (0.04 if buys_end != sells_end else 0.0)
        reward = float(delta_eq - pos_pen - dd_pen - pause_pen)

        done = self.idx >= self.episode_steps - 1
        return self._get_obs(), reward, done, False, {
            "eq": eq, "bal": self.bal, "dd": self.max_eq_dd, "baskets": self.baskets_closed,
            "grinds": self.grinds_done, "modifies": self.modifies_done,
        }


def eval_model(model, seeds=(101, 202, 303, 404, 505)):
    env = XauusdTwinAsBaitEnv(episode_steps=14400)
    pls, dds, bsk, grd, mdf = [], [], [], [], []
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
        grd.append(info["grinds"])
        mdf.append(info["modifies"])
    return {
        "avg_pl": round(float(np.mean(pls)), 2),
        "min_pl": round(float(np.min(pls)), 2),
        "max_dd": round(float(np.max(dds)), 2),
        "avg_baskets": round(float(np.mean(bsk)), 1),
        "avg_grinds": round(float(np.mean(grd)), 1),
        "avg_modifies": round(float(np.mean(mdf)), 1),
        "actions": {G_PARAMS[k][4]: v for k, v in actions.items() if v > 0},
    }


def main():
    t0 = time.time()
    env = XauusdTwinAsBaitEnv(episode_steps=14400, seed=42)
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
    print("Training XAUUSD Twin PPO (120,000 steps)...")
    model.learn(total_timesteps=120_000)
    oos = eval_model(model)
    print("XAUUSD_TWIN_PPO OOS (5 x 2h):", oos)
    if oos["avg_pl"] > 0:
        out_path = "/data/LGBM_copilot/models/xauusd_asbait_gym_ppo.zip"
        twin_path = "/data/LGBM_copilot/models/xauusd_asbait_gym_ppo_twin.zip"
        model.save(out_path)
        model.save(twin_path)
        print(f"Trained & saved {out_path} and {twin_path} in {time.time()-t0:.1f}s")
    else:
        print(f"SKIPPED SAVE: avg_pl={oos['avg_pl']} <= 0")


if __name__ == "__main__":
    main()
