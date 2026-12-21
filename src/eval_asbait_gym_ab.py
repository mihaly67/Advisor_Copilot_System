#!/usr/bin/env python3
"""
A/B Vizsga: Hasznos-e a 3-rezsimű (Bunker / Normál / Vérfürdő) Gymnasium PPO
közvetlenül az AvellanedaBaitEngine (as_bait) fölött az élő Online RL Bandit-hez képest?

Minden összehasonlítás azonos 0.7s késleltetésű tick-bróker szimulátorban fut
az érintetlen nov 2–13 BTCUSD OOS ablakokon (btc_full_spectrum_eval.npz).
"""
import os
import sys
import time
from typing import Dict, List

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from avellaneda_bait_engine import AvellanedaBaitEngine
from online_regime_rl import OnlineRegimeAndRL

TRAIN_NPZ = "/data/LGBM_copilot/data/btc_full_spectrum_train.npz"
EVAL_NPZ = "/data/LGBM_copilot/data/btc_full_spectrum_eval.npz"
MODEL_OUT = "/data/LGBM_copilot/models/btc_asbait_gym_ppo.zip"

USD_PER_PT_001 = 0.01  # IC Markets BTCUSD: 0.01 lot = $0.01 / $1.00 mozgás
LATENCY_SEC = 0.70

# 3 kar + 2 TP/Veto opció -> Discrete(6) taktikai akciótér az as_bait fölött:
# 0: TIGHT_PRESSURE + normál TP ($1.50)
# 1: BAIT_AND_TRAP  + normál TP ($1.50)
# 2: DEEP_SHIELD    + szűk menekülő TP ($0.90)
# 3: BAIT_AND_TRAP  + trend-futó TP ($2.50)
# 4: DEEP_SHIELD    + normál TP ($1.50)
# 5: BUNKER_PAUSE   (új belépők tiltása ebben a 10s ablakban, csak meglévő védelem)
ARM_PARAMS = {
    0: (0, 22.0, 20.0, 50.0, 90.0, 1.50, True),
    1: (1, 14.0, 40.0, 110.0, 140.0, 1.50, True),
    2: (2, 8.0, 80.0, 220.0, 240.0, 0.90, True),
    3: (1, 14.0, 40.0, 110.0, 140.0, 2.50, True),
    4: (2, 8.0, 80.0, 220.0, 240.0, 1.50, True),
    5: (2, 8.0, 100.0, 260.0, 260.0, 0.90, False),
}


def _load_eps(path: str) -> List[dict]:
    d = np.load(path)
    n = int(d["n"])
    eps = []
    for i in range(n):
        t = d[f"t_{i}"]
        b = d[f"bid_{i}"]
        rng = float(d[f"range_{i}"][0])
        reg = "BUNKER" if i < n // 3 else ("NORMAL" if i < 2 * (n // 3) else "BLOODBATH")
        eps.append({"t": t, "bid": b, "ask": d[f"ask_{i}"], "feats": d[f"feats_{i}"], "range": rng, "regime": reg})
    return eps


class SimBTCBroker:
    """Könnyűsúlyú 0.7s késleltetésű as_bait bróker-emulátor."""

    def __init__(self):
        self.positions: List[dict] = []
        self.pendings: List[dict] = []
        self.queue: List[tuple] = []
        self.next_tk = 1
        self.realized = 0.0
        self.peak_eq = 0.0
        self.max_dd = 0.0
        self.trades = 0
        self.m_mode = "LIMIT"
        self.m_lot = 0.01
        self.m_start = 1.0
        self.m_step = 1.7
        self.m_layers = 4
        self.m_dist = 20.0

    def enqueue(self, cmd: str, now_ts: float):
        self.queue.append((now_ts + LATENCY_SEC, cmd))

    def _exec(self, cmd: str, bid: float, ask: float, now_ts: float):
        p = cmd.split("|")
        op = p[0]
        if op == "SET_MODE" and len(p) >= 2:
            self.m_mode = p[1]
        elif op == "SET_PARAMS" and len(p) >= 6:
            self.m_lot = float(p[1]); self.m_start = float(p[2]); self.m_step = float(p[3])
            self.m_layers = int(float(p[4])); self.m_dist = float(p[5])
        elif op in ("MARKET_BUY", "MARKET_SELL"):
            if len(self.positions) >= 10:
                return
            lot = float(p[1]) if len(p) >= 2 else 0.01
            side = "BUY" if op == "MARKET_BUY" else "SELL"
            px = ask if side == "BUY" else bid
            self.positions.append({"ticket": self.next_tk, "type": side, "price": px, "lot": lot, "pnl_usd": 0.0})
            self.next_tk += 1
            self.trades += 1
        elif op == "FIREGRID" and len(p) >= 2:
            if len(self.positions) + len(self.pendings) >= 14:
                return
            side = p[1].upper()
            for k in range(max(1, min(4, self.m_layers))):
                off = self.m_dist + k * self.m_dist * 0.45
                if self.m_mode == "LIMIT":
                    okind = "BUY_LIMIT" if side == "BUY" else "SELL_LIMIT"
                    px = (bid - off) if side == "BUY" else (ask + off)
                else:
                    okind = "BUY_STOP" if side == "BUY" else "SELL_STOP"
                    px = (ask + off) if side == "BUY" else (bid - off)
                self.pendings.append({"ticket": self.next_tk, "order_kind": okind, "price": px, "lot": self.m_lot, "placed_ts": now_ts})
                self.next_tk += 1
        elif op == "CANCEL" and len(p) >= 2:
            tk = int(p[1])
            self.pendings = [o for o in self.pendings if o["ticket"] != tk]
        elif op == "MODIFY_ORDER" and len(p) >= 3:
            tk, npx = int(p[1]), float(p[2])
            for o in self.pendings:
                if o["ticket"] == tk:
                    o["price"] = npx
        elif op == "CLOSE_TICKET" and len(p) >= 2:
            tk = int(p[1])
            rem = []
            for pos in self.positions:
                if pos["ticket"] == tk:
                    self.realized += pos["pnl_usd"]
                else:
                    rem.append(pos)
            self.positions = rem
        elif op == "CLOSE_PENDINGS":
            self.pendings.clear()
        elif op in ("CLOSE_PROFIT", "CLOSE_LOSSES"):
            for pos in self.positions:
                self.realized += pos["pnl_usd"]
            self.positions.clear()

    def step_tick(self, bid: float, ask: float, now_ts: float):
        # 1. Késleltetett parancsok végrehajtása
        rem_q = []
        for exec_t, cmd in self.queue:
            if now_ts >= exec_t:
                self._exec(cmd, bid, ask, now_ts)
            else:
                rem_q.append((exec_t, cmd))
        self.queue = rem_q

        # 2. Pending aktiválódások
        rem_p = []
        for o in self.pendings:
            ok = o["order_kind"]
            opx = o["price"]
            hit = (
                (ok == "BUY_LIMIT" and ask <= opx)
                or (ok == "SELL_LIMIT" and bid >= opx)
                or (ok == "BUY_STOP" and ask >= opx)
                or (ok == "SELL_STOP" and bid <= opx)
            )
            if hit and len(self.positions) < 10:
                side = "BUY" if "BUY" in ok else "SELL"
                fill_px = ask if side == "BUY" else bid
                self.positions.append({"ticket": o["ticket"], "type": side, "price": fill_px, "lot": o["lot"], "pnl_usd": 0.0})
                self.trades += 1
            else:
                rem_p.append(o)
        self.pendings = rem_p

        # 3. Lebegő PnL + DD
        unr = 0.0
        for pos in self.positions:
            diff = (bid - pos["price"]) if pos["type"] == "BUY" else (pos["price"] - ask)
            pos["pnl_usd"] = diff * (pos["lot"] / 0.01) * USD_PER_PT_001
            unr += pos["pnl_usd"]
        eq = self.realized + unr
        self.peak_eq = max(self.peak_eq, eq)
        self.max_dd = max(self.max_dd, self.peak_eq - eq)
        return unr, eq


class AsBaitGymEnv(gym.Env):
    """Gymnasium környezet, amely 10 másodpercenként vezérli az AvellanedaBaitEngine karját és TP-jét."""

    def __init__(self, episodes: List[dict]):
        super().__init__()
        self.episodes = episodes
        self.action_space = spaces.Discrete(6)
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(19,), dtype=np.float32)
        self.ep_idx = 0
        self.k = 0
        self.broker = SimBTCBroker()
        self.bait = AvellanedaBaitEngine(symbol="BTCUSD", lot_size=0.01)
        self.last_eq = 0.0

    def _obs(self) -> np.ndarray:
        ep = self.episodes[self.ep_idx]
        idx = min(self.k, len(ep["t"]) - 1)
        f = ep["feats"][idx]
        bid, ask = float(ep["bid"][idx]), float(ep["ask"][idx])
        unr, eq = self.broker.step_tick(bid, ask, float(ep["t"][idx]))
        net = sum(1 if p["type"] == "BUY" else -1 for p in self.broker.positions)
        dd = max(0.0, self.broker.peak_eq - eq)
        p_vec = np.array([
            len(self.broker.positions) / 10.0,
            np.clip(net / 10.0, -1.0, 1.0),
            np.tanh(unr / 3.0),
            np.clip(dd / 10.0, 0.0, 3.0),
            len(self.broker.pendings) / 10.0,
        ], dtype=np.float32)
        return np.concatenate([f, p_vec]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.ep_idx = int(self.np_random.integers(0, len(self.episodes)))
        self.k = 0
        self.broker = SimBTCBroker()
        self.bait = AvellanedaBaitEngine(symbol="BTCUSD", lot_size=0.01)
        self.last_eq = 0.0
        return self._obs(), {}

    def step(self, action: int):
        ep = self.episodes[self.ep_idx]
        n = len(ep["t"])
        arm_id, pv, imin, imax, mdist, tp_tgt, allow_new = ARM_PARAMS[int(action)]
        self.bait.set_rl_policy(pv, imin, imax, arm=arm_id, max_dist=mdist)

        prev_real = self.broker.realized
        # 10 másodperces blokk szimulálása az as_bait motorral
        for _ in range(10):
            if self.k >= n - 1:
                break
            t_cur = float(ep["t"][self.k])
            bid, ask = float(ep["bid"][self.k]), float(ep["ask"][self.k])
            unr, _ = self.broker.step_tick(bid, ask, t_cur)

            if len(self.broker.positions) >= 15:
                tp_eff = 0.25
            else:
                tp_eff = tp_tgt
            if len(self.broker.positions) > 0 and unr >= tp_eff:
                self.broker.enqueue("CLOSE_PENDINGS", t_cur)
                self.broker.enqueue("CLOSE_PROFIT", t_cur)
            elif len(self.broker.positions) == 0 and allow_new:
                f = ep["feats"][self.k]
                if float(f[1]) > 0.5 and abs(float(f[0])) > 0.5:
                    side = "BUY" if float(f[0]) > 0 else "SELL"
                    self.broker.enqueue(f"MARKET_{side}|0.01", t_cur)
            elif len(self.broker.positions) > 0:
                f = ep["feats"][self.k]
                bias = "BULLISH" if float(f[0]) > 0.5 else ("BEARISH" if float(f[0]) < -0.5 else "NEUTRAL")
                cmds, _ = self.bait.evaluate_tick(bid, ask, t_cur, self.broker.positions, self.broker.pendings, unr, local_bias=bias)
                for c in cmds:
                    if not allow_new and (c.startswith("MARKET_") or c.startswith("FIREGRID") or c.endswith("_LIMIT") or c.endswith("_STOP")):
                        continue
                    self.broker.enqueue(c, t_cur)
            self.k += 1

        done = self.k >= n - 2
        bid, ask = float(ep["bid"][min(self.k, n - 1)]), float(ep["ask"][min(self.k, n - 1)])
        if done and len(self.broker.positions) > 0:
            self.broker._exec("CLOSE_PROFIT", bid, ask, float(ep["t"][min(self.k, n - 1)]))
            self.broker.pendings.clear()

        _, eq = self.broker.step_tick(bid, ask, float(ep["t"][min(self.k, n - 1)]))
        d_eq = eq - self.last_eq
        self.last_eq = eq
        real_gain = self.broker.realized - prev_real
        dd = max(0.0, self.broker.peak_eq - eq)
        reward = float(d_eq + (0.6 * real_gain if real_gain > 0 else 0.0) - 0.01 * dd)
        return self._obs(), reward, done, False, {"eq": eq, "dd": self.broker.max_dd}


def run_ab_benchmark():
    train_eps = _load_eps(TRAIN_NPZ)
    eval_eps = _load_eps(EVAL_NPZ)
    print(f"[AsBait-Gym A/B] Train: {len(train_eps)} epizód | OOS Eval: {len(eval_eps)} epizód", flush=True)

    # 1. Tanítás: AsBait + Gymnasium PPO
    env = DummyVecEnv([lambda: AsBaitGymEnv(train_eps)])
    ppo = PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=512, batch_size=64, n_epochs=8, gamma=0.99, ent_coef=0.05, verbose=0, device="cpu")
    t0 = time.time()
    print("[AsBait-Gym] PPO tanítás indul (60,000 lépés = 600,000 tick-mp az as_bait motorral)...", flush=True)
    ppo.learn(total_timesteps=60_000)
    ppo.save(MODEL_OUT)
    print(f"[AsBait-Gym] Kész ({time.time()-t0:.1f}s) -> {MODEL_OUT}", flush=True)

    # 2. A/B/C OOS összehasonlítás (élő online_algo_policy_v2.pkl érintése nélkül!)
    rl_bandit = OnlineRegimeAndRL(symbol="BTCUSD")
    rl_bandit.model_path = "/tmp/eval_online_rl_btc_tmp.pkl"
    eval_env = AsBaitGymEnv(eval_eps)

    def _eval_mode(mode: str):
        by_reg: Dict[str, List[tuple]] = {"BUNKER": [], "NORMAL": [], "BLOODBATH": []}
        for ei, ep in enumerate(eval_eps):
            eval_env.ep_idx = ei
            eval_env.k = 0
            eval_env.broker = SimBTCBroker()
            eval_env.bait = AvellanedaBaitEngine(symbol="BTCUSD", lot_size=0.01)
            eval_env.last_eq = 0.0
            obs = eval_env._obs()
            done = False
            prev_b = float(ep["bid"][0])
            while not done:
                if mode == "FIX_BAIT":
                    act = 1  # Fix BAIT_AND_TRAP + $1.50 TP
                elif mode == "ONLINE_RL":
                    k_i = min(eval_env.k, len(ep["t"]) - 1)
                    f = ep["feats"][k_i]
                    cur_b = float(ep["bid"][k_i])
                    st = rl_bandit.step_and_learn(
                        now_ts=float(ep["t"][k_i]),
                        equity=20000.0 + eval_env.last_eq,
                        total_pl=eval_env.last_eq - eval_env.broker.realized,
                        d_bid=cur_b - prev_b,
                        open_pos=len(eval_env.broker.positions),
                        abs_imbalance=0,
                        pend_total=len(eval_env.broker.pendings),
                        has_sweep=0,
                        vel=float(f[11]) * 25.0,
                        sigma=float(f[12]) * 150.0,
                        tau_safe=0.7,
                        rl_enabled=True,
                    )
                    prev_b = cur_b
                    arm = int(st.get("arm", 1))
                    act = 0 if arm == 0 else (1 if arm == 1 else 2)
                else:
                    a_p, _ = ppo.predict(obs, deterministic=True)
                    act = int(a_p)
                obs, _, done, _, info = eval_env.step(act)
            by_reg[ep["regime"]].append((float(info["eq"]), float(info["dd"]), eval_env.broker.trades))

        tot_eq = sum(x[0] for v in by_reg.values() for x in v)
        max_dd = max(x[1] for v in by_reg.values() for x in v)
        tot_tr = sum(x[2] for v in by_reg.values() for x in v)
        wins = sum(1 for v in by_reg.values() for x in v if x[0] > 0)
        reg_str = " | ".join(
            f"{rg}: ${sum(x[0] for x in by_reg[rg]):+.2f} (DD ${max(x[1] for x in by_reg[rg]):.2f})"
            for rg in ("BUNKER", "NORMAL", "BLOODBATH")
        )
        print(f"  {mode:12s} | ÖSSZ: ${tot_eq:+7.2f} | MaxDD: ${max_dd:5.2f} | Nyerő: {wins:2d}/{len(eval_eps)} | Belépők: {tot_tr:3d} || {reg_str}", flush=True)

    print("\n=== TISZTA OOS A/B VIZSGA (Nov 2-13 BTCUSD, valós as_bait + 0.7s + IC Markets spread) ===", flush=True)
    for m in ("FIX_BAIT", "ONLINE_RL", "GYM_PPO"):
        _eval_mode(m)


if __name__ == "__main__":
    run_ab_benchmark()
