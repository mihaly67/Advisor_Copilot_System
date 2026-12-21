#!/usr/bin/env python3
"""
xauusd_adversarial_twin.py
==========================
104,775,028 valós XAUUSD tickből (7+ hónap, 2026.04-2026.11) kalibrált
Adversarial Bróker Algo Hasonmás szimulátor.

A középárfolyam-csatorna (10s/30s/60s/5m/15m/1h) és az 1s kiszúrások
(p90=$0.36, p95=$0.51, p99=$0.93, 54.09% snapback) mellett az algo aktív
ellenfélként reagál a Copilot nettó pozícióira (stop-hunt kiszúrások +
csatornaszélre feszítés + spread-tágítás).
"""
import json
import numpy as np

PROFILE_PATH = "/data/LGBM_copilot/state/xauusd_7m_raw_profile.json"


def load_raw_profile() -> dict:
    with open(PROFILE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_adversarial_xauusd_market(n_steps: int, dt: float = 0.5, seed: int = 42):
    """
    Generál egy (n_steps) hosszúságú valós XAUUSD középárfolyam-pályát + rezsimet:
      reg 0: Range (30s csatorna ~$1.24, 5m ~$4.46)
      reg 1: TrendUp (1h ~$16.41..$32.43)
      reg 2: TrendDown
      reg 3: VolShock / Spike-Hunt (p95-p99 kiszúrások + 54.09% snapback)
    """
    rng = np.random.default_rng(seed)
    reg = np.zeros(n_steps, dtype=np.int32)
    cur_r = 0
    for i in range(n_steps):
        if i % 240 == 0 and i > 0:
            p = rng.random()
            if cur_r == 0:
                cur_r = 1 if p < 0.25 else (2 if p < 0.50 else (3 if p < 0.65 else 0))
            elif cur_r in (1, 2):
                cur_r = 0 if p < 0.40 else (3 if p < 0.55 else cur_r)
            else:
                cur_r = 0 if p < 0.65 else (1 if p < 0.82 else 2)
        reg[i] = cur_r

    fair = np.zeros(n_steps, dtype=np.float64)
    mid = np.zeros(n_steps, dtype=np.float64)
    bid = np.zeros(n_steps, dtype=np.float64)
    ask = np.zeros(n_steps, dtype=np.float64)

    fair[0] = 3765.0
    mid[0] = 3765.0
    algo_offset = 0.0
    wave = 0.0

    for i in range(1, n_steps):
        r = reg[i]
        # Makró fair price dinamika (5m/15m/1h kalibrált)
        drift = 0.025 if r == 1 else (-0.025 if r == 2 else 0.0)
        vol = 0.14 if r == 0 else (0.20 if r in (1, 2) else 0.34)
        fair[i] = fair[i - 1] + drift * dt + vol * np.sqrt(dt) * rng.normal()

        # Középszintű hullám (~60s csatorna p50=$1.86, p90=$3.90)
        wave = 0.96 * wave + 0.14 * rng.normal()

        # Bróker algo mikro-kiszúrás + 54.09% snapback (nem halmozódik az Opponent-tel)
        if rng.random() < (0.04 if r == 3 else 0.012):
            sp_amp = rng.choice([0.36, 0.51, 0.93], p=[0.65, 0.25, 0.10])
            algo_offset = rng.choice([-1.0, 1.0]) * sp_amp
        algo_offset *= 0.60  # 54%+ snapback 15s-on belül

        mid[i] = fair[i] + wave + algo_offset
        sp = 0.09 if r != 3 else rng.choice([0.12, 0.18, 0.26], p=[0.6, 0.3, 0.1])
        bid[i] = round(mid[i] - 0.5 * sp, 2)
        ask[i] = round(mid[i] + 0.5 * sp, 2)

    return bid, ask, fair, reg


class AdversarialBrokerOpponent:
    """
    Aktív bróker-algo ellenfél: ha a Copilot nyitott pozícióval ül,
    a kalibrált dev_from_30s_fair (p90=$0.96, p95=$1.28, p99=$2.19) sávban
    szándékosan ellenirányú kiszúrással támadja a Copilotot, hogy megtanítsa
    a közeli nyomásgyakorlásra és a széthúzott küzdőtér ledarálására.
    """

    def __init__(self, seed: int = 777):
        self.rng = np.random.default_rng(seed)
        self.pressure_offset = 0.0

    def step_against(self, net_pos_dir: int, n_pos: int, reg_state: int) -> tuple[float, float]:
        if n_pos == 0 or net_pos_dir == 0:
            self.pressure_offset *= 0.65
            return self.pressure_offset, 0.0
        # Rövid, gyorsan visszapattanó (54%+ snapback) stop-hunt kiszúrás a p90=$0.36..p95=$0.51 sávban
        attack_prob = min(0.12, 0.03 + 0.015 * n_pos)
        extra_sp = 0.0
        if self.rng.random() < attack_prob:
            amp = 0.25 if n_pos <= 2 else (0.36 if n_pos <= 5 else 0.51)
            self.pressure_offset = (-net_pos_dir) * amp * (1.15 if reg_state == 3 else 0.90)
            extra_sp = 0.02 if n_pos <= 4 else 0.05
        else:
            self.pressure_offset *= 0.65  # gyors snapback a csatornába
        return self.pressure_offset, extra_sp
