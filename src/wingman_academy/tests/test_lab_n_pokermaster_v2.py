#!/usr/bin/env python3
"""
test_lab_n_pokermaster_v2.py
============================
Pre-training sanity, causality, dynamic sizing & speed tests for Lab N:
  1. 24-dim strict causality (max_diff == 0.0 when future ticks > t are mutated)
  2. 7-dim full dynamic sizing (entry_lot 0.01..0.05, pb_lot 0.01..0.04, rings 0..5)
  3. Poker Blind ante fires when flat in active market (anti-paralysis)
  4. Batched Numba _mc_eval_5_plays runs < 2ms warm on CPU with finite scores
  5. SharkAdversaryEnv bounded (<= 0.65 * atr)
  6. CvarLagrangeCallback dual update direction
"""
from __future__ import annotations

import sys
import time
import numpy as np

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy.lab_n_pokermaster_v2_selfplay import (
    BtcPokerMasterV2Env,
    CvarLagrangeCallback,
    SharkAdversaryEnv,
    _build_5_candidate_plays,
    _mc_eval_5_plays,
    decode_pokermaster_action,
    warmup_mc_council,
)


def _dummy_ep(n: int = 1200, seed: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    mid = 50000.0 + np.cumsum(rng.normal(0.0, 4.0, size=n))
    spr = np.full(n, 8.0)
    b = mid - spr * 0.5
    a = mid + spr * 0.5
    return {
        "name": f"DUMMY_{seed}",
        "bid_last": b,
        "ask_last": a,
        "bid_min": b - 3.0,
        "bid_max": b + 3.0,
        "ask_min": a - 3.0,
        "ask_max": a + 3.0,
        "sig_dir": np.ones(n),
        "smc_dir": np.ones(n),
        "er_5m": np.full(n, 0.50),
        "vol_shock": np.full(n, 1.0),
        "ema_disp_atr": np.clip(rng.normal(0.0, 0.5, size=n), -3.0, 3.0),
        "r_15s": rng.normal(0.0, 10.0, size=n),
        "atr_1m": np.full(n, 60.0),
    }


def test_strict_causality_24d():
    ep1 = _dummy_ep(1200, seed=7)
    ep2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ep1.items()}
    for k in ("bid_last", "ask_last", "bid_min", "bid_max", "ask_min", "ask_max", "sig_dir", "smc_dir", "er_5m", "vol_shock", "ema_disp_atr", "r_15s", "atr_1m"):
        ep2[k][341:] += 9999.0

    e1 = BtcPokerMasterV2Env([ep1], ["real"], fixed_eval=True, seed=1)
    e2 = BtcPokerMasterV2Env([ep2], ["real"], fixed_eval=True, seed=1)
    o1, _ = e1.reset(options={"ep_idx": 0})
    o2, _ = e2.reset(options={"ep_idx": 0})
    assert o1.shape == (24,) and float(np.max(np.abs(o1 - o2))) == 0.0

    act = np.array([0.8, 0.5, 0.3, -0.2, 0.0, 0.3, 0.4], dtype=np.float32)
    for _ in range(4):  # 300 -> 340 (<= 340)
        o1, _, _, _, _ = e1.step(act)
        o2, _, _, _, _ = e2.step(act)
        diff = float(np.max(np.abs(o1 - o2)))
        assert diff == 0.0, f"CAUSALITY LEAK! max_diff={diff}"
    print("PASS test_strict_causality_24d (max_diff == 0.0)")


def test_dynamic_sizing_7d_bounds():
    d_lo = decode_pokermaster_action(np.full(7, -1.0, dtype=np.float32))
    d_hi = decode_pokermaster_action(np.full(7, 1.0, dtype=np.float32))
    assert d_lo["entry_lot"] == 0.01 and d_hi["entry_lot"] == 0.05
    assert d_lo["pb_lot"] == 0.01 and d_hi["pb_lot"] == 0.04
    assert d_lo["pb_rings"] == 0 and d_hi["pb_rings"] == 5

    # Verify all 5 discrete entry lots and 4 pb lots are reachable
    e_lots = {decode_pokermaster_action(np.array([0.0, x, 0.0, 0.0, 0.0, 0.0, 0.0]))["entry_lot"] for x in np.linspace(-1, 1, 9)}
    p_lots = {decode_pokermaster_action(np.array([0.0, 0.0, x, 0.0, 0.0, 0.0, 0.0]))["pb_lot"] for x in np.linspace(-1, 1, 9)}
    assert e_lots == {0.01, 0.02, 0.03, 0.04, 0.05}, f"Got entry lots: {e_lots}"
    assert p_lots == {0.01, 0.02, 0.03, 0.04}, f"Got pb lots: {p_lots}"
    print(f"PASS test_dynamic_sizing_7d_bounds (entry={sorted(e_lots)}, pb={sorted(p_lots)})")


def test_poker_blind_ante_fires():
    ep = _dummy_ep(1200, seed=5)
    env = BtcPokerMasterV2Env([ep], ["real"], fixed_eval=True, seed=5)
    env.reset(options={"ep_idx": 0})
    # Fold/CHECK while flat in active trend -> must pay -0.008 blind ante!
    _o, rew, _, _, _ = env.step(np.array([0.0, -1.0, -1.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32))
    assert abs(rew - (-0.008)) < 1e-5, f"Expected blind ante -0.008, got {rew}"
    print("PASS test_poker_blind_ante_fires")


def test_batched_mc_council_speed():
    warmup_mc_council()
    cands = _build_5_candidate_plays(np.array([0.6, 0.2, 0.0, -0.2, 0.0, 0.2, 0.2], dtype=np.float32), 1.0)
    t0 = time.perf_counter()
    for i in range(10):
        sc = _mc_eval_5_plays(cands, 60.0, 8.0, 1.0, 0.45, 0.01, 0.20, 1.1, 100 + i)
        assert sc.shape == (5,) and np.all(np.isfinite(sc))
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
    assert avg_ms < 2.0, f"Batched MC rollout too slow: {avg_ms:.3f}ms"
    print(f"PASS test_batched_mc_council_speed ({avg_ms:.3f}ms/call)")


def test_shark_env_bounded():
    class _StubPM:
        def predict(self, obs, deterministic=True):
            return np.array([0.8, 0.2, 0.0, -0.2, 0.0, 0.2, 0.2], dtype=np.float32), None

    senv = SharkAdversaryEnv([_dummy_ep(1200, 11)], _StubPM(), max_ep_steps=20, seed=3)
    so, _ = senv.reset(options={"ep_idx": 0})
    assert so.shape == (10,) and np.all(np.isfinite(so))
    for _ in range(5):
        so2, srew, done, _, _ = senv.step(np.array([1.0, 1.0, 1.0], dtype=np.float32))
        assert so2.shape == (10,) and np.all(np.isfinite(so2)) and np.isfinite(srew)
        assert abs(senv._inner._lp_skew) <= 0.66 * 60.0 + 1e-6
        if done:
            break
    print("PASS test_shark_env_bounded")


def test_cvar_lagrange_direction():
    env = BtcPokerMasterV2Env([_dummy_ep(1200, 13)], ["real"], cvar_lambda=0.20, seed=4)
    cb = CvarLagrangeCallback(env, "TEST", dd_budget=12.0, update_every_eps=4)
    cb.locals = {"infos": [{"max_dd": 24.0}] * 4}
    cb.num_timesteps = 1
    cb._on_step()
    assert env.cvar_lambda > 0.20
    hi = env.cvar_lambda
    cb.locals = {"infos": [{"max_dd": 2.0}] * 4}
    cb._on_step()
    assert env.cvar_lambda < hi
    print(f"PASS test_cvar_lagrange_direction (0.200 -> {hi:.3f} -> {env.cvar_lambda:.3f})")


if __name__ == "__main__":
    test_strict_causality_24d()
    test_dynamic_sizing_7d_bounds()
    test_poker_blind_ante_fires()
    test_batched_mc_council_speed()
    test_shark_env_bounded()
    test_cvar_lagrange_direction()
    print("ALL 6 LAB N LIGHTNING-HAND PRE-TRAINING TESTS PASSED")
