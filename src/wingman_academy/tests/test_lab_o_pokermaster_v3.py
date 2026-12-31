#!/usr/bin/env python3
"""
test_lab_o_pokermaster_v3.py
============================
Strict pre-training tests for Lab O Pókermester v3:
  1. 22-feature microstructure extractor strict causality (max_diff == 0.0)
  2. BtcPokerMasterV3Env 28-dim obs strict causality (max_diff == 0.0)
  3. Selective Monster-Hand Ante (0.0 penalty folding junk, -0.004 folding monster)
  4. Fast Numba MC look-ahead council (< 2ms warm CPU)
"""
from __future__ import annotations

import sys
import time
import numpy as np

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy.lab_n_pokermaster_v2_selfplay import _mc_eval_5_plays, warmup_mc_council
from wingman_academy.lab_o_pokermaster_v3_workshop import (
    BtcPokerMasterV3Env,
    _build_6_cands_v3,
    compute_causal_micro_features,
)


def _dummy_raw(n: int = 1500, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    mid = 50000.0 + np.cumsum(rng.normal(0.0, 5.0, size=n))
    spr = np.full(n, 8.0)
    b = mid - spr * 0.5
    a = mid + spr * 0.5
    return {
        "name": f"D{seed}",
        "bid_last": b,
        "ask_last": a,
        "bid_min": b - 3.0,
        "bid_max": b + 3.0,
        "ask_min": a - 3.0,
        "ask_max": a + 3.0,
    }


def _dummy_enriched(n: int = 1500, seed: int = 7, h_edge: float = 0.0, er: float = 0.15) -> dict:
    ep = _dummy_raw(n, seed)
    feats, atr = compute_causal_micro_features(
        ep["bid_last"], ep["ask_last"], ep["bid_min"], ep["bid_max"], ep["ask_min"], ep["ask_max"], stride=1
    )
    ep.update(
        {
            "atr_1m": atr,
            "er_5m": np.full(n, er, dtype=np.float32),
            "vol_shock": np.full(n, 1.0, dtype=np.float32),
            "ema_disp_atr": feats[:, 19].astype(np.float32),
            "r_15s": (feats[:, 1] * atr).astype(np.float32),
            "sig_dir": np.full(n, np.sign(h_edge), dtype=np.float32),
            "smc_dir": np.full(n, np.sign(h_edge), dtype=np.float32),
            "p_long": np.full(n, max(0.0, 0.33 + 0.5 * h_edge), dtype=np.float32),
            "p_short": np.full(n, max(0.0, 0.33 - 0.5 * h_edge), dtype=np.float32),
            "hand_edge": np.full(n, h_edge, dtype=np.float32),
            "hand_conf": np.full(n, abs(h_edge), dtype=np.float32),
        }
    )
    return ep


def test_micro_features_strict_causality():
    ep1 = _dummy_raw(1500, seed=1)
    ep2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ep1.items()}
    cutoff = 950
    for k in ("bid_last", "ask_last", "bid_min", "bid_max", "ask_min", "ask_max"):
        ep2[k][cutoff + 1 :] += 12345.0
    f1, a1 = compute_causal_micro_features(ep1["bid_last"], ep1["ask_last"], ep1["bid_min"], ep1["bid_max"], ep1["ask_min"], ep1["ask_max"], 1)
    f2, a2 = compute_causal_micro_features(ep2["bid_last"], ep2["ask_last"], ep2["bid_min"], ep2["bid_max"], ep2["ask_min"], ep2["ask_max"], 1)
    diff_f = float(np.max(np.abs(f1[: cutoff + 1] - f2[: cutoff + 1])))
    diff_a = float(np.max(np.abs(a1[: cutoff + 1] - a2[: cutoff + 1])))
    assert diff_f == 0.0 and diff_a == 0.0, f"CAUSALITY LEAK! diff_f={diff_f} diff_a={diff_a}"
    assert np.all(np.isfinite(f1))
    print("PASS test_micro_features_strict_causality (max_diff == 0.0)")


def test_env_32d_strict_causality_and_stack():
    e1_d = _dummy_enriched(1500, seed=2, h_edge=0.25, er=0.45)
    e2_d = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in e1_d.items()}
    for k, v in e2_d.items():
        if isinstance(v, np.ndarray):
            v[341:] += 9999.0
    env1 = BtcPokerMasterV3Env([e1_d], ["real"], fixed_eval=True, seed=1)
    env2 = BtcPokerMasterV3Env([e2_d], ["real"], fixed_eval=True, seed=1)
    o1, _ = env1.reset(options={"ep_idx": 0})
    o2, _ = env2.reset(options={"ep_idx": 0})
    assert o1.shape == (32,) and float(np.max(np.abs(o1 - o2))) == 0.0
    act = np.array([0.8, 0.2, 0.0, -0.2, 0.0, 0.2, 0.2], dtype=np.float32)
    for _ in range(4):
        o1, _, _, _, _ = env1.step(act)
        o2, _, _, _, _ = env2.step(act)
        assert float(np.max(np.abs(o1 - o2))) == 0.0

    # Verify chip-stack & anti-greed giveback dims reflect live stack honestly
    env1._realized = 5.0
    env1._basket_peak = 2.0
    env1._eq_peak = 6.0
    o_st = env1._obs()
    assert abs(float(o_st[28]) - 0.5) < 1e-4, f"Expected session_stack_norm=0.5, got {o_st[28]}"
    assert float(o_st[30]) > 0.0, "profit_giveback_ratio must be positive when below basket_peak"
    print("PASS test_env_32d_strict_causality_and_stack (max_diff == 0.0)")


def test_selective_monster_ante():
    fold = np.array([0.0, -1.0, -1.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    env_junk = BtcPokerMasterV3Env([_dummy_enriched(1200, 3, h_edge=0.0, er=0.10)], ["real"], fixed_eval=True)
    env_junk.reset(options={"ep_idx": 0})
    _, r_junk, _, _, _ = env_junk.step(fold)
    assert abs(r_junk) < 1e-6, f"Expected 0.0 penalty folding junk hand, got {r_junk}"

    env_mon = BtcPokerMasterV3Env([_dummy_enriched(1200, 3, h_edge=0.50, er=0.50)], ["real"], fixed_eval=True)
    env_mon.reset(options={"ep_idx": 0})
    _, r_mon, _, _, _ = env_mon.step(fold)
    assert abs(r_mon - (-0.004)) < 1e-5, f"Expected -0.004 monster ante, got {r_mon}"
    print("PASS test_selective_monster_ante (junk=0.0, monster=-0.004)")


def test_mc_speed_v3():
    warmup_mc_council()
    cands = _build_6_cands_v3(np.array([0.6, 0.2, 0.0, -0.2, 0.0, 0.2, 0.2], dtype=np.float32), 0.35)
    assert cands.shape == (6, 7)
    t0 = time.perf_counter()
    for i in range(10):
        sc = _mc_eval_5_plays(cands, 60.0, 8.0, 1.0, 0.45, 0.01, 1.20, 1.0, 10 + i)
        assert sc.shape == (6,) and np.all(np.isfinite(sc))
    ms = (time.perf_counter() - t0) * 1000.0 / 10.0
    assert ms < 2.0
    print(f"PASS test_mc_speed_v3_6plays ({ms:.3f}ms/call)")


if __name__ == "__main__":
    test_micro_features_strict_causality()
    test_env_32d_strict_causality_and_stack()
    test_selective_monster_ante()
    test_mc_speed_v3()
    print("ALL 4 LAB O CHIP-STACK PRE-TRAINING TESTS PASSED")
