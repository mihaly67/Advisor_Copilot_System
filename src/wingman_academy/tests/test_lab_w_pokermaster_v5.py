#!/usr/bin/env python3
"""
test_lab_w_pokermaster_v5.py
============================
Focused unit tests for Lab W — Pókermester v5 ("2-Card Pocket Pair 30s+60s + Pro-Exit"):
  1. Both 30s and 60s readers load cleanly and predict valid probabilities.
  2. 36-dim observation is strictly causal (max_diff == 0.0 under future shock).
  3. Entry direction is ALWAYS locked to sign(e60) on playable 2-Card hands.
  4. Disciplined fold beats tilt hold reward ordering.
  5. Scared-penny penalty fires in strong momentum while chop-bank bonus fires in weak chop.
  6. 1-episode smoke check of env and fixed baseline.
"""
from __future__ import annotations

import sys

import numpy as np

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy.lab_w_pokermaster_v5_pocket_pair import (
    READER_30S_PKL,
    READER_60S_PKL,
    BtcPokerMasterV5Env,
    Reader60sEnsemble,
    compute_causal_micro_features,
    eval_fixed_baseline,
)


def _make_synth_ep(n: int = 900, e30: float = 0.25, e60: float = 0.20, er: float = 0.25, shock_at: int | None = None):
    bid = np.full(n, 50000.0, dtype=np.float64)
    if shock_at is not None:
        bid[shock_at:] += 2000.0
    ask = bid + 5.0
    return {
        "name": "SYNTH",
        "bid_last": bid,
        "ask_last": ask,
        "bid_min": bid - 2.0,
        "bid_max": bid + 2.0,
        "ask_min": ask - 2.0,
        "ask_max": ask + 2.0,
        "atr_1m": np.full(n, 60.0, dtype=np.float32),
        "er_5m": np.full(n, er, dtype=np.float32),
        "vol_shock": np.full(n, 1.0, dtype=np.float32),
        "ema_disp_atr": np.zeros(n, dtype=np.float32),
        "r_15s": np.zeros(n, dtype=np.float32),
        "sig_dir": np.full(n, np.sign(e60), dtype=np.float32),
        "smc_dir": np.full(n, np.sign(e60), dtype=np.float32),
        "p_long": np.full(n, 0.33 + 0.5 * e60, dtype=np.float32),
        "p_short": np.full(n, 0.33 - 0.5 * e60, dtype=np.float32),
        "hand_edge": np.full(n, e60, dtype=np.float32),
        "hand_conf": np.full(n, abs(e60), dtype=np.float32),
        "e30": np.full(n, e30, dtype=np.float32),
        "c30": np.full(n, abs(e30), dtype=np.float32),
    }


def test_both_readers_load():
    r30 = Reader60sEnsemble.load(READER_30S_PKL)
    r60 = Reader60sEnsemble.load(READER_60S_PKL)
    ep = _make_synth_ep(n=1000)
    feats, _ = compute_causal_micro_features(
        ep["bid_last"], ep["ask_last"], ep["bid_min"], ep["bid_max"], ep["ask_min"], ep["ask_max"], stride=1
    )
    p30 = r30.predict_proba(feats[-5:])
    p60 = r60.predict_proba(feats[-5:])
    assert p30.shape == (5, 3) and p60.shape == (5, 3)
    assert np.allclose(p30.sum(axis=1), 1.0, atol=1e-4)
    assert np.allclose(p60.sum(axis=1), 1.0, atol=1e-4)
    print(f"PASS test_both_readers_load (r30={r30.auc_oct:.4f}, r60={r60.auc_oct:.4f})")


def test_obs36_strict_causality():
    ep1 = _make_synth_ep(n=900, e30=0.25, e60=0.20)
    ep2 = _make_synth_ep(n=900, e30=0.25, e60=0.20, shock_at=450)
    for ep in (ep1, ep2):
        feats, atr = compute_causal_micro_features(
            ep["bid_last"], ep["ask_last"], ep["bid_min"], ep["bid_max"], ep["ask_min"], ep["ask_max"], stride=1
        )
        ep["atr_1m"] = atr
        ep["er_5m"] = feats[:, 14].astype(np.float32)
        ep["vol_shock"] = feats[:, 20].astype(np.float32)
        ep["ema_disp_atr"] = feats[:, 19].astype(np.float32)
        ep["r_15s"] = (feats[:, 1] * atr).astype(np.float32)

    ev1 = BtcPokerMasterV5Env([ep1], fixed_eval=True)
    ev2 = BtcPokerMasterV5Env([ep2], fixed_eval=True)
    ev1.reset(options={"ep_idx": 0})
    ev2.reset(options={"ep_idx": 0})
    ev1._t = 449
    ev2._t = 449
    o1, o2 = ev1._obs(), ev2._obs()
    max_diff = float(np.max(np.abs(o1 - o2)))
    assert o1.shape == (36,) and max_diff == 0.0, f"Leak! shape={o1.shape}, max_diff={max_diff}"
    print(f"PASS test_obs36_strict_causality (shape={o1.shape}, max_diff={max_diff})")


def test_entry_locked_to_pocket_pair_dir():
    ep_short = _make_synth_ep(n=900, e30=-0.26, e60=-0.22)
    env = BtcPokerMasterV5Env([ep_short], thr30=0.18, thr60=0.14, fixed_eval=True)
    env.reset(options={"ep_idx": 0})
    play_act = np.array([0.8, -1.0, -1.0, 0.0, 0.5, 0.0], dtype=np.float32)
    env.step(play_act)
    assert env._n_pos == 1 and env._hand_dir == -1 and env._pos_dir[0] == -1, (
        f"Expected locked SHORT entry, got n_pos={env._n_pos}, dir={env._hand_dir}"
    )
    print("PASS test_entry_locked_to_pocket_pair_dir")


def test_disciplined_fold_beats_tilt_hold():
    ep = _make_synth_ep(n=900, e30=-0.25, e60=-0.20, er=0.35)
    exit_act = np.array([-0.6, -1.0, -1.0, 0.0, 0.5, 0.0], dtype=np.float32)
    hold_act = np.array([0.6, -1.0, -1.0, 0.0, 0.5, 0.0], dtype=np.float32)

    ef = BtcPokerMasterV5Env([ep], fixed_eval=True)
    ef.reset(options={"ep_idx": 0})
    ef._t, ef._hand_dir, ef._hand_open_t, ef._hand_stop_px = 400, 1, 350, 49000.0
    ef._pos_dir[0], ef._pos_px[0], ef._pos_lot[0], ef._n_pos = 1, 50090.0, 0.01, 1
    ef._eq_prev, ef._eq_peak, ef._dd_prev = -0.90, 0.0, 0.90
    _, rf, _, _, _ = ef.step(exit_act)

    eh = BtcPokerMasterV5Env([ep], fixed_eval=True)
    eh.reset(options={"ep_idx": 0})
    eh._t, eh._hand_dir, eh._hand_open_t, eh._hand_stop_px = 400, 1, 350, 49000.0
    eh._pos_dir[0], eh._pos_px[0], eh._pos_lot[0], eh._n_pos = 1, 50160.0, 0.01, 1
    eh._eq_prev, eh._eq_peak, eh._dd_prev = -1.60, 0.0, 1.60
    _, rh, _, _, _ = eh.step(hold_act)

    assert rf > rh and ef._n_disc_folds == 1, f"Expected fold ({rf:.3f}) > hold ({rh:.3f})"
    print(f"PASS test_disciplined_fold_beats_tilt_hold (r_fold={rf:+.3f} > r_hold={rh:+.3f})")


def test_scared_penny_vs_chop_bank():
    exit_act = np.array([-0.6, -1.0, -1.0, 0.0, 0.5, 0.0], dtype=np.float32)

    ep_run = _make_synth_ep(n=900, e30=0.25, e60=0.20, er=0.55)
    er_env = BtcPokerMasterV5Env([ep_run], fixed_eval=True)
    er_env.reset(options={"ep_idx": 0})
    er_env._t, er_env._hand_dir, er_env._hand_open_t, er_env._hand_stop_px = 400, 1, 350, 49000.0
    er_env._pos_dir[0], er_env._pos_px[0], er_env._pos_lot[0], er_env._n_pos = 1, 49975.0, 0.01, 1
    er_env._eq_prev, er_env._basket_peak = 0.25, 0.25
    _, r_penny, _, _, _ = er_env.step(exit_act)
    assert er_env._n_penny_exits == 1 and r_penny < 0.0

    ep_chop = _make_synth_ep(n=900, e30=-0.05, e60=-0.02, er=0.15)
    ec_env = BtcPokerMasterV5Env([ep_chop], fixed_eval=True)
    ec_env.reset(options={"ep_idx": 0})
    ec_env._t, ec_env._hand_dir, ec_env._hand_open_t, ec_env._hand_stop_px = 400, 1, 350, 49000.0
    ec_env._pos_dir[0], ec_env._pos_px[0], ec_env._pos_lot[0], ec_env._n_pos = 1, 49925.0, 0.01, 1
    ec_env._eq_prev, ec_env._basket_peak = 0.75, 0.80
    _, r_chop, _, _, _ = ec_env.step(exit_act)
    assert ec_env._n_chop_banks == 1 and r_chop > 0.20
    print(f"PASS test_scared_penny_vs_chop_bank (r_penny={r_penny:+.3f}, r_chop={r_chop:+.3f})")


def test_smoke_env_and_fixed_baseline():
    ep = _make_synth_ep(n=900, e30=0.25, e60=0.20)
    fb = eval_fixed_baseline([ep], 0.18, 0.14)
    assert fb["n_trades"] >= 1
    env = BtcPokerMasterV5Env([ep], thr30=0.18, thr60=0.14, fixed_eval=True)
    obs, _ = env.reset(options={"ep_idx": 0})
    done = False
    steps = 0
    while not done and steps < 200:
        obs, _, done, _, _ = env.step(np.array([0.4, -1.0, -1.0, 0.0, 0.3, 0.0], dtype=np.float32))
        steps += 1
    assert np.all(np.isfinite(obs)) and steps > 0
    print(f"PASS test_smoke_env_and_fixed_baseline (fb_tr={fb['n_trades']}, env_steps={steps})")


if __name__ == "__main__":
    test_both_readers_load()
    test_obs36_strict_causality()
    test_entry_locked_to_pocket_pair_dir()
    test_disciplined_fold_beats_tilt_hold()
    test_scared_penny_vs_chop_bank()
    test_smoke_env_and_fixed_baseline()
    print("ALL 6 LAB W POKERMASTER V5 TESTS PASSED")
