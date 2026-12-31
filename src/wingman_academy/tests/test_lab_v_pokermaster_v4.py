#!/usr/bin/env python3
"""
test_lab_v_pokermaster_v4.py
============================
Focused unit tests for Lab V — Pókermester v4 ("Pro Exit Poker Player"):
  1. lab_r_reader_60s.pkl loads cleanly and predicts valid probability distributions.
  2. 34-dim observation is strictly causal (max_diff == 0.0 under future price shock).
  3. Disciplined fold of a losing hand gets higher reward than tilt-holding.
  4. Scared-penny exit penalty fires during strong aligned momentum, while chop-bank bonus
     fires during weak chop.
  5. BtcPokerMasterV4Env & SharkAdversaryV4Env 1-step smoke check.
"""
from __future__ import annotations

import sys

import numpy as np

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy.lab_v_pokermaster_v4_pro_exit import (
    READER_60S_PKL,
    BtcPokerMasterV4Env,
    Reader60sEnsemble,
    SharkAdversaryV4Env,
    compute_causal_micro_features,
)


def _make_synth_ep(n: int = 800, h_edge: float = 0.0, er: float = 0.20, shock_at: int | None = None):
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
        "sig_dir": np.full(n, np.sign(h_edge), dtype=np.float32),
        "smc_dir": np.full(n, np.sign(h_edge), dtype=np.float32),
        "p_long": np.full(n, 0.33 + 0.5 * h_edge, dtype=np.float32),
        "p_short": np.full(n, 0.33 - 0.5 * h_edge, dtype=np.float32),
        "hand_edge": np.full(n, h_edge, dtype=np.float32),
        "hand_conf": np.full(n, abs(h_edge), dtype=np.float32),
    }


def test_reader_60s_loads_and_predicts():
    reader = Reader60sEnsemble.load(READER_60S_PKL)
    ep = _make_synth_ep(n=1200)
    feats, _ = compute_causal_micro_features(
        ep["bid_last"], ep["ask_last"], ep["bid_min"], ep["bid_max"], ep["ask_min"], ep["ask_max"], stride=1
    )
    probs = reader.predict_proba(feats[-10:])
    assert probs.shape == (10, 3)
    assert np.all(np.isfinite(probs))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)
    print(f"PASS test_reader_60s_loads_and_predicts (auc_oct={reader.auc_oct:.4f})")


def test_obs34_strict_causality():
    ep_base = _make_synth_ep(n=800, h_edge=0.25, er=0.40)
    ep_shock = _make_synth_ep(n=800, h_edge=0.25, er=0.40, shock_at=400)
    # Recompute causal micro features for shock test
    for ep in (ep_base, ep_shock):
        feats, atr = compute_causal_micro_features(
            ep["bid_last"], ep["ask_last"], ep["bid_min"], ep["bid_max"], ep["ask_min"], ep["ask_max"], stride=1
        )
        ep["atr_1m"] = atr
        ep["er_5m"] = feats[:, 14].astype(np.float32)
        ep["vol_shock"] = feats[:, 20].astype(np.float32)
        ep["ema_disp_atr"] = feats[:, 19].astype(np.float32)
        ep["r_15s"] = (feats[:, 1] * atr).astype(np.float32)

    e1 = BtcPokerMasterV4Env([ep_base], ["real"], fixed_eval=True)
    e2 = BtcPokerMasterV4Env([ep_shock], ["real"], fixed_eval=True)
    e1.reset(options={"ep_idx": 0})
    e2.reset(options={"ep_idx": 0})
    e1._t = 399
    e2._t = 399
    o1 = e1._obs()
    o2 = e2._obs()
    max_diff = float(np.max(np.abs(o1 - o2)))
    assert o1.shape == (34,) and max_diff == 0.0, f"Causality leak! max_diff={max_diff}"
    print(f"PASS test_obs34_strict_causality (shape={o1.shape}, max_diff={max_diff})")


def test_disciplined_fold_beats_tilt_hold():
    ep = _make_synth_ep(n=800, h_edge=-0.30, er=0.35)
    fold_act = np.array([-0.35, -1.0, -1.0, 0.3, 0.2, -0.35, -1.0], dtype=np.float32)
    hold_act = np.array([0.0, -1.0, -1.0, 0.3, 0.2, -0.35, -1.0], dtype=np.float32)

    e_fold = BtcPokerMasterV4Env([ep], ["real"], fixed_eval=True)
    e_fold.reset(options={"ep_idx": 0})
    e_fold._t = 400
    e_fold._pos_dir[0], e_fold._pos_px[0], e_fold._pos_lot[0], e_fold._pos_open_t[0] = 1, 50090.0, 0.01, 350
    e_fold._n_pos = 1
    e_fold._eq_prev = -0.90
    e_fold._eq_peak = 0.0
    e_fold._dd_prev = 0.90
    _, r_fold, _, _, _ = e_fold.step(fold_act)

    e_hold = BtcPokerMasterV4Env([ep], ["real"], fixed_eval=True)
    e_hold.reset(options={"ep_idx": 0})
    e_hold._t = 400
    e_hold._pos_dir[0], e_hold._pos_px[0], e_hold._pos_lot[0], e_hold._pos_open_t[0] = 1, 50160.0, 0.01, 350
    e_hold._n_pos = 1
    e_hold._eq_prev = -1.60
    e_hold._eq_peak = 0.0
    e_hold._dd_prev = 1.60
    _, r_hold, _, _, _ = e_hold.step(hold_act)

    assert r_fold > r_hold, f"Expected disciplined fold ({r_fold:.3f}) > tilt hold ({r_hold:.3f})"
    assert e_fold._n_disc_folds == 1
    print(f"PASS test_disciplined_fold_beats_tilt_hold (r_fold={r_fold:+.3f} > r_hold={r_hold:+.3f})")


def test_scared_penny_penalty_and_chop_bank_bonus():
    fold_act = np.array([-0.35, -1.0, -1.0, 0.3, 0.2, -0.35, -1.0], dtype=np.float32)

    # Strong momentum runner: banking +$0.25 must trigger scared-penny penalty!
    ep_run = _make_synth_ep(n=800, h_edge=0.35, er=0.55)
    e_run = BtcPokerMasterV4Env([ep_run], ["real"], fixed_eval=True)
    e_run.reset(options={"ep_idx": 0})
    e_run._t = 400
    e_run._pos_dir[0], e_run._pos_px[0], e_run._pos_lot[0], e_run._pos_open_t[0] = 1, 49975.0, 0.01, 350
    e_run._n_pos = 1
    e_run._eq_prev = 0.25
    e_run._basket_peak = 0.25
    _, r_penny, _, _, _ = e_run.step(fold_act)
    assert e_run._n_penny_exits == 1 and r_penny < 0.0, f"Expected scared-penny penalty, got n={e_run._n_penny_exits}, r={r_penny:.3f}"

    # Weak chop stalling: banking +$0.75 must trigger chop-bank bonus!
    ep_chop = _make_synth_ep(n=800, h_edge=-0.05, er=0.15)
    e_chop = BtcPokerMasterV4Env([ep_chop], ["real"], fixed_eval=True)
    e_chop.reset(options={"ep_idx": 0})
    e_chop._t = 400
    e_chop._pos_dir[0], e_chop._pos_px[0], e_chop._pos_lot[0], e_chop._pos_open_t[0] = 1, 49925.0, 0.01, 350
    e_chop._n_pos = 1
    e_chop._eq_prev = 0.75
    e_chop._basket_peak = 0.80
    _, r_chop, _, _, _ = e_chop.step(fold_act)
    assert e_chop._n_chop_banks == 1 and r_chop > 0.20, f"Expected chop-bank bonus, got n={e_chop._n_chop_banks}, r={r_chop:.3f}"
    print(f"PASS test_scared_penny_penalty_and_chop_bank_bonus (r_penny={r_penny:+.3f}, r_chop={r_chop:+.3f})")


def test_shark_env_smoke():
    class _DummyPM:
        def predict(self, obs, deterministic=True):
            return np.zeros(7, dtype=np.float32), None

    ep = _make_synth_ep(n=800)
    senv = SharkAdversaryV4Env([ep], _DummyPM(), max_ep_steps=10)
    sobs, _ = senv.reset()
    assert sobs.shape == (10,)
    sobs2, srew, done, _, _ = senv.step(np.zeros(3, dtype=np.float32))
    assert sobs2.shape == (10,) and np.isfinite(srew) and not done
    print("PASS test_shark_env_smoke")


if __name__ == "__main__":
    test_reader_60s_loads_and_predicts()
    test_obs34_strict_causality()
    test_disciplined_fold_beats_tilt_hold()
    test_scared_penny_penalty_and_chop_bank_bonus()
    test_shark_env_smoke()
    print("ALL 5 LAB V POKERMASTER V4 TESTS PASSED")
