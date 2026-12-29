#!/usr/bin/env python3
"""Standalone tests for HMM v2.1 Radar Panel integration & K-agnostic widgets."""
import os
import sys
import numpy as np
import pandas as pd

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from hmm_anomaly_detector import HMMAnomalyDetector
import hmm_viz_widgets as hw
from PyQt6.QtWidgets import QApplication


def _load_real_m1(n: int = 240) -> pd.DataFrame:
    df = pd.read_parquet("/data/LGBM_copilot/data/btc_m1_halfyear_cache.parquet").tail(n).reset_index(drop=True)
    return df[["time", "open", "high", "low", "close", "tickvolume"]]


def test_v21_detector_contract_and_causality():
    det = HMMAnomalyDetector(instrument="BTCUSD", use_v21=True)
    assert det.is_v21 is True
    assert det.n_states == 3
    assert det.state_names == ["calm", "active", "shock"]
    assert det.state_order == [0, 1, 2]

    df = _load_real_m1(200)
    r_full = det.detect(df.iloc[:150])
    # Prefix invariance: future bars after index 149 must not affect bar 149
    df_mod = df.copy()
    df_mod.loc[150:, ["open", "high", "low", "close"]] *= 1.25
    r_mod = det.detect(df_mod.iloc[:150])

    # Idempotency on repeated tick calls for same bar
    r_repeat = det.detect(df.iloc[:150])
    for k in ("hmm_state", "anomaly_score", "p_shock", "entropy_norm", "kl_stationary", "bayesian_surprise", "dq_speed"):
        assert k in r_full, f"Missing key {k}"
        assert np.isfinite(float(r_full[k])), f"Non-finite {k}={r_full[k]}"
        assert abs(float(r_full[k]) - float(r_mod[k])) == 0.0, f"Causality diff on {k}"
        assert abs(float(r_full[k]) - float(r_repeat[k])) == 0.0, f"Idempotency diff on {k}"

    assert len(r_full["posterior_gamma"]) == 3
    assert abs(sum(r_full["posterior_gamma"]) - 1.0) < 1e-6
    assert len(r_full["transmat"]) == 3 and len(r_full["transmat"][0]) == 3
    assert r_full["state_names"] == ["calm", "active", "shock"]
    print("PASS test_v21_detector_contract_and_causality")


def test_v1_rollback_switch():
    old = os.environ.get("HMM_V21_ENABLED")
    try:
        os.environ["HMM_V21_ENABLED"] = "0"
        det = HMMAnomalyDetector(instrument="BTCUSD")
        assert det.is_v21 is False
        assert det.n_states == 6
    finally:
        if old is None:
            os.environ.pop("HMM_V21_ENABLED", None)
        else:
            os.environ["HMM_V21_ENABLED"] = old

    det2 = HMMAnomalyDetector(instrument="BTCUSD", use_v21=False)
    assert det2.is_v21 is False and det2.n_states == 6
    print("PASS test_v1_rollback_switch")


def test_widgets_k3_and_k6_offscreen():
    app = QApplication.instance() or QApplication([])
    post = hw.PosteriorCircleWidget()
    tl = hw.TimelineWidget()
    sk = hw.SankeyWidget()

    # K=3 mode
    hw.configure_states([0, 1, 2], ["calm", "active", "shock"])
    for w in (post, tl, sk):
        w.sync_state_config()
    post.set_data([0.3, 0.5, 0.2], 0.12, [0.1, -0.2, 0.1], 1, "active", 0.5, False, True, False)
    tl.set_data(1, 0.5, 0.12, True, False, False)
    sk.set_data([[0.7, 0.2, 0.1], [0.2, 0.6, 0.2], [0.1, 0.3, 0.6]], [0.4, 0.4, 0.2], [0.3, 0.5, 0.2], 1, "active")
    assert len(hw.STATE_NAMES) == 3
    assert len(hw.STATE_COLORS) == 3

    # Switch back to K=6 legacy mode cleanly
    hw.configure_states([5, 1, 4, 0, 3, 2], ["bear", "mild_bear", "flat_down", "flat_up", "mild_bull", "bull"])
    for w in (post, tl, sk):
        w.sync_state_config()
    A6 = np.eye(6) * 0.7 + (1.0 - np.eye(6)) * (0.3 / 5.0)
    post.set_data([1/6] * 6, 0.08, [0.05] * 6, 2, "bull", 0.4, False, False, True)
    tl.set_data(2, 0.4, 0.08, False, True, False)
    sk.set_data(A6.tolist(), [1/6] * 6, [1/6] * 6, 2, "bull")
    assert len(hw.STATE_NAMES) == 6
    assert len(hw.STATE_COLORS) == 6
    _ = app
    print("PASS test_widgets_k3_and_k6_offscreen")


def main():
    tests = [
        test_v21_detector_contract_and_causality,
        test_v1_rollback_switch,
        test_widgets_k3_and_k6_offscreen,
    ]
    for fn in tests:
        fn()
    print(f"\nALL {len(tests)}/{len(tests)} RADAR HMM v2.1 INTEGRATION TESTS PASSED")


if __name__ == "__main__":
    main()
