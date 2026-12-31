#!/usr/bin/env python3
"""
test_lgbm_pro_pipeline.py — Unit & causality verification for LGBM-PRO (Stages 1–4).
"""
from __future__ import annotations

import os
import sys
import time
import unittest

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy.lgbm_pro_pipeline import (
    LGBM_PRO_FEAT_NAMES,
    apply_platt_calibrator,
    build_fh_and_mfe_targets_nb,
    build_lgbm_pro_features,
    clean_m1_ohlc_causal,
    fit_platt_calibrator,
    predict_lgbm_pro_live,
)


def _make_synth_m1_arrays(n: int = 1200, seed: int = 42):
    rng = np.random.default_rng(seed)
    t0 = 1700000100 - (1700000100 % 60)
    ts = t0 + np.arange(n, dtype=np.int64) * 60
    c = 45000.0 + np.cumsum(rng.normal(0.0, 25.0, size=n))
    o = np.concatenate(([45000.0], c[:-1]))
    h = np.maximum(o, c) + np.abs(rng.normal(14.0, 6.0, size=n))
    l = np.minimum(o, c) - np.abs(rng.normal(14.0, 6.0, size=n))
    return ts, o, h, l, c


class TestLgbmProPipeline(unittest.TestCase):
    def test_01_stage1_cleaner_catches_dups_bad_ohlc_spikes_dead_and_gaps(self):
        ts, o, h, l, c = _make_synth_m1_arrays(200, seed=3)
        # Inject duplicate at index 50
        ts = np.insert(ts, 51, ts[50])
        o = np.insert(o, 51, o[50])
        h = np.insert(h, 51, h[50])
        l = np.insert(l, 51, l[50])
        c = np.insert(c, 51, c[50] + 5.0)
        # Inject inverted OHLC at index 60
        h[60], l[60] = l[60] - 10.0, h[60] + 10.0
        # Inject spike wick > 8xATR with tiny body at index 80
        mid80 = o[80]
        c[80] = mid80 + 2.0
        h[80] = mid80 + 800.0
        l[80] = mid80 - 800.0
        # Inject 7-bar dead-feed block at indices 120..126
        for k in range(120, 127):
            o[k] = h[k] = l[k] = c[k] = 45123.0
        # Inject 10-minute gap after index 150
        ts[151:] += 600

        cts, co, ch, cl, cc, bad_m, audit = clean_m1_ohlc_causal(ts, o, h, l, c)
        self.assertEqual(audit["n_dups"], 1)
        self.assertEqual(audit["n_bad_ohlc"], 1)
        self.assertGreaterEqual(audit["n_spike_bars"], 1)
        self.assertGreaterEqual(audit["n_dead_feed"], 3)
        self.assertGreaterEqual(audit["n_gap_breaks"], 1)
        self.assertEqual(len(cts), len(bad_m))
        self.assertTrue(np.all(ch >= cl))
        self.assertTrue(np.all(np.diff(cts) > 0))

    def test_02_stage2_all_66_features_strict_causality(self):
        ts, o, h, l, c = _make_synth_m1_arrays(1200, seed=7)
        fit_end_ts = int(ts[700])
        X_clean, atr1_c, atr5_c, hmm, _ = build_lgbm_pro_features(
            ts, o, h, l, c, hmm_model=None, fit_end_ts=fit_end_ts
        )
        self.assertEqual(X_clean.shape, (1200, len(LGBM_PRO_FEAT_NAMES)))
        self.assertTrue(np.all(np.isfinite(X_clean)))

        # Corrupt ALL bars strictly after t0 = 900 by ±50% (preserving valid OHLC ordering)
        t0 = 900
        mult = np.where(np.arange(1200 - (t0 + 1)) % 2 == 0, 1.5, 0.5)
        oc, hc, lc, cc = o.copy(), h.copy(), l.copy(), c.copy()
        oc[t0 + 1 :] *= mult
        hc[t0 + 1 :] *= mult
        lc[t0 + 1 :] *= mult
        cc[t0 + 1 :] *= mult
        hi_f = np.maximum.reduce([oc, hc, lc, cc])
        lo_f = np.minimum.reduce([oc, hc, lc, cc])
        hc, lc = hi_f, lo_f

        X_corr, atr1_k, atr5_k, _, _ = build_lgbm_pro_features(
            ts, oc, hc, lc, cc, hmm_model=hmm, fit_end_ts=None
        )
        d_x = float(np.max(np.abs(X_clean[: t0 + 1] - X_corr[: t0 + 1])))
        d_a1 = float(np.max(np.abs(atr1_c[: t0 + 1] - atr1_k[: t0 + 1])))
        d_a5 = float(np.max(np.abs(atr5_c[: t0 + 1] - atr5_k[: t0 + 1])))
        self.assertEqual(d_x, 0.0, f"Feature causality leak detected: max_diff={d_x}")
        self.assertEqual(d_a1, 0.0, f"ATR1 leak: {d_a1}")
        self.assertEqual(d_a5, 0.0, f"ATR5 leak: {d_a5}")

    def test_03_platt_calibration_monotone_and_bounded(self):
        rng = np.random.default_rng(11)
        p = np.linspace(0.05, 0.95, 500)
        y = (rng.random(500) < p).astype(np.int8)
        cal = fit_platt_calibrator(p, y)
        pc = apply_platt_calibrator(p, cal)
        self.assertTrue(np.all(pc > 0.0) and np.all(pc < 1.0))
        self.assertTrue(np.all(np.diff(pc) >= -1e-12))

    def test_04_fh_mfe_targets_respect_gaps_and_bad_mask(self):
        ts, o, h, l, c = _make_synth_m1_arrays(100, seed=13)
        ts[50:] += 600  # break contiguity between 49 and 50
        bad = np.zeros(100, dtype=bool)
        bad[20] = True
        atr5 = np.full(100, 40.0, dtype=np.float64)
        vf, yf, fr, vm, ym = build_fh_and_mfe_targets_nb(
            ts, h, l, c, atr5, bad,
            np.array([1, 5, 10], dtype=np.int64),
            np.array([5, 10], dtype=np.int64),
        )
        self.assertFalse(vf[20, 0])
        self.assertFalse(vm[20, 0])
        self.assertFalse(vf[49, 0])  # gap blocks +1m crossing 49->50
        self.assertFalse(vf[45, 1])  # gap blocks +5m crossing 45->50
        self.assertTrue(vf[44, 1])   # 44+5=49 stays contiguous
        self.assertTrue(np.all(ym[vm] >= 0.0))

    def test_05_live_helper_causality_and_speed(self):
        import lightgbm as lgb

        ts, o, h, l, c = _make_synth_m1_arrays(700, seed=21)
        X, _, _, hmm, _ = build_lgbm_pro_features(ts, o, h, l, c, hmm_model=None, fit_end_ts=int(ts[450]))
        rng = np.random.default_rng(22)
        y_bin = rng.integers(0, 2, size=len(X))
        sel_idx = list(range(20))
        clf = lgb.LGBMClassifier(n_estimators=10, num_leaves=7, verbose=-1, n_jobs=1).fit(X[:, sel_idx], y_bin)
        reg = lgb.LGBMRegressor(n_estimators=10, num_leaves=7, verbose=-1, n_jobs=1).fit(X[:, sel_idx], rng.random(len(X)))
        bundle = {
            "selected_idx": sel_idx,
            "blend_weight_ts": 0.25,
            "models": {
                "ts_short": clf, "ts_med": clf,
                "fh": {f"+{m}m": clf for m in (1, 2, 3, 5, 7, 10)},
                "mfe": {"+5m": reg, "+10m": reg},
            },
            "platt_cals": {"ts_short": None, "ts_med": None, "fh": {}},
        }
        df1 = pd.DataFrame({"ts": ts, "open": o, "high": h, "low": l, "close": c})
        df1_c = df1.copy()
        df1_c.loc[650:, ["open", "high", "low", "close"]] *= 1.5
        hi_f = df1_c[["open", "high", "low", "close"]].max(axis=1)
        lo_f = df1_c[["open", "high", "low", "close"]].min(axis=1)
        df1_c["high"], df1_c["low"] = hi_f, lo_f

        r1 = predict_lgbm_pro_live(df1.iloc[:650].reset_index(drop=True), bundle, hmm)
        r2 = predict_lgbm_pro_live(df1_c.iloc[:650].reset_index(drop=True), bundle, hmm)
        self.assertEqual(float(np.max(np.abs(r1["p_cur"] - r2["p_cur"]))), 0.0)

        t0 = time.perf_counter()
        _ = predict_lgbm_pro_live(df1, bundle, hmm)
        ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(ms, 250.0, f"Live helper unexpectedly slow: {ms:.1f}ms")


if __name__ == "__main__":
    unittest.main(verbosity=2)
