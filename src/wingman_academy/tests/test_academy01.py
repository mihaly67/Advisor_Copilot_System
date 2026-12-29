#!/usr/bin/env python3
"""Unit tests for ACADEMY-01: causality (== 0.0), zero 1m/5m overlap, 3d purge+embargo."""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import pandas as pd

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v9_guerrilla.features import BAR_PRICE_COLS
from wingman_academy import BAR_SEC, EMBARGO_SEC
from wingman_academy.data_5m_1m import (
    build_price_features_causal,
    compute_atr_array,
    compute_exact_1m_labels,
    filter_hmm_7col,
    fit_hmm_5m_train_only,
    make_expanding_splits,
)
from wingman_academy.tcn_multi_horizon import build_extra_v3_features


def _make_synth_5m(n: int = 800, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = np.arange(n, dtype=np.int64) * BAR_SEC + int(pd.Timestamp("2025-01-01T00:00:00Z").timestamp())
    ret = rng.normal(0.0, 120.0, size=n)
    cl = 70000.0 + np.cumsum(ret)
    op = np.concatenate(([cl[0]], cl[:-1]))
    hi = np.maximum(op, cl) + rng.uniform(5.0, 120.0, size=n)
    lo = np.minimum(op, cl) - rng.uniform(5.0, 120.0, size=n)
    return pd.DataFrame({
        "dt": pd.to_datetime(ts, unit="s", utc=True),
        "ts": ts,
        "year": pd.to_datetime(ts, unit="s", utc=True).year.astype(np.int32),
        "open": op,
        "high": hi,
        "low": lo,
        "close": cl,
    })


class TestAcademy01(unittest.TestCase):
    def test_price_and_v3_features_causality_pm50(self) -> None:
        df = _make_synth_5m(800, seed=11)
        t_cut = 500
        f_base = build_price_features_causal(df)
        e_base = build_extra_v3_features(df, f_base)

        for mult in (1.5, 0.5):
            df_c = df.copy()
            for col in ("open", "high", "low", "close"):
                df_c.loc[df_c.index > t_cut, col] *= mult
            f_cor = build_price_features_causal(df_c)
            e_cor = build_extra_v3_features(df_c, f_cor)
            diff_p = float(np.max(np.abs(
                f_base.loc[:t_cut, BAR_PRICE_COLS].to_numpy() - f_cor.loc[:t_cut, BAR_PRICE_COLS].to_numpy()
            )))
            diff_e = float(np.max(np.abs(
                e_base.loc[:t_cut].to_numpy() - e_cor.loc[:t_cut].to_numpy()
            )))
            self.assertEqual(diff_p, 0.0, f"Price feature leak mult={mult}: {diff_p}")
            self.assertEqual(diff_e, 0.0, f"V3 extra feature leak mult={mult}: {diff_e}")

    def test_hmm_forward_filter_causality_pm50(self) -> None:
        df = _make_synth_5m(800, seed=22)
        t_cut = 550
        f_base = build_price_features_causal(df)
        hmm = fit_hmm_5m_train_only(f_base, df["ts"].to_numpy(), int(df["ts"].iloc[400]))
        h_base = filter_hmm_7col(hmm, f_base)

        for mult in (1.5, 0.5):
            df_c = df.copy()
            for col in ("open", "high", "low", "close"):
                df_c.loc[df_c.index > t_cut, col] *= mult
            f_cor = build_price_features_causal(df_c)
            h_cor = filter_hmm_7col(hmm, f_cor)
            diff = float(np.max(np.abs(h_base[: t_cut + 1] - h_cor[: t_cut + 1])))
            self.assertEqual(diff, 0.0, f"HMM filter leak mult={mult}: {diff}")

    def test_zero_overlap_1m_labels(self) -> None:
        df = _make_synth_5m(50, seed=33)
        ts_5m = df["ts"].to_numpy()
        t0 = ts_5m[0]
        n_m1 = 50 * 5 + 30
        m1_ts = t0 + np.arange(n_m1, dtype=np.int64) * 60
        m1_c = 70000.0 + np.arange(n_m1, dtype=np.float64) * 10.0
        m1_h = m1_c + 5.0
        m1_l = m1_c - 5.0
        # Set 5m close to exact last 1m close inside bar (`t0 + 240`)
        c_5m = m1_c[np.arange(50) * 5 + 4]
        atr = np.full(50, 100.0)
        lbl = compute_exact_1m_labels(ts_5m, c_5m, atr, m1_ts, m1_h, m1_l, m1_c, bar_sec=BAR_SEC)
        # For bar 0 (start=t0, close_ts=t0+300), +1m close is at index 5 (t0+300): gain must be exact +10.0!
        self.assertAlmostEqual(float(lbl["ret_pts"][0, 0]), 10.0, places=4)
        # +5m close is at index 9 (t0+540): gain must be exact +50.0!
        self.assertAlmostEqual(float(lbl["ret_pts"][0, 3]), 50.0, places=4)
        # +10m close is at index 14 (t0+840): gain must be exact +100.0!
        self.assertAlmostEqual(float(lbl["ret_pts"][0, 5]), 100.0, places=4)
        self.assertTrue(bool(lbl["all_valid"][0]))
        self.assertEqual(int(lbl["label_end_ts"][0]), int(t0 + 300 + 600))

    def test_purge_and_embargo_gap(self) -> None:
        t0 = int(pd.Timestamp("2022-01-01T00:00:00Z").timestamp())
        entry_ts = t0 + np.arange(0, 800 * 86400, 3600, dtype=np.int64)
        label_end_ts = entry_ts + 900
        sp = make_expanding_splits(entry_ts, label_end_ts, test_year=2023, embargo_sec=EMBARGO_SEC)
        self.assertTrue(np.any(sp["fit_mask"]))
        self.assertTrue(np.any(sp["val_mask"]))
        self.assertTrue(np.any(sp["test_mask"]))
        self.assertLess(int(label_end_ts[sp["fit_mask"]].max()), sp["fit_end_ts"])
        self.assertLessEqual(sp["fit_end_ts"], sp["val_start_ts"] - EMBARGO_SEC)
        self.assertLess(int(label_end_ts[sp["val_mask"]].max()), sp["test_start_ts"] - EMBARGO_SEC)
        self.assertGreaterEqual(int(entry_ts[sp["test_mask"]].min()), sp["test_start_ts"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
