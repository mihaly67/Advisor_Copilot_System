#!/usr/bin/env python3
"""Unit tests for ACADEMY-02: strict SMC causality (== 0.0), mega-box exclusion, 3d embargo."""
from __future__ import annotations

import sys
import unittest

import numpy as np
import pandas as pd

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy import BAR_SEC, EMBARGO_SEC
from wingman_academy.smc_short_horizon import (
    MAX_ZONE_ATR,
    _causal_smc_kernel,
    add_v2_interaction_features,
    build_causal_smc_features,
)


def _make_synth_5m(n: int = 1200, seed: int = 17) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = np.arange(n, dtype=np.int64) * BAR_SEC + int(pd.Timestamp("2025-01-01T00:00:00Z").timestamp())
    ret = rng.normal(0.0, 140.0, size=n)
    cl = 70000.0 + np.cumsum(ret)
    op = np.concatenate(([cl[0]], cl[:-1]))
    hi = np.maximum(op, cl) + rng.uniform(10.0, 140.0, size=n)
    lo = np.minimum(op, cl) - rng.uniform(10.0, 140.0, size=n)
    return pd.DataFrame({
        "dt": pd.to_datetime(ts, unit="s", utc=True),
        "ts": ts,
        "year": pd.to_datetime(ts, unit="s", utc=True).year.astype(np.int32),
        "open": op,
        "high": hi,
        "low": lo,
        "close": cl,
    })


class TestAcademy02(unittest.TestCase):
    def test_smc_full_causality_pm50(self) -> None:
        df = _make_synth_5m(1200, seed=101)
        # Cut strictly at an hour boundary (multiple of 12 bars of 5m) so closing 15m/1h bars align cleanly
        t_cut = 803  # bar 803 closes at exact 1h boundary (804*5m = 67h)
        f_base, _, z_base = build_causal_smc_features(df)
        i_base = add_v2_interaction_features(f_base)

        for mult in (1.5, 0.5):
            df_c = df.copy()
            for col in ("open", "high", "low", "close"):
                df_c.loc[df_c.index > t_cut, col] *= mult
            f_cor, _, z_cor = build_causal_smc_features(df_c)
            i_cor = add_v2_interaction_features(f_cor)

            diff_f = float(np.max(np.abs(f_base.loc[:t_cut].to_numpy() - f_cor.loc[:t_cut].to_numpy())))
            diff_i = float(np.max(np.abs(i_base.loc[:t_cut].to_numpy() - i_cor.loc[:t_cut].to_numpy())))
            # Active zones (NaN must match NaN)
            zb = np.nan_to_num(z_base[: t_cut + 1], nan=-1.0)
            zc = np.nan_to_num(z_cor[: t_cut + 1], nan=-1.0)
            diff_z = float(np.max(np.abs(zb - zc)))
            self.assertEqual(diff_f, 0.0, f"SMC feature leak mult={mult}: {diff_f}")
            self.assertEqual(diff_i, 0.0, f"SMC interaction leak mult={mult}: {diff_i}")
            self.assertEqual(diff_z, 0.0, f"SMC zone leak mult={mult}: {diff_z}")

    def test_smc_mid_hour_causality_pm50(self) -> None:
        df = _make_synth_5m(1000, seed=202)
        t_cut = 617  # intentionally NOT aligned to 15m or 1h close!
        f_base, _, _ = build_causal_smc_features(df)
        for mult in (1.5, 0.5):
            df_c = df.copy()
            for col in ("open", "high", "low", "close"):
                df_c.loc[df_c.index > t_cut, col] *= mult
            f_cor, _, _ = build_causal_smc_features(df_c)
            diff_f = float(np.max(np.abs(f_base.loc[:t_cut].to_numpy() - f_cor.loc[:t_cut].to_numpy())))
            self.assertEqual(diff_f, 0.0, f"Mid-hour HTF leak mult={mult}: {diff_f}")

    def test_megabox_exclusion(self) -> None:
        # Huge 10*ATR FVG gap must be excluded from active zones!
        n = 40
        o = np.full(n, 70000.0)
        h = np.full(n, 70050.0)
        l = np.full(n, 69950.0)
        c = np.full(n, 70000.0)
        atr = np.full(n, 100.0)
        # Create a 1000-pt bullish gap (10 * ATR > 6 * ATR) at bar 10
        o[10:] = 71100.0
        h[10:] = 71150.0
        l[10:] = 71050.0
        c[10:] = 71100.0
        feats, zones = _causal_smc_kernel(o, h, l, c, atr, 3, MAX_ZONE_ATR, 0.12, 100)
        self.assertEqual(float(feats[15, 17]), 0.0, "Mega-box > 6*ATR FVG must be excluded!")
        self.assertTrue(np.isnan(zones[15, 0]) and np.isnan(zones[15, 1]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
