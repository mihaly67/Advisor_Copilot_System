#!/usr/bin/env python3
"""
statistical_analyzer.py
=======================
Szabványos tudományos, statisztikai és gépi tanulási elemző modul a projekt minden
jövőbeli élő és visszatesztelt kiértékeléséhez.

Kötelező könyvtárak:
  - Pandas (adatmanipuláció, idősorok, alapstatisztika)
  - NumPy (mátrixműveletek, numerikus számítások)
  - SciPy (scipy.stats: Shapiro-Wilk, Mann-Whitney U, Welch t, Spearman/Pearson)
  - Statsmodels (OLS részletes R-szerű összefoglaló, p-értékek, ARIMA/idősor)
  - Pingouin (hatásméretek, olvasható nem-paraméteres/paraméteres próbák)
  - Scikit-learn (Logisztikus regresszió, RandomForest fontosság, PCA)
"""

import re
import sys
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import pingouin as pg
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


def run_full_analysis(
    csv_path: str = "/data/LGBM_copilot/logs/grid55_analytics.csv",
    log_path: str = "/data/tmp/smc_live_trader.log",
    since_ts: str = "2026-11-27 18:01:00",
):
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    df["open_pos"] = df["buy_count"] + df["sell_count"]
    df["imbalance"] = df["buy_count"] - df["sell_count"]
    df["abs_imbalance"] = df["imbalance"].abs()
    df["pend_total"] = df["pend_bl"] + df["pend_sl"] + df["pend_bs"] + df["pend_ss"]
    df["dist_to_eq"] = df["bid"] - df["eq_level"]
    df["has_sweep"] = (~df["sweep_zone"].astype(str).str.contains("Nincs", na=False)).astype(int)
    df["is_bull_bias"] = (df["bias"] == "BULLISH").astype(int)
    df["delta_eq_next"] = df["equity"].shift(-1) - df["equity"]

    sub = df[df["timestamp"] >= since_ts].dropna(subset=["delta_eq_next"]).copy()
    print(f"=== STATISZTIKAI ELEMZÉS (since={since_ts}, n={len(sub)}) ===")
    if len(sub) < 5:
        print("Nincs elég adat.")
        return

    eq0, eq1 = sub["equity"].iloc[0], sub["equity"].iloc[-1]
    print(f"Equity: ${eq0:,.2f} -> ${eq1:,.2f} (net: ${eq1-eq0:+.2f})")
    print(
        f"TotPL: mean=${sub['total_pl'].mean():+.2f}, median=${sub['total_pl'].median():+.2f}, "
        f"std=${sub['total_pl'].std():.2f} | OpenPos mean={sub['open_pos'].mean():.2f} | "
        f"ZeroPend={(sub['pend_total']==0).mean()*100:.1f}%"
    )

    # SciPy + Pingouin csoportpróba (Kiegyensúlyozott vs Aszimmetrikus)
    g_bal = sub[sub["abs_imbalance"] <= 1]["total_pl"]
    g_imb = sub[sub["abs_imbalance"] >= 2]["total_pl"]
    if len(g_bal) > 3 and len(g_imb) > 3:
        mwu = pg.mwu(g_bal, g_imb, alternative="two-sided")
        print("\n[Pingouin Mann-Whitney U: |BUY-SELL|<=1 vs >=2]")
        print(mwu.to_string())

    # Statsmodels OLS
    feats = ["open_pos", "abs_imbalance", "pend_total", "has_sweep", "is_bull_bias"]
    X = sm.add_constant(sub[feats])
    model = sm.OLS(sub["total_pl"], X).fit()
    print(f"\n[Statsmodels OLS -> total_pl] R^2={model.rsquared:.4f}, Adj.R^2={model.rsquared_adj:.4f}")
    for k in model.params.index:
        print(f"  {k:14s}: coef={model.params[k]:+.4f}, t={model.tvalues[k]:+.2f}, p={model.pvalues[k]:.3e}")

    # Scikit-learn: LogReg, RF, PCA
    y_bin = (sub["delta_eq_next"] > 0).astype(int).values
    if len(np.unique(y_bin)) == 2:
        X_sk = sub[feats + ["total_pl"]].values
        X_sc = StandardScaler().fit_transform(X_sk)
        clf = LogisticRegression(random_state=42).fit(X_sc, y_bin)
        rf = RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42).fit(X_sk, y_bin)
        pca = PCA(n_components=2).fit(X_sc)
        print(f"\n[Scikit-learn] Pozitív lépésarány: {y_bin.mean()*100:.1f}% | PCA(2): {pca.explained_variance_ratio_.round(3)}")
        for fn, lc, rfi in zip(feats + ["total_pl"], clf.coef_[0], rf.feature_importances_):
            print(f"  {fn:14s}: LogReg={lc:+.3f} | RF_imp={rfi:.3f}")


if __name__ == "__main__":
    ts = sys.argv[1] if len(sys.argv) > 1 else "2026-11-27 18:01:00"
    run_full_analysis(since_ts=ts)
