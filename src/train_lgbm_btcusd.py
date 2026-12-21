#!/usr/bin/env python3
"""
train_lgbm_btcusd.py
====================
1. Szint: Tiszta LightGBM (LGBM) betanítása és szigorú Out-Of-Sample (OOS)
tesztelése a valós IC Markets BTCUSD bróker-algo elleni éjszakai adatokon.
"""

import os
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import accuracy_score, classification_report

CSV_PATH = "/data/LGBM_copilot/logs/grid55_analytics.csv"
MODEL_OUT = "/data/LGBM_copilot/models/lgbm_btcusd_tactical.txt"
META_OUT = "/data/LGBM_copilot/models/lgbm_btcusd_tactical_meta.json"


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["ts"] = pd.to_datetime(d["timestamp"])
    d = d.sort_values("ts").reset_index(drop=True)

    # Ár-momentum és volatilitás (1 sor ~ 15 mp)
    d["ret_15s"] = d["bid"].diff(1).fillna(0.0)
    d["ret_30s"] = d["bid"].diff(2).fillna(0.0)
    d["ret_60s"] = d["bid"].diff(4).fillna(0.0)
    d["ret_120s"] = d["bid"].diff(8).fillna(0.0)
    d["vol_60s"] = d["bid"].rolling(4).std().fillna(0.0)
    d["vol_180s"] = d["bid"].rolling(12).std().fillna(0.0)
    d["range_120s"] = (d["bid"].rolling(8).max() - d["bid"].rolling(8).min()).fillna(0.0)

    # SMC & Likviditási távolságok
    d["dist_eq"] = d["bid"] - d["eq_level"]
    d["dist_floor"] = d["bid"] - d["floor"]
    d["dist_ceil"] = d["ceiling"] - d["bid"]
    d["bias_num"] = d["bias"].map({"BULLISH": 1, "BEARISH": -1}).fillna(0)
    d["has_ssl"] = d["sweep_zone"].fillna("").str.contains("SSL").astype(int)
    d["has_bsl"] = d["sweep_zone"].fillna("").str.contains("BSL").astype(int)

    # Készlet és Pending nyomás (Order Book Clamp jellemzők)
    d["skew"] = d["buy_count"] - d["sell_count"]
    d["total_pos"] = d["buy_count"] + d["sell_count"]
    d["total_pend"] = d["pend_bl"] + d["pend_sl"] + d["pend_bs"] + d["pend_ss"]
    d["pend_imbalance"] = (d["pend_bl"] + d["pend_bs"]) - (d["pend_sl"] + d["pend_ss"])
    d["pl_skew"] = d["buy_pl"] - d["sell_pl"]

    # Idő jellemzők
    d["hour"] = d["ts"].dt.hour
    d["minute"] = d["ts"].dt.minute

    # Célérték (következő 60 mp = +4 sor, vagy +120 mp = +8 sor)
    d["fwd_60s"] = d["bid"].shift(-4) - d["bid"]
    d["fwd_120s"] = d["bid"].shift(-8) - d["bid"]

    # 3 osztályos cél: 1 = BUY (>= +15$), 2 = SELL (<= -15$), 0 = HOLD (zaj)
    thr = 15.0
    d["target"] = 0
    d.loc[d["fwd_60s"] >= thr, "target"] = 1
    d.loc[d["fwd_60s"] <= -thr, "target"] = 2

    return d.dropna(subset=["fwd_60s", "fwd_120s"]).reset_index(drop=True)


def main():
    df_raw = pd.read_csv(CSV_PATH)
    df = build_features(df_raw)

    feature_cols = [
        "spread", "ret_15s", "ret_30s", "ret_60s", "ret_120s",
        "vol_60s", "vol_180s", "range_120s",
        "dist_eq", "dist_floor", "dist_ceil", "bias_num", "has_ssl", "has_bsl",
        "buy_count", "sell_count", "skew", "total_pos",
        "pend_bl", "pend_sl", "pend_bs", "pend_ss", "total_pend", "pend_imbalance",
        "buy_pl", "sell_pl", "pl_skew"
    ]

    split_idx = int(len(df) * 0.70)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:].copy()

    X_train, y_train = train_df[feature_cols], train_df["target"]
    X_test, y_test = test_df[feature_cols], test_df["target"]

    print(f"Dataset: {len(df)} rows | Train: {len(train_df)} | OOS Test: {len(test_df)}")
    print("Train class dist:", y_train.value_counts().to_dict())
    print("Test  class dist:", y_test.value_counts().to_dict())

    model = lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.04,
        num_leaves=15,
        max_depth=4,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=42,
        verbose=-1
    )
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)
    preds = model.predict(X_test)

    print("\n=== OUT-OF-SAMPLE CLASSIFICATION REPORT ===")
    print(f"Overall Accuracy: {accuracy_score(y_test, preds):.3f}")
    print(classification_report(y_test, preds, target_names=["HOLD", "BUY", "SELL"], zero_division=0))

    # Feature importance
    imp = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("=== TOP 10 FEATURES (LGBM) ===")
    for k, v in imp.head(10).items():
        print(f"  {k:18s}: {v}")

    # OOS Backtest szimuláció különböző konfidencia küszöbökön (0.01 lot, $6 spread költséggel)
    print("\n=== OOS BACKTEST SZIMULÁCIÓ (0.01 lot, 60s tartás, $6.00 spread levonva) ===")
    test_df["p_hold"] = probs[:, 0]
    test_df["p_buy"] = probs[:, 1]
    test_df["p_sell"] = probs[:, 2]

    for conf in [0.35, 0.42, 0.48, 0.55]:
        trades = 0
        wins = 0
        net_pts = 0.0
        last_trade_idx = -4
        for idx, row in test_df.reset_index(drop=True).iterrows():
            if idx - last_trade_idx < 4:  # nincs átfedő 60s kötés
                continue
            spr = float(row["spread"])
            if row["p_buy"] >= conf and row["p_buy"] > row["p_sell"]:
                pnl_pts = float(row["fwd_60s"]) - spr
                trades += 1
                if pnl_pts > 0:
                    wins += 1
                net_pts += pnl_pts
                last_trade_idx = idx
            elif row["p_sell"] >= conf and row["p_sell"] > row["p_buy"]:
                pnl_pts = -float(row["fwd_60s"]) - spr
                trades += 1
                if pnl_pts > 0:
                    wins += 1
                net_pts += pnl_pts
                last_trade_idx = idx
        wr = (wins / trades * 100.0) if trades > 0 else 0.0
        net_usd = net_pts * 0.01
        print(f"  Conf >= {conf:.2f} | Kötések: {trades:3d} | WinRate: {wr:5.1f}% | Nettó Pont: {net_pts:+7.2f}$ | Nettó (0.01 lot): ${net_usd:+.2f}")

    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    model.booster_.save_model(MODEL_OUT)
    with open(META_OUT, "w") as f:
        json.dump({"features": feature_cols, "classes": ["HOLD", "BUY", "SELL"]}, f, indent=2)
    print(f"\nModel saved to: {MODEL_OUT}")


if __name__ == "__main__":
    main()
