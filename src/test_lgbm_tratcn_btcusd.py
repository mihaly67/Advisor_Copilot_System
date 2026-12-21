#!/usr/bin/env python3
"""
test_lgbm_tratcn_btcusd.py
==========================
2. Szint: LGBM + TRA-TCN (Multi-Timeframe Sinkhorn TRA-TCN) fúzió tesztelése
a valós IC Markets BTCUSD éjszakai csatán (grid55_analytics.csv).
"""

import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import accuracy_score, classification_report

sys.path.insert(0, "/data/LGBM_copilot/src")
sys.path.insert(0, "/data/LGBM_copilot/src/advisor")

from tra_tcn_mtf import MultiTimeframeTRATCN
from train_lgbm_btcusd import build_features

CSV_PATH = "/data/LGBM_copilot/logs/grid55_analytics.csv"


def main():
    df_raw = pd.read_csv(CSV_PATH)
    df_raw["ts"] = pd.to_datetime(df_raw["timestamp"])
    df_raw = df_raw.sort_values("ts").reset_index(drop=True)

    # 1. Építsünk 1m OHLCV gyertyákat a 15s tick-pillanatképekből
    df_idx = df_raw.set_index("ts")
    m1 = df_idx["bid"].resample("1min").ohlc().dropna()
    m1["volume"] = df_idx["bid"].resample("1min").count().reindex(m1.index).fillna(1.0)
    m1 = m1.reset_index().rename(columns={"ts": "time"})
    print(f"M1 gyertyák száma az éjszakai adatból: {len(m1)}")

    # 2. Indítsuk a BTCUSD TRA-TCN MTF motort
    tcn = MultiTimeframeTRATCN(symbol="BTCUSD")
    if not tcn.is_ready:
        print("❌ TRA-TCN nem állt fel!")
        return

    # 3. Futtassuk le a TRA-TCN inferenciát minden 15s sorhoz (csak a múltbeli M1 gyertyákig, 0 lookahead!)
    tcn_1m_long, tcn_1m_short, tcn_1m_neut = [], [], []
    tcn_2m_long, tcn_2m_short = [], []
    tcn_w_long, tcn_w_short = [], []
    tcn_delta = []

    m1_times = m1["time"].values
    cache_min = None
    last_res = None

    for i, row in df_raw.iterrows():
        cur_min = row["ts"].floor("1min")
        if cur_min != cache_min:
            sub_m1 = m1[m1["time"] <= cur_min]
            if len(sub_m1) >= 60:
                last_res = tcn.evaluate_all(sub_m1.tail(200).copy())
            else:
                last_res = None
            cache_min = cur_min

        if last_res and "timeframes" in last_res:
            tfs = last_res["timeframes"]
            r1 = tfs.get("1m", {})
            r2 = tfs.get("2m", {})
            tcn_1m_long.append(float(r1.get("p_long", 0.33)))
            tcn_1m_short.append(float(r1.get("p_short", 0.33)))
            tcn_1m_neut.append(float(r1.get("p_neutral", 0.34)))
            tcn_2m_long.append(float(r2.get("p_long", 0.33)))
            tcn_2m_short.append(float(r2.get("p_short", 0.33)))
            tcn_w_long.append(float(last_res.get("weighted_p_long", 0.33)))
            tcn_w_short.append(float(last_res.get("weighted_p_short", 0.33)))
            tcn_delta.append(float(last_res.get("weighted_delta", 0.0)))
        else:
            tcn_1m_long.append(0.33)
            tcn_1m_short.append(0.33)
            tcn_1m_neut.append(0.34)
            tcn_2m_long.append(0.33)
            tcn_2m_short.append(0.33)
            tcn_w_long.append(0.33)
            tcn_w_short.append(0.33)
            tcn_delta.append(0.0)

    df_raw["tcn_1m_long"] = tcn_1m_long
    df_raw["tcn_1m_short"] = tcn_1m_short
    df_raw["tcn_1m_neut"] = tcn_1m_neut
    df_raw["tcn_2m_long"] = tcn_2m_long
    df_raw["tcn_2m_short"] = tcn_2m_short
    df_raw["tcn_w_long"] = tcn_w_long
    df_raw["tcn_w_short"] = tcn_w_short
    df_raw["tcn_delta"] = tcn_delta

    df = build_features(df_raw)
    # Csak ott értékelünk, ahol már van legalább 60 M1 gyertya (valódi TRA-TCN jel)
    df = df.iloc[240:].reset_index(drop=True)

    feature_cols = [
        "spread", "ret_15s", "ret_30s", "ret_60s", "ret_120s",
        "vol_60s", "vol_180s", "range_120s",
        "dist_eq", "dist_floor", "dist_ceil", "bias_num", "has_ssl", "has_bsl",
        "buy_count", "sell_count", "skew", "total_pos",
        "pend_bl", "pend_sl", "pend_bs", "pend_ss", "total_pend", "pend_imbalance",
        "buy_pl", "sell_pl", "pl_skew",
        "tcn_1m_long", "tcn_1m_short", "tcn_1m_neut",
        "tcn_2m_long", "tcn_2m_short", "tcn_w_long", "tcn_w_short", "tcn_delta"
    ]

    split_idx = int(len(df) * 0.65)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:].copy()

    X_train, y_train = train_df[feature_cols], train_df["target"]
    X_test, y_test = test_df[feature_cols], test_df["target"]

    print(f"\nFusion Dataset (after 60m warmup): {len(df)} | Train: {len(train_df)} | OOS Test: {len(test_df)}")

    model = lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.04,
        num_leaves=15,
        max_depth=4,
        min_child_samples=15,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=42,
        verbose=-1
    )
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)
    preds = model.predict(X_test)

    print("\n=== LGBM + TRA-TCN OUT-OF-SAMPLE CLASSIFICATION REPORT ===")
    print(f"Overall Accuracy: {accuracy_score(y_test, preds):.3f}")
    print(classification_report(y_test, preds, target_names=["HOLD", "BUY", "SELL"], zero_division=0))

    imp = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("=== TOP 10 FEATURES (LGBM + TRA-TCN) ===")
    for k, v in imp.head(10).items():
        print(f"  {k:18s}: {v}")

    print("\n=== OOS BACKTEST SZIMULÁCIÓ (LGBM + TRA-TCN, 0.01 lot, $6 spread levonva) ===")
    test_df["p_hold"] = probs[:, 0]
    test_df["p_buy"] = probs[:, 1]
    test_df["p_sell"] = probs[:, 2]

    for conf in [0.35, 0.42, 0.48, 0.55]:
        trades, wins, net_pts = 0, 0, 0.0
        last_trade_idx = -4
        for idx, row in test_df.reset_index(drop=True).iterrows():
            if idx - last_trade_idx < 4:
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
        print(f"  Conf >= {conf:.2f} | Kötések: {trades:3d} | WinRate: {wr:5.1f}% | Nettó Pont: {net_pts:+7.2f}$ | Nettó (0.01 lot): ${net_pts*0.01:+.2f}")

    # Teljes adaton újratanítva elmentjük éles használatra
    import os, json
    model_full = lgb.LGBMClassifier(
        n_estimators=200, learning_rate=0.04, num_leaves=15, max_depth=4,
        min_child_samples=15, subsample=0.8, colsample_bytree=0.8,
        class_weight="balanced", random_state=42, verbose=-1
    )
    model_full.fit(df[feature_cols], df["target"])
    out_pt = "/data/LGBM_copilot/models/lgbm_btcusd_tcn_fusion.txt"
    out_meta = "/data/LGBM_copilot/models/lgbm_btcusd_tcn_fusion_meta.json"
    os.makedirs(os.path.dirname(out_pt), exist_ok=True)
    model_full.booster_.save_model(out_pt)
    with open(out_meta, "w") as f:
        json.dump({"features": feature_cols, "classes": ["HOLD", "BUY", "SELL"]}, f, indent=2)
    print(f"\nFusion model saved to: {out_pt}")


if __name__ == "__main__":
    main()
