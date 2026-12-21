#!/usr/bin/env python3
"""
optuna_shap_chart_predictor.py
==============================
Szigorú szivárgásmentes SHAP feature-audit és Optuna hiperparaméter-optimalizálás
mind a 4 instrumentumra (BTCUSD, XAUUSD, US500, EURUSD):
  1. SHAP TreeExplainer a validációs halmazon -> felesleges (közel 0 hatású) feature-ök azonosítása
  2. Optuna TPESampler (kizárólag Train/Val halmazon!) -> LightGBM + shap_top_k hangolása
  3. Összehasonlító mérés az érintetlen OOS vizsgaadaton (Előtte 62 feat vs. SHAP+Optuna)
"""

import os
import json
import time
import argparse
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import optuna
import shap
from sklearn.metrics import f1_score, accuracy_score

from chart_predictor_features import FEATURE_COLS, extract_chart_features, build_scalp_targets
from train_chart_predictor import SYMBOL_FILES, OUT_DIR, evaluate_oos_trading
from train_mtf_chart_predictor import resample_ohlc

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")


def analyze_symbol_shap_optuna(
    symbol: str,
    tf: str = "3m",
    horizon_bars: int = 5,
    atr_mult: float = 0.55,
    max_m1_bars: int = 200000,
    n_trials: int = 20,
) -> dict:
    sym = symbol.upper()
    cfg = SYMBOL_FILES[sym]
    rule = None if tf == "1m" else f"{tf.replace('m', '')}min"
    t0 = time.time()

    print(f"\n{'='*72}")
    print(f"🔬 [{sym} | {tf}] SHAP Feature-Audit & Optuna Optimalizálás ({n_trials} próba)")
    print(f"{'='*72}")

    df_tr_m1 = pd.read_csv(cfg["train"], usecols=["Timestamp", "Open", "High", "Low", "Close"]).tail(max_m1_bars).reset_index(drop=True)
    df_ex_m1 = pd.read_csv(cfg["exam"], usecols=["Timestamp", "Open", "High", "Low", "Close"]).reset_index(drop=True)

    df_tr_tf = resample_ohlc(df_tr_m1, rule)
    df_ex_tf = resample_ohlc(df_ex_m1, rule)

    feat_tr_all = build_scalp_targets(extract_chart_features(df_tr_tf), horizon_bars=horizon_bars, atr_mult=atr_mult)
    feat_ex = build_scalp_targets(extract_chart_features(df_ex_tf), horizon_bars=horizon_bars, atr_mult=atr_mult)

    split_idx = int(len(feat_tr_all) * 0.80)
    purge = 10
    df_tr = feat_tr_all.iloc[: max(100, split_idx - purge)]
    df_va = feat_tr_all.iloc[split_idx:]

    X_tr_full = df_tr[FEATURE_COLS]
    y_tr = df_tr["target"].values.astype(np.int64)
    X_va_full = df_va[FEATURE_COLS]
    y_va = df_va["target"].values.astype(np.int64)
    X_ex_full = feat_ex[FEATURE_COLS]
    y_ex = feat_ex["target"].values.astype(np.int64)

    # 1. Alap (62 feature) LightGBM betöltése vagy tanítása SHAP-hoz
    base_model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=5,
        min_child_samples=80,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=2.0,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    base_model.fit(
        X_tr_full.values,
        y_tr,
        eval_set=[(X_va_full.values, y_va)],
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )
    p_ex_base = base_model.predict_proba(X_ex_full.values)
    bt_ex_base = evaluate_oos_trading(feat_ex, p_ex_base, horizon_bars, cfg["spread_bps"], conf_thresh=0.45)

    # 2. SHAP TreeExplainer a validációs halmaz 2000 mintáján (szigorúan OOS vizsga érintése nélkül!)
    n_shap = min(2000, len(X_va_full))
    shap_idx = np.linspace(0, len(X_va_full) - 1, n_shap, dtype=int)
    X_shap = X_va_full.iloc[shap_idx].values

    explainer = shap.TreeExplainer(base_model)
    sv = explainer.shap_values(X_shap)
    # shap >= 0.45 list vagy 3D array (n_samples, n_features, n_classes)
    if isinstance(sv, list):
        mean_abs_shap = np.mean([np.abs(s).mean(axis=0) for s in sv], axis=0)
    else:
        sv_arr = np.asarray(sv)
        if sv_arr.ndim == 3:
            mean_abs_shap = np.abs(sv_arr).mean(axis=(0, 2))
        else:
            mean_abs_shap = np.abs(sv_arr).mean(axis=0)

    shap_series = pd.Series(mean_abs_shap, index=FEATURE_COLS).sort_values(ascending=False)
    dead_feats = shap_series[shap_series < 0.0005].index.tolist()

    print("   🏆 Top 10 Feature (SHAP mean|φ|):")
    for fn, val in shap_series.head(10).items():
        print(f"      • {fn:<24s}: {val:.5f}")
    print(f"   🗑️  Valóban halott / <0.0005 SHAP feature-ök: {len(dead_feats)} db -> {dead_feats}")

    # 3. Optuna optimalizálás kizárólag a Train/Val halmazon!
    ordered_feats = shap_series.index.tolist()

    def objective(trial: optuna.Trial) -> float:
        top_k = trial.suggest_categorical("shap_top_k", [25, 35, 45, len(FEATURE_COLS)])
        sel_cols = ordered_feats[:top_k]

        params = {
            "objective": "multiclass",
            "num_class": 3,
            "n_estimators": 600,
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.06, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "min_child_samples": trial.suggest_int("min_child_samples", 40, 220),
            "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 0.95),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.1, 8.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 12.0, log=True),
            "class_weight": "balanced",
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }
        m = lgb.LGBMClassifier(**params)
        m.fit(
            df_tr[sel_cols].values,
            y_tr,
            eval_set=[(df_va[sel_cols].values, y_va)],
            callbacks=[lgb.early_stopping(stopping_rounds=35, verbose=False)],
        )
        p_va = m.predict_proba(df_va[sel_cols].values)
        f1 = f1_score(y_va, p_va.argmax(axis=1), average="macro")
        bt_va = evaluate_oos_trading(df_va, p_va, horizon_bars, cfg["spread_bps"], conf_thresh=0.45)

        # Validációs összetett cél: Macro-F1 + normalizált validációs PF/Net (ha van elég kötés)
        net_bonus = np.tanh(bt_va["net_atr"] / 30.0) * 0.04 if bt_va["trades"] >= 15 else -0.05
        return float(f1 + net_bonus)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_p = study.best_params
    best_k = best_p["shap_top_k"]
    sel_cols = ordered_feats[:best_k]

    opt_params = {
        "objective": "multiclass",
        "num_class": 3,
        "n_estimators": 600,
        "learning_rate": best_p["learning_rate"],
        "num_leaves": best_p["num_leaves"],
        "max_depth": best_p["max_depth"],
        "min_child_samples": best_p["min_child_samples"],
        "subsample": best_p["subsample"],
        "subsample_freq": 1,
        "colsample_bytree": best_p["colsample_bytree"],
        "reg_alpha": best_p["reg_alpha"],
        "reg_lambda": best_p["reg_lambda"],
        "class_weight": "balanced",
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    opt_model = lgb.LGBMClassifier(**opt_params)
    opt_model.fit(
        df_tr[sel_cols].values,
        y_tr,
        eval_set=[(df_va[sel_cols].values, y_va)],
        callbacks=[lgb.early_stopping(stopping_rounds=35, verbose=False)],
    )
    p_ex_opt = opt_model.predict_proba(feat_ex[sel_cols].values)
    bt_ex_opt = evaluate_oos_trading(feat_ex, p_ex_opt, horizon_bars, cfg["spread_bps"], conf_thresh=0.45)

    print(
        f"   📊 OOS Összehasonlítás ({tf}, Conf>=0.45):\n"
        f"      • Alap (62 feat):       {bt_ex_base['trades']:3d} kötés | WR={bt_ex_base['win_rate']:5.1f}% | PF={bt_ex_base['profit_factor']:5.2f} | Net={bt_ex_base['net_atr']:6.2f} ATR | VetoHit={bt_ex_base['copilot_veto_hit_rate']:5.1f}%\n"
        f"      • SHAP({best_k})+Optuna:     {bt_ex_opt['trades']:3d} kötés | WR={bt_ex_opt['win_rate']:5.1f}% | PF={bt_ex_opt['profit_factor']:5.2f} | Net={bt_ex_opt['net_atr']:6.2f} ATR | VetoHit={bt_ex_opt['copilot_veto_hit_rate']:5.1f}%"
    )

    return {
        "symbol": sym,
        "tf": tf,
        "elapsed_sec": round(time.time() - t0, 1),
        "top_15_shap": {k: round(float(v), 5) for k, v in shap_series.head(15).items()},
        "dead_features_lt_0025": dead_feats,
        "best_optuna_params": best_p,
        "oos_baseline_62": bt_ex_base,
        "oos_shap_optuna": bt_ex_opt,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", type=str, default="ALL")
    parser.add_argument("--tf", type=str, default="3m")
    parser.add_argument("--trials", type=int, default=20)
    args = parser.parse_args()

    syms = list(SYMBOL_FILES.keys()) if args.symbol.upper() == "ALL" else [args.symbol.upper()]
    report = {}
    for s in syms:
        report[s] = analyze_symbol_shap_optuna(s, tf=args.tf, n_trials=args.trials)

    out_path = os.path.join(OUT_DIR, f"shap_optuna_{args.tf}_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Teljes SHAP + Optuna riport mentve: {out_path}")


if __name__ == "__main__":
    main()
