#!/usr/bin/env python3
"""
train_mtf_chart_predictor.py
============================
A TRA-TCN MTF 5 idősíkjával (1m, 2m, 3m, 5m, 10m) pontosan azonos időablakokra
tanítja fel a Csartelemző Prediktort (LightGBM + GPU Residual MLP Ensemble).
"""

import os
import json
import time
import argparse
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, accuracy_score

from chart_predictor_features import FEATURE_COLS, extract_chart_features, build_scalp_targets
from train_chart_predictor import (
    SYMBOL_FILES,
    OUT_DIR,
    train_lgbm,
    train_seq_nn_gpu,
    predict_seq_nn_probs,
    fit_temperature,
    apply_temperature,
    evaluate_oos_trading,
)

TF_RULES = {
    "1m": None,
    "2m": "2min",
    "3m": "3min",
    "5m": "5min",
    "10m": "10min",
}


def resample_ohlc(df_m1: pd.DataFrame, rule: str | None) -> pd.DataFrame:
    if rule is None:
        return df_m1.copy()
    d = df_m1.copy()
    d["Timestamp"] = pd.to_datetime(d["Timestamp"])
    d = d.set_index("Timestamp")
    agg = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
    }
    res = d.resample(rule).agg(agg).dropna().reset_index()
    return res


DROP_LONG_LOOKBACK = {
    "fibo_pos_240", "fibo_pos_60", "dist_eq60_atr", "in_ote_bull_60", "in_ote_bear_60",
    "dist_hi60_atr", "dist_lo60_atr", "ssl_sweep_60", "bsl_sweep_60",
    "dist_tdo_atr", "h1_ema_diff_atr", "h1_rsi_norm", "h1_fibo_pos", "h1_smc_bias",
    "ema_diff_15_60_atr", "atr_ratio_14_60", "hour_sin", "hour_cos",
}


def train_symbol_mtf(symbol: str, max_m1_bars: int = 200000, horizon_bars: int = 12, atr_mult: float = 1.1, epochs: int = 14, use_optuna: bool = False, micro_30m: bool = False):
    sym = symbol.upper()
    cfg = SYMBOL_FILES[sym]
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()

    sel_cols = [c for c in FEATURE_COLS if c not in DROP_LONG_LOOKBACK] if micro_30m else list(FEATURE_COLS)
    lgb_params = None
    if use_optuna:
        rep_path = os.path.join(OUT_DIR, "shap_optuna_3m_report.json")
        if os.path.exists(rep_path):
            with open(rep_path, "r", encoding="utf-8") as f:
                rep = json.load(f).get(sym, {})
            dead = set(rep.get("dead_features_lt_0025", []))
            if dead:
                sel_cols = [c for c in FEATURE_COLS if c not in dead]
            bp = rep.get("best_optuna_params", {})
            if bp:
                lgb_params = {
                    "objective": "multiclass",
                    "num_class": 3,
                    "n_estimators": 600,
                    "learning_rate": bp["learning_rate"],
                    "num_leaves": bp["num_leaves"],
                    "max_depth": bp["max_depth"],
                    "min_child_samples": bp["min_child_samples"],
                    "subsample": bp["subsample"],
                    "subsample_freq": 1,
                    "colsample_bytree": bp["colsample_bytree"],
                    "reg_alpha": bp["reg_alpha"],
                    "reg_lambda": bp["reg_lambda"],
                    "class_weight": "balanced",
                    "random_state": 42,
                    "n_jobs": -1,
                    "verbose": -1,
                }
    print(f"\n{'='*70}")
    print(f"🚀 [{sym}] 5-Idősíkos Csartelemző Prediktor (1m–10m | H={horizon_bars} | Feat={len(sel_cols)} | Optuna={bool(lgb_params)})")
    print(f"{'='*70}")

    df_tr_m1 = pd.read_csv(cfg["train"], usecols=["Timestamp", "Open", "High", "Low", "Close"]).tail(max_m1_bars).reset_index(drop=True)
    df_ex_m1 = pd.read_csv(cfg["exam"], usecols=["Timestamp", "Open", "High", "Low", "Close"]).reset_index(drop=True)

    tf_summary = {}
    for tf, rule in TF_RULES.items():
        df_tr_tf = resample_ohlc(df_tr_m1, rule)
        df_ex_tf = resample_ohlc(df_ex_m1, rule)

        feat_tr_all = build_scalp_targets(extract_chart_features(df_tr_tf), horizon_bars=horizon_bars, atr_mult=atr_mult)
        feat_ex = build_scalp_targets(extract_chart_features(df_ex_tf), horizon_bars=horizon_bars, atr_mult=atr_mult)

        split_idx = int(len(feat_tr_all) * 0.80)
        purge = 10
        df_tr = feat_tr_all.iloc[: max(100, split_idx - purge)]
        df_va = feat_tr_all.iloc[split_idx:]

        X_tr = df_tr[sel_cols].values.astype(np.float32)
        y_tr = df_tr["target"].values.astype(np.int64)
        X_va = df_va[sel_cols].values.astype(np.float32)
        y_va = df_va["target"].values.astype(np.int64)
        X_ex = feat_ex[sel_cols].values.astype(np.float32)
        y_ex = feat_ex["target"].values.astype(np.int64)

        if lgb_params is not None:
            import lightgbm as lgb_lib
            lgbm_model = lgb_lib.LGBMClassifier(**lgb_params)
            lgbm_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb_lib.early_stopping(stopping_rounds=35, verbose=False)])
        else:
            lgbm_model = train_lgbm(X_tr, y_tr, X_va, y_va)
        p_va_lgb_raw = lgbm_model.predict_proba(X_va)
        p_ex_lgb_raw = lgbm_model.predict_proba(X_ex)
        t_lgbm = fit_temperature(p_va_lgb_raw, y_va)
        p_va_lgb = apply_temperature(p_va_lgb_raw, t_lgbm)
        p_ex_lgb = apply_temperature(p_ex_lgb_raw, t_lgbm)

        seq_len = 32
        nn_stride = 4 if len(X_tr) > 100000 else 2
        nn_net, nn_scaler, _ = train_seq_nn_gpu(X_tr, y_tr, X_va, y_va, seq_len=seq_len, epochs=epochs, batch_size=512, stride=nn_stride)
        p_va_nn_raw = predict_seq_nn_probs(nn_net, nn_scaler, X_va, seq_len=seq_len)
        p_ex_nn_raw = predict_seq_nn_probs(nn_net, nn_scaler, X_ex, seq_len=seq_len)
        t_nn = fit_temperature(p_va_nn_raw, y_va)
        p_va_nn = apply_temperature(p_va_nn_raw, t_nn)
        p_ex_nn = apply_temperature(p_ex_nn_raw, t_nn)

        best_w, best_f1 = 0.5, -1.0
        for w in [0.0, 0.25, 0.5, 0.75, 1.0]:
            f1 = f1_score(y_va, (w * p_va_lgb + (1.0 - w) * p_va_nn).argmax(axis=1), average="macro")
            if f1 > best_f1:
                best_f1 = f1
                best_w = w

        p_ex_ens = best_w * p_ex_lgb + (1.0 - best_w) * p_ex_nn
        bt = evaluate_oos_trading(feat_ex, p_ex_ens, horizon_bars, cfg["spread_bps"], conf_thresh=0.45)
        acc = float(accuracy_score(y_ex, p_ex_ens.argmax(axis=1)))

        lgb_path = os.path.join(OUT_DIR, f"lgbm_{sym}_{tf}.txt")
        nn_path = os.path.join(OUT_DIR, f"nn_{sym}_{tf}.pt")
        meta_path = os.path.join(OUT_DIR, f"ensemble_{sym}_{tf}_meta.json")

        lgbm_model.booster_.save_model(lgb_path)
        torch.save(
            {
                "model_arch": "seq_conv_attn",
                "seq_len": seq_len,
                "hidden_dim": 96,
                "state_dict": nn_net.state_dict(),
                "scaler_mean": nn_scaler.mean_.tolist(),
                "scaler_scale": nn_scaler.scale_.tolist(),
                "feature_cols": sel_cols,
                "horizon": horizon_bars,
                "atr_mult": atr_mult,
            },
            nn_path,
        )
        meta = {
            "symbol": sym,
            "tf": tf,
            "model_arch": "seq_conv_attn",
            "seq_len": seq_len,
            "horizon_bars": horizon_bars,
            "atr_mult": atr_mult,
            "selected_features": sel_cols,
            "temp_lgbm": t_lgbm,
            "temp_nn": t_nn,
            "w_lgbm": best_w,
            "w_nn": round(1.0 - best_w, 4),
            "oos_acc": round(acc, 4),
            "oos_conf45": bt,
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        tf_summary[tf] = meta
        print(
            f"  [{tf:>3s}] w_LGB={best_w:.2f} | OOS Acc={acc:.3f} | "
            f"Conf>=0.45: {bt['trades']:3d} kötés, WR={bt['win_rate']:5.1f}%, PF={bt['profit_factor']:5.2f}, "
            f"Net={bt['net_atr']:6.2f} ATR | VetoHit={bt['copilot_veto_hit_rate']:5.1f}%"
        )

    print(f"✅ [{sym}] 5 TF kész ({time.time()-t0:.1f}s)")
    return tf_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", type=str, default="ALL")
    parser.add_argument("--use-optuna", action="store_true")
    parser.add_argument("--micro-30m", action="store_true")
    args = parser.parse_args()
    syms = list(SYMBOL_FILES.keys()) if args.symbol.upper() == "ALL" else [s.strip().upper() for s in args.symbol.split(",")]
    res = {}
    for s in syms:
        res[s] = train_symbol_mtf(s, use_optuna=args.use_optuna, micro_30m=args.micro_30m)
    with open(os.path.join(OUT_DIR, "mtf_all_symbols_summary.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
