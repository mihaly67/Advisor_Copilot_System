#!/usr/bin/env python3
"""
optuna_rabiner_hmm.py — Rabiner Causal Gaussian-HMM Optuna Hiperparaméter Optimalizáló
=======================================================================================
Optimalizálja a 6-állapotú Gaussi HMM modellt a maximális OOS rezsim-szeparabilitásért és pontosságért:
1. Feature kombinációk vizsgálata (Zajszűrt 6-dimenziós részhalmazok a 11-es poolból).
2. Skalp-reszponzív inercia-fékezés plafon (max_diag: 0.74 - 0.84 -> átlagos tartózkodási idő: 4 - 6 bár).
3. Normalizációs hiperparaméterek (QuantileTransformer n_quantiles: 1000 - 5000).
4. EM konvergencia paraméterek (tol, n_iter).
5. Gördülő anomália ablakméret (window: 8 - 16 bár) és szigma-szorzó (anomaly_k: 1.8 - 2.4).
6. Posterior simítási hőmérséklet (posterior_temp: 0.95 - 1.15).
7. Célfüggvény: OOS Log-Likelihood + ANOVA Rezsim Szeparabilitási F-arány + Bear-Bull távolság.
"""

import os
import sys
import time
import json
import pickle
import argparse
import optuna
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import f_oneway
from sklearn.preprocessing import QuantileTransformer, StandardScaler

try:
    from hmmlearn.hmm import GaussianHMM
except ImportError:
    sys.path.append("/data/ml/hmmlearn-main/src")
    from hmmlearn.hmm import GaussianHMM

sys.path.append("/data/LGBM_copilot/src")
from models.rabiner_causal_hmm import compute_hmm_features, N_STATES, STATE_NAMES

optuna.logging.set_verbosity(optuna.logging.WARNING)

DATA_DIR = Path("/data/dev/projects/z-ai-copilot/Master_csv/processed")
MODEL_DIR = Path("/data/LGBM_copilot/models")
HMM_DIR = Path("/data/LGBM_copilot/models/hmm")
STATE_DIR = Path("/data/LGBM_copilot/state")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
HMM_DIR.mkdir(parents=True, exist_ok=True)
STATE_DIR.mkdir(parents=True, exist_ok=True)

# 4 szigorúan 6-dimenziós feature jelölt készlet a downstream 15-d kompatibilitáshoz
FEATURE_CANDIDATES = {
    "standard_6": ['ret_1', 'ret_3', 'atr_pct', 'rv_5', 'rsi_7', 'poc_dist'],
    "momentum_6": ['ret_1', 'atr_pct', 'rv_10', 'rsi_14', 'mom_persist_15', 'poc_dist'],
    "speed_6":    ['ret_1', 'ret_3', 'atr_pct', 'rv_5', 'mom_persist_15', 'poc_dist'],
    "volatility_6": ['ret_1', 'atr_pct', 'rv_5', 'rsi_7', 'boll_width', 'poc_dist']
}


def make_responsive_transmat(transmat: np.ndarray, max_diag: float = 0.80) -> np.ndarray:
    """Csökkenti az öntranzíciós inerciát a reszponzív skalp váltásokhoz."""
    A = transmat.copy()
    K = len(A)
    for i in range(K):
        if A[i, i] > max_diag:
            excess = A[i, i] - max_diag
            A[i, i] = max_diag
            off_sum = np.sum(A[i]) - max_diag
            if off_sum > 1e-6:
                for j in range(K):
                    if j != i:
                        A[i, j] += excess * (A[i, j] / off_sum)
            else:
                for j in range(K):
                    if j != i:
                        A[i, j] += excess / (K - 1)
        A[i] = A[i] / np.sum(A[i])
    return A


def load_datasets(symbol: str, nrows: int = 60000) -> Tuple[pd.DataFrame, pd.DataFrame]:
    inst = symbol.upper()
    if inst == "BTCUSD":
        train_path = DATA_DIR / "bars_5m_full_BTCUSD.csv"
        oos_path = DATA_DIR / "bars_5m_kulon_vizsga_BTCUSD.csv"
    elif inst == "XAUUSD":
        train_path = DATA_DIR / "bars_5m_full.csv"
        oos_path = DATA_DIR / "bars_5m_kulon_vizsga_XAUUSD.csv"
    else:
        train_path = DATA_DIR / f"bars_5m_full_{inst}.csv"
        oos_path = DATA_DIR / f"bars_5m_kulon_vizsga_{inst}.csv"

    if not train_path.exists():
        raise FileNotFoundError(f"Nem található az 5m train fájl: {train_path}")
    if not oos_path.exists():
        raise FileNotFoundError(f"Nem található az 5m OOS fájl: {oos_path}")

    df_train = pd.read_csv(train_path)
    if len(df_train) > nrows:
        df_train = df_train.tail(nrows).reset_index(drop=True)
    df_oos = pd.read_csv(oos_path)

    print(f"📖 Adatok betöltve: Train={len(df_train):,} bár, OOS (külön vizsga)={len(df_oos):,} bár")
    return df_train, df_oos


def run_optuna_hmm(symbol: str, n_trials: int = 25, nrows: int = 60000):
    inst = symbol.upper()
    print("\n" + "=" * 90)
    print(f"🧠 [{inst}] RABINER GAUSSIAN-HMM OPTUNA OPTIMALIZÁLÓ ({n_trials} trial)")
    print("=" * 90)

    df_train, df_oos = load_datasets(inst, nrows)

    print("✨ Teljes feature mátrix előszámítása...")
    feat_train_df = compute_hmm_features(df_train)
    feat_oos_df = compute_hmm_features(df_oos)

    db_path = f"sqlite:///{STATE_DIR}/optuna_hmm_{inst}.db"
    study_name = f"optuna_hmm_{inst}_v3"

    study = optuna.create_study(
        study_name=study_name,
        storage=db_path,
        load_if_exists=False,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42)
    )

    def objective(trial: optuna.Trial) -> float:
        feat_choice = trial.suggest_categorical("feature_set", list(FEATURE_CANDIDATES.keys()))
        selected_features = FEATURE_CANDIDATES[feat_choice]

        max_diag = trial.suggest_float("max_diag", 0.74, 0.84, step=0.02)
        n_quantiles = trial.suggest_int("n_quantiles", 1000, 5000, step=1000)
        tol = trial.suggest_float("tol", 5e-5, 5e-4, log=True)
        n_iter = trial.suggest_int("n_iter", 90, 150, step=15)
        posterior_temp = trial.suggest_float("posterior_temp", 0.95, 1.15, step=0.05)
        window = trial.suggest_int("window", 8, 16, step=2)
        anomaly_k = trial.suggest_float("anomaly_k", 1.8, 2.4, step=0.1)

        X_train_raw = feat_train_df[selected_features].values
        X_oos_raw = feat_oos_df[selected_features].values

        qt = QuantileTransformer(output_distribution='normal', n_quantiles=min(n_quantiles, len(X_train_raw)//10), random_state=42)
        X_tr_norm = qt.fit_transform(X_train_raw)
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr_norm)

        X_oos_norm = qt.transform(X_oos_raw)
        X_oos_scaled = scaler.transform(X_oos_norm)

        # 3 Multi-start EM próba
        best_m = None
        best_ll = -np.inf
        for seed_idx in range(3):
            m = GaussianHMM(
                n_components=N_STATES,
                covariance_type='diag',
                n_iter=n_iter,
                tol=tol,
                random_state=seed_idx * 31 + 42,
                implementation='log'
            )
            try:
                m.fit(X_tr_scaled)
                ll = m.score(X_tr_scaled)
                if ll > best_ll:
                    best_ll = ll
                    best_m = m
            except Exception:
                pass

        if best_m is None:
            return -100.0

        # Inercia-fékezés alkalmazása
        best_m.transmat_ = make_responsive_transmat(best_m.transmat_, max_diag=max_diag)
        durations = 1.0 / (1.0 - np.diag(best_m.transmat_) + 1e-9)
        avg_dur = float(np.mean(durations))

        # OOS Log-Likelihood per bar
        try:
            oos_ll = float(best_m.score(X_oos_scaled))
            oos_ll_bar = oos_ll / len(X_oos_scaled)
        except Exception:
            return -100.0

        # Állapotok szeparabilitása: Hozam (ret_1) szerinti felbontás
        ret_col = 'ret_1'
        ret_idx = selected_features.index(ret_col)
        state_means = best_m.means_[:, ret_idx]
        sorted_indices = np.argsort(state_means)

        bull_mean = float(state_means[sorted_indices[-1]])
        bear_mean = float(state_means[sorted_indices[0]])
        spread = bull_mean - bear_mean  # Divergencia (minél nagyobb, annál jobb)

        # OOS állapot predikciók ANOVA F-tesztje a szeparabilitásért
        try:
            oos_hidden = best_m.predict(X_oos_scaled)
            returns_by_state = [X_oos_raw[oos_hidden == k, ret_idx] for k in range(N_STATES) if np.sum(oos_hidden == k) > 10]
            if len(returns_by_state) >= 3:
                f_val, _ = f_oneway(*returns_by_state)
                f_val = float(f_val) if not np.isnan(f_val) else 0.0
            else:
                f_val = 0.0
        except Exception:
            f_val = 0.0

        # Inercia büntetés: cél az átlagos 4.5 - 5.2 bar tartózkodás
        inertia_penalty = max(0.0, abs(avg_dur - 4.8) - 0.6) * 3.0

        # Kvantitatív Fitness
        fitness = oos_ll_bar + (f_val / 25.0) + (spread * 2.0) - inertia_penalty

        trial.set_user_attr("oos_ll_bar", round(oos_ll_bar, 3))
        trial.set_user_attr("anova_f", round(f_val, 2))
        trial.set_user_attr("bear_bull_spread", round(spread, 3))
        trial.set_user_attr("avg_duration_bars", round(avg_dur, 2))
        trial.set_user_attr("train_ll", round(best_ll, 2))

        return float(fitness)

    print(f"⏳ Optuna tanulmány indítása ({n_trials} trial)...")
    study.optimize(objective, n_trials=n_trials)

    best = study.best_trial
    bp = best.params
    print("\n" + "=" * 90)
    print(f"🏆 [{inst} HMM] LEGJOBB TRIAL #{best.number} (Fitness: {best.value:.2f}):")
    print(f"  Feature készlet : {bp['feature_set']} -> {FEATURE_CANDIDATES[bp['feature_set']]}")
    print(f"  Max Diag Plafon : {bp['max_diag']:.2f}")
    print(f"  N Quantiles     : {bp['n_quantiles']}")
    print(f"  EM Tol / Iter   : {bp['tol']:.6f} / {bp['n_iter']}")
    print(f"  Window / Anom k : {bp['window']} bár / {bp['anomaly_k']:.1f} sigma")
    print(f"  Posterior Temp  : {bp['posterior_temp']:.2f}")
    print(f"  OOS LL/bár      : {best.user_attrs.get('oos_ll_bar')}")
    print(f"  ANOVA F-szint   : {best.user_attrs.get('anova_f')}")
    print(f"  Bear-Bull Spread: {best.user_attrs.get('bear_bull_spread')} sigma")
    print(f"  Átlagos Tartózkodás: {best.user_attrs.get('avg_duration_bars')} bár")
    print("=" * 90)

    # -------------------------------------------------------------------------
    # Végső HMM Modell Betanítása a Győztes Hiperparaméterekkel
    # -------------------------------------------------------------------------
    print(f"\n🚀 [{inst}] Végső optimális HMM modell betanítása (5 EM próba)...")
    best_features = FEATURE_CANDIDATES[bp['feature_set']]
    X_train_raw = feat_train_df[best_features].values

    qt = QuantileTransformer(output_distribution='normal', n_quantiles=min(bp['n_quantiles'], len(X_train_raw)//10), random_state=42)
    X_tr_norm = qt.fit_transform(X_train_raw)
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr_norm)

    best_final_model = None
    best_final_ll = -np.inf
    for seed_idx in range(5):
        m = GaussianHMM(
            n_components=N_STATES,
            covariance_type='diag',
            n_iter=bp['n_iter'],
            tol=bp['tol'],
            random_state=seed_idx * 23 + 42,
            implementation='log'
        )
        try:
            m.fit(X_tr_scaled)
            ll = m.score(X_tr_scaled)
            if ll > best_final_ll:
                best_final_ll = ll
                best_final_model = m
        except Exception:
            pass

    # Skalp-reszponzív inercia-fékezés a győztes max_diag-gal
    best_final_model.transmat_ = make_responsive_transmat(best_final_model.transmat_, max_diag=bp['max_diag'])
    durs = 1.0 / (1.0 - np.diag(best_final_model.transmat_) + 1e-9)

    ret_idx = best_features.index('ret_1')
    means = best_final_model.means_
    state_order = np.argsort(means[:, ret_idx]).tolist()

    print("\n📊 Optimális HMM Állapotok Rangsora:")
    for rank, s in enumerate(state_order):
        ret_val = means[s, ret_idx]
        print(f"  Rank {rank} ({STATE_NAMES[rank]}): State #{s} -> Return={ret_val:+.3f} σ")

    # LL statisztika és anomália küszöb
    window = bp['window']
    step = max(1, len(X_tr_scaled) // 2000)
    lls = []
    for i in range(window, len(X_tr_scaled), step):
        chunk = X_tr_scaled[i-window:i]
        try:
            lls.append(best_final_model.score(chunk))
        except Exception:
            pass
    lls_valid = np.array(lls)
    mean_ll = float(np.mean(lls_valid))
    std_ll = float(np.std(lls_valid))
    threshold_ll = mean_ll - bp['anomaly_k'] * std_ll

    ll_stats = {
        'mean': mean_ll,
        'std': std_ll,
        'threshold': threshold_ll,
        'p5': float(np.percentile(lls_valid, 5)),
        'min': float(np.min(lls_valid)),
        'max': float(np.max(lls_valid))
    }

    payload = {
        'model': best_final_model,
        'qt': qt,
        'scaler': scaler,
        'feature_cols': best_features,
        'n_states': N_STATES,
        'state_names': STATE_NAMES,
        'state_order': state_order,
        'll_stats': ll_stats,
        'window': window,
        'posterior_temp': bp['posterior_temp'],
        'instrument': inst,
        'timeframe': '5m',
        'n_samples': len(X_train_raw),
        'optuna_params': bp,
        'optuna_metrics': best.user_attrs,
        'trained_at': datetime.now().isoformat()
    }

    # Mentések
    save_path_hmm = HMM_DIR / f"{inst}_hmm_v1.pkl"
    save_path_model = MODEL_DIR / f"{inst}_hmm_v1.pkl"
    inst_dir = MODEL_DIR / inst
    inst_dir.mkdir(parents=True, exist_ok=True)
    save_path_inst = inst_dir / f"{inst}_hmm_v1.pkl"

    for p in [save_path_hmm, save_path_model, save_path_inst]:
        with open(p, "wb") as f:
            pickle.dump(payload, f)

    trial_summary = {
        "symbol": inst,
        "best_trial_number": best.number,
        "best_fitness": best.value,
        "params": bp,
        "user_attrs": best.user_attrs,
        "expected_durations_bars": [round(float(d), 2) for d in durs]
    }
    summary_file = STATE_DIR / f"best_optuna_hmm_{inst}.json"
    with open(summary_file, "w") as f:
        json.dump(trial_summary, f, indent=2)

    print(f"\n💾 Optimális HMM modell elmentve ide: {save_path_hmm}")
    print(f"📄 Összegző JSON: {summary_file}")
    return trial_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rabiner HMM Optuna Kereső")
    parser.add_argument("--symbol", type=str, default="BTCUSD", help="BTCUSD, XAUUSD, US500, EURUSD")
    parser.add_argument("--trials", type=int, default=25, help="Optuna trialok száma")
    parser.add_argument("--nrows", type=int, default=60000, help="Betöltendő bárok száma")
    args = parser.parse_args()

    run_optuna_hmm(symbol=args.symbol, n_trials=args.trials, nrows=args.nrows)
