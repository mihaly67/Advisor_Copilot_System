#!/usr/bin/env python3
"""
train_rabiner_hmm.py — Rabiner Point-in-Time 6-Állapotú GaussianHMM Tréning & Kalibráció
========================================================================================
Tanítja a megújult 6-állapotú HMM modellt BTCUSD-re és XAUUSD-re 5 perces gyertyákon:
1. Feature-ök: ['ret_1', 'atr_pct', 'rv_10', 'rsi_14', 'mom_persist_15', 'poc_dist']
   (Zajszűrt, a trendstabilitást és forgalmi VWAP pozíciót támogató indikátorok).
2. Szigorú hozam-alapú állapotrendezés (Bear -> Bull) a címkecserélődés (label switching) ellen.
3. Multi-start EM optimalizáció (5 trial).
4. Mentés: /data/LGBM_copilot/models/hmm/{symbol}_hmm_v1.pkl
"""

import os
import sys
import time
import pickle
import warnings
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer, StandardScaler

try:
    from hmmlearn.hmm import GaussianHMM
except ImportError:
    sys.path.append('/data/ml/hmmlearn-main/src')
    from hmmlearn.hmm import GaussianHMM

sys.path.append("/data/LGBM_copilot/src")
from models.rabiner_causal_hmm import compute_hmm_features, HMM_FEATURES, N_STATES, STATE_NAMES

DATA_DIR = Path("/data/dev/projects/z-ai-copilot/Master_csv/processed")
MODEL_DIR = Path("/data/LGBM_copilot/models")
HMM_DIR = Path("/data/LGBM_copilot/models/hmm")
HMM_DIR.mkdir(parents=True, exist_ok=True)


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


def train_symbol_hmm(symbol: str, nrows: int = 60000):
    inst = symbol.upper()
    print("\n" + "=" * 80)
    print(f"🧠 [HMM TRAINING] {inst} 5M GAUSSIAN-HMM — SKALP-RESZPONZÍV SPECIFIKÁCIÓ")
    print("=" * 80)

    if inst == "BTCUSD":
        csv_path = DATA_DIR / "bars_5m_full_BTCUSD.csv"
    elif inst == "XAUUSD":
        csv_path = DATA_DIR / "bars_5m_full.csv"
    else:
        csv_path = DATA_DIR / f"bars_5m_full_{inst}.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"Nem található az 5m adatfájl: {csv_path}")

    df = pd.read_csv(csv_path)
    if len(df) > nrows:
        df = df.tail(nrows).reset_index(drop=True)

    print(f"📖 Betöltve {len(df):,} db 5 perces bár.")
    feat_df = compute_hmm_features(df)
    X_raw = feat_df[HMM_FEATURES].values
    print(f"✨ Feature mátrix kész: {X_raw.shape}")

    # Normalizáció: QuantileTransformer (normális eloszlásra) + StandardScaler
    qt = QuantileTransformer(output_distribution='normal', n_quantiles=min(5000, len(X_raw)//10), random_state=42)
    X_norm = qt.fit_transform(X_raw)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_norm)

    # Multi-start EM illesztés
    print("⏳ Multi-start EM illesztés (5 kísérlet)...")
    best_model = None
    best_ll = -np.inf

    for trial in range(5):
        m = GaussianHMM(
            n_components=N_STATES,
            covariance_type='diag',
            n_iter=120,
            tol=1e-4,
            random_state=trial * 23 + 42,
            implementation='log'
        )
        try:
            m.fit(X_scaled)
            ll = m.score(X_scaled)
            print(f"  [Trial {trial+1}/5] Log-Likelihood: {ll:.2f}")
            if ll > best_ll:
                best_ll = ll
                best_model = m
        except Exception as e:
            print(f"  [Trial {trial+1}/5] Hiba: {e}")

    print(f"\n★ Legjobb HMM modell kiválasztva: Log-Likelihood = {best_ll:.2f}")

    # Skalp-reszponzív inercia-fékezés (max_diag=0.80 -> átlag 5 bar tartózkodás 18 bar helyett)
    print(f"⚡ Eredeti transmat diagonális: {np.round(np.diag(best_model.transmat_), 3)}")
    best_model.transmat_ = make_responsive_transmat(best_model.transmat_, max_diag=0.80)
    print(f"⚡ Skalp-reszponzív transmat diagonális: {np.round(np.diag(best_model.transmat_), 3)}")
    dur = 1.0 / (1.0 - np.diag(best_model.transmat_) + 1e-9)
    print(f"⚡ Új várható tartózkodási idők: {np.round(dur, 1)} bar")

    # Szigorú állapotrendezés hozam (ret_1) szerint: Bear -> Bull
    ret_idx = HMM_FEATURES.index('ret_1')
    means = best_model.means_
    state_order = np.argsort(means[:, ret_idx]).tolist()

    print("\n📊 Állapotok hozam alapú fix rangsora:")
    for rank, s in enumerate(state_order):
        ret_val = means[s, ret_idx]
        vol_val = means[s, HMM_FEATURES.index('atr_pct')]
        print(f"  Rank {rank} ({STATE_NAMES[rank]}): State #{s} -> Return={ret_val:+.3f} σ, Volatility={vol_val:+.3f} σ")

    # LL statisztika
    window = 12  # 12 * 5m = 60 perces gördülő kontextus (a korábbi 150 perc helyett)
    step = max(1, len(X_scaled) // 2000)
    lls = []
    for i in range(window, len(X_scaled), step):
        chunk = X_scaled[i-window:i]
        try:
            lls.append(best_model.score(chunk))
        except Exception:
            pass
    lls_valid = np.array(lls)
    mean_ll = float(np.mean(lls_valid))
    std_ll = float(np.std(lls_valid))
    threshold_ll = mean_ll - 2.0 * std_ll

    ll_stats = {
        'mean': mean_ll,
        'std': std_ll,
        'threshold': threshold_ll,
        'p5': float(np.percentile(lls_valid, 5)),
        'min': float(np.min(lls_valid)),
        'max': float(np.max(lls_valid))
    }
    print(f"📏 Log-Likelihood küszöbök: Átlag={mean_ll:.2f}, Std={std_ll:.2f}, Anomália={threshold_ll:.2f}")

    payload = {
        'model': best_model,
        'qt': qt,
        'scaler': scaler,
        'feature_cols': HMM_FEATURES,
        'n_states': N_STATES,
        'state_names': STATE_NAMES,
        'state_order': state_order,
        'll_stats': ll_stats,
        'window': window,
        'posterior_temp': 1.05,
        'instrument': inst,
        'timeframe': '5m',
        'n_samples': len(X_raw),
        'trained_at': datetime.now().isoformat()
    }

    save_path_hmm = HMM_DIR / f"{inst}_hmm_v1.pkl"
    save_path_model = MODEL_DIR / f"{inst}_hmm_v1.pkl"
    inst_dir = MODEL_DIR / inst
    inst_dir.mkdir(parents=True, exist_ok=True)
    save_path_inst = inst_dir / f"{inst}_hmm_v1.pkl"

    with open(save_path_hmm, 'wb') as f:
        pickle.dump(payload, f)
    with open(save_path_model, 'wb') as f:
        pickle.dump(payload, f)
    with open(save_path_inst, 'wb') as f:
        pickle.dump(payload, f)

    print(f"💾 {inst} HMM modell sikeresen mentve ide: {save_path_hmm} és {save_path_inst}")
    return payload


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Rabiner Causal HMM Tréning")
    parser.add_argument("--symbol", type=str, default=None, help="Instrumentum szimbólum (pl. US500, EURUSD, XAUUSD, BTCUSD)")
    args = parser.parse_args()

    if args.symbol:
        train_symbol_hmm(args.symbol)
    else:
        env_sym = os.environ.get("INSTRUMENT")
        if env_sym:
            train_symbol_hmm(env_sym)
        else:
            train_symbol_hmm("BTCUSD")
            train_symbol_hmm("XAUUSD")
