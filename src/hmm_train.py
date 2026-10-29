#!/usr/bin/env python3
"""
HMM Training Pipeline — Scalper Copilot HMM Anomália Detektor

Alkalmazza a meglévő v6 pipeline-t (load_ticks, make_dollar_bars, build_features)
és hmmlearn GaussianHMM-et tanít az anomália detekcióhoz.

Pipeline:
  tick CSV → load_ticks → make_dollar_bars → build_features
  → 6 feature kiválasztás
  → QuantileTransformer(output_distribution='normal')  [Gauss-közeli, hmmlearn követelmény]
  → StandardScaler                                      [egységes skálázás]
  → GaussianHMM multi-start EM + BIC modell szelekció  [globális optimum megközelítés]
  → pickle mentés (model + qt + scaler + ll_stats)

Használat:
  python3 hmm_train.py                  # BTCUSD (alapértelmezett)
  INSTRUMENT=XAUUSD python3 hmm_train.py
"""
import os, sys, time, warnings, pickle
import numpy as np, pandas as pd
from pathlib import Path
from datetime import datetime
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent))
from instrument_config import (
    INSTRUMENT as INST, NAME, DOLLAR_THR,
    DATA_DIR, MODEL_DIR, TRAINING_FILE, MODEL_PREFIX,
)
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import QuantileTransformer, StandardScaler

# HMM feature-k (pénzügyileg indokolt subset a 46 v8 feature-ből)
HMM_FEATURES = ['ret_1', 'atr_pct', 'rv_10', 'rsi_14', 'boll_width', 'vol_imbalance']

# HMM konfig
N_STATES_GRID = [4, 6]   # csak a 2 legjobb (BIC tesztelte: n_states=4,6 a legjobb)
COVARIANCE_TYPE = 'diag'
N_ITER = 100        # 200 → 100: a logl gyorsan konvergál (Delta < 1e-5)
TOL = 1e-4
N_FITS = 5          # 10 → 5: multi-start, de 5 trial is elég a lokális optimumhoz
RANDOM_STATE = 42
HMM_WINDOW = 50
LL_THRESHOLD_SIGMA = 2.0

HMM_DIR = Path('/data/LGBM_copilot/models/hmm')
HMM_DIR.mkdir(parents=True, exist_ok=True)


def compute_bic(model, X, n_samples):
    """BIC = -2*LL + n_params*log(n). Alacsonyabb = jobb."""
    log_likelihood = model.score(X)
    K = model.n_components
    D = X.shape[1]
    cov_type = model.covariance_type
    if cov_type == 'diag':
        n_cov = K * D
    elif cov_type == 'full':
        n_cov = K * D * (D + 1) // 2
    elif cov_type == 'spherical':
        n_cov = K
    elif cov_type == 'tied':
        n_cov = D * (D + 1) // 2
    else:
        n_cov = K * D
    n_params = (K - 1) + K * (K - 1) + K * D + n_cov
    bic = -2 * log_likelihood + n_params * np.log(n_samples)
    return bic, log_likelihood, n_params


def train_hmm_multi_start(X, n_states, n_fits=N_FITS, covariance_type=COVARIANCE_TYPE):
    """Multi-start EM: n_fits futtatás, a legjobb log-likelihood megmarad.
    A Baum-Welch EM garantáltan konvergál, de lokális optimumba eshet.
    Multi-start: különböző random_state-tel indul, a legjobb nyer."""
    best_model = None
    best_ll = -np.inf
    for trial in range(n_fits):
        model = GaussianHMM(
            n_components=n_states,
            covariance_type=covariance_type,
            n_iter=N_ITER,
            tol=TOL,
            random_state=trial,
            implementation='log',  # log-tér (numerikusan stabil)
            verbose=False,
        )
        try:
            model.fit(X)
        except Exception as e:
            print(f"      [trial {trial}] fit hiba: {e}")
            continue
        ll = model.score(X)
        converged = model.monitor_.converged
        if ll > best_ll:
            best_ll = ll
            best_model = model
        if (trial + 1) % 5 == 0 or trial == n_fits - 1:
            print(f"      [trial {trial+1}/{n_fits}] best LL={best_ll:.2f}  conv={converged}", flush=True)
    return best_model, best_ll


def compute_ll_stats(model, X, window=HMM_WINDOW):
    """Log-likelihood statisztika rolling ablakonként.
    Ez adja az anomália küszöböt: tanulóhalmaz átlag - 2*std."""
    n = len(X)
    lls = np.full(n, np.nan)
    for i in range(window, n):
        chunk = X[i-window:i]
        try:
            lls[i] = model.score(chunk)
        except Exception:
            lls[i] = np.nan
    lls_valid = lls[~np.isnan(lls)]
    if len(lls_valid) == 0:
        return {'mean': 0.0, 'std': 1.0, 'threshold': -1e9, 'min': -1e9, 'max': 0.0, 'p5': -1e9}
    mean = float(np.mean(lls_valid))
    std = float(np.std(lls_valid))
    threshold = mean - LL_THRESHOLD_SIGMA * std
    return {
        'mean': mean, 'std': std, 'threshold': threshold,
        'min': float(np.min(lls_valid)), 'max': float(np.max(lls_valid)),
        'p5': float(np.percentile(lls_valid, 5)),
    }


def main():
    print("=" * 72)
    print(f"HMM TRAINING — {INST} | DOLLAR_THR=${DOLLAR_THR/1e6:.1f}M")
    print("=" * 72)

    # 1. ADATBETÖLTÉS + DOLLÁR BAR + FEATURE-ÖK (meglévő v6 pipeline)
    from scalper_copilot_v6 import load_ticks, make_dollar_bars, build_features

    train_path = DATA_DIR / TRAINING_FILE
    print(f"\n[1/6] Adatbetöltés: {train_path.name}")
    ticks = load_ticks(train_path, 'TRAIN')

    print(f"\n[2/6] Dollár bar aggregáció")
    bars = make_dollar_bars(ticks, DOLLAR_THR)

    print(f"\n[3/6] Feature építés")
    feat_df, feat_cols = build_features(bars)

    # 2. HMM FEATURE KIVÁLASZTÁS
    missing = [f for f in HMM_FEATURES if f not in feat_cols]
    if missing:
        print(f"  ⚠️ Hiányzó feature-ek: {missing}")
        print(f"  Elérhető: {feat_cols}")
        sys.exit(1)
    print(f"  HMM feature-k: {HMM_FEATURES}")
    X_raw_full = feat_df[HMM_FEATURES].values
    n_samples_full = len(X_raw_full)
    # Sub-sample: utolsó 100k minta (idősorban legfrissebb — jelenlegi rezsím)
    # A GaussianHMM paraméterbecsléshez 100k minta bőven elég (n_states*n_features param)
    # Ez ~6.6x gyorsabb training (660k → 100k) és a forward-backward nem lassú
    MAX_SAMPLES = 100000
    if n_samples_full > MAX_SAMPLES:
        X_raw = X_raw_full[-MAX_SAMPLES:]
        print(f"  Sub-sample: {n_samples_full:,} → {MAX_SAMPLES:,} (utolsó {MAX_SAMPLES//1000}k)")
    else:
        X_raw = X_raw_full
    n_samples = len(X_raw)
    print(f"  {n_samples:,} sample, {X_raw.shape[1]} feature")

    # 3. TRANSZFORMÁCIÓ: QuantileTransformer + StandardScaler
    # QuantileTransformer(output_distribution='normal') — bármilyen eloszlást
    # standard normálissá alakít (vastag farok, aszimmetria — mindegy).
    # Ez biztosítja a GaussianHMM Gauss-feltételezését.
    print(f"\n[4/6] Transzformáció (QuantileTransformer → StandardScaler)")
    qt = QuantileTransformer(
        output_distribution='normal',
        n_quantiles=min(10000, n_samples // 10),
        random_state=RANDOM_STATE,
    )
    X_normal = qt.fit_transform(X_raw)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_normal)
    print(f"  X_normal: [{X_normal.min():.3f}, {X_normal.max():.3f}]  μ={X_normal.mean():.3f}  σ={X_normal.std():.3f}")
    print(f"  X_scaled: [{X_scaled.min():.3f}, {X_scaled.max():.3f}]  μ={X_scaled.mean():.3f}  σ={X_scaled.std():.3f}")

    # 4. BIC MODELL SZELEKCIÓ (n_states grid + multi-start)
    print(f"\n[5/6] BIC modell szelekció (n_states grid + {N_FITS}-start EM)")
    results = []
    for n_states in N_STATES_GRID:
        print(f"\n  ── n_states={n_states} ──")
        t0 = time.time()
        model, ll = train_hmm_multi_start(X_scaled, n_states)
        if model is None:
            print(f"    ❌ minden trial hibás")
            continue
        bic, ll, n_params = compute_bic(model, X_scaled, n_samples)
        elapsed = time.time() - t0
        print(f"    LL={ll:.2f}  BIC={bic:.2f}  params={n_params}  conv={model.monitor_.converged}  ({elapsed:.1f}s)")
        results.append({'n_states': n_states, 'model': model, 'll': ll, 'bic': bic, 'n_params': n_params})

    if not results:
        print("\n❌ Egyetlen modell sem tanult meg — ellenőrizd az adatot!")
        sys.exit(1)

    best = min(results, key=lambda r: r['bic'])
    print(f"\n  ★ Legjobb: n_states={best['n_states']}  BIC={best['bic']:.2f}  LL={best['ll']:.2f}")

    # 5. LOG-LIKELIHOOD STATISZTIKA (anomália küszöb)
    print(f"\n[6/6] Log-likelihood statisztika (rolling ablak={HMM_WINDOW})")
    ll_stats = compute_ll_stats(best['model'], X_scaled, HMM_WINDOW)
    print(f"  mean={ll_stats['mean']:.2f}  std={ll_stats['std']:.2f}")
    print(f"  threshold (mean-{LL_THRESHOLD_SIGMA}σ)={ll_stats['threshold']:.2f}")
    print(f"  range: [{ll_stats['min']:.2f}, {ll_stats['max']:.2f}]  p5={ll_stats['p5']:.2f}")

    # 6. ÁLLAPOT NEVEK (heurisztikus: mean return alapján)
    means = best['model'].means_  # (n_states, n_features) — transzformált térben
    ret_idx = HMM_FEATURES.index('ret_1')
    state_order = np.argsort(means[:, ret_idx])  # return szerint növekvő
    STATE_NAMES = []
    for rank, s in enumerate(state_order):
        if best['n_states'] == 2:
            STATE_NAMES.append('bear' if rank == 0 else 'bull')
        elif best['n_states'] == 3:
            STATE_NAMES.append(['bear', 'neutral', 'bull'][rank])
        elif best['n_states'] == 4:
            STATE_NAMES.append(['bear', 'neutral', 'volatile', 'bull'][rank])
        elif best['n_states'] == 5:
            STATE_NAMES.append(['bear', 'mild_bear', 'neutral', 'mild_bull', 'bull'][rank])
        elif best['n_states'] == 6:
            STATE_NAMES.append(['bear', 'mild_bear', 'flat_down', 'flat_up', 'mild_bull', 'bull'][rank])
        else:
            STATE_NAMES.append(f'state_{s}')
    print(f"\n  Állapot nevek (return szerint):")
    for rank, s in enumerate(state_order):
        ret = means[s, ret_idx]
        print(f"    state {s} → {STATE_NAMES[rank]}  (ret_mean={ret:+.3f} σ)")

    # 7. MENTÉS
    model_path = HMM_DIR / f'{MODEL_PREFIX}_hmm_v1.pkl'
    payload = {
        'model': best['model'],
        'qt': qt,
        'scaler': scaler,
        'feature_cols': HMM_FEATURES,
        'n_states': best['n_states'],
        'bic': best['bic'],
        'll_stats': ll_stats,
        'state_names': STATE_NAMES,
        'state_order': state_order.tolist(),
        'window': HMM_WINDOW,
        'll_threshold_sigma': LL_THRESHOLD_SIGMA,
        'instrument': INST,
        'n_samples': n_samples,
        'trained_at': datetime.now().isoformat(),
    }
    with open(model_path, 'wb') as f:
        pickle.dump(payload, f)
    print(f"\n✅ Modell mentve: {model_path}")
    print(f"   {model_path.stat().st_size // 1024} KB")
    print(f"\nKészen áll az online detektor (hmm_anomaly_detector.py) számára.")


if __name__ == '__main__':
    main()
