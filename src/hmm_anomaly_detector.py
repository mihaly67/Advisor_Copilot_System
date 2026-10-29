#!/usr/bin/env python3
"""
HMM Online Anomália Detektor — Scalper Copilot

A bridge-ben használjuk: amikor új dollár bar zárul, meghívjuk a detect()-et.
A detektor rolling ablakban vizsgálja az utolsó N bar feature-öket:
  - Viterbi decode → rejtett állapot
  - Log-likelihood → anomália score (normál vs. szokatlan viselkedés)
  - Állapotátmenet → trendforduló / manipuláció gyanú
  - Oszcilláció → megmagyarázhatatlan ingadozás

Használat a bridge-ben:
  from hmm_anomaly_detector import HMMAnomalyDetector
  detector = HMMAnomalyDetector()  # automatikusan a megfelelő modellt tölti
  result = detector.detect(recent_features_df)
"""
import os, sys, pickle, warnings
import numpy as np, pandas as pd
from pathlib import Path
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent))
from instrument_config import INSTRUMENT as INST, MODEL_PREFIX

HMM_DIR = Path('/data/LGBM_copilot/models/hmm')

# Anomália score súlyok
W_LL = 0.4
W_TRANS = 0.35
W_OSC = 0.25
ANOMALY_WARNING = 0.3
ANOMALY_CRITICAL = 0.6


class HMMAnomalyDetector:
    """HMM alapú anomália detektor a scalper bridge-hez."""

    def __init__(self, model_path=None, instrument=None):
        inst = (instrument or INST).upper()
        prefix = MODEL_PREFIX if inst == INST else inst
        if model_path is None:
            model_path = HMM_DIR / f'{prefix}_hmm_v1.pkl'
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"HMM modell nem található: {model_path}\n"
                f"Először futtasd: python3 hmm_train.py"
            )
        with open(model_path, 'rb') as f:
            payload = pickle.load(f)
        self.model = payload['model']
        self.qt = payload['qt']
        self.scaler = payload['scaler']
        self.feature_cols = payload['feature_cols']
        self.n_states = payload['n_states']
        self.ll_stats = payload['ll_stats']
        self.state_names = payload['state_names']
        self.state_order = payload['state_order']
        self.window = payload.get('window', 50)
        self.instrument = payload.get('instrument', inst)
        self._prev_state = None
        self._prev_posterior = None      # γ_{t-1} a Bayesian surprise-hoz
        self._state_history = []
        # ─── STATIKUS MODELLELBŐL SZÁMOLT CACHE-ek ───
        # Stacionárius eloszlás π*: transmat_ bal-sajátvektora az 1 sajátértékhez
        self.stationary_ = self._compute_stationary()
        # Ritka átmenet küszöb: transmat_ alsó 15. percentilise, de minimum 1%
        # (ha nagyon sok 0 van a transmat_-ben, percentile(5) is 0 lehet, és sosem aktiválódna)
        self._rare_trans_threshold = max(float(np.percentile(self.model.transmat_, 15)), 0.01)
        # Várható tartózkodási idő minden állapotra: 1/(1 - A_ii)
        A = self.model.transmat_
        self._expected_duration = 1.0 / (1.0 - np.diag(A) + 1e-9)
        # Állapotonkénti return mean (transzformált térben)
        ret_idx = self.feature_cols.index('ret_1')
        self._ret_idx = ret_idx
        self._state_returns = self.model.means_[:, ret_idx]   # μ_i^(ret) minden i-re
        # Állapotonkénti volatilitás (atr_pct feature-ből, diag covariance)
        # covars_ shape diag esetén (n_states, n_features, n_features) — 3D!
        # A diagonális elemeket kell venni: covars_[:, i, i] minden i feature-re
        atr_idx = self.feature_cols.index('atr_pct')
        self._atr_idx = atr_idx
        self._state_volatility = np.sqrt(self.model.covars_[:, atr_idx, atr_idx])
        # Forecast mátrixok előre kiszámítva (k=1,3,5)
        self._forecast_mat = {1: A, 3: np.linalg.matrix_power(A, 3), 5: np.linalg.matrix_power(A, 5)}
        # log(n_states) — entrópia normalizáláshoz (max entrópia)
        self._max_entropy = float(np.log(self.n_states))
        print(f"[HMM] Detector betöltve: {inst} | n_states={self.n_states} | window={self.window}")
        print(f"[HMM] Stacionárius eloszlás π*: {np.round(self.stationary_, 3)}")
        print(f"[HMM] Ritka átmenet küszöb: {self._rare_trans_threshold:.4f}")
        print(f"[HMM] Várható tartózkodási idők: {np.round(self._expected_duration, 1)} bar")

    def _compute_stationary(self):
        """Stacionárius eloszlás: π* A = π* (transmat_ bal-sajátvektora az 1 sajátértékhez)."""
        A = self.model.transmat_
        # Numerikus stabilitás: CG vagy iteratív módszer is lehetne, de eigen a legpontosabb
        eigvals, eigvecs = np.linalg.eig(A.T)
        # Keresse az 1-hez közeli sajátértéket (Markov lánc: 1 mindig sajátérték)
        idx = np.argmin(np.abs(eigvals - 1.0))
        pi = np.real(eigvecs[:, idx])
        # Normalizálás (előjel is pozitív kell legyen)
        if pi.sum() < 0:
            pi = -pi
        pi = np.abs(pi)
        pi = pi / pi.sum()
        return pi

    @staticmethod
    def _entropy(p):
        """Shannon-entrópia: H = -Σ p_i log p_i (numerikusan stabil, ε küszöb)."""
        p = np.clip(np.asarray(p), 1e-12, None)
        return float(-np.sum(p * np.log(p)))

    @staticmethod
    def _kl_divergence(p, q):
        """KL-divergencia: D_KL(p || q) = Σ p_i log(p_i / q_i)."""
        p = np.clip(np.asarray(p), 1e-12, None)
        q = np.clip(np.asarray(q), 1e-12, None)
        return float(np.sum(p * np.log(p / q)))

    def _state_to_name(self, state_idx):
        """Állapot index → emberi név (state_order alapján)."""
        try:
            rank = self.state_order.index(state_idx)
            return self.state_names[rank]
        except (ValueError, IndexError):
            return f'state_{state_idx}'

    def detect(self, recent_features_df):
        """Anomália detekció az utolsó N bar feature-ökön.

        Args:
            recent_features_df: DataFrame, legalább `window` sor,
                                tartalmazza a self.feature_cols oszlopokat.

        Returns:
            dict: hmm_state, hmm_state_name, log_likelihood, anomaly_score,
                  anomaly_level, anomaly_type, state_confidence, transition_prob
        """
        # 1. Feature kiválasztás + transzformáció
        X_raw = recent_features_df[self.feature_cols].values
        if len(X_raw) < self.window:
            return self._empty_result('insufficient_data')
        X_window = X_raw[-self.window:]
        X_normal = self.qt.transform(X_window)
        X_scaled = self.scaler.transform(X_normal)

        # 2. Viterbi decode → állapotsorozat
        states = self.model.predict(X_scaled)
        curr_state = int(states[-1])
        curr_state_name = self._state_to_name(curr_state)

        # 3. Log-likelihood + posteriors egy hívásban (forward-backward: γ_t)
        #    score_samples() a forward-backward algoritmus — γ posteriors
        ll, posteriors = self.model.score_samples(X_scaled)
        ll = float(ll)
        gamma_t = posteriors[-1]                       # γ_t: posterior vektor (n_states,)
        state_confidence = float(gamma_t[curr_state])  # P(q_t = curr_state | X)

        # 4. Átmenet valószínűség + ritka átmenet flag
        if self._prev_state is not None:
            trans_prob = float(self.model.transmat_[self._prev_state, curr_state])
            rare_transition = trans_prob < self._rare_trans_threshold
        else:
            trans_prob = 1.0 / self.n_states
            rare_transition = False

        # 5. ANOMÁLIA SCORE (3 komponens — eredeti súlyok megőrizve)
        # 5a. Log-likelihood anomália
        ll_mean = self.ll_stats['mean']
        ll_std = self.ll_stats['std']
        ll_threshold = self.ll_stats['threshold']
        if ll_std > 0:
            score_ll = max(0.0, (ll_threshold - ll) / (2 * ll_std))
        else:
            score_ll = 0.0
        score_ll = min(1.0, score_ll)

        # 5b. Állapotátmenet anomália (ritka átmenet — rare flag-gel finomítva)
        if self._prev_state is not None and self._prev_state != curr_state:
            score_trans = 1.0 - trans_prob
            if rare_transition:
                score_trans = min(1.0, score_trans + 0.3)   # ritka átmenet → erősítés
        else:
            score_trans = 0.0

        # 6c. Oszcilláció anomália (gyors állapotváltás)
        self._state_history.append(curr_state)
        if len(self._state_history) > 10:
            self._state_history = self._state_history[-10:]
        if len(self._state_history) >= 3:
            n_transitions = sum(1 for i in range(1, len(self._state_history))
                                if self._state_history[i] != self._state_history[i-1])
            score_osc = n_transitions / (len(self._state_history) - 1)
        else:
            score_osc = 0.0

        # 6d. Végső score
        anomaly_score = W_LL * score_ll + W_TRANS * score_trans + W_OSC * score_osc
        anomaly_score = min(1.0, max(0.0, anomaly_score))

        # 7. Anomália szint
        if anomaly_score >= ANOMALY_CRITICAL:
            level = 'critical'
        elif anomaly_score >= ANOMALY_WARNING:
            level = 'warning'
        else:
            level = 'normal'

        # 8. Anomália típus
        anomaly_type = self._classify_anomaly(
            score_ll, score_trans, score_osc, curr_state, anomaly_score
        )

        # 9. ÚJ METRIKÁK — gazdagabb HMM kihasználás (9 mennyiség)
        # 9a. Posterior entrópia — "modell bizonytalanság" [0, log(K)]
        posterior_entropy = self._entropy(gamma_t)
        entropy_norm = posterior_entropy / self._max_entropy if self._max_entropy > 0 else 0.0

        # 9b. KL-divergencia γ_t vs. π* — "rezsim eltérés az egyensúlytól"
        kl_stationary = self._kl_divergence(gamma_t, self.stationary_)

        # 9c. Bayesian surprise — KL(γ_t || γ_{t-1}) — hirtelen rezsim váltás
        if self._prev_posterior is not None:
            surprise = self._kl_divergence(gamma_t, self._prev_posterior)
        else:
            surprise = 0.0

        # 9d. Várható jövő return (1 lépés): E[r_{t+1}|q_t] = Σ_i A[q_t,i] * μ_i^(ret)
        expected_return_1 = float(np.dot(self._forecast_mat[1][curr_state], self._state_returns))

        # 9e. Várható jövő return 5 lépésre: E[r_{t+5}|q_t] = (A^5)[q_t,:] . μ^(ret)
        expected_return_5 = float(np.dot(self._forecast_mat[5][curr_state], self._state_returns))

        # 9f. Várható tartózkodási idő az aktuális állapotban: 1/(1 - A_{ii})
        expected_duration = float(self._expected_duration[curr_state])

        # 9g. Állapot volatilitás (atr_pct feature-ből, diag covariance)
        state_volatility = float(self._state_volatility[curr_state])

        # 9h. Trend erősség [0,1] a 6 állapot return-skáláján
        ret_min, ret_max = float(self._state_returns.min()), float(self._state_returns.max())
        trend_strength = (self._state_returns[curr_state] - ret_min) / (ret_max - ret_min + 1e-9)
        trend_direction = 1 if expected_return_1 > 0 else (-1 if expected_return_1 < 0 else 0)

        # 9i. Top-2 alternatív állapot (manipulációs csapda detektálás: luring)
        gamma_sorted_idx = np.argsort(gamma_t)[::-1]
        alt_state = int(gamma_sorted_idx[1]) if self.n_states > 1 else curr_state
        alt_state_prob = float(gamma_t[alt_state])
        alt_state_name = self._state_to_name(alt_state)

        # 9j. FOLYAMAT IRÁNY VEKTOR — dq/dt = (γ_t - γ_{t-1}) / Δt
        # A posterior változás a simplex-en. Ez a KULCS metrika a folyamat
        # dinamikához: felépülés / lefolyás / megszakadás / irányváltás.
        # ‖dq/dt‖ nagy = hirtelen változás (surprise);
        # dq_dt[curr_state] > 0 = felépülő trend (növekvő valószínűség);
        # dq_dt[curr_state] < 0 = lefolyó trend (csökkenő valószínűség);
        # lefolyó + nagy ‖dq/dt‖ = MEGSZAKADÁS (csapda gyanú).
        if self._prev_posterior is not None:
            dq_dt = gamma_t - self._prev_posterior
            dq_speed = float(np.linalg.norm(dq_dt))
            dq_direction = (dq_dt / (dq_speed + 1e-9)).tolist()
            # 9j-a. Felépülés: a jelenlegi állapot valószínűsége NŐ
            is_building = bool(dq_dt[curr_state] > 0.0)
            # 9j-b. Lefolyás: a jelenlegi állapot valószínűsége CSÖKKEN
            is_dissolving = bool(dq_dt[curr_state] < 0.0)
            # 9j-c. Megszakadás: lefolyó + hirtelen (‖dq/dt‖ > surprise küszöb)
            # A 0.15 küszöb a 6-állapot simplex-en gyakorlati tapasztalat:
            # uniform posterior → egyértelmű állapot ugrás ~0.5-0.8 szokott lenni,
            # természetes átmenet ~0.05-0.12, anomália ugrás >0.15.
            is_interrupted = bool(is_dissolving and dq_speed > 0.15)
        else:
            dq_speed = 0.0
            dq_direction = [0.0] * self.n_states
            is_building = False
            is_dissolving = False
            is_interrupted = False

        # 10. Állapot frissítés
        self._prev_state = curr_state
        self._prev_posterior = gamma_t.copy()

        return {
            # ─── eredeti mezők (kompatibilitás) ───
            'hmm_state': curr_state,
            'hmm_state_name': curr_state_name,
            'log_likelihood': ll,
            'anomaly_score': float(anomaly_score),
            'anomaly_level': level,
            'anomaly_type': anomaly_type,
            'state_confidence': state_confidence,
            'transition_prob': trans_prob,
            'score_ll': float(score_ll),
            'score_trans': float(score_trans),
            'score_osc': float(score_osc),
            # ─── ÚJ mezők — gazdagabb HMM kihasználás ───
            'posterior_entropy': posterior_entropy,        # H(γ_t)
            'entropy_norm': float(entropy_norm),           # H(γ_t)/log(K) — normalizált
            'kl_stationary': kl_stationary,                # D_KL(γ_t || π*) — egyensúlytól eltérés
            'bayesian_surprise': surprise,                 # D_KL(γ_t || γ_{t-1}) — rezsim váltás
            'expected_return_1': expected_return_1,        # E[r_{t+1}|q_t] — 1-bar ahead
            'expected_return_5': expected_return_5,        # E[r_{t+5}|q_t] — 5-bar ahead
            'expected_duration': expected_duration,        # 1/(1-A_ii) — trend tartósság
            'rare_transition': bool(rare_transition),       # ritka átmenet flag
            'state_volatility': state_volatility,          # rezsim volatilitás
            'trend_strength': float(trend_strength),        # [0,1] a 6 állapot skálán
            'trend_direction': trend_direction,             # +1/-1/0
            'alt_state': alt_state,                         # 2. legvalószínűbb állapot
            'alt_state_name': alt_state_name,
            'alt_state_prob': alt_state_prob,               # P(alt_state) — csapda gyanú
            'stationary_dist': self.stationary_.tolist(),  # π* teljes vektor
            # ─── FOLYAMAT DINAMIKA (dq/dt) ───
            'dq_speed': dq_speed,                          # ‖dq/dt‖ — hirtelenség mértéke
            'dq_direction': dq_direction,                  # dq/dt egységvektor a simplex-en
            'is_building': is_building,                    # felépülő trend (γ_t[curr] nő)
            'is_dissolving': is_dissolving,                # lefolyó trend (γ_t[curr] csökken)
            'is_interrupted': is_interrupted,              # megszakadó (csapda gyanú)
            'posterior_gamma': gamma_t.tolist(),           # γ_t teljes vektor (kördiagramhoz)
            'transmat': self.model.transmat_.tolist(),     # A — 6×6 átmenet mátrix (Sankey-hez)
        }

    def _classify_anomaly(self, score_ll, score_trans, score_osc, curr_state, total_score):
        """Anomália típus meghatározása."""
        if total_score < ANOMALY_WARNING:
            return 'none'
        curr_name = self._state_to_name(curr_state)
        # Manipuláció: alacsony log-likelihood + volatile állapot
        if score_ll > 0.3 and 'volatile' in curr_name:
            return 'manipulation'
        # Trendforduló: ritka átmenet
        if score_trans > 0.3:
            return 'trend_reversal'
        # Megmagyarázhatatlan: oszcilláció dominál
        if score_osc > 0.3:
            return 'unexplained'
        # Fallback: a legnagyobb komponens
        if score_ll >= max(score_trans, score_osc):
            return 'manipulation' if 'volatile' in curr_name else 'unexplained'
        if score_trans >= score_osc:
            return 'trend_reversal'
        return 'unexplained'

    def _empty_result(self, reason='unknown'):
        return {
            'hmm_state': -1,
            'hmm_state_name': reason,
            'log_likelihood': 0.0,
            'anomaly_score': 0.0,
            'anomaly_level': 'normal',
            'anomaly_type': 'none',
            'state_confidence': 0.0,
            'transition_prob': 0.0,
            'score_ll': 0.0,
            'score_trans': 0.0,
            'score_osc': 0.0,
            # ÚJ mezők default értékek (insufficient_data esetén)
            'posterior_entropy': 0.0,
            'entropy_norm': 0.0,
            'kl_stationary': 0.0,
            'bayesian_surprise': 0.0,
            'expected_return_1': 0.0,
            'expected_return_5': 0.0,
            'expected_duration': 0.0,
            'rare_transition': False,
            'state_volatility': 0.0,
            'trend_strength': 0.0,
            'trend_direction': 0,
            'alt_state': -1,
            'alt_state_name': reason,
            'alt_state_prob': 0.0,
            'stationary_dist': [],
            'dq_speed': 0.0,
            'dq_direction': [],
            'is_building': False,
            'is_dissolving': False,
            'is_interrupted': False,
            'posterior_gamma': [],
        }


if __name__ == '__main__':
    model_path = HMM_DIR / f'{MODEL_PREFIX}_hmm_v1.pkl'
    if not model_path.exists():
        print(f"❌ Modell nem található: {model_path}")
        print("Először futtasd: python3 hmm_train.py")
        sys.exit(1)
    print(f"✅ Modell található: {model_path}")
    detector = HMMAnomalyDetector()
    print(f"  instrument={detector.instrument}  n_states={detector.n_states}")
    print(f"  feature_cols={detector.feature_cols}")
    print(f"  ll_stats: mean={detector.ll_stats['mean']:.2f}  threshold={detector.ll_stats['threshold']:.2f}")
    print(f"  state_names={detector.state_names}")
    print(f"  state_order={detector.state_order}")
    print("\nDetector készen áll a bridge integrációra.")
