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
HMM_V21_BTC_PATH = Path('/data/LGBM_copilot/models/v8_rl/hmm_v2/hmm_v21_V21_60s_K3.pkl')

# Anomália score súlyok
W_LL = 0.4
W_TRANS = 0.35
W_OSC = 0.25
ANOMALY_WARNING = 0.3
ANOMALY_CRITICAL = 0.6


class HMMAnomalyDetector:
    """HMM alapú anomália detektor a scalper bridge-hez."""

    def __init__(self, model_path=None, instrument=None, use_v21=None):
        inst = (instrument or INST).upper()
        prefix = MODEL_PREFIX if inst == INST else inst
        self.is_v21 = False
        self._v21_model = None
        if use_v21 is None:
            use_v21 = os.environ.get("HMM_V21_ENABLED", "1").strip().lower() not in ("0", "false", "no", "off")
        if bool(use_v21) and model_path is None and inst == "BTCUSD" and HMM_V21_BTC_PATH.exists():
            try:
                from btc_v8_rl.hmm_v2 import CausalForwardHMMv2
                m = CausalForwardHMMv2.load(str(HMM_V21_BTC_PATH))
                self._v21_model = m
                self.is_v21 = True
                self.model = None
                self.qt = None
                self.scaler = m.scaler
                self.feature_cols = list(m.feature_cols)
                self.n_states = int(m.n_states)
                self.ll_stats = dict(m.ll_stats)
                self.state_names = list(m.state_names)
                self.state_order = list(m.state_order)
                self.window = max(30, int(m.norm_win))
                self.timeframe = '1m'
                self.instrument = inst
                self.posterior_temp = 1.0
                self._prev_state = None
                self._prev_posterior = None
                self._state_history = []
                self.stationary_ = m.stationary_
                self._rare_trans_threshold = m._rare_trans_threshold
                self._expected_duration = m.expected_duration_
                self._state_volatility = m._state_vol
                self.w_ll, self.w_trans, self.w_osc = float(m.w_ll), float(m.w_trans), float(m.w_osc)
                self.anomaly_warning = float(m.thresholds['anomaly_warning'])
                self.anomaly_critical = float(m.thresholds['anomaly_critical'])
                self.kl_warning = float(m.thresholds['kl_warning'])
                self.kl_critical = float(m.thresholds['kl_critical'])
                self.s_warning = float(m.thresholds['s_warning'])
                self.s_critical = float(m.thresholds['s_critical'])
                self.h_warning = float(m.thresholds['h_warning'])
                self._p_change = float(m.p_change_)
                self._max_entropy = float(np.log(max(self.n_states, 2)))
                print(
                    f"[HMM v2.1] Detector betöltve: {inst} | mode={m.mode} | "
                    f"n_states={self.n_states} ({self.state_names}) | window={self.window}"
                )
                return
            except Exception as e:
                print(f"[HMM v2.1] ⚠️ Betöltési hiba ({e}), fallback v1-re.")
                self.is_v21 = False
                self._v21_model = None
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
        self.timeframe = payload.get('timeframe', '5m')
        self.instrument = payload.get('instrument', inst)
        self.posterior_temp = float(payload.get('posterior_temp', 1.05))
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
        # ─── INSTRUMENT-ADAPTÍV KALIBRÁCIÓ ───
        # A fix W_LL/W_TRANS/W_OSC és ANOMALY_WARNING/CRITICAL konstansok helyett
        # a modell transmat_-éből kalibrált értékeket használjuk. Ez különbséget
        # tesz BTCUSD (p_change≈0.16, stabil) és XAUUSD (choppy) között.
        self.w_ll, self.w_trans, self.w_osc = W_LL, W_TRANS, W_OSC
        self.anomaly_warning, self.anomaly_critical = ANOMALY_WARNING, ANOMALY_CRITICAL
        self._p_change = 0.0
        self._calibrate_thresholds()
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

    def _calibrate_thresholds(self):
        """Instrument-specifikus threshold-ok a tanított modell transmat_-éből.

        A fix W_LL/W_TRANS/W_OSC és ANOMALY_WARNING/CRITICAL konstansok helyett
        a modell dinamikájából kalibrált értékekeket használunk:
          - p_change = Σ π*_i (1 - A_ii)  →  állapotváltozás valószínűsége/bar
          - magas p_change (choppy)  →  emelt baseline  →  emelt threshold
          - alacsony p_change (trend) →  alacsony baseline →  érzékenyebb threshold

        Ez különbséget tesz BTCUSD (p_change≈0.16, stabil) és XAUUSD
        (p_change≈0.3+, choppy) között — fix 0.3/0.6 mindkettőre rossz.
        """
        A = self.model.transmat_
        pi = self.stationary_
        # Várható állapotváltozás valószínűség stacionárius alatt
        p_change = float(np.clip(np.sum(pi * (1.0 - np.diag(A))), 0.01, 0.8))
        # --- Adaptív súlyok ---
        # Stabil (p_change alacsony): trans/osc ritka → nagyobb súly → érzékenyebb
        # Choppy (p_change magas): trans/osc gyakori → kisebb súly → kevesebb false+
        # LL mindig az "anomália" fő indikátora, trans/osc a kontextus
        # LL súlya max 0.40, így önmagában (score_ll=1.0) sosem lépheti át a CRITICAL küszöböt
        if p_change < 0.10:
            self.w_ll, self.w_trans, self.w_osc = 0.40, 0.35, 0.25   # nagyon stabil
        elif p_change < 0.20:
            self.w_ll, self.w_trans, self.w_osc = 0.40, 0.35, 0.25   # alapértelmezett (BTCUSD)
        elif p_change < 0.35:
            self.w_ll, self.w_trans, self.w_osc = 0.35, 0.30, 0.35   # közepesen choppy
        else:
            self.w_ll, self.w_trans, self.w_osc = 0.30, 0.25, 0.45   # nagyon choppy (XAUUSD?)
        # --- Baseline anomaly score stacionárius alatt ---
        # E[score_trans] = p_change * E[1 - p_trans | change]
        off_diag = A[~np.eye(self.n_states, dtype=bool)]
        nonzero_off = off_diag[off_diag > 0]
        avg_trans_given_change = float(np.mean(nonzero_off)) if len(nonzero_off) > 0 else 1.0 / self.n_states
        e_score_trans = p_change * (1.0 - avg_trans_given_change)
        # E[score_osc] = (10 bar-ban várható átmenetek) / 9
        e_score_osc = min(1.0, 10.0 * p_change / 9.0)
        # E[score_ll] ≈ 0 normál esetben (ll ≈ ll_mean > threshold)
        e_score = self.w_trans * e_score_trans + self.w_osc * e_score_osc
        # --- Threshold-ok: baseline + fix offset (Eredeti működés: WARN=0.30, CRIT=0.60) ---
        # WARNING: 0.25..0.35 (figyelmeztetés, de nem blokkolja a kereskedést)
        # CRITICAL: 0.55..0.70 (valódi anomália: LL + ritka ugrás / manipuláció együtt)
        self.anomaly_warning = max(0.25, min(0.40, e_score + 0.20))
        self.anomaly_critical = max(0.55, min(0.75, e_score + 0.45))
        self._p_change = p_change
        # --- KL/S/H küszöbök (model-derived baseline) ---
        # KL = D_KL(γ_t ‖ π*) — skálája a stacionárius koncentrációtól függ.
        # Ha π* koncentrált (alacsony H(π*)), kis γ_t eltérés → nagy KL.
        # H(π*) = -Σ π*_i log(π*_i) — a stacionárius entrópiája = tipikus KL baseline.
        # Koncentrált posterior + ritka állapot → KL ≈ -log(π*_rare) ≈ H(π*).
        pi_safe = np.clip(pi, 1e-12, None)
        H_pi = float(-np.sum(pi * np.log(pi_safe)))
        log_K = float(np.log(self.n_states))
        # KLWarning ≈ H(π*): tipikus koncentrált-posterior KL szint
        # KLCritical ≈ H(π*) * 1.5: erős, egyértelmű rezsim eltérés
        self.kl_warning = max(0.50, min(log_K * 2.0, H_pi))
        self.kl_critical = max(1.00, min(log_K * 3.0, H_pi * 1.5))
        # Surprise S = D_KL(γ_t ‖ γ_{t-1}) — rezsim váltás hirtelensége.
        # Bounded by log(K); természetes átmenet ~0.05-0.15, ugrás >0.3.
        self.s_warning = max(0.30, log_K * 0.3)
        self.s_critical = max(0.60, log_K * 0.6)
        # Entropy H (normalized [0,1]) — instrument-független küszöb (magas bizonytalanság)
        self.h_warning = 0.70
        print(f"[HMM] Kalibráció: p_change={p_change:.3f} | "
              f"súlyok LL={self.w_ll:.2f} T={self.w_trans:.2f} O={self.w_osc:.2f} | "
              f"baseline={e_score:.3f} | "
              f"WARN={self.anomaly_warning:.3f} CRIT={self.anomaly_critical:.3f} | "
              f"KL_w={self.kl_warning:.2f}/{self.kl_critical:.2f} "
              f"S_w={self.s_warning:.2f}/{self.s_critical:.2f} "
              f"H_w={self.h_warning:.2f}")

    @staticmethod
    def _entropy(p):
        """Shannon-entrópia: H = -Σ p_i log p_i (numerikusan stabil, ε küszöb)."""
        p = np.clip(np.asarray(p), 1e-12, None)
        return float(-np.sum(p * np.log(p)))

    @staticmethod
    def _kl_divergence(p, q, eps: float = 0.02):
        """KL-divergencia Laplace/Dirichlet simítással: D_KL(p || q).
        Megakadályozza a log(1.0 / 1e-12) ~ 27-es numerikus kiugrásokat diszkrét rezsimváltáskor."""
        p = np.asarray(p, dtype=float)
        q = np.asarray(q, dtype=float)
        k = len(p)
        p_smooth = (1.0 - eps) * p + (eps / k)
        q_smooth = (1.0 - eps) * q + (eps / k)
        p_smooth = p_smooth / p_smooth.sum()
        q_smooth = q_smooth / q_smooth.sum()
        res = float(np.sum(p_smooth * np.log(p_smooth / q_smooth)))
        return max(0.0, res)

    def _state_to_name(self, state_idx):
        """Állapot index → emberi név (state_order alapján)."""
        try:
            rank = self.state_order.index(state_idx)
            return self.state_names[rank]
        except (ValueError, IndexError):
            return f'state_{state_idx}'

    @staticmethod
    def _extract_v21_m1_features(df, norm_win, min_periods=10):
        """Strictly causal M1-OHLC volatility features matching HMM v2.1 `[log_rng_rel, log_path_rel]`."""
        cols_lower = {str(c).lower(): c for c in df.columns}
        o = pd.to_numeric(df[cols_lower['open']], errors='coerce').to_numpy(dtype=np.float64)
        h = pd.to_numeric(df[cols_lower['high']], errors='coerce').to_numpy(dtype=np.float64)
        l = pd.to_numeric(df[cols_lower['low']], errors='coerce').to_numpy(dtype=np.float64)
        c = pd.to_numeric(df[cols_lower['close']], errors='coerce').to_numpy(dtype=np.float64)
        bar_rng = np.maximum(0.0, h - l)
        bar_path = np.abs(o - l) + np.abs(h - l) + np.abs(c - h)
        med_rng_raw = pd.Series(bar_rng, dtype=np.float64).rolling(int(norm_win), min_periods=int(min_periods)).median().shift(1)
        med_path_raw = pd.Series(bar_path, dtype=np.float64).rolling(int(norm_win), min_periods=int(min_periods)).median().shift(1)
        price_floor = np.maximum(1.0, 1e-4 * np.abs(np.nan_to_num(c, nan=0.0)))
        med_rng = np.maximum(med_rng_raw.fillna(pd.Series(price_floor)).to_numpy(dtype=np.float64), price_floor)
        med_path = np.maximum(med_path_raw.fillna(pd.Series(price_floor)).to_numpy(dtype=np.float64), price_floor)
        log_rng_rel = np.clip(np.log((np.nan_to_num(bar_rng, nan=0.0) + 1.0) / (med_rng + 1.0)), -3.5, 4.0)
        log_path_rel = np.clip(np.log((np.nan_to_num(bar_path, nan=0.0) + 1.0) / (med_path + 1.0)), -3.5, 4.0)
        return np.column_stack([log_rng_rel, log_path_rel])

    def detect(self, recent_features_df):
        """Anomália detekció az utolsó N bar feature-ökön.

        Args:
            recent_features_df: DataFrame, legalább `window` sor,
                                tartalmazza a self.feature_cols oszlopokat.

        Returns:
            dict: hmm_state, hmm_state_name, log_likelihood, anomaly_score,
                  anomaly_level, anomaly_type, state_confidence, transition_prob
        """
        if self.is_v21 and self._v21_model is not None:
            if recent_features_df is None or len(recent_features_df) < 12:
                return self._empty_result('insufficient_data')
            cols_lower = {str(c).lower(): c for c in recent_features_df.columns}
            if not all(k in cols_lower for k in ('open', 'high', 'low', 'close')):
                return self._empty_result('missing_features')
            sub_df = recent_features_df.iloc[-180:]
            m = self._v21_model
            X_raw = self._extract_v21_m1_features(sub_df, norm_win=m.norm_win, min_periods=10)
            out = m.filter_sequence(X_raw)
            if len(out.states) == 0:
                return self._empty_result('insufficient_data')
            alpha_t = out.alphas[-1]
            alpha_prev = out.alphas[-2] if len(out.alphas) >= 2 else m.startprob_
            curr_state = int(out.states[-1])
            prev_state = int(out.states[-2]) if len(out.states) >= 2 else None
            res = m.format_radar_dict(
                alpha_t=alpha_t,
                alpha_prev=alpha_prev,
                log_c_t=float(out.log_c[-1]),
                curr_state=curr_state,
                prev_state=prev_state,
                p_shock=float(out.p_shock[-1]),
                ent_n=float(out.entropy_norm[-1]),
                kl_stat=float(out.kl_stationary[-1]),
                surp=float(out.surprise[-1]),
                dq_speed=float(out.dq_speed[-1]),
                dq_dir=out.dq_dir[-1],
                score_ll=float(out.score_ll[-1]),
                score_trans=float(out.score_trans[-1]),
                score_osc=float(out.score_osc[-1]),
                tr_p=float(out.trans_prob[-1]),
                anom=float(out.anomaly_score[-1]),
            )
            res['posteriors_window'] = out.alphas[-min(len(out.alphas), 50):].tolist()
            res['state_order'] = list(self.state_order)
            res['state_names'] = list(self.state_names)
            self._prev_state = curr_state
            self._prev_posterior = alpha_t.copy()
            return res
        # 1. Feature kiválasztás és kauzális frissítés
        # Ha a DataFrame tartalmaz OHLC oszlopokat, mindig a szigorú kauzális 14-báros rolling
        # ATR-t és realizált volatilitást számoljuk ki, ahelyett hogy megbíznánk a külső
        # nem-simított (pl. 1-báros high-low) 'atr_pct' oszlopokban.
        cols_lower = {str(c).lower(): c for c in recent_features_df.columns}
        has_ohlc = all(k in cols_lower for k in ['open', 'high', 'low', 'close'])

        working_df = recent_features_df
        # Kauzális feature számítás ha OHLC oszlopok vannak (közvetlenül a streaming bárokon)
        if has_ohlc:
            try:
                from models.rabiner_causal_hmm import compute_hmm_features
                working_df = compute_hmm_features(recent_features_df)
            except Exception:
                working_df = recent_features_df

        missing = [c for c in self.feature_cols if c not in working_df.columns]
        if missing:
            return self._empty_result('missing_features')

        X_raw = working_df[self.feature_cols].values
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
        gamma_raw = posteriors[-1]                     # γ_t: raw posterior vektor (n_states,)
        # Posterior softening: kontrollált skálázás (reszponzív, nincs mesterséges elmosás)
        temp = getattr(self, 'posterior_temp', 1.05)
        gamma_log = np.log(np.clip(gamma_raw, 1e-12, 1.0))
        gamma_soft = np.exp(gamma_log / temp)
        gamma_t = gamma_soft / gamma_soft.sum()
        state_confidence = float(gamma_t[curr_state])  # P(q_t = curr_state | X)

        # 4. Kauzális állapot-átmenet & előző bar posterior (posteriors[-2] és states[-2])
        # Szigorúan a gyertyaablak belső kauzális adataiból számoljuk, hogy ne degenerálódjon
        # a másodpercenként érkező tick-hívások zéró-deltájává.
        if len(posteriors) >= 2:
            gamma_prev_raw = posteriors[-2]
            gamma_prev_log = np.log(np.clip(gamma_prev_raw, 1e-12, 1.0))
            gamma_prev_soft = np.exp(gamma_prev_log / temp)
            prev_gamma = gamma_prev_soft / gamma_prev_soft.sum()
            prev_bar_state = int(states[-2])
        elif self._prev_posterior is not None:
            prev_gamma = self._prev_posterior
            prev_bar_state = self._prev_state if self._prev_state is not None else curr_state
        else:
            prev_gamma = None
            prev_bar_state = None

        if prev_bar_state is not None:
            trans_prob = float(self.model.transmat_[prev_bar_state, curr_state])
            rare_transition = trans_prob < self._rare_trans_threshold
        else:
            trans_prob = 1.0 / self.n_states
            rare_transition = False

        # 5. ANOMÁLIA SCORE (3 komponens — eredeti súlyok megőrizve)
        # 5a. Log-likelihood anomália (folyamatos, fokozatos skálázás 3.0*sigma-ig, nincs beégés)
        ll_mean = self.ll_stats['mean']
        ll_std = self.ll_stats['std']
        ll_threshold = self.ll_stats['threshold']
        if ll_std > 0 and ll < ll_threshold:
            score_ll = min(1.0, max(0.0, (ll_threshold - ll) / (3.0 * ll_std)))
        else:
            score_ll = 0.0

        # 5b. Állapotátmenet anomália (ritka átmenet — rare flag-gel finomítva)
        if prev_bar_state is not None and prev_bar_state != curr_state:
            score_trans = 1.0 - trans_prob
            if rare_transition:
                score_trans = min(1.0, score_trans + 0.3)   # ritka átmenet → erősítés
        else:
            score_trans = 0.0

        # 6c. Oszcilláció anomália (utolsó 10 M1 gyertya kauzális állapotsorozata)
        win_states = list(states[-10:])
        if len(win_states) >= 3:
            n_transitions = sum(1 for i in range(1, len(win_states))
                                if win_states[i] != win_states[i-1])
            score_osc = n_transitions / (len(win_states) - 1)
        else:
            score_osc = 0.0

        # 6d. Végső score — instrument-adaptív súlyok (kalibrált a transmat_-ből)
        anomaly_score = self.w_ll * score_ll + self.w_trans * score_trans + self.w_osc * score_osc
        anomaly_score = min(1.0, max(0.0, anomaly_score))

        # 7. Anomália szint — instrument-adaptív threshold-ok
        if anomaly_score >= self.anomaly_critical:
            level = 'critical'
        elif anomaly_score >= self.anomaly_warning:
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

        # 9c. Bayesian surprise — KL(γ_t || γ_{t-1}) az előző barhoz képest (nem tickhez!)
        if prev_gamma is not None:
            raw_surprise = self._kl_divergence(gamma_t, prev_gamma)
            # Felső korlát a skála stabilitásához (max log(K) * 1.5), szigorúan nem-negatív
            surprise = max(0.0, float(min(raw_surprise, self._max_entropy * 1.5)))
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

        # 9j. FOLYAMAT IRÁNY VEKTOR — dq/dt = (γ_t - γ_{t-1}) bar-to-bar
        # A posterior változás a simplex-en az előző barhoz képest.
        # Ez a KULCS metrika a folyamat dinamikához: felépülés / lefolyás / megszakadás.
        if prev_gamma is not None:
            dq_dt = gamma_t - prev_gamma
            dq_speed = float(np.linalg.norm(dq_dt))
            dq_direction = (dq_dt / (dq_speed + 1e-9)).tolist()
            # 9j-a. Felépülés: a jelenlegi állapot valószínűsége NŐ az előző barhoz képest
            is_building = bool(dq_dt[curr_state] > 0.0)
            # 9j-b. Lefolyás: a jelenlegi állapot valószínűsége CSÖKKEN az előző barhoz képest
            is_dissolving = bool(dq_dt[curr_state] < 0.0)
            # 9j-c. Megszakadás: lefolyó + hirtelen (‖dq/dt‖ > surprise küszöb)
            is_interrupted = bool(is_dissolving and dq_speed > 0.15)
        else:
            dq_speed = 0.0
            dq_direction = [0.0] * self.n_states
            is_building = False
            is_dissolving = False
            is_interrupted = False

        # 10. Állapot frissítés (cache)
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
            # ─── KALIBRÁLT threshold-ok (instrument-adaptív) ───
            'anomaly_warning': float(self.anomaly_warning),     # WARN küszöb
            'anomaly_critical': float(self.anomaly_critical),   # CRIT küszöb
            'w_ll': float(self.w_ll),                           # súlyok
            'w_trans': float(self.w_trans),
            'w_osc': float(self.w_osc),
            'p_change': float(self._p_change),                  # állapotváltozás valószínűség/bar
            # ─── KL/S/H küszöbök (instrument-adaptív baseline) ───
            'kl_warning': float(self.kl_warning),               # D_KL(γ_t‖π*) WARN küszöb
            'kl_critical': float(self.kl_critical),             # D_KL(γ_t‖π*) CRIT küszöb
            's_warning': float(self.s_warning),                 # Surprise WARN küszöb
            's_critical': float(self.s_critical),               # Surprise CRIT küszöb
            'h_warning': float(self.h_warning),                 # Entropy WARN küszöb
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
            'posteriors_window': posteriors.tolist(),      # teljes ablak posteriors az MTF szűréshez
            'transmat': self.model.transmat_.tolist(),     # A — 6×6 átmenet mátrix (Sankey-hez)
        }

    def _classify_anomaly(self, score_ll, score_trans, score_osc, curr_state, total_score):
        """Anomália típus meghatározása — instrument-adaptív threshold-okkal."""
        if total_score < self.anomaly_warning:
            return 'none'
        # Komponens küszöb: a warning threshold 60%-a (skálázódik az instrumenttel)
        comp_thr = self.anomaly_warning * 0.6
        curr_name = self._state_to_name(curr_state)
        # Manipuláció: alacsony log-likelihood + volatile állapot
        if score_ll > comp_thr and 'volatile' in curr_name:
            return 'manipulation'
        # Trendforduló: ritka átmenet
        if score_trans > comp_thr:
            return 'trend_reversal'
        # Megmagyarázhatatlan: oszcilláció dominál
        if score_osc > comp_thr:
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
            # KALIBRÁLT threshold-ok (insufficient_data esetén is elérhető)
            'anomaly_warning': float(self.anomaly_warning) if hasattr(self, 'anomaly_warning') else ANOMALY_WARNING,
            'anomaly_critical': float(self.anomaly_critical) if hasattr(self, 'anomaly_critical') else ANOMALY_CRITICAL,
            'w_ll': float(self.w_ll) if hasattr(self, 'w_ll') else W_LL,
            'w_trans': float(self.w_trans) if hasattr(self, 'w_trans') else W_TRANS,
            'w_osc': float(self.w_osc) if hasattr(self, 'w_osc') else W_OSC,
            'p_change': float(self._p_change) if hasattr(self, '_p_change') else 0.0,
            # KL/S/H küszöbök (insufficient_data esetén is elérhető)
            'kl_warning': float(self.kl_warning) if hasattr(self, 'kl_warning') else 1.0,
            'kl_critical': float(self.kl_critical) if hasattr(self, 'kl_critical') else 2.0,
            's_warning': float(self.s_warning) if hasattr(self, 's_warning') else 0.5,
            's_critical': float(self.s_critical) if hasattr(self, 's_critical') else 1.0,
            'h_warning': float(self.h_warning) if hasattr(self, 'h_warning') else 0.70,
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
