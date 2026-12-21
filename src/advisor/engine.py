#!/usr/bin/env python3
"""
Scalper Advisor Fő Motor (Orchestrator)
======================================
Összefogja a teljes ipari kvant intelligenciát:
- L0 Vétó réteg (Hírzárlat, spread, rollover)
- L1 Kauzális S/R & Zigzag
- L1.5 HMM Piaci Rezsim (6 állapotú GaussianHMM)
- L2 Multi-Horizon Valószínűségek (5m, 10m, 15m)
- L3 NEURÁLIS MEGERŐSÍTÉSES DÖNTÉSI AGY (PyTorch Actor-Critic P4000)
- L3.5 Pozíció Őr & Kockázatkezelő (Élő visszacsatolású online tanulás)
- L4 Akcióképes Vélemény Szintézis
- L5 Retrospektív Hibaelemző
"""

import os
from typing import Dict, Any, Optional
from datetime import datetime
import numpy as np
import pandas as pd

from advisor.config import AdvisorConfig
from advisor.veto_layer import VetoLayer
from advisor.causal_sr import CausalSR
from advisor.regime_hmm import HMMRegimeTracker
from advisor.horizon_models import MultiHorizonEstimator
from advisor.opinion_synth import OpinionSynthesizer
from advisor.rl_decision_brain import RLDecisionBrain
from advisor.nn_rl_brain import NeuralRLDecisionBrain
from advisor.position_guardian import PositionGuardian
from advisor.error_attribution import ErrorAttributor
from advisor.tra_tcn_mtf import MultiTimeframeTRATCN
from htf_advisor.smc_engine import SMCEngine
from qwen_meta_controller import QwenMetaController, SMCFeatureExtractor


class ScalperAdvisor:
    """A Scalper Advisor moduláris belépési pontja."""

    def __init__(self, config: Optional[AdvisorConfig] = None):
        self.config = config or AdvisorConfig()
        self.veto_layer = VetoLayer(self.config)
        self.causal_sr = CausalSR(self.config)
        self.regime_tracker = HMMRegimeTracker(self.config)
        self.horizon_estimator = MultiHorizonEstimator(self.config)
        self.heuristic_brain = RLDecisionBrain(self.config)
        self.nn_brain = NeuralRLDecisionBrain(self.config)
        self.guardian = PositionGuardian(self.config)
        self.error_attributor = ErrorAttributor(self.config)
        self.opinion_synthesizer = OpinionSynthesizer(self.config)
        self.tra_tcn_mtf = MultiTimeframeTRATCN(symbol=self.config.symbol)
        self.smc_feature_extractor = SMCFeatureExtractor()
        self.qwen_meta = QwenMetaController(
            server_url=None,
            load_local=False,
        )
        self.meta_nn = None
        self.hmm_anom_det = None
        try:
            from copilot_config import load_copilot_config
            from meta_nn_controller import MetaNNController
            from hmm_anomaly_detector import HMMAnomalyDetector
            _use_btc = bool(getattr(load_copilot_config(), "use_btc_model", False))
            _sym_l = str(self.config.symbol).lower()
            if _use_btc and os.path.exists("/data/LGBM_copilot/models/meta_nn_btcusd_6hmm.pt"):
                _m_path = "/data/LGBM_copilot/models/meta_nn_btcusd_6hmm.pt"
            else:
                _cand_p = f"/data/LGBM_copilot/models/meta_nn_{_sym_l}_hmm.pt"
                _m_path = _cand_p if os.path.exists(_cand_p) else "/data/LGBM_copilot/models/meta_nn_xauusd_hmm.pt"
            self.meta_nn = MetaNNController(model_path=_m_path)
            self.hmm_anom_det = HMMAnomalyDetector(instrument=self.config.symbol)
            print(f"[AdvisorEngine] ⚡ Meta-NN + HMM aktív (<3ms): {self.meta_nn.model_path}", flush=True)
        except Exception as _mne:
            print(f"[AdvisorEngine] ⚠️ Meta-NN+HMM init hiba: {_mne}", flush=True)

    def evaluate_bar(
        self,
        bars_df: pd.DataFrame,
        current_spread_pts: float = 0.20,
        in_news_blackout: bool = False,
        mt5_hud_data: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Egy lezárt M1 gyertya ablak teljes, többrétegű kiértékelése."""
        n_bars = len(bars_df)
        if n_bars < 20:
            return {
                'status': 'INSUFFICIENT_DATA',
                'message': f'Legalább 20 M1 gyertya szükséges a kiértékeléshez (adott: {n_bars})'
            }

        last_bar = bars_df.iloc[-1]
        curr_price = float(last_bar['close'] if 'close' in last_bar else last_bar['Close'])
        
        # Időbélyeg kinyerése
        if hasattr(last_bar, 'name') and isinstance(last_bar.name, (pd.Timestamp, datetime)):
            dt = last_bar.name
        elif 'Timestamp' in last_bar:
            dt = pd.to_datetime(last_bar['Timestamp'])
        else:
            dt = datetime.now()

        # 1. L0 VÉTÓ RÉTEG
        is_vetoed, veto_reasons = self.veto_layer.evaluate_all(
            dt=dt,
            spread_pts=current_spread_pts,
            in_news_blackout=in_news_blackout
        )

        # 2. L1 KAUZÁLIS S/R & ZIGZAG
        sr_data = self.causal_sr.calculate_levels(bars_df)

        # 3. L1.5 HMM REZSIM (Kauzális motor + MT5 bridge adatok finomítása)
        hmm_data = self.regime_tracker.evaluate_regime(bars_df)
        if mt5_hud_data and mt5_hud_data.get('hmm_state_name') and mt5_hud_data.get('hmm_state_name') != '---' and mt5_hud_data.get('hmm_state', -1) != -1:
            if 'hmm_state' in mt5_hud_data and mt5_hud_data['hmm_state'] != -1:
                hmm_data['state_id'] = int(mt5_hud_data['hmm_state'])
                hmm_data['regime'] = str(mt5_hud_data.get('hmm_state_name', hmm_data['regime']))
            if 'hmm_confidence' in mt5_hud_data:
                hmm_data['confidence'] = float(mt5_hud_data['hmm_confidence'])
            if 'hmm_score' in mt5_hud_data:
                hmm_data['score'] = float(mt5_hud_data['hmm_score'])
            if 'hmm_level' in mt5_hud_data:
                hmm_data['level'] = str(mt5_hud_data['hmm_level'])
                hmm_data['anomaly'] = bool(mt5_hud_data['hmm_level'] == 'critical')
            if 'hmm_type' in mt5_hud_data:
                hmm_data['type'] = str(mt5_hud_data['hmm_type'])
            if 'hmm_ll' in mt5_hud_data:
                hmm_data['logl'] = float(mt5_hud_data['hmm_ll'])
            if 'hmm_entropy_norm' in mt5_hud_data:
                hmm_data['entropy_norm'] = float(mt5_hud_data['hmm_entropy_norm'])
            if 'hmm_kl' in mt5_hud_data:
                hmm_data['kl'] = float(mt5_hud_data['hmm_kl'])
            if 'hmm_surprise' in mt5_hud_data:
                hmm_data['surprise'] = float(mt5_hud_data['hmm_surprise'])
            if 'hmm_ret_1' in mt5_hud_data:
                hmm_data['r1'] = float(mt5_hud_data['hmm_ret_1'])
            if 'hmm_ret_5' in mt5_hud_data:
                hmm_data['r5'] = float(mt5_hud_data['hmm_ret_5'])
            if 'hmm_duration' in mt5_hud_data:
                hmm_data['duration'] = float(mt5_hud_data['hmm_duration'])
            if 'hmm_vol' in mt5_hud_data:
                hmm_data['vol'] = float(mt5_hud_data['hmm_vol'])
            if 'hmm_alt_name' in mt5_hud_data:
                hmm_data['alt_name'] = str(mt5_hud_data['hmm_alt_name'])
            if 'hmm_alt_prob' in mt5_hud_data:
                hmm_data['alt_prob'] = float(mt5_hud_data['hmm_alt_prob'])
            if 'hmm_dq_speed' in mt5_hud_data:
                hmm_data['dq_speed'] = float(mt5_hud_data['hmm_dq_speed'])
            if 'hmm_is_building' in mt5_hud_data:
                hmm_data['is_building'] = bool(mt5_hud_data['hmm_is_building'])
            if 'hmm_is_dissolving' in mt5_hud_data:
                hmm_data['is_dissolving'] = bool(mt5_hud_data['hmm_is_dissolving'])
            if 'hmm_is_interrupted' in mt5_hud_data:
                hmm_data['is_interrupted'] = bool(mt5_hud_data['hmm_is_interrupted'])
            if mt5_hud_data.get('hmm_posterior') and len(mt5_hud_data['hmm_posterior']) == 6:
                hmm_data['posterior'] = list(mt5_hud_data['hmm_posterior'])
            if 'hmm_rare_trans' in mt5_hud_data:
                hmm_data['rare'] = bool(mt5_hud_data['hmm_rare_trans'])
                hmm_data['rare_trans'] = hmm_data['rare']
            if 'hmm_s_warning' in mt5_hud_data:
                hmm_data['s_warning'] = float(mt5_hud_data['hmm_s_warning'])
            if 'hmm_s_critical' in mt5_hud_data:
                hmm_data['s_critical'] = float(mt5_hud_data['hmm_s_critical'])
            if 'hmm_kl_warning' in mt5_hud_data:
                hmm_data['kl_warning'] = float(mt5_hud_data['hmm_kl_warning'])
            if 'hmm_kl_critical' in mt5_hud_data:
                hmm_data['kl_critical'] = float(mt5_hud_data['hmm_kl_critical'])
            if 'hmm_h_warning' in mt5_hud_data:
                hmm_data['h_warning'] = float(mt5_hud_data['hmm_h_warning'])
            if 'hmm_anomaly_warning' in mt5_hud_data:
                hmm_data['anomaly_warning'] = float(mt5_hud_data['hmm_anomaly_warning'])
            if 'hmm_anomaly_critical' in mt5_hud_data:
                hmm_data['anomaly_critical'] = float(mt5_hud_data['hmm_anomaly_critical'])
            if 'hmm_score_ll' in mt5_hud_data:
                hmm_data['score_ll'] = float(mt5_hud_data['hmm_score_ll'])
            if 'hmm_score_trans' in mt5_hud_data:
                hmm_data['score_trans'] = float(mt5_hud_data['hmm_score_trans'])
            if 'hmm_score_osc' in mt5_hud_data:
                hmm_data['score_osc'] = float(mt5_hud_data['hmm_score_osc'])
            if 'hmm_w_ll' in mt5_hud_data:
                hmm_data['w_ll'] = float(mt5_hud_data['hmm_w_ll'])
            if 'hmm_w_trans' in mt5_hud_data:
                hmm_data['w_trans'] = float(mt5_hud_data['hmm_w_trans'])
            if 'hmm_w_osc' in mt5_hud_data:
                hmm_data['w_osc'] = float(mt5_hud_data['hmm_w_osc'])
            if 'hmm_transition_prob' in mt5_hud_data:
                hmm_data['transition_prob'] = float(mt5_hud_data['hmm_transition_prob'])
            if 'hmm_trend_str' in mt5_hud_data:
                hmm_data['trend_str'] = float(mt5_hud_data['hmm_trend_str'])
            if 'hmm_trend_dir' in mt5_hud_data:
                hmm_data['trend_dir'] = int(mt5_hud_data['hmm_trend_dir'])
        # HMM Vétó ellenőrzés (Küszöbök átlépésekor azonnali kereskedési tiltás)
        if hmm_data.get('anomaly', False) or hmm_data.get('level') == 'critical':
            is_vetoed = True
            veto_reasons.append(f"HMM Anomália: logL={hmm_data.get('logl', 0.0):.1f} < {self.config.hmm_ll_threshold:.1f} ({hmm_data.get('type', 'kritikus')})")
        if hmm_data.get('score', 0.0) >= hmm_data.get('anomaly_critical', 0.60):
            is_vetoed = True
            veto_reasons.append(f"HMM Kritikus Anomália Pontszám ({hmm_data.get('score', 0.0):.2f} >= {hmm_data.get('anomaly_critical', 0.60):.2f})")
        if hmm_data.get('rare_trans', False):
            is_vetoed = True
            veto_reasons.append("HMM Ritka Átmenet (Likviditási Csapda veszély!)")
        if hmm_data.get('is_interrupted', False):
            is_vetoed = True
            veto_reasons.append("HMM Megtört Rezsim (Stop Söprés / Agresszív ellenirányú beavatkozás)")
        # Manipulációs Csapda Vétó (AltProb > 30%)
        alt_p = float(hmm_data.get('alt_prob', 0.0))
        alt_n = str(hmm_data.get('alt_name', '---'))
        if alt_p >= 0.30 and alt_n != '---':
            is_vetoed = True
            veto_reasons.append(f"HMM Manipulációs Csapda: AltProb={alt_p*100:.0f}% >= 30% ({alt_n})")
        # Bayesian Surprise Vétó (S >= S_crit)
        s_crit = float(hmm_data.get('s_critical', 1.08))
        s_val = float(hmm_data.get('surprise', 0.0))
        if s_val >= s_crit and s_val > 0.05:
            is_vetoed = True
            veto_reasons.append(f"HMM Extrém Meglepetés: S={s_val:.2f} >= {s_crit:.2f}")
        if hmm_data.get('kl', 0.0) >= hmm_data.get('kl_critical', 2.67) and hmm_data.get('kl', 0.0) > 0.1:
            is_vetoed = True
            veto_reasons.append(f"HMM Kritikus KL Eltérés: KL={hmm_data.get('kl', 0.0):.2f} >= {hmm_data.get('kl_critical', 2.67):.2f}")

        # 4. L2 TÖBB-HORIZONTÚ VALÓSZÍNŰSÉGEK (5m, 10m, 15m)
        horizons = self.horizon_estimator.estimate_horizons(
            bars_df=bars_df,
            sr_data=sr_data,
            hmm_data=hmm_data
        )

        # 5. L3 HIBRID RL DÖNTÉSI AGY (Kauzális Heurisztikus + Neurális Konszenzus)
        h_data = self.heuristic_brain.evaluate_decision(
            bars_df=bars_df,
            sr_data=sr_data,
            hmm_data=hmm_data,
            current_spread_pts=current_spread_pts
        )
        nn_raw = self.nn_brain.evaluate(
            bars_df=bars_df,
            sr_data=sr_data,
            hmm_data=hmm_data,
            current_spread_pts=current_spread_pts
        )

        # Ha a neurális modell módus-összeomlásba futott (pl. >85% SELL miközben a piac emelkedik),
        # a heurisztikus momentum és HMM stabilizátor azonnal korrigálja az egyensúlyt
        p_b_nn = float(nn_raw.get('p_buy', 0.25))
        p_s_nn = float(nn_raw.get('p_sell', 0.25))
        p_b_h = float(h_data.get('p_buy', 0.33))
        p_s_h = float(h_data.get('p_sell', 0.33))
        p_h_h = float(h_data.get('p_hold', 0.34))

        # 70% kauzális robusztus logika + 30% neurális állapot
        p_b = float(np.clip(p_b_h * 0.70 + p_b_nn * 0.30, 0.05, 0.85))
        p_s = float(np.clip(p_s_h * 0.70 + p_s_nn * 0.30, 0.05, 0.85))
        p_h = float(max(0.05, 1.0 - (p_b + p_s)))
        tot = p_b + p_s + p_h
        p_b, p_s, p_h = p_b / tot, p_s / tot, p_h / tot

        if p_b > p_s and p_b >= 0.38:
            action_name = 'BUY'
        elif p_s > p_b and p_s >= 0.38:
            action_name = 'SELL'
        else:
            action_name = 'HOLD'

        nn_data = dict(nn_raw)
        nn_data.update({
            'neural_action': action_name,
            'action': action_name,
            'p_buy': round(float(p_b), 2),
            'p_sell': round(float(p_s), 2),
            'p_hold': round(float(p_h), 2),
            'p_close': float(nn_raw.get('p_close', 0.05)),
            'forecast': round(float(p_b - p_s), 2),
            'expected_value': round(float(h_data.get('edge_advantage_pts', 0.0)), 2)
        })

        # 5.5. L3.2 VALÓDI MULTI-TIMEFRAME TRA-TCN ENSEMBLE (1m, 2m, 3m, 5m, 15m)
        tra_tcn_data = self.tra_tcn_mtf.evaluate_all(bars_df)
        try:
            import json as _json_tcn
            import os as _os_tcn
            import time as _time_tcn
            _conf_t = tra_tcn_data.get("confluence", {}) or {}
            _dir_t = str(_conf_t.get("direction", tra_tcn_data.get("consensus", "HOLD"))).upper()
            _tcn_out = {
                "sym": self.config.symbol,
                "ts": _time_tcn.time(),
                "status": tra_tcn_data.get("status", "OK"),
                "consensus": _dir_t,
                "agreement": str(_conf_t.get("agreement", tra_tcn_data.get("agreement", ""))),
                "p_long": float(_conf_t.get("p_long_weighted", 0.33)),
                "p_short": float(_conf_t.get("p_short_weighted", 0.33)),
                "p_noise": float(max(0.0, 1.0 - float(_conf_t.get("p_long_weighted", 0.33)) - float(_conf_t.get("p_short_weighted", 0.33)))),
            }
            _s_dir = "/data/LGBM_copilot/state"
            _os_tcn.makedirs(_s_dir, exist_ok=True)
            _tmp_p = _os_tcn.path.join(_s_dir, f".tra_tcn_policy_{self.config.symbol}.json.tmp")
            _dst_p = _os_tcn.path.join(_s_dir, f"tra_tcn_policy_{self.config.symbol}.json")
            with open(_tmp_p, "w") as _fp:
                _json_tcn.dump(_tcn_out, _fp)
            _os_tcn.replace(_tmp_p, _dst_p)
        except Exception:
            pass

        # 5.6. L3.3 META-NN+HMM MTF META-KONTROLLER
        chart_pred_data = self.qwen_meta.evaluate_for_advisor(
            extractor=self.smc_feature_extractor,
            smc_engine=SMCEngine,
            symbol=self.config.symbol,
            bars_df=bars_df,
            current_spread_pts=current_spread_pts,
            mt5_hud_data=mt5_hud_data,
            meta_nn=getattr(self, "meta_nn", None),
            hmm_det=getattr(self, "hmm_anom_det", None),
        )

        # 6. L3.5 POZÍCIÓ ŐR & ÉLŐ VISSZACSATOLÁSÚ TANÍTÁS
        guardian_data: Optional[Dict[str, Any]] = None
        if mt5_hud_data:
            guardian_data = self.guardian.update_and_evaluate(
                mt5_hud_data=mt5_hud_data,
                rl_brain_data=nn_data,
                sr_data=sr_data,
                current_spread_pts=current_spread_pts,
                nn_brain=self.nn_brain,
                error_attributor=self.error_attributor,
                bars_df=bars_df
            )

        # 7. L4 GÉPI VÉLEMÉNY SZINTÉZIS
        opinion_text = self.opinion_synthesizer.synthesize(
            is_vetoed=is_vetoed,
            veto_reasons=veto_reasons,
            horizons=horizons,
            sr_data=sr_data,
            hmm_data=hmm_data,
            rl_brain_data=nn_data,
            guardian_data=guardian_data,
            tra_tcn_data=tra_tcn_data
        )

        last_error_summary = self.error_attributor.get_last_error_summary()

        return {
            'timestamp': str(dt),
            'symbol': self.config.symbol,
            'timeframe': self.config.timeframe,
            'current_price': curr_price,
            'actionable': not is_vetoed,
            'vetoes': veto_reasons,
            'horizons': horizons,
            'causal_sr': sr_data,
            'hmm_regime': hmm_data,
            'tra_tcn_mtf': tra_tcn_data,
            'chart_predictor_mtf': chart_pred_data,
            'nn_brain': nn_data,
            'guardian': guardian_data,
            'last_error_summary': last_error_summary,
            'hard_time_exit_min': self.config.hard_time_limit_bars,
            'machine_opinion': opinion_text
        }
