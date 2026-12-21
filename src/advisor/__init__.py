"""
Scalper Advisor Moduláris Csomag
===============================
"""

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
from advisor.engine import ScalperAdvisor

__all__ = [
    'AdvisorConfig',
    'VetoLayer',
    'CausalSR',
    'HMMRegimeTracker',
    'MultiHorizonEstimator',
    'OpinionSynthesizer',
    'RLDecisionBrain',
    'NeuralRLDecisionBrain',
    'PositionGuardian',
    'ErrorAttributor',
    'ScalperAdvisor',
]
