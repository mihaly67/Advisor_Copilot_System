#!/usr/bin/env python3
"""
Quant-Predator v2 — Production Sequence Brain for XAUUSD M1 Scalper
===================================================================
A quant-predator-v2 architektúra alapján a korábbi toldozgatott egy-lépéses
GRU helyére épített tiszta, állapot-elcsúszás mentes (Zero Hidden State Drift)
24-gyertyás LSTM szekvencia modell.

Jellemzők:
1. 24-gyertyás csúszóablak mátrix (24 bar x 30 stacionárius feature = 720 bemeneti dimenzió).
2. 2-rétegű LSTM szekvenciális kódoló (128 rejtett egység) + LayerNorm normalizáció.
3. Pozíció/PnL állapot összefűzés (131 dimenzió) -> MLP Policy Head [256, 128] + Value Head [256, 128].
4. Teljes mértékben szimmetrikus, mind a BUY, mind a SELL irányokat pontosan felismerő előtanított súlyok.
"""

from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd

from advisor.config import AdvisorConfig
from advisor.quant_predator_brain import (
    QuantPredatorBrain, QuantPredatorSequenceNet,
    ACT_HOLD, ACT_BUY, ACT_SELL, ACT_CLOSE, ACTION_NAMES
)
from advisor.quant_predator_features import WINDOW_SIZE, N_FEATURES


class NeuralRLDecisionBrain(QuantPredatorBrain):
    """
    Quant-Predator v2 architektúrájú neurális agy.
    Teljes kompatibilitást biztosít az Advisor motor és felület számára.
    """

    def __init__(self, config: Optional[AdvisorConfig] = None, weights_path: Optional[Path] = None):
        super().__init__(
            weights_path=weights_path or Path("/data/LGBM_copilot/models/neural/quant_predator_xauusd.pt")
        )
        self.config = config or AdvisorConfig()

    def build_state_vector(
        self,
        bars_df: pd.DataFrame,
        sr_data: Optional[Dict[str, Any]] = None,
        hmm_data: Optional[Dict[str, Any]] = None,
        current_spread_pts: float = 0.20
    ) -> np.ndarray:
        """Kompatibilitási metódus: visszaadja a lapított állapotvektort."""
        _, _, flat_vec = self.build_state_package(
            bars_df=bars_df,
            sr_data=sr_data,
            hmm_data=hmm_data,
            current_spread_pts=current_spread_pts
        )
        return flat_vec


# Exportálás kompatibilitás céljából
ActorCriticNetwork = QuantPredatorSequenceNet
