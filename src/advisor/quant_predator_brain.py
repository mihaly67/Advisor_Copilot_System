#!/usr/bin/env python3
"""
Quant-Predator v2 — Production Sequence Brain for XAUUSD M1 Scalper
===================================================================
A quant-predator-v2 architektúra közvetlen átvétele:
- 24-gyertyás időbeli szekvencia-ablak (24, 30) = 720 piaci jellemző
- 2-rétegű LSTM (128 rejtett egység) + LayerNorm normalizáció
- Pozíció / PnL állapot összefűzés (131 dimenzió)
- MLP Policy Head [256, 128] -> [HOLD, BUY, SELL, CLOSE]
- MLP Value Head [256, 128] -> V(s) elvárt hozam
- Állapot-elcsúszás mentes (Zero Hidden State Drift): minden inferencia a teljes ablakból történik!
"""

import os
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from advisor.quant_predator_features import (
    WINDOW_SIZE, N_FEATURES, extract_observation_window
)

# Cselekvési kódok
ACT_HOLD = 0
ACT_BUY = 1
ACT_SELL = 2
ACT_CLOSE = 3

ACTION_NAMES = {
    ACT_HOLD: 'HOLD',
    ACT_BUY: 'BUY',
    ACT_SELL: 'SELL',
    ACT_CLOSE: 'CLOSE'
}


class QuantPredatorSequenceNet(nn.Module):
    """
    Quant-Predator v2 LSTM Sequence Encoder + Actor-Critic Heads.
    """

    def __init__(
        self,
        n_features: int = N_FEATURES,
        window_size: int = WINDOW_SIZE,
        lstm_hidden: int = 128,
        n_layers: int = 2,
        dropout: float = 0.1,
        state_dim: int = 3
    ):
        super().__init__()
        self.n_features = n_features
        self.window_size = window_size
        self.lstm_hidden = lstm_hidden
        self.state_dim = state_dim

        # 2-rétegű LSTM a 24-gyertyás piaci ablakhoz
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=lstm_hidden,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0
        )
        self.layer_norm = nn.LayerNorm(lstm_hidden)

        # Kombinált dimenzió: piaci összefoglaló (128) + pozíció állapot (3)
        combined_dim = lstm_hidden + state_dim

        # Actor Policy Head [256, 128] -> 4 akció
        self.actor_head = nn.Sequential(
            nn.Linear(combined_dim, 256),
            nn.LayerNorm(256),
            nn.LeakyReLU(0.1),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.LeakyReLU(0.1),
            nn.Linear(128, 4)
        )

        # Critic Value Head [256, 128] -> 1 skalár V(s)
        self.critic_head = nn.Sequential(
            nn.Linear(combined_dim, 256),
            nn.LayerNorm(256),
            nn.LeakyReLU(0.1),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.LeakyReLU(0.1),
            nn.Linear(128, 1)
        )

        self._init_weights()

    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name and len(param.shape) >= 2:
                nn.init.orthogonal_(param, gain=np.sqrt(2))
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)

    def forward(
        self,
        seq: torch.Tensor,
        state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Előremenő passz.
        seq: (Batch, window_size, n_features)
        state: (Batch, state_dim) -> ha nincs megadva, nullákkal pótoljuk
        """
        batch_size = seq.shape[0]

        # LSTM kódolás
        _, (hidden, _) = self.lstm(seq)
        # Az utolsó réteg utolsó rejtett állapota normalizálva
        last_hidden = self.layer_norm(hidden[-1])  # (B, lstm_hidden)

        if state is None:
            state = torch.zeros((batch_size, self.state_dim), dtype=seq.dtype, device=seq.device)

        # Kombinálás
        combined = torch.cat([last_hidden, state], dim=1)  # (B, 131)

        logits = self.actor_head(combined)
        value = self.critic_head(combined)
        return logits, value


class QuantPredatorBrain:
    """
    Quant Predator v2 döntési agy a Scalper Advisor számára.
    """

    def __init__(
        self,
        weights_path: Optional[Path] = None,
        learning_rate: float = 1e-4
    ):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.network = QuantPredatorSequenceNet().to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=learning_rate, weight_decay=1e-5)

        self.total_learning_steps = 0
        self.recent_losses = []
        self.recent_rewards = []

        self.weights_file = weights_path or Path("/data/LGBM_copilot/models/neural/quant_predator_xauusd.pt")
        self.weights_file.parent.mkdir(parents=True, exist_ok=True)

        if self.weights_file.exists():
            self.load_weights(self.weights_file)

    def build_state_package(
        self,
        bars_df: pd.DataFrame,
        sr_data: Optional[Dict[str, Any]] = None,
        hmm_data: Optional[Dict[str, Any]] = None,
        current_spread_pts: float = 0.20,
        position_state: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Legyártja a 24-gyertyás szekvenciát és a pozíció állapotvektort.
        Visszaad: (seq_window, pos_state, flat_state_vec)
        """
        seq_window = extract_observation_window(
            bars_df, sr_data, hmm_data, current_spread_pts, window_size=WINDOW_SIZE
        )  # (24, 30)

        if position_state is None:
            pos_state = np.zeros(3, dtype=np.float32)
        else:
            pos_state = position_state.astype(np.float32)

        # Lapított állapotvektor kompatibilitáshoz (720 + 3 = 723 dimenzió)
        flat_state_vec = np.concatenate([seq_window.flatten(), pos_state])

        return seq_window, pos_state, flat_state_vec

    def evaluate(
        self,
        bars_df: pd.DataFrame,
        sr_data: Optional[Dict[str, Any]] = None,
        hmm_data: Optional[Dict[str, Any]] = None,
        current_spread_pts: float = 0.20,
        position_state: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Tiszta, állapot-elcsúszás mentes neurális következtetés (Inference).
        """
        seq_window, pos_state, flat_state_vec = self.build_state_package(
            bars_df, sr_data, hmm_data, current_spread_pts, position_state
        )

        self.network.eval()
        with torch.no_grad():
            t_seq = torch.from_numpy(seq_window).unsqueeze(0).to(self.device)  # (1, 24, 30)
            t_state = torch.from_numpy(pos_state).unsqueeze(0).to(self.device)  # (1, 3)

            logits, value = self.network(t_seq, t_state)
            val = float(value.cpu().numpy()[0, 0])
            probs = F.softmax(logits, dim=-1).cpu().numpy()[0]

        p_hold = float(probs[ACT_HOLD])
        p_buy = float(probs[ACT_BUY])
        p_sell = float(probs[ACT_SELL])
        p_close = float(probs[ACT_CLOSE])

        action_idx = int(np.argmax(probs))
        action_name = ACTION_NAMES[action_idx]

        forecast = float(p_buy - p_sell)
        conf_pct = int(round(float(np.max(probs)) * 100))

        # Utolsó gyertya technikai indikátorai a megjelenítéshez
        last_bar_feat = seq_window[-1]
        trend_cross = float(last_bar_feat[19])  # htf_trend
        trend_slope = float(last_bar_feat[18])  # trend_slope_30
        regime_dir = float(last_bar_feat[26] - last_bar_feat[27])  # hmm_bull - hmm_bear

        return {
            'state_vector': flat_state_vec,
            'seq_window': seq_window,
            'pos_state': pos_state,
            'neural_action': action_name,
            'action': action_name,
            'forecast': forecast,
            'expected_value': val,
            'p_hold': p_hold,
            'p_buy': p_buy,
            'p_sell': p_sell,
            'p_close': p_close,
            'confidence_pct': conf_pct,
            'trend_cross': trend_cross,
            'trend_slope': trend_slope,
            'regime_dir': regime_dir,
            'total_learning_steps': self.total_learning_steps,
            'architecture': 'QuantPredator_v2_LSTM_Sequence',
            'device': str(self.device)
        }

    def online_update(
        self,
        state: np.ndarray,
        action_name: str,
        reward: float,
        next_state: np.ndarray,
        done: bool = True
    ) -> Dict[str, float]:
        """
        Élő Actor-Critic tanulási lépés (TD-Update) lezárt kötések után.
        """
        self.network.train()

        act_map = {'HOLD': 0, 'BUY': 1, 'SELL': 2, 'CLOSE': 3}
        action_idx = act_map.get(action_name, 0)

        # Kibontjuk a lapított állapotvektort (720 + 3)
        expected_flat_len = WINDOW_SIZE * N_FEATURES + 3
        if len(state) != expected_flat_len or len(next_state) != expected_flat_len:
            return {'error': 'state vector length mismatch'}

        s_seq = state[:WINDOW_SIZE * N_FEATURES].reshape(WINDOW_SIZE, N_FEATURES)
        s_pos = state[WINDOW_SIZE * N_FEATURES:]

        ns_seq = next_state[:WINDOW_SIZE * N_FEATURES].reshape(WINDOW_SIZE, N_FEATURES)
        ns_pos = next_state[WINDOW_SIZE * N_FEATURES:]

        t_seq = torch.from_numpy(s_seq).unsqueeze(0).to(self.device)
        t_pos = torch.from_numpy(s_pos).unsqueeze(0).to(self.device)

        nt_seq = torch.from_numpy(ns_seq).unsqueeze(0).to(self.device)
        nt_pos = torch.from_numpy(ns_pos).unsqueeze(0).to(self.device)

        a_t = torch.tensor([action_idx], device=self.device)
        r_t = torch.tensor([reward], dtype=torch.float32, device=self.device)

        logits, v_s = self.network(t_seq, t_pos)
        with torch.no_grad():
            _, v_next = self.network(nt_seq, nt_pos)
            target_v = r_t + (0.0 if done else 0.99 * v_next)

        td_error = (target_v - v_s).squeeze(0)

        log_probs = F.log_softmax(logits, dim=-1)
        action_log_prob = log_probs[0, a_t]
        policy_loss = - (action_log_prob * td_error.detach()).mean()
        value_loss = F.mse_loss(v_s.squeeze(0), target_v)

        probs = F.softmax(logits, dim=-1)
        entropy = - torch.sum(probs * log_probs, dim=-1).mean()

        total_loss = policy_loss + 0.5 * value_loss - 0.01 * entropy

        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=0.5)
        self.optimizer.step()

        self.total_learning_steps += 1
        loss_val = float(total_loss.item())
        self.recent_losses.append(loss_val)
        self.recent_rewards.append(reward)
        if len(self.recent_losses) > 50:
            self.recent_losses.pop(0)
            self.recent_rewards.pop(0)

        if self.total_learning_steps % 5 == 0:
            self.save_weights(self.weights_file)

        return {
            'loss': loss_val,
            'policy_loss': float(policy_loss.item()),
            'value_loss': float(value_loss.item()),
            'td_error': float(td_error.item()),
            'step': self.total_learning_steps
        }

    def save_weights(self, path: Path):
        torch.save({
            'state_dict': self.network.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'total_steps': self.total_learning_steps
        }, str(path))

    def load_weights(self, path: Path):
        try:
            ckpt = torch.load(str(path), map_location=self.device)
            if 'state_dict' in ckpt:
                self.network.load_state_dict(ckpt['state_dict'])
            if 'optimizer_state' in ckpt:
                self.optimizer.load_state_dict(ckpt['optimizer_state'])
            self.total_learning_steps = ckpt.get('total_steps', 0)
        except Exception:
            pass

