"""
ppo_agent.py
============
Pure PyTorch CleanRL-style Masked Discrete Actor-Critic for BTCUSD v8 RL (`CARD-04`).

Source-verified design (`V8_RL_SPEC.md` §8 v1.1):
  - `[RAG-IGAZOLT]` `MaskedCategorical`: FP32 `-1e8` additive logit masking + valid-only entropy
    (`sb3_contrib/common/maskable/distributions.py:55-68`). Never `-inf`, never FP16.
  - `[RAG-IGAZOLT]` Orthogonal initialization: hidden `sqrt(2)`, critic `1.0`, actor `0.01`,
    bias `0.0` (`cleanrl/cleanrl/ppo.py:L86-107`).
  - `[RAG-IGAZOLT]` `AdaLnActorCritic` (`v8_adaln`): DiT-style conditional modulation
    `h = LN_affine_false(micro) * (1 + scale(cond)) + shift(cond)` with zero-initialized
    modulation layer for exact identity start (`MacroHFT/model/net.py:15-55`).
  - Separate Actor & Critic encoders (`MARLlib-master`), optional `aux_vol` forward-volatility
    regression head on critic trunk (`DeepScalper` paper concept, training-only).
  - Atomic checkpoint save/load (`tmp -> os.replace`) bundling weights, `RobustFeatureScaler`,
    configs, and `OBS_SCHEMA_HASH` verification.
  - Zero `sb3-contrib` dependency -> `< 0.5 ms` CPU inference on `mx-1` Xeon E5-2640 v4.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import (
    N_ACTIONS,
    OBS_DIM,
    OBS_SCHEMA_HASH,
    STREAM_A_DIM,
)
from .data_loader import RobustFeatureScaler

MASK_NEG_INF_FP32: float = -1e8


def ortho_init(layer: nn.Linear, gain: float = float(np.sqrt(2.0)), bias_const: float = 0.0) -> nn.Linear:
    """CleanRL orthogonal linear initialization (`cleanrl/ppo.py:L86-107`)."""
    nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, bias_const)
    return layer


class MaskedCategorical:
    """
    FP32 masked categorical distribution with valid-only entropy
    (`sb3_contrib/common/maskable/distributions.py:55-68`).
    """

    def __init__(self, logits: torch.Tensor, mask: torch.Tensor) -> None:
        logits_f = logits.float()
        mask_b = mask.bool()
        assert logits_f.shape == mask_b.shape, (
            f"Logit/mask shape mismatch: {logits_f.shape} vs {mask_b.shape}"
        )
        assert bool(mask_b.any(dim=-1).all()), (
            "MaskedCategorical received a row with zero valid actions!"
        )
        self.mask = mask_b
        self.masked_logits = torch.where(
            mask_b, logits_f, torch.full_like(logits_f, MASK_NEG_INF_FP32)
        )
        self.log_probs = F.log_softmax(self.masked_logits, dim=-1)
        self.probs = torch.where(
            mask_b, self.log_probs.exp(), torch.zeros_like(self.log_probs)
        )

    def sample(self) -> torch.Tensor:
        return torch.multinomial(self.probs, num_samples=1).squeeze(-1)

    def mode(self) -> torch.Tensor:
        return torch.argmax(self.masked_logits, dim=-1)

    def log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        idx = actions.long().unsqueeze(-1)
        return self.log_probs.gather(dim=-1, index=idx).squeeze(-1)

    def entropy(self) -> torch.Tensor:
        p_log_p = torch.where(
            self.mask, self.probs * self.log_probs, torch.zeros_like(self.probs)
        )
        return -p_log_p.sum(dim=-1)


class _MlpTrunk(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            ortho_init(nn.Linear(in_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            ortho_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class _AdaLnTrunk(nn.Module):
    """
    DiT-style conditional encoder (`MacroHFT/model/net.py:15-55`):
      - Micro stream (`obs[:, :26]` — Stream A) normalized with affine-free LayerNorm.
      - Conditioning stream (`obs[:, 26:]` — Stream B MTF/HMM + Stream C portfolio/risk)
        produces `(shift, scale)` via zero-initialized final linear layer (exact identity start).
    """

    def __init__(
        self,
        micro_dim: int,
        cond_dim: int,
        hidden_dim: int,
    ) -> None:
        super().__init__()
        self.micro_dim = micro_dim
        self.micro_proj = ortho_init(nn.Linear(micro_dim, hidden_dim))
        self.micro_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)

        self.cond_fc = ortho_init(nn.Linear(cond_dim, hidden_dim))
        self.cond_mod = nn.Linear(hidden_dim, hidden_dim * 2)
        nn.init.zeros_(self.cond_mod.weight)
        nn.init.zeros_(self.cond_mod.bias)

        self.out_proj = ortho_init(nn.Linear(hidden_dim, hidden_dim))
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x_micro = obs[..., : self.micro_dim]
        c_ctx = obs[..., self.micro_dim :]
        x = self.micro_norm(self.micro_proj(x_micro))
        c = F.silu(self.cond_fc(c_ctx))
        shift, scale = self.cond_mod(c).chunk(2, dim=-1)
        h = x * (1.0 + scale) + shift
        return self.out_norm(h + self.out_proj(F.silu(h)))


class _BaseActorCritic(nn.Module):
    arch_name: str = "base"

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        n_actions: int = N_ACTIONS,
        hidden_dim: int = 128,
        use_aux_vol: bool = False,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.n_actions = int(n_actions)
        self.hidden_dim = int(hidden_dim)
        self.use_aux_vol = bool(use_aux_vol)
        self.actor_head = ortho_init(nn.Linear(hidden_dim, n_actions), gain=0.01)
        self.critic_head = ortho_init(nn.Linear(hidden_dim, 1), gain=1.0)
        self.aux_vol_head: Optional[nn.Linear] = (
            ortho_init(nn.Linear(hidden_dim, 1), gain=1.0) if self.use_aux_vol else None
        )

    def _encode_actor(self, obs: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _encode_critic(self, obs: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic_head(self._encode_critic(obs)).squeeze(-1)

    def get_value_and_aux_vol(self, obs: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h_c = self._encode_critic(obs)
        val = self.critic_head(h_c).squeeze(-1)
        aux = self.aux_vol_head(h_c).squeeze(-1) if self.aux_vol_head is not None else None
        return val, aux

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor_head(self._encode_actor(obs))
        dist = MaskedCategorical(logits, mask)
        if action is None:
            action = dist.mode() if deterministic else dist.sample()
        value = self.get_value(obs)
        return action, dist.log_prob(action), dist.entropy(), value, dist.probs

    @torch.no_grad()
    def predict_probs(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        logits = self.actor_head(self._encode_actor(obs))
        return MaskedCategorical(logits, mask).probs


class MlpActorCritic(_BaseActorCritic):
    """Separate-trunk MLP Actor-Critic (`v8_mlp` baseline)."""

    arch_name: str = "v8_mlp"

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        n_actions: int = N_ACTIONS,
        hidden_dim: int = 128,
        use_aux_vol: bool = False,
    ) -> None:
        super().__init__(obs_dim, n_actions, hidden_dim, use_aux_vol)
        self.actor_trunk = _MlpTrunk(obs_dim, hidden_dim)
        self.critic_trunk = _MlpTrunk(obs_dim, hidden_dim)

    def _encode_actor(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor_trunk(obs)

    def _encode_critic(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic_trunk(obs)


class AdaLnActorCritic(_BaseActorCritic):
    """Separate-trunk DiT-AdaLN Conditional Actor-Critic (`v8_adaln` primary)."""

    arch_name: str = "v8_adaln"

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        n_actions: int = N_ACTIONS,
        hidden_dim: int = 128,
        micro_dim: int = STREAM_A_DIM,
        use_aux_vol: bool = False,
    ) -> None:
        super().__init__(obs_dim, n_actions, hidden_dim, use_aux_vol)
        cond_dim = obs_dim - micro_dim
        assert cond_dim > 0, f"Invalid micro_dim={micro_dim} for obs_dim={obs_dim}"
        self.actor_trunk = _AdaLnTrunk(micro_dim, cond_dim, hidden_dim)
        self.critic_trunk = _AdaLnTrunk(micro_dim, cond_dim, hidden_dim)

    def _encode_actor(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor_trunk(obs)

    def _encode_critic(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic_trunk(obs)


def build_agent(
    arch: str = "v8_adaln",
    obs_dim: int = OBS_DIM,
    n_actions: int = N_ACTIONS,
    hidden_dim: int = 128,
    use_aux_vol: bool = False,
) -> _BaseActorCritic:
    if arch == "v8_mlp":
        return MlpActorCritic(obs_dim=obs_dim, n_actions=n_actions, hidden_dim=hidden_dim, use_aux_vol=use_aux_vol)
    if arch == "v8_adaln":
        return AdaLnActorCritic(obs_dim=obs_dim, n_actions=n_actions, hidden_dim=hidden_dim, use_aux_vol=use_aux_vol)
    raise ValueError(f"Unknown agent architecture: {arch} (expected 'v8_mlp' or 'v8_adaln')")


def save_checkpoint(
    path: str,
    agent: _BaseActorCritic,
    scaler: RobustFeatureScaler,
    *,
    env_cfg_dict: Dict[str, Any],
    mask_cfg_dict: Dict[str, Any],
    reward_cfg_dict: Dict[str, Any],
    seed: int,
    total_steps: int,
    dev_metrics: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    """Atomically write a self-contained v8 RL `.pt` checkpoint (`tmp -> os.replace`)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload: Dict[str, Any] = {
        "model_state_dict": {k: v.detach().cpu() for k, v in agent.state_dict().items()},
        "arch": agent.arch_name,
        "hidden_dim": agent.hidden_dim,
        "use_aux_vol": agent.use_aux_vol,
        "obs_dim": agent.obs_dim,
        "n_actions": agent.n_actions,
        "obs_schema_hash": OBS_SCHEMA_HASH,
        "scaler_dict": scaler.to_dict(),
        "env_cfg_dict": dict(env_cfg_dict),
        "mask_cfg_dict": dict(mask_cfg_dict),
        "reward_cfg_dict": dict(reward_cfg_dict),
        "seed": int(seed),
        "total_steps": int(total_steps),
        "dev_metrics": dict(dev_metrics or {}),
        "extra": dict(extra or {}),
    }
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def load_checkpoint(
    path: str,
    device: str | torch.device = "cpu",
    verify_schema: bool = True,
) -> Tuple[_BaseActorCritic, RobustFeatureScaler, Dict[str, Any]]:
    """Load and validate a self-contained v8 RL `.pt` checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if verify_schema and ckpt.get("obs_schema_hash") != OBS_SCHEMA_HASH:
        raise ValueError(
            f"OBS_SCHEMA_HASH mismatch in {path}: "
            f"ckpt={ckpt.get('obs_schema_hash')} vs current={OBS_SCHEMA_HASH}"
        )
    agent = build_agent(
        arch=str(ckpt["arch"]),
        obs_dim=int(ckpt["obs_dim"]),
        n_actions=int(ckpt["n_actions"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        use_aux_vol=bool(ckpt.get("use_aux_vol", False)),
    )
    agent.load_state_dict(ckpt["model_state_dict"], strict=True)
    agent.to(device)
    agent.eval()
    scaler = RobustFeatureScaler.from_dict(ckpt["scaler_dict"])
    meta = {k: v for k, v in ckpt.items() if k not in ("model_state_dict", "scaler_dict")}
    return agent, scaler, meta
