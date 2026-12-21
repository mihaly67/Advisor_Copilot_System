#!/usr/bin/env python3
"""
nn_policy_gpu.py
================
Valódi többrétegű PyTorch Actor-Critic Neurális Háló (Quadro P4000 GPU)
a Killzone-tudatos RL kiképzéshez és élő SL (emberi beavatkozás) finomhangoláshoz.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.ln1 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = F.gelu(self.ln1(self.fc1(x)))
        h = self.drop(h)
        h = self.ln2(self.fc2(h))
        return F.gelu(x + h)


class NNPolicyNet(nn.Module):
    """~52,000 paraméteres Residual MLP Actor-Critic háló."""

    def __init__(self, in_dim: int = 16, hidden_dim: int = 128, n_actions: int = 3):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.res1 = ResidualBlock(hidden_dim, dropout=0.1)
        self.res2 = ResidualBlock(hidden_dim, dropout=0.1)
        self.head_shared = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
        )
        self.actor = nn.Linear(64, n_actions)
        self.critic = nn.Linear(64, 1)

    def forward(self, x):
        h = self.in_proj(x)
        h = self.res1(h)
        h = self.res2(h)
        h = self.head_shared(h)
        logits = self.actor(h)
        value = self.critic(h).squeeze(-1)
        return logits, value
