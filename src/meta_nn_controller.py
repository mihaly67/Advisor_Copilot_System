#!/usr/bin/env python3
"""
Hierarchical Meta-NN (Multi-Scale Cross-Attention + Gated Residual Network).
A 7B/14B Qwen Meta-Kontroller < 1.5 ms-os, PyTorch-alapú neurális kiváltása.
Bemenet:
  - x_tf:   (B, 6, 7) -> 6 idősík (M1, M2, M3, M5, M15, H1) x 7 SMC+Stat jellemző
  - x_glob: (B, 6)    -> [atr_norm, spread_atr, vel_z, mtf_str, pos_n_norm, pos_pnl_atr]
Kimenet:
  - dir_logits: (B, 4) -> [BUY, SELL, BOTH, HOLD]
  - hold_prob:  (B, 1) -> [0..1]
  - tp_mult:    (B, 1) -> [1.0..3.5]
  - risk_w:     (B, 1) -> [0.2..1.5]
"""
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TF_ORDER = ("M1", "M2", "M3", "M5", "M15", "H1")
DIR_CLASSES = ("BUY", "SELL", "BOTH", "HOLD")


class GatedResidualNetwork(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, d_out: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out * 2)
        self.proj = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.norm = nn.LayerNorm(d_out)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.proj(x)
        h = F.gelu(self.fc1(x))
        h = self.drop(self.fc2(h))
        val, gate = h.chunk(2, dim=-1)
        out = res + torch.sigmoid(gate) * val
        return self.norm(out)


class HierarchicalMetaNN(nn.Module):
    def __init__(self, n_tfs: int = 6, tf_feat_dim: int = 7, glob_dim: int = 10, d_model: int = 64):
        super().__init__()
        self.n_tfs = n_tfs
        self.tf_embed = nn.Parameter(torch.randn(1, n_tfs, d_model) * 0.02)
        self.tf_proj = nn.Sequential(
            nn.Linear(tf_feat_dim, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=4, dropout=0.1, batch_first=True)
        self.attn_norm = nn.LayerNorm(d_model)
        self.tf_grn = GatedResidualNetwork(d_model, d_model * 2, d_model, dropout=0.1)

        # Globális + pozíció kontextus fúzió (d_model * 2: mean + last/H1-M15 pool + glob)
        self.glob_proj = nn.Sequential(
            nn.Linear(glob_dim, d_model // 2),
            nn.GELU(),
            nn.LayerNorm(d_model // 2),
        )
        fused_dim = d_model * 2 + (d_model // 2)
        self.fusion_grn = GatedResidualNetwork(fused_dim, 128, 64, dropout=0.1)

        self.head_dir = nn.Linear(64, 4)     # BUY, SELL, BOTH, HOLD
        self.head_hold = nn.Linear(64, 1)    # hold_trend logit
        self.head_tp = nn.Linear(64, 1)      # tp_mult
        self.head_risk = nn.Linear(64, 1)    # risk_w

    def forward(self, x_tf: torch.Tensor, x_glob: torch.Tensor):
        # x_tf: (B, 6, 7)
        h = self.tf_proj(x_tf) + self.tf_embed
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        h = self.attn_norm(h + attn_out)
        h = self.tf_grn(h)

        # Összefoglaló: átlag az összes TF-en + M15/H1 makró fókusz (index 4..5 átlaga)
        h_mean = h.mean(dim=1)
        h_htf = h[:, 4:, :].mean(dim=1)
        g = self.glob_proj(x_glob)
        z = torch.cat([h_mean, h_htf, g], dim=-1)
        z = self.fusion_grn(z)

        dir_logits = self.head_dir(z)
        hold_logit = self.head_hold(z)
        tp_mult = 1.0 + 2.5 * torch.sigmoid(self.head_tp(z))
        risk_w = 0.2 + 1.3 * torch.sigmoid(self.head_risk(z))
        return dir_logits, hold_logit, tp_mult, risk_w


def state_json_to_tensors(state_json: Dict[str, Any]):
    mtf = state_json.get("mtf", {})
    tf_rows = []
    for k in TF_ORDER:
        d = mtf.get(k, {})
        tf_rows.append([
            float(d.get("bias", 0.0)),
            float(d.get("bos", 0.0)),
            float(d.get("swp", 0.0)),
            float(np.clip(float(d.get("ob_atr", 0.0)), -20.0, 20.0)) / 10.0,
            float(np.clip(float(d.get("fvg_atr", 0.0)), -20.0, 20.0)) / 10.0,
            float(d.get("er", 0.0)),
            float(np.clip(float(d.get("t_stat", 0.0)), -15.0, 15.0)) / 5.0,
        ])
    pos = state_json.get("pos", {})
    hmm = state_json.get("hmm", {})
    glob = [
        float(np.clip(float(state_json.get("atr", 2.0)), 0.1, 20.0)) / 5.0,
        float(np.clip(float(state_json.get("spread_atr", 0.1)), 0.0, 2.0)),
        float(np.clip(float(state_json.get("vel_z", 0.0)), -5.0, 5.0)) / 2.0,
        float(state_json.get("mtf_str", 0.0)),
        float(np.clip(float(pos.get("n", 0)), 0.0, 10.0)) / 5.0,
        float(np.clip(float(pos.get("pnl_atr", 0.0)), -10.0, 10.0)) / 5.0,
        # Csak a statisztikailag igazolt értékes HMM csatornák (állapot-ID nélkül):
        float(np.clip(float(hmm.get("anom", 0.0)), 0.0, 1.0)),
        float(np.clip(float(hmm.get("uncert", 0.0)), 0.0, 1.0)),
        float(np.clip(float(hmm.get("trans_p", 0.0)), 0.0, 1.0)),
        float(np.clip(float(hmm.get("ll", 0.0)), -30.0, 30.0)) / 10.0,
        # Advisor 6 vízszintes HMM bar hiányzó 4 csatornája (glob_dim=14):
        float(np.clip(float(hmm.get("kl_div", 0.0)), 0.0, 5.0)) / 3.0,
        float(np.clip(float(hmm.get("entropy", 0.0)), 0.0, 1.0)),
        float(np.clip(float(hmm.get("surprise", 0.0)), 0.0, 1.0)),
        float(np.clip(float(hmm.get("osc", 0.0)), 0.0, 1.0)),
    ]
    return np.array(tf_rows, dtype=np.float32), np.array(glob, dtype=np.float32)


class MetaNNController:
    """QwenMetaController-kompatibilis < 1.5 ms-os PyTorch Meta-Kontroller."""

    def __init__(
        self,
        model_path: str = "/data/LGBM_copilot/models/meta_nn_xauusd.pt",
        device: Optional[str] = None,
    ):
        self.model_path = model_path
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = HierarchicalMetaNN(glob_dim=10).to(self.device)
        self.loaded = False
        if os.path.exists(self.model_path):
            ckpt = torch.load(self.model_path, map_location=self.device, weights_only=True)
            sd = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
            g_dim = int(sd["glob_proj.0.weight"].shape[1]) if "glob_proj.0.weight" in sd else 10
            if g_dim != 10:
                self.model = HierarchicalMetaNN(glob_dim=g_dim).to(self.device)
            self._glob_dim = g_dim
            self.model.load_state_dict(sd)
            self.model.eval()
            self.loaded = True
        else:
            self._glob_dim = 10

    @torch.no_grad()
    def infer_sync(self, state_json: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        x_tf_np, x_g_np = state_json_to_tensors(state_json)
        x_g_np = x_g_np[: getattr(self, "_glob_dim", 10)]
        x_tf = torch.from_numpy(x_tf_np).unsqueeze(0).to(self.device)
        x_g = torch.from_numpy(x_g_np).unsqueeze(0).to(self.device)
        dir_logits, hold_logit, tp_m, risk_w = self.model(x_tf, x_g)

        probs = F.softmax(dir_logits[0], dim=-1).cpu().numpy()
        d_idx = int(np.argmax(probs))
        d_str = DIR_CLASSES[d_idx]
        hold_p = float(torch.sigmoid(hold_logit[0, 0]).item())
        tp_val = round(float(tp_m[0, 0].item()), 2)
        rw_val = round(float(risk_w[0, 0].item()), 2)

        sp_atr = float(state_json.get("spread_atr", 0.0))
        pos = state_json.get("pos", {})
        if sp_atr > 0.50:
            run_b, mode_s, d_str, add_b = False, "FREEZE", "HOLD", False
        elif int(pos.get("n", 0)) >= 4 and float(pos.get("pnl_atr", 0.0)) <= -5.0:
            run_b, mode_s, d_str, add_b = True, "RECOVERY", "HOLD", False
        elif d_str == "HOLD":
            run_b, mode_s, add_b = False, "FREEZE", False
        else:
            run_b, mode_s, add_b = True, "SNIPER", True

        hold_bool = bool(hold_p >= 0.55 and d_str in ("BUY", "SELL") and run_b)
        if not hold_bool:
            tp_val = 1.0

        dt_ms = (time.perf_counter() - t0) * 1000.0
        mtf = state_json.get("mtf", {})
        tf_dirs = {}
        for k_out, k_in in (("M1", "M1"), ("M5", "M5"), ("M15", "M15"), ("H1", "H1")):
            b = int(mtf.get(k_in, {}).get("bias", 0))
            tf_dirs[k_out] = "BUY" if b > 0 else ("SELL" if b < 0 else "HOLD")

        return {
            "run": run_b,
            "dir": d_str,
            "mode": mode_s,
            "add_allowed": add_b,
            "mcts_depth": 5 if hold_bool else 4,
            "risk_w": rw_val,
            "hold_trend": hold_bool,
            "tp_mult": tp_val,
            "tf_dirs": tf_dirs,
            "source": "meta_nn",
            "latency_ms": round(dt_ms, 3),
            "ts": time.time(),
            "sym": state_json.get("sym", "XAUUSD"),
        }

    @staticmethod
    def build_mcts_action_mask(policy: Dict[str, Any]) -> Dict[str, Any]:
        from qwen_meta_controller import QwenMetaController
        return QwenMetaController.build_mcts_action_mask(policy)


PLAYBOOK_NAMES = (
    "STAND_DOWN",
    "RANGE_SCALP_TRAP",
    "TREND_SURF_SINGLE",
    "TREND_PRESS_TRAP",
    "HARVEST_KEEP_CTR",
)
STRAT_OBS_DIM = 29
STRAT_ACT_DIM = len(PLAYBOOK_NAMES)


class StrategicTacticNet(nn.Module):
    """
    Stratégiai Meta-NN (29-dim valós SMC+TRA-TCN+MTF+ZeroLag+Kosár bemenet):
      - playbook_logits (5): STAND_DOWN / RANGE_SCALP_TRAP / TREND_SURF_SINGLE / TREND_PRESS_TRAP / HARVEST_KEEP_CTR
      - params (3): [target_lots (1..4), trap_target (0..2), trail_patience (0.25..0.95)]
      - value (1): várható kosár-tőkehozam (critic)
    """

    def __init__(self, obs_dim: int = STRAT_OBS_DIM, hidden: int = 96, act_dim: int = STRAT_ACT_DIM):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 64),
            nn.SiLU(),
        )
        self.playbook_head = nn.Linear(64, act_dim)
        self.param_head = nn.Linear(64, 5)
        self.val_head = nn.Linear(64, 1)

        nn.init.orthogonal_(self.playbook_head.weight, gain=0.1)
        nn.init.zeros_(self.playbook_head.bias)
        nn.init.orthogonal_(self.param_head.weight, gain=0.1)
        nn.init.zeros_(self.param_head.bias)
        nn.init.orthogonal_(self.val_head.weight, gain=0.1)
        nn.init.zeros_(self.val_head.bias)

    def forward(self, x: torch.Tensor):
        h = self.trunk(x)
        logits = self.playbook_head(h)
        raw_p = self.param_head(h)
        target_lots = 1.0 + 3.0 * torch.sigmoid(raw_p[..., 0:1])
        trap_target = 2.0 * torch.sigmoid(raw_p[..., 1:2])
        same_pend_target = 2.0 * torch.sigmoid(raw_p[..., 2:3])
        sens_dist_mult = 0.65 + 1.15 * torch.sigmoid(raw_p[..., 3:4])
        trail_patience = 0.25 + 0.70 * torch.sigmoid(raw_p[..., 4:5])
        params = torch.cat([target_lots, trap_target, same_pend_target, sens_dist_mult, trail_patience], dim=-1)
        val = self.val_head(h).squeeze(-1)
        return logits, params, val

    def extract_np_weights(self) -> Dict[str, np.ndarray]:
        sd = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in self.state_dict().items()}
        return sd


def strategic_forward_np(obs: np.ndarray, weights: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, float]:
    """Gyors (<0.1ms) NumPy forward inferencia szimulátorhoz és élő tickhez."""
    x = obs.astype(np.float64)
    # Linear 0 + LayerNorm 1 + SiLU 2
    h = x @ weights["trunk.0.weight"].T + weights["trunk.0.bias"]
    mu = h.mean()
    var = ((h - mu) ** 2).mean()
    h = (h - mu) / math.sqrt(var + 1e-5) * weights["trunk.1.weight"] + weights["trunk.1.bias"]
    h = h / (1.0 + np.exp(-np.clip(h, -20.0, 20.0)))
    # Linear 3 + LayerNorm 4 + SiLU 5
    h = h @ weights["trunk.3.weight"].T + weights["trunk.3.bias"]
    mu = h.mean()
    var = ((h - mu) ** 2).mean()
    h = (h - mu) / math.sqrt(var + 1e-5) * weights["trunk.4.weight"] + weights["trunk.4.bias"]
    h = h / (1.0 + np.exp(-np.clip(h, -20.0, 20.0)))
    # Linear 6 + SiLU 7
    h = h @ weights["trunk.6.weight"].T + weights["trunk.6.bias"]
    h = h / (1.0 + np.exp(-np.clip(h, -20.0, 20.0)))

    logits = h @ weights["playbook_head.weight"].T + weights["playbook_head.bias"]
    raw_p = h @ weights["param_head.weight"].T + weights["param_head.bias"]
    sig_p = 1.0 / (1.0 + np.exp(-np.clip(raw_p, -20.0, 20.0)))
    params = np.array([
        1.0 + 3.0 * sig_p[0],
        2.0 * sig_p[1],
        2.0 * sig_p[2],
        0.65 + 1.15 * sig_p[3],
        0.25 + 0.70 * sig_p[4],
    ], dtype=np.float64)
    val = float((h @ weights["val_head.weight"].T + weights["val_head.bias"])[0])
    return logits, params, val


def build_strategic_mask(
    sig_dir: int,
    comp_score: float,
    all_aligned: bool,
    tot_pl_norm: float,
    peak_pl_norm: float,
    n_tot: int,
    spread_atr: float,
) -> np.ndarray:
    """Egységes strukturális biztonsági maszk (szimulátor + élő kereskedés azonos!)."""
    mask = np.ones(STRAT_ACT_DIM, dtype=np.float64)
    if spread_atr > 0.60:
        mask[1:] = 0.0
    elif (n_tot > 0) or (sig_dir != 0 and all_aligned and abs(comp_score) >= 0.45):
        # Nyitott pozícióval irányít, tiszta összehangolt áttörésnél nem bújik el STAND_DOWN-ba;
        # üres mezőn (n_tot == 0) gyenge/zajos terepen viszont szabadon választhat STAND_DOWN-t (Azincourt elkerülése)!
        mask[0] = 0.0
    if n_tot == 0:
        mask[4] = 0.0  # HARVEST_KEEP_CTR csak nyitott pozíciónál
    if sig_dir == 0 and n_tot == 0:
        mask[2] = 0.0
        mask[3] = 0.0
    if tot_pl_norm < 0.40 and peak_pl_norm < 1.00:
        mask[4] = 0.0  # Ne arasson veszteséges/nullás kört HARVEST_KEEP_CTR-ként
    if mask.sum() <= 0:
        mask[0] = 1.0
    return mask


def build_strategic_obs(
    mkt23: np.ndarray,
    sig_dir: int,
    n_buy: int,
    n_sell: int,
    tot_pl_norm: float,
    peak_pl_norm: float,
    counter_pend_cnt: int,
) -> np.ndarray:
    """Egységes 29-dim stratégiai állapotvektor Meta-NN számára (szimulátor + élő kereskedés azonos!)."""
    obs = np.zeros(STRAT_OBS_DIM, dtype=np.float32)
    obs[:23] = np.clip(mkt23[:23], -5.0, 5.0).astype(np.float32)
    if sig_dir > 0:
        n_tr, n_ctr = float(n_buy), float(n_sell)
    elif sig_dir < 0:
        n_tr, n_ctr = float(n_sell), float(n_buy)
    else:
        n_tr, n_ctr = float(max(n_buy, n_sell)), float(min(n_buy, n_sell))
    obs[23] = min(2.0, n_tr / 4.0)
    obs[24] = min(2.0, n_ctr / 4.0)
    obs[25] = float(np.clip((n_buy - n_sell) / 4.0, -2.0, 2.0))
    obs[26] = math.tanh(float(tot_pl_norm) / 6.0)
    obs[27] = math.tanh(float(peak_pl_norm) / 6.0)
    obs[28] = min(1.5, float(counter_pend_cnt) / 2.0)
    return obs


class StrategicMetaBrain:
    """
    Zártkörűen tanuló Stratégiai Meta-NN (Playbook Parancsnok az MCTS számára).
    Kosár-epizódok lezárásakor valós tőke + elszalasztott trend hullám alapján PPO/KL frissítést végez.
    """

    def __init__(
        self,
        symbol: str = "XAUUSD",
        model_path: str = "/data/LGBM_copilot/models/meta_strategic_xauusd.pt",
        replay_path: str = "/data/LGBM_copilot/state/meta_strategic_replay_xauusd.npz",
    ):
        self.symbol = symbol.upper()
        self.model_path = model_path
        self.replay_path = replay_path
        self.device = torch.device("cpu")
        self.net = StrategicTacticNet().to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=2.5e-4, weight_decay=1e-5)
        self.loaded = False

        self.cur_obs: List[np.ndarray] = []
        self.cur_acts: List[int] = []
        self.cur_logps: List[float] = []
        self.cur_vals: List[float] = []
        self.cur_rews: List[float] = []

        self.rep_obs = np.zeros((0, STRAT_OBS_DIM), dtype=np.float32)
        self.rep_acts = np.zeros((0,), dtype=np.int64)
        self.rep_logps = np.zeros((0,), dtype=np.float32)
        self.rep_rets = np.zeros((0,), dtype=np.float32)
        self.rep_advs = np.zeros((0,), dtype=np.float32)

        self.live_updates = 0
        self.rollbacks = 0
        self.last_kl = 0.0
        self.last_ep_reward = 0.0
        self.last_playbook: Dict[str, Any] = {
            "playbook_id": 1,
            "playbook": "RANGE_SCALP_TRAP",
            "probs": [0.0, 1.0, 0.0, 0.0, 0.0],
            "target_lots": 1.0,
            "trap_target": 1.0,
            "same_pend_target": 1.0,
            "sens_dist_mult": 1.0,
            "trail_patience": 0.5,
            "value": 0.0,
        }
        self._load()

    def _load(self):
        if os.path.exists(self.model_path):
            try:
                ck = torch.load(self.model_path, map_location="cpu", weights_only=False)
                sd = ck.get("model_state", ck) if isinstance(ck, dict) else ck
                self.net.load_state_dict(sd)
                self.net.eval()
                if isinstance(ck, dict):
                    self.live_updates = int(ck.get("live_updates", 0))
                    self.rollbacks = int(ck.get("rollbacks", 0))
                self.loaded = True
            except Exception:
                self.loaded = False
        if os.path.exists(self.replay_path):
            try:
                d = np.load(self.replay_path)
                self.rep_obs = d["obs"].astype(np.float32)
                self.rep_acts = d["acts"].astype(np.int64)
                self.rep_logps = d["logps"].astype(np.float32)
                self.rep_rets = d["rets"].astype(np.float32)
                self.rep_advs = d["advs"].astype(np.float32)
            except Exception:
                pass

    def save(self):
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        torch.save(
            {
                "model_state": self.net.state_dict(),
                "live_updates": int(self.live_updates),
                "rollbacks": int(self.rollbacks),
                "symbol": self.symbol,
                "ts": time.time(),
            },
            self.model_path,
        )
        os.makedirs(os.path.dirname(self.replay_path), exist_ok=True)
        np.savez_compressed(
            self.replay_path,
            obs=self.rep_obs[-8192:],
            acts=self.rep_acts[-8192:],
            logps=self.rep_logps[-8192:],
            rets=self.rep_rets[-8192:],
            advs=self.rep_advs[-8192:],
        )

    @torch.no_grad()
    def decide(
        self,
        obs29: np.ndarray,
        sig_dir: int,
        comp_score: float,
        all_aligned: bool,
        tot_pl_norm: float,
        peak_pl_norm: float,
        n_tot: int,
        spread_atr: float,
        record_step: bool = True,
        step_reward: float = 0.0,
    ) -> Dict[str, Any]:
        """<0.5 ms Meta-NN Playbook döntés az MCTS stratégiai irányításához."""
        t0 = time.perf_counter()
        x = torch.from_numpy(obs29.astype(np.float32)).unsqueeze(0)
        logits, params, val = self.net(x)
        lg = logits[0].cpu().numpy().astype(np.float64)

        # Egységes strukturális biztonsági maszk
        mask = build_strategic_mask(
            sig_dir=sig_dir,
            comp_score=comp_score,
            all_aligned=all_aligned,
            tot_pl_norm=tot_pl_norm,
            peak_pl_norm=peak_pl_norm,
            n_tot=n_tot,
            spread_atr=spread_atr,
        )
        masked_lg = np.where(mask > 0, lg, -1e9)
        ex = np.exp(masked_lg - np.max(masked_lg))
        probs = ex / np.maximum(1e-12, ex.sum())

        if self.loaded:
            pb_id = int(np.argmax(probs))
        else:
            # Hidegindítás előtt (tanítás előtt) biztonságos kauzális fallback
            if spread_atr > 0.65:
                pb_id = 0
            elif n_tot > 0 and peak_pl_norm >= 3.20 and tot_pl_norm <= peak_pl_norm * 0.65:
                pb_id = 4
            elif all_aligned or (sig_dir != 0 and abs(comp_score) >= 0.30):
                pb_id = 3
            elif sig_dir != 0:
                pb_id = 2
            else:
                pb_id = 1

        tl_val = float(params[0, 0].item())
        trap_val = float(params[0, 1].item())
        same_p_val = float(params[0, 2].item())
        sens_val = float(params[0, 3].item())
        pat_val = float(params[0, 4].item())
        v_val = float(val[0].item())
        logp_val = float(math.log(max(1e-8, float(probs[pb_id]))))

        if record_step:
            if len(self.cur_rews) > 0:
                self.cur_rews[-1] += float(step_reward)
            self.cur_obs.append(obs29.astype(np.float32).copy())
            self.cur_acts.append(pb_id)
            self.cur_logps.append(logp_val)
            self.cur_vals.append(v_val)
            self.cur_rews.append(0.0)
            if len(self.cur_obs) > 256:
                self.cur_obs = self.cur_obs[-256:]
                self.cur_acts = self.cur_acts[-256:]
                self.cur_logps = self.cur_logps[-256:]
                self.cur_vals = self.cur_vals[-256:]
                self.cur_rews = self.cur_rews[-256:]

        out = {
            "playbook_id": pb_id,
            "playbook": PLAYBOOK_NAMES[pb_id],
            "probs": [round(float(p), 4) for p in probs],
            "target_lots": round(tl_val, 2),
            "trap_target": int(round(trap_val)),
            "same_pend_target": int(round(same_p_val)),
            "sens_dist_mult": round(sens_val, 3),
            "trail_patience": round(pat_val, 3),
            "value": round(v_val, 3),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
        self.last_playbook = out
        return out

    def learn_from_episode(
        self,
        realized_pnl_norm: float,
        max_dd_norm: float = 0.0,
        missed_wave_norm: float = 0.0,
        source: str = "BASKET",
    ) -> Dict[str, Any]:
        """Valós tőke + DD + elszalasztott hullám alapú GAE+PPO frissítés (KL rollback védelemmel)."""
        if len(self.cur_obs) < 2:
            self.cur_obs.clear()
            self.cur_acts.clear()
            self.cur_logps.clear()
            self.cur_vals.clear()
            self.cur_rews.clear()
            return {"updated": False}

        ep_rew = float(realized_pnl_norm) - 0.35 * max(0.0, float(max_dd_norm)) - 0.28 * max(0.0, float(missed_wave_norm))
        self.last_ep_reward = round(ep_rew, 3)
        self.cur_rews[-1] += ep_rew

        T = len(self.cur_obs)
        gamma, lam = 0.96, 0.92
        advs = np.zeros(T, dtype=np.float32)
        rets = np.zeros(T, dtype=np.float32)
        gae = 0.0
        next_v = 0.0
        for t in range(T - 1, -1, -1):
            delta = float(self.cur_rews[t]) + gamma * next_v - float(self.cur_vals[t])
            gae = delta + gamma * lam * gae
            advs[t] = gae
            rets[t] = gae + float(self.cur_vals[t])
            next_v = float(self.cur_vals[t])

        ep_obs = np.array(self.cur_obs, dtype=np.float32)
        ep_acts = np.array(self.cur_acts, dtype=np.int64)
        ep_lps = np.array(self.cur_logps, dtype=np.float32)

        self.cur_obs.clear()
        self.cur_acts.clear()
        self.cur_logps.clear()
        self.cur_vals.clear()
        self.cur_rews.clear()

        if len(self.rep_obs) == 0:
            self.rep_obs, self.rep_acts, self.rep_logps, self.rep_rets, self.rep_advs = ep_obs, ep_acts, ep_lps, rets, advs
        else:
            self.rep_obs = np.concatenate([self.rep_obs, ep_obs], axis=0)[-8192:]
            self.rep_acts = np.concatenate([self.rep_acts, ep_acts], axis=0)[-8192:]
            self.rep_logps = np.concatenate([self.rep_logps, ep_lps], axis=0)[-8192:]
            self.rep_rets = np.concatenate([self.rep_rets, rets], axis=0)[-8192:]
            self.rep_advs = np.concatenate([self.rep_advs, advs], axis=0)[-8192:]

        if len(self.rep_obs) < 24:
            return {"updated": False, "replay": int(len(self.rep_obs)), "ep_rew": round(ep_rew, 3)}

        n_b = min(192, len(self.rep_obs))
        idx = np.random.choice(len(self.rep_obs), size=n_b, replace=False)
        xb = torch.from_numpy(self.rep_obs[idx])
        ab = torch.from_numpy(self.rep_acts[idx])
        olp = torch.from_numpy(self.rep_logps[idx])
        rb = torch.from_numpy(self.rep_rets[idx])
        advb = torch.from_numpy(self.rep_advs[idx])
        advb = (advb - advb.mean()) / (advb.std() + 1e-6)

        snap = {k: v.clone() for k, v in self.net.state_dict().items()}
        self.net.train()
        kl_val = 0.0
        for _ in range(3):
            lg, _, val = self.net(xb)
            dist = torch.distributions.Categorical(logits=lg)
            nlp = dist.log_prob(ab)
            ratio = torch.exp(torch.clamp(nlp - olp, -4.0, 4.0))
            surr1 = ratio * advb
            surr2 = torch.clamp(ratio, 0.82, 1.18) * advb
            p_loss = -torch.min(surr1, surr2).mean()
            v_loss = 0.5 * F.mse_loss(val, rb)
            ent = dist.entropy().mean()
            loss = p_loss + 0.35 * v_loss - 0.02 * ent
            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
            self.opt.step()
            with torch.no_grad():
                kl_val = float((olp - nlp).mean().abs().item())
        self.net.eval()

        if kl_val > 0.08 or not math.isfinite(kl_val):
            self.net.load_state_dict(snap)
            self.rollbacks += 1
            return {"updated": False, "rollback": True, "kl": round(kl_val, 4)}

        self.live_updates += 1
        self.loaded = True
        self.last_kl = round(kl_val, 4)
        self.save()
        return {
            "updated": True,
            "live_updates": self.live_updates,
            "replay": int(len(self.rep_obs)),
            "kl": self.last_kl,
            "ep_rew": round(ep_rew, 3),
            "source": source,
        }

    def apply_human_feedback(self, reward: float) -> Dict[str, Any]:
        """Azonnali KL-védett PPO tanítás a panelen küldött emberi 👍 +1 / 👎 -1 visszajelzésből."""
        n_cur = len(self.cur_obs)
        if n_cur == 0:
            return {"updated": False, "reason": "no_recent_obs"}
        k = min(8, n_cur)
        obs_sub = np.array(self.cur_obs[-k:], dtype=np.float32)
        act_sub = np.array(self.cur_acts[-k:], dtype=np.int64)
        lp_sub = np.array(self.cur_logps[-k:], dtype=np.float32)
        val_sub = np.array(self.cur_vals[-k:], dtype=np.float32)
        adv_sub = np.full(k, float(reward) * 2.0, dtype=np.float32)
        ret_sub = (val_sub + adv_sub).astype(np.float32)

        if len(self.rep_obs) == 0:
            self.rep_obs, self.rep_acts, self.rep_logps, self.rep_rets, self.rep_advs = (
                obs_sub,
                act_sub,
                lp_sub,
                ret_sub,
                adv_sub,
            )
        else:
            self.rep_obs = np.concatenate([self.rep_obs, obs_sub], axis=0)[-8192:]
            self.rep_acts = np.concatenate([self.rep_acts, act_sub], axis=0)[-8192:]
            self.rep_logps = np.concatenate([self.rep_logps, lp_sub], axis=0)[-8192:]
            self.rep_rets = np.concatenate([self.rep_rets, ret_sub], axis=0)[-8192:]
            self.rep_advs = np.concatenate([self.rep_advs, adv_sub], axis=0)[-8192:]

        if len(self.rep_obs) < 8:
            return {"updated": False, "queued": True, "replay": int(len(self.rep_obs))}

        n_b = min(128, len(self.rep_obs))
        idx = np.random.choice(len(self.rep_obs), size=n_b, replace=False)
        # Friss emberi szupervíziós minta biztos beemelése a batch-be
        idx = np.unique(np.concatenate([idx, np.arange(max(0, len(self.rep_obs) - k), len(self.rep_obs))]))
        xb = torch.from_numpy(self.rep_obs[idx])
        ab = torch.from_numpy(self.rep_acts[idx])
        olp = torch.from_numpy(self.rep_logps[idx])
        rb = torch.from_numpy(self.rep_rets[idx])
        advb = torch.from_numpy(self.rep_advs[idx])
        advb = (advb - advb.mean()) / (advb.std() + 1e-6)

        snap = {k_n: v_t.clone() for k_n, v_t in self.net.state_dict().items()}
        self.net.eval()
        with torch.no_grad():
            ref_lg, _, _ = self.net(xb)
            ref_dist = torch.distributions.Categorical(logits=ref_lg)
            olp_cur = ref_dist.log_prob(ab)
        self.net.train()
        kl_val = 0.0
        for _ in range(2):
            lg, _, val = self.net(xb)
            dist = torch.distributions.Categorical(logits=lg)
            nlp = dist.log_prob(ab)
            ratio = torch.exp(torch.clamp(nlp - olp_cur, -4.0, 4.0))
            surr1 = ratio * advb
            surr2 = torch.clamp(ratio, 0.85, 1.15) * advb
            p_loss = -torch.min(surr1, surr2).mean()
            v_loss = 0.5 * F.mse_loss(val, rb)
            ent = dist.entropy().mean()
            loss = p_loss + 0.35 * v_loss - 0.02 * ent
            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
            self.opt.step()
            with torch.no_grad():
                kl_val = float(torch.distributions.kl_divergence(ref_dist, dist).mean().item())
        self.net.eval()

        if kl_val > 0.08 or not math.isfinite(kl_val):
            self.net.load_state_dict(snap)
            self.rollbacks += 1
            return {"updated": False, "rollback": True, "kl": round(kl_val, 4)}

        self.live_updates += 1
        self.loaded = True
        self.last_kl = round(kl_val, 4)
        self.last_ep_reward = round(float(reward) * 2.0, 3)
        self.save()
        return {
            "updated": True,
            "live_updates": int(self.live_updates),
            "replay": int(len(self.rep_obs)),
            "kl": self.last_kl,
            "source": "HUMAN_REWARD" if reward > 0 else "HUMAN_PUNISH",
        }
