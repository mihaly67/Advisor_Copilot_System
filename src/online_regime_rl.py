#!/usr/bin/env python3
"""
online_regime_rl.py
===================
3-karú Online Contextual Bandit / RL Motor (SGDRegressor .partial_fit) +
IsolationForest Rezsim-Detektor a bróker-algó elleni valós idejű harchoz.

Szabad kéz (3 akció-kar, epsilon-greedy felfedezéssel):
  - Arm 0 (TIGHT_PRESSURE): Szoros 8-18$ prés, gyors +$0.30 profit-lock, ritka elrántás (|v|>11$/s)
  - Arm 1 (BAIT_AND_TRAP):  Vegyes 14-160$ csali-csapda, +$0.38 profit-lock, közepes elrántás (|v|>7.5$/s)
  - Arm 2 (DEEP_SHIELD):    Távoli 40-185$ védelem, gyors elrántás (|v|>4.5$/s), +$0.50 profit-lock

Erős aszimmetrikus jutalmazás & kemény büntetés:
  - Kosár-aratás (TotPL >= cél): +5.0 * profit (nagy jutalom)
  - Egyedi Profit Lock: +2.5 * profit
  - Patthelyzet-büntetés (open_pos >= 8 és TotPL < -3.0 és nincs előrelépés): -0.35 / ciklus
  - Drawdown / veszteséges reset: -2.5 * |ΔEquity| ill. -6.0 kemény büntetés
"""

import os
import time
import math
import pickle
import random
import logging
import warnings
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import SGDClassifier, SGDRegressor
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from nn_policy_gpu import NNPolicyNet

NN_CKPT_PATH = "/data/LGBM_copilot/models/nn_actor_critic_killzone.pt"
NN_CKPT_ADV100 = "/data/LGBM_copilot/models/nn_actor_critic_adv100.pt"
NN_CKPT_ADV0 = "/data/LGBM_copilot/models/nn_actor_critic_adv0.pt"
NN_MODEL_PATHS = {
    "adv100": NN_CKPT_ADV100,
    "adv0": NN_CKPT_ADV0,
    "default": NN_CKPT_PATH,
}

warnings.filterwarnings("ignore")
logger = logging.getLogger("OnlineRegimeRL")

MODEL_PATH = "/data/LGBM_copilot/models/online_algo_policy_v2.pkl"
CSV_PATH = "/data/LGBM_copilot/logs/grid55_analytics.csv"

ARM_CONFIGS = {
    0: {
        "name": "TIGHT_PRESSURE",
        "tp_floor": 2.00,
        "pull_vel": 11.0,
        "inner_min": 18.0,
        "inner_max": 32.0,
    },
    1: {
        "name": "BAIT_AND_TRAP",
        "tp_floor": 2.00,
        "pull_vel": 7.5,
        "inner_min": 32.0,
        "inner_max": 52.0,
    },
    2: {
        "name": "DEEP_SHIELD",
        "tp_floor": 2.00,
        "pull_vel": 4.5,
        "inner_min": 40.0,
        "inner_max": 80.0,
    },
}


def normalize_symbol(symbol: str) -> str:
    s = (symbol or "BTCUSD").upper().strip()
    if "BTC" in s:
        return "BTCUSD"
    if "XAU" in s or "GOLD" in s:
        return "XAUUSD"
    if "US500" in s or "SP500" in s:
        return "US500"
    if "EUR" in s:
        return "EURUSD"
    return s.replace("-Z", "")


def resolve_nn_path(symbol: str, nn_profile: str) -> str:
    sym = normalize_symbol(symbol)
    if sym != "BTCUSD":
        sym_path = f"/data/LGBM_copilot/models/nn_actor_critic_{sym}_{nn_profile}.pt"
        if os.path.exists(sym_path):
            return sym_path
    p = NN_MODEL_PATHS.get(nn_profile, NN_CKPT_ADV100)
    if os.path.exists(p):
        return p
    return NN_CKPT_PATH


class OnlineRegimeAndRL:
    def __init__(self, model_path: str = MODEL_PATH, nn_profile: str = "adv100", killzone_only: bool = True, symbol: str = "BTCUSD", force_btc_model: bool = False):
        self.symbol = normalize_symbol(symbol)
        self.force_btc_model = bool(force_btc_model)
        eff_sym = "BTCUSD" if self.force_btc_model else self.symbol
        self.read_only_ckpt = bool(self.force_btc_model and self.symbol != "BTCUSD")
        if model_path == MODEL_PATH and eff_sym != "BTCUSD":
            self.model_path = f"/data/LGBM_copilot/models/online_algo_policy_v2_{eff_sym}.pkl"
        else:
            self.model_path = model_path
        self.nn_profile = nn_profile
        self.killzone_only = killzone_only
        self.active_nn_path = resolve_nn_path(eff_sym, nn_profile)
        self.scaler = StandardScaler()
        self.scaler_fitted = False

        # 3 különálló Q-érték becslő (SGDRegressor, constant lr a folyamatos koncepció-drift követéshez)
        self.arm_models = {
            a: SGDRegressor(loss="squared_error", learning_rate="constant", eta0=0.015, random_state=42 + a)
            for a in (0, 1, 2)
        }
        self.win_clf = SGDClassifier(loss="log_loss", learning_rate="optimal", random_state=42)
        self.rl_initialized = False
        self.updates_count = 0
        self.epsilon = 0.18  # 18% szabad felfedezés, hogy megtalálja a nyerő taktikát

        # Rezsim-detektor (IsolationForest)
        self.iforest = IsolationForest(contamination=0.12, random_state=42, n_estimators=60)
        self.iforest_fitted = False
        self.recent_state_feats = []
        self.current_regime = 0
        self.spike_until_ts = 0.0

        # Előző ciklus állapota a jutalom/büntetés kiszámításához
        self.prev_features = None
        self.prev_arm = 0
        self.prev_equity = None
        self.prev_nn_x = None
        self.peak_equity = None
        self.stag_steps = 0
        self.flat_stag_steps = 0
        self.last_save_ts = 0.0

        # Valódi PyTorch NN (78,020 paraméteres Actor-Critic) betöltése
        self.nn_model = None
        self.nn_opt = None
        self.nn_mean = None
        self.nn_std = None
        self._load_nn_checkpoint()

        self._load_or_pretrain()

    def set_model_profile(self, nn_profile: str):
        """Copilot panel kapcsoló: 'adv100' (ellenséges algó) vs 'adv0' (tiszta piac)."""
        if nn_profile in NN_MODEL_PATHS:
            self.nn_profile = nn_profile
            eff_sym = "BTCUSD" if getattr(self, "force_btc_model", False) else self.symbol
            self.active_nn_path = resolve_nn_path(eff_sym, nn_profile)
            self.prev_nn_x = None
            self._load_nn_checkpoint()

    def set_force_btc_model(self, force_btc: bool):
        """Váltás BTC <-> natív instrumentum checkpoint között újratöltéssel (read-only BTC kereszttesztnél)."""
        fb = bool(force_btc)
        if fb == getattr(self, "force_btc_model", False):
            return
        self._save()
        self.force_btc_model = fb
        eff_sym = "BTCUSD" if fb else self.symbol
        self.read_only_ckpt = bool(fb and self.symbol != "BTCUSD")
        self.model_path = MODEL_PATH if eff_sym == "BTCUSD" else f"/data/LGBM_copilot/models/online_algo_policy_v2_{eff_sym}.pkl"
        self.active_nn_path = resolve_nn_path(eff_sym, self.nn_profile)
        self.prev_nn_x = None
        self.prev_features = None
        self.prev_equity = None
        self._load_nn_checkpoint()
        self._load_or_pretrain()

    def set_symbol(self, symbol: str):
        """Instrumentum-váltás: betölti az adott instrumentumhoz tartozó NN modellt és online RL állapotot."""
        new_sym = normalize_symbol(symbol)
        if new_sym == self.symbol:
            return
        self._save()
        self.symbol = new_sym
        eff_sym = "BTCUSD" if getattr(self, "force_btc_model", False) else new_sym
        self.read_only_ckpt = bool(getattr(self, "force_btc_model", False) and new_sym != "BTCUSD")
        self.model_path = MODEL_PATH if eff_sym == "BTCUSD" else f"/data/LGBM_copilot/models/online_algo_policy_v2_{eff_sym}.pkl"
        self.active_nn_path = resolve_nn_path(eff_sym, self.nn_profile)
        self.prev_nn_x = None
        self.prev_features = None
        self.prev_equity = None
        self._load_nn_checkpoint()
        self._load_or_pretrain()

    def set_killzone_only(self, killzone_only: bool):
        """Copilot panel kapcsoló: Killzone-only vs No-Killzone (24h)."""
        self.killzone_only = bool(killzone_only)

    def set_executed_arm(self, arm: int):
        """Szinkronizálja a ténylegesen végrehajtott kart (pl. ha Gymnasium PPO felülírta), hogy pontos legyen a jutalom-könyvelés."""
        if int(arm) in self.arm_models:
            self.prev_arm = int(arm)

    def _load_nn_checkpoint(self):
        ckpt_path = getattr(self, "active_nn_path", NN_CKPT_PATH)
        if os.path.exists(ckpt_path):
            try:
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                self.nn_model = NNPolicyNet(in_dim=16, hidden_dim=128, n_actions=3)
                self.nn_model.load_state_dict(ckpt["model_state"])
                self.nn_mean = np.asarray(ckpt["mean"], dtype=np.float32)
                self.nn_std = np.asarray(ckpt["std"], dtype=np.float32)
                self.nn_opt = torch.optim.Adam(self.nn_model.parameters(), lr=5e-4)
                logger.info(
                    f"🧠 [NN ACTOR-CRITIC:{self.nn_profile}] Betöltve ({ckpt.get('n_params', 78020):,} param, "
                    f"method={ckpt.get('rl_method', 'PPO')}): {ckpt_path}"
                )
            except Exception as e:
                logger.warning(f"[NN ACTOR-CRITIC] Betöltési hiba: {e}")

    def _build_nn_input(
        self, open_pos: int, abs_imbalance: int, has_sweep: int, total_pl: float, vel: float, sigma: float
    ) -> torch.Tensor:
        now_dt = datetime.now()
        hhmm = now_dt.hour * 60 + now_dt.minute
        in_kz = 1.0 if ((480 <= hhmm < 660) or (780 <= hhmm < 1020) or (1170 <= hhmm < 1320)) else 0.0
        rad = 2.0 * math.pi * (hhmm / 1440.0)
        raw = np.array(
            [
                vel * 0.2, vel * 0.8, vel * 1.5, vel * 2.0,
                sigma, sigma * 2.5, 1.0 if vel >= 0 else -1.0, 0.0,
                float(has_sweep), 0.0, in_kz, math.sin(rad), math.cos(rad),
                float(open_pos), float(abs_imbalance), float(total_pl),
            ],
            dtype=np.float32,
        )
        norm = np.clip((raw - self.nn_mean) / self.nn_std, -8.0, 8.0)
        return torch.from_numpy(norm).unsqueeze(0)

    def _build_features(
        self,
        open_pos: int,
        abs_imbalance: int,
        pend_total: int,
        has_sweep: int,
        total_pl: float,
        vel: float,
        sigma: float,
        tau_safe: float,
    ) -> np.ndarray:
        return np.array(
            [
                float(open_pos),
                float(abs_imbalance),
                float(pend_total),
                float(has_sweep),
                float(total_pl),
                float(abs(vel)),
                float(sigma),
                float(tau_safe),
            ],
            dtype=np.float64,
        )

    def _load_or_pretrain(self):
        if os.path.exists(self.model_path):
            try:
                with open(self.model_path, "rb") as f:
                    state = pickle.load(f)
                self.scaler = state["scaler"]
                self.scaler_fitted = state["scaler_fitted"]
                self.arm_models = state["arm_models"]
                for a in self.arm_models:
                    self.arm_models[a].learning_rate = "constant"
                    self.arm_models[a].eta0 = 0.015
                self.win_clf = state["win_clf"]
                self.rl_initialized = state["rl_initialized"]
                self.updates_count = state.get("updates_count", 0)
                self.iforest = state.get("iforest", self.iforest)
                self.iforest_fitted = state.get("iforest_fitted", False)
                logger.info(f"🧠 [ONLINE RL v2] 3-karú Bandit betöltve ({self.updates_count} frissítés): {self.model_path}")
                return
            except Exception as e:
                logger.warning(f"[ONLINE RL v2] Betöltési hiba, újratanítás: {e}")

        if not os.path.exists(CSV_PATH):
            return

        try:
            t0 = time.time()
            df = pd.read_csv(CSV_PATH)
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            sub = df[df["timestamp"] >= "2026-11-27 18:01:00"].sort_values("timestamp").copy()
            if len(sub) < 20:
                return

            sub["open_pos"] = sub["buy_count"] + sub["sell_count"]
            sub["abs_imbal"] = (sub["buy_count"] - sub["sell_count"]).abs()
            sub["pend_tot"] = sub["pend_bl"] + sub["pend_sl"] + sub["pend_bs"] + sub["pend_ss"]
            sub["has_sweep"] = (~sub["sweep_zone"].astype(str).str.contains("Nincs", na=False)).astype(int)
            sub["d_bid"] = sub["bid"].diff().fillna(0.0)
            sub["d_eq_next"] = sub["equity"].shift(-1) - sub["equity"]
            sub = sub.dropna(subset=["d_eq_next"]).reset_index(drop=True)

            vel_est = (sub["d_bid"].abs() / 16.0).values
            sig_est = sub["d_bid"].rolling(5, min_periods=1).std().fillna(15.0).values
            tau_est = np.full(len(sub), 0.71)

            X = np.column_stack([
                sub["open_pos"].values,
                sub["abs_imbal"].values,
                sub["pend_tot"].values,
                sub["has_sweep"].values,
                sub["total_pl"].values,
                vel_est,
                sig_est,
                tau_est,
            ])

            # Aszimmetrikus jutalom/büntetés előtanításhoz
            d_eq = sub["d_eq_next"].values
            stalemate_pen = np.where((sub["open_pos"].values >= 8) & (sub["total_pl"].values < -3.0) & (np.abs(d_eq) < 0.08), -0.35, 0.0)
            y_rew = np.where(d_eq > 0, d_eq * 2.0, d_eq * 2.5) + stalemate_pen
            y_rew = np.clip(y_rew, -6.0, 6.0)
            y_win = (y_rew > 0).astype(int)

            self.scaler.fit(X)
            self.scaler_fitted = True
            X_sc = self.scaler.transform(X)

            self.win_clf.partial_fit(X_sc, y_win, classes=np.array([0, 1]))
            # Mindhárom kar alap-inicializálása a historikus mintákkal
            for a in (0, 1, 2):
                self.arm_models[a].partial_fit(X_sc, y_rew)
            self.rl_initialized = True
            self.updates_count = len(X)

            X_anom = np.column_stack([sub["d_bid"].abs().values, vel_est, sig_est])
            self.iforest.fit(X_anom)
            self.iforest_fitted = True
            self._save()
            logger.info(f"🧠 [ONLINE RL v2] 3-karú Bandit előtanítva {time.time()-t0:.2f}s alatt ({len(X)} minta)!")
        except Exception as e:
            logger.warning(f"[ONLINE RL v2] Előtanítási hiba: {e}")

    def _save(self):
        if getattr(self, "read_only_ckpt", False):
            return
        try:
            os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
            with open(self.model_path, "wb") as f:
                pickle.dump(
                    {
                        "scaler": self.scaler,
                        "scaler_fitted": self.scaler_fitted,
                        "arm_models": self.arm_models,
                        "win_clf": self.win_clf,
                        "rl_initialized": self.rl_initialized,
                        "updates_count": self.updates_count,
                        "iforest": self.iforest,
                        "iforest_fitted": self.iforest_fitted,
                    },
                    f,
                )
        except Exception:
            pass

    def step_and_learn(
        self,
        now_ts: float,
        equity: float,
        total_pl: float,
        d_bid: float,
        open_pos: int,
        abs_imbalance: int,
        pend_total: int,
        has_sweep: int,
        vel: float,
        sigma: float,
        tau_safe: float,
        extra_reward: float = 0.0,
        rl_enabled: bool = True,
    ) -> dict:
        feats = self._build_features(
            open_pos, abs_imbalance, pend_total, has_sweep, total_pl, vel, sigma, tau_safe
        )

        # 1. Teljesen körbezárt tőke-alapú jutalmazás (nincs kibúvó!):
        #    - tőke nő (d_eq > +0.015): DICSÉRET negatív és pozitív tartományban egyaránt (+konvex gyorsító)
        #    - tőke csökken (d_eq < -0.015): BÜNTETÉS negatív és pozitív tartományban egyaránt
        #    - egyhelyben toporgás (|d_eq| <= 0.015 vagy pozíció nélkül ül): fokozódó BÜNTETÉS
        #    - zárási extra_reward: pozitív kosár konvex dicséret, negatív zárás kemény büntetés
        realized_reward = 0.0
        if rl_enabled and self.prev_features is not None and self.prev_equity is not None:
            d_eq = float(equity - self.prev_equity)
            if self.peak_equity is None or equity > self.peak_equity:
                self.peak_equity = float(equity)

            if d_eq > 0.015:
                # Tőke növekedés: negatív tartományban gyógyulási dicséret, pozitívban hullám-bónusz!
                self.stag_steps = 0
                self.flat_stag_steps = 0
                if total_pl < -0.05:
                    eq_rew = d_eq * 2.4 + 0.35 * (d_eq ** 1.4)
                else:
                    eq_rew = d_eq * 2.8 + 0.45 * (d_eq ** 1.5)
            elif d_eq < -0.015:
                # Tőke csökkenés: negatív és pozitív tartományban egyaránt büntetés!
                ad = abs(d_eq)
                if total_pl < -0.05:
                    eq_rew = -(ad * 2.8 + 0.35 * (ad ** 1.4))
                else:
                    # Pozitívban tőke csökkenés (profit visszaadása) -> büntetés!
                    eq_rew = -(ad * 2.6 + 0.30 * (ad ** 1.4))
                if open_pos > 0:
                    self.stag_steps += 1
            else:
                # Egyhelyben toporgás (nem nőtt a tőke!)
                if open_pos > 0:
                    self.stag_steps += 1
                    self.flat_stag_steps = 0
                    if total_pl < -0.10:
                        eq_rew = -(0.06 + 0.04 * min(15, self.stag_steps))
                    else:
                        eq_rew = -(0.03 + 0.02 * min(10, self.stag_steps))
                else:
                    self.stag_steps = 0
                    self.flat_stag_steps += 1
                    eq_rew = -(0.025 + 0.015 * min(10, self.flat_stag_steps))

            dd_draw_pen = -0.15 if (open_pos >= 8 and total_pl < -3.0 and abs(d_eq) < 0.08) else 0.0
            realized_reward = float(np.clip(eq_rew + extra_reward + dd_draw_pen, -30.0, 45.0))

            X_prev = self.prev_features.reshape(1, -1)
            self.scaler.partial_fit(X_prev)
            self.scaler_fitted = True
            X_prev_sc = self.scaler.transform(X_prev)

            y_win = np.array([1 if realized_reward > 0 else 0])
            y_rew = np.array([realized_reward])
            self.win_clf.partial_fit(X_prev_sc, y_win, classes=np.array([0, 1]))
            self.arm_models[self.prev_arm].partial_fit(X_prev_sc, y_rew)
            self.rl_initialized = True
            self.updates_count += 1

        # 2. Rezsim-detektálás (IsolationForest)
        anom_vec = np.array([abs(d_bid), abs(vel), sigma], dtype=np.float64)
        self.recent_state_feats.append(anom_vec)
        if len(self.recent_state_feats) > 80:
            self.recent_state_feats.pop(0)

        is_anomaly = False
        if self.iforest_fitted:
            pred = self.iforest.predict(anom_vec.reshape(1, -1))[0]
            if pred == -1 and (abs(d_bid) > 38.0 or abs(vel) > 18.0):
                is_anomaly = True
        elif abs(d_bid) > 45.0 or abs(vel) > 22.0:
            is_anomaly = True

        if is_anomaly:
            self.spike_until_ts = max(self.spike_until_ts, now_ts + 18.0)
        self.current_regime = 1 if now_ts < self.spike_until_ts else 0

        if len(self.recent_state_feats) >= 40 and self.updates_count % 25 == 0:
            try:
                self.iforest.fit(np.array(self.recent_state_feats))
                self.iforest_fitted = True
            except Exception:
                pass

        # 3. Szabad akció-választás (PyTorch NN Actor-Critic + online TD(0) frissítés)
        chosen_arm = 0
        q_vals = {0: 0.0, 1: 0.0, 2: 0.0}
        win_prob = 0.50
        if self.nn_model is not None:
            x_nn = self._build_nn_input(open_pos, abs_imbalance, has_sweep, total_pl, vel, sigma)
            # Valódi online Actor-Critic TD(0) frissítés az előző lépés realizált jutalmából (stabilizált reward clippinggal)
            clipped_rew = float(np.clip(realized_reward, -30.0, 45.0))
            if rl_enabled and self.prev_nn_x is not None and self.nn_opt is not None and self.prev_equity is not None:
                self.nn_model.train()
                with torch.no_grad():
                    _, v_next = self.nn_model(x_nn)
                logits_p, v_prev = self.nn_model(self.prev_nn_x)
                td_target = torch.tensor([clipped_rew], dtype=torch.float32) + 0.95 * v_next.detach()
                advantage = torch.clamp((td_target - v_prev).detach(), -10.0, 10.0)
                log_probs = F.log_softmax(logits_p, dim=-1)
                probs_p = F.softmax(logits_p, dim=-1)
                entropy = -(probs_p * log_probs).sum(dim=-1).mean()
                actor_loss = -(log_probs[0, self.prev_arm] * advantage.squeeze())
                critic_loss = F.mse_loss(v_prev, td_target)
                loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy
                self.nn_opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.nn_model.parameters(), 1.0)
                self.nn_opt.step()

            self.nn_model.eval()
            with torch.no_grad():
                logits, nn_val = self.nn_model(x_nn)
                probs = F.softmax(logits, dim=-1).squeeze(0).numpy()
                nn_arm = int(np.argmax(probs))
                q_vals = {a: float(probs[a] + float(nn_val.item()) * 0.1) for a in (0, 1, 2)}
                win_prob = float(probs[nn_arm])
                chosen_arm = random.choice([0, 1, 2]) if random.random() < self.epsilon else nn_arm
            self.prev_nn_x = x_nn
        elif self.rl_initialized and self.scaler_fitted:
            X_cur_sc = self.scaler.transform(feats.reshape(1, -1))
            win_prob = float(self.win_clf.predict_proba(X_cur_sc)[0, 1])
            q_vals = {a: float(self.arm_models[a].predict(X_cur_sc)[0]) for a in (0, 1, 2)}
            if random.random() < self.epsilon:
                chosen_arm = random.choice([0, 1, 2])
            else:
                chosen_arm = max(q_vals, key=q_vals.get)

        self.prev_features = feats
        self.prev_arm = chosen_arm
        self.prev_equity = equity
        # Sima epsilon-csökkenés (gyors korai felfedezés -> stabil konvergencia)
        self.epsilon = max(0.06, 0.20 * (0.997 ** min(self.updates_count, 600)))

        if now_ts - self.last_save_ts >= 30.0:
            self._save()
            self.last_save_ts = now_ts

        cfg = ARM_CONFIGS[chosen_arm]
        return {
            "regime": self.current_regime,
            "arm": chosen_arm,
            "arm_name": cfg["name"],
            "tp_floor": cfg["tp_floor"],
            "pull_vel": cfg["pull_vel"],
            "inner_min": cfg["inner_min"],
            "inner_max": cfg["inner_max"],
            "win_prob": win_prob,
            "exp_rew": q_vals[chosen_arm],
            "q_vals": q_vals,
            "last_reward": realized_reward,
            "updates": self.updates_count,
        }

    def learn_from_human(
        self,
        open_pos: int,
        abs_imbalance: int,
        pend_total: int,
        has_sweep: int,
        total_pl: float,
        vel: float,
        sigma: float,
        tau_safe: float,
        human_arm: int,
        reason: str = "HUMAN_MT5",
    ):
        """
        SL (Supervised / Imitation Learning) mód:
        A felhasználó külső MT5 beavatkozásából (pending elhelyezés/mozgatás/törlés)
        szakértői mintaként tanul azonnal (.partial_fit).
        """
        feats = self._build_features(
            open_pos, abs_imbalance, pend_total, has_sweep, total_pl, vel, sigma, tau_safe
        ).reshape(1, -1)
        self.scaler.partial_fit(feats)
        self.scaler_fitted = True
        x_sc = self.scaler.transform(feats)
        expert_rew = np.array([2.5])
        for _ in range(3):  # 3x szakértői súlyozás
            self.arm_models[human_arm].partial_fit(x_sc, expert_rew)
            self.win_clf.partial_fit(x_sc, np.array([1]), classes=np.array([0, 1]))
        if self.nn_model is not None and self.nn_opt is not None:
            self.nn_model.train()
            x_nn = self._build_nn_input(open_pos, abs_imbalance, has_sweep, total_pl, vel, sigma)
            tgt_a = torch.tensor([human_arm], dtype=torch.long)
            tgt_v = torch.tensor([2.5], dtype=torch.float32)
            for _ in range(3):
                self.nn_opt.zero_grad()
                logits, val = self.nn_model(x_nn)
                loss = F.cross_entropy(logits, tgt_a) + 0.5 * F.mse_loss(val, tgt_v)
                loss.backward()
                self.nn_opt.step()
            if not getattr(self, "read_only_ckpt", False):
                try:
                    torch.save({
                        "model_state": self.nn_model.state_dict(),
                        "mean": self.nn_mean,
                        "std": self.nn_std,
                        "sl_updates": self.updates_count,
                        "n_params": sum(p.numel() for p in self.nn_model.parameters()),
                    }, self.active_nn_path)
                except Exception:
                    pass
        self.rl_initialized = True
        self.updates_count += 1
        self._save()
        logger.info(
            f"👁️ [SL TANULÁS] Emberi beavatkozás ({reason}) ➔ Arm:{ARM_CONFIGS[human_arm]['name']} "
            f"megerősítve (+2.5 szakértői súly, Updates:{self.updates_count})"
        )
