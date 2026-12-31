#!/usr/bin/env python3
"""
btc_fortress_profiles.py
========================
Lab M 3-Rétegű Erőd profilok (élő demo kipróbáláshoz, emberi felügyelettel):
  - normal       : Alap BTC Parancsnok (100% változatlan)
  - rl_b_tqc     : RL_B_SANDGRAIN_TQC (GPU-n tanított, CPU-n <1ms futó TQC)
  - sandgrain    : B_SANDGRAIN_FORTRESS (Lab M Optuna #1 valós tick 3-rétegű erőd)
  - hybrid_poker : C_HYBRID_FORTRESS (kauzális router: SANDGRAIN ↔ POKER)
  - poker        : A_POKER_FORTRESS (tiszta Pókermester: 7 gyűrű, tágabb pajzs)
  - pokermaster_v2 : Lab N Villámkezű Pókermester v2 (24d/7d TQC + MC Tanács + dinamikus tét)
  - pokermaster_v3 : Lab O Zseton-Tudatos Pókermester v3 (150M tick Kézolvasó + 32d/7d + BANK_CHIPS)
  - pokermaster_v5 : Lab W Pókermester v5 (2-Lapos 30s+60s Kézolvasó + Profi Kilépő Sniper)

Alapszabály:
  - Kézi (pilóta) pozíció szent: ez a modul csak távolság/geometria/ragadós-pullback
    és hátvéd pajzs ajánlást ad, kézi jegyet soha nem zár le.
  - A 3 modell éles demo összehasonlításra készült (önálló vak vizsga: NO_GO).
"""
from __future__ import annotations

import math
import os
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

VALID_FORTRESS_PROFILES: Tuple[str, ...] = (
    "normal",
    "rl_b_tqc",
    "sandgrain",
    "hybrid_poker",
    "poker",
    "pokermaster_v2",
    "pokermaster_v3",
    "pokermaster_v5",
)

FORTRESS_PROFILE_LABELS: Dict[str, str] = {
    "normal": "⚪ Normál (Alap Parancsnok)",
    "rl_b_tqc": "🧠 1: GPU-TQC Homokszem (#1)",
    "sandgrain": "🏜️ 2: Homokszem Erőd (Sticky-PB)",
    "hybrid_poker": "⚔️ 3: Hibrid + Póker Erőd (Router)",
    "poker": "🃏 4: Pókermester Erőd (Pure Poker)",
    "pokermaster_v2": "👑 5: Villámkezű Pókermester v2",
    "pokermaster_v3": "🏆 6: Pókermester v3 (Zseton + 150M)",
    "pokermaster_v5": "🎯 7: Pókermester v5 (2-Lapos 30s+60s Sniper)",
}

DEFAULT_RL_B_TQC_PATH = (
    "/data/LGBM_copilot/models/wingman_academy/lab_m2_rl_b_sandgrain_tqc.zip"
)
DEFAULT_POKERMASTER_V2_PATH = (
    "/data/LGBM_copilot/models/wingman_academy/lab_n_pokermaster_v2_tqc.zip"
)
DEFAULT_POKERMASTER_V3_PATH = (
    "/data/LGBM_copilot/models/wingman_academy/lab_o_pokermaster_v3_tqc.zip"
)
DEFAULT_HAND_READER_PKL = (
    "/data/LGBM_copilot/models/wingman_academy/lab_o_hand_reader_ensemble.pkl"
)
DEFAULT_POKERMASTER_V5_PATH = (
    "/data/LGBM_copilot/models/wingman_academy/lab_w_pokermaster_v5_tqc.zip"
)
DEFAULT_READER_30S_PKL = (
    "/data/LGBM_copilot/models/wingman_academy/lab_s_reader_30s.pkl"
)
DEFAULT_READER_60S_PKL = (
    "/data/LGBM_copilot/models/wingman_academy/lab_r_reader_60s.pkl"
)

# Pontos Lab M Stage-1 Optuna paraméterek (lab_m_fortress_report.json)
SANDGRAIN_PARAMS: Dict[str, float] = {
    "pb_base_atr": 0.387,
    "pb_step_atr": 1.144,
    "pb_rings": 3.0,
    "pb_lot_mult": 1.699,
    "rg_buffer_atr": 0.591,
    "gamma_as": 1.369,
    "max_pos": 14.0,
    "min_gap_atr": 0.358,
    "harvest_per_leg": 2.847,
    "trail_pct": 0.381,
    "cut_per_leg": 0.86,
    "pull_on_shock": 3.5,
}

POKER_PARAMS: Dict[str, float] = {
    "pb_base_atr": 0.315,
    "pb_step_atr": 0.532,
    "pb_rings": 7.0,
    "pb_lot_mult": 1.025,
    "rg_buffer_atr": 2.222,
    "gamma_as": 1.416,
    "max_pos": 14.0,
    "min_gap_atr": 0.784,
    "harvest_per_leg": 2.557,
    "trail_pct": 0.467,
    "cut_per_leg": 1.929,
    "pull_on_shock": 3.5,
}

HYBRID_ROUTER_THRESHOLDS: Dict[str, float] = {
    "router_er_thr": 0.12322139615789768,
    "router_vol_thr": 1.2455989861984558,
    "router_dd_thr": -1.888216234676861,
}


def normalize_fortress_profile(profile: Any) -> str:
    p = str(profile or "normal").strip().lower()
    return p if p in VALID_FORTRESS_PROFILES else "normal"


class TqcFortressRunner:
    """Lazy CPU loader for sb3_contrib.TQC checkpoint (zero GPU contention)."""

    def __init__(self, model_path: str = DEFAULT_RL_B_TQC_PATH):
        self.model_path = str(model_path)
        self._model: Any = None
        self._load_attempted: bool = False
        self.loaded: bool = False
        self.error: str = ""

    def _ensure_loaded(self) -> bool:
        if self._load_attempted:
            return self.loaded
        self._load_attempted = True
        if not os.path.exists(self.model_path):
            self.error = f"missing_model:{self.model_path}"
            self.loaded = False
            return False
        try:
            from sb3_contrib import TQC  # Lazy import so normal mode has zero overhead

            self._model = TQC.load(self.model_path, device="cpu")
            self.loaded = True
            self.error = ""
            return True
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.loaded = False
            self._model = None
            return False

    def predict(self, obs12: np.ndarray) -> Tuple[np.ndarray, float, bool]:
        if not self._ensure_loaded():
            return np.zeros(5, dtype=np.float32), 0.0, False
        t0 = time.perf_counter()
        try:
            obs_arr = np.asarray(obs12, dtype=np.float32).reshape(12)
            act, _ = self._model.predict(obs_arr, deterministic=True)
            act_arr = np.clip(np.asarray(act, dtype=np.float32).reshape(-1), -1.0, 1.0)
            if act_arr.shape[0] < 5:
                padded = np.zeros(5, dtype=np.float32)
                padded[: act_arr.shape[0]] = act_arr
                act_arr = padded
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return act_arr[:5], float(lat_ms), True
        except Exception as exc:
            self.error = f"predict:{type(exc).__name__}: {exc}"
            return np.zeros(5, dtype=np.float32), 0.0, False


class PokerMasterV2CouncilRunner:
    """Lazy CPU runner for Lab N Villámkezű Pókermester v2 (24d/7d + <3ms MC Council)."""

    def __init__(self, model_path: str = DEFAULT_POKERMASTER_V2_PATH):
        self.model_path = str(model_path)
        self._model: Any = None
        self._load_attempted: bool = False
        self.loaded: bool = False
        self.error: str = ""
        self._prev_r15s_atr: float = 0.0
        self._prev_er5m: float = 0.30
        self._prev_vol_sh: float = 1.0
        self._prev_fl_pl: float = 0.0
        self._last_intent: float = 0.0
        self._last_entry_lot: float = 0.01
        self._last_pb_lot: float = 0.01
        self._win_rate_ema: float = 0.50
        self._adv_pressure: float = 0.0
        self._eq_peak: float = 0.0
        self._step_counter: int = 0
        self._select_fn: Any = None
        self._decode_fn: Any = None

    def _ensure_loaded(self) -> bool:
        if self._load_attempted:
            return self.loaded
        self._load_attempted = True
        if not os.path.exists(self.model_path):
            self.error = f"missing_model:{self.model_path}"
            self.loaded = False
            return False
        try:
            from sb3_contrib import TQC
            from wingman_academy.lab_n_pokermaster_v2_selfplay import (
                decode_pokermaster_action,
                select_best_poker_play,
                warmup_mc_council,
            )

            warmup_mc_council()
            self._model = TQC.load(self.model_path, device="cpu")
            self._select_fn = select_best_poker_play
            self._decode_fn = decode_pokermaster_action
            self.loaded = True
            self.error = ""
            return True
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.loaded = False
            self._model = None
            return False

    def build_obs24(self, intel: Any, has_rearguard: bool) -> Tuple[np.ndarray, Dict[str, float]]:
        obs12, meta = build_fortress_obs12(intel, has_rearguard)
        sig_d = float(obs12[0])
        smc_d = float(obs12[1])
        er_5m = float(obs12[2])
        vol_sh = meta["vol_shock"]
        r15_atr = float(obs12[5])
        fl = meta["floating_pl"]

        if fl > self._eq_peak:
            self._eq_peak = fl
        cur_dd = max(0.0, self._eq_peak - fl)
        n_pos = int(getattr(intel, "pilot_n", 0) or 0) + int(getattr(intel, "bot_n", 0) or 0)

        hand_strength = sig_d * (0.5 + 0.5 * er_5m) + 0.5 * smc_d
        adv_est = max(0.0, min(3.0, -fl / max(0.15, meta["atr"] * 0.01)))
        self._adv_pressure = 0.70 * self._adv_pressure + 0.30 * adv_est
        inv_heat = (float(n_pos) / 6.0) * vol_sh
        cvar_headroom = max(-2.0, min(2.0, (12.0 - cur_dd) / 12.0))

        d_r15s = r15_atr - self._prev_r15s_atr
        d_er5m = er_5m - self._prev_er5m
        d_vol = vol_sh - self._prev_vol_sh
        d_fl = (fl - self._prev_fl_pl) / 3.0

        obs24 = np.array(
            [
                obs12[0], obs12[1], obs12[2], obs12[3],
                obs12[4], obs12[5], obs12[6], obs12[7],
                obs12[8], obs12[9], obs12[10], obs12[11],
                hand_strength,
                max(-3.0, min(3.0, self._adv_pressure)),
                inv_heat,
                cvar_headroom,
                d_r15s,
                d_er5m,
                d_vol,
                d_fl,
                self._last_intent,
                self._last_entry_lot / 0.05,
                self._last_pb_lot / 0.04,
                self._win_rate_ema,
            ],
            dtype=np.float32,
        )
        obs24 = np.clip(np.nan_to_num(obs24, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0)
        self._prev_r15s_atr = r15_atr
        self._prev_er5m = er_5m
        self._prev_vol_sh = vol_sh
        self._prev_fl_pl = fl
        return obs24, meta

    def decide(self, intel: Any, has_rearguard: bool) -> Tuple[Dict[str, Any], str, float, bool]:
        if not self._ensure_loaded():
            return {}, "FALLBACK", 0.0, False
        t0 = time.perf_counter()
        try:
            obs24, meta = self.build_obs24(intel, has_rearguard)
            self._step_counter += 1
            best_act, tech_name, sc = self._select_fn(
                model=self._model,
                obs24=obs24,
                atr=meta["atr"],
                spr=meta["spread"],
                sig_dir=float(obs24[0]),
                er_5m=meta["er_5m"],
                net_lots=meta["net_lots"],
                tot_pl=meta["floating_pl"],
                vol_shock=meta["vol_shock"],
                seed_val=self._step_counter,
            )
            dec = self._decode_fn(best_act)
            dec["score"] = sc
            self._last_intent = float(dec["intent"])
            self._last_entry_lot = float(dec["entry_lot"])
            self._last_pb_lot = float(dec["pb_lot"])
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return dec, str(tech_name), float(lat_ms), True
        except Exception as exc:
            self.error = f"decide:{type(exc).__name__}: {exc}"
            return {}, "FALLBACK", 0.0, False


class PokerMasterV3CouncilRunner:
    """Lazy CPU runner for Lab O Zseton-Tudatos Pókermester v3 (32d/7d + Hand-Reader + BANK_CHIPS)."""

    def __init__(
        self,
        model_path: str = DEFAULT_POKERMASTER_V3_PATH,
        reader_path: str = DEFAULT_HAND_READER_PKL,
    ):
        self.model_path = str(model_path)
        self.reader_path = str(reader_path)
        self._model: Any = None
        self._reader: Any = None
        self._load_attempted: bool = False
        self.loaded: bool = False
        self.error: str = ""
        self._prev_r15s_atr: float = 0.0
        self._prev_er5m: float = 0.30
        self._prev_vol_sh: float = 1.0
        self._prev_fl_pl: float = 0.0
        self._last_intent: float = 0.0
        self._last_entry_lot: float = 0.01
        self._last_pb_lot: float = 0.01
        self._win_rate_ema: float = 0.50
        self._adv_pressure: float = 0.0
        self._eq_peak_local: float = 0.0
        self._step_counter: int = 0
        self._select_fn: Any = None
        self._decode_fn: Any = None

    def _ensure_loaded(self) -> bool:
        if self._load_attempted:
            return self.loaded
        self._load_attempted = True
        if not os.path.exists(self.model_path):
            self.error = f"missing_model:{self.model_path}"
            return False
        try:
            from pathlib import Path
            from sb3_contrib import TQC
            from wingman_academy.lab_n_pokermaster_v2_selfplay import (
                decode_pokermaster_action,
                warmup_mc_council,
            )
            from wingman_academy.lab_o_pokermaster_v3_workshop import (
                HandReaderEnsemble,
                select_best_poker_play_v3,
            )

            warmup_mc_council()
            self._model = TQC.load(self.model_path, device="cpu")
            if os.path.exists(self.reader_path):
                self._reader = HandReaderEnsemble.load(Path(self.reader_path))
            self._select_fn = select_best_poker_play_v3
            self._decode_fn = decode_pokermaster_action
            self.loaded = True
            self.error = ""
            return True
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.loaded = False
            return False

    def _read_hand_probs(self, intel: Any) -> Tuple[float, float, float, float]:
        # Fast causal proxy mapped from live radar/intel snapshot (matches Hand-Reader range)
        sig_d = float(getattr(intel, "signal_dir", 0.0) or 0.0)
        comp = float(getattr(intel, "composite_score", 0.0) or 0.0)
        align = float(getattr(intel, "alignment_score", 0.0) or 0.0)
        edge = max(-0.85, min(0.85, 0.55 * comp + 0.20 * sig_d * align))
        p_c = max(0.05, min(0.75, 0.35 - 0.25 * abs(edge)))
        rem = max(0.05, 1.0 - p_c)
        p_l = max(0.0, min(1.0, rem * (0.5 + 0.5 * (edge / 0.85))))
        p_s = max(0.0, min(1.0, rem - p_l))
        h_conf = max(p_l, p_s) - p_c
        return float(p_l), float(p_s), float(edge), float(h_conf)

    def decide(
        self,
        intel: Any,
        has_rearguard: bool,
        stack_state: Optional[Dict[str, float]] = None,
    ) -> Tuple[Dict[str, Any], str, float, bool]:
        if not self._ensure_loaded():
            return {}, "FALLBACK", 0.0, False
        t0 = time.perf_counter()
        try:
            obs12, meta = build_fortress_obs12(intel, has_rearguard)
            p_l, p_s, h_edge, h_conf = self._read_hand_probs(intel)
            er_5m = float(obs12[2])
            vol_sh = meta["vol_shock"]
            r15_atr = float(obs12[5])
            fl = meta["floating_pl"]
            basket_peak = float(getattr(intel, "peak_pl", 0.0) or 0.0)
            n_pos = int(getattr(intel, "pilot_n", 0) or 0) + int(getattr(intel, "bot_n", 0) or 0)

            ss = stack_state or {}
            realized_sess = float(ss.get("capital_delta_usd", 0.0) or 0.0)
            eq_now = realized_sess + fl
            if eq_now > self._eq_peak_local:
                self._eq_peak_local = eq_now
            cur_dd = max(0.0, self._eq_peak_local - eq_now)

            hand_strength = h_edge * (0.5 + 0.5 * er_5m) + 0.4 * float(obs12[1])
            adv_est = max(0.0, min(3.0, -fl / max(0.15, meta["atr"] * 0.01)))
            self._adv_pressure = 0.70 * self._adv_pressure + 0.30 * adv_est
            inv_heat = (float(n_pos) / 6.0) * vol_sh
            cvar_headroom = max(-2.0, min(2.0, (10.0 - cur_dd) / 10.0))

            session_stack_norm = max(-5.0, min(5.0, realized_sess / 10.0))
            session_eq_vs_peak = max(-5.0, min(0.0, (eq_now - self._eq_peak_local) / 5.0))
            profit_giveback_ratio = (
                max(0.0, min(2.0, (basket_peak - fl) / max(0.50, basket_peak)))
                if basket_peak >= 0.30
                else 0.0
            )
            stack_stance = 1.0 if (realized_sess > 1.0 and fl > 0.35) else (-1.0 if realized_sess < -3.0 else 0.0)

            obs32 = np.array(
                [
                    obs12[0], obs12[1], obs12[2], obs12[3],
                    obs12[4], obs12[5], obs12[6], obs12[7],
                    obs12[8], obs12[9], obs12[10], obs12[11],
                    hand_strength, max(-3.0, min(3.0, self._adv_pressure)), inv_heat, cvar_headroom,
                    r15_atr - self._prev_r15s_atr, er_5m - self._prev_er5m,
                    vol_sh - self._prev_vol_sh, (fl - self._prev_fl_pl) / 3.0,
                    self._last_intent, self._last_entry_lot / 0.05, self._last_pb_lot / 0.04, self._win_rate_ema,
                    p_l, p_s, h_edge, h_conf,
                    session_stack_norm, session_eq_vs_peak, profit_giveback_ratio, stack_stance,
                ],
                dtype=np.float32,
            )
            obs32 = np.clip(np.nan_to_num(obs32, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0)
            self._prev_r15s_atr = r15_atr
            self._prev_er5m = er_5m
            self._prev_vol_sh = vol_sh
            self._prev_fl_pl = fl

            self._step_counter += 1
            best_act, tech_name = self._select_fn(
                model=self._model,
                obs32=obs32,
                atr=meta["atr"],
                spr=meta["spread"],
                h_edge=h_edge,
                er_5m=er_5m,
                net_lots=meta["net_lots"],
                tot_pl=fl,
                vol_shock=vol_sh,
                seed_val=self._step_counter,
            )
            dec = self._decode_fn(best_act)
            dec["hand_edge"] = round(h_edge, 3)
            dec["gate_thr"] = float(getattr(self._reader, "best_thr", 0.10)) if self._reader is not None else 0.10
            self._last_intent = float(dec["intent"])
            self._last_entry_lot = float(dec["entry_lot"])
            self._last_pb_lot = float(dec["pb_lot"])
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return dec, str(tech_name), float(lat_ms), True
        except Exception as exc:
            self.error = f"decide:{type(exc).__name__}: {exc}"
            return {}, "FALLBACK", 0.0, False


class PokerMasterV5SniperRunner:
    """Lazy CPU runner for Lab W 2-Card Pocket Pair (30s+60s) + Pro-Exit Poker Master v5."""

    def __init__(
        self,
        model_path: str = DEFAULT_POKERMASTER_V5_PATH,
        reader_30s_path: str = DEFAULT_READER_30S_PKL,
        reader_60s_path: str = DEFAULT_READER_60S_PKL,
        thr30: float = 0.22,
        thr60: float = 0.18,
        max_spr: float = 8.50,
        lot_cap: float = 0.01,
    ):
        self.model_path = str(model_path)
        self.reader_30s_path = str(reader_30s_path)
        self.reader_60s_path = str(reader_60s_path)
        self.thr30 = float(thr30)
        self.thr60 = float(thr60)
        self.max_spr = float(max_spr)
        self.lot_cap = float(max(0.01, lot_cap))
        self._model: Any = None
        self._r30: Any = None
        self._r60: Any = None
        self._decode_fn: Any = None
        self._feat_fn: Any = None
        self._load_attempted: bool = False
        self.loaded: bool = False
        self.error: str = ""
        # Causal 1s ring buffer (maxlen=960)
        self._buf_sec: list[int] = []
        self._buf_bl: list[float] = []
        self._buf_al: list[float] = []
        self._buf_bmin: list[float] = []
        self._buf_bmax: list[float] = []
        self._buf_amin: list[float] = []
        self._buf_amax: list[float] = []
        self._last_feat_sec: int = -1
        self._cached_cards: Tuple[float, float, float, float, float, float, float, float] = (
            0.33, 0.33, 0.0, 0.0, 0.0, 0.0, 0.30, 1.0
        )
        self._prev_r15s_atr: float = 0.0
        self._prev_er5m: float = 0.30
        self._prev_vol_sh: float = 1.0
        self._prev_fl_pl: float = 0.0
        self._last_intent: float = 0.0
        self._last_entry_lot: float = 0.01
        self._last_pb_lot: float = 0.01
        self._win_rate_ema: float = 0.50
        self._adv_pressure: float = 0.0
        self._eq_peak_local: float = 0.0
        self._hand_open_ts: float = 0.0

    def _ensure_loaded(self) -> bool:
        if self._load_attempted:
            return self.loaded
        self._load_attempted = True
        if not os.path.exists(self.model_path):
            self.error = f"missing_model:{self.model_path}"
            return False
        try:
            from pathlib import Path
            from sb3_contrib import TQC
            from wingman_academy.lab_o_pokermaster_v3_workshop import (
                compute_causal_micro_features,
            )
            from wingman_academy.lab_v_pokermaster_v4_pro_exit import (
                Reader60sEnsemble,
            )
            from wingman_academy.lab_w_pokermaster_v5_pocket_pair import (
                decode_v5_action,
            )

            self._model = TQC.load(self.model_path, device="cpu")
            if os.path.exists(self.reader_30s_path):
                self._r30 = Reader60sEnsemble.load(Path(self.reader_30s_path))
            if os.path.exists(self.reader_60s_path):
                self._r60 = Reader60sEnsemble.load(Path(self.reader_60s_path))
            self._decode_fn = decode_v5_action
            self._feat_fn = compute_causal_micro_features
            self.loaded = True
            self.error = ""
            return True
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.loaded = False
            return False

    def _update_1s_buffer(self, ts_now: float, bid: float, ask: float) -> int:
        if bid <= 0.0 or ask <= 0.0:
            return len(self._buf_sec)
        sec = int(ts_now)
        if self._buf_sec and self._buf_sec[-1] == sec:
            self._buf_bl[-1] = bid
            self._buf_al[-1] = ask
            if bid < self._buf_bmin[-1]:
                self._buf_bmin[-1] = bid
            if bid > self._buf_bmax[-1]:
                self._buf_bmax[-1] = bid
            if ask < self._buf_amin[-1]:
                self._buf_amin[-1] = ask
            if ask > self._buf_amax[-1]:
                self._buf_amax[-1] = ask
        else:
            self._buf_sec.append(sec)
            self._buf_bl.append(bid)
            self._buf_al.append(ask)
            self._buf_bmin.append(bid)
            self._buf_bmax.append(bid)
            self._buf_amin.append(ask)
            self._buf_amax.append(ask)
            if len(self._buf_sec) > 960:
                del self._buf_sec[0]
                del self._buf_bl[0]
                del self._buf_al[0]
                del self._buf_bmin[0]
                del self._buf_bmax[0]
                del self._buf_amin[0]
                del self._buf_amax[0]
        return len(self._buf_sec)

    def _read_cards(
        self, intel: Any, ts_now: float, obs12: np.ndarray, meta: Dict[str, float]
    ) -> Tuple[float, float, float, float, float, float, float, float, bool]:
        """Returns (p_l60, p_s60, e60, c60, e30, c30, er_5m, vol_sh, used_live_readers)."""
        n_buf = self._update_1s_buffer(
            ts_now,
            float(getattr(intel, "bid", 0.0) or 0.0),
            float(getattr(intel, "ask", 0.0) or 0.0),
        )
        cur_sec = self._buf_sec[-1] if self._buf_sec else -1
        if n_buf >= 65 and self._r30 is not None and self._r60 is not None and self._feat_fn is not None:
            if cur_sec != self._last_feat_sec:
                self._last_feat_sec = cur_sec
                feats, _atr = self._feat_fn(
                    np.asarray(self._buf_bl, dtype=np.float64),
                    np.asarray(self._buf_al, dtype=np.float64),
                    np.asarray(self._buf_bmin, dtype=np.float64),
                    np.asarray(self._buf_bmax, dtype=np.float64),
                    np.asarray(self._buf_amin, dtype=np.float64),
                    np.asarray(self._buf_amax, dtype=np.float64),
                    stride=max(1, n_buf - 1),
                )
                x_last = feats[-1:]
                p30 = self._r30.predict_proba(x_last)[0]
                p60 = self._r60.predict_proba(x_last)[0]
                e30 = float(p30[2] - p30[0])
                c30 = float(max(p30[2], p30[0]) - p30[1])
                p_s60, p_c60, p_l60 = float(p60[0]), float(p60[1]), float(p60[2])
                e60 = float(p_l60 - p_s60)
                c60 = float(max(p_l60, p_s60) - p_c60)
                er_5m = float(x_last[0, 14])
                vol_sh = float(max(0.3, min(5.0, x_last[0, 20])))
                self._cached_cards = (p_l60, p_s60, e60, c60, e30, c30, er_5m, vol_sh)
            return (*self._cached_cards, True)

        # Warmup / single-tick fallback proxy from intel
        sig_d = float(getattr(intel, "signal_dir", 0.0) or 0.0)
        comp = float(getattr(intel, "composite_score", 0.0) or 0.0)
        align = float(getattr(intel, "alignment_score", 0.0) or 0.0)
        e60 = max(-0.85, min(0.85, 0.55 * comp + 0.20 * sig_d * align))
        e30 = max(-0.85, min(0.85, 0.65 * comp + 0.25 * sig_d * align))
        p_c = max(0.05, min(0.75, 0.35 - 0.25 * abs(e60)))
        rem = max(0.05, 1.0 - p_c)
        p_l60 = max(0.0, min(1.0, rem * (0.5 + 0.5 * (e60 / 0.85))))
        p_s60 = max(0.0, min(1.0, rem - p_l60))
        c60 = max(p_l60, p_s60) - p_c
        c30 = abs(e30)
        return p_l60, p_s60, e60, c60, e30, c30, float(obs12[2]), float(meta["vol_shock"]), False

    def decide(
        self,
        intel: Any,
        has_rearguard: bool,
        stack_state: Optional[Dict[str, float]] = None,
    ) -> Tuple[Dict[str, Any], str, float, bool]:
        if not self._ensure_loaded():
            return {}, "FALLBACK", 0.0, False
        t0 = time.perf_counter()
        try:
            obs12, meta = build_fortress_obs12(intel, has_rearguard)
            ts_now = float(getattr(intel, "ts", 0.0) or time.time())
            p_l60, p_s60, e60, c60, e30, c30, er_5m, vol_sh, used_readers = self._read_cards(
                intel, ts_now, obs12, meta
            )
            bot_n = int(getattr(intel, "bot_n", 0) or 0)
            pilot_n = int(getattr(intel, "pilot_n", 0) or 0)
            n_pos = pilot_n + bot_n
            if bot_n > 0 and self._hand_open_ts <= 0.0:
                self._hand_open_ts = ts_now
            elif bot_n == 0:
                self._hand_open_ts = 0.0

            r15_atr = float(obs12[5])
            fl = meta["floating_pl"]
            net = meta["net_lots"]
            basket_peak = float(getattr(intel, "peak_pl", 0.0) or 0.0)
            ss = stack_state or {}
            realized_sess = float(ss.get("capital_delta_usd", 0.0) or 0.0)
            eq_now = realized_sess + fl
            if eq_now > self._eq_peak_local:
                self._eq_peak_local = eq_now
            cur_dd = max(0.0, self._eq_peak_local - eq_now)

            hand_strength = 0.5 * (e60 + e30) * (0.5 + 0.5 * er_5m) + 0.3 * float(obs12[1])
            adv_est = max(0.0, min(3.0, -fl / max(0.15, meta["atr"] * 0.01)))
            self._adv_pressure = 0.70 * self._adv_pressure + 0.30 * adv_est
            inv_heat = (float(n_pos) / 3.0) * vol_sh
            cvar_headroom = max(-2.0, min(2.0, (10.0 - cur_dd) / 10.0))
            session_stack_norm = max(-5.0, min(5.0, realized_sess / 10.0))
            session_eq_vs_peak = max(-5.0, min(0.0, (eq_now - self._eq_peak_local) / 5.0))
            profit_giveback_ratio = (
                max(0.0, min(2.0, (basket_peak - fl) / max(0.50, basket_peak)))
                if basket_peak >= 0.30
                else 0.0
            )
            stack_stance = 1.0 if (realized_sess > 1.0 and fl > 0.35) else (-1.0 if realized_sess < -3.0 else 0.0)
            net_sign = 1.0 if net > 1e-6 else (-1.0 if net < -1e-6 else 0.0)
            pos_age_norm = min(3.0, max(0.0, ts_now - self._hand_open_ts) / 180.0) if bot_n > 0 else 0.0
            momentum_align = 0.5 * (e60 + e30) * net_sign * (0.5 + 0.5 * er_5m)

            obs36 = np.array(
                [
                    obs12[0], obs12[1], er_5m, vol_sh - 1.0,
                    obs12[4], r15_atr, obs12[6], net / 0.08,
                    fl / 3.0, basket_peak / 3.0, min(1.0, meta["n_pend"] / 2.0), 1.0 if bot_n > 0 else 0.0,
                    hand_strength, max(-3.0, min(3.0, self._adv_pressure)), inv_heat, cvar_headroom,
                    r15_atr - self._prev_r15s_atr, er_5m - self._prev_er5m,
                    vol_sh - self._prev_vol_sh, (fl - self._prev_fl_pl) / 3.0,
                    self._last_intent, self._last_entry_lot / 0.04, self._last_pb_lot / 0.04, self._win_rate_ema,
                    p_l60, p_s60, e60, c60,
                    session_stack_norm, session_eq_vs_peak, profit_giveback_ratio, stack_stance,
                    pos_age_norm, momentum_align, e30, c30,
                ],
                dtype=np.float32,
            )
            obs36 = np.clip(np.nan_to_num(obs36, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0)
            self._prev_r15s_atr = r15_atr
            self._prev_er5m = er_5m
            self._prev_vol_sh = vol_sh
            self._prev_fl_pl = fl

            act, _ = self._model.predict(obs36, deterministic=True)
            dec = self._decode_fn(act)
            play_or_exit = float(dec["play_or_exit"])
            gate_ok = bool(
                meta["spread"] <= self.max_spr
                and abs(e30) >= self.thr30
                and abs(e60) >= self.thr60
                and (e30 * e60 > 0.0)
            )
            attack_dir = 0
            harvest_sig = False
            pb_rings = int(dec["pb_rings"])
            if bot_n == 0:
                if not gate_ok:
                    sub_mode = "WAIT_2CARD"
                    pb_rings = 0
                elif play_or_exit > -0.10:
                    sub_mode = "SNIPER_PLAY"
                    attack_dir = 1 if e60 >= 0.0 else -1
                else:
                    sub_mode = "PREFLOP_PASS"
                    pb_rings = 0
            else:
                if play_or_exit < -0.25:
                    sub_mode = "BANK_OR_FOLD"
                    harvest_sig = True
                elif play_or_exit <= 0.25:
                    sub_mode = "TIGHT_TRAIL"
                else:
                    sub_mode = "RIDE_RUNNER"

            _capped_lot = round(max(0.01, min(self.lot_cap, float(dec["entry_lot"]))), 2)
            out = {
                "intent": play_or_exit,
                "entry_lot": _capped_lot,
                "pb_lot": round(max(0.01, min(self.lot_cap, _capped_lot)), 2),
                "pb_base_atr": float(dec["pb_base_atr"]),
                "pb_step_atr": 0.55,
                "rg_buffer_atr": float(dec["rg_buffer_atr"]),
                "pb_rings": pb_rings,
                "attack_dir": int(attack_dir),
                "harvest_signal": bool(harvest_sig),
                "e30": round(e30, 3),
                "e60": round(e60, 3),
                "used_live_readers": bool(used_readers),
            }
            self._last_intent = play_or_exit
            self._last_entry_lot = float(out["entry_lot"])
            self._last_pb_lot = float(out["pb_lot"])
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return out, sub_mode, float(lat_ms), True
        except Exception as exc:
            self.error = f"decide:{type(exc).__name__}: {exc}"
            return {}, "FALLBACK", 0.0, False


def build_fortress_obs12(intel: Any, has_rearguard: bool) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Exact 12-dim causal float32 observation matching BtcFortressGymEnv._obs().
    """
    vec34 = getattr(intel, "vec34", None)
    v0 = float(vec34[0]) if (vec34 is not None and len(vec34) > 0) else 0.0
    v17 = float(vec34[17]) if (vec34 is not None and len(vec34) > 17) else 0.0

    sig_dir = float(getattr(intel, "signal_dir", 0.0) or 0.0)
    smc_dir = float(getattr(intel, "smc_dir", 0.0) or 0.0)
    mh_eff = float(getattr(intel, "mh_eff_30m", 0.0) or 0.0)
    if mh_eff > 0.0 and math.isfinite(mh_eff):
        er_5m = max(0.0, min(1.0, mh_eff))
    else:
        er_5m = max(0.0, min(1.0, abs(v17) / 2.0))

    raw_vr = float(getattr(intel, "vol_regime_ratio", 1.0) or 1.0)
    if not math.isfinite(raw_vr):
        raw_vr = 1.0
    vol_shock = max(0.3, min(5.0, raw_vr))

    atr = max(12.0, float(getattr(intel, "atr_m1", 12.0) or 12.0))
    spr = max(0.5, float(getattr(intel, "spread", 0.5) or 0.5))
    r_15s = float(getattr(intel, "r_15s", 0.0) or 0.0)
    net_lots = float(getattr(intel, "buy_lots", 0.0) or 0.0) - float(getattr(intel, "sell_lots", 0.0) or 0.0)
    floating_pl = float(getattr(intel, "tot_pl", 0.0) or 0.0)
    basket_peak = float(getattr(intel, "peak_pl", 0.0) or 0.0)
    n_pend = len(getattr(intel, "live_pendings", None) or [])

    raw_obs = np.array(
        [
            sig_dir,
            smc_dir,
            er_5m,
            vol_shock - 1.0,
            v0,
            r_15s / atr,
            spr / atr,
            net_lots / 0.10,
            floating_pl / 3.0,
            basket_peak / 3.0,
            float(n_pend) / 6.0,
            1.0 if has_rearguard else 0.0,
        ],
        dtype=np.float32,
    )
    raw_obs = np.nan_to_num(raw_obs, nan=0.0, posinf=5.0, neginf=-5.0)
    obs12 = np.clip(raw_obs, -5.0, 5.0).astype(np.float32)

    meta = {
        "er_5m": float(er_5m),
        "vol_shock": float(vol_shock),
        "atr": float(atr),
        "spread": float(spr),
        "net_lots": float(net_lots),
        "floating_pl": float(floating_pl),
        "n_pend": float(n_pend),
    }
    return obs12, meta


def _has_non_bait_rearguard(intel: Any) -> bool:
    for o in (getattr(intel, "live_pendings", None) or []):
        ok = str(o.get("order_kind", "")).upper()
        if ok in ("SELL_STOP", "BUY_STOP"):
            return True
    return False


def resolve_fortress_plan(
    profile: Any,
    intel: Any,
    cfg: Any,
    tqc_runner: Optional[TqcFortressRunner] = None,
    pm2_runner: Optional[PokerMasterV2CouncilRunner] = None,
    pm3_runner: Optional[PokerMasterV3CouncilRunner] = None,
    pm5_runner: Optional[PokerMasterV5SniperRunner] = None,
    stack_state: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    prof = normalize_fortress_profile(profile)
    if prof == "normal":
        return {
            "active": False,
            "profile": "normal",
            "sub_mode": "NORMAL",
        }

    has_rg = _has_non_bait_rearguard(intel)
    obs12, meta = build_fortress_obs12(intel, has_rg)
    atr = meta["atr"]
    spr = meta["spread"]
    broker_min_d = max(1.05 * spr, 2.0)

    intent = 0.0
    tqc_harvest_signal = False
    tqc_attack_dir = 0
    tight_mult = 1.0
    latency_ms = 0.0
    model_loaded = False
    model_error = ""
    entry_lot_override = 0.0
    pb_lot_override = 0.0

    if prof == "pokermaster_v5":
        runner_pm5 = pm5_runner if pm5_runner is not None else PokerMasterV5SniperRunner()
        dec, sub_mode, latency_ms, model_loaded = runner_pm5.decide(intel, has_rg, stack_state=stack_state)
        model_error = runner_pm5.error
        if model_loaded and dec:
            intent = float(dec["intent"])
            pb_base_atr = float(dec["pb_base_atr"])
            pb_step_atr = float(dec["pb_step_atr"])
            rg_buffer_atr = float(dec["rg_buffer_atr"])
            pb_rings = int(dec["pb_rings"])
            entry_lot_override = float(dec["entry_lot"])
            pb_lot_override = float(dec["pb_lot"])
            tqc_attack_dir = int(dec["attack_dir"])
            tqc_harvest_signal = bool(dec["harvest_signal"])
        else:
            pb_base_atr = 1.0
            pb_step_atr = 0.55
            rg_buffer_atr = 1.50
            pb_rings = 0
            sub_mode = "FALLBACK"
        tight_mult = 0.70 if sub_mode == "TIGHT_TRAIL" else 1.0
        gamma_as = 0.35
        pb_lot_mult = 1.0
        pull_on_shock = 3.5
        harvest_per_leg = 1.80
        cut_per_leg = 1.15
    elif prof == "pokermaster_v3":
        runner_pm3 = pm3_runner if pm3_runner is not None else PokerMasterV3CouncilRunner()
        dec, tech_name, latency_ms, model_loaded = runner_pm3.decide(intel, has_rg, stack_state=stack_state)
        model_error = runner_pm3.error
        if model_loaded and dec:
            intent = float(dec["intent"])
            pb_base_atr = float(dec["pb_base_atr"])
            pb_step_atr = float(dec["pb_step_atr"])
            rg_buffer_atr = float(dec["rg_buffer_atr"])
            pb_rings = int(dec["pb_rings"])
            entry_lot_override = float(dec["entry_lot"])
            pb_lot_override = float(dec["pb_lot"])
        else:
            pb_base_atr = float(SANDGRAIN_PARAMS["pb_base_atr"])
            pb_step_atr = float(SANDGRAIN_PARAMS["pb_step_atr"])
            rg_buffer_atr = float(SANDGRAIN_PARAMS["rg_buffer_atr"])
            pb_rings = 2
        tight_mult = 0.65 if (0.18 < intent <= 0.48) else 1.0
        gamma_as = 0.65
        pb_lot_mult = 1.0
        pull_on_shock = 3.5
        harvest_per_leg = 0.85
        cut_per_leg = 0.90
        sub_mode = tech_name
        tqc_harvest_signal = bool((tech_name == "BANK_CHIPS") or (-0.48 <= intent < -0.18))
        tqc_attack_dir = 1 if intent > 0.48 else (-1 if intent < -0.48 else 0)
    elif prof == "pokermaster_v2":
        runner_pm2 = pm2_runner if pm2_runner is not None else PokerMasterV2CouncilRunner()
        dec, tech_name, latency_ms, model_loaded = runner_pm2.decide(intel, has_rg)
        model_error = runner_pm2.error
        if model_loaded and dec:
            intent = float(dec["intent"])
            pb_base_atr = float(dec["pb_base_atr"])
            pb_step_atr = float(dec["pb_step_atr"])
            rg_buffer_atr = float(dec["rg_buffer_atr"])
            pb_rings = int(dec["pb_rings"])
            entry_lot_override = float(dec["entry_lot"])
            pb_lot_override = float(dec["pb_lot"])
        else:
            pb_base_atr = float(POKER_PARAMS["pb_base_atr"])
            pb_step_atr = float(POKER_PARAMS["pb_step_atr"])
            rg_buffer_atr = float(POKER_PARAMS["rg_buffer_atr"])
            pb_rings = 3
        tight_mult = 0.65 if (0.18 < intent <= 0.48) else 1.0
        gamma_as = 0.65
        pb_lot_mult = 1.0
        pull_on_shock = 3.5
        harvest_per_leg = 2.2
        cut_per_leg = 1.2
        sub_mode = tech_name
        tqc_harvest_signal = bool(-0.48 <= intent < -0.18)
        tqc_attack_dir = 1 if intent > 0.48 else (-1 if intent < -0.48 else 0)
    elif prof == "rl_b_tqc":
        runner = tqc_runner if tqc_runner is not None else TqcFortressRunner()
        act, latency_ms, model_loaded = runner.predict(obs12)
        model_error = runner.error
        if model_loaded:
            intent = float(act[0])
            pb_base_atr = 0.25 + 0.5 * (float(act[1]) + 1.0) * (2.00 - 0.25)
            pb_step_atr = 0.20 + 0.5 * (float(act[2]) + 1.0) * (1.50 - 0.20)
            rg_buffer_atr = 0.35 + 0.5 * (float(act[3]) + 1.0) * (3.00 - 0.35)
            pb_rings = int(round(0.5 * (float(act[4]) + 1.0) * 6.0))
        else:
            # Safe fallback geometry if checkpoint cannot be loaded
            pb_base_atr = float(SANDGRAIN_PARAMS["pb_base_atr"])
            pb_step_atr = float(SANDGRAIN_PARAMS["pb_step_atr"])
            rg_buffer_atr = float(SANDGRAIN_PARAMS["rg_buffer_atr"])
            pb_rings = int(SANDGRAIN_PARAMS["pb_rings"])
        tight_mult = 0.65 if (0.15 < intent <= 0.45) else 1.0
        gamma_as = 0.50
        pb_lot_mult = 1.0
        pull_on_shock = 3.5
        harvest_per_leg = 2.0
        cut_per_leg = 1.2
        sub_mode = "GPU_TQC"
        tqc_harvest_signal = bool(-0.45 <= intent < -0.15)
        tqc_attack_dir = 1 if intent > 0.45 else (-1 if intent < -0.45 else 0)
    elif prof == "sandgrain":
        params = SANDGRAIN_PARAMS
        pb_base_atr = float(params["pb_base_atr"])
        pb_step_atr = float(params["pb_step_atr"])
        rg_buffer_atr = float(params["rg_buffer_atr"])
        pb_rings = int(round(params["pb_rings"]))
        gamma_as = float(params["gamma_as"])
        pb_lot_mult = float(params["pb_lot_mult"])
        pull_on_shock = float(params["pull_on_shock"])
        harvest_per_leg = float(params["harvest_per_leg"])
        cut_per_leg = float(params["cut_per_leg"])
        sub_mode = "SANDGRAIN"
        model_loaded = True
    elif prof == "poker":
        params = POKER_PARAMS
        pb_base_atr = float(params["pb_base_atr"])
        pb_step_atr = float(params["pb_step_atr"])
        rg_buffer_atr = float(params["rg_buffer_atr"])
        pb_rings = int(round(params["pb_rings"]))
        gamma_as = float(params["gamma_as"])
        pb_lot_mult = float(params["pb_lot_mult"])
        pull_on_shock = float(params["pull_on_shock"])
        harvest_per_leg = float(params["harvest_per_leg"])
        cut_per_leg = float(params["cut_per_leg"])
        sub_mode = "POKER"
        model_loaded = True
    else:  # hybrid_poker
        use_poker = bool(
            meta["er_5m"] < HYBRID_ROUTER_THRESHOLDS["router_er_thr"]
            or meta["vol_shock"] > HYBRID_ROUTER_THRESHOLDS["router_vol_thr"]
            or meta["floating_pl"] < HYBRID_ROUTER_THRESHOLDS["router_dd_thr"]
        )
        params = POKER_PARAMS if use_poker else SANDGRAIN_PARAMS
        pb_base_atr = float(params["pb_base_atr"])
        pb_step_atr = float(params["pb_step_atr"])
        rg_buffer_atr = float(params["rg_buffer_atr"])
        pb_rings = int(round(params["pb_rings"]))
        gamma_as = float(params["gamma_as"])
        pb_lot_mult = float(params["pb_lot_mult"])
        pull_on_shock = float(params["pull_on_shock"])
        harvest_per_leg = float(params["harvest_per_leg"])
        cut_per_leg = float(params["cut_per_leg"])
        sub_mode = "POKER" if use_poker else "SANDGRAIN"
        model_loaded = True

    lot_unit = max(0.01, float(getattr(intel, "lot_unit", 0.01) or 0.01))
    lot_min = max(0.01, float(getattr(cfg, "lot_min", lot_unit) or lot_unit))
    lot_max = max(lot_min, float(getattr(cfg, "lot_max", lot_unit) or lot_unit))
    raw_pb_lot = pb_lot_override if pb_lot_override > 0.0 else (lot_unit * pb_lot_mult)
    pb_lot = round(min(lot_max, max(lot_min, raw_pb_lot)), 2)
    entry_lot = (
        round(min(lot_max, max(lot_min, entry_lot_override)), 2)
        if entry_lot_override > 0.0
        else 0.0
    )

    _cfg_rings = int(getattr(cfg, "pend_rings", 0) or 0)
    if _cfg_rings > 0:
        pb_rings = _cfg_rings
    inv_legs = min(6.0, abs(meta["net_lots"]) / max(lot_min, lot_unit))
    as_skew = min(0.85 * atr, gamma_as * inv_legs * 0.05 * atr)
    _cfg_dist = float(getattr(cfg, "pend_dist_min", 0.0) or 0.0)
    if _cfg_dist > 0.0:
        pb_base_dist = max(broker_min_d, _cfg_dist)
    else:
        pb_base_dist = min(
            max(1.35 * atr, 45.0),
            max(broker_min_d, pb_base_atr * atr + as_skew),
        )
    _cfg_step = float(getattr(cfg, "pend_ring_step", 0.0) or 0.0)
    if _cfg_step > 0.0:
        pb_step_dist = max(max(0.5 * spr, 2.0), _cfg_step)
    else:
        pb_step_dist = min(
            max(0.75 * atr, 22.0),
            max(max(0.5 * spr, 2.0), pb_step_atr * atr),
        )
        # Keep full auto ladder within a realistic max span (~$140 or 3.5*ATR) even if pend_rings=10!
        if pb_rings > 1:
            _max_span = max(3.5 * atr, 140.0) - pb_base_dist
            if _max_span > 0.0 and (pb_rings - 1) * pb_step_dist > _max_span:
                pb_step_dist = max(max(0.5 * spr, 4.0), _max_span / float(pb_rings - 1))
    deepest_pb_dist = (
        pb_base_dist + max(0, pb_rings - 1) * pb_step_dist if pb_rings > 0 else 0.0
    )
    _rg_buf = min(max(1.20 * atr, 40.0), rg_buffer_atr * atr * tight_mult)
    rg_dist = max(
        broker_min_d * 1.5,
        deepest_pb_dist + max(12.0, _rg_buf),
    )

    hmm_shock = bool(getattr(intel, "hmm_shock_against", False))
    extreme_shock = bool(meta["vol_shock"] > pull_on_shock or hmm_shock)

    return {
        "active": True,
        "profile": prof,
        "sub_mode": sub_mode,
        "pb_base_dist": round(float(pb_base_dist), 2),
        "pb_step_dist": round(float(pb_step_dist), 2),
        "deepest_pb_dist": round(float(deepest_pb_dist), 2),
        "rg_dist": round(float(rg_dist), 2),
        "pb_rings": int(pb_rings),
        "pb_lot": float(pb_lot),
        "entry_lot": float(entry_lot),
        "pb_lot_mult": round(float(pb_lot_mult), 3),
        "pb_base_atr": round(float(pb_base_atr), 3),
        "pb_step_atr": round(float(pb_step_atr), 3),
        "rg_buffer_atr": round(float(rg_buffer_atr), 3),
        "gamma_as": round(float(gamma_as), 3),
        "as_skew": round(float(as_skew), 2),
        "sticky_pullback": True,
        "pull_on_shock": round(float(pull_on_shock), 2),
        "vol_shock": round(float(meta["vol_shock"]), 3),
        "er_5m": round(float(meta["er_5m"]), 3),
        "extreme_shock": bool(extreme_shock),
        "intent": round(float(intent), 3),
        "tqc_harvest_signal": bool(tqc_harvest_signal),
        "tqc_attack_dir": int(tqc_attack_dir),
        "harvest_per_leg": round(float(harvest_per_leg), 3),
        "cut_per_leg": round(float(cut_per_leg), 3),
        "latency_ms": round(float(latency_ms), 2),
        "model_loaded": bool(model_loaded),
        "model_error": str(model_error),
    }
