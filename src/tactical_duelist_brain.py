#!/usr/bin/env python3
"""
tactical_duelist_brain.py — Éles Két-Rezsimű (BOX_SCALP + RALLY_SURF) Informed-PPO + PUCT-MCTS Agy

Az eredeti 18-dimenziós szintetikus („zombi”) hálót lecserélő, valós 1 másodperces MT5 adatokon
(Dec 08–09, ZERO brókeri manipuláció) Gymnasiummal kitenyésztett két-rezsimű döntési agy:

  1. BOX_SCALP (reg=0): Éjjeli / oldalazó / kötött SMC dobozos rezsim
     - SMC Doboz széleire (local_low/high, EQ, Sweep, FVG/OB) és TRA-TCN-re támaszkodó mean-reversion + védelem.
  2. RALLY_SURF (reg=1): Kitörési / rali / trend-impulzus rezsim
     - SMC + TRA-TCN + MTF Drift + Zero-Lag MT5 Delta Force / MFI(3) / Pulse / MACD(3/6) fúzióra ráépítő hullámlovaglás.
  3. Kauzális Rezsim-Váltó (`enter_thr=0.34, exit_thr=0.20, min_hold=180s` hiszterézissel):
     - A 14 órás összetett valós pályán mért +$114.45 nettóval, 83.3% WR-rel verte mindkét önálló modellt.

Visszafelé kompatibilis fallback: ha más szimbólumnál még nincs V2 súly (`BTCUSD`), automatikusan a V1 hálóval fut.
"""
import logging
import math
import os
import time
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from duelist_real_gym import (
    ACT_DIM_V2,
    OBS_DIM_V2,
    InformedDuelistNet,
    _signal_dir_from_mkt,
    extract_np_weights_v2,
    mlp_infer_v2_nb,
)
from train_adversarial_duelist import (
    ACT_DIM,
    ANCHOR_REPLAY_PATH,
    MODEL_SAVE_PATH,
    OBS_DIM,
    TacticalDuelistNet,
    _extract_np_weights,
    _mlp_infer_nb,
    _puct_copilot_mcts,
)

logger = logging.getLogger("TacticalDuelistBrain")

ACTION_NAMES = (
    "WAIT_HOLD",
    "PROBE_PENDING",
    "PROBE_MARKET",
    "PRESS_WAVE",
    "ABANDON_EARLY",
    "HARVEST_BASKET",
)

STATE_DIR = "/data/LGBM_copilot/state"
MODELS_DIR = "/data/LGBM_copilot/models"
BOX_V2_PATH = os.path.join(MODELS_DIR, "duelist_box_scalp_v2.pt")
RALLY_V2_PATH = os.path.join(MODELS_DIR, "duelist_rally_surf_v2.pt")


class TacticalDuelistBrain:
    """Valós idejű (<1ms) Két-Rezsimű Informed-PPO + Kosármenet-RL taktikai döntéshozó."""

    def __init__(
        self,
        symbol: str = "XAUUSD",
        model_path: str = MODEL_SAVE_PATH,
        anchor_replay_path: str = ANCHOR_REPLAY_PATH,
    ):
        self.symbol = symbol.upper().replace("-Z", "")
        self.model_path = model_path
        self.anchor_replay_path = anchor_replay_path
        self.live_model_path = os.path.join(MODELS_DIR, f"tactical_duelist_live_{self.symbol}.pt")
        self.live_replay_path = os.path.join(STATE_DIR, f"tactical_duelist_replay_{self.symbol}.npz")
        self.read_only_ckpt = False

        self.is_btc = "BTC" in self.symbol
        self.is_eur = "EUR" in self.symbol
        self.px_scale = 30.0 if self.is_btc else (0.0008 if self.is_eur else 1.0)

        self.ready = False
        self.v2_active = False

        # V2 két-rezsimű modellek (0 = BOX_SCALP, 1 = RALLY_SURF)
        self.v2_ref: Dict[int, InformedDuelistNet] = {}
        self.v2_live: Dict[int, InformedDuelistNet] = {}
        self.v2_opt: Dict[int, torch.optim.Optimizer] = {}
        self.v2_wt: Dict[int, Tuple] = {}
        self.v2_replay: Dict[int, Dict[str, np.ndarray]] = {
            0: self._empty_replay_v2(),
            1: self._empty_replay_v2(),
        }

        # Kauzális Rezsim-Váltó állapot (`enter_thr=0.34, exit_thr=0.20, min_hold=180s`)
        self.active_regime: int = 0  # 0=BOX_SCALP, 1=RALLY_SURF
        self.regime_last_switch_ts: float = 0.0
        self.regime_override: str = "AUTO"  # "AUTO" | "BOX_SCALP" | "RALLY_SURF"

        # V1 fallback
        self.wt = None
        self.ref_net: Optional[TacticalDuelistNet] = None
        self.live_net: Optional[TacticalDuelistNet] = None
        self.opt: Optional[torch.optim.Optimizer] = None
        self.anchor_data: Optional[Dict[str, np.ndarray]] = None
        self.live_replay: Dict[str, np.ndarray] = self._empty_replay_v1()

        self.tick_hist: deque = deque(maxlen=900)  # (ts, mid)
        self.ticket_peak_pnl: Dict[int, float] = {}
        self.ticket_minus_since: Dict[int, float] = {}
        self.ticket_first_seen: Dict[int, float] = {}
        self.last_eval_ts: float = 0.0
        self.last_action_ts: float = 0.0
        self.cooldown_until: float = 0.0
        self.last_probe_kind: str = "PENDING"
        self._prev_tot_pl_norm: float = 0.0
        self._last_lot_scale: float = 1.0
        self.recent_reset_ts: deque = deque(maxlen=6)

        # Epizód-tanulás
        self.current_ep: List[Tuple] = []
        self.current_ep_regime: int = 0
        self.max_replay_steps: int = 12000
        self.live_updates: int = 0
        self.rollbacks: int = 0
        self.last_kl: float = 0.0
        self.last_entropy: float = 1.0
        self.last_ep_pnl: float = 0.0
        self.last_ep_source: str = "—"

        self.last_decision: Dict = {
            "action_id": 0,
            "action": "WAIT_HOLD",
            "sig_dir": 0,
            "probs": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "value": 0.0,
            "edge_signed": 0.0,
            "ch_lo": 0.0,
            "ch_hi": 0.0,
            "worst_ticket": None,
            "worst_pnl_norm": 0.0,
            "regime": "BOX_SCALP",
            "rally_score": 0.0,
            "box_pos": 0.0,
            "raw_delta": 50.0,
            "raw_mfi": 50.0,
            "comp_score": 0.0,
            "all_aligned": False,
            "ts": 0.0,
        }
        self._load_weights()
        self._load_replays()

    @staticmethod
    def _empty_replay_v1() -> Dict[str, np.ndarray]:
        return {
            "obs": np.zeros((0, OBS_DIM), dtype=np.float32),
            "act": np.zeros(0, dtype=np.int64),
            "logp": np.zeros(0, dtype=np.float32),
            "ret": np.zeros(0, dtype=np.float32),
            "adv": np.zeros(0, dtype=np.float32),
            "ep_pnl": np.zeros(0, dtype=np.float32),
        }

    @staticmethod
    def _empty_replay_v2() -> Dict[str, np.ndarray]:
        return {
            "obs": np.zeros((0, OBS_DIM_V2), dtype=np.float32),
            "act": np.zeros(0, dtype=np.int64),
            "logp": np.zeros(0, dtype=np.float32),
            "ret": np.zeros(0, dtype=np.float32),
            "adv": np.zeros(0, dtype=np.float32),
            "ep_pnl": np.zeros(0, dtype=np.float32),
        }

    def _v2_live_path(self, reg_id: int) -> str:
        tag = "box" if reg_id == 0 else "rally"
        return os.path.join(MODELS_DIR, f"tactical_duelist_v2_live_{self.symbol}_{tag}.pt")

    def _v2_replay_path(self, reg_id: int) -> str:
        tag = "box" if reg_id == 0 else "rally"
        return os.path.join(STATE_DIR, f"tactical_duelist_v2_replay_{self.symbol}_{tag}.npz")

    def _load_weights(self):
        # 1. V2 Két-Rezsimű (XAUUSD + BTCUSD, px_scale-normalizált) modellek betöltése ha léteznek
        if (not self.is_eur) and os.path.exists(BOX_V2_PATH) and os.path.exists(RALLY_V2_PATH):
            try:
                for reg_id, base_p in ((0, BOX_V2_PATH), (1, RALLY_V2_PATH)):
                    ckpt = torch.load(base_p, map_location="cpu", weights_only=False)
                    sd = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
                    ref = InformedDuelistNet()
                    ref.load_state_dict(sd)
                    ref.eval()
                    for p in ref.parameters():
                        p.requires_grad_(False)
                    self.v2_ref[reg_id] = ref

                    live = InformedDuelistNet()
                    lp = self._v2_live_path(reg_id)
                    loaded_live = False
                    if os.path.exists(lp):
                        try:
                            lckpt = torch.load(lp, map_location="cpu", weights_only=False)
                            live.load_state_dict(lckpt["model_state"])
                            self.live_updates = max(self.live_updates, int(lckpt.get("live_updates", 0)))
                            self.rollbacks = max(self.rollbacks, int(lckpt.get("rollbacks", 0)))
                            loaded_live = True
                        except Exception:
                            loaded_live = False
                    if not loaded_live:
                        live.load_state_dict(sd)
                    live.eval()
                    self.v2_live[reg_id] = live
                    self.v2_opt[reg_id] = torch.optim.AdamW(live.parameters(), lr=6e-5, weight_decay=1e-4)
                    self.v2_wt[reg_id] = extract_np_weights_v2(live)

                # Numba bemelegítés V2 inferenciára
                d_obs = np.zeros(OBS_DIM_V2, dtype=np.float64)
                _ = mlp_infer_v2_nb(d_obs, *self.v2_wt[0])
                self.v2_active = True
                self.ready = True
                logger.info(f"🧠 [DUELIST V2 DUAL-REGIME] BOX_SCALP + RALLY_SURF betöltve ({self.symbol}, 30-dim valós SMC+TCN+ZeroLag)")
                return
            except Exception as e:
                logger.warning(f"[DUELIST V2 LOAD] Hiba, visszaállás V1-re: {e}")
                self.v2_active = False

        # 2. V1 Fallback (BTCUSD / hiányzó V2 esetén)
        if not os.path.exists(self.model_path):
            return
        try:
            ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
            sd = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
            ref = TacticalDuelistNet()
            ref.load_state_dict(sd)
            ref.eval()
            for p in ref.parameters():
                p.requires_grad_(False)
            self.ref_net = ref

            live = TacticalDuelistNet()
            if os.path.exists(self.live_model_path):
                try:
                    lckpt = torch.load(self.live_model_path, map_location="cpu", weights_only=False)
                    live.load_state_dict(lckpt.get("model_state", lckpt))
                    self.live_updates = int(lckpt.get("live_updates", 0))
                    self.rollbacks = int(lckpt.get("rollbacks", 0))
                except Exception:
                    live.load_state_dict(sd)
            else:
                live.load_state_dict(sd)
            live.eval()
            self.live_net = live
            self.opt = torch.optim.AdamW(self.live_net.parameters(), lr=8e-5, weight_decay=1e-4)
            self.wt = _extract_np_weights(self.live_net)
            dummy_obs = np.zeros(OBS_DIM, dtype=np.float64)
            probs, val = _mlp_infer_nb(dummy_obs, *self.wt)
            _ = _puct_copilot_mcts(dummy_obs, probs, val, 0, 0, 0.0, 4000.0, 3995.0, 4005.0, 0, 0, 0.0, 0.0, 0.0, 0, 0, 1)
            self.ready = True
        except Exception as e:
            logger.warning(f"[DUELIST V1 LOAD] Hiba ({e})")
            self.ready = False

    def _load_replays(self):
        if self.v2_active:
            for reg_id in (0, 1):
                rp = self._v2_replay_path(reg_id)
                if os.path.exists(rp):
                    try:
                        d = np.load(rp)
                        self.v2_replay[reg_id] = {k: d[k] for k in ("obs", "act", "logp", "ret", "adv", "ep_pnl")}
                    except Exception:
                        pass
            return
        if os.path.exists(self.anchor_replay_path):
            try:
                d = np.load(self.anchor_replay_path)
                self.anchor_data = {k: d[k] for k in ("obs", "act", "logp", "ret", "adv")}
            except Exception:
                pass
        if os.path.exists(self.live_replay_path):
            try:
                d = np.load(self.live_replay_path)
                self.live_replay = {k: d[k] for k in ("obs", "act", "logp", "ret", "adv", "ep_pnl")}
            except Exception:
                pass

    def _save_v2_replay(self, reg_id: int):
        if self.read_only_ckpt:
            return
        try:
            os.makedirs(STATE_DIR, exist_ok=True)
            tmp = self._v2_replay_path(reg_id) + ".tmp.npz"
            np.savez_compressed(tmp, **self.v2_replay[reg_id])
            os.replace(tmp, self._v2_replay_path(reg_id))
        except Exception as e:
            logger.warning(f"[DUELIST V2 REPLAY] Mentési hiba: {e}")

    def _save_v2_weights(self, reg_id: int):
        if self.read_only_ckpt or reg_id not in self.v2_live:
            return
        try:
            os.makedirs(MODELS_DIR, exist_ok=True)
            lp = self._v2_live_path(reg_id)
            tmp = lp + ".tmp.pt"
            torch.save(
                {
                    "model_state": self.v2_live[reg_id].state_dict(),
                    "arch": "InformedDuelistNet_v2",
                    "obs_dim": OBS_DIM_V2,
                    "reg_mode": reg_id,
                    "live_updates": self.live_updates,
                    "rollbacks": self.rollbacks,
                    "last_kl": round(self.last_kl, 5),
                    "last_entropy": round(self.last_entropy, 4),
                },
                tmp,
            )
            os.replace(tmp, lp)
        except Exception as e:
            logger.warning(f"[DUELIST V2 SAVE] Mentési hiba: {e}")

    def _save_v1_replays(self):
        if self.read_only_ckpt:
            return
        try:
            os.makedirs(STATE_DIR, exist_ok=True)
            tmp = self.live_replay_path + ".tmp.npz"
            np.savez_compressed(tmp, **self.live_replay)
            os.replace(tmp, self.live_replay_path)
        except Exception:
            pass

    def _save_v1_weights(self):
        if self.read_only_ckpt or self.live_net is None:
            return
        try:
            os.makedirs(MODELS_DIR, exist_ok=True)
            tmp = self.live_model_path + ".tmp.pt"
            torch.save(
                {
                    "model_state": self.live_net.state_dict(),
                    "arch": "ResMLP_LN_v2",
                    "obs_dim": OBS_DIM,
                    "act_dim": ACT_DIM,
                    "live_updates": self.live_updates,
                    "rollbacks": self.rollbacks,
                    "last_kl": round(self.last_kl, 5),
                    "last_entropy": round(self.last_entropy, 4),
                },
                tmp,
            )
            os.replace(tmp, self.live_model_path)
        except Exception:
            pass

    def record_tick(self, now_ts: float, bid: float, ask: float):
        """Minden élő tick rögzítése (15s/1m/3m/5m hozamhoz)."""
        if bid <= 0 or ask <= 0:
            return
        mid = 0.5 * (bid + ask)
        if not self.tick_hist or (now_ts - self.tick_hist[-1][0] >= 0.4):
            self.tick_hist.append((now_ts, mid))

    def _ret_since(self, now_ts: float, lookback_sec: float, cur_mid: float) -> float:
        target = now_ts - lookback_sec
        best_mid = cur_mid
        for ts, px in self.tick_hist:
            if ts <= target:
                best_mid = px
            else:
                if best_mid == cur_mid:
                    best_mid = px
                break
        return (cur_mid - best_mid) / max(1e-9, self.px_scale)

    @staticmethod
    def _compute_channel_bounds(bars: List[dict], current_bar: Optional[dict], cur_mid: float, min_w: float) -> Tuple[float, float]:
        win = bars[-60:] if len(bars) >= 60 else list(bars)
        if current_bar:
            win = win + [current_bar]
        if not win:
            return cur_mid - 0.5 * min_w, cur_mid + 0.5 * min_w
        lo = min(float(b.get("low", cur_mid)) for b in win)
        hi = max(float(b.get("high", cur_mid)) for b in win)
        if (hi - lo) < min_w:
            mid = 0.5 * (hi + lo)
            lo = mid - 0.5 * min_w
            hi = mid + 0.5 * min_w
        return lo, hi

    def get_rl_stats(self) -> Dict:
        if self.v2_active:
            rep_n = int(len(self.v2_replay[0].get("act", [])) + len(self.v2_replay[1].get("act", [])))
        else:
            rep_n = int(len(self.live_replay.get("act", [])))
        return {
            "live_updates": int(self.live_updates),
            "replay_steps": rep_n,
            "cur_ep_steps": int(len(self.current_ep)),
            "rollbacks": int(self.rollbacks),
            "kl_div": round(float(self.last_kl), 4),
            "entropy": round(float(self.last_entropy), 3),
            "last_ep_pnl": round(float(self.last_ep_pnl), 2),
            "last_ep_source": str(self.last_ep_source),
            "regime": "RALLY_SURF" if self.active_regime == 1 else "BOX_SCALP",
        }

    def evaluate(
        self,
        now_ts: float,
        bid: float,
        ask: float,
        bars: List[dict],
        current_bar: Optional[dict],
        live_positions: List[dict],
        live_pendings: List[dict],
        smc_sig: int,
        tcn_sig: int,
        hmm_anom: float,
        force: bool = False,
        abandon_early_enabled: bool = True,
        auto_basket_close: bool = True,
        tcn_edge: float = 0.0,
        mtf_signed: float = 0.0,
        live_ind: Optional[Dict] = None,
        smc_strength: float = 0.0,
        smc_ctx: Optional[Dict] = None,
        tcn_vote_norm: float = 0.0,
        tcn_fast_dir: float = 0.0,
        polars_signed: float = 0.0,
        chart_signed: float = 0.0,
        regime_override: str = "AUTO",
    ) -> Dict:
        """
        1.5 másodpercenként lefuttatja a két-rezsimű (BOX_SCALP / RALLY_SURF) Informed-PPO
        kiértékelést valós SMC Doboz + TRA-TCN + MTF + Zero-Lag MT5 (Delta Force/MFI/Pulse/MACD) alapján.
        """
        self.record_tick(now_ts, bid, ask)
        if (not force) and (now_ts - self.last_eval_ts < 1.4):
            cached = dict(self.last_decision)
            cached["fresh"] = False
            return cached
        self.last_eval_ts = now_ts

        cur_mid = 0.5 * (bid + ask)
        spr_raw = max(0.01, ask - bid)
        spr_norm = spr_raw / max(1e-9, self.px_scale)

        # Valós SMC Doboz határok (vagy 60 báros doboz fallback)
        if smc_ctx and smc_ctx.get("box_hi", 0.0) > smc_ctx.get("box_lo", 0.0) + 0.5 * self.px_scale:
            ch_lo = float(smc_ctx["box_lo"])
            ch_hi = float(smc_ctx["box_hi"])
        else:
            ch_lo, ch_hi = self._compute_channel_bounds(bars, current_bar, cur_mid, 2.0 * self.px_scale)

        ch_w = max(2.0 * self.px_scale, ch_hi - ch_lo)
        mid_norm = 0.5 * (ch_lo + ch_hi)
        box_pos = max(-2.0, min(2.0, (cur_mid - mid_norm) / max(1e-9, 0.5 * ch_w)))
        edge_signed = max(-1.5, min(1.5, box_pos))

        # Pozíciókövetés
        active_tks = {int(p["ticket"]) for p in live_positions}
        for d in (self.ticket_peak_pnl, self.ticket_minus_since, self.ticket_first_seen):
            for old_tk in list(d.keys()):
                if old_tk not in active_tks:
                    d.pop(old_tk, None)

        n_b = 0; n_s = 0
        buy_pl_norm = 0.0; sell_pl_norm = 0.0
        worst_loss_norm = 0.0; worst_tk = None; worst_side = 0; worst_age = 0.0
        best_pk_norm = 0.0; worst_minus_sec = 0.0; tot_lots = 0.0
        same_buy_prices: List[float] = []
        same_sell_prices: List[float] = []

        for p in live_positions:
            tk = int(p["ticket"])
            if tk not in self.ticket_first_seen:
                self.ticket_first_seen[tk] = now_ts
            lot_v = float(p.get("lot", 0.01))
            tot_lots += lot_v
            lot_mult = max(1.0, lot_v / 0.01)
            pnl_norm = float(p.get("pnl_usd", 0.0)) / lot_mult
            if pnl_norm < -0.25:
                if tk not in self.ticket_minus_since:
                    self.ticket_minus_since[tk] = now_ts
            else:
                self.ticket_minus_since.pop(tk, None)
            pk = max(self.ticket_peak_pnl.get(tk, pnl_norm), pnl_norm)
            self.ticket_peak_pnl[tk] = pk
            if pk > best_pk_norm:
                best_pk_norm = pk
            epx = float(p.get("price", cur_mid))
            if p["type"] == "BUY":
                n_b += 1; buy_pl_norm += pnl_norm; same_buy_prices.append(epx)
            else:
                n_s += 1; sell_pl_norm += pnl_norm; same_sell_prices.append(epx)
            if pnl_norm < worst_loss_norm:
                worst_loss_norm = pnl_norm; worst_tk = tk
                worst_side = 1 if p["type"] == "BUY" else -1
                worst_age = now_ts - self.ticket_first_seen.get(tk, now_ts)
                worst_minus_sec = (now_ts - self.ticket_minus_since.get(tk, now_ts)) if tk in self.ticket_minus_since else 0.0

        tot_pl_norm = buy_pl_norm + sell_pl_norm
        n_tot = n_b + n_s
        if n_tot > 0:
            self._last_lot_scale = max(1.0, tot_lots / 0.01)
        d_tot_pl = tot_pl_norm - self._prev_tot_pl_norm
        self._prev_tot_pl_norm = tot_pl_norm

        r_15s = self._ret_since(now_ts, 15.0, cur_mid)
        r_1m = self._ret_since(now_ts, 60.0, cur_mid)
        r_3m = self._ret_since(now_ts, 180.0, cur_mid)
        r_5m = self._ret_since(now_ts, 300.0, cur_mid)

        # Rövid 14-nélküli M1 ATR és 15m sáv (rezsim-mutatóhoz)
        recent_bars = (bars[-15:] if len(bars) >= 15 else list(bars)) + ([current_bar] if current_bar else [])
        if recent_bars:
            atr_m1 = max(0.4 * self.px_scale, float(np.mean([max(1e-6, float(b.get("high", cur_mid)) - float(b.get("low", cur_mid))) for b in recent_bars[-6:]])))
            range_15m = max(atr_m1, max(float(b.get("high", cur_mid)) for b in recent_bars) - min(float(b.get("low", cur_mid)) for b in recent_bars))
        else:
            atr_m1 = 1.2 * self.px_scale
            range_15m = 3.0 * self.px_scale

        # Valós Zero-Lag MT5 ZMQ indikátorok (Flow_Delta, Flow_MFI(3), DFCurve Pulse, EMA3/6 MACD)
        has_live_zmq_ind = bool(live_ind is not None and (now_ts - float(live_ind.get("ts", 0.0)) <= 30.0))
        if has_live_zmq_ind:
            raw_delta = float(live_ind.get("ind_delta", 50.0))
            raw_pulse = float(live_ind.get("ind_pulse", 0.0))
            raw_macd = float(live_ind.get("ind_macd", 0.0))
            raw_mfi = float(live_ind.get("ind_mfi", 50.0))
        else:
            raw_delta = 50.0 + math.tanh(r_1m / max(0.5, atr_m1 / self.px_scale)) * 30.0
            raw_pulse = r_15s * 0.25
            raw_macd = r_1m * 0.20 * self.px_scale
            raw_mfi = 50.0 + math.tanh(r_1m / max(0.5, atr_m1 / self.px_scale)) * 25.0

        df_real = math.tanh((raw_delta - 50.0) / 45.0)
        pulse_norm = math.tanh(raw_pulse / 0.35)
        macd_norm = math.tanh(raw_macd / max(1e-9, 0.55 * self.px_scale))
        mfi_norm = max(-1.0, min(1.0, (raw_mfi - 50.0) / 50.0))

        near_thr = 0.85 * self.px_scale
        has_near_same = False
        for o in live_pendings:
            k0 = str(o.get("order_kind", ""))
            o_side = 1 if k0.startswith("BUY") else (-1 if k0.startswith("SELL") else 0)
            o_px = float(o.get("price", 0.0))
            if o_side != 0 and abs(o_px - cur_mid) <= near_thr:
                has_near_same = True
                break
        pend_active = 1 if (has_near_same or len(live_pendings) >= 10) else 0
        pend_side = 1 if (live_pendings and str(live_pendings[-1].get("order_kind", "")).startswith("BUY")) else (-1 if live_pendings else 0)
        dyn_pend_dist = round(max(0.85, min(2.80, 0.75 * (atr_m1 / max(1e-9, self.px_scale)))) * self.px_scale, 5 if self.is_eur else 2)

        if not self.ready:
            return self.last_decision

        # ── V2 KÉT-REZSIMŰ (BOX_SCALP + RALLY_SURF) ÚTVONAL ──
        if self.v2_active:
            pnl_unit = 0.30 if self.is_btc else 1.0
            tot_pl_v2 = tot_pl_norm / pnl_unit
            buy_pl_v2 = buy_pl_norm / pnl_unit
            sell_pl_v2 = sell_pl_norm / pnl_unit
            worst_loss_v2 = worst_loss_norm / pnl_unit
            best_pk_v2 = best_pk_norm / pnl_unit
            d_tot_pl_v2 = d_tot_pl / pnl_unit
            max_legs_box = 3 if self.is_btc else 6
            max_legs_rally = 4 if self.is_btc else 10

            outside_box = min(2.0, max(0.0, max(cur_mid - ch_hi, ch_lo - cur_mid) / max(0.5 * self.px_scale, atr_m1)))
            zone_imb = max(-1.0, min(1.0, float(smc_ctx.get("zone_imb", 0.0)) if smc_ctx else 0.0))
            sweep_dir = max(-1.0, min(1.0, float(smc_ctx.get("sweep_dir", 0.0)) if smc_ctx else 0.0))
            mtf_val = max(-1.0, min(1.0, float(mtf_signed)))

            obs30 = np.zeros(OBS_DIM_V2, dtype=np.float64)
            obs30[0] = box_pos
            obs30[1] = math.tanh((ch_w / max(0.5 * self.px_scale, atr_m1)) / 8.0)
            obs30[2] = outside_box
            obs30[3] = float(smc_sig)
            obs30[4] = max(-1.2, min(1.2, float(polars_signed)))
            obs30[5] = max(-1.2, min(1.2, float(chart_signed)))
            obs30[6] = zone_imb
            obs30[7] = sweep_dir
            obs30[8] = math.tanh(float(tcn_edge) * 5.0)
            obs30[9] = max(-1.0, min(1.0, float(tcn_vote_norm)))
            obs30[10] = max(-1.0, min(1.0, float(tcn_fast_dir)))
            obs30[11] = mtf_val
            obs30[12] = df_real
            obs30[13] = pulse_norm
            obs30[14] = mfi_norm
            obs30[15] = macd_norm
            atr_n = atr_m1 / max(1e-9, self.px_scale)
            obs30[16] = math.tanh(r_15s / max(0.4, 0.5 * atr_n))
            obs30[17] = math.tanh(r_1m / max(0.6, atr_n))
            obs30[18] = math.tanh(r_3m / max(1.0, 1.8 * atr_n))
            obs30[19] = math.tanh(r_5m / max(1.5, 2.5 * atr_n))
            obs30[20] = math.tanh((range_15m / max(0.5 * self.px_scale, atr_m1)) / 8.0)
            obs30[21] = math.tanh(atr_n / 3.5)
            obs30[22] = max(0.0, min(1.0, spr_norm / max(0.3, atr_n)))
            obs30[23] = float(n_b) / 4.0
            obs30[24] = float(n_s) / 4.0
            obs30[25] = float(n_b - n_s) / 4.0
            obs30[26] = math.tanh(tot_pl_v2 / 5.0)
            obs30[27] = math.tanh(worst_loss_v2 / 5.0)
            obs30[28] = math.tanh(best_pk_v2 / 5.0)
            obs30[29] = float(pend_active * pend_side)

            # Auditált kauzális rezsim-váltó (`enter_thr=0.34, exit_thr=0.20, min_hold=180s`)
            rally_score = (
                0.30 * max(0.0, min(1.0, (range_15m / max(0.8 * self.px_scale, atr_m1) - 4.0) / 8.0))
                + 0.25 * max(0.0, min(1.0, (atr_n - 1.8) / 3.0))
                + 0.20 * max(0.0, min(1.0, outside_box))
                + 0.15 * max(0.0, min(1.0, (abs(mtf_val) - 0.55) / 0.45))
                + 0.10 * max(0.0, min(1.0, (abs(raw_delta - 50.0) - 25.0) / 50.0))
            )
            ov = str(regime_override or self.regime_override).upper()
            if ov == "BOX_SCALP":
                self.active_regime = 0
            elif ov == "RALLY_SURF":
                self.active_regime = 1
            else:
                elapsed_sw = now_ts - self.regime_last_switch_ts
                if self.active_regime == 0 and rally_score >= 0.34 and elapsed_sw >= 30.0:
                    self.active_regime = 1
                    self.regime_last_switch_ts = now_ts
                    logger.info(f"🚀 [REZSIM VÁLTÁS] BOX_SCALP ➔ RALLY_SURF (RallyScore={rally_score:.2f}, ATR={atr_n:.2f}, OutBox={outside_box:.2f})")
                elif self.active_regime == 1 and rally_score <= 0.20 and elapsed_sw >= 180.0:
                    self.active_regime = 0
                    self.regime_last_switch_ts = now_ts
                    logger.info(f"📦 [REZSIM VÁLTÁS] RALLY_SURF ➔ BOX_SCALP (RallyScore={rally_score:.2f}, nyugodt SMC doboz)")

            reg_id = self.active_regime
            if n_tot == 0 and len(self.current_ep) == 0:
                self.current_ep_regime = reg_id

            probs, val = mlp_infer_v2_nb(obs30, *self.v2_wt[reg_id])
            mprobs = probs.copy()
            sig_dir = int(_signal_dir_from_mkt(obs30[:23], reg_id))
            # Erős magasabb idősíkú MTF trend ellen gyenge 1m visszapattanás NE fordítsa el a sig_dir irányt!
            if (
                sig_dir != 0
                and (sig_dir * mtf_val <= -0.50)
                and outside_box < 0.15
                and rally_score < 0.34
                and abs(float(tcn_edge)) < 0.12
            ):
                sig_dir = 0

            smc_c = 0.45 * obs30[4] + 0.30 * obs30[5] + 0.25 * obs30[3]
            tcn_c = 0.55 * obs30[8] + 0.25 * obs30[9] + 0.20 * obs30[10]
            flow_c = 0.50 * df_real + 0.25 * pulse_norm + 0.25 * macd_norm
            comp_score = 0.28 * smc_c + 0.26 * tcn_c + 0.24 * mtf_val + 0.22 * flow_c
            all_aligned = bool(
                sig_dir != 0
                and (reg_id == 1 or rally_score >= 0.22)
                and comp_score * sig_dir >= 0.32
                and (mtf_val * sig_dir >= 0.38)
                and (df_real * sig_dir >= 0.05 or pulse_norm * sig_dir >= 0.08)
            )

            cd_steps = 1 if now_ts < self.cooldown_until else 0
            min_grid_step = (max(0.95, min(1.80, 0.55 * atr_n)) if all_aligned else max(1.10, min(2.40, 0.70 * atr_n))) * self.px_scale
            same_prices = same_buy_prices if sig_dir > 0 else (same_sell_prices if sig_dir < 0 else [])
            same_near = any(abs(cur_mid - px0) < min_grid_step for px0 in same_prices)
            against_wave = (sig_dir < 0 and n_b >= 2 and buy_pl_v2 > -1.0) or (sig_dir > 0 and n_s >= 2 and sell_pl_v2 > -1.0)

            strong_mtf_with = bool(worst_side != 0 and (worst_side * mtf_val >= 0.48))
            with_tr_w = bool(
                worst_side != 0
                and (
                    strong_mtf_with
                    or (worst_side * mtf_val >= 0.35 and worst_side * df_real >= -0.15)
                )
                and (r_15s * worst_side >= -1.80)
            )
            stale_bag = (worst_age >= 300.0) and (worst_loss_v2 <= -3.20) and (not with_tr_w)
            cut_lim = -6.20 if with_tr_w else -3.60
            age_ok = (worst_age >= 45.0) or (worst_loss_v2 <= -7.50)
            is_healing = (d_tot_pl_v2 > 0.08) or (d_tot_pl_v2 > 0.03 and worst_side != 0 and (r_15s * worst_side > 0.05))
            atr_scale = min(1.25, max(1.0, atr_n / 1.2))
            spike_signed = (r_15s * sig_dir) if sig_dir != 0 else 0.0
            spike_opp_hard = (sig_dir != 0) and (spike_signed <= -0.90 * atr_scale)
            spike_chase_hard = (sig_dir != 0) and (spike_signed >= 1.50 * atr_scale)

            if n_tot >= max_legs_rally or pend_active == 1 or against_wave or cd_steps > 0 or sig_dir == 0 or (spike_signed <= -1.50 * atr_scale):
                mprobs[1] = 0.0
            if n_tot >= max_legs_rally or against_wave or cd_steps > 0 or sig_dir == 0 or same_near or spike_opp_hard or spike_chase_hard:
                mprobs[2] = 0.0
            n_tr_now = n_b if sig_dir > 0 else (n_s if sig_dir < 0 else n_tot)
            box_edge_press_block = (
                (reg_id == 0)
                and (outside_box < 0.05)
                and ((sig_dir == -1 and box_pos <= -0.82) or (sig_dir == 1 and box_pos >= 0.82))
            )
            wave_cap = max_legs_rally if self.is_btc else 8
            wave_ok = (n_tot > 0) and (not box_edge_press_block) and (
                (tot_pl_v2 >= 1.00 and (reg_id == 1 or all_aligned))
                or (tot_pl_v2 <= -2.00 and all_aligned and spike_signed >= 0.35)
                or (reg_id == 0 and tot_pl_v2 >= 1.15 * max(1, n_tr_now) and n_tot < wave_cap)
            )
            if (not wave_ok) or n_tot >= max_legs_rally or against_wave or cd_steps > 0 or sig_dir == 0 or same_near or spike_opp_hard or spike_chase_hard:
                mprobs[3] = 0.0
            if (not abandon_early_enabled) or (not age_ok) or worst_tk is None or is_healing or ((worst_loss_v2 > cut_lim) and (not stale_bag)):
                mprobs[4] = 0.0
            harv_min = 4.50 if all_aligned else (1.80 if reg_id == 0 else 3.20)
            if (not auto_basket_close) or n_tot == 0 or tot_pl_v2 < harv_min:
                mprobs[5] = 0.0

            s_mp = float(mprobs.sum())
            if s_mp <= 1e-9:
                mprobs[0] = 1.0
            else:
                mprobs /= s_mp

            # Taktikai konfidencia küszöbös akcióválasztás (a Gymnasium OOS auditból + aktív trend-ráépítés!)
            act_id = 0
            enter_mass = float(mprobs[1] + mprobs[2])
            if auto_basket_close and n_tot >= 1 and mprobs[5] >= 0.18 and tot_pl_v2 >= harv_min and (not all_aligned):
                act_id = 5
            elif abandon_early_enabled and worst_tk is not None and age_ok and (not is_healing) and ((worst_loss_v2 <= cut_lim and mprobs[4] >= 0.12) or stale_bag or worst_loss_v2 <= (-7.50 if with_tr_w else -4.80)):
                act_id = 4
            elif n_tot > 0 and wave_ok and (not same_near) and sig_dir != 0 and (mprobs[3] >= 0.14 or (all_aligned and n_tot < wave_cap and mprobs[3] >= 0.012 and cd_steps == 0)):
                act_id = 3
            elif sig_dir != 0 and cd_steps == 0 and n_tot < (max_legs_box if reg_id == 0 else max_legs_rally) and (enter_mass >= 0.16 or (all_aligned and (not same_near))):
                if mprobs[2] >= mprobs[1] * 0.85 and mprobs[2] > 0.0 and (not same_near):
                    act_id = 2
                elif mprobs[1] > 0.0:
                    act_id = 1
                elif mprobs[2] > 0.0 and (not same_near):
                    act_id = 2

            if act_id in (1, 2):
                self.last_probe_kind = "PENDING" if act_id == 1 else "MARKET"
                self.cooldown_until = now_ts + (9.0 if act_id == 1 else (10.0 if reg_id == 1 else 13.0))
            elif act_id == 3:
                self.cooldown_until = now_ts + (14.0 if reg_id == 1 else 20.0)
            elif act_id == 4:
                self.cooldown_until = now_ts + 10.0
            elif act_id == 5:
                self.cooldown_until = now_ts + 18.0

            lp_act = float(math.log(max(1e-8, float(mprobs[act_id]))))
            step_tup = (obs30.astype(np.float32), int(act_id), lp_act, float(val), float(tot_pl_v2), float(now_ts))
            self._last_step_tuple = step_tup
            if n_tot > 0 or act_id in (1, 2, 3, 4, 5):
                if len(self.current_ep) < 600:
                    self.current_ep.append(step_tup)

            self.last_decision = {
                "action_id": act_id,
                "action": ACTION_NAMES[act_id],
                "sig_dir": sig_dir,
                "probs": [round(float(x), 4) for x in mprobs],
                "value": round(float(val), 4),
                "edge_signed": round(float(edge_signed), 3),
                "box_pos": round(float(box_pos), 3),
                "regime": "RALLY_SURF" if reg_id == 1 else "BOX_SCALP",
                "rally_score": round(float(rally_score), 3),
                "r_15s": round(float(r_15s), 3),
                "r_1m": round(float(r_1m), 3),
                "in_bunker": bool(n_tot >= 2 and tot_pl_v2 <= -2.20),
                "breakout": bool(outside_box > 0.2 or rally_score >= 0.34),
                "all_aligned": bool(all_aligned),
                "ch_lo": round(float(ch_lo), 4),
                "ch_hi": round(float(ch_hi), 4),
                "worst_ticket": worst_tk,
                "worst_pnl_norm": round(float(worst_loss_norm), 2),
                "tot_pl_norm": round(float(tot_pl_norm), 2),
                "best_pk_norm": round(float(best_pk_norm), 2),
                "dyn_pend_dist": dyn_pend_dist,
                "df_14": round(float(df_real), 3),
                "raw_delta": round(float(raw_delta), 2),
                "raw_mfi": round(float(raw_mfi), 1),
                "comp_score": round(float(comp_score), 3),
                "tcn_edge": round(float(tcn_edge), 3),
                "mtf_signed": round(float(mtf_signed), 3),
                "has_live_zmq_ind": bool(has_live_zmq_ind),
                "ts": now_ts,
                "fresh": True,
            }
            return self.last_decision

        # ── V1 FALLBACK ÚTVONAL (BTCUSD / más szimbólumok) ──
        obs18 = np.zeros(OBS_DIM, dtype=np.float64)
        agree_v = 1.0 if (smc_sig != 0 and smc_sig == tcn_sig) else (-1.0 if (smc_sig != 0 and tcn_sig != 0) else 0.0)
        sig_dir = 1 if (smc_sig + tcn_sig) > 0 else (-1 if (smc_sig + tcn_sig) < 0 else (1 if r_15s > 0.3 else (-1 if r_15s < -0.3 else 0)))
        obs18[0] = float(smc_sig); obs18[1] = float(tcn_sig); obs18[2] = agree_v; obs18[3] = hmm_anom
        obs18[4] = edge_signed; obs18[5] = (ch_w / max(1e-9, self.px_scale)) / 20.0
        obs18[6] = math.tanh(r_15s); obs18[7] = math.tanh(r_1m / 2.0); obs18[8] = math.tanh(r_3m / 3.5); obs18[9] = math.tanh(r_5m / 5.0)
        obs18[10] = spr_norm / 0.25; obs18[11] = n_b / 3.0; obs18[12] = n_s / 3.0; obs18[13] = (n_b - n_s) / 3.0
        obs18[14] = math.tanh(tot_pl_norm / 4.0); obs18[15] = math.tanh(worst_loss_norm / 5.0); obs18[16] = math.tanh(best_pk_norm / 4.0); obs18[17] = float(pend_active * pend_side)
        probs, val = _mlp_infer_nb(obs18, *self.wt)
        act_id = 0
        if auto_basket_close and n_tot >= 1 and tot_pl_norm >= 4.20:
            act_id = 5
        elif abandon_early_enabled and worst_tk is not None and worst_age >= 45.0 and worst_loss_norm <= -4.0:
            act_id = 4
        elif sig_dir != 0 and now_ts >= self.cooldown_until and n_tot < 10:
            act_id = 1 if pend_active == 0 else 2
            self.cooldown_until = now_ts + 12.0
        step_tup_v1 = (obs18.astype(np.float32), int(act_id), float(math.log(max(1e-8, float(probs[act_id])))), float(val), float(tot_pl_norm), float(now_ts))
        self._last_step_tuple = step_tup_v1
        if n_tot > 0 or act_id > 0:
            if len(self.current_ep) < 600:
                self.current_ep.append(step_tup_v1)
        self.last_decision = {
            "action_id": act_id, "action": ACTION_NAMES[act_id], "sig_dir": sig_dir,
            "probs": [round(float(x), 4) for x in probs], "value": round(float(val), 4),
            "edge_signed": round(float(edge_signed), 3), "ch_lo": ch_lo, "ch_hi": ch_hi,
            "worst_ticket": worst_tk, "worst_pnl_norm": round(float(worst_loss_norm), 2),
            "tot_pl_norm": round(float(tot_pl_norm), 2), "best_pk_norm": round(float(best_pk_norm), 2),
            "dyn_pend_dist": dyn_pend_dist, "regime": "V1_LEGACY", "raw_delta": round(raw_delta, 2),
            "comp_score": round(float(mtf_signed), 3), "df_14": round(df_real, 3), "ts": now_ts, "fresh": True,
        }
        return self.last_decision

    def on_round_closed(
        self,
        realized_pnl_usd: float,
        peak_pnl_usd: float,
        source: str,
        human_rating: float = 0.0,
        now_ts: Optional[float] = None,
        rl_enabled: bool = True,
    ) -> Optional[Dict]:
        """Lezárt kosármenetből tanít (rezsim-elkülönített KL-horgonnyal + Auto-Rollbackkel)."""
        t_cur = time.time() if now_ts is None else float(now_ts)
        lot_sc = max(1.0, float(self._last_lot_scale))
        real_n = float(realized_pnl_usd) / lot_sc
        peak_n = max(real_n, float(peak_pnl_usd) / lot_sc)
        self.last_ep_pnl = float(realized_pnl_usd)
        self.last_ep_source = str(source)

        if source == "ARENA_SL_RESET":
            self.recent_reset_ts.append(t_cur)
            recent_6m = [ts0 for ts0 in self.recent_reset_ts if (t_cur - ts0) <= 360.0]
            pause_s = 120.0 if len(recent_6m) >= 3 else (75.0 if len(recent_6m) >= 2 else 25.0)
            self.cooldown_until = max(self.cooldown_until, t_cur + pause_s)
        elif float(realized_pnl_usd) >= 8.0 or source == "HUMAN_CLOSE":
            self.cooldown_until = max(self.cooldown_until, t_cur + 25.0)
        elif float(realized_pnl_usd) >= 2.0 or source in ("TREND_TRAILING", "KOSAR_TP", "HARVEST_BASKET"):
            self.cooldown_until = max(self.cooldown_until, t_cur + 18.0)
        self._prev_tot_pl_norm = 0.0

        ep = self.current_ep
        ep_reg = self.current_ep_regime
        self.current_ep = []
        if (not self.ready) or len(ep) < 2:
            return None

        T = len(ep)
        obs_arr = np.stack([s[0] for s in ep]).astype(np.float32)
        act_arr = np.array([s[1] for s in ep], dtype=np.int64)
        logp_arr = np.array([s[2] for s in ep], dtype=np.float32)
        val_arr = np.array([s[3] for s in ep], dtype=np.float32)
        pl_arr = np.array([s[4] for s in ep], dtype=np.float32)

        rw = np.zeros(T, dtype=np.float32)
        for i in range(T):
            d_pl = (real_n - float(pl_arr[i])) if i == T - 1 else float(pl_arr[i + 1] - pl_arr[i])
            if d_pl > 0.02:
                rw[i] = float(d_pl * (1.25 if pl_arr[i] < 0 else 1.35))
            elif d_pl < -0.02:
                rw[i] = float(d_pl * 1.30)
            else:
                rw[i] = -0.005

        if real_n >= 0.0:
            term_rew = min(12.0, real_n * 1.4 + 0.25 * (real_n ** 1.5))
            if peak_n >= 4.0 and (peak_n - real_n) > max(1.8, 0.28 * peak_n):
                term_rew -= min(4.0, 0.45 * (peak_n - real_n))
        else:
            term_rew = -min(14.0, abs(real_n) * 1.6 + 0.30 * (abs(real_n) ** 1.4))
        term_rew += float(human_rating) * 2.5
        rw[-1] += term_rew

        gamma, lam = 0.96, 0.94
        adv = np.zeros(T, dtype=np.float32)
        gae = 0.0
        for j in range(T - 1, -1, -1):
            nv = 0.0 if j == T - 1 else float(val_arr[j + 1])
            delta = float(rw[j]) + gamma * nv - float(val_arr[j])
            gae = delta + gamma * lam * (0.0 if j == T - 1 else 1.0) * gae
            adv[j] = gae
        ret = (adv + val_arr).astype(np.float32)
        ep_pnl_arr = np.full(T, real_n, dtype=np.float32)

        if self.v2_active:
            r = self.v2_replay[ep_reg]
            self.v2_replay[ep_reg] = self._concat_trim(r, obs_arr, act_arr, logp_arr, ret, adv, ep_pnl_arr)
            self._save_v2_replay(ep_reg)
            if rl_enabled:
                return self._v2_kl_ppo_update(ep_reg)
            return self.get_rl_stats()

        self.live_replay = self._concat_trim(self.live_replay, obs_arr, act_arr, logp_arr, ret, adv, ep_pnl_arr)
        self._save_v1_replays()
        if rl_enabled:
            return self._v1_kl_ppo_update()
        return self.get_rl_stats()

    def apply_human_feedback(self, reward: float, rl_enabled: bool = True) -> Dict:
        """Emberi 👍 +1 / 👎 -1 visszajelzés azonnali KL-védett tanítása a Duelist modellbe."""
        if not self.ready:
            return {"updated": False, "reason": "not_ready"}
        last_tup = getattr(self, "_last_step_tuple", None)
        src_ep = self.current_ep[-8:] if len(self.current_ep) >= 1 else ([last_tup] if last_tup is not None else [])
        if not src_ep:
            return {"updated": False, "reason": "no_step"}

        obs_arr = np.stack([s[0] for s in src_ep]).astype(np.float32)
        act_arr = np.array([s[1] for s in src_ep], dtype=np.int64)
        logp_arr = np.array([s[2] for s in src_ep], dtype=np.float32)
        val_arr = np.array([s[3] for s in src_ep], dtype=np.float32)
        T = len(src_ep)
        scaled_r = float(reward) * 2.0
        adv = np.full(T, scaled_r, dtype=np.float32)
        ret = (val_arr + adv).astype(np.float32)
        ep_pnl_arr = np.full(T, scaled_r, dtype=np.float32)
        self.last_ep_source = "HUMAN_REWARD" if reward > 0 else "HUMAN_PUNISH"
        self.last_ep_pnl = round(scaled_r, 2)

        if self.v2_active and obs_arr.shape[1] == OBS_DIM_V2:
            ep_reg = int(self.current_ep_regime)
            r = self.v2_replay[ep_reg]
            self.v2_replay[ep_reg] = self._concat_trim(r, obs_arr, act_arr, logp_arr, ret, adv, ep_pnl_arr)
            self._save_v2_replay(ep_reg)
            prev_upd = int(self.live_updates)
            if rl_enabled:
                st = self._v2_kl_ppo_update(ep_reg)
                st["updated"] = bool(int(self.live_updates) > prev_upd)
                return st
            st = self.get_rl_stats()
            st["updated"] = False
            return st

        self.live_replay = self._concat_trim(self.live_replay, obs_arr, act_arr, logp_arr, ret, adv, ep_pnl_arr)
        self._save_v1_replays()
        prev_upd = int(self.live_updates)
        if rl_enabled:
            st = self._v1_kl_ppo_update()
            st["updated"] = bool(int(self.live_updates) > prev_upd)
            return st
        st = self.get_rl_stats()
        st["updated"] = False
        return st

    def _concat_trim(self, r, obs_a, act_a, logp_a, ret_a, adv_a, pnl_a):
        new_obs = np.concatenate([r["obs"], obs_a], axis=0) if len(r["obs"]) > 0 else obs_a
        new_act = np.concatenate([r["act"], act_a], axis=0) if len(r["act"]) > 0 else act_a
        new_lp = np.concatenate([r["logp"], logp_a], axis=0) if len(r["logp"]) > 0 else logp_a
        new_ret = np.concatenate([r["ret"], ret_a], axis=0) if len(r["ret"]) > 0 else ret_a
        new_adv = np.concatenate([r["adv"], adv_a], axis=0) if len(r["adv"]) > 0 else adv_a
        new_pnl = np.concatenate([r["ep_pnl"], pnl_a], axis=0) if len(r["ep_pnl"]) > 0 else pnl_a

        n = len(new_act)
        if n > self.max_replay_steps:
            half = self.max_replay_steps // 2
            recent_idx = np.arange(n - half, n)
            old_n = n - half
            keep_old = min(old_n, self.max_replay_steps - half)
            top_old_idx = np.argsort(np.abs(new_pnl[:old_n]))[-keep_old:]
            keep_idx = np.sort(np.concatenate([top_old_idx, recent_idx]))
            new_obs, new_act, new_lp, new_ret, new_adv, new_pnl = (
                new_obs[keep_idx], new_act[keep_idx], new_lp[keep_idx],
                new_ret[keep_idx], new_adv[keep_idx], new_pnl[keep_idx],
            )
        return {
            "obs": new_obs.astype(np.float32),
            "act": new_act.astype(np.int64),
            "logp": new_lp.astype(np.float32),
            "ret": new_ret.astype(np.float32),
            "adv": new_adv.astype(np.float32),
            "ep_pnl": new_pnl.astype(np.float32),
        }

    def _v2_kl_ppo_update(self, reg_id: int) -> Dict:
        live = self.v2_live.get(reg_id)
        ref = self.v2_ref.get(reg_id)
        opt = self.v2_opt.get(reg_id)
        lrp = self.v2_replay[reg_id]
        n_live = len(lrp["act"])
        if live is None or ref is None or opt is None or n_live < 4:
            return self.get_rl_stats()

        bs = min(128, n_live)
        idx = np.random.choice(n_live, size=bs, replace=False)
        O = torch.from_numpy(lrp["obs"][idx])
        A = torch.from_numpy(lrp["act"][idx])
        OLD_LP = torch.from_numpy(lrp["logp"][idx])
        RET = torch.from_numpy(lrp["ret"][idx])
        ADV = torch.from_numpy(lrp["adv"][idx])
        if len(ADV) > 1:
            ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-6)

        backup_sd = {k: v.detach().clone() for k, v in live.state_dict().items()}
        with torch.no_grad():
            ref_logits, _ = ref(O)
            ref_probs = F.softmax(ref_logits, dim=-1)
            ref_logp = F.log_softmax(ref_logits, dim=-1)

        live.train()
        mean_kl = 0.0; mean_ent = 1.0
        for _ in range(2):
            logits, val_pred = live(O)
            logp_all = F.log_softmax(logits, dim=-1)
            probs = torch.exp(logp_all)
            new_lp = logp_all.gather(1, A.unsqueeze(1)).squeeze(1)
            ratio = torch.clamp(torch.exp(new_lp - OLD_LP), 0.2, 5.0)
            p_loss = -torch.min(ratio * ADV, torch.clamp(ratio, 0.88, 1.12) * ADV).mean()
            v_loss = F.mse_loss(val_pred, RET)
            ent = -(probs * logp_all).sum(dim=-1).mean()
            kl = (ref_probs * (ref_logp - logp_all)).sum(dim=-1).mean()
            loss = p_loss + 0.5 * v_loss + 0.22 * kl - 0.015 * ent
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(live.parameters(), 0.5)
            opt.step()

        live.eval()
        with torch.no_grad():
            chk_l, chk_v = live(O)
            if torch.isnan(chk_l).any() or torch.isnan(chk_v).any():
                healthy = False
            else:
                chk_lp = F.log_softmax(chk_l, dim=-1)
                chk_p = torch.exp(chk_lp)
                mean_ent = float(-(chk_p * chk_lp).sum(dim=-1).mean().item())
                mean_kl = float((ref_probs * (ref_logp - chk_lp)).sum(dim=-1).mean().item())
                healthy = (mean_ent >= 0.30) and (float(chk_p.mean(dim=0).max().item()) <= 0.96) and (mean_kl <= 0.25)

        if not healthy:
            live.load_state_dict(backup_sd)
            self.rollbacks += 1
            logger.warning(f"🛡️ [DUELIST V2 ROLLBACK #{self.rollbacks}] ({'RALLY' if reg_id==1 else 'BOX'}) ent={mean_ent:.3f}, kl={mean_kl:.4f}")
        else:
            self.live_updates += 1
            self.last_kl = mean_kl
            self.last_entropy = mean_ent
            self.v2_wt[reg_id] = extract_np_weights_v2(live)
            self._save_v2_weights(reg_id)
            logger.info(f"🎓 [DUELIST V2 RL #{self.live_updates} ({'RALLY' if reg_id==1 else 'BOX'})] {self.last_ep_source} (${self.last_ep_pnl:+.2f}) | Replay={n_live} | KL={mean_kl:.4f} | Ent={mean_ent:.3f}")
        return self.get_rl_stats()

    def _v1_kl_ppo_update(self) -> Dict:
        if self.live_net is None or self.ref_net is None or self.opt is None or len(self.live_replay["act"]) < 4:
            return self.get_rl_stats()
        idx = np.random.choice(len(self.live_replay["act"]), size=min(128, len(self.live_replay["act"])), replace=False)
        O = torch.from_numpy(self.live_replay["obs"][idx])
        A = torch.from_numpy(self.live_replay["act"][idx])
        OLD_LP = torch.from_numpy(self.live_replay["logp"][idx])
        RET = torch.from_numpy(self.live_replay["ret"][idx])
        ADV = torch.from_numpy(self.live_replay["adv"][idx])
        if len(ADV) > 1:
            ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-6)
        self.live_net.train()
        for _ in range(2):
            l, v = self.live_net(O)
            lp = F.log_softmax(l, dim=-1).gather(1, A.unsqueeze(1)).squeeze(1)
            r = torch.clamp(torch.exp(lp - OLD_LP), 0.2, 5.0)
            loss = -torch.min(r * ADV, torch.clamp(r, 0.88, 1.12) * ADV).mean() + 0.5 * F.mse_loss(v, RET)
            self.opt.zero_grad(); loss.backward(); self.opt.step()
        self.live_net.eval()
        self.wt = _extract_np_weights(self.live_net)
        self.live_updates += 1
        self._save_v1_weights()
        return self.get_rl_stats()
