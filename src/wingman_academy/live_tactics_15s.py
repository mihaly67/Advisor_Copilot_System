#!/usr/bin/env python3
"""
live_tactics_15s.py — Live 15-second 4-Column Radar + Deep-L2 Lead-Lag Tactical Controller.

Supports 1-click hot-switching via `/data/LGBM_copilot/state/wingman_tactic_override.json`
between:
  - cfr_grpo_auto : Online 30-min present-tense CFR+ + GPU GRPO adaptive selector (10-20/active hr)
  - early_harvest : 28-40c micro-harvest + early wrong-way cut
  - mcts_exit     : Short-term Student-t(4) MCTS exit every 5s
  - raid_2leg     : 0.01 scout + Pattern A/B 2nd 0.01 leg + basket harvest (risk <= -$1.20)
  - grpo_only     : Pure GPU GRPO neural selector
  - anchor_5m     : Classic slow 5m conservative anchor

Safety invariants:
  - Reads SIGINT_PATH strictly read-only.
  - Opens autonomous entries ONLY in `demo_exam` (or virtual `paper`), NEVER in `demo_wingman`.
  - Never opposes an open manual Pilot position; never touches manual tickets.
  - Max 2 owned legs (`0.02` lot total) in `raid_2leg`.
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy import LOT_SIZE, MODELS_DIR
from wingman_academy.cfr_grpo_models import (
    ACTION_NAMES,
    CFRPlusTactician,
    GRPOTactician,
    OnlinePresentCFRTracker,
    build_4col_15s_features,
    eval_15s_action_1s_nb,
    mcts_short_exit_decision_nb,
    propose_15s_impulse_dir,
)

SIGINT_PATH = Path("/data/LGBM_copilot/state/btc_nsa_sigint_orderbook_fa_lgbm_mcts.json")
OVERRIDE_PATH = Path("/data/LGBM_copilot/state/wingman_tactic_override.json")
BUNDLE_PATH = MODELS_DIR / "cfr_grpo_15s_live_bundle.pkl"

TACTIC_LABELS: Dict[str, str] = {
    "cfr_grpo_auto": "♟️ Élő CFR+GRPO (10–20/ó)",
    "early_harvest": "⚡ 28–40c Korai Eltevés",
    "mcts_exit": "🌳 MCTS Rövid Kilépő",
    "raid_2leg": "⚔️ 2-Lábú Ráépítés",
    "grpo_only": "🧠 Csak GRPO Háló",
    "anchor_5m": "🐢 5p Konzervatív",
}
VALID_TACTICS: Tuple[str, ...] = tuple(TACTIC_LABELS.keys())


def read_tactic_override(default: str = "cfr_grpo_auto") -> str:
    if not OVERRIDE_PATH.exists():
        return default
    try:
        d = json.loads(OVERRIDE_PATH.read_text(encoding="utf-8"))
        t = str(d.get("tactic", default) or default).strip()
        return t if t in VALID_TACTICS else default
    except Exception:
        return default


def write_tactic_override(tactic: str) -> None:
    t = tactic if tactic in VALID_TACTICS else "cfr_grpo_auto"
    OVERRIDE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = OVERRIDE_PATH.with_suffix(f".tmp.{time.time_ns()}")
    tmp.write_text(json.dumps({"tactic": t, "updated_ts": time.time()}, indent=2), encoding="utf-8")
    tmp.replace(OVERRIDE_PATH)


def _sf(d: Dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        v = float(d.get(key, default) or default)
        return v if math.isfinite(v) else default
    except Exception:
        return default


class LiveTacticalController15s:
    """Hot-switchable 15s 4-Column tactical engine with Online Present-Tense 30-min CFR+."""

    def __init__(self, initial_tactic: str = "cfr_grpo_auto", cooldown_sec: float = 35.0) -> None:
        self.active_tactic: str = initial_tactic if initial_tactic in VALID_TACTICS else "cfr_grpo_auto"
        self.cooldown_sec: float = float(cooldown_sec)
        self._last_override_poll: float = 0.0
        self._last_sigint_poll: float = 0.0
        self._last_sig: Dict[str, Any] = {}
        self._last_15s_bucket: int = -1
        self._last_exit_ts: float = 0.0
        self._last_mcts_ts: float = 0.0
        self.eval_count_15s: int = 0
        self.last_impulse: float = 0.0
        self.last_side: int = 0
        self.last_action_id: int = 0
        self.last_action_name: str = "WAIT"
        self.last_reason: str = "Várakozás 15s jelre"
        self.last_probs: List[float] = [0.25, 0.25, 0.25, 0.25]

        # Online 30-min present-tense counterfactual tracker
        self.tracker = OnlinePresentCFRTracker(window_sec=1800.0, decay_half_life_sec=600.0, n_actions=4)
        self._shadow_pending: List[Dict[str, Any]] = []
        self._ring_ts: List[float] = []
        self._ring_bid: List[float] = []
        self._ring_ask: List[float] = []
        self._ring_flow: List[float] = []
        self._ring_rad: List[float] = []
        self._ring_trem: List[float] = []

        # Loaded frozen models (optional graceful fallback if bundle not yet trained)
        self.cfr: Optional[CFRPlusTactician] = None
        self.grpo: Optional[GRPOTactician] = None
        self.p_wait_cfr: float = 0.45
        self.p_wait_grpo: float = 0.45
        self.p_wait_online: float = 0.45
        self.imp_thr: float = 0.08
        self.bundle_loaded: bool = False
        self.try_load_bundle()

    def try_load_bundle(self) -> bool:
        if not BUNDLE_PATH.exists():
            return False
        try:
            with open(BUNDLE_PATH, "rb") as f:
                b = pickle.load(f)
            self.cfr = CFRPlusTactician.from_dict(b["cfr_dict"])
            self.grpo = GRPOTactician.from_state_dict(b["grpo_dict"], device="cpu")
            self.p_wait_cfr = float(b.get("p_wait_cfr", 0.45))
            self.p_wait_grpo = float(b.get("p_wait_grpo", 0.45))
            self.p_wait_online = float(b.get("p_wait_online", 0.45))
            self.imp_thr = float(b.get("imp_thr", 0.08))
            self.bundle_loaded = True
            return True
        except Exception:
            self.bundle_loaded = False
            return False

    def poll_override(self, now_ts: float) -> str:
        if (now_ts - self._last_override_poll) >= 1.5:
            self._last_override_poll = now_ts
            new_t = read_tactic_override(self.active_tactic)
            if new_t != self.active_tactic:
                self.active_tactic = new_t
                self.last_reason = f"Váltva: {TACTIC_LABELS.get(new_t, new_t)}"
        return self.active_tactic

    def _poll_sigint(self, now_ts: float) -> Dict[str, Any]:
        if (now_ts - self._last_sigint_poll) < 0.7:
            return self._last_sig
        self._last_sigint_poll = now_ts
        if not SIGINT_PATH.exists():
            return self._last_sig
        try:
            d = json.loads(SIGINT_PATH.read_text(encoding="utf-8"))
            if isinstance(d, dict) and _sf(d, "futures_mid") > 100.0:
                self._last_sig = d
        except Exception:
            pass
        return self._last_sig

    def _is_l2_fresh(self, sig: Dict[str, Any], now_ts: float) -> bool:
        if not sig:
            return False
        age = now_ts - _sf(sig, "ts", 0.0)
        return (-5.0 <= age <= 12.0) and (_sf(sig, "futures_mid") > 100.0)

    def _compute_l2_flow_and_rad(self, sig: Dict[str, Any], has_l2: bool, rad_ctx: Dict[str, Any]) -> Tuple[float, float]:
        t_sh = 0.5 * (_sf(rad_ctx, "p_tcn_1m", 0.5) + _sf(rad_ctx, "p_tcn_3m", 0.5)) - 0.5
        s_sh = 0.5 * (_sf(rad_ctx, "p_smc_1m", 0.5) + _sf(rad_ctx, "p_smc_3m", 0.5)) - 0.5
        rad_e = float(np.clip(0.55 * math.tanh(t_sh * 10.0) + 0.45 * math.tanh(s_sh * 10.0), -1.0, 1.0))
        if not has_l2:
            return 0.0, rad_e
        flow = float(
            np.clip(
                0.32 * math.tanh(_sf(sig, "fut_ret_15s") / 16.0)
                + 0.24 * math.tanh(_sf(sig, "basis_dev_usd") / 6.0)
                + 0.22 * math.tanh(_sf(sig, "cvd_15s_btc") / 7.0)
                + 0.12 * float(np.clip(_sf(sig, "obi_0_25", _sf(sig, "obi_5")), -1.0, 1.0))
                + 0.10 * float(np.clip(_sf(sig, "deep_book_skew"), -1.0, 1.0)),
                -1.0,
                1.0,
            )
        )
        return flow, rad_e

    def _record_tick_and_settle_shadow(
        self, now_ts: float, bid: float, ask: float, l2_flow: float, rad_e: float, tremor: float
    ) -> None:
        # Append 1s ring sample (cap ~35 min = 2100 samples)
        if (not self._ring_ts) or (now_ts - self._ring_ts[-1] >= 1.0):
            self._ring_ts.append(now_ts)
            self._ring_bid.append(bid)
            self._ring_ask.append(ask)
            self._ring_flow.append(l2_flow)
            self._ring_rad.append(rad_e)
            self._ring_trem.append(tremor)
            if len(self._ring_ts) > 2200:
                del self._ring_ts[:100]
                del self._ring_bid[:100]
                del self._ring_ask[:100]
                del self._ring_flow[:100]
                del self._ring_rad[:100]
                del self._ring_trem[:100]

        # Settle shadow counterfactual entries that are >= 245s old (zero lookahead!)
        if not self._shadow_pending:
            return
        due = [s for s in self._shadow_pending if (now_ts - s["ts"]) >= 245.0]
        if not due:
            return
        self._shadow_pending = [s for s in self._shadow_pending if (now_ts - s["ts"]) < 245.0]
        ts_a = np.array(self._ring_ts, dtype=np.float64)
        b_a = np.array(self._ring_bid, dtype=np.float64)
        a_a = np.array(self._ring_ask, dtype=np.float64)
        f_a = np.array(self._ring_flow, dtype=np.float64)
        r_a = np.array(self._ring_rad, dtype=np.float64)
        t_a = np.array(self._ring_trem, dtype=np.float64)
        for sh in due:
            i0 = int(np.searchsorted(ts_a, sh["ts"], side="left"))
            if i0 >= len(ts_a) - 5:
                continue
            u_vec = np.zeros(4, dtype=np.float64)
            for aid in (1, 2, 3):
                u_val, _, _, _ = eval_15s_action_1s_nb(
                    ts_a, b_a, a_a, f_a, r_a, t_a, i0, int(sh["side"]), aid, LOT_SIZE, 25
                )
                u_vec[aid] = float(u_val)
            self.tracker.update(now_ts, u_vec)

    def record_trade_closed(self, now_ts: float) -> None:
        self._last_exit_ts = float(now_ts)

    def maybe_evaluate_entry(
        self,
        bid: float,
        ask: float,
        now_ts: float,
        rad_ctx: Dict[str, Any],
        has_active_leg: bool,
        manual_sides: Set[int],
    ) -> Optional[Dict[str, Any]]:
        """
        Called every tick when `active_tactic != 'anchor_5m'` in `demo_exam` / `paper`.
        Returns `{"action": "OPEN", "side": d, "tactic_action": act_id, "book": ...}` or `None`.
        """
        tactic = self.poll_override(now_ts)
        sig = self._poll_sigint(now_ts)
        has_l2 = self._is_l2_fresh(sig, now_ts)
        tremor = float(rad_ctx.get("tremor_score", 0.0) or 0.0)
        l2_flow, rad_e = self._compute_l2_flow_and_rad(sig, has_l2, rad_ctx)
        self._record_tick_and_settle_shadow(now_ts, bid, ask, l2_flow, rad_e, tremor)

        if tactic == "anchor_5m":
            return None

        b15 = int(now_ts // 15.0)
        if b15 <= self._last_15s_bucket:
            return None
        self._last_15s_bucket = b15
        self.eval_count_15s += 1

        spr = max(0.0, float(ask - bid))
        t_sh = 0.5 * (_sf(rad_ctx, "p_tcn_1m", 0.5) + _sf(rad_ctx, "p_tcn_3m", 0.5)) - 0.5
        s_sh = 0.5 * (_sf(rad_ctx, "p_smc_1m", 0.5) + _sf(rad_ctx, "p_smc_3m", 0.5)) - 0.5
        side, imp = propose_15s_impulse_dir(
            _sf(sig, "basis_dev_usd") if has_l2 else 0.0,
            _sf(sig, "fut_ret_15s") if has_l2 else 0.0,
            _sf(sig, "cvd_15s_btc") if has_l2 else 0.0,
            _sf(sig, "obi_0_25", _sf(sig, "obi_5")) if has_l2 else 0.0,
            _sf(sig, "deep_book_skew") if has_l2 else 0.0,
            t_sh,
            s_sh,
            spr,
            bool(rad_ctx.get("is_shock", False)),
            _sf(sig, "spoof_pull_score") if has_l2 else 0.0,
            has_l2=has_l2,
            thr=self.imp_thr,
        )
        self.last_impulse = round(imp, 3)
        self.last_side = int(side)
        if side == 0:
            self.last_action_id = 0
            self.last_action_name = "WAIT"
            self.last_reason = "Gyenge impulzus / spread / spoof vétó"
            return None

        # Queue shadow counterfactual tracking even while busy/cooling down!
        if len(self._shadow_pending) < 16:
            self._shadow_pending.append({"ts": now_ts, "side": int(side)})

        if has_active_leg:
            return None
        if (now_ts - self._last_exit_ts) < self.cooldown_sec:
            self.last_reason = f"Hűlés ({int(self.cooldown_sec - (now_ts - self._last_exit_ts))}s)"
            return None
        if -int(side) in manual_sides:
            self.last_action_id = 0
            self.last_action_name = "WAIT"
            self.last_reason = "Kézi pozícióval ellentétes jel -> tiltva"
            return None

        # Build exact 24-dim feature vector for GRPO / CFR+
        x24 = build_4col_15s_features(
            side,
            _sf(sig, "basis_dev_usd") if has_l2 else 0.0,
            _sf(sig, "basis_delta_5s") if has_l2 else 0.0,
            _sf(sig, "fut_ret_5s") if has_l2 else 0.0,
            _sf(sig, "fut_ret_15s") if has_l2 else 0.0,
            _sf(sig, "fut_ret_60s") if has_l2 else 0.0,
            _sf(sig, "cvd_5s_btc") if has_l2 else 0.0,
            _sf(sig, "cvd_15s_btc") if has_l2 else 0.0,
            _sf(sig, "cvd_60s_btc") if has_l2 else 0.0,
            _sf(sig, "obi_0_25", _sf(sig, "obi_5")) if has_l2 else 0.0,
            _sf(sig, "obi_25_150", _sf(sig, "obi_10")) if has_l2 else 0.0,
            _sf(sig, "obi_150_500") if has_l2 else 0.0,
            _sf(sig, "deep_book_skew") if has_l2 else 0.0,
            _sf(sig, "wall_skew") if has_l2 else 0.0,
            _sf(sig, "liq_net_30s_usd") if has_l2 else 0.0,
            _sf(sig, "spoof_pull_score") if has_l2 else 0.0,
            _sf(sig, "absorption_score") if has_l2 else 0.0,
            t_sh,
            0.0,
            s_sh,
            _sf(rad_ctx, "ret_1m_atr", 0.0),
            _sf(rad_ctx, "ema3_8_1m_atr", 0.0),
            _sf(rad_ctx, "er_20", 0.3),
            tremor,
            spr,
        )

        act_id = 0
        if tactic == "early_harvest":
            act_id = 1
        elif tactic == "mcts_exit":
            act_id = 2
        elif tactic == "raid_2leg":
            act_id = 3
        elif tactic == "grpo_only":
            if self.grpo is not None:
                pr = self.grpo.predict_probs(x24)
                self.last_probs = [round(float(x), 3) for x in pr]
                act_id = 0 if float(pr[0]) >= self.p_wait_grpo else int(1 + np.argmax(pr[1:]))
            else:
                act_id = 1
        else:  # cfr_grpo_auto
            prior = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
            if self.grpo is not None and self.cfr is not None:
                prior = 0.55 * self.grpo.predict_probs(x24) + 0.45 * self.cfr.predict_probs(x24)
            elif self.grpo is not None:
                prior = self.grpo.predict_probs(x24)
            elif self.cfr is not None:
                prior = self.cfr.predict_probs(x24)
            bp, n_onl, alpha = self.tracker.blend_with_prior(prior, now_ts, max_alpha=0.55)
            self.last_probs = [round(float(x), 3) for x in bp]
            act_id = 0 if float(bp[0]) >= self.p_wait_online else int(1 + np.argmax(bp[1:]))
            self.last_reason = f"CFR+GRPO ({n_onl} minta, α={alpha:.2f})"

        self.last_action_id = act_id
        self.last_action_name = ACTION_NAMES[act_id]
        if act_id == 0:
            if tactic == "grpo_only":
                self.last_reason = "GRPO: VÁR (rossz terep)"
            return None

        self._last_mcts_ts = now_ts
        return {
            "action": "OPEN",
            "side": int(side),
            "tactic_action": int(act_id),
            "tactic_name": ACTION_NAMES[act_id],
            "book": f"t15_{ACTION_NAMES[act_id].lower()}",
            "impulse": round(imp, 3),
        }

    def manage_active_leg(
        self,
        leg: Any,
        bid: float,
        ask: float,
        now_ts: float,
        rad_ctx: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Tick-level management for trades opened by `LiveTacticalController15s` (`act_id in {1,2,3}`)."""
        act_id = int(getattr(leg, "tactic_action", 1))
        sig = self._poll_sigint(now_ts)
        has_l2 = self._is_l2_fresh(sig, now_ts)
        tremor = float(rad_ctx.get("tremor_score", 0.0) or 0.0)
        l2_flow, rad_e = self._compute_l2_flow_and_rad(sig, has_l2, rad_ctx)

        side = int(leg.side)
        fs = float(side)
        close_px = bid if side == 1 else ask
        cur1 = (close_px - float(leg.entry_px)) * fs
        cur2 = ((close_px - float(leg.addon_px)) * fs) if leg.has_addon else 0.0
        cur_u = (cur1 + cur2) * float(leg.lot_size)
        dt = now_ts - float(leg.entry_ts)
        flow_s = l2_flow * fs

        if cur1 > leg.peak_move_pts:
            leg.peak_move_pts = cur1
        if cur_u > getattr(leg, "peak_basket_usd", -999.0):
            leg.peak_basket_usd = cur_u
        if cur1 < getattr(leg, "min_move_pts", 0.0):
            leg.min_move_pts = cur1

        if act_id == 1:
            # EARLY_HARVEST: 28-40c + early wrong-way cut
            stop_pts = (float(leg.stop_px) - float(leg.entry_px)) * fs
            if cur1 <= stop_pts:
                return {"action": "CLOSE", "exit_px": close_px, "reason": "H1_MICRO_TRAIL" if stop_pts > 0 else "H1_SL"}
            if cur1 >= 40.0:
                return {"action": "CLOSE", "exit_px": close_px, "reason": "H1_TP40"}
            if cur1 >= 26.0 and (tremor >= 0.65 or flow_s < -0.15):
                return {"action": "CLOSE", "exit_px": close_px, "reason": "H1_DANGER_HARV"}
            if dt >= 45.0 and cur1 <= -38.0 and flow_s < -0.20:
                return {"action": "CLOSE", "exit_px": close_px, "reason": "H1_EARLY_CUT"}
            if dt >= 180.0:
                return {"action": "CLOSE", "exit_px": close_px, "reason": "H1_TIMEOUT"}
            if leg.peak_move_pts >= 28.0:
                cand = leg.peak_move_pts - 8.0
                if cand > stop_pts:
                    leg.stop_px = float(leg.entry_px) + fs * cand
            return {"action": "HOLD"}

        elif act_id == 2:
            # MCTS_EXIT: Student-t(4) MCTS every 5s
            stop_pts = (float(leg.stop_px) - float(leg.entry_px)) * fs
            if cur1 <= stop_pts:
                return {"action": "CLOSE", "exit_px": close_px, "reason": "MCTS_LOCK" if stop_pts > 0 else "MCTS_SL"}
            if cur1 >= 115.0:
                return {"action": "CLOSE", "exit_px": close_px, "reason": "MCTS_TP"}
            if dt >= 240.0:
                return {"action": "CLOSE", "exit_px": close_px, "reason": "MCTS_TIMEOUT"}
            if dt >= 15.0 and (now_ts - self._last_mcts_ts) >= 5.0:
                self._last_mcts_ts = now_ts
                drift = (0.65 * flow_s + 0.35 * rad_e * fs) * 14.0
                sig_5s = 12.0 * (1.0 + 0.55 * tremor)
                rem_s = int((240.0 - dt) // 5.0) + 1
                dec = mcts_short_exit_decision_nb(cur1, stop_pts, sig_5s, drift, rem_s, 4001 + int(now_ts) % 9999)
                if dec == 0 and (cur1 >= 22.0 or (dt >= 30.0 and cur1 <= -32.0 and drift < 0.0)):
                    return {"action": "CLOSE", "exit_px": close_px, "reason": "MCTS_EXIT_NOW"}
                elif dec == 1 and cur1 >= 24.0:
                    cand = cur1 - 12.0
                    if cand > stop_pts:
                        leg.stop_px = float(leg.entry_px) + fs * cand
            return {"action": "HOLD"}

        else:
            # RAID_2LEG: 0.01 scout + Pattern A/B 2nd 0.01 leg + basket harvest (cap <= -$1.20)
            stop_u = float(getattr(leg, "stop_basket_usd", -0.95))
            if cur_u <= stop_u:
                return {"action": "CLOSE", "exit_px": close_px, "reason": "RAID_LOCK" if stop_u > 0 else "RAID_SL"}
            tp_u = 0.75 if leg.has_addon else 0.45
            if cur_u >= tp_u:
                return {"action": "CLOSE", "exit_px": close_px, "reason": "RAID_TP"}
            if dt >= 50.0 and cur_u <= -0.55 and flow_s < -0.20:
                return {"action": "CLOSE", "exit_px": close_px, "reason": "RAID_EARLY_CUT"}
            if dt >= 210.0:
                return {"action": "CLOSE", "exit_px": close_px, "reason": "RAID_TIMEOUT"}
            if (not leg.has_addon) and dt <= 45.0 and tremor < 0.55 and (ask - bid) <= 7.5:
                pat_a = cur1 >= 16.0
                pat_b = (getattr(leg, "min_move_pts", 0.0) <= -12.0) and (cur1 >= 4.0) and (flow_s > 0.10)
                if pat_a or pat_b:
                    add_px = ask if side == 1 else bid
                    leg.stop_basket_usd = -1.20
                    return {
                        "action": "ADD_ON",
                        "addon_type": "RAID_A" if pat_a else "RAID_B",
                        "addon_px": add_px,
                        "new_stop_px": float(leg.entry_px) - fs * 90.0,
                    }
            arm_u = 0.44 if leg.has_addon else 0.28
            pk_u = float(getattr(leg, "peak_basket_usd", cur_u))
            if pk_u >= arm_u:
                cand_u = pk_u - 0.14
                if cand_u > stop_u:
                    leg.stop_basket_usd = cand_u
            return {"action": "HOLD"}

    def status_dict(self, now_ts: float) -> Dict[str, Any]:
        w_live, n_onl = self.tracker.live_weights(now_ts)
        return {
            "tactic": self.active_tactic,
            "tactic_label": TACTIC_LABELS.get(self.active_tactic, self.active_tactic),
            "bundle_loaded": self.bundle_loaded,
            "eval_count_15s": self.eval_count_15s,
            "last_impulse": self.last_impulse,
            "last_side": self.last_side,
            "last_action": self.last_action_name,
            "last_probs": self.last_probs,
            "online_cfr_samples": n_onl,
            "online_cfr_weights": [round(float(x), 2) for x in w_live],
            "reason": self.last_reason,
        }
