#!/usr/bin/env python3
"""
btc_l5_orchestrator_fa_lgbm_mcts.py
===================================
L5 LÁNCOZÓ VEZÉRLŐ (Orchestrator) — Kizárólag BTCUSD-re!

Összefogja az egész katonai parancsnoki láncot:
  [L1 Recon Intel] ──▶ [L2 Fa-LGBM Parancsnok] ──▶ [L3 BTC Taktikai MCTS] ──▶ [L4 Egységek + Guard]
        ▲                                                                               │
        └────────── [Élménynapló + Emberi 👍/👎 + Epizód-zárás → Online Fa-LGBM Tanítás] ┘
"""
from collections import deque
import json
import math
import os
import time
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

from btc_fa_lgbm_mcts_chain.btc_l1_recon_intel_fa_lgbm_mcts import (
    BTC_INTEL_DIM,
    BtcReconIntelSnapshot,
    build_btc_recon_intel,
)
from btc_fa_lgbm_mcts_chain.btc_l2_commander_fa_lgbm_mcts import (
    DEFAULT_COMMANDER_PKL,
    DEFAULT_PLAYBOOK_TXT,
    DOCTRINE_PLAYBOOKS,
    PARAM_BOUNDS,
    PARAM_NAMES,
    BtcFaLgbmCommander,
)
from btc_fa_lgbm_mcts_chain.btc_l3_tactical_mcts_fa_lgbm import BtcTacticalMctsPlanner
from btc_fa_lgbm_mcts_chain.btc_l4_units_exec_fa_lgbm_mcts import (
    BtcAmbushPendingUnit,
    BtcFlankDefenseUnit,
    BtcHardSafetyGuard,
    BtcHarvestTrailUnit,
    BtcL5BaitDecoyUnit,
    BtcSpearheadUnit,
)
from btc_fa_lgbm_mcts_chain.btc_us_command_sigint_fa_lgbm_mcts import (
    build_us_command_status,
    read_nsa_sigint_snapshot,
)
from btc_fa_lgbm_mcts_chain.btc_neural_ob_seq_net import (
    DEFAULT_OB_MODEL_PT,
    BtcOrderbookSeqEngine,
)
from btc_fa_lgbm_mcts_chain.btc_fortress_profiles import (
    PokerMasterV2CouncilRunner,
    PokerMasterV3CouncilRunner,
    PokerMasterV5SniperRunner,
    TqcFortressRunner,
    resolve_fortress_plan,
)

DEFAULT_EXPERIENCE_JSONL = "/data/LGBM_copilot/state/btc_fa_lgbm_mcts_experience.jsonl"


class BtcCapitalDoctrineTracker:
    """
    BTCUSD Tőkenövekedés, Tétlenség, Állóháború és Egyedi Pozíció Jutalom/Büntetés követő.
    """

    def __init__(self):
        self.session_start_balance: float = 0.0
        self.session_start_equity: float = 0.0
        self.prev_balance: float = 0.0
        self.prev_equity: float = 0.0
        self._prev_sampled_equity: float = 0.0
        self._last_eq_sample_ts: float = 0.0
        self.equity_peak: float = 0.0
        self.balance_peak: float = 0.0
        self.cap_reward_total: float = 0.0
        self.cap_penalty_total: float = 0.0
        self.idle_sec: float = 0.0
        self.idle_penalty_total: float = 0.0
        self._last_idle_pen_ts: float = 0.0
        self.stalemate_sec: float = 0.0
        self.stalemate_penalty_total: float = 0.0
        self._last_stale_pen_ts: float = 0.0
        self._stale_ref_pl: float = 0.0
        self._prev_open_pos: int = 0
        self._stale_rows_this_episode: int = 0
        self._idle_rows_this_episode: int = 0
        self._last_update_ts: float = 0.0
        self.ind_wins: int = 0
        self.ind_losses: int = 0
        self.ind_reward_total: float = 0.0
        self.ind_penalty_total: float = 0.0
        self.last_ind_event: str = "—"

    @property
    def capital_delta_usd(self) -> float:
        if self.session_start_equity <= 0.0 or self.prev_equity <= 0.0:
            return 0.0
        return self.prev_equity - self.session_start_equity

    @property
    def net_doctrine_score(self) -> float:
        return (
            self.cap_reward_total
            + self.ind_reward_total
            - self.cap_penalty_total
            - self.idle_penalty_total
            - self.stalemate_penalty_total
            - self.ind_penalty_total
        )

    def pressure_dict(self) -> Dict[str, float]:
        war_chest = 0.0
        if self.prev_balance > 0.0 and self.session_start_balance > 0.0:
            war_chest = max(0.0, float(self.prev_balance - self.session_start_balance))
        return {
            "idle_sec": float(self.idle_sec),
            "stalemate_sec": float(self.stalemate_sec),
            "capital_delta_usd": float(self.capital_delta_usd),
            "balance_war_chest_usd": war_chest,
        }

    def update(
        self,
        ts_now: float,
        account_balance: float,
        account_equity: float,
        session_start_balance: float,
        session_start_equity: float,
        open_pos: int,
        n_pends: int,
        tot_pl: float,
        spread_ok: bool,
        auto_allowed: bool,
        signal_dir: int,
        comp_score: float,
        vec34: Any,
        smc_dir: int = 0,
        tcn_dir: int = 0,
        r_15s_atr: float = 0.0,
        sigint: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        generated_rows: List[Dict[str, Any]] = []
        dt = (
            max(0.0, min(10.0, ts_now - self._last_update_ts))
            if self._last_update_ts > 0.0
            else 0.0
        )
        self._last_update_ts = ts_now

        bal = float(account_balance or 0.0)
        eq = float(account_equity or 0.0)
        if session_start_balance > 0.0 and self.session_start_balance <= 0.0:
            self.session_start_balance = float(session_start_balance)
        elif bal > 0.0 and self.session_start_balance <= 0.0:
            self.session_start_balance = bal

        if session_start_equity > 0.0 and self.session_start_equity <= 0.0:
            self.session_start_equity = float(session_start_equity)
        elif eq > 0.0 and self.session_start_equity <= 0.0:
            self.session_start_equity = eq

        if bal > 0.0:
            if self.prev_balance > 0.0:
                bal_delta = bal - self.prev_balance
                if bal_delta > 0.02:
                    self.cap_reward_total += 3.0 * bal_delta
                    if bal > self.balance_peak + 0.02:
                        self.cap_reward_total += 0.5
                elif bal_delta < -0.02:
                    mult_b = 1.25 if bal < self.session_start_balance else 1.0
                    self.cap_penalty_total += 4.0 * abs(bal_delta) * mult_b
            self.prev_balance = bal
            self.balance_peak = max(self.balance_peak, bal)
        if eq > 0.0:
            # Simított 10 mp-es lebegő-tőke értékelés (tick-zaj halmozódásának kiszűrése)
            if self._prev_sampled_equity <= 0.0:
                self._prev_sampled_equity = eq
                self._last_eq_sample_ts = ts_now
            elif (ts_now - self._last_eq_sample_ts) >= 10.0:
                eq_delta = eq - self._prev_sampled_equity
                if eq_delta >= 0.20:
                    self.cap_reward_total += 1.2 * eq_delta
                    if eq > self.equity_peak + 0.05:
                        self.cap_reward_total += 0.5
                    self._prev_sampled_equity = eq
                elif eq_delta <= -0.20:
                    mult = 1.25 if eq < self.session_start_equity else 1.0
                    self.cap_penalty_total += 2.0 * abs(eq_delta) * mult
                    self._prev_sampled_equity = eq
                self._last_eq_sample_ts = ts_now
            self.prev_equity = eq
            self.equity_peak = max(self.equity_peak, eq)

        pos_changed = open_pos != self._prev_open_pos
        if open_pos > 0:
            self._idle_rows_this_episode = 0
            if pos_changed:
                self.stalemate_sec = 0.0
                self._stale_ref_pl = tot_pl
                self._stale_rows_this_episode = 0
                self._last_stale_pen_ts = ts_now

        # 1. Tétlenség figyelése és büntetése (0 nyitott pozíciónál akkor is ketyeg, ha csak csali / nem teljesült limit áll)
        if open_pos == 0 and spread_ok and auto_allowed:
            self.idle_sec += dt if n_pends == 0 else (0.85 * dt)
            self.stalemate_sec = 0.0
            self._stale_ref_pl = 0.0
            self._stale_rows_this_episode = 0
            if self.idle_sec >= 15.0 and (ts_now - self._last_idle_pen_ts) >= 12.0:
                self._last_idle_pen_ts = ts_now
                sig_ok_id = bool(sigint and sigint.get("fresh"))
                obi5_id = float(sigint.get("obi_5", 0.0) or 0.0) if sig_ok_id else 0.0
                cvd15_id = float(sigint.get("cvd_15s_btc", 0.0) or 0.0) if sig_ok_id else 0.0
                missed_raid = bool(
                    smc_dir != 0
                    and smc_dir == tcn_dir
                    and (
                        abs(r_15s_atr) >= 0.22
                        or abs(comp_score) >= 0.20
                        or abs(obi5_id) >= 0.30
                        or abs(cvd15_id) >= 8.0
                    )
                )
                self.idle_penalty_total += 1.10 if missed_raid else 0.50
                if self._idle_rows_this_episode < 4:
                    self._idle_rows_this_episode += 1
                    if missed_raid:
                        generated_rows.append(
                            {
                                "ts": ts_now,
                                "source": "MISSED_RAID_PENALTY",
                                "obs34": [round(float(x), 5) for x in vec34],
                                "y_pb": 3,
                                "y_params": [3.5, 0.0, 2.0, 0.85, 0.70],
                                "weight": 2.4,
                                "idle_sec": round(self.idle_sec, 1),
                            }
                        )
                    else:
                        tgt_pb = 3 if (signal_dir != 0 and abs(comp_score) >= 0.30) else 1
                        generated_rows.append(
                            {
                                "ts": ts_now,
                                "source": "IDLE_PENALTY",
                                "obs34": [round(float(x), 5) for x in vec34],
                                "y_pb": int(tgt_pb),
                                "y_params": [2.0, 1.0, 1.0, 1.05, 0.55],
                                "weight": 1.8,
                                "idle_sec": round(self.idle_sec, 1),
                            }
                        )
        else:
            self.idle_sec = 0.0
            self._idle_rows_this_episode = 0
            self._last_idle_pen_ts = ts_now

        # 2. Állóháború (megrekedt nyitott pozíciók) figyelése és büntetése
        if open_pos > 0:
            if pos_changed or tot_pl >= self._stale_ref_pl + 0.25:
                self._stale_ref_pl = tot_pl
                self.stalemate_sec = 0.0
                self._stale_rows_this_episode = 0
            else:
                self.stalemate_sec += dt
            if self.stalemate_sec >= 120.0 and (ts_now - self._last_stale_pen_ts) >= 45.0:
                self._last_stale_pen_ts = ts_now
                if self._stale_rows_this_episode < 4 or self.stalemate_sec <= 600.0:
                    self.stalemate_penalty_total += 0.45
                need_stale_row = (
                    (self._stale_rows_this_episode == 0 and self.stalemate_sec >= 120.0)
                    or (self._stale_rows_this_episode == 1 and self.stalemate_sec >= 210.0)
                )
                if need_stale_row:
                    self._stale_rows_this_episode += 1
                    tgt_pb = 2 if tot_pl > -1.00 else 5
                    generated_rows.append(
                        {
                            "ts": ts_now,
                            "source": "STALEMATE_PENALTY",
                            "obs34": [round(float(x), 5) for x in vec34],
                            "y_pb": int(tgt_pb),
                            "y_params": [1.5, 2.0, 0.0, 1.25, 0.45],
                            "weight": 1.2,
                            "stalemate_sec": round(self.stalemate_sec, 1),
                        }
                    )
        else:
            self.stalemate_sec = 0.0
            self._stale_ref_pl = 0.0
            self._stale_rows_this_episode = 0
            self._last_stale_pen_ts = ts_now

        self._prev_open_pos = int(open_pos)
        return generated_rows

    def record_individual_close(
        self, ticket: int, side: str, pnl_usd: float, hold_sec: float
    ) -> Tuple[float, float]:
        self.stalemate_sec = 0.0
        self._stale_ref_pl = 0.0
        self._stale_rows_this_episode = 0
        self._last_stale_pen_ts = time.time()
        pnl = float(pnl_usd)
        if pnl > 0.0:
            self.ind_wins += 1
            rew = 0.5 + 1.8 * pnl
            self.ind_reward_total += rew
            self.last_ind_event = f"#{ticket} {side} +${pnl:.2f} (+{rew:.2f} jut)"
            return rew, 0.0
        if -0.15 <= pnl <= 0.0 and hold_sec >= 120.0:
            pen = 0.15
            self.ind_penalty_total += pen
            self.last_ind_event = f"#{ticket} {side} ${pnl:+.2f} (mentés)"
            return 0.0, pen
        self.ind_losses += 1
        pen = 0.6 + 2.4 * abs(pnl) + (0.25 if (hold_sec >= 120.0 and pnl < -0.05) else 0.0)
        self.ind_penalty_total += pen
        self.last_ind_event = f"#{ticket} {side} ${pnl:+.2f} (-{pen:.2f} bün)"
        return 0.0, pen

    def to_telemetry(
        self, open_pos: int, n_pends: int, max_pos: int, max_pend: int
    ) -> Dict[str, Any]:
        return {
            "capital_delta_usd": round(self.capital_delta_usd, 2),
            "equity_peak": round(self.equity_peak, 2),
            "balance_peak": round(self.balance_peak, 2),
            "cap_reward": round(self.cap_reward_total, 2),
            "cap_penalty": round(self.cap_penalty_total, 2),
            "idle_sec": round(self.idle_sec, 0),
            "idle_penalty": round(self.idle_penalty_total, 2),
            "stalemate_sec": round(self.stalemate_sec, 0),
            "stalemate_penalty": round(self.stalemate_penalty_total, 2),
            "ind_wins": int(self.ind_wins),
            "ind_losses": int(self.ind_losses),
            "ind_win_rew": round(self.ind_reward_total, 2),
            "ind_loss_pen": round(self.ind_penalty_total, 2),
            "net_score": round(self.net_doctrine_score, 2),
            "last_ind_event": self.last_ind_event,
            "open_pos": int(open_pos),
            "max_pos": int(max_pos),
            "n_pends": int(n_pends),
            "max_pend": int(max_pend),
        }


class BtcFaLgbmMctsChain:
    """BTCUSD kizárólagos Fa-LGBM Parancsnok + Taktikai MCTS Parancsnoki Lánc."""

    def __init__(
        self,
        symbol: str = "BTCUSD",
        model_path: str = DEFAULT_COMMANDER_PKL,
        playbook_txt_path: str = DEFAULT_PLAYBOOK_TXT,
        experience_path: str = DEFAULT_EXPERIENCE_JSONL,
    ):
        self.symbol = str(symbol).upper()
        self.experience_path = experience_path
        self.commander = BtcFaLgbmCommander(
            model_path=model_path,
            playbook_txt_path=playbook_txt_path,
        )
        BtcTacticalMctsPlanner.warmup()

        self.unit_spearhead = BtcSpearheadUnit()
        self.unit_ambush = BtcAmbushPendingUnit()
        self.unit_flank = BtcFlankDefenseUnit()
        self.unit_harvest = BtcHarvestTrailUnit()
        self.unit_l5_bait = BtcL5BaitDecoyUnit()
        self.doctrine_tracker = BtcCapitalDoctrineTracker()
        self.nn_ob_engine = BtcOrderbookSeqEngine(model_path=DEFAULT_OB_MODEL_PT)
        if self.nn_ob_engine.loaded:
            self.nn_ob_engine.seed_from_jsonl(max_sec=360)
        self.nn_ob_use_in_decisions: bool = False  # 14.5h Multi-Day Blind OOS A/B Gate (v4.5a): B1 -$15.73/RAdj -0.55 vs B2 -$17.77/DD $21.91/RAdj -0.81 (49h TCN kept active in HUD)
        self._fortress_tqc_runner = TqcFortressRunner()
        self._fortress_pm2_runner = PokerMasterV2CouncilRunner()
        self._fortress_pm3_runner = PokerMasterV3CouncilRunner()
        self._fortress_pm5_runner = PokerMasterV5SniperRunner()

        self._step_buffer: Deque[Dict[str, Any]] = deque(maxlen=180)
        self._experience_cache: List[Dict[str, Any]] = self._load_experience_tail(max_rows=4096)
        self._inflight_pend_ts: List[float] = []
        self.last_telemetry: Dict[str, Any] = {}
        self._last_log_step_ts: float = 0.0

        # Elszigetelt SL Duelist (Kentaur) állapot — a V7B alapmodell & tapasztalati fájl érintetlen marad!
        self._kentaur_active: bool = False
        self._kentaur_log_path: str = f"/data/LGBM_copilot/state/sl_duelist_kentaur_{self.symbol}.jsonl"
        self._kentaur_model_path: str = f"/data/LGBM_copilot/models/btc_sl_duelist_kentaur_{self.symbol}.pkl"
        self._kentaur_commander: Optional[BtcFaLgbmCommander] = None
        if os.path.exists(self._kentaur_model_path):
            try:
                _kc = BtcFaLgbmCommander(model_path=self._kentaur_model_path, playbook_txt_path="")
                if _kc.loaded:
                    self._kentaur_commander = _kc
            except Exception:
                self._kentaur_commander = None
        self._kentaur_ep_steps: Deque[Dict[str, Any]] = deque(maxlen=240)
        self._kentaur_ep_min_pl: float = 0.0
        self._kentaur_ep_peak_pl: float = 0.0
        self._kentaur_ep_pilot_max_n: int = 0
        self._kentaur_ep_bot_max_n: int = 0
        self._kentaur_last_step_ts: float = 0.0
        self._kentaur_ep_start_bal: float = 0.0

    def _flush_kentaur_episode(
        self,
        realized_pnl_usd: float,
        max_dd_usd: float = 0.0,
        source: str = "BASKET",
    ) -> Dict[str, Any]:
        """Különálló, DD-büntetett (PnL - 0.5×MaxDD) Kentaur csatanapló mentése (V7B érintetlen!)."""
        if not self._kentaur_ep_steps:
            return {"recorded": 0, "kentaur": True}
        steps = list(self._kentaur_ep_steps)
        pnl = float(realized_pnl_usd)
        eff_dd = max(
            float(max_dd_usd),
            max(0.0, -float(self._kentaur_ep_min_pl)),
            max(0.0, float(self._kentaur_ep_peak_pl) - pnl),
        )
        risk_adj = round(pnl - 0.50 * eff_dd, 3)
        if pnl > 0.0 and risk_adj >= 0.15:
            verdict = "REWARD"
        elif pnl > 0.0 and risk_adj < 0.0:
            verdict = "LUCKY_DD_PENALTY"
        elif pnl <= 0.0:
            verdict = "PENALTY"
        else:
            verdict = "NEUTRAL"
        row = {
            "ts": round(time.time(), 2),
            "symbol": self.symbol,
            "source": str(source),
            "realized_pnl_usd": round(pnl, 3),
            "peak_pl_usd": round(float(self._kentaur_ep_peak_pl), 3),
            "min_pl_usd": round(float(self._kentaur_ep_min_pl), 3),
            "max_dd_usd": round(eff_dd, 3),
            "risk_adj_score": risk_adj,
            "verdict": verdict,
            "pilot_max_n": int(self._kentaur_ep_pilot_max_n),
            "bot_max_n": int(self._kentaur_ep_bot_max_n),
            "n_steps": len(steps),
            "steps": steps[-24:],
        }
        try:
            os.makedirs(os.path.dirname(self._kentaur_log_path), exist_ok=True)
            with open(self._kentaur_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
        except Exception:
            pass
        self._kentaur_ep_steps.clear()
        self._kentaur_ep_min_pl = 0.0
        self._kentaur_ep_peak_pl = 0.0
        self._kentaur_ep_pilot_max_n = 0
        self._kentaur_ep_bot_max_n = 0
        self._kentaur_ep_start_bal = 0.0
        return {"recorded": 1, "kentaur": True, "risk_adj": risk_adj, "verdict": verdict}

    def _load_experience_tail(self, max_rows: int = 4096) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        if not os.path.exists(self.experience_path):
            return rows
        try:
            with open(self.experience_path, "r", encoding="utf-8") as f:
                lines = f.readlines()[-max_rows:]
            for ln in lines:
                ln = ln.strip()
                if not ln:
                    continue
                d = json.loads(ln)
                if (
                    isinstance(d, dict)
                    and isinstance(d.get("obs34"), list)
                    and len(d["obs34"]) == BTC_INTEL_DIM
                    and "y_pb" in d
                    and "y_params" in d
                ):
                    rows.append(d)
        except Exception:
            pass
        return rows

    def _append_experience_rows(self, new_rows: List[Dict[str, Any]]):
        if not new_rows:
            return
        try:
            os.makedirs(os.path.dirname(self.experience_path), exist_ok=True)
            with open(self.experience_path, "a", encoding="utf-8") as f:
                for r in new_rows:
                    f.write(json.dumps(r, separators=(",", ":")) + "\n")
            self._experience_cache.extend(new_rows)
            if len(self._experience_cache) > 4096:
                self._experience_cache = self._experience_cache[-4096:]
        except Exception:
            pass

    def reload_model(self) -> bool:
        return self.commander.load()

    def step(
        self,
        bid: float,
        ask: float,
        atr_m1: float,
        sigma: float,
        cur_v: float,
        r_15s: float = 0.0,
        r_1m: float = 0.0,
        ema_rtt_sec: float = 0.25,
        lot_unit: float = 0.01,
        smc_ctx: Optional[Dict[str, Any]] = None,
        smc_bias: str = "NEUTRAL",
        polars_pred: Optional[Dict[str, Any]] = None,
        state_pred: Optional[Dict[str, Any]] = None,
        tra_tcn: Optional[Dict[str, Any]] = None,
        mtf_drift: Optional[Dict[str, Any]] = None,
        live_indicators: Optional[Dict[str, Any]] = None,
        live_hmm: Optional[Dict[str, Any]] = None,
        live_positions: Optional[List[Dict[str, Any]]] = None,
        live_pendings: Optional[List[Dict[str, Any]]] = None,
        bot_opened_tickets: Optional[Set[int]] = None,
        copilot_pending_tickets: Optional[Set[int]] = None,
        peak_pl: float = 0.0,
        cfg: Any = None,
        pos_first_seen: Optional[Dict[int, float]] = None,
        now_ts: Optional[float] = None,
        n_rollouts: int = 128,
        force_fallback: bool = False,
        account_balance: float = 0.0,
        account_equity: float = 0.0,
        session_start_balance: float = 0.0,
        session_start_equity: float = 0.0,
        multi_horizon: Optional[Dict[str, float]] = None,
        sigint: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        ts_now = float(now_ts if now_ts is not None else time.time())
        sl_duelist_on = bool(getattr(cfg, "sl_duelist_mode", False)) if cfg is not None else False
        self._kentaur_active = sl_duelist_on
        wingman_mode = True if sl_duelist_on else (bool(getattr(cfg, "wingman_mode", True)) if cfg is not None else True)
        auto_allowed = False if sl_duelist_on else (bool(getattr(cfg, "btc_wingman_autonomous", True)) if cfg is not None else True)
        _raw_mp = int(getattr(cfg, "max_pos", 0) or 0) if cfg is not None else 10
        _raw_mpd = int(getattr(cfg, "max_pend", 0) or 0) if cfg is not None else 10
        max_pos_eff = 999 if _raw_mp <= 0 else max(1, _raw_mp)
        max_pend_eff = 999 if _raw_mpd <= 0 else max(1, _raw_mpd)

        # 0. NSA / SIGINT 10-szintű Order Book + globális futures felderítés (L1 előtt!)
        sigint = read_nsa_sigint_snapshot(max_age_s=6.0) if sigint is None else sigint
        nn_ob = self.nn_ob_engine.update_and_predict(sigint, ts_now, ic_bid=bid, ic_ask=ask)
        nn_ob_active = nn_ob if (self.nn_ob_use_in_decisions and nn_ob.get("nn_fresh")) else None

        # 1. L1 Felderítés (62-dim: Terep + TRA-TCN + HMM + Multi-Horizont + Phase 3 SIGINT)
        intel: BtcReconIntelSnapshot = build_btc_recon_intel(
            bid=bid,
            ask=ask,
            atr_m1=atr_m1,
            sigma=sigma,
            cur_v=cur_v,
            r_15s=r_15s,
            r_1m=r_1m,
            ema_rtt_sec=ema_rtt_sec,
            lot_unit=lot_unit,
            smc_ctx=smc_ctx,
            smc_bias=smc_bias,
            polars_pred=polars_pred,
            state_pred=state_pred,
            tra_tcn=tra_tcn,
            mtf_drift=mtf_drift,
            live_indicators=live_indicators,
            live_hmm=live_hmm,
            live_positions=live_positions,
            live_pendings=live_pendings,
            bot_opened_tickets=bot_opened_tickets,
            copilot_pending_tickets=copilot_pending_tickets,
            peak_pl=peak_pl,
            wingman_mode=wingman_mode,
            autonomous_allowed=auto_allowed,
            pos_first_seen=pos_first_seen,
            now_ts=ts_now,
            multi_horizon=multi_horizon,
            sigint=sigint,
        )

        # 1c. Tőke-Doktrína frissítés (tőkenövekedés jutalom, tétlenség/elszalasztott rajtaütés/állóháború büntetés)
        n_open_all = intel.pilot_n + intel.bot_n
        n_pend_all = len(intel.live_pendings)
        n_non_bait_pends = sum(
            1 for o in intel.live_pendings if float(o.get("lot", 0.01) or 0.01) < 0.029
        )
        spread_ok = (float(intel.vec34[24]) <= 0.55) and (intel.spread <= 45.0)
        doc_rows = self.doctrine_tracker.update(
            ts_now=ts_now,
            account_balance=account_balance,
            account_equity=account_equity,
            session_start_balance=session_start_balance,
            session_start_equity=session_start_equity,
            open_pos=n_open_all,
            n_pends=n_non_bait_pends,
            tot_pl=intel.tot_pl,
            spread_ok=spread_ok,
            auto_allowed=auto_allowed,
            signal_dir=intel.signal_dir,
            comp_score=intel.composite_score,
            vec34=intel.vec34,
            smc_dir=intel.smc_dir,
            tcn_dir=intel.tcn_dir,
            r_15s_atr=float(intel.vec34[16]),
            sigint=sigint,
        )
        if doc_rows and (not sl_duelist_on):
            self._append_experience_rows(doc_rows)
        doctrine_pressure = self.doctrine_tracker.pressure_dict()

        # 2. L2 Fa-LGBM Parancsnok (Kentaur módban külön modell ha létezik, különben read-only V7B)
        active_cmd = (
            self._kentaur_commander
            if (sl_duelist_on and self._kentaur_commander is not None and self._kentaur_commander.loaded)
            else self.commander
        )
        cmd_out = active_cmd.decide(
            intel,
            force_fallback=force_fallback,
            doctrine_pressure=doctrine_pressure,
            sigint=sigint,
            nn_ob=nn_ob_active,
            now_ts=ts_now,
        )

        # 3. L3 BTC Taktikai MCTS + DEFCON 1-2-3
        mcts_plan = BtcTacticalMctsPlanner.plan(
            intel=intel,
            cmd_dir_out=cmd_out,
            n_rollouts=n_rollouts,
            evacuate_bot_only=True,
            doctrine_pressure=doctrine_pressure,
            be_protected_n=len(self.unit_harvest.be_protected_tks),
            cfg=cfg,
        )

        # 3b. Lab M / Lab N / Lab O 3-Rétegű Erőd Profil (opcionális élő demo overlay; "normal" => 100% változatlan)
        _stack_st = {
            "capital_delta_usd": float(getattr(self.doctrine_tracker, "last_capital_delta", 0.0) or (float(account_equity or 0.0) - float(session_start_equity or account_equity or 0.0))),
            "equity_peak": float(getattr(self.doctrine_tracker, "equity_peak", 0.0) or 0.0),
            "account_equity": float(account_equity or 0.0),
        }
        fortress_plan = resolve_fortress_plan(
            profile=getattr(cfg, "fortress_profile", "normal"),
            intel=intel,
            cfg=cfg,
            tqc_runner=self._fortress_tqc_runner,
            pm2_runner=self._fortress_pm2_runner,
            pm3_runner=self._fortress_pm3_runner,
            pm5_runner=self._fortress_pm5_runner,
            stack_state=_stack_st,
        )
        mcts_plan["fortress"] = fortress_plan
        if fortress_plan.get("active"):
            # Clear legacy counter-trend passive LIMIT traps (fixes 04:50 trend-against SELL_LIMIT fill!)
            mcts_plan["counter_traps"] = []
            _pb_b = float(fortress_plan["pb_base_dist"])
            _pb_s = float(fortress_plan["pb_step_dist"])
            _pb_r = int(fortress_plan["pb_rings"])
            _pb_lot = float(fortress_plan["pb_lot"])
            _rg_d = float(fortress_plan["rg_dist"])
            mcts_plan["pend_base_dist"] = _pb_b
            mcts_plan["pend_step_dist"] = _pb_s
            mcts_plan["rg_total_dist"] = _rg_d
            if fortress_plan.get("sticky_pullback") and (not fortress_plan.get("extreme_shock")):
                mcts_plan["cancel_same_pends"] = False
            _f_dir = (
                int(intel.pilot_dir)
                if (intel.pilot_n > 0 and int(intel.pilot_dir or 0) != 0)
                else (
                    int(fortress_plan.get("tqc_attack_dir", 0) or 0)
                    or int(cmd_out.get("cmd_dir", 0) or 0)
                )
            )
            # Anti-knife-catch guard (autonomous only; manual pilot direction stays sacred!):
            _side_str_f = "BUY" if _f_dir > 0 else ("SELL" if _f_dir < 0 else "")
            _side_open_f = [p for p in intel.live_positions if p.get("type") == _side_str_f] if _side_str_f else []
            _side_pl_f = float(intel.buy_pl if _f_dir > 0 else intel.sell_pl) if _f_dir != 0 else 0.0
            _knife_block = bool(
                intel.pilot_n == 0
                and _f_dir != 0
                and (
                    (len(_side_open_f) >= 3 and _side_pl_f <= -1.50)
                    or (float(intel.composite_score or 0.0) * _f_dir <= -0.20)
                    or (
                        self.unit_flank.last_hard_cut_dir != 0
                        and (ts_now - float(self.unit_flank.last_hard_cut_ts)) < 75.0
                        and _f_dir == int(self.unit_flank.last_hard_cut_dir)
                    )
                )
            )
            if _knife_block:
                mcts_plan["same_traps"] = []
            elif _f_dir != 0 and _pb_r > 0 and (intel.pilot_n + intel.bot_n) < max_pos_eff:
                _f_kind = "BUY_LIMIT" if _f_dir > 0 else "SELL_LIMIT"
                # Count ALL same-side LIMIT orders (incl. 0.03-0.05 Fortress lots!)
                _cur_f_pends = sum(
                    1
                    for _o in intel.live_pendings
                    if str(_o.get("order_kind", "")).upper() == _f_kind
                )
                _want_f = min(max_pend_eff, _pb_r)
                _min_col_f = max(1.0, min(0.45 * _pb_s, max(1.0 * intel.spread, 2.0)))
                _f_traps: List[tuple] = []
                if _cur_f_pends < _want_f:
                    for _k in range(_want_f):
                        if _cur_f_pends + len(_f_traps) >= _want_f:
                            break
                        _dk = _pb_b + _k * _pb_s
                        _px_k = round(
                            (intel.bid - _dk) if _f_dir > 0 else (intel.ask + _dk), 2
                        )
                        _coll = any(
                            abs(float(_o.get("price", 0.0) or 0.0) - _px_k) < _min_col_f
                            for _o in intel.live_pendings
                        ) or any(abs(float(_t[1]) - _px_k) < _min_col_f for _t in _f_traps)
                        if not _coll:
                            _f_traps.append((_f_kind, _px_k, round(_pb_lot, 2)))
                mcts_plan["same_traps"] = _f_traps
            if intel.pilot_n == 0 and abs(float(intel.buy_lots) - float(intel.sell_lots)) > 1e-6:
                _net_imb = float(intel.buy_lots) - float(intel.sell_lots)
                _rg_kind = "SELL_STOP" if _net_imb > 0.0 else "BUY_STOP"
                _rg_px = round(
                    (intel.bid - _rg_d) if _rg_kind == "SELL_STOP" else (intel.ask + _rg_d),
                    2,
                )
                _lot_cap = max(float(intel.lot_unit), float(getattr(cfg, "lot_max", intel.lot_unit) or intel.lot_unit))
                _rg_lot = round(max(float(intel.lot_unit), min(_lot_cap, abs(_net_imb))), 2)
                mcts_plan["hedge_stop"] = (_rg_kind, _rg_px, _rg_lot)
            if fortress_plan.get("tqc_harvest_signal") and intel.bot_n > 0 and float(intel.tot_pl) > 0.15:
                mcts_plan["harvest_secure"] = True

        # 4. L4 Alárendelt Végrehajtó Egységek (L5 Csali + Bróker-SL Pajzs + BLITZ_RAID + HARD_COUNTER_CUT + Neurális OB gát) + Guard
        tagged_cmds: List[tuple] = []
        tagged_cmds.extend(self.unit_l5_bait.plan_commands(intel, cmd_out, mcts_plan, cfg, ts_now, sigint=sigint))
        tagged_cmds.extend(self.unit_flank.plan_commands(intel, cmd_out, mcts_plan, cfg, ts_now, sigint=sigint, nn_ob=nn_ob_active))
        tagged_cmds.extend(self.unit_harvest.plan_commands(intel, cmd_out, mcts_plan, cfg, ts_now, sigint=sigint, nn_ob=nn_ob_active))
        tagged_cmds.extend(
            self.unit_ambush.plan_commands(
                intel, cmd_out, mcts_plan, cfg, ts_now, sigint=sigint,
                be_protected_tks=self.unit_harvest.be_protected_tks,
                last_hard_cut_ts=self.unit_flank.last_hard_cut_ts,
                last_hard_cut_dir=self.unit_flank.last_hard_cut_dir,
            )
        )
        tagged_cmds.extend(
            self.unit_spearhead.plan_commands(
                intel,
                cmd_out,
                mcts_plan,
                cfg,
                ts_now,
                sigint=sigint,
                bait_status=self.unit_l5_bait.last_status,
                doctrine_pressure=doctrine_pressure,
                be_protected_tks=self.unit_harvest.be_protected_tks,
                be_protected_ts=self.unit_harvest.be_protected_ts,
                nn_ob=nn_ob_active,
                last_hard_cut_ts=self.unit_flank.last_hard_cut_ts,
                last_hard_cut_dir=self.unit_flank.last_hard_cut_dir,
            )
        )

        self._inflight_pend_ts = [t for t in self._inflight_pend_ts if (ts_now - t) <= 8.0]
        commands, active_units = BtcHardSafetyGuard.filter(
            tagged_cmds,
            intel,
            cfg,
            inflight_pends=len(self._inflight_pend_ts),
        )
        for _cmd_ap in commands:
            if _cmd_ap.split("|", 1)[0].upper() in ("BUY_LIMIT", "SELL_LIMIT", "BUY_STOP", "SELL_STOP"):
                self._inflight_pend_ts.append(ts_now)

        # Lépés pufferelése epizód- és emberi visszajelzés-tanításhoz (max ~1.5s-enként)
        if (ts_now - self._last_log_step_ts) >= 1.5:
            self._last_log_step_ts = ts_now
            self._step_buffer.append(
                {
                    "ts": ts_now,
                    "obs34": [round(float(x), 5) for x in intel.vec34],
                    "pb_id": int(cmd_out["playbook_id"]),
                    "cmd_dir": int(cmd_out["cmd_dir"]),
                    "params": [
                        float(cmd_out["target_units"]),
                        float(cmd_out["trap_units"]),
                        float(cmd_out["same_pend_units"]),
                        float(cmd_out["dist_atr_mult"]),
                        float(cmd_out["trail_patience"]),
                    ],
                    "cvar95": float(mcts_plan["cvar95"]),
                    "defcon": int(mcts_plan["defcon"]),
                }
            )

        # 5. L2↔L3↔L4 Összhang & Őszinte Végrehajtási Állapot + Élő wing_pends
        demoted = bool(mcts_plan.get("paper_dunkirk_demoted", False))
        eff_pb_id = 0 if demoted else int(cmd_out["playbook_id"])
        eff_pb_name = DOCTRINE_PLAYBOOKS[eff_pb_id]
        cmd_out_tel = dict(cmd_out)
        cmd_out_tel["playbook_id"] = eff_pb_id
        cmd_out_tel["playbook"] = eff_pb_name

        dec_st = dict(getattr(self.unit_spearhead, "last_deception_status", {}) or {})
        dec_hold_s = max(
            float(dec_st.get("active_buy_hold_s", 0.0) or 0.0),
            float(dec_st.get("active_sell_hold_s", 0.0) or 0.0),
        )
        block_reasons = {
            "spearhead": str(getattr(self.unit_spearhead, "last_block_reason", "") or ""),
            "ambush": str(getattr(self.unit_ambush, "last_block_reason", "") or ""),
            "flank": str(getattr(self.unit_flank, "last_block_reason", "") or ""),
        }
        if commands:
            exec_status = f"VÉGREHAJT: {'+'.join(active_units[:2])}"
        elif intel.pilot_n > 0:
            exec_status = "SZÁRNYSEGÉD: támogatás + hátvéd + üldözés"
        elif intel.hmm_shock_against:
            exec_status = "VÉSZFÉK: HMM sokk"
        elif dec_hold_s > 0.0:
            h_s = int(math.ceil(dec_hold_s))
            exec_status = f"⏳ FÉLREVEZETÉS KIVÁRÁS ({h_s}s): {dec_st.get('last_pull_desc') or 'FAL ELRÁNTVA'}"
        elif demoted:
            exec_status = "VÉDELEM: vágási küszöb alatt"
        elif eff_pb_id == 1:
            exec_status = f"BLOKK(AMBUSH): {block_reasons['ambush'] or block_reasons['spearhead'] or 'N/A'}"
        elif eff_pb_id == 2:
            exec_status = f"BLOKK(FLANK): {block_reasons['flank'] or 'N/A'} | SP:{block_reasons['spearhead'] or '—'}"
        elif eff_pb_id in (3, 4) and n_open_all > 0 and len(self.unit_harvest.be_protected_tks) == 0:
            exec_status = f"VÁR: 1. láb BE-SL pajzsra ({block_reasons['spearhead'] or 'NO_BE'})"
        elif eff_pb_id in (3, 4) and block_reasons["spearhead"]:
            exec_status = f"BLOKK({eff_pb_name[:7]}): {block_reasons['spearhead']}"
        elif n_open_all > 0 and n_non_bait_pends >= 2:
            exec_status = "FEDEZVE: csapdák kint"
        elif int(cmd_out.get("cmd_dir", 0) or 0) == 0:
            exec_status = "KIVÁR: nincs egyértelmű irány"
        else:
            exec_status = "KÉSZENLÉT: jelre / cooldownra vár"

        live_wing_pends = sum(
            1
            for o in intel.live_pendings
            if int(o.get("ticket", 0) or 0) in intel.copilot_pending_tickets
        )

        notes = (
            f"BTC_FA_LGBM_MCTS|{eff_pb_name}|"
            f"{mcts_plan['tactical_arm']}|D{mcts_plan['defcon']}"
        )

        doctrine_tel = self.doctrine_tracker.to_telemetry(
            open_pos=n_open_all,
            n_pends=n_pend_all,
            max_pos=max_pos_eff,
            max_pend=max_pend_eff,
        )
        us_command_tel = build_us_command_status(
            intel=intel,
            cmd_out=cmd_out_tel,
            mcts_plan=mcts_plan,
            active_units=active_units,
            sigint=sigint,
            doctrine_tel=doctrine_tel,
        )

        telemetry = {
            "enabled": True,
            "symbol": self.symbol,
            "mode": "SL_DUELIST_KENTAUR" if sl_duelist_on else intel.mode_str,
            "sl_duelist_mode": bool(sl_duelist_on),
            "model_loaded": bool(active_cmd.loaded),
            "source": cmd_out["source"],
            "live_updates": int(active_cmd.live_updates),
            "samples": int(len(self._experience_cache)),
            "l1": {
                "atr_m1": round(intel.atr_m1, 2),
                "spread": round(intel.spread, 2),
                "sig_dir": intel.signal_dir,
                "comp_score": round(intel.composite_score, 3),
                "align": round(intel.alignment_score, 2),
                "pilot_n": intel.pilot_n,
                "pilot_dir": intel.pilot_dir,
                "pilot_pl": round(intel.pilot_pnl_usd, 2),
                "bot_n": intel.bot_n,
                "intel_dim": BTC_INTEL_DIM,
                "vol_ratio": round(intel.vol_regime_ratio, 3),
                "vol_macro_w": round(intel.vol_macro_weight, 3),
                "mh_ret_vw": round(intel.mh_ret_vol_weighted, 3),
                "mh_pos_vw": round(intel.mh_pos_vol_weighted, 3),
                "mh_eff_60m": round(float(getattr(intel, "mh_eff_60m", 0.0) or 0.0), 3),
                "mh_eff_30m": round(float(getattr(intel, "mh_eff_30m", 0.0) or 0.0), 3),
                "slow_trend_dir": int(getattr(intel, "slow_trend_dir", 0) or 0),
                "chop_hour_active": bool(getattr(intel, "chop_hour_active", False)),
                "hmm_shock_against": bool(getattr(intel, "hmm_shock_against", False)),
                "nn_ob_used": bool(getattr(cfg, "nn_ob_use_in_decisions", False)),
            },
            "l2_commander": {
                "playbook_id": eff_pb_id,
                "playbook": eff_pb_name,
                "raw_playbook": str(cmd_out.get("raw_playbook", cmd_out["playbook"])),
                "hysteresis_held": bool(cmd_out.get("hysteresis_held", False)),
                "dwell_sec": float(cmd_out.get("dwell_sec", 0.0)),
                "pb_switches": int(cmd_out.get("pb_switches", 0)),
                "confidence": cmd_out["confidence"],
                "cmd_dir": cmd_out["cmd_dir"],
                "raid_dir": int(cmd_out.get("raid_dir", 0) or 0),
                "slow_trend_dir": int(cmd_out.get("slow_trend_dir", 0) or 0),
                "slow_pb_dir": int(cmd_out.get("slow_pb_dir", 0) or 0),
                "chop_hour_active": bool(cmd_out.get("chop_hour_active", False)),
                "strike_wave_dir": int(cmd_out.get("strike_wave_dir", 0) or 0),
                "pressure_level": int(cmd_out.get("pressure_level", 0) or 0),
                "blitz_trend_dir": int(cmd_out.get("blitz_trend_dir", 0) or 0),
                "blitz_trend_strength": float(cmd_out.get("blitz_trend_strength", 0.0) or 0.0),
                "basis_stable": bool(cmd_out.get("basis_stable", False)),
                "target_units": cmd_out["target_units"],
                "trap_units": cmd_out["trap_units"],
                "same_pend_units": cmd_out["same_pend_units"],
                "dist_atr_mult": cmd_out["dist_atr_mult"],
                "trail_patience": cmd_out["trail_patience"],
                "reasons": cmd_out["reasons"],
                "latency_ms": cmd_out["latency_ms"],
            },
            "l3_mcts": {
                "arm": mcts_plan["tactical_arm"],
                "defcon": mcts_plan["defcon"],
                "defcon_label": mcts_plan["defcon_label"],
                "scale_in_dir": int(mcts_plan.get("scale_in_dir", 0) or 0),
                "pressure_active": bool(mcts_plan.get("pressure_active", False)),
                "paper_dunkirk_demoted": demoted,
                "cvar95": mcts_plan["cvar95"],
                "prune_n": len(mcts_plan["prune_tickets"]),
                "same_traps_n": len(mcts_plan["same_traps"]),
                "ctr_traps_n": len(mcts_plan["counter_traps"]),
                "latency_ms": mcts_plan["latency_ms"],
            },
            "l4_units": {
                "active": active_units,
                "cmd_count": len(commands),
                "cmds": commands,
                "be_protected_n": int(len(self.unit_harvest.be_protected_tks)),
                "auto_wingman_active": bool(intel.pilot_n > 0),
                "exec_status": exec_status,
                "block_reasons": block_reasons,
                "deception": dec_st,
            },
            "l4_bait": dict(self.unit_l5_bait.last_status),
            "fortress": dict(fortress_plan),
            "doctrine": doctrine_tel,
            "nsa_sigint": sigint,
            "nn_ob": nn_ob,
            "us_command": us_command_tel,
        }
        self.last_telemetry = telemetry

        # Kentaur epizód-követés (külön .jsonl; MT5 kézi zárás automatikus rögzítése is!)
        if sl_duelist_on:
            if n_open_all > 0:
                if len(self._kentaur_ep_steps) == 0 and float(account_balance or 0.0) > 0.0:
                    self._kentaur_ep_start_bal = float(account_balance)
                self._kentaur_ep_min_pl = min(self._kentaur_ep_min_pl, float(intel.tot_pl))
                self._kentaur_ep_peak_pl = max(self._kentaur_ep_peak_pl, float(intel.tot_pl))
                self._kentaur_ep_pilot_max_n = max(self._kentaur_ep_pilot_max_n, int(intel.pilot_n))
                self._kentaur_ep_bot_max_n = max(self._kentaur_ep_bot_max_n, int(intel.bot_n))
                if (ts_now - self._kentaur_last_step_ts) >= 1.5:
                    self._kentaur_last_step_ts = ts_now
                    self._kentaur_ep_steps.append(
                        {
                            "ts": round(ts_now, 2),
                            "obs34": [round(float(x), 5) for x in intel.vec34],
                            "pb_id": int(cmd_out["playbook_id"]),
                            "arm_id": int(mcts_plan.get("tactical_arm_id", 0) or 0),
                            "defcon": int(mcts_plan["defcon"]),
                            "pilot_n": int(intel.pilot_n),
                            "pilot_dir": int(intel.pilot_dir),
                            "pilot_pl": round(float(intel.pilot_pnl_usd), 3),
                            "bot_n": int(intel.bot_n),
                            "tot_pl": round(float(intel.tot_pl), 3),
                            "mid": round(float(intel.mid), 2),
                            "atr": round(float(intel.atr_m1), 2),
                            "cmds": list(commands),
                        }
                    )
            elif len(self._kentaur_ep_steps) > 0:
                _last_pl = (
                    (float(account_balance) - float(self._kentaur_ep_start_bal))
                    if (float(account_balance or 0.0) > 0.0 and float(self._kentaur_ep_start_bal or 0.0) > 0.0)
                    else float(self._kentaur_ep_steps[-1].get("tot_pl", 0.0) or 0.0)
                )
                self._flush_kentaur_episode(
                    realized_pnl_usd=_last_pl,
                    max_dd_usd=0.0,
                    source="MT5_MANUAL_CLOSE",
                )

        # Kompatibilitási szótárak a meglévő panel mezőihez
        meta_pb_compat = {
            "playbook_id": eff_pb_id,
            "playbook": eff_pb_name,
            "probs": cmd_out["probs"],
            "target_lots": cmd_out["target_units"],
            "trap_target": cmd_out["trap_units"],
            "same_pend_target": cmd_out["same_pend_units"],
            "sens_dist_mult": cmd_out["dist_atr_mult"],
            "trail_patience": cmd_out["trail_patience"],
        }
        mcts_compat = {
            "tactical_arm": mcts_plan["tactical_arm"],
            "defcon": mcts_plan["defcon"],
            "defcon_label": mcts_plan["defcon_label"],
            "cvar95": mcts_plan["cvar95"],
            "latency_ms": mcts_plan["latency_ms"],
        }
        wingman_compat = {
            "enabled": bool(wingman_mode),
            "state": (
                "STANDBY" if intel.mode_str == "WINGMAN_STANDBY"
                else ("AUTONOMOUS_CMD" if intel.mode_str == "AUTONOMOUS_CMD"
                      else ("SUPPORT_BUY" if intel.pilot_dir == 1 else ("SUPPORT_SELL" if intel.pilot_dir == -1 else "SUPPORT_HEDGED")))
            ),
            "pilot_n": intel.pilot_n,
            "pilot_dir": intel.pilot_dir,
            "pilot_pl": round(intel.pilot_pnl_usd, 2),
            "wing_n": intel.bot_n,
            "wing_pends": int(live_wing_pends),
        }

        return {
            "commands": commands,
            "notes": notes,
            "telemetry": telemetry,
            "intel": intel,
            "cmd_out": cmd_out,
            "mcts_plan": mcts_plan,
            "meta_playbook_compat": meta_pb_compat,
            "mcts_tactic_compat": mcts_compat,
            "wingman_compat": wingman_compat,
        }

    def on_individual_close(
        self,
        ticket: int,
        side: str,
        pnl_usd: float,
        hold_sec: float = 0.0,
        peak_pnl_usd: float = 0.0,
        rl_enabled: bool = True,
    ) -> Dict[str, Any]:
        """Egyedi pozíció lezárásának jutalmazása / büntetése és élmény-tanítása."""
        if self._kentaur_active:
            return {
                "ticket": int(ticket),
                "pnl_usd": round(float(pnl_usd), 2),
                "recorded": 0,
                "retrained": False,
                "kentaur_isolated": True,
            }
        ind_rew, ind_pen = self.doctrine_tracker.record_individual_close(
            ticket=int(ticket),
            side=str(side),
            pnl_usd=float(pnl_usd),
            hold_sec=float(hold_sec),
        )
        rows: List[Dict[str, Any]] = []
        recent = list(self._step_buffer)[-4:]
        pnl = float(pnl_usd)
        for s in recent:
            pb = int(s["pb_id"])
            if pnl >= 0.08:
                y_pb = pb
                w = min(3.2, 1.2 + 0.65 * ind_rew)
            elif pnl < -0.18:
                y_pb = 5 if pb in (1, 2, 3, 4) else 0
                w = min(3.0, 1.2 + 0.55 * ind_pen)
            else:
                continue
            rows.append(
                {
                    "ts": time.time(),
                    "source": f"IND_{'WIN' if pnl > 0 else 'LOSS'}_{side}#{ticket}",
                    "obs34": s["obs34"],
                    "y_pb": int(y_pb),
                    "y_params": s["params"],
                    "weight": round(float(w), 3),
                    "pnl_usd": round(pnl, 3),
                    "ind_reward": round(ind_rew, 3),
                    "ind_penalty": round(ind_pen, 3),
                    "hold_sec": round(float(hold_sec), 1),
                    "peak_pnl_usd": round(float(peak_pnl_usd), 3),
                }
            )
        if rows:
            self._append_experience_rows(rows)
        retrained = False
        if rl_enabled and rows:
            retrained = self.commander.maybe_retrain_online(self._experience_cache)
        return {
            "ticket": int(ticket),
            "pnl_usd": round(pnl, 2),
            "ind_reward": round(ind_rew, 2),
            "ind_penalty": round(ind_pen, 2),
            "recorded": len(rows),
            "retrained": retrained,
        }

    def on_episode_closed(
        self,
        realized_pnl_usd: float,
        max_dd_usd: float = 0.0,
        source: str = "BASKET",
        rl_enabled: bool = True,
    ) -> Dict[str, Any]:
        """Lezárt kosár-epizódból címkézett Fa-LGBM tapasztalati mintákat ment és újratanít."""
        if self._kentaur_active:
            return self._flush_kentaur_episode(
                realized_pnl_usd=realized_pnl_usd,
                max_dd_usd=max_dd_usd,
                source=source,
            )
        if not self._step_buffer:
            return {"recorded": 0, "retrained": False}

        steps = list(self._step_buffer)[-16:]
        self._step_buffer.clear()

        pnl = float(realized_pnl_usd)
        risk_adj = pnl - 0.35 * max(0.0, float(max_dd_usd))
        rows: List[Dict[str, Any]] = []
        for s in steps:
            pb = int(s["pb_id"])
            if source == "BTC_MIN_LOSS_BASKET":
                if pnl > 0.15:
                    # Nyereséges ellencsapásos/áttöréses kimentés: lándzsát/szárnyat dicséri, NEM a menekülést!
                    y_pb = 3 if pb == 3 else 2
                else:
                    # Veszteségből visszahozott minimális veszteségű mentő zárás: dicséri a védekezést/kiürítést
                    y_pb = 2 if pb == 2 else 5
                w = 2.0
            elif risk_adj >= 0.20 and pnl > 0.0:
                y_pb = pb
                w = min(3.5, 1.2 + 0.65 * risk_adj)
            elif source == "ARENA_SL_RESET" or risk_adj <= -0.80:
                y_pb = 5 if pb in (1, 2, 3, 4) else 0
                w = min(3.2, 1.3 + 0.45 * abs(risk_adj))
            else:
                continue
            rows.append(
                {
                    "ts": s["ts"],
                    "source": source,
                    "obs34": s["obs34"],
                    "y_pb": int(y_pb),
                    "y_params": s["params"],
                    "weight": round(float(w), 3),
                    "pnl_usd": round(pnl, 3),
                }
            )

        self._append_experience_rows(rows)
        retrained = False
        if rl_enabled and rows:
            retrained = self.commander.maybe_retrain_online(self._experience_cache)
        return {"recorded": len(rows), "retrained": retrained, "samples": len(self._experience_cache)}

    def apply_human_feedback(
        self,
        reward: float,
        ticket: int = 0,
        order_kind: str = "GENERAL",
        rl_enabled: bool = True,
    ) -> Dict[str, Any]:
        """Emberi 👍 +1 / 👎 -1 visszajelzés átfordítása közvetlen Fa-LGBM tapasztalatra."""
        if not self._step_buffer:
            return {"updated": False, "reason": "no_buffered_steps", "live_updates": self.commander.live_updates}

        recent = list(self._step_buffer)[-6:]
        rew = float(reward)
        rows: List[Dict[str, Any]] = []
        for s in recent:
            pb = int(s["pb_id"])
            par = list(s["params"])
            if rew > 0:
                y_pb = pb
                w = 2.5
            else:
                # Büntetés esetén az agresszív támadás helyett védelem/lesállás/kivárás felé tereljük
                y_pb = 0 if pb in (1, 3) else (5 if pb in (2, 4) else 0)
                par[0] = max(PARAM_BOUNDS[PARAM_NAMES[0]][0], par[0] - 0.5)
                par[3] = min(PARAM_BOUNDS[PARAM_NAMES[3]][1], par[3] + 0.25)
                w = 2.5
            rows.append(
                {
                    "ts": time.time(),
                    "source": f"HUMAN_{'POS' if rew > 0 else 'NEG'}_{order_kind}#{ticket}",
                    "obs34": s["obs34"],
                    "y_pb": int(y_pb),
                    "y_params": par,
                    "weight": w,
                    "human_reward": rew,
                }
            )

        self._append_experience_rows(rows)
        retrained = False
        if rl_enabled:
            retrained = self.commander.maybe_retrain_online(self._experience_cache)
        return {
            "updated": bool(rows),
            "retrained": retrained,
            "live_updates": int(self.commander.live_updates),
            "samples": len(self._experience_cache),
        }
