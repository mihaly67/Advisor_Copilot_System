#!/usr/bin/env python3
"""
smc_live_trader.py
==================
Autonóm Multi-Timeframe Pure SMC Kereskedési Robot (XAUUSD-Z Demo).
Kizárólag a Csartelemző (SMC Engine) strukturális geometriáiból dolgozik (HMM és TCN nélkül).

Főbb Intézményi Logikák:
  1. Multi-Timeframe Hierarchia:
     - H1: Makro likviditási célok (Draw on Liquidity: Mennyezetek és Padlók)
     - 15M: Intraday trendirány és napon belüli dobozok
     - 1M: Végrehajtás (Execution), szűk érvénytelenítési zónák és belépési időzítés
  2. Zóna-alapú Dinamikus SL és TP (NEM fix dollár!):
     - SL: Az indító Order Block / FVG doboz határa +/- 0.2*ATR
     - TP: A legközelebbi ellenkező oldali H1 célzóna (min R:R >= 1.8)
  3. Háromlépcsős Védelem Visszaesések Ellen:
     - Dinamikus Nullszaldó (Breakeven): +1.0R nyereségnél stop a belépőre (+spread)
     - Korai Menekülés (Emergency CHoCH): hirtelen ellenkező kitörésnél azonnali zárás
     - Célzóna Érintés (Exit on Arrival): zóna elérésekor azonnali profitrealizálás
  4. Intézményi Szűrt Fokozat (SZŰRT):
     - Unicorn A++: Breaker Block + Nested FVG visszateszt
     - Turtle Soup A+: Liquidity Sweep + Rejection visszazárás
     - Order Block A: Erős (Strength >= 55%) intézményi blokk teszt
"""

import json
import logging
import os
import random
import sys
import time
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import zmq

sys.path.insert(0, "/data/LGBM_copilot/src")
sys.path.insert(0, "/data/LGBM_copilot/src/htf_advisor")

from smc_engine import SMCEngine

from avellaneda_bait_engine import AvellanedaBaitEngine
from bulldozer_engine import BulldozerGridEngine
from mtf_drift_mcts import MCTSTacticalSimulator, MTFDriftAnalyzer
from tech_chart_rag_connector import TechChartRAGConnector

LOG_FILE = "/data/tmp/smc_live_trader.log"
STATE_FILE = "/data/tmp/smc_trader_state.json"
PROFILE_LOG = "/data/tmp/broker_behavior_profile.jsonl"
SUMMARY_MD = "/data/tmp/broker_behavior_summary.md"
HISTORY_INIT_PATH = "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/history_init.csv"

_handlers = [logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")]
if sys.stdout.isatty():
    _handlers.append(logging.StreamHandler(sys.stdout))
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=_handlers,
)
logger = logging.getLogger("SMCTrader")


class SMCLiveTrader:
    def __init__(
        self,
        sub_port: int = 5557,
        push_port: int = 5558,
        symbol: str = "XAUUSD-Z",
        lot_size: float = 0.01,
        min_rr: float = 1.5,
        max_spread: float = 2.50,
        be_trigger_r: float = 1.0,
        detail_level: str = "normal",
        strategy_mode: str = "bulldozer",
        learning_mode: str = "rl",
        clean_slate: bool = False,
    ):
        self.sub_port = sub_port
        self.push_port = push_port
        self.symbol = symbol
        self.lot_size = lot_size
        self.min_rr = min_rr
        self.max_spread = (
            0.55
            if ("XAU" in symbol.upper() or "GOLD" in symbol.upper())
            else max_spread
        )
        self.be_trigger_r = be_trigger_r
        self.detail_level = detail_level
        self.strategy_mode = strategy_mode
        self.learning_mode = learning_mode.lower()
        self.clean_slate_pending = bool(clean_slate)
        self._last_clean_slate_try_ts = 0.0
        self._last_block_log_ts = {}

        self.bulldozer = BulldozerGridEngine(symbol=self.symbol, lot_size=self.lot_size)
        self.as_bait = AvellanedaBaitEngine(symbol=self.symbol, lot_size=self.lot_size)
        self.rag_connector = TechChartRAGConnector()

        self.running = False
        self.ctx = None
        self.sub_sock = None
        self.push_sock = None

        self.bars = []
        self.current_bar = None
        self.last_bid = 0.0
        self.last_ask = 0.0
        self.spread = 0.25
        self.account_balance = 0.0
        self.account_equity = 0.0
        self.account_free_margin = 0.0
        self.open_positions_count = 0
        self.pending_orders_count = 0
        self.live_positions = []
        self.live_pendings = []
        self.ticket_lots = {}
        self.pending_lots = {}
        self._verified_ticket_lots = set()
        self._bot_opened_tickets = set()
        self._bot_tickets_path = (
            f"/data/LGBM_copilot/state/bot_tickets_{self.symbol}.json"
        )
        self._last_saved_bot_tix = None
        self.live_indicators = {
            "ind_delta": 50.0,
            "ind_pulse": 0.0,
            "ind_macd": 0.0,
            "ind_mfi": 50.0,
            "ts": 0.0,
        }
        self._load_bot_tickets()
        self._last_intent_matched = False
        self._recent_order_intents = []
        self.total_pos_profit = 0.0
        self.grid55_deployed = False
        self.last_stop_wall_time = 0.0
        self.last_trail_time = 0.0
        self.closed_tickets_cooldown = {}
        from tick_hmm_guard import TickHMMGuard

        self.tick_hmm = TickHMMGuard(symbol=self.symbol)
        self._hmm_block_new = False
        self._hmm_block_reason = ""
        self._last_hmm_block_log = 0.0
        try:
            from tactical_duelist_brain import TacticalDuelistBrain

            self.tactical_duelist = TacticalDuelistBrain(symbol=self.symbol)
        except Exception as _tde:
            logger.warning(
                f"TacticalDuelistBrain betöltési hiba (fallback aktív): {_tde}"
            )
            self.tactical_duelist = None
        self._duelist_sl_synced = {}
        try:
            from meta_nn_controller import StrategicMetaBrain

            self.strategic_meta = StrategicMetaBrain(symbol=self.symbol)
        except Exception as _sme:
            logger.warning(
                f"StrategicMetaBrain betöltési hiba (fallback aktív): {_sme}"
            )
            self.strategic_meta = None
        self._last_meta_pb = {}
        self._last_mcts_plan = {}
        self._last_btc_chain_telemetry = {}
        self._last_btc_multi_horizon = None
        self._btc_mh_fn = None
        self.btc_fa_lgbm_mcts_chain = None
        if self.as_bait.is_btc:
            try:
                from btc_fa_lgbm_mcts_chain.btc_l1_recon_intel_fa_lgbm_mcts import (
                    compute_btc_multi_horizon_intel,
                )
                from btc_fa_lgbm_mcts_chain.btc_l5_orchestrator_fa_lgbm_mcts import (
                    BtcFaLgbmMctsChain,
                )

                self._btc_mh_fn = compute_btc_multi_horizon_intel
                self.btc_fa_lgbm_mcts_chain = BtcFaLgbmMctsChain(symbol=self.symbol)
                logger.info(
                    f"🌲⚔️ [BTC FA-LGBM+MCTS] Parancsnoki lánc betöltve ({'Fa-LGBM' if self.btc_fa_lgbm_mcts_chain.commander.loaded else 'Doktrína-szabály'})"
                )
            except Exception as _bce:
                logger.warning(f"BtcFaLgbmMctsChain betöltési hiba: {_bce}")
                self.btc_fa_lgbm_mcts_chain = None
        self._meta_ep_max_dd = 0.0
        self._meta_wave_start_px = 0.0
        self._ctr_trap_tickets = set()
        self._ctr_trap_prices = []
        self.last_smc_bias = "NEUTRAL"
        self.last_polars_pred = {}
        self.realized_grid_bank = 0.0
        self.session_start_equity = 0.0
        self.session_pl = 0.0
        self.session_peak_pl = 0.0
        self.session_pl_prev = 0.0
        self.session_pl_ema = 0.0
        self.session_pl_trend = "STABIL"
        self.session_start_balance = 0.0
        self.balance_pl = 0.0
        self.balance_peak = 0.0
        self.balance_dd = 0.0
        self.balance_pl_prev = 0.0
        self.balance_pl_ema = 0.0
        self.balance_trend = "STABIL"
        self.equity_peak = 0.0
        self.equity_dd = 0.0
        self.equity_dd_pct = 0.0
        self.balance_guard_active = False
        self.effective_basket_tp = 2.0
        self.effective_ind_tp = 0.15
        self._last_dyn_tp_ts = 0.0
        self._post_round_wait_until = 0.0
        self._basket_trail_active = False
        self._basket_trail_peak = 0.0
        self._basket_trail_start_bal = 0.0
        self._last_bunker_log_ts = 0.0
        self.mtf_drift = {
            "bias": "NEUTRAL",
            "strength": 0.0,
            "m5": 0.0,
            "m15": 0.0,
            "m30": 0.0,
            "atr_m15": 0.0,
        }
        self.mcts_decision = {
            "best_action": "ALLOW_BOTH",
            "veto_counter": False,
            "prune_counter": False,
            "prune_tickets": [],
            "cvar95": 0.0,
        }
        self._last_mtf_eval_ts = 0.0
        self._last_mcts_prune_ts = 0.0
        self._last_rl_feedback_seq = 0
        try:
            _hfb_path = "/data/LGBM_copilot/state/human_feedback_log.jsonl"
            if os.path.exists(_hfb_path):
                with open(_hfb_path, "r", encoding="utf-8") as _hf:
                    _tail = _hf.readlines()[-50:]
                _max_seq = 0
                for _ln in _tail:
                    _ln = _ln.strip()
                    if not _ln:
                        continue
                    try:
                        _seq = int(json.loads(_ln).get("seq", 0) or 0)
                        if _seq > _max_seq:
                            _max_seq = _seq
                    except Exception:
                        pass
                self._last_rl_feedback_seq = _max_seq
        except Exception:
            self._last_rl_feedback_seq = 0
        try:
            MCTSTacticalSimulator.warmup()
        except Exception as _w_err:
            logger.debug(f"MCTS warmup skipped: {_w_err}")
        self.analytics_csv = "/data/LGBM_copilot/logs/grid55_analytics.csv"
        self.lgbm_tcn_csv = "/data/LGBM_copilot/logs/lgbm_tcn_live.csv"
        self.bid_15s_ring = []
        self.last_15s_sample = 0.0
        self.hud_tcn = {"p_long": 0.33, "p_short": 0.33, "p_noise": 0.34}
        self.lgbm_booster = None
        if self.strategy_mode == "lgbm_tcn":
            try:
                import lightgbm as lgb

                m_path = "/data/LGBM_copilot/models/lgbm_btcusd_tcn_fusion.txt"
                if os.path.exists(m_path):
                    self.lgbm_booster = lgb.Booster(model_file=m_path)
                    logger.info(f"🧠 [LGBM+TRA-TCN] Fúziós modell betöltve: {m_path}")
            except Exception as e:
                logger.error(f"LGBM modell betöltési hiba: {e}")
        self.active_position = None
        self.daily_pnl = 0.0
        self.daily_trades = 0
        self.consecutive_losses = 0
        self.last_loss_time = 0.0
        self.last_analysis_time = 0
        self.last_signal_time = 0
        self.analysis_interval_sec = 2
        self.match_start_ts = 0.0
        self._bot_last_firegrid_ts = 0.0
        self._bot_last_cancel_ts = 0.0
        self._bot_sent_modifies = {}
        self._bot_pend_intents = []
        self._last_ea_mode = "LIMIT"
        self._last_firegrid_tgt_px = (0.0, 0.0)
        self._recent_bot_filled_pends = {}
        self._known_pos_tix = set()
        self._known_pendings_map = {}
        self._copilot_pending_tickets = set()
        self._bot_pendings_path = (
            f"/data/LGBM_copilot/state/bot_pendings_{self.symbol}.json"
        )
        self._last_saved_bot_pends = None
        self._load_bot_pendings()
        self.smc_feature_extractor = None
        self.qwen_meta = None
        try:
            from qwen_meta_controller import QwenMetaController, SMCFeatureExtractor

            self.smc_feature_extractor = SMCFeatureExtractor()
            self.qwen_meta = QwenMetaController(
                server_url=None,
                load_local=False,
            )
        except Exception as _qe:
            logger.debug(f"QwenMetaController init kihagyva: {_qe}")
        self._sl_primed = False
        self._prev_pos_count_sl = 0
        self._last_basket_close_ts = 0.0
        self._last_bot_close_pos_ts = 0.0
        self.online_rl = None
        self._prev_rl_bid = None
        self._last_rl_step_ts = 0.0
        self._pending_extra_reward = 0.0
        self._post_close_watch = None
        self._current_rl_state = {
            "regime": 0,
            "win_prob": 0.5,
            "exp_rew": 0.0,
            "last_reward": 0.0,
            "updates": 0,
        }
        from copilot_config import (
            get_config_mtime,
            load_copilot_config,
            write_config_ack,
        )

        self.copilot_cfg = load_copilot_config()
        self._copilot_cfg_mtime = get_config_mtime()
        self._last_wake_seq = self.copilot_cfg.wake_seq
        self._last_reload_seq = int(getattr(self.copilot_cfg, "reload_seq", 0))
        self._last_manual_close_seq = int(
            getattr(self.copilot_cfg, "manual_close_seq", 0)
        )
        self._auto_max_pos = min(
            max(4, int(getattr(self.copilot_cfg, "max_pos", 10) or 10)), 10
        )
        self._auto_rings = min(
            max(2, int(getattr(self.copilot_cfg, "pend_rings", 4) or 4)), 4
        )
        self._auto_dist_mult = 1.0
        self._last_idle_sizing_ts = time.time()
        self._load_auto_sizing()
        self.optuna_sniper_params = {
            "min_score": 0.35,
            "min_vel": 0.27,
            "instant_cooldown": 58.0,
            "basket_tp": 2.38,
            "wrong_cut_usd": 6.50,
            "trail_giveback_pct": 0.29,
            "max_pos": 5,
            "max_pend": 5,
        }
        try:
            _opt_path = "/data/LGBM_copilot/state/optuna_sniper_params.json"
            if os.path.exists(_opt_path):
                with open(_opt_path, "r", encoding="utf-8") as _f:
                    _loaded = json.load(_f)
                if isinstance(_loaded, dict):
                    self.optuna_sniper_params.update(_loaded)
                    logger.info(
                        f"🎓 [OPTUNA PARAMS] Betöltve: min_vel={self.optuna_sniper_params.get('min_vel', 0.27):.3f}, "
                        f"min_score={self.optuna_sniper_params.get('min_score', 0.35):.3f}, "
                        f"cooldown={self.optuna_sniper_params.get('instant_cooldown', 58.0):.1f}s"
                    )
        except Exception as _oe:
            logger.debug(f"Optuna params betöltési hiba: {_oe}")
        self.learning_mode = "sl" if self.copilot_cfg.sl_enabled else "rl"
        self.as_bait.set_speed_mult(self.copilot_cfg.speed_mult)
        eff_spd_init = max(0.5, float(self.copilot_cfg.speed_mult) * 2.0)
        self.analysis_interval_sec = max(0.12, 2.0 / eff_spd_init)
        try:
            write_config_ack(self.copilot_cfg, os.getpid())
        except Exception:
            pass
        self.gym_ppo = None
        self._gym_allow_new = True
        self._gym_tp_cap = None
        self._profit_break_step = random.uniform(5.0, 10.0)
        self._next_profit_break_usd = self._profit_break_step
        self._profit_break_until = 0.0
        self._last_profit_break_log = 0.0
        _use_btc_init = bool(getattr(self.copilot_cfg, "use_btc_model", False))
        self._active_btc_model_mode = _use_btc_init
        if self.strategy_mode == "as_bait":
            try:
                from online_regime_rl import OnlineRegimeAndRL

                self.online_rl = OnlineRegimeAndRL(
                    nn_profile=self.copilot_cfg.nn_profile,
                    killzone_only=self.copilot_cfg.killzone_only,
                    symbol=self.symbol,
                    force_btc_model=_use_btc_init,
                )
            except Exception as e:
                logger.warning(f"OnlineRegimeAndRL init hiba: {e}")
            try:
                _gym_p = self._resolve_gym_ppo_path(_use_btc_init)
                if os.path.exists(_gym_p):
                    from stable_baselines3 import PPO as _SB3PPO

                    self.gym_ppo = _SB3PPO.load(_gym_p, device="cpu")
                    logger.info(
                        f"🎮 [GYMNASIUM PPO] Betöltve ({'BTC_TWIN' if _use_btc_init else 'AsBait'}): {_gym_p}"
                    )
            except Exception as _ge:
                logger.warning(f"Gymnasium PPO init hiba: {_ge}")
        try:
            write_config_ack(
                self.copilot_cfg,
                os.getpid(),
                symbol=self.symbol,
                model_name=self._active_model_display_name(),
            )
        except Exception:
            pass
        self.last_smc_bias = "NEUTRAL"
        self.last_has_ssl = False
        self.last_has_bsl = False
        self.last_state_pred = {}
        self.wrong_dir_closed_count = 0
        self.safety_cuts_count = 0
        self.stale_cuts_count = 0
        self.pos_first_seen = {}
        self.wrong_dir_penalty_total = 0.0
        self._last_shield_ts = 0.0
        self.sl_human_events = 0
        self.rl_reward_history = []
        self._last_telemetry_ts = 0.0
        self._last_decision_log_ts = 0.0
        self.optuna_safety = {}
        self.shap_top_features = []
        self._load_optuna_and_shap()

        # Makro horgonyok (H1 szintek)
        self.macro_anchors = {}
        self.last_macro_time = 0

        self._load_state()
        self._load_history_init()
        self._init_summary_md()

    def _init_summary_md(self):
        if not os.path.exists(SUMMARY_MD):
            with open(SUMMARY_MD, "w", encoding="utf-8") as f:
                f.write(
                    "# 🏛️ Pure Structural Multi-Timeframe SMC Kereskedési Napló (Demo)\n\n"
                )
                f.write(
                    "| Trade ID | Irány | Setup | Belépő Ár | Dinamikus Zóna SL | Célzóna TP | Kimenetel | PnL ($) | PnL (HUF) |\n"
                )
                f.write(
                    "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n"
                )

    def _load_history_init(self):
        if os.path.exists(HISTORY_INIT_PATH):
            try:
                df = pd.read_csv(HISTORY_INIT_PATH)
                recent = df.tail(10080)
                for _, row in recent.iterrows():
                    self.bars.append(
                        {
                            "time": int(row["time"]),
                            "open": float(row["open"]),
                            "high": float(row["high"]),
                            "low": float(row["low"]),
                            "close": float(row["close"]),
                            "tick_volume": float(row.get("tick_volume", 1.0)),
                        }
                    )
                logger.info(
                    f"Loaded {len(self.bars)} initial M1 bars for SMC MTF analysis"
                )
            except Exception as e:
                logger.error(f"Error reading history_init.csv: {e}")

    def _load_state(self):
        if os.path.exists(STATE_FILE):
            try:
                with open(STATE_FILE, "r") as f:
                    data = json.load(f)
                    self.daily_pnl = data.get("daily_pnl", 0.0)
                    self.daily_trades = data.get("daily_trades", 0)
                    self.active_position = data.get("active_position", None)
                    logger.info(
                        f"Loaded existing state: daily_pnl=${self.daily_pnl:.2f}, active_pos={self.active_position is not None}"
                    )
            except Exception as e:
                logger.warning(f"Could not load state: {e}")

    def _save_state(self):
        try:
            data = {
                "timestamp": datetime.now().isoformat(),
                "symbol": self.symbol,
                "daily_pnl": self.daily_pnl,
                "daily_trades": self.daily_trades,
                "active_position": self.active_position,
                "last_price": self.last_bid,
                "macro_anchors": self.macro_anchors,
            }
            with open(STATE_FILE, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save state: {e}")

    def send_ea_command(self, cmd: str) -> bool:
        if (not getattr(self, "_in_manual_close_cmd", False)) and bool(
            getattr(self.copilot_cfg, "manual_exit_only", False)
        ):
            _op_me = str(cmd or "").split("|", 1)[0].strip().upper()
            if _op_me in (
                "CLOSE_POS",
                "CEASE_FIRE",
                "CLOSE_PROFIT",
                "CLOSE_LOSSES",
                "CLOSE_PROFIT_BUY",
                "CLOSE_PROFIT_SELL",
                "CLOSE_LOSS_BUY",
                "CLOSE_LOSS_SELL",
                "MODIFY_POS_SL",
                "MODIFY_POS_TP",
            ):
                _now_me = time.time()
                if (
                    _now_me
                    - float(getattr(self, "_last_manual_exit_block_log_ts", 0.0) or 0.0)
                ) >= 10.0:
                    self._last_manual_exit_block_log_ts = _now_me
                    logger.info(
                        f"✋ [CSAK PILÓTA ZÁR] Automata parancs blokkolva: {cmd}"
                    )
                return False
        if not self.push_sock:
            return False
        try:
            now_cmd_ts = time.time()
            _is_open_cmd = cmd.startswith(
                (
                    "FIREGRID|",
                    "BUY_LIMIT|",
                    "SELL_LIMIT|",
                    "BUY_STOP|",
                    "SELL_STOP|",
                    "MARKET_BUY|",
                    "MARKET_SELL|",
                )
            )
            if _is_open_cmd:
                if (
                    getattr(self, "_profit_break_until", 0.0) > 0.0
                    and now_cmd_ts < self._profit_break_until
                ):
                    self._log_decision_block("PROFIT_BREAK", cmd, now_cmd_ts)
                    return False
                _is_btc_chain_cmd = self._is_btc_fa_lgbm_mcts_active()
                _is_pend_cmd = cmd.startswith(
                    ("BUY_LIMIT|", "SELL_LIMIT|", "BUY_STOP|", "SELL_STOP|")
                )
                if _is_btc_chain_cmd:
                    from copilot_config import resolve_free_cap

                    _max_pos_lim = resolve_free_cap(
                        getattr(self.copilot_cfg, "max_pos", 0), 0
                    )
                    _max_pend_lim = resolve_free_cap(
                        getattr(self.copilot_cfg, "max_pend", 0), 0
                    )
                    if _is_pend_cmd:
                        _is_flank_stop_cmd = cmd.startswith(("BUY_STOP|", "SELL_STOP|"))
                        _flank_stop_kind = (
                            "BUY_STOP" if cmd.startswith("BUY_STOP|") else "SELL_STOP"
                        )
                        _has_same_flank_stop = _is_flank_stop_cmd and any(
                            str(_o_p.get("order_kind", "")).upper() == _flank_stop_kind
                            for _o_p in getattr(self, "live_pendings", [])
                        )
                        _inflight_ps = [
                            _ts_ip
                            for _ts_ip in getattr(self, "_inflight_pend_send_ts", [])
                            if (now_cmd_ts - _ts_ip) <= 6.0
                        ]
                        self._inflight_pend_send_ts = _inflight_ps
                        _is_kentaur_cmd = bool(
                            getattr(self.copilot_cfg, "sl_duelist_mode", False)
                        )
                        _bot_same_flank_n = (
                            sum(
                                1
                                for _o_p in getattr(self, "live_pendings", [])
                                if int(_o_p.get("ticket", 0) or 0)
                                in getattr(self, "_copilot_pending_tickets", set())
                                and str(_o_p.get("order_kind", "")).upper()
                                == _flank_stop_kind
                            )
                            if (_is_kentaur_cmd and _is_flank_stop_cmd)
                            else 99
                        )
                        _reserve_kentaur_rg = bool(
                            _is_kentaur_cmd
                            and _is_flank_stop_cmd
                            and _bot_same_flank_n < 3
                        )
                        if (
                            (not _reserve_kentaur_rg)
                            and ((not _is_flank_stop_cmd) or _has_same_flank_stop)
                            and (
                                len(getattr(self, "live_pendings", []))
                                + len(_inflight_ps)
                            )
                            >= _max_pend_lim
                        ):
                            self._log_decision_block("MAX_PEND_CAP", cmd, now_cmd_ts)
                            return False
                else:
                    _max_pos_lim = min(
                        max(1, int(getattr(self.copilot_cfg, "max_pos", 5) or 5)),
                        int(getattr(self, "_auto_max_pos", 10) or 10),
                    )
                if _is_btc_chain_cmd:
                    _eff_open_cnt = int(self.open_positions_count)
                elif bool(getattr(self.copilot_cfg, "wingman_mode", True)):
                    _bot_open_cap = getattr(self, "_bot_opened_tickets", set())
                    _eff_open_cnt = sum(
                        1
                        for _p_cap in getattr(self, "live_positions", [])
                        if int(_p_cap.get("ticket", 0)) in _bot_open_cap
                    )
                else:
                    _eff_open_cnt = int(self.open_positions_count)
                if (
                    not (_is_btc_chain_cmd and _is_pend_cmd)
                ) and _eff_open_cnt >= _max_pos_lim:
                    _p_cmd = cmd.split("|")
                    _op_cmd = _p_cmd[0].upper()
                    _side_cmd = (
                        _p_cmd[1].upper()
                        if _op_cmd == "FIREGRID" and len(_p_cmd) > 1
                        else (
                            "BUY"
                            if "BUY" in _op_cmd
                            else ("SELL" if "SELL" in _op_cmd else "")
                        )
                    )
                    _n_b_cmd = sum(1 for p in self.live_positions if p["type"] == "BUY")
                    _n_s_cmd = len(self.live_positions) - _n_b_cmd
                    _is_zero_side_hedge = (
                        (not _is_btc_chain_cmd)
                        and (
                            (
                                _side_cmd == "BUY"
                                and (_n_b_cmd == 0 or _n_s_cmd - _n_b_cmd >= 2)
                                and _n_s_cmd >= 2
                            )
                            or (
                                _side_cmd == "SELL"
                                and (_n_s_cmd == 0 or _n_b_cmd - _n_s_cmd >= 2)
                                and _n_b_cmd >= 2
                            )
                        )
                        and (_eff_open_cnt < _max_pos_lim + 2)
                    )
                    if not _is_zero_side_hedge:
                        self._log_decision_block("MAX_POS_CAP", cmd, now_cmd_ts)
                        return False
                if (not self._is_btc_fa_lgbm_mcts_active()) and getattr(
                    self.copilot_cfg, "meta_veto_enabled", False
                ):
                    from qwen_meta_controller import QwenMetaController

                    _qp = QwenMetaController.read_shared_policy(
                        self.symbol, max_age_sec=60.0
                    )
                    if _qp and _qp.get("source") != "default":
                        _q_run = bool(_qp.get("run", True))
                        _q_add = bool(_qp.get("add_allowed", True))
                        _q_dir = str(_qp.get("dir", "HOLD")).upper()
                        _parts = cmd.split("|")
                        _op_p = _parts[0].upper()
                        _fg_dir = (
                            _parts[1].upper()
                            if _op_p == "FIREGRID" and len(_parts) > 1
                            else (
                                "BUY"
                                if "BUY" in _op_p
                                else ("SELL" if "SELL" in _op_p else "")
                            )
                        )
                        if (not _q_run) and _op_p in (
                            "FIREGRID",
                            "MARKET_BUY",
                            "MARKET_SELL",
                        ):
                            self._log_decision_block("META_RUN_FALSE", cmd, now_cmd_ts)
                            return False
                        if (
                            self.open_positions_count > 0
                            and (not _q_add)
                            and _op_p
                            in ("MARKET_BUY", "MARKET_SELL", "BUY_STOP", "SELL_STOP")
                        ):
                            _has_opp = any(
                                p["type"] != _fg_dir for p in self.live_positions
                            )
                            if not _has_opp:
                                self._log_decision_block(
                                    "META_ADD_DISABLED", cmd, now_cmd_ts
                                )
                                return False
                        if (
                            _q_dir in ("BUY", "SELL")
                            and _fg_dir in ("BUY", "SELL")
                            and _fg_dir != _q_dir
                        ):
                            _has_opp_loss = any(
                                p["type"] == _q_dir
                                and float(p.get("pnl_usd", 0.0)) < -1.0
                                for p in self.live_positions
                            )
                            if not _has_opp_loss and _op_p in (
                                "MARKET_BUY",
                                "MARKET_SELL",
                            ):
                                self._log_decision_block(
                                    "META_DIR_VETO", cmd, now_cmd_ts
                                )
                                return False
            if cmd.startswith("SET_MODE|"):
                self._last_ea_mode = cmd.split("|", 1)[1].strip().upper()
            if cmd.startswith(
                ("FIREGRID|", "BUY_LIMIT|", "SELL_LIMIT|", "BUY_STOP|", "SELL_STOP|")
            ):
                self._bot_last_firegrid_ts = now_cmd_ts
                _pi = cmd.split("|")
                _pi_op = _pi[0]
                if (
                    _pi_op in ("BUY_LIMIT", "SELL_LIMIT", "BUY_STOP", "SELL_STOP")
                    and len(_pi) >= 2
                ):
                    self._bot_pend_intents.append((_pi_op, float(_pi[1]), now_cmd_ts))
                    if not hasattr(self, "_inflight_pend_send_ts"):
                        self._inflight_pend_send_ts = []
                    self._inflight_pend_send_ts.append(now_cmd_ts)
                elif _pi_op == "FIREGRID" and len(_pi) >= 2:
                    _fg_d = _pi[1].strip().upper()
                    _fg_m = getattr(self, "_last_ea_mode", "LIMIT")
                    _fg_kind = f"{_fg_d}_{'STOP' if 'STOP' in _fg_m else 'LIMIT'}"
                    _fg_tpx, _fg_tts = getattr(
                        self, "_last_firegrid_tgt_px", (0.0, 0.0)
                    )
                    self._bot_pend_intents.append(
                        (
                            _fg_kind,
                            float(_fg_tpx) if (now_cmd_ts - _fg_tts <= 4.0) else 0.0,
                            now_cmd_ts,
                        )
                    )
                self._bot_pend_intents = [
                    x
                    for x in self._bot_pend_intents[-24:]
                    if (now_cmd_ts - x[2]) <= 10.0
                ]
            elif cmd.startswith(("CANCEL|", "SET_MODE|", "SET_ENTRY|")) or cmd in (
                "CLOSE_PENDINGS",
                "CEASE_FIRE",
                "CLOSE_PROFIT",
            ):
                self._bot_last_cancel_ts = now_cmd_ts
            elif cmd.startswith("MODIFY|"):
                parts = cmd.split("|")
                if len(parts) >= 3:
                    self._bot_sent_modifies[int(parts[1])] = (
                        float(parts[2]),
                        now_cmd_ts,
                    )
            self._record_order_intent(cmd, now_cmd_ts)
            _p_trans = cmd.split("|")
            if (
                _p_trans[0] in ("BUY_LIMIT", "SELL_LIMIT", "BUY_STOP", "SELL_STOP")
                and len(_p_trans) >= 3
            ):
                _t_op = _p_trans[0]
                _t_px = float(_p_trans[1])
                _t_lot = round(max(0.01, float(_p_trans[2])), 2)
                _c_px = 0.5 * (
                    float(self.last_bid or 0.0) + float(self.last_ask or 0.0)
                )
                if _c_px <= 0.0:
                    _c_px = _t_px
                _min_d_t = (
                    12.0
                    if self.as_bait.is_btc
                    else (0.00018 if self.as_bait.is_eur else 0.70)
                )
                _dist_t = max(_min_d_t, abs(_t_px - _c_px))
                _e_mode = "LIMIT" if "LIMIT" in _t_op else "STOP"
                _e_dir = "BUY" if "BUY" in _t_op else "SELL"
                _e_params = self._format_set_params(_t_lot, 1, _dist_t, 1.0)
                for _sub_c in (
                    f"SET_MODE|{_e_mode}",
                    "SET_ENTRY|PENDING",
                    _e_params,
                    f"FIREGRID|{_e_dir}|{_t_lot:.2f}",
                ):
                    self.push_sock.send_string(_sub_c, zmq.DONTWAIT)
                    time.sleep(0.015)
                logger.info(
                    f"📤 Sent to EA via Bridge (Pending->FireGrid): {_t_op}@{_t_px:.2f} (dist={_dist_t:.2f}$ -> {_e_params} + FIREGRID|{_e_dir}|{_t_lot:.2f})"
                )
            else:
                self.push_sock.send_string(cmd, zmq.DONTWAIT)
                logger.info(f"📤 Sent to EA via Bridge: {cmd}")
            if not cmd.startswith(("SET_MODE|", "SET_ENTRY|", "SET_PARAMS|")):
                self._log_decision_event(
                    "exec",
                    {
                        "cmd": cmd,
                        "pos": self.open_positions_count,
                        "pend": self.pending_orders_count,
                    },
                    now_cmd_ts,
                )
            return True
        except Exception as e:
            logger.error(f"Failed to send command '{cmd}': {e}")
            return False

    def _record_order_intent(self, cmd: str, now_ts: float):
        """Rögzíti a kiküldött megbízások (MARKET/LIMIT/STOP/FIREGRID) irányát, árát és lotméretét
        a ticket-szintű valós lot-nyilvántartáshoz."""
        try:
            parts = cmd.split("|")
            op = parts[0]
            intent = None
            if op in ("MARKET_BUY", "MARKET_SELL") and len(parts) >= 2:
                _ref_px = float(self.last_ask if op == "MARKET_BUY" else self.last_bid)
                intent = {
                    "ts": now_ts,
                    "side": "BUY" if op == "MARKET_BUY" else "SELL",
                    "lot": round(float(parts[1]), 2),
                    "price": round(_ref_px, 5) if _ref_px > 0 else None,
                    "kind": "MARKET",
                    "used": False,
                }
            elif (
                op in ("BUY_LIMIT", "SELL_LIMIT", "BUY_STOP", "SELL_STOP")
                and len(parts) >= 3
            ):
                intent = {
                    "ts": now_ts,
                    "side": "BUY" if op.startswith("BUY") else "SELL",
                    "lot": round(float(parts[2]), 2),
                    "price": float(parts[1]),
                    "kind": op,
                    "used": False,
                }
            elif op == "FIREGRID" and len(parts) >= 3:
                intent = {
                    "ts": now_ts,
                    "side": parts[1].upper(),
                    "lot": round(float(parts[2]), 2),
                    "price": None,
                    "kind": "FIREGRID",
                    "used": False,
                }
            if intent is not None and intent["lot"] > 0:
                self._recent_order_intents.append(intent)
                # Max 60 elem és max 120s életkor
                cutoff = now_ts - 120.0
                self._recent_order_intents = [
                    x for x in self._recent_order_intents[-60:] if x["ts"] >= cutoff
                ]
        except Exception:
            pass

    def _load_bot_tickets(self):
        try:
            if os.path.exists(self._bot_tickets_path):
                with open(self._bot_tickets_path, "r") as f:
                    arr = json.load(f)
                if isinstance(arr, list):
                    self._bot_opened_tickets = {int(x) for x in arr}
        except Exception:
            pass

    def _save_bot_tickets(self):
        try:
            cur_snap = frozenset(self._bot_opened_tickets)
            if cur_snap == getattr(self, "_last_saved_bot_tix", None):
                return
            self._last_saved_bot_tix = cur_snap
            tmp = self._bot_tickets_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(sorted(cur_snap), f)
            os.replace(tmp, self._bot_tickets_path)
        except Exception:
            pass

    def _load_bot_pendings(self):
        try:
            if os.path.exists(self._bot_pendings_path):
                with open(self._bot_pendings_path, "r") as f:
                    arr = json.load(f)
                if isinstance(arr, list):
                    self._copilot_pending_tickets = {int(x) for x in arr}
        except Exception:
            pass

    def _save_bot_pendings(self):
        try:
            cur_snap = frozenset(self._copilot_pending_tickets)
            if cur_snap == getattr(self, "_last_saved_bot_pends", None):
                return
            self._last_saved_bot_pends = cur_snap
            tmp = self._bot_pendings_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(sorted(cur_snap), f)
            os.replace(tmp, self._bot_pendings_path)
        except Exception:
            pass

    def _match_intent_lot(
        self, side: str, price: float, now_ts: float, is_pending: bool = False
    ) -> float:
        """Megkeresi a legjobban illeszkedő friss order-intent lotméretét."""
        best_idx = -1
        best_score = 1e18
        max_pdiff = (
            18.0 if self.as_bait.is_btc else (0.0012 if self.as_bait.is_eur else 1.50)
        )
        for idx, it in enumerate(self._recent_order_intents):
            if it["used"] or it["side"] != side:
                continue
            age = now_ts - it["ts"]
            max_age = 30.0 if is_pending else 12.0
            if age > max_age:
                continue
            if is_pending and it["kind"] == "MARKET":
                continue
            if it["price"] is not None and price > 0:
                p_diff = abs(it["price"] - price)
                if (
                    self.as_bait.is_btc
                    and (not is_pending)
                    and it.get("kind") == "MARKET"
                ):
                    eff_pdiff = max(
                        140.0,
                        2.5 * float(getattr(self, "last_atr_m1", 50.0) or 50.0),
                    )
                elif self.as_bait.is_btc and is_pending:
                    eff_pdiff = 25.0
                else:
                    eff_pdiff = max_pdiff
                if p_diff > eff_pdiff:
                    continue
                score = p_diff * 100.0 + age
            else:
                if age > 8.0:
                    continue
                score = age + (0.0 if it["kind"] in ("MARKET", "FIREGRID") else 20.0)
            if score < best_score:
                best_score = score
                best_idx = idx
        if best_idx >= 0:
            self._recent_order_intents[best_idx]["used"] = True
            self._last_intent_matched = True
            return self._recent_order_intents[best_idx]["lot"]
        self._last_intent_matched = False
        return float(self.lot_size)

    def close_all(self, reason: str = "MANUAL"):
        logger.warning(f"🚨 POSITION CLOSE TRIGGERED: {reason}")
        if self.strategy_mode == "bulldozer":
            cleanup_cmds = self.bulldozer.build_cleanup_commands()
            for c in cleanup_cmds:
                self.send_ea_command(c)
        else:
            self.send_ea_command("CEASE_FIRE")
        if self.active_position:
            self._finalize_position(reason)
        self.active_position = None
        self._save_state()

    def _eff_max_pos(self) -> int:
        raw = getattr(self.copilot_cfg, "max_pos", 0)
        try:
            v = 0 if raw is None else int(raw)
        except (TypeError, ValueError):
            v = 0
        return 999 if v <= 0 else max(1, v)

    def _eff_max_pend(self) -> int:
        raw = getattr(self.copilot_cfg, "max_pend", 0)
        try:
            v = 0 if raw is None else int(raw)
        except (TypeError, ValueError):
            v = 0
        return 999 if v <= 0 else max(1, v)

    def _arm_post_close_pending_shield(self, closed_type: str, now_ts: float):
        """Profitos zárás után azonnali ellentétes pending védőfalat rak le,
        hogy ha az algo a zárásra hirtelen kilő, elkapja a mozgást (max_pos korláttal!)."""
        if now_ts - getattr(self, "_last_shield_ts", 0.0) < 4.0:
            return
        if (
            self.open_positions_count + self.pending_orders_count
            >= self._eff_max_pos() + self._eff_max_pend()
        ):
            return
        self._last_shield_ts = now_ts
        opp_dir = "SELL" if closed_type == "BUY" else "BUY"
        lot = max(0.01, float(self.copilot_cfg.lot_min))
        is_btc = "BTC" in self.symbol
        is_eur = "EUR" in self.symbol or "GBP" in self.symbol
        shield_dist = 18.0 if is_btc else (0.00025 if is_eur else 1.50)
        self.send_ea_command("SET_MODE|LIMIT")
        self.send_ea_command("SET_ENTRY|PENDING")
        self.send_ea_command(self._format_set_params(lot, 1, shield_dist, 1.0))
        self.send_ea_command(f"FIREGRID|{opp_dir}|{lot:.2f}")
        logger.info(
            f"🛡️ [ZÁRÁS UTÁNI VÉDŐPENDING] {closed_type} profit-zárás után {opp_dir}_LIMIT pajzs lerakva ({lot:.2f} lot, dist={shield_dist:.2f}$)"
        )

    def _format_set_params(
        self, lot: float, layers: int, dist_usd: float, step_usd: float = 1.20
    ) -> str:
        """EA FireGrid SET_PARAMS formázása PONTBAN (parts[5]=mindist_pts), hogy az 1. réteg dist_usd, a többi +step_usd távra kerüljön."""
        is_eur = "EUR" in self.symbol or "GBP" in self.symbol
        pt = 0.00001 if is_eur else 0.01
        eff_dist = max(pt * 60.0, float(dist_usd))
        eff_step = max(pt * 20.0, float(step_usd))
        mindist_pts = int(round(eff_dist / pt))
        mstart = 1.00
        mstep = round(max(0.45, eff_step / max(eff_dist, pt * 10.0)), 2)
        return f"SET_PARAMS|{lot:.2f}|{mstart:.2f}|{mstep:.2f}|{max(1, int(layers))}|{mindist_pts}"

    def _load_optuna_and_shap(self):
        """Betölti az aktív instrumentumhoz tartozó Optuna biztonsági küszöböket és SHAP feature rangsort."""
        sym = self.symbol
        opt_p = f"/data/LGBM_copilot/models/optuna_safety_{sym}.json"
        shp_p = f"/data/LGBM_copilot/models/shap_features_{sym}.json"
        self.optuna_safety = {
            "wrong_dir_cut_usd": 0.45,
            "hard_max_loss_usd": 1.80,
            "rtt_vel_mult": 1.60,
            "opp_skew_mult": 1.65,
            "min_chart_prob": 65,
        }
        if os.path.exists(opt_p):
            try:
                with open(opt_p, "r", encoding="utf-8") as f:
                    self.optuna_safety.update(json.load(f))
            except Exception:
                pass

        self.shap_top_features = []
        if os.path.exists(shp_p):
            try:
                with open(shp_p, "r", encoding="utf-8") as f:
                    self.shap_top_features = json.load(f).get("top_features", [])
            except Exception:
                pass

    def _write_telemetry(self, now_ts: float):
        """Élő telemetria írása a Copilot Panel Online Tanulás & Állapot Monitor számára."""
        if now_ts - self._last_telemetry_ts < 1.0:
            return
        self._last_telemetry_ts = now_ts
        rl_st = getattr(self, "_current_rl_state", {}) or {}
        if self.online_rl is not None:
            upd = int(getattr(self.online_rl, "updates_count", 0))
            eps = float(getattr(self.online_rl, "epsilon", 0.18))
            reg = int(getattr(self.online_rl, "current_regime", 0))
        else:
            upd, eps, reg = 0, 0.0, 0

        rew_h = self.rl_reward_history[-20:]
        avg_rew = float(np.mean(rew_h)) if rew_h else 0.0
        if len(rew_h) >= 6:
            first_h = float(np.mean(rew_h[: len(rew_h) // 2]))
            second_h = float(np.mean(rew_h[len(rew_h) // 2 :]))
            rew_trend = (
                "FEJLŐDIK"
                if second_h > first_h + 0.05
                else ("ROMLIK" if second_h < first_h - 0.05 else "STABIL")
            )
        else:
            rew_trend = "TANUL"

        sp = self.last_state_pred or {}
        buys_l = [p for p in self.live_positions if p["type"] == "BUY"]
        sells_l = [p for p in self.live_positions if p["type"] == "SELL"]
        buys_n = len(buys_l)
        sells_n = len(sells_l)
        buy_pl_t = round(sum(float(p["pnl_usd"]) for p in buys_l), 2)
        sell_pl_t = round(sum(float(p["pnl_usd"]) for p in sells_l), 2)
        mcts_d = getattr(self, "mcts_decision", {}) or {}
        meta_p = {}
        try:
            from qwen_meta_controller import QwenMetaController as _QMC_T

            meta_p = _QMC_T.read_shared_policy(self.symbol, max_age_sec=60.0) or {}
        except Exception:
            meta_p = {}
        payload = {
            "timestamp": now_ts,
            "symbol": self.symbol,
            "trading_enabled": bool(self.copilot_cfg.trading_enabled),
            "chart_state": sp.get("state", self.last_smc_bias),
            "chart_dir": sp.get("direction", "WAIT"),
            "chart_prob": int(sp.get("probability", 50)),
            "target_name": sp.get("target_name", "—"),
            "target_price": float(sp.get("target_price", 0.0)),
            "delta": float(sp.get("delta", 0.0)),
            "rl_updates": upd,
            "rl_epsilon": round(eps, 3),
            "rl_arm": int(rl_st.get("arm", 1)),
            "rl_regime": reg,
            "rl_last_reward": round(float(rew_h[-1]), 3) if rew_h else 0.0,
            "rl_avg_reward": round(avg_rew, 3),
            "rl_reward_trend": rew_trend,
            "rl_arm_name": str(rl_st.get("arm_name", "—")),
            "rl_win_prob": round(float(rl_st.get("win_prob", 0.5)) * 100.0, 1),
            "rl_exp_rew": round(float(rl_st.get("exp_rew", 0.0)), 3),
            "gym_ppo_active": bool(self.gym_ppo is not None),
            "gym_tp_cap": round(float(getattr(self, "_gym_tp_cap", 0.0) or 0.0), 2),
            "gym_allow_new": bool(getattr(self, "_gym_allow_new", True)),
            "hmm_block_new": bool(getattr(self, "_hmm_block_new", False)),
            "hmm_block_reason": str(getattr(self, "_hmm_block_reason", "")),
            "nn_ob_use_in_decisions": bool(
                getattr(self.copilot_cfg, "nn_ob_use_in_decisions", False)
            ),
            "sl_duelist_mode": bool(
                getattr(self.copilot_cfg, "sl_duelist_mode", False)
            ),
            "wingman_mode": bool(getattr(self.copilot_cfg, "wingman_mode", False)),
            "btc_chain_enabled": bool(
                getattr(self, "btc_fa_lgbm_mcts_chain", None) is not None
                and bool(getattr(self.copilot_cfg, "btc_fa_lgbm_mcts_enabled", True))
            ),
            "spread": round(float(getattr(self, "spread", 0.0) or 0.0), 2),
            "smc_bias": str(getattr(self, "last_smc_bias", "NEUTRAL")),
            "smc_polars": {
                "signal": str(getattr(self, "last_polars_pred", {}).get("signal", "—")),
                "conf": float(
                    getattr(self, "last_polars_pred", {}).get("confidence", 0.0)
                ),
            },
            "auto_sizing": {
                "max_pos": int(getattr(self, "_auto_max_pos", 10)),
                "rings": int(getattr(self, "_auto_rings", 4)),
                "dist_mult": round(float(getattr(self, "_auto_dist_mult", 1.0)), 2),
            },
            "profit_break_left_s": max(
                0, int(getattr(self, "_profit_break_until", 0.0) - now_ts)
            ),
            "mcts": {
                "action": str(mcts_d.get("best_action", "HOLD")),
                "raw_action": str(
                    mcts_d.get("raw_action", mcts_d.get("best_action", "HOLD"))
                ),
                "veto": bool(mcts_d.get("veto_counter", False)),
                "prune": bool(mcts_d.get("prune_counter", False)),
                "prune_n": len(mcts_d.get("prune_tickets", []) or []),
                "cvar95": round(float(mcts_d.get("cvar95", 0.0)), 2),
                "latency_ms": round(float(mcts_d.get("latency_ms", 0.0)), 2),
            },
            "human_rl_feedback": dict(getattr(self, "_last_human_fb_ack", {}) or {}),
            "duelist": (
                {
                    "enabled": bool(getattr(self.copilot_cfg, "duelist_enabled", True)),
                    "ready": bool(getattr(self.tactical_duelist, "ready", False)),
                    "auto_basket_close": bool(
                        getattr(self.copilot_cfg, "auto_basket_close", True)
                    ),
                    "abandon_early_enabled": bool(
                        getattr(self.copilot_cfg, "abandon_early_enabled", True)
                    ),
                    "action": str(
                        self.tactical_duelist.last_decision.get("action", "WAIT_HOLD")
                    ),
                    "sig_dir": int(
                        self.tactical_duelist.last_decision.get("sig_dir", 0)
                    ),
                    "edge_signed": float(
                        self.tactical_duelist.last_decision.get("edge_signed", 0.0)
                    ),
                    "value": float(
                        self.tactical_duelist.last_decision.get("value", 0.0)
                    ),
                    "probs": list(
                        self.tactical_duelist.last_decision.get(
                            "probs", [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                        )
                    ),
                    "ch_lo": float(
                        self.tactical_duelist.last_decision.get("ch_lo", 0.0)
                    ),
                    "ch_hi": float(
                        self.tactical_duelist.last_decision.get("ch_hi", 0.0)
                    ),
                    "df_14": float(
                        self.tactical_duelist.last_decision.get("df_14", 0.0)
                    ),
                    "raw_delta": float(
                        self.tactical_duelist.last_decision.get("raw_delta", 50.0)
                    ),
                    "comp_score": float(
                        self.tactical_duelist.last_decision.get("comp_score", 0.0)
                    ),
                    "all_aligned": bool(
                        self.tactical_duelist.last_decision.get("all_aligned", False)
                    ),
                    "regime": str(
                        self.tactical_duelist.last_decision.get("regime", "BOX_SCALP")
                    ),
                    "rally_score": float(
                        self.tactical_duelist.last_decision.get("rally_score", 0.0)
                    ),
                    "box_pos": float(
                        self.tactical_duelist.last_decision.get("box_pos", 0.0)
                    ),
                    "rl": self.tactical_duelist.get_rl_stats(),
                }
                if getattr(self, "tactical_duelist", None) is not None
                else {
                    "enabled": False,
                    "ready": False,
                    "action": "OFF",
                    "auto_basket_close": bool(
                        getattr(self.copilot_cfg, "auto_basket_close", True)
                    ),
                    "abandon_early_enabled": bool(
                        getattr(self.copilot_cfg, "abandon_early_enabled", True)
                    ),
                }
            ),
            "live_indicators": dict(getattr(self, "live_indicators", {})),
            "tra_tcn": (
                {
                    "consensus": str(
                        (self._read_advisor_tra_tcn() or {}).get("consensus", "—")
                    ),
                    "p_long": round(
                        float((self._read_advisor_tra_tcn() or {}).get("p_long", 0.0))
                        * 100.0,
                        1,
                    ),
                    "p_short": round(
                        float((self._read_advisor_tra_tcn() or {}).get("p_short", 0.0))
                        * 100.0,
                        1,
                    ),
                }
            ),
            "meta": {
                "engine": str(getattr(self.copilot_cfg, "meta_engine", "meta_nn_hmm")),
                "source": str(meta_p.get("source", "default")),
                "dir": str(meta_p.get("dir", "BOTH")),
                "run": bool(meta_p.get("run", True)),
                "add_allowed": bool(meta_p.get("add_allowed", True)),
                "risk_mult": round(float(meta_p.get("risk_mult", 1.0)), 2),
                "regime": str(meta_p.get("regime", "—")),
                "reason": str(meta_p.get("reason", ""))[:80],
            },
            "meta_playbook": dict(getattr(self, "_last_meta_pb", {}) or {}),
            "mcts_tactic": dict(getattr(self, "_last_mcts_plan", {}) or {}),
            "wingman": dict(getattr(self, "_last_wingman_state", {}) or {}),
            "btc_fa_lgbm_mcts": dict(
                getattr(self, "_last_btc_chain_telemetry", {}) or {}
            ),
            "sl_human_events": int(self.sl_human_events),
            "ema_rtt_ms": round(float(self.as_bait.ema_rtt) * 1000.0, 1),
            "wrong_dir_closed": int(self.wrong_dir_closed_count),
            "safety_cuts": int(self.safety_cuts_count),
            "wrong_dir_penalty": round(float(self.wrong_dir_penalty_total), 2),
            "pullback_entries": int(getattr(self.as_bait, "pullback_count", 0)),
            "realized_bank": round(float(self.realized_grid_bank), 2),
            "balance": round(float(self.account_balance), 2),
            "equity": round(float(self.account_equity), 2),
            "balance_pl": round(float(self.balance_pl), 2),
            "balance_peak": round(float(self.balance_peak), 2),
            "balance_dd": round(float(self.balance_dd), 2),
            "balance_trend": self.balance_trend,
            "equity_peak": round(float(self.equity_peak), 2),
            "equity_dd": round(float(self.equity_dd), 2),
            "equity_dd_pct": round(float(self.equity_dd_pct), 2),
            "balance_guard_active": bool(self.balance_guard_active),
            "session_pl": round(float(self.session_pl), 2),
            "session_peak_pl": round(float(self.session_peak_pl), 2),
            "session_pl_trend": self.session_pl_trend,
            "effective_basket_tp": round(float(self.effective_basket_tp), 2),
            "effective_ind_tp": round(float(self.effective_ind_tp), 2),
            "open_pos": int(self.open_positions_count),
            "buy_count": buys_n,
            "sell_count": sells_n,
            "buy_pl": buy_pl_t,
            "sell_pl": sell_pl_t,
            "net_pl": round(float(self.total_pos_profit), 2),
            "live_pendings": [
                {
                    "ticket": int(o.get("ticket", 0)),
                    "order_kind": str(o.get("order_kind", "")),
                    "price": round(
                        float(o.get("price", 0.0)), 5 if "EUR" in self.symbol else 2
                    ),
                    "lot": round(float(o.get("lot", self.lot_size)), 2),
                    "dist": round(
                        (
                            float(o.get("price", 0.0))
                            - float(self.last_ask or self.last_bid or 0.0)
                            if str(o.get("order_kind", ""))
                            in ("SELL_LIMIT", "BUY_STOP")
                            else float(o.get("price", 0.0))
                            - float(self.last_bid or self.last_ask or 0.0)
                        ),
                        5 if "EUR" in self.symbol else 2,
                    ),
                }
                for o in (self.live_pendings or [])[:12]
            ],
            "shap_top_features": self.shap_top_features[:4],
            "optuna_params": self.optuna_safety,
        }
        for fname in (
            f"copilot_telemetry_{self.symbol}.json",
            "copilot_telemetry.json",
        ):
            p = os.path.join("/data/LGBM_copilot/state", fname)
            try:
                with open(p + ".tmp", "w", encoding="utf-8") as f:
                    json.dump(payload, f)
                os.replace(p + ".tmp", p)
            except Exception:
                pass
        if now_ts - getattr(self, "_last_decision_log_ts", 0.0) >= 5.0:
            self._last_decision_log_ts = now_ts
            cur_v_l, _, cur_sig_l = (
                self.as_bait.compute_micro_kinematics()
                if self.strategy_mode == "as_bait"
                else (0.0, 0.0, 0.0)
            )
            snap = {
                "type": "snap",
                "ts": round(now_ts, 1),
                "sym": self.symbol,
                "bid": round(self.last_bid, 2),
                "spr": round(self.spread, 3),
                "vel": round(cur_v_l, 3),
                "sigma": round(cur_sig_l, 3),
                "ppo": {
                    "active": bool(self.gym_ppo is not None),
                    "arm": payload.get("rl_arm_name"),
                    "tp_cap": payload.get("gym_tp_cap"),
                    "allow_new": payload.get("gym_allow_new"),
                },
                "hmm": {
                    "state": getattr(self.tick_hmm, "state", "?")
                    if hasattr(self, "tick_hmm")
                    else "?",
                    "blk": payload.get("hmm_block_new"),
                    "rsn": payload.get("hmm_block_reason"),
                },
                "mcts": {
                    **payload.get("mcts", {}),
                    "bias": self.mtf_drift.get("bias"),
                    "str": self.mtf_drift.get("strength"),
                },
                "bait": {
                    "rtt_ms": payload.get("ema_rtt_ms"),
                    "pulls": getattr(self.as_bait, "pull_count", 0),
                    "shuf": getattr(self.as_bait, "shuffle_count", 0),
                    "in_flt": len(getattr(self.as_bait, "in_flight_mods", {})),
                },
                "meta": payload.get("meta"),
                "auto": payload.get("auto_sizing"),
                "pos": payload.get("open_pos"),
                "pend": len(self.live_pendings),
                "net_pl": payload.get("net_pl"),
                "eq_dd": payload.get("equity_dd"),
                "bal_pl": payload.get("balance_pl"),
                "bank": payload.get("realized_bank"),
            }
            self._log_decision_event("snap", snap, now_ts)

    def _log_decision_event(self, event_type: str, data: dict, now_ts: float = None):
        if os.environ.get("COPILOT_OFFLINE_EVAL") == "1":
            return
        try:
            t = time.time() if now_ts is None else now_ts
            sym_clean = self.symbol.replace("-Z", "")
            log_p = f"/data/LGBM_copilot/logs/copilot_decisions_{sym_clean}.jsonl"
            os.makedirs(os.path.dirname(log_p), exist_ok=True)
            rec = {"ts": round(t, 2), "sym": sym_clean, "type": event_type, **data}
            with open(log_p, "a", encoding="utf-8") as df:
                df.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _log_decision_block(self, reason: str, cmd: str, now_ts: float):
        op = cmd.split("|")[0] if cmd else ""
        key = f"{reason}:{op}"
        if now_ts - self._last_block_log_ts.get(key, 0.0) < 5.0:
            return
        self._last_block_log_ts[key] = now_ts
        self._log_decision_event("block", {"reason": reason, "cmd": cmd}, now_ts)
        logger.info(f"⛔ [BLOKK: {reason}] {cmd}")

    def _update_session_pl_and_tp(self, now_ts: float):
        """Számla-egyenleg (Balance + Equity) és Session P&L pálya követése + dinamikus TP számítás."""
        if self.account_balance > 0.0:
            if self.session_start_balance <= 0.0:
                self.session_start_balance = self.account_balance
            if self.balance_peak <= 0.0:
                self.balance_peak = self.account_balance
            self.balance_pl = round(
                self.account_balance - self.session_start_balance, 2
            )
            if self.account_balance > self.balance_peak:
                self.balance_peak = self.account_balance
                self._pending_extra_reward += 0.6
            self.balance_dd = round(
                max(0.0, self.balance_peak - self.account_balance), 2
            )
            delta_b = self.balance_pl - self.balance_pl_prev
            self.balance_pl_prev = self.balance_pl
            self.balance_pl_ema = 0.85 * self.balance_pl_ema + 0.15 * delta_b
            if self.balance_pl_ema > 0.02:
                self.balance_trend = "NÖVEKSZIK"
            elif self.balance_pl_ema < -0.02:
                self.balance_trend = "CSÖKKEN"
            else:
                self.balance_trend = "STABIL"

        if self.account_equity > 0.0:
            if self.session_start_equity <= 0.0:
                self.session_start_equity = self.account_equity
            if self.equity_peak <= 0.0:
                self.equity_peak = self.account_equity
            self.equity_peak = max(self.equity_peak, self.account_equity)
            self.equity_dd = round(max(0.0, self.equity_peak - self.account_equity), 2)
            self.equity_dd_pct = round(
                (self.equity_dd / self.equity_peak) * 100.0
                if self.equity_peak > 0.0
                else 0.0,
                3,
            )
            self.session_pl = round(self.account_equity - self.session_start_equity, 2)
            if self.session_pl > self.session_peak_pl:
                self.session_peak_pl = self.session_pl
                self._pending_extra_reward += 0.5
            delta_s = self.session_pl - self.session_pl_prev
            self.session_pl_prev = self.session_pl
            self.session_pl_ema = 0.85 * self.session_pl_ema + 0.15 * delta_s
            if self.session_pl_ema > 0.03:
                self.session_pl_trend = "NÖVEKSZIK"
            elif self.session_pl_ema < -0.03:
                self.session_pl_trend = "CSÖKKEN"
            else:
                self.session_pl_trend = "STABIL"

        if (
            self.open_positions_count == 0
            and self.account_balance > 0.0
            and self.balance_pl >= 0.0
        ):
            _flat_eq = max(self.account_equity, self.account_balance)
            if self.equity_peak > _flat_eq:
                self.equity_peak = _flat_eq
                self.equity_dd = 0.0
        is_micro_acc = 0 < (self.account_equity or self.account_balance) <= 300.0
        eq_dd_lim = 3.0 if is_micro_acc else 40.0
        bal_pl_lim = -2.0 if is_micro_acc else -25.0
        self.balance_guard_active = (
            self.equity_dd >= eq_dd_lim
            or self.balance_dd >= eq_dd_lim
            or self.balance_pl <= bal_pl_lim
        )

        if now_ts - self._last_dyn_tp_ts < 2.0:
            return
        self._last_dyn_tp_ts = now_ts

        cfg_tp = float(self.copilot_cfg.basket_tp)
        if cfg_tp <= 0.0:
            self.effective_basket_tp = 999999.0
            self.effective_ind_tp = 0.15
            return

        is_micro = 0 < self.account_equity <= 300.0
        cap_scale = float(self.copilot_cfg.max_pos) * max(
            0.01, float(self.copilot_cfg.lot_min)
        )
        base_tp = (
            min(cfg_tp, max(0.60, cap_scale * 8.0))
            if is_micro
            else min(cfg_tp, max(1.50, cap_scale * 18.0))
        )

        rl_st = getattr(self, "_current_rl_state", {}) or {}
        arm = int(rl_st.get("arm", 1))
        win_p = float(rl_st.get("win_prob", 0.50))
        arm_mult = 0.85 if arm == 0 else (0.75 if arm == 2 else 1.00)
        win_mult = 1.15 if win_p >= 0.55 else (0.85 if win_p <= 0.42 else 1.00)

        dd_from_peak = self.session_peak_pl - self.session_pl
        if self.session_pl_trend == "NÖVEKSZIK" and dd_from_peak < (
            0.30 if is_micro else 1.50
        ):
            trend_mult = 1.18
            ind_tp = 0.24
        elif self.session_pl_trend == "CSÖKKEN" or dd_from_peak >= (
            0.60 if is_micro else 3.00
        ):
            trend_mult = 0.72
            ind_tp = 0.12
        else:
            trend_mult = 1.00
            ind_tp = 0.16

        min_floor = 0.50 if is_micro else 2.50
        sess_reg = self._get_session_regime()
        if sess_reg["regime"] == "DEAD_SESSION" or sess_reg["is_tight_box"]:
            min_floor = 0.50 if is_micro else 0.90
        # Felhasználói Kosár TP ($) SZÓ SZERINT érvényesül — soha nem írjuk felül felfelé (pl. $1.00 -> $2.50)!
        new_tp = round(cfg_tp, 2)
        if abs(new_tp - self.effective_basket_tp) >= 0.05:
            logger.info(
                f"🎯 [KOSÁR TP] Panel célár aktív: ${self.effective_basket_tp:.2f} ➔ ${new_tp:.2f} | "
                f"Időzóna: {sess_reg['regime']} (Box:{sess_reg['box_range']:.2f}$) | "
                f"Egyedi TP: ${ind_tp:.2f} | Session P&L: ${self.session_pl:+.2f} ({self.session_pl_trend})"
            )
        self.effective_basket_tp = new_tp
        self.effective_ind_tp = ind_tp

    def _get_session_regime(self) -> dict:
        """CET időzóna (Killzone vs Dead-Session) + 60 perces Bunker-doboz tömörödés detektálása."""
        now_cet = datetime.now()
        hm = now_cet.hour + now_cet.minute / 60.0
        if 8.0 <= hm < 12.0:
            regime, tp_mult, tp_cap, allow_trail = "KILLZONE_LONDON", 1.10, None, True
        elif 14.0 <= hm < 18.5:
            regime, tp_mult, tp_cap, allow_trail = "KILLZONE_NY", 1.20, None, True
        elif hm >= 21.5 or hm < 7.0:
            regime, tp_mult, tp_cap, allow_trail = "DEAD_SESSION", 0.65, 2.38, False
        else:
            regime, tp_mult, tp_cap, allow_trail = "NORMAL", 0.85, None, False

        box_range = 999.0
        if len(self.bars) >= 30:
            win = self.bars[-60:]
            hi = max(float(b.get("high", 0.0)) for b in win)
            lo = min(float(b.get("low", 0.0)) for b in win)
            if hi > lo > 0:
                box_range = round(hi - lo, 2)
        box_thr = (
            250.0
            if "BTC" in self.symbol
            else (0.0020 if ("EUR" in self.symbol or "GBP" in self.symbol) else 6.5)
        )
        is_tight_box = box_range <= box_thr
        if is_tight_box:
            tp_cap = 1.05 if regime == "DEAD_SESSION" else min(tp_cap or 1.60, 1.60)
            allow_trail = False
        return {
            "regime": regime,
            "tp_mult": tp_mult,
            "tp_cap": tp_cap,
            "allow_trail": allow_trail,
            "is_tight_box": is_tight_box,
            "box_range": box_range,
        }

    def _refresh_btc_academy_signals(self, now_ts: float | None = None) -> dict | None:
        """BTCUSD esetén élő Academy TCN v3 + Kauzális SMC v1 + HMM v2.1/Tremor jelek ráültetése."""
        if not getattr(getattr(self, "as_bait", None), "is_btc", False):
            return None
        now_r = float(now_ts if now_ts is not None else time.time())
        try:
            from wingman_academy.copilot_radar_bridge import get_default_copilot_academy_feed

            bid = float(getattr(self, "last_bid", 0.0) or 0.0)
            ask = float(getattr(self, "last_ask", 0.0) or 0.0)
            bars_1m = list(getattr(self, "bars", ()) or ())
            cur_bar = getattr(self, "current_bar", None)
            ov = get_default_copilot_academy_feed().get_overlay(
                symbol=self.symbol,
                bars_1m=bars_1m,
                current_bar=cur_bar,
                bid=bid,
                ask=ask,
                now_ts=now_r,
            )
            if not ov:
                return None
            tra_tcn = ov.get("tra_tcn")
            if isinstance(tra_tcn, dict):
                self._cached_tra_tcn = tra_tcn
                self._last_tra_tcn_read_ts = now_r
            if ov.get("smc_bias") in ("BULLISH", "BEARISH", "NEUTRAL"):
                self.last_smc_bias = ov["smc_bias"]
            if isinstance(ov.get("polars_pred"), dict):
                self.last_polars_pred = ov["polars_pred"]
            if isinstance(ov.get("state_pred"), dict):
                self.last_state_pred = ov["state_pred"]
            hmm_ov = ov.get("hmm_overlay") or {}
            self._academy_hmm_anom = float(hmm_ov.get("anom_score", 0.0) or 0.0)
            c3_ov = ov.get("consensus_3way")
            self._academy_consensus_3way = c3_ov if isinstance(c3_ov, dict) else None
            p_ov = ov.get("patch_itf")
            self._academy_patch_itf = p_ov if isinstance(p_ov, dict) else None
            c4_ov = ov.get("c4_path")
            self._academy_c4_path = c4_ov if isinstance(c4_ov, dict) else None
            smc_ov = ov.get("smc_ctx_overlay") or {}
            ctx = dict(getattr(self, "last_smc_ctx", None) or {})
            if isinstance(c3_ov, dict) and c3_ov.get("code"):
                ctx["consensus_3way_code"] = str(c3_ov["code"])
                ctx["consensus_3way_votes"] = int(c3_ov.get("votes", 0) or 0)
            if isinstance(c4_ov, dict) and c4_ov.get("ready"):
                ctx["c4_path_dir"] = int(c4_ov.get("dir", 0) or 0)
                ctx["c4_p_tb_avg"] = float(c4_ov.get("p_tb_avg", 0.5) or 0.5)
            if "zone_imb" in smc_ov:
                ctx["zone_imb"] = float(smc_ov["zone_imb"])
            if "sweep_dir" in smc_ov:
                ctx["sweep_dir"] = float(smc_ov["sweep_dir"])
            bb = smc_ov.get("bull_bot")
            bt = smc_ov.get("bear_top")
            if bb is not None and bt is not None and float(bt) > float(bb) + 40.0:
                ctx["box_lo"] = float(bb)
                ctx["box_hi"] = float(bt)
                ctx["box_low"] = float(bb)
                ctx["box_high"] = float(bt)
            if smc_ov.get("atr_5m") is not None and float(smc_ov["atr_5m"]) > 0.0:
                ctx["atr_5m"] = float(smc_ov["atr_5m"])
            self.last_smc_ctx = ctx
            return ov
        except Exception:
            return None

    def _read_advisor_tra_tcn(self) -> dict | None:
        """Kiolvassa az Advisor GPU TRA-TCN (vagy BTC-n a friss Academy TCN v3) együttes jelzését."""
        now_r = time.time()
        is_btc = bool(getattr(getattr(self, "as_bait", None), "is_btc", False))
        max_age = 15.0 if is_btc else 90.0
        if now_r - getattr(self, "_last_tra_tcn_read_ts", 0.0) < 2.0:
            cached = getattr(self, "_cached_tra_tcn", None)
            if cached is None or (now_r - float(cached.get("ts", 0.0) or 0.0)) <= max_age:
                return cached
        self._last_tra_tcn_read_ts = now_r
        p_tcn = f"/data/LGBM_copilot/state/tra_tcn_policy_{self.symbol}.json"
        try:
            if os.path.exists(p_tcn):
                with open(p_tcn, "r") as f:
                    d = json.load(f)
                if now_r - float(d.get("ts", 0.0)) <= max_age:
                    self._cached_tra_tcn = d
                    return d
        except Exception:
            pass
        if is_btc:
            ov = self._refresh_btc_academy_signals(now_r)
            if ov and isinstance(ov.get("tra_tcn"), dict):
                return ov["tra_tcn"]
        self._cached_tra_tcn = None
        return None

    def _resolve_gym_ppo_path(self, use_btc_override: bool = False) -> str:
        """Kiválasztja a legújabb BTC Twin PPO vagy az instrumentum natív Gym PPO modelljét."""
        if use_btc_override or ("BTC" in self.symbol.upper()):
            _twin_btc = "/data/LGBM_copilot/models/btc_asbait_gym_ppo_twin.zip"
            if os.path.exists(_twin_btc):
                return _twin_btc
            return "/data/LGBM_copilot/models/btc_asbait_gym_ppo.zip"
        return f"/data/LGBM_copilot/models/{self.symbol.lower().replace('-z', '')}_asbait_gym_ppo.zip"

    def _trigger_arena_loss_reset(self, now_ts: float) -> bool:
        """Ha a bot pozícióinak lebegője eléri az arena_reset_loss küszöböt (pl. -$10), csak a bot köreit zárja (kézi pozíciókat békén hagyja!)."""
        if bool(getattr(self.copilot_cfg, "manual_exit_only", False)):
            return False
        reset_lim = float(getattr(self.copilot_cfg, "arena_reset_loss", 0.0))
        if not (
            reset_lim < 0
            and self.open_positions_count >= 1
            and (now_ts - getattr(self, "_last_basket_close_ts", 0.0) >= 2.5)
        ):
            return False

        _bot_open = getattr(self, "_bot_opened_tickets", set())
        bot_pos = [p for p in self.live_positions if int(p["ticket"]) in _bot_open]
        manual_pos = [
            p for p in self.live_positions if int(p["ticket"]) not in _bot_open
        ]
        if manual_pos:
            if not bot_pos:
                return False
            loss_snap = float(sum(float(p.get("pnl_usd", 0.0)) for p in bot_pos))
            pos_snap = len(bot_pos)
            if loss_snap > reset_lim:
                return False
        else:
            loss_snap = float(self.total_pos_profit)
            pos_snap = int(self.open_positions_count)
            if loss_snap > reset_lim:
                return False

        self._last_basket_close_ts = now_ts
        self._pending_sweep_until_ts = max(
            float(getattr(self, "_pending_sweep_until_ts", 0.0) or 0.0), now_ts + 20.0
        )
        if manual_pos:
            self._cancel_all_live_pendings("ARENA_SL_RESET")
            time.sleep(0.01)
            for _bp_r in bot_pos:
                self.send_ea_command(f"CLOSE_POS|{int(_bp_r['ticket'])}")
                time.sleep(0.02)
        else:
            # 0 ms késleltetés: CEASE_FIRE először, majd maradék pendingek törlése!
            self.send_ea_command("CEASE_FIRE")
            time.sleep(0.01)
            self._cancel_all_live_pendings("ARENA_SL_RESET")

        sl_pen = min(30.0, abs(loss_snap) * 3.2 + 0.75 * (abs(loss_snap) ** 1.4))
        self._pending_extra_reward -= sl_pen
        self.wrong_dir_penalty_total += sl_pen
        self.safety_cuts_count += 1
        logger.info(
            f"🏁 [KOSÁR SL RESET ${reset_lim:.2f}] Bot lebegő: ${loss_snap:.2f} <= ${reset_lim:.2f} "
            f"({pos_snap} bot poz, {len(manual_pos)} kézi érintetlen) → RL büntetés: -{sl_pen:.2f} | EQ: ${self.account_equity:,.2f}"
        )
        self._log_decision_event(
            "close",
            {
                "reason": "ARENA_SL_RESET",
                "n_pos": pos_snap,
                "manual_kept": len(manual_pos),
                "pnl_usd": round(loss_snap, 2),
                "rl_pen": round(sl_pen, 2),
            },
            now_ts,
        )
        self.grid55_deployed = False
        self.realized_grid_bank = 0.0
        self._basket_trail_active = False
        self._basket_trail_peak = 0.0
        self._basket_trail_start_bal = 0.0
        self._basket_trail_below_since = 0.0
        self._btc_basket_min_pl = 0.0
        self._live_minus_since = None
        self.closed_tickets_cooldown.clear()
        if self._is_btc_fa_lgbm_mcts_active():
            try:
                self.btc_fa_lgbm_mcts_chain.on_episode_closed(
                    realized_pnl_usd=loss_snap,
                    max_dd_usd=abs(loss_snap),
                    source="ARENA_SL_RESET",
                    rl_enabled=bool(getattr(self.copilot_cfg, "rl_enabled", True)),
                )
            except Exception:
                pass
        _duel = getattr(self, "tactical_duelist", None)
        _sl_peak = max(
            float(loss_snap), float(getattr(self, "_basket_trail_peak", 0.0))
        )
        if _duel is not None:
            _duel.on_round_closed(
                realized_pnl_usd=loss_snap,
                peak_pnl_usd=_sl_peak,
                source="ARENA_SL_RESET",
                now_ts=now_ts,
                rl_enabled=bool(getattr(self.copilot_cfg, "rl_enabled", True)),
            )
            _duel.ticket_peak_pnl.clear()
            if hasattr(_duel, "ticket_minus_since"):
                _duel.ticket_minus_since.clear()
            _duel.cooldown_until = max(_duel.cooldown_until, now_ts + 25.0)
        self._post_round_wait_until = now_ts + 3.0
        self.last_signal_time = now_ts
        return True

    def _active_model_display_name(self) -> str:
        """Visszaadja az aktív végrehajtó modell pontos nevét a panel/ACK számára."""
        if (
            self._is_btc_fa_lgbm_mcts_active()
            and self.btc_fa_lgbm_mcts_chain is not None
        ):
            has_sig = (
                getattr(
                    self.btc_fa_lgbm_mcts_chain.commander, "sigint_pb_booster", None
                )
                is not None
            )
            return (
                "btc_fa_lgbm_mcts_commander.pkl [62-dim Dual-Head SIGINT]"
                if has_sig
                else "btc_fa_lgbm_mcts_commander.pkl [62-dim]"
            )
        m_name = (
            os.path.basename(self.online_rl.active_nn_path)
            if getattr(self, "online_rl", None)
            else ""
        )
        if bool(getattr(self.copilot_cfg, "use_btc_model", False)):
            return f"BTC_TWIN:{m_name}" if m_name else "BTC_TWIN"
        return m_name

    def _is_btc_fa_lgbm_mcts_active(self) -> bool:
        """True, ha kizárólag BTCUSD alatt a Fa-LGBM Parancsnok + BTC Taktikai MCTS lánc aktív."""
        return bool(
            self.as_bait.is_btc
            and getattr(self, "btc_fa_lgbm_mcts_chain", None) is not None
            and bool(getattr(self.copilot_cfg, "btc_fa_lgbm_mcts_enabled", True))
        )

    def _is_duelist_sole_ctrl(self) -> bool:
        """True, ha as_bait módban a Tactical Duelist vagy a BTC Fa-LGBM+MCTS lánc kizárólagos felügyelete aktív."""
        if self._is_btc_fa_lgbm_mcts_active():
            return True
        if getattr(self.copilot_cfg, "use_btc_model", False):
            return False
        return bool(
            self.strategy_mode == "as_bait"
            and getattr(self.copilot_cfg, "duelist_enabled", True)
            and getattr(getattr(self, "tactical_duelist", None), "ready", False)
        )

    def _can_open_pursuit_market(
        self,
        off_dir: int,
        px_s: float,
        atr_w: float,
        bid: float,
        ask: float,
        own_only: bool = False,
    ) -> bool:
        """Ésszerű üldözési feltétel: min. táv minden azonos irányú pozíciótól + pozitív árelőrehaladás (nincs lefelé átlagolás!)."""
        if off_dir == 0:
            return False
        side_s = "BUY" if off_dir == 1 else "SELL"
        ref_e = ask if off_dir == 1 else bid
        bot_open = getattr(self, "_bot_opened_tickets", set())
        same_pos = [
            p
            for p in self.live_positions
            if p["type"] == side_s and ((not own_only) or int(p["ticket"]) in bot_open)
        ]
        min_gap = max(0.55 * px_s, min(1.30 * px_s, 0.50 * atr_w))
        if any(abs(ref_e - float(p["price"])) < min_gap for p in same_pos):
            return False
        if same_pos:
            if off_dir == 1:
                front_px = max(float(p["price"]) for p in same_pos)
                if (ref_e - front_px) < 0.35 * px_s:
                    return False
            else:
                front_px = min(float(p["price"]) for p in same_pos)
                if (front_px - ref_e) < 0.35 * px_s:
                    return False
        return True

    def _plan_pursuit_pending_cmd(
        self,
        off_dir: int,
        pursuit_ok: bool,
        mfi_exhausted: bool,
        off_side_pl: float,
        sup_d: float,
        px_s: float,
        atr_w: float,
        dec_d: int,
        bid: float,
        ask: float,
        d_lot: float,
        own_pend_list: list,
        max_tot_pends: int = 25,
    ):
        """Megtervezi a következő támogatott pending fokot (akár 10 saját pending: 1 kitörő STOP + lépcsős visszahúzó LIMIT-ek)."""
        if off_dir == 0 or len(self.live_pendings) >= max_tot_pends:
            return None
        max_own = self._eff_max_pend() if pursuit_ok else (max(5, self._eff_max_pend()) if off_side_pl >= 0.25 else 2)
        sup_k = "BUY_LIMIT" if off_dir == 1 else "SELL_LIMIT"
        brk_k = "BUY_STOP" if off_dir == 1 else "SELL_STOP"
        own_off = [o for o in own_pend_list if o.get("order_kind") in (sup_k, brk_k)]
        if len(own_off) >= max_own:
            return None

        def _collides(cpx: float) -> bool:
            return any(
                abs(float(oo.get("price", 0.0)) - cpx) < 0.45 * px_s
                for oo in self.live_pendings
            )

        if (
            pursuit_ok
            and (not mfi_exhausted)
            and not any(o.get("order_kind") == brk_k for o in own_off)
        ):
            brk_d = min(1.60 * px_s, max(0.75 * px_s, 0.65 * atr_w))
            brk_px = round((ask + brk_d) if off_dir == 1 else (bid - brk_d), dec_d)
            if not _collides(brk_px):
                return f"{brk_k}|{brk_px:.{dec_d}f}|{d_lot:.2f}"

        step_k = max(0.55 * px_s, min(1.10 * px_s, 0.55 * atr_w))
        start_k = 1 if any(o.get("order_kind") == sup_k for o in own_off) else 0
        for k in range(start_k, 10):
            kd = sup_d + k * step_k
            kpx = round((bid - kd) if off_dir == 1 else (ask + kd), dec_d)
            if not _collides(kpx):
                return f"{sup_k}|{kpx:.{dec_d}f}|{d_lot:.2f}"
        return None

    def _cancel_pursuit_breakout_pends(
        self, off_dir: int, own_pend_list: list, now_ts: float
    ) -> int:
        """Visszavonja az üldöző STOP pendinget, ha a konfluencia megtörik vagy HMM sokk jön."""
        if off_dir == 0:
            return 0
        brk_k = "BUY_STOP" if off_dir == 1 else "SELL_STOP"
        n_c = 0
        for o in own_pend_list:
            if o.get("order_kind") == brk_k:
                tk = int(o.get("ticket", 0))
                if (now_ts - self.closed_tickets_cooldown.get(tk, 0.0)) < 3.0:
                    continue
                if self.send_ea_command(f"CANCEL|{tk}"):
                    self.closed_tickets_cooldown[tk] = now_ts
                    n_c += 1
                    logger.info(
                        f"🛡️ [ÜLDÖZÉS STOP VISSZAVONVA] Konfluencia megszakadt → {brk_k} #{tk} törölve"
                    )
        return n_c

    def _try_counterattack_on_abandon(
        self,
        closed_side: str,
        closed_pnl: float,
        bid: float,
        ask: float,
        now_ts: float,
        reason: str = "ABANDON",
    ) -> str:
        """Feltételes Ellentámadás: ha fedezetlen vesztő pozíciót elengedünk, MTF+konfluencia megerősítésével azonnal megfordulunk."""
        if closed_side not in ("BUY", "SELL") or closed_pnl >= -0.50:
            return ""
        if not bool(getattr(self.copilot_cfg, "trading_enabled", False)):
            return ""
        if getattr(self, "_hmm_block_new", False):
            return ""
        if int((getattr(self, "_last_meta_pb", {}) or {}).get("playbook_id", 1)) == 0:
            return ""
        if (now_ts - getattr(self, "_last_counterattack_ts", 0.0)) < 45.0:
            return ""

        opp_side = "BUY" if closed_side == "SELL" else "SELL"
        opp_dir = 1 if opp_side == "BUY" else -1
        opp_bias = "BULLISH" if opp_dir == 1 else "BEARISH"

        if bool(getattr(self.copilot_cfg, "wingman_mode", False)):
            _bot_open = getattr(self, "_bot_opened_tickets", set())
            _pilot_pos = [
                p
                for p in self.live_positions
                if int(p.get("ticket", 0)) not in _bot_open
            ]
            _p_b = sum(
                float(p.get("lot", 0.01)) for p in _pilot_pos if p.get("type") == "BUY"
            )
            _p_s = sum(
                float(p.get("lot", 0.01)) for p in _pilot_pos if p.get("type") == "SELL"
            )
            _pilot_dir = 1 if _p_b > _p_s + 1e-6 else (-1 if _p_s > _p_b + 1e-6 else 0)
            if _pilot_dir != opp_dir:
                return ""

        opp_open = sum(1 for p in self.live_positions if p.get("type") == opp_side)
        if opp_open > 0:
            return ""

        max_pos_cap = self._eff_max_pos()
        if (len(self.live_positions) - 1) >= max_pos_cap:
            return ""

        mtf_d = getattr(self, "mtf_drift", {}) or {}
        mtf_b = str(mtf_d.get("bias", "NEUTRAL")).upper()
        mtf_s = float(mtf_d.get("strength", 0.0) or 0.0)
        mtf_signed = (
            mtf_s if mtf_b == "BULLISH" else (-mtf_s if mtf_b == "BEARISH" else 0.0)
        )
        if (mtf_signed * opp_dir) <= -0.35:
            return ""

        smc_agrees = str(getattr(self, "last_smc_bias", "NEUTRAL")).upper() == opp_bias
        pp = getattr(self, "last_polars_pred", None) or {}
        pp_sig = str(pp.get("signal", "")).upper()
        polars_agrees = (
            pp_sig in ("BUY", "LONG") if opp_dir == 1 else pp_sig in ("SELL", "SHORT")
        )
        adv_tcn = None
        try:
            adv_tcn = self._read_advisor_tra_tcn()
        except Exception:
            adv_tcn = None
        if adv_tcn:
            tcn_edge = float(adv_tcn.get("p_long", 0.33)) - float(
                adv_tcn.get("p_short", 0.33)
            )
        else:
            htcn = getattr(self, "hud_tcn", {}) or {}
            tcn_edge = float(htcn.get("p_long", 0.33)) - float(
                htcn.get("p_short", 0.33)
            )
        tcn_agrees = (tcn_edge * opp_dir) >= 0.015

        conf_ok = (
            (mtf_signed * opp_dir) >= 0.25
            and (smc_agrees or polars_agrees or tcn_agrees)
        ) or (abs(mtf_signed) < 0.35 and (smc_agrees or polars_agrees) and tcn_agrees)
        if not conf_ok:
            return ""

        l_hmm = getattr(self, "live_hmm", {}) or {}
        if (
            (now_ts - float(l_hmm.get("ts", 0.0))) <= 120.0
            and float(l_hmm.get("surprise", 0.0)) >= 1.00
            and float(l_hmm.get("dq_speed", 0.0)) >= 0.40
            and (float(l_hmm.get("ret1", 0.0)) * opp_dir < -0.02)
        ):
            return ""

        is_btc = bool(getattr(getattr(self, "as_bait", None), "is_btc", False))
        is_eur = bool(getattr(getattr(self, "as_bait", None), "is_eur", False))
        px_s = 12.0 if is_btc else (0.00015 if is_eur else 1.0)
        dec_d = 5 if is_eur else 2
        atr_w = max(
            0.55 * px_s,
            float((getattr(self, "last_smc_ctx", None) or {}).get("atr", 1.2) or 1.2),
        )
        mfi_now = float(
            (getattr(self, "live_indicators", None) or {}).get("ind_mfi", 50.0)
        )
        mfi_exhausted = (opp_dir == 1 and mfi_now >= 84.0) or (
            opp_dir == -1 and mfi_now <= 16.0
        )
        duel_dec = (
            getattr(getattr(self, "tactical_duelist", None), "last_decision", None)
            or {}
        )
        r15_opp = float(duel_dec.get("r_15s", 0.0)) * opp_dir
        try:
            _, cur_v, _ = self.as_bait.compute_micro_kinematics()
        except Exception:
            cur_v = 0.0
        spike_now = (r15_opp > 1.45 * max(1.0, atr_w / max(1e-9, 1.2 * px_s))) or (
            abs(cur_v) >= 0.38 * px_s
        )
        lot_ca = round(max(0.01, float(getattr(self, "lot_size", 0.01))), 2)
        is_po_mode = getattr(self.copilot_cfg, "entry_mode", "hybrid") == "pending_only"

        def _collides(cpx: float) -> bool:
            return any(
                abs(float(o.get("price", 0.0)) - cpx) < 0.45 * px_s
                for o in self.live_pendings
            )

        if (not is_po_mode) and (not mfi_exhausted) and (not spike_now):
            mkt_cmd = f"{'MARKET_BUY' if opp_dir == 1 else 'MARKET_SELL'}|{lot_ca:.2f}"
            if self.send_ea_command(mkt_cmd):
                self._last_counterattack_ts = now_ts
                self._last_duelist_exec_ts = now_ts
                d_lim = max(0.75 * px_s, min(1.30 * px_s, 0.70 * atr_w))
                lim_k = "BUY_LIMIT" if opp_dir == 1 else "SELL_LIMIT"
                lim_px = round((bid - d_lim) if opp_dir == 1 else (ask + d_lim), dec_d)
                lim_sent = False
                if len(self.live_pendings) < self._eff_max_pend() and (not _collides(lim_px)):
                    lim_sent = self.send_ea_command(
                        f"{lim_k}|{lim_px:.{dec_d}f}|{lot_ca:.2f}"
                    )
                logger.info(
                    f"⚔️ [ELLENTÁMADÁS REVERSE-MARKET] {reason} ({closed_side} ${closed_pnl:+.2f}) "
                    f"➔ {opp_side} ({lot_ca:.2f} lot){' + ' + lim_k if lim_sent else ''} "
                    f"| MTF={mtf_signed:+.2f} TCN={tcn_edge:+.3f} MFI={mfi_now:.0f}"
                )
                self._log_decision_event(
                    "counterattack",
                    {
                        "mode": "MARKET",
                        "reason": reason,
                        "from": closed_side,
                        "to": opp_side,
                        "closed_pnl": round(float(closed_pnl), 2),
                        "mtf": round(mtf_signed, 2),
                        "tcn": round(tcn_edge, 3),
                        "mfi": round(mfi_now, 1),
                    },
                    now_ts,
                )
                return "MARKET"

        # Spike / MFI kimerülés / pending_only esetén csapdás forduló (LIMIT + STOP)
        sent_trap = []
        d_lim = max(0.85 * px_s, min(1.40 * px_s, 0.75 * atr_w))
        lim_k = "BUY_LIMIT" if opp_dir == 1 else "SELL_LIMIT"
        lim_px = round((bid - d_lim) if opp_dir == 1 else (ask + d_lim), dec_d)
        if len(self.live_pendings) < self._eff_max_pend() and (not _collides(lim_px)):
            if self.send_ea_command(f"{lim_k}|{lim_px:.{dec_d}f}|{lot_ca:.2f}"):
                sent_trap.append(lim_k)
        if (not mfi_exhausted) and len(self.live_pendings) + len(sent_trap) < self._eff_max_pend():
            d_stp = max(0.85 * px_s, min(1.40 * px_s, 0.70 * atr_w))
            stp_k = "BUY_STOP" if opp_dir == 1 else "SELL_STOP"
            stp_px = round((ask + d_stp) if opp_dir == 1 else (bid - d_stp), dec_d)
            if not _collides(stp_px):
                if self.send_ea_command(f"{stp_k}|{stp_px:.{dec_d}f}|{lot_ca:.2f}"):
                    sent_trap.append(stp_k)
        if sent_trap:
            self._last_counterattack_ts = now_ts
            logger.info(
                f"⚔️ [ELLENTÁMADÁS REVERSE-CSAPDA] {reason} ({closed_side} ${closed_pnl:+.2f}) "
                f"➔ {opp_side} [{'+'.join(sent_trap)}] | MTF={mtf_signed:+.2f} TCN={tcn_edge:+.3f} MFI={mfi_now:.0f}"
            )
            self._log_decision_event(
                "counterattack",
                {
                    "mode": "TRAP",
                    "cmds": sent_trap,
                    "reason": reason,
                    "from": closed_side,
                    "to": opp_side,
                    "closed_pnl": round(float(closed_pnl), 2),
                    "mtf": round(mtf_signed, 2),
                    "tcn": round(tcn_edge, 3),
                    "mfi": round(mfi_now, 1),
                },
                now_ts,
            )
            return "TRAP"
        return ""

    def _get_directional_consensus(self) -> tuple[str, float]:
        """Chart Elemző (StatePredictor/SMC) + Valódi TRA-TCN + MTF Drift egyesített irány-konszenzusa."""
        sp = self.last_state_pred or {}
        st_dir = sp.get("direction", "WAIT")
        st_prob = int(sp.get("probability", 50))
        t_pl = float(self.hud_tcn.get("p_long", 0.33))
        t_ps = float(self.hud_tcn.get("p_short", 0.33))
        adv_tcn = self._read_advisor_tra_tcn()
        if adv_tcn is not None and (
            (getattr(getattr(self, "as_bait", None), "is_btc", False) and adv_tcn.get("source") == "academy_tcn_v3")
            or abs(t_pl - t_ps) < 0.01
        ):
            t_pl = float(adv_tcn.get("p_long", t_pl))
            t_ps = float(adv_tcn.get("p_short", t_ps))

        score = 0.0
        if st_dir == "LONG" and st_prob >= 58:
            score += (st_prob / 100.0) * 1.4
        elif st_dir == "SHORT" and st_prob >= 58:
            score -= (st_prob / 100.0) * 1.4

        if t_pl > t_ps + 0.06:
            score += min(1.3, (t_pl - t_ps) * 3.0)
        elif t_ps > t_pl + 0.06:
            score -= min(1.3, (t_ps - t_pl) * 3.0)

        if self.last_smc_bias == "BULLISH" and st_dir == "WAIT":
            score += 0.7
        elif self.last_smc_bias == "BEARISH" and st_dir == "WAIT":
            score -= 0.7

        _pp_c = getattr(self, "last_polars_pred", {}) or {}
        _pp_sig = str(_pp_c.get("signal", "")).upper()
        _pp_conf = float(_pp_c.get("confidence", 0.0))
        if _pp_conf >= 65.0:
            if _pp_sig in ("BUY", "LONG"):
                score += 0.45
            elif _pp_sig in ("SELL", "SHORT"):
                score -= 0.45

        mtf_b = self.mtf_drift.get("bias", "NEUTRAL")
        mtf_s = float(self.mtf_drift.get("strength", 0.0))
        if mtf_b == "BULLISH" and mtf_s >= 0.32:
            score += mtf_s * 1.6
            if mtf_s >= 0.52 and score < 0:
                return "BULLISH", min(1.0, mtf_s)
        elif mtf_b == "BEARISH" and mtf_s >= 0.32:
            score -= mtf_s * 1.6
            if mtf_s >= 0.52 and score > 0:
                return "BEARISH", min(1.0, mtf_s)

        if score >= 0.70:
            return "BULLISH", min(1.0, score / 2.5)
        if score <= -0.70:
            return "BEARISH", min(1.0, abs(score) / 2.5)
        return "NEUTRAL", 0.0

    def _cancel_all_live_pendings(self, reason: str = "") -> int:
        """Törli az ÖSSZES függő pendinget a szimbólumon (bot + kézi is, whitelist nélkül!)."""
        self.send_ea_command("CLOSE_PENDINGS")
        time.sleep(0.005)
        sent_tix = set()
        for o in list(getattr(self, "live_pendings", None) or []):
            try:
                tk = int(o.get("ticket", 0) or 0)
            except Exception:
                continue
            if tk <= 0 or tk in sent_tix:
                continue
            self.send_ea_command(f"CANCEL|{tk}")
            sent_tix.add(tk)
            time.sleep(0.005)
        pend_wl = getattr(self, "_copilot_pending_tickets", None)
        if pend_wl is not None:
            for tk_raw in list(pend_wl):
                try:
                    tk = int(tk_raw or 0)
                except Exception:
                    continue
                if tk <= 0 or tk in sent_tix:
                    continue
                self.send_ea_command(f"CANCEL|{tk}")
                sent_tix.add(tk)
                time.sleep(0.005)
            if hasattr(pend_wl, "clear"):
                pend_wl.clear()
        covered = max(len(sent_tix), int(getattr(self, "pending_orders_count", 0) or 0))
        if covered > 0 and reason:
            logger.info(
                f"🧹 [ÖSSZES PENDING TÖRLÉS:{reason}] {self.symbol}: {covered} pending "
                f"(CLOSE_PENDINGS + {len(sent_tix)}x CANCEL|<ticket>)"
            )
        return covered

    def _sweep_pendings_after_close(self, prev_open_pos_cnt: int, now_ts: float) -> bool:
        """Zárás után (0 nyitott pozíció mellett) 15s ablakban ismételve törli az ÖSSZES bent maradt pendinget."""
        if not bool(getattr(self.copilot_cfg, "trading_enabled", False)):
            return False
        if int(getattr(self, "open_positions_count", 0) or 0) != 0:
            return False
        if int(prev_open_pos_cnt or 0) > 0:
            self._last_flat_transition_ts = now_ts
            self._pending_sweep_until_ts = max(
                float(getattr(self, "_pending_sweep_until_ts", 0.0) or 0.0),
                now_ts + 20.0,
            )
        n_pend = max(
            int(getattr(self, "pending_orders_count", 0) or 0),
            len(getattr(self, "live_pendings", None) or []),
            len(getattr(self, "_copilot_pending_tickets", None) or []),
        )
        if n_pend <= 0:
            self._pending_sweep_until_ts = 0.0
            return False
        last_sweep = float(getattr(self, "_last_post_close_pend_sweep_ts", 0.0) or 0.0)
        if (now_ts - last_sweep) < 2.5:
            return False
        last_basket = float(getattr(self, "_last_basket_close_ts", 0.0) or 0.0)
        last_ind = float(getattr(self, "_last_bot_close_pos_ts", 0.0) or 0.0)
        sweep_until = float(getattr(self, "_pending_sweep_until_ts", 0.0) or 0.0)
        if not (
            int(prev_open_pos_cnt or 0) > 0
            or now_ts <= sweep_until
            or (now_ts - last_basket) < 15.0
            or (now_ts - last_ind) < 15.0
        ):
            return False
        self._last_post_close_pend_sweep_ts = now_ts
        covered = self._cancel_all_live_pendings("POST_CLOSE_SWEEP")
        logger.info(
            f"🧹 [ZÁRÁS UTÁNI PENDING TÖRLÉS] {self.symbol}: 0 nyitott pozíció → {covered} pending törlés kiküldve"
        )
        return True

    def _close_basket_orders_safe(
        self, _duelist_ready: bool, keep_counter_pends: bool = False, win_dir: int = 0
    ):
        """Azonnal (0 ms késleltetéssel) CEASE_FIRE-t küld, majd törli az ÖSSZES maradék pendinget."""
        self._pending_sweep_until_ts = max(
            float(getattr(self, "_pending_sweep_until_ts", 0.0) or 0.0),
            time.time() + 15.0,
        )
        # 0 ms késleltetés: CEASE_FIRE azonnal ELSŐKÉNT megy ki (nem vár 17x CANCEL-re!),
        # és nincs duplikált CLOSE_PROFIT/CLOSE_LOSSES utána!
        self.send_ea_command("CEASE_FIRE")
        time.sleep(0.01)
        self._cancel_all_live_pendings("BASKET_CLOSE")

    @staticmethod
    def _compute_btc_tiered_trail_floor(
        peak_usd: float,
        net_lots: float = 0.01,
        atr_m1: float = 40.0,
        pos_count: int = 1,
        has_manual: bool = False,
        resistance_hit: bool = False,
    ) -> tuple[float, float, str]:
        """Lépcsős BTC Csúcsvédelem (+$3 / +$8 / +$18 + Automatikus Szárnysegéd: üldözés ellenállásig + azonnali visszavonulás)."""
        pk = max(0.0, float(peak_usd or 0.0))
        nl = max(0.01, float(net_lots or 0.01))
        atr_eff = max(30.0, float(atr_m1 or 40.0))

        # v6.5 Automatikus Szárnysegéd (kézi pozíció): ellenállásnál azonnali szoros visszavonulás!
        if has_manual and resistance_hit:
            gb = max(0.35, min(pk * 0.12, max(1.20, nl * 14.0)))
            fl = max(0.25, pk - gb)
            return round(fl, 2), round(gb, 2), "WINGMAN_RES_EXIT"

        ambush_mode = bool(
            nl > 0.035 and (bool(has_manual) or int(pos_count or 1) >= 6 or nl >= 0.15)
        )
        if not ambush_mode:
            if has_manual:
                # Kézi kis lotos (0.01–0.03) pozíció: szabad úton bővebb lélegzőtér az áttörés üldözéséhez!
                if pk >= 18.00:
                    gb = pk * 0.15
                    fl = max(15.00, pk - gb)
                    return round(fl, 2), round(gb, 2), "T3_WINGMAN"
                if pk >= 8.00:
                    gb = max(1.80, pk * 0.22)
                    fl = max(6.00, pk - gb)
                    return round(fl, 2), round(gb, 2), "T2_WINGMAN"
                if pk >= 3.00:
                    gb = max(1.20, pk * 0.30)
                    fl = max(1.60, pk - gb)
                    return round(fl, 2), round(gb, 2), "T1_WINGMAN"
                gb = max(0.45, pk * 0.35)
                fl = max(0.25, pk - gb)
                return round(fl, 2), round(gb, 2), "T0_WINGMAN"
            if pk >= 18.00:
                gb = pk * 0.10
                fl = max(16.50, pk - gb)
                return round(fl, 2), round(gb, 2), "T3_18+"
            if pk >= 8.00:
                gb = min(1.50, pk * 0.15)
                fl = max(7.00, pk - gb)
                return round(fl, 2), round(gb, 2), "T2_8+"
            if pk >= 3.00:
                gb = min(1.00, pk * 0.22)
                fl = max(2.20, pk - gb)
                return round(fl, 2), round(gb, 2), "T1_3+"
            gb = max(0.30, pk * 0.25)
            fl = max(0.25, pk - gb)
            return round(fl, 2), round(gb, 2), "T0_WAVE"

        if has_manual:
            # Nagyobb lotos kézi pozíció: lot- és ATR-arányos skálázás T1/T2/T3-on (ne vágja le mikrorángás!)
            t3_thr = max(18.0, nl * 220.0)
            t2_thr = max(8.0, nl * 100.0)
            if pk >= t3_thr:
                gb = max(nl * max(22.0, 0.35 * atr_eff), pk * 0.14)
                fl = max(t3_thr * 0.75, pk - gb)
                return round(fl, 2), round(gb, 2), "T3_AMBUSH"
            if pk >= t2_thr:
                gb = max(nl * max(28.0, 0.45 * atr_eff), pk * 0.22)
                fl = max(nl * 50.0, pk - gb)
                return round(fl, 2), round(gb, 2), "T2_AMBUSH"
            if pk >= 3.00:
                max_amb_gb = round(nl * max(28.0, 0.45 * atr_eff), 2)
                gb = max(1.50, min(pk * 0.72, max_amb_gb))
                fl = max(0.80, pk - gb)
                return round(fl, 2), round(gb, 2), "T1_AMBUSH"
            gb = max(round(nl * 18.0, 2), pk * 0.30)
            fl = max(0.25, pk - gb)
            return round(fl, 2), round(gb, 2), "T0_AMBUSH"

        if pk >= 18.00:
            gb = pk * 0.10
            fl = max(16.50, pk - gb)
            return round(fl, 2), round(gb, 2), "T3_18+"
        if pk >= 8.00:
            gb = min(1.50, pk * 0.15)
            fl = max(7.00, pk - gb)
            return round(fl, 2), round(gb, 2), "T2_8+"
        if pk >= 3.00:
            max_amb_gb = round(nl * max(25.0, 0.35 * atr_eff), 2)
            gb = max(1.50, min(pk * 0.72, max_amb_gb))
            fl = max(0.80, pk - gb)
            return round(fl, 2), round(gb, 2), "T1_AMBUSH"
        gb = max(round(nl * 18.0, 2), pk * 0.30)
        fl = max(0.25, pk - gb)
        return round(fl, 2), round(gb, 2), "T0_AMBUSH"

    def _check_basket_tp_or_trail(self, now_ts: float, min_positions: int = 1) -> bool:
        """Ellenőrzi a kosár TP-t / HARVEST_BASKET-et, és Trend Trailing módban futtatja a nyertest (tiszteletben tartva az Auto Kosárzárás ON/OFF gombot)."""
        _btc_chain_tp = self._is_btc_fa_lgbm_mcts_active()
        if self.open_positions_count == 0:
            self._basket_trail_active = False
            self._basket_trail_peak = 0.0
            self._basket_trail_start_bal = 0.0
            self._btc_basket_min_pl = 0.0
        else:
            self._btc_basket_min_pl = min(
                float(getattr(self, "_btc_basket_min_pl", 0.0)),
                float(self.total_pos_profit),
            )

        # Emberi felügyelet: Csak Pilóta Zár (NO-CLOSE + NO-SL) vagy Auto Kosárzárás KI -> soha nem zár magától!
        if bool(getattr(self.copilot_cfg, "manual_exit_only", False)):
            return False
        if not bool(getattr(self.copilot_cfg, "auto_basket_close", True)):
            if self.open_positions_count > 0 and self.total_pos_profit > 0.0:
                self._basket_trail_peak = max(
                    float(getattr(self, "_basket_trail_peak", 0.0)),
                    float(self.total_pos_profit),
                )
            return False

        _user_basket_tp = float(getattr(self.copilot_cfg, "basket_tp", 0.0) or 0.0)
        _explicit_user_tp = _user_basket_tp > 0.0
        basket_target = round(_user_basket_tp, 2) if _explicit_user_tp else 999999.0
        if basket_target <= 0 or basket_target >= 900000.0:
            return False

        _duelist = getattr(self, "tactical_duelist", None)
        _btc_mode_tp = bool(getattr(self.copilot_cfg, "use_btc_model", False))
        _duelist_ready = bool(
            (not _btc_mode_tp)
            and (not _btc_chain_tp)
            and getattr(self.copilot_cfg, "duelist_enabled", True)
            and _duelist
            and getattr(_duelist, "ready", False)
        )

        # Nagy kosárnál (15+ pozíció) near-break-even menekülő TP: CSAK ha se Duelist, se BTC nincs aktív!
        if not (
            self.strategy_mode == "as_bait"
            and (_duelist_ready or _btc_mode_tp or _btc_chain_tp)
        ):
            if self.open_positions_count >= 25:
                basket_target = min(basket_target, -0.50)
            elif self.open_positions_count >= 15:
                basket_target = min(basket_target, 0.25)

        oldest_age = (
            max(
                (now_ts - self.pos_first_seen.get(p["ticket"], now_ts))
                for p in self.live_positions
            )
            if (self.open_positions_count >= 1 and self.live_positions)
            else 0.0
        )
        _tot_lots_b = max(
            0.01,
            sum(float(p.get("lot", 0.01) or 0.01) for p in self.live_positions),
        )
        _buy_lots_b = sum(
            float(p.get("lot", 0.01) or 0.01)
            for p in self.live_positions
            if p.get("type") == "BUY"
        )
        _sell_lots_b = sum(
            float(p.get("lot", 0.01) or 0.01)
            for p in self.live_positions
            if p.get("type") == "SELL"
        )
        _net_lots_b = abs(_buy_lots_b - _sell_lots_b)
        _lot_mult_b = max(1.0, _tot_lots_b / 0.01)
        _bot_tix_chk = getattr(self, "_bot_opened_tickets", set())
        _has_manual_pos = any(
            int(p["ticket"]) not in _bot_tix_chk for p in self.live_positions
        )

        _btc_tel_b = getattr(self, "_last_btc_chain_telemetry", {}) or {}
        _l2_b = _btc_tel_b.get("l2_commander", {}) or {}
        _blitz_tr_b = int(_l2_b.get("blitz_trend_dir", 0) or 0)
        _slow_tr_b = int(_l2_b.get("slow_trend_dir", 0) or 0)
        _raid_dir_b = int(_l2_b.get("raid_dir", 0) or 0)
        _stale_sec_b = float(
            _btc_tel_b.get("doctrine", {}).get("stalemate_sec", 0.0) or 0.0
        )
        _atr_b = float(_btc_tel_b.get("l1", {}).get("atr_m1", 30.0) or 30.0)
        if _has_manual_pos and _net_lots_b > 0.035:
            _btc_trail_arm_thr = round(
                max(3.00, _net_lots_b * max(28.0, 0.65 * _atr_b)), 2
            )
        else:
            _btc_trail_arm_thr = 3.00
        _btc_stalemate_tp_mode = bool(
            (not _explicit_user_tp)
            and _btc_chain_tp
            and 1 <= self.open_positions_count <= 2
            and (not _has_manual_pos)
            and _blitz_tr_b == 0
            and _slow_tr_b == 0
            and _raid_dir_b == 0
            and (_stale_sec_b >= 90.0 or (_atr_b <= 28.0 and oldest_age >= 90.0))
            and self.spread <= max(25.0, 0.55 * max(15.0, _atr_b))
        )
        if not _explicit_user_tp:
            if _btc_stalemate_tp_mode:
                basket_target = min(basket_target, 0.50)
            elif _btc_chain_tp:
                if _has_manual_pos:
                    basket_target = _btc_trail_arm_thr
                else:
                    basket_target = (
                        max(_btc_trail_arm_thr, min(basket_target, _btc_trail_arm_thr))
                        if _net_lots_b > 0.035
                        else min(basket_target, 3.00)
                    )
                if self.total_pos_profit >= _btc_trail_arm_thr:
                    basket_target = min(basket_target, _btc_trail_arm_thr)

        # BTC Fa-LGBM+MCTS: vesztes kosárból visszapattanva minimális veszteséggel menthető zárás (+ bid/ask glitch-védelem)
        _px_mult_b = (
            1.0 if self.as_bait.is_btc else (100000.0 if self.as_bait.is_eur else 100.0)
        )
        _px_valid_b = [
            p for p in self.live_positions if float(p.get("price", 0.0) or 0.0) > 0.0
        ]
        _px_sum_b = (
            sum(
                (
                    (self.last_bid - float(p["price"]))
                    if p["type"] == "BUY"
                    else (float(p["price"]) - self.last_ask)
                )
                * float(p.get("lot", 0.01))
                * _px_mult_b
                for p in _px_valid_b
            )
            if _px_valid_b
            else float(self.total_pos_profit)
        )
        _btc_min_loss_exit = False
        _btc_min_loss_reason = ""
        if (
            _btc_chain_tp
            and (not _has_manual_pos)
            and 1 <= self.open_positions_count < 5
        ):
            _min_dd = float(getattr(self, "_btc_basket_min_pl", 0.0))
            _min_dd_thr = -max(1.80, 1.20 * _lot_mult_b)
            if (
                _min_dd <= _min_dd_thr
                and -0.35 <= self.total_pos_profit < 0.15
                and _px_sum_b >= -0.45
                and oldest_age >= 180.0
            ):
                _btc_min_loss_exit = True
                _btc_min_loss_reason = (
                    f"🛡️ [BTC MINIMÁLIS VESZTESÉG KOSÁRZÁRÁS] "
                    f"MinDD: ${_min_dd:.2f} → Zárva: ${self.total_pos_profit:+.2f} ({self.open_positions_count} poz)"
                )

        # Idő-stop (Max-Hold Escape): BTC Fa-LGBM+MCTS alatt tiltva, nehogy nagy mínuszban dobja ki!
        if (
            (not _btc_chain_tp)
            and self.open_positions_count >= 3
            and self.live_positions
        ):
            if (oldest_age >= 2700.0 and self.total_pos_profit >= -15.0) or (
                oldest_age >= 5400.0 and self.total_pos_profit >= -35.0
            ):
                logger.info(
                    f"⏰ [MAX-HOLD ESCAPE] Kosár kor {oldest_age / 60:.0f}p | TotPL=${self.total_pos_profit:+.2f} → Felszabadítás!"
                )
                basket_target = min(basket_target, self.total_pos_profit - 0.01)

        if self.open_positions_count < min_positions:
            return False

        # Tactical Duelist Hullámvédelem: as_bait módban MINDIG a teljes lotmérethez skálázzuk a küszöböt
        # Ha emberi (kézi) pozíciók is nyitva vannak, ne csukja be az egész kosarat $1.80-$2.50-nál (a bróker MODIFY_POS_SL egyenként véd!)
        _lot_scale_wave = 1.0
        _is_rally_v2 = bool(
            _duelist_ready
            and getattr(_duelist, "v2_active", False)
            and (
                str(_duelist.last_decision.get("regime", "")) == "RALLY_SURF"
                or bool(_duelist.last_decision.get("all_aligned", False))
            )
        )
        if (not _explicit_user_tp) and self.strategy_mode == "as_bait" and _duelist_ready:
            _tot_lots_wave = max(
                0.01, sum(float(p.get("lot", 0.01)) for p in self.live_positions)
            )
            _lot_scale_wave = max(1.0, _tot_lots_wave / 0.01)
            _base_wave_mult = 6.50 if (_has_manual_pos or _is_rally_v2) else 2.20
            _wave_floor = _base_wave_mult * _lot_scale_wave
            basket_target = max(basket_target, _wave_floor)

        if (not _explicit_user_tp) and _btc_chain_tp and (not _btc_stalemate_tp_mode):
            _atr_b_tp = float(
                (
                    (getattr(self, "_last_btc_chain_telemetry", None) or {}).get("l1")
                    or {}
                ).get("atr_m1", 0.0)
                or 0.0
            )
            if _atr_b_tp >= 60.0:
                basket_target = max(
                    basket_target, min(3.00, max(2.00, 1.25 * 0.01 * _atr_b_tp))
                )

        if (
            (not _btc_min_loss_exit)
            and (not self._basket_trail_active)
            and self.total_pos_profit < basket_target
        ):
            return False

        c_bias, c_conf = self._get_directional_consensus()
        buy_lots = sum(
            float(p.get("lot", self.lot_size))
            for p in self.live_positions
            if p["type"] == "BUY"
        )
        sell_lots = sum(
            float(p.get("lot", self.lot_size))
            for p in self.live_positions
            if p["type"] == "SELL"
        )
        net_dir = (
            "BULLISH"
            if buy_lots > sell_lots + 1e-6
            else ("BEARISH" if sell_lots > buy_lots + 1e-6 else "NEUTRAL")
        )
        sess_reg = self._get_session_regime()
        _qp_hold = (
            QwenMetaController.read_shared_policy(self.symbol, max_age_sec=60.0)
            if "QwenMetaController" in globals()
            else None
        )
        if _qp_hold is None:
            try:
                from qwen_meta_controller import QwenMetaController as _QMC

                _qp_hold = _QMC.read_shared_policy(self.symbol, max_age_sec=60.0)
            except Exception:
                _qp_hold = None
        q_hold = bool(_qp_hold and _qp_hold.get("hold_trend", False))
        q_dir = str(_qp_hold.get("dir", "BOTH")).upper() if _qp_hold else "BOTH"
        q_tp_mult = float(_qp_hold.get("tp_mult", 2.5)) if _qp_hold else 2.5
        q_aligned = (q_dir == "BUY" and net_dir == "BULLISH") or (
            q_dir == "SELL" and net_dir == "BEARISH"
        )
        try:
            _v_run, _, _ = self.as_bait.compute_micro_kinematics()
        except Exception:
            _v_run = 0.0
        _v_thr = (
            12.0 if self.as_bait.is_btc else (0.00015 if self.as_bait.is_eur else 0.28)
        )
        _momentum_surge = (net_dir == "BULLISH" and _v_run >= _v_thr) or (
            net_dir == "BEARISH" and _v_run <= -_v_thr
        )
        _mtf_b_tr = str(getattr(self, "mtf_drift", {}).get("bias", "NEUTRAL"))
        _mtf_s_tr = float(getattr(self, "mtf_drift", {}).get("strength", 0.0))
        _mtf_aligned_tr = net_dir != "NEUTRAL" and (
            _mtf_b_tr == net_dir and _mtf_s_tr >= 0.45
        )
        _btc_chain_aligned_tr = False
        if _btc_chain_tp and net_dir != "NEUTRAL":
            _btc_tel_tr = getattr(self, "_last_btc_chain_telemetry", None) or {}
            _nd_i_tr = 1 if net_dir == "BULLISH" else -1
            _l1_tr = _btc_tel_tr.get("l1") or {}
            _l2_tr = _btc_tel_tr.get("l2_commander") or {}
            _l4_tr = _btc_tel_tr.get("l4_units") or {}
            _sig_tr = _btc_tel_tr.get("nsa_sigint") or {}
            _btc_blitz_tr = int(_l2_tr.get("blitz_trend_dir", 0) or 0)
            _btc_slow_tr = int(_l2_tr.get("slow_trend_dir", 0) or 0)
            _btc_raid_tr = int(_l2_tr.get("raid_dir", 0) or 0)
            _btc_be_shielded = int(_l4_tr.get("be_protected_n", 0) or 0) > 0
            _btc_chain_aligned_tr = bool(
                (_btc_blitz_tr != 0 and _btc_blitz_tr == _nd_i_tr)
                or (_btc_slow_tr != 0 and _btc_slow_tr == _nd_i_tr)
                or (_btc_raid_tr != 0 and _btc_raid_tr == _nd_i_tr)
                or _btc_be_shielded
                or (
                    int(_l2_tr.get("playbook_id", 0) or 0) == 3
                    and int(_l2_tr.get("cmd_dir", 0) or 0) == _nd_i_tr
                )
                or (
                    int(_l1_tr.get("sig_dir", 0) or 0) == _nd_i_tr
                    and float(_l1_tr.get("comp_score", 0.0) or 0.0) * _nd_i_tr >= 0.18
                )
                or (
                    bool(_sig_tr.get("fresh"))
                    and float(_sig_tr.get("obi_5", 0.0) or 0.0) * _nd_i_tr >= 0.25
                    and float(_sig_tr.get("cvd_15s_btc", 0.0) or 0.0) * _nd_i_tr >= 5.0
                )
            )
        aligned_trend = net_dir != "NEUTRAL" and (
            _momentum_surge
            or _mtf_aligned_tr
            or _btc_chain_aligned_tr
            or (
                (sess_reg["allow_trail"] or (q_hold and q_aligned))
                and c_bias != "NEUTRAL"
                and net_dir == c_bias
                and (
                    (q_hold and q_aligned)
                    or c_conf >= 0.55
                    or (self.session_pl_trend == "NÖVEKSZIK" and c_conf >= 0.45)
                )
            )
        )

        if (
            self.strategy_mode == "as_bait"
            and _duelist_ready
            and self.total_pos_profit >= basket_target
        ):
            _duel_act = str(_duelist.last_decision.get("action", "WAIT_HOLD"))
            _duel_all_ok = bool(_duelist.last_decision.get("all_aligned", False))
            if _duel_act in ("WAIT_HOLD", "PRESS_WAVE") or _duel_all_ok:
                aligned_trend = True

        cfg_tp_full = float(getattr(self.copilot_cfg, "basket_tp", 0.0) or 0.0)
        runner_cap = max(
            basket_target * max(1.0, q_tp_mult),
            cfg_tp_full if cfg_tp_full > 0 else basket_target * 4.0,
        )
        if self.strategy_mode == "as_bait" and _duelist_ready:
            runner_cap = max(
                runner_cap,
                (18.0 if (_has_manual_pos or _is_rally_v2) else 8.50) * _lot_scale_wave,
            )
        if _btc_chain_tp:
            runner_cap = max(runner_cap, 100.0)
        if _btc_min_loss_exit and (_momentum_surge or _btc_chain_aligned_tr):
            _btc_min_loss_exit = False
            if (
                not self._basket_trail_active
            ) and self.total_pos_profit < basket_target:
                return False

        # Először MINDIG az aktív Trend Trailing padlót és a tanult HARVEST_BASKET-et ellenőrizzük!
        _meta_pb_id = int(
            (getattr(self, "_last_meta_pb", {}) or {}).get("playbook_id", 1)
        )
        _duel_all_ok_c = (
            bool(_duelist.last_decision.get("all_aligned", False))
            if _duelist
            else False
        )
        _duel_harv_floor = 4.50 if (_meta_pb_id == 3 and _duel_all_ok_c) else 3.20
        _duel_harvest_now = bool(
            (not _has_manual_pos)
            and self.strategy_mode == "as_bait"
            and _duelist_ready
            and _duelist.last_decision.get("fresh", False)
            and _duelist.last_decision.get("action") == "HARVEST_BASKET"
            and self.total_pos_profit >= _duel_harv_floor * _lot_scale_wave
        )
        close_reason = ""
        if _btc_min_loss_exit:
            close_reason = _btc_min_loss_reason
        elif self._basket_trail_active:
            _prev_tn = int(
                getattr(self, "_basket_trail_pos_n", self.open_positions_count)
                or self.open_positions_count
            )
            _start_bal = float(getattr(self, "_basket_trail_start_bal", 0.0) or 0.0)
            realized_during_trail = (
                max(0.0, float(self.account_balance or 0.0) - _start_bal)
                if (_btc_chain_tp and _start_bal > 0.0)
                else 0.0
            )
            eff_basket_pl = (
                float(self.total_pos_profit) + realized_during_trail
                if _btc_chain_tp
                else float(self.total_pos_profit)
            )
            if _btc_chain_tp and self.open_positions_count < _prev_tn:
                # Részleges nyereséges SL-zárás SOHA ne nullázza a trailinget! Csak frissítjük a számlálót, a csúcs marad.
                logger.info(
                    f"🛡️ [TRAILING RÉSZ-ZÁRÁS] Pozíciók {_prev_tn} -> {self.open_positions_count} | "
                    f"Csúcs megőrizve: +${self._basket_trail_peak:.2f} | Realizált: +${realized_during_trail:.2f}"
                )
                self._basket_trail_pos_n = int(self.open_positions_count)
            else:
                self._basket_trail_pos_n = max(_prev_tn, int(self.open_positions_count))
            self._basket_trail_peak = max(self._basket_trail_peak, eff_basket_pl)
            if eff_basket_pl >= runner_cap:
                close_reason = (
                    f"🏆 [RUNNER CÉLÁR ELÉRVE] Csúcs: +${self._basket_trail_peak:.2f} → "
                    f"Zárva: +${eff_basket_pl:.2f} (>= +${runner_cap:.2f})"
                )
            elif _duel_harvest_now:
                close_reason = (
                    f"⚔️ [DUELIST HARVEST_BASKET] Csúcs: +${self._basket_trail_peak:.2f} → "
                    f"Aratva: +${self.total_pos_profit:.2f} ({self.open_positions_count} poz)"
                )
            else:
                _wingman_res_hit = False
                _wingman_hard_res = False
                if self.strategy_mode == "as_bait" and _duelist_ready:
                    # Nagy nyereségnél szigorított csúcsvédelem ($16+: 14%, $8+: 20%, <$8: 28%) — ne égessen el fél profitot!
                    if self._basket_trail_peak >= 16.0 * _lot_scale_wave:
                        gb_pct = 0.14
                    elif self._basket_trail_peak >= 8.0 * _lot_scale_wave:
                        gb_pct = 0.20
                    else:
                        gb_pct = 0.28
                    giveback = max(
                        0.55 * _lot_scale_wave, self._basket_trail_peak * gb_pct
                    )
                    trail_floor = max(
                        1.05 * _lot_scale_wave, self._basket_trail_peak - giveback
                    )
                    tier_lbl = "DUELIST"
                else:
                    _wingman_res_hit = False
                    _wingman_hard_res = False
                    if _btc_chain_tp:
                        _nd_wm = 1 if net_dir == "BULLISH" else (-1 if net_dir == "BEARISH" else 0)
                        _sw_txt_wm = str(getattr(self, "last_smc_sweep", "") or "").upper()
                        _sw_ag_wm = (
                            _nd_wm > 0
                            and ("BSL_SWEEP" in _sw_txt_wm or "BSL MENNYEZET" in _sw_txt_wm)
                        ) or (
                            _nd_wm < 0
                            and ("SSL_SWEEP" in _sw_txt_wm or "SSL PADL" in _sw_txt_wm)
                        )
                        _box_pos_wm = float((_btc_tel_b.get("l1") or {}).get("box_pos", 0.0) or 0.0)
                        _box_edge_wm = (_nd_wm * _box_pos_wm) >= 1.05
                        _smc_bias_wm = str(getattr(self, "last_smc_bias", "") or "").upper()
                        _smc_ag_wm = (
                            (_nd_wm > 0 and _smc_bias_wm == "BEARISH")
                            or (_nd_wm < 0 and _smc_bias_wm == "BULLISH")
                        )
                        _tcn_wm = getattr(self, "_last_tra_tcn", {}) or {}
                        _tcn_pl_wm = float(_tcn_wm.get("p_long", 0.0) or 0.0)
                        _tcn_ps_wm = float(_tcn_wm.get("p_short", 0.0) or 0.0)
                        _tcn_ag_wm = (
                            (_nd_wm > 0 and _tcn_ps_wm >= _tcn_pl_wm + 8.0)
                            or (_nd_wm < 0 and _tcn_pl_wm >= _tcn_ps_wm + 8.0)
                        )
                        _hmm_ag_wm = bool(getattr(self, "_hmm_block_new", False))
                        _wingman_res_hit = bool(
                            _has_manual_pos
                            and _nd_wm != 0
                            and (
                                _sw_ag_wm
                                or _box_edge_wm
                                or (_smc_ag_wm and _tcn_ag_wm)
                                or (_hmm_ag_wm and (_smc_ag_wm or _tcn_ag_wm))
                            )
                        )
                        _wingman_hard_res = bool(
                            _has_manual_pos
                            and _nd_wm != 0
                            and (
                                ((_sw_ag_wm or _box_edge_wm) and (_smc_ag_wm or _tcn_ag_wm))
                                or (_smc_ag_wm and _tcn_ag_wm and _hmm_ag_wm)
                            )
                        )
                        trail_floor, giveback, tier_lbl = (
                            self._compute_btc_tiered_trail_floor(
                                self._basket_trail_peak,
                                net_lots=abs(buy_lots - sell_lots),
                                atr_m1=_atr_b,
                                pos_count=self.open_positions_count,
                                has_manual=_has_manual_pos,
                                resistance_hit=_wingman_res_hit,
                            )
                        )
                    else:
                        giveback = (
                            max(0.35, self._basket_trail_peak * 0.18)
                            if self._basket_trail_peak >= 3.0
                            else max(0.40, self._basket_trail_peak * 0.25)
                        )
                        trail_floor = max(
                            basket_target * 0.85, self._basket_trail_peak - giveback
                        )
                        tier_lbl = "STD"
                if (
                    _wingman_hard_res
                    and eff_basket_pl > 0.0
                    and self._basket_trail_peak >= _btc_trail_arm_thr
                    and (self._basket_trail_peak - eff_basket_pl)
                    >= max(0.30, self._basket_trail_peak * 0.06)
                ):
                    close_reason = (
                        f"🏆 [SZÁRNYSEGÉD ELLENÁLLÁS-VISSZAVONULÁS] Csúcs: +${self._basket_trail_peak:.2f} → "
                        f"Zárva: +${eff_basket_pl:.2f} ({self.open_positions_count} poz)"
                    )
                elif eff_basket_pl > trail_floor and (
                    _momentum_surge
                    or _mtf_aligned_tr
                    or _btc_chain_aligned_tr
                    or c_bias == "NEUTRAL"
                    or c_bias == net_dir
                    or (_btc_chain_tp and _has_manual_pos and (not _wingman_res_hit) and c_conf < 0.65)
                    or (q_hold and q_aligned)
                    or (
                        self.strategy_mode == "as_bait"
                        and _duelist_ready
                        and _duelist.last_decision.get("action")
                        in ("WAIT_HOLD", "PRESS_WAVE")
                    )
                ):
                    self._basket_trail_below_since = 0.0
                    return False
                if (not close_reason) and _btc_chain_tp:
                    _net_lots_deb = abs(buy_lots - sell_lots)
                    if _wingman_res_hit and eff_basket_pl <= trail_floor:
                        close_reason = (
                            f"🏆 [SZÁRNYSEGÉD ELLENÁLLÁS-VISSZAVONULÁS {tier_lbl}] Csúcs: +${self._basket_trail_peak:.2f} → "
                            f"Zárva: +${eff_basket_pl:.2f} (Padló: +${trail_floor:.2f})"
                        )
                    elif self._basket_trail_peak >= _btc_trail_arm_thr:
                        _b_since = float(
                            getattr(self, "_basket_trail_below_since", 0.0) or 0.0
                        )
                        _sig_tr_deb = (
                            getattr(self, "_last_btc_chain_telemetry", None) or {}
                        ).get("nsa_sigint") or {}
                        _l2_tr_deb = (
                            getattr(self, "_last_btc_chain_telemetry", None) or {}
                        ).get("l2_commander") or {}
                        _nd_i_deb = (
                            1
                            if net_dir == "BULLISH"
                            else (-1 if net_dir == "BEARISH" else 0)
                        )
                        _strong_sig_hold = bool(
                            _nd_i_deb != 0
                            and (
                                int(_l2_tr_deb.get("blitz_trend_dir", 0) or 0)
                                == _nd_i_deb
                                or (
                                    bool(_sig_tr_deb.get("fresh"))
                                    and float(_sig_tr_deb.get("obi_5", 0.0) or 0.0)
                                    * _nd_i_deb
                                    >= 0.20
                                )
                            )
                        )
                        _tot_lots_deb = buy_lots + sell_lots
                        _ambush_deb_mode = bool(
                            _net_lots_deb > 0.035
                            and self._basket_trail_peak < 8.00
                            and (
                                _has_manual_pos
                                or self.open_positions_count >= 6
                                or _net_lots_deb >= 0.15
                            )
                        )
                        if _ambush_deb_mode:
                            _deb_sig_wait = 2.8
                            _deb_noise_wait = 1.8
                            _deb_sig_band = max(
                                1.25,
                                round(
                                    _net_lots_deb * max(20.0, 0.35 * max(30.0, _atr_b)),
                                    2,
                                ),
                            )
                            _deb_noise_band = max(
                                1.50,
                                round(
                                    _net_lots_deb * max(15.0, 0.25 * max(30.0, _atr_b)),
                                    2,
                                ),
                            )
                        else:
                            _deb_sig_wait = 1.8 if _tot_lots_deb > 0.08 else 1.2
                            _deb_sig_band = 1.25 if _tot_lots_deb > 0.08 else 0.90
                            _deb_noise_band = min(
                                1.50, 0.50 + max(0.0, _tot_lots_deb - 0.08) * 3.0
                            )
                            _deb_noise_wait = 0.65 if _tot_lots_deb > 0.08 else 0.60
                        if _strong_sig_hold and eff_basket_pl >= max(
                            1.80, trail_floor - _deb_sig_band
                        ):
                            if _b_since <= 0.0:
                                self._basket_trail_below_since = now_ts
                                return False
                            if (now_ts - _b_since) < _deb_sig_wait:
                                return False
                        elif eff_basket_pl > (trail_floor - _deb_noise_band):
                            if _b_since <= 0.0:
                                self._basket_trail_below_since = now_ts
                                return False
                            if (now_ts - _b_since) < _deb_noise_wait:
                                return False
                    else:
                        _tr_age = now_ts - float(
                            getattr(self, "_basket_trail_start_ts", 0.0) or 0.0
                        )
                        if _tr_age < 6.0 and eff_basket_pl >= max(
                            0.25, 0.25 * basket_target
                        ):
                            return False
                        _b_since = float(
                            getattr(self, "_basket_trail_below_since", 0.0) or 0.0
                        )
                        if _b_since <= 0.0:
                            self._basket_trail_below_since = now_ts
                            return False
                        if (now_ts - _b_since) < 1.5 and eff_basket_pl > 0.15:
                            return False
                    if not close_reason:
                        close_reason = (
                            f"🏆 [BTC LÉPCSŐS CSÚCSVÉDELEM {tier_lbl}] Csúcs: +${self._basket_trail_peak:.2f} → "
                            f"Zárva: +${eff_basket_pl:.2f} (Lebegő: +${self.total_pos_profit:.2f}, Realizált: +${realized_during_trail:.2f}, Padló: +${trail_floor:.2f})"
                        )
                else:
                    close_reason = (
                        f"🏆 [TREND TRAILING ZÁRÁS] Csúcs: +${self._basket_trail_peak:.2f} → "
                        f"Zárva: +${self.total_pos_profit:.2f} (Padló: +${trail_floor:.2f})"
                    )
        elif _duel_harvest_now:
            close_reason = (
                f"⚔️ [DUELIST HARVEST_BASKET] Össz lebegő: +${self.total_pos_profit:.2f} "
                f"({self.open_positions_count} poz)"
            )
        else:
            if (
                (not _explicit_user_tp)
                and (
                    (self.total_pos_profit >= basket_target and aligned_trend)
                    or (_btc_chain_tp and self.total_pos_profit >= _btc_trail_arm_thr)
                )
                and self.total_pos_profit < runner_cap
            ):
                self._basket_trail_active = True
                self._basket_trail_peak = self.total_pos_profit
                self._basket_trail_start_ts = now_ts
                self._basket_trail_start_bal = float(self.account_balance or 0.0)
                self._basket_trail_below_since = 0.0
                self._basket_trail_pos_n = int(self.open_positions_count)
                logger.info(
                    f"🚀 [TREND TRAILING AKTÍV] Erős {net_dir} meglódulás (Conf:{c_conf * 100:.0f}% | Surge={_momentum_surge} | QwenHold={q_hold}) — "
                    f"nyertes futtatása! (Küszöb: +${basket_target:.2f}, MaxCél: +${runner_cap:.2f}, Jelenlegi: +${self.total_pos_profit:.2f})"
                )
                return False
            if _btc_stalemate_tp_mode:
                close_reason = (
                    f"🏆 [BTC ÁLLÓHÁBORÚ KILÉPÉS $0.50] Össz lebegő: +${self.total_pos_profit:.2f} >= +${basket_target:.2f} "
                    f"({self.open_positions_count} poz, stale={_stale_sec_b:.0f}s)"
                )
            else:
                close_reason = (
                    f"🏆 [KOSÁR TP ELÉRVE] Össz lebegő: +${self.total_pos_profit:.2f} >= +${basket_target:.2f} "
                    f"({self.open_positions_count} poz)"
                )

        if (
            _btc_chain_tp
            and (not _btc_min_loss_exit)
            and (
                self.total_pos_profit <= 0.0
                or (_px_valid_b and _px_sum_b <= 0.0)
                or (_btc_stalemate_tp_mode and _px_valid_b and _px_sum_b < 0.42)
            )
        ):
            # Normál kosárzárás BTC-n kizárólag pozitív egyenleg / tőkenövekedés esetén engedélyezett!
            self._basket_trail_active = False
            return False

        if now_ts - getattr(self, "_last_basket_close_ts", 0.0) < 2.5:
            return False
        self._last_basket_close_ts = now_ts
        closed_pl_snap = float(self.total_pos_profit)
        trail_peak_snap = max(
            closed_pl_snap, float(getattr(self, "_basket_trail_peak", closed_pl_snap))
        )
        closed_n_snap = int(self.open_positions_count)
        net_lot_snap = float(max(0.01, abs(buy_lots - sell_lots)))
        _win_dir_snap = (
            1 if net_dir == "BULLISH" else (-1 if net_dir == "BEARISH" else 0)
        )
        if (
            _btc_chain_tp
            and _has_manual_pos
            and bool(getattr(self.copilot_cfg, "wingman_mode", True))
            and (
                _btc_min_loss_exit
                or ((not _explicit_user_tp) and max(closed_pl_snap, trail_peak_snap) < 3.00)
            )
        ):
            # Kézi nyitott pozíciók megóvása, de az összes függő pending törlése elsőként (whitelist nélkül!)
            self._pending_sweep_until_ts = max(
                float(getattr(self, "_pending_sweep_until_ts", 0.0) or 0.0),
                now_ts + 15.0,
            )
            self._cancel_all_live_pendings(
                "WINGMAN_LOSS_CLOSE" if _btc_min_loss_exit else "WINGMAN_CLOSE"
            )
            time.sleep(0.04)
            for _bp_c in list(self.live_positions or []):
                if int(_bp_c.get("ticket", 0)) in _bot_tix_chk:
                    self.send_ea_command(f"CLOSE_POS|{int(_bp_c['ticket'])}")
                    time.sleep(0.03)
        else:
            self._close_basket_orders_safe(
                _duelist_ready or _btc_chain_tp,
                keep_counter_pends=(closed_pl_snap > 0.0),
                win_dir=_win_dir_snap,
            )
        logger.info(f"{close_reason} → Minden zárva! (EQ: ${self.account_equity:,.2f})")
        _ep_max_dd_snap = max(
            float(getattr(self, "_meta_ep_max_dd", 0.0) or 0.0),
            abs(min(0.0, float(getattr(self, "_btc_basket_min_pl", 0.0) or 0.0))),
        )
        self.grid55_deployed = False
        self.realized_grid_bank = 0.0
        self._basket_trail_active = False
        self._basket_trail_peak = 0.0
        self._basket_trail_start_bal = 0.0
        self._basket_trail_below_since = 0.0
        self._btc_basket_min_pl = 0.0
        _ep_src = (
            "BTC_MIN_LOSS_BASKET"
            if _btc_min_loss_exit
            else (
                "HARVEST_BASKET"
                if "HARVEST_BASKET" in close_reason
                else (
                    "TREND_TRAILING"
                    if ("TRAILING" in close_reason or "RUNNER" in close_reason)
                    else "KOSAR_TP"
                )
            )
        )
        if _duelist is not None:
            _duelist.on_round_closed(
                realized_pnl_usd=closed_pl_snap,
                peak_pnl_usd=trail_peak_snap,
                source=_ep_src,
                now_ts=now_ts,
                rl_enabled=bool(getattr(self.copilot_cfg, "rl_enabled", True)),
            )
        _smeta = getattr(self, "strategic_meta", None)
        if _smeta is not None and bool(getattr(self.copilot_cfg, "rl_enabled", True)):
            try:
                _lot_norm_sm = max(1.0, float(net_lot_snap) / 0.01)
                _wave_move = (
                    abs(
                        float(self.last_bid)
                        - float(
                            getattr(self, "_meta_wave_start_px", 0.0) or self.last_bid
                        )
                    )
                    if float(getattr(self, "_meta_wave_start_px", 0.0) or 0.0) > 0
                    else 0.0
                )
                _missed_w = (
                    max(0.0, (_wave_move * 0.50) - (closed_pl_snap / _lot_norm_sm))
                    if (_wave_move >= 3.5 and closed_n_snap <= 1)
                    else 0.0
                )
                _sm_upd = _smeta.learn_from_episode(
                    realized_pnl_norm=closed_pl_snap / _lot_norm_sm,
                    max_dd_norm=float(getattr(self, "_meta_ep_max_dd", 0.0))
                    / _lot_norm_sm,
                    missed_wave_norm=_missed_w,
                    source="BASKET",
                )
                self._meta_ep_max_dd = 0.0
                self._meta_wave_start_px = 0.0
                if _sm_upd.get("updated"):
                    logger.info(
                        f"🧠 [META-NN RL #{_sm_upd['live_updates']}] EpRew={_sm_upd['ep_rew']:+.2f} | Replay={_sm_upd['replay']} | KL={_sm_upd['kl']:.4f}"
                    )
            except Exception as _sme_rl:
                logger.debug(f"StrategicMetaBrain learn hiba: {_sme_rl}")
        if self._is_btc_fa_lgbm_mcts_active():
            try:
                _bc_res = self.btc_fa_lgbm_mcts_chain.on_episode_closed(
                    realized_pnl_usd=closed_pl_snap,
                    max_dd_usd=_ep_max_dd_snap,
                    source=_ep_src,
                    rl_enabled=bool(getattr(self.copilot_cfg, "rl_enabled", True)),
                )
                if _bc_res.get("recorded", 0) > 0:
                    logger.info(
                        f"🌲⚔️ [BTC FA-LGBM+MCTS] Epizód tanulás: +{int(_bc_res['recorded'])} minta (Össz={int(_bc_res.get('samples', 0))}, Retrain={bool(_bc_res.get('retrained'))})"
                    )
            except Exception as _bce_ep:
                logger.debug(f"BTC Fa-LGBM+MCTS episode learn hiba: {_bce_ep}")
        _ema_win = float(getattr(self, "_avg_win_basket_pl", 1.20))
        _pos_close_rew = 0.0
        if closed_pl_snap > 0.0:
            _pos_close_rew = min(
                35.0,
                closed_pl_snap * 3.5 + 1.15 * (closed_pl_snap**1.65),
            )
            if closed_pl_snap > _ema_win:
                _pos_close_rew = min(40.0, _pos_close_rew * 1.25)
            self._avg_win_basket_pl = 0.85 * _ema_win + 0.15 * closed_pl_snap
        elif closed_pl_snap < 0.0:
            _ac = abs(closed_pl_snap)
            _pos_close_rew = -min(30.0, _ac * 3.2 + 0.75 * (_ac**1.4))
        self._pending_extra_reward += _pos_close_rew
        self._update_auto_sizing_on_close(closed_n_snap, closed_pl_snap, now_ts)
        if (
            closed_pl_snap >= 0.50
            and net_dir in ("BULLISH", "BEARISH")
            and self.last_bid > 0
        ):
            self._post_close_watch = {
                "ts": now_ts,
                "px": float(self.last_bid),
                "dir": net_dir,
                "closed_pl": closed_pl_snap,
                "lot": net_lot_snap,
                "max_extra": 0.0,
            }
        self.closed_tickets_cooldown.clear()
        _cd_on = bool(getattr(self.copilot_cfg, "cooldown_enabled", False))
        _cd_min = float(getattr(self.copilot_cfg, "cooldown_min", 0.0))
        wait_sec = (
            0.0
            if ((not _cd_on) or (_cd_min <= 0.0))
            else (8.0 if c_bias != "NEUTRAL" else 15.0)
        )
        self._post_round_wait_until = now_ts + wait_sec
        if wait_sec > 0.0:
            logger.info(
                f"⏸️ [MENET UTÁNI SZÜNET] {wait_sec:.0f}s várakozás irány-ellenőrzésre (Konszenzus: {c_bias})"
            )
        self.last_signal_time = now_ts
        self._log_decision_event(
            "close",
            {
                "reason": "BASKET_OR_TRAIL",
                "n_pos": closed_n_snap,
                "pnl_usd": round(closed_pl_snap, 2),
                "detail": close_reason,
            },
            now_ts,
        )
        return True

    def _update_post_close_regret(self, now_ts: float):
        """Zárás utáni 45s árfolyam-követés: tanul belőle, ha korán vágta el a $10-os meglódulást."""
        w = getattr(self, "_post_close_watch", None)
        if not w or self.last_bid <= 0:
            return
        mult = (
            1.0 if self.as_bait.is_btc else (100000.0 if self.as_bait.is_eur else 100.0)
        )
        d_px = (
            (float(self.last_bid) - w["px"])
            if w["dir"] == "BULLISH"
            else (w["px"] - float(self.last_bid))
        )
        extra_usd = d_px * mult * w["lot"]
        w["max_extra"] = max(w["max_extra"], extra_usd)
        age = now_ts - w["ts"]
        if age >= 45.0 or self.open_positions_count >= 2:
            mx = float(w["max_extra"])
            cpl = float(w["closed_pl"])
            if mx > max(1.50, cpl * 0.80):
                regret_pen = min(3.5, mx * 0.35)
                self._pending_extra_reward -= regret_pen
                logger.info(
                    f"🧠 [POST-CLOSE REGRET] Zárt +${cpl:.2f}, de még +${mx:.2f}-t ment {age:.0f}s alatt → RL korrekció: -{regret_pen:.2f}"
                )
            elif mx < cpl * 0.25:
                self._pending_extra_reward += 0.5
                logger.info(
                    f"🎯 [POST-CLOSE CSÚCS] Jó zárás +${cpl:.2f} (utómozgás csak +${mx:.2f}) → RL bónusz: +0.50"
                )
            self._post_close_watch = None

    def _auto_sizing_path(self) -> str:
        return f"/data/LGBM_copilot/state/auto_sizing_{self.symbol}.json"

    def _load_auto_sizing(self):
        try:
            p = self._auto_sizing_path()
            if os.path.exists(p):
                with open(p, "r", encoding="utf-8") as f:
                    d = json.load(f)
                self._auto_max_pos = max(
                    4,
                    min(
                        self._eff_max_pos(),
                        int(d.get("max_pos", self._auto_max_pos)),
                    ),
                )
                self._auto_rings = max(
                    2,
                    min(
                        int(self.copilot_cfg.pend_rings),
                        int(d.get("rings", self._auto_rings)),
                    ),
                )
                self._auto_dist_mult = max(
                    0.65, min(2.2, float(d.get("dist_mult", 1.0)))
                )
        except Exception:
            pass

    def _save_auto_sizing(self):
        try:
            p = self._auto_sizing_path()
            with open(p + ".tmp", "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "symbol": self.symbol,
                        "max_pos": int(self._auto_max_pos),
                        "rings": int(self._auto_rings),
                        "dist_mult": round(float(self._auto_dist_mult), 2),
                        "ts": time.time(),
                    },
                    f,
                    indent=2,
                )
            os.replace(p + ".tmp", p)
        except Exception:
            pass

    def _update_auto_sizing_on_close(self, n_pos: int, closed_pl: float, now_ts: float):
        """Ön-szabályozó tanulás: pozíciószám, gyűrűszám és elhelyezési távolság finomhangolása."""
        self._last_idle_sizing_ts = now_ts
        cfg_mp = max(4, self._eff_max_pos())
        cfg_rg = max(2, int(getattr(self.copilot_cfg, "pend_rings", 6) or 6))
        if n_pos > cfg_mp or closed_pl < 0.0:
            self._auto_max_pos = max(min(5, cfg_mp), self._auto_max_pos - 1)
            self._auto_rings = max(2, self._auto_rings - 1)
            self._auto_dist_mult = round(min(2.20, self._auto_dist_mult * 1.10), 2)
            logger.info(
                f"🧠 [AUTO-SIZING] Túlzsúfolt/vesztős kör ({n_pos} poz, ${closed_pl:+.2f}) "
                f"➔ MaxPos={self._auto_max_pos}, Gyűrű={self._auto_rings}, Táv×={self._auto_dist_mult}"
            )
        elif closed_pl >= 0.80:
            self._auto_dist_mult = round(max(0.80, self._auto_dist_mult * 0.96), 2)
            if self._auto_max_pos < cfg_mp:
                self._auto_max_pos += 1
            logger.info(
                f"🎯 [AUTO-SIZING] Tiszta profit ({n_pos} poz, +${closed_pl:.2f}) "
                f"➔ MaxPos={self._auto_max_pos}, Gyűrű={self._auto_rings}, Táv×={self._auto_dist_mult}"
            )
        self._save_auto_sizing()

    def _update_auto_sizing_idle(self, now_ts: float):
        if self.open_positions_count > 0:
            self._last_idle_sizing_ts = now_ts
            return
        if now_ts - getattr(self, "_last_idle_sizing_ts", now_ts) >= 90.0:
            self._last_idle_sizing_ts = now_ts
            cfg_rg = max(2, int(getattr(self.copilot_cfg, "pend_rings", 6) or 6))
            self._auto_dist_mult = round(max(0.65, self._auto_dist_mult * 0.93), 2)
            if self._auto_rings < min(cfg_rg, 6):
                self._auto_rings += 1
            self._save_auto_sizing()
            logger.info(
                f"🧲 [AUTO-SIZING ÜRES] 90s tétlenség ➔ közelebb húzva: Gyűrű={self._auto_rings}, Táv×={self._auto_dist_mult}"
            )

    def _reload_copilot_config_if_needed(self):
        from copilot_config import (
            get_config_mtime,
            load_copilot_config,
            write_config_ack,
        )

        cur_mt = get_config_mtime()
        if cur_mt > self._copilot_cfg_mtime:
            self._copilot_cfg_mtime = cur_mt
            self.copilot_cfg = load_copilot_config()
            self.learning_mode = "sl" if self.copilot_cfg.sl_enabled else "rl"
            self.as_bait.set_speed_mult(self.copilot_cfg.speed_mult)
            eff_spd_rel = max(0.5, float(self.copilot_cfg.speed_mult) * 2.0)
            self.analysis_interval_sec = max(0.12, 2.0 / eff_spd_rel)
            _cd_on = bool(getattr(self.copilot_cfg, "cooldown_enabled", False))
            _cd_min = float(getattr(self.copilot_cfg, "cooldown_min", 0.0))
            if (not _cd_on) or (_cd_min <= 0.0):
                self._profit_break_until = 0.0
                self._post_round_wait_until = 0.0
                if hasattr(self, "optuna_sniper_params") and isinstance(
                    self.optuna_sniper_params, dict
                ):
                    self.optuna_sniper_params["instant_cooldown"] = 0.0
            if self.copilot_cfg.wake_seq != self._last_wake_seq:
                self._last_wake_seq = self.copilot_cfg.wake_seq
                self.last_signal_time = 0.0
                self.last_analysis_time = 0.0
                self.last_stop_wall_time = 0.0
                self.last_trail_time = 0.0
                self._last_basket_close_ts = 0.0
                self.closed_tickets_cooldown.clear()
                self.as_bait.last_eval_ts = 0.0
                self.as_bait.last_pull_ts = 0.0
                self.as_bait.last_shuffle_ts = 0.0
                self.as_bait.last_instant_ts = 0.0
                logger.info(
                    f"⚡ [ÉBRESZTŐ] Kényszerített ébresztés (wake_seq={self._last_wake_seq}) — "
                    f"minden cooldown törölve, azonnali ciklus indul!"
                )
            _new_mseq = int(getattr(self.copilot_cfg, "manual_close_seq", 0))
            if _new_mseq != getattr(self, "_last_manual_close_seq", 0):
                self._last_manual_close_seq = _new_mseq
                _man_pl = float(self.total_pos_profit)
                _man_peak = max(
                    _man_pl, float(getattr(self, "_basket_trail_peak", _man_pl))
                )
                _man_cnt = int(self.open_positions_count)
                _now_mc = time.time()
                self._in_manual_close_cmd = True
                try:
                    self._close_basket_orders_safe(self._is_duelist_sole_ctrl())
                finally:
                    self._in_manual_close_cmd = False
                self.grid55_deployed = False
                self.realized_grid_bank = 0.0
                self._basket_trail_active = False
                self._basket_trail_peak = 0.0
                self._last_basket_close_ts = _now_mc
                self._post_round_wait_until = _now_mc + 20.0
                _man_rew = min(20.0, max(2.0, _man_pl * 2.5)) if _man_pl > 0.0 else 0.8
                self._pending_extra_reward += _man_rew
                _duel_mc = getattr(self, "tactical_duelist", None)
                if _duel_mc is not None:
                    _duel_mc.on_round_closed(
                        realized_pnl_usd=_man_pl,
                        peak_pnl_usd=_man_peak,
                        source="HUMAN_CLOSE",
                        human_rating=2.0 if _man_pl > 0.0 else 0.8,
                        now_ts=_now_mc,
                        rl_enabled=bool(getattr(self.copilot_cfg, "rl_enabled", True)),
                    )
                if self._is_btc_fa_lgbm_mcts_active():
                    try:
                        self.btc_fa_lgbm_mcts_chain.on_episode_closed(
                            realized_pnl_usd=_man_pl,
                            max_dd_usd=max(0.0, _man_peak - _man_pl),
                            source="HUMAN_CLOSE",
                            rl_enabled=bool(
                                getattr(self.copilot_cfg, "rl_enabled", True)
                            ),
                        )
                    except Exception:
                        pass
                logger.info(
                    f"👤 [EMBERI KOSÁR ZÁRÁS] Kézi gombnyomás (seq={_new_mseq}, {_man_cnt} poz, "
                    f"PnL=${_man_pl:+.2f}, Csúcs=${_man_peak:+.2f}) → Minden zárva & RL szakértői tanítás (+{_man_rew:.2f})!"
                )
                self._log_decision_event(
                    "close",
                    {
                        "reason": "HUMAN_CLOSE",
                        "n_pos": _man_cnt,
                        "pnl_usd": round(_man_pl, 2),
                    },
                    _now_mc,
                )
            _want_btc_m = bool(getattr(self.copilot_cfg, "use_btc_model", False))
            _btc_m_changed = _want_btc_m != bool(
                getattr(self, "_active_btc_model_mode", False)
            )
            if self.online_rl is not None:
                if _btc_m_changed and hasattr(self.online_rl, "set_force_btc_model"):
                    self.online_rl.set_force_btc_model(_want_btc_m)
                if self.online_rl.nn_profile != self.copilot_cfg.nn_profile:
                    self.online_rl.set_model_profile(self.copilot_cfg.nn_profile)
                self.online_rl.set_killzone_only(self.copilot_cfg.killzone_only)
            _new_rseq = int(getattr(self.copilot_cfg, "reload_seq", 0))
            if _btc_m_changed or (_new_rseq != getattr(self, "_last_reload_seq", 0)):
                self._last_reload_seq = _new_rseq
                self._active_btc_model_mode = _want_btc_m
                try:
                    _gym_p = self._resolve_gym_ppo_path(_want_btc_m)
                    if os.path.exists(_gym_p):
                        from stable_baselines3 import PPO as _SB3PPO

                        self.gym_ppo = _SB3PPO.load(_gym_p, device="cpu")
                    from online_regime_rl import OnlineRegimeAndRL

                    self.online_rl = OnlineRegimeAndRL(
                        nn_profile=self.copilot_cfg.nn_profile,
                        killzone_only=self.copilot_cfg.killzone_only,
                        symbol=self.symbol,
                        force_btc_model=_want_btc_m,
                    )
                    if hasattr(self, "_load_optuna_shap"):
                        self._load_optuna_shap()
                    try:
                        from tactical_duelist_brain import TacticalDuelistBrain as _TDB

                        self.tactical_duelist = _TDB(symbol=self.symbol)
                    except Exception:
                        pass
                    if getattr(self, "btc_fa_lgbm_mcts_chain", None) is not None:
                        try:
                            self.btc_fa_lgbm_mcts_chain.reload_model()
                        except Exception:
                            pass
                    logger.info(
                        f"🔄 [HOT-RELOAD MODELL] Frissített {'BTC_TWIN' if _want_btc_m else 'Natív'} Gym PPO + RL/NN betöltve! ({os.path.basename(_gym_p)}, seq={_new_rseq})"
                    )
                except Exception as _rle:
                    logger.warning(f"Hot-reload modell hiba: {_rle}")
            try:
                write_config_ack(
                    self.copilot_cfg,
                    os.getpid(),
                    symbol=self.symbol,
                    model_name=self._active_model_display_name(),
                )
            except Exception:
                pass

            logger.info(
                f"🎛️ [COPILOT CONFIG] SEQ={self.copilot_cfg.config_seq} | ACTIVE={self.copilot_cfg.trading_enabled} | "
                f"{self.copilot_cfg.nn_profile.upper()} | KZ={self.copilot_cfg.killzone_only} | "
                f"SL={self.copilot_cfg.sl_enabled} | RL={self.copilot_cfg.rl_enabled} | "
                f"Entry={self.copilot_cfg.entry_mode} | MaxPos={self.copilot_cfg.max_pos} | "
                f"Lot={self.copilot_cfg.lot_min:.2f}-{self.copilot_cfg.lot_max:.2f} | "
                f"Basket=${self.copilot_cfg.basket_tp:.2f} | TP=${self.copilot_cfg.tp_per_001:.2f} | "
                f"IndSL=${self.copilot_cfg.sl_per_001:.2f} | Prune=${self.copilot_cfg.pair_prune_min:.2f}"
            )

    def _is_market_still(self, now_ts: float) -> bool:
        """Igaz, ha a bróker algó / piac gyakorlatilag áll — ilyenkor a Copilot is megáll és nem nyüzsög."""
        ticks = getattr(self.as_bait, "ticks", None)
        if not ticks or len(ticks) < 3:
            return False
        recent = [b for ts, b, _ in ticks if now_ts - ts <= 20.0]
        if len(recent) < 2:
            return False
        rng_20s = max(recent) - min(recent)
        v, _, _ = self.as_bait.compute_micro_kinematics()
        is_btc = "BTC" in self.symbol
        is_eur = "EUR" in self.symbol
        rng_thr = 3.50 if is_btc else (0.00006 if is_eur else 0.35)
        vel_thr = 0.40 if is_btc else (0.00001 if is_eur else 0.04)
        return (rng_20s < rng_thr) and (abs(v) < vel_thr)

    def _redeploy_from_reserve_pool(
        self, order_kind: str, target_price: float, now_ts: float
    ) -> bool:
        """A ~20$-os tartalék kupacból vet be egy meglévő pendinget új létrehozása helyett."""
        is_btc = "BTC" in self.symbol
        is_eur = "EUR" in self.symbol
        pool_thr = 150.0 if is_btc else (0.0015 if is_eur else 15.0)
        dec = 5 if is_eur else 2
        upward = order_kind in ("SELL_LIMIT", "BUY_STOP")
        ref_px = self.last_ask if upward else self.last_bid
        if ref_px <= 0:
            return False
        for o in self.live_pendings or []:
            if o.get("order_kind") != order_kind:
                continue
            tk = int(o.get("ticket", 0))
            if tk in self.as_bait.in_flight_mods:
                continue
            opx = float(o.get("price", 0.0))
            cur_d = (opx - ref_px) if upward else (ref_px - opx)
            if cur_d >= pool_thr:
                tgt = round(float(target_price), dec)
                self.send_ea_command(f"MODIFY_ORDER|{tk}|{tgt:.{dec}f}")
                self._bot_sent_modifies[tk] = (tgt, now_ts)
                self.as_bait.in_flight_mods[tk] = (now_ts, tgt)
                logger.info(
                    f"♻️ [KUPACBÓL BEVETÉS] {order_kind} #{tk} ({opx:.{dec}f} ➔ {tgt:.{dec}f})"
                )
                return True
        return False

    def _poll_human_rl_feedback(self):
        """Emberi Pending RL jutalom / büntetés beolvasása a Copilot Panelről (minden agy azonnali tanításával)."""
        fb_path = "/data/LGBM_copilot/state/rl_feedback.json"
        if not os.path.exists(fb_path):
            return
        try:
            with open(fb_path, "r", encoding="utf-8") as f:
                fb = json.load(f)
            seq = int(fb.get("seq", 0))
            if seq <= 0 or seq <= self._last_rl_feedback_seq:
                return
            self._last_rl_feedback_seq = seq
            rew = float(fb.get("reward", 0.0))
            tk = int(fb.get("ticket", 0))
            kind = str(fb.get("order_kind", "PENDING"))
            px = float(fb.get("price", 0.0))
            dist = float(fb.get("dist", 0.0))
            scaled = rew * 2.5
            self._pending_extra_reward += scaled
            if self.online_rl is not None:
                self.rl_reward_history.append(round(scaled, 3))
                if len(self.rl_reward_history) > 100:
                    self.rl_reward_history = self.rl_reward_history[-100:]

            _rl_on_fb = bool(getattr(self.copilot_cfg, "rl_enabled", True))
            _duel_fb = getattr(self, "tactical_duelist", None)
            _d_res = None
            if _duel_fb is not None and hasattr(_duel_fb, "apply_human_feedback"):
                try:
                    _d_res = _duel_fb.apply_human_feedback(rew, rl_enabled=_rl_on_fb)
                except Exception as _de:
                    logger.debug(f"Duelist human feedback hiba: {_de}")

            _meta_fb = getattr(self, "strategic_meta", None)
            _m_res = None
            if self._is_btc_fa_lgbm_mcts_active():
                try:
                    _m_res = self.btc_fa_lgbm_mcts_chain.apply_human_feedback(
                        rew,
                        ticket=tk,
                        order_kind=kind,
                        rl_enabled=_rl_on_fb,
                    )
                except Exception as _bce_fb:
                    logger.debug(f"BTC Fa-LGBM+MCTS human feedback hiba: {_bce_fb}")
            elif _meta_fb is not None and hasattr(_meta_fb, "apply_human_feedback"):
                try:
                    _m_res = _meta_fb.apply_human_feedback(rew)
                except Exception as _me:
                    logger.debug(f"Meta human feedback hiba: {_me}")

            did_cancel = False
            if (
                rew < 0.0
                and tk > 0
                and tk in getattr(self, "_copilot_pending_tickets", set())
                and any(
                    int(o.get("ticket", 0)) == tk
                    for o in getattr(self, "live_pendings", [])
                )
            ):
                if self.send_ea_command(f"CANCEL|{tk}"):
                    did_cancel = True

            self._human_fb_count = int(getattr(self, "_human_fb_count", 0)) + 1
            now_ack = time.time()
            self._last_human_fb_ack = {
                "seq": seq,
                "ts": now_ack,
                "reward": rew,
                "ticket": tk,
                "order_kind": kind,
                "price": px,
                "duelist_upd": bool(_d_res and _d_res.get("updated")),
                "duelist_ep_rl": int(getattr(_duel_fb, "live_updates", 0) or 0)
                if _duel_fb is not None
                else 0,
                "meta_upd": bool(_m_res and _m_res.get("updated")),
                "meta_rl": int(
                    (
                        _m_res.get("live_updates", 0)
                        if isinstance(_m_res, dict)
                        and self._is_btc_fa_lgbm_mcts_active()
                        else 0
                    )
                    or (
                        getattr(_meta_fb, "live_updates", 0)
                        if _meta_fb is not None
                        else 0
                    )
                ),
                "cancelled": did_cancel,
                "count": self._human_fb_count,
            }
            try:
                with open(
                    "/data/LGBM_copilot/state/human_feedback_log.jsonl",
                    "a",
                    encoding="utf-8",
                ) as hf:
                    hf.write(json.dumps(self._last_human_fb_ack) + "\n")
            except Exception:
                pass

            tag = "👍 [EMBERI RL JUTALOM]" if rew > 0 else "👎 [EMBERI RL BÜNTETÉS]"
            _c_note = " | Pending TÖRÖLVE" if did_cancel else ""
            logger.info(
                f"{tag} Pending #{tk} ({kind} @ {px:.2f}, táv:{dist:+.2f}$) → reward={rew:+.1f} "
                f"(RL {scaled:+.2f} | DuelUpd={bool(_d_res and _d_res.get('updated'))} "
                f"MetaUpd={bool(_m_res and _m_res.get('updated'))}{_c_note})"
            )
            self._last_telemetry_ts = 0.0
            self._write_telemetry(now_ack)
        except Exception as _hfe:
            logger.debug(f"Human RL feedback hiba: {_hfe}")

    def _handle_clean_slate(self, now_ts: float) -> bool:
        """Tiszta lap indulás: megvárja a valós MT5 EA adatot (balance > 0), majd lezár minden korábbi pozíciót és pendinget."""
        want_clean = bool(
            self.clean_slate_pending
            or getattr(self.copilot_cfg, "clean_slate_pending", False)
        )
        if not want_clean:
            return False
        if self.account_balance <= 0.0:
            if now_ts - self._last_clean_slate_try_ts >= 30.0:
                self._last_clean_slate_try_ts = now_ts
                logger.info(
                    f"⏳ [CLEAN SLATE VÁRAKOZÁS] {self.symbol}: Várakozás élő MT5 EA csatlakozásra / piacnyitásra (Balance=0.0)..."
                )
            return True
        if self.open_positions_count == 0 and self.pending_orders_count == 0:
            self.clean_slate_pending = False
            if getattr(self.copilot_cfg, "clean_slate_pending", False):
                from copilot_config import save_copilot_config

                self.copilot_cfg.clean_slate_pending = False
                save_copilot_config(self.copilot_cfg)
            self.grid55_deployed = False
            self.realized_grid_bank = 0.0
            self.closed_tickets_cooldown.clear()
            self._basket_trail_active = False
            self._basket_trail_peak = 0.0
            logger.info(
                f"🧹 [CLEAN SLATE KÉSZ] {self.symbol}: 0 pozíció, 0 pending (Balance=${self.account_balance:,.2f}) — tiszta lappal indulunk!"
            )
            self._log_decision_event(
                "clean_slate",
                {"status": "DONE", "pos": 0, "pend": 0, "bal": self.account_balance},
                now_ts,
            )
            return False
        if now_ts - self._last_clean_slate_try_ts >= 5.0:
            self._last_clean_slate_try_ts = now_ts
            logger.info(
                f"🧹 [CLEAN SLATE FOLYAMATBAN] {self.symbol}: {self.open_positions_count} pozíció, "
                f"{self.pending_orders_count} pending lezárása/törlése..."
            )
            for cmd in ("CEASE_FIRE", "CLOSE_PENDINGS", "CLOSE_PROFIT", "CLOSE_LOSSES"):
                self.send_ea_command(cmd)
                time.sleep(0.05)
            for p in list(self.live_positions)[:6]:
                self.send_ea_command(f"CLOSE_POS|{int(p['ticket'])}")
                time.sleep(0.03)
            for o in list(self.live_pendings)[:6]:
                self.send_ea_command(f"CANCEL|{int(o['ticket'])}")
                time.sleep(0.03)
            self._log_decision_event(
                "clean_slate",
                {
                    "status": "CLOSING",
                    "pos": self.open_positions_count,
                    "pend": self.pending_orders_count,
                },
                now_ts,
            )
        return True

    def process_tick(self, data: dict):
        self._reload_copilot_config_if_needed()
        self._poll_human_rl_feedback()
        inc_sym = data.get("symbol")
        bid = float(data.get("bid", 0.0))
        ask = float(data.get("ask", 0.0))
        if bid <= 0:
            return
        if hasattr(self, "tick_hmm"):
            self.tick_hmm.on_tick(bid, ask, time.time())
        if ("hmm_surprise" in data) or ("hmm_score" in data):
            _now_hmm = time.time()
            self.live_hmm = {
                "state": str(data.get("hmm_state_name", "")),
                "score": float(data.get("hmm_score", 0.0) or 0.0),
                "surprise": float(data.get("hmm_surprise", 0.0) or 0.0),
                "kl": float(data.get("hmm_kl", 0.0) or 0.0),
                "entropy": float(data.get("hmm_entropy_norm", 0.0) or 0.0),
                "dq_speed": float(data.get("hmm_dq_speed", 0.0) or 0.0),
                "ret1": float(data.get("hmm_ret_1", 0.0) or 0.0),
                "ret5": float(data.get("hmm_ret_5", 0.0) or 0.0),
                "score_trans": float(data.get("hmm_score_trans", 0.0) or 0.0),
                "ts": _now_hmm,
            }
            if (
                self.live_hmm["surprise"] >= 1.00
                and (_now_hmm - getattr(self, "_last_hmm_shock_log_ts", 0.0)) >= 20.0
            ):
                self._last_hmm_shock_log_ts = _now_hmm
                logger.info(
                    f"🌊 [HMM REZSIMSOKK] {self.live_hmm['state']} | "
                    f"Surpr={self.live_hmm['surprise']:.3f} KL={self.live_hmm['kl']:.2f} "
                    f"H={self.live_hmm['entropy']:.2f} dqSpd={self.live_hmm['dq_speed']:.3f} "
                    f"Anom={self.live_hmm['score']:.2f}(Tr={self.live_hmm['score_trans']:.2f}) "
                    f"Ret1/5={self.live_hmm['ret1']:+.2f}/{self.live_hmm['ret5']:+.2f}"
                )

        inc_sym = data.get("symbol")
        if bid > 5000.0 and (not inc_sym or "XAU" in inc_sym):
            inc_sym = "BTCUSD"
        if inc_sym and inc_sym != self.symbol:
            logger.info(f"🔄 Szimbólum váltás érzékelve: {self.symbol} -> {inc_sym}")
            self.symbol = inc_sym
            self.max_spread = (
                0.55
                if ("XAU" in self.symbol.upper() or "GOLD" in self.symbol.upper())
                else 2.50
            )
            self.bulldozer = BulldozerGridEngine(
                symbol=self.symbol, lot_size=self.lot_size
            )
            self.as_bait = AvellanedaBaitEngine(
                symbol=self.symbol, lot_size=self.lot_size
            )
            self.as_bait.set_speed_mult(self.copilot_cfg.speed_mult)
            if self.online_rl is not None:
                self.online_rl.set_symbol(self.symbol)
            try:
                _gym_p_sw = self._resolve_gym_ppo_path(
                    bool(getattr(self.copilot_cfg, "use_btc_model", False))
                )
                if os.path.exists(_gym_p_sw):
                    from stable_baselines3 import PPO as _SB3PPO

                    self.gym_ppo = _SB3PPO.load(_gym_p_sw, device="cpu")
                    logger.info(f"🎮 [SZIMBÓLUM VÁLTÁS PPO] Betöltve: {_gym_p_sw}")
            except Exception as _gse:
                logger.warning(f"Szimbólum váltás PPO hiba: {_gse}")
            if hasattr(self, "tick_hmm"):
                from tick_hmm_guard import TickHMMGuard

                self.tick_hmm = TickHMMGuard(symbol=self.symbol)
            self._load_optuna_and_shap()
            self._load_auto_sizing()
            if self.as_bait.is_btc:
                if getattr(self, "btc_fa_lgbm_mcts_chain", None) is None:
                    try:
                        from btc_fa_lgbm_mcts_chain.btc_l5_orchestrator_fa_lgbm_mcts import (
                            BtcFaLgbmMctsChain,
                        )

                        self.btc_fa_lgbm_mcts_chain = BtcFaLgbmMctsChain(
                            symbol=self.symbol
                        )
                    except Exception:
                        self.btc_fa_lgbm_mcts_chain = None
            else:
                self.btc_fa_lgbm_mcts_chain = None
                self._last_btc_chain_telemetry = {}
            try:
                from copilot_config import write_config_ack

                write_config_ack(
                    self.copilot_cfg,
                    os.getpid(),
                    symbol=self.symbol,
                    model_name=self._active_model_display_name(),
                )
            except Exception:
                pass

        if "p_long" in data:
            self.hud_tcn = {
                "p_long": float(data.get("p_long", 0.33)),
                "p_short": float(data.get("p_short", 0.33)),
                "p_noise": float(data.get("p_noise", 0.34)),
            }
        if any(k in data for k in ("ind_delta", "ind_pulse", "ind_macd", "ind_mfi")):
            prev_ind = getattr(self, "live_indicators", {}) or {}
            self.live_indicators = {
                "ind_delta": float(
                    data.get("ind_delta", prev_ind.get("ind_delta", 50.0))
                ),
                "ind_pulse": float(
                    data.get("ind_pulse", prev_ind.get("ind_pulse", 0.0))
                ),
                "ind_macd": float(data.get("ind_macd", prev_ind.get("ind_macd", 0.0))),
                "ind_mfi": float(data.get("ind_mfi", prev_ind.get("ind_mfi", 50.0))),
                "ts": time.time(),
            }

        self.last_bid = bid
        self.last_ask = ask
        self.spread = round(ask - bid, 2)
        now_ts_15 = time.time()
        if self.strategy_mode == "as_bait" and bid > 0.0 and ask > 0.0:
            self.as_bait.record_tick(bid, ask, now_ts_15)
        if now_ts_15 - self.last_15s_sample >= 15.0:
            self.bid_15s_ring.append(bid)
            if len(self.bid_15s_ring) > 30:
                self.bid_15s_ring.pop(0)
            self.last_15s_sample = now_ts_15

        # Valós MT5 pozíciók és pendingek feldolgozása a HUD tömbökből
        now_ts_pos = time.time()
        _skip_empty_pos_glitch = False
        if "pos_tickets" in data:
            p_tix = data.get("pos_tickets", [])
            _eq_chk_g = float(
                data.get("equity", self.account_equity) or self.account_equity
            )
            _bal_chk_g = float(
                data.get("balance", self.account_balance) or self.account_balance
            )
            if len(p_tix) == 0 and len(self.live_positions) > 0:
                if getattr(self, "_empty_pos_first_ts", 0.0) <= 0.0:
                    self._empty_pos_first_ts = now_ts_pos
                if (now_ts_pos - self._empty_pos_first_ts) < 1.2 or abs(
                    _eq_chk_g - _bal_chk_g
                ) > 0.05:
                    _skip_empty_pos_glitch = True
            else:
                self._empty_pos_first_ts = 0.0
        if "pos_tickets" in data and (not _skip_empty_pos_glitch):
            p_tix = data.get("pos_tickets", [])
            p_typ = data.get("pos_types", [])
            p_prc = data.get("pos_prices", [])
            p_vol = data.get("pos_volumes", data.get("pos_lots", []))
            p_prof = data.get("pos_profits", [])
            mult = (
                1.0
                if "BTC" in self.symbol
                else (
                    10.0
                    if ("US500" in self.symbol or "SP500" in self.symbol)
                    else 100.0
                )
            )
            total_mt5_pl = float(data.get("pos_profit", 0.0))

            active_tix = {int(tk) for tk in p_tix}
            for old_tk in list(self.ticket_lots.keys()):
                if old_tk not in active_tix:
                    self.ticket_lots.pop(old_tk, None)
            _ver_lots = getattr(self, "_verified_ticket_lots", None)
            if _ver_lots is None:
                self._verified_ticket_lots = set()
                _ver_lots = self._verified_ticket_lots
            _ver_lots.intersection_update(active_tix)
            _bot_open = getattr(self, "_bot_opened_tickets", None)
            if _bot_open is None:
                self._bot_opened_tickets = set()
                _bot_open = self._bot_opened_tickets
            _bot_open.intersection_update(active_tix)

            _known_pos = getattr(self, "_known_pos_tix", None)
            if _known_pos is None:
                self._known_pos_tix = set()
                _known_pos = self._known_pos_tix
            _rec_filled = getattr(self, "_recent_bot_filled_pends", None)
            if _rec_filled is None:
                self._recent_bot_filled_pends = {}
                _rec_filled = self._recent_bot_filled_pends
            for _rf_tk in list(_rec_filled.keys()):
                if now_ts_pos - float(_rec_filled[_rf_tk]) > 30.0:
                    _rec_filled.pop(_rf_tk, None)

            parsed_pos = []
            unknown_lot_indices = []
            for idx, tk in enumerate(p_tix):
                tk_int = int(tk)
                pt = p_typ[idx] if idx < len(p_typ) else 1
                pp = float(p_prc[idx]) if idx < len(p_prc) else 0.0
                dir_s = "BUY" if pt == 1 else "SELL"
                pts = (bid - pp) if dir_s == "BUY" else (pp - ask)
                _is_new_pos = tk_int not in _known_pos

                # Valós lot feloldása: 1. EA pos_volumes, 2. bot pending/intent match, 3. verified cache, 4. fallback
                lot_known = False
                _intent_matched_now = False
                if idx < len(p_vol) and float(p_vol[idx]) > 0:
                    pos_lot = round(float(p_vol[idx]), 2)
                    self.ticket_lots[tk_int] = pos_lot
                    _ver_lots.add(tk_int)
                    lot_known = True
                elif tk_int in _ver_lots and tk_int in self.ticket_lots:
                    pos_lot = self.ticket_lots[tk_int]
                    lot_known = True
                elif tk_int in self.pending_lots:
                    pos_lot = self.pending_lots.pop(tk_int)
                    self.ticket_lots[tk_int] = pos_lot
                    _ver_lots.add(tk_int)
                    if tk_int in getattr(self, "_copilot_pending_tickets", set()):
                        _bot_open.add(tk_int)
                    lot_known = True
                elif _is_new_pos and tk_int not in _bot_open:
                    pos_lot = self._match_intent_lot(
                        dir_s, pp, now_ts_pos, is_pending=False
                    )
                    if getattr(self, "_last_intent_matched", False):
                        _intent_matched_now = True
                        self.ticket_lots[tk_int] = pos_lot
                        _ver_lots.add(tk_int)
                        _bot_open.add(tk_int)
                        lot_known = True
                    elif tk_int in self.ticket_lots:
                        pos_lot = self.ticket_lots[tk_int]
                    else:
                        self.ticket_lots[tk_int] = pos_lot
                else:
                    # Meglévő (már látott) pozíció SOHA nem fogyaszthat el új order-intentet!
                    pos_lot = self.ticket_lots.get(tk_int, float(self.lot_size))
                    self.ticket_lots[tk_int] = pos_lot

                if _is_new_pos and tk_int not in _bot_open:
                    if (
                        tk_int in getattr(self, "_copilot_pending_tickets", set())
                        or tk_int in _rec_filled
                    ):
                        _bot_open.add(tk_int)
                    elif not _intent_matched_now:
                        self._match_intent_lot(dir_s, pp, now_ts_pos, is_pending=False)
                        if getattr(self, "_last_intent_matched", False):
                            _bot_open.add(tk_int)

                if idx < len(p_prof):
                    pnl_est = round(float(p_prof[idx]), 2)
                    if (
                        (not lot_known)
                        and abs(pts * mult) >= 1.5
                        and abs(pnl_est) >= 0.05
                        and (pnl_est * pts > 0.0)
                    ):
                        _max_inf_lot = max(1.00, float(self.copilot_cfg.lot_max) * 10.0)
                        _inf_p_lot = round(max(0.01, pnl_est / (pts * mult)), 2)
                        if 0.01 <= _inf_p_lot <= _max_inf_lot:
                            pos_lot = _inf_p_lot
                            self.ticket_lots[tk_int] = _inf_p_lot
                            lot_known = True
                else:
                    pnl_est = round(pts * pos_lot * mult, 2)
                if not lot_known:
                    unknown_lot_indices.append((len(parsed_pos), pts))
                parsed_pos.append(
                    {
                        "ticket": tk_int,
                        "type": dir_s,
                        "price": pp,
                        "lot": pos_lot,
                        "pnl_usd": pnl_est,
                    }
                )

            # Pontos MT5 pos_profit visszacsatolás ha nincs külön pos_profits tömb (kézi 0.05-0.50+ lotok pontos felismerése!)
            _max_safe_lot = max(1.00, float(self.copilot_cfg.lot_max) * 10.0)
            if parsed_pos and not p_prof:
                if len(parsed_pos) == 1:
                    p0 = parsed_pos[0]
                    pts0 = (
                        (bid - p0["price"])
                        if p0["type"] == "BUY"
                        else (p0["price"] - ask)
                    )
                    if unknown_lot_indices and abs(pts0 * mult) >= 1.5:
                        inf_lot = round(max(0.01, total_mt5_pl / (pts0 * mult)), 2)
                        if 0.01 <= inf_lot <= _max_safe_lot:
                            p0["lot"] = inf_lot
                            self.ticket_lots[p0["ticket"]] = inf_lot
                    p0["pnl_usd"] = round(total_mt5_pl, 2)
                else:
                    # Ha több ismeretlen kézi lot van (pl. 6x 0.10 lot és az EA nem küld pos_volumes-t),
                    # a teljes 0.01-es össz-PnL és a valós MT5 pos_profit arányából kiszámoljuk a valódi lotot!
                    _unk_idx_set = {ui for ui, _ in unknown_lot_indices}
                    _u_001_sum = sum(
                        u_pts * 0.01 * mult for _, u_pts in unknown_lot_indices
                    )
                    _known_pl_sum = sum(
                        p["pnl_usd"]
                        for i, p in enumerate(parsed_pos)
                        if i not in _unk_idx_set
                    )
                    _needed_unk_pl = total_mt5_pl - _known_pl_sum
                    if (
                        len(unknown_lot_indices) >= 2
                        and abs(_u_001_sum) >= 0.80
                        and (_needed_unk_pl * _u_001_sum > 0.0)
                    ):
                        _scale_est = _needed_unk_pl / _u_001_sum
                        _lot_est = round(max(0.01, 0.01 * _scale_est), 2)
                        if 0.02 <= _lot_est <= _max_safe_lot:
                            for ui, u_pts in unknown_lot_indices:
                                parsed_pos[ui]["lot"] = _lot_est
                                self.ticket_lots[parsed_pos[ui]["ticket"]] = _lot_est
                                parsed_pos[ui]["pnl_usd"] = round(
                                    u_pts * _lot_est * mult, 2
                                )
                    sum_raw = sum(p["pnl_usd"] for p in parsed_pos)
                    diff = round(total_mt5_pl - sum_raw, 2)
                    if len(unknown_lot_indices) == 1 and abs(diff) > 0.20:
                        u_idx, u_pts = unknown_lot_indices[0]
                        if abs(u_pts * mult) >= 1.5:
                            known_sum = sum(
                                p["pnl_usd"]
                                for i, p in enumerate(parsed_pos)
                                if i != u_idx
                            )
                            needed_pnl = total_mt5_pl - known_sum
                            inf_lot = round(
                                max(0.01, needed_pnl / (u_pts * mult)),
                                2,
                            )
                            if (
                                0.01 <= inf_lot <= _max_safe_lot
                                and abs(needed_pnl)
                                <= abs(u_pts * mult) * _max_safe_lot * 1.15
                            ):
                                parsed_pos[u_idx]["lot"] = inf_lot
                                self.ticket_lots[parsed_pos[u_idx]["ticket"]] = inf_lot
                                parsed_pos[u_idx]["pnl_usd"] = round(needed_pnl, 2)
                                diff = 0.0
                    # Ha egy pozíció rejtett 0.02+ lotja okozza a diff-et (pl. restart után), keressük meg pontosan
                    if abs(diff) > 0.45:
                        best_cand = None
                        best_rem = abs(diff)
                        for ci, cp in enumerate(parsed_pos):
                            c_pts = (
                                (bid - cp["price"])
                                if cp["type"] == "BUY"
                                else (cp["price"] - ask)
                            )
                            if abs(c_pts * mult) < 1.2 or (c_pts * diff <= 0):
                                continue
                            for d_lot in (0.01, 0.02):
                                if cp["lot"] + d_lot > _max_safe_lot:
                                    continue
                                new_diff = diff - (c_pts * d_lot * mult)
                                if abs(new_diff) < min(best_rem, 0.30 * abs(diff)):
                                    best_rem = abs(new_diff)
                                    best_cand = (ci, d_lot, new_diff)
                        if best_cand is not None:
                            ci, d_lot, new_diff = best_cand
                            parsed_pos[ci]["lot"] = round(
                                parsed_pos[ci]["lot"] + d_lot, 2
                            )
                            self.ticket_lots[parsed_pos[ci]["ticket"]] = parsed_pos[ci][
                                "lot"
                            ]
                            c_pts = (
                                (bid - parsed_pos[ci]["price"])
                                if parsed_pos[ci]["type"] == "BUY"
                                else (parsed_pos[ci]["price"] - ask)
                            )
                            parsed_pos[ci]["pnl_usd"] = round(
                                c_pts * parsed_pos[ci]["lot"] * mult, 2
                            )
                            diff = round(new_diff, 2)
                    # Apró swap/jutalék/tick-eltérés szétosztása szigorúan lot-arányosan (nincs hamis csúcs-felfújás!)
                    if abs(diff) > 0.01:
                        tot_lots = sum(p["lot"] for p in parsed_pos) or 1.0
                        for p in parsed_pos:
                            _w_d = p["lot"] / tot_lots
                            p["pnl_usd"] = round(p["pnl_usd"] + diff * _w_d, 2)

            # Egyedi lezárt pozíciók detektálása és jutalmazása / büntetése a BTC láncban (valós egyenleg-deltával egyedül záródó lábnál)
            _prev_btc_snap = getattr(self, "_btc_prev_pos_snapshot", {})
            _cur_bal_ic = float(
                data.get("balance", self.account_balance) or self.account_balance
            )
            _prev_bal_ic = float(getattr(self, "_btc_prev_balance", 0.0) or 0.0)
            if (
                self._is_btc_fa_lgbm_mcts_active()
                and self.copilot_cfg.trading_enabled
                and _prev_btc_snap
            ):
                _closed_tks_ic = [
                    _tk for _tk in _prev_btc_snap if _tk not in active_tix
                ]
                _bal_d_ic = (
                    round(_cur_bal_ic - _prev_bal_ic, 2)
                    if (
                        len(_closed_tks_ic) == 1
                        and _prev_bal_ic > 0.0
                        and _cur_bal_ic > 0.0
                    )
                    else None
                )
                for _c_tk in _closed_tks_ic:
                    _c_info = _prev_btc_snap[_c_tk]
                    _c_hold = max(
                        0.0, now_ts_pos - float(_c_info.get("first_ts", now_ts_pos))
                    )
                    _est_pl_ic = float(_c_info.get("pnl_usd", 0.0))
                    if (
                        _bal_d_ic is not None
                        and abs(_bal_d_ic) >= 0.01
                        and abs(_bal_d_ic - _est_pl_ic)
                        <= max(1.20, 2.0 * abs(_est_pl_ic) + 0.50)
                    ):
                        _realized_ic = _bal_d_ic
                    else:
                        _realized_ic = _est_pl_ic
                    try:
                        _ind_r = self.btc_fa_lgbm_mcts_chain.on_individual_close(
                            ticket=_c_tk,
                            side=str(_c_info.get("type", "BUY")),
                            pnl_usd=_realized_ic,
                            hold_sec=_c_hold,
                            peak_pnl_usd=float(_c_info.get("peak_pnl", _est_pl_ic)),
                            rl_enabled=bool(
                                getattr(self.copilot_cfg, "rl_enabled", True)
                            ),
                        )
                        logger.info(
                            f"🎯 [BTC EGYEDI ZÁRÁS] #{_c_tk} {_c_info.get('type')} "
                            f"PnL:${_ind_r['pnl_usd']:+.2f} | Jut:+{_ind_r['ind_reward']:.2f} | "
                            f"Bün:-{_ind_r['ind_penalty']:.2f} | Minta:+{_ind_r['recorded']}"
                        )
                        if _realized_ic <= -0.25 and len(parsed_pos) == 0:
                            self._last_bot_close_pos_ts = now_ts_pos
                    except Exception as _ice:
                        logger.debug(f"BTC egyedi zárás tanítási hiba: {_ice}")
            if _cur_bal_ic > 0.0:
                self._btc_prev_balance = _cur_bal_ic

            _new_btc_snap: Dict[int, Dict[str, Any]] = {}
            for _p_sn in parsed_pos:
                _s_tk = int(_p_sn["ticket"])
                _old_sn = _prev_btc_snap.get(_s_tk, {})
                _s_pnl = float(_p_sn["pnl_usd"])
                _new_btc_snap[_s_tk] = {
                    "type": _p_sn["type"],
                    "lot": _p_sn["lot"],
                    "price": _p_sn["price"],
                    "pnl_usd": _s_pnl,
                    "peak_pnl": max(float(_old_sn.get("peak_pnl", _s_pnl)), _s_pnl),
                    "first_ts": float(
                        _old_sn.get(
                            "first_ts", self.pos_first_seen.get(_s_tk, now_ts_pos)
                        )
                    ),
                }
            self._btc_prev_pos_snapshot = _new_btc_snap

            self._known_pos_tix = set(active_tix)
            self.live_positions = parsed_pos
            _prev_open_pos_cnt = int(getattr(self, "open_positions_count", 0) or 0)
            self.open_positions_count = len(parsed_pos)
            self.total_pos_profit = total_mt5_pl
            self._save_bot_tickets()
        elif "positions" in data:
            _prev_open_pos_cnt = int(getattr(self, "open_positions_count", 0) or 0)
            self.open_positions_count = len(data.get("positions", []))
        else:
            _prev_open_pos_cnt = int(getattr(self, "open_positions_count", 0) or 0)

        _skip_empty_pend_glitch = False
        if "pending_tickets" in data:
            o_tix = data.get("pending_tickets", [])
            if len(o_tix) == 0 and len(self.live_pendings) > 0:
                if getattr(self, "_empty_pend_first_ts", 0.0) <= 0.0:
                    self._empty_pend_first_ts = now_ts_pos
                if (now_ts_pos - self._empty_pend_first_ts) < 1.2:
                    _skip_empty_pend_glitch = True
            else:
                self._empty_pend_first_ts = 0.0
        if "pending_tickets" in data and (not _skip_empty_pend_glitch):
            o_tix = data.get("pending_tickets", [])
            o_typ = data.get("pending_types", [])
            o_prc = data.get("pending_prices", [])
            o_vol = data.get("pending_volumes", [])
            kind_map = {2: "BUY_LIMIT", 3: "SELL_LIMIT", 4: "BUY_STOP", 5: "SELL_STOP"}
            active_pend_tix = {int(tk) for tk in o_tix}
            if len(self.pending_lots) > 64:
                self.pending_lots = {
                    k: v for k, v in self.pending_lots.items() if k in active_pend_tix
                }
            parsed_pend = []
            for idx, tk in enumerate(o_tix):
                tk_int = int(tk)
                ot = o_typ[idx] if idx < len(o_typ) else 2
                op = float(o_prc[idx]) if idx < len(o_prc) else 0.0
                okind = kind_map.get(ot, f"TYPE_{ot}")
                oside = "BUY" if okind.startswith("BUY") else "SELL"
                if idx < len(o_vol) and float(o_vol[idx]) > 0:
                    p_lot = round(float(o_vol[idx]), 2)
                    self.pending_lots[tk_int] = p_lot
                elif tk_int not in self.pending_lots:
                    self.pending_lots[tk_int] = self._match_intent_lot(
                        oside, op, now_ts_pos, is_pending=True
                    )
                parsed_pend.append(
                    {
                        "ticket": tk_int,
                        "order_kind": okind,
                        "price": op,
                        "lot": self.pending_lots[tk_int],
                    }
                )
            self.live_pendings = parsed_pend
            self.pending_orders_count = len(parsed_pend)
            self.bulldozer.update_pending_tracking(parsed_pend)
        elif "pending_orders" in data:
            p_orders = data.get("pending_orders", [])
            self.pending_orders_count = len(p_orders)
            self.bulldozer.update_pending_tracking(p_orders)

        self._sweep_pendings_after_close(_prev_open_pos_cnt, now_ts_pos)

        if "balance" in data:
            self.account_balance = float(data.get("balance", 0.0))
        if "equity" in data:
            self.account_equity = float(data.get("equity", 0.0))
        if "free_margin" in data:
            self.account_free_margin = float(data.get("free_margin", 0.0))
        now_ts = time.time()
        self._update_session_pl_and_tp(now_ts)
        if self._handle_clean_slate(now_ts):
            self._write_telemetry(now_ts)
            return

        t_raw = (
            data.get("time_msc") or data.get("bridge_time_msc") or int(now_ts * 1000)
        )
        try:
            t_msc = int(t_raw)
        except Exception:
            t_msc = int(now_ts * 1000)
        sec = t_msc // 1000
        bar_min = (sec // 60) * 60

        _bar_vol_in = float(data.get("volume", 0.0) or 0.0)
        if self.current_bar is None or self.current_bar["time"] != bar_min:
            if self.current_bar is not None:
                self.bars.append(self.current_bar)
                _max_bars_cap = 10080 if getattr(self.as_bait, "is_btc", False) else 600
                if len(self.bars) > _max_bars_cap:
                    self.bars.pop(0)
            self.current_bar = {
                "time": bar_min,
                "open": bid,
                "high": bid,
                "low": bid,
                "close": bid,
                "tick_volume": _bar_vol_in if _bar_vol_in > 0 else 1.0,
            }
        else:
            self.current_bar["high"] = max(self.current_bar["high"], bid)
            self.current_bar["low"] = min(self.current_bar["low"], bid)
            self.current_bar["close"] = bid
            if _bar_vol_in > 0:
                self.current_bar["tick_volume"] = _bar_vol_in
            else:
                self.current_bar["tick_volume"] += 1.0

        if self.active_position:
            self.manage_active_position(bid, ask, now_ts)

        if self.strategy_mode == "as_bait":
            cur_pmap = {
                int(o["ticket"]): (o["order_kind"], float(o["price"]))
                for o in self.live_pendings
            }
            if self._sl_primed:
                _px_s_p = (
                    max(50.0, float(getattr(self, "last_atr_m1", 50.0) or 50.0))
                    if self.as_bait.is_btc
                    else (0.0008 if self.as_bait.is_eur else 1.0)
                )
                _p_intents = getattr(self, "_bot_pend_intents", None)
                if _p_intents is not None:
                    _p_intents[:] = [x for x in _p_intents if (now_ts - x[2]) <= 8.0]
                    for tk, (okind, opx) in cur_pmap.items():
                        if tk not in self._known_pendings_map:
                            _best_ii = -1
                            _best_sc = 1e18
                            for ii, (ikind, ipx, its) in enumerate(_p_intents):
                                if ikind != okind or (now_ts - its) > 6.0:
                                    continue
                                if ipx > 0 and abs(opx - ipx) > 1.25 * _px_s_p:
                                    continue
                                sc_i = (abs(opx - ipx) * 100.0 if ipx > 0 else 25.0) + (
                                    now_ts - its
                                )
                                if sc_i < _best_sc:
                                    _best_sc = sc_i
                                    _best_ii = ii
                            if _best_ii >= 0:
                                _p_intents.pop(_best_ii)
                                self._copilot_pending_tickets.add(tk)

                sl_active = (
                    self.learning_mode == "sl" or self.copilot_cfg.sl_enabled
                ) and self.online_rl is not None
                cur_v, _, cur_sigma = self.as_bait.compute_micro_kinematics()
                tau_s = self.as_bait.get_safe_latency_sec()
                buys_n = sum(1 for p in self.live_positions if p["type"] == "BUY")
                sells_n = len(self.live_positions) - buys_n

                if sl_active:
                    _h_t1 = (
                        22.0
                        if self.as_bait.is_btc
                        else (0.0005 if self.as_bait.is_eur else 1.80)
                    )
                    _h_t2 = (
                        48.0
                        if self.as_bait.is_btc
                        else (0.0012 if self.as_bait.is_eur else 3.00)
                    )
                    _mv_thr = (
                        1.5
                        if self.as_bait.is_btc
                        else (0.00015 if self.as_bait.is_eur else 0.35)
                    )
                    _kentaur_sl_mute = bool(
                        getattr(self.copilot_cfg, "sl_duelist_mode", False)
                    )
                    for tk, (okind, opx) in cur_pmap.items():
                        dist = abs(
                            opx - (ask if okind in ("SELL_LIMIT", "BUY_STOP") else bid)
                        )
                        h_arm = 0 if dist <= _h_t1 else (1 if dist <= _h_t2 else 2)
                        if tk not in self._known_pendings_map and (
                            now_ts - self._bot_last_firegrid_ts > 3.5
                        ):
                            if not _kentaur_sl_mute:
                                self.online_rl.learn_from_human(
                                    self.open_positions_count,
                                    abs(buys_n - sells_n),
                                    len(cur_pmap),
                                    int(self.last_has_ssl or self.last_has_bsl),
                                    self.total_pos_profit,
                                    cur_v,
                                    cur_sigma,
                                    tau_s,
                                    h_arm,
                                    reason=f"NEW_{okind}@{opx:.2f}",
                                )
                        elif tk in self._known_pendings_map:
                            old_px = self._known_pendings_map[tk][1]
                            if abs(opx - old_px) > _mv_thr:
                                bot_mod = self._bot_sent_modifies.get(tk)
                                is_bot = (
                                    bot_mod
                                    and abs(bot_mod[0] - opx) < _mv_thr
                                    and (now_ts - bot_mod[1] < 4.0)
                                )
                                if (not is_bot) and (not _kentaur_sl_mute):
                                    self.online_rl.learn_from_human(
                                        self.open_positions_count,
                                        abs(buys_n - sells_n),
                                        len(cur_pmap),
                                        int(self.last_has_ssl or self.last_has_bsl),
                                        self.total_pos_profit,
                                        cur_v,
                                        cur_sigma,
                                        tau_s,
                                        h_arm,
                                        reason=f"MOVE_{okind}({old_px:.2f}->{opx:.2f})",
                                    )

                # Emberi pending-törlés detektálása: ha a Copilot által tett pending eltűnt,
                # nem a bot törölte és nem is teljesült → automatikus RL büntetés!
                manual_del_happened = False
                for tk, (okind, opx) in self._known_pendings_map.items():
                    if (
                        tk not in cur_pmap
                        and (now_ts - self._bot_last_cancel_ts > 8.0)
                        and self.open_positions_count <= self._prev_pos_count_sl
                        and abs(bid - opx) > max(abs(ask - bid) * 2.0, 0.35)
                    ):
                        is_copilot_pend = tk in self._copilot_pending_tickets
                        self._copilot_pending_tickets.discard(tk)
                        if is_copilot_pend:
                            if not hasattr(self, "_recent_bot_filled_pends"):
                                self._recent_bot_filled_pends = {}
                            self._recent_bot_filled_pends[tk] = now_ts
                            self._pending_extra_reward -= 2.5
                            if self.online_rl is not None:
                                self.rl_reward_history.append(-2.5)
                                if len(self.rl_reward_history) > 100:
                                    self.rl_reward_history = self.rl_reward_history[
                                        -100:
                                    ]
                            logger.info(
                                f"👎 [EMBERI PENDING TÖRLÉS → RL BÜNTETÉS] "
                                f"Copilot pending #{tk} ({okind} @ {opx:.2f}) törölve → RL -2.50"
                            )
                            manual_del_happened = True
                            if sl_active and (
                                not bool(
                                    getattr(self.copilot_cfg, "sl_duelist_mode", False)
                                )
                            ):
                                self.online_rl.learn_from_human(
                                    self.open_positions_count,
                                    abs(buys_n - sells_n),
                                    len(cur_pmap),
                                    int(self.last_has_ssl or self.last_has_bsl),
                                    self.total_pos_profit,
                                    cur_v,
                                    cur_sigma,
                                    tau_s,
                                    2,
                                    reason=f"MANUAL_CANCEL_{okind}#{tk}",
                                )
                if manual_del_happened:
                    self._last_telemetry_ts = 0.0
                    self._write_telemetry(now_ts)
            else:
                if not bool(getattr(self.copilot_cfg, "wingman_mode", True)):
                    for tk in cur_pmap:
                        if self.copilot_cfg.trading_enabled:
                            self._copilot_pending_tickets.add(tk)
            if not hasattr(self, "_recent_bot_filled_pends"):
                self._recent_bot_filled_pends = {}
            if "pending_tickets" in data and (not _skip_empty_pend_glitch):
                for _stale_tk in list(self._copilot_pending_tickets):
                    if _stale_tk not in cur_pmap:
                        self._recent_bot_filled_pends[_stale_tk] = now_ts
                        self._copilot_pending_tickets.discard(_stale_tk)
                self._save_bot_pendings()
            for _rtk, _rts in list(self._recent_bot_filled_pends.items()):
                if (now_ts - float(_rts or 0.0)) > 120.0:
                    self._recent_bot_filled_pends.pop(_rtk, None)
            self._known_pendings_map = cur_pmap
            self._sl_primed = True
            self._prev_pos_count_sl = self.open_positions_count

            if self.copilot_cfg.trading_enabled:
                # Globális -$10 Kosár StopLoss / Reset akkor is figyel, ha restart után még nem deployed a grid!
                if self._trigger_arena_loss_reset(now_ts):
                    return

            if (
                self.grid55_deployed or self._is_btc_fa_lgbm_mcts_active()
            ) and self.copilot_cfg.trading_enabled:
                if getattr(getattr(self, "as_bait", None), "is_btc", False):
                    self._refresh_btc_academy_signals(now_ts)
                # Tickszintű Kosár-Aratás + Trend Trailing
                if self._check_basket_tp_or_trail(now_ts, min_positions=1):
                    return

                buy_pl_now = sum(
                    float(p["pnl_usd"])
                    for p in self.live_positions
                    if p["type"] == "BUY"
                )
                sell_pl_now = sum(
                    float(p["pnl_usd"])
                    for p in self.live_positions
                    if p["type"] == "SELL"
                )
                c_bias, _ = self._get_directional_consensus()
                # Tactical Duelist (PPO + 64-rollout PUCT-MCTS) vagy kizárólagos BTC Fa-LGBM+MCTS lánc
                _btc_chain_on = self._is_btc_fa_lgbm_mcts_active()
                _duelist = getattr(self, "tactical_duelist", None)
                _duel_on = bool(getattr(self.copilot_cfg, "duelist_enabled", True))
                _duel_dec = None
                if (not _btc_chain_on) and _duel_on and _duelist is not None:
                    # Összetett SMC (Polars + Chart State + SMC Bias + MTF védelem): ne oltsa ki egy lemaradó pivot!
                    _pp = getattr(self, "last_polars_pred", {}) or {}
                    _pp_sig = str(_pp.get("signal", "")).upper()
                    _pp_conf = float(_pp.get("confidence", 0.0))
                    _sp_st = getattr(self, "last_state_pred", {}) or {}
                    _sp_dir = str(_sp_st.get("direction", "WAIT")).upper()
                    _sp_prob = float(_sp_st.get("probability", 50.0))
                    _smc_b = str(getattr(self, "last_smc_bias", "NEUTRAL")).upper()
                    _mtf_b_d2 = str(self.mtf_drift.get("bias", "NEUTRAL")).upper()
                    _mtf_s_d2 = float(self.mtf_drift.get("strength", 0.0))
                    _mtf_signed_d = (
                        _mtf_s_d2
                        if _mtf_b_d2 == "BULLISH"
                        else (-_mtf_s_d2 if _mtf_b_d2 == "BEARISH" else 0.0)
                    )
                    _smc_score_d = 0.0
                    if _pp_sig in ("BUY", "LONG"):
                        _smc_score_d += 0.50 * min(
                            1.0, max(0.35, (_pp_conf - 45.0) / 40.0)
                        )
                    elif _pp_sig in ("SELL", "SHORT"):
                        _smc_score_d -= 0.50 * min(
                            1.0, max(0.35, (_pp_conf - 45.0) / 40.0)
                        )
                    if _sp_dir in ("BUY", "LONG"):
                        _smc_score_d += 0.30 * min(
                            1.0, max(0.30, (_sp_prob - 45.0) / 35.0)
                        )
                    elif _sp_dir in ("SELL", "SHORT"):
                        _smc_score_d -= 0.30 * min(
                            1.0, max(0.30, (_sp_prob - 45.0) / 35.0)
                        )
                    if _smc_b == "BULLISH":
                        _smc_score_d += 0.25 if _mtf_signed_d >= 0.0 else 0.08
                    elif _smc_b == "BEARISH":
                        _smc_score_d -= 0.25 if _mtf_signed_d <= 0.0 else 0.08
                    _smc_strength = max(-1.0, min(1.0, _smc_score_d))
                    _smc_sig = (
                        1
                        if _smc_strength >= 0.20
                        else (-1 if _smc_strength <= -0.20 else 0)
                    )

                    # Valódi TRA-TCN fúzió (Advisor MTF konszenzus + L/S szavazatkülönbség + Bridge hud_tcn)
                    _adv_tcn = self._read_advisor_tra_tcn()
                    _tcn_sig = 0
                    _tcn_edge_d = 0.0
                    if _adv_tcn:
                        _tc_pl = float(_adv_tcn.get("p_long", 0.33))
                        _tc_ps = float(_adv_tcn.get("p_short", 0.33))
                        _tc_dir = str(_adv_tcn.get("consensus", "HOLD")).upper()
                        _tc_agr = str(_adv_tcn.get("agreement", ""))
                        _adv_edge = _tc_pl - _tc_ps
                        # Ha agreement pl. "2L | 0S | 3H", erősítsük a finom különbséget
                        _bull_v = 0
                        _bear_v = 0
                        for _tok in _tc_agr.split("|"):
                            _tok = _tok.strip().upper()
                            if _tok.endswith("L") and _tok[:-1].isdigit():
                                _bull_v = int(_tok[:-1])
                            elif _tok.endswith("S") and _tok[:-1].isdigit():
                                _bear_v = int(_tok[:-1])
                        _vote_edge = (_bull_v - _bear_v) * 0.035
                        _hud_edge = float(self.hud_tcn.get("p_long", 0.33)) - float(
                            self.hud_tcn.get("p_short", 0.33)
                        )
                        _tcn_edge_d = (
                            (0.80 * _adv_edge + 0.20 * _vote_edge)
                            if _adv_tcn.get("source") == "academy_tcn_v3"
                            else (0.70 * _adv_edge + 0.20 * _vote_edge + 0.10 * _hud_edge)
                        )
                        if _tcn_edge_d >= 0.025 or any(
                            w in _tc_dir for w in ("LONG", "BUY", "BULL")
                        ):
                            _tcn_sig = 1
                        elif _tcn_edge_d <= -0.025 or any(
                            w in _tc_dir for w in ("SHORT", "SELL", "BEAR")
                        ):
                            _tcn_sig = -1
                    else:
                        _tcn_edge_d = float(self.hud_tcn.get("p_long", 0.33)) - float(
                            self.hud_tcn.get("p_short", 0.33)
                        )
                        _tcn_sig = (
                            1
                            if _tcn_edge_d >= 0.025
                            else (-1 if _tcn_edge_d <= -0.025 else 0)
                        )

                    _l_hmm = getattr(self, "live_hmm", {}) or {}
                    _l_hmm_fresh = (now_ts - float(_l_hmm.get("ts", 0.0))) <= 120.0
                    _l_hmm_anom = (
                        max(
                            float(_l_hmm.get("score", 0.0)),
                            min(1.0, float(_l_hmm.get("surprise", 0.0)) / 2.0),
                        )
                        if _l_hmm_fresh
                        else 0.0
                    )
                    _hmm_anom = max(
                        _l_hmm_anom,
                        float(getattr(self, "_academy_hmm_anom", 0.0) or 0.0),
                        0.85
                        if getattr(self, "_hmm_block_new", False)
                        else min(1.0, max(0.0, (float(cur_sigma) - 0.14) / 0.25)),
                    )
                    _polars_signed_d = 0.0
                    if _pp_sig in ("BUY", "LONG"):
                        _polars_signed_d = max(0.0, min(1.2, (_pp_conf - 45.0) / 45.0))
                    elif _pp_sig in ("SELL", "SHORT"):
                        _polars_signed_d = -max(0.0, min(1.2, (_pp_conf - 45.0) / 45.0))
                    _chart_signed_d = 0.0
                    if _sp_dir in ("BUY", "LONG"):
                        _chart_signed_d = max(0.0, min(1.2, (_sp_prob - 45.0) / 45.0))
                    elif _sp_dir in ("SELL", "SHORT"):
                        _chart_signed_d = -max(0.0, min(1.2, (_sp_prob - 45.0) / 45.0))
                    _tcn_vote_div = (
                        6.0
                        if (_adv_tcn and _adv_tcn.get("source") == "academy_tcn_v3")
                        else 5.0
                    )
                    _tcn_vote_norm_d = (_bull_v - _bear_v) / _tcn_vote_div if _adv_tcn else 0.0
                    _tcn_fast_dir_d = (
                        1.0
                        if _adv_tcn
                        and any(
                            w in _tc_dir
                            for w in ("SCALP FLOW LONG", "STRONG LONG", "LONG")
                        )
                        else (
                            -1.0
                            if _adv_tcn
                            and any(
                                w in _tc_dir
                                for w in ("SCALP FLOW SHORT", "STRONG SHORT", "SHORT")
                            )
                            else 0.0
                        )
                    )
                    _duel_dec = _duelist.evaluate(
                        now_ts=now_ts,
                        bid=bid,
                        ask=ask,
                        bars=list(self.bars),
                        current_bar=self.current_bar,
                        live_positions=self.live_positions,
                        live_pendings=self.live_pendings,
                        smc_sig=_smc_sig,
                        tcn_sig=_tcn_sig,
                        hmm_anom=_hmm_anom,
                        abandon_early_enabled=bool(
                            getattr(self.copilot_cfg, "abandon_early_enabled", True)
                        ),
                        auto_basket_close=bool(
                            getattr(self.copilot_cfg, "auto_basket_close", True)
                        ),
                        tcn_edge=_tcn_edge_d,
                        mtf_signed=_mtf_signed_d,
                        live_ind=getattr(self, "live_indicators", None),
                        smc_strength=_smc_strength,
                        smc_ctx=getattr(self, "last_smc_ctx", None),
                        tcn_vote_norm=_tcn_vote_norm_d,
                        tcn_fast_dir=_tcn_fast_dir_d,
                        polars_signed=_polars_signed_d,
                        chart_signed=_chart_signed_d,
                    )
                    # Meta NN & magasabb idősíkú MTF irány-összhang (ne vezesse félre a gyenge 1m visszapattanás!)
                    _meta_nn_dir = 0
                    try:
                        from qwen_meta_controller import QwenMetaController as _QMC_SM

                        _mp_sm = (
                            _QMC_SM.read_shared_policy(self.symbol, max_age_sec=60.0)
                            or {}
                        )
                        _mp_d_str = str(_mp_sm.get("dir", "BOTH")).upper()
                        if _mp_d_str == "BUY":
                            _meta_nn_dir = 1
                        elif _mp_d_str == "SELL":
                            _meta_nn_dir = -1
                    except Exception:
                        _meta_nn_dir = 0
                    _mtf_strong_dir = (
                        1
                        if _mtf_signed_d >= 0.48
                        else (-1 if _mtf_signed_d <= -0.48 else 0)
                    )
                    # Meta-NN (Playbook Parancsnok) ➔ MCTS Küzdőtéri Végrehajtó lánc (< 1 ms)
                    _smeta = getattr(self, "strategic_meta", None)
                    if _smeta is not None and _duel_dec is not None:
                        try:
                            from meta_nn_controller import build_strategic_obs
                            from mtf_drift_mcts import MCTSTacticalSimulator

                            _ctx_sm = getattr(self, "last_smc_ctx", None) or {}
                            _ind_sm = getattr(self, "live_indicators", None) or {}
                            _atr_sm = max(0.55, float(_ctx_sm.get("atr", 1.2) or 1.2))
                            _bx_lo = float(
                                _ctx_sm.get(
                                    "box_low", _duel_dec.get("ch_lo", bid - 2.0)
                                )
                                or (bid - 2.0)
                            )
                            _bx_hi = float(
                                _ctx_sm.get(
                                    "box_high", _duel_dec.get("ch_hi", ask + 2.0)
                                )
                                or (ask + 2.0)
                            )
                            _bx_eq = 0.5 * (_bx_lo + _bx_hi)
                            _bx_hw = max(0.75, 0.5 * (_bx_hi - _bx_lo))
                            _mid_sm = 0.5 * (bid + ask)
                            _mkt23 = np.zeros(23, dtype=np.float64)
                            _mkt23[0] = float(
                                np.clip((_mid_sm - _bx_eq) / _bx_hw, -2.0, 2.0)
                            )
                            _mkt23[1] = float(
                                np.tanh(((_bx_hi - _bx_lo) / _atr_sm) / 8.0)
                            )
                            _mkt23[2] = float(
                                np.clip(
                                    max(0.0, max(_mid_sm - _bx_hi, _bx_lo - _mid_sm))
                                    / _atr_sm,
                                    0.0,
                                    2.0,
                                )
                            )
                            _mkt23[3] = float(_smc_sig) * float(_smc_strength)
                            _mkt23[4] = _polars_signed_d
                            _mkt23[5] = _chart_signed_d
                            _mkt23[8] = float(np.tanh(_tcn_edge_d * 5.0))
                            _mkt23[9] = _tcn_vote_norm_d
                            _mkt23[10] = _tcn_fast_dir_d
                            _mkt23[11] = _mtf_signed_d
                            _mkt23[12] = float(_duel_dec.get("df_14", 0.0))
                            _mkt23[13] = float(
                                np.tanh(float(_ind_sm.get("ind_pulse", 0.0)) / 0.35)
                            )
                            _mkt23[14] = max(
                                -1.0,
                                min(
                                    1.0,
                                    (float(_duel_dec.get("raw_mfi", 50.0)) - 50.0)
                                    / 50.0,
                                ),
                            )
                            _mkt23[15] = float(
                                np.tanh(
                                    float(_ind_sm.get("ind_macd", 0.0))
                                    / max(1e-9, 0.55 * _duelist.px_scale)
                                )
                            )
                            _atr_sm_n = (
                                (_atr_sm / max(1.0, _duelist.px_scale))
                                if self.as_bait.is_btc
                                else _atr_sm
                            )
                            _spr_sm_n = (
                                ((ask - bid) / max(1.0, _duelist.px_scale))
                                if self.as_bait.is_btc
                                else (ask - bid)
                            )
                            _mkt23[16] = float(
                                np.tanh(
                                    float(_duel_dec.get("r_15s", 0.0))
                                    / max(0.4, 0.5 * _atr_sm_n)
                                )
                            )
                            _mkt23[17] = float(
                                np.tanh(
                                    float(_duel_dec.get("r_1m", 0.0))
                                    / max(0.6, _atr_sm_n)
                                )
                            )
                            _mkt23[21] = float(np.tanh(_atr_sm_n / 3.5))
                            _mkt23[22] = min(
                                1.0, max(0.0, _spr_sm_n / max(0.3, _atr_sm_n))
                            )

                            _nb_sm = sum(
                                1 for p in self.live_positions if p["type"] == "BUY"
                            )
                            _ns_sm = len(self.live_positions) - _nb_sm
                            _bpl_sm = sum(
                                float(p["pnl_usd"])
                                for p in self.live_positions
                                if p["type"] == "BUY"
                            )
                            _spl_sm = sum(
                                float(p["pnl_usd"])
                                for p in self.live_positions
                                if p["type"] == "SELL"
                            )
                            _tot_sm = _bpl_sm + _spl_sm
                            if len(self.live_positions) > 0:
                                if self._meta_wave_start_px <= 0.0:
                                    self._meta_wave_start_px = _mid_sm
                                self._meta_ep_max_dd = max(
                                    getattr(self, "_meta_ep_max_dd", 0.0),
                                    max(0.0, -_tot_sm),
                                )
                            else:
                                self._meta_wave_start_px = 0.0
                                self._meta_ep_max_dd = 0.0

                            _sig_sm = int(_duel_dec.get("sig_dir", 0))
                            if (
                                _sig_sm != 0
                                and _mtf_strong_dir == -_sig_sm
                                and (
                                    _meta_nn_dir == _mtf_strong_dir
                                    or abs(_tcn_edge_d) < 0.12
                                )
                            ):
                                _sig_sm = (
                                    _meta_nn_dir
                                    if (_meta_nn_dir == _mtf_strong_dir)
                                    else 0
                                )
                            _ctr_p_kind = (
                                "SELL_LIMIT"
                                if (_nb_sm > _ns_sm or _sig_sm > 0)
                                else "BUY_LIMIT"
                            )
                            _n_ctr_p_sm = sum(
                                1
                                for o in self.live_pendings
                                if o.get("order_kind") == _ctr_p_kind
                            )
                            _n_same_p_sm = len(self.live_pendings) - _n_ctr_p_sm
                            _obs29 = build_strategic_obs(
                                _mkt23,
                                _sig_sm,
                                _nb_sm,
                                _ns_sm,
                                float(_duel_dec.get("tot_pl_norm", _tot_sm)),
                                float(_duel_dec.get("best_pk_norm", _tot_sm)),
                                _n_ctr_p_sm,
                            )
                            self._last_meta_pb = _smeta.decide(
                                _obs29,
                                sig_dir=_sig_sm,
                                comp_score=float(_duel_dec.get("comp_score", 0.0)),
                                all_aligned=bool(_duel_dec.get("all_aligned", False)),
                                tot_pl_norm=float(
                                    _duel_dec.get("tot_pl_norm", _tot_sm)
                                ),
                                peak_pl_norm=float(
                                    _duel_dec.get("best_pk_norm", _tot_sm)
                                ),
                                n_tot=len(self.live_positions),
                                spread_atr=float(_mkt23[22]),
                                record_step=bool(_duel_dec.get("fresh", False)),
                            )
                            _sp_t_sm = getattr(self, "last_state_pred", {}) or {}
                            _ntr_sm = _nb_sm if _sig_sm >= 0 else _ns_sm
                            _nctr_sm = _ns_sm if _sig_sm >= 0 else _nb_sm
                            _same_near_sm = (
                                1
                                if (
                                    _sig_sm != 0
                                    and any(
                                        abs(_mid_sm - float(p["price"]))
                                        < max(1.0, 0.70 * _atr_sm)
                                        for p in self.live_positions
                                        if p["type"]
                                        == ("BUY" if _sig_sm > 0 else "SELL")
                                    )
                                )
                                else 0
                            )
                            _worst_bad_age_sm = max(
                                (
                                    now_ts
                                    - float(
                                        _duelist.ticket_first_seen.get(
                                            int(p["ticket"]), now_ts
                                        )
                                    )
                                    for p in self.live_positions
                                    if float(p.get("pnl_usd", 0.0)) < -1.0
                                ),
                                default=0.0,
                            )
                            _b_lots_sm = sum(
                                float(p.get("lot", 0.01))
                                for p in self.live_positions
                                if p["type"] == "BUY"
                            )
                            _s_lots_sm = sum(
                                float(p.get("lot", 0.01))
                                for p in self.live_positions
                                if p["type"] == "SELL"
                            )
                            _dom_dir_sm = (
                                1
                                if _b_lots_sm > _s_lots_sm + 1e-6
                                else (
                                    -1
                                    if _s_lots_sm > _b_lots_sm + 1e-6
                                    else int(_sig_sm)
                                )
                            )
                            _hmm_shock_against = bool(
                                _l_hmm_fresh
                                and (_b_lots_sm + _s_lots_sm > 1e-6)
                                and _dom_dir_sm != 0
                                and float(_l_hmm.get("surprise", 0.0)) >= 1.00
                                and float(_l_hmm.get("dq_speed", 0.0)) >= 0.40
                                and (
                                    float(_l_hmm.get("ret1", 0.0)) * _dom_dir_sm < -0.02
                                )
                            )
                            self._last_mcts_plan = (
                                MCTSTacticalSimulator.plan_tactical_execution(
                                    playbook_id=int(self._last_meta_pb["playbook_id"]),
                                    target_lots=float(
                                        self._last_meta_pb["target_lots"]
                                    ),
                                    trap_target=float(
                                        self._last_meta_pb["trap_target"]
                                    ),
                                    trail_patience=float(
                                        self._last_meta_pb["trail_patience"]
                                    ),
                                    bid=bid,
                                    ask=ask,
                                    sig_dir=_sig_sm,
                                    comp_score=float(_duel_dec.get("comp_score", 0.0)),
                                    flow_score=float(_duel_dec.get("df_14", 0.0)),
                                    mtf_strength=abs(_mtf_signed_d),
                                    sigma=max(0.08, float(cur_sigma)),
                                    atr_m1=_atr_sm,
                                    symbol=self.symbol,
                                    lot_unit=round(max(0.01, float(self.lot_size)), 2),
                                    buy_lots=_b_lots_sm,
                                    sell_lots=_s_lots_sm,
                                    buy_pl=_bpl_sm,
                                    sell_pl=_spl_sm,
                                    tot_pl=_tot_sm,
                                    peak_pl=float(
                                        _duel_dec.get("best_pk_norm", _tot_sm)
                                    ),
                                    n_trend=_ntr_sm,
                                    n_counter=_nctr_sm,
                                    same_near=_same_near_sm,
                                    has_trend_pend=1 if _n_same_p_sm > 0 else 0,
                                    n_ctr_pends=_n_ctr_p_sm,
                                    target_price=float(
                                        _sp_t_sm.get("target_price", 0.0) or 0.0
                                    ),
                                    same_pend_target=float(
                                        self._last_meta_pb.get("same_pend_target", 1.0)
                                    ),
                                    sens_dist_mult=float(
                                        self._last_meta_pb.get("sens_dist_mult", 1.0)
                                    ),
                                    max_pend_slots=self._eff_max_pend(),
                                    n_same_pends=_n_same_p_sm,
                                    n_rollouts=128,
                                    rally_score=float(
                                        _duel_dec.get("rally_score", 0.0)
                                    ),
                                    worst_bad_age_sec=float(_worst_bad_age_sm),
                                    r_15s=float(_duel_dec.get("r_15s", 0.0)),
                                    hmm_shock_against=_hmm_shock_against,
                                )
                            )
                        except Exception as _mmp_e:
                            logger.warning(f"Meta-MCTS terv hiba: {_mmp_e}")
                    # Natív bróker-oldali SL biztosítás nyertes hullámokra (>= +$2.20 -> 60%, +$4.00+ -> 78%, StopsLevel-védett!)
                    _mult_px = (
                        1.0
                        if self.as_bait.is_btc
                        else (100000.0 if self.as_bait.is_eur else 100.0)
                    )
                    _px_dec = 5 if self.as_bait.is_eur else 2
                    _min_stop_d = (
                        12.0
                        if self.as_bait.is_btc
                        else (0.00015 if self.as_bait.is_eur else 0.55)
                    )
                    for _p_tr in self.live_positions:
                        _tk_tr = int(_p_tr["ticket"])
                        if bool(getattr(self.copilot_cfg, "sl_duelist_mode", False)) and (
                            _tk_tr not in getattr(self, "_bot_opened_tickets", set())
                        ):
                            continue
                        _lot_tr = max(0.01, float(_p_tr.get("lot", 0.01)))
                        _lm_tr = max(1.0, _lot_tr / 0.01)
                        _pnl_n = float(_p_tr.get("pnl_usd", 0.0)) / _lm_tr
                        _pk_n = float(_duelist.ticket_peak_pnl.get(_tk_tr, _pnl_n))
                        if _pk_n >= 2.20 and _pnl_n >= 1.20:
                            _lock_ratio = 0.78 if _pk_n >= 4.00 else 0.60
                            _lock_usd = max(1.00, _pk_n * _lock_ratio) * _lm_tr
                            _dpx = _lock_usd / max(1e-9, _lot_tr * _mult_px)
                            _epx = float(_p_tr["price"])
                            if _p_tr["type"] == "BUY":
                                _sl_px = round(
                                    min(bid - _min_stop_d, _epx + _dpx), _px_dec
                                )
                                _valid_sl = _sl_px > _epx and _sl_px <= (
                                    bid - _min_stop_d + 1e-6
                                )
                            else:
                                _sl_px = round(
                                    max(ask + _min_stop_d, _epx - _dpx), _px_dec
                                )
                                _valid_sl = _sl_px < _epx and _sl_px >= (
                                    ask + _min_stop_d - 1e-6
                                )
                            _prev_sl = self._duelist_sl_synced.get(_tk_tr)
                            _better_sl = _valid_sl and (
                                _prev_sl is None
                                or (_p_tr["type"] == "BUY" and _sl_px > _prev_sl + 0.05)
                                or (
                                    _p_tr["type"] == "SELL" and _sl_px < _prev_sl - 0.05
                                )
                            )
                            if _better_sl and self.send_ea_command(
                                f"MODIFY_POS_SL|{_tk_tr}|{_sl_px:.{_px_dec}f}"
                            ):
                                self._duelist_sl_synced[_tk_tr] = _sl_px

                if (now_ts < self._post_round_wait_until) or self._is_market_still(
                    now_ts
                ):
                    bait_cmds, bait_notes = [], ""
                else:
                    is_po_mode = self.copilot_cfg.entry_mode == "pending_only"
                    _duel_active_ctrl = self._is_duelist_sole_ctrl()
                    if _btc_chain_on:
                        _cur_v_bc, _, _cur_sig_bc = (
                            self.as_bait.compute_micro_kinematics()
                        )
                        _r15_bc = 0.0
                        _r1m_bc = 0.0
                        if len(self.as_bait.ticks) >= 2:
                            _t_end_bc, _b_end_bc, _ = self.as_bait.ticks[-1]
                            for _ti_bc, _bi_bc, _ in reversed(self.as_bait.ticks):
                                if _r15_bc == 0.0 and (_t_end_bc - _ti_bc) >= 15.0:
                                    _r15_bc = float(_b_end_bc - _bi_bc)
                                if (_t_end_bc - _ti_bc) >= 60.0:
                                    _r1m_bc = float(_b_end_bc - _bi_bc)
                                    break
                        if _r1m_bc == 0.0 and len(self.bars) >= 2:
                            _r1m_bc = float(
                                bid - float(self.bars[-2].get("close", bid))
                            )
                        _smc_ctx_bc = getattr(self, "last_smc_ctx", None) or {}
                        _atr_bc = float(_smc_ctx_bc.get("atr", 0.0) or 0.0)
                        if _atr_bc <= 1.0 and len(self.bars) >= 14:
                            _atr_bc = (
                                sum(
                                    max(0.0, float(br["high"]) - float(br["low"]))
                                    for br in list(self.bars)[-14:]
                                )
                                / 14.0
                            )
                        _tcn_bc = self._read_advisor_tra_tcn()
                        _pk_bc = max(
                            float(self.total_pos_profit),
                            float(getattr(self, "_basket_trail_peak", 0.0) or 0.0),
                        )
                        if (
                            getattr(self, "_last_btc_multi_horizon", None) is None
                            and getattr(self, "_btc_mh_fn", None) is not None
                            and len(getattr(self, "bars", [])) >= 5
                        ):
                            _mh_bars_bc = list(self.bars[-10080:])
                            if self.current_bar:
                                _mh_bars_bc.append(self.current_bar)
                            self._last_btc_multi_horizon = self._btc_mh_fn(
                                _mh_bars_bc,
                                0.5 * (bid + ask),
                                _atr_bc,
                            )
                        _bc_out = self.btc_fa_lgbm_mcts_chain.step(
                            bid=bid,
                            ask=ask,
                            atr_m1=_atr_bc,
                            sigma=_cur_sig_bc,
                            cur_v=_cur_v_bc,
                            r_15s=_r15_bc,
                            r_1m=_r1m_bc,
                            ema_rtt_sec=max(0.55, float(self.as_bait.ema_rtt)),
                            lot_unit=round(max(0.01, float(self.lot_size)), 2),
                            smc_ctx=_smc_ctx_bc,
                            smc_bias=str(getattr(self, "last_smc_bias", "NEUTRAL")),
                            polars_pred=getattr(self, "last_polars_pred", None),
                            state_pred=getattr(self, "last_state_pred", None),
                            tra_tcn=_tcn_bc,
                            mtf_drift=self.mtf_drift,
                            live_indicators=getattr(self, "live_indicators", None),
                            live_hmm=getattr(self, "live_hmm", None),
                            live_positions=self.live_positions,
                            live_pendings=self.live_pendings,
                            bot_opened_tickets=getattr(
                                self, "_bot_opened_tickets", set()
                            ),
                            copilot_pending_tickets=getattr(
                                self, "_copilot_pending_tickets", set()
                            ),
                            peak_pl=_pk_bc,
                            cfg=self.copilot_cfg,
                            pos_first_seen=getattr(self, "pos_first_seen", None),
                            now_ts=now_ts,
                            n_rollouts=128,
                            account_balance=float(self.account_balance),
                            account_equity=float(self.account_equity),
                            session_start_balance=float(
                                getattr(self, "session_start_balance", 0.0)
                                or self.account_balance
                            ),
                            session_start_equity=float(
                                getattr(self, "session_start_equity", 0.0)
                                or self.account_equity
                            ),
                            multi_horizon=getattr(
                                self, "_last_btc_multi_horizon", None
                            ),
                        )
                        bait_cmds = _bc_out["commands"]
                        _raw_cmds_n = len(bait_cmds)
                        _post_l4_block = ""
                        if any(str(_c).startswith("CLOSE_POS|") for _c in bait_cmds):
                            self._last_bot_close_pos_ts = now_ts
                        _hmm_rsn_bc = str(getattr(self, "_hmm_block_reason", "") or "").upper()
                        _btc_extreme_block = bool(
                            getattr(self, "_hmm_block_new", False)
                            and (
                                "TICK_FROZEN" in _hmm_rsn_bc
                                or float(getattr(self, "spread", 0.0) or 0.0) >= 30.0
                            )
                        )
                        if _btc_extreme_block:
                            _n_pre_hmm = len(bait_cmds)
                            bait_cmds = [
                                _c
                                for _c in bait_cmds
                                if not str(_c).startswith(("MARKET_BUY|", "MARKET_SELL|"))
                            ]
                            if len(bait_cmds) < _n_pre_hmm:
                                _post_l4_block = f"HMM_EXTREME({_hmm_rsn_bc[:32]})"
                        _since_bc_close = now_ts - float(
                            getattr(self, "_last_basket_close_ts", 0.0) or 0.0
                        )
                        _since_ind_close = now_ts - float(
                            getattr(self, "_last_bot_close_pos_ts", 0.0) or 0.0
                        )
                        _since_flat_close = now_ts - float(
                            getattr(self, "_last_flat_transition_ts", 0.0) or 0.0
                        )
                        _u_flank_cd = getattr(
                            getattr(self, "btc_fa_lgbm_mcts_chain", None),
                            "unit_flank",
                            None,
                        )
                        _hc_ts_cd = float(
                            getattr(_u_flank_cd, "last_hard_cut_ts", 0.0) or 0.0
                        )
                        _hc_dir_cd = int(
                            getattr(_u_flank_cd, "last_hard_cut_dir", 0) or 0
                        )
                        _allow_hc_rev_pfx = (
                            (
                                "MARKET_BUY|"
                                if _hc_dir_cd == -1
                                else "MARKET_SELL|"
                            )
                            if (
                                _since_bc_close >= 25.0
                                and _hc_ts_cd > 0.0
                                and 0.0 <= (now_ts - _hc_ts_cd) <= 25.0
                                and _hc_dir_cd != 0
                            )
                            else ""
                        )
                        if (
                            _since_bc_close < 25.0
                            or _since_ind_close < 20.0
                            or _since_flat_close < 12.0
                        ):
                            _n_pre_cd = len(bait_cmds)
                            bait_cmds = [
                                _c
                                for _c in bait_cmds
                                if not (
                                    (
                                        (_since_bc_close < 25.0 or _since_ind_close < 20.0)
                                        and str(_c).startswith(
                                            ("MARKET_BUY|", "MARKET_SELL|")
                                        )
                                        and not (
                                            _allow_hc_rev_pfx
                                            and str(_c).startswith(_allow_hc_rev_pfx)
                                        )
                                    )
                                    or (
                                        (
                                            _since_bc_close < 15.0
                                            or _since_flat_close < 12.0
                                            or (
                                                now_ts
                                                < float(
                                                    getattr(
                                                        self,
                                                        "_pending_sweep_until_ts",
                                                        0.0,
                                                    )
                                                    or 0.0
                                                )
                                                and int(
                                                    getattr(
                                                        self, "pending_orders_count", 0
                                                    )
                                                    or 0
                                                )
                                                > 0
                                            )
                                        )
                                        and str(_c).startswith(
                                            (
                                                "BUY_LIMIT|",
                                                "SELL_LIMIT|",
                                                "BUY_STOP|",
                                                "SELL_STOP|",
                                            )
                                        )
                                    )
                                )
                            ]
                            if len(bait_cmds) < _n_pre_cd and not _post_l4_block:
                                _post_l4_block = f"POST_CLOSE_CD(bc={_since_bc_close:.0f}s,ind={_since_ind_close:.0f}s)"
                        bait_notes = _bc_out["notes"]
                        self._last_btc_chain_telemetry = _bc_out["telemetry"]
                        _l4_tel = self._last_btc_chain_telemetry.setdefault("l4_units", {})
                        _l4_tel["post_l4_block"] = _post_l4_block
                        _l4_tel["btc_hmm_extreme_block"] = bool(_btc_extreme_block)
                        _l4_tel["btc_hmm_extreme_reason"] = (
                            _hmm_rsn_bc[:32] if _btc_extreme_block else ""
                        )
                        if _post_l4_block and not bait_cmds:
                            _l4_tel["exec_status"] = f"BLOKK(POST-L4): {_post_l4_block}"
                        if os.environ.get("COPILOT_OFFLINE_EVAL", "0") != "1":
                            try:
                                _l2_a = self._last_btc_chain_telemetry.get("l2_commander") or {}
                                _l3_a = self._last_btc_chain_telemetry.get("l3_mcts") or {}
                                _eff_pb_a = str(_l2_a.get("playbook", ""))
                                _arm_a = str(_l3_a.get("arm", ""))
                                _es_a = str(_l4_tel.get("exec_status", ""))
                                _pos_n_a = len(self.live_positions)
                                _pend_n_a = len(self.live_pendings)
                                _sig_a = (_eff_pb_a, _arm_a, _es_a, len(bait_cmds), _pos_n_a, _pend_n_a, _post_l4_block)
                                if _sig_a != getattr(self, "_last_btc_hud_audit_sig", None) or (now_ts - float(getattr(self, "_last_btc_hud_audit_ts", 0.0) or 0.0)) >= 15.0:
                                    self._last_btc_hud_audit_sig = _sig_a
                                    self._last_btc_hud_audit_ts = now_ts
                                    _audit_path = "/data/LGBM_copilot/logs/btc_hud_audit.jsonl"
                                    _l1_a = self._last_btc_chain_telemetry.get("l1") or {}
                                    _nn_a = self._last_btc_chain_telemetry.get("nn_ob") or {}
                                    _sig_d = self._last_btc_chain_telemetry.get("nsa_sigint") or {}
                                    _hmm_d = getattr(self, "live_hmm", None) or {}
                                    _mtf_d = getattr(self, "mtf_drift", None) or {}
                                    _tcn_d = _tcn_bc if isinstance(_tcn_bc, dict) else {}
                                    _mc_d = _bc_out.get("mcts_tactic_compat") or _bc_out.get("mcts_plan") or {}
                                    _audit_row = {
                                        "ts": round(now_ts, 2),
                                        "pb": _eff_pb_a,
                                        "arm": _arm_a,
                                        "defcon": _l3_a.get("defcon"),
                                        "cmd_dir": _l2_a.get("cmd_dir"),
                                        "exec_status": _es_a,
                                        "block_reasons": _l4_tel.get("block_reasons") or {},
                                        "post_l4_block": _post_l4_block,
                                        "raw_cmds_n": _raw_cmds_n,
                                        "cmds_n": len(bait_cmds),
                                        "cmds": list(bait_cmds),
                                        "pos_n": _pos_n_a,
                                        "pend_n": _pend_n_a,
                                        "be_n": _l4_tel.get("be_protected_n", 0),
                                        "net_pl": round(sum(float(p.get("pnl_usd", 0.0) or 0.0) for p in self.live_positions), 2),
                                        "hmm_blk": bool(getattr(self, "_hmm_block_new", False)),
                                        "hmm_rsn": str(getattr(self, "_hmm_block_reason", "") or "")[:40],
                                        "mid": round(0.5 * (float(bid) + float(ask)), 2),
                                        "atr": round(float(_atr_bc or 0.0), 2),
                                        "spr": round(float(ask) - float(bid), 2),
                                        "smc": str(getattr(self, "last_smc_bias", "NEUTRAL")),
                                        "tcn": (
                                            {
                                                "c": str(_tcn_d.get("consensus", ""))[:6],
                                                "pl": round(float(_tcn_d.get("p_long", 0.0) or 0.0), 1),
                                                "ps": round(float(_tcn_d.get("p_short", 0.0) or 0.0), 1),
                                            }
                                            if _tcn_d
                                            else {}
                                        ),
                                        "mtf": {
                                            "b": str(_mtf_d.get("bias", ""))[:7],
                                            "s": round(float(_mtf_d.get("strength", 0.0) or 0.0), 2),
                                        },
                                        "l1": {
                                            "comp": _l1_a.get("comp_score"),
                                            "align": _l1_a.get("align"),
                                            "sig_dir": _l1_a.get("sig_dir"),
                                            "chop_hr": _l1_a.get("chop_hour_active"),
                                        },
                                        "l2": {
                                            "raw_pb": _l2_a.get("raw_playbook"),
                                            "conf": _l2_a.get("confidence"),
                                            "raid": _l2_a.get("raid_dir"),
                                            "blitz": _l2_a.get("blitz_trend_dir"),
                                            "rsn": list(_l2_a.get("reasons") or [])[:2],
                                        },
                                        "l3": {
                                            "scale": _l3_a.get("scale_in_dir", _mc_d.get("scale_in_dir", 0)),
                                            "cvar95": _l3_a.get("cvar95"),
                                            "st": _l3_a.get("same_traps_n", 0),
                                            "ct": _l3_a.get("ctr_traps_n", 0),
                                        },
                                        "hmm": {
                                            "st": str(_hmm_d.get("state", ""))[:12],
                                            "surp": round(float(_hmm_d.get("surprise", 0.0) or 0.0), 2),
                                            "kl": round(float(_hmm_d.get("kl_div", 0.0) or 0.0), 2),
                                        },
                                        "nn30": (
                                            {
                                                "e180": round(float(_nn_a.get("nn_edge_180s", 0.0) or 0.0), 3),
                                                "e300": round(float(_nn_a.get("nn_edge_300s", 0.0) or 0.0), 3),
                                            }
                                            if _nn_a.get("nn_fresh")
                                            else {}
                                        ),
                                        "dom": (
                                            {
                                                "o0": round(float(_sig_d.get("obi_0_25", 0.0) or 0.0), 2),
                                                "o150": round(float(_sig_d.get("obi_150_500", 0.0) or 0.0), 2),
                                                "spf": round(float(_sig_d.get("spoof_pull_score", 0.0) or 0.0), 2),
                                            }
                                            if _sig_d.get("fresh")
                                            else {}
                                        ),
                                        "pos_sides": [
                                            {
                                                "tk": int(p.get("ticket", 0) or 0),
                                                "t": p.get("type"),
                                                "l": p.get("lot"),
                                                "pl": round(float(p.get("pnl_usd", 0.0) or 0.0), 2),
                                            }
                                            for p in self.live_positions[:6]
                                        ],
                                    }
                                    with open(_audit_path, "a", encoding="utf-8") as _af:
                                        _af.write(json.dumps(_audit_row, ensure_ascii=False) + "\n")
                            except Exception:
                                pass
                        self._last_meta_pb = _bc_out["meta_playbook_compat"]
                        self._last_mcts_plan = _bc_out["mcts_tactic_compat"]
                        self._last_wingman_state = _bc_out["wingman_compat"]
                        self.grid55_deployed = True
                    # Ha TacticalDuelist aktív: NE hívjuk meg az as_bait.evaluate_tick-et (nem dobja ki a $0.95-ös próbát $2.50-re
                    # és nem rángatja a kézi pendingeket)!
                    elif (
                        _duel_active_ctrl
                        and _duelist is not None
                        and _duelist.ready
                        and _duel_dec is not None
                    ):
                        _maint_cmds = []
                        bait_notes = ""
                        _d_fresh = bool(_duel_dec.get("fresh", False))
                        _d_act = _duel_dec["action"] if _d_fresh else "WAIT_HOLD"
                        _d_dir = int(_duel_dec.get("sig_dir", 0))
                        _d_lot = round(max(0.01, float(self.lot_size)), 2)
                        _px_s = _duelist.px_scale
                        _d_side = "BUY" if _d_dir > 0 else "SELL"
                        _dec_d = 5 if self.as_bait.is_eur else 2
                        _cur_m_d = 0.5 * (bid + ask)
                        _bot_tix = getattr(self, "_copilot_pending_tickets", set())
                        _wing_av = bool(getattr(self.copilot_cfg, "wingman_mode", True))
                        _bp_ts = getattr(self, "_duelist_pend_ts", None)
                        if _bp_ts is None:
                            self._duelist_pend_ts = {}
                            _bp_ts = self._duelist_pend_ts
                        for _bo in self.live_pendings:
                            _btk = int(_bo.get("ticket", 0))
                            if (_wing_av or _btk in _bot_tix) and _btk not in _bp_ts:
                                _bp_ts[_btk] = now_ts

                        # Algó-spike elleni azonnali (<1.5s) pending elrántás (Szárnysegéd módban a pilóta limitjeit is védi!)
                        _last_ap = getattr(self, "_last_duelist_algo_pull_ts", 0.0)
                        _av_trig = (0.55 if _wing_av else 0.48) * _px_s
                        _av_esc = (0.95 if _wing_av else 0.85) * _px_s
                        if (now_ts - _last_ap >= 1.5) and abs(cur_v) >= 0.42 * _px_s:
                            for _po in self.live_pendings:
                                _ptk = int(_po.get("ticket", 0))
                                if (not _wing_av) and (_ptk not in _bot_tix):
                                    continue
                                _okind = str(_po.get("order_kind", ""))
                                _opx = float(_po.get("price", 0.0))
                                _hit_bl = (
                                    _okind == "BUY_LIMIT"
                                    and cur_v <= -0.42 * _px_s
                                    and (_cur_m_d - _opx) <= _av_trig
                                )
                                _hit_sl = (
                                    _okind == "SELL_LIMIT"
                                    and cur_v >= 0.42 * _px_s
                                    and (_opx - _cur_m_d) <= _av_trig
                                )
                                if _hit_bl or _hit_sl:
                                    _esc_px = round(
                                        (_cur_m_d - _av_esc)
                                        if _hit_bl
                                        else (_cur_m_d + _av_esc),
                                        _dec_d,
                                    )
                                    _maint_cmds.append(
                                        f"MODIFY|{_ptk}|{_esc_px:.{_dec_d}f}"
                                    )
                                    self._bot_sent_modifies[_ptk] = (_esc_px, now_ts)
                                    _bp_ts[_ptk] = now_ts
                                    self._last_duelist_algo_pull_ts = now_ts
                                    bait_notes = (
                                        "DUEL_ALGO_PULL_BL"
                                        if _hit_bl
                                        else "DUEL_ALGO_PULL_SL"
                                    )
                                    logger.info(
                                        f"⚡ [DUELIST ALGÓ-VÉDELEM] {_okind} #{_ptk} elrántva {_opx:.{_dec_d}f} ➔ {_esc_px:.{_dec_d}f} (vel={cur_v:+.2f}$/s)"
                                    )
                                    break

                        # Árva / távoli bot pending-takarítás 0 nyitott pozíciónál (kockázatos közeli szorítás nélkül!)
                        _last_pd = getattr(self, "_last_pincer_dance_ts", 0.0)
                        if (
                            (now_ts - _last_pd >= 2.5)
                            and abs(cur_v) < 0.30 * _px_s
                            and len(self.live_positions) == 0
                        ):
                            for _po in self.live_pendings:
                                _ptk = int(_po.get("ticket", 0))
                                if _ptk not in _bot_tix:
                                    continue
                                _opx = float(_po.get("price", 0.0))
                                _ok_z = str(_po.get("order_kind", "")).upper()
                                _p_dir_z = (
                                    1
                                    if _ok_z.startswith("BUY")
                                    else (-1 if _ok_z.startswith("SELL") else 0)
                                )
                                _age_z = now_ts - _bp_ts.get(_ptk, now_ts)
                                _opp_htf_stale = bool(
                                    _age_z >= 15.0
                                    and _p_dir_z != 0
                                    and _mtf_strong_dir == -_p_dir_z
                                    and _meta_nn_dir == _mtf_strong_dir
                                )
                                if _opp_htf_stale or (
                                    _age_z >= 120.0
                                    and abs(_opx - _cur_m_d) >= 5.50 * _px_s
                                ):
                                    if self.send_ea_command(f"CANCEL|{_ptk}"):
                                        self._last_pincer_dance_ts = now_ts
                                        _bp_ts.pop(_ptk, None)
                                        logger.info(
                                            f"🧹 [ZOMBIE TAKARÍTÁS] Árva/távoli pending #{_ptk} törölve ({_po.get('order_kind')} @ {_opx:.{_dec_d}f})"
                                        )
                                    break

                        _m_plan = getattr(self, "_last_mcts_plan", {}) or {}
                        _m_pb = getattr(self, "_last_meta_pb", {}) or {}
                        _stand_down_now = bool(
                            _m_pb and int(_m_pb.get("playbook_id", 1)) == 0
                        )
                        _d_exec_ok = (
                            now_ts - getattr(self, "_last_duelist_exec_ts", 0.0)
                        ) >= 2.0

                        _wing_on = bool(getattr(self.copilot_cfg, "wingman_mode", True))
                        _bot_open_w = getattr(self, "_bot_opened_tickets", set())
                        _pilot_pos = [
                            p
                            for p in self.live_positions
                            if int(p["ticket"]) not in _bot_open_w
                        ]
                        _wing_pos = [
                            p
                            for p in self.live_positions
                            if int(p["ticket"]) in _bot_open_w
                        ]
                        _pilot_n = len(_pilot_pos)
                        _p_blots = sum(
                            float(p.get("lot", 0.01))
                            for p in _pilot_pos
                            if p["type"] == "BUY"
                        )
                        _p_slots = sum(
                            float(p.get("lot", 0.01))
                            for p in _pilot_pos
                            if p["type"] == "SELL"
                        )
                        _pilot_dir = (
                            1
                            if _p_blots > _p_slots + 1e-6
                            else (-1 if _p_slots > _p_blots + 1e-6 else 0)
                        )
                        _pilot_pl = float(
                            sum(float(p.get("pnl_usd", 0.0)) for p in _pilot_pos)
                        )
                        _wing_pends = [
                            o
                            for o in self.live_pendings
                            if int(o.get("ticket", 0)) in _bot_tix
                        ]
                        _atr_w = max(
                            0.55,
                            float(
                                (getattr(self, "last_smc_ctx", {}) or {}).get(
                                    "atr", 1.2
                                )
                                or 1.2
                            ),
                        )
                        _l_hmm_w = getattr(self, "live_hmm", {}) or {}
                        _l_hmm_w_fresh = (
                            now_ts - float(_l_hmm_w.get("ts", 0.0))
                        ) <= 120.0
                        _hmm_vs_pilot = bool(
                            _pilot_dir != 0
                            and _l_hmm_w_fresh
                            and float(_l_hmm_w.get("surprise", 0.0)) >= 1.00
                            and float(_l_hmm_w.get("dq_speed", 0.0)) >= 0.40
                            and (float(_l_hmm_w.get("ret1", 0.0)) * _pilot_dir < -0.02)
                        )
                        _duel_against_htf = bool(
                            _d_dir != 0
                            and _mtf_strong_dir == -_d_dir
                            and (
                                _meta_nn_dir == _mtf_strong_dir
                                or abs(_tcn_edge_d) < 0.12
                            )
                        )
                        _dom_live_pre = (
                            1 if buys_n > sells_n else (-1 if sells_n > buys_n else 0)
                        )
                        _off_dir = (
                            _pilot_dir
                            if _wing_on
                            else (_dom_live_pre if _dom_live_pre != 0 else _d_dir)
                        )
                        if (not _wing_on) and _dom_live_pre == 0 and _duel_against_htf:
                            _off_dir = 0
                        _tcn_ok_off = (_off_dir != 0) and (
                            (_tcn_sig == _off_dir) or ((_tcn_edge_d * _off_dir) >= 0.02)
                        )
                        _smc_ok_off = (_off_dir != 0) and (
                            (_smc_sig == _off_dir)
                            or ((_smc_strength * _off_dir) >= 0.18)
                        )
                        _tra_smc_allow = bool(_tcn_ok_off and _smc_ok_off)
                        _hmm_vs_off = bool(
                            _off_dir != 0
                            and _l_hmm_w_fresh
                            and float(_l_hmm_w.get("surprise", 0.0)) >= 1.00
                            and float(_l_hmm_w.get("dq_speed", 0.0)) >= 0.40
                            and (float(_l_hmm_w.get("ret1", 0.0)) * _off_dir < -0.02)
                        )
                        _mfi_now = float(
                            (getattr(self, "live_indicators", {}) or {}).get(
                                "ind_mfi", 50.0
                            )
                        )
                        _mfi_exhausted = (_off_dir == 1 and _mfi_now >= 86.0) or (
                            _off_dir == -1 and _mfi_now <= 14.0
                        )
                        _r15_off = float(_duel_dec.get("r_15s", 0.0)) * _off_dir
                        _spike_chase = (_r15_off > 1.65 * max(1.0, _atr_w / 1.2)) or (
                            abs(cur_v) >= 0.40 * _px_s
                        )
                        _off_side_str = (
                            "BUY"
                            if _off_dir == 1
                            else ("SELL" if _off_dir == -1 else "")
                        )
                        _off_pos_list = [
                            p for p in self.live_positions if p["type"] == _off_side_str
                        ]
                        _off_side_pl = sum(
                            float(p.get("pnl_usd", 0.0)) for p in _off_pos_list
                        )
                        _off_side_lots = sum(
                            max(0.01, float(p.get("lot", 0.01))) for p in _off_pos_list
                        )
                        _off_pnl_per_001 = _off_side_pl / max(
                            1.0, _off_side_lots / 0.01
                        )
                        _net_pl_all = buy_pl_now + sell_pl_now
                        _enemy_routing = (
                            len(_off_pos_list) >= 1
                            and _off_side_pl >= 1.00
                            and _off_pnl_per_001 >= 0.40
                            and _net_pl_all >= 0.60
                            and (
                                _r15_off >= 0.12
                                or (
                                    float(_duel_dec.get("comp_score", 0.0)) * _off_dir
                                    >= 0.35
                                )
                                or (
                                    float(_duel_dec.get("rally_score", 0.0)) >= 0.25
                                    and _r15_off >= 0.04
                                )
                            )
                        )
                        _pursuit_ok = bool(
                            _tra_smc_allow
                            and _enemy_routing
                            and (not _hmm_vs_off)
                            and (not _stand_down_now)
                        )
                        _max_pursuit_pos = min(
                            10,
                            max(2, int(getattr(self.copilot_cfg, "max_pos", 10) or 10)),
                        )
                        _pursuit_triggered = False

                        if _wing_on:
                            if _pilot_n == 0:
                                self._last_wingman_state = {
                                    "enabled": True,
                                    "state": "STANDBY",
                                    "pilot_n": 0,
                                    "pilot_dir": 0,
                                    "pilot_pl": 0.0,
                                    "wing_n": len(_wing_pos),
                                    "wing_pends": len(_wing_pends),
                                }
                                if (
                                    getattr(self, "_wing_pilot_flat_since", None)
                                    is None
                                ):
                                    self._wing_pilot_flat_since = now_ts
                                if (
                                    (now_ts - self._wing_pilot_flat_since) >= 15.0
                                    and _wing_pends
                                    and (
                                        now_ts - getattr(self, "_last_wing_act_ts", 0.0)
                                        >= 2.0
                                    )
                                ):
                                    _wp_o = _wing_pends[0]
                                    _wptk = int(_wp_o.get("ticket", 0))
                                    if self.send_ea_command(f"CANCEL|{_wptk}"):
                                        self._last_wing_act_ts = now_ts
                                        _bp_ts.pop(_wptk, None)
                                        logger.info(
                                            f"🛡️ [SZÁRNYSEGÉD KÉSZENLÉT] Maradék segéd pending #{_wptk} törölve"
                                        )
                                for _wp in _wing_pos:
                                    _wtk = int(_wp["ticket"])
                                    _wlot_m = max(
                                        1.0, float(_wp.get("lot", 0.01)) / 0.01
                                    )
                                    _wpnl_n = float(_wp.get("pnl_usd", 0.0)) / _wlot_m
                                    if (_wpnl_n >= 0.80 or _wpnl_n <= -3.40) and (
                                        now_ts
                                        - self.closed_tickets_cooldown.get(_wtk, 0.0)
                                    ) >= 5.0:
                                        if self.send_ea_command(f"CLOSE_POS|{_wtk}"):
                                            self.closed_tickets_cooldown[_wtk] = now_ts
                                            logger.info(
                                                f"🛡️ [SZÁRNYSEGÉD ZÁRÁS] Maradék segéd pozíció #{_wtk} zárva (${float(_wp.get('pnl_usd', 0.0)):+.2f})"
                                            )
                                _pilot_pends_sb = [
                                    o
                                    for o in self.live_pendings
                                    if int(o.get("ticket", 0)) not in _bot_tix
                                ]
                                _just_mod_sb = {
                                    int(c.split("|")[1])
                                    for c in _maint_cmds
                                    if c.startswith("MODIFY|")
                                }
                                if (
                                    _pilot_pends_sb
                                    and (
                                        now_ts
                                        - getattr(self, "_last_pilot_pend_act_ts", 0.0)
                                    )
                                    >= 2.2
                                ):
                                    _pushed_sb = getattr(
                                        self, "_pilot_pend_pushed_ts", None
                                    )
                                    if _pushed_sb is None:
                                        self._pilot_pend_pushed_ts = {}
                                        _pushed_sb = self._pilot_pend_pushed_ts
                                    _acted_sb = False
                                    for _po in _pilot_pends_sb:
                                        _ptk = int(_po.get("ticket", 0))
                                        _opx = float(_po.get("price", 0.0))
                                        if (
                                            abs(_opx - _cur_m_d) >= 7.50 * _px_s
                                            and (now_ts - _bp_ts.get(_ptk, now_ts))
                                            >= 180.0
                                        ):
                                            if self.send_ea_command(f"CANCEL|{_ptk}"):
                                                _bp_ts.pop(_ptk, None)
                                                _pushed_sb.pop(_ptk, None)
                                                self._last_pilot_pend_act_ts = now_ts
                                                _acted_sb = True
                                                logger.info(
                                                    f"🧹 [SZÁRNYSEGÉD TAKARÍTÁS] Készenlétben elhalt pilóta pending #{_ptk} törölve ({_po.get('order_kind')} @ {_opx:.{_dec_d}f})"
                                                )
                                                break
                                    if not _acted_sb:
                                        _hmm_sb_dir = (
                                            (
                                                -1
                                                if float(_l_hmm_w.get("ret1", 0.0))
                                                < -0.02
                                                else (
                                                    1
                                                    if float(_l_hmm_w.get("ret1", 0.0))
                                                    > 0.02
                                                    else 0
                                                )
                                            )
                                            if (
                                                _l_hmm_w_fresh
                                                and float(_l_hmm_w.get("surprise", 0.0))
                                                >= 1.00
                                            )
                                            else 0
                                        )
                                        _push_sb = min(
                                            3.40 * _px_s,
                                            max(1.90 * _px_s, 1.55 * _atr_w),
                                        )
                                        for _po in _pilot_pends_sb:
                                            _ptk = int(_po.get("ticket", 0))
                                            _okind = str(_po.get("order_kind", ""))
                                            if _ptk in _just_mod_sb or _okind not in (
                                                "BUY_LIMIT",
                                                "SELL_LIMIT",
                                            ):
                                                continue
                                            _opx = float(_po.get("price", 0.0))
                                            _is_bl = _okind == "BUY_LIMIT"
                                            _dist_l = (
                                                (_cur_m_d - _opx)
                                                if _is_bl
                                                else (_opx - _cur_m_d)
                                            )
                                            if _dist_l < 0.0 or _dist_l > 1.25 * _px_s:
                                                continue
                                            _bad_sb = (
                                                _is_bl
                                                and (
                                                    cur_v <= -0.22 * _px_s
                                                    or _hmm_sb_dir == -1
                                                )
                                            ) or (
                                                (not _is_bl)
                                                and (
                                                    cur_v >= 0.22 * _px_s
                                                    or _hmm_sb_dir == 1
                                                )
                                            )
                                            if _bad_sb:
                                                _sign_l = -1.0 if _is_bl else 1.0
                                                for _stp in (
                                                    0.0,
                                                    0.45 * _px_s,
                                                    0.90 * _px_s,
                                                ):
                                                    _cd = min(
                                                        3.40 * _px_s, _push_sb + _stp
                                                    )
                                                    _cpx = round(
                                                        _cur_m_d + _sign_l * _cd,
                                                        _dec_d,
                                                    )
                                                    _col = any(
                                                        int(_oo.get("ticket", 0))
                                                        != _ptk
                                                        and abs(
                                                            float(_oo.get("price", 0.0))
                                                            - _cpx
                                                        )
                                                        < (0.40 * _px_s)
                                                        for _oo in self.live_pendings
                                                    )
                                                    if (
                                                        abs(_cpx - _opx)
                                                        >= (0.35 * _px_s)
                                                        and not _col
                                                    ):
                                                        _maint_cmds.append(
                                                            f"MODIFY|{_ptk}|{_cpx:.{_dec_d}f}"
                                                        )
                                                        self._bot_sent_modifies[
                                                            _ptk
                                                        ] = (_cpx, now_ts)
                                                        _bp_ts[_ptk] = now_ts
                                                        _pushed_sb[_ptk] = now_ts
                                                        self._last_pilot_pend_act_ts = (
                                                            now_ts
                                                        )
                                                        _acted_sb = True
                                                        logger.info(
                                                            f"🛡️ [SZÁRNYSEGÉD KÉSZENLÉT] Pilóta {_okind} #{_ptk} biztonságosabbra tolva {_opx:.{_dec_d}f} ➔ {_cpx:.{_dec_d}f}"
                                                        )
                                                        break
                                                if _acted_sb:
                                                    break
                                bait_cmds = _maint_cmds
                                bait_notes = "WINGMAN_STANDBY"
                            else:
                                self._wing_pilot_flat_since = None
                                self._last_wingman_state = {
                                    "enabled": True,
                                    "state": (
                                        "SUPPORT_BUY"
                                        if _pilot_dir == 1
                                        else (
                                            "SUPPORT_SELL"
                                            if _pilot_dir == -1
                                            else "SUPPORT_HEDGED"
                                        )
                                    ),
                                    "pilot_n": _pilot_n,
                                    "pilot_dir": _pilot_dir,
                                    "pilot_pl": round(_pilot_pl, 2),
                                    "wing_n": len(_wing_pos),
                                    "wing_pends": len(_wing_pends),
                                }
                                _pilot_side_str = (
                                    "BUY"
                                    if _pilot_dir == 1
                                    else ("SELL" if _pilot_dir == -1 else "")
                                )
                                # 1) Logikus kilépők kizárólag a Szárnysegéd saját nyitott pozícióin
                                _r15_w = float(_duel_dec.get("r_15s", 0.0))
                                for _wp in _wing_pos:
                                    _wtk = int(_wp["ticket"])
                                    if (
                                        now_ts
                                        - self.closed_tickets_cooldown.get(_wtk, 0.0)
                                    ) < 5.0:
                                        continue
                                    _wlot_m = max(
                                        1.0, float(_wp.get("lot", 0.01)) / 0.01
                                    )
                                    _wpnl_n = float(_wp.get("pnl_usd", 0.0)) / _wlot_m
                                    if (
                                        _pilot_side_str
                                        and _wp["type"] != _pilot_side_str
                                    ):
                                        if (
                                            _wpnl_n >= 1.60
                                            or (
                                                _wpnl_n >= 0.50
                                                and (_r15_w * _pilot_dir) >= 0.25
                                            )
                                            or _wpnl_n <= -1.80
                                        ):
                                            if self.send_ea_command(
                                                f"CLOSE_POS|{_wtk}"
                                            ):
                                                self.closed_tickets_cooldown[_wtk] = (
                                                    now_ts
                                                )
                                                logger.info(
                                                    f"🛡️ [SZÁRNYSEGÉD PAJZS ZÁRÁS] #{_wtk} ({_wp['type']}) PnL=${float(_wp.get('pnl_usd', 0.0)):+.2f}"
                                                )
                                    elif (
                                        _pilot_side_str
                                        and _wp["type"] == _pilot_side_str
                                        and _hmm_vs_pilot
                                        and _wpnl_n >= 1.80
                                    ):
                                        if self.send_ea_command(f"CLOSE_POS|{_wtk}"):
                                            self.closed_tickets_cooldown[_wtk] = now_ts
                                            logger.info(
                                                f"🛡️ [SZÁRNYSEGÉD PROFIT ZÁRÁS] #{_wtk} HMM ellenszélben profit rögzítve (${float(_wp.get('pnl_usd', 0.0)):+.2f})"
                                            )

                                # 2) Pilóta irányú támogató mozgó LIMIT (max 1 db, HMM ellenszélnél visszavonva)
                                if _pilot_dir != 0:
                                    _sup_kind = (
                                        "BUY_LIMIT" if _pilot_dir == 1 else "SELL_LIMIT"
                                    )
                                    _sup_pends = [
                                        o
                                        for o in _wing_pends
                                        if o.get("order_kind") == _sup_kind
                                    ]
                                    if (
                                        _hmm_vs_off
                                        or _stand_down_now
                                        or (
                                            (not _tra_smc_allow) and _off_side_pl <= 0.0
                                        )
                                    ):
                                        self._cancel_pursuit_breakout_pends(
                                            _pilot_dir, _wing_pends, now_ts
                                        )
                                    if _hmm_vs_pilot:
                                        for _so in _sup_pends:
                                            _stk = int(_so.get("ticket", 0))
                                            if self.send_ea_command(f"CANCEL|{_stk}"):
                                                self._last_wing_act_ts = now_ts
                                                logger.info(
                                                    f"🛡️ [SZÁRNYSEGÉD] HMM sokk a pilóta ellen → támogató {_sup_kind} #{_stk} visszavonva"
                                                )
                                    elif len(_wing_pos) < (
                                        _max_pursuit_pos if _pursuit_ok else 2
                                    ):
                                        _spr_w = max(0.05, ask - bid)
                                        _sup_d = min(
                                            1.80 * _px_s,
                                            max(
                                                0.65 * _px_s,
                                                _spr_w * 2.5,
                                                0.78 * _atr_w,
                                            ),
                                        )
                                        _sup_px = round(
                                            (bid - _sup_d)
                                            if _pilot_dir == 1
                                            else (ask + _sup_d),
                                            _dec_d,
                                        )
                                        _placed_sup_now = False
                                        if _sup_pends:
                                            _so0 = _sup_pends[0]
                                            _stk = int(_so0["ticket"])
                                            if (
                                                abs(cur_v) < 0.30 * _px_s
                                                and (now_ts - _bp_ts.get(_stk, 0.0))
                                                >= 4.0
                                                and abs(
                                                    float(_so0.get("price", 0.0))
                                                    - _sup_px
                                                )
                                                >= 0.55 * _px_s
                                                and (
                                                    now_ts
                                                    - getattr(
                                                        self, "_last_wing_act_ts", 0.0
                                                    )
                                                )
                                                >= 2.5
                                            ):
                                                _maint_cmds.append(
                                                    f"MODIFY|{_stk}|{_sup_px:.{_dec_d}f}"
                                                )
                                                self._bot_sent_modifies[_stk] = (
                                                    _sup_px,
                                                    now_ts,
                                                )
                                                _bp_ts[_stk] = now_ts
                                                self._last_wing_act_ts = now_ts
                                                logger.info(
                                                    f"🛡️ [SZÁRNYSEGÉD] Támogató {_sup_kind} #{_stk} követi a pilótát ➔ {_sup_px:.{_dec_d}f} (táv={_sup_d:.2f}$)"
                                                )
                                        elif (
                                            now_ts
                                            - getattr(self, "_last_wing_place_ts", 0.0)
                                        ) >= 5.0 and len(self.live_pendings) < 25:
                                            _maint_cmds.append(
                                                f"{_sup_kind}|{_sup_px:.{_dec_d}f}|{_d_lot:.2f}"
                                            )
                                            self._last_wing_place_ts = now_ts
                                            self._last_wing_act_ts = now_ts
                                            _placed_sup_now = True
                                            logger.info(
                                                f"🛡️ [SZÁRNYSEGÉD] Támogató {_sup_kind} ({_d_lot:.2f} lot) kihelyezve @ {_sup_px:.{_dec_d}f} (táv={_sup_d:.2f}$)"
                                            )
                                        if (
                                            (not _placed_sup_now)
                                            and _tra_smc_allow
                                            and (not _hmm_vs_off)
                                            and (not _stand_down_now)
                                            and (
                                                now_ts
                                                - getattr(
                                                    self, "_last_pursuit_pend_ts", 0.0
                                                )
                                            )
                                            >= 5.5
                                        ):
                                            _pcmd_w = self._plan_pursuit_pending_cmd(
                                                _pilot_dir,
                                                _pursuit_ok,
                                                _mfi_exhausted,
                                                _off_side_pl,
                                                _sup_d,
                                                _px_s,
                                                _atr_w,
                                                _dec_d,
                                                bid,
                                                ask,
                                                _d_lot,
                                                _wing_pends,
                                                max_tot_pends=25,
                                            )
                                            if _pcmd_w:
                                                _maint_cmds.append(_pcmd_w)
                                                self._last_pursuit_pend_ts = now_ts
                                                _pursuit_triggered = True
                                                logger.info(
                                                    f"⚔️ [ÜLDÖZÉS PENDING LÉTRA] {_pcmd_w} | TCN+SMC=OK Pl=${_off_side_pl:+.2f} Pursuit={_pursuit_ok}"
                                                )

                                    # 3) Védelmi ellen-STOP pajzs szorongatott helyzetben
                                    _sh_kind = (
                                        "SELL_STOP" if _pilot_dir == 1 else "BUY_STOP"
                                    )
                                    _sh_pends = [
                                        o
                                        for o in _wing_pends
                                        if o.get("order_kind") == _sh_kind
                                    ]
                                    _pilot_pressured = (
                                        (_pilot_pl <= -1.80 * max(1, min(4, _pilot_n)))
                                        or _hmm_vs_pilot
                                        or (
                                            float(_duel_dec.get("comp_score", 0.0))
                                            * _pilot_dir
                                            <= -0.35
                                        )
                                    )
                                    _has_filled_shield = any(
                                        p["type"] != _pilot_side_str for p in _wing_pos
                                    )
                                    if (
                                        _pilot_pressured
                                        and (not _has_filled_shield)
                                        and len(_wing_pos) < 2
                                    ):
                                        _sh_d = min(
                                            2.40 * _px_s,
                                            max(1.10 * _px_s, 1.00 * _atr_w),
                                        )
                                        _sh_px = round(
                                            (bid - _sh_d)
                                            if _pilot_dir == 1
                                            else (ask + _sh_d),
                                            _dec_d,
                                        )
                                        if _sh_pends:
                                            _sho0 = _sh_pends[0]
                                            _shtk = int(_sho0["ticket"])
                                            if (
                                                abs(cur_v) < 0.30 * _px_s
                                                and (now_ts - _bp_ts.get(_shtk, 0.0))
                                                >= 5.0
                                                and abs(
                                                    float(_sho0.get("price", 0.0))
                                                    - _sh_px
                                                )
                                                >= 0.65 * _px_s
                                                and (
                                                    now_ts
                                                    - getattr(
                                                        self, "_last_wing_act_ts", 0.0
                                                    )
                                                )
                                                >= 2.5
                                            ):
                                                _maint_cmds.append(
                                                    f"MODIFY|{_shtk}|{_sh_px:.{_dec_d}f}"
                                                )
                                                self._bot_sent_modifies[_shtk] = (
                                                    _sh_px,
                                                    now_ts,
                                                )
                                                _bp_ts[_shtk] = now_ts
                                                self._last_wing_act_ts = now_ts
                                                logger.info(
                                                    f"🛡️ [SZÁRNYSEGÉD PAJZS] {_sh_kind} #{_shtk} igazítva ➔ {_sh_px:.{_dec_d}f}"
                                                )
                                        elif (
                                            now_ts
                                            - getattr(self, "_last_wing_shield_ts", 0.0)
                                        ) >= 8.0 and len(self.live_pendings) < 25:
                                            _maint_cmds.append(
                                                f"{_sh_kind}|{_sh_px:.{_dec_d}f}|{_d_lot:.2f}"
                                            )
                                            self._last_wing_shield_ts = now_ts
                                            self._last_wing_act_ts = now_ts
                                            logger.info(
                                                f"🛡️ [SZÁRNYSEGÉD PAJZS] Védelmi {_sh_kind} ({_d_lot:.2f} lot) @ {_sh_px:.{_dec_d}f} (Pilóta PL=${_pilot_pl:+.2f})"
                                            )
                                    elif (
                                        (not _pilot_pressured)
                                        and _pilot_pl >= 0.0
                                        and _sh_pends
                                        and (
                                            now_ts
                                            - getattr(self, "_last_wing_act_ts", 0.0)
                                        )
                                        >= 2.5
                                    ):
                                        for _sho in _sh_pends:
                                            _shtk = int(_sho.get("ticket", 0))
                                            if self.send_ea_command(f"CANCEL|{_shtk}"):
                                                self._last_wing_act_ts = now_ts
                                                logger.info(
                                                    f"🛡️ [SZÁRNYSEGÉD PAJZS] Pilóta pluszban → felesleges {_sh_kind} #{_shtk} visszavonva"
                                                )

                                    # 4) Taktikai támogató pozíció & TRA-TCN+SMC sikeres offenzíva-üldözés (ésszel, max 5 pozícióig)
                                    if (
                                        _d_exec_ok
                                        and _d_act in ("PROBE_MARKET", "PRESS_WAVE")
                                        and _d_dir == _pilot_dir
                                        and bool(_duel_dec.get("all_aligned", False))
                                        and (
                                            float(_duel_dec.get("comp_score", 0.0))
                                            * _pilot_dir
                                            >= 0.40
                                        )
                                        and (not _hmm_vs_pilot)
                                        and (not _stand_down_now)
                                        and (not is_po_mode)
                                        and len(_wing_pos)
                                        < (_max_pursuit_pos if _pursuit_ok else 2)
                                    ):
                                        _maint_cmds.append(
                                            f"{'MARKET_BUY' if _pilot_dir > 0 else 'MARKET_SELL'}|{_d_lot:.2f}"
                                        )
                                        self._last_duelist_exec_ts = now_ts
                                        if len(_wing_pos) >= 2:
                                            self._last_pursuit_mkt_ts = now_ts
                                            _pursuit_triggered = True
                                        logger.info(
                                            f"⚔️ [SZÁRNYSEGÉD TAKTIKAI] {'BUY' if _pilot_dir > 0 else 'SELL'} ({_d_lot:.2f} lot) pilóta támogatására | "
                                            f"Comp={_duel_dec.get('comp_score', 0.0):+.2f} AllOK=True"
                                        )
                                    elif (
                                        _pursuit_ok
                                        and (not is_po_mode)
                                        and (not _mfi_exhausted)
                                        and (not _spike_chase)
                                        and len(_wing_pos) < _max_pursuit_pos
                                        and (
                                            now_ts
                                            - getattr(self, "_last_pursuit_mkt_ts", 0.0)
                                        )
                                        >= 14.0
                                        and self._can_open_pursuit_market(
                                            _pilot_dir,
                                            _px_s,
                                            _atr_w,
                                            bid,
                                            ask,
                                            own_only=True,
                                        )
                                    ):
                                        _maint_cmds.append(
                                            f"{'MARKET_BUY' if _pilot_dir > 0 else 'MARKET_SELL'}|{_d_lot:.2f}"
                                        )
                                        self._last_pursuit_mkt_ts = now_ts
                                        self._last_duelist_exec_ts = now_ts
                                        _pursuit_triggered = True
                                        logger.info(
                                            f"⚔️ [ÜLDÖZÉS HULLÁM] {'BUY' if _pilot_dir > 0 else 'SELL'} ({_d_lot:.2f} lot) | "
                                            f"OffPL=${_off_side_pl:+.2f} r15={_r15_off:+.2f} MFI={_mfi_now:.0f} WingN={len(_wing_pos)}/{_max_pursuit_pos}"
                                        )

                                # 5) Pilóta Pending Őrző & Taktikai Közelhúzó (rossz limit eltolás/törlés, távoli taktikai közelítés)
                                _pilot_pends = [
                                    o
                                    for o in self.live_pendings
                                    if int(o.get("ticket", 0)) not in _bot_tix
                                ]
                                if (
                                    _pilot_pends
                                    and (
                                        now_ts
                                        - getattr(self, "_last_pilot_pend_act_ts", 0.0)
                                    )
                                    >= 2.2
                                ):
                                    _just_mod_tix = {
                                        int(c.split("|")[1])
                                        for c in _maint_cmds
                                        if c.startswith("MODIFY|")
                                    }
                                    _acted_pp = False

                                    def _pp_collides(_cpx: float, _skp: int) -> bool:
                                        return any(
                                            int(_oo.get("ticket", 0)) != _skp
                                            and abs(float(_oo.get("price", 0.0)) - _cpx)
                                            < (0.40 * _px_s)
                                            for _oo in self.live_pendings
                                        )

                                    # Prioritás 1: Elhalt távoli árva pilóta-pendingek törlése (>= 7.50$, >= 180s)
                                    for _po in _pilot_pends:
                                        _ptk = int(_po.get("ticket", 0))
                                        _opx = float(_po.get("price", 0.0))
                                        if (
                                            abs(_opx - _cur_m_d) >= 7.50 * _px_s
                                            and (now_ts - _bp_ts.get(_ptk, now_ts))
                                            >= 180.0
                                        ):
                                            if self.send_ea_command(f"CANCEL|{_ptk}"):
                                                _bp_ts.pop(_ptk, None)
                                                self._last_pilot_pend_act_ts = now_ts
                                                _acted_pp = True
                                                logger.info(
                                                    f"🧹 [SZÁRNYSEGÉD TAKARÍTÁS] Elhalt távoli pilóta pending #{_ptk} törölve ({_po.get('order_kind')} @ {_opx:.{_dec_d}f})"
                                                )
                                                break

                                    # Prioritás 2: Veszedelmesen közeli ellentétes LIMIT törlése HMM sokknál vagy veszélyeztetett nyerő pilótánál
                                    if (not _acted_pp) and _pilot_dir != 0:
                                        _opp_lim_k = (
                                            "SELL_LIMIT"
                                            if _pilot_dir == 1
                                            else "BUY_LIMIT"
                                        )
                                        _opp_threat = _hmm_vs_pilot or (
                                            _pilot_pl >= 1.50
                                            and (
                                                (_r15_w * (-_pilot_dir)) >= 0.12
                                                or (cur_v * (-_pilot_dir))
                                                >= 0.18 * _px_s
                                                or (
                                                    float(
                                                        _duel_dec.get("comp_score", 0.0)
                                                    )
                                                    * (-_pilot_dir)
                                                )
                                                >= 0.25
                                                or (
                                                    _l_hmm_w_fresh
                                                    and float(
                                                        _l_hmm_w.get("surprise", 0.0)
                                                    )
                                                    >= 0.85
                                                )
                                            )
                                        )
                                        if _opp_threat:
                                            for _po in _pilot_pends:
                                                _ptk = int(_po.get("ticket", 0))
                                                _okind = str(_po.get("order_kind", ""))
                                                _opx = float(_po.get("price", 0.0))
                                                if (
                                                    _ptk not in _just_mod_tix
                                                    and _okind == _opp_lim_k
                                                    and abs(_opx - _cur_m_d)
                                                    <= 1.20 * _px_s
                                                ):
                                                    if self.send_ea_command(
                                                        f"CANCEL|{_ptk}"
                                                    ):
                                                        _bp_ts.pop(_ptk, None)
                                                        self._last_pilot_pend_act_ts = (
                                                            now_ts
                                                        )
                                                        _acted_pp = True
                                                        logger.info(
                                                            f"🛡️ [SZÁRNYSEGÉD PENDING TÖRLÉS] Veszélyes közeli {_okind} #{_ptk} törölve @ {_opx:.{_dec_d}f} (Pilóta PL=${_pilot_pl:+.2f})"
                                                        )
                                                        break

                                    # Prioritás 3: Rossz közeli LIMIT (<= 1.25$) eltolása (1.90–3.40$) HMM sokk / ellenáramlatnál
                                    _pushed_pp = getattr(
                                        self, "_pilot_pend_pushed_ts", None
                                    )
                                    if _pushed_pp is None:
                                        self._pilot_pend_pushed_ts = {}
                                        _pushed_pp = self._pilot_pend_pushed_ts
                                    if len(_pushed_pp) > 128:
                                        _live_pp_tix = {
                                            int(_po.get("ticket", 0))
                                            for _po in _pilot_pends
                                        }
                                        for _old_pt in list(_pushed_pp.keys()):
                                            if _old_pt not in _live_pp_tix:
                                                _pushed_pp.pop(_old_pt, None)
                                    if not _acted_pp:
                                        _hmm_s_dir = (
                                            (
                                                -1
                                                if float(_l_hmm_w.get("ret1", 0.0))
                                                < -0.02
                                                else (
                                                    1
                                                    if float(_l_hmm_w.get("ret1", 0.0))
                                                    > 0.02
                                                    else 0
                                                )
                                            )
                                            if (
                                                _l_hmm_w_fresh
                                                and float(_l_hmm_w.get("surprise", 0.0))
                                                >= 1.00
                                            )
                                            else 0
                                        )
                                        _push_base = min(
                                            3.40 * _px_s,
                                            max(1.90 * _px_s, 1.55 * _atr_w),
                                        )
                                        for _po in _pilot_pends:
                                            _ptk = int(_po.get("ticket", 0))
                                            _okind = str(_po.get("order_kind", ""))
                                            if _ptk in _just_mod_tix or _okind not in (
                                                "BUY_LIMIT",
                                                "SELL_LIMIT",
                                            ):
                                                continue
                                            _opx = float(_po.get("price", 0.0))
                                            _is_bl = _okind == "BUY_LIMIT"
                                            _dist_l = (
                                                (_cur_m_d - _opx)
                                                if _is_bl
                                                else (_opx - _cur_m_d)
                                            )
                                            if _dist_l < 0.0 or _dist_l > 1.25 * _px_s:
                                                continue
                                            _bad_lim = (
                                                _is_bl
                                                and (
                                                    cur_v <= -0.22 * _px_s
                                                    or _r15_w <= -0.22
                                                    or _hmm_s_dir == -1
                                                    or (
                                                        _pilot_dir == 1
                                                        and _hmm_vs_pilot
                                                    )
                                                )
                                            ) or (
                                                (not _is_bl)
                                                and (
                                                    cur_v >= 0.22 * _px_s
                                                    or _r15_w >= 0.22
                                                    or _hmm_s_dir == 1
                                                    or (
                                                        _pilot_dir == -1
                                                        and _hmm_vs_pilot
                                                    )
                                                )
                                            )
                                            if _bad_lim:
                                                _sign_l = -1.0 if _is_bl else 1.0
                                                for _stp in (
                                                    0.0,
                                                    0.45 * _px_s,
                                                    0.90 * _px_s,
                                                ):
                                                    _cd = min(
                                                        3.40 * _px_s, _push_base + _stp
                                                    )
                                                    _cpx = round(
                                                        _cur_m_d + _sign_l * _cd, _dec_d
                                                    )
                                                    if abs(_cpx - _opx) >= (
                                                        0.35 * _px_s
                                                    ) and (
                                                        not _pp_collides(_cpx, _ptk)
                                                    ):
                                                        _maint_cmds.append(
                                                            f"MODIFY|{_ptk}|{_cpx:.{_dec_d}f}"
                                                        )
                                                        self._bot_sent_modifies[
                                                            _ptk
                                                        ] = (_cpx, now_ts)
                                                        _bp_ts[_ptk] = now_ts
                                                        _pushed_pp[_ptk] = now_ts
                                                        self._last_pilot_pend_act_ts = (
                                                            now_ts
                                                        )
                                                        _acted_pp = True
                                                        logger.info(
                                                            f"🛡️ [SZÁRNYSEGÉD PENDING VÉDELEM] Pilóta {_okind} #{_ptk} biztonságosabbra tolva {_opx:.{_dec_d}f} ➔ {_cpx:.{_dec_d}f}"
                                                        )
                                                        break
                                                if _acted_pp:
                                                    break

                                    # Prioritás 4: Elsodródott (2.25–7.50$) irányba álló taktikai pilóta LIMIT közelebb húzása (1.05–1.85$, 15s anti-ping-pong védelemmel)
                                    if (
                                        (not _acted_pp)
                                        and _pilot_dir != 0
                                        and abs(cur_v) < 0.25 * _px_s
                                        and (not _hmm_vs_pilot)
                                        and (not _stand_down_now)
                                    ):
                                        _same_lim_k = (
                                            "BUY_LIMIT"
                                            if _pilot_dir == 1
                                            else "SELL_LIMIT"
                                        )
                                        _comp_w = float(
                                            _duel_dec.get("comp_score", 0.0)
                                        )
                                        _aligned_pull = (
                                            (_d_dir == _pilot_dir)
                                            or ((_comp_w * _pilot_dir) >= 0.20)
                                            or bool(_duel_dec.get("all_aligned", False))
                                        ) and ((_r15_w * _pilot_dir) >= -0.10)
                                        if _aligned_pull:
                                            _pull_base = min(
                                                1.85 * _px_s,
                                                max(1.05 * _px_s, 0.95 * _atr_w),
                                            )
                                            for _po in _pilot_pends:
                                                _ptk = int(_po.get("ticket", 0))
                                                _okind = str(_po.get("order_kind", ""))
                                                _opx = float(_po.get("price", 0.0))
                                                if (
                                                    _ptk in _just_mod_tix
                                                    or _okind != _same_lim_k
                                                    or (now_ts - _bp_ts.get(_ptk, 0.0))
                                                    < 4.0
                                                    or (
                                                        now_ts
                                                        - _pushed_pp.get(_ptk, 0.0)
                                                    )
                                                    < 15.0
                                                ):
                                                    continue
                                                _dist_l = (
                                                    (_cur_m_d - _opx)
                                                    if _pilot_dir == 1
                                                    else (_opx - _cur_m_d)
                                                )
                                                if (
                                                    (2.25 * _px_s)
                                                    <= _dist_l
                                                    < (7.50 * _px_s)
                                                ):
                                                    for _stp in (
                                                        0.0,
                                                        0.45 * _px_s,
                                                        0.80 * _px_s,
                                                    ):
                                                        _cd = round(
                                                            _pull_base + _stp, _dec_d
                                                        )
                                                        if (
                                                            _cd < 1.05 * _px_s
                                                            or _cd > 1.85 * _px_s
                                                        ):
                                                            continue
                                                        _cpx = round(
                                                            (_cur_m_d - _cd)
                                                            if _pilot_dir == 1
                                                            else (_cur_m_d + _cd),
                                                            _dec_d,
                                                        )
                                                        if abs(_cpx - _opx) >= (
                                                            0.40 * _px_s
                                                        ) and (
                                                            not _pp_collides(_cpx, _ptk)
                                                        ):
                                                            _maint_cmds.append(
                                                                f"MODIFY|{_ptk}|{_cpx:.{_dec_d}f}"
                                                            )
                                                            self._bot_sent_modifies[
                                                                _ptk
                                                            ] = (_cpx, now_ts)
                                                            _bp_ts[_ptk] = now_ts
                                                            self._last_pilot_pend_act_ts = now_ts
                                                            _acted_pp = True
                                                            logger.info(
                                                                f"🎯 [SZÁRNYSEGÉD KÖZELHÚZÁS] Pilóta {_okind} #{_ptk} közelebb hozva {_opx:.{_dec_d}f} ➔ {_cpx:.{_dec_d}f} (táv={_cd:.2f}$)"
                                                            )
                                                            break
                                                    if _acted_pp:
                                                        break
                                bait_cmds = _maint_cmds
                                bait_notes = (
                                    "WINGMAN_SUPPORT+PURSUIT"
                                    if _pursuit_triggered
                                    else "WINGMAN_SUPPORT"
                                )
                        else:
                            self._last_wingman_state = {
                                "enabled": False,
                                "state": "AUTONOMOUS",
                                "pilot_n": _pilot_n,
                                "pilot_dir": _pilot_dir,
                                "pilot_pl": round(_pilot_pl, 2),
                                "wing_n": len(_wing_pos),
                                "wing_pends": len(_wing_pends),
                            }

                        if (
                            not _wing_on
                            and _d_exec_ok
                            and _d_act == "PROBE_PENDING"
                            and _d_dir != 0
                            and (not _stand_down_now)
                        ):
                            _pend_dist_d = float(
                                _duel_dec.get("dyn_pend_dist", 0.65 * _px_s)
                            )
                            _want_kind = "BUY_LIMIT" if _d_dir > 0 else "SELL_LIMIT"
                            _tgt_px = round(
                                (_cur_m_d - _pend_dist_d)
                                if _d_dir > 0
                                else (_cur_m_d + _pend_dist_d),
                                _dec_d,
                            )
                            _same_pends = [
                                o
                                for o in self.live_pendings
                                if o.get("order_kind") == _want_kind
                            ]
                            _far_p = next(
                                (
                                    o
                                    for o in _same_pends
                                    if int(o.get("ticket", 0)) in _bot_tix
                                    and (
                                        abs(float(o.get("price", 0.0)) - _cur_m_d)
                                        > 0.55 * _px_s
                                        or (
                                            now_ts
                                            - _bp_ts.get(
                                                int(o.get("ticket", 0)), now_ts
                                            )
                                        )
                                        >= 12.0
                                    )
                                ),
                                None,
                            )
                            if _far_p is not None:
                                _ftk = int(_far_p["ticket"])
                                _maint_cmds.append(
                                    f"MODIFY|{_ftk}|{_tgt_px:.{_dec_d}f}"
                                )
                                _bp_ts[_ftk] = now_ts
                                self._last_duelist_exec_ts = now_ts
                                bait_notes = f"DUEL_REUSE_PEND_{_d_side}"
                                logger.info(
                                    f"⚔️ [DUELIST AKCIÓ] PROBE_PENDING {_d_side} ({_d_lot:.2f} lot) @ {_tgt_px:.{_dec_d}f} "
                                    f"(dist={_pend_dist_d:.2f}$, frissítve #{_ftk}) | Probs={_duel_dec['probs']} | Edge={_duel_dec['edge_signed']:+.2f}"
                                )
                            _bot_same_pends = [
                                o
                                for o in _same_pends
                                if int(o.get("ticket", 0)) in _bot_tix
                            ]
                            if (
                                len(_bot_same_pends) == 0
                                and len(self.live_pendings) < 10
                            ):
                                self.send_ea_command("SET_MODE|LIMIT")
                                self.send_ea_command("SET_ENTRY|PENDING")
                                self.send_ea_command(
                                    self._format_set_params(
                                        _d_lot, 1, _pend_dist_d, 1.0
                                    )
                                )
                                self._last_firegrid_tgt_px = (_tgt_px, now_ts)
                                _maint_cmds.append(f"FIREGRID|{_d_side}|{_d_lot:.2f}")
                                self._last_duelist_exec_ts = now_ts
                                bait_notes = f"DUEL_PEND_{_d_side}"
                                logger.info(
                                    f"⚔️ [DUELIST AKCIÓ] PROBE_PENDING {_d_side} ({_d_lot:.2f} lot) dist={_pend_dist_d:.2f}$ @ ~{_tgt_px:.{_dec_d}f} "
                                    f"| Probs={_duel_dec['probs']} | Edge={_duel_dec['edge_signed']:+.2f}"
                                )
                            else:
                                bait_notes = f"DUEL_PEND_CAP_{_d_side}"
                        _defcon_now = int(_m_plan.get("defcon", 1))
                        _dom_live_dir = (
                            1 if buys_n > sells_n else (-1 if sells_n > buys_n else 0)
                        )
                        _defcon_hold_attack = (
                            _defcon_now >= 2
                            and _dom_live_dir != 0
                            and _d_dir == _dom_live_dir
                        )
                        _max_press_live = (
                            _max_pursuit_pos
                            if (_pursuit_ok and _defcon_now == 1)
                            else min(
                                6 if _duel_dec.get("regime") == "RALLY_SURF" else 4,
                                max(
                                    2, int(round(float(_m_pb.get("target_lots", 3.0))))
                                ),
                            )
                        )
                        _press_capped = (
                            _d_act == "PRESS_WAVE"
                            and len(self.live_positions) >= _max_press_live
                        )
                        if (
                            not _wing_on
                            and _d_exec_ok
                            and _d_act in ("PROBE_MARKET", "PRESS_WAVE")
                            and _d_dir != 0
                            and (not is_po_mode)
                            and (not _defcon_hold_attack)
                            and (not (_stand_down_now and _d_act == "PROBE_MARKET"))
                            and (not _press_capped)
                        ):
                            _maint_cmds.append(
                                f"{'MARKET_BUY' if _d_dir > 0 else 'MARKET_SELL'}|{_d_lot:.2f}"
                            )
                            self._last_duelist_exec_ts = now_ts
                            bait_notes = f"DUEL_{_d_act}_{_d_side}"
                            logger.info(
                                f"⚔️ [DUELIST AKCIÓ:{_duel_dec.get('regime', 'BOX')}] {_d_act} {_d_side} ({_d_lot:.2f} lot) "
                                f"| Probs={_duel_dec['probs']} | BoxPos={_duel_dec.get('box_pos', 0.0):+.2f} RScore={_duel_dec.get('rally_score', 0.0):.2f} | "
                                f"RealDF={_duel_dec.get('raw_delta', 50.0):.1f} MFI={_duel_dec.get('raw_mfi', 50.0):.0f} "
                                f"Comp={_duel_dec.get('comp_score', 0.0):+.2f} AllOK={_duel_dec.get('all_aligned', False)} | r15={_duel_dec.get('r_15s', 0.0):+.2f}"
                            )
                        elif not bait_notes:
                            bait_notes = f"DUEL_{_d_act}"

                        if (not _wing_on) and _defcon_now == 1 and _off_dir != 0:
                            _auto_own_pends = [
                                o
                                for o in self.live_pendings
                                if int(o.get("ticket", 0)) in _bot_tix
                            ]
                            if (
                                _hmm_vs_off
                                or _stand_down_now
                                or ((not _tra_smc_allow) and _off_side_pl <= 0.0)
                            ):
                                self._cancel_pursuit_breakout_pends(
                                    _off_dir, _auto_own_pends, now_ts
                                )
                            else:
                                _placed_auto_mkt = any(
                                    c.startswith(("MARKET_BUY|", "MARKET_SELL|"))
                                    for c in _maint_cmds
                                )
                                if (
                                    (not _placed_auto_mkt)
                                    and _pursuit_ok
                                    and (not is_po_mode)
                                    and (not _mfi_exhausted)
                                    and (not _spike_chase)
                                    and _d_exec_ok
                                    and len(self.live_positions) < _max_pursuit_pos
                                    and (
                                        now_ts
                                        - getattr(self, "_last_pursuit_mkt_ts", 0.0)
                                    )
                                    >= 14.0
                                    and self._can_open_pursuit_market(
                                        _off_dir,
                                        _px_s,
                                        _atr_w,
                                        bid,
                                        ask,
                                        own_only=False,
                                    )
                                ):
                                    _maint_cmds.append(
                                        f"{'MARKET_BUY' if _off_dir > 0 else 'MARKET_SELL'}|{_d_lot:.2f}"
                                    )
                                    self._last_pursuit_mkt_ts = now_ts
                                    self._last_duelist_exec_ts = now_ts
                                    _pursuit_triggered = True
                                    logger.info(
                                        f"⚔️ [PARANCSNOK ÜLDÖZÉS HULLÁM] {'BUY' if _off_dir > 0 else 'SELL'} ({_d_lot:.2f} lot) | "
                                        f"OffPL=${_off_side_pl:+.2f} r15={_r15_off:+.2f} MFI={_mfi_now:.0f} Pos={len(self.live_positions)}/{_max_pursuit_pos}"
                                    )
                                _placed_auto_pend = any(
                                    c.startswith(
                                        (
                                            "FIREGRID|",
                                            "BUY_LIMIT|",
                                            "SELL_LIMIT|",
                                            "BUY_STOP|",
                                            "SELL_STOP|",
                                        )
                                    )
                                    for c in _maint_cmds
                                )
                                _flat_ladder_ok = (len(self.live_positions) > 0) or (
                                    (not _duel_against_htf)
                                    and (
                                        _d_act
                                        in (
                                            "PROBE_PENDING",
                                            "PROBE_MARKET",
                                            "PRESS_WAVE",
                                        )
                                        or abs(_tcn_edge_d) >= 0.08
                                    )
                                )
                                if (
                                    (not _placed_auto_pend)
                                    and _flat_ladder_ok
                                    and (
                                        len(self.live_positions) == 0
                                        or _pursuit_ok
                                        or _off_side_pl >= -0.10
                                    )
                                    and (
                                        now_ts
                                        - getattr(self, "_last_defcon_cancel_ts", 0.0)
                                    )
                                    >= 15.0
                                    and _tra_smc_allow
                                    and (
                                        not (
                                            bool(_m_plan.get("cancel_same_pends"))
                                            and (not _pursuit_ok)
                                        )
                                    )
                                    and len(self.live_positions) < _max_pursuit_pos
                                    and (
                                        now_ts
                                        - getattr(self, "_last_pursuit_pend_ts", 0.0)
                                    )
                                    >= 5.5
                                ):
                                    _spr_a = max(0.05, ask - bid)
                                    _max_sup_d = (
                                        (1.35 * _px_s)
                                        if len(self.live_positions) == 0
                                        else (1.80 * _px_s)
                                    )
                                    _sup_da = min(
                                        _max_sup_d,
                                        max(0.65 * _px_s, _spr_a * 2.5, 0.78 * _atr_w),
                                    )
                                    _pcmd_a = self._plan_pursuit_pending_cmd(
                                        _off_dir,
                                        _pursuit_ok,
                                        _mfi_exhausted,
                                        _off_side_pl,
                                        _sup_da,
                                        _px_s,
                                        _atr_w,
                                        _dec_d,
                                        bid,
                                        ask,
                                        _d_lot,
                                        _auto_own_pends,
                                        max_tot_pends=max(10, _max_pursuit_pos + 10),
                                    )
                                    if _pcmd_a:
                                        _maint_cmds.append(_pcmd_a)
                                        self._last_pursuit_pend_ts = now_ts
                                        _pursuit_triggered = True
                                        logger.info(
                                            f"⚔️ [PARANCSNOK PENDING LÉTRA] {_pcmd_a} | TCN+SMC=OK Pl=${_off_side_pl:+.2f} Pursuit={_pursuit_ok}"
                                        )
                            if _pursuit_triggered and "PURSUIT" not in bait_notes:
                                bait_notes = (
                                    f"{bait_notes}+PURSUIT"
                                    if bait_notes
                                    else "DUEL_PURSUIT"
                                )

                        # Kétoldali Meta-NN ➔ MCTS DEFCON 1-2-3 Harcászati Védelmi Végrehajtás
                        _last_ctr_ts = getattr(self, "_last_counter_trap_ts", 0.0)
                        _last_def_act_ts = getattr(self, "_last_defcon_action_ts", 0.0)
                        _live_tix_set = {int(p["ticket"]) for p in self.live_positions}
                        self._ctr_trap_tickets = {
                            tk
                            for tk in getattr(self, "_ctr_trap_tickets", set())
                            if tk in _live_tix_set
                        }
                        self._non_trap_tickets = {
                            tk
                            for tk in getattr(self, "_non_trap_tickets", set())
                            if tk in _live_tix_set
                        }
                        _rs_live = float(_duel_dec.get("rally_score", 0.0))
                        _trap_stop_lim = -1.65 if _rs_live >= 0.24 else -2.80
                        # Csapda teljesülés pontos felismerése oldal+ár egyezéssel (meglévő fő pozíció sosem keverhető össze!)
                        for _p_c in self.live_positions:
                            _tk_c = int(_p_c["ticket"])
                            if _tk_c not in _bot_open_w:
                                continue
                            if (
                                _tk_c not in self._ctr_trap_tickets
                                and _tk_c not in self._non_trap_tickets
                            ):
                                _is_minor_side = (
                                    _p_c["type"] == "BUY" and buys_n <= sells_n
                                ) or (_p_c["type"] == "SELL" and sells_n <= buys_n)
                                _match_spec = any(
                                    _p_c["type"] == c_side
                                    and abs(float(_p_c["price"]) - c_px) <= 0.30 * _px_s
                                    for c_side, c_px in getattr(
                                        self, "_ctr_trap_specs", []
                                    )
                                )
                                if _is_minor_side and _match_spec:
                                    self._ctr_trap_tickets.add(_tk_c)
                                else:
                                    self._non_trap_tickets.add(_tk_c)
                            if _tk_c in self._ctr_trap_tickets:
                                _lot_c = max(0.01, float(_p_c.get("lot", 0.01)))
                                _pnl_nc = float(_p_c.get("pnl_usd", 0.0)) / max(
                                    1.0, _lot_c / 0.01
                                )
                                if (
                                    _pnl_nc >= 1.50 or _pnl_nc <= _trap_stop_lim
                                ) and now_ts - self.closed_tickets_cooldown.get(
                                    _tk_c, 0.0
                                ) >= 5.0:
                                    self.send_ea_command(f"CLOSE_POS|{_tk_c}")
                                    self.closed_tickets_cooldown[_tk_c] = now_ts
                                    logger.info(
                                        f"🛡️ [CSAPDA LEZÁRÁS] #{_tk_c} ({_p_c['type']}) {'TP' if _pnl_nc > 0 else 'STOP'} ${_pnl_nc:+.2f}"
                                    )

                        # DEFCON 1/2/3 azonnali beavatkozás: hátsó azonos LIMIT visszavonása (csak önálló módban) + DEFCON 3 vesztő szárny evakuálása
                        _pos_seen_ev = getattr(self, "_pos_first_seen_ts", None)
                        if _pos_seen_ev is None:
                            self._pos_first_seen_ts = {}
                            _pos_seen_ev = self._pos_first_seen_ts
                        _act_ev_tix = set()
                        for _pev in self.live_positions:
                            _tk_ev = int(_pev.get("ticket", 0))
                            _act_ev_tix.add(_tk_ev)
                            if _tk_ev not in _pos_seen_ev:
                                _pos_seen_ev[_tk_ev] = now_ts
                        for _old_ev in list(_pos_seen_ev.keys()):
                            if _old_ev not in _act_ev_tix:
                                _pos_seen_ev.pop(_old_ev, None)

                        _evac_allowed_wing = bool(
                            getattr(self.copilot_cfg, "abandon_early_enabled", True)
                        )
                        if (
                            _m_plan
                            and (_defcon_now >= 2 or _m_plan.get("cancel_same_pends"))
                            and (now_ts - _last_def_act_ts >= 6.0)
                        ):
                            _def_acted = False
                            if (
                                (not _wing_on)
                                and _m_plan.get("cancel_same_pends")
                                and _dom_live_dir != 0
                            ):
                                _same_k_c = (
                                    "BUY_LIMIT" if _dom_live_dir == 1 else "SELL_LIMIT"
                                )
                                for _po_c in self.live_pendings:
                                    _ptk_c = int(_po_c.get("ticket", 0))
                                    if (
                                        _ptk_c in _bot_tix
                                        and _po_c.get("order_kind") == _same_k_c
                                    ):
                                        if self.send_ea_command(f"CANCEL|{_ptk_c}"):
                                            _def_acted = True
                                            self._last_defcon_cancel_ts = now_ts
                                            logger.info(
                                                f"🚨 [DEFCON {_defcon_now} | CANCEL_SAME_PENDS] Hátsó tartalék {_same_k_c} #{_ptk_c} visszavonva!"
                                            )
                            _ev_win_min = 1.50 if _wing_on else 0.50
                            _ev_loss_thr = -4.50 if _wing_on else -4.20
                            if (
                                ((not _wing_on) or _evac_allowed_wing)
                                and _defcon_now == 3
                                and int(_m_plan.get("evacuate_bad_side", 0)) != 0
                                and (
                                    now_ts - getattr(self, "_last_defcon3_evac_ts", 0.0)
                                    >= 45.0
                                )
                                and max(buy_pl_now, sell_pl_now) >= _ev_win_min
                            ):
                                _bad_s_str = (
                                    "BUY"
                                    if int(_m_plan["evacuate_bad_side"]) == 1
                                    else "SELL"
                                )
                                _bot_open_s = getattr(
                                    self, "_bot_opened_tickets", set()
                                )
                                _evac_cands = [
                                    p
                                    for p in self.live_positions
                                    if p["type"] == _bad_s_str
                                    and (_wing_on or int(p["ticket"]) in _bot_open_s)
                                    and (
                                        (not _wing_on)
                                        or (
                                            now_ts
                                            - float(
                                                _pos_seen_ev.get(
                                                    int(p["ticket"]), now_ts
                                                )
                                            )
                                        )
                                        >= 180.0
                                    )
                                    and now_ts
                                    - self.closed_tickets_cooldown.get(
                                        int(p["ticket"]), 0.0
                                    )
                                    >= 15.0
                                ]
                                if _evac_cands:
                                    _worst_ev = min(
                                        _evac_cands,
                                        key=lambda p: float(p.get("pnl_usd", 0.0)),
                                    )
                                    _etk = int(_worst_ev["ticket"])
                                    _elot_m = max(
                                        1.0, float(_worst_ev.get("lot", 0.01)) / 0.01
                                    )
                                    _epnl_n = (
                                        float(_worst_ev.get("pnl_usd", 0.0)) / _elot_m
                                    )
                                    if _epnl_n <= _ev_loss_thr and self.send_ea_command(
                                        f"CLOSE_POS|{_etk}"
                                    ):
                                        self.closed_tickets_cooldown[_etk] = now_ts
                                        self._last_defcon3_evac_ts = now_ts
                                        _def_acted = True
                                        logger.info(
                                            f"🛡️ [DEFCON 3 EVAKUÁCIÓ] Vesztő {_bad_s_str} #{_etk} (${float(_worst_ev.get('pnl_usd', 0.0)):+.2f}) lezárva — másik szárny átveszi!"
                                        )
                                        self._try_counterattack_on_abandon(
                                            _bad_s_str,
                                            float(_worst_ev.get("pnl_usd", 0.0)),
                                            bid,
                                            ask,
                                            now_ts,
                                            reason="DEFCON3_EVAC",
                                        )
                            if _def_acted:
                                self._last_defcon_action_ts = now_ts
                                if _m_plan.get("cancel_same_pends"):
                                    self._last_counter_trap_ts = now_ts

                        _dom_win_p = max(buy_pl_now, sell_pl_now)
                        _dom_net_p = buy_pl_now + sell_pl_now
                        _chop_gate = (
                            _rs_live >= 0.22
                            and (
                                _dom_win_p >= 0.90
                                or _dom_net_p <= -0.75
                                or abs(float(_duel_dec.get("box_pos", 0.0))) >= 0.65
                            )
                        ) or (
                            _dom_win_p >= 1.35
                            or _dom_net_p <= -1.50
                            or abs(float(_duel_dec.get("box_pos", 0.0))) >= 0.72
                        )
                        _allow_two_sided = (
                            (len(self.live_positions) > 0)
                            and (now_ts - _last_ctr_ts >= 10.0)
                            and len(self.live_pendings) < 10
                            and _d_act not in ("ABANDON_EARLY", "HARVEST_BASKET")
                            and (
                                _defcon_now >= 2
                                or len(self.live_positions) >= 2
                                or _chop_gate
                            )
                        )
                        if (not _wing_on) and _allow_two_sided and _m_plan:
                            _placed_mcts = 0
                            _t_cands = list(_m_plan.get("counter_traps", [])) + (
                                []
                                if _m_plan.get("cancel_same_pends")
                                else list(_m_plan.get("same_traps", []))
                            )
                            if _m_plan.get("hedge_stop") is not None:
                                _t_cands.insert(0, _m_plan["hedge_stop"])
                            for _tkind, _tpx, _tlot in _t_cands:
                                if len(self.live_pendings) + _placed_mcts >= 10:
                                    break
                                if any(
                                    o.get("order_kind") == _tkind
                                    and abs(float(o.get("price", 0.0)) - float(_tpx))
                                    < 0.90 * _px_s
                                    for o in self.live_pendings
                                ):
                                    continue
                                if _tkind in (
                                    "SELL_LIMIT",
                                    "BUY_LIMIT",
                                    "SELL_STOP",
                                    "BUY_STOP",
                                ):
                                    _lot_s = round(max(_d_lot, float(_tlot)), 2)
                                    _px_r = round(float(_tpx), _dec_d)
                                    _maint_cmds.append(
                                        f"{_tkind}|{_px_r:.{_dec_d}f}|{_lot_s:.2f}"
                                    )
                                    if (
                                        _tkind in ("SELL_LIMIT", "SELL_STOP")
                                        and buys_n > sells_n
                                    ) or (
                                        _tkind in ("BUY_LIMIT", "BUY_STOP")
                                        and sells_n > buys_n
                                    ):
                                        _cs_side = (
                                            "BUY"
                                            if _tkind.startswith("BUY")
                                            else "SELL"
                                        )
                                        self._ctr_trap_specs = (
                                            getattr(self, "_ctr_trap_specs", [])
                                            + [(_cs_side, _px_r)]
                                        )[-12:]
                                    _placed_mcts += 1
                                    logger.info(
                                        f"♟️ [META➔MCTS {_m_plan.get('defcon_label', 'DEFCON_1')}] Playbook={_m_pb.get('playbook', '?')} | {_tkind} ({_lot_s:.2f} lot) @ {_px_r:.{_dec_d}f} "
                                        f"(Sens={_m_plan.get('sens_dist_atr', 1.0):.2f}xATR | CVaR95=${_m_plan.get('cvar95', 0.0):.2f})"
                                    )
                            if _placed_mcts > 0:
                                self._last_counter_trap_ts = now_ts
                                bait_notes = (
                                    bait_notes
                                    + f"+MCTS_{_m_pb.get('playbook', 'PB')}_D{_defcon_now}"
                                ).strip("+")
                        if not _wing_on:
                            bait_cmds = _maint_cmds
                    else:
                        bait_cmds, bait_notes = self.as_bait.evaluate_tick(
                            bid=bid,
                            ask=ask,
                            now_ts=now_ts,
                            live_positions=self.live_positions,
                            live_pendings=self.live_pendings,
                            total_pl=self.total_pos_profit,
                            local_bias=c_bias,
                            has_ssl_sweep=self.last_has_ssl,
                            has_bsl_sweep=self.last_has_bsl,
                            rtt_vel_mult=float(
                                self.optuna_safety.get("rtt_vel_mult", 1.6)
                            ),
                            opp_skew_mult=float(
                                self.optuna_safety.get("opp_skew_mult", 1.65)
                            ),
                            buy_pl=buy_pl_now,
                            sell_pl=sell_pl_now,
                            realized_bank=self.realized_grid_bank,
                            pending_only=is_po_mode,
                            min_safe_dist_override=float(
                                self.copilot_cfg.pend_dist_min
                            ),
                        )
                max_pos_cap = min(
                    max(2, int(self.copilot_cfg.max_pos)),
                    int(getattr(self, "_auto_max_pos", 10)),
                )
                _meta_both_chop = False
                if (not self._is_btc_fa_lgbm_mcts_active()) and getattr(
                    self.copilot_cfg, "meta_veto_enabled", False
                ):
                    try:
                        from qwen_meta_controller import QwenMetaController as _QMC_B

                        _bp = _QMC_B.read_shared_policy(self.symbol, max_age_sec=60.0)
                        _meta_both_chop = bool(
                            _bp and str(_bp.get("dir", "")).upper() == "BOTH"
                        )
                    except Exception:
                        _meta_both_chop = False
                _chop_cap = max(2, max_pos_cap - 2) if _meta_both_chop else max_pos_cap
                veto_c = bool(self.mcts_decision.get("veto_counter", False))
                mtf_b = self.mtf_drift.get("bias", "NEUTRAL")
                _bait_sent = []
                _bait_blocked = []
                for bc in bait_cmds:
                    parts_bc = bc.split("|")
                    op_bc = parts_bc[0]
                    _is_btc_chain_cmd = str(bait_notes).startswith("BTC_FA_LGBM_MCTS")
                    _is_wing_cmd = _is_btc_chain_cmd or str(bait_notes).startswith(
                        "WINGMAN_"
                    )
                    _is_duel_cmd = _is_btc_chain_cmd or str(bait_notes).startswith(
                        ("DUEL_", "WINGMAN_")
                    )
                    _is_pursuit_cmd = "PURSUIT" in str(bait_notes)
                    if (
                        (not _is_btc_chain_cmd)
                        and (
                            getattr(self, "_hmm_block_new", False)
                            or (
                                not getattr(self, "_gym_allow_new", True)
                                and (not _is_duel_cmd)
                                and self.open_positions_count > 0
                            )
                        )
                        and op_bc
                        in (
                            "MARKET_BUY",
                            "MARKET_SELL",
                            "FIREGRID",
                            "BUY_LIMIT",
                            "SELL_LIMIT",
                            "BUY_STOP",
                            "SELL_STOP",
                        )
                    ):
                        _blk_r = (
                            f"HMM:{getattr(self, '_hmm_block_reason', '')}"
                            if getattr(self, "_hmm_block_new", False)
                            else f"GYM_ALLOW_NEW_FALSE({self._current_rl_state.get('arm_name', '?')})"
                        )
                        _bait_blocked.append((bc, _blk_r))
                        self._log_decision_block(_blk_r, bc, now_ts)
                        continue
                    if self.copilot_cfg.entry_mode == "pending_only" and (
                        op_bc in ("MARKET_BUY", "MARKET_SELL")
                        or (op_bc == "CANCEL" and not _is_btc_chain_cmd)
                    ):
                        _bait_blocked.append((bc, "PENDING_ONLY"))
                        continue
                    if op_bc in ("MARKET_BUY", "MARKET_SELL"):
                        i_side = "BUY" if op_bc == "MARKET_BUY" else "SELL"
                        ref_p = ask if i_side == "BUY" else bid
                        if _is_duel_cmd:
                            min_sg = (
                                5.0
                                if self.as_bait.is_btc
                                else (0.00010 if self.as_bait.is_eur else 0.15)
                            )
                        else:
                            min_sg = (
                                15.0
                                if self.as_bait.is_btc
                                else (0.00025 if self.as_bait.is_eur else 0.85)
                            )
                        if any(
                            abs(ref_p - float(p["price"])) < min_sg
                            for p in self.live_positions
                            if p["type"] == i_side
                        ):
                            _bait_blocked.append((bc, f"MIN_SAME_GAP({min_sg:.2f})"))
                            continue
                    if (
                        veto_c
                        and mtf_b in ("BULLISH", "BEARISH")
                        and (not _is_duel_cmd)
                    ):
                        cmd_side = None
                        if op_bc == "MARKET_BUY" or op_bc.startswith("BUY_"):
                            cmd_side = "BUY"
                        elif op_bc == "MARKET_SELL" or op_bc.startswith("SELL_"):
                            cmd_side = "SELL"
                        elif op_bc == "FIREGRID" and len(parts_bc) >= 2:
                            cmd_side = parts_bc[1].upper()
                        _n_b_mv = sum(
                            1 for p in self.live_positions if p["type"] == "BUY"
                        )
                        _n_s_mv = len(self.live_positions) - _n_b_mv
                        _hedge_exempt_mv = (
                            cmd_side == "SELL"
                            and (
                                (_n_s_mv == 0 and _n_b_mv >= 2)
                                or (_n_b_mv - _n_s_mv >= 3)
                            )
                        ) or (
                            cmd_side == "BUY"
                            and (
                                (_n_b_mv == 0 and _n_s_mv >= 2)
                                or (_n_s_mv - _n_b_mv >= 3)
                            )
                        )
                        if not _hedge_exempt_mv and (
                            (mtf_b == "BEARISH" and cmd_side == "BUY")
                            or (mtf_b == "BULLISH" and cmd_side == "SELL")
                        ):
                            _bait_blocked.append((bc, f"MCTS_COUNTER_VETO({mtf_b})"))
                            self._log_decision_block(f"MCTS_VETO_{mtf_b}", bc, now_ts)
                            continue
                    if (
                        not _is_wing_cmd
                        and not (
                            _is_pursuit_cmd
                            and self.open_positions_count < min(10, max_pos_cap)
                        )
                        and op_bc in ("MARKET_BUY", "MARKET_SELL")
                        and self.open_positions_count >= _chop_cap
                    ):
                        _n_b_cc = sum(
                            1 for p in self.live_positions if p["type"] == "BUY"
                        )
                        _n_s_cc = len(self.live_positions) - _n_b_cc
                        _is_rebal_cc = (
                            (op_bc == "MARKET_BUY" and (_n_s_cc - _n_b_cc >= 2))
                            or (op_bc == "MARKET_SELL" and (_n_b_cc - _n_s_cc >= 2))
                        ) and (self.open_positions_count < max_pos_cap + 2)
                        if not _is_rebal_cc:
                            _bait_blocked.append((bc, f"CHOP_CAP({_chop_cap})"))
                            continue
                    _pend_cap_eff = (
                        max(_chop_cap, min(10, max_pos_cap))
                        if _is_pursuit_cmd
                        else (
                            _chop_cap
                            if op_bc in ("BUY_LIMIT", "SELL_LIMIT", "FIREGRID")
                            else max_pos_cap
                        )
                    )
                    _pend_tot_cap = (
                        (max_pos_cap + 10)
                        if _is_pursuit_cmd
                        else max(10, max_pos_cap + 6)
                    )
                    if (
                        not _is_wing_cmd
                        and op_bc
                        in (
                            "BUY_LIMIT",
                            "SELL_LIMIT",
                            "BUY_STOP",
                            "SELL_STOP",
                            "FIREGRID",
                        )
                        and (
                            self.open_positions_count >= _pend_cap_eff
                            or (
                                self.open_positions_count + self.pending_orders_count
                                >= _pend_tot_cap
                            )
                        )
                    ):
                        _bait_blocked.append((bc, f"PEND_CAP({_pend_cap_eff})"))
                        continue
                    if self.send_ea_command(bc):
                        _bait_sent.append(bc)
                if _bait_sent or _bait_blocked:
                    self._log_decision_event(
                        "bait_eval",
                        {
                            "notes": bait_notes,
                            "sent": _bait_sent,
                            "blocked": [{"cmd": c, "why": w} for c, w in _bait_blocked],
                            "arm": self._current_rl_state.get("arm_name", "?"),
                            "mcts": self.mcts_decision.get("best_action", "?"),
                        },
                        now_ts,
                    )

                # Tickszintű egyedi TP/SL + Azonnali Rossz-Irányú / Algo-Spike Beáldozás + RL Büntetés + Hard Safety Shield
                ind_tp_tick = (
                    self.copilot_cfg.tp_per_001
                    if self.copilot_cfg.tp_per_001 > 0
                    else 999999.0
                )
                ind_sl_tick = (
                    -abs(self.copilot_cfg.sl_per_001)
                    if self.copilot_cfg.sl_per_001 > 0
                    else -999999.0
                )
                wrong_cut = -abs(
                    float(self.optuna_safety.get("wrong_dir_cut_usd", 0.45))
                )
                hard_cut = -abs(
                    float(self.optuna_safety.get("hard_max_loss_usd", 1.80))
                )
                # Kis számla ($100) vs nagy számla ($20k) dinamikus kockázati skálázás (zajvédelem!)
                is_micro_acc = 0 < self.account_equity <= 300.0
                if is_micro_acc:
                    wrong_cut = max(wrong_cut, -0.80)
                    hard_cut = max(hard_cut, -2.00)
                else:
                    # $20k számlán instrumentum/ATR-kalibrált zajvédett vágók (BTC vs XAU)
                    wrong_cut = min(wrong_cut, -18.0 if self.as_bait.is_btc else -12.0)
                    hard_cut = min(hard_cut, -35.0 if self.as_bait.is_btc else -22.0)
                c_bias_tick, c_conf_tick = self._get_directional_consensus()
                conf_bull = c_bias_tick == "BULLISH" and c_conf_tick >= 0.55
                conf_bear = c_bias_tick == "BEARISH" and c_conf_tick >= 0.55
                cur_v_t, _, _ = self.as_bait.compute_micro_kinematics()
                spike_v_cut = (
                    95.0
                    if self.as_bait.is_btc
                    else (0.00045 if self.as_bait.is_eur else 1.25)
                )
                spike_pnl_cut = (
                    -0.65 if is_micro_acc else (-15.0 if self.as_bait.is_btc else -8.50)
                )

                cur_live_tks = {p["ticket"] for p in self.live_positions}
                if not hasattr(self, "ticket_peak_pnl"):
                    self.ticket_peak_pnl = {}
                for old_tk in list(self.pos_first_seen.keys()):
                    if old_tk not in cur_live_tks:
                        self.pos_first_seen.pop(old_tk, None)
                for _p_fs in self.live_positions:
                    self.pos_first_seen.setdefault(int(_p_fs["ticket"]), now_ts)
                for old_tk in list(self.ticket_peak_pnl.keys()):
                    if old_tk not in cur_live_tks:
                        self.ticket_peak_pnl.pop(old_tk, None)
                for p in (
                    [] if self._is_btc_fa_lgbm_mcts_active() else self.live_positions
                ):
                    _ptk = p["ticket"]
                    _ppnl = float(p["pnl_usd"])
                    self.ticket_peak_pnl[_ptk] = max(
                        self.ticket_peak_pnl.get(_ptk, _ppnl), _ppnl
                    )

                has_both_sides = any(
                    x["type"] == "BUY" for x in self.live_positions
                ) and any(x["type"] == "SELL" for x in self.live_positions)
                hedge_protected = has_both_sides and self.total_pos_profit > (
                    -2.50 if is_micro_acc else (-85.0 if self.as_bait.is_btc else -35.0)
                )

                for p in (
                    [] if self._is_btc_fa_lgbm_mcts_active() else self.live_positions
                ):
                    tk = p["ticket"]
                    ptype = p["type"]
                    pnl_u = p["pnl_usd"]
                    first_ts = self.pos_first_seen.setdefault(tk, now_ts)
                    age_sec = now_ts - first_ts
                    if now_ts - self.closed_tickets_cooldown.get(tk, 0.0) < 6.0:
                        continue
                    last_wcut_ts = getattr(self, "_last_wrong_cut_ts", 0.0)
                    _n_buys_chk = sum(
                        1 for x in self.live_positions if x["type"] == "BUY"
                    )
                    _n_sells_chk = len(self.live_positions) - _n_buys_chk
                    _one_side_runaway = (
                        ptype == "SELL"
                        and _n_buys_chk == 0
                        and _n_sells_chk >= 3
                        and self.total_pos_profit <= -10.0
                    ) or (
                        ptype == "BUY"
                        and _n_sells_chk == 0
                        and _n_buys_chk >= 3
                        and self.total_pos_profit <= -10.0
                    )
                    _soft_bull = (
                        c_bias_tick == "BULLISH"
                        or self.mtf_drift.get("bias") == "BULLISH"
                    )
                    _soft_bear = (
                        c_bias_tick == "BEARISH"
                        or self.mtf_drift.get("bias") == "BEARISH"
                    )
                    is_wrong_dir = (
                        not hedge_protected
                        and (is_micro_acc or self.total_pos_profit <= -18.0)
                        and age_sec >= 60.0
                        and (now_ts - last_wcut_ts >= 45.0)
                        and (
                            (
                                ptype == "SELL"
                                and (conf_bull or (_one_side_runaway and _soft_bull))
                                and pnl_u <= wrong_cut
                            )
                            or (
                                ptype == "BUY"
                                and (conf_bear or (_one_side_runaway and _soft_bear))
                                and pnl_u <= wrong_cut
                            )
                        )
                    )
                    is_spike_hit = (
                        not hedge_protected
                        and age_sec >= 45.0
                        and (now_ts - last_wcut_ts >= 15.0)
                        and (
                            (
                                ptype == "BUY"
                                and cur_v_t <= -spike_v_cut
                                and pnl_u <= spike_pnl_cut
                            )
                            or (
                                ptype == "SELL"
                                and cur_v_t >= spike_v_cut
                                and pnl_u <= spike_pnl_cut
                            )
                        )
                    )
                    is_aligned_dir = (ptype == "BUY" and conf_bull) or (
                        ptype == "SELL" and conf_bear
                    )
                    last_td_ts = getattr(self, "_last_time_decay_ts", 0.0)
                    td_min_loss = -1.20 if is_micro_acc else -3.00
                    td_max_loss = -0.35 if is_micro_acc else -0.80
                    is_time_decay = (
                        not hedge_protected
                        and not is_aligned_dir
                        and self.open_positions_count < 10
                        and (now_ts - last_td_ts >= 120.0)
                        and (
                            (age_sec >= 1800.0 and td_min_loss <= pnl_u <= td_max_loss)
                            or (age_sec >= 2400.0 and td_min_loss <= pnl_u <= 0.05)
                        )
                    )
                    is_hard_cut = (pnl_u <= hard_cut) and (
                        is_micro_acc or self.total_pos_profit <= -25.0
                    )
                    is_bot_tk = tk in getattr(self, "_bot_opened_tickets", set())
                    _btc_mode_sh = bool(
                        getattr(self.copilot_cfg, "use_btc_model", False)
                    )
                    _manual_shield = (
                        self._is_duelist_sole_ctrl()
                        or (self.strategy_mode == "as_bait" and _btc_mode_sh)
                    ) and (not is_bot_tk)
                    is_duelist_abandon = bool(
                        (not _manual_shield)
                        and bool(
                            getattr(self.copilot_cfg, "abandon_early_enabled", True)
                        )
                        and _duel_dec is not None
                        and _duel_dec.get("fresh", False)
                        and _duel_dec.get("action") == "ABANDON_EARLY"
                        and _duel_dec.get("worst_ticket") == tk
                        and float(_duel_dec.get("worst_pnl_norm", 0.0)) <= -0.60
                    )
                    is_ind_exit = pnl_u >= ind_tp_tick or pnl_u <= ind_sl_tick
                    if (
                        not _manual_shield
                        and (
                            is_wrong_dir
                            or is_spike_hit
                            or is_time_decay
                            or is_hard_cut
                            or is_ind_exit
                        )
                    ) or is_duelist_abandon:
                        if is_duelist_abandon:
                            logger.info(
                                f"✂️ [DUELIST ABANDON_EARLY] #{tk} {ptype} korai taktikai feladás "
                                f"(PnL=${pnl_u:.2f}, Edge={_duel_dec.get('edge_signed', 0.0):+.2f})"
                            )
                        self.send_ea_command(f"CLOSE_POS|{tk}")
                        self.closed_tickets_cooldown[tk] = now_ts
                        self.realized_grid_bank = round(
                            max(0.0, self.realized_grid_bank + pnl_u), 2
                        )
                        if is_wrong_dir or is_spike_hit:
                            self._last_wrong_cut_ts = now_ts
                            pen = min(
                                28.0, abs(pnl_u) * 3.2 + 0.75 * (abs(pnl_u) ** 1.4)
                            )
                            self._pending_extra_reward -= pen
                            self.wrong_dir_penalty_total += pen
                            self.wrong_dir_closed_count += 1
                            tag = (
                                "ROSSZ IRÁNY BEÁLDOZVA"
                                if is_wrong_dir
                                else "ALGO-SPIKE BEÁLDOZVA"
                            )
                            logger.info(
                                f"⚡ [{tag}] {ptype} #{tk} (${pnl_u:+.2f}) zárva | RL büntetés: -{pen:.2f}"
                            )
                            self._log_decision_event(
                                "close",
                                {
                                    "reason": tag,
                                    "tk": tk,
                                    "side": ptype,
                                    "pnl_usd": round(pnl_u, 2),
                                },
                                now_ts,
                            )
                        elif is_time_decay:
                            self._last_time_decay_ts = now_ts
                            pen = min(
                                28.0,
                                abs(min(0.0, pnl_u)) * 3.2
                                + 0.75 * (abs(min(0.0, pnl_u)) ** 1.4)
                                + 0.5,
                            )
                            self._pending_extra_reward -= pen
                            self.wrong_dir_penalty_total += pen
                            self.stale_cuts_count += 1
                            logger.info(
                                f"⏳ [IDŐ-VÁGÁS {age_sec:.0f}s] {ptype} #{tk} (${pnl_u:+.2f}) zárva — nem lustálkodhat!"
                            )
                            self._log_decision_event(
                                "close",
                                {
                                    "reason": "TIME_DECAY",
                                    "tk": tk,
                                    "side": ptype,
                                    "pnl_usd": round(pnl_u, 2),
                                    "age_s": round(age_sec, 0),
                                },
                                now_ts,
                            )
                        elif is_hard_cut or (is_duelist_abandon and pnl_u < 0):
                            pen = min(
                                28.0, abs(pnl_u) * 3.2 + 0.75 * (abs(pnl_u) ** 1.4)
                            )
                            self._pending_extra_reward -= pen
                            self.wrong_dir_penalty_total += pen
                            self.safety_cuts_count += 1
                            _ctag = (
                                "DUELIST_ABANDON"
                                if is_duelist_abandon
                                else "SAFETY SHIELD"
                            )
                            logger.info(
                                f"🛡️ [{_ctag}] {ptype} #{tk} (${pnl_u:+.2f}) zárva | RL büntetés: -{pen:.2f}"
                            )
                            if (
                                is_duelist_abandon
                                and self.open_positions_count <= 1
                                and getattr(self, "tactical_duelist", None) is not None
                            ):
                                self.tactical_duelist.on_round_closed(
                                    realized_pnl_usd=pnl_u,
                                    peak_pnl_usd=max(0.0, pnl_u),
                                    source="ABANDON_EARLY",
                                    now_ts=now_ts,
                                    rl_enabled=bool(
                                        getattr(self.copilot_cfg, "rl_enabled", True)
                                    ),
                                )
                            self._log_decision_event(
                                "close",
                                {
                                    "reason": _ctag,
                                    "tk": tk,
                                    "side": ptype,
                                    "pnl_usd": round(pnl_u, 2),
                                },
                                now_ts,
                            )
                        else:
                            if pnl_u > 0:
                                self._pending_extra_reward += min(
                                    25.0, pnl_u * 3.5 + 1.0 * (pnl_u**1.65)
                                )
                                self._arm_post_close_pending_shield(ptype, now_ts)
                            elif pnl_u < 0:
                                _ap = abs(pnl_u)
                                self._pending_extra_reward -= min(
                                    28.0, _ap * 3.2 + 0.75 * (_ap**1.4)
                                )
                            logger.info(
                                f"💰 [TICK TP/SL] {ptype} #{tk} @ {p['price']:.2f} zárva: ${pnl_u:+.2f} | Bank: ${self.realized_grid_bank:.2f}"
                            )
                            self._log_decision_event(
                                "close",
                                {
                                    "reason": "TICK_TP_SL",
                                    "tk": tk,
                                    "side": ptype,
                                    "pnl_usd": round(pnl_u, 2),
                                },
                                now_ts,
                            )
                        if (
                            is_wrong_dir
                            or is_spike_hit
                            or is_time_decay
                            or is_hard_cut
                            or is_duelist_abandon
                        ) and pnl_u < -0.50:
                            _ca_r = (
                                "ABANDON_EARLY"
                                if is_duelist_abandon
                                else (
                                    "WRONG_DIR"
                                    if is_wrong_dir
                                    else (
                                        "ALGO_SPIKE"
                                        if is_spike_hit
                                        else (
                                            "TIME_DECAY"
                                            if is_time_decay
                                            else "HARD_CUT"
                                        )
                                    )
                                )
                            )
                            self._try_counterattack_on_abandon(
                                ptype, pnl_u, bid, ask, now_ts, reason=_ca_r
                            )

                # BUNKER-KISZABADÍTÓ ÉS KÜZDŐTÉR-DARÁLÓ (Arena Grinder):
                # Ha >= 3 pozíció van nyitva és van elhúzott vesztő (>= 90s vagy <= -$2.00),
                # a mikro-nyerőket azonnal elmentjük a bankba (4s cooldown), majd akár részleges vesztővel is
                # apránként ledaráljuk és leszűkítjük a széthúzott küzdőteret!
                if self.open_positions_count >= 3 and not self._is_duelist_sole_ctrl():
                    trapped_old = [
                        p
                        for p in self.live_positions
                        if (
                            (
                                float(p["pnl_usd"]) <= -0.35
                                and (
                                    now_ts
                                    - self.pos_first_seen.get(p["ticket"], now_ts)
                                    >= 90.0
                                )
                            )
                            or float(p["pnl_usd"]) <= -2.00
                        )
                        and (
                            now_ts - self.closed_tickets_cooldown.get(p["ticket"], 0.0)
                            >= 6.0
                        )
                    ]
                    if trapped_old:
                        # Lot-arányos minimum profit-mentés: csak az utolsó fedező lábat (<=1 db) védjük, a többlet nyerőt bankoljuk!
                        # Csak valódi kifutott vagy visszafordult nyerőt zárunk (SOHA ne csapjuk le friss trendirányú pozíció elejét!):
                        min_lock_base = 0.45 if self.as_bait.is_btc else 0.55
                        last_bl_ts = getattr(self, "_last_bunker_lock_ts", 0.0)
                        _cb_g, _ = self._get_directional_consensus()
                        _mtf_g = self.mtf_drift.get("bias", "NEUTRAL")
                        _mtf_sg = float(self.mtf_drift.get("strength", 0.0))
                        _n_b_g = sum(
                            1 for x in self.live_positions if x["type"] == "BUY"
                        )
                        _n_s_g = len(self.live_positions) - _n_b_g
                        _b_pl_g = sum(
                            float(x["pnl_usd"])
                            for x in self.live_positions
                            if x["type"] == "BUY"
                        )
                        _s_pl_g = sum(
                            float(x["pnl_usd"])
                            for x in self.live_positions
                            if x["type"] == "SELL"
                        )
                        _bull_g = (_cb_g == "BULLISH") or (
                            _mtf_g == "BULLISH" and _mtf_sg >= 0.45
                        )
                        _bear_g = (_cb_g == "BEARISH") or (
                            _mtf_g == "BEARISH" and _mtf_sg >= 0.45
                        )
                        fresh_wins = []
                        for p in (
                            []
                            if self._is_btc_fa_lgbm_mcts_active()
                            else self.live_positions
                        ):
                            _tk_w = p["ticket"]
                            _pnl_w = float(p["pnl_usd"])
                            _lot_sc = max(
                                1.0, float(p.get("lot", self.lot_size)) / 0.01
                            )
                            _pk_w = float(self.ticket_peak_pnl.get(_tk_w, _pnl_w))
                            _aligned_w = (p["type"] == "BUY" and _bull_g) or (
                                p["type"] == "SELL" and _bear_g
                            )
                            if (
                                now_ts - self.closed_tickets_cooldown.get(_tk_w, 0.0)
                            ) < 4.0:
                                continue
                            if (
                                p["type"] == "BUY" and _s_pl_g <= -1.0 and _n_b_g <= 1
                            ) or (
                                p["type"] == "SELL" and _b_pl_g <= -1.0 and _n_s_g <= 1
                            ):
                                continue
                            if _pnl_w < 0.25 * _lot_sc:
                                continue
                            if _aligned_w:
                                # Trendirányú pozíciót hagyjuk futni! Csak ha már elérte >=1.15$-t és 30%-ot visszahúzódott, vagy >=2.20$ nyerőnél zárjuk!
                                _trailed_back = (_pk_w >= 1.15 * _lot_sc) and (
                                    _pnl_w <= _pk_w * 0.70
                                )
                                if not (_trailed_back or _pnl_w >= 2.20 * _lot_sc):
                                    continue
                            else:
                                # Ellentrendű visszapattanás: min $0.55 ÉS csúcsról 28%-os visszafordulás ($0.75+ csúcs után)
                                _ct_trail = (_pk_w >= 0.75 * _lot_sc) and (
                                    _pnl_w <= _pk_w * 0.72
                                )
                                if not (
                                    _pnl_w >= min_lock_base * _lot_sc and _ct_trail
                                ):
                                    continue
                            fresh_wins.append(p)
                        if fresh_wins and (now_ts - last_bl_ts >= 1.2):
                            for best_w in sorted(
                                fresh_wins,
                                key=lambda x: float(x["pnl_usd"]),
                                reverse=True,
                            )[:2]:
                                btk = best_w["ticket"]
                                bpnl = float(best_w["pnl_usd"])
                                self.send_ea_command(f"CLOSE_POS|{btk}")
                                self.closed_tickets_cooldown[btk] = now_ts
                                self._last_bunker_lock_ts = now_ts
                                self.realized_grid_bank = round(
                                    max(0.0, self.realized_grid_bank + bpnl), 2
                                )
                                logger.info(
                                    f"🏦 [BUNKER BANK+] Nyerő {best_w['type']} #{btk} (+${bpnl:.2f}, peak=+${self.ticket_peak_pnl.get(btk, bpnl):.2f}) elmentve darálásra | Bank: ${self.realized_grid_bank:.2f}"
                                )
                        if hasattr(self, "tick_hmm"):
                            self.tick_hmm.sync_open_tickets(
                                [p["ticket"] for p in self.live_positions], now_ts
                            )
                        esc_ratio = 0.85 if self.open_positions_count >= 5 else 0.90
                        _mtf_b_gr = str(
                            getattr(self, "mtf_drift", {}).get("bias", "NEUTRAL")
                        )
                        _mtf_s_gr = float(
                            getattr(self, "mtf_drift", {}).get("strength", 0.0)
                        )
                        affordable_traps = [
                            p
                            for p in trapped_old
                            if (now_ts - self.pos_first_seen.get(p["ticket"], now_ts))
                            >= 90.0
                            and not (
                                _mtf_s_gr >= 0.25
                                and (
                                    (
                                        p["type"] == "BUY"
                                        and _mtf_b_gr == "BULLISH"
                                        and _s_pl_g < -1.5
                                    )
                                    or (
                                        p["type"] == "SELL"
                                        and _mtf_b_gr == "BEARISH"
                                        and _b_pl_g < -1.5
                                    )
                                )
                            )
                            and not (
                                p["type"] == "BUY"
                                and (
                                    _n_b_g <= 1
                                    or (_n_b_g < _n_s_g and _s_pl_g < _b_pl_g)
                                )
                            )
                            and not (
                                p["type"] == "SELL"
                                and (
                                    _n_s_g <= 1
                                    or (_n_s_g < _n_b_g and _b_pl_g < _s_pl_g)
                                )
                            )
                            and self.realized_grid_bank
                            >= abs(float(p["pnl_usd"])) * esc_ratio
                            and not (
                                hasattr(self, "tick_hmm")
                                and self.tick_hmm.is_close_blocked(p["ticket"], now_ts)
                            )
                        ]
                        if affordable_traps:
                            oldest_trap = min(
                                affordable_traps, key=lambda x: float(x["pnl_usd"])
                            )
                            epnl_abs = abs(float(oldest_trap["pnl_usd"]))
                            etk = oldest_trap["ticket"]
                            epnl = float(oldest_trap["pnl_usd"])
                            eage = now_ts - self.pos_first_seen.get(etk, now_ts)
                            self.send_ea_command(f"CLOSE_POS|{etk}")
                            if hasattr(self, "tick_hmm"):
                                self.tick_hmm.record_close_attempt(etk, now_ts)
                            self.closed_tickets_cooldown[etk] = now_ts
                            self.realized_grid_bank = round(
                                max(0.0, self.realized_grid_bank - epnl_abs), 2
                            )
                            logger.info(
                                f"🔨 [KÜZDŐTÉR DARÁLÓ] Elhúzott {oldest_trap['type']} #{etk} (${epnl:+.2f}, {eage:.0f}s) ledarálva! Maradt Bank: ${self.realized_grid_bank:.2f}"
                            )
                            self._log_decision_event(
                                "close",
                                {
                                    "reason": "ARENA_GRINDER",
                                    "tk": etk,
                                    "side": oldest_trap["type"],
                                    "pnl_usd": round(epnl, 2),
                                    "age_s": round(eage, 0),
                                    "bank": self.realized_grid_bank,
                                },
                                now_ts,
                            )

                # DELTA-ZÁR DOBOZ-TÖRŐ (Páros Sáv-Szűkítés as_bait módban):
                last_dl_ts = getattr(self, "_last_deltalock_prune_ts", 0.0)
                if (
                    (not self._is_duelist_sole_ctrl())
                    and self.open_positions_count >= 4
                    and (now_ts - last_dl_ts >= 5.0)
                ):
                    if hasattr(self, "tick_hmm"):
                        self.tick_hmm.sync_open_tickets(
                            [p["ticket"] for p in self.live_positions], now_ts
                        )
                    _b_dl = [
                        p
                        for p in self.live_positions
                        if p["type"] == "BUY"
                        and (
                            now_ts - self.closed_tickets_cooldown.get(p["ticket"], 0.0)
                            >= 8.0
                        )
                        and not (
                            hasattr(self, "tick_hmm")
                            and self.tick_hmm.is_close_blocked(p["ticket"], now_ts)
                        )
                    ]
                    _s_dl = [
                        p
                        for p in self.live_positions
                        if p["type"] == "SELL"
                        and (
                            now_ts - self.closed_tickets_cooldown.get(p["ticket"], 0.0)
                            >= 8.0
                        )
                        and not (
                            hasattr(self, "tick_hmm")
                            and self.tick_hmm.is_close_blocked(p["ticket"], now_ts)
                        )
                    ]
                    if _b_dl and _s_dl:
                        _dl_min = max(0.05, float(self.copilot_cfg.pair_prune_min))
                        _cb_dl, _ = self._get_directional_consensus()
                        _all_w = sorted(
                            [
                                p
                                for p in (_b_dl + _s_dl)
                                if float(p["pnl_usd"])
                                >= (
                                    1.35
                                    if (
                                        (p["type"] == "BUY" and _cb_dl == "BULLISH")
                                        or (p["type"] == "SELL" and _cb_dl == "BEARISH")
                                    )
                                    else 0.75
                                )
                            ],
                            key=lambda x: float(x["pnl_usd"]),
                            reverse=True,
                        )
                        if _all_w:
                            _bw = _all_w[0]
                            _opp = _s_dl if _bw["type"] == "BUY" else _b_dl
                            _opp_l = [p for p in _opp if float(p["pnl_usd"]) <= -0.15]
                            if _opp_l:
                                _cands = [
                                    p
                                    for p in _opp_l
                                    if float(_bw["pnl_usd"]) + float(p["pnl_usd"])
                                    >= _dl_min
                                ]
                                if _cands:
                                    _bl = min(_cands, key=lambda x: float(x["pnl_usd"]))
                                    _net_dl = round(
                                        float(_bw["pnl_usd"]) + float(_bl["pnl_usd"]), 2
                                    )
                                    self.send_ea_command(f"CLOSE_POS|{_bw['ticket']}")
                                    self.send_ea_command(f"CLOSE_POS|{_bl['ticket']}")
                                    if hasattr(self, "tick_hmm"):
                                        self.tick_hmm.record_close_attempt(
                                            _bw["ticket"], now_ts
                                        )
                                        self.tick_hmm.record_close_attempt(
                                            _bl["ticket"], now_ts
                                        )
                                    self.closed_tickets_cooldown[_bw["ticket"]] = now_ts
                                    self.closed_tickets_cooldown[_bl["ticket"]] = now_ts
                                    self._last_deltalock_prune_ts = now_ts
                                    self.realized_grid_bank = round(
                                        self.realized_grid_bank + _net_dl, 2
                                    )
                                    logger.info(
                                        f"✂️ [DELTA-LOCK TÖRŐ] {_bw['type']}#{_bw['ticket']} (+${_bw['pnl_usd']:.2f}) + "
                                        f"{_bl['type']}#{_bl['ticket']} (${_bl['pnl_usd']:.2f}) = +${_net_dl:.2f} zárva! (2 hely felszabadult)"
                                    )
                                    self._log_decision_event(
                                        "close",
                                        {
                                            "reason": "DELTA_LOCK",
                                            "tks": [_bw["ticket"], _bl["ticket"]],
                                            "pnl_usd": _net_dl,
                                            "bank": self.realized_grid_bank,
                                        },
                                        now_ts,
                                    )
                                else:
                                    # 2-az-1-ben törés: ha 2 azonos irányú nyerő + 1 nagy szemközti vesztes >= +$0.10
                                    _same_w = [
                                        p for p in _all_w if p["type"] == _bw["type"]
                                    ]
                                    if len(_same_w) >= 2:
                                        _w1, _w2 = _same_w[0], _same_w[1]
                                        _sum_w2 = float(_w1["pnl_usd"]) + float(
                                            _w2["pnl_usd"]
                                        )
                                        _cands2 = [
                                            p
                                            for p in _opp_l
                                            if _sum_w2 + float(p["pnl_usd"])
                                            >= max(0.10, _dl_min)
                                        ]
                                        if _cands2:
                                            _bl2 = min(
                                                _cands2,
                                                key=lambda x: float(x["pnl_usd"]),
                                            )
                                            _net_dl2 = round(
                                                _sum_w2 + float(_bl2["pnl_usd"]), 2
                                            )
                                            for _tk_x in (
                                                _w1["ticket"],
                                                _w2["ticket"],
                                                _bl2["ticket"],
                                            ):
                                                self.send_ea_command(
                                                    f"CLOSE_POS|{_tk_x}"
                                                )
                                                self.closed_tickets_cooldown[_tk_x] = (
                                                    now_ts
                                                )
                                            self._last_deltalock_prune_ts = now_ts
                                            self.realized_grid_bank = round(
                                                self.realized_grid_bank + _net_dl2, 2
                                            )
                                            logger.info(
                                                f"✂️ [DELTA-LOCK TÖRŐ 2v1] 2x{_w1['type']} (+${_sum_w2:.2f}) + "
                                                f"{_bl2['type']}#{_bl2['ticket']} (${_bl2['pnl_usd']:.2f}) = +${_net_dl2:.2f} zárva! (3 hely felszabadult)"
                                            )

        _eff_analysis_int = (
            max(2.0, float(self.analysis_interval_sec))
            if self._is_btc_fa_lgbm_mcts_active()
            else float(self.analysis_interval_sec)
        )
        if now_ts - self.last_analysis_time >= _eff_analysis_int:
            self.last_analysis_time = now_ts
            self.evaluate_market_and_signals()
        self._write_telemetry(now_ts)

    def evaluate_market_and_signals(self):
        if self.active_position is not None:
            return

        now_ts = time.time()
        spd = max(0.5, float(self.copilot_cfg.speed_mult) * 2.0)
        if now_ts - self.last_signal_time < max(0.25, 15.0 / spd):
            return

        if len(self.bars) < 30:
            return

        # 1. Makro horgonyok frissítése 5 percenként
        if now_ts - self.last_macro_time >= 300 or not self.macro_anchors:
            all_bars = list(self.bars)
            if self.current_bar:
                all_bars.append(self.current_bar)
            df_full = pd.DataFrame(all_bars)
            self.macro_anchors = SMCEngine.scan_macro_anchors(
                df_full, curr_p=self.last_bid, lookback_mode="auto"
            )
            self.last_macro_time = now_ts

        all_bars = list(self.bars[-300:])
        if self.current_bar:
            all_bars.append(self.current_bar)
        df = pd.DataFrame(all_bars)

        high_low = df["high"] - df["low"]
        local_atr = float(high_low.tail(14).mean()) if len(high_low) >= 14 else 1.0
        if local_atr <= 0:
            local_atr = 1.0
        buffer_pts = round(0.20 * local_atr, 2)

        # Aktív mikroszintű elemzés (normal detail level a megfelelő gyakoriságért)
        smc_res = SMCEngine.analyze_micro(
            df, window_bars=min(len(df), 140), swing_len=3, detail_level="normal"
        )

        # ── Söprögetés / Zaj és Csapda védelem (Chop Filter) ──
        # Ha egymás után 2 SL történt, 3 perces türelmi idő a ping-pong csapdák elkerülésére
        if self.consecutive_losses >= 2:
            elapsed_loss = time.time() - self.last_loss_time
            if elapsed_loss < 180:
                return

        curr_p = self.last_bid
        unicorns = smc_res.get("unicorns", [])
        sweeps = smc_res.get("sweeps", [])
        obs = smc_res.get("order_blocks", [])
        fvgs = smc_res.get("fair_value_gaps", [])

        ceilings = self.macro_anchors.get("ceilings", [])
        floors = self.macro_anchors.get("floors", [])
        nearest_ceiling = ceilings[0]["level"] if ceilings else 0.0
        nearest_floor = floors[0]["level"] if floors else 0.0

        # === PRE-FLIGHT SMC & ALGO-STRESSZ ANALÍZIS (Irány, S/R, Sweep Zóna, Tőke) ===
        local_bias = smc_res.get("local_bias", "NEUTRAL")
        l_high = float(smc_res.get("local_high", curr_p))
        l_low = float(smc_res.get("local_low", curr_p))
        eq_lvl = (l_high + l_low) / 2.0

        in_sweep_zone = False
        sweep_desc = "Nincs közvetlen sweep"
        if sweeps:
            last_sw = sweeps[-1]
            sw_lvl = float(last_sw.get("level", 0.0))
            sw_type = last_sw.get("type", "")
            if sw_lvl > 0 and abs(curr_p - sw_lvl) <= max(
                2.0 * local_atr, 0.002 * curr_p
            ):
                in_sweep_zone = True
                sweep_desc = f"{sw_type} @ {sw_lvl:.2f}"
        if (
            not in_sweep_zone
            and nearest_ceiling > 0
            and abs(nearest_ceiling - curr_p) <= 1.5 * local_atr
        ):
            in_sweep_zone = True
            sweep_desc = f"BSL Mennyezet közelében ({nearest_ceiling:.2f})"
        elif (
            not in_sweep_zone
            and nearest_floor > 0
            and abs(curr_p - nearest_floor) <= 1.5 * local_atr
        ):
            in_sweep_zone = True
            sweep_desc = f"SSL Padló közelében ({nearest_floor:.2f})"

        # Domináns irány meghatározása: Sweep fordulat CSAK valós árfolyam-visszafordulás mellett (nem vakszerű breakout-szembeforgás!)
        try:
            _cur_v_dom, _, _ = self.as_bait.compute_micro_kinematics()
        except Exception:
            _cur_v_dom = 0.0
        _rej_thr_dom = 2.0 if self.as_bait.is_btc else 0.08
        if (
            sweeps
            and in_sweep_zone
            and "SSL" in sweeps[-1].get("type", "")
            and _cur_v_dom >= _rej_thr_dom
        ):
            dominant_dir = "BUY"
        elif (
            sweeps
            and in_sweep_zone
            and "BSL" in sweeps[-1].get("type", "")
            and _cur_v_dom <= -_rej_thr_dom
        ):
            dominant_dir = "SELL"
        elif local_bias == "BULLISH":
            dominant_dir = "BUY"
        elif local_bias == "BEARISH":
            dominant_dir = "SELL"
        else:
            dominant_dir = "SELL" if curr_p > eq_lvl else "BUY"

        if self.strategy_mode in ("grid55", "lgbm_tcn", "as_bait"):
            self.last_smc_bias = local_bias
            self.last_polars_pred = smc_res.get("polars_prediction", {}) or {}
            self.last_state_pred = smc_res.get("state_prediction", {})
            # SMC Doboz & Zóna kontextus a két-rezsimű (BOX_SCALP / RALLY_SURF) Duelist számára
            _nb_ctx, _nbr_ctx = 0.0, 0.0
            _thr_ctx = max(0.8, 1.25 * local_atr)
            for _z_k in ("fair_value_gaps", "order_blocks", "swap_zones"):
                for _zz in smc_res.get(_z_k) or []:
                    _zt = str(_zz.get("type", "")).upper()
                    _tp_z = float(_zz.get("top", 0.0))
                    _bt_z = float(_zz.get("bottom", 0.0))
                    if _tp_z > 0 and _bt_z > 0:
                        _dz = (
                            0.0
                            if _bt_z <= curr_p <= _tp_z
                            else min(abs(curr_p - _tp_z), abs(curr_p - _bt_z))
                        )
                        if _dz <= _thr_ctx:
                            if "BULL" in _zt:
                                _nb_ctx = max(_nb_ctx, 1.0 - _dz / _thr_ctx)
                            elif "BEAR" in _zt:
                                _nbr_ctx = max(_nbr_ctx, 1.0 - _dz / _thr_ctx)
            _sw_dir_ctx = 0.0
            if sweeps:
                _lsw = sweeps[-1]
                _swp = float(_lsw.get("swept_price", _lsw.get("level", 0.0)))
                if _swp > 0 and abs(curr_p - _swp) <= max(1.5, 2.0 * local_atr):
                    _sw_t = str(_lsw.get("type", "")).upper()
                    _sw_dir_ctx = (
                        1.0 if "SSL" in _sw_t else (-1.0 if "BSL" in _sw_t else 0.0)
                    )
            self.last_smc_ctx = {
                "box_lo": l_low,
                "box_hi": l_high,
                "box_low": l_low,
                "box_high": l_high,
                "atr": local_atr,
                "zone_imb": round(_nb_ctx - _nbr_ctx, 3),
                "sweep_dir": _sw_dir_ctx,
            }
            if self.as_bait.is_btc:
                self._refresh_btc_academy_signals(now_ts)
            if now_ts - self._last_mtf_eval_ts >= 5.0:
                self._last_mtf_eval_ts = now_ts
                all_bars_mtf = list(self.bars)
                if self.current_bar:
                    all_bars_mtf.append(self.current_bar)
                self.mtf_drift = MTFDriftAnalyzer.analyze(all_bars_mtf, curr_p)
                if (
                    self.as_bait.is_btc
                    and getattr(self, "_btc_mh_fn", None) is not None
                ):
                    self._last_btc_multi_horizon = self._btc_mh_fn(
                        all_bars_mtf[-10080:],
                        curr_p,
                        local_atr,
                    )
                _, _, cur_sig_mtf = self.as_bait.compute_micro_kinematics()
                b_lots = sum(
                    float(p.get("lot", self.lot_size))
                    for p in self.live_positions
                    if p["type"] == "BUY"
                )
                s_lots = sum(
                    float(p.get("lot", self.lot_size))
                    for p in self.live_positions
                    if p["type"] == "SELL"
                )
                b_pl = sum(
                    float(p.get("pnl_usd", 0.0))
                    for p in self.live_positions
                    if p["type"] == "BUY"
                )
                s_pl = sum(
                    float(p.get("pnl_usd", 0.0))
                    for p in self.live_positions
                    if p["type"] == "SELL"
                )
                c_side = (
                    "SELL"
                    if self.mtf_drift["bias"] == "BULLISH"
                    else ("BUY" if self.mtf_drift["bias"] == "BEARISH" else "")
                )
                c_positions = (
                    [
                        {**p, "open_ts": self.pos_first_seen.get(p["ticket"], now_ts)}
                        for p in self.live_positions
                        if p["type"] == c_side
                    ]
                    if c_side
                    else []
                )
                if not self._is_btc_fa_lgbm_mcts_active():
                    self.mcts_decision = MCTSTacticalSimulator.evaluate(
                        mtf_bias=self.mtf_drift["bias"],
                        mtf_strength=self.mtf_drift["strength"],
                        buy_lots=b_lots,
                        sell_lots=s_lots,
                        buy_pl=b_pl,
                        sell_pl=s_pl,
                        sigma=cur_sig_mtf,
                        symbol=self.symbol,
                        counter_positions=c_positions,
                        now_ts=now_ts,
                    )
                if self.mtf_drift["strength"] >= 0.18 and (
                    now_ts - getattr(self, "_last_mtf_log_ts", 0.0) >= 15.0
                ):
                    self._last_mtf_log_ts = now_ts
                    logger.info(
                        f"🔭 [MTF DRIFT & MCTS] {self.mtf_drift['bias']} ({self.mtf_drift['strength'] * 100:.0f}%) "
                        f"[M5:{self.mtf_drift['m5']:+.2f} M15:{self.mtf_drift['m15']:+.2f} M30:{self.mtf_drift['m30']:+.2f}] "
                        f"→ MCTS: {self.mcts_decision.get('raw_action', self.mcts_decision['best_action'])} "
                        f"(Veto:{self.mcts_decision['veto_counter']}, Prune:{len(self.mcts_decision.get('prune_tickets', []))}, "
                        f"CVaR95:${self.mcts_decision.get('cvar95', 0.0):.2f}, {self.mcts_decision.get('latency_ms', 0.0):.2f}ms)"
                    )
                c_lots_now = s_lots if self.mtf_drift["bias"] == "BULLISH" else b_lots
                t_lots_now = b_lots if self.mtf_drift["bias"] == "BULLISH" else s_lots
                c_pl_now = s_pl if self.mtf_drift["bias"] == "BULLISH" else b_pl
                _m5_val_mt = float(self.mtf_drift.get("m5", 0.0))
                _m30_val_mt = float(self.mtf_drift.get("m30", 0.0))
                _drift_sign_mt = (
                    1.0
                    if self.mtf_drift["bias"] == "BULLISH"
                    else (-1.0 if self.mtf_drift["bias"] == "BEARISH" else 0.0)
                )
                _m5_pullback_in_counter_favor = (
                    _drift_sign_mt != 0.0
                    and (_m5_val_mt * _drift_sign_mt < 0.05)
                    and (c_pl_now > -14.0 or len(c_positions) <= 2)
                )
                _m30_disagrees_mt = (
                    _drift_sign_mt != 0.0
                    and (_m30_val_mt * _drift_sign_mt < -0.05)
                    and c_pl_now > -12.0
                )
                _counter_not_distressed = (
                    c_pl_now > -6.5
                    and len(c_positions) < 3
                    and self.total_pos_profit > -12.0
                    and self.open_positions_count < 5
                )
                mcts_hedge_safe = (
                    (
                        (b_lots > 0 and s_lots > 0)
                        and len(c_positions) <= 1
                        and (c_lots_now <= t_lots_now + 0.01)
                        and (self.total_pos_profit > -8.0)
                    )
                    or _m5_pullback_in_counter_favor
                    or _m30_disagrees_mt
                    or _counter_not_distressed
                )
                if (
                    self.copilot_cfg.trading_enabled
                    and (not self._is_duelist_sole_ctrl())
                    and not mcts_hedge_safe
                    and self.mcts_decision.get("prune_counter", False)
                    and self.mcts_decision.get("prune_tickets")
                    and (now_ts - self._last_mcts_prune_ts >= 90.0)
                ):
                    pruned_cnt = 0
                    pos_by_tk = {int(p["ticket"]): p for p in self.live_positions}
                    for ptk in self.mcts_decision["prune_tickets"]:
                        if pruned_cnt >= 2:
                            break
                        if now_ts - self.closed_tickets_cooldown.get(ptk, 0.0) < 10.0:
                            continue
                        pobj = pos_by_tk.get(ptk)
                        if not pobj:
                            continue
                        pnl_u = float(pobj.get("pnl_usd", 0.0))
                        if pnl_u >= -0.50:
                            continue
                        self.send_ea_command(f"CLOSE_POS|{ptk}")
                        self.closed_tickets_cooldown[ptk] = now_ts
                        self.realized_grid_bank = round(
                            max(0.0, self.realized_grid_bank + pnl_u), 2
                        )
                        self._pending_extra_reward -= abs(pnl_u) * 1.5
                        pruned_cnt += 1
                        logger.info(
                            f"✂️ [MCTS KOMBINATORIKUS METSZÉS] {pobj['type']} #{ptk} (${pnl_u:+.2f}, {pobj.get('lot', self.lot_size):.2f} lot) "
                            f"lezárva | CVaR95=${self.mcts_decision.get('cvar95', 0.0):.2f}"
                        )
                        self._log_decision_event(
                            "close",
                            {
                                "reason": "MCTS_PRUNE",
                                "tk": ptk,
                                "side": pobj["type"],
                                "pnl_usd": round(pnl_u, 2),
                                "cvar95": self.mcts_decision.get("cvar95", 0.0),
                            },
                            now_ts,
                        )
                    if pruned_cnt > 0:
                        self._last_mcts_prune_ts = now_ts
            self.last_has_ssl = "SSL" in sweep_desc
            self.last_has_bsl = "BSL" in sweep_desc
            is_btc = "BTC" in self.symbol
            est_margin_per_001 = (0.01 * curr_p * 0.5) if is_btc else 15.0
            free_m = (
                self.account_free_margin
                if self.account_free_margin > 0
                else self.account_balance
            )
            max_001_pos = (
                int(free_m / est_margin_per_001)
                if est_margin_per_001 > 0 and free_m > 0
                else 0
            )

            # Gyors LGBM + TRA-TCN predikció (< 1 ms) élő adatokon
            lgb_p_hold, lgb_p_buy, lgb_p_sell = 0.34, 0.33, 0.33
            if self.strategy_mode == "lgbm_tcn" and self.lgbm_booster is not None:
                try:
                    bh = self.bid_15s_ring
                    ret_15 = (curr_p - bh[-2]) if len(bh) >= 2 else 0.0
                    ret_30 = (curr_p - bh[-3]) if len(bh) >= 3 else 0.0
                    ret_60 = (curr_p - bh[-5]) if len(bh) >= 5 else 0.0
                    ret_120 = (curr_p - bh[-9]) if len(bh) >= 9 else 0.0
                    vol_60 = float(np.std(bh[-4:])) if len(bh) >= 4 else 0.0
                    vol_180 = float(np.std(bh[-12:])) if len(bh) >= 12 else 0.0
                    rng_120 = (max(bh[-8:]) - min(bh[-8:])) if len(bh) >= 8 else 0.0
                    bias_n = (
                        1
                        if local_bias == "BULLISH"
                        else (-1 if local_bias == "BEARISH" else 0)
                    )
                    h_ssl = 1 if "SSL" in sweep_desc else 0
                    h_bsl = 1 if "BSL" in sweep_desc else 0
                    buys_t = [p for p in self.live_positions if p["type"] == "BUY"]
                    sells_t = [p for p in self.live_positions if p["type"] == "SELL"]
                    b_pl_t = sum(p["pnl_usd"] for p in buys_t)
                    s_pl_t = sum(p["pnl_usd"] for p in sells_t)
                    n_bl = sum(
                        1 for o in self.live_pendings if o["order_kind"] == "BUY_LIMIT"
                    )
                    n_sl = sum(
                        1 for o in self.live_pendings if o["order_kind"] == "SELL_LIMIT"
                    )
                    n_bs = sum(
                        1 for o in self.live_pendings if o["order_kind"] == "BUY_STOP"
                    )
                    n_ss = sum(
                        1 for o in self.live_pendings if o["order_kind"] == "SELL_STOP"
                    )
                    t_pl = self.hud_tcn.get("p_long", 0.33)
                    t_ps = self.hud_tcn.get("p_short", 0.33)
                    t_pn = self.hud_tcn.get("p_noise", 0.34)
                    vec = np.array(
                        [
                            [
                                self.spread,
                                ret_15,
                                ret_30,
                                ret_60,
                                ret_120,
                                vol_60,
                                vol_180,
                                rng_120,
                                curr_p - eq_lvl,
                                curr_p - nearest_floor,
                                nearest_ceiling - curr_p,
                                bias_n,
                                h_ssl,
                                h_bsl,
                                len(buys_t),
                                len(sells_t),
                                len(buys_t) - len(sells_t),
                                len(self.live_positions),
                                n_bl,
                                n_sl,
                                n_bs,
                                n_ss,
                                len(self.live_pendings),
                                (n_bl + n_bs) - (n_sl + n_ss),
                                b_pl_t,
                                s_pl_t,
                                b_pl_t - s_pl_t,
                                t_pl,
                                t_ps,
                                t_pn,
                                t_pl,
                                t_ps,
                                t_pl,
                                t_ps,
                                t_pl - t_ps,
                            ]
                        ],
                        dtype=np.float32,
                    )
                    pr = self.lgbm_booster.predict(vec)[0]
                    lgb_p_hold, lgb_p_buy, lgb_p_sell = (
                        float(pr[0]),
                        float(pr[1]),
                        float(pr[2]),
                    )
                    if lgb_p_buy >= 0.42 and lgb_p_buy > lgb_p_sell:
                        dominant_dir = "BUY"
                    elif lgb_p_sell >= 0.42 and lgb_p_sell > lgb_p_buy:
                        dominant_dir = "SELL"
                except Exception as lgb_e:
                    logger.error(f"LGBM predict hiba: {lgb_e}")

            # Copilot Panel Hot-Reload ellenőrzés (még grid55_deployed=False esetén is fusson!)
            self._reload_copilot_config_if_needed()

            # Ha már vannak élő pozíciók/pendingek az MT5-ben (pl. újraindítás után), csatlakozunk rájuk duplikálás nélkül
            if not self.grid55_deployed and (
                self.open_positions_count > 0 or self.pending_orders_count > 0
            ):
                self.grid55_deployed = True
                logger.info(
                    f"🔗 [GRID RE-ATTACH] Meglévő élő MT5 pozíciók észlelve ({self.open_positions_count} poz, "
                    f"{self.pending_orders_count} pending) — átvétel aktív felügyeletre!"
                )

            if not self.grid55_deployed:
                if not self.copilot_cfg.trading_enabled:
                    return
                if self.account_balance <= 0.0:
                    if now_ts - getattr(self, "_last_preflight_log_ts", 0.0) >= 30.0:
                        self._last_preflight_log_ts = now_ts
                        logger.info(
                            f"⏳ [VÁRAKOZÁS EA ADATRA] {self.symbol} @ {curr_p:.2f} | Balance=0.0 (piac zárva vagy EA csatlakozásra vár)"
                        )
                    return
                if now_ts - getattr(self, "_last_preflight_log_ts", 0.0) >= 15.0:
                    self._last_preflight_log_ts = now_ts
                    logger.info(
                        f"🧭 [PRE-FLIGHT SMC] {self.symbol} @ {curr_p:.2f} | Bias: {local_bias} | "
                        f"EQ: {eq_lvl:.2f} | Támasz: {nearest_floor:.2f} | Ellenállás: {nearest_ceiling:.2f} | "
                        f"Sweep Zóna: {'IGEN (' + sweep_desc + ')' if in_sweep_zone else 'NEM'}"
                    )
                    logger.info(
                        f"💰 [SZÁMLA KAPACITÁS] Balance: ${self.account_balance:,.2f} | Equity: ${self.account_equity:,.2f} | "
                        f"Free Margin: ${free_m:,.2f} | Max 0.01 lot (1:2): ~{max_001_pos} db | Domináns irány: {dominant_dir}"
                    )
                if free_m > 0 and max_001_pos < 10:
                    logger.warning(
                        f"⚠️ Kevés szabad fedezet 10x 0.01 lot pozícióhoz (max {max_001_pos} db)!"
                    )
                    return

                if self.strategy_mode == "as_bait":
                    if self._is_btc_fa_lgbm_mcts_active():
                        self.grid55_deployed = True
                        self.match_start_ts = now_ts
                        self.last_signal_time = now_ts
                        logger.info(
                            "🌲⚔️ [BTC FA-LGBM+MCTS ÁTVÉTEL] Régi SNIPER/3+3 indulás átugorva — a BTC Fa-LGBM Parancsnok + BTC MCTS vezérli az első belépést!"
                        )
                        return
                    if self._is_market_still(now_ts):
                        if now_ts - self._last_bunker_log_ts >= 15.0:
                            self._last_bunker_log_ts = now_ts
                            logger.info(
                                "🧊 [BRÓKER CSEND] A piac áll — a Copilot is várakozik, nem nyüzsög."
                            )
                        return
                    # BUNKER-SZŰRŐ & LETISZTÍTOTT BELÉPŐ: XAUUSD-n ne fagyjon le zaj-szűrő/Qwen/Impulzus vétók miatt!
                    c_bias_entry, c_conf_entry = self._get_directional_consensus()
                    p_noise_tcn = float(self.hud_tcn.get("p_noise", 0.34))
                    cur_v_entry, _, cur_sigma_entry = (
                        self.as_bait.compute_micro_kinematics()
                    )
                    min_sigma = (
                        1.5
                        if self.as_bait.is_btc
                        else (0.00008 if self.as_bait.is_eur else 0.12)
                    )
                    sess_reg_e = self._get_session_regime()
                    is_xau_clean = (not self.as_bait.is_btc) and (
                        not self.as_bait.is_eur
                    )
                    is_bunker_noise = (
                        False
                        if is_xau_clean
                        else (
                            not in_sweep_zone
                            and (
                                c_bias_entry == "NEUTRAL"
                                or c_conf_entry < 0.45
                                or p_noise_tcn >= 0.45
                                or cur_sigma_entry < min_sigma
                                or (
                                    sess_reg_e["regime"] == "DEAD_SESSION"
                                    and sess_reg_e["is_tight_box"]
                                    and cur_sigma_entry < min_sigma * 1.6
                                )
                            )
                        )
                    )
                    # META-NN MTF META-KONTROLLER (csak információs/telemetria, hacsak meta_veto_enabled=True nincs bekapcsolva)
                    _q_pol = None
                    try:
                        from qwen_meta_controller import QwenMetaController

                        _q_pol = QwenMetaController.read_shared_policy(
                            self.symbol, max_age_sec=45.0
                        )
                    except Exception:
                        _q_pol = None

                    sniper_dir = (
                        "BUY"
                        if c_bias_entry == "BULLISH"
                        else ("SELL" if c_bias_entry == "BEARISH" else dominant_dir)
                    )
                    if (
                        getattr(self.copilot_cfg, "meta_veto_enabled", False)
                        and _q_pol is not None
                        and _q_pol.get("source") != "default"
                    ):
                        _q_dir = str(_q_pol.get("dir", "HOLD")).upper()
                        _q_run = bool(_q_pol.get("run", True))
                        _q_add = bool(_q_pol.get("add_allowed", True))
                        if not _q_run or not _q_add or _q_dir == "HOLD":
                            if now_ts - self._last_bunker_log_ts >= 15.0:
                                self._last_bunker_log_ts = now_ts
                                logger.info(
                                    f"⚡ [META-NN VÉTÓ] {_q_pol.get('mode')} / dir={_q_dir} "
                                    f"(risk_w={_q_pol.get('risk_w')}, {_q_pol.get('latency_ms')}ms) → Belépő blokkolva!"
                                )
                            self._log_decision_block(
                                "META_VETO", f"ENTRY_{sniper_dir}", now_ts
                            )
                            return
                        if _q_dir in ("BUY", "SELL"):
                            sniper_dir = _q_dir

                    if is_bunker_noise:
                        if now_ts - self._last_bunker_log_ts >= 15.0:
                            self._last_bunker_log_ts = now_ts
                            logger.info(
                                f"🛡️ [BUNKER SZŰRŐ] Oldalazó zaj / gyenge konfluencia "
                                f"(Bias:{c_bias_entry} {c_conf_entry * 100:.0f}%, Noise:{p_noise_tcn * 100:.0f}%, σ:{cur_sigma_entry:.3f}) "
                                f"→ Várakozás tiszta Sniper jelre!"
                            )
                        self._log_decision_block(
                            "BUNKER_NOISE", f"ENTRY_{sniper_dir}", now_ts
                        )
                        return

                    if self.spread > self.max_spread:
                        self._log_decision_block(
                            f"SPREAD_HIGH({self.spread:.2f}>{self.max_spread:.2f})",
                            f"ENTRY_{sniper_dir}",
                            now_ts,
                        )
                        return

                    # OPTUNA IMPULZUS-KONFLUENCIA KAPU (csak BTC-n szigorú, XAUUSD-n a Twin PPO dönt!)
                    base_min_vel = float(self.optuna_sniper_params.get("min_vel", 0.27))
                    req_vel = (
                        base_min_vel * 8.0
                        if self.as_bait.is_btc
                        else (
                            base_min_vel * 0.00015
                            if self.as_bait.is_eur
                            else base_min_vel
                        )
                    )
                    impulse_ok = (
                        is_xau_clean
                        or self.copilot_cfg.entry_mode == "pending_only"
                        or in_sweep_zone
                        or (
                            (sniper_dir == "BUY" and cur_v_entry >= req_vel)
                            or (sniper_dir == "SELL" and cur_v_entry <= -req_vel)
                        )
                    )
                    if not impulse_ok:
                        if now_ts - self._last_bunker_log_ts >= 15.0:
                            self._last_bunker_log_ts = now_ts
                            logger.info(
                                f"🎯 [IMPULZUS KAPU] Irány ({sniper_dir}) megvan, de nincs árimpluzus "
                                f"(v={cur_v_entry:+.3f}, req={req_vel:.3f}) → Várakozás kitörésre!"
                            )
                        self._log_decision_block(
                            "IMPULSE_GATE", f"ENTRY_{sniper_dir}", now_ts
                        )
                        return
                    # Ha Tactical Duelist aktív as_bait módban, NEM engedjük a régi 38%-os SNIPER/3+3 indulást:
                    # közvetlenül a Tactical Duelist nyitja az első SMC+TRA-TCN irányú próbát!
                    if (
                        self.strategy_mode == "as_bait"
                        and (not getattr(self.copilot_cfg, "use_btc_model", False))
                        and getattr(self.copilot_cfg, "duelist_enabled", True)
                        and getattr(
                            getattr(self, "tactical_duelist", None), "ready", False
                        )
                    ):
                        self.grid55_deployed = True
                        self.match_start_ts = now_ts
                        self.last_signal_time = now_ts
                        logger.info(
                            "⚔️ [DUELIST ÁTVÉTEL] Régi SNIPER/3+3 indulás átugorva — a Tactical Duelist (PPO+PUCT) vezérli az első belépést!"
                        )
                        return
                    l_min_e = max(0.01, float(self.copilot_cfg.lot_min))
                    l_max_e = max(l_min_e, float(self.copilot_cfg.lot_max))
                    _allow_double_sniper = (
                        c_conf_entry >= 0.85
                        and not in_sweep_zone
                        and not self.balance_guard_active
                        and float(self.mtf_drift.get("strength", 0.0)) >= 0.65
                    )
                    sniper_lot = round(l_max_e if _allow_double_sniper else l_min_e, 2)
                    if self.copilot_cfg.entry_mode == "pending_only":
                        safe_sniper_dist = max(
                            25.0
                            if self.as_bait.is_btc
                            else (0.00040 if self.as_bait.is_eur else 1.80),
                            float(self.copilot_cfg.pend_dist_min),
                        )
                        self.send_ea_command("SET_MODE|LIMIT")
                        time.sleep(0.03)
                        self.send_ea_command("SET_ENTRY|PENDING")
                        time.sleep(0.03)
                        self.send_ea_command(
                            self._format_set_params(
                                sniper_lot, 1, safe_sniper_dist, 1.20
                            )
                        )
                        time.sleep(0.03)
                        self.send_ea_command(f"FIREGRID|{sniper_dir}|{sniper_lot:.2f}")
                    else:
                        self.send_ea_command(f"MARKET_{sniper_dir}|{sniper_lot:.2f}")
                    opp_dist_s = (
                        12.00
                        if self.as_bait.is_btc
                        else (
                            0.00040
                            if self.as_bait.is_eur
                            else max(1.80, float(self.copilot_cfg.pend_dist_min))
                        )
                    )
                    if (
                        self.copilot_cfg.entry_mode != "pending_only"
                        and c_conf_entry < 0.60
                        and not self.balance_guard_active
                    ):
                        time.sleep(0.05)
                        opp_dir = "SELL" if sniper_dir == "BUY" else "BUY"
                        self.send_ea_command("SET_MODE|LIMIT")
                        time.sleep(0.03)
                        self.send_ea_command("SET_ENTRY|PENDING")
                        time.sleep(0.03)
                        self.send_ea_command(
                            self._format_set_params(l_min_e, 1, opp_dist_s, 1.20)
                        )
                        time.sleep(0.03)
                        self.send_ea_command(f"FIREGRID|{opp_dir}|{l_min_e:.2f}")
                    self.match_start_ts = now_ts
                    self.grid55_deployed = True
                    self.last_signal_time = now_ts
                    if hasattr(self, "as_bait") and self.as_bait is not None:
                        self.as_bait.last_instant_ts = now_ts
                        self.as_bait.last_pullback_ts = now_ts
                    logger.info(
                        f"🎯 [SNIPER INDULÁS] MARKET_{sniper_dir} ({sniper_lot:.2f} lot, Konf:{c_conf_entry * 100:.0f}%) "
                        f"{'— TISZTA EGYIRÁNYÚ TREND!' if (c_conf_entry >= 0.60 or self.balance_guard_active) else f'+ szűk {opp_dir}_LIMIT ({l_min_e:.2f} lot, {opp_dist_s:.2f}$)!'}"
                    )
                else:
                    cmds = self.bulldozer.build_bidirectional_grid55_commands(
                        dominant_direction=dominant_dir,
                        current_bid=self.last_bid,
                        current_ask=self.last_ask,
                        layers_per_side=3,
                        in_sweep_zone=in_sweep_zone,
                    )
                    for c in cmds:
                        self.send_ea_command(c)
                        time.sleep(0.05)
                    self.grid55_deployed = True
                self.last_signal_time = now_ts
                logger.info(
                    "✅ [SZŰK KÜZDŐTÉR 3+3 AKTIVÁLVA] 3 BUY + 3 SELL (0.01 lot) szoros harapófogó kiküldve az MT5 EA felé!"
                )
                return

            # === AKTÍV GRID KEZELÉS: SZŰK KÜZDŐTÉR + FOKOZATOS PRÉSELÉS ===
            buys = [p for p in self.live_positions if p["type"] == "BUY"]
            sells = [p for p in self.live_positions if p["type"] == "SELL"]
            buy_pl = round(sum(p["pnl_usd"] for p in buys), 2)
            sell_pl = round(sum(p["pnl_usd"] for p in sells), 2)

            p_bl = [o for o in self.live_pendings if o["order_kind"] == "BUY_LIMIT"]
            p_sl = [o for o in self.live_pendings if o["order_kind"] == "SELL_LIMIT"]
            p_bs = [o for o in self.live_pendings if o["order_kind"] == "BUY_STOP"]
            p_ss = [o for o in self.live_pendings if o["order_kind"] == "SELL_STOP"]

            actions_taken = []
            # Késleltetés-kompenzált BIZTOS POZITÍV zárási küszöb:
            # Mért tau_safe (~0.70-0.83s) és tick-sebesség (|v|) alapján mindig maradjon pozitív a zárás után is!
            if self.strategy_mode == "as_bait":
                cur_v, _, cur_sigma = self.as_bait.compute_micro_kinematics()
                tau_s = self.as_bait.get_safe_latency_sec()
                if self.online_rl is not None and (
                    now_ts - self._last_rl_step_ts
                    >= max(
                        1.0, 6.0 / max(0.5, float(self.copilot_cfg.speed_mult) * 2.0)
                    )
                ):
                    d_bid = (
                        (self.last_bid - self._prev_rl_bid)
                        if self._prev_rl_bid is not None
                        else 0.0
                    )
                    self._prev_rl_bid = self.last_bid
                    self._last_rl_step_ts = now_ts
                    sess_rew = max(-0.4, min(0.6, self.session_pl_ema * 1.2))
                    bal_rew = max(-0.4, min(0.6, self.balance_pl_ema * 1.5))
                    dd_pen = 0.0
                    # A tőkevéltozás alapú körbezárt dicséretet/büntetést maga az online_rl.step_and_learn() számolja
                    # (negatívban történő tőke-növekedésnél NEM vonunk le vak mínusz-büntetést, hanem dicsérjük!).
                    _prev_live_eq = getattr(self, "_last_rl_eq_snap", None)
                    self._last_rl_eq_snap = float(self.account_equity)
                    _d_eq_live = (
                        (self.account_equity - _prev_live_eq)
                        if _prev_live_eq is not None
                        else 0.0
                    )
                    if (
                        self.open_positions_count > 0
                        and self.total_pos_profit > 0.35
                        and _d_eq_live >= 0.0
                    ):
                        _live_asym_rew = min(
                            4.5,
                            0.25 * self.total_pos_profit
                            + 0.12 * (self.total_pos_profit**1.5),
                        )
                    else:
                        _live_asym_rew = 0.0
                    if (
                        self.open_positions_count > 0
                        and self.total_pos_profit < -0.35
                        and _d_eq_live <= 0.01
                    ):
                        if getattr(self, "_live_minus_since", None) is None:
                            self._live_minus_since = now_ts
                    elif self.total_pos_profit >= -0.35 or _d_eq_live > 0.05:
                        self._live_minus_since = None
                    _use_btc_m = bool(getattr(self.copilot_cfg, "use_btc_model", False))
                    _btc_x_sc = (
                        50.0 if (_use_btc_m and not self.as_bait.is_btc) else 1.0
                    )
                    self._current_rl_state = self.online_rl.step_and_learn(
                        now_ts=now_ts,
                        equity=self.account_equity,
                        total_pl=self.total_pos_profit,
                        d_bid=d_bid * _btc_x_sc,
                        open_pos=self.open_positions_count,
                        abs_imbalance=abs(len(buys) - len(sells)),
                        pend_total=len(self.live_pendings),
                        has_sweep=int(("BSL" in sweep_desc) or ("SSL" in sweep_desc)),
                        vel=cur_v * _btc_x_sc,
                        sigma=cur_sigma * _btc_x_sc,
                        tau_safe=tau_s,
                        extra_reward=self._pending_extra_reward
                        + sess_rew
                        + bal_rew
                        + dd_pen
                        + _live_asym_rew,
                        rl_enabled=self.copilot_cfg.rl_enabled,
                    )
                    self._pending_extra_reward = 0.0
                    self.rl_reward_history.append(
                        float(self._current_rl_state.get("last_reward", 0.0))
                    )
                    if len(self.rl_reward_history) > 100:
                        self.rl_reward_history = self.rl_reward_history[-100:]
                    dyn_max_dist = (
                        (
                            25.0
                            if self.open_positions_count <= 2
                            else (45.0 if self.open_positions_count <= 4 else 75.0)
                        )
                        if self.as_bait.is_btc
                        else (
                            2.00
                            if self.open_positions_count <= 2
                            else (2.40 if self.open_positions_count <= 4 else 2.80)
                        )
                    )
                    if self.gym_ppo is None:
                        self.as_bait.set_rl_policy(
                            pull_vel=self._current_rl_state.get(
                                "pull_vel", 8.5 if self.as_bait.is_btc else 0.65
                            ),
                            inner_min=self._current_rl_state.get(
                                "inner_min", 10.0 if self.as_bait.is_btc else 1.50
                            ),
                            inner_max=self._current_rl_state.get(
                                "inner_max", 22.0 if self.as_bait.is_btc else 2.60
                            ),
                            arm=self._current_rl_state.get("arm", 1),
                            max_dist=dyn_max_dist,
                            native_units=(not self.as_bait.is_btc and not _use_btc_m),
                        )
                    if self.gym_ppo is not None and self.copilot_cfg.rl_enabled:
                        try:
                            if (not self.as_bait.is_btc) and (not _use_btc_m):
                                _c_bias_g, _ = self._get_directional_consensus()
                                _sp_g = float(self.spread)
                                _mid_g = 0.5 * (self.last_bid + self.last_ask)
                                _closes_g = [
                                    float(b["close"]) for b in list(self.bars)[-120:]
                                ]
                                if _mid_g > 0.0:
                                    _closes_g.append(_mid_g)
                                if len(_closes_g) >= 5:
                                    _e5, _e15, _e30 = (
                                        _closes_g[0],
                                        _closes_g[0],
                                        _closes_g[0],
                                    )
                                    _a5, _a15, _a30 = 2.0 / 6.0, 2.0 / 16.0, 2.0 / 31.0
                                    for _px_c in _closes_g[1:]:
                                        _e5 = _a5 * _px_c + (1.0 - _a5) * _e5
                                        _e15 = _a15 * _px_c + (1.0 - _a15) * _e15
                                        _e30 = _a30 * _px_c + (1.0 - _a30) * _e30
                                    _m1_g = _closes_g[-1] - _e5
                                    _m5_g = _e5 - _e15
                                    _m30_g = _e15 - _e30
                                else:
                                    _m1_g = _m5_g = _m30_g = 0.0
                                # 5s velocity match train_xauusd_real_ticks.py
                                _v5_g = cur_v * 5.0
                                if len(self.as_bait.ticks) >= 2:
                                    _t_last, _b_last, _a_last = self.as_bait.ticks[-1]
                                    _m_last = 0.5 * (_b_last + _a_last)
                                    for _tk_t, _b_t, _a_t in reversed(
                                        self.as_bait.ticks
                                    ):
                                        if (_t_last - _tk_t) >= 4.5:
                                            _v5_g = _m_last - 0.5 * (_b_t + _a_t)
                                            break
                                _side_g = (
                                    1.0
                                    if (_m5_g > 0.0 and _c_bias_g != "BEARISH")
                                    or _c_bias_g == "BULLISH"
                                    else (
                                        -1.0
                                        if (_m5_g < 0.0 and _c_bias_g != "BULLISH")
                                        or _c_bias_g == "BEARISH"
                                        else 0.0
                                    )
                                )
                                _obs_g = np.clip(
                                    np.array(
                                        [
                                            _side_g,
                                            1.0 if _sp_g <= 0.10 else 0.0,
                                            min(2.0, abs(_m1_g) / 0.5),
                                            float(np.tanh(_m5_g / 2.5)),
                                            float(np.tanh(_m30_g / 2.5)),
                                            float(np.tanh(_m1_g / 1.5)),
                                            float(np.clip(cur_sigma / 1.5, 0.0, 1.0)),
                                            0.05
                                            if (_sp_g >= 0.11 or abs(_v5_g) >= 0.80)
                                            else 0.0,
                                            float(np.tanh((_m5_g * _side_g) / 3.0)),
                                            float(np.tanh(_v5_g / 1.0)),
                                            float(np.clip(_sp_g / 0.20, 0.0, 2.0)),
                                            float(np.tanh((_v5_g * _side_g) / 0.8)),
                                            float(np.clip(cur_sigma / 1.0, 0.0, 2.0)),
                                            float(np.tanh(abs(_m30_g) / 2.0)),
                                            0.0,
                                            0.0,
                                            0.0,
                                            0.0,
                                            0.0,
                                        ],
                                        dtype=np.float32,
                                    ),
                                    -5.0,
                                    5.0,
                                )
                            else:
                                from qwen_meta_controller import (
                                    QwenMetaController as _QMC_G,
                                )

                                _gp = (
                                    _QMC_G.read_shared_policy(
                                        self.symbol, max_age_sec=60.0
                                    )
                                    or {}
                                )
                                _gd = str(_gp.get("dir", "HOLD")).upper()
                                _gh = _gp.get("hmm") or {}
                                _v_scale, _sp_scale, _sig_scale = (25.0, 30.0, 150.0)
                                _v_btc = cur_v * _btc_x_sc
                                _sp_btc = self.spread * _btc_x_sc
                                _sig_btc = cur_sigma * _btc_x_sc
                                _obs_g = np.clip(
                                    np.array(
                                        [
                                            1.0
                                            if _gd == "BUY"
                                            else (-1.0 if _gd == "SELL" else 0.0),
                                            1.0 if _gp.get("run", True) else 0.0,
                                            1.0
                                            if _gp.get("hold_trend", False)
                                            else 0.0,
                                            float(_gp.get("tp_mult", 1.0)) / 3.0,
                                            float(_gp.get("risk_w", 1.0)),
                                            float(_gh.get("anom", 0.0)),
                                            float(_gh.get("uncert", 0.0)),
                                            float(_gh.get("trans_p", 0.0)),
                                            float(_gh.get("ll", 0.0)),
                                            float(np.tanh(_v_btc / _v_scale)),
                                            float(
                                                np.clip(_sp_btc / _sp_scale, 0.0, 2.0)
                                            ),
                                            float(np.tanh(_v_btc / _v_scale)),
                                            float(
                                                np.clip(_sig_btc / _sig_scale, 0.0, 2.0)
                                            ),
                                            0.5,
                                            len(self.live_positions) / 10.0,
                                            float(
                                                np.clip(
                                                    (len(buys) - len(sells)) / 10.0,
                                                    -1.0,
                                                    1.0,
                                                )
                                            ),
                                            float(np.tanh(self.total_pos_profit / 3.0)),
                                            float(
                                                np.clip(self.equity_dd / 10.0, 0.0, 3.0)
                                            ),
                                            len(self.live_pendings) / 10.0,
                                        ],
                                        dtype=np.float32,
                                    ),
                                    -5.0,
                                    5.0,
                                )
                            _g_act_a, _ = self.gym_ppo.predict(
                                _obs_g, deterministic=True
                            )
                            _g_act = int(_g_act_a)
                            if self.as_bait.is_btc:
                                _G_PARAMS = {
                                    0: (
                                        0,
                                        22.0,
                                        20.0,
                                        50.0,
                                        90.0,
                                        1.50,
                                        True,
                                        "TIGHT_PRESSURE",
                                    ),
                                    1: (
                                        1,
                                        14.0,
                                        40.0,
                                        110.0,
                                        140.0,
                                        1.50,
                                        True,
                                        "BAIT_AND_TRAP",
                                    ),
                                    2: (
                                        2,
                                        8.0,
                                        80.0,
                                        220.0,
                                        240.0,
                                        0.90,
                                        True,
                                        "DEEP_SHIELD_0.90",
                                    ),
                                    3: (
                                        1,
                                        14.0,
                                        40.0,
                                        110.0,
                                        140.0,
                                        2.50,
                                        True,
                                        "BAIT_TREND_2.50",
                                    ),
                                    4: (
                                        2,
                                        8.0,
                                        80.0,
                                        220.0,
                                        240.0,
                                        1.50,
                                        True,
                                        "DEEP_SHIELD_1.50",
                                    ),
                                    5: (
                                        2,
                                        8.0,
                                        100.0,
                                        260.0,
                                        260.0,
                                        0.90,
                                        False,
                                        "BUNKER_PAUSE",
                                    ),
                                }
                            else:
                                # XAUUSD szűk küzdőtér ($0.65-$2.60) karok, 100%-ban összehangolva a train_xauusd_twin_ppo.py-vel
                                _G_PARAMS = {
                                    0: (
                                        0,
                                        0.85,
                                        0.65,
                                        1.10,
                                        2.00,
                                        0.80,
                                        True,
                                        "TIGHT_PRESSURE",
                                    ),
                                    1: (
                                        1,
                                        0.65,
                                        0.80,
                                        1.35,
                                        2.30,
                                        0.95,
                                        True,
                                        "BAIT_AND_TRAP",
                                    ),
                                    2: (
                                        2,
                                        0.45,
                                        1.20,
                                        1.85,
                                        2.60,
                                        0.70,
                                        True,
                                        "DEEP_SHIELD_0.70",
                                    ),
                                    3: (
                                        1,
                                        0.65,
                                        0.85,
                                        1.45,
                                        2.40,
                                        1.35,
                                        True,
                                        "BAIT_TREND_1.35",
                                    ),
                                    4: (
                                        2,
                                        0.45,
                                        1.40,
                                        2.10,
                                        2.80,
                                        1.00,
                                        True,
                                        "DEEP_SHIELD_1.00",
                                    ),
                                    5: (
                                        2,
                                        0.40,
                                        1.90,
                                        2.60,
                                        3.20,
                                        0.65,
                                        False,
                                        "BUNKER_PAUSE",
                                    ),
                                }
                            _aid, _pv, _imin, _imax, _md, _gtp, _gallow, _aname = (
                                _G_PARAMS.get(_g_act, _G_PARAMS[1])
                            )
                            _b_pl_g = sum(float(p["pnl_usd"]) for p in buys)
                            _s_pl_g = sum(float(p["pnl_usd"]) for p in sells)
                            _unhedged_loss = (
                                len(sells) >= 1 and len(buys) == 0 and _s_pl_g <= -2.0
                            ) or (
                                len(buys) >= 1 and len(sells) == 0 and _b_pl_g <= -2.0
                            )
                            if not _gallow and (
                                (1 <= self.open_positions_count < 5)
                                or self.total_pos_profit <= -8.0
                                or _unhedged_loss
                                or (len(buys) >= 2 and len(sells) == 0)
                                or (len(sells) >= 2 and len(buys) == 0)
                            ):
                                _c_b_o, _c_cf_o = self._get_directional_consensus()
                                if not self.as_bait.is_btc:
                                    _g_act = (
                                        3
                                        if (_c_b_o != "NEUTRAL" or _unhedged_loss)
                                        else 1
                                    )
                                else:
                                    _g_act = 4
                                _aid, _pv, _imin, _imax, _md, _gtp, _gallow, _aname = (
                                    _G_PARAMS[_g_act]
                                )
                            self.as_bait.set_rl_policy(
                                _pv,
                                _imin,
                                _imax,
                                arm=_aid,
                                max_dist=max(dyn_max_dist, _md),
                                native_units=True,
                            )
                            self.online_rl.set_executed_arm(_aid)
                            self._current_rl_state["arm"] = _aid
                            self._current_rl_state["arm_name"] = _aname
                            self._gym_tp_cap = _gtp
                            self._gym_allow_new = _gallow
                            if hasattr(self, "tick_hmm"):
                                _hb, _hr = self.tick_hmm.should_block_new_entries(
                                    time.time(), _gh
                                )
                                self._hmm_block_new = _hb
                                self._hmm_block_reason = _hr
                                if _hb:
                                    self._gym_allow_new = False
                                    if (
                                        time.time()
                                        - getattr(self, "_last_hmm_block_log", 0.0)
                                        >= 15.0
                                    ):
                                        self._last_hmm_block_log = time.time()
                                        logger.warning(
                                            f"🚨 [TICK HMM VÉSZFÉK] {_hr} — új nyitások/grid blokkolva!"
                                        )
                            logger.info(
                                f"🎮 [{'GYM PPO:BTC_TWIN' if _use_btc_m else 'GYM PPO'}] Act={_g_act} ({_aname}) | Range=[{_imin:.2f}..{_imax:.2f}$] | TP_cap=${_gtp:.2f} | AllowNew={self._gym_allow_new}"
                            )
                        except Exception as _gpe:
                            logger.debug(f"Gym PPO step hiba: {_gpe}")
                    logger.info(
                        f"🤖 [ONLINE RL] Arm:{self._current_rl_state.get('arm_name', '?')} | Regime:{self._current_rl_state['regime']} "
                        f"| WinP:{self._current_rl_state['win_prob'] * 100:.1f}% "
                        f"| ExpQ:{self._current_rl_state['exp_rew']:+.3f} "
                        f"| LastRew:{self._current_rl_state['last_reward']:+.2f} "
                        f"| Updates:{self._current_rl_state['updates']} "
                        f"| BalPL:${self.balance_pl:+.2f}({self.balance_trend}) EqDD:${self.equity_dd:.2f} "
                        f"| SessPL:${self.session_pl:+.2f}({self.session_pl_trend}) DynTP:${self.effective_basket_tp:.2f}"
                        f"{' [BAL_GUARD]' if self.balance_guard_active else ''}"
                    )
                take_profit_usd = self.effective_ind_tp
            else:
                take_profit_usd = self.effective_ind_tp
            runner_tp_usd = self.effective_ind_tp

            has_bsl_sweep = "BSL" in sweep_desc
            has_ssl_sweep = "SSL" in sweep_desc

            def calc_tactical_lot(side: str, reason: str = "PROBE") -> float:
                """Dinamikus taktikai lotméret a Copilot Panel lot_min..lot_max tartományából."""
                l_min = max(0.01, float(self.copilot_cfg.lot_min))
                l_max = max(l_min, float(self.copilot_cfg.lot_max))
                if (
                    self.balance_guard_active
                    or self.open_positions_count >= 4
                    or self.total_pos_profit <= -1.00
                ):
                    return round(l_min, 2)
                if reason == "BALANCE":
                    return round(l_max, 2)
                if in_sweep_zone and (
                    (side == "BUY" and has_ssl_sweep)
                    or (side == "SELL" and has_bsl_sweep)
                ):
                    return round(l_max, 2)
                if (side == "BUY" and local_bias == "BULLISH") or (
                    side == "SELL" and local_bias == "BEARISH"
                ):
                    return round(l_max, 2)
                return round(l_min, 2)

            # Paraméterezhető cooldown / profit-szünet (ha kikapcsolt vagy 0.0 -> nincs megállás!)
            _now_pb = time.time()
            _cd_on = bool(getattr(self.copilot_cfg, "cooldown_enabled", False))
            _cd_min = float(getattr(self.copilot_cfg, "cooldown_min", 0.0))
            if (not _cd_on) or (_cd_min <= 0.0):
                if self._profit_break_until > 0.0:
                    self._profit_break_until = 0.0
                    logger.info(
                        "⚡ [COOLDOWN=0] Profit-szünet kikapcsolva — nincs megállás!"
                    )
            elif self._profit_break_until > 0.0:
                if _now_pb < self._profit_break_until:
                    self._gym_allow_new = False
                    if _now_pb - self._last_profit_break_log >= 30.0:
                        self._last_profit_break_log = _now_pb
                        _rem_m = (self._profit_break_until - _now_pb) / 60.0
                        logger.info(
                            f"☕ [PROFIT SZÜNET] Figyelő mód aktív ({_rem_m:.1f} perc van hátra) | BalPL:${self.balance_pl:+.2f}"
                        )
                else:
                    self._profit_break_until = 0.0
                    self._profit_break_step = random.uniform(5.0, 10.0)
                    self._next_profit_break_usd = (
                        float(self.balance_pl) + self._profit_break_step
                    )
                    logger.info(
                        f"🚀 [PROFIT SZÜNET VÉGE] Figyelő szünet lejárt — kereskedés folytatódik! "
                        f"Következő szünet cél: +${self._profit_break_step:.2f} (BalPL >= ${self._next_profit_break_usd:+.2f})"
                    )
            elif float(getattr(self, "balance_pl", 0.0)) >= self._next_profit_break_usd:
                _dur_sec = _cd_min * 60.0
                self._profit_break_until = _now_pb + _dur_sec
                self._last_profit_break_log = _now_pb
                self._gym_allow_new = False
                logger.info(
                    f"☕ [PROFIT SZÜNET INDUL] Elért realizált profit: BalPL=${self.balance_pl:+.2f} "
                    f"(>= ${self._next_profit_break_usd:+.2f}) → {_cd_min:.1f} perces figyelő szünet!"
                )

            # Fő START / STOP kapcsoló ellenőrzése (ha STOP, nem nyit és nem módosít!)
            self._update_post_close_regret(now_ts)
            self._update_auto_sizing_idle(now_ts)
            if not self.copilot_cfg.trading_enabled:
                return
            if time.time() < self._post_round_wait_until:
                return
            if getattr(self, "_hmm_block_new", False):
                return

            # 0a. FŐ CÉL — COPILOT KOSÁR-ARATÁS + TREND TRAILING
            if self._check_basket_tp_or_trail(now_ts, min_positions=2):
                return

            if (
                self._profit_break_until > 0.0
                and time.time() < self._profit_break_until
            ):
                return

            # 0b. Automatikus "Új Meccs" Reset (arena_reset_loss < 0, pl. -$10 SL):
            if self._trigger_arena_loss_reset(now_ts):
                return

            # 1. Egyedi nyereséges pozíciók learatása + Vegyes-könyv negatív drift aratás + Védőpending
            rem_sells = len(sells)
            rem_buys = len(buys)
            heavy_neg_thr = -1.20 if (0 < self.account_equity <= 300.0) else -8.00
            heavy_neg = self.total_pos_profit <= heavy_neg_thr
            harvest_min = 0.60 if (0 < self.account_equity <= 300.0) else 1.20
            last_mh_ts = getattr(self, "_last_mixed_harvest_ts", 0.0)
            c_bias_h, c_conf_h = self._get_directional_consensus()
            for p in [] if self._is_duelist_sole_ctrl() else self.live_positions:
                tk = p["ticket"]
                ptype = p["type"]
                pnl_u = p["pnl_usd"]
                is_trend_aligned = (c_bias_h == "BULLISH" and ptype == "BUY") or (
                    c_bias_h == "BEARISH" and ptype == "SELL"
                )
                is_far_mixed_harvest = (
                    heavy_neg
                    and (now_ts - last_mh_ts >= 15.0)
                    and pnl_u >= harvest_min
                    and len(buys) > 0
                    and len(sells) > 0
                    and not (is_trend_aligned and c_conf_h >= 0.45)
                )
                if not is_far_mixed_harvest and pnl_u < take_profit_usd:
                    continue
                if (
                    not is_far_mixed_harvest
                    and is_trend_aligned
                    and c_conf_h >= 0.55
                    and pnl_u > 0
                    and not self.balance_guard_active
                ):
                    continue

                # No-Orphan Hedge: még vegyes aratásnál is hagyjunk meg min. max(2, len(túloldal)//2) fedező lábat,
                # és -$25 feletti ellentétes veszteségnél NE arassuk le a hedge-et fedezetlenül!
                if (
                    ptype == "SELL"
                    and buy_pl <= -1.00
                    and (
                        rem_sells <= max(2, len(buys) // 2)
                        or (is_far_mixed_harvest and buy_pl <= -25.0)
                    )
                ):
                    continue
                if (
                    ptype == "BUY"
                    and sell_pl <= -1.00
                    and (
                        rem_buys <= max(2, len(sells) // 2)
                        or (is_far_mixed_harvest and sell_pl <= -25.0)
                    )
                ):
                    continue
                if not is_far_mixed_harvest:
                    # Runner Hedge: ha a túloldalon >= 4 beragadt pozíció van, hagyjunk futni min. 2 fedező pozíciót
                    if (
                        ptype == "SELL"
                        and len(buys) >= 4
                        and buy_pl <= -2.0
                        and rem_sells <= 2
                        and pnl_u < runner_tp_usd
                    ):
                        continue
                    if (
                        ptype == "BUY"
                        and len(sells) >= 4
                        and sell_pl <= -2.0
                        and rem_buys <= 2
                        and pnl_u < runner_tp_usd
                    ):
                        continue

                # Optuna Páros Nettó Tisztítás (Copilot Panel pair_prune_min > 0 esetén aktív)
                prune_min = self.copilot_cfg.pair_prune_min
                if prune_min > 0 and len(self.live_positions) >= 3:
                    best_p = max(self.live_positions, key=lambda x: x["pnl_usd"])
                    worst_p = min(self.live_positions, key=lambda x: x["pnl_usd"])
                    if (
                        best_p["ticket"] != worst_p["ticket"]
                        and best_p["pnl_usd"] > 0
                        and worst_p["pnl_usd"] < 0
                    ):
                        net_pair = best_p["pnl_usd"] + worst_p["pnl_usd"]
                        if net_pair >= prune_min:
                            btk, wtk = best_p["ticket"], worst_p["ticket"]
                            if (
                                now_ts - self.closed_tickets_cooldown.get(btk, 0.0)
                                >= 10.0
                            ) and (
                                now_ts - self.closed_tickets_cooldown.get(wtk, 0.0)
                                >= 10.0
                            ):
                                self.send_ea_command(f"CLOSE_POS|{btk}")
                                self.send_ea_command(f"CLOSE_POS|{wtk}")
                                self.closed_tickets_cooldown[btk] = now_ts
                                self.closed_tickets_cooldown[wtk] = now_ts
                                self.realized_grid_bank = round(
                                    self.realized_grid_bank + net_pair, 2
                                )
                                self._pending_extra_reward += net_pair * 3.0
                                actions_taken.append(f"PAIR_PRUNE(+${net_pair:.2f})")
                                logger.info(
                                    f"⚖️ [OPTUNA PÁROS TISZTÍTÁS] #{btk}(+${best_p['pnl_usd']:.2f}) + #{wtk}(${worst_p['pnl_usd']:.2f}) = +${net_pair:.2f}"
                                )

                # Egyedi TP / SL vagy Vegyes Negatív Drift Távoli Aratás + Védőpending
                last_closed = self.closed_tickets_cooldown.get(tk, 0.0)
                ind_tp = (
                    self.copilot_cfg.tp_per_001
                    if self.copilot_cfg.tp_per_001 > 0
                    else 999999.0
                )
                ind_sl = (
                    -abs(self.copilot_cfg.sl_per_001)
                    if self.copilot_cfg.sl_per_001 > 0
                    else -999999.0
                )
                if (
                    pnl_u >= ind_tp or pnl_u <= ind_sl or is_far_mixed_harvest
                ) and now_ts - last_closed >= 10.0:
                    self.send_ea_command(f"CLOSE_POS|{tk}")
                    self.closed_tickets_cooldown[tk] = now_ts
                    self.realized_grid_bank = round(self.realized_grid_bank + pnl_u, 2)
                    self._pending_extra_reward += pnl_u * 2.5
                    if ptype == "SELL":
                        rem_sells -= 1
                    else:
                        rem_buys -= 1
                    if is_far_mixed_harvest:
                        self._last_mixed_harvest_ts = now_ts
                        last_mh_ts = now_ts
                    if pnl_u > 0:
                        self._arm_post_close_pending_shield(ptype, now_ts)
                    act = f"{'MIXED_HARVEST' if is_far_mixed_harvest else 'CLOSE_PROFIT'}_{ptype}#{tk}(+${pnl_u:.2f})"
                    actions_taken.append(act)
                    logger.info(
                        f"💰 [{'VEGYES ARATÁS' if is_far_mixed_harvest else 'PROFIT LOCK'}] {ptype} #{tk} @ {p['price']:.2f} zárva: +${pnl_u:.2f} | Bank: ${self.realized_grid_bank:.2f}"
                    )

            # 1b. Smart Drawdown Pruning: ha >= 9 pozíció van nyitva, már -$0.55 alatti beragadtat is kivágjuk a bankból!
            prune_thresh = -0.55 if self.open_positions_count >= 9 else -1.30
            losers = [
                p
                for p in self.live_positions
                if p["pnl_usd"] < prune_thresh
                and (
                    now_ts - self.closed_tickets_cooldown.get(p["ticket"], 0.0) >= 10.0
                )
            ]
            # 1b. Smart Drawdown Pruning: csak ha Egyedi SL > 0 (0.0 esetén szúrásra ne vágjon ki vesztest!)
            if (
                not self._is_duelist_sole_ctrl()
                and self.copilot_cfg.sl_per_001 > 0
                and losers
                and self.open_positions_count >= 5
            ):
                worst = min(losers, key=lambda x: x["pnl_usd"])
                # Ne vágjunk BUY-t közvetlenül SSL_SWEEP után (mert átlag +$5.45-öt pattan!)
                if not (worst["type"] == "BUY" and has_ssl_sweep):
                    need_bank = abs(worst["pnl_usd"]) + (
                        0.25 if self.open_positions_count >= 9 else 0.50
                    )
                    if self.realized_grid_bank >= need_bank:
                        wtk = worst["ticket"]
                        self.send_ea_command(f"CLOSE_POS|{wtk}")
                        self.closed_tickets_cooldown[wtk] = now_ts
                        self.realized_grid_bank = round(
                            self.realized_grid_bank - abs(worst["pnl_usd"]), 2
                        )
                        actions_taken.append(
                            f"PRUNE_LOSER_{worst['type']}#{wtk}(${worst['pnl_usd']:.2f})"
                        )
                        logger.info(
                            f"✂️ [SMART PRUNE] Beragadt {worst['type']} #{wtk} @ {worst['price']:.2f} (${worst['pnl_usd']:.2f}) "
                            f"kivágva a nyereségbankból! Maradt Bank: ${self.realized_grid_bank:.2f}"
                        )

            # 1b-extra. Sáv-zsugorítás (Range-Shrinker): ha az algo 65$ fölé feszíti a nyitott sávot,
            # a nyereségbankból azonnal kivágjuk a legtávolabbi beragadt pozíciót!
            shrink_limit = 65.0 if is_btc else 2.8
            if (
                not self._is_duelist_sole_ctrl()
                and self.copilot_cfg.sl_per_001 > 0
                and len(self.live_positions) >= 3
            ):
                all_px_s = [p["price"] for p in self.live_positions]
                cur_arena_w = max(all_px_s) - min(all_px_s)
                if cur_arena_w > shrink_limit:
                    far_losers = [
                        p
                        for p in self.live_positions
                        if p["pnl_usd"] < 0.0
                        and (
                            now_ts - self.closed_tickets_cooldown.get(p["ticket"], 0.0)
                            >= 10.0
                        )
                    ]
                    if far_losers:
                        farthest = max(
                            far_losers, key=lambda x: abs(x["price"] - curr_p)
                        )
                        need_b = abs(farthest["pnl_usd"]) + 0.15
                        if self.realized_grid_bank >= need_b:
                            ftk = farthest["ticket"]
                            self.send_ea_command(f"CLOSE_POS|{ftk}")
                            self.closed_tickets_cooldown[ftk] = now_ts
                            self.realized_grid_bank = round(
                                self.realized_grid_bank - abs(farthest["pnl_usd"]), 2
                            )
                            actions_taken.append(
                                f"SHRINK_RANGE_{farthest['type']}#{ftk}(${farthest['pnl_usd']:.2f})"
                            )
                            logger.info(
                                f"📏 [SÁV-ZSUGORÍTÁS] Sáv={cur_arena_w:.1f}$ > {shrink_limit:.0f}$ → legszélső {farthest['type']} #{ftk} "
                                f"(${farthest['pnl_usd']:.2f}) kivágva a bankból! Maradt Bank: ${self.realized_grid_bank:.2f}"
                            )

            # 2. Kétgyűrűs Küzdőtér (Több-rétegű, nagy variabilitású pending háló, max távolság = 75$)
            # Statisztikailag igazolt (p < 1e-7): |BUY - SELL| <= 1 és alacsony open_pos (<= 8) tartása!
            trail_dist = (
                random.uniform(62.0, 75.0) if is_btc else random.uniform(2.6, 3.2)
            )
            # Max nyitott pozíció a Copilot Panelről + automatikus kis-számla ($100) védelmi sapka
            max_total_pos = max(1, int(self.copilot_cfg.max_pos))
            if 0 < self.account_equity <= 300.0:
                max_total_pos = min(max_total_pos, 4)
            max_side_pos = max(1, (max_total_pos + 1) // 2)
            max_buy_pos = (
                max_side_pos
                if len(buys) <= len(sells)
                else max(1, max_side_pos - (1 if local_bias == "BEARISH" else 0))
            )
            max_sell_pos = (
                max_side_pos
                if len(sells) <= len(buys)
                else max(1, max_side_pos - (1 if local_bias == "BULLISH" else 0))
            )
            under_total_cap = self.open_positions_count < max_total_pos
            under_pend_cap = (self.open_positions_count + self.pending_orders_count) < (
                max_total_pos + 4
            )
            need_buy_pend = len(p_bl) == 0 and len(buys) <= len(sells) + 1
            need_sell_pend = len(p_sl) == 0 and len(sells) <= len(buys) + 1
            spike_shield = self._current_rl_state.get("regime", 0) == 1
            buy_behind = len(buys) < len(sells)
            sell_behind = len(sells) < len(buys)
            allow_more_buy = (
                under_total_cap
                and under_pend_cap
                and (
                    (buy_behind and len(buys) < max_total_pos)
                    or (
                        ((not spike_shield) or len(p_bl) == 0)
                        and (len(buys) < max_buy_pos or need_buy_pend)
                        and ((len(buys) - len(sells)) < 2)
                    )
                )
            )
            allow_more_sell = (
                under_total_cap
                and under_pend_cap
                and (
                    (sell_behind and len(sells) < max_total_pos)
                    or (
                        ((not spike_shield) or len(p_sl) == 0)
                        and (len(sells) < max_sell_pos or need_sell_pend)
                        and ((len(sells) - len(buys)) < 2)
                    )
                )
            )
            spd_m = max(0.5, float(self.copilot_cfg.speed_mult) * 2.0)
            wall_cooldown = (
                max(0.20, random.uniform(2.8, 5.5) / spd_m)
                if is_btc
                else max(6.0, random.uniform(9.0, 14.0) / min(1.5, spd_m))
            )
            trail_cooldown = max(0.20, random.uniform(2.5, 5.2) / spd_m)

            # Több-rétegű felső gyűrű (2-3 SELL_LIMIT nagy variabilitással: ~15-195$ sávban)
            # Copilot Pending-Geometria (panelről vezérelve: gyűrűk, távolság, lépésköz, vol-szorzó)
            px_sc = (
                (self.last_bid / 60000.0)
                if (is_btc and self.last_bid > 1000.0)
                else 1.0
            )
            _, _, cur_sig = (
                self.as_bait.compute_micro_kinematics()
                if self.strategy_mode == "as_bait"
                else (0.0, 0.0, 12.0 if is_btc else 0.65)
            )
            sig_ref = 12.0 if is_btc else (0.0005 if "EUR" in self.symbol else 0.65)
            vol_m = min(2.5, max(0.7, cur_sig / sig_ref))
            v_factor = 1.0 + self.copilot_cfg.pend_vol_mult * (vol_m - 1.0)
            opt_d_min = (
                self.copilot_cfg.pend_dist_min
                * px_sc
                * v_factor
                * float(getattr(self, "_auto_dist_mult", 1.0))
            )
            opt_step = (
                self.copilot_cfg.pend_ring_step
                * px_sc
                * v_factor
                * float(getattr(self, "_auto_dist_mult", 1.0))
            )
            rings_target = min(
                max(0, self.copilot_cfg.pend_rings),
                int(getattr(self, "_auto_rings", 4)),
            )
            if 0 < self.account_equity <= 300.0:
                rings_target = min(rings_target, 2)
            _duelist_sole_ctrl = self._is_duelist_sole_ctrl()
            allow_pend = (not _duelist_sole_ctrl) and self.copilot_cfg.entry_mode in (
                "pending_only",
                "hybrid",
            )
            if _duelist_sole_ctrl:
                allow_more_buy = False
                allow_more_sell = False
            c_bias_ring, c_conf_ring = self._get_directional_consensus()
            _mtf_b_r = self.mtf_drift.get("bias", "NEUTRAL")
            _mtf_s_r = float(self.mtf_drift.get("strength", 0.0))
            if _mtf_s_r >= 0.55 and _mtf_b_r in ("BULLISH", "BEARISH"):
                c_bias_ring = _mtf_b_r
                c_conf_ring = max(c_conf_ring, _mtf_s_r)
            strong_bull = c_bias_ring == "BULLISH" and (
                c_conf_ring >= 0.55 or self.balance_guard_active
            )
            strong_bear = c_bias_ring == "BEARISH" and (
                c_conf_ring >= 0.55 or self.balance_guard_active
            )
            sell_rings_target = (
                0
                if strong_bull
                else (
                    (1 if len(sells) == 0 else 0)
                    if c_bias_ring == "BULLISH"
                    else rings_target
                )
            )
            buy_rings_target = (
                0
                if strong_bear
                else (
                    (1 if len(buys) == 0 else 0)
                    if c_bias_ring == "BEARISH"
                    else rings_target
                )
            )

            if (
                allow_pend
                and getattr(self, "_gym_allow_new", True)
                and not getattr(self, "_hmm_block_new", False)
                and self.account_balance > 0.0
                and len(p_sl) < sell_rings_target
                and allow_more_sell
                and (now_ts - self.last_stop_wall_time >= wall_cooldown)
            ):
                r_lot = calc_tactical_lot("SELL", "OUTER_GUARD")
                need_cnt = sell_rings_target - len(p_sl)
                mstart_j = 1.0
                mstep_j = max(1.05, round(opt_step / max(1.0, opt_d_min) + 1.0, 2))
                dist_j = (
                    (opt_d_min * 1.45 if not is_btc else opt_d_min * 2.5)
                    if c_bias_ring == "BULLISH"
                    else (
                        opt_d_min
                        if (is_btc or self.copilot_cfg.entry_mode == "pending_only")
                        else max(0.75, opt_d_min)
                    )
                )
                if self.copilot_cfg.entry_mode == "pending_only":
                    dist_j = max(dist_j, 25.0 if is_btc else 2.50)
                if self._redeploy_from_reserve_pool(
                    "SELL_LIMIT", self.last_ask + dist_j, now_ts
                ):
                    self.last_stop_wall_time = now_ts
                    actions_taken.append("POOL_REDEPLOY_SELL_LIMIT")
                else:
                    self.send_ea_command("SET_MODE|LIMIT")
                    time.sleep(0.03)
                    self.send_ea_command("SET_ENTRY|PENDING")
                    time.sleep(0.03)
                    self.send_ea_command(
                        self._format_set_params(r_lot, need_cnt, dist_j, opt_step)
                    )
                    time.sleep(0.03)
                    self.send_ea_command(f"FIREGRID|SELL|{r_lot:.2f}")
                    self.last_stop_wall_time = now_ts
                    actions_taken.append(f"OUTER_SELL_LIMIT_{need_cnt}({r_lot:.2f})")
                    logger.info(
                        f"🧱 [COPILOT GYŰRŰ FENT] {need_cnt} SELL_LIMIT ({r_lot:.2f} lot, dist≈{dist_j:.1f}$, step≈{opt_step:.1f}$, bias={c_bias_ring}) {self.last_ask:.2f} fölé!"
                    )

            # Vész-ellenlépés (Bunkerharcos Hedge): ha az egyik oldal fedezetlenül elúszott (-$3.00+, 0 ellenoldal, és az MTF irány is támogatja), azonnali ellenirányú nyitás!
            _last_em_hedge = getattr(self, "_last_emergency_hedge_ts", 0.0)
            _em_max_pos = max(2, int(getattr(self.copilot_cfg, "max_pos", 8) or 8))
            if (
                self.copilot_cfg.trading_enabled
                and not _duelist_sole_ctrl
                and self.account_balance > 0.0
                and not getattr(self, "_hmm_block_new", False)
                and (now_ts - _last_em_hedge >= 30.0)
                and self.open_positions_count < _em_max_pos
            ):
                _em_lot = round(max(0.01, float(self.copilot_cfg.lot_min)), 2)
                if (
                    len(sells) >= 1
                    and len(buys) == 0
                    and (
                        (len(sells) >= 3 and self.total_pos_profit <= -8.0)
                        or self.total_pos_profit <= -3.0
                    )
                    and (
                        c_bias_ring == "BULLISH"
                        or self.mtf_drift.get("bias") == "BULLISH"
                    )
                ):
                    self.send_ea_command(f"MARKET_BUY|{_em_lot:.2f}")
                    self._last_emergency_hedge_ts = now_ts
                    actions_taken.append(f"BUNKER_COUNTER_BUY({_em_lot:.2f})")
                    logger.warning(
                        f"🛡️⚔️ [BUNKER ELLENLÉPÉS] {len(sells)} fedezetlen vesztő SELL (TotPL=${self.total_pos_profit:+.2f}) ellen azonnali MARKET_BUY ({_em_lot:.2f} lot)!"
                    )
                elif (
                    len(buys) >= 1
                    and len(sells) == 0
                    and (
                        (len(buys) >= 3 and self.total_pos_profit <= -8.0)
                        or self.total_pos_profit <= -3.0
                    )
                    and (
                        c_bias_ring == "BEARISH"
                        or self.mtf_drift.get("bias") == "BEARISH"
                    )
                ):
                    self.send_ea_command(f"MARKET_SELL|{_em_lot:.2f}")
                    self._last_emergency_hedge_ts = now_ts
                    actions_taken.append(f"BUNKER_COUNTER_SELL({_em_lot:.2f})")
                    logger.warning(
                        f"🛡️⚔️ [BUNKER ELLENLÉPÉS] {len(buys)} fedezetlen vesztő BUY (TotPL=${self.total_pos_profit:+.2f}) ellen azonnali MARKET_SELL ({_em_lot:.2f} lot)!"
                    )
                elif (
                    len(buys) >= 1
                    and len(buys) == len(sells)
                    and len(buys) <= 2
                    and self.total_pos_profit <= -1.20
                    and c_bias_ring in ("BULLISH", "BEARISH")
                    and c_conf_ring >= 0.45
                    and self.copilot_cfg.entry_mode != "pending_only"
                    and (
                        now_ts - getattr(self, "_last_stalemate_break_ts", 0.0) >= 45.0
                    )
                ):
                    _sb_dir = "BUY" if c_bias_ring == "BULLISH" else "SELL"
                    self.send_ea_command(f"MARKET_{_sb_dir}|{_em_lot:.2f}")
                    self._last_stalemate_break_ts = now_ts
                    actions_taken.append(f"STALEMATE_BREAK_{_sb_dir}({_em_lot:.2f})")
                    logger.info(
                        f"⚡ [PATTHELYZET-TÖRŐ] {len(buys)}v{len(sells)} zár (TotPL=${self.total_pos_profit:+.2f}) + {c_bias_ring} ({c_conf_ring * 100:.0f}%) → MARKET_{_sb_dir} ({_em_lot:.2f} lot)!"
                    )

            if (
                allow_pend
                and getattr(self, "_gym_allow_new", True)
                and not getattr(self, "_hmm_block_new", False)
                and self.account_balance > 0.0
                and len(p_bl) < buy_rings_target
                and allow_more_buy
                and (now_ts - self.last_stop_wall_time >= wall_cooldown)
            ):
                r_lot = calc_tactical_lot("BUY", "OUTER_GUARD")
                need_cnt = buy_rings_target - len(p_bl)
                mstart_j = 1.0
                mstep_j = max(1.05, round(opt_step / max(1.0, opt_d_min) + 1.0, 2))
                dist_j = (
                    (opt_d_min * 1.45 if not is_btc else opt_d_min * 2.5)
                    if c_bias_ring == "BEARISH"
                    else (
                        opt_d_min
                        if (is_btc or self.copilot_cfg.entry_mode == "pending_only")
                        else max(0.75, opt_d_min)
                    )
                )
                if self.copilot_cfg.entry_mode == "pending_only":
                    dist_j = max(dist_j, 25.0 if is_btc else 2.50)
                if self._redeploy_from_reserve_pool(
                    "BUY_LIMIT", self.last_bid - dist_j, now_ts
                ):
                    self.last_stop_wall_time = now_ts
                    actions_taken.append("POOL_REDEPLOY_BUY_LIMIT")
                else:
                    self.send_ea_command("SET_MODE|LIMIT")
                    time.sleep(0.03)
                    self.send_ea_command("SET_ENTRY|PENDING")
                    time.sleep(0.03)
                    self.send_ea_command(
                        self._format_set_params(r_lot, need_cnt, dist_j, opt_step)
                    )
                    time.sleep(0.03)
                    self.send_ea_command(f"FIREGRID|BUY|{r_lot:.2f}")
                    self.last_stop_wall_time = now_ts
                    actions_taken.append(f"OUTER_BUY_LIMIT_{need_cnt}({r_lot:.2f})")
                    logger.info(
                        f"🧱 [KÜLSŐ GYŰRŰ LENT] {need_cnt} változó BUY_LIMIT ({r_lot:.2f} lot, dist≈{dist_j:.1f}$, bias={c_bias_ring}) lerakva {self.last_bid:.2f} alá!"
                    )

            # Kitörés-fogó STOP gyűrűk (irány-konszenzussal + PPO allow_new-val védve!)
            if (
                getattr(self, "_gym_allow_new", True)
                and not getattr(self, "_hmm_block_new", False)
                and self.account_balance > 0.0
                and (c_bias_ring != "BEARISH" or len(sells) - len(buys) >= 3)
                and (
                    len(sells) >= len(buys)
                    or (c_bias_ring == "BULLISH" and has_ssl_sweep)
                )
                and len(p_bs) < 2
                and allow_more_buy
                and (now_ts - self.last_stop_wall_time >= wall_cooldown)
            ):
                d_lot = calc_tactical_lot(
                    "BUY", "BALANCE" if len(sells) - len(buys) >= 2 else "SWEEP"
                )
                need_bs = 2 - len(p_bs)
                mstart_s = random.uniform(0.85, 1.50)
                mstep_s = random.uniform(1.35, 2.30)
                dist_s = (
                    random.uniform(
                        25.0 if self.copilot_cfg.entry_mode == "pending_only" else 22.0,
                        58.0,
                    )
                    if is_btc
                    else (
                        max(1.40, opt_d_min)
                        if self.copilot_cfg.entry_mode == "pending_only"
                        else random.uniform(0.85, 1.65)
                    )
                )
                self.send_ea_command("SET_MODE|STOP")
                time.sleep(0.03)
                self.send_ea_command("SET_ENTRY|PENDING")
                time.sleep(0.03)
                self.send_ea_command(
                    self._format_set_params(d_lot, need_bs, dist_s, opt_step)
                )
                time.sleep(0.03)
                if self.send_ea_command(f"FIREGRID|BUY|{d_lot:.2f}"):
                    self.last_stop_wall_time = now_ts
                    actions_taken.append(f"OUTER_BUY_STOP_{need_bs}({d_lot:.2f})")
                    logger.info(
                        f"🛡️ [KITÖRÉS-FOGÓ FENT] {need_bs} változó BUY_STOP ({d_lot:.2f} lot, dist≈{dist_s:.1f}$) lerakva {self.last_ask:.2f} fölé!"
                    )

            if (
                getattr(self, "_gym_allow_new", True)
                and not getattr(self, "_hmm_block_new", False)
                and self.account_balance > 0.0
                and (c_bias_ring != "BULLISH" or len(buys) - len(sells) >= 3)
                and (
                    len(buys) >= len(sells)
                    or (c_bias_ring == "BEARISH" and not has_ssl_sweep)
                )
                and len(p_ss) < 2
                and allow_more_sell
                and (now_ts - self.last_stop_wall_time >= wall_cooldown)
            ):
                d_lot = calc_tactical_lot(
                    "SELL", "BALANCE" if len(buys) - len(sells) >= 2 else "BIAS"
                )
                need_ss = 2 - len(p_ss)
                mstart_s = random.uniform(0.85, 1.50)
                mstep_s = random.uniform(1.35, 2.30)
                dist_s = (
                    random.uniform(
                        25.0 if self.copilot_cfg.entry_mode == "pending_only" else 22.0,
                        58.0,
                    )
                    if is_btc
                    else (
                        max(1.40, opt_d_min)
                        if self.copilot_cfg.entry_mode == "pending_only"
                        else random.uniform(0.85, 1.65)
                    )
                )
                self.send_ea_command("SET_MODE|STOP")
                time.sleep(0.03)
                self.send_ea_command("SET_ENTRY|PENDING")
                time.sleep(0.03)
                self.send_ea_command(
                    self._format_set_params(d_lot, need_ss, dist_s, opt_step)
                )
                time.sleep(0.03)
                self.send_ea_command(f"FIREGRID|SELL|{d_lot:.2f}")
                self.last_stop_wall_time = now_ts
                actions_taken.append(f"OUTER_SELL_STOP_{need_ss}({d_lot:.2f})")
                logger.info(
                    f"🛡️ [KITÖRÉS-FOGÓ LENT] {need_ss} változó SELL_STOP ({d_lot:.2f} lot, dist≈{dist_s:.1f}$) lerakva {self.last_bid:.2f} alá!"
                )

            # Folyamatos jitterelt pending visszahúzás (as_bait módban az AvellanedaBaitEngine kezeli egyedül -> nincs ping-pong MODIFY!)
            if self.strategy_mode != "as_bait" and (
                now_ts - self.last_trail_time >= trail_cooldown
            ):
                if p_sl:
                    highest_sl = max(p_sl, key=lambda o: o["price"])
                    if highest_sl["price"] > self.last_ask + trail_dist:
                        target_j = (
                            random.uniform(14.0, 52.0)
                            if is_btc
                            else random.uniform(0.60, 2.2)
                        )
                        new_p = round(self.last_ask + target_j, 2)
                        self.send_ea_command(
                            f"MODIFY|{highest_sl['ticket']}|{new_p:.2f}"
                        )
                        self.last_trail_time = now_ts
                        actions_taken.append(
                            f"TRAIL_SELL_LIMIT#{highest_sl['ticket']}->{new_p:.2f}"
                        )
                        logger.info(
                            f"🚜 [FOLYAMATOS PRÉS] SELL_LIMIT #{highest_sl['ticket']} behúzva (+{target_j:.1f}$): {highest_sl['price']:.2f} ➔ {new_p:.2f}"
                        )

                if p_bl:
                    lowest_bl = min(p_bl, key=lambda o: o["price"])
                    if lowest_bl["price"] < self.last_bid - trail_dist:
                        target_j = (
                            random.uniform(14.0, 52.0)
                            if is_btc
                            else random.uniform(0.60, 2.2)
                        )
                        new_p = round(self.last_bid - target_j, 2)
                        self.send_ea_command(
                            f"MODIFY|{lowest_bl['ticket']}|{new_p:.2f}"
                        )
                        self.last_trail_time = now_ts
                        actions_taken.append(
                            f"TRAIL_BUY_LIMIT#{lowest_bl['ticket']}->{new_p:.2f}"
                        )
                        logger.info(
                            f"🚜 [FOLYAMATOS PRÉS] BUY_LIMIT #{lowest_bl['ticket']} behúzva (-{target_j:.1f}$): {lowest_bl['price']:.2f} ➔ {new_p:.2f}"
                        )

                if p_bs:
                    highest_bs = max(p_bs, key=lambda o: o["price"])
                    if highest_bs["price"] > self.last_ask + trail_dist:
                        target_j = (
                            random.uniform(16.0, 58.0)
                            if is_btc
                            else random.uniform(0.70, 2.4)
                        )
                        new_p = round(self.last_ask + target_j, 2)
                        self.send_ea_command(
                            f"MODIFY|{highest_bs['ticket']}|{new_p:.2f}"
                        )
                        self.last_trail_time = now_ts
                        actions_taken.append(
                            f"TRAIL_BUY_STOP#{highest_bs['ticket']}->{new_p:.2f}"
                        )
                        logger.info(
                            f"🚜 [FOLYAMATOS PRÉS] BUY_STOP #{highest_bs['ticket']} behúzva (+{target_j:.1f}$): {highest_bs['price']:.2f} ➔ {new_p:.2f}"
                        )

                if p_ss:
                    lowest_ss = min(p_ss, key=lambda o: o["price"])
                    if lowest_ss["price"] < self.last_bid - trail_dist:
                        target_j = (
                            random.uniform(16.0, 58.0)
                            if is_btc
                            else random.uniform(0.70, 2.4)
                        )
                        new_p = round(self.last_bid - target_j, 2)
                        self.send_ea_command(
                            f"MODIFY|{lowest_ss['ticket']}|{new_p:.2f}"
                        )
                        self.last_trail_time = now_ts
                        actions_taken.append(
                            f"TRAIL_SELL_STOP#{lowest_ss['ticket']}->{new_p:.2f}"
                        )
                        logger.info(
                            f"🚜 [FOLYAMATOS PRÉS] SELL_STOP #{lowest_ss['ticket']} behúzva (-{target_j:.1f}$): {lowest_ss['price']:.2f} ➔ {new_p:.2f}"
                        )

            # 2b. Automatikus Grid Utántöltés & Készlet-Kiegyensúlyozó Hedge (Inventory Balance)
            _allow_new_g = bool(getattr(self, "_gym_allow_new", True)) and (
                not bool(getattr(self, "_hmm_block_new", False))
            )
            _veto_c_g = bool(self.mcts_decision.get("veto_counter", False))
            _mtf_b_g = self.mtf_drift.get("bias", "NEUTRAL")
            _rep_dist = (
                28.0
                if is_btc
                else (
                    0.00040
                    if "EUR" in self.symbol
                    else max(0.75, float(self.copilot_cfg.pend_dist_min))
                )
            )
            if (
                not _duelist_sole_ctrl
                and not getattr(self, "_hmm_block_new", False)
                and self.open_positions_count < max_total_pos
                and (len(buys) - len(sells) >= 2 and buy_pl <= -3.0)
                and len(p_sl) == 0
                and len(p_ss) == 0
                and len(sells) < max_side_pos
                and (now_ts - self.last_stop_wall_time >= 20.0)
            ):
                b_lot = calc_tactical_lot("SELL", "BALANCE")
                self.send_ea_command("SET_MODE|LIMIT")
                time.sleep(0.03)
                self.send_ea_command("SET_ENTRY|PENDING")
                time.sleep(0.03)
                self.send_ea_command(self._format_set_params(b_lot, 2, _rep_dist, 1.20))
                time.sleep(0.03)
                self.send_ea_command(f"FIREGRID|SELL|{b_lot:.2f}")
                time.sleep(0.04)
                self.send_ea_command("SET_MODE|STOP")
                time.sleep(0.03)
                self.send_ea_command("SET_ENTRY|PENDING")
                time.sleep(0.03)
                self.send_ea_command(
                    self._format_set_params(b_lot, 1, _rep_dist + 0.60, 1.20)
                )
                time.sleep(0.03)
                self.send_ea_command(f"FIREGRID|SELL|{b_lot:.2f}")
                self.last_stop_wall_time = now_ts
                actions_taken.append(f"BALANCE_HEDGE_SELL_2L_1S({b_lot:.2f})")
                logger.info(
                    f"⚖️ [KÉSZLET EGYENSÚLY] BUY:{len(buys)}db(${buy_pl:.2f}) vs SELL:{len(sells)}db → "
                    f"2 SELL_LIMIT + 1 SELL_STOP ({b_lot:.2f} lot, dist={_rep_dist:.2f}$) lerakva az esés ellen!"
                )
            elif (
                not _duelist_sole_ctrl
                and not getattr(self, "_hmm_block_new", False)
                and self.open_positions_count < max_total_pos
                and (len(sells) - len(buys) >= 2 and sell_pl <= -3.0)
                and len(p_bl) == 0
                and len(p_bs) == 0
                and len(buys) < max_side_pos
                and (now_ts - self.last_stop_wall_time >= 20.0)
            ):
                b_lot = calc_tactical_lot("BUY", "BALANCE")
                self.send_ea_command("SET_MODE|LIMIT")
                time.sleep(0.03)
                self.send_ea_command("SET_ENTRY|PENDING")
                time.sleep(0.03)
                self.send_ea_command(self._format_set_params(b_lot, 2, _rep_dist, 1.20))
                time.sleep(0.03)
                self.send_ea_command(f"FIREGRID|BUY|{b_lot:.2f}")
                time.sleep(0.04)
                self.send_ea_command("SET_MODE|STOP")
                time.sleep(0.03)
                self.send_ea_command("SET_ENTRY|PENDING")
                time.sleep(0.03)
                self.send_ea_command(
                    self._format_set_params(b_lot, 1, _rep_dist + 0.60, 1.20)
                )
                time.sleep(0.03)
                self.send_ea_command(f"FIREGRID|BUY|{b_lot:.2f}")
                self.last_stop_wall_time = now_ts
                actions_taken.append(f"BALANCE_HEDGE_BUY_2L_1S({b_lot:.2f})")
                logger.info(
                    f"⚖️ [KÉSZLET EGYENSÚLY] SELL:{len(sells)}db(${sell_pl:.2f}) vs BUY:{len(buys)}db → "
                    f"2 BUY_LIMIT + 1 BUY_STOP ({b_lot:.2f} lot, dist={_rep_dist:.2f}$) lerakva az emelkedés ellen!"
                )
            elif (
                not _duelist_sole_ctrl
                and _allow_new_g
                and not (_veto_c_g and _mtf_b_g == "BEARISH")
                and self.open_positions_count < max_total_pos
                and len(p_bl) == 0
                and len(buys) <= min(3, max_side_pos - 1)
                and (now_ts - self.last_stop_wall_time >= 30.0)
            ):
                r_lot = calc_tactical_lot("BUY", "REPLENISH")
                self.send_ea_command("SET_MODE|LIMIT")
                time.sleep(0.04)
                self.send_ea_command("SET_ENTRY|PENDING")
                time.sleep(0.04)
                self.send_ea_command(self._format_set_params(r_lot, 2, _rep_dist, 1.20))
                time.sleep(0.04)
                self.send_ea_command(f"FIREGRID|BUY|{r_lot:.2f}")
                self.last_stop_wall_time = now_ts
                actions_taken.append(f"REPLENISH_2_BUY_LIMIT({r_lot:.2f})")
                logger.info(
                    f"🔄 [GRID UTÁNTÖLTÉS] BUY limit üres → 2 BUY_LIMIT ({r_lot:.2f} lot, dist={_rep_dist:.2f}$) lerakva ({self.last_bid:.2f} alá)!"
                )
            elif (
                not _duelist_sole_ctrl
                and _allow_new_g
                and not (_veto_c_g and _mtf_b_g == "BULLISH")
                and self.open_positions_count < max_total_pos
                and len(p_sl) == 0
                and len(sells) <= min(3, max_side_pos - 1)
                and (now_ts - self.last_stop_wall_time >= 30.0)
            ):
                r_lot = calc_tactical_lot("SELL", "REPLENISH")
                self.send_ea_command("SET_MODE|LIMIT")
                time.sleep(0.04)
                self.send_ea_command("SET_ENTRY|PENDING")
                time.sleep(0.04)
                self.send_ea_command(self._format_set_params(r_lot, 2, _rep_dist, 1.20))
                time.sleep(0.04)
                self.send_ea_command(f"FIREGRID|SELL|{r_lot:.2f}")
                self.last_stop_wall_time = now_ts
                actions_taken.append(f"REPLENISH_2_SELL_LIMIT({r_lot:.2f})")
                logger.info(
                    f"🔄 [GRID UTÁNTÖLTÉS] SELL limit üres → 2 SELL_LIMIT ({r_lot:.2f} lot, dist={_rep_dist:.2f}$) lerakva ({self.last_ask:.2f} fölé)!"
                )

            # 2c. Dead-Zone Anti-Rest Strike: Ha az ár beállt a két tábor közé és nincs KÖZELI Limit, üssük meg!
            _has_near_bl = any(
                abs(self.last_bid - float(o.get("price", 0.0)))
                <= (20.0 if is_btc else 1.20)
                for o in p_bl
            )
            _has_near_sl = any(
                abs(float(o.get("price", 0.0)) - self.last_ask)
                <= (20.0 if is_btc else 1.20)
                for o in p_sl
            )
            if (
                not _duelist_sole_ctrl
                and _allow_new_g
                and self.open_positions_count < max_total_pos
                and buys
                and sells
                and (not _has_near_bl)
                and (not _has_near_sl)
                and (now_ts - self.last_stop_wall_time >= 20.0)
            ):
                lowest_buy = min(p["price"] for p in buys)
                highest_sell = max(p["price"] for p in sells)
                dz_buffer = 18.0 if is_btc else 0.80
                if (lowest_buy - highest_sell) > (2.5 * dz_buffer) and (
                    highest_sell + dz_buffer
                ) < curr_p < (lowest_buy - dz_buffer):
                    # Ha a középzónában pihen az algo, tegyünk rá szűk kétoldali harapófogót + üssünk a KISEBB létszámú (kiegyensúlyozó) irányba!
                    if len(buys) > len(sells):
                        strike_dir = "SELL"
                    elif len(sells) > len(buys):
                        strike_dir = "BUY"
                    else:
                        strike_dir = (
                            "BUY"
                            if (has_ssl_sweep or local_bias == "BULLISH")
                            else "SELL"
                        )
                    s_lot = calc_tactical_lot(strike_dir, "STRIKE")
                    if self.copilot_cfg.entry_mode != "pending_only" and (
                        (strike_dir == "BUY" and len(buys) < max_side_pos)
                        or (strike_dir == "SELL" and len(sells) < max_side_pos)
                    ):
                        self.send_ea_command(f"MARKET_{strike_dir}|{s_lot:.2f}")
                        time.sleep(0.04)
                    if len(buys) < max_side_pos:
                        self.send_ea_command("SET_MODE|LIMIT")
                        time.sleep(0.03)
                        self.send_ea_command("SET_ENTRY|PENDING")
                        time.sleep(0.03)
                        self.send_ea_command(
                            self._format_set_params(self.lot_size, 1, _rep_dist, 1.20)
                        )
                        time.sleep(0.03)
                        self.send_ea_command(f"FIREGRID|BUY|{self.lot_size:.2f}")
                    if len(sells) < max_side_pos:
                        self.send_ea_command("SET_MODE|LIMIT")
                        time.sleep(0.03)
                        self.send_ea_command("SET_ENTRY|PENDING")
                        time.sleep(0.03)
                        self.send_ea_command(
                            self._format_set_params(self.lot_size, 1, _rep_dist, 1.20)
                        )
                        time.sleep(0.03)
                        self.send_ea_command(f"FIREGRID|SELL|{self.lot_size:.2f}")
                    self.last_stop_wall_time = now_ts
                    actions_taken.append(f"DEADZONE_STRIKE_{strike_dir}")
                    logger.info(
                        f"⚡ [DEAD-ZONE STRIKE] Ár a két tábor között ({highest_sell:.2f} .. {lowest_buy:.2f}) → "
                        f"Piaci {strike_dir} ütés + szűk kétoldali harapófogó lerakva!"
                    )

            # 3. Részletes CSV és konzol elemző naplózás 5 másodpercenként (vagy ha akció történt)
            if actions_taken or (now_ts - self.last_signal_time >= 5.0):
                self.last_signal_time = now_ts
                act_str = ";".join(actions_taken) if actions_taken else "MONITOR"
                pos_detail = ", ".join(
                    [
                        f"{p['type']}#{p['ticket']}@{p['price']:.2f}(${p['pnl_usd']:+.2f})"
                        for p in self.live_positions
                    ]
                )
                logger.info(
                    f"📊 [GRID ANALYTICS] {self.symbol} Bid:{self.last_bid:.2f} Ask:{self.last_ask:.2f} Spr:{self.spread:.2f} | "
                    f"Bias:{local_bias} EQ:{eq_lvl:.2f} Sweep:{sweep_desc} | "
                    f"BUY:{len(buys)}db(${buy_pl:+.2f}) SELL:{len(sells)}db(${sell_pl:+.2f}) TotPL:${self.total_pos_profit:+.2f} | "
                    f"Pend[BL:{len(p_bl)} SL:{len(p_sl)} BS:{len(p_bs)} SS:{len(p_ss)}] | EQ:${self.account_equity:,.2f} | Act:{act_str}"
                )
                if pos_detail:
                    logger.info(f"   📌 Pozíciók: {pos_detail}")

                try:
                    os.makedirs(os.path.dirname(self.analytics_csv), exist_ok=True)
                    write_hdr = not os.path.exists(self.analytics_csv)
                    with open(self.analytics_csv, "a", encoding="utf-8") as cf:
                        if write_hdr:
                            cf.write(
                                "timestamp,symbol,bid,ask,spread,bias,eq_level,floor,ceiling,sweep_zone,buy_count,buy_pl,sell_count,sell_pl,total_pl,equity,pend_bl,pend_sl,pend_bs,pend_ss,actions\n"
                            )
                        ts_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        cf.write(
                            f"{ts_iso},{self.symbol},{self.last_bid:.2f},{self.last_ask:.2f},{self.spread:.2f},"
                            f'{local_bias},{eq_lvl:.2f},{nearest_floor:.2f},{nearest_ceiling:.2f},"{sweep_desc}",'
                            f"{len(buys)},{buy_pl:.2f},{len(sells)},{sell_pl:.2f},{self.total_pos_profit:.2f},"
                            f'{self.account_equity:.2f},{len(p_bl)},{len(p_sl)},{len(p_bs)},{len(p_ss)},"{act_str}"\n'
                        )
                except Exception as csv_err:
                    logger.error(f"CSV log hiba: {csv_err}")
            return

        signal = None
        setup_name = None
        sl_price = None
        tp_price = None
        target_desc = ""

        # Éjszakai / instrumentum specifikus kockázat szűrő
        is_btc = "BTC" in self.symbol
        now_hour = datetime.now(UTC).hour
        is_night = now_hour >= 21 or now_hour < 6
        if is_btc:
            max_allowed_risk = 180.0
            fallback_risk = 35.0
            max_sweep_dist = 40.0
        else:
            max_allowed_risk = 2.50 if is_night else 3.80
            fallback_risk = 1.50
            max_sweep_dist = 1.50

        # Dinamikus cél és stop kalkulátor (Scalp aszimmetria & Zóna méret korlát)
        def calc_targets(dir_choice, sl_raw, fallback_risk=fallback_risk):
            if dir_choice == "BUY":
                sl_val = sl_raw
                r_val = max(curr_p - sl_val, fallback_risk)
                if r_val > max_allowed_risk:
                    logger.info(
                        f"🚫 SETUP ELDOBVA: Túl tág zóna (Kockázat=${r_val:.2f} > Max=${max_allowed_risk:.2f}). Éjszaka ilyen zónát esélytelen ledolgozni."
                    )
                    return None, None, 0.0, ""

                scalp_target = curr_p + (r_val * 2.0)
                # Csak akkor használjuk a makro mennyezetet, ha ésszerű távolságra van (1.5R és 2.5R között)
                if (
                    nearest_ceiling > curr_p
                    and (nearest_ceiling - curr_p) <= (r_val * 2.5)
                    and (nearest_ceiling - curr_p) >= (r_val * 1.5)
                ):
                    tp_val = nearest_ceiling
                    desc = f"H1 Mennyezet ({tp_val:.2f})"
                else:
                    tp_val = scalp_target
                    desc = f"Scalp TP +{r_val * 2.0:.2f} (+2.0R)"
                return sl_val, tp_val, r_val, desc
            else:
                sl_val = sl_raw
                r_val = max(sl_val - curr_p, fallback_risk)
                if r_val > max_allowed_risk:
                    logger.info(
                        f"🚫 SETUP ELDOBVA: Túl tág zóna (Kockázat=${r_val:.2f} > Max=${max_allowed_risk:.2f}). Éjszaka ilyen zónát esélytelen ledolgozni."
                    )
                    return None, None, 0.0, ""

                scalp_target = curr_p - (r_val * 2.0)
                # Csak akkor használjuk a makro padlót, ha ésszerű távolságra van (1.5R és 2.5R között)
                if (
                    nearest_floor > 0
                    and nearest_floor < curr_p
                    and (curr_p - nearest_floor) <= (r_val * 2.5)
                    and (curr_p - nearest_floor) >= (r_val * 1.5)
                ):
                    tp_val = nearest_floor
                    desc = f"H1 Padló ({tp_val:.2f})"
                else:
                    tp_val = scalp_target
                    desc = f"Scalp TP -{r_val * 2.0:.2f} (+2.0R)"
                return sl_val, tp_val, r_val, desc

        # ── 1. A++ UNICORN ──
        if unicorns:
            latest_u = unicorns[-1]
            u_type = latest_u.get("type", "")
            u_top = float(latest_u.get("top", 0.0))
            u_bot = float(latest_u.get("bottom", 0.0))

            if (
                "BULLISH" in u_type
                and curr_p >= u_bot
                and curr_p <= (u_top + buffer_pts)
            ):
                res_sl, res_tp, _, r_desc = calc_targets("BUY", u_bot - buffer_pts)
                if res_sl and res_tp:
                    signal = "BUY"
                    setup_name = "UNICORN_BULL_A++"
                    sl_price, tp_price, target_desc = res_sl, res_tp, r_desc

            elif (
                "BEARISH" in u_type
                and curr_p <= u_top
                and curr_p >= (u_bot - buffer_pts)
            ):
                res_sl, res_tp, _, r_desc = calc_targets("SELL", u_top + buffer_pts)
                if res_sl and res_tp:
                    signal = "SELL"
                    setup_name = "UNICORN_BEAR_A++"
                    sl_price, tp_price, target_desc = res_sl, res_tp, r_desc

        # ── 2. A+ TURTLE SOUP LIQUIDITY SWEEP ──
        # KIZÁRÓLAG közvetlen visszatöréskor (< max_sweep_dist távolság a lesöpört szinttől)!
        # Nem engedjük, hogy 10-15 dollárral a szint felett lépjen be egy régi sweepre!
        if signal is None and sweeps:
            latest_sw = sweeps[-1]
            sw_type = latest_sw.get("type", "")
            sw_lvl = float(latest_sw.get("level", 0.0))
            sw_p = float(latest_sw.get("swept_price", sw_lvl))

            if (
                "SSL_SWEEP" in sw_type
                and curr_p > sw_lvl
                and (curr_p - sw_lvl) <= max_sweep_dist
            ):
                res_sl, res_tp, _, r_desc = calc_targets(
                    "BUY", min(sw_p, sw_lvl) - buffer_pts
                )
                if res_sl and res_tp:
                    signal = "BUY"
                    setup_name = "TURTLE_SOUP_SSL"
                    sl_price, tp_price, target_desc = res_sl, res_tp, r_desc

            elif (
                "BSL_SWEEP" in sw_type
                and curr_p < sw_lvl
                and (sw_lvl - curr_p) <= max_sweep_dist
            ):
                res_sl, res_tp, _, r_desc = calc_targets(
                    "SELL", max(sw_p, sw_lvl) + buffer_pts
                )
                if res_sl and res_tp:
                    signal = "SELL"
                    setup_name = "TURTLE_SOUP_BSL"
                    sl_price, tp_price, target_desc = res_sl, res_tp, r_desc

        # ── 3. A ORDER BLOCK RETEST ──
        if signal is None and obs:
            active_obs = [o for o in obs if o.get("is_active", True)]
            if active_obs:
                top_ob = active_obs[-1]
                ob_type = top_ob.get("type", "")
                ob_top = float(top_ob.get("top", 0.0))
                ob_bot = float(top_ob.get("bottom", 0.0))

                if (
                    ob_type == "BULLISH_OB"
                    and curr_p >= ob_bot
                    and curr_p <= (ob_top + buffer_pts)
                ):
                    res_sl, res_tp, _, r_desc = calc_targets("BUY", ob_bot - buffer_pts)
                    if res_sl and res_tp:
                        signal = "BUY"
                        setup_name = "INST_OB_BULL"
                        sl_price, tp_price, target_desc = res_sl, res_tp, r_desc

                elif (
                    ob_type == "BEARISH_OB"
                    and curr_p <= ob_top
                    and curr_p >= (ob_bot - buffer_pts)
                ):
                    res_sl, res_tp, _, r_desc = calc_targets(
                        "SELL", ob_top + buffer_pts
                    )
                    if res_sl and res_tp:
                        signal = "SELL"
                        setup_name = "INST_OB_BEAR"
                        sl_price, tp_price, target_desc = res_sl, res_tp, r_desc

        # ── 4. FAIR VALUE GAP (FVG) RETEST ──
        if signal is None and fvgs:
            active_fvgs = [f for f in fvgs if not f.get("filled", False)]
            if active_fvgs:
                latest_fvg = active_fvgs[-1]
                f_type = latest_fvg.get("type", "")
                f_top = float(latest_fvg.get("top", 0.0))
                f_bot = float(latest_fvg.get("bottom", 0.0))

                if (
                    f_type == "BULLISH_FVG"
                    and curr_p >= f_bot
                    and curr_p <= (f_top + buffer_pts)
                ):
                    res_sl, res_tp, _, r_desc = calc_targets("BUY", f_bot - buffer_pts)
                    if res_sl and res_tp:
                        signal = "BUY"
                        setup_name = "FVG_RETEST_BULL"
                        sl_price, tp_price, target_desc = res_sl, res_tp, r_desc

                elif (
                    f_type == "BEARISH_FVG"
                    and curr_p <= f_top
                    and curr_p >= (f_bot - buffer_pts)
                ):
                    res_sl, res_tp, _, r_desc = calc_targets("SELL", f_top + buffer_pts)
                    if res_sl and res_tp:
                        signal = "SELL"
                        setup_name = "FVG_RETEST_BEAR"
                        sl_price, tp_price, target_desc = res_sl, res_tp, r_desc

        # Pure SMC / Bulldozer végrehajtás és SL_ZONE/CEASE_FIRE kikapcsolva:
        # kizárólag a Copilot Panel (Avellaneda-Bait + Online RL) kezeli a nyitást/zárást.
        if False and signal and sl_price and tp_price:
            logger.info(
                f"🎯 PURE SMC SIGNAL: {setup_name} | Dir: {signal} | Price: {curr_p:.2f} | Zóna SL: {sl_price:.2f} | Célzóna TP: {tp_price:.2f} ({target_desc})"
            )

            # Intézményi RAG blueprint lekérése és naplózása
            try:
                bp = self.rag_connector.get_setup_blueprint(setup_name)
                logger.info(
                    f"📖 RAG Blueprint [{bp.get('setup')}]: {bp.get('entry_rule')}"
                )
            except Exception as e:
                logger.warning(f"RAG lekérdezés figyelmeztetés: {e}")

            if self.strategy_mode == "bulldozer":
                cmds = self.bulldozer.build_initial_clamp_commands(
                    direction=signal,
                    current_bid=self.last_bid,
                    current_ask=self.last_ask,
                    ob_fvg_level=sl_price,
                    swing_level=tp_price,
                )
                success = True
                for c in cmds:
                    ok = self.send_ea_command(c)
                    if not ok:
                        success = False
            else:
                cmd = f"MARKET_{signal}|{self.lot_size}"
                success = self.send_ea_command(cmd)

            if success:
                now_t = time.time()
                self.last_signal_time = now_t
                risk_val = abs(curr_p - sl_price)
                self.active_position = {
                    "direction": signal,
                    "setup": setup_name,
                    "open_price": curr_p,
                    "sl": round(sl_price, 2),
                    "tp": round(tp_price, 2),
                    "initial_risk": risk_val,
                    "lot": self.lot_size,
                    "strategy": self.strategy_mode,
                    "target_desc": target_desc,
                    "open_time": datetime.now().isoformat(),
                    "open_epoch": now_t,
                    "is_breakeven": False,
                    "bars_held": 0,
                    "mae_pts": 0.0,
                    "mfe_pts": 0.0,
                }
                self.daily_trades += 1
                self._save_state()

    def manage_active_position(self, bid: float, ask: float, now_ts: float):
        # Pure SMC / Bulldozer SL_ZONE & BREAKEVEN CEASE_FIRE kikapcsolva
        if self.active_position is not None:
            self.active_position = None
        return

        dir_ = pos["direction"]
        open_p = pos["open_price"]
        sl = pos["sl"]
        tp = pos["tp"]
        risk = pos["initial_risk"]
        curr_p = bid if dir_ == "BUY" else ask

        # Bulldozer toló-léptetés ellenőrzése
        if self.strategy_mode == "bulldozer":
            step_cmds = self.bulldozer.check_and_step_bulldozer(bid, ask)
            for sc in step_cmds:
                self.send_ea_command(sc)

        if dir_ == "BUY":
            gain = curr_p - open_p
            drop = open_p - curr_p
            pos["mfe_pts"] = max(pos.get("mfe_pts", 0.0), gain)
            pos["mae_pts"] = max(pos.get("mae_pts", 0.0), drop)

            # 1. Full TP vagy +1.9R azonnali leütés (Profitrealizálás)
            if curr_p >= tp or gain >= (1.9 * risk):
                logger.info(
                    f"🎯 PROFIT LEÜTVE: Gain={gain:.2f} (>=1.9R) vagy TP érintve ({tp:.2f})!"
                )
                self.close_all("TP_ZONE")
                return

            # 2. SL vagy BE elérése
            if curr_p <= sl:
                self.close_all(
                    "BREAKEVEN" if pos.get("is_breakeven", False) else "SL_ZONE"
                )
                return

            # 3. PROFIT LOCK SHIELD (+1.5R nyereségnél stop +0.9R tiszta profitba)
            if gain >= (1.5 * risk):
                lock_sl = round(open_p + (0.9 * risk), 2)
                if lock_sl > pos["sl"]:
                    pos["sl"] = lock_sl
                    logger.info(
                        f"💰 PROFIT LOCK (+1.5R): Stop áthúzva +0.9R garantált profitba (${pos['sl']:.2f})!"
                    )

            # 4. Breakeven Shield (+1.0R-nél stop a belépőre + spread)
            elif not pos.get("is_breakeven", False) and gain >= (
                self.be_trigger_r * risk
            ):
                pos["is_breakeven"] = True
                pos["sl"] = round(open_p + self.spread + 0.30, 2)
                logger.info(
                    f"🛡️ BREAKEVEN SHIELD: Stop Loss áthúzva védett szintre (${pos['sl']:.2f})!"
                )

        else:  # SELL
            gain = open_p - curr_p
            drop = curr_p - open_p
            pos["mfe_pts"] = max(pos.get("mfe_pts", 0.0), gain)
            pos["mae_pts"] = max(pos.get("mae_pts", 0.0), drop)

            # 1. Full TP vagy +1.9R azonnali leütés (Profitrealizálás)
            if curr_p <= tp or gain >= (1.9 * risk):
                logger.info(
                    f"🎯 PROFIT LEÜTVE: Gain={gain:.2f} (>=1.9R) vagy TP érintve ({tp:.2f})!"
                )
                self.close_all("TP_ZONE")
                return

            # 2. SL vagy BE elérése
            if curr_p >= sl:
                self.close_all(
                    "BREAKEVEN" if pos.get("is_breakeven", False) else "SL_ZONE"
                )
                return

            # 3. PROFIT LOCK SHIELD SELL (+1.5R nyereségnél stop +0.9R tiszta profitba)
            if gain >= (1.5 * risk):
                lock_sl = round(open_p - (0.9 * risk), 2)
                if lock_sl < pos["sl"]:
                    pos["sl"] = lock_sl
                    logger.info(
                        f"💰 PROFIT LOCK (+1.5R): Stop áthúzva +0.9R garantált profitba (${pos['sl']:.2f})!"
                    )

            # 4. Breakeven Shield SELL
            elif not pos.get("is_breakeven", False) and gain >= (
                self.be_trigger_r * risk
            ):
                pos["is_breakeven"] = True
                pos["sl"] = round(open_p - self.spread - 0.30, 2)
                logger.info(
                    f"🛡️ BREAKEVEN SHIELD: Stop Loss áthúzva védett szintre (${pos['sl']:.2f})!"
                )

    def _finalize_position(self, reason: str):
        pos = self.active_position
        if not pos:
            return
        exit_p = self.last_bid if pos["direction"] == "BUY" else self.last_ask
        dir_ = pos["direction"]
        open_p = pos["open_price"]
        pts = (
            (exit_p - open_p) - self.spread
            if dir_ == "BUY"
            else (open_p - exit_p) - self.spread
        )
        multiplier = 1.0 if "BTC" in self.symbol else 100.0
        pnl_usd = round(pts * self.lot_size * multiplier, 2)
        pnl_huf = round(pnl_usd * 385.0, 0)
        self.daily_pnl += pnl_usd

        if "SL_ZONE" in reason:
            self.consecutive_losses += 1
            self.last_loss_time = time.time()
            logger.info(
                f"⚠️ SL_ZONE regisztrálva. Egymást követő veszteségek: {self.consecutive_losses}"
            )
        elif (
            "TP_ZONE" in reason
            or "PROFIT" in reason
            or (pos.get("is_breakeven", False) and pnl_usd > 0)
        ):
            self.consecutive_losses = 0

        row = f"| #{self.daily_trades} | {dir_} | {pos.get('setup')} | {open_p:.2f} | {pos.get('sl'):.2f} | {pos.get('tp'):.2f} | {reason} | ${pnl_usd:+.2f} | {pnl_huf:+,.0f} HUF |\n"
        try:
            with open(SUMMARY_MD, "a", encoding="utf-8") as f:
                f.write(row)
        except Exception as e:
            logger.error(f"Error appending summary: {e}")

    def run(self):
        self.running = True
        logger.info(
            f"🚀 Indul az Autonóm Pure Structural SMC Robot Daemon ({self.symbol})..."
        )
        self.ctx = zmq.Context()
        self.sub_sock = self.ctx.socket(zmq.SUB)
        self.sub_sock.connect(f"tcp://127.0.0.1:{self.sub_port}")
        self.sub_sock.setsockopt_string(zmq.SUBSCRIBE, "")
        self.sub_sock.RCVTIMEO = 1000

        self.push_sock = self.ctx.socket(zmq.PUSH)
        self.push_sock.connect(f"tcp://127.0.0.1:{self.push_port}")
        logger.info("Connected to ZMQ 5557 SUB and 5558 PUSH")

        while self.running:
            try:
                msg = self.sub_sock.recv_string()
                if msg.startswith("HUD "):
                    data = json.loads(msg[4:])
                    self.process_tick(data)
                elif msg.startswith("TICK "):
                    data = json.loads(msg[5:])
                    self.process_tick(data)
            except zmq.Again:
                continue
            except Exception as e:
                logger.error(f"ZMQ recv loop error: {e}")
                time.sleep(0.1)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Autonomous SMC Trader with Bulldozer Squeeze"
    )
    parser.add_argument(
        "--symbol",
        type=str,
        default=os.environ.get("INSTRUMENT", "XAUUSD-Z"),
        help="Instrumentum szimbólum",
    )
    parser.add_argument(
        "--lot", type=float, default=0.01, help="Lot méret (alapértelmezett: 0.01)"
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default="as_bait",
        choices=["bulldozer", "classic", "grid55", "lgbm_tcn", "as_bait"],
        help="Stratégia mód (bulldozer / classic / grid55 / lgbm_tcn / as_bait)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="sl",
        choices=["rl", "sl"],
        help="Tanulási üzemmód: rl (autonóm Bandit RL) vagy sl (emberi MT5 beavatkozás-tanuló)",
    )
    parser.add_argument(
        "--clean-slate",
        action="store_true",
        help="Induláskor lezár minden korábbi/bentragadt pozíciót és pendinget, és tiszta lappal indul",
    )
    args = parser.parse_args()

    robot = SMCLiveTrader(
        symbol=args.symbol,
        lot_size=args.lot,
        strategy_mode=args.strategy,
        learning_mode=args.mode,
        clean_slate=args.clean_slate,
    )
    robot.run()
