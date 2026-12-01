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
from mtf_drift_mcts import MTFDriftAnalyzer, MCTSTacticalSimulator

from avellaneda_bait_engine import AvellanedaBaitEngine
from bulldozer_engine import BulldozerGridEngine
from tech_chart_rag_connector import TechChartRAGConnector

LOG_FILE = "/data/tmp/smc_live_trader.log"
STATE_FILE = "/data/tmp/smc_trader_state.json"
PROFILE_LOG = "/data/tmp/broker_behavior_profile.jsonl"
SUMMARY_MD = "/data/tmp/broker_behavior_summary.md"
HISTORY_INIT_PATH = "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/history_init.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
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
    ):
        self.sub_port = sub_port
        self.push_port = push_port
        self.symbol = symbol
        self.lot_size = lot_size
        self.min_rr = min_rr
        self.max_spread = max_spread
        self.be_trigger_r = be_trigger_r
        self.detail_level = detail_level
        self.strategy_mode = strategy_mode
        self.learning_mode = learning_mode.lower()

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
        self._recent_order_intents = []
        self.total_pos_profit = 0.0
        self.grid55_deployed = False
        self.last_stop_wall_time = 0.0
        self.last_trail_time = 0.0
        self.closed_tickets_cooldown = {}
        self.realized_grid_bank = 0.0
        self.session_start_equity = 0.0
        self.session_pl = 0.0
        self.session_peak_pl = 0.0
        self.session_pl_prev = 0.0
        self.session_pl_ema = 0.0
        self.session_pl_trend = "STABIL"
        self.effective_basket_tp = 2.0
        self.effective_ind_tp = 0.15
        self._last_dyn_tp_ts = 0.0
        self._post_round_wait_until = 0.0
        self._basket_trail_active = False
        self._basket_trail_peak = 0.0
        self._last_bunker_log_ts = 0.0
        self.mtf_drift = {"bias": "NEUTRAL", "strength": 0.0, "m5": 0.0, "m15": 0.0, "m30": 0.0, "atr_m15": 0.0}
        self.mcts_decision = {"best_action": "ALLOW_BOTH", "veto_counter": False, "prune_counter": False, "prune_tickets": [], "cvar95": 0.0}
        self._last_mtf_eval_ts = 0.0
        self._last_mcts_prune_ts = 0.0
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
        self._known_pendings_map = {}
        self._sl_primed = False
        self._prev_pos_count_sl = 0
        self._last_basket_close_ts = 0.0
        self.online_rl = None
        self._prev_rl_bid = None
        self._last_rl_step_ts = 0.0
        self._pending_extra_reward = 0.0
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
        self.learning_mode = "sl" if self.copilot_cfg.sl_enabled else "rl"
        self.as_bait.set_speed_mult(self.copilot_cfg.speed_mult)
        eff_spd_init = max(0.5, float(self.copilot_cfg.speed_mult) * 2.0)
        self.analysis_interval_sec = max(0.12, 2.0 / eff_spd_init)
        try:
            write_config_ack(self.copilot_cfg, os.getpid())
        except Exception:
            pass
        if self.strategy_mode == "as_bait":
            try:
                from online_regime_rl import OnlineRegimeAndRL

                self.online_rl = OnlineRegimeAndRL(
                    nn_profile=self.copilot_cfg.nn_profile,
                    killzone_only=self.copilot_cfg.killzone_only,
                    symbol=self.symbol,
                )
            except Exception as e:
                logger.warning(f"OnlineRegimeAndRL init hiba: {e}")
        try:
            m_name = (
                os.path.basename(self.online_rl.active_nn_path)
                if self.online_rl
                else ""
            )
            write_config_ack(
                self.copilot_cfg, os.getpid(), symbol=self.symbol, model_name=m_name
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
                recent = df.tail(500)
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
        if not self.push_sock:
            return False
        try:
            now_cmd_ts = time.time()
            if cmd.startswith("FIREGRID|"):
                self._bot_last_firegrid_ts = now_cmd_ts
            elif cmd.startswith("CANCEL|") or cmd in ("CLOSE_PENDINGS", "CEASE_FIRE"):
                self._bot_last_cancel_ts = now_cmd_ts
            elif cmd.startswith("MODIFY|"):
                parts = cmd.split("|")
                if len(parts) >= 3:
                    self._bot_sent_modifies[int(parts[1])] = (
                        float(parts[2]),
                        now_cmd_ts,
                    )
            self._record_order_intent(cmd, now_cmd_ts)
            self.push_sock.send_string(cmd, zmq.DONTWAIT)
            logger.info(f"📤 Sent to EA via Bridge: {cmd}")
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
                intent = {
                    "ts": now_ts,
                    "side": "BUY" if op == "MARKET_BUY" else "SELL",
                    "lot": round(float(parts[1]), 2),
                    "price": None,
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

    def _match_intent_lot(
        self, side: str, price: float, now_ts: float, is_pending: bool = False
    ) -> float:
        """Megkeresi a legjobban illeszkedő friss order-intent lotméretét."""
        best_idx = -1
        best_score = 1e18
        for idx, it in enumerate(self._recent_order_intents):
            if it["used"] or it["side"] != side:
                continue
            age = now_ts - it["ts"]
            if age > 45.0:
                continue
            if is_pending and it["kind"] == "MARKET":
                continue
            if it["price"] is not None and price > 0:
                p_diff = abs(it["price"] - price)
                score = p_diff * 100.0 + age
            else:
                score = age + (0.0 if it["kind"] in ("MARKET", "FIREGRID") else 20.0)
            if score < best_score:
                best_score = score
                best_idx = idx
        if best_idx >= 0:
            self._recent_order_intents[best_idx]["used"] = True
            return self._recent_order_intents[best_idx]["lot"]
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

    def _arm_post_close_pending_shield(self, closed_type: str, now_ts: float):
        """Profitos zárás után azonnali ellentétes pending védőfalat rak le,
        hogy ha az algo a zárásra hirtelen kilő, elkapja a mozgást (max_pos korláttal!)."""
        if now_ts - getattr(self, "_last_shield_ts", 0.0) < 4.0:
            return
        if (
            self.open_positions_count + self.pending_orders_count
            >= self.copilot_cfg.max_pos + 2
        ):
            return
        self._last_shield_ts = now_ts
        opp_dir = "SELL" if closed_type == "BUY" else "BUY"
        lot = max(0.01, float(self.copilot_cfg.lot_min))
        is_btc = "BTC" in self.symbol
        is_eur = "EUR" in self.symbol or "GBP" in self.symbol
        shield_pts = 18.0 if is_btc else (15.0 if is_eur else 70.0)
        self.send_ea_command("SET_MODE|LIMIT")
        self.send_ea_command("SET_ENTRY|PENDING")
        self.send_ea_command(f"SET_PARAMS|{lot:.2f}|1.00|1.00|1|{shield_pts:.0f}")
        self.send_ea_command(f"FIREGRID|{opp_dir}|{lot:.2f}")
        logger.info(
            f"🛡️ [ZÁRÁS UTÁNI VÉDŐPENDING] {closed_type} profit-zárás után {opp_dir}_LIMIT pajzs lerakva ({lot:.2f} lot)"
        )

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
            "sl_human_events": int(self.sl_human_events),
            "ema_rtt_ms": round(float(self.as_bait.ema_rtt) * 1000.0, 1),
            "wrong_dir_closed": int(self.wrong_dir_closed_count),
            "safety_cuts": int(self.safety_cuts_count),
            "wrong_dir_penalty": round(float(self.wrong_dir_penalty_total), 2),
            "pullback_entries": int(getattr(self.as_bait, "pullback_count", 0)),
            "realized_bank": round(float(self.realized_grid_bank), 2),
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

    def _update_session_pl_and_tp(self, now_ts: float):
        """Session P&L pálya követése és önoptimalizáló dinamikus Kosár/Egyedi TP számítása."""
        if self.account_equity > 0.0:
            if self.session_start_equity <= 0.0:
                self.session_start_equity = self.account_equity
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
        raw_tp = base_tp * arm_mult * win_mult * trend_mult * sess_reg["tp_mult"]
        if sess_reg["tp_cap"] is not None:
            raw_tp = min(raw_tp, sess_reg["tp_cap"])
        new_tp = round(
            max(min_floor, min(cfg_tp, raw_tp)), 2
        )
        if abs(new_tp - self.effective_basket_tp) >= 0.15:
            logger.info(
                f"🎯 [DINAMIKUS TP] Kosár TP: ${self.effective_basket_tp:.2f} ➔ ${new_tp:.2f} | "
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
        elif hm >= 21.5 or hm < 2.0:
            regime, tp_mult, tp_cap, allow_trail = "DEAD_SESSION", 0.40, 1.05, False
        else:
            regime, tp_mult, tp_cap, allow_trail = "NORMAL", 0.85, None, True

        box_range = 999.0
        if len(self.bars) >= 30:
            win = self.bars[-60:]
            hi = max(float(b.get("high", 0.0)) for b in win)
            lo = min(float(b.get("low", 0.0)) for b in win)
            if hi > lo > 0:
                box_range = round(hi - lo, 2)
        box_thr = 250.0 if "BTC" in self.symbol else (0.0020 if ("EUR" in self.symbol or "GBP" in self.symbol) else 6.5)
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

    def _get_directional_consensus(self) -> tuple[str, float]:
        """Chart Elemző (StatePredictor) + TRA-TCN (hud_tcn) + SMC Bias egyesített irány-konszenzusa."""
        sp = self.last_state_pred or {}
        st_dir = sp.get("direction", "WAIT")
        st_prob = int(sp.get("probability", 50))
        t_pl = float(self.hud_tcn.get("p_long", 0.33))
        t_ps = float(self.hud_tcn.get("p_short", 0.33))

        score = 0.0
        if st_dir == "LONG" and st_prob >= 58:
            score += (st_prob / 100.0) * 1.6
        elif st_dir == "SHORT" and st_prob >= 58:
            score -= (st_prob / 100.0) * 1.6

        if t_pl > t_ps + 0.08:
            score += min(1.0, (t_pl - t_ps) * 2.5)
        elif t_ps > t_pl + 0.08:
            score -= min(1.0, (t_ps - t_pl) * 2.5)

        if self.last_smc_bias == "BULLISH":
            score += 0.6
        elif self.last_smc_bias == "BEARISH":
            score -= 0.6

        mtf_b = self.mtf_drift.get("bias", "NEUTRAL")
        mtf_s = float(self.mtf_drift.get("strength", 0.0))
        if mtf_b == "BULLISH" and mtf_s >= 0.32:
            score += mtf_s * 1.8
            if mtf_s >= 0.48 and score < 0:
                return "BULLISH", min(1.0, mtf_s)
        elif mtf_b == "BEARISH" and mtf_s >= 0.32:
            score -= mtf_s * 1.8
            if mtf_s >= 0.48 and score > 0:
                return "BEARISH", min(1.0, mtf_s)

        if score >= 0.75:
            return "BULLISH", min(1.0, score / 2.5)
        if score <= -0.75:
            return "BEARISH", min(1.0, abs(score) / 2.5)
        return "NEUTRAL", 0.0

    def _check_basket_tp_or_trail(self, now_ts: float, min_positions: int = 1) -> bool:
        """Ellenőrzi a kosár TP-t, és erős irány-konfluencia esetén Trend Trailing módban futtatja a nyertest."""
        if self.open_positions_count == 0:
            self._basket_trail_active = False
            self._basket_trail_peak = 0.0

        basket_target = (
            self.effective_basket_tp if self.copilot_cfg.basket_tp > 0 else 999999.0
        )
        if basket_target <= 0 or basket_target >= 900000.0:
            return False

        if self.open_positions_count < min_positions:
            return False
        if not self._basket_trail_active and self.total_pos_profit < basket_target:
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
        aligned_trend = (
            sess_reg["allow_trail"]
            and c_bias != "NEUTRAL"
            and net_dir == c_bias
            and (
                c_conf >= 0.60
                or (self.session_pl_trend == "NÖVEKSZIK" and c_conf >= 0.50)
            )
        )

        if self.total_pos_profit >= basket_target and aligned_trend:
            if not self._basket_trail_active:
                self._basket_trail_active = True
                self._basket_trail_peak = self.total_pos_profit
                logger.info(
                    f"🚀 [TREND TRAILING AKTÍV] Erős {c_bias} konfluencia ({c_conf * 100:.0f}%) — "
                    f"nyertes futtatása! (Küszöb: +${basket_target:.2f}, Jelenlegi: +${self.total_pos_profit:.2f})"
                )
            else:
                self._basket_trail_peak = max(
                    self._basket_trail_peak, self.total_pos_profit
                )
            return False

        if self._basket_trail_active:
            self._basket_trail_peak = max(
                self._basket_trail_peak, self.total_pos_profit
            )
            giveback = max(0.80, self._basket_trail_peak * 0.166)
            trail_floor = max(basket_target * 0.85, self._basket_trail_peak - giveback)
            if self.total_pos_profit > trail_floor and (
                c_bias == "NEUTRAL" or c_bias == net_dir
            ):
                return False
            close_reason = (
                f"🏆 [TREND TRAILING ZÁRÁS] Csúcs: +${self._basket_trail_peak:.2f} → "
                f"Zárva: +${self.total_pos_profit:.2f} (Padló: +${trail_floor:.2f})"
            )
        else:
            close_reason = (
                f"🏆 [KOSÁR TP ELÉRVE] Össz lebegő: +${self.total_pos_profit:.2f} >= +${basket_target:.2f} "
                f"({self.open_positions_count} poz)"
            )

        if now_ts - getattr(self, "_last_basket_close_ts", 0.0) < 2.5:
            return False
        self._last_basket_close_ts = now_ts
        for cmd in ("CEASE_FIRE", "CLOSE_PENDINGS", "CLOSE_PROFIT", "CLOSE_LOSSES"):
            self.send_ea_command(cmd)
            time.sleep(0.04)
        logger.info(f"{close_reason} → Minden zárva! (EQ: ${self.account_equity:,.2f})")
        self.grid55_deployed = False
        self.realized_grid_bank = 0.0
        self._basket_trail_active = False
        self._basket_trail_peak = 0.0
        self._pending_extra_reward += max(0.0, self.total_pos_profit) * 5.0
        self.closed_tickets_cooldown.clear()
        wait_sec = 8.0 if c_bias != "NEUTRAL" else 15.0
        self._post_round_wait_until = now_ts + wait_sec
        logger.info(
            f"⏸️ [MENET UTÁNI SZÜNET] {wait_sec:.0f}s várakozás irány-ellenőrzésre (Konszenzus: {c_bias})"
        )
        self.last_signal_time = now_ts
        return True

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
            if self.online_rl is not None:
                if self.online_rl.nn_profile != self.copilot_cfg.nn_profile:
                    self.online_rl.set_model_profile(self.copilot_cfg.nn_profile)
                self.online_rl.set_killzone_only(self.copilot_cfg.killzone_only)
            try:
                m_name = (
                    os.path.basename(self.online_rl.active_nn_path)
                    if self.online_rl
                    else ""
                )
                write_config_ack(
                    self.copilot_cfg, os.getpid(), symbol=self.symbol, model_name=m_name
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

    def process_tick(self, data: dict):
        self._reload_copilot_config_if_needed()
        inc_sym = data.get("symbol")
        bid = float(data.get("bid", 0.0))
        ask = float(data.get("ask", 0.0))
        if bid <= 0:
            return

        inc_sym = data.get("symbol")
        if bid > 5000.0 and (not inc_sym or "XAU" in inc_sym):
            inc_sym = "BTCUSD"
        if inc_sym and inc_sym != self.symbol:
            logger.info(f"🔄 Szimbólum váltás érzékelve: {self.symbol} -> {inc_sym}")
            self.symbol = inc_sym
            self.bulldozer = BulldozerGridEngine(
                symbol=self.symbol, lot_size=self.lot_size
            )
            if self.online_rl is not None:
                self.online_rl.set_symbol(self.symbol)
            self._load_optuna_and_shap()
            try:
                from copilot_config import write_config_ack

                m_name = (
                    os.path.basename(self.online_rl.active_nn_path)
                    if self.online_rl
                    else ""
                )
                write_config_ack(
                    self.copilot_cfg, os.getpid(), symbol=self.symbol, model_name=m_name
                )
            except Exception:
                pass

        if "p_long" in data:
            self.hud_tcn = {
                "p_long": float(data.get("p_long", 0.33)),
                "p_short": float(data.get("p_short", 0.33)),
                "p_noise": float(data.get("p_noise", 0.34)),
            }

        self.last_bid = bid
        self.last_ask = ask
        self.spread = round(ask - bid, 2)
        now_ts_15 = time.time()
        if now_ts_15 - self.last_15s_sample >= 15.0:
            self.bid_15s_ring.append(bid)
            if len(self.bid_15s_ring) > 30:
                self.bid_15s_ring.pop(0)
            self.last_15s_sample = now_ts_15

        # Valós MT5 pozíciók és pendingek feldolgozása a HUD tömbökből
        now_ts_pos = time.time()
        if "pos_tickets" in data:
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

            parsed_pos = []
            unknown_lot_indices = []
            for idx, tk in enumerate(p_tix):
                tk_int = int(tk)
                pt = p_typ[idx] if idx < len(p_typ) else 1
                pp = float(p_prc[idx]) if idx < len(p_prc) else 0.0
                dir_s = "BUY" if pt == 1 else "SELL"
                pts = (bid - pp) if dir_s == "BUY" else (pp - ask)

                # Valós lot feloldása: 1. EA pos_volumes, 2. ticket_lots, 3. pending_lots, 4. intent match
                lot_known = False
                if idx < len(p_vol) and float(p_vol[idx]) > 0:
                    pos_lot = round(float(p_vol[idx]), 2)
                    self.ticket_lots[tk_int] = pos_lot
                    lot_known = True
                elif tk_int in self.ticket_lots:
                    pos_lot = self.ticket_lots[tk_int]
                    lot_known = True
                elif tk_int in self.pending_lots:
                    pos_lot = self.pending_lots.pop(tk_int)
                    self.ticket_lots[tk_int] = pos_lot
                    lot_known = True
                else:
                    pos_lot = self._match_intent_lot(
                        dir_s, pp, now_ts_pos, is_pending=False
                    )
                    self.ticket_lots[tk_int] = pos_lot
                    if pos_lot != float(self.lot_size):
                        lot_known = True

                if idx < len(p_prof):
                    pnl_est = round(float(p_prof[idx]), 2)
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

            # Pontos MT5 pos_profit visszacsatolás ha nincs külön pos_profits tömb
            if parsed_pos and not p_prof:
                if len(parsed_pos) == 1:
                    p0 = parsed_pos[0]
                    pts0 = (
                        (bid - p0["price"])
                        if p0["type"] == "BUY"
                        else (p0["price"] - ask)
                    )
                    if unknown_lot_indices and abs(pts0 * mult) >= 0.5:
                        inf_lot = round(max(0.01, total_mt5_pl / (pts0 * mult)), 2)
                        if (
                            0.01
                            <= inf_lot
                            <= max(0.50, float(self.copilot_cfg.lot_max) * 3.0)
                        ):
                            p0["lot"] = inf_lot
                            self.ticket_lots[p0["ticket"]] = inf_lot
                    p0["pnl_usd"] = round(total_mt5_pl, 2)
                else:
                    sum_raw = sum(p["pnl_usd"] for p in parsed_pos)
                    diff = round(total_mt5_pl - sum_raw, 2)
                    if len(unknown_lot_indices) == 1 and abs(diff) > 0.05:
                        u_idx, u_pts = unknown_lot_indices[0]
                        if abs(u_pts * mult) >= 0.5:
                            known_sum = sum(
                                p["pnl_usd"]
                                for i, p in enumerate(parsed_pos)
                                if i != u_idx
                            )
                            inf_lot = round(
                                max(0.01, (total_mt5_pl - known_sum) / (u_pts * mult)),
                                2,
                            )
                            if (
                                0.01
                                <= inf_lot
                                <= max(0.50, float(self.copilot_cfg.lot_max) * 3.0)
                            ):
                                parsed_pos[u_idx]["lot"] = inf_lot
                                self.ticket_lots[parsed_pos[u_idx]["ticket"]] = inf_lot
                                parsed_pos[u_idx]["pnl_usd"] = round(
                                    total_mt5_pl - known_sum, 2
                                )
                                diff = 0.0
                    # Apró swap/jutalék/spread eltérés szétosztása lot-arányosan
                    if abs(diff) > 0.01:
                        tot_lots = sum(p["lot"] for p in parsed_pos) or 1.0
                        for p in parsed_pos:
                            p["pnl_usd"] = round(
                                p["pnl_usd"] + diff * (p["lot"] / tot_lots), 2
                            )

            self.live_positions = parsed_pos
            self.open_positions_count = len(parsed_pos)
            self.total_pos_profit = total_mt5_pl
        elif "positions" in data:
            self.open_positions_count = len(data.get("positions", []))

        if "pending_tickets" in data:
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

        if "balance" in data:
            self.account_balance = float(data.get("balance", 0.0))
        if "equity" in data:
            self.account_equity = float(data.get("equity", 0.0))
        if "free_margin" in data:
            self.account_free_margin = float(data.get("free_margin", 0.0))
        now_ts = time.time()
        self._update_session_pl_and_tp(now_ts)

        t_raw = (
            data.get("time_msc") or data.get("bridge_time_msc") or int(now_ts * 1000)
        )
        try:
            t_msc = int(t_raw)
        except Exception:
            t_msc = int(now_ts * 1000)
        sec = t_msc // 1000
        bar_min = (sec // 60) * 60

        if self.current_bar is None or self.current_bar["time"] != bar_min:
            if self.current_bar is not None:
                self.bars.append(self.current_bar)
                if len(self.bars) > 600:
                    self.bars.pop(0)
            self.current_bar = {
                "time": bar_min,
                "open": bid,
                "high": bid,
                "low": bid,
                "close": bid,
                "tick_volume": 1.0,
            }
        else:
            self.current_bar["high"] = max(self.current_bar["high"], bid)
            self.current_bar["low"] = min(self.current_bar["low"], bid)
            self.current_bar["close"] = bid
            self.current_bar["tick_volume"] += 1.0

        if self.active_position:
            self.manage_active_position(bid, ask, now_ts)

        if self.strategy_mode == "as_bait":
            # SL mód: emberi MT5 beavatkozások figyelése és azonnali szakértői tanulás (STOP módban is figyel!)
            if (
                self.learning_mode == "sl" or self.copilot_cfg.sl_enabled
            ) and self.online_rl is not None:
                cur_pmap = {
                    int(o["ticket"]): (o["order_kind"], float(o["price"]))
                    for o in self.live_pendings
                }
                if self._sl_primed:
                    cur_v, _, cur_sigma = self.as_bait.compute_micro_kinematics()
                    tau_s = self.as_bait.get_safe_latency_sec()
                    buys_n = sum(1 for p in self.live_positions if p["type"] == "BUY")
                    sells_n = len(self.live_positions) - buys_n
                    for tk, (okind, opx) in cur_pmap.items():
                        dist = abs(
                            opx - (ask if okind in ("SELL_LIMIT", "BUY_STOP") else bid)
                        )
                        h_arm = 0 if dist <= 22.0 else (1 if dist <= 48.0 else 2)
                        if tk not in self._known_pendings_map and (
                            now_ts - self._bot_last_firegrid_ts > 3.5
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
                                h_arm,
                                reason=f"NEW_{okind}@{opx:.1f}",
                            )
                        elif tk in self._known_pendings_map:
                            old_px = self._known_pendings_map[tk][1]
                            if abs(opx - old_px) > 1.5:
                                bot_mod = self._bot_sent_modifies.get(tk)
                                is_bot = (
                                    bot_mod
                                    and abs(bot_mod[0] - opx) < 1.5
                                    and (now_ts - bot_mod[1] < 4.0)
                                )
                                if not is_bot:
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
                                        reason=f"MOVE_{okind}({old_px:.1f}->{opx:.1f})",
                                    )
                    for tk, (okind, opx) in self._known_pendings_map.items():
                        if (
                            tk not in cur_pmap
                            and (now_ts - self._bot_last_cancel_ts > 3.5)
                            and self.open_positions_count <= self._prev_pos_count_sl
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
                self._known_pendings_map = cur_pmap
                self._sl_primed = True
                self._prev_pos_count_sl = self.open_positions_count

            if self.grid55_deployed and self.copilot_cfg.trading_enabled:
                # Tickszintű Kosár-Aratás + Trend Trailing
                if self._check_basket_tp_or_trail(now_ts, min_positions=1):
                    return

                # Tickszintű Kosár StopLoss / Reset (arena_reset_loss < 0 esetén már 1+ pozíciónál is azonnali zárás!)
                reset_lim = self.copilot_cfg.arena_reset_loss
                if (
                    reset_lim < 0
                    and self.open_positions_count >= 1
                    and self.total_pos_profit <= reset_lim
                    and (now_ts - self._last_basket_close_ts >= 2.5)
                ):
                    self._last_basket_close_ts = now_ts
                    for cmd in (
                        "CEASE_FIRE",
                        "CLOSE_PENDINGS",
                        "CLOSE_PROFIT",
                        "CLOSE_LOSSES",
                    ):
                        self.send_ea_command(cmd)
                        time.sleep(0.04)
                    logger.info(
                        f"🏁 [TICK KOSÁR RESET / SL] Össz lebegő: ${self.total_pos_profit:.2f} <= ${reset_lim:.2f} "
                        f"({self.open_positions_count} poz) → Minden zárva! (EQ: ${self.account_equity:,.2f})"
                    )
                    self.grid55_deployed = False
                    self.realized_grid_bank = 0.0
                    self._pending_extra_reward -= 6.0
                    self.closed_tickets_cooldown.clear()
                    self.last_signal_time = now_ts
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
                if now_ts < self._post_round_wait_until:
                    bait_cmds = []
                else:
                    bait_cmds, _ = self.as_bait.evaluate_tick(
                        bid=bid,
                        ask=ask,
                        now_ts=now_ts,
                        live_positions=self.live_positions,
                        live_pendings=self.live_pendings,
                        total_pl=self.total_pos_profit,
                        local_bias=c_bias,
                        has_ssl_sweep=self.last_has_ssl,
                        has_bsl_sweep=self.last_has_bsl,
                        rtt_vel_mult=float(self.optuna_safety.get("rtt_vel_mult", 1.6)),
                        opp_skew_mult=float(
                            self.optuna_safety.get("opp_skew_mult", 1.65)
                        ),
                        buy_pl=buy_pl_now,
                        sell_pl=sell_pl_now,
                        realized_bank=self.realized_grid_bank,
                    )
                max_pos_cap = max(2, int(self.copilot_cfg.max_pos))
                veto_c = bool(self.mcts_decision.get("veto_counter", False))
                mtf_b = self.mtf_drift.get("bias", "NEUTRAL")
                for bc in bait_cmds:
                    parts_bc = bc.split("|")
                    op_bc = parts_bc[0]
                    if veto_c and mtf_b in ("BULLISH", "BEARISH"):
                        cmd_side = None
                        if op_bc == "MARKET_BUY" or op_bc.startswith("BUY_"):
                            cmd_side = "BUY"
                        elif op_bc == "MARKET_SELL" or op_bc.startswith("SELL_"):
                            cmd_side = "SELL"
                        elif op_bc == "FIREGRID" and len(parts_bc) >= 2:
                            cmd_side = parts_bc[1].upper()
                        if (mtf_b == "BEARISH" and cmd_side == "BUY") or (mtf_b == "BULLISH" and cmd_side == "SELL"):
                            continue
                    if op_bc in ("MARKET_BUY", "MARKET_SELL") and self.open_positions_count >= max_pos_cap:
                        continue
                    if op_bc in ("BUY_LIMIT", "SELL_LIMIT", "BUY_STOP", "SELL_STOP", "FIREGRID") and (
                        self.open_positions_count >= max_pos_cap
                        or (self.open_positions_count + self.pending_orders_count >= max_pos_cap + 2)
                    ):
                        continue
                    self.send_ea_command(bc)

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
                    # $20k számlán Optuna-kalibrált zajvédett vágók
                    wrong_cut = min(wrong_cut, -9.69)
                    hard_cut = min(hard_cut, -23.52)
                c_bias_tick, c_conf_tick = self._get_directional_consensus()
                conf_bull = c_bias_tick == "BULLISH" and c_conf_tick >= 0.55
                conf_bear = c_bias_tick == "BEARISH" and c_conf_tick >= 0.55
                cur_v_t, _, _ = self.as_bait.compute_micro_kinematics()
                spike_v_cut = (
                    22.0
                    if self.as_bait.is_btc
                    else (0.00045 if self.as_bait.is_eur else 1.25)
                )
                spike_pnl_cut = -0.65 if is_micro_acc else -2.50

                cur_live_tks = {p["ticket"] for p in self.live_positions}
                for old_tk in list(self.pos_first_seen.keys()):
                    if old_tk not in cur_live_tks:
                        self.pos_first_seen.pop(old_tk, None)

                has_both_sides = any(
                    x["type"] == "BUY" for x in self.live_positions
                ) and any(x["type"] == "SELL" for x in self.live_positions)
                hedge_protected = has_both_sides and self.total_pos_profit > (
                    -2.50 if is_micro_acc else -35.0
                )

                for p in self.live_positions:
                    tk = p["ticket"]
                    ptype = p["type"]
                    pnl_u = p["pnl_usd"]
                    first_ts = self.pos_first_seen.setdefault(tk, now_ts)
                    age_sec = now_ts - first_ts
                    if now_ts - self.closed_tickets_cooldown.get(tk, 0.0) < 6.0:
                        continue
                    last_wcut_ts = getattr(self, "_last_wrong_cut_ts", 0.0)
                    is_wrong_dir = (
                        not hedge_protected
                        and age_sec >= 60.0
                        and (now_ts - last_wcut_ts >= 45.0)
                        and (
                            (ptype == "SELL" and conf_bull and pnl_u <= wrong_cut)
                            or (ptype == "BUY" and conf_bear and pnl_u <= wrong_cut)
                        )
                    )
                    is_spike_hit = (
                        not hedge_protected
                        and age_sec >= 12.0
                        and (now_ts - last_wcut_ts >= 10.0)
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
                        and (now_ts - last_td_ts >= 30.0)
                        and (
                            (age_sec >= 480.0 and td_min_loss <= pnl_u <= td_max_loss)
                            or (age_sec >= 900.0 and td_min_loss <= pnl_u <= 0.05)
                        )
                    )
                    is_hard_cut = (pnl_u <= hard_cut) and (
                        is_micro_acc or self.total_pos_profit <= -15.0
                    )
                    is_ind_exit = pnl_u >= ind_tp_tick or pnl_u <= ind_sl_tick
                    if (
                        is_wrong_dir
                        or is_spike_hit
                        or is_time_decay
                        or is_hard_cut
                        or is_ind_exit
                    ):
                        self.send_ea_command(f"CLOSE_POS|{tk}")
                        self.closed_tickets_cooldown[tk] = now_ts
                        self.realized_grid_bank = round(
                            self.realized_grid_bank + pnl_u, 2
                        )
                        if is_wrong_dir or is_spike_hit:
                            self._last_wrong_cut_ts = now_ts
                            pen = abs(pnl_u) * 4.0 + 1.5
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
                        elif is_time_decay:
                            self._last_time_decay_ts = now_ts
                            pen = abs(min(0.0, pnl_u)) * 2.0 + 0.8
                            self._pending_extra_reward -= pen
                            self.wrong_dir_penalty_total += pen
                            self.stale_cuts_count += 1
                            logger.info(
                                f"⏳ [IDŐ-VÁGÁS {age_sec:.0f}s] {ptype} #{tk} (${pnl_u:+.2f}) zárva — nem lustálkodhat!"
                            )
                        elif is_hard_cut:
                            self._pending_extra_reward -= abs(pnl_u) * 3.0
                            self.safety_cuts_count += 1
                            logger.info(
                                f"🛡️ [SAFETY SHIELD] {ptype} #{tk} (${pnl_u:+.2f} <= ${hard_cut:.2f}) kényszerzárva!"
                            )
                        else:
                            self._pending_extra_reward += pnl_u * 2.5
                            if pnl_u > 0:
                                self._arm_post_close_pending_shield(ptype, now_ts)
                            logger.info(
                                f"💰 [TICK TP/SL] {ptype} #{tk} @ {p['price']:.2f} zárva: ${pnl_u:+.2f} | Bank: ${self.realized_grid_bank:.2f}"
                            )

        if now_ts - self.last_analysis_time >= self.analysis_interval_sec:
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

        all_bars = list(self.bars)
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

        # Domináns irány meghatározása (Sweep fordulat > Local Bias > Premium/Discount)
        if sweeps and in_sweep_zone and "SSL" in sweeps[-1].get("type", ""):
            dominant_dir = "BUY"
        elif sweeps and in_sweep_zone and "BSL" in sweeps[-1].get("type", ""):
            dominant_dir = "SELL"
        elif local_bias == "BULLISH":
            dominant_dir = "BUY"
        elif local_bias == "BEARISH":
            dominant_dir = "SELL"
        else:
            dominant_dir = "SELL" if curr_p > eq_lvl else "BUY"

        if self.strategy_mode in ("grid55", "lgbm_tcn", "as_bait"):
            self.last_smc_bias = local_bias
            self.last_state_pred = smc_res.get("state_prediction", {})
            if now_ts - self._last_mtf_eval_ts >= 5.0:
                self._last_mtf_eval_ts = now_ts
                all_bars_mtf = list(self.bars)
                if self.current_bar:
                    all_bars_mtf.append(self.current_bar)
                self.mtf_drift = MTFDriftAnalyzer.analyze(all_bars_mtf, curr_p)
                _, _, cur_sig_mtf = self.as_bait.compute_micro_kinematics()
                b_lots = sum(float(p.get("lot", self.lot_size)) for p in self.live_positions if p["type"] == "BUY")
                s_lots = sum(float(p.get("lot", self.lot_size)) for p in self.live_positions if p["type"] == "SELL")
                b_pl = sum(float(p.get("pnl_usd", 0.0)) for p in self.live_positions if p["type"] == "BUY")
                s_pl = sum(float(p.get("pnl_usd", 0.0)) for p in self.live_positions if p["type"] == "SELL")
                c_side = "SELL" if self.mtf_drift["bias"] == "BULLISH" else ("BUY" if self.mtf_drift["bias"] == "BEARISH" else "")
                c_positions = [p for p in self.live_positions if p["type"] == c_side] if c_side else []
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
                if self.mtf_drift["strength"] >= 0.35 and (now_ts - getattr(self, "_last_mtf_log_ts", 0.0) >= 15.0):
                    self._last_mtf_log_ts = now_ts
                    logger.info(
                        f"🔭 [MTF DRIFT & MCTS] {self.mtf_drift['bias']} ({self.mtf_drift['strength']*100:.0f}%) "
                        f"[M5:{self.mtf_drift['m5']:+.2f} M15:{self.mtf_drift['m15']:+.2f} M30:{self.mtf_drift['m30']:+.2f}] "
                        f"→ MCTS: {self.mcts_decision.get('raw_action', self.mcts_decision['best_action'])} "
                        f"(Veto:{self.mcts_decision['veto_counter']}, Prune:{len(self.mcts_decision.get('prune_tickets', []))}, "
                        f"CVaR95:${self.mcts_decision.get('cvar95', 0.0):.2f}, {self.mcts_decision.get('latency_ms', 0.0):.2f}ms)"
                    )
                if (
                    self.copilot_cfg.trading_enabled
                    and self.mcts_decision.get("prune_counter", False)
                    and self.mcts_decision.get("prune_tickets")
                    and (now_ts - self._last_mcts_prune_ts >= 30.0)
                ):
                    pruned_any = False
                    pos_by_tk = {int(p["ticket"]): p for p in self.live_positions}
                    for ptk in self.mcts_decision["prune_tickets"]:
                        if now_ts - self.closed_tickets_cooldown.get(ptk, 0.0) < 10.0:
                            continue
                        pobj = pos_by_tk.get(ptk)
                        if not pobj:
                            continue
                        pnl_u = float(pobj.get("pnl_usd", 0.0))
                        self.send_ea_command(f"CLOSE_POS|{ptk}")
                        self.closed_tickets_cooldown[ptk] = now_ts
                        self.realized_grid_bank = round(self.realized_grid_bank + pnl_u, 2)
                        if pnl_u < 0:
                            self._pending_extra_reward -= abs(pnl_u) * 1.5
                        pruned_any = True
                        logger.info(
                            f"✂️ [MCTS KOMBINATORIKUS METSZÉS] {pobj['type']} #{ptk} (${pnl_u:+.2f}, {pobj.get('lot', self.lot_size):.2f} lot) "
                            f"lezárva | CVaR95=${self.mcts_decision.get('cvar95', 0.0):.2f}"
                        )
                    if pruned_any:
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
                    # BUNKER-SZŰRŐ: Oldalazó zajban / gyenge konfluenciánál NE nyisson vakon gyűrűt!
                    c_bias_entry, c_conf_entry = self._get_directional_consensus()
                    p_noise_tcn = float(self.hud_tcn.get("p_noise", 0.34))
                    _, _, cur_sigma_entry = self.as_bait.compute_micro_kinematics()
                    min_sigma = (
                        1.5
                        if self.as_bait.is_btc
                        else (0.00008 if self.as_bait.is_eur else 0.12)
                    )
                    sess_reg_e = self._get_session_regime()
                    is_bunker_noise = (
                        not in_sweep_zone
                        and (
                            c_bias_entry == "NEUTRAL"
                            or c_conf_entry < 0.45
                            or p_noise_tcn >= 0.45
                            or cur_sigma_entry < min_sigma
                            or (sess_reg_e["regime"] == "DEAD_SESSION" and sess_reg_e["is_tight_box"] and cur_sigma_entry < min_sigma * 1.6)
                        )
                    )
                    if is_bunker_noise:
                        if now_ts - self._last_bunker_log_ts >= 15.0:
                            self._last_bunker_log_ts = now_ts
                            logger.info(
                                f"🛡️ [BUNKER SZŰRŐ] Oldalazó zaj / gyenge konfluencia "
                                f"(Bias:{c_bias_entry} {c_conf_entry * 100:.0f}%, Noise:{p_noise_tcn * 100:.0f}%, σ:{cur_sigma_entry:.3f}) "
                                f"→ Várakozás tiszta Sniper jelre!"
                            )
                        return

                    # Sniper belépő irány & lotméret: erős konfluenciánál nagyobb taktikai lot!
                    sniper_dir = (
                        "BUY"
                        if c_bias_entry == "BULLISH"
                        else ("SELL" if c_bias_entry == "BEARISH" else dominant_dir)
                    )
                    l_min_e = max(0.01, float(self.copilot_cfg.lot_min))
                    l_max_e = max(l_min_e, float(self.copilot_cfg.lot_max))
                    sniper_lot = round(l_max_e if c_conf_entry >= 0.65 else l_min_e, 2)
                    self.send_ea_command(f"MARKET_{sniper_dir}|{sniper_lot:.2f}")
                    time.sleep(0.05)
                    opp_dir = "SELL" if sniper_dir == "BUY" else "BUY"
                    self.send_ea_command("SET_MODE|LIMIT")
                    time.sleep(0.03)
                    self.send_ea_command("SET_ENTRY|PENDING")
                    time.sleep(0.03)
                    self.send_ea_command(f"SET_PARAMS|{l_min_e:.2f}|1.00|1.20|1|12.00")
                    time.sleep(0.03)
                    self.send_ea_command(f"FIREGRID|{opp_dir}|{l_min_e:.2f}")
                    self.match_start_ts = now_ts
                    self.grid55_deployed = True
                    self.last_signal_time = now_ts
                    logger.info(
                        f"🎯 [SNIPER INDULÁS] MARKET_{sniper_dir} ({sniper_lot:.2f} lot, Konf:{c_conf_entry * 100:.0f}%) "
                        f"+ szűk {opp_dir}_LIMIT ({l_min_e:.2f} lot, 12$)!"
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
                    sess_rew = max(-0.6, min(0.6, self.session_pl_ema * 1.5))
                    self._current_rl_state = self.online_rl.step_and_learn(
                        now_ts=now_ts,
                        equity=self.account_equity,
                        total_pl=self.total_pos_profit,
                        d_bid=d_bid,
                        open_pos=self.open_positions_count,
                        abs_imbalance=abs(len(buys) - len(sells)),
                        pend_total=len(self.live_pendings),
                        has_sweep=int(("BSL" in sweep_desc) or ("SSL" in sweep_desc)),
                        vel=cur_v,
                        sigma=cur_sigma,
                        tau_safe=tau_s,
                        extra_reward=self._pending_extra_reward + sess_rew,
                        rl_enabled=self.copilot_cfg.rl_enabled,
                    )
                    self._pending_extra_reward = 0.0
                    self.rl_reward_history.append(
                        float(self._current_rl_state.get("last_reward", 0.0))
                    )
                    if len(self.rl_reward_history) > 100:
                        self.rl_reward_history = self.rl_reward_history[-100:]
                    # Fokozatos lassú tágulás: 0-2 poz -> 25$, 3-4 poz -> 45$, 5+ poz -> 75$
                    dyn_max_dist = (
                        25.0
                        if self.open_positions_count <= 2
                        else (45.0 if self.open_positions_count <= 4 else 75.0)
                    )
                    self.as_bait.set_rl_policy(
                        pull_vel=self._current_rl_state.get("pull_vel", 8.5),
                        inner_min=self._current_rl_state.get("inner_min", 10.0),
                        inner_max=self._current_rl_state.get("inner_max", 22.0),
                        arm=self._current_rl_state.get("arm", 1),
                        max_dist=dyn_max_dist,
                    )
                    logger.info(
                        f"🤖 [ONLINE RL] Arm:{self._current_rl_state.get('arm_name', '?')} | Regime:{self._current_rl_state['regime']} "
                        f"| WinP:{self._current_rl_state['win_prob'] * 100:.1f}% "
                        f"| ExpQ:{self._current_rl_state['exp_rew']:+.3f} "
                        f"| LastRew:{self._current_rl_state['last_reward']:+.2f} "
                        f"| Updates:{self._current_rl_state['updates']} "
                        f"| SessPL:${self.session_pl:+.2f}({self.session_pl_trend}) DynTP:${self.effective_basket_tp:.2f}"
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
                if self.open_positions_count >= 4 or self.total_pos_profit <= -1.00:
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

            # Fő START / STOP kapcsoló ellenőrzése (ha STOP, nem nyit és nem módosít!)
            if not self.copilot_cfg.trading_enabled:
                return
            if time.time() < self._post_round_wait_until:
                return

            # 0a. FŐ CÉL — COPILOT KOSÁR-ARATÁS + TREND TRAILING
            if self._check_basket_tp_or_trail(now_ts, min_positions=2):
                return

            # 0b. Automatikus "Új Meccs" Reset: csak ha a Copilot Panelen be van állítva (arena_reset_loss < 0; 0.0 = KIKAPCSOLVA!)
            reset_lim = self.copilot_cfg.arena_reset_loss
            if reset_lim < 0 and len(self.live_positions) >= 2:
                all_px = [p["price"] for p in self.live_positions]
                arena_w = max(all_px) - min(all_px)
                if self.total_pos_profit <= reset_lim:
                    for cmd in [
                        "CEASE_FIRE",
                        "CLOSE_PENDINGS",
                        "CLOSE_PROFIT",
                        "CLOSE_LOSSES",
                    ]:
                        self.send_ea_command(cmd)
                        time.sleep(0.08)
                    logger.info(
                        f"🏁 [ÚJ MECCS RESET] Küzdőtér kitágult ({arena_w:.2f}$ > {max_arena_w:.2f}$, TotPL: ${self.total_pos_profit:.2f}) → "
                        f"Minden zárva, új szűk 3+3 meccs indul!"
                    )
                    self.grid55_deployed = False
                    self.realized_grid_bank = 0.0
                    self._pending_extra_reward -= 6.0
                    self.closed_tickets_cooldown.clear()
                    self.last_signal_time = now_ts
                    return

            # 1. Egyedi nyereséges pozíciók learatása + Vegyes-könyv negatív drift aratás + Védőpending
            rem_sells = len(sells)
            rem_buys = len(buys)
            heavy_neg_thr = -1.20 if (0 < self.account_equity <= 300.0) else -8.00
            heavy_neg = self.total_pos_profit <= heavy_neg_thr
            harvest_min = 0.60 if (0 < self.account_equity <= 300.0) else 1.20
            last_mh_ts = getattr(self, "_last_mixed_harvest_ts", 0.0)
            for p in self.live_positions:
                tk = p["ticket"]
                ptype = p["type"]
                pnl_u = p["pnl_usd"]
                is_far_mixed_harvest = (
                    heavy_neg
                    and (now_ts - last_mh_ts >= 15.0)
                    and pnl_u >= harvest_min
                    and len(buys) > 0
                    and len(sells) > 0
                )
                if not is_far_mixed_harvest and pnl_u < take_profit_usd:
                    continue

                # No-Orphan Hedge: még vegyes aratásnál is hagyjunk meg min. 2 fedező lábat, ha a túloldal mínuszban van!
                if ptype == "SELL" and buy_pl <= -1.00 and rem_sells <= 2:
                    continue
                if ptype == "BUY" and sell_pl <= -1.00 and rem_buys <= 2:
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
                self.copilot_cfg.sl_per_001 > 0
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
            if self.copilot_cfg.sl_per_001 > 0 and len(self.live_positions) >= 3:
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
            need_buy_pend = len(p_bl) == 0 and len(buys) <= len(sells) + 1
            need_sell_pend = len(p_sl) == 0 and len(sells) <= len(buys) + 1
            spike_shield = self._current_rl_state.get("regime", 0) == 1
            buy_behind = len(buys) < len(sells)
            sell_behind = len(sells) < len(buys)
            allow_more_buy = (under_total_cap or need_buy_pend) and (
                (buy_behind and len(buys) < max_total_pos)
                or (
                    ((not spike_shield) or len(p_bl) == 0)
                    and (len(buys) < max_buy_pos or need_buy_pend)
                    and ((len(buys) - len(sells)) < 2)
                )
            )
            allow_more_sell = (under_total_cap or need_sell_pend) and (
                (sell_behind and len(sells) < max_total_pos)
                or (
                    ((not spike_shield) or len(p_sl) == 0)
                    and (len(sells) < max_sell_pos or need_sell_pend)
                    and ((len(sells) - len(buys)) < 2)
                )
            )
            spd_m = max(0.5, float(self.copilot_cfg.speed_mult) * 2.0)
            wall_cooldown = max(0.20, random.uniform(2.8, 5.5) / spd_m)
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
                else (0.0, 0.0, 12.0)
            )
            vol_m = min(2.5, max(0.7, cur_sig / 12.0))
            v_factor = 1.0 + self.copilot_cfg.pend_vol_mult * (vol_m - 1.0)
            opt_d_min = self.copilot_cfg.pend_dist_min * px_sc * v_factor
            opt_step = self.copilot_cfg.pend_ring_step * px_sc * v_factor
            rings_target = max(0, self.copilot_cfg.pend_rings)
            if 0 < self.account_equity <= 300.0:
                rings_target = min(rings_target, 2)
            allow_pend = self.copilot_cfg.entry_mode in ("pending_only", "hybrid")
            c_bias_ring, _ = self._get_directional_consensus()
            sell_rings_target = (
                (1 if len(sells) == 0 else 0)
                if c_bias_ring == "BULLISH"
                else rings_target
            )
            buy_rings_target = (
                (1 if len(buys) == 0 else 0)
                if c_bias_ring == "BEARISH"
                else rings_target
            )

            if (
                allow_pend
                and len(p_sl) < sell_rings_target
                and allow_more_sell
                and (now_ts - self.last_stop_wall_time >= wall_cooldown)
            ):
                r_lot = calc_tactical_lot("SELL", "OUTER_GUARD")
                need_cnt = sell_rings_target - len(p_sl)
                mstart_j = 1.0
                mstep_j = max(1.05, round(opt_step / max(1.0, opt_d_min) + 1.0, 2))
                dist_j = (
                    (opt_d_min * 2.5 if not is_btc else opt_d_min * 2.5)
                    if c_bias_ring == "BULLISH"
                    else (opt_d_min if is_btc else random.uniform(0.65, 1.15))
                )
                self.send_ea_command("SET_MODE|LIMIT")
                time.sleep(0.03)
                self.send_ea_command("SET_ENTRY|PENDING")
                time.sleep(0.03)
                self.send_ea_command(
                    f"SET_PARAMS|{r_lot:.2f}|{mstart_j:.2f}|{mstep_j:.2f}|{need_cnt}|{dist_j:.2f}"
                )
                time.sleep(0.03)
                self.send_ea_command(f"FIREGRID|SELL|{r_lot:.2f}")
                self.last_stop_wall_time = now_ts
                actions_taken.append(f"OUTER_SELL_LIMIT_{need_cnt}({r_lot:.2f})")
                logger.info(
                    f"🧱 [COPILOT GYŰRŰ FENT] {need_cnt} SELL_LIMIT ({r_lot:.2f} lot, dist≈{dist_j:.1f}$, step≈{opt_step:.1f}$, bias={c_bias_ring}) {self.last_ask:.2f} fölé!"
                )

            if (
                allow_pend
                and len(p_bl) < buy_rings_target
                and allow_more_buy
                and (now_ts - self.last_stop_wall_time >= wall_cooldown)
            ):
                r_lot = calc_tactical_lot("BUY", "OUTER_GUARD")
                need_cnt = buy_rings_target - len(p_bl)
                mstart_j = 1.0
                mstep_j = max(1.05, round(opt_step / max(1.0, opt_d_min) + 1.0, 2))
                dist_j = (
                    (opt_d_min * 2.5 if not is_btc else opt_d_min * 2.5)
                    if c_bias_ring == "BEARISH"
                    else (opt_d_min if is_btc else random.uniform(0.65, 1.15))
                )
                self.send_ea_command("SET_MODE|LIMIT")
                time.sleep(0.03)
                self.send_ea_command("SET_ENTRY|PENDING")
                time.sleep(0.03)
                self.send_ea_command(
                    f"SET_PARAMS|{r_lot:.2f}|{mstart_j:.2f}|{mstep_j:.2f}|{need_cnt}|{dist_j:.2f}"
                )
                time.sleep(0.03)
                self.send_ea_command(f"FIREGRID|BUY|{r_lot:.2f}")
                self.last_stop_wall_time = now_ts
                actions_taken.append(f"OUTER_BUY_LIMIT_{need_cnt}({r_lot:.2f})")
                logger.info(
                    f"🧱 [KÜLSŐ GYŰRŰ LENT] {need_cnt} változó BUY_LIMIT ({r_lot:.2f} lot, dist≈{dist_j:.1f}$, bias={c_bias_ring}) lerakva {self.last_bid:.2f} alá!"
                )

            # Kitörés-fogó STOP gyűrűk (irány-konszenzussal védve!)
            if (
                (c_bias_ring != "BEARISH" or len(sells) - len(buys) >= 3)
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
                    random.uniform(22.0, 58.0) if is_btc else random.uniform(0.95, 2.40)
                )
                self.send_ea_command("SET_MODE|STOP")
                time.sleep(0.03)
                self.send_ea_command("SET_ENTRY|PENDING")
                time.sleep(0.03)
                self.send_ea_command(
                    f"SET_PARAMS|{d_lot:.2f}|{mstart_s:.2f}|{mstep_s:.2f}|{need_bs}|{dist_s:.2f}"
                )
                time.sleep(0.03)
                self.send_ea_command(f"FIREGRID|BUY|{d_lot:.2f}")
                self.last_stop_wall_time = now_ts
                actions_taken.append(f"OUTER_BUY_STOP_{need_bs}({d_lot:.2f})")
                logger.info(
                    f"🛡️ [KITÖRÉS-FOGÓ FENT] {need_bs} változó BUY_STOP ({d_lot:.2f} lot, dist≈{dist_s:.1f}$) lerakva {self.last_ask:.2f} fölé!"
                )

            if (
                (c_bias_ring != "BULLISH" or len(buys) - len(sells) >= 3)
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
                    random.uniform(22.0, 58.0) if is_btc else random.uniform(0.95, 2.40)
                )
                self.send_ea_command("SET_MODE|STOP")
                time.sleep(0.03)
                self.send_ea_command("SET_ENTRY|PENDING")
                time.sleep(0.03)
                self.send_ea_command(
                    f"SET_PARAMS|{d_lot:.2f}|{mstart_s:.2f}|{mstep_s:.2f}|{need_ss}|{dist_s:.2f}"
                )
                time.sleep(0.03)
                self.send_ea_command(f"FIREGRID|SELL|{d_lot:.2f}")
                self.last_stop_wall_time = now_ts
                actions_taken.append(f"OUTER_SELL_STOP_{need_ss}({d_lot:.2f})")
                logger.info(
                    f"🛡️ [KITÖRÉS-FOGÓ LENT] {need_ss} változó SELL_STOP ({d_lot:.2f} lot, dist≈{dist_s:.1f}$) lerakva {self.last_bid:.2f} alá!"
                )

            # Folyamatos jitterelt pending visszahúzás (ha bármelyik átlépi a ~175-200$-os plafont)
            if now_ts - self.last_trail_time >= trail_cooldown:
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
            # Ha az egyik oldal >= 2 pozícióval kevesebb mint a túlsúlyos vesztes oldal, azonnal pótoljuk!
            if (
                (len(buys) - len(sells) >= 2 and buy_pl <= -3.0)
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
                self.send_ea_command(
                    f"SET_PARAMS|{b_lot:.2f}|1.5|1.0|2|{self.bulldozer.min_dist:.2f}"
                )
                time.sleep(0.03)
                self.send_ea_command(f"FIREGRID|SELL|{b_lot:.2f}")
                time.sleep(0.04)
                self.send_ea_command("SET_MODE|STOP")
                time.sleep(0.03)
                self.send_ea_command("SET_ENTRY|PENDING")
                time.sleep(0.03)
                self.send_ea_command(
                    f"SET_PARAMS|{b_lot:.2f}|2.0|1.0|1|{self.bulldozer.min_dist:.2f}"
                )
                time.sleep(0.03)
                self.send_ea_command(f"FIREGRID|SELL|{b_lot:.2f}")
                self.last_stop_wall_time = now_ts
                actions_taken.append(f"BALANCE_HEDGE_SELL_2L_1S({b_lot:.2f})")
                logger.info(
                    f"⚖️ [KÉSZLET EGYENSÚLY] BUY:{len(buys)}db(${buy_pl:.2f}) vs SELL:{len(sells)}db → "
                    f"2 SELL_LIMIT + 1 SELL_STOP ({b_lot:.2f} lot) lerakva az esés ellen!"
                )
            elif (
                (len(sells) - len(buys) >= 2 and sell_pl <= -3.0)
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
                self.send_ea_command(
                    f"SET_PARAMS|{b_lot:.2f}|1.5|1.0|2|{self.bulldozer.min_dist:.2f}"
                )
                time.sleep(0.03)
                self.send_ea_command(f"FIREGRID|BUY|{b_lot:.2f}")
                time.sleep(0.04)
                self.send_ea_command("SET_MODE|STOP")
                time.sleep(0.03)
                self.send_ea_command("SET_ENTRY|PENDING")
                time.sleep(0.03)
                self.send_ea_command(
                    f"SET_PARAMS|{b_lot:.2f}|2.0|1.0|1|{self.bulldozer.min_dist:.2f}"
                )
                time.sleep(0.03)
                self.send_ea_command(f"FIREGRID|BUY|{b_lot:.2f}")
                self.last_stop_wall_time = now_ts
                actions_taken.append(f"BALANCE_HEDGE_BUY_2L_1S({b_lot:.2f})")
                logger.info(
                    f"⚖️ [KÉSZLET EGYENSÚLY] SELL:{len(sells)}db(${sell_pl:.2f}) vs BUY:{len(buys)}db → "
                    f"2 BUY_LIMIT + 1 BUY_STOP ({b_lot:.2f} lot) lerakva az emelkedés ellen!"
                )
            elif (
                len(p_bl) == 0
                and len(buys) <= 3
                and (now_ts - self.last_stop_wall_time >= 30.0)
            ):
                r_lot = calc_tactical_lot("BUY", "REPLENISH")
                self.send_ea_command("SET_MODE|LIMIT")
                time.sleep(0.04)
                self.send_ea_command("SET_ENTRY|PENDING")
                time.sleep(0.04)
                self.send_ea_command(
                    f"SET_PARAMS|{r_lot:.2f}|1.5|1.0|2|{self.bulldozer.min_dist:.2f}"
                )
                time.sleep(0.04)
                self.send_ea_command(f"FIREGRID|BUY|{r_lot:.2f}")
                self.last_stop_wall_time = now_ts
                actions_taken.append(f"REPLENISH_2_BUY_LIMIT({r_lot:.2f})")
                logger.info(
                    f"🔄 [GRID UTÁNTÖLTÉS] BUY limit üres → 2 szűk BUY_LIMIT ({r_lot:.2f} lot) lerakva ({self.last_bid:.2f} alá)!"
                )
            elif (
                len(p_sl) == 0
                and len(sells) <= 3
                and (now_ts - self.last_stop_wall_time >= 30.0)
            ):
                r_lot = calc_tactical_lot("SELL", "REPLENISH")
                self.send_ea_command("SET_MODE|LIMIT")
                time.sleep(0.04)
                self.send_ea_command("SET_ENTRY|PENDING")
                time.sleep(0.04)
                self.send_ea_command(
                    f"SET_PARAMS|{r_lot:.2f}|1.5|1.0|2|{self.bulldozer.min_dist:.2f}"
                )
                time.sleep(0.04)
                self.send_ea_command(f"FIREGRID|SELL|{r_lot:.2f}")
                self.last_stop_wall_time = now_ts
                actions_taken.append(f"REPLENISH_2_SELL_LIMIT({r_lot:.2f})")
                logger.info(
                    f"🔄 [GRID UTÁNTÖLTÉS] SELL limit üres → 2 szűk SELL_LIMIT ({r_lot:.2f} lot) lerakva ({self.last_ask:.2f} fölé)!"
                )

            # 2c. Dead-Zone Anti-Rest Strike: Ha az ár beállt a két tábor közé (széles tartomány) és nincs közeli Limit, üssük meg!
            if (
                buys
                and sells
                and len(p_bl) == 0
                and len(p_sl) == 0
                and (now_ts - self.last_stop_wall_time >= 25.0)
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
                    if (strike_dir == "BUY" and len(buys) < max_side_pos) or (
                        strike_dir == "SELL" and len(sells) < max_side_pos
                    ):
                        self.send_ea_command(f"MARKET_{strike_dir}|{s_lot:.2f}")
                        time.sleep(0.04)
                    if len(buys) < max_side_pos:
                        self.send_ea_command("SET_MODE|LIMIT")
                        time.sleep(0.03)
                        self.send_ea_command("SET_ENTRY|PENDING")
                        time.sleep(0.03)
                        self.send_ea_command(
                            f"SET_PARAMS|{self.lot_size:.2f}|2.0|1.0|1|{self.bulldozer.min_dist:.2f}"
                        )
                        time.sleep(0.03)
                        self.send_ea_command(f"FIREGRID|BUY|{self.lot_size:.2f}")
                    if len(sells) < max_side_pos:
                        self.send_ea_command("SET_MODE|LIMIT")
                        time.sleep(0.03)
                        self.send_ea_command("SET_ENTRY|PENDING")
                        time.sleep(0.03)
                        self.send_ea_command(
                            f"SET_PARAMS|{self.lot_size:.2f}|2.0|1.0|1|{self.bulldozer.min_dist:.2f}"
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
    args = parser.parse_args()

    robot = SMCLiveTrader(
        symbol=args.symbol,
        lot_size=args.lot,
        strategy_mode=args.strategy,
        learning_mode=args.mode,
    )
    robot.run()
