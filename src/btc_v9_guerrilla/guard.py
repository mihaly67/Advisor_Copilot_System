"""
guard.py — TICKET-03 Hard Risk Brakes (`GuerrillaHardGuard`) for BTCUSD v9 5m.

Independent physical safety gates protecting BOTH `shadow` and `demo` runs:
  - Kill-switch via env (`V9_GUERRILLA_DISABLED=1`) or file (`/data/LGBM_copilot/state/v9_guerrilla_killswitch`)
  - Position/lot cap: max 1 base (0.01 BTC) + max 1 protected support (0.01 BTC) = 0.02 BTC
  - Hard 20-minute timeout exit
  - Live spread cap (`> $12.0` blocks new entries AND support add-ons)
  - HMM v2.1 shock gate (`p_shock > hmm_p90` blocks new entries AND support add-ons)
  - Daily realized loss cap (`<= -$35.0` UTC day halts new entries & add-ons)
  - Tick staleness (`> 15s`) and 5m bar lag (`> 360s`) brakes
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple


@dataclass
class GuardConfig:
    max_base_legs: int = 1
    max_support_legs: int = 1
    lot_size: float = 0.01
    max_total_lot: float = 0.02
    max_hold_sec: int = 1200
    max_spread_usd: float = 12.0
    daily_loss_limit_usd: float = -35.0
    max_tick_stale_sec: float = 15.0
    max_bar_lag_sec: float = 360.0
    killswitch_path: str = "/data/LGBM_copilot/state/v9_guerrilla_killswitch"
    killswitch_env: str = "V9_GUERRILLA_DISABLED"


class GuerrillaHardGuard:
    """Stateless-friendly hard safety gate with UTC daily realized loss tracking."""

    def __init__(self, config: GuardConfig | None = None) -> None:
        self.cfg: GuardConfig = config if config is not None else GuardConfig()
        self.daily_date_utc: str = ""
        self.daily_realized_usd: float = 0.0
        self.daily_trades: int = 0

    def _utc_day(self, now_ts: float) -> str:
        return datetime.fromtimestamp(float(now_ts), tz=timezone.utc).strftime("%Y-%m-%d")

    def _ensure_day(self, now_ts: float) -> None:
        day = self._utc_day(now_ts)
        if day != self.daily_date_utc:
            self.daily_date_utc = day
            self.daily_realized_usd = 0.0
            self.daily_trades = 0

    def record_closed_trade(self, pnl_usd: float, now_ts: float) -> None:
        self._ensure_day(now_ts)
        self.daily_realized_usd = round(self.daily_realized_usd + float(pnl_usd), 4)
        self.daily_trades += 1

    def is_killswitch_active(self) -> Tuple[bool, str]:
        env_val = os.environ.get(self.cfg.killswitch_env, "0").strip().lower()
        if env_val in ("1", "true", "yes", "on"):
            return True, f"KILL_SWITCH_ENV({self.cfg.killswitch_env}={env_val})"
        if self.cfg.killswitch_path and Path(self.cfg.killswitch_path).exists():
            return True, "KILL_SWITCH_FILE"
        return False, ""

    def _check_quote_fresh(
        self,
        now_ts: float,
        last_tick_ts: float,
        bid: float,
        ask: float,
    ) -> Tuple[bool, str]:
        if bid <= 0.0 or ask <= 0.0 or ask < bid:
            return False, "BAD_QUOTE"
        if last_tick_ts <= 0.0 or (float(now_ts) - float(last_tick_ts)) > float(self.cfg.max_tick_stale_sec):
            return False, "FEED_STALE"
        return True, "OK"

    def check_new_entry(
        self,
        now_ts: float,
        last_tick_ts: float,
        last_bar_close_ts: float,
        bid: float,
        ask: float,
        p_shock: float,
        hmm_p90: float,
        open_legs: int,
        open_lot: float,
    ) -> Tuple[bool, str]:
        self._ensure_day(now_ts)
        ks, ks_reason = self.is_killswitch_active()
        if ks:
            return False, f"KILL_SWITCH:{ks_reason}"

        ok_q, q_reason = self._check_quote_fresh(now_ts, last_tick_ts, bid, ask)
        if not ok_q:
            return False, q_reason

        if (
            last_bar_close_ts <= 0.0
            or (float(now_ts) - float(last_bar_close_ts)) > float(self.cfg.max_bar_lag_sec)
        ):
            return False, "BAR_LAG"

        if int(open_legs) >= int(self.cfg.max_base_legs) or float(open_lot) + float(self.cfg.lot_size) > float(self.cfg.max_total_lot) + 1e-9:
            return False, "POS_CAP"

        if self.daily_realized_usd <= float(self.cfg.daily_loss_limit_usd):
            return False, "DAILY_LOSS_LIMIT"

        spread = float(ask) - float(bid)
        if spread > float(self.cfg.max_spread_usd):
            return False, f"SPREAD_HIGH({spread:.2f}>{self.cfg.max_spread_usd:.2f})"

        if float(p_shock) > float(hmm_p90):
            return False, f"HMM_SHOCK({p_shock:.3f}>{hmm_p90:.3f})"

        return True, "OK"

    def check_support_addon(
        self,
        now_ts: float,
        last_tick_ts: float,
        bid: float,
        ask: float,
        p_shock: float,
        hmm_p90: float,
        has_support: bool,
        open_lot: float,
    ) -> Tuple[bool, str]:
        self._ensure_day(now_ts)
        ks, ks_reason = self.is_killswitch_active()
        if ks:
            return False, f"KILL_SWITCH:{ks_reason}"

        if has_support or int(self.cfg.max_support_legs) < 1:
            return False, "SUPPORT_CAP"
        if float(open_lot) + float(self.cfg.lot_size) > float(self.cfg.max_total_lot) + 1e-9:
            return False, "SUPPORT_CAP"

        ok_q, q_reason = self._check_quote_fresh(now_ts, last_tick_ts, bid, ask)
        if not ok_q:
            return False, q_reason

        if self.daily_realized_usd <= float(self.cfg.daily_loss_limit_usd):
            return False, "DAILY_LOSS_LIMIT"

        spread = float(ask) - float(bid)
        if spread > float(self.cfg.max_spread_usd):
            return False, f"SPREAD_HIGH({spread:.2f}>{self.cfg.max_spread_usd:.2f})"

        if float(p_shock) > float(hmm_p90):
            return False, f"HMM_SHOCK({p_shock:.3f}>{hmm_p90:.3f})"

        return True, "OK"

    def check_timeout_exit(self, now_ts: float, entry_ts: float) -> bool:
        return (float(now_ts) - float(entry_ts)) >= float(self.cfg.max_hold_sec)
