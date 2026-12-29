#!/usr/bin/env python3
"""
live_runner.py — TICKET-02 Standalone Shadow & Demo Runner for BTCUSD v9 5m Guerrilla.

Connects to the existing Scalper Online Bridge:
  - ZMQ SUB 5557 (`HUD ` / `TICK ` JSON payloads)
  - ZMQ PUSH 5558 (ONLY in `demo` mode; NEVER created or touched in `shadow` mode!)

Safety guarantees:
  - Strictly BTCUSD only (refuses any non-BTC symbol).
  - Forces `TRA_TCN_DISABLED=1` so legacy broken TRA-TCN never interferes.
  - Enforces all TICKET-03 `GuerrillaHardGuard` brakes in BOTH shadow and demo modes.
  - In `demo` mode, adopts ONLY newly opened tickets matching side & intent within 15s,
    persists owned tickets atomically, closes ONLY owned tickets via `CLOSE_POS|<tk>`,
    and NEVER sends `CEASE_FIRE` or touches manual positions!
  - Tracks parallel virtual `shadow_t2` (1 leg) and `shadow_t6` (max 1 protected support)
    ledgers on real live IC Markets bid/ask in BOTH modes.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TRA_TCN_DISABLED", "1")

import numpy as np
import pandas as pd

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

try:
    from instrument_config import MT5_TZ_OFFSET as DEFAULT_MT5_TZ_OFFSET
except Exception:
    DEFAULT_MT5_TZ_OFFSET = 1

from btc_v9_guerrilla import BAR_SEC, DEFAULT_BUNDLE_PATH, LOT_SIZE
from btc_v9_guerrilla.bundle import Guerrilla5mBundle
from btc_v9_guerrilla.guard import GuardConfig, GuerrillaHardGuard

DEFAULT_HISTORY_INIT = (
    "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/history_init.csv"
)
SIGNALS_LOG_PATH = Path("/data/LGBM_copilot/logs/v9_guerrilla_signals.jsonl")
TRADES_LOG_PATH = Path("/data/LGBM_copilot/logs/v9_guerrilla_trades.jsonl")
STATUS_PATH = Path("/data/LGBM_copilot/state/v9_guerrilla_status.json")
DEMO_STATE_PATH = Path("/data/LGBM_copilot/state/v9_guerrilla_demo_state.json")
REPORT_SUMMARY_PATH = Path("/data/LGBM_copilot/state/v9_guerrilla_daily_summary.json")

logger = logging.getLogger("v9_guerrilla")


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _is_btc_symbol(sym: str) -> bool:
    s = str(sym or "").upper()
    return "BTC" in s or "BITCOIN" in s


def load_history_init_5m(
    path: str,
    max_bars: int = 1200,
    tz_offset_hours: Optional[int] = None,
    now_ts: Optional[float] = None,
) -> pd.DataFrame:
    """
    Load MT5 `history_init.csv` M1 bars and aggregate strictly closed UTC 5m OHLC bars.
    When `tz_offset_hours` is None, auto-detects IC Markets server offset (UTC+2 winter /
    UTC+3 DST) from the fresh file tail vs `now_ts` so warmup bars NEVER sit in the future!
    """
    p = Path(path)
    if not p.exists():
        return pd.DataFrame(columns=["dt", "ts", "year", "open", "high", "low", "close"])
    df = pd.read_csv(p, usecols=["time", "open", "high", "low", "close"])
    if df.empty:
        return pd.DataFrame(columns=["dt", "ts", "year", "open", "high", "low", "close"])

    ref_now = int(time.time() if now_ts is None else now_ts)
    last_mt5 = int(df["time"].max())
    if tz_offset_hours is None:
        try:
            file_age = abs(ref_now - int(p.stat().st_mtime))
        except Exception:
            file_age = 1e9
        if now_ts is not None or file_age <= 86400:
            est = int(round((last_mt5 - ref_now) / 3600.0))
            eff_offset = max(-12, min(12, est))
        else:
            eff_offset = int(DEFAULT_MT5_TZ_OFFSET)
        logger.info(
            f"[HISTORY_INIT TZ] auto tz_offset={eff_offset:+d}h "
            f"(last_mt5={last_mt5}, ref_now={ref_now}, diff_s={last_mt5 - ref_now})"
        )
    else:
        eff_offset = int(tz_offset_hours)

    ts_utc = df["time"].astype("int64") - eff_offset * 3600
    bar_ts = (ts_utc // BAR_SEC) * BAR_SEC
    df = df.copy()
    df["bar_ts"] = bar_ts
    df["ts_utc"] = ts_utc
    df = df.sort_values("ts_utc", kind="mergesort")
    agg = df.groupby("bar_ts", sort=True).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        n_m1=("close", "count"),
        last_m1_ts=("ts_utc", "last"),
    ).reset_index().rename(columns={"bar_ts": "ts"})
    # Drop trailing incomplete 5m bar
    if len(agg) > 1:
        last_row = agg.iloc[-1]
        if int(last_row["last_m1_ts"]) < int(last_row["ts"]) + BAR_SEC - 60:
            agg = agg.iloc[:-1].reset_index(drop=True)
    # Hard safety: never keep warmup bars whose close lies in the future relative to ref_now!
    if tz_offset_hours is None or now_ts is not None:
        agg = agg.loc[(agg["ts"] + BAR_SEC) <= (ref_now + 60)].reset_index(drop=True)
    agg = agg.tail(int(max_bars)).reset_index(drop=True)
    if agg.empty:
        return pd.DataFrame(columns=["dt", "ts", "year", "open", "high", "low", "close"])
    agg["dt"] = pd.to_datetime(agg["ts"], unit="s", utc=True)
    agg["year"] = agg["dt"].dt.year.astype(np.int32)
    for col in ("open", "high", "low", "close"):
        agg[col] = agg[col].astype(np.float64)
    return agg[["dt", "ts", "year", "open", "high", "low", "close"]]


def build_daily_summary(
    trades_path: Path = TRADES_LOG_PATH,
    out_path: Optional[Path] = REPORT_SUMMARY_PATH,
) -> Dict[str, Any]:
    """Summarize closed trades JSONL across `shadow_t2`, `shadow_t6`, and `demo_t6`."""
    rows: List[Dict[str, Any]] = []
    if trades_path.exists():
        with open(trades_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except Exception:
                    continue

    def _agg(subset: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not subset:
            return {
                "trades": 0, "wr_pct": 0.0, "pf": 0.0, "net_usd": 0.0,
                "avg_spread_usd": 0.0, "avg_hold_min": 0.0, "support_fills": 0,
            }
        pnls = np.array([float(r.get("net_usd", 0.0)) for r in subset], dtype=np.float64)
        spds = np.array([float(r.get("entry_spread", 0.0)) for r in subset], dtype=np.float64)
        hlds = np.array([float(r.get("hold_min", 0.0)) for r in subset], dtype=np.float64)
        wins = pnls > 0.0
        gw = float(pnls[wins].sum())
        gl = float(np.abs(pnls[~wins]).sum())
        pf = (gw / gl) if gl > 1e-12 else (9.99 if gw > 0 else 0.0)
        return {
            "trades": int(len(subset)),
            "wr_pct": round(float(wins.mean() * 100.0), 1),
            "pf": round(pf, 3),
            "net_usd": round(float(pnls.sum()), 2),
            "avg_spread_usd": round(float(spds.mean()), 2),
            "avg_hold_min": round(float(hlds.mean()), 1),
            "support_fills": int(sum(1 for r in subset if r.get("has_support"))),
        }

    books = {b: _agg([r for r in rows if r.get("book") == b]) for b in ("shadow_t2", "shadow_t6", "demo_t6")}
    by_day: Dict[str, Dict[str, Any]] = {}
    days = sorted({str(r.get("exit_utc", ""))[:10] for r in rows if r.get("exit_utc")})
    for d in days:
        d_rows = [r for r in rows if str(r.get("exit_utc", ""))[:10] == d]
        by_day[d] = {b: _agg([r for r in d_rows if r.get("book") == b]) for b in ("shadow_t2", "shadow_t6", "demo_t6")}

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "trades_path": str(trades_path),
        "total_records": len(rows),
        "books": books,
        "by_day": by_day,
    }
    if out_path is not None:
        _atomic_write_json(out_path, summary)
    return summary


class _VirtualTrade:
    """Lightweight single-position tracker for shadow_t2 / shadow_t6."""

    __slots__ = (
        "book", "side", "entry_ts", "entry_px", "entry_spread", "atr",
        "sl_px", "tp_px", "sup_px", "enable_support", "has_support", "sup_entry_px",
        "lot_size", "p_logreg", "p_shock",
    )

    def __init__(
        self,
        book: str,
        side: int,
        entry_ts: float,
        entry_px: float,
        entry_spread: float,
        atr: float,
        sl_mult: float,
        tp_mult: float,
        support_offset_atr: float,
        enable_support: bool,
        lot_size: float,
        p_logreg: float,
        p_shock: float,
    ) -> None:
        self.book = book
        self.side = int(side)
        self.entry_ts = float(entry_ts)
        self.entry_px = float(entry_px)
        self.entry_spread = float(entry_spread)
        self.atr = float(atr)
        self.sl_px = entry_px - sl_mult * atr if side == 1 else entry_px + sl_mult * atr
        self.tp_px = entry_px + tp_mult * atr if side == 1 else entry_px - tp_mult * atr
        self.sup_px = entry_px - support_offset_atr * atr if side == 1 else entry_px + support_offset_atr * atr
        self.enable_support = bool(enable_support)
        self.has_support = False
        self.sup_entry_px = 0.0
        self.lot_size = float(lot_size)
        self.p_logreg = float(p_logreg)
        self.p_shock = float(p_shock)

    def pnl_usd(self, exit_px: float) -> float:
        pts = (exit_px - self.entry_px) if self.side == 1 else (self.entry_px - exit_px)
        if self.has_support:
            pts += (exit_px - self.sup_entry_px) if self.side == 1 else (self.sup_entry_px - exit_px)
        return round(pts * self.lot_size, 4)


class Guerrilla5mLiveRunner:
    def __init__(
        self,
        bundle: Guerrilla5mBundle,
        *,
        mode: str = "shadow",
        symbol: str = "BTCUSD",
        guard: Optional[GuerrillaHardGuard] = None,
        push_sock: Any = None,
        sub_port: int = 5557,
        push_port: int = 5558,
        max_bars_buffer: int = 1500,
        signals_log_path: Path = SIGNALS_LOG_PATH,
        trades_log_path: Path = TRADES_LOG_PATH,
        status_path: Path = STATUS_PATH,
        demo_state_path: Path = DEMO_STATE_PATH,
    ) -> None:
        if mode not in ("shadow", "demo"):
            raise ValueError(f"Unsupported mode={mode!r}; expected 'shadow' or 'demo'")
        if not _is_btc_symbol(symbol):
            raise ValueError(f"v9 Guerrilla is strictly BTCUSD-only, refused symbol={symbol!r}")

        self.bundle = bundle
        self.mode = mode
        self.symbol = symbol.upper()
        self.guard = guard if guard is not None else GuerrillaHardGuard(
            GuardConfig(lot_size=float(bundle.tactic_params.get("lot_size", LOT_SIZE)))
        )
        self.sub_port = int(sub_port)
        self.push_port = int(push_port)
        self.push_sock = push_sock if mode == "demo" else None
        self.max_bars_buffer = int(max_bars_buffer)

        self.signals_log_path = Path(signals_log_path)
        self.trades_log_path = Path(trades_log_path)
        self.status_path = Path(status_path)
        self.demo_state_path = Path(demo_state_path)

        tp = self.bundle.tactic_params
        self.sl_mult = float(tp.get("sl_mult", 1.5))
        self.tp_mult = float(tp.get("tp_mult", 2.0))
        self.support_offset_atr = float(tp.get("support_offset_atr", 0.75))
        self.lot_size = float(self.guard.cfg.lot_size)

        self.bars_df = pd.DataFrame(columns=["dt", "ts", "year", "open", "high", "low", "close"])
        self.cur_bar: Optional[Dict[str, float]] = None
        self.last_closed_bar_ts: int = 0
        self.last_closed_bar_close_ts: float = 0.0
        self.last_score: Dict[str, Any] = {
            "p_shock": 0.0,
            "is_shock": False,
            "p_logreg": None,
            "signal_side": 0,
            "atr": 0.0,
            "allowed": False,
            "skip_reason": "WARMING_UP",
        }

        self.last_bid: float = 0.0
        self.last_ask: float = 0.0
        self.last_tick_ts: float = 0.0
        self.last_status_write_ts: float = 0.0
        self.running: bool = False

        # Shadow books (always active in both modes)
        self.shadow_t2: Optional[_VirtualTrade] = None
        self.shadow_t6: Optional[_VirtualTrade] = None

        # Demo execution state (owned tickets strictly isolated from manual trades)
        self.demo_pos: Optional[_VirtualTrade] = None
        self.owned_tickets: Set[int] = set()
        self.last_mt5_tickets: Set[int] = set()
        self._pending_intent: Optional[Dict[str, Any]] = None
        self._last_close_send_ts: float = 0.0
        self._closing_active: bool = False
        self._close_reason: str = ""
        self._load_demo_state()

    def _load_demo_state(self) -> None:
        if self.mode != "demo" or not self.demo_state_path.exists():
            return
        try:
            with open(self.demo_state_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.owned_tickets = {int(t) for t in data.get("owned_tickets", [])}
        except Exception as e:
            logger.warning(f"Failed to load demo state: {e}")

    def _save_demo_state(self) -> None:
        if self.mode != "demo":
            return
        _atomic_write_json(self.demo_state_path, {
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "symbol": self.symbol,
            "owned_tickets": sorted(self.owned_tickets),
            "demo_open": self.demo_pos is not None,
            "daily_date_utc": self.guard.daily_date_utc,
            "daily_realized_usd": round(self.guard.daily_realized_usd, 4),
            "daily_trades": int(self.guard.daily_trades),
        })

    def warmup_from_df(self, df_5m: pd.DataFrame) -> Dict[str, Any]:
        if df_5m is None or df_5m.empty:
            return {"bars": 0, "ready": False}
        d = df_5m[["dt", "ts", "year", "open", "high", "low", "close"]].copy()
        d = d.sort_values("ts").drop_duplicates(subset=["ts"], keep="last").tail(self.max_bars_buffer).reset_index(drop=True)
        self.bars_df = d
        self.last_closed_bar_ts = int(d["ts"].iloc[-1])
        self.last_closed_bar_close_ts = float(self.last_closed_bar_ts + BAR_SEC - 1)
        sc = self.bundle.score_bars(self.bars_df, min_warmup_bars=40)
        if len(sc["ts"]) > 0:
            self.last_score = {
                "p_shock": round(float(sc["p_shock"][-1]), 4),
                "is_shock": bool(sc["is_shock"][-1]),
                "p_logreg": None if not np.isfinite(sc["p_logreg"][-1]) else round(float(sc["p_logreg"][-1]), 4),
                "signal_side": int(sc["signal_side"][-1]),
                "atr": round(float(sc["atr"][-1]), 2),
                "allowed": bool(sc["allowed"][-1]),
                "skip_reason": "WARMUP_DONE",
            }
        return {"bars": int(len(d)), "ready": bool(len(d) >= 40), "last_score": dict(self.last_score)}

    def _send_ea_cmd(self, cmd: str) -> bool:
        """Send an order command ONLY in `demo` mode; NEVER sends in `shadow` mode."""
        if self.mode != "demo" or self.push_sock is None:
            return False
        if cmd.startswith("CEASE_FIRE"):
            raise RuntimeError("SECURITY BLOCK: CEASE_FIRE is strictly forbidden in v9_guerrilla!")
        try:
            self.push_sock.send_string(cmd, 1)  # zmq.DONTWAIT == 1
            logger.info(f"[DEMO EA TX] {cmd}")
            return True
        except Exception as e:
            logger.error(f"EA command send failed ({cmd}): {e}")
            return False

    def _reconcile_mt5_positions(self, data: Dict[str, Any], now_ts: float) -> None:
        if "pos_tickets" not in data:
            return
        p_tix = [int(x) for x in (data.get("pos_tickets") or [])]
        p_typ = list(data.get("pos_types") or [])
        cur_set = set(p_tix)

        # Adopt ONLY newly opened tickets matching pending order intent & side within 15s
        if self.mode == "demo" and self._pending_intent is not None:
            intent = self._pending_intent
            if (now_ts - float(intent["ts"])) <= 15.0:
                pre_tix: Set[int] = intent["pre_tickets"]
                want_side = int(intent["side"])
                for idx, tk in enumerate(p_tix):
                    if tk in pre_tix or tk in self.owned_tickets:
                        continue
                    pt = int(p_typ[idx]) if idx < len(p_typ) else 0
                    if pt == want_side:
                        self.owned_tickets.add(tk)
                        logger.info(f"[DEMO ADOPT] Adopted owned ticket #{tk} (side={want_side}, kind={intent['kind']})")
                        self._pending_intent = None
                        self._save_demo_state()
                        break
            else:
                self._pending_intent = None

        # Prune closed owned tickets
        if self.mode == "demo" and self.owned_tickets:
            prev_owned = set(self.owned_tickets)
            self.owned_tickets.intersection_update(cur_set)
            if self.owned_tickets != prev_owned:
                self._save_demo_state()
            if self._closing_active and not self.owned_tickets:
                self._closing_active = False
                self.demo_pos = None
                self._save_demo_state()

        self.last_mt5_tickets = cur_set

    def _log_closed_trade(self, trade: _VirtualTrade, exit_ts: float, exit_px: float, reason: str) -> float:
        pnl = trade.pnl_usd(exit_px)
        hold_min = max(0.0, (float(exit_ts) - trade.entry_ts) / 60.0)
        rec = {
            "book": trade.book,
            "mode": self.mode,
            "symbol": self.symbol,
            "side": "BUY" if trade.side == 1 else "SELL",
            "entry_utc": datetime.fromtimestamp(trade.entry_ts, tz=timezone.utc).isoformat(),
            "exit_utc": datetime.fromtimestamp(float(exit_ts), tz=timezone.utc).isoformat(),
            "entry_px": round(trade.entry_px, 2),
            "exit_px": round(float(exit_px), 2),
            "entry_spread": round(trade.entry_spread, 2),
            "atr": round(trade.atr, 2),
            "has_support": bool(trade.has_support),
            "sup_entry_px": round(trade.sup_entry_px, 2) if trade.has_support else None,
            "lot_total": round(trade.lot_size * (2 if trade.has_support else 1), 2),
            "p_logreg": round(trade.p_logreg, 4),
            "p_shock": round(trade.p_shock, 4),
            "hold_min": round(hold_min, 2),
            "exit_reason": reason,
            "net_usd": round(pnl, 4),
        }
        _append_jsonl(self.trades_log_path, rec)
        logger.info(
            f"[CLOSE {trade.book}] {rec['side']} {rec['exit_reason']} "
            f"pnl=${rec['net_usd']:+.2f} hold={rec['hold_min']:.1f}m sup={rec['has_support']}"
        )
        return pnl

    def _manage_virtual_book(self, trade: Optional[_VirtualTrade], bid: float, ask: float, now_ts: float) -> Optional[_VirtualTrade]:
        if trade is None:
            return None
        exit_px = bid if trade.side == 1 else ask
        # A. Pessimistic SL strictly before TP, then 20m hard timeout
        hit_reason = ""
        if trade.side == 1:
            if bid <= trade.sl_px:
                hit_reason = "SL"
            elif bid >= trade.tp_px:
                hit_reason = "TP"
        else:
            if ask >= trade.sl_px:
                hit_reason = "SL"
            elif ask <= trade.tp_px:
                hit_reason = "TP"
        if not hit_reason and self.guard.check_timeout_exit(now_ts, trade.entry_ts):
            hit_reason = "TIMEOUT_20M"

        if hit_reason:
            pnl = self._log_closed_trade(trade, now_ts, exit_px, hit_reason)
            if self.mode == "shadow" and trade.book == "shadow_t6":
                self.guard.record_closed_trade(pnl, now_ts)
            return None

        # B. Capped 1 protected support add-on (only after surviving SL check)
        if trade.enable_support and not trade.has_support:
            crossed = (ask <= trade.sup_px) if trade.side == 1 else (bid >= trade.sup_px)
            if crossed:
                ok_s, _ = self.guard.check_support_addon(
                    now_ts=now_ts,
                    last_tick_ts=self.last_tick_ts,
                    bid=bid,
                    ask=ask,
                    p_shock=float(self.last_score.get("p_shock", 0.0)),
                    hmm_p90=float(self.bundle.hmm_p90),
                    has_support=trade.has_support,
                    open_lot=trade.lot_size,
                )
                if ok_s:
                    trade.has_support = True
                    trade.sup_entry_px = ask if trade.side == 1 else bid
                    logger.info(f"[SUPPORT {trade.book}] {'BUY' if trade.side==1 else 'SELL'} @{trade.sup_entry_px:.2f}")
        return trade

    def _manage_demo_position(self, bid: float, ask: float, now_ts: float) -> None:
        if self.mode != "demo" or self.demo_pos is None:
            return
        tr = self.demo_pos
        exit_px = bid if tr.side == 1 else ask

        if self._closing_active:
            if (now_ts - self._last_close_send_ts) >= 3.0 and self.owned_tickets:
                self._last_close_send_ts = now_ts
                for tk in sorted(self.owned_tickets):
                    self._send_ea_cmd(f"CLOSE_POS|{tk}")
            return

        hit_reason = ""
        if tr.side == 1:
            if bid <= tr.sl_px:
                hit_reason = "SL"
            elif bid >= tr.tp_px:
                hit_reason = "TP"
        else:
            if ask >= tr.sl_px:
                hit_reason = "SL"
            elif ask <= tr.tp_px:
                hit_reason = "TP"
        if not hit_reason and self.guard.check_timeout_exit(now_ts, tr.entry_ts):
            hit_reason = "TIMEOUT_20M"

        if hit_reason:
            pnl = self._log_closed_trade(tr, now_ts, exit_px, hit_reason)
            self.guard.record_closed_trade(pnl, now_ts)
            self._close_reason = hit_reason
            if self.owned_tickets:
                self._closing_active = True
                self._last_close_send_ts = now_ts
                for tk in sorted(self.owned_tickets):
                    self._send_ea_cmd(f"CLOSE_POS|{tk}")
            else:
                self.demo_pos = None
            self._save_demo_state()
            return

        # Capped 1 protected support add-on in demo mode
        if tr.enable_support and not tr.has_support:
            crossed = (ask <= tr.sup_px) if tr.side == 1 else (bid >= tr.sup_px)
            if crossed:
                ok_s, s_reason = self.guard.check_support_addon(
                    now_ts=now_ts,
                    last_tick_ts=self.last_tick_ts,
                    bid=bid,
                    ask=ask,
                    p_shock=float(self.last_score.get("p_shock", 0.0)),
                    hmm_p90=float(self.bundle.hmm_p90),
                    has_support=tr.has_support,
                    open_lot=tr.lot_size,
                )
                if ok_s:
                    op = "MARKET_BUY" if tr.side == 1 else "MARKET_SELL"
                    self._pending_intent = {
                        "ts": now_ts,
                        "side": tr.side,
                        "kind": "SUPPORT",
                        "pre_tickets": set(self.last_mt5_tickets),
                    }
                    if self._send_ea_cmd(f"{op}|{self.lot_size:.2f}"):
                        tr.has_support = True
                        tr.sup_entry_px = ask if tr.side == 1 else bid
                        self._save_demo_state()
                else:
                    logger.info(f"[DEMO SUPPORT SKIP] {s_reason}")

    def _on_closed_5m_bar(self, bar_row: Dict[str, Any], bid: float, ask: float, now_ts: float) -> None:
        new_row = pd.DataFrame([{
            "dt": pd.to_datetime(int(bar_row["ts"]), unit="s", utc=True),
            "ts": int(bar_row["ts"]),
            "year": int(datetime.fromtimestamp(int(bar_row["ts"]), tz=timezone.utc).year),
            "open": float(bar_row["open"]),
            "high": float(bar_row["high"]),
            "low": float(bar_row["low"]),
            "close": float(bar_row["close"]),
        }])
        self.bars_df = pd.concat([self.bars_df, new_row], ignore_index=True)
        if len(self.bars_df) > self.max_bars_buffer:
            self.bars_df = self.bars_df.iloc[-self.max_bars_buffer:].reset_index(drop=True)
        self.last_closed_bar_ts = int(bar_row["ts"])
        self.last_closed_bar_close_ts = float(self.last_closed_bar_ts + BAR_SEC - 1)

        sc = self.bundle.score_bars(self.bars_df, min_warmup_bars=40)
        sig = int(sc["signal_side"][-1])
        p_shock = float(sc["p_shock"][-1])
        is_shock = bool(sc["is_shock"][-1])
        p_lr_raw = float(sc["p_logreg"][-1])
        p_lr = None if not np.isfinite(p_lr_raw) else p_lr_raw
        atr = float(sc["atr"][-1])
        model_allowed = bool(sc["allowed"][-1])

        skip_reason = "NO_SIGNAL"
        if sig != 0:
            if not model_allowed:
                if len(self.bars_df) < 40:
                    skip_reason = "WARMING_UP"
                elif is_shock:
                    skip_reason = "HMM_SHOCK"
                else:
                    skip_reason = "LOW_LOGREG"
            else:
                active_legs = (
                    (1 if self.demo_pos is not None else 0)
                    if self.mode == "demo"
                    else (1 if self.shadow_t6 is not None else 0)
                )
                active_lot = (
                    (self.demo_pos.lot_size * (2 if self.demo_pos.has_support else 1))
                    if (self.mode == "demo" and self.demo_pos is not None)
                    else (
                        self.shadow_t6.lot_size * (2 if self.shadow_t6.has_support else 1)
                        if (self.mode == "shadow" and self.shadow_t6 is not None)
                        else 0.0
                    )
                )
                ok_g, g_reason = self.guard.check_new_entry(
                    now_ts=now_ts,
                    last_tick_ts=self.last_tick_ts,
                    last_bar_close_ts=self.last_closed_bar_close_ts,
                    bid=bid,
                    ask=ask,
                    p_shock=p_shock,
                    hmm_p90=float(self.bundle.hmm_p90),
                    open_legs=active_legs,
                    open_lot=active_lot,
                )
                if ok_g:
                    skip_reason = "OPENED"
                    fill_px = ask if sig == 1 else bid
                    spread = max(0.0, ask - bid)
                    # Parallel shadow trackers
                    if self.shadow_t2 is None:
                        self.shadow_t2 = _VirtualTrade(
                            "shadow_t2", sig, now_ts, fill_px, spread, atr,
                            self.sl_mult, self.tp_mult, self.support_offset_atr,
                            False, self.lot_size, float(p_lr_raw), p_shock,
                        )
                    if self.shadow_t6 is None:
                        self.shadow_t6 = _VirtualTrade(
                            "shadow_t6", sig, now_ts, fill_px, spread, atr,
                            self.sl_mult, self.tp_mult, self.support_offset_atr,
                            True, self.lot_size, float(p_lr_raw), p_shock,
                        )
                    # Live DEMO order (strictly opt-in!)
                    if self.mode == "demo" and self.demo_pos is None:
                        op = "MARKET_BUY" if sig == 1 else "MARKET_SELL"
                        self._pending_intent = {
                            "ts": now_ts,
                            "side": sig,
                            "kind": "BASE",
                            "pre_tickets": set(self.last_mt5_tickets),
                        }
                        if self._send_ea_cmd(f"{op}|{self.lot_size:.2f}"):
                            self.demo_pos = _VirtualTrade(
                                "demo_t6", sig, now_ts, fill_px, spread, atr,
                                self.sl_mult, self.tp_mult, self.support_offset_atr,
                                True, self.lot_size, float(p_lr_raw), p_shock,
                            )
                            self._save_demo_state()
                else:
                    skip_reason = g_reason

            _append_jsonl(self.signals_log_path, {
                "ts_utc": datetime.fromtimestamp(float(now_ts), tz=timezone.utc).isoformat(),
                "bar_ts": int(bar_row["ts"]),
                "mode": self.mode,
                "side": "BUY" if sig == 1 else "SELL",
                "p_logreg": None if p_lr is None else round(p_lr, 4),
                "thr": round(float(self.bundle.prob_threshold), 4),
                "hmm_p_shock": round(p_shock, 4),
                "hmm_p90": round(float(self.bundle.hmm_p90), 4),
                "spread_usd": round(max(0.0, ask - bid), 2),
                "atr": round(atr, 2),
                "skip_reason": skip_reason,
                "fill_px": round(ask if sig == 1 else bid, 2) if skip_reason == "OPENED" else None,
            })

        self.last_score = {
            "p_shock": round(p_shock, 4),
            "is_shock": is_shock,
            "p_logreg": None if p_lr is None else round(p_lr, 4),
            "signal_side": sig,
            "atr": round(atr, 2),
            "allowed": model_allowed,
            "skip_reason": skip_reason,
        }
        self.write_status(now_ts, force=True)

    def process_tick(self, data: Dict[str, Any], now_ts: Optional[float] = None) -> None:
        now = float(time.time() if now_ts is None else now_ts)
        inc_sym = str(data.get("symbol", "") or "")
        if inc_sym and not _is_btc_symbol(inc_sym):
            return
        bid = float(data.get("bid", 0.0) or 0.0)
        ask = float(data.get("ask", 0.0) or 0.0)
        if bid <= 0.0 or ask <= 0.0 or ask < bid:
            return

        self.last_bid = bid
        self.last_ask = ask
        self.last_tick_ts = now
        mid = 0.5 * (bid + ask)

        self._reconcile_mt5_positions(data, now)

        # Manage open shadow & demo positions every tick
        self.shadow_t2 = self._manage_virtual_book(self.shadow_t2, bid, ask, now)
        self.shadow_t6 = self._manage_virtual_book(self.shadow_t6, bid, ask, now)
        self._manage_demo_position(bid, ask, now)

        # Aggregate live 5m bar
        bar_ts = (int(now) // BAR_SEC) * BAR_SEC
        if self.cur_bar is None:
            self.cur_bar = {"ts": bar_ts, "open": mid, "high": mid, "low": mid, "close": mid}
        elif bar_ts > int(self.cur_bar["ts"]):
            closed = dict(self.cur_bar)
            self.cur_bar = {"ts": bar_ts, "open": mid, "high": mid, "low": mid, "close": mid}
            if int(closed["ts"]) > self.last_closed_bar_ts:
                self._on_closed_5m_bar(closed, bid, ask, now)
        else:
            if mid > self.cur_bar["high"]:
                self.cur_bar["high"] = mid
            if mid < self.cur_bar["low"]:
                self.cur_bar["low"] = mid
            self.cur_bar["close"] = mid

        self.write_status(now, force=False)

    def write_status(self, now_ts: float, force: bool = False) -> None:
        if (not force) and (now_ts - self.last_status_write_ts) < 5.0:
            return
        self.last_status_write_ts = now_ts
        ks, ks_reason = self.guard.is_killswitch_active()
        active_tr = self.demo_pos if self.mode == "demo" else self.shadow_t6
        legs = 0 if active_tr is None else (2 if active_tr.has_support else 1)
        hold_sec = 0 if active_tr is None else int(max(0.0, now_ts - active_tr.entry_ts))
        status = {
            "updated_utc": datetime.fromtimestamp(float(now_ts), tz=timezone.utc).isoformat(),
            "pid": os.getpid(),
            "mode": self.mode,
            "symbol": self.symbol,
            "ready": bool(len(self.bars_df) >= 40),
            "bars_buffered": int(len(self.bars_df)),
            "killswitch": ks,
            "killswitch_reason": ks_reason,
            "spread_usd": round(max(0.0, self.last_ask - self.last_bid), 2) if self.last_bid > 0 else 0.0,
            "active_legs": int(legs),
            "active_side": None if active_tr is None else ("BUY" if active_tr.side == 1 else "SELL"),
            "hold_sec": int(hold_sec),
            "owned_tickets": sorted(self.owned_tickets),
            "daily_realized_usd": round(float(self.guard.daily_realized_usd), 2),
            "daily_trades": int(self.guard.daily_trades),
            "daily_loss_limit_usd": float(self.guard.cfg.daily_loss_limit_usd),
            "max_spread_usd": float(self.guard.cfg.max_spread_usd),
            "hmm_p90": round(float(self.bundle.hmm_p90), 4),
            "prob_threshold": round(float(self.bundle.prob_threshold), 4),
            "last_score": dict(self.last_score),
        }
        try:
            _atomic_write_json(self.status_path, status)
        except Exception as e:
            logger.debug(f"Status write failed: {e}")

    def run_zmq(self) -> None:
        import zmq

        ctx = zmq.Context()
        sub = ctx.socket(zmq.SUB)
        sub.connect(f"tcp://127.0.0.1:{self.sub_port}")
        sub.setsockopt_string(zmq.SUBSCRIBE, "")
        sub.RCVTIMEO = 1000

        if self.mode == "demo" and self.push_sock is None:
            self.push_sock = ctx.socket(zmq.PUSH)
            self.push_sock.connect(f"tcp://127.0.0.1:{self.push_port}")

        self.running = True
        self.write_status(time.time(), force=True)
        logger.info(
            f"[START] v9 Guerrilla 5m | mode={self.mode.upper()} | symbol={self.symbol} "
            f"| bars={len(self.bars_df)} | sub={self.sub_port} | push={self.push_port if self.mode=='demo' else 'OFF'}"
        )
        try:
            while self.running:
                try:
                    msg = sub.recv_string()
                except zmq.Again:
                    self.write_status(time.time(), force=False)
                    continue
                if msg.startswith("HUD "):
                    self.process_tick(json.loads(msg[4:]))
                elif msg.startswith("TICK "):
                    self.process_tick(json.loads(msg[5:]))
        except KeyboardInterrupt:
            logger.info("Stopping v9 Guerrilla runner (KeyboardInterrupt).")
        finally:
            sub.close()
            if self.mode == "demo" and self.push_sock is not None:
                try:
                    self.push_sock.close()
                except Exception:
                    pass
            ctx.term()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    parser = argparse.ArgumentParser(description="BTCUSD v9 5m Guerrilla Shadow/Demo Runner")
    parser.add_argument("--mode", choices=["shadow", "demo"], default=os.environ.get("V9_GUERRILLA_MODE", "shadow"))
    parser.add_argument("--symbol", default=os.environ.get("INSTRUMENT", "BTCUSD"))
    parser.add_argument("--bundle", default=str(DEFAULT_BUNDLE_PATH))
    parser.add_argument("--sub-port", type=int, default=5557)
    parser.add_argument("--push-port", type=int, default=5558)
    parser.add_argument("--history-init", default=os.environ.get("HISTORY_INIT_PATH", DEFAULT_HISTORY_INIT))
    parser.add_argument("--lot", type=float, default=LOT_SIZE)
    parser.add_argument("--max-spread", type=float, default=12.0)
    parser.add_argument("--daily-loss-limit", type=float, default=-35.0)
    parser.add_argument("--dry-warmup-only", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()

    if args.report:
        summary = build_daily_summary()
        print(json.dumps(summary, indent=2))
        return

    if not _is_btc_symbol(args.symbol):
        logger.error(f"Refusing to start v9 Guerrilla on non-BTC symbol: {args.symbol}")
        sys.exit(2)

    t0 = time.time()
    bundle = Guerrilla5mBundle.load(args.bundle)
    guard = GuerrillaHardGuard(GuardConfig(
        lot_size=float(args.lot),
        max_total_lot=round(float(args.lot) * 2.0, 4),
        max_spread_usd=float(args.max_spread),
        daily_loss_limit_usd=float(args.daily_loss_limit),
    ))
    runner = Guerrilla5mLiveRunner(
        bundle,
        mode=args.mode,
        symbol=args.symbol,
        guard=guard,
        sub_port=args.sub_port,
        push_port=args.push_port,
    )
    df_init = load_history_init_5m(args.history_init, max_bars=1200)
    warm = runner.warmup_from_df(df_init)
    last_bar_utc = (
        datetime.fromtimestamp(int(df_init["ts"].iloc[-1]), tz=timezone.utc).isoformat()
        if not df_init.empty
        else None
    )
    elapsed = time.time() - t0
    logger.info(f"[WARMUP] {warm} last_closed_bar_utc={last_bar_utc} in {elapsed:.2f}s (mode={args.mode})")

    if args.dry_warmup_only:
        print(json.dumps({"ok": True, "elapsed_sec": round(elapsed, 3), "last_closed_bar_utc": last_bar_utc, "warmup": warm, "mode": args.mode}, indent=2))
        return

    runner.run_zmq()


if __name__ == "__main__":
    main()
