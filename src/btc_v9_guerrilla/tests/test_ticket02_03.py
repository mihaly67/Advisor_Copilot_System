#!/usr/bin/env python3
"""Unit & smoke tests for TICKET-03 (guard), TICKET-02 (shadow/demo runner), and Launcher."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v9_guerrilla.guard import GuardConfig, GuerrillaHardGuard
from btc_v9_guerrilla.live_runner import (
    Guerrilla5mLiveRunner,
    build_daily_summary,
    load_history_init_5m,
)


class _FakeBundle:
    """Deterministic fake bundle for fast runner execution tests."""

    def __init__(self, sig_side: int = 1, p_lr: float = 0.70, p_shock: float = 0.10, hmm_p90: float = 0.90) -> None:
        self.hmm_p90 = hmm_p90
        self.prob_threshold = 0.53
        self.sig_side = sig_side
        self.p_lr = p_lr
        self.p_shock = p_shock
        self.tactic_params = {
            "sl_mult": 1.5,
            "tp_mult": 2.0,
            "support_offset_atr": 0.75,
            "lot_size": 0.01,
        }

    def score_bars(self, df_5m: pd.DataFrame, min_warmup_bars: int = 40):
        n = len(df_5m)
        sig = np.zeros(n, dtype=np.int8)
        ps = np.full(n, self.p_shock, dtype=np.float64)
        plr = np.full(n, self.p_lr, dtype=np.float64)
        atr = np.full(n, 100.0, dtype=np.float64)
        if n > 0:
            sig[-1] = self.sig_side
        is_sh = ps > self.hmm_p90
        allowed = (sig != 0) & (np.arange(n) >= min_warmup_bars) & (~is_sh) & (plr >= self.prob_threshold)
        return {
            "ts": df_5m["ts"].to_numpy(dtype=np.int64),
            "sig_close_ts": df_5m["ts"].to_numpy(dtype=np.int64) + 299,
            "close": df_5m["close"].to_numpy(dtype=np.float64),
            "atr": atr,
            "signal_side": sig,
            "p_shock": ps,
            "is_shock": is_sh,
            "p_logreg": plr,
            "allowed": allowed,
        }


class _MockPushSock:
    def __init__(self) -> None:
        self.sent: list[str] = []

    def send_string(self, msg: str, flags: int = 0) -> None:
        self.sent.append(msg)


def _make_warmup_df(n: int = 60, start_ts: int = 1_798_000_200) -> pd.DataFrame:
    ts = np.arange(n, dtype=np.int64) * 300 + start_ts
    dt = pd.to_datetime(ts, unit="s", utc=True)
    return pd.DataFrame({
        "dt": dt,
        "ts": ts,
        "year": dt.year.astype(np.int32),
        "open": np.full(n, 50000.0),
        "high": np.full(n, 50050.0),
        "low": np.full(n, 49950.0),
        "close": np.full(n, 50000.0),
    })


def test_guard_all_hard_brakes() -> None:
    with tempfile.TemporaryDirectory() as td:
        ks_file = Path(td) / "killswitch"
        cfg = GuardConfig(
            max_spread_usd=12.0,
            daily_loss_limit_usd=-35.0,
            max_tick_stale_sec=15.0,
            max_bar_lag_sec=360.0,
            max_hold_sec=1200,
            killswitch_path=str(ks_file),
            killswitch_env="V9_TEST_KS",
        )
        g = GuerrillaHardGuard(cfg)
        now = 1_798_000_000.0
        base = dict(
            now_ts=now, last_tick_ts=now - 1.0, last_bar_close_ts=now - 10.0,
            bid=50000.0, ask=50005.0, p_shock=0.2, hmm_p90=0.95, open_legs=0, open_lot=0.0,
        )
        assert g.check_new_entry(**base) == (True, "OK")
        assert g.check_new_entry(**{**base, "ask": 50025.0})[0] is False  # spread=$25
        assert "SPREAD_HIGH" in g.check_new_entry(**{**base, "ask": 50025.0})[1]
        assert g.check_new_entry(**{**base, "last_tick_ts": now - 20.0})[1] == "FEED_STALE"
        assert g.check_new_entry(**{**base, "last_bar_close_ts": now - 400.0})[1] == "BAR_LAG"
        assert "HMM_SHOCK" in g.check_new_entry(**{**base, "p_shock": 0.99})[1]
        assert g.check_new_entry(**{**base, "open_legs": 1, "open_lot": 0.01})[1] == "POS_CAP"

        # Support add-on blocked during shock / cap / spread
        assert g.check_support_addon(now, now - 1.0, 50000.0, 50005.0, 0.2, 0.95, False, 0.01) == (True, "OK")
        assert "HMM_SHOCK" in g.check_support_addon(now, now - 1.0, 50000.0, 50005.0, 0.99, 0.95, False, 0.01)[1]
        assert g.check_support_addon(now, now - 1.0, 50000.0, 50005.0, 0.2, 0.95, True, 0.02)[1] == "SUPPORT_CAP"
        assert "SPREAD_HIGH" in g.check_support_addon(now, now - 1.0, 50000.0, 50025.0, 0.2, 0.95, False, 0.01)[1]

        # Daily loss limit
        g.record_closed_trade(-36.0, now)
        assert g.check_new_entry(**base)[1] == "DAILY_LOSS_LIMIT"
        assert g.check_support_addon(now, now - 1.0, 50000.0, 50005.0, 0.2, 0.95, False, 0.01)[1] == "DAILY_LOSS_LIMIT"
        # Next UTC day resets limit
        assert g.check_new_entry(**{**base, "now_ts": now + 86400.0, "last_tick_ts": now + 86399.0, "last_bar_close_ts": now + 86390.0}) == (True, "OK")

        # 20m timeout
        assert g.check_timeout_exit(now + 1199.0, now) is False
        assert g.check_timeout_exit(now + 1200.0, now) is True

        # File & Env kill-switches
        ks_file.write_text("stop")
        assert "KILL_SWITCH" in g.check_new_entry(**base)[1]
        ks_file.unlink()
        os.environ["V9_TEST_KS"] = "1"
        try:
            assert "KILL_SWITCH" in g.check_new_entry(**base)[1]
        finally:
            os.environ.pop("V9_TEST_KS", None)
    print("PASS test_guard_all_hard_brakes")


def test_runner_shadow_sends_zero_orders() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        mock_sock = _MockPushSock()
        df_w = _make_warmup_df(60)
        t_last = int(df_w["ts"].iloc[-1])
        runner = Guerrilla5mLiveRunner(
            _FakeBundle(sig_side=1),  # type: ignore[arg-type]
            mode="shadow",
            symbol="BTCUSD",
            push_sock=mock_sock,  # MUST be ignored in shadow mode!
            signals_log_path=td_p / "sig.jsonl",
            trades_log_path=td_p / "tr.jsonl",
            status_path=td_p / "status.json",
            demo_state_path=td_p / "demo.json",
        )
        assert runner.push_sock is None
        runner.warmup_from_df(df_w)
        # First tick inside new bar, second tick closes it -> triggers virtual BUY
        runner.process_tick({"symbol": "BTCUSD", "bid": 50000.0, "ask": 50005.0}, now_ts=t_last + 305.0)
        runner.process_tick({"symbol": "BTCUSD", "bid": 50000.0, "ask": 50005.0}, now_ts=t_last + 605.0)
        assert runner.shadow_t2 is not None and runner.shadow_t6 is not None
        # Drop -0.8*ATR (80 pts) to fill shadow_t6 support (not shadow_t2!)
        runner.process_tick({"symbol": "BTCUSD", "bid": 49915.0, "ask": 49920.0}, now_ts=t_last + 650.0)
        assert runner.shadow_t6.has_support is True and runner.shadow_t2.has_support is False
        # Timeout at +20m closes both virtual books
        runner.process_tick({"symbol": "BTCUSD", "bid": 50010.0, "ask": 50015.0}, now_ts=t_last + 605.0 + 1205.0)
        assert runner.shadow_t2 is None and runner.shadow_t6 is None
        assert len(mock_sock.sent) == 0, f"Shadow mode MUST send 0 orders, got {mock_sock.sent}"
        assert (td_p / "status.json").exists()
        summary = build_daily_summary(td_p / "tr.jsonl", td_p / "summary.json")
        assert summary["books"]["shadow_t2"]["trades"] == 1
        assert summary["books"]["shadow_t6"]["trades"] == 1
        assert summary["books"]["shadow_t6"]["support_fills"] == 1
    print("PASS test_runner_shadow_sends_zero_orders")


def test_runner_demo_sends_exact_orders_and_protects_manual_tickets() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        mock_sock = _MockPushSock()
        df_w = _make_warmup_df(60)
        t_last = int(df_w["ts"].iloc[-1])
        runner = Guerrilla5mLiveRunner(
            _FakeBundle(sig_side=1),  # type: ignore[arg-type]
            mode="demo",
            symbol="BTCUSD",
            push_sock=mock_sock,
            signals_log_path=td_p / "sig.jsonl",
            trades_log_path=td_p / "tr.jsonl",
            status_path=td_p / "status.json",
            demo_state_path=td_p / "demo.json",
        )
        runner.warmup_from_df(df_w)
        # Pre-existing manual BUY ticket #99999 MUST NEVER be adopted or closed
        runner.process_tick(
            {"symbol": "BTCUSD", "bid": 50000.0, "ask": 50005.0, "pos_tickets": [99999], "pos_types": [1]},
            now_ts=t_last + 305.0,
        )
        # Close 5m bar -> fires MARKET_BUY|0.01
        runner.process_tick(
            {"symbol": "BTCUSD", "bid": 50000.0, "ask": 50005.0, "pos_tickets": [99999], "pos_types": [1]},
            now_ts=t_last + 605.0,
        )
        assert mock_sock.sent == ["MARKET_BUY|0.01"], f"Unexpected orders: {mock_sock.sent}"
        # Broker reports new bot ticket #1001 alongside manual #99999
        runner.process_tick(
            {"symbol": "BTCUSD", "bid": 50000.0, "ask": 50005.0, "pos_tickets": [99999, 1001], "pos_types": [1, 1]},
            now_ts=t_last + 607.0,
        )
        assert runner.owned_tickets == {1001}
        # Support crossing -> fires second MARKET_BUY|0.01 (capped at 2 legs!)
        runner.process_tick(
            {"symbol": "BTCUSD", "bid": 49915.0, "ask": 49920.0, "pos_tickets": [99999, 1001], "pos_types": [1, 1]},
            now_ts=t_last + 620.0,
        )
        assert mock_sock.sent == ["MARKET_BUY|0.01", "MARKET_BUY|0.01"]
        # Adopt support ticket #1002
        runner.process_tick(
            {"symbol": "BTCUSD", "bid": 49915.0, "ask": 49920.0, "pos_tickets": [99999, 1001, 1002], "pos_types": [1, 1, 1]},
            now_ts=t_last + 622.0,
        )
        assert runner.owned_tickets == {1001, 1002}
        # Further dip (above SL=49855) MUST NOT send a 3rd leg!
        runner.process_tick(
            {"symbol": "BTCUSD", "bid": 49880.0, "ask": 49885.0, "pos_tickets": [99999, 1001, 1002], "pos_types": [1, 1, 1]},
            now_ts=t_last + 630.0,
        )
        assert len(mock_sock.sent) == 2
        # Hit TP -> closes ONLY #1001 and #1002, NEVER #99999, NEVER CEASE_FIRE!
        runner.process_tick(
            {"symbol": "BTCUSD", "bid": 50220.0, "ask": 50225.0, "pos_tickets": [99999, 1001, 1002], "pos_types": [1, 1, 1]},
            now_ts=t_last + 700.0,
        )
        assert mock_sock.sent[2:] == ["CLOSE_POS|1001", "CLOSE_POS|1002"]
        assert all("99999" not in c and "CEASE_FIRE" not in c for c in mock_sock.sent)
    print("PASS test_runner_demo_sends_exact_orders_and_protects_manual_tickets")


def test_history_init_5m_warmup() -> None:
    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "history_init.csv"
        ts0 = 1_798_000_200
        rows = ["time,open,high,low,close"]
        for i in range(60):  # 60 M1 bars -> 12 5m bars (drop trailing incomplete -> 11 or 12)
            t = ts0 + i * 60
            px = 50000.0 + i
            rows.append(f"{t},{px},{px+5},{px-5},{px+1}")
        csv_p.write_text("\n".join(rows))
        df5 = load_history_init_5m(str(csv_p), max_bars=100, tz_offset_hours=1)
        assert len(df5) >= 11
        assert list(df5.columns) == ["dt", "ts", "year", "open", "high", "low", "close"]
        assert np.all(np.diff(df5["ts"].to_numpy()) == 300)

        # Auto-detect UTC+2 MT5 server clock (+7200s ahead of UTC now_ts)
        now_utc = 1_798_490_000  # e.g. 20:33 UTC
        csv_p2 = Path(td) / "history_init_utc2.csv"
        rows2 = ["time,open,high,low,close"]
        start_utc = now_utc - 60 * 60
        for i in range(61):
            t_srv = (start_utc + i * 60) + 7200  # IC Markets UTC+2!
            px = 49000.0 + i
            rows2.append(f"{t_srv},{px},{px+5},{px-5},{px+1}")
        csv_p2.write_text("\n".join(rows2))
        df5_auto = load_history_init_5m(str(csv_p2), max_bars=100, tz_offset_hours=None, now_ts=float(now_utc))
        assert len(df5_auto) >= 10
        assert int(df5_auto["ts"].iloc[-1]) <= now_utc, "Warmup bar must NEVER lie in the future!"
        assert int(df5_auto["ts"].iloc[-1]) + 300 <= now_utc + 60
    print("PASS test_history_init_5m_warmup")


def test_copilot_panel_v9_offscreen_smoke() -> None:
    import copilot_panel as cp_mod
    from PyQt6.QtWidgets import QApplication

    with tempfile.TemporaryDirectory() as td:
        orig_prefs = cp_mod.V9_PREFS_PATH
        orig_status = cp_mod.V9_STATUS_PATH
        orig_save_cfg = cp_mod.save_copilot_config
        cp_mod.V9_PREFS_PATH = str(Path(td) / "launcher_prefs.json")
        cp_mod.V9_STATUS_PATH = str(Path(td) / "v9_status.json")
        cp_mod.save_copilot_config = lambda cfg: None  # do not mutate live copilot_config.json!

        calls = {"start": [], "stop_v9": 0, "stop_legacy": 0, "ensure_legacy": 0}
        fake_pid = {"val": None}
        fake_status = {"mode": "off"}

        try:
            app = QApplication.instance() or QApplication([])
            # Temporarily patch class helpers to avoid spawning/killing any real processes
            orig_detect = cp_mod.CopilotControlPanel._detect_active_instrument
            orig_get_pid = cp_mod.CopilotControlPanel._get_v9_pid
            orig_start_v9 = cp_mod.CopilotControlPanel._start_v9_runner
            orig_stop_v9 = cp_mod.CopilotControlPanel._stop_v9_runner
            orig_stop_leg = cp_mod.CopilotControlPanel._stop_legacy_trader
            orig_ens_leg = cp_mod.CopilotControlPanel._ensure_trader_started
            orig_read_st = cp_mod.CopilotControlPanel._read_v9_status

            cp_mod.CopilotControlPanel._detect_active_instrument = lambda self: ("BTCUSD", "test")
            cp_mod.CopilotControlPanel._get_v9_pid = lambda self: fake_pid["val"]
            cp_mod.CopilotControlPanel._read_v9_status = lambda self: dict(fake_status)

            def _mock_start(self, mode: str):
                calls["start"].append(mode)
                fake_pid["val"] = 42424
                # Intentionally keep stale PID on fake_status first to verify PID check prevents stale "PAPÍR"!
                fake_status.update({"pid": 11111, "mode": "shadow", "active_legs": 9, "spread_usd": 99.0, "daily_realized_usd": -9.0, "daily_trades": 99})
                return 42424

            def _mock_stop_v9(self):
                calls["stop_v9"] += 1
                fake_pid["val"] = None
                fake_status["mode"] = "off"

            def _mock_stop_leg(self):
                calls["stop_legacy"] += 1

            def _mock_ens_leg(self):
                calls["ensure_legacy"] += 1

            cp_mod.CopilotControlPanel._start_v9_runner = _mock_start
            cp_mod.CopilotControlPanel._stop_v9_runner = _mock_stop_v9
            cp_mod.CopilotControlPanel._stop_legacy_trader = _mock_stop_leg
            cp_mod.CopilotControlPanel._ensure_trader_started = _mock_ens_leg

            win = cp_mod.CopilotControlPanel()
            # Avoid timer firing after teardown
            win.status_timer.stop()
            win.monitor_timer.stop()
            win.show()
            app.processEvents()

            assert win.width() == 640 and win.height() == 788, f"Unexpected size {win.size()}"
            assert hasattr(win, "btn_v9_off") and hasattr(win, "btn_v9_shadow") and hasattr(win, "btn_v9_demo")
            assert win.btn_diag.geometry().bottom() <= 788, f"Overflow: {win.btn_diag.geometry().bottom()}"
            assert win.v9_mode == "off"

            # Direct click: PAPÍR
            win.btn_v9_shadow.click()
            assert win.v9_mode == "shadow"
            assert calls["start"] == ["shadow"]
            assert calls["stop_legacy"] == 0
            assert "PAPÍR" in win.lbl_v9_stats.text()
            assert "Indul..." in win.lbl_v9_stats.text()  # stale PID rejected!

            # Direct click: DEMO (even while stale shadow JSON with PID 11111 exists!)
            win.cfg.trading_enabled = True
            win.btn_master.setChecked(True)
            win.btn_v9_demo.click()
            assert win.v9_mode == "demo"
            assert calls["start"] == ["shadow", "demo"]
            assert calls["stop_legacy"] == 1
            assert win.cfg.trading_enabled is False
            assert win.btn_master.isChecked() is False
            assert "DEMO" in win.lbl_v9_stats.text()
            assert "v9 DEMO aktív" in win.btn_master.text()
            assert "NEM FUT" not in win.lbl_status.text()

            # Once matching PID status arrives, live stats populate cleanly
            fake_status.update({"pid": 42424, "mode": "demo", "active_legs": 1, "spread_usd": 5.0, "daily_realized_usd": 2.5, "daily_trades": 3})
            win._refresh_v9_stats("BTCUSD")
            assert "Spd:$5.00" in win.lbl_v9_stats.text() and "Láb:1/2" in win.lbl_v9_stats.text()

            # _refresh_status must NOT show "NEM FUT!" warning while v9 DEMO is running
            orig_tr_run = cp_mod.CopilotControlPanel._is_trader_running
            cp_mod.CopilotControlPanel._is_trader_running = lambda self: False
            win._refresh_status()
            assert "v9 DEMO AKTÍV" in win.lbl_status.text()
            assert "NEM FUT" not in win.lbl_status.text()
            cp_mod.CopilotControlPanel._is_trader_running = orig_tr_run

            # Reverse mutual exclusion: turning legacy master ON stops v9 demo!
            win.btn_master.setChecked(True)
            win._on_master_toggled()
            assert win.v9_mode == "off"
            assert fake_pid["val"] is None
            assert calls["ensure_legacy"] == 1

            # Direct click: KI
            win.btn_v9_shadow.click()
            win.btn_v9_off.click()
            assert win.v9_mode == "off"

            # Restore class methods & close
            cp_mod.CopilotControlPanel._detect_active_instrument = orig_detect
            cp_mod.CopilotControlPanel._get_v9_pid = orig_get_pid
            cp_mod.CopilotControlPanel._start_v9_runner = orig_start_v9
            cp_mod.CopilotControlPanel._stop_v9_runner = orig_stop_v9
            cp_mod.CopilotControlPanel._stop_legacy_trader = orig_stop_leg
            cp_mod.CopilotControlPanel._ensure_trader_started = orig_ens_leg
            cp_mod.CopilotControlPanel._read_v9_status = orig_read_st
            win.close()
            del app
        finally:
            cp_mod.V9_PREFS_PATH = orig_prefs
            cp_mod.V9_STATUS_PATH = orig_status
            cp_mod.save_copilot_config = orig_save_cfg
    print("PASS test_copilot_panel_v9_offscreen_smoke")


def test_watchdog_skips_smc_trader_in_v9_demo() -> None:
    import scalper_watchdog as sw_mod

    with tempfile.TemporaryDirectory() as td:
        orig_base = sw_mod.BASE_DIR
        sw_mod.BASE_DIR = Path(td)
        try:
            st_dir = Path(td) / "state"
            st_dir.mkdir(parents=True, exist_ok=True)
            prefs = st_dir / "launcher_prefs.json"
            prefs.write_text(json.dumps({"v9_guerrilla_mode": "demo"}))
            wd = sw_mod.ScalperSystemWatchdog(symbol="BTCUSD")
            assert wd._is_v9_demo_active() is True
            prefs.write_text(json.dumps({"v9_guerrilla_mode": "shadow"}))
            # Note: mock pgrep absent so returns False when prefs is shadow
            orig_co = sw_mod.subprocess.check_output
            sw_mod.subprocess.check_output = lambda *a, **kw: ""
            try:
                assert wd._is_v9_demo_active() is False
            finally:
                sw_mod.subprocess.check_output = orig_co
        finally:
            sw_mod.BASE_DIR = orig_base
    print("PASS test_watchdog_skips_smc_trader_in_v9_demo")


def main() -> None:
    tests = [
        test_guard_all_hard_brakes,
        test_runner_shadow_sends_zero_orders,
        test_runner_demo_sends_exact_orders_and_protects_manual_tickets,
        test_history_init_5m_warmup,
        test_copilot_panel_v9_offscreen_smoke,
        test_watchdog_skips_smc_trader_in_v9_demo,
    ]
    for fn in tests:
        fn()
    print(f"\nALL {len(tests)}/{len(tests)} TICKET-02/03 & LAUNCHER TESTS PASSED")


if __name__ == "__main__":
    main()
