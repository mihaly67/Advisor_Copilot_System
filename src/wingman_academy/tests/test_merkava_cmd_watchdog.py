#!/usr/bin/env python3
"""Unit tests for Merkava Panel -> Bridge -> MT5 command hardening and Watchdog."""
import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

try:
    import pytest
except ImportError:
    pytest = None
import zmq

SRC_DIR = "/data/LGBM_copilot/src"
PANEL_DIR = "/data/LGBM_copilot/src/trading_panel"
for p in (SRC_DIR, PANEL_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import scalper_watchdog as sw
import live_data as ld
import scalper_v6_online_bridge as bridge


def test_modify_order_server_handles_watchdog_ping_without_touching_ea(tmp_path):
    hb_path = tmp_path / "hb.json"
    fake_tcp = MagicMock()
    fake_tcp.running = True
    fake_tcp.client_socket = object()
    fake_tcp.send_to_ea.return_value = True

    srv = bridge.ModifyOrderServer(fake_tcp, port=15558, heartbeat_path=str(hb_path))

    # WATCHDOG_PING must write heartbeat and NEVER forward to MT5 EA
    assert srv._handle_command("WATCHDOG_PING") is False
    fake_tcp.send_to_ea.assert_not_called()
    assert hb_path.exists()
    hb = json.loads(hb_path.read_text(encoding="utf-8"))
    assert hb["source"] == "watchdog_ping"
    assert hb["ea_connected"] is True
    assert hb["cmds_forwarded"] == 0

    # Real command must forward to MT5 EA and update heartbeat
    assert srv._handle_command("SET_MODE|LIMIT") is True
    fake_tcp.send_to_ea.assert_called_once_with("SET_MODE|LIMIT")
    hb2 = json.loads(hb_path.read_text(encoding="utf-8"))
    assert hb2["source"] == "cmd"
    assert hb2["cmds_forwarded"] == 1
    assert hb2["last_cmd_ok"] is True


def test_live_data_send_command_reconnects_and_fire_methods_no_nameerror(tmp_path):
    with patch.object(ld.LiveDataSource, "_zmq_loop", return_value=None):
        ds = ld.LiveDataSource(zmq_host="127.0.0.1", zmq_port=55557)
    try:
        bad_sock = MagicMock()
        bad_sock.send_string.side_effect = zmq.ZMQError("broken pipe")
        good_sock = MagicMock()

        def fake_reconnect():
            ds._cmd_socket = good_sock

        ds._cmd_socket = bad_sock
        with patch.object(ds, "_connect_cmd_socket", side_effect=fake_reconnect) as m_rec:
            assert ds.send_command("SET_MODE|STOP") is True
            assert m_rec.call_count == 1
            good_sock.send_string.assert_called_once_with("SET_MODE|STOP", zmq.DONTWAIT)
            assert ds.cmd_channel_ok is True

        # Ensure fire_buy and fire_sell do NOT raise NameError on undefined bracket_pts
        with patch.object(ds, "send_command", return_value=True) as m_send:
            assert ds.fire_buy({"bracket_pts": 0.0}) == 1
            assert ds.fire_sell({"bracket_pts": -1.0}) == 1
            assert ds.fire_buy(None) == 1
            assert ds.fire_sell(None) == 1
            assert m_send.call_count == 4
    finally:
        ds.shutdown()


def test_live_data_mt5_trade_alert_fresh_and_expired(tmp_path, monkeypatch):
    alert_file = tmp_path / "mt5_trade_alert.json"
    monkeypatch.setattr(ld, "MT5_ALERT_FILE", str(alert_file))

    with patch.object(ld.LiveDataSource, "_zmq_loop", return_value=None):
        ds = ld.LiveDataSource(zmq_host="127.0.0.1", zmq_port=55557)
    try:
        # Fresh alert
        alert_file.write_text(
            json.dumps({
                "ts": time.time(),
                "mt5_time": "23:00:11",
                "reason": "Market closed",
                "raw": "failed buy limit",
            }),
            encoding="utf-8",
        )
        ds._mt5_alert_last_check = 0.0
        got = ds.get_mt5_trade_alert(max_age_sec=35.0)
        assert got is not None
        assert got["reason"] == "Market closed"

        # Expired alert (>35s)
        alert_file.write_text(
            json.dumps({
                "ts": time.time() - 60.0,
                "mt5_time": "23:00:11",
                "reason": "Market closed",
                "raw": "failed buy limit",
            }),
            encoding="utf-8",
        )
        time.sleep(0.01)
        os.utime(alert_file, (time.time() + 1, time.time() + 1))
        ds._mt5_alert_last_check = 0.0
        assert ds.get_mt5_trade_alert(max_age_sec=35.0) is None
    finally:
        ds.shutdown()


def test_parse_mt5_rejection_line():
    mc = (
        "OP\t2\t23:00:11.768\tTrades\t"
        "'53025858': failed buy limit 0.39 BTCUSD at 48824.59 [Market closed]"
    )
    res = sw.parse_mt5_rejection_line(mc)
    assert res is not None
    assert res["mt5_time"] == "23:00:11"
    assert res["reason"] == "Market closed"

    at = (
        "AA\t2\t23:01:05.120\tTrades\t"
        "'53025858': failed market buy 0.01 BTCUSD [AutoTrading disabled by client]"
    )
    res2 = sw.parse_mt5_rejection_line(at)
    assert res2 is not None
    assert res2["reason"] == "AutoTrading disabled by client"

    benign = (
        "PE\t2\t23:06:26.416\tTrades\t"
        "'53025858': failed modify #0 buy 0 sl: 0.00 -> sl: 48960.34 [Position doesn't exist]"
    )
    assert sw.parse_mt5_rejection_line(benign) is None


def test_watchdog_check_command_pipeline_restarts_after_threshold():
    with patch.object(sw, "log_event"):
        wd = sw.ScalperSystemWatchdog(symbol="BTCUSD")
        wd.restart_component = MagicMock()
        wd.components["bridge"].is_alive = MagicMock(return_value=(True, 1234))
        wd.components["panel"].is_alive = MagicMock(return_value=(True, 5678))

        # Case A: 3 consecutive 5558 probe failures -> restart bridge
        with patch.object(sw, "is_port_listening", return_value=True), \
             patch.object(wd, "probe_bridge_cmd_channel", return_value=(False, "timeout")):
            for i in range(3):
                wd.last_cmd_probe_ts = 0.0
                wd.check_command_pipeline()
            wd.restart_component.assert_called_once_with(wd.components["bridge"])

        # Case B: bridge OK, 3 consecutive missing panel 5558 link -> restart panel
        wd.restart_component.reset_mock()
        wd.bridge_cmd_fail_streak = 0
        wd.panel_link_fail_streak = 0

        def fake_estab(pid, port):
            return port == 5557  # 5558 missing!

        with patch.object(sw, "is_port_listening", return_value=True), \
             patch.object(wd, "probe_bridge_cmd_channel", return_value=(True, "OK")), \
             patch.object(sw, "pid_has_estab_port", side_effect=fake_estab):
            for i in range(3):
                wd.last_cmd_probe_ts = 0.0
                wd.check_command_pipeline()
            wd.restart_component.assert_called_once_with(wd.components["panel"])


if __name__ == "__main__":
    import tempfile
    from types import SimpleNamespace

    class _MP:
        def setattr(self, obj, name, val):
            setattr(obj, name, val)

    with tempfile.TemporaryDirectory() as d:
        tp = Path(d)
        (tp / "t1").mkdir()
        test_modify_order_server_handles_watchdog_ping_without_touching_ea(tp / "t1")
        (tp / "t2").mkdir()
        test_live_data_send_command_reconnects_and_fire_methods_no_nameerror(tp / "t2")
        (tp / "t3").mkdir()
        orig_alert = ld.MT5_ALERT_FILE
        try:
            test_live_data_mt5_trade_alert_fresh_and_expired(tp / "t3", _MP())
        finally:
            ld.MT5_ALERT_FILE = orig_alert
        test_parse_mt5_rejection_line()
        test_watchdog_check_command_pipeline_restarts_after_threshold()
    print("✅ ALL 5 UNIT TESTS PASSED!")
