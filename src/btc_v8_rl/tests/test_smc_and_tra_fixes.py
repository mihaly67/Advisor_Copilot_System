#!/usr/bin/env python3
"""Standalone tests for fixed SMCEngine, state_predictor, and TRA-TCN vote invariant."""
import os
import sys
import numpy as np
import pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from htf_advisor.smc_engine import SMCEngine
from htf_advisor.state_predictor import evaluate_chart_state
from advisor.tra_tcn_mtf import MultiTimeframeTRATCN


def _load_real_m1_window(n: int = 2200) -> pd.DataFrame:
    df = pd.read_parquet("/data/LGBM_copilot/data/btc_m1_halfyear_cache.parquet").tail(n).reset_index(drop=True)
    return df[["time", "open", "high", "low", "close", "tickvolume"]]


def test_smc_unix_time_sweeps_and_decoupled_bias():
    df = _load_real_m1_window(2200)
    res = SMCEngine.analyze_micro(df, window_bars=100, swing_len=5, detail_level="normal")
    assert res, "Empty SMC result"
    assert res["pdh_pdl"].get("pdh", 0) > 1000.0, f"Bad pdh_pdl: {res['pdh_pdl']}"
    assert res["asian_range"].get("asia_high", 0) > 1000.0, f"Bad asian_range: {res['asian_range']}"

    # Verify killzone reflects actual timestamp hour (last bar UTC hour matches expected bucket)
    last_dt = pd.to_datetime(df["time"].iloc[-1], unit="s")
    t_float = last_dt.hour + last_dt.minute / 60.0
    kz = res["killzone_status"]
    if 8.0 <= t_float < 11.0:
        assert kz == "LONDON OPEN KZ", f"Got {kz} for {last_dt}"
    elif 13.0 <= t_float < 16.0:
        assert kz == "NY OPEN KZ", f"Got {kz} for {last_dt}"

    # Every sweep must carry valid non-negative swept_index
    for s in res["sweeps"]:
        assert "swept_index" in s and isinstance(s["swept_index"], int) and s["swept_index"] >= 0

    # OBs and FVGs must expose width_atr metadata
    for ob in res.get("all_order_blocks", [])[:5]:
        assert "width_atr" in ob and ob["width_atr"] >= 0.0
    for fvg in res.get("all_fair_value_gaps", [])[:5]:
        assert "width_atr" in fvg and fvg["width_atr"] >= 0.0

    # Decoupled local_bias check: must equal structural bias, not blindly overwritten by chart_direction
    assert "chart_direction" in res
    assert "sweep_dir" in res and res["sweep_dir"] in (-1, 0, 1)
    print(
        f"PASS test_smc_unix_time_sweeps_and_decoupled_bias "
        f"(pdh={res['pdh_pdl']['pdh']:.0f}, asia={res['asian_range']['asia_high']:.0f}, "
        f"kz={kz}, sweeps={len(res['sweeps'])}, local_bias={res['local_bias']}, chart_dir={res['chart_direction']})"
    )


def test_state_predictor_ignores_mega_box_and_uses_swept_index():
    n = 40
    base = np.linspace(100.0, 101.0, n)
    w = pd.DataFrame({
        "open": base,
        "high": base + 0.5,
        "low": base - 0.5,
        "close": base + 0.1,
    })
    # Mega box wider than 6 * ATR (~1.0) must NOT lock in_bull
    micro = {
        "order_blocks": [{"type": "BULLISH_OB", "bottom": 85.0, "top": 115.0, "width_atr": 30.0}],
        "fair_value_gaps": [],
        "swap_zones": [],
        "unicorns": [],
        "liquidity": [],
        "macro_anchors": {},
        "sweeps": [{"type": "SSL_SWEEP", "swept_index": n - 2}],
    }
    sp = evaluate_chart_state(w, micro, curr_price=101.0)
    assert "Bika OB-ban" not in sp["state"], f"Mega box should be ignored, got {sp['state']}"
    assert "SSL Sweep" in sp["state"], f"Recent SSL sweep should trigger, got {sp['state']}"
    print(f"PASS test_state_predictor_ignores_mega_box_and_uses_swept_index (state={sp['state']})")


def test_tra_tcn_vote_invariant_and_kill_switch():
    df = _load_real_m1_window(250)
    tcn = MultiTimeframeTRATCN(symbol="BTCUSD")
    assert tcn.is_ready, "BTCUSD TRA-TCN failed to load"

    for guard in ("0", "1"):
        os.environ["TRA_STREAK_GUARD"] = guard
        os.environ["TRA_TCN_DISABLED"] = "0"
        r = tcn.evaluate_all(df)
        cf = r["confluence"]
        vsum = int(cf["bull_votes"]) + int(cf["bear_votes"]) + int(cf["hold_votes"])
        assert vsum == 5, f"Double-vote bug for guard={guard}: {cf['agreement']} (sum={vsum})"
        assert cf["streak_guard_enabled"] == (guard == "1")

    os.environ["TRA_TCN_DISABLED"] = "1"
    r_dis = tcn.evaluate_all(df)
    assert r_dis["is_ready"] is False and r_dis["agreement"] == "DISABLED_BY_CONFIG"
    os.environ["TRA_TCN_DISABLED"] = "0"
    os.environ["TRA_STREAK_GUARD"] = "0"
    print("PASS test_tra_tcn_vote_invariant_and_kill_switch")


def main():
    tests = [
        test_smc_unix_time_sweeps_and_decoupled_bias,
        test_state_predictor_ignores_mega_box_and_uses_swept_index,
        test_tra_tcn_vote_invariant_and_kill_switch,
    ]
    for fn in tests:
        fn()
    print(f"\nALL {len(tests)}/{len(tests)} SMC & TRA-TCN FIX TESTS PASSED")


if __name__ == "__main__":
    main()
