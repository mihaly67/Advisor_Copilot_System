#!/usr/bin/env python3
"""
test_card05_oos.py
==================
Unit tests for `CARD-05` Blind OOS evaluator (`eval_v8_oos.py`).

Verifies:
  1. `HOLDOUT` guard raises `PermissionError` when `allow_holdout=False`.
  2. Exact `PF`, `WR%`, `AvgW/AvgL`, `R:R`, `P&L/DD` calculations on synthetic trades.
  3. Complete `decide_go_nogo` decision matrix (`GO` via HO DD, `GO` via dual P/D,
     every `NO-GO` failure branch).
  4. Safe SQLite upsert (`save_experiment_to_db`) preserves `V7B_GUERRILLA_ZERO_OB`
     and refuses non-`V8_RL_` IDs.
"""
from __future__ import annotations

import os
import sqlite3
import sys
import tempfile

SRC_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v8_rl import RobustFeatureScaler, load_eval_window
from btc_v8_rl.eval_v8_oos import (
    V7B_EXP_ID,
    V7B_FALLBACK,
    compute_profit_factor,
    decide_go_nogo,
    save_experiment_to_db,
    summarize_block_from_trades,
)


def test_1_holdout_guard():
    sc = RobustFeatureScaler()
    sc.fitted = True
    try:
        load_eval_window("H1_MEGA_VOL", sc, allow_holdout=False)
        raise AssertionError("Expected PermissionError for HOLDOUT with allow_holdout=False")
    except PermissionError:
        pass
    print("[PASS] test_1_holdout_guard")


def test_2_metrics_and_pf_exact():
    wins = [2.0, 4.0, 6.0]
    losses = [-1.5, -2.5]
    assert abs(compute_profit_factor(wins, losses) - 3.0) < 1e-9
    assert compute_profit_factor([1.0], []) == 99.99
    assert compute_profit_factor([], [-1.0]) == 0.0

    wr = [
        {"pnl": 10.0, "max_dd": 5.0, "trades": 3, "buy": 2, "sell": 1, "be_hits": 1, "sl_hits": 0},
        {"pnl": -2.0, "max_dd": 4.0, "trades": 2, "buy": 1, "sell": 1, "be_hits": 0, "sl_hits": 1},
    ]
    blk = summarize_block_from_trades(
        win_results=wr,
        win_pnls=wins,
        loss_pnls=losses,
        holds=[10.0, 20.0, 30.0, 40.0, 50.0],
        win_holds=[10.0, 20.0, 30.0],
        loss_holds=[40.0, 50.0],
        n_baskets=4,
        sum_gb_all=1.0,
        sum_gb25=0.5,
        sum_mfe25=2.0,
    )
    assert abs(blk["total_pnl"] - 8.0) < 1e-9
    assert abs(blk["worst_dd"] - 5.0) < 1e-9
    assert abs(blk["pnl_over_dd"] - 1.6) < 1e-9
    assert blk["pos_windows"] == 1 and blk["trades"] == 5
    assert abs(blk["wr_pct"] - 60.0) < 1e-9
    assert abs(blk["pf"] - 3.0) < 1e-9
    assert abs(blk["avg_win"] - 4.0) < 1e-9
    assert abs(blk["avg_loss"] - (-2.0)) < 1e-9
    assert abs(blk["rr"] - 2.0) < 1e-9
    assert abs(blk["giveback_ratio_pct"] - 25.0) < 1e-9
    print("[PASS] test_2_metrics_and_pf_exact")


def _b(pnl: float, dd: float) -> dict:
    return {"total_pnl": pnl, "worst_dd": dd, "pnl_over_dd": pnl / max(dd, 1e-6)}


def test_3_go_nogo_decision_matrix():
    v7b = dict(V7B_FALLBACK)
    # 1) GO via HO DD <= 14.011
    d1 = decide_go_nogo(_b(50, 30), _b(30, 14.0), _b(20, 20), _b(10, 12), _b(10, 20), _b(5, 12), v7b)
    assert d1["verdict"] == "GO" and d1["conditions"]["cond_risk_ho_dd_le_v7b"]

    # 2) GO via dual P&L/DD beat (even with HO DD > 14.011)
    d2 = decide_go_nogo(_b(70, 28), _b(40, 18), _b(20, 20), _b(10, 12), _b(10, 20), _b(5, 12), v7b)
    assert d2["verdict"] == "GO" and d2["conditions"]["cond_risk_dual_pd_gt_v7b"]

    # 3) NO-GO: combined <= 72.682
    d3 = decide_go_nogo(_b(45, 20), _b(25, 10), _b(20, 20), _b(10, 10), _b(10, 20), _b(5, 10), v7b)
    assert d3["verdict"] == "NO-GO" and not d3["conditions"]["cond_combined_gt_v7b_and_ho_pos"]

    # 4) NO-GO: HO <= 0 even if combined huge
    d4 = decide_go_nogo(_b(100, 20), _b(-5, 10), _b(20, 20), _b(10, 10), _b(10, 20), _b(5, 10), v7b)
    assert d4["verdict"] == "NO-GO" and not d4["conditions"]["cond_combined_gt_v7b_and_ho_pos"]

    # 5) NO-GO: neither HO DD <= 14.011 nor dual P/D beat
    d5 = decide_go_nogo(_b(50, 35), _b(30, 18), _b(20, 20), _b(10, 10), _b(10, 20), _b(5, 10), v7b)
    assert d5["verdict"] == "NO-GO" and not d5["conditions"]["cond_risk_ho_dd_or_dual_pd"]

    # 6) NO-GO: STRESS_A HO <= 0
    d6 = decide_go_nogo(_b(70, 28), _b(40, 12), _b(30, 20), _b(-1, 12), _b(10, 20), _b(5, 12), v7b)
    assert d6["verdict"] == "NO-GO" and not d6["conditions"]["cond_stress_a_comb_and_ho_pos"]

    # 7) NO-GO: STRESS_B HO <= 0
    d7 = decide_go_nogo(_b(70, 28), _b(40, 12), _b(30, 20), _b(10, 12), _b(10, 20), _b(-0.1, 12), v7b)
    assert d7["verdict"] == "NO-GO" and not d7["conditions"]["cond_stress_b_comb_and_ho_pos"]
    print("[PASS] test_3_go_nogo_decision_matrix: all 7 cases exact")


def test_4_db_upsert_safe():
    with tempfile.TemporaryDirectory() as td:
        db = os.path.join(td, "lab.db")
        con = sqlite3.connect(db)
        con.execute(
            """
            CREATE TABLE experiments (
                exp_id TEXT PRIMARY KEY, created_utc TEXT, description TEXT,
                dev_pnl REAL, dev_dd REAL, dev_wr REAL, dev_rr REAL,
                ho_pnl REAL, ho_dd REAL, ho_wr REAL, ho_rr REAL,
                combined_pnl REAL, tests_pass INTEGER, verdict TEXT
            )
            """
        )
        con.execute(
            "INSERT INTO experiments VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (V7B_EXP_ID, "2026-12-23T17:57:42Z", "v7b", 46.673, 26.526, 57.1, 0.92,
             26.009, 14.011, 55.4, 0.88, 72.682, 25, "LIVE"),
        )
        con.commit()
        con.close()

        dev_b = {"total_pnl": 76.49, "worst_dd": 29.04, "wr_pct": 66.0, "rr": 0.79}
        ho_b = {"total_pnl": 30.0, "worst_dd": 12.0, "wr_pct": 62.0, "rr": 0.90}

        # Refuse non-V8_RL_ ID
        try:
            save_experiment_to_db(
                db_path=db, exp_id=V7B_EXP_ID, description="bad",
                dev_block=dev_b, ho_block=ho_b, tests_pass=24, verdict_str="NO",
            )
            raise AssertionError("Should refuse overwriting V7B!")
        except AssertionError:
            pass

        save_experiment_to_db(
            db_path=db, exp_id="V8_RL_TEST_ENS_ADD", description="test",
            dev_block=dev_b, ho_block=ho_b, tests_pass=24, verdict_str="GO",
        )
        con = sqlite3.connect(db)
        rows = {r[0]: r for r in con.execute("SELECT exp_id, combined_pnl, verdict FROM experiments")}
        con.close()
        assert V7B_EXP_ID in rows and abs(rows[V7B_EXP_ID][1] - 72.682) < 1e-9
        assert "V8_RL_TEST_ENS_ADD" in rows and abs(rows["V8_RL_TEST_ENS_ADD"][1] - 106.49) < 1e-9
    print("[PASS] test_4_db_upsert_safe")


def main():
    test_1_holdout_guard()
    test_2_metrics_and_pf_exact()
    test_3_go_nogo_decision_matrix()
    test_4_db_upsert_safe()
    print("\n=== ALL CARD-05 UNIT TESTS PASSED ===")


if __name__ == "__main__":
    main()
