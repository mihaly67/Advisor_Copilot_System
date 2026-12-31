#!/usr/bin/env python3
"""Unit tests for Lab M (causality == 0.0, sticky pullback catch, rearguard breakdown)."""
import sys
import numpy as np

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from wingman_academy.lab_m_fortress_battle import (
    BASE_PARAMS,
    compute_causal_eyes_1s,
    generate_btc_poker_fortress_tape,
    sim_fortress_kernel,
)


def test_strict_causality_zero_leakage():
    bl, al, bmn, bmx, amn, amx = generate_btc_poker_fortress_tape(1200, seed=11)
    ref = compute_causal_eyes_1s(bl, al)

    bl2 = bl.copy()
    al2 = al.copy()
    bl2[600:] += 10000.0
    al2[600:] += 10000.0
    cor = compute_causal_eyes_1s(bl2, al2)
    trn = compute_causal_eyes_1s(bl[:600], al[:600])

    names = ("sig_dir", "atr_1m", "er_5m", "vol_shock", "r_15s", "smc_dir", "ema_disp_atr")
    for idx, nm in enumerate(names):
        d1 = float(np.max(np.abs(ref[idx][:600].astype(np.float64) - cor[idx][:600].astype(np.float64))))
        d2 = float(np.max(np.abs(ref[idx][:600].astype(np.float64) - trn[idx][:600].astype(np.float64))))
        assert d1 == 0.0, f"CORRUPTION LEAK in {nm}: {d1}"
        assert d2 == 0.0, f"TRUNCATION LEAK in {nm}: {d2}"


def test_sticky_pullback_catches_dip_without_rearguard_clip():
    # Uptrend (0..420), healthy -$45 dip to feed Layer 1 (420..465), then strong +$280 rally (465..700)!
    n = 700
    mid = np.empty(n, dtype=np.float64)
    for t in range(n):
        if t < 420:
            mid[t] = 49000.0 + 1.0 * t
        elif t < 465:
            mid[t] = 49420.0 - 1.0 * (t - 420)  # healthy -$45 dip
        else:
            mid[t] = 49375.0 + 1.4 * (t - 465)  # strong rally!
    bl = mid - 2.5
    al = mid + 2.5
    eyes = compute_causal_eyes_1s(bl, al)

    p = BASE_PARAMS.copy()
    p[0] = 0.60   # pb_base_atr (~$7.2 behind anchor)
    p[1] = 0.50   # pb_step_atr (~$6.0 step)
    p[2] = 3.0    # pb_rings
    p[4] = 2.50   # rg_buffer_atr safely behind pullback zone!
    p[7] = 10.0   # max_pos=10 so Layer 1 has plenty of slots to catch the dip!
    p[10] = 0.10  # low ER gate for deterministic test
    p[11] = 0.10
    p[12] = 90.0  # slower momentum entry so pullback ladder stays armed
    p[13] = 2.50  # hold through dip
    p[15] = 4.00
    p[16] = 0.0   # NEVER pull sticky pullback ladder!

    res = sim_fortress_kernel(
        bl, al, bl - 1.0, bl + 1.0, al - 1.0, al + 1.0,
        eyes[0], eyes[1], eyes[2], eyes[3], eyes[4], eyes[5], eyes[6],
        p, p, 0, 0, 200,
    )
    net_pnl, _, _, n_tr, _, _, _, _, pb_fills, rg_trig, _, _ = res
    assert pb_fills >= 1, f"Sticky pullback catcher should have filled on healthy dip: res={res}"
    assert rg_trig == 0, f"Rearguard should NOT clip on healthy dip: res={res}"
    assert net_pnl > 0.0, f"Expected profit after pullback catch + rally: res={res}"


def test_rearguard_triggers_on_true_crash():
    n = 800
    mid = np.empty(n, dtype=np.float64)
    for t in range(n):
        if t < 450:
            mid[t] = 49000.0 + 1.2 * t
        else:
            mid[t] = 49540.0 - 9.0 * (t - 450)  # true crash!
    bl = mid - 2.5
    al = mid + 2.5
    eyes = compute_causal_eyes_1s(bl, al)
    p = BASE_PARAMS.copy()
    p[10] = 0.10
    p[11] = 0.10
    p[15] = 100.0  # let rearguard fire instead of basket cut!
    res = sim_fortress_kernel(
        bl, al, bl - 1.0, bl + 1.0, al - 1.0, al + 1.0,
        eyes[0], eyes[1], eyes[2], eyes[3], eyes[4], eyes[5], eyes[6],
        p, p, 0, 0, 200,
    )
    assert res[9] >= 1, f"Expected 1:1 rearguard trigger on crash: res={res}"


def test_all_modes_finite():
    bl, al, bmn, bmx, amn, amx = generate_btc_poker_fortress_tape(2400, seed=55)
    eyes = compute_causal_eyes_1s(bl, al)
    for mode_id, adv in ((0, 0), (0, 1), (1, 0), (1, 1)):
        res = sim_fortress_kernel(
            bl, al, bmn, bmx, amn, amx,
            eyes[0], eyes[1], eyes[2], eyes[3], eyes[4], eyes[5], eyes[6],
            BASE_PARAMS, BASE_PARAMS, mode_id, adv, 300,
        )
        assert all(np.isfinite(float(x)) for x in res), f"Non-finite metric: {res}"


if __name__ == "__main__":
    test_strict_causality_zero_leakage()
    test_sticky_pullback_catches_dip_without_rearguard_clip()
    test_rearguard_triggers_on_true_crash()
    test_all_modes_finite()
    print("✅ ALL 4 LAB M FORTRESS TESTS PASSED (causality == 0.0, sticky pullback OK, rearguard OK)!")
