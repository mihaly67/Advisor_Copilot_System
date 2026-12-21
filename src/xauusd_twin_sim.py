#!/usr/bin/env python3
"""
Fast XAUUSD Broker Algo Twin + Multi-Scale Market Regime Simulator ($20k).
Calibrated from /data/LGBM_copilot/state/broker_algo_profile_XAUUSD.json (1.3M ticks).
Contract: 1.00 lot * $1.00 move = $100.00 (0.01 lot * $1.00 = $1.00).
"""
import time
import numpy as np


def generate_xauusd_twin_market(n_steps: int = 172_800, dt: float = 0.5, seed: int = 42):
    rng = np.random.default_rng(seed)
    fair = np.empty(n_steps, dtype=np.float64)
    bid = np.empty(n_steps, dtype=np.float64)
    ask = np.empty(n_steps, dtype=np.float64)
    reg = np.empty(n_steps, dtype=np.int8)

    # Regimes: 0=Range, 1=TrendUp, 2=TrendDown, 3=VolShock
    P = np.array([
        [0.9988, 0.0005, 0.0005, 0.0002],
        [0.0008, 0.9989, 0.0001, 0.0002],
        [0.0008, 0.0001, 0.9989, 0.0002],
        [0.0030, 0.0010, 0.0010, 0.9950],
    ])
    # XAUUSD drifts (~$0.7/min trend) & vols calibrated to macro $16.73 / 21m
    drift_table = np.array([0.0, 0.006, -0.006, 0.0])
    fair_vol = np.array([0.09, 0.12, 0.12, 0.30])

    cur_reg = 0
    cur_fair = 3635.0
    meso_wave = 0.0
    algo_off = 0.0
    meso_phase = 0.0

    u_reg = rng.random(n_steps)
    z_fair = rng.standard_normal(n_steps)
    z_algo = rng.standard_normal(n_steps)
    u_burst = rng.random(n_steps)
    u_spread = rng.random(n_steps)

    for i in range(n_steps):
        probs = P[cur_reg]
        c = 0.0
        for r in range(4):
            c += probs[r]
            if u_reg[i] <= c:
                cur_reg = r
                break
        reg[i] = cur_reg

        # Meso swing/shoulder wave (~2.8m period, $3.5-$12 amplitude)
        meso_phase += 0.022 + 0.006 * z_fair[i]
        meso_wave = 0.988 * meso_wave + 0.085 * np.sin(meso_phase)

        cur_fair += drift_table[cur_reg] + fair_vol[cur_reg] * z_fair[i]

        # Bounded Broker Algo Channel: micro_10s p90=$1.06, p95=$1.39, meso_60s p90=$2.59
        theta = 0.16 if abs(algo_off) < 1.4 else 0.32
        sigma_a = 0.19 if cur_reg != 3 else 0.48
        algo_off = (1.0 - theta) * algo_off + sigma_a * z_algo[i]

        if u_burst[i] < 0.0025:
            algo_off += rng.choice([-1.0, 1.0]) * rng.uniform(1.2, 4.0)
        algo_off = np.clip(algo_off, -10.0, 10.0)

        mid = cur_fair + 0.35 * meso_wave + algo_off

        # Calibrated XAUUSD spread: p50=$0.08, p90=$0.12, p99=$0.15, shock=$0.35-$1.20
        if cur_reg == 3 or u_spread[i] > 0.99:
            sp = 0.28 + 0.60 * (u_spread[i] - 0.99) * 100.0 if u_spread[i] > 0.99 else 0.16
        elif u_spread[i] > 0.90:
            sp = 0.12
        else:
            sp = 0.08

        fair[i] = cur_fair
        bid[i] = mid - 0.5 * sp
        ask[i] = mid + 0.5 * sp

    return bid, ask, fair, reg


def run_xauusd_copilot_sim(
    bid: np.ndarray,
    ask: np.ndarray,
    lot: float = 0.01,
    max_pos: int = 12,
    basket_tp_mult: float = 1.0,
    wrong_dir_cut_per_001: float = 0.45,
    init_bal: float = 20000.0,
):
    n = len(bid)
    bal = init_bal
    peak_eq = init_bal
    max_eq_dd = 0.0
    baskets_closed = 0
    cuts_count = 0
    breaks_count = 0
    max_open_seen = 0

    positions = []
    buy_bait = None
    sell_bait = None

    rng = np.random.default_rng(123)
    next_break_bal = init_bal + rng.uniform(5.0, 10.0)
    break_until_step = -1

    # XAUUSD contract: 100 * lot * dP (0.01 lot * $1.00 = $1.00)
    mult = 100.0 * lot
    scale_001 = lot / 0.01
    basket_tp = 0.90 * scale_001 * basket_tp_mult
    bait_dist = 0.85

    ema_fast = 0.5 * (bid[0] + ask[0])
    ema_slow = ema_fast

    for i in range(1, n):
        b, a = bid[i], ask[i]
        mid = 0.5 * (b + a)
        sp = a - b
        ema_fast = 0.85 * ema_fast + 0.15 * mid
        ema_slow = 0.98 * ema_slow + 0.02 * mid

        if buy_bait is not None and a <= buy_bait and len(positions) < max_pos:
            positions.append([1, a, mult])
            buy_bait = None
        if sell_bait is not None and b >= sell_bait and len(positions) < max_pos:
            positions.append([-1, b, mult])
            sell_bait = None

        float_pl = 0.0
        if positions:
            if len(positions) > max_open_seen:
                max_open_seen = len(positions)
            keep = []
            for d, px, m in positions:
                p_pl = (b - px) * m if d == 1 else (px - a) * m
                if wrong_dir_cut_per_001 > 0.0 and p_pl <= -wrong_dir_cut_per_001 * scale_001 and len(positions) >= 4:
                    bal += p_pl
                    cuts_count += 1
                else:
                    float_pl += p_pl
                    keep.append([d, px, m])
            positions = keep

        eq = bal + float_pl
        if eq > peak_eq:
            peak_eq = eq
        if peak_eq - eq > max_eq_dd:
            max_eq_dd = peak_eq - eq

        if len(positions) >= 2 and float_pl >= basket_tp:
            bal += float_pl
            positions.clear()
            buy_bait = None
            sell_bait = None
            baskets_closed += 1
            float_pl = 0.0

        if i < break_until_step:
            buy_bait = None
            sell_bait = None
            continue
        elif break_until_step > 0 and i >= break_until_step:
            break_until_step = -1
            next_break_bal = bal + rng.uniform(5.0, 10.0)
        elif bal >= next_break_bal:
            break_until_step = i + int(rng.uniform(10 * 60, 15 * 60) / 0.5)
            breaks_count += 1
            buy_bait = None
            sell_bait = None
            continue

        if sp > 0.25 or abs(mid - ema_fast) > 1.40:
            buy_bait = None
            sell_bait = None
            continue

        if i % 2 == 0 and len(positions) < max_pos:
            bias = 1 if ema_fast > ema_slow else -1
            b_d = bait_dist if bias == 1 else bait_dist * 1.6
            s_d = bait_dist if bias == -1 else bait_dist * 1.6
            buy_bait = b - b_d
            sell_bait = a + s_d

    final_float = sum(((bid[-1] - px) * m if d == 1 else (px - ask[-1]) * m) for d, px, m in positions)
    return {
        "net_pl": round(bal + final_float - init_bal, 2),
        "bal_pl": round(bal - init_bal, 2),
        "max_eq_dd": round(max_eq_dd, 2),
        "baskets": baskets_closed,
        "cuts": cuts_count,
        "breaks": breaks_count,
        "max_pos_seen": max_open_seen,
    }


def main():
    t0 = time.time()
    seeds = [7, 42, 99, 2026, 777]
    markets = [generate_xauusd_twin_market(172_800, 0.5, seed=s) for s in seeds]
    print(f"Generated 5 x 24h XAUUSD twin markets in {time.time()-t0:.2f}s")
    print(f"{'Lot':>5} {'MaxP':>4} {'Cut$':>5} | {'Avg24hPL':>9} {'Min24hPL':>9} {'WorstDD':>8} {'AvgBrk':>6}")
    print("-" * 60)
    configs = [
        (0.01, 12, 0.45, 1.0),
        (0.02, 12, 0.45, 1.0),
        (0.03, 12, 0.45, 1.0),
        (0.03,  8, 0.45, 1.2),
        (0.05,  8, 0.45, 1.2),
    ]
    for lot, mp, cut, tpx in configs:
        pls, dds, brks = [], [], []
        for bid, ask, _, _ in markets:
            r = run_xauusd_copilot_sim(bid, ask, lot=lot, max_pos=mp, basket_tp_mult=tpx, wrong_dir_cut_per_001=cut)
            pls.append(r["net_pl"])
            dds.append(r["max_eq_dd"])
            brks.append(r["breaks"])
        print(f"{lot:5.2f} {mp:4d} {cut:5.2f} | {sum(pls)/len(pls):+9.2f} {min(pls):+9.2f} {max(dds):8.2f} {sum(brks)/len(brks):6.1f}")


if __name__ == "__main__":
    main()
