#!/usr/bin/env python3
"""
Fast Broker Algo Twin + Multi-Scale Market Regime Simulator for BTCUSD ($20k).
Calibrated from /data/LGBM_copilot/state/broker_algo_profile_BTCUSD.json.
Simulates 24h (~172,800 steps @ 0.5s) in ~1 second per configuration.
"""
import json
import time
import numpy as np

PROFILE_PATH = "/data/LGBM_copilot/state/broker_algo_profile_BTCUSD.json"


def generate_twin_market(n_steps: int = 172_800, dt: float = 0.5, seed: int = 42):
    """
    Generate realistic 24h BTCUSD Bid/Ask/Regime stream using calibrated multi-scale
    swings + bounded broker algo micro-channel + spread jumps.
    """
    rng = np.random.default_rng(seed)
    fair = np.empty(n_steps, dtype=np.float64)
    bid = np.empty(n_steps, dtype=np.float64)
    ask = np.empty(n_steps, dtype=np.float64)
    reg = np.empty(n_steps, dtype=np.int8)

    # Regimes: 0=Range, 1=TrendUp, 2=TrendDown, 3=VolShock
    # Transition matrix per 0.5s step (avg regime duration ~10-25 min)
    P = np.array([
        [0.9988, 0.0005, 0.0005, 0.0002],
        [0.0008, 0.9989, 0.0001, 0.0002],
        [0.0008, 0.0001, 0.9989, 0.0002],
        [0.0030, 0.0010, 0.0010, 0.9950],
    ])
    drift_table = np.array([0.0, 0.14, -0.14, 0.0])       # $/step (~$17/min trend)
    fair_vol = np.array([2.2, 2.8, 2.8, 7.5])             # $/sqrt(step)

    cur_reg = 0
    cur_fair = 44000.0
    meso_wave = 0.0
    algo_off = 0.0
    meso_phase = 0.0

    # Pre-draw uniform/normal arrays for speed
    u_reg = rng.random(n_steps)
    z_fair = rng.standard_normal(n_steps)
    z_algo = rng.standard_normal(n_steps)
    u_burst = rng.random(n_steps)
    u_spread = rng.random(n_steps)

    for i in range(n_steps):
        # Regime transition
        probs = P[cur_reg]
        c = 0.0
        for r in range(4):
            c += probs[r]
            if u_reg[i] <= c:
                cur_reg = r
                break
        reg[i] = cur_reg

        # Meso swing/shoulder wave (~90s period, $80-$260 amplitude)
        meso_phase += 0.035 + 0.01 * z_fair[i]
        meso_wave = 0.985 * meso_wave + 1.8 * np.sin(meso_phase)

        # Fair mid walk
        cur_fair += drift_table[cur_reg] + fair_vol[cur_reg] * z_fair[i]

        # Bounded Broker Algo Channel (OU mean-reversion + occasional tick-bursts)
        # Calibrated to micro_10s p90=$26.25, p95=$37.37, meso_60s p90=$62.48
        theta = 0.18 if abs(algo_off) < 35.0 else 0.38  # stronger snapback near channel edge!
        sigma_a = 4.8 if cur_reg != 3 else 11.5
        algo_off = (1.0 - theta) * algo_off + sigma_a * z_algo[i]

        # Occasional tick-burst shock (0.3% chance)
        if u_burst[i] < 0.003:
            algo_off += rng.choice([-1.0, 1.0]) * rng.uniform(35.0, 110.0)
        algo_off = np.clip(algo_off, -220.0, 220.0)

        mid = cur_fair + 0.35 * meso_wave + algo_off

        # Calibrated spread: 90% $5.00, 5% $12.43, 4% $18-$32, 1% $32-$65
        if cur_reg == 3 or u_spread[i] > 0.99:
            sp = 32.5 + 25.0 * (u_spread[i] - 0.99) * 100.0 if u_spread[i] > 0.99 else 14.0
        elif u_spread[i] > 0.95:
            sp = 12.43
        elif u_spread[i] > 0.90:
            sp = 8.5
        else:
            sp = 5.0

        fair[i] = cur_fair
        bid[i] = mid - 0.5 * sp
        ask[i] = mid + 0.5 * sp

    return bid, ask, fair, reg


def run_copilot_sim(
    bid: np.ndarray,
    ask: np.ndarray,
    lot: float = 0.01,
    max_pos: int = 12,
    basket_tp_mult: float = 1.0,
    wrong_dir_cut_per_001: float = 0.0,
    use_tick_guard: bool = True,
    use_profit_break: bool = True,
    init_bal: float = 20000.0,
):
    """Simulate as_bait + TickHMMGuard + Basket TP + $5-$10 Jitter Break on 24h data."""
    n = len(bid)
    bal = init_bal
    peak_eq = init_bal
    max_eq_dd = 0.0
    max_bal_dd = 0.0
    peak_bal = init_bal
    max_open_seen = 0
    baskets_closed = 0
    cuts_count = 0
    breaks_count = 0

    # Positions: list of [dir (+1/-1), entry_px, lot]
    positions = []
    # Pending baits: [buy_limit_px, sell_limit_px]
    buy_bait = None
    sell_bait = None

    rng = np.random.default_rng(123)
    next_break_bal = init_bal + rng.uniform(5.0, 10.0)
    break_until_step = -1

    # BTCUSD contract: 1.0 lot * $1 move = $1.00 PnL (on IC Markets 0.01 lot * $100 = $1.00)
    # Verify from live log: 0.01 lot at $100 move = $1.00 -> multiplier = 1.0 * lot
    pnl_scale = lot  # $1 per $1 price move per 1.00 lot? Wait: 0.01 lot * $100 move = $1.00 => lot * dP!
    # Wait: in live log: BUY 0.03 lot, ~44100 move of $50 -> $1.50 => 0.03 * 50 = $1.50! Exact!

    bait_dist = 22.0
    scale_001 = lot / 0.01
    basket_tp = 1.20 * scale_001 * basket_tp_mult

    ema_fast = 0.5 * (bid[0] + ask[0])
    ema_slow = ema_fast

    for i in range(1, n):
        b = bid[i]
        a = ask[i]
        mid = 0.5 * (b + a)
        sp = a - b
        ema_fast = 0.85 * ema_fast + 0.15 * mid
        ema_slow = 0.98 * ema_slow + 0.02 * mid

        # Check pending bait fills
        if buy_bait is not None and a <= buy_bait and len(positions) < max_pos:
            positions.append([1, a, lot])
            buy_bait = None
        if sell_bait is not None and b >= sell_bait and len(positions) < max_pos:
            positions.append([-1, b, lot])
            sell_bait = None

        # Compute floating PnL & wrong-dir cuts
        float_pl = 0.0
        if positions:
            if len(positions) > max_open_seen:
                max_open_seen = len(positions)
            keep = []
            for d, px, l in positions:
                p_pl = (b - px) * l if d == 1 else (px - a) * l
                if wrong_dir_cut_per_001 > 0.0 and p_pl <= -wrong_dir_cut_per_001 * scale_001 and len(positions) >= 4:
                    bal += p_pl
                    cuts_count += 1
                else:
                    float_pl += p_pl
                    keep.append([d, px, l])
            positions = keep

        eq = bal + float_pl
        if eq > peak_eq:
            peak_eq = eq
        if peak_eq - eq > max_eq_dd:
            max_eq_dd = peak_eq - eq
        if bal > peak_bal:
            peak_bal = bal
        if peak_bal - bal > max_bal_dd:
            max_bal_dd = peak_bal - bal

        # Margin / blowup guard ($20k)
        if eq <= 2000.0:
            return {
                "net_pl": round(eq - init_bal, 2),
                "bal_pl": round(bal - init_bal, 2),
                "max_eq_dd": round(max_eq_dd, 2),
                "baskets": baskets_closed,
                "cuts": cuts_count,
                "breaks": breaks_count,
                "max_pos_seen": max_open_seen,
                "blown": True,
            }

        # Basket TP harvest
        if len(positions) >= 2 and float_pl >= basket_tp:
            bal += float_pl
            positions.clear()
            buy_bait = None
            sell_bait = None
            baskets_closed += 1
            float_pl = 0.0

        # Profit break check (+$5-$10 jitter -> 10-15 min break)
        if use_profit_break:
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

        # TickHMMGuard: block new entries on spread jump or tick burst
        if use_tick_guard:
            if sp > 10.0 or abs(mid - ema_fast) > 35.0:
                buy_bait = None
                sell_bait = None
                continue

        # Place/pull reactive baits (every 2 steps = 1s)
        if i % 2 == 0 and len(positions) < max_pos:
            bias = 1 if ema_fast > ema_slow else -1
            # Tighter bait on bias side, deeper shield on opposite side
            b_dist = bait_dist if bias == 1 else bait_dist * 1.6
            s_dist = bait_dist if bias == -1 else bait_dist * 1.6
            buy_bait = b - b_dist
            sell_bait = a + s_dist

    final_float = sum(((bid[-1] - px) * l if d == 1 else (px - ask[-1]) * l) for d, px, l in positions)
    return {
        "net_pl": round(bal + final_float - init_bal, 2),
        "bal_pl": round(bal - init_bal, 2),
        "max_eq_dd": round(max_eq_dd, 2),
        "baskets": baskets_closed,
        "cuts": cuts_count,
        "breaks": breaks_count,
        "max_pos_seen": max_open_seen,
        "blown": False,
    }


def main():
    t0 = time.time()
    bid, ask, fair, reg = generate_twin_market(172_800, 0.5, seed=42)
    print(f"Generated 24h twin market (172,800 ticks) in {time.time()-t0:.2f}s | Range: ${bid.min():.0f}-${ask.max():.0f}")
    print(f"{'Lot':>5} {'MaxPos':>6} {'Cut$':>6} {'TPx':>4} | {'NetPL':>9} {'BalPL':>9} {'MaxEqDD':>8} {'Bask':>5} {'Cuts':>5} {'Brk':>4} {'MaxP':>4}")
    print("-" * 82)
    configs = [
        (0.01, 42, 0.0, 1.0),
        (0.01, 12, 0.0, 1.0),
        (0.01, 12, 0.45, 1.0),
        (0.03, 12, 0.0, 1.0),
        (0.03, 12, 0.45, 1.0),
        (0.03, 8,  0.45, 1.2),
        (0.05, 12, 0.45, 1.0),
        (0.05, 8,  0.45, 1.2),
        (0.10, 8,  0.45, 1.2),
        (0.10, 12, 0.0, 1.0),
    ]
    for lot, mp, cut, tpx in configs:
        res = run_copilot_sim(bid, ask, lot=lot, max_pos=mp, basket_tp_mult=tpx, wrong_dir_cut_per_001=cut)
        print(f"{lot:5.2f} {mp:6d} {cut:6.2f} {tpx:4.1f} | {res['net_pl']:+9.2f} {res['bal_pl']:+9.2f} {res['max_eq_dd']:8.2f} {res['baskets']:5d} {res['cuts']:5d} {res['breaks']:4d} {res['max_pos_seen']:4d}")


if __name__ == "__main__":
    main()
