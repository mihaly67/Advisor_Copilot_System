#!/usr/bin/env python3
"""
broker_algo_sim.py
==================
Nagysebességű (chart nélküli) 1 éves (525,600 M1 bár) szimulátor:
  - Valós BTCUSD 1M alap (M1_BTCUSD_20220103_20261030.csv utolsó 1 éve, $60k skálára normálva)
  - Ellenséges Bróker-Algó réteg: figyeli a robot nettó készletét (q) és közeli pendingjeit,
    negatív lebegőre és sáv-szélesítésre játszik a 4 éves 1M/15M/1H kanóc-korlátokon belül.
  - Valós súrlódás: $5.00 spread + 0.50-0.85s RTT csúszás.
  - Induló egyenleg: $100,000.00.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler


@dataclass
class SimConfig:
    name: str
    max_pos: int = 8
    lot_min: float = 0.01
    lot_max: float = 0.01
    entry_mode: str = "hybrid"          # "pending_only", "hybrid", "instant_only"
    tp_per_001: float = 0.15            # Egyedi zárás (0.01 lotra arányosítva; 0 = kikapcsolva)
    pair_prune_min: float = 0.0         # Páros nettó zárás (legjobb_nyerő + legrosszabb_vesztes >= X; 0 = kikapcsolva)
    basket_tp: float = 0.95             # Teljes kosár zárás (TotPL >= X; 0 = kikapcsolva)
    pend_dist_min: float = 12.0
    pend_dist_max: float = 48.0
    arena_reset_loss: float = -25.0     # Veszteség-reset küszöb (0 = nincs reset)
    use_online_rl: bool = False
    use_chart_smc: bool = False         # Csartelemző (SMC Bias, EQ, SSL/BSL Sweep) használata
    use_killzone_schedule: bool = False # Időfüggő szimuláció: Killzone-ban adv=0.0, azon kívül adv=1.0
    killzone_trade_only: bool = False   # Ha True, csak ICT Killzone-okban (08-11, 13-17, 19:30-22 CET) nyit
    close_on_kz_end: bool = False       # Ha True, Killzone végén minden nyitott pozíciót lezár
    adversarial_strength: float = 1.0   # 1.0 = teljes ellenséges Bróker-Algó
    spread_usd: float = 5.0             # Bróker spread ($5.00 BTCUSD)
    intrabar_mode: str = "ohlc"         # "ohlc" (O->L->H->C / O->H->L->C) vagy "close_only"
    limit_slip_max: float = 0.0         # Limit order max csúszás ($0.0 = pontos limit ár)
    stop_slip_min: float = 0.5          # Stop/Market RTT csúszás min
    stop_slip_max: float = 4.0          # Stop/Market RTT csúszás max
    use_bps_scaling: bool = True        # Ár-arányos (bps) spread/csúszás skálázás (4 éves ARCH/ár-drift audit alapján)
    initial_balance: float = 100000.0   # Induló tőke ($1,000 / $10,000 / $100,000)
    # Ütemezett profitzárás (Killzone vs Off-hours + volatilitás-szorzó)
    tp_kz: float = -1.0                 # Ha >= 0, Killzone-ban ezt használja tp_per_001 helyett
    tp_off: float = -1.0                # Ha >= 0, Killzone-on kívül ezt használja tp_per_001 helyett
    basket_tp_kz: float = -1.0          # Ha >= 0, Killzone-ban ezt használja basket_tp helyett
    basket_tp_off: float = -1.0         # Ha >= 0, Killzone-on kívül ezt használja basket_tp helyett
    tp_vol_mult: float = 0.0            # Volatilitás-arányos TP skálázás (0 = fix, >0 = skálázott)
    prune_min_pos: int = 3              # Hány nyitott pozíciótól induljon a páros nettó zárás
    # Pending geometria (egymáshoz és árfolyamhoz/volatilitáshoz viszonyított távolságok)
    pend_rings: int = 1                 # Hány gyűrű (pending / oldal) legyen kint egyszerre (1..4)
    pend_ring_step: float = 15.0        # Gyűrűk közötti alap távolság ($ @ 60k, árfolyammal skálázva)
    pend_geo_mult: float = 1.0          # Geometriai nyújtás gyűrűnként (pl. 1.0=egyenletes, 1.5=táguló)
    pend_vol_mult: float = 0.0          # Árfolyam/volatilitás dinamikus távolság-szorzó (0=fix bps, >0=ATR/vol)
    lot_mult: float = 1.0               # Instrumentum lot-szorzó (BTC=1.0, XAU=100.0, US500=10.0)
    ref_px: float = 60000.0             # Referencia árfolyam a bps skálázáshoz
    dist_scale: float = 1.0             # Távolság-skálázás (BTC=1.0, XAU=0.05, US500=0.15)


def load_1year_bars(csv_path: str = "/data/dev/LGB_copilot_system/RAW_CSV/BTCUSD/M1_BTCUSD_20220103_20261030.csv", n_bars: int = 525600, scale_to: float = 60000.0):
    """Betölti az utolsó 1 év (525,600 M1 bár) adatait + előszámolja a gyors SMC csartelemző jeleket és a Killzone maszkot."""
    df = pd.read_csv(csv_path, usecols=["Timestamp", "Open", "High", "Low", "Close"]).tail(n_bars).reset_index(drop=True)
    dt = pd.to_datetime(df["Timestamp"])
    # Magyar idő (CET/CEST) Killzone maszk: 08:00-11:00, 13:00-17:00, 19:30-22:00
    hhmm = dt.dt.hour * 60 + dt.dt.minute
    in_kz = (
        ((hhmm >= 8 * 60) & (hhmm < 11 * 60))
        | ((hhmm >= 13 * 60) & (hhmm < 17 * 60))
        | ((hhmm >= 19 * 60 + 30) & (hhmm < 22 * 60))
    ).values.astype(np.int8)

    scale = (scale_to / float(df["Close"].iloc[0])) if scale_to > 0 else 1.0
    o = (df["Open"].values * scale).astype(np.float64)
    h = (df["High"].values * scale).astype(np.float64)
    l = (df["Low"].values * scale).astype(np.float64)
    c = (df["Close"].values * scale).astype(np.float64)

    # Gyors vektorizált SMC csartelemző (15M-es struktúra + 1M likviditás-sweep):
    s_h = pd.Series(h)
    s_l = pd.Series(l)
    s_c = pd.Series(c)
    # 60 perces EQ (50% prémium/diszkont sáv) & Bias
    roll_hi60 = s_h.rolling(60, min_periods=1).max().values
    roll_lo60 = s_l.rolling(60, min_periods=1).min().values
    eq60 = (roll_hi60 + roll_lo60) * 0.5
    ema_fast = s_c.ewm(span=15, adjust=False).mean().values
    ema_slow = s_c.ewm(span=60, adjust=False).mean().values
    # +1 = BULLISH, -1 = BEARISH
    smc_bias = np.where(ema_fast >= ema_slow, 1, -1).astype(np.int8)

    # 20 perces swing High / Low likviditás-sweep (BSL / SSL):
    prev_hi20 = s_h.shift(1).rolling(20, min_periods=5).max().bfill().values
    prev_lo20 = s_l.shift(1).rolling(20, min_periods=5).min().bfill().values
    # SSL_SWEEP (+1): leszúrt prev_lo20 alá és visszazárt fölé (vételi csapda!)
    ssl_sweep = ((l < prev_lo20) & (c > prev_lo20)).astype(np.int8)
    # BSL_SWEEP (-1): felszúrt prev_hi20 fölé és visszazárt alá (eladási csapda!)
    bsl_sweep = ((h > prev_hi20) & (c < prev_hi20)).astype(np.int8)

    return o, h, l, c, smc_bias, eq60, ssl_sweep, bsl_sweep, in_kz


def run_1year_sim(cfg: SimConfig, bars: tuple, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    o_arr, h_arr, l_arr, c_arr, smc_bias_arr, eq60_arr, ssl_arr, bsl_arr, in_kz_arr = bars
    n = len(c_arr)

    balance = float(cfg.initial_balance)
    peak_equity = float(cfg.initial_balance)
    max_dd_usd = 0.0
    max_dd_pct = 0.0
    spread = cfg.spread_usd
    kz_closes = 0
    stopped_out = False

    # Nyitott pozíciók: list of [side (+1 BUY, -1 SELL), entry_px, lot]
    positions = []
    # Pendingek: list of [kind ("BL", "SL", "BS", "SS"), price, lot]
    pendings = []

    total_trades = 0
    winning_closes = 0
    losing_closes = 0
    gross_profit = 0.0
    gross_loss = 0.0
    basket_harvests = 0
    pair_prunes = 0
    resets = 0

    # Online RL (3-karú Bandit)
    rl_arms = None
    rl_scaler = None
    prev_feat = None
    prev_arm = 0
    prev_eq = 100000.0
    cur_arm = 1
    if cfg.use_online_rl:
        rl_scaler = StandardScaler()
        rl_arms = {
            a: SGDRegressor(loss="squared_error", learning_rate="invscaling", eta0=0.015, random_state=seed + a)
            for a in (0, 1, 2)
        }
        dummy_x = np.zeros((2, 5))
        rl_scaler.fit(dummy_x)
        for a in (0, 1, 2):
            rl_arms[a].partial_fit(dummy_x, np.zeros(2))

    # Bróker-Algó kumulatív eltolása (a csatornán belül maradva, max ±$140 drift)
    algo_offset = 0.0
    eq_curve_samples = []

    for i in range(1, n):
        # Alap 1M bár
        bar_o = o_arr[i] + algo_offset
        bar_h = h_arr[i] + algo_offset
        bar_l = l_arr[i] + algo_offset
        bar_c = c_arr[i] + algo_offset
        prev_c = c_arr[i - 1] + algo_offset
        px_scale = (bar_c / cfg.ref_px) if cfg.use_bps_scaling else 1.0
        spread = cfg.spread_usd * px_scale
        # ARCH-LM (p=5.37e-234) alapú volatilitás-függő csúszási szorzó
        bar_rng_bps = ((bar_h - bar_l) / max(1.0, bar_c)) * 10000.0
        vol_mult = np.clip(bar_rng_bps / 6.04, 0.7, 3.0) if cfg.use_bps_scaling else 1.0

        # 1. Ellenséges Bróker-Algó reakció a robot készletére
        # Időfüggő módban: Killzone-ban (valódi intézményi piac) adv=0.0, kívül adv=1.0!
        in_kz = bool(in_kz_arr[i])
        adv_eff = (0.0 if in_kz else 1.0) if cfg.use_killzone_schedule else cfg.adversarial_strength
        net_lot = sum(p[0] * p[2] for p in positions)
        if adv_eff > 0.0 and (abs(net_lot) > 0.005 or pendings):
            nudge = -np.sign(net_lot) * min(6.0, abs(net_lot) * 140.0) * adv_eff * px_scale * cfg.dist_scale
            algo_offset = np.clip(algo_offset * 0.992 + nudge, -120.0 * px_scale * cfg.dist_scale, 120.0 * px_scale * cfg.dist_scale)
            if pendings and rng.random() < 0.12 * adv_eff:
                wick_dir = 1 if rng.random() < 0.5 else -1
                if wick_dir > 0:
                    bar_h += rng.uniform(12.0, 38.0) * px_scale * cfg.dist_scale
                else:
                    bar_l -= rng.uniform(12.0, 38.0) * px_scale * cfg.dist_scale
        elif adv_eff == 0.0:
            algo_offset *= 0.98  # Killzone-ban kisimul a mesterséges eltolás

        bid_c = bar_c
        ask_c = bar_c + spread
        bid_h = bar_h
        bid_l = bar_l
        ask_h = bar_h + spread
        ask_l = bar_l + spread

        tp_eff = cfg.tp_per_001
        if in_kz and cfg.tp_kz >= 0:
            tp_eff = cfg.tp_kz
        elif (not in_kz) and cfg.tp_off >= 0:
            tp_eff = cfg.tp_off
        if cfg.use_online_rl:
            tp_eff = [0.15, 0.25, 0.40][cur_arm]
        if tp_eff > 0 and cfg.tp_vol_mult > 0:
            tp_eff = tp_eff * (1.0 + cfg.tp_vol_mult * (vol_mult - 1.0))

        basket_tp_eff = cfg.basket_tp
        if in_kz and cfg.basket_tp_kz >= 0:
            basket_tp_eff = cfg.basket_tp_kz
        elif (not in_kz) and cfg.basket_tp_off >= 0:
            basket_tp_eff = cfg.basket_tp_off

        # 2. Gyertyán belüli út (O->L->H->C bikás, O->H->L->C medvés) vagy bár-végi mód
        def _process_pending_segment(seg_bid_lo: float, seg_bid_hi: float):
            nonlocal pendings
            seg_ask_lo = seg_bid_lo + spread
            seg_ask_hi = seg_bid_hi + spread
            new_p = []
            for kind, px, lot in pendings:
                if len(positions) >= cfg.max_pos:
                    new_p.append([kind, px, lot])
                    continue
                lim_slip = (rng.uniform(0.0, cfg.limit_slip_max) * px_scale * vol_mult * cfg.dist_scale) if cfg.limit_slip_max > 0 else 0.0
                stp_slip = rng.uniform(cfg.stop_slip_min, cfg.stop_slip_max) * px_scale * vol_mult * cfg.dist_scale
                triggered = False
                if kind == "BL" and seg_ask_lo <= px:
                    # Valós Limit kitöltés: pontosan a limitáron (+ max limit_slip), nem jobb áron ask_c-vel
                    positions.append([1, px + lim_slip, lot])
                    triggered = True
                elif kind == "SL" and seg_bid_hi >= px:
                    positions.append([-1, px - lim_slip, lot])
                    triggered = True
                elif kind == "BS" and seg_ask_hi >= px:
                    positions.append([1, min(seg_ask_hi, px + stp_slip), lot])
                    triggered = True
                elif kind == "SS" and seg_bid_lo <= px:
                    positions.append([-1, max(seg_bid_lo, px - stp_slip), lot])
                    triggered = True
                if not triggered:
                    new_p.append([kind, px, lot])
            pendings = new_p

        def _check_tp_segment(seg_bid_hi: float, seg_ask_lo: float):
            nonlocal positions, balance, total_trades, winning_closes, losing_closes, gross_profit, gross_loss
            if tp_eff <= 0 or not positions:
                return
            kept_pos = []
            for side, entry, lot in positions:
                best_pnl = ((seg_bid_hi - entry) if side == 1 else (entry - seg_ask_lo)) * lot * cfg.lot_mult
                target = tp_eff * (lot / 0.01)
                if best_pnl >= target:
                    realized = target - rng.uniform(0.01, 0.04) * (lot / 0.01)
                    balance += realized
                    total_trades += 1
                    if realized > 0:
                        winning_closes += 1
                        gross_profit += realized
                    else:
                        losing_closes += 1
                        gross_loss += abs(realized)
                else:
                    kept_pos.append([side, entry, lot])
            positions = kept_pos

        if cfg.intrabar_mode == "ohlc":
            if bar_c >= bar_o:
                segs = [(min(bar_o, bar_l), max(bar_o, bar_l)), (bar_l, bar_h), (min(bar_h, bar_c), max(bar_h, bar_c))]
            else:
                segs = [(min(bar_o, bar_h), max(bar_o, bar_h)), (bar_l, bar_h), (min(bar_l, bar_c), max(bar_l, bar_c))]
            for s_lo, s_hi in segs:
                _check_tp_segment(s_hi, s_lo + spread)
                _process_pending_segment(s_lo, s_hi)
        else:
            _process_pending_segment(bid_l, bid_h)

        # 3. Nyitott pozíciók PnL számítása (1.0 lot = $1 / $1 mozgás, 0.01 lot = $0.01 / $1)
        pos_pnls = []
        tot_pl = 0.0
        for side, entry, lot in positions:
            if side == 1:
                pnl = (bid_c - entry) * lot * cfg.lot_mult
            else:
                pnl = (entry - ask_c) * lot * cfg.lot_mult
            pos_pnls.append(pnl)
            tot_pl += pnl

        equity = balance + tot_pl
        if equity <= max(20.0, cfg.initial_balance * 0.05):
            # Margin Stop-Out (számlán elfogyott a fedezet)
            balance = max(0.0, equity)
            positions.clear()
            pendings.clear()
            stopped_out = True
            break
        if equity > peak_equity:
            peak_equity = equity
        dd_usd = peak_equity - equity
        if dd_usd > max_dd_usd:
            max_dd_usd = dd_usd
            max_dd_pct = (dd_usd / peak_equity) * 100.0

        # Killzone végi kötelező zárás (ha engedélyezve van)
        prev_kz = bool(in_kz_arr[i - 1])
        if cfg.close_on_kz_end and prev_kz and not in_kz:
            if positions:
                tot_lots = sum(p[2] / 0.01 for p in positions)
                realized = tot_pl - rng.uniform(0.01, 0.04) * tot_lots
                balance += realized
                total_trades += len(positions)
                if realized > 0:
                    winning_closes += 1
                    gross_profit += realized
                else:
                    losing_closes += 1
                    gross_loss += abs(realized)
                positions.clear()
                kz_closes += 1
            pendings.clear()
            if i % 1440 == 0:
                eq_curve_samples.append(balance)
            continue

        # Online RL frissítés & kar-választás (15 percenként vagy csetepaté után)
        if cfg.use_online_rl and (i % 15 == 0):
            feat = np.array([[len(positions), net_lot * 100.0, len(pendings), tot_pl, abs(bar_c - prev_c)]])
            if prev_feat is not None:
                rew = np.clip((equity - prev_eq) * 2.0, -5.0, 5.0)
                rl_scaler.partial_fit(prev_feat)
                rl_arms[prev_arm].partial_fit(rl_scaler.transform(prev_feat), np.array([rew]))
            x_sc = rl_scaler.transform(feat)
            if rng.random() < 0.15:
                cur_arm = int(rng.integers(0, 3))
            else:
                q = [float(rl_arms[a].predict(x_sc)[0]) for a in (0, 1, 2)]
                cur_arm = int(np.argmax(q))
            prev_feat = feat
            prev_arm = cur_arm
            prev_eq = equity

        # 4a. Teljes kosár profit-aratás
        if basket_tp_eff > 0 and len(positions) >= 2 and tot_pl >= basket_tp_eff:
            realized = tot_pl - rng.uniform(0.02, 0.12)  # RTT zárási csúszás
            balance += realized
            total_trades += len(positions)
            if realized > 0:
                winning_closes += 1
                gross_profit += realized
            else:
                losing_closes += 1
                gross_loss += abs(realized)
            positions.clear()
            pendings.clear()
            basket_harvests += 1
            continue

        # 4b. Veszteség-reset (ha be van állítva)
        if cfg.arena_reset_loss < 0 and tot_pl <= cfg.arena_reset_loss and len(positions) >= 2:
            tot_lots = sum(p[2] / 0.01 for p in positions)
            realized = tot_pl - rng.uniform(0.01, 0.04) * tot_lots
            balance += realized
            total_trades += len(positions)
            losing_closes += 1
            gross_loss += abs(realized)
            positions.clear()
            pendings.clear()
            resets += 1
            continue

        # 4c. Egyedi pozíció profit-zárás (pl. +$0.15 / 0.01 lot) — close_only módban vagy bárvégi maradékra
        if tp_eff > 0 and positions:
            kept_pos = []
            kept_pnls = []
            for idx, (side, entry, lot) in enumerate(positions):
                pnl = pos_pnls[idx]
                target = tp_eff * (lot / 0.01)
                if pnl >= target:
                    realized = pnl - rng.uniform(0.01, 0.04) * (lot / 0.01)
                    balance += realized
                    total_trades += 1
                    if realized > 0:
                        winning_closes += 1
                        gross_profit += realized
                    else:
                        losing_closes += 1
                        gross_loss += abs(realized)
                else:
                    kept_pos.append([side, entry, lot])
                    kept_pnls.append(pnl)
            positions = kept_pos
            pos_pnls = kept_pnls

        # 4d. Páros Nettó Zárás (legjobb nyerő + legrosszabb vesztes >= pair_prune_min)
        if cfg.pair_prune_min > 0 and len(positions) >= cfg.prune_min_pos:
            best_i = int(np.argmax(pos_pnls))
            worst_i = int(np.argmin(pos_pnls))
            if best_i != worst_i and pos_pnls[best_i] > 0 and pos_pnls[worst_i] < 0:
                net_pair = pos_pnls[best_i] + pos_pnls[worst_i]
                if net_pair >= cfg.pair_prune_min:
                    realized = net_pair - rng.uniform(0.02, 0.06)
                    balance += realized
                    total_trades += 2
                    if realized > 0:
                        winning_closes += 1
                        gross_profit += realized
                    else:
                        losing_closes += 1
                        gross_loss += abs(realized)
                    pair_prunes += 1
                    positions = [p for j, p in enumerate(positions) if j not in (best_i, worst_i)]

        # 5. Robot új belépései & pendingjei
        buys = sum(1 for p in positions if p[0] == 1)
        sells = len(positions) - buys

        # Dinamikus lot méret (0.01 .. 0.05)
        def pick_lot(side_sign: int) -> float:
            if cfg.lot_max <= cfg.lot_min:
                return cfg.lot_min
            # Ha az egyik oldal le van maradva, növeljük a lotot a kiegyenlítéshez
            imb = buys - sells
            if (side_sign == 1 and imb <= -2) or (side_sign == -1 and imb >= 2):
                return min(cfg.lot_max, round(cfg.lot_min * min(5, abs(imb)), 2))
            return cfg.lot_min

        # Instant belépések (SMC csartelemzővel vagy anélkül)
        bias_dir = int(smc_bias_arr[i])
        is_ssl = bool(ssl_arr[i])
        is_bsl = bool(bsl_arr[i])
        eq_lvl = float(eq60_arr[i]) + algo_offset

        if len(positions) < cfg.max_pos and (not cfg.killzone_trade_only or in_kz):
            if cfg.use_chart_smc:
                # Csartelemző (SMC) alapú belépés: SSL_SWEEP -> BUY, BSL_SWEEP -> SELL, vagy Bias + diszkont/prémium EQ
                if is_ssl and buys <= sells + 1:
                    positions.append([1, ask_c, pick_lot(1)])
                elif is_bsl and sells <= buys + 1:
                    positions.append([-1, bid_c, pick_lot(-1)])
                elif len(positions) == 0:
                    side = 1 if (bias_dir == 1 and bid_c <= eq_lvl) else (-1 if (bias_dir == -1 and bid_c >= eq_lvl) else bias_dir)
                    positions.append([side, ask_c if side == 1 else bid_c, cfg.lot_min])
                elif cfg.entry_mode == "hybrid":
                    if buys - sells >= 2:
                        positions.append([-1, bid_c, pick_lot(-1)])
                    elif sells - buys >= 2:
                        positions.append([1, ask_c, pick_lot(1)])
            elif cfg.entry_mode == "instant_only":
                if len(positions) == 0 or abs(buys - sells) >= 1 or (i % 3 == 0):
                    side = 1 if buys <= sells else -1
                    lot = pick_lot(side)
                    px = ask_c if side == 1 else bid_c
                    positions.append([side, px, lot])
            elif cfg.entry_mode == "hybrid":
                if len(positions) == 0:
                    side = 1 if bar_c >= prev_c else -1
                    positions.append([side, ask_c if side == 1 else bid_c, cfg.lot_min])
                elif buys - sells >= 2:
                    positions.append([-1, bid_c, pick_lot(-1)])
                elif sells - buys >= 2:
                    positions.append([1, ask_c, pick_lot(1)])

        # Pending karbantartás (pending_only vagy hybrid)
        if cfg.killzone_trade_only and not in_kz:
            # Killzone-on kívül nem nyit új pendingeket, csak a meglévőket menedzseli/zárja
            pendings.clear()
        elif cfg.entry_mode in ("pending_only", "hybrid") and len(positions) < cfg.max_pos:
            d_min = cfg.pend_dist_min
            d_max = cfg.pend_dist_max
            if cfg.use_online_rl:
                if cur_arm == 0:
                    d_min, d_max = 8.0, 20.0
                elif cur_arm == 1:
                    d_min, d_max = 12.0, 38.0
                else:
                    d_min, d_max = 28.0, 65.0

            p_vol_factor = (1.0 + cfg.pend_vol_mult * (vol_mult - 1.0)) if cfg.pend_vol_mult > 0 else 1.0
            d_min_eff = d_min * px_scale * p_vol_factor
            d_max_eff = d_max * px_scale * p_vol_factor
            step_eff = cfg.pend_ring_step * px_scale * p_vol_factor
            max_reach = d_max_eff + step_eff * max(0, cfg.pend_rings - 1) * (cfg.pend_geo_mult ** max(0, cfg.pend_rings - 1))

            # Ha túl távoli pending van, visszahúzzuk; gyűrűszám szerint pótoljuk
            kept_p = []
            bl_cnt = sl_cnt = 0
            for kind, px, lot in pendings:
                dist = (bid_c - px) if kind in ("BL", "SS") else (px - ask_c)
                if 2.0 * px_scale <= dist <= max_reach + 15.0 * px_scale:
                    kept_p.append([kind, px, lot])
                    if kind == "BL":
                        bl_cnt += 1
                    elif kind == "SL":
                        sl_cnt += 1
            pendings = kept_p

            if bl_cnt < cfg.pend_rings and buys <= sells + 1:
                for k in range(bl_cnt, cfg.pend_rings):
                    ring_off = d_min_eff + sum(step_eff * (cfg.pend_geo_mult ** j) for j in range(k))
                    jitter = rng.uniform(0.0, max(1.0, (d_max_eff - d_min_eff) * 0.35))
                    pendings.append(["BL", round(bid_c - (ring_off + jitter), 2), pick_lot(1)])
            if sl_cnt < cfg.pend_rings and sells <= buys + 1:
                for k in range(sl_cnt, cfg.pend_rings):
                    ring_off = d_min_eff + sum(step_eff * (cfg.pend_geo_mult ** j) for j in range(k))
                    jitter = rng.uniform(0.0, max(1.0, (d_max_eff - d_min_eff) * 0.35))
                    pendings.append(["SL", round(ask_c + (ring_off + jitter), 2), pick_lot(-1)])

        if i % 1440 == 0:
            eq_curve_samples.append(equity)

    # Év végi lezárás
    final_pl = sum(((bid_c - p[1]) if p[0] == 1 else (p[1] - ask_c)) * p[2] * cfg.lot_mult for p in positions)
    final_equity = balance + final_pl
    net_profit = final_equity - float(cfg.initial_balance)
    pf = (gross_profit / gross_loss) if gross_loss > 0 else (99.9 if gross_profit > 0 else 0.0)
    daily_rets = np.diff(eq_curve_samples) if len(eq_curve_samples) > 2 else np.array([0.0])
    sharpe = (np.mean(daily_rets) / (np.std(daily_rets) + 1e-9)) * np.sqrt(365.0)

    return {
        "name": cfg.name,
        "net_profit": round(net_profit, 2),
        "final_equity": round(final_equity, 2),
        "max_dd_usd": round(max_dd_usd, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "profit_factor": round(pf, 3),
        "sharpe": round(sharpe, 2),
        "trades": total_trades,
        "harvests": basket_harvests,
        "pair_prunes": pair_prunes,
        "resets": resets,
        "kz_closes": kz_closes,
        "stopped_out": stopped_out,
    }
