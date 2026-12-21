#!/usr/bin/env python3
"""
btc_l1_recon_intel_fa_lgbm_mcts.py
==================================
L1 FELDERÍTŐ RÉTEG (Recon / Intel) — Kizárólag BTCUSD-re!

Szerep a parancsnoki láncban:
  [L1 Recon Intel] ──▶ [L2 Fa-LGBM Parancsnok] ──▶ [L3 BTC Taktikai MCTS] ──▶ [L4 Egységek]

Minden feature 100% BTC-natív, ATR- és spread-normalizált (ZERO XAUUSD $3.5 / $2.0 / clip(20) konstans).
Egységes 34-dimenziós pillanatkép:
  - Terep / SMC (0..7)
  - Ellenséges lendület: TRA-TCN + MTF Drift + Indikátorok (8..17)
  - Időjárás / Rezsim & Logisztika: HMM + Mikro-kinematika + Spread (18..24)
  - Saját erők, Pilóta & Harctéri állapot (25..33)
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set
import math
import time

import numpy as np


BTC_INTEL_FEATURES: tuple[str, ...] = (
    # Terrain / SMC (0..7)
    "box_pos",
    "box_width_atr",
    "breakout_atr",
    "smc_bias_signed",
    "polars_signed",
    "chart_state_signed",
    "zone_imb",
    "sweep_dir",
    # Enemy / Market Momentum: TRA-TCN + MTF Drift + Indicators (8..17)
    "tcn_edge",
    "tcn_noise",
    "tcn_stale",
    "mtf_drift_signed",
    "ind_delta_norm",
    "ind_pulse_atr",
    "ind_macd_atr",
    "ind_mfi_norm",
    "r_15s_atr",
    "r_1m_atr",
    # Weather / Regime & Logistics: HMM + Micro-Kinematics + Friction (18..24)
    "hmm_surprise",
    "hmm_kl",
    "hmm_entropy",
    "hmm_dq_speed",
    "hmm_anom",
    "vel_atr",
    "spread_atr",
    # Friendly Forces, Pilot & Battlefield State (25..33)
    "has_pilot",
    "pilot_dir",
    "pilot_pnl_atr",
    "bot_n_norm",
    "net_dir_imbalance",
    "net_pnl_atr",
    "peak_pnl_atr",
    "same_pends_norm",
    "ctr_pends_norm",
)

# 18 ortogonális multi-horizont + volatilitás-adaptív jellemző (empirikus BTC M1 vizsgálat alapján, max 7d)
BTC_MH_FEATURES: tuple[str, ...] = (
    # Geometrikus visszatekintő hozamok (2h..7d, ATR*sqrt(L)-normalizálva) (34..39)
    "mh_ret_2h",
    "mh_ret_4h",
    "mh_ret_12h",
    "mh_ret_24h",
    "mh_ret_72h",
    "mh_ret_7d",
    # Sávpozíció több idősíkon (40..44)
    "mh_pos_2h",
    "mh_pos_4h",
    "mh_pos_12h",
    "mh_pos_24h",
    "mh_pos_7d",
    # Realizált kiterjedés / volatilitási energia (45..47)
    "mh_rv_4h",
    "mh_rv_12h",
    "mh_rv_7d",
    # Volatilitás-rezsim súlyozás & skála-adaptív kompozit (48..51)
    "vol_regime_ratio",
    "vol_macro_weight",
    "mh_ret_vol_weighted",
    "mh_pos_vol_weighted",
)

# Phase 3 NSA/SIGINT Multi-Exchange Orderbook + Global Trend jellemzők (52..61)
BTC_SIGINT_FEATURES: tuple[str, ...] = (
    "sig_fresh",
    "sig_fut_ret_15s_atr",
    "sig_fut_ret_60s_atr",
    "sig_fut_ret_300s_atr",
    "sig_basis_dev_atr",
    "sig_basis_delta_5s_atr",
    "sig_obi_5",
    "sig_wall_skew",
    "sig_cvd_15s_norm",
    "sig_global_trend_score",
)

BTC_INTEL_FEATURES: tuple[str, ...] = BTC_INTEL_FEATURES + BTC_MH_FEATURES + BTC_SIGINT_FEATURES
BTC_INTEL_DIM = len(BTC_INTEL_FEATURES)  # 62


@dataclass
class BtcReconIntelSnapshot:
    vec34: np.ndarray
    bid: float
    ask: float
    mid: float
    spread: float
    atr_m1: float
    sigma: float
    cur_v: float
    r_15s: float
    r_1m: float
    ema_rtt_sec: float
    signal_dir: int
    composite_score: float
    alignment_score: float
    hmm_shock_against: bool
    pilot_pos: List[Dict[str, Any]]
    bot_pos: List[Dict[str, Any]]
    pilot_dir: int
    pilot_n: int
    pilot_pnl_usd: float
    pilot_lots: float
    bot_n: int
    bot_lots: float
    buy_lots: float
    sell_lots: float
    buy_pl: float
    sell_pl: float
    tot_pl: float
    peak_pl: float
    lot_unit: float
    live_positions: List[Dict[str, Any]]
    live_pendings: List[Dict[str, Any]]
    bot_opened_tickets: Set[int]
    copilot_pending_tickets: Set[int]
    autonomous_allowed: bool
    wingman_mode: bool
    mode_str: str
    tcn_dir: int = 0
    tcn_edge: float = 0.0
    smc_dir: int = 0
    same_pends: int = 0
    ctr_pends: int = 0
    worst_bad_age_sec: float = 0.0
    vol_regime_ratio: float = 0.0
    vol_macro_weight: float = 0.5
    mh_ret_vol_weighted: float = 0.0
    mh_pos_vol_weighted: float = 0.0
    sig_fresh: bool = False
    fut_ret_60s: float = 0.0
    fut_ret_300s: float = 0.0
    basis_dev_usd: float = 0.0
    basis_stable: bool = False
    global_trend_score: float = 0.0
    has_bot_whitelist: bool = True
    has_pend_whitelist: bool = True
    mh_bar_count: int = 0
    mh_eff_60m: float = 0.0
    mh_net_60m_usd: float = 0.0
    mh_eff_30m: float = 0.0
    mh_net_30m_usd: float = 0.0
    mh_r_5m_usd: float = 0.0
    slow_trend_dir: int = 0
    chop_hour_active: bool = False
    ts: float = field(default_factory=time.time)


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def compute_btc_multi_horizon_intel(
    bars_or_hlc: Any,
    curr_price: float,
    atr_m1: float = 0.0,
) -> Dict[str, float]:
    """
    Szivárgásmentes, BTC-natív geometrikus multi-horizont (2h..7d) és
    volatilitás-rezsim alapú súlyozott jellemzőblokk (18 feature) számítása.
    """
    out: Dict[str, float] = {k: 0.0 for k in BTC_MH_FEATURES}
    out["vol_macro_weight"] = 0.5
    out["mh_bar_count"] = 0.0
    out["mh_eff_60m"] = 0.0
    out["mh_net_60m_usd"] = 0.0
    out["mh_eff_30m"] = 0.0
    out["mh_net_30m_usd"] = 0.0
    out["mh_r_5m_usd"] = 0.0
    px = float(curr_price or 0.0)
    if px <= 0.0 or bars_or_hlc is None:
        return out

    if isinstance(bars_or_hlc, tuple) and len(bars_or_hlc) == 3:
        h = np.asarray(bars_or_hlc[0], dtype=np.float64)
        l = np.asarray(bars_or_hlc[1], dtype=np.float64)
        c = np.asarray(bars_or_hlc[2], dtype=np.float64)
    else:
        bars_list = list(bars_or_hlc)[-10080:]
        if len(bars_list) < 5:
            return out
        h = np.array([float(b.get("high", px) or px) for b in bars_list], dtype=np.float64)
        l = np.array([float(b.get("low", px) or px) for b in bars_list], dtype=np.float64)
        c = np.array([float(b.get("close", px) or px) for b in bars_list], dtype=np.float64)

    valid = np.isfinite(c) & (c > 0.0) & np.isfinite(h) & np.isfinite(l)
    if int(np.sum(valid)) < 5:
        return out
    if not bool(np.all(valid)):
        h, l, c = h[valid], l[valid], c[valid]

    n = len(c)
    prev_c = np.empty_like(c)
    prev_c[0] = c[0]
    prev_c[1:] = c[:-1]
    tr = np.maximum(np.maximum(0.0, h - l), np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))

    atr_base = max(15.0, float(atr_m1 or 0.0), float(np.mean(tr[-min(14, n) :])))
    atr_1h = max(15.0, float(np.mean(tr[-min(60, n) :])))
    atr_24h = max(15.0, float(np.mean(tr[-min(1440, n) :])))

    rets: Dict[int, float] = {}
    poss: Dict[int, float] = {}
    rvs: Dict[int, float] = {}
    for L in (120, 240, 720, 1440, 4320, 10080):
        eff = min(L, n)
        ref_c = float(c[-eff])
        denom = atr_base * math.sqrt(float(eff))
        rets[L] = _clamp((px - ref_c) / denom, -3.0, 3.0)
        rhi = max(px, float(np.max(h[-eff:])))
        rlo = min(px, float(np.min(l[-eff:])))
        poss[L] = _clamp(((px - rlo) / max(15.0, rhi - rlo)) - 0.5, -0.6, 0.6)
        rvs[L] = _clamp((rhi - rlo) / denom, 0.0, 4.0)

    vol_ratio = _clamp(math.log(atr_1h / atr_24h), -2.5, 2.5)
    w_macro = 1.0 / (1.0 + math.exp(-2.5 * vol_ratio))
    ret_vw = _clamp(
        (1.0 - w_macro) * (0.55 * rets[120] + 0.45 * rets[240])
        + w_macro * (0.35 * rets[720] + 0.35 * rets[1440] + 0.30 * rets[10080]),
        -3.0,
        3.0,
    )
    pos_vw = _clamp(
        (1.0 - w_macro) * (0.55 * poss[120] + 0.45 * poss[240])
        + w_macro * (0.35 * poss[720] + 0.35 * poss[1440] + 0.30 * poss[10080]),
        -0.6,
        0.6,
    )

    w60 = min(60, n)
    w30 = min(30, n)
    w5 = min(5, n)
    net60 = float(px - c[-w60])
    rng60 = max(15.0, max(px, float(np.max(h[-w60:]))) - min(px, float(np.min(l[-w60:]))))
    eff60 = float(_clamp(abs(net60) / rng60, 0.0, 1.0))
    net30 = float(px - c[-w30])
    rng30 = max(15.0, max(px, float(np.max(h[-w30:]))) - min(px, float(np.min(l[-w30:]))))
    eff30 = float(_clamp(abs(net30) / rng30, 0.0, 1.0))
    r5_usd = float(px - c[-w5])

    return {
        "mh_ret_2h": float(rets[120]),
        "mh_ret_4h": float(rets[240]),
        "mh_ret_12h": float(rets[720]),
        "mh_ret_24h": float(rets[1440]),
        "mh_ret_72h": float(rets[4320]),
        "mh_ret_7d": float(rets[10080]),
        "mh_pos_2h": float(poss[120]),
        "mh_pos_4h": float(poss[240]),
        "mh_pos_12h": float(poss[720]),
        "mh_pos_24h": float(poss[1440]),
        "mh_pos_7d": float(poss[10080]),
        "mh_rv_4h": float(rvs[240]),
        "mh_rv_12h": float(rvs[720]),
        "mh_rv_7d": float(rvs[10080]),
        "vol_regime_ratio": float(vol_ratio),
        "vol_macro_weight": float(w_macro),
        "mh_ret_vol_weighted": float(ret_vw),
        "mh_pos_vol_weighted": float(pos_vw),
        "mh_bar_count": float(n),
        "mh_eff_60m": eff60,
        "mh_net_60m_usd": net60,
        "mh_eff_30m": eff30,
        "mh_net_30m_usd": net30,
        "mh_r_5m_usd": r5_usd,
    }


def _dir_from_str(txt: Any) -> int:
    s = str(txt or "").upper()
    if any(k in s for k in ("BUY", "LONG", "BULL")):
        return 1
    if any(k in s for k in ("SELL", "SHORT", "BEAR")):
        return -1
    return 0


def build_btc_recon_intel(
    bid: float,
    ask: float,
    atr_m1: float,
    sigma: float,
    cur_v: float,
    r_15s: float = 0.0,
    r_1m: float = 0.0,
    ema_rtt_sec: float = 0.25,
    lot_unit: float = 0.01,
    smc_ctx: Optional[Dict[str, Any]] = None,
    smc_bias: str = "NEUTRAL",
    polars_pred: Optional[Dict[str, Any]] = None,
    state_pred: Optional[Dict[str, Any]] = None,
    tra_tcn: Optional[Dict[str, Any]] = None,
    mtf_drift: Optional[Dict[str, Any]] = None,
    live_indicators: Optional[Dict[str, Any]] = None,
    live_hmm: Optional[Dict[str, Any]] = None,
    live_positions: Optional[List[Dict[str, Any]]] = None,
    live_pendings: Optional[List[Dict[str, Any]]] = None,
    bot_opened_tickets: Optional[Set[int]] = None,
    copilot_pending_tickets: Optional[Set[int]] = None,
    peak_pl: float = 0.0,
    wingman_mode: bool = True,
    autonomous_allowed: bool = True,
    pos_first_seen: Optional[Dict[int, float]] = None,
    now_ts: Optional[float] = None,
    multi_horizon: Optional[Dict[str, float]] = None,
    sigint: Optional[Dict[str, Any]] = None,
) -> BtcReconIntelSnapshot:
    """Összeállítja az egységes, kizárólag BTC-natív (ATR/spread-skálázott) L1 felderítő pillanatképet."""
    ts_now = float(now_ts if now_ts is not None else time.time())
    b = float(bid)
    a = float(ask) if float(ask) >= b else b
    mid = 0.5 * (b + a)
    spread = max(0.0, a - b)
    # BTC-natív M1 ATR padló ($15.0, nem arany $0.55)
    atr = max(15.0, float(atr_m1 or 0.0))
    lot_u = max(0.01, float(lot_unit or 0.01))

    s_ctx = smc_ctx or {}
    pol = polars_pred or {}
    stp = state_pred or {}
    tcn = tra_tcn or {}
    mtf = mtf_drift or {}
    ind = live_indicators or {}
    hmm = live_hmm or {}
    positions = list(live_positions or [])
    pendings = list(live_pendings or [])
    bot_tix = set(bot_opened_tickets or set())
    cp_pend_tix = set(copilot_pending_tickets or set())

    # ── 0..7 Terrain / SMC ──
    box_lo = float(s_ctx.get("box_low", s_ctx.get("box_lo", mid - 0.8 * atr)) or (mid - 0.8 * atr))
    box_hi = float(s_ctx.get("box_high", s_ctx.get("box_hi", mid + 0.8 * atr)) or (mid + 0.8 * atr))
    if box_hi < box_lo:
        box_lo, box_hi = box_hi, box_lo
    box_eq = 0.5 * (box_lo + box_hi)
    box_hw = max(0.5 * atr, 0.5 * (box_hi - box_lo))

    box_pos = _clamp((mid - box_eq) / box_hw, -2.5, 2.5)
    box_width_atr = _clamp((box_hi - box_lo) / atr, 0.2, 12.0)
    breakout_atr = _clamp(max(0.0, mid - box_hi, box_lo - mid) / atr, 0.0, 3.0)

    smc_bias_signed = float(_dir_from_str(smc_bias))
    pol_dir = _dir_from_str(pol.get("signal", ""))
    pol_conf = float(pol.get("confidence", 50.0) or 50.0)
    polars_signed = float(pol_dir) * _clamp((pol_conf - 45.0) / 40.0, 0.0, 1.0)

    st_dir = _dir_from_str(stp.get("direction", ""))
    st_prob = float(stp.get("probability", 50.0) or 50.0)
    chart_state_signed = float(st_dir) * _clamp((st_prob - 45.0) / 40.0, 0.0, 1.0)

    zone_imb = _clamp(float(s_ctx.get("zone_imb", 0.0) or 0.0), -1.0, 1.0)
    sweep_dir = _clamp(float(s_ctx.get("sweep_dir", 0.0) or 0.0), -1.0, 1.0)

    # ── 8..17 TRA-TCN + MTF Drift + Indicators ──
    p_long = float(tcn.get("p_long", 0.33) or 0.33)
    p_short = float(tcn.get("p_short", 0.33) or 0.33)
    p_noise = float(tcn.get("p_noise", max(0.0, 1.0 - p_long - p_short)) or 0.34)
    tcn_edge = _clamp(p_long - p_short, -1.0, 1.0)
    tcn_noise = _clamp(p_noise, 0.0, 1.0)
    tcn_ts = float(tcn.get("ts", ts_now) or ts_now)
    tcn_age = max(0.0, ts_now - tcn_ts) if tcn else 120.0
    tcn_stale = _clamp(tcn_age / 120.0, 0.0, 1.0)
    tcn_dir = _dir_from_str(tcn.get("consensus", ""))
    if tcn_dir == 0:
        if tcn_edge >= 0.06:
            tcn_dir = 1
        elif tcn_edge <= -0.06:
            tcn_dir = -1

    mtf_dir = _dir_from_str(mtf.get("bias", "NEUTRAL"))
    mtf_str = _clamp(float(mtf.get("strength", 0.0) or 0.0), 0.0, 1.0)
    mtf_drift_signed = float(mtf_dir) * mtf_str

    ind_delta = float(ind.get("ind_delta", 50.0) or 50.0)
    ind_delta_norm = _clamp((ind_delta - 50.0) / 50.0, -1.0, 1.0)
    ind_pulse = float(ind.get("ind_pulse", 0.0) or 0.0)
    ind_pulse_atr = _clamp(ind_pulse / max(1.0, 0.25 * atr), -3.0, 3.0)
    ind_macd = float(ind.get("ind_macd", 0.0) or 0.0)
    ind_macd_atr = _clamp(ind_macd / max(1.0, 0.35 * atr), -3.0, 3.0)
    ind_mfi = float(ind.get("ind_mfi", 50.0) or 50.0)
    ind_mfi_norm = _clamp((ind_mfi - 50.0) / 50.0, -1.0, 1.0)

    r_15s_val = float(r_15s or 0.0)
    r_1m_val = float(r_1m or 0.0)
    r_15s_atr = _clamp(r_15s_val / max(5.0, atr), -3.0, 3.0)
    r_1m_atr = _clamp(r_1m_val / max(5.0, atr), -3.0, 3.0)

    # ── 18..24 HMM + Micro-Kinematics + Friction ──
    hmm_ts = float(hmm.get("ts", ts_now) or ts_now)
    hmm_fresh = bool(hmm) and ((ts_now - hmm_ts) <= 120.0)
    hmm_surprise = _clamp(float(hmm.get("surprise", 0.0) or 0.0), 0.0, 3.0) if hmm_fresh else 0.0
    hmm_kl = _clamp(float(hmm.get("kl", hmm.get("kl_div", 0.0)) or 0.0), 0.0, 5.0) if hmm_fresh else 0.0
    hmm_entropy = _clamp(float(hmm.get("entropy", 0.0) or 0.0), 0.0, 1.0) if hmm_fresh else 0.0
    hmm_dq_speed = _clamp(float(hmm.get("dq_speed", 0.0) or 0.0), 0.0, 2.0) if hmm_fresh else 0.0
    hmm_anom = _clamp(float(hmm.get("score", hmm.get("anom", 0.0)) or 0.0), 0.0, 1.0) if hmm_fresh else 0.0

    vel_atr = _clamp(float(cur_v or 0.0) / max(2.0, atr / 12.0), -4.0, 4.0)
    spread_atr = _clamp(spread / max(5.0, atr), 0.0, 2.0)

    # ── 25..33 Friendly Forces, Pilot & Battlefield State ──
    pilot_pos: List[Dict[str, Any]] = []
    bot_pos: List[Dict[str, Any]] = []
    buy_lots = 0.0
    sell_lots = 0.0
    buy_pl = 0.0
    sell_pl = 0.0
    p_blots = 0.0
    p_slots = 0.0
    pilot_pl = 0.0
    bot_lots = 0.0
    worst_bad_age = 0.0
    pfs = pos_first_seen or {}

    for p in positions:
        tk = int(p.get("ticket", 0) or 0)
        ptype = str(p.get("type", "")).upper()
        lot = max(0.01, float(p.get("lot", 0.01) or 0.01))
        pnl = float(p.get("pnl_usd", 0.0) or 0.0)
        if ptype == "BUY":
            buy_lots += lot
            buy_pl += pnl
        elif ptype == "SELL":
            sell_lots += lot
            sell_pl += pnl

        is_bot_pos = (tk in bot_tix) if (bot_opened_tickets is not None) else (not wingman_mode)
        if is_bot_pos:
            bot_pos.append(p)
            bot_lots += lot
        else:
            pilot_pos.append(p)
            pilot_pl += pnl
            if ptype == "BUY":
                p_blots += lot
            elif ptype == "SELL":
                p_slots += lot

        if pnl < -(0.60 * (lot * atr)):
            open_t = float(p.get("open_ts", pfs.get(tk, ts_now)) or ts_now)
            worst_bad_age = max(worst_bad_age, max(0.0, ts_now - open_t))

    pilot_n = len(pilot_pos)
    pilot_lots = p_blots + p_slots
    pilot_dir = 1 if p_blots > p_slots + 1e-6 else (-1 if p_slots > p_blots + 1e-6 else 0)
    bot_n = len(bot_pos)
    tot_pl = buy_pl + sell_pl
    tot_lots = buy_lots + sell_lots
    pk_pl = max(tot_pl, float(peak_pl or tot_pl))

    has_pilot = 1.0 if pilot_n > 0 else 0.0
    pilot_pnl_atr = _clamp(pilot_pl / max(0.25, pilot_lots * atr), -4.0, 4.0) if pilot_n > 0 else 0.0
    bot_n_norm = min(2.0, float(bot_n) / 4.0)
    net_dir_imbalance = _clamp((buy_lots - sell_lots) / max(0.02, lot_u * 4.0), -2.0, 2.0)
    net_pnl_atr = _clamp(tot_pl / max(0.25, tot_lots * atr), -4.0, 4.0) if tot_lots > 1e-6 else 0.0
    peak_pnl_atr = _clamp(pk_pl / max(0.25, max(lot_u, tot_lots) * atr), -2.0, 6.0) if tot_lots > 1e-6 else 0.0

    # Composite directional signal (SMC + TRA-TCN + MTF + Momentum)
    smc_comp = (
        0.35 * smc_bias_signed
        + 0.30 * polars_signed
        + 0.20 * chart_state_signed
        + 0.15 * zone_imb
    )
    smc_dir = 1 if smc_comp >= 0.20 else (-1 if smc_comp <= -0.20 else 0)
    mom_comp = (
        0.35 * _clamp(r_15s_atr, -1.0, 1.0)
        + 0.30 * _clamp(r_1m_atr, -1.0, 1.0)
        + 0.20 * _clamp(ind_pulse_atr, -1.0, 1.0)
        + 0.15 * ind_delta_norm
    )
    tcn_comp = _clamp(tcn_edge * (1.0 - 0.5 * tcn_stale) * 2.5, -1.0, 1.0)
    composite_score = _clamp(
        0.36 * smc_comp + 0.32 * tcn_comp + 0.18 * mtf_drift_signed + 0.14 * mom_comp,
        -1.0,
        1.0,
    )
    if composite_score >= 0.16:
        signal_dir = 1
    elif composite_score <= -0.16:
        signal_dir = -1
    else:
        signal_dir = 0

    ref_dir = pilot_dir if (wingman_mode and pilot_dir != 0) else signal_dir
    if ref_dir != 0:
        votes = [
            1.0 if (smc_comp * ref_dir) > 0.12 else 0.0,
            1.0 if (tcn_comp * ref_dir) > 0.10 else 0.0,
            1.0 if (mtf_drift_signed * ref_dir) > 0.12 else 0.0,
            1.0 if (mom_comp * ref_dir) > 0.12 else 0.0,
        ]
        alignment_score = float(sum(votes) / 4.0)
    else:
        alignment_score = 0.0

    dom_dir = 1 if buy_lots > sell_lots + 1e-6 else (-1 if sell_lots > buy_lots + 1e-6 else signal_dir)
    hmm_ret1 = float(hmm.get("ret1", 0.0) or 0.0)
    hmm_shock_against = bool(
        hmm_fresh
        and dom_dir != 0
        and hmm_surprise >= 1.00
        and hmm_dq_speed >= 0.40
        and (hmm_ret1 * dom_dir < -0.02)
    )

    pend_ref_dir = (
        ref_dir
        if ref_dir != 0
        else (
            dom_dir
            if dom_dir != 0
            else (1 if composite_score > 0.02 else (-1 if composite_score < -0.02 else 0))
        )
    )
    buy_p = 0
    sell_p = 0
    for o in pendings:
        if float(o.get("lot", 0.01) or 0.01) >= 0.029:
            continue
        ok = str(o.get("order_kind", "")).upper()
        if ok.startswith("BUY"):
            buy_p += 1
        elif ok.startswith("SELL"):
            sell_p += 1

    if pend_ref_dir > 0:
        same_pends, ctr_pends = buy_p, sell_p
    elif pend_ref_dir < 0:
        same_pends, ctr_pends = sell_p, buy_p
    else:
        same_pends, ctr_pends = max(buy_p, sell_p), min(buy_p, sell_p)

    same_pends_norm = min(2.0, float(same_pends) / 3.0)
    ctr_pends_norm = min(2.0, float(ctr_pends) / 3.0)

    if wingman_mode and pilot_n > 0:
        mode_str = "WINGMAN_SUPPORT"
    elif (not wingman_mode) or autonomous_allowed:
        mode_str = "AUTONOMOUS_CMD"
    else:
        mode_str = "WINGMAN_STANDBY"

    mh_in = multi_horizon or {}
    mh_vals = [
        float(mh_in.get(k, 0.5 if k == "vol_macro_weight" else 0.0) or 0.0)
        for k in BTC_MH_FEATURES
    ]
    mh_bar_cnt = int(round(float(mh_in.get("mh_bar_count", 0.0) or 0.0)))
    mh_eff_60m = _clamp(float(mh_in.get("mh_eff_60m", 0.0) or 0.0), 0.0, 1.0)
    mh_net_60m_usd = float(mh_in.get("mh_net_60m_usd", 0.0) or 0.0)
    mh_eff_30m = _clamp(float(mh_in.get("mh_eff_30m", 0.0) or 0.0), 0.0, 1.0)
    mh_net_30m_usd = float(mh_in.get("mh_net_30m_usd", 0.0) or 0.0)
    mh_r_5m_usd = float(mh_in.get("mh_r_5m_usd", 0.0) or 0.0)
    slow_trend_dir = 0
    chop_hour_active = False
    if mh_bar_cnt >= 25:
        d60 = 1 if mh_net_60m_usd > 0.0 else (-1 if mh_net_60m_usd < 0.0 else 0)
        cond60 = bool(
            d60 != 0
            and mh_eff_60m >= 0.50
            and abs(mh_net_60m_usd) >= max(150.0, 2.4 * atr)
            and mh_eff_30m >= 0.32
            and (mh_net_30m_usd * d60) >= max(35.0, 0.65 * atr)
        )
        cond30 = (
            mh_eff_30m >= 0.62
            and abs(mh_net_30m_usd) >= max(130.0, 2.2 * atr)
            and (mh_net_60m_usd * mh_net_30m_usd) > 0.0
        )
        if cond60:
            slow_trend_dir = 1 if mh_net_60m_usd > 0.0 else -1
        elif cond30:
            slow_trend_dir = 1 if mh_net_30m_usd > 0.0 else -1
        chop_hour_active = bool(
            mh_eff_60m < 0.24
            and mh_eff_30m < 0.30
            and abs(mh_net_60m_usd) < max(120.0, 2.0 * atr)
        )

    # ── 52..61 Phase 3 NSA/SIGINT Multi-Exchange Orderbook + Global Trend ──
    sig_in = sigint or {}
    sig_fresh_flag = bool(sig_in.get("fresh", False))
    if sig_fresh_flag:
        s_fut15 = float(sig_in.get("fut_ret_15s", 0.0) or 0.0)
        s_fut60 = float(sig_in.get("fut_ret_60s", 0.0) or 0.0)
        s_fut300 = float(sig_in.get("fut_ret_300s", 0.0) or 0.0)
        s_bdev = float(sig_in.get("basis_dev_usd", 0.0) or 0.0)
        s_bd5 = float(sig_in.get("basis_delta_5s", 0.0) or 0.0)
        s_bstable = bool(
            sig_in.get("basis_stable")
            if "basis_stable" in sig_in
            else (abs(s_bdev) < 15.0 and abs(s_bd5) < 15.0)
        )
        s_obi5 = _clamp(float(sig_in.get("obi_5", 0.0) or 0.0), -1.0, 1.0)
        s_wskew = _clamp(float(sig_in.get("wall_skew", 0.0) or 0.0), -1.0, 1.0)
        s_cvd15 = float(sig_in.get("cvd_15s_btc", 0.0) or 0.0)
        s_gtrend = _clamp(float(sig_in.get("global_trend_score", 0.0) or 0.0), -1.0, 1.0)
        sig_vals = [
            1.0,
            _clamp(s_fut15 / max(5.0, atr), -3.0, 3.0),
            _clamp(s_fut60 / max(5.0, atr), -4.0, 4.0),
            _clamp(s_fut300 / max(10.0, atr * math.sqrt(5.0)), -4.0, 4.0),
            _clamp(s_bdev / max(5.0, atr), -3.0, 3.0),
            _clamp(s_bd5 / max(5.0, atr), -3.0, 3.0),
            s_obi5,
            s_wskew,
            math.tanh(s_cvd15 / 25.0),
            s_gtrend,
        ]
    else:
        s_fut60 = 0.0
        s_fut300 = 0.0
        s_bdev = 0.0
        s_bstable = False
        s_gtrend = 0.0
        sig_vals = [0.0] * len(BTC_SIGINT_FEATURES)

    vec34 = np.array(
        [
            box_pos,
            box_width_atr,
            breakout_atr,
            smc_bias_signed,
            polars_signed,
            chart_state_signed,
            zone_imb,
            sweep_dir,
            tcn_edge,
            tcn_noise,
            tcn_stale,
            mtf_drift_signed,
            ind_delta_norm,
            ind_pulse_atr,
            ind_macd_atr,
            ind_mfi_norm,
            r_15s_atr,
            r_1m_atr,
            hmm_surprise,
            hmm_kl,
            hmm_entropy,
            hmm_dq_speed,
            hmm_anom,
            vel_atr,
            spread_atr,
            has_pilot,
            float(pilot_dir),
            pilot_pnl_atr,
            bot_n_norm,
            net_dir_imbalance,
            net_pnl_atr,
            peak_pnl_atr,
            same_pends_norm,
            ctr_pends_norm,
        ]
        + mh_vals
        + sig_vals,
        dtype=np.float32,
    )

    return BtcReconIntelSnapshot(
        vec34=vec34,
        bid=b,
        ask=a,
        mid=mid,
        spread=spread,
        atr_m1=atr,
        sigma=max(0.5, float(sigma or 1.0)),
        cur_v=float(cur_v or 0.0),
        r_15s=r_15s_val,
        r_1m=r_1m_val,
        ema_rtt_sec=max(0.05, float(ema_rtt_sec or 0.25)),
        signal_dir=int(signal_dir),
        composite_score=float(composite_score),
        alignment_score=float(alignment_score),
        hmm_shock_against=hmm_shock_against,
        pilot_pos=pilot_pos,
        bot_pos=bot_pos,
        pilot_dir=int(pilot_dir),
        pilot_n=int(pilot_n),
        pilot_pnl_usd=float(pilot_pl),
        pilot_lots=float(pilot_lots),
        bot_n=int(bot_n),
        bot_lots=float(bot_lots),
        buy_lots=float(buy_lots),
        sell_lots=float(sell_lots),
        buy_pl=float(buy_pl),
        sell_pl=float(sell_pl),
        tot_pl=float(tot_pl),
        peak_pl=float(pk_pl),
        lot_unit=lot_u,
        live_positions=positions,
        live_pendings=pendings,
        bot_opened_tickets=bot_tix,
        copilot_pending_tickets=cp_pend_tix,
        autonomous_allowed=bool(autonomous_allowed or (not wingman_mode)),
        wingman_mode=bool(wingman_mode),
        mode_str=mode_str,
        tcn_dir=int(tcn_dir),
        tcn_edge=float(tcn_edge),
        smc_dir=int(smc_dir),
        same_pends=int(same_pends),
        ctr_pends=int(ctr_pends),
        worst_bad_age_sec=float(worst_bad_age),
        vol_regime_ratio=float(mh_in.get("vol_regime_ratio", 0.0) or 0.0),
        vol_macro_weight=float(mh_in.get("vol_macro_weight", 0.5) if mh_in else 0.5),
        mh_ret_vol_weighted=float(mh_in.get("mh_ret_vol_weighted", 0.0) or 0.0),
        mh_pos_vol_weighted=float(mh_in.get("mh_pos_vol_weighted", 0.0) or 0.0),
        sig_fresh=sig_fresh_flag,
        fut_ret_60s=float(s_fut60),
        fut_ret_300s=float(s_fut300),
        basis_dev_usd=float(s_bdev),
        basis_stable=bool(s_bstable),
        global_trend_score=float(s_gtrend),
        has_bot_whitelist=(bot_opened_tickets is not None),
        has_pend_whitelist=(copilot_pending_tickets is not None),
        mh_bar_count=mh_bar_cnt,
        mh_eff_60m=mh_eff_60m,
        mh_net_60m_usd=mh_net_60m_usd,
        mh_eff_30m=mh_eff_30m,
        mh_net_30m_usd=mh_net_30m_usd,
        mh_r_5m_usd=mh_r_5m_usd,
        slow_trend_dir=int(slow_trend_dir),
        chop_hour_active=bool(chop_hour_active),
        ts=ts_now,
    )
