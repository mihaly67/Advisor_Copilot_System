#!/usr/bin/env python3
"""
btc_us_command_sigint_fa_lgbm_mcts.py
=====================================
USA HADSEREG MINTÁJÚ PARANCSNOKI LÁNC (JCS -> CJCS -> CCMD -> STOCKCOM)
ÉS VALÓSIDEJŰ NSA/SIGINT ORDER BOOK ADAPTER — Kizárólag BTCUSD-re!

Szerep a parancsnoki láncban:
  [JCS (Doktrína & 10/10 Guard)]
      ──▶ [CJCS (52-dim L1 + NSA/SIGINT + L2 Fa-LGBM)]
      ──▶ [CCMD / BTCCOM (L3 Numba MCTS + DEFCON)]
      ──▶ [STOCKCOM (L4 Austerlitz / Chancellorsville / Leuthen / Gaugaméla / Cannae / Dunkirk)]
"""
import json
import math
import os
import time
from typing import Any, Dict, List

DEFAULT_SIGINT_STATE_JSON = "/data/LGBM_copilot/state/btc_nsa_sigint_orderbook_fa_lgbm_mcts.json"

_SIGINT_CACHE: Dict[str, Any] = {"ts_read": 0.0, "data": None}


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def read_nsa_sigint_snapshot(
    state_path: str = DEFAULT_SIGINT_STATE_JSON,
    max_age_s: float = 6.0,
) -> Dict[str, Any]:
    """Gyors (<0.05 ms cache-elt) NSA/SIGINT multi-exchange orderbook olvasó + statisztikai jel-szintetizáló."""
    now = time.time()
    if (now - float(_SIGINT_CACHE["ts_read"])) < 0.25 and _SIGINT_CACHE["data"] is not None:
        return dict(_SIGINT_CACHE["data"])

    empty: Dict[str, Any] = {
        "fresh": False,
        "ts": 0.0,
        "exchanges_live": 0,
        "futures_mid": 0.0,
        "ic_mid": 0.0,
        "ic_bid": 0.0,
        "ic_ask": 0.0,
        "ic_spread": 0.0,
        "basis_usd": 0.0,
        "basis_delta_5s": 0.0,
        "basis_dev_usd": 0.0,
        "basis_stable": False,
        "fut_ret_5s": 0.0,
        "fut_ret_15s": 0.0,
        "fut_ret_60s": 0.0,
        "fut_ret_300s": 0.0,
        "obi_5": 0.0,
        "obi_10": 0.0,
        "obi_0_25": 0.0,
        "obi_25_150": 0.0,
        "obi_150_500": 0.0,
        "obi_500_1200": 0.0,
        "deep_book_skew": 0.0,
        "deep_bid_btc_500": 0.0,
        "deep_ask_btc_500": 0.0,
        "wall_skew": 0.0,
        "whale_bid_dist_usd": 0.0,
        "whale_bid_usd": 0.0,
        "whale_ask_dist_usd": 0.0,
        "whale_ask_usd": 0.0,
        "deep_wall_skew": 0.0,
        "max_depth_usd": 0.0,
        "depth_pull_delta": 0.0,
        "absorption_score": 0.0,
        "spoof_pull_score": 0.0,
        "cvd_5s_btc": 0.0,
        "cvd_15s_btc": 0.0,
        "cvd_60s_btc": 0.0,
        "liq_net_30s_usd": 0.0,
        "sigint_score": 0.0,
        "short_lead_signal": 0.0,
        "exhaustion_fade_signal": 0.0,
        "global_trend_score": 0.0,
        "bait_threat_dir": 0,
        "age_s": 9999.0,
    }

    if not state_path or not os.path.exists(state_path):
        _SIGINT_CACHE["ts_read"] = now
        _SIGINT_CACHE["data"] = empty
        return dict(empty)

    try:
        with open(state_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return dict(empty)

    ts_snap = float(raw.get("ts", 0.0) or 0.0)
    age_s = max(0.0, now - ts_snap)
    ex_live = int(raw.get("exchanges_live", 0) or 0)
    fresh = (ts_snap > 0.0) and (age_s <= max_age_s) and (ex_live >= 1)

    basis_usd = float(raw.get("basis_usd", 0.0) or 0.0)
    basis_d5 = float(raw.get("basis_delta_5s", 0.0) or 0.0)
    basis_dev = float(raw.get("basis_dev_usd", 0.0) or 0.0)
    basis_stable = bool(
        raw.get("basis_stable")
        if "basis_stable" in raw
        else (fresh and abs(basis_d5) < 15.0 and abs(basis_dev) < 15.0)
    )
    fut_r5 = float(raw.get("fut_ret_5s", 0.0) or 0.0)
    fut_r15 = float(raw.get("fut_ret_15s", 0.0) or 0.0)
    fut_r60 = float(raw.get("fut_ret_60s", 0.0) or 0.0)
    fut_r300 = float(raw.get("fut_ret_300s", 0.0) or 0.0)
    obi_5 = float(raw.get("obi_5", 0.0) or 0.0)
    obi_10 = float(raw.get("obi_10", 0.0) or 0.0)
    wall_skew = float(raw.get("wall_skew", 0.0) or 0.0)
    dpull = float(raw.get("depth_pull_delta", 0.0) or 0.0)
    cvd15 = float(raw.get("cvd_15s_btc", 0.0) or 0.0)
    liq30 = float(raw.get("liq_net_30s_usd", 0.0) or 0.0)

    # 2s..15s előrejelző vektor (basis_delta_5s IC=+0.216, obi_5 IC=+0.122, wall_skew IC=+0.116, dpull IC=+0.071)
    short_lead = _clamp(
        0.42 * math.tanh(basis_d5 / 4.0)
        + 0.30 * obi_5
        + 0.18 * wall_skew
        + 0.10 * dpull,
        -1.0,
        1.0,
    )

    # 15s..60s kifulladási / visszapattanási kontraindikátor (cvd_15s IC=-0.212, fut_r15 IC=-0.253, liq30 IC=+0.209)
    exhaustion_fade = _clamp(
        -0.45 * math.tanh(cvd15 / 12.0)
        - 0.35 * math.tanh(fut_r15 / 25.0)
        + 0.20 * math.tanh(liq30 / 150000.0),
        -1.0,
        1.0,
    )

    global_trend_score = _clamp(
        (0.45 * math.tanh(fut_r60 / 35.0) + 0.55 * math.tanh(fut_r300 / 85.0))
        * (1.0 if basis_stable else 0.25),
        -1.0,
        1.0,
    )

    threat_dir = 0
    if fresh:
        if basis_d5 >= 3.5 or (fut_r5 >= 8.0 and obi_5 >= 0.25):
            threat_dir = 1
        elif basis_d5 <= -3.5 or (fut_r5 <= -8.0 and obi_5 <= -0.25):
            threat_dir = -1

    res = {
        "fresh": bool(fresh),
        "ts": round(ts_snap, 3),
        "exchanges_live": ex_live,
        "futures_mid": round(float(raw.get("futures_mid", 0.0) or 0.0), 2),
        "ic_mid": round(float(raw.get("ic_mid", 0.0) or 0.0), 2),
        "ic_bid": round(float(raw.get("ic_bid", 0.0) or 0.0), 2),
        "ic_ask": round(float(raw.get("ic_ask", 0.0) or 0.0), 2),
        "ic_spread": round(float(raw.get("ic_spread", 0.0) or 0.0), 2),
        "basis_usd": round(basis_usd, 2),
        "basis_delta_5s": round(basis_d5, 2),
        "basis_dev_usd": round(basis_dev, 2),
        "basis_stable": bool(basis_stable),
        "fut_ret_5s": round(fut_r5, 2),
        "fut_ret_15s": round(fut_r15, 2),
        "fut_ret_60s": round(fut_r60, 2),
        "fut_ret_300s": round(fut_r300, 2),
        "obi_5": round(obi_5, 4),
        "obi_10": round(obi_10, 4),
        "obi_0_25": round(float(raw.get("obi_0_25", 0.0) or 0.0), 4),
        "obi_25_150": round(float(raw.get("obi_25_150", 0.0) or 0.0), 4),
        "obi_150_500": round(float(raw.get("obi_150_500", 0.0) or 0.0), 4),
        "obi_500_1200": round(float(raw.get("obi_500_1200", 0.0) or 0.0), 4),
        "deep_book_skew": round(float(raw.get("deep_book_skew", 0.0) or 0.0), 4),
        "deep_bid_btc_500": round(float(raw.get("deep_bid_btc_500", 0.0) or 0.0), 2),
        "deep_ask_btc_500": round(float(raw.get("deep_ask_btc_500", 0.0) or 0.0), 2),
        "wall_skew": round(wall_skew, 4),
        "whale_bid_dist_usd": round(float(raw.get("whale_bid_dist_usd", 0.0) or 0.0), 2),
        "whale_bid_usd": round(float(raw.get("whale_bid_usd", 0.0) or 0.0), 0),
        "whale_ask_dist_usd": round(float(raw.get("whale_ask_dist_usd", 0.0) or 0.0), 2),
        "whale_ask_usd": round(float(raw.get("whale_ask_usd", 0.0) or 0.0), 0),
        "deep_wall_skew": round(float(raw.get("deep_wall_skew", 0.0) or 0.0), 4),
        "max_depth_usd": round(float(raw.get("max_depth_usd", 0.0) or 0.0), 1),
        "depth_pull_delta": round(dpull, 4),
        "absorption_score": round(float(raw.get("absorption_score", 0.0) or 0.0), 4),
        "spoof_pull_score": round(float(raw.get("spoof_pull_score", 0.0) or 0.0), 4),
        "cvd_5s_btc": round(float(raw.get("cvd_5s_btc", 0.0) or 0.0), 3),
        "cvd_15s_btc": round(cvd15, 3),
        "cvd_60s_btc": round(float(raw.get("cvd_60s_btc", 0.0) or 0.0), 3),
        "liq_net_30s_usd": round(liq30, 1),
        "sigint_score": round(float(raw.get("sigint_score", 0.0) or 0.0), 4),
        "short_lead_signal": round(short_lead, 4),
        "exhaustion_fade_signal": round(exhaustion_fade, 4),
        "global_trend_score": round(global_trend_score, 4),
        "bait_threat_dir": int(threat_dir),
        "age_s": round(age_s, 2),
    }
    _SIGINT_CACHE["ts_read"] = now
    _SIGINT_CACHE["data"] = res
    return dict(res)


def build_us_command_status(
    intel: Any,
    cmd_out: Dict[str, Any],
    mcts_plan: Dict[str, Any],
    active_units: List[str],
    sigint: Dict[str, Any],
    doctrine_tel: Dict[str, Any],
) -> Dict[str, Any]:
    """Összeállítja az USA katonai parancsnoki hierarchia (JCS -> CJCS -> CCMD -> STOCKCOM) élő nézetét."""
    pb = str(cmd_out.get("playbook", "AZINCOURT_HOLD"))
    units_set = set(active_units or [])
    blitz_dir = int(cmd_out.get("blitz_trend_dir", 0) or 0)
    basis_stable = bool(cmd_out.get("basis_stable", sigint.get("basis_stable", False)))

    if blitz_dir != 0 and (
        any(u.startswith("BLITZ_PYRAMID") or u == "BLITZ_RAID_L1" for u in units_set)
        or pb in ("BLITZ_SPEARHEAD", "PURSUIT_EXPLOIT")
    ):
        maneuver = "BLITZ_RAID" if any(u.startswith("BLITZ_") for u in units_set) else "BLITZ_TREND"
    elif "AUSTERLITZ_STRIKE" in units_set:
        maneuver = "AUSTERLITZ"
    elif "CHANCELLORSVILLE_JACKSON" in units_set:
        maneuver = "CHANCELLORSVILLE"
    elif "LEUTHEN_AMBUSH" in units_set:
        maneuver = "LEUTHEN"
    elif pb == "BLITZ_SPEARHEAD":
        maneuver = "GAUGAMELA"
    elif pb == "CANNAE_FLANK":
        maneuver = "CANNAE"
    elif pb == "DUNKIRK_EVACUATE":
        maneuver = "DUNKIRK"
    elif pb == "CRECY_AMBUSH":
        maneuver = "CRECY"
    elif pb == "PURSUIT_EXPLOIT":
        maneuver = "PURSUIT"
    else:
        maneuver = "AZINCOURT_HOLD"

    return {
        "jcs": {
            "guard": "GUARD_10_10",
            "net_score": round(float(doctrine_tel.get("net_score", 0.0) or 0.0), 2),
            "stalemate_sec": round(float(doctrine_tel.get("stalemate_sec", 0.0) or 0.0), 1),
        },
        "cjcs": {
            "playbook": pb,
            "intel_dim": int(len(getattr(intel, "vec34", ()))) or 62,
            "sigint_fresh": bool(sigint.get("fresh", False)),
            "sigint_exchanges": int(sigint.get("exchanges_live", 0) or 0),
            "blitz_trend_dir": blitz_dir,
            "basis_stable": basis_stable,
        },
        "ccmd": {
            "theater": "BTCCOM",
            "arm": str(mcts_plan.get("tactical_arm", "HOLD_FORMATION")),
            "defcon": int(mcts_plan.get("defcon", 1) or 1),
            "cvar95": round(float(mcts_plan.get("cvar95", 0.0) or 0.0), 2),
        },
        "stockcom": {
            "mode": str(getattr(intel, "mode_str", "AUTONOMOUS_CMD")),
            "maneuver": maneuver,
            "blitz_trend_dir": blitz_dir,
            "basis_stable": basis_stable,
            "units": list(active_units or []),
        },
    }
