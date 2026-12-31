#!/usr/bin/env python3
"""
copilot_radar_bridge.py — Leak-free Academy Radar -> Copilot/Duelist/BTC-Parancsnok bridge.

Publishes live ACADEMY-01 v3 TCN + ACADEMY-02 v1 Causal SMC + HMM v2.1 / Tremor
snapshots atomically to `/data/LGBM_copilot/state/` for `BTCUSD` so `smc_live_trader.py`
(`TacticalDuelistBrain`, `BtcFaLgbmMctsChain`, `Adv100/Adv0`, etc.) consumes the exact
same verified signals shown on `academy_radar_panel.py`.

Strictly isolated to BTC symbols (`XAUUSD`/`EURUSD` untouched).
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

STATE_DIR = Path("/data/LGBM_copilot/state")
TRA_TCN_BTC_FILENAME = "tra_tcn_policy_BTCUSD.json"
ACADEMY_RADAR_BTC_FILENAME = "academy_radar_live_BTCUSD.json"
DEFAULT_MAX_AGE_SEC = 15.0


def _finite_or_none(v: Any, ndigits: int = 2) -> Optional[float]:
    try:
        fv = float(v)
        if math.isfinite(fv):
            return round(fv, ndigits)
    except Exception:
        pass
    return None


def _finite_float(v: Any, default: float = 0.0) -> float:
    try:
        fv = float(v)
        if math.isfinite(fv):
            return fv
    except Exception:
        pass
    return float(default)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    tmp.write_text(data, encoding="utf-8")
    os.replace(tmp, path)


def build_copilot_bridge_payloads(
    res: Dict[str, Any],
    symbol: str = "BTCUSD",
    now_ts: Optional[float] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Convert an `AcademyRadarEngine.evaluate_snapshot()` result into Copilot payloads."""
    if not res or not res.get("ready"):
        raise ValueError("Academy snapshot is not ready")

    ts = float(now_ts if now_ts is not None else time.time())
    sym = "BTCUSD" if "BTC" in str(symbol or "").upper() else str(symbol or "BTCUSD").upper()
    tcn = res.get("tcn") or {}
    smc = res.get("smc") or {}
    hmm = res.get("hmm") or {}
    mfe = res.get("mfe") or {}
    tr = res.get("tremor") or {}
    cg = res.get("chop_gate") or {}
    cons_code = str(res.get("consensus", "NEUTRAL") or "NEUTRAL")

    # 1. TRA-TCN Policy Payload (ACADEMY-01 v3 + optional 3-pillar consensus)
    rows = list(tcn.get("rows") or [])
    lv = int(tcn.get("long_votes", 0) or 0)
    sv = int(tcn.get("short_votes", 0) or 0)
    hv = max(0, len(rows) - lv - sv)
    p_l_raw = float(np.clip(_finite_float(tcn.get("p_long_avg", 0.5), 0.5), 0.01, 0.99))
    entropy = float(np.clip(_finite_float(hmm.get("entropy", 0.3), 0.3), 0.0, 1.0))
    p_noise_base = float(np.clip(0.30 * entropy, 0.0, 0.40))

    patch_itf = res.get("patch_itf") or {}
    cons3 = res.get("consensus_3way") or {}
    c4_raw = res.get("c4_path") or {}
    has_3way = isinstance(cons3, dict) and bool(cons3.get("code"))
    c3_code = str(cons3.get("code", "") or "") if has_3way else ""
    c3_dir = int(cons3.get("dir", 0) or 0) if has_3way else 0
    c3_votes = int(cons3.get("votes", 0) or 0) if has_3way else 0

    patch_itf_payload: Dict[str, Any] = {
        "ready": bool(patch_itf.get("ready", False)),
        "dir_4": int(patch_itf.get("dir_4", 0) or 0),
        "long_votes": int(patch_itf.get("long_votes", 0) or 0),
        "short_votes": int(patch_itf.get("short_votes", 0) or 0),
        "p_long_avg": round(float(np.clip(_finite_float(patch_itf.get("p_long_avg", 0.5), 0.5), 0.01, 0.99)), 4),
        "curve_text": str(patch_itf.get("curve_text", "") or ""),
    }
    c4_path_payload: Dict[str, Any] = {
        "ready": bool(c4_raw.get("ready", False)),
        "dir": int(c4_raw.get("dir", 0) or 0),
        "p_tb_1m": round(float(np.clip(_finite_float(c4_raw.get("p_tb_1m", 0.5), 0.5), 0.001, 0.999)), 4),
        "p_tb_3m": round(float(np.clip(_finite_float(c4_raw.get("p_tb_3m", 0.5), 0.5), 0.001, 0.999)), 4),
        "p_tb_5m": round(float(np.clip(_finite_float(c4_raw.get("p_tb_5m", 0.5), 0.5), 0.001, 0.999)), 4),
        "p_tb_avg": round(float(np.clip(_finite_float(c4_raw.get("p_tb_avg", 0.5), 0.5), 0.001, 0.999)), 4),
        "agrees_consensus": bool(c4_raw.get("agrees_consensus", False)),
        "opposes_consensus": bool(c4_raw.get("opposes_consensus", False)),
        "badge": str(c4_raw.get("badge", "") or ""),
        "label": str(c4_raw.get("label", "") or ""),
    }

    fast_l = sum(1 for r in rows[:3] if "LONG" in str(r.get("signal", "")))
    fast_s = sum(1 for r in rows[:3] if "SHORT" in str(r.get("signal", "")))
    tcn_dir_4 = int(tcn.get("dir_4", 0) or 0)

    # Ensure active SKALP/TOP25 signals survive post-storm ATR compression in Copilot/Duelist
    p_l_eff = p_l_raw
    if tcn_dir_4 == 1 or (lv >= 2 and sv == 0):
        min_edge = 0.042 + 0.010 * min(4, max(lv, sv))
        p_l_eff = max(p_l_eff, 0.50 + min_edge)
    elif tcn_dir_4 == -1 or (sv >= 2 and lv == 0):
        min_edge = 0.042 + 0.010 * min(4, max(lv, sv))
        p_l_eff = min(p_l_eff, 0.50 - min_edge)

    p_long = round(p_l_eff * (1.0 - p_noise_base), 4)
    p_short = round((1.0 - p_l_eff) * (1.0 - p_noise_base), 4)
    p_noise = round(max(0.0, 1.0 - p_long - p_short), 4)
    if c3_code == "CONFLICT_VETO" or cons_code == "CONFLICT_VETO":
        tcn_consensus = "HOLD / CONFLICT"
    elif c3_code == "SUPER_BUY":
        tcn_consensus = "STRONG LONG"
    elif c3_code == "SUPER_SELL":
        tcn_consensus = "STRONG SHORT"
    elif lv >= 4 and sv == 0:
        tcn_consensus = "STRONG LONG"
    elif sv >= 4 and lv == 0:
        tcn_consensus = "STRONG SHORT"
    elif c3_code == "AGREE_2OF3_BUY" or tcn_dir_4 == 1 or (fast_l >= 2 and fast_s == 0):
        tcn_consensus = "SCALP FLOW LONG"
    elif c3_code == "AGREE_2OF3_SELL" or tcn_dir_4 == -1 or (fast_s >= 2 and fast_l == 0):
        tcn_consensus = "SCALP FLOW SHORT"
    else:
        tcn_consensus = "HOLD / NEUTRAL"

    mfe5_pts = _finite_float(mfe.get("mfe5_pts", 0.0), 0.0)
    mfe10_pts = _finite_float(mfe.get("mfe10_pts", 0.0), 0.0)
    tra_tcn_payload: Dict[str, Any] = {
        "sym": sym,
        "ts": round(ts, 3),
        "status": "OK",
        "source": "academy_tcn_v3",
        "model_engine": str(tcn.get("model_engine", "academy_tcn_v3")),
        "consensus": tcn_consensus,
        "agreement": f"{lv}L | {sv}S | {hv}H",
        "p_long": p_long,
        "p_short": p_short,
        "p_noise": p_noise,
        "p_long_raw": round(p_l_raw, 4),
        "mfe5_pts": round(mfe5_pts, 2),
        "mfe10_pts": round(mfe10_pts, 2),
        "curve_text": str(tcn.get("curve_text", "") or ""),
    }
    if "ts_short_p" in tcn:
        tra_tcn_payload["ts_short_p"] = round(_finite_float(tcn.get("ts_short_p", 0.5), 0.5), 4)
    if "ts_med_p" in tcn:
        tra_tcn_payload["ts_med_p"] = round(_finite_float(tcn.get("ts_med_p", 0.5), 0.5), 4)
    if has_3way:
        tra_tcn_payload["consensus_3way"] = c3_code
        tra_tcn_payload["consensus_3way_votes"] = c3_votes
        tra_tcn_payload["patch_itf"] = patch_itf_payload

    # 2. Causal SMC + Structure + Consensus Payload (ACADEMY-02 v1 + ACADEMY-03)
    struct_rows = list(smc.get("struct_rows") or [])
    s0 = _finite_float(struct_rows[0].get("p_long", 0.5), 0.5) if len(struct_rows) > 0 else 0.5
    s1 = _finite_float(struct_rows[1].get("p_long", 0.5), 0.5) if len(struct_rows) > 1 else 0.5
    s2 = _finite_float(struct_rows[2].get("p_long", 0.5), 0.5) if len(struct_rows) > 2 else 0.5
    st_score = 0.45 * (s0 - 0.5) + 0.35 * (s1 - 0.5) + 0.20 * (s2 - 0.5)

    smc_dir_4 = int(smc.get("dir_4", 0) or 0)
    smc_pl = float(np.clip(_finite_float(smc.get("p_long_avg", 0.5), 0.5), 0.01, 0.99))
    smc_lv = int(smc.get("long_votes", 0) or 0)
    smc_sv = int(smc.get("short_votes", 0) or 0)

    if st_score >= 0.08:
        smc_bias = "BULLISH" if smc_dir_4 >= 0 else "NEUTRAL"
    elif st_score <= -0.08:
        smc_bias = "BEARISH" if smc_dir_4 <= 0 else "NEUTRAL"
    elif smc_dir_4 == 1:
        smc_bias = "BULLISH"
    elif smc_dir_4 == -1:
        smc_bias = "BEARISH"
    else:
        smc_bias = "NEUTRAL"

    conf_smc = round(
        float(np.clip(52.0 + (abs(smc_pl - 0.5) / 0.055) * 28.0 + 5.0 * max(smc_lv, smc_sv), 50.0, 95.0)),
        1,
    )
    if smc_dir_4 == 1 or (smc_lv > smc_sv and (smc_pl >= 0.503 or smc_bias == "BULLISH" or cons_code == "AGREE_BUY")):
        polars_pred: Dict[str, Any] = {"signal": "LONG", "confidence": conf_smc, "source": "academy_smc_v1"}
    elif smc_dir_4 == -1 or (smc_sv > smc_lv and (smc_pl <= 0.497 or smc_bias == "BEARISH" or cons_code == "AGREE_SELL")):
        polars_pred = {"signal": "SHORT", "confidence": conf_smc, "source": "academy_smc_v1"}
    else:
        polars_pred = {"signal": "WAIT", "confidence": 50.0, "source": "academy_smc_v1"}

    price = _finite_float(res.get("price", 0.0), 0.0)
    comb_e = 0.45 * (p_l_raw - 0.5) + 0.35 * (smc_pl - 0.5) + 0.20 * st_score
    if has_3way and patch_itf_payload["ready"]:
        comb_e = (
            0.35 * (p_l_raw - 0.5)
            + 0.25 * (smc_pl - 0.5)
            + 0.25 * (patch_itf_payload["p_long_avg"] - 0.5)
            + 0.15 * st_score
        )
    partial_buy = cons_code == "PARTIAL" and (tcn_dir_4 + smc_dir_4) > 0 and comb_e > 0.0
    partial_sell = cons_code == "PARTIAL" and (tcn_dir_4 + smc_dir_4) < 0 and comb_e < 0.0
    if c3_code == "CONFLICT_VETO" or cons_code == "CONFLICT_VETO":
        state_pred: Dict[str, Any] = {
            "direction": "WAIT",
            "probability": 50,
            "target_price": 0.0,
            "source": "academy_consensus_3way" if has_3way else "academy_consensus",
        }
    elif c3_code == "SUPER_BUY":
        prob = 60.0 + (abs(comb_e) / 0.06) * 28.0 + 11.0
        if c4_path_payload["ready"]:
            if c4_path_payload["agrees_consensus"]:
                prob += 2.0
            elif c4_path_payload["opposes_consensus"]:
                prob = min(prob, 72.0)
        state_pred = {
            "direction": "LONG",
            "probability": int(round(np.clip(prob, 65.0, 96.0))),
            "target_price": round(price + max(25.0, mfe5_pts), 2),
            "source": "academy_consensus_3way",
        }
    elif c3_code == "SUPER_SELL":
        prob = 60.0 + (abs(comb_e) / 0.06) * 28.0 + 11.0
        if c4_path_payload["ready"]:
            if c4_path_payload["agrees_consensus"]:
                prob += 2.0
            elif c4_path_payload["opposes_consensus"]:
                prob = min(prob, 72.0)
        state_pred = {
            "direction": "SHORT",
            "probability": int(round(np.clip(prob, 65.0, 96.0))),
            "target_price": round(price - max(25.0, mfe5_pts), 2),
            "source": "academy_consensus_3way",
        }
    elif c3_code == "AGREE_2OF3_BUY":
        prob = 62.0 + (abs(comb_e) / 0.06) * 20.0
        if c4_path_payload["ready"] and c4_path_payload["opposes_consensus"]:
            prob = min(prob, 68.0)
        state_pred = {
            "direction": "LONG",
            "probability": int(round(np.clip(prob, 62.0, 82.0))),
            "target_price": round(price + max(25.0, mfe5_pts), 2),
            "source": "academy_consensus_3way",
        }
    elif c3_code == "AGREE_2OF3_SELL":
        prob = 62.0 + (abs(comb_e) / 0.06) * 20.0
        if c4_path_payload["ready"] and c4_path_payload["opposes_consensus"]:
            prob = min(prob, 68.0)
        state_pred = {
            "direction": "SHORT",
            "probability": int(round(np.clip(prob, 62.0, 82.0))),
            "target_price": round(price - max(25.0, mfe5_pts), 2),
            "source": "academy_consensus_3way",
        }
    elif cons_code == "AGREE_BUY" or partial_buy or (comb_e >= 0.015 and smc_dir_4 >= 0 and tcn_dir_4 >= 0):
        prob = int(
            round(
                np.clip(
                    60.0 + (abs(comb_e) / 0.06) * 28.0 + (6.0 if cons_code == "AGREE_BUY" else 0.0),
                    60.0,
                    94.0,
                )
            )
        )
        state_pred = {
            "direction": "LONG",
            "probability": prob,
            "target_price": round(price + max(25.0, mfe5_pts), 2),
            "source": "academy_consensus",
        }
    elif cons_code == "AGREE_SELL" or partial_sell or (comb_e <= -0.015 and smc_dir_4 <= 0 and tcn_dir_4 <= 0):
        prob = int(
            round(
                np.clip(
                    60.0 + (abs(comb_e) / 0.06) * 28.0 + (6.0 if cons_code == "AGREE_SELL" else 0.0),
                    60.0,
                    94.0,
                )
            )
        )
        state_pred = {
            "direction": "SHORT",
            "probability": prob,
            "target_price": round(price - max(25.0, mfe5_pts), 2),
            "source": "academy_consensus",
        }
    else:
        state_pred = {
            "direction": "WAIT",
            "probability": 50,
            "target_price": 0.0,
            "source": "academy_consensus",
        }

    # 3. SMC Context Overlay (OB/FVG proximity, sweep/wick direction, active zones)
    z = smc.get("zones") or {}
    bull_bot = _finite_or_none(z.get("bull_bot"), 2)
    bull_top = _finite_or_none(z.get("bull_top"), 2)
    bear_bot = _finite_or_none(z.get("bear_bot"), 2)
    bear_top = _finite_or_none(z.get("bear_top"), 2)
    if bool(z.get("in_bull")):
        bull_prox = 1.0
    elif bull_top is not None:
        bull_dist_atr = max(0.0, _finite_float(z.get("bull_dist_atr", 9.9), 9.9))
        bull_prox = float(np.clip(1.0 - bull_dist_atr / 1.5, 0.0, 1.0))
    else:
        bull_prox = 0.0
    if bool(z.get("in_bear")):
        bear_prox = 1.0
    elif bear_bot is not None:
        bear_dist_atr = max(0.0, _finite_float(z.get("bear_dist_atr", 9.9), 9.9))
        bear_prox = float(np.clip(1.0 - bear_dist_atr / 1.5, 0.0, 1.0))
    else:
        bear_prox = 0.0
    zone_imb = round(float(np.clip(bull_prox - bear_prox, -1.0, 1.0)), 3)

    bull_ev = bool(z.get("sweep_rec_bull")) or bool(z.get("wick_rej_bull"))
    bear_ev = bool(z.get("sweep_rec_bear")) or bool(z.get("wick_rej_bear"))
    if bull_ev and not bear_ev:
        sweep_dir = 1.0
    elif bear_ev and not bull_ev:
        sweep_dir = -1.0
    else:
        sweep_dir = 0.0

    smc_ctx_overlay: Dict[str, Any] = {
        "zone_imb": zone_imb,
        "sweep_dir": sweep_dir,
        "bull_bot": bull_bot,
        "bull_top": bull_top,
        "bear_bot": bear_bot,
        "bear_top": bear_top,
        "atr_5m": round(_finite_float(res.get("atr_5m", 100.0), 100.0), 2),
    }

    # 4. HMM v2.1 + Tremor/Doji Overlay
    p_shock = float(np.clip(_finite_float(hmm.get("p_shock", 0.0), 0.0), 0.0, 1.0))
    p_shock_raw = float(np.clip(_finite_float(hmm.get("p_shock_raw", 0.0), 0.0), 0.0, 1.0))
    tremor_score = float(np.clip(_finite_float(tr.get("tremor_score", 0.0), 0.0), 0.0, 1.0))
    hmm_overlay: Dict[str, Any] = {
        "p_shock": round(p_shock, 4),
        "p_shock_raw": round(p_shock_raw, 4),
        "is_shock": bool(hmm.get("is_shock", False)),
        "entropy": round(entropy, 4),
        "dq_speed": round(max(0.0, _finite_float(hmm.get("dq_speed", 0.0), 0.0)), 4),
        "er_20": round(float(np.clip(_finite_float(res.get("er_20", 0.0), 0.0), 0.0, 1.0)), 4),
        "chop_blocked": bool(cg.get("chop_blocked", False)),
        "tremor_score": round(tremor_score, 4),
        "tremor_critical": bool(tr.get("is_critical", False)),
        "anom_score": round(float(max(p_shock, tremor_score)), 4),
    }

    radar_live_payload: Dict[str, Any] = {
        "sym": sym,
        "ts": round(ts, 3),
        "source": "academy_radar_v1",
        "schema_version": 2,
        "consensus": cons_code,
        "price": round(price, 2),
        "smc_bias": smc_bias,
        "polars_pred": polars_pred,
        "state_pred": state_pred,
        "smc_ctx_overlay": smc_ctx_overlay,
        "hmm_overlay": hmm_overlay,
        "tra_tcn": tra_tcn_payload,
    }
    if has_3way:
        radar_live_payload["consensus_3way"] = dict(cons3)
        radar_live_payload["patch_itf"] = patch_itf_payload
    if c4_raw:
        radar_live_payload["c4_path"] = c4_path_payload
    sg_raw = res.get("self_guard")
    if isinstance(sg_raw, dict) and sg_raw:
        radar_live_payload["self_guard"] = {
            "window_n": int(sg_raw.get("window_n", 36) or 36),
            "min_hit": float(sg_raw.get("min_hit", 0.48) or 0.48),
            "summary": str(sg_raw.get("summary", "") or ""),
        }
    return tra_tcn_payload, radar_live_payload


def publish_academy_bridge_files(
    res: Dict[str, Any],
    symbol: str = "BTCUSD",
    state_dir: Path = STATE_DIR,
    now_ts: Optional[float] = None,
) -> bool:
    """Atomically write both BTCUSD Academy bridge JSON files."""
    if "BTC" not in str(symbol or "").upper():
        return False
    if not res or not res.get("ready"):
        return False
    try:
        tra_payload, live_payload = build_copilot_bridge_payloads(res, symbol=symbol, now_ts=now_ts)
        sd = Path(state_dir)
        _atomic_write_json(sd / TRA_TCN_BTC_FILENAME, tra_payload)
        _atomic_write_json(sd / ACADEMY_RADAR_BTC_FILENAME, live_payload)
        return True
    except Exception:
        return False


def _bars_list_to_df(bars: Sequence[Dict[str, Any]], tail_n: int = 1800) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for b in list(bars)[-tail_n:]:
        try:
            raw_t = b.get("ts", b.get("time", 0))
            if isinstance(raw_t, (int, float, np.integer, np.floating)):
                ts = int(raw_t)
            else:
                ts = int(pd.to_datetime(raw_t, utc=True).timestamp())
            if ts <= 0:
                continue
            rows.append({
                "ts": ts,
                "open": float(b["open"]),
                "high": float(b["high"]),
                "low": float(b["low"]),
                "close": float(b["close"]),
            })
        except Exception:
            continue
    if not rows:
        return pd.DataFrame(columns=["dt", "ts", "year", "open", "high", "low", "close"])
    df = pd.DataFrame(rows).drop_duplicates(subset=["ts"], keep="last").sort_values("ts").reset_index(drop=True)
    df["dt"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    df["year"] = df["dt"].dt.year.astype(np.int32)
    return df[["dt", "ts", "year", "open", "high", "low", "close"]]


def _cur_bar_to_dict(cur_bar: Optional[Dict[str, Any]]) -> Optional[Dict[str, float]]:
    if not cur_bar:
        return None
    try:
        raw_t = cur_bar.get("ts", cur_bar.get("time", 0))
        ts = float(int(raw_t) if isinstance(raw_t, (int, float, np.integer, np.floating)) else pd.to_datetime(raw_t, utc=True).timestamp())
        if ts <= 0:
            return None
        return {
            "ts": ts,
            "open": float(cur_bar["open"]),
            "high": float(cur_bar["high"]),
            "low": float(cur_bar["low"]),
            "close": float(cur_bar["close"]),
        }
    except Exception:
        return None


class CopilotAcademyFeed:
    """Fast file reader + lazy CPU fallback engine for `smc_live_trader.py` on BTCUSD."""

    def __init__(self, state_dir: Path = STATE_DIR, max_age_sec: float = DEFAULT_MAX_AGE_SEC) -> None:
        self.state_dir = Path(state_dir)
        self.max_age_sec = float(max_age_sec)
        self._lock = threading.Lock()
        self._mem_ts: float = 0.0
        self._mem_payload: Optional[Dict[str, Any]] = None
        self._last_fallback_ts: float = 0.0
        self._engine: Any = None
        self._hist_m1: Optional[pd.DataFrame] = None
        self._hist_load_attempted: bool = False

    def _read_fresh_json(self, now_ts: float) -> Optional[Dict[str, Any]]:
        p = self.state_dir / ACADEMY_RADAR_BTC_FILENAME
        if not p.exists():
            return None
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            ts = float(d.get("ts", 0.0) or 0.0)
            if (now_ts - ts) <= self.max_age_sec and isinstance(d.get("tra_tcn"), dict):
                return d
        except Exception:
            pass
        return None

    def _run_fallback_eval(
        self,
        symbol: str,
        bars_1m: Sequence[Dict[str, Any]],
        current_bar: Optional[Dict[str, Any]],
        bid: float,
        ask: float,
        now_ts: float,
    ) -> Optional[Dict[str, Any]]:
        # Lazy imports strictly inside fallback to prevent circular imports
        from wingman_academy.academy_radar_panel import AcademyRadarEngine, _build_rolling_5m_from_m1
        from wingman_academy.wingman_live_runner import _load_history_init_m1

        if self._engine is None:
            self._engine = AcademyRadarEngine(device="cpu")

        df_m1 = _bars_list_to_df(bars_1m, tail_n=3600)
        if len(df_m1) < 350 and not self._hist_load_attempted:
            self._hist_load_attempted = True
            try:
                self._hist_m1 = _load_history_init_m1()
            except Exception:
                self._hist_m1 = None
        if len(df_m1) < 350 and self._hist_m1 is not None and not self._hist_m1.empty:
            if df_m1.empty:
                df_m1 = self._hist_m1.tail(3600).reset_index(drop=True)
            else:
                df_m1 = (
                    pd.concat([self._hist_m1.tail(3600), df_m1], ignore_index=True)
                    .drop_duplicates(subset=["ts"], keep="last")
                    .sort_values("ts")
                    .tail(3600)
                    .reset_index(drop=True)
                )

        cur_m1 = _cur_bar_to_dict(current_bar)
        df_5m = _build_rolling_5m_from_m1(df_m1, max_5m_bars=720)
        if len(df_5m) < 65:
            return None

        spread = max(0.5, float(ask) - float(bid)) if (ask > 0 and bid > 0) else 5.0
        res = self._engine.evaluate_snapshot(df_5m, None, df_m1, cur_m1, spread_usd=spread)
        if not res.get("ready"):
            return None
        _, live_payload = build_copilot_bridge_payloads(res, symbol=symbol, now_ts=now_ts)
        publish_academy_bridge_files(res, symbol=symbol, state_dir=self.state_dir, now_ts=now_ts)
        return live_payload

    def get_overlay(
        self,
        symbol: str,
        bars_1m: Sequence[Dict[str, Any]],
        current_bar: Optional[Dict[str, Any]],
        bid: float,
        ask: float,
        now_ts: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """Return live Academy overlay dict for BTC symbols, or `None` for non-BTC."""
        if "BTC" not in str(symbol or "").upper():
            return None
        ts_now = float(now_ts if now_ts is not None else time.time())

        # Fast memory cache (<1.0s)
        if (
            self._mem_payload is not None
            and (ts_now - self._mem_ts) < 1.0
            and (ts_now - float(self._mem_payload.get("ts", 0.0) or 0.0)) <= self.max_age_sec
        ):
            return self._mem_payload

        # Fast file read (<0.05 ms when academy_radar_panel.py is open)
        fresh = self._read_fresh_json(ts_now)
        if fresh is not None:
            self._mem_payload = fresh
            self._mem_ts = ts_now
            return fresh

        # Throttled CPU fallback when panel is closed / file stale
        with self._lock:
            fresh2 = self._read_fresh_json(ts_now)
            if fresh2 is not None:
                self._mem_payload = fresh2
                self._mem_ts = ts_now
                return fresh2
            if (ts_now - self._last_fallback_ts) < 3.0:
                return self._mem_payload if (
                    self._mem_payload is not None
                    and (ts_now - float(self._mem_payload.get("ts", 0.0) or 0.0)) <= self.max_age_sec
                ) else None
            self._last_fallback_ts = ts_now
            try:
                fb = self._run_fallback_eval(symbol, bars_1m, current_bar, bid, ask, ts_now)
            except Exception:
                fb = None
            if fb is not None:
                self._mem_payload = fb
                self._mem_ts = ts_now
            return fb


_DEFAULT_FEED: Optional[CopilotAcademyFeed] = None


def get_default_copilot_academy_feed() -> CopilotAcademyFeed:
    global _DEFAULT_FEED
    if _DEFAULT_FEED is None:
        _DEFAULT_FEED = CopilotAcademyFeed()
    return _DEFAULT_FEED
