#!/usr/bin/env python3
"""
academy_radar_panel.py — Új Wingman Academy Pilótasegéd Radar Panel (BTCUSD).

Megtartja a megszokott Breeze Dark elrendezést és a vízszintes zöld/piros
`DualBarRow` valószínűségi sávokat a HMM, TCN és SMC oszlopokban, de minden
elavult/szivárgó örökölt modellt a vakteszten igazolt új motorokra cserél:
  1. HMM v2.1 (`vol_only_k3` kauzális előre-szűrő): Nyugodt / Élénk / Sokk + fizikai mutatók
  2. ACADEMY-01 v3 Multi-Horizont TCN: +1p, +2p, +3p, +5p, +7p, +10p irány + MFE5/MFE10
  3. ACADEMY-02 v1 Kauzális SMC: +1p, +2p, +3p, +5p + 5m/15m/1h struktúra + aktív OB/FVG zónák
  4. Gyors 1m/2m/3m/5m iránytűk + Chop-Gate (ER20 & MFE5) + 0.25xATR visszahúzás / A-B-C szintek
  5. Élő 3-tőzsdés Mély-L2 Orderbook DOM (Binance + Bybit + OKX, csak olvasás)

BIZTONSÁG: SZIGORÚAN CSAK OLVASÁS (Read-Only)!
  - Csak ZMQ SUB 5557 portra csatlakozik, SOHA nem nyitja meg az 5558-as PUSH portot.
  - Egyetlen MT5 megbízást sem küld és semmit sem zár le.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TRA_TCN_DISABLED", "1")

import numpy as np
import pandas as pd
import torch
import zmq

from PyQt5.QtCore import QRectF, QThread, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QPainter
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QScrollArea,
    QTabWidget,
    QTextBrowser,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v8_rl.alpha_lab.stage1_timeframe_physics import compute_atr14
from btc_v8_rl.hmm_v2 import CausalForwardHMMv2
from btc_v9_guerrilla.live_runner import DEFAULT_HISTORY_INIT, load_history_init_5m
from wingman_academy import BAR_SEC, HORIZONS_ALL, LOT_SIZE, MODELS_DIR
from wingman_academy.data_5m_1m import build_price_features_causal, filter_hmm_7col
from wingman_academy.smc_short_horizon import (
    _causal_smc_kernel,
    add_v2_interaction_features,
    build_causal_smc_features,
)
from wingman_academy.lab_j_radar_4th_pillar_benchmark import (
    MICRO_COL_NAMES,
    PatchITransformer,
    SEQ_1M_LEN,
    build_1m_micro_features_nb,
    build_1m_seq_batch_nb,
)
from wingman_academy.lab_l_self_guard_exam import compute_causal_rolling_hit_rate
from wingman_academy.lgbm_pro_pipeline import (
    PRENOV_BUNDLE as LGBM_PRO_PRENOV_BUNDLE,
    predict_lgbm_pro_live,
)
from wingman_academy.tremor_doji import compute_tremor_doji_snapshot
from wingman_academy.copilot_radar_bridge import publish_academy_bridge_files
from wingman_academy.live_tactics_15s import (
    TACTIC_LABELS,
    read_tactic_override,
    write_tactic_override,
)
from wingman_academy.wingman_live_runner import (
    CHOP_ER20_MIN,
    CHOP_MAX_SPREAD_USD,
    MAX_TOTAL_RISK_USD,
    PAT_A_MAX_SEC,
    PAT_A_TRIG_PTS,
    PAT_B_DIP_PTS,
    PAT_B_REC_MAX_SEC,
    PAT_C_CUT_PTS,
    PAT_C_CUT_SEC,
    STATUS_PATH as WINGMAN_STATUS_PATH,
    _aggregate_m1_df_to_tf,
    _fast_tf_bias,
    _load_history_init_m1,
    compute_pullback_pts,
    evaluate_chop_gate,
)

SIGINT_PATH = Path("/data/LGBM_copilot/state/btc_nsa_sigint_orderbook_fa_lgbm_mcts.json")
SMC_HORIZONS: Tuple[str, ...] = ("+1m", "+2m", "+3m", "+5m")
SMC_HORIZON_MINS: Tuple[int, ...] = (1, 2, 3, 5)
TCN_NOISE_FLOORS: Tuple[float, ...] = (0.015, 0.013, 0.011, 0.010, 0.011, 0.010)
PATCH_NOISE_FLOORS: Tuple[float, ...] = (0.015, 0.013, 0.011, 0.010, 0.011, 0.010)
C4_TB_NOISE_FLOOR: float = 0.012
MAX_SAFE_LOT_WARN: float = 0.05
SMC_NOISE_FLOOR: float = 0.009
M1_NUDGE_WEIGHTS: Tuple[float, ...] = (1.00, 0.80, 0.55, 0.30)
HARD_REAR_GUARD_PTS = MAX_TOTAL_RISK_USD / LOT_SIZE  # 180 pt @ 0.01 lot
SELF_GUARD_HORIZONS: Tuple[int, ...] = (1, 2)
SELF_GUARD_WINDOW: int = 36
SELF_GUARD_MIN_RESOLVED: int = 10
SELF_GUARD_MIN_HIT: float = 0.48

BREEZE_DARK_QSS = """
QMainWindow { background-color: #1a1c1e; }
QWidget {
    background-color: #1a1c1e;
    color: #eff0f1;
    font-family: 'Noto Sans', 'Segoe UI', sans-serif;
    font-size: 12px;
}
QTextEdit {
    background-color: #131517;
    border: 1px solid #2d3136;
    border-radius: 4px;
    color: #eff0f1;
    font-size: 11px;
    padding: 4px;
}
QFrame.card-outer {
    background-color: #232629;
    border: 1px solid #3e444a;
    border-radius: 5px;
    padding: 4px;
}
QFrame.card-inner {
    background-color: #202326;
    border: 1px solid #31363b;
    border-radius: 4px;
    padding: 3px;
}
QFrame.bottom-box {
    background-color: #1c2024;
    border: 1px solid #00aaff;
    border-radius: 5px;
    padding: 4px;
}
QProgressBar {
    background-color: #131517;
    border: 1px solid #31363b;
    border-radius: 3px;
    text-align: center;
    color: #ffffff;
    font-size: 10px;
    font-weight: bold;
}
QProgressBar::chunk { border-radius: 2px; }
QTabWidget::pane {
    border: 1px solid #3a3f44;
    background-color: #202326;
    border-radius: 6px;
    top: -1px;
}
QTabBar::tab {
    background-color: #16181b;
    color: #90a4ae;
    border: 1px solid #2d3136;
    border-bottom: none;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    padding: 3px 8px;
    font-size: 11px;
    font-weight: bold;
    margin-right: 2px;
}
QTabBar::tab:selected {
    background-color: #202326;
    color: #00E5FF;
    border: 1px solid #3a3f44;
    border-bottom: 2px solid #00E5FF;
}
QTabBar::tab:hover:!selected { background-color: #26292d; color: #ffffff; }
QTextBrowser {
    background-color: #131517;
    border: 1px solid #2d3136;
    border-radius: 5px;
    color: #d1d4dc;
    font-size: 12px;
    padding: 8px;
    line-height: 1.45;
}
QScrollArea { background-color: transparent; border: none; }
QScrollBar:vertical { width: 6px; background: #16181b; }
QScrollBar::handle:vertical { background: #3e444a; border-radius: 3px; }
"""


# ---------------------------------------------------------------------------
# Pure Helpers (shared logic, strictly read-only & testable)
# ---------------------------------------------------------------------------
def extract_hud_positions(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Parse real bridge parallel arrays (`pos_tickets/pos_types/pos_prices/pos_volumes`) + dict fallback."""
    out: List[Dict[str, Any]] = []
    inc_sym = str(payload.get("symbol", "") or "")
    if "pos_tickets" in payload:
        p_tix = payload.get("pos_tickets") or []
        p_typ = payload.get("pos_types") or []
        p_prc = payload.get("pos_prices") or []
        p_vol = payload.get("pos_volumes", payload.get("pos_lots", [])) or []
        for idx, raw_tk in enumerate(p_tix):
            try:
                tk = int(raw_tk or 0)
            except Exception:
                continue
            if tk <= 0:
                continue
            raw_side = p_typ[idx] if idx < len(p_typ) else 0
            try:
                p_side = int(raw_side)
                if p_side not in (-1, 1):
                    sr = str(raw_side).upper()
                    p_side = 1 if "BUY" in sr else (-1 if "SELL" in sr else 0)
            except Exception:
                sr = str(raw_side).upper()
                p_side = 1 if "BUY" in sr else (-1 if "SELL" in sr else 0)
            try:
                p_px = float(p_prc[idx]) if idx < len(p_prc) else 0.0
            except Exception:
                p_px = 0.0
            try:
                p_v = float(p_vol[idx]) if idx < len(p_vol) else 0.0
                if not np.isfinite(p_v) or p_v < 0.0:
                    p_v = 0.0
            except Exception:
                p_v = 0.0
            out.append({"symbol": inc_sym, "ticket": tk, "side": p_side, "price_open": p_px, "volume": p_v})
        return out

    for p in (payload.get("positions", []) or []):
        try:
            tk = int(p.get("ticket", 0) or 0)
        except Exception:
            continue
        if tk <= 0:
            continue
        sr = str(p.get("type", p.get("side", ""))).upper()
        p_side = 1 if ("BUY" in sr or sr in ("0", "1")) else (-1 if ("SELL" in sr or sr == "-1") else 0)
        p_px = float(p.get("price_open", p.get("open_price", 0.0)) or 0.0)
        try:
            p_v = float(p.get("volume", p.get("lot", 0.0)) or 0.0)
            if not np.isfinite(p_v) or p_v < 0.0:
                p_v = 0.0
        except Exception:
            p_v = 0.0
        out.append({"symbol": str(p.get("symbol", inc_sym) or ""), "ticket": tk, "side": p_side, "price_open": p_px, "volume": p_v})
    return out


def extract_hud_pendings_lots(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Parse real bridge pending arrays (`pending_tickets/pending_volumes`) + dict fallback."""
    out: List[Dict[str, Any]] = []
    inc_sym = str(payload.get("symbol", "") or "")
    if "pending_tickets" in payload:
        o_tix = payload.get("pending_tickets") or []
        o_vol = payload.get("pending_volumes", payload.get("pending_lots", [])) or []
        for idx, raw_tk in enumerate(o_tix):
            try:
                tk = int(raw_tk or 0)
            except Exception:
                continue
            if tk <= 0:
                continue
            try:
                ov = float(o_vol[idx]) if idx < len(o_vol) else 0.0
                if not np.isfinite(ov) or ov < 0.0:
                    ov = 0.0
            except Exception:
                ov = 0.0
            out.append({"symbol": inc_sym, "ticket": tk, "volume": ov})
        return out

    for p in (payload.get("pending_orders", []) or []):
        try:
            tk = int(p.get("ticket", 0) or 0)
        except Exception:
            continue
        if tk <= 0:
            continue
        try:
            ov = float(p.get("volume", p.get("lot", 0.0)) or 0.0)
            if not np.isfinite(ov) or ov < 0.0:
                ov = 0.0
        except Exception:
            ov = 0.0
        out.append({"symbol": str(p.get("symbol", inc_sym) or ""), "ticket": tk, "volume": ov})
    return out


def evaluate_lot_limit_warning(
    positions: Sequence[Dict[str, Any]],
    pendings: Sequence[Dict[str, Any]],
    max_lot: float = MAX_SAFE_LOT_WARN,
) -> Dict[str, Any]:
    """Warn in red if any BTC open/pending item or total exposure exceeds `max_lot`."""
    btc_pos = [p for p in positions if ("BTC" in str(p.get("symbol", "")).upper() or not p.get("symbol"))]
    btc_pend = [p for p in pendings if ("BTC" in str(p.get("symbol", "")).upper() or not p.get("symbol"))]

    open_vols = [max(0.0, float(p.get("volume", 0.0) or 0.0)) for p in btc_pos]
    pend_vols = [max(0.0, float(p.get("volume", 0.0) or 0.0)) for p in btc_pend]
    max_open = max(open_vols) if open_vols else 0.0
    tot_open = float(sum(open_vols))
    max_pend = max(pend_vols) if pend_vols else 0.0
    tot_pend = float(sum(pend_vols))
    max_any = max(max_open, max_pend)
    tot_any = tot_open + tot_pend
    lim = float(max_lot) + 1e-6

    alert = bool(max_open > lim or tot_open > lim or max_pend > lim or tot_pend > lim)
    if not alert:
        return {
            "alert": False,
            "max_lot": float(max_lot),
            "max_open_lot": round(max_open, 2),
            "total_open_lot": round(tot_open, 2),
            "max_pending_lot": round(max_pend, 2),
            "total_pending_lot": round(tot_pend, 2),
            "max_any_lot": round(max_any, 2),
            "total_any_lot": round(tot_any, 2),
            "badge_text": "",
            "banner_text": "",
        }

    parts: List[str] = []
    if max_open > lim or tot_open > lim:
        parts.append(f"nyitva {tot_open:.2f} lot (max {max_open:.2f})")
    if max_pend > lim or tot_pend > lim:
        parts.append(f"pending {tot_pend:.2f} lot (max {max_pend:.2f})")
    peak = max(tot_open, tot_pend, max_any)
    return {
        "alert": True,
        "max_lot": float(max_lot),
        "max_open_lot": round(max_open, 2),
        "total_open_lot": round(tot_open, 2),
        "max_pending_lot": round(max_pend, 2),
        "total_pending_lot": round(tot_pend, 2),
        "max_any_lot": round(max_any, 2),
        "total_any_lot": round(tot_any, 2),
        "badge_text": f"🚨 LOT {peak:.2f}!",
        "banner_text": (
            f"🚨 TÚL NAGY LOT FIGYELMEZTETÉS (>{max_lot:.2f} lot): "
            + " · ".join(parts)
            + " — Ellenőrizd a méretet azonnal!"
        ),
    }


def compute_3way_consensus(
    t_dir: int,
    s_dir: int,
    p_dir: int,
    t1_d: int,
    s1_d: int,
    p1_d: int,
) -> Dict[str, Any]:
    """3-pillar consensus across TCN v3, Causal SMC v1, and Patch-iTransformer."""
    dirs = [int(t_dir), int(s_dir), int(p_dir)]
    n_buy = dirs.count(1)
    n_sell = dirs.count(-1)
    if n_buy == 3:
        return {
            "code": "SUPER_BUY",
            "dir": 1,
            "votes": 3,
            "t_dir": int(t_dir),
            "s_dir": int(s_dir),
            "p_dir": int(p_dir),
            "badge": "🟢 3/3 SZUPER BUY",
            "desc": "TCN + SMC + Patch-iTransf. mind BUY!",
        }
    if n_sell == 3:
        return {
            "code": "SUPER_SELL",
            "dir": -1,
            "votes": 3,
            "t_dir": int(t_dir),
            "s_dir": int(s_dir),
            "p_dir": int(p_dir),
            "badge": "🔴 3/3 SZUPER SELL",
            "desc": "TCN + SMC + Patch-iTransf. mind SELL!",
        }
    if n_buy > 0 and n_sell > 0:
        return {
            "code": "CONFLICT_VETO",
            "dir": 0,
            "votes": 0,
            "t_dir": int(t_dir),
            "s_dir": int(s_dir),
            "p_dir": int(p_dir),
            "badge": "⚠️ ELLENTMONDÁS (VÉTÓ)",
            "desc": "Az oszlopok egymás ellen mutatnak — kivárás!",
        }
    if n_buy == 2:
        return {
            "code": "AGREE_2OF3_BUY",
            "dir": 1,
            "votes": 2,
            "t_dir": int(t_dir),
            "s_dir": int(s_dir),
            "p_dir": int(p_dir),
            "badge": "🟡 2/3 SKALP BUY",
            "desc": "2 oszlop BUY, 1 semleges — óvatos skalp.",
        }
    if n_sell == 2:
        return {
            "code": "AGREE_2OF3_SELL",
            "dir": -1,
            "votes": 2,
            "t_dir": int(t_dir),
            "s_dir": int(s_dir),
            "p_dir": int(p_dir),
            "badge": "🟡 2/3 SKALP SELL",
            "desc": "2 oszlop SELL, 1 semleges — óvatos skalp.",
        }
    if t1_d != 0 and t1_d == s1_d == p1_d:
        is_b = t1_d == 1
        return {
            "code": "SUPER_BUY" if is_b else "SUPER_SELL",
            "dir": int(t1_d),
            "votes": 3,
            "t_dir": int(t_dir),
            "s_dir": int(s_dir),
            "p_dir": int(p_dir),
            "badge": "🟢 3/3 SZUPER BUY" if is_b else "🔴 3/3 SZUPER SELL",
            "desc": "Gyors +1p összhang mindhárom oszlopban!",
        }
    if n_buy == 1 or n_sell == 1:
        d = 1 if n_buy == 1 else -1
        return {
            "code": "PARTIAL",
            "dir": d,
            "votes": 1,
            "t_dir": int(t_dir),
            "s_dir": int(s_dir),
            "p_dir": int(p_dir),
            "badge": "🟡 1/3 GYENGE",
            "desc": "Csak egy oszlop aktív — kivárás / visszateszt.",
        }
    return {
        "code": "NEUTRAL",
        "dir": 0,
        "votes": 0,
        "t_dir": int(t_dir),
        "s_dir": int(s_dir),
        "p_dir": int(p_dir),
        "badge": "⚪ 0/3 SEMLEGES",
        "desc": "Nincs egyértelmű irány — kivárás.",
    }


def _normalize_hmm3(p_calm: float, p_active: float, p_shock: float) -> Tuple[float, float, float]:
    vals = [max(0.0, float(v)) if np.isfinite(v) else 0.0 for v in (p_calm, p_active, p_shock)]
    tot = sum(vals)
    if tot <= 1e-12:
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    return (vals[0] / tot, vals[1] / tot, vals[2] / tot)


def _classify_horizon_prob(p_long: float, thr20: float, thr10: float) -> Tuple[str, str]:
    """Returns `(signal_label, tier_tag)` comparing probability against inner-val thresholds."""
    if p_long >= 0.5 + thr10:
        return ("LONG★", "TOP10")
    if p_long >= 0.5 + thr20:
        return ("LONG", "TOP20")
    if p_long <= 0.5 - thr10:
        return ("SHORT★", "TOP10")
    if p_long <= 0.5 - thr20:
        return ("SHORT", "TOP20")
    return ("HOLD", "ZAJ")


def _summarize_tcn_curve(rows: Sequence[Dict[str, Any]]) -> Tuple[str, str]:
    """Plain-Hungarian description of the +1m -> +10m TCN temporal curve."""
    def _sgn(sig: str) -> int:
        return 1 if "LONG" in sig else (-1 if "SHORT" in sig else 0)

    signs = [_sgn(r["signal"]) for r in rows]  # [1m, 2m, 3m, 5m, 7m, 10m]
    short_s = sum(signs[:3])
    mid_s = sum(signs[2:4])
    long_s = sum(signs[4:])
    n_l = sum(1 for s in signs if s > 0)
    n_s = sum(1 for s in signs if s < 0)

    if n_l >= 4 and n_s == 0:
        return ("🚀 Kitartó LONG ív (+1p→+10p) — csúszó védelemmel futtatható!", "#4ade80")
    if n_s >= 4 and n_l == 0:
        return ("☄️ Kitartó SHORT ív (+1p→+10p) — csúszó védelemmel futtatható!", "#f87171")
    if abs(short_s) >= 2 and (long_s == 0 or short_s * long_s < 0):
        d = "LONG" if short_s > 0 else "SHORT"
        return (f"⚡ Rövid +1..3p {d} impulzus, +7..10p kifullad — gyors profit-eltevés!", "#facc15")
    if abs(long_s) >= 2 and abs(short_s) <= 1 and short_s * long_s <= 0:
        d = "LONG" if long_s > 0 else "SHORT"
        return (f"🔄 Késleltetett +5..10p {d} kibontakozás — várd a visszahúzást!", "#38bdf8")
    if n_l > 0 and n_s > 0:
        return ("⚠️ Ellentétes időablakok a görbén — rángatás/forduló veszély!", "#fbbf24")
    if abs(mid_s) >= 1 and n_l + n_s <= 2:
        d = "LONG" if mid_s > 0 else "SHORT"
        return (f"🟡 Gyenge/óvatos {d} hajlam — csak biztosabb visszatesztből.", "#cbd5e1")
    return ("⚪ Megoszló / zajos időablakok — kivárás javasolt.", "#94a3b8")


def _classify_horizon_prob_adaptive(
    p_long: float, thr_scalp: float, thr20: float, thr10: float
) -> Tuple[str, str]:
    """3-tier adaptive causal classification: ERŐS★ / TOP25 / SKALP / ZAJ."""
    if p_long >= 0.5 + thr10:
        return ("LONG★", "ERŐS")
    if p_long <= 0.5 - thr10:
        return ("SHORT★", "ERŐS")
    if p_long >= 0.5 + thr20:
        return ("LONG", "TOP25")
    if p_long <= 0.5 - thr20:
        return ("SHORT", "TOP25")
    if p_long >= 0.5 + thr_scalp:
        return ("LONG", "SKALP")
    if p_long <= 0.5 - thr_scalp:
        return ("SHORT", "SKALP")
    return ("HOLD", "ZAJ")


def _compute_m1_micro_smc(df_m1_eval: pd.DataFrame) -> Dict[str, Any]:
    """Strictly causal 1-minute Micro-SMC (k=2 swings, OB/FVG zones, wick/sweep reactions)."""
    empty = {
        "ready": False,
        "bias": 0.0, "bos": 0.0, "choch": 0.0,
        "in_bull": 0.0, "in_bear": 0.0,
        "wick_bull": 0.0, "wick_bear": 0.0,
        "sweep_bull": 0.0, "sweep_bear": 0.0,
        "dist_bull_atr": 0.0, "dist_bear_atr": 0.0,
        "bull_touches": 0, "bear_touches": 0,
        "bull_bot": float("nan"), "bull_top": float("nan"),
        "bear_bot": float("nan"), "bear_top": float("nan"),
        "nudge": 0.0,
    }
    if df_m1_eval is None or len(df_m1_eval) < 35:
        return empty
    sub = df_m1_eval.tail(240).reset_index(drop=True)
    o1 = sub["open"].to_numpy(dtype=np.float64)
    h1 = sub["high"].to_numpy(dtype=np.float64)
    l1 = sub["low"].to_numpy(dtype=np.float64)
    c1 = sub["close"].to_numpy(dtype=np.float64)
    atr1 = compute_atr14(h1, l1, c1)
    feats1, zones1 = _causal_smc_kernel(o1, h1, l1, c1, atr1, 2, 6.0, 0.12, 120)
    f = feats1[-1]
    z = zones1[-1]
    def _fv(val: Any) -> float:
        fv = float(val)
        return fv if np.isfinite(fv) else 0.0
    bias = _fv(f[14])
    bos = _fv(f[12])
    choch = _fv(f[13])
    in_bull = _fv(f[2])
    in_bear = _fv(f[3])
    wick_bull = _fv(f[4])
    wick_bear = _fv(f[5])
    sweep_bull = _fv(f[6])
    sweep_bear = _fv(f[7])
    nudge = float(
        np.clip(
            0.008 * bias
            + 0.007 * bos
            + 0.010 * choch
            + 0.009 * (sweep_bull - sweep_bear)
            + 0.006 * (wick_bull - wick_bear)
            + 0.004 * (in_bull - in_bear),
            -0.022,
            0.022,
        )
    )
    return {
        "ready": True,
        "bias": bias, "bos": bos, "choch": choch,
        "in_bull": in_bull, "in_bear": in_bear,
        "wick_bull": wick_bull, "wick_bear": wick_bear,
        "sweep_bull": sweep_bull, "sweep_bear": sweep_bear,
        "dist_bull_atr": _fv(f[0]), "dist_bear_atr": _fv(f[1]),
        "bull_touches": int(round(_fv(f[10]))), "bear_touches": int(round(_fv(f[11]))),
        "bull_bot": float(z[0]), "bull_top": float(z[1]),
        "bear_bot": float(z[2]), "bear_top": float(z[3]),
        "nudge": nudge,
    }


def _structure_row_from_vals(
    name: str, bias: float, bos: float, choch: float, extra_note: str = ""
) -> Dict[str, Any]:
    score = float(np.clip(0.25 * bias + 0.12 * bos + 0.15 * choch, -0.42, 0.42))
    p_l = 0.5 + score
    p_s = 1.0 - p_l
    if score >= 0.075:
        sig = "LONG"
    elif score <= -0.075:
        sig = "SHORT"
    else:
        sig = "HOLD"
    ev = ""
    if choch > 0:
        ev = "CHoCH↗"
    elif choch < 0:
        ev = "CHoCH↘"
    elif bos > 0:
        ev = "BOS↗"
    elif bos < 0:
        ev = "BOS↘"
    else:
        ev = "Sáv"
    tag = f"{ev}{extra_note}"
    return {"name": name, "signal": sig, "p_long": p_l, "p_short": p_s, "tag": tag}


def _compass_row_from_bias(name: str, bias: Dict[str, Any]) -> Dict[str, Any]:
    d = int(bias.get("dir", 0))
    er = float(bias.get("er", 0.0))
    mag = float(np.clip(0.10 + 0.28 * er, 0.10, 0.38))
    if d == 1:
        p_l, p_s, sig = 0.5 + mag, 0.5 - mag, "LONG"
    elif d == -1:
        p_l, p_s, sig = 0.5 - mag, 0.5 + mag, "SHORT"
    else:
        p_l, p_s, sig = 0.50, 0.50, "HOLD"
    return {
        "name": name,
        "signal": sig,
        "dir": d,
        "p_long": p_l,
        "p_short": p_s,
        "er": er,
        "ret_atr": float(bias.get("ret_atr", 0.0)),
        "label": str(bias.get("label", "—")),
        "tag": f"ER:{er:.2f}",
    }


def _build_rolling_5m_from_m1(df_m1: pd.DataFrame, max_5m_bars: int = 320) -> pd.DataFrame:
    """Strictly causal rolling 5m candles from contiguous 5-bar M1 blocks.

    Prevents the 5-second "baby candle" artifact at new 5m clock boundaries
    (every bar spans 4m01s..5m00s of real price action).
    """
    if df_m1 is None or len(df_m1) < 25:
        return pd.DataFrame(columns=["dt", "ts", "year", "open", "high", "low", "close"])
    n = len(df_m1)
    rem = n % 5
    sub = df_m1.iloc[rem:].reset_index(drop=True)
    m = len(sub) // 5
    ts = sub["ts"].to_numpy(dtype=np.int64).reshape(m, 5)[:, 0]
    o = sub["open"].to_numpy(dtype=np.float64).reshape(m, 5)[:, 0]
    h = sub["high"].to_numpy(dtype=np.float64).reshape(m, 5).max(axis=1)
    l = sub["low"].to_numpy(dtype=np.float64).reshape(m, 5).min(axis=1)
    c = sub["close"].to_numpy(dtype=np.float64).reshape(m, 5)[:, -1]
    out = pd.DataFrame({"ts": ts, "open": o, "high": h, "low": l, "close": c}).tail(max_5m_bars).reset_index(drop=True)
    out["dt"] = pd.to_datetime(out["ts"], unit="s", utc=True)
    out["year"] = out["dt"].dt.year.astype(np.int32)
    return out[["dt", "ts", "year", "open", "high", "low", "close"]]


def _pb_qss(bg: str, brd: str, fg: str, chk: str) -> str:
    return (
        f"QProgressBar {{ background-color: {bg}; border: 1px solid {brd}; border-radius: 3px; "
        f"text-align: center; color: {fg}; font-size: 9px; font-weight: bold; }} "
        f"QProgressBar::chunk {{ background-color: {chk}; border-radius: 2px; }}"
    )


def _append_live_bar(df_closed: pd.DataFrame, cur_bar: Optional[Dict[str, float]], tail_n: int) -> pd.DataFrame:
    base = df_closed.tail(tail_n).reset_index(drop=True)
    if cur_bar is None:
        return base
    cts = int(cur_bar["ts"])
    if not base.empty and cts <= int(base["ts"].iloc[-1]):
        return base
    row = pd.DataFrame([{
        "dt": pd.to_datetime(cts, unit="s", utc=True),
        "ts": cts,
        "year": int(datetime.fromtimestamp(cts, tz=timezone.utc).year),
        "open": float(cur_bar["open"]),
        "high": float(cur_bar["high"]),
        "low": float(cur_bar["low"]),
        "close": float(cur_bar["close"]),
    }])
    return pd.concat([base, row], ignore_index=True)


# ---------------------------------------------------------------------------
# Pure Testable Inference Backend (CPU-first, strictly causal, zero leakage)
# ---------------------------------------------------------------------------
class AcademyRadarEngine:
    """Frozen pre-Nov2026 HMM v2.1 + LGBM-PRO (native 1m + Trend-Scan + MFE) + Causal SMC v1 engine."""

    def __init__(self, device: str = "cpu") -> None:
        if device == "cuda" and torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        self.winner_cfg = json.loads((MODELS_DIR / "academy03_winner_config.json").read_text(encoding="utf-8"))
        self.conf_scale = float(self.winner_cfg.get("signal_cfg", {}).get("conf_scale", 1.15))

        with open(LGBM_PRO_PRENOV_BUNDLE, "rb") as f:
            self.lgbm_pro_pack = pickle.load(f)
        self.tcn_pack = self.lgbm_pro_pack  # compatibility alias for adaptive threshold fields
        self.q_mfe_run = float(self.lgbm_pro_pack.get("q_mfe_run", self.winner_cfg.get("q_mfe_run", 0.72)))

        with open(MODELS_DIR / "academy02_smc_pre_nov2026.pkl", "rb") as f:
            self.smc_pack = pickle.load(f)

        self.hmm = CausalForwardHMMv2.from_payload(self.lgbm_pro_pack["hmm_payload"])
        self.hmm_p90 = float(self.lgbm_pro_pack["hmm_p90"])

        # C3 PatchTST + iTransformer (frozen pre-Nov2026, 60m 1m micro-series)
        self.patch_pack: Optional[Dict[str, Any]] = None
        self.patch_model: Optional[PatchITransformer] = None
        patch_path = MODELS_DIR / "lab_j_winner_pre_nov2026.pt"
        if patch_path.exists():
            self.patch_pack = torch.load(patch_path, map_location="cpu", weights_only=False)
            self.patch_model = PatchITransformer(
                n_ch=int(self.patch_pack.get("n_ch", 6)),
                seq_len=int(self.patch_pack.get("seq_len", SEQ_1M_LEN)),
                d_model=48,
                n_out=len(HORIZONS_ALL),
            ).to(self.device)
            self.patch_model.load_state_dict(self.patch_pack["state_dict"])
            self.patch_model.eval()

        # C4 Triple-Barrier + 1m Micro-Physics path-safety filter (frozen pre-Nov2026)
        self.c4_pack: Optional[Dict[str, Any]] = None
        c4_path = MODELS_DIR / "lab_j_c4_tb_pre_nov2026.pkl"
        if c4_path.exists():
            with open(c4_path, "rb") as f:
                self.c4_pack = pickle.load(f)

        self._last_closed_5m_ts: int = -1
        self._cached_closed_5m: Dict[str, Any] = {"dir": 0, "lbl": "NEUT", "p_tcn_1m": 0.5, "p_smc_1m": 0.5}

    def _run_tcn_and_smc_core(
        self,
        df_5m: pd.DataFrame,
        df_m1_eval: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        df_tcn = df_5m.tail(320).reset_index(drop=True)
        fp = build_price_features_causal(df_tcn)
        hm = filter_hmm_7col(self.hmm, fp)

        # LGBM-PRO native-1m inference (replaces retired TCN v3)
        p_ts_short = 0.5
        p_ts_med = 0.5
        tcn_p_hist: Optional[np.ndarray] = None
        tcn_hist_ts: Optional[np.ndarray] = None
        tcn_hist_close: Optional[np.ndarray] = None
        if df_m1_eval is not None and len(df_m1_eval) >= 120:
            lp = predict_lgbm_pro_live(
                df_m1_eval,
                self.lgbm_pro_pack,
                self.hmm,
                n_hist_windows=96,
                stride=5,
                df_5m_override=df_tcn,
            )
            p_tcn = np.asarray(lp["p_cur"], dtype=np.float64)
            mfe_raw = np.asarray(lp["mfe_raw_cur"], dtype=np.float64)
            p_ts_short = float(lp["p_ts_short_cur"])
            p_ts_med = float(lp["p_ts_med_cur"])
            p_hist_sg = np.asarray(lp["p_hist"], dtype=np.float64)
            tcn_p_hist = p_hist_sg
            tcn_hist_ts = np.asarray(lp["hist_ts"], dtype=np.int64)
            tcn_hist_close = np.asarray(lp["hist_close"], dtype=np.float64)
            if len(p_hist_sg) >= 12:
                p_hist = p_hist_sg[-min(len(p_hist_sg), 72) :]
                abs_h = np.abs(p_hist - 0.50)
                tcn_q48 = np.quantile(abs_h, 0.48, axis=0)
                tcn_q65 = np.quantile(abs_h, 0.65, axis=0)
                tcn_q82 = np.quantile(abs_h, 0.82, axis=0)
                abs_h_fast = abs_h[-16:]
                if len(abs_h_fast) >= 8:
                    tcn_q48 = np.minimum(tcn_q48, np.quantile(abs_h_fast, 0.48, axis=0))
                    tcn_q65 = np.minimum(tcn_q65, np.quantile(abs_h_fast, 0.65, axis=0))
                    tcn_q82 = np.minimum(tcn_q82, np.quantile(abs_h_fast, 0.82, axis=0))
            else:
                v20 = np.asarray(self.lgbm_pro_pack["val_confs_20"], dtype=np.float64)
                v10 = np.asarray(self.lgbm_pro_pack["val_confs_10"], dtype=np.float64)
                tcn_q48 = 0.45 * v20
                tcn_q65 = 0.72 * v20
                tcn_q82 = 0.95 * v10
        else:
            p_tcn = np.full(len(HORIZONS_ALL), 0.5, dtype=np.float64)
            mfe_raw = np.zeros(2, dtype=np.float64)
            v20 = np.asarray(self.lgbm_pro_pack["val_confs_20"], dtype=np.float64)
            v10 = np.asarray(self.lgbm_pro_pack["val_confs_10"], dtype=np.float64)
            tcn_q48 = 0.45 * v20
            tcn_q65 = 0.72 * v20
            tcn_q82 = 0.95 * v10

        df_smc_in = df_5m.tail(720).reset_index(drop=True)
        sf, _, zones_4col = build_causal_smc_features(df_smc_in)
        if self.smc_pack.get("variant") in ("v2", "v3"):
            sf = pd.concat([sf, add_v2_interaction_features(sf)], axis=1)
        w_s = min(72, len(sf))
        Xs_tail = np.nan_to_num(
            sf[self.smc_pack["cols"]].to_numpy(dtype=np.float64)[-w_s:],
            nan=0.0, posinf=10.0, neginf=-10.0,
        ).astype(np.float32)
        p_smc: Dict[str, float] = {}
        smc_p_hist: Dict[str, np.ndarray] = {}
        smc_q48: Dict[str, float] = {}
        smc_q65: Dict[str, float] = {}
        smc_q82: Dict[str, float] = {}
        for hk in SMC_HORIZONS:
            pr_hk = self.smc_pack["lgb"][hk].predict_proba(Xs_tail)[:, 1].astype(np.float64)
            p_smc[hk] = float(pr_hk[-1])
            if hk in ("+1m", "+2m"):
                smc_p_hist[hk] = pr_hk
            if len(pr_hk) >= 12:
                ae = np.abs(pr_hk - 0.50)
                q48_m = float(np.quantile(ae, 0.48))
                q65_m = float(np.quantile(ae, 0.65))
                q82_m = float(np.quantile(ae, 0.82))
                ae_fast = ae[-16:]
                if len(ae_fast) >= 8:
                    q48_m = min(q48_m, float(np.quantile(ae_fast, 0.48)))
                    q65_m = min(q65_m, float(np.quantile(ae_fast, 0.65)))
                    q82_m = min(q82_m, float(np.quantile(ae_fast, 0.82)))
                smc_q48[hk] = q48_m
                smc_q65[hk] = q65_m
                smc_q82[hk] = q82_m
            else:
                v20s = float(self.smc_pack["thr20_lgb"][hk])
                smc_q48[hk] = 0.45 * v20s
                smc_q65[hk] = 0.72 * v20s
                smc_q82[hk] = 1.25 * v20s
        smc_hist_ts = df_smc_in["ts"].to_numpy(dtype=np.int64)[-w_s:] + 240
        smc_hist_close = df_smc_in["close"].to_numpy(dtype=np.float64)[-w_s:]
        return {
            "fp": fp,
            "hm": hm,
            "p_tcn": p_tcn,
            "p_ts_short": p_ts_short,
            "p_ts_med": p_ts_med,
            "tcn_p_hist": tcn_p_hist,
            "tcn_hist_ts": tcn_hist_ts,
            "tcn_hist_close": tcn_hist_close,
            "tcn_q48": tcn_q48,
            "tcn_q65": tcn_q65,
            "tcn_q82": tcn_q82,
            "mfe_raw": mfe_raw,
            "sf_last": sf.iloc[-1],
            "zones_last": zones_4col[-1],
            "p_smc": p_smc,
            "smc_p_hist": smc_p_hist,
            "smc_hist_ts": smc_hist_ts,
            "smc_hist_close": smc_hist_close,
            "smc_q48": smc_q48,
            "smc_q65": smc_q65,
            "smc_q82": smc_q82,
        }

    def _compute_closed_anchor(
        self,
        bars_5m_closed: pd.DataFrame,
        bars_m1_closed: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        if bars_5m_closed is None or len(bars_5m_closed) < 65:
            return {"dir": 0, "lbl": "NEUT", "p_tcn_1m": 0.5, "p_smc_1m": 0.5}
        lts = int(bars_5m_closed["ts"].iloc[-1])
        if lts == self._last_closed_5m_ts:
            return self._cached_closed_5m
        core = self._run_tcn_and_smc_core(
            bars_5m_closed.tail(320).reset_index(drop=True),
            bars_m1_closed.tail(600).reset_index(drop=True) if (bars_m1_closed is not None and not bars_m1_closed.empty) else None,
        )
        p_t1 = float(core["p_tcn"][0])
        p_s1 = float(core["p_smc"]["+1m"])
        atr_c = float(
            compute_atr14(
                bars_5m_closed["high"].to_numpy(dtype=np.float64),
                bars_5m_closed["low"].to_numpy(dtype=np.float64),
                bars_5m_closed["close"].to_numpy(dtype=np.float64),
            )[-1]
        )
        if not np.isfinite(atr_c) or atr_c <= 1e-6:
            atr_c = 100.0
        vol_damp_c = float(np.clip(atr_c / 110.0, 0.68, 1.00))
        eff_t = min(
            float(self.tcn_pack["val_confs_20"][0]) * 0.62,
            max(TCN_NOISE_FLOORS[0] * vol_damp_c, float(core["tcn_q48"][0]) * vol_damp_c),
        )
        eff_s = min(
            float(self.smc_pack["thr20_lgb"]["+1m"]) * 0.62,
            max(SMC_NOISE_FLOOR * vol_damp_c, float(core["smc_q48"]["+1m"])),
        )
        td = 1 if p_t1 >= 0.5 + eff_t else (-1 if p_t1 <= 0.5 - eff_t else 0)
        sd = 1 if p_s1 >= 0.5 + eff_s else (-1 if p_s1 <= 0.5 - eff_s else 0)
        if td != 0 and td * sd >= 0:
            d5 = td
        elif sd != 0 and td == 0:
            d5 = sd
        else:
            d5 = 0
        lbl = "BUY" if d5 == 1 else ("SELL" if d5 == -1 else "NEUT")
        self._last_closed_5m_ts = lts
        self._cached_closed_5m = {
            "dir": d5,
            "lbl": lbl,
            "p_tcn_1m": round(p_t1, 4),
            "p_smc_1m": round(p_s1, 4),
        }
        return self._cached_closed_5m

    def _run_patch_itransformer(self, df_m1_eval: pd.DataFrame, atr_5m: float) -> Dict[str, Any]:
        """Strictly causal C3 PatchTST + iTransformer inference on 60m 1m micro-series."""
        empty_rows = [
            {
                "horizon": f"+{h_min}m",
                "label": f"+{h_min} perc" + ("⭐" if h_min in (3, 5) else ""),
                "signal": "HOLD",
                "tier": "ZAJ",
                "p_long": 0.5,
                "p_short": 0.5,
                "thr_scalp": 0.02,
                "thr20": 0.04,
                "thr10": 0.06,
                "tag": "ZAJ",
            }
            for h_min in HORIZONS_ALL
        ]
        if self.patch_model is None or self.patch_pack is None or df_m1_eval is None or len(df_m1_eval) < SEQ_1M_LEN:
            return {
                "ready": False,
                "rows": empty_rows,
                "long_votes": 0,
                "short_votes": 0,
                "p_long_avg": 0.5,
                "curve_text": "⚪ Nincs elég 1p adat a Patch-iTransf.-hoz.",
                "curve_col": "#94a3b8",
                "dir_4": 0,
            }

        m1_ts = df_m1_eval["ts"].to_numpy(dtype=np.int64)
        m1_o = df_m1_eval["open"].to_numpy(dtype=np.float64)
        m1_h = df_m1_eval["high"].to_numpy(dtype=np.float64)
        m1_l = df_m1_eval["low"].to_numpy(dtype=np.float64)
        m1_c = df_m1_eval["close"].to_numpy(dtype=np.float64)
        m = len(m1_c)
        end_arr_cal = np.arange(m - 1, max(SEQ_1M_LEN - 2, m - 1 - 360), -10, dtype=np.int64)[::-1]
        end_arr = np.arange(m - 1, max(SEQ_1M_LEN - 2, m - 1 - 400), -10, dtype=np.int64)[::-1]
        sel = np.arange(len(end_arr), dtype=np.int64)
        batch = build_1m_seq_batch_nb(m1_o, m1_h, m1_l, m1_c, end_arr, sel)

        with torch.no_grad():
            bx = torch.from_numpy(batch).to(self.device)
            p_hist_sg = torch.sigmoid(self.patch_model(bx)).detach().cpu().numpy().astype(np.float64)

        p_hist = p_hist_sg[-len(end_arr_cal) :]
        p_cur = p_hist[-1]
        if len(p_hist) >= 12:
            abs_h = np.abs(p_hist - 0.50)
            p_q48 = np.quantile(abs_h, 0.48, axis=0)
            p_q65 = np.quantile(abs_h, 0.65, axis=0)
            p_q82 = np.quantile(abs_h, 0.82, axis=0)
            abs_fast = abs_h[-8:]
            if len(abs_fast) >= 6:
                p_q48 = np.minimum(p_q48, np.quantile(abs_fast, 0.48, axis=0))
                p_q65 = np.minimum(p_q65, np.quantile(abs_fast, 0.65, axis=0))
                p_q82 = np.minimum(p_q82, np.quantile(abs_fast, 0.82, axis=0))
        else:
            v20 = np.asarray(self.patch_pack["val_confs_20"], dtype=np.float64)
            v10 = np.asarray(self.patch_pack["val_confs_10"], dtype=np.float64)
            p_q48 = 0.45 * v20
            p_q65 = 0.72 * v20
            p_q82 = 0.95 * v10

        p_hts = m1_ts[end_arr]
        p_hpx = m1_c[end_arr]
        patch_guards: Dict[str, Dict[str, Any]] = {}
        for idx_g, h_g in enumerate(SELF_GUARD_HORIZONS):
            patch_guards[f"+{h_g}m"] = compute_causal_rolling_hit_rate(
                p_hist_sg[:, idx_g], p_hts, p_hpx, m1_ts, m1_c,
                horizon_min=h_g, window_n=SELF_GUARD_WINDOW,
                min_resolved=SELF_GUARD_MIN_RESOLVED, min_hit_cut=SELF_GUARD_MIN_HIT,
            )

        vol_damp = float(np.clip(atr_5m / 110.0, 0.68, 1.00))
        patch_rows: List[Dict[str, Any]] = []
        guarded_patch_idx = set()
        for idx, h_min in enumerate(HORIZONS_ALL):
            pl = float(np.clip(p_cur[idx], 0.001, 0.999))
            ps = 1.0 - pl
            val_thr20 = float(self.patch_pack["val_confs_20"][idx])
            val_thr10 = float(self.patch_pack["val_confs_10"][idx])
            floor_i = float(PATCH_NOISE_FLOORS[idx]) * vol_damp
            eff_thr10 = min(val_thr10, max(floor_i * 2.0, float(p_q82[idx])))
            eff_thr20 = min(val_thr20, max(floor_i * 1.35, float(p_q65[idx]) * vol_damp))
            eff_thr_scalp = min(val_thr20 * 0.62, max(floor_i, float(p_q48[idx]) * vol_damp))
            sig, tier = _classify_horizon_prob_adaptive(pl, eff_thr_scalp, eff_thr20, eff_thr10)
            g_info = patch_guards.get(f"+{h_min}m")
            if g_info and g_info["blocked"]:
                sig, tier = "HOLD", f"ŐR:{int(round(g_info['hit_rate'] * 100))}%"
                guarded_patch_idx.add(idx)
            patch_rows.append({
                "horizon": f"+{h_min}m",
                "label": f"+{h_min} perc" + ("⭐" if h_min in (3, 5) else ""),
                "signal": sig,
                "tier": tier,
                "p_long": pl,
                "p_short": ps,
                "thr_scalp": round(eff_thr_scalp, 4),
                "thr20": round(eff_thr20, 4),
                "thr10": round(eff_thr10, 4),
                "tag": tier,
            })

        p_lean_l = sum(1 for i, r in enumerate(patch_rows) if i not in guarded_patch_idx and (r["p_long"] - 0.5) >= 0.80 * PATCH_NOISE_FLOORS[i] * vol_damp)
        p_lean_s = sum(1 for i, r in enumerate(patch_rows) if i not in guarded_patch_idx and (0.5 - r["p_long"]) >= 0.80 * PATCH_NOISE_FLOORS[i] * vol_damp)
        if p_lean_l >= 4 and p_lean_s == 0:
            for i, r in enumerate(patch_rows):
                if i not in guarded_patch_idx and r["signal"] == "HOLD" and (r["p_long"] - 0.5) >= 0.80 * PATCH_NOISE_FLOORS[i] * vol_damp:
                    r["signal"], r["tier"], r["tag"] = "LONG", "SKALP", "SKALP"
        elif p_lean_s >= 4 and p_lean_l == 0:
            for i, r in enumerate(patch_rows):
                if i not in guarded_patch_idx and r["signal"] == "HOLD" and (0.5 - r["p_long"]) >= 0.80 * PATCH_NOISE_FLOORS[i] * vol_damp:
                    r["signal"], r["tier"], r["tag"] = "SHORT", "SKALP", "SKALP"

        lv = sum(1 for r in patch_rows if "LONG" in r["signal"])
        sv = sum(1 for r in patch_rows if "SHORT" in r["signal"])
        dir_4 = 1 if (lv > sv and lv >= 2) else (-1 if (sv > lv and sv >= 2) else 0)
        curve_text, curve_col = _summarize_tcn_curve(patch_rows)
        p_long_avg = float(np.mean([r["p_long"] for r in patch_rows[:4]]))
        return {
            "ready": True,
            "rows": patch_rows,
            "long_votes": lv,
            "short_votes": sv,
            "p_long_avg": p_long_avg,
            "curve_text": curve_text,
            "curve_col": curve_col,
            "dir_4": dir_4,
            "self_guard": patch_guards,
        }

    def _run_c4_path_filter(
        self,
        df_m1_eval: pd.DataFrame,
        fp: pd.DataFrame,
        atr_5m: float,
        cons_dir: int,
    ) -> Dict[str, Any]:
        """Strictly causal C4 Triple-Barrier + 1m Micro path-safety filter."""
        if (
            self.c4_pack is None
            or df_m1_eval is None
            or len(df_m1_eval) < SEQ_1M_LEN
            or fp is None
            or fp.empty
        ):
            return {
                "ready": False,
                "dir": 0,
                "p_tb_1m": 0.5,
                "p_tb_3m": 0.5,
                "p_tb_5m": 0.5,
                "p_tb_avg": 0.5,
                "agrees_consensus": False,
                "opposes_consensus": False,
                "badge": "⚪ C4 NINCS ADAT",
                "label": "N/A",
            }

        m1_o = df_m1_eval["open"].to_numpy(dtype=np.float64)
        m1_h = df_m1_eval["high"].to_numpy(dtype=np.float64)
        m1_l = df_m1_eval["low"].to_numpy(dtype=np.float64)
        m1_c = df_m1_eval["close"].to_numpy(dtype=np.float64)
        end_1 = np.array([len(m1_c) - 1], dtype=np.int64)
        atr_1 = np.array([atr_5m], dtype=np.float64)
        x_micro = build_1m_micro_features_nb(m1_o, m1_h, m1_l, m1_c, end_1, atr_1)
        x_5m = np.nan_to_num(
            fp[self.c4_pack["price_cols"]].iloc[-1:].to_numpy(dtype=np.float64),
            nan=0.0, posinf=10.0, neginf=-10.0,
        ).astype(np.float32)
        x_tab = np.column_stack([x_micro, x_5m]).astype(np.float32)

        models = self.c4_pack["models"]
        p1 = float(np.clip(models["+1m"].predict_proba(x_tab)[0, 1], 0.001, 0.999))
        p3 = float(np.clip(models["+3m"].predict_proba(x_tab)[0, 1], 0.001, 0.999))
        p5 = float(np.clip(models["+5m"].predict_proba(x_tab)[0, 1], 0.001, 0.999))
        p_avg = float(0.45 * p1 + 0.35 * p3 + 0.20 * p5)

        vol_damp = float(np.clip(atr_5m / 110.0, 0.68, 1.00))
        thr = min(
            float(self.c4_pack["val_confs_20"][0]) * 0.55,
            max(C4_TB_NOISE_FLOOR * vol_damp, 0.014 * vol_damp),
        )
        c4_dir = 1 if p_avg >= 0.5 + thr else (-1 if p_avg <= 0.5 - thr else 0)
        agrees = bool(cons_dir != 0 and c4_dir == cons_dir)
        opposes = bool(cons_dir != 0 and c4_dir == -cons_dir)

        if c4_dir == 1:
            lbl = "LONG út tiszta (cél előbb)"
        elif c4_dir == -1:
            lbl = "SHORT út tiszta (cél előbb)"
        else:
            lbl = "Kiegyenlített út (50/50)"

        if opposes:
            badge = "⚠️ C4 STOP-VESZÉLY"
        elif agrees or c4_dir != 0:
            badge = "✅ C4 TISZTA ÚT"
        else:
            badge = "⚪ C4 SEMLEGES"

        return {
            "ready": True,
            "dir": int(c4_dir),
            "p_tb_1m": round(p1, 4),
            "p_tb_3m": round(p3, 4),
            "p_tb_5m": round(p5, 4),
            "p_tb_avg": round(p_avg, 4),
            "agrees_consensus": agrees,
            "opposes_consensus": opposes,
            "badge": badge,
            "label": lbl,
        }

    def evaluate_snapshot(
        self,
        bars_5m_closed: pd.DataFrame,
        cur_5m_live: Optional[Dict[str, float]],
        bars_m1_closed: pd.DataFrame,
        cur_m1_live: Optional[Dict[str, float]],
        spread_usd: float = 5.0,
        bridge_hmm: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        df_m1_eval = _append_live_bar(bars_m1_closed, cur_m1_live, tail_n=3600)
        if len(df_m1_eval) >= 330:
            df_5m_eval = _build_rolling_5m_from_m1(df_m1_eval, max_5m_bars=720)
        else:
            df_5m_eval = _append_live_bar(bars_5m_closed, cur_5m_live, tail_n=720)
        if len(df_5m_eval) < 65:
            return {"ready": False, "latency_ms": 0.0}

        core = self._run_tcn_and_smc_core(df_5m_eval, df_m1_eval=df_m1_eval)
        closed_anc = self._compute_closed_anchor(bars_5m_closed, bars_m1_closed=bars_m1_closed)
        fp = core["fp"]
        hm = core["hm"]
        sf_last = core["sf_last"]
        zones_last = core["zones_last"]

        h_arr = df_5m_eval["high"].to_numpy(dtype=np.float64)
        l_arr = df_5m_eval["low"].to_numpy(dtype=np.float64)
        c_arr = df_5m_eval["close"].to_numpy(dtype=np.float64)
        cur_px = float(c_arr[-1])
        atr_5m = float(compute_atr14(h_arr, l_arr, c_arr)[-1])
        if not np.isfinite(atr_5m) or atr_5m <= 1e-6:
            atr_5m = 100.0
        er_20 = float(fp["er_20"].iloc[-1])
        if not np.isfinite(er_20):
            er_20 = 0.0

        # 1. HMM v2.1 (3-state vol_only_k3)
        p_shock_raw = float(hm[-1, 0])
        entropy = float(np.clip(hm[-1, 1], 0.0, 1.0)) if np.isfinite(hm[-1, 1]) else 0.0
        kl_val = float(max(0.0, hm[-1, 2])) if np.isfinite(hm[-1, 2]) else 0.0
        dq_speed = float(max(0.0, hm[-1, 3])) if np.isfinite(hm[-1, 3]) else 0.0
        p_calm, p_active, p_shock = _normalize_hmm3(hm[-1, 4], hm[-1, 5], p_shock_raw)
        is_shock = p_shock_raw > self.hmm_p90
        dom_idx = int(np.argmax([p_calm, p_active, p_shock]))
        hmm_state_name = ("NYUGODT", "ÉLÉNK", "SOKK")[dom_idx]

        # 2. TCN Multi-Horizon (+1..+10m + MFE5/10) with causal dual-speed (80m+6h) adaptive thresholds + curve coherence
        vol_damp = float(np.clip(atr_5m / 110.0, 0.68, 1.00))
        mfe5_atr = float(np.expm1(max(0.0, min(4.0, float(core["mfe_raw"][0])))))
        mfe10_atr = float(np.expm1(max(0.0, min(4.0, float(core["mfe_raw"][1])))))
        mfe5_pts = mfe5_atr * atr_5m
        mfe10_pts = mfe10_atr * atr_5m
        m1_ts_sg = df_m1_eval["ts"].to_numpy(dtype=np.int64) if (df_m1_eval is not None and not df_m1_eval.empty) else np.array([], dtype=np.int64)
        m1_c_sg = df_m1_eval["close"].to_numpy(dtype=np.float64) if (df_m1_eval is not None and not df_m1_eval.empty) else np.array([], dtype=np.float64)
        tcn_guards: Dict[str, Dict[str, Any]] = {}
        smc_guards: Dict[str, Dict[str, Any]] = {}
        t_ph = core.get("tcn_p_hist")
        t_hts = core.get("tcn_hist_ts")
        t_hpx = core.get("tcn_hist_close")
        for idx_g, h_g in enumerate(SELF_GUARD_HORIZONS):
            hk_g = f"+{h_g}m"
            if t_ph is not None and t_hts is not None and t_hpx is not None and len(m1_ts_sg) > 0:
                tcn_guards[hk_g] = compute_causal_rolling_hit_rate(
                    t_ph[:, idx_g], t_hts, t_hpx, m1_ts_sg, m1_c_sg,
                    horizon_min=h_g, window_n=SELF_GUARD_WINDOW,
                    min_resolved=SELF_GUARD_MIN_RESOLVED, min_hit_cut=SELF_GUARD_MIN_HIT,
                )
            else:
                tcn_guards[hk_g] = {"ready": False, "blocked": False, "hit_rate": 0.5, "n_resolved": 0}
            s_ph_map = core.get("smc_p_hist") or {}
            if hk_g in s_ph_map and len(m1_ts_sg) > 0:
                smc_guards[hk_g] = compute_causal_rolling_hit_rate(
                    s_ph_map[hk_g], core["smc_hist_ts"], core["smc_hist_close"], m1_ts_sg, m1_c_sg,
                    horizon_min=h_g, window_n=SELF_GUARD_WINDOW,
                    min_resolved=SELF_GUARD_MIN_RESOLVED, min_hit_cut=SELF_GUARD_MIN_HIT,
                )
            else:
                smc_guards[hk_g] = {"ready": False, "blocked": False, "hit_rate": 0.5, "n_resolved": 0}

        tcn_rows: List[Dict[str, Any]] = []
        guarded_tcn_idx = set()
        for idx, h_min in enumerate(HORIZONS_ALL):
            pl = float(np.clip(core["p_tcn"][idx], 0.001, 0.999))
            ps = 1.0 - pl
            val_thr20 = float(self.tcn_pack["val_confs_20"][idx])
            val_thr10 = float(self.tcn_pack["val_confs_10"][idx])
            floor_i = float(TCN_NOISE_FLOORS[idx]) * vol_damp
            eff_thr10 = min(val_thr10, max(floor_i * 2.0, float(core["tcn_q82"][idx])))
            eff_thr20 = min(val_thr20, max(floor_i * 1.35, float(core["tcn_q65"][idx]) * vol_damp))
            eff_thr_scalp = min(val_thr20 * 0.62, max(floor_i, float(core["tcn_q48"][idx]) * vol_damp))
            sig, tier = _classify_horizon_prob_adaptive(pl, eff_thr_scalp, eff_thr20, eff_thr10)
            g_info = tcn_guards.get(f"+{h_min}m")
            if g_info and g_info["blocked"]:
                sig, tier = "HOLD", f"ŐR:{int(round(g_info['hit_rate'] * 100))}%"
                guarded_tcn_idx.add(idx)
            tcn_rows.append({
                "horizon": f"+{h_min}m",
                "label": f"+{h_min} perc" + ("⭐" if h_min in (3, 5) else ""),
                "signal": sig,
                "tier": tier,
                "p_long": pl,
                "p_short": ps,
                "thr_scalp": round(eff_thr_scalp, 4),
                "thr20": round(eff_thr20, 4),
                "thr10": round(eff_thr10, 4),
                "tag": tier,
            })
        t_lean_l = sum(1 for i, r in enumerate(tcn_rows) if i not in guarded_tcn_idx and (r["p_long"] - 0.5) >= 0.80 * TCN_NOISE_FLOORS[i] * vol_damp)
        t_lean_s = sum(1 for i, r in enumerate(tcn_rows) if i not in guarded_tcn_idx and (0.5 - r["p_long"]) >= 0.80 * TCN_NOISE_FLOORS[i] * vol_damp)
        if t_lean_l >= 4 and t_lean_s == 0:
            for i, r in enumerate(tcn_rows):
                if i not in guarded_tcn_idx and r["signal"] == "HOLD" and (r["p_long"] - 0.5) >= 0.80 * TCN_NOISE_FLOORS[i] * vol_damp:
                    r["signal"], r["tier"], r["tag"] = "LONG", "SKALP", "SKALP"
        elif t_lean_s >= 4 and t_lean_l == 0:
            for i, r in enumerate(tcn_rows):
                if i not in guarded_tcn_idx and r["signal"] == "HOLD" and (0.5 - r["p_long"]) >= 0.80 * TCN_NOISE_FLOORS[i] * vol_damp:
                    r["signal"], r["tier"], r["tag"] = "SHORT", "SKALP", "SKALP"
        tcn_long_votes = sum(1 for r in tcn_rows if "LONG" in r["signal"])
        tcn_short_votes = sum(1 for r in tcn_rows if "SHORT" in r["signal"])
        curve_text, curve_col = _summarize_tcn_curve(tcn_rows)
        tcn_p_long_avg = float(np.mean([r["p_long"] for r in tcn_rows[:4]]))

        # 3. Fast Causal 1m Micro-SMC + 5m/15m/1h Structure + Adaptive SMC (+1..+5m)
        m1_smc = _compute_m1_micro_smc(df_m1_eval)

        def _sf(k: str) -> float:
            v = float(sf_last.get(k, 0.0))
            return v if np.isfinite(v) else 0.0

        pdh_dist = _sf("lvl_dist_pdh_atr")
        pdl_dist = _sf("lvl_dist_pdl_atr")
        asia_h_dist = _sf("lvl_dist_asia_h_atr")
        asia_l_dist = _sf("lvl_dist_asia_l_atr")
        if m1_smc["ready"]:
            b0 = 0.65 * _sf("s5k3_smc_bias") + 0.35 * float(m1_smc["bias"])
            bos0 = 0.65 * _sf("s5k3_bos_dir") + 0.35 * float(m1_smc["bos"])
            ch0 = 0.65 * _sf("s5k3_choch_dir") + 0.35 * float(m1_smc["choch"])
            st_row0 = _structure_row_from_vals("1m/5m Str.", b0, bos0, ch0)
        else:
            st_row0 = _structure_row_from_vals("1m/5m Str.", _sf("s5k3_smc_bias"), _sf("s5k3_bos_dir"), _sf("s5k3_choch_dir"))
        struct_rows = [
            st_row0,
            _structure_row_from_vals("15m Trend", _sf("m15_smc_bias"), _sf("m15_bos_dir"), _sf("m15_choch_dir"), " (15p)"),
            _structure_row_from_vals("1h + Napi", _sf("l1h_smc_bias"), _sf("l1h_bos_dir"), _sf("l1h_choch_dir")),
        ]
        st0_sig = str(st_row0["signal"])

        smc_rows: List[Dict[str, Any]] = []
        guarded_smc_idx = set()
        m1_nudge = float(m1_smc["nudge"]) if m1_smc["ready"] else 0.0
        smc_floor = SMC_NOISE_FLOOR * vol_damp
        for j, (h_min, hk) in enumerate(zip(SMC_HORIZON_MINS, SMC_HORIZONS)):
            pl_base = float(core["p_smc"][hk])
            pl = float(np.clip(pl_base + M1_NUDGE_WEIGHTS[j] * m1_nudge, 0.001, 0.999))
            ps = 1.0 - pl
            val_thr20 = float(self.smc_pack["thr20_lgb"][hk])
            eff_thr10 = min(val_thr20 * 1.35, max(smc_floor * 2.0, float(core["smc_q82"][hk])))
            eff_thr20 = min(val_thr20, max(smc_floor * 1.35, float(core["smc_q65"][hk])))
            eff_thr_scalp = min(val_thr20 * 0.62, max(smc_floor, float(core["smc_q48"][hk])))
            sig, tier = _classify_horizon_prob_adaptive(pl, eff_thr_scalp, eff_thr20, eff_thr10)
            g_info = smc_guards.get(hk)
            if g_info and g_info["blocked"]:
                sig, tier = "HOLD", f"ŐR:{int(round(g_info['hit_rate'] * 100))}%"
                guarded_smc_idx.add(j)
            smc_rows.append({
                "horizon": hk,
                "label": f"SMC +{h_min}p" + ("⭐" if h_min in (3, 5) else ""),
                "signal": sig,
                "tier": tier,
                "p_long": pl,
                "p_short": ps,
                "thr_scalp": round(eff_thr_scalp, 4),
                "thr20": round(eff_thr20, 4),
                "thr10": round(eff_thr10, 4),
                "tag": tier,
            })
        s_coh = 0.80 * smc_floor
        s_lean_l = sum(1 for j, r in enumerate(smc_rows) if j not in guarded_smc_idx and (r["p_long"] - 0.5) >= s_coh)
        s_lean_s = sum(1 for j, r in enumerate(smc_rows) if j not in guarded_smc_idx and (0.5 - r["p_long"]) >= s_coh)
        if (s_lean_l >= 3 and s_lean_s == 0) or (s_lean_l >= 2 and s_lean_s == 0 and st0_sig == "LONG"):
            for j, r in enumerate(smc_rows):
                if j not in guarded_smc_idx and r["signal"] == "HOLD" and (r["p_long"] - 0.5) >= s_coh:
                    r["signal"], r["tier"], r["tag"] = "LONG", "SKALP", "SKALP"
        elif (s_lean_s >= 3 and s_lean_l == 0) or (s_lean_s >= 2 and s_lean_l == 0 and st0_sig == "SHORT"):
            for j, r in enumerate(smc_rows):
                if j not in guarded_smc_idx and r["signal"] == "HOLD" and (0.5 - r["p_long"]) >= s_coh:
                    r["signal"], r["tier"], r["tag"] = "SHORT", "SKALP", "SKALP"
        smc_long_votes = sum(1 for r in smc_rows if "LONG" in r["signal"])
        smc_short_votes = sum(1 for r in smc_rows if "SHORT" in r["signal"])
        smc_p_long_avg = float(np.mean([r["p_long"] for r in smc_rows]))

        bull_bot, bull_top, bear_bot, bear_top = [float(x) if np.isfinite(x) else float("nan") for x in zones_last]
        bull_tf = "5m"
        bull_dist_atr = _sf("s5k3_dist_bull_zone_atr")
        bull_touches = int(round(_sf("s5k3_bull_zone_touches")))
        in_bull = _sf("s5k3_in_bull_zone") > 0.5
        if (not (np.isfinite(bull_bot) and np.isfinite(bull_top))) and m1_smc["ready"] and np.isfinite(m1_smc["bull_bot"]) and np.isfinite(m1_smc["bull_top"]):
            bull_bot = float(m1_smc["bull_bot"])
            bull_top = float(m1_smc["bull_top"])
            bull_dist_atr = float(m1_smc["dist_bull_atr"])
            bull_touches = int(m1_smc["bull_touches"])
            in_bull = float(m1_smc["in_bull"]) > 0.5
            bull_tf = "1m"

        bear_tf = "5m"
        bear_dist_atr = _sf("s5k3_dist_bear_zone_atr")
        bear_touches = int(round(_sf("s5k3_bear_zone_touches")))
        in_bear = _sf("s5k3_in_bear_zone") > 0.5
        if (not (np.isfinite(bear_bot) and np.isfinite(bear_top))) and m1_smc["ready"] and np.isfinite(m1_smc["bear_bot"]) and np.isfinite(m1_smc["bear_top"]):
            bear_bot = float(m1_smc["bear_bot"])
            bear_top = float(m1_smc["bear_top"])
            bear_dist_atr = float(m1_smc["dist_bear_atr"])
            bear_touches = int(m1_smc["bear_touches"])
            in_bear = float(m1_smc["in_bear"]) > 0.5
            bear_tf = "1m"

        bull_dist_pts = (cur_px - bull_top) if np.isfinite(bull_top) else float("nan")
        bear_dist_pts = (bear_bot - cur_px) if np.isfinite(bear_bot) else float("nan")
        zones_info = {
            "bull_bot": bull_bot,
            "bull_top": bull_top,
            "bull_tf": bull_tf,
            "bull_dist_pts": bull_dist_pts,
            "bull_dist_atr": bull_dist_atr,
            "bull_touches": bull_touches,
            "in_bull": in_bull,
            "bear_bot": bear_bot,
            "bear_top": bear_top,
            "bear_tf": bear_tf,
            "bear_dist_pts": bear_dist_pts,
            "bear_dist_atr": bear_dist_atr,
            "bear_touches": bear_touches,
            "in_bear": in_bear,
            "pdh_dist_atr": pdh_dist,
            "pdl_dist_atr": pdl_dist,
            "asia_h_dist_atr": asia_h_dist,
            "asia_l_dist_atr": asia_l_dist,
            "wick_rej_bull": (_sf("s5k3_zone_touch_rej_bull") > 0.0) or (m1_smc["ready"] and float(m1_smc["wick_bull"]) > 0.0),
            "wick_rej_bear": (_sf("s5k3_zone_touch_rej_bear") > 0.0) or (m1_smc["ready"] and float(m1_smc["wick_bear"]) > 0.0),
            "sweep_rec_bull": (_sf("s5k3_sweep_reclaim_bull") > 0.0) or (_sf("lvl_sweep_rej_pdl") > 0.0) or (_sf("lvl_sweep_rej_asia_l") > 0.0) or (m1_smc["ready"] and float(m1_smc["sweep_bull"]) > 0.0),
            "sweep_rec_bear": (_sf("s5k3_sweep_reclaim_bear") > 0.0) or (_sf("lvl_sweep_rej_pdh") > 0.0) or (_sf("lvl_sweep_rej_asia_h") > 0.0) or (m1_smc["ready"] and float(m1_smc["sweep_bear"]) > 0.0),
        }

        # 4. Fast Multi-TF Reaction Compasses (1m, 2m, 3m, 5m)
        df_m1_compass = df_m1_eval.tail(600).reset_index(drop=True)
        b2 = _aggregate_m1_df_to_tf(df_m1_compass, 120, max_bars=300)
        b3 = _aggregate_m1_df_to_tf(df_m1_compass, 180, max_bars=300)
        c1 = _fast_tf_bias(df_m1_compass.tail(120))
        c2 = _fast_tf_bias(b2)
        c3 = _fast_tf_bias(b3)
        c5_d = int(closed_anc["dir"])
        c5_row = {
            "name": "5m Horgony⭐",
            "signal": "LONG" if c5_d == 1 else ("SHORT" if c5_d == -1 else "HOLD"),
            "dir": c5_d,
            "p_long": float(closed_anc["p_tcn_1m"]),
            "p_short": 1.0 - float(closed_anc["p_tcn_1m"]),
            "er": er_20,
            "label": closed_anc["lbl"],
            "tag": f"Zárt:{closed_anc['lbl']}",
        }
        compass_rows = [
            _compass_row_from_bias("1m Mikro", c1),
            _compass_row_from_bias("2m Gyors", c2),
            _compass_row_from_bias("3m Swing⭐", c3),
            c5_row,
        ]

        # 5. Consensus (ACADEMY-03 + 3-way Super-Consensus with Patch-iTransformer) & C4 Path-Safety
        t_dir_4 = 1 if (tcn_long_votes > tcn_short_votes and tcn_long_votes >= 2) else (
            -1 if (tcn_short_votes > tcn_long_votes and tcn_short_votes >= 2) else 0
        )
        s_dir_4 = 1 if (smc_long_votes > smc_short_votes and smc_long_votes >= 2) else (
            -1 if (smc_short_votes > smc_long_votes and smc_short_votes >= 2) else 0
        )
        t1_d = 1 if "LONG" in tcn_rows[0]["signal"] else (-1 if "SHORT" in tcn_rows[0]["signal"] else 0)
        s1_d = 1 if "LONG" in smc_rows[0]["signal"] else (-1 if "SHORT" in smc_rows[0]["signal"] else 0)
        if t_dir_4 != 0 and t_dir_4 == s_dir_4:
            cons_code = "AGREE_BUY" if t_dir_4 == 1 else "AGREE_SELL"
        elif t_dir_4 != 0 and s_dir_4 != 0 and t_dir_4 != s_dir_4:
            cons_code = "CONFLICT_VETO"
        elif t1_d != 0 and t1_d == s1_d:
            cons_code = "AGREE_BUY" if t1_d == 1 else "AGREE_SELL"
        elif t_dir_4 != 0 or s_dir_4 != 0:
            cons_code = "PARTIAL"
        else:
            cons_code = "NEUTRAL"

        patch_res = self._run_patch_itransformer(df_m1_eval, atr_5m)
        p1_d = 1 if (patch_res["ready"] and "LONG" in patch_res["rows"][0]["signal"]) else (
            -1 if (patch_res["ready"] and "SHORT" in patch_res["rows"][0]["signal"]) else 0
        )
        cons3 = compute_3way_consensus(t_dir_4, s_dir_4, int(patch_res["dir_4"]), t1_d, s1_d, p1_d)
        c4_res = self._run_c4_path_filter(df_m1_eval, fp, atr_5m, int(cons3["dir"]))

        p_guards = patch_res.get("self_guard") or {}
        def _fmt_sg(lbl: str, g: Optional[Dict[str, Any]]) -> str:
            if not g or not g.get("ready"):
                return f"{lbl} —"
            pct = int(round(float(g.get("hit_rate", 0.5)) * 100))
            return f"{lbl} {pct}%{'⚠️VÉDVE' if g.get('blocked') else '✅'}"
        sg_summary_1m = (
            f"🛡️ +1p Őrszem: {_fmt_sg('LGBM', tcn_guards.get('+1m'))} | "
            f"{_fmt_sg('SMC', smc_guards.get('+1m'))} | "
            f"{_fmt_sg('Patch', p_guards.get('+1m'))}"
        )
        sg_summary_2m = (
            f"+2p: {_fmt_sg('LGBM', tcn_guards.get('+2m'))} | "
            f"{_fmt_sg('SMC', smc_guards.get('+2m'))} | "
            f"{_fmt_sg('Patch', p_guards.get('+2m'))}"
        )
        self_guard_out = {
            "window_n": SELF_GUARD_WINDOW,
            "min_hit": SELF_GUARD_MIN_HIT,
            "tcn": tcn_guards,
            "smc": smc_guards,
            "patch": p_guards,
            "summary": f"{sg_summary_1m}  ·  {sg_summary_2m}",
        }

        cg = evaluate_chop_gate(er_20, mfe5_atr, self.q_mfe_run, is_shock, float(spread_usd))
        tremor = compute_tremor_doji_snapshot(
            df_5m_eval,
            bars_5m_closed,
            df_m1_compass,
            atr_5m,
            bridge_hmm=bridge_hmm,
        )
        pb_pts = compute_pullback_pts(atr_5m)
        levels = {
            "mid": cur_px,
            "pb_pts": pb_pts,
            "pb_buy_px": cur_px - pb_pts,
            "pb_sell_px": cur_px + pb_pts,
            "pat_a_pts": PAT_A_TRIG_PTS,
            "pat_a_sec": PAT_A_MAX_SEC,
            "pat_b_dip_pts": PAT_B_DIP_PTS,
            "pat_b_sec": PAT_B_REC_MAX_SEC,
            "pat_c_pts": PAT_C_CUT_PTS,
            "pat_c_sec": PAT_C_CUT_SEC,
            "rear_guard_pts": HARD_REAR_GUARD_PTS,
        }

        lat_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ready": True,
            "latency_ms": round(lat_ms, 1),
            "price": cur_px,
            "spread_usd": float(spread_usd),
            "atr_5m": round(atr_5m, 2),
            "er_20": round(er_20, 4),
            "q_mfe_run": round(self.q_mfe_run, 3),
            "hmm": {
                "p_calm": p_calm,
                "p_active": p_active,
                "p_shock": p_shock,
                "p_shock_raw": p_shock_raw,
                "hmm_p90": self.hmm_p90,
                "is_shock": is_shock,
                "entropy": entropy,
                "kl": kl_val,
                "dq_speed": dq_speed,
                "state_name": hmm_state_name,
            },
            "mfe": {
                "mfe5_atr": mfe5_atr,
                "mfe10_atr": mfe10_atr,
                "mfe5_pts": mfe5_pts,
                "mfe10_pts": mfe10_pts,
                "mfe5_001_usd": mfe5_pts * LOT_SIZE,
                "mfe10_001_usd": mfe10_pts * LOT_SIZE,
            },
            "tcn": {
                "model_engine": "lgbm_pro_v1",
                "ts_short_p": round(float(core.get("p_ts_short", 0.5)), 4),
                "ts_med_p": round(float(core.get("p_ts_med", 0.5)), 4),
                "rows": tcn_rows,
                "long_votes": tcn_long_votes,
                "short_votes": tcn_short_votes,
                "p_long_avg": tcn_p_long_avg,
                "curve_text": curve_text,
                "curve_col": curve_col,
                "dir_4": t_dir_4,
            },
            "smc": {
                "rows": smc_rows,
                "struct_rows": struct_rows,
                "zones": zones_info,
                "long_votes": smc_long_votes,
                "short_votes": smc_short_votes,
                "p_long_avg": smc_p_long_avg,
                "dir_4": s_dir_4,
            },
            "compass": compass_rows,
            "closed_anchor": closed_anc,
            "consensus": cons_code,
            "patch_itf": patch_res,
            "consensus_3way": cons3,
            "c4_path": c4_res,
            "self_guard": self_guard_out,
            "chop_gate": {
                "chop_blocked": cg.chop_blocked,
                "ab_allowed": cg.ab_allowed,
                "reasons": list(cg.reasons),
                "banner": cg.banner,
            },
            "tremor": tremor,
            "levels": levels,
        }


# ---------------------------------------------------------------------------
# Reusable PyQt5 Widgets (Horizontal Bars matching Legacy Radar)
# ---------------------------------------------------------------------------
class DualBarRow(QWidget):
    """Vízszintes kétsávos (Zöld Long + Piros Short) valószínűségi sáv."""

    def __init__(self, label: str, role_desc: str, parent=None, compact: bool = False):
        super().__init__(parent)
        self._compact = bool(compact)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)

        self.lbl_name = QLabel(f"<b>{label}</b>")
        self.lbl_name.setFixedWidth(74 if not compact else 68)
        self.lbl_name.setStyleSheet("color: #3daee9; font-size: 10px; font-weight: bold;")
        self.lbl_name.setToolTip(role_desc)

        self.lbl_badge = QLabel("HOLD")
        self.lbl_badge.setFixedWidth(48 if not compact else 42)
        self.lbl_badge.setFixedHeight(19)
        self.lbl_badge.setAlignment(Qt.AlignCenter)
        self.lbl_badge.setStyleSheet(
            "background-color: #26292c; color: #9e9e9e; border: 1px solid #4d545b; "
            "border-radius: 3px; font-weight: bold; font-size: 9px;"
        )

        self.bar_long = QProgressBar()
        self.bar_long.setFixedHeight(19)
        self.bar_long.setRange(0, 100)
        self.bar_long.setMinimumWidth(42)

        self.bar_short = QProgressBar()
        self.bar_short.setFixedHeight(19)
        self.bar_short.setRange(0, 100)
        self.bar_short.setMinimumWidth(42)

        self.lbl_delta = QLabel("Δ 0%")
        self.lbl_delta.setFixedWidth(42)
        self.lbl_delta.setAlignment(Qt.AlignCenter)
        self.lbl_delta.setStyleSheet("color: #eff0f1; font-size: 9px; font-family: monospace;")

        self.lbl_extra = QLabel("—")
        self.lbl_extra.setFixedWidth(62 if not compact else 54)
        self.lbl_extra.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.lbl_extra.setStyleSheet("color: #a0a6ac; font-size: 9px; font-family: monospace;")

        layout.addWidget(self.lbl_name)
        layout.addWidget(self.lbl_badge)
        layout.addWidget(self.bar_long, stretch=1)
        layout.addWidget(self.bar_short, stretch=1)
        layout.addWidget(self.lbl_delta)
        layout.addWidget(self.lbl_extra)
        self.update_values("HOLD", 0.50, 0.50, "—")

    def update_values(self, signal: str, p_long: float, p_short: float, extra_str: str = ""):
        pl_f = float(np.clip(p_long, 0.0, 1.0))
        ps_f = float(np.clip(p_short, 0.0, 1.0))
        pl_pct = int(round(pl_f * 100))
        ps_pct = int(round(ps_f * 100))
        delta_f = (pl_f - ps_f) * 100.0
        delta_pct = pl_pct - ps_pct
        is_long_sig = "LONG" in signal
        is_short_sig = "SHORT" in signal

        self.bar_long.setValue(pl_pct)
        self.bar_short.setValue(ps_pct)

        if is_long_sig:
            l_qss = (
                "QProgressBar { background-color: #102418; border: 1.5px solid #4ade80; border-radius: 3px; "
                "text-align: center; color: #f0fdf4; font-size: 9px; font-weight: bold; } "
                "QProgressBar::chunk { background-color: #2ebd6b; border-radius: 2px; }"
            )
            self.bar_long.setFormat(f"L:{pl_pct}%*")
        elif is_short_sig:
            l_qss = (
                "QProgressBar { background-color: #121416; border: 1px solid #202b24; border-radius: 3px; "
                "text-align: center; color: #5c6670; font-size: 9px; } "
                "QProgressBar::chunk { background-color: #17261c; border-radius: 2px; }"
            )
            self.bar_long.setFormat(f"L:{pl_pct}%")
        elif delta_pct >= 3:
            l_qss = (
                "QProgressBar { background-color: #101c14; border: 1px solid #2a613b; border-radius: 3px; "
                "text-align: center; color: #b7dfc5; font-size: 9px; font-weight: bold; } "
                "QProgressBar::chunk { background-color: #2a613b; border-radius: 2px; }"
            )
            self.bar_long.setFormat(f"L:{pl_pct}%")
        else:
            l_qss = (
                "QProgressBar { background-color: #131517; border: 1px solid #2d3830; border-radius: 3px; "
                "text-align: center; color: #78909c; font-size: 9px; } "
                "QProgressBar::chunk { background-color: #233d28; border-radius: 2px; }"
            )
            self.bar_long.setFormat(f"L:{pl_pct}%")

        if is_short_sig:
            s_qss = (
                "QProgressBar { background-color: #2a1215; border: 1.5px solid #f87171; border-radius: 3px; "
                "text-align: center; color: #fef2f2; font-size: 9px; font-weight: bold; } "
                "QProgressBar::chunk { background-color: #d63c3c; border-radius: 2px; }"
            )
            self.bar_short.setFormat(f"S:{ps_pct}%*")
        elif is_long_sig:
            s_qss = (
                "QProgressBar { background-color: #121416; border: 1px solid #2b2224; border-radius: 3px; "
                "text-align: center; color: #5c6670; font-size: 9px; } "
                "QProgressBar::chunk { background-color: #29181a; border-radius: 2px; }"
            )
            self.bar_short.setFormat(f"S:{ps_pct}%")
        elif delta_pct <= -3:
            s_qss = (
                "QProgressBar { background-color: #1f1214; border: 1px solid #8c3030; border-radius: 3px; "
                "text-align: center; color: #f3c4c4; font-size: 9px; font-weight: bold; } "
                "QProgressBar::chunk { background-color: #8c3030; border-radius: 2px; }"
            )
            self.bar_short.setFormat(f"S:{ps_pct}%")
        else:
            s_qss = (
                "QProgressBar { background-color: #131517; border: 1px solid #38282a; border-radius: 3px; "
                "text-align: center; color: #78909c; font-size: 9px; } "
                "QProgressBar::chunk { background-color: #402024; border-radius: 2px; }"
            )
            self.bar_short.setFormat(f"S:{ps_pct}%")

        if getattr(self, "_last_l_qss", None) != l_qss:
            self.bar_long.setStyleSheet(l_qss)
            self._last_l_qss = l_qss
        if getattr(self, "_last_s_qss", None) != s_qss:
            self.bar_short.setStyleSheet(s_qss)
            self._last_s_qss = s_qss

        d_txt = f"Δ{delta_f:+.1f}%" if abs(delta_f) < 9.5 else f"Δ{delta_f:+.0f}%"
        self.lbl_badge.setText(signal)
        if is_long_sig:
            b_qss = (
                "background-color: #14281b; color: #86efac; border: 1.5px solid #4ade80; "
                "border-radius: 3px; font-weight: bold; font-size: 9px;"
            )
            self.lbl_delta.setText(f"<b style='color:#4ade80;'>{d_txt}</b>")
        elif is_short_sig:
            b_qss = (
                "background-color: #2c1619; color: #fca5a5; border: 1.5px solid #f87171; "
                "border-radius: 3px; font-weight: bold; font-size: 9px;"
            )
            self.lbl_delta.setText(f"<b style='color:#f87171;'>{d_txt}</b>")
        else:
            b_qss = (
                "background-color: #26292c; color: #9e9e9e; border: 1px solid #4d545b; "
                "border-radius: 3px; font-weight: bold; font-size: 9px;"
            )
            d_col = "#81c784" if delta_f >= 2.5 else ("#e57373" if delta_f <= -2.5 else "#7f8c8d")
            self.lbl_delta.setText(f"<span style='color:{d_col};'>{d_txt}</span>")

        if getattr(self, "_last_b_qss", None) != b_qss:
            self.lbl_badge.setStyleSheet(b_qss)
            self._last_b_qss = b_qss
        self.lbl_extra.setText(extra_str)


class HMM3PosteriorBar(QWidget):
    """3-állapotú HMM v2.1 vízszintes eloszlás sáv: NYUGODT | ÉLÉNK | SOKK."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(32)
        self._probs: Tuple[float, float, float] = (0.34, 0.33, 0.33)
        self._dom_idx: int = 0

    def set_data(self, p_calm: float, p_active: float, p_shock: float):
        norm = _normalize_hmm3(p_calm, p_active, p_shock)
        self._probs = norm
        self._dom_idx = int(np.argmax(norm))
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w = max(10, self.width() - 2)
        h = max(12, self.height() - 2)
        x = 1.0
        specs = [
            ("NYUGODT", self._probs[0], "#2d7a46", "#86efac"),
            ("ÉLÉNK", self._probs[1], "#206a82", "#7dd3fc"),
            ("SOKK", self._probs[2], "#9b2c2c", "#fecaca"),
        ]
        for idx, (lbl, p, bg_hex, fg_hex) in enumerate(specs):
            seg_w = (w - x + 1.0) if idx == 2 else max(0.0, w * p)
            if seg_w <= 1.0:
                continue
            rect = QRectF(x, 1.0, seg_w, h)
            painter.fillRect(rect, QColor(bg_hex))
            if idx == self._dom_idx:
                painter.setPen(QColor("#ffffff"))
                painter.drawRect(rect.adjusted(0.5, 0.5, -0.5, -0.5))
            else:
                painter.setPen(QColor("#1a1c1e"))
                painter.drawRect(rect)
            if seg_w >= 48:
                painter.setPen(QColor(fg_hex))
                f = QFont("Noto Sans", 9, QFont.Bold if idx == self._dom_idx else QFont.Normal)
                painter.setFont(f)
                painter.drawText(rect, Qt.AlignCenter, f"{lbl} {int(round(p * 100))}%")
            elif seg_w >= 26:
                painter.setPen(QColor(fg_hex))
                painter.setFont(QFont("Noto Sans", 8, QFont.Bold))
                painter.drawText(rect, Qt.AlignCenter, f"{int(round(p * 100))}%")
            x += seg_w
        painter.end()


class OrderBookLadderRow(QWidget):
    """Mély-L2 Orderbook vízszintes sávsor (Binance + Bybit + OKX)."""

    def __init__(self, is_ask: bool = True, parent=None):
        super().__init__(parent)
        self._is_ask = bool(is_ask)
        self.setFixedHeight(19)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(2, 0, 2, 0)
        lay.setSpacing(4)

        self.lbl_band = QLabel("+0..25")
        self.lbl_band.setFixedWidth(114)
        self.lbl_band.setStyleSheet(
            f"color: {'#fca5a5' if self._is_ask else '#86efac'}; "
            "font-size: 9px; font-family: monospace; font-weight: bold;"
        )

        self.bar_vol = QProgressBar()
        self.bar_vol.setFixedHeight(15)
        self.bar_vol.setRange(0, 100)
        self.bar_vol.setTextVisible(True)
        self.bar_vol.setFormat("")
        if self._is_ask:
            self.bar_vol.setStyleSheet(
                "QProgressBar { background-color: #181113; border: 1px solid #4c1d24; border-radius: 2px; "
                "text-align: center; color: #fee2e2; font-size: 9px; font-weight: bold; } "
                "QProgressBar::chunk { background-color: #b84040; border-radius: 1px; }"
            )
        else:
            self.bar_vol.setStyleSheet(
                "QProgressBar { background-color: #101914; border: 1px solid #1e4d2b; border-radius: 2px; "
                "text-align: center; color: #dcfce7; font-size: 9px; font-weight: bold; } "
                "QProgressBar::chunk { background-color: #2f855a; border-radius: 1px; }"
            )

        self.lbl_vol = QLabel("0B · $0.0M")
        self.lbl_vol.setFixedWidth(90)
        self.lbl_vol.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.lbl_vol.setStyleSheet(
            f"color: {'#f87171' if self._is_ask else '#4ade80'}; "
            "font-size: 9px; font-family: monospace; font-weight: bold;"
        )

        lay.addWidget(self.lbl_band)
        lay.addWidget(self.bar_vol, stretch=1)
        lay.addWidget(self.lbl_vol)

    def set_data(self, band_lbl: str, px_lo: int, px_hi: int, btc: float, usd_m: float, pct: int, is_wall: bool = False):
        if px_lo > 0 and px_hi > 0:
            self.lbl_band.setText(f"{band_lbl:9s} {px_lo}-{px_hi}")
        else:
            self.lbl_band.setText(band_lbl)
        self.bar_vol.setValue(max(2, min(100, int(pct))) if btc > 0 else 0)
        self.bar_vol.setFormat((f"★{int(pct)}%" if is_wall else f"{int(pct)}%") if pct >= 15 else "")
        self.lbl_vol.setText(f"{btc:4.0f}B · ${usd_m:.1f}M")


# ---------------------------------------------------------------------------
# Plain-Hungarian Guide Tabs
# ---------------------------------------------------------------------------
HMM_GUIDE_HTML = """
<h3 style='color:#00E5FF;'>HMM v2.1 — Piaci időjárás (3 állapot)</h3>
<p>A régi 6 állapotú modell helyett az új, vakteszten igazolt <b>3-állapotú előre-néző HMM v2.1</b> csak a piac valódi nyugalmát/viharosságát méri:</p>
<ul>
<li><b style='color:#86efac;'>NYUGODT:</b> kicsi ingadozás, könnyebb kiszámíthatóság.</li>
<li><b style='color:#7dd3fc;'>ÉLÉNK:</b> egészséges mozgás — itt érhetők el a nagyobb szakaszok.</li>
<li><b style='color:#fca5a5;'>SOKK:</b> hírugrás vagy rángatás — új belépés és ráépítés veszélyes!</li>
</ul>
<p><b>A 6 kis vízszintes sáv (gördülő 5 perces ablakokon, ugráló bébigyertya nélkül):</b></p>
<ul>
<li><b>Sokk:</b> hirtelen vihar / hírugrás veszély (alacsony = zöld, nyugodt ✅).</li>
<li><b>Tremor / Doji (ÚJ piros riasztó sáv):</b> azonnal vörösbe ugrik, ha egyetlen 5 perces gyertya hatalmas kanócokkal alul-felül közepén pici testtel zár (forduló / stop-vadászat!), vagy ha az 1 perces rángatás / bridge anomália megugrik.</li>
<li><b>Zaj vs Tisztaság (ER20):</b> 28% felett tiszta trend (zöld ✅); alatta csak csapkodás / zaj (narancs ⚠ → A/B tiltva).</li>
<li><b>5p / 10p Mozgástér:</b> várható elmozdulás dollárban — kicsinél gyors skalp, nagynál csúszó védelemmel futhat ✅.</li>
<li><b>Bizonytalanság (Entrópia):</b> mennyire tanácstalan a modell (alacsony = zöld ✅, magas = piros ⚠).</li>
<li><b>Váltás (dq):</b> rezsim-váltás sebessége (Stabil / Épül / Ugrás!).</li>
</ul>
"""

TCN_GUIDE_HTML = """
<h3 style='color:#00E5FF;'>LGBM-PRO Időablakok (+1 → +10 perc · 1m)</h3>
<p>A régi TCN helyét az <b>LGBM-PRO</b> döntési-fa motor vette át, amely a <b>167,2M valós IC Markets tick vizsgán</b> a kauzális SMC-vel és a visszahúzásos (limit) belépéssel bizonyított:</p>
<ul>
<li><b>60 megtartott skálafüggetlen mutató:</b> nincsenek nyers dollárárak, így $16k-tól $120k-ig ugyanazt a fizikát méri.</li>
<li><b>Platt-kalibrált valószínűségek:</b> sima, megbízható zöld (LONG) és piros (SHORT) sávok + Trend-Scanning (TS Rövid / Közép) visszajelzés.</li>
<li><b>Visszahúzásos belépés:</b> a vakteszten a piacra ugrás helyett a visszahúzásos belépés és az MFE lendület-szűrő hozta a stabil pluszt (<b>PF 1,14</b> 7,5 hónapon, <b>PF 1,84</b> vak novemberen).</li>
</ul>
"""

SMC_GUIDE_HTML = """
<h3 style='color:#FFD600;'>Kauzális SMC (+1 → +5 perc) & Aktív zónák</h3>
<p>A régi SMC visszafelé lesett a jövőbe. Az új <b>100% kauzális SMC</b> csak a már lezárt gyertyákat és valódi szinteket használja (a túl nagy &gt;6×ATR „mega-dobozok” ki vannak zárva):</p>
<ul>
<li><b>SMC +1p..+5p sávok:</b> megtanult valószínűségek arra, hogy a következő 1–5 percben merre fordul a zónákból az ár.</li>
<li><b>5m / 15m / 1h struktúra:</b> lezárt gyertyák alapján BOS (trend folytatás) és CHoCH (irányváltás gyanú).</li>
<li><b>Kanóc-elutasítás & Söprés+Visszafoglalás:</b> friss reakció a támasz/ellenállás vagy PDH/PDL/Ázsia szinteknél.</li>
<li><b>Legerősebb jel:</b> amikor a <b>TCN és az SMC ugyanabba az irányba mutat</b>!</li>
</ul>
"""

PATCH_GUIDE_HTML = """
<h3 style='color:#c084fc;'>Patch-iTransformer (+1 → +10 perc · 60p 1m mikro)</h3>
<p>A <b>LAB-J</b> győztes modellje a <b>60 perces, lezárt 1 perces (1m)</b> belső mikroszerkezetet látja — azt, amit az 5 perces TCN és SMC nem:</p>
<ul>
<li><b>Dupla figyelem:</b> kis 10 perces alakzat-blokkokat (<i>PatchTST</i>) és a mutatók közti összefüggéseket (<i>iTransformer</i>) egyszerre nézi.</li>
<li><b>Kétsebességes önkalibrálás (80p + 6ó):</b> csendes és viharos piacon is alkalmazkodik, ugyanolyan zöld/piros sávokkal, mint a TCN.</li>
</ul>
<h4 style='color:#00E5FF;'>3/3 Szuper-Egyetértés jelvény</h4>
<ul>
<li><b style='color:#86efac;'>🟢 3/3 SZUPER BUY</b> / <b style='color:#fca5a5;'>🔴 3/3 SZUPER SELL:</b> TCN + SMC + Patch-iTransf. mind ugyanabba az irányba mutat (legerősebb pillanat!).</li>
<li><b style='color:#fde047;'>🟡 2/3 SKALP:</b> kettő egyetért, egy semleges — óvatosabb, gyorsabb eltevés.</li>
<li><b style='color:#facc15;'>⚠️ ELLENTMONDÁS (VÉTÓ):</b> az oszlopok egymás ellen beszélnek — kivárás!</li>
</ul>
<h4 style='color:#38bdf8;'>C4 Út-biztonság (Triple-Barrier + 1m Mikro)</h4>
<p>Azt méri, hogy a következő 1–5 percben <b>előbb a nyereség-cél vagy előbb a stop</b> felé hajlik-e az út. Ha a 3/3 iránnyal szembe megy, pirosan figyelmeztet (<i>STOP-VESZÉLY</i>).</p>
"""

OB_GUIDE_HTML = """
<h3 style='color:#38bdf8;'>Élő Mély-L2 Orderbook (Binance + Bybit + OKX)</h3>
<p>Valós idejű betekintés a 3 nagy tőzsde összevont ajánlati könyvébe (teljesen csak-olvasás):</p>
<ul>
<li><b>Piros ASK falak fent:</b> ahol nagy eladók állnak az útba.</li>
<li><b>Zöld BID falak alul:</b> ahol nagy vevők támasztják az árat.</li>
<li><b>Spoof / Fal elrántás:</b> ha nagy fal villog vagy hirtelen eltűnik, ne ugorj utána!</li>
</ul>
"""


# ---------------------------------------------------------------------------
# Background Threads: ZMQ SUB 5557 (Read-Only!) & Evaluation Worker
# ---------------------------------------------------------------------------
class ZMQFeedWorker(QThread):
    """Read-only ZMQ SUB worker on port 5557 (NEVER opens 5558!)."""

    new_data_signal = pyqtSignal(dict)
    connection_status_signal = pyqtSignal(bool)

    def __init__(self, port: int = 5557):
        super().__init__()
        self.port = int(port)
        self.running = True

    def run(self):
        ctx = zmq.Context()
        ctx.setsockopt(zmq.LINGER, 0)
        sock = ctx.socket(zmq.SUB)
        sock.setsockopt_string(zmq.SUBSCRIBE, "")
        sock.setsockopt(zmq.RCVTIMEO, 1000)
        try:
            sock.connect(f"tcp://127.0.0.1:{self.port}")
        except Exception:
            self.connection_status_signal.emit(False)
            sock.close()
            ctx.term()
            return

        connected = False
        last_rx = time.time()
        while self.running:
            try:
                msg = sock.recv_string()
                last_rx = time.time()
                while True:
                    try:
                        msg = sock.recv_string(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        break
                if not connected:
                    connected = True
                    self.connection_status_signal.emit(True)
                if msg.startswith("HUD "):
                    msg = msg[4:]
                elif msg.startswith("TICK "):
                    msg = msg[5:]
                data = json.loads(msg)
                if isinstance(data, dict):
                    self.new_data_signal.emit(data)
                self.msleep(45)
            except zmq.Again:
                if connected and (time.time() - last_rx > 10.0):
                    connected = False
                    self.connection_status_signal.emit(False)
            except Exception:
                pass
        sock.close()
        ctx.term()

    def stop(self):
        self.running = False
        self.wait(1500)


class AcademyEvalWorker(QThread):
    """Low-CPU background worker for warmup + throttled causal scoring."""

    warmup_done_signal = pyqtSignal(object, object, bool, str)
    eval_ready_signal = pyqtSignal(dict)

    def __init__(self, device: str = "cpu", history_csv: str = DEFAULT_HISTORY_INIT):
        super().__init__()
        self.device = device
        self.history_csv = history_csv
        self.engine: Optional[AcademyRadarEngine] = None
        self.running = True
        self._lock = threading.Lock()
        self._pending: Optional[Tuple[pd.DataFrame, Optional[Dict[str, float]], pd.DataFrame, Optional[Dict[str, float]], float, Optional[Dict[str, Any]]]] = None

    def trigger_eval(
        self,
        bars_5m_closed: pd.DataFrame,
        cur_5m_live: Optional[Dict[str, float]],
        bars_m1_closed: pd.DataFrame,
        cur_m1_live: Optional[Dict[str, float]],
        spread_usd: float,
        bridge_hmm: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self._lock:
            self._pending = (
                bars_5m_closed.tail(750).copy(),
                dict(cur_5m_live) if cur_5m_live else None,
                bars_m1_closed.tail(3600).copy(),
                dict(cur_m1_live) if cur_m1_live else None,
                float(spread_usd),
                dict(bridge_hmm) if isinstance(bridge_hmm, dict) and bridge_hmm else None,
            )

    def run(self):
        try:
            self.engine = AcademyRadarEngine(device=self.device)
            b5 = load_history_init_5m(self.history_csv, max_bars=900)
            bm1 = _load_history_init_m1(self.history_csv, max_bars=3600)
            self.warmup_done_signal.emit(b5, bm1, True, "")
            if len(b5) >= 65:
                res = self.engine.evaluate_snapshot(b5, None, bm1, None, spread_usd=5.0)
                if res.get("ready"):
                    self.eval_ready_signal.emit(res)
        except Exception as e:
            self.warmup_done_signal.emit(pd.DataFrame(), pd.DataFrame(), False, str(e))
            return

        while self.running:
            task = None
            with self._lock:
                if self._pending is not None:
                    task = self._pending
                    self._pending = None
            if task is not None and self.engine is not None:
                try:
                    res = self.engine.evaluate_snapshot(*task)
                    if res.get("ready"):
                        self.eval_ready_signal.emit(res)
                except Exception as e:
                    print(f"[AcademyRadarEval] Hiba: {e}", flush=True)
            self.msleep(120)

    def stop(self):
        self.running = False
        self.wait(2000)


# ---------------------------------------------------------------------------
# Main Window
# ---------------------------------------------------------------------------
class AcademyRadarWindow(QMainWindow):
    """Új, csak-olvasás Pilótasegéd Radar Panel (HMM v2.1 + TCN v3 + SMC v1 + L2 DOM)."""

    def __init__(self, symbol: str = "BTCUSD", device: str = "cpu", start_workers: bool = True):
        super().__init__()
        self.symbol = str(symbol or "BTCUSD").upper()
        self.device = device
        self.setWindowTitle(
            f"📡 Wingman Academy Radar [V2 ARCHÍV — Csak nézegető] — {self.symbol} (HMM v2.1 · LGBM-PRO · SMC v1 · Patch-iTransf. · L2)"
        )
        self._publish_bridge = False
        self.setMinimumSize(1180, 650)
        self.resize(1720, 820)
        self.setStyleSheet(BREEZE_DARK_QSS)

        # Bar & feed state
        self.bars_5m = pd.DataFrame(columns=["dt", "ts", "year", "open", "high", "low", "close"])
        self.bars_m1 = pd.DataFrame(columns=["dt", "ts", "year", "open", "high", "low", "close"])
        self.cur_5m: Optional[Dict[str, float]] = None
        self.cur_m1: Optional[Dict[str, float]] = None
        self._last_eval_ts: float = 0.0
        self._last_eval_res: Optional[Dict[str, Any]] = None
        self._last_spread: float = 5.0
        self._last_price: float = 0.0
        self._last_wm_status: Dict[str, Any] = {}
        self._last_bridge_hmm: Dict[str, Any] = {}
        self._owned_tickets: Set[int] = set()
        self._manual_count: int = 0
        self._wing_count: int = 0
        self._lot_warn: Dict[str, Any] = {"alert": False}
        self._manual_alert: str = ""
        self._feed_mismatch: str = ""
        self._prev_whale_ask_usd: float = 0.0
        self._prev_whale_bid_usd: float = 0.0
        self._local_wall_pull_until: float = 0.0

        self._build_ui()

        self.worker: Optional[ZMQFeedWorker] = None
        self.eval_worker: Optional[AcademyEvalWorker] = None
        self._workers_started: bool = False
        self.state_timer = QTimer(self)
        self.state_timer.timeout.connect(self._refresh_external_state)
        if start_workers:
            self._start_workers()
            self.state_timer.start(1500)
            self._refresh_external_state()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(6, 5, 6, 5)
        root.setSpacing(5)

        # ==================================================================
        # 1. FELSŐ FEJLÉC (2 tömör sor)
        # ==================================================================
        header_card = QFrame()
        header_card.setProperty("class", "card-outer")
        h_v = QVBoxLayout(header_card)
        h_v.setContentsMargins(6, 4, 6, 4)
        h_v.setSpacing(3)

        r1 = QHBoxLayout()
        r1.setSpacing(8)
        self.lbl_conn = QLabel("🟡 Kapcsolódás...")
        self.lbl_conn.setStyleSheet("font-weight: bold; font-size: 11px; color: #facc15;")
        self.lbl_sym = QLabel(f"<b>{self.symbol}</b>")
        self.lbl_sym.setStyleSheet("color: #00E5FF; font-size: 14px;")
        self.lbl_price = QLabel("---.--")
        self.lbl_price.setStyleSheet("color: #ffffff; font-size: 17px; font-weight: bold; font-family: monospace;")
        self.lbl_spread = QLabel("Bid: — | Ask: — | Spr: —")
        self.lbl_spread.setStyleSheet("color: #cbd5e1; font-size: 10px; font-family: monospace;")
        self.lbl_bar_cd = QLabel("⏱ 5p: — | ATR: —")
        self.lbl_bar_cd.setStyleSheet("color: #93c5fd; font-size: 10px; font-family: monospace; font-weight: bold;")
        self.lbl_acc = QLabel("Bal: — | Eq: — | Lebegő: —")
        self.lbl_acc.setStyleSheet("color: #e2e8f0; font-size: 10px; font-family: monospace;")
        self.lbl_pos = QLabel("Pilóta kézi: <b>0 db</b> | Segéd: <b>0 db</b>")
        self.lbl_pos.setTextFormat(Qt.RichText)
        self.lbl_pos.setStyleSheet("color: #e2e8f0; font-size: 10px;")
        self.lbl_lot_warn = QLabel("")
        self.lbl_lot_warn.setStyleSheet(
            "background-color: #3a1216; color: #ffffff; border: 1.5px solid #ef4444; "
            "border-radius: 3px; padding: 2px 6px; font-size: 10px; font-weight: bold;"
        )
        self.lbl_lot_warn.setVisible(False)
        self.lbl_wm_mode = QLabel("⚪ WINGMAN: KI")
        self.lbl_wm_mode.setStyleSheet(
            "background-color: #26292c; color: #cbd5e1; border: 1px solid #4d545b; "
            "border-radius: 3px; padding: 2px 6px; font-size: 10px; font-weight: bold;"
        )
        self.cmb_tactic = QComboBox()
        self.cmb_tactic.setFixedHeight(22)
        self.cmb_tactic.setToolTip(
            "Élő 15 mp-es Demo taktika váltó (azonnal átállítja a futó Wingman Demo Vizsga agyát újraindítás nélkül!)"
        )
        self.cmb_tactic.setStyleSheet(
            "QComboBox { background-color: #162231; color: #7dd3fc; border: 1px solid #0284c7; "
            "border-radius: 3px; padding: 1px 5px; font-size: 10px; font-weight: bold; }"
        )
        for _code, _lbl in TACTIC_LABELS.items():
            self.cmb_tactic.addItem(_lbl, _code)
        _cur_t = read_tactic_override("cfr_grpo_auto")
        self.cmb_tactic.setCurrentIndex(max(0, self.cmb_tactic.findData(_cur_t)))
        self.cmb_tactic.currentIndexChanged.connect(self._on_tactic_changed)

        r1.addWidget(self.lbl_conn)
        r1.addWidget(self.lbl_sym)
        r1.addWidget(self.lbl_price)
        r1.addWidget(self.lbl_spread)
        r1.addWidget(self.lbl_bar_cd)
        r1.addStretch()
        r1.addWidget(self.lbl_acc)
        r1.addWidget(self.lbl_pos)
        r1.addWidget(self.lbl_lot_warn)
        r1.addWidget(self.cmb_tactic)
        r1.addWidget(self.lbl_wm_mode)
        h_v.addLayout(r1)

        self.frame_veto = QFrame()
        self.frame_veto.setObjectName("frame_veto")
        self.frame_veto.setStyleSheet(
            "#frame_veto { background-color: #2b2112; border: 1.5px solid #b36224; border-radius: 4px; }"
        )
        fv_l = QHBoxLayout(self.frame_veto)
        fv_l.setContentsMargins(8, 2, 8, 2)
        self.lbl_veto = QLabel("⏳ Bemelegítés — új HMM v2.1 + LGBM-PRO + kauzális SMC modellek betöltése...")
        self.lbl_veto.setWordWrap(True)
        self.lbl_veto.setStyleSheet("color: #fde047; font-size: 11px; font-weight: bold; background: transparent;")
        fv_l.addWidget(self.lbl_veto)
        h_v.addWidget(self.frame_veto)

        root.addWidget(header_card)

        # ==================================================================
        # 2. ÖT FŐ OSZLOP (Live + Útmutató tabok)
        # ==================================================================
        cols = QHBoxLayout()
        cols.setSpacing(5)

        cols.addWidget(self._build_col1_hmm(), stretch=19)
        cols.addWidget(self._build_col2_tcn(), stretch=21)
        cols.addWidget(self._build_col3_smc(), stretch=20)
        cols.addWidget(self._build_col4_patch(), stretch=21)
        cols.addWidget(self._build_col5_orderbook(), stretch=19)
        root.addLayout(cols, stretch=1)

        # ==================================================================
        # 3. ALSÓ PILÓTASEGÉD ÖSSZEFOGLALÓ DOBOZ
        # ==================================================================
        bot = QFrame()
        bot.setProperty("class", "bottom-box")
        bl = QVBoxLayout(bot)
        bl.setContentsMargins(6, 3, 6, 3)
        bl.setSpacing(2)

        bh = QHBoxLayout()
        lbl_bt = QLabel("🧠 <b>PILÓTASEGÉD DÖNTÉSI ÖSSZEFOGLALÓ (CSAK OLVASÁS — A KÉZI POZÍCIÓ SZENT)</b>")
        lbl_bt.setStyleSheet("color: #00E5FF; font-size: 11px;")
        self.lbl_bot_badge = QLabel("⚪ VÁRAKOZÁS")
        self.lbl_bot_badge.setStyleSheet(
            "background-color: #26292c; color: #cbd5e1; padding: 1px 8px; border-radius: 3px; "
            "font-size: 10px; font-weight: bold;"
        )
        self.lbl_lat = QLabel("Inferencia: —")
        self.lbl_lat.setStyleSheet("color: #94a3b8; font-size: 10px; font-family: monospace;")
        bh.addWidget(lbl_bt)
        bh.addStretch()
        bh.addWidget(self.lbl_lat)
        bh.addWidget(self.lbl_bot_badge)
        bl.addLayout(bh)

        self.txt_summary = QTextEdit()
        self.txt_summary.setReadOnly(True)
        self.txt_summary.setFixedHeight(64)
        self.txt_summary.setHtml(
            "<span style='color:#94a3b8;'>Bemelegítés alatt — pillanatokon belül megjelenik a HMM v2.1, "
            "TCN (+1..10p), kauzális SMC (+1..5p) és L2 Orderbook élő összegzése...</span>"
        )
        bl.addWidget(self.txt_summary)
        root.addWidget(bot)

    def _wrap_scroll(self, widget: QWidget) -> QScrollArea:
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QFrame.NoFrame)
        sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sc.setWidget(widget)
        return sc

    def _build_col1_hmm(self) -> QTabWidget:
        tabs = QTabWidget()
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(5)

        hdr = QLabel("🔮 <b>HMM v2.1 &amp; PIACI FIZIKA</b>")
        hdr.setStyleSheet("color: #00E5FF; font-size: 12px;")
        lay.addWidget(hdr)

        self.bar_hmm3 = HMM3PosteriorBar()
        lay.addWidget(self.bar_hmm3)

        self.lbl_hmm_state_line = QLabel("Állapot: <b>—</b> | P90 küszöb: <b>—</b>")
        self.lbl_hmm_state_line.setTextFormat(Qt.RichText)
        self.lbl_hmm_state_line.setStyleSheet("color: #cbd5e1; font-size: 10px; font-family: monospace;")
        lay.addWidget(self.lbl_hmm_state_line)

        card_m = QFrame()
        card_m.setProperty("class", "card-inner")
        gm = QGridLayout(card_m)
        gm.setContentsMargins(4, 4, 4, 4)
        gm.setSpacing(4)

        def _mk_bar(fmt: str, bg: str, brd: str, chk: str) -> QProgressBar:
            b = QProgressBar()
            b.setFixedHeight(20)
            b.setRange(0, 100)
            b.setTextVisible(True)
            b.setFormat(fmt)
            b.setStyleSheet(
                f"QProgressBar {{ background-color: {bg}; border: 1px solid {brd}; border-radius: 3px; "
                f"text-align: center; color: #f8fafc; font-size: 9px; font-weight: bold; }} "
                f"QProgressBar::chunk {{ background-color: {chk}; border-radius: 2px; }}"
            )
            return b

        self.bar_shock = _mk_bar("Sokk: —", "#221315", "#7a2b2f", "#b84040")
        self.bar_tremor = _mk_bar("Tremor/Doji: —", "#221315", "#7a2b2f", "#b84040")
        self.bar_tremor.setToolTip(
            "Óriás kanóc / hosszú lábú Doji, 1p rángatás és élő bridge anomália riasztó"
        )
        self.bar_er20 = _mk_bar("ER20: —", "#122419", "#2d7a46", "#389b5c")
        self.bar_mfe5 = _mk_bar("5/10p: —", "#10242e", "#208098", "#2b8296")
        self.bar_mfe10 = self.bar_mfe5
        self.bar_entropy = _mk_bar("Entr.: —", "#1c1f24", "#4b5563", "#64748b")
        self.bar_dq = _mk_bar("dq/KL: —", "#241830", "#7c4bb5", "#9c5cdb")

        gm.addWidget(self.bar_shock, 0, 0)
        gm.addWidget(self.bar_tremor, 0, 1)
        gm.addWidget(self.bar_er20, 1, 0)
        gm.addWidget(self.bar_mfe5, 1, 1)
        gm.addWidget(self.bar_entropy, 2, 0)
        gm.addWidget(self.bar_dq, 2, 1)
        lay.addWidget(card_m)

        lbl_cmp = QLabel("🧭 <b>Gyors Reakció Iránytűk (1m/2m/3m/5m):</b>")
        lbl_cmp.setStyleSheet("color: #cbd5e1; font-size: 10px; margin-top: 2px;")
        lay.addWidget(lbl_cmp)

        self.rows_compass: List[DualBarRow] = [
            DualBarRow("1m Mikro", "Gyors 1 perces EMA8/20 + ER", compact=True),
            DualBarRow("2m Gyors", "2 perces reakció iránytű (LAB-C)", compact=True),
            DualBarRow("3m Swing⭐", "3 perces reakció iránytű (LAB-C)", compact=True),
            DualBarRow("5m Horgony⭐", "Lezárt 5 perces TCN+SMC együttes horgony", compact=True),
        ]
        for rw in self.rows_compass:
            lay.addWidget(rw)

        card_cl = QFrame()
        card_cl.setProperty("class", "card-inner")
        cl_l = QVBoxLayout(card_cl)
        cl_l.setContentsMargins(5, 4, 5, 4)
        cl_l.addWidget(QLabel("<b>🌡️ Piaci klíma &amp; Profit-eltevés:</b>"))
        self.lbl_climate = QLabel("Várakozás az adatokra...")
        self.lbl_climate.setWordWrap(True)
        self.lbl_climate.setTextFormat(Qt.RichText)
        self.lbl_climate.setStyleSheet("color: #cbd5e1; font-size: 10px;")
        cl_l.addWidget(self.lbl_climate)
        lay.addWidget(card_cl)
        lay.addStretch()

        guide = QTextBrowser()
        guide.setHtml(HMM_GUIDE_HTML)
        tabs.addTab(self._wrap_scroll(tab), "🔮 HMM v2.1")
        tabs.addTab(guide, "📖 Útmutató")
        return tabs

    def _build_col2_tcn(self) -> QTabWidget:
        tabs = QTabWidget()
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(5)

        hdr = QLabel("⚡ <b>LGBM-PRO IDŐABLAKOK (+1 → +10 perc · 1m)</b>")
        hdr.setStyleSheet("color: #00E5FF; font-size: 12px;")
        lay.addWidget(hdr)

        self.rows_tcn: List[DualBarRow] = []
        for h_min in HORIZONS_ALL:
            star = "⭐" if h_min in (3, 5) else ""
            rw = DualBarRow(f"+{h_min} perc{star}", f"LGBM-PRO natív 1m +{h_min} perc kalibrált irány valószínűség", compact=True)
            self.rows_tcn.append(rw)
            lay.addWidget(rw)

        card_cf = QFrame()
        card_cf.setStyleSheet(
            "background-color: #161b22; border: 1px solid #00E5FF; border-radius: 4px; padding: 3px;"
        )
        cfl = QVBoxLayout(card_cf)
        cfl.setContentsMargins(4, 2, 4, 2)
        cfl.setSpacing(2)
        c_top = QHBoxLayout()
        c_top.addWidget(QLabel("<b>📈 LGBM-PRO Görbe:</b>"))
        self.lbl_tcn_votes = QLabel("0L | 0S")
        self.lbl_tcn_votes.setStyleSheet("color: #cbd5e1; font-size: 10px; font-family: monospace;")
        c_top.addStretch()
        c_top.addWidget(self.lbl_tcn_votes)
        cfl.addLayout(c_top)
        self.bar_tcn_conf = QProgressBar()
        self.bar_tcn_conf.setFixedHeight(19)
        self.bar_tcn_conf.setRange(0, 100)
        self.bar_tcn_conf.setFormat("Átlag LONG: 50% | SHORT: 50%")
        cfl.addWidget(self.bar_tcn_conf)
        self.lbl_tcn_curve = QLabel("⚪ Várakozás az élő LGBM-PRO ívre...")
        self.lbl_tcn_curve.setWordWrap(True)
        self.lbl_tcn_curve.setStyleSheet("color: #cbd5e1; font-size: 10px; font-weight: bold;")
        cfl.addWidget(self.lbl_tcn_curve)
        lay.addWidget(card_cf)

        card_lv = QFrame()
        card_lv.setProperty("class", "card-inner")
        lvl = QVBoxLayout(card_lv)
        lvl.setContentsMargins(5, 4, 5, 4)
        lvl.setSpacing(2)
        lvl.addWidget(QLabel("🛡️ <b>Pilótasegéd Belépési, Ráépítési (A/B) &amp; Hátvéd (C) Szintek:</b>"))
        self.lbl_levels = QLabel("Várakozás az élő árszintre...")
        self.lbl_levels.setWordWrap(True)
        self.lbl_levels.setTextFormat(Qt.RichText)
        self.lbl_levels.setStyleSheet("color: #e2e8f0; font-size: 10px; font-family: monospace;")
        lvl.addWidget(self.lbl_levels)
        lay.addWidget(card_lv)
        lay.addStretch()

        guide = QTextBrowser()
        guide.setHtml(TCN_GUIDE_HTML)
        tabs.addTab(self._wrap_scroll(tab), "⚡ LGBM-PRO (+1..10p)")
        tabs.addTab(guide, "📖 Útmutató")
        return tabs

    def _build_col3_smc(self) -> QTabWidget:
        tabs = QTabWidget()
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(5)

        hdr = QLabel("📐 <b>KAUZÁLIS SMC v1 (+1 → +5p) &amp; ZÓNÁK</b>")
        hdr.setStyleSheet("color: #FFD600; font-size: 12px;")
        lay.addWidget(hdr)

        self.rows_smc: List[DualBarRow] = []
        for h_min in SMC_HORIZON_MINS:
            star = "⭐" if h_min in (3, 5) else ""
            rw = DualBarRow(f"SMC +{h_min}p{star}", f"100% kauzális SMC +{h_min} perc valószínűség", compact=True)
            self.rows_smc.append(rw)
            lay.addWidget(rw)

        lbl_st = QLabel("🏛️ <b>Multi-TF Kauzális Struktúra (BOS / CHoCH):</b>")
        lbl_st.setStyleSheet("color: #cbd5e1; font-size: 10px; margin-top: 2px;")
        lay.addWidget(lbl_st)

        self.rows_smc_struct: List[DualBarRow] = [
            DualBarRow("5m Strukt.", "5 perces kauzális OB/FVG/BOS/CHoCH", compact=True),
            DualBarRow("15m Trend", "Lezárt 15 perces kauzális struktúra", compact=True),
            DualBarRow("1h + Napi", "Lezárt 1h + PDH/PDL + Ázsia szintek", compact=True),
        ]
        for rw in self.rows_smc_struct:
            lay.addWidget(rw)

        card_syn = QFrame()
        card_syn.setStyleSheet(
            "background-color: #161b22; border: 1px solid #FFD600; border-radius: 4px; padding: 3px;"
        )
        sl = QVBoxLayout(card_syn)
        sl.setContentsMargins(4, 2, 4, 2)
        sl.setSpacing(2)
        sh = QHBoxLayout()
        sh.addWidget(QLabel("<b>🤝 LGBM ↔ SMC Összhang:</b>"))
        self.lbl_sync_badge = QLabel("⚪ VÁRAKOZÁS")
        self.lbl_sync_badge.setStyleSheet(
            "background-color: #26292c; color: #cbd5e1; padding: 1px 6px; border-radius: 3px; "
            "font-size: 9px; font-weight: bold;"
        )
        sh.addStretch()
        sh.addWidget(self.lbl_sync_badge)
        sl.addLayout(sh)
        self.bar_smc_conf = QProgressBar()
        self.bar_smc_conf.setFixedHeight(18)
        self.bar_smc_conf.setRange(0, 100)
        self.bar_smc_conf.setFormat("SMC Átlag LONG: 50% | SHORT: 50%")
        sl.addWidget(self.bar_smc_conf)
        lay.addWidget(card_syn)

        card_z = QFrame()
        card_z.setProperty("class", "card-inner")
        zl = QVBoxLayout(card_z)
        zl.setContentsMargins(5, 4, 5, 4)
        zl.setSpacing(2)
        zl.addWidget(QLabel("🎯 <b>Aktív OB/FVG Zónák &amp; Söprés-Reakciók (&le;6×ATR):</b>"))
        self.lbl_zones = QLabel("Várakozás a kauzális zónákra...")
        self.lbl_zones.setWordWrap(True)
        self.lbl_zones.setTextFormat(Qt.RichText)
        self.lbl_zones.setStyleSheet("color: #e2e8f0; font-size: 10px; font-family: monospace;")
        zl.addWidget(self.lbl_zones)
        lay.addWidget(card_z)
        lay.addStretch()

        guide = QTextBrowser()
        guide.setHtml(SMC_GUIDE_HTML)
        tabs.addTab(self._wrap_scroll(tab), "📐 SMC (+1..5p)")
        tabs.addTab(guide, "📖 Útmutató")
        return tabs

    def _build_col4_patch(self) -> QTabWidget:
        tabs = QTabWidget()
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(5)

        hdr = QLabel("🧩 <b>PATCH-iTRANSFORMER (+1 → +10p · 1m)</b>")
        hdr.setStyleSheet("color: #c084fc; font-size: 12px;")
        lay.addWidget(hdr)

        self.rows_patch: List[DualBarRow] = []
        for h_min in HORIZONS_ALL:
            star = "⭐" if h_min in (3, 5) else ""
            rw = DualBarRow(
                f"+{h_min} perc{star}",
                f"LAB-J győztes PatchTST + iTransformer (60p 1m mikro) +{h_min} perc valószínűség",
                compact=True,
            )
            self.rows_patch.append(rw)
            lay.addWidget(rw)

        card_pf = QFrame()
        card_pf.setStyleSheet(
            "background-color: #161b22; border: 1px solid #a855f7; border-radius: 4px; padding: 3px;"
        )
        pfl = QVBoxLayout(card_pf)
        pfl.setContentsMargins(4, 2, 4, 2)
        pfl.setSpacing(2)
        p_top = QHBoxLayout()
        p_top.addWidget(QLabel("<b>📈 1m Mikro-Görbe:</b>"))
        self.lbl_patch_votes = QLabel("0L | 0S | 6H")
        self.lbl_patch_votes.setStyleSheet("color: #cbd5e1; font-size: 10px; font-family: monospace;")
        p_top.addStretch()
        p_top.addWidget(self.lbl_patch_votes)
        pfl.addLayout(p_top)
        self.bar_patch_conf = QProgressBar()
        self.bar_patch_conf.setFixedHeight(19)
        self.bar_patch_conf.setRange(0, 100)
        self.bar_patch_conf.setFormat("Patch (0L | 0S | 6H) — L:50.0% | S:50.0%")
        pfl.addWidget(self.bar_patch_conf)
        self.lbl_patch_curve = QLabel("⚪ Várakozás az élő 1m Patch-iTransf. ívre...")
        self.lbl_patch_curve.setWordWrap(True)
        self.lbl_patch_curve.setStyleSheet("color: #cbd5e1; font-size: 10px; font-weight: bold;")
        pfl.addWidget(self.lbl_patch_curve)
        lay.addWidget(card_pf)

        card_s3 = QFrame()
        card_s3.setStyleSheet(
            "background-color: #161b22; border: 1.5px solid #00E5FF; border-radius: 4px; padding: 3px;"
        )
        s3l = QVBoxLayout(card_s3)
        s3l.setContentsMargins(4, 3, 4, 3)
        s3l.setSpacing(2)
        s3h = QHBoxLayout()
        s3h.addWidget(QLabel("<b>🏆 3/3 Szuper-Egyetértés:</b>"))
        self.lbl_super3_badge = QLabel("⚪ 0/3 SEMLEGES")
        self.lbl_super3_badge.setStyleSheet(
            "background-color: #26292c; color: #cbd5e1; border: 1px solid #4d545b; "
            "padding: 1px 6px; border-radius: 3px; font-size: 9px; font-weight: bold;"
        )
        s3h.addStretch()
        s3h.addWidget(self.lbl_super3_badge)
        s3l.addLayout(s3h)
        self.lbl_super3_detail = QLabel("TCN: — | SMC: — | Patch: —")
        self.lbl_super3_detail.setWordWrap(True)
        self.lbl_super3_detail.setStyleSheet("color: #e2e8f0; font-size: 10px; font-family: monospace;")
        s3l.addWidget(self.lbl_super3_detail)
        lay.addWidget(card_s3)

        card_c4 = QFrame()
        card_c4.setProperty("class", "card-inner")
        c4l = QVBoxLayout(card_c4)
        c4l.setContentsMargins(4, 3, 4, 3)
        c4l.setSpacing(2)
        c4h = QHBoxLayout()
        c4h.addWidget(QLabel("<b>🛡️ C4 Út-biztonság (Triple-Barrier):</b>"))
        self.lbl_c4_badge = QLabel("⚪ C4 SEMLEGES")
        self.lbl_c4_badge.setStyleSheet(
            "background-color: #26292c; color: #94a3b8; border: 1px solid #4d545b; "
            "padding: 1px 6px; border-radius: 3px; font-size: 9px; font-weight: bold;"
        )
        c4h.addStretch()
        c4h.addWidget(self.lbl_c4_badge)
        c4l.addLayout(c4h)
        self.bar_c4_path = QProgressBar()
        self.bar_c4_path.setFixedHeight(18)
        self.bar_c4_path.setRange(0, 100)
        self.bar_c4_path.setFormat("Út-biztonság: L:50% | S:50%")
        c4l.addWidget(self.bar_c4_path)
        self.lbl_c4_detail = QLabel("+1p: — | +3p: — | +5p: —")
        self.lbl_c4_detail.setWordWrap(True)
        self.lbl_c4_detail.setStyleSheet("color: #94a3b8; font-size: 9px; font-family: monospace;")
        c4l.addWidget(self.lbl_c4_detail)
        lay.addWidget(card_c4)
        lay.addStretch()

        guide = QTextBrowser()
        guide.setHtml(PATCH_GUIDE_HTML)
        tabs.addTab(self._wrap_scroll(tab), "🧩 Patch-iTransf.")
        tabs.addTab(guide, "📖 Útmutató")
        return tabs

    def _build_col4_orderbook(self) -> QTabWidget:
        return self._build_col5_orderbook()

    def _build_col5_orderbook(self) -> QTabWidget:
        tabs = QTabWidget()
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(4)

        hdr = QLabel("📚 <b>ÉLŐ ORDERBOOK (L2 — 3 TŐZSDE)</b>")
        hdr.setStyleSheet("color: #38bdf8; font-size: 12px;")
        lay.addWidget(hdr)

        self.lbl_ob_exch = QLabel("Várakozás élő L2 adatra...")
        self.lbl_ob_exch.setWordWrap(True)
        self.lbl_ob_exch.setStyleSheet(
            "color: #cbd5e1; font-size: 9px; font-family: monospace; background-color: #131820; "
            "border: 1px solid #263244; border-radius: 3px; padding: 2px 4px;"
        )
        lay.addWidget(self.lbl_ob_exch)

        card_v = QFrame()
        card_v.setProperty("class", "card-inner")
        vl = QVBoxLayout(card_v)
        vl.setContentsMargins(4, 3, 4, 3)
        vh = QHBoxLayout()
        vh.addWidget(QLabel("<b>🧭 Nyomás &amp; Csapda:</b>"))
        self.lbl_ob_trap = QLabel("⚪ VÁRAKOZÁS")
        self.lbl_ob_trap.setStyleSheet(
            "background-color: #26292c; color: #94a3b8; border: 1px solid #4d545b; "
            "padding: 1px 6px; border-radius: 3px; font-size: 9px; font-weight: bold;"
        )
        vh.addStretch()
        vh.addWidget(self.lbl_ob_trap)
        vl.addLayout(vh)
        self.lbl_ob_verdict = QLabel("⚪ Várakozás az ajánlati könyvre...")
        self.lbl_ob_verdict.setWordWrap(True)
        self.lbl_ob_verdict.setStyleSheet("color: #e2e8f0; font-size: 10px; font-weight: bold;")
        vl.addWidget(self.lbl_ob_verdict)
        lay.addWidget(card_v)

        card_lad = QFrame()
        card_lad.setProperty("class", "card-inner")
        ll = QVBoxLayout(card_lad)
        ll.setContentsMargins(3, 3, 3, 3)
        ll.setSpacing(1)
        ll.addWidget(QLabel("<span style='color:#fca5a5;font-size:9px;'>🔴 <b>ELADÓK (ASK — Ellenállás)</b></span>"))
        self.ob_ask_rows = [OrderBookLadderRow(is_ask=True) for _ in range(5)]
        for rw in self.ob_ask_rows:
            ll.addWidget(rw)
        self.lbl_ob_mid = QLabel("══ IC: --- | Spr: --- | B/A: ---/---B ══")
        self.lbl_ob_mid.setAlignment(Qt.AlignCenter)
        self.lbl_ob_mid.setStyleSheet(
            "background-color: #162231; color: #38bdf8; border: 1px solid #0284c7; "
            "border-radius: 3px; font-size: 9px; font-family: monospace; font-weight: bold; padding: 1px;"
        )
        ll.addWidget(self.lbl_ob_mid)
        self.ob_bid_rows = [OrderBookLadderRow(is_ask=False) for _ in range(5)]
        for rw in self.ob_bid_rows:
            ll.addWidget(rw)
        ll.addWidget(QLabel("<span style='color:#86efac;font-size:9px;'>🟢 <b>VEVŐK (BID — Támasz)</b></span>"))
        lay.addWidget(card_lad)

        card_w = QFrame()
        card_w.setProperty("class", "card-inner")
        wl = QHBoxLayout(card_w)
        wl.setContentsMargins(4, 3, 4, 3)
        self.lbl_bid_walls = QLabel("🟢 <b>VEVŐI FALAK</b><br>—")
        self.lbl_bid_walls.setWordWrap(True)
        self.lbl_bid_walls.setStyleSheet("color: #86efac; font-size: 9px; font-family: monospace;")
        self.lbl_ask_walls = QLabel("🔴 <b>ELADÓI FALAK</b><br>—")
        self.lbl_ask_walls.setWordWrap(True)
        self.lbl_ask_walls.setStyleSheet("color: #fca5a5; font-size: 9px; font-family: monospace;")
        wl.addWidget(self.lbl_bid_walls, stretch=1)
        wl.addWidget(self.lbl_ask_walls, stretch=1)
        lay.addWidget(card_w)

        card_fl = QFrame()
        card_fl.setProperty("class", "card-inner")
        fll = QVBoxLayout(card_fl)
        fll.setContentsMargins(4, 3, 4, 3)
        self.lbl_ob_flow = QLabel("CVD 5/15/60s: — | Liq30s: —")
        self.lbl_ob_flow.setWordWrap(True)
        self.lbl_ob_flow.setStyleSheet("color: #e2e8f0; font-size: 9px; font-family: monospace;")
        self.lbl_ob_metrics = QLabel("OBI(0-25/150-500): — | Spoof: — | Abs: —")
        self.lbl_ob_metrics.setWordWrap(True)
        self.lbl_ob_metrics.setStyleSheet("color: #94a3b8; font-size: 9px; font-family: monospace;")
        fll.addWidget(self.lbl_ob_flow)
        fll.addWidget(self.lbl_ob_metrics)
        lay.addWidget(card_fl)
        lay.addStretch()

        guide = QTextBrowser()
        guide.setHtml(OB_GUIDE_HTML)
        tabs.addTab(self._wrap_scroll(tab), "📚 Élő Orderbook")
        tabs.addTab(guide, "📖 Útmutató")
        return tabs

    def _start_workers(self):
        self._workers_started = True
        self.eval_worker = AcademyEvalWorker(device=self.device)
        self.eval_worker.warmup_done_signal.connect(self._on_warmup_done)
        self.eval_worker.eval_ready_signal.connect(self.apply_eval_result)
        self.eval_worker.start()

        self.worker = ZMQFeedWorker(port=5557)
        self.worker.new_data_signal.connect(self.apply_hud_data)
        self.worker.connection_status_signal.connect(self._on_conn_change)
        self.worker.start()

    def _on_tactic_changed(self):
        if not hasattr(self, "cmb_tactic"):
            return
        code = str(self.cmb_tactic.currentData() or "cfr_grpo_auto")
        try:
            write_tactic_override(code)
        except Exception:
            pass

    def _on_conn_change(self, connected: bool):
        if connected:
            self.lbl_conn.setText("🟢 MT5 Online")
            self.lbl_conn.setStyleSheet("font-weight: bold; font-size: 11px; color: #4ade80;")
        else:
            self.lbl_conn.setText("🔴 Nincs jel (5557)")
            self.lbl_conn.setStyleSheet("font-weight: bold; font-size: 11px; color: #f87171;")

    def _on_warmup_done(self, b5: object, bm1: object, ok: bool, err: str):
        if not ok:
            self.lbl_veto.setText(f"🔴 Hiba a modell bemelegítésekor: {err}")
            self.frame_veto.setStyleSheet(
                "#frame_veto { background-color: #2b1618; border: 1.5px solid #b84040; border-radius: 4px; }"
            )
            return
        if isinstance(b5, pd.DataFrame) and not b5.empty:
            self.bars_5m = b5
        if isinstance(bm1, pd.DataFrame) and not bm1.empty:
            self.bars_m1 = bm1

    def apply_hud_data(self, data: Dict[str, Any]):
        """Processes a single live ZMQ 5557 HUD/TICK message safely."""
        if not isinstance(data, dict):
            return
        inc_sym = str(data.get("symbol", "") or "").upper()
        if inc_sym and "BTC" not in inc_sym:
            self._feed_mismatch = f"Rossz feed: {inc_sym} (BTCUSD kell!)"
            self._update_veto_banner()
            return
        self._feed_mismatch = ""

        bid = float(data.get("bid", 0.0) or 0.0)
        ask = float(data.get("ask", 0.0) or 0.0)
        price = float(data.get("price", 0.0) or 0.0)
        mid = 0.5 * (bid + ask) if (bid > 0 and ask >= bid) else price
        if mid <= 0:
            return
        spread = max(0.0, ask - bid) if (bid > 0 and ask >= bid) else self._last_spread
        self._last_price = mid
        self._last_spread = spread

        self.lbl_price.setText(f"{mid:,.2f}")
        self.lbl_spread.setText(f"Bid:{bid:,.1f} | Ask:{ask:,.1f} | Spr:${spread:.2f}")

        now_ts = time.time()
        rem_5m = int(BAR_SEC - (now_ts % BAR_SEC))
        atr_txt = f"${self._last_eval_res['atr_5m']:.0f}" if self._last_eval_res else "—"
        self.lbl_bar_cd.setText(f"⏱ 5p: {rem_5m//60}:{rem_5m%60:02d} | ATR:{atr_txt}")

        if "balance" in data or "equity" in data or "pos_profit" in data:
            bal = float(data.get("balance", 0.0) or 0.0)
            eq = float(data.get("equity", bal) or bal)
            pnl = float(data.get("pos_profit", 0.0) or 0.0)
            pc = "#4ade80" if pnl >= 0 else "#f87171"
            self.lbl_acc.setText(
                f"Bal:<b>${bal:,.0f}</b> | Eq:<b>${eq:,.0f}</b> | Lebegő:<b style='color:{pc};'>${pnl:+.2f}</b>"
            )

        positions = extract_hud_positions(data)
        pendings = extract_hud_pendings_lots(data)
        btc_pos = [p for p in positions if ("BTC" in str(p.get("symbol", "")).upper() or not p.get("symbol"))]
        wing_n = sum(1 for p in btc_pos if int(p["ticket"]) in self._owned_tickets)
        man_n = len(btc_pos) - wing_n
        self._wing_count = wing_n
        self._manual_count = man_n
        m_col = "#facc15" if man_n > 0 else "#cbd5e1"
        self.lbl_pos.setText(
            f"Pilóta kézi: <b style='color:{m_col};'>{man_n} db</b> | Segéd: <b>{wing_n} db</b>"
        )
        prev_alert = bool(self._lot_warn.get("alert", False))
        self._lot_warn = evaluate_lot_limit_warning(positions, pendings, max_lot=MAX_SAFE_LOT_WARN)
        if self._lot_warn["alert"]:
            self.lbl_lot_warn.setText(self._lot_warn["badge_text"])
            self.lbl_lot_warn.setToolTip(self._lot_warn["banner_text"])
            self.lbl_lot_warn.setVisible(True)
            self._update_veto_banner()
        else:
            self.lbl_lot_warn.setVisible(False)
            if prev_alert:
                self._update_veto_banner()

        # Update forming live 5m & 1m bars
        bar_closed = False
        b5_id = int(now_ts // BAR_SEC) * BAR_SEC
        if self.cur_5m is None:
            self.cur_5m = {"ts": b5_id, "open": mid, "high": mid, "low": mid, "close": mid}
        elif b5_id > int(self.cur_5m["ts"]):
            closed = dict(self.cur_5m)
            self.cur_5m = {"ts": b5_id, "open": mid, "high": mid, "low": mid, "close": mid}
            if self.bars_5m.empty or int(closed["ts"]) > int(self.bars_5m["ts"].iloc[-1]):
                nr = pd.DataFrame([{
                    "dt": pd.to_datetime(int(closed["ts"]), unit="s", utc=True),
                    "ts": int(closed["ts"]),
                    "year": int(datetime.fromtimestamp(int(closed["ts"]), tz=timezone.utc).year),
                    "open": closed["open"], "high": closed["high"],
                    "low": closed["low"], "close": closed["close"],
                }])
                self.bars_5m = pd.concat([self.bars_5m, nr], ignore_index=True).tail(900).reset_index(drop=True)
                bar_closed = True
        else:
            self.cur_5m["high"] = max(self.cur_5m["high"], mid)
            self.cur_5m["low"] = min(self.cur_5m["low"], mid)
            self.cur_5m["close"] = mid

        m1_id = int(now_ts // 60) * 60
        if self.cur_m1 is None:
            self.cur_m1 = {"ts": m1_id, "open": mid, "high": mid, "low": mid, "close": mid}
        elif m1_id > int(self.cur_m1["ts"]):
            closed1 = dict(self.cur_m1)
            self.cur_m1 = {"ts": m1_id, "open": mid, "high": mid, "low": mid, "close": mid}
            if self.bars_m1.empty or int(closed1["ts"]) > int(self.bars_m1["ts"].iloc[-1]):
                nr1 = pd.DataFrame([{
                    "dt": pd.to_datetime(int(closed1["ts"]), unit="s", utc=True),
                    "ts": int(closed1["ts"]),
                    "year": int(datetime.fromtimestamp(int(closed1["ts"]), tz=timezone.utc).year),
                    "open": closed1["open"], "high": closed1["high"],
                    "low": closed1["low"], "close": closed1["close"],
                }])
                self.bars_m1 = pd.concat([self.bars_m1, nr1], ignore_index=True).tail(3600).reset_index(drop=True)
                bar_closed = True
        else:
            self.cur_m1["high"] = max(self.cur_m1["high"], mid)
            self.cur_m1["low"] = min(self.cur_m1["low"], mid)
            self.cur_m1["close"] = mid

        if any(k in data for k in ("hmm_score", "hmm_score_osc", "hmm_type", "hmm_level", "hmm_surprise")):
            for k in ("hmm_score", "hmm_score_osc", "hmm_type", "hmm_level", "hmm_surprise"):
                if k in data:
                    self._last_bridge_hmm[k] = data.get(k)

        if self.eval_worker is not None and len(self.bars_5m) >= 65:
            if bar_closed or (now_ts - self._last_eval_ts >= 1.5):
                self._last_eval_ts = now_ts
                self.eval_worker.trigger_eval(
                    self.bars_5m, self.cur_5m, self.bars_m1, self.cur_m1, spread, self._last_bridge_hmm
                )

    def _update_veto_banner(self):
        if self._feed_mismatch:
            self.frame_veto.setStyleSheet(
                "#frame_veto { background-color: #2b1618; border: 1.5px solid #b84040; border-radius: 4px; }"
            )
            self.lbl_veto.setText(f"🔴 {self._feed_mismatch}")
            self.lbl_veto.setStyleSheet("color: #fca5a5; font-size: 11px; font-weight: bold; background: transparent;")
            return
        if self._lot_warn.get("alert"):
            self.frame_veto.setStyleSheet(
                "#frame_veto { background-color: #3a0f14; border: 2px solid #ef4444; border-radius: 4px; }"
            )
            self.lbl_veto.setText(str(self._lot_warn.get("banner_text", "🚨 TÚL NAGY LOT!")))
            self.lbl_veto.setStyleSheet("color: #ffffff; font-size: 11px; font-weight: bold; background: transparent;")
            return
        res = self._last_eval_res
        if not res:
            return
        cg = res["chop_gate"]
        hmm = res["hmm"]
        tremor = res.get("tremor") or {}
        alert_tail = f"  |  {self._manual_alert}" if self._manual_alert else ""
        if hmm["is_shock"] or res["spread_usd"] > CHOP_MAX_SPREAD_USD:
            why = ", ".join(cg["reasons"]) or "SOKK/SPREAD"
            self.frame_veto.setStyleSheet(
                "#frame_veto { background-color: #2b1618; border: 1.5px solid #b84040; border-radius: 4px; }"
            )
            self.lbl_veto.setText(f"🔴 SOKK / SPREAD VÉTÓ — Új belépés és A/B ráépítés TILTÓDVA ({why}){alert_tail}")
            self.lbl_veto.setStyleSheet("color: #fca5a5; font-size: 11px; font-weight: bold; background: transparent;")
        elif tremor.get("is_critical"):
            tr_pct = int(round(np.clip(float(tremor.get("tremor_score", 0.0)) * 100, 0, 100)))
            self.frame_veto.setStyleSheet(
                "#frame_veto { background-color: #361216; border: 1.5px solid #ef4444; border-radius: 4px; }"
            )
            self.lbl_veto.setText(
                f"🔴 ÓRIÁS KANÓC / TREMOR RIASZTÁS ({tr_pct}%) — Forduló és stop-vadászat veszély, védd a nyereséget!{alert_tail}"
            )
            self.lbl_veto.setStyleSheet("color: #fecaca; font-size: 11px; font-weight: bold; background: transparent;")
        elif cg["chop_blocked"]:
            why = ", ".join(cg["reasons"])
            self.frame_veto.setStyleSheet(
                "#frame_veto { background-color: #2b2112; border: 1.5px solid #b36224; border-radius: 4px; }"
            )
            self.lbl_veto.setText(f"⚠️ CSAPKODÓ PIAC — A/B ráépítés TILTÓDVA ({why}){alert_tail}")
            self.lbl_veto.setStyleSheet("color: #fde047; font-size: 11px; font-weight: bold; background: transparent;")
        else:
            self.frame_veto.setStyleSheet(
                "#frame_veto { background-color: #142319; border: 1.5px solid #389b5c; border-radius: 4px; }"
            )
            self.lbl_veto.setText(f"🟢 TISZTA LENDÜLET — A/B ráépítés ENGEDVE (hátvéd ≤$1.80){alert_tail}")
            self.lbl_veto.setStyleSheet("color: #86efac; font-size: 11px; font-weight: bold; background: transparent;")

    def apply_eval_result(self, res: Dict[str, Any]):
        """Updates all HMM, TCN, SMC horizontal bars, zones, and summary text."""
        if not res or not res.get("ready"):
            return
        self._last_eval_res = res
        if (
            getattr(self, "_publish_bridge", False)
            and getattr(self, "_workers_started", False)
            and "BTC" in self.symbol.upper()
        ):
            try:
                publish_academy_bridge_files(res, symbol=self.symbol)
            except Exception:
                pass
        self._update_veto_banner()

        # Column 1: HMM v2.1
        hmm = res["hmm"]
        mfe = res["mfe"]
        er_20 = float(res["er_20"])
        self.bar_hmm3.set_data(hmm["p_calm"], hmm["p_active"], hmm["p_shock"])
        self.lbl_hmm_state_line.setText(
            f"Domináns: <b>{hmm['state_name']}</b> | Sokk: <b>{hmm['p_shock_raw']*100:.0f}%</b> (p90:{hmm['hmm_p90']*100:.0f}%)"
        )
        # 1. Sokk (HMM v2.1 p_shock)
        shock_pct = int(round(np.clip(hmm["p_shock_raw"] * 100, 0, 100)))
        if hmm["is_shock"] or shock_pct >= 60:
            self.bar_shock.setValue(max(15, shock_pct))
            self.bar_shock.setFormat(f"Sokk: {shock_pct}% 🔴")
            self.bar_shock.setStyleSheet(_pb_qss("#2b1618", "#b84040", "#fecaca", "#b84040"))
        elif shock_pct >= 15:
            self.bar_shock.setValue(shock_pct)
            self.bar_shock.setFormat(f"Sokk: {shock_pct}% ⚠")
            self.bar_shock.setStyleSheet(_pb_qss("#2b2014", "#b36224", "#fde68a", "#d4882c"))
        else:
            self.bar_shock.setValue(max(8, shock_pct))
            self.bar_shock.setFormat(f"Sokk: {shock_pct}% (Nyugodt✅)")
            self.bar_shock.setStyleSheet(_pb_qss("#122419", "#2d7a46", "#bbf7d0", "#389b5c"))

        # 2. Tremor / Doji (Óriás kanóc + 1p rángatás + élő bridge anomália)
        tr = res.get("tremor") or {}
        trem_pct = int(round(np.clip(float(tr.get("tremor_score", 0.0)) * 100, 0, 100)))
        tr_level = str(tr.get("level", "normal"))
        tr_kind = str(tr.get("kind", "NYUGODT"))
        if tr_level == "critical":
            tag = "DOJI!" if tr_kind == "DOJI_WHIP" else ("FORDULÓ!" if tr_kind == "TREND_REV" else "RÁNGATÁS!")
            self.bar_tremor.setValue(max(20, trem_pct))
            self.bar_tremor.setFormat(f"🚨 {tag} {trem_pct}% 🔴")
            self.bar_tremor.setStyleSheet(_pb_qss("#3a1216", "#ef4444", "#ffffff", "#b84040"))
        elif tr_level == "warning":
            self.bar_tremor.setValue(max(15, trem_pct))
            self.bar_tremor.setFormat(f"Tremor: {trem_pct}% ⚠")
            self.bar_tremor.setStyleSheet(_pb_qss("#2b2014", "#b36224", "#fde68a", "#d4882c"))
        else:
            self.bar_tremor.setValue(max(8, trem_pct))
            self.bar_tremor.setFormat(f"Tremor: {trem_pct}% ✅")
            self.bar_tremor.setStyleSheet(_pb_qss("#122419", "#2d7a46", "#bbf7d0", "#389b5c"))
        self.bar_tremor.setToolTip(
            f"Doji: {float(tr.get('doji_score', 0.0))*100:.0f}% | "
            f"1p whip: {float(tr.get('whip_1m_score', 0.0))*100:.0f}% | "
            f"1p osc: {float(tr.get('osc_1m_score', 0.0))*100:.0f}% | "
            f"Bridge osc/anom: {float(tr.get('live_osc', 0.0))*100:.0f}%/{float(tr.get('live_anom', 0.0))*100:.0f}% | "
            f"Kanóc: {float(tr.get('wick_frac', 0.0))*100:.0f}% ({tr_kind})"
        )

        # 3. Zaj vs Út-tisztaság (ER20 vs 28% küszöb)
        er_pct = int(round(np.clip(er_20 * 100, 0, 100)))
        noise_pct = 100 - er_pct
        if er_20 < CHOP_ER20_MIN:
            self.bar_er20.setValue(max(15, noise_pct))
            self.bar_er20.setFormat(f"Zaj: {noise_pct}% (ER:{er_pct}%⚠)")
            self.bar_er20.setStyleSheet(_pb_qss("#2b2014", "#b36224", "#fde68a", "#d4882c"))
        else:
            self.bar_er20.setValue(max(15, er_pct))
            self.bar_er20.setFormat(f"Tiszta: {er_pct}% (Zaj:{noise_pct}%✅)")
            self.bar_er20.setStyleSheet(_pb_qss("#122419", "#2d7a46", "#bbf7d0", "#389b5c"))

        # 4. 5p / 10p Várható Mozgástér (MFE5 / MFE10 vs q_run)
        q_run = float(res["q_mfe_run"])
        self.bar_mfe5.setValue(int(np.clip(mfe["mfe5_atr"] / 1.6 * 100, 10, 100)))
        self.bar_mfe5.setFormat(f"5/10p: ~${mfe['mfe5_pts']:.0f}/${mfe['mfe10_pts']:.0f}")
        if mfe["mfe5_atr"] >= q_run:
            self.bar_mfe5.setStyleSheet(_pb_qss("#122419", "#2d7a46", "#bbf7d0", "#389b5c"))
        else:
            self.bar_mfe5.setStyleSheet(_pb_qss("#2b2014", "#b36224", "#fde68a", "#d4882c"))

        # 5. Bizonytalanság (HMM Entrópia)
        ent_pct = int(round(np.clip(hmm["entropy"] * 100, 0, 100)))
        self.bar_entropy.setValue(max(8, ent_pct))
        if ent_pct < 40:
            self.bar_entropy.setFormat(f"Bizonyt.: {ent_pct}% ✅")
            self.bar_entropy.setStyleSheet(_pb_qss("#122419", "#2d7a46", "#bbf7d0", "#389b5c"))
        elif ent_pct < 70:
            self.bar_entropy.setFormat(f"Bizonyt.: {ent_pct}% 🟡")
            self.bar_entropy.setStyleSheet(_pb_qss("#2b2014", "#b36224", "#fde68a", "#d4882c"))
        else:
            self.bar_entropy.setFormat(f"Bizonyt.: {ent_pct}% ⚠")
            self.bar_entropy.setStyleSheet(_pb_qss("#2b1618", "#b84040", "#fecaca", "#b84040"))

        # 6. Rezsim-váltás sebessége (dq_speed — tisztán elkülönítve KL-től)
        dq_v = float(hmm["dq_speed"])
        self.bar_dq.setValue(int(np.clip(dq_v / 1.2 * 100, 8, 100)))
        if dq_v < 0.35:
            self.bar_dq.setFormat(f"Váltás: Stabil ({dq_v:.2f})")
            self.bar_dq.setStyleSheet(_pb_qss("#10242e", "#208098", "#bae6fd", "#2b8296"))
        elif dq_v <= 0.85:
            self.bar_dq.setFormat(f"Váltás: Épül ({dq_v:.2f})")
            self.bar_dq.setStyleSheet(_pb_qss("#2b2014", "#b36224", "#fde68a", "#d4882c"))
        else:
            self.bar_dq.setFormat(f"Váltás: Ugrás! ({dq_v:.2f})")
            self.bar_dq.setStyleSheet(_pb_qss("#241830", "#7c4bb5", "#e9d5ff", "#9c5cdb"))

        for rw, row in zip(self.rows_compass, res["compass"]):
            rw.update_values(row["signal"], row["p_long"], row["p_short"], row["tag"])

        if hmm["is_shock"]:
            cl_txt = "<b style='color:#fca5a5;'>Viharos sokk-piac!</b> Védd a nyitott pozíciót, ne nyiss új lábat."
        elif tr.get("is_critical"):
            cl_txt = (
                f"<b style='color:#fca5a5;'>🔴 ÓRIÁS KANÓC / TREMOR RIASZTÁS ({trem_pct}%)!</b> "
                "Forduló és stop-vadászat veszély — ami pluszban van, vedd ki időben, védd a hátad!"
            )
        elif res["chop_gate"]["chop_blocked"]:
            cl_txt = (
                f"<b style='color:#fde047;'>Csapkodó / erőtlen piac</b> (ER20 {er_20*100:.0f}% vs 28%, "
                f"MFE5 {mfe['mfe5_atr']:.2f} vs {q_run:.2f}). Gyors profit-eltevés (~<b>${max(0.5, mfe['mfe5_001_usd']):.2f}</b> @0.01 lot), "
                "A/B ráépítés TILTÓDVA."
            )
        else:
            cl_txt = (
                f"<b style='color:#86efac;'>Tiszta lendület!</b> Várható 5p mozgás ~${mfe['mfe5_pts']:.0f} "
                f"(10p ~${mfe['mfe10_pts']:.0f}). Csúszó védelemmel futtatható, A/B ráépítés ENGEDVE."
            )
        self.lbl_climate.setText(cl_txt)

        # Column 2: TCN Multi-Horizon (+1..+10m)
        tcn = res["tcn"]
        for rw, row in zip(self.rows_tcn, tcn["rows"]):
            rw.update_values(row["signal"], row["p_long"], row["p_short"], row["tag"])
        t_lv, t_sv = int(tcn["long_votes"]), int(tcn["short_votes"])
        t_hv = max(0, len(tcn["rows"]) - t_lv - t_sv)
        t_pl_f = float(tcn["p_long_avg"]) * 100.0
        self.lbl_tcn_votes.setText(f"{t_lv}L | {t_sv}S | {t_hv}H")
        t_col = "#389b5c" if (t_lv > t_sv or t_pl_f >= 52.0) else ("#b84040" if (t_sv > t_lv or t_pl_f <= 48.0) else "#4a525d")
        t_val = max(55, int(round(t_pl_f))) if t_col == "#389b5c" else (max(55, int(round(100.0 - t_pl_f))) if t_col == "#b84040" else int(round(t_pl_f)))
        self.bar_tcn_conf.setValue(t_val)
        self.bar_tcn_conf.setFormat(f"LGBM ({t_lv}L | {t_sv}S | {t_hv}H) — L:{t_pl_f:.1f}% | S:{100.0 - t_pl_f:.1f}%")
        self.bar_tcn_conf.setStyleSheet(
            f"QProgressBar {{ background-color: #131517; border: 1px solid {t_col}; border-radius: 3px; "
            f"text-align: center; color: #f8fafc; font-size: 9px; font-weight: bold; }} "
            f"QProgressBar::chunk {{ background-color: {t_col}; border-radius: 2px; }}"
        )
        ts_s_pct = float(tcn.get("ts_short_p", 0.5) or 0.5) * 100.0
        ts_m_pct = float(tcn.get("ts_med_p", 0.5) or 0.5) * 100.0
        self.lbl_tcn_curve.setText(f"{tcn['curve_text']}  ·  TS Röv:{ts_s_pct:.0f}% / Köz:{ts_m_pct:.0f}%")
        self.lbl_tcn_curve.setStyleSheet(f"color: {tcn['curve_col']}; font-size: 10px; font-weight: bold;")

        lv = res["levels"]
        ab_txt = (
            "<b style='color:#4ade80;'>ENGEDVE</b>"
            if res["chop_gate"]["ab_allowed"]
            else "<b style='color:#facc15;'>TILTÓDVA (csapkodás)</b>"
        )
        hs = self._last_wm_status.get("hybrid_shield") or {}
        hs_badge = str(hs.get("state_badge", "⚪ Pajzs: —"))
        hs_px = float(hs.get("pending_px", 0.0) or 0.0)
        hs_reason = str(hs.get("reason", "") or "")
        hs_line = f"{hs_badge} @ <b>{hs_px:,.1f}</b> ({hs_reason})" if hs_px > 0 else f"{hs_badge} ({hs_reason})"
        self.lbl_levels.setText(
            f"• Visszahúzás (-0.25×ATR = <b>-${lv['pb_pts']:.0f}</b>): BUY≤<b>{lv['pb_buy_px']:,.1f}</b> | SELL≥<b>{lv['pb_sell_px']:,.1f}</b><br>"
            f"• A/B korai ráépítés: {ab_txt} (A:+${lv['pat_a_pts']:.0f}/{lv['pat_a_sec']}s, B:-${lv['pat_b_dip_pts']:.0f}→0/{lv['pat_b_sec']}s)<br>"
            f"• C korai vágás: <b>-${lv['pat_c_pts']:.0f} @ {lv['pat_c_sec']//60}p</b> | Végső hátvéd: <b>-${lv['rear_guard_pts']:.0f}</b> ($1.80 @0.01)<br>"
            f"• Hibrid Pajzs–Légzsák: <b>{hs_line}</b>"
        )

        # Column 3: Causal SMC (+1..+5m) + Structure + Zones
        smc = res["smc"]
        for rw, row in zip(self.rows_smc, smc["rows"]):
            rw.update_values(row["signal"], row["p_long"], row["p_short"], row["tag"])
        for rw, row in zip(self.rows_smc_struct, smc["struct_rows"]):
            rw.update_values(row["signal"], row["p_long"], row["p_short"], row["tag"])
        s_lv, s_sv = int(smc["long_votes"]), int(smc["short_votes"])
        s_hv = max(0, len(smc["rows"]) - s_lv - s_sv)
        s_pl_f = float(smc["p_long_avg"]) * 100.0
        s_col = "#389b5c" if (s_lv > s_sv or s_pl_f >= 52.0) else ("#b84040" if (s_sv > s_lv or s_pl_f <= 48.0) else "#4a525d")
        s_val = max(55, int(round(s_pl_f))) if s_col == "#389b5c" else (max(55, int(round(100.0 - s_pl_f))) if s_col == "#b84040" else int(round(s_pl_f)))
        self.bar_smc_conf.setValue(s_val)
        self.bar_smc_conf.setFormat(f"SMC ({s_lv}L | {s_sv}S | {s_hv}H) — L:{s_pl_f:.1f}% | S:{100.0 - s_pl_f:.1f}%")
        self.bar_smc_conf.setStyleSheet(
            f"QProgressBar {{ background-color: #131517; border: 1px solid {s_col}; border-radius: 3px; "
            f"text-align: center; color: #f8fafc; font-size: 9px; font-weight: bold; }} "
            f"QProgressBar::chunk {{ background-color: {s_col}; border-radius: 2px; }}"
        )

        cons = res["consensus"]
        if cons == "AGREE_BUY":
            self.lbl_sync_badge.setText("✅ EGYETÉRTÉS BUY")
            self.lbl_sync_badge.setStyleSheet("background-color:#14281b;color:#86efac;border:1px solid #389b5c;padding:1px 6px;border-radius:3px;font-size:9px;font-weight:bold;")
            bot_badge, bot_qss = "🟢 LGBM+SMC BUY", "background-color:#14281b;color:#86efac;border:1px solid #389b5c;padding:1px 8px;border-radius:3px;font-size:10px;font-weight:bold;"
        elif cons == "AGREE_SELL":
            self.lbl_sync_badge.setText("✅ EGYETÉRTÉS SELL")
            self.lbl_sync_badge.setStyleSheet("background-color:#2c1619;color:#fca5a5;border:1px solid #b84040;padding:1px 6px;border-radius:3px;font-size:9px;font-weight:bold;")
            bot_badge, bot_qss = "🔴 LGBM+SMC SELL", "background-color:#2c1619;color:#fca5a5;border:1px solid #b84040;padding:1px 8px;border-radius:3px;font-size:10px;font-weight:bold;"
        elif cons == "CONFLICT_VETO":
            self.lbl_sync_badge.setText("⚠️ ELLENTMONDÁS")
            self.lbl_sync_badge.setStyleSheet("background-color:#3a1a1a;color:#fde047;border:1px solid #b36224;padding:1px 6px;border-radius:3px;font-size:9px;font-weight:bold;")
            bot_badge, bot_qss = "⚠️ VÉTÓ (ELLENTMONDÁS)", "background-color:#2b2112;color:#fde047;border:1px solid #b36224;padding:1px 8px;border-radius:3px;font-size:10px;font-weight:bold;"
        elif cons == "PARTIAL":
            self.lbl_sync_badge.setText("🟡 FÉLOLDALAS")
            self.lbl_sync_badge.setStyleSheet("background-color:#26292c;color:#cbd5e1;border:1px solid #4d545b;padding:1px 6px;border-radius:3px;font-size:9px;font-weight:bold;")
            bot_badge, bot_qss = "🟡 FÉLOLDALAS", "background-color:#26292c;color:#cbd5e1;padding:1px 8px;border-radius:3px;font-size:10px;font-weight:bold;"
        else:
            self.lbl_sync_badge.setText("⚪ SEMLEGES")
            self.lbl_sync_badge.setStyleSheet("background-color:#26292c;color:#94a3b8;border:1px solid #4d545b;padding:1px 6px;border-radius:3px;font-size:9px;font-weight:bold;")
            bot_badge, bot_qss = "⚪ KIVÁRÁS", "background-color:#26292c;color:#94a3b8;padding:1px 8px;border-radius:3px;font-size:10px;font-weight:bold;"

        z = smc["zones"]
        b_tf_tag = " (1m)" if z.get("bull_tf") == "1m" else ""
        s_tf_tag = " (1m)" if z.get("bear_tf") == "1m" else ""
        b_z = (
            f"<b>{z['bull_bot']:,.0f}–{z['bull_top']:,.0f}</b>{b_tf_tag} ({z['bull_dist_pts']:+.0f}$ / {z['bull_dist_atr']:.1f}A, {z['bull_touches']}× érint.)"
            if np.isfinite(z["bull_bot"]) and np.isfinite(z["bull_top"]) else "nincs friss aktív"
        )
        s_z = (
            f"<b>{z['bear_bot']:,.0f}–{z['bear_top']:,.0f}</b>{s_tf_tag} ({z['bear_dist_pts']:+.0f}$ / {z['bear_dist_atr']:.1f}A, {z['bear_touches']}× érint.)"
            if np.isfinite(z["bear_bot"]) and np.isfinite(z["bear_top"]) else "nincs friss aktív"
        )
        ev_tags: List[str] = []
        if z["wick_rej_bull"]:
            ev_tags.append("<b style='color:#4ade80;'>🟢 Alsó kanóc-elutasítás</b>")
        if z["wick_rej_bear"]:
            ev_tags.append("<b style='color:#f87171;'>🔴 Felső kanóc-elutasítás</b>")
        if z["sweep_rec_bull"]:
            ev_tags.append("<b style='color:#4ade80;'>⚡ Bull söprés+visszafoglalás</b>")
        if z["sweep_rec_bear"]:
            ev_tags.append("<b style='color:#f87171;'>⚡ Bear söprés+visszafoglalás</b>")
        ev_line = " | ".join(ev_tags) if ev_tags else "nincs friss söprés / elutasítás"
        self.lbl_zones.setText(
            f"🟢 Támasz OB/FVG: {b_z}<br>"
            f"🔴 Ellen. OB/FVG: {s_z}<br>"
            f"📏 PDH:{z['pdh_dist_atr']:+.1f}A | PDL:{z['pdl_dist_atr']:+.1f}A | Ázsia H/L:{z['asia_h_dist_atr']:+.1f}/{z['asia_l_dist_atr']:+.1f}A<br>"
            f"🔎 Reakció: {ev_line}"
        )

        # Column 4: PatchTST + iTransformer (+1..+10m, 60m 1m micro) + 3/3 Super-Consensus + C4 Path-Safety
        patch_res = res.get("patch_itf") or {}
        p_rows = list(patch_res.get("rows") or [])
        if len(p_rows) == len(self.rows_patch):
            for rw, row in zip(self.rows_patch, p_rows):
                rw.update_values(row["signal"], row["p_long"], row["p_short"], row["tag"])
            p_lv = int(patch_res.get("long_votes", 0) or 0)
            p_sv = int(patch_res.get("short_votes", 0) or 0)
            p_hv = max(0, len(p_rows) - p_lv - p_sv)
            p_pl_f = float(patch_res.get("p_long_avg", 0.5) or 0.5) * 100.0
            self.lbl_patch_votes.setText(f"{p_lv}L | {p_sv}S | {p_hv}H")
            p_col = "#389b5c" if (p_lv > p_sv or p_pl_f >= 52.0) else ("#b84040" if (p_sv > p_lv or p_pl_f <= 48.0) else "#4a525d")
            p_val = max(55, int(round(p_pl_f))) if p_col == "#389b5c" else (max(55, int(round(100.0 - p_pl_f))) if p_col == "#b84040" else int(round(p_pl_f)))
            self.bar_patch_conf.setValue(p_val)
            self.bar_patch_conf.setFormat(f"Patch ({p_lv}L | {p_sv}S | {p_hv}H) — L:{p_pl_f:.1f}% | S:{100.0 - p_pl_f:.1f}%")
            self.bar_patch_conf.setStyleSheet(_pb_qss("#131517", p_col, "#f8fafc", p_col))
            p_ctext = str(patch_res.get("curve_text", "—") or "—")
            p_ccol = str(patch_res.get("curve_col", "#cbd5e1") or "#cbd5e1")
            self.lbl_patch_curve.setText(p_ctext)
            self.lbl_patch_curve.setStyleSheet(f"color: {p_ccol}; font-size: 10px; font-weight: bold;")

        cons3 = res.get("consensus_3way")
        def _dir_tag(d: int) -> str:
            return "BUY" if d == 1 else ("SELL" if d == -1 else "SEMLEG")

        if isinstance(cons3, dict) and cons3.get("code"):
            c3_code = str(cons3["code"])
            c3_badge = str(cons3.get("badge", "⚪ 0/3 SEMLEGES"))
            c3_desc = str(cons3.get("desc", ""))
            if c3_code == "SUPER_BUY":
                c3_qss = "background-color:#14281b;color:#86efac;border:1.5px solid #4ade80;padding:1px 6px;border-radius:3px;font-size:9px;font-weight:bold;"
                bot_badge, bot_qss = c3_badge, "background-color:#14281b;color:#86efac;border:1.5px solid #4ade80;padding:1px 8px;border-radius:3px;font-size:10px;font-weight:bold;"
            elif c3_code == "SUPER_SELL":
                c3_qss = "background-color:#2c1619;color:#fca5a5;border:1.5px solid #f87171;padding:1px 6px;border-radius:3px;font-size:9px;font-weight:bold;"
                bot_badge, bot_qss = c3_badge, "background-color:#2c1619;color:#fca5a5;border:1.5px solid #f87171;padding:1px 8px;border-radius:3px;font-size:10px;font-weight:bold;"
            elif c3_code == "CONFLICT_VETO":
                c3_qss = "background-color:#3a1a1a;color:#fde047;border:1.5px solid #b36224;padding:1px 6px;border-radius:3px;font-size:9px;font-weight:bold;"
                bot_badge, bot_qss = "⚠️ VÉTÓ (ELLENTMONDÁS)", "background-color:#2b2112;color:#fde047;border:1px solid #b36224;padding:1px 8px;border-radius:3px;font-size:10px;font-weight:bold;"
            elif c3_code in ("AGREE_2OF3_BUY", "AGREE_2OF3_SELL"):
                c3_qss = "background-color:#2b2112;color:#fde047;border:1px solid #d4882c;padding:1px 6px;border-radius:3px;font-size:9px;font-weight:bold;"
                bot_badge, bot_qss = c3_badge, "background-color:#2b2112;color:#fde047;border:1px solid #d4882c;padding:1px 8px;border-radius:3px;font-size:10px;font-weight:bold;"
            else:
                c3_qss = "background-color:#26292c;color:#cbd5e1;border:1px solid #4d545b;padding:1px 6px;border-radius:3px;font-size:9px;font-weight:bold;"
                bot_badge, bot_qss = c3_badge, "background-color:#26292c;color:#cbd5e1;padding:1px 8px;border-radius:3px;font-size:10px;font-weight:bold;"
            self.lbl_super3_badge.setText(c3_badge)
            self.lbl_super3_badge.setStyleSheet(c3_qss)
            self.lbl_super3_detail.setText(
                f"LGBM:{_dir_tag(int(cons3.get('t_dir', 0)))} | SMC:{_dir_tag(int(cons3.get('s_dir', 0)))} | Patch:{_dir_tag(int(cons3.get('p_dir', 0)))}\n{c3_desc}"
            )

        c4 = res.get("c4_path") or {}
        c4_badge = str(c4.get("badge", "⚪ C4 SEMLEGES"))
        c4_p_avg = float(c4.get("p_tb_avg", 0.5) or 0.5) * 100.0
        c4_dir = int(c4.get("dir", 0) or 0)
        c4_opp = bool(c4.get("opposes_consensus", False))
        c4_lbl = str(c4.get("label", "Kiegyenlített út (50/50)") or "—")
        if c4_opp:
            c4_bg, c4_brd, c4_fg, c4_chk = "#3a1216", "#ef4444", "#fecaca", "#b84040"
        elif c4_dir == 1:
            c4_bg, c4_brd, c4_fg, c4_chk = "#122419", "#2d7a46", "#bbf7d0", "#389b5c"
        elif c4_dir == -1:
            c4_bg, c4_brd, c4_fg, c4_chk = "#2b1618", "#b84040", "#fecaca", "#b84040"
        else:
            c4_bg, c4_brd, c4_fg, c4_chk = "#1c1f24", "#4b5563", "#cbd5e1", "#64748b"
        self.lbl_c4_badge.setText(c4_badge)
        self.lbl_c4_badge.setStyleSheet(
            f"background-color:{c4_bg};color:{c4_fg};border:1px solid {c4_brd};"
            "padding:1px 6px;border-radius:3px;font-size:9px;font-weight:bold;"
        )
        c4_val = int(round(np.clip(c4_p_avg if c4_dir >= 0 else 100.0 - c4_p_avg, 10, 100)))
        self.bar_c4_path.setValue(c4_val)
        self.bar_c4_path.setFormat(f"{c4_lbl} (L:{c4_p_avg:.1f}% | S:{100.0 - c4_p_avg:.1f}%)")
        self.bar_c4_path.setStyleSheet(_pb_qss(c4_bg, c4_brd, c4_fg, c4_chk))
        if c4.get("ready"):
            self.lbl_c4_detail.setText(
                f"+1p:{float(c4['p_tb_1m'])*100:.1f}% | +3p:{float(c4['p_tb_3m'])*100:.1f}% | +5p:{float(c4['p_tb_5m'])*100:.1f}%"
            )
        else:
            self.lbl_c4_detail.setText("+1p: — | +3p: — | +5p: —")

        # Bottom Synthesis Box
        self.lbl_lat.setText(f"Inferencia: {res['latency_ms']:.1f} ms ({self.device.upper()})")
        self.lbl_bot_badge.setText(bot_badge)
        self.lbl_bot_badge.setStyleSheet(bot_qss)
        wm_m = str(self._last_wm_status.get("mode", "ki")).upper()
        wm_pnl = float(self._last_wm_status.get("daily_realized_usd", 0.0) or 0.0)
        wm_tr = int(self._last_wm_status.get("daily_trades", 0) or 0)
        hs = self._last_wm_status.get("hybrid_shield") or {}
        hs_badge = str(hs.get("state_badge", "⚪ Pajzs: —"))
        hs_px = float(hs.get("pending_px", 0.0) or 0.0)
        hs_lot = float(hs.get("lot", 0.01) or 0.01)
        hs_rsn = str(hs.get("reason", "") or "")
        hs_sum = f"{hs_badge} | {hs_lot:.2f} lot @ <b>{hs_px:,.1f}</b> ({hs_rsn})" if hs_px > 0 else f"{hs_badge} ({hs_rsn})"
        lt = self._last_wm_status.get("live_tactic") or {}
        lt_lbl = str(lt.get("tactic_label", "—"))
        lt_act = str(lt.get("last_action", "—"))
        lt_imp = float(lt.get("last_impulse", 0.0) or 0.0)
        lt_onl = int(lt.get("online_cfr_samples", 0) or 0)
        lt_w = lt.get("online_cfr_weights") or []
        lt_w_txt = f"W/H/M/R={lt_w[0]:.2f}/{lt_w[1]:.2f}/{lt_w[2]:.2f}/{lt_w[3]:.2f}" if len(lt_w) == 4 else "—"
        sg_txt = str((res.get("self_guard") or {}).get("summary", "") or "")
        sg_line = f"<br>{sg_txt}" if sg_txt else ""
        self.txt_summary.setHtml(
            f"<b>1. Összhang:</b> {bot_badge} | C4: <b>{c4_badge}</b> | LGBM görbe: <span style='color:{tcn['curve_col']};'>{tcn['curve_text']}</span><br>"
            f"<b>2. Élő 15s Taktika:</b> <b>{lt_lbl}</b> | Akció: <b>{lt_act}</b> (imp:{lt_imp:+.2f}) | Jelen CFR+ ({lt_onl} minta): <b>{lt_w_txt}</b><br>"
            f"<b>3. Wingman:</b> {wm_m} | Napi segéd: <b>${wm_pnl:+.2f}</b> ({wm_tr} kötés) | "
            f"Kézi (szent): <b>{self._manual_count} db</b> | Segéd: <b>{self._wing_count} db</b><br>"
            f"<b>4. Hibrid Pajzs–Légzsák:</b> {hs_sum}{sg_line}"
        )

    def _refresh_external_state(self):
        """Read-only polling of Wingman Academy status JSON + Deep-L2 SIGINT JSON."""
        # 1. Wingman status
        if WINGMAN_STATUS_PATH.exists():
            try:
                st = json.loads(WINGMAN_STATUS_PATH.read_text(encoding="utf-8"))
                self._last_wm_status = st
                self._owned_tickets = {int(t) for t in (st.get("owned_tickets") or [])}
                self._manual_alert = str(st.get("manual_alert", "") or "")
                mode = str(st.get("mode", "off"))
                lbl_map = {
                    "demo_wingman": ("🛡️ WINGMAN: DEMO", "#14281b", "#86efac", "#389b5c"),
                    "demo_exam": ("🧪 WINGMAN: VIZSGA", "#162438", "#93c5fd", "#3b82f6"),
                    "paper": ("👁️ WINGMAN: PAPÍR", "#26292c", "#e2e8f0", "#64748b"),
                }
                txt, bg, fg, brd = lbl_map.get(mode, ("⚪ WINGMAN: KI", "#26292c", "#94a3b8", "#4d545b"))
                self.lbl_wm_mode.setText(txt)
                self.lbl_wm_mode.setStyleSheet(
                    f"background-color: {bg}; color: {fg}; border: 1px solid {brd}; "
                    "border-radius: 3px; padding: 2px 6px; font-size: 10px; font-weight: bold;"
                )
            except Exception:
                pass
        else:
            self.lbl_wm_mode.setText("⚪ WINGMAN: KI")

        # 2. Deep-L2 Orderbook DOM
        sig = None
        if SIGINT_PATH.exists():
            try:
                sig = json.loads(SIGINT_PATH.read_text(encoding="utf-8"))
            except Exception:
                sig = None
        self.apply_orderbook_snapshot(sig)

    def apply_orderbook_snapshot(self, sig: Optional[Dict[str, Any]]):
        """Updates Column 4 Deep-L2 Orderbook DOM from SIGINT JSON snapshot."""
        now_ts = time.time()
        if not sig or float(sig.get("futures_mid", 0.0) or 0.0) <= 100.0:
            self.lbl_ob_exch.setText("Nincs friss élő L2 könyv adat.")
            self.lbl_ob_verdict.setText("⚪ Várakozás az élő tőzsdei L2 adatfolyamra...")
            self.lbl_ob_trap.setText("⚪ NINCS L2")
            return

        age_s = max(0.0, now_ts - float(sig.get("ts", now_ts) or now_ts))
        ex_n = int(sig.get("exchanges_live", 0) or 0)
        tot_lv = int(sig.get("binance_lvls", 0) or 0) + int(sig.get("bybit_lvls", 0) or 0) + int(sig.get("okx_lvls", 0) or 0)
        fut_m = float(sig.get("futures_mid", 0.0) or 0.0)
        ic_m = float(sig.get("ic_mid", 0.0) or 0.0)
        ref_mid = ic_m if ic_m > 100.0 else fut_m
        ic_spr = float(sig.get("ic_spread", 0.0) or 0.0)
        bas_u = float(sig.get("basis_usd", 0.0) or 0.0)
        self.lbl_ob_exch.setText(
            f"<b>{ex_n} tőzsde</b> | {tot_lv} szint | Fut:{fut_m:,.1f} | Bázis:<b>{bas_u:+.1f}$</b> ({age_s:.0f}s)"
        )

        db = max(0.0, float(sig.get("deep_bid_btc_500", 0.0) or 0.0))
        da = max(0.0, float(sig.get("deep_ask_btc_500", 0.0) or 0.0))
        diff_btc = db - da
        imb500 = diff_btc / max(1.0, db + da + 1.0)
        o0 = float(sig.get("obi_0_25", 0.0) or 0.0)
        o150 = float(sig.get("obi_150_500", 0.0) or 0.0)
        spf = float(sig.get("spoof_pull_score", 0.0) or 0.0)
        abss = float(sig.get("absorption_score", 0.0) or 0.0)
        wa_u = float(sig.get("whale_ask_usd", 0.0) or 0.0)
        wb_u = float(sig.get("whale_bid_usd", 0.0) or 0.0)
        if (self._prev_whale_ask_usd >= 15e6 and 0.0 < wa_u <= 0.55 * self._prev_whale_ask_usd) or (
            self._prev_whale_bid_usd >= 15e6 and 0.0 < wb_u <= 0.55 * self._prev_whale_bid_usd
        ):
            self._local_wall_pull_until = now_ts + 15.0
        self._prev_whale_ask_usd = wa_u
        self._prev_whale_bid_usd = wb_u
        pull_rem = max(0.0, self._local_wall_pull_until - now_ts)

        if pull_rem > 0:
            self.lbl_ob_trap.setText(f"⏳ FAL ELRÁNT ({int(round(pull_rem))}s)")
            self.lbl_ob_trap.setStyleSheet("background-color:#3a1a2e;color:#f9a8d4;border:1px solid #ec4899;padding:1px 6px;border-radius:3px;font-size:9px;font-weight:bold;")
            v_col, v_txt = "#f9a8d4", "⏳ Hirtelen eltűnt egy nagy fal — ne ugorj utána!"
        elif abs(spf) >= 0.35:
            self.lbl_ob_trap.setText("🚨 SPOOF VÉTÓ")
            self.lbl_ob_trap.setStyleSheet("background-color:#3a1a1a;color:#fca5a5;border:1px solid #ef4444;padding:1px 6px;border-radius:3px;font-size:9px;font-weight:bold;")
            v_col, v_txt = "#fca5a5", f"🚨 Kamu ajánlat gyanú ({spf:+.2f}) — vigyázz!"
        elif abs(o0 - o150) >= 0.35 or abs(abss) >= 0.35:
            self.lbl_ob_trap.setText("⚠️ SEKÉLY≠MÉLY")
            self.lbl_ob_trap.setStyleSheet("background-color:#3b2a1a;color:#fde047;border:1px solid #f59e0b;padding:1px 6px;border-radius:3px;font-size:9px;font-weight:bold;")
            v_col, v_txt = "#fde047", f"⚠️ A közeli és mély könyv ellentmond ({diff_btc:+.0f}B)."
        else:
            self.lbl_ob_trap.setText("✅ TISZTA")
            self.lbl_ob_trap.setStyleSheet("background-color:#142a1b;color:#86efac;border:1px solid #22c55e;padding:1px 6px;border-radius:3px;font-size:9px;font-weight:bold;")
            if imb500 >= 0.14 or diff_btc >= 60.0:
                v_col, v_txt = "#4ade80", f"🟢 Vevői túlsúly alul (+{diff_btc:.0f} BTC / $500) — támasz."
            elif imb500 <= -0.14 or diff_btc <= -60.0:
                v_col, v_txt = "#f87171", f"🔴 Eladói falak fent ({diff_btc:+.0f} BTC / $500) — ellenállás."
            else:
                v_col, v_txt = "#cbd5e1", f"⚖️ Kiegyensúlyozott könyv ({diff_btc:+.0f} BTC / $500)."
        self.lbl_ob_verdict.setText(v_txt)
        self.lbl_ob_verdict.setStyleSheet(f"color:{v_col};font-size:10px;font-weight:bold;")

        ladder = sig.get("dom_ladder") or {}
        asks = list(ladder.get("asks") or [])[:5]
        bids = list(ladder.get("bids") or [])[:5]
        max_btc = max([float(x.get("btc", 0.0) or 0.0) for x in (asks + bids)] + [1.0])
        for i, rw in enumerate(self.ob_ask_rows):
            it = asks[i] if i < len(asks) else {"band": "—", "lo": 0, "hi": 0, "btc": 0.0, "usd_m": 0.0}
            bv = float(it.get("btc", 0.0) or 0.0)
            pct = int(round(100.0 * bv / max_btc))
            rw.set_data(str(it.get("band", "—")), int(it.get("lo", 0) or 0), int(it.get("hi", 0) or 0), bv, float(it.get("usd_m", 0.0) or 0.0), pct, is_wall=(pct >= 75))
        for i, rw in enumerate(self.ob_bid_rows):
            it = bids[i] if i < len(bids) else {"band": "—", "lo": 0, "hi": 0, "btc": 0.0, "usd_m": 0.0}
            bv = float(it.get("btc", 0.0) or 0.0)
            pct = int(round(100.0 * bv / max_btc))
            rw.set_data(str(it.get("band", "—")), int(it.get("lo", 0) or 0), int(it.get("hi", 0) or 0), bv, float(it.get("usd_m", 0.0) or 0.0), pct, is_wall=(pct >= 75))
        self.lbl_ob_mid.setText(f"══ IC:{ref_mid:,.1f} | Spr:${ic_spr:.1f} | B/A:{db:.0f}/{da:.0f}B ══")

        bw = list(ladder.get("top_bid_walls") or [])[:3]
        aw = list(ladder.get("top_ask_walls") or [])[:3]
        self.lbl_bid_walls.setText(
            "<br>".join(["🟢 <b>VEVŐI FALAK</b>"] + [f"• <b>{w['px']}</b> (-${w['dist']}) ${w['usd_m']:.1f}M" for w in bw])
        )
        self.lbl_ask_walls.setText(
            "<br>".join(["🔴 <b>ELADÓI FALAK</b>"] + [f"• <b>{w['px']}</b> (+${w['dist']}) ${w['usd_m']:.1f}M" for w in aw])
        )
        cvd5 = float(sig.get("cvd_5s_btc", 0.0) or 0.0)
        cvd15 = float(sig.get("cvd_15s_btc", 0.0) or 0.0)
        cvd60 = float(sig.get("cvd_60s_btc", 0.0) or 0.0)
        lqs = float(sig.get("liq_short_30s_usd", 0.0) or 0.0) / 1e3
        lql = float(sig.get("liq_long_30s_usd", 0.0) or 0.0) / 1e3
        self.lbl_ob_flow.setText(f"CVD 5/15/60s: <b>{cvd5:+.1f}/{cvd15:+.1f}/{cvd60:+.1f}B</b> | Liq30s S/L: <b>${lqs:.0f}k/${lql:.0f}k</b>")
        self.lbl_ob_metrics.setText(f"OBI(0-25/150-500): <b>{o0:+.2f}/{o150:+.2f}</b> | Spoof:<b>{spf:+.2f}</b> | Abs:<b>{abss:+.2f}</b>")

    def closeEvent(self, event):
        self.state_timer.stop()
        if self.eval_worker is not None:
            self.eval_worker.stop()
        if self.worker is not None:
            self.worker.stop()
        event.accept()


def main():
    parser = argparse.ArgumentParser(description="Wingman Academy Radar Panel (Read-Only)")
    parser.add_argument("--symbol", default="BTCUSD")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args, _ = parser.parse_known_args()

    app = QApplication(sys.argv)
    win = AcademyRadarWindow(symbol=args.symbol, device=args.device, start_workers=True)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
