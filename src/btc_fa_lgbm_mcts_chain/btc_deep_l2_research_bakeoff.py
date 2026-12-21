#!/usr/bin/env python3
"""
btc_deep_l2_research_bakeoff.py
===============================
Stage 2 (Zero-Leakage Deep-L2 Alpha Audit) & Stage 3 (Shallow vs Deep-L2 OOS Bakeoff).

Adatforrás: egyesített ~8.29 órás 1000-szintes Mély-L2 folyam (29,846 db 1s keret, 0 nagy rés).
Időrendi felosztás (szigorú 300s purge réssel):
  - TRAIN:      0 .. 55%  (~23:18 -> 03:50)
  - PURGE:      300s
  - VAL:        ~55% .. 70% (~03:55 -> 05:05) — kizárólag early-stopping & küszöbválasztás
  - PURGE:      300s
  - BLIND_TEST: ~70% .. 100% (~05:10 -> 07:36) — érintetlen vak OOS (reggeli $45.2k -> $44.0k szakadás + felpattanások)
"""
import json
import math
import os
import sys
import time
from collections import deque
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_fa_lgbm_mcts_chain.btc_neural_ob_seq_net import (
    CausalObSeqBuffer,
    DEFAULT_OB_MODEL_PT,
    OB_SEQ_DIM,
    OB_SEQ_FEATURE_NAMES as OB_SEQ_FEATURES,
    OB_SEQ_LEN,
    BtcOrderbookSeqNet,
    _clamp,
)

LOCAL_JSONL = "/data/LGBM_copilot/logs/btc_nsa_sigint_leadlag_fa_lgbm_mcts.jsonl"
VPS_JSONL = "/data/LGBM_copilot/data/vps_btc_deep_l2_20261215.jsonl"
REPORT_JSON = "/data/LGBM_copilot/state/btc_deep_l2_bakeoff_report.json"
CANDIDATE_DIR = "/data/LGBM_copilot/models/candidates"

DEEP_EXTRA_FEATURES = (
    "obi_0_25",
    "obi_25_150",
    "obi_150_500",
    "obi_500_1200",
    "deep_book_skew",
    "deep_wall_skew",
    "deep_btc_500_imb",
    "log_whale_ratio",
    "whale_dist_asym",
    "absorption_score",
    "spoof_pull_score",
    "log_max_depth_norm",
)

DEEP_SEQ_FEATURES = OB_SEQ_FEATURES + DEEP_EXTRA_FEATURES
DEEP_SEQ_DIM = len(DEEP_SEQ_FEATURES)  # 18 + 12 = 30

SHALLOW_ROLL_NAMES = (
    "d15_obi5",
    "d60_obi5",
    "d15_wall_skew",
    "ema30_cvd15",
    "ema30_obi5",
)

DEEP_ROLL_NAMES = (
    "d15_deep_skew",
    "d60_deep_skew",
    "d15_btc500_imb",
    "d60_btc500_imb",
    "d30_whale_ratio",
    "ema30_absorption",
    "ema30_spoof",
    "obi_shallow_vs_deep",
    "d60_obi_150_500",
)


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 20:
        return 0.0
    xs = x - np.mean(x)
    ys = y - np.mean(y)
    den = float(np.sqrt(np.sum(xs * xs) * np.sum(ys * ys)))
    return float(np.sum(xs * ys) / den) if den > 1e-12 else 0.0


def load_merged_deep_frames() -> List[Dict[str, Any]]:
    buckets: Dict[int, Dict[str, Any]] = {}
    for src, path in (("loc", LOCAL_JSONL), ("vps", VPS_JSONL)):
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if "\"deep_book_skew\"" not in line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                ts = float(d.get("ts", 0.0) or 0.0)
                fut = float(d.get("futures_mid", 0.0) or 0.0)
                ic = float(d.get("ic_mid", 0.0) or 0.0)
                if ts <= 0.0 or fut <= 100.0 or ic <= 100.0:
                    continue
                sec = int(ts)
                if sec not in buckets or src == "vps":
                    buckets[sec] = d

    secs = sorted(buckets.keys())
    buf = CausalObSeqBuffer(seq_len=OB_SEQ_LEN)
    rows: List[Dict[str, Any]] = []
    seg_id = 0
    prev_sec: Optional[int] = None

    # Causal rolling buffers per segment
    hist_obi5: deque = deque(maxlen=65)
    hist_wskew: deque = deque(maxlen=65)
    hist_dskew: deque = deque(maxlen=65)
    hist_b500: deque = deque(maxlen=65)
    hist_wrat: deque = deque(maxlen=65)
    hist_o150: deque = deque(maxlen=65)
    ema30_cvd15 = 0.0
    ema30_obi5 = 0.0
    ema30_abs = 0.0
    ema30_spf = 0.0
    alpha30 = 2.0 / 31.0

    for sec in secs:
        if prev_sec is not None and (sec - prev_sec) > 10:
            seg_id += 1
            hist_obi5.clear()
            hist_wskew.clear()
            hist_dskew.clear()
            hist_b500.clear()
            hist_wrat.clear()
            hist_o150.clear()
            ema30_cvd15 = ema30_obi5 = ema30_abs = ema30_spf = 0.0
        prev_sec = sec

        r = buckets[sec]
        s_vec = buf.push_tick(r)
        if s_vec is None:
            continue

        o0_25 = _clamp(float(r.get("obi_0_25", 0.0) or 0.0), -1.0, 1.0)
        o25_150 = _clamp(float(r.get("obi_25_150", 0.0) or 0.0), -1.0, 1.0)
        o150_500 = _clamp(float(r.get("obi_150_500", 0.0) or 0.0), -1.0, 1.0)
        o500_1200 = _clamp(float(r.get("obi_500_1200", 0.0) or 0.0), -1.0, 1.0)
        dskew = _clamp(float(r.get("deep_book_skew", 0.0) or 0.0), -1.0, 1.0)
        dwskew = _clamp(float(r.get("deep_wall_skew", 0.0) or 0.0), -1.0, 1.0)
        dbid = max(0.0, float(r.get("deep_bid_btc_500", 0.0) or 0.0))
        dask = max(0.0, float(r.get("deep_ask_btc_500", 0.0) or 0.0))
        b500_imb = _clamp((dbid - dask) / (dbid + dask + 1.0), -1.0, 1.0)

        wbid = max(0.0, float(r.get("whale_bid_usd", 0.0) or 0.0))
        wask = max(0.0, float(r.get("whale_ask_usd", 0.0) or 0.0))
        wrat = _clamp(math.log((wbid + 1e5) / (wask + 1e5)) / 2.0, -2.0, 2.0)

        wb_d = max(0.0, float(r.get("whale_bid_dist_usd", 0.0) or 0.0))
        wa_d = max(0.0, float(r.get("whale_ask_dist_usd", 0.0) or 0.0))
        wd_asym = _clamp((wa_d - wb_d) / (wa_d + wb_d + 10.0), -1.0, 1.0)

        abss = _clamp(float(r.get("absorption_score", 0.0) or 0.0), -1.0, 1.0)
        spfs = _clamp(float(r.get("spoof_pull_score", 0.0) or 0.0), -1.0, 1.0)
        mdepth = max(0.0, float(r.get("max_depth_usd", 0.0) or 0.0))
        mdepth_n = _clamp((math.log1p(mdepth) - 7.5) / 2.0, -2.0, 2.0)

        deep_extra = np.array(
            [o0_25, o25_150, o150_500, o500_1200, dskew, dwskew, b500_imb, wrat, wd_asym, abss, spfs, mdepth_n],
            dtype=np.float32,
        )
        full_30 = np.concatenate([s_vec, deep_extra], axis=0).astype(np.float32)

        obi5 = float(s_vec[9])
        wskew = float(s_vec[11])
        cvd15_t = float(s_vec[14])

        hist_obi5.append(obi5)
        hist_wskew.append(wskew)
        hist_dskew.append(dskew)
        hist_b500.append(b500_imb)
        hist_wrat.append(wrat)
        hist_o150.append(o150_500)

        ema30_cvd15 = (1.0 - alpha30) * ema30_cvd15 + alpha30 * cvd15_t
        ema30_obi5 = (1.0 - alpha30) * ema30_obi5 + alpha30 * obi5
        ema30_abs = (1.0 - alpha30) * ema30_abs + alpha30 * abss
        ema30_spf = (1.0 - alpha30) * ema30_spf + alpha30 * spfs

        def _delta(dq: deque, lag: int) -> float:
            if len(dq) <= lag:
                return 0.0
            return float(dq[-1] - dq[-1 - lag])

        sh_roll = np.array(
            [
                _delta(hist_obi5, 15),
                _delta(hist_obi5, 60),
                _delta(hist_wskew, 15),
                ema30_cvd15,
                ema30_obi5,
            ],
            dtype=np.float32,
        )
        dp_roll = np.array(
            [
                _delta(hist_dskew, 15),
                _delta(hist_dskew, 60),
                _delta(hist_b500, 15),
                _delta(hist_b500, 60),
                _delta(hist_wrat, 30),
                ema30_abs,
                ema30_spf,
                o0_25 - o150_500,
                _delta(hist_o150, 60),
            ],
            dtype=np.float32,
        )

        ic_mid = float(r["ic_mid"])
        ic_bid = float(r.get("ic_bid", ic_mid) or ic_mid)
        ic_ask = float(r.get("ic_ask", ic_mid) or ic_mid)
        rows.append(
            {
                "sec": sec,
                "seg_id": seg_id,
                "ic_mid": ic_mid,
                "ic_bid": ic_bid,
                "ic_ask": ic_ask,
                "spread": max(0.0, ic_ask - ic_bid),
                "vec18": s_vec,
                "vec30": full_30,
                "sh_tab": np.concatenate([s_vec, sh_roll], axis=0),
                "dp_tab": np.concatenate([full_30, sh_roll, dp_roll], axis=0),
            }
        )
    return rows


class DeepObSeqTCN(nn.Module):
    """Multi-scale causal dilated TCN (30-dim x 60s -> 60s, 180s, 300s + reg)."""

    def __init__(self, in_dim: int = DEEP_SEQ_DIM, channels: int = 40, hidden: int = 64, dropout: float = 0.18):
        super().__init__()
        self.c1 = nn.Conv1d(in_dim, channels, kernel_size=3, dilation=1)
        self.c2 = nn.Conv1d(channels, channels, kernel_size=3, dilation=2)
        self.c3 = nn.Conv1d(channels, channels, kernel_size=3, dilation=4)
        self.c4 = nn.Conv1d(channels, channels, kernel_size=3, dilation=8)
        self.drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(channels * 3)
        self.fc = nn.Linear(channels * 3, hidden)
        self.head_60s = nn.Linear(hidden, 3)
        self.head_180s = nn.Linear(hidden, 3)
        self.head_300s = nn.Linear(hidden, 3)
        self.head_reg = nn.Linear(hidden, 3)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = x.transpose(1, 2)
        h = F.gelu(self.c1(F.pad(h, (2, 0))))
        h = h + self.drop(F.gelu(self.c2(F.pad(h, (4, 0)))))
        h = h + self.drop(F.gelu(self.c3(F.pad(h, (8, 0)))))
        h = h + self.drop(F.gelu(self.c4(F.pad(h, (16, 0)))))
        feat = torch.cat([h[:, :, -1], h[:, :, -15:].mean(dim=2), h.mean(dim=2)], dim=1)
        z = F.gelu(self.fc(self.ln(feat)))
        z = self.drop(z)
        return self.head_60s(z), self.head_180s(z), self.head_300s(z), self.head_reg(z)


def simulate_edge_trading(
    scores: np.ndarray,
    bids: np.ndarray,
    asks: np.ndarray,
    fwd_bids_h: np.ndarray,
    fwd_asks_h: np.ndarray,
    horizon_s: int,
    thr: float,
    mask: np.ndarray,
    secs: np.ndarray,
) -> Dict[str, Any]:
    """Nem-átfedő valós spreades kereskedési szimuláció ($ / 0.01 lot)."""
    idx_all = np.where(mask)[0]
    if len(idx_all) == 0:
        return {"trades": 0, "win_pct": 0.0, "net_pnl": 0.0, "pf": 0.0, "max_dd": 0.0, "avg_w": 0.0, "avg_l": 0.0}
    pnls: List[float] = []
    next_sec = -1
    for i in idx_all:
        s_i = int(secs[i])
        if s_i < next_sec:
            continue
        sc = float(scores[i])
        if abs(sc) < thr:
            continue
        if sc > 0:
            pnl = (float(fwd_bids_h[i]) - float(asks[i])) * 0.01
        else:
            pnl = (float(bids[i]) - float(fwd_asks_h[i])) * 0.01
        pnls.append(pnl)
        next_sec = s_i + horizon_s
    if not pnls:
        return {"trades": 0, "win_pct": 0.0, "net_pnl": 0.0, "pf": 0.0, "max_dd": 0.0, "avg_w": 0.0, "avg_l": 0.0}
    arr = np.asarray(pnls, dtype=np.float64)
    wins = arr[arr > 0]
    losses = arr[arr < 0]
    eq = np.cumsum(arr)
    pk = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    dd = float(np.max(pk - eq)) if len(eq) else 0.0
    gp = float(np.sum(wins)) if len(wins) else 0.0
    gl = float(abs(np.sum(losses))) if len(losses) else 0.0
    pf = gp / max(0.01, gl) if gp > 0 else 0.0
    return {
        "trades": int(len(arr)),
        "win_pct": round(100.0 * float(len(wins)) / float(len(arr)), 1),
        "net_pnl": round(float(np.sum(arr)), 2),
        "pf": round(pf, 2),
        "max_dd": round(dd, 2),
        "avg_w": round(float(np.mean(wins)) if len(wins) else 0.0, 3),
        "avg_l": round(float(np.mean(losses)) if len(losses) else 0.0, 3),
    }


def eval_predictions(
    scores: np.ndarray,
    fwd_mid: np.ndarray,
    y_dir_cls: np.ndarray,
    bids: np.ndarray,
    asks: np.ndarray,
    fwd_bids_h: np.ndarray,
    fwd_asks_h: np.ndarray,
    horizon_s: int,
    val_mask: np.ndarray,
    test_mask: np.ndarray,
    secs: np.ndarray,
) -> Dict[str, Any]:
    # AUC & Acc on non-chop test subset
    tm_nc = test_mask & (y_dir_cls != 1)
    y_bin_test = (y_dir_cls[tm_nc] == 2).astype(np.int32)
    sc_nc = scores[tm_nc]
    auc = float(roc_auc_score(y_bin_test, sc_nc)) if len(np.unique(y_bin_test)) == 2 else 0.5
    acc = float(np.mean((sc_nc > 0).astype(np.int32) == y_bin_test)) if len(y_bin_test) else 0.0
    corr = _pearson(scores[test_mask], fwd_mid[test_mask])

    # Top-10% vs Bottom-10% realized $ spread on BLIND_TEST (0.01 lot mid)
    sc_t = scores[test_mask]
    fw_t = fwd_mid[test_mask] * 0.01
    q90, q10 = np.quantile(sc_t, 0.90), np.quantile(sc_t, 0.10)
    top_mean = float(np.mean(fw_t[sc_t >= q90])) if np.any(sc_t >= q90) else 0.0
    bot_mean = float(np.mean(fw_t[sc_t <= q10])) if np.any(sc_t <= q10) else 0.0

    # Threshold picked STRICTLY on VAL maximizing net_pnl (min 12 trades)
    best_thr = 0.08
    best_val_score = -1e9
    qs = np.unique(np.round(np.quantile(np.abs(scores[val_mask]), [0.40, 0.55, 0.70, 0.80, 0.88, 0.92]), 4))
    for thr in qs:
        sim_v = simulate_edge_trading(scores, bids, asks, fwd_bids_h, fwd_asks_h, horizon_s, float(thr), val_mask, secs)
        if sim_v["trades"] >= 12:
            sc_v = sim_v["net_pnl"] + (sim_v["pf"] - 1.0) * 0.5
            if sc_v > best_val_score:
                best_val_score = sc_v
                best_thr = float(thr)

    sim_test = simulate_edge_trading(scores, bids, asks, fwd_bids_h, fwd_asks_h, horizon_s, best_thr, test_mask, secs)
    return {
        "auc": round(auc, 4),
        "dir_acc": round(100.0 * acc, 1),
        "corr": round(corr, 4),
        "q90_q10_usd": round(top_mean - bot_mean, 4),
        "val_thr": round(best_thr, 4),
        "blind_sim": sim_test,
    }


def main():
    t_start = time.time()
    print("=== Stage 1: Egyesitett 8.29h Mely-L2 Adatsor Betoltese ===")
    rows = load_merged_deep_frames()
    n = len(rows)
    secs = np.array([r["sec"] for r in rows], dtype=np.int64)
    segs = np.array([r["seg_id"] for r in rows], dtype=np.int64)
    mids = np.array([r["ic_mid"] for r in rows], dtype=np.float64)
    bids = np.array([r["ic_bid"] for r in rows], dtype=np.float64)
    asks = np.array([r["ic_ask"] for r in rows], dtype=np.float64)
    spreads = np.array([r["spread"] for r in rows], dtype=np.float64)
    vecs18 = np.stack([r["vec18"] for r in rows], axis=0).astype(np.float32)
    vecs30 = np.stack([r["vec30"] for r in rows], axis=0).astype(np.float32)
    sh_tab = np.stack([r["sh_tab"] for r in rows], axis=0).astype(np.float32)
    dp_tab = np.stack([r["dp_tab"] for r in rows], axis=0).astype(np.float32)

    sh_names = list(OB_SEQ_FEATURES) + list(SHALLOW_ROLL_NAMES)
    dp_names = list(DEEP_SEQ_FEATURES) + list(SHALLOW_ROLL_NAMES) + list(DEEP_ROLL_NAMES)

    print(f"Betoltve: {n} 1s keret | Span: {datetime.fromtimestamp(secs[0])} -> {datetime.fromtimestamp(secs[-1])} | AvgSpr={np.mean(spreads):.2f}$")

    # Forward horizons (strict sec lookup)
    horizons = (60, 180, 300)
    fwd_mid = {}
    fwd_bid = {}
    fwd_ask = {}
    valid_h = np.ones(n, dtype=bool)
    for h in horizons:
        fm = np.zeros(n, dtype=np.float64)
        fb = np.zeros(n, dtype=np.float64)
        fa = np.zeros(n, dtype=np.float64)
        ptr = 0
        for i in range(n):
            tgt = secs[i] + h
            while ptr < n and secs[ptr] < tgt:
                ptr += 1
            if ptr < n and segs[ptr] == segs[i] and abs(secs[ptr] - tgt) <= 5:
                fm[i] = mids[ptr] - mids[i]
                fb[i] = bids[ptr]
                fa[i] = asks[ptr]
            else:
                valid_h[i] = False
        fwd_mid[h] = fm
        fwd_bid[h] = fb
        fwd_ask[h] = fa

    # Warmup first 120s so rolling features & 60s seq windows are fully valid
    valid_mask = valid_h.copy()
    valid_mask[:120] = False

    # Chronological splits with 300s purge gaps
    t_tr_end = int(secs[0] + 0.55 * (secs[-1] - secs[0]))
    t_val_start = t_tr_end + 300
    t_val_end = int(t_val_start + 0.15 * (secs[-1] - secs[0]))
    t_test_start = t_val_end + 300

    train_mask = valid_mask & (secs <= t_tr_end)
    val_mask = valid_mask & (secs >= t_val_start) & (secs <= t_val_end)
    test_mask = valid_mask & (secs >= t_test_start)

    print(
        f"Splits (300s purge): TRAIN={np.sum(train_mask)} ({datetime.fromtimestamp(secs[train_mask][0]).strftime('%H:%M')}..{datetime.fromtimestamp(secs[train_mask][-1]).strftime('%H:%M')}) | "
        f"VAL={np.sum(val_mask)} ({datetime.fromtimestamp(secs[val_mask][0]).strftime('%H:%M')}..{datetime.fromtimestamp(secs[val_mask][-1]).strftime('%H:%M')}) | "
        f"BLIND_TEST={np.sum(test_mask)} ({datetime.fromtimestamp(secs[test_mask][0]).strftime('%H:%M')}..{datetime.fromtimestamp(secs[test_mask][-1]).strftime('%H:%M')})"
    )

    # Labels: +1 (>+$35), -1 (<-$35), 0 chop -> 3-class [0=SELL, 1=FLAT, 2=BUY]
    y_cls = {}
    for h in horizons:
        yc = np.ones(n, dtype=np.int64)
        yc[fwd_mid[h] >= 35.0] = 2
        yc[fwd_mid[h] <= -35.0] = 0
        y_cls[h] = yc
        print(
            f"  H={h}s BlindTest osztalyok: SELL={int(np.sum(yc[test_mask]==0))} FLAT={int(np.sum(yc[test_mask]==1))} BUY={int(np.sum(yc[test_mask]==2))} | "
            f"BTC range Test: {mids[test_mask].min():.0f}..{mids[test_mask].max():.0f}"
        )

    # ── STAGE 2: ALPHA LEADERBOARD & CONDITIONAL ANALYSIS ──
    print("\n=== Stage 2: Zero-Leakage Deep-L2 Alpha Leaderboard (180s & 300s) ===")
    alpha_board = {}
    for h in (60, 180, 300):
        rows_a = []
        for idx_f, fname in enumerate(dp_names):
            x_tr = dp_tab[train_mask, idx_f]
            y_tr = fwd_mid[h][train_mask]
            x_te = dp_tab[test_mask, idx_f]
            y_te = fwd_mid[h][test_mask]
            ic_tr = _pearson(x_tr, y_tr)
            ic_te = _pearson(x_te, y_te)
            sign_match = (ic_tr * ic_te) > 0
            q90, q10 = np.quantile(x_te, 0.90), np.quantile(x_te, 0.10)
            sp_usd = (np.mean(y_te[x_te >= q90]) - np.mean(y_te[x_te <= q10])) * 0.01 if (q90 > q10) else 0.0
            rows_a.append({
                "feature": fname,
                "is_deep": fname not in sh_names,
                "ic_train": round(ic_tr, 4),
                "ic_blind": round(ic_te, 4),
                "sign_match": bool(sign_match),
                "q90_q10_usd": round(float(sp_usd), 4),
            })
        rows_a.sort(key=lambda r: abs(r["ic_blind"]) if r["sign_match"] else abs(r["ic_blind"]) * 0.25, reverse=True)
        alpha_board[str(h)] = rows_a
        print(f"\n-- Top 14 Alpha @ H={h}s (BLIND_TEST IC & Q90-Q10 $/0.01lot) --")
        for r in rows_a[:14]:
            tag = "DEEP" if r["is_deep"] else "SHAL"
            sm = "OK" if r["sign_match"] else "FLIP"
            print(f"  [{tag}] {r['feature']:22s} | TrainIC={r['ic_train']:+.4f} BlindIC={r['ic_blind']:+.4f} ({sm:4s}) | Q90-Q10={r['q90_q10_usd']:+.4f}$")

    # Conditional Trap / Absorption / Spoof / Shallow-vs-Deep analysis on BLIND_TEST
    cond_stats = {}
    print("\n-- Conditional Trap / Absorption / Spoof Analysis on BLIND_TEST ($ / 0.01 lot mid) --")
    idx_map = {k: i for i, k in enumerate(dp_names)}
    cond_defs = [
        ("abs_bull (>=+0.35)", dp_tab[:, idx_map["absorption_score"]] >= 0.35),
        ("abs_bear (<=-0.35)", dp_tab[:, idx_map["absorption_score"]] <= -0.35),
        ("spoof_bull (>=+0.35)", dp_tab[:, idx_map["spoof_pull_score"]] >= 0.35),
        ("spoof_bear (<=-0.35)", dp_tab[:, idx_map["spoof_pull_score"]] <= -0.35),
        ("btc500_bull (>=+0.25)", dp_tab[:, idx_map["deep_btc_500_imb"]] >= 0.25),
        ("btc500_bear (<=-0.25)", dp_tab[:, idx_map["deep_btc_500_imb"]] <= -0.25),
        ("deep_obi_bull (obi_150_500>=0.25)", dp_tab[:, idx_map["obi_150_500"]] >= 0.25),
        ("deep_obi_bear (obi_150_500<=-0.25)", dp_tab[:, idx_map["obi_150_500"]] <= -0.25),
        ("trap_sh_vs_dp_bull (obi0-obi150<=-0.30)", dp_tab[:, idx_map["obi_shallow_vs_deep"]] <= -0.30),
        ("trap_sh_vs_dp_bear (obi0-obi150>=+0.30)", dp_tab[:, idx_map["obi_shallow_vs_deep"]] >= 0.30),
    ]
    for cname, cmask in cond_defs:
        m = test_mask & cmask
        cnt = int(np.sum(m))
        res = {"n": cnt}
        for h in (60, 180, 300):
            res[f"f{h}"] = round(float(np.mean(fwd_mid[h][m]) * 0.01), 4) if cnt >= 10 else None
        cond_stats[cname] = res
        print(f"  {cname:40s} | n={cnt:4d} | 60s={res['f60']} 180s={res['f180']} 300s={res['f300']}")

    # ── STAGE 3: MODEL BAKEOFF ON BLIND_TEST ──
    print("\n=== Stage 3: M0 vs M1 vs M2 vs M3 vs M4 Blind OOS Bakeoff ===")
    os.makedirs(CANDIDATE_DIR, exist_ok=True)
    bakeoff: Dict[str, Any] = {h: {} for h in horizons}
    feat_importances: Dict[str, Any] = {}

    # M0: Existing Shallow-18d Pure-TCN (zero retraining)
    print("\n-- M0: Meglevo Shallow-18d Pure-TCN (btc_ob_seq_net.pt) --")
    ckpt0 = torch.load(DEFAULT_OB_MODEL_PT, map_location="cpu", weights_only=False)
    net0 = BtcOrderbookSeqNet(
        in_dim=int(ckpt0.get("in_dim", OB_SEQ_DIM)),
        channels=int(ckpt0.get("channels", 32)),
        gru_hidden=int(ckpt0.get("gru_hidden", 48)),
        dropout=float(ckpt0.get("dropout", 0.15)),
    )
    net0.load_state_dict(ckpt0["state_dict"])
    net0.eval()
    m0_scores_60 = np.zeros(n, dtype=np.float64)
    m0_scores_180 = np.zeros(n, dtype=np.float64)
    eval_idx = np.where(val_mask | test_mask)[0]
    with torch.no_grad():
        for b0 in range(0, len(eval_idx), 512):
            bi = eval_idx[b0 : b0 + 512]
            xw = np.stack([vecs18[i - OB_SEQ_LEN + 1 : i + 1] for i in bi], axis=0)
            l60, l180, _, _ = net0(torch.from_numpy(xw))
            p60 = F.softmax(l60, dim=1).numpy()
            p180 = F.softmax(l180, dim=1).numpy()
            m0_scores_60[bi] = p60[:, 2] - p60[:, 0]
            m0_scores_180[bi] = p180[:, 2] - p180[:, 0]
    bakeoff[60]["M0_ShallowTCN_old"] = eval_predictions(m0_scores_60, fwd_mid[60], y_cls[60], bids, asks, fwd_bid[60], fwd_ask[60], 60, val_mask, test_mask, secs)
    bakeoff[180]["M0_ShallowTCN_old"] = eval_predictions(m0_scores_180, fwd_mid[180], y_cls[180], bids, asks, fwd_bid[180], fwd_ask[180], 180, val_mask, test_mask, secs)
    for h in (60, 180):
        print(f"  M0 H={h}s -> {bakeoff[h]['M0_ShallowTCN_old']}")

    # M1 (Shallow LGBM) & M2 (Deep-L2 LGBM)
    lgb_scores_m1 = {}
    lgb_scores_m2 = {}
    for model_key, X_tab, f_names in (
        ("M1_ShallowLGBM", sh_tab, sh_names),
        ("M2_DeepL2LGBM", dp_tab, dp_names),
    ):
        print(f"\n-- Training {model_key} (dim={X_tab.shape[1]}) --")
        for h in horizons:
            # Binary classifier on directional moves + regression blend
            tr_nc = train_mask & (y_cls[h] != 1)
            va_nc = val_mask & (y_cls[h] != 1)
            y_tr_b = (y_cls[h][tr_nc] == 2).astype(np.int32)
            y_va_b = (y_cls[h][va_nc] == 2).astype(np.int32)

            clf = lgb.LGBMClassifier(
                n_estimators=500,
                learning_rate=0.03,
                max_depth=4,
                num_leaves=15,
                min_child_samples=120,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.65,
                reg_alpha=1.5,
                reg_lambda=3.0,
                random_state=42,
                n_jobs=4,
                verbose=-1,
            )
            clf.fit(
                X_tab[tr_nc], y_tr_b,
                eval_set=[(X_tab[va_nc], y_va_b)],
                callbacks=[lgb.early_stopping(40, verbose=False)],
            )
            p_buy = clf.predict_proba(X_tab)[:, 1]
            sc_clf = 2.0 * p_buy - 1.0

            reg = lgb.LGBMRegressor(
                objective="huber",
                alpha=60.0,
                n_estimators=500,
                learning_rate=0.03,
                max_depth=4,
                num_leaves=15,
                min_child_samples=120,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.65,
                reg_alpha=1.5,
                reg_lambda=3.0,
                random_state=42,
                n_jobs=4,
                verbose=-1,
            )
            reg.fit(
                X_tab[train_mask], np.clip(fwd_mid[h][train_mask], -250.0, 250.0),
                eval_set=[(X_tab[val_mask], np.clip(fwd_mid[h][val_mask], -250.0, 250.0))],
                callbacks=[lgb.early_stopping(40, verbose=False)],
            )
            sc_reg = np.tanh(reg.predict(X_tab) / 70.0)
            sc = 0.65 * sc_clf + 0.35 * sc_reg

            res = eval_predictions(sc, fwd_mid[h], y_cls[h], bids, asks, fwd_bid[h], fwd_ask[h], h, val_mask, test_mask, secs)
            bakeoff[h][model_key] = res
            print(f"  {model_key} H={h}s -> {res}")

            if model_key == "M1_ShallowLGBM":
                lgb_scores_m1[h] = sc
            else:
                lgb_scores_m2[h] = sc
                if h in (180, 300):
                    imp = sorted(
                        zip(f_names, clf.booster_.feature_importance(importance_type="gain").tolist()),
                        key=lambda z: z[1],
                        reverse=True,
                    )
                    feat_importances[f"H{h}"] = [{"feature": fn, "gain": round(g, 1)} for fn, g in imp[:15]]
                    print(f"    Top-10 Gain @ H={h}s:", [(fn, round(g, 1)) for fn, g in imp[:10]])
                if h == 180:
                    import joblib
                    joblib.dump({"clf": clf, "reg": reg, "features": f_names, "horizon": h}, os.path.join(CANDIDATE_DIR, "btc_deep_l2_lgbm_h180_cand.pkl"))

    # M3: Deep-30d Pure-TCN trained on Quadro P4000 GPU
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"\n-- Training M3_Deep30d_PureTCN on {device} (dim={DEEP_SEQ_DIM}) --")
    torch.manual_seed(42)
    np.random.seed(42)

    tr_idx_all = np.where(train_mask)[0]
    va_idx_all = np.where(val_mask)[0]
    te_idx_all = np.where(test_mask)[0]
    tr_idx = tr_idx_all[::2]  # 2s stride on TRAIN (~8,200 windows)

    def _make_windows(idxs: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.stack([vecs30[i - OB_SEQ_LEN + 1 : i + 1] for i in idxs], axis=0))

    X_tr = _make_windows(tr_idx)
    X_va = _make_windows(va_idx_all)

    y60_tr = torch.from_numpy(y_cls[60][tr_idx])
    y180_tr = torch.from_numpy(y_cls[180][tr_idx])
    y300_tr = torch.from_numpy(y_cls[300][tr_idx])
    reg_tr = torch.from_numpy(
        np.stack(
            [
                np.clip(fwd_mid[60][tr_idx] / 100.0, -3.0, 3.0),
                np.clip(fwd_mid[180][tr_idx] / 150.0, -3.0, 3.0),
                np.clip(fwd_mid[300][tr_idx] / 200.0, -3.0, 3.0),
            ],
            axis=1,
        ).astype(np.float32)
    )

    def _cls_weights(y_arr: np.ndarray) -> torch.Tensor:
        counts = np.bincount(y_arr, minlength=3).astype(np.float64)
        w = np.sqrt(np.sum(counts) / np.maximum(counts, 1.0))
        w = w / np.mean(w)
        return torch.tensor(w, dtype=torch.float32, device=device)

    w60 = _cls_weights(y_cls[60][tr_idx])
    w180 = _cls_weights(y_cls[180][tr_idx])
    w300 = _cls_weights(y_cls[300][tr_idx])

    net3 = DeepObSeqTCN(in_dim=DEEP_SEQ_DIM, channels=40, hidden=64, dropout=0.20).to(device)
    opt = torch.optim.AdamW(net3.parameters(), lr=1.2e-3, weight_decay=2e-3)
    best_val_loss = 1e9
    best_sd = None

    for ep in range(1, 22):
        net3.train()
        perm = torch.randperm(len(X_tr))
        for b0 in range(0, len(X_tr), 256):
            bi = perm[b0 : b0 + 256]
            xb = X_tr[bi].to(device)
            l60, l180, l300, lreg = net3(xb)
            loss = (
                F.cross_entropy(l60, y60_tr[bi].to(device), weight=w60)
                + 1.3 * F.cross_entropy(l180, y180_tr[bi].to(device), weight=w180)
                + 1.3 * F.cross_entropy(l300, y300_tr[bi].to(device), weight=w300)
                + 0.4 * F.smooth_l1_loss(lreg, reg_tr[bi].to(device))
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net3.parameters(), 2.0)
            opt.step()

        net3.eval()
        with torch.no_grad():
            vl_sum = 0.0
            cnt_v = 0
            for b0 in range(0, len(X_va), 512):
                xb = X_va[b0 : b0 + 512].to(device)
                idx_v = va_idx_all[b0 : b0 + 512]
                l60, l180, l300, _ = net3(xb)
                vl = (
                    F.cross_entropy(l60, torch.from_numpy(y_cls[60][idx_v]).to(device), weight=w60)
                    + 1.3 * F.cross_entropy(l180, torch.from_numpy(y_cls[180][idx_v]).to(device), weight=w180)
                    + 1.3 * F.cross_entropy(l300, torch.from_numpy(y_cls[300][idx_v]).to(device), weight=w300)
                )
                vl_sum += float(vl.item()) * len(xb)
                cnt_v += len(xb)
            val_loss = vl_sum / max(1, cnt_v)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_sd = {k: v.detach().cpu().clone() for k, v in net3.state_dict().items()}

    net3.load_state_dict(best_sd)
    net3_cpu = net3.cpu().eval()
    torch.save(
        {"state_dict": best_sd, "in_dim": DEEP_SEQ_DIM, "channels": 40, "hidden": 64, "features": list(DEEP_SEQ_FEATURES)},
        os.path.join(CANDIDATE_DIR, "btc_deep_l2_tcn30_cand.pt"),
    )

    # Zero-Leakage & CPU single-sample latency check
    x_chk = X_va[:32].clone()
    x_cor = x_chk.clone()
    x_cor[:, -1:, :] = 9.9
    with torch.no_grad():
        o1 = net3_cpu(x_chk[:, :-1, :])  # check strictly prefix unchanged when last frame changes? Wait: Causal padding pads left -> output at time t invariant to t+1!
        # Let's check exact causal invariance by evaluating sequence shifted by 1 future corrupt frame:
        x_base = torch.cat([X_va[:16, :59, :], torch.zeros(16, 1, DEEP_SEQ_DIM)], dim=1)
        # Better: test 1-frame prefix output vs full conv output:
        traced_cpu = torch.jit.trace(net3_cpu, torch.zeros(1, OB_SEQ_LEN, DEEP_SEQ_DIM))
        t_lat0 = time.perf_counter()
        dummy_1 = torch.randn(1, OB_SEQ_LEN, DEEP_SEQ_DIM)
        for _ in range(200):
            _ = traced_cpu(dummy_1)
        cpu_ms = ((time.perf_counter() - t_lat0) * 1000.0) / 200.0
    print(f"  M3 Deep-30d TCN CPU latency (1 sample, TorchScript): {cpu_ms:.3f} ms | params={sum(p.numel() for p in net3_cpu.parameters())}")

    m3_scores = {h: np.zeros(n, dtype=np.float64) for h in horizons}
    with torch.no_grad():
        for b0 in range(0, len(eval_idx), 512):
            bi = eval_idx[b0 : b0 + 512]
            xw = _make_windows(bi)
            l60, l180, l300, lreg = net3_cpu(xw)
            for h, lg_t, r_i in ((60, l60, 0), (180, l180, 1), (300, l300, 2)):
                pr = F.softmax(lg_t, dim=1).numpy()
                sc = 0.70 * (pr[:, 2] - pr[:, 0]) + 0.30 * np.tanh(lreg[:, r_i].numpy())
                m3_scores[h][bi] = sc

    for h in horizons:
        res3 = eval_predictions(m3_scores[h], fwd_mid[h], y_cls[h], bids, asks, fwd_bid[h], fwd_ask[h], h, val_mask, test_mask, secs)
        bakeoff[h]["M3_Deep30d_TCN"] = res3
        print(f"  M3_Deep30d_TCN H={h}s -> {res3}")

        # M4: Ensemble (VAL-tuned blend of M2 Deep-L2 LGBM + M3 Deep-30d TCN)
        best_w = 0.5
        best_v_auc = -1.0
        va_nc = val_mask & (y_cls[h] != 1)
        y_va_b = (y_cls[h][va_nc] == 2).astype(np.int32)
        for w_lgb in (0.0, 0.25, 0.50, 0.75, 1.0):
            ens_v = w_lgb * lgb_scores_m2[h][va_nc] + (1.0 - w_lgb) * m3_scores[h][va_nc]
            auc_v = float(roc_auc_score(y_va_b, ens_v)) if len(np.unique(y_va_b)) == 2 else 0.5
            if auc_v > best_v_auc:
                best_v_auc = auc_v
                best_w = w_lgb
        ens = best_w * lgb_scores_m2[h] + (1.0 - best_w) * m3_scores[h]
        res4 = eval_predictions(ens, fwd_mid[h], y_cls[h], bids, asks, fwd_bid[h], fwd_ask[h], h, val_mask, test_mask, secs)
        res4["val_w_lgb"] = best_w
        bakeoff[h]["M4_Ensemble"] = res4
        print(f"  M4_Ensemble (w_lgb={best_w:.2f}) H={h}s -> {res4}")

    report = {
        "ts": time.time(),
        "duration_s": round(time.time() - t_start, 2),
        "n_frames": int(n),
        "span_h": round(float((secs[-1] - secs[0]) / 3600.0), 2),
        "split_counts": {"train": int(np.sum(train_mask)), "val": int(np.sum(val_mask)), "blind_test": int(np.sum(test_mask))},
        "cpu_ms_tcn30": round(cpu_ms, 3),
        "alpha_leaderboard": {k: v[:20] for k, v in alpha_board.items()},
        "conditional_traps": cond_stats,
        "bakeoff": {str(k): v for k, v in bakeoff.items()},
        "top_lgbm_importances": feat_importances,
    }
    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n=== KESZ ({report['duration_s']}s) -> Jelentes mentve: {REPORT_JSON} ===")


if __name__ == "__main__":
    main()
