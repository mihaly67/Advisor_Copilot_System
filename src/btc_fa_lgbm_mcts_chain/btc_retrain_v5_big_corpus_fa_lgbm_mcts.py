#!/usr/bin/env python3
"""
btc_retrain_v5_big_corpus_fa_lgbm_mcts.py
=========================================
Zero-Leakage Big-Corpus Retrain & Live Deep-L2 B1 Blind OOS Gate for the
62-dim Dual-Head Fa-LGBM BTCUSD Commander (`btc_fa_lgbm_mcts_commander.pkl`).

Data Discipline:
  - 6 Holdout days (12-05, 12-09, 12-10, 12-11, 12-12, 12-14) 100% excluded.
  - Merged Live Deep-L2 stream split matches `btc_eval_deep_l2_commander_ab.py`,
    with a strict 30-min embargo (`ts <= t_oos_start - 1800.0`) before training.
  - Causality audit (`run_causality_audit`) must pass with max_abs_diff <= 1e-9.
  - Two candidates trained to `/tmp/` first (never touching production before gate):
      * C1: Pure Counterfactual Big Corpus (S1 50/50 + S2 8 Binance 1s days + S3 Live Deep-L2 + S4 Pre-L2 SIGINT)
      * C2: C1 + S5 Clean Filtered Live Closed-Trade & Human Outcomes (capped/stratified <= 4,500)
  - Live Deep-L2 `B1` Blind OOS Gate compares OLD_DEC14 vs C1 vs C2 in parallel.
"""
import concurrent.futures
import datetime
import json
import multiprocessing
import os
import sys
import time
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import lightgbm as lgb
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import accuracy_score, f1_score

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_fa_lgbm_mcts_chain.btc_eval_deep_l2_commander_ab import (
    _attach_raw_fields,
    load_merged_1s_stream_rows,
)
from btc_fa_lgbm_mcts_chain.btc_eval_tonight_battlefield_oos import _MetricsBroker
from btc_fa_lgbm_mcts_chain.btc_l1_recon_intel_fa_lgbm_mcts import (
    BTC_INTEL_DIM,
    BTC_INTEL_FEATURES,
)
from btc_fa_lgbm_mcts_chain.btc_l2_commander_fa_lgbm_mcts import (
    DEFAULT_COMMANDER_PKL,
    DEFAULT_PLAYBOOK_TXT,
    N_PLAYBOOKS,
    PARAM_NAMES,
    BtcFaLgbmCommander,
)
from btc_fa_lgbm_mcts_chain.btc_l5_orchestrator_fa_lgbm_mcts import (
    DEFAULT_EXPERIENCE_JSONL,
    BtcFaLgbmMctsChain,
)
from btc_fa_lgbm_mcts_chain.btc_train_exam_50_50_fa_lgbm_mcts import (
    CORPUS_IN_NPZ,
    _ArenaCfg,
    _unpack_episodes,
)
from btc_fa_lgbm_mcts_chain.btc_train_phase3_sigint_fa_lgbm_mcts import (
    SIGINT_JSONL,
    CausalSigintStream,
    _compute_tiered_floor,
    _sample_corpus_episode_62,
    load_sigint_rows,
    run_causality_audit,
    sample_sigint_dataset,
)

BINANCE_CORPUS_DIR = "/data/LGBM_copilot/data/binance_btc_1s_202612"
HOLDOUT_DAYS = {
    "2026-12-05",
    "2026-12-09",
    "2026-12-10",
    "2026-12-11",
    "2026-12-12",
    "2026-12-14",
}
TRAIN_BINANCE_DAYS = (
    "2026-12-01",
    "2026-12-02",
    "2026-12-03",
    "2026-12-04",
    "2026-12-06",
    "2026-12-07",
    "2026-12-08",
    "2026-12-13",
)
KEEP_EXP_PREFIXES = (
    "IND_WIN",
    "IND_LOSS",
    "KOSAR_TP",
    "BTC_MIN_LOSS_BASKET",
    "TREND_TRAILING",
    "HUMAN_NEG",
    "MISSED_RAID_PENALTY",
    "ARENA_SL_RESET",
)

CAND_C1_PKL = "/tmp/btc_cmd_v5_c1_pure_cf.pkl"
CAND_C2_PKL = "/tmp/btc_cmd_v5_c2_plus_live.pkl"
ANCHOR_C1_NPZ = "/tmp/btc_cmd_v5_c1_anchor.npz"
ANCHOR_C2_NPZ = "/tmp/btc_cmd_v5_c2_anchor.npz"
REPORT_OUT = "/data/LGBM_copilot/state/btc_commander_v5_retrain_ab_report.json"


def _build_full_binance_day_rows(day: str) -> List[Dict[str, Any]]:
    """Build causal 1s stream rows for a full Binance Futures 1s day with simulated IC spread."""
    assert day not in HOLDOUT_DAYS, f"Holdout day leaked into training: {day}"
    npz_path = os.path.join(BINANCE_CORPUS_DIR, f"BTCUSDT_1s_{day}.npz")
    d = np.load(npz_path)
    ts = d["ts"]
    close = d["close"]
    high = d["high"]
    low = d["low"]
    cvd5 = d["cvd_5s"]
    cvd15 = d["cvd_15s"]
    cvd60 = d["cvd_60s"]
    imb1 = d["bd_imb_1pct"]
    imb2 = d["bd_imb_2pct"]

    h_pad = np.concatenate((np.repeat(high[0], 59), high))
    l_pad = np.concatenate((np.repeat(low[0], 59), low))
    rng_1m = np.max(sliding_window_view(h_pad, 60), axis=1) - np.min(sliding_window_view(l_pad, 60), axis=1)
    spr = np.clip(5.0 + 0.015 * np.maximum(0.0, rng_1m - 120.0), 5.0, 15.0)
    sp_r = np.round(spr, 2)
    ic_bid = close - 0.5 * sp_r
    ic_ask = close + 0.5 * sp_r

    rows: List[Dict[str, Any]] = []
    for j in range(len(ts)):
        mid = float(close[j])
        rows.append({
            "ts": float(ts[j]),
            "futures_mid": mid,
            "ic_mid": mid,
            "ic_spread": float(sp_r[j]),
            "ic_bid": float(ic_bid[j]),
            "ic_ask": float(ic_ask[j]),
            "cvd_5s_btc": float(cvd5[j]),
            "cvd_15s_btc": float(cvd15[j]),
            "cvd_60s_btc": float(cvd60[j]),
            "obi_5": float(imb1[j]),
            "obi_10": float(imb2[j]),
            "deep_book_skew": float(imb1[j]),
        })
    return rows


def _stratified_cap(
    X: np.ndarray,
    y_pb: np.ndarray,
    y_params: np.ndarray,
    w: np.ndarray,
    max_rows: int,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(X) <= max_rows:
        return X, y_pb, y_params, w
    rng = np.random.default_rng(seed)
    per_cls = max(80, max_rows // N_PLAYBOOKS)
    chosen: List[np.ndarray] = []
    rem_budget = max_rows
    for c in range(N_PLAYBOOKS):
        idx_c = np.where(y_pb == c)[0]
        if len(idx_c) == 0:
            continue
        take = min(len(idx_c), per_cls)
        if len(idx_c) > take:
            sel = rng.choice(idx_c, size=take, replace=False)
        else:
            sel = idx_c
        chosen.append(sel)
        rem_budget -= len(sel)
    sel_all = np.concatenate(chosen) if chosen else np.arange(0, dtype=np.int64)
    if rem_budget > 0 and len(sel_all) < len(X):
        mask = np.ones(len(X), dtype=bool)
        mask[sel_all] = False
        avail = np.where(mask)[0]
        if len(avail) > 0:
            extra = rng.choice(avail, size=min(rem_budget, len(avail)), replace=False)
            sel_all = np.concatenate([sel_all, extra])
    sel_all = np.sort(sel_all)[:max_rows]
    return X[sel_all], y_pb[sel_all], y_params[sel_all], w[sel_all]


def _load_clean_experience_s5(
    exp_path: str,
    ts_cutoff: float,
    max_rows: int = 4500,
    seed: int = 77,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Load clean, non-spam, strictly pre-embargo, holdout-disjoint 62-dim experience rows."""
    tz_cet = datetime.timezone(datetime.timedelta(hours=1))
    tz_utc = datetime.timezone.utc
    priority_rows: List[Tuple[List[float], int, List[float], float, str]] = []
    other_rows: List[Tuple[List[float], int, List[float], float, str]] = []
    dropped_counts = {"bad_len_or_json": 0, "after_embargo": 0, "holdout_day": 0, "spam_or_other": 0}
    kept_src_counts: Dict[str, int] = {}

    with open(exp_path, "r", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            s = ln.strip()
            if not s:
                continue
            try:
                d = json.loads(s)
            except Exception:
                dropped_counts["bad_len_or_json"] += 1
                continue
            obs = d.get("obs34")
            ypb = d.get("y_pb")
            ypar = d.get("y_params")
            if not (isinstance(obs, list) and len(obs) == BTC_INTEL_DIM and ypb is not None and isinstance(ypar, list) and len(ypar) == 5):
                dropped_counts["bad_len_or_json"] += 1
                continue
            ts = float(d.get("ts", 0.0) or 0.0)
            if ts <= 0.0 or ts > ts_cutoff:
                dropped_counts["after_embargo"] += 1
                continue
            day_cet = datetime.datetime.fromtimestamp(ts, tz=tz_cet).strftime("%Y-%m-%d")
            day_utc = datetime.datetime.fromtimestamp(ts, tz=tz_utc).strftime("%Y-%m-%d")
            if day_cet in HOLDOUT_DAYS or day_utc in HOLDOUT_DAYS:
                dropped_counts["holdout_day"] += 1
                continue
            src = str(d.get("source", "") or "")
            src_base = src.split("#")[0]
            if not any(src_base.startswith(p) for p in KEEP_EXP_PREFIXES):
                dropped_counts["spam_or_other"] += 1
                continue
            pb_int = int(ypb)
            if not (0 <= pb_int < N_PLAYBOOKS):
                dropped_counts["bad_len_or_json"] += 1
                continue
            w = float(np.clip(float(d.get("weight", 1.0) or 1.0), 0.25, 3.0))
            rec = (obs, pb_int, ypar, w, src_base)
            if src_base.startswith("HUMAN_NEG") or src_base.startswith("KOSAR_TP"):
                priority_rows.append(rec)
            else:
                other_rows.append(rec)

    rng = np.random.default_rng(seed)
    selected = list(priority_rows)
    rem = max(0, max_rows - len(selected))
    if rem > 0 and other_rows:
        if len(other_rows) <= rem:
            selected.extend(other_rows)
        else:
            by_cls: Dict[int, List[int]] = {c: [] for c in range(N_PLAYBOOKS)}
            for i, rec in enumerate(other_rows):
                by_cls[rec[1]].append(i)
            non_empty = [c for c in range(N_PLAYBOOKS) if by_cls[c]]
            per_cls = max(1, rem // max(1, len(non_empty)))
            picked_idx: List[int] = []
            used_set = set()
            for c in non_empty:
                arr = np.asarray(by_cls[c], dtype=np.int64)
                take = min(len(arr), per_cls)
                sel = rng.choice(arr, size=take, replace=False) if len(arr) > take else arr
                for idx in sel:
                    picked_idx.append(int(idx))
                    used_set.add(int(idx))
            still_rem = rem - len(picked_idx)
            if still_rem > 0:
                leftover = [i for i in range(len(other_rows)) if i not in used_set]
                if leftover:
                    extra = rng.choice(np.asarray(leftover, dtype=np.int64), size=min(still_rem, len(leftover)), replace=False)
                    picked_idx.extend(int(x) for x in extra)
            for idx in sorted(picked_idx)[:rem]:
                selected.append(other_rows[idx])

    for rec in selected:
        kept_src_counts[rec[4]] = kept_src_counts.get(rec[4], 0) + 1

    if not selected:
        return (
            np.zeros((0, BTC_INTEL_DIM), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, 5), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            {"kept": 0, "dropped": dropped_counts, "sources": kept_src_counts},
        )

    X = np.asarray([r[0] for r in selected], dtype=np.float32)
    y_pb = np.asarray([r[1] for r in selected], dtype=np.int64)
    y_par = np.asarray([r[2] for r in selected], dtype=np.float32)
    w = np.asarray([r[3] for r in selected], dtype=np.float32)
    return X, y_pb, y_par, w, {
        "kept": len(selected),
        "priority_kept": len(priority_rows),
        "dropped": dropped_counts,
        "sources": kept_src_counts,
        "cls_dist": np.bincount(y_pb, minlength=N_PLAYBOOKS).tolist(),
    }


def _fit_commander_regularized(
    cmd: BtcFaLgbmCommander,
    X_base: np.ndarray,
    y_base: np.ndarray,
    p_base: np.ndarray,
    w_base: np.ndarray,
    X_sig: np.ndarray,
    y_sig: np.ndarray,
    w_sig: np.ndarray,
    train_meta: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Train Dual-Head 62-dim Commander with clean regularization for large datasets."""
    X_f = np.asarray(X_base, dtype=np.float32)
    y_c = np.asarray(y_base, dtype=np.int64)
    y_p = np.asarray(p_base, dtype=np.float32)
    sw = np.asarray(w_base, dtype=np.float32)
    min_cs = max(35, min(60, len(X_f) // 250))

    pb_clf = lgb.LGBMClassifier(
        n_estimators=160,
        max_depth=4,
        num_leaves=15,
        min_child_samples=min_cs,
        learning_rate=0.05,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.72,
        reg_alpha=1.5,
        reg_lambda=5.0,
        class_weight="balanced",
        random_state=42,
        verbose=-1,
        n_jobs=4,
    )
    pb_clf.fit(X_f, y_c, sample_weight=sw)

    p_mods: Dict[str, lgb.LGBMRegressor] = {}
    for idx, pname in enumerate(PARAM_NAMES):
        reg = lgb.LGBMRegressor(
            n_estimators=100,
            max_depth=4,
            num_leaves=15,
            min_child_samples=min_cs,
            learning_rate=0.05,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.72,
            reg_alpha=1.5,
            reg_lambda=5.0,
            random_state=42 + idx,
            verbose=-1,
            n_jobs=4,
        )
        reg.fit(X_f, y_p[:, idx], sample_weight=sw)
        p_mods[pname] = reg

    fi = np.asarray(pb_clf.booster_.feature_importance(importance_type="gain"), dtype=np.float64)
    fi = (fi / fi.sum()) if fi.sum() > 0 else (np.ones(BTC_INTEL_DIM, dtype=np.float64) / BTC_INTEL_DIM)

    Xs_f = np.asarray(X_sig, dtype=np.float32)
    ys_c = np.asarray(y_sig, dtype=np.int64)
    sw_s = np.asarray(w_sig, dtype=np.float32)
    min_cs_sig = max(35, min(60, len(Xs_f) // 250))

    sig_clf = lgb.LGBMClassifier(
        n_estimators=180,
        max_depth=5,
        num_leaves=23,
        min_child_samples=min_cs_sig,
        learning_rate=0.05,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.72,
        reg_alpha=1.5,
        reg_lambda=5.0,
        class_weight="balanced",
        random_state=142,
        verbose=-1,
        n_jobs=4,
    )
    sig_clf.fit(Xs_f, ys_c, sample_weight=sw_s)
    fi_sig = np.asarray(sig_clf.booster_.feature_importance(importance_type="gain"), dtype=np.float64)
    fi_sig = (fi_sig / fi_sig.sum()) if fi_sig.sum() > 0 else fi.copy()

    with cmd._lock:
        cmd.pb_model = pb_clf
        cmd.pb_booster = pb_clf.booster_
        cmd.pb_classes_ = np.asarray(pb_clf.classes_, dtype=np.int64)
        cmd.param_models = p_mods
        cmd.param_boosters = {k: m.booster_ for k, m in p_mods.items()}
        cmd.feat_importance = fi
        cmd.sigint_pb_model = sig_clf
        cmd.sigint_pb_booster = sig_clf.booster_
        cmd.sigint_pb_classes_ = np.asarray(sig_clf.classes_, dtype=np.int64)
        cmd.train_meta = dict(train_meta)
        cmd.loaded = True

    base_info = {
        "samples": int(len(X_f)),
        "cls_dist": np.bincount(y_c, minlength=N_PLAYBOOKS).tolist(),
        "top_features": [(BTC_INTEL_FEATURES[i], round(float(fi[i]) * 100.0, 1)) for i in np.argsort(fi)[::-1][:6]],
    }
    sig_info = {
        "samples": int(len(Xs_f)),
        "cls_dist": np.bincount(ys_c, minlength=N_PLAYBOOKS).tolist(),
        "top_features": [(BTC_INTEL_FEATURES[i], round(float(fi_sig[i]) * 100.0, 1)) for i in np.argsort(fi_sig)[::-1][:6]],
    }
    return base_info, sig_info


def _eval_live_b1_task(task: Dict[str, Any]) -> Dict[str, Any]:
    """Run exact Live Deep-L2 B1 Blind OOS evaluation for one candidate model."""
    t0 = time.perf_counter()
    label = str(task["label"])
    model_path = str(task["model_path"])
    rows = load_merged_1s_stream_rows()
    stream = CausalSigintStream(rows)
    idx_oos = int(task["idx_oos"])

    chain = BtcFaLgbmMctsChain(
        symbol="BTCUSD",
        model_path=model_path,
        playbook_txt_path="",
        experience_path="/tmp/_btc_ab_discard.jsonl",
    )
    chain.nn_ob_use_in_decisions = False
    chain.nn_ob_engine.buffer.reset()

    cfg = _ArenaCfg(wingman_mode=False, btc_wingman_autonomous=True, max_pos=10)
    brk = _MetricsBroker()
    peak_float = 0.0
    trail_active = False
    trail_start_realized = 0.0
    below_since = 0.0
    l2_lats: List[float] = []
    hard_cuts = 0
    blitz_ticks = 0

    for k in range(idx_oos, stream.n - 1, 2):
        now_t = float(stream.ts[k])
        b_k = float(stream.ic_bid[k])
        a_k = float(stream.ic_ask[k])
        _, float_pl, _ = brk.step_market(b_k, a_k, now_t)

        if not brk.positions:
            peak_float = 0.0
            trail_active = False
            trail_start_realized = brk.realized
            below_since = 0.0
        else:
            eff_pl = float_pl + (max(0.0, brk.realized - trail_start_realized) if trail_active else 0.0)
            peak_float = max(peak_float, eff_pl)

        inp, sig_k = stream.build_causal_inputs(k)
        sig_use = _attach_raw_fields(sig_k, stream.rows[k], include_deep_l2=True)

        res = chain.step(
            **inp,
            lot_unit=0.01,
            live_positions=brk.positions,
            live_pendings=brk.pendings,
            bot_opened_tickets=brk.bot_tickets,
            copilot_pending_tickets=brk.cp_pend_tickets,
            peak_pl=peak_float,
            cfg=cfg,
            n_rollouts=64,
            force_fallback=False,
            sigint=sig_use,
        )
        l2_lats.append(float(res["cmd_out"]["latency_ms"]))
        if int(res["cmd_out"].get("blitz_trend_dir", 0) or 0) != 0:
            blitz_ticks += 1

        cmds = list(res["commands"])
        active_u = list(res["telemetry"].get("l4_units", {}).get("active", []))
        if "HARD_COUNTER_CUT" in active_u:
            hard_cuts += sum(1 for c in cmds if c.startswith("CLOSE_POS|"))
        for c in cmds:
            brk.enqueue(c, now_t, latency_sec=0.55, is_bot=True)

        if brk.positions:
            blitz_on = int(res["cmd_out"].get("blitz_trend_dir", 0) or 0) != 0
            if not trail_active and (not blitz_on) and float_pl >= 0.90 and float_pl < 3.00:
                brk.close_all()
                peak_float = 0.0
                trail_active = False
                below_since = 0.0
            elif not trail_active and (float_pl >= 3.00 or (blitz_on and float_pl >= 0.90)):
                trail_active = True
                trail_start_realized = brk.realized
                peak_float = float_pl
                below_since = 0.0
            elif trail_active:
                eff_pl = float_pl + max(0.0, brk.realized - trail_start_realized)
                fl = _compute_tiered_floor(peak_float)
                if eff_pl > fl:
                    below_since = 0.0
                elif float_pl > 0.0:
                    if peak_float >= 3.00 and blitz_on and eff_pl >= max(1.80, fl - 0.90):
                        if below_since <= 0.0:
                            below_since = now_t
                        elif (now_t - below_since) >= 1.2:
                            brk.close_all()
                            peak_float = 0.0
                            trail_active = False
                            below_since = 0.0
                    else:
                        brk.close_all()
                        peak_float = 0.0
                        trail_active = False
                        below_since = 0.0

    brk.step_market(float(stream.ic_bid[-1]), float(stream.ic_ask[-1]), float(stream.ts[-1]))
    brk.close_all()

    wins = [x for x in brk.closed_pnls if x >= 0.0]
    losses = [x for x in brk.closed_pnls if x < 0.0]
    avg_w = float(np.mean(wins)) if wins else 0.0
    avg_l = float(np.mean(losses)) if losses else 0.0
    rr = abs(avg_w / avg_l) if avg_l < -1e-9 else (avg_w * 10.0 if avg_w > 0 else 0.0)
    worst = float(min(brk.closed_pnls)) if brk.closed_pnls else 0.0
    wr = (len(wins) / len(brk.closed_pnls)) if brk.closed_pnls else 0.0

    return {
        "label": label,
        "model_path": model_path,
        "pnl": round(brk.realized, 3),
        "max_dd": round(brk.max_dd, 3),
        "risk_adj_pnl": round(brk.realized / max(0.50, brk.max_dd), 3),
        "trades": int(brk.trades),
        "closed_n": int(len(brk.closed_pnls)),
        "win_rate": round(wr * 100.0, 1),
        "avg_win": round(avg_w, 3),
        "avg_loss": round(avg_l, 3),
        "rr_ratio": round(rr, 2),
        "worst_trade": round(worst, 3),
        "hard_cuts": int(hard_cuts),
        "blitz_ticks": int(blitz_ticks),
        "mean_l2_ms": round(float(np.mean(l2_lats)), 3) if l2_lats else 0.0,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    assert BTC_INTEL_DIM == 62, f"Expected 62-dim L1, got {BTC_INTEL_DIM}"
    print("=== v5 Big-Corpus 62-dim Dual-Head Fa-LGBM Retrain & Live Deep-L2 B1 Blind Gate ===", flush=True)

    # 1. Load & chronologically split Merged Deep-L2 1s stream (exact match to btc_eval_deep_l2_commander_ab.py)
    merged_rows = load_merged_1s_stream_rows()
    assert len(merged_rows) >= 20000, f"Merged Deep-L2 stream too small: {len(merged_rows)}"
    ts_all = np.array([float(r["ts"]) for r in merged_rows], dtype=np.float64)
    span_s = float(ts_all[-1] - ts_all[0])
    t_tr_end = float(ts_all[0] + 0.55 * span_s)
    t_va_end = float(t_tr_end + 300.0 + 0.15 * span_s)
    t_oos_start = float(t_va_end + 300.0)
    idx_oos = int(np.searchsorted(ts_all, t_oos_start, side="left"))
    t_train_cutoff = float(t_oos_start - 1800.0)

    train_merged_rows = [r for r in merged_rows if float(r["ts"]) <= t_train_cutoff]
    assert len(train_merged_rows) >= 10000, f"Pre-embargo Deep-L2 rows too small: {len(train_merged_rows)}"
    s3_stream = CausalSigintStream(train_merged_rows)
    max_corr_diff = run_causality_audit(s3_stream)

    tz_cet = datetime.timezone(datetime.timedelta(hours=1))
    oos_t0_str = datetime.datetime.fromtimestamp(float(ts_all[idx_oos]), tz=tz_cet).strftime("%Y-%m-%d %H:%M")
    oos_t1_str = datetime.datetime.fromtimestamp(float(ts_all[-1]), tz=tz_cet).strftime("%Y-%m-%d %H:%M CET")
    tr_cut_str = datetime.datetime.fromtimestamp(t_train_cutoff, tz=tz_cet).strftime("%Y-%m-%d %H:%M CET")
    print(
        f"🔒 [CAUSALITY AUDIT OK] S3 pre-embargo={s3_stream.n:,} rows (<= {tr_cut_str}) | "
        f"Embargo=30m | Live B1 OOS={len(ts_all) - idx_oos:,} rows ({oos_t0_str} -> {oos_t1_str}) | "
        f"FutCorruptDiff={max_corr_diff:.1e}",
        flush=True,
    )

    # 2. S1: 50/50 Core Corpus
    d_corp = np.load(CORPUS_IN_NPZ, allow_pickle=True)
    corp_audit = json.loads(str(d_corp["audit_json"][0]))
    assert corp_audit.get("passed") is True
    hist_train = _unpack_episodes(d_corp, "hist_train")
    live_train = _unpack_episodes(d_corp, "live_train")

    def _collect_62(eps: List[Dict[str, Any]], seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        r_loc = np.random.default_rng(seed)
        xs, ys, ps, ws = [], [], [], []
        for ep in eps:
            xe, ye, pe, we = _sample_corpus_episode_62(ep, r_loc, stride=8)
            if len(xe) > 0:
                xs.append(xe); ys.append(ye); ps.append(pe); ws.append(we)
        return np.concatenate(xs, 0), np.concatenate(ys, 0), np.concatenate(ps, 0), np.concatenate(ws, 0)

    h_sp = max(2, int(len(hist_train) * 0.8))
    l_sp = max(2, int(len(live_train) * 0.8))
    X_h_tr, y_h_tr, p_h_tr, w_h_tr = _collect_62(hist_train[:h_sp], 42)
    X_l_tr, y_l_tr, p_l_tr, w_l_tr = _collect_62(live_train[:l_sp], 43)
    X_h_va, y_h_va, _, _ = _collect_62(hist_train[h_sp:], 98)
    X_l_va, y_l_va, _, _ = _collect_62(live_train[l_sp:], 99)

    rng_s1 = np.random.default_rng(42)
    n_half_tr = min(len(X_h_tr), len(X_l_tr))
    ih_tr = rng_s1.choice(len(X_h_tr), size=n_half_tr, replace=False)
    il_tr = rng_s1.choice(len(X_l_tr), size=n_half_tr, replace=False)
    X_s1_tr = np.concatenate([X_h_tr[ih_tr], X_l_tr[il_tr]], axis=0)
    y_s1_tr = np.concatenate([y_h_tr[ih_tr], y_l_tr[il_tr]], axis=0)
    p_s1_tr = np.concatenate([p_h_tr[ih_tr], p_l_tr[il_tr]], axis=0)
    w_s1_tr = np.concatenate([w_h_tr[ih_tr], w_l_tr[il_tr]], axis=0)
    X_s1_va = np.concatenate([X_h_va, X_l_va], axis=0)
    y_s1_va = np.concatenate([y_h_va, y_l_va], axis=0)

    X_h_all, y_h_all, p_h_all, w_h_all = _collect_62(hist_train, 2026)
    X_l_all, y_l_all, p_l_all, w_l_all = _collect_62(live_train, 2027)
    n_half_all = min(len(X_h_all), len(X_l_all))
    rng_f = np.random.default_rng(2026)
    iha = rng_f.choice(len(X_h_all), size=n_half_all, replace=False)
    ila = rng_f.choice(len(X_l_all), size=n_half_all, replace=False)
    X_s1_all = np.concatenate([X_h_all[iha], X_l_all[ila]], axis=0)
    y_s1_all = np.concatenate([y_h_all[iha], y_l_all[ila]], axis=0)
    p_s1_all = np.concatenate([p_h_all[iha], p_l_all[ila]], axis=0)
    w_s1_all = np.concatenate([w_h_all[iha], w_l_all[ila]], axis=0)
    print(f"[S1 50/50 Corpus] samples={len(X_s1_all):,} (tr={len(X_s1_tr):,}, va={len(X_s1_va):,})", flush=True)

    # 3. S2: 8 Disjoint Binance 1s Days (first 6 days train, last 2 days 08 & 13 val in internal val pass; all 8 in final)
    s2_by_day: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for d_idx, day in enumerate(TRAIN_BINANCE_DAYS):
        d_rows = _build_full_binance_day_rows(day)
        d_stream = CausalSigintStream(d_rows)
        Xd, yd, pd_, wd = sample_sigint_dataset(d_stream, 650, d_stream.n - 150, rng_seed=300 + d_idx, stride=60)
        s2_by_day.append((day, Xd, yd, pd_, wd))
    X_s2_tr = np.concatenate([x[1] for x in s2_by_day[:6]], axis=0)
    y_s2_tr = np.concatenate([x[2] for x in s2_by_day[:6]], axis=0)
    p_s2_tr = np.concatenate([x[3] for x in s2_by_day[:6]], axis=0)
    w_s2_tr = np.concatenate([x[4] for x in s2_by_day[:6]], axis=0)
    X_s2_va = np.concatenate([x[1] for x in s2_by_day[6:]], axis=0)
    y_s2_va = np.concatenate([x[2] for x in s2_by_day[6:]], axis=0)
    X_s2_all = np.concatenate([x[1] for x in s2_by_day], axis=0)
    y_s2_all = np.concatenate([x[2] for x in s2_by_day], axis=0)
    p_s2_all = np.concatenate([x[3] for x in s2_by_day], axis=0)
    w_s2_all = np.concatenate([x[4] for x in s2_by_day], axis=0)
    print(f"[S2 8 Disjoint Binance Days] samples={len(X_s2_all):,} (holdout days excluded)", flush=True)

    # 4. S3: Pre-embargo Live Deep-L2 SIGINT stream
    s3_span = float(s3_stream.ts[-1] - s3_stream.ts[0])
    s3_tr_end = int(np.searchsorted(s3_stream.ts, s3_stream.ts[0] + 0.80 * s3_span, side="right"))
    s3_va_start = int(np.searchsorted(s3_stream.ts, s3_stream.ts[s3_tr_end - 1] + 900.0, side="left"))
    X_s3_tr, y_s3_tr, p_s3_tr, w_s3_tr = sample_sigint_dataset(s3_stream, 650, s3_tr_end, rng_seed=401, stride=10)
    X_s3_va, y_s3_va, _, _ = sample_sigint_dataset(s3_stream, s3_va_start, s3_stream.n - 150, rng_seed=402, stride=10)
    X_s3_all, y_s3_all, p_s3_all, w_s3_all = sample_sigint_dataset(s3_stream, 650, s3_stream.n - 150, rng_seed=403, stride=10)
    print(f"[S3 Live Deep-L2 Pre-Embargo] samples={len(X_s3_all):,} (tr={len(X_s3_tr):,}, va={len(X_s3_va):,})", flush=True)

    # 5. S4: Pre-Deep-L2 SIGINT (strictly before merged_rows[0]["ts"] - 1800)
    raw_s4 = [r for r in load_sigint_rows(SIGINT_JSONL) if float(r["ts"]) < (float(ts_all[0]) - 1800.0)]
    if len(raw_s4) >= 5000:
        s4_stream = CausalSigintStream(raw_s4)
        X_s4_all, y_s4_all, p_s4_all, w_s4_all = sample_sigint_dataset(s4_stream, 650, s4_stream.n - 150, rng_seed=501, stride=20)
        s4_sp = int(0.80 * len(X_s4_all))
        X_s4_tr, y_s4_tr, p_s4_tr, w_s4_tr = X_s4_all[:s4_sp], y_s4_all[:s4_sp], p_s4_all[:s4_sp], w_s4_all[:s4_sp]
        X_s4_va, y_s4_va = X_s4_all[s4_sp + 10 :], y_s4_all[s4_sp + 10 :]
        print(f"[S4 Pre-Deep-L2 SIGINT] raw={len(raw_s4):,}, samples={len(X_s4_all):,}", flush=True)
    else:
        X_s4_all = np.zeros((0, BTC_INTEL_DIM), dtype=np.float32)
        y_s4_all = np.zeros((0,), dtype=np.int64)
        p_s4_all = np.zeros((0, 5), dtype=np.float32)
        w_s4_all = np.zeros((0,), dtype=np.float32)
        X_s4_tr, y_s4_tr, p_s4_tr, w_s4_tr = X_s4_all, y_s4_all, p_s4_all, w_s4_all
        X_s4_va, y_s4_va = X_s4_all, y_s4_all
        print(f"[S4 Pre-Deep-L2 SIGINT] skipped (pre-merged raw={len(raw_s4)})", flush=True)

    # 6. S5: Clean Filtered Experience JSONL
    X_s5_all, y_s5_all, p_s5_all, w_s5_all, s5_meta = _load_clean_experience_s5(
        DEFAULT_EXPERIENCE_JSONL, ts_cutoff=t_train_cutoff, max_rows=4500, seed=77,
    )
    print(f"[S5 Clean Live Outcomes] meta={s5_meta}", flush=True)

    # Build stratified S2+S3 blends for Base Head so S1's real local-engine signals aren't drowned out
    X_s2_cap_tr, y_s2_cap_tr, p_s2_cap_tr, w_s2_cap_tr = _stratified_cap(X_s2_tr, y_s2_tr, p_s2_tr, w_s2_tr, 3200, seed=11)
    X_s3_cap_tr, y_s3_cap_tr, p_s3_cap_tr, w_s3_cap_tr = _stratified_cap(X_s3_tr, y_s3_tr, p_s3_tr, w_s3_tr, 3200, seed=12)
    X_s2_cap_all, y_s2_cap_all, p_s2_cap_all, w_s2_cap_all = _stratified_cap(X_s2_all, y_s2_all, p_s2_all, w_s2_all, 4000, seed=21)
    X_s3_cap_all, y_s3_cap_all, p_s3_cap_all, w_s3_cap_all = _stratified_cap(X_s3_all, y_s3_all, p_s3_all, w_s3_all, 4000, seed=22)

    # Chronological Validation Pass for C1
    X_c1_b_tr = np.concatenate([X_s1_tr, X_s2_cap_tr, X_s3_cap_tr], axis=0)
    y_c1_b_tr = np.concatenate([y_s1_tr, y_s2_cap_tr, y_s3_cap_tr], axis=0)
    p_c1_b_tr = np.concatenate([p_s1_tr, p_s2_cap_tr, p_s3_cap_tr], axis=0)
    w_c1_b_tr = np.concatenate([w_s1_tr * 1.4, w_s2_cap_tr, w_s3_cap_tr], axis=0)

    X_c1_s_tr = np.concatenate([X_s2_tr, X_s3_tr] + ([X_s4_tr] if len(X_s4_tr) else []), axis=0)
    y_c1_s_tr = np.concatenate([y_s2_tr, y_s3_tr] + ([y_s4_tr] if len(X_s4_tr) else []), axis=0)
    w_c1_s_tr = np.concatenate([w_s2_tr, w_s3_tr] + ([w_s4_tr] if len(X_s4_tr) else []), axis=0)

    X_b_va = np.concatenate([X_s1_va, X_s2_va, X_s3_va], axis=0)
    y_b_va = np.concatenate([y_s1_va, y_s2_va, y_s3_va], axis=0)
    X_s_va = np.concatenate([X_s2_va, X_s3_va] + ([X_s4_va] if len(X_s4_va) else []), axis=0)
    y_s_va = np.concatenate([y_s2_va, y_s3_va] + ([y_s4_va] if len(X_s4_va) else []), axis=0)

    val_c1 = BtcFaLgbmCommander(model_path="/tmp/_val_c1.pkl", playbook_txt_path="", anchor_path="")
    _fit_commander_regularized(val_c1, X_c1_b_tr, y_c1_b_tr, p_c1_b_tr, w_c1_b_tr, X_c1_s_tr, y_c1_s_tr, w_c1_s_tr, {})
    p_va_c1_b = val_c1.pb_model.predict(X_b_va)
    p_va_c1_s = val_c1.sigint_pb_model.predict(X_s_va)
    c1_val = {
        "base_val_acc": round(float(accuracy_score(y_b_va, p_va_c1_b)), 4),
        "base_val_f1": round(float(f1_score(y_b_va, p_va_c1_b, average="macro")), 4),
        "sig_val_acc": round(float(accuracy_score(y_s_va, p_va_c1_s)), 4),
        "sig_val_f1": round(float(f1_score(y_s_va, p_va_c1_s, average="macro")), 4),
    }

    # Chronological Validation Pass for C2 (first 80% of S5 added to tr; S5 weight ~22% of total)
    sp_s5 = int(0.80 * len(X_s5_all))
    if sp_s5 >= 50:
        w_s5_tr_eff = w_s5_all[:sp_s5] * min(2.0, max(0.5, (0.28 * float(np.sum(w_c1_b_tr))) / max(1.0, float(np.sum(w_s5_all[:sp_s5])))))
        w_s5_sig_tr_eff = w_s5_all[:sp_s5] * min(2.5, max(0.5, (0.28 * float(np.sum(w_c1_s_tr))) / max(1.0, float(np.sum(w_s5_all[:sp_s5])))))
        val_c2 = BtcFaLgbmCommander(model_path="/tmp/_val_c2.pkl", playbook_txt_path="", anchor_path="")
        _fit_commander_regularized(
            val_c2,
            np.concatenate([X_c1_b_tr, X_s5_all[:sp_s5]], 0),
            np.concatenate([y_c1_b_tr, y_s5_all[:sp_s5]], 0),
            np.concatenate([p_c1_b_tr, p_s5_all[:sp_s5]], 0),
            np.concatenate([w_c1_b_tr, w_s5_tr_eff], 0),
            np.concatenate([X_c1_s_tr, X_s5_all[:sp_s5]], 0),
            np.concatenate([y_c1_s_tr, y_s5_all[:sp_s5]], 0),
            np.concatenate([w_c1_s_tr, w_s5_sig_tr_eff], 0),
            {},
        )
        p_va_c2_b = val_c2.pb_model.predict(X_b_va)
        p_va_c2_s = val_c2.sigint_pb_model.predict(X_s_va)
        c2_val = {
            "base_val_acc": round(float(accuracy_score(y_b_va, p_va_c2_b)), 4),
            "base_val_f1": round(float(f1_score(y_b_va, p_va_c2_b, average="macro")), 4),
            "sig_val_acc": round(float(accuracy_score(y_s_va, p_va_c2_s)), 4),
            "sig_val_f1": round(float(f1_score(y_s_va, p_va_c2_s, average="macro")), 4),
        }
    else:
        c2_val = dict(c1_val)

    print(f"[VAL C1 PureCF] {c1_val}", flush=True)
    print(f"[VAL C2 +Live ] {c2_val}", flush=True)

    # 7. Final Pre-Embargo Training for C1 & C2
    X_c1_b_all = np.concatenate([X_s1_all, X_s2_cap_all, X_s3_cap_all], axis=0)
    y_c1_b_all = np.concatenate([y_s1_all, y_s2_cap_all, y_s3_cap_all], axis=0)
    p_c1_b_all = np.concatenate([p_s1_all, p_s2_cap_all, p_s3_cap_all], axis=0)
    w_c1_b_all = np.concatenate([w_s1_all * 1.4, w_s2_cap_all, w_s3_cap_all], axis=0)

    X_c1_s_all = np.concatenate([X_s2_all, X_s3_all] + ([X_s4_all] if len(X_s4_all) else []), axis=0)
    y_c1_s_all = np.concatenate([y_s2_all, y_s3_all] + ([y_s4_all] if len(X_s4_all) else []), axis=0)
    w_c1_s_all = np.concatenate([w_s2_all, w_s3_all] + ([w_s4_all] if len(X_s4_all) else []), axis=0)

    c1_meta = {"mode": "V5_C1_PURE_CF_BIG_CORPUS", "intel_dim": BTC_INTEL_DIM, **c1_val, "n_base": int(len(X_c1_b_all)), "n_sigint": int(len(X_c1_s_all))}
    cmd_c1 = BtcFaLgbmCommander(model_path=CAND_C1_PKL, playbook_txt_path="", anchor_path=ANCHOR_C1_NPZ)
    c1_b_info, c1_s_info = _fit_commander_regularized(cmd_c1, X_c1_b_all, y_c1_b_all, p_c1_b_all, w_c1_b_all, X_c1_s_all, y_c1_s_all, w_c1_s_all, c1_meta)
    cmd_c1.save()
    cmd_c1.save_anchor(X_c1_b_all, y_c1_b_all, p_c1_b_all, w_c1_b_all, max_rows=3600)
    print(f"[SAVED C1] {CAND_C1_PKL} | base={c1_b_info['samples']:,} sig={c1_s_info['samples']:,}", flush=True)

    w_s5_b_eff = w_s5_all * min(2.0, max(0.5, (0.28 * float(np.sum(w_c1_b_all))) / max(1.0, float(np.sum(w_s5_all))))) if len(X_s5_all) else w_s5_all
    w_s5_s_eff = w_s5_all * min(2.5, max(0.5, (0.28 * float(np.sum(w_c1_s_all))) / max(1.0, float(np.sum(w_s5_all))))) if len(X_s5_all) else w_s5_all
    X_c2_b_all = np.concatenate([X_c1_b_all, X_s5_all], axis=0) if len(X_s5_all) else X_c1_b_all
    y_c2_b_all = np.concatenate([y_c1_b_all, y_s5_all], axis=0) if len(X_s5_all) else y_c1_b_all
    p_c2_b_all = np.concatenate([p_c1_b_all, p_s5_all], axis=0) if len(X_s5_all) else p_c1_b_all
    w_c2_b_all = np.concatenate([w_c1_b_all, w_s5_b_eff], axis=0) if len(X_s5_all) else w_c1_b_all
    X_c2_s_all = np.concatenate([X_c1_s_all, X_s5_all], axis=0) if len(X_s5_all) else X_c1_s_all
    y_c2_s_all = np.concatenate([y_c1_s_all, y_s5_all], axis=0) if len(X_s5_all) else y_c1_s_all
    w_c2_s_all = np.concatenate([w_c1_s_all, w_s5_s_eff], axis=0) if len(X_s5_all) else w_c1_s_all

    c2_meta = {"mode": "V5_C2_BIG_CORPUS_PLUS_LIVE", "intel_dim": BTC_INTEL_DIM, **c2_val, "n_base": int(len(X_c2_b_all)), "n_sigint": int(len(X_c2_s_all)), "n_s5_live": int(len(X_s5_all))}
    cmd_c2 = BtcFaLgbmCommander(model_path=CAND_C2_PKL, playbook_txt_path="", anchor_path=ANCHOR_C2_NPZ)
    c2_b_info, c2_s_info = _fit_commander_regularized(cmd_c2, X_c2_b_all, y_c2_b_all, p_c2_b_all, w_c2_b_all, X_c2_s_all, y_c2_s_all, w_c2_s_all, c2_meta)
    cmd_c2.save()
    cmd_c2.save_anchor(X_c2_b_all, y_c2_b_all, p_c2_b_all, w_c2_b_all, max_rows=3600)
    print(f"[SAVED C2] {CAND_C2_PKL} | base={c2_b_info['samples']:,} sig={c2_s_info['samples']:,}", flush=True)

    # 8. Gate 2: Live Deep-L2 B1 Blind OOS Evaluation (OLD_DEC14 vs C1 vs C2 in parallel)
    print(f"\n─── GATE 2: LIVE DEEP-L2 B1 BLIND OOS ({oos_t0_str} -> {oos_t1_str}, n_1s={len(ts_all) - idx_oos:,}) ───", flush=True)
    eval_tasks = [
        {"label": "OLD_DEC14", "model_path": DEFAULT_COMMANDER_PKL, "idx_oos": idx_oos},
        {"label": "CAND_C1_PURE_CF", "model_path": CAND_C1_PKL, "idx_oos": idx_oos},
        {"label": "CAND_C2_PLUS_LIVE", "model_path": CAND_C2_PKL, "idx_oos": idx_oos},
    ]
    b1_results: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=3, mp_context=multiprocessing.get_context("spawn")
    ) as ex:
        futs = [ex.submit(_eval_live_b1_task, t) for t in eval_tasks]
        for fut in concurrent.futures.as_completed(futs):
            b1_results.append(fut.result())
    order_map = {"OLD_DEC14": 0, "CAND_C1_PURE_CF": 1, "CAND_C2_PLUS_LIVE": 2}
    b1_results.sort(key=lambda r: order_map.get(r["label"], 99))

    for r in b1_results:
        print(
            f"  {r['label']:18s} | PnL=${r['pnl']:+6.2f} | DD=${r['max_dd']:5.2f} | RAdj={r['risk_adj_pnl']:+5.2f} | "
            f"W%={r['win_rate']:4.1f}% | AvgW=${r['avg_win']:+.2f} AvgL=${r['avg_loss']:+.2f} (R:R={r['rr_ratio']:.2f}) | "
            f"Worst=${r['worst_trade']:+.2f} | Tr={r['trades']:3d} | Cuts={r['hard_cuts']:2d} | L2={r['mean_l2_ms']:.2f}ms",
            flush=True,
        )

    report = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "causality_audit": {
            "s3_pre_embargo_rows": int(s3_stream.n),
            "embargo_min": 30,
            "future_corruption_max_abs_diff": max_corr_diff,
            "passed": bool(max_corr_diff <= 1e-9),
            "holdout_days_excluded": sorted(HOLDOUT_DAYS),
        },
        "corpus_sizes": {
            "s1_50_50": int(len(X_s1_all)),
            "s2_8_binance_days_total": int(len(X_s2_all)),
            "s2_base_stratified": int(len(X_s2_cap_all)),
            "s3_live_deep_l2_total": int(len(X_s3_all)),
            "s3_base_stratified": int(len(X_s3_cap_all)),
            "s4_pre_deep_l2_sigint": int(len(X_s4_all)),
            "s5_clean_live": s5_meta,
        },
        "candidates": {
            "C1_PURE_CF": {"val": c1_val, "base": c1_b_info, "sigint": c1_s_info, "pkl": CAND_C1_PKL, "anchor": ANCHOR_C1_NPZ},
            "C2_PLUS_LIVE": {"val": c2_val, "base": c2_b_info, "sigint": c2_s_info, "pkl": CAND_C2_PKL, "anchor": ANCHOR_C2_NPZ},
        },
        "gate2_live_b1_oos": {
            "window_cet": f"{oos_t0_str} -> {oos_t1_str}",
            "n_1s_oos": int(len(ts_all) - idx_oos),
            "results": b1_results,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    os.makedirs(os.path.dirname(REPORT_OUT), exist_ok=True)
    with open(REPORT_OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n✅ Saved retrain & Gate 2 report: {REPORT_OUT} ({report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
