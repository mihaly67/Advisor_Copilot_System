#!/usr/bin/env python3
"""
build_tick_cache.py — ACADEMY-00: Build fast compressed 1s IC Markets raw tick caches.

Reuses `stream_raw_tick_csv_to_1s` from `btc_v9_guerrilla.replay_raw_ticks` (read-only)
and writes verified `.npz` files + JSON metadata sidecars into `/data/LGBM_copilot/data/v9_cache/`.
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v9_guerrilla.replay_raw_ticks import stream_raw_tick_csv_to_1s
from wingman_academy import (
    CACHE_APR_OCT_NPZ,
    CACHE_NOV_EXAM_NPZ,
    EXAM_RAW_CSV,
    EXPECTED_APR_OCT_TICKS,
    EXPECTED_NOV_EXAM_TICKS,
    MODELS_DIR,
    TICK_CACHE_DIR,
    TRAIN_RAW_CSV,
)

REQUIRED_KEYS = (
    "ts",
    "bid_last",
    "ask_last",
    "bid_min",
    "bid_max",
    "ask_min",
    "ask_max",
    "n_ticks",
)


def _save_npz_atomic(out_path: Path, data: Dict[str, np.ndarray]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.stem}.tmp.{os.getpid()}.npz")
    np.savez_compressed(tmp_path, **{k: data[k] for k in REQUIRED_KEYS})
    os.replace(tmp_path, out_path)


def verify_npz_cache(
    npz_path: Path,
    expected_raw_ticks: int,
    label: str,
) -> Dict[str, Any]:
    t0 = time.time()
    z = np.load(npz_path)
    load_sec = time.time() - t0
    missing = [k for k in REQUIRED_KEYS if k not in z.files]
    assert not missing, f"{label}: missing keys {missing}"

    ts = z["ts"]
    bl = z["bid_last"]
    al = z["ask_last"]
    bn = z["bid_min"]
    bx = z["bid_max"]
    an = z["ask_min"]
    ax = z["ask_max"]
    nt = z["n_ticks"]

    n = len(ts)
    assert n > 0, f"{label}: empty cache"
    assert np.all(np.diff(ts) > 0), f"{label}: timestamps not strictly increasing"
    assert np.all(al >= bl), f"{label}: ask_last < bid_last violation"
    assert np.all(bx >= bn), f"{label}: bid_max < bid_min violation"
    assert np.all(ax >= an), f"{label}: ask_max < ask_min violation"
    tick_sum = int(nt.astype(np.int64).sum())
    assert tick_sum == expected_raw_ticks, (
        f"{label}: tick count mismatch {tick_sum:,} != {expected_raw_ticks:,}"
    )
    assert load_sec < 10.0, f"{label}: slow load {load_sec:.2f}s"

    size_mb = npz_path.stat().st_size / (1024 * 1024)
    res = {
        "label": label,
        "path": str(npz_path),
        "size_mb": round(size_mb, 2),
        "n_1s_bars": int(n),
        "tick_sum": tick_sum,
        "expected_raw_ticks": int(expected_raw_ticks),
        "load_sec": round(load_sec, 3),
        "strictly_increasing_ts": True,
        "ask_ge_bid": True,
        "envelopes_valid": True,
        "verified_utc": datetime.now(timezone.utc).isoformat(),
    }
    print(
        f"[VERIFY PASS] {label}: {size_mb:.1f} MB | 1s={n:,} | ticks={tick_sum:,} | load={load_sec:.3f}s",
        flush=True,
    )
    return res


def build_one(csv_path: Path, out_npz: Path, expected_ticks: int, label: str) -> Dict[str, Any]:
    if out_npz.exists():
        try:
            ver = verify_npz_cache(out_npz, expected_ticks, label)
            print(f"[SKIP] {label} already built & verified.", flush=True)
            return ver
        except Exception as e:
            print(f"[REBUILD] Existing {out_npz} failed verify ({e}), rebuilding...", flush=True)

    data, stream_meta = stream_raw_tick_csv_to_1s([csv_path], chunksize=2_000_000, label=label)
    if int(stream_meta["raw_ticks"]) != expected_ticks:
        raise RuntimeError(
            f"{label}: streamed raw_ticks={stream_meta['raw_ticks']:,} != expected={expected_ticks:,}"
        )
    if int(stream_meta["bad_ticks_filtered"]) != 0:
        print(f"[WARN] {label}: bad_ticks_filtered={stream_meta['bad_ticks_filtered']}", flush=True)

    t_save = time.time()
    _save_npz_atomic(out_npz, data)
    save_sec = round(time.time() - t_save, 2)
    print(f"[SAVED] {out_npz} in {save_sec}s", flush=True)

    ver = verify_npz_cache(out_npz, expected_ticks - int(stream_meta["bad_ticks_filtered"]), label)
    meta = {
        "stream_meta": stream_meta,
        "save_sec": save_sec,
        "verify": ver,
    }
    meta_path = out_npz.with_name(f"{out_npz.stem}_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def main() -> None:
    t0 = time.time()
    TICK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== ACADEMY-00: Building 1s Real IC Markets Tick Caches ===", flush=True)
    nov_meta = build_one(EXAM_RAW_CSV, CACHE_NOV_EXAM_NPZ, EXPECTED_NOV_EXAM_TICKS, "EXAM_NOV_870MB")
    apr_meta = build_one(TRAIN_RAW_CSV, CACHE_APR_OCT_NPZ, EXPECTED_APR_OCT_TICKS, "TRAIN_RAW_7.3GB")

    report = {
        "ticket": "ACADEMY-00",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "total_sec": round(time.time() - t0, 2),
        "nov_exam": nov_meta,
        "apr_oct": apr_meta,
    }
    rep_path = MODELS_DIR / "academy00_tick_cache_report.json"
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"=== ACADEMY-00 DONE in {report['total_sec']}s -> {rep_path} ===", flush=True)


if __name__ == "__main__":
    main()
