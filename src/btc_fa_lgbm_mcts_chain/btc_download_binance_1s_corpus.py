#!/usr/bin/env python3
"""
btc_download_binance_1s_corpus.py
=================================
Downloads public Binance USD-M Futures BTCUSDT daily `aggTrades` (and optional `bookDepth`)
archives from data.binance.vision and builds a compact, strictly causal 1-second multi-regime
corpus (`BTCUSDT_1s_YYYY-MM-DD.npz` + `manifest.json`) for multi-day Blind OOS validation.

Zero lookahead guarantee:
  - Price (close/high/low) & buy/sell volume aggregated per exact UTC 1s bin.
  - Gaps forward-filled strictly from prior seconds (first second back-filled only if day starts empty).
  - CVD(5s/15s/60s) computed strictly via causal prefix sums over [i-W+1 .. i].
  - bookDepth joined strictly via `ts_bd <= ts_1s` as-of lookup.
"""
import argparse
import concurrent.futures
import datetime
import json
import os
import time
import urllib.error
import urllib.request
import zipfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

OUT_DIR = "/data/LGBM_copilot/data/binance_btc_1s_202612"
DEFAULT_DAYS = [f"2026-12-{d:02d}" for d in range(1, 15)]
AGG_URL_TMPL = "https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-{day}.zip"
DEPTH_URL_TMPL = "https://data.binance.vision/data/futures/um/daily/bookDepth/BTCUSDT/BTCUSDT-bookDepth-{day}.zip"


def _download_file(url: str, dst_path: str, timeout: int = 120, retries: int = 3) -> bool:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                tmp_path = dst_path + ".part"
                with open(tmp_path, "wb") as out_f:
                    while True:
                        blk = resp.read(1 << 18)
                        if not blk:
                            break
                        out_f.write(blk)
                os.replace(tmp_path, dst_path)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            if attempt == retries - 1:
                raise
        except Exception:
            if attempt == retries - 1:
                raise
        time.sleep(1.5 * (attempt + 1))
    return False


def _detect_csv_has_header(zf: zipfile.ZipFile, member: str) -> bool:
    with zf.open(member, "r") as f:
        first = f.readline().decode("utf-8", errors="ignore").strip()
    if not first:
        return True
    first_tok = first.split(",", 1)[0].strip()
    return not first_tok.isdigit()


def _parse_book_depth(depth_zip: str, ts_1s: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    n = len(ts_1s)
    imb_02 = np.zeros(n, dtype=np.float32)
    imb_1 = np.zeros(n, dtype=np.float32)
    imb_2 = np.zeros(n, dtype=np.float32)
    if not os.path.exists(depth_zip):
        return imb_02, imb_1, imb_2, False

    with zipfile.ZipFile(depth_zip, "r") as zf:
        member = [m for m in zf.namelist() if m.endswith(".csv")][0]
        has_hdr = _detect_csv_has_header(zf, member)
        with zf.open(member, "r") as f:
            df = pd.read_csv(
                f,
                header=0 if has_hdr else None,
                names=["timestamp", "percentage", "depth", "notional"] if has_hdr else ["timestamp", "percentage", "depth", "notional"],
                usecols=[0, 1, 2],
                dtype={"percentage": np.float32, "depth": np.float64},
            )
    if df.empty:
        return imb_02, imb_1, imb_2, False

    ts_sec = (pd.to_datetime(df["timestamp"], utc=True).astype("int64") // 10**9).to_numpy(dtype=np.int64)
    pct = df["percentage"].to_numpy(dtype=np.float32)
    dep = df["depth"].to_numpy(dtype=np.float64)

    uniq_ts, inv = np.unique(ts_sec, return_inverse=True)
    m = len(uniq_ts)
    b02 = np.zeros(m, dtype=np.float64)
    a02 = np.zeros(m, dtype=np.float64)
    b1 = np.zeros(m, dtype=np.float64)
    a1 = np.zeros(m, dtype=np.float64)
    b2 = np.zeros(m, dtype=np.float64)
    a2 = np.zeros(m, dtype=np.float64)

    for mask, target in (
        (np.isclose(pct, -0.20, atol=0.05), b02),
        (np.isclose(pct, 0.20, atol=0.05), a02),
        (np.isclose(pct, -1.00, atol=0.05), b1),
        (np.isclose(pct, 1.00, atol=0.05), a1),
        (np.isclose(pct, -2.00, atol=0.05), b2),
        (np.isclose(pct, 2.00, atol=0.05), a2),
    ):
        if np.any(mask):
            np.add.at(target, inv[mask], dep[mask])

    s02 = ((b02 - a02) / np.maximum(1e-9, b02 + a02)).astype(np.float32)
    s1 = ((b1 - a1) / np.maximum(1e-9, b1 + a1)).astype(np.float32)
    s2 = ((b2 - a2) / np.maximum(1e-9, b2 + a2)).astype(np.float32)

    # Strictly causal as-of join: latest snapshot with uniq_ts <= ts_1s
    idx = np.searchsorted(uniq_ts, ts_1s, side="right") - 1
    valid = idx >= 0
    if np.any(valid):
        imb_02[valid] = s02[idx[valid]]
        imb_1[valid] = s1[idx[valid]]
        imb_2[valid] = s2[idx[valid]]
    return imb_02, imb_1, imb_2, True


def _compute_day_stats(day: str, ts: np.ndarray, close: np.ndarray, high: np.ndarray, low: np.ndarray,
                       buy_btc: np.ndarray, sell_btc: np.ndarray, has_bd: bool) -> Dict[str, Any]:
    o_px = float(close[0])
    c_px = float(close[-1])
    h_px = float(np.max(high))
    l_px = float(np.min(low))
    ret_pct = (c_px - o_px) / max(1.0, o_px) * 100.0
    rng_usd = h_px - l_px
    rng_pct = rng_usd / max(1.0, o_px) * 100.0

    # 1m bar ATR
    n_m1 = len(close) // 60
    h_m1 = np.max(high[: n_m1 * 60].reshape(n_m1, 60), axis=1)
    l_m1 = np.min(low[: n_m1 * 60].reshape(n_m1, 60), axis=1)
    mean_atr_m1 = float(np.mean(h_m1 - l_m1)) if n_m1 > 0 else 0.0
    tot_vol = float(np.sum(buy_btc.astype(np.float64)) + np.sum(sell_btc.astype(np.float64)))

    dt = datetime.datetime.strptime(day, "%Y-%m-%d")
    is_wknd = dt.weekday() >= 5
    if rng_pct >= 5.5 or mean_atr_m1 >= 80.0:
        tag = "MEGA_VOL"
    elif ret_pct >= 1.5 and rng_pct >= 2.2:
        tag = "TREND_UP"
    elif ret_pct <= -1.5 and rng_pct >= 2.2:
        tag = "TREND_DOWN"
    elif is_wknd and rng_pct < 3.0:
        tag = "QUIET_WKND"
    else:
        tag = "CHOP_RANGE"

    return {
        "day": day,
        "rows": int(len(ts)),
        "ts_start": int(ts[0]),
        "ts_end": int(ts[-1]),
        "open": round(o_px, 2),
        "high": round(h_px, 2),
        "low": round(l_px, 2),
        "close": round(c_px, 2),
        "ret_pct": round(ret_pct, 2),
        "range_usd": round(rng_usd, 2),
        "range_pct": round(rng_pct, 2),
        "mean_atr_m1": round(mean_atr_m1, 2),
        "total_btc_vol": round(tot_vol, 1),
        "has_book_depth": bool(has_bd),
        "is_weekend": bool(is_wknd),
        "regime_tag": tag,
    }


def process_day(day: str, out_dir: str, force: bool = False) -> Dict[str, Any]:
    npz_path = os.path.join(out_dir, f"BTCUSDT_1s_{day}.npz")
    if os.path.exists(npz_path) and not force:
        d = np.load(npz_path)
        has_bd = bool(int(d["has_book_depth"][0])) if "has_book_depth" in d else False
        return _compute_day_stats(day, d["ts"], d["close"], d["high"], d["low"], d["buy_btc"], d["sell_btc"], has_bd)

    day_dt = datetime.datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=datetime.timezone.utc)
    t0_sec = int(day_dt.timestamp())
    n_sec = 86400
    ts_1s = np.arange(t0_sec, t0_sec + n_sec, dtype=np.int64)

    agg_zip = os.path.join(out_dir, f"_tmp_agg_{day}.zip")
    depth_zip = os.path.join(out_dir, f"_tmp_depth_{day}.zip")

    ok_agg = _download_file(AGG_URL_TMPL.format(day=day), agg_zip)
    if not ok_agg:
        raise RuntimeError(f"Failed to download aggTrades for {day}")
    ok_depth = _download_file(DEPTH_URL_TMPL.format(day=day), depth_zip)

    high = np.full(n_sec, -np.inf, dtype=np.float64)
    low = np.full(n_sec, np.inf, dtype=np.float64)
    close = np.full(n_sec, np.nan, dtype=np.float64)
    buy_btc = np.zeros(n_sec, dtype=np.float64)
    sell_btc = np.zeros(n_sec, dtype=np.float64)
    trade_cnt = np.zeros(n_sec, dtype=np.int32)
    last_px = np.nan
    last_ts_ms = np.full(n_sec, -1, dtype=np.int64)

    try:
        with zipfile.ZipFile(agg_zip, "r") as zf:
            member = [m for m in zf.namelist() if m.endswith(".csv")][0]
            has_hdr = _detect_csv_has_header(zf, member)
            with zf.open(member, "r") as f:
                reader = pd.read_csv(
                    f,
                    header=0 if has_hdr else None,
                    usecols=[1, 2, 5, 6],
                    names=["price", "qty", "ts_ms", "is_buyer_maker"] if not has_hdr else None,
                    chunksize=800_000,
                    dtype={"price": np.float64, "qty": np.float64, "ts_ms": np.int64} if has_hdr else {1: np.float64, 2: np.float64, 5: np.int64},
                )
                for chunk in reader:
                    cols = chunk.columns
                    px = chunk[cols[0]].to_numpy(dtype=np.float64)
                    qty = chunk[cols[1]].to_numpy(dtype=np.float64)
                    t_ms = chunk[cols[2]].to_numpy(dtype=np.int64)
                    ibm_raw = chunk[cols[3]]
                    if ibm_raw.dtype == bool:
                        is_sell = ibm_raw.to_numpy(dtype=bool)
                    else:
                        is_sell = ibm_raw.astype(str).str.lower().to_numpy() == "true"

                    sec_idx = (t_ms // 1000) - t0_sec
                    valid = (sec_idx >= 0) & (sec_idx < n_sec)
                    if not np.any(valid):
                        continue
                    sec_idx = sec_idx[valid]
                    px = px[valid]
                    qty = qty[valid]
                    t_ms = t_ms[valid]
                    is_sell = is_sell[valid]

                    np.maximum.at(high, sec_idx, px)
                    np.minimum.at(low, sec_idx, px)
                    np.add.at(trade_cnt, sec_idx, 1)

                    buy_m = ~is_sell
                    if np.any(buy_m):
                        np.add.at(buy_btc, sec_idx[buy_m], qty[buy_m])
                    if np.any(is_sell):
                        np.add.at(sell_btc, sec_idx[is_sell], qty[is_sell])

                    # Since aggTrades are chronological within day, last occurrence per bin in chunk is latest trade
                    # Order-preserving last price per sec_idx via sequential scan on chunk boundaries is fast using pandas groupby or numpy unique
                    rev_idx = np.arange(len(sec_idx) - 1, -1, -1)
                    _, first_in_rev = np.unique(sec_idx[rev_idx], return_index=True)
                    last_pos = rev_idx[first_in_rev]
                    cand_s = sec_idx[last_pos]
                    cand_t = t_ms[last_pos]
                    cand_p = px[last_pos]
                    upd = cand_t >= last_ts_ms[cand_s]
                    if np.any(upd):
                        s_u = cand_s[upd]
                        last_ts_ms[s_u] = cand_t[upd]
                        close[s_u] = cand_p[upd]

        # Strict causal forward-fill of close, then fill empty high/low from close
        s_close = pd.Series(close).ffill().bfill()
        close = s_close.to_numpy(dtype=np.float64)
        empty_hl = trade_cnt == 0
        high[empty_hl] = close[empty_hl]
        low[empty_hl] = close[empty_hl]

        # Strictly causal rolling CVDs
        delta = buy_btc - sell_btc
        cs = np.concatenate(([0.0], np.cumsum(delta)))
        hi_idx = np.arange(1, n_sec + 1)
        cvd_5s = (cs[hi_idx] - cs[np.maximum(0, hi_idx - 5)]).astype(np.float32)
        cvd_15s = (cs[hi_idx] - cs[np.maximum(0, hi_idx - 15)]).astype(np.float32)
        cvd_60s = (cs[hi_idx] - cs[np.maximum(0, hi_idx - 60)]).astype(np.float32)

        imb_02, imb_1, imb_2, has_bd = _parse_book_depth(depth_zip, ts_1s) if ok_depth else (
            np.zeros(n_sec, dtype=np.float32),
            np.zeros(n_sec, dtype=np.float32),
            np.zeros(n_sec, dtype=np.float32),
            False,
        )

        np.savez_compressed(
            npz_path,
            ts=ts_1s,
            close=close,
            high=high,
            low=low,
            buy_btc=buy_btc.astype(np.float32),
            sell_btc=sell_btc.astype(np.float32),
            trade_count=trade_cnt,
            cvd_5s=cvd_5s,
            cvd_15s=cvd_15s,
            cvd_60s=cvd_60s,
            bd_imb_02pct=imb_02,
            bd_imb_1pct=imb_1,
            bd_imb_2pct=imb_2,
            has_book_depth=np.array([1 if has_bd else 0], dtype=np.int8),
        )
    finally:
        for tmp_p in (agg_zip, depth_zip):
            if os.path.exists(tmp_p):
                try:
                    os.remove(tmp_p)
                except Exception:
                    pass

    return _compute_day_stats(day, ts_1s, close, high, low, buy_btc, sell_btc, has_bd)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", nargs="*", default=None, help="Explicit list of YYYY-MM-DD days")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    days = args.days if args.days else DEFAULT_DAYS
    t0 = time.perf_counter()
    print(f"Downloading & building 1s corpus for {len(days)} days -> {OUT_DIR} (workers={args.workers})")

    results: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, min(4, int(args.workers)))) as ex:
        fut_map = {ex.submit(process_day, d, OUT_DIR, args.force): d for d in days}
        for fut in concurrent.futures.as_completed(fut_map):
            day = fut_map[fut]
            st = fut.result()
            results.append(st)
            print(
                f"  [{st['day']}] {st['regime_tag']:10s} | Close=${st['close']:,.1f} ({st['ret_pct']:+5.2f}%) | "
                f"Rng=${st['range_usd']:6.1f} ({st['range_pct']:4.2f}%) | ATR1m=${st['mean_atr_m1']:5.1f} | "
                f"Vol={st['total_btc_vol']:9,.0f}B | Depth={'Y' if st['has_book_depth'] else 'N'}",
                flush=True,
            )

    results.sort(key=lambda x: x["day"])
    manifest = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "out_dir": OUT_DIR,
        "days_count": len(results),
        "total_1s_rows": sum(r["rows"] for r in results),
        "days": results,
    }
    manifest_path = os.path.join(OUT_DIR, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Done in {time.perf_counter() - t0:.1f}s -> {manifest_path} ({manifest['total_1s_rows']:,} 1s frames)")


if __name__ == "__main__":
    main()
