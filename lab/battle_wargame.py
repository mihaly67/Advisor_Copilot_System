#!/usr/bin/env python3
"""
battle_wargame.py
=================
Helyi, instrumentum-független Csata-Térkép & Mi-Lett-Volna-Ha Hadijáték.
Pure Python 3.11 stdlib + SQLite + önálló offline HTML5 Canvas.

Minden egyes valós csatát (egybenyíló vagy 15s-on belüli kereskedéseket)
1 másodperces árfolyam-terepre rekonstruál, besorolja a csatatér típusát
(`TREND_VELÜNK`, `LEROHANÁS`, `VISSZAFORDULÁS`, `OLDALAZÁS_CHOP`),
és őszinte spread-költséggel lefuttat 5 alternatív haditervet a valós
parancsnoki eredmény (`T0_VALOS`) mellett:
  - T1_HARAPOFOGO          : Harapófogó + mozdulatlan -0.85 ATR ellen-STOP + 2-oldali kitörési ketrec
  - T2_GYORS_VAGAS_FORDULAS: Gyors vágás (-0.75 ATR) + azonnali ellenirányú fordítás
  - T3_KORAI_BESL          : Korai BE-SL pajzs (+0.65 ATR-nél +0.08 ATR-re zárva)
  - T4_LEPCSOS_PIRAMIS     : Védett L1 + lépcsős L2 rátöltés (+0.65 ATR-nél)
  - T5_KITARTAS_WIDE       : Szélesebb védelem (-1.60 ATR SL, +1.40 ATR trail)
"""
from __future__ import annotations

import argparse
import bisect
import datetime as dt
import html
import json
import math
import os
import re
import sqlite3
import statistics
import time
from typing import Any

DOCTRINES = [
    ("T0_VALOS", "T0 Valós (élő)"),
    ("T1_HARAPOFOGO", "T1 Harapófogó"),
    ("T2_GYORS_VAGAS_FORDULAS", "T2 Vág+Fordul"),
    ("T3_KORAI_BESL", "T3 Korai BE-SL"),
    ("T4_LEPCSOS_PIRAMIS", "T4 Lépcsős L2"),
    ("T5_KITARTAS_WIDE", "T5 Kitartás"),
    ("T6_HATRALAS_UJ_CSATATER", "T6 Hátrálás+Áldozat"),
]

DOCTRINE_COLORS = {
    "T0_VALOS": "#94a3b8",
    "T1_HARAPOFOGO": "#f59e0b",
    "T2_GYORS_VAGAS_FORDULAS": "#ef4444",
    "T3_KORAI_BESL": "#38bdf8",
    "T4_LEPCSOS_PIRAMIS": "#a855f7",
    "T5_KITARTAS_WIDE": "#22c55e",
    "T6_HATRALAS_UJ_CSATATER": "#ec4899",
}

REGIMES = ["TREND_VELÜNK", "LEROHANÁS", "VISSZAFORDULÁS", "OLDALAZÁS_CHOP"]


def _parse_time_arg(val: str, default_date: str) -> float:
    s = val.strip()
    if re.fullmatch(r"\d{1,2}:\d{2}(:\d{2})?", s):
        s = f"{default_date} {s}"
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M",
    ):
        try:
            d = dt.datetime.strptime(s, fmt)
            return time.mktime(d.timetuple())
        except ValueError:
            continue
    raise ValueError(f"Érvénytelen időformátum: {val!r}")


def _fmt_ts(ts: float) -> str:
    return dt.datetime.fromtimestamp(float(ts)).strftime("%H:%M:%S")


def _fmt_dt(ts: float) -> str:
    return dt.datetime.fromtimestamp(float(ts)).strftime("%Y-%m-%d %H:%M:%S")


def _lookup_price(ts_arr: list[float], px_arr: list[float], t: float) -> float | None:
    if not ts_arr:
        return None
    idx = bisect.bisect_left(ts_arr, t)
    best_px, best_d = None, 1e18
    for c in (idx - 1, idx):
        if 0 <= c < len(ts_arr):
            d = abs(ts_arr[c] - t)
            if d < best_d:
                best_d = d
                best_px = px_arr[c]
    return best_px


def _downsample_pairs(pairs: list[list[float]], max_pts: int) -> list[list[float]]:
    n = len(pairs)
    if n <= max_pts or max_pts < 2:
        return pairs
    step = (n - 1) / float(max_pts - 1)
    out = []
    seen = set()
    for i in range(max_pts):
        idx = int(round(i * step))
        if idx >= n:
            idx = n - 1
        if idx not in seen:
            seen.add(idx)
            out.append(pairs[idx])
    if out[-1] is not pairs[-1]:
        out.append(pairs[-1])
    return out


def _load_terrain(
    con: sqlite3.Connection, start_ts: float, end_ts: float
) -> tuple[list[float], list[float]]:
    rows = con.execute(
        "SELECT ts, mid FROM price_tape WHERE ts BETWEEN ? AND ? AND mid > 0 ORDER BY ts ASC",
        (int(math.floor(start_ts)), int(math.ceil(end_ts))),
    ).fetchall()
    ts_map: dict[int, float] = {int(r[0]): float(r[1]) for r in rows}

    # Ha a price_tape ritka vagy üres, kiegészítjük hud_audit.mid-ből
    if len(ts_map) < max(8, int((end_ts - start_ts) * 0.15)):
        arows = con.execute(
            "SELECT ts, mid FROM hud_audit WHERE ts BETWEEN ? AND ? AND mid > 0 ORDER BY ts ASC",
            (float(start_ts), float(end_ts)),
        ).fetchall()
        for t, m in arows:
            ti = int(round(float(t)))
            if ti not in ts_map:
                ts_map[ti] = float(m)

    if not ts_map:
        return [], []
    keys = sorted(ts_map.keys())
    return [float(k) for k in keys], [ts_map[k] for k in keys]


def _extract_tcn_label(raw_json: str) -> str:
    try:
        d = json.loads(raw_json or "{}")
        tcn = d.get("tcn") or {}
        if isinstance(tcn, dict):
            return str(tcn.get("c", "")).strip()
        return str(tcn).strip()
    except Exception:
        return ""


def _build_chronicle(aud_rows: list[tuple[Any, ...]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    prev_sig = None
    for r in aud_rows:
        ts, pb, arm, defcon, cmd_dir, exec_st, sp_blk, post_blk, cmds_n, cmds, pos_n, pend_n, be_n, net_pl, hmm_blk, hmm_rsn, mid, atr, smc, mtf_b, comp, align, raw_json = r
        cmds_s = str(cmds or "").strip()
        sig = (pb, arm, exec_st, sp_blk, post_blk, cmds_s, pos_n, smc, mtf_b, hmm_blk)
        if sig == prev_sig and not cmds_s:
            continue
        prev_sig = sig
        out.append(
            {
                "t": _fmt_ts(float(ts)),
                "ts": round(float(ts), 1),
                "mid": round(float(mid or 0.0), 2),
                "atr": round(float(atr or 0.0), 1),
                "pb": str(pb or ""),
                "arm": str(arm or ""),
                "dir": int(cmd_dir or 0),
                "smc": str(smc or ""),
                "mtf": str(mtf_b or ""),
                "tcn": _extract_tcn_label(str(raw_json or "")),
                "pos": int(pos_n or 0),
                "pl": round(float(net_pl or 0.0), 2),
                "sp_blk": str(sp_blk or ""),
                "post_blk": str(post_blk or ""),
                "hmm": str(hmm_rsn or "") if hmm_blk else "",
                "exec": str(exec_st or ""),
                "cmds": cmds_s,
            }
        )
    if len(out) > 60:
        # Mindig tartsuk meg az elsőt, az utolsót és az összes parancsküldéses sort
        kept = [x for x in out if x["cmds"]]
        if len(kept) >= 58:
            out = [out[0]] + kept[:58] + [out[-1]]
        else:
            step = max(1, len(out) // 40)
            sampled = out[::step]
            by_ts = {x["ts"]: x for x in sampled + kept + [out[0], out[-1]]}
            out = [by_ts[k] for k in sorted(by_ts.keys())][:60]
    return out


def _open_leg_pnl(legs: list[dict[str, Any]], px: float, pt_usd: float, spread: float) -> float:
    tot = 0.0
    for lg in legs:
        exit_px = lg["exit_px"] if lg["closed"] else px
        tot += ((exit_px - lg["entry"]) * lg["dir"] - spread) * lg["lot_mult"] * pt_usd
    return tot


def _sim_finalize(
    legs: list[dict[str, Any]],
    last_ts: float,
    last_px: float,
    reason: str,
    pt_usd: float,
    spread: float,
    events: list[list[Any]],
    curve: list[list[float]],
    max_dd: float,
) -> dict[str, Any]:
    for lg in legs:
        if not lg["closed"]:
            lg["closed"] = True
            lg["exit_px"] = last_px
            lg["exit_ts"] = last_ts
            events.append([round(last_ts, 1), round(last_px, 2), reason, lg["dir"], "X"])
    pnl = _open_leg_pnl(legs, last_px, pt_usd, spread)
    if not curve or curve[-1][0] != round(last_ts, 1):
        curve.append([round(last_ts, 1), round(pnl, 3)])
    max_dd = min(max_dd, pnl)
    return {
        "pnl": round(pnl, 2),
        "max_dd": round(abs(min(0.0, max_dd)), 2),
        "n_legs": len(legs),
        "exit_reason": reason,
        "events": events[:24],
        "curve": _downsample_pairs(curve, 120),
    }


def _sim_t1_harapofogo(
    ts_arr: list[float],
    px_arr: list[float],
    start_ts: float,
    entry_px: float,
    primary_dir: int,
    atr: float,
    spread: float,
    pt_usd: float,
) -> dict[str, Any]:
    legs = [{"dir": primary_dir, "entry": entry_px, "lot_mult": 1.0, "closed": False, "exit_px": 0.0, "exit_ts": 0.0}]
    events: list[list[Any]] = [[round(start_ts, 1), round(entry_px, 2), "L1 NYIT", primary_dir, "E"]]
    stop_dist = 0.85 * atr
    opp_stop_px = round(entry_px - primary_dir * stop_dist, 2)
    events.append([round(start_ts, 1), opp_stop_px, "ELLEN-STOP", -primary_dir, "S"])

    state = "SINGLE"  # SINGLE | TRAIL | CAGE
    l1_sl: float | None = None
    best_fav = 0.0
    cage_hi: float | None = None
    cage_lo: float | None = None
    cage_peak = -1e9
    max_dd = 0.0
    curve: list[list[float]] = []

    for t, px in zip(ts_arr, px_arr):
        pnl = _open_leg_pnl(legs, px, pt_usd, spread)
        if pnl < max_dd:
            max_dd = pnl
        curve.append([round(t, 1), round(pnl, 3)])
        move = (px - entry_px) * primary_dir

        if state == "SINGLE":
            if move >= 0.85 * atr:
                state = "TRAIL"
                best_fav = move
                l1_sl = entry_px + primary_dir * (0.15 * atr)
                events.append([round(t, 1), round(l1_sl, 2), "BE-SL+", primary_dir, "B"])
                continue
            hit_opp = (px <= opp_stop_px) if primary_dir > 0 else (px >= opp_stop_px)
            if hit_opp:
                legs.append({"dir": -primary_dir, "entry": opp_stop_px, "lot_mult": 1.0, "closed": False, "exit_px": 0.0, "exit_ts": 0.0})
                events.append([round(t, 1), opp_stop_px, "HARAPÓFOGÓ!", -primary_dir, "E"])
                state = "CAGE"
                hi_leg = max(entry_px, opp_stop_px)
                lo_leg = min(entry_px, opp_stop_px)
                cage_hi = round(hi_leg + 0.65 * atr, 2)
                cage_lo = round(lo_leg - 0.65 * atr, 2)
                events.append([round(t, 1), cage_hi, "KETREC↑", 1, "S"])
                events.append([round(t, 1), cage_lo, "KETREC↓", -1, "S"])
                continue

        elif state == "TRAIL":
            if move > best_fav:
                best_fav = move
            cand_sl = entry_px + primary_dir * max(0.15 * atr, best_fav - 0.65 * atr)
            if l1_sl is None or (cand_sl > l1_sl if primary_dir > 0 else cand_sl < l1_sl):
                l1_sl = cand_sl
            if (px <= l1_sl) if primary_dir > 0 else (px >= l1_sl):
                return _sim_finalize(legs, t, l1_sl, "TRAIL_SL", pt_usd, spread, events, curve, max_dd)

        elif state == "CAGE":
            if pnl <= -3.00:
                return _sim_finalize(legs, t, px, "KATASZTRÓFA_-3$", pt_usd, spread, events, curve, max_dd)
            if pnl > cage_peak:
                cage_peak = pnl
            # Ketrec kitörések (max 4 láb összesen)
            if len(legs) < 4 and cage_hi is not None and px >= cage_hi:
                legs.append({"dir": 1, "entry": cage_hi, "lot_mult": 1.0, "closed": False, "exit_px": 0.0, "exit_ts": 0.0})
                events.append([round(t, 1), cage_hi, f"L{len(legs)} KITÖR↑", 1, "E"])
                cage_hi = round(cage_hi + 0.65 * atr, 2)
            elif len(legs) < 4 and cage_lo is not None and px <= cage_lo:
                legs.append({"dir": -1, "entry": cage_lo, "lot_mult": 1.0, "closed": False, "exit_px": 0.0, "exit_ts": 0.0})
                events.append([round(t, 1), cage_lo, f"L{len(legs)} KITÖR↓", -1, "E"])
                cage_lo = round(cage_lo - 0.65 * atr, 2)
            # Nettó pozitív vagy csúcsból visszahúzott kiszállás
            if pnl >= 0.35 and cage_peak < 0.60:
                return _sim_finalize(legs, t, px, "KETREC_TP+0.35$", pt_usd, spread, events, curve, max_dd)
            if cage_peak >= 0.60 and pnl <= max(0.35, cage_peak - 0.30):
                return _sim_finalize(legs, t, px, "KETREC_TRAIL", pt_usd, spread, events, curve, max_dd)

    return _sim_finalize(legs, ts_arr[-1], px_arr[-1], "IDŐKORLÁT", pt_usd, spread, events, curve, max_dd)


def _sim_t2_gyors_vagas_fordulas(
    ts_arr: list[float],
    px_arr: list[float],
    start_ts: float,
    entry_px: float,
    primary_dir: int,
    atr: float,
    spread: float,
    pt_usd: float,
) -> dict[str, Any]:
    legs = [{"dir": primary_dir, "entry": entry_px, "lot_mult": 1.0, "closed": False, "exit_px": 0.0, "exit_ts": 0.0}]
    events: list[list[Any]] = [[round(start_ts, 1), round(entry_px, 2), "L1 NYIT", primary_dir, "E"]]
    reversed_flag = False
    trail_on = False
    best_fav = 0.0
    sl_px = entry_px - primary_dir * (0.75 * atr)
    active_dir = primary_dir
    active_entry = entry_px
    max_dd = 0.0
    curve: list[list[float]] = []

    for t, px in zip(ts_arr, px_arr):
        pnl = _open_leg_pnl(legs, px, pt_usd, spread)
        if pnl < max_dd:
            max_dd = pnl
        curve.append([round(t, 1), round(pnl, 3)])
        move = (px - active_entry) * active_dir

        if not reversed_flag:
            if not trail_on and move >= 0.75 * atr:
                trail_on = True
                best_fav = move
                sl_px = active_entry + active_dir * max(0.10 * atr, best_fav - 0.65 * atr)
                events.append([round(t, 1), round(sl_px, 2), "TRAIL", active_dir, "B"])
            elif trail_on:
                if move > best_fav:
                    best_fav = move
                cand = active_entry + active_dir * max(0.10 * atr, best_fav - 0.65 * atr)
                sl_px = max(sl_px, cand) if active_dir > 0 else min(sl_px, cand)
            if (px <= sl_px) if active_dir > 0 else (px >= sl_px):
                if trail_on:
                    return _sim_finalize(legs, t, sl_px, "TRAIL_SL", pt_usd, spread, events, curve, max_dd)
                legs[0]["closed"] = True
                legs[0]["exit_px"] = sl_px
                legs[0]["exit_ts"] = t
                events.append([round(t, 1), round(sl_px, 2), "VÁG+FORDUL", -primary_dir, "E"])
                reversed_flag = True
                active_dir = -primary_dir
                active_entry = sl_px
                trail_on = False
                best_fav = 0.0
                sl_px = active_entry - active_dir * (0.85 * atr)
                legs.append({"dir": active_dir, "entry": active_entry, "lot_mult": 1.0, "closed": False, "exit_px": 0.0, "exit_ts": 0.0})
        else:
            if not trail_on and move >= 0.75 * atr:
                trail_on = True
                best_fav = move
                sl_px = active_entry + active_dir * max(0.10 * atr, best_fav - 0.75 * atr)
                events.append([round(t, 1), round(sl_px, 2), "REV TRAIL", active_dir, "B"])
            elif trail_on:
                if move > best_fav:
                    best_fav = move
                cand = active_entry + active_dir * max(0.10 * atr, best_fav - 0.75 * atr)
                sl_px = max(sl_px, cand) if active_dir > 0 else min(sl_px, cand)
            if (px <= sl_px) if active_dir > 0 else (px >= sl_px):
                return _sim_finalize(legs, t, sl_px, "REV_TRAIL" if trail_on else "REV_SL", pt_usd, spread, events, curve, max_dd)

    return _sim_finalize(legs, ts_arr[-1], px_arr[-1], "IDŐKORLÁT", pt_usd, spread, events, curve, max_dd)


def _sim_t3_korai_besl(
    ts_arr: list[float],
    px_arr: list[float],
    start_ts: float,
    entry_px: float,
    primary_dir: int,
    atr: float,
    spread: float,
    pt_usd: float,
) -> dict[str, Any]:
    legs = [{"dir": primary_dir, "entry": entry_px, "lot_mult": 1.0, "closed": False, "exit_px": 0.0, "exit_ts": 0.0}]
    events: list[list[Any]] = [[round(start_ts, 1), round(entry_px, 2), "L1 NYIT", primary_dir, "E"]]
    sl_px = entry_px - primary_dir * (1.05 * atr)
    be_on = False
    trail_on = False
    best_fav = 0.0
    max_dd = 0.0
    curve: list[list[float]] = []

    for t, px in zip(ts_arr, px_arr):
        pnl = _open_leg_pnl(legs, px, pt_usd, spread)
        if pnl < max_dd:
            max_dd = pnl
        curve.append([round(t, 1), round(pnl, 3)])
        move = (px - entry_px) * primary_dir

        if not be_on and move >= 0.65 * atr:
            be_on = True
            sl_px = entry_px + primary_dir * (0.08 * atr)
            events.append([round(t, 1), round(sl_px, 2), "BE-SL+0.08", primary_dir, "B"])
        if not trail_on and move >= 1.20 * atr:
            trail_on = True
            best_fav = move
        if trail_on:
            if move > best_fav:
                best_fav = move
            cand = entry_px + primary_dir * max(0.08 * atr, best_fav - 0.60 * atr)
            sl_px = max(sl_px, cand) if primary_dir > 0 else min(sl_px, cand)

        if (px <= sl_px) if primary_dir > 0 else (px >= sl_px):
            rsn = "TRAIL_SL" if trail_on else ("BE_SL" if be_on else "HARD_SL")
            return _sim_finalize(legs, t, sl_px, rsn, pt_usd, spread, events, curve, max_dd)

    return _sim_finalize(legs, ts_arr[-1], px_arr[-1], "IDŐKORLÁT", pt_usd, spread, events, curve, max_dd)


def _sim_t4_lepcsos_piramis(
    ts_arr: list[float],
    px_arr: list[float],
    start_ts: float,
    entry_px: float,
    primary_dir: int,
    atr: float,
    spread: float,
    pt_usd: float,
) -> dict[str, Any]:
    legs = [{"dir": primary_dir, "entry": entry_px, "lot_mult": 1.0, "closed": False, "exit_px": 0.0, "exit_ts": 0.0}]
    events: list[list[Any]] = [[round(start_ts, 1), round(entry_px, 2), "L1 NYIT", primary_dir, "E"]]
    l1_sl = entry_px - primary_dir * (1.05 * atr)
    l2_sl: float | None = None
    l2_added = False
    peak_pnl = -1e9
    trail_on = False
    max_dd = 0.0
    curve: list[list[float]] = []

    for t, px in zip(ts_arr, px_arr):
        move = (px - entry_px) * primary_dir
        if (not l2_added) and move >= 0.65 * atr:
            l2_added = True
            l1_sl = entry_px + primary_dir * (0.10 * atr)
            l2_sl = px - primary_dir * (0.85 * atr)
            legs.append({"dir": primary_dir, "entry": px, "lot_mult": 1.0, "closed": False, "exit_px": 0.0, "exit_ts": 0.0})
            events.append([round(t, 1), round(px, 2), "L2 PIRAMIS", primary_dir, "E"])
            events.append([round(t, 1), round(l1_sl, 2), "L1 BE-SL+", primary_dir, "B"])

        # Egyedi SL ellenőrzés
        if not legs[0]["closed"] and ((px <= l1_sl) if primary_dir > 0 else (px >= l1_sl)):
            legs[0]["closed"] = True
            legs[0]["exit_px"] = l1_sl
            legs[0]["exit_ts"] = t
            events.append([round(t, 1), round(l1_sl, 2), "L1 SL", primary_dir, "X"])
        if len(legs) > 1 and not legs[1]["closed"] and l2_sl is not None:
            if (px <= l2_sl) if primary_dir > 0 else (px >= l2_sl):
                legs[1]["closed"] = True
                legs[1]["exit_px"] = l2_sl
                legs[1]["exit_ts"] = t
                events.append([round(t, 1), round(l2_sl, 2), "L2 SL", primary_dir, "X"])

        pnl = _open_leg_pnl(legs, px, pt_usd, spread)
        if pnl < max_dd:
            max_dd = pnl
        curve.append([round(t, 1), round(pnl, 3)])
        if all(lg["closed"] for lg in legs):
            return _sim_finalize(legs, t, px, "PIRAMIS_SL" if l2_added else "HARD_SL", pt_usd, spread, events, curve, max_dd)

        if pnl > peak_pnl:
            peak_pnl = pnl
        if peak_pnl >= 1.20:
            trail_on = True
        if trail_on and pnl <= peak_pnl - (0.65 * atr * pt_usd * sum(1 for lg in legs if not lg["closed"])):
            return _sim_finalize(legs, t, px, "PIRAMIS_TRAIL", pt_usd, spread, events, curve, max_dd)

    return _sim_finalize(legs, ts_arr[-1], px_arr[-1], "IDŐKORLÁT", pt_usd, spread, events, curve, max_dd)


def _sim_t5_kitartas_wide(
    ts_arr: list[float],
    px_arr: list[float],
    start_ts: float,
    entry_px: float,
    primary_dir: int,
    atr: float,
    spread: float,
    pt_usd: float,
) -> dict[str, Any]:
    legs = [{"dir": primary_dir, "entry": entry_px, "lot_mult": 1.0, "closed": False, "exit_px": 0.0, "exit_ts": 0.0}]
    events: list[list[Any]] = [[round(start_ts, 1), round(entry_px, 2), "L1 NYIT", primary_dir, "E"]]
    sl_px = entry_px - primary_dir * (1.60 * atr)
    trail_on = False
    best_fav = 0.0
    max_dd = 0.0
    curve: list[list[float]] = []

    for t, px in zip(ts_arr, px_arr):
        pnl = _open_leg_pnl(legs, px, pt_usd, spread)
        if pnl < max_dd:
            max_dd = pnl
        curve.append([round(t, 1), round(pnl, 3)])
        move = (px - entry_px) * primary_dir

        if not trail_on and move >= 1.40 * atr:
            trail_on = True
            best_fav = move
            sl_px = entry_px + primary_dir * max(0.20 * atr, best_fav - 0.70 * atr)
            events.append([round(t, 1), round(sl_px, 2), "WIDE TRAIL", primary_dir, "B"])
        elif trail_on:
            if move > best_fav:
                best_fav = move
            cand = entry_px + primary_dir * max(0.20 * atr, best_fav - 0.70 * atr)
            sl_px = max(sl_px, cand) if primary_dir > 0 else min(sl_px, cand)

        if (px <= sl_px) if primary_dir > 0 else (px >= sl_px):
            return _sim_finalize(legs, t, sl_px, "WIDE_TRAIL" if trail_on else "WIDE_SL", pt_usd, spread, events, curve, max_dd)

    return _sim_finalize(legs, ts_arr[-1], px_arr[-1], "IDŐKORLÁT", pt_usd, spread, events, curve, max_dd)


def _sim_t6_hatralas_uj_csatater(
    ts_arr: list[float],
    px_arr: list[float],
    start_ts: float,
    entry_px: float,
    primary_dir: int,
    atr: float,
    spread: float,
    pt_usd: float,
    sac_atr: float = 2.2,
) -> dict[str, Any]:
    """Hátrálás új csatatérre:
    - L1 (+primary_dir) nyitása; ha +0.80 ATR-t megy, BE-SL (+0.12) + 0.65 ATR trail.
    - Ha -0.85 ATR-re nyom az ellenfél: L1 marad, új csatatér nyitás (-primary_dir) S1-gyel!
    - Az új irányban (+0.70 ATR -> 0.55 ATR trail; ha zöldben zárul és megy tovább, max 3 összláb).
    - Leszakadt L1 feláldozása >= sac_atr * ATR távolságnál.
    - Nettó kosár >= +$0.35 -> PAIR_RESCUE azonnali zárás mindennel!
    """
    legs = [{"dir": primary_dir, "entry": entry_px, "lot_mult": 1.0, "closed": False, "exit_px": 0.0, "exit_ts": 0.0}]
    events: list[list[Any]] = [[round(start_ts, 1), round(entry_px, 2), "L1 NYIT", primary_dir, "E"]]
    retreat_px = round(entry_px - primary_dir * (0.85 * atr), 2)
    sac_px = round(entry_px - primary_dir * (sac_atr * atr), 2)
    events.append([round(start_ts, 1), retreat_px, "ÚJ CSATATÉR", -primary_dir, "S"])
    events.append([round(start_ts, 1), sac_px, f"ÁLDOZ {sac_atr:.1f}ATR", 0, "S"])

    mode = "L1_ONLY"  # L1_ONLY | L1_TRAIL | RETREAT
    l1_sl: float | None = None
    l1_best = 0.0
    act_idx: int | None = None
    act_sl: float | None = None
    act_best = 0.0
    act_trail_on = False
    reentry_anchor: float | None = None
    max_dd = 0.0
    curve: list[list[float]] = []

    for t, px in zip(ts_arr, px_arr):
        pnl = _open_leg_pnl(legs, px, pt_usd, spread)
        if pnl < max_dd:
            max_dd = pnl
        curve.append([round(t, 1), round(pnl, 3)])

        if mode == "L1_ONLY":
            mv = (px - entry_px) * primary_dir
            if mv >= 0.80 * atr:
                mode = "L1_TRAIL"
                l1_best = mv
                l1_sl = entry_px + primary_dir * (0.12 * atr)
                events.append([round(t, 1), round(l1_sl, 2), "L1 BE-SL+", primary_dir, "B"])
                continue
            if (px <= retreat_px) if primary_dir > 0 else (px >= retreat_px):
                mode = "RETREAT"
                legs.append({"dir": -primary_dir, "entry": retreat_px, "lot_mult": 1.0, "closed": False, "exit_px": 0.0, "exit_ts": 0.0})
                act_idx = len(legs) - 1
                act_sl = retreat_px + primary_dir * (0.95 * atr)
                act_best = 0.0
                act_trail_on = False
                events.append([round(t, 1), retreat_px, "HÁTRÁL S1", -primary_dir, "E"])
                continue

        elif mode == "L1_TRAIL":
            mv = (px - entry_px) * primary_dir
            if mv > l1_best:
                l1_best = mv
            cand = entry_px + primary_dir * max(0.12 * atr, l1_best - 0.65 * atr)
            if l1_sl is None or (cand > l1_sl if primary_dir > 0 else cand < l1_sl):
                l1_sl = cand
            if (px <= l1_sl) if primary_dir > 0 else (px >= l1_sl):
                return _sim_finalize(legs, t, l1_sl, "L1_TRAIL_SL", pt_usd, spread, events, curve, max_dd)

        elif mode == "RETREAT":
            # 1) Leszakadt L1 feláldozása, ha a csatatér teljesen áthelyeződött
            if not legs[0]["closed"]:
                if (px <= sac_px) if primary_dir > 0 else (px >= sac_px):
                    legs[0]["closed"] = True
                    legs[0]["exit_px"] = sac_px
                    legs[0]["exit_ts"] = t
                    events.append([round(t, 1), sac_px, "L1 ÁLDOZAT", primary_dir, "X"])

            # 2) PAIR_RESCUE ha a teljes kosár >= +$0.35
            pnl = _open_leg_pnl(legs, px, pt_usd, spread)
            if pnl >= 0.35:
                return _sim_finalize(legs, t, px, "PAIR_RESCUE+0.35$", pt_usd, spread, events, curve, max_dd)

            # 3) Katasztrófafék
            if pnl <= -3.20:
                return _sim_finalize(legs, t, px, "KATASZTRÓFA_-3.2$", pt_usd, spread, events, curve, max_dd)

            # 4) Aktív visszavonulási láb menedzselése
            new_dir = -primary_dir
            if act_idx is not None and not legs[act_idx]["closed"]:
                aleg = legs[act_idx]
                amv = (px - aleg["entry"]) * new_dir
                if not act_trail_on and amv >= 0.70 * atr:
                    act_trail_on = True
                    act_best = amv
                    act_sl = aleg["entry"] + new_dir * max(0.12 * atr, act_best - 0.55 * atr)
                    events.append([round(t, 1), round(act_sl, 2), "S TRAIL", new_dir, "B"])
                elif act_trail_on:
                    if amv > act_best:
                        act_best = amv
                    cand = aleg["entry"] + new_dir * max(0.12 * atr, act_best - 0.55 * atr)
                    act_sl = max(act_sl, cand) if new_dir > 0 else min(act_sl, cand)
                if act_sl is not None and ((px <= act_sl) if new_dir > 0 else (px >= act_sl)):
                    aleg["closed"] = True
                    aleg["exit_px"] = act_sl
                    aleg["exit_ts"] = t
                    events.append([round(t, 1), round(act_sl, 2), "S ZÁR" if act_trail_on else "S SL", new_dir, "X"])
                    if legs[0]["closed"]:
                        return _sim_finalize(legs, t, px, "RETREAT_DONE", pt_usd, spread, events, curve, max_dd)
                    reentry_anchor = act_sl
                    act_idx = None
                    act_sl = None
                    act_trail_on = False
                    act_best = 0.0
            elif reentry_anchor is not None and len(legs) < 3:
                # Ha L1 még él és az új irány tovább nyomul, újabb hátráló láb (max 3 összláb)
                if (px - reentry_anchor) * new_dir >= 0.55 * atr:
                    legs.append({"dir": new_dir, "entry": px, "lot_mult": 1.0, "closed": False, "exit_px": 0.0, "exit_ts": 0.0})
                    act_idx = len(legs) - 1
                    act_sl = px - new_dir * (0.95 * atr)
                    reentry_anchor = None
                    events.append([round(t, 1), round(px, 2), f"HÁTRÁL S{len(legs)-1}", new_dir, "E"])

    return _sim_finalize(legs, ts_arr[-1], px_arr[-1], "IDŐKORLÁT", pt_usd, spread, events, curve, max_dd)


def simulate_doctrines(
    ts_arr: list[float],
    px_arr: list[float],
    start_ts: float,
    end_ts: float,
    entry_px: float,
    primary_dir: int,
    atr: float,
    spread: float,
    pt_usd: float,
    real_pnl: float,
    real_n_legs: int,
    real_mae: float,
    real_events: list[list[Any]],
) -> dict[str, dict[str, Any]]:
    horizon_end = min(end_ts + 300.0, start_ts + 600.0)
    idx0 = bisect.bisect_left(ts_arr, start_ts)
    idx1 = bisect.bisect_right(ts_arr, horizon_end)
    sim_ts = ts_arr[idx0:idx1]
    sim_px = px_arr[idx0:idx1]
    if len(sim_ts) < 2:
        sim_ts = [start_ts, end_ts if end_ts > start_ts else start_ts + 1.0]
        sim_px = [entry_px, entry_px]

    # T0 valós görbe közelítés (egyenletes/trade pontok)
    t0_curve = [
        [round(start_ts, 1), 0.0],
        [round(end_ts, 1), round(real_pnl, 3)],
    ]
    res: dict[str, dict[str, Any]] = {
        "T0_VALOS": {
            "pnl": round(real_pnl, 2),
            "max_dd": round(abs(min(0.0, real_mae)), 2),
            "n_legs": real_n_legs,
            "exit_reason": "VALÓS",
            "events": real_events[:24],
            "curve": t0_curve,
        },
        "T1_HARAPOFOGO": _sim_t1_harapofogo(sim_ts, sim_px, start_ts, entry_px, primary_dir, atr, spread, pt_usd),
        "T2_GYORS_VAGAS_FORDULAS": _sim_t2_gyors_vagas_fordulas(sim_ts, sim_px, start_ts, entry_px, primary_dir, atr, spread, pt_usd),
        "T3_KORAI_BESL": _sim_t3_korai_besl(sim_ts, sim_px, start_ts, entry_px, primary_dir, atr, spread, pt_usd),
        "T4_LEPCSOS_PIRAMIS": _sim_t4_lepcsos_piramis(sim_ts, sim_px, start_ts, entry_px, primary_dir, atr, spread, pt_usd),
        "T5_KITARTAS_WIDE": _sim_t5_kitartas_wide(sim_ts, sim_px, start_ts, entry_px, primary_dir, atr, spread, pt_usd),
        "T6_HATRALAS_UJ_CSATATER": _sim_t6_hatralas_uj_csatater(sim_ts, sim_px, start_ts, entry_px, primary_dir, atr, spread, pt_usd, sac_atr=2.2),
    }
    return res


def _classify_regime(
    ts_arr: list[float],
    px_arr: list[float],
    start_ts: float,
    end_ts: float,
    entry_px: float,
    primary_dir: int,
    atr: float,
) -> tuple[str, float, float]:
    horizon_end = min(end_ts + 300.0, start_ts + 600.0)
    idx0 = bisect.bisect_left(ts_arr, start_ts)
    idx1 = bisect.bisect_right(ts_arr, horizon_end)
    seg = px_arr[idx0:idx1]
    if not seg:
        return "OLDALAZÁS_CHOP", 0.0, 0.0
    excs = [(p - entry_px) * primary_dir for p in seg]
    fav_exc = max(excs)
    adv_exc = -min(excs)
    px_60 = _lookup_price(ts_arr, px_arr, start_ts + 60.0)
    net_60 = ((px_60 - entry_px) * primary_dir) if px_60 is not None else 0.0

    if fav_exc >= 1.2 * atr and net_60 > 0.5 * atr:
        return "TREND_VELÜNK", round(fav_exc, 1), round(adv_exc, 1)
    if adv_exc >= 1.2 * atr and net_60 < -0.5 * atr:
        return "LEROHANÁS", round(fav_exc, 1), round(adv_exc, 1)
    if fav_exc >= 0.6 * atr and adv_exc >= 0.8 * atr:
        return "VISSZAFORDULÁS", round(fav_exc, 1), round(adv_exc, 1)
    return "OLDALAZÁS_CHOP", round(fav_exc, 1), round(adv_exc, 1)


def segment_battles(
    con: sqlite3.Connection,
    since_ts: float,
    until_ts: float,
    spread: float,
    pt_usd: float,
) -> list[dict[str, Any]]:
    trows = con.execute(
        """SELECT ticket, side, lot, entry_ts, exit_ts, dur_s, pnl, be_sl_fired, be_sl_delay_s, mfe, mae
           FROM trades WHERE entry_ts BETWEEN ? AND ? ORDER BY entry_ts ASC""",
        (float(since_ts), float(until_ts)),
    ).fetchall()
    if not trows:
        return []

    groups: list[list[tuple[Any, ...]]] = []
    cur: list[tuple[Any, ...]] = [trows[0]]
    cur_end = float(trows[0][4] or trows[0][3])
    for r in trows[1:]:
        ents = float(r[3])
        exts = float(r[4] or ents)
        if ents <= cur_end + 15.0:
            cur.append(r)
            if exts > cur_end:
                cur_end = exts
        else:
            groups.append(cur)
            cur = [r]
            cur_end = exts
    groups.append(cur)

    battles: list[dict[str, Any]] = []
    for bid, g in enumerate(groups, start=1):
        start_ts = min(float(x[3]) for x in g)
        end_ts = max(float(x[4] or x[3]) for x in g)
        horizon_end = min(end_ts + 300.0, start_ts + 600.0)
        ts_arr, px_arr = _load_terrain(con, start_ts - 60.0, horizon_end)
        if not ts_arr:
            continue

        aud_rows = con.execute(
            """SELECT ts, pb, arm, defcon, cmd_dir, exec_status, sp_blk, post_blk, cmds_n, cmds,
                      pos_n, pend_n, be_n, net_pl, hmm_blk, hmm_rsn, mid, atr, smc, mtf_b, comp, align, raw_json
               FROM hud_audit WHERE ts BETWEEN ? AND ? ORDER BY ts ASC""",
            (start_ts - 30.0, end_ts + 30.0),
        ).fetchall()

        entry_px = _lookup_price(ts_arr, px_arr, start_ts) or px_arr[0]
        atrs = [float(r[17]) for r in aud_rows if r[17] and float(r[17]) > 5.0]
        atr = float(statistics.median(atrs)) if atrs else 60.0

        buy_n = sum(1 for x in g if str(x[1]).upper() == "BUY")
        sell_n = len(g) - buy_n
        primary_side = "BUY" if buy_n >= sell_n else "SELL"
        primary_dir = 1 if primary_side == "BUY" else -1
        real_pnl = sum(float(x[6] or 0.0) for x in g)
        be_count = sum(1 for x in g if x[7])
        mfe_max = max(float(x[9] or 0.0) for x in g)
        mae_min = min(float(x[10] or 0.0) for x in g)

        # Valós események a térképre (nyitás, zárás, BE-SL, blokkok)
        real_events: list[list[Any]] = []
        for x in g:
            tk, sd, lot, ents, exts, dur, pnl, be_f, be_d, mfe, mae = x
            sd_d = 1 if str(sd).upper() == "BUY" else -1
            epx = _lookup_price(ts_arr, px_arr, float(ents)) or entry_px
            xpx = _lookup_price(ts_arr, px_arr, float(exts or ents)) or epx
            real_events.append([round(float(ents), 1), round(epx, 2), f"#{tk} {sd}", sd_d, "E"])
            real_events.append([round(float(exts or ents), 1), round(xpx, 2), f"ZÁR ${float(pnl or 0):+.2f}", sd_d, "X"])
            if be_f and be_d is not None:
                bts = float(ents) + float(be_d)
                bpx = _lookup_price(ts_arr, px_arr, bts) or epx
                real_events.append([round(bts, 1), round(bpx, 2), "BE-SL", sd_d, "B"])

        # Fontosabb blokkok a hud_audit-ból
        blk_seen = set()
        for r in aud_rows:
            ts_a = float(r[0])
            blk_txt = str(r[7] or r[6] or "").strip()
            if blk_txt and not blk_txt.startswith("OK:") and blk_txt not in blk_seen:
                blk_seen.add(blk_txt)
                mpx = float(r[16] or 0.0) or _lookup_price(ts_arr, px_arr, ts_a) or entry_px
                real_events.append([round(ts_a, 1), round(mpx, 2), blk_txt[:22], 0, "K"])
                if len(blk_seen) >= 4:
                    break

        first_aud = None
        for r in aud_rows:
            if float(r[0]) >= start_ts - 5.0:
                first_aud = r
                break
        if first_aud is None and aud_rows:
            first_aud = aud_rows[0]

        smc = str(first_aud[18] or "") if first_aud else ""
        mtf_b = str(first_aud[19] or "") if first_aud else ""
        pb = str(first_aud[1] or "") if first_aud else ""
        tcn = _extract_tcn_label(str(first_aud[22] or "")) if first_aud else ""

        regime, fav_exc, adv_exc = _classify_regime(
            ts_arr, px_arr, start_ts, end_ts, entry_px, primary_dir, atr
        )
        doctrines = simulate_doctrines(
            ts_arr, px_arr, start_ts, end_ts, entry_px, primary_dir, atr, spread, pt_usd,
            real_pnl, len(g), mae_min, real_events,
        )
        best_doc = max(DOCTRINES[1:], key=lambda d: doctrines[d[0]]["pnl"])[0]
        terrain = _downsample_pairs(
            [[round(t, 1), round(p, 2)] for t, p in zip(ts_arr, px_arr)], 340
        )

        battles.append(
            {
                "id": bid,
                "start_ts": round(start_ts, 1),
                "end_ts": round(end_ts, 1),
                "start_str": _fmt_ts(start_ts),
                "end_str": _fmt_ts(end_ts),
                "dur_s": round(max(0.0, end_ts - start_ts), 0),
                "side": primary_side,
                "dir": primary_dir,
                "entry_px": round(entry_px, 2),
                "atr": round(atr, 1),
                "n_legs": len(g),
                "be_n": be_count,
                "real_pnl": round(real_pnl, 2),
                "mfe": round(mfe_max, 2),
                "mae": round(mae_min, 2),
                "fav_exc": fav_exc,
                "adv_exc": adv_exc,
                "smc": smc,
                "mtf": mtf_b,
                "pb": pb,
                "tcn": tcn,
                "regime": regime,
                "best_doc": best_doc,
                "best_pnl": doctrines[best_doc]["pnl"],
                "real_events": real_events[:28],
                "doctrines": doctrines,
                "terrain": terrain,
                "chronicle": _build_chronicle(aud_rows),
            }
        )
    return battles


def compute_scorecard(battles: list[dict[str, Any]]) -> dict[str, Any]:
    overall: dict[str, dict[str, Any]] = {}
    for did, label in DOCTRINES:
        pnls = [b["doctrines"][did]["pnl"] for b in battles]
        dds = [b["doctrines"][did]["max_dd"] for b in battles]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        best_cnt = sum(1 for b in battles if b["best_doc"] == did) if did != "T0_VALOS" else 0
        avg_w = (sum(wins) / len(wins)) if wins else 0.0
        avg_l = (sum(losses) / len(losses)) if losses else 0.0
        overall[did] = {
            "label": label,
            "total_pnl": round(sum(pnls), 2),
            "wr": round(100.0 * len(wins) / max(1, len(pnls)), 1),
            "max_dd": round(max(dds) if dds else 0.0, 2),
            "avg_w": round(avg_w, 2),
            "avg_l": round(avg_l, 2),
            "rr": round(abs(avg_w / avg_l), 2) if avg_l < -1e-6 else 0.0,
            "best_cnt": best_cnt,
            "n": len(pnls),
        }

    by_regime: dict[str, dict[str, Any]] = {}
    for reg in REGIMES:
        rb = [b for b in battles if b["regime"] == reg]
        if not rb:
            continue
        reg_entry: dict[str, Any] = {"n": len(rb)}
        for did, _ in DOCTRINES:
            reg_entry[did] = round(sum(b["doctrines"][did]["pnl"] for b in rb), 2)
        by_regime[reg] = reg_entry

    return {"overall": overall, "by_regime": by_regime}


def render_html(
    symbol: str,
    spread: float,
    pt_usd: float,
    since_str: str,
    until_str: str,
    battles: list[dict[str, Any]],
    scorecard: dict[str, Any],
) -> str:
    payload = json.dumps(
        {
            "symbol": symbol,
            "spread": spread,
            "pt_usd": pt_usd,
            "doctrines": DOCTRINES,
            "colors": DOCTRINE_COLORS,
            "regimes": REGIMES,
            "scorecard": scorecard,
            "battles": battles,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )

    sc_rows = []
    for did, lbl in DOCTRINES:
        st = scorecard["overall"][did]
        col = DOCTRINE_COLORS[did]
        pnl_cls = "pos" if st["total_pnl"] > 0 else ("neg" if st["total_pnl"] < 0 else "")
        sc_rows.append(
            f"<tr><td><span class='dot' style='background:{col}'></span>{html.escape(lbl)}</td>"
            f"<td class='{pnl_cls}'><b>${st['total_pnl']:+.2f}</b></td>"
            f"<td>{st['wr']:.1f}%</td>"
            f"<td>${st['max_dd']:.2f}</td>"
            f"<td>${st['avg_w']:+.2f} / ${st['avg_l']:+.2f}</td>"
            f"<td>{st['rr']:.2f}</td>"
            f"<td>{st['best_cnt'] if did != 'T0_VALOS' else '-'}</td></tr>"
        )
    sc_html = "\n".join(sc_rows)

    reg_rows = []
    for reg in REGIMES:
        rd = scorecard["by_regime"].get(reg)
        if not rd:
            continue
        cells = [f"<td><b>{html.escape(reg)}</b> ({rd['n']})</td>"]
        best_v = max(rd[d] for d, _ in DOCTRINES[1:])
        for did, _ in DOCTRINES:
            v = rd[did]
            cls = "pos" if v > 0 else ("neg" if v < 0 else "")
            if did != "T0_VALOS" and v == best_v:
                cls += " bestcell"
            cells.append(f"<td class='{cls}'>${v:+.2f}</td>")
        reg_rows.append("<tr>" + "".join(cells) + "</tr>")
    reg_html = "\n".join(reg_rows)

    doc_btns = "\n".join(
        f"<button class='doc-btn' data-doc='{did}' style='--dc:{DOCTRINE_COLORS[did]}'>{html.escape(lbl)}</button>"
        for did, lbl in DOCTRINES[1:]
    )

    return f"""<!DOCTYPE html>
<html lang="hu">
<head>
<meta charset="utf-8">
<title>Csata-Térkép & Hadijáték — {html.escape(symbol)}</title>
<style>
  :root {{
    --bg: #0b1017; --panel: #111827; --card: #161f30; --border: #253249;
    --txt: #e5e7eb; --muted: #94a3b8; --pos: #22c55e; --neg: #ef4444; --acc: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--txt); font-size: 13px; }}
  header {{ padding: 10px 16px; background: var(--panel); border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; }}
  header h1 {{ margin: 0; font-size: 16px; letter-spacing: 0.3px; }}
  header .sub {{ color: var(--muted); font-size: 12px; }}
  .scorebar {{ display: grid; grid-template-columns: 1.15fr 1fr; gap: 10px; padding: 10px 16px; background: #0e1522; border-bottom: 1px solid var(--border); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ padding: 4px 7px; border-bottom: 1px solid #1e293b; text-align: right; white-space: nowrap; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; }}
  .pos {{ color: var(--pos); }} .neg {{ color: var(--neg); }}
  .bestcell {{ background: rgba(34,197,94,0.12); font-weight: 700; }}
  .dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; }}
  .layout {{ display: grid; grid-template-columns: 295px 1fr; height: calc(100vh - 215px); min-height: 540px; }}
  .sidebar {{ background: var(--panel); border-right: 1px solid var(--border); display: flex; flex-direction: column; overflow: hidden; }}
  .filters {{ padding: 8px; border-bottom: 1px solid var(--border); display: flex; gap: 6px; }}
  .filters select {{ flex: 1; background: var(--card); color: var(--txt); border: 1px solid var(--border); border-radius: 4px; padding: 4px; font-size: 11px; }}
  .blist {{ overflow-y: auto; flex: 1; }}
  .bitem {{ padding: 7px 10px; border-bottom: 1px solid #1b2538; cursor: pointer; }}
  .bitem:hover {{ background: #182338; }}
  .bitem.active {{ background: #1e314f; border-left: 3px solid var(--acc); }}
  .bitem .top {{ display: flex; justify-content: space-between; font-weight: 600; }}
  .bitem .meta {{ font-size: 11px; color: var(--muted); margin-top: 2px; display: flex; justify-content: space-between; }}
  .badge {{ font-size: 10px; padding: 1px 5px; border-radius: 3px; background: #1f2937; color: #cbd5e1; }}
  .main {{ display: flex; flex-direction: column; overflow: hidden; padding: 10px 14px; gap: 8px; }}
  .bhead {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }}
  .doc-btns {{ display: flex; gap: 5px; flex-wrap: wrap; }}
  .doc-btn {{ background: var(--card); color: var(--txt); border: 1px solid var(--border); border-radius: 4px; padding: 4px 9px; cursor: pointer; font-size: 11.5px; }}
  .doc-btn.active {{ border-color: var(--dc); background: rgba(56,189,248,0.14); font-weight: 700; box-shadow: inset 0 -2px 0 var(--dc); }}
  .map-wrap {{ position: relative; background: #0a101b; border: 1px solid var(--border); border-radius: 6px; padding: 4px; }}
  canvas {{ display: block; width: 100%; }}
  #battleInfo {{ display: flex; gap: 14px; flex-wrap: wrap; font-size: 12px; color: var(--muted); background: var(--card); padding: 6px 10px; border-radius: 4px; border: 1px solid var(--border); }}
  #battleInfo b {{ color: var(--txt); }}
  .chron-wrap {{ flex: 1; min-height: 110px; overflow-y: auto; background: var(--panel); border: 1px solid var(--border); border-radius: 6px; }}
  .chron-wrap table td {{ text-align: left; font-size: 11px; padding: 3px 6px; }}
</style>
</head>
<body>
<header>
  <h1>⚔️ Csata-Térkép & Hadijáték Atlasz — {html.escape(symbol)} ({len(battles)} csata)</h1>
  <div class="sub">{html.escape(since_str)} → {html.escape(until_str)} | spread={spread} | pt_usd={pt_usd} | ↑/↓ nyilakkal léptethetsz</div>
</header>
<div class="scorebar">
  <div>
    <table>
      <tr><th>Doktrína</th><th>Össz PnL</th><th>WR%</th><th>Max DD</th><th>Avg W / L</th><th>RR</th><th>Legjobb</th></tr>
      {sc_html}
    </table>
  </div>
  <div>
    <table>
      <tr><th>Csatatér (db)</th><th>T0 Valós</th><th>T1 Harapó</th><th>T2 Vág+F</th><th>T3 BE-SL</th><th>T4 Piramis</th><th>T5 Kitartás</th><th>T6 Hátrál</th></tr>
      {reg_html}
    </table>
  </div>
</div>
<div class="layout">
  <aside class="sidebar">
    <div class="filters">
      <select id="sortSel">
        <option value="worst">Legnagyobb bukó</option>
        <option value="best">Legnagyobb nyerő</option>
        <option value="time">Időrend</option>
      </select>
      <select id="regSel">
        <option value="ALL">Minden terep</option>
        <option value="TREND_VELÜNK">TREND_VELÜNK</option>
        <option value="LEROHANÁS">LEROHANÁS</option>
        <option value="VISSZAFORDULÁS">VISSZAFORDULÁS</option>
        <option value="OLDALAZÁS_CHOP">OLDALAZÁS_CHOP</option>
      </select>
    </div>
    <div class="blist" id="blist"></div>
  </aside>
  <main class="main">
    <div class="bhead">
      <div id="btitle" style="font-size:14px;font-weight:700;">—</div>
      <div class="doc-btns" id="docBtns">{doc_btns}</div>
    </div>
    <div id="battleInfo"></div>
    <div class="map-wrap"><canvas id="mapCanvas" height="295"></canvas></div>
    <div class="map-wrap"><canvas id="pnlCanvas" height="95"></canvas></div>
    <div class="chron-wrap">
      <table>
        <thead><tr><th>Idő</th><th>Ár</th><th>ATR</th><th>PB / ARM</th><th>SMC / MTF / TCN</th><th>Poz / PL</th><th>Parancs / Blokk</th></tr></thead>
        <tbody id="chronBody"></tbody>
      </table>
    </div>
  </main>
</div>
<script>
const DATA = {payload};
let activeDoc = "T1_HARAPOFOGO";
let filtered = [...DATA.battles];
let selectedId = null;

function fmtPnl(v) {{ return (v >= 0 ? "+" : "") + "$" + v.toFixed(2); }}
function fmtTime(ts) {{
  const d = new Date(ts * 1000);
  return d.toTimeString().slice(0, 8);
}}

function applyFilters() {{
  const sort = document.getElementById("sortSel").value;
  const reg = document.getElementById("regSel").value;
  filtered = DATA.battles.filter(b => reg === "ALL" || b.regime === reg);
  if (sort === "worst") filtered.sort((a, b) => a.real_pnl - b.real_pnl);
  else if (sort === "best") filtered.sort((a, b) => b.real_pnl - a.real_pnl);
  else filtered.sort((a, b) => a.start_ts - b.start_ts);
  renderList();
  if (filtered.length > 0 && !filtered.some(b => b.id === selectedId)) {{
    selectBattle(filtered[0].id);
  }} else if (filtered.length === 0) {{
    selectedId = null;
  }}
}}

function renderList() {{
  const el = document.getElementById("blist");
  el.innerHTML = filtered.map(b => {{
    const pcls = b.real_pnl > 0 ? "pos" : (b.real_pnl < 0 ? "neg" : "");
    const dp = b.doctrines[activeDoc].pnl;
    const dcls = dp > b.real_pnl ? "pos" : (dp < b.real_pnl ? "neg" : "");
    return `<div class="bitem ${{b.id === selectedId ? 'active' : ''}}" onclick="selectBattle(${{b.id}})">
      <div class="top">
        <span>#${{b.id}} ${{b.start_str}} ${{b.side}} (${{b.n_legs}})</span>
        <span class="${{pcls}}">${{fmtPnl(b.real_pnl)}}</span>
      </div>
      <div class="meta">
        <span class="badge">${{b.regime}}</span>
        <span>${{activeDoc.slice(0,2)}}: <b class="${{dcls}}">${{fmtPnl(dp)}}</b></span>
      </div>
    </div>`;
  }}).join("");
}}

function selectBattle(id) {{
  selectedId = id;
  renderList();
  const b = DATA.battles.find(x => x.id === id);
  if (!b) return;
  const dObj = b.doctrines[activeDoc];
  const dCol = DATA.colors[activeDoc];
  const diff = dObj.pnl - b.real_pnl;
  document.getElementById("btitle").innerHTML =
    `Csata #${{b.id}} (${{b.start_str}}–${{b.end_str}}, ${{b.dur_s}}s) · ${{b.side}} @ ${{b.entry_px.toFixed(2)}} · <span class="badge">${{b.regime}}</span>`;
  document.getElementById("battleInfo").innerHTML =
    `<span>Valós: <b class="${{b.real_pnl>=0?'pos':'neg'}}">${{fmtPnl(b.real_pnl)}}</b> (${{b.n_legs}} láb, BE=${{b.be_n}})</span>` +
    `<span>${{activeDoc}}: <b style="color:${{dCol}}">${{fmtPnl(dObj.pnl)}}</b> (${{dObj.exit_reason}}, ${{dObj.n_legs}} láb, DD=$${{dObj.max_dd.toFixed(2)}})</span>` +
    `<span>Eltérés: <b class="${{diff>=0?'pos':'neg'}}">${{fmtPnl(diff)}}</b></span>` +
    `<span>ATR: <b>$${{b.atr.toFixed(1)}}</b></span>` +
    `<span>SMC/MTF/TCN: <b>${{b.smc||'?'}} / ${{b.mtf||'?'}} / ${{b.tcn||'?'}}</b></span>` +
    `<span>Legjobb haditerv: <b>${{b.best_doc}} (${{fmtPnl(b.best_pnl)}})</b></span>`;
  drawMap(b, dObj, dCol);
  drawPnl(b, dObj, dCol);
  renderChronicle(b);
}}

function fitCanvas(cv) {{
  const dpr = window.devicePixelRatio || 1;
  const w = cv.parentElement.clientWidth - 8;
  const h = parseInt(cv.getAttribute("height"), 10);
  cv.width = Math.max(300, w) * dpr;
  cv.height = h * dpr;
  cv.style.width = Math.max(300, w) + "px";
  cv.style.height = h + "px";
  const ctx = cv.getContext("2d");
  ctx.scale(dpr, dpr);
  return {{ ctx, w: Math.max(300, w), h }};
}}

function drawMap(b, dObj, dCol) {{
  const {{ ctx, w, h }} = fitCanvas(document.getElementById("mapCanvas"));
  ctx.clearRect(0, 0, w, h);
  const pts = b.terrain;
  if (!pts || pts.length < 2) return;
  const padL = 62, padR = 16, padT = 18, padB = 24;
  const pw = w - padL - padR, ph = h - padT - padB;
  const tMin = pts[0][0], tMax = pts[pts.length - 1][0];
  let pMin = Infinity, pMax = -Infinity;
  for (const [, p] of pts) {{ if (p < pMin) pMin = p; if (p > pMax) pMax = p; }}
  pMin = Math.min(pMin, b.entry_px - b.atr * 1.0);
  pMax = Math.max(pMax, b.entry_px + b.atr * 1.0);
  for (const ev of (dObj.events || [])) {{
    if (ev[1] < pMin) pMin = ev[1];
    if (ev[1] > pMax) pMax = ev[1];
  }}
  const pr = Math.max(10, pMax - pMin);
  pMin -= pr * 0.08; pMax += pr * 0.08;
  const X = t => padL + ((t - tMin) / Math.max(1, tMax - tMin)) * pw;
  const Y = p => padT + (1 - (p - pMin) / (pMax - pMin)) * ph;

  // Háttér rács
  ctx.strokeStyle = "#172033"; ctx.lineWidth = 1;
  ctx.font = "10px monospace"; ctx.fillStyle = "#64748b";
  for (let i = 0; i <= 4; i++) {{
    const p = pMin + (pMax - pMin) * (i / 4);
    const y = Y(p);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    ctx.fillText(p.toFixed(0), 6, y + 3);
  }}
  for (let i = 0; i <= 5; i++) {{
    const t = tMin + (tMax - tMin) * (i / 5);
    const x = X(t);
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, h - padB); ctx.stroke();
    ctx.fillText(fmtTime(t), x - 22, h - 6);
  }}

  // Valós csata-idősáv kiemelés
  const bx1 = X(b.start_ts), bx2 = X(b.end_ts);
  ctx.fillStyle = "rgba(56,189,248,0.06)";
  ctx.fillRect(bx1, padT, Math.max(2, bx2 - bx1), ph);

  // Entry & +-0.85 ATR vonalak
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = "#475569";
  ctx.beginPath(); ctx.moveTo(padL, Y(b.entry_px)); ctx.lineTo(w - padR, Y(b.entry_px)); ctx.stroke();
  ctx.strokeStyle = "rgba(245,158,11,0.35)";
  ctx.beginPath(); ctx.moveTo(padL, Y(b.entry_px + 0.85 * b.atr)); ctx.lineTo(w - padR, Y(b.entry_px + 0.85 * b.atr)); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(padL, Y(b.entry_px - 0.85 * b.atr)); ctx.lineTo(w - padR, Y(b.entry_px - 0.85 * b.atr)); ctx.stroke();
  ctx.setLineDash([]);

  // 1s árfolyam terep
  ctx.strokeStyle = "#e2e8f0"; ctx.lineWidth = 1.6;
  ctx.beginPath();
  pts.forEach(([t, p], i) => {{ if (i === 0) ctx.moveTo(X(t), Y(p)); else ctx.lineTo(X(t), Y(p)); }});
  ctx.stroke();

  // Szimulált doktrína STOP / KETREC vonalak
  for (const ev of (dObj.events || [])) {{
    if (ev[4] === "S") {{
      const y = Y(ev[1]);
      ctx.setLineDash([6, 3]); ctx.strokeStyle = dCol; ctx.lineWidth = 1.3;
      ctx.beginPath(); ctx.moveTo(X(ev[0]), y); ctx.lineTo(w - padR, y); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = dCol; ctx.font = "10px sans-serif";
      ctx.fillText(ev[2] + " " + ev[1].toFixed(0), Math.min(w - 110, X(ev[0]) + 4), y - 3);
    }}
  }}

  // Valós események (fehér/zöld/piros)
  ctx.font = "bold 10px sans-serif";
  for (const ev of (b.real_events || [])) {{
    const x = X(ev[0]), y = Y(ev[1]), kind = ev[4];
    if (kind === "E") {{
      ctx.fillStyle = ev[3] > 0 ? "#22c55e" : "#ef4444";
      ctx.beginPath();
      if (ev[3] > 0) {{ ctx.moveTo(x, y - 6); ctx.lineTo(x - 5, y + 4); ctx.lineTo(x + 5, y + 4); }}
      else {{ ctx.moveTo(x, y + 6); ctx.lineTo(x - 5, y - 4); ctx.lineTo(x + 5, y - 4); }}
      ctx.closePath(); ctx.fill();
    }} else if (kind === "X") {{
      ctx.strokeStyle = "#f8fafc"; ctx.lineWidth = 1.8;
      ctx.beginPath(); ctx.moveTo(x - 4, y - 4); ctx.lineTo(x + 4, y + 4); ctx.moveTo(x + 4, y - 4); ctx.lineTo(x - 4, y + 4); ctx.stroke();
    }} else if (kind === "B") {{
      ctx.fillStyle = "#38bdf8";
      ctx.fillRect(x - 3, y - 3, 6, 6);
    }} else if (kind === "K") {{
      ctx.fillStyle = "rgba(251,191,36,0.9)";
      ctx.beginPath(); ctx.arc(x, y, 3.2, 0, Math.PI * 2); ctx.fill();
    }}
  }}

  // Szimulált doktrína belépő/kilépő szellem-jelek
  for (const ev of (dObj.events || [])) {{
    const x = X(ev[0]), y = Y(ev[1]), kind = ev[4];
    if (kind === "E") {{
      ctx.strokeStyle = dCol; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(x, y, 6, 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = dCol; ctx.fillText(ev[2], x + 7, y - 5);
    }} else if (kind === "X") {{
      ctx.fillStyle = dCol; ctx.beginPath(); ctx.arc(x, y, 4.5, 0, Math.PI * 2); ctx.fill();
      ctx.fillText(ev[2], Math.min(w - 95, x + 6), y + 12);
    }} else if (kind === "B") {{
      ctx.strokeStyle = dCol; ctx.lineWidth = 1.5;
      ctx.strokeRect(x - 4, y - 4, 8, 8);
    }}
  }}
}}

function drawPnl(b, dObj, dCol) {{
  const {{ ctx, w, h }} = fitCanvas(document.getElementById("pnlCanvas"));
  ctx.clearRect(0, 0, w, h);
  const c0 = b.doctrines.T0_VALOS.curve || [];
  const c1 = dObj.curve || [];
  if (c1.length < 2) return;
  const padL = 62, padR = 16, padT = 10, padB = 18;
  const pw = w - padL - padR, ph = h - padT - padB;
  const tMin = Math.min(c0[0]?.[0] ?? c1[0][0], c1[0][0]);
  const tMax = Math.max(c0[c0.length - 1]?.[0] ?? c1[c1.length - 1][0], c1[c1.length - 1][0]);
  let vMin = -0.5, vMax = 0.5;
  for (const [, v] of c0.concat(c1)) {{ if (v < vMin) vMin = v; if (v > vMax) vMax = v; }}
  const vr = Math.max(0.5, vMax - vMin); vMin -= vr * 0.1; vMax += vr * 0.1;
  const X = t => padL + ((t - tMin) / Math.max(1, tMax - tMin)) * pw;
  const Y = v => padT + (1 - (v - vMin) / (vMax - vMin)) * ph;

  ctx.strokeStyle = "#334155"; ctx.setLineDash([3, 3]);
  ctx.beginPath(); ctx.moveTo(padL, Y(0)); ctx.lineTo(w - padR, Y(0)); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "#64748b"; ctx.font = "10px monospace";
  ctx.fillText("$" + vMax.toFixed(1), 6, padT + 8);
  ctx.fillText("$0.0", 6, Y(0) + 3);
  ctx.fillText("$" + vMin.toFixed(1), 6, h - padB);

  // T0 valós
  ctx.strokeStyle = "#94a3b8"; ctx.lineWidth = 1.6;
  ctx.beginPath();
  c0.forEach(([t, v], i) => {{ if (i === 0) ctx.moveTo(X(t), Y(v)); else ctx.lineTo(X(t), Y(v)); }});
  ctx.stroke();
  // Kiválasztott doktrína
  ctx.strokeStyle = dCol; ctx.lineWidth = 2.0;
  ctx.beginPath();
  c1.forEach(([t, v], i) => {{ if (i === 0) ctx.moveTo(X(t), Y(v)); else ctx.lineTo(X(t), Y(v)); }});
  ctx.stroke();
  ctx.fillStyle = dCol; ctx.font = "bold 10px sans-serif";
  ctx.fillText(`${{activeDoc}} PnL görbe (szürke = T0 Valós)`, padL + 6, padT + 10);
}}

function renderChronicle(b) {{
  const tb = document.getElementById("chronBody");
  tb.innerHTML = (b.chronicle || []).map(c =>
    `<tr>
      <td>${{c.t}}</td>
      <td>${{c.mid.toFixed(1)}}</td>
      <td>${{c.atr.toFixed(0)}}</td>
      <td>${{c.pb}} / ${{c.arm}}</td>
      <td>${{c.smc}} / ${{c.mtf}} / ${{c.tcn}}</td>
      <td>${{c.pos}} / ${{fmtPnl(c.pl)}}</td>
      <td>${{c.cmds || c.post_blk || c.sp_blk || c.hmm || c.exec}}</td>
    </tr>`
  ).join("");
}}

document.querySelectorAll(".doc-btn").forEach(btn => {{
  btn.addEventListener("click", () => {{
    activeDoc = btn.dataset.doc;
    document.querySelectorAll(".doc-btn").forEach(b => b.classList.toggle("active", b.dataset.doc === activeDoc));
    if (selectedId !== null) selectBattle(selectedId);
  }});
}});
document.querySelector(`.doc-btn[data-doc="${{activeDoc}}"]`)?.classList.add("active");
document.getElementById("sortSel").addEventListener("change", applyFilters);
document.getElementById("regSel").addEventListener("change", applyFilters);
window.addEventListener("keydown", e => {{
  if (!filtered.length) return;
  const idx = filtered.findIndex(b => b.id === selectedId);
  if (e.key === "ArrowDown" && idx < filtered.length - 1) selectBattle(filtered[idx + 1].id);
  else if (e.key === "ArrowUp" && idx > 0) selectBattle(filtered[idx - 1].id);
}});
window.addEventListener("resize", () => {{ if (selectedId !== null) selectBattle(selectedId); }});
applyFilters();
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Helyi Csata-Térkép & Hadijáték Atlasz")
    ap.add_argument("--db", default="/data/LGBM_copilot/lab/commander_lab.db")
    ap.add_argument("--since", default="00:15")
    ap.add_argument("--until", default="")
    ap.add_argument("--symbol", default="BTCUSD")
    ap.add_argument("--spread", type=float, default=5.0)
    ap.add_argument("--pt-usd", type=float, default=0.01)
    ap.add_argument("--out", default="/data/LGBM_copilot/lab/battle_map.html")
    ap.add_argument("--json-out", default="/data/LGBM_copilot/lab/battle_wargame.json")
    args = ap.parse_args()

    today = time.strftime("%Y-%m-%d")
    con = sqlite3.connect(args.db)
    max_ts = con.execute("SELECT COALESCE(MAX(exit_ts), 0) FROM trades").fetchone()[0] or time.time()
    since_ts = _parse_time_arg(args.since, today)
    until_ts = _parse_time_arg(args.until, today) if args.until else float(max_ts) + 1.0

    battles = segment_battles(con, since_ts, until_ts, args.spread, args.pt_usd)
    scorecard = compute_scorecard(battles)
    con.close()

    since_str = _fmt_dt(since_ts)
    until_str = _fmt_dt(min(until_ts, float(max_ts)))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    html_str = render_html(args.symbol, args.spread, args.pt_usd, since_str, until_str, battles, scorecard)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html_str)

    # JSON összefoglaló (görbék nélkül, kompakt elemzéshez)
    summary_battles = [
        {k: v for k, v in b.items() if k not in ("terrain", "chronicle", "doctrines")}
        | {
            "doctrine_pnls": {d: b["doctrines"][d]["pnl"] for d, _ in DOCTRINES},
            "doctrine_exits": {d: b["doctrines"][d]["exit_reason"] for d, _ in DOCTRINES},
        }
        for b in battles
    ]
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "symbol": args.symbol,
                "since": since_str,
                "until": until_str,
                "spread": args.spread,
                "pt_usd": args.pt_usd,
                "n_battles": len(battles),
                "scorecard": scorecard,
                "battles": summary_battles,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    kb = os.path.getsize(args.out) / 1024.0
    print(f"=== CSATA-TÉRKÉP KÉSZ: {args.symbol} | {len(battles)} csata | {since_str} -> {until_str} ===")
    print(f"HTML: {args.out} ({kb:.1f} KB) | JSON: {args.json_out}\n")
    print("--- ÖSSZESÍTETT DOKTRÍNA RANGLISTA ---")
    print(f"{'Doktrína':26s} | {'PnL':>8s} | {'WR%':>5s} | {'MaxDD':>6s} | {'AvgW / AvgL':>15s} | {'RR':>4s} | {'Legjobb':>7s}")
    for did, lbl in DOCTRINES:
        st = scorecard["overall"][did]
        print(
            f"{lbl:26s} | ${st['total_pnl']:+7.2f} | {st['wr']:4.1f}% | ${st['max_dd']:5.2f} | "
            f"${st['avg_w']:+6.2f} / ${st['avg_l']:+6.2f} | {st['rr']:4.2f} | {str(st['best_cnt']) if did != 'T0_VALOS' else '-':>7s}"
        )

    print("\n--- CSATATÉR MÁTRIX (PnL doktrínánként) ---")
    hdr = f"{'Terep (db)':22s} | " + " | ".join(f"{d[:2]:>7s}" for d, _ in DOCTRINES)
    print(hdr)
    for reg in REGIMES:
        rd = scorecard["by_regime"].get(reg)
        if not rd:
            continue
        reg_lbl = f"{reg} ({rd['n']})"
        vals = " | ".join(f"${rd[d]:+6.2f}" for d, _ in DOCTRINES)
        print(f"{reg_lbl:22s} | {vals}")

    print("\n--- TOP 5 LEGCSÚNYABB CSATA & NYERTES 'MI-LETT-VOLNA-HA' TAKTIKA ---")
    for b in sorted(battles, key=lambda x: x["real_pnl"])[:5]:
        print(
            f"  #{b['id']:3d} {b['start_str']} {b['side']:4s} ({b['n_legs']} láb) [{b['regime']:14s}] "
            f"| Valós=${b['real_pnl']:+6.2f} | Legjobb={b['best_doc']} (${b['best_pnl']:+6.2f}, "
            f"{b['doctrines'][b['best_doc']]['exit_reason']}) | T1=${b['doctrines']['T1_HARAPOFOGO']['pnl']:+6.2f} "
            f"| SMC={b['smc']} MTF={b['mtf']} ATR=${b['atr']:.0f}"
        )


if __name__ == "__main__":
    main()
