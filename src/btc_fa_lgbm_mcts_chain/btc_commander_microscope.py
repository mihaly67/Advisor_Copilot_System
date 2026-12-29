#!/usr/bin/env python3
"""
btc_commander_microscope.py
===========================
Standalone, zero-dependency (stdlib-only) forensic microscope for the BTCUSD
Fa-LGBM+MCTS Commander. Cross-references all 4 live log streams:
  1. /data/LGBM_copilot/logs/btc_hud_audit.jsonl       (L2/L3/L4/Post-L4/HMM/Advisor)
  2. /data/LGBM_copilot/logs/copilot_decisions_BTCUSD.jsonl (snap/exec/bait_eval)
  3. /data/LGBM_copilot/logs/btc_nsa_sigint_leadlag_fa_lgbm_mcts.jsonl (0.5s price tape)
  4. /data/LGBM_copilot/logs/grid55_analytics.csv + /data/tmp/smc_live_trader.log

Outputs a Markdown report with:
  1. Window Summary
  2. Contradiction & Self-Cancelling Matrix (C1-C6)
  3. Counterfactual Value of Each Blocker (+60s / +180s directional move)
  4. Trade-by-Trade Microscope (-30s entry, hold transitions, exit, +60s)
"""

import argparse
import bisect
import collections
import csv
import datetime as dt
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

AUDIT_LOG = "/data/LGBM_copilot/logs/btc_hud_audit.jsonl"
DECISIONS_LOG = "/data/LGBM_copilot/logs/copilot_decisions_BTCUSD.jsonl"
SIGINT_LOG = "/data/LGBM_copilot/logs/btc_nsa_sigint_leadlag_fa_lgbm_mcts.jsonl"
GRID_CSV = "/data/LGBM_copilot/logs/grid55_analytics.csv"
TRADER_LOG = "/data/tmp/smc_live_trader.log"


def _parse_time_arg(val: str, default_date: str) -> float:
    s = val.strip()
    if re.fullmatch(r"\d{1,2}:\d{2}(:\d{2})?", s):
        s = f"{default_date} {s}"
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M"):
        try:
            d = dt.datetime.strptime(s, fmt)
            return time.mktime(d.timetuple())
        except ValueError:
            continue
    raise ValueError(f"Invalid datetime format: {val!r}")


def _fmt_ts(ts: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(ts))


def _fmt_dt(ts: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))


def _bias_to_dir(bias: str) -> int:
    b = str(bias or "").upper()
    if "BULL" in b or b in ("LONG", "BUY"):
        return 1
    if "BEAR" in b or b in ("SHORT", "SELL"):
        return -1
    return 0


def _dir_label(d: Any) -> str:
    try:
        v = int(d or 0)
    except Exception:
        v = 0
    if v > 0:
        return "▲LONG"
    if v < 0:
        return "▼SHORT"
    return "●NEUT"


def _short_hmm_rsn(rsn: str) -> str:
    s = str(rsn or "").strip()
    if not s:
        return "NONE"
    return s.split("(", 1)[0].strip()[:28]


def _short_sp_blk(sp_blk: str) -> str:
    s = str(sp_blk or "").strip()
    if not s:
        return "NONE"
    if s.startswith("NO_EFF_DIR"):
        return "NO_EFF_DIR"
    if s.startswith("EXEC_COOLDOWN"):
        return "EXEC_COOLDOWN"
    if s.startswith("OK:"):
        return s[:22]
    return s.split("(", 1)[0].strip()[:28]


def _load_audit_rows(path: str, t_lo: float, t_hi: float) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            ts = float(r.get("ts", 0.0) or 0.0)
            if t_lo <= ts <= t_hi:
                rows.append(r)
    rows.sort(key=lambda x: float(x.get("ts", 0.0) or 0.0))
    return rows


def _load_decisions(path: str, t_lo: float, t_hi: float) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    snaps: List[Dict[str, Any]] = []
    execs: List[Dict[str, Any]] = []
    if not os.path.exists(path):
        return snaps, execs
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            ts = float(r.get("ts", 0.0) or 0.0)
            if ts < t_lo or ts > t_hi:
                continue
            typ = r.get("type")
            if typ == "snap":
                snaps.append(r)
            elif typ in ("exec", "close"):
                execs.append(r)
    snaps.sort(key=lambda x: float(x.get("ts", 0.0) or 0.0))
    execs.sort(key=lambda x: float(x.get("ts", 0.0) or 0.0))
    return snaps, execs


def _load_sigint_prices(path: str, t_lo: float, t_hi: float) -> Tuple[List[float], List[float]]:
    ts_list: List[float] = []
    px_list: List[float] = []
    if not os.path.exists(path):
        return ts_list, px_list
    last_ts = 0.0
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            # Fast timestamp pre-filter avoids JSON-decoding 150MB of irrelevant lines
            m = re.search(r'"ts"\s*:\s*([0-9]+(?:\.[0-9]+)?)', line)
            if not m:
                continue
            ts = float(m.group(1))
            if ts < t_lo - 60.0 or ts > t_hi + 220.0:
                continue
            if ts - last_ts < 0.8:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            px = float(r.get("ic_mid", 0.0) or r.get("futures_mid", 0.0) or 0.0)
            if px > 100.0:
                ts_list.append(ts)
                px_list.append(px)
                last_ts = ts
    return ts_list, px_list


def _load_grid_csv(path: str, t_lo: float, t_hi: float) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for r in reader:
            raw_ts = (r.get("timestamp") or "").strip()
            if not raw_ts:
                continue
            try:
                ts = time.mktime(dt.datetime.strptime(raw_ts[:19], "%Y-%m-%d %H:%M:%S").timetuple())
            except Exception:
                continue
            if t_lo - 60.0 <= ts <= t_hi + 60.0:
                try:
                    bid = float(r.get("bid", 0.0) or 0.0)
                    ask = float(r.get("ask", 0.0) or 0.0)
                except Exception:
                    bid, ask = 0.0, 0.0
                rows.append({
                    "ts": ts,
                    "bias": str(r.get("bias", "") or "").upper(),
                    "sweep": str(r.get("sweep_zone", "") or ""),
                    "mid": 0.5 * (bid + ask) if bid > 0 and ask > 0 else 0.0,
                })
    rows.sort(key=lambda x: x["ts"])
    return rows


def _nearest_before(items: List[Dict[str, Any]], ts_keys: List[float], target: float, max_age: float = 30.0) -> Optional[Dict[str, Any]]:
    if not items:
        return None
    idx = bisect.bisect_right(ts_keys, target) - 1
    if idx < 0:
        return None
    if target - ts_keys[idx] > max_age:
        return None
    return items[idx]


def _lookup_price(ts_list: List[float], px_list: List[float], target: float, max_gap: float = 15.0) -> Optional[float]:
    if not ts_list:
        return None
    idx = bisect.bisect_left(ts_list, target)
    best_i = None
    best_d = 1e18
    for cand in (idx - 1, idx):
        if 0 <= cand < len(ts_list):
            d = abs(ts_list[cand] - target)
            if d < best_d:
                best_d = d
                best_i = cand
    if best_i is None or best_d > max_gap:
        return None
    return px_list[best_i]


def _parse_trader_log(
    path: str, t_lo: float, t_hi: float
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    entries: List[Dict[str, Any]] = []
    sl_mods: List[Dict[str, Any]] = []
    closes: List[Dict[str, Any]] = []
    hmm_warns: List[Dict[str, Any]] = []
    if not os.path.exists(path):
        return entries, sl_mods, closes, hmm_warns

    re_ts = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),(\d+)")
    re_entry = re.compile(r"Sent to EA via Bridge:\s*(MARKET_BUY|MARKET_SELL)\|([0-9.]+)")
    re_sl = re.compile(r"Sent to EA via Bridge:\s*MODIFY_POS_SL\|(\d+)\|([0-9.]+)")
    re_close_cmd = re.compile(r"Sent to EA via Bridge:\s*CLOSE_POS\|(\d+)")
    re_close_done = re.compile(r"\[BTC EGYEDI ZÁRÁS\]\s*#(\d+)\s*(BUY|SELL)\s*PnL:\$([+-]?[0-9.]+)")
    re_hmm_brk = re.compile(r"\[TICK HMM VÉSZFÉK\]\s*([^—]+)")
    re_hmm_shk = re.compile(r"\[HMM REZSIMSOKK\]\s*(\S+)\s*\|\s*Surpr=([0-9.]+)\s*KL=([0-9.]+)")

    seen_close_tks = set()
    close_cmd_ts_by_tk: Dict[int, float] = {}

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m_ts = re_ts.match(line)
            if not m_ts:
                continue
            try:
                ts = time.mktime(dt.datetime.strptime(m_ts.group(1), "%Y-%m-%d %H:%M:%S").timetuple()) + int(m_ts.group(2)) / 1000.0
            except Exception:
                continue
            if ts < t_lo - 60.0 or ts > t_hi + 60.0:
                continue

            if "Sent to EA via Bridge:" in line:
                m_e = re_entry.search(line)
                if m_e and t_lo <= ts <= t_hi:
                    entries.append({"ts": ts, "side": "BUY" if m_e.group(1) == "MARKET_BUY" else "SELL", "lot": float(m_e.group(2))})
                    continue
                m_s = re_sl.search(line)
                if m_s:
                    sl_mods.append({"ts": ts, "ticket": int(m_s.group(1)), "sl": float(m_s.group(2))})
                    continue
                m_c = re_close_cmd.search(line)
                if m_c:
                    close_cmd_ts_by_tk[int(m_c.group(1))] = ts
                    continue
            elif "[BTC EGYEDI ZÁRÁS]" in line:
                m_d = re_close_done.search(line)
                if m_d and t_lo <= ts <= t_hi:
                    tk = int(m_d.group(1))
                    if tk in seen_close_tks:
                        continue
                    seen_close_tks.add(tk)
                    closes.append({
                        "ts": ts,
                        "cmd_ts": close_cmd_ts_by_tk.get(tk, ts),
                        "ticket": tk,
                        "side": m_d.group(2),
                        "pnl": float(m_d.group(3)),
                    })
            elif "[TICK HMM VÉSZFÉK]" in line and t_lo <= ts <= t_hi:
                m_h = re_hmm_brk.search(line)
                hmm_warns.append({"ts": ts, "kind": "BRAKE", "msg": (m_h.group(1).strip() if m_h else "")[:48]})
            elif "[HMM REZSIMSOKK]" in line and t_lo <= ts <= t_hi:
                m_k = re_hmm_shk.search(line)
                if m_k:
                    hmm_warns.append({"ts": ts, "kind": "SHOCK", "msg": f"{m_k.group(1)} S={m_k.group(2)} KL={m_k.group(3)}"})
    return entries, sl_mods, closes, hmm_warns


def _pair_trades(
    entries: List[Dict[str, Any]],
    closes: List[Dict[str, Any]],
    sl_mods: List[Dict[str, Any]],
    audit_rows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    sl_by_tk: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
    for m in sl_mods:
        sl_by_tk[m["ticket"]].append(m)

    # Sort entries chronologically and match each closed ticket to the closest unmatched earlier entry of same side
    used_entries = set()
    trades: List[Dict[str, Any]] = []
    for cl in sorted(closes, key=lambda x: x["ts"]):
        side = cl["side"]
        tk = cl["ticket"]
        c_ts = cl["ts"]
        matched_idx = None
        for i, en in enumerate(entries):
            if i in used_entries:
                continue
            if en["side"] == side and en["ts"] <= c_ts:
                matched_idx = i
                # Keep advancing to prefer the most recent unmatched earlier entry for this ticket when multiple exist
                if sl_by_tk.get(tk) and en["ts"] <= sl_by_tk[tk][0]["ts"]:
                    break
        en_obj = entries[matched_idx] if matched_idx is not None else None
        if matched_idx is not None:
            used_entries.add(matched_idx)
        e_ts = en_obj["ts"] if en_obj else max(c_ts - 180.0, (audit_rows[0]["ts"] if audit_rows else c_ts - 180.0))
        tk_sls = [m for m in sl_by_tk.get(tk, []) if m["ts"] >= e_ts - 2.0 and m["ts"] <= c_ts + 2.0]
        first_sl = tk_sls[0] if tk_sls else None

        # Compute MFE/MAE from audit rows during hold (exact when pos_n==1, approx otherwise)
        hold_rows = [r for r in audit_rows if e_ts <= float(r.get("ts", 0)) <= c_ts]
        pls: List[float] = []
        be_seen = False
        unprot_rows = 0
        for r in hold_rows:
            pl_v = None
            for ps in (r.get("pos_sides") or []):
                if int(ps.get("tk", 0) or 0) == tk:
                    pl_v = float(ps.get("pl", 0.0) or 0.0)
                    break
            if pl_v is None and int(r.get("pos_n", 0) or 0) == 1:
                pl_v = float(r.get("net_pl", 0.0) or 0.0)
            if pl_v is not None:
                pls.append(pl_v)
            if int(r.get("be_n", 0) or 0) > 0:
                be_seen = True
            else:
                unprot_rows += 1
        trades.append({
            "ticket": tk,
            "side": side,
            "lot": en_obj["lot"] if en_obj else 0.01,
            "entry_ts": e_ts,
            "entry_matched": en_obj is not None,
            "exit_ts": c_ts,
            "exit_cmd_ts": cl["cmd_ts"],
            "dur_s": max(0.0, c_ts - e_ts),
            "pnl": cl["pnl"],
            "be_sl_fired": bool(first_sl is not None),
            "be_sl_delay_s": round(first_sl["ts"] - e_ts, 1) if first_sl else None,
            "be_sl_count": len(tk_sls),
            "be_seen_audit": be_seen,
            "unprot_frac": (unprot_rows / len(hold_rows)) if hold_rows else (0.0 if first_sl else 1.0),
            "mfe": max(pls) if pls else None,
            "mae": min(pls) if pls else None,
        })
    return trades


def _blocker_label(r: Dict[str, Any]) -> str:
    post_b = str(r.get("post_l4_block") or "").strip()
    if post_b:
        return f"POST_L4:{post_b.split('(', 1)[0]}"
    br = r.get("block_reasons") or {}
    sp = _short_sp_blk(br.get("spearhead", ""))
    pb = str(r.get("pb") or "")
    if pb == "AZINCOURT_HOLD":
        return "AZINCOURT_HOLD"
    if pb == "DUNKIRK_EVACUATE":
        return "DUNKIRK_EVACUATE"
    if r.get("hmm_blk"):
        return f"HMM:{_short_hmm_rsn(r.get('hmm_rsn', ''))}"
    if sp and sp != "NONE" and not sp.startswith("OK:"):
        return f"L4_SP:{sp}"
    return "OTHER_IDLE"


def build_report(
    since_ts: float,
    until_ts: float,
    max_trades: int = 30,
) -> str:
    audit_rows = _load_audit_rows(AUDIT_LOG, since_ts, until_ts)
    snaps, _ = _load_decisions(DECISIONS_LOG, since_ts - 60.0, until_ts + 60.0)
    snap_ts = [float(s.get("ts", 0.0) or 0.0) for s in snaps]
    px_ts, px_vals = _load_sigint_prices(SIGINT_LOG, since_ts, until_ts)
    grid_rows = _load_grid_csv(GRID_CSV, since_ts, until_ts)
    grid_ts = [g["ts"] for g in grid_rows]
    entries, sl_mods, closes, hmm_warns = _parse_trader_log(TRADER_LOG, since_ts, until_ts)
    trades = _pair_trades(entries, closes, sl_mods, audit_rows)

    out: List[str] = []
    out.append(f"# BTCUSD Commander Forensic Microscope")
    out.append(f"- **Ablak:** `{_fmt_dt(since_ts)}` → `{_fmt_dt(until_ts)}`")
    out.append(
        f"- **Beolvasott adatok:** `{len(audit_rows)}` HUD audit sor | `{len(snaps)}` Advisor snap | "
        f"`{len(px_vals)}` 0.5s-es árpont | `{len(grid_rows)}` SMC/grid sor | `{len(closes)}` egyedi zárás"
    )
    out.append("")

    # ── 1. WINDOW SUMMARY ────────────────────────────────────────────────────
    out.append("## 1. Ablak összefoglaló (Window Summary)")
    if trades:
        tot_pnl = sum(t["pnl"] for t in trades)
        wins = [t for t in trades if t["pnl"] > 0]
        losses = [t for t in trades if t["pnl"] <= 0]
        avg_hold = sum(t["dur_s"] for t in trades) / len(trades)
        be_pct = 100.0 * sum(1 for t in trades if t["be_sl_fired"]) / len(trades)
        avg_w = (sum(t["pnl"] for t in wins) / len(wins)) if wins else 0.0
        avg_l = (sum(t["pnl"] for t in losses) / len(losses)) if losses else 0.0
        out.append(
            f"- **Kereskedések:** `{len(trades)}` (`{len(wins)}W / {len(losses)}L`, WR `{100.0*len(wins)/len(trades):.1f}%`) | "
            f"**Nettó PnL:** **`${tot_pnl:+.2f}`** | Átlag W/L: `${avg_w:+.2f} / ${avg_l:+.2f}` | Átlag tartás: `{avg_hold:.0f}s`"
        )
        out.append(
            f"- **BE-SL pajzsot kapott (`MODIFY_POS_SL`):** `{sum(1 for t in trades if t['be_sl_fired'])}/{len(trades)}` (`{be_pct:.1f}%`)"
        )
    else:
        out.append("- **Kereskedések:** `0` lezárt egyedi jegy ebben az ablakban.")

    pb_cnt = collections.Counter(r.get("pb") for r in audit_rows)
    if pb_cnt:
        total_r = max(1, len(audit_rows))
        out.append("- **Playbook eloszlás:** " + ", ".join(f"`{k}`: {v} ({100.0*v/total_r:.1f}%)" for k, v in pb_cnt.most_common(8)))
        combo_cnt = collections.Counter(
            (r.get("pb"), r.get("arm"), _short_sp_blk((r.get("block_reasons") or {}).get("spearhead", "")), bool(r.get("hmm_blk")))
            for r in audit_rows
        )
        out.append("")
        out.append("| # | Db | % | Playbook | L3 Arm | Spearhead blokk | HMM blk |")
        out.append("|---:|---:|---:|---|---|---|---:|")
        for idx, ((pb, arm, sp, hb), cnt) in enumerate(combo_cnt.most_common(12), 1):
            out.append(f"| {idx} | {cnt} | {100.0*cnt/total_r:.1f}% | `{pb}` | `{arm}` | `{sp}` | `{'IGEN' if hb else 'nem'}` |")
    out.append("")

    # ── 2. CONTRADICTION & SELF-CANCELLING MATRIX (C1-C6) ────────────────────
    out.append("## 2. Ellentmondás és egymást kioltó utasítások mátrixa (C1–C6)")
    c1 = c2 = c3 = c4_warn = c4_filtered = c5 = c6 = 0
    c4_by_rsn: collections.Counter = collections.Counter()
    c4_filt_by_rsn: collections.Counter = collections.Counter()
    c5_examples: List[str] = []
    c1_examples: List[str] = []
    c6_pos_to_neg = 0

    for r in audit_rows:
        ts = float(r.get("ts", 0.0) or 0.0)
        pb = str(r.get("pb") or "")
        cmd_dir = int(r.get("cmd_dir", 0) or 0)
        br = r.get("block_reasons") or {}
        sp = str(br.get("spearhead") or "")
        am = str(br.get("ambush") or "")
        fl = str(br.get("flank") or "")
        hmm_blk = bool(r.get("hmm_blk"))
        hmm_rsn = _short_hmm_rsn(r.get("hmm_rsn", ""))
        post_b = str(r.get("post_l4_block") or "")
        raw_n = int(r.get("raw_cmds_n", 0) or 0)
        cmd_n = int(r.get("cmds_n", 0) or 0)
        pos_n = int(r.get("pos_n", 0) or 0)
        be_n = int(r.get("be_n", 0) or 0)

        # C1: BLITZ_SPEARHEAD + L3 NO_EFF_DIR
        if pb == "BLITZ_SPEARHEAD" and "NO_EFF_DIR" in sp:
            c1 += 1
            if len(c1_examples) < 5:
                c1_examples.append(f"`{_fmt_ts(ts)}` dir={_dir_label(cmd_dir)} arm=`{r.get('arm')}` pos={pos_n} be={be_n} sp=`{sp}` hmm={hmm_blk}")

        # C2: CANNAE_FLANK / CRECY_AMBUSH + TOTAL DEADLOCK
        if pb in ("CANNAE_FLANK", "CRECY_AMBUSH") and "NO_EFF_DIR" in sp and ("AUTO_FLANK_OFF" in fl or "AUTO_TRAPS_OFF" in am):
            c2 += 1

        # C3: PURSUIT_EXPLOIT + BLOCKED
        if pb == "PURSUIT_EXPLOIT" and ("NO_EFF_DIR" in sp or "NEED_BE_SL_SHIELD" in sp):
            c3 += 1

        # C4: L2 ATTACK vs HMM BLOCK
        if pb in ("BLITZ_SPEARHEAD", "PURSUIT_EXPLOIT", "CANNAE_FLANK", "CRECY_AMBUSH") and cmd_dir != 0 and hmm_blk:
            c4_warn += 1
            c4_by_rsn[hmm_rsn] += 1
            if "HMM" in post_b or raw_n > cmd_n:
                c4_filtered += 1
                c4_filt_by_rsn[hmm_rsn] += 1

        # C5: SMC vs MTF vs L2 DIRECTION CONFLICT
        smc_b = str(r.get("smc") or "")
        mtf_b = str((r.get("mtf") or {}).get("b") or "")
        if not smc_b:
            gr = _nearest_before(grid_rows, grid_ts, ts, max_age=45.0)
            if gr:
                smc_b = gr["bias"]
        if not mtf_b:
            sn = _nearest_before(snaps, snap_ts, ts, max_age=30.0)
            if sn:
                mtf_b = str((sn.get("mcts") or {}).get("bias") or "")
        d_smc = _bias_to_dir(smc_b)
        d_mtf = _bias_to_dir(mtf_b)
        if cmd_dir != 0 and ((d_smc != 0 and d_smc == -cmd_dir) or (d_mtf != 0 and d_mtf == -cmd_dir)):
            c5 += 1
            if len(c5_examples) < 5:
                c5_examples.append(f"`{_fmt_ts(ts)}` L2={_dir_label(cmd_dir)} (`{pb}`) vs SMC=`{smc_b or '?'}` MTF=`{mtf_b or '?'}`")

        # C6: UNPROTECTED OPEN POSITIONS
        if pos_n >= 1 and be_n == 0:
            c6 += 1

    for t in trades:
        if (not t["be_sl_fired"]) and t["mfe"] is not None and t["mfe"] >= 0.15 and t["pnl"] < 0:
            c6_pos_to_neg += 1

    tot_r = max(1, len(audit_rows))
    open_r = max(1, sum(1 for r in audit_rows if int(r.get("pos_n", 0) or 0) >= 1))
    out.append("| Kód | Ellentmondás | Esetek (sor) | Arány | Megjegyzés |")
    out.append("|---|---|---:|---:|---|")
    out.append(f"| **C1** | `BLITZ_SPEARHEAD` + L3 `NO_EFF_DIR` | `{c1}` | `{100.0*c1/tot_r:.1f}%` | L2 támadást kér, de L3 `scale_in_dir=0`-t ad |")
    out.append(f"| **C2** | `CANNAE_FLANK` / `CRECY_AMBUSH` + teljes deadlock | `{c2}` | `{100.0*c2/tot_r:.1f}%` | `NO_EFF_DIR` + `AUTO_FLANK_OFF` / `AUTO_TRAPS_OFF` egyszerre |")
    out.append(f"| **C3** | `PURSUIT_EXPLOIT` blokkolva | `{c3}` | `{100.0*c3/tot_r:.1f}%` | `NO_EFF_DIR` vagy `NEED_BE_SL_SHIELD` állítja meg |")
    out.append(f"| **C4** | L2 támadás vs `HMM_BLK` | `{c4_warn}` | `{100.0*c4_warn/tot_r:.1f}%` | Post-L4 ténylegesen szűrt: **`{c4_filtered}`** sor (a többi csak jelzés volt!) |")
    out.append(f"| **C5** | SMC / MTF vs L2 irányütközés | `{c5}` | `{100.0*c5/tot_r:.1f}%` | Ellentétes bias az Advisor és az L2 között |")
    out.append(f"| **C6** | Védtelen nyitott pozíció (`pos>=1, be=0`) | `{c6}` | `{100.0*c6/open_r:.1f}%` (nyitott idő) | Pluszból mínuszba fordult pajzs nélkül: **`{c6_pos_to_neg}`** kereskedés |")
    out.append("")

    if c4_by_rsn:
        out.append("**C4 bontás HMM ok szerint:** " + ", ".join(
            f"`{k}`: {v} jelzés ({c4_filt_by_rsn.get(k, 0)} szűrt)" for k, v in c4_by_rsn.most_common(6)
        ))
    if c1_examples:
        out.append("**C1 példák:** " + " ; ".join(c1_examples))
    if c5_examples:
        out.append("**C5 példák:** " + " ; ".join(c5_examples))
    out.append("")

    # ── 3. COUNTERFACTUAL VALUE OF EACH BLOCKER ──────────────────────────────
    out.append("## 3. Blokkolók valós ára (Megmentett veszteség vs Elszalasztott profit)")
    out.append("Összefüggő blokkolt epizódok (30s-on belül azonos `(blokkoló, cmd_dir)`), 0.5s-es `ic_mid` árfolyamszalaggal kiértékelve (`dir * (mid(t+dt) - mid(t))`).")
    out.append("")
    episodes: Dict[str, List[Tuple[float, float]]] = collections.defaultdict(list)
    last_ep_ts: Dict[Tuple[str, int], float] = {}
    for r in audit_rows:
        cmd_dir = int(r.get("cmd_dir", 0) or 0)
        if cmd_dir not in (-1, 1):
            continue
        if int(r.get("cmds_n", 0) or 0) > 0:
            continue
        ts = float(r.get("ts", 0.0) or 0.0)
        blk = _blocker_label(r)
        key = (blk, cmd_dir)
        prev_t = last_ep_ts.get(key, -1e9)
        if ts - prev_t < 30.0:
            last_ep_ts[key] = ts
            continue
        last_ep_ts[key] = ts
        p0 = float(r.get("mid", 0.0) or 0.0)
        if p0 <= 100.0:
            p0_lk = _lookup_price(px_ts, px_vals, ts, max_gap=15.0)
            p0 = p0_lk if p0_lk else 0.0
        if p0 <= 100.0:
            continue
        p60 = _lookup_price(px_ts, px_vals, ts + 60.0, max_gap=15.0)
        p180 = _lookup_price(px_ts, px_vals, ts + 180.0, max_gap=20.0)
        if p60 is None and p180 is None:
            continue
        m60 = cmd_dir * (p60 - p0) if p60 is not None else float("nan")
        m180 = cmd_dir * (p180 - p0) if p180 is not None else float("nan")
        episodes[blk].append((m60, m180))

    if episodes:
        out.append("| Blokkoló | Epizód | Átl. +60s ($) | Átl. +180s ($) | Elszalasztott >+$30 | Megmentett <-$30 | Ítélet |")
        out.append("|---|---:|---:|---:|---:|---:|---|")
        for blk, vals in sorted(episodes.items(), key=lambda kv: -len(kv[1])):
            v60 = [v[0] for v in vals if v[0] == v[0]]
            v180 = [v[1] for v in vals if v[1] == v[1]]
            ref = v180 if v180 else v60
            a60 = sum(v60) / len(v60) if v60 else 0.0
            a180 = sum(v180) / len(v180) if v180 else 0.0
            miss_pct = 100.0 * sum(1 for x in ref if x > 30.0) / max(1, len(ref))
            save_pct = 100.0 * sum(1 for x in ref if x < -30.0) / max(1, len(ref))
            if a180 >= 12.0 or (miss_pct - save_pct >= 15.0 and a180 > 0):
                verdict = "🔴 KÁROS FÉK"
            elif a180 <= -12.0 or (save_pct - miss_pct >= 15.0 and a180 < 0):
                verdict = "🟢 HASZNOS VÉDELEM"
            else:
                verdict = "⚪ SEMLEGES"
            out.append(
                f"| `{blk}` | {len(vals)} | `${a60:+.1f}` | `${a180:+.1f}` | `{miss_pct:.0f}%` | `{save_pct:.0f}%` | {verdict} |"
            )
    else:
        out.append("- Nincs elég árpontos epizód a kontrafaktuális táblázathoz.")
    out.append("")

    # ── 4. TRADE-BY-TRADE MICROSCOPE ─────────────────────────────────────────
    out.append("## 4. Kereskedésről kereskedésre nagyító (Trade-by-Trade Microscope)")
    if not trades:
        out.append("- Nincs lezárt kereskedés a kijelölt időablakban.")
    shown_trades = trades[-max_trades:]
    if len(trades) > max_trades:
        out.append(f"_(Utolsó {max_trades} / {len(trades)} kereskedés megjelenítve.)_")
        out.append("")
    for t in shown_trades:
        be_lbl = f"IGEN (+{t['be_sl_delay_s']:.0f}s, {t['be_sl_count']}×)" if t["be_sl_fired"] else "SOHA"
        mfe_s = f"${t['mfe']:+.2f}" if t["mfe"] is not None else "n/a"
        mae_s = f"${t['mae']:+.2f}" if t["mae"] is not None else "n/a"
        unp_s = f"{100.0*t['unprot_frac']:.0f}%"
        out.append(
            f"### #{t['ticket']} | **{t['side']}** {t['lot']:.2f} | "
            f"`{_fmt_ts(t['entry_ts'])}` → `{_fmt_ts(t['exit_ts'])}` ({t['dur_s']:.0f}s) | "
            f"PnL: **`${t['pnl']:+.2f}`** | BE-SL: **{be_lbl}** (védtelen idő: {unp_s}) | MFE/MAE: `{mfe_s} / {mae_s}`"
        )
        t_win_lo = t["entry_ts"] - 30.0
        t_win_hi = t["exit_ts"] + 60.0
        tl_rows = [r for r in audit_rows if t_win_lo <= float(r.get("ts", 0)) <= t_win_hi]
        # Downsample identical consecutive states while always keeping entry/exit/transitions/orders
        picked: List[Dict[str, Any]] = []
        last_sig = None
        for idx, r in enumerate(tl_rows):
            br = r.get("block_reasons") or {}
            sig = (r.get("pb"), r.get("cmd_dir"), r.get("arm"), _short_sp_blk(br.get("spearhead", "")), bool(r.get("hmm_blk")), int(r.get("cmds_n", 0) or 0), int(r.get("be_n", 0) or 0))
            is_edge = idx == 0 or idx == len(tl_rows) - 1 or abs(r["ts"] - t["entry_ts"]) <= 2.5 or abs(r["ts"] - t["exit_ts"]) <= 2.5
            if sig != last_sig or is_edge or int(r.get("cmds_n", 0) or 0) > 0:
                picked.append(r)
                last_sig = sig
        if len(picked) > 22:
            # Keep first 5, evenly sample middle, keep last 5
            head = picked[:5]
            tail = picked[-5:]
            mid_pool = picked[5:-5]
            step = max(1, len(mid_pool) // 12)
            picked = head + mid_pool[::step][:12] + tail

        out.append("| Idő | Mid | Advisor (SMC/MTF/HMM) | L2 (PB + Dir) | L3 (Arm + D) | L4 (Exec/Blokk) | Akció |")
        out.append("|---|---:|---|---|---|---|---|")
        for r in picked:
            ts = float(r.get("ts", 0))
            mid_v = float(r.get("mid", 0.0) or 0.0)
            if mid_v <= 100.0:
                lk = _lookup_price(px_ts, px_vals, ts, max_gap=15.0)
                mid_v = lk if lk else 0.0
            mid_s = f"{mid_v:.1f}" if mid_v > 100 else "—"
            smc_b = str(r.get("smc") or "")
            mtf_b = str((r.get("mtf") or {}).get("b") or "")
            if not smc_b:
                gr = _nearest_before(grid_rows, grid_ts, ts, max_age=45.0)
                smc_b = gr["bias"][:4] if gr and gr["bias"] else "?"
            else:
                smc_b = smc_b[:4]
            if not mtf_b:
                sn = _nearest_before(snaps, snap_ts, ts, max_age=30.0)
                mtf_b = str((sn.get("mcts") or {}).get("bias") or "?")[:4] if sn else "?"
            else:
                mtf_b = mtf_b[:4]
            hmm_s = f"BLK:{_short_hmm_rsn(r.get('hmm_rsn',''))[:14]}" if r.get("hmm_blk") else "OK"
            br = r.get("block_reasons") or {}
            l4_s = _short_sp_blk(br.get("spearhead", ""))
            if r.get("post_l4_block"):
                l4_s = f"POST:{r['post_l4_block'][:16]}"
            cmds_s = ",".join(str(c) for c in (r.get("cmds") or []))[:26] or f"pos={r.get('pos_n',0)} be={r.get('be_n',0)}"
            out.append(
                f"| `{_fmt_ts(ts)}` | `{mid_s}` | `{smc_b}/{mtf_b}/{hmm_s}` | `{r.get('pb')}` {_dir_label(r.get('cmd_dir'))} | "
                f"`{r.get('arm')}` D{r.get('defcon',1)} | `{l4_s}` | `{cmds_s}` |"
            )
        out.append("")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description="BTCUSD Commander Forensic Microscope")
    today = time.strftime("%Y-%m-%d")
    ap.add_argument("--date", default=today, help="Default YYYY-MM-DD for HH:MM args")
    ap.add_argument("--since", default="", help="Start time (HH:MM or YYYY-MM-DD HH:MM). Default: last 60 min")
    ap.add_argument("--until", default="", help="End time (HH:MM or YYYY-MM-DD HH:MM). Default: now")
    ap.add_argument("--max-trades", type=int, default=30, help="Max trades to detail in Section 4")
    ap.add_argument("--out", default="", help="Optional output markdown file path")
    args = ap.parse_args()

    now = time.time()
    until_ts = _parse_time_arg(args.until, args.date) if args.until else now
    since_ts = _parse_time_arg(args.since, args.date) if args.since else (until_ts - 3600.0)
    md = build_report(since_ts, until_ts, max_trades=args.max_trades)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
