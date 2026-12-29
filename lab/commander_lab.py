#!/usr/bin/env python3
"""
commander_lab.py
================
Persistent local Jules "Homokszem-Labor" (v2) — stdlib only!
Subcommands:
  sync        -- rsync logs from mx-1 and ingest idempotently into SQLite DB
  html        -- generate self-contained offline interactive HTML5 canvas replay
  record      -- record an OOS Arena experiment (Dev + Holdout JSON reports) into DB
  leaderboard -- print all experiments compared against baseline
"""

import argparse
import bisect
import collections
import datetime as dt
import html as html_mod
import json
import os
import re
import sqlite3
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

LAB_DIR = "/data/LGBM_copilot/lab"
MIRROR_DIR = os.path.join(LAB_DIR, "mirror_mx1")
DB_PATH = os.path.join(LAB_DIR, "commander_lab.db")
DEFAULT_HTML = os.path.join(LAB_DIR, "commander_replay.html")

MX1_FILES = [
    ("mx-1:/data/LGBM_copilot/logs/btc_hud_audit.jsonl", "btc_hud_audit.jsonl"),
    ("mx-1:/data/LGBM_copilot/logs/copilot_decisions_BTCUSD.jsonl", "copilot_decisions_BTCUSD.jsonl"),
    ("mx-1:/data/LGBM_copilot/logs/btc_nsa_sigint_leadlag_fa_lgbm_mcts.jsonl", "btc_nsa_sigint_leadlag_fa_lgbm_mcts.jsonl"),
    ("mx-1:/data/LGBM_copilot/logs/grid55_analytics.csv", "grid55_analytics.csv"),
    ("mx-1:/data/tmp/smc_live_trader.log", "smc_live_trader.log"),
]


def _connect(db_path: str = DB_PATH) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA journal_mode=WAL;")
    con.execute("PRAGMA synchronous=NORMAL;")
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS hud_audit (
            ts REAL PRIMARY KEY,
            pb TEXT,
            arm TEXT,
            defcon INTEGER,
            cmd_dir INTEGER,
            exec_status TEXT,
            sp_blk TEXT,
            post_blk TEXT,
            cmds_n INTEGER,
            cmds TEXT,
            pos_n INTEGER,
            pend_n INTEGER,
            be_n INTEGER,
            net_pl REAL,
            hmm_blk INTEGER,
            hmm_rsn TEXT,
            mid REAL,
            atr REAL,
            smc TEXT,
            mtf_b TEXT,
            comp REAL,
            align REAL,
            raw_json TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_hud_pb ON hud_audit(pb);

        CREATE TABLE IF NOT EXISTS price_tape (
            ts INTEGER PRIMARY KEY,
            mid REAL,
            fut_mid REAL,
            basis REAL,
            obi0 REAL,
            obi150 REAL
        );

        CREATE TABLE IF NOT EXISTS trades (
            ticket INTEGER PRIMARY KEY,
            side TEXT,
            lot REAL,
            entry_ts REAL,
            exit_ts REAL,
            dur_s REAL,
            pnl REAL,
            be_sl_fired INTEGER,
            be_sl_delay_s REAL,
            mfe REAL,
            mae REAL
        );
        CREATE INDEX IF NOT EXISTS idx_trades_exit ON trades(exit_ts);

        CREATE TABLE IF NOT EXISTS experiments (
            exp_id TEXT PRIMARY KEY,
            created_utc TEXT,
            description TEXT,
            dev_pnl REAL,
            dev_dd REAL,
            dev_wr REAL,
            dev_rr REAL,
            ho_pnl REAL,
            ho_dd REAL,
            ho_wr REAL,
            ho_rr REAL,
            combined_pnl REAL,
            tests_pass INTEGER,
            verdict TEXT
        );
        """
    )
    return con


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


def _short_sp(sp_blk: str) -> str:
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


def _short_hmm(rsn: str) -> str:
    s = str(rsn or "").strip()
    if not s:
        return "NONE"
    return s.split("(", 1)[0].strip()[:28]


def cmd_sync(args: argparse.Namespace) -> None:
    os.makedirs(MIRROR_DIR, exist_ok=True)
    if not args.skip_rsync:
        for remote, local_name in MX1_FILES:
            dest = os.path.join(MIRROR_DIR, local_name)
            r = subprocess.run(["rsync", "-az", remote, dest], capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"rsync failed for {remote}: {r.stderr.strip()}")
            sz_mb = os.path.getsize(dest) / (1024 * 1024) if os.path.exists(dest) else 0.0
            print(f"  synced {local_name} ({sz_mb:.2f} MB)")

    con = _connect(DB_PATH)
    # 1. Ingest hud_audit.jsonl
    audit_path = os.path.join(MIRROR_DIR, "btc_hud_audit.jsonl")
    hud_batch = []
    if os.path.exists(audit_path):
        with open(audit_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                ts = float(r.get("ts", 0.0) or 0.0)
                if ts <= 0:
                    continue
                br = r.get("block_reasons") or {}
                l1 = r.get("l1") or {}
                mtf = r.get("mtf") or {}
                hud_batch.append((
                    ts,
                    str(r.get("pb") or ""),
                    str(r.get("arm") or ""),
                    int(r.get("defcon", 1) or 1),
                    int(r.get("cmd_dir", 0) or 0),
                    str(r.get("exec_status") or ""),
                    str(br.get("spearhead") or ""),
                    str(r.get("post_l4_block") or ""),
                    int(r.get("cmds_n", 0) or 0),
                    json.dumps(r.get("cmds") or [], ensure_ascii=False),
                    int(r.get("pos_n", 0) or 0),
                    int(r.get("pend_n", 0) or 0),
                    int(r.get("be_n", 0) or 0),
                    float(r.get("net_pl", 0.0) or 0.0),
                    1 if r.get("hmm_blk") else 0,
                    str(r.get("hmm_rsn") or ""),
                    float(r.get("mid", 0.0) or 0.0) if r.get("mid") is not None else None,
                    float(r.get("atr", 0.0) or 0.0) if r.get("atr") is not None else None,
                    str(r.get("smc") or ""),
                    str(mtf.get("b") or ""),
                    float(l1.get("comp", 0.0) or 0.0) if l1.get("comp") is not None else None,
                    float(l1.get("align", 0.0) or 0.0) if l1.get("align") is not None else None,
                    line,
                ))
        con.executemany(
            """INSERT OR IGNORE INTO hud_audit
               (ts, pb, arm, defcon, cmd_dir, exec_status, sp_blk, post_blk, cmds_n, cmds,
                pos_n, pend_n, be_n, net_pl, hmm_blk, hmm_rsn, mid, atr, smc, mtf_b, comp, align, raw_json)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            hud_batch,
        )
        con.commit()

    # 2. Ingest price_tape (1s downsampled from 0.5s SIGINT log)
    sig_path = os.path.join(MIRROR_DIR, "btc_nsa_sigint_leadlag_fa_lgbm_mcts.jsonl")
    last_sec = con.execute("SELECT COALESCE(MAX(ts), 0) FROM price_tape").fetchone()[0] or 0
    px_batch = []
    if os.path.exists(sig_path):
        seen_sec = int(last_sec)
        re_ts = re.compile(r'"ts"\s*:\s*([0-9]+)')
        with open(sig_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                m = re_ts.search(line)
                if not m:
                    continue
                sec = int(m.group(1))
                if sec <= seen_sec:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                mid = float(r.get("ic_mid", 0.0) or r.get("futures_mid", 0.0) or 0.0)
                if mid <= 100.0:
                    continue
                px_batch.append((
                    sec,
                    mid,
                    float(r.get("futures_mid", 0.0) or 0.0),
                    float(r.get("basis_usd", 0.0) or 0.0),
                    float(r.get("obi_0_25", 0.0) or 0.0),
                    float(r.get("obi_150_500", 0.0) or 0.0),
                ))
                seen_sec = sec
                if len(px_batch) >= 10000:
                    con.executemany(
                        "INSERT OR IGNORE INTO price_tape (ts, mid, fut_mid, basis, obi0, obi150) VALUES (?,?,?,?,?,?)",
                        px_batch,
                    )
                    px_batch.clear()
        if px_batch:
            con.executemany(
                "INSERT OR IGNORE INTO price_tape (ts, mid, fut_mid, basis, obi0, obi150) VALUES (?,?,?,?,?,?)",
                px_batch,
            )
        con.commit()

    # 3. Parse trades from smc_live_trader.log
    tr_path = os.path.join(MIRROR_DIR, "smc_live_trader.log")
    if os.path.exists(tr_path):
        re_ts = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),(\d+)")
        re_entry = re.compile(r"Sent to EA via Bridge:\s*(MARKET_BUY|MARKET_SELL)\|([0-9.]+)")
        re_sl = re.compile(r"Sent to EA via Bridge:\s*MODIFY_POS_SL\|(\d+)\|([0-9.]+)")
        re_close = re.compile(r"\[BTC EGYEDI ZÁRÁS\]\s*#(\d+)\s*(BUY|SELL)\s*PnL:\$([+-]?[0-9.]+)")
        entries: List[Dict[str, Any]] = []
        sl_by_tk: Dict[int, List[float]] = collections.defaultdict(list)
        closes: List[Dict[str, Any]] = []
        seen_tks = set()
        with open(tr_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                m_t = re_ts.match(line)
                if not m_t:
                    continue
                if "Sent to EA via Bridge:" in line:
                    m_e = re_entry.search(line)
                    m_s = None if m_e else re_sl.search(line)
                    if not (m_e or m_s):
                        continue
                    ts = time.mktime(dt.datetime.strptime(m_t.group(1), "%Y-%m-%d %H:%M:%S").timetuple()) + int(m_t.group(2)) / 1000.0
                    if m_e:
                        entries.append({"ts": ts, "side": "BUY" if m_e.group(1) == "MARKET_BUY" else "SELL", "lot": float(m_e.group(2))})
                    else:
                        sl_by_tk[int(m_s.group(1))].append(ts)
                elif "[BTC EGYEDI ZÁRÁS]" in line:
                    m_c = re_close.search(line)
                    if not m_c:
                        continue
                    tk = int(m_c.group(1))
                    if tk in seen_tks:
                        continue
                    seen_tks.add(tk)
                    ts = time.mktime(dt.datetime.strptime(m_t.group(1), "%Y-%m-%d %H:%M:%S").timetuple()) + int(m_t.group(2)) / 1000.0
                    closes.append({"ts": ts, "ticket": tk, "side": m_c.group(2), "pnl": float(m_c.group(3))})

        used = set()
        tr_batch = []
        for cl in sorted(closes, key=lambda x: x["ts"]):
            side, tk, c_ts = cl["side"], cl["ticket"], cl["ts"]
            mi = None
            for i, en in enumerate(entries):
                if i in used or en["side"] != side or en["ts"] > c_ts:
                    continue
                mi = i
                if sl_by_tk.get(tk) and en["ts"] <= sl_by_tk[tk][0]:
                    break
            if mi is not None:
                used.add(mi)
                e_ts = entries[mi]["ts"]
                lot = entries[mi]["lot"]
            else:
                e_ts = c_ts
                lot = 0.01
            sls = [x for x in sl_by_tk.get(tk, []) if e_ts - 2.0 <= x <= c_ts + 2.0]
            be_fired = 1 if sls else 0
            be_delay = round(sls[0] - e_ts, 1) if sls else None
            # MFE/MAE from hud_audit when single pos or exact ticket in pos_sides
            hrows = con.execute(
                "SELECT pos_n, net_pl, raw_json FROM hud_audit WHERE ts BETWEEN ? AND ?",
                (e_ts, c_ts),
            ).fetchall()
            pls = []
            for pos_n, net_pl, raw_j in hrows:
                val = None
                try:
                    rj = json.loads(raw_j)
                    for ps in (rj.get("pos_sides") or []):
                        if int(ps.get("tk", 0) or 0) == tk:
                            val = float(ps.get("pl", 0.0) or 0.0)
                            break
                except Exception:
                    pass
                if val is None and pos_n == 1:
                    val = float(net_pl)
                if val is not None:
                    pls.append(val)
            mfe = max(pls) if pls else None
            mae = min(pls) if pls else None
            tr_batch.append((tk, side, lot, e_ts, c_ts, max(0.0, c_ts - e_ts), cl["pnl"], be_fired, be_delay, mfe, mae))
        if tr_batch:
            con.executemany(
                """INSERT OR REPLACE INTO trades
                   (ticket, side, lot, entry_ts, exit_ts, dur_s, pnl, be_sl_fired, be_sl_delay_s, mfe, mae)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                tr_batch,
            )
            con.commit()

    n_hud = con.execute("SELECT COUNT(*) FROM hud_audit").fetchone()[0]
    n_px = con.execute("SELECT COUNT(*) FROM price_tape").fetchone()[0]
    n_tr = con.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
    n_ex = con.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]
    print(f"DB READY ({DB_PATH}): hud_audit={n_hud} | price_tape={n_px} | trades={n_tr} | experiments={n_ex}")
    con.close()


def cmd_record(args: argparse.Namespace) -> None:
    with open(args.dev, "r", encoding="utf-8") as f:
        d = json.load(f)
    with open(args.holdout, "r", encoding="utf-8") as f:
        h = json.load(f)
    dev_pnl = float(d["total_pnl"])
    ho_pnl = float(h["total_pnl"])
    comb = dev_pnl + ho_pnl
    con = _connect(DB_PATH)
    con.execute(
        """INSERT OR REPLACE INTO experiments
           (exp_id, created_utc, description, dev_pnl, dev_dd, dev_wr, dev_rr,
            ho_pnl, ho_dd, ho_wr, ho_rr, combined_pnl, tests_pass, verdict)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            args.id,
            dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
            args.desc,
            round(dev_pnl, 3),
            round(float(d["worst_window_dd"]), 3),
            float(d["mean_win_rate"]),
            float(d["mean_rr_ratio"]),
            round(ho_pnl, 3),
            round(float(h["worst_window_dd"]), 3),
            float(h["mean_win_rate"]),
            float(h["mean_rr_ratio"]),
            round(comb, 3),
            int(args.tests),
            args.verdict,
        ),
    )
    con.commit()
    con.close()
    print(f"RECORDED {args.id}: Dev=${dev_pnl:+.2f} | Holdout=${ho_pnl:+.2f} | Combined=${comb:+.2f} | Tests={args.tests} | {args.verdict}")


def cmd_leaderboard(args: argparse.Namespace) -> None:
    con = _connect(DB_PATH)
    rows = con.execute(
        """SELECT exp_id, description, dev_pnl, dev_dd, dev_wr, dev_rr, ho_pnl, ho_dd, ho_wr, ho_rr, combined_pnl, tests_pass, verdict
           FROM experiments ORDER BY combined_pnl DESC"""
    ).fetchall()
    con.close()
    print("| Exp | Leírás | Dev 6w | Dev DD | HO 6w | HO DD | HO WR/RR | Össz 12w | Teszt | Ítélet |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in rows:
        print(
            f"| `{r[0]}` | {r[1]} | `${r[2]:+.2f}` | `${r[3]:.2f}` | `${r[6]:+.2f}` | `${r[7]:.2f}` | "
            f"`{r[8]:.1f}%/{r[9]:.2f}` | **`${r[10]:+.2f}`** | `{r[11]}/25` | {r[12]} |"
        )


def cmd_html(args: argparse.Namespace) -> None:
    con = _connect(DB_PATH)
    today = time.strftime("%Y-%m-%d")
    max_ts = con.execute("SELECT COALESCE(MAX(ts), 0) FROM hud_audit").fetchone()[0] or time.time()
    until_ts = _parse_time_arg(args.until, today) if args.until else float(max_ts)
    since_ts = _parse_time_arg(args.since, today) if args.since else (until_ts - 3600.0)

    px_rows = con.execute(
        "SELECT ts, mid FROM price_tape WHERE ts BETWEEN ? AND ? ORDER BY ts ASC",
        (int(since_ts), int(until_ts)),
    ).fetchall()
    # Downsample chart tape to <=1500 points for snappy HTML rendering
    step = max(1, len(px_rows) // 1500)
    chart_px = [{"t": int(r[0]), "p": round(float(r[1]), 2)} for r in px_rows[::step]]
    px_ts_full = [int(r[0]) for r in px_rows]
    px_val_full = [float(r[1]) for r in px_rows]

    def lk_px(t: float) -> Optional[float]:
        if not px_ts_full:
            return None
        idx = bisect.bisect_left(px_ts_full, int(t))
        best, bd = None, 1e18
        for c in (idx - 1, idx):
            if 0 <= c < len(px_ts_full):
                d = abs(px_ts_full[c] - t)
                if d < bd:
                    bd, best = d, px_val_full[c]
        return best if bd <= 20 else None

    tr_rows = con.execute(
        """SELECT ticket, side, lot, entry_ts, exit_ts, dur_s, pnl, be_sl_fired, be_sl_delay_s, mfe, mae
           FROM trades WHERE exit_ts BETWEEN ? AND ? ORDER BY entry_ts ASC""",
        (since_ts, until_ts),
    ).fetchall()
    trades_js = []
    for r in tr_rows:
        ep = lk_px(r[3])
        xp = lk_px(r[4])
        trades_js.append({
            "tk": r[0], "side": r[1], "lot": r[2],
            "et": round(r[3], 1), "xt": round(r[4], 1),
            "ep": round(ep, 2) if ep else None,
            "xp": round(xp, 2) if xp else None,
            "dur": round(r[5], 0), "pnl": round(r[6], 2),
            "be": bool(r[7]), "be_d": r[8],
            "mfe": round(r[9], 2) if r[9] is not None else None,
            "mae": round(r[10], 2) if r[10] is not None else None,
        })

    hrows = con.execute(
        """SELECT ts, pb, arm, defcon, cmd_dir, sp_blk, post_blk, cmds_n, pos_n, be_n, net_pl, hmm_blk, hmm_rsn, mid, smc, mtf_b
           FROM hud_audit WHERE ts BETWEEN ? AND ? ORDER BY ts ASC""",
        (since_ts, until_ts),
    ).fetchall()

    # Contradictions C1-C6
    c1 = c2 = c3 = c4 = c5 = c6 = 0
    dots = []
    episodes: Dict[str, List[float]] = collections.defaultdict(list)
    last_ep: Dict[Tuple[str, int], float] = {}
    last_dot_t = 0.0
    for r in hrows:
        ts, pb, arm, dc, cd, sp, post, cn, pn, bn, npl, hb, hrsn, mid, smc, mtf_b = r
        sp_s = _short_sp(sp)
        if pb == "BLITZ_SPEARHEAD" and "NO_EFF_DIR" in sp:
            c1 += 1
        if pb in ("CANNAE_FLANK", "CRECY_AMBUSH") and "NO_EFF_DIR" in sp:
            c2 += 1
        if pb == "PURSUIT_EXPLOIT" and ("NO_EFF_DIR" in sp or "NEED_BE_SL_SHIELD" in sp):
            c3 += 1
        if pb in ("BLITZ_SPEARHEAD", "PURSUIT_EXPLOIT", "CANNAE_FLANK", "CRECY_AMBUSH") and cd != 0 and hb:
            c4 += 1
        if cd != 0 and ((smc == "BEARISH" and cd > 0) or (smc == "BULLISH" and cd < 0) or (mtf_b == "BEARISH" and cd > 0) or (mtf_b == "BULLISH" and cd < 0)):
            c5 += 1
        if pn >= 1 and bn == 0:
            c6 += 1

        blk = None
        if post:
            blk = f"POST:{post.split('(',1)[0]}"
        elif hb and pb in ("BLITZ_SPEARHEAD", "PURSUIT_EXPLOIT", "CANNAE_FLANK"):
            blk = f"HMM:{_short_hmm(hrsn)}"
        elif sp_s in ("NO_EFF_DIR", "NEED_BE_SL_SHIELD", "CHASE_5M", "EXHAUSTED,CHASE_5M", "CTR_CVD", "MTF_DRIFT"):
            blk = sp_s

        if blk and cd in (-1, 1) and cn == 0:
            key = (blk, cd)
            if ts - last_ep.get(key, -1e9) >= 30.0:
                last_ep[key] = ts
                p0 = mid if (mid and mid > 100) else lk_px(ts)
                p180 = lk_px(ts + 180.0)
                if p0 and p180:
                    episodes[blk].append(cd * (p180 - p0))
        if blk and (ts - last_dot_t >= 6.0) and len(dots) < 600:
            pm = mid if (mid and mid > 100) else lk_px(ts)
            if pm:
                dots.append({
                    "t": round(ts, 1), "p": round(pm, 2), "blk": blk, "pb": pb,
                    "arm": arm, "cd": cd, "smc": smc or "?", "mtf": mtf_b or "?",
                    "hmm": _short_hmm(hrsn) if hb else "OK",
                })
                last_dot_t = ts

    exp_rows = con.execute(
        "SELECT exp_id, description, dev_pnl, dev_dd, ho_pnl, ho_dd, combined_pnl, tests_pass, verdict FROM experiments ORDER BY combined_pnl DESC"
    ).fetchall()
    con.close()

    blk_summary = sorted(
        [(k, len(v), sum(v) / len(v), 100.0 * sum(1 for x in v if x > 30) / len(v), 100.0 * sum(1 for x in v if x < -30) / len(v))
         for k, v in episodes.items() if len(v) > 0],
        key=lambda x: -x[1],
    )[:18]

    win_label = f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(since_ts))} → {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(until_ts))}"
    payload = json.dumps({"px": chart_px, "trades": trades_js, "dots": dots}, ensure_ascii=False)

    blk_rows_html = "\n".join(
        f"<tr><td><code>{html_mod.escape(b[0])}</code></td><td>{b[1]}</td>"
        f"<td style='color:{'#f87171' if b[2]>12 else ('#4ade80' if b[2]<-12 else '#cbd5e1')};'><b>${b[2]:+.1f}</b></td>"
        f"<td>{b[3]:.0f}%</td><td>{b[4]:.0f}%</td>"
        f"<td>{'🔴 KÁROS FÉK' if b[2]>12 else ('🟢 HASZNOS VÉDELEM' if b[2]<-12 else '⚪ SEMLEGES')}</td></tr>"
        for b in blk_summary
    )
    tr_lines = []
    for t in trades_js:
        mfe_s = f"${t['mfe']:+.2f}" if t["mfe"] is not None else "n/a"
        mae_s = f"${t['mae']:+.2f}" if t["mae"] is not None else "n/a"
        be_s = f"🛡️ +{int(t['be_d'] or 0)}s" if t["be"] else "❌ SOHA"
        p_col = "#4ade80" if t["pnl"] > 0 else "#f87171"
        t_et = time.strftime("%H:%M:%S", time.localtime(t["et"]))
        t_xt = time.strftime("%H:%M:%S", time.localtime(t["xt"]))
        tr_lines.append(
            f"<tr><td>#{t['tk']}</td><td>{t['side']} {t['lot']:.2f}</td>"
            f"<td>{t_et} → {t_xt} ({int(t['dur'])}s)</td>"
            f"<td style='color:{p_col};'><b>${t['pnl']:+.2f}</b></td>"
            f"<td>{be_s}</td><td>{mfe_s} / {mae_s}</td></tr>"
        )
    tr_rows_html = "\n".join(tr_lines)
    exp_rows_html = "\n".join(
        f"<tr><td><code>{html_mod.escape(str(e[0]))}</code></td><td>{html_mod.escape(str(e[1]))}</td>"
        f"<td>${e[2]:+.2f}</td><td>${e[3]:.2f}</td><td>${e[4]:+.2f}</td><td>${e[5]:.2f}</td>"
        f"<td><b>${e[6]:+.2f}</b></td><td>{e[7]}/25</td><td>{html_mod.escape(str(e[8]))}</td></tr>"
        for e in exp_rows
    )

    open_r = max(1, sum(1 for r in hrows if r[8] >= 1))
    html_doc = f"""<!DOCTYPE html>
<html lang="hu"><head><meta charset="utf-8">
<title>BTCUSD Commander Homokszem-Labor — Vizuális Visszajátszó</title>
<style>
  body {{ background:#0d1117; color:#e6edf3; font-family:Inter,system-ui,sans-serif; margin:16px; }}
  h1,h2 {{ color:#58a6ff; margin:10px 0 6px; }}
  .meta {{ color:#94a3b8; font-size:13px; margin-bottom:10px; }}
  .card {{ background:#161b22; border:1px solid #30363d; border-radius:8px; padding:12px; margin-bottom:14px; }}
  canvas {{ width:100%; height:360px; background:#0b0f14; border:1px solid #263040; border-radius:6px; cursor:crosshair; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
  th,td {{ border-bottom:1px solid #263040; padding:5px 8px; text-align:left; }}
  th {{ color:#93c5fd; background:#111827; }}
  .kpis {{ display:flex; gap:10px; flex-wrap:wrap; margin-bottom:10px; }}
  .kpi {{ background:#0f172a; border:1px solid #1e3a5f; border-radius:6px; padding:6px 12px; font-size:12.5px; }}
  .legend {{ font-size:12px; color:#cbd5e1; margin-top:6px; }}
  #tip {{ position:fixed; display:none; pointer-events:none; background:#111827ee; border:1px solid #3b82f6; color:#f8fafc; padding:6px 9px; border-radius:6px; font-size:12px; z-index:99; }}
</style></head><body>
<h1>BTCUSD Parancsnok Homokszem-Labor (v2)</h1>
<div class="meta">Ablak: <b>{win_label}</b> | HUD sorok: <b>{len(hrows)}</b> | Árpontok: <b>{len(chart_px)}</b> | Lezárt kötések: <b>{len(trades_js)}</b> | Blokkoló-jelölők: <b>{len(dots)}</b></div>

<div class="kpis">
  <div class="kpi"><b>C1</b> BLITZ+NO_EFF_DIR: <b>{c1}</b></div>
  <div class="kpi"><b>C2</b> FLANK/AMBUSH+NO_EFF_DIR: <b>{c2}</b></div>
  <div class="kpi"><b>C3</b> PURSUIT blokkolva: <b>{c3}</b></div>
  <div class="kpi"><b>C4</b> L2 támadás vs HMM_BLK: <b>{c4}</b></div>
  <div class="kpi"><b>C5</b> SMC/MTF vs L2 ellentét: <b>{c5}</b></div>
  <div class="kpi"><b>C6</b> Védtelen nyitott idő: <b>{100.0*c6/open_r:.1f}%</b></div>
</div>

<div class="card">
  <canvas id="cv" width="1400" height="360"></canvas>
  <div class="legend">
    <span style="color:#38bdf8;">━ BTC ár (ic_mid)</span> &nbsp;|&nbsp;
    <span style="color:#22c55e;">▲/● Belépés/Nyertes zárás</span> &nbsp;|&nbsp;
    <span style="color:#ef4444;">▼/● Vesztes zárás</span> &nbsp;|&nbsp;
    <span style="color:#f59e0b;">● NO_EFF_DIR</span> &nbsp;|&nbsp;
    <span style="color:#a855f7;">● NEED_BE_SL_SHIELD</span> &nbsp;|&nbsp;
    <span style="color:#ec4899;">● HMM_BLK</span> &nbsp;|&nbsp;
    <span style="color:#f97316;">● CHASE_5M/CTR_CVD</span>
    (vidd rá az egeret bármelyik pontra!)
  </div>
</div>

<div class="card">
  <h2>Blokkolók valós ára (+180s kontrafaktuális)</h2>
  <table><tr><th>Blokkoló</th><th>Epizód</th><th>Átl. +180s ($)</th><th>Elszalasztott &gt;+$30</th><th>Megmentett &lt;-$30</th><th>Ítélet</th></tr>
  {blk_rows_html or '<tr><td colspan="6">Nincs adat</td></tr>'}</table>
</div>

<div class="card">
  <h2>Kötések ebben az ablakban</h2>
  <table><tr><th>Jegy</th><th>Irány</th><th>Idő (tartás)</th><th>PnL</th><th>BE-SL Pajzs</th><th>MFE / MAE</th></tr>
  {tr_rows_html or '<tr><td colspan="6">Nincs lezárt kötés</td></tr>'}</table>
</div>

<div class="card">
  <h2>OOS Aréna Kísérlet-ranglista (commander_lab.db)</h2>
  <table><tr><th>Exp</th><th>Leírás</th><th>Dev 6w</th><th>Dev DD</th><th>HO 6w</th><th>HO DD</th><th>Össz 12w</th><th>Teszt</th><th>Ítélet</th></tr>
  {exp_rows_html or '<tr><td colspan="9">Még nincs rögzített kísérlet</td></tr>'}</table>
</div>

<div id="tip"></div>
<script>
const DATA = {payload};
const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');
const tip = document.getElementById('tip');
const pad = {{l:60, r:20, t:18, b:28}};
const px = DATA.px || [];
let hitPoints = [];

function draw() {{
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (px.length < 2) {{
    ctx.fillStyle = '#94a3b8'; ctx.fillText('Nincs elegendő áradat ebben az ablakban.', 30, 40);
    return;
  }}
  const tMin = px[0].t, tMax = px[px.length-1].t;
  let pMin = Infinity, pMax = -Infinity;
  for (const x of px) {{ if (x.p < pMin) pMin = x.p; if (x.p > pMax) pMax = x.p; }}
  const pPad = Math.max(5, (pMax - pMin) * 0.08);
  pMin -= pPad; pMax += pPad;
  const W = cv.width - pad.l - pad.r, H = cv.height - pad.t - pad.b;
  const X = t => pad.l + (t - tMin) / Math.max(1, tMax - tMin) * W;
  const Y = p => pad.t + (1 - (p - pMin) / Math.max(1, pMax - pMin)) * H;

  // Grid
  ctx.strokeStyle = '#1f2937'; ctx.lineWidth = 1; ctx.fillStyle = '#64748b'; ctx.font = '11px monospace';
  for (let i = 0; i <= 4; i++) {{
    const y = pad.t + i * H / 4;
    const pv = pMax - i * (pMax - pMin) / 4;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(cv.width - pad.r, y); ctx.stroke();
    ctx.fillText(pv.toFixed(0), 6, y + 4);
  }}
  for (let i = 0; i <= 6; i++) {{
    const tv = tMin + i * (tMax - tMin) / 6;
    const d = new Date(tv * 1000);
    ctx.fillText(d.toTimeString().slice(0,8), X(tv) - 22, cv.height - 8);
  }}

  // Price line
  ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 1.6;
  ctx.beginPath();
  px.forEach((pt, i) => {{ if (i===0) ctx.moveTo(X(pt.t), Y(pt.p)); else ctx.lineTo(X(pt.t), Y(pt.p)); }});
  ctx.stroke();

  // Blocker dots
  hitPoints = [];
  for (const d of DATA.dots) {{
    const x = X(d.t), y = Y(d.p);
    let col = '#f59e0b';
    if (d.blk.includes('NEED_BE_SL')) col = '#a855f7';
    else if (d.blk.startsWith('HMM:') || d.blk.includes('HMM_EXTREME')) col = '#ec4899';
    else if (d.blk.includes('CHASE') || d.blk.includes('CVD')) col = '#f97316';
    ctx.fillStyle = col;
    ctx.beginPath(); ctx.arc(x, y, 3.2, 0, Math.PI*2); ctx.fill();
    hitPoints.push({{x, y, r:6, html: `<b>${{new Date(d.t*1000).toTimeString().slice(0,8)}}</b> | $${{d.p.toFixed(1)}}<br>L2: <b>${{d.pb}}</b> (${{d.cd>0?'LONG':d.cd<0?'SHORT':'NEUT'}})<br>L3: ${{d.arm}}<br>Blokk: <b>${{d.blk}}</b><br>Advisor: SMC=${{d.smc}} MTF=${{d.mtf}} HMM=${{d.hmm}}`}});
  }}

  // Trades
  for (const tr of DATA.trades) {{
    if (tr.ep) {{
      const ex = X(tr.et), ey = Y(tr.ep);
      ctx.fillStyle = tr.side === 'BUY' ? '#22c55e' : '#ef4444';
      ctx.beginPath();
      if (tr.side === 'BUY') {{ ctx.moveTo(ex, ey-8); ctx.lineTo(ex-6, ey+5); ctx.lineTo(ex+6, ey+5); }}
      else {{ ctx.moveTo(ex, ey+8); ctx.lineTo(ex-6, ey-5); ctx.lineTo(ex+6, ey-5); }}
      ctx.closePath(); ctx.fill();
      hitPoints.push({{x:ex, y:ey, r:9, html: `<b>#${{tr.tk}} ${{tr.side}} BELÉPÉS</b><br>${{new Date(tr.et*1000).toTimeString().slice(0,8)}} | $${{tr.ep.toFixed(1)}}<br>PnL: <b>$${{tr.pnl>=0?'+':''}}${{tr.pnl.toFixed(2)}}</b> | BE-SL: ${{tr.be?'+'+tr.be_d+'s':'SOHA'}}`}});
    }}
    if (tr.xp) {{
      const xx = X(tr.xt), xy = Y(tr.xp);
      ctx.fillStyle = tr.pnl > 0 ? '#4ade80' : '#f87171';
      ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(xx, xy, 5.5, 0, Math.PI*2); ctx.fill(); ctx.stroke();
      hitPoints.push({{x:xx, y:xy, r:9, html: `<b>#${{tr.tk}} ZÁRÁS</b> (${{tr.dur}}s)<br>PnL: <b>$${{tr.pnl>=0?'+':''}}${{tr.pnl.toFixed(2)}}</b><br>MFE/MAE: ${{tr.mfe}} / ${{tr.mae}}`}});
    }}
  }}
}}

cv.addEventListener('mousemove', e => {{
  const rect = cv.getBoundingClientRect();
  const sx = cv.width / rect.width, sy = cv.height / rect.height;
  const mx = (e.clientX - rect.left) * sx, my = (e.clientY - rect.top) * sy;
  let best = null, bd = 14;
  for (const h of hitPoints) {{
    const d = Math.hypot(mx - h.x, my - h.y);
    if (d < bd) {{ bd = d; best = h; }}
  }}
  if (best) {{
    tip.innerHTML = best.html;
    tip.style.display = 'block';
    tip.style.left = (e.clientX + 12) + 'px';
    tip.style.top = (e.clientY + 12) + 'px';
  }} else {{
    tip.style.display = 'none';
  }}
}});
draw();
</script></body></html>
"""
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html_doc)
    print(f"HTML REPLAY SAVED: {args.out} ({os.path.getsize(args.out)/1024:.1f} KB, px={len(chart_px)}, trades={len(trades_js)}, dots={len(dots)})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Jules BTCUSD Commander Homokszem-Labor v2")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sync = sub.add_parser("sync")
    p_sync.add_argument("--skip-rsync", action="store_true")
    p_sync.set_defaults(fn=cmd_sync)

    p_html = sub.add_parser("html")
    p_html.add_argument("--since", default="")
    p_html.add_argument("--until", default="")
    p_html.add_argument("--out", default=DEFAULT_HTML)
    p_html.set_defaults(fn=cmd_html)

    p_rec = sub.add_parser("record")
    p_rec.add_argument("--id", required=True)
    p_rec.add_argument("--desc", required=True)
    p_rec.add_argument("--dev", required=True)
    p_rec.add_argument("--holdout", required=True)
    p_rec.add_argument("--tests", type=int, default=25)
    p_rec.add_argument("--verdict", required=True)
    p_rec.set_defaults(fn=cmd_record)

    p_lb = sub.add_parser("leaderboard")
    p_lb.set_defaults(fn=cmd_leaderboard)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
