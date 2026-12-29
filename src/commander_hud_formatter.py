#!/usr/bin/env python3
"""
commander_hud_formatter.py
==========================
Egységes, egyetlen igazságforrás (Single Source of Truth) a BTC Parancsnok HUD
megjelenítéséhez mindhárom élő GUI ablakban:
  - tv_chart_standalone.py
  - advisor_window.py
  - copilot_panel.py

Célok:
  - Azonos szerepszínek minden Playbookhoz (pl. AZINCOURT_HOLD szürke, BLITZ zöld)
  - Azonos üzemmód-jelvény (ÖNÁLLÓ V7B / SL DUELIST KENTAUR / SZÁRNYSEGÉD / STOP)
  - Őszinte HMM státusz: elkülöníti a VALÓDI BTC Parancsnok féket (hmm_shock_against,
    TICK_FROZEN, spread >= 30, HMM_EXTREME) a pusztán tájékoztató HMM figyelmeztetéstől
    (pl. M1_HMM_EMERGENCY(INTERRUPTED), PINGPONG, ami a BTC láncot nem tiltja le)
  - Egyértelmű jelölés: mely jelek aktív bemenetek (SMC, TRA-TCN, MTF, Kinematika, MCTS),
    és melyek csak tájékoztatóak (TCN30 / Mély-L2 DOM [INFO-ONLY, döntésből ki])
"""

import re
import time
from typing import Any, Dict, Optional, Tuple

PLAYBOOK_ROLE_COLORS: Dict[str, str] = {
    "AZINCOURT_HOLD": "#94a3b8",
    "CRECY_AMBUSH": "#38bdf8",
    "CANNAE_FLANK": "#f59e0b",
    "BLITZ_SPEARHEAD": "#48bb78",
    "PURSUIT_EXPLOIT": "#a7f3d0",
    "DUNKIRK_EVACUATE": "#ef4444",
    "STOP": "#94a3b8",
}

EXEC_REPLACEMENTS: Tuple[Tuple[str, str], ...] = (
    (
        "AUTO_FLANK_OFF(no_hedge_stop,need_2pos_or_0.03lot)",
        "Önálló FLANK passzív tiltva (1 pozíciónál nincs STOP pajzs)",
    ),
    ("AUTO_TRAPS_OFF(pilot=0)", "Önálló AMBUSH LIMIT tiltva"),
    ("NEED_BE_SL_SHIELD", "Vár: 1. láb BE-SL pajzsra"),
    (
        "PEAK_OBED_L2(smc/tcn/sweep/blowoff)",
        "Csúcsvédelem (SMC/TCN/Sweep ellentét)",
    ),
    ("PB_HOLD_OR_EVAC", "Tüzelési tilalom (HOLD/EVAC)"),
    ("CHASE_5M", "Kimerült 5p futás — csúcsvétel tiltva"),
    ("EXHAUSTED", "Kimerült lendület"),
    ("CTR_CVD", "Ellentétes CVD áramlás"),
    ("MTF_DRIFT", "Ellentétes MTF trend"),
    ("CHOP_HOUR", "Csapkodó oldalazó óra"),
    ("POST_CLOSE_CD", "Zárás utáni hűtés"),
    ("HMM_EXTREME", "HMM pingpong/tüske fék"),
    ("HARD_CUT_COOLDOWN", "Vágás utáni hűtés"),
    ("FLIP_COOLDOWN_45S", "Irányváltás hűtés (45s)"),
    ("LOW_COMP", "Gyenge összjel (Comp)"),
    ("LOW_ATR_CHOP", "Alacsony ATR / oldalazás"),
    ("SMC_TCN_CONFLICT", "SMC ↔ TCN ellentét"),
    ("CTR_SMC", "Ellentétes SMC"),
    ("OPP_POS_LOCK", "Ellentétes pozíció zár"),
    ("SIDE_POS_CAP", "Oldalankénti limit tele"),
    ("LOW_SIDE_PL", "Kevés profit a 2. lábhoz"),
    ("KENTAUR_PEND_PARK", "Kentaur: pending parkolás (≥3.8×ATR)"),
    ("KENTAUR_PEND_SPACE", "Kentaur: pending térközítés"),
    ("KENTAUR_PEND_RECALL", "Kentaur: pending visszahívás"),
    ("KENTAUR_STOP_OPTIMIZE", "Kentaur: STOP optimalizálás"),
    ("KENTAUR_WHIPSAW_CUT", "Kentaur: whipsaw vágás"),
)


def humanize_exec_status(
    exec_st: str,
    block_reasons: Optional[Dict[str, Any]] = None,
    post_blk: str = "",
) -> Tuple[str, str, str]:
    """Visszaadja: (magyar_szöveg, hex_szín, html_span)."""
    raw = str(exec_st or "").strip()
    if post_blk:
        p = str(post_blk)
        if "POST_CLOSE_CD" in p:
            raw = "BLOKK(POST-L4): Zárás utáni hűtés (POST_CLOSE_CD)"
        elif "HMM_EXTREME" in p:
            raw = "BLOKK(POST-L4): HMM pingpong/tüske fék"
    txt = raw
    for src, dst in EXEC_REPLACEMENTS:
        txt = txt.replace(src, dst)
    if "NO_EFF_DIR(" in txt:
        txt = re.sub(r"NO_EFF_DIR\([^)]*\)", "L3 nem adott belépési irányt", txt)
    if not txt:
        return ("", "#94a3b8", "<span style='color:#94a3b8;'>—</span>")
    if "VÉGREHAJT" in txt:
        col = "#2ecc71"
    elif "BLOKK" in txt or "VÉSZFÉK" in txt:
        col = "#f87171"
    elif "VÁR" in txt or "KIVÁR" in txt or "VÉDELEM" in txt:
        col = "#facc15"
    else:
        col = "#cbd5e1"
    return (txt, col, f"<span style='color:{col};'>{txt}</span>")


def resolve_btc_hmm_truth(telemetry: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Meghatározza, hogy a BTC Parancsnok VALÓBAN le van-e tiltva HMM/tüske/spread miatt,
    szemben a pusztán tájékoztató helyi/M1 HMM figyelmeztetéssel.
    """
    if not telemetry or not isinstance(telemetry, dict):
        return {
            "actual_blocked": False,
            "actual_reason": "",
            "advisory_warn": False,
            "advisory_reason": "",
            "short_text": "HMM —",
            "html_badge": "<span style='color:#94a3b8;'>HMM —</span>",
        }

    btc = telemetry.get("btc_fa_lgbm_mcts") or {}
    l1 = btc.get("l1") or {}
    l4 = btc.get("l4_units") or {}

    raw_blk = bool(telemetry.get("hmm_block_new", False))
    raw_rsn = str(telemetry.get("hmm_block_reason", "") or "").strip()
    raw_rsn_up = raw_rsn.upper()
    post_blk = str(l4.get("post_l4_block", "") or "")
    exec_st = str(l4.get("exec_status", "") or "")
    spread = float(l1.get("spread", telemetry.get("spread", 0.0)) or 0.0)

    actual_blocked = False
    actual_reason = ""
    advisory_warn = False
    advisory_reason = ""

    if bool(l1.get("hmm_shock_against", False)):
        actual_blocked = True
        actual_reason = "HMM_SOKK_ELLEN"
    elif (
        bool(l4.get("btc_hmm_extreme_block", False))
        or ("HMM_EXTREME" in post_blk)
        or ("HMM_EXTREME" in exec_st)
    ):
        actual_blocked = True
        ext_rsn = str(l4.get("btc_hmm_extreme_reason", "") or raw_rsn or "HMM_EXTREME")
        actual_reason = ext_rsn[:28]
    elif raw_blk and (("TICK_FROZEN" in raw_rsn_up) or (spread >= 30.0)):
        actual_blocked = True
        actual_reason = raw_rsn[:28] if raw_rsn else f"SPREAD_{spread:.0f}"
    elif raw_blk:
        advisory_warn = True
        advisory_reason = raw_rsn[:32] if raw_rsn else "M1_HMM"

    if actual_blocked:
        short_text = f"HMM FÉK ({actual_reason})"
        html_badge = f"<b style='color:#ff5252;'>🔴 HMM FÉK ({actual_reason})</b>"
    elif advisory_warn:
        short_text = f"HMM FIGY. ({advisory_reason} — BTC nem tiltva)"
        html_badge = (
            f"<span style='color:#facc15;'>🟡 HMM FIGY. "
            f"({advisory_reason} — BTC nem tiltva)</span>"
        )
    else:
        short_text = "HMM OK"
        html_badge = "<span style='color:#2ecc71;'>🟢 HMM OK</span>"

    return {
        "actual_blocked": actual_blocked,
        "actual_reason": actual_reason,
        "advisory_warn": advisory_warn,
        "advisory_reason": advisory_reason,
        "short_text": short_text,
        "html_badge": html_badge,
    }


def _build_tcn_and_mtf_html(telemetry: Dict[str, Any], l1: Dict[str, Any]) -> Tuple[str, str]:
    tcn_d = telemetry.get("tra_tcn") or {}
    tcn_txt = ""
    if tcn_d:
        tcn_c = str(tcn_d.get("consensus", "—"))
        tcn_l = float(tcn_d.get("p_long", 0.0) or 0.0)
        tcn_s = float(tcn_d.get("p_short", 0.0) or 0.0)
        tcn_txt = f"TRA-TCN:<b>{tcn_c}</b>({tcn_l:.0f}/{tcn_s:.0f}%) | "

    mtf = telemetry.get("mtf_drift") or {}
    if mtf and any(k in mtf for k in ("m5", "m15", "m30")):
        m5 = float(mtf.get("m5", 0.0) or 0.0)
        m15 = float(mtf.get("m15", 0.0) or 0.0)
        m30 = float(mtf.get("m30", 0.0) or 0.0)
        mtf_txt = f"MTF:<b>{mtf.get('bias', 'NEUTRAL')}</b>({m5:+.2f}/{m15:+.2f}/{m30:+.2f})"
    else:
        mh_vw = float(l1.get("mh_ret_vw", 0.0) or 0.0)
        mtf_txt = f"MH:<b>{mh_vw:+.2f}</b>"
    return tcn_txt, mtf_txt


def _build_nn_and_dom_html(btc: Dict[str, Any], l4: Dict[str, Any]) -> Tuple[str, str]:
    nn = btc.get("nn_ob") or {}
    if nn.get("nn_fresh"):
        e180 = float(nn.get("nn_edge_180s", 0.0) or 0.0)
        e300 = float(nn.get("nn_edge_300s", 0.0) or 0.0)
        n_ms = float(nn.get("latency_ms", 0.0) or 0.0)
        e_col = "#2ecc71" if e180 >= 0.14 else ("#ff6b6b" if e180 <= -0.14 else "#cbd5e1")
        nn_txt = f"TCN30(3p/5p):<b style='color:{e_col};'>{e180:+.2f}/{e300:+.2f}</b>({n_ms:.1f}ms)"
    else:
        nn_txt = "TCN30:<span style='color:#94a3b8;'>bemelegszik</span>"

    sig = btc.get("nsa_sigint") or {}
    if sig.get("fresh"):
        o0 = float(sig.get("obi_0_25", 0.0) or 0.0)
        o150 = float(sig.get("obi_150_500", 0.0) or 0.0)
        db = max(0.0, float(sig.get("deep_bid_btc_500", 0.0) or 0.0))
        da = max(0.0, float(sig.get("deep_ask_btc_500", 0.0) or 0.0))
        imb500 = (db - da) / max(1.0, db + da + 1.0)
        spf = float(sig.get("spoof_pull_score", 0.0) or 0.0)
        abs_s = float(sig.get("absorption_score", 0.0) or 0.0)
        trap_flg = (
            "⚠️CSAPDA!"
            if (abs(o0 - o150) >= 0.35 or abs(spf) >= 0.35 or abs(abs_s) >= 0.35)
            else "✅TISZTA"
        )
        ref_mid = float(sig.get("ic_mid", 0.0) or sig.get("futures_mid", 0.0) or 0.0)
        wb_u = float(sig.get("whale_bid_usd", 0.0) or 0.0)
        wb_d = float(sig.get("whale_bid_dist_usd", 0.0) or 0.0)
        wa_u = float(sig.get("whale_ask_usd", 0.0) or 0.0)
        wa_d = float(sig.get("whale_ask_dist_usd", 0.0) or 0.0)
        wall_txt = ""
        if ref_mid > 100.0 and (wb_u > 0.0 or wa_u > 0.0):
            b_px = int(round(ref_mid - wb_d))
            a_px = int(round(ref_mid + wa_d))
            wall_txt = (
                f" <span style='color:#4ade80;'>🟢BID:{b_px}(${wb_u/1e6:.1f}M)</span>"
                f" <span style='color:#f87171;'>🔴ASK:{a_px}(${wa_u/1e6:.1f}M)</span>"
            )
        dec = l4.get("deception") or {}
        ui_pull_s = float(dec.get("ui_pull_hold_s", 0.0) or 0.0)
        flk = max(
            int(dec.get("flicker_ask_5m", 0) or 0),
            int(dec.get("flicker_bid_5m", 0) or 0),
        )
        dec_txt = ""
        if ui_pull_s > 0.0:
            dec_txt = f" <b style='color:#f472b6;'>⏳KIVÁR:{int(round(ui_pull_s))}s</b>"
        elif flk >= 2:
            dec_txt = f" <b style='color:#fbbf24;'>🎭VILLOG:{flk}×/5p</b>"
        dom_txt = (
            f"DOM(0-25/150-500):<b>{o0:+.2f}/{o150:+.2f}</b> "
            f"BTC500:<b>{imb500:+.2f}</b> {trap_flg}{wall_txt}{dec_txt}"
        )
    else:
        dom_txt = "DOM:<span style='color:#94a3b8;'>—</span>"
    return nn_txt, dom_txt


def extract_commander_snapshot(
    telemetry: Optional[Dict[str, Any]],
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    """Kinyeri a kanonikus, ablak-független Parancsnok pillanatképet a telemetria JSON-ból."""
    if not telemetry or not isinstance(telemetry, dict):
        return {
            "state": "no_telemetry",
            "age_s": 9999.0,
            "mode_key": "NO_TELEMETRY",
            "mode_label": "⏸️ NINCS TELEMETRIA",
            "mode_col": "#94a3b8",
            "pb": "—",
            "pb_col": "#94a3b8",
            "cmd_dir": 0,
            "dir_pill": "<b style='color:#94a3b8;'>●—</b>",
            "conf": 0.0,
            "blitz_d": 0,
            "blitz_tag": "",
            "lock_tag": "",
            "mcts_arm": "—",
            "defcon_v": 1,
            "be_n": 0,
            "exec_plain": "",
            "exec_col": "#94a3b8",
            "exec_html": "<span style='color:#94a3b8;'>—</span>",
            "smc_b": "NEUTRAL",
            "tcn_txt": "",
            "mtf_txt": "",
            "comp_v": 0.0,
            "align_v": 0.0,
            "atr_v": 0.0,
            "spr_v": 0.0,
            "rsns": [],
            "rsn_txt": "",
            "nn_txt": "TCN30:<span style='color:#94a3b8;'>—</span>",
            "dom_txt": "DOM:<span style='color:#94a3b8;'>—</span>",
            "ob_used_in_decision": False,
            "ob_tag": "[INFO-ONLY, döntésből ki]",
            "hmm_truth": resolve_btc_hmm_truth(None),
        }

    ts_val = float(telemetry.get("timestamp", 0.0) or 0.0)
    ref_now = float(time.time() if now_ts is None else now_ts)
    age_s = max(0.0, ref_now - ts_val) if ts_val > 0.0 else 9999.0
    hmm_truth = resolve_btc_hmm_truth(telemetry)
    smc_b = str(telemetry.get("smc_bias", "NEUTRAL"))
    btc = telemetry.get("btc_fa_lgbm_mcts") or {}
    l1 = btc.get("l1") or {}
    l2 = btc.get("l2_commander") or {}
    l3 = btc.get("l3_mcts") or {}
    l4 = btc.get("l4_units") or {}
    tcn_txt, mtf_txt = _build_tcn_and_mtf_html(telemetry, l1)
    nn_txt, dom_txt = _build_nn_and_dom_html(btc, l4)
    ob_used = bool(l1.get("nn_ob_used", telemetry.get("nn_ob_use_in_decisions", False)))
    ob_tag = "[OB AKTÍV]" if ob_used else "[INFO-ONLY, döntésből ki]"

    if age_s > 30.0:
        return {
            "state": "stale",
            "age_s": age_s,
            "mode_key": "STALE",
            "mode_label": f"⌛ RÉGI TELEMETRIA ({int(age_s)}s)",
            "mode_col": "#f59e0b",
            "pb": "—",
            "pb_col": "#94a3b8",
            "cmd_dir": 0,
            "dir_pill": "<b style='color:#94a3b8;'>●—</b>",
            "conf": 0.0,
            "blitz_d": 0,
            "blitz_tag": "",
            "lock_tag": "",
            "mcts_arm": "—",
            "defcon_v": 1,
            "be_n": 0,
            "exec_plain": "",
            "exec_col": "#f59e0b",
            "exec_html": f"<span style='color:#f59e0b;'>régi telemetria ({int(age_s)}s)</span>",
            "smc_b": smc_b,
            "tcn_txt": tcn_txt,
            "mtf_txt": mtf_txt,
            "comp_v": 0.0,
            "align_v": 0.0,
            "atr_v": float(l1.get("atr_m1", 0.0) or 0.0),
            "spr_v": float(l1.get("spread", telemetry.get("spread", 0.0)) or 0.0),
            "rsns": [],
            "rsn_txt": "",
            "nn_txt": nn_txt,
            "dom_txt": dom_txt,
            "ob_used_in_decision": ob_used,
            "ob_tag": ob_tag,
            "hmm_truth": hmm_truth,
        }

    trading_on = bool(telemetry.get("trading_enabled", True))
    if not trading_on:
        return {
            "state": "stopped",
            "age_s": age_s,
            "mode_key": "STOPPED",
            "mode_label": "⏸️ STOP (FIGYELÉS)",
            "mode_col": "#f59e0b",
            "pb": "STOP",
            "pb_col": PLAYBOOK_ROLE_COLORS["STOP"],
            "cmd_dir": 0,
            "dir_pill": "<b style='color:#94a3b8;'>●STOP</b>",
            "conf": 0.0,
            "blitz_d": 0,
            "blitz_tag": "",
            "lock_tag": "",
            "mcts_arm": "—",
            "defcon_v": 1,
            "be_n": int(l4.get("be_protected_n", 0) or 0),
            "exec_plain": "Parancsnok szünetel (kereskedés kikapcsolva)",
            "exec_col": "#94a3b8",
            "exec_html": "<span style='color:#94a3b8;'>Parancsnok szünetel (kereskedés kikapcsolva)</span>",
            "smc_b": smc_b,
            "tcn_txt": tcn_txt,
            "mtf_txt": mtf_txt,
            "comp_v": float(l1.get("comp_score", 0.0) or 0.0),
            "align_v": float(l1.get("align", 0.0) or 0.0),
            "atr_v": float(l1.get("atr_m1", 0.0) or 0.0),
            "spr_v": float(l1.get("spread", telemetry.get("spread", 0.0)) or 0.0),
            "rsns": [],
            "rsn_txt": "",
            "nn_txt": nn_txt,
            "dom_txt": dom_txt,
            "ob_used_in_decision": ob_used,
            "ob_tag": ob_tag,
            "hmm_truth": hmm_truth,
        }

    # Aktív kereskedés: mód feloldása
    raw_mode = str(btc.get("mode", "") or "")
    sl_duel_on = (
        raw_mode == "SL_DUELIST_KENTAUR"
        or bool(btc.get("sl_duelist_mode", False))
        or bool(telemetry.get("sl_duelist_mode", False))
    )
    if sl_duel_on:
        mode_key = "SL_DUELIST_KENTAUR"
        mode_label = "🤺 SL DUELIST (KENTAUR)"
        mode_col = "#38bdf8"
    elif raw_mode == "WINGMAN_SUPPORT":
        mode_key = "WINGMAN_SUPPORT"
        mode_label = "🛡️ SZÁRNYSEGÉD"
        mode_col = "#a78bfa"
    elif raw_mode == "AUTONOMOUS_CMD" or btc.get("enabled"):
        mode_key = "AUTONOMOUS_CMD"
        mode_label = "🎖️ ÖNÁLLÓ V7B"
        mode_col = "#2ecc71"
    else:
        mode_key = "STANDBY"
        mode_label = "⏸️ KÉSZENLÉT"
        mode_col = "#94a3b8"

    pb = str(l2.get("playbook", "—"))
    pb_col = PLAYBOOK_ROLE_COLORS.get(pb, "#e2e8f0")
    conf = float(l2.get("confidence", 0.0) or 0.0) * 100.0
    cmd_dir = int(l2.get("cmd_dir", 0) or 0)
    dir_pill = (
        "<b style='color:#2ecc71;'>▲LONG</b>"
        if cmd_dir > 0
        else (
            "<b style='color:#ff6b6b;'>▼SHORT</b>"
            if cmd_dir < 0
            else "<b style='color:#facc15;'>●SEMLEGES</b>"
        )
    )
    blitz_d = int(l2.get("blitz_trend_dir", 0) or 0)
    blitz_tag = "🚀BLITZ" if blitz_d != 0 else "🧭STD"
    hyst_held = bool(l2.get("hysteresis_held", False))
    dwell_s = int(round(float(l2.get("dwell_sec", 0.0) or 0.0)))
    lock_tag = f" 🔒{dwell_s}s" if hyst_held else (f" {dwell_s}s" if dwell_s > 0 else "")
    mcts_arm = str(l3.get("arm", "—"))
    defcon_v = int(l3.get("defcon", 1) or 1)
    be_n = int(l4.get("be_protected_n", 0) or 0)
    exec_plain, exec_col, exec_html = humanize_exec_status(
        str(l4.get("exec_status", "") or ""),
        l4.get("block_reasons") or {},
        str(l4.get("post_l4_block", "") or ""),
    )
    rsns = [str(x) for x in (l2.get("reasons") or [])[:2]]
    rsn_txt = f"Ok:<i>{', '.join(rsns)}</i>" if rsns else ""

    return {
        "state": "active" if btc else "stopped",
        "age_s": age_s,
        "mode_key": mode_key,
        "mode_label": mode_label,
        "mode_col": mode_col,
        "pb": pb,
        "pb_col": pb_col,
        "cmd_dir": cmd_dir,
        "dir_pill": dir_pill,
        "conf": conf,
        "blitz_d": blitz_d,
        "blitz_tag": blitz_tag,
        "lock_tag": lock_tag,
        "mcts_arm": mcts_arm,
        "defcon_v": defcon_v,
        "be_n": be_n,
        "exec_plain": exec_plain,
        "exec_col": exec_col,
        "exec_html": exec_html,
        "smc_b": smc_b,
        "tcn_txt": tcn_txt,
        "mtf_txt": mtf_txt,
        "comp_v": float(l1.get("comp_score", 0.0) or 0.0),
        "align_v": float(l1.get("align", 0.0) or 0.0),
        "atr_v": float(l1.get("atr_m1", 0.0) or 0.0),
        "spr_v": float(l1.get("spread", telemetry.get("spread", 0.0)) or 0.0),
        "rsns": rsns,
        "rsn_txt": rsn_txt,
        "nn_txt": nn_txt,
        "dom_txt": dom_txt,
        "ob_used_in_decision": ob_used,
        "ob_tag": ob_tag,
        "hmm_truth": hmm_truth,
    }


def format_commander_hud_html(
    telemetry: Optional[Dict[str, Any]],
    now_ts: Optional[float] = None,
    dom_override_html: Optional[str] = None,
) -> str:
    """Egységes kétsoros Parancsnok HUD HTML mindhárom GUI ablakhoz."""
    snap = extract_commander_snapshot(telemetry, now_ts=now_ts)
    dom_html = dom_override_html if dom_override_html is not None else snap["dom_txt"]
    hmm_badge = snap["hmm_truth"]["html_badge"]

    if snap["state"] == "no_telemetry":
        return (
            "🎖️ <b>PARANCSNOK HUD:</b> <span style='color:#94a3b8;'>nincs aktív telemetria "
            "(copilot_telemetry_BTCUSD.json várakozás)</span>"
        )
    if snap["state"] == "stale":
        return (
            f"<b style='color:{snap['mode_col']};'>{snap['mode_label']}</b> "
            f"| SMC:<b>{snap['smc_b']}</b> | {hmm_badge}"
        )
    if snap["state"] == "stopped":
        line1 = (
            f"<b style='color:{snap['mode_col']};'>{snap['mode_label']}</b> | "
            f"{snap['exec_html']} | {hmm_badge}"
        )
        line2 = (
            f"📊 <b>Élő bemenet:</b> SMC:<b>{snap['smc_b']}</b> | "
            f"{snap['tcn_txt']}{snap['mtf_txt']} || "
            f"<span style='color:#94a3b8;'>[INFO-ONLY]</span> {dom_html}"
        )
        return f"{line1}<br>{line2}"

    rsn_sep = f" | {snap['rsn_txt']}" if snap["rsn_txt"] else ""
    line1 = (
        f"<b style='color:{snap['mode_col']};'>{snap['mode_label']}</b> | "
        f"<b style='color:{snap['pb_col']};'>{snap['pb']}</b> {snap['dir_pill']} "
        f"({snap['conf']:.0f}% {snap['blitz_tag']}{snap['lock_tag']}) | "
        f"MCTS:<b>{snap['mcts_arm']}</b> D<b>{snap['defcon_v']}</b> | "
        f"SL-Pajzs:<b>{snap['be_n']}</b> | {hmm_badge} | {snap['exec_html']}"
    )
    line2 = (
        f"📊 <b>Aktív döntés:</b> SMC:<b>{snap['smc_b']}</b> | {snap['tcn_txt']}"
        f"Comp:<b>{snap['comp_v']:+.2f}</b> Align:<b>{snap['align_v']:.2f}</b> | "
        f"{snap['mtf_txt']} | ATR:<b>${snap['atr_v']:.0f}</b> Spr:<b>${snap['spr_v']:.1f}</b>"
        f"{rsn_sep} || <span style='color:#94a3b8;'>{snap['ob_tag']}</span> "
        f"{snap['nn_txt']} | {dom_html}"
    )
    return f"{line1}<br>{line2}"
