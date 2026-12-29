"""
State-Machine Chart Predictor — Emberi chartolvasás logikája.

Nem fix időablakot vagy késleltetett indikátorokat néz, hanem:
1. Állapot (State): Hol reagált az árfolyam? (Dobozból pattant, likviditást söpört,
   belső térben utazik, vagy éppen egy döntési dobozban tartózkodik?)
2. Célzóna (Draw on Liquidity): Merre van a legközelebbi ellentétes doboz / cél?
3. Várható elmozdulás (Δ): Mekkora elmozdulás várható a célzónáig, milyen valószínűséggel?
"""
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd


def _collect_zones(micro_smc: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Összegyűjti az aktív támasz (bull) és ellenállás (bear) zónákat/szinteket."""
    bull_zones: List[Dict[str, Any]] = []
    bear_zones: List[Dict[str, Any]] = []

    for ob in micro_smc.get("order_blocks", []):
        z = {"name": "Bika OB" if ob.get("type") == "BULLISH_OB" else "Medve OB",
             "low": ob["bottom"], "high": ob["top"], "prio": 3}
        if "width_atr" in ob:
            z["width_atr"] = float(ob["width_atr"])
        if ob.get("type") == "BULLISH_OB":
            bull_zones.append(z)
        elif ob.get("type") == "BEARISH_OB":
            bear_zones.append(z)

    for fvg in micro_smc.get("fair_value_gaps", []):
        z = {"name": "Bika FVG" if fvg.get("type") == "BULLISH_FVG" else "Medve FVG",
             "low": fvg["bottom"], "high": fvg["top"], "prio": 2}
        if "width_atr" in fvg:
            z["width_atr"] = float(fvg["width_atr"])
        if fvg.get("type") == "BULLISH_FVG":
            bull_zones.append(z)
        elif fvg.get("type") == "BEARISH_FVG":
            bear_zones.append(z)

    for sw in micro_smc.get("swap_zones", []):
        if not sw.get("is_active", True):
            continue
        if sw.get("type", "").startswith("BULLISH"):
            bull_zones.append({"name": "Swap Támasz", "low": sw["bottom"], "high": sw["top"], "prio": 4})
        else:
            bear_zones.append({"name": "Swap Ell.", "low": sw["bottom"], "high": sw["top"], "prio": 4})

    for uni in micro_smc.get("unicorns", []):
        if not uni.get("is_active", True):
            continue
        if "BULLISH" in uni.get("type", ""):
            bull_zones.append({"name": "Unicorn Bull", "low": uni["bottom"], "high": uni["top"], "prio": 5})
        else:
            bear_zones.append({"name": "Unicorn Bear", "low": uni["bottom"], "high": uni["top"], "prio": 5})

    for liq in micro_smc.get("liquidity", []):
        if liq.get("is_swept"):
            continue
        lvl = float(liq.get("level", 0.0))
        if lvl <= 0:
            continue
        l_type = liq.get("type", "BSL")
        if "BSL" in l_type or l_type == "EQH":
            bear_zones.append({"name": l_type, "low": lvl, "high": lvl, "prio": 2})
        else:
            bull_zones.append({"name": l_type, "low": lvl, "high": lvl, "prio": 2})

    macro = micro_smc.get("macro_anchors", {})
    for c in macro.get("ceilings", [])[:2]:
        lvl = float(c.get("level", 0.0))
        if lvl > 0:
            bear_zones.append({"name": "Makro Ell.", "low": lvl, "high": lvl, "prio": 1})
    for f in macro.get("floors", [])[:2]:
        lvl = float(f.get("level", 0.0))
        if lvl > 0:
            bull_zones.append({"name": "Makro Támasz", "low": lvl, "high": lvl, "prio": 1})

    return bull_zones, bear_zones


def evaluate_chart_state(
    w: pd.DataFrame,
    micro_smc: Dict[str, Any],
    curr_price: float,
) -> Dict[str, Any]:
    """
    Emberi chartolvasás alapú állapotgép:
    - Megnézi az utolsó 1–12 gyertyát: érintett/söpört-e egy zónát?
    - Megnézi a jelenlegi ármozgás irányát (utolsó 3–5 gyertya).
    - Megkeresi a legközelebbi célzónát (doboz / likviditás) az adott irányban,
      és kiszámítja a várható elmozdulást (delta) és valószínűséget.
    """
    if w is None or len(w) < 6 or curr_price <= 0:
        return {}

    bull_zones, bear_zones = _collect_zones(micro_smc)
    highs = w["high"].astype(float).values
    lows = w["low"].astype(float).values
    closes = w["close"].astype(float).values
    opens = w["open"].astype(float).values
    n = len(w)

    tr = np.maximum(
        highs - lows,
        np.maximum(np.abs(highs - np.roll(closes, 1)), np.abs(lows - np.roll(closes, 1))),
    )
    atr = float(np.mean(tr[-min(14, n):]))
    atr = max(atr, curr_price * 0.0001, 1e-5)
    touch_tol = 0.25 * atr

    # Utolsó 3 gyertya azonnali lendülete (merre indult el az ár?)
    k_mom = min(4, n - 1)
    net_move = float(closes[-1] - closes[-1 - k_mom])
    last_bar_dir = 1 if closes[-1] > opens[-1] else (-1 if closes[-1] < opens[-1] else 0)
    short_dir = 1 if net_move > 0.15 * atr else (-1 if net_move < -0.15 * atr else last_bar_dir)

    # Ignore degenerate mega-boxes wider than 6.0 * ATR so they cannot falsely lock in_bull/in_bear
    def _is_valid_box(z: Dict[str, Any]) -> bool:
        w_atr = z.get("width_atr", None)
        if w_atr is not None and float(w_atr) > 6.0:
            return False
        if z["high"] > z["low"] and (z["high"] - z["low"]) > 6.0 * atr:
            return False
        return True

    # 1. Ellenőrizzük: benne vagyunk-e MOST egy aktív dobozban?
    in_bull = next((z for z in sorted(bull_zones, key=lambda x: -x["prio"])
                    if _is_valid_box(z) and z["high"] > z["low"] and (z["low"] - touch_tol) <= curr_price <= (z["high"] + touch_tol)), None)
    in_bear = next((z for z in sorted(bear_zones, key=lambda x: -x["prio"])
                    if _is_valid_box(z) and z["high"] > z["low"] and (z["low"] - touch_tol) <= curr_price <= (z["high"] + touch_tol)), None)

    # 2. Ellenőrizzük: az elmúlt 12 gyertyában melyik zónáról pattant vagy fordult az ár?
    look_n = min(12, n)
    recent_low = float(np.min(lows[-look_n:]))
    recent_high = float(np.max(highs[-look_n:]))

    bounced_bull = None
    for z in sorted(bull_zones, key=lambda x: -x["prio"]):
        if recent_low <= z["high"] + touch_tol and curr_price > z["high"] + touch_tol:
            bounced_bull = z
            break

    rejected_bear = None
    for z in sorted(bear_zones, key=lambda x: -x["prio"]):
        if recent_high >= z["low"] - touch_tol and curr_price < z["low"] - touch_tol:
            rejected_bear = z
            break

    # Friss Sweep ellenőrzése
    sweeps = micro_smc.get("sweeps", [])
    recent_sweep = None
    if sweeps:
        _last_sw = sweeps[-1]
        _sw_idx = _last_sw.get("swept_index", -1)
        if _sw_idx is not None and int(_sw_idx) >= 0 and (n - 1 - int(_sw_idx)) <= 10:
            recent_sweep = _last_sw

    # 3. Legközelebbi célzónák felfelé és lefelé
    targets_up = [z for z in bear_zones if z["low"] > curr_price + 0.3 * atr]
    targets_dn = [z for z in bull_zones if z["high"] < curr_price - 0.3 * atr]
    nearest_up = min(targets_up, key=lambda z: z["low"]) if targets_up else None
    nearest_dn = max(targets_dn, key=lambda z: z["high"]) if targets_dn else None

    # 4. Állapot + Valószínűség + Célzóna meghatározása
    state_label = "Keresés..."
    direction = "WAIT"
    prob = 50
    target_name = "—"
    target_price = 0.0
    delta = 0.0

    if in_bull is not None and short_dir >= 0:
        state_label = f"{in_bull['name']}-ban (Támasz)"
        direction = "LONG"
        prob = 68 if last_bar_dir == 1 else 58
        if nearest_up:
            target_name = nearest_up["name"]
            target_price = nearest_up["low"]
            delta = target_price - curr_price
    elif in_bear is not None and short_dir <= 0:
        state_label = f"{in_bear['name']}-ban (Ell.)"
        direction = "SHORT"
        prob = 68 if last_bar_dir == -1 else 58
        if nearest_dn:
            target_name = nearest_dn["name"]
            target_price = nearest_dn["high"]
            delta = curr_price - target_price
    elif (bounced_bull is not None or (recent_sweep and "SSL" in recent_sweep.get("type", ""))) and short_dir >= 0:
        origin = bounced_bull["name"] if bounced_bull else "SSL Sweep"
        state_label = f"{origin}-ról felpattanva"
        direction = "LONG"
        prob = 78 if (bounced_bull and recent_sweep) else 72
        if nearest_up:
            target_name = nearest_up["name"]
            target_price = nearest_up["low"]
            delta = target_price - curr_price
    elif (rejected_bear is not None or (recent_sweep and "BSL" in recent_sweep.get("type", ""))) and short_dir <= 0:
        origin = rejected_bear["name"] if rejected_bear else "BSL Sweep"
        state_label = f"{origin}-ról lefordulva"
        direction = "SHORT"
        prob = 78 if (rejected_bear and recent_sweep) else 72
        if nearest_dn:
            target_name = nearest_dn["name"]
            target_price = nearest_dn["high"]
            delta = curr_price - target_price
    elif short_dir == 1 and nearest_up is not None:
        state_label = f"{nearest_up['name']} felé tart"
        direction = "LONG"
        prob = 64
        target_name = nearest_up["name"]
        target_price = nearest_up["low"]
        delta = target_price - curr_price
    elif short_dir == -1 and nearest_dn is not None:
        state_label = f"{nearest_dn['name']} felé tart"
        direction = "SHORT"
        prob = 64
        target_name = nearest_dn["name"]
        target_price = nearest_dn["high"]
        delta = curr_price - target_price
    else:
        state_label = "Döntési térben (Vár)"
        direction = "WAIT"
        prob = 50
        if nearest_up and nearest_dn:
            if (nearest_up["low"] - curr_price) <= (curr_price - nearest_dn["high"]):
                target_name = nearest_up["name"]
                target_price = nearest_up["low"]
                delta = target_price - curr_price
            else:
                target_name = nearest_dn["name"]
                target_price = nearest_dn["high"]
                delta = curr_price - target_price

    return {
        "state": state_label,
        "direction": direction,
        "probability": prob,
        "target_name": target_name,
        "target_price": float(target_price),
        "delta": float(delta),
        "atr": float(atr),
    }
