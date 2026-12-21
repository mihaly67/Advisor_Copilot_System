"""
retest_watcher.py
=================
Valós idejű visszatesztelés és kulcsszint-közelség figyelő motor.
Felelőssége:
- Összeveti az aktuális valós idejű piaci árat a HTF zónákkal (Order Blockok, FVG-k, Fibo szintek)
- Megkeresi a legközelebbi támaszt és ellenállást, kiszámolja a távolságot (pontban és pipben)
- Figyeli a zónába belépést (IN_ZONE), megközelítést (APPROACHING) és az elutasítási reakciót
"""

from typing import Dict, List, Any, Optional
import numpy as np


class RetestWatcher:
    """Visszatesztelés és kulcsszint-közelség kalkulátor."""

    @staticmethod
    def evaluate(
        current_price: float,
        order_blocks: List[Dict[str, Any]],
        fair_value_gaps: List[Dict[str, Any]],
        fibo_data: Dict[str, Any],
        point_value: float = 0.0001
    ) -> Dict[str, Any]:
        """
        Kulcsszintek és visszatesztelés értékelése a jelenlegi árhoz képest.
        """
        all_supports = []
        all_resistances = []

        # 1. Order Blockok gyűjtése
        for ob in order_blocks:
            top = ob["top"]
            bottom = ob["bottom"]
            ob_type = ob["type"]
            
            if ob_type == "BULLISH_OB":
                if current_price >= bottom:
                    all_supports.append({
                        "name": f"H4 Bullish OB ({bottom:.5f} - {top:.5f})",
                        "price": top,
                        "lower": bottom,
                        "upper": top,
                        "type": "OB_SUPPORT"
                    })
            elif ob_type == "BEARISH_OB":
                if current_price <= top:
                    all_resistances.append({
                        "name": f"H4 Bearish OB ({bottom:.5f} - {top:.5f})",
                        "price": bottom,
                        "lower": bottom,
                        "upper": top,
                        "type": "OB_RESISTANCE"
                    })

        # 2. FVG zónák gyűjtése
        for fvg in fair_value_gaps:
            top = fvg["top"]
            bottom = fvg["bottom"]
            fvg_type = fvg["type"]
            
            if fvg_type == "BULLISH_FVG":
                if current_price >= bottom:
                    all_supports.append({
                        "name": f"D1 Bullish FVG ({bottom:.5f} - {top:.5f})",
                        "price": top,
                        "lower": bottom,
                        "upper": top,
                        "type": "FVG_SUPPORT"
                    })
            elif fvg_type == "BEARISH_FVG":
                if current_price <= top:
                    all_resistances.append({
                        "name": f"D1 Bearish FVG ({bottom:.5f} - {top:.5f})",
                        "price": bottom,
                        "lower": bottom,
                        "upper": top,
                        "type": "FVG_RESISTANCE"
                    })

        # 3. Fibo szintek gyűjtése
        levels = fibo_data.get("levels", {})
        for name, price in levels.items():
            clean_name = name.replace("level_", "").upper()
            if price < current_price:
                all_supports.append({
                    "name": f"Fibo {clean_name} ({price:.5f})",
                    "price": price,
                    "lower": price,
                    "upper": price,
                    "type": "FIBO_SUPPORT"
                })
            elif price > current_price:
                all_resistances.append({
                    "name": f"Fibo {clean_name} ({price:.5f})",
                    "price": price,
                    "lower": price,
                    "upper": price,
                    "type": "FIBO_RESISTANCE"
                })

        # Legközelebbi támasz kiválasztása (ár alatti legmagasabb szint)
        nearest_support = None
        min_supp_dist = float("inf")
        for s in all_supports:
            dist = current_price - s["price"]
            if 0 <= dist < min_supp_dist:
                min_supp_dist = dist
                nearest_support = s

        # Legközelebbi ellenállás kiválasztása (ár feletti legalacsonyabb szint)
        nearest_resistance = None
        min_res_dist = float("inf")
        for r in all_resistances:
            dist = r["price"] - current_price
            if 0 <= dist < min_res_dist:
                min_res_dist = dist
                nearest_resistance = r

        # Zónában tartózkodás vizsgálata (benne van-e egy aktív sávban?)
        in_active_zone = False
        active_zone_desc = "Tiszta mozgástér (Sávok között)"
        retest_state = "IDLE"

        for s in all_supports + all_resistances:
            lower = s.get("lower", s["price"])
            upper = s.get("upper", s["price"])
            if lower <= current_price <= upper:
                in_active_zone = True
                active_zone_desc = f"Zónában: {s['name']}"
                retest_state = "IN_ZONE"
                break

        # Ha nem zónában van, ellenőrizzük a megközelítést (pl. 5-10 pip / pont)
        if not in_active_zone:
            if min_supp_dist < (point_value * 5):
                retest_state = "APPROACHING_SUPPORT"
                active_zone_desc = f"Támaszhoz közeledik ({nearest_support['name']})"
            elif min_res_dist < (point_value * 5):
                retest_state = "APPROACHING_RESISTANCE"
                active_zone_desc = f"Ellenálláshoz közeledik ({nearest_resistance['name']})"

        pip_unit = "pt" if point_value >= 0.1 else "pip"
        supp_pips = round(min_supp_dist / max(1e-5, point_value), 1) if min_supp_dist != float("inf") else 999.0
        res_pips = round(min_res_dist / max(1e-5, point_value), 1) if min_res_dist != float("inf") else 999.0

        return {
            "current_price": current_price,
            "retest_state": retest_state,
            "in_active_zone": in_active_zone,
            "zone_description": active_zone_desc,
            "nearest_support": {
                "name": nearest_support["name"] if nearest_support else "N/A",
                "price": nearest_support["price"] if nearest_support else 0.0,
                "distance_pips": supp_pips
            },
            "nearest_resistance": {
                "name": nearest_resistance["name"] if nearest_resistance else "N/A",
                "price": nearest_resistance["price"] if nearest_resistance else 0.0,
                "distance_pips": res_pips
            }
        }
