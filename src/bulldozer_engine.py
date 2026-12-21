#!/usr/bin/env python3
"""
bulldozer_engine.py
===================
Aszimmetrikus Bulldozer Squeeze (Order Book Clamp / DoM Préselő Motor).

Működési mechanizmus a Dealing Desk piaci mikrostruktúra alapján:
  1. Irányított szorítás (Long BUY példa):
     - 1 db Éles piaci belépő (0.01 lot MARKET BUY).
     - 1 db Kísérő Taszító Fal (0.01 lot BUY LIMIT lent):
       A dealing desk MM algoritmus nem akar lefelé szúrni bele a limit vételi megbízásba,
       mert ott alacsony áron kényszerülne shortot eladni a kliensnek, rontva saját készletét.
     - 1 db Kísérő Vonzó Mágnes (0.01 lot BUY STOP fent):
       A dealing desk algoritmus természetes likviditásvadász hajlama (BSL sweep)
       felfelé vonzza az árat a kitörési szint felé.
  2. Dinamikus DoM Préselés (Bulldozer Step):
     - Amikor az árfolyam a trade javára mozdul (+step_threshold, pl. +$0.40 XAUUSD, +$20 BTCUSD),
       a motor a BUY LIMIT pendinget feljebb lépteti (MODIFY|ticket|new_price),
       beszorítva a bróker algoritmusát a profitcél irányába.
  3. Biztonsági Zárás (Cease Fire & Cleanup):
     - A pozíció zárásakor (TP, SL, Breakeven) azonnal törli az összes kísérő pending megbízást.
"""

import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger("BulldozerEngine")

class BulldozerGridEngine:
    def __init__(
        self,
        symbol: str = "XAUUSD-Z",
        lot_size: float = 0.01,
        step_threshold: float = 0.40,
        min_dist: float = 1.20,
        max_dist: float = 4.00,
        max_layers: int = 1
    ):
        self.symbol = symbol.upper()
        self.lot_size = lot_size
        self.max_layers = max_layers

        # Szimbólum specifikus lépésköz és védőtávolság (Szűk Küzdőtér mód)
        if "BTC" in self.symbol:
            self.step_threshold = 15.0  # BTC-n 15$ elmozdulás lépésenként
            self.min_dist = 18.0        # BTC-n min. 18$ szoros távolság az ártól
            self.max_dist = 65.0        # BTC-n max. 65$ távolság
        else:
            self.step_threshold = step_threshold # XAU: 0.40$
            self.min_dist = min_dist             # XAU: 1.20$
            self.max_dist = max_dist             # XAU: 4.00$

        self.active_direction: Optional[str] = None
        self.entry_price: float = 0.0
        self.last_step_price: float = 0.0
        self.repellent_order: Optional[Dict[str, Any]] = None  # BUY_LIMIT / SELL_LIMIT
        self.attractor_order: Optional[Dict[str, Any]] = None  # BUY_STOP / SELL_STOP

    def reset(self):
        """Állapot alaphelyzetbe állítása pozíció zárásakor."""
        self.active_direction = None
        self.entry_price = 0.0
        self.last_step_price = 0.0
        self.repellent_order = None
        self.attractor_order = None

    def build_initial_clamp_commands(
        self,
        direction: str,
        current_bid: float,
        current_ask: float,
        ob_fvg_level: Optional[float] = None,
        swing_level: Optional[float] = None
    ) -> List[str]:
        """
        Legenerálja a kezdeti szorító megbízásokat:
          - 1 éles piaci belépés + 1 kísérő limit taszító megbízás (FIREGRID MARKET+LIMIT)
          - 1 kísérő stop vonzó mágnes megbízás (FIREGRID PENDING+STOP)
        """
        self.active_direction = direction.upper()
        curr_p = current_bid if self.active_direction == "BUY" else current_ask
        self.entry_price = curr_p
        self.last_step_price = curr_p

        cmds = []
        # 1. Éles belépés + Taszító limit fal
        # SET_MODE|LIMIT, SET_ENTRY|MARKET, SET_PARAMS|lot|mstart|mstep|layers|mindist
        # mstart: távolság a spread többszörösében vagy pontban
        mstart_val = 2.5
        cmds.append("SET_MODE|LIMIT")
        cmds.append("SET_ENTRY|MARKET")
        cmds.append(f"SET_PARAMS|{self.lot_size:.2f}|{mstart_val:.1f}|1.0|{self.max_layers}|{self.min_dist:.2f}")
        cmds.append(f"FIREGRID|{self.active_direction}|{self.lot_size:.2f}")

        # 2. Vonzó kitörési mágnes (Stop pending megbízás a túloldalon)
        # Ha a csartelemző adott swing szintet, kiszámoljuk a távolságot
        mstart_stop = 3.5
        cmds.append("SET_MODE|STOP")
        cmds.append("SET_ENTRY|PENDING")
        cmds.append(f"SET_PARAMS|{self.lot_size:.2f}|{mstart_stop:.1f}|1.0|1|{self.min_dist:.2f}")
        cmds.append(f"FIREGRID|{self.active_direction}|{self.lot_size:.2f}")

        logger.info(
            f"🚜 BULLDOZER CLAMP DEPLOYED ({self.active_direction} @ {curr_p:.2f}): "
            f"1 Live Market + 1 Repellent LIMIT + 1 Attractor STOP (Lot: {self.lot_size})"
        )
        return cmds

    def build_bidirectional_grid55_commands(
        self,
        dominant_direction: str,
        current_bid: float,
        current_ask: float,
        layers_per_side: int = 5,
        in_sweep_zone: bool = False
    ) -> List[str]:
        """
        Kétirányú 5+5 Grid Stressz-teszt parancsok (5 BUY + 5 SELL = 10 x 0.01 lot).
        Az SMC csartelemzés (irány, támasz/ellenállás, sweep zóna) alapján súlyozza a lépésközt:
          - Domináns irány (SMC + Sweep): szorosabb belépőháló (mstart=1.5)
          - Védekező/ellenséges irány (hirtelen algo fordulat ellen): tágabb háló (mstart=3.0)
        """
        dom = dominant_direction.upper() if dominant_direction else "BUY"
        if dom not in ("BUY", "SELL"):
            dom = "BUY"
        hedge = "SELL" if dom == "BUY" else "BUY"

        mstart_dom = 1.2 if in_sweep_zone else 1.5
        mstart_hedge = 2.0

        cmds = []
        # 1. Domináns irány: 5 réteg (1 Market + 4 Limit)
        cmds.append("SET_MODE|LIMIT")
        cmds.append("SET_ENTRY|MARKET")
        cmds.append(f"SET_PARAMS|{self.lot_size:.2f}|{mstart_dom:.1f}|1.0|{layers_per_side}|{self.min_dist:.2f}")
        cmds.append(f"FIREGRID|{dom}|{self.lot_size:.2f}")

        # 2. Ellentétes (Algo-fordulat védő) irány: 5 réteg (1 Market + 4 Limit)
        cmds.append("SET_MODE|LIMIT")
        cmds.append("SET_ENTRY|MARKET")
        cmds.append(f"SET_PARAMS|{self.lot_size:.2f}|{mstart_hedge:.1f}|1.0|{layers_per_side}|{self.min_dist:.2f}")
        cmds.append(f"FIREGRID|{hedge}|{self.lot_size:.2f}")

        logger.info(
            f"⚔️ BIDIRECTIONAL 5+5 GRID DEPLOYED ({self.symbol} @ {current_bid:.2f}/{current_ask:.2f}): "
            f"{layers_per_side} {dom} (mstart={mstart_dom}) + {layers_per_side} {hedge} (mstart={mstart_hedge}) | Lot={self.lot_size:.2f}"
        )
        return cmds

    def update_pending_tracking(self, pending_orders: list):
        """Frissíti a belső nyilvántartást az MT5-ből érkező valós pending megbízások alapján."""
        if not self.active_direction:
            return

        target_repellent_kind = "BUY_LIMIT" if self.active_direction == "BUY" else "SELL_LIMIT"
        target_attractor_kind = "BUY_STOP" if self.active_direction == "BUY" else "SELL_STOP"

        for p in pending_orders:
            kind = p.get("order_kind") or p.get("type_str") or ""
            ticket = p.get("ticket", 0)
            price = float(p.get("price", 0.0))

            if target_repellent_kind in kind and price > 0:
                self.repellent_order = {"ticket": ticket, "price": price, "kind": target_repellent_kind}
            elif target_attractor_kind in kind and price > 0:
                self.attractor_order = {"ticket": ticket, "price": price, "kind": target_attractor_kind}

    def check_and_step_bulldozer(
        self,
        current_bid: float,
        current_ask: float
    ) -> List[str]:
        """
        Ellenőrzi az árfolyam haladását, és szükség esetén feljebb/lejjebb lépteti a limit taszító falat.
        """
        if not self.active_direction or not self.repellent_order:
            return []

        curr_p = current_bid if self.active_direction == "BUY" else current_ask
        cmds = []

        if self.active_direction == "BUY":
            gain = curr_p - self.last_step_price
            if gain >= self.step_threshold:
                # Az árfolyam haladt felfelé legalább 1 lépésközzel
                current_pend_price = self.repellent_order["price"]
                new_pend_price = round(current_pend_price + gain, 2)

                # Biztonsági ellenőrzés: nem lehet közelebb mint min_dist, és nem lehet feljebb mint ask - min_dist
                max_allowed_pend = round(current_bid - self.min_dist, 2)
                if new_pend_price > max_allowed_pend:
                    new_pend_price = max_allowed_pend

                if new_pend_price > current_pend_price + 0.10:
                    ticket = self.repellent_order.get("ticket", 0)
                    # MODIFY|ticket|new_price vagy MODIFY|old_price|new_price
                    if ticket > 1000000:
                        cmd = f"MODIFY|{ticket}|{new_pend_price:.2f}"
                    else:
                        cmd = f"MODIFY|{current_pend_price:.2f}|{new_pend_price:.2f}"
                    cmds.append(cmd)
                    logger.info(
                        f"🚜 BULLDOZER STEP (BUY): Pending Limit tolása felfelé: "
                        f"{current_pend_price:.2f} ➔ {new_pend_price:.2f} (Ár: {curr_p:.2f}, Haszon: +{gain:.2f}$)"
                    )
                    self.repellent_order["price"] = new_pend_price
                    self.last_step_price = curr_p

        elif self.active_direction == "SELL":
            drop = self.last_step_price - curr_p
            if drop >= self.step_threshold:
                # Az árfolyam haladt lefelé legalább 1 lépésközzel
                current_pend_price = self.repellent_order["price"]
                new_pend_price = round(current_pend_price - drop, 2)

                # Biztonsági ellenőrzés: nem lehet közelebb mint min_dist, és nem lehet lejjebb mint bid + min_dist
                min_allowed_pend = round(current_ask + self.min_dist, 2)
                if new_pend_price < min_allowed_pend:
                    new_pend_price = min_allowed_pend

                if new_pend_price < current_pend_price - 0.10:
                    ticket = self.repellent_order.get("ticket", 0)
                    if ticket > 1000000:
                        cmd = f"MODIFY|{ticket}|{new_pend_price:.2f}"
                    else:
                        cmd = f"MODIFY|{current_pend_price:.2f}|{new_pend_price:.2f}"
                    cmds.append(cmd)
                    logger.info(
                        f"🚜 BULLDOZER STEP (SELL): Pending Limit tolása lefelé: "
                        f"{current_pend_price:.2f} ➔ {new_pend_price:.2f} (Ár: {curr_p:.2f}, Ejtés: -{drop:.2f}$)"
                    )
                    self.repellent_order["price"] = new_pend_price
                    self.last_step_price = curr_p

        return cmds

    def build_cleanup_commands(self) -> List[str]:
        """Pozíció zárásakor kiküldendő parancsok: CEASE_FIRE vagy CLOSE_PENDINGS."""
        self.reset()
        return ["CEASE_FIRE"]
