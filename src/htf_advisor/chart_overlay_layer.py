"""
chart_overlay_layer.py
======================
TradingView Standalone Charthoz kapcsolódó mikroszintű és makroszintű SMC & HTF Overlay réteg.
100%-ban hűen integrálva a legújabb szakkönyvtárral (/data/tech_chart_elemzo/smart-money-concepts),
különös tekintettel a tests/generate_gif.py és test.gif referenciájára.

Felelőssége:
- Mikroszintű (intraday / zoom / timeframe-adaptív) SMC analízis megjelenítése a grafikonon
- Helyi mikro Order Blockok (Bullish és Bearish OB) kitöltött téglalap dobozokként (időtartam: indítástól mitigációig) és felirattal
- Helyi mikro Fair Value Gapek (FVG) áttetsző réssávokként (időtartam: indítástól kitöltésig) és felirattal
- Helyi mikro BOS és CHoCH strukturális kitörési vonalak és kitörési feliratok
- Helyi mikro Swing Highs / Lows cikcakk vonal a fordulópontok között
- Helyi mikro Fibonacci szintek és OTE Golden Pocket sáv
- In-Chart lebegő HUD megjelenítése a bal felső sarokban (top: 78px; left: 15px)
- A jobb oldali ártengely (Price Scale) flagek tiltása a tiszta MT5 ármegjelenítésért
- Idősíkváltáskor (1m, 2m, 3m, 5m, 15m, 30m, 1H) és zoomoláskor automatikus adaptáció és újrarajzolás
"""

from typing import Dict, Any, Optional, List
import contextlib
import time
import pandas as pd


class HTFChartOverlay:
    """A TradingView Standalone Charthoz kapcsolható mikroszintű és makroszintű SMC réteg."""

    def __init__(self, chart_window, coordinator=None):
        self.win = chart_window
        self.chart = chart_window.chart
        self.coordinator = coordinator
        self.is_visible = False
        
        self.current_tf = "1m"
        self.detail_mode = "normal"  # "alap" | "normal" | "filtered" | "micro"
        self.lookback_mode = "auto"  # "auto" | "30m" | "60m" | "120m" | "6h" | "1d" | "3d" | "week" | "max"
        self.show_price_labels = True  # True: szintek és dobozok árai látszanak | False: rejtve (csak szimbólum/név)
        self.micro_snapshot: Optional[Dict[str, Any]] = None
        self.last_snapshot: Optional[Dict[str, Any]] = None
        self._last_calc_time = 0.0

        # Határoló vonalak (ár = 0.0 alapértelmezetten inaktív)
        self.lines: Dict[str, Any] = {}
        # Kitöltött vizuális dobozok (TwoPointDrawing Box objektumok listája)
        self.boxes: List[Any] = []
        # Szakaszvonalak (TrendLine objektumok: BOS, CHOCH, Swing zigzag)
        self.trend_lines: List[Any] = []
        
        self._init_lines()

    def _price_decimals(self, price: float = 0.0) -> int:
        """Instrumentum-specifikus tizedesjegyek száma (EURUSD=5, USDJPY=3, XAU/BTC=2)."""
        win = getattr(self, "win", None)
        if win is not None and hasattr(win, "_decimals"):
            return int(win._decimals)
        if price > 0:
            if price < 20.0:
                return 5
            if price < 500.0:
                return 3
        return 2

    def _init_lines(self):
        """Dedikált vizuális réteg előkészítése (nincsenek végtelenített sínek)."""
        self.lines: Dict[str, Any] = {}

    def _disable_axis_labels(self):
        """Kikapcsolja a jobb oldali ártengely flageket, hogy ne takarják a chartot."""
        js_snippets = []
        for name, line in self.lines.items():
            line_id = getattr(line, "id", None)
            if line_id:
                js_snippets.append(f"""
                if (window.{line_id}) {{
                    window.{line_id}._priceAxisViews = [];
                }}
                """)
        if js_snippets:
            try:
                self.chart.run_script("\n".join(js_snippets))
            except Exception:
                pass

    def toggle_visibility(self) -> bool:
        """Ki- és bekapcsolás (Toggle). Visszaadja az új állapotot (True ha bekapcsolva)."""
        self.is_visible = not self.is_visible
        if self.is_visible:
            print("[SMC-Overlay] 👁️ SMC Mikro & HTF Sávok BEKAPCSOLVA", flush=True)
            self.refresh_from_chart_data()
        else:
            print("[SMC-Overlay] 🙈 SMC Mikro & HTF Sávok KIKAPCSOLVA", flush=True)
            self._hide_all()

        return self.is_visible

    def clear_all_drawings(self):
        """Minden korábbi doboz, trendvonal és marker törlése a chartról."""
        # 1. Dobozok törlése
        for box in self.boxes:
            try:
                box.delete()
            except Exception:
                pass
        self.boxes.clear()

        # 2. Szakaszvonalak törlése
        for tl in self.trend_lines:
            try:
                tl.delete()
            except Exception:
                pass
        self.trend_lines.clear()

        # 3. Markerek tisztítása
        try:
            self.chart.clear_markers()
        except Exception:
            pass

    def _add_marker_safe(
        self,
        bar_times: List[str],
        used_slots: Dict[str, List[int]],
        time_str: str,
        position: str,
        shape: str,
        color: str,
        text: str,
        min_gap: int = 6,
    ):
        """Marker elhelyezése átfedés nélkül: ha ugyanabban a sávban (above/below/inside)
        már van marker min_gap gyertyán belül, eltolja a legközelebbi szabad gyertyára."""
        if not bar_times:
            return
        try:
            idx = bar_times.index(time_str)
        except ValueError:
            idx = len(bar_times) - 1

        taken = used_slots.setdefault(position, [])
        chosen = None
        for offset in range(0, min(len(bar_times), 60)):
            for cand in (idx - offset, idx + offset):
                if 0 <= cand < len(bar_times):
                    if all(abs(cand - t) >= min_gap for t in taken):
                        chosen = cand
                        break
            if chosen is not None:
                break

        if chosen is None:
            chosen = idx
        taken.append(chosen)
        try:
            self.chart.marker(
                time=bar_times[chosen],
                position=position,
                shape=shape,
                color=color,
                text=text,
            )
        except Exception:
            pass

    def set_detail_mode(self, mode: str):
        """Részletgazdagság / zajszűrő mód állítása ('alap' | 'normal' | 'filtered' | 'micro')."""
        self.detail_mode = mode
        print(f"[SMC-Overlay] 🎚️ Részletgazdagság mód beállítva: {mode.upper()}", flush=True)
        self.refresh_from_chart_data()

    def set_show_price_labels(self, show: bool):
        """Szintekhez és dobozokhoz tartozó árfolyamok ki- és bekapcsolása."""
        self.show_price_labels = show
        print(f"[SMC-Overlay] 🏷️ Szint árfolyamok kijelzése: {'BE' if show else 'KI'}", flush=True)
        self.refresh_from_chart_data()

    def set_lookback_mode(self, mode: str):
        """Visszakeresési horizont / időablak állítása ('auto' | '30m' | '60m' | '120m' | '6h' | '1d' | '3d' | 'week' | 'max')."""
        self.lookback_mode = mode
        print(f"[SMC-Overlay] ⏱️ Visszakeresési horizont beállítva: {mode.upper()}", flush=True)
        self.refresh_from_chart_data()

    @staticmethod
    def _slice_bars_for_lookback(bars: Optional[list], lookback_mode: str) -> list:
        """Short lookbacks avoid copying 10,000-row bar histories unnecessarily."""
        if not bars:
            return []
        lb = str(lookback_mode or "auto").lower()
        if lb in ("auto", "30m", "60m", "120m", "6h", "1d") and len(bars) > 2200:
            return bars[-2200:]
        return bars

    def _compute_w_bars(self, n_rows: int, tf_key: str, visible_bars: Optional[int]) -> int:
        tf_minutes = {'1m': 1, '2m': 2, '3m': 3, '5m': 5, '15m': 15, '30m': 30, '1H': 60}.get(tf_key, 1)
        lookback_mins_map = {
            '30m': 30,
            '60m': 60,
            '120m': 120,
            '6h': 360,
            '1d': 1440,
            '3d': 4320,
            'week': 10080,
            'max': n_rows * tf_minutes,
        }
        lb = self.lookback_mode.lower()
        if lb in lookback_mins_map:
            min_b = 36 if lb in ("120m", "6h", "1d", "3d", "week") else 15
            target_bars = max(min_b, int(lookback_mins_map[lb] / tf_minutes))
            return min(n_rows, min(target_bars, 1500))
        if visible_bars and 20 <= visible_bars <= 350:
            return visible_bars
        tf_bars_map = {'1m': 180, '2m': 140, '3m': 110, '5m': 90, '15m': 90, '30m': 70, '1H': 70}
        return tf_bars_map.get(tf_key, 90)

    def compute_async_payload(
        self,
        chart_bars: list,
        m1_bars: list,
        tf_key: str = "1m",
        visible_bars: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """Thread-safe pure Python/pandas SMC compute (zero Qt widget or JS calls)."""
        if not self.coordinator or not chart_bars:
            return None
        try:
            if tf_key == "1m":
                c_bars = self._slice_bars_for_lookback(chart_bars, self.lookback_mode)
            else:
                c_bars = chart_bars
            chart_df = pd.DataFrame(c_bars)
            if chart_df.empty:
                return None

            curr_p = float(chart_df["close"].iloc[-1])
            w_bars = self._compute_w_bars(len(chart_df), tf_key, visible_bars)

            m1_sliced = self._slice_bars_for_lookback(m1_bars, self.lookback_mode)
            full_df = pd.DataFrame(m1_sliced) if m1_sliced else chart_df

            micro_snap = self.coordinator.run_micro_analysis(
                chart_df,
                tf_key=tf_key,
                window_bars=w_bars,
                current_price=curr_p,
                detail_level=self.detail_mode,
                lookback_mode=self.lookback_mode,
                full_df=full_df,
            )

            now = time.time()
            macro_snap = None
            if not self.last_snapshot or (now - self._last_calc_time) > 60:
                if not full_df.empty:
                    macro_snap = self.coordinator.run_analysis(full_df, current_price=curr_p)

            return {
                "tf_key": tf_key,
                "w_bars": w_bars,
                "chart_df": chart_df,
                "micro_snapshot": micro_snap,
                "macro_snapshot": macro_snap,
                "calc_ts": now,
                "n_bars": len(chart_df),
                "last_close": curr_p,
            }
        except Exception as e:
            print(f"[SMC-Overlay] ⚠️ compute_async_payload hiba: {e}", flush=True)
            return None

    def apply_computed_payload(self, payload: Optional[Dict[str, Any]]):
        """Main-thread apply & batched JS redraw after async compute finishes."""
        if not payload:
            return
        try:
            self.current_tf = str(payload.get("tf_key", self.current_tf))
            self.micro_snapshot = payload.get("micro_snapshot")
            if payload.get("macro_snapshot") is not None:
                self.last_snapshot = payload["macro_snapshot"]
                self._last_calc_time = float(payload.get("calc_ts", time.time()))
            if self.is_visible:
                self._render_current_snapshot(payload["chart_df"], int(payload.get("w_bars", 90)))
        except Exception as e:
            print(f"[SMC-Overlay] ⚠️ apply_computed_payload hiba: {e}", flush=True)

    def update_chart_data(self, chart_df: pd.DataFrame, tf_key: str = "1m", visible_bars: Optional[int] = None):
        """
        Idősíkváltáskor, zoomoláskor vagy új adatok érkezésekor hívódik meg.
        Lefuttatja a mikroszintű analízist az adaptív helyi ablakon és azonnal frissíti a réteget.
        """
        if chart_df.empty or not self.coordinator:
            return

        self.current_tf = tf_key
        curr_p = float(chart_df["close"].iloc[-1])
        w_bars = self._compute_w_bars(len(chart_df), tf_key, visible_bars)

        try:
            bars = self._slice_bars_for_lookback(getattr(self.win, "_m1_bars", None), self.lookback_mode)
            full_df = pd.DataFrame(bars) if bars else chart_df

            # 1. Mikroszintű analízis a chart helyi gyertyáin + makro horgonyzás a lookback_mode szerint
            self.micro_snapshot = self.coordinator.run_micro_analysis(
                chart_df,
                tf_key=tf_key,
                window_bars=w_bars,
                current_price=curr_p,
                detail_level=self.detail_mode,
                lookback_mode=self.lookback_mode,
                full_df=full_df
            )

            # 2. Makroszintű háttér snapshot frissítése (60s ciklusonként)
            now = time.time()
            if not self.last_snapshot or (now - self._last_calc_time) > 60:
                if not full_df.empty:
                    self.last_snapshot = self.coordinator.run_analysis(full_df, current_price=curr_p)
                    self._last_calc_time = now

            if self.is_visible:
                self._render_current_snapshot(chart_df, w_bars)

        except Exception as e:
            print(f"[SMC-Overlay] ⚠️ update_chart_data hiba: {e}", flush=True)

    def refresh_from_chart_data(self):
        """Közvetlen újraszámítás a chart ablak aktuális gyertyáiból."""
        if hasattr(self.win, "get_current_chart_df"):
            chart_df = self.win.get_current_chart_df()
        else:
            bars = getattr(self.win, "_m1_bars", None)
            chart_df = pd.DataFrame(bars) if bars else pd.DataFrame()

        tf_key = getattr(self.win, "_tf_key", "1m")
        self.update_chart_data(chart_df, tf_key=tf_key)

    def _render_current_snapshot(self, chart_df: pd.DataFrame, window_bars: int = 60):
        """
        A mikroszintű adatok kirajzolása a lightweight_charts-on a generate_gif.py mintájára,
        egyetlen JS batch-ben (bulk_run) a UI fagyások elkerülésére.
        """
        if not self.is_visible or not self.micro_snapshot:
            return

        bulk_ctx = getattr(self.chart, "bulk_run", None) or getattr(
            getattr(self.win, "bid_line", None), "bulk_run", None
        )
        ctx = bulk_ctx if bulk_ctx is not None else contextlib.nullcontext()
        try:
          with ctx:
            self.clear_all_drawings()

            is_alap = (self.detail_mode == "alap")
            show_prices = getattr(self, "show_price_labels", True)

            micro_fibo = self.micro_snapshot.get("fibo", {})
            micro_smc = self.micro_snapshot.get("smc", {})

            local_high = micro_fibo.get("local_high", 0.0)
            local_low = micro_fibo.get("local_low", 0.0)
            local_eq = micro_fibo.get("equilibrium", 0.0)
            ote_min = micro_fibo.get("ote_min", 0.0)
            ote_max = micro_fibo.get("ote_max", 0.0)

            # Chart időpont határok (a visszakeresési ablakhoz igazítva)
            snap_w = micro_smc.get("window_bars", window_bars)
            n_w = min(len(chart_df), snap_w)
            w_df = chart_df.iloc[-n_w:]
            bar_times = [str(t) for t in w_df["time"].tolist()]
            used_slots: Dict[str, List[int]] = {}
            default_start = bar_times[0]
            chart_end = bar_times[-1]

            # 1. Fibonacci OTE Golden Pocket Sáv (Arany áttetsző doboz) és 50% Equilibrium (finom pontozott vonalszakasz)
            if ote_min > 0 and ote_max > 0:
                b_ote = self.chart.box(
                    start_time=default_start,
                    start_value=ote_max,
                    end_time=chart_end,
                    end_value=ote_min,
                    color="#FFD700",
                    fill_color="rgba(255, 215, 0, 0.12)",
                    width=1,
                    style="dashed"
                )
                self.boxes.append(b_ote)

            if local_eq > 0:
                tl_eq = self.chart.trend_line(
                    start_time=default_start,
                    start_value=local_eq,
                    end_time=chart_end,
                    end_value=local_eq,
                    round=False,
                    line_color="rgba(144, 164, 174, 0.45)",
                    width=1,
                    style="dotted"
                )
                self.trend_lines.append(tl_eq)

            # 2. Order Blockok (Bika = Zöld, Medve = Piros) az intézményi sztenderd szerint
            all_obs = micro_smc.get("all_order_blocks", micro_smc.get("order_blocks", []))
            max_ob = 1 if is_alap else 3
            bull_obs = [b for b in all_obs if b["type"] == "BULLISH_OB"][-max_ob:]
            bear_obs = [b for b in all_obs if b["type"] == "BEARISH_OB"][-max_ob:]

            for ob in bull_obs:
                t0 = ob.get("start_time") or default_start
                t1 = ob.get("end_time") or chart_end
                b_box = self.chart.box(
                    start_time=t0,
                    start_value=ob["top"],
                    end_time=t1,
                    end_value=ob["bottom"],
                    color="#00E676",
                    fill_color="rgba(0, 230, 118, 0.20)",
                    width=1,
                    style="solid"
                )
                self.boxes.append(b_box)
                if not is_alap and ob.get("mt", 0.0) > 0:
                    tl_mt = self.chart.trend_line(
                        start_time=t0,
                        start_value=ob["mt"],
                        end_time=t1,
                        end_value=ob["mt"],
                        round=False,
                        line_color="#00E676",
                        width=1,
                        style="dotted"
                    )
                    self.trend_lines.append(tl_mt)
                strg = ob.get("strength", 50.0)
                txt = f"Bika OB ({strg:.0f}%)" if show_prices else "Bika OB"
                self._add_marker_safe(bar_times, used_slots, t0, "below", "circle", "#00E676", txt)

            for ob in bear_obs:
                t0 = ob.get("start_time") or default_start
                t1 = ob.get("end_time") or chart_end
                b_box = self.chart.box(
                    start_time=t0,
                    start_value=ob["top"],
                    end_time=t1,
                    end_value=ob["bottom"],
                    color="#FF1744",
                    fill_color="rgba(255, 23, 68, 0.20)",
                    width=1,
                    style="solid"
                )
                self.boxes.append(b_box)
                if not is_alap and ob.get("mt", 0.0) > 0:
                    tl_mt = self.chart.trend_line(
                        start_time=t0,
                        start_value=ob["mt"],
                        end_time=t1,
                        end_value=ob["mt"],
                        round=False,
                        line_color="#00E676",
                        width=1,
                        style="dotted"
                    )
                    self.trend_lines.append(tl_mt)
                strg = ob.get("strength", 50.0)
                txt = f"Medve OB ({strg:.0f}%)" if show_prices else "Medve OB"
                self._add_marker_safe(bar_times, used_slots, t0, "above", "circle", "#FF1744", txt)

            # 4. Fair Value Gapek (Bika = Zöld, Medve = Piros áttetsző dobozok)
            all_fvgs = micro_smc.get("all_fair_value_gaps", micro_smc.get("fair_value_gaps", []))
            max_fvg = 1 if is_alap else 4
            recent_fvgs = all_fvgs[-max_fvg:]
            for fvg in recent_fvgs:
                t0 = fvg.get("start_time") or default_start
                t1 = fvg.get("end_time") or chart_end
                is_bull_fvg = (fvg.get("type", "") == "BULLISH_FVG")
                f_col = "#00C853" if is_bull_fvg else "#D50000"
                f_fill = "rgba(0, 200, 83, 0.16)" if is_bull_fvg else "rgba(213, 0, 0, 0.16)"
                f_txt = "Bika FVG" if is_bull_fvg else "Medve FVG"

                f_box = self.chart.box(
                    start_time=t0,
                    start_value=fvg["top"],
                    end_time=t1,
                    end_value=fvg["bottom"],
                    color=f_col,
                    fill_color=f_fill,
                    width=1,
                    style="dotted"
                )
                self.boxes.append(f_box)

                # Consequent Encroachment (C.E. 50%) intézményi felezővonal
                ce_lvl = fvg.get("ce", 0.0)
                if ce_lvl > 0:
                    tl_ce = self.chart.trend_line(
                        start_time=t0,
                        start_value=ce_lvl,
                        end_time=t1,
                        end_value=ce_lvl,
                        round=False,
                        line_color=f_col,
                        width=1,
                        style="dotted"
                    )
                    self.trend_lines.append(tl_ce)

                self._add_marker_safe(bar_times, used_slots, t0, "inside", "circle", f_col, f_txt)

            # 5. BOS és CHoCH kitörési vonalak és markerek a generate_gif.py szerint
            struct_events = micro_smc.get("structure_events", [])
            for ev in struct_events[-4:]:
                t0 = ev.get("start_time") or default_start
                t1 = ev.get("end_time") or chart_end
                lvl = ev.get("level", 0.0)
                ev_type = ev.get("type", "BOS")
                direction = ev.get("direction", "BULLISH")
                line_col = "#FFA500" if ev_type == "BOS" else "#00E5FF"

                if lvl > 0:
                    tl = self.chart.trend_line(
                        start_time=t0,
                        start_value=lvl,
                        end_time=t1,
                        end_value=lvl,
                        round=False,
                        line_color=line_col,
                        width=2,
                        style="dashed"
                    )
                    self.trend_lines.append(tl)

                    self._add_marker_safe(
                        bar_times, used_slots, t1,
                        "above" if direction == "BEARISH" else "below",
                        "arrow_down" if direction == "BEARISH" else "arrow_up",
                        line_col, f"{ev_type}"
                    )

            # 6. Swing Highs / Lows ZigZag vonal a generate_gif.py szerint
            swing_pts = micro_smc.get("swing_points", [])
            if len(swing_pts) >= 2:
                for i in range(len(swing_pts) - 1):
                    p1 = swing_pts[i]
                    p2 = swing_pts[i + 1]
                    t_a = p1.get("time")
                    t_b = p2.get("time")
                    l_a = p1.get("level")
                    l_b = p2.get("level")
                    if t_a and t_b and l_a and l_b:
                        # Vékony, finom cikcakk vonal a csúcsok és völgyek között
                        col = "rgba(76, 175, 80, 0.4)" if p1["type"] == "LOW" else "rgba(244, 67, 54, 0.4)"
                        tl_sw = self.chart.trend_line(
                            start_time=t_a,
                            start_value=l_a,
                            end_time=t_b,
                            end_value=l_b,
                            round=False,
                            line_color=col,
                            width=1,
                            style="solid"
                        )
                        self.trend_lines.append(tl_sw)

            # 7. Likviditási szintek (BSL & SSL Equal Highs/Lows) a generate_gif.py szerint
            liquidity_pools = micro_smc.get("liquidity", [])
            for liq in liquidity_pools[-4:]:
                l_type = liq.get("type", "BSL")
                lvl = liq.get("level", 0.0)
                t0 = liq.get("start_time") or default_start
                t1 = liq.get("end_time") or chart_end
                is_swept = liq.get("is_swept", False)
                l_col = "#FF7043" if ("BSL" in l_type or l_type == "EQH") else "#26C6DA"

                if lvl > 0:
                    tl_liq = self.chart.trend_line(
                        start_time=t0,
                        start_value=lvl,
                        end_time=t1,
                        end_value=lvl,
                        round=False,
                        line_color=l_col,
                        width=1,
                        style="dashed"
                    )
                    self.trend_lines.append(tl_liq)
                    self._add_marker_safe(
                        bar_times, used_slots, t0,
                        "above" if ("BSL" in l_type or l_type == "EQH") else "below",
                        "circle", l_col, f"{l_type}"
                    )

            # 8. SÖPRÉSI (SWEEP / TURTLE SOUP) Események kirajzolása a generate_gif.py mintájára
            sweeps = micro_smc.get("sweeps", [])
            for swp in sweeps[-4:]:
                sw_type = swp.get("type", "BSL")
                lvl = swp.get("level", 0.0)
                t_swp = swp.get("swept_time") or swp.get("time")
                wick_p = swp.get("swept_price") or swp.get("wick_price", lvl)
                t_prev = swp.get("start_time") or default_start

                if t_swp and lvl > 0 and wick_p > 0:
                    is_bsl = ("BSL" in sw_type)
                    m_color = "#FF1744" if is_bsl else "#00E676"
                    m_pos = "above" if is_bsl else "below"
                    m_shape = "arrow_down" if is_bsl else "arrow_up"
                    m_txt = f"🧹 SWEEP ({'BSL' if is_bsl else 'SSL'})"

                    self._add_marker_safe(bar_times, used_slots, t_swp, m_pos, m_shape, m_color, m_txt)

                    try:
                        tl_swp = self.chart.trend_line(
                            start_time=t_prev,
                            start_value=lvl,
                            end_time=t_swp,
                            end_value=wick_p,
                            round=False,
                            line_color=m_color,
                            width=2,
                            style="solid"
                        )
                        self.trend_lines.append(tl_swp)
                    except Exception:
                        pass

            # 9. Previous Day High & Low (PDH / PDL) ha elérhető
            pdh_pdl = micro_smc.get("pdh_pdl", {})
            pdh = pdh_pdl.get("pdh", 0.0)
            pdl = pdh_pdl.get("pdl", 0.0)
            if pdh > 0 and pdl > 0:
                tl_pdh = self.chart.trend_line(
                    start_time=default_start,
                    start_value=pdh,
                    end_time=chart_end,
                    end_value=pdh,
                    round=False,
                    line_color="rgba(255, 255, 255, 0.45)",
                    width=1,
                    style="dotted"
                )
                self.trend_lines.append(tl_pdh)
                tl_pdl = self.chart.trend_line(
                    start_time=default_start,
                    start_value=pdl,
                    end_time=chart_end,
                    end_value=pdl,
                    round=False,
                    line_color="rgba(255, 255, 255, 0.45)",
                    width=1,
                    style="dotted"
                )
                self.trend_lines.append(tl_pdl)

            # 10. SWAP ZÓNÁK (Inversion FVG és Breaker Block Support <-> Resistance polaritásváltások)
            if not is_alap:
                swap_zones = micro_smc.get("swap_zones", [])
                for sw in swap_zones[-4:]:
                    sw_type = sw.get("type", "BULLISH_SWAP_IFVG")
                    sw_top = sw.get("top", 0.0)
                    sw_bot = sw.get("bottom", 0.0)
                    t0 = sw.get("start_time") or default_start
                    t1 = sw.get("end_time") or chart_end
                    is_bull = sw_type.startswith("BULLISH")

                    sw_col = "#00E676" if is_bull else "#FF1744"
                    sw_fill = "rgba(0, 230, 118, 0.16)" if is_bull else "rgba(255, 23, 68, 0.16)"
                    sw_label = "🔄 SWAP (Támasz)" if is_bull else "🔄 SWAP (Ell.)"
                    if "BB" in sw_type:
                        sw_label += " BB"
                    else:
                        sw_label += " IFVG"

                    b_swap = self.chart.box(
                        start_time=t0,
                        start_value=sw_top,
                        end_time=t1,
                        end_value=sw_bot,
                        color=sw_col,
                        fill_color=sw_fill,
                        width=1,
                        style="dashed"
                    )
                    self.boxes.append(b_swap)

                    # C.E. (50%) vonal a Swap zónán belül is
                    ce_sw = sw.get("ce", 0.0)
                    if ce_sw > 0:
                        tl_ce_sw = self.chart.trend_line(
                            start_time=t0,
                            start_value=ce_sw,
                            end_time=t1,
                            end_value=ce_sw,
                            round=False,
                            line_color=sw_col,
                            width=1,
                            style="dotted"
                        )
                        self.trend_lines.append(tl_ce_sw)

                    self._add_marker_safe(
                        bar_times, used_slots, t0,
                        "below" if is_bull else "above", "circle", sw_col, sw_label
                    )

            # 11. UNICORN MODEL (A++ Kiemelt Konfluencia: Breaker Block + Nested FVG)
            unicorns = micro_smc.get("unicorns", [])
            for uni in unicorns:
                u_type = uni.get("type", "BULLISH_UNICORN")
                u_top = uni.get("top", 0.0)
                u_bot = uni.get("bottom", 0.0)
                t0 = uni.get("start_time") or default_start
                t1 = uni.get("end_time") or chart_end
                is_bull = "BULLISH" in u_type
                u_col = "#FFD700"  # Arany szegély az A++ setupnak
                u_fill = "rgba(0, 230, 118, 0.28)" if is_bull else "rgba(255, 23, 68, 0.28)"

                b_uni = self.chart.box(
                    start_time=t0,
                    start_value=u_top,
                    end_time=t1,
                    end_value=u_bot,
                    color=u_col,
                    fill_color=u_fill,
                    width=2,
                    style="solid"
                )
                self.boxes.append(b_uni)

                ce_uni = uni.get("ce", 0.0)
                if ce_uni > 0:
                    tl_ce_u = self.chart.trend_line(
                        start_time=t0,
                        start_value=ce_uni,
                        end_time=t1,
                        end_value=ce_uni,
                        round=False,
                        line_color="#FFD700",
                        width=1,
                        style="solid"
                    )
                    self.trend_lines.append(tl_ce_u)

                self._add_marker_safe(
                    bar_times, used_slots, t0,
                    "below" if is_bull else "above",
                    "arrow_up" if is_bull else "arrow_down",
                    "#FFD700", "🦄 UNICORN (A++)"
                )

            # 12. ASIAN RANGE (Asia High & Asia Low)
            if not is_alap:
                asian_range = micro_smc.get("asian_range", {})
                a_high = asian_range.get("asia_high", 0.0)
                a_low = asian_range.get("asia_low", 0.0)
                t_asia_start = asian_range.get("start_time") or default_start
                if a_high > 0 and a_low > 0:
                    tl_ah = self.chart.trend_line(
                        start_time=t_asia_start,
                        start_value=a_high,
                        end_time=chart_end,
                        end_value=a_high,
                        round=False,
                        line_color="#80D8FF",
                        width=1,
                        style="dotted"
                    )
                    self.trend_lines.append(tl_ah)
                    tl_al = self.chart.trend_line(
                        start_time=t_asia_start,
                        start_value=a_low,
                        end_time=chart_end,
                        end_value=a_low,
                        round=False,
                        line_color="#80D8FF",
                        width=1,
                        style="dotted"
                    )
                    self.trend_lines.append(tl_al)
                    self._add_marker_safe(bar_times, used_slots, t_asia_start, "above", "circle", "#80D8FF", "Asia High")
                    self._add_marker_safe(bar_times, used_slots, t_asia_start, "below", "circle", "#80D8FF", "Asia Low")

                # 13. DISPLACEMENT Gyertyák jelölése
                displacements = micro_smc.get("displacements", [])
                for disp in displacements[-2:]:
                    t_disp = disp.get("time")
                    if t_disp:
                        self._add_marker_safe(
                            bar_times, used_slots, t_disp,
                            "below" if disp.get("direction") == "BULLISH" else "above",
                            "circle", "#FFEA00", "⚡ DISP"
                        )

            # 14. Múltbeli Célpontok (Draw on Liquidity - DOL) Makro Horgonyok Ray-Casting vonalak
            curr_c = float(chart_df["close"].iloc[-1])
            p_dec = self._price_decimals(curr_c)
            macro_anchors = micro_smc.get("macro_anchors", micro_smc.get("macro_targets", {}))
            ceilings = macro_anchors.get("ceilings", [])
            floors = macro_anchors.get("floors", [])

            max_macro_lvls = 1 if is_alap else 2

            # Ellenállások (Ceilings / BSL - Alapban 1, egyébként max 2 szint)
            for idx, c_item in enumerate(ceilings[:max_macro_lvls]):
                c_lvl = c_item.get("level", 0.0)
                age = c_item.get("age_hours", 0)
                if c_lvl > 0:
                    tl_ceil = self.chart.trend_line(
                        start_time=default_start,
                        start_value=c_lvl,
                        end_time=chart_end,
                        end_value=c_lvl,
                        round=False,
                        line_color="#FF5252",
                        width=2 if idx == 0 else 1,
                        style="dashed"
                    )
                    self.trend_lines.append(tl_ceil)
                    price_part = f": {c_lvl:.{p_dec}f}" if show_prices else ""
                    age_part = f" ({age:.0f}h)" if (age and show_prices) else ""
                    lbl_t = f"🎯 ELLENÁLLÁS {idx+1}{price_part}{age_part}"
                    self._add_marker_safe(bar_times, used_slots, chart_end, "above", "arrow_down", "#FF5252", lbl_t, min_gap=10)

            # Támaszok (Floors / SSL - Alapban 1, egyébként max 2 szint)
            for idx, f_item in enumerate(floors[:max_macro_lvls]):
                f_lvl = f_item.get("level", 0.0)
                age = f_item.get("age_hours", 0)
                if f_lvl > 0:
                    tl_floor = self.chart.trend_line(
                        start_time=default_start,
                        start_value=f_lvl,
                        end_time=chart_end,
                        end_value=f_lvl,
                        round=False,
                        line_color="#00E676",
                        width=2 if idx == 0 else 1,
                        style="dashed"
                    )
                    self.trend_lines.append(tl_floor)
                    price_part = f": {f_lvl:.{p_dec}f}" if show_prices else ""
                    age_part = f" ({age:.0f}h)" if (age and show_prices) else ""
                    lbl_t = f"🎯 TÁMASZ {idx+1}{price_part}{age_part}"
                    self._add_marker_safe(bar_times, used_slots, chart_end, "below", "arrow_up", "#00E676", lbl_t, min_gap=10)

            # 14.b HTF (H1) Order Block DOBOZOK kirajzolása (hogy 1M-en is látszódjanak a felső és alsó zónák!)
            h_tol = max(curr_c * 0.002, 0.0005)
            htf_obs = macro_anchors.get("htf_order_blocks", [])
            htf_bears = [b for b in htf_obs if b.get("type") == "BEARISH_OB" and b.get("bottom", 0.0) >= curr_c - h_tol]
            htf_bulls = [b for b in htf_obs if b.get("type") == "BULLISH_OB" and b.get("top", 0.0) <= curr_c + h_tol]

            # Felső H1 Medve Dobozok (Supply zónák a csúcsokon felül)
            for ob_h in htf_bears[:max_macro_lvls]:
                b_htf = self.chart.box(
                    start_time=default_start,
                    start_value=ob_h["top"],
                    end_time=chart_end,
                    end_value=ob_h["bottom"],
                    color="#FF5252",
                    fill_color="rgba(255, 82, 82, 0.18)",
                    width=1,
                    style="dashed"
                )
                self.boxes.append(b_htf)
                price_txt = f" ({ob_h['bottom']:.{p_dec}f} - {ob_h['top']:.{p_dec}f})" if show_prices else ""
                self._add_marker_safe(bar_times, used_slots, chart_end, "above", "arrow_down", "#FF5252", f"🎯 H1 Medve OB{price_txt}", min_gap=10)

            # Alsó H1 Bika Dobozok (Demand zónák alul)
            for ob_l in htf_bulls[:max_macro_lvls]:
                b_htf_l = self.chart.box(
                    start_time=default_start,
                    start_value=ob_l["top"],
                    end_time=chart_end,
                    end_value=ob_l["bottom"],
                    color="#00E676",
                    fill_color="rgba(0, 230, 118, 0.18)",
                    width=1,
                    style="dashed"
                )
                self.boxes.append(b_htf_l)
                price_txt = f" ({ob_l['bottom']:.{p_dec}f} - {ob_l['top']:.{p_dec}f})" if show_prices else ""
                self._add_marker_safe(bar_times, used_slots, chart_end, "below", "arrow_up", "#00E676", f"🎯 H1 Bika OB{price_txt}", min_gap=10)

            # Horizontális szélsőértékek (Horizon High & Horizon Low)
            eq_tol = max(curr_c * 0.0004, 0.0001)
            h_low = macro_anchors.get("horizon_low", 0.0)
            floor_lvls = [f.get("level", 0.0) for f in floors[:max_macro_lvls]]
            if h_low > 0 and h_low < curr_c and not any(abs(h_low - fl) < eq_tol for fl in floor_lvls):
                tl_hl = self.chart.trend_line(
                    start_time=default_start,
                    start_value=h_low,
                    end_time=chart_end,
                    end_value=h_low,
                    round=False,
                    line_color="#FFD700",
                    width=1,
                    style="dotted"
                )
                self.trend_lines.append(tl_hl)
                price_txt = f": {h_low:.{p_dec}f}" if show_prices else ""
                self._add_marker_safe(bar_times, used_slots, chart_end, "below", "circle", "#FFD700", f"👑 HORIZONT ALJA{price_txt}", min_gap=10)

            h_high = macro_anchors.get("horizon_high", 0.0)
            ceil_lvls = [c.get("level", 0.0) for c in ceilings[:max_macro_lvls]]
            if h_high > 0 and h_high > curr_c and not any(abs(h_high - cl) < eq_tol for cl in ceil_lvls):
                tl_hh = self.chart.trend_line(
                    start_time=default_start,
                    start_value=h_high,
                    end_time=chart_end,
                    end_value=h_high,
                    round=False,
                    line_color="#FFD700",
                    width=1,
                    style="dotted"
                )
                self.trend_lines.append(tl_hh)
                price_txt = f": {h_high:.{p_dec}f}" if show_prices else ""
                self._add_marker_safe(bar_times, used_slots, chart_end, "above", "circle", "#FFD700", f"👑 HORIZONT CSÚCS{price_txt}", min_gap=10)

            # 13.b ICT Knowledge Library Bővítések (BPR, Rejection Block, Volume Imbalance, TDO)
            if not is_alap:
                for bpr in micro_smc.get("bpr_zones", [])[-2:]:
                    b_bpr = self.chart.box(
                        start_time=bpr.get("start_time") or default_start,
                        start_value=bpr["top"],
                        end_time=bpr.get("end_time") or chart_end,
                        end_value=bpr["bottom"],
                        color="#00E5FF",
                        fill_color="rgba(0, 229, 255, 0.22)",
                        width=1,
                        style="dashed"
                    )
                    self.boxes.append(b_bpr)
                    self._add_marker_safe(bar_times, used_slots, bpr.get("start_time") or default_start, "above", "circle", "#00E5FF", "⚖️ BPR")

                for rb in micro_smc.get("rejection_blocks", [])[-3:]:
                    is_b_rb = rb.get("type") == "BULLISH_RB"
                    rb_col = "#69F0AE" if is_b_rb else "#FF8A80"
                    tl_rb = self.chart.trend_line(
                        start_time=rb.get("start_time") or default_start,
                        start_value=rb["rb_level"],
                        end_time=rb.get("end_time") or chart_end,
                        end_value=rb["rb_level"],
                        round=False,
                        line_color=rb_col,
                        width=1,
                        style="dashed"
                    )
                    self.trend_lines.append(tl_rb)
                    self._add_marker_safe(
                        bar_times, used_slots, rb.get("start_time") or default_start,
                        "below" if is_b_rb else "above", "circle", rb_col, "RB (Test)"
                    )

                for vi in micro_smc.get("volume_imbalances", [])[-3:]:
                    is_b_vi = vi.get("type") == "BULLISH_VI"
                    vi_col = "#B9F6CA" if is_b_vi else "#FF80AB"
                    b_vi = self.chart.box(
                        start_time=vi.get("start_time") or default_start,
                        start_value=vi["top"],
                        end_time=vi.get("end_time") or chart_end,
                        end_value=vi["bottom"],
                        color=vi_col,
                        fill_color="rgba(185, 246, 202, 0.14)" if is_b_vi else "rgba(255, 128, 171, 0.14)",
                        width=1,
                        style="dotted"
                    )
                    self.boxes.append(b_vi)

                t_ctx = micro_smc.get("ict_time_context", {})
                tdo_px = t_ctx.get("tdo_price")
                if tdo_px and local_low > 0 and local_high > 0 and (local_low * 0.995 <= tdo_px <= local_high * 1.005):
                    tl_tdo = self.chart.trend_line(
                        start_time=default_start,
                        start_value=tdo_px,
                        end_time=chart_end,
                        end_value=tdo_px,
                        round=False,
                        line_color="#E040FB",
                        width=1,
                        style="dotted"
                    )
                    self.trend_lines.append(tl_tdo)

            # 14. In-Chart HUD frissítése a bal felső sarokban
            first_bull = next((b for b in bull_obs if b.get("is_active")), (bull_obs[-1] if bull_obs else None))
            first_bear = next((b for b in bear_obs if b.get("is_active")), (bear_obs[-1] if bear_obs else None))
            first_fvg = next((f for f in recent_fvgs if f.get("is_active")), (recent_fvgs[-1] if recent_fvgs else None))
            self._update_in_chart_hud(micro_fibo, first_bull, first_bear, first_fvg, micro_smc)

        except Exception as e:
            print(f"[SMC-Overlay] ⚠️ Renderelési hiba: {e}", flush=True)

    def _update_in_chart_hud(self, micro_fibo, bull_ob, bear_ob, fvg, micro_smc):
        """In-chart lebegő információs panel frissítése TradingView stílusú kompakt Legend kártyaként."""
        sym = self.coordinator.symbol if self.coordinator else "XAUUSD"
        tf_str = self.current_tf.upper()
        local_bias = self.micro_snapshot.get("local_bias", "NEUTRAL") if self.micro_snapshot else "NEUTRAL"
        bias_color = "#26a69a" if local_bias == "BULLISH" else ("#ef5350" if local_bias == "BEARISH" else "#ffa726")

        ote_min = micro_fibo.get("ote_min", 0.0)
        ote_max = micro_fibo.get("ote_max", 0.0)
        eq = micro_fibo.get("equilibrium", 0.0)
        l_high = micro_fibo.get("local_high", 0.0)
        l_low = micro_fibo.get("local_low", 0.0)
        p_range = micro_fibo.get("price_range", 0.0)
        p_dec = self._price_decimals(l_high)

        # Killzone + Macro + Silver Bullet + 2022 Model állapotjelző jelvények
        kz = micro_smc.get("killzone_status", "OFF-HOURS")
        kz_col = "#00E676" if "KZ" in kz else ("#FFD54F" if "LUNCH" in kz else "#90A4AE")
        kz_badge = f"<span style='background-color: rgba(255,255,255,0.08); border: 1px solid {kz_col}; border-radius: 3px; padding: 1px 6px; color: {kz_col}; font-weight: bold; margin-left: 6px; font-size: 10px;'>⏰ {kz}</span>"

        t_ctx = micro_smc.get("ict_time_context", {})
        if t_ctx.get("macro_window"):
            kz_badge += f"<span style='background-color: rgba(255,214,0,0.18); border: 1px solid #FFD600; border-radius: 3px; padding: 1px 6px; color: #FFD600; font-weight: bold; margin-left: 5px; font-size: 10px;'>⚡ {t_ctx['macro_window']}</span>"
        if t_ctx.get("silver_bullet"):
            kz_badge += f"<span style='background-color: rgba(0,229,255,0.18); border: 1px solid #00E5FF; border-radius: 3px; padding: 1px 6px; color: #00E5FF; font-weight: bold; margin-left: 5px; font-size: 10px;'>🔫 {t_ctx['silver_bullet']}</span>"
        m2022 = micro_smc.get("ict_2022_model")
        if m2022:
            m_col = "#00E676" if m2022.get("direction") == "BULLISH" else "#FF1744"
            kz_badge += f"<span style='background-color: rgba(255,215,0,0.20); border: 1px solid {m_col}; border-radius: 3px; padding: 1px 6px; color: #FFD700; font-weight: bold; margin-left: 5px; font-size: 10px;'>{m2022['label']}</span>"

        # Struktúra (BOS / CHoCH) a helyi ablakból
        events = micro_smc.get("structure_events", [])
        last_ev = events[-1] if events else None
        struct_html = ""
        if last_ev:
            s_color = "#FFA500" if last_ev.get("type") == "BOS" else "#00E5FF"
            struct_html = f"<span style='color: {s_color}; margin-left: 6px; font-weight: bold;'>⚡ {last_ev['type']} ({last_ev['direction'][:4]}) @ {last_ev['level']:.{p_dec}f}</span>"

        # Legfrissebb Söprés (Sweep / Turtle Soup) ellenőrzése
        sweeps = micro_smc.get("sweeps", [])
        last_swp = sweeps[-1] if sweeps else None
        sweep_html = ""
        if last_swp:
            is_bsl = ("BSL" in last_swp.get("type", ""))
            sw_col = "#FF1744" if is_bsl else "#00E676"
            sw_name = "BSL" if is_bsl else "SSL"
            lvl = last_swp.get("level", 0.0)
            sweep_html = f"<span style='color: {sw_col}; margin-left: 8px; font-weight: bold;'>🧹 SWEEP ({sw_name} @ {lvl:.{p_dec}f})</span>"

        # PDH / PDL szintek szöveges kijelzése ha van
        pdh_pdl = micro_smc.get("pdh_pdl", {})
        pdh_html = ""
        if pdh_pdl.get("pdh", 0) > 0 and pdh_pdl.get("pdl", 0) > 0:
            pdh_html = f"<span style='color: #555; margin: 0 4px;'>|</span><span style='color: #ECEFF1;'>PDH: <b style='color: #FFD54F;'>{pdh_pdl['pdh']:.{p_dec}f}</b> PDL: <b style='color: #FFD54F;'>{pdh_pdl['pdl']:.{p_dec}f}</b></span>"

        # Legfrissebb aktív Swap Zóna ellenőrzése
        swap_zones = micro_smc.get("swap_zones", [])
        active_swaps = [s for s in swap_zones if s.get("is_active", True)]
        last_swap = active_swaps[-1] if active_swaps else (swap_zones[-1] if swap_zones else None)
        swap_html = ""
        if last_swap:
            is_b = last_swap.get("type", "").startswith("BULLISH")
            col_sw = "#00E676" if is_b else "#FF1744"
            sw_lbl = "Támasz" if is_b else "Ell."
            kind = "IFVG" if "IFVG" in last_swap.get("type", "") else "BB"
            swap_html = f"<span style='color: #555; margin: 0 4px;'>|</span><span style='color: {col_sw};'>🔄 Swap: <b>{sw_lbl} {kind}</b> [{last_swap['bottom']:.{p_dec}f} – {last_swap['top']:.{p_dec}f}]</span>"

        # Unicorn Zóna ellenőrzése
        unicorns = micro_smc.get("unicorns", [])
        active_unis = [u for u in unicorns if u.get("is_active", True)]
        last_uni = active_unis[-1] if active_unis else (unicorns[-1] if unicorns else None)
        uni_html = ""
        if last_uni:
            is_b = "BULLISH" in last_uni.get("type", "")
            u_col = "#00E676" if is_b else "#FF1744"
            uni_html = f"<span style='color: #555; margin: 0 4px;'>|</span><span style='color: #FFD700;'>🦄 Unicorn: <b style='color: {u_col};'>{last_uni['name']}</b> [{last_uni['bottom']:.{p_dec}f} – {last_uni['top']:.{p_dec}f}]</span>"

        # Asian Range ellenőrzése
        asian_range = micro_smc.get("asian_range", {})
        asia_html = ""
        if asian_range.get("asia_high", 0) > 0 and asian_range.get("asia_low", 0) > 0:
            asia_html = f"<span style='color: #555; margin: 0 4px;'>|</span><span style='color: #80D8FF;'>🌏 Ázsia: <b>{asian_range['asia_low']:.{p_dec}f} – {asian_range['asia_high']:.{p_dec}f}</b></span>"

        # Makroszintű Horizont és Célpontok (Ray-Casting BSL/SSL kijelzés)
        macro_anchors = micro_smc.get("macro_anchors", micro_smc.get("macro_targets", {}))
        h_label = macro_anchors.get("horizon_label", "Adaptív Horizont")
        ceils = macro_anchors.get("ceilings", [])
        flrs = macro_anchors.get("floors", [])
        c_top = f"{ceils[0]['level']:.{p_dec}f}" if ceils else "N/A"
        f_top = f"{flrs[0]['level']:.{p_dec}f}" if flrs else "N/A"
        horizon_badge = f"<span style='background-color: rgba(41,98,255,0.22); border: 1px solid #2962ff; border-radius: 3px; padding: 1px 6px; color: #82b1ff; font-weight: bold; margin-left: 6px; font-size: 10px;'>⏱️ {h_label}</span>"
        targets_badge = f"<span style='background-color: rgba(0,0,0,0.5); border: 1px solid rgba(255,255,255,0.18); border-radius: 3px; padding: 1px 6px; margin-left: 6px; font-size: 10px;'>🎯 Makro: <span style='color: #FF5252; font-weight: bold;'>▲ {c_top}</span> | <span style='color: #00E676; font-weight: bold;'>▼ {f_top}</span></span>"

        # Emberi chartolvasás alapú Állapotgép Predikció (Doboz -> Célzóna + Várható Δ)
        state_pred = micro_smc.get("state_prediction", {})
        polars_html = ""
        if state_pred:
            st_txt = state_pred.get("state", "—")
            st_dir = state_pred.get("direction", "WAIT")
            st_prob = state_pred.get("probability", 50)
            st_tgt = state_pred.get("target_name", "—")
            st_px = state_pred.get("target_price", 0.0)
            st_delta = state_pred.get("delta", 0.0)
            if st_dir == "LONG":
                p_col = "#00E676"
                d_sign = "+"
            elif st_dir == "SHORT":
                p_col = "#FF1744"
                d_sign = "-"
            else:
                p_col = "#FFD54F"
                d_sign = "±"
            tgt_part = ""
            if st_px > 0:
                tgt_part = (
                    f"<br><span style='color:#B0BEC5;'>🎯 Cél: <b style='color:#FFF;'>{st_tgt}</b> "
                    f"@ <b style='color:{p_col};'>{st_px:.{p_dec}f}</b> "
                    f"(<b style='color:{p_col};'>{d_sign}{abs(st_delta):.{p_dec}f}</b>)</span>"
                )
            polars_html = (
                f"🧭 <b style='color:#FFF;'>{st_txt}</b><br>"
                f"🔮 Irány: <b style='color:{p_col};'>{st_dir} ({st_prob}%)</b>"
                f"{tgt_part}"
            )

        hud_html = f"""
        ;(function() {{
            var hud = document.getElementById('htf-in-chart-hud');
            if (!hud) {{
                hud = document.createElement('div');
                hud.id = 'htf-in-chart-hud';
                hud.style.position = 'absolute';
                hud.style.top = '34px';
                hud.style.left = '8px';
                hud.style.width = '262px';
                hud.style.zIndex = '500';
                hud.style.backgroundColor = 'rgba(13, 16, 22, 0.88)';
                hud.style.border = '1px solid rgba(80, 95, 120, 0.55)';
                hud.style.borderRadius = '6px';
                hud.style.padding = '8px 10px';
                hud.style.fontFamily = 'monospace, sans-serif';
                hud.style.fontSize = '12px';
                hud.style.color = '#e0e0e0';
                hud.style.pointerEvents = 'none';
                hud.style.lineHeight = '1.42';
                hud.style.boxShadow = '0 4px 12px rgba(0,0,0,0.65)';
                hud.style.backdropFilter = 'blur(4px)';
                document.body.appendChild(hud);
            }}
            hud.style.display = 'block';
            hud.style.top = '34px';
            hud.style.left = '8px';
            hud.style.width = '262px';
            hud.innerHTML = `
                <div style="display: flex; flex-direction: column; gap: 3px;">
                    <div style="font-weight: bold; color: #ff9800; font-size: 12px; border-bottom: 1px solid rgba(255,255,255,0.10); padding-bottom: 3px;">
                        🌐 SMC [ {sym} • {tf_str} ]<br>
                        <span style="color: {bias_color}; font-size: 13px;">● {local_bias}</span>
                    </div>
                    <div style="display: flex; flex-wrap: wrap; gap: 3px; align-items: center;">
                        {kz_badge}
                        {horizon_badge}
                    </div>
                    <div style="font-size: 12px; color: #B0BEC5; display: flex; flex-direction: column; gap: 2px; border-bottom: 1px solid rgba(255,255,255,0.10); padding-bottom: 4px;">
                        <div>📊 Sáv: <b style="color: #FFF;">{l_low:.{p_dec}f}–{l_high:.{p_dec}f}</b></div>
                        <div>⚖️ 50% EQ: <b style="color: #FFF;">{eq:.{p_dec}f}</b></div>
                        <div style="color: #FFD700;">📐 OTE: <b>{min(ote_min, ote_max):.{p_dec}f}–{max(ote_min, ote_max):.{p_dec}f}</b></div>
                        <div>🎯 Makro: <span style="color: #FF5252; font-weight: bold;">▲{c_top}</span> | <span style="color: #00E676; font-weight: bold;">▼{f_top}</span></div>
                        {f'<div>{polars_html}</div>' if polars_html else ''}
                        {f'<div>{struct_html}</div>' if struct_html else ''}
                        {f'<div>{sweep_html}</div>' if sweep_html else ''}
                        {f'<div>{pdh_html}</div>' if pdh_html else ''}
                        {f'<div>{asia_html}</div>' if asia_html else ''}
                        {f'<div>{swap_html}</div>' if swap_html else ''}
                        {f'<div>{uni_html}</div>' if uni_html else ''}
                    </div>
                    <div style="display: flex; flex-direction: column; gap: 2px; font-size: 12px; color: #aaa; padding-top: 2px;">
                        <div style="color: #ddd; font-weight: bold; margin-bottom: 1px;">Jelmagyarázat:</div>
                        <div><span style="color: #FFA500;">▲▼━</span> <b>BOS</b> | <span style="color: #00E5FF;">▲▼━</span> <b>CHoCH</b></div>
                        <div><span style="color: #FFD700;">▲▼■</span> <b>🦄 Unicorn (A++)</b></div>
                        <div><span style="color: #FF1744;">▼━</span> <span style="color: #00E676;">▲━</span> <b>🧹 Sweep (BSL / SSL)</b></div>
                        <div><span style="color: #FF5252;">▼╌</span> <span style="color: #00E676;">▲╌</span> <b>🎯 Makro / H1 OB</b></div>
                        <div><span style="color: #00E676;">■●</span> <b>Bika OB/Swap</b> | <span style="color: #00C853;">■●</span> <b>FVG</b></div>
                        <div><span style="color: #FF1744;">■●</span> <b>Medve OB/Swap</b> | <span style="color: #D50000;">■●</span> <b>FVG</b></div>
                        <div><span style="color: #FF7043;">●╌</span> <b>BSL/EQH</b> | <span style="color: #26C6DA;">●╌</span> <b>SSL/EQL</b></div>
                        <div><span style="color: #FFEA00;">●</span> <b>⚡ Disp.</b> | <span style="color: #FFD700;">●╌</span> <b>👑 Horizont</b></div>
                        <div><span style="color: #80D8FF;">●╌</span> <b>Ázsia H/L</b> | <span style="color: #00E5FF;">■●</span> <b>⚖️ BPR</b></div>
                        <div><span style="color: #69F0AE;">●╌</span><span style="color: #FF8A80;">●╌</span> <b>RB</b> | <span style="color: #B9F6CA;">■</span><span style="color: #FF80AB;">■</span> <b>VI</b></div>
                        <div><span style="color: #E040FB;">╌</span> <b>TDO</b> | <span style="color: rgba(255,255,255,0.6);">╌</span> <b>PDH/PDL</b></div>
                        <div><span style="color: rgba(144,164,174,0.8);">╌</span> <b>50% EQ</b> | <span style="color: #FFD700;">■</span> <b>OTE</b></div>
                        <div><span style="color: rgba(76,175,80,0.8);">╱</span><span style="color: rgba(244,67,54,0.8);">╲</span> <b>Swing</b> | <span style="color: #4169E1;">╌</span> <b>Bid</b></div>
                        <div><span style="color: #228B22;">━╌</span> <span style="color: #B22222;">━╌</span> <b>Poz. / Pend. / S-R</b></div>
                    </div>
                </div>
            `;
        }})();
        """
        try:
            self.chart.run_script(hud_html)
        except Exception:
            pass

    def _hide_all(self):
        """Minden SMC és HTF sáv elrejtése."""
        try:
            for name, line in self.lines.items():
                line.update(0.0)
            self.clear_all_drawings()
            self.chart.run_script("""
            var hud = document.getElementById('htf-in-chart-hud');
            if (hud) hud.style.display = 'none';
            """)
        except Exception as e:
            print(f"[SMC-Overlay] ⚠️ Elrejtési hiba: {e}", flush=True)
