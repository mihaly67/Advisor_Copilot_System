#!/usr/bin/env python3
"""
Pozíció Őr és Kockázatkezelő (Position Guardian & Capital Risk Manager)
====================================================================
Valós idejű közbeszólási réteg az MT5 pozíciók védelmére és az
élő neurális visszacsatolási hurok (Online Learning) vezérlésére.

Felelőssége:
1. Figyeli az aktív MT5 kötéseket (ticket, irány, ár, profit, nyitás óta eltelt idő).
2. Kockázatelemzés: összeveti a kötésméretet az ATR-inverz biztonságos Kelly mérettel.
3. KÖZBESZÓLÁS (Intervention): azonnali kiszállási vészjelzés, ha az él elhalt vagy ellenirányú falba ütközött.
4. Profitmenedzsment vélemény: Breakeven (nullába húzás) és részleges TP javaslatok.
5. Időkorlát őr: 15 perces kemény időléc (30 perc veszélyes; 8-12 percnél lépcsős riasztás).
6. ÉLŐ VISSZACSATOLÁS: Pozíció zárásakor azonnal átadja a tapasztalatot a neurális agynak (PyTorch Actor-Critic online update).
"""

from typing import Dict, Any, List, Optional
from datetime import datetime
import numpy as np
from advisor.config import AdvisorConfig


class PositionGuardian:
    """Aktív pozíciók felügyelete, közbeszólások és élő neurális tanulás."""

    def __init__(self, config: Optional[AdvisorConfig] = None):
        self.config = config or AdvisorConfig()
        # Nyitott pozíciók belső memóriája: ticket -> {open_time, entry_price, type, peak_pnl_pts, state_vec}
        self.active_trades: Dict[int, Dict[str, Any]] = {}
        self.risk_pct_per_trade: float = 0.005  # 0.5% kockázat számlaegyenlegre vetítve
        self.last_closed_trade_report: str = ""

    def update_and_evaluate(
        self,
        mt5_hud_data: Dict[str, Any],
        rl_brain_data: Dict[str, Any],
        sr_data: Dict[str, Any],
        current_spread_pts: float = 0.20,
        nn_brain=None,
        error_attributor=None,
        bars_df=None
    ) -> Dict[str, Any]:
        """Megvizsgálja a futó kötéseket, közbeszólást generál, és záráskor online tanítja az NN-t."""
        tickets = mt5_hud_data.get('pos_tickets', [])
        types = mt5_hud_data.get('pos_types', [])
        prices = mt5_hud_data.get('pos_prices', [])
        balance = float(mt5_hud_data.get('balance', 30000.0))
        equity = float(mt5_hud_data.get('equity', balance))
        margin = float(mt5_hud_data.get('margin', 0.0))
        free_margin = float(mt5_hud_data.get('free_margin', equity))
        margin_level = float(mt5_hud_data.get('margin_level', 999.0))
        pos_profit = float(mt5_hud_data.get('pos_profit', 0.0))
        curr_price = float(mt5_hud_data.get('price', 0.0))
        atr = float(rl_brain_data.get('atr_pts', 1.5)) if 'atr_pts' in rl_brain_data else 1.5
        forecast = float(rl_brain_data.get('forecast', 0.0))
        state_vec = rl_brain_data.get('state_vector', None)

        now = datetime.now()

        # 1. Biztonságos ATR-inverz méret (0.5% kockázat)
        risk_usd = equity * self.risk_pct_per_trade
        is_forex = curr_price < 20.0
        if is_forex:
            pip_size = 0.00010
            stop_pips = max(5.0, (atr / pip_size) * 1.5)
            # Forex: 1 lot = $10 / pip (EURUSD)
            recommended_safe_lots = round(max(0.01, risk_usd / (stop_pips * 10.0)), 2)
        else:
            stop_dist_pts = max(1.0, atr * 1.5)
            recommended_safe_lots = round(max(0.01, risk_usd / (stop_dist_pts * 100.0)), 2)

        # Ellenőrizzük, hogy vannak-e valós kötések (akár pos_tickets, akár pos_types, akár margin alapján)
        has_pos_from_types = any(t != 0 for t in types) if types else False
        has_pos_from_margin = (margin > 0.0)

        valid_tickets = [int(t) for t in tickets if t is not None and t != 0]
        if not valid_tickets and (has_pos_from_types or has_pos_from_margin):
            # Szintetikus ticketek generálása az EA pos_types / margin alapján
            if has_pos_from_types:
                valid_tickets = [2000 + i for i, t in enumerate(types) if t != 0]
            else:
                valid_tickets = [2000]

        valid_tickets_set = set(valid_tickets)

        # Kötésméret (lot) becslése valós PnL és árelmozdulás vagy fedezet alapján
        total_est_lots = 0.0
        if valid_tickets and prices and len(prices) == len(types):
            delta_sum = sum(
                (curr_price - float(p)) if t == 1 else (float(p) - curr_price)
                for t, p in zip(types, prices) if t != 0
            )
            if abs(delta_sum) > 0.05 and abs(pos_profit) > 0.5:
                total_est_lots = round(abs(pos_profit) / (100.0 * abs(delta_sum)), 2)
            elif margin > 0:
                total_est_lots = round(max(0.01, margin / 3800.0), 2)
            else:
                total_est_lots = round(len(valid_tickets) * 0.01, 2)
        elif margin > 0:
            total_est_lots = round(max(0.01, margin / 3800.0), 2)

        # ── 2. LEZÁRT POZÍCIÓK DETEKTÁLÁSA & ÉLŐ NEURÁLIS TANÍTÁS ──
        closed_tickets = [t for t in self.active_trades.keys() if t not in valid_tickets_set]
        for ct in closed_tickets:
            trade_info = self.active_trades.pop(ct)
            entry_p = trade_info['entry_price']
            direction = trade_info['type']
            duration_m = max(0.1, (now - trade_info['open_time']).total_seconds() / 60.0)
            
            # Végső realizált P&L pontban
            realized_pnl = (curr_price - entry_p) if direction == 'BUY' else (entry_p - curr_price)
            
            # RL Reward számítás (Aurum / FinRL log-growth és ATR-skálázott elv)
            # R = (PnL / ATR) - (spread / ATR) - időbüntetés ha túl sokáig ült benne
            pnl_atr = realized_pnl / max(0.5, atr)
            time_penalty = 0.20 if duration_m > 12.0 else 0.0
            reward = float(np.clip(pnl_atr - (current_spread_pts / atr) - time_penalty, -5.0, 5.0))

            learning_msg = ""
            # A) Neurális hálózat online frissítése (PyTorch Actor-Critic Step)
            if nn_brain and trade_info.get('state_vec') is not None and state_vec is not None:
                step_res = nn_brain.online_update(
                    state=trade_info['state_vec'],
                    action_name=direction,
                    reward=reward,
                    next_state=state_vec,
                    done=True
                )
                learning_msg = f" | 🧠 NN Online Step #{step_res['step']} (Loss: {step_res['loss']:.4f}, TD-Error: {step_res['td_error']:+.2f})"

            # B) Retrospektív hibaelemzés ha veszteséges volt
            if error_attributor and realized_pnl < 0 and bars_df is not None:
                err_rec = error_attributor.analyze_trade_error(
                    entry_price=entry_p,
                    exit_price=curr_price,
                    direction=direction,
                    bars_df=bars_df,
                    sr_data=sr_data,
                    hmm_data={},
                    duration_minutes=duration_m
                )
                learning_msg += f" | ❌ Hiba: {err_rec['category']}"

            self.last_closed_trade_report = (
                f"Kötés #{ct} {direction} lezárult @ {curr_price:.2f} ({realized_pnl:+.2f} pt, "
                f"Futási idő: {duration_m:.1f}m, Reward: {reward:+.2f}{learning_msg})"
            )

        # Ha jelenleg nincs nyitott pozíció
        if not valid_tickets:
            op_text = (
                f"Nincs nyitott pozíció. Egyenleg: ${balance:,.2f} | Tőke: ${equity:,.2f} | "
                f"Javasolt max méret: {recommended_safe_lots:.2f} lot (0.5% kockázat, ATR={atr:.2f} pt)."
            )
            if self.last_closed_trade_report:
                op_text += f"\n👉 {self.last_closed_trade_report}"
            return {
                'has_open_trade': False,
                'active_tickets_count': 0,
                'balance': balance,
                'equity': equity,
                'margin': margin,
                'free_margin': free_margin,
                'margin_level': margin_level,
                'pos_profit': pos_profit,
                'total_est_lots': 0.0,
                'recommended_lots': recommended_safe_lots,
                'intervention_needed': False,
                'intervention_type': 'NONE',
                'last_closed_report': self.last_closed_trade_report,
                'guardian_opinion': op_text
            }

        # ── 3. AKTÍV POZÍCIÓK FRISSÍTÉSE & KÖZBESZÓLÁS ──
        interventions: List[str] = []
        is_emergency = False
        trade_summaries: List[str] = []

        # Túlméretezési riasztás (túl nagy kitettség)
        if total_est_lots > recommended_safe_lots * 2.0:
            is_emergency = True
            interventions.append(
                f"🚨 KRITIKUS TÚLMÉRETEZÉS! Nyitott méret: ~{total_est_lots:.2f} lot "
                f"(Javasolt max: {recommended_safe_lots:.2f} lot, {total_est_lots / recommended_safe_lots:.1f}x túllépés!)"
            )

        # Fedezeti szint riasztás
        if 0.0 < margin_level < 150.0:
            is_emergency = True
            interventions.append(
                f"🚨 VESZÉLYES FEDEZETI SZINT: {margin_level:.1f}% (Margin Call fenyegetés! Szabad tőke: ${free_margin:,.2f})"
            )

        for i, t_int in enumerate(valid_tickets):
            t_type = types[i] if i < len(types) else 1
            # Merkava EA konvenció: 1 = BUY, -1 = SELL (0 = nincs pozíció)
            is_sell = (t_type == -1)
            trade_dir = 'SELL' if is_sell else 'BUY'
            t_price = float(prices[i]) if (i < len(prices) and float(prices[i]) > 0) else curr_price

            if t_int not in self.active_trades:
                self.active_trades[t_int] = {
                    'ticket': t_int,
                    'open_time': now,
                    'entry_price': t_price,
                    'type': trade_dir,
                    'peak_pnl_pts': 0.0,
                    'state_vec': state_vec
                }

            trade_info = self.active_trades[t_int]
            direction = trade_info['type']
            duration_min = max(0.0, (now - trade_info['open_time']).total_seconds() / 60.0)

            # Futó P&L pontban
            if direction == 'BUY':
                pnl_pts = curr_price - t_price
            else:
                pnl_pts = t_price - curr_price

            if pnl_pts > trade_info['peak_pnl_pts']:
                trade_info['peak_pnl_pts'] = pnl_pts

            trade_summaries.append(
                f"Ticket #{t_int} {direction} @ {t_price:.2f} ({duration_min:.1f}m | {pnl_pts:+.2f} pt)"
            )

            # ── KÖZBESZÓLÁSOK VIZSGÁLATA ──

            # A) AZONNALI KISZÁLLÁS / VÉSZJELZÉS (Bailout)
            if direction == 'BUY' and (forecast <= -0.25 or sr_data.get('near_resistance', False)):
                interventions.append(
                    f"⚠️ AZONNAL LÉPJ KI (#{t_int} BUY): A neurális agy eladási nyomást lát (Forecast {forecast:+.2f})!"
                )
                is_emergency = True
            elif direction == 'SELL' and (forecast >= 0.25 or sr_data.get('near_support', False)):
                interventions.append(
                    f"⚠️ AZONNAL LÉPJ KI (#{t_int} SELL): A neurális agy vételi nyomást lát (Forecast {forecast:+.2f})!"
                )
                is_emergency = True

            # B) DINAMIKUS PROFITMENEDZSMENT (BE és Részleges TP)
            if pnl_pts >= atr * 1.0:
                interventions.append(
                    f"🎯 PROFIT VÉDELEM (#{t_int}): Nyereség: +{pnl_pts:.2f} pt (+1.0R). Húzd a Stopot azonnal nullába (Breakeven)!"
                )
            if pnl_pts >= atr * 2.0:
                interventions.append(
                    f"💰 RÉSZLEGES TP (#{t_int}): Nyereség: +{pnl_pts:.2f} pt (+2.0R). Javasolt 50% pozíciózárás!"
                )

            # C) HORIZONTÁLIS IDŐLIMIT (15 perc = scalper határ, 30 perc = veszély)
            if duration_min >= 12.0:
                is_emergency = True
                interventions.append(
                    f"🚨 IDŐLIMIT RIASZTÁS (#{t_int}): {duration_min:.1f} perce fut a trade! M1 scalpernél 15 perc a kemény határidő. ZÁRD BE!"
                )
            elif duration_min >= 8.0:
                interventions.append(
                    f"⏳ IDŐFIGYELMEZTETÉS (#{t_int}): {duration_min:.1f} perce nyitva. Kifulladás várható."
                )

        guardian_text = " | ".join(interventions) if interventions else "Pozíció menedzselve: Normál mikro-scalp mederben fut."
        if self.last_closed_trade_report:
            guardian_text += f"\n👉 {self.last_closed_trade_report}"

        return {
            'has_open_trade': True,
            'active_tickets_count': len(valid_tickets),
            'balance': balance,
            'equity': equity,
            'margin': margin,
            'free_margin': free_margin,
            'margin_level': margin_level,
            'pos_profit': pos_profit,
            'total_est_lots': total_est_lots,
            'recommended_lots': recommended_safe_lots,
            'intervention_needed': len(interventions) > 0,
            'is_emergency': is_emergency,
            'interventions': interventions,
            'trade_summaries': trade_summaries,
            'last_closed_report': self.last_closed_trade_report,
            'guardian_opinion': guardian_text
        }
