#!/usr/bin/env python3
"""
L4 Gépi Vélemény és Ajánlás Szintetizáló
========================================
Tömör, közvetlen, emberi nyelven érthető magyar nyelvű tanácsadó vélemény generálása.
Szintetizálja a Vétókat, az S/R szinteket, a HMM rezsimet, a Multi-Horizon valószínűségeket,
az RL Döntési Agyat és a Pozíció Őr valós idejű közbeszólásait.
"""

from typing import Dict, Any, List, Optional
from advisor.config import AdvisorConfig


class OpinionSynthesizer:
    """Valószínűségek és piaci állapotok összesítése akcióképes gépi véleménnyé."""

    def __init__(self, config: AdvisorConfig):
        self.config = config

    def synthesize(
        self,
        is_vetoed: bool,
        veto_reasons: List[str],
        horizons: Dict[str, Dict[str, Any]],
        sr_data: Dict[str, Any],
        hmm_data: Dict[str, Any],
        rl_brain_data: Optional[Dict[str, Any]] = None,
        guardian_data: Optional[Dict[str, Any]] = None,
        tra_tcn_data: Optional[Dict[str, Any]] = None
    ) -> str:
        """Komplex tanácsadói vélemény és közbeszólás szintetizálása."""
        parts: List[str] = []

        # ── 0. KÖZBESZÓLÁS / POZÍCIÓ ŐR RIASZTÁSA (Legmagasabb prioritás!) ──
        if guardian_data and guardian_data.get('intervention_needed', False):
            interventions = guardian_data.get('interventions', [])
            if interventions:
                interv_str = " | ".join(interventions)
                if guardian_data.get('is_emergency', False):
                    parts.append(f"🚨 KÖZBESZÓLÁS (VÉSZHELYZET): {interv_str}")
                else:
                    parts.append(f"⚠️ TANÁCSADÓI KÖZBESZÓLÁS: {interv_str}")

        # ── 1. VÉTÓ RÉTEG ──
        if is_vetoed:
            reasons_str = "; ".join(veto_reasons)
            parts.append(f"⛔ VÉTÓ AKTÍV ({reasons_str}) -> Új pozíció nyitása szigorúan tilos!")
            return "\n".join(parts)

        # ── 1.5. HIERARCHIKUS MTF TRA-TCN KONSZENZUS (5 Idősík) ──
        if tra_tcn_data and (tra_tcn_data.get('status') == 'OK' or tra_tcn_data.get('is_ready', False)):
            consensus = tra_tcn_data.get('consensus', 'NEUTRAL')
            agree = tra_tcn_data.get('agreement', '')
            if 'LONG' in consensus:
                parts.append(f"⚡ TRA-TCN 5-SZINTŰ ENSEMBLE: <b>{agree}</b> ({consensus}). Vételi lendület aktív.")
            elif 'SHORT' in consensus:
                parts.append(f"⚡ TRA-TCN 5-SZINTŰ ENSEMBLE: <b>{agree}</b> ({consensus}). Eladási nyomás aktív.")
            else:
                parts.append(f"⚡ TRA-TCN ENSEMBLE: <b>{agree}</b>. Nincs egyértelmű többségi irány (Hold / Chop).")

        # ── 2. ROBOT DÖNTÉSI AGY (RL BRAIN) ──
        if rl_brain_data:
            action = rl_brain_data.get('action', 'HOLD')
            forecast = rl_brain_data.get('forecast', 0.0)
            conf = rl_brain_data.get('confidence_pct', 0)
            edge = rl_brain_data.get('edge_advantage_pts', 0.0)
            rec_lots = guardian_data.get('recommended_lots', 0.10) if guardian_data else 0.10

            if action in ('STRONG_BUY', 'BUY'):
                parts.append(
                    f"🤖 ROBOT SZÁNDÉK: {action} (Magabiztosság: {conf}%, Forecast: {forecast:+.2f}). "
                    f"Várható spread feletti él: +{edge:.2f} pt. Biztonságos méret: {rec_lots:.2f} lot."
                )
            elif action in ('STRONG_SELL', 'SELL'):
                parts.append(
                    f"🤖 ROBOT SZÁNDÉK: {action} (Magabiztosság: {conf}%, Forecast: {forecast:+.2f}). "
                    f"Várható spread feletti él: +{edge:.2f} pt. Biztonságos méret: {rec_lots:.2f} lot."
                )
            else:
                parts.append(f"🤖 ROBOT SZÁNDÉK: TARTÓZKODÁS (HOLD). A gép szerint a piac zajos, az él túl csekély.")

        # ── 3. TÁMASZ / ELLENÁLLÁS KÖZELSÉG ──
        dist_res = sr_data.get('dist_to_res_atr', 1.0)
        dist_sup = sr_data.get('dist_to_sup_atr', 1.0)
        if sr_data.get('near_res_warning', False):
            parts.append(f"⚠️ KULCSSZINT: M15 Ellenállás fal közvetlen közelben (+{dist_res:.1f} ATR). Long vétel elutasítva!")
        elif sr_data.get('near_sup_warning', False):
            parts.append(f"⚠️ KULCSSZINT: M15 Támasz fal közvetlen közelben (-{dist_sup:.1f} ATR). Short eladás elutasítva!")

        # ── 4. TÖBB-HORIZONTÚ ASZIMMETRIA ──
        h5 = horizons.get('5m', {})
        h10 = horizons.get('10m', {})
        p_l5, p_s5, p_c5 = h5.get('p_long', 0.33), h5.get('p_short', 0.33), h5.get('p_chop', 0.34)
        p_l10 = h10.get('p_long', 0.33)
        p_s10 = h10.get('p_short', 0.33)
        regime = hmm_data.get('regime', 'neutral')

        if p_l5 >= self.config.strong_prob_threshold and p_c5 <= self.config.max_chop_threshold:
            parts.append(
                f"📈 5M MIKRO-LONG: Erős aszimmetria ({int(p_l5*100)}% Long, {int(p_l10*100)}% 10m). "
                f"Piaci rezsim: {regime}. Várható lefutás: 4-7 perc. Szigorú 15m kemény időléc aktív!"
            )
        elif p_s5 >= self.config.strong_prob_threshold and p_c5 <= self.config.max_chop_threshold:
            parts.append(
                f"📉 5M MIKRO-SHORT: Erős aszimmetria ({int(p_s5*100)}% Short, {int(p_s10*100)}% 10m). "
                f"Piaci rezsim: {regime}. Várható lefutás: 4-7 perc. Szigorú 15m kemény időléc aktív!"
            )
        elif p_c5 > self.config.max_chop_threshold:
            parts.append(f"⚖️ CHOP DOMINANCIA: A piac oldalaz/zajos ({int(p_c5*100)}% Chop). Scalp pozíció nem javasolt.")

        return "\n".join(parts)
