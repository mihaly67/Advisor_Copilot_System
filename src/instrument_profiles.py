#!/usr/bin/env python3
"""
instrument_profiles.py
======================
Egységes instrumentum-profil nyilvántartás a Scalper Advisor, Scalper Station Pro
és az indító scriptek számára (BTCUSD + XAUUSD/Arany + 2 major Forex + 2 major Index).
"""
from typing import Any, Dict, Tuple


_ALIAS_MAP: Dict[str, str] = {
    "BTCUSD": "BTCUSD",
    "BTCUSD.A": "BTCUSD",
    "BTCUSD-Z": "BTCUSD",
    "BTC": "BTCUSD",
    "BITCOIN": "BTCUSD",
    "XAUUSD": "XAUUSD",
    "XAUUSD-Z": "XAUUSD",
    "XAUUSDM": "XAUUSD",
    "XAUUSD.PRO": "XAUUSD",
    "GOLD": "XAUUSD",
    "GOLD-Z": "XAUUSD",
    "ARANY": "XAUUSD",
    "EURUSD": "EURUSD",
    "EURUSD-Z": "EURUSD",
    "EURUSD.A": "EURUSD",
    "GBPUSD": "GBPUSD",
    "GBPUSD-Z": "GBPUSD",
    "GBPUSD.A": "GBPUSD",
    "US500": "US500",
    "[SP500]-Z": "US500",
    "SP500": "US500",
    "SPX500": "US500",
    "US500.CASH": "US500",
    "US100": "US100",
    "USTEC": "US100",
    "USTEC.CASH": "US100",
    "NAS100": "US100",
    "NDX100": "US100",
    "[NQ100]-Z": "US100",
    "NQ100": "US100",
}


PROFILES: Dict[str, Dict[str, Any]] = {
    "BTCUSD": {
        "symbol": "BTCUSD",
        "asset_class": "crypto",
        "short_label": "BTC",
        "btn_label": "₿ BITCOIN (BTCUSD)",
        "advisor_title": "BTCUSD Parancsnok & Szárnysegéd Radar (HMM + TRA-TCN + 30d Mély-L2)",
        "col1_header": "🔮 <b>HMM MAKRO REZSIM & SOKK — BITCOIN (Makro!)</b>",
        "col2_header": "⚡ <b>TRA-TCN MTF — BTC (Gyertya, L1: 32% súly)</b>",
        "col2_synergy_title": "💎 <b>5M + 3M BTC SZINERGIA DETEKTOR:</b>",
        "col3_tab_title": "🎖️ BTC Parancsnok & Mély-L2 + Meta MTF",
        "col3_header": "🎖️ <b>BTC PARANCSNOK (62d Fa) + 30d MÉLY-L2 RADAR</b>",
        "col3_sub_header": "📐 <b>Kompakt Meta MTF SMC Kontraszt (1m–15m):</b>",
        "advisor_service_sub": "BTC Parancsnok + 30d Mély-L2 + TRA-TCN + HMM",
        "copilot_service_name": "🌲⚔️ BTC Parancsnok (62d Fa + 30d Mély-L2)",
        "copilot_service_sub": "62d Fa-LGBM + 30d TCN + MCTS • Bróker-SL + $3/$8/$18",
        "has_deep_l2_commander": True,
        "has_sigint_daemon": True,
        "has_tcn30": True,
        "ic_symbol": "BTCUSD",
        "adm_symbol": "BTCUSD",
        "btn_colors": ("#f39c12", "#b9770e", "#f39c12"),
        "tcn_perf_note": "BTCUSD Optuna TRA-TCN (1m PF:1.10 | 3m PF:1.17 | 5m PF:1.18 • 32% L1 súly) + 30d Mély-L2 TCN",
        "tcn_oos_bullets": [
            ("5M Trend", "#48bb78", "Profit Factor: <b>1.18x</b> (Winrate: 54.6%, Nettó: +76.2 ATR, VAL AUC: 0.577). <i>Fő iránytartó!</i>"),
            ("3M Swing", "#00E5FF", "Profit Factor: <b>1.17x</b> (Winrate: 51.8%, Nettó: +10.6 ATR, VAL AUC: 0.577). <i>Megbízható kísérő.</i>"),
            ("1M & 2M Scalp", "#90a4ae", "1M PF: <b>1.10x</b> (Winrate: 53.7%, AUC: 0.575), 2M PF: <b>1.04x</b>. Csak 30d Mély-L2 megerősítéssel!"),
            ("30-dim Mély-L2 TCN", "#FFD600", "Vak OOS AUC (180s): <b>0.576–0.598</b>, End-to-End A/B: <b>+$5.14</b> vs -$4.02 (Win: <b>67.2%</b>)."),
        ],
    },
    "XAUUSD": {
        "symbol": "XAUUSD",
        "asset_class": "metal",
        "short_label": "ARANY",
        "btn_label": "🥇 ARANY (XAUUSD)",
        "advisor_title": "XAUUSD / ARANY (GOLD) Advisor — HMM + TRA-TCN + Meta MTF",
        "col1_header": "🔮 <b>HMM MAKRO REZSIM & SOKK — ARANY (XAUUSD / GOLD)</b>",
        "col2_header": "⚡ <b>TRA-TCN MTF — ARANY (5 IDŐSÍK + KONFL.)</b>",
        "col2_synergy_title": "💎 <b>5M + 3M ARANY SZINERGIA DETEKTOR:</b>",
        "col3_tab_title": "⚡ Meta MTF & Arany Elemző",
        "col3_header": "⚡ <b>META-NN+HMM MTF — ARANY (XAUUSD / GOLD)</b>",
        "col3_sub_header": "📐 <b>XAUUSD / GOLD MTF SMC Elemzés:</b>",
        "advisor_service_sub": "HMM + TRA-TCN + Meta MTF (Arany / GOLD)",
        "copilot_service_name": "⚔️ XAU Tactical Duelist & Copilot",
        "copilot_service_sub": "PPO + PUCT-MCTS + Twin PPO • Arany / XAUUSD (PyQt6)",
        "has_deep_l2_commander": False,
        "has_sigint_daemon": False,
        "has_tcn30": False,
        "ic_symbol": "XAUUSD",
        "adm_symbol": "XAUUSD-Z",
        "btn_colors": ("#d4af37", "#997d26", "#ffd700"),
        "tcn_perf_note": "XAUUSD/GOLD 14 RAG Feature (FVG, GK, Mom) • OOS 5M PF: 1.51x",
        "tcn_oos_bullets": [
            ("5M Trend", "#48bb78", "Profit Factor: <b>1.51x</b> 🏆 (Winrate: 42.9%, Nettó: +20.6 ATR). <i>Az Arany fő pillére.</i>"),
            ("3M Swing", "#00E5FF", "Profit Factor: <b>1.12x</b> ⭐ (Winrate: 39.3%, Nettó: +21.8 ATR). <i>Stabil kísérő horizont.</i>"),
            ("1M & 2M Scalp", "#90a4ae", "Profit Factor: <b>0.94x</b>. Önállóan a spread miatt zajos — csak 5M szinergiával!"),
            ("10M / 15M Macro", "#90a4ae", "Makró horgony: az intézményi iránytartást és H1 likviditási célt rögzíti."),
        ],
    },
    "EURUSD": {
        "symbol": "EURUSD",
        "asset_class": "forex",
        "short_label": "EUR/USD",
        "btn_label": "💶 EUR/USD (EURUSD)",
        "advisor_title": "EUR/USD Major Forex Advisor — HMM + TRA-TCN + Meta MTF",
        "col1_header": "🔮 <b>HMM MAKRO REZSIM & SOKK — EUR/USD (Major Forex)</b>",
        "col2_header": "⚡ <b>TRA-TCN MTF — EUR/USD (London/NY Ülés)</b>",
        "col2_synergy_title": "💎 <b>5M + 3M FOREX SZINERGIA DETEKTOR:</b>",
        "col3_tab_title": "💶 Meta MTF & EUR/USD Elemző",
        "col3_header": "💶 <b>META-NN+HMM MTF — EUR/USD (Major Forex)</b>",
        "col3_sub_header": "📐 <b>EUR/USD Forex MTF SMC & Killzone Kontraszt:</b>",
        "advisor_service_sub": "HMM + TRA-TCN + Meta MTF (Major Forex EUR/USD)",
        "copilot_service_name": "💶 EUR/USD Forex Copilot (PPO + Meta MTF)",
        "copilot_service_sub": "London/NY Killzone & SMC Likviditás (PyQt6)",
        "has_deep_l2_commander": False,
        "has_sigint_daemon": False,
        "has_tcn30": False,
        "ic_symbol": "EURUSD",
        "adm_symbol": "EURUSD-Z",
        "btn_colors": ("#8e44ad", "#5b2c6f", "#9b59b6"),
        "tcn_perf_note": "EUR/USD Major Forex • TRA-TCN + MTF SMC (Killzone fókusz)",
        "tcn_oos_bullets": [
            ("5M Trend", "#48bb78", "Fő irányadó ablak London és New York nyitásban (session likviditás)."),
            ("3M Swing", "#00E5FF", "Visszatesztelés és FVG-töltés pontos időzítése az 5M irányába."),
            ("1M & 2M Scalp", "#90a4ae", "Szűk spread mellett mikroszerkezet-törés figyelése, ázsiai sávban óvatosan."),
            ("15M Macro", "#90a4ae", "Napi PDH/PDL és munkamenet-csúcsok (Asian/London High-Low) rögzítése."),
        ],
    },
    "GBPUSD": {
        "symbol": "GBPUSD",
        "asset_class": "forex",
        "short_label": "GBP/USD",
        "btn_label": "💷 GBP/USD (GBPUSD)",
        "advisor_title": "GBP/USD Cable Forex Advisor — HMM + TRA-TCN + Meta MTF",
        "col1_header": "🔮 <b>HMM MAKRO REZSIM & SOKK — GBP/USD (Cable Forex)</b>",
        "col2_header": "⚡ <b>TRA-TCN MTF — GBP/USD (London/NY Ülés)</b>",
        "col2_synergy_title": "💎 <b>5M + 3M CABLE SZINERGIA DETEKTOR:</b>",
        "col3_tab_title": "💷 Meta MTF & GBP/USD Elemző",
        "col3_header": "💷 <b>META-NN+HMM MTF — GBP/USD (Cable Forex)</b>",
        "col3_sub_header": "📐 <b>GBP/USD Forex MTF SMC & Sweep Kontraszt:</b>",
        "advisor_service_sub": "HMM + TRA-TCN + Meta MTF (Major Forex GBP/USD)",
        "copilot_service_name": "💷 GBP/USD Cable Copilot (PPO + Meta MTF)",
        "copilot_service_sub": "London Open Sweep & Trend Copilot (PyQt6)",
        "has_deep_l2_commander": False,
        "has_sigint_daemon": False,
        "has_tcn30": False,
        "ic_symbol": "GBPUSD",
        "adm_symbol": "GBPUSD-Z",
        "btn_colors": ("#16a085", "#0e6251", "#1abc9c"),
        "tcn_perf_note": "GBP/USD Cable Forex • Magasabb ATR & London Sweep fókusz",
        "tcn_oos_bullets": [
            ("5M Trend", "#48bb78", "Nagyobb kilengések miatt az 5M szerkezet adja a stabil irányt."),
            ("3M Swing", "#00E5FF", "London/NY sweep utáni BOS + visszahúzás belépők."),
            ("1M & 2M Scalp", "#90a4ae", "Erősebb tüskék jellemzik: magas zajszintnél ne üldözd az 1M-et!"),
            ("15M Macro", "#90a4ae", "Munkamenet-határok és H1 likviditás-horgonyok követése."),
        ],
    },
    "US500": {
        "symbol": "US500",
        "asset_class": "index",
        "short_label": "S&P 500",
        "btn_label": "📈 S&P 500 (US500)",
        "advisor_title": "US500 / S&P 500 Index Advisor — HMM + TRA-TCN + Meta MTF",
        "col1_header": "🔮 <b>HMM MAKRO REZSIM & SOKK — S&P 500 (US500)</b>",
        "col2_header": "⚡ <b>TRA-TCN MTF — S&P 500 (NY Részvényindex)</b>",
        "col2_synergy_title": "💎 <b>5M + 3M S&P 500 SZINERGIA DETEKTOR:</b>",
        "col3_tab_title": "📈 Meta MTF & US500 Elemző",
        "col3_header": "📈 <b>META-NN+HMM MTF — S&P 500 (US500)</b>",
        "col3_sub_header": "📐 <b>US500 / S&P 500 Index MTF SMC Kontraszt:</b>",
        "advisor_service_sub": "HMM + TRA-TCN + Meta MTF (Index US500 / SP500)",
        "copilot_service_name": "📈 US500 Index Copilot (PPO + Meta MTF)",
        "copilot_service_sub": "NY Cash Open 15:30–22:00 Index Üzemmód (PyQt6)",
        "has_deep_l2_commander": False,
        "has_sigint_daemon": False,
        "has_tcn30": False,
        "ic_symbol": "US500",
        "adm_symbol": "[SP500]-Z",
        "btn_colors": ("#2980b9", "#1a5276", "#3498db"),
        "tcn_perf_note": "US500 / S&P 500 Index • NY Cash Nyitás & Trend-lovaglás",
        "tcn_oos_bullets": [
            ("5M Trend", "#48bb78", "Részvényindexen a tiszta 5M momentum-hullámok a legkevésbé zajosak."),
            ("3M Swing", "#00E5FF", "15:30 CET amerikai nyitás utáni VWAP/FVG korrekciók időzítése."),
            ("1M & 2M Scalp", "#90a4ae", "Csak tiszta 5M irány mellett: az index nyitási rángásoknál szűrj P_neutral-lal!"),
            ("15M Macro", "#90a4ae", "Napi nyitási sáv (Opening Range) és H1 intézményi szintek."),
        ],
    },
    "US100": {
        "symbol": "US100",
        "asset_class": "index",
        "short_label": "US100",
        "btn_label": "🚀 NASDAQ 100 (US100)",
        "advisor_title": "US100 / NASDAQ 100 (USTEC) Index Advisor — HMM + TRA-TCN + Meta MTF",
        "col1_header": "🔮 <b>HMM MAKRO REZSIM & SOKK — NASDAQ 100 (US100)</b>",
        "col2_header": "⚡ <b>TRA-TCN MTF — NASDAQ 100 (USTEC / NQ100)</b>",
        "col2_synergy_title": "💎 <b>5M + 3M NASDAQ 100 SZINERGIA DETEKTOR:</b>",
        "col3_tab_title": "🚀 Meta MTF & US100 Elemző",
        "col3_header": "🚀 <b>META-NN+HMM MTF — NASDAQ 100 (US100 / USTEC)</b>",
        "col3_sub_header": "📐 <b>NASDAQ 100 / USTEC Index MTF SMC Kontraszt:</b>",
        "advisor_service_sub": "HMM + TRA-TCN + Meta MTF (Index US100 / USTEC)",
        "copilot_service_name": "🚀 US100 NASDAQ Copilot (PPO + Meta MTF)",
        "copilot_service_sub": "USTEC / NQ100 Magas Béta Index Üzemmód (PyQt6)",
        "has_deep_l2_commander": False,
        "has_sigint_daemon": False,
        "has_tcn30": False,
        "ic_symbol": "USTEC",
        "adm_symbol": "[NQ100]-Z",
        "btn_colors": ("#c0392b", "#78281f", "#e74c3c"),
        "tcn_perf_note": "US100 / NASDAQ 100 (USTEC) • Magas Béta NY Open fókusz",
        "tcn_oos_bullets": [
            ("5M Trend", "#48bb78", "Magas bétájú index: az 5M irány megerősítése kritikus a gyors stop-huntok ellen."),
            ("3M Swing", "#00E5FF", "Gyors impulzus-folytatás és visszatesztelt FVG belépők."),
            ("1M & 2M Scalp", "#90a4ae", "NY nyitás első 15 percében extrém kilengés — csak csapda- és zajszűréssel."),
            ("15M Macro", "#90a4ae", "Előző napi csúcs/mélypont és fő H1 likviditási zónák."),
        ],
    },
}


def normalize_symbol(raw: str) -> str:
    """Egységesíti a bróker- és becenév-változatokat a 6 kanonikus szimbólum egyikére."""
    s = str(raw or "XAUUSD").strip().upper()
    if s in _ALIAS_MAP:
        return _ALIAS_MAP[s]
    if "BTC" in s or "BITCOIN" in s:
        return "BTCUSD"
    if "XAU" in s or "GOLD" in s:
        return "XAUUSD"
    if "EUR" in s and "USD" in s:
        return "EURUSD"
    if "GBP" in s and "USD" in s:
        return "GBPUSD"
    if any(k in s for k in ("US100", "USTEC", "NAS100", "NDX100", "NQ100")):
        return "US100"
    if any(k in s for k in ("US500", "SP500", "SPX500")):
        return "US500"
    return "XAUUSD"


def get_instrument_profile(raw: str) -> Dict[str, Any]:
    """Visszaadja az instrumentum teljes megjelenítési és modul-konfigurációs profilját."""
    canon = normalize_symbol(raw)
    return dict(PROFILES.get(canon, PROFILES["XAUUSD"]))


def build_tcn_guide_html(profile: Dict[str, Any]) -> str:
    """Instrumentum-specifikus TRA-TCN & Mély-L2 útmutató HTML."""
    sym = profile.get("symbol", "XAUUSD")
    short_lbl = profile.get("short_label", sym)
    bullets_html = "".join(
        f"<li><b style='color:{col};'>{ttl}:</b> {desc}</li>"
        for ttl, col, desc in profile.get("tcn_oos_bullets", [])
    )
    deep_block = (
        """
        <h3 style="color: #FFD600; margin-bottom: 4px; font-size: 13px;">2. BTC Parancsnok Szinergia: Gyertya (TRA-TCN) + 30d Mély-L2</h3>
        <p style="margin-top: 2px; margin-bottom: 8px; font-size: 12px;">
            • A <b>TRA-TCN (1m–10m gyertyák)</b> <b>32% súllyal</b> táplálja a BTC Parancsnok L1 vektorát.<br>
            • A <b>3. oszlop</b> ezzel párhuzamosan mutatja a <b>62-dim Fa-LGBM Playbookot</b>, a <b>30-dim Mély-L2 Pure-TCN</b> 3p/5p valószínűségét és az intézményi orderbook csapda-radart (<i>OBI 0–25 vs 150–500, Spoof, Abszorpció</i>).<br>
            • <b>Legtöbb él:</b> amikor a TRA-TCN (gyertya) és a 30-dim Mély-L2 TCN (orderbook) <u>azonos irányba</u> mutat és nincs Spoof/Csapda veto!
        </p>
        """
        if profile.get("has_deep_l2_commander")
        else f"""
        <h3 style="color: #00E5FF; margin-bottom: 4px; font-size: 13px;">2. {short_lbl} Szinergia Szabály (5M + 3M)</h3>
        <p style="margin-top: 2px; margin-bottom: 8px; font-size: 12px;">
            • A legerősebb él akkor jön létre, amikor az <b>5M Trend és a 3M Swing</b> egy irányba mutat, és P<sub>neutral</sub> &lt; 45%.<br>
            • Az 1M/2M feladata a pullback beszálló finomhangolása, nem pedig a makro trenddel szembeni kapkodás.
        </p>
        """
    )
    return f"""
    <div style="font-family: 'Segoe UI', -apple-system, sans-serif; color: #d1d4dc; line-height: 1.45; padding: 4px;">
        <h2 style="color: #00E5FF; margin-top: 0; margin-bottom: 6px;">⚡ TRA-TCN MTF Rendszer — {sym} ({short_lbl})</h2>
        <p style="color: #90a4ae; font-size: 12px; margin-bottom: 8px;">
            Temporal Routing Adaptor + Dilatált Kauzális TCN hálózatok 5 idősíkon (1m, 2m, 3m, 5m, 10m), GPU/CPU inferenciával.
        </p>
        <h3 style="color: #48bb78; margin-bottom: 4px; font-size: 13px;">1. Valós Jellemzők & Horizontok ({sym})</h3>
        <ul style="margin-top: 2px; margin-bottom: 8px; padding-left: 18px; font-size: 12px;">
            {bullets_html}
        </ul>
        {deep_block}
        <h3 style="color: #ffb74d; margin-bottom: 4px; font-size: 13px;">3. HMM vs TRA-TCN Kontraszt Értelmezése</h3>
        <p style="margin-top: 2px; margin-bottom: 4px; font-size: 12px;">
            • A <b>HMM (1. oszlop)</b> tehetetlen <u>makro rezsim</u> (5m/10m/15m Markov előrevetítés). Ha a HMM <b>BEAR</b>, de a TRA-TCN <b>LONG</b>, az tipikusan <b>medve trenden belüli visszahúzás (Pullback)</b> — nem rendszerhiba, hanem figyelmeztetés rövid célárra!
        </p>
    </div>
    """


def format_hmm_micro_contrast(hmm_regime: str, tcn_dir: str, meta_dir: str) -> Tuple[str, str]:
    """
    Egyértelmű emberi felirat arról, hogyan viszonyul a lassú HMM makro rezsim
    a gyors TRA-TCN és Meta/Orderbook mikro-hullámokhoz.
    """
    reg_u = str(hmm_regime or "").upper()
    t_u = str(tcn_dir or "HOLD").upper()
    m_u = str(meta_dir or "HOLD").upper()

    hmm_sign = 1 if "BULL" in reg_u else (-1 if "BEAR" in reg_u else 0)
    micro_sign = 1 if ("LONG" in t_u or (t_u == "HOLD" and "LONG" in m_u)) else (
        -1 if ("SHORT" in t_u or (t_u == "HOLD" and "SHORT" in m_u)) else 0
    )

    if hmm_sign == 0 and micro_sign == 0:
        return "⚪ Makro: Semleges / Oldalazás — Mikro: Kivárás (Chop)", "#94a3b8"
    if hmm_sign == 0 and micro_sign > 0:
        return "🟢 Makro: Oldalazás — Mikro: Bika kitörési kísérlet (LONG)", "#86efac"
    if hmm_sign == 0 and micro_sign < 0:
        return "🔴 Makro: Oldalazás — Mikro: Medve letörési kísérlet (SHORT)", "#fca5a5"
    if hmm_sign > 0 and micro_sign > 0:
        return "✅ Makro + Mikro EGYIRÁNYÚ: Bika Trend-Lovaglás (LONG)", "#00E676"
    if hmm_sign < 0 and micro_sign < 0:
        return "✅ Makro + Mikro EGYIRÁNYÚ: Medve Trend-Lovaglás (SHORT)", "#ff6b6b"
    if hmm_sign < 0 and micro_sign > 0:
        return "⚡ Kontraszt: Medve rezsimben Bika visszahúzás (Pullback LONG!)", "#facc15"
    if hmm_sign > 0 and micro_sign < 0:
        return "⚡ Kontraszt: Bika rezsimben Medve korrekció (Pullback SHORT!)", "#facc15"
    if hmm_sign > 0:
        return "🧭 Makro: Bika rezsim aktív — Mikro kivár", "#38bdf8"
    return "🧭 Makro: Medve rezsim aktív — Mikro kivár", "#38bdf8"
