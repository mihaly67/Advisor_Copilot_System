#!/usr/bin/env python3
"""
Scalper Advisor Konfiguráció
===========================
Minden konstans, küszöbérték és elérési út egyetlen, típusos helyen.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict


@dataclass
class AdvisorConfig:
    """A Scalper Advisor futásidejű konfigurációja."""
    symbol: str = "XAUUSD"
    timeframe: str = "M1"
    
    # ── L0 Vétó küszöbök ──
    max_spread_pts: float = 0.60          # 0.60 pont (60 cent) felett azonnali spread-vétó
    session_open_buffer_min: int = 5      # Nyitás utáni 5 percben tilos belépni
    session_close_buffer_min: int = 5     # Zárás előtti 5 percben tilos belépni
    news_blackout_pre_min: int = 15       # Deadly hír előtti 15 perc tiltás
    news_blackout_post_min: int = 15      # Deadly hír utáni 15 perc tiltás
    
    # ── L1 Kauzális S/R és Zigzag paraméterek ──
    sr_lookback_m1: int = 15              # Mikro S/R: utolsó 15 darab M1 bar
    sr_lookback_m15: int = 75             # Makro S/R: utolsó 75 darab M1 bar (5x 15m)
    zigzag_threshold_pct: float = 0.0015  # 0.15% visszafordulási küszöb
    sr_proximity_buffer_atr: float = 0.30 # Ha az ár 0.30 ATR-nél közelebb van a szinthez: belépési tiltás
    
    # ── L1.5 HMM Rezsim paraméterek ──
    hmm_model_path: Path = Path("/data/LGBM_copilot/models/hmm/XAUUSD_hmm_v1.pkl")
    hmm_window: int = 50                  # 50 bar rolling ablak log-likelihoodhoz
    hmm_ll_threshold: float = -448.20     # Anomália küszöbérték (OOS validált)
    
    # ── L2 Multi-Horizon paraméterek ──
    horizons_bars: Dict[str, int] = field(default_factory=lambda: {
        "5m": 5,
        "10m": 10,
        "15m": 15
    })
    hard_time_limit_bars: int = 15        # 15 bar = 15 perc KEMÉNY időstop
    median_hold_refuse_threshold: int = 12# Ha a becsült medián futási idő > 12m: elutasítás ("NEM SCALP")
    
    # ── L4 Döntési és vélemény küszöbök ──
    strong_prob_threshold: float = 0.65   # P >= 0.65 -> ERŐS vélemény
    moderate_prob_threshold: float = 0.55 # P >= 0.55 -> MÉRSÉKELT vélemény
    max_chop_threshold: float = 0.35      # P_chop > 0.35 esetén várakozás/zaj
    
    # ── Külső utak ──
    economic_calendar_db: Path = Path("/opt/scalper-economic-calendar")
    knowledge_graph_db: Path = Path("/data/mcp_server/data/knowledge_graph.db")
    cortex_db_path: Path = Path("/data/mcp_server/data/cortexdb_shared.db")

    def __post_init__(self):
        sym = self.symbol.upper()
        if sym == "BTCUSD":
            self.hmm_model_path = Path("/data/LGBM_copilot/models/hmm/BTCUSD_hmm_v1.pkl")
            self.hmm_ll_threshold = -282.0 # 5m BTCUSD HMM threshold
            self.max_spread_pts = 15.0 # BTCUSD spread toleranciája (~$5-$12)
            self.zigzag_threshold_pct = 0.0030 # 0.30% BTCUSD-re
        elif any(k in sym for k in ["US500", "SP500", "SPX"]):
            self.hmm_model_path = Path("/data/LGBM_copilot/models/hmm/US500_hmm_v1.pkl")
            if not self.hmm_model_path.exists():
                self.hmm_model_path = Path("/data/LGBM_copilot/models/US500_hmm_v1.pkl")
            self.hmm_ll_threshold = -293.27
            self.max_spread_pts = 1.00 # US500 spread ~0.50 pt
            self.zigzag_threshold_pct = 0.0020
        elif "EUR" in sym:
            self.hmm_model_path = Path("/data/LGBM_copilot/models/hmm/EURUSD_hmm_v1.pkl")
            if not self.hmm_model_path.exists():
                self.hmm_model_path = Path("/data/LGBM_copilot/models/EURUSD_hmm_v1.pkl")
            self.hmm_ll_threshold = -289.78
            self.max_spread_pts = 0.00030 # EURUSD spread ~0.00010
            self.zigzag_threshold_pct = 0.0010
        else:
            self.hmm_model_path = Path("/data/LGBM_copilot/models/hmm/XAUUSD_hmm_v1.pkl")
            if not self.hmm_model_path.exists():
                self.hmm_model_path = Path("/data/LGBM_copilot/models/XAUUSD_hmm_v1.pkl")
            self.hmm_ll_threshold = -448.20


