"""
Polars SMC Predictive Engine — Adapter a xaubot-ai/src/smc_polars.py (LuxAlgo/Polars)
és kinematikus trend-előrejelzés köré, minden instrumentumra (XAUUSD, EURUSD, US500, BTCUSD).
"""
import os
import sys
import types
import logging
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd

try:
    import polars as pl
    _HAS_POLARS = True
except ImportError:
    pl = None
    _HAS_POLARS = False

# loguru shim, ha nincs telepítve a környezetben
if "loguru" not in sys.modules:
    _loguru_shim = types.ModuleType("loguru")
    _loguru_shim.logger = logging.getLogger("smc_polars")
    sys.modules["loguru"] = _loguru_shim

_XAUBOT_SRC = "/data/tech_chart_elemzo/xaubot-ai/src"
if os.path.isdir(_XAUBOT_SRC) and _XAUBOT_SRC not in sys.path:
    sys.path.insert(0, _XAUBOT_SRC)

try:
    from smc_polars import SMCAnalyzer, calculate_smc_summary
    _HAS_SMC_POLARS = _HAS_POLARS
except Exception:
    SMCAnalyzer = None
    calculate_smc_summary = None
    _HAS_SMC_POLARS = False


def run_polars_prediction(df: pd.DataFrame, swing_length: int = 3) -> Dict[str, Any]:
    """
    Futtatja a Polars-alapú SMC prediktív elemzést egy Pandas OHLCV DataFrame-en.
    Visszaadja a struktúrát, a konfidencia %-ot, és az aktív (vagy becsült) Entry / SL / TP szinteket.
    """
    if not _HAS_SMC_POLARS or df is None or len(df) < 15:
        return {}

    try:
        work = df.iloc[-min(len(df), 200):].copy().reset_index(drop=True)
        for col in ("open", "high", "low", "close"):
            work[col] = work[col].astype(float)
        if "volume" not in work.columns:
            work["volume"] = 100.0
        else:
            work["volume"] = work["volume"].astype(float).fillna(100.0)
        if "time" not in work.columns:
            work["time"] = pd.date_range("2026-01-01", periods=len(work), freq="1min")

        curr_p = float(work["close"].iloc[-1])
        tr = np.maximum(
            work["high"] - work["low"],
            np.maximum(
                (work["high"] - work["close"].shift(1).fillna(curr_p)).abs(),
                (work["low"] - work["close"].shift(1).fillna(curr_p)).abs(),
            ),
        )
        med_atr = float(tr.rolling(14, min_periods=1).mean().iloc[-1])
        med_atr = max(med_atr, curr_p * 0.0001, 1e-5)

        # Instrumentum-arányos FVG küszöb (XAU/BTC/US500/EURUSD egyaránt működik)
        fvg_gap = max(med_atr * 0.15, curr_p * 0.00002)
        eff_swing = max(2, min(swing_length, max(2, len(work) // 12)))

        pl_df = pl.from_pandas(work[["time", "open", "high", "low", "close", "volume"]])
        analyzer = SMCAnalyzer(swing_length=eff_swing, fvg_min_gap_pips=fvg_gap, ob_lookback=10)
        res_df = analyzer.calculate_all(pl_df)
        summary = calculate_smc_summary(res_df)
        sig = analyzer.generate_signal(res_df)

        struct = summary.get("current_structure", "NEUTRAL")
        bull_score = int(summary.get("bullish_bos", 0)) + int(summary.get("bullish_choch", 0)) + int(summary.get("bullish_fvg", 0)) + int(summary.get("bullish_ob", 0))
        bear_score = int(summary.get("bearish_bos", 0)) + int(summary.get("bearish_choch", 0)) + int(summary.get("bearish_fvg", 0)) + int(summary.get("bearish_ob", 0))

        # Kinematikus ár-sebesség (utolsó 5 gyertya átlagos elmozdulás / gyertya)
        closes = work["close"].values
        vel = float(np.mean(np.diff(closes[-min(6, len(closes)):]))) if len(closes) >= 2 else 0.0

        if sig is not None:
            sl_dist = abs(sig.entry_price - sig.stop_loss)
            # Ha az smc_polars.py belső 12.0 ATR fallback-je irreális az adott instrumentumhoz (pl. EURUSD),
            # skálázzuk át a valós med_atr-re 1:1.5 R:R aránnyal.
            if sl_dist > med_atr * 6.0 or sl_dist <= 0:
                sl_d = 1.5 * med_atr
                tp_d = 2.25 * med_atr
                if sig.signal_type == "BUY":
                    sl_px, tp_px = curr_p - sl_d, curr_p + tp_d
                else:
                    sl_px, tp_px = curr_p + sl_d, curr_p - tp_d
            else:
                sl_px, tp_px = float(sig.stop_loss), float(sig.take_profit)

            return {
                "signal": sig.signal_type,
                "structure": struct,
                "confidence": round(float(sig.confidence) * 100.0, 1),
                "entry": float(sig.entry_price),
                "sl": sl_px,
                "tp": tp_px,
                "rr": round(abs(tp_px - curr_p) / max(abs(curr_p - sl_px), 1e-6), 2),
                "reason": str(sig.reason),
                "velocity": vel,
                "is_active_setup": True,
            }

        # Nincs azonnali trigger, de van Polars struktúra-előrejelzés (irány + célzóna)
        total = max(1, bull_score + bear_score)
        if struct == "BULLISH" or (struct == "NEUTRAL" and bull_score > bear_score and vel > 0):
            pred_dir = "BUY (Bias)"
            conf = min(82.0, 50.0 + 35.0 * (bull_score - bear_score) / total)
            sl_px = curr_p - 1.5 * med_atr
            tp_px = curr_p + 2.25 * med_atr
        elif struct == "BEARISH" or (struct == "NEUTRAL" and bear_score > bull_score and vel < 0):
            pred_dir = "SELL (Bias)"
            conf = min(82.0, 50.0 + 35.0 * (bear_score - bull_score) / total)
            sl_px = curr_p + 1.5 * med_atr
            tp_px = curr_p - 2.25 * med_atr
        else:
            pred_dir = "WAIT"
            conf = 50.0
            sl_px = 0.0
            tp_px = 0.0

        return {
            "signal": pred_dir,
            "structure": struct,
            "confidence": round(max(50.0, conf), 1),
            "entry": curr_p,
            "sl": sl_px,
            "tp": tp_px,
            "rr": 1.5 if sl_px > 0 else 0.0,
            "reason": f"Polars {struct} (B:{bull_score}/S:{bear_score})",
            "velocity": vel,
            "is_active_setup": False,
        }
    except Exception:
        return {}
