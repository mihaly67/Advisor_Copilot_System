"""BTCUSD v9 — 5m Guerrilla Scalp Frozen Bundle & Audit Package."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

BUNDLE_VERSION: str = "v9.0"
TF: str = "5m"
BAR_SEC: int = 300
LOT_SIZE: float = 0.01
EMBARGO_SEC: int = 3 * 86400

DEFAULT_TACTIC_PARAMS: Dict[str, Any] = {
    "sl_mult": 1.5,
    "tp_mult": 2.0,
    "max_hold_min": 20,
    "enable_support": True,
    "support_offset_atr": 0.75,
    "loot_trig_atr": 0.0,
    "loot_lock_atr": 0.0,
    "lot_size": LOT_SIZE,
}

MODELS_DIR: Path = Path("/data/LGBM_copilot/models/v9_guerrilla")
DEFAULT_BUNDLE_PATH: Path = MODELS_DIR / "v9_guerrilla_5m_bundle.pkl"
