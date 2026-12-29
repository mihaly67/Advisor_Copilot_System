"""Wingman Military Academy 5m research package (strictly isolated)."""
from pathlib import Path

BAR_SEC = 300
M1_SEC = 60
EMBARGO_SEC = 3 * 86400  # 259,200s purge + embargo
LOT_SIZE = 0.01  # 0.01 BTC => $100 move = $1.00 PnL
WF_YEARS = (2023, 2024, 2025, 2026)
HORIZONS_ALL = (1, 2, 3, 5, 7, 10)
HORIZONS_SHORT = (1, 2, 3, 5)
MFE_HORIZONS = (5, 10)

SRC_ROOT = Path("/data/LGBM_copilot/src/wingman_academy")
MODELS_DIR = Path("/data/LGBM_copilot/models/wingman_academy")
TICK_CACHE_DIR = Path("/data/LGBM_copilot/data/v9_cache")

RAW_TICK_DIR = Path("/data/dev/LGB_copilot_system/RAW_CSV/BTCUSD")
TRAIN_RAW_CSV = RAW_TICK_DIR / "BTCUSD_training_tick_20260105_20261030.csv"
EXAM_RAW_CSV = RAW_TICK_DIR / "BTCUSD_exam_tick_20261102_20261113.csv"

CACHE_APR_OCT_NPZ = TICK_CACHE_DIR / "ic_raw_1s_2026_apr_oct.npz"
CACHE_NOV_EXAM_NPZ = TICK_CACHE_DIR / "ic_raw_1s_2026_nov_exam.npz"

RESEARCH_LOG_PATH = MODELS_DIR / "research_log.md"
MORNING_REPORT_PATH = MODELS_DIR / "MORNING_REPORT.md"

EXPECTED_APR_OCT_TICKS = 149_729_548
EXPECTED_NOV_EXAM_TICKS = 17_525_241
