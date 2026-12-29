"""
BTCUSD v8 RL Engine (Clean Standalone Package).

Implements the CARD-01..CARD-06 specification from `/data/LGBM_copilot/docs/V8_RL_SPEC.md` (v1.1):
  - Strictly causal 1s-2s BTCUSD CFD/Futures Gymnasium + Numba-vectorized simulator.
  - Zero orderbook/DOM/TCN30 features, zero dead `polars_*` features, zero orphan pendings.
  - Strict HOLDOUT_DAYS isolation and DEV±30m embargo enforcement.
"""
from __future__ import annotations

import hashlib
from typing import Dict, Tuple

# ---------------------------------------------------------------------------
# Core Dimensions & Action Space
# ---------------------------------------------------------------------------
STREAM_A_DIM: int = 26  # Micro market, trade-flow & causal engine signals [0..25]
STREAM_B_DIM: int = 15  # Macro regime, MTF alignment & HMM context [26..40]
MARKET_FEAT_DIM: int = STREAM_A_DIM + STREAM_B_DIM  # 41
PORTFOLIO_FEAT_DIM: int = 14  # Unified scale-free portfolio/risk state [41..54]
OBS_DIM: int = MARKET_FEAT_DIM + PORTFOLIO_FEAT_DIM  # 55
N_ACTIONS: int = 6  # 0:HOLD, 1:BUY, 2:SELL, 3:CLOSE_ALL, 4:LOCK_BE_SL, 5:CUT_WORST

ACTION_HOLD: int = 0
ACTION_BUY: int = 1
ACTION_SELL: int = 2
ACTION_CLOSE_ALL: int = 3
ACTION_LOCK_BE_SL: int = 4
ACTION_CUT_WORST: int = 5

ACTION_NAMES: Tuple[str, ...] = (
    "HOLD",
    "BUY_001",
    "SELL_001",
    "CLOSE_ALL",
    "LOCK_BE_SL",
    "CUT_WORST",
)

# ---------------------------------------------------------------------------
# IC Markets BTCUSD Micro-Account & Contract Constants
# ---------------------------------------------------------------------------
USD_PER_PT_001: float = 0.01  # $0.01 per $1.00 BTC move at 0.01 lot

# ---------------------------------------------------------------------------
# Canonical Observation Schema (55 features — V8_RL_SPEC.md §5 v1.1)
# ---------------------------------------------------------------------------
OBS_NAMES: Tuple[str, ...] = (
    # Stream A — Micro Market, Trade-Flow & Causal Signals [0..25]
    "ret_2s_atr",
    "ret_10s_atr",
    "ret_30s_atr",
    "ret_60s_atr",
    "ret_300s_atr",
    "ret_900s_atr",
    "flow_delta_norm",
    "flow_mfi_norm",
    "df_curve_tanh",
    "macd_hist_tanh",
    "cvd_5s_scaled",
    "cvd_15s_scaled",
    "cvd_60s_scaled",
    "spread_atr",
    "rng_1m_atr",
    "vol_regime_log",
    "box_pos",
    "box_width_atr",
    "smc_bias",
    "chart_dir",
    "chart_prob_norm",
    "zone_imb",
    "sweep_dir",
    "tcn_p_long",
    "tcn_p_short",
    "tcn_p_noise",
    # Stream B — Macro Regime, MTF Alignment & HMM Context [26..40]
    "mtf_m5",
    "mtf_m15",
    "mtf_m30",
    "mtf_signed",
    "atr_ratio_m15_m1",
    "ret_60m_atr",
    "eff_60m",
    "mtf_smc_agree",
    "mtf_tcn_agree",
    "hmm_anom_scaled",
    "hmm_entropy_scaled",
    "hmm_kl_scaled",
    "hmm_surprise_scaled",
    "hmm_dq_speed_scaled",
    "hmm_ret1_scaled",
    # Stream C — Unified Scale-Free Portfolio, Risk-Budget & Leg State [41..54]
    "side_dir",
    "n_legs_frac",
    "be_locked_frac",
    "net_upnl_atr",
    "best_leg_upnl_atr",
    "worst_leg_upnl_atr",
    "basket_mfe_atr",
    "giveback_frac",
    "min_sl_dist_atr",
    "time_in_trade_norm",
    "cooldown_norm",
    "last_exit_sl_signed",
    "remaining_dd_budget",
    "pos_mtf_align",
)

assert len(OBS_NAMES) == OBS_DIM
OBS_SCHEMA_HASH: str = hashlib.sha256("|".join(OBS_NAMES).encode("utf-8")).hexdigest()[:16]

# Heavy-tailed market feature indices fitted strictly on TRAIN via RobustFeatureScaler
SCALED_MARKET_COLS: Tuple[int, ...] = (
    10, 11, 12,  # cvd_{5,15,60}s
    35, 36, 37, 38, 39, 40,  # hmm_*
)

# ---------------------------------------------------------------------------
# Strict TRAIN / DEV / HOLDOUT Partitions (V8_RL_SPEC.md §3.2 v1.1)
# ---------------------------------------------------------------------------
TRAIN_DAYS: Tuple[str, ...] = (
    "2026-12-01",
    "2026-12-02",
    "2026-12-03",
    "2026-12-04",
    "2026-12-06",
    "2026-12-07",
    "2026-12-08",
    "2026-12-13",
)

HOLDOUT_DAYS: Tuple[str, ...] = (
    "2026-12-05",
    "2026-12-09",
    "2026-12-10",
    "2026-12-11",
    "2026-12-12",
    "2026-12-14",
)

# Exact DEV 6.5h slices (0.5h warmup + 6.0h OOS) produced by btc_eval_multiday_oos_arena.py
DEV_BINANCE_WINDOWS: Dict[str, Tuple[str, int, int]] = {
    "1_MEGA_VOL": ("2026-12-04", 63000, 86400),
    "2_TREND_UP": ("2026-12-06", 30600, 54000),
    "3_TREND_DOWN": ("2026-12-03", 30600, 54000),
    "4_CHOP_RANGE": ("2026-12-02", 41400, 64800),
    "5_QUIET_WKND": ("2026-12-13", 16200, 39600),
}

# Day -> (i0, i1) mapping for fast embargo carving inside load_train_segments
DEV_BINANCE_SLICES: Dict[str, Tuple[int, int]] = {
    day: (i0, i1) for _, (day, i0, i1) in DEV_BINANCE_WINDOWS.items()
}

HOLDOUT_WINDOWS: Dict[str, str] = {
    "H1_MEGA_VOL": "2026-12-05",
    "H2_TREND_UP": "2026-12-09",
    "H3_TREND_DOWN": "2026-12-10",
    "H4_CHOP_RANGE": "2026-12-11",
    "H5_QUIET_WKND": "2026-12-12",
    "H6_BEAR_DAY": "2026-12-14",
}

from .data_loader import (  # noqa: E402
    MarketSegment,
    RobustFeatureScaler,
    compute_market_features_from_arrays,
    load_eval_window,
    load_train_segments,
)
from .rewards_and_masks import (  # noqa: E402
    COMP_NAMES,
    MaskConfig,
    RewardCombination,
    RewardConfig,
    explain_action_mask,
)
from .btc_rl_env import (  # noqa: E402
    BtcRlEnv,
    EnvConfig,
    VecBtcRlEnv,
)
from .ppo_agent import (  # noqa: E402
    AdaLnActorCritic,
    MaskedCategorical,
    MlpActorCritic,
    build_agent,
    load_checkpoint,
    save_checkpoint,
)
from .dp_teacher import (  # noqa: E402
    OfflineBcPools,
    build_offline_bc_pools,
    compute_dp_q_tables,
    diagnose_dp_oracle_on_train,
    dp_teacher_probs_torch,
    sample_offline_bc_batch,
)

__all__ = [
    "ACTION_BUY",
    "ACTION_CLOSE_ALL",
    "ACTION_CUT_WORST",
    "ACTION_HOLD",
    "ACTION_LOCK_BE_SL",
    "ACTION_NAMES",
    "ACTION_SELL",
    "AdaLnActorCritic",
    "BtcRlEnv",
    "COMP_NAMES",
    "DEV_BINANCE_SLICES",
    "DEV_BINANCE_WINDOWS",
    "EnvConfig",
    "HOLDOUT_DAYS",
    "HOLDOUT_WINDOWS",
    "MARKET_FEAT_DIM",
    "MarketSegment",
    "MaskConfig",
    "MaskedCategorical",
    "MlpActorCritic",
    "N_ACTIONS",
    "OBS_DIM",
    "OBS_NAMES",
    "OBS_SCHEMA_HASH",
    "OfflineBcPools",
    "PORTFOLIO_FEAT_DIM",
    "RewardCombination",
    "RewardConfig",
    "RobustFeatureScaler",
    "SCALED_MARKET_COLS",
    "STREAM_A_DIM",
    "STREAM_B_DIM",
    "TRAIN_DAYS",
    "USD_PER_PT_001",
    "VecBtcRlEnv",
    "build_agent",
    "build_offline_bc_pools",
    "compute_dp_q_tables",
    "compute_market_features_from_arrays",
    "diagnose_dp_oracle_on_train",
    "dp_teacher_probs_torch",
    "explain_action_mask",
    "load_checkpoint",
    "load_eval_window",
    "load_train_segments",
    "sample_offline_bc_batch",
    "save_checkpoint",
]
