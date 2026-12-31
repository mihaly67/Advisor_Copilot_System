#!/usr/bin/env python3
"""
btc_l2_commander_fa_lgbm_mcts.py
================================
L2 FA-LGBM PARANCSNOK ÉS ÖNÁLLÓ SZÁRNYSEGÉD — Kizárólag BTCUSD-re!

Szerep a parancsnoki láncban:
  [L1 Recon Intel] ──▶ [L2 Fa-LGBM Parancsnok] ──▶ [L3 BTC Taktikai MCTS] ──▶ [L4 Egységek]

Hadtudományi doktrína Playbookok (6 diszkrét hadműveleti utasítás):
  0: AZINCOURT_HOLD   — Kedvezőtlen terep / széles spread / zaj / ellenséges HMM sokk → tüzelési tilalom
  1: CRECY_AMBUSH     — Dobozszéli / visszahúzódási lesállás (ATR-távolságú LIMIT csapdák)
  2: CANNAE_FLANK     — Kétoldali szárny-átkarolás / Szárnysegéd pajzs (pilóta/hídfő védelme ellenoldali csapdákkal)
  3: BLITZ_SPEARHEAD  — Összpontosított Schwerpunkt áttörés (SMC + TRA-TCN + lendület összhang → ék + tartalék)
  4: PURSUIT_EXPLOIT  — Megvert ellenség üldözése (nyerő hullám támogatása + szoros trailing aratás)
  5: DUNKIRK_EVACUATE — Rendezett kiürítés / szárnymentés (elakadt vagy HMM-sokkal sújtott láb vágása)
"""
import math
import os
import pickle
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np

from btc_fa_lgbm_mcts_chain.btc_l1_recon_intel_fa_lgbm_mcts import (
    BTC_INTEL_DIM,
    BTC_INTEL_FEATURES,
    BtcReconIntelSnapshot,
)

DOCTRINE_PLAYBOOKS: tuple[str, ...] = (
    "AZINCOURT_HOLD",
    "CRECY_AMBUSH",
    "CANNAE_FLANK",
    "BLITZ_SPEARHEAD",
    "PURSUIT_EXPLOIT",
    "DUNKIRK_EVACUATE",
)
N_PLAYBOOKS = len(DOCTRINE_PLAYBOOKS)

PARAM_NAMES: tuple[str, ...] = (
    "target_units",
    "trap_units",
    "same_pend_units",
    "dist_atr_mult",
    "trail_patience",
)
PARAM_BOUNDS: Dict[str, Tuple[float, float]] = {
    "target_units": (1.0, 10.0),
    "trap_units": (0.0, 4.0),
    "same_pend_units": (0.0, 6.0),
    "dist_atr_mult": (0.10, 8.00),
    "trail_patience": (0.25, 0.90),
}

DEFAULT_COMMANDER_PKL = "/data/LGBM_copilot/models/btc_fa_lgbm_mcts_commander.pkl"
DEFAULT_PLAYBOOK_TXT = "/data/LGBM_copilot/models/btc_fa_lgbm_mcts_playbook.txt"
DEFAULT_ANCHOR_NPZ = "/data/LGBM_copilot/models/btc_fa_lgbm_mcts_anchor_50_50.npz"

NOISY_OB_IDX: tuple[int, ...] = (58, 59)  # sig_obi_5, sig_wall_skew (empirikusan zajos L2 falak)
POSITION_STATE_IDX: tuple[int, ...] = tuple(range(25, 34))  # has_pilot .. ctr_pends_norm
MARKET_ONLY_IDX: tuple[int, ...] = tuple(
    i for i in range(BTC_INTEL_DIM) if i not in POSITION_STATE_IDX and i not in NOISY_OB_IDX
)  # 51 tiszta piaci jellemző (ZERO pozíció/PnL, ZERO zajos L2)
MANAGE_CLEAN_IDX: tuple[int, ...] = tuple(
    i for i in range(BTC_INTEL_DIM) if i not in NOISY_OB_IDX
)  # 60 tiszta pozíciókezelő jellemző (ZERO zajos L2)


def build_btc_doctrine_mask(intel: BtcReconIntelSnapshot) -> np.ndarray:
    """Strukturális hadtudományi doktrína-maszk az L2 Parancsnok számára."""
    mask = np.ones(N_PLAYBOOKS, dtype=np.float64)
    n_open = intel.pilot_n + intel.bot_n
    spread_atr = float(intel.vec34[24])
    net_pnl_atr = float(intel.vec34[30])
    peak_pnl_atr = float(intel.vec34[31])

    # 1. Szárnysegéd szigorú készenlét, ha nincs pilóta ÉS az Önálló Parancsnok ki van kapcsolva
    if intel.pilot_n == 0 and (not intel.autonomous_allowed):
        if intel.bot_n == 0:
            mask[:] = 0.0
            mask[0] = 1.0
            return mask
        # Ha maradtak korábbi bot pozíciók, csak védelem/evakuálás/aratás engedélyezett
        mask[1] = 0.0
        mask[3] = 0.0

    # 2. Extrém spread (>0.55 ATR vagy >$45): tilos új támadás, csak HOLD vagy DUNKIRK
    if spread_atr > 0.55 or intel.spread > 45.0:
        mask[1:5] = 0.0
        if n_open == 0:
            mask[5] = 0.0
        return mask

    # 3. Üres harctéren nincs üldözés és nincs evakuálás
    if n_open == 0:
        mask[4] = 0.0
        mask[5] = 0.0
        if intel.signal_dir == 0:
            mask[3] = 0.0

    # 4. Pilóta aktív: a Szárnysegéd nem bújhat tétlen AZINCOURT_HOLD-ba, ha támogatnia/védenie kell
    if intel.pilot_n > 0:
        mask[0] = 0.0
        if intel.pilot_pnl_usd <= 0.0 and intel.tot_pl <= 0.0:
            mask[4] = 0.0

    # 5. Veszteséges / nullás körben tilos PURSUIT_EXPLOIT aratás
    if net_pnl_atr < 0.25 and peak_pnl_atr < 0.85:
        mask[4] = 0.0

    if mask.sum() <= 0.0:
        mask[0] = 1.0
    return mask


def _fallback_doctrine_decision(intel: BtcReconIntelSnapshot, mask: np.ndarray) -> Tuple[int, Dict[str, float]]:
    """Determinisztikus kauzális doktrína-szabály (hidegindítás vagy A/B baseline számára)."""
    spread_atr = float(intel.vec34[24])
    net_pnl_atr = float(intel.vec34[30])
    peak_pnl_atr = float(intel.vec34[31])
    box_pos = float(intel.vec34[0])
    n_open = intel.pilot_n + intel.bot_n

    # Alapértelmezett paraméterek
    params = {
        "target_units": 2.0,
        "trap_units": 1.0,
        "same_pend_units": 1.0,
        "dist_atr_mult": 1.15,
        "trail_patience": 0.55,
    }

    if spread_atr > 0.55 or intel.spread > 45.0:
        pb = 5 if (n_open > 0 and net_pnl_atr <= -1.2) else 0
    elif n_open > 0 and (intel.hmm_shock_against or net_pnl_atr <= -1.65):
        pb = 5  # DUNKIRK_EVACUATE
        params.update({"target_units": 1.0, "trap_units": 2.0, "same_pend_units": 0.0, "dist_atr_mult": 1.35, "trail_patience": 0.35})
    elif n_open > 0 and peak_pnl_atr >= 1.25 and (net_pnl_atr >= 0.45 or intel.tot_pl >= 0.60):
        pb = 4  # PURSUIT_EXPLOIT
        params.update({"target_units": 2.5, "trap_units": 1.0, "same_pend_units": 1.0, "dist_atr_mult": 0.95, "trail_patience": 0.68})
    elif intel.pilot_n > 0:
        if intel.alignment_score >= 0.50 and abs(intel.composite_score) >= 0.30 and intel.pilot_pnl_usd >= -0.40:
            pb = 3  # BLITZ_SPEARHEAD (pilóta támogatása)
            params.update({"target_units": 3.0, "trap_units": 1.0, "same_pend_units": 2.0, "dist_atr_mult": 0.95, "trail_patience": 0.65})
        else:
            pb = 2  # CANNAE_FLANK (pilóta pajzs + kétoldali csapda)
            params.update({"target_units": 2.5, "trap_units": 2.0, "same_pend_units": 2.0, "dist_atr_mult": 1.20, "trail_patience": 0.50})
    elif intel.signal_dir != 0 and intel.alignment_score >= 0.50 and abs(intel.composite_score) >= 0.30 and not intel.hmm_shock_against:
        pb = 3  # BLITZ_SPEARHEAD (önálló támadás)
        params.update({"target_units": 2.5, "trap_units": 1.0, "same_pend_units": 1.0, "dist_atr_mult": 0.90, "trail_patience": 0.65})
    elif abs(box_pos) >= 0.55 or abs(intel.composite_score) >= 0.18:
        pb = 1  # CRECY_AMBUSH
        params.update({"target_units": 1.5, "trap_units": 1.0, "same_pend_units": 1.0, "dist_atr_mult": 1.10, "trail_patience": 0.50})
    else:
        pb = 0  # AZINCOURT_HOLD

    if mask[pb] <= 0.0:
        valid = np.where(mask > 0.0)[0]
        pb = int(valid[0]) if len(valid) > 0 else 0
    return pb, params


def detect_btc_global_trend(
    intel: BtcReconIntelSnapshot,
    sigint: Optional[Dict[str, Any]] = None,
    nn_ob: Optional[Dict[str, Any]] = None,
) -> Tuple[int, float, bool]:
    """
    BLITZ_TREND Globális Trend Szűrő (Lead-Lag tudatos):
    KIZÁRÓLAG élő multi-exchange Binance+Bybit+OKX 1m/5m irány + MTF + Lead-Lag bázisvédelem.
    Különválasztja a kamu helyi bróker-tüskét (futures áll, basis_dev nagy -> TILT) a valódi
    globális futures-vezérelt áttöréstől (futures robog >= $55/$100 -> ENGEDÉLYEZI a BLITZ_TREND-et!).
    """
    sig_fresh = bool(sigint and sigint.get("fresh"))
    ex_live = int(sigint.get("exchanges_live", 0) or 0) if sig_fresh else 0
    if not sig_fresh or ex_live < 2:
        return 0, 0.0, False

    mtf_d = float(intel.vec34[11])
    basis_dev = float(sigint.get("basis_dev_usd", 0.0) or 0.0)
    basis_d5 = float(sigint.get("basis_delta_5s", 0.0) or 0.0)
    basis_stable = bool(
        sigint.get("basis_stable")
        if "basis_stable" in sigint
        else (abs(basis_dev) < 15.0 and abs(basis_d5) < 15.0)
    )
    fut_60 = float(sigint.get("fut_ret_60s", 0.0) or 0.0)
    fut_300 = float(sigint.get("fut_ret_300s", 0.0) or 0.0)

    if (not basis_stable) and abs(fut_60) < 100.0 and abs(fut_300) < 180.0:
        return 0, 0.0, False
    if intel.hmm_shock_against or intel.spread > max(22.0, 0.45 * intel.atr_m1):
        return 0, 0.0, basis_stable

    nn_fresh = bool(nn_ob and nn_ob.get("nn_fresh"))
    nn_edge_180 = float(nn_ob.get("nn_edge_180s", 0.0) or 0.0) if nn_fresh else 0.0
    nn_rev = float(nn_ob.get("nn_rev_signal", 0.0) or 0.0) if nn_fresh else 0.0

    for d in (1, -1):
        f60 = fut_60 * d
        f300 = fut_300 * d
        # Lead-Lag kapu: stabil bázis VAGY erős futures-vezérelt makró-kaszkád (>= $100/$180, max $65 bázis)
        futures_lead_ok = basis_stable or (
            f60 >= max(100.0, 1.25 * intel.atr_m1)
            and f300 >= max(180.0, 2.25 * intel.atr_m1)
            and (basis_d5 * d) >= -12.0
            and abs(basis_dev) <= 65.0
        )
        if not futures_lead_ok:
            continue
        if nn_fresh and (nn_rev * d) <= -0.50:
            # A neurális orderbook háló erős csúcs-/aljkifulladási fordulót lát d ellen!
            continue
        req_mtf = 0.10 if (nn_fresh and (nn_edge_180 * d) >= 0.35) else 0.30
        std_trend = (
            f60 >= max(30.0, 0.80 * intel.atr_m1)
            and f300 >= max(75.0, 1.75 * intel.atr_m1)
            and (mtf_d * d) >= req_mtf
        )
        macro_wave = (
            f300 >= max(120.0, 2.50 * intel.atr_m1)
            and f60 >= 15.0
            and (mtf_d * d) >= (0.0 if (nn_fresh and (nn_edge_180 * d) >= 0.35) else 0.10)
        )
        if std_trend or macro_wave:
            s60 = min(1.0, max(0.0, f60) / max(45.0, 1.2 * intel.atr_m1))
            s300 = min(1.0, max(0.0, f300) / max(120.0, 2.5 * intel.atr_m1))
            strength = min(1.0, 0.5 * s60 + 0.5 * s300)
            return d, round(strength, 3), True
    return 0, 0.0, basis_stable


def detect_btc_raid_dir(
    intel: BtcReconIntelSnapshot,
    sigint: Optional[Dict[str, Any]] = None,
    blitz_trend_dir: int = 0,
    nn_ob: Optional[Dict[str, Any]] = None,
) -> int:
    """Felismeri az SMC + TRA-TCN + Orderbook/15s-momentum + Neurális OB + BLITZ_TREND áttörési (rajtaütés) irányát."""
    nn_fresh = bool(nn_ob and nn_ob.get("nn_fresh"))
    nn_edge_60 = float(nn_ob.get("nn_edge_60s", 0.0) or 0.0) if nn_fresh else 0.0
    nn_edge_180 = float(nn_ob.get("nn_edge_180s", 0.0) or 0.0) if nn_fresh else 0.0
    nn_rev = float(nn_ob.get("nn_rev_signal", 0.0) or 0.0) if nn_fresh else 0.0

    if intel.hmm_shock_against or intel.spread > max(10.0, 0.25 * intel.atr_m1):
        if blitz_trend_dir != 0 and (not intel.hmm_shock_against) and intel.spread <= max(18.0, 0.40 * intel.atr_m1):
            if (
                intel.tcn_dir == blitz_trend_dir
                or intel.smc_dir == blitz_trend_dir
                or (intel.composite_score * blitz_trend_dir) >= 0.12
                or (nn_fresh and (nn_edge_60 * blitz_trend_dir) >= 0.25)
            ):
                return int(blitz_trend_dir)
        return 0
    mtf_d = float(intel.vec34[11])
    sig_fresh = bool(sigint and sigint.get("fresh"))
    cvd15 = float(sigint.get("cvd_15s_btc", 0.0) or 0.0) if sig_fresh else 0.0
    fut15 = float(sigint.get("fut_ret_15s", 0.0) or 0.0) if sig_fresh else 0.0
    fut60_r = float(sigint.get("fut_ret_60s", 0.0) or 0.0) if sig_fresh else 0.0
    short_lead = float(sigint.get("short_lead_signal", 0.0) or 0.0) if sig_fresh else 0.0

    if blitz_trend_dir != 0 and (
        intel.tcn_dir == blitz_trend_dir
        or intel.smc_dir == blitz_trend_dir
        or (intel.composite_score * blitz_trend_dir) >= 0.12
        or (nn_fresh and (nn_edge_60 * blitz_trend_dir) >= 0.25)
    ):
        return int(blitz_trend_dir)

    for d in (1, -1):
        if nn_fresh and (nn_rev * d) <= -0.45:
            continue
        nn_raid = bool(
            nn_fresh
            and (nn_edge_60 * d) >= 0.32
            and (nn_edge_180 * d) >= 0.25
            and (nn_rev * d) >= -0.35
        )
        if not nn_raid:
            if intel.smc_dir != d:
                continue
            if not (intel.tcn_dir == d or (intel.tcn_edge * d) >= 0.08):
                continue
        if (mtf_d * d) < -0.85:
            continue
        ob_raid = bool(
            sig_fresh
            and (
                ((cvd15 * d) >= 8.0 and (fut15 * d) >= 8.0)
                or ((fut60_r * d) >= max(22.0, 0.50 * intel.atr_m1) and (cvd15 * d) >= 4.0)
            )
        )
        mom_raid = bool(
            (intel.r_15s * d) >= max(10.0, 0.20 * intel.atr_m1)
            and (intel.composite_score * d) >= 0.20
        )
        if ob_raid or mom_raid or nn_raid:
            return d
    return 0


def detect_btc_slow_trend_pullback(
    intel: BtcReconIntelSnapshot,
    sigint: Optional[Dict[str, Any]] = None,
    nn_ob: Optional[Dict[str, Any]] = None,
) -> Tuple[int, float]:
    """
    Órás Irányhatékonyságon alapuló Lassú Trend Visszahúzódás + Fordulás Felismerő:
    Ha az elmúlt 30–60 perc tisztán trendelt (slow_trend_dir != 0), megvárja a rövid
    ellenirányú korrekciót (r5 <= -max(22, 0.50*ATR)), majd a trend irányú 1m/15s visszaforduláskor jelez.
    """
    d = int(getattr(intel, "slow_trend_dir", 0) or 0)
    if d == 0 or intel.hmm_shock_against or intel.spread > max(18.0, 0.38 * intel.atr_m1):
        return 0, 0.0

    sig_fresh = bool(sigint and sigint.get("fresh"))
    r5_raw = float(sigint.get("fut_ret_300s", 0.0) or 0.0) if sig_fresh else 0.0
    r5_eff = r5_raw if abs(r5_raw) > 1e-6 else float(getattr(intel, "mh_r_5m_usd", 0.0) or 0.0)
    pb_depth = -(r5_eff * d)
    if pb_depth < max(22.0, 0.50 * intel.atr_m1) or pb_depth > max(130.0, 1.75 * intel.atr_m1):
        return 0, 0.0

    resump_ok = bool(
        (intel.r_1m * d) >= max(6.0, 0.14 * intel.atr_m1)
        or (intel.r_15s * d) >= max(8.0, 0.16 * intel.atr_m1)
    )
    if not resump_ok:
        return 0, 0.0

    if nn_ob and nn_ob.get("nn_fresh"):
        nn_rev = float(nn_ob.get("nn_rev_signal", 0.0) or 0.0) * d
        nn_edge_180 = float(nn_ob.get("nn_edge_180s", 0.0) or 0.0) * d
        if nn_rev <= -0.45 or nn_edge_180 <= -0.25:
            return 0, 0.0

    eff = max(
        float(getattr(intel, "mh_eff_60m", 0.0) or 0.0),
        float(getattr(intel, "mh_eff_30m", 0.0) or 0.0),
    )
    return d, round(eff, 3)


def detect_btc_pressure_strike(
    intel: BtcReconIntelSnapshot,
    sigint: Optional[Dict[str, Any]] = None,
    blitz_trend_dir: int = 0,
    raid_dir: int = 0,
    nn_ob: Optional[Dict[str, Any]] = None,
) -> Tuple[int, int]:
    """
    Felismeri a többlépcsős éles csapásmérő sorozat + nyomásgyakorló pending-skálázás
    irányát és erősségét: (strike_wave_dir, pressure_level in {0, 1, 2}).
    """
    if intel.hmm_shock_against or intel.spread > max(14.0, 0.30 * intel.atr_m1):
        return 0, 0

    if intel.pilot_n == 0 and intel.tot_pl < 0.25:
        return 0, 0

    d = int(blitz_trend_dir or raid_dir or intel.signal_dir or 0)
    if d == 0:
        return 0, 0

    sig_fresh = bool(sigint and sigint.get("fresh"))
    nn_fresh = bool(nn_ob and nn_ob.get("nn_fresh"))
    mtf_d = float(intel.vec34[11])

    if nn_fresh:
        nn_rev = float(nn_ob.get("nn_rev_signal", 0.0) or 0.0) * d
        nn_e180 = float(nn_ob.get("nn_edge_180s", 0.0) or 0.0) * d
        nn_e60 = float(nn_ob.get("nn_edge_60s", 0.0) or 0.0) * d
        if nn_rev <= -0.35 or nn_e180 <= -0.15:
            return 0, 0
    else:
        nn_e60 = 0.0
        nn_e180 = 0.0

    if sig_fresh:
        spf = float(sigint.get("spoof_pull_score", 0.0) or 0.0) * d
        fut300 = float(sigint.get("fut_ret_300s", 0.0) or 0.0) * d
        fut15 = float(sigint.get("fut_ret_15s", 0.0) or 0.0) * d
        if spf >= 0.35:
            return 0, 0
        if fut300 >= max(220.0, 2.3 * intel.atr_m1) and fut15 < 12.0:
            return 0, 0
        obi5 = float(sigint.get("obi_5", 0.0) or 0.0) * d
        wall_skew = float(sigint.get("wall_skew", 0.0) or 0.0) * d
        deep_skew = float(sigint.get("deep_book_skew", 0.0) or 0.0) * d
        cvd15 = float(sigint.get("cvd_15s_btc", 0.0) or 0.0) * d
        short_lead = float(sigint.get("short_lead_signal", 0.0) or 0.0) * d
        abs_sc = float(sigint.get("absorption_score", 0.0) or 0.0) * d
    else:
        obi5 = wall_skew = deep_skew = cvd15 = short_lead = abs_sc = 0.0

    if (mtf_d * d) < 0.20 or (intel.composite_score * d) < 0.16:
        return 0, 0

    align_ok = bool(
        intel.alignment_score >= 0.50
        or blitz_trend_dir == d
        or (intel.pilot_n > 0 and intel.pilot_dir == d)
    )
    if not align_ok:
        return 0, 0
    if raid_dir != d and blitz_trend_dir != d:
        return 0, 0

    conf_n = 0
    if sig_fresh and obi5 >= 0.28 and (wall_skew >= 0.15 or deep_skew >= 0.15):
        conf_n += 1
    if sig_fresh and ((cvd15 >= 8.0 and fut15 >= 8.0) or short_lead >= 0.22):
        conf_n += 1
    if sig_fresh and abs_sc >= 0.65:
        conf_n += 1
    if nn_fresh and nn_e60 >= 0.25 and nn_e180 >= 0.20:
        conf_n += 1
    if blitz_trend_dir == d:
        conf_n += 1

    if conf_n >= 3:
        return d, 2
    if conf_n >= 2:
        return d, 1
    return 0, 0


class BtcFaLgbmCommander:
    """
    Gyors (<0.2 ms) LightGBM fa-alapú Parancsnok és Szárnysegéd BTCUSD-re.
    Tanul offline (btc_train_exam_fa_lgbm_mcts.py) és háttérben online (epizódok + emberi 👍/👎).
    """

    def __init__(
        self,
        model_path: str = DEFAULT_COMMANDER_PKL,
        playbook_txt_path: str = DEFAULT_PLAYBOOK_TXT,
        anchor_path: str = DEFAULT_ANCHOR_NPZ,
    ):
        self.model_path = model_path
        self.playbook_txt_path = playbook_txt_path
        self.anchor_path = anchor_path
        self.pb_model: Optional[lgb.LGBMClassifier] = None
        self.pb_booster: Optional[lgb.Booster] = None
        self._loaded_pb_booster: Optional[lgb.Booster] = None
        self.sigint_pb_model: Optional[lgb.LGBMClassifier] = None
        self.sigint_pb_booster: Optional[lgb.Booster] = None
        self.sigint_pb_classes_: np.ndarray = np.arange(N_PLAYBOOKS, dtype=np.int64)
        self.market_pb_model: Optional[lgb.LGBMClassifier] = None
        self.market_pb_booster: Optional[lgb.Booster] = None
        self.market_pb_classes_: np.ndarray = np.array([0, 1, 3], dtype=np.int64)
        self.manage_pb_model: Optional[lgb.LGBMClassifier] = None
        self.manage_pb_booster: Optional[lgb.Booster] = None
        self.manage_pb_classes_: np.ndarray = np.arange(N_PLAYBOOKS, dtype=np.int64)
        self.param_models: Dict[str, lgb.LGBMRegressor] = {}
        self.param_boosters: Dict[str, lgb.Booster] = {}
        self.pb_classes_: np.ndarray = np.arange(N_PLAYBOOKS, dtype=np.int64)
        self.feat_importance: np.ndarray = np.ones(BTC_INTEL_DIM, dtype=np.float64) / BTC_INTEL_DIM
        self.market_feat_importance: np.ndarray = np.zeros(BTC_INTEL_DIM, dtype=np.float64)
        self.market_feat_importance[list(MARKET_ONLY_IDX)] = 1.0 / float(len(MARKET_ONLY_IDX))
        self.loaded: bool = False
        self.live_updates: int = 0
        self.train_meta: Dict[str, Any] = {}
        self._lock = threading.Lock()
        self._retrain_busy: bool = False
        self._last_retrain_samples: int = 0
        self._last_pb_id: int = -1
        self._last_pb_ts: float = 0.0
        self._last_n_open: int = -1
        self._pb_switches: int = 0
        self.load()

    def load(self) -> bool:
        if not os.path.exists(self.model_path):
            self.loaded = False
            return False
        try:
            with open(self.model_path, "rb") as f:
                pkg = pickle.load(f)
            with self._lock:
                self.pb_model = pkg.get("pb_model")
                self.pb_booster = self.pb_model.booster_ if self.pb_model is not None else None
                self._loaded_pb_booster = self.pb_booster
                self.pb_classes_ = np.asarray(pkg.get("pb_classes", np.arange(N_PLAYBOOKS)), dtype=np.int64)
                self.sigint_pb_model = pkg.get("sigint_pb_model")
                self.sigint_pb_booster = (
                    self.sigint_pb_model.booster_
                    if self.sigint_pb_model is not None and hasattr(self.sigint_pb_model, "booster_")
                    else None
                )
                self.sigint_pb_classes_ = np.asarray(
                    pkg.get("sigint_pb_classes", np.arange(N_PLAYBOOKS)), dtype=np.int64
                )
                if self.sigint_pb_booster is not None and int(self.sigint_pb_booster.num_feature()) != BTC_INTEL_DIM:
                    self.sigint_pb_model = None
                    self.sigint_pb_booster = None
                self.market_pb_model = pkg.get("market_pb_model")
                self.market_pb_booster = (
                    self.market_pb_model.booster_
                    if self.market_pb_model is not None and hasattr(self.market_pb_model, "booster_")
                    else None
                )
                self.market_pb_classes_ = np.asarray(
                    pkg.get("market_pb_classes", [0, 1, 3]), dtype=np.int64
                )
                if self.market_pb_booster is not None and int(self.market_pb_booster.num_feature()) != len(MARKET_ONLY_IDX):
                    self.market_pb_model = None
                    self.market_pb_booster = None
                self.manage_pb_model = pkg.get("manage_pb_model")
                self.manage_pb_booster = (
                    self.manage_pb_model.booster_
                    if self.manage_pb_model is not None and hasattr(self.manage_pb_model, "booster_")
                    else None
                )
                self.manage_pb_classes_ = np.asarray(
                    pkg.get("manage_pb_classes", np.arange(N_PLAYBOOKS)), dtype=np.int64
                )
                if self.manage_pb_booster is not None and int(self.manage_pb_booster.num_feature()) != len(MANAGE_CLEAN_IDX):
                    self.manage_pb_model = None
                    self.manage_pb_booster = None
                self.param_models = pkg.get("param_models", {}) or {}
                self.param_boosters = {
                    k: m.booster_ for k, m in self.param_models.items() if hasattr(m, "booster_")
                }
                if self.pb_booster is not None and int(self.pb_booster.num_feature()) != BTC_INTEL_DIM:
                    self.pb_model = None
                    self.pb_booster = None
                    self.param_models = {}
                    self.param_boosters = {}
                    self.loaded = False
                    return False
                fi = pkg.get("feat_importance")
                if fi is not None and len(fi) == BTC_INTEL_DIM:
                    arr = np.asarray(fi, dtype=np.float64)
                    s = arr.sum()
                    self.feat_importance = (arr / s) if s > 0 else self.feat_importance
                mfi = pkg.get("market_feat_importance")
                if mfi is not None and len(mfi) == BTC_INTEL_DIM:
                    marr = np.asarray(mfi, dtype=np.float64)
                    ms = marr.sum()
                    self.market_feat_importance = (marr / ms) if ms > 0 else self.market_feat_importance
                self.live_updates = int(pkg.get("live_updates", 0))
                self.train_meta = dict(pkg.get("train_meta", {}) or {})
                self.loaded = (self.pb_booster is not None) or (self.market_pb_booster is not None and self.manage_pb_booster is not None)
            return self.loaded
        except Exception:
            self.loaded = False
            return False

    def save(self):
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        with self._lock:
            pkg = {
                "pb_model": self.pb_model,
                "pb_classes": self.pb_classes_,
                "sigint_pb_model": self.sigint_pb_model,
                "sigint_pb_classes": self.sigint_pb_classes_,
                "market_pb_model": self.market_pb_model,
                "market_pb_classes": self.market_pb_classes_,
                "manage_pb_model": self.manage_pb_model,
                "manage_pb_classes": self.manage_pb_classes_,
                "param_models": self.param_models,
                "feat_importance": self.feat_importance,
                "market_feat_importance": self.market_feat_importance,
                "live_updates": int(self.live_updates),
                "train_meta": self.train_meta,
                "features": BTC_INTEL_FEATURES,
                "playbooks": DOCTRINE_PLAYBOOKS,
                "ts": time.time(),
            }
            tmp = self.model_path + ".tmp"
            with open(tmp, "wb") as f:
                pickle.dump(pkg, f)
            os.replace(tmp, self.model_path)
            if self.pb_booster is not None and self.playbook_txt_path:
                os.makedirs(os.path.dirname(self.playbook_txt_path), exist_ok=True)
                self.pb_booster.save_model(self.playbook_txt_path)

    def fit_from_arrays(
        self,
        X: np.ndarray,
        y_pb: np.ndarray,
        y_params: np.ndarray,
        sample_weights: Optional[np.ndarray] = None,
        train_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Betanítja a LightGBM osztályozó Parancsnokot + az 5 folytonos harcászati regresszort."""
        X_f = np.asarray(X, dtype=np.float32)
        y_c = np.asarray(y_pb, dtype=np.int64)
        y_p = np.asarray(y_params, dtype=np.float32)
        sw = np.asarray(sample_weights, dtype=np.float32) if sample_weights is not None else np.ones(len(X_f), dtype=np.float32)

        pb_clf = lgb.LGBMClassifier(
            n_estimators=140,
            max_depth=4,
            num_leaves=15,
            min_child_samples=max(12, min(35, len(X_f) // 40)),
            learning_rate=0.05,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.72,
            reg_alpha=1.0,
            reg_lambda=3.0,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
            n_jobs=4,
        )
        pb_clf.fit(X_f, y_c, sample_weight=sw)

        p_mods: Dict[str, lgb.LGBMRegressor] = {}
        for idx, pname in enumerate(PARAM_NAMES):
            reg = lgb.LGBMRegressor(
                n_estimators=90,
                max_depth=4,
                num_leaves=15,
                min_child_samples=max(12, min(35, len(X_f) // 40)),
                learning_rate=0.05,
                subsample=0.85,
                subsample_freq=1,
                colsample_bytree=0.72,
                reg_alpha=1.0,
                reg_lambda=3.0,
                random_state=42 + idx,
                verbose=-1,
                n_jobs=4,
            )
            reg.fit(X_f, y_p[:, idx], sample_weight=sw)
            p_mods[pname] = reg

        fi = np.asarray(pb_clf.booster_.feature_importance(importance_type="gain"), dtype=np.float64)
        if fi.sum() > 0:
            fi = fi / fi.sum()
        else:
            fi = np.ones(BTC_INTEL_DIM, dtype=np.float64) / BTC_INTEL_DIM

        with self._lock:
            self.pb_model = pb_clf
            self.pb_booster = pb_clf.booster_
            self._loaded_pb_booster = self.pb_booster
            self.pb_classes_ = np.asarray(pb_clf.classes_, dtype=np.int64)
            self.param_models = p_mods
            self.param_boosters = {k: m.booster_ for k, m in p_mods.items()}
            self.feat_importance = fi
            self.train_meta = dict(train_meta or {})
            self.loaded = True

        return {
            "samples": int(len(X_f)),
            "classes": [int(c) for c in self.pb_classes_],
            "top_features": [
                (BTC_INTEL_FEATURES[i], round(float(fi[i]) * 100.0, 1))
                for i in np.argsort(fi)[::-1][:5]
            ],
        }

    def fit_sigint_specialist(
        self,
        X_sig: np.ndarray,
        y_pb_sig: np.ndarray,
        sample_weights: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Dedikált 62-dim Phase 3 SIGINT specialista fej betanítása a bázis korpusz hígítása nélkül."""
        X_f = np.asarray(X_sig, dtype=np.float32)
        y_c = np.asarray(y_pb_sig, dtype=np.int64)
        sw = (
            np.asarray(sample_weights, dtype=np.float32)
            if sample_weights is not None
            else np.ones(len(X_f), dtype=np.float32)
        )
        sig_clf = lgb.LGBMClassifier(
            n_estimators=180,
            max_depth=5,
            num_leaves=23,
            min_child_samples=max(16, min(35, len(X_f) // 35)),
            learning_rate=0.05,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.72,
            reg_alpha=1.0,
            reg_lambda=4.0,
            class_weight="balanced",
            random_state=142,
            verbose=-1,
            n_jobs=4,
        )
        sig_clf.fit(X_f, y_c, sample_weight=sw)
        fi_sig = np.asarray(sig_clf.booster_.feature_importance(importance_type="gain"), dtype=np.float64)
        if fi_sig.sum() > 0:
            fi_sig = fi_sig / fi_sig.sum()
        with self._lock:
            self.sigint_pb_model = sig_clf
            self.sigint_pb_booster = sig_clf.booster_
            self.sigint_pb_classes_ = np.asarray(sig_clf.classes_, dtype=np.int64)
        return {
            "samples": int(len(X_f)),
            "classes": [int(c) for c in self.sigint_pb_classes_],
            "top_features": [
                (BTC_INTEL_FEATURES[i], round(float(fi_sig[i]) * 100.0, 1))
                for i in np.argsort(fi_sig)[::-1][:5]
            ],
        }

    def fit_decoupled_heads(
        self,
        X_mkt: np.ndarray,
        y_mkt: np.ndarray,
        w_mkt: Optional[np.ndarray],
        X_mng: np.ndarray,
        y_mng: np.ndarray,
        w_mng: Optional[np.ndarray],
    ) -> Dict[str, Any]:
        """Szétválasztott két-szerepű fejek betanítása:
        1) `market_pb_model`: tisztán 51 piaci jellemző (ZERO pozíció/PnL, ZERO zajos L2 obi_5/wall_skew).
        2) `manage_pb_model`: 60 tiszta pozíciókezelő jellemző (ZERO zajos L2 obi_5/wall_skew)."""
        Xm = np.asarray(X_mkt, dtype=np.float32)
        if Xm.shape[1] == BTC_INTEL_DIM:
            Xm = Xm[:, list(MARKET_ONLY_IDX)]
        ym = np.asarray(y_mkt, dtype=np.int64)
        wm = np.asarray(w_mkt, dtype=np.float32) if w_mkt is not None else np.ones(len(Xm), dtype=np.float32)
        uniq_m, cnt_m = np.unique(ym, return_counts=True)
        n_uniq_m = max(1, len(uniq_m))
        cw_map = {
            int(c): float(np.clip((len(ym) / (n_uniq_m * max(1, int(cnt)))) ** 0.68, 0.65, 2.6))
            for c, cnt in zip(uniq_m, cnt_m)
        }
        wm_eff = wm * np.array([cw_map[int(c)] for c in ym], dtype=np.float32)

        Xg = np.asarray(X_mng, dtype=np.float32)
        if Xg.shape[1] == BTC_INTEL_DIM:
            Xg = Xg[:, list(MANAGE_CLEAN_IDX)]
        yg = np.asarray(y_mng, dtype=np.int64)
        wg = np.asarray(w_mng, dtype=np.float32) if w_mng is not None else np.ones(len(Xg), dtype=np.float32)
        uniq_g, cnt_g = np.unique(yg, return_counts=True)
        n_uniq_g = max(1, len(uniq_g))
        cwg_map = {
            int(c): float(np.clip((len(yg) / (n_uniq_g * max(1, int(cnt)))) ** 0.50, 0.75, 2.0))
            for c, cnt in zip(uniq_g, cnt_g)
        }
        wg_eff = wg * np.array([cwg_map[int(c)] for c in yg], dtype=np.float32)

        min_cm = max(30, min(80, len(Xm) // 220))
        mkt_clf = lgb.LGBMClassifier(
            n_estimators=220,
            max_depth=5,
            num_leaves=23,
            min_child_samples=min_cm,
            learning_rate=0.04,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.72,
            reg_alpha=1.5,
            reg_lambda=5.0,
            class_weight=None,
            random_state=301,
            verbose=-1,
            n_jobs=4,
        )
        mkt_clf.fit(Xm, ym, sample_weight=wm_eff)

        min_cg = max(30, min(80, len(Xg) // 220))
        mng_clf = lgb.LGBMClassifier(
            n_estimators=180,
            max_depth=4,
            num_leaves=15,
            min_child_samples=min_cg,
            learning_rate=0.04,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.55,
            reg_alpha=2.0,
            reg_lambda=6.0,
            class_weight=None,
            random_state=302,
            verbose=-1,
            n_jobs=4,
        )
        mng_clf.fit(Xg, yg, sample_weight=wg_eff)

        fi_m_sub = np.asarray(mkt_clf.booster_.feature_importance(importance_type="gain"), dtype=np.float64)
        fi_m_full = np.zeros(BTC_INTEL_DIM, dtype=np.float64)
        if fi_m_sub.sum() > 0:
            fi_m_sub = fi_m_sub / fi_m_sub.sum()
        else:
            fi_m_sub = np.ones(len(MARKET_ONLY_IDX), dtype=np.float64) / float(len(MARKET_ONLY_IDX))
        for j, orig_idx in enumerate(MARKET_ONLY_IDX):
            fi_m_full[orig_idx] = fi_m_sub[j]

        with self._lock:
            self.market_pb_model = mkt_clf
            self.market_pb_booster = mkt_clf.booster_
            self.market_pb_classes_ = np.asarray(mkt_clf.classes_, dtype=np.int64)
            self.manage_pb_model = mng_clf
            self.manage_pb_booster = mng_clf.booster_
            self.manage_pb_classes_ = np.asarray(mng_clf.classes_, dtype=np.int64)
            self.market_feat_importance = fi_m_full
            self.loaded = True

        return {
            "market_samples": int(len(Xm)),
            "market_classes": [int(c) for c in self.market_pb_classes_],
            "market_top_features": [
                (BTC_INTEL_FEATURES[i], round(float(fi_m_full[i]) * 100.0, 1))
                for i in np.argsort(fi_m_full)[::-1][:8]
            ],
            "manage_samples": int(len(Xg)),
            "manage_classes": [int(c) for c in self.manage_pb_classes_],
        }

    def explain_decision(self, vec34: np.ndarray, top_k: int = 3, use_market_imp: bool = False) -> List[str]:
        """Gyors (<0.02 ms) ok-magyarázat a legaktívabb LightGBM gain-súlyozott jellemzőkből."""
        imp = self.market_feat_importance if (use_market_imp and self.market_pb_booster is not None) else self.feat_importance
        scores = np.abs(vec34.astype(np.float64)) * imp
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [f"{BTC_INTEL_FEATURES[i]}={float(vec34[i]):+.2f}" for i in top_idx]

    def decide(
        self,
        intel: BtcReconIntelSnapshot,
        force_fallback: bool = False,
        doctrine_pressure: Optional[Dict[str, float]] = None,
        sigint: Optional[Dict[str, Any]] = None,
        nn_ob: Optional[Dict[str, Any]] = None,
        now_ts: Optional[float] = None,
        use_hysteresis: bool = True,
    ) -> Dict[str, Any]:
        """<0.2 ms LightGBM Parancsnoki & Önálló Szárnysegéd döntés tőke-, tétlenség-, állóháború-, 30d Mély-L2- és hiszterézis-védelemmel."""
        t0 = time.perf_counter()
        ts_eff = float(now_ts if now_ts is not None else time.time())
        mask = build_btc_doctrine_mask(intel)
        dp = doctrine_pressure or {}
        idle_sec = float(dp.get("idle_sec", 0.0) or 0.0)
        stalemate_sec = float(dp.get("stalemate_sec", 0.0) or 0.0)
        n_open = intel.pilot_n + intel.bot_n
        spread_atr = float(intel.vec34[24])
        net_pnl_atr = float(intel.vec34[30])
        sig_fresh = bool(sigint and sigint.get("fresh"))
        sig_fut60 = float(sigint.get("fut_ret_60s", 0.0) or 0.0) if sig_fresh else 0.0
        sig_cvd15 = float(sigint.get("cvd_15s_btc", 0.0) or 0.0) if sig_fresh else 0.0
        sig_gtrend = float(sigint.get("global_trend_score", 0.0) or 0.0) if sig_fresh else 0.0
        sig_dir = (
            1
            if ((sig_fut60 >= 22.0 and sig_cvd15 >= 4.0) or sig_gtrend >= 0.28)
            else (-1 if ((sig_fut60 <= -22.0 and sig_cvd15 <= -4.0) or sig_gtrend <= -0.28) else 0)
        )
        smc_tcn_conflict = bool(intel.smc_dir != 0 and intel.tcn_dir != 0 and intel.smc_dir == -intel.tcn_dir)

        blitz_trend_dir, blitz_trend_strength, basis_stable = detect_btc_global_trend(intel, sigint, nn_ob=nn_ob)
        slow_pb_dir, slow_pb_eff = detect_btc_slow_trend_pullback(intel, sigint=sigint, nn_ob=nn_ob)
        nn_fresh_d = bool(nn_ob and nn_ob.get("nn_fresh"))
        nn_abs_180 = abs(float(nn_ob.get("nn_edge_180s", 0.0) or 0.0)) if nn_fresh_d else 0.0
        chop_block_idle = bool(
            intel.pilot_n == 0
            and (
                getattr(intel, "chop_hour_active", False)
                or int(getattr(intel, "mh_bar_count", 0) or 0) >= 25
            )
            and blitz_trend_dir == 0
            and slow_pb_dir == 0
            and nn_abs_180 < 0.28
        )
        can_attack_idle = (
            idle_sec >= 20.0
            and n_open == 0
            and intel.autonomous_allowed
            and spread_atr <= 0.55
            and intel.spread <= 45.0
            and (not chop_block_idle)
            and (not smc_tcn_conflict)
        )
        raid_dir = detect_btc_raid_dir(intel, sigint, blitz_trend_dir=blitz_trend_dir, nn_ob=nn_ob)
        strike_wave_dir, pressure_level = detect_btc_pressure_strike(
            intel, sigint=sigint, blitz_trend_dir=blitz_trend_dir, raid_dir=raid_dir, nn_ob=nn_ob,
        )
        raid_side_pl = intel.buy_pl if raid_dir == 1 else (intel.sell_pl if raid_dir == -1 else 0.0)
        raid_allowed = bool(
            raid_dir != 0
            and spread_atr <= 0.55
            and intel.spread <= 45.0
            and (n_open == 0 or raid_side_pl >= -0.15)
        )
        blitz_active = bool(
            blitz_trend_dir != 0
            and intel.autonomous_allowed
            and spread_atr <= 0.55
            and intel.spread <= 45.0
        )
        slow_pb_active = bool(
            slow_pb_dir != 0
            and intel.autonomous_allowed
            and spread_atr <= 0.55
            and intel.spread <= 45.0
        )

        if (n_open == 0 or raid_allowed or blitz_active or slow_pb_active) and intel.autonomous_allowed and spread_atr <= 0.55 and intel.spread <= 45.0:
            if mask[3] == 0.0 and (
                raid_allowed
                or blitz_active
                or slow_pb_active
                or (can_attack_idle and (abs(intel.composite_score) >= 0.08 or sig_dir != 0))
                or (sig_dir != 0 and (intel.composite_score * sig_dir) >= 0.06)
            ):
                mask[3] = 1.0

        with self._lock:
            pb_b = self.pb_booster if (self.loaded and not force_fallback) else None
            pb_cls = self.pb_classes_.copy()
            sig_b = self.sigint_pb_booster if (self.loaded and not force_fallback) else None
            sig_cls = self.sigint_pb_classes_.copy()
            mkt_b = self.market_pb_booster if (self.loaded and not force_fallback) else None
            mkt_cls = self.market_pb_classes_.copy()
            mng_b = self.manage_pb_booster if (self.loaded and not force_fallback) else None
            mng_cls = self.manage_pb_classes_.copy()
            loaded_pb_ref = self._loaded_pb_booster
            p_boosters = dict(self.param_boosters)

        v6_active = bool(
            mkt_b is not None
            and mng_b is not None
            and (pb_b is None or pb_b is loaded_pb_ref)
        )

        if v6_active or pb_b is not None:
            x_row = intel.vec34.reshape(1, -1)
            if v6_active:
                x_mkt = intel.vec34[list(MARKET_ONLY_IDX)].reshape(1, -1)
                raw_m = np.asarray(mkt_b.predict(x_mkt, num_threads=1), dtype=np.float64).reshape(-1)
                mkt_probs = np.zeros(N_PLAYBOOKS, dtype=np.float64)
                if len(raw_m) == len(mkt_cls):
                    for idx_c, cls_id in enumerate(mkt_cls):
                        if 0 <= int(cls_id) < N_PLAYBOOKS:
                            mkt_probs[int(cls_id)] = max(1e-6, float(raw_m[idx_c]))
                if n_open == 0:
                    full_probs = mkt_probs
                else:
                    x_mng = intel.vec34[list(MANAGE_CLEAN_IDX)].reshape(1, -1)
                    raw_g = np.asarray(mng_b.predict(x_mng, num_threads=1), dtype=np.float64).reshape(-1)
                    mng_probs = np.zeros(N_PLAYBOOKS, dtype=np.float64)
                    if len(raw_g) == len(mng_cls):
                        for idx_c, cls_id in enumerate(mng_cls):
                            if 0 <= int(cls_id) < N_PLAYBOOKS:
                                mng_probs[int(cls_id)] = max(1e-6, float(raw_g[idx_c]))
                    full_probs = mng_probs.copy()
                    for c_e in (0, 1, 3):
                        full_probs[c_e] = 0.45 * mkt_probs[c_e] + 0.55 * mng_probs[c_e]
            else:
                raw_p = np.asarray(pb_b.predict(x_row, num_threads=1), dtype=np.float64).reshape(-1)
                base_probs = np.zeros(N_PLAYBOOKS, dtype=np.float64)
                if len(raw_p) == len(pb_cls):
                    for idx_c, cls_id in enumerate(pb_cls):
                        if 0 <= int(cls_id) < N_PLAYBOOKS:
                            base_probs[int(cls_id)] = max(1e-6, float(raw_p[idx_c]))
                elif len(raw_p) == 1:
                    base_probs[1] = float(raw_p[0])
                    base_probs[0] = 1.0 - float(raw_p[0])

                if sig_fresh and sig_b is not None:
                    raw_sp = np.asarray(sig_b.predict(x_row, num_threads=1), dtype=np.float64).reshape(-1)
                    sig_probs = np.zeros(N_PLAYBOOKS, dtype=np.float64)
                    if len(raw_sp) == len(sig_cls):
                        for idx_c, cls_id in enumerate(sig_cls):
                            if 0 <= int(cls_id) < N_PLAYBOOKS:
                                sig_probs[int(cls_id)] = max(1e-6, float(raw_sp[idx_c]))
                    elif len(raw_sp) == 1:
                        sig_probs[1] = float(raw_sp[0])
                        sig_probs[0] = 1.0 - float(raw_sp[0])
                    has_local_engines = (
                        (float(intel.vec34[10]) < 0.90)
                        or (abs(float(intel.vec34[3])) > 0.01)
                        or (abs(float(intel.vec34[8])) > 0.01)
                    )
                    if has_local_engines:
                        full_probs = 0.45 * base_probs + 0.55 * sig_probs
                    else:
                        full_probs = sig_probs
                else:
                    full_probs = base_probs

            masked_probs = full_probs * mask
            # BLITZ_TREND globális trend-hullám: szoros prioritás BLITZ_SPEARHEAD / PURSUIT_EXPLOIT-ra
            if blitz_active:
                if masked_probs[0] > 0.0:
                    masked_probs[0] *= (0.25 if v6_active else 0.15)
                if mask[3] > 0.0:
                    masked_probs[3] += (0.35 if v6_active else 0.65)
                if mask[4] > 0.0 and net_pnl_atr >= 0.30:
                    masked_probs[4] += 0.35
            # Rajtaütés / áttörés (v6-ban a tiszta 51d MarketHead dönt üres harctéren, NEM mikro-raid override!)
            if raid_allowed and mask[3] > 0.0 and (not v6_active):
                if masked_probs[0] > 0.0:
                    masked_probs[0] *= 0.20
                masked_probs[3] += 0.55
            if slow_pb_active and mask[3] > 0.0:
                if v6_active:
                    if intel.smc_dir == slow_pb_dir and intel.tcn_dir != -slow_pb_dir:
                        masked_probs[3] += 0.15
                else:
                    if masked_probs[0] > 0.0:
                        masked_probs[0] *= 0.20
                    masked_probs[3] += 0.60
            # SMC vs TRA-TCN ellentét védelem: üres harctéren erős AZINCOURT_HOLD preferencia
            if v6_active and smc_tcn_conflict and n_open == 0 and (not blitz_active):
                masked_probs[3] *= 0.25
                masked_probs[1] *= 0.65
                if mask[0] > 0.0:
                    masked_probs[0] += 0.35
            # SIGINT előjel-ébresztés üres harctéren
            if sig_dir != 0 and (intel.composite_score * sig_dir) >= 0.06 and n_open == 0 and (not intel.hmm_shock_against):
                if (not v6_active) or (intel.smc_dir == sig_dir and intel.tcn_dir != -sig_dir):
                    if masked_probs[0] > 0.0:
                        masked_probs[0] *= (0.65 if v6_active else 0.45)
                    if mask[1] > 0.0:
                        masked_probs[1] += (0.12 if v6_active else 0.22)
                    if mask[3] > 0.0:
                        masked_probs[3] += (0.15 if v6_active else 0.25)

            # Anti-tétlenség nyomás: ne ragadjon AZINCOURT_HOLD-ban, ha valóban tiszta a terep
            if v6_active:
                if (
                    can_attack_idle
                    and idle_sec >= 45.0
                    and abs(intel.composite_score) >= 0.16
                    and (not smc_tcn_conflict)
                    and masked_probs[0] > 0.0
                ):
                    idle_boost = min(2.0, (idle_sec - 30.0) / 30.0)
                    masked_probs[0] *= max(0.35, math.exp(-(idle_sec - 45.0) / 45.0))
                    if mask[1] > 0.0:
                        masked_probs[1] += 0.12 * idle_boost
                    if mask[3] > 0.0 and (intel.signal_dir != 0 or sig_dir != 0):
                        masked_probs[3] += 0.15 * idle_boost
            elif can_attack_idle and masked_probs[0] > 0.0:
                decay = max(0.02, math.exp(-(idle_sec - 15.0) / 12.0))
                masked_probs[0] *= decay
                idle_boost = min(3.5, idle_sec / 20.0)
                if mask[1] > 0.0:
                    masked_probs[1] += 0.28 * idle_boost
                if mask[3] > 0.0:
                    if intel.signal_dir != 0 or sig_dir != 0 or abs(intel.composite_score) >= 0.08:
                        masked_probs[3] += 0.32 * idle_boost

            # Anti-állóháború nyomás: megrekedt nyitott pozícióknál szárnyvédő / kiürítő átrendezés
            if stalemate_sec >= 120.0 and n_open > 0:
                masked_probs[0] *= 0.25
                stale_boost = min(2.5, (stalemate_sec - 90.0) / 60.0)
                if net_pnl_atr > -1.0 and mask[2] > 0.0:
                    masked_probs[2] += 0.16 * stale_boost
                if net_pnl_atr <= -0.8 and mask[5] > 0.0:
                    masked_probs[5] += 0.18 * stale_boost

            s_p = float(masked_probs.sum())
            if s_p <= 1e-9:
                masked_probs = mask / max(1.0, float(mask.sum()))
            else:
                masked_probs = masked_probs / s_p

            pb_id = int(np.argmax(masked_probs))
            raw_pb_id = int(pb_id)
            probs_list = [round(float(p), 4) for p in masked_probs]
            conf = float(masked_probs[pb_id])

            params_out: Dict[str, float] = {}
            for pname in PARAM_NAMES:
                lo, hi = PARAM_BOUNDS[pname]
                reg_b = p_boosters.get(pname)
                if reg_b is not None:
                    val = float(np.asarray(reg_b.predict(x_row, num_threads=1)).reshape(-1)[0])
                    params_out[pname] = float(max(lo, min(hi, val)))
                else:
                    params_out[pname] = 0.5 * (lo + hi)
            source = "fa_lgbm"
        else:
            pb_id, params_out = _fallback_doctrine_decision(intel, mask)
            if blitz_active:
                if mask[4] > 0.0 and net_pnl_atr >= 0.45 and intel.tot_pl >= 0.60:
                    pb_id = 4
                elif mask[3] > 0.0:
                    pb_id = 3
            elif raid_allowed and mask[3] > 0.0:
                pb_id = 3
            elif slow_pb_active and mask[3] > 0.0:
                pb_id = 3
            elif pb_id == 0 and can_attack_idle and mask[1] > 0.0:
                pb_id = 1
            elif stalemate_sec >= 120.0 and n_open > 0 and pb_id == 0:
                if net_pnl_atr <= -0.8 and mask[5] > 0.0:
                    pb_id = 5
                elif mask[2] > 0.0:
                    pb_id = 2
            probs_list = [1.0 if i == pb_id else 0.0 for i in range(N_PLAYBOOKS)]
            conf = 1.0
            source = "doctrine_rule"
            raw_pb_id = int(pb_id)

        # Szárnysegéd irány-prioritás + SIGINT / anti-tétlenség irány-kiválasztás
        cmd_dir = intel.pilot_dir if (intel.wingman_mode and intel.pilot_dir != 0) else intel.signal_dir
        if pb_id == 4 and cmd_dir == 0 and n_open > 0 and (not intel.hmm_shock_against):
            _dom_d = 1 if intel.buy_lots > intel.sell_lots + 1e-6 else (-1 if intel.sell_lots > intel.buy_lots + 1e-6 else 0)
            _dom_pl = intel.buy_pl if _dom_d == 1 else (intel.sell_pl if _dom_d == -1 else 0.0)
            if _dom_d != 0 and _dom_pl > 0.0 and (blitz_trend_dir == 0 or blitz_trend_dir == _dom_d):
                cmd_dir = _dom_d
        if cmd_dir == 0 and pb_id in (1, 2, 3) and not (v6_active and smc_tcn_conflict and n_open == 0):
            mtf_d = float(intel.vec34[11])
            box_p = float(intel.vec34[0])
            if (
                sig_dir != 0
                and (intel.composite_score * sig_dir >= 0.0)
                and (intel.smc_dir != -sig_dir or intel.composite_score * sig_dir >= 0.12)
            ):
                cmd_dir = sig_dir
            elif idle_sec >= 20.0:
                cand_idle = 0
                if abs(intel.composite_score) >= 0.05:
                    cand_idle = 1 if intel.composite_score > 0.0 else -1
                elif abs(mtf_d) >= 0.05:
                    cand_idle = 1 if mtf_d > 0.0 else -1
                elif abs(box_p) >= 0.05:
                    cand_idle = -1 if box_p > 0.0 else 1
                else:
                    cand_idle = 1 if intel.cur_v >= 0.0 else -1
                if intel.smc_dir != 0 and cand_idle == -intel.smc_dir and (intel.composite_score * cand_idle) < 0.12:
                    if (mtf_d * intel.smc_dir) >= -0.35 and (intel.composite_score * intel.smc_dir) >= 0.0:
                        cmd_dir = intel.smc_dir
                    else:
                        cmd_dir = 0
                else:
                    cmd_dir = cand_idle
        if blitz_active and not (intel.wingman_mode and intel.pilot_dir != 0):
            cmd_dir = blitz_trend_dir
            params_out["trap_units"] = 0.0
            params_out["target_units"] = max(float(params_out.get("target_units", 3.0)), 5.0)
            params_out["same_pend_units"] = max(float(params_out.get("same_pend_units", 1.0)), 2.0)
            params_out["trail_patience"] = max(float(params_out.get("trail_patience", 0.55)), 0.78)
        elif raid_allowed and not (intel.wingman_mode and intel.pilot_dir != 0):
            cmd_dir = raid_dir
            params_out["target_units"] = max(float(params_out.get("target_units", 2.0)), 3.5)
            params_out["same_pend_units"] = max(float(params_out.get("same_pend_units", 1.0)), 2.0)
            params_out["trail_patience"] = max(float(params_out.get("trail_patience", 0.55)), 0.70)
        elif slow_pb_active and not (intel.wingman_mode and intel.pilot_dir != 0):
            cmd_dir = slow_pb_dir
            params_out["trap_units"] = 0.0
            params_out["trail_patience"] = max(float(params_out.get("trail_patience", 0.55)), 0.78)
        if blitz_trend_dir != 0:
            params_out["trap_units"] = 0.0
        if pressure_level >= 1 and not (intel.wingman_mode and intel.pilot_dir == -strike_wave_dir):
            params_out["target_units"] = max(float(params_out.get("target_units", 2.0)), 5.0 if pressure_level >= 2 else 4.0)
            req_pend_p = (5.0 if (blitz_active and pressure_level >= 2) else (4.0 if pressure_level >= 2 else 3.0))
            params_out["same_pend_units"] = max(float(params_out.get("same_pend_units", 1.0)), req_pend_p)
        if can_attack_idle and pb_id in (1, 3):
            params_out["target_units"] = max(1.5, float(params_out.get("target_units", 1.5)))
            params_out["same_pend_units"] = max(1.0, float(params_out.get("same_pend_units", 1.0)))

        # Gentle 6s Tie-Breaker (kizárólag a <6% mikro-zaj ugrálást fogja meg 6 mp-ig; sürgős/védelmi átállást SOHA nem késleltet!)
        hysteresis_held = False
        boundary_crossed = (self._last_n_open >= 0) and ((self._last_n_open == 0) != (n_open == 0))
        replay_reset = (
            self._last_pb_id < 0
            or ts_eff < self._last_pb_ts
            or (ts_eff - self._last_pb_ts) > 120.0
        )
        prev_illegal = (self._last_pb_id >= 0) and (mask[self._last_pb_id] <= 0.0)
        emergency_bypass = bool(
            (not use_hysteresis)
            or force_fallback
            or replay_reset
            or boundary_crossed
            or prev_illegal
            or intel.hmm_shock_against
            or blitz_trend_dir != 0
            or ((not v6_active) and raid_dir != 0)
            or pressure_level >= 1
            or raw_pb_id in (4, 5)
        )
        if emergency_bypass or raw_pb_id == self._last_pb_id:
            pb_id = raw_pb_id
            if self._last_pb_id < 0 or replay_reset or pb_id != self._last_pb_id:
                if self._last_pb_id >= 0 and pb_id != self._last_pb_id:
                    self._pb_switches += 1
                self._last_pb_id = pb_id
                self._last_pb_ts = ts_eff
        else:
            dwell_elapsed = ts_eff - self._last_pb_ts
            prob_diff = float(probs_list[raw_pb_id] - probs_list[self._last_pb_id])
            if dwell_elapsed < 6.0 and prob_diff < 0.06:
                pb_id = self._last_pb_id
                hysteresis_held = True
            else:
                pb_id = raw_pb_id
                self._last_pb_id = pb_id
                self._last_pb_ts = ts_eff
                self._pb_switches += 1
        self._last_n_open = int(n_open)
        conf = float(probs_list[pb_id]) if source != "doctrine_rule" else 1.0

        reasons = self.explain_decision(intel.vec34, top_k=3, use_market_imp=(n_open == 0 and v6_active))
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return {
            "playbook_id": int(pb_id),
            "playbook": DOCTRINE_PLAYBOOKS[int(pb_id)],
            "raw_playbook": DOCTRINE_PLAYBOOKS[int(raw_pb_id)],
            "hysteresis_held": bool(hysteresis_held),
            "dwell_sec": round(max(0.0, ts_eff - self._last_pb_ts), 1),
            "pb_switches": int(self._pb_switches),
            "probs": probs_list,
            "confidence": round(conf, 3),
            "cmd_dir": int(cmd_dir),
            "raid_dir": int(raid_dir),
            "strike_wave_dir": int(strike_wave_dir),
            "pressure_level": int(pressure_level),
            "blitz_trend_dir": int(blitz_trend_dir),
            "blitz_trend_strength": float(blitz_trend_strength),
            "basis_stable": bool(basis_stable),
            "slow_trend_dir": int(getattr(intel, "slow_trend_dir", 0) or 0),
            "slow_pb_dir": int(slow_pb_dir),
            "slow_pb_eff": float(slow_pb_eff),
            "mh_eff_60m": round(float(getattr(intel, "mh_eff_60m", 0.0) or 0.0), 3),
            "mh_eff_30m": round(float(getattr(intel, "mh_eff_30m", 0.0) or 0.0), 3),
            "chop_hour_active": bool(getattr(intel, "chop_hour_active", False)),
            "mode": intel.mode_str,
            "target_units": round(float(params_out["target_units"]), 2),
            "trap_units": int(round(float(params_out["trap_units"]))),
            "same_pend_units": int(round(float(params_out["same_pend_units"]))),
            "dist_atr_mult": round(float(params_out["dist_atr_mult"]), 3),
            "trail_patience": round(float(params_out["trail_patience"]), 3),
            "reasons": reasons,
            "source": source,
            "latency_ms": lat_ms,
        }

    def save_anchor(
        self,
        X: np.ndarray,
        y_pb: np.ndarray,
        y_params: np.ndarray,
        sample_weights: np.ndarray,
        max_rows: int = 3600,
    ):
        """Elment egy kiegyensúlyozott 50/50 horgony-halmazt az online újratanításhoz (katasztrofális felejtés ellen)."""
        if not self.anchor_path or len(X) == 0:
            return
        os.makedirs(os.path.dirname(self.anchor_path), exist_ok=True)
        rng = np.random.default_rng(42)
        if len(X) > max_rows:
            # Osztályonként arányos mintavétel
            idx_keep = []
            per_cls = max(50, max_rows // N_PLAYBOOKS)
            for c in range(N_PLAYBOOKS):
                c_idx = np.where(y_pb == c)[0]
                if len(c_idx) > per_cls:
                    c_idx = rng.choice(c_idx, size=per_cls, replace=False)
                idx_keep.append(c_idx)
            sel = np.sort(np.concatenate(idx_keep))[:max_rows]
        else:
            sel = np.arange(len(X))
        np.savez_compressed(
            self.anchor_path,
            X=np.asarray(X[sel], dtype=np.float32),
            y_pb=np.asarray(y_pb[sel], dtype=np.int64),
            y_params=np.asarray(y_params[sel], dtype=np.float32),
            weights=np.asarray(sample_weights[sel], dtype=np.float32),
        )

    def maybe_retrain_online(
        self,
        experience_rows: List[Dict[str, Any]],
        min_samples: int = 60,
        allow_online_overwrite: bool = False,
    ) -> bool:
        """Háttérszálon futó újratanítás (alapból védve az autokorrelált live-túlírás ellen!)."""
        if not allow_online_overwrite:
            return False
        dim_rows = [
            r for r in experience_rows[-4096:]
            if isinstance(r, dict) and isinstance(r.get("obs34"), list) and len(r["obs34"]) == BTC_INTEL_DIM
        ]
        n = len(dim_rows)
        if n < min_samples or self._retrain_busy or (n - self._last_retrain_samples) < 10:
            return False

        self._retrain_busy = True
        rows_copy = list(dim_rows)

        def _worker():
            try:
                X_live = np.array([r["obs34"] for r in rows_copy], dtype=np.float32)
                y_live = np.array([int(r["y_pb"]) for r in rows_copy], dtype=np.int64)
                p_live = np.array([r["y_params"] for r in rows_copy], dtype=np.float32)
                w_live = np.array([float(r.get("weight", 1.0)) for r in rows_copy], dtype=np.float32)
                if len(np.unique(y_live)) < 2:
                    return

                # Kronologikus 80/20 élő validáció embargóval a határon
                sp = int(len(X_live) * 0.80)
                embargo = min(10, max(3, len(X_live) // 12))
                if sp < 36 or (len(X_live) - (sp + embargo)) < 8:
                    return
                X_l_tr, y_l_tr, p_l_tr, w_l_tr = X_live[:sp], y_live[:sp], p_live[:sp], w_live[:sp]
                X_va, y_va = X_live[sp + embargo :], y_live[sp + embargo :]

                # 50% Horgony + 50% Élő keverés ha létezik dimenzió-egyező horgony
                has_valid_anc = False
                if self.anchor_path and os.path.exists(self.anchor_path):
                    anc = np.load(self.anchor_path)
                    if anc["X"].ndim == 2 and anc["X"].shape[1] == BTC_INTEL_DIM:
                        has_valid_anc = True
                if has_valid_anc:
                    rng = np.random.default_rng(int(time.time()) % 100000)
                    n_anc_take = min(len(anc["X"]), max(len(X_l_tr), 300))
                    a_idx = rng.choice(len(anc["X"]), size=n_anc_take, replace=False)
                    X_tr = np.concatenate([anc["X"][a_idx], X_l_tr], axis=0)
                    y_tr = np.concatenate([anc["y_pb"][a_idx], y_l_tr], axis=0)
                    p_tr = np.concatenate([anc["y_params"][a_idx], p_l_tr], axis=0)
                    # Ha kevesebb az élő sor, arányosan súlyozzuk fel, hogy tényleg 50/50 legyen a hatás
                    live_boost = max(1.0, float(n_anc_take) / max(1.0, float(len(X_l_tr))))
                    w_tr = np.concatenate([anc["weights"][a_idx], w_l_tr * min(4.0, live_boost)], axis=0)
                else:
                    X_tr, y_tr, p_tr, w_tr = X_l_tr, y_l_tr, p_l_tr, w_l_tr

                cand = BtcFaLgbmCommander(
                    model_path=self.model_path,
                    playbook_txt_path=self.playbook_txt_path,
                    anchor_path=self.anchor_path,
                )
                cand.fit_from_arrays(X_tr, y_tr, p_tr, w_tr)

                new_preds = cand.pb_model.predict(X_va)
                new_acc = float(np.mean(new_preds == y_va))

                old_acc = 0.0
                with self._lock:
                    if self.pb_model is not None:
                        old_preds = self.pb_model.predict(X_va)
                        old_acc = float(np.mean(old_preds == y_va))

                if old_acc == 0.0 or new_acc >= (old_acc - 0.02):
                    # Végleges frissítés: 50% horgony + teljes élő készlet
                    if has_valid_anc:
                        anc = np.load(self.anchor_path)
                        rng = np.random.default_rng(int(time.time()) % 100000)
                        n_anc_full = min(len(anc["X"]), max(len(X_live), 300))
                        a_idx_f = rng.choice(len(anc["X"]), size=n_anc_full, replace=False)
                        X_full = np.concatenate([anc["X"][a_idx_f], X_live], axis=0)
                        y_full = np.concatenate([anc["y_pb"][a_idx_f], y_live], axis=0)
                        p_full = np.concatenate([anc["y_params"][a_idx_f], p_live], axis=0)
                        lb_f = max(1.0, float(n_anc_full) / max(1.0, float(len(X_live))))
                        w_full = np.concatenate([anc["weights"][a_idx_f], w_live * min(4.0, lb_f)], axis=0)
                    else:
                        X_full, y_full, p_full, w_full = X_live, y_live, p_live, w_live

                    self.fit_from_arrays(
                        X_full,
                        y_full,
                        p_full,
                        w_full,
                        train_meta={"oos_acc": round(new_acc, 4), "n_live": len(X_live), "n_mix": len(X_full)},
                    )
                    self.live_updates += 1
                    self._last_retrain_samples = len(rows_copy)
                    self.save()
            except Exception:
                pass
            finally:
                self._retrain_busy = False

        threading.Thread(target=_worker, daemon=True).start()
        return True
