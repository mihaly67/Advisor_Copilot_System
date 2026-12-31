#!/usr/bin/env python3
"""
wingman_live_runner.py — ACADEMY-05: Wingman Academy Live Runner (BTCUSD).

Modes:
  - paper        (👁️ Papír):        ZMQ SUB 5557 ONLY (never creates PUSH 5558), virtual ledger + live compass.
  - demo_exam    (🧪 Demo Vizsga):  Autonomous 0.01 BTC demo exam (5m anchor + 2m/3m compass + 0.25*ATR pullback
                                     + Chop-Gated Pattern A/B + Pattern C -$70@120s + GuerrillaHardGuard).
  - demo_wingman (🛡️ Demo Wingman): NO autonomous first leg! Manual pilot positions are SACRED
                                     (manual_positions_closed_by_wingman == 0 strictly).
                                     Assists manual BTC entries with capped support/A/B (chop-gated!)
                                     + Pattern C advisory alert.

Safety invariants:
  - Strictly BTCUSD only; refuses non-BTC symbols.
  - Uses separate kill-switch file/env (`WINGMAN_ACADEMY_DISABLED=1`).
  - Adopts ONLY newly opened tickets matching Wingman's own market commands within 15s.
  - Sends `CLOSE_POS|<tk>` ONLY for tickets in `owned_tickets`.
  - Never sends `CEASE_FIRE`, never modifies/closes manual positions.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TRA_TCN_DISABLED", "1")

import numpy as np
import pandas as pd
import torch

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v8_rl.alpha_lab.stage1_timeframe_physics import compute_atr14
from btc_v8_rl.hmm_v2 import CausalForwardHMMv2
from btc_v9_guerrilla.guard import GuardConfig, GuerrillaHardGuard
from btc_v9_guerrilla.live_runner import DEFAULT_HISTORY_INIT, load_history_init_5m

from wingman_academy import BAR_SEC, HORIZONS_ALL, LOT_SIZE, MODELS_DIR
from wingman_academy.data_5m_1m import build_price_features_causal, filter_hmm_7col
from wingman_academy.hybrid_pajzs_legzsak import (
    HybridShieldAirbagManager,
    extract_hud_pendings,
    translate_ea_wire_commands,
)
from wingman_academy.lab_j_radar_4th_pillar_benchmark import (
    PatchITransformer,
    SEQ_1M_LEN,
    build_1m_seq_batch_nb,
)
from wingman_academy.smc_short_horizon import add_v2_interaction_features, build_causal_smc_features
from wingman_academy.tcn_multi_horizon import SEQ_LEN, build_extra_v3_features, build_tcn_model
from wingman_academy.tremor_doji import compute_tremor_doji_snapshot
from wingman_academy.live_tactics_15s import (
    LiveTacticalController15s,
    VALID_TACTICS,
    read_tactic_override,
)

STATUS_PATH = Path("/data/LGBM_copilot/state/wingman_academy_status.json")
ACADEMY_RADAR_BRIDGE_PATH = Path("/data/LGBM_copilot/state/academy_radar_live_BTCUSD.json")
DEMO_STATE_PATH = Path("/data/LGBM_copilot/state/wingman_academy_demo_state.json")
SIGNALS_LOG_PATH = Path("/data/LGBM_copilot/logs/wingman_academy_signals.jsonl")
TRADES_LOG_PATH = Path("/data/LGBM_copilot/logs/wingman_academy_trades.jsonl")
KILLSWITCH_PATH = "/data/LGBM_copilot/state/wingman_academy_killswitch"

CHOP_ER20_MIN = 0.28
CHOP_MAX_SPREAD_USD = 10.0
MAX_TOTAL_RISK_USD = 1.80
PAT_A_TRIG_PTS = 40.0
PAT_A_MAX_SEC = 60
PAT_B_DIP_PTS = 25.0
PAT_B_REC_PTS = 0.0
PAT_B_DIP_MAX_SEC = 120
PAT_B_REC_MAX_SEC = 180
PAT_C_CUT_SEC = 120
PAT_C_CUT_PTS = 70.0
PB_ATR_K = 0.25
PB_MIN_PTS = 15.0
PB_MAX_PTS = 60.0
PB_WAIT_SEC = 120

logger = logging.getLogger("wingman_academy")


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _append_jsonl(path: Path, rec: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def _is_btc_symbol(sym: str) -> bool:
    s = str(sym or "").upper()
    return "BTC" in s or "BITCOIN" in s


# ---------------------------------------------------------------------------
# Pure Testable Chop Gate (HARD-BLOCKS Pattern A/B in Choppy Markets!)
# ---------------------------------------------------------------------------
@dataclass
class ChopGateDecision:
    chop_blocked: bool
    ab_allowed: bool
    reasons: List[str]
    banner: str


def evaluate_chop_gate(
    er_20: float,
    mfe5_pred: float,
    q_mfe_run: float,
    is_shock: bool,
    spread_usd: float,
) -> ChopGateDecision:
    """
    User-mandated safety gate from LAB-D:
      In choppy markets, Pattern A (confirm add-on) & Pattern B (dip-reclaim add-on)
      LOSE money (-$17 to -$27 vs 1 unit -$1.69) due to 2-3x spread + tight stop whipsaw.
      Hard-block A/B whenever ANY chop/risk condition fires!
    """
    reasons: List[str] = []
    if float(er_20) < CHOP_ER20_MIN:
        reasons.append(f"LOW_ER20({er_20:.2f}<{CHOP_ER20_MIN})")
    if float(mfe5_pred) < float(q_mfe_run):
        reasons.append(f"LOW_MFE5({mfe5_pred:.2f}<{q_mfe_run:.2f})")
    if bool(is_shock):
        reasons.append("HMM_SHOCK")
    if float(spread_usd) > CHOP_MAX_SPREAD_USD:
        reasons.append(f"WIDE_SPREAD(${spread_usd:.2f}>${CHOP_MAX_SPREAD_USD:.0f})")

    if reasons:
        return ChopGateDecision(
            chop_blocked=True,
            ab_allowed=False,
            reasons=reasons,
            banner="⚠️ CSAPKODÓ PIAC — A/B ráépítés TILTÓDVA",
        )
    return ChopGateDecision(
        chop_blocked=False,
        ab_allowed=True,
        reasons=[],
        banner="🟢 LENDÜLET — A/B ráépítés ENGEDVE (hátvéd <=$1.80)",
    )


def compute_pullback_pts(atr_5m: float) -> float:
    return float(max(PB_MIN_PTS, min(PB_MAX_PTS, PB_ATR_K * float(atr_5m))))


# ---------------------------------------------------------------------------
# Pure Testable Position State Manager (Pattern A / B / C + Sacred Manual Guard)
# ---------------------------------------------------------------------------
@dataclass
class WingmanLeg:
    book: str
    side: int                # +1 BUY, -1 SELL
    entry_ts: float
    entry_px: float
    lot_size: float
    atr: float
    stop_px: float
    tp_px: float
    max_hold_sec: int
    has_addon: bool = False
    addon_type: str = ""     # "A_CONFIRM" | "B_RECLAIM" | "SUPPORT_PB"
    addon_px: float = 0.0
    seen_dip: bool = False
    dip_ext_px: float = 0.0
    pat_c_checked: bool = False
    peak_move_pts: float = 0.0
    is_momentum: bool = False
    tactic_action: int = 0          # 0=classic 5m, 1=EARLY_HARVEST, 2=MCTS_EXIT, 3=RAID_2LEG
    peak_basket_usd: float = -999.0
    min_move_pts: float = 0.0
    stop_basket_usd: float = -0.95

    def pnl_usd(self, exit_px: float) -> float:
        pts = (exit_px - self.entry_px) * self.side
        if self.has_addon:
            pts += (exit_px - self.addon_px) * self.side
        return round(pts * self.lot_size, 4)


class AcademyPositionManager:
    """Evaluates Pattern A (confirm), Pattern B (dip-reclaim), Pattern C (-$70@120s), and exits."""

    def __init__(self, lot_size: float = LOT_SIZE, max_total_risk_usd: float = MAX_TOTAL_RISK_USD) -> None:
        self.lot_size = float(lot_size)
        self.max_total_risk_usd = float(max_total_risk_usd)
        self.manual_positions_closed_by_wingman: int = 0  # INVARIANT: strictly 0!

    def evaluate_own_leg(
        self,
        leg: WingmanLeg,
        bid: float,
        ask: float,
        now_ts: float,
        chop_gate: ChopGateDecision,
    ) -> Dict[str, Any]:
        """Returns action dict: {'action': 'NONE'|'CLOSE'|'ADD_ON', ...} for Wingman's OWN leg ONLY."""
        elapsed = float(now_ts) - leg.entry_ts
        exit_px = bid if leg.side == 1 else ask
        move_pts = (exit_px - leg.entry_px) * leg.side

        # 1. Pessimistic SL strictly before TP
        if (exit_px - leg.stop_px) * leg.side <= 0.0:
            return {"action": "CLOSE", "reason": "REAR_GUARD_SL", "exit_px": exit_px}

        # 2. TP check
        if (exit_px - leg.tp_px) * leg.side >= 0.0:
            return {"action": "CLOSE", "reason": "TP", "exit_px": exit_px}

        if move_pts > leg.peak_move_pts:
            leg.peak_move_pts = move_pts

        # 3. Track adverse dip for Pattern B (strictly causal)
        if (not leg.seen_dip) and elapsed <= PAT_B_DIP_MAX_SEC and move_pts <= -PAT_B_DIP_PTS:
            leg.seen_dip = True
            leg.dip_ext_px = exit_px
        elif leg.seen_dip and (exit_px - leg.dip_ext_px) * leg.side < 0.0:
            leg.dip_ext_px = exit_px

        # 4. Chop-Gated Pattern A / B early add-on (max 1 extra unit = 2 legs total!)
        if (not leg.has_addon) and chop_gate.ab_allowed:
            trig_a = (not leg.seen_dip) and elapsed <= PAT_A_MAX_SEC and move_pts >= PAT_A_TRIG_PTS
            trig_b = leg.seen_dip and elapsed <= PAT_B_REC_MAX_SEC and move_pts >= PAT_B_REC_PTS
            if trig_a or trig_b:
                add_px = ask if leg.side == 1 else bid
                avg_ent = 0.5 * (leg.entry_px + add_px)
                cap_pts_per_u = (self.max_total_risk_usd / self.lot_size) / 2.0
                cand_cap = avg_ent - leg.side * cap_pts_per_u
                if trig_b:
                    cand_dip = leg.dip_ext_px - leg.side * 15.0
                    cand = cand_cap if (cand_cap - cand_dip) * leg.side > 0.0 else cand_dip
                    atype = "B_RECLAIM"
                else:
                    cand = cand_cap
                    atype = "A_CONFIRM"
                new_stop = cand if (cand - leg.stop_px) * leg.side > 0.0 else leg.stop_px
                return {
                    "action": "ADD_ON",
                    "addon_type": atype,
                    "addon_px": add_px,
                    "new_stop_px": new_stop,
                }

        # 5. Pattern C: early wrong-way invalidation cut (-$70 @ 120s, single check!)
        if (not leg.has_addon) and (not leg.pat_c_checked) and elapsed >= PAT_C_CUT_SEC:
            leg.pat_c_checked = True
            if move_pts <= -PAT_C_CUT_PTS:
                return {"action": "CLOSE", "reason": "PAT_C_EARLY_CUT", "exit_px": exit_px}

        # 6. Hard timeout
        if elapsed >= leg.max_hold_sec:
            return {"action": "CLOSE", "reason": "TIMEOUT", "exit_px": exit_px}

        return {"action": "NONE"}

    def evaluate_manual_ticket_advisory(
        self,
        manual_side: int,
        manual_entry_px: float,
        manual_open_ts: float,
        bid: float,
        ask: float,
        now_ts: float,
    ) -> str:
        """Purely advisory warning for sacred manual position — NEVER emits CLOSE!"""
        elapsed = float(now_ts) - float(manual_open_ts)
        mark_px = bid if manual_side == 1 else ask
        move_pts = (mark_px - manual_entry_px) * manual_side
        if elapsed >= PAT_C_CUT_SEC and move_pts <= -PAT_C_CUT_PTS:
            return f"⚠️ ROSSZ IRÁNY (2p {move_pts:+.0f} pt)"
        return ""


# ---------------------------------------------------------------------------
# Fast Causal Multi-TF Ring Buffer (5m anchor + 3m & 2m compass)
# ---------------------------------------------------------------------------
def _aggregate_m1_df_to_tf(df_m1: pd.DataFrame, bar_sec: int, max_bars: int = 1000) -> pd.DataFrame:
    if df_m1 is None or df_m1.empty:
        return pd.DataFrame(columns=["dt", "ts", "year", "open", "high", "low", "close"])
    ts = df_m1["ts"].to_numpy(dtype=np.int64)
    bucket = (ts // int(bar_sec)) * int(bar_sec)
    ch = np.flatnonzero(np.diff(bucket) != 0) + 1
    starts = np.concatenate(([0], ch))
    ends = np.concatenate((ch, [len(ts)]))
    bts = bucket[starts]
    out = pd.DataFrame({
        "ts": bts.astype(np.int64),
        "open": df_m1["open"].to_numpy(dtype=np.float64)[starts],
        "high": np.maximum.reduceat(df_m1["high"].to_numpy(dtype=np.float64), starts),
        "low": np.minimum.reduceat(df_m1["low"].to_numpy(dtype=np.float64), starts),
        "close": df_m1["close"].to_numpy(dtype=np.float64)[ends - 1],
    }).tail(max_bars).reset_index(drop=True)
    out["dt"] = pd.to_datetime(out["ts"], unit="s", utc=True)
    out["year"] = out["dt"].dt.year.astype(np.int32)
    return out[["dt", "ts", "year", "open", "high", "low", "close"]]


def _load_history_init_m1(path: str, max_bars: int = 4000) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return pd.DataFrame(columns=["dt", "ts", "year", "open", "high", "low", "close"])
    df = pd.read_csv(p, usecols=["time", "open", "high", "low", "close"])
    if df.empty:
        return pd.DataFrame(columns=["dt", "ts", "year", "open", "high", "low", "close"])
    ref_now = int(time.time())
    last_mt5 = int(df["time"].max())
    est = max(-12, min(12, int(round((last_mt5 - ref_now) / 3600.0))))
    ts_utc = df["time"].astype("int64") - est * 3600
    df = df.assign(ts=ts_utc).sort_values("ts").drop_duplicates("ts", keep="last")
    df = df[df["ts"] <= ref_now + 60].tail(max_bars).reset_index(drop=True)
    df["dt"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    df["year"] = df["dt"].dt.year.astype(np.int32)
    return df[["dt", "ts", "year", "open", "high", "low", "close"]]


def _fast_tf_bias(df_tf: pd.DataFrame) -> Dict[str, Any]:
    """Strictly causal fast reaction compass (2m/3m) from EMA8/EMA20 slope + efficiency."""
    if df_tf is None or len(df_tf) < 30:
        return {"dir": 0, "er": 0.0, "ret_atr": 0.0, "label": "—"}
    c = df_tf["close"].to_numpy(dtype=np.float64)
    h = df_tf["high"].to_numpy(dtype=np.float64)
    l = df_tf["low"].to_numpy(dtype=np.float64)
    atr = float(compute_atr14(h, l, c)[-1])
    s_c = pd.Series(c)
    e8 = float(s_c.ewm(span=8, adjust=False).mean().iloc[-1])
    e20 = float(s_c.ewm(span=20, adjust=False).mean().iloc[-1])
    ret1 = (c[-1] - c[-2]) / max(atr, 1e-6)
    net = abs(c[-1] - c[-11])
    path = float(np.abs(np.diff(c[-11:])).sum())
    er = net / max(path, 1e-6)
    d = 1 if (c[-1] > e8 and e8 > e20 and ret1 > -0.3) else (-1 if (c[-1] < e8 and e8 < e20 and ret1 < 0.3) else 0)
    lbl = "UP" if d == 1 else ("DN" if d == -1 else "FLAT")
    return {"dir": d, "er": round(er, 3), "ret_atr": round(ret1, 3), "label": lbl}


# ---------------------------------------------------------------------------
# Live Runner
# ---------------------------------------------------------------------------
class WingmanAcademyRunner:
    def __init__(
        self,
        *,
        mode: str = "paper",
        symbol: str = "BTCUSD",
        sub_port: int = 5557,
        push_port: int = 5558,
        status_path: Path = STATUS_PATH,
        demo_state_path: Path = DEMO_STATE_PATH,
        signals_log_path: Path = SIGNALS_LOG_PATH,
        trades_log_path: Path = TRADES_LOG_PATH,
        push_sock: Any = None,
        max_session_loss_usd: Optional[float] = None,
        shield_mode: str = "hybrid",
        tactic: str = "cfr_grpo_auto",
    ) -> None:
        if mode not in ("paper", "demo_exam", "demo_wingman"):
            raise ValueError(f"Unsupported mode={mode!r}")
        if not _is_btc_symbol(symbol):
            raise ValueError(f"Wingman Academy is strictly BTCUSD-only, refused {symbol!r}")

        self.mode = mode
        self.symbol = symbol.upper()
        self.sub_port = int(sub_port)
        self.push_port = int(push_port)
        self.push_sock = push_sock if mode != "paper" else None
        self.max_session_loss_usd = float(max_session_loss_usd) if max_session_loss_usd is not None else None
        self.session_realized_usd: float = 0.0
        self.session_stopped: bool = False
        self.status_path = Path(status_path)
        self.demo_state_path = Path(demo_state_path)
        self.signals_log_path = Path(signals_log_path)
        self.trades_log_path = Path(trades_log_path)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.guard = GuerrillaHardGuard(GuardConfig(
            lot_size=LOT_SIZE,
            max_total_lot=0.02,
            max_hold_sec=900,
            max_spread_usd=12.0,
            daily_loss_limit_usd=-35.0,
            killswitch_path=KILLSWITCH_PATH,
            killswitch_env="WINGMAN_ACADEMY_DISABLED",
        ))
        self.pm = AcademyPositionManager(lot_size=LOT_SIZE, max_total_risk_usd=MAX_TOTAL_RISK_USD)
        self.hybrid_shield = HybridShieldAirbagManager(mode=shield_mode, chop_hold_sec=12.0)
        init_tac = read_tactic_override(tactic)
        self.tactics_15s = LiveTacticalController15s(initial_tactic=init_tac, cooldown_sec=35.0)
        self._last_tremor_score: float = 0.0

        # Load frozen pre-Nov2026 models (zero leakage)
        self.winner_cfg = json.loads((MODELS_DIR / "academy03_winner_config.json").read_text(encoding="utf-8"))
        self.q_mfe_run = float(self.winner_cfg.get("q_mfe_run", 0.77))
        self.tcn_pack = torch.load(MODELS_DIR / "academy01_tcn_pre_nov2026.pt", map_location="cpu", weights_only=False)
        with open(MODELS_DIR / "academy02_smc_pre_nov2026.pkl", "rb") as f:
            self.smc_pack = pickle.load(f)
        self.hmm = CausalForwardHMMv2.from_payload(self.tcn_pack["hmm_payload"])
        self.tcn_model = build_tcn_model(
            self.tcn_pack.get("variant", "v3"),
            int(self.tcn_pack["n_inputs"]),
            len(HORIZONS_ALL),
            2,
        ).to(self.device)
        self.tcn_model.load_state_dict(self.tcn_pack["state_dict"])
        self.tcn_model.eval()

        # Optional frozen C3 PatchTST + iTransformer (3rd Radar pillar fallback when Radar panel closed)
        self.patch_pack: Optional[Dict[str, Any]] = None
        self.patch_model: Optional[PatchITransformer] = None
        patch_p = MODELS_DIR / "lab_j_winner_pre_nov2026.pt"
        if patch_p.exists():
            try:
                self.patch_pack = torch.load(patch_p, map_location="cpu", weights_only=False)
                self.patch_model = PatchITransformer(
                    n_ch=int(self.patch_pack.get("n_ch", 6)),
                    seq_len=int(self.patch_pack.get("seq_len", SEQ_1M_LEN)),
                    d_model=48,
                    n_out=len(HORIZONS_ALL),
                ).to(self.device)
                self.patch_model.load_state_dict(self.patch_pack["state_dict"])
                self.patch_model.eval()
            except Exception:
                self.patch_pack = None
                self.patch_model = None

        # Buffers (5m anchor + 3m & 2m compass)
        self.bars_5m = pd.DataFrame(columns=["dt", "ts", "year", "open", "high", "low", "close"])
        self.bars_m1 = pd.DataFrame(columns=["dt", "ts", "year", "open", "high", "low", "close"])
        self.cur_5m: Optional[Dict[str, float]] = None
        self.cur_m1: Optional[Dict[str, float]] = None
        self.last_5m_ts: int = 0
        self.last_5m_close_ts: float = 0.0
        self.last_bid: float = 0.0
        self.last_ask: float = 0.0
        self.last_tick_ts: float = 0.0
        self.last_status_ts: float = 0.0

        # Active state
        self.active_leg: Optional[WingmanLeg] = None
        self.pending_pb: Optional[Dict[str, Any]] = None  # 0.25*ATR 2-minute pullback intent
        self.owned_tickets: Set[int] = set()
        self.last_mt5_tickets: Set[int] = set()
        self._pending_intent: Optional[Dict[str, Any]] = None
        self._closing_active: bool = False
        self._last_close_ts: float = 0.0
        self._manual_alert: str = ""
        self._manual_open_seen: Dict[int, Dict[str, Any]] = {}
        self.last_feed_symbol: str = ""
        self.feed_mismatch: str = ""

        self.last_score: Dict[str, Any] = {
            "dir_5m": 0, "dir_3m": 0, "dir_2m": 0,
            "lbl_5m": "—", "lbl_3m": "—", "lbl_2m": "—",
            "atr_5m": 0.0, "pb_pts": 0.0, "er_20": 0.0,
            "mfe5_pred": 0.0, "p_shock": 0.0, "is_shock": False,
            "p_tcn_1m": 0.5, "p_tcn_3m": 0.5, "p_smc_1m": 0.5, "p_smc_3m": 0.5,
            "p_patch_1m": 0.5, "dir_patch": 0, "consensus_3way": "NEUTRAL",
            "c4_path_dir": 0, "c4_p_tb_avg": 0.5,
            "opp_zone_dist_pts": 0.0, "m1_range": 0.0,
            "chop_blocked": True, "ab_allowed": False,
            "chop_banner": "⚠️ Bemelegítés...",
        }
        self._load_demo_state()

    def _load_demo_state(self) -> None:
        if self.mode == "paper" or not self.demo_state_path.exists():
            return
        try:
            d = json.loads(self.demo_state_path.read_text(encoding="utf-8"))
            self.owned_tickets = {int(t) for t in d.get("owned_tickets", [])}
            self.hybrid_shield.load_state(d)
            today_utc = self.guard._utc_day(time.time())
            if str(d.get("daily_date_utc", "")) == today_utc:
                self.guard.daily_date_utc = today_utc
                self.guard.daily_realized_usd = float(d.get("daily_realized_usd", 0.0) or 0.0)
                self.guard.daily_trades = int(d.get("daily_trades", 0) or 0)
        except Exception:
            pass

    def _save_demo_state(self) -> None:
        if self.mode == "paper":
            return
        payload = {
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "mode": self.mode,
            "owned_tickets": sorted(self.owned_tickets),
            "daily_date_utc": self.guard.daily_date_utc,
            "daily_realized_usd": round(self.guard.daily_realized_usd, 4),
            "daily_trades": int(self.guard.daily_trades),
            "manual_positions_closed_by_wingman": self.pm.manual_positions_closed_by_wingman,
        }
        payload.update(self.hybrid_shield.export_state())
        _atomic_write_json(self.demo_state_path, payload)

    def _send_ea_cmd(self, cmd: str) -> bool:
        if self.mode == "paper" or self.push_sock is None:
            return False
        try:
            wire_cmds = translate_ea_wire_commands(cmd, self.last_bid, self.last_ask)
            for idx, wcmd in enumerate(wire_cmds):
                if idx > 0:
                    time.sleep(0.015)
                self.push_sock.send_string(wcmd)
            if len(wire_cmds) > 1:
                logger.info(f"[EA CMD] {cmd} -> {wire_cmds}")
            else:
                logger.info(f"[EA CMD] {cmd}")
            return True
        except Exception as e:
            logger.error(f"EA cmd send failed ({cmd}): {e}")
            return False

    def warmup(self, history_csv: str = DEFAULT_HISTORY_INIT) -> Dict[str, Any]:
        self.bars_5m = load_history_init_5m(history_csv, max_bars=1200)
        self.bars_m1 = _load_history_init_m1(history_csv, max_bars=3000)
        if not self.bars_5m.empty:
            self.last_5m_ts = int(self.bars_5m["ts"].iloc[-1])
            self.last_5m_close_ts = float(self.last_5m_ts + BAR_SEC - 1)
            self._score_anchor_and_compass()
        self.write_status(force=True)
        return {
            "bars_5m": int(len(self.bars_5m)),
            "bars_m1": int(len(self.bars_m1)),
            "ready": bool(len(self.bars_5m) >= 65),
            "last_score": dict(self.last_score),
        }

    def _read_fresh_radar_bridge_3way(self, now_ts: Optional[float] = None, max_age_sec: float = 15.0) -> Optional[Dict[str, Any]]:
        """Read fresh 3-pillar consensus + C4 path filter from `academy_radar_live_BTCUSD.json`."""
        ts_now = float(now_ts if now_ts is not None else time.time())
        try:
            if not ACADEMY_RADAR_BRIDGE_PATH.exists():
                return None
            d = json.loads(ACADEMY_RADAR_BRIDGE_PATH.read_text(encoding="utf-8"))
            if (ts_now - float(d.get("ts", 0.0) or 0.0)) > max_age_sec:
                return None
            return {
                "consensus_3way": d.get("consensus_3way"),
                "patch_itf": d.get("patch_itf"),
                "c4_path": d.get("c4_path"),
                "tra_tcn": d.get("tra_tcn"),
                "smc_bias": d.get("smc_bias"),
                "state_pred": d.get("state_pred"),
                "model_engine": d.get("model_engine"),
            }
        except Exception:
            return None

    def _score_anchor_and_compass(self) -> Dict[str, Any]:
        if len(self.bars_5m) < 65:
            return self.last_score
        # 5m anchor (frozen pre_nov2026 TCN + SMC + HMM v2.1)
        fp = build_price_features_causal(self.bars_5m)
        hm = filter_hmm_7col(self.hmm, fp)
        pcols = self.tcn_pack["price_cols"]
        if len(pcols) > 27:
            ex = build_extra_v3_features(self.bars_5m, fp)
            Xp = np.column_stack([pd.concat([fp, ex], axis=1)[pcols].to_numpy(dtype=np.float64), hm[:, :4]])
        else:
            Xp = np.column_stack([fp[pcols].to_numpy(dtype=np.float64), hm[:, :4]])
        X_sc = np.clip(self.tcn_pack["scaler"].transform(np.nan_to_num(Xp[-SEQ_LEN:], nan=0.0, posinf=10.0, neginf=-10.0)), -5.0, 5.0).astype(np.float32)
        with torch.no_grad():
            bx = torch.from_numpy(X_sc).transpose(0, 1).unsqueeze(0).to(self.device)
            dl, mp = self.tcn_model(bx)
            p_tcn_1m = float(torch.sigmoid(dl[0, 0]).item())
            p_tcn_3m = float(torch.sigmoid(dl[0, 2]).item())
            mfe5_pred = float(np.expm1(max(0.0, min(4.0, float(mp[0, 0].item())))))

        sf, _, z4 = build_causal_smc_features(self.bars_5m.tail(720).reset_index(drop=True))
        if self.smc_pack.get("variant") in ("v2", "v3"):
            sf = pd.concat([sf, add_v2_interaction_features(sf)], axis=1)
        w_s = min(72, len(sf))
        Xs_tail = np.nan_to_num(sf[self.smc_pack["cols"]].to_numpy(dtype=np.float64)[-w_s:], nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)
        pr_s1_tail = self.smc_pack["lgb"]["+1m"].predict_proba(Xs_tail)[:, 1].astype(np.float64)
        p_smc_1m = float(pr_s1_tail[-1])
        if len(pr_s1_tail) >= 12:
            ae_s1 = np.abs(pr_s1_tail - 0.50)
            q50_smc1 = float(np.quantile(ae_s1, 0.50))
            if len(ae_s1[-16:]) >= 8:
                q50_smc1 = min(q50_smc1, float(np.quantile(ae_s1[-16:], 0.50)))
        else:
            q50_smc1 = 0.015
        p_smc_3m = float(self.smc_pack["lgb"]["+3m"].predict_proba(Xs_tail[-1:])[0, 1]) if "+3m" in self.smc_pack.get("lgb", {}) else p_smc_1m
        close_last = float(self.bars_5m["close"].iloc[-1])
        opp_zone_dist_pts = 0.0
        if z4 is not None and len(z4) > 0:
            z_last = z4[-1]
            # Nearest causal zone distance (fallback used cleanly by MCTS for either side)
            d_bull = (close_last - float(z_last[1])) if (float(z_last[1]) > 0 and float(z_last[1]) < close_last) else 0.0
            d_bear = (float(z_last[2]) - close_last) if (float(z_last[2]) > close_last) else 0.0
            if d_bull > 10.0 and d_bear > 10.0:
                opp_zone_dist_pts = min(d_bull, d_bear)
            else:
                opp_zone_dist_pts = max(d_bull, d_bear)
        m1_range = 0.0
        if not self.bars_m1.empty:
            m1_range = float(self.bars_m1["high"].iloc[-1]) - float(self.bars_m1["low"].iloc[-1])

        atr_5m = float(compute_atr14(
            self.bars_5m["high"].to_numpy(), self.bars_5m["low"].to_numpy(), self.bars_5m["close"].to_numpy()
        )[-1])
        if not np.isfinite(atr_5m) or atr_5m <= 1e-6:
            atr_5m = 100.0
        vol_damp = float(np.clip(atr_5m / 110.0, 0.68, 1.00))
        thr_t = min(float(self.tcn_pack["val_confs_20"][0]) * 0.62, 0.028 * vol_damp)
        thr_s = min(float(self.smc_pack["thr20_lgb"]["+1m"]) * 0.62, max(0.009 * vol_damp, q50_smc1))
        td = 1 if p_tcn_1m >= 0.5 + thr_t else (-1 if p_tcn_1m <= 0.5 - thr_t else 0)
        sd = 1 if p_smc_1m >= 0.5 + thr_s else (-1 if p_smc_1m <= 0.5 - thr_s else 0)
        if td != 0 and td == sd:
            dir_5m = td
        elif td != 0 and (p_smc_1m - 0.5) * td >= -0.003:
            dir_5m = td
        elif sd != 0 and (p_tcn_1m - 0.5) * sd >= -0.004:
            dir_5m = sd
        else:
            dir_5m = 0
        lbl_5m = "BUY" if dir_5m == 1 else ("SELL" if dir_5m == -1 else "NEUT")
        er_20 = float(fp["er_20"].iloc[-1])
        p_shock = float(hm[-1, 0])
        is_shock = p_shock > float(self.tcn_pack["hmm_p90"])
        spd = max(0.0, self.last_ask - self.last_bid) if (self.last_ask > 0 and self.last_bid > 0) else 5.0
        cg = evaluate_chop_gate(er_20, mfe5_pred, self.q_mfe_run, is_shock, spd)

        # 3rd Radar pillar: C3 PatchTST + iTransformer (fresh bridge first, local 1m fallback second)
        br3 = self._read_fresh_radar_bridge_3way()
        p_patch_1m = 0.5
        dir_patch = 0
        c3_code = ""
        c4_path_dir = 0
        c4_p_tb_avg = 0.5
        if br3 is not None:
            p_ov = br3.get("patch_itf") or {}
            if p_ov.get("ready"):
                p_patch_1m = float(p_ov.get("p_long_avg", 0.5) or 0.5)
                dir_patch = int(p_ov.get("dir_4", 0) or 0)
            c3_ov = br3.get("consensus_3way") or {}
            c3_code = str(c3_ov.get("code", "") or "")
            c4_ov = br3.get("c4_path") or {}
            if c4_ov.get("ready"):
                c4_path_dir = int(c4_ov.get("dir", 0) or 0)
                c4_p_tb_avg = float(c4_ov.get("p_tb_avg", 0.5) or 0.5)
        elif self.patch_model is not None and self.patch_pack is not None and self.bars_m1 is not None and len(self.bars_m1) >= SEQ_1M_LEN:
            try:
                m1_sub = self.bars_m1.tail(SEQ_1M_LEN)
                m1_o = m1_sub["open"].to_numpy(dtype=np.float64)
                m1_h = m1_sub["high"].to_numpy(dtype=np.float64)
                m1_l = m1_sub["low"].to_numpy(dtype=np.float64)
                m1_c = m1_sub["close"].to_numpy(dtype=np.float64)
                arr = build_1m_seq_batch_nb(m1_o, m1_h, m1_l, m1_c, np.array([len(m1_c) - 1], dtype=np.int64), np.array([0], dtype=np.int64))
                with torch.no_grad():
                    p_pr = torch.sigmoid(self.patch_model(torch.from_numpy(arr).to(self.device)))[0].detach().cpu().numpy()
                p_patch_1m = float(p_pr[0])
                thr_p = min(float(self.patch_pack["val_confs_20"][0]) * 0.62, max(0.015 * vol_damp, 0.024 * vol_damp))
                dir_patch = 1 if p_patch_1m >= 0.5 + thr_p else (-1 if p_patch_1m <= 0.5 - thr_p else 0)
            except Exception:
                pass

        if not c3_code:
            dirs_3 = [int(td), int(sd), int(dir_patch)]
            if dirs_3.count(1) == 3:
                c3_code = "SUPER_BUY"
            elif dirs_3.count(-1) == 3:
                c3_code = "SUPER_SELL"
            elif dirs_3.count(1) > 0 and dirs_3.count(-1) > 0:
                c3_code = "CONFLICT_VETO"
            elif dirs_3.count(1) == 2:
                c3_code = "AGREE_2OF3_BUY"
            elif dirs_3.count(-1) == 2:
                c3_code = "AGREE_2OF3_SELL"
            elif dirs_3.count(1) == 1 or dirs_3.count(-1) == 1:
                c3_code = "PARTIAL"
            else:
                c3_code = "NEUTRAL"

        if c3_code == "SUPER_BUY":
            dir_5m = 1
        elif c3_code == "SUPER_SELL":
            dir_5m = -1
        elif dir_5m != 0 and dir_patch == -dir_5m and (td == 0 or sd == 0):
            # Avoid weak single-sided entries contradicted by the 1m Patch-iTransformer pillar
            dir_5m = 0
        lbl_5m = "BUY" if dir_5m == 1 else ("SELL" if dir_5m == -1 else "NEUT")

        # Fast 3m & 2m reaction compasses
        b3 = _aggregate_m1_df_to_tf(self.bars_m1, 180, max_bars=400)
        b2 = _aggregate_m1_df_to_tf(self.bars_m1, 120, max_bars=400)
        c3 = _fast_tf_bias(b3)
        c2 = _fast_tf_bias(b2)

        self.last_score = {
            "dir_5m": int(dir_5m), "dir_3m": int(c3["dir"]), "dir_2m": int(c2["dir"]),
            "lbl_5m": lbl_5m, "lbl_3m": c3["label"], "lbl_2m": c2["label"],
            "atr_5m": round(atr_5m, 2), "pb_pts": round(compute_pullback_pts(atr_5m), 1),
            "er_20": round(er_20, 3), "mfe5_pred": round(mfe5_pred, 3),
            "p_shock": round(p_shock, 3), "is_shock": bool(is_shock),
            "p_tcn_1m": round(p_tcn_1m, 4), "p_tcn_3m": round(p_tcn_3m, 4),
            "p_smc_1m": round(p_smc_1m, 4), "p_smc_3m": round(p_smc_3m, 4),
            "p_patch_1m": round(p_patch_1m, 4), "dir_patch": int(dir_patch),
            "consensus_3way": c3_code,
            "c4_path_dir": int(c4_path_dir), "c4_p_tb_avg": round(c4_p_tb_avg, 4),
            "opp_zone_dist_pts": round(opp_zone_dist_pts, 1),
            "m1_range": round(max(0.0, m1_range), 2),
            "chop_blocked": cg.chop_blocked, "ab_allowed": cg.ab_allowed,
            "chop_reasons": cg.reasons, "chop_banner": cg.banner,
        }
        return self.last_score

    def _open_leg(
        self, side: int, bid: float, ask: float, now_ts: float, book: str, tactic_action: int = 0
    ) -> None:
        atr = max(50.0, float(self.last_score.get("atr_5m", 100.0)))
        ent_px = ask if side == 1 else bid
        if tactic_action == 1:
            sl_pts, tp_pts, max_h = 85.0, 40.0, 180
        elif tactic_action == 2:
            sl_pts, tp_pts, max_h = 95.0, 115.0, 240
        elif tactic_action == 3:
            sl_pts, tp_pts, max_h = 95.0, 75.0, 210
        else:
            sl_pts, tp_pts, max_h = 180.0, 120.0, (360 if self.last_score.get("chop_blocked", True) else 900)
        self.active_leg = WingmanLeg(
            book=book, side=side, entry_ts=now_ts, entry_px=ent_px,
            lot_size=LOT_SIZE, atr=atr,
            stop_px=ent_px - side * sl_pts, tp_px=ent_px + side * tp_pts,
            max_hold_sec=max_h,
            is_momentum=not bool(self.last_score.get("chop_blocked", True)),
            tactic_action=int(tactic_action),
            peak_basket_usd=0.0,
            min_move_pts=0.0,
            stop_basket_usd=-0.95,
        )
        if self.mode != "paper":
            op = "MARKET_BUY" if side == 1 else "MARKET_SELL"
            self._pending_intent = {"ts": now_ts, "side": side, "pre": set(self.last_mt5_tickets)}
            self._send_ea_cmd(f"{op}|{LOT_SIZE:.2f}")
            self._save_demo_state()
        logger.info(f"[OPEN {book}] {'BUY' if side==1 else 'SELL'} @{ent_px:.2f} (act={tactic_action}, max_h={max_h}s)")

    def _process_tick(self, bid: float, ask: float, now_ts: float) -> None:
        if bid <= 0 or ask <= 0 or ask < bid:
            return
        self.last_bid, self.last_ask, self.last_tick_ts = bid, ask, now_ts
        mid = 0.5 * (bid + ask)

        # Update live M1 & 5m bars
        b5_id = int(now_ts // BAR_SEC) * BAR_SEC
        if self.cur_5m is None:
            self.cur_5m = {"ts": b5_id, "open": mid, "high": mid, "low": mid, "close": mid}
        elif b5_id > int(self.cur_5m["ts"]):
            closed = dict(self.cur_5m)
            self.cur_5m = {"ts": b5_id, "open": mid, "high": mid, "low": mid, "close": mid}
            if int(closed["ts"]) > self.last_5m_ts:
                self._on_closed_5m(closed, bid, ask, now_ts)
        else:
            self.cur_5m["high"] = max(self.cur_5m["high"], mid)
            self.cur_5m["low"] = min(self.cur_5m["low"], mid)
            self.cur_5m["close"] = mid

        m1_id = int(now_ts // 60) * 60
        if self.cur_m1 is None:
            self.cur_m1 = {"ts": m1_id, "open": mid, "high": mid, "low": mid, "close": mid}
        elif m1_id > int(self.cur_m1["ts"]):
            r = pd.DataFrame([{
                "dt": pd.to_datetime(int(self.cur_m1["ts"]), unit="s", utc=True),
                "ts": int(self.cur_m1["ts"]),
                "year": int(datetime.fromtimestamp(int(self.cur_m1["ts"]), tz=timezone.utc).year),
                "open": self.cur_m1["open"], "high": self.cur_m1["high"],
                "low": self.cur_m1["low"], "close": self.cur_m1["close"],
            }])
            self.bars_m1 = pd.concat([self.bars_m1, r], ignore_index=True).tail(3000).reset_index(drop=True)
            self.cur_m1 = {"ts": m1_id, "open": mid, "high": mid, "low": mid, "close": mid}
        else:
            self.cur_m1["high"] = max(self.cur_m1["high"], mid)
            self.cur_m1["low"] = min(self.cur_m1["low"], mid)
            self.cur_m1["close"] = mid

        # Manage active 0.25*ATR 2-min pullback intent
        if self.pending_pb is not None and self.active_leg is None:
            pb = self.pending_pb
            if now_ts > pb["deadline"]:
                self.pending_pb = None
            elif (ask - bid) <= 12.0:
                move = (mid - pb["ref_mid"]) * pb["side"]
                if move <= -pb["pb_pts"]:
                    self.pending_pb = None
                    self._open_leg(pb["side"], bid, ask, now_ts, pb["book"])

        # Manage Wingman's OWN active leg (NEVER manual tickets!)
        if self.active_leg is not None:
            if self._closing_active:
                if (now_ts - self._last_close_ts) >= 3.0 and self.owned_tickets:
                    self._last_close_ts = now_ts
                    for tk in sorted(self.owned_tickets):
                        self._send_ea_cmd(f"CLOSE_POS|{tk}")
            else:
                rad_ctx = dict(self.last_score)
                rad_ctx["tremor_score"] = self._last_tremor_score
                if int(getattr(self.active_leg, "tactic_action", 0)) in (1, 2, 3):
                    act = self.tactics_15s.manage_active_leg(self.active_leg, bid, ask, now_ts, rad_ctx)
                else:
                    cg = evaluate_chop_gate(
                        self.last_score["er_20"], self.last_score["mfe5_pred"],
                        self.q_mfe_run, self.last_score["is_shock"], ask - bid,
                    )
                    act = self.pm.evaluate_own_leg(self.active_leg, bid, ask, now_ts, cg)
                if act["action"] == "CLOSE":
                    self.tactics_15s.record_trade_closed(now_ts)
                    pnl = self.active_leg.pnl_usd(act["exit_px"])
                    self.guard.record_closed_trade(pnl, now_ts)
                    self.session_realized_usd = round(self.session_realized_usd + pnl, 4)
                    if self.max_session_loss_usd is not None and self.session_realized_usd <= self.max_session_loss_usd:
                        self.session_stopped = True
                        logger.warning(f"[SESSION STOP] realized=${self.session_realized_usd:+.4f} <= {self.max_session_loss_usd}")
                    _append_jsonl(self.trades_log_path, {
                        "book": self.active_leg.book, "mode": self.mode,
                        "side": "BUY" if self.active_leg.side == 1 else "SELL",
                        "exit_reason": act["reason"], "net_usd": pnl,
                        "peak_pts": round(self.active_leg.peak_move_pts, 1),
                        "is_momentum": bool(self.active_leg.is_momentum),
                        "has_addon": self.active_leg.has_addon, "addon_type": self.active_leg.addon_type,
                        "utc": datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat(),
                    })
                    if self.mode != "paper" and self.owned_tickets:
                        self._closing_active = True
                        self._last_close_ts = now_ts
                        for tk in sorted(self.owned_tickets):
                            self._send_ea_cmd(f"CLOSE_POS|{tk}")
                    else:
                        self.active_leg = None
                    self._save_demo_state()
                elif act["action"] == "ADD_ON":
                    self.active_leg.has_addon = True
                    self.active_leg.addon_type = act["addon_type"]
                    self.active_leg.addon_px = act["addon_px"]
                    self.active_leg.stop_px = act["new_stop_px"]
                    if self.mode != "paper":
                        op = "MARKET_BUY" if self.active_leg.side == 1 else "MARKET_SELL"
                        self._pending_intent = {"ts": now_ts, "side": self.active_leg.side, "pre": set(self.last_mt5_tickets)}
                        self._send_ea_cmd(f"{op}|{LOT_SIZE:.2f}")
                        self._save_demo_state()
                    logger.info(f"[ADD_ON {act['addon_type']}] @{act['addon_px']:.2f} stop={act['new_stop_px']:.2f}")

        # Hot-switchable 15s 4-Column Deep-L2 + CFR+ + GRPO tactic engine (ONLY demo_exam / paper!)
        if self.mode in ("paper", "demo_exam") and (not self.session_stopped) and len(self.bars_5m) >= 65:
            rad_ctx = dict(self.last_score)
            rad_ctx["tremor_score"] = self._last_tremor_score
            if self.bars_m1 is not None and len(self.bars_m1) >= 10:
                cs = self.bars_m1["close"].to_numpy(dtype=np.float64)[-10:]
                hs = self.bars_m1["high"].to_numpy(dtype=np.float64)[-10:]
                ls = self.bars_m1["low"].to_numpy(dtype=np.float64)[-10:]
                atr_m1 = max(5.0, float(np.mean(hs - ls)))
                rad_ctx["ret_1m_atr"] = float((cs[-1] - cs[-2]) / atr_m1)
                rad_ctx["ema3_8_1m_atr"] = float((np.mean(cs[-3:]) - np.mean(cs[-8:])) / atr_m1)
            man_sides = {
                int(info["side"]) for info in self._manual_open_seen.values()
                if info.get("side") in (-1, 1)
            }
            dec = self.tactics_15s.maybe_evaluate_entry(
                bid=bid, ask=ask, now_ts=now_ts, rad_ctx=rad_ctx,
                has_active_leg=(self.active_leg is not None or self.pending_pb is not None),
                manual_sides=man_sides,
            )
            if dec is not None and dec.get("action") == "OPEN":
                self._open_leg(
                    int(dec["side"]), bid, ask, now_ts,
                    book=str(dec["book"]), tactic_action=int(dec["tactic_action"]),
                )

        self.write_status(force=False)

    def _on_closed_5m(self, bar: Dict[str, Any], bid: float, ask: float, now_ts: float) -> None:
        nr = pd.DataFrame([{
            "dt": pd.to_datetime(int(bar["ts"]), unit="s", utc=True),
            "ts": int(bar["ts"]),
            "year": int(datetime.fromtimestamp(int(bar["ts"]), tz=timezone.utc).year),
            "open": bar["open"], "high": bar["high"], "low": bar["low"], "close": bar["close"],
        }])
        self.bars_5m = pd.concat([self.bars_5m, nr], ignore_index=True).tail(1200).reset_index(drop=True)
        self.last_5m_ts = int(bar["ts"])
        self.last_5m_close_ts = float(self.last_5m_ts + BAR_SEC - 1)
        sc = self._score_anchor_and_compass()
        _append_jsonl(self.signals_log_path, {"utc": datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat(), "mode": self.mode, **sc})

        # Autonomous entry ONLY in paper & demo_exam (NEVER in demo_wingman!)
        if (
            self.mode in ("paper", "demo_exam")
            and self.tactics_15s.active_tactic == "anchor_5m"
            and (not self.session_stopped)
            and sc["dir_5m"] != 0
            and self.active_leg is None
            and self.pending_pb is None
        ):
            # Sacred manual coexistence: NEVER open an autonomous trade opposing an open manual Pilot position!
            manual_sides = {
                int(info["side"]) for info in self._manual_open_seen.values()
                if info.get("side") in (-1, 1)
            }
            if -int(sc["dir_5m"]) in manual_sides:
                logger.info(f"[SKIP] SACRED_MANUAL_OPPOSING (signal={'BUY' if sc['dir_5m']==1 else 'SELL'})")
                return
            ok, reason = self.guard.check_new_entry(
                now_ts=now_ts, last_tick_ts=self.last_tick_ts, last_bar_close_ts=self.last_5m_close_ts,
                bid=bid, ask=ask, p_shock=sc["p_shock"], hmm_p90=float(self.tcn_pack["hmm_p90"]),
                open_legs=0, open_lot=0.0,
            )
            if ok:
                self.pending_pb = {
                    "side": int(sc["dir_5m"]),
                    "ref_mid": 0.5 * (bid + ask),
                    "pb_pts": float(sc["pb_pts"]),
                    "deadline": now_ts + PB_WAIT_SEC,
                    "book": f"academy_{self.mode}",
                }
                logger.info(f"[PB INTENT] {'BUY' if sc['dir_5m']==1 else 'SELL'} pb=-${sc['pb_pts']:.1f} (wait {PB_WAIT_SEC}s)")
            else:
                logger.info(f"[SKIP] {reason}")

    def _extract_positions(self, payload: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Parse both real bridge parallel arrays (`pos_tickets/pos_types/pos_prices`) and dict-list fallback."""
        out: List[Dict[str, Any]] = []
        inc_sym = str(payload.get("symbol", "") or "")
        if "pos_tickets" in payload:
            p_tix = payload.get("pos_tickets") or []
            p_typ = payload.get("pos_types") or []
            p_prc = payload.get("pos_prices") or []
            for idx, raw_tk in enumerate(p_tix):
                try:
                    tk = int(raw_tk or 0)
                except Exception:
                    continue
                if tk <= 0:
                    continue
                raw_side = p_typ[idx] if idx < len(p_typ) else 0
                try:
                    p_side = int(raw_side)
                    if p_side not in (-1, 1):
                        s_raw = str(raw_side).upper()
                        p_side = 1 if "BUY" in s_raw else (-1 if "SELL" in s_raw else 0)
                except Exception:
                    s_raw = str(raw_side).upper()
                    p_side = 1 if "BUY" in s_raw else (-1 if "SELL" in s_raw else 0)
                try:
                    p_px = float(p_prc[idx]) if idx < len(p_prc) else 0.0
                except Exception:
                    p_px = 0.0
                out.append({"symbol": inc_sym, "ticket": tk, "side": p_side, "price_open": p_px})
            return out

        for p in (payload.get("positions", []) or []):
            try:
                tk = int(p.get("ticket", 0) or 0)
            except Exception:
                continue
            if tk <= 0:
                continue
            sd_raw = str(p.get("type", p.get("side", ""))).upper()
            p_side = 1 if ("BUY" in sd_raw or sd_raw in ("0", "1")) else (-1 if ("SELL" in sd_raw or sd_raw == "-1") else 0)
            p_px = float(p.get("price_open", p.get("open_price", 0.0)) or 0.0)
            out.append({"symbol": str(p.get("symbol", inc_sym) or ""), "ticket": tk, "side": p_side, "price_open": p_px})
        return out

    def _on_hud(self, payload: Dict[str, Any], now_ts: float) -> None:
        positions = self._extract_positions(payload)
        cur_set: Set[int] = set()
        manual_alert = ""
        for p in positions:
            if not _is_btc_symbol(p.get("symbol", "")):
                continue
            tk = int(p["ticket"])
            cur_set.add(tk)
            p_side = int(p["side"])
            p_px = float(p["price_open"])

            # Adopt ONLY Wingman's own newly opened tickets within 15s of command
            if self.mode != "paper" and self._pending_intent is not None and (now_ts - self._pending_intent["ts"]) <= 15.0:
                if tk not in self._pending_intent["pre"] and p_side == self._pending_intent["side"]:
                    self.owned_tickets.add(tk)
                    self._pending_intent = None
                    self._save_demo_state()
                    continue

            # Sacred manual pilot position (read-only advisory — NEVER CLOSE!)
            if tk not in self.owned_tickets and tk not in self.hybrid_shield.shield_owned_tickets and p_side != 0 and p_px > 0:
                info = self._manual_open_seen.setdefault(tk, {"side": p_side, "px": p_px, "ts": now_ts})
                adv = self.pm.evaluate_manual_ticket_advisory(info["side"], info["px"], info["ts"], self.last_bid, self.last_ask, now_ts)
                if adv:
                    manual_alert = adv
                # In demo_wingman AND demo_exam, arm 1 same-direction support pending ONLY when NOT choppy!
                if (
                    self.mode in ("demo_wingman", "demo_exam")
                    and (not self.session_stopped)
                    and (not self.last_score.get("chop_blocked", True))
                    and self.active_leg is None
                    and self.pending_pb is None
                    and (now_ts - info["ts"]) <= 10.0
                ):
                    ok, _ = self.guard.check_new_entry(
                        now_ts=now_ts, last_tick_ts=self.last_tick_ts, last_bar_close_ts=self.last_5m_close_ts,
                        bid=self.last_bid, ask=self.last_ask,
                        p_shock=self.last_score["p_shock"], hmm_p90=float(self.tcn_pack["hmm_p90"]),
                        open_legs=0, open_lot=0.0,
                    )
                    if ok:
                        self.pending_pb = {
                            "side": p_side, "ref_mid": 0.5 * (self.last_bid + self.last_ask),
                            "pb_pts": float(self.last_score.get("pb_pts", 30.0)),
                            "deadline": now_ts + PB_WAIT_SEC, "book": "wingman_support",
                        }

        if self._pending_intent is not None and (now_ts - self._pending_intent["ts"]) > 15.0:
            self._pending_intent = None
        if self.mode != "paper" and self.owned_tickets:
            prev = set(self.owned_tickets)
            self.owned_tickets.intersection_update(cur_set)
            if self.owned_tickets != prev:
                if not self.owned_tickets:
                    if self._closing_active:
                        self._closing_active = False
                        self.active_leg = None
                        self._save_demo_state()
                    elif self.active_leg is not None:
                        # External / Pilot basket close (e.g. CEASE_FIRE or manual MT5 close): reset immediately!
                        exit_px = (
                            self.last_bid if self.active_leg.side == 1 else self.last_ask
                        )
                        if exit_px <= 0:
                            exit_px = self.active_leg.entry_px
                        pnl = self.active_leg.pnl_usd(exit_px)
                        self.guard.record_closed_trade(pnl, now_ts)
                        _append_jsonl(self.trades_log_path, {
                            "book": self.active_leg.book, "mode": self.mode,
                            "side": "BUY" if self.active_leg.side == 1 else "SELL",
                            "exit_reason": "PILOT_BASKET_CLOSE", "net_usd": pnl,
                            "has_addon": self.active_leg.has_addon, "addon_type": self.active_leg.addon_type,
                            "utc": datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat(),
                        })
                        logger.info(f"[RESET] External/Pilot close detected -> cleared active_leg (est net=${pnl:+.4f})")
                        self.tactics_15s.record_trade_closed(now_ts)
                        self.active_leg = None
                        self.pending_pb = None
                        self._closing_active = False
                        self._save_demo_state()
                        self.write_status(force=True)
                    else:
                        self._save_demo_state()
                else:
                    self._save_demo_state()
        # Cancel orphaned wingman_support pullback intent if Pilot already exited all BTC positions!
        if (
            self.mode in ("demo_wingman", "demo_exam")
            and not cur_set
            and self.pending_pb is not None
            and self.pending_pb.get("book") == "wingman_support"
        ):
            logger.info("[CANCEL] Orphan wingman_support pullback cancelled (0 open BTC positions)")
            self.pending_pb = None
            self.write_status(force=True)
        # Hybrid Dynamic Two-Way MCTS Pajzs–Légzsák for sacred manual Pilot positions
        btc_positions = [p for p in positions if _is_btc_symbol(p.get("symbol", ""))]
        manual_positions = [
            p for p in btc_positions
            if int(p["ticket"]) not in self.owned_tickets
            and int(p["ticket"]) not in self.hybrid_shield.shield_owned_tickets
        ]
        hud_pendings = extract_hud_pendings(payload)
        score_ctx = dict(self.last_score)
        atr_ctx = max(20.0, float(score_ctx.get("atr_5m", 100.0) or 100.0))
        cur_m1_rng = float(self.cur_m1["high"] - self.cur_m1["low"]) if self.cur_m1 is not None else 0.0
        decayed_prev_m1_rng = 0.0
        if self.bars_m1 is not None and not self.bars_m1.empty and self.cur_m1 is not None:
            prev_r = self.bars_m1.iloc[-1]
            prev_rng = max(0.0, float(prev_r["high"]) - float(prev_r["low"]))
            sec_into_m1 = max(0.0, min(60.0, float(now_ts) - float(self.cur_m1["ts"])))
            decayed_prev_m1_rng = prev_rng * max(0.0, 1.0 - sec_into_m1 / 60.0)
        score_ctx["m1_range"] = max(float(score_ctx.get("m1_range", 0.0)), cur_m1_rng, decayed_prev_m1_rng)
        try:
            df_m1_live = self.bars_m1.tail(20)
            if self.cur_m1 is not None:
                c_row = pd.DataFrame([{
                    "ts": int(self.cur_m1["ts"]),
                    "open": float(self.cur_m1["open"]),
                    "high": float(self.cur_m1["high"]),
                    "low": float(self.cur_m1["low"]),
                    "close": float(self.cur_m1["close"]),
                }])
                df_m1_live = pd.concat([df_m1_live[["ts", "open", "high", "low", "close"]], c_row], ignore_index=True)
            trem = compute_tremor_doji_snapshot(
                df_5m_eval=self.bars_5m.tail(5),
                bars_5m_closed=self.bars_5m.tail(5),
                df_m1_eval=df_m1_live,
                atr_5m=atr_ctx,
                bridge_hmm=payload if any(k in payload for k in ("hmm_score", "hmm_score_osc", "hmm_type")) else None,
            )
            score_ctx["tremor_score"] = float(trem["tremor_score"])
            self._last_tremor_score = float(trem["tremor_score"])
        except Exception:
            score_ctx["tremor_score"] = 0.0
        sh_cmds = self.hybrid_shield.step(
            manual_positions=manual_positions,
            all_positions=btc_positions,
            hud_pendings=hud_pendings,
            bid=self.last_bid,
            ask=self.last_ask,
            now_ts=now_ts,
            score_ctx=score_ctx,
        )
        if sh_cmds and self.mode in ("demo_wingman", "demo_exam"):
            for scmd in sh_cmds:
                self._send_ea_cmd(scmd)
            self._save_demo_state()

        for stale_tk in list(self._manual_open_seen.keys()):
            if stale_tk not in cur_set:
                del self._manual_open_seen[stale_tk]
        self._manual_alert = manual_alert
        self.last_mt5_tickets = cur_set

    def write_status(self, force: bool = False) -> None:
        now = time.time()
        if not force and (now - self.last_status_ts) < 2.0:
            return
        self.last_status_ts = now
        ks, ks_r = self.guard.is_killswitch_active()
        spd = max(0.0, self.last_ask - self.last_bid) if (self.last_ask > 0 and self.last_bid > 0) else 0.0
        _atomic_write_json(self.status_path, {
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "pid": os.getpid(),
            "mode": self.mode,
            "symbol": self.symbol,
            "ready": bool(len(self.bars_5m) >= 65),
            "bars_5m": int(len(self.bars_5m)),
            "killswitch": ks, "killswitch_reason": ks_r,
            "spread_usd": round(spd, 2),
            "active_legs": (2 if self.active_leg.has_addon else 1) if self.active_leg else 0,
            "pending_pb": bool(self.pending_pb is not None),
            "owned_tickets": sorted(self.owned_tickets),
            "manual_positions_closed_by_wingman": self.pm.manual_positions_closed_by_wingman,
            "manual_alert": self._manual_alert,
            "feed_symbol": self.last_feed_symbol,
            "feed_mismatch": self.feed_mismatch,
            "daily_realized_usd": round(self.guard.daily_realized_usd, 4),
            "daily_trades": int(self.guard.daily_trades),
            "session_realized_usd": round(self.session_realized_usd, 4),
            "session_stopped": bool(self.session_stopped),
            "max_session_loss_usd": self.max_session_loss_usd,
            "active_leg_info": (
                {
                    "side": "BUY" if self.active_leg.side == 1 else "SELL",
                    "entry_px": round(self.active_leg.entry_px, 2),
                    "stop_px": round(self.active_leg.stop_px, 2),
                    "tp_px": round(self.active_leg.tp_px, 2),
                    "peak_move_pts": round(self.active_leg.peak_move_pts, 1),
                    "is_momentum": bool(self.active_leg.is_momentum),
                    "has_addon": bool(self.active_leg.has_addon),
                    "elapsed_sec": int(max(0.0, now - self.active_leg.entry_ts)),
                    "max_hold_sec": int(self.active_leg.max_hold_sec),
                }
                if self.active_leg is not None else None
            ),
            "pending_pb_info": (
                {
                    "side": "BUY" if self.pending_pb["side"] == 1 else "SELL",
                    "ref_mid": round(float(self.pending_pb["ref_mid"]), 2),
                    "pb_pts": round(float(self.pending_pb["pb_pts"]), 1),
                    "target_px": round(float(self.pending_pb["ref_mid"]) - self.pending_pb["side"] * float(self.pending_pb["pb_pts"]), 2),
                    "rem_sec": int(max(0.0, float(self.pending_pb["deadline"]) - now)),
                }
                if self.pending_pb is not None else None
            ),
            "score": dict(self.last_score),
            "hybrid_shield": self.hybrid_shield.status_dict(now),
            "live_tactic": self.tactics_15s.status_dict(now),
        })

    def run_forever(self) -> None:
        import zmq
        ctx = zmq.Context()
        sub = ctx.socket(zmq.SUB)
        sub.connect(f"tcp://127.0.0.1:{self.sub_port}")
        sub.setsockopt_string(zmq.SUBSCRIBE, "HUD ")
        sub.setsockopt_string(zmq.SUBSCRIBE, "TICK ")
        sub.setsockopt(zmq.RCVTIMEO, 1000)

        if self.mode != "paper" and self.push_sock is None:
            self.push_sock = ctx.socket(zmq.PUSH)
            self.push_sock.connect(f"tcp://127.0.0.1:{self.push_port}")

        logger.info(f"WingmanAcademyRunner started: mode={self.mode} symbol={self.symbol} device={self.device}")
        try:
            while True:
                try:
                    msg = sub.recv_string()
                except zmq.Again:
                    self.write_status(force=False)
                    continue
                now = time.time()
                if msg.startswith("TICK "):
                    try:
                        d = json.loads(msg[5:])
                        inc_sym = str(d.get("symbol", "") or "")
                        self.last_feed_symbol = inc_sym
                        if _is_btc_symbol(inc_sym):
                            self.feed_mismatch = ""
                            self._process_tick(float(d.get("bid", 0)), float(d.get("ask", 0)), now)
                        elif inc_sym:
                            self.feed_mismatch = f"BRIDGE={inc_sym}!=BTCUSD"
                            self.write_status(force=False)
                    except Exception:
                        pass
                elif msg.startswith("HUD "):
                    try:
                        d = json.loads(msg[4:])
                        inc_sym = str(d.get("symbol", "") or "")
                        self.last_feed_symbol = inc_sym
                        self._on_hud(d, now)
                        if _is_btc_symbol(inc_sym):
                            self.feed_mismatch = ""
                            b, a = float(d.get("bid", 0) or 0), float(d.get("ask", 0) or 0)
                            if b > 0 and a >= b:
                                self._process_tick(b, a, now)
                        elif inc_sym:
                            self.feed_mismatch = f"BRIDGE={inc_sym}!=BTCUSD"
                            self.write_status(force=False)
                    except Exception:
                        pass
        finally:
            sub.close(0)
            if self.push_sock is not None:
                self.push_sock.close(0)
            ctx.term()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("paper", "demo_exam", "demo_wingman"), default="paper")
    ap.add_argument("--symbol", default="BTCUSD")
    ap.add_argument("--history-init", default=DEFAULT_HISTORY_INIT)
    ap.add_argument("--max-session-loss-usd", type=float, default=None, help="Optional session stop-loss USD (e.g. -5.0)")
    ap.add_argument("--shield-mode", choices=("hybrid", "pajzs", "legzsak", "off"), default="hybrid", help="Hybrid Pajzs-Légzsák mode")
    ap.add_argument("--tactic", choices=VALID_TACTICS, default="cfr_grpo_auto", help="Live 15s tactic (hot-switchable via Radar Panel)")
    ap.add_argument("--smoke-test", action="store_true", help="Warmup, score once, write status JSON, exit (0 MT5 cmds)")
    args = ap.parse_args()

    runner = WingmanAcademyRunner(
        mode="paper" if args.smoke_test else args.mode,
        symbol=args.symbol,
        max_session_loss_usd=args.max_session_loss_usd,
        shield_mode=args.shield_mode,
        tactic=args.tactic,
    )
    wm = runner.warmup(args.history_init)
    if args.smoke_test:
        print(json.dumps({"smoke_test": "PASS", **wm}, indent=2), flush=True)
        return
    runner.run_forever()


if __name__ == "__main__":
    main()
