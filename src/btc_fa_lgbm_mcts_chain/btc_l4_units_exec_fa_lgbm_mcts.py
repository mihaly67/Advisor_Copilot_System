#!/usr/bin/env python3
"""
btc_l4_units_exec_fa_lgbm_mcts.py
=================================
L4 ALÁRENDELT VÉGREHAJTÓ EGYSÉGEK + 1 VÉKONY FIZIKAI VÉSZFÉK — Kizárólag BTCUSD-re!

Szerep a parancsnoki láncban:
  [L2 Fa-LGBM] ──▶ [L3 BTC MCTS] ──▶ [L4 Egységek: Spearhead, Ambush, FlankDefense, HarvestTrail]
                                         └──▶ [BtcHardSafetyGuard] ──▶ MT5 EA parancsok

Minden végrehajtó egység szigorúan csak a saját feladatát végzi; egymást nem vétózhatják felül.
"""

import math
from collections import deque
from typing import Any

from btc_fa_lgbm_mcts_chain.btc_l1_recon_intel_fa_lgbm_mcts import BtcReconIntelSnapshot


def _resolve_cap(cfg: Any, field: str, default: int = 10) -> int:
    """0 vagy <=0 => korlátlan (999), pozitív egész => pontos felhasználói korlát."""
    if cfg is None:
        return default
    raw = getattr(cfg, field, default)
    try:
        v = default if raw is None else int(raw)
    except (TypeError, ValueError):
        v = default
    return 999 if v <= 0 else max(1, v)


def _organic_jitter(base: float, frac: float, *keys: float) -> float:
    """
    Determinisztikus, pszeudo-véletlen organikus eltolás azonos bot-ujjlenyomat (metronóm időzítés
    és merev árrács) elkerülésére: reprodukálható OOS-en, de élőben folyamatosan változik.
    """
    acc = 0.0
    for idx, val in enumerate(keys):
        acc += float(val) * (12.9898 + idx * 7.233)
    s = math.sin(acc * 43758.5453123)
    u = (s - math.floor(s)) * 2.0 - 1.0  # [-1.0, +1.0)
    return float(base) * (1.0 + float(frac) * u)


class BtcSpearheadUnit:
    """Csapásmérő Egység: irányított piaci belépés / pilóta támogatása (MARKET_BUY / MARKET_SELL)."""

    def __init__(self):
        self.last_exec_ts: float = 0.0
        self.last_jackson_ts: float = 0.0
        self.last_push_ts: float = 0.0
        self.last_mkt_dir: int = 0
        self._ask_wall_win = deque()
        self._bid_wall_win = deque()
        self._far_ask_win = deque()
        self._far_bid_win = deque()
        self._deception_buy_until: float = 0.0
        self._deception_sell_until: float = 0.0
        self._ui_pull_until: float = 0.0
        self._flicker_ask_ts = deque()
        self._flicker_bid_ts = deque()
        self._last_pull_desc: str = ""
        self.last_block_reason: str = ""
        self.last_deception_status: dict[str, Any] = {
            "active_buy_hold_s": 0.0,
            "active_sell_hold_s": 0.0,
            "ui_pull_hold_s": 0.0,
            "last_pull_desc": "",
            "flicker_ask_5m": 0,
            "flicker_bid_5m": 0,
        }

    def _update_deception_radar(
        self, sigint: dict[str, Any] | None, now_ts: float
    ) -> None:
        """Gördülő 15s Bálna-fal elrántás figyelő (közeli <=$280 12s taktikai zár + távoli villogás-radar)."""
        # Nem monoton időbélyeg (pl. replay váltás) esetén tiszta reset
        for win in (
            self._ask_wall_win,
            self._bid_wall_win,
            self._far_ask_win,
            self._far_bid_win,
        ):
            if win and now_ts < float(win[-1][0]):
                self._ask_wall_win.clear()
                self._bid_wall_win.clear()
                self._far_ask_win.clear()
                self._far_bid_win.clear()
                self._flicker_ask_ts.clear()
                self._flicker_bid_ts.clear()
                self._deception_buy_until = 0.0
                self._deception_sell_until = 0.0
                self._ui_pull_until = 0.0
                self._last_pull_desc = ""
                break

        if sigint and sigint.get("fresh"):
            wa = float(sigint.get("whale_ask_usd", 0.0) or 0.0)
            wb = float(sigint.get("whale_bid_usd", 0.0) or 0.0)
            wad = float(sigint.get("whale_ask_dist_usd", 9999.0) or 9999.0)
            wbd = float(sigint.get("whale_bid_dist_usd", 9999.0) or 9999.0)

            self._ask_wall_win.append((now_ts, wa if wad <= 280.0 else 0.0))
            self._bid_wall_win.append((now_ts, wb if wbd <= 280.0 else 0.0))
            self._far_ask_win.append((now_ts, wa))
            self._far_bid_win.append((now_ts, wb))

            for win in (
                self._ask_wall_win,
                self._bid_wall_win,
                self._far_ask_win,
                self._far_bid_win,
            ):
                while win and (now_ts - float(win[0][0])) > 15.0:
                    win.popleft()

            pk_a = max((x[1] for x in self._ask_wall_win), default=0.0)
            pk_b = max((x[1] for x in self._bid_wall_win), default=0.0)
            if pk_a >= 15e6 and 0.0 < wa <= 0.55 * pk_a:
                self._deception_buy_until = max(
                    self._deception_buy_until, now_ts + 12.0
                )
                self._last_pull_desc = f"ASK ${pk_a / 1e6:.1f}M→${wa / 1e6:.1f}M"
            if pk_b >= 15e6 and 0.0 < wb <= 0.55 * pk_b:
                self._deception_sell_until = max(
                    self._deception_sell_until, now_ts + 12.0
                )
                self._last_pull_desc = f"BID ${pk_b / 1e6:.1f}M→${wb / 1e6:.1f}M"

            pk_fa = max((x[1] for x in self._far_ask_win), default=0.0)
            pk_fb = max((x[1] for x in self._far_bid_win), default=0.0)
            if pk_fa >= 15e6 and 0.0 < wa <= 0.55 * pk_fa:
                if (not self._flicker_ask_ts) or (
                    now_ts - float(self._flicker_ask_ts[-1])
                ) >= 15.0:
                    self._flicker_ask_ts.append(now_ts)
                self._ui_pull_until = max(self._ui_pull_until, now_ts + 15.0)
                if (not self._last_pull_desc) or now_ts >= max(
                    self._deception_buy_until, self._deception_sell_until
                ):
                    self._last_pull_desc = f"ASK ${pk_fa / 1e6:.1f}M→${wa / 1e6:.1f}M"
            if pk_fb >= 15e6 and 0.0 < wb <= 0.55 * pk_fb:
                if (not self._flicker_bid_ts) or (
                    now_ts - float(self._flicker_bid_ts[-1])
                ) >= 15.0:
                    self._flicker_bid_ts.append(now_ts)
                self._ui_pull_until = max(self._ui_pull_until, now_ts + 15.0)
                if (not self._last_pull_desc) or now_ts >= max(
                    self._deception_buy_until, self._deception_sell_until
                ):
                    self._last_pull_desc = f"BID ${pk_fb / 1e6:.1f}M→${wb / 1e6:.1f}M"

        while (
            self._flicker_ask_ts and (now_ts - float(self._flicker_ask_ts[0])) > 300.0
        ):
            self._flicker_ask_ts.popleft()
        while (
            self._flicker_bid_ts and (now_ts - float(self._flicker_bid_ts[0])) > 300.0
        ):
            self._flicker_bid_ts.popleft()

        self.last_deception_status = {
            "active_buy_hold_s": round(max(0.0, self._deception_buy_until - now_ts), 1),
            "active_sell_hold_s": round(
                max(0.0, self._deception_sell_until - now_ts), 1
            ),
            "ui_pull_hold_s": round(max(0.0, self._ui_pull_until - now_ts), 1),
            "last_pull_desc": str(self._last_pull_desc),
            "flicker_ask_5m": len(self._flicker_ask_ts),
            "flicker_bid_5m": len(self._flicker_bid_ts),
        }

    def _is_deception_blocked(
        self, direction: int, blitz_trend_dir: int, now_ts: float
    ) -> bool:
        if blitz_trend_dir != 0 or direction == 0:
            return False
        if direction > 0 and now_ts < self._deception_buy_until:
            return True
        if direction < 0 and now_ts < self._deception_sell_until:
            return True
        return False

    def plan_commands(
        self,
        intel: BtcReconIntelSnapshot,
        cmd_out: dict[str, Any],
        mcts_plan: dict[str, Any],
        cfg: Any,
        now_ts: float,
        sigint: dict[str, Any] | None = None,
        bait_status: dict[str, Any] | None = None,
        doctrine_pressure: dict[str, Any] | None = None,
        be_protected_tks: set[int] | None = None,
        be_protected_ts: dict[int, float] | None = None,
        nn_ob: dict[str, Any] | None = None,
        last_hard_cut_ts: float = 0.0,
        last_hard_cut_dir: int = 0,
    ) -> list[tuple[str, str]]:
        cmds: list[tuple[str, str]] = []
        self.last_block_reason = ""
        self._update_deception_radar(sigint, now_ts)
        _fp_sp = mcts_plan.get("fortress") or {}
        _fp_sp_on = bool(_fp_sp.get("active"))
        entry_mode = str(getattr(cfg, "entry_mode", "hybrid")).lower()
        if entry_mode == "pending_only":
            self.last_block_reason = "ENTRY_MODE_PENDING_ONLY"
            return cmds

        # Szárnysegéd készenlétben (0 pilóta és autonomous kikapcsolva) nem nyit önálló piaci éket
        if intel.wingman_mode and intel.pilot_n == 0 and (not intel.autonomous_allowed):
            self.last_block_reason = "WINGMAN_IDLE_NO_PILOT"
            return cmds

        # Valódi AZINCOURT_HOLD (0) / DUNKIRK_EVACUATE (5) parancs-fegyelem: önálló módban TILOS megkerülni L4 oldalágon!
        pb_id_sp = int(cmd_out.get("playbook_id", 0) or 0)
        if intel.pilot_n == 0 and pb_id_sp in (0, 5):
            self.last_block_reason = "PB_HOLD_OR_EVAC"
            return cmds

        spd = max(1.0, float(getattr(cfg, "speed_mult", 1.0) or 1.0))
        cd_sec = max(10.0, 18.0 / min(1.8, spd))
        scale_dir = int(mcts_plan.get("scale_in_dir", 0))
        sig_fresh = bool(sigint and sigint.get("fresh"))
        short_lead = (
            float(sigint.get("short_lead_signal", 0.0) or 0.0) if sig_fresh else 0.0
        )
        obi5 = float(sigint.get("obi_5", 0.0) or 0.0) if sig_fresh else 0.0
        dp = doctrine_pressure or {}
        idle_sec = float(dp.get("idle_sec", 0.0) or 0.0)
        austerlitz_dir = int((bait_status or {}).get("austerlitz_dir", 0) or 0)
        raid_dir = int(cmd_out.get("raid_dir", 0) or 0)
        blitz_trend_dir = int(cmd_out.get("blitz_trend_dir", 0) or 0)
        slow_trend_dir = int(cmd_out.get("slow_trend_dir", 0) or 0)
        slow_pb_dir = int(cmd_out.get("slow_pb_dir", 0) or 0)
        chop_hour = bool(cmd_out.get("chop_hour_active", False))
        strike_wave_dir = int(cmd_out.get("strike_wave_dir", 0) or 0)
        pressure_level = int(cmd_out.get("pressure_level", 0) or 0)
        if be_protected_ts is not None:
            prot_set = {
                tk
                for tk in (be_protected_tks or set())
                if (now_ts - float(be_protected_ts.get(tk, 0.0))) >= 3.0
            }
        else:
            prot_set = set(be_protected_tks or set())

        eff_dir = scale_dir
        is_austerlitz_direct = False
        is_idle_probe = False
        is_pilot_support = False
        pilot_dir = int(intel.pilot_dir or 0)
        pilot_side_str = "BUY" if pilot_dir > 0 else ("SELL" if pilot_dir < 0 else "")
        cur_bot_pilot = (
            sum(1 for p in intel.bot_pos if p.get("type") == pilot_side_str)
            if pilot_dir != 0
            else 0
        )
        is_blitz_strike = bool(eff_dir != 0 and eff_dir == blitz_trend_dir)
        is_raid_strike = bool(
            eff_dir != 0 and (eff_dir == raid_dir or eff_dir == blitz_trend_dir)
        )
        is_pressure_strike = bool(
            eff_dir != 0 and eff_dir == strike_wave_dir and pressure_level >= 1
        )
        is_slow_pb_strike = bool(eff_dir != 0 and eff_dir == slow_pb_dir)
        max_pos_cfg_top = _resolve_cap(cfg, "max_pos", 10)
        if eff_dir == 0 and blitz_trend_dir != 0 and (not intel.hmm_shock_against):
            b_side = "BUY" if blitz_trend_dir > 0 else "SELL"
            b_same = [p for p in intel.live_positions if p.get("type") == b_side]
            b_same_pl = sum(float(p.get("pnl_usd", 0.0) or 0.0) for p in b_same)
            if len(b_same) == 0 or (
                len(b_same) < max_pos_cfg_top and b_same_pl >= -0.35
            ):
                eff_dir = blitz_trend_dir
                is_blitz_strike = True
                is_raid_strike = True
        if (
            eff_dir == 0
            and strike_wave_dir != 0
            and pressure_level >= 1
            and (not intel.hmm_shock_against)
        ):
            p_side = "BUY" if strike_wave_dir > 0 else "SELL"
            p_same = [p for p in intel.live_positions if p.get("type") == p_side]
            p_same_pl = sum(float(p.get("pnl_usd", 0.0) or 0.0) for p in p_same)
            if len(p_same) == 0 or (
                len(p_same) < max_pos_cfg_top and p_same_pl >= -0.35
            ):
                eff_dir = strike_wave_dir
                is_pressure_strike = True
                is_raid_strike = True
                if eff_dir == blitz_trend_dir:
                    is_blitz_strike = True
        if eff_dir == 0 and raid_dir != 0 and (not intel.hmm_shock_against):
            r_side = "BUY" if raid_dir > 0 else "SELL"
            r_same = [p for p in intel.live_positions if p.get("type") == r_side]
            r_same_pl = sum(float(p.get("pnl_usd", 0.0) or 0.0) for p in r_same)
            r_opp_pl = intel.sell_pl if raid_dir > 0 else intel.buy_pl
            if (
                len(intel.live_positions) == 0
                or (1 <= len(r_same) < max_pos_cfg_top and r_same_pl >= -0.35)
                or (
                    len(r_same) < max_pos_cfg_top
                    and r_opp_pl <= -0.80
                    and r_same_pl >= -0.35
                )
            ):
                eff_dir = raid_dir
                is_raid_strike = True
                if eff_dir == blitz_trend_dir:
                    is_blitz_strike = True
        if eff_dir == 0 and slow_pb_dir != 0 and (not intel.hmm_shock_against):
            s_side = "BUY" if slow_pb_dir > 0 else "SELL"
            s_same = [p for p in intel.live_positions if p.get("type") == s_side]
            s_same_pl = sum(float(p.get("pnl_usd", 0.0) or 0.0) for p in s_same)
            if len(intel.live_positions) == 0 or (
                len(s_same) < max_pos_cfg_top and s_same_pl >= -0.35
            ):
                eff_dir = slow_pb_dir
                is_slow_pb_strike = True
        if (
            eff_dir == 0
            and len(intel.live_positions) < max_pos_cfg_top
            and austerlitz_dir != 0
            and sig_fresh
            and (short_lead * austerlitz_dir >= 0.20 or obi5 * austerlitz_dir >= 0.28)
            and (not intel.hmm_shock_against)
        ):
            eff_dir = austerlitz_dir
            is_austerlitz_direct = True
        elif (
            eff_dir == 0
            and len(intel.live_positions) == 0
            and idle_sec >= 30.0
            and (
                not (
                    intel.pilot_n == 0
                    and (chop_hour or int(getattr(intel, "mh_bar_count", 0) or 0) >= 25)
                )
            )
            and (not intel.hmm_shock_against)
            and int(cmd_out.get("cmd_dir", 0) or 0) != 0
            and int(cmd_out.get("playbook_id", 0) or 0) in (1, 2, 3)
        ):
            eff_dir = int(cmd_out["cmd_dir"])
            is_idle_probe = True
        is_kentaur_sp = bool(getattr(cfg, "sl_duelist_mode", False))
        if (
            eff_dir == 0
            and intel.pilot_n > 0
            and pilot_dir != 0
            and (not intel.hmm_shock_against)
            and int(cmd_out.get("playbook_id", 0) or 0) != 5
            and (blitz_trend_dir == 0 or blitz_trend_dir == pilot_dir)
            and intel.pilot_pnl_usd >= (-0.25 if is_kentaur_sp else -0.35)
            and cur_bot_pilot < (2 if is_kentaur_sp else 3)
        ):
            nn_fresh_p = bool(nn_ob and nn_ob.get("nn_fresh"))
            nn_e180_p = (
                (float(nn_ob.get("nn_edge_180s", 0.0) or 0.0) * pilot_dir)
                if nn_fresh_p
                else 0.0
            )
            sig_p_ok = bool(
                sig_fresh
                and ((short_lead * pilot_dir) >= 0.10 or (obi5 * pilot_dir) >= 0.18)
            )
            abs_p_ok = bool(
                sig_fresh
                and (float(sigint.get("absorption_score", 0.0) or 0.0) * pilot_dir)
                >= 0.65
            )
            kentaur_align_ok = bool(
                is_kentaur_sp
                and (
                    intel.smc_dir == pilot_dir
                    or (intel.tcn_dir == pilot_dir and intel.smc_dir != -pilot_dir)
                )
            )
            if kentaur_align_ok or (
                (not is_kentaur_sp)
                and (
                    intel.signal_dir == pilot_dir
                    or (intel.composite_score * pilot_dir) >= 0.08
                    or sig_p_ok
                    or nn_e180_p >= 0.08
                    or abs_p_ok
                )
            ):
                eff_dir = pilot_dir
                is_pilot_support = True
        if eff_dir != 0 and intel.pilot_n > 0 and eff_dir == pilot_dir:
            is_pilot_support = True

        # SG10B: Gerilla azonnali ellenirányú fordulás HARD_COUNTER_CUT után (T2 Vág+Fordul)
        is_hc_guerrilla_flip = False
        hc_rev_dir = -int(last_hard_cut_dir or 0)
        if (
            last_hard_cut_ts > 0.0
            and 0.0 <= (now_ts - float(last_hard_cut_ts)) <= 25.0
            and len(intel.live_positions) == 0
            and intel.pilot_n == 0
            and (not intel.hmm_shock_against)
            and hc_rev_dir != 0
            and (intel.r_15s * hc_rev_dir) >= max(10.0, 0.22 * intel.atr_m1)
            and (intel.r_1m * hc_rev_dir) >= max(22.0, 0.50 * intel.atr_m1)
            and intel.smc_dir != -hc_rev_dir
            and intel.tcn_dir != -hc_rev_dir
            and (intel.composite_score * hc_rev_dir) >= 0.14
        ):
            is_hc_guerrilla_flip = True
            if eff_dir == 0:
                eff_dir = hc_rev_dir

        _eff_side_cd = "BUY" if eff_dir > 0 else ("SELL" if eff_dir < 0 else "")
        _same_open_for_cd = (
            sum(1 for p in intel.live_positions if p.get("type") == _eff_side_cd)
            if _eff_side_cd
            else 0
        )
        _has_prot_same_cd = bool(
            eff_dir != 0
            and any(
                p.get("type") == _eff_side_cd
                and int(p.get("ticket", 0) or 0) in prot_set
                for p in intel.live_positions
            )
        )
        raid_cd_sec = max(6.0, min(8.0, cd_sec * 0.5))
        if is_hc_guerrilla_flip and eff_dir == hc_rev_dir:
            eff_cd_sec = 4.0
        elif is_pressure_strike and _same_open_for_cd >= 1:
            base_cd = 4.5 if pressure_level >= 2 else 5.5
            eff_cd_sec = max(
                3.4,
                _organic_jitter(
                    base_cd, 0.18, self.last_exec_ts, float(_same_open_for_cd)
                ),
            )
        elif (is_raid_strike or is_blitz_strike) and _has_prot_same_cd:
            eff_cd_sec = max(
                5.8,
                _organic_jitter(
                    raid_cd_sec, 0.15, self.last_exec_ts, float(_same_open_for_cd)
                ),
            )
        elif (
            (not is_raid_strike)
            and (not is_blitz_strike)
            and (not is_pressure_strike)
            and (not is_slow_pb_strike)
            and (not is_pilot_support)
            and intel.pilot_n == 0
            and _same_open_for_cd == 0
        ):
            _mtf_cd = abs(float(intel.vec34[11]))
            if intel.atr_m1 < 55.0 and _mtf_cd < 0.40:
                eff_cd_sec = max(
                    31.0,
                    _organic_jitter(
                        35.0, 0.11, self.last_exec_ts, float(_same_open_for_cd)
                    ),
                )
            else:
                eff_cd_sec = max(
                    22.0,
                    _organic_jitter(
                        24.0, 0.12, self.last_exec_ts, float(_same_open_for_cd)
                    ),
                )
        else:
            eff_cd_sec = max(
                8.8,
                _organic_jitter(
                    cd_sec, 0.18, self.last_exec_ts, float(_same_open_for_cd)
                ),
            )
        if eff_dir == 0:
            self.last_block_reason = f"NO_EFF_DIR(pb={pb_id_sp},scale={scale_dir},raid={raid_dir},blitz={blitz_trend_dir})"
        elif (now_ts - self.last_exec_ts) < eff_cd_sec:
            self.last_block_reason = f"EXEC_COOLDOWN({max(0.0, eff_cd_sec - (now_ts - self.last_exec_ts)):.0f}s)"
        if eff_dir != 0 and (now_ts - self.last_exec_ts) >= eff_cd_sec:
            austerlitz_ok = bool(
                is_austerlitz_direct
                or (
                    len(intel.live_positions) == 0
                    and bait_status
                    and austerlitz_dir == eff_dir
                    and sig_fresh
                    and (short_lead * eff_dir) >= 0.20
                )
            )
            sig_confirms = bool(
                sig_fresh
                and ((short_lead * eff_dir) >= 0.14 or (obi5 * eff_dir) >= 0.22)
            )
            idle_probe_ok = bool(
                (idle_sec >= 30.0)
                and ((intel.composite_score * eff_dir) >= 0.08 or sig_confirms)
            )
            # Nyitó csapás fegyelem (üres harctéren + nyitott könyvnél tiltott a vesztős/ellenoldali rajtaütés kioltása)
            allow_open = True
            _allow_hc_rev = bool(
                last_hard_cut_ts > 0.0
                and (now_ts - float(last_hard_cut_ts)) < 60.0
                and eff_dir == -int(last_hard_cut_dir or 0)
            )
            if (
                self.last_mkt_dir != 0
                and eff_dir == -self.last_mkt_dir
                and (now_ts - self.last_exec_ts) < 45.0
                and (not _allow_hc_rev)
            ):
                allow_open = False
                self.last_block_reason = "FLIP_COOLDOWN_45S"
            if allow_open and len(intel.live_positions) >= 1:
                opp_side_chk = "SELL" if eff_dir > 0 else "BUY"
                same_side_chk = "BUY" if eff_dir > 0 else "SELL"
                opp_lots_chk = sum(
                    float(p.get("lot", 0.01) or 0.01)
                    for p in intel.live_positions
                    if p.get("type") == opp_side_chk
                )
                same_lots_chk = sum(
                    float(p.get("lot", 0.01) or 0.01)
                    for p in intel.live_positions
                    if p.get("type") == same_side_chk
                )
                if (
                    (opp_lots_chk - same_lots_chk) >= 0.05 - 1e-6
                    or (intel.pilot_n > 0 and intel.pilot_dir == -eff_dir)
                    or (
                        intel.pilot_n == 0
                        and (not is_pilot_support)
                        and opp_lots_chk > 1e-6
                    )
                ):
                    allow_open = False
                    self.last_block_reason = "OPP_POS_LOCK"
            if allow_open and len(intel.live_positions) == 0:
                if (
                    intel.pilot_n == 0
                    and (not is_pilot_support)
                    and last_hard_cut_ts > 0.0
                ):
                    since_hc = now_ts - float(last_hard_cut_ts)
                    _hc_cd_s = 75.0 if _fp_sp_on else 45.0
                    if eff_dir == int(last_hard_cut_dir or 0) and since_hc < _hc_cd_s:
                        allow_open = False
                        self.last_block_reason = "HARD_CUT_COOLDOWN"
                if (
                    allow_open
                    and _fp_sp_on
                    and intel.pilot_n == 0
                    and (not is_pilot_support)
                    and eff_dir != 0
                    and (intel.r_15s * eff_dir) <= -max(15.0, 0.32 * intel.atr_m1)
                    and (intel.r_1m * eff_dir) <= -max(25.0, 0.50 * intel.atr_m1)
                ):
                    allow_open = False
                    self.last_block_reason = "POKER_FAST_FLIP_VETO"
                box_pos = float(intel.vec34[0])
                mtf_drift = float(intel.vec34[11])
                if is_blitz_strike:
                    req_align = 0.0
                    if (
                        intel.pilot_n == 0
                        and (not is_pilot_support)
                        and intel.atr_m1 >= 95.0
                    ):
                        req_comp = 0.18
                        min_mtf_allow = 0.10
                    else:
                        req_comp = 0.06
                        min_mtf_allow = -0.15
                elif is_slow_pb_strike:
                    # Tisztább eső-kés védelem: erősebb 1m fordulat kell + TCN/SMC nem állhat teljes frontális ellentétben
                    slow_tcn_ok = intel.tcn_dir != -eff_dir
                    slow_smc_bad = (
                        intel.smc_dir == -eff_dir and (mtf_drift * eff_dir) < -0.30
                    )
                    slow_r1m_ok = (intel.r_1m * eff_dir) >= max(
                        12.0, 0.28 * intel.atr_m1
                    )
                    if (not slow_tcn_ok) or slow_smc_bad or (not slow_r1m_ok):
                        allow_open = False
                    req_align = 0.0
                    req_comp = -0.35
                    min_mtf_allow = -0.55
                elif is_hc_guerrilla_flip and eff_dir == hc_rev_dir:
                    req_align = 0.0
                    req_comp = 0.14
                    min_mtf_allow = -0.35
                elif is_raid_strike:
                    req_align = 0.0
                    req_comp = (
                        0.22 if (intel.pilot_n == 0 and intel.atr_m1 >= 95.0) else 0.18
                    )
                    min_mtf_allow = (
                        0.10 if (intel.pilot_n == 0 and intel.atr_m1 >= 95.0) else -0.25
                    )
                else:
                    req_align = (
                        0.0
                        if (austerlitz_ok or idle_probe_ok or sig_confirms)
                        else 0.50
                    )
                    req_comp = (
                        0.12
                        if (austerlitz_ok or idle_probe_ok)
                        else (0.14 if sig_confirms else 0.24)
                    )
                    if (
                        intel.pilot_n == 0
                        and (not is_pilot_support)
                        and (not austerlitz_ok)
                    ):
                        req_align = max(req_align, 0.45)
                        req_comp = max(req_comp, 0.24)
                    min_mtf_allow = -0.35
                nn_fresh_l1 = bool(nn_ob and nn_ob.get("nn_fresh"))
                nn_e180_l1 = (
                    (float(nn_ob.get("nn_edge_180s", 0.0) or 0.0) * eff_dir)
                    if nn_fresh_l1
                    else 0.0
                )
                nn_rev_l1 = (
                    (float(nn_ob.get("nn_rev_signal", 0.0) or 0.0) * eff_dir)
                    if nn_fresh_l1
                    else 0.0
                )
                chop_hour_blk = bool(
                    intel.pilot_n == 0
                    and (not is_pilot_support)
                    and chop_hour
                    and (not (is_blitz_strike and (mtf_drift * eff_dir) >= 0.35))
                    and not (nn_fresh_l1 and nn_e180_l1 >= 0.34)
                )
                counter_slow_trend_blk = bool(
                    intel.pilot_n == 0
                    and (not is_pilot_support)
                    and slow_trend_dir != 0
                    and eff_dir == -slow_trend_dir
                    and (not is_blitz_strike)
                    and not (nn_fresh_l1 and nn_e180_l1 >= 0.34 and nn_rev_l1 >= 0.25)
                )
                quiet_spread_chop_blk = bool(
                    intel.pilot_n == 0
                    and (not is_pilot_support)
                    and (not is_slow_pb_strike)
                    and blitz_trend_dir == 0
                    and not (nn_fresh_l1 and nn_e180_l1 >= 0.16)
                    and (
                        (
                            intel.atr_m1 < 50.0
                            and abs(mtf_drift) < 0.25
                            and (intel.composite_score * eff_dir) < 0.38
                            and not (sig_fresh and (short_lead * eff_dir) >= 0.45)
                        )
                        or (
                            intel.atr_m1 < 55.0
                            and abs(mtf_drift) < 0.40
                            and (intel.composite_score * eff_dir) < 0.32
                            and not (sig_fresh and (short_lead * eff_dir) >= 0.28)
                        )
                    )
                )
                low_atr_chop_weak = bool(
                    (not is_slow_pb_strike)
                    and (not (is_hc_guerrilla_flip and eff_dir == hc_rev_dir))
                    and (
                        quiet_spread_chop_blk
                        or (
                            intel.pilot_n == 0
                            and (not is_pilot_support)
                            and intel.atr_m1 < 65.0
                            and blitz_trend_dir == 0
                            and abs(mtf_drift) < 0.35
                            and (intel.composite_score * eff_dir) < 0.28
                            and not (sig_fresh and (short_lead * eff_dir) >= 0.25)
                        )
                    )
                )
                smc_tcn_conflict_l4 = bool(
                    intel.pilot_n == 0
                    and (not is_pilot_support)
                    and (not is_blitz_strike)
                    and intel.smc_dir != 0
                    and intel.tcn_dir != 0
                    and intel.smc_dir == -intel.tcn_dir
                )
                counter_smc_l1_blk = bool(
                    intel.pilot_n == 0
                    and (not is_pilot_support)
                    and (not is_blitz_strike)
                    and (not is_slow_pb_strike)
                    and intel.smc_dir == -eff_dir
                )
                cvd15_now_l4 = (
                    float(sigint.get("cvd_15s_btc", 0.0) or 0.0) if sig_fresh else 0.0
                )
                counter_cvd_l1_blk = bool(
                    intel.pilot_n == 0
                    and (not is_pilot_support)
                    and sig_fresh
                    and (cvd15_now_l4 * eff_dir) <= -12.0
                )
                blitz_double_opposed = bool(
                    intel.pilot_n == 0
                    and (not is_pilot_support)
                    and (is_blitz_strike or is_raid_strike)
                    and intel.smc_dir == -eff_dir
                    and intel.tcn_dir == -eff_dir
                )
                blitz_megavol_opposed = bool(
                    intel.pilot_n == 0
                    and (not is_pilot_support)
                    and (is_blitz_strike or is_raid_strike)
                    and intel.atr_m1 >= 95.0
                    and (
                        intel.smc_dir == -eff_dir
                        or (
                            intel.tcn_dir == -eff_dir
                            and (intel.tcn_edge * eff_dir) <= -0.10
                        )
                        or (
                            scale_dir != eff_dir
                            and (intel.smc_dir != eff_dir or intel.tcn_dir != eff_dir)
                        )
                    )
                )
                if (
                    intel.alignment_score < req_align
                    or (intel.composite_score * eff_dir) < req_comp
                    or low_atr_chop_weak
                    or chop_hour_blk
                    or counter_slow_trend_blk
                    or smc_tcn_conflict_l4
                    or counter_smc_l1_blk
                    or counter_cvd_l1_blk
                    or blitz_double_opposed
                    or blitz_megavol_opposed
                    or (
                        (not is_blitz_strike)
                        and (not is_slow_pb_strike)
                        and intel.smc_dir == -eff_dir
                        and (intel.composite_score * eff_dir) < 0.16
                    )
                    or (
                        (box_pos * eff_dir)
                        > (
                            1.75
                            if (is_blitz_strike or is_slow_pb_strike)
                            else (
                                1.65
                                if (is_hc_guerrilla_flip and eff_dir == hc_rev_dir)
                                else 1.25
                            )
                        )
                    )
                    or (mtf_drift * eff_dir) < min_mtf_allow
                    or intel.hmm_shock_against
                ):
                    allow_open = False
                    if not self.last_block_reason:
                        _r1: list[str] = []
                        if intel.alignment_score < req_align:
                            _r1.append("LOW_ALIGN")
                        if (intel.composite_score * eff_dir) < req_comp:
                            _r1.append("LOW_COMP")
                        if low_atr_chop_weak:
                            _r1.append("LOW_ATR_CHOP")
                        if chop_hour_blk:
                            _r1.append("CHOP_HOUR")
                        if counter_slow_trend_blk:
                            _r1.append("CTR_SLOW_TREND")
                        if smc_tcn_conflict_l4:
                            _r1.append("SMC_TCN_CONFLICT")
                        if counter_smc_l1_blk:
                            _r1.append("CTR_SMC")
                        if counter_cvd_l1_blk:
                            _r1.append("CTR_CVD")
                        if blitz_double_opposed or blitz_megavol_opposed:
                            _r1.append("BLITZ_OPP")
                        _box_cap_d = (
                            1.75 if (is_blitz_strike or is_slow_pb_strike) else 1.25
                        )
                        if (box_pos * eff_dir) > _box_cap_d:
                            _r1.append("BOX_CAP")
                        if (mtf_drift * eff_dir) < min_mtf_allow:
                            _r1.append("MTF_DRIFT")
                        if intel.hmm_shock_against:
                            _r1.append("HMM_SHOCK")
                        self.last_block_reason = ",".join(_r1[:3]) or "L1_FILTER"
            elif allow_open and len(intel.live_positions) >= 1:
                side_chk = "BUY" if eff_dir > 0 else "SELL"
                same_side_pos = [
                    p for p in intel.live_positions if p.get("type") == side_chk
                ]
                same_side_pl = sum(
                    float(p.get("pnl_usd", 0.0) or 0.0) for p in same_side_pos
                )
                max_pos_cfg = _resolve_cap(cfg, "max_pos", 10)
                side_pos_cap = max_pos_cfg
                if len(same_side_pos) >= 1:
                    # Szabad többhullámos éles belépés: nem blokkolja a NEED_BE_SL_SHIELD,
                    # csak a felhasználói side_pos_cap és a mély mínuszba átlagolás elleni -0.50$ védőfék.
                    if is_pilot_support:
                        if (
                            len(same_side_pos) >= side_pos_cap
                            or intel.pilot_pnl_usd < -0.50
                            or same_side_pl < -0.50
                        ):
                            allow_open = False
                            self.last_block_reason = (
                                "SIDE_POS_CAP"
                                if len(same_side_pos) >= side_pos_cap
                                else "LOW_SIDE_PL"
                            )
                    elif len(same_side_pos) >= side_pos_cap:
                        allow_open = False
                        self.last_block_reason = "SIDE_POS_CAP"
                    elif same_side_pl < -0.50:
                        allow_open = False
                        self.last_block_reason = "LOW_SIDE_PL"
                    if (
                        allow_open
                        and len(same_side_pos) >= 1
                        and (not is_pilot_support)
                        and intel.pilot_n == 0
                    ):
                        box_pos_p = float(intel.vec34[0])
                        zone_imb_p = float(intel.vec34[6])
                        sweep_dir_p = float(intel.vec34[7])
                        fut15_p = (
                            (float(sigint.get("fut_ret_15s", 0.0) or 0.0) * eff_dir)
                            if sig_fresh
                            else 0.0
                        )
                        fut60_p = (
                            (float(sigint.get("fut_ret_60s", 0.0) or 0.0) * eff_dir)
                            if sig_fresh
                            else 0.0
                        )
                        fut300_p = (
                            (float(sigint.get("fut_ret_300s", 0.0) or 0.0) * eff_dir)
                            if sig_fresh
                            else 0.0
                        )
                        cvd15_p = (
                            float(sigint.get("cvd_15s_btc", 0.0) or 0.0)
                            if sig_fresh
                            else 0.0
                        )
                        ex_fade_p = (
                            (
                                float(sigint.get("exhaustion_fade_signal", 0.0) or 0.0)
                                * eff_dir
                            )
                            if sig_fresh
                            else 0.0
                        )
                        peak_blowoff_p = bool(
                            sig_fresh
                            and (
                                (
                                    fut300_p >= max(200.0, 2.35 * intel.atr_m1)
                                    and (
                                        fut15_p < 10.0
                                        or ex_fade_p <= -0.30
                                        or (cvd15_p * eff_dir) <= 0.0
                                    )
                                )
                                or (
                                    fut60_p >= max(85.0, 1.45 * intel.atr_m1)
                                    and (cvd15_p * eff_dir) <= 0.0
                                )
                            )
                        )
                        blowoff_spike_l2 = bool(
                            (intel.r_15s * eff_dir) >= max(42.0, 1.10 * intel.atr_m1)
                            and same_side_pl >= 0.65
                        )
                        if (
                            intel.smc_dir == -eff_dir
                            or intel.tcn_dir == -eff_dir
                            or (sweep_dir_p * eff_dir) <= -0.5
                            or (box_pos_p * eff_dir) >= 1.15
                            or (zone_imb_p * eff_dir) <= -0.55
                            or peak_blowoff_p
                            or blowoff_spike_l2
                        ):
                            allow_open = False  # Csúcs-engedelmesség: TILOS L2+ piramis sweep/SMC/TCN ellentét vagy kimerülés/blow-off mellett!
                            self.last_block_reason = (
                                "PEAK_OBED_L2(smc/tcn/sweep/blowoff)"
                            )
                nn_fresh_chk = bool(nn_ob and nn_ob.get("nn_fresh"))
                nn_e180_chk = (
                    (float(nn_ob.get("nn_edge_180s", 0.0) or 0.0) * eff_dir)
                    if nn_fresh_chk
                    else 0.0
                )
                abs_p_chk = bool(
                    sig_fresh
                    and (float(sigint.get("absorption_score", 0.0) or 0.0) * eff_dir)
                    >= 0.65
                )
                mtf_d_sp = float(intel.vec34[11])
                fut300_sp = (
                    (float(sigint.get("fut_ret_300s", 0.0) or 0.0) * eff_dir)
                    if sig_fresh
                    else 0.0
                )
                counter_waterfall_blk = bool(
                    (not is_pilot_support)
                    and len(same_side_pos) == 0
                    and (mtf_d_sp * eff_dir) <= -0.52
                    and (
                        (sig_fresh and fut300_sp <= -max(120.0, 1.80 * intel.atr_m1))
                        or ((intel.r_1m * eff_dir) <= -max(35.0, 0.70 * intel.atr_m1))
                    )
                )
                if allow_open and (
                    intel.hmm_shock_against
                    or counter_waterfall_blk
                    or (
                        (not is_pilot_support)
                        and len(same_side_pos) >= 1
                        and same_side_pl < -0.15
                    )
                    or (
                        (is_raid_strike or is_blitz_strike)
                        and len(same_side_pos) >= 1
                        and (now_ts - self.last_exec_ts) < eff_cd_sec
                    )
                    or (
                        (not is_raid_strike)
                        and (not is_blitz_strike)
                        and (not is_pilot_support)
                        and (intel.composite_score * eff_dir) < 0.14
                        and (not sig_confirms)
                    )
                    or (
                        is_pilot_support
                        and (
                            not (
                                is_kentaur_sp
                                and cur_bot_pilot < 2
                                and intel.smc_dir != -eff_dir
                                and intel.tcn_dir != -eff_dir
                                and intel.pilot_pnl_usd >= -0.25
                            )
                        )
                        and (intel.composite_score * eff_dir) < 0.08
                        and (not sig_confirms)
                        and nn_e180_chk < 0.08
                        and (not abs_p_chk)
                    )
                    or (
                        (not is_blitz_strike)
                        and (not (is_pilot_support and abs_p_chk))
                        and intel.smc_dir == -eff_dir
                        and (intel.composite_score * eff_dir) < 0.18
                    )
                ):
                    allow_open = False
                    if not self.last_block_reason:
                        _r2: list[str] = []
                        if intel.hmm_shock_against:
                            _r2.append("HMM_SHOCK")
                        if counter_waterfall_blk:
                            _r2.append("CTR_WATERFALL")
                        if (
                            (not is_pilot_support)
                            and len(same_side_pos) >= 1
                            and same_side_pl < -0.15
                        ):
                            _r2.append("SIDE_IN_LOSS")
                        if (
                            (is_raid_strike or is_blitz_strike)
                            and len(same_side_pos) >= 1
                            and (now_ts - self.last_exec_ts) < eff_cd_sec
                        ):
                            _r2.append("RAID_CD")
                        if (
                            (not is_raid_strike)
                            and (not is_blitz_strike)
                            and (not is_pilot_support)
                            and (intel.composite_score * eff_dir) < 0.14
                            and (not sig_confirms)
                        ):
                            _r2.append("WEAK_COMP")
                        if (
                            (not is_blitz_strike)
                            and intel.smc_dir == -eff_dir
                            and (intel.composite_score * eff_dir) < 0.18
                        ):
                            _r2.append("CTR_SMC_L2")
                        self.last_block_reason = ",".join(_r2[:3]) or "L2_FILTER"

            if allow_open:
                side = "BUY" if eff_dir > 0 else "SELL"
                ref_px = intel.ask if side == "BUY" else intel.bid
                same_open_cnt = sum(
                    1 for p in intel.live_positions if p.get("type") == side
                )
                # Kimerülés- és Mély-L2 csapda-gát: 1. lábon (0.22) és 2–5. piramislábon (0.28 / fal) is véd csúcsba vétel ellen
                if allow_open:
                    fut_300_d = (
                        (float(sigint.get("fut_ret_300s", 0.0) or 0.0) * eff_dir)
                        if sig_fresh
                        else 0.0
                    )
                    fut_15_d = (
                        (float(sigint.get("fut_ret_15s", 0.0) or 0.0) * eff_dir)
                        if sig_fresh
                        else 0.0
                    )
                    ex_fade_d = (
                        (
                            float(sigint.get("exhaustion_fade_signal", 0.0) or 0.0)
                            * eff_dir
                        )
                        if sig_fresh
                        else 0.0
                    )
                    nn_fresh_s = bool(nn_ob and nn_ob.get("nn_fresh"))
                    nn_rev_d = (
                        (float(nn_ob.get("nn_rev_signal", 0.0) or 0.0) * eff_dir)
                        if nn_fresh_s
                        else 0.0
                    )
                    nn_edge_180_d = (
                        (float(nn_ob.get("nn_edge_180s", 0.0) or 0.0) * eff_dir)
                        if nn_fresh_s
                        else 0.0
                    )
                    obi_0_25_s = (
                        float(sigint.get("obi_0_25", 0.0) or 0.0) if sig_fresh else 0.0
                    )
                    obi_150_500_s = (
                        float(sigint.get("obi_150_500", 0.0) or 0.0)
                        if sig_fresh
                        else 0.0
                    )
                    dbid_500_s = (
                        max(0.0, float(sigint.get("deep_bid_btc_500", 0.0) or 0.0))
                        if sig_fresh
                        else 0.0
                    )
                    dask_500_s = (
                        max(0.0, float(sigint.get("deep_ask_btc_500", 0.0) or 0.0))
                        if sig_fresh
                        else 0.0
                    )
                    d500_imb_s = (
                        (
                            (dbid_500_s - dask_500_s)
                            / max(1.0, dbid_500_s + dask_500_s + 1.0)
                        )
                        if sig_fresh
                        else 0.0
                    )
                    spf_s = (
                        float(sigint.get("spoof_pull_score", 0.0) or 0.0)
                        if sig_fresh
                        else 0.0
                    )
                    local_confluence_ok = bool(
                        intel.smc_dir == eff_dir
                        and (
                            intel.tcn_dir == eff_dir
                            or (intel.tcn_edge * eff_dir) >= 0.06
                        )
                    )
                    skip_noisy_ob = bool(local_confluence_ok and (not nn_fresh_s))
                    if same_open_cnt == 0:
                        deep_l2_trap = bool(
                            (nn_fresh_s and nn_edge_180_d <= -0.22)
                            or (
                                (not skip_noisy_ob)
                                and sig_fresh
                                and ((obi_0_25_s - obi_150_500_s) * eff_dir >= 0.35)
                                and (d500_imb_s * eff_dir <= -0.15)
                            )
                            or (
                                (not skip_noisy_ob)
                                and sig_fresh
                                and (spf_s * eff_dir) >= 0.35
                            )
                        )
                        nn_no_edge_l1 = bool(
                            (not skip_noisy_ob)
                            and intel.pilot_n == 0
                            and (not is_pilot_support)
                            and nn_fresh_s
                            and (not is_blitz_strike)
                            and (not is_slow_pb_strike)
                            and nn_edge_180_d < 0.10
                            and nn_rev_d < 0.28
                        )
                        exhausted_move = bool(
                            sig_fresh
                            and fut_300_d >= max(215.0, 2.35 * intel.atr_m1)
                            and (
                                fut_15_d < 12.0
                                or ex_fade_d <= -0.30
                                or (nn_fresh_s and nn_rev_d <= -0.35)
                            )
                        )
                        mh_bar_cnt_s = int(getattr(intel, "mh_bar_count", 0) or 0)
                        chase_5m_blk = bool(
                            intel.pilot_n == 0
                            and (not is_pilot_support)
                            and (not (is_blitz_strike and nn_fresh_s))
                            and mh_bar_cnt_s >= 25
                            and (not is_slow_pb_strike)
                            and sig_fresh
                            and fut_300_d >= max(145.0, 2.10 * intel.atr_m1)
                            and not (nn_fresh_s and nn_edge_180_d >= 0.30)
                        )
                        if (
                            exhausted_move
                            or (nn_fresh_s and nn_rev_d <= -0.50)
                            or deep_l2_trap
                            or nn_no_edge_l1
                            or chase_5m_blk
                        ):
                            allow_open = False
                            if not self.last_block_reason:
                                _r3: list[str] = []
                                if exhausted_move:
                                    _r3.append("EXHAUSTED")
                                if nn_fresh_s and nn_rev_d <= -0.50:
                                    _r3.append("NN_REV")
                                if deep_l2_trap:
                                    _r3.append("DEEP_L2_TRAP")
                                if nn_no_edge_l1:
                                    _r3.append("NN_NO_EDGE")
                                if chase_5m_blk:
                                    _r3.append("CHASE_5M")
                                self.last_block_reason = (
                                    ",".join(_r3[:3]) or "DEEP_L2_FILTER"
                                )
                    else:
                        pyr_trap = bool(
                            (nn_fresh_s and nn_edge_180_d <= -0.28)
                            or (
                                sig_fresh
                                and ((obi_0_25_s - obi_150_500_s) * eff_dir >= 0.45)
                                and (d500_imb_s * eff_dir <= -0.20)
                            )
                            or (sig_fresh and (spf_s * eff_dir) >= 0.40)
                            or (
                                sig_fresh
                                and fut_300_d >= max(240.0, 2.4 * intel.atr_m1)
                                and nn_fresh_s
                                and nn_edge_180_d <= -0.20
                            )
                        )
                        if pyr_trap or (nn_fresh_s and nn_rev_d <= -0.50):
                            allow_open = False
                            if not self.last_block_reason:
                                self.last_block_reason = (
                                    "PYR_TRAP" if pyr_trap else "NN_REV"
                                )
                max_pos_cfg_o = _resolve_cap(cfg, "max_pos", 10)
                side_pos_cap_o = max_pos_cfg_o
                if not allow_open:
                    has_near = False
                else:
                    if same_open_cnt >= 1:
                        min_gap = (
                            max(1.8 * intel.spread, 0.30 * intel.atr_m1, 15.0)
                            if is_pressure_strike
                            else max(2.0 * intel.spread, 0.45 * intel.atr_m1, 22.0)
                        )
                    elif is_raid_strike:
                        min_gap = max(1.8 * intel.spread, 0.25 * intel.atr_m1, 10.0)
                    else:
                        min_gap = max(1.8 * intel.spread, 0.35 * intel.atr_m1, 12.0)
                    _gap_pool = (
                        intel.bot_pos
                        if (is_kentaur_sp and is_pilot_support)
                        else intel.live_positions
                    )
                    has_near = any(
                        abs(ref_px - float(p.get("price", 0.0))) < min_gap
                        for p in _gap_pool
                        if p.get("type") == side
                    )
                max_bot_side = 2 if is_kentaur_sp else side_pos_cap_o
                cur_bot_side = sum(1 for p in intel.bot_pos if p.get("type") == side)
                deception_blk = self._is_deception_blocked(
                    eff_dir, blitz_trend_dir, now_ts
                )
                if (
                    allow_open
                    and (not deception_blk)
                    and (not has_near)
                    and cur_bot_side < max_bot_side
                    and same_open_cnt < side_pos_cap_o
                ):
                    _fp_sp = mcts_plan.get("fortress") or {}
                    _fp_el = (
                        float(_fp_sp.get("entry_lot", 0.0) or 0.0)
                        if _fp_sp.get("active")
                        else 0.0
                    )
                    _l_min_sp = max(
                        0.01,
                        float(
                            getattr(cfg, "lot_min", intel.lot_unit) or intel.lot_unit
                        ),
                    )
                    _l_max_sp = max(
                        _l_min_sp,
                        float(
                            getattr(cfg, "lot_max", intel.lot_unit) or intel.lot_unit
                        ),
                    )
                    lot = (
                        round(min(_l_max_sp, max(_l_min_sp, _fp_el)), 2)
                        if _fp_el > 0.0
                        else round(max(0.01, float(intel.lot_unit)), 2)
                    )
                    op = "MARKET_BUY" if side == "BUY" else "MARKET_SELL"
                    if is_pressure_strike and same_open_cnt >= 1:
                        tag = f"STRIKE_WAVE_W{same_open_cnt + 1}"
                    elif is_slow_pb_strike:
                        tag = (
                            "SLOW_TREND_PB_L1"
                            if same_open_cnt == 0
                            else f"SLOW_TREND_PB_L{same_open_cnt + 1}"
                        )
                    elif is_blitz_strike or is_raid_strike or is_pressure_strike:
                        tag = (
                            "BLITZ_RAID_L1"
                            if same_open_cnt == 0
                            else f"BLITZ_PYRAMID_L{same_open_cnt + 1}"
                        )
                    elif is_pilot_support:
                        tag = f"PILOT_SUPPORT_L{cur_bot_side + 1}"
                    else:
                        tag = (
                            "AUSTERLITZ_STRIKE"
                            if austerlitz_ok
                            else ("SPEARHEAD_IDLE" if is_idle_probe else "SPEARHEAD")
                        )
                    cmds.append((tag, f"{op}|{lot:.2f}"))
                    self.last_block_reason = f"OK:{tag}"
                    self.last_exec_ts = now_ts
                    self.last_mkt_dir = eff_dir
                    return cmds
                elif allow_open and not self.last_block_reason:
                    if deception_blk:
                        self.last_block_reason = "DECEPTION_HOLD"
                    elif has_near:
                        self.last_block_reason = "MIN_GAP_NEAR"
                    elif cur_bot_side >= max_bot_side:
                        self.last_block_reason = (
                            f"MAX_BOT_SIDE({cur_bot_side}/{max_bot_side})"
                        )
                    elif same_open_cnt >= side_pos_cap_o:
                        self.last_block_reason = "SIDE_POS_CAP"

        # Chancellorsville ("Jackson" különítmény): CSAK pilóta támogatásánál engedélyezett (önálló módban DEV-en vérzett: -$11.81 / 43.9% WR)
        stalemate_sec = float(dp.get("stalemate_sec", 0.0) or 0.0)
        ex_fade = (
            float(sigint.get("exhaustion_fade_signal", 0.0) or 0.0)
            if sig_fresh
            else 0.0
        )
        if (
            (not cmds)
            and intel.pilot_n > 0
            and sig_fresh
            and (not intel.hmm_shock_against)
            and (now_ts - self.last_jackson_ts) >= 45.0
            and (now_ts - self.last_exec_ts) >= cd_sec
            and stalemate_sec >= 90.0
            and 1 <= len(intel.live_positions) <= 4
        ):
            worst_pl = min(
                float(p.get("pnl_usd", 0.0) or 0.0) for p in intel.live_positions
            )
            j_dir = 0
            if (
                stalemate_sec >= 180.0 and abs(ex_fade) >= 0.35 and worst_pl <= -0.55
            ) or (
                stalemate_sec >= 150.0 and abs(ex_fade) >= 0.40 and worst_pl <= -0.35
            ):
                cand_dir = 1 if ex_fade > 0.0 else -1
                if (
                    short_lead * cand_dir >= 0.0
                    or intel.composite_score * cand_dir >= 0.05
                ):
                    j_dir = cand_dir
            elif len(intel.live_positions) <= 3 and not (
                intel.buy_lots > 1e-6 and intel.sell_lots > 1e-6
            ):
                dom_dir_j = 1 if intel.buy_lots > intel.sell_lots + 1e-6 else -1
                cand_dir = -dom_dir_j
                if (
                    stalemate_sec >= 90.0
                    and worst_pl <= -0.80
                    and (intel.composite_score * cand_dir) >= 0.16
                    and (
                        intel.smc_dir == cand_dir
                        or (short_lead * cand_dir) >= 0.10
                        or (obi5 * cand_dir) >= 0.18
                    )
                ) or (
                    stalemate_sec >= 210.0
                    and worst_pl <= -0.55
                    and (
                        (short_lead * cand_dir >= 0.14)
                        or (
                            obi5 * cand_dir >= 0.22
                            and intel.composite_score * cand_dir >= 0.12
                        )
                    )
                ):
                    j_dir = cand_dir

            if (
                (blitz_trend_dir != 0 and j_dir == -blitz_trend_dir)
                or (slow_trend_dir != 0 and j_dir == -slow_trend_dir)
                or (chop_hour and intel.pilot_n == 0)
            ):
                j_dir = 0
            if j_dir != 0:
                _opp_s_j = "SELL" if j_dir > 0 else "BUY"
                _same_s_j = "BUY" if j_dir > 0 else "SELL"
                _opp_l_j = sum(
                    float(p.get("lot", 0.01) or 0.01)
                    for p in intel.live_positions
                    if p.get("type") == _opp_s_j
                )
                _same_l_j = sum(
                    float(p.get("lot", 0.01) or 0.01)
                    for p in intel.live_positions
                    if p.get("type") == _same_s_j
                )
                if (_opp_l_j - _same_l_j) >= 0.05 - 1e-6 or (
                    intel.pilot_n > 0 and j_dir == -intel.pilot_dir
                ):
                    j_dir = 0
            if j_dir != 0 and not self._is_deception_blocked(
                j_dir, blitz_trend_dir, now_ts
            ):
                j_side = "BUY" if j_dir > 0 else "SELL"
                ref_px_j = intel.ask if j_dir > 0 else intel.bid
                min_gap_j = max(0.65 * intel.atr_m1, 25.0)
                same_pos = [p for p in intel.live_positions if p.get("type") == j_side]
                if len(same_pos) < 2 and not any(
                    abs(ref_px_j - float(p.get("price", 0.0))) < min_gap_j
                    for p in same_pos
                ):
                    _fp_j = mcts_plan.get("fortress") or {}
                    _fp_elj = (
                        float(_fp_j.get("entry_lot", 0.0) or 0.0)
                        if _fp_j.get("active")
                        else 0.0
                    )
                    _l_min_j = max(
                        0.01,
                        float(
                            getattr(cfg, "lot_min", intel.lot_unit) or intel.lot_unit
                        ),
                    )
                    _l_max_j = max(
                        _l_min_j,
                        float(
                            getattr(cfg, "lot_max", intel.lot_unit) or intel.lot_unit
                        ),
                    )
                    lot_j = (
                        round(min(_l_max_j, max(_l_min_j, _fp_elj)), 2)
                        if _fp_elj > 0.0
                        else round(max(0.01, float(intel.lot_unit)), 2)
                    )
                    op_j = "MARKET_BUY" if j_dir > 0 else "MARKET_SELL"
                    cmds.append(("CHANCELLORSVILLE_JACKSON", f"{op_j}|{lot_j:.2f}"))
                    self.last_block_reason = "OK:CHANCELLORSVILLE_JACKSON"
                    self.last_jackson_ts = now_ts
                    self.last_exec_ts = now_ts
                    self.last_mkt_dir = j_dir

        # Orderbook-megerősített STALEMATE_PUSH: CSAK pilóta támogatásánál engedélyezett (önálló módban megkerülte a v6.2/v6.3 BE/sweep védelmet!)
        if (
            (not cmds)
            and intel.pilot_n > 0
            and sig_fresh
            and (not intel.hmm_shock_against)
            and (now_ts - self.last_push_ts) >= 60.0
            and (now_ts - self.last_exec_ts) >= cd_sec
            and intel.spread <= 6.0
            and (intel.spread / max(15.0, intel.atr_m1)) <= 0.28
            and stalemate_sec >= 120.0
            and len(intel.live_positions) == 1
        ):
            p0 = intel.live_positions[0]
            p0_dir = 1 if str(p0.get("type", "")).upper() == "BUY" else -1
            p0_pl = float(p0.get("pnl_usd", 0.0) or 0.0)
            sweep_dir_sp = float(intel.vec34[7])
            wall_skew = float(sigint.get("wall_skew", 0.0) or 0.0)
            cvd15 = float(sigint.get("cvd_15s_btc", 0.0) or 0.0)
            ref_px_p = intel.ask if p0_dir > 0 else intel.bid
            gap_ok = abs(ref_px_p - float(p0.get("price", 0.0) or 0.0)) >= max(
                1.8 * intel.spread, 0.35 * intel.atr_m1, 12.0
            )
            if (
                -0.35 <= p0_pl <= 0.25
                and (blitz_trend_dir == 0 or p0_dir == blitz_trend_dir)
                and (sweep_dir_sp * p0_dir) > -0.5
                and gap_ok
                and intel.signal_dir == p0_dir
                and intel.alignment_score >= 0.50
                and (intel.composite_score * p0_dir) >= 0.28
                and (obi5 * p0_dir) >= 0.20
                and (wall_skew * p0_dir) >= 0.15
                and (short_lead * p0_dir) >= 0.18
                and (cvd15 * p0_dir) <= 8.0
                and abs(intel.r_15s) <= 0.85 * intel.atr_m1
                and not self._is_deception_blocked(p0_dir, blitz_trend_dir, now_ts)
            ):
                _fp_p = mcts_plan.get("fortress") or {}
                _fp_elp = (
                    float(_fp_p.get("entry_lot", 0.0) or 0.0)
                    if _fp_p.get("active")
                    else 0.0
                )
                _l_min_p = max(
                    0.01,
                    float(getattr(cfg, "lot_min", intel.lot_unit) or intel.lot_unit),
                )
                _l_max_p = max(
                    _l_min_p,
                    float(getattr(cfg, "lot_max", intel.lot_unit) or intel.lot_unit),
                )
                lot_p = (
                    round(min(_l_max_p, max(_l_min_p, _fp_elp)), 2)
                    if _fp_elp > 0.0
                    else round(max(0.01, float(intel.lot_unit)), 2)
                )
                op_p = "MARKET_BUY" if p0_dir > 0 else "MARKET_SELL"
                cmds.append(("STALEMATE_PUSH", f"{op_p}|{lot_p:.2f}"))
                self.last_block_reason = "OK:STALEMATE_PUSH"
                self.last_push_ts = now_ts
                self.last_exec_ts = now_ts
                self.last_mkt_dir = p0_dir

        return cmds


class BtcAmbushPendingUnit:
    """Lesállás & Csali Egység: azonos oldali LIMIT lesállás, RTT algo-spike elrántás, árva törlés."""

    def __init__(self):
        self.last_place_ts: float = 0.0
        self.last_pull_ts: float = 0.0
        self.last_clean_ts: float = 0.0
        self.mod_cooldown_by_tk: dict[int, float] = {}
        self.cancel_cooldown_by_tk: dict[int, float] = {}
        self.first_seen_ts: dict[int, float] = {}
        self.last_block_reason: str = ""

    @staticmethod
    def _is_l5_bait(o: dict[str, Any], fortress_active: bool = False) -> bool:
        if fortress_active:
            return False
        return float(o.get("lot", 0.01) or 0.01) >= 0.029

    def plan_commands(
        self,
        intel: BtcReconIntelSnapshot,
        cmd_out: dict[str, Any],
        mcts_plan: dict[str, Any],
        cfg: Any,
        now_ts: float,
        sigint: dict[str, Any] | None = None,
        be_protected_tks: set[int] | None = None,
        last_hard_cut_ts: float = 0.0,
        last_hard_cut_dir: int = 0,
    ) -> list[tuple[str, str]]:
        cmds: list[tuple[str, str]] = []
        self.last_block_reason = ""
        _fp = mcts_plan.get("fortress") or {}
        _fortress_active = bool(_fp.get("active"))
        _sticky_pb = bool(_fp.get("active") and _fp.get("sticky_pullback"))
        _extreme_shk = bool(_fp.get("extreme_shock", False))
        blitz_trend_dir = int(cmd_out.get("blitz_trend_dir", 0) or 0)
        prot_set = set(be_protected_tks or set())
        for o in intel.live_pendings:
            tk = int(o.get("ticket", 0) or 0)
            if tk > 0 and tk not in self.first_seen_ts:
                self.first_seen_ts[tk] = now_ts

        canceled_tks: set[int] = set()
        # 1.0) Túl messzire rekedt SAJÁT bot pendingek automatikus törlése (kézi pendingeket soha nem bántja!)
        if float(getattr(cfg, "pend_dist_min", 0.0) or 0.0) <= 120.0:
            _far_lim = max(4.5 * intel.atr_m1, 200.0)
            _mid_fp = 0.5 * (intel.bid + intel.ask)
            _far_n = 0
            for _of in intel.live_pendings:
                _tkf = int(_of.get("ticket", 0) or 0)
                if _tkf <= 0 or _tkf in canceled_tks:
                    continue
                if _tkf not in intel.copilot_pending_tickets:
                    continue
                _pxf = float(_of.get("price", 0.0) or 0.0)
                if _pxf > 0.0 and abs(_pxf - _mid_fp) > _far_lim:
                    if (now_ts - self.cancel_cooldown_by_tk.get(_tkf, 0.0)) >= 4.0:
                        cmds.append(("FAR_PEND_CLEAN", f"CANCEL|{_tkf}"))
                        canceled_tks.add(_tkf)
                        self.cancel_cooldown_by_tk[_tkf] = now_ts
                        self.last_clean_ts = now_ts
                        _far_n += 1
                        if _far_n >= 4:
                            break
        # 1a) Pókermester rossz-irányú dobás utáni azonos oldali LIMIT takarítás (75s, kézi szent!)
        if (
            _fortress_active
            and intel.pilot_n == 0
            and last_hard_cut_dir != 0
            and last_hard_cut_ts > 0.0
            and (now_ts - float(last_hard_cut_ts)) < 75.0
        ):
            _dead_kind = "BUY_LIMIT" if int(last_hard_cut_dir) > 0 else "SELL_LIMIT"
            _fc_cnt = 0
            for o in intel.live_pendings:
                if _fc_cnt >= 2:
                    break
                tk = int(o.get("ticket", 0) or 0)
                if tk <= 0 or tk in canceled_tks:
                    continue
                if str(o.get("order_kind", "")).upper() != _dead_kind:
                    continue
                is_managed = (
                    (tk in intel.copilot_pending_tickets)
                    if getattr(intel, "has_pend_whitelist", True)
                    else (not intel.wingman_mode)
                )
                if not is_managed:
                    continue
                if (now_ts - self.cancel_cooldown_by_tk.get(tk, 0.0)) < 5.0:
                    continue
                cmds.append(("POKER_FOLD_CLEAN", f"CANCEL|{tk}"))
                canceled_tks.add(tk)
                self.cancel_cooldown_by_tk[tk] = now_ts
                self.last_clean_ts = now_ts
                _fc_cnt += 1

        # 1b) BLITZ_TREND_CLEAN + High-Vol/Hold/Evac passzív LIMIT takarítás
        pb_id_a = int(cmd_out.get("playbook_id", 0) or 0)
        high_vol_or_trend_clean = bool(
            intel.pilot_n == 0 and (intel.atr_m1 >= 75.0 or blitz_trend_dir != 0)
        )
        if (
            blitz_trend_dir != 0 or (high_vol_or_trend_clean and pb_id_a in (0, 5))
        ) and (now_ts - self.last_clean_ts) >= 1.5:
            opp_kind = (
                "SELL_LIMIT"
                if blitz_trend_dir > 0
                else ("BUY_LIMIT" if blitz_trend_dir < 0 else "")
            )
            for o in intel.live_pendings:
                if self._is_l5_bait(o, _fortress_active):
                    continue
                tk = int(o.get("ticket", 0) or 0)
                ok = str(o.get("order_kind", "")).upper()
                if not ok.endswith("_LIMIT"):
                    continue
                if _sticky_pb and (not _extreme_shk):
                    _keep_kind = (
                        ("BUY_LIMIT" if intel.pilot_dir > 0 else "SELL_LIMIT")
                        if (intel.pilot_n > 0 and intel.pilot_dir != 0)
                        else (
                            "BUY_LIMIT"
                            if intel.buy_lots > intel.sell_lots + 1e-6
                            else (
                                "SELL_LIMIT"
                                if intel.sell_lots > intel.buy_lots + 1e-6
                                else ""
                            )
                        )
                    )
                    if _keep_kind and ok == _keep_kind:
                        continue
                if (
                    blitz_trend_dir != 0
                    and ok != opp_kind
                    and not (high_vol_or_trend_clean and pb_id_a in (0, 5))
                ):
                    continue
                if (now_ts - self.cancel_cooldown_by_tk.get(tk, 0.0)) < 5.0:
                    continue
                is_managed = (
                    (tk in intel.copilot_pending_tickets)
                    if getattr(intel, "has_pend_whitelist", True)
                    else (not intel.wingman_mode)
                )
                if is_managed:
                    cmds.append(("BLITZ_TREND_CLEAN", f"CANCEL|{tk}"))
                    canceled_tks.add(tk)
                    self.cancel_cooldown_by_tk[tk] = now_ts
                    self.last_clean_ts = now_ts
                    if len(cmds) >= 2:
                        break

        # 1) MCTS DEFCON visszavonás: KIZÁRÓLAG azonos oldali bot pendingek törlése (ellenoldali csapdát SOHA!)
        if (
            mcts_plan.get("cancel_same_pends")
            and (not (_sticky_pb and (not _extreme_shk)))
            and (now_ts - self.last_clean_ts) >= 2.0
        ):
            dom_dir = (
                1
                if intel.buy_lots > intel.sell_lots + 1e-6
                else (-1 if intel.sell_lots > intel.buy_lots + 1e-6 else 0)
            )
            ref_dir = (
                dom_dir
                if dom_dir != 0
                else int(cmd_out.get("cmd_dir", intel.signal_dir))
            )
            want_prefix = "BUY" if ref_dir > 0 else ("SELL" if ref_dir < 0 else "")
            if want_prefix or intel.hmm_shock_against:
                for o in intel.live_pendings:
                    if self._is_l5_bait(o, _fortress_active):
                        continue
                    tk = int(o.get("ticket", 0) or 0)
                    ok = str(o.get("order_kind", "")).upper()
                    age = now_ts - self.first_seen_ts.get(tk, now_ts)
                    if (now_ts - self.cancel_cooldown_by_tk.get(tk, 0.0)) < 10.0:
                        continue
                    if age < 4.0 and not intel.hmm_shock_against:
                        continue
                    is_managed = (
                        (tk in intel.copilot_pending_tickets)
                        if getattr(intel, "has_pend_whitelist", True)
                        else ((not intel.wingman_mode) and age >= 90.0)
                    )
                    if is_managed and (not want_prefix or ok.startswith(want_prefix)):
                        if (
                            intel.pilot_n > 0
                            and intel.pilot_dir != 0
                            and (not intel.hmm_shock_against)
                            and (
                                blitz_trend_dir == 0
                                or blitz_trend_dir == intel.pilot_dir
                            )
                            and ok
                            == ("BUY_LIMIT" if intel.pilot_dir > 0 else "SELL_LIMIT")
                        ):
                            continue  # v6.4.1 Pilóta támogató LIMIT pendinget ne töröljön!
                        cmds.append(("AMBUSH_CANCEL", f"CANCEL|{tk}"))
                        canceled_tks.add(tk)
                        self.cancel_cooldown_by_tk[tk] = now_ts
                        self.last_clean_ts = now_ts
                        break

        # 2) BTC-natív RTT algo-spike pending elrántás (MODIFY) — kihagyva a most törölt jegyet (valós >=0.55s tehetetlenség)
        rtt_eff = max(0.55, float(intel.ema_rtt_sec))
        trig_v_shock = max(12.0, 0.30 * intel.atr_m1)
        trig_v_norm = max(28.0, 0.65 * intel.atr_m1)
        trig_d = max(
            2.0 * intel.spread,
            0.45 * intel.atr_m1,
            15.0 + 1.5 * abs(intel.cur_v) * rtt_eff,
        )
        esc_d = max(
            3.5 * intel.spread,
            0.95 * intel.atr_m1,
            28.0 + 2.0 * abs(intel.cur_v) * rtt_eff,
        )
        if (
            (not (_sticky_pb and (not _extreme_shk)))
            and (now_ts - self.last_pull_ts) >= 1.8
            and abs(intel.cur_v) >= trig_v_shock
        ):
            for o in intel.live_pendings:
                if self._is_l5_bait(o, _fortress_active):
                    continue
                tk = int(o.get("ticket", 0) or 0)
                if tk in canceled_tks:
                    continue
                if getattr(intel, "has_pend_whitelist", True) and (
                    tk not in intel.copilot_pending_tickets
                ):
                    continue
                if (not intel.wingman_mode) and (
                    tk not in intel.copilot_pending_tickets
                ):
                    continue
                if (now_ts - self.mod_cooldown_by_tk.get(tk, 0.0)) < 2.5:
                    continue
                ok = str(o.get("order_kind", "")).upper()
                o_dir = 1 if ok == "BUY_LIMIT" else (-1 if ok == "SELL_LIMIT" else 0)
                use_tight_pull = bool(
                    intel.hmm_shock_against
                    or (blitz_trend_dir != 0 and blitz_trend_dir == -o_dir)
                )
                eff_trig_v = trig_v_shock if use_tight_pull else trig_v_norm
                opx = float(o.get("price", 0.0) or 0.0)
                hit_bl = (
                    ok == "BUY_LIMIT"
                    and intel.cur_v <= -eff_trig_v
                    and (intel.mid - opx) <= trig_d
                )
                hit_sl = (
                    ok == "SELL_LIMIT"
                    and intel.cur_v >= eff_trig_v
                    and (opx - intel.mid) <= trig_d
                )
                if hit_bl or hit_sl:
                    npx = round(
                        (intel.mid - esc_d) if hit_bl else (intel.mid + esc_d), 2
                    )
                    cmds.append(("AMBUSH_PULL", f"MODIFY|{tk}|{npx:.2f}"))
                    self.mod_cooldown_by_tk[tk] = now_ts
                    self.last_pull_ts = now_ts
                    break

        # 2b) v6.4.1 Dinamikus követő pending-mozgatás pilóta támogatásánál (PILOT_PEND_FOLLOW / PILOT_PEND_ADJUST)
        if (not cmds) and intel.pilot_n > 0 and intel.pilot_dir != 0:
            p_dir_f = int(intel.pilot_dir)
            p_kind_f = "BUY_LIMIT" if p_dir_f > 0 else "SELL_LIMIT"
            has_pw_f = bool(getattr(intel, "has_pend_whitelist", True))
            pilot_pends_f: list[tuple[float, int, float]] = []
            for o in intel.live_pendings:
                if self._is_l5_bait(o, _fortress_active):
                    continue
                tk = int(o.get("ticket", 0) or 0)
                if tk <= 0 or tk in canceled_tks:
                    continue
                if has_pw_f:
                    if tk not in intel.copilot_pending_tickets:
                        continue
                elif intel.wingman_mode:
                    continue
                if str(o.get("order_kind", "")).upper() != p_kind_f:
                    continue
                opx = float(o.get("price", 0.0) or 0.0)
                if opx <= 0.0:
                    continue
                cur_d_f = (intel.bid - opx) if p_dir_f > 0 else (opx - intel.ask)
                pilot_pends_f.append((cur_d_f, tk, opx))
            pilot_pends_f.sort(key=lambda x: x[0])
            _pend_base_cfg = float(mcts_plan.get("pend_base_dist", 0.0) or 0.0)
            _pend_step_cfg = float(mcts_plan.get("pend_step_dist", 0.0) or 0.0)
            d_base_f = (
                _pend_base_cfg
                if _pend_base_cfg > 0.0
                else max(1.05 * intel.spread, 2.0)
            )
            d_step_f = (
                _pend_step_cfg if _pend_step_cfg > 0.0 else max(0.5 * intel.spread, 2.0)
            )
            min_delta_f = max(2.0, min(0.35 * d_step_f, 0.20 * intel.atr_m1))
            follow_slack = max(4.0, min(0.60 * d_step_f, 0.28 * intel.atr_m1))
            tight_thresh = max(1.05 * intel.spread, 0.45 * d_base_f)
            vel_adv_thr = max(8.0, 0.22 * intel.atr_m1)
            min_col_m = max(1.0, min(0.45 * d_step_f, max(1.0 * intel.spread, 2.0)))
            mod_used_pxs: list[float] = []
            mod_cnt_f = 0
            for slot_idx, (cur_d_f, tk, opx) in enumerate(pilot_pends_f):
                if mod_cnt_f >= 2:
                    break
                if (now_ts - self.mod_cooldown_by_tk.get(tk, 0.0)) < 4.0:
                    continue
                d_t = d_base_f + slot_idx * d_step_f
                tgt_px = round(
                    (intel.bid - d_t) if p_dir_f > 0 else (intel.ask + d_t), 2
                )
                if abs(tgt_px - opx) < min_delta_f:
                    continue
                tag_f = ""
                if cur_d_f > d_t + follow_slack:
                    tag_f = "PILOT_PEND_FOLLOW"
                elif (
                    (not (_sticky_pb and (not _extreme_shk)))
                    and cur_d_f < tight_thresh
                    and (
                        (intel.cur_v * p_dir_f) <= -vel_adv_thr
                        or intel.hmm_shock_against
                    )
                ):
                    tag_f = "PILOT_PEND_ADJUST"
                if not tag_f:
                    continue
                coll_m = any(
                    int(oo.get("ticket", 0) or 0) != tk
                    and abs(float(oo.get("price", 0.0) or 0.0) - tgt_px) < min_col_m
                    for oo in intel.live_pendings
                ) or any(abs(mpx - tgt_px) < min_col_m for mpx in mod_used_pxs)
                if coll_m:
                    continue
                cmds.append((tag_f, f"MODIFY|{tk}|{tgt_px:.2f}"))
                mod_used_pxs.append(tgt_px)
                self.mod_cooldown_by_tk[tk] = now_ts
                self.last_pull_ts = now_ts
                mod_cnt_f += 1

        # 2c) KENTAUR_PEND_GUARD KIKAPCSOLVA:
        #     A pilóta kézi pendingjei szentek — kizárólag a felhasználó mozgathatja/módosíthatja őket.
        #     Csak a bot saját pendingjei (tk in intel.copilot_pending_tickets) mozgathatók
        #     a REARGUARD_TRAIL / PILOT_PEND_FOLLOW / AMBUSH_PULL blokkokban.

        # 3) Távoli/árva bot pending takarítás (szabad széles létrát nem töröl ki!)
        _p_base_cl = float(mcts_plan.get("pend_base_dist", 0.0) or 0.0) or max(
            1.05 * intel.spread, 2.0
        )
        _p_step_cl = float(mcts_plan.get("pend_step_dist", 0.0) or 0.0) or max(
            0.5 * intel.spread, 2.0
        )
        _ladder_span_cl = (
            _p_base_cl
            + (max(4, int(getattr(cfg, "pend_rings", 4) or 4)) + 2) * _p_step_cl
        )
        _clean_idle_dist = max(4.0 * intel.atr_m1, _ladder_span_cl)
        if (
            (not cmds)
            and len(intel.live_positions) == 0
            and (now_ts - self.last_clean_ts) >= 3.0
        ):
            for o in intel.live_pendings:
                if self._is_l5_bait(o, _fortress_active):
                    continue
                tk = int(o.get("ticket", 0) or 0)
                is_managed = (
                    (tk in intel.copilot_pending_tickets)
                    if getattr(intel, "has_pend_whitelist", True)
                    else (not intel.wingman_mode)
                )
                if tk in canceled_tks or (not is_managed):
                    continue
                if (now_ts - self.cancel_cooldown_by_tk.get(tk, 0.0)) < 10.0:
                    continue
                opx = float(o.get("price", 0.0) or 0.0)
                age = now_ts - self.first_seen_ts.get(tk, now_ts)
                if age >= 60.0 and abs(opx - intel.mid) >= _clean_idle_dist:
                    cmds.append(("AMBUSH_CLEAN", f"CANCEL|{tk}"))
                    self.cancel_cooldown_by_tk[tk] = now_ts
                    self.last_clean_ts = now_ts
                    break
        elif (
            (not cmds)
            and len(intel.live_positions) > 0
            and (now_ts - self.last_clean_ts) >= 3.0
        ):
            stale_dist = max(4.0 * intel.atr_m1, _ladder_span_cl)
            for o in intel.live_pendings:
                if self._is_l5_bait(o, _fortress_active):
                    continue
                tk = int(o.get("ticket", 0) or 0)
                is_managed = (
                    (tk in intel.copilot_pending_tickets)
                    if getattr(intel, "has_pend_whitelist", True)
                    else (not intel.wingman_mode)
                )
                if tk in canceled_tks or (not is_managed):
                    continue
                if (now_ts - self.cancel_cooldown_by_tk.get(tk, 0.0)) < 10.0:
                    continue
                opx = float(o.get("price", 0.0) or 0.0)
                ok_st = str(o.get("order_kind", "")).upper()
                if (
                    intel.pilot_n > 0
                    and intel.pilot_dir != 0
                    and ok_st == ("BUY_LIMIT" if intel.pilot_dir > 0 else "SELL_LIMIT")
                ):
                    continue  # v6.4.1 Pilóta támogató pendinget a 2b blokk követve mozgat, ne törölje!
                age = now_ts - self.first_seen_ts.get(tk, now_ts)
                if age >= 120.0 and abs(opx - intel.mid) >= stale_dist:
                    cmds.append(("AMBUSH_STALE_CLEAN", f"CANCEL|{tk}"))
                    self.cancel_cooldown_by_tk[tk] = now_ts
                    self.last_clean_ts = now_ts
                    break

        # 3b) Túlzsúfolt bot limit pending vágása (szigorúan a felhasználó max_pend korlátját követi, nincs mesterséges 3/10 vágás!)
        max_pend_cfg_a = _resolve_cap(cfg, "max_pend", 10)
        strike_wave_dir_a = int(cmd_out.get("strike_wave_dir", 0) or 0)
        pressure_level_a = int(cmd_out.get("pressure_level", 0) or 0)
        if (not cmds) and (now_ts - self.last_clean_ts) >= 3.0:
            for side_kind in ("BUY_LIMIT", "SELL_LIMIT"):
                side_cap = max_pend_cfg_a
                side_pends = [
                    o
                    for o in intel.live_pendings
                    if (not self._is_l5_bait(o, _fortress_active))
                    and int(o.get("ticket", 0) or 0) not in canceled_tks
                    and (
                        now_ts
                        - self.cancel_cooldown_by_tk.get(
                            int(o.get("ticket", 0) or 0), 0.0
                        )
                    )
                    >= 10.0
                    and (
                        (int(o.get("ticket", 0) or 0) in intel.copilot_pending_tickets)
                        or (
                            (not getattr(intel, "has_pend_whitelist", True))
                            and (not intel.wingman_mode)
                            and (
                                now_ts
                                - self.first_seen_ts.get(
                                    int(o.get("ticket", 0) or 0), now_ts
                                )
                            )
                            >= 90.0
                        )
                    )
                    and str(o.get("order_kind", "")).upper() == side_kind
                ]
                if len(side_pends) > side_cap:
                    farthest = max(
                        side_pends,
                        key=lambda o: abs(
                            float(o.get("price", 0.0) or 0.0) - intel.mid
                        ),
                    )
                    ftk = int(farthest.get("ticket", 0) or 0)
                    cmds.append(("AMBUSH_TRIM", f"CANCEL|{ftk}"))
                    canceled_tks.add(ftk)
                    self.cancel_cooldown_by_tk[ftk] = now_ts
                    self.last_clean_ts = now_ts
                    break

        # 4) Új azonos oldali lesállások (same_traps) kihelyezése — szabad pending szám, távolság és lépésköz!
        entry_mode = str(getattr(cfg, "entry_mode", "hybrid")).lower()
        allow_auto_traps = bool(
            getattr(cfg, "enable_auto_passive_traps", False)
        ) or bool(getattr(cfg, "btc_wingman_autonomous", False))
        raid_dir_a = int(cmd_out.get("raid_dir", 0) or 0)
        base_place_cd = (
            1.5 if pressure_level_a >= 1 else (2.0 if raid_dir_a != 0 else 3.0)
        )
        place_cd = max(
            1.1,
            _organic_jitter(base_place_cd, 0.20, self.last_place_ts, float(raid_dir_a)),
        )
        if (
            entry_mode != "instant_only"
            and (not bool(getattr(cfg, "sl_duelist_mode", False)))
            and (intel.pilot_n > 0 or allow_auto_traps)
            and (intel.pilot_n > 0 or pb_id_a not in (0, 5))
            and (now_ts - self.last_place_ts) >= place_cd
        ):
            pend_step_d = float(mcts_plan.get("pend_step_dist", 0.0) or 0.0) or max(
                0.5 * intel.spread, 2.0
            )
            min_col = max(1.0, min(0.45 * pend_step_d, max(1.0 * intel.spread, 2.0)))
            sig_fresh = bool(sigint and sigint.get("fresh"))
            max_place = (
                min(6, max(2, int(_fp.get("pb_rings", 3) or 3)), max_pend_cfg_a)
                if _sticky_pb
                else min(4, max(2, max_pend_cfg_a))
            )
            placed_pxs: list[float] = []
            for okind, px, lot in mcts_plan.get("same_traps", []) or []:
                s_dir = 1 if str(okind).upper().startswith("BUY") else -1
                if (
                    intel.pilot_n > 0
                    and intel.pilot_dir != 0
                    and s_dir == -intel.pilot_dir
                ):
                    continue  # v6.4 Pilóta-harmónia: TILOS ellentétes passzív LIMIT a pilóta pozíciója alá/fölé!
                if blitz_trend_dir != 0 and s_dir != blitz_trend_dir:
                    continue
                if intel.pilot_n == 0 and (
                    (intel.smc_dir != 0 and intel.smc_dir != s_dir)
                    or (intel.tcn_dir != 0 and intel.tcn_dir != s_dir)
                ):
                    continue  # Önálló passzív LIMIT tilos ellentétes SMC/TCN irányba!
                px_eff = float(px)
                same_side_str = "BUY" if s_dir > 0 else "SELL"
                same_open = [
                    p for p in intel.live_positions if p.get("type") == same_side_str
                ]
                prot_same_n = sum(
                    1 for p in same_open if int(p.get("ticket", 0) or 0) in prot_set
                )
                is_press_side = pressure_level_a >= 1 and strike_wave_dir_a == s_dir
                min_p_dist = max(1.05 * intel.spread, 2.0)
                if (
                    len(same_open) >= 1
                    and prot_same_n == 0
                    and abs(px_eff - intel.mid) < min_p_dist
                ):
                    continue
                collides = any(
                    abs(float(o.get("price", 0.0) or 0.0) - px_eff) < min_col
                    for o in intel.live_pendings
                ) or any(abs(p_x - px_eff) < min_col for p_x in placed_pxs)
                if not collides:
                    tag = "PRESSURE_TRAP" if is_press_side else "AMBUSH_TRAP"
                    cmds.append((tag, f"{okind}|{px_eff:.2f}|{float(lot):.2f}"))
                    placed_pxs.append(px_eff)
                    self.last_place_ts = now_ts
                    if len(placed_pxs) >= max_place:
                        break

        if any(t in ("AMBUSH_TRAP", "PRESSURE_TRAP") for t, _ in cmds):
            self.last_block_reason = f"OK:{cmds[-1][0]}"
        elif cmds:
            self.last_block_reason = f"MAINT:{cmds[0][0]}"
        elif entry_mode == "instant_only":
            self.last_block_reason = "INSTANT_ONLY"
        elif intel.pilot_n == 0 and (not allow_auto_traps):
            self.last_block_reason = "AUTO_TRAPS_OFF(pilot=0)"
        elif intel.pilot_n == 0 and pb_id_a in (0, 5):
            self.last_block_reason = "PB_HOLD_OR_EVAC"
        elif (now_ts - self.last_place_ts) < place_cd:
            self.last_block_reason = "PLACE_COOLDOWN"
        elif not (mcts_plan.get("same_traps") or []):
            self.last_block_reason = "MCTS_NO_SAME_TRAPS"
        else:
            self.last_block_reason = "TRAP_FILTERED(smc/dist/col)"

        return cmds


class BtcFlankDefenseUnit:
    """Szárnyvédelmi & Kármentő Egység: ellenoldali csapdák, STOP pajzs, 2^k sebészeti metszés."""

    def __init__(self):
        self.last_trap_ts: float = 0.0
        self.last_prune_ts: float = 0.0
        self.closed_cooldown: dict[int, float] = {}
        self.first_seen_by_tk: dict[int, float] = {}
        self.peak_pnl_by_tk: dict[int, float] = {}
        self.last_hard_cut_ts: float = 0.0
        self.last_hard_cut_dir: int = 0
        self.last_block_reason: str = ""

    def plan_commands(
        self,
        intel: BtcReconIntelSnapshot,
        cmd_out: dict[str, Any],
        mcts_plan: dict[str, Any],
        cfg: Any,
        now_ts: float,
        sigint: dict[str, Any] | None = None,
        nn_ob: dict[str, Any] | None = None,
    ) -> list[tuple[str, str]]:
        cmds: list[tuple[str, str]] = []
        bot_set = {int(p.get("ticket", 0) or 0) for p in intel.bot_pos}
        live_tks_f: set[int] = set()
        for p in intel.live_positions:
            tk_f = int(p.get("ticket", 0) or 0)
            if tk_f > 0:
                live_tks_f.add(tk_f)
                if tk_f not in self.first_seen_by_tk:
                    self.first_seen_by_tk[tk_f] = now_ts
                cur_pl_f = float(p.get("pnl_usd", 0.0) or 0.0)
                self.peak_pnl_by_tk[tk_f] = max(
                    self.peak_pnl_by_tk.get(tk_f, cur_pl_f), cur_pl_f
                )
        for old_tk_f in list(self.first_seen_by_tk.keys()):
            if old_tk_f not in live_tks_f:
                self.first_seen_by_tk.pop(old_tk_f, None)
                self.peak_pnl_by_tk.pop(old_tk_f, None)
        sig_fresh = bool(sigint and sigint.get("fresh"))
        nn_fresh = bool(nn_ob and nn_ob.get("nn_fresh"))
        blitz_trend_dir = int(cmd_out.get("blitz_trend_dir", 0) or 0)

        # 0) Páros nettó pozitív mentés (PAIR_RESCUE) — KIZÁRÓLAG saját bot_pos jegyeken!
        if (now_ts - self.last_prune_ts) >= 6.0 and mcts_plan.get(
            "pair_rescue_tickets"
        ):
            rescue_list = [
                int(tk)
                for tk in mcts_plan["pair_rescue_tickets"]
                if (int(tk) in bot_set)
                and (now_ts - self.closed_cooldown.get(int(tk), 0.0)) >= 12.0
            ]
            if len(rescue_list) >= 2:
                for tk_i in rescue_list[:4]:
                    cmds.append(("PAIR_RESCUE", f"CLOSE_POS|{tk_i}"))
                    self.closed_cooldown[tk_i] = now_ts
                self.last_prune_ts = now_ts

        # 0b) BAIT_FILL_CUT (véletlenül betöltött >=0.029 lot csali) + 0c) SACRIFICE_DETACHED (csatától leszakadt / állóháborús láb) + 0d) HARD_COUNTER_CUT (ATR-arányos vágás)
        if (not cmds) and (now_ts - self.last_prune_ts) >= 2.5:
            fut60 = float(sigint.get("fut_ret_60s", 0.0) or 0.0) if sig_fresh else 0.0
            fut300 = float(sigint.get("fut_ret_300s", 0.0) or 0.0) if sig_fresh else 0.0
            nn_edge_180 = (
                float(nn_ob.get("nn_edge_180s", 0.0) or 0.0) if nn_fresh else 0.0
            )
            nn_rev = float(nn_ob.get("nn_rev_signal", 0.0) or 0.0) if nn_fresh else 0.0
            mtf_d_c = float(intel.vec34[11])
            both_sides_hc = intel.buy_lots > 1e-6 and intel.sell_lots > 1e-6
            sorted_bot = sorted(
                intel.bot_pos, key=lambda p: float(p.get("pnl_usd", 0.0) or 0.0)
            )

            # Először: véletlenül betöltött L5 csali gyors vágása (Fortress/Pókermester 0.03-0.05 lot valós tét — TILOS csaliként levágni!)
            _fp_fl_cut = mcts_plan.get("fortress") or {}
            _fp_active_cut = bool(_fp_fl_cut.get("active"))
            user_sl_001 = abs(float(getattr(cfg, "sl_per_001", 0.0) or 0.0))
            abandon_early_on = bool(getattr(cfg, "abandon_early_enabled", True))
            # 0a) Felhasználói panel SL (SL ($/.01) > 0) — KIZÁRÓLAG bot lábakon!
            if user_sl_001 > 0.0 and (not cmds):
                for p in sorted_bot:
                    tk_i = int(p.get("ticket", 0) or 0)
                    if (
                        tk_i <= 0
                        or tk_i not in bot_set
                        or (now_ts - self.closed_cooldown.get(tk_i, 0.0)) < 12.0
                    ):
                        continue
                    lot_u = max(0.01, float(p.get("lot", 0.01) or 0.01))
                    eff_pnl_u = float(p.get("pnl_usd", 0.0) or 0.0)
                    leg_dir_u = 1 if str(p.get("type", "")).upper() == "BUY" else -1
                    if eff_pnl_u <= -(user_sl_001 * (lot_u / 0.01)):
                        cmds.append(("PANEL_IND_SL", f"CLOSE_POS|{tk_i}"))
                        self.closed_cooldown[tk_i] = now_ts
                        self.last_prune_ts = now_ts
                        self.last_hard_cut_ts = now_ts
                        self.last_hard_cut_dir = int(leg_dir_u)
                        break

            bait_cut_cnt = 0
            for p in sorted_bot:
                if _fp_active_cut or (not abandon_early_on) or cmds or bait_cut_cnt >= 2:
                    break
                tk_i = int(p.get("ticket", 0) or 0)
                if (
                    tk_i <= 0
                    or tk_i not in bot_set
                    or (now_ts - self.closed_cooldown.get(tk_i, 0.0)) < 12.0
                ):
                    continue
                lot = max(0.01, float(p.get("lot", 0.01) or 0.01))
                if lot < 0.029:
                    continue
                eff_pnl = float(p.get("pnl_usd", 0.0) or 0.0)
                leg_dir = 1 if str(p.get("type", "")).upper() == "BUY" else -1
                macro_ag = bool(
                    sig_fresh
                    and (fut300 * leg_dir) <= -max(180.0, 2.2 * intel.atr_m1)
                    and (fut60 * leg_dir) <= -35.0
                )
                blitz_ag = bool(
                    sig_fresh
                    and blitz_trend_dir != 0
                    and blitz_trend_dir == -leg_dir
                    and (fut300 * leg_dir) <= -140.0
                )
                nn_ag = bool(
                    nn_fresh
                    and (nn_edge_180 * leg_dir) <= -0.40
                    and (nn_rev * leg_dir) <= -0.40
                )
                if eff_pnl <= -1.20 or (
                    eff_pnl <= -0.55
                    and (macro_ag or blitz_ag or nn_ag or (fut60 * leg_dir) <= -20.0)
                ):
                    cmds.append(("BAIT_FILL_CUT", f"CLOSE_POS|{tk_i}"))
                    self.closed_cooldown[tk_i] = now_ts
                    self.last_prune_ts = now_ts
                    bait_cut_cnt += 1

            # Másodszor: SACRIFICE_DETACHED ("Véráldozat / Állóháborús vérzés")
            if (not cmds) and abandon_early_on and (not (_fp_active_cut and user_sl_001 > 0.0)):
                sac_cnt = 0
                for p in sorted_bot:
                    if sac_cnt >= 2:
                        break
                    tk_i = int(p.get("ticket", 0) or 0)
                    if (
                        tk_i <= 0
                        or tk_i not in bot_set
                        or (now_ts - self.closed_cooldown.get(tk_i, 0.0)) < 12.0
                    ):
                        continue
                    eff_pnl = float(p.get("pnl_usd", 0.0) or 0.0)
                    entry_px = float(p.get("price", 0.0) or 0.0)
                    lot = max(0.01, float(p.get("lot", 0.01) or 0.01))
                    if ((not _fp_active_cut) and lot >= 0.029) or entry_px <= 0.0:
                        continue
                    age_s = now_ts - float(self.first_seen_by_tk.get(tk_i, now_ts))
                    if _fp_active_cut and age_s < 15.0:
                        continue
                    lot_sc_s = lot / 0.01
                    one_atr_s = max(0.15, lot * intel.atr_m1)
                    if eff_pnl > -max(0.85 * lot_sc_s, 1.25 * one_atr_s):
                        continue
                    leg_dir = 1 if str(p.get("type", "")).upper() == "BUY" else -1
                    adverse_px = (
                        (entry_px - intel.bid)
                        if leg_dir == 1
                        else (intel.ask - entry_px)
                    )
                    is_recovering = bool(
                        (intel.r_15s * leg_dir) >= max(8.0, 0.18 * intel.atr_m1)
                        or (intel.cur_v * leg_dir) >= max(5.0, 0.14 * intel.atr_m1)
                    )
                    if is_recovering:
                        continue
                    age_s = now_ts - float(self.first_seen_by_tk.get(tk_i, now_ts))
                    opp_win_pl = intel.sell_pl if leg_dir == 1 else intel.buy_pl
                    wing_funded_sac = bool(
                        both_sides_hc
                        and eff_pnl <= -2.20 * lot_sc_s
                        and adverse_px >= max(240.0, 2.8 * intel.atr_m1)
                        and opp_win_pl >= max(1.60, 0.70 * abs(eff_pnl))
                    )
                    relocated_struct_sac = bool(
                        eff_pnl <= -2.20 * lot_sc_s
                        and adverse_px >= max(240.0, 2.8 * intel.atr_m1)
                        and age_s >= 90.0
                        and (mtf_d_c * leg_dir) <= -0.55
                        and (
                            (intel.composite_score * leg_dir) <= -0.18
                            or (nn_fresh and (nn_edge_180 * leg_dir) <= -0.22)
                        )
                    )
                    extreme_detached_sac = bool(
                        eff_pnl <= -2.20 * lot_sc_s
                        and adverse_px >= max(300.0, 3.6 * intel.atr_m1)
                    )
                    stalemate_bleed_decay = bool(
                        age_s >= 420.0
                        and eff_pnl
                        <= -min(2.15 * lot_sc_s, max(1.35 * lot_sc_s, 1.85 * one_atr_s))
                        and (mtf_d_c * leg_dir) <= -0.35
                    )
                    if (
                        wing_funded_sac
                        or relocated_struct_sac
                        or extreme_detached_sac
                        or stalemate_bleed_decay
                    ):
                        cmds.append(("SACRIFICE_DETACHED", f"CLOSE_POS|{tk_i}"))
                        self.closed_cooldown[tk_i] = now_ts
                        self.last_prune_ts = now_ts
                        self.last_hard_cut_ts = now_ts
                        self.last_hard_cut_dir = int(leg_dir)
                        sac_cnt += 1

            # Kentaur hamis-csapda vágás (KENTAUR_WHIPSAW_CUT): csak bot ellen-STOP lábon, ha a pilóta visszanyert!
            is_kentaur_fl = bool(getattr(cfg, "sl_duelist_mode", False))
            if (
                is_kentaur_fl
                and (not cmds)
                and intel.pilot_n > 0
                and intel.pilot_dir != 0
                and intel.pilot_pnl_usd > 0.0
                and (intel.r_15s * intel.pilot_dir) >= max(8.0, 0.18 * intel.atr_m1)
                and (
                    intel.smc_dir == intel.pilot_dir or intel.tcn_dir == intel.pilot_dir
                )
            ):
                for p in sorted_bot:
                    tk_i = int(p.get("ticket", 0) or 0)
                    if (
                        tk_i <= 0
                        or tk_i not in bot_set
                        or (now_ts - self.closed_cooldown.get(tk_i, 0.0)) < 12.0
                    ):
                        continue
                    leg_dir = 1 if str(p.get("type", "")).upper() == "BUY" else -1
                    if leg_dir != -int(intel.pilot_dir):
                        continue
                    eff_pnl = float(p.get("pnl_usd", 0.0) or 0.0)
                    lot = max(0.01, float(p.get("lot", 0.01) or 0.01))
                    if (not _fp_active_cut) and lot >= 0.029:
                        continue
                    age_hc = now_ts - float(self.first_seen_by_tk.get(tk_i, now_ts))
                    if _fp_active_cut and age_hc < 15.0:
                        continue
                    lot_sc_k = lot / 0.01
                    one_atr_k = max(0.15, lot * intel.atr_m1)
                    whip_thr = -min(
                        0.80 * lot_sc_k, max(0.35 * lot_sc_k, 0.55 * one_atr_k)
                    )
                    if eff_pnl <= whip_thr:
                        cmds.append(("KENTAUR_WHIPSAW_CUT", f"CLOSE_POS|{tk_i}"))
                        self.closed_cooldown[tk_i] = now_ts
                        self.last_prune_ts = now_ts
                        break

            # Harmadszor: HARD_COUNTER_CUT (ATR-arányos strukturális vágás + farokkockázat-padló)
            if (not cmds) and abandon_early_on and (not (_fp_active_cut and user_sl_001 > 0.0)):
                cut_cnt = 0
                for p in sorted_bot:
                    if cut_cnt >= 2:
                        break
                    tk_i = int(p.get("ticket", 0) or 0)
                    if (
                        tk_i <= 0
                        or tk_i not in bot_set
                        or (now_ts - self.closed_cooldown.get(tk_i, 0.0)) < 12.0
                    ):
                        continue
                    eff_pnl = float(p.get("pnl_usd", 0.0) or 0.0)
                    lot = max(0.01, float(p.get("lot", 0.01) or 0.01))
                    if (not _fp_active_cut) and lot >= 0.029:
                        continue
                    age_hc = now_ts - float(self.first_seen_by_tk.get(tk_i, now_ts))
                    if _fp_active_cut and age_hc < 15.0:
                        continue
                    leg_dir = 1 if str(p.get("type", "")).upper() == "BUY" else -1
                    lot_sc = lot / 0.01
                    one_atr_u = max(0.15, lot * intel.atr_m1)

                    macro_against = bool(
                        sig_fresh
                        and (fut300 * leg_dir) <= -max(180.0, 2.2 * intel.atr_m1)
                        and (fut60 * leg_dir) <= -35.0
                    )
                    blitz_deep_against = bool(
                        sig_fresh
                        and blitz_trend_dir != 0
                        and blitz_trend_dir == -leg_dir
                        and (fut300 * leg_dir) <= -140.0
                    )
                    nn_deep_against = bool(
                        nn_fresh
                        and (nn_edge_180 * leg_dir) <= -0.40
                        and (nn_rev * leg_dir) <= -0.40
                    )
                    struct_against = bool(
                        (mtf_d_c * leg_dir) <= -0.45
                        and (intel.composite_score * leg_dir) <= -0.14
                    )
                    is_rec_c = bool(
                        (intel.r_15s * leg_dir) >= max(8.0, 0.18 * intel.atr_m1)
                        or (intel.cur_v * leg_dir) >= max(5.0, 0.14 * intel.atr_m1)
                    )

                    cut_thr_macro = -min(
                        2.20 * lot_sc, max(0.65 * lot_sc, 1.25 * one_atr_u)
                    )
                    cut_thr_abs = -min(
                        2.60 * lot_sc, max(1.15 * lot_sc, 2.15 * one_atr_u)
                    )
                    age_hc = now_ts - float(self.first_seen_by_tk.get(tk_i, now_ts))
                    peak_hc = float(self.peak_pnl_by_tk.get(tk_i, eff_pnl))
                    doa_struct_bad = bool(
                        struct_against
                        or (intel.smc_dir == -leg_dir and intel.tcn_dir == -leg_dir)
                        or macro_against
                        or blitz_deep_against
                        or (
                            age_hc >= 60.0
                            and (
                                (fut60 * leg_dir) <= -20.0
                                or (intel.r_1m * leg_dir) <= -20.0
                            )
                        )
                    )
                    cut_thr_doa = -min(
                        1.40 * lot_sc, max(0.65 * lot_sc, 1.05 * one_atr_u)
                    )
                    doa_cut_ok = bool(
                        age_hc >= 45.0
                        and peak_hc < (0.18 * lot_sc)
                        and (not is_rec_c)
                        and doa_struct_bad
                        and eff_pnl <= cut_thr_doa
                    )

                    macro_cut_ok = bool(
                        (
                            macro_against
                            or blitz_deep_against
                            or nn_deep_against
                            or struct_against
                        )
                        and eff_pnl <= cut_thr_macro
                        and ((not is_rec_c) or eff_pnl <= -1.85 * lot_sc)
                    )
                    abs_cut_ok = bool(
                        eff_pnl <= cut_thr_abs
                        and ((not is_rec_c) or eff_pnl <= -2.60 * lot_sc)
                    )
                    poker_fold_ok = False
                    if _fp_active_cut and user_sl_001 <= 0.0:
                        fp_cut_leg = max(
                            0.85,
                            min(
                                1.80, float(_fp_fl_cut.get("cut_per_leg", 1.20) or 1.20)
                            ),
                        )
                        fast_against = bool(
                            (intel.r_15s * leg_dir) <= -max(8.0, 0.16 * intel.atr_m1)
                            or (intel.r_1m * leg_dir) <= -max(18.0, 0.35 * intel.atr_m1)
                            or (intel.composite_score * leg_dir) <= -0.14
                        )
                        poker_fold_ok = bool(
                            (eff_pnl <= -fp_cut_leg and (not is_rec_c) and fast_against)
                            or (eff_pnl <= -max(1.80, 1.50 * fp_cut_leg))
                        )
                    if poker_fold_ok or doa_cut_ok or macro_cut_ok or abs_cut_ok:
                        cut_tag = (
                            "POKER_FOLD_BAD_HAND"
                            if poker_fold_ok
                            else "HARD_COUNTER_CUT"
                        )
                        cmds.append((cut_tag, f"CLOSE_POS|{tk_i}"))
                        self.closed_cooldown[tk_i] = now_ts
                        self.last_prune_ts = now_ts
                        self.last_hard_cut_ts = now_ts
                        self.last_hard_cut_dir = int(leg_dir)
                        cut_cnt += 1

        # 1) MCTS 2^k sebészeti vágás — KIZÁRÓLAG saját bot_pos jegyeken (kézi pilóta szent!)
        if (
            (not cmds)
            and (now_ts - self.last_prune_ts) >= 6.0
            and mcts_plan.get("prune_tickets")
        ):
            cut_done = 0
            for tk in mcts_plan["prune_tickets"]:
                if cut_done >= 2:
                    break
                tk_i = int(tk)
                if tk_i not in bot_set:
                    continue
                if (now_ts - self.closed_cooldown.get(tk_i, 0.0)) < 12.0:
                    continue
                cmds.append(("FLANK_PRUNE", f"CLOSE_POS|{tk_i}"))
                self.closed_cooldown[tk_i] = now_ts
                self.last_prune_ts = now_ts
                cut_done += 1

        # 2) Ellenoldali csapdák és DEFCON 2 STOP pajzs
        entry_mode = str(getattr(cfg, "entry_mode", "hybrid")).lower()
        max_pend_cfg_f = _resolve_cap(cfg, "max_pend", 10)
        _fp_fl = mcts_plan.get("fortress") or {}
        _fp_rg = (
            float(_fp_fl.get("rg_dist", 0.0) or 0.0) if _fp_fl.get("active") else 0.0
        )
        _p_base_f = float(mcts_plan.get("pend_base_dist", 0.0) or 0.0) or max(
            1.05 * intel.spread, 2.0
        )
        _p_step_f = float(mcts_plan.get("pend_step_dist", 0.0) or 0.0) or max(
            0.5 * intel.spread, 2.0
        )
        if entry_mode != "instant_only" and (now_ts - self.last_trap_ts) >= 2.5:
            min_col = max(1.0, min(0.45 * _p_step_f, max(1.0 * intel.spread, 2.0)))
            placed = False

            # v6.5 Automatikus Szárnysegéd: 1:1 Hátvéd védekező pending-létra (REARGUARD_SHIELD / TRAIL / TRIM)
            if intel.pilot_n > 0 and intel.pilot_dir != 0:
                rg_kind = "SELL_STOP" if intel.pilot_dir > 0 else "BUY_STOP"
                want_rg = min(max_pend_cfg_f, max(1, int(intel.pilot_n)))
                has_pw_rg = bool(getattr(intel, "has_pend_whitelist", True))
                bot_rgs: list[tuple[float, int, float]] = []
                for o in intel.live_pendings:
                    if str(o.get("order_kind", "")).upper() != rg_kind:
                        continue
                    otk = int(o.get("ticket", 0) or 0)
                    if otk <= 0:
                        continue
                    if has_pw_rg:
                        if otk not in intel.copilot_pending_tickets:
                            continue
                    elif intel.wingman_mode:
                        continue
                    opx = float(o.get("price", 0.0) or 0.0)
                    if opx <= 0.0:
                        continue
                    cur_d_rg = (
                        (intel.bid - opx)
                        if rg_kind == "SELL_STOP"
                        else (opx - intel.ask)
                    )
                    bot_rgs.append((cur_d_rg, otk, opx))
                bot_rgs.sort(key=lambda x: x[0])
                is_kentaur_rg = bool(getattr(cfg, "sl_duelist_mode", False))
                kentaur_rg_dists = [
                    max(0.55 * intel.atr_m1, 2.8 * intel.spread, 24.0),
                    max(2.00 * intel.atr_m1, 80.0),
                    max(2.60 * intel.atr_m1, 110.0),
                ]
                rg_base = (
                    _fp_rg
                    if _fp_rg > 0.0
                    else max(1.05 * intel.spread, _p_base_f * 1.15)
                )
                rg_step = max(1.0, _p_step_f)
                min_col_rg = max(1.0, min(0.45 * rg_step, max(1.0 * intel.spread, 2.0)))

                if len(bot_rgs) < want_rg:
                    rg_lot = round(max(0.01, float(intel.lot_unit)), 2)
                    need_rg = min(2, want_rg - len(bot_rgs))
                    added_rg_pxs: list[float] = []
                    for k_rg in range(want_rg):
                        if len(added_rg_pxs) >= need_rg:
                            break
                        dist_k = (
                            kentaur_rg_dists[min(k_rg, len(kentaur_rg_dists) - 1)]
                            if is_kentaur_rg
                            else (rg_base + k_rg * rg_step)
                        )
                        if (
                            (not is_kentaur_rg)
                            and float(getattr(cfg, "pend_dist_min", 0.0) or 0.0) <= 120.0
                        ):
                            _max_rg_cap = max(5.0 * intel.atr_m1, 220.0, _fp_rg)
                            dist_k = min(dist_k, _max_rg_cap)
                        px_k = round(
                            (intel.bid - dist_k)
                            if rg_kind == "SELL_STOP"
                            else (intel.ask + dist_k),
                            2,
                        )
                        coll_rg = any(
                            abs(float(oo.get("price", 0.0) or 0.0) - px_k) < min_col_rg
                            for oo in intel.live_pendings
                        ) or any(abs(rp - px_k) < min_col_rg for rp in added_rg_pxs)
                        if not coll_rg:
                            cmds.append(
                                (
                                    "REARGUARD_SHIELD",
                                    f"{rg_kind}|{px_k:.2f}|{rg_lot:.2f}",
                                )
                            )
                            added_rg_pxs.append(px_k)
                    if added_rg_pxs:
                        self.last_trap_ts = now_ts
                        placed = True
                elif len(bot_rgs) > 0:
                    if len(bot_rgs) > want_rg:
                        _, f_otk, _ = bot_rgs[-1]
                        if (now_ts - self.closed_cooldown.get(-f_otk, 0.0)) >= 6.0:
                            cmds.append(("REARGUARD_TRIM", f"CANCEL|{f_otk}"))
                            self.closed_cooldown[-f_otk] = now_ts
                            self.last_trap_ts = now_ts
                            placed = True
                    if not placed:
                        tr_cnt = 0
                        trail_slack_rg = (
                            max(0.35 * intel.atr_m1, 16.0)
                            if is_kentaur_rg
                            else max(0.65 * intel.atr_m1, 28.0)
                        )
                        for slot_rg, (cur_d_rg, otk, opx) in enumerate(bot_rgs):
                            if tr_cnt >= 2:
                                break
                            if (now_ts - self.closed_cooldown.get(-otk, 0.0)) < 6.0:
                                continue
                            target_k = (
                                kentaur_rg_dists[
                                    min(slot_rg, len(kentaur_rg_dists) - 1)
                                ]
                                if is_kentaur_rg
                                else (rg_base + slot_rg * rg_step)
                            )
                            if cur_d_rg <= target_k + trail_slack_rg:
                                continue
                            tgt_px = round(
                                (intel.bid - target_k)
                                if rg_kind == "SELL_STOP"
                                else (intel.ask + target_k),
                                2,
                            )
                            moves_closer = (
                                rg_kind == "SELL_STOP" and tgt_px > opx + 15.0
                            ) or (rg_kind == "BUY_STOP" and tgt_px < opx - 15.0)
                            if moves_closer:
                                cmds.append(
                                    ("REARGUARD_TRAIL", f"MODIFY|{otk}|{tgt_px:.2f}")
                                )
                                self.closed_cooldown[-otk] = now_ts
                                self.last_trap_ts = now_ts
                                placed = True
                                tr_cnt += 1

            h_stop = (
                None
                if (intel.pilot_n > 0 and intel.pilot_dir != 0)
                else mcts_plan.get("hedge_stop")
            )
            if h_stop is not None and (now_ts - self.last_trap_ts) >= 4.0:
                hk, hpx, hlot = h_stop
                same_stops = [
                    o
                    for o in intel.live_pendings
                    if str(o.get("order_kind", "")).upper() == hk
                ]
                if not same_stops:
                    cmds.append(
                        ("FLANK_HEDGE", f"{hk}|{float(hpx):.2f}|{float(hlot):.2f}")
                    )
                    self.last_trap_ts = now_ts
                    placed = True
                else:
                    # Nyertes rajtaütés mögött a távoli fedező STOP követi az árat, ha > max(3.6*ATR, $240) lemaradt
                    trail_lag = (
                        max(1.2 * intel.atr_m1, 0.35 * _fp_rg)
                        if _fp_rg > 0.0
                        else max(3.6 * intel.atr_m1, 240.0)
                    )
                    for o in same_stops:
                        otk = int(o.get("ticket", 0) or 0)
                        if otk <= 0:
                            continue
                        if getattr(intel, "has_pend_whitelist", True) and (
                            otk not in intel.copilot_pending_tickets
                        ):
                            continue
                        if (now_ts - self.closed_cooldown.get(-otk, 0.0)) < 15.0:
                            continue
                        opx = float(o.get("price", 0.0) or 0.0)
                        target_h = float(hpx)
                        if opx > 0.0 and abs(opx - intel.mid) > trail_lag:
                            moves_closer = (
                                hk == "SELL_STOP" and target_h > opx + 15.0
                            ) or (hk == "BUY_STOP" and target_h < opx - 15.0)
                            if moves_closer:
                                cmds.append(
                                    (
                                        "FLANK_HEDGE_TRAIL",
                                        f"MODIFY|{otk}|{target_h:.2f}",
                                    )
                                )
                                self.closed_cooldown[-otk] = now_ts
                                self.last_trap_ts = now_ts
                                placed = True
                                break

            allow_auto_traps = bool(
                getattr(cfg, "enable_auto_passive_traps", False)
            ) or bool(getattr(cfg, "btc_wingman_autonomous", False))
            if (not placed) and (intel.pilot_n > 0 or allow_auto_traps):
                blitz_trend_dir = int(cmd_out.get("blitz_trend_dir", 0) or 0)
                for okind, px, lot in mcts_plan.get("counter_traps", []) or []:
                    _ok_u = str(okind).upper()
                    if (
                        intel.pilot_n > 0
                        and intel.pilot_dir != 0
                        and (
                            (intel.pilot_dir > 0 and _ok_u == "SELL_LIMIT")
                            or (intel.pilot_dir < 0 and _ok_u == "BUY_LIMIT")
                        )
                    ):
                        continue  # v6.4 Pilóta-harmónia: ellentétes LIMIT tiltva (távoli FLANK_HEDGE STOP pajzs megmarad!)
                    if blitz_trend_dir != 0:
                        c_opp = (
                            blitz_trend_dir > 0
                            and str(okind).upper().startswith("SELL")
                        ) or (
                            blitz_trend_dir < 0 and str(okind).upper().startswith("BUY")
                        )
                        if c_opp:
                            continue
                    collides = any(
                        abs(float(o.get("price", 0.0) or 0.0) - float(px)) < min_col
                        for o in intel.live_pendings
                    )
                    if not collides:
                        cmds.append(
                            ("FLANK_TRAP", f"{okind}|{float(px):.2f}|{float(lot):.2f}")
                        )
                        self.last_trap_ts = now_ts
                        break

        if cmds:
            self.last_block_reason = f"OK:{cmds[0][0]}"
        else:
            _has_hedge_f = mcts_plan.get("hedge_stop") is not None
            _has_ctr_f = bool(mcts_plan.get("counter_traps"))
            _allow_auto_f = bool(getattr(cfg, "enable_auto_passive_traps", False))
            if intel.pilot_n == 0 and (not _allow_auto_f) and (not _has_hedge_f):
                self.last_block_reason = (
                    "AUTO_FLANK_OFF(no_hedge_stop,need_2pos_or_0.03lot)"
                )
            elif (not _has_hedge_f) and (not _has_ctr_f):
                self.last_block_reason = "MCTS_NO_FLANK_NEEDED"
            elif intel.pilot_n == 0 and (not _allow_auto_f):
                self.last_block_reason = "HEDGE_EXISTS_OR_CD+AUTO_TRAPS_OFF"
            else:
                self.last_block_reason = "FLANK_CD_OR_COLLISION"

        return cmds


class BtcHarvestTrailUnit:
    """Arató & Bróker SL Követő Egység: profit-biztosítás, szoros trailing és minimális veszteségű kilépés BTCUSD-n."""

    def __init__(self):
        self.peak_pnl_by_tk: dict[int, float] = {}
        self.min_pnl_by_tk: dict[int, float] = {}
        self.first_seen_by_tk: dict[int, float] = {}
        self.last_sl_by_tk: dict[int, tuple[float, float]] = {}
        self.be_protected_tks: set[int] = set()
        self.be_protected_ts: dict[int, float] = {}
        self.last_close_ts: float = 0.0

    @staticmethod
    def _verified_pnl(p: dict[str, Any], intel: BtcReconIntelSnapshot) -> float | None:
        """Kiszűri az MT5 tranziens pnl_usd=0.0 vagy hamis pozitív glitch-eket élő bid/ask alapján."""
        pnl = float(p.get("pnl_usd", 0.0) or 0.0)
        entry_px = float(p.get("price", 0.0) or 0.0)
        lot = max(0.01, float(p.get("lot", 0.01) or 0.01))
        is_buy = str(p.get("type", "")).upper() == "BUY"
        if entry_px > 0.0:
            px_pnl = (
                (intel.bid - entry_px) if is_buy else (entry_px - intel.ask)
            ) * lot
        else:
            px_pnl = pnl
        if (abs(pnl) < 0.01 and abs(px_pnl) > 0.15) or (pnl > 0.15 and px_pnl < -0.02):
            return None
        return min(pnl, px_pnl)

    def plan_commands(
        self,
        intel: BtcReconIntelSnapshot,
        cmd_out: dict[str, Any],
        mcts_plan: dict[str, Any],
        cfg: Any,
        now_ts: float,
        sigint: dict[str, Any] | None = None,
        nn_ob: dict[str, Any] | None = None,
    ) -> list[tuple[str, str]]:
        cmds: list[tuple[str, str]] = []
        trail_pat = float(mcts_plan.get("trail_patience", 0.55))
        min_stop_d = max(2.2 * intel.spread, 15.0)
        auto_close = bool(getattr(cfg, "auto_basket_close", True))
        spread_ok_close = intel.spread <= max(25.0, 0.55 * intel.atr_m1)
        both_sides = intel.buy_lots > 1e-6 and intel.sell_lots > 1e-6
        raid_dir_h = int(cmd_out.get("raid_dir", 0) or 0)

        # Aktív jegyek csúcs- és mélypont-nyereségének frissítése ellenőrzött PnL-ből
        live_tks = set()
        verified_by_tk: dict[int, float] = {}
        for p in intel.live_positions:
            tk = int(p.get("ticket", 0) or 0)
            live_tks.add(tk)
            if tk > 0 and tk not in self.first_seen_by_tk:
                self.first_seen_by_tk[tk] = now_ts
            eff_pnl = self._verified_pnl(p, intel)
            if eff_pnl is None:
                continue
            verified_by_tk[tk] = eff_pnl
            prev_pk = self.peak_pnl_by_tk.get(tk, eff_pnl)
            prev_mn = self.min_pnl_by_tk.get(tk, eff_pnl)
            self.peak_pnl_by_tk[tk] = max(prev_pk, eff_pnl)
            self.min_pnl_by_tk[tk] = min(prev_mn, eff_pnl)

        for old_tk in list(self.peak_pnl_by_tk.keys()):
            if old_tk not in live_tks:
                self.peak_pnl_by_tk.pop(old_tk, None)
                self.min_pnl_by_tk.pop(old_tk, None)
                self.first_seen_by_tk.pop(old_tk, None)
                self.last_sl_by_tk.pop(old_tk, None)
                self.be_protected_tks.discard(old_tk)
                self.be_protected_ts.pop(old_tk, None)
        self.be_protected_tks.intersection_update(live_tks)
        for _k in list(self.be_protected_ts.keys()):
            if _k not in live_tks:
                self.be_protected_ts.pop(_k, None)

        closed_tks: set[int] = set()
        blitz_trend_dir = int(cmd_out.get("blitz_trend_dir", 0) or 0)
        slow_trend_dir_h = int(cmd_out.get("slow_trend_dir", 0) or 0)
        strike_wave_dir_h = int(cmd_out.get("strike_wave_dir", 0) or 0)
        pressure_level_h = int(cmd_out.get("pressure_level", 0) or 0)
        sig_fresh_h = bool(sigint and sigint.get("fresh"))
        gtrend_h = (
            float(sigint.get("global_trend_score", 0.0) or 0.0) if sig_fresh_h else 0.0
        )
        mtf_d_h = float(intel.vec34[11])
        sweep_dir_h = float(intel.vec34[7])
        box_pos_h = float(intel.vec34[0])
        nn_fresh_h = bool(nn_ob and nn_ob.get("nn_fresh"))
        nn_e180_h = float(nn_ob.get("nn_edge_180s", 0.0) or 0.0) if nn_fresh_h else 0.0

        # 0) BRÓKER-SL PAJZS (MODIFY_POS_SL):
        #    - BLITZ_TREND / BLITZ_RAID / STRIKE_WAVE támadólábakon azonnal BE+profitba!
        #    - SLOW_TREND futón hosszabb lélegzőtér (>=1.55 ATR), hogy M1 kanócok ne dobják ki!
        #    - Lokális pangásban / kézi pilóta lábakon csak >= 1.25 ATR csúcs felett véd, hogy ne fojtsa le $20-os zajban!
        sl_cmds_cnt = 0
        max_sl_cmds = (
            3 if (pressure_level_h >= 1 and len(intel.live_positions) >= 2) else 2
        )
        for p in sorted(
            intel.live_positions,
            key=lambda pp: (
                0 if int(pp.get("ticket", 0) or 0) not in self.be_protected_tks else 1
            ),
        ):
            tk = int(p.get("ticket", 0) or 0)
            eff_pnl = verified_by_tk.get(tk)
            if eff_pnl is None:
                continue
            lot = max(0.01, float(p.get("lot", 0.01) or 0.01))
            entry_px = float(p.get("price", 0.0) or 0.0)
            if entry_px <= 0.0:
                continue
            pk = self.peak_pnl_by_tk.get(tk, eff_pnl)
            move_px = eff_pnl / lot
            pk_px = pk / lot
            is_buy = str(p.get("type", "")).upper() == "BUY"
            leg_dir = 1 if is_buy else -1
            is_bot_leg = (
                (tk in intel.bot_opened_tickets)
                if getattr(intel, "has_bot_whitelist", True)
                else (not intel.wingman_mode)
            )
            is_slow_runner = bool(
                is_bot_leg
                and slow_trend_dir_h != 0
                and leg_dir == slow_trend_dir_h
                and ((not nn_fresh_h) or (nn_e180_h * leg_dir) > -0.25)
            )
            is_offensive_leg = bool(
                is_bot_leg
                and (
                    (blitz_trend_dir != 0 and leg_dir == blitz_trend_dir)
                    or (raid_dir_h != 0 and leg_dir == raid_dir_h)
                    or (strike_wave_dir_h != 0 and leg_dir == strike_wave_dir_h)
                )
            )
            same_open_cnt_h = sum(
                1 for pp in intel.live_positions if pp.get("type") == p.get("type")
            )
            is_multiwave_cluster = bool(
                is_offensive_leg and pressure_level_h >= 1 and same_open_cnt_h >= 2
            )

            one_atr_usd = max(0.15, lot * intel.atr_m1)
            is_manual_pilot = not is_bot_leg
            if is_manual_pilot and bool(getattr(cfg, "sl_duelist_mode", False)):
                continue  # Kentaur: a pilóta kézi pozícióit kizárólag a felhasználó mozgathatja/módosíthatja!
            peak_rev_warn = bool(
                is_bot_leg
                and (
                    (
                        (sweep_dir_h * leg_dir) <= -0.5
                        and (
                            intel.smc_dir == -leg_dir
                            or intel.tcn_dir == -leg_dir
                            or intel.hmm_shock_against
                        )
                    )
                    or (
                        (box_pos_h * leg_dir) >= 1.15
                        and intel.smc_dir == -leg_dir
                        and intel.tcn_dir == -leg_dir
                    )
                )
            )
            if peak_rev_warn and (
                move_px >= max(40.0, 0.65 * intel.atr_m1, min_stop_d + 10.0)
                and eff_pnl >= max(0.45, 0.65 * one_atr_usd)
            ):
                sl_ready = True
            elif is_slow_runner:
                sl_ready = bool(
                    move_px >= max(95.0, 1.55 * intel.atr_m1, min_stop_d + 15.0)
                    and eff_pnl >= max(0.90, 1.45 * one_atr_usd)
                )
            elif is_offensive_leg:
                sl_ready = bool(
                    move_px >= max(55.0, 0.90 * intel.atr_m1, min_stop_d + 12.0)
                    and eff_pnl >= max(0.55, 0.85 * one_atr_usd)
                )
            elif is_manual_pilot:
                sl_ready = bool(
                    pk >= max(1.00, 1.80 * one_atr_usd)
                    and eff_pnl >= max(0.60, 1.15 * one_atr_usd)
                    and move_px >= max(65.0, 1.15 * intel.atr_m1, min_stop_d + 12.0)
                )
            else:
                sl_ready = bool(
                    pk >= max(0.85, 1.40 * one_atr_usd)
                    and eff_pnl >= max(0.60, 1.10 * one_atr_usd)
                    and move_px >= max(62.0, 1.15 * intel.atr_m1, min_stop_d + 12.0)
                )

            if sl_ready:
                first_shield = tk not in self.be_protected_tks
                breath_init = max(min_stop_d, 48.0, 0.70 * intel.atr_m1)
                breath_mid = max(min_stop_d, 38.0, 0.52 * intel.atr_m1)
                breath_hi = max(min_stop_d, 30.0, 0.36 * intel.atr_m1)
                if is_manual_pilot:
                    lock_px = min(
                        move_px - max(min_stop_d, 0.45 * intel.atr_m1), 0.50 * pk_px
                    )
                elif peak_rev_warn:
                    lock_px = min(
                        move_px - max(min_stop_d, 22.0, 0.35 * intel.atr_m1),
                        max(0.65 * move_px, 0.72 * pk_px),
                    )
                elif pk_px >= max(180.0, 2.25 * intel.atr_m1):
                    lock_px = min(move_px - breath_hi, max(85.0, 0.78 * pk_px))
                elif pk_px >= max(95.0, 1.50 * intel.atr_m1):
                    lock_px = min(move_px - breath_mid, max(38.0, 0.64 * pk_px))
                elif is_slow_runner:
                    breath_slow = max(min_stop_d, 55.0, 0.72 * intel.atr_m1)
                    lock_px = min(move_px - breath_slow, max(12.0, 0.35 * move_px))
                elif is_offensive_leg:
                    breath_off = max(min_stop_d, 45.0, 0.68 * intel.atr_m1)
                    lock_px = min(move_px - breath_off, max(8.0, 0.24 * move_px))
                else:
                    lock_px = min(move_px - breath_init, max(8.0, 0.24 * move_px))
                if lock_px <= 0.0:
                    continue

                sl_step = (
                    max(8.0, 0.18 * intel.atr_m1)
                    if pk_px >= 95.0
                    else max(10.0, 0.25 * intel.atr_m1)
                )
                if is_buy:
                    tgt_sl = round(entry_px + lock_px, 2)
                    if tgt_sl > entry_px and tgt_sl <= intel.bid - min_stop_d:
                        prev_sl, prev_t = self.last_sl_by_tk.get(tk, (0.0, 0.0))
                        if first_shield or (
                            tgt_sl > prev_sl + sl_step and (now_ts - prev_t) >= 3.0
                        ):
                            tag = "SL_SHIELD_BE" if first_shield else "HARVEST_SL"
                            cmds.append((tag, f"MODIFY_POS_SL|{tk}|{tgt_sl:.2f}"))
                            self.last_sl_by_tk[tk] = (tgt_sl, now_ts)
                            self.be_protected_tks.add(tk)
                            if tk not in self.be_protected_ts:
                                self.be_protected_ts[tk] = now_ts
                            sl_cmds_cnt += 1
                else:
                    tgt_sl = round(entry_px - lock_px, 2)
                    if tgt_sl < entry_px and tgt_sl >= intel.ask + min_stop_d:
                        prev_sl, prev_t = self.last_sl_by_tk.get(tk, (1e12, 0.0))
                        if first_shield or (
                            tgt_sl < prev_sl - sl_step and (now_ts - prev_t) >= 3.0
                        ):
                            tag = "SL_SHIELD_BE" if first_shield else "HARVEST_SL"
                            cmds.append((tag, f"MODIFY_POS_SL|{tk}|{tgt_sl:.2f}"))
                            self.last_sl_by_tk[tk] = (tgt_sl, now_ts)
                            self.be_protected_tks.add(tk)
                            if tk not in self.be_protected_ts:
                                self.be_protected_ts[tk] = now_ts
                            sl_cmds_cnt += 1
                if sl_cmds_cnt >= max_sl_cmds:
                    break

        # 0b) Véletlenül betöltött L5_BAIT (>=0.029 lot) gyors profitmentése (+$0.35+) — Fortress/Pókermester 0.03-0.05 lot valós tét!
        _fp_hv = mcts_plan.get("fortress") or {}
        _fp_hv_on = bool(_fp_hv.get("active"))
        _er_hv = float(_fp_hv.get("er_5m", getattr(intel, "mh_eff_30m", 0.30)) or 0.30)
        if (
            (not cmds)
            and (not _fp_hv_on)
            and auto_close
            and spread_ok_close
            and (now_ts - self.last_close_ts) >= 2.0
        ):
            for p in intel.bot_pos:
                tk = int(p.get("ticket", 0) or 0)
                if intel.bot_opened_tickets and tk not in intel.bot_opened_tickets:
                    continue
                lot_b = max(0.01, float(p.get("lot", 0.01) or 0.01))
                eff_pnl = verified_by_tk.get(tk)
                if lot_b >= 0.029 and eff_pnl is not None and eff_pnl >= 0.35:
                    cmds.append(("BAIT_FILL_EXIT", f"CLOSE_POS|{tk}"))
                    closed_tks.add(tk)
                    self.last_close_ts = now_ts
                    break

        # 0b2) Pókermester Anti-Kapzsiság & Anti-Rémült-Cent aratás + felhasználói panel TP (CSAK bot pozíciókon, kézi szent!)
        user_tp_001 = float(getattr(cfg, "tp_per_001", 0.0) or 0.0)
        if (
            user_tp_001 > 0.0
            and spread_ok_close
            and (now_ts - self.last_close_ts) >= 2.0
        ):
            for p in intel.bot_pos:
                tk = int(p.get("ticket", 0) or 0)
                if tk <= 0:
                    continue
                if (
                    getattr(intel, "has_bot_whitelist", True)
                    and tk not in intel.bot_opened_tickets
                ):
                    continue
                eff_pnl = verified_by_tk.get(tk)
                lot = max(0.01, float(p.get("lot", 0.01) or 0.01))
                if eff_pnl is not None and eff_pnl >= user_tp_001 * (lot / 0.01):
                    cmds = [
                        (t, c)
                        for (t, c) in cmds
                        if not (c.startswith(f"MODIFY_POS_SL|{tk}|"))
                    ]
                    cmds.append(("PANEL_IND_TP", f"CLOSE_POS|{tk}"))
                    closed_tks.add(tk)
                    self.last_close_ts = now_ts
                    break

        if (
            (not cmds)
            and _fp_hv_on
            and auto_close
            and spread_ok_close
            and (now_ts - self.last_close_ts) >= 2.5
        ):
            for p in intel.bot_pos:
                tk = int(p.get("ticket", 0) or 0)
                if tk <= 0:
                    continue
                if (
                    getattr(intel, "has_bot_whitelist", True)
                    and tk not in intel.bot_opened_tickets
                ):
                    continue
                eff_pnl = verified_by_tk.get(tk)
                if eff_pnl is None:
                    continue
                pk = float(self.peak_pnl_by_tk.get(tk, eff_pnl))
                lot = max(0.01, float(p.get("lot", 0.01) or 0.01))
                one_atr_u = max(0.15, lot * intel.atr_m1)
                leg_dir = 1 if str(p.get("type", "")).upper() == "BUY" else -1
                penny_floor = max(0.45, 3.0 * intel.spread * lot)
                strong_runner_alive = bool(
                    _er_hv >= 0.32
                    and (intel.r_15s * leg_dir) >= 0.0
                    and (intel.composite_score * leg_dir) >= 0.05
                )
                mom_stalling = bool(
                    _er_hv < 0.28
                    or (intel.r_15s * leg_dir) <= -max(6.0, 0.14 * intel.atr_m1)
                    or (intel.composite_score * leg_dir) <= -0.05
                    or bool(_fp_hv.get("tqc_harvest_signal"))
                )
                if (
                    pk >= max(1.50, 1.80 * one_atr_u)
                    and eff_pnl >= penny_floor
                    and (
                        eff_pnl <= 0.68 * pk
                        or (intel.r_15s * leg_dir) <= -max(12.0, 0.25 * intel.atr_m1)
                    )
                ):
                    cmds.append(("POKER_RUNNER_LOCK", f"CLOSE_POS|{tk}"))
                    closed_tks.add(tk)
                    self.last_close_ts = now_ts
                    break
                if (
                    (not strong_runner_alive)
                    and mom_stalling
                    and eff_pnl >= max(0.55, penny_floor, 0.70 * one_atr_u)
                    and (eff_pnl <= 0.75 * pk or pk >= max(0.75, 0.90 * one_atr_u))
                ):
                    cmds.append(("POKER_BANK_CHIPS", f"CLOSE_POS|{tk}"))
                    closed_tks.add(tk)
                    self.last_close_ts = now_ts
                    break

        # 0c) CSÚCS-ENGEDELMESSÉG PROFIKIVÉTEL: Sweep + ellentétes SMC + (TCN vagy HMM-vészjel) nyerő bot lábnál -> profit kimentése!
        if (
            (not cmds)
            and auto_close
            and spread_ok_close
            and (now_ts - self.last_close_ts) >= 4.0
        ):
            for p in intel.bot_pos:
                tk = int(p.get("ticket", 0) or 0)
                if intel.bot_opened_tickets and tk not in intel.bot_opened_tickets:
                    continue
                leg_dir = 1 if str(p.get("type", "")).upper() == "BUY" else -1
                if (
                    (sweep_dir_h * leg_dir) <= -0.5
                    and intel.smc_dir == -leg_dir
                    and (intel.tcn_dir == -leg_dir or intel.hmm_shock_against)
                ):
                    lot_h = max(0.01, float(p.get("lot", 0.01) or 0.01))
                    one_atr_h = max(0.15, lot_h * intel.atr_m1)
                    eff_pnl = verified_by_tk.get(tk)
                    if eff_pnl is not None and eff_pnl >= max(0.75, 1.00 * one_atr_h):
                        cmds.append(("PEAK_OBEDIENCE_HARVEST", f"CLOSE_POS|{tk}"))
                        closed_tks.add(tk)
                        self.last_close_ts = now_ts
                        break

        # 0d) SG10C: Gerilla zsákmány-védelem (GUERRILLA_LOOT_LOCK) lendületvesztésnél
        if (
            (not cmds)
            and auto_close
            and (not both_sides)
            and spread_ok_close
            and (now_ts - self.last_close_ts) >= 4.0
        ):
            for p in intel.bot_pos:
                tk = int(p.get("ticket", 0) or 0)
                if intel.bot_opened_tickets and tk not in intel.bot_opened_tickets:
                    continue
                leg_dir = 1 if str(p.get("type", "")).upper() == "BUY" else -1
                if (
                    (blitz_trend_dir != 0 and leg_dir == blitz_trend_dir)
                    or (raid_dir_h != 0 and leg_dir == raid_dir_h)
                    or (slow_trend_dir_h != 0 and leg_dir == slow_trend_dir_h)
                ):
                    continue
                lot_h = max(0.01, float(p.get("lot", 0.01) or 0.01))
                one_atr_h = max(0.15, lot_h * intel.atr_m1)
                eff_pnl = verified_by_tk.get(tk)
                if eff_pnl is None:
                    continue
                pk = self.peak_pnl_by_tk.get(tk, eff_pnl)
                if (
                    pk >= max(0.70, 1.15 * one_atr_h)
                    and eff_pnl >= max(0.25, 0.35 * one_atr_h)
                    and eff_pnl <= 0.55 * pk
                    and (intel.r_15s * leg_dir) <= -max(10.0, 0.22 * intel.atr_m1)
                    and (
                        intel.smc_dir == -leg_dir
                        or intel.tcn_dir == -leg_dir
                        or (intel.composite_score * leg_dir) <= -0.10
                    )
                ):
                    cmds.append(("GUERRILLA_LOOT_LOCK", f"CLOSE_POS|{tk}"))
                    closed_tks.add(tk)
                    self.last_close_ts = now_ts
                    break

        # 1) HARVEST_CLOSE lezárás: aktív BLITZ_TREND / BLITZ_RAID, BE-SL védett vezérláb (MTF>=0.70) és élő SIGINT-védett nyerők védve!
        if (
            (not cmds)
            and auto_close
            and mcts_plan.get("harvest_secure")
            and spread_ok_close
            and (now_ts - self.last_close_ts) >= 5.0
        ):
            for p in intel.bot_pos:
                tk = int(p.get("ticket", 0) or 0)
                if intel.bot_opened_tickets and tk not in intel.bot_opened_tickets:
                    continue
                leg_dir = 1 if str(p.get("type", "")).upper() == "BUY" else -1
                if _fp_hv_on:
                    _sr_hw = bool(
                        _er_hv >= 0.32
                        and (intel.r_15s * leg_dir) >= 0.0
                        and (intel.composite_score * leg_dir) >= 0.05
                    )
                    if _sr_hw and eff_pnl < max(0.65, 3.5 * intel.spread * lot):
                        continue
                if (blitz_trend_dir != 0 and leg_dir == blitz_trend_dir) or (
                    raid_dir_h != 0 and leg_dir == raid_dir_h
                ):
                    continue
                if (
                    tk in self.be_protected_tks
                    and (mtf_d_h * leg_dir) >= 0.70
                    and ((not nn_fresh_h) or (nn_e180_h * leg_dir) > -0.25)
                ):
                    continue
                if (
                    sig_fresh_h
                    and tk in self.be_protected_tks
                    and (intel.signal_dir == leg_dir or (gtrend_h * leg_dir) >= 0.15)
                ):
                    continue
                lot = max(0.01, float(p.get("lot", 0.01) or 0.01))
                eff_pnl = verified_by_tk.get(tk)
                if _fp_hv_on and eff_pnl is not None:
                    _sr_hc = bool(
                        _er_hv >= 0.32
                        and (intel.r_15s * leg_dir) >= 0.0
                        and (intel.composite_score * leg_dir) >= 0.05
                    )
                    if _sr_hc and eff_pnl < max(0.65, 3.5 * intel.spread * lot):
                        continue
                opp_pl_h = intel.sell_pl if leg_dir == 1 else intel.buy_pl
                if (
                    both_sides
                    and opp_pl_h <= -0.40
                    and (eff_pnl or 0.0) + opp_pl_h < 0.25
                ):
                    continue
                if (
                    slow_trend_dir_h != 0
                    and leg_dir == slow_trend_dir_h
                    and ((not nn_fresh_h) or (nn_e180_h * leg_dir) > -0.25)
                ):
                    harv_thr = min(3.60, max(1.85, 3.20 * lot * intel.atr_m1))
                else:
                    harv_thr = (
                        max(1.10, 1.25 * lot * intel.atr_m1)
                        if sig_fresh_h
                        else max(0.85, 1.10 * lot * intel.atr_m1)
                    )
                if eff_pnl is not None and eff_pnl >= harv_thr:
                    cmds.append(("HARVEST_CLOSE", f"CLOSE_POS|{tk}"))
                    closed_tks.add(tk)
                    self.last_close_ts = now_ts
                    break

        # 1b) HARVEST_WING: fedezett/többpozíciós könyvben aratás visszahúzáskor vagy SIGINT fordulónál (BLITZ_TREND/RAID védve!)
        if (
            (not cmds)
            and auto_close
            and spread_ok_close
            and (now_ts - self.last_close_ts) >= 5.0
            and (both_sides or len(intel.live_positions) >= 2)
        ):
            sig_fresh = bool(sigint and sigint.get("fresh"))
            short_lead = (
                float(sigint.get("short_lead_signal", 0.0) or 0.0) if sig_fresh else 0.0
            )
            for p in intel.bot_pos:
                tk = int(p.get("ticket", 0) or 0)
                if intel.bot_opened_tickets and tk not in intel.bot_opened_tickets:
                    continue
                eff_pnl = verified_by_tk.get(tk)
                if eff_pnl is None:
                    continue
                lot = max(0.01, float(p.get("lot", 0.01) or 0.01))
                one_atr_u = max(0.15, lot * intel.atr_m1)
                pk = self.peak_pnl_by_tk.get(tk, eff_pnl)
                leg_dir = 1 if str(p.get("type", "")).upper() == "BUY" else -1
                if _fp_hv_on:
                    _sr_hw = bool(
                        _er_hv >= 0.32
                        and (intel.r_15s * leg_dir) >= 0.0
                        and (intel.composite_score * leg_dir) >= 0.05
                    )
                    if _sr_hw and eff_pnl < max(0.65, 3.5 * intel.spread * lot):
                        continue
                if (blitz_trend_dir != 0 and leg_dir == blitz_trend_dir) or (
                    raid_dir_h != 0 and leg_dir == raid_dir_h
                ):
                    continue
                if both_sides:
                    opp_pl = intel.sell_pl if leg_dir == 1 else intel.buy_pl
                    if (
                        opp_pl <= -0.40
                        and (eff_pnl + opp_pl) < 0.25
                        and eff_pnl < max(2.20, 1.80 * one_atr_u)
                    ):
                        continue
                trail_pullback = (
                    pk >= max(1.10, 1.40 * one_atr_u)
                    and eff_pnl >= max(0.85, 1.10 * one_atr_u)
                    and eff_pnl <= 0.72 * pk
                )
                wing_flip = (
                    both_sides
                    and eff_pnl >= max(0.95, 1.15 * one_atr_u)
                    and (
                        (short_lead * leg_dir <= -0.15)
                        or (intel.cur_v * leg_dir <= -max(4.0, 0.12 * intel.atr_m1))
                    )
                )
                if trail_pullback or wing_flip:
                    cmds.append(("HARVEST_WING", f"CLOSE_POS|{tk}"))
                    closed_tks.add(tk)
                    self.last_close_ts = now_ts
                    break

        # 2) Vesztő / állóháborús pozíció minimális veszteségű lezárása csak valódi mély visszaesés utáni felpattanásnál
        in_alert = bool(
            int(mcts_plan.get("defcon", 1)) >= 2
            or int(mcts_plan.get("tactical_arm_id", 0)) == 5
            or int(cmd_out.get("playbook_id", 0)) == 5
        )
        if (not cmds) and in_alert and (now_ts - self.last_close_ts) >= 5.0:
            for p in intel.bot_pos:
                tk = int(p.get("ticket", 0) or 0)
                eff_pnl = verified_by_tk.get(tk)
                if eff_pnl is None:
                    continue
                min_pnl = float(self.min_pnl_by_tk.get(tk, eff_pnl))
                age = now_ts - float(self.first_seen_by_tk.get(tk, now_ts))
                leg_dir = 1 if str(p.get("type", "")).upper() == "BUY" else -1
                was_losing_deep = min_pnl <= -0.90
                is_stalemate_loss = age >= 240.0 and min_pnl <= -0.50 and eff_pnl < 0.0
                if (
                    is_stalemate_loss
                    and (not was_losing_deep)
                    and (mtf_d_h * leg_dir) >= 0.65
                    and nn_fresh_h
                    and (nn_e180_h * leg_dir) >= 0.12
                ):
                    continue
                if (was_losing_deep or is_stalemate_loss) and (
                    -0.12 <= eff_pnl <= 0.05
                ):
                    cmds.append(("MIN_LOSS_EXIT", f"CLOSE_POS|{tk}"))
                    closed_tks.add(tk)
                    self.last_close_ts = now_ts
                    break

        return cmds


class BtcL5BaitDecoyUnit:
    """
    L5 Empirikus Csali (Decoy) Egység — Magasabb lotos (0.03–0.05) eltoló fal @ 1.45–2.15 ATR,
    3-rétegű rászúrás-elleni védőpajzzsal (BAIT_ABORT / BAIT_PULL / Outer-Decay).
    """

    def __init__(self):
        self.last_place_ts: float = 0.0
        self.last_any_cancel_ts: float = 0.0
        self.last_bait_arm_ts: float = 0.0
        self.last_bait_ref_mid: float = 0.0
        self.last_bait_dir: int = 0
        self.last_mod_by_tk: dict[int, float] = {}
        self.last_cancel_by_tk: dict[int, float] = {}
        self.pulls_count: int = 0
        self.aborts_count: int = 0
        self.last_status: dict[str, Any] = {
            "active": False,
            "ticket": 0,
            "kind": "—",
            "lot": 0.0,
            "dist_usd": 0.0,
            "dist_atr": 0.0,
            "pulls": 0,
            "aborts": 0,
            "target_dir": 0,
            "austerlitz_dir": 0,
        }

    def plan_commands(
        self,
        intel: BtcReconIntelSnapshot,
        cmd_out: dict[str, Any],
        mcts_plan: dict[str, Any],
        cfg: Any,
        now_ts: float,
        sigint: dict[str, Any] | None = None,
        nn_ob: dict[str, Any] | None = None,
    ) -> list[tuple[str, str]]:
        cmds: list[tuple[str, str]] = []
        if bool((mcts_plan.get("fortress") or {}).get("active")):
            self.last_bait_arm_ts = 0.0
            self.last_status = {
                "active": False,
                "ticket": 0,
                "kind": "—",
                "lot": 0.0,
                "dist_usd": 0.0,
                "dist_atr": 0.0,
                "pulls": int(self.pulls_count),
                "aborts": int(self.aborts_count),
                "target_dir": 0,
                "austerlitz_dir": 0,
            }
            return cmds
        entry_mode = str(getattr(cfg, "entry_mode", "hybrid")).lower()
        atr = max(12.0, float(intel.atr_m1))
        spr = max(0.5, float(intel.spread))
        rtt = max(0.55, float(intel.ema_rtt_sec))

        # L5 kitettség = 0.03..0.05 lot (alatta marad az L8+ stop-hunt tüskének)
        bait_lot = round(min(0.05, max(0.03, float(intel.lot_unit) * 4.0)), 2)

        # Kívánt csali-irány: BLITZ_TREND alatt SOHA ne álljon a vonat elé; amúgy nyitott túlsúly javára (dom_dir)
        dom_dir = (
            1
            if intel.buy_lots > intel.sell_lots + 1e-6
            else (-1 if intel.sell_lots > intel.buy_lots + 1e-6 else 0)
        )
        cmd_dir = int(cmd_out.get("cmd_dir", intel.signal_dir))
        blitz_trend_dir = int(cmd_out.get("blitz_trend_dir", 0) or 0)
        if blitz_trend_dir != 0:
            bait_dir = blitz_trend_dir
        elif dom_dir != 0:
            bait_dir = dom_dir
        elif cmd_dir != 0:
            bait_dir = cmd_dir
        elif abs(intel.composite_score) >= 0.08:
            bait_dir = 1 if intel.composite_score > 0.0 else -1
        else:
            bait_dir = int(intel.signal_dir)

        # Ingerküszöb távolságok az empirikus BTC mikrostruktúra-elemzésből és >=0.55s mérési tehetetlenségből
        d_min_safe = max(
            1.45 * atr, 5.0 * spr + 2.2 * abs(intel.cur_v) * rtt + 16.0, 68.0
        )
        d_target = min(max(1.80 * atr, d_min_safe), max(2.90 * atr, 145.0))
        d_abort = max(0.85 * atr, 42.0)
        d_pull_dist = max(1.15 * atr, 3.5 * spr + 2.2 * abs(intel.cur_v) * rtt, 56.0)
        d_pull_vel_dist = max(1.40 * atr, 64.0)
        vel_trig = max(10.0, 0.32 * atr)
        d_escape = max(1.95 * atr, d_min_safe + 20.0)
        d_outer_max = max(3.05 * atr, 150.0)

        active_baits: list[tuple[dict[str, Any], int, float, float]] = []
        for o in intel.live_pendings:
            lot_o = float(o.get("lot", 0.01) or 0.01)
            if lot_o < 0.029:
                continue
            tk = int(o.get("ticket", 0) or 0)
            if intel.wingman_mode and tk not in intel.copilot_pending_tickets:
                continue
            ok = str(o.get("order_kind", "")).upper()
            opx = float(o.get("price", 0.0) or 0.0)
            if ok not in ("BUY_LIMIT", "SELL_LIMIT") or opx <= 0.0:
                continue
            o_dir = 1 if ok == "BUY_LIMIT" else -1
            dist_usd = (intel.bid - opx) if o_dir == 1 else (opx - intel.ask)
            active_baits.append((o, o_dir, dist_usd, dist_usd / atr))

        handled_cancel = False
        cancelled_tks: set[int] = set()
        # Duplikátum-vágás (max 1 L5 csali élhet egyszerre; az optimális célzónához legközelebbit tartjuk meg)
        ordered_baits = sorted(active_baits, key=lambda x: abs(x[2] - d_target))
        if len(ordered_baits) > 1:
            dedup_cnt = 0
            for extra_o, _, _, _ in ordered_baits[1:]:
                if dedup_cnt >= 2:
                    break
                etk = int(extra_o.get("ticket", 0) or 0)
                if (now_ts - self.last_cancel_by_tk.get(etk, 0.0)) >= 3.5:
                    cmds.append(("BAIT_DEDUP", f"CANCEL|{etk}"))
                    self.last_cancel_by_tk[etk] = now_ts
                    self.last_any_cancel_ts = now_ts
                    self.aborts_count += 1
                    handled_cancel = True
                    cancelled_tks.add(etk)
                    dedup_cnt += 1

        sig_fresh = bool(sigint and sigint.get("fresh"))
        threat_dir = int(sigint.get("bait_threat_dir", 0) or 0) if sig_fresh else 0

        primary_bait = None
        guard_cmds = 0
        for o, o_dir, dist_usd, dist_atr in ordered_baits:
            tk = int(o.get("ticket", 0) or 0)
            if tk in cancelled_tks:
                continue
            ok = str(o.get("order_kind", "")).upper()
            if primary_bait is None:
                primary_bait = (
                    tk,
                    ok,
                    float(o.get("lot", bait_lot)),
                    dist_usd,
                    dist_atr,
                )
                if self.last_bait_arm_ts <= 0.0 or self.last_bait_dir != o_dir:
                    self.last_bait_arm_ts = now_ts
                    self.last_bait_ref_mid = intel.mid
                    self.last_bait_dir = o_dir
            if guard_cmds >= 2:
                continue
            toward_v = (-intel.cur_v) if o_dir == 1 else intel.cur_v

            # SIGINT 0.5s Turbo-Pajzs: ha a futures már elindult a csali felé, emelt ABORT / PULL küszöb
            d_abort_eff = (
                max(d_abort, 1.05 * atr, 48.0) if (threat_dir == -o_dir) else d_abort
            )
            d_pull_eff = (
                max(d_pull_dist, 1.55 * atr, 72.0)
                if (threat_dir == -o_dir)
                else d_pull_dist
            )

            # 1. réteg: Azonnali ABORT
            short_lead_sig = (
                float(sigint.get("short_lead_signal", 0.0) or 0.0) if sig_fresh else 0.0
            )
            if dom_dir != 0:
                wrong_dir = bait_dir != 0 and o_dir != bait_dir
            else:
                wrong_dir = (
                    bait_dir != 0
                    and o_dir != bait_dir
                    and (now_ts - self.last_bait_arm_ts) >= 12.0
                    and (
                        abs(intel.composite_score) >= 0.22
                        or abs(short_lead_sig) >= 0.25
                    )
                )
            is_kentaur_b = bool(getattr(cfg, "sl_duelist_mode", False))
            is_urgent_abort = (
                dist_usd <= d_abort_eff
                or spr > 38.0
                or entry_mode == "instant_only"
                or is_kentaur_b
            )
            if is_urgent_abort or wrong_dir:
                cancel_cd = 0.8 if is_urgent_abort else 2.5
                if (now_ts - self.last_cancel_by_tk.get(tk, 0.0)) >= cancel_cd:
                    cmds.append(("BAIT_ABORT", f"CANCEL|{tk}"))
                    self.last_cancel_by_tk[tk] = now_ts
                    self.last_any_cancel_ts = now_ts
                    self.aborts_count += 1
                    handled_cancel = True
                    guard_cmds += 1
                continue

            # 2. réteg: Sürgős elrántás (BAIT_PULL)
            need_pull = (dist_usd <= d_pull_eff) or (
                toward_v >= vel_trig and dist_usd <= d_pull_vel_dist
            )
            if need_pull and (now_ts - self.last_mod_by_tk.get(tk, 0.0)) >= 1.0:
                npx = round(
                    (intel.bid - d_escape) if o_dir == 1 else (intel.ask + d_escape), 2
                )
                cmds.append(("BAIT_PULL", f"MODIFY|{tk}|{npx:.2f}"))
                self.last_mod_by_tk[tk] = now_ts
                self.pulls_count += 1
                guard_cmds += 1
                continue

            # 3. réteg: Külső ingerküszöb felett (>3.05 ATR) visszahúzás édes zónába
            if (
                dist_usd > d_outer_max
                and (now_ts - self.last_mod_by_tk.get(tk, 0.0)) >= 4.0
            ):
                npx = round(
                    (intel.bid - d_target) if o_dir == 1 else (intel.ask + d_target), 2
                )
                cmds.append(("BAIT_RECENTER", f"MODIFY|{tk}|{npx:.2f}"))
                self.last_mod_by_tk[tk] = now_ts
                guard_cmds += 1

        # Ha nincs aktív L5 csali, helyezzünk ki 1-et az optimális 1.45–2.15 ATR zónába (bridge echo védő cooldownnal)
        max_pend = _resolve_cap(cfg, "max_pend", 10)
        bait_cd = max(
            11.5, _organic_jitter(15.0, 0.18, self.last_place_ts, float(bait_dir))
        )
        pb_id_bait = int(cmd_out.get("playbook_id", 0) or 0)
        allow_auto_bait = bool(getattr(cfg, "enable_l5_bait", False))
        if (
            (not active_baits)
            and (not handled_cancel)
            and entry_mode != "instant_only"
            and (not bool(getattr(cfg, "sl_duelist_mode", False)))
            and (intel.pilot_n > 0 or allow_auto_bait)
            and bait_dir != 0
            and spr <= 35.0
            and atr >= 15.0
            and (not (intel.pilot_n == 0 and (pb_id_bait in (0, 5) or atr >= 85.0)))
            and len(intel.live_pendings) < max(1, max_pend - 1)
            and (now_ts - self.last_place_ts) >= bait_cd
            and (now_ts - self.last_any_cancel_ts) >= 6.0
            and (
                not (
                    intel.wingman_mode
                    and intel.pilot_n == 0
                    and not intel.autonomous_allowed
                )
            )
        ):
            if bait_dir > 0:
                bkind, bpx = "BUY_LIMIT", round(intel.bid - d_target, 2)
            else:
                bkind, bpx = "SELL_LIMIT", round(intel.ask + d_target, 2)
            cmds.append(("L5_BAIT", f"{bkind}|{bpx:.2f}|{bait_lot:.2f}"))
            self.last_place_ts = now_ts
            self.last_bait_arm_ts = now_ts
            self.last_bait_ref_mid = intel.mid
            self.last_bait_dir = bait_dir
            primary_bait = (
                0,
                bkind,
                bait_lot,
                round(d_target, 2),
                round(d_target / atr, 2),
            )

        if primary_bait is not None:
            tk_b, ok_b, lot_b, d_u, d_a = primary_bait
            pb_dir = 1 if ok_b == "BUY_LIMIT" else -1
            short_lead_b = (
                float(sigint.get("short_lead_signal", 0.0) or 0.0) if sig_fresh else 0.0
            )
            obi5_b = float(sigint.get("obi_5", 0.0) or 0.0) if sig_fresh else 0.0
            austerlitz_dir = (
                pb_dir
                if (
                    (not handled_cancel)
                    and self.last_bait_arm_ts > 0.0
                    and 3.0 <= (now_ts - self.last_bait_arm_ts) <= 25.0
                    and threat_dir != -pb_dir
                    and ((intel.mid - self.last_bait_ref_mid) * pb_dir)
                    >= max(6.0, 0.18 * atr)
                    and sig_fresh
                    and (short_lead_b * pb_dir >= 0.20 or obi5_b * pb_dir >= 0.25)
                )
                else 0
            )
            self.last_status = {
                "active": True,
                "ticket": int(tk_b),
                "kind": str(ok_b),
                "lot": round(float(lot_b), 2),
                "dist_usd": round(float(d_u), 1),
                "dist_atr": round(float(d_a), 2),
                "pulls": int(self.pulls_count),
                "aborts": int(self.aborts_count),
                "target_dir": int(bait_dir),
                "austerlitz_dir": int(austerlitz_dir),
            }
        else:
            self.last_bait_arm_ts = 0.0
            self.last_status = {
                "active": False,
                "ticket": 0,
                "kind": "—",
                "lot": 0.0,
                "dist_usd": 0.0,
                "dist_atr": 0.0,
                "pulls": int(self.pulls_count),
                "aborts": int(self.aborts_count),
                "target_dir": int(bait_dir),
                "austerlitz_dir": 0,
            }

        return cmds


class BtcHardSafetyGuard:
    """Egyetlen vékony fizikai biztonsági kapu az L4 egységek kimenetén (0 = ∞ korlátlan)."""

    @staticmethod
    def filter(
        tagged_cmds: list[tuple[str, str]],
        intel: BtcReconIntelSnapshot,
        cfg: Any,
        inflight_pends: int = 0,
    ) -> tuple[list[str], list[str]]:
        entry_mode = str(getattr(cfg, "entry_mode", "hybrid")).lower()
        manual_exit_only = bool(getattr(cfg, "manual_exit_only", False))
        max_pos = _resolve_cap(cfg, "max_pos", 10)
        max_pend = _resolve_cap(cfg, "max_pend", 10)
        extreme_spread = intel.spread > max(45.0, 0.65 * intel.atr_m1)

        eff_pos = intel.pilot_n + intel.bot_n
        cur_pends = len(intel.live_pendings) + max(0, int(inflight_pends))
        new_pends_sent = 0
        max_new_pends = min(6, max(2, max_pend - cur_pends))

        approved: list[str] = []
        active_units: list[str] = []
        seen_cmds: set[str] = set()
        canceled_or_closed_tks: set[str] = set()
        modified_tks: set[tuple[str, str]] = set()
        new_mkt_sent = 0

        for unit_tag, cmd in tagged_cmds:
            if len(approved) >= 10:
                break
            if cmd in seen_cmds:
                continue
            parts = cmd.split("|")
            op = parts[0].upper()
            tk_key = parts[1] if len(parts) >= 2 else ""

            if manual_exit_only and op in (
                "CLOSE_POS",
                "CEASE_FIRE",
                "CLOSE_PROFIT",
                "CLOSE_LOSSES",
                "MODIFY_POS_SL",
                "MODIFY_POS_TP",
            ):
                continue
            if (
                float(getattr(intel, "tot_pl", 0.0) or 0.0) < -0.50
                and unit_tag
                in (
                    "POKER_BANK_CHIPS",
                    "POKER_RUNNER_LOCK",
                    "HARVEST_CLOSE",
                    "HARVEST_WING",
                    "GUERRILLA_LOOT_LOCK",
                    "PEAK_OBEDIENCE_HARVEST",
                    "SL_SHIELD_BE",
                )
                and op in ("CLOSE_POS", "MODIFY_POS_SL")
            ):
                continue

            if (
                op in ("CANCEL", "CLOSE_POS")
                and tk_key
                and tk_key in canceled_or_closed_tks
            ):
                continue
            if (
                op in ("MODIFY", "MODIFY_POS_SL")
                and tk_key
                and (tk_key in canceled_or_closed_tks or (op, tk_key) in modified_tks)
            ):
                continue

            is_open_mkt = op in ("MARKET_BUY", "MARKET_SELL")
            is_open_pend = op in ("BUY_LIMIT", "SELL_LIMIT", "BUY_STOP", "SELL_STOP")
            is_flank_stop = unit_tag in ("FLANK_HEDGE", "REARGUARD_SHIELD") and op in (
                "BUY_STOP",
                "SELL_STOP",
            )

            if is_open_mkt and entry_mode == "pending_only":
                continue
            if is_open_pend and entry_mode == "instant_only":
                continue
            if (is_open_mkt or is_open_pend) and extreme_spread:
                continue
            if is_open_mkt and (eff_pos >= max_pos or new_mkt_sent >= 1):
                continue
            if is_open_pend and (
                cur_pends >= max_pend
                or ((not is_flank_stop) and new_pends_sent >= max_new_pends)
            ):
                continue

            approved.append(cmd)
            seen_cmds.add(cmd)
            if op in ("CANCEL", "CLOSE_POS") and tk_key:
                canceled_or_closed_tks.add(tk_key)
            elif op in ("MODIFY", "MODIFY_POS_SL") and tk_key:
                modified_tks.add((op, tk_key))
            if unit_tag not in active_units:
                active_units.append(unit_tag)
            if is_open_mkt:
                eff_pos += 1
                new_mkt_sent += 1
            elif is_open_pend:
                cur_pends += 1
                new_pends_sent += 1

        return approved, active_units
