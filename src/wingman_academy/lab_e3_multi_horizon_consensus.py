#!/usr/bin/env python3
"""
lab_e3_multi_horizon_consensus.py — LAB-E3: Exact Radar Panel Multi-Horizon Consensus (+1..+5m)
vs Single +1m Head on 167M Real IC Markets 1s Ticks (Strictly Leak-Free).

Compares on CAL (Apr-Jul) -> 3d embargo -> blind AUG-OCT, SLIP+$1, NOV 870MB, DEC LIVE_L2:
  1. SINGLE_1M                  : current cs=1.15 on +1m head only
  2. RADAR_MH_2OF4_CS100        : >=2 of 4 (+1,+2,+3,+5m) agree with 0 opposing, cs=1.00
  3. RADAR_MH_2OF4_CS115        : >=2 of 4 (+1,+2,+3,+5m) agree with 0 opposing, cs=1.15
  4. RADAR_MH_ANY1M_OR_2OF4_CS115: SINGLE_1M(1.15) OR RADAR_MH_2OF4_CS115
"""
from __future__ import annotations

import json
import pickle
import sys
import time
import warnings
from datetime import datetime, timezone

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch

SRC_DIR = "/data/LGBM_copilot/src"
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v8_rl.alpha_lab.stage1_timeframe_physics import compute_atr14
from btc_v8_rl.hmm_v2 import CausalForwardHMMv2
from btc_v9_guerrilla.features import resample_1s_to_5m_bars
from wingman_academy import BAR_SEC, CACHE_APR_OCT_NPZ, CACHE_NOV_EXAM_NPZ, HORIZONS_ALL, LOT_SIZE, MODELS_DIR
from wingman_academy.academy_final_exam_ticks import load_1s_npz, load_dec_live_l2_as_1s, normalize_spread_to_today
from wingman_academy.data_5m_1m import build_price_features_causal, filter_hmm_7col
from wingman_academy.lab_e_adaptive_chop_runner_exit import _summ, sim_adaptive_exit_1s
from wingman_academy.smc_short_horizon import add_v2_interaction_features, build_causal_smc_features
from wingman_academy.tcn_multi_horizon import SEQ_LEN, build_extra_v3_features, build_tcn_model

SMC_HKS = ("+1m", "+2m", "+3m", "+5m")


def score_full_mh(df_5m: pd.DataFrame, tcn_pack, smc_pack, q_run: float, device: torch.device):
    n = len(df_5m)
    close_ts = df_5m["ts"].to_numpy(dtype=np.int64) + BAR_SEC - 1
    atr = compute_atr14(df_5m["high"].to_numpy(), df_5m["low"].to_numpy(), df_5m["close"].to_numpy())
    fp = build_price_features_causal(df_5m)
    hmm = CausalForwardHMMv2.from_payload(tcn_pack["hmm_payload"])
    hm = filter_hmm_7col(hmm, fp)
    pcols = tcn_pack["price_cols"]
    if len(pcols) > 27:
        ex = build_extra_v3_features(df_5m, fp)
        Xp = np.column_stack([pd.concat([fp, ex], axis=1)[pcols].to_numpy(dtype=np.float64), hm[:, :4]])
    else:
        Xp = np.column_stack([fp[pcols].to_numpy(dtype=np.float64), hm[:, :4]])
    X_sc = np.clip(tcn_pack["scaler"].transform(np.nan_to_num(Xp, nan=0.0, posinf=10.0, neginf=-10.0)), -5.0, 5.0).astype(np.float32)

    model = build_tcn_model(tcn_pack.get("variant", "v3"), X_sc.shape[1], len(HORIZONS_ALL), 2).to(device)
    model.load_state_dict(tcn_pack["state_dict"])
    model.eval()
    valid_idx = np.arange(60, n, dtype=np.int64)
    offsets = torch.arange(SEQ_LEN - 1, -1, -1, device=device, dtype=torch.long)
    X_gpu = torch.from_numpy(X_sc).to(device)
    tcn_p = np.full((n, len(HORIZONS_ALL)), 0.5, dtype=np.float32)
    mfe5 = np.zeros(n, dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(valid_idx), 2048):
            bi = torch.from_numpy(valid_idx[s : s + 2048]).to(device)
            bx = X_gpu[bi[:, None] - offsets[None, :]].transpose(1, 2).contiguous()
            dl, mp = model(bx)
            tcn_p[valid_idx[s : s + 2048]] = torch.sigmoid(dl).cpu().numpy()
            mfe5[valid_idx[s : s + 2048]] = np.expm1(np.clip(mp[:, 0].cpu().numpy(), 0.0, 4.0))

    sf, _, _ = build_causal_smc_features(df_5m)
    if smc_pack.get("variant") in ("v2", "v3"):
        sf = pd.concat([sf, add_v2_interaction_features(sf)], axis=1)
    Xs = np.nan_to_num(sf[smc_pack["cols"]].to_numpy(dtype=np.float64), nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)
    smc_p = np.column_stack([smc_pack["lgb"][hk].predict_proba(Xs)[:, 1].astype(np.float32) for hk in SMC_HKS])

    return {
        "close_ts": close_ts,
        "atr": atr.astype(np.float64),
        "er_20": fp["er_20"].to_numpy(dtype=np.float32),
        "mfe5": mfe5,
        "is_shock": hm[:, 0].astype(np.float32) > float(tcn_pack["hmm_p90"]),
        "tcn_p4": tcn_p[:, :4],   # (+1,+2,+3,+5m)
        "tcn_p5": tcn_p[:, 3],
        "tcn_p10": tcn_p[:, 5],
        "smc_p4": smc_p,          # (+1,+2,+3,+5m)
        "thr_t4": np.array(tcn_pack["val_confs_20"][:4], dtype=np.float64),
        "thr_s4": np.array([smc_pack["thr20_lgb"][hk] for hk in SMC_HKS], dtype=np.float64),
        "q_run": float(q_run),
    }


def make_ev(sc, mode: str, t_lo: int = 0, t_hi: int = 2_000_000_000):
    cts = sc["close_ts"]
    m_t = (cts >= t_lo) & (cts < t_hi)

    def _s1(cs: float) -> np.ndarray:
        pt = sc["tcn_p4"][:, 0]
        ps = sc["smc_p4"][:, 0]
        tt = float(sc["thr_t4"][0]) * cs
        ts = float(sc["thr_s4"][0]) * cs
        td = np.where(pt >= 0.5 + tt, 1, np.where(pt <= 0.5 - tt, -1, 0)).astype(np.int8)
        sd = np.where(ps >= 0.5 + ts, 1, np.where(ps <= 0.5 - ts, -1, 0)).astype(np.int8)
        return np.where((td != 0) & (td == sd), td, 0).astype(np.int8)

    def _mh(cs: float) -> np.ndarray:
        tt = sc["thr_t4"][None, :] * cs
        ts = sc["thr_s4"][None, :] * cs
        t_up = (sc["tcn_p4"] >= 0.5 + tt).sum(axis=1)
        t_dn = (sc["tcn_p4"] <= 0.5 - tt).sum(axis=1)
        s_up = (sc["smc_p4"] >= 0.5 + ts).sum(axis=1)
        s_dn = (sc["smc_p4"] <= 0.5 - ts).sum(axis=1)
        buy = (t_up >= 2) & (t_dn == 0) & (s_up >= 2) & (s_dn == 0)
        sel = (t_dn >= 2) & (t_up == 0) & (s_dn >= 2) & (s_up == 0)
        return np.where(buy, 1, np.where(sel, -1, 0)).astype(np.int8)

    if mode == "SINGLE_1M":
        side = _s1(1.15)
    elif mode == "RADAR_MH_2OF4_CS100":
        side = _mh(1.00)
    elif mode == "RADAR_MH_2OF4_CS115":
        side = _mh(1.15)
    else:
        a = _s1(1.15)
        b = _mh(1.15)
        side = np.where(a != 0, a, b).astype(np.int8)

    side[:60] = 0
    side = np.where(sc["is_shock"], 0, side).astype(np.int8)
    curve_ok = np.where(
        side == 1,
        (sc["tcn_p5"] > 0.50) & (sc["tcn_p10"] > 0.50),
        np.where(side == -1, (sc["tcn_p5"] < 0.50) & (sc["tcn_p10"] < 0.50), False),
    )
    is_mom = ((sc["er_20"] >= 0.28) & (sc["mfe5"] >= sc["q_run"]) & (~sc["is_shock"]) & curve_ok).astype(np.int8)
    sel = m_t & (side != 0)
    return cts[sel], side[sel], sc["atr"][sel], is_mom[sel]


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    apr_1s, _ = load_1s_npz(CACHE_APR_OCT_NPZ)
    nov_1s, _ = load_1s_npz(CACHE_NOV_EXAM_NPZ)
    dec_1s = load_dec_live_l2_as_1s()
    apr_spd5 = normalize_spread_to_today(apr_1s, 5.0)
    nov_spd5 = normalize_spread_to_today(nov_1s, 5.0)
    wc = json.loads((MODELS_DIR / "academy03_winner_config.json").read_text())
    q_run = float(wc.get("q_mfe_run", 0.77))
    tcn26 = torch.load(MODELS_DIR / "academy01_tcn_pre2026.pt", map_location="cpu", weights_only=False)
    tcnN = torch.load(MODELS_DIR / "academy01_tcn_pre_nov2026.pt", map_location="cpu", weights_only=False)
    smc26 = pickle.load(open(MODELS_DIR / "academy02_smc_pre2026.pkl", "rb"))
    smcN = pickle.load(open(MODELS_DIR / "academy02_smc_pre_nov2026.pkl", "rb"))

    b5_apr = resample_1s_to_5m_bars(apr_1s["ts"].astype(np.float64), 0.5 * (apr_1s["bid_last"] + apr_1s["ask_last"]), bar_sec=BAR_SEC, drop_incomplete_last=True)
    b5_nov = resample_1s_to_5m_bars(nov_1s["ts"].astype(np.float64), 0.5 * (nov_1s["bid_last"] + nov_1s["ask_last"]), bar_sec=BAR_SEC, drop_incomplete_last=True)
    b5_dec = resample_1s_to_5m_bars(dec_1s["ts"].astype(np.float64), 0.5 * (dec_1s["bid_last"] + dec_1s["ask_last"]), bar_sec=BAR_SEC, drop_incomplete_last=True)
    sc_apr = score_full_mh(b5_apr, tcn26, smc26, q_run, device)
    sc_nov = score_full_mh(b5_nov, tcnN, smcN, q_run, device)
    sc_dec = score_full_mh(b5_dec, tcnN, smcN, q_run, device)

    cal_end = int(pd.Timestamp("2026-08-01T00:00:00Z").timestamp())
    oos_start = int(pd.Timestamp("2026-08-04T00:00:00Z").timestamp())
    nov_days = float((nov_1s["ts"][-1] - nov_1s["ts"][0]) / 86400.0)
    dec_days = float((dec_1s["ts"][-1] - dec_1s["ts"][0]) / 86400.0)

    def _run(s1, ev, days, slip=0.0):
        cts, sd, at, im = ev
        idx = np.searchsorted(s1["ts"], cts, side="right")
        r = sim_adaptive_exit_1s(
            s1["ts"], s1["bid_last"], s1["ask_last"], s1["bid_min"], s1["bid_max"], s1["ask_min"], s1["ask_max"],
            cts, idx, sd, at, im, 0.25, 0, 180.0, 120, 70.0, LOT_SIZE, slip, 12.0, 60,
        )
        return _summ(*r[:5], days)

    print("=== LAB-E3: MULTI-HORIZON RADAR CONSENSUS (+1..+5m) vs SINGLE +1m (pb=0.25xATR, BASE_120_NOLOCK) ===", flush=True)
    rows = []
    for mode in ("SINGLE_1M", "RADAR_MH_2OF4_CS100", "RADAR_MH_2OF4_CS115", "RADAR_MH_ANY1M_OR_2OF4_CS115"):
        sc_ = _run(apr_spd5, make_ev(sc_apr, mode, 0, cal_end), 122.0, 0.0)
        so = _run(apr_spd5, make_ev(sc_apr, mode, oos_start, 2_000_000_000), 87.0, 0.0)
        ss = _run(apr_spd5, make_ev(sc_apr, mode, oos_start, 2_000_000_000), 87.0, 1.0)
        sn = _run(nov_spd5, make_ev(sc_nov, mode, 0, 2_000_000_000), nov_days, 0.0)
        sd = _run(dec_1s, make_ev(sc_dec, mode, 0, 2_000_000_000), dec_days, 0.0)
        rows.append({"mode": mode, "cal": sc_, "oos_aug_oct": so, "slip1": ss, "nov": sn, "dec": sd})
        print(
            f"  {mode:28s} | CAL={sc_['pf']:.3f}(${sc_['net']:+6.2f},{sc_['tpd']}/d) | "
            f"AUG-OCT={so['pf']:.3f}(${so['net']:+6.2f},{so['tpd']}/d) | SLIP1={ss['pf']:.3f}(${ss['net']:+5.2f}) | "
            f"NOV={sn['pf']:.3f}(${sn['net']:+5.2f}) | DEC={sd['pf']:.3f}(${sd['net']:+5.2f})",
            flush=True,
        )

    base = rows[0]
    best_cal = max(rows, key=lambda x: x["cal"]["score"])
    promote = (
        best_cal["oos_aug_oct"]["net"] > 0
        and best_cal["nov"]["net"] > 0
        and best_cal["dec"]["net"] > 0
        and best_cal["oos_aug_oct"]["net"] >= base["oos_aug_oct"]["net"]
    )
    print(f"\n[CAL WINNER] {best_cal['mode']} | PROMOTE={promote}", flush=True)
    with open(MODELS_DIR / "lab_e3_multi_horizon_report.json", "w", encoding="utf-8") as f:
        json.dump({"generated_utc": datetime.now(timezone.utc).isoformat(), "rows": rows, "cal_winner": best_cal, "promote": promote, "elapsed_sec": round(time.time() - t0, 2)}, f, indent=2)


if __name__ == "__main__":
    main()
