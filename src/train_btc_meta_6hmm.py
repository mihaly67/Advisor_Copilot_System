#!/usr/bin/env python3
"""
6-HMM Meta-NN bővítés + offline OOS A/B teszt (BTCUSD):
1. A meglévő meta_nn_btc_hmm_ds.npz (5,501 minta, glob_dim=10) kiegészítése az Advisor
   mind a 6 vízszintes HMM bar csatornájával (kl_div/3.0, entropy, surprise, osc -> glob_dim=14).
2. Külön 6-HMM Meta-NN tanítása (models/meta_nn_btcusd_6hmm.pt) a futó élő modell érintése nélkül.
3. Valós OOS A/B összehasonlítás a 12 nov 2-13 BTCUSD epizódon (btc_full_spectrum_eval.npz):
   4-HMM (meta_nn_btcusd_hmm.pt) vs 6-HMM (meta_nn_btcusd_6hmm.pt),
   AS_BAIT fix és Gymnasium PPO (btc_asbait_gym_ppo.zip) vezérléssel egyaránt.
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, "/data/LGBM_copilot/src")

from hmm_anomaly_detector import HMMAnomalyDetector
from meta_nn_controller import HierarchicalMetaNN, MetaNNController
from htf_advisor.smc_engine import SMCEngine
from qwen_meta_controller import SMCFeatureExtractor
from eval_asbait_gym_ab import _load_eps, AsBaitGymEnv, SimBTCBroker, EVAL_NPZ
from stable_baselines3 import PPO

BTC_M1_CACHE = "/data/LGBM_copilot/data/btc_m1_halfyear_cache.parquet"
BTC_4HMM_DS = "/data/LGBM_copilot/data/meta_nn_btc_hmm_ds.npz"
BTC_6HMM_DS = "/data/LGBM_copilot/data/meta_nn_btc_6hmm_ds.npz"
BTC_4HMM_MODEL = "/data/LGBM_copilot/models/meta_nn_btcusd_hmm.pt"
BTC_6HMM_MODEL = "/data/LGBM_copilot/models/meta_nn_btcusd_6hmm.pt"
BTC_PPO_MODEL = "/data/LGBM_copilot/models/btc_asbait_gym_ppo.zip"


def build_6hmm_dataset():
    if os.path.exists(BTC_6HMM_DS):
        d = np.load(BTC_6HMM_DS)
        print(f"[6-HMM DS] Cache betöltve: {BTC_6HMM_DS} ({len(d['X_tf']):,} minta, glob={d['X_glob'].shape})", flush=True)
        return d["X_tf"], d["X_glob"], d["y_dir"], d["y_hold"], d["y_tp"], d["y_risk"], d["weights"]

    d4 = np.load(BTC_4HMM_DS)
    X_tf = d4["X_tf"]
    X_glob_10 = d4["X_glob"]
    y_dir = d4["y_dir"]
    y_hold = d4["y_hold"]
    y_tp = d4["y_tp"]
    y_risk = d4["y_risk"]
    weights = d4["weights"]

    df = pd.read_parquet(BTC_M1_CACHE)
    n = len(df)
    indices = list(range(3000, n - 45, 60))
    assert len(indices) == len(X_tf), f"Index eltérés: {len(indices)} vs {len(X_tf)}"

    detector = HMMAnomalyDetector(instrument="BTCUSD")
    t0 = time.time()
    extra_4 = np.zeros((len(indices), 4), dtype=np.float32)
    df_ohlc = df[["time", "open", "high", "low", "close"]]

    for k, idx in enumerate(indices):
        h_res = detector.detect(df_ohlc.iloc[idx - 120 : idx + 1])
        if h_res and h_res.get("anomaly_level") != "insufficient_data":
            extra_4[k, 0] = float(np.clip(float(h_res.get("kl_stationary", 0.0)), 0.0, 5.0)) / 3.0
            extra_4[k, 1] = float(np.clip(float(h_res.get("entropy_norm", 0.0)), 0.0, 1.0))
            extra_4[k, 2] = float(np.clip(float(h_res.get("bayesian_surprise", 0.0)), 0.0, 1.0))
            extra_4[k, 3] = float(np.clip(float(h_res.get("score_osc", 0.0)), 0.0, 1.0))

    X_glob_14 = np.concatenate([X_glob_10, extra_4], axis=1).astype(np.float32)
    np.savez_compressed(
        BTC_6HMM_DS,
        X_tf=X_tf, X_glob=X_glob_14, y_dir=y_dir, y_hold=y_hold, y_tp=y_tp, y_risk=y_risk, weights=weights,
    )
    print(f"[6-HMM DS] Mentve: {BTC_6HMM_DS} ({len(X_tf):,} minta, glob={X_glob_14.shape}, {time.time()-t0:.1f}s)", flush=True)
    return X_tf, X_glob_14, y_dir, y_hold, y_tp, y_risk, weights


def eval_val_metrics(model_path: str, X_tf_va: np.ndarray, X_glob_va: np.ndarray,
                     y_dir_va: np.ndarray, y_hold_va: np.ndarray, y_tp_va: np.ndarray, y_risk_va: np.ndarray,
                     cls_w: torch.Tensor, device: torch.device):
    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    sd = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    g_dim = int(sd["glob_proj.0.weight"].shape[1])
    model = HierarchicalMetaNN(glob_dim=g_dim).to(device)
    model.load_state_dict(sd)
    model.eval()
    with torch.no_grad():
        b_tf = torch.from_numpy(X_tf_va).to(device)
        b_g = torch.from_numpy(X_glob_va[:, :g_dim]).to(device)
        b_d = torch.from_numpy(y_dir_va).to(device)
        b_h = torch.from_numpy(y_hold_va).to(device)
        b_tp = torch.from_numpy(y_tp_va).to(device)
        b_r = torch.from_numpy(y_risk_va).to(device)
        d_log, h_log, p_tp, p_r = model(b_tf, b_g)
        loss = F.cross_entropy(d_log, b_d, weight=cls_w) + 0.6 * F.binary_cross_entropy_with_logits(h_log.squeeze(-1), b_h) \
             + 0.3 * F.smooth_l1_loss(p_tp.squeeze(-1), b_tp) + 0.3 * F.smooth_l1_loss(p_r.squeeze(-1), b_r)
        acc = float((torch.argmax(d_log, dim=-1) == b_d).float().mean().item())
        hold_acc = float(((torch.sigmoid(h_log.squeeze(-1)) >= 0.5).float() == b_h).float().mean().item())
    return float(loss.item()), acc, hold_acc


def train_6hmm_model(X_tf, X_glob_14, y_dir, y_hold, y_tp, y_risk, weights):
    torch.manual_seed(42)
    np.random.seed(42)
    n = len(X_tf)
    split = int(n * 0.85)
    uniq, cnts = np.unique(y_dir, return_counts=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    cls_w = torch.ones(4, dtype=torch.float32, device=device)
    for c_i, c_n in zip(uniq, cnts):
        cls_w[int(c_i)] = float(n) / (len(uniq) * float(c_n))
    cls_w = torch.clamp(cls_w, 0.5, 4.0)

    model = HierarchicalMetaNN(glob_dim=14).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35)

    tr_loader = DataLoader(TensorDataset(
        torch.from_numpy(X_tf[:split]), torch.from_numpy(X_glob_14[:split]),
        torch.from_numpy(y_dir[:split]), torch.from_numpy(y_hold[:split]),
        torch.from_numpy(y_tp[:split]), torch.from_numpy(y_risk[:split]),
        torch.from_numpy(weights[:split]),
    ), batch_size=256, shuffle=True)
    va_loader = DataLoader(TensorDataset(
        torch.from_numpy(X_tf[split:]), torch.from_numpy(X_glob_14[split:]),
        torch.from_numpy(y_dir[split:]), torch.from_numpy(y_hold[split:]),
        torch.from_numpy(y_tp[split:]), torch.from_numpy(y_risk[split:]),
    ), batch_size=512, shuffle=False)

    best_val = 1e9
    for ep in range(1, 36):
        model.train()
        for b_tf, b_g, b_d, b_h, b_tp, b_r, b_w in tr_loader:
            b_tf, b_g = b_tf.to(device), b_g.to(device)
            b_d, b_h, b_tp, b_r, b_w = b_d.to(device), b_h.to(device), b_tp.to(device), b_r.to(device), b_w.to(device)
            d_log, h_log, p_tp, p_r = model(b_tf, b_g)
            loss = (F.cross_entropy(d_log, b_d, weight=cls_w, reduction="none") * b_w).mean() \
                 + 0.6 * F.binary_cross_entropy_with_logits(h_log.squeeze(-1), b_h) \
                 + 0.3 * F.smooth_l1_loss(p_tp.squeeze(-1), b_tp) \
                 + 0.3 * F.smooth_l1_loss(p_r.squeeze(-1), b_r)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        va_loss, va_n = 0.0, 0
        with torch.no_grad():
            for b_tf, b_g, b_d, b_h, b_tp, b_r in va_loader:
                b_tf, b_g = b_tf.to(device), b_g.to(device)
                b_d, b_h, b_tp, b_r = b_d.to(device), b_h.to(device), b_tp.to(device), b_r.to(device)
                d_log, h_log, p_tp, p_r = model(b_tf, b_g)
                l = F.cross_entropy(d_log, b_d, weight=cls_w) + 0.6 * F.binary_cross_entropy_with_logits(h_log.squeeze(-1), b_h) \
                    + 0.3 * F.smooth_l1_loss(p_tp.squeeze(-1), b_tp) + 0.3 * F.smooth_l1_loss(p_r.squeeze(-1), b_r)
                va_loss += float(l.item()) * len(b_tf); va_n += len(b_tf)
        va_loss /= max(1, va_n)
        if va_loss < best_val:
            best_val = va_loss
            torch.save({"model_state": model.state_dict(), "val_loss": va_loss, "glob_dim": 14}, BTC_6HMM_MODEL)

    l4, a4, ha4 = eval_val_metrics(BTC_4HMM_MODEL, X_tf[split:], X_glob_14[split:], y_dir[split:], y_hold[split:], y_tp[split:], y_risk[split:], cls_w, device)
    l6, a6, ha6 = eval_val_metrics(BTC_6HMM_MODEL, X_tf[split:], X_glob_14[split:], y_dir[split:], y_hold[split:], y_tp[split:], y_risk[split:], cls_w, device)
    print(f"[Val] 4-HMM: loss={l4:.4f} dir_acc={a4*100:.2f}% hold_acc={ha4*100:.2f}%", flush=True)
    print(f"[Val] 6-HMM: loss={l6:.4f} dir_acc={a6*100:.2f}% hold_acc={ha6*100:.2f}%", flush=True)


def build_eval_episodes_for_model(base_eps, m1_df: pd.DataFrame, meta_ctrl: MetaNNController, detector: HMMAnomalyDetector):
    m1_times = m1_df["time"].to_numpy(dtype=np.int64)
    m1_highs = m1_df["high"].to_numpy(dtype=np.float64)
    m1_lows = m1_df["low"].to_numpy(dtype=np.float64)
    m1_closes = m1_df["close"].to_numpy(dtype=np.float64)
    ext = SMCFeatureExtractor(cache_ttl_m5=300.0, cache_ttl_htf=3600.0)
    tf_lb = {"1min": 60, "2min": 120, "3min": 180, "5min": 360, "15min": 720, "1h": 2880}

    out_eps = []
    for ep in base_eps:
        t_s = ep["t"]
        b_s = ep["bid"]
        a_s = ep["ask"]
        feats = ep["feats"].copy()
        n_steps = len(t_s)
        rng = float(np.max(b_s) - np.min(b_s))
        atr_ref = max(rng * 0.45, 40.0)
        last_meta_t = -1.0
        cached_meta = np.zeros(9, dtype=np.float32)

        for k in range(n_steps):
            tk = float(t_s[k])
            if last_meta_t < 0 or (tk - last_meta_t) >= 60.0:
                last_meta_t = tk
                m_idx = int(np.searchsorted(m1_times, int(tk), side="right")) - 1
                m_idx = max(3000, min(len(m1_df) - 1, m_idx))
                df_sub = m1_df.iloc[m_idx - 2880 : m_idx + 1][["time", "open", "high", "low", "close"]]
                mid = 0.5 * (float(b_s[k]) + float(a_s[k]))
                tr14 = np.maximum(
                    m1_highs[m_idx - 14 : m_idx] - m1_lows[m_idx - 14 : m_idx],
                    np.maximum(
                        np.abs(m1_highs[m_idx - 14 : m_idx] - m1_closes[m_idx - 15 : m_idx - 1]),
                        np.abs(m1_lows[m_idx - 14 : m_idx] - m1_closes[m_idx - 15 : m_idx - 1]),
                    ),
                )
                atr_m15 = max(float(np.mean(tr14)) * 3.5, atr_ref, 25.0)
                mtf_block = {}
                for label, tf in (("M1", "1min"), ("M2", "2min"), ("M3", "3min"), ("M5", "5min"), ("M15", "15min"), ("H1", "1h")):
                    mtf_block[label] = ext._extract_tf_summary(
                        SMCEngine, df_sub, tf, mid, atr_m15, tk,
                        lookback_override=tf_lb[tf], cache_prefix="btc",
                    )
                hmm_dict = {"anom": 0.0, "uncert": 0.0, "trans_p": 0.0, "ll": 0.0,
                            "kl_div": 0.0, "entropy": 0.0, "surprise": 0.0, "osc": 0.0}
                h_res = detector.detect(df_sub.iloc[-121:])
                if h_res and h_res.get("anomaly_level") != "insufficient_data":
                    hmm_dict = {
                        "anom": float(np.clip(float(h_res.get("anomaly_score", 0.0)), 0.0, 1.0)),
                        "uncert": float(np.clip(1.0 - float(h_res.get("state_confidence", 1.0)), 0.0, 1.0)),
                        "trans_p": float(np.clip(float(h_res.get("transition_prob", 0.0)), 0.0, 1.0)),
                        "ll": float(np.clip(float(h_res.get("log_likelihood", 0.0)), -150.0, 150.0)) / 50.0,
                        "kl_div": float(np.clip(float(h_res.get("kl_stationary", 0.0)), 0.0, 5.0)),
                        "entropy": float(np.clip(float(h_res.get("entropy_norm", 0.0)), 0.0, 1.0)),
                        "surprise": float(np.clip(float(h_res.get("bayesian_surprise", 0.0)), 0.0, 1.0)),
                        "osc": float(np.clip(float(h_res.get("score_osc", 0.0)), 0.0, 1.0)),
                    }
                sjson = {
                    "sym": "BTCUSD", "atr": atr_m15,
                    "spread_atr": (float(a_s[k]) - float(b_s[k])) / atr_m15,
                    "vel_z": float(feats[k, 5]) * 2.0,
                    "mtf_str": 0.0, "mtf": mtf_block,
                    "pos": {"n": 0, "net": 0, "pnl_atr": 0.0}, "hmm": hmm_dict,
                }
                dec = meta_ctrl.infer_sync(sjson)
                d_str = dec.get("dir", "HOLD")
                cached_meta = np.array([
                    1.0 if d_str == "BUY" else (-1.0 if d_str == "SELL" else 0.0),
                    1.0 if dec.get("run", True) else 0.0,
                    1.0 if dec.get("hold_trend", False) else 0.0,
                    float(dec.get("tp_mult", 1.0)) / 3.0,
                    float(dec.get("risk_w", 1.0)),
                    hmm_dict["anom"], hmm_dict["uncert"], hmm_dict["trans_p"], hmm_dict["ll"],
                ], dtype=np.float32)

            feats[k, 0:9] = cached_meta

        out_eps.append({"t": t_s, "bid": b_s, "ask": a_s, "feats": feats, "regime": ep["regime"]})
    return out_eps


def eval_episodes(eps, ppo_model=None):
    env = AsBaitGymEnv(eps)
    tot_pnl, max_dd, tot_trades, wins = 0.0, 0.0, 0, 0
    by_reg = {}
    for idx, ep in enumerate(eps):
        env.ep_idx = idx
        env.k = 0
        env.broker = SimBTCBroker()
        env.bait = type(env.bait)(symbol="BTCUSD", lot_size=0.01)
        env.last_eq = 0.0
        obs = env._obs()
        done = False
        while not done:
            if ppo_model is not None:
                act, _ = ppo_model.predict(obs, deterministic=True)
                act = int(act)
            else:
                act = 2  # STANDARD AS_BAIT
            obs, _, done, _, info = env.step(act)
        pnl = float(info["eq"])
        dd = float(info["dd"])
        tot_pnl += pnl
        max_dd = max(max_dd, dd)
        tot_trades += env.broker.trades
        if pnl > 0:
            wins += 1
        reg = ep["regime"]
        by_reg.setdefault(reg, [0.0, 0.0, 0])
        by_reg[reg][0] += pnl
        by_reg[reg][1] = max(by_reg[reg][1], dd)
        by_reg[reg][2] += env.broker.trades
    return tot_pnl, max_dd, tot_trades, wins, by_reg


def main():
    X_tf, X_glob_14, y_dir, y_hold, y_tp, y_risk, weights = build_6hmm_dataset()
    train_6hmm_model(X_tf, X_glob_14, y_dir, y_hold, y_tp, y_risk, weights)

    base_eps = _load_eps(EVAL_NPZ)
    m1_df = pd.read_parquet(BTC_M1_CACHE)
    det = HMMAnomalyDetector(instrument="BTCUSD")
    ppo = PPO.load(BTC_PPO_MODEL, device="cpu") if os.path.exists(BTC_PPO_MODEL) else None

    for tag, mpath in (("4-HMM", BTC_4HMM_MODEL), ("6-HMM", BTC_6HMM_MODEL)):
        ctrl = MetaNNController(model_path=mpath)
        eps = build_eval_episodes_for_model(base_eps, m1_df, ctrl, det)
        for p_name, pm in (("AS_BAIT(STD)", None), ("PPO_GYM", ppo)):
            pnl, mdd, tr, w, reg = eval_episodes(eps, pm)
            reg_str = " | ".join(f"{k}:{v[0]:+.2f}$(DD={v[1]:.2f}$)" for k, v in reg.items())
            print(f"[OOS {tag} + {p_name}] PnL={pnl:+.2f}$ | MaxDD={mdd:.2f}$ | Trades={tr} | Wins={w}/{len(eps)} | {reg_str}", flush=True)


if __name__ == "__main__":
    main()
