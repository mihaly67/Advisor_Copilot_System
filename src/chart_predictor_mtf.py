#!/usr/bin/env python3
"""
chart_predictor_mtf.py
======================
5-idősíkos (1m, 2m, 3m, 5m, 10m) Csartelemző Skalp Prediktor (LightGBM + GPU NN Ensemble)
a Scalper Advisor Panel 3. oszlopához és a TRA-TCN-nel való korreláció/szinergia vizsgálathoz.
"""

import os
import json
import time
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
import torch.nn.functional as F

from chart_predictor_features import FEATURE_COLS, extract_chart_features
from train_chart_predictor import ChartPredictorNet, CausalChartSeqNet, apply_temperature, OUT_DIR


TF_LIST = ["1m", "2m", "3m", "5m", "10m"]
TF_RULES = {
    "1m": None,
    "2m": "2min",
    "3m": "3min",
    "5m": "5min",
    "10m": "10min",
}
TF_WEIGHTS = {"1m": 0.12, "2m": 0.16, "3m": 0.22, "5m": 0.28, "10m": 0.22}


def _norm_sym(symbol: str) -> str:
    s = (symbol or "BTCUSD").upper().strip().replace("-Z", "").replace(".Z", "")
    if "BTC" in s or "ETH" in s or "SOL" in s:
        return "BTCUSD"
    if "XAU" in s or "GOLD" in s or "XAG" in s or "SILVER" in s:
        return "XAUUSD"
    if any(k in s for k in ("US500", "SP500", "SPX", "NAS100", "USTEC", "NDX", "US30", "DJ30", "DE40", "GER40", "DAX", "UK100")):
        return "US500"
    if any(k in s for k in ("EUR", "GBP", "USDJPY", "AUD", "NZD", "CAD", "CHF", "JPY")):
        return "EURUSD"
    return "EURUSD"


class MultiTimeframeChartPredictor:
    """5-idősíkos Csartelemző Prediktor (LightGBM + GPU NN) konfluencia motorral."""

    def __init__(self, symbol: str = "BTCUSD", model_dir: str = OUT_DIR, conf_thresh: float = 0.42):
        self.symbol = _norm_sym(symbol)
        self.model_dir = model_dir
        self.conf_thresh = conf_thresh
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.models: Dict[str, Dict[str, Any]] = {}
        self.loaded_count = 0
        self._load_all()

    def set_symbol(self, symbol: str):
        ns = _norm_sym(symbol)
        if ns != self.symbol:
            self.symbol = ns
            self._load_all()

    def _load_all(self):
        self.models = {}
        loaded = 0
        for tf in TF_LIST:
            lgb_p = os.path.join(self.model_dir, f"lgbm_{self.symbol}_{tf}.txt")
            nn_p = os.path.join(self.model_dir, f"nn_{self.symbol}_{tf}.pt")
            meta_p = os.path.join(self.model_dir, f"ensemble_{self.symbol}_{tf}_meta.json")
            if not (os.path.exists(lgb_p) and os.path.exists(nn_p) and os.path.exists(meta_p)):
                continue
            try:
                with open(meta_p, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                booster = lgb.Booster(model_file=lgb_p)
                ckpt = torch.load(nn_p, map_location=self.device, weights_only=False)
                feat_cols = meta.get("selected_features") or ckpt.get("feature_cols") or FEATURE_COLS
                model_arch = ckpt.get("model_arch", meta.get("model_arch", "mlp"))
                seq_len = int(ckpt.get("seq_len", meta.get("seq_len", 32)))
                if model_arch == "seq_conv_attn":
                    hidden_dim = int(ckpt.get("hidden_dim", 96))
                    net = CausalChartSeqNet(in_dim=len(feat_cols), hidden_dim=hidden_dim, n_classes=3).to(self.device)
                else:
                    net = ChartPredictorNet(in_dim=len(feat_cols), hidden_dim=128, n_classes=3).to(self.device)
                net.load_state_dict(ckpt["state_dict"])
                net.eval()

                bt = meta.get("oos_conf45", {})
                self.models[tf] = {
                    "booster": booster,
                    "net": net,
                    "model_arch": model_arch,
                    "seq_len": seq_len,
                    "feat_cols": feat_cols,
                    "mean": np.array(ckpt["scaler_mean"], dtype=np.float32),
                    "scale": np.maximum(np.array(ckpt["scaler_scale"], dtype=np.float32), 1e-8),
                    "temp_lgbm": float(meta.get("temp_lgbm", 1.0)),
                    "temp_nn": float(meta.get("temp_nn", 1.0)),
                    "w_lgbm": float(meta.get("w_lgbm", 0.5)),
                    "w_nn": float(meta.get("w_nn", 0.5)),
                    "oos_pf": float(bt.get("profit_factor", 1.0)),
                    "oos_wr": float(bt.get("win_rate", 50.0)),
                }
                loaded += 1
            except Exception as e:
                print(f"[ChartPredictorMTF] ⚠️ Betöltési hiba ({self.symbol} {tf}): {e}")
        self.loaded_count = loaded

    @staticmethod
    def _resample_m1(df_m1: pd.DataFrame, rule: Optional[str]) -> pd.DataFrame:
        d = df_m1.copy()
        cols = {c.lower(): c for c in d.columns}
        ren = {}
        for k in ("open", "high", "low", "close"):
            if k in cols:
                ren[cols[k]] = k.capitalize()
        d = d.rename(columns=ren)
        if rule is None:
            return d[["Open", "High", "Low", "Close"]].reset_index(drop=True)

        if not isinstance(d.index, pd.DatetimeIndex):
            ts_col = cols.get("timestamp") or cols.get("time") or cols.get("datetime")
            if ts_col and ts_col in d.columns:
                d.index = pd.to_datetime(d[ts_col])
            else:
                d.index = pd.date_range("2026-01-01", periods=len(d), freq="1min")

        res = (
            d[["Open", "High", "Low", "Close"]]
            .resample(rule)
            .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
            .dropna()
            .reset_index(drop=True)
        )
        return res

    def _default_tf(self, tf: str) -> Dict[str, Any]:
        return {
            "signal": "HOLD",
            "conf": 0,
            "p_long": 0.33,
            "p_short": 0.33,
            "p_neutral": 0.34,
            "threshold": self.conf_thresh,
            "oos_pf": 1.0,
            "oos_wr": 50.0,
            "tags": "N/A",
        }

    def evaluate(self, df_m1: pd.DataFrame) -> Dict[str, Any]:
        t0 = time.perf_counter()
        results: Dict[str, Dict[str, Any]] = {}
        bull_votes = 0
        bear_votes = 0
        hold_votes = 0
        w_long = 0.0
        w_short = 0.0
        last_tags = "SMC"

        for tf in TF_LIST:
            m = self.models.get(tf)
            if m is None or df_m1 is None or len(df_m1) < 40:
                results[tf] = self._default_tf(tf)
                hold_votes += 1
                continue

            try:
                df_tf = self._resample_m1(df_m1, TF_RULES[tf])
                if len(df_tf) < 30:
                    results[tf] = self._default_tf(tf)
                    hold_votes += 1
                    continue

                df_feat = extract_chart_features(df_tf.tail(250).reset_index(drop=True))
                row = df_feat.iloc[-1]
                feat_cols = m.get("feat_cols", FEATURE_COLS)
                x = df_feat[feat_cols].iloc[-1:].values.astype(np.float32)

                p_lgb_raw = m["booster"].predict(x)
                p_lgb = apply_temperature(p_lgb_raw, m.get("temp_lgbm", 1.0))[0]

                if m.get("model_arch") == "seq_conv_attn":
                    slen = int(m.get("seq_len", 32))
                    x_mat = df_feat[feat_cols].tail(slen).values.astype(np.float32)
                    if len(x_mat) < slen:
                        pad = np.repeat(x_mat[:1], slen - len(x_mat), axis=0)
                        x_mat = np.vstack([pad, x_mat])
                    x_s = ((x_mat - m["mean"]) / m["scale"])[None, :, :]  # (1, slen, F)
                else:
                    x_s = (x - m["mean"]) / m["scale"]

                with torch.no_grad():
                    xt = torch.from_numpy(x_s).to(self.device)
                    p_nn_raw = F.softmax(m["net"](xt), dim=-1).cpu().numpy()
                p_nn = apply_temperature(p_nn_raw, m.get("temp_nn", 1.0))[0]

                p_ens = m["w_lgbm"] * p_lgb + m["w_nn"] * p_nn
                p_neu, p_long, p_short = float(p_ens[0]), float(p_ens[1]), float(p_ens[2])

                sig = "HOLD"
                conf = int(p_neu * 100)
                if p_long >= self.conf_thresh and p_long > p_short:
                    sig = "LONG"
                    conf = int(p_long * 100)
                    bull_votes += 1
                elif p_short >= self.conf_thresh and p_short > p_long:
                    sig = "SHORT"
                    conf = int(p_short * 100)
                    bear_votes += 1
                else:
                    hold_votes += 1

                w = TF_WEIGHTS.get(tf, 0.2)
                w_long += w * p_long
                w_short += w * p_short

                tags = []
                if row["ssl_sweep_20"] > 0.5 or row["ssl_sweep_decay"] > 0.4:
                    tags.append("SSL")
                if row["bsl_sweep_20"] > 0.5 or row["bsl_sweep_decay"] > 0.4:
                    tags.append("BSL")
                if row["in_bull_ob"] > 0.5:
                    tags.append("BullOB")
                if row["in_bear_ob"] > 0.5:
                    tags.append("BearOB")
                if row["in_bull_fvg"] > 0.5 or row["in_bear_fvg"] > 0.5:
                    tags.append("FVG")
                if row["in_ote_bull_60"] > 0.5 or row["in_ote_bear_60"] > 0.5:
                    tags.append("OTE")
                tag_str = "+".join(tags) if tags else ("Bull" if row["smc_struct_bias"] > 0 else "Bear")
                if tf == "3m":
                    last_tags = tag_str

                results[tf] = {
                    "signal": sig,
                    "conf": conf,
                    "p_long": round(p_long, 3),
                    "p_short": round(p_short, 3),
                    "p_neutral": round(p_neu, 3),
                    "threshold": self.conf_thresh,
                    "oos_pf": round(m["oos_pf"], 2),
                    "oos_wr": round(m["oos_wr"], 1),
                    "tags": tag_str,
                }
            except Exception as e:
                print(f"[ChartPredictorMTF] ⚠️ Kiértékelési hiba ({tf}): {e}")
                results[tf] = self._default_tf(tf)
                hold_votes += 1

        if bull_votes >= 3 and bull_votes > bear_votes:
            conf_dir = "LONG"
            conf_score = int(min(100, max(50, w_long * 140)))
            badge = "🟢 ERŐS LONG" if bull_votes >= 4 else "🟢 VÉTELI KONFLUENCIA"
        elif bear_votes >= 3 and bear_votes > bull_votes:
            conf_dir = "SHORT"
            conf_score = int(min(100, max(50, w_short * 140)))
            badge = "🔴 ERŐS SHORT" if bear_votes >= 4 else "🔴 ELADÁSI KONFLUENCIA"
        elif bull_votes > bear_votes and w_long > w_short + 0.04:
            conf_dir = "WEAK_LONG"
            conf_score = int(min(100, w_long * 120))
            badge = "🟡 ENYHE LONG"
        elif bear_votes > bull_votes and w_short > w_long + 0.04:
            conf_dir = "WEAK_SHORT"
            conf_score = int(min(100, w_short * 120))
            badge = "🟡 ENYHE SHORT"
        else:
            conf_dir = "HOLD"
            conf_score = int(max(w_long, w_short) * 100)
            badge = "⚪ SEMLEGES / ZAJ"

        return {
            "symbol": self.symbol,
            "loaded_count": self.loaded_count,
            "timeframes": results,
            "confluence": {
                "direction": conf_dir,
                "score": conf_score,
                "badge": badge,
                "agreement": f"{bull_votes}L | {bear_votes}S | {hold_votes}H",
                "p_long_weighted": round(w_long, 3),
                "p_short_weighted": round(w_short, 3),
                "bull_votes": bull_votes,
                "bear_votes": bear_votes,
                "hold_votes": hold_votes,
                "smc_context": last_tags,
            },
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
