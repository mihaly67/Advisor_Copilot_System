#!/usr/bin/env python3
"""
chart_predictor_inference.py
============================
Élő és visszatesztelhető inferencia modul a csartelemző Skalp Prediktorhoz
(LightGBM + PyTorch GPU Residual MLP Ensemble).

Kettős kimenetet ad:
  1. Manuális kereskedéshez: `signal` (BUY/SELL/NEUTRAL), `confidence`,
     `manual_summary` (pl. aktív SMC kontextus: Sweep / OB / FVG / OTE).
  2. Copilot támogatáshoz: `copilot_bias` [-1.0..+1.0], `allow_buy`, `allow_sell`,
     `suggested_skew` (grid/pending súlyozáshoz).
"""

import os
import json
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
import torch.nn.functional as F

from chart_predictor_features import FEATURE_COLS, extract_chart_features
from train_chart_predictor import ChartPredictorNet, OUT_DIR


def _norm_sym(symbol: str) -> str:
    s = (symbol or "BTCUSD").upper().strip()
    if "BTC" in s:
        return "BTCUSD"
    if "XAU" in s or "GOLD" in s:
        return "XAUUSD"
    if "US500" in s or "SP500" in s:
        return "US500"
    if "EUR" in s:
        return "EURUSD"
    return s.replace("-Z", "")


class ChartPredictor:
    """Egységes csartelemző Skalp Prediktor (LGBM + GPU NN Ensemble)."""

    def __init__(self, symbol: str = "BTCUSD", model_dir: str = OUT_DIR, conf_thresh: float = 0.45):
        self.symbol = _norm_sym(symbol)
        self.model_dir = model_dir
        self.conf_thresh = conf_thresh
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        self.booster: Optional[lgb.Booster] = None
        self.nn_net: Optional[ChartPredictorNet] = None
        self.scaler_mean: Optional[np.ndarray] = None
        self.scaler_scale: Optional[np.ndarray] = None
        self.w_lgbm: float = 0.5
        self.w_nn: float = 0.5
        self.loaded: bool = False

        self.load(self.symbol)

    def load(self, symbol: str) -> bool:
        sym = _norm_sym(symbol)
        self.symbol = sym
        lgb_path = os.path.join(self.model_dir, f"lgbm_{sym}.txt")
        nn_path = os.path.join(self.model_dir, f"nn_{sym}.pt")
        meta_path = os.path.join(self.model_dir, f"ensemble_{sym}_meta.json")

        if not (os.path.exists(lgb_path) and os.path.exists(nn_path) and os.path.exists(meta_path)):
            self.loaded = False
            return False

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.w_lgbm = float(meta.get("w_lgbm", 0.5))
        self.w_nn = float(meta.get("w_nn", 0.5))

        self.booster = lgb.Booster(model_file=lgb_path)

        ckpt = torch.load(nn_path, map_location=self.device, weights_only=False)
        self.scaler_mean = np.array(ckpt["scaler_mean"], dtype=np.float32)
        self.scaler_scale = np.maximum(np.array(ckpt["scaler_scale"], dtype=np.float32), 1e-8)

        net = ChartPredictorNet(in_dim=len(FEATURE_COLS), hidden_dim=128, n_classes=3).to(self.device)
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        self.nn_net = net
        self.loaded = True
        return True

    def predict(self, df_m1: pd.DataFrame) -> Dict[str, Any]:
        """
        Előrejelzés az M1 OHLC(V) DataFrame utolsó lezárt/aktuális bárjára.
        Legalább ~65 bár ajánlott a 60-báros SMC/Fibo ablakhoz.
        """
        if not self.loaded or df_m1 is None or len(df_m1) < 30:
            return {
                "loaded": self.loaded,
                "symbol": self.symbol,
                "signal": "NEUTRAL",
                "confidence": 0.0,
                "p_neutral": 1.0,
                "p_buy": 0.0,
                "p_sell": 0.0,
                "copilot_bias": 0.0,
                "allow_buy": True,
                "allow_sell": True,
                "suggested_skew": 0.0,
                "manual_summary": "Prediktor inaktív / kevés adat",
            }

        df_feat = extract_chart_features(df_m1.tail(300).reset_index(drop=True))
        row = df_feat.iloc[-1]
        x = df_feat[FEATURE_COLS].iloc[-1:].values.astype(np.float32)

        # 1. LightGBM
        p_lgb = self.booster.predict(x)[0]  # [p_neu, p_buy, p_sell]

        # 2. PyTorch GPU NN
        x_s = (x - self.scaler_mean) / self.scaler_scale
        with torch.no_grad():
            xt = torch.from_numpy(x_s).to(self.device)
            p_nn = F.softmax(self.nn_net(xt), dim=-1).cpu().numpy()[0]

        # 3. Hibrid Ensemble
        p_ens = self.w_lgbm * p_lgb + self.w_nn * p_nn
        p_neu, p_buy, p_sell = float(p_ens[0]), float(p_ens[1]), float(p_ens[2])

        signal = "NEUTRAL"
        conf = p_neu
        if p_buy >= self.conf_thresh and p_buy > p_sell:
            signal = "BUY"
            conf = p_buy
        elif p_sell >= self.conf_thresh and p_sell > p_buy:
            signal = "SELL"
            conf = p_sell

        # Manuális kontextus címkék összefűzése
        tags = []
        if row["ssl_sweep_20"] > 0.5 or row["ssl_sweep_decay"] > 0.4:
            tags.append("SSL Sweep")
        if row["bsl_sweep_20"] > 0.5 or row["bsl_sweep_decay"] > 0.4:
            tags.append("BSL Sweep")
        if row["in_bull_ob"] > 0.5:
            tags.append("Bull OB")
        if row["in_bear_ob"] > 0.5:
            tags.append("Bear OB")
        if row["in_bull_fvg"] > 0.5:
            tags.append("Bull FVG")
        if row["in_bear_fvg"] > 0.5:
            tags.append("Bear FVG")
        if row["in_ote_bull_60"] > 0.5 or row["in_ote_bear_60"] > 0.5:
            tags.append("OTE")
        if not tags:
            tags.append("BullBias" if row["smc_struct_bias"] > 0 else "BearBias")

        bias = float(np.clip(p_buy - p_sell, -1.0, 1.0))
        allow_buy = p_sell < self.conf_thresh
        allow_sell = p_buy < self.conf_thresh

        return {
            "loaded": True,
            "symbol": self.symbol,
            "signal": signal,
            "confidence": round(conf, 4),
            "p_neutral": round(p_neu, 4),
            "p_buy": round(p_buy, 4),
            "p_sell": round(p_sell, 4),
            "lgbm_probs": [round(float(v), 4) for v in p_lgb],
            "nn_probs": [round(float(v), 4) for v in p_nn],
            "copilot_bias": round(bias, 4),
            "allow_buy": bool(allow_buy),
            "allow_sell": bool(allow_sell),
            "suggested_skew": round(bias, 3),
            "manual_summary": f"{signal} ({conf*100:.0f}%) | {' + '.join(tags)} | 3m Skalp",
        }
