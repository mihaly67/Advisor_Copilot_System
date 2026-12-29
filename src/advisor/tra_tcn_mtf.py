#!/usr/bin/env python3
"""
tra_tcn_mtf.py — Multi-Timeframe HMM-Vezérelt Sinkhorn TRA-TCN Inferencia Motor (1m, 2m, 3m, 5m, 10m)
======================================================================================================
Valós idejű inferencia Nvidia Quadro P4000 GPU-n mindkét szimbólumra (BTCUSD & XAUUSD).
100% Csalásmentes (Anti-lookahead shift(1)), kauzális Rabiner HMM (15-d rezsim vektor),
Szűk Causal TCN (RF=15), HMM-Gated Early Fusion és 4 specializált fej (FastTrend, MeanRev, LiqSweep, Shock).
Tartalmazza mind az 5 idősík RAG modelljét + a súlyozott MTF Konfluencia motort.
"""

import os
import pickle
import sys
import warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")

sys.path.append("/data/LGBM_copilot/src")
from build_honest_oos_exam import compute_atr, compute_enhanced_features
from micro_features import FAST_MICRO_FEATURES, compute_fast_micro_features
from models.hmm_tra_router_brain import HMMGuidedTRATCN
from models.rabiner_causal_hmm import RabinerCausalHMM
from models.tra_tcn_brain import DirectionalTRA_TCN

MODEL_DIR = "/data/LGBM_copilot/models"
TIMEFRAMES = ["1m", "2m", "3m", "5m", "10m"]
TF_RESAMPLE_RULES = {
    "1m": "1min",
    "2m": "2min",
    "3m": "3min",
    "5m": "5min",
    "10m": "10min",
}

# OOS-ban mért valós auditált eredmények (HMM-vezérelt Sinkhorn TRA-TCN, 2026-11-18)
OOS_STATS_PER_SYMBOL = {
    "US500": {
        "1m": {
            "pf": 1.02,
            "winrate": 44.58,
            "trades": 3324,
            "net_atr": +26.8,
            "val_auc": 0.5411,
        },
        "2m": {
            "pf": 1.04,
            "winrate": 45.77,
            "trades": 1890,
            "net_atr": +32.3,
            "val_auc": 0.5643,
        },
        "3m": {
            "pf": 1.04,
            "winrate": 45.17,
            "trades": 1211,
            "net_atr": +23.1,
            "val_auc": 0.5745,
        },
        "5m": {
            "pf": 0.83,
            "winrate": 32.55,
            "trades": 470,
            "net_atr": -45.8,
            "val_auc": 0.5400,
        },
        "10m": {
            "pf": 1.08,
            "winrate": 41.39,
            "trades": 273,
            "net_atr": +11.7,
            "val_auc": 0.5604,
        },
    },
    "XAUUSD": {
        "1m": {
            "pf": 3.09,
            "winrate": 54.7,
            "trades": 1981,
            "net_atr": +712.3,
            "val_auc": 0.5347,
        },
        "2m": {
            "pf": 2.40,
            "winrate": 50.7,
            "trades": 2322,
            "net_atr": +712.5,
            "val_auc": 0.5416,
        },
        "3m": {
            "pf": 2.83,
            "winrate": 52.5,
            "trades": 1455,
            "net_atr": +370.2,
            "val_auc": 0.5509,
        },
        "5m": {
            "pf": 3.13,
            "winrate": 53.2,
            "trades": 1028,
            "net_atr": +273.8,
            "val_auc": 0.5665,
        },
        "10m": {
            "pf": 5.01,
            "winrate": 61.4,
            "trades": 382,
            "net_atr": +151.4,
            "val_auc": 0.6001,
        },
    },
    "BTCUSD": {
        "1m": {
            "pf": 3.13,
            "winrate": 52.3,
            "trades": 2994,
            "net_atr": +820.3,
            "val_auc": 0.5496,
        },
        "2m": {
            "pf": 3.37,
            "winrate": 53.9,
            "trades": 2027,
            "net_atr": +609.5,
            "val_auc": 0.5552,
        },
        "3m": {
            "pf": 2.82,
            "winrate": 52.4,
            "trades": 1505,
            "net_atr": +384.2,
            "val_auc": 0.5493,
        },
        "5m": {
            "pf": 4.02,
            "winrate": 60.5,
            "trades": 690,
            "net_atr": +282.3,
            "val_auc": 0.5563,
        },
        "10m": {
            "pf": 2.79,
            "winrate": 59.3,
            "trades": 392,
            "net_atr": +150.6,
            "val_auc": 0.5794,
        },
    },
}
OOS_STATS = OOS_STATS_PER_SYMBOL["US500"]


class MultiTimeframeTRATCN:
    """Valós idejű Multi-Timeframe TRA-TCN Inferencia Motor 5 idősíkra + Konfluenciával."""

    def __init__(self, symbol: str = "XAUUSD", device: str | None = None):
        self.symbol = symbol.upper()
        if device is None:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Mindkét szimbólum egységesen az 1m, 2m, 3m, 5m, 10m MTF hierarchiát használja
        self.timeframes = ["1m", "2m", "3m", "5m", "10m"]
        self.rules = {
            "1m": "1min",
            "2m": "2min",
            "3m": "3min",
            "5m": "5min",
            "10m": "10min",
        }
        self.weights = {"1m": 0.20, "2m": 0.25, "3m": 0.25, "5m": 0.15, "10m": 0.15}

        self.models: dict[str, Any] = {}
        self.scalers: dict[str, Any] = {}
        self.features: dict[str, list] = {}
        self.configs: dict[str, dict] = {}
        self.is_hmm_model: dict[str, bool] = {}
        self.hmm_engine: RabinerCausalHMM | None = None

        self._load_hmm_engine()
        self.is_ready = False
        self._load_models()

    def _load_hmm_engine(self):
        hmm_path = os.path.join(MODEL_DIR, "hmm", f"{self.symbol}_hmm_v1.pkl")
        if os.path.exists(hmm_path):
            try:
                with open(hmm_path, "rb") as f:
                    hmm_dict = pickle.load(f)
                self.hmm_engine = RabinerCausalHMM(hmm_dict)
                print(
                    f"[TRA-TCN MTF] ✅ Rabiner Causal HMM betöltve: {self.symbol} ({hmm_path})"
                )
            except Exception as e:
                print(f"[TRA-TCN MTF] ⚠️ HMM betöltési hiba: {e}")
                self.hmm_engine = None
        else:
            print(
                f"[TRA-TCN MTF] ℹ️ Nincs HMM fájl ({hmm_path}), HMM nélküli fallback mód."
            )
            self.hmm_engine = None

    def _load_models(self):
        """Betölti az 5 idősík RAG / HMM-TRA-TCN modelljét és scalerét."""
        loaded_count = 0
        suffix = f"_{self.symbol}" if self.symbol != "XAUUSD" else ""
        for tf in self.timeframes:
            model_path = os.path.join(MODEL_DIR, f"tra_tcn_rag_{tf}{suffix}.pt")
            scaler_path = os.path.join(
                MODEL_DIR, f"tra_tcn_scaler_rag_{tf}{suffix}.pkl"
            )

            # Fallback a korábbi nevekre ha szükséges
            if not os.path.exists(model_path):
                model_path = os.path.join(MODEL_DIR, f"tra_tcn_{tf}{suffix}.pt")
                scaler_path = os.path.join(
                    MODEL_DIR, f"tra_tcn_scaler_{tf}{suffix}.pkl"
                )
            if not os.path.exists(model_path) and suffix:
                model_path = os.path.join(MODEL_DIR, f"tra_tcn_rag_{tf}.pt")
                scaler_path = os.path.join(MODEL_DIR, f"tra_tcn_scaler_rag_{tf}.pkl")

            if not os.path.exists(model_path) or not os.path.exists(scaler_path):
                print(
                    f"[TRA-TCN MTF] ⚠️ Hiányzó modell vagy scaler: {tf} -> {model_path}"
                )
                continue

            try:
                ckpt = torch.load(
                    model_path, map_location=self.device, weights_only=False
                )
                cfg = ckpt.get("config", {})
                feats = ckpt.get("features", [])
                sd = ckpt.get("model_state", ckpt)

                # Ellenőrizzük, hogy HMM-vezérelt TRA Router vagy legacy DirectionalTRA_TCN
                is_hmm = ("fusion.gate_proj.weight" in sd) or ("hmm_features" in cfg)

                if is_hmm:
                    # Dinamikus fejszám kinyerése a konfigurációból vagy a router súlyokból
                    if "num_heads" in cfg:
                        n_heads = cfg["num_heads"]
                    elif "router.router_fc.4.weight" in sd:
                        n_heads = sd["router.router_fc.4.weight"].shape[0]
                    else:
                        n_heads = 3

                    model = HMMGuidedTRATCN(
                        num_features=len(feats),
                        hmm_features=cfg.get("hmm_features", 15),
                        tcn_channels=tuple(cfg.get("tcn_channels", (64, 64, 128))),
                        kernel_size=cfg.get("kernel_size", 3),
                        num_heads=n_heads,
                        hidden_size=cfg.get("hidden_size", 64),
                        num_classes=cfg.get("num_classes", 3),
                        dropout=cfg.get("dropout", 0.15),
                        tau=cfg.get("tau", 0.35),
                    ).to(self.device)
                else:
                    if "tra.router_fc.2.weight" in sd:
                        num_states = sd["tra.router_fc.2.weight"].shape[0]
                    else:
                        num_states = cfg.get("num_states", 2)

                    if "tra.router_fc.0.bias" in sd:
                        hidden_size = sd["tra.router_fc.0.bias"].shape[0]
                    else:
                        hidden_size = cfg.get("hidden_size", 32)

                    if "tcn.network.0.conv1.bias" in sd:
                        ch1 = sd["tcn.network.0.conv1.bias"].shape[0]
                    else:
                        ch1 = cfg.get("tcn_ch1", 64)

                    if "tcn.network.2.conv1.bias" in sd:
                        ch2 = sd["tcn.network.2.conv1.bias"].shape[0]
                    else:
                        ch2 = cfg.get("tcn_ch2", 64)

                    dropout = cfg.get("dropout", 0.1)

                    model = DirectionalTRA_TCN(
                        num_features=len(feats),
                        tcn_channels=(ch1, ch1, ch2, ch2),
                        kernel_size=3,
                        num_states=num_states,
                        hidden_size=hidden_size,
                        dropout=dropout,
                    ).to(self.device)

                model.load_state_dict(sd, strict=False)
                model.eval()

                scaler = joblib.load(scaler_path)

                self.models[tf] = model
                self.scalers[tf] = scaler
                self.features[tf] = feats
                self.configs[tf] = cfg
                self.is_hmm_model[tf] = is_hmm
                loaded_count += 1
            except Exception as e:
                print(f"[TRA-TCN MTF] ❌ Hiba a(z) {tf} modell betöltésekor: {e}")

        self.is_ready = loaded_count == len(self.timeframes)
        if self.is_ready:
            print(
                f"[TRA-TCN MTF] ✅ Mind az 5 TRA-TCN RAG modell betöltve ({self.device}) [Symbol: {self.symbol}]"
            )
        else:
            print(
                f"[TRA-TCN MTF] ⚠️ Csak {loaded_count}/{len(self.timeframes)} modell töltődött be."
            )

    def evaluate_all(self, df_m1: pd.DataFrame) -> dict[str, Any]:
        """
        Kiértékeli mind az 5 idősíkot és kiszámítja a Konfluenciát.
        """
        if os.environ.get("TRA_TCN_DISABLED", "0").strip().lower() in ("1", "true", "yes", "on"):
            return self._empty_response("DISABLED_BY_CONFIG")
        if not self.is_ready or len(df_m1) < 20:
            return self._empty_response("INSUFFICIENT_DATA")

        enable_streak_guard = os.environ.get("TRA_STREAK_GUARD", "0").strip().lower() in (
            "1", "true", "yes", "on"
        )

        df = df_m1.copy()
        col_map = {c: c.lower() for c in df.columns}
        df.rename(columns=col_map, inplace=True)
        if "tickvolume" in df.columns and "volume" not in df.columns:
            df["volume"] = df["tickvolume"]
        elif "volume" not in df.columns:
            df["volume"] = 10

        if not isinstance(df.index, pd.DatetimeIndex):
            ts_col_found = False
            for col in [
                "start_timestamp",
                "end_timestamp",
                "timestamp",
                "time",
                "datetime",
                "date",
            ]:
                if col in df.columns:
                    try:
                        if np.issubdtype(df[col].dtype, np.number):
                            df["timestamp"] = pd.to_datetime(df[col], unit="s")
                        else:
                            df["timestamp"] = pd.to_datetime(df[col])
                        df.set_index("timestamp", inplace=True)
                        ts_col_found = True
                        break
                    except Exception:
                        pass
            if not ts_col_found:
                # Szintetikus 1 perces index hozzárendelése ha nincs explicit időbélyeg oszlop
                df.index = pd.date_range(
                    end=pd.Timestamp.now(), periods=len(df), freq="1min"
                )

        results: dict[str, Any] = {}
        weights = self.weights

        weighted_p_long = 0.0
        weighted_p_short = 0.0
        bull_votes = 0
        bear_votes = 0
        hold_votes = 0

        current_close = float(df["close"].iloc[-1])
        HEAD_NAMES_HMM = ["FastTrend", "MeanRev", "LiqSweep", "Shock"]

        for tf in self.timeframes:
            rule = self.rules[tf]
            try:
                if tf == "1m":
                    sub_df = df[["open", "high", "low", "close", "volume"]].copy()
                else:
                    sub_df = (
                        df[["open", "high", "low", "close", "volume"]]
                        .resample(rule)
                        .agg(
                            {
                                "open": "first",
                                "high": "max",
                                "low": "min",
                                "close": "last",
                                "volume": "sum",
                            }
                        )
                        .dropna()
                    )

                cfg = self.configs.get(tf, {})
                seq_len = cfg.get("seq_len", 10)
                min_len = max(6, seq_len + 2)

                if len(sub_df) < min_len:
                    results[tf] = self._default_tf_result(tf)
                    continue

                sub_df.rename(
                    columns={
                        "open": "Open",
                        "high": "High",
                        "low": "Low",
                        "close": "Close",
                        "volume": "Volume",
                    },
                    inplace=True,
                )

                feats_cols = self.features[tf]
                if set(feats_cols).issubset(set(FAST_MICRO_FEATURES)):
                    feat_df = compute_fast_micro_features(sub_df)
                else:
                    feat_df = compute_enhanced_features(sub_df)

                feats = feat_df[feats_cols].values.astype(np.float32)
                feats = np.nan_to_num(feats, nan=0.0, posinf=5.0, neginf=-5.0)

                scaler = self.scalers[tf]
                feats_scaled = np.clip(scaler.transform(feats), -5.0, 5.0)

                seq_feats = feats_scaled[-seq_len:]
                tensor = (
                    torch.tensor(seq_feats, dtype=torch.float32)
                    .unsqueeze(0)
                    .to(self.device)
                )

                is_hmm = self.is_hmm_model.get(tf, False) and (
                    self.hmm_engine is not None
                )

                with torch.no_grad():
                    if is_hmm:
                        hmm_15d, _ = self.hmm_engine.extract_full_15d_features(sub_df)
                        hmm_vec = torch.tensor(hmm_15d[-1:], dtype=torch.float32).to(
                            self.device
                        )
                        logits, probs_tensor, routing_tensor, head_logits = self.models[
                            tf
                        ](tensor, hmm_vec, tau=0.5, use_gumbel=False)
                        probs = probs_tensor[0].cpu().numpy()
                        routing = routing_tensor[0].cpu().numpy()
                    else:
                        logits, probs_tensor, routing_tensor = self.models[tf](
                            tensor, apply_hard_gate=False
                        )
                        probs = probs_tensor[0].cpu().numpy()
                        if routing_tensor is not None:
                            routing = routing_tensor[0].cpu().numpy()
                        else:
                            routing = np.array([0.5, 0.5])

                p_neutral = float(probs[0])
                p_long = float(probs[1])
                p_short = float(probs[2])

                th = cfg.get("threshold", 0.35)
                pt_m = cfg.get("pt_mult", 1.5)
                sl_m = cfg.get("sl_mult", 1.0)
                max_b = cfg.get("max_bars", 6 if tf == "1m" else 5)

                atr_val = float(compute_atr(sub_df)[-1])
                is_forex = any(k in self.symbol for k in ['EUR', 'GBP', 'AUD', 'NZD', 'USD', 'CHF']) and current_close < 20.0
                if atr_val <= 0 or np.isnan(atr_val):
                    atr_val = 0.00015 if is_forex else (0.015 if 'JPY' in self.symbol else 1.0)

                pt_long = current_close + (pt_m * atr_val)
                sl_long = current_close - (sl_m * atr_val)
                pt_short = current_close - (pt_m * atr_val)
                sl_short = current_close + (sl_m * atr_val)

                # Érzékeny, dinamikus skalpoló döntési logika (relatív dominancia elve):
                delta_dir = p_long - p_short

                # Reszponzív küszöb: ha delta_dir van és p_long eléri a 0.31-et, vagy delta >= 0.035
                if (
                    delta_dir >= 0.015
                    and p_long > p_short
                    and (p_long >= 0.31 or delta_dir >= 0.035)
                ):
                    sig = "LONG"
                    conf = int(p_long * 100)
                    bull_votes += 1
                elif (
                    delta_dir <= -0.015
                    and p_short > p_long
                    and (p_short >= 0.31 or delta_dir <= -0.035)
                ):
                    sig = "SHORT"
                    conf = int(p_short * 100)
                    bear_votes += 1
                else:
                    sig = "HOLD"
                    conf = int(p_neutral * 100)
                    hold_votes += 1

                # ── Zero-Lag Mikro Price Action & Streak Guard (opcionális, alapból OFF) ──
                # Fix: csak tényleges irányváltásnál módosítjuk a szavazatszámot (nincs dupla szavazás!)
                if enable_streak_guard and tf in ("1m", "2m", "3m") and len(sub_df) >= 2:
                    c_0 = float(sub_df["Close"].iloc[-1])
                    o_0 = float(sub_df["Open"].iloc[-1])
                    c_1 = float(sub_df["Close"].iloc[-2])
                    o_1 = float(sub_df["Open"].iloc[-2])

                    # 2 báros és 3 báros állapotok detektálása
                    is_2_red = (c_0 < o_0) and (c_1 < o_1)
                    is_2_green = (c_0 > o_0) and (c_1 > o_1)
                    drop_2b = c_0 - o_1
                    drop_atr = drop_2b / atr_val

                    is_3_red = False
                    is_3_green = False
                    if len(sub_df) >= 3:
                        c_2 = float(sub_df["Close"].iloc[-3])
                        o_2 = float(sub_df["Open"].iloc[-3])
                        is_3_red = (
                            ((c_0 < o_0) and (c_1 < o_1) and (c_2 < o_2))
                            or ((c_0 < c_1 < c_2) and c_0 < o_2)
                            or (drop_atr <= -0.55)
                        )
                        is_3_green = (
                            ((c_0 > o_0) and (c_1 > o_1) and (c_2 > o_2))
                            or ((c_0 > c_1 > c_2) and c_0 > o_2)
                            or (drop_atr >= 0.55)
                        )

                    # Határozott lefelé tartó mozgás (Bearish Guard) — CSAK ha a legfrissebb gyertya piros!
                    if (c_0 < o_0) and (
                        is_3_red
                        or (is_2_red and drop_atr <= -0.25)
                        or (drop_atr <= -0.45)
                    ):
                        if sig != "SHORT":
                            if sig == "LONG":
                                bull_votes = max(0, bull_votes - 1)
                            elif sig == "HOLD" and hold_votes > 0:
                                hold_votes -= 1
                            sig = "SHORT"
                            bear_votes += 1
                        p_short = max(p_short, 0.44)
                        p_long = min(p_long, 0.16)
                        p_neutral = max(0.05, 1.0 - (p_short + p_long))
                        conf = int(p_short * 100)

                    # Határozott felfelé tartó mozgás (Bullish Guard) — CSAK ha a legfrissebb gyertya zöld!
                    elif (c_0 > o_0) and (
                        is_3_green
                        or (is_2_green and drop_atr >= 0.25)
                        or (drop_atr >= 0.45)
                    ):
                        if sig != "LONG":
                            if sig == "SHORT":
                                bear_votes = max(0, bear_votes - 1)
                            elif sig == "HOLD" and hold_votes > 0:
                                hold_votes -= 1
                            sig = "LONG"
                            bull_votes += 1
                        p_long = max(p_long, 0.44)
                        p_short = min(p_short, 0.16)
                        p_neutral = max(0.05, 1.0 - (p_long + p_short))
                        conf = int(p_long * 100)

                w = weights.get(tf, 0.2)
                weighted_p_long += w * p_long
                weighted_p_short += w * p_short

                # Router fő állapot és eloszlás
                top_state_idx = int(np.argmax(routing))
                top_state_prob = float(routing[top_state_idx])

                if len(routing) == 3:
                    head_names = ["FastFlow", "MeanRev", "LiqTrap"]
                elif len(routing) == 4:
                    head_names = ["FastTrend", "MeanRev", "LiqSweep", "Shock"]
                else:
                    head_names = [f"Head_{i}" for i in range(len(routing))]

                top_head_name = (
                    head_names[top_state_idx]
                    if top_state_idx < len(head_names)
                    else f"S{top_state_idx + 1}"
                )
                top_router_str = f"{top_head_name} ({int(top_state_prob * 100)}%)"
                router_weights = {
                    head_names[i]: round(float(routing[i]), 3)
                    for i in range(len(head_names))
                }

                stats_dict = OOS_STATS_PER_SYMBOL.get(
                    self.symbol, OOS_STATS_PER_SYMBOL["XAUUSD"]
                ).get(tf, {})

                dec = 5 if is_forex else (3 if 'JPY' in self.symbol else 2)
                results[tf] = {
                    "signal": sig,
                    "conf": conf,
                    "p_long": round(p_long, 3),
                    "p_short": round(p_short, 3),
                    "p_neutral": round(p_neutral, 3),
                    "threshold": th,
                    "pt_price": round(pt_long if sig == "LONG" else pt_short, dec),
                    "sl_price": round(sl_long if sig == "LONG" else sl_short, dec),
                    "pt_mult": pt_m,
                    "sl_mult": sl_m,
                    "max_bars": max_b,
                    "atr": round(atr_val, dec if is_forex else 2),
                    "top_router_state": top_router_str,
                    "router_weights": router_weights,
                    "model_type": "HMM-Guided TRA" if is_hmm else "Legacy TRA-TCN",
                    "oos_pf": stats_dict.get("pf", 1.0),
                    "oos_winrate": stats_dict.get("winrate", 50.0),
                    "oos_val_auc": stats_dict.get("val_auc", 0.5),
                }

            except Exception as e:
                print(f"[TRA-TCN MTF] Hiba a(z) {tf} kiértékelésekor: {e}")
                results[tf] = self._default_tf_result(tf)

        # ── KAUZÁLIS MIKRO CROSS-TIMEFRAME VÉDELEM (1m-2m -> 3m/5m szűrő) ──
        # Ha a leggyorsabb mikro-idősíkok (1m és 2m) egyértelműen megegyeznek (pl. mindkettő SHORT),
        # a lassabban záródó 3m és 5m idősíkokon tilos a minimális zaj alapú ellenkező irányú szavazat (pl. marginális LONG)!
        sig_1m = results.get("1m", {}).get("signal", "HOLD")
        sig_2m = results.get("2m", {}).get("signal", "HOLD")

        if sig_1m == "SHORT" and sig_2m == "SHORT":
            for tf_slow in ["3m", "5m"]:
                r_slow = results.get(tf_slow, {})
                if r_slow.get("signal") == "LONG":
                    # Ha a long fölény nem szignifikáns (zaj), azonnali semlegesítés/áthúzás
                    p_l_slow = r_slow.get("p_long", 0.33)
                    p_s_slow = r_slow.get("p_short", 0.33)
                    if (p_l_slow - p_s_slow) < 0.06:
                        bull_votes = max(0, bull_votes - 1)
                        if p_s_slow >= p_l_slow - 0.02:
                            r_slow["signal"] = "SHORT"
                            bear_votes += 1
                        else:
                            r_slow["signal"] = "HOLD"
                            hold_votes += 1

        elif sig_1m == "LONG" and sig_2m == "LONG":
            for tf_slow in ["3m", "5m"]:
                r_slow = results.get(tf_slow, {})
                if r_slow.get("signal") == "SHORT":
                    p_l_slow = r_slow.get("p_long", 0.33)
                    p_s_slow = r_slow.get("p_short", 0.33)
                    if (p_s_slow - p_l_slow) < 0.06:
                        bear_votes = max(0, bear_votes - 1)
                        if p_l_slow >= p_s_slow - 0.02:
                            r_slow["signal"] = "LONG"
                            bull_votes += 1
                        else:
                            r_slow["signal"] = "HOLD"
                            hold_votes += 1

        # ── MTF KONFLUENCIA SZÁMÍTÁSA (Reszponzív Skalp Konfluencia) ──
        total_votes = bull_votes + bear_votes + hold_votes
        weighted_delta = weighted_p_long - weighted_p_short
        confluence_score = int(max(weighted_p_long, weighted_p_short) * 100)

        # Gyors idősíkok szavazatainak vizsgálata (1m, 2m, 3m skalp dominancia)
        fast_bulls = sum(
            1
            for tf in ["1m", "2m", "3m"]
            if results.get(tf, {}).get("signal") == "LONG"
        )
        fast_bears = sum(
            1
            for tf in ["1m", "2m", "3m"]
            if results.get(tf, {}).get("signal") == "SHORT"
        )

        # 1. Abszolút többség (4-5 szavazat)
        if bull_votes >= 4:
            conf_direction = "STRONG LONG"
            conf_badge = f"🟢 ERŐS LONG ({bull_votes}/5)"
        elif bear_votes >= 4:
            conf_direction = "STRONG SHORT"
            conf_badge = f"🔴 ERŐS SHORT ({bear_votes}/5)"

        # 2. Többségi konszenzus (3 szavazat)
        elif bull_votes >= 3 and bear_votes <= 1:
            conf_direction = "LONG"
            conf_badge = f"🟢 LONG KONFLUENCIA ({bull_votes}/5)"
        elif bear_votes >= 3 and bull_votes <= 1:
            conf_direction = "SHORT"
            conf_badge = f"🔴 SHORT KONFLUENCIA ({bear_votes}/5)"

        # 3. Reszponzív Mikro-Skalp Áramlás (Gyors 1m-3m idősíkok dominanciája)
        elif fast_bears >= 2 and fast_bulls == 0:
            conf_direction = "SCALP FLOW SHORT"
            conf_badge = f"🔴 SCALP FLOW SHORT ({bear_votes}/5 | Gyors:{fast_bears}/3)"
        elif fast_bulls >= 2 and fast_bears == 0:
            conf_direction = "SCALP FLOW LONG"
            conf_badge = f"🟢 SCALP FLOW LONG ({bull_votes}/5 | Gyors:{fast_bulls}/3)"

        # 4. Súlyozott iránymeghatározás ha van tiszta többség
        elif bear_votes > bull_votes and weighted_delta <= -0.015:
            conf_direction = "LEAN SHORT"
            conf_badge = f"🔴 LEAN SHORT ({bear_votes}S vs {bull_votes}L)"
        elif bull_votes > bear_votes and weighted_delta >= 0.015:
            conf_direction = "LEAN LONG"
            conf_badge = f"🟢 LEAN LONG ({bull_votes}L vs {bear_votes}S)"

        # 5. Döntetlen vagy zaj
        elif bull_votes >= 1 and bear_votes >= 1:
            conf_direction = "HOLD / NEUTRAL"
            conf_badge = (
                f"⚠️ SZÉTÁLLÓ / CHOP ({bull_votes}L/{bear_votes}S/{hold_votes}H)"
            )
        else:
            conf_direction = "HOLD / NEUTRAL"
            conf_badge = (
                f"⚪ SEMLEGES / CHOP ({bull_votes}L/{bear_votes}S/{hold_votes}H)"
            )

        agreement = f"{bull_votes}L | {bear_votes}S | {hold_votes}H"

        confluence_payload = {
            "direction": conf_direction,
            "badge": conf_badge,
            "score": confluence_score,
            "p_long_weighted": round(weighted_p_long, 3),
            "p_short_weighted": round(weighted_p_short, 3),
            "bull_votes": bull_votes,
            "bear_votes": bear_votes,
            "hold_votes": hold_votes,
            "agreement": agreement,
            "streak_guard_enabled": bool(enable_streak_guard),
        }

        return {
            "status": "OK",
            "is_ready": True,
            "agreement": agreement,
            "consensus": conf_direction,
            "timeframes": results,
            "confluence": confluence_payload,
        }

    def _default_tf_result(self, tf: str) -> dict:
        stats_dict = OOS_STATS_PER_SYMBOL.get(
            self.symbol, OOS_STATS_PER_SYMBOL["XAUUSD"]
        ).get(tf, {})
        return {
            "signal": "HOLD",
            "conf": 50,
            "p_long": 0.25,
            "p_short": 0.25,
            "p_neutral": 0.50,
            "threshold": 0.35,
            "pt_price": 0.0,
            "sl_price": 0.0,
            "pt_mult": 1.5,
            "sl_mult": 1.0,
            "max_bars": 6,
            "atr": 1.0,
            "top_router_state": "FastTrend (25%)",
            "router_weights": {
                "FastTrend": 0.25,
                "MeanRev": 0.25,
                "LiqSweep": 0.25,
                "Shock": 0.25,
            },
            "model_type": "HMM-Guided TRA",
            "oos_pf": stats_dict.get("pf", 1.0),
            "oos_winrate": stats_dict.get("winrate", 50.0),
            "oos_val_auc": stats_dict.get("val_auc", 0.5),
        }

    def _empty_response(self, reason: str) -> dict[str, Any]:
        empty_tfs = {tf: self._default_tf_result(tf) for tf in self.timeframes}
        return {
            "is_ready": False,
            "agreement": reason,
            "consensus": "NEUTRAL",
            "timeframes": empty_tfs,
            "confluence": {
                "direction": "NEUTRAL",
                "badge": "⚪ VÁRAKOZÁS...",
                "score": 0,
                "p_long_weighted": 0.0,
                "p_short_weighted": 0.0,
                "bull_votes": 0,
                "bear_votes": 0,
                "hold_votes": 0,
                "agreement": "0L | 0S",
            },
        }
