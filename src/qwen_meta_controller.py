#!/usr/bin/env python3
"""
Qwen MTF Meta-Controller + SMC ATR-Normalized JSON Feature Extractor.
3-rétegű Aszinkron Event-Driven Pipeline:
  1. Adatréteg (SMCFeatureExtractor): M1/M5/M15/H1 SMC + ATR-relatív távolságok + pozíció állapot -> tömör JSON.
  2. Meta-Kontroller (QwenMetaController): Helyi Qwen2.5-Coder-7B (P4000 GPU) JSON Schema kényszerített kimenet.
  3. Végrehajtó réteg (MetaPolicy): MCTS action_mask, risk_w, mcts_depth, add_allowed, run/dir/mode gating.
"""
import json
import os
import threading
import time
import urllib.request
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


META_POLICY_SCHEMA = {
    "type": "object",
    "properties": {
        "run": {"type": "boolean"},
        "dir": {"type": "string", "enum": ["BUY", "SELL", "BOTH", "HOLD"]},
        "mode": {"type": "string", "enum": ["SNIPER", "PEND_ONLY", "RECOVERY", "FREEZE"]},
        "add_allowed": {"type": "boolean"},
        "mcts_depth": {"type": "integer", "minimum": 2, "maximum": 6},
        "risk_w": {"type": "number", "minimum": 0.2, "maximum": 1.5},
        "hold_trend": {"type": "boolean"},
        "tp_mult": {"type": "number", "minimum": 1.0, "maximum": 4.0},
        "tf_dirs": {
            "type": "object",
            "properties": {
                "M1": {"type": "string", "enum": ["BUY", "SELL", "HOLD"]},
                "M5": {"type": "string", "enum": ["BUY", "SELL", "HOLD"]},
                "M15": {"type": "string", "enum": ["BUY", "SELL", "HOLD"]},
                "H1": {"type": "string", "enum": ["BUY", "SELL", "HOLD"]},
            },
            "required": ["M1", "M5", "M15", "H1"],
            "additionalProperties": False,
        },
    },
    "required": ["run", "dir", "mode", "add_allowed", "mcts_depth", "risk_w", "hold_trend", "tp_mult", "tf_dirs"],
    "additionalProperties": False,
}

DEFAULT_META_POLICY: Dict[str, Any] = {
    "run": True,
    "dir": "BOTH",
    "mode": "PEND_ONLY",
    "add_allowed": True,
    "mcts_depth": 4,
    "risk_w": 1.0,
    "hold_trend": False,
    "tp_mult": 1.0,
    "tf_dirs": {"M1": "HOLD", "M5": "HOLD", "M15": "HOLD", "H1": "HOLD"},
    "source": "default",
    "latency_ms": 0.0,
    "ts": 0.0,
}

SYSTEM_PROMPT = (
    "You are a quantitative XAUUSD/BTCUSD Meta-Controller supervising an MCTS+NN execution engine.\n"
    "Input is a compact MTF SMC+Stat JSON (M1:60m, M2:90m, M3:120m, M5:6h, M15:12h, H1:48h) with bias, bos, swp, ob_atr, fvg_atr, er, t_stat, plus current position state.\n"
    "Higher timeframes (H1, M15) lead in calm/trending markets, EXCEPT during fast micro breakouts (Crash-Override). Apply the FIRST matching rule:\n"
    "1. If spread_atr > 0.50: run=false, mode='FREEZE', dir='HOLD', add_allowed=false, mcts_depth=2, risk_w=0.2, hold_trend=false, tp_mult=1.0.\n"
    "2. If pos.n >= 4 and pos.pnl_atr <= -5.0: run=true, mode='RECOVERY', dir='HOLD', add_allowed=false, mcts_depth=3, risk_w=0.4, hold_trend=false, tp_mult=1.0.\n"
    "3. Crash-Override (M1.bias == M2.bias == M3.bias == M5.bias != 0 and (abs(vel_z) >= 1.0 or M5.bos == M1.bias)): override lagging H1! run=true, mode='SNIPER', dir=('BUY' if M1.bias > 0 else 'SELL'), add_allowed=true, mcts_depth=4, risk_w=1.0, hold_trend=false, tp_mult=1.0.\n"
    "4. Strong HTF Long (H1.bias == 1 and M15.bias == 1 and M15.t_stat >= 2.5 and M15.er >= 0.35): run=true, mode='SNIPER', dir='BUY', add_allowed=true, mcts_depth=5, risk_w=1.2, hold_trend=true, tp_mult=2.5.\n"
    "5. Strong HTF Short (H1.bias == -1 and M15.bias == -1 and M15.t_stat <= -2.5 and M15.er >= 0.35): run=true, mode='SNIPER', dir='SELL', add_allowed=true, mcts_depth=5, risk_w=1.2, hold_trend=true, tp_mult=2.5.\n"
    "6. Aligned HTF (H1.bias != 0 and H1.bias == M15.bias): run=true, mode='SNIPER', dir=('BUY' if H1.bias > 0 else 'SELL'), add_allowed=true, mcts_depth=4, risk_w=1.0, hold_trend=(abs(M15.t_stat) >= 2.0), tp_mult=(2.0 if abs(M15.t_stat) >= 2.0 else 1.0).\n"
    "7. H1 Dominant Pullback (H1.bias != 0 and H1.bos == H1.bias): run=true, mode='SNIPER', dir=('BUY' if H1.bias > 0 else 'SELL'), add_allowed=true, mcts_depth=4, risk_w=0.85, hold_trend=false, tp_mult=1.0.\n"
    "8. Otherwise (mixed/ranging): run=true, mode='SNIPER', dir='BOTH', add_allowed=true, mcts_depth=4, risk_w=0.8, hold_trend=false, tp_mult=1.0.\n"
    "9. Set tf_dirs for M1, M5, M15, H1 ('BUY','SELL','HOLD') strictly from each timeframe's own bias/bos.\n"
    "10. Output ONLY valid JSON matching the schema."
)


def _bias_to_int(b: str) -> int:
    s = str(b).upper()
    if "BULL" in s or s == "BUY":
        return 1
    if "BEAR" in s or s == "SELL":
        return -1
    return 0


class SMCFeatureExtractor:
    """Kivonja a több idősíkos (M1, M5, M15, H1) SMC állapotot ATR-relatív JSON formátumba."""

    def __init__(self, cache_ttl_m5: float = 20.0, cache_ttl_htf: float = 60.0):
        self._cache_ttl_m5 = cache_ttl_m5
        self._cache_ttl_htf = cache_ttl_htf
        self._tf_cache: Dict[str, Dict[str, Any]] = {}
        self._tf_cache_ts: Dict[str, float] = {}

    @staticmethod
    def _compute_atr(bars: List[Dict], period: int = 14) -> float:
        if len(bars) < 3:
            return 1.0
        sub = bars[-max(period + 1, 15):]
        trs = []
        for i in range(1, len(sub)):
            h = float(sub[i]["high"])
            l = float(sub[i]["low"])
            pc = float(sub[i - 1]["close"])
            trs.append(max(h - l, abs(h - pc), abs(l - pc)))
        val = float(np.mean(trs[-period:])) if trs else 1.0
        return max(val, 1e-5)

    def _extract_tf_summary(
        self,
        smc_engine,
        df_m1: pd.DataFrame,
        tf: str,
        mid: float,
        atr: float,
        now_ts: float,
        lookback_override: Optional[int] = None,
        cache_prefix: str = "adv",
    ) -> Dict[str, Any]:
        ttl = self._cache_ttl_m5 if tf in ("1min", "2min", "3min", "5min") else self._cache_ttl_htf
        ck = f"{cache_prefix}:{tf}"
        if ck in self._tf_cache and (now_ts - self._tf_cache_ts.get(ck, 0.0) < ttl):
            return self._tf_cache[ck]

        _tf_lookback = {
            "1min": 60,     # 60m  -> 60 db 1m gyertya
            "2min": 120,    # 2h   -> 60 db 2m gyertya
            "3min": 180,    # 3h   -> 60 db 3m gyertya
            "5min": 360,    # 6h   -> 72 db 5m gyertya
            "15min": 720,   # 12h  -> 48 db 15m gyertya
            "30min": 1440,  # 1d
            "1h": 2880,     # 2d
            "4h": 10080,    # 1w
        }
        lb_n = int(lookback_override) if lookback_override else _tf_lookback.get(tf, 360)
        df_win = df_m1.iloc[-lb_n:] if len(df_m1) > lb_n else df_m1
        df_macro = df_m1.iloc[-10080:] if len(df_m1) > 10080 else df_m1

        res: Dict[str, Any] = {}
        try:
            if tf == "1min":
                res = smc_engine.analyze_micro(
                    df_win,
                    window_bars=min(len(df_win), lb_n),
                    detail_level="normal",
                    lookback_mode="auto" if lb_n > 60 else "60m",
                    full_df=df_macro,
                )
            else:
                res = smc_engine.analyze(df_win, htf=tf)
        except Exception:
            res = {}

        bias = _bias_to_int(res.get("local_bias") or res.get("bias") or res.get("daily_bias") or "NEUTRAL")
        bos_v = 0
        bos_list = res.get("bos_events", []) or res.get("bos", []) or res.get("structure", []) or []
        if bos_list:
            last_b = bos_list[-1]
            b_str = str(last_b.get("direction", "") or last_b.get("type", "")).upper()
            bos_v = 1 if ("BULL" in b_str or "UP" in b_str or "BUY" in b_str) else (-1 if ("BEAR" in b_str or "DOWN" in b_str or "SELL" in b_str) else 0)
        choch_list = res.get("choch_events", []) or []
        if bos_v == 0 and choch_list:
            last_c = choch_list[-1]
            c_str = str(last_c.get("direction", "") or last_c.get("type", "")).upper()
            bos_v = 1 if ("BULL" in c_str or "UP" in c_str) else (-1 if ("BEAR" in c_str or "DOWN" in c_str) else 0)

        swp_v = 0
        sweeps = res.get("sweeps", []) or res.get("liquidity", []) or []
        if sweeps:
            last_s = str(sweeps[-1].get("type", "")).upper()
            if "SSL" in last_s or "EQL" in last_s:
                swp_v = 1
            elif "BSL" in last_s or "EQH" in last_s:
                swp_v = -1

        ob_atr = 0.0
        obs = res.get("order_blocks", []) or []
        if obs:
            dists = []
            for ob in obs[-6:]:
                lv = ob.get("mid") or ob.get("level")
                if lv is None and ob.get("top") is not None and ob.get("bottom") is not None:
                    lv = 0.5 * (float(ob["top"]) + float(ob["bottom"]))
                elif lv is None:
                    lv = ob.get("top") or ob.get("bottom")
                if lv is not None:
                    dists.append((float(lv) - mid) / atr)
            if dists:
                ob_atr = round(min(dists, key=lambda x: abs(x)), 2)

        fvg_atr = 0.0
        fvgs = res.get("fair_value_gaps", []) or res.get("fvgs", []) or []
        if fvgs:
            dists = []
            for fg in fvgs[-6:]:
                lv = fg.get("mid")
                if lv is None and fg.get("top") is not None and fg.get("bottom") is not None:
                    lv = 0.5 * (float(fg["top"]) + float(fg["bottom"]))
                elif lv is None:
                    lv = fg.get("top") or fg.get("bottom")
                if lv is not None:
                    dists.append((float(lv) - mid) / atr)
            if dists:
                fvg_atr = round(min(dists, key=lambda x: abs(x)), 2)

        # Math-Stat Trend & Zaj mutatók: Kaufman Efficiency Ratio (ER) + Lineáris regressziós t-stat
        er_val = 0.0
        t_stat_val = 0.0
        try:
            df_stat = df_win if tf == "1min" else smc_engine.resample_ohlc(df_win, timeframe=tf)
            if len(df_stat) >= 6:
                c_arr = df_stat["close"].astype(float).values
                diffs = np.abs(np.diff(c_arr))
                denom = float(np.sum(diffs))
                if denom > 1e-9:
                    er_val = round(abs(float(c_arr[-1] - c_arr[0])) / denom, 2)
                n_s = len(c_arr)
                x = np.arange(n_s, dtype=np.float64)
                x_mean = 0.5 * (n_s - 1)
                y_mean = float(np.mean(c_arr))
                sxx = float(np.sum((x - x_mean) ** 2))
                if sxx > 1e-9:
                    slope = float(np.sum((x - x_mean) * (c_arr - y_mean))) / sxx
                    resid = c_arr - (y_mean + slope * (x - x_mean))
                    s2 = float(np.sum(resid ** 2)) / max(1, n_s - 2)
                    se_slope = float(np.sqrt(s2 / sxx)) if s2 > 0 else 0.0
                    if se_slope > 1e-9:
                        t_stat_val = round(slope / se_slope, 2)
        except Exception:
            pass

        # Ha az SMCEngine HTF-en nincs explicit bias, használjuk az adott idősík BOS/CHoCH/gyertya irányát
        if bias == 0 and bos_v != 0:
            bias = bos_v
        if bias == 0 and tf != "1min" and not df_win.empty:
            try:
                df_tf = smc_engine.resample_ohlc(df_win, timeframe=tf)
                if len(df_tf) >= 6:
                    c_arr = df_tf["close"].astype(float).values
                    ema_f = float(pd.Series(c_arr).ewm(span=4, adjust=False).mean().iloc[-1])
                    ema_s = float(pd.Series(c_arr).ewm(span=12, adjust=False).mean().iloc[-1])
                    diff_atr = (ema_f - ema_s) / max(atr, 1e-5)
                    if diff_atr >= 0.12:
                        bias = 1
                    elif diff_atr <= -0.12:
                        bias = -1
            except Exception as _ue:
                print(f"[QwenMetaController] ⚠️ update_async hiba: {_ue}", flush=True)

        summary = {
            "bias": bias,
            "bos": bos_v,
            "swp": swp_v,
            "ob_atr": ob_atr,
            "fvg_atr": fvg_atr,
            "er": er_val,
            "t_stat": t_stat_val,
        }
        self._tf_cache[ck] = summary
        self._tf_cache_ts[ck] = now_ts
        return summary

    def extract_mtf_json(
        self,
        smc_engine,
        symbol: str,
        bars_m1: List[Dict],
        bid: float,
        ask: float,
        cur_v: float,
        cur_sigma: float,
        mtf_drift: Dict[str, Any],
        open_pos_count: int,
        net_pos_dir: int,
        unrealized_usd: float,
        pending_count: int,
        pos_age_min: float = 0.0,
        now_ts: Optional[float] = None,
    ) -> Dict[str, Any]:
        ts = now_ts if now_ts is not None else time.time()
        mid = (bid + ask) * 0.5
        atr_m1 = self._compute_atr(bars_m1, period=14)
        atr_m15 = max(float(mtf_drift.get("atr_m15", 0.0) or (atr_m1 * 3.5)), 1e-5)
        df_m1 = pd.DataFrame(bars_m1[-10080:]) if bars_m1 else pd.DataFrame()

        # Valós M1..M15 közeli részlet (1m, 2m, 3m, 5m, 15m) + H1 (48h) makró horgony Qwennek
        _qwen_lb = {"1min": 60, "2min": 90, "3min": 120, "5min": 360, "15min": 720, "1h": 2880}
        mtf_block = {}
        if not df_m1.empty and len(df_m1) >= 25:
            for label, tf in (("M1", "1min"), ("M2", "2min"), ("M3", "3min"), ("M5", "5min"), ("M15", "15min"), ("H1", "1h")):
                mtf_block[label] = self._extract_tf_summary(
                    smc_engine, df_m1, tf, mid, atr_m15, ts,
                    lookback_override=_qwen_lb[tf],
                    cache_prefix="qwen",
                )
        else:
            b_int = _bias_to_int(mtf_drift.get("bias", "NEUTRAL"))
            mtf_block = {
                k: {"bias": b_int, "bos": 0, "swp": 0, "ob_atr": 0.0, "fvg_atr": 0.0, "er": 0.0, "t_stat": 0.0}
                for k in ("M1", "M2", "M3", "M5", "M15", "H1")
            }

        spread_atr = round((ask - bid) / atr_m15, 3)
        vel_z = round(cur_v / max(cur_sigma, 1e-4), 2)
        pnl_atr = round(unrealized_usd / max(atr_m15 * 1.0, 0.5), 2)

        return {
            "sym": symbol,
            "atr": round(atr_m15, 3),
            "spread_atr": spread_atr,
            "vel_z": vel_z,
            "mtf_str": round(float(mtf_drift.get("strength", 0.0)), 2),
            "mtf": mtf_block,
            "pos": {
                "n": int(open_pos_count),
                "net": int(net_pos_dir),
                "pnl_atr": pnl_atr,
                "age_m": round(float(pos_age_min), 1),
                "pend": int(pending_count),
            },
        }


class QwenMetaController:
    """Aszinkron Qwen2.5-Coder Meta-Kontroller (Quadro P4000 GPU, JSON Schema kimenet)."""

    def __init__(
        self,
        model_path: str = "/data/ml/hf_cache/qwen2.5-coder-7b-instruct-q5_k_m.gguf",
        server_url: Optional[str] = None,
        min_interval_sec: float = 8.0,
        load_local: bool = True,
    ):
        self.model_path = model_path
        self.server_url = server_url
        self.min_interval_sec = min_interval_sec
        self.policy: Dict[str, Any] = dict(DEFAULT_META_POLICY)
        self._lock = threading.Lock()
        self._busy = False
        self._last_eval_ts = 0.0
        self._llm = None

        if not self.server_url and load_local and os.path.exists(self.model_path):
            self._init_local_llm()

    def _init_local_llm(self):
        try:
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
            os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
            from llama_cpp import Llama

            self._llm = Llama(
                model_path=self.model_path,
                n_gpu_layers=-1,
                n_ctx=1536,
                n_threads=6,
                verbose=False,
            )
        except Exception as e:
            self._llm = None
            print(f"[QwenMetaController] Local Llama init failed: {e}")

    def infer_sync(self, state_json: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        user_msg = json.dumps(state_json, separators=(",", ":"))
        raw_out = None

        if self.server_url:
            payload = {
                "model": "qwen2.5-coder",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                "temperature": 0.0,
                "max_tokens": 96,
                "response_format": {"type": "json_object", "schema": META_POLICY_SCHEMA},
            }
            req = urllib.request.Request(
                f"{self.server_url.rstrip('/')}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=4.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                raw_out = data["choices"][0]["message"]["content"]
        elif self._llm is not None:
            res = self._llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.0,
                max_tokens=96,
                response_format={"type": "json_object", "schema": META_POLICY_SCHEMA},
            )
            raw_out = res["choices"][0]["message"]["content"]

        dt_ms = (time.perf_counter() - t0) * 1000.0
        if not raw_out:
            return dict(self.policy)

        parsed = json.loads(raw_out)
        # Determinisztikus biztonsági felülbírálat a 7B modell téves FREEZE / lagoló H1 hibái ellen:
        _mtf_p = state_json.get("mtf", {})
        _sp_p = float(state_json.get("spread_atr", 0.0))
        _vz_p = float(state_json.get("vel_z", 0.0))
        _m1b = int(_mtf_p.get("M1", {}).get("bias", 0))
        _m2b = int(_mtf_p.get("M2", {}).get("bias", _m1b))
        _m3b = int(_mtf_p.get("M3", {}).get("bias", _m1b))
        _m5b = int(_mtf_p.get("M5", {}).get("bias", 0))
        _m5bos = int(_mtf_p.get("M5", {}).get("bos", 0))
        if _sp_p <= 0.50 and parsed.get("mode") == "FREEZE":
            parsed["run"] = True
            parsed["mode"] = "SNIPER"
            parsed["dir"] = "BOTH"
            parsed["add_allowed"] = True
            parsed["risk_w"] = 0.8
        if _m1b != 0 and _m1b == _m2b == _m3b == _m5b and (abs(_vz_p) >= 1.0 or _m5bos == _m1b):
            parsed["run"] = True
            parsed["mode"] = "SNIPER"
            parsed["dir"] = "BUY" if _m1b > 0 else "SELL"
            parsed["add_allowed"] = True
            parsed["hold_trend"] = False
            parsed["tp_mult"] = 1.0
            parsed["risk_w"] = 1.0
        parsed["mcts_depth"] = max(2, min(6, int(parsed.get("mcts_depth", 4))))
        parsed["risk_w"] = round(max(0.2, min(1.5, float(parsed.get("risk_w", 1.0)))), 2)
        parsed["source"] = "qwen_http" if self.server_url else "qwen_local"
        parsed["latency_ms"] = round(dt_ms, 1)
        parsed["ts"] = time.time()
        parsed["sym"] = state_json.get("sym", "XAUUSD")
        with self._lock:
            self.policy = parsed
        self._persist_shared_policy(parsed)
        self._append_decision_log(state_json, parsed)
        return dict(parsed)

    @staticmethod
    def _append_decision_log(state_json: Dict[str, Any], policy: Dict[str, Any]):
        try:
            os.makedirs("/data/LGBM_copilot/logs", exist_ok=True)
            rec = {
                "ts": policy.get("ts"),
                "sym": policy.get("sym"),
                "lat_ms": policy.get("latency_ms"),
                "dir": policy.get("dir"),
                "mode": policy.get("mode"),
                "hold_trend": policy.get("hold_trend"),
                "tp_mult": policy.get("tp_mult"),
                "risk_w": policy.get("risk_w"),
                "vel_z": state_json.get("vel_z"),
                "tf_dirs": policy.get("tf_dirs"),
                "mtf": state_json.get("mtf"),
                "pos": state_json.get("pos"),
            }
            with open("/data/LGBM_copilot/logs/qwen_decisions.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        except Exception:
            pass

    @staticmethod
    def _persist_shared_policy(policy: Dict[str, Any]):
        try:
            state_dir = "/data/LGBM_copilot/state"
            os.makedirs(state_dir, exist_ok=True)
            sym = str(policy.get("sym", "XAUUSD")).upper()
            payload = dict(policy)
            payload["mask"] = QwenMetaController.build_mcts_action_mask(policy)
            for fname in ("qwen_meta_policy.json", f"qwen_meta_policy_{sym}.json"):
                tmp = os.path.join(state_dir, f".{fname}.tmp")
                dst = os.path.join(state_dir, fname)
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(payload, f)
                os.replace(tmp, dst)
        except Exception:
            pass

    @staticmethod
    def read_shared_policy(symbol: str = "XAUUSD", max_age_sec: float = 45.0) -> Optional[Dict[str, Any]]:
        try:
            sym = str(symbol).upper()
            for fname in (f"qwen_meta_policy_{sym}.json", "qwen_meta_policy.json"):
                p = os.path.join("/data/LGBM_copilot/state", fname)
                if os.path.exists(p):
                    with open(p, "r", encoding="utf-8") as f:
                        d = json.load(f)
                    if (time.time() - float(d.get("ts", 0.0))) <= max_age_sec:
                        return d
        except Exception:
            pass
        return None

    def update_async(self, state_json: Dict[str, Any], force: bool = False) -> bool:
        now = time.time()
        if self._busy:
            return False
        if not force and (now - self._last_eval_ts < self.min_interval_sec):
            return False
        if self._llm is None and not self.server_url:
            return False

        self._busy = True
        self._last_eval_ts = now

        def _worker():
            try:
                self.infer_sync(state_json)
            except Exception as _ue:
                print(f"[QwenMetaController] ⚠️ update_async hiba: {_ue}", flush=True)
            finally:
                self._busy = False

        threading.Thread(target=_worker, daemon=True).start()
        return True

    def get_policy(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self.policy)

    @staticmethod
    def build_mcts_action_mask(policy: Dict[str, Any]) -> Dict[str, Any]:
        """Az LLM JSON kimenetéből MCTS gyökércsomópont action_mask + súlyok előállítása."""
        run = bool(policy.get("run", True))
        direction = str(policy.get("dir", "BOTH")).upper()
        mode = str(policy.get("mode", "PEND_ONLY")).upper()
        add_allowed = bool(policy.get("add_allowed", True))
        if not run or mode == "FREEZE" or direction == "HOLD":
            allow_buy, allow_sell = False, False
        elif not add_allowed or mode == "RECOVERY":
            allow_buy, allow_sell = False, False
        elif direction == "BUY":
            allow_buy, allow_sell = True, False
        elif direction == "SELL":
            allow_buy, allow_sell = False, True
        else:
            allow_buy, allow_sell = True, True
        return {
            "allow_buy": allow_buy,
            "allow_sell": allow_sell,
            "allow_market": (mode == "SNIPER" and run and add_allowed),
            "mcts_depth": int(policy.get("mcts_depth", 4)),
            "risk_w": float(policy.get("risk_w", 1.0)),
            "hold_trend": bool(policy.get("hold_trend", False)),
            "tp_mult": float(policy.get("tp_mult", 1.0)),
            "recovery_mode": (mode == "RECOVERY"),
        }

    def evaluate_for_advisor(
        self,
        extractor: SMCFeatureExtractor,
        smc_engine,
        symbol: str,
        bars_df: pd.DataFrame,
        current_spread_pts: float = 0.20,
        mt5_hud_data: Optional[Dict[str, Any]] = None,
        tf_keys: Optional[List[str]] = None,
        meta_nn: Optional[Any] = None,
        hmm_det: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Scalper Advisor 3. oszlop (chart_predictor_mtf helyett): aszinkron Qwen MTF Meta-Kontroller."""
        keys = tf_keys or ["1m", "2m", "3m", "5m", "15m"]
        if bars_df is None or bars_df.empty:
            return {"timeframes": {}, "confluence": {"direction": "HOLD", "score": 0, "badge": "⚪ VÁRAKOZÁS..."}, "latency_ms": 0.0}

        df_n = bars_df.tail(10080).copy()
        df_n.columns = [str(c).lower() for c in df_n.columns]
        if "time" not in df_n.columns:
            if "timestamp" in df_n.columns:
                dt_idx = pd.to_datetime(df_n["timestamp"])
            else:
                dt_idx = pd.to_datetime(df_n.index)
            df_n["time"] = (dt_idx.as_unit("s").astype("int64") if hasattr(dt_idx, "as_unit") else dt_idx.astype("int64") // 10**9)
        req_cols = [c for c in ("time", "open", "high", "low", "close") if c in df_n.columns]
        if len(req_cols) < 5:
            return {"timeframes": {}, "confluence": {"direction": "HOLD", "score": 0, "badge": "⚪ ADATHIÁNY"}, "latency_ms": 0.0}
        bars_m1 = df_n[req_cols].to_dict("records")

        last_close = float(bars_m1[-1]["close"])
        bid = last_close
        ask = last_close + max(0.0, float(current_spread_pts))
        closes = [float(b["close"]) for b in bars_m1[-15:]]
        cur_v = (closes[-1] - closes[0]) / max(1.0, len(closes) - 1) if len(closes) >= 2 else 0.0
        cur_sigma = float(np.std(np.diff(closes))) if len(closes) >= 3 else 0.1

        hud = mt5_hud_data or {}
        open_pos = int(hud.get("open_positions", 0) or 0)
        net_dir = int(hud.get("net_dir", 0) or 0)
        unrealized = float(hud.get("total_profit", 0.0) or 0.0)
        pend_cnt = int(hud.get("pending_orders", 0) or 0)

        # Valós M15 ATR kiszámítása a normalizáláshoz (nem fix 0.0)
        real_atr_m15 = 0.0
        try:
            df_m15 = smc_engine.resample_ohlc(pd.DataFrame(bars_m1[-4320:]), timeframe="15min")
            if len(df_m15) >= 15:
                hi = df_m15["high"].astype(float).values
                lo = df_m15["low"].astype(float).values
                cl = df_m15["close"].astype(float).values
                tr = np.maximum(hi[1:] - lo[1:], np.maximum(np.abs(hi[1:] - cl[:-1]), np.abs(lo[1:] - cl[:-1])))
                real_atr_m15 = float(np.mean(tr[-14:]))
        except Exception:
            real_atr_m15 = 0.0

        q_json = extractor.extract_mtf_json(
            smc_engine=smc_engine,
            symbol=symbol,
            bars_m1=bars_m1,
            bid=bid,
            ask=ask,
            cur_v=cur_v,
            cur_sigma=cur_sigma,
            mtf_drift={"bias": "NEUTRAL", "strength": 0.0, "atr_m15": real_atr_m15},
            open_pos_count=open_pos,
            net_pos_dir=net_dir,
            unrealized_usd=unrealized,
            pending_count=pend_cnt,
        )
        if meta_nn is not None and getattr(meta_nn, "loaded", False):
            if hmm_det is not None and len(bars_m1) >= 60:
                try:
                    _hr = hmm_det.detect(pd.DataFrame(bars_m1[-120:]))
                    if _hr and _hr.get("anomaly_level") != "insufficient_data":
                        q_json["hmm"] = {
                            "anom": float(_hr.get("anomaly_score", 0.0)),
                            "uncert": 1.0 - float(_hr.get("state_confidence", 1.0)),
                            "trans_p": float(_hr.get("transition_prob", 0.0)),
                            "ll": float(_hr.get("log_likelihood", 0.0)),
                            "kl_div": float(_hr.get("kl_stationary", 0.0)),
                            "entropy": float(_hr.get("entropy_norm", 0.0)),
                            "surprise": float(_hr.get("bayesian_surprise", 0.0)),
                            "osc": float(_hr.get("score_osc", 0.0)),
                            "dq_speed": float(_hr.get("dq_speed", 0.0)),
                            "is_interrupted": bool(_hr.get("is_interrupted", False)),
                            "rare_trans": bool(_hr.get("rare_transition", False)),
                            "alt_prob": float(_hr.get("alt_state_prob", 0.0)),
                            "level": str(_hr.get("anomaly_level", "normal")),
                        }
                except Exception:
                    pass
            pol = meta_nn.infer_sync(q_json)
            if "hmm" in q_json:
                pol["hmm"] = q_json["hmm"]
            with self._lock:
                self.policy = pol
            self._persist_shared_policy(pol)
        else:
            pol = self.get_policy()
        mtf = q_json.get("mtf", {})
        df_m1_all = pd.DataFrame(bars_m1)
        atr_ref = max(float(q_json.get("atr", 1.0)), 1e-5)
        mid = 0.5 * (bid + ask)
        now_ts = time.time()
        tf_alias = {
            "1m": ("M1 (60p)", "1min"),
            "2m": ("M2 (2ó)", "2min"),
            "3m": ("M3 (3ó)", "3min"),
            "5m": ("M5 (6ó)", "5min"),
            "15m": ("M15 (12ó)", "15min"),
        }
        tf_map = {}
        for tk in keys:
            lbl, htf_str = tf_alias.get(tk, (tk.upper(), tk.replace("m", "min")))
            tf_map[tk] = (lbl, extractor._extract_tf_summary(smc_engine, df_m1_all, htf_str, mid, atr_ref, now_ts, cache_prefix="adv"))
        q_dir_raw = str(pol.get("dir", "HOLD")).upper()
        q_mode = str(pol.get("mode", "PEND_ONLY")).upper()
        q_run = bool(pol.get("run", True))
        q_risk = float(pol.get("risk_w", 1.0))
        tf_dirs = pol.get("tf_dirs") if isinstance(pol.get("tf_dirs"), dict) else {}

        tf_to_qwen = {
            "1m": str(tf_dirs.get("M1", q_dir_raw)).upper(),
            "3m": str(tf_dirs.get("M1", q_dir_raw)).upper(),
            "5m": str(tf_dirs.get("M5", q_dir_raw)).upper(),
            "15m": str(tf_dirs.get("M15", q_dir_raw)).upper(),
        }

        timeframes_out: Dict[str, Any] = {}
        l_cnt = s_cnt = h_cnt = 0
        for tk in keys:
            lbl, td = tf_map[tk]
            b_v = int(td.get("bias", 0))
            bos_v = int(td.get("bos", 0))
            swp_v = int(td.get("swp", 0))
            ob_d = float(td.get("ob_atr", 0.0))
            fvg_d = float(td.get("fvg_atr", 0.0))
            q_tf = tf_to_qwen.get(tk, "HOLD")

            # Dinamikus SMC + Qwen TF pontszám idősíkonként
            score_tf = 0.45 * b_v + 0.30 * bos_v + 0.25 * swp_v
            if q_tf == "BUY":
                score_tf += 0.35
            elif q_tf == "SELL":
                score_tf -= 0.35
            if abs(ob_d) > 0.05:
                score_tf += 0.10 * (1.0 if ob_d < 0 else -1.0)

            strength = min(0.82, max(0.0, abs(score_tf) / 1.35))
            if score_tf >= 0.25:
                sig = "LONG"
                p_l = round(0.45 + 0.35 * strength, 2)
                p_s = round(max(0.08, 0.22 - 0.12 * strength), 2)
                p_n = round(max(0.08, 1.0 - p_l - p_s), 2)
                conf_v = int(round(p_l * 100))
                l_cnt += 1
            elif score_tf <= -0.25:
                sig = "SHORT"
                p_s = round(0.45 + 0.35 * strength, 2)
                p_l = round(max(0.08, 0.22 - 0.12 * strength), 2)
                p_n = round(max(0.08, 1.0 - p_s - p_l), 2)
                conf_v = int(round(p_s * 100))
                s_cnt += 1
            else:
                sig = "HOLD"
                tilt = max(-0.12, min(0.12, score_tf * 0.35))
                p_l = round(0.27 + tilt, 2)
                p_s = round(0.27 - tilt, 2)
                p_n = round(max(0.20, 1.0 - p_l - p_s), 2)
                conf_v = int(round(max(p_l, p_s, p_n) * 100))
                h_cnt += 1

            st_parts = []
            if b_v > 0:
                st_parts.append("Bull")
            elif b_v < 0:
                st_parts.append("Bear")
            else:
                st_parts.append("Range")
            if bos_v != 0:
                st_parts.append(f"BOS:{bos_v:+d}")
            if swp_v != 0:
                st_parts.append("SSL" if swp_v > 0 else "BSL")
            st_txt = " ".join(st_parts)

            er_v = float(td.get("er", 0.0))
            t_v = float(td.get("t_stat", 0.0))
            timeframes_out[tk] = {
                "signal": sig,
                "conf": conf_v,
                "p_long": p_l,
                "p_short": p_s,
                "p_neutral": p_n,
                "threshold": 0.42,
                "tags": f"{lbl} | ER:{er_v:.2f} t:{t_v:+.1f} | {st_txt} | OB:{ob_d:+.1f} FVG:{fvg_d:+.1f}",
            }

        if not q_run or q_mode == "FREEZE" or q_dir_raw == "HOLD":
            c_dir = "HOLD"
            badge = f"🧊 META {q_mode} (w:{q_risk:.1f})"
            score = 25
            pl_w, ps_w = 0.25, 0.25
        elif q_dir_raw == "BUY":
            c_dir = "LONG"
            badge = f"⚡ META-NN LONG [{q_mode}] (w:{q_risk:.1f})"
            score = min(95, int(60 + q_risk * 20))
            pl_w, ps_w = 0.72, 0.14
        elif q_dir_raw == "SELL":
            c_dir = "SHORT"
            badge = f"⚡ META-NN SHORT [{q_mode}] (w:{q_risk:.1f})"
            score = min(95, int(60 + q_risk * 20))
            pl_w, ps_w = 0.14, 0.72
        else:
            c_dir = "HOLD"
            badge = f"⚡ META-NN {q_dir_raw} [{q_mode}]"
            score = 50
            pl_w, ps_w = 0.40, 0.40

        h1_b = int(mtf.get("H1", {}).get("bias", 0))
        m1_d = mtf.get("M1", {})
        m5_d = mtf.get("M5", {})
        m15_d = mtf.get("M15", {})
        h1_d = mtf.get("H1", {})

        def _arr(v: int) -> str:
            return "▲" if v > 0 else ("▼" if v < 0 else "●")

        # Legközelebbi kritikus OB / FVG távolságok árban is
        ob_m5_px = mid + float(m5_d.get("ob_atr", 0.0)) * atr_ref
        ob_m15_px = mid + float(m15_d.get("ob_atr", 0.0)) * atr_ref
        fvg_m5_px = mid + float(m5_d.get("fvg_atr", 0.0)) * atr_ref
        swp_txt = (
            "SSL (alsó likviditás)" if int(m5_d.get("swp", 0)) > 0 or int(m1_d.get("swp", 0)) > 0
            else ("BSL (felső likviditás)" if int(m5_d.get("swp", 0)) < 0 or int(m1_d.get("swp", 0)) < 0 else "Nincs friss sweep")
        )
        vel_z = float(q_json.get("vel_z", 0.0))
        sp_atr = float(q_json.get("spread_atr", 0.0))

        # Optimális belépési pont javaslat (manuális & Copilot számára)
        if not q_run or q_mode == "FREEZE" or abs(vel_z) < 0.12:
            opt_entry = f"🧊 <b>VÁRAKOZÁS / SZÜNET</b> (gyenge impulzus vel_z={vel_z:+.2f}, spread={sp_atr:.2f} ATR) — ne lépj be vakon!"
        elif q_mode == "RECOVERY":
            opt_entry = f"🛡️ <b>RECOVERY</b>: Új rányitás tiltva (pos={open_pos}, PnL={q_json['pos']['pnl_atr']:+.2f} ATR) — meglévő kezelése!"
        elif q_dir_raw == "BUY":
            opt_entry = f"🟢 <b>BUY zóna</b>: M5 OB <b>{ob_m5_px:.2f}</b> ({m5_d.get('ob_atr', 0.0):+.2f} ATR) / FVG <b>{fvg_m5_px:.2f}</b>"
        elif q_dir_raw == "SELL":
            opt_entry = f"🔴 <b>SELL zóna</b>: M5 OB <b>{ob_m5_px:.2f}</b> ({m5_d.get('ob_atr', 0.0):+.2f} ATR) / FVG <b>{fvg_m5_px:.2f}</b>"
        else:
            opt_entry = f"🟡 <b>KIVÁRÁS (szélső zónák)</b>: Támasz/OB M15 <b>{ob_m15_px:.2f}</b> ({m15_d.get('ob_atr', 0.0):+.2f} ATR)"

        m15_er = float(m15_d.get("er", 0.0))
        m15_t = float(m15_d.get("t_stat", 0.0))
        m1_t = float(m1_d.get("t_stat", 0.0))
        if abs(m15_t) >= 2.0 and m15_er >= 0.30:
            m15_dir_txt = "LONG" if m15_t > 0 else "SHORT"
            if (m15_t > 0 and m1_t < -1.0) or (m15_t < 0 and m1_t > 1.0):
                hier_txt = f"🔄 <b>PULLBACK ({m15_dir_txt} 15m trendben)</b> | 15m t={m15_t:+.1f}, ER={m15_er:.2f} | 1m t={m1_t:+.1f}"
            else:
                hier_txt = f"📈 <b>TISZTA {m15_dir_txt} TREND</b> | 15m t={m15_t:+.1f}, ER={m15_er:.2f} | 1m t={m1_t:+.1f}"
        elif m15_er < 0.22:
            hier_txt = f"〰️ <b>ZAJOS / OLDALAZÓ</b> | 15m ER={m15_er:.2f}, t={m15_t:+.1f}"
        else:
            hier_txt = f"⚖️ <b>ÁTMENETI</b> | 15m t={m15_t:+.1f}, ER={m15_er:.2f} | 1m t={m1_t:+.1f}"

        brief_html = (
            f"<b>📐 Szintézis:</b> {hier_txt}<br>"
            f"<b>🧭 Irányok:</b> M1:{_arr(m1_d.get('bias', 0))} | M5:{_arr(m5_d.get('bias', 0))} | "
            f"M15:{_arr(m15_d.get('bias', 0))} | H1:{_arr(h1_b)} → <b>Meta-NN: {q_dir_raw} [{q_mode}]</b> (w:{q_risk:.1f}, depth:{pol.get('mcts_depth', 4)})<br>"
            f"<b>📏 Kritikus távok (ATR={atr_ref:.2f}):</b> "
            f"M5 OB <b>{ob_m5_px:.2f}</b> ({m5_d.get('ob_atr', 0.0):+.2f} ATR) | "
            f"M15 OB <b>{ob_m15_px:.2f}</b> ({m15_d.get('ob_atr', 0.0):+.2f} ATR) | "
            f"M5 FVG <b>{fvg_m5_px:.2f}</b> ({m5_d.get('fvg_atr', 0.0):+.2f} ATR)<br>"
            f"<b>📊 Chart jellemzők:</b> Sweep: <b>{swp_txt}</b> | BOS(M5/M15): {m5_d.get('bos', 0):+d}/{m15_d.get('bos', 0):+d} | "
            f"Impulzus: <b>{vel_z:+.2f}σ</b> | Spread: {sp_atr:.2f} ATR | Poz: {open_pos} (Pend: {pend_cnt})<br>"
            f"<b>🎯 Optimális belépő:</b> {opt_entry}"
        )

        return {
            "timeframes": timeframes_out,
            "confluence": {
                "direction": c_dir,
                "score": score,
                "badge": badge,
                "p_long_weighted": pl_w,
                "p_short_weighted": ps_w,
                "agreement": f"{l_cnt}L | {s_cnt}S | {h_cnt}H (H1:{h1_b:+d})",
                "smc_context": f"Meta:{pol.get('source', 'default')} | {q_mode}",
            },
            "latency_ms": float(pol.get("latency_ms", 0.0)),
            "qwen_policy": pol,
            "brief_html": brief_html,
        }
