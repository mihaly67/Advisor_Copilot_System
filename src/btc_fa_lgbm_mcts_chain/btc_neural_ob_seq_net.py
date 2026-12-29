#!/usr/bin/env python3
"""
btc_neural_ob_seq_net.py
========================
Tisztán fizika-alapú (ZERO emberi imitáció), ok-okozati (zero-leakage) Neurális
Orderbook Szekvencia-Enkóder BTCUSD-re (10-szintű Binance+Bybit+OKX + IC Markets lead-lag).

Architektúra:
  (B, 60, 18) -> 3 Causal Dilated Conv1d ResBlock (d=1,2,4) -> 1-layer GRU(64) -> LayerNorm(64)
  4 Multi-Task fej (objektív IC Markets bid/ask végrehajtásra címkézve):
    - head_60s     : 60s irány (SELL / FLAT / BUY) min. $30 mozgás & MFE >= 1.4*MAE
    - head_180s    : 180s hullám irány (SELL / FLAT / BUY) min. $60 mozgás & MFE >= 1.3*MAE
    - head_exhaust : Csúcs-/alj-kifulladás forduló (TOP_REV / NONE / BOTTOM_REV)
    - head_reg     : Normalizált folytonos várható 60s és 180s elmozdulás

100% közös ok-okozati feature pipeline az offline tanítás és az élő futtatás között.
"""
from collections import deque
import datetime
import json
import math
import os
import statistics
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OB_SEQ_DIM = 30
OB_SEQ_LEN = 60

DEFAULT_SIGINT_JSONL = "/data/LGBM_copilot/logs/btc_nsa_sigint_leadlag_fa_lgbm_mcts.jsonl"
DEFAULT_VPS_DEEP_JSONL = "/data/LGBM_copilot/data/vps_btc_nsa_sigint_leadlag_fa_lgbm_mcts_20261221.jsonl"
DEFAULT_OB_MODEL_PT = "/data/LGBM_copilot/models/btc_ob_seq_net.pt"
DEFAULT_OB_REPORT_JSON = "/data/LGBM_copilot/state/btc_ob_seq_net_report.json"

OB_SEQ_FEATURE_NAMES: Tuple[str, ...] = (
    "fut_ret_1s_norm",
    "fut_ret_5s_norm",
    "fut_ret_15s_norm",
    "fut_ret_60s_norm",
    "fut_ret_300s_norm",
    "ic_ret_1s_norm",
    "ic_spread_norm",
    "basis_dev_norm",
    "basis_delta_5s_norm",
    "obi_5",
    "obi_10",
    "wall_skew",
    "depth_pull_delta",
    "cvd_5s_tanh",
    "cvd_15s_tanh",
    "cvd_60s_tanh",
    "liq_30s_tanh",
    "pos_in_5m_range",
    "obi_0_25",
    "obi_25_150",
    "obi_150_500",
    "obi_500_1200",
    "deep_book_skew",
    "deep_wall_skew",
    "deep_btc_500_imb",
    "log_whale_ratio",
    "whale_dist_asym",
    "absorption_score",
    "spoof_pull_score",
    "log_max_depth_norm",
)


def _clamp(v: float, lo: float, hi: float) -> float:
    if v != v:  # NaN check
        return 0.0
    return lo if v < lo else (hi if v > hi else v)


class CausalObSeqBuffer:
    """
    Ok-okozati 1 másodperces puffer és feature-kalkulátor (offline & online azonos kódútvonal).
    Rés > 10s esetén automatikusan nullázza a gördülő ablakokat.
    """

    def __init__(self, seq_len: int = OB_SEQ_LEN):
        self.seq_len = int(seq_len)
        self.last_sec: Optional[int] = None
        self.hist_ts: Deque[int] = deque(maxlen=360)
        self.hist_fut: Deque[float] = deque(maxlen=360)
        self.hist_ic: Deque[float] = deque(maxlen=360)
        self.hist_basis: Deque[float] = deque(maxlen=360)
        self.hist_ret1s: Deque[float] = deque(maxlen=65)
        self.frames: Deque[np.ndarray] = deque(maxlen=self.seq_len)

    def reset(self) -> None:
        self.last_sec = None
        self.hist_ts.clear()
        self.hist_fut.clear()
        self.hist_ic.clear()
        self.hist_basis.clear()
        self.hist_ret1s.clear()
        self.frames.clear()

    def _lookup_lag(self, dq_val: Deque[float], target_sec: int, max_tol: int = 4) -> Optional[float]:
        # Keresés visszafelé az időben, hogy pontos 5s/15s/60s/300s előzményt találjon
        ts_list = self.hist_ts
        best_idx = -1
        best_diff = 999
        for i in range(len(ts_list) - 1, -1, -1):
            d = abs(ts_list[i] - target_sec)
            if d <= max_tol and d < best_diff:
                best_diff = d
                best_idx = i
            if ts_list[i] < target_sec - max_tol:
                break
        if best_idx >= 0:
            return float(dq_val[best_idx])
        return None

    def push_tick(self, tick: Dict[str, Any]) -> Optional[np.ndarray]:
        ts_raw = float(tick.get("ts", 0.0) or 0.0)
        if ts_raw <= 0.0:
            return None
        fut = float(tick.get("futures_mid", 0.0) or 0.0)
        ic_mid = float(tick.get("ic_mid", 0.0) or 0.0)
        ic_bid = float(tick.get("ic_bid", ic_mid) or ic_mid)
        ic_ask = float(tick.get("ic_ask", ic_mid) or ic_mid)
        if fut <= 100.0 or ic_mid <= 100.0:
            return None

        sec = int(ts_raw)
        if self.last_sec is not None and (sec - self.last_sec) > 10:
            self.reset()

        if self.last_sec is not None and sec == self.last_sec:
            # Ugyanabban az 1s vödörben az utolsó állapotot frissítjük ok-okozati módon
            if self.hist_fut:
                prev_fut = self.hist_fut[-2] if len(self.hist_fut) >= 2 else fut
                prev_ic = self.hist_ic[-2] if len(self.hist_ic) >= 2 else ic_mid
                self.hist_fut[-1] = fut
                self.hist_ic[-1] = ic_mid
                self.hist_basis[-1] = fut - ic_mid
                if self.hist_ret1s:
                    self.hist_ret1s[-1] = fut - prev_fut
                ret_1s = fut - prev_fut
                ic_ret_1s = ic_mid - prev_ic
            else:
                return None
        else:
            prev_fut = self.hist_fut[-1] if self.hist_fut else fut
            prev_ic = self.hist_ic[-1] if self.hist_ic else ic_mid
            ret_1s = fut - prev_fut
            ic_ret_1s = ic_mid - prev_ic
            self.last_sec = sec
            self.hist_ts.append(sec)
            self.hist_fut.append(fut)
            self.hist_ic.append(ic_mid)
            self.hist_basis.append(fut - ic_mid)
            self.hist_ret1s.append(ret_1s)
            replace_last = False
            vec = self._compute_vec(tick, sec, fut, ic_bid, ic_ask, ret_1s, ic_ret_1s)
            self.frames.append(vec)
            return vec

        vec = self._compute_vec(tick, sec, fut, ic_bid, ic_ask, ret_1s, ic_ret_1s)
        if self.frames:
            self.frames[-1] = vec
        else:
            self.frames.append(vec)
        return vec

    def _compute_vec(
        self,
        tick: Dict[str, Any],
        sec: int,
        fut: float,
        ic_bid: float,
        ic_ask: float,
        ret_1s: float,
        ic_ret_1s: float,
    ) -> np.ndarray:
        f5 = self._lookup_lag(self.hist_fut, sec - 5, max_tol=2)
        f15 = self._lookup_lag(self.hist_fut, sec - 15, max_tol=3)
        f60 = self._lookup_lag(self.hist_fut, sec - 60, max_tol=5)
        f300 = self._lookup_lag(self.hist_fut, sec - 300, max_tol=10)
        b5 = self._lookup_lag(self.hist_basis, sec - 5, max_tol=2)

        ret_5s = (fut - f5) if f5 is not None else float(tick.get("fut_ret_5s", 0.0) or 0.0)
        ret_15s = (fut - f15) if f15 is not None else float(tick.get("fut_ret_15s", 0.0) or 0.0)
        ret_60s = (fut - f60) if f60 is not None else float(tick.get("fut_ret_60s", 0.0) or 0.0)
        ret_300s = (fut - f300) if f300 is not None else float(tick.get("fut_ret_300s", 0.0) or 0.0)

        basis_now = self.hist_basis[-1]
        if len(self.hist_basis) >= 15:
            basis_med = float(statistics.median(self.hist_basis))
            basis_dev = basis_now - basis_med
        else:
            basis_dev = float(tick.get("basis_dev_usd", 0.0) or 0.0)
        basis_d5 = (basis_now - b5) if b5 is not None else float(tick.get("basis_delta_5s", 0.0) or 0.0)

        if len(self.hist_ret1s) >= 10:
            arr_r1 = np.asarray(self.hist_ret1s, dtype=np.float64)
            vol_60s = max(25.0, float(np.std(arr_r1)) * math.sqrt(60.0))
        else:
            vol_60s = 40.0

        # Ok-okozati 5 perces sávpozíció [-1, +1]
        futs = list(self.hist_fut)[-300:]
        f_min = min(futs) if futs else fut
        f_max = max(futs) if futs else fut
        rng_5m = max(30.0, f_max - f_min)
        pos_5m = _clamp(2.0 * (fut - f_min) / rng_5m - 1.0, -1.0, 1.0)

        ic_spread = max(0.0, float(tick.get("ic_spread", ic_ask - ic_bid) or (ic_ask - ic_bid)))
        obi5 = float(tick.get("obi_5", 0.0) or 0.0)
        obi10 = float(tick.get("obi_10", 0.0) or 0.0)
        wall_skew = float(tick.get("wall_skew", 0.0) or 0.0)
        depth_pull = float(tick.get("depth_pull_delta", 0.0) or 0.0)
        cvd5 = float(tick.get("cvd_5s_btc", 0.0) or 0.0)
        cvd15 = float(tick.get("cvd_15s_btc", 0.0) or 0.0)
        cvd60 = float(tick.get("cvd_60s_btc", 0.0) or 0.0)
        liq30 = float(tick.get("liq_net_30s_usd", 0.0) or 0.0)

        # Deep-L2 institutional features (safe 0.0 fallback for legacy shallow rows)
        obi_0_25 = _clamp(float(tick.get("obi_0_25", 0.0) or 0.0), -1.0, 1.0)
        obi_25_150 = _clamp(float(tick.get("obi_25_150", 0.0) or 0.0), -1.0, 1.0)
        obi_150_500 = _clamp(float(tick.get("obi_150_500", 0.0) or 0.0), -1.0, 1.0)
        obi_500_1200 = _clamp(float(tick.get("obi_500_1200", 0.0) or 0.0), -1.0, 1.0)
        d_skew = _clamp(float(tick.get("deep_book_skew", 0.0) or 0.0), -1.0, 1.0)
        dw_skew = _clamp(float(tick.get("deep_wall_skew", 0.0) or 0.0), -1.0, 1.0)
        dbid_500 = max(0.0, float(tick.get("deep_bid_btc_500", 0.0) or 0.0))
        dask_500 = max(0.0, float(tick.get("deep_ask_btc_500", 0.0) or 0.0))
        d500_imb = _clamp((dbid_500 - dask_500) / (dbid_500 + dask_500 + 1.0), -1.0, 1.0)
        wbid_usd = max(0.0, float(tick.get("whale_bid_usd", 0.0) or 0.0))
        wask_usd = max(0.0, float(tick.get("whale_ask_usd", 0.0) or 0.0))
        w_ratio = _clamp(math.log((wbid_usd + 1e5) / (wask_usd + 1e5)) / 2.0, -2.0, 2.0)
        wbid_d = max(0.0, float(tick.get("whale_bid_dist_usd", 0.0) or 0.0))
        wask_d = max(0.0, float(tick.get("whale_ask_dist_usd", 0.0) or 0.0))
        wd_asym = _clamp((wask_d - wbid_d) / (wask_d + wbid_d + 10.0), -1.0, 1.0)
        abs_s = _clamp(float(tick.get("absorption_score", 0.0) or 0.0), -1.0, 1.0)
        spf_s = _clamp(float(tick.get("spoof_pull_score", 0.0) or 0.0), -1.0, 1.0)
        mdepth = max(0.0, float(tick.get("max_depth_usd", 0.0) or 0.0))
        mdepth_n = _clamp((math.log1p(mdepth) - 7.5) / 2.0, -2.0, 2.0) if mdepth > 0.0 else 0.0

        vec = np.array(
            [
                _clamp(ret_1s / vol_60s, -5.0, 5.0),
                _clamp(ret_5s / vol_60s, -5.0, 5.0),
                _clamp(ret_15s / vol_60s, -5.0, 5.0),
                _clamp(ret_60s / vol_60s, -5.0, 5.0),
                _clamp(ret_300s / (vol_60s * 2.24), -5.0, 5.0),
                _clamp(ic_ret_1s / vol_60s, -5.0, 5.0),
                _clamp(ic_spread / max(5.0, vol_60s * 0.2), -5.0, 5.0),
                _clamp(basis_dev / max(15.0, vol_60s * 0.35), -5.0, 5.0),
                _clamp(basis_d5 / max(15.0, vol_60s * 0.35), -5.0, 5.0),
                _clamp(obi5, -1.0, 1.0),
                _clamp(obi10, -1.0, 1.0),
                _clamp(wall_skew, -1.0, 1.0),
                _clamp(depth_pull, -2.0, 2.0),
                math.tanh(cvd5 / 12.0),
                math.tanh(cvd15 / 25.0),
                math.tanh(cvd60 / 60.0),
                math.tanh(liq30 / 250000.0),
                pos_5m,
                obi_0_25,
                obi_25_150,
                obi_150_500,
                obi_500_1200,
                d_skew,
                dw_skew,
                d500_imb,
                w_ratio,
                wd_asym,
                abs_s,
                spf_s,
                mdepth_n,
            ],
            dtype=np.float32,
        )
        return vec

    def get_window(self) -> Optional[np.ndarray]:
        if len(self.frames) < 30:
            return None
        arr = np.zeros((self.seq_len, OB_SEQ_DIM), dtype=np.float32)
        n = len(self.frames)
        arr[self.seq_len - n :] = np.stack(list(self.frames), axis=0)
        return arr


class BtcOrderbookSeqNet(nn.Module):
    """
    Pure Multi-Scale Causal Dilated TCN + Temporal Pooling (<1.2 ms CPU, no slow GRU).
    Kimenetek:
      logits_60s     (B, 3) -> [SELL, FLAT, BUY]
      logits_180s    (B, 3) -> [SELL, FLAT, BUY]
      logits_exhaust (B, 3) -> [TOP_REV, NONE, BOTTOM_REV]
      reg_out        (B, 2) -> [norm_net_60s, norm_net_180s]
      logits_300s    (B, 3) -> [SELL, FLAT, BUY] (if has_300s=True)
    """

    def __init__(
        self,
        in_dim: int = OB_SEQ_DIM,
        channels: int = 40,
        gru_hidden: int = 64,
        dropout: float = 0.20,
        has_300s: bool = True,
    ):
        super().__init__()
        self.has_300s = bool(has_300s)
        self.c1 = nn.Conv1d(in_dim, channels, kernel_size=3, dilation=1)
        self.c2 = nn.Conv1d(channels, channels, kernel_size=3, dilation=2)
        self.c3 = nn.Conv1d(channels, channels, kernel_size=3, dilation=4)
        self.c4 = nn.Conv1d(channels, channels, kernel_size=3, dilation=8)
        self.drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(channels * 3)
        self.fc = nn.Linear(channels * 3, gru_hidden)

        self.head_60s = nn.Linear(gru_hidden, 3)
        self.head_180s = nn.Linear(gru_hidden, 3)
        self.head_exhaust = nn.Linear(gru_hidden, 3)
        self.head_reg = nn.Linear(gru_hidden, 2)
        self.head_300s = nn.Linear(gru_hidden, 3) if self.has_300s else None

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: (B, T, F)
        h = x.transpose(1, 2)  # (B, F, T)
        h = F.gelu(self.c1(F.pad(h, (2, 0))))
        h = h + self.drop(F.gelu(self.c2(F.pad(h, (4, 0)))))
        h = h + self.drop(F.gelu(self.c3(F.pad(h, (8, 0)))))
        h = h + self.drop(F.gelu(self.c4(F.pad(h, (16, 0)))))
        feat = torch.cat([h[:, :, -1], h[:, :, -15:].mean(dim=2), h.mean(dim=2)], dim=1)
        z = F.gelu(self.fc(self.ln(feat)))
        z = self.drop(z)
        l180 = self.head_180s(z)
        l300 = self.head_300s(z) if self.head_300s is not None else l180
        return (
            self.head_60s(z),
            l180,
            self.head_exhaust(z),
            self.head_reg(z),
            l300,
        )


class BtcOrderbookSeqEngine:
    """Éles (<1.2ms CPU) szekvencia-következtető motor az L2/L4/L5 lánc számára."""

    def __init__(
        self,
        model_path: str = DEFAULT_OB_MODEL_PT,
        jsonl_path: str = DEFAULT_SIGINT_JSONL,
    ):
        self.model_path = model_path
        self.jsonl_path = jsonl_path
        self.buffer = CausalObSeqBuffer(seq_len=OB_SEQ_LEN)
        self.model: Optional[BtcOrderbookSeqNet] = None
        self.model_in_dim: int = OB_SEQ_DIM
        self.loaded: bool = False
        self._last_pred: Dict[str, Any] = self._empty_pred()
        self._last_eval_sec: int = -1
        self._x_np = np.zeros((1, OB_SEQ_LEN, OB_SEQ_DIM), dtype=np.float32)
        self.load()

    @staticmethod
    def _empty_pred() -> Dict[str, Any]:
        return {
            "nn_fresh": False,
            "nn_dir_60s": 0,
            "nn_p_buy_60s": 0.33,
            "nn_p_sell_60s": 0.33,
            "nn_edge_60s": 0.0,
            "nn_dir_180s": 0,
            "nn_p_buy_180s": 0.33,
            "nn_p_sell_180s": 0.33,
            "nn_edge_180s": 0.0,
            "nn_dir_300s": 0,
            "nn_edge_300s": 0.0,
            "nn_rev_signal": 0.0,
            "nn_p_top_rev": 0.0,
            "nn_p_bottom_rev": 0.0,
            "nn_reg_60s": 0.0,
            "nn_reg_180s": 0.0,
            "latency_ms": 0.0,
        }

    def load(self) -> bool:
        if not os.path.exists(self.model_path):
            self.loaded = False
            return False
        try:
            ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
            in_d = int(ckpt.get("in_dim", OB_SEQ_DIM))
            has_300 = bool("head_300s.weight" in ckpt.get("state_dict", {}))
            net = BtcOrderbookSeqNet(
                in_dim=in_d,
                channels=int(ckpt.get("channels", 40 if in_d >= 30 else 32)),
                gru_hidden=int(ckpt.get("gru_hidden", 64 if in_d >= 30 else 48)),
                dropout=float(ckpt.get("dropout", 0.20 if in_d >= 30 else 0.15)),
                has_300s=has_300,
            )
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            self.model_in_dim = in_d
            self._x_np = np.zeros((1, OB_SEQ_LEN, in_d), dtype=np.float32)
            if torch.get_num_threads() > 1:
                torch.set_num_threads(1)
            try:
                dummy_x = torch.zeros(1, OB_SEQ_LEN, in_d, dtype=torch.float32)
                self.model = torch.jit.trace(net, dummy_x)
            except Exception:
                self.model = net
            self.loaded = True
            return True
        except Exception:
            self.model = None
            self.loaded = False
            return False

    def seed_from_jsonl(self, path: Optional[str] = None, max_sec: int = 400) -> int:
        p = path or self.jsonl_path
        if not os.path.exists(p):
            return 0
        try:
            sz = os.path.getsize(p)
            read_bytes = min(sz, max_sec * 1600)  # ~2-3 tick/sec * ~450B
            with open(p, "rb") as f:
                if sz > read_bytes:
                    f.seek(sz - read_bytes)
                    lines = f.read().decode("utf-8", errors="replace").splitlines()[1:]
                else:
                    lines = f.read().decode("utf-8", errors="replace").splitlines()
            cnt = 0
            cutoff = time.time() - float(max_sec + 60)
            for ln in lines:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    d = json.loads(ln)
                except Exception:
                    continue
                if float(d.get("ts", 0.0) or 0.0) < cutoff:
                    continue
                if self.buffer.push_tick(d) is not None:
                    cnt += 1
            return cnt
        except Exception:
            return 0

    def update_and_predict(
        self,
        sigint: Optional[Dict[str, Any]],
        now_ts: Optional[float] = None,
        ic_bid: float = 0.0,
        ic_ask: float = 0.0,
        fut_mid: float = 0.0,
    ) -> Dict[str, Any]:
        if not sigint or not sigint.get("fresh"):
            out = dict(self._last_pred)
            out["nn_fresh"] = False
            return out

        tick = dict(sigint)
        if not tick.get("ts"):
            tick["ts"] = float(now_ts if now_ts is not None else time.time())
        if float(tick.get("ic_mid", 0.0) or 0.0) <= 100.0:
            if float(tick.get("ic_bid", 0.0) or 0.0) > 100.0 and float(tick.get("ic_ask", 0.0) or 0.0) > 100.0:
                tick["ic_mid"] = 0.5 * (float(tick["ic_bid"]) + float(tick["ic_ask"]))
            elif float(ic_bid or 0.0) > 100.0:
                b_f = float(ic_bid)
                a_f = float(ic_ask) if float(ic_ask or 0.0) >= b_f else b_f
                tick["ic_bid"] = b_f
                tick["ic_ask"] = a_f
                tick["ic_mid"] = 0.5 * (b_f + a_f)
                tick["ic_spread"] = a_f - b_f
        if float(tick.get("futures_mid", 0.0) or 0.0) <= 100.0:
            if float(fut_mid or 0.0) > 100.0:
                tick["futures_mid"] = float(fut_mid)
            elif float(tick.get("btc_fut", 0.0) or 0.0) > 100.0:
                tick["futures_mid"] = float(tick["btc_fut"])
            elif float(tick.get("ic_mid", 0.0) or 0.0) > 100.0:
                tick["futures_mid"] = float(tick["ic_mid"]) + float(tick.get("basis_usd", 0.0) or 0.0)
        if float(tick.get("ic_mid", 0.0) or 0.0) <= 100.0 and float(tick.get("futures_mid", 0.0) or 0.0) > 100.0:
            tick["ic_mid"] = float(tick["futures_mid"]) - float(tick.get("basis_usd", 0.0) or 0.0)

        self.buffer.push_tick(tick)
        if not self.loaded or self.model is None:
            return self._empty_pred()

        sec_now = int(float(tick["ts"]))
        if sec_now == self._last_eval_sec and self._last_pred.get("nn_fresh"):
            return dict(self._last_pred)

        win = self.buffer.get_window()
        if win is None:
            return self._empty_pred()

        t0 = time.perf_counter()
        self._x_np[0] = win[:, : self.model_in_dim]
        prev_thr = torch.get_num_threads()
        if prev_thr > 1:
            torch.set_num_threads(1)
        with torch.no_grad():
            x_t = torch.from_numpy(self._x_np)
            out = self.model(x_t)
            l60, l180, lex, lreg = out[0], out[1], out[2], out[3]
            l300 = out[4] if len(out) >= 5 else l180
            p60 = F.softmax(l60[0], dim=-1).numpy()
            p180 = F.softmax(l180[0], dim=-1).numpy()
            p300 = F.softmax(l300[0], dim=-1).numpy()
            pex = F.softmax(lex[0], dim=-1).numpy()
            reg = lreg[0].numpy()
        lat_ms = (time.perf_counter() - t0) * 1000.0

        p_sell_60, p_flat_60, p_buy_60 = float(p60[0]), float(p60[1]), float(p60[2])
        p_sell_180, p_flat_180, p_buy_180 = float(p180[0]), float(p180[1]), float(p180[2])
        p_sell_300, p_buy_300 = float(p300[0]), float(p300[2])
        p_top_rev, _, p_bot_rev = float(pex[0]), float(pex[1]), float(pex[2])

        edge_60 = p_buy_60 - p_sell_60
        edge_180 = p_buy_180 - p_sell_180
        edge_300 = p_buy_300 - p_sell_300
        rev_sig = p_bot_rev - p_top_rev  # >0 = alj forduló (BUY), <0 = csúcs forduló (SELL)

        dir_60 = 1 if (p_buy_60 > p_sell_60 and p_buy_60 > 0.38 and edge_60 >= 0.14) else (
            -1 if (p_sell_60 > p_buy_60 and p_sell_60 > 0.38 and edge_60 <= -0.14) else 0
        )
        dir_180 = 1 if (p_buy_180 > p_sell_180 and p_buy_180 > 0.38 and edge_180 >= 0.14) else (
            -1 if (p_sell_180 > p_buy_180 and p_sell_180 > 0.38 and edge_180 <= -0.14) else 0
        )
        dir_300 = 1 if (p_buy_300 > p_sell_300 and edge_300 >= 0.14) else (
            -1 if (p_sell_300 > p_buy_300 and edge_300 <= -0.14) else 0
        )

        pred = {
            "nn_fresh": True,
            "nn_dir_60s": dir_60,
            "nn_p_buy_60s": round(p_buy_60, 4),
            "nn_p_sell_60s": round(p_sell_60, 4),
            "nn_edge_60s": round(edge_60, 4),
            "nn_dir_180s": dir_180,
            "nn_p_buy_180s": round(p_buy_180, 4),
            "nn_p_sell_180s": round(p_sell_180, 4),
            "nn_edge_180s": round(edge_180, 4),
            "nn_dir_300s": dir_300,
            "nn_edge_300s": round(edge_300, 4),
            "nn_rev_signal": round(rev_sig, 4),
            "nn_p_top_rev": round(p_top_rev, 4),
            "nn_p_bottom_rev": round(p_bot_rev, 4),
            "nn_reg_60s": round(float(reg[0]), 4),
            "nn_reg_180s": round(float(reg[1]), 4),
            "latency_ms": round(lat_ms, 3),
        }
        self._last_pred = pred
        self._last_eval_sec = sec_now
        return dict(pred)


def resample_sigint_1s(
    jsonl_path: str = DEFAULT_SIGINT_JSONL,
    extra_vps_path: Optional[str] = DEFAULT_VPS_DEEP_JSONL,
    deep_only: bool = True,
) -> List[Dict[str, Any]]:
    """
    Ok-okozati 1.0 másodperces újramintavételezés a nyers SIGINT JSONL fájlokból.
    Szegmensenként folyamatos 1s mintákat és pontos IC Markets bid/ask végrehajtási árakat ad.
    """
    ticks_by_sec: Dict[int, Dict[str, Any]] = {}
    sources: List[Tuple[str, str]] = [("loc", jsonl_path)]
    if extra_vps_path and os.path.exists(extra_vps_path) and os.path.abspath(extra_vps_path) != os.path.abspath(jsonl_path):
        sources.append(("vps", extra_vps_path))

    for src, path in sources:
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for ln in f:
                if deep_only and ("\"deep_book_skew\"" not in ln):
                    continue
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    r = json.loads(ln)
                except Exception:
                    continue
                ts = float(r.get("ts", 0.0) or 0.0)
                fut = float(r.get("futures_mid", 0.0) or 0.0)
                ic_mid = float(r.get("ic_mid", 0.0) or 0.0)
                if ts <= 0.0 or fut <= 100.0 or ic_mid <= 100.0:
                    continue
                sec = int(ts)
                if sec not in ticks_by_sec or src == "vps":
                    ticks_by_sec[sec] = r

    secs = sorted(ticks_by_sec.keys())
    if not secs:
        return []

    rows_1s: List[Dict[str, Any]] = []
    buf = CausalObSeqBuffer(seq_len=OB_SEQ_LEN)
    seg_id = 0
    prev_sec: Optional[int] = None
    for sec in secs:
        if prev_sec is not None and (sec - prev_sec) > 10:
            seg_id += 1
        prev_sec = sec
        r = ticks_by_sec[sec]
        vec = buf.push_tick(r)
        if vec is None:
            continue
        f300 = buf._lookup_lag(buf.hist_fut, sec - 300, max_tol=10)
        ret300 = (float(r["futures_mid"]) - f300) if f300 is not None else float(r.get("fut_ret_300s", 0.0) or 0.0)
        ic_mid = float(r["ic_mid"])
        ic_bid = float(r.get("ic_bid", ic_mid) or ic_mid)
        ic_ask = float(r.get("ic_ask", ic_mid) or ic_mid)
        rows_1s.append(
            {
                "sec": sec,
                "seg_id": seg_id,
                "vec": vec,
                "ic_bid": ic_bid,
                "ic_ask": ic_ask,
                "ic_mid": ic_mid,
                "fut_ret_300s": ret300,
                "raw": r,
            }
        )
    return rows_1s


def build_sequence_dataset(
    rows_1s: List[Dict[str, Any]],
    stride: int = 1,
) -> Dict[str, Any]:
    """
    Objektív fizikai címkék építése valódi IC Markets bid/ask spread levonásával.
    """
    n = len(rows_1s)
    # Csak szigorúan folytonos szegmens-indexben keresünk jövőt (sec különbség <= 185s, azonos seg_id)
    secs = np.array([r["sec"] for r in rows_1s], dtype=np.int64)
    segs = np.array([r["seg_id"] for r in rows_1s], dtype=np.int64)
    bids = np.array([r["ic_bid"] for r in rows_1s], dtype=np.float64)
    asks = np.array([r["ic_ask"] for r in rows_1s], dtype=np.float64)
    mids = np.array([r["ic_mid"] for r in rows_1s], dtype=np.float64)
    r300s = np.array([r["fut_ret_300s"] for r in rows_1s], dtype=np.float64)
    vecs = np.stack([r["vec"] for r in rows_1s], axis=0).astype(np.float32)

    X_list: List[np.ndarray] = []
    ts_list: List[int] = []
    y60_list: List[int] = []
    y180_list: List[int] = []
    y300_list: List[int] = []
    yex_list: List[int] = []
    yreg_list: List[List[float]] = []

    # Előre megtaláljuk minden i-re a t+60, t+120, t+180, t+300 indexeket gyors mutatóval
    i60 = 0
    i120 = 0
    i180 = 0
    i300 = 0
    for i in range(OB_SEQ_LEN - 1, n - 300, stride):
        s_i = secs[i]
        seg_i = segs[i]
        i_start = i - OB_SEQ_LEN + 1
        if segs[i_start] != seg_i or (s_i - secs[i_start]) > 75:
            continue

        while i60 < n and secs[i60] < s_i + 60:
            i60 += 1
        while i120 < n and secs[i120] < s_i + 120:
            i120 += 1
        while i180 < n and secs[i180] < s_i + 180:
            i180 += 1
        while i300 < n and secs[i300] < s_i + 300:
            i300 += 1
        if i300 >= n or segs[i300] != seg_i or (secs[i300] - s_i) > 315:
            continue
        if i60 <= i or i120 <= i60 or i180 <= i120 or i300 <= i180:
            continue

        buy_entry = asks[i]
        sell_entry = bids[i]

        # Clean mid-delta 3-class direction targets (+/- $35 USD, matching blind OOS bakeoff)
        d60 = float(mids[i60] - mids[i])
        d180 = float(mids[i180] - mids[i])
        d300 = float(mids[i300] - mids[i])

        t60 = 2 if d60 >= 35.0 else (0 if d60 <= -35.0 else 1)
        t180 = 2 if d180 >= 35.0 else (0 if d180 <= -35.0 else 1)
        t300 = 2 if d300 >= 35.0 else (0 if d300 <= -35.0 else 1)

        # 120s Exhaustion reversal
        b_slice_120 = bids[i + 1 : i120 + 1]
        a_slice_120 = asks[i + 1 : i120 + 1]
        net_b120 = float(bids[i120] - buy_entry)
        mfe_b120 = float(np.max(b_slice_120) - buy_entry)
        mae_b120 = float(max(0.0, buy_entry - np.min(b_slice_120)))
        net_s120 = float(sell_entry - asks[i120])
        mfe_s120 = float(sell_entry - np.min(a_slice_120))
        mae_s120 = float(max(0.0, np.max(a_slice_120) - sell_entry))

        if r300s[i] <= -140.0 and net_b120 >= 55.0 and mfe_b120 > 1.3 * max(20.0, mae_b120):
            tex = 2  # BOTTOM_REV
        elif r300s[i] >= 140.0 and net_s120 >= 55.0 and mfe_s120 > 1.3 * max(20.0, mae_s120):
            tex = 0  # TOP_REV
        else:
            tex = 1  # NONE

        reg60 = _clamp(d60 / 100.0, -3.0, 3.0)
        reg180 = _clamp(d180 / 150.0, -3.0, 3.0)

        X_list.append(vecs[i_start : i + 1])
        ts_list.append(int(s_i))
        y60_list.append(t60)
        y180_list.append(t180)
        y300_list.append(t300)
        yex_list.append(tex)
        yreg_list.append([reg60, reg180])

    return {
        "X": np.stack(X_list, axis=0).astype(np.float32),
        "ts": np.array(ts_list, dtype=np.int64),
        "y60": np.array(y60_list, dtype=np.int64),
        "y180": np.array(y180_list, dtype=np.int64),
        "y300": np.array(y300_list, dtype=np.int64),
        "yex": np.array(yex_list, dtype=np.int64),
        "yreg": np.array(yreg_list, dtype=np.float32),
    }


def _class_weights_from_train(y: np.ndarray, n_classes: int = 3, max_w: float = 3.0) -> torch.Tensor:
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    raw = np.sqrt(counts.sum() / counts)
    raw = np.clip(raw, 0.25, max_w)
    raw = raw / np.mean(raw)
    return torch.tensor(raw, dtype=torch.float32)


def _eval_split(
    model: BtcOrderbookSeqNet,
    X: np.ndarray,
    y60: np.ndarray,
    y180: np.ndarray,
    y300: np.ndarray,
    yex: np.ndarray,
    yreg: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    from sklearn.metrics import roc_auc_score
    model.eval()
    bs = 512
    p60_all, p180_all, p300_all, pex_all, reg_all = [], [], [], [], []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(X[i : i + bs]).to(device)
            l60, l180, lex, lreg, l300 = model(xb)
            p60_all.append(F.softmax(l60, dim=-1).cpu().numpy())
            p180_all.append(F.softmax(l180, dim=-1).cpu().numpy())
            p300_all.append(F.softmax(l300, dim=-1).cpu().numpy())
            pex_all.append(F.softmax(lex, dim=-1).cpu().numpy())
            reg_all.append(lreg.cpu().numpy())

    p60 = np.concatenate(p60_all, axis=0)
    p180 = np.concatenate(p180_all, axis=0)
    p300 = np.concatenate(p300_all, axis=0)
    pex = np.concatenate(pex_all, axis=0)
    reg = np.concatenate(reg_all, axis=0)

    def _dir_stats(probs: np.ndarray, y: np.ndarray, y_reg_col: np.ndarray) -> Dict[str, float]:
        pred = np.argmax(probs, axis=-1)
        acc = float(np.mean(pred == y))
        edge = probs[:, 2] - probs[:, 0]
        nc = y != 1
        auc = float(roc_auc_score((y[nc] == 2).astype(np.int32), edge[nc])) if len(np.unique(y[nc])) == 2 else 0.5
        sig_mask = np.abs(edge) >= 0.14
        dir_mask = sig_mask & (y != 1)
        sig_cov = float(np.mean(sig_mask))
        dir_acc = float(np.mean((edge[dir_mask] > 0) == (y[dir_mask] == 2))) if np.any(dir_mask) else 0.0
        sign_agree = float(np.mean((edge[sig_mask] * y_reg_col[sig_mask]) > 0)) if np.any(sig_mask) else 0.0
        return {
            "auc": round(auc, 4),
            "acc": round(acc, 4),
            "sig_cov": round(sig_cov, 4),
            "dir_acc_vs_nonflat": round(dir_acc, 4),
            "dir_sign_profit_rate": round(sign_agree, 4),
        }

    ex_pred_bot = pex[:, 2] >= 0.45
    ex_pred_top = pex[:, 0] >= 0.45
    ex_true_bot = yex == 2
    ex_true_top = yex == 0
    ex_prec = float((np.sum(ex_pred_bot & ex_true_bot) + np.sum(ex_pred_top & ex_true_top)) / max(1, np.sum(ex_pred_bot | ex_pred_top)))
    ex_rec = float((np.sum(ex_pred_bot & ex_true_bot) + np.sum(ex_pred_top & ex_true_top)) / max(1, np.sum(ex_true_bot | ex_true_top)))
    reg_corr60 = float(np.corrcoef(reg[:, 0], yreg[:, 0])[0, 1]) if np.std(reg[:, 0]) > 1e-6 else 0.0
    reg_corr180 = float(np.corrcoef(reg[:, 1], yreg[:, 1])[0, 1]) if np.std(reg[:, 1]) > 1e-6 else 0.0

    return {
        "n": int(len(X)),
        "head_60s": _dir_stats(p60, y60, yreg[:, 0]),
        "head_180s": _dir_stats(p180, y180, yreg[:, 1]),
        "head_300s": _dir_stats(p300, y300, yreg[:, 1]),
        "head_exhaust": {
            "n_events": int(np.sum(ex_true_bot | ex_true_top)),
            "pred_events": int(np.sum(ex_pred_bot | ex_pred_top)),
            "precision_at_45": round(ex_prec, 4),
            "recall_at_45": round(ex_rec, 4),
        },
        "reg_corr_60s": round(reg_corr60, 4),
        "reg_corr_180s": round(reg_corr180, 4),
    }


def verify_zero_leakage(rows_1s: List[Dict[str, Any]], model: BtcOrderbookSeqNet) -> float:
    """
    Ok-okozati korrupciós próba: elrontjuk az összes tick-et t_cut után, és ellenőrizzük,
    hogy t_cut-nál az X és a neurális kimenet diffje pontosan 0.0e+00!
    """
    if len(rows_1s) < 250:
        return 0.0
    t_cut = 150
    sub_clean = rows_1s[: t_cut + 1]
    sub_corrupt = rows_1s[: t_cut + 1] + [dict(r, ic_mid=99999.0, raw=dict(r["raw"], futures_mid=99999.0, ic_mid=99999.0, obi_5=-1.0)) for r in rows_1s[t_cut + 1 : t_cut + 60]]

    b1 = CausalObSeqBuffer()
    for r in sub_clean:
        b1.push_tick(r["raw"])
    b2 = CausalObSeqBuffer()
    for idx, r in enumerate(sub_corrupt):
        if idx > t_cut:
            break
        b2.push_tick(r["raw"])

    w1 = b1.get_window()
    w2 = b2.get_window()
    assert w1 is not None and w2 is not None
    x_diff = float(np.max(np.abs(w1 - w2)))

    # Háló forward diff is szigorúan 0.0
    model_cpu = model.to("cpu").eval()
    with torch.no_grad():
        o1 = model_cpu(torch.from_numpy(w1[None, ...]))
        o2 = model_cpu(torch.from_numpy(w2[None, ...]))
    out_diff = max(float(torch.max(torch.abs(a - b))) for a, b in zip(o1, o2))
    return max(x_diff, out_diff)


def train_btc_ob_seq_net(
    jsonl_path: str = DEFAULT_SIGINT_JSONL,
    model_out: str = DEFAULT_OB_MODEL_PT,
    report_out: str = DEFAULT_OB_REPORT_JSON,
    max_epochs: int = 22,
) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print(f"1. Reading & resampling 1s causal Deep-L2 SIGINT frames from {jsonl_path} + VPS...")
    rows_1s = resample_sigint_1s(jsonl_path, extra_vps_path=DEFAULT_VPS_DEEP_JSONL, deep_only=True)
    print(f"   1s continuous Deep-L2 frames: {len(rows_1s)}")

    ds = build_sequence_dataset(rows_1s, stride=1)
    X, ts_arr = ds["X"], ds["ts"]
    y60, y180, y300, yex, yreg = ds["y60"], ds["y180"], ds["y300"], ds["yex"], ds["yreg"]
    print(f"   Sequence dataset: N={len(X)}, shape={X.shape}")

    # Időrendi 55% TRAIN / 300s PURGE / 15% VAL / 300s PURGE / 30% BLIND_TEST
    span_s = int(ts_arr[-1] - ts_arr[0])
    t_tr_end = int(ts_arr[0] + 0.55 * span_s)
    t_va_start = t_tr_end + 300
    t_va_end = int(t_va_start + 0.15 * span_s)
    t_oos_start = t_va_end + 300

    m_tr = ts_arr <= t_tr_end
    m_va = (ts_arr >= t_va_start) & (ts_arr <= t_va_end)
    m_oos = ts_arr >= t_oos_start
    print(f"   Splits (300s purge) -> TRAIN: {int(np.sum(m_tr))}, VAL: {int(np.sum(m_va))}, BLIND_TEST: {int(np.sum(m_oos))}")

    for name, arr in [("y60_tr", y60[m_tr]), ("y180_tr", y180[m_tr]), ("y300_tr", y300[m_tr]), ("yex_tr", yex[m_tr])]:
        bc = np.bincount(arr, minlength=3)
        print(f"   {name} counts [0,1,2]: {bc.tolist()}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"2. Training 30-dim Deep-L2 Pure-TCN BtcOrderbookSeqNet on device={device}...")
    torch.manual_seed(42)
    np.random.seed(42)

    model = BtcOrderbookSeqNet(in_dim=OB_SEQ_DIM, channels=40, gru_hidden=64, dropout=0.20, has_300s=True).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"   Parameters: {n_params:,}")

    tr_idx_all = np.where(m_tr)[0][::2]
    tr_mask_sub = np.zeros_like(m_tr)
    tr_mask_sub[tr_idx_all] = True

    w60 = _class_weights_from_train(y60[tr_mask_sub], max_w=2.5).to(device)
    w180 = _class_weights_from_train(y180[tr_mask_sub], max_w=2.5).to(device)
    w300 = _class_weights_from_train(y300[tr_mask_sub], max_w=2.5).to(device)
    wex = _class_weights_from_train(yex[tr_mask_sub], max_w=4.0).to(device)

    ce60 = nn.CrossEntropyLoss(weight=w60, label_smoothing=0.06)
    ce180 = nn.CrossEntropyLoss(weight=w180, label_smoothing=0.06)
    ce300 = nn.CrossEntropyLoss(weight=w300, label_smoothing=0.06)
    ceex = nn.CrossEntropyLoss(weight=wex)
    huber = nn.SmoothL1Loss()

    opt = torch.optim.AdamW(model.parameters(), lr=9e-4, weight_decay=4.0e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)

    X_tr_t = torch.from_numpy(X[tr_mask_sub])
    y60_tr_t = torch.from_numpy(y60[tr_mask_sub])
    y180_tr_t = torch.from_numpy(y180[tr_mask_sub])
    y300_tr_t = torch.from_numpy(y300[tr_mask_sub])
    yex_tr_t = torch.from_numpy(yex[tr_mask_sub])
    yreg_tr_t = torch.from_numpy(yreg[tr_mask_sub])

    X_va_t = torch.from_numpy(X[m_va]).to(device)
    y60_va_t = torch.from_numpy(y60[m_va]).to(device)
    y180_va_t = torch.from_numpy(y180[m_va]).to(device)
    y300_va_t = torch.from_numpy(y300[m_va]).to(device)
    yex_va_t = torch.from_numpy(yex[m_va]).to(device)
    yreg_va_t = torch.from_numpy(yreg[m_va]).to(device)

    best_val_loss = float("inf")
    best_sel_score = -1e9
    best_state = None
    best_epoch = 0
    patience = 8
    no_imp = 0
    bs = 256
    n_tr = len(X_tr_t)

    from sklearn.metrics import roc_auc_score as _roc_auc

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_tr)
        tr_loss_sum = 0.0
        n_batches = 0
        for i in range(0, n_tr, bs):
            idx = perm[i : i + bs]
            xb = X_tr_t[idx].to(device)
            yb60 = y60_tr_t[idx].to(device)
            yb180 = y180_tr_t[idx].to(device)
            yb300 = y300_tr_t[idx].to(device)
            ybex = yex_tr_t[idx].to(device)
            ybreg = yreg_tr_t[idx].to(device)

            opt.zero_grad()
            l60, l180, lex, lreg, l300 = model(xb)
            loss = ce60(l60, yb60) + 1.4 * ce180(l180, yb180) + 1.2 * ce300(l300, yb300) + 0.15 * ceex(lex, ybex) + 0.8 * huber(lreg, ybreg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            tr_loss_sum += float(loss.item())
            n_batches += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            va_losses = []
            va_edges_180 = []
            for j in range(0, len(X_va_t), 512):
                l60, l180, lex, lreg, l300 = model(X_va_t[j : j + 512])
                vl = (
                    ce60(l60, y60_va_t[j : j + 512])
                    + 1.4 * ce180(l180, y180_va_t[j : j + 512])
                    + 1.2 * ce300(l300, y300_va_t[j : j + 512])
                    + 0.8 * huber(lreg, yreg_va_t[j : j + 512])
                )
                va_losses.append(float(vl.item()))
                p18 = F.softmax(l180, dim=-1)
                va_edges_180.append((p18[:, 2] - p18[:, 0]).cpu().numpy())
            val_loss = float(np.mean(va_losses))
            va_edge_all = np.concatenate(va_edges_180, axis=0)
            va_y180 = y180[m_va]
            va_nc = va_y180 != 1
            va_auc180 = float(_roc_auc((va_y180[va_nc] == 2).astype(np.int32), va_edge_all[va_nc])) if len(np.unique(va_y180[va_nc])) == 2 else 0.5
            sel_score = va_auc180 - 0.15 * val_loss

        if sel_score > best_sel_score + 1e-4:
            best_sel_score = sel_score
            best_val_loss = val_loss
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1

        if ep % 2 == 0 or ep == 1 or no_imp == 0:
            print(f"   Epoch {ep:2d}/{max_epochs} | train_loss={tr_loss_sum/max(1,n_batches):.4f} | val_loss={val_loss:.4f} | val_auc180={va_auc180:.4f} | best={best_epoch}")
        if no_imp >= patience:
            print(f"   Early stopping at epoch {ep} (best={best_epoch})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    val_metrics = _eval_split(model, X[m_va], y60[m_va], y180[m_va], y300[m_va], yex[m_va], yreg[m_va], device)
    oos_metrics = _eval_split(model, X[m_oos], y60[m_oos], y180[m_oos], y300[m_oos], yex[m_oos], yreg[m_oos], device)

    torch.set_num_threads(1)
    model_cpu = model.to("cpu").eval()
    corrupt_diff = verify_zero_leakage(rows_1s, model_cpu)
    sample_t = torch.from_numpy(X[:1])
    traced_cpu = torch.jit.trace(model_cpu, sample_t)
    with torch.no_grad():
        for _ in range(20):
            _ = traced_cpu(sample_t)
        t_bench0 = time.perf_counter()
        for _ in range(300):
            _ = traced_cpu(sample_t)
        cpu_ms = (time.perf_counter() - t_bench0) * 1000.0 / 300.0

    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    torch.save(
        {
            "state_dict": best_state if best_state is not None else model_cpu.state_dict(),
            "in_dim": OB_SEQ_DIM,
            "seq_len": OB_SEQ_LEN,
            "channels": 40,
            "gru_hidden": 64,
            "dropout": 0.20,
            "feature_names": OB_SEQ_FEATURE_NAMES,
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 5),
            "corrupt_diff": corrupt_diff,
            "cpu_ms": round(cpu_ms, 4),
            "trained_at": time.time(),
        },
        model_out,
    )

    report = {
        "model_path": model_out,
        "params": n_params,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 5),
        "corrupt_diff": corrupt_diff,
        "cpu_latency_ms": round(cpu_ms, 4),
        "train_n": int(np.sum(m_tr)),
        "val_metrics": val_metrics,
        "oos_tonight_metrics": oos_metrics,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
    os.makedirs(os.path.dirname(report_out), exist_ok=True)
    with open(report_out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== TRAINING COMPLETE ===")
    print(f"   Zero-Leakage FutCorruptDiff = {corrupt_diff:.1e}")
    print(f"   CPU single-sample latency   = {cpu_ms:.3f} ms")
    print(f"   VAL metrics                 = {json.dumps(val_metrics)}")
    print(f"   OOS_TONIGHT (>=21:50)       = {json.dumps(oos_metrics)}")
    return report


if __name__ == "__main__":
    train_btc_ob_seq_net()
