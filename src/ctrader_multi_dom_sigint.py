#!/home/Jules/ctrader_venv/bin/python
"""
ctrader_multi_dom_sigint.py
===========================
IC Markets / Spotware cTrader Open API (kizárólag DEMO, csak olvasás)
több-eszközös Level 2 Depth of Market (DOM) SigInt gyűjtő és figyelő démon.

Céleszközök:
  - Arany: XAUUSD
  - Major Forex: EURUSD, GBPUSD, USDJPY, USDCHF, AUDUSD, USDCAD
  - Indexek: US500, USTEC, NAS100, US30, DE40, GER40, UK100

Kimenetek:
  - Állapot JSON (atomikus csere): /data/LGBM_copilot/state/ctrader_multi_dom_sigint.json
  - 1 másodperces snapshot napló: /data/LGBM_copilot/logs/ctrader_multi_dom_sigint.jsonl
"""

import argparse
from collections import defaultdict
import json
import logging
import os
import signal
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from twisted.internet import reactor, task
from ctrader_open_api import Client, EndPoints, Protobuf, TcpProtocol
from ctrader_open_api.messages.OpenApiMessages_pb2 import (
    ProtoOAAccountAuthReq,
    ProtoOAApplicationAuthReq,
    ProtoOAGetAccountListByAccessTokenReq,
    ProtoOARefreshTokenReq,
    ProtoOASubscribeDepthQuotesReq,
    ProtoOASymbolByIdReq,
    ProtoOASymbolsListReq,
)
from ctrader_open_api.messages.OpenApiModelMessages_pb2 import ProtoOAPayloadType

DEFAULT_CONFIG_PATH = "/data/LGBM_copilot/state/ctrader_open_api_demo.json"
STATE_OUT_JSON = "/data/LGBM_copilot/state/ctrader_multi_dom_sigint.json"
LOG_OUT_JSONL = "/data/LGBM_copilot/logs/ctrader_multi_dom_sigint.jsonl"

TARGET_SYMBOLS = [
    "XAUUSD",
    "EURUSD",
    "GBPUSD",
    "USDJPY",
    "USDCHF",
    "AUDUSD",
    "USDCAD",
    "US500",
    "USTEC",
    "NAS100",
    "US30",
    "DE40",
    "GER40",
    "UK100",
]

PRICE_SCALE = 100000.0
SIZE_SCALE = 100.0

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("ctrader_dom")


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _strip_suffix(name: str) -> str:
    upper = name.upper().strip()
    for suf in (".RAW", ".PRO", ".STD", ".ECN", ".A", ".I", "_SB"):
        if upper.endswith(suf):
            return upper[: -len(suf)]
    return upper


def _save_config_secure(path: str, cfg: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    os.chmod(tmp_path, 0o600)
    os.replace(tmp_path, path)


def _load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if str(cfg.get("host_mode", "demo")).lower() != "demo":
        raise RuntimeError("BIZTONSÁGI BLOKK: Kizárólag DEMO host_mode engedélyezett.")
    return cfg


def _atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(tmp_path, path)


def _resolve_target_symbols(light_symbols: List[Any]) -> List[Tuple[int, str, str]]:
    """Map target canonical names -> (symbolId, brokerSymbolName, canonicalName)."""
    enabled = [s for s in light_symbols if getattr(s, "enabled", True)]
    by_exact: Dict[str, Any] = {str(s.symbolName).upper().strip(): s for s in enabled}
    by_norm: Dict[str, Any] = {}
    for s in enabled:
        norm = _strip_suffix(str(s.symbolName))
        by_norm.setdefault(norm, s)

    resolved: List[Tuple[int, str, str]] = []
    seen_ids = set()
    for target in TARGET_SYMBOLS:
        sym = by_exact.get(target) or by_norm.get(target)
        if sym is None:
            continue
        sid = int(sym.symbolId)
        if sid in seen_ids:
            continue
        seen_ids.add(sid)
        resolved.append((sid, str(sym.symbolName), target))
    return resolved


class OrderBookState:
    """Level 2 DOM állapot egy instrumentumra (quote_id alapon)."""

    def __init__(self, symbol_id: int, broker_name: str, canonical: str, digits: int = 5):
        self.symbol_id = int(symbol_id)
        self.broker_name = broker_name
        self.canonical = canonical
        self.digits = int(digits)
        self.quotes: Dict[int, Tuple[str, float, float]] = {}  # id -> (side, px, size)
        self.last_event_ts: float = 0.0
        self.event_count: int = 0
        self.prev_top5_total: float = 0.0

    def apply_depth_event(self, event: Any, now_ts: float) -> int:
        """Apply deletedQuotes and newQuotes from ProtoOADepthEvent."""
        for qid in getattr(event, "deletedQuotes", []):
            self.quotes.pop(int(qid), None)

        updates = 0
        for q in getattr(event, "newQuotes", []):
            qid = int(q.id)
            size_units = float(q.size) / SIZE_SCALE
            if size_units <= 0.0:
                self.quotes.pop(qid, None)
                continue
            if q.HasField("bid"):
                px = round(float(q.bid) / PRICE_SCALE, self.digits)
                self.quotes[qid] = ("BID", px, size_units)
                updates += 1
            elif q.HasField("ask"):
                px = round(float(q.ask) / PRICE_SCALE, self.digits)
                self.quotes[qid] = ("ASK", px, size_units)
                updates += 1

        self.last_event_ts = now_ts
        self.event_count += 1
        return updates

    def snapshot(self, now_ts: float) -> Dict[str, Any]:
        """Aggregate quote levels into bid/ask books and compute DOM analytics."""
        bid_map: Dict[float, float] = defaultdict(float)
        ask_map: Dict[float, float] = defaultdict(float)
        for side, px, sz in self.quotes.values():
            if side == "BID":
                bid_map[px] += sz
            else:
                ask_map[px] += sz

        bids = sorted(bid_map.items(), key=lambda x: x[0], reverse=True)
        asks = sorted(ask_map.items(), key=lambda x: x[0])

        best_bid = bids[0][0] if bids else 0.0
        best_ask = asks[0][0] if asks else 0.0
        mid = (0.5 * (best_bid + best_ask)) if (best_bid > 0.0 and best_ask > 0.0) else 0.0
        spread = max(0.0, best_ask - best_bid) if (best_bid > 0.0 and best_ask > 0.0) else 0.0

        top5_bid = sum(v for _, v in bids[:5])
        top5_ask = sum(v for _, v in asks[:5])
        all_bid = sum(v for _, v in bids)
        all_ask = sum(v for _, v in asks)

        obi_5 = ((top5_bid - top5_ask) / max(1e-9, top5_bid + top5_ask)) if (top5_bid + top5_ask) > 0.0 else 0.0
        obi_all = ((all_bid - all_ask) / max(1e-9, all_bid + all_ask)) if (all_bid + all_ask) > 0.0 else 0.0

        wall_bid_px, wall_bid_vol = max(bids, key=lambda x: x[1], default=(0.0, 0.0))
        wall_ask_px, wall_ask_vol = max(asks, key=lambda x: x[1], default=(0.0, 0.0))
        wall_skew = (
            ((wall_bid_vol - wall_ask_vol) / max(1e-9, wall_bid_vol + wall_ask_vol))
            if (wall_bid_vol + wall_ask_vol) > 0.0
            else 0.0
        )

        top5_tot = top5_bid + top5_ask
        if self.prev_top5_total > 0.0:
            depth_pull_delta = _clamp((top5_tot - self.prev_top5_total) / self.prev_top5_total, -1.0, 2.0)
        else:
            depth_pull_delta = 0.0
        self.prev_top5_total = top5_tot

        age_s = (now_ts - self.last_event_ts) if self.last_event_ts > 0.0 else 9999.0
        fresh = bool(bids and asks and age_s <= 15.0)

        return {
            "symbol": self.canonical,
            "broker_symbol": self.broker_name,
            "symbol_id": self.symbol_id,
            "digits": self.digits,
            "fresh": fresh,
            "age_s": round(age_s, 2),
            "bid": round(best_bid, self.digits),
            "ask": round(best_ask, self.digits),
            "mid": round(mid, self.digits + 1),
            "spread": round(spread, self.digits + 1),
            "bid_levels": len(bids),
            "ask_levels": len(asks),
            "top5_bid_vol": round(top5_bid, 2),
            "top5_ask_vol": round(top5_ask, 2),
            "obi_5": round(obi_5, 4),
            "obi_all": round(obi_all, 4),
            "wall_bid_px": round(wall_bid_px, self.digits),
            "wall_bid_vol": round(wall_bid_vol, 2),
            "wall_ask_px": round(wall_ask_px, self.digits),
            "wall_ask_vol": round(wall_ask_vol, 2),
            "wall_skew": round(wall_skew, 4),
            "depth_pull_delta": round(depth_pull_delta, 4),
            "events": self.event_count,
            "bids": [[round(p, self.digits), round(v, 2)] for p, v in bids[:10]],
            "asks": [[round(p, self.digits), round(v, 2)] for p, v in asks[:10]],
        }


class CTraderMultiDomApp:
    """Twisted-alapú DEMO cTrader Open API kliens és DOM aggregátor."""

    def __init__(self, config_path: str, mode: str = "daemon"):
        self.config_path = config_path
        self.cfg = _load_config(config_path)
        self.mode = mode  # "check-auth" | "list-symbols" | "daemon"
        self.exit_code = 0

        self.books: Dict[int, OrderBookState] = {}
        self.resolved_symbols: List[Tuple[int, str, str]] = []
        self.refresh_attempted = False
        self.subscribed = False
        self.total_updates = 0
        self.last_heartbeat_ts = 0.0
        self._timeout_call = None
        self._snapshot_loop: Optional[task.LoopingCall] = None

        self.client = Client(
            EndPoints.PROTOBUF_DEMO_HOST,
            EndPoints.PROTOBUF_PORT,
            TcpProtocol,
        )
        self.client.setConnectedCallback(self._on_connected)
        self.client.setDisconnectedCallback(self._on_disconnected)
        self.client.setMessageReceivedCallback(self._on_message)

    def _send(self, msg: Any, timeout: int = 12) -> None:
        d = self.client.send(msg, responseTimeoutInSeconds=timeout)
        d.addErrback(self._on_send_err)

    def _on_send_err(self, failure: Any) -> None:
        msg = failure.getErrorMessage() if hasattr(failure, "getErrorMessage") else str(failure)
        if "CancelledError" not in msg:
            logger.warning(f"cTrader kérés hiba/timeout: {msg}")
        return None

    def _finish(self, code: int) -> None:
        self.exit_code = code
        if self._timeout_call is not None and self._timeout_call.active():
            self._timeout_call.cancel()
        if self._snapshot_loop is not None and self._snapshot_loop.running:
            self._snapshot_loop.stop()
        try:
            self.client.stopService()
        except Exception:
            pass
        if reactor.running:
            reactor.callLater(0.1, reactor.stop)

    def _on_connected(self, _client: Client) -> None:
        logger.info(f"Csatlakozva a Spotware DEMO Open API-hoz ({EndPoints.PROTOBUF_DEMO_HOST}:{EndPoints.PROTOBUF_PORT})")
        req = ProtoOAApplicationAuthReq()
        req.clientId = str(self.cfg["client_id"]).strip()
        req.clientSecret = str(self.cfg["client_secret"]).strip()
        self._send(req)

    def _on_disconnected(self, _client: Client, reason: Any) -> None:
        self.subscribed = False
        logger.warning(f"cTrader kapcsolat bontva: {reason}")

    def _auth_account_or_discover(self) -> None:
        token = str(self.cfg.get("access_token", "")).strip()
        if not token:
            logger.error("Hiányzik az access_token a konfigból!")
            self._finish(1)
            return

        acc_id = int(self.cfg.get("ctid_trader_account_id", 0) or 0)
        if acc_id <= 0:
            logger.info("DEMO számlák lekérése access token alapján...")
            req = ProtoOAGetAccountListByAccessTokenReq()
            req.accessToken = token
            self._send(req)
        else:
            req = ProtoOAAccountAuthReq()
            req.ctidTraderAccountId = acc_id
            req.accessToken = token
            self._send(req)

    def _handle_error(self, res: Any) -> None:
        code = str(getattr(res, "errorCode", ""))
        desc = str(getattr(res, "description", ""))
        logger.error(f"Spotware API hiba [{code}]: {desc}")
        if self.mode == "check-auth":
            print(f"APP_AUTH_ERROR: {code} - {desc}")
            self._finish(1)
            return
        if ("TOKEN" in code.upper() or "AUTH" in code.upper()) and not self.refresh_attempted:
            rtok = str(self.cfg.get("refresh_token", "")).strip()
            if rtok:
                self.refresh_attempted = True
                logger.info("Access token frissítése refresh_token segítségével...")
                req = ProtoOARefreshTokenReq()
                req.refreshToken = rtok
                self._send(req)
                return
        if self.mode == "list-symbols":
            self._finish(1)

    def _on_message(self, _client: Client, raw_msg: Any) -> None:
        ptype = raw_msg.payloadType
        res = Protobuf.extract(raw_msg)

        if ptype == ProtoOAPayloadType.PROTO_OA_ERROR_RES:
            self._handle_error(res)
            return

        if ptype == ProtoOAPayloadType.PROTO_OA_APPLICATION_AUTH_RES:
            logger.info("Application Auth sikeres (DOM_Olvaso hitelesítve a DEMO szerveren).")
            if self.mode == "check-auth":
                print("APP_AUTH_OK")
                self._finish(0)
                return
            self._auth_account_or_discover()
            return

        if ptype == ProtoOAPayloadType.PROTO_OA_REFRESH_TOKEN_RES:
            self.cfg["access_token"] = str(res.accessToken).strip()
            if str(getattr(res, "refreshToken", "")).strip():
                self.cfg["refresh_token"] = str(res.refreshToken).strip()
            _save_config_secure(self.config_path, self.cfg)
            logger.info("Access token sikeresen megújítva és elmentve (chmod 600).")
            self._auth_account_or_discover()
            return

        if ptype == ProtoOAPayloadType.PROTO_OA_GET_ACCOUNTS_BY_ACCESS_TOKEN_RES:
            demos = [a for a in res.ctidTraderAccount if not bool(a.isLive)]
            if not demos:
                logger.error("BIZTONSÁGI BLOKK: Nem található DEMO cTrader számla ezen az access tokenen!")
                self._finish(1)
                return
            chosen = demos[0]
            acc_id = int(chosen.ctidTraderAccountId)
            self.cfg["ctid_trader_account_id"] = acc_id
            self.cfg["trader_login"] = int(getattr(chosen, "traderLogin", 0) or 0)
            _save_config_secure(self.config_path, self.cfg)
            logger.info(f"Kiválasztott DEMO számla: ctid={acc_id} (login={self.cfg['trader_login']})")
            self._auth_account_or_discover()
            return

        if ptype == ProtoOAPayloadType.PROTO_OA_ACCOUNT_AUTH_RES:
            acc_id = int(res.ctidTraderAccountId)
            logger.info(f"DEMO számla hitelesítve (ctid={acc_id}). Szimbólumlista lekérése...")
            req = ProtoOASymbolsListReq()
            req.ctidTraderAccountId = acc_id
            req.includeArchivedSymbols = False
            self._send(req, timeout=20)
            return

        if ptype == ProtoOAPayloadType.PROTO_OA_SYMBOLS_LIST_RES:
            self.resolved_symbols = _resolve_target_symbols(list(res.symbol))
            logger.info(f"Feloldott cél-instrumentumok ({len(self.resolved_symbols)}): {[(c, b, sid) for sid, b, c in self.resolved_symbols]}")
            if self.mode == "list-symbols":
                for sid, broker_name, canonical in self.resolved_symbols:
                    print(f"{canonical}\t{broker_name}\t{sid}")
                self._finish(0)
                return
            if not self.resolved_symbols:
                logger.error("Egyetlen célszimbólum sem található a számlán!")
                self._finish(1)
                return

            acc_id = int(self.cfg["ctid_trader_account_id"])
            for sid, broker_name, canonical in self.resolved_symbols:
                self.books[sid] = OrderBookState(sid, broker_name, canonical, digits=5)

            det_req = ProtoOASymbolByIdReq()
            det_req.ctidTraderAccountId = acc_id
            det_req.symbolId.extend([sid for sid, _, _ in self.resolved_symbols])
            self._send(det_req, timeout=20)

            sub_req = ProtoOASubscribeDepthQuotesReq()
            sub_req.ctidTraderAccountId = acc_id
            sub_req.symbolId.extend([sid for sid, _, _ in self.resolved_symbols])
            self._send(sub_req, timeout=20)
            return

        if ptype == ProtoOAPayloadType.PROTO_OA_SYMBOL_BY_ID_RES:
            for s in getattr(res, "symbol", []):
                sid = int(s.symbolId)
                if sid in self.books:
                    self.books[sid].digits = int(getattr(s, "digits", 5) or 5)
            return

        if ptype == ProtoOAPayloadType.PROTO_OA_SUBSCRIBE_DEPTH_QUOTES_RES:
            self.subscribed = True
            logger.info(f"DOM L2 előfizetés AKTÍV ({len(self.books)} instrumentumra)!")
            if self._snapshot_loop is None:
                self._snapshot_loop = task.LoopingCall(self._emit_1s_snapshot)
                self._snapshot_loop.start(1.0, now=False)
            return

        if ptype == ProtoOAPayloadType.PROTO_OA_DEPTH_EVENT:
            sid = int(res.symbolId)
            book = self.books.get(sid)
            if book is not None:
                self.total_updates += book.apply_depth_event(res, time.time())

    def _emit_1s_snapshot(self) -> None:
        now_ts = time.time()
        symbols_out: Dict[str, Any] = {}
        compact_out: Dict[str, Any] = {}
        fresh_n = 0

        for book in self.books.values():
            snap = book.snapshot(now_ts)
            symbols_out[book.canonical] = snap
            if snap["fresh"]:
                fresh_n += 1
            compact_out[book.canonical] = {
                "bid": snap["bid"],
                "ask": snap["ask"],
                "spr": snap["spread"],
                "bl": snap["bid_levels"],
                "al": snap["ask_levels"],
                "obi5": snap["obi_5"],
                "obi": snap["obi_all"],
                "wskew": snap["wall_skew"],
                "dpull": snap["depth_pull_delta"],
                "fresh": snap["fresh"],
            }

        payload = {
            "ts": round(now_ts, 3),
            "host": EndPoints.PROTOBUF_DEMO_HOST,
            "ctid_trader_account_id": int(self.cfg.get("ctid_trader_account_id", 0) or 0),
            "symbols_subscribed": len(self.books),
            "symbols_live": fresh_n,
            "total_updates": int(self.total_updates),
            "symbols": symbols_out,
        }
        _atomic_write_json(STATE_OUT_JSON, payload)

        os.makedirs(os.path.dirname(LOG_OUT_JSONL), exist_ok=True)
        with open(LOG_OUT_JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": round(now_ts, 3), "live": fresh_n, "s": compact_out}) + "\n")

        if (now_ts - self.last_heartbeat_ts) >= 30.0:
            self.last_heartbeat_ts = now_ts
            highlights = []
            for key in ("XAUUSD", "EURUSD", "US500", "USTEC", "DE40"):
                s = symbols_out.get(key)
                if s:
                    highlights.append(
                        f"{key}({s['bid_levels']}x{s['ask_levels']} OBI5={s['obi_5']:+.2f})"
                    )
            logger.info(
                f"📊 [cTrader DOM] live={fresh_n}/{len(self.books)} | updates={self.total_updates} | "
                + (" | ".join(highlights) if highlights else "várakozás első L2 csomagokra...")
            )

    def run(self) -> int:
        if self.mode in ("check-auth", "list-symbols"):
            self._timeout_call = reactor.callLater(20.0, self._on_check_timeout)
        self.client.startService()
        reactor.run()
        return self.exit_code

    def _on_check_timeout(self) -> None:
        logger.error("Időtúllépés a Spotware DEMO Open API ellenőrzés során (20s).")
        print("APP_AUTH_TIMEOUT")
        self._finish(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="IC Markets cTrader DEMO Multi-Asset L2 DOM SigInt")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Konfig JSON útvonal")
    parser.add_argument("--check-auth", action="store_true", help="Csak Application Auth teszt és kilépés")
    parser.add_argument("--list-symbols", action="store_true", help="Szimbólumok listázása és kilépés")
    args = parser.parse_args()

    mode = "check-auth" if args.check_auth else ("list-symbols" if args.list_symbols else "daemon")
    app = CTraderMultiDomApp(config_path=args.config, mode=mode)

    def _sig_handler(_signum: int, _frame: Any) -> None:
        logger.info("Leállítási jel érkezett, cTrader DOM démon leáll...")
        reactor.callFromThread(app._finish, 0)

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)
    sys.exit(app.run())


if __name__ == "__main__":
    main()
