#!/usr/bin/env python3
"""
Merkava Stealth — Session State Registry
=========================================
Perzisztens session-állapot a PyQt panel számára.

Két funkció:
  1. SESSION STATE (JSON) — realized_pl, total_trades, winning_trades, balance,
     max_drawdown túlélik a panel újraindítást / megszakítást. Induláskor
     betölt, adatfrissítéskor (throttled) ment.
  2. EA REGISTRY (CSV) — az EA által írt ActiveTickets.csv + Stealth_Audit_*.csv
     olvasása, hogy a panel ismerje az EA nyilvántartott ticketjeit és az
     audit trail-t (REGISTER/UNREGISTER események).

Az EA által írt fájlok helye:
  /home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/
    MQL5/Files/Merkava_Stealth/
      Registry/ActiveTickets.csv   — egy ticket/sor, nincs header
      Logs/Stealth_Audit_YYYYMMDD.csv — Time,Action,Ticket,MagicNumber,Comment

Ez lehetővé teszi, hogy ha megszakad egy session (panel crash, újraindítás,
EA újratöltés), a panel képes folytatni úgy hogy az előzményeket ismeri.
"""
import csv
import glob
import json
import logging
import os
import time
from dataclasses import dataclass, field, asdict
from typing import List, Optional

logger = logging.getLogger(__name__)

# ── Útvonalak ──
# A Wine alatt az MT5 Files könyvtára
_MERKAVA_BASE = (
    "/home/Jules/.wine/drive_c/Program Files/"
    "MetaTrader 5 IC Markets EU/MQL5/Files/Merkava_Stealth"
)
REGISTRY_DIR = os.path.join(_MERKAVA_BASE, "Registry")
LOGS_DIR = os.path.join(_MERKAVA_BASE, "Logs")
ACTIVE_TICKETS_CSV = os.path.join(REGISTRY_DIR, "ActiveTickets.csv")

# A panel saját state könyvtára (python oldal, nem EA)
PANEL_STATE_DIR = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "state"))
SESSION_JSON = os.path.join(PANEL_STATE_DIR, "merkava_session.json")

# Mentés throttle — maximum 5 másodpercenként írunk (ne az SSD-t üssük)
_SAVE_MIN_INTERVAL = 5.0


@dataclass
class SessionState:
    """Perzisztens session statok — túlélik a panel újraindítást."""
    realized_pl: float = 0.0
    total_trades: int = 0
    winning_trades: int = 0
    balance: float = 10000.0
    max_drawdown: float = 0.0
    last_session_start: float = 0.0
    last_save: float = 0.0
    # EA registry pillanatkép (utolsó olvasott aktív ticketek)
    ea_active_tickets: List[int] = field(default_factory=list)
    ea_last_audit_rows: int = 0  # hány audit sort olvastunk utoljára

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SessionState":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in known}
        return cls(**filtered)


# ── Session state JSON perzisztencia ──

def load_session_state() -> SessionState:
    """Betölti a session state-et. Ha nem létezik/hibás → üres (új session)."""
    try:
        if not os.path.exists(SESSION_JSON):
            logger.info("SessionState: nincs korábbi session JSON — új session indul.")
            state = SessionState()
            state.last_session_start = time.time()
            return state
        with open(SESSION_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)
        state = SessionState.from_dict(data)
        logger.info(
            f"SessionState: RESUME — realized_pl={state.realized_pl:.2f}, "
            f"trades={state.total_trades}, balance={state.balance:.2f}, "
            f"max_dd={state.max_drawdown:.2f}")
        return state
    except (json.JSONDecodeError, OSError) as e:
        logger.warning(f"SessionState: load hiba ({e}) — új session indul.")
        state = SessionState()
        state.last_session_start = time.time()
        return state


def save_session_state(state: SessionState, force: bool = False) -> bool:
    """Menti a session state-et. Throttled: max 5s-enként ír, force=True azonnal."""
    now = time.time()
    if not force and (now - state.last_save) < _SAVE_MIN_INTERVAL:
        return False
    try:
        os.makedirs(PANEL_STATE_DIR, exist_ok=True)
        state.last_save = now
        tmp = SESSION_JSON + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state.to_dict(), f, indent=2, ensure_ascii=False)
        os.replace(tmp, SESSION_JSON)  # atomic
        return True
    except OSError as e:
        logger.warning(f"SessionState: save hiba ({e})")
        return False


# ── EA Registry (ActiveTickets.csv) olvasás ──

def read_active_tickets() -> List[int]:
    """Beolvassa az EA ActiveTickets.csv-jét — egy ticket/sor, nincs header.

    A fájl tartalma: sima ticket számok (history pos_tickets + pending_tickets),
    amit az EA a Registry mappába ír a stealth ticket tracking-hez.
    """
    if not os.path.exists(ACTIVE_TICKETS_CSV):
        logger.debug(f"Registry: ActiveTickets.csv nem található ({ACTIVE_TICKETS_CSV})")
        return []
    try:
        tickets: List[int] = []
        with open(ACTIVE_TICKETS_CSV, "r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row:
                    continue
                raw = row[0].strip()
                if raw.isdigit():
                    tickets.append(int(raw))
        logger.debug(f"Registry: {len(tickets)} aktív ticket olvasva.")
        return tickets
    except OSError as e:
        logger.warning(f"Registry: ActiveTickets.csv olvasási hiba ({e})")
        return []


# ── EA Audit trail (Stealth_Audit_*.csv) olvasás ──

@dataclass
class AuditEvent:
    """Egy REGISTER/UNREGISTER esemény a Stealth_Audit logból."""
    timestamp: str
    action: str          # "REGISTER" | "UNREGISTER" | "" (üres = heartbeat)
    ticket: int
    magic_number: int
    comment: str


def read_audit_log(date_str: Optional[str] = None, limit: int = 100) -> List[AuditEvent]:
    """Beolvassa a Stealth_Audit_YYYYMMDD.csv audit trail-t.

    Ha date_str nincs megadva, a legfrissebb napot olvassa.
    limit: csak az utolsó N eseményt adja vissza (legújabb elöl).
    limit=0: minden esemény.
    """
    pattern = os.path.join(LOGS_DIR, "Stealth_Audit_*.csv")
    files = sorted(glob.glob(pattern))
    if date_str:
        pattern_date = os.path.join(LOGS_DIR, f"Stealth_Audit_{date_str}.csv")
        files = sorted(glob.glob(pattern_date))
    if not files:
        logger.debug(f"Audit: nincs Stealth_Audit_*.csv a {LOGS_DIR}-ben.")
        return []
    latest = files[-1]
    try:
        events: List[AuditEvent] = []
        with open(latest, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                events.append(AuditEvent(
                    timestamp=row.get("Time", ""),
                    action=row.get("Action", ""),
                    ticket=int(row.get("Ticket", 0) or 0),
                    magic_number=int(row.get("MagicNumber", 0) or 0),
                    comment=row.get("Comment", ""),
                ))
        logger.debug(f"Audit: {len(events)} esemény olvasva ({latest}).")
        return events[-limit:] if limit > 0 else events
    except OSError as e:
        logger.warning(f"Audit: {latest} olvasási hiba ({e})")
        return []


def audit_summary() -> dict:
    """Visszaadja az audit trail összegzését: register/unregister számláló."""
    events = read_audit_log(limit=0)
    registers = sum(1 for e in events if e.action == "REGISTER")
    unregisters = sum(1 for e in events if e.action == "UNREGISTER")
    return {
        "total_events": len(events),
        "registers": registers,
        "unregisters": unregisters,
        "net_active": registers - unregisters,
    }
