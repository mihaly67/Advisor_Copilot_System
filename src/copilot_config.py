#!/usr/bin/env python3
"""
copilot_config.py
=================
Központi, futás közben újraindítás nélkül (hot-reload) kapcsolható Copilot konfiguráció.
Minden kapcsoló (Adv100/Adv0, Killzone/24h, SL ki/be, RL ki/be, Pending/Hybrid/Instant)
és minden TP/SL/Lot/Pending paraméter innen vezérelhető.
"""

import json
import os
import time
from dataclasses import asdict, dataclass

CONFIG_PATH = "/data/LGBM_copilot/state/copilot_config.json"
ACK_PATH = "/data/LGBM_copilot/state/copilot_config_ack.json"
UNLIMITED_CAP = 999


def resolve_free_cap(value, default: int = 0) -> int:
    """0 vagy <=0 => korlátlan (999), pozitív egész => pontos felhasználói korlát."""
    try:
        v = int(default if value is None else value)
    except (TypeError, ValueError):
        v = int(default)
    return UNLIMITED_CAP if v <= 0 else v


@dataclass
class CopilotConfig:
    # Fő BE / KI kapcsoló (alapértelmezett: False = STOP, biztonságos indulás!)
    trading_enabled: bool = False

    # Modell & Idősáv kapcsolók
    nn_profile: str = "adv100"          # "adv100" | "adv0"
    killzone_only: bool = True          # True = csak ICT Killzone, False = 24h
    sl_enabled: bool = True             # True = emberi MT5 beavatkozás-tanulás (SL) aktív
    rl_enabled: bool = True             # True = online RL súlyfrissítés aktív
    duelist_enabled: bool = True        # True = Tactical Duelist (PPO + 64-ágú PUCT-MCTS) vezérlés aktív
    wingman_mode: bool = True           # True = Szárnysegéd mód (0 kézi pozíciónál vár; kézi pozíciónál pending+pajzs+max 2 taktikai támogatás)
    use_btc_model: bool = False         # True = Legújabb BTC Twin modell stack (btc_asbait_gym_ppo_twin + online_rl BTC + meta_nn_btcusd_6hmm)
    btc_fa_lgbm_mcts_enabled: bool = True  # True = BTCUSD kizárólagos Fa-LGBM Parancsnok + BTC Taktikai MCTS lánc
    btc_wingman_autonomous: bool = True    # True = Szárnysegéd 0 kézi pozíciónál is önálló parancsnoki döntéseket hoz BTC-n
    sl_duelist_mode: bool = False          # True = Elszigetelt SL Duelist (Kentaur) segéd mód (0 kézinél nem nyit, külön .jsonl/.pkl)
    fortress_profile: str = "normal"       # "normal" | "rl_b_tqc" | "sandgrain" | "hybrid_poker" | "poker" | "pokermaster_v2" | "pokermaster_v3" | "pokermaster_v5"
    meta_engine: str = "meta_nn_hmm"    # Gyors Meta-NN+HMM (Qwen LLM eltávolítva)

    # Belépési mód kapcsoló
    entry_mode: str = "hybrid"          # "pending_only" | "hybrid" | "instant_only"

    # Profitzárás & Veszteségvédelem (TP / SL)
    tp_per_001: float = 0.0             # Egyedi pozíció TP (0.0 = kikapcsolva)
    sl_per_001: float = 0.0             # Egyedi pozíció SL (0.0 = kikapcsolva, negatív vagy abs USD)
    basket_tp: float = 0.50             # Teljes kosár profit-aratás ($)
    pair_prune_min: float = 0.15        # Páros nettó zárás ($)
    arena_reset_loss: float = 0.0       # Kosár veszteség-reset ($; 0.0 = KIKAPCSOLVA, nem törli a pozíciókat!)
    auto_basket_close: bool = True      # True = Automatikus kosár/trailing/HARVEST_BASKET zárás aktív; False = csak vészfék (-$10) véd, emberi kontroll!
    abandon_early_enabled: bool = True  # True = ABANDON_EARLY egyedi korai vágás engedélyezve; False = tiltva
    manual_exit_only: bool = False      # True = Csak Pilóta zár: TILOS minden automata zárás (nyerőben ÉS vesztőben is) ÉS minden SL/TP módosítás!

    # Pozíció & Lot méretezés
    max_pos: int = 10                   # Max nyitott pozíció
    max_pend: int = 10                  # Max nyitott pending megbízás
    lot_min: float = 0.01
    lot_max: float = 0.02

    # Pending geometria
    pend_rings: int = 2                 # Gyűrűk száma oldalanként (1..4)
    pend_dist_min: float = 40.0         # Első gyűrű távolsága ($)
    pend_ring_step: float = 20.0        # Gyűrűk közötti távolság ($)
    pend_vol_mult: float = 0.60         # Volatilitás-szorzó (0.0 = fix, >0 = táguló)

    # Döntési & belépési sebesség szorzó (1.0 = normál, 2.0..5.0 = gyorsabb ciklus & cooldown)
    speed_mult: float = 1.0

    # Paraméterezhető cooldown / profit-szünet (False vagy 0.0 = nulla cooldown, nincs megállás!)
    cooldown_enabled: bool = False
    cooldown_min: float = 0.0

    # Meta-vétó (False = csak információs/telemetria, nem vétózza némán a Twin PPO-t!)
    meta_veto_enabled: bool = False
    # Tiszta lap indulás (True = piacnyitáskor lezár minden bentragadt pozíciót/pendinget, majd False-ra áll)
    clean_slate_pending: bool = False

    # Oda-vissza visszaigazolási sorszám (panel → trader → ACK)
    config_seq: int = 0
    # Ébresztő jelzés (kényszerített cooldown-törlés és azonnali indulás)
    wake_seq: int = 0
    # Modell hot-reload jelzés (leállás nélküli modell-újratöltés)
    reload_seq: int = 0
    # Emberi azonnali kézi kosárzárás jelzés (panel 💰 Kosár Zárás Most → trader azonnali zárás + RL tanítás)
    manual_close_seq: int = 0


def load_copilot_config(path: str = CONFIG_PATH) -> CopilotConfig:
    if not os.path.exists(path):
        cfg = CopilotConfig()
        save_copilot_config(cfg, path)
        return cfg
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        valid_fields = {k: v for k, v in data.items() if k in CopilotConfig.__dataclass_fields__}
        if valid_fields.get("meta_engine") == "qwen_7b":
            valid_fields["meta_engine"] = "meta_nn_hmm"
        return CopilotConfig(**valid_fields)
    except Exception:
        return CopilotConfig()


def save_copilot_config(cfg: CopilotConfig, path: str = CONFIG_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)
    os.replace(tmp_path, path)


def get_config_mtime(path: str = CONFIG_PATH) -> float:
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


def write_config_ack(cfg: CopilotConfig, pid: int, ack_path: str = ACK_PATH, symbol: str = "", model_name: str = ""):
    os.makedirs(os.path.dirname(ack_path), exist_ok=True)
    _mp_s = "∞" if int(getattr(cfg, "max_pos", 0) or 0) <= 0 else str(int(cfg.max_pos))
    _mpd_s = "∞" if int(getattr(cfg, "max_pend", 0) or 0) <= 0 else str(int(cfg.max_pend))
    summary = (
        f"{symbol + ' | ' if symbol else ''}"
        f"{'AKTÍV' if cfg.trading_enabled else 'STOP'} | {cfg.nn_profile.upper()} | "
        f"KZ={cfg.killzone_only} | SL={cfg.sl_enabled} | RL={cfg.rl_enabled} | Duel={cfg.duelist_enabled} | Wing={'ON' if cfg.wingman_mode else 'OFF'} | "
        f"LGB_MCTS={'ON' if cfg.btc_fa_lgbm_mcts_enabled else 'OFF'} | AutoCmd={'ON' if cfg.btc_wingman_autonomous else 'OFF'} | SLDuel={'ON' if cfg.sl_duelist_mode else 'OFF'} | "
        f"Fortress={str(getattr(cfg, 'fortress_profile', 'normal') or 'normal').upper()} | "
        f"BClose={'ON' if cfg.auto_basket_close else 'OFF'} | Cut={'ON' if cfg.abandon_early_enabled else 'OFF'} | "
        f"ManExit={'ON' if getattr(cfg, 'manual_exit_only', False) else 'OFF'} | "
        f"{cfg.entry_mode} | MaxPos={_mp_s} | MaxPend={_mpd_s} | Lot={cfg.lot_min:.2f}-{cfg.lot_max:.2f} | "
        f"Basket=${cfg.basket_tp:.2f} | TP=${cfg.tp_per_001:.2f} | SL=${cfg.sl_per_001:.2f} | Spd={cfg.speed_mult:.2f}x | "
        f"CD={'OFF(0)' if (not cfg.cooldown_enabled or cfg.cooldown_min <= 0.0) else f'{cfg.cooldown_min:.1f}m'}"
    )
    payload = {
        "ack_seq": cfg.config_seq,
        "pid": pid,
        "ack_ts": time.time(),
        "symbol": symbol,
        "model_name": model_name,
        "trading_enabled": cfg.trading_enabled,
        "summary": summary,
    }
    tmp_path = ack_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, ack_path)


def read_config_ack(ack_path: str = ACK_PATH) -> dict:
    try:
        if os.path.exists(ack_path):
            with open(ack_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}
