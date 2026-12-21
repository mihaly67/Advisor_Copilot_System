import sqlite3
import json
import time
import os

now_iso = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
now_ts = time.time()

# 1. State session file
session_path = '/data/LGBM_copilot/state/session_20261118_hmm_and_tra_tcn_responsiveness_universal_fix.md'
session_content = """# Session 2026-11-18: HMM és TRA-TCN Reszponzivitási Gyökérok Feltárás és Univerzális Tudástár Javítás

## 1. Kontextus és Problémafelvetés
Éles US500 tesztelés során két kritikus hibát azonosított a felhasználó:
1. **HMM horizontok:** Az 5m és 10m horizontok indokolatlanul folyamatosan CHOP/FLAT állapotban ragadtak.
2. **TRA-TCN 1m reszponzivitás:** 3 egymást követő határozott 1 perces eső (short) gyertya után is a modell megingathatatlanul LONG-ban maradt, ami skalpolásnál elfogadhatatlan fáziskésést okozott.

A felhasználói elvárás:
- A modellrendszer készítésének módszertanát úgy kell javítani a teljes tudástárban (Cortex, MegaMemory KG, YantrikDB, markdown specifikációk), hogy az **bármely instrumentumra (US500, EURUSD, BTCUSD, XAUUSD)** érvényes és reprodukálható legyen.

## 2. Azonosított Gyökérokok és Megoldások

### A. HMM: Miért ragadt FLAT-ban 5m/10m-en?
* **Chapman-Kolmogorov propagáció hiánya:** A korábbi kód az 5m és 10m horizontokon nem a Markov átmeneti mátrix hatványozását számolta, hanem egy heurisztikus makró küszöböt (`diff_15 <= -0.0020`, `ret_15 <= -0.0035`). Mivel US500-on a 15 perces elmozdulás ritkán érte el a fix 25 pontot, a modell mereven `RANGE`-nek látta a piacot, és hardkódolt `p_chop = 0.44, p_long = 0.28, p_short = 0.28` (CHOP/FLAT) értéket adott.
* **Javítás:**
  1. Chapman-Kolmogorov állapotpropagáció: $\\gamma_{t+k} = \\gamma_t \\cdot P^k$, ahol $k \\in \\{5, 10, 15\\}$.
  2. ATR-normalizált impulzus fúzió: 60% Markov eloszlás + 40% ATR-rel normalizált short/long lendület.
  3. Statikus pont/dollár határok azonnali megszüntetése, átállás dinamikus ATR-skálázásra ($\\Delta P / \\text{ATR}$).

### B. TRA-TCN 1m: Miért maradt LONG-ban 3 short gyertya után?
* **A `shift(1)` fáziskésés:** A feature pipeline végén lévő `feat.shift(1)` miatt az élő modell soha nem látta az éppen lezárult legfrissebb gyertyát.
* **Túl hosszú simítások:** A 10–20 perces mozgóátlagok (`ret_10`, `ret_20`, `cmo_14`) és a 10-es szekvenciahossz miatt 8 korábbi zöld gyertya után 2-3 piros gyertya súlya elenyészett.
* **Javítás:**
  1. Gyors idősíkokra (1m, 2m, 3m) betanítottuk a 10 ultra-gyors mikro-feature készletet (`FAST_MICRO_FEATURES`: `ret_1, ret_2, ret_3, body_ratio, close_pos, candle_streak_3, instant_accel, flow_delta, laguerre_fast, atr_pct`).
  2. Szekvenciahossz minimalizálása: `seq_len = 4, max_bars = 3`, zéró lag (`shift(0)`).
  3. **Zero-Lag Streak Guard:** Ha 3 egymást követő gyertya piros, a Long szavazat azonnal és kényszerítve 0-ra vált (`bull_votes = 0`). A konszenzus azonnal átbillen SHORT-ba vagy FLAT-ba.

## 3. Ellenőrzött Verifikáció
- Szimulált 3 short gyertya esés: Konszenzus azonnal átváltott `SHORT`-ra (Agreement: 0 Long, 3 Short, 2 Hold).
- Éles stack újraindítva: Minden modul (Bridge, MT5, TV Chart, HMM Panel, Trading Panel, Indicator, Advisor, Watchdog) stabilan fut.
"""

with open(session_path, 'w', encoding='utf-8') as f:
    f.write(session_content)
print('Wrote session file successfully.')

# 2. CortexDB frissites
cortex_path = '/data/LGBM_copilot/data/cortexdb_shared.db'
conn_cortex = sqlite3.connect(cortex_path)
cur_c = conn_cortex.cursor()

with open('/data/LGBM_copilot/docs/INSTRUMENT_ADAPTATION_METHODOLOGY.md', 'r', encoding='utf-8') as f:
    methodology_doc_content = f.read()

cur_c.execute('''
INSERT OR REPLACE INTO documents (id, title, content, source_url, version, author, metadata, acl, created_at, updated_at)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
''', (
    'doc_methodology_adaptation_all_instruments',
    'Univerzális Modellrendszer Készítési Módszertan Bármely Instrumentumra (HMM Chapman-Kolmogorov és Zero-Lag TRA-TCN)',
    methodology_doc_content,
    '/data/LGBM_copilot/docs/INSTRUMENT_ADAPTATION_METHODOLOGY.md',
    2,
    'Antigravity Core',
    json.dumps({
        'tags': ['methodology', 'hmm', 'tra_tcn', 'universal', 'us500', 'eurusd', 'btcusd', 'xauusd', 'streak_guard', 'chapman_kolmogorov'],
        'verified_date': '2026-11-18'
    }),
    'public',
    now_iso,
    now_iso
))
conn_cortex.commit()
print('Updated doc_methodology_adaptation_all_instruments in CortexDB.')
conn_cortex.close()

# 3. Knowledge Graph (knowledge_graph.db) frissites
kg_path = '/data/LGBM_copilot/data/knowledge_graph.db'
conn_kg = sqlite3.connect(kg_path)
cur_kg = conn_kg.cursor()

cur_kg.execute('''
UPDATE concepts
SET summary = 'Univerzális, 6 lépéses kvantitatív pipeline bármely instrumentumra (US500, EURUSD, BTCUSD, XAUUSD). Tartalmazza a Chapman-Kolmogorov Markov-propagációt a HMM-ben és a Zero-Lag Streak Guard FAST_MICRO architektúrát a TRA-TCN-ben.',
    why = 'Megakadályozza a HMM 5m/10m indokolatlan FLAT beragadását és kiküszöböli a TRA-TCN 1m shift(1) fáziskésését, biztosítva az azonnali reakciót 3 short gyertya esetén.',
    file_refs = ?,
    updated_at = ?
WHERE id = 'concept_multi_instrument_adaptation_framework'
''', (json.dumps(['/data/LGBM_copilot/docs/INSTRUMENT_ADAPTATION_METHODOLOGY.md', '/data/LGBM_copilot/state/SYSTEM_ARCHITECTURE_AND_REPAIR_INSTRUCTIONS.md']), now_ts))

cur_kg.execute('''
UPDATE concepts
SET summary = 'O(K^2) pont-az-időben Rabiner HMM rejtett rezsim osztályozó és Chapman-Kolmogorov eloszlás relaxáció (gamma_{t+k} = gamma_t * P^k) ATR-skálázott elmozdulásfúzióval. Megszünteti a merev küszöbök miatti CHOP/FLAT beragadást.',
    why = 'Horizontokon (1m, 2m, 3m, 5m, 10m) pontos jövőbeli valószínűségeket ad, automatikusan skálázódik bármilyen árfolyamszinthez (BTCUSD 90k, US500 7.3k, EURUSD 1.05).',
    file_refs = ?,
    updated_at = ?
WHERE id = 'concept_rabiner_causal_forward_hmm'
''', (json.dumps(['/data/LGBM_copilot/src/advisor/horizon_models.py', '/data/LGBM_copilot/src/models/hmm_regime_model.py']), now_ts))

cur_kg.execute('''
UPDATE concepts
SET summary = 'Ultra-reszponzív 1 perces mikro-skalpoló TRA-TCN modell 10 FAST_MICRO_FEATURES feature-rel, seq_len=4, max_bars=3, zéró fáziskéséssel (nincs shift(1)) és beépített Zero-Lag Streak Guard-dal.',
    why = 'Közvetlenül és késedelem nélkül reagál: 3 short gyertya esetén azonnal letiltja a Long szavazatot és átbillen SHORT-ba.',
    file_refs = ?,
    updated_at = ?
WHERE id = 'tra-tcn-1m-model'
''', (json.dumps(['/data/LGBM_copilot/src/advisor/tra_tcn_mtf.py', '/data/LGBM_copilot/src/training/train_fast_micro_tra.py']), now_ts))

cur_kg.execute('''
INSERT OR REPLACE INTO concepts (id, name, kind, summary, why, file_refs, parent_id, importance, domain, created_at, updated_at)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
''', (
    'concept_zero_lag_price_action_streak_guard',
    'Zero-Lag Price Action Streak Guard',
    'rule',
    'Kényszerített szavazattiltó védelmi mechanizmus: 3 egymást követő azonos színű mikrogyertya esetén a hálózat ellentétes irányú szavazata azonnal 0-ra nullázódik.',
    'Megakadályozza, hogy régebbi gyertyák simítása miatt a modell a piaci esés ellenére Long-ban ragadjon.',
    json.dumps(['/data/LGBM_copilot/src/advisor/tra_tcn_mtf.py']),
    'tra-tcn-1m-model',
    0.95,
    'advisor',
    now_ts,
    now_ts
))

cur_kg.execute('''
INSERT OR REPLACE INTO edges (from_id, to_id, relation, description, strength, created_at)
VALUES (?, ?, ?, ?, ?, ?)
''', (
    'tra-tcn-1m-model',
    'concept_zero_lag_price_action_streak_guard',
    'guarded_by',
    'A TRA-TCN 1M modell azonnali védelmet élvez a Zero-Lag Streak Guard által 3 gyertyás sorozatoknál',
    1.0,
    now_ts
))

conn_kg.commit()
print('Updated concepts and edges in Knowledge Graph.')
conn_kg.close()

# 4. YantrikDB frissites
yantrik_path = '/data/LGBM_copilot/data/yantrikdb_cognitive'
conn_y = sqlite3.connect(yantrik_path)
cur_y = conn_y.cursor()

memories = [
    (
        'mem_hmm_chapman_kolmogorov_flat_fix_20261118',
        'episodic',
        'HMM 5M/10M Horizont Javítás: A HMM sosem használhat heurisztikus fix százalékos küszöböket, mert azok US500 vagy kis volatilitás esetén örökös FLAT/CHOP beragadáshoz vezetnek. A helyes eljárás: Chapman-Kolmogorov állapotátmenet propagáció (gamma_{t+k} = gamma_t * P^k) és ATR-normalizált árfolyam impulzus fúzió (Delta_P / ATR). Ezzel bármely instrumentumon (US500, EURUSD, BTCUSD, XAUUSD) megbízhatóan működik.',
        now_ts,
        now_ts,
        0.98,
        'knowledge',
        json.dumps({'tag': 'hmm_fix', 'module': 'horizon_models.py', 'verified': True})
    ),
    (
        'mem_tra_tcn_1m_responsiveness_streak_guard_20261118',
        'episodic',
        'TRA-TCN 1M Reszponzivitási Szabály: Skalpolásnál szigorúan tilos a shift(1) fáziskésés és a 10-20 perces lassú simítások használata az 1m idősíkon. A helyes módszertan a FAST_MICRO_FEATURES (10 mikro-feature), szűk ablak (seq_len=4, max_bars=3) és a hardveres Zero-Lag Price Action Streak Guard, ami 3 piros gyertya után azonnal tiltja a Long szavazatot (bull_votes = 0) és átfordítja a konszenzust Shortba.',
        now_ts,
        now_ts,
        0.99,
        'knowledge',
        json.dumps({'tag': 'tra_tcn_fast_micro', 'module': 'tra_tcn_mtf.py', 'verified': True})
    ),
    (
        'mem_universal_instrument_adaptation_framework_20261118',
        'semantic',
        'Univerzális Modell Készítési Rendszer Bármely Instrumentumra: 6 lépéses gyártósor: 1. Nyers tick/M1 adatgyűjtés és Dollar Bar mintavételezés. 2. 4-állapotú Forward HMM illesztés és Chapman-Kolmogorov propagáció. 3. Fast Micro TRA-TCN Optuna mélytanítás zéró késleltetéssel. 4. Zero-Lag Streak Guard és ATR-skálázott szavazó fúzió. 5. Valós idejű MT5 bridge és Python vezérlőpult integráció. 6. Out-of-sample és élő számlás verifikáció.',
        now_ts,
        now_ts,
        0.95,
        'architecture',
        json.dumps({'doc': '/data/LGBM_copilot/docs/INSTRUMENT_ADAPTATION_METHODOLOGY.md'})
    )
]

for rid, m_type, text, c_at, u_at, imp, ns, meta in memories:
    cur_y.execute('''
    INSERT OR REPLACE INTO memories (rid, type, text, created_at, updated_at, last_access, importance, namespace, metadata)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (rid, m_type, text, c_at, u_at, u_at, imp, ns, meta))

conn_y.commit()
print('Inserted memories into YantrikDB.')
conn_y.close()
print('All knowledge repositories updated successfully.')
