#!/usr/bin/env python3
"""
tech_chart_rag_connector.py
===========================
Híd a /data/tech_chart_elemzo RAG tudásbázis és a Scalper Copilot / SMC Robot között.

Funkciók:
  - Intézményi SMC és technikai chart minták keresése (FTS5 kulcsszavas és all-MiniLM GPU szemantikus keresés).
  - Setup blueprint lekérdezés (Unicorn, Turtle Soup, Order Block, FVG, Bulldozer Squeeze).
  - Érvénytelenítési és zóna szabályok biztosítása a végrehajtó robotnak (smc_live_trader.py).
  - Parancssoros és programozott (Python import) felület.
"""

import os
import sys
import json
import sqlite3
import logging
from typing import List, Dict, Any, Optional

BASE_DIR = "/data/tech_chart_elemzo"
DB_PATH = os.path.join(BASE_DIR, "tech_chart_rag.db")
CONCEPT_MAP_PATH = os.path.join(BASE_DIR, "concept_map_tech_chart.json")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

logger = logging.getLogger("TechChartRAG")

class TechChartRAGConnector:
    _instance = None
    _embed_model = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(TechChartRAGConnector, cls).__new__(cls)
        return cls._instance

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._concept_map = None

    @property
    def concept_map(self) -> dict:
        if self._concept_map is None:
            if os.path.exists(CONCEPT_MAP_PATH):
                try:
                    with open(CONCEPT_MAP_PATH, "r", encoding="utf-8") as f:
                        self._concept_map = json.load(f)
                except Exception as e:
                    logger.warning(f"Failed to load concept map: {e}")
                    self._concept_map = {}
            else:
                self._concept_map = {}
        return self._concept_map

    def _get_embedding_model(self):
        if TechChartRAGConnector._embed_model is None:
            try:
                from sentence_transformers import SentenceTransformer
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
                TechChartRAGConnector._embed_model = SentenceTransformer(MODEL_NAME, device=device)
            except Exception as e:
                logger.error(f"Cannot load sentence transformer: {e}")
                return None
        return TechChartRAGConnector._embed_model

    def search_keyword(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """FTS5 kulcsszavas keresés az SQLite adatbázisban."""
        if not os.path.exists(self.db_path):
            logger.error(f"DB not found at {self.db_path}")
            return []

        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        results = []
        try:
            words = [w for w in query.replace("'", "").replace('"', '').split() if len(w) > 1]
            if words:
                clean_q = " OR ".join([f'"{w}"' for w in words])
                sql = """
                    SELECT c.id, c.repo, c.path, c.chunk_name, c.chunk_type, c.line_start, c.line_end, c.content
                    FROM chunks_fts f
                    JOIN chunks c ON f.rowid = c.id
                    WHERE chunks_fts MATCH ?
                    LIMIT ?
                """
                cur.execute(sql, (clean_q, top_k))
                rows = cur.fetchall()
            else:
                rows = []
        except Exception:
            cur.execute("""
                SELECT id, repo, path, chunk_name, chunk_type, line_start, line_end, content
                FROM chunks
                WHERE content LIKE ?
                LIMIT ?
            """, (f"%{query}%", top_k))
            rows = cur.fetchall()
        finally:
            conn.close()

        for r in rows:
            results.append({
                "id": r[0],
                "repo": r[1],
                "path": r[2],
                "chunk_name": r[3],
                "chunk_type": r[4],
                "line_start": r[5],
                "line_end": r[6],
                "content": r[7]
            })
        return results

    def search_semantic(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Szemantikus vektorkeresés MiniLM embedding alapján."""
        if not os.path.exists(self.db_path):
            return []
        model = self._get_embedding_model()
        if model is None:
            return self.search_keyword(query, top_k=top_k)

        import numpy as np
        q_emb = model.encode([query], normalize_embeddings=True)[0]

        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT id, repo, path, chunk_name, chunk_type, line_start, line_end, content, embedding FROM chunks WHERE embedding IS NOT NULL")
        rows = cur.fetchall()
        conn.close()

        if not rows:
            return []

        scored = []
        for r in rows:
            cid, repo, path, cname, ctype, lstart, lend, content, emb_bytes = r
            emb = np.frombuffer(emb_bytes, dtype=np.float32)
            score = float(np.dot(q_emb, emb))
            scored.append((score, {
                "id": cid,
                "repo": repo,
                "path": path,
                "chunk_name": cname,
                "chunk_type": ctype,
                "line_start": lstart,
                "line_end": lend,
                "content": content,
                "score": score
            }))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item[1] for item in scored[:top_k]]

    def get_setup_blueprint(self, setup_type: str) -> Dict[str, Any]:
        """
        Lekéri a setup intézményi mintáit a RAG-ból és kiegészíti a végrehajtási szabályokkal.
        Támogatott típusok: TURTLE_SOUP, UNICORN, ORDER_BLOCK, FVG, BULLDOZER_SQUEEZE.
        """
        st = setup_type.upper()
        if "TURTLE" in st or "SWEEP" in st:
            rag_docs = self.search_keyword("turtle soup liquidity sweep run", top_k=3)
            return {
                "setup": "TURTLE_SOUP",
                "grade": "A+",
                "description": "Likviditási söprés (BSL/SSL Sweep) és azonnali visszateszt.",
                "entry_rule": "Csak közvetlen visszatöréskor (< 1.50$ XAU vagy < 50$ BTC a swept szinttől).",
                "invalidation_sl": "A söprő kanóc (wick) csúcsa/alja +/- 0.2 ATR védőtávval.",
                "target_tp": "Ellenkező oldali belső likviditási medence (1.8R - 2.5R).",
                "bulldozer_compat": True,
                "default_pending_mode": "REVERT_LIMIT", # Sweep utáni visszahúzás fogása limit fallal
                "rag_references": [{"repo": d["repo"], "path": d["path"], "name": d["chunk_name"]} for d in rag_docs]
            }
        elif "UNICORN" in st:
            rag_docs = self.search_keyword("unicorn model breaker block fair value gap", top_k=3)
            return {
                "setup": "UNICORN_MODEL",
                "grade": "A++",
                "description": "Breaker Block és átfedő Fair Value Gap (FVG) együttes tesztje.",
                "entry_rule": "A Breaker és FVG metszetének belső zónájában.",
                "invalidation_sl": "A Breaker zóna külső határa.",
                "target_tp": "Makro H1 mennyezet/padló (min. 2.0R).",
                "bulldozer_compat": True,
                "default_pending_mode": "BREAKOUT_MAGNET", # Kitörési hullám gyors kísérése
                "rag_references": [{"repo": d["repo"], "path": d["path"], "name": d["chunk_name"]} for d in rag_docs]
            }
        elif "BULLDOZER" in st or "SQUEEZE" in st or "CLAMP" in st:
            return {
                "setup": "BULLDOZER_SQUEEZE",
                "grade": "INSTITUTIONAL_DOM_EXPLOIT",
                "description": "Aszimmetrikus likviditási szorítás (Order Book Clamp) pending limit és stop kísérővel.",
                "mechanism": "1 éles piaci belépés + 1 kísérő pending Buy Limit lent (riasztó fal) és Buy Stop fent (kitörési mágnes).",
                "step_rule": "Árfolyam haladásakor (+0.40$ lépés) a pending limit feljebb léptetése, beszorítva a bróker MM botját.",
                "lot_size": 0.01,
                "safety_lock": "CEASE_FIRE azonnali törlés a pozíció zárásakor."
            }
        else:
            rag_docs = self.search_keyword(setup_type, top_k=2)
            return {
                "setup": setup_type,
                "grade": "STANDARD_SMC",
                "rag_references": [{"repo": d["repo"], "path": d["path"], "name": d["chunk_name"]} for d in rag_docs]
            }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Tech Chart RAG Connector")
    parser.add_argument("--query", "-q", type=str, help="Keresési kifejezés")
    parser.add_argument("--semantic", "-s", action="store_true", help="Szemantikus keresés használata")
    parser.add_argument("--setup", type=str, help="Setup blueprint lekérése")
    parser.add_argument("--top_k", "-k", type=int, default=3, help="Találatok száma")
    args = parser.parse_args()

    connector = TechChartRAGConnector()
    if args.setup:
        bp = connector.get_setup_blueprint(args.setup)
        print(json.dumps(bp, indent=2, ensure_ascii=False))
    elif args.query:
        if args.semantic:
            hits = connector.search_semantic(args.query, top_k=args.top_k)
        else:
            hits = connector.search_keyword(args.query, top_k=args.top_k)
        print(f"\n🔍 Találatok ({len(hits)} db) a '{args.query}' keresésre:")
        for idx, h in enumerate(hits, 1):
            print(f"[{idx}] 📁 {h['repo']} | {h['path']} : {h['chunk_name']}")
            print(f"    {h['content'][:150]}...\n")
    else:
        print("Kérem adjon meg egy --query vagy --setup paramétert!")
