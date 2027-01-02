#!/usr/bin/env python3
"""GAMA-All Context Engine P1 — tracks, verified cache, 1024-token context builder.

Track order (cheapest first):
  1. FAQ / gazetteer exact entity lookup (normalized token-bounded match)
  2. Verified answer cache (SQLite; vCache-style policy: only verified answers,
     confidence threshold, TTL, source-version invalidation, hit counters)
  3. Hybrid retrieval: BM25 + text-JEPA (dense) fused with RRF (k=60, 0.5/0.5)
  4. Context builder: deterministic 1024-token budget
     (system 48 + history 64 + question 48 + 3 x ~224 evidence + 140 reserve)

No external network/deps beyond torch, tokenizers, numpy.
"""
import json
import os
import re
import sqlite3
import time
import unicodedata
import hashlib
import numpy as np
import torch

from eval_retrieval import (bm25_tokens, BM25, ranks_to_metrics,
                            tokenize_to_tensor, encode_tensor, resolve_tokenizer)
from model import build_encoder_from_ckpt


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = s.replace("_", " ").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", s).strip()


def faq_norm(s: str) -> str:
    s = norm(s)
    s = s.replace("(", " ").replace(")", " ").replace("[", " ").replace("]", " ")
    return re.sub(r"\s+", " ", s).strip()


def _strip_punct(s: str) -> str:
    return s.strip(".,!?;:„“\"'()[]{}<>")


class VerifiedCache:
    """SQLite answer cache with verification policy (vCache-style, own implementation).

    Only entries written with verified=True and confidence >= min_conf are served.
    Entries expire after ttl_sec (default 7 days) and can be invalidated by source_id.
    """

    def __init__(self, path=":memory:", min_conf=0.8, ttl_sec=7 * 24 * 3600):
        self.path = path
        self.min_conf = min_conf
        self.ttl_sec = ttl_sec
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS answers (
            qhash TEXT PRIMARY KEY, query TEXT, answer TEXT, source_id TEXT,
            score REAL, verified INTEGER, created_at REAL, hits INTEGER DEFAULT 0)""")
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_source ON answers(source_id)")
        self.db.commit()
        self.stats = {"get": 0, "hit": 0, "put": 0, "rejected": 0, "invalidate": 0}

    @staticmethod
    def _h(q: str) -> str:
        return hashlib.sha1(norm(q).encode("utf-8")).hexdigest()

    def get(self, q: str):
        self.stats["get"] += 1
        h = self._h(q)
        row = self.db.execute(
            "SELECT query, answer, source_id, score, verified, created_at, hits FROM answers WHERE qhash=?",
            (h,)).fetchone()
        if not row:
            return None
        q0, ans, src, score, verified, created, hits = row
        if not verified or score < self.min_conf or (time.time() - created) > self.ttl_sec:
            return None
        self.db.execute("UPDATE answers SET hits=hits+1 WHERE qhash=?", (h,))
        self.db.commit()
        self.stats["hit"] += 1
        return {"answer": ans, "source_id": src, "score": score, "hits": hits + 1}

    def put(self, q: str, answer: str, source_id: str, score: float, verified: bool):
        self.stats["put"] += 1
        if not verified or score < self.min_conf or not answer.strip():
            self.stats["rejected"] += 1
            return False
        self.db.execute(
            "INSERT OR REPLACE INTO answers(qhash, query, answer, source_id, score, verified, created_at, hits) "
            "VALUES (?,?,?,?,?,?,?,0)",
            (self._h(q), q, answer, source_id, float(score), 1, time.time()))
        self.db.commit()
        return True

    def invalidate(self, source_id: str):
        cur = self.db.execute("DELETE FROM answers WHERE source_id=?", (source_id,))
        self.db.commit()
        self.stats["invalidate"] += cur.rowcount
        return cur.rowcount

    def drop_expired(self):
        cur = self.db.execute("DELETE FROM answers WHERE created_at < ?", (time.time() - self.ttl_sec,))
        self.db.commit()
        return cur.rowcount


class ContextBuilder:
    """Deterministic 1024-token context builder.

    Budget: system 48 + history 64 + question 48 + 3 x 224 evidence + 140 reserve = 1024.
    If separators push over budget, the last evidence chunk is trimmed token-by-token.
    """

    def __init__(self, tok_file, budget=1024, sys_b=48, hist_b=64, q_b=48,
                 n_chunks=3, chunk_b=224, reserve=140):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(resolve_tokenizer(tok_file))
        self.budget = budget
        self.sys_b = sys_b
        self.hist_b = hist_b
        self.q_b = q_b
        self.n_chunks = n_chunks
        self.chunk_b = chunk_b
        self.reserve = reserve

    def count(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False).ids)

    def _trunc(self, text: str, n: int) -> str:
        ids = self.tok.encode(text, add_special_tokens=False).ids[:n]
        return self.tok.decode(ids, skip_special_tokens=True)

    def build(self, question, evidence, system="", history=(), include_reserve=True):
        """evidence: list of (text, source_id) best-first. Returns dict with prompt + accounting."""
        sys_s = self._trunc(system or "Ti si GAMA asistent. Odgovori tačno na osnovu datih izvora i navedi izvor.", self.sys_b)
        hist_s = self._trunc(" ".join(history), self.hist_b) if history else ""
        q_s = self._trunc(question, self.q_b)
        parts = []
        if sys_s:
            parts.append("SISTEM: " + sys_s)
        if hist_s:
            parts.append("HISTORIJA: " + hist_s)
        parts.append("PITANJE: " + q_s)
        ev_lines = []
        used = self.count("\n".join(parts))
        reserve = self.reserve if include_reserve else 0
        limit = self.budget - reserve
        for i, (text, sid) in enumerate(evidence[:self.n_chunks]):
            head = f"[{i+1}] ({sid}) "
            room = self.chunk_b - self.count(head)
            chunk = self._trunc(text, max(1, room))
            line = head + chunk
            n = self.count(line)
            if used + n + 1 > limit:
                # trim chunk to remaining budget
                rem = limit - used - 1 - self.count(head)
                if rem < 8:
                    break
                chunk = self._trunc(text, rem)
                line = head + chunk
                n = self.count(line)
                if used + n + 1 > limit:
                    break
            ev_lines.append(line)
            used += n + 1
        if ev_lines:
            parts.append("IZVORI:\n" + "\n".join(ev_lines))
        parts.append("ODGOVOR:")
        prompt = "\n".join(parts)
        ntok = self.count(prompt)
        # hard guarantee
        while ntok > self.budget and ev_lines:
            ev_lines.pop()
            parts2 = [p for p in parts if not p.startswith("IZVORI:")]
            prompt = "\n".join(parts2[:-1] + (["IZVORI:\n" + "\n".join(ev_lines)] if ev_lines else []) + [parts[-1]])
            ntok = self.count(prompt)
        return {"prompt": prompt, "tokens": ntok, "n_evidence": len(ev_lines), "budget": self.budget}


class ContextEngine:
    def __init__(self, cards, fact_rows, tok_file, ckpt_path, model_src_dir=None,
                 device="cpu", cache_path=":memory:", q_max_len=48, lead_max_len=144,
                 k_rrf=60, w_bm25=0.5, w_dense=0.5, builder_budget=1024):
        if model_src_dir and model_src_dir not in os.sys.path:
            os.sys.path.insert(0, model_src_dir)
        self.cards = cards
        self.card_by = {c["id"]: c for c in cards}
        self.ids = [c["id"] for c in cards]
        self.pos = {cid: i for i, cid in enumerate(self.ids)}
        self.fact_rows = fact_rows
        self.fact_offset = len(cards)
        self.docs = [self.card_by[i]["entity"] + " " + self.card_by[i]["lead"] for i in self.ids]
        self.docs += [f["entity"] + " " + f["gold"] for f in fact_rows]
        self.doc_source = [f"card:{i}" for i in self.ids] + [f"fact70:{i}" for i in range(len(fact_rows))]

        # FAQ / gazetteer maps: parenthetical-normalized entity -> doc index
        self.faq_map = {}
        for i, c in enumerate(cards):
            k = faq_norm(c["entity"])
            if k and (k not in self.faq_map or len(c["entity"]) < len(cards[self.faq_map[k]]["entity"])):
                self.faq_map[k] = i
        self.faq_fact_map = {}
        for i, f in enumerate(fact_rows):
            k = faq_norm(f["entity"])
            if k:
                self.faq_fact_map[k] = self.fact_offset + i
        self.faq_keys = set(self.faq_map) | set(self.faq_fact_map)
        self.faq_maxlen = max((len(k.split()) for k in self.faq_keys), default=0)

        t0 = time.time()
        self.bm25 = BM25([bm25_tokens(s) for s in self.docs])
        self.bm25_build_sec = time.time() - t0

        self.device = device
        self.enc, self.ck = build_encoder_from_ckpt(ckpt_path, device=device)
        ck_args = self.ck.get("args", {}) if isinstance(self.ck, dict) else {}
        self.q_max_len = int(ck_args.get("q_max_len", q_max_len))
        self.lead_max_len = int(ck_args.get("lead_max_len", lead_max_len))
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(resolve_tokenizer(tok_file))
        self.pad = self.tok.token_to_id("<pad>") or 0
        self.bos = self.tok.token_to_id("<s>") or 1
        self.builder = ContextBuilder(tok_file, budget=builder_budget)
        self.cache = VerifiedCache(cache_path)
        self.k_rrf = k_rrf
        self.w_bm25 = w_bm25
        self.w_dense = w_dense
        self.doc_emb = None  # lazily built (dense)
        self.doc_emb_sec = None

    # ---------------- dense index ----------------
    def build_dense_index(self, batch_size=256):
        t0 = time.time()
        tl = tokenize_to_tensor(self.tok, self.docs, self.lead_max_len, pad_id=self.pad, bos_id=self.bos)
        self.doc_emb = encode_tensor(self.enc, tl, self.device, batch_size, self.lead_max_len).to(self.device)
        self.doc_emb_sec = time.time() - t0
        return self.doc_emb

    def encode_queries(self, texts, batch_size=256):
        tq = tokenize_to_tensor(self.tok, texts, self.q_max_len, pad_id=self.pad, bos_id=self.bos)
        return encode_tensor(self.enc, tq, self.device, batch_size, self.q_max_len).to(self.device)

    # ---------------- FAQ / gazetteer ----------------
    def faq_lookup(self, question, prefer_fact=False):
        words = faq_norm(question).split()
        nw = len(words)
        best = None  # (L, len(cand), end_idx, cand)
        for L in range(min(self.faq_maxlen, nw), 0, -1):
            for i in range(0, nw - L + 1):
                cand = _strip_punct(" ".join(words[i:i + L]))
                if len(cand) >= 2 and cand in self.faq_keys:
                    sk = (L, len(cand), -i)
                    if best is None or sk > best[:3]:
                        best = (L, len(cand), -i, cand)
        if not best:
            return None
        key = best[3]
        if prefer_fact and key in self.faq_fact_map:
            idx = self.faq_fact_map[key]
        elif key in self.faq_fact_map:
            idx = self.faq_fact_map[key]
        else:
            idx = self.faq_map[key]
        doc = self.docs[idx]
        ent = self.card_by[self.ids[idx]]["entity"] if idx < self.fact_offset else self.fact_rows[idx - self.fact_offset]["entity"]
        lead = doc[len(ent):].strip()
        return {"idx": idx, "source_id": self.doc_source[idx], "entity": ent, "answer": lead, "score": 1.0}

    # ---------------- hybrid retrieval ----------------
    def hybrid_search(self, question, q_vec=None, top_k=10, cand_k=200):
        qt = bm25_tokens(question)
        sc = self.bm25.scores_sparse(qt)
        bm_sorted = sorted(sc.items(), key=lambda x: -x[1])[:cand_k]
        bm_rank = {int(d): r + 1 for r, (d, _) in enumerate(bm_sorted)}
        if q_vec is None:
            q_vec = self.encode_queries([question])[0]
        sim = self.doc_emb @ q_vec
        vals, inds = torch.topk(sim, k=min(cand_k, sim.numel()))
        md_rank = {int(d): r + 1 for r, d in enumerate(inds.tolist())}
        cand = set(bm_rank) | set(md_rank)
        k = self.k_rrf
        scored = []
        for d in cand:
            rb = bm_rank.get(d, 10 ** 6)
            rm = md_rank.get(d, 10 ** 6)
            s = (self.w_bm25 / (k + rb) if rb < 10 ** 6 else 0.0) + (self.w_dense / (k + rm) if rm < 10 ** 6 else 0.0)
            scored.append((d, s, rb, rm))
        scored.sort(key=lambda x: -x[1])
        # normalize RRF score to [0,1] approx for cache confidence/margin
        if scored:
            top = scored[0][1]
            second = scored[1][1] if len(scored) > 1 else 0.0
            margin = (top - second) / top if top > 0 else 0.0
            conf = min(1.0, 0.5 * (top * (k + 1)) + 0.5 * min(1.0, margin * 2))
            scored = [(d, s, rb, rm, s / top if top > 0 else 0.0) for d, s, rb, rm in scored]
        return scored[:top_k], conf if scored else 0.0

    def retrieve(self, question, history=(), system="", use_cache=True, use_faq=True, prefer_fact_for_faq=True,
                 build_context=True):
        """Full pipeline. Returns result dict with track, evidence, context, latency_ms."""
        t0 = time.perf_counter()
        out = {"query": question, "track": None, "latency_ms": {}}
        # 1. FAQ / gazetteer exact
        faq = self.faq_lookup(question) if use_faq else None
        if faq:
            out["track"] = "faq"
            out["faq"] = faq
            ev = [(faq["answer"], faq["source_id"])]
            out["evidence"] = ev
            t1 = time.perf_counter()
            if build_context:
                out["context"] = self.builder.build(question, ev, system=system, history=history)
            out["latency_ms"]["context"] = (time.perf_counter() - t1) * 1000
            out["latency_ms"]["retrieval"] = (t1 - t0) * 1000
            out["latency_ms"]["total"] = (time.perf_counter() - t0) * 1000
            return out
        # 2. verified cache
        if use_cache:
            hit = self.cache.get(question)
            if hit:
                out["track"] = "cache"
                out["cache"] = hit
                ev = [(hit["answer"], hit["source_id"])]
                out["evidence"] = ev
                t1 = time.perf_counter()
                if build_context:
                    out["context"] = self.builder.build(question, ev, system=system, history=history)
                out["latency_ms"]["context"] = (time.perf_counter() - t1) * 1000
                out["latency_ms"]["retrieval"] = (t1 - t0) * 1000
                out["latency_ms"]["total"] = (time.perf_counter() - t0) * 1000
                return out
        # 3. hybrid RRF
        t1 = time.perf_counter()
        hits, conf = self.hybrid_search(question)
        t2 = time.perf_counter()
        ev = [(self.docs[d][len(self.card_by[self.ids[d]]["entity"]):].strip()
               if d < self.fact_offset else self.docs[d][len(self.fact_rows[d - self.fact_offset]["entity"]):].strip(),
               self.doc_source[d]) for d, s, rb, rm, rel in hits[:self.builder.n_chunks]]
        out["track"] = "hybrid_rrf"
        out["evidence"] = ev
        out["rrf_conf"] = conf
        out["top_hits"] = [{"idx": d, "source_id": self.doc_source[d], "score": s,
                            "bm25_rank": rb, "dense_rank": rm} for d, s, rb, rm, rel in hits[:10]]
        out["latency_ms"]["retrieval"] = (t2 - t1) * 1000
        if build_context:
            tc = time.perf_counter()
            out["context"] = self.builder.build(question, ev, system=system, history=history)
            out["latency_ms"]["context"] = (time.perf_counter() - tc) * 1000
        out["latency_ms"]["total"] = (time.perf_counter() - t0) * 1000
        return out
