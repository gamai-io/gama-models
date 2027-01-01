#!/usr/bin/env python3
"""Bench GAMA-All Context Engine P1 on Kaggle T4: tracks + cache + 1024 builder."""
import glob, json, os, sys, time, random, math
import numpy as np
import torch

_hits = glob.glob("/kaggle/input/**/engine.py", recursive=True)
BASE = os.path.dirname(_hits[0]) if _hits else "/kaggle/input/gama-tj"
sys.path.insert(0, BASE)
print("BASE", BASE, flush=True)

from engine import ContextEngine, VerifiedCache, norm
from eval_retrieval import bm25_tokens, ranks_to_metrics

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
OUT = "/kaggle/working/context_engine_bench.json"

cards = [json.loads(l) for l in open(f"{BASE}/cards.jsonl")]
queries = [json.loads(l) for l in open(f"{BASE}/queries.jsonl")]
fact70 = [json.loads(l) for l in open(f"{BASE}/fact70.jsonl")]
splits = json.load(open(f"{BASE}/splits.json"))
card_by = {c["id"]: c for c in cards}
held = [q for q in queries if q["split"] == "heldout"]
cross = [q for q in queries if q["split"] == "cross_template"]
print("loaded", len(cards), len(held), len(cross), len(fact70), flush=True)

t0 = time.time()
eng = ContextEngine(cards, fact70, f"{BASE}/tokenizer.json", f"{BASE}/ckpt.pt", device="cuda")
print("engine init", round(time.time() - t0, 1), "bm25_build", round(eng.bm25_build_sec, 1), flush=True)
t1 = time.time()
eng.build_dense_index()
print("dense index", round(eng.doc_emb_sec, 1), "s total since t1", round(time.time() - t1, 1), flush=True)

# ---------------- full-set retrieval metrics (BM25 / JEPA / RRF / FAQ) ----------------
res = {"engine_init_sec": round(time.time() - t0, 1), "bm25_build_sec": round(eng.bm25_build_sec, 1),
       "dense_index_sec": round(eng.doc_emb_sec, 1), "n_docs": len(eng.docs), "metrics": {}}
K = eng.k_rrf
for name, qlist, gold, txtkey in [
    ("heldout", held, [eng.pos[q["card_id"]] for q in held], "text"),
    ("cross", cross, [eng.pos[q["card_id"]] for q in cross], "text"),
    ("fact70", fact70, [eng.fact_offset + i for i in range(len(fact70))], "q"),
]:
    texts = [q[txtkey] for q in qlist]
    qe = eng.encode_queries(texts)
    qe_g = qe.to("cuda")
    ce_t = eng.doc_emb.to("cuda").t()
    faq_ok = 0; bm_r = []; md_r = []; rrf_r = []
    bm_only_top = []; t_lat = []
    for i, (q, g) in enumerate(zip(qlist, gold)):
        # FAQ/gazetteer
        f = eng.faq_lookup(texts[i])
        if f and f["idx"] == g:
            faq_ok += 1
        ts = time.perf_counter()
        qt = bm25_tokens(texts[i])
        sc = eng.bm25.scores_sparse(qt)
        bm_sorted = sorted(sc.items(), key=lambda x: -x[1])[:200]
        bm_rank = {int(d): r + 1 for r, (d, _) in enumerate(bm_sorted)}
        bm_rank.setdefault(g, 1 + sum(1 for v in sc.values() if v > sc.get(g, 0.0)))
        bm_r.append(bm_rank[g])
        sim = (eng.doc_emb @ qe[i]).float()
        vals, inds = torch.topk(sim, k=min(200, sim.numel()))
        md_rank = {int(d): r + 1 for r, d in enumerate(inds.tolist())}
        md_rank.setdefault(g, 1 + int((sim > sim[g]).sum().item()))
        md_r.append(md_rank[g])
        cand = set(bm_rank) | set(md_rank)
        gs = (0.5 / (K + bm_rank.get(g, 1e6))) + (0.5 / (K + md_rank.get(g, 1e6)))
        rk = 1 + sum(1 for d in cand if d != g and
                     ((0.5 / (K + bm_rank.get(d, 1e6))) + (0.5 / (K + md_rank.get(d, 1e6)))) > gs)
        rrf_r.append(rk)
        t_lat.append((time.perf_counter() - ts) * 1000)
    res["metrics"][name] = {
        "n": len(qlist),
        "bm25": ranks_to_metrics(bm_r), "jepa": ranks_to_metrics(md_r), "rrf": ranks_to_metrics(rrf_r),
        "faq_hit@1": faq_ok / len(qlist),
        "rrf_plus_faq_hit@1": (sum(1 for r in rrf_r if r <= 1) + faq_ok) / len(qlist),
        "latency_ms": {"p50": round(float(np.median(t_lat)), 2), "p95": round(float(np.percentile(t_lat, 95)), 2)},
    }
    print(name, json.dumps({k: v for k, v in res["metrics"][name].items() if k not in ("bm25", "jepa", "rrf")}),
          "bm25", round(res["metrics"][name]["bm25"]["hit@1"], 3),
          "jepa", round(res["metrics"][name]["jepa"]["hit@1"], 3),
          "rrf", round(res["metrics"][name]["rrf"]["hit@1"], 3), flush=True)

# ---------------- bench 200 (full pipeline, context builder, cache) ----------------
rng = random.Random(20270102)
bench = []
bench += [("heldout", q, eng.pos[q["card_id"]], q["text"]) for q in rng.sample(held, 110)]
bench += [("cross", q, eng.pos[q["card_id"]], q["text"]) for q in rng.sample(cross, 45)]
bench += [("fact70", q, eng.fact_offset + i, q["q"]) for i, q in enumerate(rng.sample(fact70, 45))]
print("bench n", len(bench), flush=True)

cold = []
for split, q, g, txt in bench:
    r = eng.retrieve(txt, history=["Korisnik: Zdravo.", "Asistent: Zdravo, kako mogu pomoći?"],
                     system="Ti si GAMA, bosanski asistent. Odgovori kratko i tačno, na osnovu datih izvora, i navedi izvor.",
                     use_cache=True, build_context=True)
    top_idx = r["evidence"][0][1] if r["evidence"] else None
    hit = False
    if r["track"] == "faq":
        hit = (r["faq"]["idx"] == g)
    else:
        hit = (r["top_hits"][0]["idx"] == g) if r.get("top_hits") else False
    cold.append({"split": split, "track": r["track"], "hit@1": hit,
                 "evidence": r["evidence"], "context": r["context"], "latency_ms": r["latency_ms"],
                 "rrf_conf": r.get("rrf_conf"), "top_source": r.get("evidence", [[None, None]])[0][1],
                 "top_idx": (r.get("faq", {}) or {}).get("idx") if r["track"] == "faq" else r["top_hits"][0]["idx"]})
    # populate verified cache: FAQ=1.0 verified; high-confidence hybrid (conf>=0.85) verified
    if r["track"] == "faq":
        eng.cache.put(txt, r["faq"]["answer"], r["faq"]["source_id"], 1.0, True)
    elif r.get("rrf_conf", 0.0) >= 0.85 and r.get("evidence"):
        eng.cache.put(txt, r["evidence"][0][0], r["evidence"][0][1], r["rrf_conf"], True)

cached_put = eng.cache.stats["put"]
warm = []
for split, q, g, txt in bench:
    r = eng.retrieve(txt, use_cache=True, build_context=True)
    warm.append({"split": split, "track": r["track"], "latency_ms": r["latency_ms"],
                 "tokens": r["context"]["tokens"]})

# component latencies
def pct(vals, p):
    return round(float(np.percentile(vals, p)), 3) if vals else None

by_track = {}
for c in cold:
    by_track.setdefault(c["track"], []).append(c)
lat_summary = {
    "cold_total": {"p50": pct([c["latency_ms"]["total"] for c in cold], 50),
                   "p95": pct([c["latency_ms"]["total"] for c in cold], 95)},
    "cold_retrieval_only": {"p50": pct([c["latency_ms"]["retrieval"] for c in cold if "retrieval" in c["latency_ms"]], 50),
                            "p95": pct([c["latency_ms"]["retrieval"] for c in cold if "retrieval" in c["latency_ms"]], 95)},
    "context_build_ms": {"p50": pct([c["latency_ms"].get("context", c["latency_ms"]["total"]) for c in cold], 50),
                         "p95": pct([c["latency_ms"].get("context", c["latency_ms"]["total"]) for c in cold], 95)},
    "warm_total": {"p50": pct([w["latency_ms"]["total"] for w in warm], 50),
                   "p95": pct([w["latency_ms"]["total"] for w in warm], 95)},
    "by_track_n": {k: len(v) for k, v in by_track.items()},
    "by_track_cold_total_p50": {k: pct([c["latency_ms"]["total"] for c in v], 50) for k, v in by_track.items()},
}
toks = [c["context"]["tokens"] for c in cold]
chunks = [c["context"]["n_evidence"] for c in cold]
hits = [c["hit@1"] for c in cold]
# unit checks for cache policy
cache_checks = {}
c = VerifiedCache(":memory:", min_conf=0.8, ttl_sec=1000)
cache_checks["reject_unverified"] = (c.put("q1", "ans", "srcA", 0.95, False) is False and c.get("q1") is None)
cache_checks["reject_low_conf"] = (c.put("q2", "ans", "srcA", 0.5, True) is False and c.get("q2") is None)
cache_checks["accept_verified"] = (c.put("q3", "ans3", "srcA", 0.95, True) and c.get("q3")["answer"] == "ans3")
c.put("q4", "ans4", "srcB", 0.9, True)
cache_checks["invalidate_source"] = (c.invalidate("srcA") == 1 and c.get("q3") is None and c.get("q4") is not None)
c2 = VerifiedCache(":memory:", min_conf=0.8, ttl_sec=-1)
c2.put("q5", "ans5", "srcC", 0.9, True)
cache_checks["ttl_expired"] = (c2.get("q5") is None and c2.drop_expired() == 1)
# cache hit path latency (direct cache.get on verified cached queries)
clat = []
for split, q, g, txt in bench:
    if eng.cache._h(txt):
        t = time.perf_counter()
        h = eng.cache.get(txt)
        if h:
            clat.append((time.perf_counter() - t) * 1000)
res["bench200"] = {
    "n": len(bench), "splits": {"heldout": 110, "cross": 45, "fact70": 45},
    "track_counts": res["latency"] if False else {k: len(v) for k, v in by_track.items()},
    "hit@1": sum(hits) / len(hits),
    "hit@1_by_track": {k: {"n": len(v), "hit@1": sum(1 for c in v if c["hit@1"]) / len(v)} for k, v in by_track.items()},
    "latency_ms": lat_summary,
    "cache_get_ms": {"p50": pct(clat, 50), "p95": pct(clat, 95), "n": len(clat)},
    "cache_stats": eng.cache.stats, "cached_verified_entries": cached_put,
    "context_tokens": {"min": int(min(toks)), "mean": round(float(np.mean(toks)), 1), "max": int(max(toks)),
                       "budget": eng.builder.budget, "all_within_budget": bool(max(toks) <= eng.builder.budget)},
    "context_chunks": {"mean": round(float(np.mean(chunks)), 2), "min": int(min(chunks)), "max": int(max(chunks))},
    "cache_policy_checks": cache_checks,
}
print("BENCH", json.dumps(res["bench200"], ensure_ascii=False)[:1500], flush=True)
json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
print("CONTEXT_ENGINE_BENCH_DONE", flush=True)
