#!/usr/bin/env python3
"""Bench GAMA-All Context Engine P1 on Kaggle T4: FAQ/gazetteer + hybrid RRF + cache + 1024 builder."""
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


def pct(vals, p):
    return round(float(np.percentile(vals, p)), 3) if vals else None


cards = [json.loads(l) for l in open(f"{BASE}/cards.jsonl")]
queries = [json.loads(l) for l in open(f"{BASE}/queries.jsonl")]
fact70 = [json.loads(l) for l in open(f"{BASE}/fact70.jsonl")]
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
    faq_ok = []; bm_r = []; md_r = []; rrf_r = []; t_lat = []
    for i, (q, g) in enumerate(zip(qlist, gold)):
        f = eng.faq_lookup(texts[i])
        faq_ok.append(bool(f and f["idx"] == g))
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
    n = len(qlist)
    # FAQ-first pipeline: if FAQ matched -> its answer decides (hit or miss); else RRF top1 decides
    pipe_hits = sum(1 for i in range(n) if (faq_ok[i] if eng.faq_lookup(texts[i]) is not None else rrf_r[i] <= 1))
    union_hits = sum(1 for i in range(n) if faq_ok[i] or rrf_r[i] <= 1)
    res["metrics"][name] = {
        "n": n,
        "bm25": ranks_to_metrics(bm_r), "jepa": ranks_to_metrics(md_r), "rrf": ranks_to_metrics(rrf_r),
        "faq_only_hit@1": sum(faq_ok) / n,
        "rrf_only_hit@1": sum(1 for r in rrf_r if r <= 1) / n,
        "faq_first_pipeline_hit@1": pipe_hits / n,
        "faq_or_rrf_union_hit@1": union_hits / n,
        "latency_ms": {"p50": round(float(np.median(t_lat)), 2), "p95": round(float(np.percentile(t_lat, 95)), 2)},
    }
    print(name, json.dumps({k: v for k, v in res["metrics"][name].items() if k not in ("bm25", "jepa", "rrf")}),
          "bm25", round(res["metrics"][name]["bm25"]["hit@1"], 3),
          "jepa", round(res["metrics"][name]["jepa"]["hit@1"], 3),
          "rrf", round(res["metrics"][name]["rrf"]["hit@1"], 3), flush=True)

# ---------------- bench 200 ----------------
rng = random.Random(20270102)
bench = []
bench += [("heldout", q, eng.pos[q["card_id"]], q["text"]) for q in rng.sample(held, 110)]
bench += [("cross", q, eng.pos[q["card_id"]], q["text"]) for q in rng.sample(cross, 45)]
for idx in rng.sample(range(len(fact70)), 45):
    bench.append(("fact70", fact70[idx], eng.fact_offset + idx, fact70[idx]["q"]))
print("bench n", len(bench), flush=True)
SYS = "Ti si GAMA, bosanski asistent. Odgovori kratko i tačno, na osnovu datih izvora, i navedi izvor."
HIST = ["Korisnik: Zdravo.", "Asistent: Zdravo, kako mogu pomoći?"]

# Pass 1: full FAQ-first pipeline
full = []
for split, q, g, txt in bench:
    r = eng.retrieve(txt, history=HIST, system=SYS, use_cache=True, use_faq=True, build_context=True)
    if r["track"] == "faq":
        hit = (r["faq"]["idx"] == g); top_idx = r["faq"]["idx"]
    elif r["track"] == "cache":
        hit = None; top_idx = None
    else:
        hit = (r["top_hits"][0]["idx"] == g) if r.get("top_hits") else False; top_idx = r["top_hits"][0]["idx"]
    full.append({"track": r["track"], "hit": hit, "top_idx": top_idx, "latency": r["latency_ms"],
                 "tokens": r["context"]["tokens"], "chunks": r["context"]["n_evidence"]})

# Pass 2: hybrid-only cold (FAQ disabled) + populate verified cache
hyb = []
for split, q, g, txt in bench:
    r = eng.retrieve(txt, history=HIST, system=SYS, use_cache=True, use_faq=False, build_context=True)
    hit = bool(r.get("top_hits") and r["top_hits"][0]["idx"] == g)
    hyb.append({"split": split, "track": r["track"], "hit": hit, "latency": r["latency_ms"],
                "tokens": r["context"]["tokens"], "chunks": r["context"]["n_evidence"],
                "conf": r.get("rrf_conf")})
    if r.get("rrf_conf", 0.0) >= 0.85 and r.get("evidence"):
        eng.cache.put(txt, r["evidence"][0][0], r["evidence"][0][1], r["rrf_conf"], True)

# Pass 3: warm with FAQ disabled -> cache hits
warm = []
for split, q, g, txt in bench:
    r = eng.retrieve(txt, history=HIST, system=SYS, use_cache=True, use_faq=False, build_context=True)
    warm.append({"track": r["track"], "latency": r["latency_ms"], "tokens": r["context"]["tokens"]})

# Direct cache.get latency on resolved queries
clat = []
for split, q, g, txt in bench:
    t = time.perf_counter()
    h = eng.cache.get(txt)
    clat.append((time.perf_counter() - t) * 1000)

by_track = {}
for c in full:
    by_track.setdefault(c["track"], []).append(c)
toks_full = [c["tokens"] for c in full]
toks_hyb = [c["tokens"] for c in hyb]
chunks_hyb = [c["chunks"] for c in hyb]
faq_lat = [c["latency"]["total"] for c in full if c["track"] == "faq"]
hyb_lat = [c["latency"]["total"] for c in hyb]
ctx_lat_hyb = [c["latency"].get("context", 0.0) for c in hyb]
warm_lat = [c["latency"]["total"] for c in warm]
warm_cache = [c for c in warm if c["track"] == "cache"]

# cache policy unit checks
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

res["bench200"] = {
    "n": len(bench), "splits": {"heldout": 110, "cross": 45, "fact70": 45},
    "full_pipeline": {
        "track_counts": {k: len(v) for k, v in by_track.items()},
        "hit@1": sum(1 for c in full if c["hit"]) / len(full),
        "hit@1_by_track": {k: round(sum(1 for c in v if c["hit"]) / len(v), 4) for k, v in by_track.items()},
        "latency_total_ms": {"p50": pct([c["latency"]["total"] for c in full], 50),
                             "p95": pct([c["latency"]["total"] for c in full], 95)},
        "faq_path_ms": {"p50": pct(faq_lat, 50), "p95": pct(faq_lat, 95), "n": len(faq_lat)},
        "context_tokens": {"min": int(min(toks_full)), "mean": round(float(np.mean(toks_full)), 1),
                           "max": int(max(toks_full)), "budget": eng.builder.budget,
                           "all_within_budget": bool(max(toks_full) <= eng.builder.budget)},
    },
    "hybrid_only_cold": {
        "track_counts": {k: sum(1 for x in hyb if x["track"] == k) for k in ("hybrid_rrf", "cache")},
        "hit@1": sum(1 for x in hyb if x["hit"]) / len(hyb),
        "latency_total_ms": {"p50": pct(hyb_lat, 50), "p95": pct(hyb_lat, 95)},
        "context_build_ms": {"p50": pct(ctx_lat_hyb, 50), "p95": pct(ctx_lat_hyb, 95)},
        "context_tokens": {"min": int(min(toks_hyb)), "mean": round(float(np.mean(toks_hyb)), 1),
                           "max": int(max(toks_hyb)), "budget": eng.builder.budget,
                           "all_within_budget": bool(max(toks_hyb) <= eng.builder.budget)},
        "context_chunks": {"mean": round(float(np.mean(chunks_hyb)), 2), "min": int(min(chunks_hyb)),
                           "max": int(max(chunks_hyb))},
    },
    "warm_cache_path": {
        "track_counts": {k: sum(1 for x in warm if x["track"] == k) for k in ("faq", "cache", "hybrid_rrf")},
        "cache_hits": len(warm_cache),
        "latency_total_ms": {"p50": pct(warm_lat, 50), "p95": pct(warm_lat, 95)},
        "cache_path_ms": {"p50": pct([c["latency"]["total"] for c in warm_cache], 50),
                          "p95": pct([c["latency"]["total"] for c in warm_cache], 95)},
    },
    "cache_get_ms": {"p50": pct(clat, 50), "p95": pct(clat, 95), "n": len(clat)},
    "cache_stats": eng.cache.stats,
    "cache_policy_checks": cache_checks,
}
print("BENCH", json.dumps(res["bench200"], ensure_ascii=False)[:2200], flush=True)
json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
print("CONTEXT_ENGINE_BENCH_DONE", flush=True)
