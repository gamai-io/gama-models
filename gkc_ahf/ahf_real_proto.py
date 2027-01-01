#!/usr/bin/env python3
"""AHF real-data prototype: bs-agent-knowledge (Wikipedia bs) -> role-block SimHash (256b) meki prefilter.
2 uslova: (1) entitet sa 1 tipfelerom (fuzzy), (2) keyword iz teksta. Recall@50 vs exact payload filter i random."""
import json, re, random, hashlib, time, glob
random.seed(42)
rows=[]
for fn in sorted(glob.glob("/root/work/hf_data/bs-agent-knowledge-v01/knowledge_wikipedia_bs_v0.*.jsonl")):
    for l in open(fn,encoding="utf-8"):
        if not l.strip(): continue
        r=json.loads(l); ms=r["messages"]; u=ms[0]["content"]; a=ms[1]["content"]
        m=re.search(r"„(.+?)“",u); ent=m.group(1) if m else ""
        rows.append({"id":r["id"],"entity":ent,"text":a,"src":fn.split('/')[-1]})
# unique by entity+text
seen=set(); uniq=[]
for r in rows:
    k=(r["entity"],r["text"][:60])
    if k in seen: continue
    seen.add(k); uniq.append(r)
rows=uniq[:20000]
print("records", len(rows))
D=256
def shingles(s):
    s=s.lower().strip()
    return [s[i:i+3] for i in range(max(0,len(s)-2))] if len(s)>=3 else [s]
def simhash(s, D=D):
    v=[0]*D
    for sh in shingles(s):
        h=int(hashlib.blake2b(sh.encode(),digest_size=8).hexdigest(),16)
        for b in range(D):
            v[b]+= 1 if (h>>(b%64))&1 else -1
    return sum((1<<b) for b in range(D) if v[b]>=0)
def hsim(a,b): return D-(a^b).bit_count()
def words(s):
    return re.findall(r"[a-zA-ZčćšžđČĆŠŽĐ]{5,}", s)
t0=time.time()
recs=[]
for r in rows:
    ws=words(r["text"])
    kw=ws[0].lower() if ws else ""
    recs.append({"entity_b":simhash(r["entity"]),"kw_b":simhash(kw),"entity":r["entity"].lower(),"kw":kw,"id":r["id"]})
print("build sec", round(time.time()-t0,2), "bytes/rec (raw bits)", 2*(D//8))
# queries: 200 records with >=2 words; corrupt entity with 1 typo
rnd=random.Random(7); qs=rnd.sample([r for r in recs if len(r["entity"])>=6 and r["kw"]], 200)
hit50=0; hit1=0; exact50=0; flat50=0; tq=time.time()
for q in qs:
    ent=q["entity"]; pos=len(ent)//2; typo="x" if ent[pos]!="x" else "y"
    ent_noisy=ent[:pos]+typo+ent[pos+1:]
    eb=simhash(ent_noisy)
    # score: 0.6*entity sim + 0.4*kw sim
    scored=[]
    for r in recs:
        s=0.6*hsim(eb,r["entity_b"]) + 0.4*hsim(q["kw_b"],r["kw_b"])
        scored.append((s,r["id"]))
    scored.sort(reverse=True)
    top50=[i for _,i in scored[:50]]
    hit50+= q["id"] in top50
    hit1 += (q["id"]==top50[0])
    # exact payload filter on noisy entity (does not match) -> 0 by construction; simulate prefix contains? none
    exact50 += 0
    flat50 += 50/len(recs)
out={"records":len(rows),"D":D,"bytes_per_record":2*(D//8),"queries":len(qs),"hdc_hit@50":round(hit50/len(qs),3),"hdc_hit@1":round(hit1/len(qs),3),"exact_filter_hit@50":0.0,"flat_expected_hit@50":round(flat50/len(qs),4),"q_sec":round(time.time()-tq,2)}
json.dump(out,open("/root/work/stage_c/agents/wild_method/real/ahf_real_results.json","w"),indent=1)
print(json.dumps(out,indent=1))
