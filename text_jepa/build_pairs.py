#!/usr/bin/env python3
"""build_pairs.py — BHS text-JEPA / embedding dataset from knowledge kartica.

Izvori:
  * kn100k: /root/work/rag_massive/sft_2p4b_kn100k.jsonl
            (na LUMI: /scratch/project_465003886/sft/sft_2p4b_kn100k.jsonl)
            6 sablona pitanja po entitetu (category == "knowledge").
  * kn18k:  sft_2p4b_kn18k.jsonl — extra upitni sabloni:
            - "Šta piše o temi „X“ na bosanskoj Wikipediji?" -> lead
            - "Kontekst: ... Pitanje: ... tema „X" ..." -> lead
            - system/user 3-poruke QA (razni parafraze) -> lead (match po leadu)
            - "Odgovori na osnovu teksta.\nPitanje: Q\nTekst: T" -> lead
  * FACT70 (eval_heldout.jsonl kind=FACT) se NE ubacuje u trening; entiteti se
    blokiraju ako se ikad pojave (u kn100k ih nema; provjerava se i ovdje).

Izlaz (u --out_dir):
  cards.jsonl           {"id", "entity", "lead"}                       (1 kartica = 1 entitet)
  queries.jsonl         {"id","card_id","entity","text","tpl","split","src"}
  fact70.jsonl          {"q","entity","gold"}
  splits.json           {"heldout_entities","cross_template_entities","holdout_template","seed","fact70_entities"}
  stats.json            brojevi (entiteti, kartice, upiti, parovi, splitovi)
"""
import argparse, collections, hashlib, json, os, re, sys, time
import unicodedata

# ---------------------------------------------------------------- normalizacija
def norm_key(s: str) -> str:
    s = unicodedata.normalize("NFC", s).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s

def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return re.sub(r"\s+", " ", s)

# ---------------------------------------------------------------- sabloni kn100k
# (naziv, regex) — regex mora uhvatiti entitet u grupi 1
TPL = [
    ("sta_znas",         re.compile(r"^Šta znaš o\s+(.+?)\s*\?*\s*$")),
    ("sta_je",           re.compile(r"^Šta je\s+([^?]+?)\s*\??(?:\s*Koja je definicija\?)?\s*$")),
    ("objasni_ukratko",  re.compile(r"^Objasni ukratko šta je\s+(.+?)\s*\.?\s*$")),
    ("ukratko_objasni",  re.compile(r"^Ukratko objasni pojam\s+(.+?)\s*\.?\s*$")),
    ("daj_kratko",       re.compile(r"^Daj kratko objašnjenje pojma\s+(.+?)\s*\.?\s*$")),
    ("ukratko_opisi",    re.compile(r"^Ukratko opiši pojam\s+(.+?)\s*\.?\s*$")),
]
TPL_IDS = [t[0] for t in TPL]

def clean_ent(e: str) -> str:
    e = e.strip()
    e = re.sub(r"[\s\.\?]+$", "", e)
    return re.sub(r"\s+", " ", e).strip()

def parse_kn_question(q: str):
    for name, rx in TPL:
        m = rx.match(q.strip())
        if m:
            e = clean_ent(m.group(1))
            if 0 < len(e) <= 200:
                return name, e
    return None, None

QUESTION_TEMPLATES_KNOWN = {t[0] for t in TPL}

# ---------------------------------------------------------------- FACT70
FACT_Q_PREFIXES = [
    "Šta znaš o ", "Objasni ukratko šta je ", "Ukratko objasni pojam ",
    "Daj kratko objašnjenje pojma ", "Ukratko opiši pojam ", "Šta je ",
]
def fact_entity_from_q(q: str) -> str:
    for p in FACT_Q_PREFIXES:
        if q.startswith(p):
            e = q[len(p):]
            e = e.split("?")[0]
            return clean_ent(e)
    return clean_ent(q)

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kn100k", default="/root/work/rag_massive/sft_2p4b_kn100k.jsonl")
    ap.add_argument("--kn18k", default="/root/work/rag_massive/sft_2p4b_kn18k.jsonl")
    ap.add_argument("--fact_eval", default="/root/work/bschat/data/eval_heldout.jsonl")
    ap.add_argument("--out_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--n_heldout", type=int, default=200)
    ap.add_argument("--n_cross", type=int, default=200)
    ap.add_argument("--holdout_template", default="ukratko_opisi")
    ap.add_argument("--no_kn18k", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    stats = {"args": vars(args)}

    # --- FACT70 (blokada iz treninga)
    fact70 = []
    fact70_norm = set()
    fact70_lead_norm = set()
    if args.fact_eval and os.path.exists(args.fact_eval):
        for line in open(args.fact_eval, encoding="utf-8"):
            d = json.loads(line)
            if d.get("kind") != "FACT":
                continue
            e = fact_entity_from_q(d["q"])
            fact70.append({"q": d["q"], "entity": e, "gold": d["gold"]})
            fact70_norm.add(norm_key(e))
            fact70_lead_norm.add(norm_text(d["gold"])[:120])
    stats["fact70"] = len(fact70)

    # --- cards (entitet -> lead), queries
    # card key = norm_key(entitet)
    cards = {}            # key -> {"entity": display, "lead": str, "n_lead": Counter, "src": set}
    queries = []          # dicts

    def add_card(entity: str, lead: str, src: str):
        k = norm_key(entity)
        if not k or k in fact70_norm or norm_text(lead)[:120] in fact70_lead_norm:
            return None
        c = cards.get(k)
        if c is None:
            cards[k] = {"entity": entity, "lead": lead, "lead_counts": collections.Counter([lead]), "src": {src}}
            return k
        c["lead_counts"][lead] += 1
        c["src"].add(src)
        # canonical lead = najcesci (tie: duzi)
        if c["lead_counts"][lead] > c["lead_counts"][c["lead"]] or (
            c["lead_counts"][lead] == c["lead_counts"][c["lead"]] and len(lead) > len(c["lead"])):
            c["lead"] = lead
        return k

    def add_query(card_key: str, text: str, tpl: str, src: str):
        queries.append({"card_key": card_key, "text": text.strip(), "tpl": tpl, "src": src})

    # --- 1) kn100k
    stat_kn = collections.Counter()
    per_tpl = collections.Counter()
    if args.kn100k and os.path.exists(args.kn100k):
        for line in open(args.kn100k, encoding="utf-8"):
            d = json.loads(line)
            if d.get("category") != "knowledge":
                stat_kn["skip_category_" + str(d.get("category"))] += 1
                continue
            m = d.get("messages") or []
            if len(m) < 2:
                stat_kn["skip_nomsg"] += 1
                continue
            # poslednja 2 = user, assistant (kn100k ima tacno 2)
            u = m[-2]["content"]; a = m[-1]["content"]
            if m[-2]["role"] != "user":
                stat_kn["skip_role"] += 1
                continue
            tpl, ent = parse_kn_question(u)
            if tpl is None:
                stat_kn["unparsed_q"] += 1
                continue
            k = add_card(ent, a, "kn100k")
            if k is None:
                stat_kn["blocked_fact70"] += 1
                continue
            add_query(k, u, tpl, "kn100k")
            stat_kn["ok"] += 1
            per_tpl[tpl] += 1
    stats["kn100k"] = dict(stat_kn)
    stats["kn100k_per_tpl"] = dict(per_tpl)

    # --- 2) kn18k
    stat_k18 = collections.Counter()
    per_tpl18 = collections.Counter()
    if not args.no_kn18k and args.kn18k and os.path.exists(args.kn18k):
        # mapa lead-prefix -> card_key (za match extra QA na postojece kartice)
        lead_map = {}
        for k, c in cards.items():
            lead_map.setdefault(norm_text(c["lead"])[:120], set()).add(k)

        def find_card_by_lead(text):
            nt = norm_text(text)
            for L in (120, 80, 60):
                ks = lead_map.get(nt[:L])
                if ks and len(ks) == 1:
                    return next(iter(ks))
            return None

        for line in open(args.kn18k, encoding="utf-8"):
            d = json.loads(line)
            m = d.get("messages") or []
            if len(m) < 2:
                continue
            role_last = m[-1]["role"]; role_prev = m[-2]["role"]
            if role_prev != "user" or role_last != "assistant":
                continue
            u = m[-2]["content"]; a = m[-1]["content"]
            cat = d.get("category")
            # 2a) kn sabloni (333 "Šta je ..." itd.)
            tpl, ent = parse_kn_question(u)
            if tpl is not None and cat == "knowledge":
                k = add_card(ent, a, "kn18k")
                if k is not None:
                    add_query(k, u, tpl, "kn18k")
                    stat_k18["kn_tpl"] += 1; per_tpl18[tpl] += 1
                else:
                    stat_k18["blocked_fact70"] += 1
                continue
            # 2b) "Šta piše o temi „X“ na bosanskoj Wikipediji?"
            if u.startswith("Šta piše o temi"):
                mm = re.match(r"^Šta piše o temi\s+„(.+?)“\s+na bosanskoj Wikipediji\?\s*$", u.strip())
                if not mm:
                    stat_k18["sta_pise_parse_fail"] += 1
                    continue
                ent = clean_ent(mm.group(1))
                kk = norm_key(ent)
                existing = cards.get(kk)
                if existing is not None:
                    # attach samo ako se odgovor slaze sa leadom (prefix)
                    if norm_text(a)[:100] == norm_text(existing["lead"])[:100] or \
                       norm_text(existing["lead"]).startswith(norm_text(a)[:80]) or \
                       norm_text(a).startswith(norm_text(existing["lead"])[:80]):
                        add_query(kk, u, "k_sta_pise", "kn18k")
                        stat_k18["sta_pise_match_existing"] += 1; per_tpl18["k_sta_pise"] += 1
                    else:
                        stat_k18["sta_pise_diff_lead_skip"] += 1
                    continue
                k = add_card(ent, a, "kn18k")
                if k is None:
                    stat_k18["blocked_fact70"] += 1; continue
                lead_map.setdefault(norm_text(a)[:120], set()).add(k)
                add_query(k, u, "k_sta_pise", "kn18k")
                stat_k18["sta_pise_new_card"] += 1; per_tpl18["k_sta_pise"] += 1
                continue
            # 2c) Kontekst prompt
            if u.startswith("Kontekst:"):
                mm = re.search(r"Pitanje:\s*(.+?)\s*$", u, flags=re.S)
                me = re.search(r"tema\s+„(.+?)[“\"]", u)
                if not me:
                    # probaj drugi navodnik
                    me = re.search(r"tema\s+„(.+?)”", u)
                if not mm or not me:
                    stat_k18["kontekst_parse_fail"] += 1
                    continue
                ent = clean_ent(me.group(1))
                qtext = mm.group(1).strip()
                if len(qtext) > 300:
                    stat_k18["kontekst_long_q_skip"] += 1; continue
                kk = norm_key(ent)
                existing = cards.get(kk)
                if existing is not None:
                    if norm_text(a)[:80] == norm_text(existing["lead"])[:80] or \
                       norm_text(existing["lead"]).startswith(norm_text(a)[:60]):
                        add_query(kk, qtext, "k_kontekst", "kn18k")
                        stat_k18["kontekst_match_existing"] += 1; per_tpl18["k_kontekst"] += 1
                    else:
                        stat_k18["kontekst_diff_lead_skip"] += 1
                    continue
                k = add_card(ent, a, "kn18k")
                if k is None:
                    stat_k18["blocked_fact70"] += 1; continue
                lead_map.setdefault(norm_text(a)[:120], set()).add(k)
                add_query(k, qtext, "k_kontekst", "kn18k")
                stat_k18["kontekst_new_card"] += 1; per_tpl18["k_kontekst"] += 1
                continue
            # 2d) RAG "Odgovori na osnovu teksta.\nPitanje: Q\nTekst: T"
            if u.startswith("Odgovori na osnovu teksta"):
                mm = re.match(r"^Odgovori na osnovu teksta\.\s*\nPitanje:\s*(.+?)\s*\nTekst:\s*(.+)$", u, flags=re.S)
                if not mm:
                    stat_k18["rag_parse_fail"] += 1; continue
                qtext = mm.group(1).strip(); passage = mm.group(2).strip()
                if len(qtext) > 250:
                    stat_k18["rag_long_q_skip"] += 1; continue
                k = find_card_by_lead(passage)
                if k is None:
                    # probaj entitet iz pitanja "Šta je X?"
                    tpl2, ent2 = parse_kn_question(qtext)
                    if tpl2 is not None:
                        kk = norm_key(ent2)
                        ex = cards.get(kk)
                        if ex is not None and norm_text(ex["lead"])[:80] == norm_text(passage)[:80]:
                            k = kk
                        elif ex is None:
                            k = add_card(ent2, passage, "kn18k")
                            if k is not None:
                                lead_map.setdefault(norm_text(passage)[:120], set()).add(k)
                    elif norm_text(a)[:80] == norm_text(passage)[:80]:
                        # kartica bez imena entiteta: kljuc = hash pitanja? preskoci (retrieval target nema ime)
                        stat_k18["rag_no_entity_skip"] += 1; continue
                if k is not None:
                    add_query(k, qtext, "k_rag", "kn18k")
                    stat_k18["rag_ok"] += 1; per_tpl18["k_rag"] += 1
                else:
                    stat_k18["rag_no_match_skip"] += 1
                continue
            # 2e) 3-poruke system/user/assistant (knowledge): razne parafraze
            if len(m) >= 3 and m[-3]["role"] == "system" and cat == "knowledge":
                qtext = u.strip()
                if not (5 <= len(qtext) <= 220):
                    stat_k18["sys_long_skip"] += 1; continue
                k = find_card_by_lead(a)
                if k is None:
                    # probaj eksplicitno "temi X" / "pojam X" / "pojma X" / "Šta je X"
                    ent = None
                    for rx in (r"temi\s+([^?\.]+)", r"pojm[a]?\s+([^?\.]+)", r"^Šta je\s+([^?]+)\?",
                               r"^Objasni\s+([^?\.]+?)\s+(?:jednostavnim|značaj)", r"^Definiši pojam\s+([^?]+?)\s+u\s"):
                        mm = re.search(rx, qtext)
                        if mm:
                            e = clean_ent(mm.group(1))
                            ex = cards.get(norm_key(e))
                            if ex is not None and (norm_text(ex["lead"])[:60] == norm_text(a)[:60]):
                                ent = e; break
                    if ent is not None:
                        k = norm_key(ent)
                if k is not None:
                    add_query(k, qtext, "k_extra", "kn18k")
                    stat_k18["sys_qa_ok"] += 1; per_tpl18["k_extra"] += 1
                else:
                    stat_k18["sys_qa_unmatched_skip"] += 1
                continue
    stats["kn18k"] = dict(stat_k18)
    stats["kn18k_per_tpl"] = dict(per_tpl18)

    # --- dedupe queries (card_key + text) i filtriraj blokirane
    seen_q = set()
    uq = []
    for q in queries:
        kk = q["card_key"]
        if kk not in cards:
            continue
        key = (kk, q["text"])
        if key in seen_q:
            continue
        seen_q.add(key)
        uq.append(q)
    queries = uq

    # mapiranje card_key -> id
    card_list = []
    key2id = {}
    for i, (kk, c) in enumerate(sorted(cards.items(), key=lambda kv: kv[0])):
        # ako kartica nema nijedan upit, izbaci
        key2id[kk] = i
    used = {q["card_key"] for q in queries}
    keys = sorted(used)
    card_list = []
    key2id = {}
    for i, kk in enumerate(keys):
        c = cards[kk]
        key2id[kk] = i
        card_list.append({"id": i, "entity": c["entity"], "lead": c["lead"]})

    # --- splits
    seed, nH, nC = args.seed, args.n_heldout, args.n_cross
    by_card = collections.defaultdict(list)
    for q in queries:
        q["card_id"] = key2id[q["card_key"]]
        by_card[q["card_id"]].append(q)

    def hscore(s):
        return hashlib.sha1(f"{seed}:{s}".encode("utf-8")).hexdigest()

    # heldout: entiteti koji imaju >=2 razlicita kn100k sablona (da test pokrije vise sablona)
    elig = []
    for c in card_list:
        qs = by_card[c["id"]]
        tpls = {q["tpl"] for q in qs if q["tpl"] in QUESTION_TEMPLATES_KNOWN}
        if len(tpls) >= 2:
            elig.append((hscore(norm_key(c["entity"])), c["id"]))
    elig.sort()
    heldout_ids = {cid for _, cid in elig[:nH]}

    # cross-template: entiteti (van heldout) koji imaju holdout_template i bar jedan drugi upit
    cross_elig = []
    for c in card_list:
        if c["id"] in heldout_ids:
            continue
        qs = by_card[c["id"]]
        has_h = any(q["tpl"] == args.holdout_template for q in qs)
        has_other = any(q["tpl"] != args.holdout_template for q in qs)
        if has_h and has_other:
            cross_elig.append((hscore("cross:" + norm_key(c["entity"])), c["id"]))
    cross_elig.sort()
    cross_ids = {cid for _, cid in cross_elig[:nC]}

    for q in queries:
        cid = q["card_id"]
        if cid in heldout_ids:
            q["split"] = "heldout"
        elif cid in cross_ids and q["tpl"] == args.holdout_template:
            q["split"] = "cross_template"
        else:
            q["split"] = "train"

    # --- stats: parovi
    train_q = [q for q in queries if q["split"] == "train"]
    train_by_card = collections.defaultdict(list)
    for q in train_q:
        train_by_card[q["card_id"]].append(q)
    n_qlead = len(train_q)
    n_qq = sum(len(v) * (len(v) - 1) // 2 for v in train_by_card.values() if len(v) > 1)
    ent_with_pairs = sum(1 for v in train_by_card.values() if len(v) > 1)
    split_counts = collections.Counter(q["split"] for q in queries)
    tpl_counts = collections.Counter(q["tpl"] for q in queries)
    # upiti po entitetu (distribucija)
    qpc = collections.Counter(len(v) for v in by_card.values())

    stats.update({
        "secs_build": round(time.time() - t0, 2),
        "timings_note": "vidi secs_build",
        "n_cards": len(card_list),
        "n_queries": len(queries),
        "n_entities_with_queries": len(by_card),
        "n_multi_template_entities": sum(1 for c in card_list if len({q["tpl"] for q in by_card[c["id"]]}) >= 2),
        "tpl_counts_all": dict(tpl_counts),
        "split_counts": dict(split_counts),
        "queries_per_card": dict(sorted(qpc.items())[:15]),
        "train_q_lead_pairs": n_qlead,
        "train_q_q_pairs": n_qq,
        "train_total_pairs": n_qlead + n_qq,
        "train_entities_with_multiple_queries": ent_with_pairs,
        "n_heldout_entities": len(heldout_ids),
        "n_cross_template_entities": len(cross_ids),
        "holdout_template": args.holdout_template,
        "elig_heldout_pool": len(elig),
        "elig_cross_pool": len(cross_elig),
        "heldout_queries": split_counts.get("heldout", 0),
        "cross_template_queries": split_counts.get("cross_template", 0),
    })

    # --- write
    with open(os.path.join(args.out_dir, "cards.jsonl"), "w", encoding="utf-8") as f:
        for c in card_list:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out_dir, "queries.jsonl"), "w", encoding="utf-8") as f:
        for i, q in enumerate(queries):
            qq = {"id": i, "card_id": q["card_id"], "entity": card_list[q["card_id"]]["entity"],
                  "text": q["text"], "tpl": q["tpl"], "split": q["split"], "src": q["src"]}
            f.write(json.dumps(qq, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out_dir, "fact70.jsonl"), "w", encoding="utf-8") as f:
        for d in fact70:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    splits = {
        "heldout_entities": [card_list[i]["entity"] for i in sorted(heldout_ids)],
        "cross_template_entities": [card_list[i]["entity"] for i in sorted(cross_ids)],
        "holdout_template": args.holdout_template,
        "seed": seed,
        "fact70_entities": [d["entity"] for d in fact70],
    }
    json.dump(splits, open(os.path.join(args.out_dir, "splits.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    json.dump(stats, open(os.path.join(args.out_dir, "stats.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
