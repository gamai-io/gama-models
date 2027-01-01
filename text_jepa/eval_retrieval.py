#!/usr/bin/env python3
"""eval_retrieval.py — retrieval eval: pitanje -> kartica/entitet.

Modes (svi bez leakage):
  heldout_closed   200 held-out entiteta (nisu vidjeni u treningu), 438 upita, index=200 kartica
  heldout_open     isti upiti, index=sve kartice (~97k) -> pravi open-set retrieval
  cross_closed     200 entiteta ciji je sablon "ukratko_opisi" drzan van treninga; index=200 kartica
  cross_open       isti upiti, index=sve kartice
  fact70_closed    70 FACT pitanja iz eval_heldout.jsonl -> 70 gold leadova (closed-set)
  fact70_open      70 FACT pitanja -> sve kartice + 70 FACT gold leadova (open-set, entiteti nisu u kn100k)

Metode:
  lexical : BM25 (k1=1.2, b=0.75) nad "entitet + lead" (lowercase, bez dijakritike)
  model   : nas encoder (--ckpt); kosinus; opciono bge-m3 nije implementiran (nije instaliran lokalno)

Primjer (LUMI, GPU):
  python3 eval_retrieval.py --data_dir data --ckpt run1/ckpt.pt \
      --tokenizer /project/project_465003886/gama/base2p4b/tokenizer.json --out results.json
CPU smoke test:
  python3 eval_retrieval.py --data_dir data --ckpt run1_toy/ckpt_last.pt \
      --open_index_cap 300 --out results_toy.json
"""
import argparse, collections, json, math, os, re, sys, time, unicodedata
from array import array

import numpy as np
import torch
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import build_encoder_from_ckpt


# ------------------------------------------------------------------ text / BM25
_TOKRE = re.compile(r"[a-z0-9]+")
def bm25_tokens(s: str):
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return _TOKRE.findall(s)


class BM25:
    def __init__(self, docs_tokens, k1=1.2, b=0.75):
        self.k1 = k1; self.b = b
        self.N = len(docs_tokens)
        self.doclen = np.array([len(t) for t in docs_tokens], dtype=np.float32)
        self.avgdl = float(self.doclen.mean()) if self.N else 1.0
        self.df = {};
        self.post = {}   # term -> (array('I') docs, array('H') tfs)
        for i, toks in enumerate(docs_tokens):
            cnt = collections.Counter(toks)
            for term, tf in cnt.items():
                self.df[term] = self.df.get(term, 0) + 1
                if term not in self.post:
                    self.post[term] = (array("I"), array("H"))
                self.post[term][0].append(i)
                self.post[term][1].append(min(tf, 65535))

    def scores_sparse(self, qtokens):
        out = {}
        k1, b = self.k1, self.b
        qc = collections.Counter(qtokens)
        for term, qf in qc.items():
            p = self.post.get(term)
            if p is None:
                continue
            df = self.df[term]
            idf = math.log(1.0 + (self.N - df + 0.5) / (df + 0.5))
            docs, tfs = p
            for d, tf in zip(docs, tfs):
                dl = self.doclen[d]
                out[int(d)] = out.get(int(d), 0.0) + idf * qf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / self.avgdl))
        return out

    def metrics(self, queries_tokens, gold_idxs):
        ranks = []
        for qt, g in zip(queries_tokens, gold_idxs):
            sc = self.scores_sparse(qt)
            gs = sc.get(int(g), 0.0)
            # optimistic tie handling (kao 1 + broj strogo boljih); documentovano u REPORT
            rank = 1 + sum(1 for v in sc.values() if v > gs)
            ranks.append(rank)
        return ranks_to_metrics(ranks)


def ranks_to_metrics(ranks):
    r = np.asarray(ranks, dtype=np.float64)
    return {
        "n": int(len(r)),
        "hit@1": float((r <= 1).mean()),
        "hit@5": float((r <= 5).mean()),
        "mrr": float((1.0 / r).mean()),
        "median_rank": float(np.median(r)),
        "max_rank": float(r.max()) if len(r) else 0.0,
    }


# ------------------------------------------------------------------ model embed
def resolve_tokenizer(path):
    if os.path.isdir(path):
        p = os.path.join(path, "tokenizer.json")
        if os.path.exists(p):
            return p
    return path


def tokenize_to_tensor(tok, texts, max_len, pad_id=0, bos_id=1, chunk=2048):
    n = len(texts)
    arr = torch.full((n, max_len), pad_id, dtype=torch.int32)
    for s in range(0, n, chunk):
        encs = tok.encode_batch(texts[s:s + chunk], add_special_tokens=False)
        for j, e in enumerate(encs):
            ids = e.ids[: max_len - 1]
            arr[s + j, 0] = bos_id
            if ids:
                arr[s + j, 1:1 + len(ids)] = torch.tensor(ids, dtype=torch.int32)
    return arr


@torch.no_grad()
def encode_tensor(encoder, tok_tensor, device, batch_size=256, max_len=None):
    outs = []
    encoder.eval()
    for s in range(0, len(tok_tensor), batch_size):
        ids = tok_tensor[s:s + batch_size]
        if max_len is not None:
            ids = ids[:, :max_len]
        ids = ids.long().to(device)
        outs.append(encoder(ids).float().cpu())
    return torch.cat(outs, 0) if outs else torch.zeros((0, 1))


def model_ranks(q_emb, c_emb, gold, chunk=128, device="cpu"):
    """q_emb [Q,H], c_emb [N,H], gold [Q] indeksi u c_emb."""
    ranks = []
    c_t = c_emb.to(device)
    for s in range(0, q_emb.size(0), chunk):
        q = q_emb[s:s + chunk].to(device)
        sim = q @ c_t.t()
        g = torch.tensor(gold[s:s + chunk], dtype=torch.long, device=device)
        gs = sim[torch.arange(len(g), device=device), g]
        r = 1 + (sim > gs.unsqueeze(1)).sum(dim=1).float()
        ranks.extend(r.cpu().tolist())
    return ranks_to_metrics(ranks)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--data_dir", default=os.path.join(here, "data"))
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--tokenizer", default="/project/project_465003886/gama/base2p4b/tokenizer.json")
    ap.add_argument("--out", default=os.path.join(here, "results.json"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--open_index_cap", type=int, default=0,
                    help="0 = sve kartice; >0 samo za CPU smoke test (ogranici broj distraktora)")
    ap.add_argument("--skip_lexical", action="store_true")
    ap.add_argument("--skip_model", action="store_true")
    ap.add_argument("--open_only", action="store_true", help="preskoci closed-set modes (brzi smoke)")
    args = ap.parse_args()
    t0 = time.time()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    cards = [json.loads(l) for l in open(os.path.join(args.data_dir, "cards.jsonl"), encoding="utf-8")]
    queries = [json.loads(l) for l in open(os.path.join(args.data_dir, "queries.jsonl"), encoding="utf-8")]
    fact70 = [json.loads(l) for l in open(os.path.join(args.data_dir, "fact70.jsonl"), encoding="utf-8")]
    splits = json.load(open(os.path.join(args.data_dir, "splits.json"), encoding="utf-8"))
    card_by_id = {c["id"]: c for c in cards}

    # --- hygiene checks
    hygiene = {}
    heldout_q = [q for q in queries if q["split"] == "heldout"]
    cross_q = [q for q in queries if q["split"] == "cross_template"]
    train_q = [q for q in queries if q["split"] == "train"]
    h_cards = sorted({q["card_id"] for q in heldout_q})
    c_cards = sorted({q["card_id"] for q in cross_q})
    train_cards = {q["card_id"] for q in train_q}
    hygiene["heldout_cards_in_train"] = len(set(h_cards) & train_cards)
    assert hygiene["heldout_cards_in_train"] == 0, "LEAK: heldout entity card ima train upit!"
    hold_tpl = splits.get("holdout_template", "ukratko_opisi")
    cross_leak = [q for q in train_q if q["card_id"] in set(c_cards) and q["tpl"] == hold_tpl]
    hygiene["cross_template_train_leak"] = len(cross_leak)
    assert len(cross_leak) == 0, "LEAK: cross-template upit u treningu!"
    fact_ent_lower = {e.lower() for e in splits.get("fact70_entities", [])}
    hygiene["fact70_entities_in_cards"] = sum(1 for c in cards if c["entity"].lower() in fact_ent_lower)
    fact_qs = {f["q"] for f in fact70}
    hygiene["fact70_questions_in_train"] = sum(1 for q in train_q if q["text"] in fact_qs)
    print("HYGIENE:", json.dumps(hygiene, ensure_ascii=False))

    # --- eval sets (query texts + gold kartica)
    # svaki set: list of (q_text, gold_card_id); za fact70 gold je -(i+1)
    def set_heldout():
        return [(q["text"], q["card_id"]) for q in heldout_q]

    def set_cross():
        return [(q["text"], q["card_id"]) for q in cross_q]

    def set_fact70():
        return [(f["q"], -(i + 1)) for i, f in enumerate(fact70)]

    sets = {
        "heldout": (set_heldout(), h_cards),
        "cross": (set_cross(), c_cards),
        "fact70": (set_fact70(), []),
    }

    # --- kartice za open index
    all_card_ids = [c["id"] for c in cards]
    if args.open_index_cap and args.open_index_cap > 0:
        keep = set(all_card_ids[:args.open_index_cap])
        keep |= set(h_cards) | set(c_cards)   # gold od heldout/cross mora biti u indexu
        open_card_ids = [i for i in all_card_ids if i in keep]
    else:
        open_card_ids = all_card_ids
    card_pos = {cid: i for i, cid in enumerate(open_card_ids)}
    fact_offset = len(open_card_ids)
    n_open = len(open_card_ids) + len(fact70)

    def doc_text_card(c):
        return c["entity"] + " " + c["lead"]

    doc_texts_open = [doc_text_card(card_by_id[cid]) for cid in open_card_ids] + \
                     [f["entity"] + " " + f["gold"] for f in fact70]
    ids_head = [f["entity"] + " " + f["gold"] for f in fact70]

    results = {"args": vars(args), "hygiene": hygiene, "device": device,
               "n_cards": len(cards), "n_open_index": n_open,
               "open_index_capped": bool(args.open_index_cap), "rows": [],
               "elapsed_s": {}}
    t = time.time()

    # ================= LEXICAL (BM25) =================
    if not args.skip_lexical:
        tok_docs_open = [bm25_tokens(s) for s in doc_texts_open]
        bm_open = BM25(tok_docs_open)
        results["elapsed_s"]["bm25_build_open"] = round(time.time() - t, 1)
        print(f"[BM25] open index {n_open} docs built in {results['elapsed_s']['bm25_build_open']}s")

        def add_row(mode, method, m, extra=None):
            row = {"mode": mode, "method": method, **m}
            if extra:
                row.update(extra)
            results["rows"].append(row)
            print(f"{mode:16s} {method:7s} n={m['n']:4d} hit@1={m['hit@1']:.4f} hit@5={m['hit@5']:.4f} MRR={m['mrr']:.4f} med_rank={m['median_rank']:.1f}")

        # open modes
        if not args.open_only:
            pass
        for mode, gold_offset in (("heldout_open", None), ("cross_open", None), ("fact70_open", fact_offset)):
            qlist, _ = sets["heldout" if mode.startswith("heldout") else ("cross" if mode.startswith("cross") else "fact70")]
            qtoks = [bm25_tokens(qt) for qt, _ in qlist]
            gold_idxs = []
            for _, g in qlist:
                if g < 0:
                    gold_idxs.append(fact_offset + (-g - 1))
                else:
                    gold_idxs.append(card_pos[g])
            add_row(mode, "bm25", bm_open.metrics(qtoks, gold_idxs),
                    {"index": n_open, "capped": bool(args.open_index_cap)})

        # closed modes
        if not args.open_only:
            for mode, qlist, idx_cards in (
                ("heldout_closed", sets["heldout"][0], [card_by_id[i] for i in h_cards]),
                ("cross_closed", sets["cross"][0], [card_by_id[i] for i in c_cards]),
                ("fact70_closed", sets["fact70"][0], None),
            ):
                if mode.startswith("fact70"):
                    docs = [f["entity"] + " " + f["gold"] for f in fact70]
                    qtoks = [bm25_tokens(qt) for qt, _ in qlist]
                    gold_idxs = list(range(len(fact70)))
                else:
                    docs = [doc_text_card(c) for c in idx_cards]
                    pos = {c["id"]: i for i, c in enumerate(idx_cards)}
                    qtoks = [bm25_tokens(qt) for qt, _ in qlist]
                    gold_idxs = [pos[g] for _, g in qlist]
                bm = BM25([bm25_tokens(d) for d in docs])
                add_row(mode, "bm25", bm.metrics(qtoks, gold_idxs), {"index": len(docs)})

    # ================= MODEL =================
    if args.ckpt and not args.skip_model:
        tm = time.time()
        enc, ck = build_encoder_from_ckpt(args.ckpt, device=device)
        ck_args = ck.get("args", {}) if isinstance(ck, dict) else {}
        q_max_len = int(ck_args.get("q_max_len", 48))
        lead_max_len = int(ck_args.get("lead_max_len", 144))
        tok_path = resolve_tokenizer(args.tokenizer if args.tokenizer else ck.get("tokenizer", ""))
        if not os.path.exists(tok_path):
            tok_path = resolve_tokenizer(ck.get("tokenizer", args.tokenizer))
        tok = Tokenizer.from_file(tok_path)
        pad_id = tok.token_to_id("<pad>") or 0
        bos_id = tok.token_to_id("<s>") or 1
        print(f"[MODEL] {args.ckpt} mode={ck.get('mode')} params={sum(p.numel() for p in enc.parameters()):,} "
              f"q_max={q_max_len} lead_max={lead_max_len} tok={tok_path}")

        # svi upiti (heldout + cross + fact70) — dedupe po tekstu
        qtexts = []
        qtext2idx = {}
        q_meta = {}
        for sname in ("heldout", "cross", "fact70"):
            qlist, _ = sets[sname]
            idxs = []
            for qt, g in qlist:
                if qt not in qtext2idx:
                    qtext2idx[qt] = len(qtexts); qtexts.append(qt)
                idxs.append(qtext2idx[qt])
            q_meta[sname] = (qlist, idxs)

        # kartice koje trebamo embedirati: open_card_ids + fact gold
        need_cids = list(open_card_ids)
        lex_texts = [cards_text for cards_text in [doc_text_card(card_by_id[cid]) for cid in need_cids]] + ids_head

        tq = tokenize_to_tensor(tok, qtexts, q_max_len, pad_id=pad_id, bos_id=bos_id)
        tl = tokenize_to_tensor(tok, lex_texts, lead_max_len, pad_id=pad_id, bos_id=bos_id)
        print(f"[MODEL] tokenized q={len(qtexts)} docs={len(lex_texts)} in {time.time() - tm:.1f}s")
        q_emb = encode_tensor(enc, tq, device, args.batch_size, q_max_len)
        c_emb = encode_tensor(enc, tl, device, args.batch_size, lead_max_len)
        print(f"[MODEL] embedded in {time.time() - tm:.1f}s (total)")
        results["elapsed_s"]["model_embed"] = round(time.time() - tm, 1)

        def add_row(mode, method, m, extra=None):
            row = {"mode": mode, "method": method, **m}
            if extra:
                row.update(extra)
            results["rows"].append(row)
            print(f"{mode:16s} {method:7s} n={m['n']:4d} hit@1={m['hit@1']:.4f} hit@5={m['hit@5']:.4f} MRR={m['mrr']:.4f} med_rank={m['median_rank']:.1f}")

        # open modes
        for mode, sname in (("heldout_open", "heldout"), ("cross_open", "cross"), ("fact70_open", "fact70")):
            qlist, qidxs = q_meta[sname]
            gold = []
            for _, g in qlist:
                if g < 0:
                    gold.append(fact_offset + (-g - 1))
                else:
                    gold.append(card_pos[g])
            qe = q_emb[torch.tensor(qidxs)]
            add_row(mode, "model", model_ranks(qe, c_emb, gold, device=device),
                    {"index": n_open, "capped": bool(args.open_index_cap)})

        # closed modes: index = podskup open kartica (+fact70 gold na kraju)
        if not args.open_only:
            for mode, sname, idx_positions in (
                ("heldout_closed", "heldout", [card_pos[i] for i in h_cards]),
                ("cross_closed", "cross", [card_pos[i] for i in c_cards]),
            ):
                qlist, qidxs = q_meta[sname]
                pos = {p: i for i, p in enumerate(idx_positions)}
                gold = [pos[card_pos[g]] for _, g in qlist]
                qe = q_emb[torch.tensor(qidxs)]
                ce = c_emb[torch.tensor(idx_positions)]
                add_row(mode, "model", model_ranks(qe, ce, gold, device=device), {"index": len(idx_positions)})
            # fact70_closed: 70 gold leadova (na kraju c_emb)
            qlist, qidxs = q_meta["fact70"]
            qe = q_emb[torch.tensor(qidxs)]
            ce = c_emb[fact_offset:fact_offset + len(fact70)]
            gold = list(range(len(fact70)))
            add_row("fact70_closed", "model", model_ranks(qe, ce, gold, device=device), {"index": len(fact70)})

    results["elapsed_s"]["total"] = round(time.time() - t0, 1)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print(f"WROTE {args.out} in {results['elapsed_s']['total']}s")
    # markdown tabela za REPORT
    print("\n| mode | method | n | hit@1 | hit@5 | MRR |")
    print("|---|---|---:|---:|---:|---:|")
    for r in results["rows"]:
        print(f"| {r['mode']} | {r['method']} | {r['n']} | {r['hit@1']:.4f} | {r['hit@5']:.4f} | {r['mrr']:.4f} |")

if __name__ == "__main__":
    main()
