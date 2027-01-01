#!/usr/bin/env python3
"""train_text_jepa.py — BHS text encoder (SimCSE InfoNCE ili JEPA EMA+predictor).

Parovi (good views) iz build_pairs.py:
  * q -> lead   (pitanje, lead kartice istog entiteta; lead je truncated na --lead_max_len)
  * q -> q      (dva pitanja istog entiteta / iste kartice, razliciti sabloni)
In-batch negativi (svi ostali u batchu) + InfoNCE (tau=0.05), symmetric.

Modovi:
  --mode simcse : jedan encoder, oba view-a kroz njega (preporuceno; najjednostavnije/robusno)
  --mode jepa   : online encoder + EMA target encoder + predictor MLP;
                  loss = 0.5*(InfoNCE(pred(z1), target(x2)) + InfoNCE(pred(z2), target(x1)))
                  + --var_weight * variance regularizer na target embeddingu (anti-collapse)

Single GPU (1 GCD na LUMI je dovoljan za 2-3h). Cijeli dataset staje u RAM
(~100 MB int32 tokena + parovi). Tokenizacija: bs-65k BPE iz base2p4b.
"""
import argparse, collections, json, math, os, random, sys, time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import EncoderConfig, TextEncoder, JepaWrapper


# ------------------------------------------------------------------ utils
def resolve_tokenizer(path):
    if os.path.isdir(path):
        p = os.path.join(path, "tokenizer.json")
        if os.path.exists(p):
            return p
    return path


def tokenize_to_tensor(tok, texts, max_len, pad_id=0, bos_id=1, chunk=2048, log=print):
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


def infonce(z1, z2, tau):
    # z1,z2: [B,D] L2 normalized
    logits = z1 @ z2.t() / tau
    labels = torch.arange(z1.size(0), device=z1.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def variance_loss(z):
    # anti-collapse: kazni dimenzije cija je std < 1 (na batch dimu)
    std = z.std(dim=0)
    return F.relu(1.0 - std).mean()


def retrieval_metrics(sim, gold):
    """sim: [Q,N] cosine; gold: LongTensor [Q] indeks tacne kartice u N."""
    gs = sim[torch.arange(sim.size(0), device=sim.device), gold]
    ranks = 1 + (sim > gs.unsqueeze(1)).sum(dim=1).float()
    return {
        "n": int(sim.size(0)),
        "hit@1": float((ranks == 1).float().mean().item()),
        "hit@5": float((ranks <= 5).float().mean().item()),
        "mrr": float((1.0 / ranks).mean().item()),
        "median_rank": float(ranks.median().item()),
    }


# ------------------------------------------------------------------ args
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    ap.add_argument("--tokenizer", default="/project/project_465003886/gama/base2p4b/tokenizer.json")
    ap.add_argument("--out_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "run1"))
    ap.add_argument("--mode", choices=["simcse", "jepa"], default="simcse")
    # arhitektura
    ap.add_argument("--hidden", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--ffn", type=int, default=1536)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--q_max_len", type=int, default=48)
    ap.add_argument("--lead_max_len", type=int, default=144)
    # optimizacija
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_frac", type=float, default=0.05)
    ap.add_argument("--min_lr_frac", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--steps", type=int, default=0, help="0 = epochs*ceil(pairs/batch)")
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--var_weight", type=float, default=0.1)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=13)
    # eval / log / stajanje
    ap.add_argument("--eval_every", type=int, default=300)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--max_minutes", type=float, default=0.0, help="0 = bez vremenskog limita")
    ap.add_argument("--max_pairs", type=int, default=0, help="0 = svi; >0 za smoke test")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--precision", choices=["auto", "bf16", "fp32"], default="auto")
    ap.add_argument("--tokenizer_cache", action="store_true", default=True)
    args = ap.parse_args()

    t_start = time.time()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    log_f = open(os.path.join(args.out_dir, "train.log"), "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.time() - t_start:7.1f}s] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n"); log_f.flush()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    use_bf16 = (args.precision in ("auto", "bf16")) and device == "cuda"
    log(f"device={device} bf16={use_bf16} mode={args.mode} args={vars(args)}")

    # --- tokenizer
    tok_path = resolve_tokenizer(args.tokenizer)
    tok = Tokenizer.from_file(tok_path)
    vocab_size = tok.get_vocab_size()
    pad_id = tok.token_to_id("<pad>"); pad_id = 0 if pad_id is None else pad_id
    bos_id = tok.token_to_id("<s>"); bos_id = 1 if bos_id is None else bos_id
    log(f"tokenizer={tok_path} vocab={vocab_size} pad={pad_id} bos={bos_id}")

    # --- data
    cards = [json.loads(l) for l in open(os.path.join(args.data_dir, "cards.jsonl"), encoding="utf-8")]
    queries = [json.loads(l) for l in open(os.path.join(args.data_dir, "queries.jsonl"), encoding="utf-8")]
    assert [c["id"] for c in cards] == list(range(len(cards)))
    assert [q["id"] for q in queries] == list(range(len(queries)))
    log(f"cards={len(cards)} queries={len(queries)}")

    t0 = time.time()
    lead_tokens = tokenize_to_tensor(tok, [c["lead"] for c in cards], args.lead_max_len,
                                      pad_id=pad_id, bos_id=bos_id)
    q_tokens = tokenize_to_tensor(tok, [q["text"] for q in queries], args.q_max_len,
                                  pad_id=pad_id, bos_id=bos_id)
    log(f"tokenized in {time.time() - t0:.1f}s: q_tokens={tuple(q_tokens.shape)} lead_tokens={tuple(lead_tokens.shape)}")

    # --- pairs
    train_q = [q for q in queries if q["split"] == "train"]
    pa, pb = [], []                     # pb >= 0: qid (q-q); pb < 0: card_id = -1-pb (q-lead)
    by_card = collections.defaultdict(list)
    for q in train_q:
        pa.append(q["id"]); pb.append(-1 - q["card_id"])
        by_card[q["card_id"]].append(q["id"])
    n_qlead = len(pa)
    for cid, qids in by_card.items():
        for i in range(len(qids)):
            for j in range(i + 1, len(qids)):
                pa.append(qids[i]); pb.append(qids[j])
    pa = torch.tensor(pa, dtype=torch.long)
    pb = torch.tensor(pb, dtype=torch.long)
    n_pairs = len(pa); n_qq = n_pairs - n_qlead
    if args.max_pairs and n_pairs > args.max_pairs:
        sel = torch.randperm(n_pairs)[: args.max_pairs]
        pa, pb = pa[sel], pb[sel]; n_pairs = len(pa)
    log(f"pairs={n_pairs} (q-lead={n_qlead}, q-q={n_qq}; subset={bool(args.max_pairs)})")

    # heldout eval podaci (closed-set 200 entiteta)
    hq = [q for q in queries if q["split"] == "heldout"]
    h_card_ids = sorted({q["card_id"] for q in hq})
    h_pos = {cid: i for i, cid in enumerate(h_card_ids)}
    h_qids = torch.tensor([q["id"] for q in hq], dtype=torch.long)
    h_gold = torch.tensor([h_pos[q["card_id"]] for q in hq], dtype=torch.long)
    log(f"heldout closed-set: queries={len(hq)} cards={len(h_card_ids)}")

    # --- model
    cfg = EncoderConfig(vocab_size=vocab_size, hidden=args.hidden, layers=args.layers,
                        heads=args.heads, ffn=args.ffn, max_len=max(args.q_max_len, args.lead_max_len))
    if args.mode == "simcse":
        cpu_encoder = TextEncoder(cfg)
        train_model = cpu_encoder
        predictor = None
    else:
        wrap = JepaWrapper(cfg)
        train_model = wrap
        cpu_encoder = wrap.online
        predictor = wrap.predictor
    n_params = sum(p.numel() for p in train_model.parameters() if p.requires_grad)
    n_enc = sum(p.numel() for p in cpu_encoder.parameters())
    log(f"encoder params={n_enc:,} trainable={n_params:,} cfg={asdict(cfg)}")
    train_model.to(device)

    opt = torch.optim.AdamW([p for p in train_model.parameters() if p.requires_grad],
                            lr=args.lr, betas=(0.9, 0.98), eps=1e-6, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, math.ceil(n_pairs / args.batch_size))
    total_steps = args.steps if args.steps > 0 else args.epochs * steps_per_epoch
    warmup = max(1, int(args.warmup_frac * total_steps))

    def lr_lambda(step):
        if step < warmup:
            return step / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        prog = min(1.0, prog)
        return args.min_lr_frac + (1.0 - args.min_lr_frac) * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    log(f"steps_per_epoch={steps_per_epoch} total_steps={total_steps} warmup={warmup}")

    @torch.no_grad()
    def run_eval():
        cpu_encoder.eval()
        c_emb = []
        for s in range(0, len(h_card_ids), 256):
            ids = lead_tokens[h_card_ids[s:s + 256], :cfg.max_len].long().to(device)
            c_emb.append(cpu_encoder(ids))
        c_emb = torch.cat(c_emb, 0)
        q_emb = []
        for s in range(0, len(h_qids), 256):
            ids = q_tokens[h_qids[s:s + 256]].long().to(device)
            q_emb.append(cpu_encoder(ids))
        q_emb = torch.cat(q_emb, 0)
        sim = q_emb @ c_emb.t()
        m = retrieval_metrics(sim, h_gold.to(device))
        cpu_encoder.train()
        return m

    def collate(idx):
        i = idx
        a = q_tokens[pa[i]]                          # [B, Tq] int32
        la = (a != 0).sum(dim=1)
        Ta = int(la.max().item())
        a = a[:, :Ta]
        bsel = pb[i]
        is_q = bsel >= 0
        B = len(i)
        # duzine view2
        lens = []
        for k in range(B):
            if bool(is_q[k]):
                lens.append(int((q_tokens[int(bsel[k])] != 0).sum()))
            else:
                lens.append(int((lead_tokens[-1 - int(bsel[k])] != 0).sum()))
        Tb = max(lens)
        b = torch.zeros((B, Tb), dtype=torch.int32)
        for k in range(B):
            src = q_tokens[int(bsel[k])] if bool(is_q[k]) else lead_tokens[-1 - int(bsel[k])]
            b[k, :lens[k]] = src[:lens[k]]
        return a.long().to(device), b.long().to(device)

    # --- train
    t_train = time.time()
    best_mrr = -1.0
    best_step = -1
    step = 0
    epoch = 0
    perm = torch.randperm(n_pairs)
    cursor = 0
    loss_acc = 0.0; acc_n = 0
    last_eval = None
    ckpt_last_path = os.path.join(args.out_dir, "ckpt_last.pt")
    ckpt_best_path = os.path.join(args.out_dir, "ckpt.pt")
    ckpt_meta = {"config": asdict(cfg), "mode": args.mode, "args": vars(args),
                 "tokenizer": tok_path, "data_dir": args.data_dir}

    def save_ckpt(path, extra):
        state = cpu_encoder.state_dict()
        torch.save({"config": asdict(cfg), "encoder": state, "mode": args.mode,
                    "args": vars(args), "tokenizer": tok_path, **extra}, path)

    train_model.train()
    while step < total_steps:
        if args.max_minutes and (time.time() - t_start) / 60.0 >= args.max_minutes:
            log(f"TIME_LIMIT reached at step {step}")
            break
        if cursor + args.batch_size > n_pairs:
            epoch += 1
            perm = torch.randperm(n_pairs)
            cursor = 0
        idx = perm[cursor:cursor + args.batch_size]
        cursor += args.batch_size
        if len(idx) < 2:
            continue
        a, b = collate(idx)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            if args.mode == "simcse":
                z1 = train_model(a)
                z2 = train_model(b)
                loss = infonce(z1.float(), z2.float(), args.tau)
            else:
                z1 = wrap.encode_online(a, predict=False)
                z2 = wrap.encode_online(b, predict=False)
                p1 = wrap.encode_online(a, predict=True)
                p2 = wrap.encode_online(b, predict=True)
                t1 = wrap.encode_target(a)
                t2 = wrap.encode_target(b)
                loss = 0.5 * (infonce(p1.float(), t2.float(), args.tau) +
                              infonce(p2.float(), t1.float(), args.tau))
                if args.var_weight > 0:
                    loss = loss + args.var_weight * 0.5 * (variance_loss(t1.float()) + variance_loss(t2.float()))
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(train_model.parameters(), args.grad_clip)
        opt.step()
        sched.step()
        if args.mode == "jepa":
            wrap.ema_update(args.ema)
        loss_acc += float(loss.item()); acc_n += 1
        step += 1

        if step % args.log_every == 0 or step == 1:
            log(f"step {step}/{total_steps} epoch={epoch} loss={loss_acc / max(1, acc_n):.4f} "
                f"lr={sched.get_last_lr()[0]:.2e} pairs/s={(step * args.batch_size) / (time.time() - t_train + 1e-9):.0f}")
            loss_acc = 0.0; acc_n = 0

        if (args.eval_every > 0 and step % args.eval_every == 0) or step == total_steps:
            m = run_eval()
            last_eval = m
            log(f"EVAL step {step}: heldout_closed {json.dumps(m)}")
            if m["mrr"] > best_mrr:
                best_mrr = m["mrr"]; best_step = step
                save_ckpt(ckpt_best_path, {"step": step, "eval": m})
                log(f"saved BEST ckpt (mrr={best_mrr:.4f}) -> {ckpt_best_path}")

    # final eval i save
    if last_eval is None or (total_steps and step == total_steps and step % args.eval_every != 0):
        m = run_eval()
        log(f"EVAL final step {step}: heldout_closed {json.dumps(m)}")
        last_eval = m
        if m["mrr"] > best_mrr:
            best_mrr = m["mrr"]; best_step = step
            save_ckpt(ckpt_best_path, {"step": step, "eval": m})
            log(f"saved BEST ckpt (mrr={best_mrr:.4f}) -> {ckpt_best_path}")
    save_ckpt(ckpt_last_path, {"step": step, "eval": last_eval})
    summary = {"steps_done": step, "total_steps": total_steps, "best_mrr": best_mrr,
               "best_step": best_step, "last_eval": last_eval, "secs": round(time.time() - t_start, 1),
               "n_pairs": n_pairs, "n_params_encoder": n_enc, "mode": args.mode,
               "config": asdict(cfg), "args": vars(args)}
    json.dump(summary, open(os.path.join(args.out_dir, "train_summary.json"), "w"), indent=1)
    log(f"TRAIN_DONE {json.dumps({k: summary[k] for k in ('steps_done','best_mrr','best_step','secs')})}")

if __name__ == "__main__":
    main()
