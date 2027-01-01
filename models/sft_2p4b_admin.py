#!/usr/bin/env python3
"""sft_2p4b_admin.py — FSDP SFT (assistant-only loss, multi-turn plain chat) za nas 2.4B from-scratch
na AgentMujo Linux-admin podacima (Korisnik:/Asistent: format, bez chat template)."""
import json, math, os, random, time
import numpy as np, torch, torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy, StateDictType, FullStateDictConfig
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.nn.attention import sdpa_kernel, SDPBackend

BASE = os.environ.get("BASE", "/project/project_465003886/gama/base2p4b")
INIT = os.environ.get("INIT", "/scratch/project_465003886/ckpt/sft_chat_2p4b_v2/final.pt")
DATA = os.environ.get("DATA", "/project/project_465003886/gama/bhs_r1/admin24_train.jsonl")
OUT = os.environ.get("OUT", "/scratch/project_465003886/ckpt/sft_2p4b_admin_v1")
STEPS = int(os.environ.get("STEPS", "300"))
SEQ = int(os.environ.get("SEQ", "1024"))
BATCH = int(os.environ.get("BATCH", "2"))
ACC = int(os.environ.get("ACC", "2"))
LR = float(os.environ.get("LR", "2.5e-5"))
WARM = int(os.environ.get("WARM", "30"))
EVAL_EVERY = int(os.environ.get("EVAL_EVERY", "100"))


def main():
    dist.init_process_group("nccl")
    rank = dist.get_rank(); world = dist.get_world_size(); lrank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(lrank)
    main_ = rank == 0
    def log(**kw):
        if main_: print(json.dumps(kw), flush=True)

    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
    EOS = tok.eos_token_id

    def encode(msgs):
        ids, lab = [], []
        def add(text, train):
            t = tok(text, add_special_tokens=False)["input_ids"]
            ids.extend(t); lab.extend(t if train else [-100] * len(t))
        sysp = " ".join(m.get("content", "") for m in msgs if m.get("role") == "system" and m.get("content"))
        if sysp.strip():
            add("Sistem: " + sysp.strip() + "\n", False)
        for m in msgs:
            role = m.get("role"); c = (m.get("content") or "").strip()
            if role == "user":
                add("Korisnik: " + c + "\n", False)
            elif role == "assistant":
                add("Asistent: ", False)
                if c:
                    add(c + "\n", True)
        if not any(x != -100 for x in lab):
            return None
        # EOS must be a training target, otherwise the model never learns to stop after the answer
        ids.append(EOS); lab.append(EOS)
        if len(ids) > SEQ:
            ids = ids[:SEQ]; lab = lab[:SEQ]
        if not any(x != -100 for x in lab):
            return None
        pad = SEQ - len(ids)
        if pad:
            ids = ids + [EOS] * pad; lab = lab + [-100] * pad
        return np.array(ids, dtype=np.int32), np.array(lab, dtype=np.int32)

    rows = [json.loads(l) for l in open(DATA, encoding="utf-8") if l.strip()]
    pairs = []
    for r in rows:
        msgs = r.get("messages") or []
        # ukloni eventualne tool role (sample_to_chatml ih vec prevodi u user/assistant)
        e = encode(msgs)
        if e is not None:
            pairs.append(e)
    rnd = random.Random(1337); rnd.shuffle(pairs)
    nval = min(100, max(16, len(pairs) // 100))
    val_x = np.stack([p[0] for p in pairs[:nval]]); val_y = np.stack([p[1] for p in pairs[:nval]])
    tr = pairs[nval:]
    train_x = np.stack([p[0] for p in tr]); train_y = np.stack([p[1] for p in tr])
    log(phase="data", rows=len(rows), kept=len(pairs), train=len(tr), val=nval, seq=SEQ,
        steps=STEPS, batch=BATCH, acc=ACC, world=world, lr=LR)

    model = AutoModelForCausalLM.from_pretrained(BASE, trust_remote_code=True, dtype=torch.bfloat16).cuda()
    if INIT and INIT not in ("base", "none"):
        sd = torch.load(INIT, map_location="cpu", weights_only=True)
        miss, unex = model.load_state_dict(sd, strict=False)
        log(phase="init", ckpt=INIT, missing=len(miss), unexpected=len(unex))
        del sd
    else:
        log(phase="init", ckpt="base")
    model.config.use_cache = False
    model = FSDP(model, sharding_strategy=ShardingStrategy.SHARD_GRAD_OP, device_id=lrank, use_orig_params=True)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, betas=(0.9, 0.95), weight_decay=0.01)
    log(phase="model_ready", trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))

    @torch.no_grad()
    def eval_loss():
        model.eval(); tot = torch.zeros(1, device="cuda"); nb = 0
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            for i in range(0, len(val_x), BATCH):
                x = torch.from_numpy(val_x[i:i+BATCH].astype(np.int64)).cuda()
                y = torch.from_numpy(val_y[i:i+BATCH].astype(np.int64)).cuda()
                out = model(input_ids=x, labels=y)
                tot += out.loss * len(x); nb += len(x)
        model.train()
        dist.all_reduce(tot, op=dist.ReduceOp.SUM)
        return float(tot.item()) / max(1, nb * world)

    base_v = eval_loss()
    log(phase="baseline", val_loss=round(base_v, 4))

    def lr_at(s):
        if s < WARM:
            return LR * (s + 1) / WARM
        p = (s - WARM) / max(1, STEPS - WARM)
        return 0.1 * LR + 0.5 * (LR - 0.1 * LR) * (1 + math.cos(math.pi * p))

    NTR = len(train_x); losses = []
    torch.cuda.synchronize(); t1 = time.time()
    for step in range(STEPS):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for a in range(ACC):
            gs = step * ACC + a
            idx = [(gs * world * BATCH + rank * BATCH + j) % NTR for j in range(BATCH)]
            x = torch.from_numpy(train_x[idx].astype(np.int64)).cuda()
            y = torch.from_numpy(train_y[idx].astype(np.int64)).cuda()
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                out = model(input_ids=x, labels=y)
            (out.loss / ACC).backward()
            tot += float(out.loss.detach())
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        if not math.isfinite(gn) or not math.isfinite(tot):
            log(step=step, nonfinite=True, gnorm=gn); opt.zero_grad(set_to_none=True); continue
        opt.step()
        losses.append(tot / ACC)
        if step % 10 == 0 or step == STEPS - 1:
            log(step=step, loss=round(sum(losses[-20:]) / len(losses[-20:]), 4), lr=round(lr_at(step), 8),
                gnorm=round(gn, 3), tok_per_s=round((step * ACC + ACC) * world * BATCH * SEQ / max(time.time() - t1, 1e-9)),
                mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))
        if EVAL_EVERY and step and step % EVAL_EVERY == 0:
            v = eval_loss()
            log(step_eval=step, val_loss=round(v, 4), delta=round(v - base_v, 4))
    post = eval_loss()
    log(phase="final", val_loss=round(post, 4), delta=round(post - base_v, 4),
        sec=round(time.time() - t1, 1), tok_per_s=round(STEPS * ACC * world * BATCH * SEQ / max(time.time() - t1, 1e-9)))
    if main_:
        os.makedirs(OUT, exist_ok=True)
        cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, cfg):
            sd = model.state_dict()
        torch.save(sd, os.path.join(OUT, "final.pt"))
        log(saved=os.path.join(OUT, "final.pt"), keys=len(sd))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
