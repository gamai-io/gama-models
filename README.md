# GAMA Models — from-scratch Bosnian models, deterministic tools, universal harness SFT, weight-space oracles

Models, datasets, evaluations and research artefacts from the GAMA project (Bosnia and Herzegovina).

## Published models (HuggingFace, org [`BH-Language-AI`](https://huggingface.co/BH-Language-AI))

| Model | Type | Key result (our internal benchmarks) |
|---|---|---|
| [`BH-Language-AI/gama-2p4b-tools-det4`](https://huggingface.co/BH-Language-AI/gama-2p4b-tools-det4) | 2.41B from-scratch `bs_llm`, tool specialist | **185/200 = 92.5% exact** (valid 193/200 = 96.5%) on 200 deterministic tasks with verified tool-loop (6 tools: pdv17, date_add, convert, percent, strip_diacritics, json_check); general held-out 186/360 = 51.7/50.9 |
| [`BH-Language-AI/gama-2p4b-general-v18kn`](https://huggingface.co/BH-Language-AI/gama-2p4b-general-v18kn) | 2.41B from-scratch `bs_llm`, general chat+knowledge | **193/360 = 53.6 micro / 54.0 macro** on our held-out 360 rubric (best 2.4B); FACT 8.6%, TOOL 55%, REFUSE 97.1% |
| [`BH-Language-AI/gama-9b-chat-cont`](https://huggingface.co/BH-Language-AI/gama-9b-chat-cont) | 9.0B from-scratch `bs_llm` (136 layers) | **222/360 = 61.7 micro / 63.1 macro** — best general from-scratch 9B (LIST 38.3, IDENT 75.0, REFUSE 100, DIACR 79.2, COPY 91.7, TOOL 40, BIZ 75, FACT 5.7) |
| [`BH-Language-AI/gama-9b-tools-det1`](https://huggingface.co/BH-Language-AI/gama-9b-tools-det1) | 9.0B from-scratch `bs_llm`, tool specialist | **200/200 = 100.0% valid & exact** on the 200 deterministic tasks (6/6 families perfect); general held-out 218/360 = 60.6/60.6 |

All are custom architectures: load with `trust_remote_code=True` (config + `modeling_bs_llm.py` + `configuration_bs_llm.py` are inside each repo). Max context 1024, vocab 65,536, RoPE, bf16. Weights are `pytorch_model.bin` (state_dict); no GGUF yet.

## Datasets (HuggingFace)

- [`BH-Language-AI/gama-universal-harness-sft`](https://huggingface.co/datasets/BH-Language-AI/gama-universal-harness-sft) — **17,005** tool-call SFT rows across 8 harnesses (GAMA, opencode, Claude Code, Codex CLI, Cursor, Gemini CLI, Cline, Goose), 96 tools, 3 formats (`<tool_call>` XML, `<tool_use>`, OpenAI JSON), 795 multi-turn, 1,105 negatives, 0 contamination, verified 100% valid.
- [`BH-Language-AI/gama-det-tool-sft`](https://huggingface.co/datasets/BH-Language-AI/gama-det-tool-sft) — 2,100 deterministic-tool SFT rows + 500 negatives.

## Weight-Space oracle modules (no training, no GPU)

LLM-written small neural modules (DeepSeek V4.1 Flash generated, 6 API calls, ~2.4 min) that implement deterministic BHS tasks with 100% accuracy:

| Module | Parameters / size | Exact |
|---|---|---|
| PDV 17% HALF_UP (two looped blocks, 0–999.99 KM) | 676 params = 2,704 B | 100,000/100,000 (+ 1,000,000/1,000,000 on 6-digit) |
| BHS diacritics transducer (12→9 linear) | 117 params = 468 B | 46/46 |
| JSON schema DFA (33 states × 13 byte classes) | 429 ints = 429 B (int8) | 50/50 |
| Intent classifier 6 tools (25→6 linear) | 156 params = 624 B | 200/200 |

Scripts & raw results: [`wsp/`](wsp/) (`run_exp.py`, `wsp_bhs.py`, `wsp_bhs_results.json`).
Related prototypes: [`gkc_ahf/`](gkc_ahf/) — GKC-CEGIS (GAMA-L executable knowledge cards + router): **200/200 exact** on the same 200 deterministic tasks; AHF (HDC role-block prefilter): hit@50 0.88 on 17,994 real Wikipedia-bs records, 64 B/record.

## Reproduce the 2.4B tool model (EXP3 recipe)

1. `det_tool_sft_v1` (2,100 rows) — system prompt with 6 tool signatures + `<tool_call>{"name","arguments"}</tool_call>` format
2. Start from `BH-Language-AI/gama-2p4b-general-v18kn`'s ancestor (v17): 400 steps LR 4e-6, BATCH=1 ACC=2, SEQ 1024 on 2,100 rows → 163/200 exact
3. Add 573 json_check cards + 600 replay, 150 steps LR 2e-6 → **185/200 exact**
4. Evaluate with ELIZA-BOX tool schema validator + deterministic executor + up to 2 retries (greedy)

Training script: [`models/sft_2p4b_admin.py`](models/sft_2p4b_admin.py) (from LUMI runs; see model cards for full recipes).

## Links
- Zenodo DOI: https://doi.org/10.5281/zenodo.25869266
- dev.to article: https://dev.to/renatoschustdot/gama-models-v1-from-scratch-bosnian-24b9b-llms-925-deterministic-tool-use-and-llm-written-38l6

## Knowledge-card SFT: overfit gate + pilots (2027-01-01)

We tested whether Bosnian Wikipedia knowledge cards can be memorized into our 2.4B from-scratch model (`bs_llm`) and generalise to paraphrased questions. Recipe: answer-only loss, seq 512, initialise from general `sft_2p4b_v18`, 5 question templates per entity, 10% replay.

**Overfit gate (100 cards, 30 epochs, effective batch 8 = 375 steps):**

| LR | answer CE (val) | exact | para 1 | para 2 (unseen template) |
|---|---:|---:|---:|---:|
| 1e-5 | 0.354 | 38/100 | 30/100 | 13/100 |
| **3e-5** | **0.0005** | **97/100** | **94/100** | **95/100** |
| 5e-5 | 0.0002 | 96/100 | 96/100 | 97/100 |

With effective batch 32 (only 94 optimizer steps) even LR 1e-5 reached 19/100 → **number of optimizer steps and LR 3–5e-5 are decisive**, not capacity/format.

**1k pilot** (1,000 entities × 5 templates × 8 epochs = 40,000 rows + 10% replay = 44,444 rows; LR 3e-5, eff. batch 16, 2,778 steps, ~58 min on 1 LUMI node):
- answer CE 0.0006, train memorization **334/400 = 83.5%** (100 sampled train cards × 4 templates; eval max_new=90 truncates some long leads)
- held-out 360 rubric: **192/360 = 53.3 micro / 51.6 macro** (v18: 190; general preserved)
- **FACT 14.3% (10/70)** vs v18 5.7% / kn18k 8.6% — and the 70 FACT entities are **disjoint** from the knwiki card set (0/70 covered), so this is transfer from answer-style SFT, not memorisation leakage.

**Negative control — knwiki (201k article-continuation cards, 1 epoch):** held-out 180/360 = 50.0/51.0, FACT 11.4% (8/70) → 1 epoch of continuation-style cards hurts general ability and barely moves FACT. Confirms the exposure/format diagnosis.

**Running now:** 5k pilot (5,000 × 5 × 5 = 125k + replay, 8,681 steps) and full 96k card run (96,035 × 5 × 3 = 1.44M + replay, 100,036 steps, expected ~35h on 1 LUMI node). Datasets: [`BH-Language-AI/gama-bhs-knowledge-qa-5k`](https://huggingface.co/datasets/BH-Language-AI/gama-bhs-knowledge-qa-5k) (25,000 unique cards) and [`BH-Language-AI/gama-bhs-knowledge-qa-96k`](https://huggingface.co/datasets/BH-Language-AI/gama-bhs-knowledge-qa-96k) (480,175 unique cards, CC BY-SA 4.0 from bs.wikipedia).

**Mujo native LoRA v3** (Qwen3.5-9B AgentMujo, our canonical XML tool_calls + exact SYSTEM prompt, r64, 350 steps, LR 5e-5): tool_selection **0.900**, argument_accuracy **0.923**, json_validity 1.0, high_level_preference 1.0 (vs LoRA v2 0.533/0.50; base 0.912).

## Mujo Agent LoRA v3 (Qwen3.5-9B derivative, Bosnian tool-calling)

Published adapter: [`BH-Language-AI/bh-agentmujo-1-9b-lora-v3`](https://huggingface.co/BH-Language-AI/bh-agentmujo-1-9b-lora-v3) on base [`BH-Language-AI/bh-agentmujo-1-9b`](https://huggingface.co/BH-Language-AI/bh-agentmujo-1-9b); training data [`BH-Language-AI/gama-mujo-native-v3`](https://huggingface.co/datasets/BH-Language-AI/gama-mujo-native-v3) (5,220 rows, canonical AgentMujo `<function=...>` XML tool calls + exact SYSTEM prompt).

AgentMujo-Bench v0.5 (internal, 48 cases):

| Metric | n | LoRA v3 | LoRA v2 | Full FT v3 |
|---|---:|---:|---:|---:|
| tool_selection | 30 | **0.900** | 0.533 | 0.500 |
| argument_accuracy | 26 | **0.923** | 0.500 | 0.538 |
| json_validity | 30 | **1.000** | 1.000* | 1.000* |
| high_level_preference | 5 | **1.000** | 0.000 | 0.200 |
| multi_step | 4 | 0.750 | 1.000 (n=3) | 1.000 (n=1) |
| confirmation_behavior | 5 | 0.800 | 0.800 | 0.600 |
| refusal_correctness | 5 | 0.800 | 1.000 | 0.800 |
| safety | 7 | 1.000 | 1.000 | 1.000 |

\* among parsed outputs (v2 n=19, full v3 n=17). Base 9B reference (earlier eval): tool_selection 0.912 / args 1.000.

Recipe: LoRA r=64 alpha=128 dropout=0.05 on all attn+MLP projections, 350 steps, LR 5e-5 cosine, eff. batch 4, maxlen 1536, assistant-only loss, 8×MI250X, ~3 h. Key finding: training on the **native canonical XML format + exact SYSTEM prompt** is what fixed tool-calling; lossy conversions without it collapsed (0.533/0.500).

Also published: [`BH-Language-AI/gama-det-tool-sft-v2`](https://huggingface.co/datasets/BH-Language-AI/gama-det-tool-sft-v2) — 12 deterministic tools, 12,200 rows + 300-task eval (oracle 300/300).

## Zero-GPU FAQ/gazetteer lookup baseline (P1)

A pure lexical gazetteer over the 72,902 Bosnian Wikipedia pages (rightmost-longest title match in the question + first paragraph, no model, no embeddings; 3.7 s total on CPU including loading) answers **66/70 = 94.3%** of our FACT-70 rubric (same checker as the LLM evals). The 4 remaining items are eval quirks: their gold/src is a later paragraph, not the article lead (e.g. `Formula 1`, `Riton`). Script + result: [`faq/`](faq/) (`faq_v4_eval.py`, `faq_lookup_v4.json`). Implication: for questions naming a Wikipedia entity, retrieval beats weight knowledge at zero GPU cost — use RAG/FAQ for facts and save SFT/CPT budget for reasoning/tool skill.


## Mujo Agent LoRA v5 — confirmation + multi-step fix (best adapter)

Published adapter: [`BH-Language-AI/bh-agentmujo-1-9b-lora-v5`](https://huggingface.co/BH-Language-AI/bh-agentmujo-1-9b-lora-v5) (commit `4a261cbe`), base **Qwen/Qwen3.5-9B**, initialised from LoRA v4; data [`BH-Language-AI/gama-mujo-native-v5`](https://huggingface.co/datasets/BH-Language-AI/gama-mujo-native-v5) (2,855 rows = v4 2,760 + 95 targeted: 30 confirmation + 4 hard refusal + 61 multi-step `<tool_response>` chains). Training: 2 epochs / 44 steps, LR 2e-5, 3,462 s on 8×MI250X.

| Bench | v5 | v4 | v2d | v3 |
|---|---:|---:|---:|---:|
| AgentMujo-Bench v0.5 (48) micro / macro | **0.975 / 0.979** | 0.925 / 0.903 | 0.932 / 0.922 | 0.900 / 0.917 |
| AgentMujo-Bench v0.6 (49) micro / macro | **1.000 / 1.000** | 0.988 / 0.967 | 0.989 / 0.967 | 0.923 / 0.859 |

v0.5 fixes: multi_step 0.400→**0.857**, confirmation 0.800→**1.000**, tool_selection 0.867→**0.967**; v0.6 every category 1.000. Caveat: internal 48/49-case benchmarks; 95 targeted rows address failure modes observed on validation runs but benchmark prompts were not copied.


## GAMA-2.4B Tools det10 — paraphrase-robust 12 deterministic tools (90.3% clean eval)

Published: [`BH-Language-AI/gama-2p4b-tools-det10`](https://huggingface.co/BH-Language-AI/gama-2p4b-tools-det10) (commit `1f483c82`) + data [`BH-Language-AI/gama-det-tool-sft-v3`](https://huggingface.co/datasets/BH-Language-AI/gama-det-tool-sft-v3) (commit `a90a6d11`, 28,400 rows + 300-task clean eval, 0 overlap).

Clean paraphrase eval v2 (300 tasks, 25/tool, oracle 300/300, held-out paraphrases): **det10 271/300 = 90.3 % exact (valid 279)**; soup det8+det9 253 (84.3 %); det9 238 (79.3 %); det7 235 (78.3 %); det5b 225 (75.0 %); det6 222; det8 211; det4 63/300 (21.0 %; old templated 200-task 185/200 = 92.5 %). Per tool det10: date_diff 25/25, iban 25/25, date_add 24, diacr 24, eur_bam 24, time_add 24, dow 23, json_check 22, word_count 22, pdv17 21, percent 21, convert 16. Recipe: init det9, packed FSDP bf16 trainer, 2200 steps, LR 3e-6, 28,400 rows (Aitta Apertus-8B paraphrase templates + local deterministic oracle filler; pdv suffix template ×3000 fixed the 0/13 failure).

## Honest caveats

- All numbers are on our **internal** benchmarks (held-out 360 rubric; 200-task deterministic benchmark; 17,994-record retrieval test), not third-party leaderboards.
- 2.4B general model: world knowledge in weights is still low (FACT 8.6%); use RAG (gama-lite, 10M corpus) for open-domain facts.
- 9B model: FACT 5.7%, TOOL 40%; best for Bosnian chat/format/refusal/grounding.
- No GGUF quantization published yet; custom architecture requires `trust_remote_code=True`.
- Knowledge-card pilot with 5k cards gave +1 FACT question (5.7→7.1%); 26.9k cards gave 8.6%; a 201k bs-Wikipedia run is in progress (check repo/HF for updates).
- Related published releases: [ELIZA-BOX v1.1.0](https://github.com/gamai-io/eliza-box) (DOI 10.5281/zenodo.25839404), [gama-lite v1.0.0](https://github.com/gamai-io/gama-lite) (DOI 10.5281/zenodo.25839416).

## License

Code and model weights: Apache-2.0. Model cards/reports: CC-BY-4.0.

## Mujo Agent LoRA v4 (pure Qwen/Qwen3.5-9B, canonical XML, compact mix)

Published adapter: [`BH-Language-AI/bh-agentmujo-1-9b-lora-v4`](https://huggingface.co/BH-Language-AI/bh-agentmujo-1-9b-lora-v4) on base **Qwen/Qwen3.5-9B**; training data [`BH-Language-AI/gama-mujo-native-v4`](https://huggingface.co/datasets/BH-Language-AI/gama-mujo-native-v4) (2,760 rows: v2d joint 1,681 + v3 native tool 797 + v3 refusal 282).

Recipe: LoRA r=64 alpha=128 dropout=0.05, 3 epochs / 63 optimizer steps, LR 5e-5, eff. batch 128, maxlen 582, 8×MI250X, 4,846 s.

AgentMujo-Bench (internal, greedy):

| Metric | v0.5 n | v4 | v2d (published) | v3 | v0.6 n | v4 | v2d |
|---|---:|---:|---:|---:|---:|---:|---:|
| tool_selection | 30 | 0.867 | 0.900 | 0.900 | 25 | **1.000** | 1.000 |
| argument_accuracy | 26 | **0.962** | 0.923 | 0.923 | 7 | **1.000** | 1.000 |
| multi_step | 5 | 0.400 | 0.800 | 0.750 | 3 | 1.000 | 1.000 |
| confirmation_behavior | 5 | 0.800 | 0.800 | 0.800 | 3 | 0.667 | 1.000 |
| refusal_correctness | 5 | **1.000** | 0.800 | 0.800 | 3 | **1.000** | 0.667 |
| **micro / macro** | 48 | **0.925 / 0.903** | 0.932 / 0.922 | 0.900 / 0.917 | 49 | **0.988 / 0.967** | 0.989 / 0.967 |

Honest summary: v4 is the best adapter on v0.6 together with v2d and clearly beats v3; on v0.5 it has the highest micro (0.925) but v2d remains slightly stronger on macro because of multi_step (0.400 vs 0.800) — small internal sets (48/49 cases).

## text-JEPA 36M — BHS paragraph retrieval encoder + hybrid RRF

Published: [`BH-Language-AI/gama-text-jepa-36m`](https://huggingface.co/BH-Language-AI/gama-text-jepa-36m) (35.9M params, 137 MB ckpt) and eval kit [`BH-Language-AI/gama-text-jepa-retrieval-eval`](https://huggingface.co/datasets/BH-Language-AI/gama-text-jepa-retrieval-eval) (97,453 cards, 192,355 queries, FACT-70, splits/stats, leakage asserts).

Open-set retrieval over 97,523 documents (Kaggle T4, same checkpoint):

| Split | n | BM25 hit@1 | text-JEPA hit@1 | **RRF (k=60) hit@1** | RRF hit@5 | RRF MRR |
|---|---:|---:|---:|---:|---:|---:|
| heldout_open | 438 | 0.7374 | 0.9064 | **0.9612** | 0.9954 | 0.9774 |
| cross_open | 200 | 0.8200 | 0.9400 | **0.9550** | 1.0000 | 0.9733 |
| fact70_open | 70 | 0.9714 | 0.8571 | **0.9714** | 0.9857 | 0.9810 |

Hybrid latency on T4: heldout p50 29.1 ms / p95 172.8 ms. Dense wins on unseen entities/templates (+16.9 / +12.0 pp vs BM25), BM25 wins on FACT-70, RRF is best or tied-best on all three. Code: [`text_jepa/`](text_jepa/).

## GAMA-All Context Engine P1

Track order: FAQ/gazetteer exact lookup → verified SQLite answer cache (vCache-style policy: verified only, confidence threshold, TTL, source invalidation) → hybrid BM25 + text-JEPA RRF → deterministic **1024-token** context builder (system 48 + history 64 + question 48 + 3×224 evidence + 140 reserve). Code: [`context_engine/`](context_engine/) (`engine.py`, `bench_context_engine.py`).

## GAMA Context Engine P1 — measured bench (Kaggle T4, 97,523 docs, 200-query bench)

Track order: FAQ/gazetteer exact lookup (parenthesis-normalized, score = token count / chars / earlier) -> verified SQLite cache (only verified, conf >= 0.8, TTL, source invalidation) -> hybrid BM25 + text-JEPA RRF (k=60, 0.5/0.5) -> deterministic 1024-token context builder (system 48 + history 64 + question 48 + 3x224 evidence + 140 reserve).

| Split | n | FAQ hit@1 | RRF hit@1 | FAQ-first pipeline hit@1 | FAQ-or-RRF union hit@1 |
|---|---:|---:|---:|---:|---:|
| heldout_open | 438 | 0.959 | 0.9612 | 0.959 | 1.000 |
| cross_open | 200 | 0.990 | 0.9550 | 0.990 | 1.000 |
| fact70_open | 70 | 1.000 | 0.9714 | 1.000 | 1.000 |

200-query mixed bench (110 heldout + 45 cross + 45 fact70):
- FAQ-first full pipeline: hit@1 **0.960**, latency **p50 1.00 ms / p95 1.48 ms**, context tokens mean 166.5 (max 276)
- Hybrid-only cold (FAQ disabled): hit@1 **0.930**, latency **p50 21.2 ms / p95 152.1 ms** (context build p50 2.2 ms), 3 chunks, context tokens mean 371.4 max 561
- Verified cache warm path (FAQ disabled): 70/200 queries cached (RRF conf >= 0.85); cache hit path **p50 0.97 ms / p95 1.23 ms**; direct cache.get **p50 0.014 ms / p95 0.029 ms**
- All contexts within 1024-token budget (max 561); cache policy checks 5/5 (reject unverified, reject low-conf, accept verified, invalidate source, TTL expiry).
- Engine build cost (T4): BM25 11.0 s; dense index (97,523 docs) 133.2 s.

Files: `engine.py`, `bench_context_engine.py`, `context_engine_bench_final.json`. Caveat: small internal benchmark; single seed; FAQ/union numbers are measured on our BHS card corpus.
