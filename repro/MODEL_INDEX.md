# Model index (published / verified)

All HF repos under https://huggingface.co/BH-Language-AI. Numbers are internal benchmarks; see EVAL_PROTOCOL.md.

## GAMA from-scratch (BHS, custom `BsLlmForCausalLM`, vocab 65,536, ctx 1,024)

| HF repo | Base/init | Measured (internal) | Notes |
|---|---|---|---|
| `gama-2p4b-general-v18kn` | 2.4B v18 | heldout 193/360; FACT 8.6% | general BHS chat |
| `gama-2p4b-tools-det4` | 2.4B det4 | old templated det eval 185/200 = 92.5%; heldout 186/360; **clean eval v2 63/300 = 21.0%** | clean eval shows narrow-template overfit (see FAILURE_LEDGER) |
| `gama-9b-chat-cont` | 9B continued | heldout 222/360; FACT 5.7%; TOOL 40% | BHS chat |
| `gama-9b-tools-det1` | 9B det1 | old det eval 200/200 = 100%; heldout 218/360 | tools |
| `gama-2p4b-tools-det4-GGUF`, `gama-2p4b-general-v18kn-GGUF`, `gama-9b-chat-cont-GGUF`, `gama-9b-tools-det1-GGUF` | — | Q8_0 / Q4_K_M | converted with custom bs_llm→Llama→convert_hf_to_gguf; llama-cli smoke-tested |

Clean eval baselines (300 tasks, `det_eval_v2_clean.jsonl`, oracle 300/300): **det4 63/300 (21.0%)**, **det5b 225/300 (75.0%)**; det6 (15,950-row paraphrase mix) and det7 (18,300 rows, Aitta templates) runs in progress (jobs 24852271/24852704).

## AgentMujo LoRA adapters (Qwen3.5 family, canonical `<function=...>` XML + exact SYSTEM prompt)

| HF repo | Base | AgentMujo-Bench v0.5 (48) micro/macro | v0.6 (49) micro/macro | Notes |
|---|---|---|---|---|
| `bh-agentmujo-2-9b-lora` (v2d) | Qwen3.5-9B derivative | 0.932 / 0.922 | 0.989 / 0.967 | reference; multi_step 0.800, confirmation 0.800 (v0.5) |
| `bh-agentmujo-1-9b-lora-v3` | bh-agentmujo-1-9b | 0.900 / 0.917 | 0.923 / 0.859 | 5,220 native rows, 350 steps |
| `bh-agentmujo-1-9b-lora-v4` | **Qwen/Qwen3.5-9B** | **0.925 / 0.903** | **0.988 / 0.967** | 2,760 rows (v2d 1,681 + v3 tool 797 + refusal 282), 63 steps, 4,846 s |
| `bh-agentmujo-1-9b-lora-v5` | **Qwen/Qwen3.5-9B** (init v4) | **0.975 / 0.979** | **1.000 / 1.000** | best adapter; 2,855 rows (v4 + 95 targeted confirmation/multi-step/refusal), 44 steps, 3,462 s; v0.5 multi_step 0.857, confirmation 1.000 |
| `bh-agentmujo-4b-lora-v3` | Qwen3.5-4B QLoRA | 0.833 / 0.846 | 0.880 / 1.000 | 4B sibling |
| `bh-agentmujo-1-9b-lora-v3-GGUF` | merged v3 | — | — | Q4_K_M/Q8_0; llama-cli tested |

Mujo v5 (targeted confirmation + multi-step, 2,855 rows, from v4 adapter) training/eval in progress (24852327/28/29).

## Retrieval / text-JEPA

- `gama-text-jepa-36m` (commit 36ccc534): 35.9M params, 6-layer Transformer encoder, 384-d, mean pooling, trained SimCSE-style (301,536 pairs from 97,453 BHS cards), 137 MB ckpt.
  - Open-set retrieval over 97,523 docs: heldout_open hit@1 **0.9064** (BM25 0.7374); cross_open **0.9400** (BM25 0.8200); fact70_open 0.8571 (BM25 0.9714).
  - Hybrid RRF (k=60, 0.5/0.5): heldout **0.9612**, cross **0.9550**, fact70 **0.9714**; T4 latency p50 29.1 ms / p95 172.8 ms.
  - Context Engine P1: FAQ-first 0.960 @ p50 1.00 ms (bench 200); hybrid-only 0.930 @ 21.2 ms; verified cache hit p50 0.97 ms; 1024-token builder all ≤561 tokens; FAQ hit@1 heldout 0.959 / cross 0.990 / fact70 1.000.

## Related repos
- ELIZA-BOX v1.1.0 (DOI 10.5281/zenodo.25839404), gama-lite v1.0.0 (DOI 10.5281/zenodo.25839416).
- NC-only (not for training): `gama-meta-selector-v10-heldout`, `sspro-gama-meta-v10-heldout` (CC-BY-NC-SA-4.0, ScreenSpot-Pro derived).
