---
license: apache-2.0
language:
- bs
- hr
- sr
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- bosnian
- from-scratch
- chat
- knowledge
- gama
---
# GAMA-2.4B General (v18 + knowledge cards, kn18k)

From-scratch Bosnian/BCS language model `BsLlmForCausalLM` (34 layers, hidden 2304, 18 heads, vocab 65,536, RoPE, context 1024, bf16, ~2.41B params). General chat checkpoint with knowledge-card SFT (26,904 rows).

## Results (measured)
Held-out 360-task rubric (categories LIST/IDENT/REFUSE/FACT/DIACR/COPY/TOOL/BIZ), greedy decoding:

| | score |
|---|---:|
| **Overall** | **193/360 = 53.6 micro / 54.0 macro** |
| LIST | 30.0% · IDENT 58.3% · REFUSE 97.1% · DIACR 56.2% · COPY 76.7% · TOOL 55.0% · BIZ 50.0% |
| FACT | **8.6%** (6/70) |
| Grounded (date/number/definition) | 85.1% / 81.0% / 100% |

Best 2.4B general score in our suite so far (v9: 188/360, v18: 190/360, kn18k: 193/360).

## Training recipe
- init: `sft_2p4b_v18` (general SFT from v9, 48,738 rows, 1200 steps, LR 3e-6: v9 general replay ×2, chat replay 8k, universal harness SFT 9k, det_tool ×2, canonical, GAMA-L, dual-mode reasoning 3k, negatives 500)
- kn18k: 26,904 rows (17,994 bs-agent Wikipedia knowledge cards + 5,004 RAG cards + 1,909 DeepSeek knowledge rows + 1,997 v9 chat replay), 1000 steps, LR 2e-6, admin BATCH=2 ACC=2
- Dataset: https://huggingface.co/datasets/BH-Language-AI/gama-universal-harness-sft, https://huggingface.co/datasets/BH-Language-AI/gama-det-tool-sft

## Caveats
- Custom architecture (`trust_remote_code=True`); max context 1024; no GGUF yet.
- World knowledge in weights is still limited (FACT 8.6%); use RAG (gama-lite) for open-domain facts.
- Numbers on our internal held-out 360 rubric only.
- License: Apache-2.0. Code: https://github.com/gamai-io/gama-models
