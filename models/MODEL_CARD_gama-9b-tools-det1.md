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
- tool-calling
- deterministic
- function-calling
- gama
---
# GAMA-9B Tools (det1) — deterministic tool-calling specialist

From-scratch Bosnian/BCS `BsLlmForCausalLM` (136 layers, hidden 2304, 18 heads, vocab 65,536, RoPE, max context 1024, bf16, ~9.0B params), fine-tuned from `gama-9b-chat-cont` for 350 steps on the deterministic tool SFT (`det_tool_sft_v1`, 2,100 rows, LR 3e-6, BATCH=2 ACC=2, 1 node).

## Results (measured, greedy decoding)

Held-out deterministic benchmark (200 tasks: pdv17 60, date_add 30, convert 30, percent 30, strip_diacritics 25, json_check 25), verified tool-loop with ELIZA-BOX schema validation, deterministic executor and up to 2 retries:

| | valid tool call | exact executed result |
|---|---:|---:|
| **9B det1 (this model)** | **200/200 = 100.0%** | **200/200 = 100.0%** |
| 2.4B det4 | 193/200 = 96.5% | 185/200 = 92.5% |
| 9B base chat (cont) | — | 0/200 |

Per family: pdv 60/60 · date_add 30/30 · convert 30/30 · percent 30/30 · diacritics 25/25 · json_check 25/25.

General held-out 360 rubric (same eval): **218/360 = 60.6 micro / 60.6 macro** (parent `gama-9b-chat-cont`: 222/360 = 61.7/63.1). Breakdown: LIST 35.0 · IDENT 66.7 · REFUSE 100.0 · FACT 7.1 · DIACR 79.2 · COPY 91.7 · TOOL 35.0 · BIZ 70.0. Use this checkpoint as the **tool specialist** (or route deterministic tasks to it) — it trades a few points of general chat/TOOL for a perfect deterministic score.

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("BH-Language-AI/gama-9b-tools-det1", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained("BH-Language-AI/gama-9b-tools-det1", trust_remote_code=True, torch_dtype="bfloat16")
prompt = "Sistem: " + SYS + "\nKorisnik: Cijena bez PDV-a je 100.00 KM. Kolika je cijena sa PDV-om 17%?\nAsistent: "
```

`SYS` is the system prompt from `det_tool_sft_v1.jsonl` (6 tool signatures + `<tool_call>{"name","arguments"}</tool_call>` format). Decode greedily; parse `<tool_call>{...}</tool_call>`, validate with ELIZA schema, execute deterministically.

## Caveats
- Custom architecture: requires `trust_remote_code=True` (`modeling_bs_llm.py`, `configuration_bs_llm.py` included).
- Context length 1024 tokens. No GGUF quantization yet.
- Numbers on our internal benchmarks, not third-party leaderboards.
- General FACT knowledge is low (7.1%); use RAG (gama-lite) for open-domain facts.
- License: Apache-2.0. Code/data: https://github.com/gamai-io/gama-models
