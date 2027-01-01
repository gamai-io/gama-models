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
# GAMA-2.4B Tools (det4) — deterministic tool-calling model

From-scratch Bosnian/BCS language model **`BsLlmForCausalLM`** (34 layers, hidden 2304, 18 heads, vocab 65,536, RoPE, max context 1024, bf16, ~2.41B params) fine-tuned to emit canonical tool calls for 6 deterministic tools:
`pdv17`, `date_add`, `convert`, `percent`, `strip_diacritics`, `json_check`.

## Results (measured)
Held-out deterministic benchmark (200 tasks, 60/30/30/30/25/25 per family), verified tool-loop with ELIZA-BOX schema validation, deterministic executor and up to 2 retries, greedy decoding:

| | valid tool call | exact executed result |
|---|---:|---:|
| **det4 (this model)** | **193/200 = 96.5%** | **185/200 = 92.5%** |
| baseline (v9, before tool SFT) | 0/200 | 0/200 |
| direct answer from base model | — | 1/200 = 0.5% |

Per family exact: pdv 59/60 · date_add 29/30 · convert 30/30 · percent 29/30 · diacritics 25/25 · json_check 13/25 (valid 19/25).

**General rubric check:** on our held-out 360 rubric this checkpoint scores **186/360 = 51.7 micro / 50.9 macro** (v17 base: 185/360, best general kn18k: 193/360) — it stays close to its parent while reaching 92.5% exact on deterministic tools.

## Training recipe
1. from-scratch BHS base (`base2p4b`)
2. SFT v9 (canonical tools) → v17 (general SFT, 31,998 rows, 1000 steps, LR 2.5e-6, admin BATCH=2 ACC=2)
3. det3: `det_tool_sft_v1` (2,100 rows, 400 steps, LR 4e-6, BATCH=1 ACC=2)
4. **det4**: det_tool_sft_v1 + 573 extra json_check cards + 600 replay, 150 steps, LR 2e-6, BATCH=2 ACC=2

Dataset: https://huggingface.co/datasets/BH-Language-AI/gama-det-tool-sft

## Usage
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("BH-Language-AI/gama-2p4b-tools-det4", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained("BH-Language-AI/gama-2p4b-tools-det4", trust_remote_code=True, torch_dtype="bfloat16")
prompt = "Sistem: " + SYS + "\nKorisnik: Cijena bez PDV-a je 100.00 KM. Kolika je cijena sa PDV-om 17%?\nAsistent: "
```
`SYS` is the system prompt from `det_tool_sft_v1.jsonl` (6 tool signatures + `<tool_call>{"name","arguments"}</tool_call>` format). Decode greedily; parse `<tool_call>{...}</tool_call>`, validate with ELIZA schema, execute deterministically.

## Caveats
- Custom architecture: requires `trust_remote_code=True` (needs `modeling_bs_llm.py`, `configuration_bs_llm.py` in repo).
- Context length 1024 tokens. No GGUF quantization yet.
- Numbers are on our internal benchmark, not a third-party leaderboard.
- Model score on our general chat/held-out rubric is lower than the general checkpoint; use this checkpoint as a **tool specialist** (or route deterministic tasks to it).
- License: Apache-2.0. Code/data: https://github.com/gamai-io/gama-models
