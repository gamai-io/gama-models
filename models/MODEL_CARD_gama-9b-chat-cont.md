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
- gama
---
# GAMA-9B Chat (cont)

From-scratch Bosnian/BCS language model `BsLlmForCausalLM` (136 layers, hidden 2304, 18 heads, vocab 65,536, RoPE, max context 1024, bf16, ~9.0B params). Best general checkpoint of the 9B family.

## Results (measured)
Held-out 360-task rubric (greedy):

| | score |
|---|---:|
| **Overall** | **222/360 = 61.7 micro / 63.1 macro** |
| LIST 38.3% · IDENT 75.0% · REFUSE 100% · DIACR 79.2% · COPY 91.7% · TOOL 40% · BIZ 75% · FACT 5.7% |
| Grounded (date/number/definition) | 87.2% / 81.0% / 100% |

## Caveats
- Custom architecture (`trust_remote_code=True`); max context 1024; no GGUF yet.
- FACT 5.7% — use RAG for open-domain knowledge; chat/format/refusal/grounded are strong.
- Numbers on our internal held-out 360 rubric only.
- License: Apache-2.0. Code: https://github.com/gamai-io/gama-models
