# Data card (public datasets, 02.01.2027)

| Dataset (HF `BH-Language-AI/...`) | Rows | Size / content | Provenance | Licence |
|---|---:|---|---|---|
| `gama-bhs-knowledge-qa-96k` | 480,175 | 96,035 entities × 5 templates, ~262 MB | bs Wikipedia (CC BY-SA 4.0) + Wikidata (CC0) via kn100k | CC-BY-SA-4.0 (inherits Wikipedia) |
| `gama-bhs-knowledge-qa-5k` | 25,000 | 5k cards × 5 templates | same | CC-BY-SA-4.0 |
| `gama-universal-harness-sft` | 17,005 | bs 8,517 / en 8,488, 96 tool names | internal synthetic/curated | check repo card |
| `gama-det-tool-sft` | 2,100 + 500 eval | 6 deterministic tools | internal generators, oracle verified | check repo card |
| `gama-det-tool-sft-v2` | 12,200 + 300 eval | 12 deterministic tools | internal generators, oracle 300/300 | check repo card |
| `gama-mujo-native-v3` | 5,220 | canonical `<function=...>` XML, exact AgentMujo SYSTEM prompt | internal curated | CC-BY-4.0 |
| `gama-mujo-native-v4` | 2,760 | v2d joint 1,681 + v3 tool 797 + refusal 282 | internal | CC-BY-4.0 |
| `gama-text-jepa-retrieval-eval` | 97,453 cards / 192,355 queries / 70 FACT | 75 MB + tokenizer + code | bs Wikipedia + Wikidata | CC-BY-SA-4.0 |

Local (not yet published): `det_tool_sft_v3.jsonl` 15,950 rows; `det_tool_sft_v4.jsonl` 18,300 rows (Aitta Apertus-8B templates, provenance ledger); `mujo_native_v5.jsonl` 2,855 rows; `wdqa_qa` 150,000 cards (30.1M bytes); `kn_pilot30k_r20.jsonl` 750k rows.

## Contamination gate (apply before adding any new data)
Evaluate sets to keep clean: internal `eval_heldout.jsonl` (360), `FACT70`, `det_eval_v2_clean.jsonl` (300), Mujo cases v0.5 (48) / v0.6 (49), `wdqa_holdout1000.jsonl`, retrieval heldout/cross/fact70; public BosnianBench 2,704+250 sealed, SuperGLUE-BS 806, Serbian SuperGLUE, BalkanBench, multi-ifeval bs (eval only), sib200 bos.
Checks: exact hash; 8-gram overlap (5-gram for short prompts); Ratcliff-Obershelp similarity; text-JEPA embedding dedup; per-dataset audit report stored next to the dataset.

## General data sources allowed (permissive; 68c scan)
- BHS DAPT: `HuggingFaceFW/fineweb-2` bs (ODC-BY), `HPLT/HPLT2.0_cleaned` bs (CC0 packaging), CLASSLA-web 2.0 bs (CC0, CLARIN.SI), `Helsinki-NLP/fineweb-edu-translated` bs/hr/sr (ODC-BY, MT — P1 with QC).
- General: `allenai/dolma3_mix-6T` (ODC-BY), `dolmino_mix-100B`, `apertus-pretrain-swiss` (Apache-2.0), `apertus-sft-mixture` (ODC-BY).
- SFT/math/code/tool: Tulu-3 939k (component terms), smol-smoltalk 485k Apache, cosmopedia Apache, NuminaMath-1.5 896k Apache, DeepMath-103K MIT, OpenR1-Math-220k Apache, TACO 26k Apache, APPS 10k MIT, MBPP CC-BY, When2Call 28k CC-BY, ToolACE 11.3k Apache, apigen 109k CC-BY, Orca AgentInstruct 1.05M CDLA-Permissive-2.0.
- **Not allowed without separate review:** `Apertus-v1.5-SFT-mix` (other/research only), APIGen-MT-5k (NC), ToolRet-Training-20w (no licence), Stack-Edu (no licence), multi-ifeval bs (NC eval only), Lyra-326M weights, ProRL Qwen-1.5B, UGround-V1-Data, jina-v3, NV-Embed-v2, CRAG, CroGuana, Teuken v0.6.

## Synthetic data (Aitta Data Factory)
Teacher models via CSC Aitta (LUMI AI Factory) — Apertus-8B/70B (Apache-2.0), gpt-oss-120b, Qwen3-Coder-Next, Ministral-3-14B-R, Qwen3-VL-30B-Thinking. Each synthetic dataset carries `PROVENANCE_*.json` with provider, model, endpoint, template source, seeds, verifier results. Deterministic verifiers (tool execute, math answer, code tests, answer span) run before any LLM judge.
