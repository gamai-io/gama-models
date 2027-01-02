# Licence allowlist (02.01.2027)

## Apache-2.0 / MIT / permissive — OK for training + release
nanochat (MIT), modded-nanogpt (MIT), MiniMind (Apache), SmolLM2/3 (Apache), OLMo 3 / Dolma 3 (Apache-2.0 / ODC-By), Apertus-8B/70B (Apache-2.0, gated AUP), Apertus-pretrain-swiss (Apache-2.0), apertus-sft-mixture (ODC-BY), OS-Atlas (Apache), AgentNet (MIT), GUI-Actor (MIT), LeWM (MIT), OpenToolSearch (Apache), bge-reranker/Qwen3-Reranker (Apache), When2Call (CC-BY-4.0), ToolACE (Apache), apigen (CC-BY-4.0), Orca AgentInstruct (CDLA-Permissive-2.0), TACO (Apache), APPS (MIT), MBPP (CC-BY-4.0), NuminaMath-1.5 (Apache), DeepMath-103K (MIT), OpenR1-Math-220k (Apache), OpenMathInstruct-2 (CC-BY-4.0), procedural-pile (CC-BY-4.0), OpenCodeReasoning/-2 (CC-BY-4.0), FineWeb-2 / FineWeb-Edu (ODC-BY), fineweb-edu-translated (ODC-BY), HPLT (CC0 packaging), CLASSLA-web 2.0 (CC0), BosnianBench (CC BY-SA 4.0), SuperGLUE-BS (CC-BY-4.0; COPA CC-BY-SA-4.0).

## Attribute / check component terms (not blanket-clean)
Tulu-3 (ODC-BY with component terms), SmolTalk/SmolTalk2 (mixed per subset), xLAM (CC-BY gated), Serbian SuperGLUE (MIT; BalkanBench), RLVR-IFeval (ODC-BY but repo contains llama2_license), Llama-3.3-70B outputs (Llama 3.3 Community License — derived synthetic data needs review), Gemma models/data (Gemma license), Qwen (Apache generally, check per model), Mistral (check per model), CommonCrawl-derived web corpora (robots/ToS compliance).

## NOT allowed in Apache training/release without separate review
- **CC-BY-NC / NC:** Lyra-326M weights, ProRL Qwen-1.5B, UGround-V1-Data, jina-v3, NV-Embed-v2, facebookresearch/memory, CRAG, CroGuana, Teuken v0.6, APIGen-MT-5k, multi-ifeval bs (eval only), Nemotron-Research-Reasoning-1.5B, SSPRO-derived `gama-meta-selector-v10-heldout` + `sspro-gama-meta-v10-heldout` (our only NC HF repos; not in training).
- **No licence / unknown:** Apertus-v1.5-SFT-mix (research/educational only), ToolRet-Training-20w, Stack-Edu, Code2World (licence None), vCache repo (implement algorithm only), Redis LangCache (not OSS), `bs-doc-ocr-v01` (add licence tag).
- NVIDIA Open Model License (not OSI) — avoid for Apache claims.

## Data provenance rules
Our own datasets: knowledge QA (CC-BY-SA-4.0, Wikipedia/Wikidata), Mujo native v3/v4 (CC-BY-4.0), text-JEPA eval kit (CC-BY-SA-4.0), det-tool/universal-harness (check current HF card; internal generators, oracle-verified). Synthetic Aitta datasets record teacher model + licence + provider (CSC LUMI AI Factory Aitta) in a provenance ledger.
