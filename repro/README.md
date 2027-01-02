# GAMA Reproducibility Pack v0.1

Open artifacts, measured numbers, licences and known failures for the GAMA / BH-Language-AI small-LLM program (BHS from-scratch 1.2B–9B, deterministic tools, AgentMujo LoRA adapters, text-JEPA retrieval encoder + Context Engine P1). Modelled on OLMo 3 / Apertus transparency artefacts, at our scale.

**Zenodo (concept):** DOI [10.5281/zenodo.25873825](https://doi.org/10.5281/zenodo.25873825)
**Code / recipes:** https://github.com/gamai-io/gama-models
**HF org:** https://huggingface.co/BH-Language-AI

## What is in this pack

| File | Content |
|---|---|
| `MODEL_INDEX.md` | published models/adapters/GGUF with HF links, commits and measured numbers |
| `DATA_CARD.md` | datasets, sizes, provenance, licences, decontamination rules |
| `EVAL_PROTOCOL.md` | exact eval sets, prompts, metrics, known leaks/limits |
| `LICENSE_ALLOWLIST.md` | what is Apache/MIT/CC-BY/ODC vs NC / unknown / teacher-derived |
| `FAILURE_LEDGER.md` | honest negative results and bugs found (template overfit, forgetting, merges, etc.) |

## Ground rules
1. **Never claim without a measurement.** Every number in these docs has a run log or JSON result in the workspace; unverified items are marked.
2. **Small internal benchmarks are regression sets, not leaderboards** (360 heldout, 300 det clean, 70 FACT, 48/49 Mujo cases, 438/200/70 retrieval).
3. **No NC data/models in Apache-released training.** Our only NC HF repos are ScreenSpot-Pro derived (`gama-meta-selector-v10-heldout`, `sspro-gama-meta-v10-heldout`); they are not mixed into Apache training.
4. **Decontamination:** exact hash + 8-gram + Ratcliff-Obershelp + text-JEPA embedding dedup against all eval sets before adding new data (rules in `DATA_CARD.md`).
5. **Synthetic data provenance:** every synthetic dataset records teacher model, licence, prompt template hash, seed, verifier pass rate (see Aitta Data Factory, `69_AITTA_DATA_FACTORY.md`).
6. **Known corrections:** OpenEuroLLM Prelude 9B (02.12.2026, from-scratch 9B ~10T tokens, 35 languages incl. bs/hr/sr, Apache-2.0) exists — we do **not** claim to be the only BHS from-scratch 9B.

## Status (02.01.2027)
- Models: 2.4B/9B GAMA from-scratch + det tools + 4B/9B AgentMujo LoRA + GGUF + text-JEPA 36M.
- Knowledge-card recipe: overfit gate 97/100 exact, 94/95 paraphrases, CE 0.0005; 1k/5k/30k pilots + replay study in progress.
- Retrieval: text-JEPA 35.9M + BM25 RRF; Context Engine P1 (FAQ → verified cache → RRF → 1024-token builder) final bench: FAQ-first 0.960 @ 1.0 ms p50, hybrid 0.930 @ 21.2 ms p50, all contexts ≤1024.
- Planned: 9B→2.4B logit KD (same 65k vocab), BHS DAPT 0.3–1B tokens, RLVR ELIZA/GKC, sealed BHS eval v2, external baselines (SuperGLUE-BS, BalkanBench, EuroEval queue).
