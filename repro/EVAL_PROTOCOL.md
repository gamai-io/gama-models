# Eval protocol (internal + external)

## Internal sets (all JSONL, per-item predictions archived)
| Set | n | Metric | Notes |
|---|---:|---|---|
| `eval_heldout.jsonl` | 360 | per-kind ok + micro/macro | LIST, IDENT, REFUSE, FACT, DIACR, COPY, TOOL, BIZ; 360 items = 0.28 pp/case |
| `FACT70` | 70 | ok (rubric check) | FAQ/gazetteer v4: 66/70 = 94.3% (full wiki pages); Context Engine cards: 70/70 = 100% |
| `det_eval_v2_clean.jsonl` | 300 | exact (exec), valid, first-valid | 12 tools × 25; oracle 300/300; greedy, up to 2 retries; det4 21.0%, det5b 75.0% |
| AgentMujo v0.5 | 48 | per-category mean + micro/macro | tool_selection, argument_accuracy, json_validity, high_level, multi_step, confirmation, refusal, no_tool, safety, dialect |
| AgentMujo v0.6 | 49 | same | harder; v2d 0.989/0.967; v4 0.988/0.967 |
| `wdqa_holdout1000.jsonl` | 1,000 | `check()` short fact | wdqa2 2.4B: 714/1000 = 71.4% (general heldout dropped to 150/360) |
| text-JEPA retrieval | 438/200/70 | hit@1, hit@5, MRR (open-set over 97,523 docs) | BM25 / JEPA / RRF; Context Engine bench 200 |
| Knowledge cards | 400/100 | memorised train400 / unseen100 / heldout 360 | 1k: 83.5%/85%/192; 5k: 82.5%/82%/177; 30k r20 in progress |
| Context 4k (ctx4k) | NIAH 8 + ppl | ppl 1k/2k/4k, NIAH pass | pre-trained RoPE scaling alone fails: NIAH 0/8, 4096 ppl 5849 |
| Vision crops proxy | val/sspro | top1/top5/MRR/plaus AUC | full val top1 0.814 (no_action .651, action_only .533); NOT a world model |

## External sets (P0 — to integrate, baseline pending)
SuperGLUE-BS (CB 56 val + COPA 100 val = 156 labeled), Serbian SuperGLUE / BalkanBench (67,313 GitHub; bs in plan v1.1), EuroEval Bosnian (1 task `mms_bs`, 361 rows — queue submission), BosnianBench 2,704 + 250 sealed, `bosnian-llm-eval` 806 + 400 probe, sib200 bos 1,004.
General: MMLU/MMLU-Pro, ARC-E/C, HellaSwag, WinoGrande, GSM8K, MATH-500, HumanEval, MBPP, IFEval, BFCL/τ-bench (fixed prompts, 3 seeds, CI/McNemar, decontam).

## Rules
- Greedy decoding for deterministic/tool tasks; temperature 0 for judge; 3 seeds for leaderboard claims.
- Clean eval must stay untouched; never add clean eval prompts to training (checked by exact-match + n-gram guard; det v3/v4 = 0 exact overlap).
- Per-item JSONL kept (answers + trajectories) so numbers can be re-scored.
- Small sets: report n and per-category n; never report macro without micro; disclose single-case sensitivity.
- Judge (Aitta Apertus-70B/Llama-3.3) must be calibrated on 50–100 human labels (target Cohen κ ≥ 0.7) before use in sealed eval v2.
