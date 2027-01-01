#!/usr/bin/env python3
"""Pokreće 5 weight-written podzadataka (PDV mul, PDV add, dijakritika, JSON FSM, intent)
sa Python feedback loop-om (max 2 ispravke po zadatku)."""
import json
import os
import time
import copy

import numpy as np
import wsp_bhs as W

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "raw")
os.makedirs(RAW, exist_ok=True)

TASKS = {
    "pdv_mul": {
        "prompt": W.prompt_pdv_mul, "shapes": W.PDV_M_SHAPES, "keys": W.PDV_M_KEYS,
        "eval": lambda p: W.pdv_eval_mul(p),
    },
    "pdv_add": {
        "prompt": W.prompt_pdv_add, "shapes": W.PDV_A_SHAPES, "keys": W.PDV_A_KEYS,
        "eval": lambda p: W.pdv_eval_add(p),
    },
    "diacr": {
        "prompt": W.prompt_diacr, "shapes": W.DIACR_SHAPES, "keys": W.DIACR_KEYS,
        "eval": lambda p: W.diacr_eval(p),
    },
    "json_fsm": {
        "prompt": W.prompt_json_fsm, "shapes": W.JSON_SHAPES, "keys": W.JSON_KEYS,
        "eval": lambda p: W.json_eval(p["T"]),
    },
    "intent": {
        "prompt": W.prompt_intent, "shapes": W.INTENT_SHAPES, "keys": W.INTENT_KEYS,
        "eval": lambda p: W.intent_eval(p),
    },
}


def primary_pct(task, ev):
    if task == "json_fsm":
        return min(ev["exp1_exact_pct"], ev["edge_exact_pct"])
    return ev["exact_pct"]


def feedback_text(task, ev, parse_info=None):
    if parse_info is not None and not parse_info.get("parsed", True):
        return ("Your response did not contain a valid JSON object with the required keys and exact shapes. "
                f"Parser errors: {parse_info.get('errors')}. "
                "Return ONLY the corrected single JSON object with the exact required keys and shapes, no markdown fences or extra text.")
    lines = []
    if task == "pdv_mul":
        lines.append(f"Python evaluation: exact {ev['n_exact']}/{ev['n']} = {ev['exact_pct']}% (all x in 0..99999, P=17*x+50).")
        lines.append(f"final_carry_nonzero={ev['final_carry_nonzero']}.")
        errs = ev.get("wrong_examples", [])[:8]
        lines.append("First errors (x_cents, predicted P, true P, final_carry):")
        for e in errs:
            lines.append(f"  x={e['x_cents']} pred_P={e['pred_P']} true_P={e['true_P']} final_carry={e['final_carry']}")
        lines.append("Remember: one hot digit d at index d means x_in[d]=1, so the weight on that index must encode the value d (e.g. 17*d, not 17 on all rows). "
                     "Check that the ReLU hidden layer computes floor(t/10) exactly for integer t in 0..203, and that out column 0 = t - 10*floor(t/10), column 1 = floor(t/10).")
    elif task == "pdv_add":
        lines.append(f"Python evaluation: exact {ev['n_exact']}/{ev['n']} = {ev['exact_pct']}% on all (a,b,carry_in) with a,b in 0..9, carry_in in {{0,1}}.")
        errs = ev.get("wrong_examples", [])[:12]
        lines.append("First errors (a, b, c_in, [pred_digit, pred_carry], [true_digit, true_carry]):")
        for e in errs:
            lines.append(f"  a={e['a']} b={e['b']} c_in={e['c_in']} pred={e['pred']} tgt={e['tgt']}")
        lines.append("Remember: one-hot index i has weight i (not 1) for digit a and b, carry scalar has weight 1; "
                     "so x_in @ Wsum = a+b+c. Check out col0 = t - 10*floor(t/10), col1 = floor(t/10) for t in 0..19.")
    elif task == "diacr":
        lines.append(f"Python evaluation: exact {ev['n_exact']}/{ev['n']} = {ev['exact_pct']}% ({ev['word_ok']}/{ev['n_words']} words, {ev['edge_ok']}/{ev['n_edges']} edges).")
        bad = [x for x in ev.get("per_symbol", []) if not x["ok"]][:8]
        if bad:
            lines.append("Wrong symbol classes (sym, pred, target):")
            for b in bad:
                lines.append(f"  {b['sym']}: pred={b['pred']} target={b['tgt']}")
        errs = ev.get("wrong_examples", [])[:8]
        if errs:
            lines.append("Wrong full-string examples:")
            for e in errs:
                lines.append(f"  in={e['input']!r} pred={e['pred']!r} target={e['target']!r}")
        lines.append("Fix the linear layer W (12,9), b (9,) so argmax matches all 12 input classes, including OTHER -> PASS.")
    elif task == "json_fsm":
        lines.append(f"Python evaluation: exp1 json tasks {ev['exp1_n_exact']}/{ev['exp1_n']} = {ev['exp1_exact_pct']}%, "
                     f"synthetic edge suite {ev['edge_n_exact']}/{ev['edge_n']} = {ev['edge_exact_pct']}%, dead_state_ok={ev['dead_state_ok']}.")
        errs = ev.get("wrong_examples", [])[:12]
        lines.append("First errors (json, pred, target, final_state):")
        for e in errs:
            lines.append(f"  {e['json']!r}: pred={e['pred']} target={e['tgt']} state={e['state']}")
        lines.append("Remember: T has 33 rows (states 0..32) and 13 columns (byte classes 0..12); state 0 is start, state 31 is ACCEPT, state 32 is DEAD and must loop to 32 on all 13 classes. Follow the exact transition list in the specification; return ONLY JSON {\"T\": ...}.")
    elif task == "intent":
        lines.append(f"Python evaluation: {ev['n_exact']}/{ev['n']} = {ev['exact_pct']}% on the 200 exp1 tasks. Per class: {ev['per_class']}.")
        errs = ev.get("wrong_examples", [])[:10]
        lines.append("First errors (task_id, true_cat, pred, active feature indices):")
        for e in errs:
            lines.append(f"  {e['id']} true={e['cat']} pred={e['pred']} feats={e['feat_idx']}")
        lines.append("Fix W (25,6), b (6,) so argmax over the 6 classes is correct for all 200 tasks.")
    lines.append("Return ONLY the corrected single JSON object with the exact required keys and shapes, no markdown fences or extra text.")
    return "\n".join(lines)


def run_task(task, max_attempts=3):
    cfg = TASKS[task]
    t0 = time.time()
    history = []
    best = {"score": -1.0, "weights": None, "eval": None}
    parsed_ok = False
    stop = False
    msgs = cfg["prompt"]()
    for attempt in range(1, max_attempts + 1):
        tag = f"{task}_a{attempt}"
        resp = W.call_deepseek(msgs, tag=tag)
        rec = {
            "attempt": attempt, "tag": tag, "latency_s": resp["latency_s"],
            "usage": resp["usage"], "finish_reason": resp["finish_reason"],
            "ok": resp["ok"], "error": resp["error"],
            "content": resp["content"], "reasoning_content": resp["reasoning_content"],
        }
        if not resp["ok"]:
            history.append(rec)
            # retry once within call_deepseek already done; stop if still failed
            if attempt == max_attempts:
                break
            msgs = msgs + [{"role": "user", "content": "Previous API call failed; please return the JSON now."}]
            continue
        params, pinfo = W.parse_weights(resp["content"], cfg["shapes"], cfg["keys"])
        rec["parse_info"] = pinfo
        if params is None:
            rec["eval"] = None
            history.append(rec)
            fb = feedback_text(task, {}, parse_info=pinfo)
            msgs = msgs + [{"role": "assistant", "content": resp["content"]},
                           {"role": "user", "content": fb}]
            continue
        parsed_ok = True
        ev = cfg["eval"](params)
        pct = primary_pct(task, ev)
        rec["eval"] = ev
        rec["score_pct"] = pct
        history.append(rec)
        if pct > best["score"]:
            best = {"score": pct, "weights": {k: v.tolist() for k, v in params.items()},
                    "eval": ev, "attempt": attempt, "parse_ok": True}
        if pct >= 100.0:
            stop = True
            break
        # feedback for next iteration
        fb = feedback_text(task, ev)
        msgs = msgs + [{"role": "assistant", "content": resp["content"]},
                       {"role": "user", "content": fb}]
    wall = round(time.time() - t0, 2)
    return {
        "task": task, "attempts": len(history), "api_calls": len(history),
        "wall_s": wall, "best_score_pct": round(best["score"], 4) if best["score"] >= 0 else None,
        "best_attempt": best.get("attempt"),
        "weights": best.get("weights"), "best_eval": best.get("eval"),
        "history": history,
    }


def main():
    t_start = time.time()
    out = {"meta": {
        "model": "deepseek-flash", "effort": "max", "temperature": 0.0,
        "max_tokens": 16384, "max_attempts_per_task": 3,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "smoke": None,
    }, "tasks": {}}
    out["meta"]["smoke"] = W.smoke()
    resume_path = os.path.join(BASE, "wsp_bhs_results.json")
    if os.path.exists(resume_path) and os.environ.get("WSP_RESUME", "1") == "1":
        old = json.load(open(resume_path))
        for k, v in old.get("tasks", {}).items():
            if k in ("diacr", "intent") and v.get("best_score_pct") == 100.0:
                out["tasks"][k] = v
                print("resume: skip", k, flush=True)
    order = ["diacr", "intent", "json_fsm", "pdv_mul", "pdv_add"]
    for task in order:
        if task in out["tasks"] and out["tasks"][task].get("best_score_pct") == 100.0:
            continue
        print(f"=== {task} start ===", flush=True)
        r = run_task(task, max_attempts=3)
        out["tasks"][task] = r
        # save raw per attempt
        for h in r["history"]:
            with open(os.path.join(RAW, h["tag"] + ".json"), "w", encoding="utf-8") as f:
                json.dump(h, f, ensure_ascii=False, indent=1)
        print(f"=== {task} done: best={r['best_score_pct']}% attempts={r['attempts']} wall={r['wall_s']}s ===", flush=True)
        # incremental save
        with open(os.path.join(BASE, "wsp_bhs_results.json"), "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
    # composed PDV evaluation if both weights parsed
    try:
        pm = {k: np.asarray(v, dtype=float) for k, v in out["tasks"]["pdv_mul"]["weights"].items()}
        pa = {k: np.asarray(v, dtype=float) for k, v in out["tasks"]["pdv_add"]["weights"].items()}
        comp = W.pdv_eval_composed(pm, pa)
        out["tasks"]["pdv_composed"] = {
            "eval": comp,
            "param_count": 584 + 92,
            "fp32_bytes": (584 + 92) * 4,
            "exact_pct": comp["exact_pct"],
        }
    except Exception as e:
        out["tasks"]["pdv_composed"] = {"error": repr(e)}
    out["api_log"] = W.API_LOG
    out["meta"]["total_api_calls"] = len(W.API_LOG) + int(os.environ.get("WSP_PRIOR_CALLS", "2"))
    out["meta"]["total_wall_s"] = round(time.time() - t_start, 2)
    out["meta"]["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(BASE, "wsp_bhs_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("TOTAL calls", len(W.API_LOG), "wall_s", out["meta"]["total_wall_s"], flush=True)
    for k in order:
        r = out["tasks"][k]
        print(k, r["best_score_pct"], "attempts", r["attempts"], "wall", r["wall_s"])
    if "exact_pct" in out["tasks"]["pdv_composed"]:
        print("pdv_composed", out["tasks"]["pdv_composed"]["exact_pct"])


if __name__ == "__main__":
    main()
