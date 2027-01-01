#!/usr/bin/env python3
"""WSP BHS moduli: weight-written težine za naše determinističke module + Python feedback loop.

Moduli:
  1) PDV 17% HALF_UP (0..999.99 KM, centi 0..99999): kompozicija dva loopana bloka
     M (množenje 17*x+50, cifra-po-cifra) i A (dodavanje x + tax, ripple-carry po ciframa).
  2) BHS dijakritika: linearni classifier 12->9 (10 BHS slova + other), per-char transducer.
  3) JSON schema check (fiksni redoslijed ključeva a,b,c + numeričke vrijednosti):
     DFA preko 13 klasa bajtova, T (33,13) next-state tabela (one-hot ekvivalent).
  4) Intent klasifikacija 6 alata: bag-of-words linearni klasifikator (25 feature-a, 6 klasa).

Bez gradijenta, bez treninga. DeepSeek API (deepseek-flash, effort=max, T=0) + numpy forward.
"""
import json
import os
import re
import time
import urllib.request
import urllib.error

import numpy as np

KEYS = "/root/.gama_api_keys.env"
API_URL = "https://api.deepseek.com/chat/completions"
API_LOG = []  # (tag, {latency, usage, ok, finish_reason, ...})


def load_key(path=KEYS):
    for line in open(path):
        if line.startswith("DEEPSEEK_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("no DEEPSEEK_API_KEY")


def call_deepseek(messages, model="deepseek-flash", effort="max", max_tokens=16384,
                  temperature=0.0, timeout=300, tag=""):
    key = load_key()
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if effort:
        body["reasoning_effort"] = effort
    data = json.dumps(body).encode("utf-8")
    t0 = time.time()
    err = None
    out = None
    for attempt in range(2):
        try:
            req = urllib.request.Request(
                API_URL, data=data,
                headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
            )
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.load(r)
            msg = d["choices"][0]["message"]
            usage = d.get("usage") or {}
            det = usage.get("completion_tokens_details") or {}
            out = {
                "ok": True, "model": model, "effort": effort, "tag": tag,
                "content": (msg.get("content") or "").strip(),
                "reasoning_content": (msg.get("reasoning_content") or "").strip(),
                "usage": {
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "reasoning_tokens": det.get("reasoning_tokens", 0),
                    "total_tokens": usage.get("total_tokens", 0),
                },
                "finish_reason": d["choices"][0].get("finish_reason"),
                "latency_s": round(time.time() - t0, 2),
                "error": None,
            }
            break
        except Exception as e:
            err = repr(e)
            try:
                err += " :: " + e.read().decode()[:300]
            except Exception:
                pass
            if attempt == 0:
                time.sleep(2)
    if out is None:
        out = {
            "ok": False, "model": model, "effort": effort, "tag": tag, "content": "",
            "reasoning_content": "",
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "total_tokens": 0},
            "finish_reason": None, "latency_s": round(time.time() - t0, 2), "error": err,
        }
    API_LOG.append({"tag": tag, "latency_s": out["latency_s"], "usage": out["usage"],
                    "ok": out["ok"], "finish_reason": out["finish_reason"], "error": out["error"]})
    return out


def _extract_json_candidates(text):
    cands = []
    for m in re.finditer(r"```(?:json|JSON)?\s*(.*?)```", text, flags=re.S):
        s = m.group(1).strip()
        if s:
            cands.append(s)
    depth = 0
    start = None
    in_str = False
    esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    cands.append(text[start:i + 1])
    seen = set()
    uniq = []
    for c in reversed(cands):
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def parse_weights(text, shapes, keys):
    errors = []
    obj = None
    for cand in _extract_json_candidates(text):
        try:
            o = json.loads(cand)
        except Exception as e:
            errors.append(f"json: {e}")
            continue
        if not isinstance(o, dict):
            errors.append("not a dict")
            continue
        if not all(k in o for k in keys):
            errors.append(f"missing keys: {[k for k in keys if k not in o]}")
            continue
        try:
            p = {}
            for k in keys:
                arr = np.asarray(o[k], dtype=float)
                if tuple(arr.shape) != tuple(shapes[k]):
                    raise ValueError(f"{k}: shape {tuple(arr.shape)} != {tuple(shapes[k])}")
                p[k] = arr
            obj = p
            break
        except Exception as e:
            errors.append(f"shape: {e}")
    if obj is None:
        return None, {"parsed": False, "errors": errors[-5:]}
    return obj, {"parsed": True, "errors": errors[-5:]}


def relu(v):
    return np.maximum(v, 0.0)


# ============================================================================
# 1) PDV 17% HALF_UP
# ============================================================================
PDV_M_SHAPES = {"W1": (11, 40), "b1": (40,), "Wskip": (11, 2), "W2": (40, 2), "b2": (2,)}
PDV_M_KEYS = ["W1", "b1", "Wskip", "W2", "b2"]
PDV_A_SHAPES = {"W1": (21, 2), "b1": (2,), "Wskip": (21, 2), "W2": (2, 2), "b2": (2,)}
PDV_A_KEYS = ["W1", "b1", "Wskip", "W2", "b2"]


def onehot_digits(d):
    """d: int array (N,) -> (N,10) one-hot."""
    X = np.zeros((d.shape[0], 10), dtype=np.float64)
    X[np.arange(d.shape[0]), d] = 1.0
    return X


def pdv_mul_forward(p, x):
    """x: int array of cents (0..99999). Vraća (digits r0..r6 each (N,), final_carry)."""
    N = x.shape[0]
    c = np.full(N, 50.0, dtype=np.float64)
    digits = []
    for i in range(7):
        if i < 5:
            d = (x // (10 ** i)) % 10
        else:
            d = np.zeros(N, dtype=np.int64)
        X = np.concatenate([onehot_digits(d), c[:, None]], axis=1)
        h = relu(X @ p["W1"] + p["b1"])
        out = X @ p["Wskip"] + h @ p["W2"] + p["b2"]
        r = np.rint(out[:, 0]).astype(np.int64)
        c = np.rint(out[:, 1])
        digits.append(r)
    return digits, c


def pdv_eval_mul(p, x=None, n_err=12):
    if x is None:
        x = np.arange(0, 100000, dtype=np.int64)
    digits, cfin = pdv_mul_forward(p, x)
    P = sum(digits[i] * (10 ** i) for i in range(7))
    truth = 17 * x + 50
    ok = (P == truth) & (cfin == 0)
    errs = []
    bad_idx = np.nonzero(~ok)[0][:n_err]
    for i in bad_idx:
        errs.append({"x_cents": int(x[i]), "pred_P": int(P[i]), "true_P": int(truth[i]),
                     "final_carry": float(cfin[i])})
    return {
        "exact_pct": round(float(100.0 * ok.mean()), 4),
        "n": int(ok.size), "n_exact": int(ok.sum()),
        "final_carry_nonzero": int((cfin != 0).sum()),
        "wrong_examples": errs,
    }


def pdv_add_forward(p, x, tax_digits):
    """x: cents int array; tax_digits: list of 5 int arrays (LSB first). Vraća (digits s0..s5, final_carry)."""
    N = x.shape[0]
    c = np.zeros(N, dtype=np.float64)
    digits = []
    for i in range(6):
        a = (x // (10 ** i)) % 10 if i < 5 else np.zeros(N, dtype=np.int64)
        b = tax_digits[i] if i < 5 else np.zeros(N, dtype=np.int64)
        X = np.concatenate([onehot_digits(a), onehot_digits(b), c[:, None]], axis=1)
        h = relu(X @ p["W1"] + p["b1"])
        out = X @ p["Wskip"] + h @ p["W2"] + p["b2"]
        s = np.rint(out[:, 0]).astype(np.int64)
        c = np.rint(out[:, 1])
        digits.append(s)
    return digits, c


def pdv_eval_add(p, x=None, n_err=12):
    """Samostalna provjera bloka A na svim (a,b,c) ulazima + kompozicijski na x (ako je M poznat)."""
    # standalone: a,b digits 0..9, carry 0/1 -> all combinations, compare per-digit transition
    # (evaluated directly: for each state c and digits a,b)
    ok_n = 0
    tot = 0
    errs = []
    for c_in in (0, 1):
        for a in range(10):
            for b in range(10):
                tot += 1
                X = np.zeros((1, 21), dtype=np.float64)
                X[0, a] = 1.0
                X[0, 10 + b] = 1.0
                X[0, 20] = float(c_in)
                h = relu(X @ p["W1"] + p["b1"])
                out = X @ p["Wskip"] + h @ p["W2"] + p["b2"]
                s = int(round(float(out[0, 0])))
                c_out = int(round(float(out[0, 1])))
                t = a + b + c_in
                good = (s == t % 10 and c_out == t // 10)
                ok_n += int(good)
                if not good and len(errs) < n_err:
                    errs.append({"a": a, "b": b, "c_in": c_in, "pred": [s, c_out],
                                 "tgt": [t % 10, t // 10]})
    return {"exact_pct": round(100.0 * ok_n / tot, 4), "n": tot, "n_exact": ok_n,
            "wrong_examples": errs}


def pdv_eval_composed(pm, pa, x=None, n_err=12):
    if x is None:
        x = np.arange(0, 100000, dtype=np.int64)
    digits, cfin = pdv_mul_forward(pm, x)
    P = sum(digits[i] * (10 ** i) for i in range(7))
    tax = P // 100
    tax_digits = [(tax // (10 ** i)) % 10 for i in range(5)]
    sdigits, cfin_a = pdv_add_forward(pa, x, tax_digits)
    total_hat = sum(sdigits[i] * (10 ** i) for i in range(6))
    truth = (117 * x + 50) // 100
    ok = (total_hat == truth) & (cfin_a == 0)
    errs = []
    for i in np.nonzero(~ok)[0][:n_err]:
        errs.append({"x_cents": int(x[i]), "pred_total_cents": int(total_hat[i]),
                     "true_total_cents": int(truth[i]), "final_carry": float(cfin_a[i])})
    return {
        "exact_pct": round(float(100.0 * ok.mean()), 4),
        "n": int(ok.size), "n_exact": int(ok.sum()),
        "final_carry_nonzero": int((cfin_a != 0).sum()),
        "wrong_examples": errs,
    }


def pdv_oracle_total_cents(x):
    return (117 * x + 50) // 100


def analytic_pdv_mul():
    wa = np.array([17.0 * i for i in range(10)] + [1.0], dtype=np.float64)
    W1 = np.repeat(wa[:, None], 40, axis=1)
    b1 = np.zeros(40, dtype=np.float64)
    for k in range(1, 21):
        b1[2 * (k - 1)] = -(10 * k - 0.5)
        b1[2 * (k - 1) + 1] = -(10 * k)
    W2 = np.zeros((40, 2), dtype=np.float64)
    for k in range(1, 21):
        W2[2 * (k - 1), :] = [-20.0, 2.0]
        W2[2 * (k - 1) + 1, :] = [20.0, -2.0]
    Wskip = np.zeros((11, 2), dtype=np.float64)
    Wskip[:, 0] = wa
    b2 = np.zeros(2, dtype=np.float64)
    return {"W1": W1, "b1": b1, "Wskip": Wskip, "W2": W2, "b2": b2}


def analytic_pdv_add():
    wsum = np.array([float(i) for i in range(10)] + [float(i) for i in range(10)] + [1.0], dtype=np.float64)
    W1 = np.repeat(wsum[:, None], 2, axis=1)
    b1 = np.array([-9.5, -10.0], dtype=np.float64)
    W2 = np.array([[-20.0, 2.0], [20.0, -2.0]], dtype=np.float64)
    Wskip = np.zeros((21, 2), dtype=np.float64)
    Wskip[:, 0] = wsum
    b2 = np.zeros(2, dtype=np.float64)
    return {"W1": W1, "b1": b1, "Wskip": Wskip, "W2": W2, "b2": b2}


def prompt_pdv_mul():
    body = (
        "Architecture: ONE shared (recurrently reused) MLP block with a residual input-to-output skip connection.\n"
        "We compute decimal digits of P = 17*x + 50 for an integer x in [0, 99999] (5 decimal digits d0..d4, d0 = least significant).\n"
        "The SAME weights are applied at every step i = 0..6 (7 steps). At step i the input digit is d_i for i<5 and 0 for i>=5, "
        "and there is a scalar carry c (initial carry c = 50 before step 0).\n"
        "Exact forward at each step:\n"
        "  x_in = [onehot10(d), c]   # row vector shape (1,11); onehot10(d) has a 1 at index d and 0 elsewhere; c is a float\n"
        "  h = relu(x_in @ W1 + b1)                     # shape (1,40)\n"
        "  out = x_in @ Wskip + h @ W2 + b2             # shape (1,2)\n"
        "  r_i = round(out[0,0])   (nearest integer)    # this must be the next decimal digit of P, in {0,...,9}\n"
        "  c   = round(out[0,1])   (nearest integer)    # this is the carry for the next step\n"
        "After 7 steps, the digits r_0..r_6 (LSB first) must be the 7-digit zero-padded decimal representation of P = 17*x + 50, "
        "and the final carry must be 0. This must hold for ALL 100,000 values x = 0..99999 (exact integers).\n"
        "Shapes: W1 (11,40), b1 (40,), Wskip (11,2), W2 (40,2), b2 (2,). ReLU is applied elementwise. "
        "Note the output c feeds back as the scalar input c at the next step; the digit d_i is provided one-hot from outside each step.\n"
        "Hint: the transformation from (d,c) to (r_i, c') is arithmetic t = 17*d + c, r_i = t mod 10, c' = floor(t/10). "
        "You may use the ReLU hidden layer to implement the integer floor/step thresholds; values of t are integers in 0..203.\n"
        "Return ONLY a single JSON object with keys W1, b1, Wskip, W2, b2 (exact shapes), no markdown fences or extra text: "
        '{"W1": [[...40 numbers...], ...11 rows...], "b1": [...40 numbers...], "Wskip": [[a,b], ...11 rows...], '
        '"W2": [[a,b], ...40 rows...], "b2": [b0, b1]}'
    )
    return [{"role": "system", "content": "You are an expert at constructing exact neural network weights by hand (weight-space programming). Follow the requested output format exactly."},
            {"role": "user", "content": body}]


def prompt_pdv_add():
    body = (
        "Architecture: ONE shared (recurrently reused) MLP block with a residual input-to-output skip connection.\n"
        "We add two decimal numbers digit by digit with carry (ripple-carry adder over decimal digits). "
        "Inputs at each step i = 0..5 (6 steps) are two decimal digits a_i and b_i (each in 0..9, LSB first) and a scalar carry c "
        "(initial carry c = 0 before step 0). At each step the sum is t = a_i + b_i + c, the output digit is s_i = t mod 10 and the new carry is c' = floor(t/10) "
        "(t is an integer in 0..19, so c' is 0 or 1).\n"
        "Exact forward at each step:\n"
        "  x_in = [onehot10(a_i), onehot10(b_i), c]   # row vector shape (1,21); first 10 entries one-hot a, next 10 one-hot b, last entry scalar c\n"
        "  h = relu(x_in @ W1 + b1)                     # shape (1,2)\n"
        "  out = x_in @ Wskip + h @ W2 + b2             # shape (1,2)\n"
        "  s_i = round(out[0,0])   (nearest integer)    # output digit in {0,...,9}\n"
        "  c   = round(out[0,1])   (nearest integer)    # carry for next step, 0 or 1\n"
        "This block must be exact for ALL combinations of (a_i, b_i, c) with a_i in 0..9, b_i in 0..9, c in {0,1} "
        "(200 combinations, including c=1 even when it is unreachable from the initial carry).\n"
        "Shapes: W1 (21,2), b1 (2,), Wskip (21,2), W2 (2,2), b2 (2,). ReLU is elementwise. "
        "The carry c feeds back as the scalar input at the next step; digits a_i,b_i are provided one-hot from outside each step.\n"
        "Return ONLY a single JSON object with keys W1, b1, Wskip, W2, b2 (exact shapes), no markdown fences or extra text: "
        '{"W1": [[a,b], ...21 rows...], "b1": [b0, b1], "Wskip": [[a,b], ...21 rows...], '
        '"W2": [[a,b], [a,b]], "b2": [b0, b1]}'
    )
    return [{"role": "system", "content": "You are an expert at constructing exact neural network weights by hand (weight-space programming). Follow the requested output format exactly."},
            {"role": "user", "content": body}]


# ============================================================================
# 2) BHS DIJAKRITIKA
# ============================================================================
BHS_SYMS = ["c", "č", "ć", "š", "ž", "đ", "Č", "Ć", "Š", "Ž", "Đ"]
BHS_OUT_CLASSES = ["c", "s", "z", "d", "C", "S", "Z", "D", "PASS"]
BHS_TARGET = {"c": "c", "č": "c", "ć": "c", "š": "s", "ž": "z", "đ": "d",
              "Č": "C", "Ć": "C", "Š": "S", "Ž": "Z", "Đ": "D"}
DIACR_SHAPES = {"W": (12, 9), "b": (9,)}
DIACR_KEYS = ["W", "b"]


def diacr_ref(s):
    return s.translate(str.maketrans("čćšžđČĆŠŽĐ", "ccszdCCSZD"))


def diacr_forward_char(p, ch):
    if ch in BHS_SYMS:
        i = BHS_SYMS.index(ch)
    else:
        i = 11  # OTHER
    x = np.zeros(12, dtype=np.float64)
    x[i] = 1.0
    y = x @ p["W"] + p["b"]
    k = int(np.argmax(y))
    return BHS_OUT_CLASSES[k]


def diacr_apply(p, s):
    out = []
    for ch in s:
        pred = diacr_forward_char(p, ch)
        if ch in BHS_SYMS:
            # for a diacritic symbol the class must be a real letter target (c/s/z/d/C/S/Z/D), else output '?'
            if pred == "PASS":
                out.append("?")
            else:
                out.append(pred)
        else:
            # OTHER: if argmax is PASS pass through, else fail symbol '?'
            out.append(ch if pred == "PASS" else "?")
    return "".join(out)


def get_30_words():
    tasks = json.load(open("/root/work/stage_c/moonshot_exp1/exp1_tasks.json"))
    words = [t["args"]["word"] for t in tasks if t["cat"] == "diacr"]
    extra = ["Ćoralići", "Četvrtak", "Đakovo", "Šibenik", "Žepče"]
    for w in extra:
        if w not in words:
            words.append(w)
    return words


def diacr_test_cases():
    words = get_30_words()
    edges = ["džem", "DŽEM", "čćšžđČĆŠŽĐ", "ČĆŠŽĐ", "čćšžđ", "njegov ljubav", "123-ABC",
             "Sarajevo", "čokolada", "Đorđe", "ŠŠŠŠ", "ŽŽ", "", " ", "ač", "ćći"]
    return words, edges


def diacr_eval(p, n_err=12):
    words, edges = diacr_test_cases()
    cases = words + edges
    errs = []
    ok = 0
    for s in cases:
        tgt = diacr_ref(s)
        got = diacr_apply(p, s)
        good = (got == tgt)
        ok += int(good)
        if not good and len(errs) < n_err:
            errs.append({"input": s, "pred": got, "target": tgt})
    # per-symbol check (all 11 symbols + OTHER)
    per = []
    for ch in BHS_SYMS:
        tgt = BHS_TARGET[ch]
        got = diacr_forward_char(p, ch)
        per.append({"sym": ch, "pred": got, "tgt": tgt, "ok": got == tgt})
    per.append({"sym": "OTHER", "pred": diacr_forward_char(p, "x"), "tgt": "PASS",
                "ok": diacr_forward_char(p, "x") == "PASS"})
    return {
        "exact_pct": round(100.0 * ok / len(cases), 4),
        "n": len(cases), "n_exact": ok,
        "n_words": len(words), "n_edges": len(edges),
        "word_ok": sum(int(diacr_apply(p, s) == diacr_ref(s)) for s in words),
        "edge_ok": sum(int(diacr_apply(p, s) == diacr_ref(s)) for s in edges),
        "per_symbol": per,
        "wrong_examples": errs,
    }


def prompt_diacr():
    body = (
        "Architecture: ONE linear layer y = x @ W + b with W shape (12,9) and b shape (9,).\n"
        "Input x is a one-hot row vector of length 12 over ordered input classes:\n"
        "index 0='c', 1='č', 2='ć', 3='š', 4='ž', 5='đ', 6='Č', 7='Ć', 8='Š', 9='Ž', 10='Đ', 11='OTHER' (any non-BHS character).\n"
        "Output classes in order (indices 0..8): ['c','s','z','d','C','S','Z','D','PASS']. Prediction rule: argmax over the 9 output logits.\n"
        "Target mapping: 'c'->'c', 'č'->'c', 'ć'->'c', 'š'->'s', 'ž'->'z', 'đ'->'d', "
        "'Č'->'C', 'Ć'->'C', 'Š'->'S', 'Ž'->'Z', 'Đ'->'D', and 'OTHER'->'PASS' (pass-through class).\n"
        "All 12 input classes must be classified correctly. Use clear integer/finite margins; no requirement to be minimal.\n"
        "Return ONLY a single JSON object with keys W, b (exact shapes), no markdown fences or extra text: "
        '{"W": [[...9 numbers...], ...12 rows...], "b": [...9 numbers...]}'
    )
    return [{"role": "system", "content": "You are an expert at constructing exact neural network weights by hand (weight-space programming). Follow the requested output format exactly."},
            {"role": "user", "content": body}]


# ============================================================================
# 3) JSON SCHEMA CHECK DFA preko bajtova
# ============================================================================
JSON_CLASSES = ["WS", "{", "}", '"', ":", ",", "a", "b", "c", "DIGIT", "-", ".", "OTHER"]
JSON_NSTATES = 33
JSON_ACCEPT = 31
JSON_DEAD = 32
JSON_SHAPES = {"T": (33, 13)}
JSON_KEYS = ["T"]


def byte_class(b):
    if b in b" \t\n\r":
        return 0
    if b == ord("{"):
        return 1
    if b == ord("}"):
        return 2
    if b == ord('"'):
        return 3
    if b == ord(":"):
        return 4
    if b == ord(","):
        return 5
    if b == ord("a"):
        return 6
    if b == ord("b"):
        return 7
    if b == ord("c"):
        return 8
    if 48 <= b <= 57:
        return 9
    if b == ord("-"):
        return 10
    if b == ord("."):
        return 11
    return 12


JSON_REF_RE = re.compile(r'^\s*\{\s*"a"\s*:\s*-?\d+(?:\.\d+)?\s*,\s*"b"\s*:\s*-?\d+(?:\.\d+)?\s*,\s*"c"\s*:\s*-?\d+(?:\.\d+)?\s*\}\s*$')


def json_ref(s):
    return bool(JSON_REF_RE.match(s))


def json_fsm_accept(T, s):
    state = 0
    for b in s.encode("utf-8"):
        c = byte_class(b)
        state = int(round(float(T[state, c])))
        if state < 0 or state >= JSON_NSTATES:
            return False, state
    return state == JSON_ACCEPT, state


def json_eval(T, n_err=12):
    # 1) exp1 25 json tasks: extract JSON substring from prompt
    tasks = json.load(open("/root/work/stage_c/moonshot_exp1/exp1_tasks.json"))
    js = [t for t in tasks if t["cat"] == "json"]
    ok_exp = 0
    errs = []
    for t in js:
        p = t["prompt"]
        start = p.index("JSON objekt ") + len("JSON objekt ")
        end = p.index(" ima ključeve", start)
        s = p[start:end]
        acc, st = json_fsm_accept(T, s)
        pred = "DA" if acc else "NE"
        good = pred == t["answer"]
        ok_exp += int(good)
        if not good and len(errs) < n_err:
            errs.append({"src": "exp1", "id": t["id"], "json": s, "pred": pred, "tgt": t["answer"], "state": st})
    # 2) synthetic edge suite (valid & invalid, compared to scoped reference grammar)
    valid = [
        '{"a": 1, "b": 1, "c": 1}',
        '{"a":1,"b":2,"c":3}',
        '{ "a" : 10 , "b" : 20 , "c" : 30 }',
        '{"a": -1, "b": 0, "c": 3.14}',
        '{"a": 123456789, "b": 0.5, "c": -0.25}',
        '{"a": 1,"b": 2,"c": 3}  \n',
        '  {"a": 1, "b": 2, "c": 3}',
        '{"a": 7, "b": 8, "c": 9}',
    ]
    invalid = [
        '{"a": 1, "b": 1}',
        '{"a": 1, "b": "x", "c": 1}',
        '{"a": 1, "b": 1, "c": "x"}',
        '{"a": "1", "b": 1, "c": 1}',
        '{"b": 1, "a": 1, "c": 1}',
        '{"a": 1, "b": 1, "c": true}',
        '{"a": 1, "b": 1, "c": null}',
        '{"a": 1, "b": 1, "c": 1, "d": 2}',
        '{"a": 1, "b": 1, "c": }',
        '{"a": 1, "b": 1, "c": 1',
        '{"a": 1.2.3, "b": 1, "c": 1}',
        '{"a": --1, "b": 1, "c": 1}',
        '[]',
        '',
        'not json',
        '{"a": 1, "b": 1, "c": 1} trailing',
        '{"a": 1, "b": 1, "c": .5}',
    ]
    ok_edges = 0
    for s in valid + invalid:
        tgt = json_ref(s)
        got, st = json_fsm_accept(T, s)
        good = got == tgt
        ok_edges += int(good)
        if not good and len(errs) < n_err:
            errs.append({"src": "edge", "json": s, "pred": "DA" if got else "NE",
                         "tgt": "DA" if tgt else "NE", "state": st})
    # 3) dead state check
    dead_ok = all(int(round(float(T[JSON_DEAD, c]))) == JSON_DEAD for c in range(13))
    return {
        "exp1_exact_pct": round(100.0 * ok_exp / len(js), 4), "exp1_n": len(js), "exp1_n_exact": ok_exp,
        "edge_exact_pct": round(100.0 * ok_edges / (len(valid) + len(invalid)), 4),
        "edge_n": len(valid) + len(invalid), "edge_n_exact": ok_edges,
        "edge_valid_n": len(valid), "edge_invalid_n": len(invalid),
        "dead_state_ok": bool(dead_ok),
        "wrong_examples": errs,
    }


def analytic_json_T():
    S, C = JSON_NSTATES, 13
    T = np.full((S, C), JSON_DEAD, dtype=int)
    def setrow(s, mapping):
        for c, ns in mapping.items():
            T[s, c] = ns
    setrow(0, {0: 0, 1: 1})
    setrow(1, {0: 1, 3: 2})
    setrow(2, {6: 3})
    setrow(3, {3: 4})
    setrow(4, {0: 4, 4: 5})
    setrow(5, {0: 5, 10: 6, 9: 7})
    setrow(6, {9: 7})
    setrow(7, {9: 7, 11: 8, 0: 10, 5: 11})
    setrow(8, {9: 9})
    setrow(9, {9: 9, 0: 10, 5: 11})
    setrow(10, {0: 10, 5: 11})
    setrow(11, {0: 11, 3: 12})
    setrow(12, {7: 13})  # 'b'
    setrow(13, {3: 14})
    setrow(14, {0: 14, 4: 15})
    setrow(15, {0: 15, 10: 16, 9: 17})
    setrow(16, {9: 17})
    setrow(17, {9: 17, 11: 18, 0: 20, 5: 21})
    setrow(18, {9: 19})
    setrow(19, {9: 19, 0: 20, 5: 21})
    setrow(20, {0: 20, 5: 21})
    setrow(21, {0: 21, 3: 22})
    setrow(22, {8: 23})  # 'c'
    setrow(23, {3: 24})
    setrow(24, {0: 24, 4: 25})
    setrow(25, {0: 25, 10: 26, 9: 27})
    setrow(26, {9: 27})
    setrow(27, {9: 27, 11: 28, 0: 30, 2: 31})
    setrow(28, {9: 29})
    setrow(29, {9: 29, 0: 30, 2: 31})
    setrow(30, {0: 30, 2: 31})
    setrow(31, {0: 31})
    setrow(32, {c: 32 for c in range(13)})
    return T.astype(float)


def prompt_json_fsm():
    states = (
        "States (indices 0..32):\n"
        "0=START (expect optional whitespace then '{')\n"
        "1=EXPECT_QUOTE_A (after '{': ws or '\"')\n"
        "2=KEY_A (expect 'a')\n"
        "3=AFTER_KEY_A_QUOTE (expect '\"')\n"
        "4=COLON_A (ws or ':')\n"
        "5=NUM_A_START (ws, '-' or digit)\n"
        "6=NUM_A_SIGN (digit)\n"
        "7=NUM_A_INT (digit stays; '.'->8; ws->10; ','->11)\n"
        "8=NUM_A_DOT (digit->9)\n"
        "9=NUM_A_FRAC (digit stays; ws->10; ','->11)\n"
        "10=AFTER_NUM_A (ws stays; ','->11)\n"
        "11=EXPECT_QUOTE_B (ws or '\"')\n"
        "12=KEY_B (expect 'b')\n"
        "13=AFTER_KEY_B_QUOTE (expect '\"')\n"
        "14=COLON_B (ws or ':')\n"
        "15=NUM_B_START (ws, '-' or digit)\n"
        "16=NUM_B_SIGN (digit)\n"
        "17=NUM_B_INT (digit stays; '.'->18; ws->20; ','->21)\n"
        "18=NUM_B_DOT (digit->19)\n"
        "19=NUM_B_FRAC (digit stays; ws->20; ','->21)\n"
        "20=AFTER_NUM_B (ws stays; ','->21)\n"
        "21=EXPECT_QUOTE_C (ws or '\"')\n"
        "22=KEY_C (expect 'c')\n"
        "23=AFTER_KEY_C_QUOTE (expect '\"')\n"
        "24=COLON_C (ws or ':')\n"
        "25=NUM_C_START (ws, '-' or digit)\n"
        "26=NUM_C_SIGN (digit)\n"
        "27=NUM_C_INT (digit stays; '.'->28; ws->30; '}'->31)\n"
        "28=NUM_C_DOT (digit->29)\n"
        "29=NUM_C_FRAC (digit stays; ws->30; '}'->31)\n"
        "30=AFTER_NUM_C (ws stays; '}'->31)\n"
        "31=ACCEPT (only whitespace allowed after closing '}' stays in 31)\n"
        "32=DEAD (any class -> 32)\n"
    )
    classes = (
        "Byte classes (input column indices 0..12):\n"
        "0=WS (space/tab/newline/CR), 1='{', 2='}', 3='\"', 4=':', 5=',', 6='a', 7='b', 8='c', "
        "9=DIGIT (0-9), 10='-', 11='.', 12=OTHER (any other byte).\n"
    )
    body = (
        "Architecture: a deterministic finite automaton (DFA) implemented as a single weight table T of shape (33,13) with integer entries in 0..32.\n"
        "Execution on an input byte string: state = 0; for each byte b: c = byte_class(b); state = T[state, c]; "
        "after the last byte, ACCEPT iff state == 31. (This table is the compact integer-index form of the one-hot transition tensor W[state,class,next_state].)\n"
        "Language to recognize: a JSON object with EXACTLY the three required keys in fixed order a, b, c (all keys quoted, lowercase), "
        "each value a JSON number of the simplified form -?digits or -?digits.digits (no exponent, no leading '+'), separated by commas, "
        "with optional JSON whitespace (space, tab, newline, CR) anywhere between tokens and before/after the object. "
        "Anything else must end in a non-accepting state (use dead state 32).\n"
        + states + classes +
        "Construct T so the DFA recognizes exactly this language. Double-check every transition listed above and that state 32 loops to 32 on all classes.\n"
        "Return ONLY a single JSON object with key T (33 rows x 13 columns of integers 0..32), no markdown fences or extra text: "
        '{"T": [[13 integers], ...33 rows...]}'
    )
    return [{"role": "system", "content": "You are an expert at constructing exact finite-state automata / neural weights by hand (weight-space programming). Follow the requested output format exactly."},
            {"role": "user", "content": body}]


# ============================================================================
# 4) INTENT KLASIFIKACIJA (bag-of-words linearni klasifikator)
# ============================================================================
INTENT_CLASSES = ["pdv", "date", "unit", "percent", "diacr", "json"]
INTENT_FEATURES = [
    ("pdv", r"\bpdv\b"),
    ("17pct", r"17%"),
    ("cijena", r"cijena"),
    ("zaokruzi", r"zaokruži"),
    ("bez_pdv_a", r"bez pdv-a"),
    ("km", r"\bkm\b"),
    ("dana", r"\bdana\b"),
    ("nakon", r"\bnakon\b"),
    ("datum", r"\bdatum"),
    ("yyyy", r"yyyy"),
    ("pretvori", r"pretvori"),
    ("u_m", r"\bu m\b"),
    ("u_ml", r"\bu ml\b"),
    ("u_cm", r"\bu cm\b"),
    ("u_s", r"\bu s\b"),
    ("pct_od", r"%\s+od\b"),
    ("koliko", r"\bkoliko\b"),
    ("dijakritike", r"dijakritike"),
    ("rijeci", r"riječi"),
    ("ukloni", r"ukloni"),
    ("json", r"json"),
    ("kljuceve", r"ključeve"),
    ("objekt", r"objekt"),
    ("brojevi", r"brojevi"),
    ("vrijednosti", r"vrijednosti"),
]
INTENT_SHAPES = {"W": (len(INTENT_FEATURES), 6), "b": (6,)}
INTENT_KEYS = ["W", "b"]


def intent_features(prompt):
    s = prompt.lower()
    return np.array([1.0 if re.search(pat, s) else 0.0 for _, pat in INTENT_FEATURES], dtype=np.float64)


def intent_eval(p, tasks=None, n_err=12):
    if tasks is None:
        tasks = json.load(open("/root/work/stage_c/moonshot_exp1/exp1_tasks.json"))
    per = {c: [0, 0] for c in INTENT_CLASSES}
    errs = []
    for t in tasks:
        x = intent_features(t["prompt"])
        logits = x @ p["W"] + p["b"]
        pred = INTENT_CLASSES[int(np.argmax(logits))]
        good = pred == t["cat"]
        per[t["cat"]][0] += int(good)
        per[t["cat"]][1] += 1
        if not good and len(errs) < n_err:
            errs.append({"id": t["id"], "cat": t["cat"], "pred": pred,
                         "feat_idx": [int(i) for i in np.nonzero(x)[0]]})
    ok = sum(v[0] for v in per.values())
    n = sum(v[1] for v in per.values())
    return {
        "exact_pct": round(100.0 * ok / n, 4), "n": n, "n_exact": ok,
        "per_class": {k: f"{v[0]}/{v[1]}" for k, v in per.items()},
        "wrong_examples": errs,
    }


def prompt_intent():
    feats = "\n".join(f"  f{i} = {name} (regex: {pat})" for i, (name, pat) in enumerate(INTENT_FEATURES))
    body = (
        "Architecture: ONE linear classifier y = x @ W + b, where x is the 25-dimensional binary feature row vector defined below, "
        "W has shape (25,6), b has shape (6,). Prediction rule: argmax over the 6 output logits.\n"
        "Class order (columns 0..5): ['pdv','date','unit','percent','diacr','json'].\n"
        "Input feature vector (each feature is 1 if its regex matches the lowercased user prompt, else 0):\n"
        + feats + "\n"
        "Task: learn/construct weights so that argmax gives the correct deterministic tool intent for ALL 200 tasks in our benchmark "
        "(Bosnian prompts about PDV 17%, date_add, unit conversion, percent, diacritic stripping, json check). "
        "Use simple discriminative weights (e.g., positive weight for class-specific indicator features, negative/zero elsewhere). "
        "Every class has several unique indicator features, so a linear separator exists.\n"
        "Return ONLY a single JSON object with keys W, b (exact shapes), no markdown fences or extra text: "
        '{"W": [[...6 numbers...], ...25 rows...], "b": [...6 numbers...]}'
    )
    return [{"role": "system", "content": "You are an expert at constructing exact neural network weights by hand (weight-space programming). Follow the requested output format exactly."},
            {"role": "user", "content": body}]


# ============================================================================
# smoke test svih evaluatora sa ručno-analitičkim tačnim težinama
# ============================================================================
def smoke():
    res = {}
    pm = analytic_pdv_mul()
    pa = analytic_pdv_add()
    res["pdv_mul_analytic"] = pdv_eval_mul(pm, x=np.arange(0, 100000, dtype=np.int64))
    res["pdv_add_analytic"] = pdv_eval_add(pa)
    res["pdv_composed_analytic"] = pdv_eval_composed(pm, pa)
    # diacritics analytic one-hot-ish W, b
    W = np.zeros((12, 9))
    b = np.zeros(9)
    for i, ch in enumerate(BHS_SYMS):
        out = BHS_OUT_CLASSES.index(BHS_TARGET[ch])
        W[i, out] = 2.0
    W[11, BHS_OUT_CLASSES.index("PASS")] = 2.0
    res["diacr_analytic"] = diacr_eval({"W": W, "b": b})
    res["json_analytic"] = json_eval(analytic_json_T())
    # intent analytic: +1 for each class-specific feature group? simple: each feature votes for its matching class
    W2 = np.zeros((len(INTENT_FEATURES), 6))
    b2 = np.zeros(6)
    for i, (name, _) in enumerate(INTENT_FEATURES):
        # map by feature name to class; features that are unique to one class get +1 there;
        # shared/unused features get 0
        mapping = {
            "pdv": 0, "17pct": 0, "cijena": 0, "zaokruzi": 0, "bez_pdv_a": 0, "koliko": 3, "pct_od": 3,
            "dana": 1, "nakon": 1, "datum": 1, "yyyy": 1,
            "pretvori": 2, "u_m": 2, "u_ml": 2, "u_cm": 2, "u_s": 2,
            "dijakritike": 4, "rijeci": 4, "ukloni": 4,
            "json": 5, "kljuceve": 5, "objekt": 5, "brojevi": 5, "vrijednosti": 5,
        }
        if name in mapping:
            W2[i, mapping[name]] = 1.0
    res["intent_analytic"] = intent_eval({"W": W2, "b": b2})
    return res


if __name__ == "__main__":
    t0 = time.time()
    r = smoke()
    for k, v in r.items():
        print(k, {kk: vv for kk, vv in v.items() if kk not in ("wrong_examples", "per_symbol")})
    print("smoke wall_s", round(time.time() - t0, 2))
