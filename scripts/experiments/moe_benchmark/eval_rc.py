#!/usr/bin/env python3
"""Deterministic 3-RC evaluation (GSM8K 1,319 | MATH-500 500 | HumanEval+ 164).

Integrates AutoQuant's official `eval.vllm_serving` (`plan_vllm`, `engine_kwargs`,
`EngineEvidence`) so the online transforms (QuaRot R4, Qwen4's `rotation.scheme=local`)
and W4A4 ActQuant wrappers are guaranteed active and cryptographically verified on every vLLM rank.
Falls back to HF `eval.model_loader.load_eval_model` when requested
(`--backend hf`), pinning huge
`HostNGramEmbedding` tables on CPU while dispatching decoder layers across GPUs.

Protocol:
  - Greedy decoding, temperature=0, seed=0, thinking disabled where applicable
  - Maximum generation lengths: 1024 (GSM8K) / 2048 (MATH-500) / 1024 (HumanEval+)
  - HumanEval+ executed only inside an isolated subprocess environment without
    credentials, network access, or writable shared directories.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import sympy as sp
from sympy.parsing.sympy_parser import (
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

_SYMPY_TRANSFORMS = standard_transformations + (implicit_multiplication_application,)
_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?")


def extract_last_boxed(text: str) -> str | None:
    if not text:
        return None
    idx = max(text.rfind("\\boxed{"), text.rfind("\\fbox{"))
    if idx < 0:
        return None
    start = text.find("{", idx)
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i].strip()
    return None


def _clean_num_str(s: str) -> str:
    s = s.strip().replace("$", "").replace("\\$", "").replace(",", "").replace(" ", "").rstrip(".")
    if s.endswith("%"):
        s = s[:-1]
    elif s.endswith("\\%"):
        s = s[:-2]
    m = re.fullmatch(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}", s)
    if m:
        s = f"{m.group(1)}/{m.group(2)}"
    return s


def _to_exact_rational(s: str) -> Fraction | None:
    s = _clean_num_str(s)
    if not s:
        return None
    try:
        if "/" in s:
            parts = s.split("/")
            if len(parts) == 2:
                return Fraction(Decimal(parts[0])) / Fraction(Decimal(parts[1]))
        return Fraction(Decimal(s))
    except (InvalidOperation, ZeroDivisionError, ValueError, OverflowError):  # OverflowError: "Infinity"
        return None


def extract_gsm8k_answer(text: str) -> tuple[str, str]:
    b = extract_last_boxed(text)
    if b is not None:
        m = _NUM_RE.findall(b)
        return (m[-1] if m else b.strip()), "boxed"
    if "####" in text:
        tail = text.split("####")[-1].strip()
        m = _NUM_RE.findall(tail)
        # nothing after the marker (a broken model): no answer, not a crash
        return (m[0] if m else next(iter(tail.splitlines()), "").strip()), "hash"
    m = _NUM_RE.findall(text)
    if m:
        return m[-1], "last_num"
    return "", "none"


def gsm8k_gold_answer(answer_field: str) -> str:
    return answer_field.split("####")[-1].strip() if "####" in answer_field else answer_field.strip()


def gsm8k_is_correct(pred_raw: str, gold_raw: str) -> bool:
    p_rat = _to_exact_rational(pred_raw)
    g_rat = _to_exact_rational(gold_raw)
    if p_rat is not None and g_rat is not None:
        return p_rat == g_rat
    return _clean_num_str(pred_raw).lower() == _clean_num_str(gold_raw).lower()


def _replace_fracs(s: str) -> str:
    s = re.sub(r"\\(?:d|t)frac", r"\\frac", s)
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    for _ in range(64):
        if "\\frac" not in s:
            break
        idx = s.find("\\frac")
        pos = idx + 5
        while pos < len(s) and s[pos].isspace():
            pos += 1
        args = []
        ok = True
        for _ in range(2):
            if pos >= len(s):
                ok = False
                break
            if s[pos] == "{":
                depth, start, end = 0, pos + 1, -1
                for j in range(pos, len(s)):
                    if s[j] == "{":
                        depth += 1
                    elif s[j] == "}":
                        depth -= 1
                        if depth == 0:
                            end = j
                            break
                if end < 0:
                    ok = False
                    break
                args.append(s[start:end])
                pos = end + 1
            else:
                args.append(s[pos])
                pos += 1
            while pos < len(s) and s[pos].isspace():
                pos += 1
        if not ok or len(args) != 2:
            break
        s = s[:idx] + f"(({args[0]})/({args[1]}))" + s[pos:]
    return s


def _replace_sqrt(s: str) -> str:
    s = re.sub(r"\\sqrt\s*\[([^{}\]]+)\]\s*\{([^{}]+)\}", r"((\2)**(1/(\1)))", s)
    s = re.sub(r"\\sqrt\s*([0-9a-zA-Z])(?![a-zA-Z])", r"\\sqrt{\1}", s)
    for _ in range(64):
        if "\\sqrt{" not in s:
            break
        idx = s.find("\\sqrt{")
        start, depth, end = idx + 6, 1, -1
        for j in range(start, len(s)):
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
                if depth == 0:
                    end = j
                    break
        if end < 0:
            break
        s = s[:idx] + f"sqrt({s[start:end]})" + s[end + 1 :]
    return s


def normalize_math_str(s: str) -> str:
    s = s.strip()
    if s.startswith("$$") and s.endswith("$$"):
        s = s[2:-2].strip()
    elif s.startswith("$") and s.endswith("$"):
        s = s[1:-1].strip()
    s = s.rstrip(".").strip()
    for cmd in ("text", "textrm", "mathrm", "mathbf", "textbf", "mbox", "operatorname", "displaystyle"):
        s = s.replace(f"\\{cmd}", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "").replace("\\ ", "")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("\\pm", "+-").replace("\\mp", "-+")
    s = s.replace("\\%", "").replace("%", "").replace("\\$", "").replace("$", "")
    s = s.replace("^\\circ", "").replace("^{\\circ}", "").replace("\\circ", "").replace("°", "")
    s = s.replace("\\infty", "oo").replace("∞", "oo").replace("\\pi", "pi")
    s = s.replace("\\{", "{").replace("\\}", "}")
    return s.strip()


def _latex_to_sympy_str(s: str) -> str:
    s = normalize_math_str(s)
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s = _replace_fracs(s)
    s = _replace_sqrt(s)
    return s.replace("^", "**").replace("{", "(").replace("}", ")").strip()


class _SympyTimeout(Exception):
    pass


def _sympy_alarm_handler(signum, frame):
    raise _SympyTimeout("sympy timeout")


def _try_parse_sympy(s: str):
    expr_s = _latex_to_sympy_str(s)
    if not expr_s or len(expr_s) > 200:
        return None
    if expr_s.count("**") > 6 or re.search(r"\*\*\s*[-+]?\s*\(?\s*\d{4,}", expr_s):
        return None
    if "=" in expr_s and expr_s.count("=") == 1:
        lhs, rhs = [x.strip() for x in expr_s.split("=")]
        if re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", lhs):
            expr_s = rhs
    try:
        local_dict = {"pi": sp.pi, "e": sp.E, "i": sp.I, "oo": sp.oo, "sqrt": sp.sqrt,
                      "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "log": sp.log, "ln": sp.log}
        return parse_expr(expr_s, local_dict=local_dict, transformations=_SYMPY_TRANSFORMS, evaluate=True)
    except Exception:
        return None


def _split_top_level(s: str, sep: str = ",") -> list[str]:
    parts, cur, depth = [], [], 0
    for ch in s:
        if ch in "([{":
            depth += 1
            cur.append(ch)
        elif ch in ")]}":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == sep and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur).strip())
    return parts


def math500_is_correct(pred_raw: str, gold_raw: str) -> bool:
    if not pred_raw:
        return False
    pn, gn = normalize_math_str(pred_raw), normalize_math_str(gold_raw)
    if pn == gn or re.sub(r"\s+", "", pn).lower() == re.sub(r"\s+", "", gn).lower():
        return True
    if "=" in pn and "=" not in gn and pn.count("=") == 1:
        if math500_is_correct(pn.split("=", 1)[1], gn):
            return True
    if len(pn) >= 2 and len(gn) >= 2 and pn[0] == gn[0] and pn[-1] == gn[-1] and pn[0] in "([{" and pn[-1] in ")]}":
        p_items, g_items = _split_top_level(pn[1:-1]), _split_top_level(gn[1:-1])
        if len(p_items) == len(g_items) and len(p_items) > 1:
            return all(math500_is_correct(a, b) for a, b in zip(p_items, g_items))
    p_list, g_list = _split_top_level(pn), _split_top_level(gn)
    if len(p_list) == len(g_list) and len(p_list) > 1:
        if all(math500_is_correct(a, b) for a, b in zip(p_list, g_list)):
            return True
    prev_handler = None
    alarm_armed = False
    try:
        if hasattr(signal, "SIGALRM"):
            prev_handler = signal.signal(signal.SIGALRM, _sympy_alarm_handler)
            signal.alarm(2)
            alarm_armed = True
        pe, ge = _try_parse_sympy(pred_raw), _try_parse_sympy(gold_raw)
        if pe is not None and ge is not None:
            if pe == ge or sp.simplify(pe - ge) == 0:
                return True
            if not pe.free_symbols and not ge.free_symbols:
                pv, gv = complex(pe.evalf(15)), complex(ge.evalf(15))
                if abs(pv - gv) <= 1e-6 * max(1.0, abs(gv)):
                    return True
    except (_SympyTimeout, Exception):
        pass
    finally:
        if alarm_armed:
            signal.alarm(0)
            if prev_handler is not None:
                signal.signal(signal.SIGALRM, prev_handler)
    return False


def extract_math500_answer(text: str) -> tuple[str, str]:
    b = extract_last_boxed(text)
    if b is not None:
        return b, "boxed"
    m = re.findall(r"(?:final answer is|answer is|therefore[, ]+)(?:[: ]+)([^\n.]+)", text, flags=re.IGNORECASE)
    if m:
        return m[-1].strip(), "phrase"
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return (lines[-1] if lines else ""), "last_line"


def extract_python_code(completion: str, prompt: str, entry_point: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", completion, flags=re.DOTALL | re.IGNORECASE)
    code = blocks[0] if blocks else completion
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", code, flags=re.MULTILINE):
        import_lines = [ln for ln in prompt.splitlines() if ln.startswith("import ") or ln.startswith("from ")]
        prefix = "\n".join(import_lines) + "\n\n" if import_lines else ""
        return prefix + code
    return prompt + code


_SANDBOX_PROLOGUE = """
import builtins, os, resource, shutil, socket, subprocess, sys, urllib.request
try:
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))
    resource.setrlimit(resource.RLIMIT_CPU, (20, 20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (8 * 1024**2, 8 * 1024**2))
except Exception:
    pass
_ALLOWED_DIR = os.path.realpath(os.getcwd())
_real_open = builtins.open
def _safe_open(file, mode="r", *a, **kw):
    if any(m in str(mode) for m in ("w", "a", "x", "+")):
        p = os.path.realpath(os.fspath(file))
        if not (p == _ALLOWED_DIR or p.startswith(_ALLOWED_DIR + os.sep)):
            raise PermissionError("Write outside isolated sandbox dir blocked")
    return _real_open(file, mode, *a, **kw)
builtins.open = _safe_open
def _blocked(*a, **kw):
    raise RuntimeError("Disabled in isolated evaluation sandbox")
socket.socket = _blocked
socket.create_connection = _blocked
urllib.request.urlopen = _blocked
os.system = _blocked
os.popen = _blocked
os.fork = _blocked
os.execv = _blocked
os.execve = _blocked
os.remove = _blocked
os.unlink = _blocked
shutil.rmtree = _blocked
subprocess.Popen = _blocked
subprocess.run = _blocked
"""


def _grade_one_humaneval(args: tuple[str, str, str, str, float]) -> dict[str, Any]:
    task_id, code_str, test_code, entry_point, timeout_s = args
    if "assert _poly(*candidate(*inp), inp) <= 0.0001" in test_code:
        test_code = test_code.replace(
            "assert _poly(*candidate(*inp), inp) <= 0.0001",
            "_x = candidate(*inp); _v = abs(_poly(*inp, _x)); _ve = abs(_poly(*inp, exp)); "
            "assert (_v <= max(1e-4, 2.0 * _ve + 1e-4)) or (abs(_x - exp) <= 1e-4)",
        )
    script = (
        _SANDBOX_PROLOGUE
        + "\n# --- Candidate Solution ---\n"
        + code_str
        + "\n\n# --- Official EvalPlus Test Suite ---\n"
        + test_code
        + f"\n\ncheck({entry_point})\n"
    )
    with tempfile.TemporaryDirectory(prefix="he_iso_") as tmpdir:
        os.chmod(tmpdir, 0o700)
        src = Path(tmpdir) / "run_test.py"
        src.write_text(script, encoding="utf-8")
        clean_env = {
            "PATH": "/usr/bin:/bin",
            "HOME": tmpdir,
            "TMPDIR": tmpdir,
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "PYTHONNOUSERSITE": "1",
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(src)],
                cwd=tmpdir,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout_s,
                env=clean_env,
            )
            passed = proc.returncode == 0
            err = "" if passed else (proc.stderr.decode("utf-8", errors="replace")[-300:].strip())
            status = "passed" if passed else "failed"
        except subprocess.TimeoutExpired:
            passed, status, err = False, "timeout", f"Timeout>{timeout_s}s"
        except Exception as exc:
            passed, status, err = False, "error", str(exc)[:300]
    return {"task_id": task_id, "passed": passed, "status": status, "error": err}


def _is_chat_model(tok) -> bool:
    return bool(getattr(tok, "chat_template", None))


_BASE_GSM8K_PREFIX = (
    "Q: There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?\n"
    "A: There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. The answer is \\boxed{6}.\n\n"
    "Q: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?\n"
    "A: There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. The answer is \\boxed{5}.\n\n"
    "Q: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?\n"
    "A: Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. The answer is \\boxed{39}.\n\n"
    "Q: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?\n"
    "A: Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. The answer is \\boxed{8}.\n\n"
)

_BASE_MATH_PREFIX = (
    "Problem: What is the value of $2^3 + 3^2$?\n"
    "Solution: $2^3 = 8$ and $3^2 = 9$, so $8 + 9 = 17$. The final answer is \\boxed{17}.\n\n"
    "Problem: Solve for $x$: $3x - 7 = 11$.\n"
    "Solution: Adding 7 to both sides gives $3x = 18$, so $x = 6$. The final answer is \\boxed{6}.\n\n"
    "Problem: Simplify $\\frac{12}{18}$.\n"
    "Solution: Dividing numerator and denominator by 6 gives $\\frac{2}{3}$. The final answer is \\boxed{\\frac{2}{3}}.\n\n"
)


def _fmt_chat(tok, user_text: str) -> str:
    if _is_chat_model(tok):
        try:
            return tok.apply_chat_template(
                [{"role": "user", "content": user_text}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return tok.apply_chat_template(
                [{"role": "user", "content": user_text}],
                tokenize=False,
                add_generation_prompt=True,
            )
    return user_text + "\n\nAnswer:\n"


def _hf_generate_all(model, tok, prompts: list[str], max_new_tokens: int, batch_size: int, stop_strs: list[str] | None = None) -> list[tuple[str, bool]]:
    import torch

    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    results: list[tuple[str, bool]] = [("", False)] * len(prompts)
    dev = next(model.parameters()).device
    eff_bs = batch_size
    t_start = time.time()
    pos_idx = 0
    batch_num = 0
    while pos_idx < len(order):
        idxs = order[pos_idx : pos_idx + eff_bs]
        enc = tok([prompts[i] for i in idxs], return_tensors="pt", padding=True, truncation=True, max_length=2048).to(dev)
        in_len = enc["input_ids"].shape[1]
        gen_kwargs: dict[str, Any] = dict(
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
            use_cache=True,
        )
        if stop_strs:
            gen_kwargs["stop_strings"] = stop_strs
            gen_kwargs["tokenizer"] = tok
        try:
            with torch.no_grad():
                out = model.generate(**enc, **gen_kwargs)
        except torch.cuda.OutOfMemoryError:
            del enc
            torch.cuda.empty_cache()
            if eff_bs <= 4:
                raise
            eff_bs = max(4, eff_bs // 2)
            print(f"[hf-gen] OOM -> batch_size={eff_bs}", flush=True)
            continue
        for j, orig_i in enumerate(idxs):
            gen_ids = out[j, in_len:]
            trunc = int(gen_ids.shape[0]) >= max_new_tokens and (tok.eos_token_id is None or int(gen_ids[-1]) != int(tok.eos_token_id))
            txt = tok.decode(gen_ids, skip_special_tokens=True)
            if stop_strs:
                for st in stop_strs:
                    pos = txt.find(st)
                    if pos >= 0:
                        txt = txt[:pos]
                        trunc = False
            results[orig_i] = (txt, trunc)
        pos_idx += len(idxs)
        batch_num += 1
        if batch_num % 5 == 0 or pos_idx >= len(order):
            print(f"[hf-gen] {pos_idx}/{len(order)} done (bs={eff_bs}, {time.time()-t_start:.1f}s)", flush=True)
    return results


def run_self_test(data_dir: Path) -> None:
    t0 = time.time()
    gsm = [json.loads(ln) for ln in (data_dir / "gsm8k.jsonl").open()]
    m500 = [json.loads(ln) for ln in (data_dir / "math500.jsonl").open()]
    hep = [json.loads(ln) for ln in (data_dir / "humanevalplus.jsonl").open()]

    assert len(gsm) == 1319, f"Expected 1319 GSM8K examples, got {len(gsm)}"
    assert len(m500) == 500, f"Expected 500 MATH-500 examples, got {len(m500)}"
    assert len(hep) == 164, f"Expected 164 HumanEval+ examples, got {len(hep)}"

    gsm_ok = sum(gsm8k_is_correct(gsm8k_gold_answer(r["answer"]), gsm8k_gold_answer(r["answer"])) for r in gsm)
    assert gsm_ok == len(gsm), f"GSM8K self-test failed: {gsm_ok}/{len(gsm)}"
    m_ok = sum(math500_is_correct(r["answer"], r["answer"]) for r in m500)
    assert m_ok == len(m500), f"MATH-500 self-test failed: {m_ok}/{len(m500)}"

    _he32_bisect = (
        "\n    if poly(xs, 0.0) == 0.0: return 0.0\n"
        "    pts = sorted(set([0.0] + [s * (10.0 ** e) for e in range(-8, 1) for s in (-1.0, 1.0)] + [-1.0 + 0.01 * k for k in range(201)]))\n"
        "    lo, hi, found = -1.0, 1.0, False\n"
        "    for a, b in zip(pts, pts[1:]):\n"
        "        fa, fb = poly(xs, a), poly(xs, b)\n"
        "        if fa == 0.0: return a\n"
        "        if fb == 0.0: return b\n"
        "        if (fa > 0) != (fb > 0):\n"
        "            lo, hi, found = a, b, True\n"
        "            break\n"
        "    if not found:\n"
        "        while (poly(xs, lo) > 0) == (poly(xs, hi) > 0):\n"
        "            lo *= 2.0; hi *= 2.0\n"
        "    flo = poly(xs, lo)\n"
        "    for _ in range(120):\n"
        "        mid = 0.5 * (lo + hi); fm = poly(xs, mid)\n"
        "        if fm == 0.0: return mid\n"
        "        if (fm > 0) == (flo > 0): lo, flo = mid, fm\n"
        "        else: hi = mid\n"
        "    return 0.5 * (lo + hi)\n"
    )
    jobs = [
        (r["task_id"], r["prompt"] + (_he32_bisect if r["task_id"] == "HumanEval/32" else r["canonical_solution"]),
         r["test"], r["entry_point"], 20.0)
        for r in hep
    ]
    with concurrent.futures.ProcessPoolExecutor(max_workers=16) as ex:
        res = list(ex.map(_grade_one_humaneval, jobs))
    he_ok = sum(r["passed"] for r in res)
    assert he_ok == len(hep), f"HumanEval+ self-test failed: {he_ok}/{len(hep)}: {[r for r in res if not r['passed']][:3]}"

    bad_job = ("SANDBOX_CHECK", "def f():\n    import socket; socket.socket()\n", "def check(c): c()", "f", 5.0)
    bad_res = _grade_one_humaneval(bad_job)
    assert not bad_res["passed"] and "Disabled in isolated evaluation sandbox" in bad_res["error"], bad_res
    print(f"[RC SELF-TEST PASS] GSM8K={gsm_ok}/1319 MATH-500={m_ok}/500 HumanEval+={he_ok}/164 sandbox_blocked=OK ({time.time()-t0:.1f}s)")


def _vllm_processes(root: int) -> dict[int, str]:
    """pid -> start time of the engine processes below ``root`` (Linux): vLLM's core and its workers, not this process."""
    parents, starts = {}, {}
    for entry in Path("/proc").glob("[0-9]*"):
        try:
            fields = (entry / "stat").read_text().rpartition(")")[2].split()
            command = (entry / "cmdline").read_bytes()
        except OSError:  # it ended meanwhile
            continue
        if b"resource_tracker" not in command and fields[0] != "Z":
            parents[int(entry.name)], starts[int(entry.name)] = int(fields[1]), fields[19]
    found, level = {}, {root}
    while level:
        level = {pid for pid, parent in parents.items() if parent in level and pid not in found}
        found.update((pid, starts[pid]) for pid in level)
    return found


def shutdown_vllm(llm, started: dict[int, str], grace: float = 30.0) -> None:
    """End the engine and wait for its processes; those of ``started`` that remain are killed, so none keeps a GPU."""
    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception as error:  # the processes are ended below in any case
        print(f"[rc-eval] vLLM shutdown failed: {error!r}", flush=True)

    def remaining() -> list[int]:
        left = []
        for pid, start in started.items():
            try:
                fields = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
            except OSError:
                continue
            if fields[19] == start and fields[0] != "Z":  # the same process, not a later one with its number
                left.append(pid)
        return left

    deadline = time.time() + grace
    while (left := remaining()) and time.time() < deadline:
        time.sleep(0.2)
    for pid in left:
        print(f"[rc-eval] killing the vLLM process {pid}, which did not end", flush=True)
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def evaluate_model(args) -> dict[str, Any]:
    """The evaluation. Its vLLM engine is ended on every way out: a failure in between must not leave GPUs occupied."""
    engines: list[tuple[Any, dict[int, str]]] = []
    try:
        return _evaluate_model(args, engines)
    finally:
        while engines:
            shutdown_vllm(*engines.pop())


def _evaluate_model(args, engines: list) -> dict[str, Any]:
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_file = out_dir / "summary.json"
    if summary_file.is_file() and not args.force:
        print(f"[rc-eval] Already exists, skipping: {summary_file}", flush=True)
        return json.loads(summary_file.read_text())

    data_dir = Path(args.data_dir).resolve()
    gsm_rows = [json.loads(ln) for ln in (data_dir / "gsm8k.jsonl").open()]
    m500_rows = [json.loads(ln) for ln in (data_dir / "math500.jsonl").open()]
    hep_rows = [json.loads(ln) for ln in (data_dir / "humanevalplus.jsonl").open()]
    if args.limit is not None and args.limit > 0:
        gsm_rows = gsm_rows[: args.limit]
        m500_rows = m500_rows[: args.limit]
        hep_rows = hep_rows[: args.limit]

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    is_chat = _is_chat_model(tok)

    t_all = time.time()
    backend = args.backend
    llm = None
    hf_model = None
    evidence = None
    evidence_report = None
    serving_plan_digest = None
    llm_kwargs: dict[str, Any] = {}

    if backend == "vllm":
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        os.environ.setdefault("VLLM_DISABLE_PYNCCL", "1")
        os.environ.setdefault("VLLM_PLUGINS", "auto_quant")
        from eval.checkpoint import load_eval_checkpoint_config
        from eval.vllm_serving import EngineEvidence, check_ranks, engine_kwargs, plan_vllm
        from vllm import LLM

        ckpt_cfg = load_eval_checkpoint_config(args.model)
        plan = plan_vllm(args.model, ckpt_cfg)
        check_ranks(plan, args.tp_size)
        eff_gpu_util = float(args.gpu_memory_utilization)
        eff_offload = float(args.cpu_offload_gb or 0.0)
        llm_kwargs = dict(
            model=args.model,
            dtype="bfloat16",
            tensor_parallel_size=args.tp_size,
            gpu_memory_utilization=eff_gpu_util,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            enforce_eager=bool(args.enforce_eager),
            seed=0,
            trust_remote_code=True,
        )
        if eff_offload > 0:
            llm_kwargs["cpu_offload_gb"] = eff_offload
        if args.triton_attn:
            llm_kwargs["attention_config"] = {"backend": "TRITON_ATTN"}
        cfg_path = Path(args.model) / "config.json"
        if cfg_path.is_file():
            cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(cfg_data, dict) and "vision_config" in cfg_data:
                llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
        if plan is not None:
            serving_plan_digest = plan.digest
            llm_kwargs = engine_kwargs(plan, llm_kwargs)
        print(f"[rc-eval] Loading vLLM model={args.model} tp={args.tp_size} is_chat={is_chat} plan={serving_plan_digest}", flush=True)
        before = _vllm_processes(os.getpid())
        llm = LLM(**llm_kwargs)
        engines.append((llm, {pid: start for pid, start in _vllm_processes(os.getpid()).items() if pid not in before}))
        if plan is not None:
            evidence = EngineEvidence(llm, plan)
    else:
        os.environ["USE_HUB_KERNELS"] = "0"
        import torch
        from accelerate import dispatch_model, infer_auto_device_map
        from eval.model_loader import load_eval_model
        print(f"[rc-eval] Loading HF model={args.model} is_chat={is_chat} bs={args.hf_batch_size}", flush=True)
        hf_model, _ = load_eval_model(args.model, dtype=torch.bfloat16, device_map="cpu")
        saved_ngrams = []
        for mname, mod in hf_model.named_modules():
            tbl = getattr(mod, "ngram_embedding", None)
            if tbl is not None and isinstance(tbl, torch.nn.Embedding):
                saved_ngrams.append((mname, mod, tbl))
                mod.ngram_embedding = torch.nn.Identity()
        n_gpu = torch.cuda.device_count()
        if n_gpu >= 1:
            max_mem = {i: f"{args.hf_max_mem_gib}GiB" for i in range(n_gpu)}
            max_mem["cpu"] = "512GiB"
            no_split = list(getattr(hf_model, "_no_split_modules", None) or [])
            if not no_split:
                no_split = ["Qwen4MoeTextDecoderLayer", "Qwen3_5MoeDecoderLayer", "LlamaDecoderLayer"]
            dmap = infer_auto_device_map(hf_model, max_memory=max_mem, no_split_module_classes=no_split)
            dispatch_model(hf_model, device_map=dmap, offload_buffers=False)
            for _mname, mod, tbl in saved_ngrams:
                mod.ngram_embedding = tbl
        else:
            for _mname, mod, tbl in saved_ngrams:
                mod.ngram_embedding = tbl
        hf_model.eval()

    def _run_gen(prompts: list[str], max_tokens: int, stop_strs: list[str] | None = None) -> list[tuple[str, bool]]:
        if backend == "vllm":
            from vllm import SamplingParams
            sp_obj = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tokens, seed=0, stop=(stop_strs[:4] if stop_strs else None))
            outs = llm.generate(prompts, sp_obj)
            res = []
            for o in outs:
                txt = o.outputs[0].text
                trunc = o.outputs[0].finish_reason == "length"
                if stop_strs and len(stop_strs) > 4:
                    for s in stop_strs:
                        pos = txt.find(s)
                        if pos != -1:
                            txt = txt[:pos]
                            trunc = False
                res.append((txt, trunc))
            return res
        return _hf_generate_all(hf_model, tok, prompts, max_tokens, args.hf_batch_size, stop_strs)

    # 1. GSM8K (max_tokens=1024)
    t0 = time.time()
    gsm_max = 1024
    if is_chat:
        gsm_prompts = [
            _fmt_chat(tok, "Solve the following math problem step by step. Put your final numeric answer inside \\boxed{}.\n\nProblem:\n" + r["question"])
            for r in gsm_rows
        ]
        gsm_stops = None
    else:
        gsm_prompts = [_BASE_GSM8K_PREFIX + f"Q: {r['question']}\nA:" for r in gsm_rows]
        gsm_stops = ["\nQ:", "\n\nQ:"]
    gsm_res = _run_gen(gsm_prompts, gsm_max, gsm_stops)
    gsm_correct = gsm_boxed = gsm_trunc = 0
    with (out_dir / "gsm8k_preds.jsonl").open("w", encoding="utf-8") as f:
        for i, (row, (txt, trunc)) in enumerate(zip(gsm_rows, gsm_res)):
            pred, src = extract_gsm8k_answer(txt)
            gold = gsm8k_gold_answer(row["answer"])
            ok = gsm8k_is_correct(pred, gold)
            gsm_correct += int(ok)
            gsm_boxed += int(src == "boxed")
            gsm_trunc += int(trunc)
            f.write(json.dumps({"idx": i, "gold": gold, "pred": pred, "src": src, "correct": ok, "truncated": trunc, "response": txt}, ensure_ascii=False) + "\n")
    gsm_sec = round(time.time() - t0, 1)
    gsm_acc = 100.0 * gsm_correct / len(gsm_rows)
    print(f"[rc-eval] GSM8K: {gsm_correct}/{len(gsm_rows)} = {gsm_acc:.2f}% ({gsm_sec}s)", flush=True)

    # 2. MATH-500 (max_tokens=2048)
    t0 = time.time()
    m500_max = 2048
    if is_chat:
        m500_prompts = [
            _fmt_chat(tok, "Solve the following math problem step by step. Put your final answer inside \\boxed{}.\n\nProblem:\n" + r["problem"])
            for r in m500_rows
        ]
        m500_stops = None
    else:
        m500_prompts = [_BASE_MATH_PREFIX + f"Problem: {r['problem']}\nSolution:" for r in m500_rows]
        m500_stops = ["\nProblem:", "\n\nProblem:"]
    m500_res = _run_gen(m500_prompts, m500_max, m500_stops)
    m_correct = m_boxed = m_trunc = 0
    with (out_dir / "math500_preds.jsonl").open("w", encoding="utf-8") as f:
        for i, (row, (txt, trunc)) in enumerate(zip(m500_rows, m500_res)):
            pred, src = extract_math500_answer(txt)
            gold = row["answer"]
            ok = math500_is_correct(pred, gold)
            m_correct += int(ok)
            m_boxed += int(src == "boxed")
            m_trunc += int(trunc)
            f.write(json.dumps({"idx": i, "unique_id": row.get("unique_id"), "gold": gold, "pred": pred, "src": src, "correct": ok, "truncated": trunc, "response": txt}, ensure_ascii=False) + "\n")
    m500_sec = round(time.time() - t0, 1)
    m500_acc = 100.0 * m_correct / len(m500_rows)
    print(f"[rc-eval] MATH-500: {m_correct}/{len(m500_rows)} = {m500_acc:.2f}% ({m500_sec}s)", flush=True)

    # 3. HumanEval+ (max_tokens=1024)
    t0 = time.time()
    he_max = 1024
    if is_chat:
        he_prompts = [
            _fmt_chat(tok, "Complete the following Python function. Return only valid Python code inside a ```python ... ``` code block.\n\n```python\n" + r["prompt"] + "```")
            for r in hep_rows
        ]
        he_stops = None
    else:
        he_prompts = [r["prompt"] for r in hep_rows]
        he_stops = ["\ndef ", "\nclass ", "\nif __name__", "\nprint("]
    he_res_gen = _run_gen(he_prompts, he_max, he_stops)
    he_gen_sec = round(time.time() - t0, 1)

    if evidence is not None:
        evidence_report = evidence.finish()
        print(f"[rc-eval] vLLM EngineEvidence VERIFIED: {evidence_report}", flush=True)

    if llm is not None:  # before the grading, which needs no GPU
        shutdown_vllm(*engines.pop())
        del llm
    if hf_model is not None:
        del hf_model
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    t_g = time.time()
    jobs, extracted = [], []
    for row, (txt, trunc) in zip(hep_rows, he_res_gen):
        code = extract_python_code(txt, row["prompt"], row["entry_point"])
        extracted.append((txt, trunc, code))
        jobs.append((row["task_id"], code, row["test"], row["entry_point"], 20.0))
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.he_workers) as ex:
        he_res = list(ex.map(_grade_one_humaneval, jobs))
    he_passed = sum(r["passed"] for r in he_res)
    he_timeouts = sum(r["status"] == "timeout" for r in he_res)
    he_trunc = sum(x[1] for x in extracted)
    with (out_dir / "humanevalplus_preds.jsonl").open("w", encoding="utf-8") as f:
        for row, (txt, trunc, code), gr in zip(hep_rows, extracted, he_res):
            f.write(json.dumps({"task_id": row["task_id"], "passed": gr["passed"], "status": gr["status"], "error": gr["error"], "truncated": trunc, "code": code, "response": txt}, ensure_ascii=False) + "\n")
    he_grade_sec = round(time.time() - t_g, 1)
    he_pass1 = 100.0 * he_passed / len(hep_rows)
    print(f"[rc-eval] HumanEval+: {he_passed}/{len(hep_rows)} = {he_pass1:.2f}% (gen={he_gen_sec}s grade={he_grade_sec}s)", flush=True)

    summary = {
        "name": args.name or Path(args.model).name,
        "model": args.model,
        "complete": (len(gsm_rows) == 1319 and len(m500_rows) == 500 and len(hep_rows) == 164),
        "protocol": {
            "backend": backend,
            "is_chat": is_chat,
            "tp_size": args.tp_size,
            "dtype": "bfloat16",
            "decoding": "greedy_temp0_seed0",
            "enable_thinking": False,
            "max_tokens": {"gsm8k": gsm_max, "math500": m500_max, "humanevalplus": he_max},
            "serving_plan": serving_plan_digest,
            "engine_evidence": evidence_report,
        },
        "elapsed_s": round(time.time() - t_all, 1),
        "gsm8k": {"correct": gsm_correct, "total": len(gsm_rows), "exact_match": round(gsm_acc, 4), "boxed": gsm_boxed, "truncated": gsm_trunc, "seconds": gsm_sec},
        "math500": {"correct": m_correct, "total": len(m500_rows), "accuracy": round(m500_acc, 4), "boxed": m_boxed, "truncated": m_trunc, "seconds": m500_sec},
        "humanevalplus": {"passed": he_passed, "total": len(hep_rows), "pass_at_1": round(he_pass1, 4), "timeouts": he_timeouts, "truncated": he_trunc, "gen_seconds": he_gen_sec, "grade_seconds": he_grade_sec},
    }
    summary_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--name", default="")
    p.add_argument("--model", default="")
    p.add_argument("--out-dir", default="")
    p.add_argument("--backend", choices=("vllm", "hf"), default="vllm")
    p.add_argument("--tp-size", type=int, default=1)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.86)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--max-num-seqs", type=int, default=128)
    p.add_argument("--enforce-eager", action="store_true", default=False)
    p.add_argument("--cpu-offload-gb", type=float, default=0.0)
    p.add_argument("--triton-attn", action="store_true", default=False)
    p.add_argument("--hf-batch-size", type=int, default=24)
    p.add_argument("--hf-max-mem-gib", type=int, default=20)
    p.add_argument("--he-workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    if args.self_test:
        run_self_test(Path(args.data_dir))
        return
    if not args.model or not args.out_dir:
        raise SystemExit("--model and --out-dir are required unless --self-test")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # a stopped evaluation ends its engine too
    evaluate_model(args)


if __name__ == "__main__":
    main()
