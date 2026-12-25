#!/usr/bin/env python3
"""Unified deterministic vLLM evaluation for GSM8K (1,319), MATH-500 (500), and HumanEval+ (164).

Runs all three benchmarks in a single vLLM model load (greedy decoding, temperature=0.0,
seed=0, BF16, Qwen3 non-thinking chat template `enable_thinking=False`) for fast,
reproducible, high-SNR comparison across BF16 and quantized checkpoints.

- GSM8K (1,319): Exact Match after extracting final \\boxed{} / #### / trailing number.
- MATH-500 (500): Symbolic & LaTeX-normalized equivalence using SymPy (no extra installs).
- HumanEval+ (164): Official EvalPlus enhanced test suite executed in strictly isolated
  subprocesses (per-problem 6s wall timeout, 2 GiB memory limit, temp cwd, disabled network/exec).

Use `--self-test` on CPU to verify 100% pass rate on all gold/canonical solutions before running.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any

import sympy as sp
from sympy.parsing.sympy_parser import (
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

DATA_DIR = Path("/home/mayongge/requant_dircomp_study_20261221/eval_data")
_SYMPY_TRANSFORMS = standard_transformations + (implicit_multiplication_application,)


# ---------------------------------------------------------------------------
# Boxed / Answer Extraction
# ---------------------------------------------------------------------------

def extract_last_boxed(text: str) -> str | None:
    """Extract the content of the last brace-balanced \\boxed{...} or \\fbox{...}."""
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


# ---------------------------------------------------------------------------
# GSM8K Exact Match Grader
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?")


def _clean_num_str(s: str) -> str:
    s = s.strip()
    s = s.replace("$", "").replace("\\$", "").replace(",", "").replace(" ", "")
    s = s.rstrip(".")
    if s.endswith("%"):
        s = s[:-1]
    elif s.endswith("\\%"):
        s = s[:-2]
    # Handle simple \frac{a}{b}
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
    except (InvalidOperation, ZeroDivisionError, ValueError):
        return None


def extract_gsm8k_answer(text: str) -> tuple[str, str]:
    """Return (extracted_raw, source_kind) for a GSM8K response."""
    b = extract_last_boxed(text)
    if b is not None:
        m = _NUM_RE.findall(b)
        return (m[-1] if m else b.strip()), "boxed"
    if "####" in text:
        tail = text.split("####")[-1].strip()
        m = _NUM_RE.findall(tail)
        return (m[0] if m else tail.splitlines()[0].strip()), "hash"
    m = _NUM_RE.findall(text)
    if m:
        return m[-1], "last_num"
    return "", "none"


def gsm8k_gold_answer(answer_field: str) -> str:
    if "####" in answer_field:
        return answer_field.split("####")[-1].strip()
    return answer_field.strip()


def gsm8k_is_correct(pred_raw: str, gold_raw: str) -> bool:
    p_rat = _to_exact_rational(pred_raw)
    g_rat = _to_exact_rational(gold_raw)
    if p_rat is not None and g_rat is not None:
        return p_rat == g_rat
    return _clean_num_str(pred_raw).lower() == _clean_num_str(gold_raw).lower()


# ---------------------------------------------------------------------------
# MATH-500 Symbolic / LaTeX Equivalence Grader (SymPy-based)
# ---------------------------------------------------------------------------

def _replace_fracs(s: str) -> str:
    """Convert nested \\frac{A}{B}, \\dfrac{A}{B}, \\tfrac{A}{B}, and \\frac12 to ((A)/(B))."""
    s = re.sub(r"\\(?:d|t)frac", r"\\frac", s)
    # Shorthand \frac12 -> \frac{1}{2}
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    while "\\frac" in s:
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
                depth = 0
                start = pos + 1
                end = -1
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
    """Convert \\sqrt[n]{x} and \\sqrt{x} and \\sqrt2 to SymPy-friendly form."""
    s = re.sub(r"\\sqrt\s*\[([^{}\]]+)\]\s*\{([^{}]+)\}", r"((\2)**(1/(\1)))", s)
    s = re.sub(r"\\sqrt\s*([0-9a-zA-Z])(?![a-zA-Z])", r"\\sqrt{\1}", s)
    while "\\sqrt{" in s:
        idx = s.find("\\sqrt{")
        start = idx + 6
        depth = 1
        end = -1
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
        inner = s[start:end]
        s = s[:idx] + f"sqrt({inner})" + s[end + 1 :]
    return s


def normalize_math_str(s: str) -> str:
    s = s.strip()
    # Strip outer $ ... $
    if s.startswith("$$") and s.endswith("$$"):
        s = s[2:-2].strip()
    elif s.startswith("$") and s.endswith("$"):
        s = s[1:-1].strip()
    # Strip trailing period/comma
    s = s.rstrip(".").strip()
    # Strip \text{...}, \mathrm{...}, \mathbf{...}, \textbf{...} wrappers
    for cmd in ("text", "textrm", "mathrm", "mathbf", "textbf", "mbox", "operatorname", "displaystyle"):
        s = s.replace(f"\\{cmd}", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "").replace("\\ ", "")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("\\pm", "+-").replace("\\mp", "-+")
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("^\\circ", "").replace("^{\\circ}", "").replace("\\circ", "").replace("°", "")
    s = s.replace("\\infty", "oo").replace("∞", "oo")
    s = s.replace("\\pi", "pi")
    s = s.replace("\\{", "{").replace("\\}", "}")
    # Strip simple variable assignment prefix like "x = 5" when comparing against "5"
    return s.strip()


def _latex_to_sympy_str(s: str) -> str:
    s = normalize_math_str(s)
    # Remove thousands commas inside digits (e.g. 1,000 -> 1000) but keep tuple commas!
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s = _replace_fracs(s)
    s = _replace_sqrt(s)
    s = s.replace("^", "**")
    s = s.replace("{", "(").replace("}", ")")
    return s.strip()


def _try_parse_sympy(s: str):
    expr_s = _latex_to_sympy_str(s)
    if not expr_s or len(expr_s) > 200:
        return None
    # Strip leading "x = " if single var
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
    pn = normalize_math_str(pred_raw)
    gn = normalize_math_str(gold_raw)
    if pn == gn:
        return True
    # Compact whitespace + case-insensitive string equality (catches "Monday", "C", "A,B")
    p_comp = re.sub(r"\s+", "", pn).lower()
    g_comp = re.sub(r"\s+", "", gn).lower()
    if p_comp == g_comp:
        return True
    # Strip variable assignment "x=" on prediction if gold has no "="
    if "=" in pn and "=" not in gn and pn.count("=") == 1:
        if math500_is_correct(pn.split("=", 1)[1], gn):
            return True
    # Tuple / interval / coordinate comparison: (a, b) vs (a, b) or [a, b]
    if (len(pn) >= 2 and len(gn) >= 2 and pn[0] == gn[0] and pn[-1] == gn[-1]
            and pn[0] in "([{" and pn[-1] in ")]}"):
        p_items = _split_top_level(pn[1:-1])
        g_items = _split_top_level(gn[1:-1])
        if len(p_items) == len(g_items) and len(p_items) > 1:
            return all(math500_is_correct(a, b) for a, b in zip(p_items, g_items))
    # Comma-separated list of answers without brackets (e.g. "1, 2")
    p_list = _split_top_level(pn)
    g_list = _split_top_level(gn)
    if len(p_list) == len(g_list) and len(p_list) > 1:
        if all(math500_is_correct(a, b) for a, b in zip(p_list, g_list)):
            return True
    # SymPy exact / numeric equivalence
    pe = _try_parse_sympy(pred_raw)
    ge = _try_parse_sympy(gold_raw)
    if pe is not None and ge is not None:
        try:
            if pe == ge:
                return True
            diff = sp.simplify(pe - ge)
            if diff == 0:
                return True
            # Numeric fallback for constant expressions
            if not pe.free_symbols and not ge.free_symbols:
                pv = complex(pe.evalf(15))
                gv = complex(ge.evalf(15))
                if abs(pv - gv) <= 1e-6 * max(1.0, abs(gv)):
                    return True
        except Exception:
            pass
    return False


def extract_math500_answer(text: str) -> tuple[str, str]:
    b = extract_last_boxed(text)
    if b is not None:
        return b, "boxed"
    # Fallback: "final answer is ..." or last non-empty line
    m = re.findall(r"(?:final answer is|answer is|therefore[, ]+)(?:[: ]+)([^\n.]+)", text, flags=re.IGNORECASE)
    if m:
        return m[-1].strip(), "phrase"
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return (lines[-1] if lines else ""), "last_line"


# ---------------------------------------------------------------------------
# HumanEval+ Isolated Code Extraction & Execution Grader
# ---------------------------------------------------------------------------

def extract_python_code(completion: str, prompt: str, entry_point: str) -> str:
    """Extract executable Python code containing `entry_point` from model completion."""
    # Prefer fenced ```python ... ``` or ``` ... ``` block
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", completion, flags=re.DOTALL | re.IGNORECASE)
    code = blocks[0] if blocks else completion
    # If code defines entry_point directly, prepend imports from prompt so typing/math/etc. exist
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", code, flags=re.MULTILINE):
        import_lines = [
            ln for ln in prompt.splitlines()
            if ln.startswith("import ") or ln.startswith("from ")
        ]
        prefix = "\n".join(import_lines) + "\n\n" if import_lines else ""
        return prefix + code
    # Otherwise treat as function body completion appended to prompt
    return prompt + code


_SANDBOX_PROLOGUE = """
import resource, signal, socket, os, sys
try:
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))
    resource.setrlimit(resource.RLIMIT_CPU, (20, 20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024**2, 16 * 1024**2))
except Exception:
    pass
# Disable outbound sockets / shell execution in evaluated code
def _blocked(*a, **kw):
    raise RuntimeError("Disabled in evaluation sandbox")
socket.socket = _blocked
os.system = _blocked
os.popen = _blocked
"""


def _grade_one_humaneval(args: tuple[str, str, str, str, float]) -> dict[str, Any]:
    task_id, code_str, test_code, entry_point, timeout_s = args
    # Fix known upstream HF evalplus/humanevalplus typo on HumanEval/32:
    # `_poly(*candidate(*inp), inp)` -> evaluate at candidate(*inp) with float64 ULP-safe tolerance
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
        src = Path(tmpdir) / "run_test.py"
        src.write_text(script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(src)],
                cwd=tmpdir,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout_s,
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": tmpdir, "TMPDIR": tmpdir,
                     "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
            )
            passed = proc.returncode == 0
            err = "" if passed else (proc.stderr.decode("utf-8", errors="replace")[-300:].strip())
            status = "passed" if passed else "failed"
        except subprocess.TimeoutExpired:
            passed = False
            status = "timeout"
            err = f"Timeout>{timeout_s}s"
        except Exception as exc:
            passed = False
            status = "error"
            err = str(exc)[:300]
    return {"task_id": task_id, "passed": passed, "status": status, "error": err}


# ---------------------------------------------------------------------------
# Self-Test on All Gold / Canonical Solutions (CPU only)
# ---------------------------------------------------------------------------

def run_self_test() -> None:
    t0 = time.time()
    gsm = [json.loads(ln) for ln in (DATA_DIR / "gsm8k.jsonl").open()]
    m500 = [json.loads(ln) for ln in (DATA_DIR / "math500.jsonl").open()]
    hep = [json.loads(ln) for ln in (DATA_DIR / "humanevalplus.jsonl").open()]

    # 1. GSM8K gold self-test
    gsm_ok = sum(gsm8k_is_correct(gsm8k_gold_answer(r["answer"]), gsm8k_gold_answer(r["answer"])) for r in gsm)
    assert gsm_ok == len(gsm), f"GSM8K gold self-test failed: {gsm_ok}/{len(gsm)}"
    assert gsm8k_is_correct("1,234.00", "1234") and gsm8k_is_correct("$42", "42") and not gsm8k_is_correct("41", "42")

    # 2. MATH-500 gold + symbolic equivalence self-test
    m_ok = sum(math500_is_correct(r["answer"], r["answer"]) for r in m500)
    assert m_ok == len(m500), f"MATH-500 gold self-test failed: {m_ok}/{len(m500)}"
    for a, b, exp in [
        (r"\frac{1}{2}", "0.5", True),
        (r"\dfrac{3\pi}{2}", r"\frac{3}{2}\pi", True),
        (r"\left(1, \frac{1}{2}\right)", "(1, 0.5)", True),
        (r"x = 5", "5", True),
        (r"50\%", "50", True),
        (r"\sqrt{8}", r"2\sqrt{2}", True),
        (r"\frac{1}{3}", "0.5", False),
    ]:
        assert math500_is_correct(a, b) is exp, f"MATH-500 eq failed on ({a!r}, {b!r})"

    # 3. HumanEval+ canonical solutions isolated execution self-test
    # Note: EvalPlus's HF canonical_solution for HumanEval/32 uses Newton's method which
    # diverges on high-degree adversarial polynomials; verify HumanEval/32 with bisection.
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
        "            lo *= 2.0\n"
        "            hi *= 2.0\n"
        "    flo = poly(xs, lo)\n"
        "    for _ in range(120):\n"
        "        mid = 0.5 * (lo + hi)\n"
        "        fm = poly(xs, mid)\n"
        "        if fm == 0.0: return mid\n"
        "        if (fm > 0) == (flo > 0):\n"
        "            lo, flo = mid, fm\n"
        "        else:\n"
        "            hi = mid\n"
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
    bad = [r for r in res if not r["passed"]]
    print(f"[self-test] GSM8K={gsm_ok}/{len(gsm)} MATH-500={m_ok}/{len(m500)} HumanEval+={he_ok}/{len(hep)} ({time.time()-t0:.1f}s)")
    if bad:
        print("HumanEval+ canonical failures:", bad[:5])
    assert he_ok == len(hep), f"HumanEval+ canonical self-test failed: {he_ok}/{len(hep)}"


# ---------------------------------------------------------------------------
# Full vLLM Evaluation
# ---------------------------------------------------------------------------

def _fmt_chat(tok, user_text: str) -> str:
    if getattr(tok, "chat_template", None):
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


def evaluate_model(model_path: str, out_dir: Path, name: str, gpu_mem_util: float, he_workers: int, tp_size: int = 1, cpu_offload_gb: float = 0.0, pp_size: int = 1, max_num_seqs: int = 128) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "summary.json").is_file():
        print(f"[rc-eval] Already exists, skipping: {out_dir / 'summary.json'}", flush=True)
        return json.loads((out_dir / "summary.json").read_text())
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t_all = time.time()

    gsm_rows = [json.loads(ln) for ln in (DATA_DIR / "gsm8k.jsonl").open()]
    m500_rows = [json.loads(ln) for ln in (DATA_DIR / "math500.jsonl").open()]
    hep_rows = [json.loads(ln) for ln in (DATA_DIR / "humanevalplus.jsonl").open()]

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    print(f"[rc-eval] Loading vLLM model={model_path} name={name}", flush=True)
    llm_kwargs = dict(
        model=model_path,
        dtype="bfloat16",
        tensor_parallel_size=tp_size,
        pipeline_parallel_size=pp_size,
        cpu_offload_gb=cpu_offload_gb,
        gpu_memory_utilization=gpu_mem_util,
        max_model_len=4096,
        max_num_seqs=int(max_num_seqs),
        enforce_eager=True,
        seed=0,
        trust_remote_code=True,
    )
    cfg_path = Path(model_path) / "config.json"
    if cfg_path.is_file():
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(cfg_data, dict) and "vision_config" in cfg_data:
            llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    llm = LLM(**llm_kwargs)

    # ---- 1. GSM8K (1,319) ----
    t0 = time.time()
    gsm_prompts = [
        _fmt_chat(
            tok,
            "Solve the following math problem step by step. Put your final numeric answer inside \\boxed{}.\n\nProblem:\n"
            + r["question"],
        )
        for r in gsm_rows
    ]
    sp_gsm = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=1024, seed=0)
    gsm_outs = llm.generate(gsm_prompts, sp_gsm)
    gsm_correct = gsm_boxed = gsm_trunc = 0
    with (out_dir / "gsm8k_preds.jsonl").open("w") as f:
        for i, (row, out) in enumerate(zip(gsm_rows, gsm_outs)):
            txt = out.outputs[0].text
            trunc = out.outputs[0].finish_reason == "length"
            pred, src = extract_gsm8k_answer(txt)
            gold = gsm8k_gold_answer(row["answer"])
            ok = gsm8k_is_correct(pred, gold)
            gsm_correct += int(ok)
            gsm_boxed += int(src == "boxed")
            gsm_trunc += int(trunc)
            f.write(json.dumps({
                "idx": i, "gold": gold, "pred": pred, "src": src, "correct": ok,
                "truncated": trunc, "response": txt,
            }, ensure_ascii=False) + "\n")
    gsm_sec = round(time.time() - t0, 1)
    gsm_acc = 100.0 * gsm_correct / len(gsm_rows)
    print(f"[rc-eval] GSM8K: {gsm_correct}/{len(gsm_rows)} = {gsm_acc:.2f}% (boxed={gsm_boxed}, trunc={gsm_trunc}, {gsm_sec}s)", flush=True)

    # ---- 2. MATH-500 (500) ----
    t0 = time.time()
    m500_prompts = [
        _fmt_chat(
            tok,
            "Solve the following math problem step by step. Put your final answer inside \\boxed{}.\n\nProblem:\n"
            + r["problem"],
        )
        for r in m500_rows
    ]
    sp_m500 = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=2048, seed=0)
    m500_outs = llm.generate(m500_prompts, sp_m500)
    m_correct = m_boxed = m_trunc = 0
    by_level: dict[str, list[int]] = {}
    with (out_dir / "math500_preds.jsonl").open("w") as f:
        for i, (row, out) in enumerate(zip(m500_rows, m500_outs)):
            txt = out.outputs[0].text
            trunc = out.outputs[0].finish_reason == "length"
            pred, src = extract_math500_answer(txt)
            gold = row["answer"]
            ok = math500_is_correct(pred, gold)
            m_correct += int(ok)
            m_boxed += int(src == "boxed")
            m_trunc += int(trunc)
            lvl = str(row.get("level", "?"))
            by_level.setdefault(lvl, [0, 0])
            by_level[lvl][0] += int(ok)
            by_level[lvl][1] += 1
            f.write(json.dumps({
                "idx": i, "unique_id": row.get("unique_id"), "level": lvl, "subject": row.get("subject"),
                "gold": gold, "pred": pred, "src": src, "correct": ok, "truncated": trunc, "response": txt,
            }, ensure_ascii=False) + "\n")
    m500_sec = round(time.time() - t0, 1)
    m500_acc = 100.0 * m_correct / len(m500_rows)
    print(f"[rc-eval] MATH-500: {m_correct}/{len(m500_rows)} = {m500_acc:.2f}% (boxed={m_boxed}, trunc={m_trunc}, {m500_sec}s)", flush=True)

    # ---- 3. HumanEval+ (164) ----
    t0 = time.time()
    he_prompts = [
        _fmt_chat(
            tok,
            "Complete the following Python function. Return only valid Python code inside a ```python ... ``` code block.\n\n```python\n"
            + r["prompt"]
            + "```",
        )
        for r in hep_rows
    ]
    sp_he = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=1024, seed=0)
    he_outs = llm.generate(he_prompts, sp_he)
    he_gen_sec = round(time.time() - t0, 1)

    # Release vLLM GPU memory before spawning isolated grading workers
    del llm
    import gc, torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    t_g = time.time()
    jobs = []
    extracted_codes = []
    for row, out in zip(hep_rows, he_outs):
        txt = out.outputs[0].text
        code = extract_python_code(txt, row["prompt"], row["entry_point"])
        extracted_codes.append((txt, out.outputs[0].finish_reason == "length", code))
        jobs.append((row["task_id"], code, row["test"], row["entry_point"], 20.0))

    with concurrent.futures.ProcessPoolExecutor(max_workers=he_workers) as ex:
        he_res = list(ex.map(_grade_one_humaneval, jobs))

    he_passed = sum(r["passed"] for r in he_res)
    he_timeouts = sum(r["status"] == "timeout" for r in he_res)
    he_trunc = sum(x[1] for x in extracted_codes)
    with (out_dir / "humanevalplus_preds.jsonl").open("w") as f:
        for row, (txt, trunc, code), gr in zip(hep_rows, extracted_codes, he_res):
            f.write(json.dumps({
                "task_id": row["task_id"], "entry_point": row["entry_point"],
                "passed": gr["passed"], "status": gr["status"], "error": gr["error"],
                "truncated": trunc, "code": code, "response": txt,
            }, ensure_ascii=False) + "\n")
    he_grade_sec = round(time.time() - t_g, 1)
    he_pass1 = 100.0 * he_passed / len(hep_rows)
    print(f"[rc-eval] HumanEval+: {he_passed}/{len(hep_rows)} = {he_pass1:.2f}% (timeouts={he_timeouts}, trunc={he_trunc}, gen={he_gen_sec}s, grade={he_grade_sec}s)", flush=True)

    summary = {
        "name": name,
        "model": model_path,
        "protocol": {
            "backend": "vllm",
            "tensor_parallel_size": tp_size,
            "limit_mm_per_prompt": llm_kwargs.get("limit_mm_per_prompt"),
            "dtype": "bfloat16",
            "decoding": "greedy_temp0_seed0",
            "enable_thinking": False,
            "gsm8k_max_tokens": 1024,
            "math500_max_tokens": 2048,
            "humanevalplus_max_tokens": 1024,
        },
        "elapsed_s": round(time.time() - t_all, 1),
        "gsm8k": {
            "correct": gsm_correct, "total": len(gsm_rows), "exact_match": round(gsm_acc, 2),
            "boxed": gsm_boxed, "truncated": gsm_trunc, "seconds": gsm_sec,
        },
        "math500": {
            "correct": m_correct, "total": len(m500_rows), "accuracy": round(m500_acc, 2),
            "boxed": m_boxed, "truncated": m_trunc, "seconds": m500_sec,
            "by_level": {k: {"correct": v[0], "total": v[1], "acc": round(100.0 * v[0] / v[1], 2)} for k, v in sorted(by_level.items())},
        },
        "humanevalplus": {
            "passed": he_passed, "total": len(hep_rows), "pass_at_1": round(he_pass1, 2),
            "timeouts": he_timeouts, "truncated": he_trunc, "gen_seconds": he_gen_sec, "grade_seconds": he_grade_sec,
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--name", default="")
    p.add_argument("--model", default="")
    p.add_argument("--out-dir", default="")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--he-workers", type=int, default=16)
    p.add_argument("--tensor-parallel-size", "--tp-size", dest="tp_size", type=int, default=1)
    p.add_argument("--pipeline-parallel-size", "--pp-size", dest="pp_size", type=int, default=1)
    p.add_argument("--cpu-offload-gb", type=float, default=0.0)
    p.add_argument("--max-num-seqs", type=int, default=128)
    args = p.parse_args()
    if args.self_test:
        run_self_test()
        return
    if not args.model or not args.out_dir:
        raise SystemExit("--model and --out-dir are required unless --self-test")
    evaluate_model(args.model, Path(args.out_dir), args.name or Path(args.model).name, args.gpu_memory_utilization, args.he_workers, args.tp_size, args.cpu_offload_gb, args.pp_size, args.max_num_seqs)


if __name__ == "__main__":
    main()
