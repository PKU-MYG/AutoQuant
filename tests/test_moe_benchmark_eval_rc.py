"""The RC evaluation of the MoE benchmark: answers of broken models, and an engine that is ended on every way out."""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

pytest.importorskip("sympy")
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "experiments" / "moe_benchmark"
sys.path.insert(0, str(SCRIPTS))
import eval_rc  # noqa: E402

LINUX = pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="reads /proc")


@pytest.mark.parametrize("text", ["####", "#### ", "so ####\n\n \t\n", "#### 5 ####\n"])
def test_a_marker_without_an_answer_is_a_wrong_answer(text):
    assert eval_rc.extract_gsm8k_answer(text) == ("", "hash")
    assert not eval_rc.gsm8k_is_correct("", "18")


def test_answers_after_the_marker_are_read_as_before():
    assert eval_rc.extract_gsm8k_answer("#### 1,234 apples\n#") == ("1,234", "hash")
    assert eval_rc.extract_gsm8k_answer("#### none \nmore") == ("none", "hash")


@pytest.mark.parametrize("text", ["\\boxed{Infinity}", "\\boxed{-inf}", "\\boxed{NaN}", "\\boxed{1/0}", "\\boxed{}"])
def test_no_number_is_a_wrong_answer(text):
    assert not eval_rc.gsm8k_is_correct(eval_rc.extract_gsm8k_answer(text)[0], "18")


def test_no_text_stops_the_scoring():
    parts = ["####", "\n", " ", "\\boxed{", "}", "{", "Infinity", "NaN", "1/0", "1,000", "/", "9", "\\frac", "\\sqrt", "$", "-", "(", ",", "="]
    draw = random.Random(0)
    for _ in range(3000):
        text = "".join(draw.choices(parts, k=draw.randint(0, 9)))
        eval_rc.gsm8k_is_correct(eval_rc.extract_gsm8k_answer(text)[0], "18")
        eval_rc.math500_is_correct(eval_rc.extract_math500_answer(text)[0], "\\frac{1}{2}")


class _Engine:
    """Stands for ``vllm.LLM``: a core process with a worker below it. ``deaf``: neither ends when asked to."""

    def __init__(self, deaf: bool) -> None:
        ignore = "import signal; signal.signal(signal.SIGTERM, signal.SIG_IGN); " if deaf else ""
        worker = f"{ignore}import time; time.sleep(120)"
        core = f"{ignore}import subprocess, sys, time; print(subprocess.Popen([sys.executable, '-c', {worker!r}]).pid, flush=True); time.sleep(120)"
        self.core = subprocess.Popen([sys.executable, "-c", core], stdout=subprocess.PIPE, text=True)
        self.pids = [self.core.pid, int(self.core.stdout.readline())]
        self.llm_engine = types.SimpleNamespace(engine_core=self)
        self.shutdowns = 0

    def shutdown(self) -> None:
        self.shutdowns += 1
        for pid in self.pids:
            os.kill(pid, 15)


def _alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z"
    except OSError:
        return False


@LINUX
@pytest.mark.parametrize("deaf", [False, True])
def test_a_failure_leaves_no_engine_process(monkeypatch, deaf):
    made = []

    def fails(args, engines):
        before = eval_rc._vllm_processes(os.getpid())
        made.append(_Engine(deaf))
        started = {p: s for p, s in eval_rc._vllm_processes(os.getpid()).items() if p not in before}
        assert set(started) == set(made[0].pids)
        engines.append((made[0], started))
        raise IndexError("list index out of range")

    bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    real = eval_rc.shutdown_vllm
    monkeypatch.setattr(eval_rc, "shutdown_vllm", lambda llm, started: real(llm, started, grace=1.0))
    monkeypatch.setattr(eval_rc, "_evaluate_model", fails)
    try:
        with pytest.raises(IndexError):
            eval_rc.evaluate_model(argparse.Namespace())
        end = time.time() + 5
        while any(map(_alive, made[0].pids)) and time.time() < end:
            time.sleep(0.05)
        assert made[0].shutdowns == 1 and not any(map(_alive, made[0].pids))
        assert bystander.poll() is None  # only processes of the engine are ended
    finally:
        bystander.kill()


def test_a_finished_run_is_not_repeated(tmp_path):
    (tmp_path / "summary.json").write_text(json.dumps({"done": 1}))
    assert eval_rc.evaluate_model(argparse.Namespace(out_dir=str(tmp_path), force=False)) == {"done": 1}
