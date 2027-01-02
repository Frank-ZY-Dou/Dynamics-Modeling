"""Run a new search with a user-supplied, isolated equation writer or replay stored replies."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

import guided
import lock
from channels import HERE
from guidance import SEED, request
from inner import cache, summarize
from prompts import question

# isort: split
from force_data import PUSH
from splits import FOLDS, suite_of

Writer = Callable[[str, str], str]


def external(program: Path, prompt: str) -> str:
    """A trusted local adapter reads UTF-8 stdin and writes one JSON object to stdout."""
    with tempfile.TemporaryDirectory() as folder:
        result = subprocess.run(
            [str(program.resolve(strict=True))],
            input=prompt,
            stdout=subprocess.PIPE,
            check=True,
            timeout=240,
            cwd=folder,
            encoding="utf-8",
            env={"PATH": os.environ["PATH"], "HOME": folder},
        )
    return result.stdout


def transcript() -> dict[tuple[str, str], str]:
    """Reconstruct the 65 calls in this study. No archived proposal required repair."""
    calls = {}
    for name in ("programs", "guided"):
        specs = json.loads((HERE / (name + ".json")).read_text())
        for fold, spec in specs.items():
            suite = "push" if suite_of(fold) == PUSH else "load"
            histories = {"guided": spec["history"][1:]} if name == "guided" else spec["history"]
            for branch, history in histories.items():
                for row in history:
                    # First revisions on the blind branch share a prompt but have independent replies.
                    job = f"{fold}_{branch}{row['round']}" if row["round"] else suite + "_initial"
                    key = job, row["prompt_sha256"]
                    value = json.dumps(row["program"], sort_keys=True)
                    if row["failures"] or calls.setdefault(key, value) != value:
                        raise ValueError("Prompt history is inconsistent")
    return calls


def trajectory(work: Path, fold: str, branch: str, submit: Writer, initial: dict) -> None:
    suite = "push" if suite_of(fold) == PUSH else "load"
    follow_up = branch == "guided"
    base = work / "informed" if follow_up else work
    data = cache(base / "channels", fold)
    dest = base / "rounds" / fold
    if not follow_up:
        dest /= branch
    dest.mkdir(parents=True, exist_ok=False)
    context = []
    for index in range(4):
        prompt = request(suite, context) if follow_up and index else question(suite, context)
        if follow_up and not index:
            prompt = ""
        key = hashlib.sha256(prompt.encode()).hexdigest()
        failures = []
        for _ in range(2):
            if follow_up and not index:
                raw = json.dumps({"hypothesis": SEED[suite], "code": "out = W"})
            elif not index and suite in initial:
                raw = initial[suite]
            else:
                raw = submit(f"{fold}_{branch}{index}" if index else suite + "_initial", prompt)
                if not index:
                    initial[suite] = raw
            try:
                program = json.loads(raw)
                if not isinstance(program, dict) or set(program) != {"hypothesis", "code"}:
                    raise ValueError("Expected hypothesis and code")
                if not all(isinstance(v, str) and v for v in program.values()):
                    raise ValueError("Missing hypothesis or code")
                score, report = summarize(program["code"], data)
                break
            except (ArithmeticError, TypeError, ValueError, IndexError, SyntaxError) as exc:
                if not index:
                    raise
                message = type(exc).__name__ + ": " + str(exc)[:190]
                failures.append({"error": message, "raw": raw})
                prompt += (
                    "\nYour previous submission failed syntax or runtime checks. Correct only that defect. "
                    "No new estimator.\n" + raw + "\nError: " + message + "\n"
                )
        else:
            program = dict(code="", hypothesis="Invalid submission")
            score, report = None, {}
        entry = dict(round=index, program=program, score=score, feedback=report, failures=failures, prompt_sha256=key)
        with (dest / f"{index}.json").open("x") as f:
            json.dump(entry, f, allow_nan=False, sort_keys=True, indent=2)
            f.write("\n")
        context.append(program if branch == "blind" else dict(program, training=report))


def run(work: Path, writer: Path | None) -> None:
    archived = transcript() if writer is None else {}

    def submit(job: str, prompt: str) -> str:
        if writer is not None:
            return external(writer, prompt)
        return archived[job, hashlib.sha256(prompt.encode()).hexdigest()]

    initial = {}
    for branch in (*lock.BRANCHES, "guided"):
        for fold in FOLDS:
            trajectory(work, fold, branch, submit, initial)
    lock.collect(work, work / "programs.json")
    guided.freeze(work / "informed", work / "guided.json")
    if writer is None:
        for name in ("programs.json", "guided.json"):
            if (work / name).read_bytes() != (HERE / name).read_bytes():
                raise ValueError("Changed " + name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="Directory containing channels/ and informed/channels/")
    parser.add_argument(
        "--writer", type=Path, help="Optional trusted local executable. Default reuses archived replies."
    )
    opt = parser.parse_args()
    run(opt.work, opt.writer)
