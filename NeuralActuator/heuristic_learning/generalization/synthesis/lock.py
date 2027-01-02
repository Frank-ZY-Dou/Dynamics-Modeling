"""Refit the historical prompts to their original training diagnostics before scoring."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from inner import cache, summarize
from prompts import question

# isort: split
from force_data import PUSH
from protocol import digest
from splits import FOLDS, hash_list, suite_of, training

BRANCHES = ("blind", "adapt")


def decision(fold: str, history: dict) -> dict:
    chosen = {}
    if set(history) != set(BRANCHES):
        raise ValueError("Missing search branch")
    if history["adapt"][0] != history["blind"][0]:
        raise ValueError("Initial programs differ")
    for name, trace in history.items():
        if len(trace) != 4 or [r["round"] for r in trace] != list(range(4)):
            raise ValueError("Expected the start and three revisions")
        valid = [i for i, r in enumerate(trace) if r["score"] is not None]
        if 0 not in valid:
            raise ValueError("Missing initial program")
        for i in valid:
            if not 0 <= trace[i]["score"] < float("inf"):
                raise ValueError("Invalid inner score")
        chosen[name] = min(valid, key=lambda i: trace[i]["score"])
        chosen[name + "_last"] = valid[-1]
    return {"data": hash_list(training(fold)), "history": history, "choice": chosen}


def programs(spec: dict) -> dict[str, str]:
    history = spec["history"]
    out = {"start": history["adapt"][0]["program"]["code"]}
    for name, index in spec["choice"].items():
        out[name] = history[name.split("_")[0]][index]["program"]["code"]
    return out


def check(source: Path, fold: str, spec: dict) -> None:
    history = spec["history"]
    if spec != decision(fold, history):
        raise ValueError("Changed selection or inputs")
    suite = "push" if suite_of(fold) == PUSH else "load"
    data = cache(source, fold)
    for name in BRANCHES:
        context = []
        for row in history[name]:
            program = row["program"]
            sha = hashlib.sha256(question(suite, context).encode()).hexdigest()
            if sha != row["prompt_sha256"] or len(row["failures"]) > 2:
                raise ValueError("Prompt does not match previous observations")
            report = {}
            if row["score"] is not None:
                value, report = summarize(program["code"], data)
                if abs(value - row["score"]) > 1e-9 or report != row["feedback"]:
                    raise ValueError("Changed training evidence")
            elif len(row["failures"]) != 2:
                raise ValueError("Missing failed submission")
            context.append(dict(program, training=report) if name == "adapt" else program)


def collect(source: Path, dest: Path) -> None:
    bundle = {}
    for fold in FOLDS:
        traces = {}
        for branch in BRANCHES:
            path = source / "rounds" / fold / branch
            traces[branch] = [json.loads((path / f"{r}.json").read_text()) for r in range(4)]
        spec = decision(fold, traces)
        check(source / "channels", fold, spec)
        bundle[fold] = spec
        print(fold, spec["choice"], flush=True)
    with dest.open("x") as f:
        json.dump(bundle, f, sort_keys=True, allow_nan=False, indent=2)
        f.write("\n")
    print(digest(dest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    collect(args.source, args.output)
