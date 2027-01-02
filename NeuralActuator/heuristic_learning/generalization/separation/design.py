"""Fit support and expected force independently. No program sees the other branch."""

from __future__ import annotations

import ast
import json
from collections import defaultdict

import numpy as np

from residuals import HERE, FrameSeries

# isort: split
from expressions import block
from revision import pickup_age

SHARED = "I Q H V Z ig grip R raw diff slow travel"
GATE = "step drift left sens step_sens support_main support_no_drift"
VECTOR = "F B C T inst long equal speed posture torque L D E"
LOAD = "P J N Y short held short_info held_info"


def start(part: str) -> dict:
    return dict(hypothesis="Independent starter.", code="out = support_main" if part == "gate" else "out = T")


def parse_answer(text: str) -> dict:
    value = json.loads(text)
    if set(value) != {"hypothesis", "code"} or not all(isinstance(x, str) and x.strip() for x in value.values()):
        raise ValueError("Expected hypothesis and code in JSON")
    return value


def apply(program: dict, m: FrameSeries, part: str) -> np.ndarray:
    code = program["code"]
    gate = part == "gate"
    if part not in ("gate", "vector"):
        raise ValueError(part)
    if gate:
        if any(isinstance(t, ast.Name) and t.id in ("solve", "jt") for t in ast.walk(ast.parse(code))):
            raise ValueError("No force projection functions in gate")
        names = GATE + ("" if m.push else " support_arm")
    else:
        names = VECTOR + ("" if m.push else " " + LOAD)
    inputs = {k: m.values[k] for k in (SHARED + " " + names).split()}
    out = block(code, FrameSeries(m.jac, inputs, m.push and not gate))
    if gate:
        return (out > 0.5).astype(float)
    return out if m.push else np.maximum(out, 0)


def score(program: dict, rows: list, part: str) -> dict:
    push = rows[0][1].push
    gate = part == "gate"
    obs = defaultdict(list)
    axes = defaultdict(list)
    heavy = max(float(np.max(-y[:, 2])) for key, _, y in rows if push or "pick" in key)
    for task, m, y in rows:
        a = apply(program, m, part)
        mag = np.linalg.norm(y, axis=1)
        if not mag.any():
            if gate:
                obs["empty"].append(a.mean())
                obs["any_empty"].append(a.max())
                axes[task.split("_")[1]].append(a.mean())
            continue
        on = mag > (2 if push else 0)
        early = pickup_age(on) < 0.5
        if gate:
            if on.any():
                obs["miss"].append(1 - a[on].mean())
                obs["early"].append(1 - a[on & early].mean())
                if (on & ~early).any():
                    obs["later"].append(1 - a[on & ~early].mean())
            if (~on).any():
                obs["other_activation"].append(a[~on].mean())
            continue
        if push:
            err = np.abs(a - y)
            obs["whole"].append(err.mean())
            if on.any():
                obs["strong"].append(err[on].mean())
                unit = y[on] / mag[on, None]
                proj = (a[on] * unit).sum(1)
                obs["strong_bias"].append((proj - mag[on]).mean())
                obs["off_axis"].append(np.linalg.norm(a[on] - unit * proj[:, None], axis=1).mean())
            if (~on).any():
                obs["weak"].append(err[~on].mean())
        else:
            err = a[:, 0] - mag
            high = "pick" in task and float(mag.max()) == heavy
            for name, mask in (
                ("carry", on),
                ("heavy", on & high),
                ("early", on & early),
                ("later", on & ~early),
                ("heavy_late", on & high & ~early),
                ("lift", on & ("pick" not in task)),
                ("pick", on & ("pick" in task)),
                ("excited", on & (m.values["E"][:, 0] > 0)),
                ("still", on & (m.values["E"][:, 0] == 0)),
            ):
                if mask.any():
                    obs[name].append(np.abs(err[mask]).mean())
                    obs[name + "_bias"].append(err[mask].mean())
    s = {k: float(np.mean(v)) for k, v in obs.items()}
    if gate and push:
        s["worst_empty"] = float(max(np.mean(v) for v in axes.values()))
        s["cost"] = s["miss"] + s["empty"] + 0.25 * s["worst_empty"]
    elif gate:
        s["cost"] = s["miss"] + 0.5 * (s["empty"] + s["other_activation"] + s["early"])
    elif push:
        s["cost"] = s["strong"] + 0.5 * s["whole"]
    else:
        s["cost"] = s["carry"] + 0.5 * s["heavy"] + 0.25 * abs(s["heavy_bias"])
    if not all(np.isfinite(v) for v in s.values()):
        raise ValueError("Non-finite score")
    return s


def selected(history: list) -> int:
    base = history[0]["stats"]
    guards = ("miss", "empty") if "miss" in base else (("strong", "whole") if "strong" in base else ("carry", "heavy"))
    return min(
        (i for i, h in enumerate(history) if "stats" in h and all(h["stats"][k] <= base[k] + 0.02 for k in guards)),
        key=lambda i: history[i]["stats"]["cost"],
    )


def prompt(push: bool, history: list, feedback: bool, part: str) -> str:
    lines = (HERE.parent / "synthesis" / "interface.txt").read_text().splitlines()
    msg = [
        lines[0],
        "Invent a different physical equation in each iteration. Only this branch is your task.",
        (
            "A complete axis or load is withheld. Never infer group identity or use time as a "
            "trial index. Every frame is 17 ms. No discrete force or weight guesses."
        ),
        *lines[4:6],
        "raw = I/.561-H, diff = raw-R, slow = avg(raw,8), travel = play(Q,.025).",
        "Task is arbitrary contact in 3D."
        if push
        else "Task is positive carried weight in N, sometimes carried from the first frame.",
    ]
    if part == "gate":
        msg += [
            (
                "Infer contact alone. out has one column, >0.5 means contact. No force estimates, "
                "solve or jt. No hidden gate."
            ),
            (
                "step, drift = improved fit RMS (empty-normalized joint units) explaining a 24 frame "
                "window with a force during its last 8 or all 24 frames respectively vs unknown "
                "constant joint offsets. left = unexplained RMS after step fit. sens and step_sens = "
                "relative vertical distinguishability from joint bias for constant and step. Each has "
                "1 column."
            ),
            (
                "support_main = forest support score trained on raw cues including these 5, "
                "support_no_drift omits these 5. Both in [0,1]."
            ),
            "Minimize miss on >2 N plus empty false activation plus .25 times worst axis empty activation."
            if push
            else (
                "support_arm excludes gripper cues. Minimize miss plus half the sum of false on empty, "
                "false outside carrying on loaded trials and miss in first .5 s of carrying."
            ),
            (
                "Do not increase miss or empty beyond starter by more than .02. Scores are fractions. "
                "any_empty is fraction of empty trials with any alarm."
            ),
            *lines[8:11],
        ]
    else:
        msg += [
            "Estimate force conditional on contact. Do not infer contact or gate predictions. Torque can be signed.",
            (
                "B=solve(raw,.05), C=solve(R,.05). F=continuous estimate fitted directly on training "
                "data. torque is raw corrected for calibration gain, posture, speed and dry friction "
                "hysteresis via forward regression. T is its precision-weighted virtual work inversion "
                "over last 4 (push) or 12 (weight) frames, ridge length .04 or .012. inst same over 1, "
                "long over 32 or 90 respectively. equal uses uniform weights, speed omits hysteresis, "
                "posture omits speed too."
            ),
            (
                "out is a 3-column signed force vector. D=inverse of raw and R jointly, L=avg(D,4), "
                "E=normalized projection energy, one column. Minimize strong (>2 N) per-axis MAE + .5 "
                "times whole push recording MAE. strong_bias is signed projection error. off_axis is "
                "orthogonal magnitude."
            )
            if push
            else (
                "out is one column positive N (clipped at 0). All force estimates have one column. "
                "jt(x)=Z*x. P=avg(max(F,0),12). Y is torque compensated by a sliding law. N and J (4 "
                "columns) are information times weight and information from sliding joints. "
                "E=sumrow(J). L=sumrow(N)/E, zero if none. D=(P+sumrow(N))/(1+E). short and held blend "
                "max(T,0) with N,J accumulated over 36,118 frames respectively. short_info,held_info "
                "are their accumulated E. Minimize carry MAE + .5*heavy MAE (largest retained pick "
                "weight) + .25*abs(heavy_bias); bias = estimated minus true. early = first .5 s. Never "
                "saturate to known weights."
            ),
            "Neither MAE term can exceed its starter by more than .02 N.",
            *lines[8:],
        ]
    msg.append(
        "Previous proposals, oldest first. Revise using their training diagnostics."
        if feedback
        else "Previous proposals, oldest first. Propose a different mechanism without performance feedback."
    )
    msg.append(
        json.dumps(
            [
                dict(
                    program=h["program"],
                    **({"metrics": {k: round(v, 5) for k, v in h.get("stats", {}).items()}} if feedback else {}),
                )
                for h in history
            ],
            separators=(",", ":"),
        )
    )
    return "\n".join(msg)
