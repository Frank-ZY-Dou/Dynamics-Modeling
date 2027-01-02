"""Design-time diagnostics, proposal interface and fixed selection policy."""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from expressions import crosses, predict, start
from observations import HERE

# isort: split
from equations import DT


def pickup_age(mask: np.ndarray) -> np.ndarray:
    i = np.arange(len(mask))
    return (i - np.maximum.accumulate(np.where(mask, -1, i)) - 1) * DT


def score(code: dict, rows: list, check: bool = False) -> dict:
    push = rows[0][1].push
    base = start(push)
    obs = defaultdict(list)
    heavy = max(float(np.max(-y[:, 2])) for _, _, y in rows)
    for task, m, y in rows:
        pred = predict(code, m)
        if check:
            a = pred if push else -pred[:, 2:]
            np.testing.assert_allclose(a, m.values["W"], rtol=0, atol=2e-9)
        err = np.abs(pred - y)
        mae = err.mean() if push else err[:, 2].mean()
        obs["A" if y.any() else "Z"].append(mae)
        strength = np.linalg.norm(y, axis=1)
        size = np.linalg.norm(pred, axis=1)
        if not y.any():
            obs["empty_frac_above_1N"].append(np.mean(size > 1))
            obs["empty_p95_N"].append(np.quantile(size, 0.95))
            continue
        if push:
            for name, mask in (("strong", strength > 2), ("light", strength <= 2)):
                if mask.any():
                    obs[name + "_MAE"].append(err[mask].mean())
                    obs[name + "_magnitude_bias"].append((size - strength)[mask].mean())
            continue
        on = strength > 0
        early = pickup_age(on) < 0.5
        bias = -pred[:, 2] - strength
        pick = "pick" in task
        obs["pick_MAE" if pick else "lift_MAE"].append(mae)
        if pick and strength.max() == heavy:
            obs["H"].append(mae)
            obs["high_carry_bias"].append(bias[on].mean())
        for name, mask in (
            ("first_half_s", on & early),
            ("later", on & ~early),
            ("off", ~on),
            ("informative", on & (m.values["E"][:, 0] > 0)),
            ("static", on & (m.values["E"][:, 0] == 0)),
        ):
            if mask.any():
                obs[name + "_bias"].append(bias[mask].mean())
                obs[name + "_MAE"].append(np.abs(bias[mask]).mean())
    stats = {k: float(np.mean(values)) for k, values in obs.items()}
    stats["cost"] = stats["A"] + (stats["Z"] if push else 0.5 * stats["H"])
    if not all(np.isfinite(v) for v in stats.values()):
        raise ValueError("Nonfinite diagnostic")
    if code != base and not check:
        for hybrid in list(crosses(code, push).values())[:2]:
            for _, m, _ in rows:
                predict(hybrid, m)
    return stats


def selected(hist: list[dict]) -> int:
    ref = hist[0]["stats"]

    def ok(stats):
        return all(stats[k] <= ref[k] + 0.01 for k in ("A", "Z", "H") if k in ref)

    return min(
        (i for i, p in enumerate(hist) if p.get("stats") and ok(p["stats"])), key=lambda i: hist[i]["stats"]["cost"]
    )


def parse_answer(txt: str) -> dict:
    d = json.loads(txt)
    if not isinstance(d, dict) or set(d) != {"hypothesis", "observation", "decision"}:
        raise ValueError("Need exactly hypothesis, observation, decision")
    if not all(isinstance(v, str) and v.strip() and len(v) <= 3000 for v in d.values()):
        raise ValueError("Need three short nonempty strings")
    return d


LOAD = (
    "Estimate a positive downward weight (N). Focus on extrapolation to relatively heavy "
    "payloads at short lever arms and during pauses. Do not hard-code mass levels. Both "
    "outputs must be scalar time series. Negative final estimates clamp to zero.\n"
    "Directional friction is already inverted. Y is the resulting four torque residuals about"
    " gravity. In a sliding joint Y_j ~= Z_j times weight. J_j = Z_j squared / torque "
    "variance, zero unless reliably sliding. N_j = Z_j Y_j / variance on the same rows. "
    "E=sumrow(J). L=sumrow(N)/E when E>0, zero else. K = discounted E with retention 0.995 "
    "since detected pickup. P=avg(max(F,0),12) is the starter in N. G=gt(avg(p,4),0.5). "
    "D=(P+sumrow(N))/(1+E). All F,B,C,D are positive-down scalars.\n"
    "Decision receives your observation as X. Only in decision, fuse(x,e,g,a) accepts scalar "
    "series and constants. At g<=0.5 reset and return zero. Otherwise update "
    "n=clip(a,0,1)*n+max(e,0)*x and d=clip(a,0,1)*d+max(e,0), starting at zero, return "
    "(P+n)/(1+d). Your observation may be signed. Be careful about huge ratios at tiny E and "
    "about persistent errors after pickup. You may replace the entire recursion.\n"
    "A,Z are mean per-recording full-trial absolute errors (loaded and empty recordings). H "
    "is the error on the highest retained pick-and-place mass when omitted internally. "
    "Minimize A+0.5H while none of A,Z,H may increase by more than 0.010 N vs the starting "
    "program. Negative bias means under-reading. first_half_s means the first half second of "
    "carrying. Static denotes E=0."
)

PUSH = (
    "Estimate instantaneous world XYZ force. Resolve brief real contacts without reporting "
    "force on unloaded command replays. F,B,C,D are 3-vectors in N. D is a regularized "
    "virtual-work solution from nuisance torque residuals with calibrated diagonal precision,"
    " L=avg(D,4). E is the four-sample average square-root drop in weighted squared residual."
    " K is a monotone gain learned in [0,1.5] from E by L1 regression. N is the Mahalanobis "
    "norm of avg(R,12) under a two-way out-of-repeat empty-motion model. U is its empirical "
    "percentile [0,1] against those training residuals, not a probability of contact. R and D"
    " can have different nuisance errors. A scalar gain cannot rotate a bad vector.\n"
    "Observation must return a 3-vector time series. Decision receives observation as X and "
    "returns one scalar per frame, the gain on X, clipped by the evaluator to [0,1.5]. "
    "Prediction X*gain. Consider whether signed, sustained reactions can be distinguished "
    "from motion transients.\n"
    "A,Z are mean per-recording full-trial absolute errors in N per component (pushes and "
    "their empty replays). Minimize A+Z, neither A nor Z may increase by more than 0.010 N vs"
    " the starting program. Preserve strong contacts (>2 N)."
)


def prompt(push: bool, history: list, feedback: bool) -> str:
    guide = (HERE.parent / "synthesis" / "interface.txt").read_text().splitlines()[2:]
    desc = (
        "Derive a new estimator from mechanics and noise propagation. No tools, files, web or "
        "memory. Write a genuinely different equation, not a scalar retuning. You may change "
        "either or both blocks. Avoid mass or task identifiers. Reply only with a JSON object. "
        'Three string fields required: "hypothesis" (one short English physical prediction), '
        '"observation", "decision" (two separate programs with newline escapes, fresh local '
        "namespaces and last assignment out). No code fences or comments. The only local "
        "information passed between blocks is X. Do not use X in observation. Both blocks may "
        "access the same causal channels. Keep it brief, about 2-7 assignments per block if "
        "possible. No future samples.\n"
    )
    hist = []
    for entry in history:
        h = dict(entry["program"])
        if feedback and entry.get("stats"):
            h["inner"] = {k: round(v, 5) for k, v in entry["stats"].items()}
        if not entry.get("stats"):
            h["invalid"] = True
        hist.append(h)
    return (
        desc
        + "\n"
        + "\n".join(guide)
        + "\n"
        + (PUSH if push else LOAD)
        + "\nStarting program followed by previous attempts. Propose one new pair now.\n"
        + json.dumps(hist, ensure_ascii=True)
    )
