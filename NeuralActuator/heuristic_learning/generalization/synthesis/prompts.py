"""Isolate estimator proposals. Only permitted out-of-fold summaries enter a revision."""

from __future__ import annotations

import json
from pathlib import Path

DESCRIPTIONS = {
    "push": (
        "Push task. Return out as a three-vector of signed force in world XYZ, MAE over components. "
        "One whole axis in both signs and its matched no-contact replays is absent. The same command can "
        "occur with or without contact. The physical relation is torque=-J.T@force. "
        "F is a robust fitted torque regression projected with 0.05 m damping. "
        "A useful range is several N. Do not privilege a particular horizontal axis."
    ),
    "load": (
        "Payload task. Return out as a single column of downward force in N (positive when loaded), "
        "zero when empty. It will be clipped below at zero. Torque=Z*downward_force. "
        "F is an unconstrained ridge regression of local force, motion and current features. A load of "
        "several N can persist from the first frame (lift) or only during part of a pick-and-place. "
        "One whole payload level is missing from training. It may be lighter or heavier than the others."
    ),
}


def question(suite: str, history: list[dict]) -> str:
    text = Path(__file__).with_name("interface.txt").read_text() + "\n" + DESCRIPTIONS[suite]
    if history:
        text += (
            "\nPropose a structurally different successor, targeting a concrete limitation of an earlier equation. "
            "Where supplied, use the inner-training diagnostic in your proposal. Follow the same JSON format. "
            "Older to newer proposals and any available feedback in N follow.\n"
        )
        text += json.dumps(history, ensure_ascii=False, sort_keys=True)
    return text + "\n"
