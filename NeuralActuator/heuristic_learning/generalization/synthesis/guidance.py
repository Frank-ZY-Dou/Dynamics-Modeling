"""Mechanical initial conditions for a second, exploratory trajectory."""

from __future__ import annotations

from prompts import question

SEED = {
    "push": "A gain learned on torque evidence should reject unloaded movement without requiring a known push axis.",
    "load": "Directional torque readings pooled over one detected grasp should reduce errors at short lever arms.",
}
GUIDE = {
    "push": (
        "D is the instantaneous force from virtual work with diagonal nuisance torque variances "
        "learned on free motion. E is the four-frame average square-root drop in weighted squared joint "
        "residual after solving for D (including ridge cost). K is a monotone gain in [0,1.5] learned "
        "by weighted L1 regression on this scalar evidence. W=K*avg(D,4). Direction error cannot be "
        "corrected by a scalar gain. Avoid simply retuning a threshold."
    ),
    "load": (
        "When the joint turns, the inverse of a calibrated two-direction servo law yields a torque "
        "observation z_j after subtracting gravity, expected to equal Z_j times the downward weight. "
        "E is the current sum of moving Z_j squared divided by joint noise variances. D is the "
        "one-frame least squares estimate with one unit of prior precision on a twelve-frame causal "
        "nonnegative fitted force. K is accumulated E (discount 0.995), reset when contact is lost. "
        "W is the same estimator using the accumulated weighted torque and the same single prior. "
        "It is zero when avg(p,4) is at most 0.5. D and W are downward weights in N. Derive a "
        "change to tackle a measured failure without relying on any mass-specific level."
    ),
}


def request(suite: str, history: list[dict]) -> str:
    return question(suite, history) + "\nAdditional available channels D, E, K, W. " + GUIDE[suite] + "\n"
