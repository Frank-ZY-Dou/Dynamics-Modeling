"""Two separately replaceable causal expressions. No Python evaluation of generated code."""

from __future__ import annotations

import ast

import numpy as np

from observations import FrameSeries

# isort: split
from algebra import ARITY, FUNCS, LITERALS, OPS, parse


def start(push: bool) -> dict:
    return {"observation": "out = L", "decision": "out = K" if push else "out = fuse(X, E, G, 0.995)"}


def fuse(prior: np.ndarray, signal, info, gate, retention) -> np.ndarray:
    """Retain discounted evidence across one inferred grasp. Reset on release."""
    arrays = np.broadcast_arrays(signal, info, gate, retention, prior)
    if arrays[0].shape != prior.shape:
        raise ValueError("fuse expects scalar series")
    x, e, g, a, p = [z.ravel() for z in arrays]
    a = np.clip(a, 0, 1)
    e = np.maximum(e, 0)
    y = np.zeros_like(p)
    num = den = 0.0
    for i in range(len(y)):
        if g[i] <= 0.5:
            num = den = 0.0
        else:
            num = a[i] * num + e[i] * x[i]
            den = a[i] * den + e[i]
            y[i] = (p[i] + num) / (1 + den)
    return y[:, None]


def block(code: str, m: FrameSeries, x: np.ndarray | None = None) -> np.ndarray:
    """Interpret only whitelisted array operations on causal channels."""
    env = {k: v for k, v in m.values.items() if k != "W"}
    funcs = dict(FUNCS, solve=m.solve, jt=m.jt)
    if x is not None:
        env["X"] = x
        if not m.push:
            funcs["fuse"] = lambda *args: fuse(env["P"], *args)

    def value(node):
        if isinstance(node, ast.Name) and node.id in env:
            return env[node.id]
        if isinstance(node, ast.Constant) and type(node.value) in (int, float) and abs(node.value) <= 1e6:
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -value(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](value(node.left), value(node.right))
        if not isinstance(node, ast.Call) or node.keywords or not isinstance(node.func, ast.Name):
            raise ValueError(f"Unsupported expression {ast.unparse(node)}")
        f = node.func.id
        if f not in funcs or len(node.args) != (4 if f == "fuse" else ARITY.get(f, 2)):
            raise ValueError(f"Unknown operation or arity {f}")
        args = [value(a) for a in node.args]
        if f in LITERALS:
            literal = node.args[-1]
            if not isinstance(literal, ast.Constant) or args[-1] <= (0 if f != "col" else -1):
                raise ValueError(f"{f} needs a valid literal")
            if f not in ("play", "solve"):
                if type(literal.value) is not int or literal.value > 256:
                    raise ValueError("Integer literal outside bounds")
                args[-1] = int(args[-1])
        return funcs[f](*args)

    with np.errstate(invalid="raise", over="raise", divide="raise"):
        for name, expr in parse(code):
            if name in env or name == "fuse":
                raise ValueError(f"Reassignment of {name}")
            v = value(expr)
            if not np.isfinite(v).all():
                raise ValueError("Nonfinite intermediate")
            env[name] = v
    a = np.asarray(env["out"], dtype=float)
    n = len(m.jac)
    k = 3 if x is None and m.push else 1
    if a.shape == () and x is not None and m.push:
        a = np.full((n, 1), a)
    if a.shape != (n, k):
        raise ValueError(f"Expected a time series with {k} columns")
    return a


def predict(program: dict, m: FrameSeries) -> np.ndarray:
    x = block(program["observation"], m)
    d = block(program["decision"], m, x)
    out = x * np.clip(d, 0, 1.5) if m.push else np.column_stack([np.zeros((len(d), 2)), -np.maximum(d, 0)])
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite force")
    return out


def crosses(program: dict, push: bool) -> dict:
    old = start(push)
    return {
        "observation_only": dict(old, observation=program["observation"]),
        "decision_only": dict(old, decision=program["decision"]),
        "full": program,
    }
