"""Small array interpreter for causal force estimators. Never execute generated Python."""

from __future__ import annotations

import ast
import re
from functools import lru_cache

import numpy as np
from channels import FrameSeries

# isort: split
from equations import lag, mean_past
from memory_laws import play, recent_max


def track(x: np.ndarray, a: np.ndarray | float) -> np.ndarray:
    target, alpha = np.broadcast_arrays(x, np.clip(a, 0, 1))
    y = np.empty_like(target)
    y[0] = target[0]
    for t in range(1, len(y)):
        y[t] = y[t - 1] + alpha[t] * (target[t] - y[t - 1])
    return y


def rows(x: np.ndarray) -> np.ndarray:
    return x.sum(1, keepdims=True)


OPS = {
    ast.Add: np.add,
    ast.Sub: np.subtract,
    ast.Mult: np.multiply,
    ast.Div: np.divide,
}
FUNCS = {
    "abs": np.abs,
    "tanh": np.tanh,
    "sin": np.sin,
    "cos": np.cos,
    "exp": np.exp,
    "sqrt": np.sqrt,
    "sign": np.sign,
    "min": np.minimum,
    "max": np.maximum,
    "gt": lambda a, b: np.greater(a, b).astype(float),
    "clip": np.clip,
    "norm": lambda x: np.sqrt(rows(x * x)),
    "dot": lambda x, y: rows(x * y),
    "sumrow": rows,
    "col": lambda x, j: x[:, [j]],
    "avg": mean_past,
    "peak": recent_max,
    "floorwin": lambda x, n: -recent_max(-x, n),
    "delay": lag,
    "play": play,
    "track": track,
}
LITERALS = {"col", "avg", "peak", "floorwin", "delay", "play", "solve"}
ARITY = dict.fromkeys(("norm", "sumrow", "abs", "sin", "cos", "tanh", "sqrt", "sign", "exp", "jt"), 1)
ARITY["clip"] = 3


@lru_cache(maxsize=128)
def parse(code: str) -> list[tuple[str, ast.expr]]:
    if len(code) > 3000:
        raise ValueError("Too many characters")
    body = ast.parse(code).body
    if not 1 <= len(body) <= 18:
        raise ValueError("Use one through eighteen assignments")
    result = []
    for stmt in body:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
            raise ValueError("Single assignments only")
        name = stmt.targets[0].id
        if not re.fullmatch("[a-z][a-z0-9_]{0,23}", name) or name in FUNCS or name in ("jt", "solve"):
            raise ValueError(f"Invalid local variable {name}")
        result.append((name, stmt.value))
    if result[-1][0] != "out":
        raise ValueError("Last assignment must be out")
    return result


def interpret(code: str, data: FrameSeries) -> np.ndarray:
    env = dict(data.values)
    funcs = dict(FUNCS, solve=data.solve, jt=data.jt)

    def value(node: ast.expr):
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
        if f not in funcs or len(node.args) != ARITY.get(f, 2):
            raise ValueError(f"Unknown function or bad arity {f}")
        args = [value(a) for a in node.args]
        if f in LITERALS:
            literal = node.args[-1]
            if not isinstance(literal, ast.Constant) or args[-1] <= (0 if f != "col" else -1):
                raise ValueError(f"{f} requires a valid literal")
            if f not in ("play", "solve"):
                if type(literal.value) is not int or literal.value > 256:
                    raise ValueError(f"{f} requires bounded integer literal")
                args[-1] = int(args[-1])
        return funcs[f](*args)

    with np.errstate(invalid="raise", over="raise", divide="raise"):
        for name, expr in parse(code):
            if name in env:
                raise ValueError(f"Reassigned variable {name}")
            v = value(expr)
            if not np.isfinite(v).all():
                raise ValueError("Nonfinite intermediate")
            env[name] = v
    a = np.asarray(env["out"], dtype=float)
    if a.shape != data.values["F"].shape:
        raise ValueError("Wrong output dimensions")
    return a if data.push else np.column_stack([np.zeros((len(a), 2)), -np.maximum(a, 0)])
