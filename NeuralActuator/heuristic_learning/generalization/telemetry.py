"""Optional measured-state diagnostic. This does not train the differentiable simulator."""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
from splits import CONTROLS, FOLDS, ROOT, hash_list, suite_of, training

# isort: split
import evaluate_actuator as ev
import jax
import jax.numpy as jnp
import optax
from models import create_model
from protocol import configuration, digest

STEPS = 3000
BATCH = 64
FLOOR = np.array([0.05] * 9 + [1] + [10] * 5 + [0.1] * 10 + [1] * 6 + [0.05] * 4 + [1], dtype=np.float32)


def inputs(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return deployment features and labels separately. No cross-trajectory history."""
    d = ev.load_csv_data(str(path))
    q, r = d["positions"][:-1, :4], d["goal_positions"][:-1]
    tools = d["aperture"][:-1] * 1000
    grasp = d["goal_aperture"][:-1]
    cols = [
        r,
        q,
        tools,
        *(d[key][:-1] for key in ("currents", "velocities", "volts", "temps")),
        grasp,
        r[:, :4] - q,
        grasp - tools,
    ]
    x = np.column_stack(cols).astype(np.float32)
    y = d["forces"][:-1].astype(np.float32)
    if x.shape != (len(y), 36) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(str(path))
    return x, y


def normalize(paths: list[str]) -> tuple[np.ndarray, ...]:
    blocks = [inputs(ROOT / path) for path in paths]
    y = np.vstack([b[1] for b in blocks])
    x = np.vstack([b[0] for b in blocks])
    mu = x.mean(0)
    std = np.maximum(x.std(0), FLOOR)
    z = np.clip((x - mu) / std, -10, 10)
    lengths = np.array([len(b[0]) for b in blocks])
    first = np.cumsum(lengths) - lengths
    padded = np.vstack([np.zeros((1, 36), dtype=np.float32), z])
    return padded, y, first, lengths, mu, std


def sample(first: np.ndarray, sizes: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    rec = rng.integers(len(sizes), size=BATCH)
    target = first[rec] + rng.integers(sizes[rec])
    slots = target[:, None] + np.arange(-8, 1)
    return np.where(slots >= first[rec, None], slots + 1, 0), target


def trainer(suite: str):
    cfg = configuration(suite)
    model = create_model(
        "transformer",
        **{
            key: cfg[key]
            for key in (
                "hidden_dim",
                "latent_dim",
                "dropout_rate",
                "num_heads",
                "num_layers",
                "d_ff",
                "pool_type",
                "use_gated_attention",
            )
        },
    )
    start, key = jax.random.split(jax.random.PRNGKey(0))
    init = model.init({"params": key, "dropout": key}, jnp.ones((1, 288)), jnp.ones((1, 36)), None, ts=cfg["data_dt"])
    schedule = optax.warmup_cosine_decay_schedule(0.0, 1e-4, 150, STEPS, 1e-5)
    opt = optax.chain(
        optax.clip_by_global_norm(float(cfg["grad_clip"])),
        optax.adamw(schedule, b2=float(cfg.get("adam_b2", 0.999)), weight_decay=float(cfg["weight_decay"])),
    )
    beta = float(cfg.get("force_huber_beta", 1.0))

    def loss(params, x, y, key):
        _, f, _, gate, _, _ = model.apply(
            params, x[:, :8].reshape(BATCH, -1), x[:, -1], None, ts=cfg["data_dt"], training=True, rngs={"dropout": key}
        )
        err = jnp.abs(f - y)
        smooth = jnp.where(err < beta, 0.5 * err**2 / beta, err - 0.5 * beta)
        on = jnp.linalg.norm(y, axis=1) > 0.01
        g = jnp.clip(gate[:, 0], 1e-7, 1.0 - 1e-7)
        bce = -jnp.where(on, jnp.log(g), jnp.log(1 - g))
        weight = jnp.where(on, cfg["force_focal_weight"], 1.0)
        return jnp.mean(cfg["force_loss_weight"] * weight * smooth.mean(1) + cfg["gate_loss_weight"] * bce)

    @jax.jit
    def step(params, ema, state, rng, x, y):
        rng, sub = jax.random.split(rng)
        value, grads = jax.value_and_grad(loss)(params, x, y, sub)
        updates, state = opt.update(grads, state, params)
        params = optax.apply_updates(params, updates)
        ema = optax.incremental_update(params, ema, 0.005)
        return params, ema, state, rng, value

    def train(fold: str, dest: Path) -> None:
        if suite_of(fold) != suite:
            raise ValueError(fold)
        data = training(fold)
        x, y, first, lengths, mu, std = normalize(list(data))
        params, ema, state, rng = init, init, opt.init(init), start
        sampler = np.random.default_rng(0)
        elapsed = time.perf_counter()
        costs = []
        for i in range(STEPS):
            idx, t = sample(first, lengths, sampler)
            params, ema, state, rng, value = step(params, ema, state, rng, x[idx], y[t])
            costs.append(float(value))
            if not np.isfinite(costs[-1]):
                raise FloatingPointError(i)
            if i in (0, 24, 99) or (i + 1) % 500 == 0:
                print(fold, i + 1, "of", STEPS, "seconds", round(time.perf_counter() - elapsed, 2), flush=True)
        payload = {"params": jax.device_get(ema), "feature_mean": mu, "feature_std": std}
        model_file = dest / (fold + ".pkl")
        with model_file.open("xb") as f:
            pickle.dump(payload, f)
        receipt = dict(
            fold=fold,
            mode="telemetry",
            seed=0,
            steps=len(costs),
            sha256=digest(model_file),
            dataset=hash_list(data),
            script=digest(Path(__file__)),
        )
        with (dest / (fold + ".json")).open("x") as f:
            json.dump(receipt, f, indent=2, allow_nan=False)

    return train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("folds", nargs="+", choices=FOLDS + CONTROLS)
    args = parser.parse_args()
    args.destination.mkdir(exist_ok=True, parents=True)
    for suite in dict.fromkeys(map(suite_of, args.folds)):
        train = trainer(suite)
        for fold in args.folds:
            if suite_of(fold) == suite:
                train(fold, args.destination)


if __name__ == "__main__":
    main()
