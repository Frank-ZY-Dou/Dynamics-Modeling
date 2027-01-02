"""Report trials, equal-recording aggregates and paired decisions, without pooling the two splits."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from registered import FOLDS, SPLITS, digest, query

# isort: split
from endpoints import consistent

INDEX = ["fold", "split", "task"]
FIXED = ["active", "frames", "strong_frames"]


def pool(df: pd.DataFrame) -> pd.DataFrame:
    t = df.copy()
    if set(t.groupby(INDEX).groups) != {(f, s, k) for f, s in product(FOLDS, SPLITS) for k in query(f, s)}:
        raise ValueError("Incorrect task set")
    if t.duplicated(INDEX + ["method"]).any():
        raise ValueError("Duplicate method")
    if not np.isfinite(t.mae_N).all() or (t.mae_N < 0).any():
        raise ValueError("Error range")
    if not np.isfinite(t.loc[t.active, "strong_N"]).all():
        raise ValueError("Strong frame errors missing")
    for (f, s, k), sub in t.groupby(INDEX):
        if len(sub) != (54 if f in FOLDS[:3] else 58) or sub[FIXED].nunique().max() != 1:
            raise ValueError(f"Missing estimation row {f} {s} {k}")
        for label in ("adaptive", "blind", "previous", "gate_only", "vector_only", "open", "gate_prior", "gain_vector"):
            if not {f"{label}_0", f"{label}_1"} <= set(sub.method):
                raise ValueError("Missing run")
    pair = t.method.str.contains("_[01]$")
    names = t.method.str.replace("_[01]$", "", regex=True)
    if set(t.method[~pair]) & set(names[pair]):
        raise ValueError("Ambiguous name")
    if (t[pair].assign(method=names[pair]).groupby(INDEX + ["method"]).size() != 2).any():
        raise ValueError("Wrong run count")
    return t.assign(method=names).groupby(INDEX + FIXED + ["method"], as_index=False).mean(numeric_only=True)


def two_by_two(table: pd.DataFrame, a: str, b: str, c: str, d: str, label: str) -> pd.DataFrame:
    """b changes only the gate, c only the vector. Average the two orders."""
    m = table.pivot(index=INDEX + ["active"], columns="method", values="mae_N")
    result = pd.DataFrame(
        dict(
            start=m[a],
            end=m[d],
            decision=((m[b] - m[a]) + (m[d] - m[c])) / 2,
            estimation=((m[c] - m[a]) + (m[d] - m[b])) / 2,
            interaction=m[d] - m[c] - m[b] + m[a],
        )
    )
    np.testing.assert_allclose(result.start + result.decision + result.estimation, result.end, atol=1e-9)
    return result.assign(base=label).reset_index()


def summary(table: pd.DataFrame) -> tuple:
    scores, contrasts = [], []
    for push, split in product((True, False), SPLITS):
        t = table[(table.fold.isin(FOLDS[:3]) == push) & (table.split == split)]

        def pick(k, active, source=t, is_push=push):
            out = source[(source.method == k) & (source.active == active)].set_index(["fold", "task"]).sort_index()
            if len(out) != (6 if is_push else (7 if active else 8)):
                raise ValueError(f"Unpaired {k}")
            return out

        ref = pick("mechanical", True)
        z0 = pick("mechanical", False)
        for name in sorted(set(t.method)):
            a, z = pick(name, True), pick(name, False)
            if not a.index.equals(ref.index) or not z.index.equals(z0.index):
                raise ValueError("Pair keys")
            header = dict(suite="push" if push else "load", split=split, method=name)
            row = dict(
                **header,
                active_N=a.mae_N.mean(),
                macro_N=a.mae_N.groupby(level=0).mean().mean(),
                strong_N=a.strong_N.mean(),
                empty_N=z.mae_N.mean(),
                alarm_fraction=z.above_1N.mean(),
                strong_support=a.strong_support.mean(),
                empty_support=z.support.mean(),
                active_lower=int((a.mae_N < ref.mae_N).sum()),
                empty_lower=int((z.mae_N < z0.mae_N).sum()),
            )
            stable = (a.mae_N - ref.mae_N).mean() <= 0.01
            if push:
                x = ("x", "force_x_plus_ref")
                row.update(
                    x_replay_N=z.loc[x, "mae_N"],
                    x_alarm=z.loc[x, "above_1N"],
                    x_z_N=z.loc[x, "vertical_N"],
                    across_N=a.across.mean(),
                    along_bias_N=a.along_bias.mean(),
                )
                row["target"] = bool(
                    stable
                    and row["empty_lower"] >= 4
                    and row["empty_N"] < z0.mae_N.mean()
                    and row["x_replay_N"] < z0.loc[x, "mae_N"]
                    and (a.strong_N - ref.strong_N).mean() <= 0.01
                )
            else:
                heavy = a.loc["500g"].iloc[0]
                control = ref.loc["500g"].iloc[0]
                good = (
                    heavy.abs_strong_bias < control.abs_strong_bias
                    and abs(heavy.strong_bias) < abs(control.strong_bias)
                    and heavy.mae_N < control.mae_N
                )
                row.update(
                    heavy_N=heavy.mae_N,
                    heavy_bias=heavy.strong_bias,
                    heavy_abs_bias=heavy.abs_strong_bias,
                    heavy_read=heavy.carry_N,
                    heavy_carry_MAE=heavy.strong_N,
                    heavy_missing=heavy.missing_N,
                    heavy_open=heavy.open_deficit_N,
                    heavy_support=heavy.strong_support,
                    heavy_early_bias=heavy.initial_bias,
                    heavy_late_bias=heavy.late_bias,
                    heavy_ratio=heavy.mae_N / control.mae_N,
                    target=bool(stable and (z.mae_N - z0.mae_N).mean() <= 0.01 and good),
                    ten_percent=bool(
                        good and stable and (z.mae_N - z0.mae_N).mean() <= 0.01 and heavy.mae_N <= 0.9 * control.mae_N
                    ),
                )
            scores.append(row)
            for reference in ("mechanical", "anchor", "blind", "previous") + (("crossed",) if push else ()):
                change = (z.mae_N - pick(reference, False).mae_N).mean()
                contrasts.append(
                    dict(
                        **header,
                        reference=reference,
                        empty_delta=change,
                        **consistent(a, pick(reference, True), change),
                    )
                )
    return pd.DataFrame(scores), pd.DataFrame(contrasts)


def build(dest: Path, folder: Path) -> None:
    if (folder / "complete").read_text().strip() != digest(folder / "trials.csv"):
        raise ValueError("Incomplete score")
    raw = pd.read_csv(folder / "trials.csv")
    p = pool(raw)
    tab, compare = summary(p)
    by_run = raw[raw.method.str.match("^(adaptive|blind|previous)_[01]$")]
    extended = pd.concat([p, by_run], ignore_index=True)
    tab = summary(extended)[0]
    groups = extended.assign(suite=np.where(extended.fold.isin(FOLDS[:3]), "push", "load"))
    grouped = (
        groups.groupby(["suite", "split", "method", "fold", "active"])
        .agg(
            mae_N=("mae_N", "mean"),
            strong_N=("strong_N", "mean"),
            bias_N=("strong_bias", "mean"),
            trials=("task", "size"),
        )
        .reset_index()
    )
    attr = [
        two_by_two(p, "starter", "gate_only", "vector_only", "adaptive", "starter"),
        two_by_two(p, "mechanical", "gate_prior", "gain_vector", "adaptive", "mechanical"),
    ]
    drop = []
    for _suite, sub in groups.groupby("suite"):
        for fold in sorted(sub.fold.unique()):
            drop.append(
                sub[sub.fold != fold]
                .groupby(["suite", "split", "method", "active"], as_index=False)
                .agg(mae_N=("mae_N", "mean"), strong_N=("strong_N", "mean"), trials=("task", "size"))
                .assign(omit=fold)
            )
    dest.mkdir(exist_ok=False, parents=True)
    for name, t in dict(
        summary=tab, paired=compare, groups=grouped, omissions=pd.concat(drop), effects=pd.concat(attr), pooled=p
    ).items():
        t.to_csv(dest / f"{name}.csv", index=False, float_format="%.10g")
    for name in ["reference", "calibration"]:
        (dest / f"{name}.csv").write_bytes((folder / f"{name}.csv").read_bytes())
    for push in (True, False):
        sub = raw[raw.fold.isin(FOLDS[:3]) == push]
        sub.to_csv(dest / ("push.csv" if push else "load.csv"), index=False, float_format="%.10g")
    print(tab[tab.method == "adaptive"].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scores", type=Path)
    ap.add_argument("destination", type=Path)
    args = ap.parse_args()
    build(args.destination, args.scores)
