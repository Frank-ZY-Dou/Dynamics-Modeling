#!/usr/bin/env python3
"""Does the order on the human scale hang on how its games are counted?

    python benchmark/countings.py [FOLDER]           default: records/human_scale

benchmark/human_scale.py counts games won and lets a step of the opponent's speed count by its width.  Both are choices.
This prints the same games counted in four ways, each set between the stand-in that never moves (0 %) and the one at
full pace (100 %):

    won, by speed       as published
    clock, by speed     the share of the 30 s in place of won or lost: how soon the chaser caught, how long the evader stayed free
    won, evenly         every one of the opponent's speeds counts the same
    clock, evenly       both

Only entrants that have played the whole field.  Needs numpy."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scoring                                                                              # noqa: E402

ROLES, STILL, BEST = ("chaser", "evader"), "person_on_human-000", "person_on_human-400"


def field(folder, name, arenas, kind):
    """share[role, arena, start, speed] of what an entrant got out of every game."""
    out = []
    for arena in arenas:
        games = json.loads((folder / arena / f"{name}.json").read_text())["games"]
        paces, starts = sorted({g["pace"] for g in games}), sorted({g["seed"] for g in games})
        got = np.full((len(ROLES), len(starts), len(paces)), np.nan)
        for g in games:
            free = scoring.free(g) / scoring.LIMIT if kind == "clock" else float(not scoring.caught(g))
            if kind == "won" and scoring.outcome(g)[0].endswith("fell"):
                free = float(g["role"] == "chaser")                                         # the entrant's own fall loses
            got[ROLES.index(g["role"]), starts.index(g["seed"]), paces.index(g["pace"])] = 1 - free if g["role"] == "chaser" else free
        out.append(got)
    return np.stack(out, axis=1), np.array(paces)


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "records" / "human_scale"
    arenas = sorted(p.name for p in folder.iterdir() if p.is_dir())
    names = [n for n in sorted({p.stem for a in arenas for p in (folder / a).glob("*.json")}) if all((folder / a / f"{n}.json").is_file() for a in arenas)]
    made, rng = {}, np.random.default_rng(0)
    for kind in ("won", "clock"):
        data = {n: field(folder, n, arenas, kind) for n in names}
        paces, starts = data[STILL][1], data[STILL][0].shape[2]
        picks = np.concatenate([np.arange(starts)[None, None].repeat(len(arenas), 1), rng.integers(0, starts, (2000, len(arenas), starts))])
        for way in ("by speed", "evenly"):
            weight = np.gradient(paces) if way == "by speed" else np.ones(len(paces))
            if way == "by speed":
                weight = np.concatenate([[0], np.diff(paces)]) / 2 + np.concatenate([np.diff(paces), [0]]) / 2       # the area by trapezoids
            value = lambda n: np.stack([(np.stack([data[n][0][:, a][:, p[a]] for a in range(len(arenas))]).mean(axis=(0, 2)) * weight).sum(-1) for p in picks])
            low, high = value(STILL), value(BEST)
            made[f"{kind}, {way}"] = {n: (100 * (value(n) - low) / (high - low)).mean(axis=1) for n in names if n not in (STILL, BEST)}
    ways = list(made)
    first = sorted(made[ways[0]], key=lambda n: -made[ways[0]][n][0])
    print("| entrant | " + " | ".join(ways) + " |\n|---" + "|---" * len(ways) + "|")
    for n in first:
        cells = [f"{made[w][n][0]:.1f} % ({np.percentile(made[w][n][1:], 2.5):.1f} to {np.percentile(made[w][n][1:], 97.5):.1f})" for w in ways]
        print(f"| {n} | " + " | ".join(cells) + " |")
    same = [w for w in ways if sorted(made[w], key=lambda n: -made[w][n][0]) == first]
    print(f"\nThe order is the same in {len(same)} of {len(ways)} ways.")


if __name__ == "__main__":
    main()
