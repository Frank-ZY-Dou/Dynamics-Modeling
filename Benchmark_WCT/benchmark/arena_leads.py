"""Do arenas ask for different things, or is it luck which cerebellum comes first in one of them?

    python benchmark/arena_leads.py

The cerebellums have played their league twice in every arena, from the board's 8 starts and from 16 others.  This counts
in how many arenas the same one comes first both times, and how often that would happen if arenas did not matter: then
every cerebellum would be worth the same in all of them, its mean, and what an arena shows beyond that would be the luck of
its starts.  That luck is drawn from the spread between the starts, all cerebellums together, 20,000 times.
It reads the records only (records/cerebellum_league.json, records/fresh_starts.json).
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 30.0


def free(outcome, seconds):
    """How long the evader stayed free: the whole time unless it was tagged or fell."""
    return seconds if outcome in ("tag", "evader fell") else LIMIT


def games(root):
    """Two leagues: {arena: [(chaser, evader, start, seconds free)]} from the board's starts and from the others."""
    board = json.loads((root / "records/cerebellum_league.json").read_text())
    other = json.loads((root / "records/fresh_starts.json").read_text())

    def bare(name):
        return name.removeprefix("rules-on-")

    return ({a: [(c, e, s, free(how, t)) for c, e, s, how, t in played] for a, played in board.items()},
            {a: [(bare(g["chaser"]), bare(g["evader"]), g["seed"], free(g["outcome"], g["seconds"]))
                 for g in other[f"fresh_{a}"]] for a in board})


def margins(played, names):
    """Cerebellums x starts: how much longer one stays free than its opponents do from it, over all of them."""
    seeds = sorted({g[2] for g in played})
    table = np.zeros((len(names), len(seeds)))
    for chaser, evader, seed, seconds in played:
        table[names.index(evader), seeds.index(seed)] += seconds
        table[names.index(chaser), seeds.index(seed)] -= seconds
    return table / (len(names) - 1)


def compare(root=ROOT, draws=20000):
    leagues = games(root)
    arenas = list(leagues[0])
    names = sorted({g[0] for g in leagues[0][arenas[0]]})
    tables = [[margins(league[a], names) for a in arenas] for league in leagues]
    means = [np.array([t.mean(1) for t in league]) for league in tables]              # arenas x cerebellums
    first = [m.argmax(1) for m in means]
    same = int((first[0] == first[1]).sum())
    size = [league[0].shape[1] for league in tables]
    worth = (means[0].mean(0) * size[0] + means[1].mean(0) * size[1]) / sum(size)     # the same in every arena
    luck, again = np.random.default_rng(0), []
    for _ in range(draws):
        drawn = []
        for league, n in zip(tables, size):
            shown = [worth + ((t - t.mean(1, keepdims=True)) * (n / (n - 1)) ** 0.5)[:, luck.integers(n, size=n)].mean(1) for t in league]
            drawn.append(np.array(shown).argmax(1))
        again.append(int((drawn[0] == drawn[1]).sum()))
    again = np.array(again)
    own = [m - m.mean(0) for m in means]                                              # what an arena adds or takes
    return {"arenas": len(arenas), "same": same, "by_chance": round(float(again.mean()), 1), "p": round(float((again >= same).mean()), 4),
            "own": round(float(np.corrcoef(own[0].ravel(), own[1].ravel())[0, 1]), 2),
            "leaders": {a: (names[first[0][i]], names[first[1][i]]) for i, a in enumerate(arenas)}}


def main():
    told = compare()
    for arena, (one, two) in told["leaders"].items():
        print(f"{arena:12s} {one:18s} {'again' if one == two else 'then ' + two}")
    print(f"The same one comes first both times in {told['same']} of {told['arenas']} arenas; if arenas did not matter, in "
          f"{told['by_chance']} (p = {told['p']}).  What an arena adds or takes agrees between the two with r = {told['own']}.")


if __name__ == "__main__":
    main()
