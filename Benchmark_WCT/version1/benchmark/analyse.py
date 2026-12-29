#!/usr/bin/env python3
"""What a match says, and how sure one can be (standard library only, about a second).

    python3 llm_match/analyse.py FOLDER [FOLDER ...] [--rules GAMES.json]

FOLDER: folders of jobs of llm_match or llm_pilot; a game finished in several of them counts once.  --rules: the games of the
fixed rules on the same seeds (.json of humanoid/game.py or caltech_g1/chase.py), shown beside them.

Three tables: every player in both roles, every pair on the same seeds, and the answers.  Intervals are Wilson's for 95 %.
Games that ended in a fall are left out of the shares of tags and counted apart: a fall says little about the player.
The sign test asks whether A chasing B tags on more seeds than B chasing A, only over the seeds where the two differ.

"Do the players differ at all?" is asked by an exact test.  If who plays made no difference, the players' names could be
swapped round within any seed without changing how likely the results are.  So every way of swapping them (6 a seed for
three players) is tried, and p is the share of them in which the players' scores lie at least as far apart as they really
do (the sum of their squares, the total being fixed).  A win is a tag for the chaser and an escape for the evader.
"""
import argparse
import collections
import itertools
import json
import math
import statistics as st
from pathlib import Path

ORDER = ("haiku", "sonnet", "opus", "gpt")


def load(folders):
    games = {}
    for folder in folders:
        for f in sorted(Path(folder).glob("g*.result.json")):
            r = json.loads(f.read_text())
            calls = Path(str(f).replace(".result.json", ".calls.jsonl"))
            if "summary" not in r:
                continue
            if calls.exists() and any(json.loads(line)["did"].startswith("failed:") for line in open(calls)):
                print(f"not counted, a failed trial was taken for an answer: {f.name}")
                continue
            seen = [json.loads(line)["observation"] for line in open(str(f).replace(".result.json", ".decisions.jsonl"))
                    if '"player": "chaser"' in line]
            gaps = [math.dist((o["me"]["x"], o["me"]["y"]), (o["other"]["x"], o["other"]["y"])) for o in seen]
            r["gap"], r["near"] = min(gaps), 0.5 * sum(g < 2.0 for g in gaps)
            games[r["chaser"], r["evader"], int(r["seed"])] = r
    return games


def tag(r):
    return r["summary"]["outcome"] == "tag"


def fell(r):
    return r["summary"]["outcome"].endswith("fell")


def share(k, n):
    """'k/n (low-high %)' with Wilson's interval."""
    if not n:
        return "–"
    z, p = 1.96, k / n
    middle = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{k}/{n} ({100 * max(0.0, middle - half):.0f}–{100 * min(1.0, middle + half):.0f} %)"


def exchange(games, names, points):
    """(the players' scores, p) of the exact test above; points(result) -> (the chaser's, the evader's).  Only seeds with
    every pairing count."""
    pairs = list(itertools.permutations(names, 2))
    seeds = sorted({k[2] for k in games if all((a, b, k[2]) in games for a, b in pairs)})
    spread = lambda score: sum(v * v for v in score)
    states, real = {(0,) * len(names): 1}, [0] * len(names)
    for seed in seeds:
        steps = []
        for order in itertools.permutations(range(len(names))):          # player i plays as player order[i]
            gain = [0] * len(names)
            for a, b in pairs:
                c, e = points(games[a, b, seed])
                gain[order[names.index(a)]] += c
                gain[order[names.index(b)]] += e
            steps.append(gain)
        real = [x + y for x, y in zip(real, steps[0])]                    # the first order leaves the names as they are
        after = collections.Counter()
        for state, count in states.items():
            for gain in steps:
                after[tuple(x + y for x, y in zip(state, gain))] += count
        states = after
    total = sum(states.values())
    return real, sum(count for state, count in states.items() if spread(state) >= spread(real)) / total, len(seeds)


def middle(values, digits=1):
    values = list(values)
    return f"{st.median(values):.{digits}f}" if values else "–"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--rules")
    args = parser.parse_args()
    games = load(args.folders)
    rows = list(games.values())
    names = sorted({n for key in games for n in key[:2]}, key=lambda n: (ORDER.index(n) if n in ORDER else 9, n))
    ends = collections.Counter(r["summary"]["outcome"] for r in rows)
    print(f"{len(rows)} games: " + ", ".join(f"{v} {k}" for k, v in ends.most_common()))
    print("\n| player | as chaser: tags | median tag s | closest m (median) | as evader: not tagged | closest m (median) | own falls | "
          "invalid answers | starts tried again | s per answer |\n|---|---|---|---|---|---|---|---|---|---|")
    for n in names:
        c, e = [r for r in rows if r["chaser"] == n], [r for r in rows if r["evader"] == n]
        cc, ee = [r for r in c if not fell(r)], [r for r in e if not fell(r)]
        falls = sum(r["summary"]["outcome"] == "chaser fell" for r in c) + sum(r["summary"]["outcome"] == "evader fell" for r in e)
        invalid = sum(r["summary"]["invalid"]["chaser"] for r in c) + sum(r["summary"]["invalid"]["evader"] for r in e)
        mine = [r["trials"][role] for role, some in (("chaser", c), ("evader", e)) for r in some if role in r["trials"]]
        failed = sum(t["not_answered"] for t in mine)
        print(f"| {n} | {share(sum(map(tag, cc)), len(cc))} | {middle(r['summary']['seconds'] for r in cc if tag(r))} | "
              f"{middle(r['gap'] for r in cc)} | {share(sum(not tag(r) for r in ee), len(ee))} | {middle(r['gap'] for r in ee)} | {falls} | "
              f"{invalid} | {failed} | {middle(t['median_seconds'] for t in mine if t['median_seconds'])} |")
    print("\n| pair (same seeds) | seeds | A tags B | B tags A | only A | only B | sign test p | closest m: A chasing / B chasing |\n"
          "|---|---|---|---|---|---|---|---|")
    for a, b in itertools.combinations(names, 2):
        seeds = sorted(k[2] for k in games if k[:2] == (a, b) and (b, a, k[2]) in games)
        if not seeds:
            continue
        ab, ba = [games[a, b, s] for s in seeds], [games[b, a, s] for s in seeds]
        one, two = sum(tag(x) and not tag(y) for x, y in zip(ab, ba)), sum(tag(y) and not tag(x) for x, y in zip(ab, ba))
        n = one + two
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(one, two) + 1)) / 2 ** n) if n else 1.0
        print(f"| A = {a}, B = {b} | {len(seeds)} | {sum(map(tag, ab))} | {sum(map(tag, ba))} | {one} | {two} | {p:.2f} | "
              f"{middle(r['gap'] for r in ab)} / {middle(r['gap'] for r in ba)} |")
    print()
    for what, points in (("wins (tags as chaser and escapes as evader)", lambda r: (0, 0) if fell(r) else (int(tag(r)), int(not tag(r)))),
                         ("tags as chaser", lambda r: (int(tag(r)), 0)),
                         ("escapes as evader", lambda r: (0, int(not tag(r) and not fell(r))))):
        score, p, count = exchange(games, names, points)
        print(f"Do the players differ in {what}? " + ", ".join(f"{n} {v}" for n, v in zip(names, score))
              + f" over {count} complete seeds; exact test p = {p:.3f}")
    if args.rules:
        fixed = {r["seed"]: r for r in json.loads(Path(args.rules).read_text()) if "error" not in r}
        seeds = sorted({k[2] for k in games} & set(fixed))
        print(f"\nFixed rules on both sides, the same seeds: {sum(fixed[s]['outcome'] == 'tag' for s in seeds)} tags in {len(seeds)}: "
              + ", ".join(f"{s}: {fixed[s]['outcome']} {fixed[s]['seconds']:.1f} s" for s in seeds))
        print("Tags by seed, all pairings of the models: "
              + ", ".join(f"{s}: {sum(tag(r) for k, r in games.items() if k[2] == s)}/{sum(k[2] == s for k in games)}" for s in seeds))
    use = collections.defaultdict(collections.Counter)
    for r in rows:
        for t in r["trials"].values():
            use[f"{t['model']} at {t['effort']}"].update({**{k: v or 0 for k, v in t["usage"].items()}, "answers": t["answered"]})
    print("\n| model | answers | output tokens per answer (thinking) |\n|---|---|---|")
    for model, u in sorted(use.items()):
        n = max(u["answers"], 1)
        print(f"| {model} | {u['answers']} | {u['output_tokens'] / n:.0f} ({u['thinking_tokens'] / n:.0f}) |")


if __name__ == "__main__":
    main()
