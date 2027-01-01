"""Read the public hand-tag trials. No controllers, simulator or network required."""

from collections import Counter
from pathlib import Path
import argparse
import csv
import numpy as np

GROUPS = [
    ("quad12", "wct2021", "wct2017", "wct2016", "meetup13", "wct2015"),
    tuple(f"map_{i}" for i in range(151, 157)),
    tuple(f"map_{i}" for i in (241, 242, 243, 351, 352, 353)),
]
OUTCOMES = ("tag", "evaded", "chaser fell", "evader fell", "chaser out", "evader out")
ROOT = Path(__file__).resolve().parents[1]


def read(path):
    trials = {}
    positions = {}
    with path.open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            arena, seed = r["arena"], int(r["seed"])
            hand, ms = r["hand"], 1000 * float(r["timestep_s"])
            assert (r["chaser"], r["evader"]) in [("rules", "search"), ("search", "rules")]
            p = (float(r["start_x"]), float(r["start_y"]))
            assert positions.setdefault((arena, seed), p) == p
            k = (arena, seed, r["chaser"], hand, ms)
            assert k not in trials and r["outcome"] in OUTCOMES
            assert r["controller"] == ("platforms-crawl" if arena in GROUPS[2] else "platforms")
            assert 0 <= float(r["seconds"]) <= 30
            first = r["first_active_s"]
            assert bool(first) == bool(r["first_chaser"]) == bool(r["first_evader"])
            tagged = r["outcome"] == "tag"
            assert tagged == bool(r["tag_chaser"]) == bool(r["tag_evader"])
            if tagged:
                assert first and 0 <= float(first) <= float(r["seconds"])
                assert r["tag_evader"].startswith("evader/")
                if hand == "wuji":
                    assert r["tag_chaser"].startswith(("chaser/whl_l_", "chaser/whr_r_")) and not r[
                        "tag_chaser"
                    ].endswith("_mount")
                else:
                    assert r["tag_chaser"] in (
                        "chaser/right_wrist_yaw_link",
                        "chaser/left_wrist_yaw_link",
                    )
            trials[k] = r
    expected = {
        (a, i, b, h, t)
        for group in GROUPS
        for a in group
        for i in range(87100, 87104)
        for b in ["rules", "search"]
        for h in (["stock", "wuji", "proxy"] if group == GROUPS[1] else ["stock", "wuji"])
        for t in [1, 2]
    }
    if set(trials) != expected:
        raise ValueError("Trial keys differ from the study design")
    for group in GROUPS:
        for arena in group:
            assert len({positions[arena, s] for s in range(87100, 87104)}) == 4
    return trials


def interval(differences):
    # Resample entire arenas within each group, retaining all paired starts.
    rng = np.random.default_rng(87100)
    draws = np.concatenate(
        [a[rng.integers(0, 6, size=(20000, 6))] for a in np.split(differences, len(differences) // 6)],
        axis=1,
    )
    low, high = np.percentile(draws.mean(1) * 100, [2.5, 97.5])
    return f"{differences.mean() * 100:+.2f} pp [{low:+.2f}, {high:+.2f}]"


def report(rows):
    print("step  hand  group  n  any  delayed  " + "  ".join(OUTCOMES))
    scores = {}
    for ms in [2, 1]:
        for hand in ["stock", "wuji", "proxy"]:
            tags = []
            all_first = []
            for group, name in zip(GROUPS, ["venues", "terraces", "passages"]):
                if hand == "proxy" and name != "terraces":
                    continue
                games = [
                    rows[a, i, b, hand, ms]
                    for a in group
                    for i in range(87100, 87104)
                    for b in ("rules", "search")
                ]
                counts = Counter(r["outcome"] for r in games)
                first = [int(bool(r["first_active_s"])) for r in games]
                delayed = sum(
                    r["outcome"] == "tag" and float(r["first_active_s"]) < float(r["seconds"])
                    for r in games
                )
                print(ms, hand, name, len(games), sum(first), delayed, *(counts[o] for o in OUTCOMES))
                tags.extend(int(r["outcome"] == "tag") for r in games)
                all_first.extend(first)
            scores[hand, ms] = np.array(tags).reshape(-1, 8)
            if hand == "wuji":
                print("Hand minus any", interval((np.array(tags) - all_first).reshape(-1, 8).mean(1)))
        w, s = scores["wuji", ms], scores["stock", ms]
        print(
            "WUJI minus stock", interval((w - s).mean(1)), "on new courses", interval((w - s)[6:].mean(1))
        )
        print("Only stock", int((s > w).sum()), "only WUJI", int((w > s).sum()))
    for h in ["stock", "wuji", "proxy"]:
        print(
            "Changes in tag status with simulation step",
            h,
            int((scores[h, 2] != scores[h, 1]).sum()),
            "of",
            scores[h, 2].size,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=ROOT / "data" / "hand_tags" / "trials.csv")
    if not __debug__:
        parser.error("Run without -O so the consistency checks are active.")
    report(read(parser.parse_args().csv))
