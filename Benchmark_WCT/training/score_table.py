#!/usr/bin/env python3
"""Results of `svm eval` side by side: clips whose obstacles were all crossed, the robot on its feet at the end.

    python training/score_table.py LABEL=FILE.json [LABEL=FILE.json ...]

Standard library only.  Clips without obstacles are left out."""
import json
import sys


def main():
    columns, groups = [], {}
    for argument in sys.argv[1:]:
        label, _, path = argument.partition("=")
        with open(path) as file:
            clips = json.load(file)["per_clip"]
        columns.append(label)
        for name, clip in clips.items():
            if clip.get("obstacles", 0) > 0:
                good = clip["crossed"] == clip["obstacles"] and not clip.get("lost", clip["failed"])
                for group in (name.split("__")[0], "all"):
                    groups.setdefault(group, {}).setdefault(label, []).append(good)
    print(f"  {'group':<18}" + "".join(f"{c:>18}" for c in columns))
    for group in sorted(groups, key=lambda g: (g == "all", g)):
        cells = [groups[group].get(c) for c in columns]
        print(f"  {group:<18}" + "".join(f"{f'{sum(c)}/{len(c)}' if c else '-':>18}" for c in cells))
    return 0


if __name__ == "__main__":
    sys.exit(main())
