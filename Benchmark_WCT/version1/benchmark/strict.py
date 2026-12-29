#!/usr/bin/env python3
"""The recorded games under two rules of World Chase Tag that this benchmark does not judge by.

    python benchmark/strict.py             look at every recorded game and write records/strict.json
    python benchmark/strict.py --check     exit 1 if records/strict.json is not what the records give

World Chase Tag ends a chase when an athlete touches the floor beyond the line (rulebook 1.6.4), and a tag is made with a
hand (2.1).  Here a robot may step over the line, up to the wall 1 m behind it, and a touch with any part of the body is
a tag: these policies place their feet too roughly for the one and do not reach out for the other.  How much hangs on
that?  For every recorded game this script finds, in its states (25 a second), when each robot first touched the floor
beyond the line, and takes from its result whether the tag was made with an arm:

    out        {"chaser": seconds or null, "evader": seconds or null}
    arm        true or false for a tag, null without one
    otherwise  whether the line would have changed who won: the robot that is out first loses the chase, as there

Games with a stand-in for a person are not in it, nor are those from starts that the board does not use (records/exam_fresh).  Needs MuJoCo; a minute or two."""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(HERE.parent / "humanoid")]
import scoring                                                                              # noqa: E402

FILE = ROOT / "records" / "strict.json"


def judged(folder):
    """label -> {out, arm, otherwise} of a folder of recorded games."""
    import mujoco
    import numpy as np
    import svm
    import terrain
    model = mujoco.MjModel.from_binary_path(str(folder / "wct.mjb"))
    data, floor, bounds = mujoco.MjData(model), model.geom("floor").id, terrain.extent(model)
    group = {svm.FIRST_ROBOT_GROUP: "chaser", svm.FIRST_ROBOT_GROUP + 1: "evader"}
    line, games = [b + 0.05 for b in bounds], {}                                            # its outer edge, as in humanoid/game.py
    for path in sorted(folder.glob("g*.result.json")):
        record = json.loads(path.read_text())
        with np.load(str(path).replace(".result.json", ".npz")) as f:
            states, fps, out = f["qpos"].astype(float), int(f["fps"]), {"chaser": None, "evader": None}
        for k, state in enumerate(states):
            data.qpos[:] = state
            mujoco.mj_fwdPosition(model, data)
            for c in range(data.ncon):
                a, b = data.contact.geom[c]
                if floor in (a, b):
                    who = group.get(int(model.geom_group[b if a == floor else a]))
                    if who and out[who] is None and (abs(data.contact.pos[c][0]) > line[0] or abs(data.contact.pos[c][1]) > line[1]):
                        out[who] = round((k + 1) / fps, 2)
            if None not in out.values():
                break
        end, now = scoring.outcome(record)[0], scoring.caught(record)
        first = min((t, who) for who, t in out.items() if t is not None) if any(t is not None for t in out.values()) else None
        games[path.name.removesuffix(".result.json")] = {"out": out, "arm": (not record["summary"]["body_tag"]) if end == "tag" else None,
                                                         "otherwise": first is not None and (first[1] == "evader") != now}
    return games


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    folders = sorted((p.parent for pattern in ("*/wct.mjb", "pairs/*/wct.mjb") for p in (ROOT / "records").glob(pattern)), key=lambda f: f.name)
    made = {f.name: judged(f) for f in folders}
    text = "{\n" + ",\n".join(f" {json.dumps(name)}: {{\n" + ",\n".join(f"  {json.dumps(label)}: {json.dumps(g)}" for label, g in games.items()) + "\n }"
                              for name, games in made.items()) + "\n}\n"
    for name, games in made.items():
        tags = [g["arm"] for g in games.values() if g["arm"] is not None]
        print(f"{name}: {len(games)} games; out at least once: chaser in {sum(g['out']['chaser'] is not None for g in games.values())}, evader in "
              f"{sum(g['out']['evader'] is not None for g in games.values())}; the line would change {sum(g['otherwise'] for g in games.values())}; "
              f"tags with an arm {sum(tags)} of {len(tags)}")
    if args.check:
        same = FILE.exists() and FILE.read_text() == text
        print("records/strict.json is what the records give" if same else "records/strict.json is out of date: run benchmark/strict.py")
        return 0 if same else 1
    FILE.write_text(text)
    print(f"wrote {FILE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
