#!/usr/bin/env python3
"""A quick film of a recorded game, on the CPU: python benchmark/film.py FOLDER LABEL [LABEL ...] [--out DIR]

FOLDER holds recorded games (records/match1_wct_arena, or the --out of play.py) and the model they were played in,
wct.mjb; LABEL is a game in it, such as g34_sonnet_vs_opus_seed5.  Writes DIR/LABEL.mp4 (1280 x 720, every pixel a
ray cast by MuJoCo) and LABEL.png, a sheet of twelve frames, with the players' names, their speeds, the gap, the
point each named and the result.  Needs no GPU and no Blender; render/ makes the photographic film.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "humanoid"))
import render  # noqa: E402

NAMES = {"haiku": "Haiku 5.5", "sonnet": "Sonnet 5.5", "opus": "Opus 5.5", "gpt": "GPT-6 Astra", "rules": "fixed rules",
         "qwen38": "Qwen3.8-27B", "qwen4": "Qwen4-35B-A3B"}
TITLES = {"wct_quad_walls": "WCT arena", "wct_quad": "WCT arena", "kabaddi_court_walls": "Kabaddi court", "khokho_court_walls": "Kho-kho field",
          "parkour_park_walls": "Parkour park", "wct_quad8_walls": "WCT 8 m arena", "wct_quad8": "WCT 8 m arena",
          "wct_quad_v4_walls": "WCT arena", "wct_quad_v4": "WCT arena", "wct_2017_walls": "WCT 2 arena, 2017", "wct_2017": "WCT 2 arena, 2017",
          "wct_2016_walls": "WCT arena, 2016", "wct_2016": "WCT arena, 2016", "wct_2021_walls": "WCT Backyard, 2021",
          "wct_2021": "WCT Backyard, 2021",
          "flight2018_walls": "Blacklist Flight Club, 2018", "flight2018": "Blacklist Flight Club, 2018",
          "wct_2015_walls": "Chainstore, 2015", "wct_2015": "Chainstore, 2015",
          "wct_meetup13_walls": "Meetup 13, 2016", "wct_meetup13": "Meetup 13, 2016",
          "wct_2026_walls": "WCT 7 Quad, 2026", "wct_2026": "WCT 7 Quad, 2026", "rmua_2022_walls": "RoboMaster 2022 Battlefield", "rmua_2022": "RoboMaster 2022 Battlefield"}


def caption_of(folder, label):
    r = json.loads((folder / f"{label}.result.json").read_text())
    s, goals = r["summary"], []
    for line in open(folder / f"{label}.decisions.jsonl"):
        d = json.loads(line)
        go = d["answer"].get("go") if isinstance(d["answer"], dict) and d["valid"] else None
        goals.append((d["observation"]["time"], d["player"], None if go is None else (float(go[0]), float(go[1]))))
    words = {"tag": f"TAG at {s['seconds']:.1f} s", "evaded": f"EVADED: {s['seconds']:g} s without a touch"}
    return {"names": {role: NAMES.get(r[role], r[role]) for role in ("chaser", "evader")}, "goals": goals,
            "end": (s["seconds"], words.get(s["outcome"], f"{s['outcome']} at {s['seconds']:.1f} s")),
            "title": f"{TITLES.get(r.get('arena', 'wct_quad_walls'), r.get('arena'))}, seed {r['seed']}"}


def view_of(model):
    """The film's viewpoint for the arena of a compiled model: render.py's own for the 12 m square (None), the same
    one moved back for a larger area, so that the whole of it is in the picture."""
    import mujoco
    import terrain
    half_x, half_y = terrain.extent(mujoco.MjModel.from_binary_path(str(model)))
    if (half_x, half_y) == (terrain.AREA, terrain.AREA):
        return None
    scale = max(half_x, half_y) / terrain.AREA
    return {"eye": (0.0, -13.5 * scale, 10.5 * scale), "target": (0.0, -0.4 * scale, 0.2), "fovy": 43.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("labels", nargs="+")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, help="where the films go (default: runs/films)")
    args = parser.parse_args()
    model, out = args.folder / "wct.mjb", args.out or HERE.parent.parent / "runs" / "films"
    out.mkdir(parents=True, exist_ok=True)
    if not model.exists():
        raise SystemExit(f"no {model}: play.py writes it with the games; for older games copy records/match1_wct_arena/wct.mjb, "
                         "the same arena and robots")
    for label in args.labels:
        states = np.load(args.folder / f"{label}.npz")["qpos"].astype(np.float64)
        render.film(model, states, out / label, view=view_of(model), workers=args.workers, info=caption_of(args.folder, label))
    return 0


if __name__ == "__main__":
    sys.exit(main())
