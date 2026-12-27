"""Check the Flight Club 2018 geometry and starts with MuJoCo, without weights or games.

    python arena/verify_flight2018.py
"""
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "humanoid"))
import navigate
import terrain
from match import APART


def verify(path):
    model = mujoco.MjSpec.from_file(str(path)).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    parts, tubes = terrain.arena(model)
    bounds = terrain.extent(model)
    values = json.loads((HERE / "measure" / "flight2018_readings.fit.json").read_text())["values"]
    expected = (values["floor.width"] / 2, values["floor.depth"] / 2)
    # terrain.extent rounds the line coordinates to millimetres.
    assert np.allclose(bounds, expected, rtol=0, atol=.00051), (bounds, expected)
    assert model.geom("floor").type == mujoco.mjtGeom.mjGEOM_PLANE
    for side, direction in (("east", (1, 0)), ("west", (-1, 0)), ("north", (0, 1)), ("south", (0, -1))):
        line = model.geom("line_" + side)
        assert np.allclose(line.pos[:2], np.multiply(expected, direction), rtol=0, atol=1e-5), side
        assert line.group == 2 and not line.contype and not line.conaffinity
    walls = {name for name in parts if name.startswith("wall_")}
    assert walls == ({"wall_n", "wall_s", "wall_e", "wall_w"} if path.stem.endswith("_walls") else set())
    for name, (low, high) in parts.items():
        if name in tubes:
            a, b, radius = tubes[name]
            low, high = np.minimum(a, b) - radius, np.maximum(a, b) + radius
        assert model.geom(name).group == 0 and low[2] >= -1e-5, name
        if name in walls:
            axis = 0 if name in ("wall_e", "wall_w") else 1
            assert math.isclose(max(low[axis], -high[axis]), bounds[axis] + 1, abs_tol=.001), name
        else:
            assert np.all(np.maximum(high[:2], -low[:2]) <= np.array(bounds) + .001), name

    # Static world geoms do not collide with one another. Explicitly follow
    # contacts from the floor to catch whole assemblies suspended in mid-air.
    connected = {model.geom("floor").id}
    pending = {model.geom(name).id for name in parts}
    while pending:
        touching = {a for a in pending if any(mujoco.mj_geomDistance(model, data, a, b, .01, None) <= .0001
                                              for b in connected)}
        assert touching, [model.geom(a).name for a in pending]
        connected, pending = touching, pending - touching

    # The start filter in game.py, with no learned crossings.
    floor = navigate.ArenaMap(parts, tubes=tubes, bounds=bounds, radius=.30)
    (chaser,) = terrain.sites(model, "spawn_chaser")
    starts = terrain.sites(model, "evader_start_")
    assert len(set(starts)) == len(starts) == 8
    distance = floor.reach(*chaser[:2])
    for x, y, z in [chaser] + starts:
        assert z == 0 and floor.room_at(x, y) > .5, (x, y, z)
        cell = floor.index(x, y)
        assert math.dist(floor.point(cell), (x, y)) < .1
        if (x, y, z) in starts:
            assert APART <= distance[cell] < np.inf, (x, y)
    print(f"{path.name} passes with {len(parts)} supported solids and {len(starts)} reachable starts")


if __name__ == "__main__":
    for filename in ("flight2018.xml", "flight2018_walls.xml"):
        verify(HERE / filename)
