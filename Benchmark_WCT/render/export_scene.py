#!/usr/bin/env python3
"""Turn a recorded chase into what the renderer needs.

    python render/export_scene.py --states GAME.npz --decisions GAME.decisions.jsonl --result GAME.result.json \
                                  --model WORLD.mjb --out scene/ [--g1 path/to/g1.xml]

Everything is read from the recording and from the model it was simulated in; nothing is drawn by hand:

  scene/poses.npz    position and orientation of every link of both robots, one row per recorded state (25 a second)
  scene/scene.json   every part of the arena (kind, size, place, material), the boundary walls, the numbers shown on
                     screen (time, gap, speeds), the points the two players named, and the result
  scene/shells.npz   with --g1: the visual shells of the Unitree G1 in their link frames, from the MJCF of a package that
                     carries them (for example mjlab or MuJoCo Menagerie).  Not part of this repository

The recorded robot is made of capsules, which is all that the simulation needs.  The shells belong to the same robot: the
script fails unless every link frame and every joint of the shell model equals that of the recorded one.
"""
import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np

ROBOTS = ("chaser", "evader")
SPEED_OVER = 0.4                       # seconds over which a speed on screen is measured


def links_of(model, robot):
    return [b for b in range(model.nbody) if model.body(b).name.startswith(robot + "/")]


def poses(model, states):
    """(states, robots, links, 7): position and quaternion (w, x, y, z) of every link, by forward kinematics."""
    data, links = mujoco.MjData(model), {r: links_of(model, r) for r in ROBOTS}
    names = [model.body(b).name.split("/", 1)[1] for b in links[ROBOTS[0]]]
    assert names == [model.body(b).name.split("/", 1)[1] for b in links[ROBOTS[1]]], "the two robots differ"
    out = np.zeros((len(states), len(ROBOTS), len(names), 7))
    for k, state in enumerate(states):
        data.qpos[:] = state
        mujoco.mj_kinematics(model, data)
        for r, robot in enumerate(ROBOTS):
            out[k, r, :, :3], out[k, r, :, 3:] = data.xpos[links[robot]], data.xquat[links[robot]]
    # A quaternion and its negative are the same turn; keep neighbours on the same side so that motion blur is right.
    for k in range(1, len(out)):
        flip = (out[k, ..., 3:] * out[k - 1, ..., 3:]).sum(axis=-1) < 0.0
        out[k, ..., 3:][flip] *= -1.0
    return names, out


def arena_parts(model):
    """Every static part that is drawn: boxes, capsules, balls and discs with size (half lengths; a ball's radius; a
    disc's radius and half its height), centre, rotation matrix, material and structure.  A solid part that its arena
    makes invisible (alpha 0 and no material) is left out, the boundary walls excepted: such an arena draws the same
    thing with a part of its own (the panels of arena/parkour_park.xml)."""
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    kinds = {mujoco.mjtGeom.mjGEOM_BOX: "box", mujoco.mjtGeom.mjGEOM_CAPSULE: "capsule", mujoco.mjtGeom.mjGEOM_SPHERE: "sphere",
             mujoco.mjtGeom.mjGEOM_CYLINDER: "cylinder"}
    parts = []
    for g in range(model.ngeom):
        body = model.body(int(model.geom_bodyid[g])).name
        if "/" in body or int(model.geom_type[g]) not in kinds:
            continue
        name, material = model.geom(g).name, int(model.geom_matid[g])
        if material < 0 and model.geom_rgba[g][3] == 0.0 and not name.startswith("wall_"):
            continue
        painted = material >= 0 and not model.geom_contype[g] and not model.geom_conaffinity[g]      # paint: no collision
        role = ("wall" if name.startswith("wall_") else "mat" if painted and name.startswith("mat_") else
                "line" if name.startswith("line_") or painted else "part")
        parts.append({"name": name, "structure": body, "role": role, "kind": kinds[int(model.geom_type[g])],
                      "size": model.geom_size[g].round(6).tolist(), "at": data.geom_xpos[g].round(6).tolist(),
                      "turn": data.geom_xmat[g].round(8).tolist(),
                      "material": model.mat(material).name if material >= 0 else "",
                      "rgba": model.mat_rgba[material].round(4).tolist() if material >= 0 else None})
    return parts


def half_of(model):
    """Half the length and half the width of the competition area: where its geoms line_east and line_north lie, drawn
    or not (an arena whose floor has no painted line still says where it ends)."""
    def at(name, axis):
        g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        return round(abs(float(model.geom_pos[g][axis])), 3) if g >= 0 else 6.0
    return [at("line_east", 0), at("line_north", 1)]


def on_screen(states, fps):
    """Time, gap and speeds of every state, measured as in the original replay."""
    half, back = states.shape[1] // 2, round(SPEED_OVER * fps)
    place = [states[:, i * half: i * half + 2] for i in range(2)]
    rows = []
    for k in range(len(states)):
        window = min(k + 1, 2 * fps + 1)
        speed = [math.dist(p[k], p[max(k - window + 1, k - back)]) / SPEED_OVER if window > SPEED_OVER * fps else 0.0 for p in place]
        rows.append({"t": round(k / fps, 3), "gap": round(math.dist(place[0][k], place[1][k]), 4), "speed": [round(v, 4) for v in speed],
                     "at": [[round(float(v), 4) for v in p[k]] for p in place]})
    return rows


def shells(path, recorded, names):
    """The visual meshes of a G1 model in link frames.  Fails unless its links and joints equal the recorded robot's."""
    model = mujoco.MjModel.from_xml_path(str(path))
    for name in names:
        mine, theirs = recorded.body(f"{ROBOTS[0]}/{name}").id, model.body(name).id
        if name != names[0]:
            assert np.allclose(recorded.body_pos[mine], model.body_pos[theirs], atol=1e-9), f"{name}: link offset differs"
            q, p = recorded.body_quat[mine], model.body_quat[theirs]
            assert min(np.abs(q - p).max(), np.abs(q + p).max()) < 1e-9, f"{name}: link orientation differs"
    count = 0
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            mine = recorded.joint(f"{ROBOTS[0]}/{model.joint(j).name}").id
            assert np.allclose(recorded.jnt_axis[mine], model.jnt_axis[j]) and np.allclose(recorded.jnt_pos[mine], model.jnt_pos[j])
            count += 1
    out, listing = {}, []
    for g in range(model.ngeom):
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or model.geom_contype[g]:
            continue
        m, rot = int(model.geom_dataid[g]), np.zeros(9)
        mujoco.mju_quat2Mat(rot, model.geom_quat[g])
        v0, vn, f0, fn = (int(a[m]) for a in (model.mesh_vertadr, model.mesh_vertnum, model.mesh_faceadr, model.mesh_facenum))
        vertices = model.mesh_vert[v0: v0 + vn] @ rot.reshape(3, 3).T + model.geom_pos[g]
        i, material = len(listing), int(model.geom_matid[g])
        out[f"v{i}"], out[f"f{i}"] = vertices.astype(np.float32), model.mesh_face[f0: f0 + fn].astype(np.int32)
        listing.append({"mesh": model.mesh(m).name, "link": model.body(int(model.geom_bodyid[g])).name,
                        "material": model.mat(material).name if material >= 0 else ""})
    print(f"shells: {len(listing)} meshes, {sum(len(out[f'f{i}']) for i in range(len(listing)))} triangles; "
          f"{len(names)} links and {count} joints equal the recorded robot's")
    return out, listing


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("states", "decisions", "result", "model", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--g1", help="MJCF of a Unitree G1 with visual meshes")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    recording = np.load(args.states)
    states, fps = recording["qpos"].astype(np.float64), int(recording["fps"])
    model = mujoco.MjModel.from_binary_path(args.model)
    result = json.loads(Path(args.result).read_text())
    names, pose = poses(model, states)
    np.savez_compressed(out / "poses.npz", poses=pose.astype(np.float32), links=np.array(names), robots=np.array(ROBOTS), fps=fps)
    named = []
    for line in open(args.decisions):
        d = json.loads(line)
        go = d["answer"].get("go") if isinstance(d["answer"], dict) and d["valid"] else None
        named.append({"t": d["observation"]["time"], "robot": d["player"], "point": None if go is None else [float(go[0]), float(go[1])]})
    scene = {"fps": fps, "states": len(states), "players": {r: result[r] for r in ROBOTS}, "seed": result["seed"],
             "outcome": result["summary"]["outcome"], "seconds": result["summary"]["seconds"], "named": named,
             "screen": on_screen(states, fps), "arena": arena_parts(model)}
    scene["half"], scene["field"] = half_of(model), result.get("arena", "wct_quad_walls")
    if args.g1:
        arrays, scene["shells"] = shells(args.g1, model, names)
        np.savez_compressed(out / "shells.npz", **arrays)
    (out / "scene.json").write_text(json.dumps(scene))
    print(f"{len(states)} states at {fps} a second, {len(scene['arena'])} arena parts, {len(named)} named points; "
          f"{scene['players']['chaser']} chases {scene['players']['evader']}, {scene['outcome']} at {scene['seconds']} s")


if __name__ == "__main__":
    main()
