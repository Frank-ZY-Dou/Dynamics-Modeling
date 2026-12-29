"""The picture of a robot's own camera: the colour stream of the camera whose depth stream its controller reads.

    eye = Eye(world, "chaser", release.meta["camera"])
    picture = eye.picture()                      # uint8, (256, 384, 3)

The camera sits on the torso where the policy's depth camera sits (svm.Pilot), looks the same way (ahead, 27 degrees
down) and spans the same angles (85 degrees across, 57 up and down), at 384 x 256 pixels.  No OpenGL: every pixel is a
ray tested in closed form against the boxes, capsules, spheres and planes of the model, as svm.GeomTerrain tests the
depth rays.  The robot sees what its depth camera sees (the arena, the boundary walls, its own limbs, the other robot)
and the lines on the floor.  Colours are the model's.  One light above the arena, no cast shadows; the floor is tiled
1 m x 1 m in two greys, as in the films of render.py.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

import svm

SIZE = (384, 256)
SKY = np.array([0.80, 0.84, 0.89])
LIGHT = np.array([4.0, -6.0, 14.0])
REACH = 40.0                       # metres: farther than anything in the arena


def cast(model, data, visible, origin, directions):
    """(distance, geom) of what each ray meets first among the geoms of the visible groups; geom -1: nothing.
    The tests are those of svm.GeomTerrain; here the geom is kept too."""
    nearest, which = np.full(len(directions), svm.NO_HIT), np.full(len(directions), -1)
    geoms = np.flatnonzero(visible[model.geom_group])
    offset = data.geom_xpos[geoms] - origin
    away, bound = np.linalg.norm(offset, axis=1), model.geom_rbound[geoms]
    planes = model.geom_type[geoms] == svm.PLANE
    for g, middle in zip(geoms[planes], offset[planes]):
        normal = data.geom_xmat[g].reshape(3, 3)[:, 2]
        height, down = max(float(-middle @ normal), 0.0), directions @ normal
        hit = np.where(down < -1e-6, height / -np.minimum(down, -1e-6), svm.NO_HIT)
        closer = hit < nearest
        nearest[closer], which[closer] = hit[closer], g
    around = directions.mean(axis=0)
    around /= np.linalg.norm(around)
    opening = math.acos(float((directions @ around).min()))            # the cone that holds every ray
    with np.errstate(divide="ignore", invalid="ignore"):
        width = np.where(away > bound, np.arcsin(np.minimum(bound / away, 1.0)), math.pi)
        angle = np.arccos((offset @ around / away).clip(-1.0, 1.0))
    seen = ~planes & (away - bound <= REACH) & ~(angle > opening + width + 1e-6)
    geoms, offset, away, bound = geoms[seen], offset[seen], away[seen], bound[seen]
    edge = np.where(away > bound, np.sqrt(np.maximum(away ** 2 - bound ** 2, 0.0)) - 1e-9, -np.inf)
    for g, middle, least in zip(geoms, offset, edge):
        rays = np.flatnonzero(directions @ middle >= least)                # those that meet its bounding sphere
        if not len(rays):
            continue
        turn, size, lines = data.geom_xmat[g].reshape(3, 3), model.geom_size[g], directions[rays]
        if model.geom_type[g] == svm.BOX:
            box = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, *(2.0 * size)]])
            hit = svm.rays_at_boxes(-middle @ turn, lines @ turn, box)
        else:
            half = size[1] if model.geom_type[g] == svm.CAPSULE else 0.0
            across = middle - (middle @ turn[:, 2]) * turn[:, 2]
            flat = lines - np.outer(lines @ turn[:, 2], turn[:, 2])
            along = flat @ across
            inside = along * along >= (flat * flat).sum(axis=1) * (across @ across - size[0] ** 2) - 1e-12
            rays = rays[inside]
            if not len(rays):
                continue
            ends = half * turn[:, 2]
            hit = svm.rays_at_capsules(np.zeros(3), lines[inside], (middle - ends)[None], (middle + ends)[None], size[:1])
        closer = hit < nearest[rays]
        nearest[rays[closer]], which[rays[closer]] = hit[closer], g
    return nearest, which


def normals(model, data, which, points):
    """The outward normal of the surface at each point (world coordinates) of geom which[i]."""
    out = np.zeros_like(points)
    for g in np.unique(which):
        mine = np.flatnonzero(which == g)
        turn, size, kind = data.geom_xmat[g].reshape(3, 3), model.geom_size[g], model.geom_type[g]
        local = (points[mine] - data.geom_xpos[g]) @ turn
        normal = np.zeros_like(local)
        if kind == svm.PLANE:
            normal[:, 2] = 1.0
        elif kind == svm.BOX:
            face = np.argmax(np.abs(local) / size, axis=1)
            normal[np.arange(len(local)), face] = np.sign(local[np.arange(len(local)), face])
        else:
            half = size[1] if kind == svm.CAPSULE else 0.0
            normal[:] = local
            normal[:, 2] -= local[:, 2].clip(-half, half)
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
        out[mine] = normal @ turn.T
    return out


def colours(model, which, points):
    """The model's colour of what each ray met; the floor in tiles."""
    material = model.geom_matid[which]
    out = np.where((material >= 0)[:, None], model.mat_rgba[np.maximum(material, 0), :3], model.geom_rgba[which, :3])
    plane = model.geom_type[which] == svm.PLANE
    tile = (np.floor(points[plane, 0]) + np.floor(points[plane, 1])) % 2
    out[plane] = np.where(tile[:, None] > 0, [0.86, 0.87, 0.89], [0.79, 0.80, 0.83])
    return out


class Eye:
    """The colour camera of one robot of a svm.World."""

    def __init__(self, world, name, camera, size=SIZE):
        self.model, self.data, self.size = world.model, world.data, size
        names = list(world.pilots)
        mine = names.index(name)
        self.body, self.mount = world.pilots[name].at.camera, np.array(camera["pos"])
        (fx, fy), (cx, cy) = camera["focal"], camera["center"]
        ku, kv = camera["width"] / size[0], camera["height"] / size[1]       # depth pixels per pixel of ours
        v, u = np.meshgrid(np.arange(size[1]) + 0.5, np.arange(size[0]) + 0.5, indexing="ij")
        rays = np.stack([np.ones_like(u), -(u * ku - cx) / fx, -(v * kv - cy) / fy], axis=-1).reshape(-1, 3)
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        c, s = math.cos(camera["pitch"]), math.sin(camera["pitch"])
        self.rays = rays @ np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]).T      # ahead along x, pitched down
        self.visible = np.zeros(mujoco.mjNGROUP, dtype=bool)
        others = [svm.FIRST_ROBOT_GROUP + k for k in range(len(names)) if k != mine]
        self.visible[[svm.TERRAIN_GROUP, svm.HIDDEN_GROUP, *svm.LIMB_GROUPS[: len(names)], *others]] = True
        # What a brain may be told about it.
        self.facts = {"width": size[0], "height": size[1], "pitch": math.degrees(camera["pitch"]),
                      "across": 2 * math.degrees(math.atan(0.5 * camera["width"] / fx)),
                      "updown": math.degrees(math.atan(cy / fy) + math.atan((camera["height"] - cy) / fy))}

    def place(self):
        """(position, turn) of the camera's mount in the world now."""
        frame = self.data.xmat[self.body].reshape(3, 3)
        return self.data.xpos[self.body] + frame @ self.mount, frame

    def picture(self):
        """What the camera sees now: uint8, (height, width, 3)."""
        origin, frame = self.place()
        directions = self.rays @ frame.T
        distance, which = cast(self.model, self.data, self.visible, origin, directions)
        image = np.tile(SKY, (len(directions), 1))
        hit = np.flatnonzero(which >= 0)
        points = origin + distance[hit, None] * directions[hit]
        to_light = LIGHT - points
        facing = (normals(self.model, self.data, which[hit], points) * to_light).sum(axis=1) / np.linalg.norm(to_light, axis=1)
        image[hit] = colours(self.model, which[hit], points) * (0.45 + 0.55 * facing.clip(min=0.0))[:, None]
        return (255.0 * image.clip(0.0, 1.0) + 0.5).astype(np.uint8).reshape(self.size[1], self.size[0], 3)
