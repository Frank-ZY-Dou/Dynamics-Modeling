"""The Super Visual Mimic (SVM) policy in plain MuJoCo, for any number of G1s in one model.

At 50 Hz the policy reads ten frames of proprioception, a depth image that is 60-80 ms old and a direction command,
and answers with 29 joint targets.  It decides by itself when to step, climb or vault; nobody sends it a motion.

The control loop, the observation layout and the closed-form ray tests follow
src/supervisualmimic/scripts/sim2sim.py of github.com/SuperVisualMimic/SuperVisualMimic (Copyright 2026 The
SuperVisualMimic Authors, Apache License 2.0; see NOTICE).  New here: terrain made of boxes, capsules and spheres in
any pose; several robots in one model, each seeing the others; robots attached to our own arenas.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

import g1
from terrain import hypot

ASSETS = Path(__file__).resolve().parent.parent / "third_party" / "svm" / "assets"
STAND, WALK, RUN, ROLL = 0, 1, 6, 11
CRAWL = 15                                                   # ahead on hands and knees: only controllers whose meta.json has `crawl` or `parts` know it
LEFT_45, LEFT_90, RIGHT_45, RIGHT_90 = 1, 2, 3, 4          # added to WALK or RUN
NO_HIT = 1.0e3
TERRAIN_GROUP, HIDDEN_GROUP, FIRST_ROBOT_GROUP = 0, 2, 3   # geom groups; arena markings are in the hidden one
LIMB_GROUPS = (1, 5)                                       # each robot's limbs as its own camera sees them


PLANE, BOX = mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_BOX
CAPSULE, SPHERE = mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_SPHERE


def rotation(quat):
    out = np.empty(9)
    mujoco.mju_quat2Mat(out, np.asarray(quat, dtype=np.float64))
    return out.reshape(3, 3)


# ------------------------------------------------------------------------------------------- closed-form rays
def rays_at_ground(origin, directions):
    down = directions[:, 2]
    return np.where(down < -1e-6, (-origin[2] / np.minimum(down, -1e-6)).clip(min=0.0), NO_HIT)


def rays_at_boxes(origin, directions, boxes):
    """Distance along each ray to the nearest of `boxes` (K, 10: position, yaw quaternion, full size)."""
    if not len(boxes):
        return np.full(len(directions), NO_HIT)
    w, z = boxes[:, 3], boxes[:, 6]
    cos, sin = w * w - z * z, 2.0 * w * z
    rel = origin - boxes[:, 0:3]
    start = (cos * rel[:, 0] + sin * rel[:, 1], -sin * rel[:, 0] + cos * rel[:, 1], rel[:, 2])
    along = (cos * directions[:, 0:1] + sin * directions[:, 1:2],
             -sin * directions[:, 0:1] + cos * directions[:, 1:2], directions[:, 2:3])
    enter, leave = 0.0, np.inf
    for axis in range(3):
        step = np.where(np.abs(along[axis]) < 1e-9, 1e-9, along[axis])
        half = 0.5 * boxes[:, 7 + axis]
        first, second = (-half - start[axis]) / step, (half - start[axis]) / step
        enter = np.maximum(enter, np.minimum(first, second))
        leave = np.minimum(leave, np.maximum(first, second))
    return np.where(leave >= enter, enter, NO_HIT).min(axis=1)


def rays_at_capsules(origin, directions, start, end, radius):
    """Distance along each ray to the nearest capsule with end centres `start`, `end` (C, 3)."""
    axis, rel = end - start, origin - start
    radius_sq = radius * radius
    axis_sq = (axis * axis).sum(axis=1)
    axis_origin, origin_sq = (axis * rel).sum(axis=1), (rel * rel).sum(axis=1)
    axis_dir, origin_dir = directions @ axis.T, directions @ rel.T
    a = axis_sq - axis_dir * axis_dir
    b = axis_sq * origin_dir - axis_origin * axis_dir
    c = axis_sq * origin_sq - axis_origin * axis_origin - radius_sq * axis_sq
    h = b * b - a * c
    t = (-b - np.sqrt(h.clip(min=0.0))) / a.clip(min=1e-12)
    along = axis_origin + t * axis_dir
    on_side = (h >= 0.0) & (a > 1e-6 * axis_sq) & (t > 0.0) & (along > 0.0) & (along < axis_sq)
    nearest = np.where(on_side, t, NO_HIT)
    end_sq = origin_sq - 2.0 * axis_origin + axis_sq
    for b, c in ((origin_dir, origin_sq - radius_sq), (origin_dir - axis_dir, end_sq - radius_sq)):
        h = b * b - c
        root = np.sqrt(h.clip(min=0.0))
        nearest = np.minimum(nearest, np.where((h >= 0.0) & (root >= b), (-b - root).clip(min=0.0), NO_HIT))
    return nearest.min(axis=1)


class BoxTerrain:
    """Boxes on the plane z = 0, as in the authors' scenes, in closed form."""

    shows_limbs = False

    def __init__(self):
        self.boxes = np.zeros((0, 10))

    def __call__(self, data, origin, directions):
        return np.minimum(rays_at_boxes(origin, directions, self.boxes), rays_at_ground(origin, directions))


class GeomTerrain:
    """Every geom of the given groups, in closed form.  `shows_limbs`: the robot's own limbs are among them.

    mj_multiRay would do the same in one call, but it loses things: the whole floor when the robot is farther from
    the floor's origin than the cutoff, and, in MuJoCo 3.16, parts of posts, tubes and limbs close to the camera."""

    REACH = 4.5                  # metres along a ray; the camera sees 3 m along its axis, 4.4 m in the corners

    def __init__(self, model, groups, shows_limbs=False):
        self.model, self.shows_limbs = model, shows_limbs
        self.visible = np.zeros(mujoco.mjNGROUP, dtype=bool)
        self.visible[list(groups)] = True
        kinds = {mujoco.mjtGeom(int(k)) for k in model.geom_type[self.visible[model.geom_group]]}
        unknown = kinds - {PLANE, BOX, CAPSULE, SPHERE}
        if unknown:
            raise NotImplementedError(f"no ray test for {unknown}")

    def __call__(self, data, origin, directions):
        model, nearest = self.model, np.full(len(directions), NO_HIT)
        geoms = np.flatnonzero(self.visible[model.geom_group])           # read now: groups may change
        offset = data.geom_xpos[geoms] - origin
        away, bound = np.linalg.norm(offset, axis=1), model.geom_rbound[geoms]
        planes = model.geom_type[geoms] == PLANE
        for g, middle in zip(geoms[planes], offset[planes]):
            normal = data.geom_xmat[g].reshape(3, 3)[:, 2]
            height, down = max(float(-middle @ normal), 0.0), directions @ normal
            nearest = np.minimum(nearest, np.where(down < -1e-6, height / -np.minimum(down, -1e-6), NO_HIT))
        # Of the rest only what is in reach and in view, and of the rays only those that meet its bounding sphere.
        around = directions.mean(axis=0)
        around /= np.linalg.norm(around)
        opening = math.acos((directions @ around).min())                 # the cone that holds every ray
        with np.errstate(divide="ignore", invalid="ignore"):
            width = np.where(away > bound, np.arcsin(np.minimum(bound / away, 1.0)), math.pi)
            angle = np.arccos((offset @ around / away).clip(-1.0, 1.0))
        seen = ~planes & (away - bound <= self.REACH) & ~(angle > opening + width + 1e-6)
        geoms, offset, away, bound = geoms[seen], offset[seen], away[seen], bound[seen]
        edge = np.where(away > bound, np.sqrt(np.maximum(away ** 2 - bound ** 2, 0.0)) - 1e-9, -np.inf)
        for g, middle, least in zip(geoms, offset, edge):
            rays = np.flatnonzero(directions @ middle >= least)
            if not len(rays):
                continue
            turn, size, lines = data.geom_xmat[g].reshape(3, 3), model.geom_size[g], directions[rays]
            if model.geom_type[g] == BOX:
                box = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, *(2.0 * size)]])
                hit = rays_at_boxes(-middle @ turn, lines @ turn, box)
            else:
                half = size[1] if model.geom_type[g] == CAPSULE else 0.0
                # Nothing outside the endless cylinder around a capsule can meet it.
                across = middle - (middle @ turn[:, 2]) * turn[:, 2]
                flat = lines - np.outer(lines @ turn[:, 2], turn[:, 2])
                along = flat @ across
                inside = along * along >= (flat * flat).sum(axis=1) * (across @ across - size[0] ** 2) - 1e-12
                rays = rays[inside]
                if not len(rays):
                    continue
                ends = half * turn[:, 2]
                hit = rays_at_capsules(np.zeros(3), lines[inside], (middle - ends)[None], (middle + ends)[None],
                                       size[:1])
            nearest[rays] = np.minimum(nearest[rays], hit)
        return nearest


# ------------------------------------------------------------------------------------------- the release
@dataclass
class Course:
    """A clip of the release: its boxes, the robot's first state and the command of every control step."""
    name: str
    boxes: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    commands: np.ndarray
    obstacles: list
    end: np.ndarray

    @classmethod
    def read(cls, raw):
        commands = np.repeat([c for c, _ in raw["commands"]], [n for _, n in raw["commands"]])
        return cls(raw["name"], np.array(raw["boxes"], float).reshape(-1, 10), np.array(raw["qpos"], float),
                   np.array(raw["qvel"], float), commands, raw["obstacles"], np.array(raw["end"], float))


class Policy:
    """(history, depth, command) -> action, on one CPU thread."""

    def __init__(self, path, commands):
        import onnxruntime
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.commands = commands

    def __call__(self, history, depth, command):
        one_hot = np.zeros((1, self.commands), dtype=np.float32)
        one_hot[0, command] = 1.0
        feeds = {"history": history[None].astype(np.float32), "depth": depth[None].astype(np.float32),
                 "command": one_hot}
        return self.session.run(["action"], feeds)[0][0].astype(np.float64)


def same(a, b):
    """Equality of two parsed JSON values, numbers to 1e-5."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 1e-5
    return a == b


class Release:
    """The files written by fetch_svm.py, perhaps with another policy for the same robot.

    policy: a directory written by `svm export` (policy.onnx and meta.json), or one whose meta.json names the `family` of
    another maker's controller (guests.py)."""

    MUST_AGREE = ("joint_names", "default_joint_pos", "action_scale", "obs_dim", "history_length", "control_dt",
                  "camera", "capsules", "commands")

    def __init__(self, directory=ASSETS, policy=None):
        self.dir = Path(directory)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.robot = dict(self.meta)              # of the reference robot itself: a world is built from it, whatever controller comes in
        guest = None
        if policy is not None:
            other = json.loads((Path(policy) / "meta.json").read_text())
            if "family" in other:
                import guests
                self.meta, guest = guests.load(policy, other, self.meta, self.dir)
            elif differ := [key for key in self.MUST_AGREE if not same(self.meta[key], other[key])]:
                raise ValueError(f"the policy in {policy} was made for another robot or camera: {differ}")
            if other.get("hands"):
                self.meta["hands"] = True         # it wants hands that hold (hands.py)
        if mujoco.__version__ != self.meta["mujoco"]:
            raise RuntimeError(f"model.mjb needs MuJoCo {self.meta['mujoco']}, this is {mujoco.__version__}")
        self.template = g1.Template(self.scene(), self.meta["root_body"], self.meta["gyro_adr"])
        self.policy = guest or Policy(Path(policy or self.dir) / "policy.onnx", len(self.meta["commands"]))
        self.courses = {c["name"]: Course.read(c)
                        for c in json.loads((self.dir / "courses.json").read_text())["courses"]}
        self.stance = next(iter(self.courses.values())).qpos      # every clip starts from the same standing pose

    def scene(self):
        """A fresh copy of the authors' compiled scene."""
        return mujoco.MjModel.from_binary_path(str(self.dir / "model.mjb"))

    def pilot(self, model, address, terrain, seed=0):
        """The pilot of the robot at `address`, its motors with the gains that this release's policy was trained with."""
        if "family" in self.meta:
            import guests
            return guests.pilot(self, model, address, terrain, seed)
        own, mine = self.template.model, np.array(self.meta["joint_actuator"])
        model.actuator_gainprm[address.actuator] = own.actuator_gainprm[mine]
        model.actuator_biasprm[address.actuator] = own.actuator_biasprm[mine]
        return Pilot(self, address, terrain, seed)


# ------------------------------------------------------------------------------------------- one robot
@dataclass
class Address:
    """Where one robot lives in a model."""
    root: int                # body id of the pelvis
    root_qpos: int
    root_dof: int
    qpos: np.ndarray         # of the 29 joints, in the policy's order
    dof: np.ndarray
    actuator: np.ndarray
    gyro: int
    camera: int              # body id of the torso
    limbs: np.ndarray        # body ids of the 29 capsules that stand for the robot in its own image

    @classmethod
    def official(cls, meta):
        return cls(meta["root_body"], 0, 0, np.array(meta["joint_qpos_adr"]), np.array(meta["joint_dof_adr"]),
                   np.array(meta["joint_actuator"]), meta["gyro_adr"], meta["camera"]["body"],
                   np.array(meta["capsules"]["bodies"]))

    @classmethod
    def find(cls, model, prefix, template, meta):
        def body(original):
            return model.body(prefix + template.label("body", original)).id

        joints = [model.joint(prefix + name).id for name in meta["joint_names"]]
        driven = {int(model.actuator_trnid[a, 0]): a for a in range(model.nu)}
        root = body(template.root)
        free = int(model.body_jntadr[root])
        return cls(root, int(model.jnt_qposadr[free]), int(model.jnt_dofadr[free]),
                   np.array([model.jnt_qposadr[j] for j in joints]), np.array([model.jnt_dofadr[j] for j in joints]),
                   np.array([driven[j] for j in joints]),
                   int(model.sensor(prefix + template.label("sensor", template.gyro)).adr[0]),
                   body(meta["camera"]["body"]), np.array([body(b) for b in meta["capsules"]["bodies"]]))


class Pilot:
    """The policy at the controls of one robot: what it is shown, and what becomes of its answer."""

    moves_itself = False                      # a stand-in for a person does (person.py): it is carried and not driven

    def __init__(self, release, address, terrain, seed=0):
        meta, camera = release.meta, release.meta["camera"]
        self.policy, self.at, self.terrain = release.policy, address, terrain
        self.default, self.scale = np.array(meta["default_joint_pos"]), np.array(meta["action_scale"])
        self.frames, self.lag = meta["history_length"], tuple(camera["lag"])
        self.near, self.far = camera["near"], camera["far"]
        self.limb_start = np.array(meta["capsules"]["start"])
        self.limb_end = np.array(meta["capsules"]["end"])
        self.limb_radius = np.array(meta["capsules"]["radius"])
        # Unit pixel rays in the torso's frame: the camera looks along x pitched down, y to the left, z up.
        (fx, fy), (cx, cy) = camera["focal"], camera["center"]
        v, u = np.meshgrid(np.arange(camera["height"]) + 0.5, np.arange(camera["width"]) + 0.5, indexing="ij")
        rays = np.stack([np.ones_like(u), -(u - cx) / fx, -(v - cy) / fy], axis=-1).reshape(-1, 3)
        self.ray_cos = 1.0 / np.linalg.norm(rays, axis=1)
        c, s = math.cos(camera["pitch"]), math.sin(camera["pitch"])
        self.rays = (rays * self.ray_cos[:, None]) @ np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]).T
        self.mount = np.array(camera["pos"])
        self.closed = (False, False) if meta.get("hands") else None      # its hands, if it has asked for some that hold (hands.py)
        self.reset(seed)

    def reset(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.history, self.images, self.image = None, [], None
        self.last_action = np.zeros(len(self.default))

    def observe(self, data):
        """[projected gravity, angular velocity, joint positions, joint velocities, last action]"""
        at = self.at
        gravity = -rotation(data.qpos[at.root_qpos + 3: at.root_qpos + 7])[2]
        return np.concatenate([gravity, data.sensordata[at.gyro: at.gyro + 3], data.qpos[at.qpos] - self.default,
                               data.qvel[at.dof], self.last_action])

    def look(self, data):
        """The depth image of this instant, in the policy's scale."""
        at = self.at
        frame = data.xmat[at.camera].reshape(3, 3)
        origin, directions = data.xpos[at.camera] + frame @ self.mount, self.rays @ frame.T
        distance = self.terrain(data, origin, directions)
        if not self.terrain.shows_limbs:
            turn, place = data.xmat[at.limbs].reshape(-1, 3, 3), data.xpos[at.limbs]
            start = place + np.einsum("cij,cj->ci", turn, self.limb_start)
            end = place + np.einsum("cij,cj->ci", turn, self.limb_end)
            distance = np.minimum(distance, rays_at_capsules(origin, directions, start, end, self.limb_radius))
        metres = (distance * self.ray_cos).clip(self.near, self.far)
        return (metres - self.near) / (self.far - self.near) - 0.5

    def targets(self, action):
        return self.default + self.scale * action

    def think(self, data, command):
        """One control step: look, remember, decide.  Returns the joint targets."""
        seen = self.observe(data)
        if self.history is None:
            self.history = np.repeat(seen[None], self.frames, axis=0)
        else:
            self.history = np.concatenate([self.history[1:], seen[None]])
        low, high = self.lag
        image = self.look(data)
        self.images = [*self.images[1:], image] if self.images else [image] * (high + 1)
        self.image = self.images[high - int(self.rng.integers(low, high + 1))]
        self.last_action = self.policy(self.history, self.image, int(command))
        if self.closed is not None:
            self.last_action, grip = np.split(self.last_action, [len(self.default)])
            self.closed = bool(grip[0] > 0), bool(grip[1] > 0)
        return self.targets(self.last_action)


# ------------------------------------------------------------------------------------------- scenes
class World:
    """A model, its state and the pilots of its robots, stepped together."""

    def __init__(self, release, model, pilots):
        self.model, self.data, self.pilots, self.hands = model, mujoco.MjData(model), pilots, {}
        self.lift = None                          # (x, y) -> metres of the ground above the floor there, in an arena that goes up and down
        self.below = None                         # the same of the lowest ground around it, for the referee
        self.crouch = None                        # (x, y) -> whether a low passage is so near there that a robot may be on its hands and knees
        self.substeps = round(release.meta["control_dt"] / model.opt.timestep)
        self.dt = release.meta["control_dt"]
        self.stance = release.stance
        self.stance_joints = release.stance[np.array(release.meta["joint_qpos_adr"])]
        w, i, j, k = self.stance[3:7]
        self.stance_yaw = math.atan2(2 * (w * k + i * j), 1 - 2 * (j * j + k * k))

    def hand_over(self, name, release):
        """Put robot `name` under the policy of another release."""
        self.pilots[name] = release.pilot(self.model, self.pilots[name].at, self.pilots[name].terrain)
        if name in self.hands:
            self.hands.pop(name).set(self.model, self.data, (False, False))
        if self.pilots[name].closed is not None:
            import hands
            self.hands[name] = hands.Hands(self.model, name)

    def clear(self):
        mujoco.mj_resetData(self.model, self.data)

    def place(self, name, x, y, yaw, z=0.0, seed=0):
        """Stand a robot at (x, y) on a support of height z, facing `yaw` radians."""
        at, data = self.pilots[name].at, self.data
        quat, half = np.empty(4), (yaw - self.stance_yaw) / 2
        mujoco.mju_mulQuat(quat, np.array([math.cos(half), 0.0, 0.0, math.sin(half)]), self.stance[3:7])
        data.qpos[at.root_qpos: at.root_qpos + 7] = [x, y, z + self.stance[2], *quat]
        data.qpos[at.qpos] = self.stance_joints
        data.qvel[at.root_dof: at.root_dof + 6] = 0.0
        data.qvel[at.dof] = 0.0
        self.pilots[name].reset(seed)

    def settle(self):
        """Bring the kinematics up to date after placing the robots."""
        mujoco.mj_forward(self.model, self.data)

    def step(self, commands, judge=None):
        """One control step.  Every robot decides on the same state before any of them moves.  judge(world) is asked between the steps of
        the physics, of which a control step has several; returns [(seconds since its beginning, what it said)], without its Nones."""
        data, before = self.data, self.state()
        targets = {name: pilot.think(data, commands[name]) for name, pilot in self.pilots.items()}
        if not any(pilot.moves_itself for pilot in self.pilots.values()) and not np.array_equal(before, self.state()):
            raise ValueError("a controller has changed the state of the world while it was to look at it")
        for name, pilot in self.pilots.items():
            if not np.isfinite(targets[name]).all():
                raise ValueError(f"the controller of the {name} answers with numbers that are none")
            data.ctrl[pilot.at.actuator] = targets[name]
        for name, pair in self.hands.items():
            pair.set(self.model, data, self.pilots[name].closed)
        said = []
        for k in range(self.substeps):
            mujoco.mj_step1(self.model, data)             # places and contacts of one and the same instant: that is when the judge looks
            if judge is not None and k:
                said.append((k * self.model.opt.timestep, judge(self)))
            mujoco.mj_step2(self.model, data)
        mujoco.mj_forward(self.model, data)
        return [(at, what) for at, what in said if what is not None]

    def state(self):
        """Everything that the next step of the physics hangs on: places, speeds, controls, forces from outside, what the solver starts from."""
        out = np.empty(mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(self.model, self.data, out, mujoco.mjtState.mjSTATE_INTEGRATION)
        return out

    def pose(self, name):
        """(x, y, z, yaw, upright) of a pelvis; upright is 1 when it stands and -1 on its head.  z is its height above the ground under it."""
        at = self.pilots[name].at
        x, y, z, w, i, j, k = self.data.qpos[at.root_qpos: at.root_qpos + 7]
        if self.lift is not None:
            z = z - self.ground(x, y, z)
        return x, y, z, math.atan2(2 * (w * k + i * j), 1 - 2 * (j * j + k * k)), 1 - 2 * (i * i + j * j)

    def ground(self, x, y, z):
        """Metres above the floor of the ground that a robot with its hips at (x, y, z) is on: in a passage under a deck it is not the deck."""
        deck = self.lift(x, y)
        return deck if z > deck or self.crouch is None else self.below(x, y)

    def hips(self, name):
        """The pose for the referee: z above the lowest ground around, so that who climbs onto a deck has not fallen."""
        x, y, z, yaw, upright = self.pose(name)
        if self.crouch is not None and self.crouch(x, y):         # whoever is on hands and knees there has not fallen
            return x, y, max(z, self.stance[2]), yaw, max(upright, 1.0)
        return (x, y, z, yaw, upright) if self.below is None else (x, y, z + self.lift(x, y) - self.below(x, y), yaw, upright)

    def velocity(self, name):
        """Metres per second of a pelvis over the floor, east and north."""
        at = self.pilots[name].at
        return tuple(float(v) for v in self.data.qvel[at.root_dof: at.root_dof + 2])

    def speed(self, name):
        at = self.pilots[name].at
        return float(hypot(*self.data.qvel[at.root_dof: at.root_dof + 2]))


class OfficialScene(World):
    """The authors' compiled scene: one robot, `g1`, and a pool of sixteen boxes."""

    def __init__(self, release, closed_form=True):
        model = release.scene()
        self.slots = release.meta["boxes"]
        groups = {int(model.geom_group[g]) for g in (*self.slots["geoms"], *release.template.planes)}
        self.boxes = BoxTerrain()
        terrain = self.boxes if closed_form else GeomTerrain(model, groups)
        super().__init__(release, model, {"g1": release.pilot(model, Address.official(release.meta), terrain)})

    def set_boxes(self, boxes):
        """Arrange the pool; boxes that are not given are parked underground."""
        model, slots = self.model, self.slots
        if len(boxes) > len(slots["geoms"]):
            raise ValueError(f"{len(boxes)} boxes do not fit a pool of {len(slots['geoms'])}")
        parked = np.array(slots["parked"], dtype=float)
        for i, (geom, mocap, body) in enumerate(zip(slots["geoms"], slots["mocap"], slots["bodies"])):
            box = boxes[i] if i < len(boxes) else parked
            half = 0.5 * box[7:10]
            model.geom_size[geom], model.geom_rbound[geom] = half, np.linalg.norm(half)
            model.geom_aabb[geom] = [0.0, 0.0, 0.0, *half]
            if model.body_bvhadr[body] >= 0:
                model.bvh_aabb[model.body_bvhadr[body]] = [0.0, 0.0, 0.0, *half]
            self.data.mocap_pos[mocap], self.data.mocap_quat[mocap] = box[0:3], box[3:7]
        self.boxes.boxes = np.array(boxes, dtype=float).reshape(-1, 10)

    def set_state(self, qpos, qvel, boxes, seed=0):
        mujoco.mj_resetData(self.model, self.data)
        self.set_boxes(boxes)
        self.data.qpos[:], self.data.qvel[:] = qpos, qvel
        self.settle()
        self.pilots["g1"].reset(seed)


def boxes_spec(boxes):
    """A plane with fixed boxes, the counterpart of the authors' scene for an attached robot."""
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.0, 0.0, 0.05])
    for i, box in enumerate(boxes):
        if box[2] > -100.0:
            spec.worldbody.add_geom(name=f"box_{i:02d}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=box[0:3],
                                    quat=box[3:7], size=0.5 * np.asarray(box[7:10]))
    return spec


ROBOT_RGBA = {"chaser": [0.85, 0.16, 0.12, 1.0], "evader": [0.12, 0.35, 0.85, 1.0]}


def build(release, spec, robots, surface="training", timestep=None, seed=0, sees=None, hands=()):
    """Put `robots` (names) into the terrain `spec` (an MjSpec or a path) and return (World, report).

    surface: "training" gives the terrain the friction and contact softness the policy was trained on; "arena"
    keeps those of the arena file.  sees: the robots that have the others in their depth image (default: all); from that of
    the rest the others are blanked out, and what stands behind them is seen.  hands: the robots whose hands can hold (hands.py)."""
    if not isinstance(spec, mujoco.MjSpec):
        spec = mujoco.MjSpec.from_file(str(spec))
    template, attached, robot = release.template, [], release.robot
    if len(robots) > len(LIMB_GROUPS):
        raise ValueError(f"MuJoCo's six geom groups leave room for {len(LIMB_GROUPS)} robots")
    shapes = robot["capsules"]
    limbs = list(zip(shapes["bodies"], shapes["start"], shapes["end"], shapes["radius"]))
    for i, name in enumerate(robots):
        attached.append(template.spec(FIRST_ROBOT_GROUP + i, ROBOT_RGBA.get(name, [0.6, 0.6, 0.62, 1.0]),
                                      limbs, LIMB_GROUPS[i]))
        spec.attach(attached[-1], prefix=f"{name}/", frame=spec.worldbody.add_frame())
    for name in hands:
        import hands as grips
        grips.add(spec, name)
    model = spec.compile()
    g1.copy_options(template.model.opt, model.opt)
    if timestep is not None:
        model.opt.timestep = timestep
    changed = {name: template.match(model, f"{name}/") for name in robots}
    own = {g for name in robots for g in range(model.ngeom) if model.geom(g).name.startswith(f"{name}/")}
    solid = [g for g in range(model.ngeom) if g not in own and (model.geom_contype[g] or model.geom_conaffinity[g])]
    if surface == "training":
        planes = [g for g in solid if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE]
        others = [g for g in solid if g not in planes]
        g1.copy_surface(template.model, template.planes[0], model, planes)
        if others:
            g1.copy_surface(template.model, robot["boxes"]["geoms"][0], model, others)
    elif surface != "arena":
        raise ValueError(f"unknown surface {surface!r}")
    stray = [model.geom(g).name for g in solid if model.geom_group[g] != TERRAIN_GROUP]
    if stray:
        raise ValueError(f"terrain geoms outside group {TERRAIN_GROUP} would be invisible to the camera: {stray}")
    mujoco.mj_setConst(model, mujoco.MjData(model))
    pilots = {}
    for i, name in enumerate(robots):
        # Its own limbs, but of the other robots also the solid parts: those include the torso and the head.
        others = [FIRST_ROBOT_GROUP + k for k in range(len(robots)) if k != i]
        address = Address.find(model, f"{name}/", template, robot)
        groups = [*LIMB_GROUPS[: len(robots)], *others] if sees is None or name in sees else [LIMB_GROUPS[i]]
        seen = GeomTerrain(model, [TERRAIN_GROUP, *groups], shows_limbs=True)
        pilots[name] = release.pilot(model, address, seen, seed + i)
    report = {"restored": changed, "derived": {name: template.derived_gap(model, f"{name}/") for name in robots}}
    return World(release, model, pilots), report
