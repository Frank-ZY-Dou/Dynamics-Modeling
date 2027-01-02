"""Controllers of other makers behind the benchmark's fifteen commands.

A policy directory whose meta.json names a `family` holds a controller that is not of Super Visual Mimic's kind.  Its
pilot, below, shows it the robot as its maker's own script does, term by term, and turns its answer into joint targets
with its maker's default pose and action scale.  What a command means to it stands in its meta.json: a code of its own
(`command_code`), a speed ahead, a speed to the left and a turning rate (`command_velocity`), or an order to its planner
(`command_plan`).  What was taken from the maker's files and what is assumed stands in the MODEL_CARD.md beside it.

The robot is the reference robot for everyone, because the benchmark compares controllers on the same machine: masses,
motor inertias, torque limits, camera.  Only the gains of the joints' position servos are the controller's own
(`stiffness`, `damping` in its meta.json), on its robot alone: what a policy answers means nothing under other gains
than those it was trained with.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

import svm

MUST_AGREE = ("joint_names", "control_dt")       # with the robot of the release
OWN = ("default_joint_pos", "action_scale", "obs_terms", "obs_dim", "history_length", "commands", "command_turn_rate")      # of the settings that the
                                                 # reference robot has, those that a guest may set anew; its body, its motors' order and its
                                                 # camera are not among them
SONIC_SEED = 1234                                # the planner draws by a seed: always the same, so that a game replays


def network(path, outputs=1):
    """An ONNX file as a function on one CPU thread: its inputs in their order in, its first output (or `outputs`) out."""
    import onnxruntime
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    kinds = {i.name: np.int64 if i.type == "tensor(int64)" else np.float32 for i in session.get_inputs()}
    wanted = [o.name for o in session.get_outputs()[:outputs]]

    def run(*inputs):
        out = session.run(wanted, {name: np.asarray(x, kind) for (name, kind), x in zip(kinds.items(), inputs)})
        return out[0] if outputs == 1 else out
    return run


def terms(pilot, data):
    """(gravity, angular velocity, joint angles from the default pose, joint speeds, last action), the first two in the
    pelvis' frame: the parts of svm.Pilot's observation, for a guest to put into its own order and scale."""
    return np.split(svm.Pilot.observe(pilot, data), (3, 6, 35, 64))


# ------------------------------------------------------------------------------------------- Perceptive Humanoid Parkour
class PhpPolicy:
    """(history, depth, command) -> action: the backbone reads the newest image, the student everything."""

    def __init__(self, directory, meta):
        self.student, self.backbone = network(directory / "policy.onnx"), network(directory / "depth_backbone.onnx")
        self.shape = (1, meta["camera"]["height"], meta["camera"]["width"])
        self.one_hot, self.limit = np.eye(len(meta["commands"]))[meta["command_code"]], meta["action_limit"]

    def __call__(self, history, depth, command):
        seen = np.concatenate([history[-1], self.one_hot[command], self.backbone(depth.reshape(self.shape))[0]])
        return self.student(seen[None], [[0.0]])[0].astype(np.float64).clip(-self.limit, self.limit)


class PhpPilot(svm.Pilot):
    """The depth student of Perceptive Humanoid Parkour, after DepthDistillationPolicy of its Holosoma port: the robot's
    own camera, one frame of proprioception, and gravity in the frame of the torso instead of the pelvis."""

    def observe(self, data):
        _, spin, angles, speeds, last = terms(self, data)
        return np.concatenate([last, spin, angles, speeds, -data.xmat[self.at.camera].reshape(3, 3)[2]])


# ------------------------------------------------------------------------------------------- blind, told a velocity
class Blind(svm.Pilot):
    """A controller without eyes that is told a speed ahead, a speed to the left and a turning rate."""

    def __init__(self, release, address, terrain, seed=0):
        self.meta, self.velocity = release.meta, np.array(release.meta["command_velocity"], dtype=np.float64)
        super().__init__(release, address, terrain, seed)

    def look(self, data):
        return None

    def think(self, data, command):
        self.wanted = self.velocity[command]
        return super().think(data, command)


class HolosomaPolicy:
    def __init__(self, directory, meta):
        self.actor = network(directory / "policy.onnx")

    def __call__(self, history, depth, command):
        return self.actor(history[-1:])[0].astype(np.float64)


class HolosomaPilot(Blind):
    """Holosoma's velocity policies.  The terms stand in the order of their names, as its training concatenates them;
    a clock with one phase for each leg, half a period apart, sets the pace of the steps."""

    def reset(self, seed=0):
        super().reset(seed)
        self.phase, self.standing = np.array([0.0, math.pi]), False

    def tick(self):
        """The clock runs while the robot is to move; standing holds both legs at half a period."""
        if not self.wanted.any():
            self.phase, self.standing = np.array([math.pi, math.pi]), True
        elif self.standing:
            self.phase, self.standing = np.array([0.0, math.pi]), False
        else:
            step = 2 * math.pi * self.meta["control_dt"] / self.meta["gait_period"]
            self.phase = np.mod(self.phase + step + math.pi, 2 * math.pi) - math.pi

    def observe(self, data):
        self.tick()
        gravity, spin, angles, speeds, last = terms(self, data)
        ahead, left, turn = self.wanted
        scale = self.meta["obs_scale"]
        return np.concatenate([last, scale["base_ang_vel"] * spin, [turn, ahead, left], np.cos(self.phase), angles,
                               scale["joint_vel"] * speeds, gravity, np.sin(self.phase)])


class GrootPolicy:
    """Two networks for the legs and the waist: one that walks and one that keeps its balance where it stands."""

    def __init__(self, directory, meta):
        self.walk, self.balance = network(directory / "policy.onnx"), network(directory / "balance.onnx")
        self.moves = np.linalg.norm(meta["command_velocity"], axis=1) > meta["balance_below"]

    def __call__(self, history, depth, command):
        answer = (self.walk if self.moves[command] else self.balance)(history.reshape(1, -1))[0]
        return np.append(answer, np.zeros(14))                # the arms are held at their default angles


class GrootPilot(Blind):
    """GR00T's decoupled whole-body control, after run_mujoco_gear_wbc.py: six frames, the oldest first, that start from
    nothing; every frame begins with the command, scaled, and the height and tilt of the body that are asked for."""

    def reset(self, seed=0):
        super().reset(seed)
        self.history = np.zeros((self.frames, self.meta["obs_dim"]))

    def observe(self, data):
        gravity, spin, angles, speeds, last = terms(self, data)
        scale = self.meta["obs_scale"]
        return np.concatenate([self.wanted * scale["command"], [self.meta["height"]], self.meta["tilt"],
                               scale["base_ang_vel"] * spin, gravity, angles, scale["joint_vel"] * speeds, last[:15]])


# ------------------------------------------------------------------------------------------- SONIC
def sampled(motion, times):
    """The frames (n, 36: place, quaternion, joints) of a motion at fractional frame numbers; it holds its last frame."""
    times = np.minimum(times, len(motion) - 1.0)
    before = times.astype(int)
    return between(motion[before], motion[np.minimum(before + 1, len(motion) - 1)], times - before)


def between(one, other, share):
    """Frames between those of two motions: share 0 is `one`, share 1 the other."""
    share, other = share[:, None], other.copy()
    other[(one[:, 3:7] * other[:, 3:7]).sum(axis=1) < 0.0, 3:7] *= -1.0
    out = (1.0 - share) * one + share * other
    out[:, 3:7] /= np.linalg.norm(out[:, 3:7], axis=1, keepdims=True)
    return out


def heading(quat):
    w, i, j, k = quat
    return math.atan2(2 * (w * k + i * j), 1 - 2 * (j * j + k * k))


def crawling_heading(quat):
    """The same for a robot that may be on its hands and knees, where the front of its pelvis looks at the floor: the way that its front and its spine point together."""
    ahead = svm.rotation(quat) @ np.array([1.0, 0.0, 1.0])
    return math.atan2(ahead[1], ahead[0])


def turned(motion, angle):
    """The motion turned to the left about the place where it begins."""
    out, (cos, sin) = motion.copy(), (math.cos(angle), math.sin(angle))
    x, y = (motion[:, :2] - motion[0, :2]).T
    out[:, 0], out[:, 1] = motion[0, 0] + cos * x - sin * y, motion[0, 1] + sin * x + cos * y
    (w, i, j, k), c, s = motion[:, 3:7].T, math.cos(angle / 2), math.sin(angle / 2)
    out[:, 3:7] = np.stack([c * w - s * k, c * i - s * j, c * j + s * i, c * k + s * w], axis=1)
    return out


class SonicPolicy:
    """Three networks: a planner draws the next two seconds of motion, an encoder packs the first 0.9 s of them into 64
    numbers, a decoder moves the robot along.  They are fetched (fetch_sonic.py), not included."""

    def __init__(self, directory, meta):
        held = Path(os.environ.get("SONIC_FILES", Path(__file__).resolve().parent.parent / "third_party" / "sonic"))
        for name, size in meta["networks"].items():
            if not (held / name).is_file() or (held / name).stat().st_size != size:
                raise FileNotFoundError(f"SONIC's networks (865 MB) do not come with this folder, and {held / name} is not one of them: "
                                        "run python humanoid/fetch_sonic.py, or say in SONIC_FILES in which folder they are")
        self.decoder, self.encoder = network(held / "model_decoder.onnx"), network(held / "model_encoder.onnx")
        self.planner = network(held / "planner_sonic.onnx", outputs=2)

    def draw(self, context, mode, speed, way, facing):
        """A motion of 30 frames a second that goes on from the four frames of `context`: `speed` metres per second
        towards `way`, looking towards `facing` (radians in the frame of the context)."""
        frames, count = self.planner(context[None], [speed], [mode], [[math.cos(way), math.sin(way), 0.0]],
                                     [[math.cos(facing), math.sin(facing), 0.0]], [SONIC_SEED], [[0]], np.zeros((1, 4, 3)),
                                     np.zeros((1, 4)), np.ones((1, 11)), [-1.0])
        return frames[0][: int(count[0])].astype(np.float64)

    def __call__(self, history, ahead, command):
        """history: (10, 93) frames of proprioception; ahead: the 1762 numbers of the encoder."""
        parts = np.split(history, (3, 32, 61, 90), axis=1)
        seen = np.concatenate([self.encoder(ahead[None])[0], *(part.ravel() for part in parts)])
        return self.decoder(seen[None])[0].astype(np.float64)


class SonicPilot(svm.Pilot):
    """SONIC.  Ten times a second the planner goes on with the motion it drew before, in the mode, at the speed and in the
    directions that the command stands for; it never sees the robot.  At 50 Hz the tracker is shown ten frames of that
    motion, 0.1 s apart, with the pelvis' orientation relative to the robot's own.

    Two things are ours.  A motion that ends in standing is drawn once, when the command comes, and then held: drawn again
    and again it wanders into odd poses.  And the motion never looks farther off the robot's own heading than `leash`: a
    robot that a wall keeps from turning would else be left behind by it, and `ahead` would no longer be ahead."""

    def __init__(self, release, address, terrain, seed=0):
        self.meta, self.order = release.meta, np.array(release.meta["network_joints"])
        super().__init__(release, address, terrain, seed)

    def reset(self, seed=0):
        super().reset(seed)
        self.plan, self.given, self.facing, self.ticks, self.low, self.rises = None, None, 0.0, 0, 0, 0

    def go_on(self, data, command):
        """Move the plan, 50 frames a second, on to this control step, where it has frame 0; draw it anew if it is time."""
        at, how = self.at, self.meta["planner"]
        if self.plan is None:                                 # it begins with the robot as it stands
            self.plan = np.concatenate([data.qpos[at.root_qpos: at.root_qpos + 7], data.qpos[at.qpos]])[None]
        else:
            self.plan = self.plan[1:] if len(self.plan) > 1 else self.plan
        low = self.meta.get("crawl")
        if command == svm.CRAWL:                              # down, then on; and up again by way of a squat, whatever it is told
            self.low, self.rises = self.low + 1, sum(n for *_, n in low["up"])
            order = next((o[:2] for k, o in enumerate(low["down"]) if self.low <= sum(n for *_, n in low["down"][: k + 1])), [low["mode"], low["speed"]])
        elif self.rises:
            self.low, self.rises = 0, self.rises - 1
            order = next(o[:2] for k, o in enumerate(low["up"]) if self.rises >= sum(n for *_, n in low["up"][k + 1:]))
        else:
            order = None
        towards = heading if order is None else crawling_heading
        off = towards(self.plan[0, 3:7]) - towards(data.qpos[at.root_qpos + 3: at.root_qpos + 7])
        off, leash = math.atan2(math.sin(off), math.cos(off)), math.radians(how["leash"])
        if abs(off) > leash:
            back = math.copysign(leash, off) - off
            self.plan, self.facing = turned(self.plan, back), self.facing + back
        mode, speed, way, turn = self.meta["command_plan"][command] if order is None else (*order, 0.0, 0.0)
        command = command if order is None else tuple(order)
        new, self.given = command != self.given, command
        self.ticks = 0 if new else self.ticks + 1
        if not new and (mode == 0 or self.ticks % how["every"]):
            return
        start, rate = float(how["ahead"]), how["fps"] * self.meta["control_dt"]
        if new or turn:                                       # straight on keeps the heading it had when it was told to
            self.facing = towards(sampled(self.plan, np.array([start]))[0, 3:7]) + math.radians(turn)
        drawn = self.policy.draw(sampled(self.plan, start + np.arange(4) / rate), mode, speed,
                                 self.facing + math.radians(way), self.facing)
        drawn = sampled(drawn, np.arange(int((len(drawn) - 1) / rate) + 1) * rate)
        steps = np.arange(float(len(drawn)))
        drawn = between(sampled(self.plan, start + steps), drawn, np.minimum(steps / how["fade"], 1.0))
        self.plan = np.concatenate([sampled(self.plan, np.arange(start)), drawn])

    def ahead(self, data):
        """What the encoder reads: where the motion is to be, 0 to 0.9 s from now."""
        times, dt, order = 5.0 * np.arange(10), self.meta["control_dt"], self.order
        shown, after = sampled(self.plan, times), sampled(self.plan, times + 1.0)
        own = svm.rotation(data.qpos[self.at.root_qpos + 3: self.at.root_qpos + 7])
        out = np.zeros(1762)                                  # its first number, 0, says that a robot's motion follows
        out[4:294] = shown[:, 7:][:, order].ravel()
        out[294:584] = (after - shown)[:, 7:][:, order].ravel() / dt
        out[601:661] = np.array([(own.T @ svm.rotation(quat))[:, :2] for quat in shown[:, 3:7]]).ravel()
        return out

    def observe(self, data):
        gravity, spin, angles, speeds, last = terms(self, data)
        return np.concatenate([spin, angles[self.order], speeds[self.order], last, gravity])

    def think(self, data, command):
        self.go_on(data, int(command))
        seen = self.observe(data)[None]
        self.history = np.repeat(seen, self.frames, axis=0) if self.history is None else np.concatenate([self.history[1:], seen])
        self.last_action = self.policy(self.history, self.ahead(data), int(command))
        answer = np.empty(len(self.order))
        answer[self.order] = self.last_action                 # the networks count the joints in an order of their own
        return self.targets(answer)


class RelayPolicy:
    """Two controllers for one robot: `feet` and `knees`, each a policy directory of its own beside this one."""

    def __init__(self, directory, meta):
        self.parts = {part: svm.Release(meta["assets"], (directory / where).resolve()) for part, where in meta["parts"].items()}


class RelayPilot:
    """A robot that goes from hand to hand: `feet` has it, but while it is told to crawl `knees` does.  On the other side `feet` takes it over as it is, on its hands
    and knees, and gets up.  Each brings the gains of its motors, which a real G1 takes with every command too."""

    moves_itself, closed = False, None

    def __init__(self, release, model, address, terrain, seed=0):
        self.meta, self.policy, self.at, self.terrain, self.model, self.parts, self.gains = release.meta, release.policy, address, terrain, model, {}, {}
        for part, own in release.policy.parts.items():
            self.parts[part] = own.pilot(model, address, terrain, seed)
            self.gains[part] = model.actuator_gainprm[address.actuator].copy(), model.actuator_biasprm[address.actuator].copy()
        self.reset(seed)

    def reset(self, seed=0):
        self.seed, self.now = seed, None
        self.take("feet")

    def take(self, part):
        """Hand the robot to one of the two, which remembers nothing of what it did before."""
        self.now = part
        self.model.actuator_gainprm[self.at.actuator], self.model.actuator_biasprm[self.at.actuator] = self.gains[part]
        self.parts[part].reset(self.seed)

    def think(self, data, command):
        wanted = "knees" if command == svm.CRAWL else "feet"
        if wanted != self.now:
            self.take(wanted)
        return self.parts[self.now].think(data, command)

    def __getattr__(self, name):                              # what others ask of a pilot (image, rays, mount, last_action): of the one who has the robot
        if name in ("parts", "now"):
            raise AttributeError(name)
        return getattr(self.parts[self.now], name)


class AgilePolicy:
    def __init__(self, directory, meta):
        self.actor = network(directory / "policy.onnx")

    def __call__(self, history, depth, command):
        return self.actor(history.reshape(1, -1))[0].astype(np.float64)


class AgilePilot(Blind):
    """Agile's six frames of proprioception. The gait clock follows the smoothed command and stops at rest."""

    def reset(self, seed=0):
        super().reset(seed)
        self.phase, self.filtered = math.pi / 2, np.zeros(3)

    def observe(self, data):
        weight, clock = self.meta["cmd_ema"], self.meta["gait_clock"]
        self.filtered = weight * self.wanted + (1.0 - weight) * self.filtered
        ahead, left, turn = self.filtered
        speed = math.hypot(ahead, left) + 0.35 * abs(turn)
        if speed < 0.12:
            self.phase = math.pi / 2
        else:
            frequency = min(clock["f_max"], clock["f_min"] + clock["f_slope"] * speed)
            self.phase = (self.phase + math.tau * frequency * self.meta["control_dt"]) % math.tau
        gravity, spin, angles, speeds, last = terms(self, data)
        scale = self.meta["obs_scale"]
        return np.concatenate([gravity, scale["base_ang_vel"] * spin, angles, scale["joint_vel"] * speeds,
                               last, self.filtered, [math.sin(self.phase), math.cos(self.phase)]])


FAMILIES = {"php_student": (PhpPolicy, PhpPilot), "holosoma_velocity": (HolosomaPolicy, HolosomaPilot),
            "groot_decoupled": (GrootPolicy, GrootPilot), "sonic": (SonicPolicy, SonicPilot), "relay": (RelayPolicy, RelayPilot),
            "agile_wct": (AgilePolicy, AgilePilot)}


# ------------------------------------------------------------------------------------------- what svm.py asks for
def load(directory, own, robot, assets=svm.ASSETS):
    """(meta, policy) of the guest in `directory`: `own` is its meta.json, `robot` that of the release, `assets` the folder of the release."""
    differ = [key for key in MUST_AGREE if not svm.same(robot[key], own[key])]
    if differ or len(own["commands"]) != len(robot["commands"]):
        raise ValueError(f"the controller in {directory} was made for another robot or other commands: {differ}")
    taken = [key for key in own if key in robot and key not in OWN and not svm.same(robot[key], own[key])]
    if taken:
        raise ValueError(f"the controller in {directory} would change what is the same for everybody: {', '.join(taken)}")
    meta = {**robot, **own, **({"assets": str(assets)} if "parts" in own else {})}
    return meta, FAMILIES[own["family"]][0](Path(directory), meta)


def pilot(release, model, address, terrain, seed=0):
    """The guest at the controls of the robot at `address`, whose servos get its gains; their torque limits stay."""
    if "parts" in release.meta:                               # each of its parts brings its own
        return FAMILIES[release.meta["family"]][1](release, model, address, terrain, seed)
    stiffness, damping = np.array(release.meta["stiffness"]), np.array(release.meta["damping"])
    model.actuator_gainprm[address.actuator, 0] = stiffness
    model.actuator_biasprm[address.actuator, 1], model.actuator_biasprm[address.actuator, 2] = -stiffness, -damping
    return FAMILIES[release.meta["family"]][1](release, address, terrain, seed)
