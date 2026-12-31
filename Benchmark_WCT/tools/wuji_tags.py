"""Separate contact experiment. The ordinary benchmark and its leaderboard are unchanged."""

import argparse
import copy
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from contextlib import contextmanager
import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / "humanoid" / "svm.py").is_file():
    sys.path[:0] = [str(ROOT / "humanoid"), str(ROOT / "benchmark")]
import game  # noqa: E402
import play  # noqa: E402
import svm  # noqa: E402

ROLES = ("chaser", "evader")
SIDES = ("left", "right")
HAND_ROT = (2**-0.5, 0, -(2**-0.5), 0)
TARGETS = {
    "thumb": (0.30, -0.35, 0.28, 0.32),
    "index_finger": (0.38, -0.04, 0.50, 0.30),
    "middle_finger": (0.46, 0, 0.58, 0.34),
    "ring_finger": (0.54, 0.03, 0.64, 0.38),
    "pinky": (0.62, 0.06, 0.68, 0.40),
}


def targets(side):
    return {
        side[0] + "_" + finger + "_" + part: x
        for finger, vs in TARGETS.items()
        for x, part in zip(
            vs,
            ("cmc_flex", "cmc_abd", "mcp", "ip")
            if finger == "thumb"
            else ("mcp_flex", "mcp_abd", "pip", "dip"),
        )
    }


def mount(base, group, source, side, proxy):
    """Mount a left or right contact model in the G1 wrist frame, in metres."""
    # Preserve the upstream contact meshes, inertials, actuator limits and adjacent-link exclusions.
    root = ET.parse(source / "mjcf" / (side + ".xml")).getroot()
    # The scene owns the solver. MJCF options for a free standing hand must not override it.
    root.remove(root.find("option"))
    directory = source / "meshes" / side
    root.find("compiler").set("meshdir", str(directory.resolve()) + "/")
    for b in root.iter("body"):
        for g in list(b.findall("geom")):
            if g.get("contype") == "0" and g.get("conaffinity") == "0":
                b.remove(g)
            else:
                if proxy:
                    # Exploratory inertial control. Every WUJI link and motor stays dynamic.
                    g.set("contype", "0")
                    g.set("conaffinity", "0")
                g.set("name", "solid_" + b.get("name"))
                g.set("group", str(group))
    hand = mj.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    frame = base.body(side + "_wrist_yaw_link").add_frame(pos=[0.0415, 0, 0], quat=HAND_ROT)
    base.attach(hand, prefix="wh" + side[0] + "_", frame=frame)
    return hand


def augment(builder, handpath, proxy):
    template = copy.copy(builder)
    stock = {k + "_hand_collision" for k in SIDES}
    template.geoms = [g for g in builder.geoms if builder.label("geom", g) not in stock]
    assert len(template.geoms) == len(builder.geoms) - 2
    if proxy:
        template.geoms = list(builder.geoms)
    build = template.spec
    hold = []

    def changed(group, rgba, *args):
        one = build(group, rgba, *args)
        for side in SIDES:
            hold.append(mount(one, group, handpath, side, proxy))
        return one

    template.spec = changed
    return template


def names(m):
    return [m.body(int(i)).name for i in m.geom_bodyid]


def effector(s, hand):
    if hand:
        return any(
            s.startswith("chaser/wh" + k + "_" + k + "_") and not s.endswith("_mount") for k in "lr"
        )
    return s in ("chaser/left_wrist_yaw_link", "chaser/right_wrist_yaw_link")


class Probe:
    """Observe every physics substep for which game.play considers the chaser upright.

    Hooks are local to one interpreter during game.play. Run parallel games in
    separate processes. Do not mix this diagnostic with a leaderboard run.
    """

    def __init__(self, hand, step, proxy=False):
        self.proxy = proxy
        self.hand, self.step = hand, step
        self.first = None
        self.tag = None
        self.at_tag = None

    def build(self, original, release, spec, robots, *args, **kw):
        assert not kw.get("hands") and not kw.get("sees")
        load = copy.copy(release)
        if self.hand:
            load.template = augment(release.template, self.hand, self.proxy)
        world, report = original(load, spec, robots, *args, **dict(kw, timestep=self.step))
        m = world.model
        self.world = world
        self.geom = names(m)
        self.owner = [
            (1 if b.startswith("chaser/") else 2 if b.startswith("evader/") else 0) for b in self.geom
        ]
        self.legal = [effector(b, self.hand and not self.proxy) for b in self.geom]
        assert abs(world.dt - world.substeps * self.step) < 1e-10
        self.mass = float(m.body_subtreemass[m.body("chaser/pelvis").id])
        if self.hand:
            assert m.nq == 152 and m.nu == 138
            for role in ROLES:
                for side in SIDES:
                    idx = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, role + "/" + side + "_hand_collision")
                    assert (idx >= 0) == self.proxy
            if not self.proxy:
                assert sum(self.legal) == 52
            else:
                assert all(
                    not (m.geom_contype[i] or m.geom_conaffinity[i])
                    for i, s in enumerate(self.geom)
                    if "/wh" in s
                )
                assert abs(self.mass - 34.716742) < 1e-5
            ids = []
            values = []
            ctrl = []
            for role in ROLES:
                for side in SIDES:
                    for label, val in targets(side).items():
                        j = m.joint(role + "/wh" + side[0] + "_" + label).id
                        ids.append(int(m.jnt_qposadr[j]))
                        values.append(val)
                        (a,) = np.flatnonzero(m.actuator_trnid[:, 0] == j)
                        assert (
                            m.jnt_range[j, 0] <= val <= m.jnt_range[j, 1]
                            and m.actuator_forcerange[a, 1] > 0
                        )
                        ctrl.append(int(a))
            self.finger = ids
            old = world.settle

            def settle():
                world.data.qpos[ids] = values
                world.data.ctrl[ctrl] = values
                old()
                self.initial = world.data.qpos.copy()

            world.settle = settle
        if not self.hand or self.proxy:
            # The standard model has exactly one collision sphere on each wrist yaw link.
            hands = [
                i
                for i, ok in enumerate(self.legal)
                if ok and (m.geom_contype[i] or m.geom_conaffinity[i])
            ]
            assert {m.geom(i).name for i in hands} == {"chaser/" + s + "_hand_collision" for s in SIDES}
        return world, report

    def mapping(self):
        """Indices for each robot, in root, G1, left finger and right finger order."""
        m = self.world.model
        grouped = []
        for role in ROLES:
            at = self.world.pilots[role].at
            names29 = [
                m.joint(j).name.split("/", 1)[1]
                for j in range(m.njnt)
                if m.jnt_type[j] == 3
                and m.joint(j).name.startswith(role + "/")
                and "/wh" not in m.joint(j).name
            ]
            assert len(names29) == 29
            names69 = names29 + ([k for side in SIDES for k in targets(side)] if self.hand else [])
            js = [
                m.joint(role + "/" + (name if i < 29 else "wh" + name[0] + "_" + name)).id
                for i, name in enumerate(names69)
            ]
            s = list(range(at.root_qpos, at.root_qpos + 7)) + m.jnt_qposadr[js].tolist()
            grouped.append(s)
        return names69, grouped

    def touch(self, w):
        d = w.data
        # A constrained palm or finger touch counts even if the other robot falls.
        for i, (a, b) in enumerate(d.contact.geom.tolist()):
            if a < 0 or b < 0 or self.owner[a] + self.owner[b] != 3:
                continue
            if self.owner[a] == 2:
                a, b = b, a
            c = d.contact[i]
            if c.exclude or c.efc_address < 0 or c.dist > 0:
                continue
            row = dict(
                t=round(float(d.time), 6),
                geom=[a, b],
                part=[self.geom[a], self.geom[b]],
                dist=float(c.dist),
                xyz=c.pos.tolist(),
            )
            if self.first is None:
                self.first = row
            if self.legal[a]:
                if self.tag is None:
                    self.tag = row
                    self.at_tag = d.qpos.copy()
                    self.at_vel = d.qvel.copy()
                    self.at_ctrl = d.ctrl.copy()
                return True
        return None

    @contextmanager
    def hooks(self):
        build, touch = svm.build, game.touching
        svm.build = lambda *args, **kw: self.build(build, *args, **kw)
        game.touching = self.touch
        try:
            yield
        finally:
            svm.build, game.touching = build, touch


def run(assets, hand, arena, seed, brains, body, step=0.002, duration=30, path=None, proxy=False):
    registry = play.registered(arena)
    entry = registry[body]
    policy = svm.Release(str(assets), entry["policy"])
    loc = path or (Path(play.__file__).parent.parent / "arena" / (play.ARENAS[arena] + ".xml"))
    probe = Probe(hand, step, proxy)
    with probe.hooks():
        report, w, q, decisions = game.play(
            policy,
            entry["moves"],
            seed,
            dict(zip(ROLES, brains)),
            "plate",
            0.30,
            duration,
            spot_turns=entry["spot_turns"],
            arena=loc,
            proven=entry["doors"],
            motion=entry["motion"],
        )
    assert np.isfinite(q).all() and not np.any(w.data.warning.number)
    assert (report["outcome"] == "tag") == (probe.tag is not None)
    if probe.tag:
        assert abs(report["seconds"] - probe.tag["t"]) <= 0.00051
    report.update(
        first=probe.first,
        tag=probe.tag,
        kg=probe.mass,
        timestep=step,
        controller=body,
        arena=arena,
        hand="proxy" if proxy else "wuji" if hand else "stock",
    )
    return probe, report, w, np.array(q), decisions


def save(probe, row, w, q, decisions, where, save_trace=True):
    where = Path(where)
    joints, order = probe.mapping()
    row["moment"] = round(float(w.data.time), 6)
    row["joint_order"] = joints
    if probe.hand:
        row["finger_range_rad"] = np.ptp(q[:, probe.finger], axis=0).round(6).tolist()
    if save_trace:
        times = np.minimum(0.02 + 0.04 * np.arange(len(q)), row["moment"])
        if probe.tag:
            keep = times < row["seconds"] - 0.0001
            times = np.r_[times[keep], probe.tag["t"]]
            q = np.vstack([q[keep], probe.at_tag])
        assert len(q) == len(times) and (np.diff(times) > 0).all()
        # Include the exact solved configuration at the first tag, even between replay ticks.
        np.savez_compressed(
            str(where) + ".npz",
            time=times,
            qpos=q,
            order=order,
            start=getattr(probe, "initial", np.empty(0)),
            contact_v=getattr(probe, "at_vel", np.empty(0)),
            contact_u=getattr(probe, "at_ctrl", np.empty(0)),
        )
        Path(str(where) + ".jsonl").write_text("".join(json.dumps(x) + "\n" for x in decisions))
    Path(str(where) + ".json").write_text(json.dumps(row, allow_nan=False, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assets", type=Path, default=svm.ASSETS, help="G1 SVM assets directory")
    ap.add_argument("--hand", choices=["stock", "wuji", "proxy"], required=True)
    ap.add_argument("--wuji", type=Path, help="WUJI hand2/hand2_2 directory (wuji and proxy)")
    ap.add_argument("--arena", choices=sorted(play.ARENAS), default="quad12")
    ap.add_argument("--seed", type=int, default=87100)
    ap.add_argument(
        "--match",
        choices=["rules,search", "search,rules", "rules,rules", "search,search"],
        default="rules,search",
    )
    ap.add_argument("--body", choices=["platforms", "platforms-crawl"], default="platforms")
    ap.add_argument("--ms", type=int, choices=(1, 2), default=2, help="solver step in ms")
    ap.add_argument("--out", type=Path, required=True, help="new folder for one chase")
    ap.add_argument("--trace", action="store_true", help="also write the state and player decisions")
    args = ap.parse_args()
    if not __debug__:
        ap.error("Keep validation enabled. Run without -O.")
    if args.hand != "stock":
        if not args.wuji or not all((args.wuji / "mjcf" / (s + ".xml")).is_file() for s in SIDES):
            ap.error("Supply --wuji with both mjcf/left.xml and mjcf/right.xml below it.")
    elif args.wuji:
        ap.error("The stock condition does not take --wuji.")
    if args.out.exists():
        ap.error("--out must be a new directory")
    probe, row, world, q, d = run(
        args.assets,
        args.wuji,
        args.arena,
        args.seed,
        args.match.split(","),
        args.body,
        args.ms / 1000,
        proxy=args.hand == "proxy",
    )
    row["mujoco_version"] = mj.__version__
    args.out.mkdir(parents=True)
    save(probe, row, world, q, d, args.out / "chase", args.trace)
    print(
        json.dumps(
            {
                key: row[key]
                for key in ("arena", "players", "seed", "hand", "outcome", "seconds", "first", "tag")
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
