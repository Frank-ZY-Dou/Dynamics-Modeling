"""The Unitree G1 of the SVM release, taken out of its compiled scene and put into other MuJoCo models.

The release ships the robot only as model.mjb, a compiled scene with one robot, a plane and sixteen movable boxes.
`Template` reads that scene and writes the robot back as an MjSpec, so that any number of copies can be attached to
our own arenas.  `Template.match` then compares every copied parameter with the original, field by field, and
restores the original value wherever the compiler changed it.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

DEGREES = 180.0 / math.pi
FREE, HINGE = mujoco.mjtJoint.mjJNT_FREE, mujoco.mjtJoint.mjJNT_HINGE
YES, NO = mujoco.mjtLimited.mjLIMITED_TRUE, mujoco.mjtLimited.mjLIMITED_FALSE

# Model arrays that define the robot, by the kind of object that indexes them.
FIELDS = {
    "body": ("body_pos", "body_quat", "body_ipos", "body_iquat", "body_mass", "body_inertia", "body_gravcomp"),
    "jnt": ("jnt_type", "jnt_pos", "jnt_axis", "jnt_stiffness", "jnt_stiffnesspoly", "jnt_range", "jnt_limited",
            "jnt_margin", "jnt_solref", "jnt_solimp", "jnt_actfrclimited", "jnt_actfrcrange", "jnt_actgravcomp"),
    "dof": ("dof_armature", "dof_damping", "dof_dampingpoly", "dof_frictionloss", "dof_solref", "dof_solimp"),
    "geom": ("geom_type", "geom_size", "geom_pos", "geom_quat", "geom_contype", "geom_conaffinity", "geom_condim",
             "geom_priority", "geom_friction", "geom_solmix", "geom_solref", "geom_solimp", "geom_margin",
             "geom_gap"),
    "actuator": ("actuator_trntype", "actuator_dyntype", "actuator_gaintype", "actuator_biastype",
                 "actuator_dynprm", "actuator_gainprm", "actuator_biasprm", "actuator_ctrllimited",
                 "actuator_ctrlrange", "actuator_forcelimited", "actuator_forcerange", "actuator_gear",
                 "actuator_damping", "actuator_dampingpoly", "actuator_armature", "actuator_delay",
                 "actuator_ctrlspec"),
}
# Arrays the engine derives from those above.
DERIVED = {"body": ("body_invweight0", "body_subtreemass"), "dof": ("dof_invweight0", "dof_M0")}
SURFACE = ("geom_condim", "geom_priority", "geom_friction", "geom_solmix", "geom_solref", "geom_solimp",
           "geom_margin", "geom_gap")


def bare(name):
    return name.split("/")[-1]


def _fill(element, field, values):
    """Set a spec field that is a scalar in some MuJoCo versions and [linear, higher orders] in others."""
    if not hasattr(element, field):
        return
    size = np.size(getattr(element, field))
    if np.ndim(getattr(element, field)) == 0:
        setattr(element, field, float(values[0]))
    else:
        full = np.zeros(size)
        full[: len(values)] = values
        setattr(element, field, full)


def _orders(model, linear, higher, index):
    """A coefficient with its higher orders, where this MuJoCo version has them."""
    rest = getattr(model, higher)[index] if hasattr(model, higher) else ()
    return [float(getattr(model, linear)[index]), *map(float, rest)]


class Template:
    """The robot of a compiled scene whose root is body `root` and whose gyro writes at `gyro_adr`."""

    def __init__(self, model, root, gyro_adr):
        m = self.model = model
        self.root = root
        self.bodies = [b for b in range(m.nbody) if m.body_rootid[b] == root]
        inside = set(self.bodies)
        self.joints = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) in inside]
        self.geoms = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in inside]
        self.sites = [s for s in range(m.nsite) if int(m.site_bodyid[s]) in inside]
        self.gyro = next(s for s in range(m.nsensor) if int(m.sensor_adr[s]) == gyro_adr)
        self.planes = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE]
        if m.neq or m.ntendon or m.npair:
            raise NotImplementedError(f"equalities {m.neq}, tendons {m.ntendon}, contact pairs {m.npair}")
        if any(m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH for g in self.geoms):
            raise NotImplementedError("the robot has mesh geoms")
        if self.sensor_type != mujoco.mjtSensor.mjSENS_GYRO:
            raise ValueError(f"the sensor at {gyro_adr} is {self.sensor_type!r}, not a gyro")

    @property
    def sensor_type(self):
        return mujoco.mjtSensor(int(self.model.sensor_type[self.gyro]))

    def label(self, kind, index):
        """The robot's own name of an object; unnamed ones are numbered."""
        return bare(getattr(self.model, kind)(int(index)).name) or f"{kind}{index}"

    def spec(self, group, rgba, limbs=(), limb_group=1):
        """One robot as a spec of its own, its geoms in `group`, drawn in `rgba`.

        limbs: (body, start, end, radius) of shapes that cameras see in `limb_group` and nothing collides with."""
        m = self.model
        spec = mujoco.MjSpec()
        spec.compiler.degree = True
        made = {}
        for b in self.bodies:
            parent = spec.worldbody if b == self.root else made[int(m.body_parentid[b])]
            body = made[b] = parent.add_body(name=self.label("body", b), pos=m.body_pos[b], quat=m.body_quat[b])
            body.mass = float(m.body_mass[b])
            body.ipos, body.iquat = m.body_ipos[b], m.body_iquat[b]
            body.inertia = m.body_inertia[b]
            body.explicitinertial = True
            body.gravcomp = float(m.body_gravcomp[b])
        for j in self.joints:
            self._add_joint(made[int(m.jnt_bodyid[j])], j)
        for g in self.geoms:
            geom = made[int(m.geom_bodyid[g])].add_geom(
                name=self.label("geom", g), type=mujoco.mjtGeom(int(m.geom_type[g])), size=m.geom_size[g],
                pos=m.geom_pos[g], quat=m.geom_quat[g])
            geom.contype, geom.conaffinity = int(m.geom_contype[g]), int(m.geom_conaffinity[g])
            geom.condim, geom.priority = int(m.geom_condim[g]), int(m.geom_priority[g])
            geom.friction, geom.solmix = m.geom_friction[g], float(m.geom_solmix[g])
            geom.solref, geom.solimp = m.geom_solref[g], m.geom_solimp[g]
            geom.margin, geom.gap = float(m.geom_margin[g]), float(m.geom_gap[g])
            geom.group, geom.rgba = group, rgba
        for i, (b, start, end, radius) in enumerate(limbs):
            start, end = np.asarray(start, float), np.asarray(end, float)
            if np.linalg.norm(end - start) > 1e-6:
                limb = made[b].add_geom(name=f"limb_{i:02d}", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                                        size=[radius, 0.0, 0.0], fromto=[*start, *end])
            else:
                limb = made[b].add_geom(name=f"limb_{i:02d}", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                                        size=[radius, 0.0, 0.0], pos=start)
            limb.contype = limb.conaffinity = 0
            limb.group, limb.rgba = limb_group, rgba
        for s in self.sites:
            made[int(m.site_bodyid[s])].add_site(name=self.label("site", s), pos=m.site_pos[s], quat=m.site_quat[s],
                                                 group=5)
        for e in range(m.nexclude):
            first, second = int(m.exclude_signature[e]) >> 16, int(m.exclude_signature[e]) & 0xFFFF
            if first in made and second in made:
                spec.add_exclude(bodyname1=self.label("body", first), bodyname2=self.label("body", second))
        spec.add_sensor(name=self.label("sensor", self.gyro), type=self.sensor_type,
                        objtype=mujoco.mjtObj.mjOBJ_SITE, objname=self.label("site", m.sensor_objid[self.gyro]))
        for a in range(m.nu):
            self._add_actuator(spec, a)
        return spec

    def _add_joint(self, body, j):
        m = self.model
        kind = mujoco.mjtJoint(int(m.jnt_type[j]))
        if kind not in (FREE, HINGE):
            raise NotImplementedError(f"joint type {kind!r}")
        joint = body.add_joint(name=self.label("joint", j), type=kind)
        dof, q = int(m.jnt_dofadr[j]), int(m.jnt_qposadr[j])
        joint.armature = float(m.dof_armature[dof])
        joint.frictionloss = float(m.dof_frictionloss[dof])
        _fill(joint, "damping", _orders(m, "dof_damping", "dof_dampingpoly", dof))
        if kind == FREE:
            return
        joint.pos, joint.axis = m.jnt_pos[j], m.jnt_axis[j]
        joint.range = m.jnt_range[j] * DEGREES
        joint.limited = YES if m.jnt_limited[j] else NO
        joint.margin = float(m.jnt_margin[j])
        joint.ref = float(m.qpos0[q]) * DEGREES
        joint.springref = float(m.qpos_spring[q]) * DEGREES
        _fill(joint, "stiffness", _orders(m, "jnt_stiffness", "jnt_stiffnesspoly", j))
        joint.solref_limit, joint.solimp_limit = m.jnt_solref[j], m.jnt_solimp[j]
        joint.solref_friction, joint.solimp_friction = m.dof_solref[dof], m.dof_solimp[dof]
        joint.actfrclimited = YES if m.jnt_actfrclimited[j] else NO
        joint.actfrcrange = m.jnt_actfrcrange[j]

    def _add_actuator(self, spec, a):
        m = self.model
        if m.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT or m.actuator_dyntype[a] != mujoco.mjtDyn.mjDYN_NONE:
            raise NotImplementedError(f"actuator {a} is not a stateless joint actuator")
        act = spec.add_actuator(name=self.label("actuator", a), trntype=mujoco.mjtTrn.mjTRN_JOINT,
                                target=self.label("joint", m.actuator_trnid[a, 0]))
        act.gaintype = mujoco.mjtGain(int(m.actuator_gaintype[a]))
        act.biastype = mujoco.mjtBias(int(m.actuator_biastype[a]))
        act.gainprm, act.biasprm = m.actuator_gainprm[a], m.actuator_biasprm[a]
        act.ctrllimited = YES if m.actuator_ctrllimited[a] else NO
        act.ctrlrange = m.actuator_ctrlrange[a]
        act.forcelimited = YES if m.actuator_forcelimited[a] else NO
        act.forcerange = m.actuator_forcerange[a]
        act.gear = m.actuator_gear[a]
        if hasattr(m, "actuator_damping"):
            _fill(act, "damping", _orders(m, "actuator_damping", "actuator_dampingpoly", a))
        if hasattr(m, "actuator_armature") and hasattr(act, "armature"):
            act.armature = float(m.actuator_armature[a])

    def _pairs(self, model, prefix):
        """(indices in the original, indices in `model`) of the robot's bodies, joints, dofs, geoms, actuators."""
        m = self.model

        def ids(kind, originals):
            return [getattr(model, kind)(prefix + self.label(kind, i)).id for i in originals]

        def dofs(source, joints):
            return [int(source.jnt_dofadr[j]) + k for j in joints for k in range(6 if source.jnt_type[j] == FREE else 1)]

        joints = ids("joint", self.joints)
        actuators = list(range(m.nu))
        return {"body": (self.bodies, ids("body", self.bodies)), "jnt": (self.joints, joints),
                "dof": (dofs(m, self.joints), dofs(model, joints)), "geom": (self.geoms, ids("geom", self.geoms)),
                "actuator": (actuators, ids("actuator", actuators))}

    def match(self, model, prefix):
        """Compare the copy named `prefix` with the original and restore what differs.

        Returns {field: largest difference before it was restored}; call `mj_setConst` afterwards."""
        changed = {}
        for kind, (here, there) in self._pairs(model, prefix).items():
            for field in FIELDS[kind]:
                if not hasattr(self.model, field) or not np.size(getattr(self.model, field)):
                    continue
                want, array = getattr(self.model, field)[here], getattr(model, field)
                gap = float(np.max(np.abs(np.asarray(array[there], float) - np.asarray(want, float)), initial=0.0))
                if gap > 0.0:
                    changed[field] = gap
                    array[there] = want
        return changed

    def derived_gap(self, model, prefix):
        """{field: largest relative difference} of what the engine computes from the parameters."""
        out = {}
        pairs = self._pairs(model, prefix)
        for kind, fields in DERIVED.items():
            here, there = pairs[kind]
            for field in fields:
                want, got = getattr(self.model, field)[here], getattr(model, field)[there]
                out[field] = float(np.max(np.abs(got - want) / np.maximum(np.abs(want), 1e-12)))
        return out


def copy_options(source, target):
    """Give `target` every physics option of `source` (both MjOption)."""
    for name in dir(source):
        if name.startswith("_"):
            continue
        value = getattr(source, name)
        if callable(value):
            continue
        if isinstance(value, np.ndarray):
            getattr(target, name)[:] = value
        else:
            setattr(target, name, value)


def copy_surface(source, geom, target, geoms):
    """Give the `geoms` of `target` the contact parameters of one geom of `source`."""
    for field in SURFACE:
        getattr(target, field)[geoms] = getattr(source, field)[geom]
