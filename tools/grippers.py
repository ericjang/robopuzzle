# /// script
# requires-python = ">=3.10"
# dependencies = ["mujoco>=3.2", "numpy>=1.26"]
# ///
"""Generalize the grasp pipeline to ANY parallel-jaw gripper (piper, yam, ...).

Everything hardware-specific is captured in a `GripperSpec`: the robot scene to
merge, the per-arm joint/link/finger/actuator names, the open/close commands, a
ready arm pose, an optional gripper-actuator override, and the GRASP GEOMETRY
(L_TCP, jaw width, finger box dims). The rest of the stack -- DLS IK, the
navigate/pick/place skills (`mobile_piper.MobilePiperSession`), and the antipodal
grasp sampler (`grasp_sampling`) -- is then parameterized by the spec.

Both form factors share the mobile-base chassis (base joints joint_x/y/th/lift_z,
body `mobile_base`, cameras center_cam/wrist_cam_*), so only the ARM + GRIPPER
differ. Conveniently both use arm joint names joint1..6 under `<side>/`, so the
DLS IK is unchanged; only link/finger/gripper names and the gripper geometry move
into the spec.
"""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import mujoco
import numpy as np

import tools.mobile_piper as MP
from tools.mobile_piper import (Idx, ARM_JOINTS, MobilePiperSession, CTRL_DT,
                                _jid, _aid, _bid, _subtree, patch_finger_contacts)

_PKG = Path(__file__).resolve().parent.parent          # the scene151_pickplace package
PIPER_XML = str(_PKG / "assets" / "robot" / "scene.xml")   # bundled robot (self-contained)
YAM_XML = str(_PKG / "assets" / "robot" / "yam_scene.xml")  # not bundled (piper-only pkg)


@dataclasses.dataclass
class GripperSpec:
    name: str
    robot_xml: str
    ee_link: str                       # wrist/flange body (relative): link6 / link_6
    finger_links: tuple                # the two finger bodies (relative)
    gripper_joint: str                 # finger joint whose qpos we read (relative)
    grip_open: float                   # gripper ctrl to OPEN
    grip_closed: float                 # gripper ctrl to CLOSE (firm)
    ready_arm: tuple                   # 6-dof ready pose
    l_tcp: float                       # link6 -> fingertip midpoint along tool +z
    jaw_max: float                     # usable parallel-jaw opening
    # TCP transform: grasp-frame (z=approach, y=jaw) expressed in the ee/link6
    # frame. tcp_p = TCP position in link6; tcp_R = grasp-frame axes in link6.
    # Default (None) = identity rotation + [0,0,l_tcp] (a simple piper-like jaw).
    tcp_R: tuple = None
    tcp_p: tuple = None
    finger_len: float = 0.045
    finger_th: float = 0.013
    finger_w: float = 0.022
    gripper_act: str = "gripper"
    base_body: str = "mobile_base"
    robot_yaw: float = math.pi / 2
    gripper_fix: dict | None = None     # gripper-actuator override applied on merge
    arm_fix: dict | None = None         # arm-actuator override (stiffer servo)
    # YAM-style contact-sphere pads added to the fingertips: a grid of small
    # spheres on the inner gripping face (+z in the finger frame) giving a
    # multi-point contact patch that resists the object pivoting/slipping out.
    # dict(r, z, xs, ys, friction, condim) or None.
    sphere_pads: dict | None = None


PIPER = GripperSpec(
    name="piper", robot_xml=PIPER_XML, ee_link="link6",
    finger_links=("link7", "link8"), gripper_joint="joint7",
    grip_open=0.075, grip_closed=-0.025,        # widened jaw travel (was 0.035) so the
    #                                             gripper opens wide enough for scene-151
    #                                             objects up to ~120 mm (fruit/jars/etc.)
    ready_arm=(0.0, 1.25, -1.30, 0.0, 0.75, 0.0),
    l_tcp=0.135, jaw_max=0.13,
    gripper_fix={"ctrlrange": [-0.025, 0.075],
                 "gainprm": [120.0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                 "biasprm": [0, -120.0, -8.0, 0, 0, 0, 0, 0, 0, 0]})

# YAM: probed -- L_TCP 0.0605, jaws open to ~96mm (OPEN=ctrl .0495, CLOSE=0), the
# Amazon abc grippy multi-sphere pads. ready_arm found by IK (see _find_ready).
YAM = GripperSpec(
    name="yam", robot_xml=YAM_XML, ee_link="link_6",
    # the actual grippy pads live in lf_down/rf_down (~5cm past the finger base),
    # so TCP + contact sensing use those bodies.
    finger_links=("lf_down", "rf_down"), gripper_joint="left_finger",
    grip_open=0.0495, grip_closed=0.0,
    ready_arm=(0.0, 1.4, 1.4, 0.0, 1.3, 0.0),
    l_tcp=0.0605, jaw_max=0.085, finger_len=0.05,
    # measured: pad midpoint at [0,-0.044,0.0605] in link6, jaw axis = link6 +x,
    # approach tilted 36deg toward -y.
    tcp_p=(0.0, -0.044, 0.0605),
    tcp_R=((0.0, 1.0, 0.0), (-0.809, 0.0, -0.588), (-0.588, 0.0, 0.809)),
    gripper_fix=None,
    # the YAM arm is ~4x heavier than piper but ships with half the gain and low
    # force limits, so the position servo can't track an IK target (8cm error).
    # Stiffen it so move_pose_interp actually reaches the commanded grasp pose.
    arm_fix={"gainprm": [200.0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
             "biasprm": [0, -200.0, -12.0, 0, 0, 0, 0, 0, 0, 0],
             "forcerange": [-300.0, 300.0]})

# piper with YAM-style contact-sphere pads ported onto link7/link8: a 3x3 grid of
# 2.5mm spheres on each finger's inner face (+z), protruding ~2.5mm past the box
# pad, with high sliding + torsional friction (condim 4) -- multi-point grip.
PIPER_PADS = dataclasses.replace(
    PIPER, name="piper_pads",
    sphere_pads={"r": 0.003, "z": 0.004,                # +z proud enough to contact
                 "xs": (-0.008, 0.0, 0.008),
                 "ys": (0.008, 0.020, 0.032, 0.044),
                 "friction": (4.0, 1.0, 0.05), "condim": 4})

SPECS = {"piper": PIPER, "yam": YAM, "piper_pads": PIPER_PADS}


def _add_sphere_pads(robot, spec):
    """Add the contact-sphere grid to each fingertip body (before compile)."""
    cfg = spec.sphere_pads
    bodies = {b.name: b for b in robot.bodies}
    for s in ("left", "right"):
        for fi, link in enumerate(spec.finger_links):
            body = bodies.get(f"{s}/{link}")
            if body is None:
                continue
            if any("spad_" in (g.name or "") for g in body.geoms):
                continue                              # already baked into the asset
            ysign = -1.0 if fi == 0 else 1.0          # link7 sits on -y, link8 on +y
            for xi, x in enumerate(cfg["xs"]):
                for yi, y in enumerate(cfg["ys"]):
                    g = body.add_geom()
                    g.name = f"spad_{s}_{link}_{xi}_{yi}"
                    g.type = mujoco.mjtGeom.mjGEOM_SPHERE
                    g.size = [cfg["r"], 0.0, 0.0]
                    g.pos = [x, ysign * y, cfg["z"]]   # inner face = +z
                    g.contype = 1
                    g.conaffinity = 1
                    g.rgba = [1.0, 0.25, 0.2, 1.0]


def _set_pad_friction(m, cfg):
    """After patch_finger_contacts (which retunes all finger geoms), give the pad
    spheres their high friction + condim + priority so they win the contact."""
    fr = list(cfg["friction"])
    for g in range(m.ngeom):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
        if n and "spad_" in n:
            m.geom_friction[g] = fr
            m.geom_condim[g] = cfg["condim"]
            m.geom_priority[g] = 2


# --------------------------------------------------------------------------- #
def make_idx(m: mujoco.MjModel, spec: GripperSpec) -> Idx:
    P = "rb_"
    base_q = np.array([m.jnt_qposadr[_jid(m, P + n)]
                       for n in ("joint_x", "joint_y", "joint_th")])
    lift_q = m.jnt_qposadr[_jid(m, P + "lift_z")]
    arm_q, grip_q, arm_act, grip_act, ee_body, fingers, arm_dof = ({}, {}, {}, {}, {}, {}, {})
    for s in ("left", "right"):
        arm_q[s] = np.array([m.jnt_qposadr[_jid(m, f"{P}{s}/{j}")] for j in ARM_JOINTS])
        arm_dof[s] = np.array([m.jnt_dofadr[_jid(m, f"{P}{s}/{j}")] for j in ARM_JOINTS])
        grip_q[s] = m.jnt_qposadr[_jid(m, f"{P}{s}/{spec.gripper_joint}")]
        arm_act[s] = np.array([_aid(m, f"{P}{s}/{j}") for j in ARM_JOINTS])
        grip_act[s] = _aid(m, f"{P}{s}/{spec.gripper_act}")
        ee_body[s] = _bid(m, f"{P}{s}/{spec.ee_link}")
        fingers[s] = (_bid(m, f"{P}{s}/{spec.finger_links[0]}"),
                      _bid(m, f"{P}{s}/{spec.finger_links[1]}"))
    base_act = np.array([_aid(m, P + f"base_joint_{a}_act") for a in ("x", "y", "th")])
    return Idx(base_q, lift_q, arm_q, grip_q, base_act,
               _aid(m, P + "base_lift_z_act"), arm_act, grip_act,
               ee_body, fingers, arm_dof, _subtree(m, _bid(m, P + spec.base_body)))


def build_merged(spec: GripperSpec, scene_xml: Path, robot_xy) -> mujoco.MjModel:
    scene = mujoco.MjSpec.from_file(str(scene_xml))
    robot = mujoco.MjSpec.from_file(str(spec.robot_xml))
    for g in list(robot.worldbody.geoms):
        if g.name == "floor":
            robot.delete(g)
            break
    for a in robot.actuators:
        if a.name.startswith("base_") or a.name == "base_lift_z_act":
            a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        if spec.gripper_fix is not None and a.name.endswith("/" + spec.gripper_act):
            for k, v in spec.gripper_fix.items():
                setattr(a, k, v)
        if spec.arm_fix is not None and any(a.name.endswith(f"/{j}") for j in ARM_JOINTS):
            for k, v in spec.arm_fix.items():
                setattr(a, k, v)
    if spec.sphere_pads is not None:
        _add_sphere_pads(robot, spec)
    fr = scene.worldbody.add_frame()
    fr.pos = [robot_xy[0], robot_xy[1], 0.0]
    fr.quat = [1.0, 0.0, 0.0, 0.0]
    scene.attach(robot, prefix="rb_", frame=fr)
    m = scene.compile()
    m.vis.global_.offwidth = 1280
    m.vis.global_.offheight = 1280
    patch_finger_contacts(m)
    if spec.sphere_pads is not None:
        _set_pad_friction(m, spec.sphere_pads)
    return m


class GripperSession(MobilePiperSession):
    """Spec-parameterized session: same skills/IK, hardware names from the spec."""

    def __init__(self, m, d, idx, spec, **kw):
        super().__init__(m, d, idx, **kw)
        self.spec = spec
        self._base_body = "rb_" + spec.base_body

    def base_pose(self):
        q = self.d.qpos[self.idx.base_q]
        mb = _bid(self.m, self._base_body)
        return float(self.d.xpos[mb][0]), float(self.d.xpos[mb][1]), float(q[2])

    def tuck_arm(self, arm=None, settle_s=1.0):
        arm = arm or self.arm
        self.d.ctrl[self.idx.arm_act[arm]] = np.array(self.spec.ready_arm)
        self._step(settle_s)

    def set_gripper(self, action, arm=None, settle_s=0.9):
        arm = arm or self.arm
        cmd = self.spec.grip_open if action == "open" else self.spec.grip_closed
        self.d.ctrl[self.idx.grip_act[arm]] = cmd
        self._step(settle_s)
        return self.finger_contact(arm)


_R_DOWN = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])


def park_for_grasp(sess, obj_xy, *, z=None, arm="right"):
    """Generalized base park: search base stances (standoff x lateral offset, base
    facing the object) for one where the arm can reach the object TOP-DOWN with no
    base penetration. Works for any arm geometry (piper, yam, ...)."""
    import objaverse_env as OE
    z = z if z is not None else OE.TABLE_H + 0.10
    bx, by, _ = sess.base_pose()
    d = np.array(obj_xy) - np.array([bx, by])
    yaw = math.atan2(d[1], d[0]) if np.linalg.norm(d) > 1e-6 else math.pi / 2
    fwd = np.array([math.cos(yaw), math.sin(yaw)])
    lat = np.array([math.sin(yaw), -math.cos(yaw)])
    sess.d.qpos[sess.idx.lift_q] = 0.30
    sess.d.ctrl[sess.idx.lift_act] = 0.30
    tgt = np.array([obj_xy[0], obj_xy[1], z])
    for so in (0.50, 0.56, 0.62, 0.68, 0.44):
        for off in (0.16, 0.22, 0.30, 0.08, 0.0, -0.08, 0.40):
            bt = np.array(obj_xy) - so * fwd - off * lat
            sess.teleport_base(float(bt[0]), float(bt[1]), yaw)
            if OE.robot_penetration(sess) >= 0.005:
                continue
            if sess._ik_pose(arm, tgt, _R_DOWN) is not None:
                return so, off
    return None


def build_session(spec: GripperSpec, scene_xml, robot_xy=(0.0, 0.0),
                  *, arm="right", goals=None, frame_cb=None) -> GripperSession:
    m = build_merged(spec, Path(scene_xml), robot_xy)
    d = mujoco.MjData(m)
    idx = make_idx(m, spec)
    ready = np.array(spec.ready_arm)
    mujoco.mj_forward(m, d)
    d.qpos[idx.base_q[2]] = spec.robot_yaw
    d.qpos[idx.lift_q] = 0.30
    for s in ("left", "right"):
        d.qpos[idx.arm_q[s]] = ready
        d.qpos[idx.grip_q[s]] = spec.grip_open
    mujoco.mj_forward(m, d)
    d.ctrl[idx.base_act] = [0, 0, spec.robot_yaw]
    d.ctrl[idx.lift_act] = 0.30
    for s in ("left", "right"):
        d.ctrl[idx.arm_act[s]] = ready
        d.ctrl[idx.grip_act[s]] = spec.grip_open
    sess = GripperSession(m, d, idx, spec, arm=arm, goals=goals,
                          frame_cb=frame_cb, frame_xy=robot_xy)
    sess._step(0.5)
    return sess
