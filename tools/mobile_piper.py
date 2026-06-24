# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "mujoco>=3.2", "numpy>=1.26", "imageio[ffmpeg]>=2.34", "pillow>=10.0",
# ]
# ///
"""Mobile-PiPER control core + navigate / pick / place skills.

Canonical control layer for the `mobile_piper` form factor (omni base +
vertical lift + two AgileX PiPER arms, built by
`robots/build_mobile_piper.py`). It merges the robot into a SceneSmith scene,
fixes the shipped base/lift actuators (they leave `biastype=NONE`, so they are
pure-gain rather than position servos), and exposes:

  low-level primitives  drive_base / set_lift / move_gripper / set_gripper
  inverse kinematics    damped-least-squares, TCP point-down OR full link6 pose
  agent skills          navigate(x,y) / pick(object) / place(target pose)

`place` orients the held object toward a target configuration. Because this is
sim, `pick` records the ground-truth gripper<-object transform at grasp time,
and `place` uses it to solve the *gripper* pose whose grasp lands the object at
the target object pose (`_object_in_gripper` -> `_gripper_pose_for_object`).

The agent-facing tool schema + dispatcher live in `tools/agent_tools.py`.
"""
from __future__ import annotations

import dataclasses
import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import numpy as np

ROBOT_XML = Path(__file__).resolve().parent.parent / "assets" / "robot" / "scene.xml"
CTRL_DT = 0.02
ARM_JOINTS = [f"joint{i}" for i in range(1, 7)]
READY_ARM = np.array([0.0, 1.25, -1.30, 0.0, 0.75, 0.0])
GRIP_OPEN = 0.035
GRIP_CLOSED = -0.025            # command past the closed limit -> firm pinch
STANDOFF = 0.40                 # base-center -> work-point distance (within reach)
SHOULDER = 0.16                 # right-arm shoulder lateral offset


# --------------------------------------------------------------------------- #
# model assembly
# --------------------------------------------------------------------------- #
def build_merged_model(scene_xml: Path, robot_xy, robot_yaw: float = 0.0
                       ) -> mujoco.MjModel:
    """Merge the mobile_piper robot into `scene_xml` at floor spot `robot_xy`.

    The attach frame is IDENTITY so the base joint_x/joint_y slides stay
    world-aligned; the initial heading is applied via joint_th. The base/lift
    actuators are promoted to affine bias (position servos)."""
    scene = mujoco.MjSpec.from_file(str(scene_xml))
    robot = mujoco.MjSpec.from_file(str(ROBOT_XML))
    for g in list(robot.worldbody.geoms):
        if g.name == "floor":
            robot.delete(g)
            break
    for a in robot.actuators:
        if a.name.startswith("base_") or a.name == "base_lift_z_act":
            a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        if a.name.endswith("/gripper"):
            # allow commanding PAST the closed limit (range starts at 0) for a
            # sustained pinch force, and stiffen the servo, so a grasped object
            # does not slip/spin in the jaws when the wrist re-orients it.
            a.ctrlrange = [-0.025, 0.035]
            a.gainprm = [120.0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            a.biasprm = [0, -120.0, -8.0, 0, 0, 0, 0, 0, 0, 0]
    fr = scene.worldbody.add_frame()
    fr.pos = [robot_xy[0], robot_xy[1], 0.0]
    fr.quat = [1.0, 0.0, 0.0, 0.0]
    scene.attach(robot, prefix="rb_", frame=fr)
    m = scene.compile()
    m.vis.global_.offwidth = 1280
    m.vis.global_.offheight = 1280
    patch_finger_contacts(m)
    return m


def patch_finger_contacts(m: mujoco.MjModel) -> None:
    """Give the PiPER fingertip geoms grippy, authoritative contacts so a pinched
    object cannot slip out under gravity during a lift. priority=1 makes the
    finger params win over the object's; condim=4 adds torsional friction;
    high tangential friction stops the object sliding through the jaws.
    (Same trick rby1_scene applies for the RB-Y1.)"""
    for s in ("left", "right"):
        for link in ("link7", "link8"):
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"rb_{s}/{link}")
            if b < 0:
                continue
            for g in range(m.ngeom):
                gn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
                if "spad_" in gn:                 # contact-sphere pads keep their own
                    continue                       # (high-friction) tuning -- don't clobber
                if m.geom_bodyid[g] == b and m.geom_contype[g]:
                    m.geom_priority[g] = 1
                    m.geom_condim[g] = 4
                    # moderate sliding friction (1.0) so the first finger to
                    # touch does not pin the object off-centre, but HIGH torsional
                    # friction (0.5) so the object does not spin in the jaws when
                    # the wrist rotates it during a re-orientation place.
                    m.geom_friction[g] = [1.0, 0.5, 0.01]


# --------------------------------------------------------------------------- #
# index bookkeeping
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class Idx:
    base_q: np.ndarray
    lift_q: int
    arm_q: dict
    grip_q: dict
    base_act: np.ndarray
    lift_act: int
    arm_act: dict
    grip_act: dict
    ee_body: dict            # link6 body id per arm (gripper frame)
    finger_bodies: dict      # (link7, link8) per arm
    arm_dof: dict
    robot_bodies: set


def _jid(m, n): return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
def _aid(m, n): return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
def _bid(m, n): return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)


def _subtree(m, root):
    out, frontier = {root}, [root]
    while frontier:
        b = frontier.pop()
        for c in range(m.nbody):
            if m.body_parentid[c] == b and c != b and c not in out:
                out.add(c); frontier.append(c)
    return out


def make_idx(m: mujoco.MjModel) -> Idx:
    P = "rb_"
    base_q = np.array([m.jnt_qposadr[_jid(m, P + n)]
                       for n in ("joint_x", "joint_y", "joint_th")])
    lift_q = m.jnt_qposadr[_jid(m, P + "lift_z")]
    arm_q, grip_q, arm_act, grip_act, ee_body, fingers, arm_dof = (
        {}, {}, {}, {}, {}, {}, {})
    for s in ("left", "right"):
        arm_q[s] = np.array([m.jnt_qposadr[_jid(m, f"{P}{s}/{j}")] for j in ARM_JOINTS])
        arm_dof[s] = np.array([m.jnt_dofadr[_jid(m, f"{P}{s}/{j}")] for j in ARM_JOINTS])
        grip_q[s] = m.jnt_qposadr[_jid(m, f"{P}{s}/joint7")]
        arm_act[s] = np.array([_aid(m, f"{P}{s}/{j}") for j in ARM_JOINTS])
        grip_act[s] = _aid(m, f"{P}{s}/gripper")
        ee_body[s] = _bid(m, f"{P}{s}/link6")
        fingers[s] = (_bid(m, f"{P}{s}/link7"), _bid(m, f"{P}{s}/link8"))
    base_act = np.array([_aid(m, P + f"base_joint_{a}_act") for a in ("x", "y", "th")])
    return Idx(base_q, lift_q, arm_q, grip_q, base_act,
               _aid(m, P + "base_lift_z_act"), arm_act, grip_act,
               ee_body, fingers, arm_dof, _subtree(m, _bid(m, P + "mobile_base")))


# --------------------------------------------------------------------------- #
# ground-truth free-body helpers
# --------------------------------------------------------------------------- #
def free_body_poses(m, d) -> dict:
    out = {}
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            b = m.jnt_bodyid[j]
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
            adr = m.jnt_qposadr[j]
            out[nm] = d.qpos[adr:adr + 7].copy()
    return out


def _quat2mat(q) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, dtype=float))
    return R.reshape(3, 3)


def _mat2quat(R) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=float).reshape(9))
    return q


def lift_for_z(z: float) -> float:
    """From the experiment's reach calibration: lift=0 reaches floor (z<=0.15);
    lift=0.30 reaches table height (z~0.35)."""
    if z < 0.18:
        return 0.0
    return float(np.clip((z - 0.18), 0.0, 0.55))


# --------------------------------------------------------------------------- #
# result records
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class SkillResult:
    ok: bool
    detail: str
    data: dict


# --------------------------------------------------------------------------- #
# session
# --------------------------------------------------------------------------- #
class MobilePiperSession:
    """One control session over a merged mobile_piper + scene model.

    Build via `build_session(scene_xml, ...)`. `goals` optionally maps free-body
    name -> 7-vec ideal pose (used by place() as the default target config)."""

    def __init__(self, m, d, idx: Idx, *, arm: str = "right",
                 goals: dict | None = None, frame_cb=None,
                 frame_xy=(0.0, 0.0)):
        self.m, self.d, self.idx = m, d, idx
        self.arm = arm
        self.frame_xy = np.asarray(frame_xy, dtype=float)   # attach-frame offset
        self.goals = goals or {}
        self.frame_cb = frame_cb
        self.held: str | None = None
        self._grasp = None       # (R_o_in_g, p_o_in_g) at grasp time
        self.tool_log: list[dict] = []
        self._renderer = None

    # -- stepping ----------------------------------------------------------- #
    def _step(self, seconds: float):
        n = max(1, int(round(seconds / CTRL_DT)))
        sub = max(1, int(round(CTRL_DT / self.m.opt.timestep)))
        for _ in range(n):
            for _ in range(sub):
                mujoco.mj_step(self.m, self.d)
            if self.frame_cb is not None:
                self.frame_cb(self.d)

    # -- proprio ------------------------------------------------------------ #
    def base_pose(self):
        q = self.d.qpos[self.idx.base_q]
        # frame offset folded into world by mj_forward; recover from a robot body
        mb = _bid(self.m, "rb_mobile_base")
        wx, wy = self.d.xpos[mb][0], self.d.xpos[mb][1]
        return float(wx), float(wy), float(q[2])

    def tcp(self, arm=None) -> np.ndarray:
        arm = arm or self.arm
        l7, l8 = self.idx.finger_bodies[arm]
        return 0.5 * (self.d.xpos[l7] + self.d.xpos[l8])

    def gripper_frame(self, arm=None):
        """World pose (p, R) of the gripper reference body (link6)."""
        arm = arm or self.arm
        b = self.idx.ee_body[arm]
        return self.d.xpos[b].copy(), self.d.xmat[b].reshape(3, 3).copy()

    def finger_contact(self, arm=None) -> dict:
        arm = arm or self.arm
        l7, l8 = self.idx.finger_bodies[arm]
        robot = self.idx.robot_bodies
        touch = {l7: 0.0, l8: 0.0}
        wr = np.zeros(6)
        for c in range(self.d.ncon):
            con = self.d.contact[c]
            if con.dist > 1e-3:
                continue
            b1 = self.m.geom_bodyid[con.geom1]; b2 = self.m.geom_bodyid[con.geom2]
            for fb, ob in ((b1, b2), (b2, b1)):
                if fb in touch and ob not in robot:
                    mujoco.mj_contactForce(self.m, self.d, c, wr)
                    touch[fb] += abs(float(wr[0]))
        return {"left_finger_N": round(touch[l7], 2),
                "right_finger_N": round(touch[l8], 2),
                "holding": touch[l7] > 0.3 and touch[l8] > 0.3}

    def object_pose(self, name: str):
        p = free_body_poses(self.m, self.d)[name]
        return p[:3].copy(), _quat2mat(p[3:7]), p.copy()

    def object_center(self, name: str) -> np.ndarray:
        """World centroid of the object's collision geoms. More reliable to grasp
        than the free-joint origin, which for some meshes sits off the geometry
        (and swings away from it under rotation)."""
        b = _bid(self.m, name)
        sub = _subtree(self.m, b)
        ps = [self.d.geom_xpos[g] for g in range(self.m.ngeom)
              if self.m.geom_bodyid[g] in sub and self.m.geom_contype[g]]
        if not ps:
            return self.object_pose(name)[0]
        return np.mean(ps, axis=0)

    def log(self, tool, **kw):
        self.tool_log.append({"tool": tool, **kw})

    # -- cameras ------------------------------------------------------------ #
    def capture(self, camera: str, w=512, h=384):
        name = {"center": "rb_center_cam", "wrist": "rb_wrist_cam_right",
                "wrist_left": "rb_wrist_cam_left",
                "wrist_right": "rb_wrist_cam_right"}[camera]
        if self._renderer is None or (self._renderer.width, self._renderer.height) != (w, h):
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mujoco.Renderer(self.m, h, w)
        self._renderer.update_scene(self.d, camera=name)
        return self._renderer.render()

    # -- inverse kinematics ------------------------------------------------- #
    def _ik_tcp(self, arm, target, point_down=True, iters=120, tol=0.006):
        """DLS IK over one arm's 6 joints to put the TCP at `target` (world).
        Optionally aligns the tool axis (link6 +z) with world -z. Position-only
        Jacobian; returns target joint angles or None."""
        m, idx = self.m, self.idx
        dof = idx.arm_dof[arm]; body = idx.ee_body[arm]
        lo = np.array([m.jnt_range[_jid(m, f"rb_{arm}/{j}")][0] for j in ARM_JOINTS])
        hi = np.array([m.jnt_range[_jid(m, f"rb_{arm}/{j}")][1] for j in ARM_JOINTS])
        jacp = np.zeros((3, m.nv)); jacr = np.zeros((3, m.nv))
        sc = mujoco.MjData(m); sc.qpos[:] = self.d.qpos
        l7, l8 = idx.finger_bodies[arm]
        last = None
        for _ in range(iters):
            mujoco.mj_kinematics(m, sc); mujoco.mj_comPos(m, sc)
            tcp = 0.5 * (sc.xpos[l7] + sc.xpos[l8])
            e_pos = target - tcp
            mujoco.mj_jac(m, sc, jacp, jacr, tcp, body)
            Jp = jacp[:, dof]
            if point_down:
                axis = sc.xmat[body].reshape(3, 3)[:, 2]
                e_rot = np.cross(axis, [0, 0, -1.0])
                J = np.vstack([Jp, 0.5 * jacr[:, dof]])
                e = np.concatenate([e_pos, 0.5 * e_rot])
                conv = np.linalg.norm(e_pos) < tol and np.linalg.norm(e_rot) < 0.1
            else:
                J, e = Jp, e_pos
                conv = np.linalg.norm(e_pos) < tol
            if conv:
                return np.clip(sc.qpos[idx.arm_q[arm]], lo, hi)
            dq = J.T @ np.linalg.solve(J @ J.T + 0.08 ** 2 * np.eye(J.shape[0]), e)
            sc.qpos[idx.arm_q[arm]] = np.clip(
                sc.qpos[idx.arm_q[arm]] + np.clip(dq, -0.2, 0.2), lo, hi)
            last = sc.qpos[idx.arm_q[arm]].copy()
        mujoco.mj_kinematics(m, sc); mujoco.mj_comPos(m, sc)
        if np.linalg.norm(target - 0.5 * (sc.xpos[l7] + sc.xpos[l8])) < 0.03:
            return np.clip(last, lo, hi)
        return None

    def _ik_pose(self, arm, p_des, R_des, iters=200, ptol=0.008, rtol=0.08):
        """Full-pose DLS IK: drive the link6 (gripper) frame to (p_des, R_des).
        Used by place() so the grasped object reaches a target ORIENTATION, not
        just a target point. Returns target joint angles or None."""
        m, idx = self.m, self.idx
        dof = idx.arm_dof[arm]; body = idx.ee_body[arm]
        lo = np.array([m.jnt_range[_jid(m, f"rb_{arm}/{j}")][0] for j in ARM_JOINTS])
        hi = np.array([m.jnt_range[_jid(m, f"rb_{arm}/{j}")][1] for j in ARM_JOINTS])
        jacp = np.zeros((3, m.nv)); jacr = np.zeros((3, m.nv))
        q_des = _mat2quat(R_des)
        sc = mujoco.MjData(m); sc.qpos[:] = self.d.qpos
        best = None; best_err = 1e9
        for _ in range(iters):
            mujoco.mj_kinematics(m, sc); mujoco.mj_comPos(m, sc)
            p = sc.xpos[body]; R = sc.xmat[body].reshape(3, 3)
            e_pos = p_des - p
            q_cur = _mat2quat(R)
            e_loc = np.zeros(3)
            mujoco.mju_subQuat(e_loc, q_des, q_cur)   # body-frame rotation vec
            e_rot = R @ e_loc                          # -> world frame
            err = np.linalg.norm(e_pos) + 0.3 * np.linalg.norm(e_rot)
            if err < best_err:
                best_err = err; best = sc.qpos[idx.arm_q[arm]].copy()
            if np.linalg.norm(e_pos) < ptol and np.linalg.norm(e_rot) < rtol:
                return np.clip(sc.qpos[idx.arm_q[arm]], lo, hi)
            mujoco.mj_jac(m, sc, jacp, jacr, p, body)
            J = np.vstack([jacp[:, dof], jacr[:, dof]])
            e = np.concatenate([e_pos, e_rot])
            dq = J.T @ np.linalg.solve(J @ J.T + 0.10 ** 2 * np.eye(6), e)
            sc.qpos[idx.arm_q[arm]] = np.clip(
                sc.qpos[idx.arm_q[arm]] + np.clip(dq, -0.2, 0.2), lo, hi)
        # accept a near-miss in position (orientation may be partly out of reach)
        mujoco.mj_kinematics(m, sc); mujoco.mj_comPos(m, sc)
        if np.linalg.norm(p_des - sc.xpos[body]) < 0.02:
            return np.clip(best, lo, hi)
        return None

    # -- low-level primitives ----------------------------------------------- #
    def drive_base(self, dx, dy, dyaw=0.0, settle_s=2.5):
        cur = self.d.qpos[self.idx.base_q].copy()
        tgt = cur + np.array([dx, dy, dyaw])
        tgt[:2] = np.clip(tgt[:2], -19, 19)
        self.d.ctrl[self.idx.base_act] = tgt
        self._step(settle_s)
        return self.base_pose()

    def teleport_base(self, x, y, yaw, settle_s=0.4):
        """Set the base directly to world pose (x, y, yaw) -- a navigation oracle
        for benchmarking pick/place without the base driving through clutter."""
        jx, jy = x - self.frame_xy[0], y - self.frame_xy[1]
        self.d.qpos[self.idx.base_q] = [jx, jy, yaw]
        self.d.ctrl[self.idx.base_act] = [jx, jy, yaw]
        mujoco.mj_forward(self.m, self.d)
        self._step(settle_s)
        return self.base_pose()

    def set_lift(self, z, settle_s=1.5):
        self.d.ctrl[self.idx.lift_act] = float(np.clip(z, 0, 0.75))
        self._step(settle_s)
        return float(self.d.qpos[self.idx.lift_q])

    def set_gripper(self, action, arm=None, settle_s=0.9):
        arm = arm or self.arm
        self.d.ctrl[self.idx.grip_act[arm]] = GRIP_OPEN if action == "open" else GRIP_CLOSED
        self._step(settle_s)
        return self.finger_contact(arm)

    def move_tcp(self, arm, dx, dy, dz, point_down=True, settle_s=0.8):
        start = self.tcp(arm)
        q = self._ik_tcp(arm, start + np.array([dx, dy, dz]), point_down=point_down)
        if q is None:
            return False
        self.d.ctrl[self.idx.arm_act[arm]] = q
        self._step(settle_s)
        return True

    def move_tcp_to(self, arm, p, point_down=True, settle_s=0.8):
        q = self._ik_tcp(arm, np.asarray(p, float), point_down=point_down)
        if q is None:
            return False
        self.d.ctrl[self.idx.arm_act[arm]] = q
        self._step(settle_s)
        return True

    def move_pose(self, arm, p, R, settle_s=0.8):
        q = self._ik_pose(arm, np.asarray(p, float), R)
        if q is None:
            return False
        self.d.ctrl[self.idx.arm_act[arm]] = q
        self._step(settle_s)
        return True

    def move_pose_interp(self, arm, p, R, max_step_deg=22.0, settle_s=0.35):
        """Move the gripper to (p, R) in small interpolated steps. A big one-shot
        orientation change either lets the held object slip or makes the IK jump
        to the 180-symmetric pinch branch (flipping the object); stepping keeps
        the rigid grasp tracking continuously. Position is linearly interpolated,
        orientation slerped via mju_quatIntegrate."""
        p1 = np.asarray(p, float)
        p0, R0 = self.gripper_frame(arm)
        q0 = _mat2quat(R0); q1 = _mat2quat(R)
        e = np.zeros(3); mujoco.mju_subQuat(e, q1, q0)   # body-frame rot q0->q1
        ang = math.degrees(float(np.linalg.norm(e)))
        n = max(1, int(math.ceil(ang / max_step_deg)),
                int(math.ceil(float(np.linalg.norm(p1 - p0)) / 0.06)))
        ok = True
        for i in range(1, n + 1):
            frac = i / n
            qi = q0.copy()
            mujoco.mju_quatIntegrate(qi, e, frac)        # slerp q0 -> q1
            Ri = _quat2mat(qi)
            pi = p0 + (p1 - p0) * frac
            qsol = self._ik_pose(arm, pi, Ri)
            if qsol is None:
                ok = False
                continue
            self.d.ctrl[self.idx.arm_act[arm]] = qsol
            self._step(settle_s)
        return ok

    def tuck_arm(self, arm=None, settle_s=1.0):
        arm = arm or self.arm
        self.d.ctrl[self.idx.arm_act[arm]] = READY_ARM
        self._step(settle_s)

    # -- grasp transform bookkeeping ---------------------------------------- #
    def _record_grasp(self, obj):
        p_g, R_g = self.gripper_frame(self.arm)
        p_o, R_o, _ = self.object_pose(obj)
        R_o_in_g = R_g.T @ R_o
        p_o_in_g = R_g.T @ (p_o - p_g)
        self._grasp = (R_o_in_g, p_o_in_g)

    # gripper pointing straight down, zero yaw (tool z = world -z)
    _R_DOWN = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])

    def _gripper_pose_for_object(self, p_o_des, R_o_des):
        """Exact gripper(link6) pose reproducing the recorded grasp:
        T_g = T_o_des * (T_o_in_g)^-1. Matches the FULL target orientation, but
        the resulting pose can be unreachable if it demands a tilted wrist."""
        R_o_in_g, p_o_in_g = self._grasp
        R_g_des = R_o_des @ R_o_in_g.T
        p_g_des = p_o_des - R_g_des @ p_o_in_g
        return p_g_des, R_g_des

    def _gripper_pose_down(self, p_o_des, R_o_des):
        """Reachable approximation: keep the gripper pointing straight DOWN and
        only match the target object's YAW (rotation about vertical). Correct
        whenever the object is placed upright (the restore case); a top-down arm
        can always achieve it. Returns (p_g_des, R_g_des)."""
        R_o_in_g, p_o_in_g = self._grasp
        psi_o_des = math.atan2(R_o_des[1, 0], R_o_des[0, 0])
        R0 = self._R_DOWN @ R_o_in_g                      # object R at gripper-yaw 0
        offset = math.atan2(R0[1, 0], R0[0, 0])
        psi_g = psi_o_des - offset
        c, s = math.cos(psi_g), math.sin(psi_g)
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        R_g_des = Rz @ self._R_DOWN
        p_g_des = p_o_des - R_g_des @ p_o_in_g
        return p_g_des, R_g_des

    # -- SKILL: navigate ---------------------------------------------------- #
    def navigate(self, x, y, standoff=STANDOFF, settle_s=3.0) -> SkillResult:
        """Drive the base to `standoff` metres from world point (x,y), facing it,
        with the right-arm shoulder aligned on the point (so a subsequent
        pick/place can reach it). The arm is tucked while driving UNLESS the
        gripper is holding an object (then it keeps its pose so it does not drop
        the payload)."""
        if self.held is None:
            self.tuck_arm()
            self.set_lift(0.30)
        bx, by, bth = self.base_pose()
        d = np.array([x - bx, y - by]); dist = float(np.linalg.norm(d))
        yaw = math.atan2(d[1], d[0]) if dist > 1e-3 else bth
        fwd = np.array([math.cos(yaw), math.sin(yaw)])
        lat = np.array([math.sin(yaw), -math.cos(yaw)])     # right-shoulder dir
        base_tgt = np.array([x, y]) - standoff * fwd - SHOULDER * lat
        # current base joint qpos -> world via the live offset
        self.drive_base(base_tgt[0] - bx, base_tgt[1] - by,
                        math.atan2(math.sin(yaw - bth), math.cos(yaw - bth)),
                        settle_s=settle_s)
        nx, ny, nth = self.base_pose()
        reach_err = float(np.hypot(x - nx, y - ny) - standoff)
        res = SkillResult(
            ok=abs(reach_err) < 0.25,
            detail=f"base at ({nx:.2f},{ny:.2f}) yaw={math.degrees(nth):.0f}deg, "
                   f"{np.hypot(x-nx, y-ny):.2f} m from target",
            data={"base_xy_yaw": [round(nx, 3), round(ny, 3), round(nth, 3)]})
        self.log("navigate", x=x, y=y, result=res.data)
        return res

    # -- SKILL: pick -------------------------------------------------------- #
    def pick(self, obj: str, approach_h=0.12, settle_s=0.7) -> SkillResult:
        """Top-down grasp of free body `obj` (ground-truth located): drop lift,
        pre-grasp above, descend, close, lift. On success records the grasp
        transform and sets self.held."""
        arm = self.arm
        c = self.object_center(obj)              # grasp the geometry, not the origin
        z = float(c[2])
        self.set_lift(lift_for_z(z))
        self.set_gripper("open")
        # pre-grasp directly above the object, tool pointing straight down
        if not self.move_tcp_to(arm, [c[0], c[1], z + approach_h]):
            self.tuck_arm()
            return SkillResult(False, f"pre-grasp over {obj} unreachable", {})
        # re-centre over the object (the approach may have nudged it), then grip
        # and LIFT at progressively lower heights. The real grasp test is not
        # dual-finger contact (a single finger can pin a small object out one
        # side) but whether the object actually rises with the gripper -- so we
        # verify by lifting and checking the object's height delta. Lift gently
        # via the arm (a fast lift_z carriage jump shears the object out).
        p_o, R_o, _ = self.object_pose(obj)
        if not self.move_tcp_to(arm, [p_o[0], p_o[1], z + approach_h]):
            self.tuck_arm()
            return SkillResult(False, f"pre-grasp over {obj} unreachable", {})
        grip = {"holding": False, "left_finger_N": 0.0, "right_finger_N": 0.0}
        lifted = False
        for drop in (0.03, 0.06, 0.09):
            c = self.object_center(obj)          # re-read; may have nudged
            self.set_gripper("open")
            if not self.move_tcp_to(arm, [c[0], c[1], max(c[2] - drop, 0.03)]):
                continue
            z_before = self.object_pose(obj)[0][2]
            grip = self.set_gripper("close")
            self.move_tcp(arm, 0, 0, 0.09)
            self.move_tcp(arm, 0, 0, 0.09)
            grip = self.finger_contact(arm)
            z_after = self.object_pose(obj)[0][2]
            # success = the object actually rose with the jaws. (place() re-reads
            # the live object<-gripper transform before placing, so a slightly
            # off-centre hold still lands accurately.)
            if z_after - z_before > 0.06:
                lifted = True
                break
            self.set_gripper("open")               # release; retry lower
        if not lifted:
            self.tuck_arm()
            return SkillResult(False, f"could not grasp {obj} "
                               f"(last contact {grip})", {"contact": grip})
        self._record_grasp(obj)
        self.held = obj
        res = SkillResult(True, f"holding {obj}", {"contact": grip,
                          "object_xyz": [round(float(v), 3) for v in p_o[:3]]})
        self.log("pick", obj=obj, result=res.data)
        return res

    # -- SKILL: place ------------------------------------------------------- #
    def place(self, target_pos=None, target_quat=None, *, settle_s=0.7
              ) -> SkillResult:
        """Place the held object at a target CONFIGURATION (position + optional
        orientation) and release. If no target is given, the held object's
        registered goal pose (`self.goals`) is used -- the restore target.

        Uses the recorded grasp transform to solve the gripper(link6) pose whose
        grasp lands the object at the target object pose, navigating the base
        first if the target is out of arm reach."""
        if self.held is None or self._grasp is None:
            return SkillResult(False, "not holding anything", {})
        obj = self.held
        # re-measure the LIVE object<-gripper transform (ground truth): the
        # object may have shifted/swung in the jaws since pick, so this keeps the
        # placement accurate regardless of how clean the grasp was.
        self._record_grasp(obj)

        # resolve target object pose
        if target_pos is None and obj in self.goals:
            g = self.goals[obj]
            p_o_des = np.asarray(g[:3], float)
            R_o_des = _quat2mat(g[3:7])
        else:
            if target_pos is None:
                return SkillResult(False, f"no target and no goal for {obj}", {})
            p_o_des = np.asarray(target_pos, float)
            if target_quat is not None:
                R_o_des = _quat2mat(target_quat)
            else:
                _, R_o_now, _ = self.object_pose(obj)
                R_o_des = R_o_now

        # The GRIPPER target that reproduces the grasp is offset from the object
        # goal by the (rotated) grasp vector, so stand the base off from the
        # GRIPPER target -- not the object goal -- or it lands too close to reach.
        # Use the EXACT transform: T_g = T_o_des * (T_o_in_g)^-1 reproduces the
        # full target orientation; for upright re-orientation it stays
        # down-pointing and reachable. (_gripper_pose_down is only a fallback.)
        p_g_des, R_g_des = self._gripper_pose_for_object(p_o_des, R_o_des)
        bx, by, _ = self.base_pose()
        if np.hypot(p_g_des[0] - bx, p_g_des[1] - by) > 0.46:
            # navigate() does not tuck while holding, so the payload is kept.
            self.navigate(float(p_g_des[0]), float(p_g_des[1]))
            p_g_des, R_g_des = self._gripper_pose_for_object(p_o_des, R_o_des)
        self.set_lift(lift_for_z(float(p_o_des[2])))

        # re-orient INCREMENTALLY above the target (rigid grasp tracks it without
        # slipping/flipping), then lower straight down. Verify the gripper
        # arrived before releasing so the object is not dropped.
        self.move_pose_interp(self.arm, p_g_des + np.array([0, 0, 0.12]), R_g_des)
        gp, gR = self.gripper_frame()
        oerr = np.zeros(3)
        mujoco.mju_subQuat(oerr, _mat2quat(R_g_des), _mat2quat(gR))
        if (float(np.linalg.norm(gp[:2] - p_g_des[:2])) > 0.06
                or float(np.linalg.norm(oerr)) > 0.25):
            return SkillResult(False, "pre-place pose not reached; still holding",
                               {"gripper_target": [round(float(v), 3) for v in p_g_des],
                                "orient_err_rad": round(float(np.linalg.norm(oerr)), 3)})
        self.move_pose(self.arm, p_g_des, R_g_des)
        gp, _ = self.gripper_frame()
        if float(np.linalg.norm(gp - p_g_des)) > 0.06:
            return SkillResult(False, "place pose not reached; still holding",
                               {"gripper_err_m": round(float(np.linalg.norm(gp - p_g_des)), 3)})
        oriented = True
        self.set_gripper("open")
        self._step(0.4)                            # let it settle out of the jaws
        self.move_tcp(self.arm, 0, 0, 0.15)        # retract up, leaving it placed
        self._step(0.4)
        p_o_fin, _, _ = self.object_pose(obj)
        err = float(np.linalg.norm(p_o_fin[:2] - p_o_des[:2]))
        self.tuck_arm()
        self.held = None; self._grasp = None
        res = SkillResult(
            ok=err < 0.12,
            detail=f"released {obj}; placed {err*100:.1f} cm from target xy"
                   f"{'' if oriented else ' (position-only, orientation not matched)'}",
            data={"target_xyz": [round(float(v), 3) for v in p_o_des],
                  "object_xyz": [round(float(v), 3) for v in p_o_fin[:3]],
                  "xy_error_m": round(err, 3), "orientation_matched": oriented})
        self.log("place", obj=obj, result=res.data)
        return res


# --------------------------------------------------------------------------- #
def build_session(scene_xml, robot_xy=(3.6, 1.1), robot_yaw=math.pi / 2,
                  *, arm="right", goals=None, frame_cb=None) -> MobilePiperSession:
    """Build the merged model and return a ready session at a tucked ready pose."""
    m = build_merged_model(Path(scene_xml), robot_xy, robot_yaw)
    d = mujoco.MjData(m)
    idx = make_idx(m)
    mujoco.mj_forward(m, d)
    d.qpos[idx.base_q[2]] = robot_yaw
    d.qpos[idx.lift_q] = 0.30
    for s in ("left", "right"):
        d.qpos[idx.arm_q[s]] = READY_ARM
        d.qpos[idx.grip_q[s]] = GRIP_OPEN
    mujoco.mj_forward(m, d)
    d.ctrl[idx.base_act] = [0, 0, robot_yaw]
    d.ctrl[idx.lift_act] = 0.30
    for s in ("left", "right"):
        d.ctrl[idx.arm_act[s]] = READY_ARM
        d.ctrl[idx.grip_act[s]] = GRIP_OPEN
    sess = MobilePiperSession(m, d, idx, arm=arm, goals=goals, frame_cb=frame_cb,
                              frame_xy=robot_xy)
    sess._step(0.5)
    return sess
