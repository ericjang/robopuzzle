# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "mujoco>=3.2", "numpy>=1.26", "compress-pickle", "trimesh>=4.0", "scipy",
#   "networkx", "rtree", "pillow>=10.0", "imageio[ffmpeg]>=2.34",
#   "fast-simplification", "viser", "mjviser",
# ]
# ///
"""Derive a grasp pose for every object in ONE scene via CEM.

- Fixed scene (default 151); randomize object positions with a fixed seed (0).
- For each graspable object, optimize the grasp pose with N (=8) iterations of CEM.
  Grasp poses are parameterized + sampled in the OBJECT frame (c, rotvec, depth).
- Score per grasp rollout (executed from a fixed reachable stance):
      +1.0  if the object is LIFTED at all (rises clear, still held), and
      +0..1 for HOW LONG it stays stable in the gripper -- the fraction of a carry/
            shake trajectory completed before the object's pose IN THE GRIPPER FRAME
            drifts (i.e. before it slips).  Max score = 2.0.
- CEM keeps the highest-scoring poses; the per-object best is the derived grasp.

    uv run run.py --scene 151 --seed 0 --iters 8

Writes results/grasps.json (the derived grasp library) + a ===RESULT=== block.
Depends only on the project `tools` module (self-contained).
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
from pathlib import Path
os.environ.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "osmesa")
import numpy as np, mujoco, trimesh
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                       # bundled tools/ (self-contained)
from tools import grippers as GR
from tools import grasp_sampling as GS
from tools.mobile_piper import _quat2mat

# bundled scene assets (no /data dependency); the {} is kept for API compatibility but
# only scene 151 is bundled.
SCENE_FMT = str(HERE / "assets" / "scene" / "mujoco" / "scene.xml")
JAW = 0.066
STANDOFF = 0.07

# Optional debug-viz hook (a liveview.NativeViewer when --viewer is on, else None).
# find_stance / eval_grasp call it to draw the sampled stance + grasp poses and a
# pipeline-stage label into the live viewer.  No-op when None (headless / mp4 run).
DEBUG = None


# ---------- grasp-param helpers (object-frame convention, as in grasp_sampling) -- #
def _tcp(spec):
    tcp_R = np.eye(3) if spec.tcp_R is None else np.asarray(spec.tcp_R, float)
    tcp_p = np.array([0.0, 0.0, spec.l_tcp]) if spec.tcp_p is None else np.asarray(spec.tcp_p, float)
    return tcp_R, tcp_p


def aff_to_param(a):
    Rgf = GS._gripper_R(a.a, a.b)
    return np.concatenate([a.c, Rotation.from_matrix(Rgf).as_rotvec(), [a.depth]])


def param_to_link6_obj(x, spec):
    tcp_R, tcp_p = _tcp(spec)
    c = np.asarray(x[:3], float); Rgf = Rotation.from_rotvec(x[3:6]).as_matrix(); depth = float(x[6])
    a = Rgf[:, 2]; R_l6 = Rgf @ tcp_R.T
    pg = (c + depth * a) - R_l6 @ tcp_p
    return (pg - STANDOFF * a, R_l6), (pg, R_l6)


def to_world(p_of, R_of, op, oR):
    return oR @ p_of + op, oR @ R_of


# ---------- mesh extraction ------------------------------------------------- #
def _subtree(m, b):
    out = {b}; fr = [b]
    while fr:
        x = fr.pop()
        for c in range(m.nbody):
            if m.body_parentid[c] == x and c not in out:
                out.add(c); fr.append(c)
    return out


def extract_mesh(m, d, body):
    st = _subtree(m, body); Rb = d.xmat[body].reshape(3, 3); pb = d.xpos[body]
    V, F, off = [], [], 0
    for g in range(m.ngeom):
        if m.geom_bodyid[g] in st and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            did = m.geom_dataid[g]; va = m.mesh_vertadr[did]; vn = m.mesh_vertnum[did]
            verts = m.mesh_vert[va:va + vn].reshape(-1, 3)
            fa = m.mesh_faceadr[did]; fn = m.mesh_facenum[did]
            faces = m.mesh_face[fa:fa + fn].reshape(-1, 3)
            gx = d.geom_xpos[g]; gR = d.geom_xmat[g].reshape(3, 3)
            vw = (gR @ verts.T).T + gx
            V.append((Rb.T @ (vw - pb).T).T); F.append(faces + off); off += vn
    if not V:
        return None
    me = trimesh.Trimesh(np.vstack(V), np.vstack(F), process=True); me.merge_vertices()
    return me


# ---------- the scene env --------------------------------------------------- #
class Env:
    def __init__(self, scene_xml, robot_xy, log, spec=None):
        self.spec = spec or GR.PIPER; self.log = log
        m0 = mujoco.MjModel.from_xml_path(str(scene_xml)); d0 = mujoco.MjData(m0)
        mujoco.mj_forward(m0, d0)
        self.objects = self._find_objects(m0, d0)
        self.sess = GR.build_session(self.spec, scene_xml, robot_xy=robot_xy)
        self.sess._step(0.5)
        self.ideal = {nm: self._obj_pose(nm) for nm in self.objects}
        m = self.sess.m
        if self.spec.name == "piper":
            # REMOVE the contact-sphere pads (now baked into the default mobile_piper
            # asset): disable them so piper grasps with the plain flat box jaw (full
            # 75mm opening) -- the spheres cut the opening to 56mm and regress these
            # near-jaw-width objects.  (YAM keeps its own native grippy pads.)
            for g in range(m.ngeom):
                if "spad_" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""):
                    m.geom_contype[g] = 0; m.geom_conaffinity[g] = 0
                    m.geom_rgba[g][3] = 0.0          # also hide them (no stray red dots)
        # high-friction finger pads for BOTH grippers (rubber pads) -- key for holding
        # smooth/round objects (e.g. fruit) through the lift instead of slipping out.
        for s in ("right", "left"):
            for fb in self.sess.idx.finger_bodies.get(s, ()):
                for g in range(m.ngeom):
                    if m.geom_bodyid[g] == fb and m.geom_contype[g]:
                        m.geom_friction[g][0] = max(float(m.geom_friction[g][0]), 2.0)
        # room interior bounds (xy) from the floor collision box, so stance search
        # keeps the robot base INSIDE the walls (not floating outside the room).
        self.room_lo = self.room_hi = None
        for g in range(m.ngeom):
            n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if "floor_collision" in n and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                c = self.sess.d.geom_xpos[g][:2].copy(); s = m.geom_size[g][:2].copy()
                self.room_lo = c - s; self.room_hi = c + s
                break
        # better grasp contacts: give every free object condim 4 (torsional friction)
        # + decent sliding/torsional/rolling friction so a grasped object resists
        # spinning / rolling out of the jaw (the lid & spice_jar lift-but-slip cases).
        for nm in self.objects:
            b = self._bid(nm)
            if b < 0:
                continue
            st = _subtree(m, b)
            for g in range(m.ngeom):
                if m.geom_bodyid[g] in st:
                    m.geom_condim[g] = 4
                    m.geom_friction[g] = [max(float(m.geom_friction[g][0]), 1.0), 0.05, 0.002]

    def _find_objects(self, m0, d0):
        out = {}
        for j in range(m0.njnt):
            if m0.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
                continue
            b = m0.jnt_bodyid[j]; nm = mujoco.mj_id2name(m0, mujoco.mjtObj.mjOBJ_BODY, b)
            st = _subtree(m0, b)
            szs = [m0.geom_rbound[g] for g in range(m0.ngeom) if m0.geom_bodyid[g] in st]
            rb = max(szs) if szs else 9.0
            if not (0 < rb < 0.25):
                continue
            me = extract_mesh(m0, d0, b)
            if me is None:
                continue
            ext = np.ptp(me.bounds, 0)
            out[nm] = {"rbound": rb, "mesh": me, "minw": float(ext.min()),
                       "min_horiz": float(min(ext[0], ext[1])),
                       "graspable": float(ext.min()) < self.spec.jaw_max}
        return out

    def _bid(self, nm):
        return mujoco.mj_name2id(self.sess.m, mujoco.mjtObj.mjOBJ_BODY, nm)

    def _free_adr(self, nm):
        b = self._bid(nm)
        for j in range(self.sess.m.njnt):
            if self.sess.m.jnt_bodyid[j] == b and self.sess.m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                return self.sess.m.jnt_qposadr[j], self.sess.m.jnt_dofadr[j]
        return None, None

    def _obj_pose(self, nm):
        adr, _ = self._free_adr(nm)
        q = self.sess.d.qpos[adr:adr + 7].copy()
        return {"p": q[:3].copy(), "q": q[3:7].copy()}

    def _obj_penetration(self, nm):
        """Worst interpenetration depth of object `nm` against anything else."""
        m, d = self.sess.m, self.sess.d
        og = self._obj_geoms(nm); w = 0.0
        for c in range(d.ncon):
            con = d.contact[c]
            if con.dist < -w and ((con.geom1 in og) ^ (con.geom2 in og)):
                w = -con.dist
        return w

    def _obj_geoms(self, nm):
        b = self._bid(nm)
        if b < 0:
            return set()
        st = _subtree(self.sess.m, b)
        return {g for g in range(self.sess.m.ngeom) if self.sess.m.geom_bodyid[g] in st}

    def set_obj(self, nm, p, q):
        adr, dof = self._free_adr(nm)
        self.sess.d.qpos[adr:adr + 3] = p; self.sess.d.qpos[adr + 3:adr + 7] = q
        self.sess.d.qvel[dof:dof + 6] = 0
        mujoco.mj_forward(self.sess.m, self.sess.d)

    def penetration(self):
        """Worst robot-vs-ENVIRONMENT interpenetration (ignores robot self-collision).
        Robot geoms are identified by their BODY name (rb_*) -- the arm-link collision
        geoms are unnamed, so classifying by geom name would miss them and miscount a
        robot self-contact (e.g. an arm-base pad touching a link) as an environment hit."""
        d, m = self.sess.d, self.sess.m; worst = 0.0

        def is_robot(gid):
            b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[gid]) or ""
            return b.startswith("rb_")

        for ci in range(d.ncon):
            c = d.contact[ci]
            if is_robot(c.geom1) != is_robot(c.geom2) and c.dist < 0:
                worst = max(worst, -c.dist)
        return worst

    def place_base(self, x, y, yaw):
        """Set base pose WITHOUT stepping (collision probe; can't shove objects)."""
        s = self.sess
        jx, jy = float(x) - s.frame_xy[0], float(y) - s.frame_xy[1]
        s.d.qpos[s.idx.base_q] = [jx, jy, float(yaw)]
        s.d.ctrl[s.idx.base_act] = [jx, jy, float(yaw)]
        mujoco.mj_forward(s.m, s.d)
        return self.penetration()

    def remove_furniture(self, subs):
        """'Delete' static furniture whose body name contains any of `subs`: disable
        its collision and hide it.  Used to clear obstacles (e.g. the cooker) that block
        every stance to a target shelf so the robot can place there."""
        m = self.sess.m; n = 0
        for g in range(m.ngeom):
            bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
            if any(s in bn for s in subs):
                m.geom_contype[g] = 0; m.geom_conaffinity[g] = 0
                m.geom_rgba[g][3] = 0.0; n += 1
        mujoco.mj_forward(m, self.sess.d)
        return n

    def obj_in_gripper(self, nm, arm="right"):
        """Object pose expressed in the gripper(link6) frame -> (p_rel, R_rel)."""
        p_g, R_g = self.sess.gripper_frame(arm)
        o = self._obj_pose(nm); R_o = _quat2mat(o["q"])
        return R_g.T @ (o["p"] - p_g), R_g.T @ R_o

    def _surface_z(self, x, y, *, z_high=2.0, r=0.0):
        """Ray-cast straight down over the object's FOOTPRINT (a 3x3 grid of radius
        `r`) and return the HIGHEST surface hit -- so the object rests on the tallest
        table piece under it and never spawns penetrating an adjacent higher piece.
        Objects are parked far away first, so rays only hit the static scene."""
        m, d = self.sess.m, self.sess.d
        offs = [(0.0, 0.0)] if r <= 0 else [(dx, dy) for dx in (-r, 0.0, r) for dy in (-r, 0.0, r)]
        best = None
        for dx, dy in offs:
            gid = np.array([-1], dtype=np.int32)
            dist = mujoco.mj_ray(m, d, np.array([x + dx, y + dy, z_high]),
                                 np.array([0., 0., -1.]), None, 1, -1, gid)
            if dist >= 0:
                s = z_high - float(dist)
                if best is None or s > best:
                    best = s
        return best

    def randomize_objects(self, seed=0, *, pad=0.06, yaw_jitter=True, max_tries=400,
                          settle=1.0, gap=0.004, min_surf=0.30, max_surf=1.60):
        """Scatter each object to a random xy and REST IT ON THE ACTUAL SURFACE
        under that xy (found by ray-cast), not at its global ideal_z.  Placing at
        ideal_z made objects penetrate whatever surface was actually there (~13mm),
        an unstable state that drifts and tips off after a couple seconds."""
        m, d = self.sess.m, self.sess.d
        rng = np.random.default_rng(seed)
        names = list(self.objects)
        P = np.array([self.ideal[nm]["p"][:2] for nm in names])
        lo, hi = P.min(0) - pad, P.max(0) + pad
        # park every object far away + high so ray-casts only see the static scene
        for i, nm in enumerate(names):
            adr, dof = self._free_adr(nm)
            d.qpos[adr:adr + 3] = [50.0 + 0.5 * i, 50.0, 10.0]; d.qvel[dof:dof + 6] = 0
        mujoco.mj_forward(m, d)
        placed = []
        for nm in names:
            adr, dof = self._free_adr(nm)
            q0 = self.ideal[nm]["q"].copy(); rb = self.objects[nm]["rbound"]
            ext = np.ptp(self.objects[nm]["mesh"].bounds, 0)
            base_off = float(self.objects[nm]["mesh"].bounds[0][2])   # mesh base in obj frame
            fr = 0.5 * float(max(ext[0], ext[1]))                     # footprint radius
            done = False
            for _ in range(max_tries):
                xy = lo + rng.random(2) * (hi - lo)
                if any(np.linalg.norm(xy - pxy) < 0.9 * (rb + prb) for pxy, prb in placed):
                    continue
                surf = self._surface_z(xy[0], xy[1], r=fr)            # highest over footprint
                if surf is None or not (min_surf < surf < max_surf):
                    continue                                          # off-table / floor / ceiling
                quat = q0
                if yaw_jitter:
                    yw = float(rng.uniform(-math.pi, math.pi))
                    R0 = Rotation.from_quat([q0[1], q0[2], q0[3], q0[0]])
                    xyzw = (Rotation.from_euler("z", yw) * R0).as_quat()
                    quat = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]])
                d.qpos[adr:adr + 3] = [xy[0], xy[1], surf - base_off + gap]  # base rests on surface
                d.qpos[adr + 3:adr + 7] = quat; d.qvel[dof:dof + 6] = 0
                mujoco.mj_forward(m, d)
                placed.append((xy.copy(), rb)); done = True; break
            if not done:                                              # fall back to the ideal pose
                p = self.ideal[nm]["p"]
                d.qpos[adr:adr + 3] = p; d.qpos[adr + 3:adr + 7] = self.ideal[nm]["q"]
                d.qvel[dof:dof + 6] = 0; mujoco.mj_forward(m, d)
                placed.append((np.asarray(p[:2]).copy(), rb))
        mujoco.mj_forward(m, d)
        self.sess._step(settle)
        # CORRECTION: any object still penetrating its support (a footprint ray-cast
        # can miss a higher table/edge piece) gets lifted out and re-settled, so
        # nothing spawns intersecting the table.
        for nm in names:
            adr, dof = self._free_adr(nm)
            for _ in range(5):
                p = self._obj_penetration(nm)
                if p < 0.004:
                    break
                d.qpos[adr + 2] += p + 0.012; d.qvel[dof:dof + 6] = 0
                mujoco.mj_forward(m, d)
                self.sess._step(0.4)


# ---------- low-level motion ------------------------------------------------ #
def start_at(sess, arm, q):
    sess.d.qpos[sess.idx.arm_q[arm]] = q; sess.d.ctrl[sess.idx.arm_act[arm]] = q
    mujoco.mj_forward(sess.m, sess.d)


def smooth_to(sess, arm, p, R, *, keys=3, step=4.0, settle=0.15):
    p0, _ = sess.gripper_frame(arm)
    for i in range(1, keys + 1):
        pi = p0 + (np.asarray(p) - p0) * (i / keys)
        sess.move_pose_interp(arm, pi, R, max_step_deg=step, settle_s=settle)


def ik(sess, arm, p, R):
    # link6 must stay above ~floor level (allows grasping objects ON the floor; the old
    # 0.20 m guard auto-rejected every floor-object grasp while find_stance let it pass).
    return p[2] >= 0.05 and sess._ik_pose(arm, np.asarray(p, float), np.asarray(R, float)) is not None


def snap(sess):
    return (sess.d.qpos.copy(), sess.d.qvel.copy(), sess.d.ctrl.copy())


def restore(sess, s):
    sess.d.qpos[:] = s[0]; sess.d.qvel[:] = s[1]; sess.d.ctrl[:] = s[2]
    mujoco.mj_forward(sess.m, sess.d)


# ---------- stance: a fixed reachable base pose for an object --------------- #
ROOM_MARGIN = 0.32          # robot footprint + wall clearance (m)


def find_stance(env, p_o, *, arm="right", kind="pick"):
    """Find a base stance to grasp the object that is (1) INSIDE the room walls,
    (2) collision-free with ~0 interpenetration so stepping physics doesn't shove
    the robot/furniture, and (3) lets a top-down grasp at the object be IK-feasible.
    Sweeps lift x standoff x angle; leaves the stance set; returns True/False."""
    sess = env.sess; Lt = env.spec.l_tcp
    # link6 orientation for a TOP-DOWN grasp WITH THIS GRIPPER's TCP: a top-down grasp
    # frame (z=down) maps to link6 as Rgf @ tcp_R.T (param_to_link6_obj).  Using the
    # bare top-down frame only works for an identity TCP (piper); YAM's tilted TCP
    # needs the multiply or the verified stance can't actually reach the real grasp.
    tcp_R, tcp_p = _tcp(env.spec)
    Rdn = np.array([[1., 0, 0], [0, -1., 0], [0, 0, -1.]]) @ tcp_R.T
    # tuck the arm so the collision check reflects the (tucked) ARRIVAL pose
    sess.d.qpos[sess.idx.arm_q[arm]] = np.array(env.spec.ready_arm)
    sess.d.ctrl[sess.idx.arm_act[arm]] = np.array(env.spec.ready_arm)

    def inside(x, y):
        if env.room_lo is None:
            return True
        return (env.room_lo[0] + ROOM_MARGIN <= x <= env.room_hi[0] - ROOM_MARGIN and
                env.room_lo[1] + ROOM_MARGIN <= y <= env.room_hi[1] - ROOM_MARGIN)

    # Pick a lift that puts the arm SHOULDER a comfortable reach above the object so
    # the top-down grasp descends near-vertically (full extension = marginal IK = the
    # optimized grasp falls outside the workspace, and a shallow rake knocks the object).
    # shoulder_z ~= LIFT_BASE_Z + lift, so lift ~= object_z + (desired shoulder gap above
    # the object) - LIFT_BASE_Z.  For floor fruit this lands near lift 0; for shelf items
    # near their height -- low objects pick LOW lifts, high objects HIGH ones, automatically.
    LIFT_BASE_Z = 0.418                                 # mobile_base+lift+arm_base+link1 at lift=0
    lift_goal = float(np.clip(p_o[2] + 0.45 - LIFT_BASE_Z, 0.0, 1.18))
    LIFTS = (0.0, 0.1, 0.2, 0.28, 0.37, 0.5, 0.62, 0.7, 0.8, 0.9, 1.05, 1.18)
    lifts = sorted(LIFTS, key=lambda L: abs(L - lift_goal))
    # Low objects: reach DOWN, so prefer a CLOSER base (vertical descent). Higher: far first.
    so_close = (0.34, 0.38, 0.42, 0.46, 0.50, 0.56, 0.62)   # close-first, far fallbacks kept
    so_far = (0.56, 0.5, 0.45, 0.40, 0.62, 0.35)
    so_order = so_close if p_o[2] < 0.30 else so_far
    for lift in lifts:
        sess.d.qpos[sess.idx.lift_q] = lift; sess.d.ctrl[sess.idx.lift_act] = lift
        for so in so_order:                                 # ordered by object height
            for ang in np.linspace(0, 2 * math.pi, 16, endpoint=False):
                fwd = np.array([math.cos(ang), math.sin(ang)])
                bxy = p_o[:2] - so * fwd; yaw = math.atan2(fwd[1], fwd[0])
                if not inside(bxy[0], bxy[1]):                 # keep the base in the room
                    continue
                if env.place_base(bxy[0], bxy[1], yaw) > 0.005:  # strict collision-free
                    continue
                # real link6 pose for a top-down grasp at the object centre, using THIS
                # gripper's TCP transform (matches param_to_link6_obj, so a stance that
                # passes here can actually reach the optimized grasps -- not a piper-only
                # idealized pose that leaves YAM grasps IK-infeasible).
                pg = (p_o + np.array([0., 0., 0.02])) - Rdn @ tcp_p
                pa = pg + np.array([0., 0., STANDOFF])
                if (sess._ik_pose(arm, pg, Rdn) is None or
                        sess._ik_pose(arm, pa, Rdn) is None):
                    if DEBUG is not None:                       # IK-infeasible candidate
                        DEBUG.mark_stance(bxy, False, kind); DEBUG.scan()
                    continue
                # verify stepping physics here is non-screwy (no furniture shove)
                saved = snap(sess); sess._step(0.15)
                stable = env.penetration() < 0.01
                restore(sess, saved)
                if DEBUG is not None:                           # reachable (collision-free) candidate
                    DEBUG.mark_stance(bxy, stable, kind); DEBUG.scan()
                if stable:
                    return True
    return False


# ---------- grasp model: interior point + a line through it (NOT antipodal) ---- #
# A grasp is parameterized as x5 = [px, py, pz, az, el] in the OBJECT frame: an
# interior point p and a jaw-axis direction b(az,el).  The gripper closes ALONG b
# around the segment through p; the contacts are where that segment exits the mesh
# on each side of p.  No antipodal/normal reasoning -- just a line through material.
def _ray_exit(mesh, p, d):
    """Nearest surface hit from interior point p along +d (None if the ray escapes)."""
    locs, _, _ = mesh.ray.intersects_location([p], [d])
    if len(locs) == 0:
        return None
    t = (locs - p) @ d
    locs = locs[t > 1e-6]
    if len(locs) == 0:
        return None
    return locs[int(np.argmin(np.linalg.norm(locs - p, axis=1)))]


def line_to_param(mesh, x5, *, jaw_max=JAW):
    """Map x5 -> a 7-D grasp param (object frame): jaw axis b = line dir, grasp
    centre = midpoint of the two segment-mesh intersections, approach = the
    perpendicular-to-b direction closest to straight down.  None if the line does
    not straddle material or the span is wider than the jaw."""
    p = np.asarray(x5[:3], float); az, el = float(x5[3]), float(x5[4])
    b = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    nb = np.linalg.norm(b)
    if nb < 1e-9:
        return None
    b = b / nb
    sp = _ray_exit(mesh, p, b); sm = _ray_exit(mesh, p, -b)
    if sp is None or sm is None:
        return None
    width = float(np.linalg.norm(sp - sm))
    if not (0.005 < width <= jaw_max):
        return None
    c = (sp + sm) / 2.0
    down = np.array([0., 0., -1.])
    a = down - np.dot(down, b) * b                # top-down-most approach ⟂ b
    if np.linalg.norm(a) < 1e-3:                  # b vertical -> any perpendicular
        a = np.cross(b, [1.0, 0, 0])
        if np.linalg.norm(a) < 1e-3:
            a = np.cross(b, [0, 1.0, 0])
    a = a / np.linalg.norm(a)
    Rgf = GS._gripper_R(a, b)
    return np.concatenate([c, Rotation.from_matrix(Rgf).as_rotvec(), [0.0]]), width


def sample_line_grasps(mesh, n, rng, *, jaw_max=JAW):
    """Sample interior points (inside the mesh material) + random line directions,
    keeping x5 seeds whose segment straddles material within the jaw."""
    lo, hi = mesh.bounds
    out, tries = [], 0
    while len(out) < n and tries < n * 80:
        tries += 1
        p = lo + rng.random(3) * (hi - lo)
        if not bool(mesh.contains([p])[0]):
            continue
        x5 = np.array([p[0], p[1], p[2], rng.uniform(-math.pi, math.pi),
                       rng.uniform(-math.pi / 2, math.pi / 2)])
        if line_to_param(mesh, x5, jaw_max=jaw_max) is not None:
            out.append(x5)
    return out


def sample_antipodal_seeds(mesh, n, rng, *, jaw_max=JAW):
    """ANTIPODAL init for the line-grasp CEM: GS.antipodal_pairs finds pairs of
    surface points with opposing normals (a force-closure jaw axis b through the
    contact centre c); convert each to an x5 line seed [c(3), az(b), el(b)].  These
    are higher-quality starting grasps than random interior lines -> better CEM."""
    try:
        pairs = GS.antipodal_pairs(mesh, n_samples=max(800, n * 30),
                                   jaw_max=jaw_max, mu_deg=35.0,
                                   seed=int(rng.integers(1_000_000)))
    except Exception:
        pairs = []
    out = []
    for g in pairs:
        b = np.asarray(g.b, float); nb = np.linalg.norm(b)
        if nb < 1e-9:
            continue
        b = b / nb
        x5 = np.array([g.c[0], g.c[1], g.c[2],
                       math.atan2(b[1], b[0]), math.asin(float(np.clip(b[2], -1, 1)))])
        if line_to_param(mesh, x5, jaw_max=jaw_max) is not None:
            out.append(x5)
        if len(out) >= n:
            break
    return out


# ---------- the scored grasp rollout (CEM objective) ------------------------ #
# carry/shake waypoints (world-frame gripper translation deltas) used to test how
# long the object stays put in the gripper.  Reachable, deterministic, reproducible.
SHAKE = [np.array(d, float) for d in (
    (0, 0, 0.06), (0.06, 0, 0), (-0.12, 0, 0), (0, 0.06, 0),
    (0, -0.12, 0), (0, 0, 0.05), (0.08, 0, 0), (0, 0, -0.05))]
SLIP_P, SLIP_DEG = 0.025, 30.0          # drift tolerances => "still the same grasp"


def eval_grasp(env, nm, st, param, *, arm="right", lift=0.12):
    """Execute `param` from the snapshot `st` and return (score, lifted, stab_frac).
    score = (1 if lifted) + fraction of the shake trajectory completed before the
    object's pose in the gripper frame drifts past tolerance.  Range [0, 2]."""
    sess = env.sess; spec = env.spec
    restore(sess, st)
    o = env._obj_pose(nm); p_o = o["p"].copy(); R_o = _quat2mat(o["q"])
    (pa_o, Ra), (pg_o, Rg) = param_to_link6_obj(param, spec)
    pa, RaW = to_world(pa_o, Ra, p_o, R_o); pg, RgW = to_world(pg_o, Rg, p_o, R_o)

    def done(score, lifted, stab):                            # mark the sampled grasp, then return
        if DEBUG is not None:
            DEBUG.mark_grasp(pg, RgW, score)
        return score, lifted, stab

    if not (ik(sess, arm, pa, RaW) and ik(sess, arm, pg, RgW)):
        return done(-1.0, False, 0.0)
    sess.d.ctrl[sess.idx.arm_act[arm]] = np.array(spec.ready_arm)
    sess.d.qpos[sess.idx.arm_q[arm]] = np.array(spec.ready_arm)
    sess.d.ctrl[sess.idx.grip_act[arm]] = spec.grip_open
    sess.d.qpos[sess.idx.grip_q[arm]] = spec.grip_open
    mujoco.mj_forward(sess.m, sess.d)
    qa = sess._ik_pose(arm, pa, RaW)
    if qa is None:
        return done(-1.0, False, 0.0)
    start_at(sess, arm, qa)
    # REJECT any grasp that pushes the object DOWN into the table (a low/palm-blocked
    # grasp shoves it into the table mesh, which then tunnels it through -- "slips
    # into the table"), or knocks it sideways.  These are bad grasps and must score
    # WORSE than a clean miss so CEM/per-iteration-best never selects (or renders)
    # them.  z is checked after EACH phase (the tunnel-through happens at close/lift).
    SUNK = p_o[2] - 0.03
    def disturbed():
        q = env._obj_pose(nm)["p"]
        return np.linalg.norm(q[:2] - p_o[:2]) > 0.06 or q[2] < SUNK
    smooth_to(sess, arm, pg, RgW, keys=3)
    if disturbed():
        return done(-0.5, False, 0.0)
    z0 = env._obj_pose(nm)["p"][2]
    sess.set_gripper("close", arm=arm)
    if disturbed():                                       # close shoved it into the table
        return done(-0.5, False, 0.0)
    gp, gR = sess.gripper_frame(arm)
    smooth_to(sess, arm, gp + np.array([0, 0, lift]), gR, keys=3)
    if env._obj_pose(nm)["p"][2] < SUNK:                  # tunnelled through during lift
        return done(-0.5, False, 0.0)
    lifted = bool(sess.finger_contact(arm)["holding"] and env._obj_pose(nm)["p"][2] - z0 > 0.03)
    if not lifted:
        return done(0.0, False, 0.0)
    # stability: carry/shake and measure how long the in-gripper pose stays constant
    pref, Rref = env.obj_in_gripper(nm, arm)
    stable = 0
    for d in SHAKE:
        gp, gR = sess.gripper_frame(arm)
        smooth_to(sess, arm, gp + d, gR, keys=2)
        pc, Rc = env.obj_in_gripper(nm, arm)
        dp = float(np.linalg.norm(pc - pref))
        dR = math.degrees(abs(float(np.arccos(np.clip((np.trace(Rref.T @ Rc) - 1) / 2, -1, 1)))))
        if dp < SLIP_P and dR < SLIP_DEG:
            stable += 1
        else:
            break                                   # first slip -> how long it lasted
    stab_frac = stable / len(SHAKE)
    return done(1.0 + stab_frac, True, stab_frac)


def cem_grasp(env, nm, mesh, seeds5, st, *, pop=16, elite=6, iters=8, log=print, jaw_max=JAW):
    """CEM over x5 = [interior point (3), jaw-axis az/el (2)].  Each candidate is
    mapped to an executable grasp by line_to_param and scored by eval_grasp
    (lift + carry/shake stability).  Returns (best_param7, best_x5, score, history)."""
    seeds5 = [np.asarray(s, float) for s in seeds5 if s is not None]
    if not seeds5:
        return None
    rng = np.random.default_rng(0)
    short = nm.split('kitchen_')[-1]

    def evalx(x5):
        r = line_to_param(mesh, x5, jaw_max=jaw_max)
        return (-1.0 if r is None else eval_grasp(env, nm, st, r[0])[0])

    def record(it):
        sc, x5 = best[0]; r = line_to_param(mesh, x5, jaw_max=jaw_max)
        iter_bests.append({"iter": it, "score": round(float(sc), 3),
                           "x5": [round(float(v), 5) for v in x5],
                           "param": ([round(float(v), 5) for v in r[0]] if r else None)})

    pool = [(evalx(s), s) for s in seeds5[:30]]
    best = sorted(pool, key=lambda t: -t[0])[:elite]
    hist = []; iter_bests = []
    record(-1)                                            # best of the seed pool
    std_floor = np.array([0.005, 0.005, 0.005, 0.25, 0.25])
    for it in range(iters):
        E = np.array([p for _, p in best])
        mean = E.mean(0); std = E.std(0) + std_floor
        cand = mean + rng.standard_normal((pop, 5)) * std
        scored = [(evalx(c), c) for c in cand]
        best = sorted(best + scored, key=lambda t: -t[0])[:elite]
        hist.append(round(float(best[0][0]), 3)); record(it)
        log(f"   cem {short} it{it}: best={best[0][0]:.3f}")
    bx5 = best[0][1]; r = line_to_param(mesh, bx5, jaw_max=jaw_max)
    return (r[0] if r else None), bx5, float(best[0][0]), hist, iter_bests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="151")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--n-seeds", type=int, default=40)
    ap.add_argument("--init", default="both", choices=["antipodal", "line", "both"],
                    help="CEM seed init: antipodal pairs, random interior lines, or both")
    ap.add_argument("--objects", default="all",
                    help="comma-separated name substrings to optimize, or 'all' "
                         "(default) for every graspable object in the scene")
    ap.add_argument("--max-objects", type=int, default=99)
    ap.add_argument("--gripper", default="piper", choices=list(GR.SPECS),
                    help="which gripper to optimize for (piper | yam | piper_pads)")
    args = ap.parse_args()
    want = [s for s in args.objects.split(",") if s]
    spec = GR.SPECS[args.gripper]
    scene = SCENE_FMT.format(args.scene)
    outd = HERE / "results"; outd.mkdir(exist_ok=True)
    logs = []
    def log(s):
        print(s, flush=True); logs.append(s)

    m0 = mujoco.MjModel.from_xml_path(scene); d0 = mujoco.MjData(m0); mujoco.mj_forward(m0, d0)
    ctr = []
    for j in range(m0.njnt):
        if m0.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            b = m0.jnt_bodyid[j]
            szs = [m0.geom_rbound[g] for g in range(m0.ngeom) if m0.geom_bodyid[g] in _subtree(m0, b)]
            if szs and 0 < max(szs) < 0.25:
                ctr.append(d0.qpos[m0.jnt_qposadr[j]:m0.jnt_qposadr[j] + 2].copy())
    ctr = np.mean(ctr, 0); robot_xy = (float(ctr[0] - 0.6), float(ctr[1]))
    env = Env(Path(scene), robot_xy, log, spec=spec)
    log(f"[gripper] {args.gripper}")
    all_obj = ("all" in want or not want)
    graspable = [nm for nm, o in env.objects.items()
                 if o["graspable"] and (all_obj or any(w in nm for w in want))]
    log(f"[build] scene {args.scene}; optimizing {len(graspable)} objects: "
        + ", ".join(nm.split('kitchen_')[-1] for nm in graspable))

    # fix the scene: randomize once with the fixed seed
    env.randomize_objects(seed=args.seed)
    log(f"[randomize] seed={args.seed}")

    rng = np.random.default_rng(args.seed)
    base_state = snap(env.sess)
    results = {}
    for nm in graspable[:args.max_objects]:
        short = nm.split('kitchen_')[-1]
        restore(env.sess, base_state)
        mesh = env.objects[nm]["mesh"]
        try:
            mesh.fix_normals()
        except Exception:
            pass
        p_o = env._obj_pose(nm)["p"]
        seeds5, n_anti = [], 0                                 # CEM init seeds
        if args.init in ("antipodal", "both"):
            seeds5 = sample_antipodal_seeds(mesh, args.n_seeds, rng, jaw_max=spec.jaw_max)
            n_anti = len(seeds5)
        if args.init in ("line", "both") and len(seeds5) < args.n_seeds:
            seeds5 = seeds5 + sample_line_grasps(mesh, args.n_seeds - len(seeds5),
                                                 rng, jaw_max=spec.jaw_max)
        if not find_stance(env, p_o):
            log(f"[{short}] no reachable stance -> skip")
            results[nm] = {"reachable": False, "score": None}; continue
        if not seeds5:
            log(f"[{short}] no valid grasp seeds sampled -> skip")
            results[nm] = {"reachable": True, "score": None}; continue
        st = snap(env.sess)                          # robot at the fixed stance
        log(f"[{short}] CEM over {len(seeds5)} seeds ({n_anti} antipodal + "
            f"{len(seeds5)-n_anti} line), {args.iters} iters")
        out = cem_grasp(env, nm, mesh, seeds5, st, pop=args.pop, iters=args.iters,
                        log=log, jaw_max=spec.jaw_max)
        if out is None:
            results[nm] = {"reachable": True, "score": None}; continue
        param, bx5, score, hist, iter_bests = out
        lifted = stab = None
        if param is not None:
            _, lifted, stab = eval_grasp(env, nm, st, param)   # re-eval winner breakdown
        results[nm] = {"reachable": True, "score": round(score, 3),
                       "lifted": bool(lifted), "stability_frac": round(stab, 3) if stab is not None else None,
                       "x5_obj_frame": [round(float(v), 5) for v in bx5],
                       "param_obj_frame": [round(float(v), 5) for v in param] if param is not None else None,
                       "cem_history": hist, "cem_iters": iter_bests}
        log(f"[{short}] DERIVED line-grasp score={score:.3f} lifted={lifted} stability={stab}")
        restore(env.sess, base_state)

    payload = {"scene": args.scene, "seed": args.seed, "gripper": args.gripper,
               "iters": args.iters, "pop": args.pop,
               "grasp_model": "interior_point_plus_line", "init": args.init, "objects": want,
               "n_objects": len(graspable), "score_max": 2.0, "grasps": results}
    out_json = outd / f"grasps_{args.gripper}.json"
    out_json.write_text(json.dumps(payload, indent=2))
    if args.gripper == "piper":                          # keep the default filename too
        (outd / "grasps.json").write_text(json.dumps(payload, indent=2))
    (HERE / "logs").mkdir(exist_ok=True); (HERE / "logs" / "run.log").write_text("\n".join(logs))
    scored = {k: v["score"] for k, v in results.items() if v.get("score") is not None}
    print("===RESULT===")
    print(json.dumps({"scene": args.scene, "seed": args.seed,
                      "n_derived": len(scored),
                      "n_lifted": sum(1 for v in results.values() if v.get("lifted")),
                      "mean_score": round(float(np.mean(list(scored.values()))), 3) if scored else None,
                      "best": max(scored, key=scored.get).split('kitchen_')[-1] if scored else None}))


if __name__ == "__main__":
    main()
