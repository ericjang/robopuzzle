# /// script
# requires-python = ">=3.10"
# dependencies = ["trimesh>=4.0", "numpy>=1.26", "scipy", "networkx", "rtree"]
# ///
"""Object-frame grasp affordance sampling for a parallel-jaw gripper.

A more robust grasp library than `grasp_affordances.py` (which sampled grasp
*directions* against a bounding box). Here a grasp is sampled from the actual
mesh by **antipodal point-pair sampling**, then a **straight-line approach pose**
to the grasp point is sampled and **collision-checked** against the object. Each
affordance is two rigid transforms in the OBJECT frame:

    approach_T_obj   gripper (link6) pose at the pre-grasp standoff
    grasp_T_obj      gripper (link6) pose at the closed grasp

so it is a self-contained, precomputed, object-frame description. Because a grasp
is a rigid gripper<-object transform, the SAME pair is reused for picking the
object wherever it lies and for placing it at a goal (place = reverse grasp):
world poses are `T_world_obj @ {approach,grasp}_T_obj`, and the experiment checks
arm IK feasibility of those at the tipped start pose and the upright goal pose.

Gripper convention (probed from the mobile_piper model):
  tool axis  = link6 +z  (approach direction; TCP is `L_TCP` ahead of link6)
  jaw axis   = link6 +y  (the parallel jaw opens/closes along this)
"""
from __future__ import annotations

import dataclasses

import numpy as np

# -- gripper geometry (metres) ---------------------------------------------- #
L_TCP = 0.135          # link6 -> fingertip midpoint along tool +z
JAW_MAX = 0.068        # max parallel-jaw opening (object must fit)
GRASP_DEPTH = 0.0      # base grasp depth (contact AT the fingertips). Depth is
                       # now a SAMPLED dimension -- see `DEPTHS` / sample_affordances:
                       # each (antipodal pair, approach) is expanded into grasps at
                       # several penetration levels along the approach, so the
                       # contact is offset deeper into the jaw by different amounts.
DEPTHS = (0.0, 0.008, 0.016, 0.024, 0.032)   # penetration offsets sampled / approach
FINGER_LEN = 0.045     # finger length (back from the tip along -approach)
FINGER_TH = 0.013      # finger thickness (outward, along jaw axis)
FINGER_W = 0.022       # finger width (along the third axis)
CLEARANCE = 0.004      # jaw half-open margin beyond the contact half-width
STANDOFF = 0.07        # pre-grasp standoff back along the approach


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _angle(u, v):
    return np.degrees(np.arccos(np.clip(float(np.dot(u, v)), -1.0, 1.0)))


# --------------------------------------------------------------------------- #
# 1. antipodal point-pair sampling
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class Antipodal:
    c: np.ndarray          # contact midpoint (grasp point), object frame
    b: np.ndarray          # jaw axis (unit), object frame
    width: float           # contact separation
    p1: np.ndarray
    p2: np.ndarray
    score: float           # antipodal quality in [0,1] (1 = perfectly aligned)


def antipodal_pairs(mesh, n_samples=800, jaw_max=JAW_MAX, mu_deg=35.0,
                    min_width=0.012, seed=0) -> list[Antipodal]:
    """Sample antipodal contact pairs: from a surface point shoot a ray inward
    along -normal, take the opposing face within the jaw opening, and keep it if
    the line of action lies in both contacts' friction cones (half-angle mu)."""
    import trimesh
    rng = np.random.default_rng(seed)
    pts, fidx = trimesh.sample.sample_surface(mesh, n_samples, seed=int(seed))
    norms = mesh.face_normals[fidx]
    out = []
    for p, n in zip(pts, norms):
        locs, _, idt = mesh.ray.intersects_location([p - n * 1e-4], [-n],
                                                     multiple_hits=True)
        if len(locs) == 0:
            continue
        d = np.linalg.norm(locs - p, axis=1)
        for k in np.argsort(d):
            w = float(d[k])
            if w < min_width or w > jaw_max:
                continue
            p2 = locs[k]
            n2 = mesh.face_normals[idt[k]]
            axis = (p2 - p) / w
            a1, a2 = _angle(axis, -n), _angle(axis, n2)
            if a1 < mu_deg and a2 < mu_deg:
                score = 1.0 - max(a1, a2) / mu_deg
                out.append(Antipodal(0.5 * (p + p2), _unit(axis), w,
                                     p.copy(), p2.copy(), score))
                break
    return _dedupe_pairs(out)


def _dedupe_pairs(pairs, vox=0.012, ang=20.0):
    """Keep the best-scoring pair per (grasp-point voxel, jaw-axis bin)."""
    best = {}
    for g in pairs:
        key = (tuple(np.round(g.c / vox).astype(int)),
               tuple(np.round(np.abs(g.b) / np.sin(np.radians(ang))).astype(int)))
        if key not in best or g.score > best[key].score:
            best[key] = g
    return sorted(best.values(), key=lambda g: -g.score)


# --------------------------------------------------------------------------- #
# 2. approach-pose sampling + 3. collision checks
# --------------------------------------------------------------------------- #
def _gripper_R(approach, jaw):
    """SO(3) with tool axis (+z)=approach, jaw axis (+y)=jaw, right-handed."""
    z = _unit(approach)
    y = _unit(jaw - np.dot(jaw, z) * z)          # re-orthogonalise jaw to z
    x = np.cross(y, z)
    R = np.column_stack([_unit(x), y, z])
    if np.linalg.det(R) < 0:
        R = np.column_stack([-_unit(x), y, z])
    return R


def _finger_points(c, a, b, x, half_open, n=4, depth=GRASP_DEPTH):
    """Sample points inside the two finger boxes + the palm, in object frame.
    Fingers sit just outside the contacts (>= half_open along +-b) and extend
    back along -a from the tip; `depth` seats the contact that far back from the
    tip (the fingertips reach to `+depth` ahead of the grasp point c)."""
    da = np.linspace(depth - FINGER_LEN, depth - 0.002, n)   # tip at +depth, back
    dw = np.linspace(-FINGER_W / 2, FINGER_W / 2, 2)
    pts = []
    for sgn in (+1, -1):                                  # two fingers
        db = np.linspace(half_open, half_open + FINGER_TH, 2) * sgn
        for ai in da:
            for bi in db:
                for xi in dw:
                    pts.append(c + ai * a + bi * b + xi * x)
    # palm: a slab behind the fingers spanning the opening
    for bi in np.linspace(-(half_open + FINGER_TH), half_open + FINGER_TH, 5):
        for xi in dw:
            pts.append(c + (depth - FINGER_LEN - 0.006) * a + bi * b + xi * x)
    return np.array(pts)


def collision_free(mesh, c, a, b, half_open, depth=0.0) -> bool:
    """True if the gripper (fingers + palm) at this pose+penetration does not
    penetrate the object. Uses ray-cast containment (no fcl needed)."""
    x = np.cross(b, a)
    pts = _finger_points(c, a, b, _unit(x), half_open, depth=depth)
    try:
        inside = mesh.contains(pts)
    except Exception:
        return True                                      # be permissive on error
    return not bool(np.any(inside))


@dataclasses.dataclass
class Affordance:
    approach_T_obj: np.ndarray     # 4x4 link6 pose in object frame (pre-grasp)
    grasp_T_obj: np.ndarray        # 4x4 link6 pose in object frame (closed)
    c: np.ndarray                  # antipodal contact midpoint (object frame)
    a: np.ndarray                  # approach axis (object frame)
    b: np.ndarray                  # jaw axis (object frame)
    width: float
    score: float
    contacts: np.ndarray           # 2x3 antipodal contact points (object frame)
    depth: float = 0.0             # penetration offset along approach (sampled)


def _T(R, p):
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = p
    return M


def sample_affordances(mesh, *, n_samples=800, n_approach=8, mu_deg=35.0,
                       standoff=STANDOFF, seed=0, max_per_object=160,
                       max_pairs=200, coll_face_cap=900, depths=DEPTHS,
                       l_tcp=L_TCP, jaw_max=JAW_MAX, tcp_R=None, tcp_p=None
                       ) -> list[Affordance]:
    """Full object-frame affordance library: antipodal pairs x straight-line
    approach directions about the jaw axis x several PENETRATION DEPTHS along the
    approach, collision-filtered.

    The depth sweep offsets the contact deeper into the jaw by different amounts,
    so one antipodal point + approach yields several grasp candidates at different
    levels of penetration (deeper = firmer but more likely to collide).

    For very high-poly meshes the ray-containment collision test is O(faces) and
    blows up, so collision is checked against a cheap proxy (the convex hull)."""
    # gripper TCP transform: grasp-frame (z=approach, y=jaw) expressed in the
    # link6 frame. Default = identity rotation + offset L_TCP along +z (piper);
    # YAM passes its measured tilted frame + 3D pad offset.
    tcp_R = np.eye(3) if tcp_R is None else np.asarray(tcp_R, float)
    tcp_p = np.array([0.0, 0.0, l_tcp]) if tcp_p is None else np.asarray(tcp_p, float)
    pairs = antipodal_pairs(mesh, n_samples=n_samples, jaw_max=jaw_max,
                            mu_deg=mu_deg, seed=seed)
    pairs = pairs[:max_pairs]
    coll = mesh if len(mesh.faces) <= coll_face_cap else mesh.convex_hull
    affs = []
    for g in pairs:
        half_open = min(g.width / 2 + CLEARANCE, jaw_max / 2)
        ref = np.array([0, 0, 1.0]) if abs(g.b[2]) < 0.9 else np.array([1.0, 0, 0])
        a0 = _unit(np.cross(g.b, ref))
        a1 = np.cross(g.b, a0)
        for j in range(n_approach):
            ang = 2 * np.pi * j / n_approach
            a = _unit(np.cos(ang) * a0 + np.sin(ang) * a1)   # approach ⟂ jaw
            R = _gripper_R(a, g.b)                            # grasp frame (world)
            for depth in depths:                             # penetration sweep
                if not collision_free(coll, g.c, a, g.b, half_open, depth):
                    continue
                # link6 pose so the gripper's TCP lands `depth` deep at the contact
                R_link6 = R @ tcp_R.T
                tcp_world = g.c + depth * a
                p_grasp = tcp_world - R_link6 @ tcp_p
                p_appr = p_grasp - standoff * a
                affs.append(Affordance(
                    _T(R_link6, p_appr), _T(R_link6, p_grasp), g.c.copy(), a,
                    g.b.copy(), g.width, g.score, np.array([g.p1, g.p2]), float(depth)))
    affs.sort(key=lambda f: -f.score)
    return affs[:max_per_object]


# --------------------------------------------------------------------------- #
# world conversion (object pose -> link6 world poses for IK)
# --------------------------------------------------------------------------- #
def to_world(T4_obj, p_obj, R_obj):
    """Map an object-frame 4x4 gripper pose to world (p, R) given object pose."""
    Tw = _T(R_obj, np.asarray(p_obj, float)) @ T4_obj
    return Tw[:3, 3].copy(), Tw[:3, :3].copy()


def serialize(aff: Affordance) -> dict:
    return {"approach_T_obj": aff.approach_T_obj.tolist(),
            "grasp_T_obj": aff.grasp_T_obj.tolist(),
            "c": aff.c.tolist(), "a": aff.a.tolist(), "b": aff.b.tolist(),
            "width": round(float(aff.width), 4), "score": round(float(aff.score), 3),
            "contacts": aff.contacts.tolist(), "depth": round(float(aff.depth), 4)}


def deserialize(d: dict) -> Affordance:
    return Affordance(np.array(d["approach_T_obj"]), np.array(d["grasp_T_obj"]),
                      np.array(d["c"]), np.array(d["a"]), np.array(d["b"]),
                      d["width"], d["score"], np.array(d["contacts"]),
                      float(d.get("depth", 0.0)))
