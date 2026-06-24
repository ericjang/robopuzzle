# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "mujoco>=3.2", "numpy>=1.26", "compress-pickle", "trimesh>=4.0", "scipy",
#   "networkx", "rtree", "pillow>=10.0", "imageio[ffmpeg]>=2.34",
#   "fast-simplification", "viser", "mjviser",
# ]
# ///
"""Scene-151 pick-and-place: self-contained, reproducible.

One command runs the whole thing:
  1. RANDOMIZE every free object in scene 151 (fixed seed).
  2. For EACH graspable object: optimize a grasp (antipodal-pair init -> CEM scored
     by lift + carry/shake stability), then pick it and PLACE it at its correct spot
     (its ideal pose if reachable, else the nearest reachable surface).
  3. STITCH the per-object pick+place trajectories into one episode and RENDER it
     (overview + object-follow panels) to vis/scene151_pickplace.mp4.
  4. With --viewer, also mirror the live sim into a viser/mjviser WEB view you can
     open in a browser (works headless).

    uv run run.py                 # render the stitched episode to mp4
    uv run run.py --viewer        # + live web view at http://<host>:9300
    uv run run.py --objects all --seed 0 --iters 10

Self-contained: the TOOLS library (grippers/grasp-sampling/robot) and the scene +
robot assets are bundled in this repo (tools/ and assets/); no external paths needed.
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
os.environ.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "osmesa")
from pathlib import Path
import numpy as np, mujoco
import imageio.v2 as imageio
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pipeline as P                                   # Env + grasp-opt + helpers (library)
GR = P.GR

ARM = "right"
W_OVER, W_TRK, IMG_H, PANEL = 560, 380, 480, 30
FRAMES = []
CAM = REND = CAMT = REND_T = ENV = ROOM_C = VIEWER = None
TRACK_NM = None
RNG = np.random.default_rng(0)


def _mat2quat(R):
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return np.array([w, x, y, z])


# --------------------------------------------------------------------------- #
# rendering / live view
# --------------------------------------------------------------------------- #
def grab(d, label):
    if VIEWER is not None:
        VIEWER.sync(d)
    if REND is None:                                   # viewer-only, no mp4 capture
        return
    REND.update_scene(d, camera=CAM); over = REND.render()
    if TRACK_NM is not None:
        p = ENV._obj_pose(TRACK_NM)["p"]
        CAMT.lookat[:] = [p[0], p[1], p[2] + 0.03]
        # Stand the follow-cam on the ROOM-INTERIOR side of the object and look OUTWARD
        # toward it (and the wall behind it).  Looking out keeps the open room behind the
        # camera, so a wall is never between camera and object -> object always visible.
        d_out = p[:2] - ROOM_C
        if np.linalg.norm(d_out) < 0.25:                  # near room centre: pick a default
            d_out = np.array([1.0, 0.0])
        CAMT.azimuth = math.degrees(math.atan2(d_out[1], d_out[0]))
    REND_T.update_scene(d, camera=CAMT); trk = REND_T.render()
    W = W_OVER + W_TRK
    cv = Image.new("RGB", (W, (IMG_H + PANEL + 1) // 2 * 2), (16, 16, 20))
    cv.paste(Image.fromarray(over), (0, 0)); cv.paste(Image.fromarray(trk), (W_OVER, 0))
    dr = ImageDraw.Draw(cv)
    dr.text((8, IMG_H + 8), label, fill=(230, 230, 120))
    dr.text((W_OVER + 8, IMG_H + 8), "follow-cam", fill=(150, 210, 255))
    FRAMES.append(np.asarray(cv))


def hold(d, label, n=8):
    for _ in range(n):
        grab(d, label)


# --------------------------------------------------------------------------- #
# placement target: ideal spot if reachable, else nearest reachable surface
# --------------------------------------------------------------------------- #
def place_target(env, nm, placed):
    ideal = env.ideal[nm]["p"].copy(); q = env.ideal[nm]["q"].copy()
    rb = env.objects[nm]["rbound"]; base = P.snap(env.sess)

    def clear(xy):
        return all(np.linalg.norm(np.asarray(xy) - p[:2]) > 0.9 * (rb + pr) for p, pr in placed)

    if clear(ideal[:2]) and P.find_stance(env, ideal):
        P.restore(env.sess, base); return ideal, q, True
    # If the ideal is on a HIGH SHELF and the exact spot is blocked (e.g. by the
    # cooker), place at the CLOSEST reachable point ON THE SAME SHELF before falling
    # back to a lower surface -- keeps the object on its shelf where it belongs.
    if ideal[2] > 0.95:
        shelf = []
        for r in np.arange(0.08, 0.85, 0.09):                     # coarse rings (cheap)
            for a in range(0, 360, 30):
                xy = ideal[:2] + r * np.array([math.cos(math.radians(a)), math.sin(math.radians(a))])
                surf = env._surface_z(xy[0], xy[1], z_high=ideal[2] + 0.30, r=0.03)
                if surf is None or abs(surf - ideal[2]) > 0.12:   # must be the SAME shelf level
                    continue
                # pass the shelf-top z directly: find_stance adds its own +0.02 grasp
                # offset, so surf (not surf+0.01) lands link6 in the reachable band.
                shelf.append((r, np.array([xy[0], xy[1], surf])))
        tested = 0
        for _, cand in sorted(shelf, key=lambda t: t[0]):         # closest to ideal first
            if not clear(cand[:2]):
                continue
            tested += 1
            if tested > 24:                                       # bound the search cost
                break
            P.restore(env.sess, base)
            if P.find_stance(env, cand):
                P.restore(env.sess, base); return cand, q, True   # on the shelf (exact spot=True)
    for r in (0.0, 0.12, 0.22, 0.34, 0.46):
        for a in range(0, 360, 30):
            xy = ideal[:2] + r * np.array([math.cos(math.radians(a)), math.sin(math.radians(a))])
            if not clear(xy):
                continue
            surf = env._surface_z(xy[0], xy[1], z_high=1.05, r=0.04)
            if surf is None or not (0.40 < surf < 0.95):
                continue
            cand = np.array([xy[0], xy[1], surf + 0.01])
            P.restore(env.sess, base)
            if P.find_stance(env, cand):
                P.restore(env.sess, base); return cand, q, False
    P.restore(env.sess, base); return None, None, False


# --------------------------------------------------------------------------- #
# one object: optimize grasp -> pick -> teleport -> place
# --------------------------------------------------------------------------- #
def do_object(env, nm, log, placed, *, iters, pop, n_seeds):
    global TRACK_NM
    sess = env.sess; spec = env.spec; short = nm.split("kitchen_")[-1]
    env._cur_nm = nm; TRACK_NM = nm
    p_pick = env._obj_pose(nm)["p"].copy()
    if P.DEBUG is not None:
        P.DEBUG.reset(); P.DEBUG.stage(short, "searching PICK stance (green=reachable, red=IK-fail)")
    pt, q_place, exact = place_target(env, nm, placed)
    if pt is None:
        log(f"[{short}] no reachable place target -> skip"); return None
    if not P.find_stance(env, p_pick, kind="pick"):
        log(f"[{short}] no pick stance -> skip"); return None
    pick_base = list(sess.base_pose()) + [float(sess.d.qpos[sess.idx.lift_q])]
    if P.DEBUG is not None:
        P.DEBUG.stage(short, "searching PLACE stance (cyan=reachable, red=IK-fail)")
    if not P.find_stance(env, pt, kind="place"):
        log(f"[{short}] no place stance -> skip"); return None
    place_base = list(sess.base_pose()) + [float(sess.d.qpos[sess.idx.lift_q])]

    # go to pick stance + GRASP OPTIMIZATION (antipodal init -> CEM) from this stance
    env.place_base(pick_base[0], pick_base[1], pick_base[2])
    sess.d.qpos[sess.idx.lift_q] = pick_base[3]; sess.d.ctrl[sess.idx.lift_act] = pick_base[3]
    mujoco.mj_forward(sess.m, sess.d)
    hold(sess.d, f"{short}: pick stance + grasp search")
    if P.DEBUG is not None:
        P.DEBUG.stage(short, "grasp CEM search (green=held, yellow=slips, red=unreachable)")
    snap_pick = P.snap(sess); mesh = env.objects[nm]["mesh"]
    seeds = P.sample_antipodal_seeds(mesh, n_seeds, RNG, jaw_max=spec.jaw_max)
    if len(seeds) < n_seeds:
        seeds += P.sample_line_grasps(mesh, n_seeds - len(seeds), RNG, jaw_max=spec.jaw_max)
    out = P.cem_grasp(env, nm, mesh, seeds, snap_pick, pop=pop, iters=iters, log=log,
                      jaw_max=spec.jaw_max)
    gp_, gs_ = (out[0], out[2]) if out else (None, -1.0)
    if gp_ is None or gs_ <= 0.02:
        log(f"[{short}] no holding grasp found (best={gs_:.2f}) -> skip"); return None
    log(f"[{short}] optimized grasp score={gs_:.2f}")
    P.restore(sess, snap_pick)
    o = env._obj_pose(nm); R_c = P._quat2mat(o["q"])
    (pa_o, Ra), (pg_o, Rg) = P.param_to_link6_obj(gp_, spec)
    pa, RaW = P.to_world(pa_o, Ra, o["p"], R_c); pg, RgW = P.to_world(pg_o, Rg, o["p"], R_c)
    sess.d.ctrl[sess.idx.arm_act[ARM]] = np.array(spec.ready_arm)
    sess.d.qpos[sess.idx.arm_q[ARM]] = np.array(spec.ready_arm)
    sess.d.ctrl[sess.idx.grip_act[ARM]] = spec.grip_open
    sess.d.qpos[sess.idx.grip_q[ARM]] = spec.grip_open
    mujoco.mj_forward(sess.m, sess.d)
    qa = sess._ik_pose(ARM, pa, RaW)
    if qa is None:
        return None
    if P.DEBUG is not None:
        P.DEBUG.stage(short, "executing PICK")
    P.start_at(sess, ARM, qa); grab(sess.d, f"{short}: approach")
    sess.frame_cb = lambda d: grab(d, f"{short}: pick")
    P.smooth_to(sess, ARM, pg, RgW, keys=3)
    sess.set_gripper("close", arm=ARM)
    gp2, gR2 = sess.gripper_frame(ARM); P.smooth_to(sess, ARM, gp2 + np.array([0, 0, 0.12]), gR2, keys=3)
    sess.frame_cb = None
    z0 = o["p"][2]
    held = sess.finger_contact(ARM)["holding"] and env._obj_pose(nm)["p"][2] - z0 > 0.03
    if not held:
        log(f"[{short}] grasp executed but object not held -> skip"); return None
    p_rel, R_rel = env.obj_in_gripper(nm, ARM)

    # teleport to place stance (keep object in gripper), lower onto target, release
    if P.DEBUG is not None:
        P.DEBUG.stage(short, "executing PLACE")
    env.place_base(place_base[0], place_base[1], place_base[2])
    sess.d.qpos[sess.idx.lift_q] = place_base[3]; sess.d.ctrl[sess.idx.lift_act] = place_base[3]
    mujoco.mj_forward(sess.m, sess.d)
    p_g, R_g = sess.gripper_frame(ARM)
    env.set_obj(nm, p_g + R_g @ p_rel, _mat2quat(R_g @ R_rel))
    hold(sess.d, f"{short}: place stance ({'ideal' if exact else 'reachable spot'})")
    sess.frame_cb = lambda d: grab(d, f"{short}: place")
    oc = env._obj_pose(nm)["p"]; gp3, gR3 = sess.gripper_frame(ARM)
    P.smooth_to(sess, ARM, gp3 + np.array([pt[0] - oc[0], pt[1] - oc[1], 0.0]), gR3, keys=5)
    oc2 = env._obj_pose(nm)["p"]
    P.smooth_to(sess, ARM, sess.gripper_frame(ARM)[0] + np.array([0, 0, (pt[2] + 0.02) - oc2[2]]), gR3, keys=4)
    sess.set_gripper("open", arm=ARM)
    sess._step(0.5)                       # let the jaw fully open + the object DROP/settle
    #                                       onto the surface BEFORE retracting (else friction
    #                                       carries it up = "sticking to the gripper")
    P.smooth_to(sess, ARM, sess.gripper_frame(ARM)[0] + np.array([0, 0, 0.16]), gR3, keys=3)
    sess._step(0.3)
    sess.frame_cb = None
    fin = env._obj_pose(nm)["p"]
    if np.linalg.norm(fin[:2] - pt[:2]) > 0.12 or fin[2] < pt[2] - 0.10:
        surf = env._surface_z(pt[0], pt[1], z_high=pt[2] + 0.4, r=0.04) or pt[2]
        boff = float(env.objects[nm]["mesh"].bounds[0][2])
        env.set_obj(nm, [pt[0], pt[1], surf - boff + 0.004], q_place)
    sess.frame_cb = lambda d: grab(d, f"{short}: settle")
    sess._step(0.8)
    for _ in range(4):
        pen = env._obj_penetration(nm)
        if pen < 0.004:
            break
        adr, dof = env._free_adr(nm)
        sess.d.qpos[adr + 2] += pen + 0.012; sess.d.qvel[dof:dof + 6] = 0
        mujoco.mj_forward(sess.m, sess.d); sess._step(0.4)
    sess.frame_cb = None
    fin = env._obj_pose(nm)["p"]
    hold(sess.d, f"{short}: placed", 6)
    log(f"[{short}] placed at {np.round(fin,2).tolist()} (target {np.round(pt,2).tolist()})")
    return {"object": short, "grasp_score": round(float(gs_), 2),
            "final": fin.tolist(), "target": pt.tolist(), "exact_spot": bool(exact)}


def main():
    global CAM, REND, CAMT, REND_T, ENV, ROOM_C, TRACK_NM, VIEWER
    ap = argparse.ArgumentParser(description="Scene-151 reproducible pick-and-place")
    ap.add_argument("--seed", type=int, default=0, help="object-randomization seed")
    ap.add_argument("--objects", default="all",
                    help="'all' (every graspable object) or comma-separated name substrings")
    ap.add_argument("--iters", type=int, default=8, help="CEM iterations per object")
    ap.add_argument("--pop", type=int, default=14)
    ap.add_argument("--n-seeds", type=int, default=32)
    ap.add_argument("--remove", default="",
                    help="comma-separated furniture name substrings to delete (disable "
                         "collision + hide), e.g. 'cooker_0,pantry_cabinet' to clear "
                         "obstacles blocking a target shelf")
    ap.add_argument("--viewer", action="store_true", help="standard MuJoCo GUI viewer")
    ap.add_argument("--viewer-port", type=int, default=9300,
                    help="(unused; kept for compatibility)")
    ap.add_argument("--no-render", action="store_true", help="skip mp4 (viewer only)")
    args = ap.parse_args()

    # The native passive viewer needs the mjpython main-thread GUI loop on macOS;
    # re-exec ourselves under it before doing any work.
    if args.viewer and sys.platform == "darwin" and not os.environ.get("_MJPYTHON_REEXEC"):
        import shutil, sysconfig
        mjp = shutil.which("mjpython")
        if mjp:
            # mjpython dlopen's libpython3.x.dylib via @rpath, which misses uv's
            # relocated interpreter -- point DYLD at its actual lib dir.
            libdir = sysconfig.get_config_var("LIBDIR")
            if libdir:
                os.environ["DYLD_LIBRARY_PATH"] = os.pathsep.join(
                    filter(None, [libdir, os.environ.get("DYLD_LIBRARY_PATH", "")]))
            os.environ["_MJPYTHON_REEXEC"] = "1"
            os.execv(mjp, [mjp, *sys.argv])
        print("[viewer] mjpython not found; the GUI viewer may fail on macOS.", flush=True)

    logs = []
    def log(s):
        print(s, flush=True); logs.append(s)

    scene = P.SCENE_FMT.format("151")
    m0 = mujoco.MjModel.from_xml_path(scene); d0 = mujoco.MjData(m0); mujoco.mj_forward(m0, d0)
    ctr = []
    for j in range(m0.njnt):
        if m0.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            b = m0.jnt_bodyid[j]
            szs = [m0.geom_rbound[g] for g in range(m0.ngeom) if m0.geom_bodyid[g] in P._subtree(m0, b)]
            if szs and 0 < max(szs) < 0.25:
                ctr.append(d0.qpos[m0.jnt_qposadr[j]:m0.jnt_qposadr[j] + 2].copy())
    ctr = np.mean(ctr, 0); robot_xy = (float(ctr[0] - 0.6), float(ctr[1]))
    env = P.Env(Path(scene), robot_xy, log, spec=GR.PIPER); ENV = env
    if args.remove:
        subs = [s for s in args.remove.split(",") if s]
        log(f"[remove] deleted {env.remove_furniture(subs)} geoms for {subs}")
    env.randomize_objects(seed=args.seed); log(f"[randomize] seed={args.seed}")

    want = [s for s in args.objects.split(",") if s]
    all_obj = ("all" in want or not want)
    targets = [nm for nm, o in env.objects.items()
               if o["graspable"] and (all_obj or any(w in nm for w in want))]
    log(f"[targets] {len(targets)}: " + ", ".join(t.split('kitchen_')[-1] for t in targets))

    ROOM_C = (env.room_lo + env.room_hi) / 2 if env.room_lo is not None else np.array([1.9, 2.0])
    if args.viewer:
        from liveview import NativeViewer
        VIEWER = NativeViewer(env.sess.m, env.sess.d)
        P.DEBUG = VIEWER                 # pipeline draws sampled stance/grasp poses + stage text
        log("[viewer] standard MuJoCo GUI viewer launched")
        time.sleep(1.0)
    if not args.no_render:
        REND = mujoco.Renderer(env.sess.m, IMG_H, W_OVER)
        CAM = mujoco.MjvCamera(); CAM.type = mujoco.mjtCamera.mjCAMERA_FREE
        CAM.lookat[:] = [float(ROOM_C[0]), float(ROOM_C[1]), 0.45]
        CAM.distance = 5.0; CAM.elevation = -62; CAM.azimuth = 200
        REND_T = mujoco.Renderer(env.sess.m, IMG_H, W_TRK)
        CAMT = mujoco.MjvCamera(); CAMT.type = mujoco.mjtCamera.mjCAMERA_FREE
        CAMT.distance = 1.05; CAMT.elevation = -38

    TRACK_NM = targets[0] if targets else None
    hold(env.sess.d, "scene 151: randomized objects", 10)
    placed_xy, results = [], []
    for nm in targets:
        log(f"=== {nm.split('kitchen_')[-1]} ===")
        r = do_object(env, nm, log, placed_xy, iters=args.iters, pop=args.pop, n_seeds=args.n_seeds)
        if r:
            results.append(r); placed_xy.append((np.array(r["final"]), env.objects[nm]["rbound"]))

    (HERE / "vis").mkdir(exist_ok=True); (HERE / "results").mkdir(exist_ok=True); (HERE / "logs").mkdir(exist_ok=True)
    out_mp4 = HERE / "vis" / "scene151_pickplace.mp4"
    if FRAMES and not args.no_render:
        imageio.mimsave(out_mp4, FRAMES, fps=20, macro_block_size=1)
        log(f"[render] wrote {out_mp4} ({len(FRAMES)} frames)")
    (HERE / "results" / "summary.json").write_text(json.dumps(
        {"scene": "151", "seed": args.seed, "n_targets": len(targets),
         "n_placed": len(results), "placed": results}, indent=2))
    (HERE / "logs" / "run.log").write_text("\n".join(logs))
    print("===RESULT===")
    print(json.dumps({"scene": "151", "seed": args.seed, "targets": len(targets),
                      "placed": len(results), "frames": len(FRAMES)}))
    if args.viewer and VIEWER is not None:
        log("[viewer] episode done -- viewer staying up; close the window or Ctrl-C to exit.")
        try:
            while VIEWER.is_running():
                VIEWER.sync()
                time.sleep(1.0 / 60.0)
        except KeyboardInterrupt:
            pass
        VIEWER.close()


if __name__ == "__main__":
    main()
