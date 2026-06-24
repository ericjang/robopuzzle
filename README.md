# robot puzzle

Self-contained, reproducible pick-and-place puzzle for robotics.

## The task
A **mobile manipulator** has to **reset the room**: starting from a randomized scene
where every free object has been scattered across the floor and surfaces, pick up each
object and put it back where it belongs, until the room is tidy again.

| Start — after randomization | Scene | Goal — clean room |
| --- | --- | --- |
| ![after randomization](after_randomization.png) | ![preview](preview.png) | ![clean room](clean.png) |

One command runs the whole pipeline:
1. **Randomize** every free object in the scene (fixed `--seed`).
2. For each **graspable** object: **optimize a grasp** (antipodal-pair init → CEM
   scored by lift + carry/shake stability), then **pick** and **place** it at its
   correct spot (ideal pose if reachable, else nearest reachable surface).
3. **Stitch** the per-object trajectories into one episode and **render** it
   (overview + object-follow panels) → `vis/scene151_pickplace.mp4`.
4. `--viewer`: also mirror the live sim into a **viser/mjviser web view** (headless-OK).

## Run
```bash
./launch.sh                      # render the stitched episode to mp4
./launch.sh --viewer             # + live web view (open http://<host>:9300)
./launch.sh --objects all --seed 0 --iters 10
./launch.sh --viewer --no-render # interactive only, no mp4
```
Useful flags: `--seed`, `--objects all|<substr,substr>`, `--iters/--pop/--n-seeds`
(CEM budget), `--viewer-port`.

## Outputs
`vis/scene151_pickplace.mp4`, `results/summary.json`, `logs/run.log`.

## Puzzle Ideas

These are by no means exhausive! There are many interesting avenues to pursue

- How to do bimanual & dextrous tasks? e.g. pick up, re-orient, handover to other gripper, re-orient, place down
- How to do other kinds of functional grasping? e.g. grabbing a wooden spoon to cook with it
- The grasping “cheats” physics when optimizing grasps for picking objects. Can you prevent this?
- Can you get Claude / Codex to directly emit controls? How much investment on LLM RL (calling right tool) vs. improving the tools? (e.g. a better grasping primitive)
- Hardware design: can you design a form factor that can achieve better reach, e.g. corner high shelf without colliding with stove?

## Layout
- `run.py` — orchestrator (randomize → per-object grasp-opt+pick+place → stitch/render/viewer).
- `pipeline.py` — Env build, object randomization, grasp model + antipodal/CEM optimizer,
  collision-free in-room stance search, grasp execution helpers.
- `liveview.py` — viser/mjviser live web viewer.

## Dependencies
[`uv`](https://docs.astral.sh/uv/) is the only prerequisite — Python deps are declared as
PEP-723 inline metadata in `run.py` and fetched automatically on first launch (mujoco,
numpy, trimesh, scipy, pillow, imageio, viser/mjviser, …). The **tools** library
(`tools/`) and the scene + robot assets (`assets/`) are **bundled in this repo**, so no
external paths need editing.

## Notes / honest limits
- Uses the **widened piper** gripper (135 mm jaw) so it fits scene-151 objects up to
  ~120 mm (fruit, jars, glasses, containers).
- Top-down parallel-jaw grasping can't stably lift **smooth round objects lying flat on
  the floor** (they pop out of the grip) — those are reported as skipped, not forced.
