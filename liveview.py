"""Optional live web viewer for realistic_control rollouts.

Mirrors the running MuJoCo sim into a viser/mjviser web view so you can watch
the RB-Y1 in 3D *while* collect_realistic_rollouts.py runs — the headless
collector (MUJOCO_GL=osmesa) otherwise only emits mp4s after each rollout.

Headless-friendly: viser serves a browser client over a websocket, so no GL
display is needed on the host. State is pushed from the same thread that steps
the sim (via the Executor's `frame_cb`), so there is no MjData race. Updates
are throttled to keep the websocket light.

Enable with `--view`; open the printed URL (forward the port the same way you
forward the scene browser's 8093).
"""
from __future__ import annotations

import time

import numpy as np
import mujoco


class LiveViewer:
    """A viser server mirroring a live MjData. Call `sync(d)` per control step."""

    def __init__(self, model: mujoco.MjModel, port: int = 9300,
                 max_fps: float = 25.0) -> None:
        import viser
        from mjviser import ViserMujocoScene

        self.server = viser.ViserServer(port=port)
        self.scene = ViserMujocoScene(self.server, model, 1)
        self._min_dt = 1.0 / max_fps if max_fps > 0 else 0.0
        self._last = 0.0

    def sync(self, d: mujoco.MjData) -> None:
        now = time.perf_counter()
        if now - self._last < self._min_dt:
            return
        self._last = now
        self.scene.update_from_mjdata(d)


class NativeViewer:
    """The standard MuJoCo GUI viewer (mujoco.viewer.launch_passive).

    Same `sync(d)` interface as LiveViewer so run.py can swap them freely.  The
    passive viewer binds to the (model, data) pair given here and renders that
    data on `sync()`; run.py always steps the one `sess.d`, so passing it once
    is enough.  On macOS this MUST run under the `mjpython` launcher (run.py
    re-execs itself accordingly).
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData,
                 max_fps: float = 60.0) -> None:
        import mujoco.viewer

        self.handle = mujoco.viewer.launch_passive(
            model, data, show_left_ui=False, show_right_ui=False)
        self._scn = self.handle.user_scn
        self._min_dt = 1.0 / max_fps if max_fps > 0 else 0.0
        self._last = 0.0
        self._scan_dt = 1.0 / 30.0          # slower cadence while scanning stances
        self._scan_last = 0.0

    def sync(self, d: mujoco.MjData | None = None) -> None:
        now = time.perf_counter()
        if now - self._last < self._min_dt:
            return
        self._last = now
        self.handle.sync()

    def is_running(self) -> bool:
        return self.handle.is_running()

    def close(self) -> None:
        self.handle.close()

    # ----------------------------------------------------------------- #
    # debug overlays (used by pipeline.py via the P.DEBUG hook) -- show the
    # robot poses being sampled during stance/grasp search + a stage label.
    # ----------------------------------------------------------------- #
    def stage(self, title: str, detail: str = "") -> None:
        try:
            self.handle.set_texts(
                (mujoco.mjtGridPos.mjGRID_TOPLEFT, 0, f"STAGE: {title}", detail))
        except Exception:
            pass

    def reset(self) -> None:
        """Drop all accumulated sample markers (call once per object)."""
        self._scn.ngeom = 0

    def _add(self, gtype, size, pos, mat, rgba) -> None:
        s = self._scn
        if s.ngeom >= s.maxgeom:
            return
        mujoco.mjv_initGeom(
            s.geoms[s.ngeom], gtype,
            np.asarray(size, float), np.asarray(pos, float),
            np.asarray(mat, float).reshape(9), np.asarray(rgba, np.float32))
        s.ngeom += 1

    def mark_stance(self, xy, valid: bool, kind: str = "pick") -> None:
        """A sphere at a sampled base position: green/cyan = reachable stance,
        red = IK-infeasible.  `kind` distinguishes pick (green) vs place (cyan)."""
        if valid:
            rgba = (0.1, 0.85, 0.2, 0.9) if kind == "pick" else (0.1, 0.7, 0.9, 0.9)
        else:
            rgba = (0.9, 0.2, 0.15, 0.55)
        self._add(mujoco.mjtGeom.mjGEOM_SPHERE, (0.04, 0.04, 0.04),
                  (float(xy[0]), float(xy[1]), 0.05), np.eye(3), rgba)

    def mark_grasp(self, pos, mat, score: float) -> None:
        """A small frame-marker at a sampled grasp TCP, colored by outcome:
        green = lifted & held, yellow = reachable but slips, red = unreachable/bad."""
        if score >= 1.0:
            rgba = (0.1, 0.9, 0.2, 0.95)
        elif score >= 0.0:
            rgba = (0.95, 0.8, 0.1, 0.8)
        else:
            rgba = (0.9, 0.2, 0.15, 0.6)
        self._add(mujoco.mjtGeom.mjGEOM_BOX, (0.012, 0.012, 0.05), pos, mat, rgba)

    def scan(self) -> None:
        """Throttled sync used while sweeping candidate stances so the robot is
        seen stepping through the sampled poses (without flooding the GL loop)."""
        now = time.perf_counter()
        if now - self._scan_last < self._scan_dt:
            return
        self._scan_last = now
        self.handle.sync()
