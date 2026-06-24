#!/usr/bin/env bash
# Scene-151 pick-and-place: randomize -> grasp-opt+place per object -> stitch+render.
set -euo pipefail
cd "$(dirname "$0")"
uv run run.py "$@"
