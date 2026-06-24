"""Minimal tools package for the self-contained scene151_pickplace bundle.

Only the modules the pipeline needs are bundled (mobile_piper, grippers,
grasp_sampling).  The agent-facing schema (agent_tools) is intentionally omitted.
Import the submodules directly:

    from tools import grippers, grasp_sampling
    from tools.mobile_piper import build_session
"""
