#!/usr/bin/env python3
"""Check PI simulation completion and write fresh analysis input lists.

Reused completion checks in the m2.6 analysis.
Only uses the Python standard library. Original simulation files are read-only.
"""

import re
from pathlib import Path


# File names follow tree.txt. Change these for another simulation layout.
RUN_SUBDIR = Path("Run_Data/Run")
STAGES = {"small": "small_ini", "anneal": "anneal"}
SMALL_TOPOLOGY = "small_ini.tpr"
SMALL_TRAJECTORIES = (
    "small_800_uw.xtc",
    "small_900_uw.xtc",
    "small_1000_uw.xtc",
)


def last_parameter(text, name, default=None):
    values = re.findall(rf"^\s*{re.escape(name)}\s*=\s*([^\s;]+)", text, re.M)
    return float(values[-1]) if values else default


def check_stage(run_dir, stem):
    gro = run_dir / f"{stem}.gro"
    log = run_dir / f"{stem}.log"
    result = {"status": "missing", "final_step": "", "target_step": "",
              "final_time_ps": "", "target_time_ps": "", "reason": ""}
    missing = [p.name for p in (gro, log) if not p.is_file() or p.stat().st_size == 0]
    if missing:
        result["reason"] = "Missing/empty: " + ", ".join(missing)
        return result

    text = log.read_text(errors="replace")
    finish = text.rfind("Finished mdrun")
    # Appended logs can contain a successful old run followed by a new run.
    start = max(text.rfind("Started mdrun"), text.rfind("starting mdrun"))
    fatal = text.rfind("Fatal error")
    if finish < 0 or finish < start or finish < fatal:
        result.update(status="unfinished", reason="Latest run has no normal finish marker")
        return result

    nsteps = last_parameter(text, "nsteps")
    init_step = last_parameter(text, "init-step", 0)
    dt = last_parameter(text, "dt")
    tinit = last_parameter(text, "tinit", 0)
    steps = re.findall(r"^\s*Step\s+Time\s*\n\s*(\d+)\s+([-+\deE.]+)", text, re.M)
    if steps:
        result["final_step"] = int(steps[-1][0])

    with gro.open(errors="replace") as stream:
        title = stream.readline()
    time_match = re.search(r"\bt\s*=\s*([-+\deE.]+)", title)
    if time_match:
        result["final_time_ps"] = float(time_match.group(1))

    # A clean maxh/signal exit can also write .gro and 'Finished mdrun'.
    # Check the planned endpoint instead of treating that marker alone as done.
    if nsteps is None or nsteps < 0:
        result.update(status="finished_unverified", reason="No finite nsteps in log")
        return result
    target_step = int(init_step + nsteps)
    result["target_step"] = target_step
    if dt is not None:
        target_time = tinit + target_step * dt
        result["target_time_ps"] = target_time
    else:
        target_time = None

    if target_time is not None and time_match:
        # Allow rounding of the time written in the GRO title, not a full MD step.
        tolerance = max(1e-5, abs(dt) * 0.01)
        reached = result["final_time_ps"] >= target_time - tolerance
        evidence = "GRO final time versus planned endpoint"
    elif steps:
        reached = result["final_step"] >= target_step
        evidence = "Last logged step versus planned endpoint"
    else:
        result.update(status="finished_unverified", reason="Cannot read final time or step")
        return result

    result.update(status="done" if reached else "stopped_early", reason=evidence)
    return result


