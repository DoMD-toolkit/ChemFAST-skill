---
name: chemfast-setup
description: Inspect the current machine by default or an explicitly requested SSH host. Check platform support and configure Linux workstations for ChemFAST, PyGAMD and GROMACS. Use for dependency checks, GPU and CPU assignments, disk budgets and reusable node configurations for linear polymer MD or polyimide PreSQ.
metadata:
  version: "1.0.0"
---

# ChemFAST environment setup

This skill works independently. Limit setup to the local machine or direct SSH hosts named by the user. Set `S` to the absolute path of the directory containing this SKILL.md. Setup does not launch simulations.

## Check a machine (default)

**Local by default.** For “environment test” or “can this machine run ChemFAST?”, inspect the machine where the current terminal runs. Use the active Python 3 interpreter (`python` or `python3`). No server, SSH configuration or `nodes.json` is needed. Do not search for hosts or ask for a cluster.

```bash
python3 "$S/scripts/site_check.py"
```

**Remote only on request.** When the user requests a remote check, use their existing SSH alias. Ask for the alias only if that remote target is missing. Do not silently switch machines if a check fails.

```bash
python3 "$S/scripts/site_check.py" --ssh HOST
```

Identify the inspected machine using `target`, `hostname` and `system`. Report any `platform_warning` in the user's language. On macOS (Darwin), the PyGAMD CUDA modules required here currently have no native build for Apple Silicon or Intel. Local inventory, RDKit input inspection and viewing reports remain available. Skip native PyGAMD installation and GPU simulation on macOS. A local Linux workstation with NVIDIA CUDA can run both workflows directly.

Report the host, inspected directory, interpreter, detected software and versions, GPU visibility, allowed CPUs, free disk space, problems and checks still needed. Only claim package detection for the inspected interpreter. A login shell may differ from the user's simulation environment. Do not infer GPU allocation from free memory. Report missing access as such. **Stop here. No job was submitted by this check.**

If a report file was requested, append `--report environment_report.json` to save the JSON on the calling machine. Use a fresh private filename. See the [setup guide](references/setup.md) for inspecting a specific working directory.

## Configure or validate a node when requested

1. Use `polymer` for linear polymers, `pi` for polyimide PreSQ or `both` for a shared environment. Follow the [dependency checks](references/environment.md). PI requires the [pinned checkout](assets/upstream-revision.txt). Install software only when requested.
2. To configure a node, confirm assigned resources and paths. Create a private `nodes.json` from the [template](assets/nodes.example.json). Preserve existing settings and keep credentials out of the file. For validation alone, use the supplied configuration without modifying it.
3. Run on the target host from its intended working directory. Substitute the requested workflow and node name.

```bash
python3 "$S/scripts/site_check.py" --nodes nodes.json --node node-a --workflow both
```

Use `--write-env node-a.env` only when asked to generate an environment file. Source only the trusted file just generated on that host. Report dependency checks separately from force-field access, GPU execution and scientific validity. **This skill never submits a simulation.** If the user also requested actual modeling or MD, hand that separate task to the relevant science skill after validating resources.
