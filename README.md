# ChemFAST Skills · v1.0.0

Build polymer models from a list of molecular structures, run molecular dynamics on one or more Linux GPU hosts, and analyze the resulting trajectories. Each skill installs independently. Both simulation workflows read trajectories with MDAnalysis and can share a Python environment.

## Quick start

Open the **repository root** in OpenCode or Codex. Start a new session and ask:

> Use the chemfast skill. What can you help me do? Do not run any jobs.

Start with the machine where the agent's terminal runs. A local workstation needs no SSH server or cluster configuration.

> Use chemfast to check my environment.

For a remote check, explicitly name an existing SSH alias.

> Use chemfast to inspect gpu-a over SSH.

Both checks are read-only. Neither creates a node configuration, runs a demo, submits MD or starts a watcher. The report tells you which host, directory and interpreter were inspected, which packages were detected and what still needs verification. Detection alone cannot establish that a simulation will work.

**Mac users** can run the inventory, inspect PSMILES with RDKit and view reports locally. The [PyGAMD CUDA modules](https://pygamd-v1.readthedocs.io/en/latest/cuda/cu-system-import.html) used here currently have no native macOS build for Apple Silicon or Intel. Run the simulations on a Linux workstation with an NVIDIA GPU and CUDA, locally or via SSH.

Use [chemfast](skills/chemfast/SKILL.md) as the starting point. Describe the outcome you want, such as a minimized structure, a stability check, a batch simulation or a property report. Use a specialist directly if you already know which one you need.

## Choose a skill

| Skill | What you provide | What you get |
|---|---|---|
| [Environment setup](skills/chemfast-setup/SKILL.md) | A local workstation or existing SSH aliases and assigned resources | Dependency checks, a reusable `nodes.json` and a host-specific environment file |
| [High-throughput polymer MD](skills/chemfast-polymer-md/SKILL.md) | A two-ended PSMILES string or a CSV with `mol_id,smiles` | Linear homopolymer models, stability checks, four-temperature trajectories and property tables |
| [Polyimide PreSQ](skills/chemfast-pi-presq/SKILL.md) | Diamines, dianhydrides and reaction SMARTS, or a prepared all-atom model | Relaxation times, the extrapolated glass transition temperature at τ = 100 s and the VFT divergence temperature T₀ |

### What a polymer run includes

**Default end caps.** H replaces the two outermost `*` sites of each linear chain. Internal attachment sites bond to the next unit. Ask for a PSMILES inspection to see the repeat, H-capped trimer, predicted formula and selected functional groups without running MD.

For models alone, stop at the minimized structure and topology. For a stability screen, add 100 ps at 400 K. The standard workflow already includes this check. For each system that passes, it starts a 33 ns simulation from the minimized structure and samples at 600, 800, 900 and 1000 K for 1 ns each.

Each successful run produces an [offline model report](skills/chemfast-polymer-md/SKILL.md#return-the-model-report) with a chain view and periodic cell. A completed screen adds a 2×2 plot of potential energy, temperature, pressure and density. The agent can retrieve the ZIP over SSH, verify its checksum and show the images locally. Trajectories stay on the compute host.

The standard output includes density, radius of gyration, fractional free volume, the radial distribution function, the static structure factor and the self-intermediate scattering function at q = 8 nm⁻¹. Use the saved trajectories for additional measurements such as mean-square displacement, orientational relaxation and scattering at multiple length scales.

## Installation

### Working inside this repository

A clone includes four small project discovery files in [`.agents/skills/`](.agents/skills/). They point to the actual instructions and scripts in `skills/`. Keep both directories together. Do not copy the discovery files alone. Open the folder containing this README so the client sees the project entries.

- **OpenCode** supports [project skill discovery](https://opencode.ai/docs/skills/) under `.agents/skills/`. Ask it to load `chemfast` by name. The exact ID is lowercase. Client versions and permissions can affect discovery.
- **Codex** users can select `$chemfast` from the skill picker or invoke a specialist by its full name.
- **Other projects** can use the ZIP packages below. For a Claude Code project, extract the named skill directories into `.claude/skills/`.

If discovery fails, check that the host allows project skills, that the hidden directory was downloaded, and that the chosen client is open in the correct project. Start a fresh session after changing installation. As a fallback, ask the agent to read `skills/chemfast/SKILL.md` directly. Reading a file manually does not register a skill.

### Installing in a different project

Download the [complete ChemFAST suite](chemfast-v1.0.0.zip) and extract its **four sibling folders** into the target project's `.agents/skills/` directory. Alternatively, install only the specialist you need.

- [Environment setup](chemfast-setup-v1.0.0.zip)
- [Polymer modeling and MD](chemfast-polymer-md-v1.0.0.zip)
- [Polyimide PreSQ](chemfast-pi-presq-v1.0.0.zip)

For a fresh installation, run this command from your target project with the suite ZIP in the current directory. If you already have ChemFAST skill folders there, review them before replacing any local changes.

```bash
python -m zipfile -e chemfast-v1.0.0.zip .agents/skills
```

An agent with file access can also install from a local clone. For example:

> Install the four skill directories from the ChemFAST-skill checkout's skills/ folder into this project's .agents/skills/. Preserve existing customizations, verify the installed files and stop before configuring a machine.

```text
.agents/skills/
├── chemfast/SKILL.md
├── chemfast-setup/SKILL.md
├── chemfast-polymer-md/SKILL.md
└── chemfast-pi-presq/SKILL.md
```

Keep scripts, assets and references inside their respective folders. Choose one language per skill. A client with terminal access can operate on local or assigned SSH hosts. Each execution host needs the relevant software, force-field data, CUDA support and permissions.

### Planning and progress

The polymer planner saves the requested stopping point with each assignment. It reports the aggregate simulated time and disk budget. The planner and status commands omit hardware-dependent time predictions. **Batch launch now requires `nodes.py local ASSIGNMENT --run`.** A bare `local` command does not launch anything. `--check` and `--status` are separate actions. See the [batch commands](skills/chemfast-polymer-md/SKILL.md#4-run-a-batch) before updating existing launch scripts.

Use the read-only status command to review the latest attempts across assignments. Reported stages are snapshots. Verify that processes are still active on the host. For completed standard analyses, request a six-panel property figure, a combined CSV and a coverage summary.

## Example requests

> Use $chemfast-setup to inspect this workstation. Report visible tools, Python packages, CPU limits and disk space. Stop after the read-only inventory.

> Use chemfast to inspect `*CC*`. Show the attachment path, H-capped trimer and expected chain composition. Stop before modeling.

> Use $chemfast-polymer-md to validate the examples and plan assignments using nodes.json. Do not start simulations.

> Use chemfast to build the polymers in polymers.csv. Stop after energy minimization and give me the structures and topology files.

> Use $chemfast-polymer-md to test the polyethylene example on my new node. Stop after 100 ps at 400 K and report the structure checks and screening result.

> Use $chemfast-polymer-md to run all systems in polymers.csv and summarize the six standard properties at four temperatures. List any failed systems and their causes.

> Use $chemfast-pi-presq to check my monomers and prepare the polyimide configurations. Explain the reactive sites and how each system's scattering peak will be selected.

> Use chemfast to check the latest results in assignments/node-a and assignments/node-b. Report completed, failed and pending cases. Plot the six standard properties for completed systems.

## Verification

Run `python tests/check_entrypoints.py` and `python tests/check_workflows.py` from the repository root with the test dependencies of both workflows available in one Python environment. The offline tests cover PSMILES extraction, preview generation and checksum verification. They use simulated command responses for MD stages and synthetic data for trajectory analysis and fitting. Validate GPU execution on the intended Linux host separately.

Keep node settings and environment files in a private working directory. Distinguish a successful build, a completed simulation, usable data and physical equilibration when reporting results. Review upstream licenses before redistributing third-party resources.
