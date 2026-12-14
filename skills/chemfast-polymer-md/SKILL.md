---
name: chemfast-polymer-md
description: Use ChemFAST, PyGAMD and GROMACS to build linear homopolymers from two-ended PSMILES, screen model stability, run high-throughput molecular dynamics at four temperatures, or analyze trajectories from completed runs. Supports a single system or a CSV batch on one or more Linux GPU hosts.
metadata:
  version: "1.0.0"
---

# ChemFAST high-throughput polymer modeling and molecular dynamics

Explain the plan in the user's language. Give the number of systems, what will run for each, where the workflow stops and what files to expect. Choose the steps from the user's scientific goal. Keep command flags out of the initial discussion unless the user asks for them. If the user only requests a plan or estimate, stop before launching jobs.

Ask for missing monomers, essential chemistry or resource assignments when needed. Preserve the supplied PSMILES, end groups and stereochemistry. Never infer a structure from a name alone.

A machine or software check belongs to `chemfast-setup` and ends with a report. Never use the demo or a simulation to answer an environment check.

## Choose the scope

| User goal | Work and deliverables | Entry point |
|---|---|---|
| Validate inputs or plan a batch | Check attachment sites, estimate chain and atom counts, and optionally assign systems to hosts. No simulation runs. | `nodes.py validate` or `nodes.py plan` |
| Build models only | Pack and minimize the system. Deliver `evaluation/em/em0.gro`, `aa/system.top`, its includes and `result.json`. Skip the 400 K screen and production. | `run_system.py --profile model` |
| Run an explicit stability screen | Build, pack and minimize each model, then run 100 ps at 400 K. Stop and report the final structure, logs and screening status. | `run_system.py --profile screen` |
| Run the complete workflow or obtain routine properties | After screening, run 33 ns of MD including 1 ns of sampling at each of 600, 800, 900 and 1000 K. Report six properties in a CSV and four NPZ files. | `run_system.py --profile standard` (default) or `nodes.py local` |
| Study diffusion, orientational relaxation or motion across length scales | Use the same 33 ns simulation with extended analysis. Save multi-q scattering, mean-square displacements, autocorrelation functions, coordination numbers and dihedral distributions in a PKL file. Allow extra memory, GPU memory and temporary storage. | `run_system.py --profile full` |

**The standard workflow includes the complete simulation.** Its six observables are density, radius of gyration (Rg), fractional free volume (FFV), the radial distribution function (RDF), the static structure factor S(q) and the self-intermediate scattering function F(q,t) at q = 8 nm⁻¹. Mention extended analysis only when the user needs extra observables. If the trajectories already exist, go to section 5.

For a requested simulation pilot, recommend one representative system from the supplied list. Use polyethylene (`PE_DEMO`) only if the user chose the examples. If they requested the whole batch, honor that scope. A standalone screen stops after 100 ps. When production is already requested, use the workflow that includes screening so the model is built only once.

For example, if the user explicitly wants to simulate the demo inputs and both passed validation, ask about the desired results when needed.

> Both examples passed the input checks. I recommend starting with polyethylene (PE_DEMO) to test model building, packing and GPU execution. I can stop after 100 ps at 400 K and report the final structure and logs. If you want the four-temperature properties now, I can run both examples one at a time, with 33 ns of MD for each system that passes screening. Which outcome would you prefer?

## 1. Check the environment and resources

Set `S` to the absolute path of the directory containing this SKILL.md. Run commands in a separate working directory. Use `$chemfast-setup` to validate the node list and load the environment file it just generated on each host, or follow the [manual checks](references/environment.md). Check Linux, the complete ChemFAST parameter library, PyGAMD, CUDA-enabled GROMACS, Python dependencies and free disk space.

For setup alone, stop before launching MD. Use only assigned GPUs and CPUs. The example assumes GPU 0, eight CPU threads and a shared ChemFAST/PyGAMD environment. If PyGAMD uses a different interpreter, add `--pygamd-python /absolute/path/to/python` to the single-system command.

## 2. Validate the input

Follow the [example CSV](assets/examples.csv). Supply a unique `mol_id` and an ordered `smiles` string for each row. Optional fields are `primary_family` and `repeat_atoms`. Each repeat unit must be connected and have exactly two terminal `*` sites attached by single bonds. Au and Ag are reserved as internal markers.

The builder uses the input order to create chains of ten units, with a head, eight interior units and a tail. It adjusts the chain count to target about 20,000 atoms per system. Branching, crosslinks, mixed monomers and other attachment bond orders require different rules. See [model construction and quality checks](references/protocol.md).

Run the following check in a Python environment with RDKit. It reports chain and atom counts without a node configuration or simulation. Replace the example path with the user's CSV when available.

```bash
python "$S/scripts/nodes.py" validate --tasks "$S/assets/examples.csv"
```

## 3. Run one system

This example runs the standard workflow. For model building alone, append `--profile model` to stop after step 1. This still uses the GPU for building, packing and minimization. For a requested stability test, append `--profile screen` to stop after step 2. Use a fresh output directory for each build.

```bash
python "$S/scripts/run_system.py" --mol-id PE_DEMO --smiles '*CC*' \
  --out-dir runs/PE_DEMO --gpu 0 --threads 8
```

1. Generate ordered coarse-grained chains and relax them with PyGAMD. Reconstruct the all-atom model with ChemFAST, pack it to the target density, verify atom order and topology, and minimize the energy.
2. Start a separate 400 K, 100 ps stability check from `evaluation/em/em0.gro`. Verify all 100,000 steps and the final structure. Stop on failure.
3. Restart from the same minimized structure with fresh 400 K velocities. Hold at 400 K for 5 ns, heat linearly to 600 K over 10 ns and hold at 600 K for 10 ns. The final 8 ns include four sampling periods and the ramps between them. Follow the [stage definitions](assets/production/stages.json). The initial stability check is separate from the 33 ns.
4. Verify the 100–1000 ps window of each constant-temperature sample. Run [standard or extended analysis](references/analysis.md) using CUDA.

## 4. Run a batch

Copy the [node template](assets/nodes.example.json) and set each hostname, executable path, disk reserve, peak storage per system, capacity and nonoverlapping GPU/CPU assignments. Use measured peak storage from a pilot when available. Leave at least two eligible logical CPUs unassigned. For a single workstation, specify one node.

The planner writes assignments locally. Transfer the skill and each assignment to its designated host, then run the local commands on that host. The scripts do not open SSH connections.

```bash
python "$S/scripts/nodes.py" plan --nodes nodes.json --tasks polymers.csv --profile standard --out assignments
# On the assigned host, with S set to the installed skill directory
python "$S/scripts/nodes.py" local assignments/node-a --check
python "$S/scripts/nodes.py" local assignments/node-a --run
python "$S/scripts/nodes.py" local assignments/node-a --status
```

The plan records `--profile model`, `screen`, `standard` (default) or `full` for each partition. Select the requested stopping point when planning. Use a fresh assignment directory for a different scope. Older assignments without a profile use standard. Inspect the selected profile before launch. Each GPU handles one system at a time and slots run in parallel. The local command requires an explicit action. `--check` and `--status` never dispatch jobs. Use `--run` only for requested pending jobs, and `--retry` only for requested retries. Retry also processes pending work and skips running and successful records.

The plan estimates aggregate simulation time, including 0.1 ns for each requested screen. This is simulated time. For a wall-time estimate add `--pilot-hours 1.25` only if a representative job at the same scope actually took 1.25 hours on comparable hardware. The estimate assumes full slot availability and equal job times. The storage budget includes the reserve and one peak allowance per retained system. Without a benchmark report wall time as unknown.

If `CUDA_VISIBLE_DEVICES` is inherited, the batch runner requires the assigned GPU UUIDs in that list.

For a read-only progress snapshot across accessible partitions run `python "$S/scripts/nodes.py" status assignments/node-a assignments/node-b`. With separate filesystems query each host directly. The snapshot reads the latest attempts, counts terminal outcomes separately from successes and estimates remaining work from successful timings and configured slots. Running jobs count as a full remaining job. The snapshot cannot prove process liveness or detect an idle queue. Check the host before reporting an active job, recovery or a finish time. Do not promise future notifications without an active monitor.

Within each assignment, inspect `runs/summary.csv` and `runs/<mol_id>/<timestamp>/result.json`. Report counts for model building, screening, production, analysis and pending work separately. Keep the assignment if dispatch pauses for low disk space. For authorized retries after fixing a failure, use `--retry` on the original assignment to create a new attempt and preserve prior records.

## 5. Analyze a completed case

Point the command at the directory containing `result.json`. This works after successful production even if the first analysis failed. A CPU with sufficient memory can run analysis independently.

```bash
python "$S/scripts/analyze_case.py" runs/PE_DEMO --backend cpu --threads 4
```

Check `analysis/standard/complete.json`, `properties.csv` and four NPZ files. Append `--profile full` for `analysis/full/data.pkl` and its completion marker. To obtain both sets of files, run both analyses on the same trajectories.

For missing frames, mapping errors or unsupported parameters, report the system ID, failed stage, log path and cause. Preserve trajectories and thresholds. Evaluate physical equilibration separately from workflow completion.

## 6. Summarize standard properties

For a requested summary, pass one or more assignment directories or explicit `analysis/standard` directories. Use a new output folder.

```bash
python "$S/scripts/report.py" assignments/node-a assignments/node-b --out report
```

The report contains a combined scalar table (`properties.csv`), a six-panel figure (`properties.png`) and coverage (`summary.json`). For assignments the latest attempt is used. Systems lacking a standard completion marker are listed separately. The figure shows scalar distributions and pointwise median curves. The RDF groups all heavy neighbors around carbon centers and omits systems without carbon centers. Report the included count and omissions. Never infer equilibrium from a completion marker.
