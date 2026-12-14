# Configure a workstation or direct SSH nodes

An agent with terminal access can perform the checks below. A chat client without terminal access can explain the steps but cannot inspect the machine.

> Check the ChemFAST environment on this workstation. Stop after reporting what is available.

## 1. Inspect the target environment

Set `S` to the absolute path of this skill. Start on the current machine in the intended working directory. Run `python3 "$S/scripts/site_check.py"` with the active interpreter. The report describes the terminal's actual environment, which may be a container or a remote shell already. A local Linux workstation can also run the simulations directly.

On macOS, surface the PyGAMD warning even if Python package metadata is present. The [CUDA modules used here](https://pygamd-v1.readthedocs.io/en/latest/cuda/cu-system-import.html) currently have no native macOS build. Local inspection does not require CUDA.

Only for a requested remote check, run `python3 "$S/scripts/site_check.py" --ssh gpu-a` with the supplied alias. This requires Python 3 on the remote host and reports disk usage in its login directory. Keep passwords and private keys out of chat.

The default inventory prints JSON and submits no job. Add `--report environment_report.json` to save a new local copy on request. `package_versions` uses installed distribution metadata in the inspected Python interpreter. A null entry means that metadata was not found there. Editable source trees and tools in other environments may still be available. Report paths, GPU inventory and disk space as observations. Leave workflow readiness unverified until the dependency checks pass.

For a requested configuration check, place the skill on the target host or a shared drive. Switch to the actual working directory on the target filesystem and run:

```bash
python3 "$S/scripts/site_check.py"
command -v conda >/dev/null && conda env list
```

Locate executables using PATH, active environments, supplied installation paths and Conda's environment list. Run the [import checks](environment.md) with each candidate interpreter. Record any required module or Conda activation commands and repeat them in the execution shell. Confirm which nodes, GPUs, CPUs and storage the user may use. Free memory and disk space alone do not establish that allocation.

Report failed commands and missing dependencies. For inspection alone, stop here. If installation was requested, use the available full ChemFAST distribution, compatible PyGAMD release and site toolchain. Prefer an isolated environment where an existing setup works. Identify any missing force-field files or GPU access that prevents verification.

## 2. Save and validate the configuration

Create `nodes.json` in the project's private working directory using the [example](../assets/nodes.example.json). Both science skills can share it. Use confirmed values and keep credentials out of the file and repository.

| Field | How to set it |
|---|---|
| Key under `nodes` | Use a recognizable alias, such as the existing SSH alias or `local`. |
| `hostname` | Use the actual hostname returned by the compute host. It may differ from the alias. |
| `chemfast_python` | Absolute path to a Python interpreter that imports ChemFAST. PI requires `python` and `chemfast` in the same executable directory. |
| `pygamd_python` | Absolute path to Python with `poetry.molgen`, `cu_gala` and `numerical`. This can be the ChemFAST interpreter. |
| `gmx` | Absolute path to GROMACS with CUDA and thread-MPI. |
| `presq_home` | Absolute path to the pinned Git checkout for PI. Optional for linear polymer MD. |
| `slots` | Each slot uses one assigned GPU and a set of logical CPU IDs that does not overlap other slots. |
| `reserve_bytes`, `bytes_per_system`, `capacity` | Disk reserve, peak bytes per active system and maximum systems assigned to this host. Use a pilot to refine the storage estimate. |

Run the check on the intended host with its matching key. For a local workstation, the example key `node-a` can refer to this machine with its actual hostname. No SSH alias is required. Select `polymer`, `pi` or `both`.

```bash
python3 "$S/scripts/site_check.py" --nodes nodes.json --node node-a --workflow both --write-env node-a.env
```

The command checks the host, resources, executable paths, Python imports, GROMACS build and workflow dependencies. For validation alone, omit `--write-env`. To save a new environment file, choose an unused filename. The file sets PATH and PYGAMD_PYTHON, plus PRESQ_HOME for PI.

After a successful check, load only the trusted file generated on that host. Verify the selected commands against the recorded paths.

```bash
source ./node-a.env
command -v python chemfast gmx
```

For single-system PSMILES runs, pass `--pygamd-python "$PYGAMD_PYTHON"` and the configured path with `--gmx`. For a batch, follow the polymer skill's node instructions. For setup alone, report verified and missing items, remaining pilot checks and file locations.

## 3. Use assigned resources

- **Local workstation.** Load dependencies and run from the working directory in the same shell. With one visible GPU, PI takes visible index 0. The single-system polymer runner takes the matching value from the inherited device list. Its batch runner requires UUIDs if a GPU mask is inherited.
- **Direct SSH.** Connect through the supplied aliases. Check each working directory and assign each system ID to only one host. Give each partition its own input list and output directory. Verify transferred files by checksum when there is no shared filesystem. The `--ssh` option performs inventory only. Transfer files and launch jobs separately within the user's requested scope.

Repeat the checks after changes to hosts, software versions, device allocations or working paths. Report successful imports, completed jobs and physical validity separately.
