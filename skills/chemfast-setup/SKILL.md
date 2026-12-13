---
name: chemfast-setup
description: Inspect and configure a local Linux host or designated SSH nodes for ChemFAST, PyGAMD and GROMACS. Use for dependency checks, GPU and CPU assignments, disk budgets and reusable node configurations for linear polymer MD or polyimide PreSQ.
metadata:
  version: "1.0.0"
---

# ChemFAST environment setup

This skill works independently. Limit setup to the local machine or direct SSH hosts named by the user. Set `S` to the absolute path of the directory containing this SKILL.md. Setup does not launch simulations.

1. Select `polymer` for linear polymers supplied as PSMILES, `pi` for polyimide PreSQ or `both` when one environment supports both workflows. Keep separate configurations in separate working directories for distinct environments.
2. Follow the [setup guide](references/setup.md) to inventory existing software and resources. Confirm the user's working filesystem, assigned CPUs and GPUs, storage per system and disk reserve. For an inventory request, report the findings and stop.
3. Run the [dependency checks](references/environment.md). PI requires the [pinned revision](assets/upstream-revision.txt) of Auto_PreSQ_Tg_calculation. Explain any missing packages, force-field resources, access or compatibility issues. Install software only when requested and follow the site's procedures.
4. Create `nodes.json` in the private working directory using the [node template](assets/nodes.example.json). Give each node a unique key and use absolute paths on that host. Keep passwords, private keys and tokens out of the file. Preserve existing settings except for requested changes.
5. Validate each node from its actual working directory. The example checks both workflows. Adjust the workflow, node name and output filename to match the user's resources.

```bash
python3 "$S/scripts/site_check.py" --nodes nodes.json --node node-a --workflow both --write-env node-a.env
```

Source only the trusted environment file just generated on that host. Report the software paths, check results, available resources, outstanding checks and paths to the configuration and environment files. If the user requested modeling, pass the validated configuration to `$chemfast-polymer-md` or `$chemfast-pi-presq`. Otherwise stop here.
