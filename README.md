# ChemFAST Skills · v1.0.1

Build polymer models from a list of molecular structures, run molecular dynamics on one or more Linux GPU hosts, and analyze the resulting trajectories. Each skill installs independently. Both simulation workflows read trajectories with MDAnalysis and can share a Python environment.

## Choose a skill

| Skill | What you provide | What you get |
|---|---|---|
| [Environment setup](skills/chemfast-setup/SKILL.md) | A local workstation or existing SSH aliases and assigned resources | Dependency checks, a reusable `nodes.json` and a host-specific environment file |
| [High-throughput polymer MD](skills/chemfast-polymer-md/SKILL.md) | A two-ended PSMILES string or a CSV with `mol_id,smiles` | Linear homopolymer models, stability checks, four-temperature trajectories and property tables |
| [Polyimide PreSQ](skills/chemfast-pi-presq/SKILL.md) | Diamines, dianhydrides and reaction SMARTS, or a prepared all-atom model | Relaxation times, the extrapolated glass transition temperature at τ = 100 s and the VFT divergence temperature T₀ |

### What a polymer run includes

For a quick test, build and pack one polymer, minimize its energy and run 100 ps at 400 K. The standard workflow already includes this check. For each system that passes, it starts a 33 ns simulation from the minimized structure and samples at 600, 800, 900 and 1000 K for 1 ns each.

The standard output includes density, radius of gyration, fractional free volume, the radial distribution function, the static structure factor and the self-intermediate scattering function at q = 8 nm⁻¹. Use the saved trajectories for additional measurements such as mean-square displacement, orientational relaxation and scattering at multiple length scales.

## Installation

Download any of the standalone packages or copy the corresponding directory under `skills/`.

- [ChemFAST environment setup](chemfast-setup-v1.0.1.zip)
- [ChemFAST polymer MD](chemfast-polymer-md-v1.0.1.zip)
- [ChemFAST polyimide PreSQ](chemfast-pi-presq-v1.0.1.zip)

For a project installation, extract the selected folder into `.agents/skills/` under the project root. Check that `SKILL.md` sits directly inside the named folder. For example, the polymer skill should have this layout.

```text
.agents/skills/chemfast-polymer-md/
├── SKILL.md
├── agents/
├── assets/
├── references/
└── scripts/
```

The English and Chinese editions use the same skill names. Install one language per skill in a given project. If you already have a working environment, you can install a simulation skill alone and follow its manual environment guide. Otherwise, use `$chemfast-setup` first. The packages contain workflow scripts and instructions. Each execution host needs the required software, force-field data, CUDA support and any necessary SSH access.

## Example requests

> Use $chemfast-setup to inspect my existing SSH host gpu-a. Check the ChemFAST and PyGAMD environments, CPU allocation and disk budget. Use only GPU 1 and stop before submitting jobs.

> Use $chemfast-polymer-md to validate the examples and plan assignments using nodes.json. Do not start simulations.

> Use $chemfast-polymer-md to test the polyethylene example on my new node. Stop after 100 ps at 400 K and report the structure checks and screening result.

> Use $chemfast-polymer-md to run all systems in polymers.csv and summarize the six standard properties at four temperatures. List any failed systems and their causes.

> Use $chemfast-pi-presq to check my monomers and prepare the polyimide configurations. Explain the reactive sites and how each system's scattering peak will be selected.

## Verification

Run `python tests/check_workflows.py` from the repository root with the test dependencies of both workflows available in one Python environment. The offline tests use simulated command responses for MD stages and synthetic data for trajectory analysis and fitting. Validate GPU execution on the intended Linux host separately.

Keep node settings and environment files in a private working directory. Distinguish a successful build, a completed simulation, usable data and physical equilibration when reporting results. Review upstream licenses before redistributing third-party resources.
