# Environment and provenance

Use Linux with an NVIDIA GPU and a working CUDA stack. Install [ChemFAST](https://github.com/DoMD-toolkit/ChemFAST#installation), with its complete OPLS database and packaged force-field and model resources. The upstream README recommends the complete v1.0.0 distribution. Install [PyGAMD](https://pygamd-v1.readthedocs.io/) with the `poetry` CUDA and molgen modules and [GROMACS](https://manual.gromacs.org/) with CUDA and thread-MPI. Run ChemFAST and PyGAMD from the same verified environment or pass their respective absolute Python executables. Confirm driver support for the GPU before running.

```bash
python -c 'import sys, chemfast, rdkit; print(sys.version); print(chemfast.__file__, rdkit.__version__)'
chemfast reconstruct_aa --help
chemfast density_optimization --help
python -c 'from poetry import molgen, cu_gala, numerical'
gmx --version
```

Use the designated PyGAMD interpreter on the fourth command if the environments differ. Pin package versions and retain the output of this probe with each new run. A successful import does not test GPU execution, the availability of full force-field data, or chemistry-dependent branches.

## Skill-specific preflight

Use Python 3.11 or 3.12 with versions compatible with your installed ChemFAST and CUDA stack. Probe the same execution environment and account that will run the job.

```bash
python -c 'import MDAnalysis, scipy, numpy, numba, matplotlib, tqdm'
chemfast prepare_cg --help
for tool in git tar patch sed flock awk bash cmp cp; do command -v "$tool" || exit 1; done
```

Use the same environment for the chemfast executable and the Python called by the PreSQ driver. The separately installed PyGAMD interpreter must be able to import its molgen and CUDA runtime. The PreSQ checkout is pinned in assets/upstream-revision.txt. No other skill is required.
