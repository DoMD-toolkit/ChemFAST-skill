# Four-temperature property analysis

## Timeline and trajectory checks

The 400 K stability screen uses `gen_vel=no`. Check the structure, step count and termination log. The 33 ns simulation starts from the dense, energy-minimized structure with new 400 K velocities. GROMACS checkpoints carry the state between stages. All stages use a 1 fs time step. Retain the effective MDP, final GRO, XTC, EDR, logs and `state.cpt` for each production stage.

| Elapsed simulation time (ns) | Stage |
|---|---|
| 0–5 | Hold at 400 K |
| 5–15 | Heat linearly to 600 K |
| 15–25 | Hold at 600 K |
| 25–26, 26–28 | Sample at 600 K, then heat to 800 K |
| 28–29, 29–30 | Sample at 800 K, then heat to 900 K |
| 30–31, 31–32 | Sample at 900 K, then heat to 1000 K |
| 32–33 | Sample at 1000 K |

Check each stage's `mdout.mdp`, single XTC and frame step numbers. Use 100–1000 ps of each 1 ns sampling period, including both endpoints. At 0.1 ps spacing this gives 9,001 frames per temperature. Require an orthorhombic box with all edges at least 4 nm. Check the topology across all four TPR files and the atom order in the minimized structure. Prefer the all-atom SDF for mapping the ten-unit chains. If mapping falls back to the topology and PSMILES, inspect the reason in the log. Report missing frames rather than interpolating them.

## Standard analysis

The [standard analysis script](../scripts/standard.py) processes each system and temperature separately. It samples structure every 1 ps, free volume every 5 ps and dynamics every 0.1 ps.

| Observable | Definition and fields |
|---|---|
| Density | Divide total mass by the instantaneous box volume and average over frames. `density_g_cm3` is in g/cm³. |
| Radius of gyration (Rg) | Reconstruct whole chains across periodic boundaries. Compute mass-weighted Rg per chain, then average equally over chains and frames. `Rg_nm` is in nm. |
| Fractional free volume (FFV) | Use all-atom Bondi radii, a 0.165 nm probe and 65,536 Sobol points per frame. `FFV_percent` is in percent. Supported elements are H, C, N, O, F, Si, P, S, Cl, Br and I. Stop on missing radii. |
| Radial distribution function (RDF) | Group heavy-atom centers by element and count all heavy-atom neighbors, excluding atoms within three covalent bonds. Use 0.01 nm bins from 0 to 2 nm. `rdf_center_Z` identifies each center element, `rdf_edges_nm` gives bin edges and `rdf` holds the curves. Specific pairs such as C–C or O–O cannot be recovered from this grouping. |
| Static structure factor S(q) | Weight heavy atoms equally on a 0.04 nm grid. `sq_q_nm_inv` runs from 2 to 25 nm⁻¹ in 0.5 nm⁻¹ steps. `sq` gives the mean curve and `sq_frames` counts valid frames per shell. A shell without modes has zero frames and a missing S(q). |
| Self-intermediate scattering function F(q,t) | Use the trimer mapping for heavy atoms and weight each node by its atom count. `fq_q_nm_inv` is 8. `time_ps` spans 0–500 ps in 1 ps increments. `Fq` is the normalized curve. |

`analysis/standard/properties.csv` reports the system ID, temperature, density, Rg and FFV. Each temperature file, such as `600K.npz`, also contains the three curves and their axes. Read with `numpy.load(path, allow_pickle=False)`. Verify `complete.json` and all four temperatures. Inspect configurations and trajectories separately for unusually low densities or possible phase separation.

## Extended analysis

Use the same sampling windows to address additional questions.

- **How does motion depend on length scale?** Compare self-intermediate scattering functions at q = 5, 6, 7, 8, 9, 10 and 11 nm⁻¹ and mean-square displacements of heavy atoms and repeat-unit centers of mass.
- **How long do chain segments retain their orientation?** Examine the autocorrelation of vectors between adjacent repeat-unit centers of mass and the orientational relaxation of subchains.
- **How do packing and conformation change?** Examine heavy-atom coordination numbers, dihedral distributions and chain dimensions.

Run `python "$S/scripts/analyze_case.py" CASE --profile full --backend cuda` with the case directory containing `result.json`. Check `analysis/full/data.pkl` and `analysis/full/complete.json`. Run standard analysis separately if CSV and NPZ files are also required. Extended analysis uses more RAM, GPU memory and scratch space. Estimate these needs on a representative system before scaling up. Only load trusted pickle files.
