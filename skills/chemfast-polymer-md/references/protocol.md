# Molecular protocol

## Prescribed connectivity

Use the first and second wildcard tokens in the input string as incoming and outgoing termini. The runner replaces them with `[Au]/[Ag]` for the interior bead, `[H]/[Ag]` for the head, and `[Au]/[H]` for the tail. All three directed joins use the same reaction template.

```text
[*:1][Ag:2].[*:3][Au:4]>>[*:1][*:3].[Ag:2][Au:4]
```

The fixed chain contains one head, eight interior beads, and one tail. The generator uses explicit-H atom counts after removing the Au and Ag marker atoms to choose the nearest chain count to 20,000 atoms. It writes nine directed reaction events per chain, in chain order. The PyGAMD relaxation preserves the ordered connectivity and replaces `cg/reaction_final.xml` with the relaxed configuration. Inspect PSMILES stereochemistry and attachment chemistry when selecting a new family. Preserve the input spelling on replay since changing the SMILES traversal can change which end is designated first.

## Model preparation

| Stage | Implementation and acceptance |
| --- | --- |
| CG generation | `generate_predefined_cg.py` and `prepare_cg.py`. Verify particle order, particle count, and all intended links. The CG parameter routine receives seed 2026. The molgen call exposes no seed here. |
| CG relaxation | `run_pygamd_pre_equilibration.py`. Six soft-start NVE stages of 10,000 steps each, followed by approximately 100,000 CG NPT steps. Time steps are 0.0001 and 0.001 in the respective reduced units. |
| Atomistic reconstruction | `chemfast reconstruct_aa`. Require atomistic SDF, a finite GRO with the expected explicit atom count, resolvable topology includes, and finite ITP charge rows. |
| Density packing | `chemfast density_optimization` reads `aa/atomistic.sdf`. Use 0.8 g/cm³ for up to 100 repeat atoms or 0.6 g/cm³ above 100. Keep each profile in its own directory. Use the historical repeat atom count from the manifest when available. |
| Conversion | `sdf2gro.py` matches the original AA SDF to the GRO paired with the topology. It checks record atom and bond signatures and a unique coordinate mapping before assigning the packed coordinates. It rejects an ambiguous mapping. The packed box and coordinates must be finite and the density must be within 1% of the target. |
| EM and EQ | Use the exact MDPs in [assets](../assets/mdp). Run `grompp` with a warning budget of 10 by default and retain the warning text. EM uses steepest descent with `emtol=1000` kJ mol⁻¹ nm⁻¹. EQ uses a 1 fs time step, 100,000 steps, 400 K, 1 bar, v-rescale thermostat, c-rescale barostat, and 1.2 nm real-space cutoffs. The historical screen records finite EM maximum force without a separate hard force threshold. Check the EQ end step and final GRO. |

The typical packing sequence is **P0 → P1 → P2 → P3 → G50 → P4**. For repeats above 100 atoms, start with the G50 settings as P0 and omit the duplicate G50 attempt later. P1 and P2 adjust the Morse step count, time step, damping, and compression ramp. P3 and P4 use the bundled force-capped LJ transitions, which replace the short-distance portion of the shifted LJ energy with a tangent continuation before a handoff to ordinary LJ. The numeric parameters are in [run_system.py](../scripts/run_system.py) and the two packing helper scripts.
