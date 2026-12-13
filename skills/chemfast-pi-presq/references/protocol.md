# Polyimide reactions, sampling and interpretation

## Reaction mapping

In the [ODPA and ODA example](../assets/pi_examples.csv), atom mapping preserves both carbonyls and connects the diamine nitrogen to both carbonyl carbons. The second product carries the displaced bridging oxygen. This rule defines connectivity. The polymer model retains only the first product. The example uses 128 molecules of each monomer.

```text
[O:1]=[C:2][O:3][C:4]=[O:5].[NH2:6]>>[O:1]=[C:2][N:6][C:4]=[O:5].[O:3]
```

The [configuration generator](../scripts/prepare_pi_jobs.py) uses RDKit to check match counts and verify the first enumerated product. Inspect `config.json`, `cg/reaction_final.xml`, `cg/reaction_path.txt` and `aa/system.top` for reaction sites, conversion, residual monomers, end groups, chain lengths and cyclization. Two matching sites alone cannot establish selectivity or predict the degree of polymerization. Review a small pilot before scaling up new monomers.

## Starting structures

- [run_pi.sh](../scripts/run_pi.sh) starts from `config.json`. It targets 0.8 g/cm³ during packing and writes GRO coordinates in all-atom topology order. Energy minimization precedes a short initialization at 1000 K. Inspect `logs/` and `pre/eq.log`. Review actual preprocessing warnings even when the count falls within the allowance of ten.
- [run_presq.sh](../scripts/run_presq.sh) accepts prepared all-atom systems. Place `ini.gro`, `topol.top`, every topology include and [model.mdp](../assets/model.mdp) in `Run_Data/` under the case directory. Confirm atom order, box geometry, temperature and pressure coupling and output intervals. Resume only trusted cases because Bash reads the case's `presq_checkpoint.env`.
- The [revision file](../assets/upstream-revision.txt) pins the upstream source. The runner extracts the required driver and modules into the case directory, normalizes line endings and applies the [integration patch](../assets/presq-portable.patch). The upstream checkout remains unchanged. Trial equilibration and sampling have separate trajectories. Keep older 670 K trials, fixed-q runs and legacy T₀ results separate.

## Peak selection and relaxation

Peak selection and relaxation share an [MDAnalysis reader](../scripts/EquilibriumJudge.py). It reads native XTC units of nm for coordinates and box lengths and ps for time. When a previous case uses a different reader, the runner backs up the old script before replacing it.

1. **First trial.** Equilibrate for 1 ns at 800 K and sample for 1 ns. [choose_q.py](../scripts/choose_q.py) reads every frame of the first `trial_sample.xtc`. Give all atoms equal weight, including hydrogen. Process the orthorhombic periodic box frame by frame using a 0.04 nm FFT grid with cloud-in-cell correction. Sample q from 2 to 25 nm⁻¹ in steps of 0.5 nm⁻¹. Average modes within each shell per frame, then weight valid frames equally.
2. **Peak.** Use the unsmoothed curve. Require a strict local maximum higher than both neighbors in 5 < q < 20 nm⁻¹. Choose the candidate with the greatest S(q). Endpoints serve only as neighbors. If a search shell is missing, no peak qualifies or the highest peaks tie, save the curve and stop for review. Record temperature, frame count and q in `peak.json`. Keep this q throughout subsequent trials and resumed windows. Report each system's q when comparing systems.
3. **Relaxation time.** PreSQ computes all-atom self-scattering at the selected target q. The permitted wavevectors depend on box dimensions. Normalize by F(q,0), interpolate linearly on a 0.1 ps grid and record τ at the first value at or below 1/e. If the trial does not cross the threshold or τ exceeds 100 ps, increase the trial temperature following the upstream search rule. Allow at most six trials. In later windows, accept a point only if a crossing is observed, sampling covers at least 2τ and τ ≤ 10ʷ ps.

| Window w | Accepted points | Sampling interval (ps) |
|---|---:|---:|
| 1.5 | 8 | 0.5 |
| 2.5 | 8 | 5 |
| 3 | 8 | 50 |
| 3.5 | 8 | 50 |
| 4 | 4 | 50 |

Start each window with a 10 ns linear temperature ramp, then equilibrate and sample at each temperature. The upstream template named `nvt.mdp` includes pressure coupling. Check the effective settings in `mdout.mdp`. Rejected points go to `Run_Data/rejected/` with up to two rounds of replacements. Intermediate VFT fits guide the choice of temperatures for the next window. Preserve incomplete windows and restart from a complete window backup or a new case directory.

## Final estimate

[fit_tg.py](../scripts/fit_tg.py) reads 36 accepted `tau.txt` observations from five windows. At repeated temperatures, take the median τ before fitting. Require at least five distinct temperatures and at least a tenfold span in relaxation times. Fit the natural logarithms with equal weight using temperatures in K and times in ps.

```text
ln(τ/ps) = a + B/(T − T₀)
Tg = T₀ + B/[ln(10¹⁴) − a]
```

The target relaxation time is 100 s, or 10¹⁴ ps. Report `tg_k` and `tg_c` as extrapolated glass transition temperatures and `t0_k` as the VFT divergence temperature. `log_tau_rmse` measures residuals in log space over the sampled range. `t0_fit_standard_error_k` applies only to T₀. Review the fitted temperature interval, observed relaxation span and extrapolation distance. Report failure for nonfinite covariance, a fit at a bound or an unphysical solution. Read the final result from `results/tg.json`. Intermediate upstream `Tg.txt` files are for window selection.
