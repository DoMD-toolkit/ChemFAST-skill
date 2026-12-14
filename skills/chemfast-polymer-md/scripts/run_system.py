#!/usr/bin/env python3
"""Build and minimize one linear polymer with ChemFAST. Optionally screen at 400 K for 100 ps.
After screening, standard and full both run 33 ns of MD with 1 ns of sampling
at each of 600, 800, 900 and 1000 K. They differ only in trajectory analysis.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from generate_predefined_cg import build_config
from production import produce
from quality import check_density, check_gro, completed_eq, em_force, validate_topology

SCRIPTS = Path(__file__).resolve().parent
MDP = SCRIPTS.parent / "assets" / "mdp"
LARGE = {"temperature": 0.8, "morse-steps": 1000, "dt": 0.00001, "gamma": 50}
P1 = {"temperature": 0.5, "morse-steps": 100000, "morse-alpha": 10, "dt": 0.00002,
      "gamma": 20, "relaxation-steps": 25000, "compression-steps": 250000}
P2 = {"temperature": 0.35, "morse-steps": 250000, "morse-alpha": 12, "dt": 0.000005,
      "gamma": 35, "relaxation-steps": 50000, "compression-steps": 500000}
P3 = {"temperature": 0.5, "morse-steps": 0, "dt": 0.00001,
      "gamma": 20, "relaxation-steps": 50000, "compression-steps": 300000}
P4 = {**P3, "temperature": 0.35, "dt": 0.000003,
      "gamma": 35, "relaxation-steps": 65000, "compression-steps": 450000}
CLI = [sys.executable, "-c", "from chemfast.cli import main; raise SystemExit(main())"]


def density_profiles(repeat_atoms):
    profiles = [("P0", LARGE if repeat_atoms > 100 else {}), ("P1", P1), ("P2", P2), ("P3", P3)]
    if repeat_atoms <= 100:
        profiles.append(("G50", LARGE))
    return profiles + [("P4", P4)]


def run_system(args, record, save):
    from rdkit import Chem

    psmiles = args.smiles.strip()
    config, chains, atoms_per_chain = build_config(psmiles)
    # Compute the uncapped explicit-H repeat count without the two dummy atoms.
    repeat_atoms = sum(atom.GetAtomicNum() != 0 for atom in
                       Chem.AddHs(Chem.MolFromSmiles(psmiles)).GetAtoms())
    if args.repeat_atoms is not None:
        repeat_atoms = args.repeat_atoms
    record.update(chains=chains, atoms_per_chain=atoms_per_chain,
                  repeat_atoms=repeat_atoms, expected_atoms=chains * atoms_per_chain)
    root = args.out_dir
    logs = root / "logs"
    logs.mkdir()
    threads = str(args.threads)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu,
               OMP_NUM_THREADS=threads, MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1")
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

    def run(stage, command, cwd=root, timeout=None):
        path = logs / f"{stage}.log"
        record.update(stage=stage, log=str(path.relative_to(root)))
        save()
        start = time.monotonic()
        try:
            with path.open("w", encoding="utf-8") as handle:
                with subprocess.Popen([str(arg) for arg in command], cwd=cwd, env=env,
                                      stdout=handle, stderr=subprocess.STDOUT,
                                      start_new_session=True) as process:
                    try:
                        code = process.wait(timeout=timeout)
                    except (subprocess.TimeoutExpired, KeyboardInterrupt):
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        raise
                    if code:
                        raise subprocess.CalledProcessError(code, command)
        finally:
            record["seconds"][stage] = round(time.monotonic() - start, 3)
            save()

    run("01_generate_cg", [sys.executable, SCRIPTS / "prepare_cg.py", "--source",
                           SCRIPTS / "generate_predefined_cg.py", "--pygamd", args.pygamd_python,
                           "--smiles", psmiles, "--out-dir", root], root.parent, args.cg_timeout)
    config_path = root / "config.json"
    if json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise ValueError("Generated Poly-DSL differs from the planned configuration")
    run("02_cg_preequilibrium",
        [args.pygamd_python, SCRIPTS / "run_pygamd_pre_equilibration.py", "--gpu=0"], root / "cg")
    run("03_reconstruct_aa", [*CLI, "reconstruct_aa", "--name", root.name], root.parent)
    aa = root / "aa"
    atomistic, raw_gro, top = (aa / name for name in ("atomistic.sdf", "system.gro", "system.top"))
    count = check_gro(raw_gro, record["expected_atoms"])
    validate_topology(top)
    if not atomistic.stat().st_size:
        raise ValueError("Empty atomistic.sdf")
    record.update(natoms=count, modeling="atomistic_reconstructed")

    target = 0.6 if repeat_atoms > 100 else 0.8
    record["target_density_g_cm3"] = target
    for label, options in density_profiles(repeat_atoms):
        attempt = root / "density_attempts" / label
        attempt.mkdir(parents=True)
        sdf, gro = attempt / "optimized.sdf", attempt / "optimized.gro"
        wrapper = {"P3": "md_force_capped_cli.py", "P4": "md_force_capped_slow_cli.py"}.get(label)
        command = [sys.executable, SCRIPTS / wrapper] if wrapper else CLI
        flags = [item for key, value in options.items() for item in (f"--{key}", str(value))]
        try:
            run(f"04_density_{label}", [*command, "density_optimization", "--sdf_in", atomistic,
                "--sdf_out", sdf, "--work-dir", attempt / "pygamd", "--density", str(target),
                "--gpu_id", "0", "--pygamd_bin", args.pygamd_python, *flags], attempt)
            run(f"05_sdf2gro_{label}", [sys.executable, SCRIPTS / "sdf2gro.py", sdf, gro,
                                      "--reference-sdf", atomistic, "--reference-gro", raw_gro], attempt)
            measured = check_density(sdf, gro, count, target)
        except (OSError, ValueError, StopIteration, subprocess.SubprocessError) as exc:
            record["density_attempts"].append({"profile": label, "status": "failed",
                                                "log": record["log"], "error": str(exc)})
            save()
            continue
        record["density_attempts"].append({"profile": label, "status": "success"})
        sdf.replace(aa / sdf.name)
        gro.replace(aa / gro.name)
        record.update(modeling="success", density_profile=label, density_g_cm3=measured)
        save()
        break
    else:
        raise RuntimeError("All configured density profiles failed")

    em, eq = root / "evaluation" / "em", root / "evaluation" / "eq_try"
    em.mkdir(parents=True)
    run("em_grompp", [args.gmx, "grompp", "-f", MDP / "em.mdp", "-c", aa / "optimized.gro",
                      "-p", top, "-o", "em0.tpr", "-maxwarn", str(args.maxwarn)], em)
    md = [args.gmx, "mdrun", "-ntmpi", "1", "-ntomp", threads, "-gpu_id", "0"]
    run("em_mdrun", [*md, "-deffnm", "em0", "-c", "em0.gro"], em)
    check_gro(em / "em0.gro", count)
    record.update(em="success", em_fmax_kj_mol_nm=em_force(em / "em0.log"))
    if args.profile == "model":
        record["model_endpoint"] = "evaluation/em/em0.gro"
        save()
        return
    eq.mkdir()
    run("eq_grompp", [args.gmx, "grompp", "-f", MDP / "eq_try.mdp", "-c", em / "em0.gro",
                      "-p", top, "-o", "eq1_try.tpr", "-maxwarn", str(args.maxwarn)], eq)
    run("eq_mdrun", [*md, "-s", "eq1_try.tpr", "-deffnm", "eq1", "-c", "eq1.gro",
                    "-nb", "gpu", "-pme", "gpu", "-pmefft", "gpu", "-bonded", "gpu"], eq)
    check_gro(eq / "eq1.gro", count)
    final_step = completed_eq(eq / "eq1.log", 100_000)
    record.update(evaluation="success", eq_final_step=final_step,
                  screen_temperature_K=400, screen_endpoint="evaluation/eq_try/eq1.gro",
                  start_structure="evaluation/em/em0.gro")
    save()
    if args.profile == "screen":
        return
    record["production"] = "running"
    produce(args, record, run)
    record["analysis"] = "running"
    run("analysis", [sys.executable, SCRIPTS / "analyze_case.py", root,
                     "--profile", args.profile, "--threads", threads, "--backend", "cuda"])
    record["analysis"] = "success"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smiles", required=True, help="Repeat-unit PSMILES, e.g. '*CC*'. H caps the two outermost * sites of the chain.")
    parser.add_argument("--mol-id")
    parser.add_argument("--profile", choices=["model", "screen", "standard", "full"], default="standard",
                        help="model stops after energy minimization. screen stops after the stability test. standard (default) reports density, "
                             "Rg, FFV, RDF, S(q) and F(q,t) at q=8 nm^-1 in CSV and NPZ. "
                             "full writes extended analysis to PKL including multi-q scattering, "
                             "mean-square displacements, orientation correlations and coordination numbers.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Fresh output directory")
    parser.add_argument("--gpu", default="0", help="Physical GPU index or NVIDIA GPU UUID")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--pygamd-python", default=sys.executable)
    parser.add_argument("--gmx", default="gmx")
    parser.add_argument("--maxwarn", type=int, default=10)
    parser.add_argument("--cg-timeout", type=int, default=900, help="CG generation limit in seconds")
    parser.add_argument("--repeat-atoms", type=int, help="Explicit repeat atom count from a campaign manifest")
    args = parser.parse_args()
    if (min(args.threads, args.cg_timeout) < 1 or args.maxwarn < 0
            or (args.repeat_atoms is not None and args.repeat_atoms < 1)):
        parser.error("Thread, timeout, and repeat atom counts must be positive and maxwarn nonnegative")
    inherited = os.environ.get("CUDA_VISIBLE_DEVICES")
    if inherited is not None and args.gpu not in {item.strip() for item in inherited.split(",") if item.strip()}:
        parser.error("--gpu must match an entry in the inherited CUDA_VISIBLE_DEVICES")
    if args.mol_id and Path(args.mol_id).name != args.mol_id:
        parser.error("Use a simple molecule ID, without path separators")
    print("Default end caps: H replaces the two outermost * sites of each chain. "
          "Internal sites form inter-unit bonds.", flush=True)
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    result = args.out_dir / "result.json"
    record = {"status": "running", "stage": "input_validation", "modeling": "not_run",
              "profile": args.profile, "mol_id": args.mol_id or args.out_dir.name,
              "production": "not_run", "analysis": "not_run",
              "em": "not_run", "evaluation": "not_run", "smiles": args.smiles,
              "gpu": args.gpu, "threads": args.threads, "maxwarn": args.maxwarn,
              "seconds": {}, "density_attempts": []}

    def save():
        if record["status"] in ("failed", "interrupted"):
            for key in ("production", "analysis"):
                if record[key] == "running":
                    record[key] = record["status"]
        tmp = result.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(result)

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    save()
    try:
        run_system(args, record, save)
    except KeyboardInterrupt:
        record.update(status="interrupted", error="Run interrupted")
        save()
        return 130
    except Exception as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        save()
        print(record["error"], file=sys.stderr)
        return 1
    last_stage = record["stage"]
    record["stage"] = "model_report"
    save()
    try:
        from model_report import build
        record["model_report"] = build(args.out_dir, args.out_dir / "preview", args.gmx)
    except Exception as exc:
        # Reporting must never trigger an MD retry.
        record["model_report"] = {"error": f"{type(exc).__name__}: {exc}"}
    record.update(status="success", stage=last_stage)
    save()
    print(json.dumps(record["model_report"]))
    print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
