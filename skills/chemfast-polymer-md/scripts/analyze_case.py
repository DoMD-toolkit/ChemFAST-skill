"""Analyze finished 33 ns holds without re-running modeling or MD."""
import argparse
import json
import os
from pathlib import Path

from analyze_m28 import run_case


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case", type=Path, help="Completed ChemFAST run directory containing result.json")
    cli.add_argument("--profile", choices=["standard", "full"], default="standard",
                     help="standard (default) writes density, Rg, FFV, RDF, S(q) and F(q,t) at "
                          "q=8 nm^-1 to CSV and NPZ. full writes extended results including "
                          "multi-q scattering, MSD, orientation ACF and coordination numbers to PKL.")
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    args = cli.parse_args()
    root = args.case.resolve()
    record = json.loads((root / "result.json").read_text(encoding="utf-8"))
    if record["production"] != "success" or record["production_step"] != 33_000_000:
        cli.error("Incomplete production")
    if args.threads < 1:
        cli.error("Positive thread count required")
    args.output = root / "analysis" / args.profile
    args.scratch = args.output
    args.families = {}
    args.map_only = False
    os.environ["M27_NUM_THREADS"] = str(args.threads)
    from PyKernel_261123_m2_7 import dynamics_config as cfg
    cfg.FFT_WORKERS = args.threads
    cfg.USE_CUDA = args.backend == "cuda"
    if cfg.USE_CUDA:
        import torch
        from numba import cuda
        if not torch.cuda.is_available() or not cuda.is_available():
            cli.error("CUDA required by both Torch and Numba")
    run_case(args, root, record["smiles"].strip(), local=record)


if __name__ == "__main__":
    main()
