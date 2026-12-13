"""Run the eight verified 400 K heating stages, excluding the independent screen."""
import json
import re
from pathlib import Path

from quality import check_gro

PROTOCOL = Path(__file__).resolve().parents[1] / "assets" / "production"


def produce(args, record, run):
    if record["evaluation"] != "success" or record["eq_final_step"] != 100_000:
        raise ValueError("A completed 400 K screen is required")
    root = args.out_dir
    gro = root / "evaluation/em/em0.gro"
    top = root / "aa/system.top"
    previous = None
    for stage in json.loads((PROTOCOL / "stages.json").read_text()):
        name = stage["name"]
        folder = root / name
        folder.mkdir()
        prep = [args.gmx, "grompp", "-f", PROTOCOL / (name + ".mdp"), "-c", gro, "-p", top,
                "-o", "run.tpr", "-po", "mdout.mdp", "-maxwarn", str(args.maxwarn)]
        md = [args.gmx, "mdrun", "-s", "run.tpr", "-deffnm", "md", "-cpo", "state.cpt",
              "-cpt", "5", "-ntmpi", "1", "-ntomp", str(args.threads), "-pin", "off",
              "-gpu_id", "0", "-nb", "gpu", "-pme", "gpu", "-pmefft", "gpu", "-bonded", "gpu"]
        if previous is not None:
            prep.extend(["-t", previous])
            md.extend(["-cpi", previous, "-noappend"])
        run(name + "_grompp", prep, folder)
        run(name + "_mdrun", md, folder)
        previous = folder / "state.cpt"
        label = name + "_checkpoint"
        run(label, [args.gmx, "dump", "-cp", previous], folder)
        dump = (root / "logs" / (label + ".log")).read_text(errors="replace")
        step = re.search(r"(?m)^\s*step\s*=\s*(\d+)", dump)
        if not step or int(step[1]) != stage["end"]:
            raise RuntimeError(f"Incomplete checkpoint for {name}")
        for suffix in ("edr", "xtc", "log", "gro"):
            files = list(folder.glob("md*." + suffix))
            if len(files) != 1 or not files[0].stat().st_size:
                raise RuntimeError(f"{name}: expected one nonempty md*.{suffix}")
            if suffix == "gro":
                gro = files[0]
        check_gro(gro, record["natoms"])
        record["production_step"] = stage["end"]
    record["production"] = "success"
