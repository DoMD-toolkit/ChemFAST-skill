"""Summarize standard polymer results without loading trajectories or pickle files."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from nodes import read_tasks

TEMPS = [600, 800, 900, 1000]
COLORS = ["#245DA1", "#168581", "#AE7622", "#BA4940"]
SCALARS = ["density_g_cm3", "Rg_nm", "FFV_percent"]


def cases(sources):
    for path in sources:
        if (path / "tasks.csv").is_file():
            for item in read_tasks(path / "tasks.csv"):
                name = item["mol_id"]
                attempts = sorted((path / "runs" / name).glob("*/result.json"))
                yield name, attempts[-1].parent / "analysis/standard" if attempts else None
        else:
            yield None, path


def report(sources, out):
    rows, missing, seen = [], [], set()
    curves = {t: [[], [], []] for t in TEMPS}
    axes = {}
    for requested, folder in cases(sources):
        if folder is None or not (folder / "complete.json").is_file():
            if requested is None:
                raise ValueError(f"Expected a node assignment or completed standard directory: {folder}")
            if requested in seen or requested in missing:
                raise ValueError(f"Duplicate system: {requested}")
            missing.append(requested)
            continue
        marker = json.loads((folder / "complete.json").read_text(encoding="utf-8"))
        name = marker["mol_id"]
        if (name in seen or name in missing or (requested and name != requested)
                or marker["profile"] != "standard" or marker["temperature_K"] != TEMPS):
            raise ValueError(f"Duplicate, mismatched or incomplete result: {folder}")
        seen.add(name)
        for t in TEMPS:
            with np.load(folder / f"{t}K.npz", allow_pickle=False) as d:
                if float(d["fq_q_nm_inv"]) != 8:
                    raise ValueError(f"Unexpected scattering wave number: {folder}")
                rows.append([name, t, *(float(d[key]) for key in SCALARS)])
                edges = d["rdf_edges_nm"]
                carbon = d["rdf"][d["rdf_center_Z"] == 6]
                for i, x in enumerate(((edges[:-1]+edges[1:])/2, d["sq_q_nm_inv"], d["time_ps"])):
                    if not np.array_equal(axes.setdefault(i, x), x):
                        raise ValueError(f"Incompatible curve axes: {folder}")
                if len(carbon):
                    curves[t][0].append(carbon[0])
                curves[t][1].append(d["sq"])
                curves[t][2].append(d["Fq"])
    if not rows:
        raise ValueError("No complete four-temperature standard results")
    out.mkdir(parents=True, exist_ok=False)
    with (out / "properties.csv").open("w", encoding="utf-8", newline="") as f:
        table = csv.writer(f)
        table.writerow(["mol_id", "temperature_K", *SCALARS])
        table.writerows(rows)
    fig, panels = plt.subplots(2, 3, figsize=(12, 6.5), layout="constrained")
    for i, title in enumerate(["Density (g/cm³)", "Radius of gyration (nm)", "Free volume (%)"]):
        ax = panels[0, i]
        values = [[row[i+2] for row in rows if row[1] == t] for t in TEMPS]
        boxes = ax.boxplot(values, patch_artist=True, medianprops={"color":"#162738"})
        for patch, color in zip(boxes["boxes"], COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(.5)
        ax.set_xticks(range(1, 5), TEMPS)
        ax.set(title=title, xlabel="Temperature (K)")
    for i, (title, label) in enumerate([
            (f"Carbon to all heavy atoms (n={len(curves[600][0])})", "r (nm)"),
            ("Static structure factor", "q (nm⁻¹)"), ("Self-scattering at 8 nm⁻¹", "Time (ps)")]):
        ax = panels[1, i]
        for t, color in zip(TEMPS, COLORS):
            if curves[t][i]:
                values = np.ma.masked_invalid(np.stack(curves[t][i]))
                ax.plot(axes[i], np.ma.median(values, axis=0), color=color, label=f"{t} K")
        ax.set(title=title, xlabel=label, ylabel=["g(r)", "S(q)", "F(q,t)"][i])
    panels[1, 2].legend(frameon=False)
    for ax in panels.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{len(seen)} systems   ·   Distributions and median curves")
    fig.savefig(out / "properties.png", dpi=300)
    plt.close(fig)
    summary = dict(systems=len(seen), missing_standard_results=missing, temperatures_K=TEMPS,
                   carbon_centered_systems=len(curves[600][0]), curve_statistic="pointwise median of finite values")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Included {len(seen)} systems. Missing standard results: {len(missing)}. See {out}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sources", nargs="+", type=Path, help="Node assignments or analysis/standard directories")
    cli.add_argument("--out", type=Path, required=True, help="New report directory")
    args = cli.parse_args()
    report(args.sources, args.out)
