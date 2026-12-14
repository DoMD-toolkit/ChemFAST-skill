"""Create an offline model preview from an existing ChemFAST run. No MD is launched."""
import argparse
from collections import Counter
import hashlib
from html import escape
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import MDAnalysis as mda
import numpy as np

from inspect_psmiles import inspect
from quality import check_gro, completed_eq


def structures(tpr, gro, info, out):
    check_gro(gro, info["expected_atoms"])
    u = mda.Universe(str(tpr), str(gro))
    fragments = u.atoms.fragments
    if len(fragments) != info["chains"] or any(len(f) != info["chain"]["atoms"] for f in fragments):
        raise ValueError("Bonded fragments differ from the expected chain counts or sizes")
    if not np.allclose(u.dimensions[3:], 90):
        raise ValueError("Model preview requires an orthorhombic cell")
    if any(Counter(f.names) != info["chain"]["elements"] for f in fragments):
        raise ValueError("TPR atom names do not match the predicted elemental composition")
    u.add_TopologyAttr("elements", u.atoms.names)
    chain = fragments[0]
    chain.chainIDs = "A"
    chain.unwrap(compound="fragments", reference=None)
    chain.write(str(out / "chain.pdb"), bonds="all")
    heavy = chain[chain.names != "H"]
    pos = heavy.positions - heavy.center_of_geometry()
    # Project along the shortest principal axis. Keep the original coordinates in the PDB.
    xy = pos @ np.linalg.svd(pos, full_matrices=False)[2][:2].T
    bonds = heavy.get_connections("bonds", outside=False).indices
    pairs = np.searchsorted(heavy.indices, bonds)
    colors = {"C": "#334963", "O": "#d64443", "N": "#2567cb", "S": "#d79a17",
              "F": "#209875", "Cl": "#279950", "P": "#e57725"}
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.add_collection(LineCollection(xy[pairs], colors="#91a1b4", linewidths=1.6))
    ax.scatter(*xy.T, c=[colors.get(n, "#9454a2") for n in heavy.names], s=29,
               edgecolors="white", linewidths=.35, zorder=2)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "chain.png", dpi=180)
    plt.close(fig)

    # Orthographic view of one periodic cell. Color by chain, with depth ordering.
    cell = u.dimensions[:3]
    xyz = (u.atoms.positions % cell) - cell / 2
    basis = np.array([[3, -2, 0], [4, 6, 13], [-2, -3, 2]], dtype=float)
    basis /= np.linalg.norm(basis, axis=1)[:, None]
    points = xyz @ basis.T
    order = np.argsort(points[:, 2])
    corners = ((np.indices((2, 2, 2)).reshape(3, -1).T - .5) * cell) @ basis.T
    fig, ax = plt.subplots(figsize=(6, 5))
    edges = [[corners[i, :2], corners[i ^ bit, :2]] for i in range(8)
             for bit in (1, 2, 4) if not i & bit]
    ax.add_collection(LineCollection(edges, colors="#364a66", linewidths=1.1, zorder=2,
                                     alpha=.75))
    palette = np.array(["#347cb2", "#dd8556", "#2b948b", "#9365ac", "#d6a331", "#c74958"])
    ax.scatter(*points[order, :2].T, c=palette[u.atoms.fragindices[order] % len(palette)],
               s=4, alpha=.78, linewidths=0)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "cell.png", dpi=180)
    plt.close(fig)
    return dict(chains=len(fragments), atoms=len(u.atoms), box_nm=(cell.astype(float) / 10).round(5).tolist(),
                density_g_cm3=round(1.66053906660 * u.atoms.masses.sum() / u.dimensions[:3].astype(float).prod(), 6),
                topology_charge_e=round(float(u.atoms.charges.sum()), 8), source=gro.name)


def screen_traces(edr, gmx, out):
    with TemporaryDirectory() as tmp:
        xvg = Path(tmp) / "energy.xvg"
        subprocess.run([gmx, "energy", "-f", str(edr), "-o", str(xvg)], check=True,
                       input="Potential\nTemperature\nPressure\nDensity\n0\n", text=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        raw = xvg.read_text()
    series = {key: int(index) + 1 for index, key in re.findall(r'@\s+s(\d+)\s+legend\s+"([^"]+)"', raw)}
    values = np.loadtxt(raw.splitlines(), comments=("#", "@"))
    traces = values[:, [0, series["Potential"], series["Temperature"], series["Pressure"], series["Density"]]]
    traces[:, 4] /= 1000
    if not np.isfinite(traces).all() or np.any(np.diff(traces[:, 0]) <= 0):
        raise ValueError("Invalid energy samples")
    np.savetxt(out / "energy.csv", traces, delimiter=",", fmt="%.9g", comments="",
               header="time_ps,potential_kJ_mol,temperature_K,pressure_bar,density_g_cm3")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), layout="constrained")
    labels = ["Potential energy (kJ/mol)", "Temperature (K)", "Pressure (bar)", "Density (g/cm³)"]
    colors = ["#265694", "#128078", "#b45643", "#9c6819"]
    for ax, column, name, color in zip(axes.flat, traces.T[1:], labels, colors):
        ax.plot(traces[:, 0], column, color=color, linewidth=1.9)
        ax.set_title(name, loc="left", weight="bold", color="#17334e", pad=9)
        ax.set_xlabel("Time (ps)")
        ax.spines[["right", "top"]].set_visible(False)
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.grid(axis="y", color="#dce5ef", linewidth=.65)
        ax.margins(x=.01, y=.09)
    fig.savefig(out / "energy.png", dpi=200)
    plt.close(fig)


def page(record, data, frame, traces):
    repeat, chain = data["repeat"], data["chain"]
    motifs = " · ".join(f"{name} × {n}" for name, n in data["chain_motifs"].items()) or "No listed motifs matched"
    path = "–".join(data["shortest_path_elements"])
    source = "400 K screen endpoint" if frame["source"] == "eq1.gro" else "Energy-minimized model"
    box = " × ".join(f"{v:.3f}" for v in frame["box_nm"])
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{escape(record['mol_id'])} | ChemFAST</title>
<style>body{{max-width:1080px;margin:3% auto;padding:0 4%;font:16px/1.55 system-ui;color:#17334e}}
small,a{{color:#116c7a}}h1,h2,p{{margin:.4em 0}}section{{display:grid;grid-template-columns:1fr 1fr;gap:4%}}
img{{width:100%;display:block}}figure{{margin:0}}figcaption{{font-weight:600}}code{{overflow-wrap:anywhere}}
h2{{border-top:1px solid #c8d8e5;padding-top:.55em}}@media(max-width:650px){{section{{display:block}}}}</style>
<small>CHEMFAST &nbsp; / &nbsp; MODEL REPORT</small><h1>{escape(record['mol_id'])}</h1>
<code>{escape(data['psmiles'])}</code>
<h2>Input structure</h2>
<p><strong>Default end caps</strong> · Hydrogen replaces the two outermost * sites of the chain. Internal sites form bonds between repeat units.</p>
<section><figure><figcaption>Repeat unit · shortest path in blue</figcaption><img src="repeat.png" alt="Repeat unit"></figure>
<figure><figcaption>H-capped trimer · connectivity</figcaption><img src="trimer.png" alt="Trimer"></figure></section>
<p>One shortest attachment path · {path}. Rings may allow other paths.</p>
<p>Repeat without stars · {repeat['formula']} · {repeat['atoms']} atoms · {repeat['molar_mass_g_mol']:.3f} g/mol<br>
H-capped decamer · {chain['formula']} · {chain['atoms']} atoms · {chain['molar_mass_g_mol']:.3f} g/mol · formal charge {chain['formal_charge_e']} e</p>
<p>Selected decamer motifs · {motifs}</p>
<h2>{source}</h2>
<p>Packing target {record['target_density_g_cm3']:.2f} g/cm³ · EM maximum force {record['em_fmax_kj_mol_nm']:.1f} kJ/(mol·nm)</p>
<p>{frame['chains']} chains · {frame['atoms']:,} atoms · {box} nm · {frame['density_g_cm3']:.4f} g/cm³ · TPR charge {frame['topology_charge_e']:+.6g} e</p>
<section><figure><figcaption>Chain 1 · unwrapped heavy atoms</figcaption><img src="chain.png" alt="First chain"></figure>
<figure><figcaption>Periodic cell · colors repeat across chains</figcaption><img src="cell.png" alt="Cell"></figure></section>
{traces}
<p><a href="chemistry.json">Chemical data</a> · <a href="frame.json">Frame data</a> · <a href="chain.pdb">First chain PDB</a></p></html>"""


def build(root, out, gmx):
    record = json.loads((root / "result.json").read_text(encoding="utf-8"))
    if record["em"] != "success":
        raise ValueError("No successful energy minimization recorded")
    screened = record.get("evaluation") == "success"
    em = root / "evaluation/em/em0.gro"
    eq = root / "evaluation/eq_try"
    gro, tpr = em, em.with_suffix(".tpr")
    files = [em, root / "aa/system.top", *sorted((root / "aa").glob("*.itp"))]
    if screened:
        completed_eq(eq / "eq1.log", 100000)
        gro, tpr = eq / "eq1.gro", eq / "eq1_try.tpr"
        files.append(gro)
    data = inspect(record["smiles"], out)
    frame = structures(tpr, gro, data, out)
    traces = ""
    if screened:
        traces = "<h2>400 K stability screen · 100 ps</h2><p>This short test does not establish equilibrium.</p>"
        try:
            screen_traces(eq / "eq1.edr", gmx, out)
            traces += '<img src="energy.png" alt="Screen traces"><a href="energy.csv">Screen samples</a>'
        except (OSError, ValueError, KeyError, IndexError, subprocess.CalledProcessError) as exc:
            frame["trace_error"] = str(exc)
            traces += "<p>Energy traces unavailable. Check GROMACS and eq1.edr.</p>"
    frame.update(mol_id=record["mol_id"], em_fmax_kj_mol_nm=record["em_fmax_kj_mol_nm"],
                 target_density_g_cm3=record["target_density_g_cm3"])
    (out / "frame.json").write_text(json.dumps(frame, indent=2, allow_nan=False) + "\n")
    (out / "report.html").write_text(page(record, data, frame, traces), encoding="utf-8")
    bundle = out / "model.zip"
    previews = list(out.iterdir())
    with ZipFile(bundle, "x", ZIP_DEFLATED) as archive:
        for f in previews:
            archive.write(f, f.name)
        for f in files:
            archive.write(f, f.relative_to(root))
    result = {"archive": str(bundle), "sha256": hashlib.sha256(bundle.read_bytes()).hexdigest()}
    if "trace_error" in frame:
        result["trace_error"] = frame["trace_error"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gmx", default="gmx")
    args = parser.parse_args()
    print(json.dumps(build(args.case.resolve(), args.out.resolve(), args.gmx), indent=2))
