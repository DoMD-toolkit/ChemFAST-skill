"""Offline contract tests on generated data. No GPU, network or MD job."""
import csv
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

skills = Path(__file__).resolve().parents[1] / "skills"
aa = skills / "chemfast-polymer-md"
pi = skills / "chemfast-pi-presq"
sys.path[:0] = [str(aa / "scripts"), str(pi / "scripts")]

from choose_q import Q, calculate, peak, saved_q
from fit_tg import fit_vft, read_windows
from generate_predefined_cg import build_config
from prepare_pi_jobs import make_config
from production import PROTOCOL, produce


def check_pi(root):
    from MDAnalysis.lib.formats.libmdaxdr import XTCFile
    from EquilibriumJudge import xtc_frames, Fq_tau_calc
    with (pi / "assets/pi_examples.csv").open() as f:
        for row in csv.DictReader(f):
            make_config(row)
    sq = np.zeros_like(Q)
    sq[Q == 5] = sq[Q == 20] = 10
    sq[Q == 9] = 2
    sq[Q == 14] = 3
    assert peak(sq) == 14
    sq[Q == 9] = 3
    for bad in [sq, Q]:
        try:
            peak(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Ambiguous or missing peak accepted")
    rng = np.random.default_rng(2026)
    xyz = np.round(rng.random((10, 64, 3)) * 4, 3).astype(np.float32)
    boxes = np.full((len(xyz), 3), 4., dtype=np.float32)
    gro, xtc = root / "ini.gro", root / "test.xtc"
    with gro.open("w") as f:
        f.write("PI\n64\n")
        for i, (x, y, z) in enumerate(xyz[0], 1):
            symbol = "C" if i % 2 else "H"
            f.write(f"{1:5d}{'PI':<5}{symbol:>5}{i:5d}{x:8.3f}{y:8.3f}{z:8.3f}\n")
        f.write("4 4 4\n")
    with XTCFile(str(xtc), "w") as f:
        for i, (pos, box) in enumerate(zip(xyz, boxes)):
            f.write(pos, np.diag(box), i * 500, i * .5, precision=1000.)
    frames = list(xtc_frames(xtc, gro))
    observed = np.stack([frame[0] for frame in frames])
    np.testing.assert_allclose(observed, xyz, atol=1e-6)
    np.testing.assert_allclose([frame[1] for frame in frames], boxes)
    np.testing.assert_allclose([frame[2] for frame in frames], np.arange(len(xyz)) * .5)
    q = calculate(xtc, gro, 800, root)
    assert 5 < q < 20 and saved_q(root) == q
    from strfac import StructureFactor
    values, counts = StructureFactor(Q, .04).window(observed, boxes.astype(float))
    np.testing.assert_allclose(np.loadtxt(root / "sq_800K.csv", skiprows=1, delimiter=",")[:, 1],
                               values.mean(axis=0), rtol=1e-5)
    from unittest.mock import patch
    import os
    def scatter(traj, wave, dq, rtol):
        np.testing.assert_allclose(traj, xyz, atol=1e-6)
        np.testing.assert_allclose(dq, 2 * np.pi / boxes[-1])
        assert wave == q
        return np.exp(-np.arange(len(traj))[:, None] * .5 / 1.5) * np.ones((1, 64)), None
    mock_kernel = SimpleNamespace(incoherrent_scattering=scatter)
    with patch.dict(sys.modules, in_sca=mock_kernel), patch.dict(os.environ, PRESQ_Q_NM_INV=str(q)):
        with patch("numpy.savetxt"):
            tau = Fq_tau_calc(xtc, gro, None, "0.5", None)
            assert abs(tau - 1.5) < .101
    for w, n in [(1.5, 8), (2.5, 8), (3, 8), (3.5, 8), (4, 4)]:
        for target in np.linspace(w-.5, w-.05, n):
            t = 350 + 2400 / (target * math.log(10) + 4)
            folder = root / f"windows{w}" / str(t)
            folder.mkdir(parents=True)
            (folder / "tau.txt").write_text(str(10**target))
    fit = fit_vft(read_windows(root))
    np.testing.assert_allclose([fit["t0_k"], fit["tg_k"]], [350, 350+2400/(math.log(1e14)+4)])
    (folder / "tau.txt").unlink()
    try:
        read_windows(root)
    except ValueError:
        pass
    else:
        raise AssertionError("Incomplete fit accepted")
    print("PI: monomers, all-atom XTC, peak, Fq/tau, restart, windows and Tg OK")


def check_production(root):
    with (aa / "assets/examples.csv").open() as f:
        for row in csv.DictReader(f):
            build_config(row["smiles"])
    args = SimpleNamespace(out_dir=root, gmx="gmx", maxwarn=10, threads=1)
    record = {"evaluation": "success", "eq_final_step": 100000, "natoms": 1}
    (root / "logs").mkdir()
    stages = json.loads((PROTOCOL / "stages.json").read_text())
    for stage in stages:
        mdp = (PROTOCOL / (stage["name"] + ".mdp")).read_text()
        values = dict(tuple(map(str.strip, line.split("=", 1))) for line in mdp.splitlines() if "=" in line)
        assert int(values["init-step"]) == stage["start"]
        assert int(values["nsteps"]) == stage["end"]-stage["start"]
        if not stage["start"]:
            assert values["annealing-temp"] == "400 400 600 600" and values["gen-temp"] == "400"
            assert values["annealing-time"] == "0 5000 15000 25000"
    def run(label, cmd, folder):
        i = int(folder.name[:2])
        if cmd[1] == "grompp":
            if not i:
                assert cmd[cmd.index("-c")+1] == root / "evaluation/em/em0.gro" and "-t" not in cmd
            else:
                assert cmd[cmd.index("-t")+1] == root / stages[i-1]["name"] / "state.cpt"
        if cmd[1] == "mdrun":
            assert ("-cpi" in cmd) == bool(i)
            for ext in ["edr", "log", "xtc"]:
                (folder / ("md." + ext)).write_text("stub")
            (folder / "md.gro").write_text("stub\n1\n" + " "*20 + "   1.000"*3 + "\n4 4 4\n")
        if cmd[1] == "dump":
            (root / "logs" / (label + ".log")).write_text(f"step = {stages[i]['end']}")
    produce(args, record, run)
    assert record["production_step"] == 33000000
    print("AA: PSMILES, eight MDPs and mocked stage handoffs OK")


def check_standard(root):
    import MDAnalysis as mda
    from MDAnalysis.lib.formats.libmdaxdr import XTCFile
    from rdkit import Chem
    import trajectory_m28 as tr
    from PyKernel_261123_m2_7.mapping_m28 import build_psmiles_mapping
    import standard
    mol = Chem.AddHs(Chem.MolFromSmiles("C"*20))
    atoms = list(mol.GetAtoms())
    units = [(a.GetIdx() if a.GetAtomicNum() == 6 else a.GetNeighbors()[0].GetIdx())//2 for a in atoms]
    u = mda.Universe.empty(len(atoms), n_residues=10, atom_resindex=units)
    u.add_TopologyAttr("names", [a.GetSymbol() for a in atoms])
    u.add_TopologyAttr("resnames", list("HCCCCCCCCT"))
    u.add_TopologyAttr("masses", [a.GetMass() for a in atoms])
    u.add_TopologyAttr("bonds", [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()])
    physical = build_psmiles_mapping(u, "*CC*")
    tr.WINDOW_OFFSET, tr.HOLD_STEPS = 0, 2000
    standard.dynamics_config.OUTPUT_LAGS_PS = np.array([0., 1., 2.])
    xyz = np.ones((len(atoms), 3), dtype=np.float32)
    xyz[:, 0] += np.array(units) * .25
    box = np.eye(3, dtype=np.float32) * 4
    part = root / "sample.xtc"
    with XTCFile(str(part), "w") as xtc:
        for step in range(0, 2001, 100):
            xtc.write(xyz, box, step, step * .001, precision=1000.)
    out = root / "out"
    out.mkdir()
    job = dict(physical=physical, run=root, holds={t: (0, part) for t in tr.TEMPERATURES},
               metadata=dict(windows=[]))
    standard.six_properties("PE", u, job, out, SimpleNamespace(backend="cpu", threads=1), "test")
    for t in tr.TEMPERATURES:
        with np.load(out / f"{t}K.npz") as d:
            assert d["rdf"].shape == (1, 200) and len(d["sq"]) == 47
            assert 0 <= d["FFV_percent"] <= 100 and d["Rg_nm"] > 0 and d["fq_q_nm_inv"] == 8
            np.testing.assert_allclose(d["density_g_cm3"], sum(u.atoms.masses)*.00166053906660/64)
            np.testing.assert_allclose(d["Fq"], 1, atol=1e-5)
    from report import report
    summary = root / "report"
    report([out], summary)
    assert json.loads((summary / "summary.json").read_text())["systems"] == 1
    assert len((summary / "properties.csv").read_text().splitlines()) == 5
    assert (summary / "properties.png").stat().st_size > 0
    print("AA: six properties and report on short static PE trajectories OK")


if __name__ == "__main__":
    for check in [check_production, check_pi, check_standard]:
        with TemporaryDirectory() as directory:
            check(Path(directory))
