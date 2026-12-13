"""Choose and verify a single all-atom q for one PreSQ case."""
import json
import sys
from pathlib import Path

import numpy as np

from strfac import StructureFactor

Q = np.arange(2., 25.1, .5)


def peak(sq):
    if not np.isfinite(sq[(Q >= 5) & (Q <= 20)]).all():
        raise ValueError("Insufficient shell coverage for peak search")
    inside = (Q > 5) & (Q < 20)
    candidates = np.flatnonzero(inside & (sq > np.roll(sq, 1)) & (sq > np.roll(sq, -1)))
    if not len(candidates):
        raise ValueError("No strict interior S(q) peak in 5-20 nm^-1")
    top = candidates[sq[candidates] == sq[candidates].max()]
    if len(top) != 1:
        raise ValueError("Tied S(q) peaks require review")
    return float(Q[top[0]])


def calculate(xtc, gro, temperature, root):
    import mdtraj as md

    if float(temperature) != 800:
        raise ValueError("First trial must be at 800 K")
    engine = StructureFactor(Q, .04)
    total = np.zeros_like(Q)
    valid = np.zeros(len(Q), dtype=int)
    frames = 0
    for chunk in md.iterload(xtc, top=gro, chunk=8):
        boxes = chunk.unitcell_lengths
        if (boxes is None or not np.allclose(chunk.unitcell_angles, 90, atol=.1)
                or not np.all(np.isfinite(boxes) & (boxes > 0)) or not np.isfinite(chunk.xyz).all()):
            raise ValueError("Invalid all-atom coordinates or unit cell")
        values, modes = engine.window(chunk.xyz, boxes.astype(float))
        total += values.sum(axis=0)
        valid += (modes > 0).sum(axis=0)
        frames += len(chunk)
    sq = np.divide(total, valid, where=valid > 0, out=np.full_like(Q, np.nan))
    np.savetxt(root / "sq_800K.csv", np.column_stack((Q, sq, valid)), delimiter=",",
               header="q_nm_inv,Sq,frames_with_modes", comments="")
    q = peak(sq)
    record = dict(temperature_K=800, atoms="all", q_nm_inv=q, frames=frames,
                  method="highest strict interior maximum", range_nm_inv=[5, 20])
    tmp = root / "peak.json.tmp"
    tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    tmp.replace(root / "peak.json")
    return q


def saved_q(root):
    data = json.loads((root / "peak.json").read_text(encoding="utf-8"))
    grid, sq, _ = np.loadtxt(root / "sq_800K.csv", skiprows=1, delimiter=",").T
    if (data["temperature_K"] != 800 or data["atoms"] != "all"
            or not np.array_equal(grid, Q) or peak(sq) != data["q_nm_inv"]):
        raise ValueError("Inconsistent 800 K q selection")
    return data["q_nm_inv"]


if __name__ == "__main__":
    root = Path(sys.argv[-1])
    if sys.argv[1] == "--resume":
        print(saved_q(root))
    else:
        print(calculate(*sys.argv[1:4], root))
