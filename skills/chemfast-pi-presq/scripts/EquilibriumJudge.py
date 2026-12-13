"""PreSQ all-atom XTC input and relaxation time, in nm and ps."""
import os

import numpy as np
from MDAnalysis.coordinates.GRO import GROReader
from MDAnalysis.lib.formats.libmdaxdr import XTCFile
from MDAnalysis.lib.mdamath import triclinic_box
from scipy.interpolate import interp1d


def xtc_frames(xtc, gro):
    # Read native XTC units sequentially, without indexing a growing sample.xtc.
    with GROReader(str(gro), convert_units=False) as ref, XTCFile(str(xtc), "r") as stream:
        if stream.n_atoms != ref.n_atoms:
            raise ValueError("GRO and XTC atom counts differ")
        for frame in stream:
            cell = triclinic_box(*frame.box)
            if (not np.isfinite(cell).all() or np.any(cell[:3] <= 0)
                    or not np.allclose(cell[3:], 90, atol=.1)):
                raise ValueError("PreSQ requires a finite orthorhombic box")
            if not np.isfinite(frame.x).all():
                raise ValueError("Invalid all-atom coordinates")
            yield frame.x, cell[:3], frame.time


def Fq_tau_calc(xtc, gro, tpr, dt, Nidpath):
    """Keep the pinned FqJudge.py call signature and no-crossing sentinel."""
    import in_sca

    dt = float(dt)
    positions, times = [], []
    for xyz, box, time in xtc_frames(xtc, gro):
        positions.append(xyz)
        times.append(time)
    if len(times) < 3:
        return 0
    if not np.allclose(np.diff(times), dt, rtol=.01, atol=.005):
        raise ValueError("XTC time spacing differs from the PreSQ window settings")
    trajectory = np.stack(positions)
    del positions
    q = float(os.environ["PRESQ_Q_NM_INV"])
    # PreSQ uses the last frame's box for the reciprocal grid.
    corr, _ = in_sca.incoherrent_scattering(
        trajectory, q, [2*np.pi/length for length in box], rtol=1e-2)
    fq = np.abs(corr.sum(axis=-1) / trajectory.shape[1])
    fq /= fq[0]
    sample_times = np.arange(len(fq)) * dt
    grid = np.arange(0, sample_times[-1], .1)
    values = interp1d(sample_times, fq)(grid)
    np.savetxt("Fq.txt", np.column_stack((grid, values)))
    crossings = np.flatnonzero((grid > 0) & (values <= np.exp(-1)))
    if not len(crossings):
        return 0
    tau = grid[crossings[0]]
    np.savetxt("tau.txt", [tau], fmt="%6.6f")
    return tau
