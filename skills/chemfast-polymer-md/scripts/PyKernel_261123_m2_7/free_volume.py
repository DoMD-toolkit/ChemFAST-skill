"""Single-radius geometric insertion fraction, reused from the PI FFV pilot."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import qmc

BONDI_NM = {1: .120, 6: .170, 7: .155, 8: .152, 9: .147, 14: .210,
            15: .180, 16: .180, 17: .175, 35: .185, 53: .198}


def ffv_frame(wrapped, numbers, box, probe_nm, sobol_power, seed, workers=1):
    points = qmc.Sobol(3, scramble=True, seed=seed).random_base2(sobol_power) * box
    total = len(points)
    for z in np.unique(numbers):
        radius = BONDI_NM[int(z)] + probe_nm
        tree = cKDTree(wrapped[numbers == z], boxsize=box)
        distances, _ = tree.query(points, distance_upper_bound=radius, workers=workers)
        points = points[np.isinf(distances)]
        if not len(points):
            break
    return len(points)/total
