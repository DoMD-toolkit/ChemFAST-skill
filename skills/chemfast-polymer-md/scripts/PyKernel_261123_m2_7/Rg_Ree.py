"""Atomistic version of Rg_Ree.py, evaluated on already whole chains."""

import numpy as np


def center_of_mass(x, group, mass, group_mass):
    """The original per-chain center, with a mass-weighted group for each molecule."""
    return np.stack([np.bincount(group, weights=mass*x[:, k], minlength=len(group_mass))
                     / group_mass for k in range(3)], axis=1)


def Rg_Ree(x, chain, mass, chain_mass, repeat_com, origin, final, neighbor_i, neighbor_j):
    """Return per-chain Rg², Re², COM contour length, and shape anisotropy."""
    center = center_of_mass(x, chain, mass, chain_mass)
    dr = x - center[chain]
    gyration = np.stack([
        np.bincount(chain, weights=mass*dr[:, i]*dr[:, j], minlength=len(chain_mass))
        / chain_mass for i, j in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    ], axis=1)
    rg2 = gyration[:, :3].sum(axis=1)
    trace_square = (gyration[:, :3]**2).sum(axis=1) + 2*(gyration[:, 3:]**2).sum(axis=1)
    kappa2 = 1.5 * np.divide(trace_square, rg2**2, out=np.full_like(rg2, np.nan), where=rg2 > 0) - .5
    ree2 = ((repeat_com[final] - repeat_com[origin])**2).sum(axis=1)
    segment = np.linalg.norm(repeat_com[neighbor_j] - repeat_com[neighbor_i], axis=1)
    return rg2, ree2, segment.sum(), np.clip(kappa2, 0, 1)
