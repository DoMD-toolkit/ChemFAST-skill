"""Adapt the bonded.py cross-products to actual all-atom proper torsions."""

from collections import defaultdict

import networkx as nx
import numpy as np


def flexible_torsions(graph, proper, physical):
    z, labels, mol = (physical[k] for k in ('numbers', 'inter', 'mol'))
    heavy = graph.subgraph(np.flatnonzero(z > 1))
    options = defaultdict(list)
    for quad in proper:
        a, b, c, d = map(int, quad)
        if all(z[i] > 1 for i in quad):
            key = tuple(sorted((b, c)))
            options[key].append((a, b, c, d) if b < c else (d, c, b, a))
    result = []
    for a, b in nx.bridges(heavy):
        if min(heavy.degree[a], heavy.degree[b]) < 2:
            continue
        ia, ib = int(labels[a]), int(labels[b])
        cross_repeat = physical['repeat'][a] != physical['repeat'][b]
        if cross_repeat and 'repeat_axes' in physical:
            candidates = options[tuple(sorted((a, b)))]
            if candidates:
                result.append(min(candidates))
            continue
        bond = mol.GetBondBetweenAtoms(ia, ib) if ia != ib else None
        if bond is not None and bond.GetBondTypeAsDouble() != 1.0:
            continue
        if bond is None and {z[a], z[b]} != {6, 7}:
            continue
        lo, hi = sorted((a, b))
        candidates = options[(lo, hi)]
        if labels[lo] > labels[hi]:
            candidates = [q[::-1] for q in candidates]
        if candidates:
            result.append(min(candidates, key=lambda q: (tuple(labels[list(q)]), q)))
    return np.asarray(result, dtype=np.intp).reshape(-1, 4)


def dihedrals_deg(x, indices):
    """Planes from consecutive bonds, with atan2 to preserve the sign."""
    b0, b1, b2 = np.diff(x[indices], axis=1).transpose(1, 0, 2)
    first, second = np.cross(b0, b1), np.cross(b1, b2)
    b1_length = np.linalg.norm(b1, axis=1)
    valid = (b1_length > 0) & np.any(first != 0, axis=1) & np.any(second != 0, axis=1)
    sign = np.einsum('ij,ij->i', np.cross(first[valid], second[valid]), b1[valid]) / b1_length[valid]
    cosine = np.einsum('ij,ij->i', first[valid], second[valid])
    return (np.rad2deg(np.arctan2(sign, cosine)) + 180) % 360 - 180


def repeat_axes(graph, physical, bonds):
    """Two incoming carbonyl C sites and the outgoing A nitrogen, including termini."""
    chain, rep, z, inter, nrepeat = (physical[k] for k in ('chain', 'repeat', 'numbers', 'inter', 'nrepeat'))
    offset = np.r_[0, np.cumsum(nrepeat)]
    unit = offset[chain] + rep
    incoming, outgoing = defaultdict(set), defaultdict(set)
    for i, j in bonds:
        if unit[i] == unit[j]:
            continue
        a, b = (i, j) if rep[i] < rep[j] else (j, i)
        if z[a] == 7 and z[b] == 6:
            incoming[unit[b]].add(int(b))
            outgoing[unit[a]].add(int(a))
    removable = physical['report']['missing_interior_anhydride_oxygen_indices']
    for c in range(len(nrepeat)):
        first, last = offset[c], offset[c+1]-1
        for i in np.flatnonzero((unit == first) & (z == 8) & np.isin(inter, removable)):
            carbons = [j for j in graph[i] if z[j] == 6]
            if len(carbons) == 2:
                incoming[first].update(carbons)
        for i in np.flatnonzero((unit == last) & (z == 7)):
            if sum(z[j] == 1 for j in graph[i]) == 2:
                outgoing[last].add(int(i))
    anchors = np.full((offset[-1], 3), -1, dtype=np.intp)
    for u in range(len(anchors)):
        if len(incoming[u]) == 2 and len(outgoing[u]) == 1:
            anchors[u] = [*sorted(incoming[u]), *outgoing[u]]
    return anchors
