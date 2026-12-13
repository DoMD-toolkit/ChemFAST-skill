"""Topology-excluded atomic and repeat-center RDFs."""

from math import sqrt

import networkx as nx
import numpy as np
from MDAnalysis.lib.distances import self_distance_array
from numba import njit, prange

ATOM_EDGES = np.arange(201) / 100
COM_EDGES = np.arange(41) / 20
COORD_RADII = np.array([0.5, 1.0, 1.5])
COORD_BINS = np.searchsorted(ATOM_EDGES, COORD_RADII)-1


def shell_volume(edges):
    return 4*np.pi/3 * np.diff(edges**3)


@njit(inline='always', fastmath=True)
def distance_bin(x, i, j, box):
    dx = abs(x[i, 0] - x[j, 0])
    if dx > box[0] * .5:
        dx = box[0] - dx
    if dx >= 2:
        return -1
    dy = abs(x[i, 1] - x[j, 1])
    if dy > box[1] * .5:
        dy = box[1] - dy
    xy = dx*dx + dy*dy
    if xy >= 4:
        return -1
    dz = abs(x[i, 2] - x[j, 2])
    if dz > box[2] * .5:
        dz = box[2] - dz
    r2 = xy + dz*dz
    if r2 < 4:
        # The CUDA compiler on the analysis nodes cannot lower the two-argument min().
        bin_index = int(sqrt(r2)*100)
        return bin_index if bin_index < 200 else 199
    return -1


@njit(cache=True, parallel=True)
def atom_pair_counts(frames, boxes, centers, site_ptr, blocked, blocked_ptr):
    n_sites = len(site_ptr)-1
    counts = np.zeros((len(frames), n_sites, 200), dtype=np.int32)
    for row in prange(len(frames)*n_sites):
        frame, site = divmod(np.int64(row), n_sites)
        x, box, hist = frames[frame], boxes[frame], counts[frame, site]
        for k in range(site_ptr[site], site_ptr[site+1]):
            i = centers[k]
            for j in range(len(x)):
                r = distance_bin(x, i, j, box)
                if r >= 0:
                    hist[r] += 1
            for off in range(blocked_ptr[k], blocked_ptr[k+1]):
                r = distance_bin(x, i, blocked[off], box)
                if r >= 0:
                    hist[r] -= 1
    return counts


class AtomicRDF:
    def __init__(self, graph, physical, centers, nodes, n_nodes, use_cuda=False):
        self.heavy = np.flatnonzero(physical['numbers'] > 1)
        reverse = {int(atom): j for j, atom in enumerate(self.heavy)}
        order = np.argsort(nodes, kind='stable')
        centers, nodes = centers[order], nodes[order]
        blocked, ptr = [], [0]
        for atom in centers:
            near = nx.single_source_shortest_path_length(graph, int(atom), cutoff=3)
            blocked.extend(reverse[j] for j in near if j in reverse)
            ptr.append(len(blocked))
        ptr = np.asarray(ptr, dtype=np.int64)
        self.center_counts = np.bincount(nodes, minlength=n_nodes)
        self.eligible = np.zeros(n_nodes, dtype=np.int64)
        np.add.at(self.eligible, nodes, len(self.heavy)-np.diff(ptr))
        self.indices = (np.asarray([reverse[int(i)] for i in centers], dtype=np.int64),
                        np.r_[0, self.center_counts.cumsum()], np.asarray(blocked, dtype=np.int64), ptr)
        self.denominator = self.eligible[:, None] * shell_volume(ATOM_EDGES)
        self.cuda_counts = None
        if use_cuda:
            from .rdf_cuda import AtomicRDFCountsCUDA
            self.cuda_counts = AtomicRDFCountsCUDA(self.indices, nodes)

    def window(self, frames, boxes, volumes):
        if self.cuda_counts is None:
            counts = atom_pair_counts(frames, boxes, *self.indices)
        else:
            counts = self.cuda_counts(frames, boxes)
        weighted = np.einsum('fsb,f->sb', counts, volumes, dtype=np.float64)
        rdf = np.divide(weighted, self.denominator*len(frames),
                        out=np.full_like(weighted, np.nan), where=self.denominator > 0)
        total = counts.sum(axis=0, dtype=np.int64).cumsum(axis=-1)[:, COORD_BINS]
        exposure = len(frames)*self.center_counts[:, None]
        cn = np.divide(total, exposure, out=np.full(total.shape, np.nan), where=exposure > 0)
        return rdf, cn, total


class RepeatRDF:
    def __init__(self, nrepeat, anchors):
        chain = np.repeat(np.arange(len(nrepeat)), nrepeat)
        self.i, self.j = np.triu_indices(len(chain), k=1)
        distinct = chain[self.i] != chain[self.j]
        self.keep = distinct | (self.j - self.i > 1)
        self.orient = distinct & (anchors[self.i, 0] >= 0) & (anchors[self.j, 0] >= 0)
        self.ai, self.aj = self.i[self.orient], self.j[self.orient]
        self.anchors = anchors
        self.denominator = self.keep.sum() * shell_volume(COM_EDGES)

    def frame(self, com, x, dimensions, volume):
        dist = self_distance_array(com, box=dimensions)
        hits = np.histogram(dist[self.keep], bins=COM_EDGES)[0]
        axis = x[self.anchors[:, 2]] - .5*(x[self.anchors[:, 0]] + x[self.anchors[:, 1]])
        norm = np.linalg.norm(axis, axis=1, keepdims=True)
        unit = np.divide(axis, norm, out=np.zeros_like(axis), where=norm > 0)
        p2 = 1.5*np.einsum('ij,ij->i', unit[self.ai], unit[self.aj])**2 - .5
        ir = dist[self.orient]
        valid = (norm[self.ai, 0] > 0) & (norm[self.aj, 0] > 0)
        ir, p2 = ir[valid], p2[valid]
        shell = (ir >= .35) & (ir < .65)
        total = np.histogram(ir, bins=COM_EDGES, weights=p2)[0]
        count = np.histogram(ir, bins=COM_EDGES)[0]
        return hits*volume/self.denominator, p2[shell].sum(), shell.sum(), total, count
