"""CUDA histograms for all frames in one temperature window."""

from numba import cuda, int32
import numpy as np

from .rdf import distance_bin

distance_bin_cuda = cuda.jit(device=True, inline=True)(distance_bin.py_func)


@cuda.jit
def atom_pair_counts_cuda(frames, boxes, centers, nodes, blocked, blocked_ptr, counts):
    frame, k = divmod(cuda.blockIdx.x, len(centers))
    lane = cuda.threadIdx.x
    stride = cuda.blockDim.x
    x, box = frames[frame], boxes[frame]
    hist = cuda.shared.array(200, int32)
    for b in range(lane, 200, stride):
        hist[b] = 0
    cuda.syncthreads()

    i = centers[k]
    for j in range(lane, len(x), stride):
        r = distance_bin_cuda(x, i, j, box)
        if r >= 0:
            cuda.atomic.add(hist, r, 1)
    for off in range(blocked_ptr[k] + lane, blocked_ptr[k+1], stride):
        r = distance_bin_cuda(x, i, blocked[off], box)
        if r >= 0:
            cuda.atomic.add(hist, r, -1)
    cuda.syncthreads()

    node = nodes[k]
    for b in range(lane, 200, stride):
        if hist[b]:
            cuda.atomic.add(counts, (frame, node, b), hist[b])


class AtomicRDFCountsCUDA:
    def __init__(self, indices, nodes):
        centers, site_ptr, blocked, blocked_ptr = indices
        self.nsites = len(site_ptr)-1
        self.ncenters = len(centers)
        self.indices = tuple(cuda.to_device(v) for v in (centers, nodes, blocked, blocked_ptr))

    def __call__(self, frames, boxes):
        result = np.zeros((len(frames), self.nsites, 200), dtype=np.int32)
        if not self.ncenters:
            return result
        out = cuda.to_device(result)
        # Retain both buffers until the single window-wide kernel finishes.
        xyz = cuda.to_device(frames)
        cell = cuda.to_device(boxes)
        atom_pair_counts_cuda[len(frames)*self.ncenters, 128](xyz, cell, *self.indices, out)
        return out.copy_to_host(result)
