"""strfac.py's grid-density FFT and radial averaging, for the full all-atom trial box."""

from collections import defaultdict
from itertools import product

import numpy as np
from scipy.fft import next_fast_len, rfftn


class StructureFactor:
    def __init__(self, q, mesh_nm, device=None):
        self.q_edges = np.r_[q - .25, q[-1] + .25]
        self.mesh_nm = mesh_nm
        self.extent = None
        self.device = device
        if device is not None:
            import torch
            self.torch = torch

    def reciprocal_modes(self, box):
        # Always index one member of each +/- pair, suitable for a real-input FFT.
        need = np.floor(self.q_edges[-1] * box / (2*np.pi)).astype(int)
        if self.extent is None or np.any(need > self.extent):
            self.extent = need + 1
            x, y, z = self.extent
            m = np.indices((2*x+1, 2*y+1, z+1)).reshape(3, -1).T - [x, y, 0]
            keep = (m[:, 2] > 0) | ((m[:, 2] == 0) & ((m[:, 1] > 0) |
                    ((m[:, 1] == 0) & (m[:, 0] > 0))))
            self.modes = m[keep]
        wave = (2*np.pi / box) * self.modes
        bins = np.searchsorted(self.q_edges, np.linalg.norm(wave, axis=1), side='right') - 1
        n = len(self.q_edges)-1
        good = (bins >= 0) & (bins < n)
        return self.modes[good], wave[good], bins[good]

    @staticmethod
    def mesh(density, heavy, box, shape):
        points = np.mod(heavy / box, 1) * shape
        origin = points.astype(np.intp)
        fraction = points - origin
        # Linearly distribute the density over the eight adjacent mesh nodes (CIC).
        for offset in product((0, 1), repeat=3):
            indices = (origin + offset) % shape
            weights = np.prod(np.where(offset, fraction, 1-fraction), axis=1)
            np.add.at(density, tuple(indices.T), weights)

    def window(self, frames, boxes, workers=1):
        groups = defaultdict(list)
        for i, box in enumerate(boxes):
            shape = tuple(next_fast_len(int(np.ceil(length/self.mesh_nm)), real=True) for length in box)
            groups[shape].append(i)

        n = len(self.q_edges)-1
        values = np.zeros((len(frames), n))
        counts = np.zeros((len(frames), n), dtype=np.int64)
        for shape, group in groups.items():
            grid_bytes = int(np.prod(shape))*np.dtype(np.float32).itemsize
            batch_size = max(1, (128*1024**2)//grid_bytes)
            fft_shape = (*shape[:2], shape[2]//2+1)
            fft_size = np.prod(fft_shape)
            for start in range(0, len(group), batch_size):
                batch = group[start:start+batch_size]
                density = np.zeros((len(batch), *shape), dtype=np.float32)
                flat = []
                radial = []
                for j, frame in enumerate(batch):
                    box = boxes[frame]
                    mode, wave, bins = self.reciprocal_modes(box)
                    if np.any(np.abs(mode)*2 >= shape):
                        raise ValueError('S(q) grid Nyquist limit is too low for the requested q axis')
                    self.mesh(density[j], frames[frame], box, shape)
                    flat.append(j*fft_size + np.ravel_multi_index(mode.T, fft_shape, mode='wrap'))
                    cic_power = np.prod(np.sinc(wave*(box/shape)/(2*np.pi)), axis=1)**4
                    radial.append((bins, cic_power))

                indices = np.concatenate(flat)
                if self.device is None:
                    fft = rfftn(density, axes=(-3, -2, -1), workers=workers)
                    modes = fft.ravel()[indices]
                else:
                    grid = self.torch.as_tensor(density, device=self.device)
                    fft = self.torch.fft.rfftn(grid, dim=(-3, -2, -1))
                    index = self.torch.as_tensor(indices, device=self.device)
                    modes = fft.reshape(-1)[index].cpu().numpy()
                    del grid
                del fft

                pos = 0
                for frame, (bins, correction) in zip(batch, radial):
                    stop = pos + len(bins)
                    power = np.abs(modes[pos:stop])**2/(frames.shape[1]*correction)
                    counts[frame] = np.bincount(bins, minlength=n)
                    total = np.bincount(bins, weights=power, minlength=n)
                    values[frame] = np.divide(total, counts[frame], out=np.zeros(n), where=counts[frame] > 0)
                    pos = stop
        return values, counts
