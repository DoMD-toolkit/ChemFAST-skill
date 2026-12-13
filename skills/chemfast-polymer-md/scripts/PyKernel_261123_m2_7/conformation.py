"""Compute the m2.7 MD fields while streaming the full physical simulation box."""

from os import environ
from pathlib import Path
from time import perf_counter

import networkx as nx
import numpy as np
import MDAnalysis as mda

from . import acf, bonded
from .Rg_Ree import Rg_Ree, center_of_mass
from .free_volume import BONDI_NM, ffv_frame
from .rdf import ATOM_EDGES, COM_EDGES, COORD_RADII, AtomicRDF, RepeatRDF
from .whole_chain import chain_tree, restore_chain
from .strfac import StructureFactor

SCALAR_NAMES = ('density_g_cm3', 'Rg_over_L', 'Re2_over_Rg2', 'kappa2_mean', 'kappa2_std',
                'packing_length_nm', 'dihedral_entropy_nats', 'p2_first_shell', 'ffv_fixed_probe')
Q = np.arange(2., 25.1, .5)
TORSION_EDGES = np.arange(-180, 181, 10)
REE_EDGES = np.r_[np.arange(121)/10, np.inf]
SPANS = (2, 3, 4)
AMU_NM3_TO_G_CM3 = 1.66053906660e-3


def sample_indices(trajectory, start, stop, spacing):
    if len(trajectory) < 2:
        raise ValueError('Trajectory needs at least two saved frames')
    first_t, last_t = trajectory[0].time, trajectory[-1].time
    dt = (last_t - first_t) / (len(trajectory)-1)
    if dt <= 0:
        raise ValueError('Trajectory must have an increasing saved time axis')
    a, b = np.rint((np.asarray([start, stop])-first_t)/dt).astype(int)
    if not 0 <= a < b < len(trajectory):
        raise ValueError(f'Trajectory covers {first_t:g}–{last_t:g} ps, expected {start:g}–{stop:g} ps')
    if max(abs(trajectory[a].time-start), abs(trajectory[b].time-stop)) > .002:
        raise ValueError(f'Trajectory does not contain the requested window endpoints {start:g}, {stop:g} ps')
    stride = int(round(spacing/dt))
    if stride < 1 or abs(stride*dt-spacing) > .002:
        raise ValueError(f'Structure stride {spacing:g} ps must align with saved spacing {dt:g} ps')
    return slice(a, b+1, stride)


def rdf_graph_centers(record, physical):
    """Recover the exact physical atom -> graph node relation in either supported m2.6 layout."""
    mapping = record['mapping']
    g = record['structure_graph']['atomic_graph']
    if sorted(g.nodes) != list(range(len(g))):
        raise ValueError('m2.6 graph node indices must be contiguous')
    if 'source_atom' in mapping:
        source = np.asarray(mapping['source_atom'], dtype=np.intp)
        node = np.asarray(mapping['inter'], dtype=np.int64)
        for key in ('numbers', 'chain', 'repeat'):
            np.testing.assert_array_equal(physical[key][source], mapping[key],
                                          err_msg=f'Cached trimer mapping differs in {key}')
        keep = (node >= 0) & (physical['numbers'][source] > 1)
        return source[keep], node[keep], 'm2.6_trimer_source_atom'
    for key in ('names', 'numbers', 'chain', 'repeat', 'inter'):
        np.testing.assert_array_equal(physical[key], mapping[key],
                                      err_msg=f'Cached legacy mapping differs in {key}')
    graph_order = np.asarray(mapping['atom_orig_idx'], dtype=np.int64)
    np.testing.assert_array_equal(graph_order, [g.nodes[i]['orig_idx'] for i in range(len(g))])
    inverse = np.full(physical['n_inter'], -1, dtype=np.int64)
    inverse[graph_order] = np.arange(len(g))
    source = np.flatnonzero(np.asarray(mapping['kept']) & (physical['numbers'] > 1))
    node = inverse[physical['inter'][source]]
    return source[node >= 0], node[node >= 0], 'm2.6_monomer_template'


class Conformation:
    def __init__(self, topology, physical, record, cfg, use_cuda=False):
        self.cfg = cfg
        self.cuda_device = 'cuda:0' if use_cuda else None
        self.ffv_workers = int(environ.get('NUMBA_NUM_THREADS', '1'))
        self.mass = np.asarray(topology.atoms.masses, dtype=np.float64)
        self.chain = physical['chain']
        self.numbers = physical['numbers']
        nrepeat = physical['nrepeat']
        offset = np.r_[0, nrepeat.cumsum()]
        self.first, self.last = offset[:-1], offset[1:]-1
        self.repeat = self.first[self.chain] + physical['repeat']
        self.repeat_mass = np.bincount(self.repeat, weights=self.mass)
        self.chain_mass = np.bincount(self.chain, weights=self.mass)
        self.spans = [np.asarray([(a, a+n-1) for first, last in zip(self.first, self.last)
                                  for a in range(first, last-n+2)], dtype=np.intp).reshape(-1, 2)
                      for n in SPANS]
        bonds = topology.bonds.indices
        graph = nx.Graph(bonds.tolist())
        self.tree = chain_tree(graph, self.chain)
        self.bonds = bonds
        centers, nodes, kind = rdf_graph_centers(record, physical)
        self.center_mapping = kind
        self.atom_rdf = AtomicRDF(graph, physical, centers, nodes,
                                  len(record['structure_graph']['atomic_graph']), use_cuda)
        axes = physical.get('repeat_axes')
        if axes is None:
            axes = bonded.repeat_axes(graph, physical, bonds)
        self.repeat_rdf = RepeatRDF(nrepeat, axes)
        self.torsion_ids = bonded.flexible_torsions(graph, topology.dihedrals.indices, physical)
        self.unsupported_ffv = sorted(set(self.numbers.tolist()) - BONDI_NM.keys())

    def window(self, tpr, trajectory, start, stop):
        u = mda.Universe(str(tpr), str(trajectory), convert_units=False)
        try:
            frames = sample_indices(u.trajectory, start, stop, self.cfg.STRUCTURE_STRIDE_PS)
            samples = ((ts.time, ts.positions, ts.dimensions) for ts in u.trajectory[frames])
            return self.window_from_frames(samples, len(range(frames.start, frames.stop, frames.step)),
                                           Path(trajectory).name)
        finally:
            u.trajectory.close()

    def window_from_frames(self, samples, nframes, filename, timing=None):
        cfg = self.cfg
        timing = {} if timing is None else timing
        sq_factor = StructureFactor(Q, cfg.SQ_MESH_NM, self.cuda_device)
        ffv_stride = int(round(cfg.FFV_STRIDE_PS/cfg.STRUCTURE_STRIDE_PS))
        if ffv_stride < 1 or not np.isclose(ffv_stride*cfg.STRUCTURE_STRIDE_PS, cfg.FFV_STRIDE_PS):
            raise ValueError('FFV_STRIDE_PS must be a multiple of STRUCTURE_STRIDE_PS')
        density, volumes, chain_shape, centers, times, ffv, ffv_times = [], [], [], [], [], [], []
        bond_qc = []
        bi, bj = self.bonds.T
        com_rdf = np.zeros(40)
        p2, np2 = 0., 0
        p2_bins, p2_counts = np.zeros(40), np.zeros(40, dtype=int)
        torsion = np.zeros(36, dtype=np.int64)
        ni, nj = self.spans[0].T
        heavy_frames = np.empty((nframes, len(self.atom_rdf.heavy), 3), dtype=np.float64)
        boxes = np.empty((nframes, 3), dtype=np.float64)
        ffv_seconds = com_seconds = geometry_seconds = 0.
        started = perf_counter()
        try:
            for i, (time_ps, positions, dim) in enumerate(samples):
                frame_started = perf_counter()
                dim = np.asarray(dim)
                if not np.allclose(dim[3:], 90) or np.min(dim[:3]) < 4:
                    raise ValueError('This PBC RDF requires an orthogonal box with at least 4 nm on each side')
                box = dim[:3].astype(float)
                volume = np.prod(box)
                raw = positions.astype(float)
                xyz = restore_chain(raw, box, *self.tree)
                raw_bonds = np.linalg.norm(raw[bi] - raw[bj], axis=1)
                whole_bonds = np.linalg.norm(xyz[bi] - xyz[bj], axis=1)
                bond_qc.append((float(time_ps), raw_bonds.max(), whole_bonds.max(),
                                np.count_nonzero(raw_bonds > 1), np.count_nonzero(whole_bonds > 1)))
                stage = perf_counter()
                com = center_of_mass(xyz, self.repeat, self.mass, self.repeat_mass)
                com_elapsed = perf_counter() - stage
                com_seconds += com_elapsed
                chain_shape.append(Rg_Ree(xyz, self.chain, self.mass, self.chain_mass,
                                          com, self.first, self.last, ni, nj))
                centers.append(com)
                volumes.append(volume)
                density.append(self.mass.sum()*AMU_NM3_TO_G_CM3/volume)
                times.append(float(time_ps))
                heavy_frames[i] = np.mod(raw[self.atom_rdf.heavy], box)
                boxes[i] = box
                g, val, nval, vals, hits = self.repeat_rdf.frame(com, xyz, dim, volume)
                com_rdf += g
                p2 += val
                np2 += nval
                p2_bins += vals
                p2_counts += hits
                torsion += np.histogram(bonded.dihedrals_deg(xyz, self.torsion_ids), TORSION_EDGES)[0]
                geometry_seconds += perf_counter() - frame_started - com_elapsed
                if i % ffv_stride == 0 and not self.unsupported_ffv:
                    stage = perf_counter()
                    ffv.append(ffv_frame(np.mod(raw, box), self.numbers, box, cfg.FFV_PROBE_NM,
                                         cfg.FFV_SOBOL_POWER, 1061 + len(ffv), self.ffv_workers))
                    ffv_times.append(float(time_ps))
                    ffv_seconds += perf_counter() - stage
                if (i+1) % 100 == 0 or i+1 == nframes:
                    print(f'    Read {i+1}/{nframes} frames and computed chain geometry '
                          f'in {perf_counter()-started:.1f} s (FFV {ffv_seconds:.1f} s)', flush=True)
        finally:
            timing.update(structure_geometry_s=geometry_seconds, structure_com_s=com_seconds,
                          ffv_s=ffv_seconds)

        times = np.asarray(times)
        n = len(times)
        if n < 2 or not np.allclose(np.diff(times), cfg.STRUCTURE_STRIDE_PS, atol=.002, rtol=0):
            raise ValueError('Structure analysis requires at least two regularly spaced samples')
        rg2, ree2, lengths, kappa2 = zip(*chain_shape)
        p = torsion / torsion.sum() if torsion.sum() else np.full(torsion.shape, np.nan, dtype=float)
        ppos = p[p > 0]
        scalars = [np.mean(density), np.sqrt(rg2).mean() / (np.mean(lengths)/len(self.chain_mass)),
                   np.mean(ree2)/np.mean(rg2), np.nanmean(kappa2), np.nanstd(kappa2),
                   (np.mean(volumes)/len(self.chain_mass))/np.mean(ree2),
                   -np.dot(ppos, np.log(ppos)) if len(ppos) else np.nan,
                   p2/np2 if np2 else np.nan, np.mean(ffv) if ffv else np.nan]
        print(f'    Atom RDF and coordination: computing all {n} frames together', flush=True)
        stage = perf_counter()
        g_atom, cn, coord_total = self.atom_rdf.window(heavy_frames, boxes, np.asarray(volumes))
        timing['atom_rdf_s'] = perf_counter() - stage
        print(f'    Atom RDF and coordination complete in {timing["atom_rdf_s"]:.1f} s', flush=True)
        stage = perf_counter()
        sq_frame, mode_count = sq_factor.window(heavy_frames, boxes, workers=self.ffv_workers)
        timing['sq_s'] = perf_counter() - stage
        print(f'    S(q) batched FFT for {n} frames complete in {timing["sq_s"]:.1f} s', flush=True)
        stage = perf_counter()
        sq, sq_frames, sq_modes = sq_frame.sum(axis=0), (mode_count > 0).sum(axis=0), mode_count.sum(axis=0)
        target_lags = np.arange(int(round(cfg.ACF_MAX_LAG_PS/cfg.STRUCTURE_STRIDE_PS))+1)
        lag = target_lags[target_lags <= (n-1)//2]
        com = np.asarray(centers)
        ree_hist = np.full((len(SPANS), len(REE_EDGES)-1), np.nan)
        relax = np.full((len(SPANS), 3, len(target_lags)), np.nan)
        for k, span in enumerate(self.spans):
            i, j = span.T
            r = com[:, j] - com[:, i]
            if r.shape[1]:
                count = np.histogram(np.linalg.norm(r, axis=-1), REE_EDGES)[0]
                ree_hist[k] = count / count.sum()
                relax[k, :, :len(lag)] = acf.subchain_relaxation(r, lag)
        bond_acf = np.full(len(target_lags), np.nan)
        bond_acf[:len(lag)] = acf.ACF(com[:, nj]-com[:, ni], lag)
        timing['structure_relaxation_s'] = perf_counter() - stage
        return {
            'scalars': np.asarray(scalars),
            'chain_size_summary_nm': np.array([np.sqrt(rg2).mean(), np.sqrt(np.mean(ree2)),
                                               np.mean(lengths)/len(self.chain_mass)]),
            'atom_rdf': g_atom,
            'atom_coordination': cn, 'atom_coordination_total': coord_total,
            'bond_qc': np.asarray(bond_qc),
            'com_rdf': com_rdf/n, 'dihedral_hist': p, 'dihedral_counts': torsion,
            'subchain_Ree_hist': ree_hist, 'Sq_heavy': np.divide(sq, sq_frames,
                out=np.full(len(Q), np.nan), where=sq_frames > 0),
            'Sq_n_modes': sq_modes, 'Sq_n_frames': sq_frames,
            'p2_r': np.divide(p2_bins, p2_counts, out=np.full(40, np.nan), where=p2_counts > 0),
            'p2_r_counts': p2_counts, 'p2_first_shell_pairs': np2,
            'repeat_bond_ACF': bond_acf, 'subchain_relaxation': relax,
            'window': dict(trajectory=filename, start_ps=float(times[0]),
                stop_ps=float(times[-1]), n_structure_frames=n, ffv_n_frames=len(ffv)),
            'density_trace': (times, np.asarray(density)),
            'ffv_trace': (np.asarray(ffv_times), np.asarray(ffv)),
        }

    def analyze(self, tpr, windows):
        frames = []
        for t, path, start, stop in windows:
            print(f'  {t} K: structure {start:g}–{stop:g} ps ({Path(path).name})', flush=True)
            frames.append(self.window(tpr, path, start, stop))
            print(f'  {t} K: {frames[-1]["window"]["n_structure_frames"]} structure frames; '
                  f'valid atom sites={np.isfinite(frames[-1]["atom_coordination"][..., 0]).sum()}',
                  flush=True)
        return self.combine_windows(frames, [entry[0] for entry in windows])

    def combine_windows(self, frames, temperatures):
        out = {}
        for field in frames[0]:
            if field in ('window', 'density_trace', 'ffv_trace', 'bond_qc'):
                out[field] = [frame[field] for frame in frames]
                continue
            value = np.stack([frame[field] for frame in frames])
            if field in ('atom_rdf', 'atom_coordination', 'atom_coordination_total'):
                value = np.moveaxis(value, 0, 1)
            if value.dtype.kind == 'f':
                value = value.astype(np.float32)
            out[field] = value
        out.update(temperature_K=np.asarray(list(temperatures)),
                   scalar_names=SCALAR_NAMES, scalar_mask=np.isfinite(out['scalars']),
                   chain_size_fields=('Rg_mean_nm', 'Ree_rms_nm', 'contour_mean_nm'),
                   atom_coordination_mask=np.isfinite(out['atom_coordination']),
                   atom_coordination_radii_nm=COORD_RADII,
                   atom_rdf_classes=('pooled',),
                   atom_rdf_center_counts=self.atom_rdf.center_counts,
                   atom_rdf_eligible_pairs=self.atom_rdf.eligible,
                   atom_rdf_mask=self.atom_rdf.eligible > 0,
                   atom_rdf_edges_nm=ATOM_EDGES, com_rdf_edges_nm=COM_EDGES, q_nm_inv=Q,
                   dihedral_edges_deg=TORSION_EDGES, n_dihedral_bonds=len(self.torsion_ids),
                   subchain_lengths=np.array(SPANS), subchain_Ree_edges_nm=REE_EDGES,
                   subchain_counts=np.array([len(s) for s in self.spans]),
                   relaxation_fields=('Cee', 'RMS_delta_length_nm', 'RMS_delta_length_over_Rrms'),
                   relaxation_lag_ps=np.arange(out['repeat_bond_ACF'].shape[-1])*self.cfg.STRUCTURE_STRIDE_PS,
                   ffv_probe_radius_nm=self.cfg.FFV_PROBE_NM,
                   ffv_unsupported_atomic_numbers=self.unsupported_ffv,
                   rdf_mapping=self.center_mapping)
        return out
