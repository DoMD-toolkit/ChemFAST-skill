#!/usr/bin/env python3
"""Compute missing dynamics using the original chain-trimer analysis."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
import pickle
from pathlib import Path
from time import perf_counter

from . import dynamics_config as cfg

os.environ['NUMBA_NUM_THREADS'] = str(cfg.THREADS_PER_WORKER)
os.environ['OMP_NUM_THREADS'] = str(cfg.THREADS_PER_WORKER)
os.environ['OPENBLAS_NUM_THREADS'] = str(cfg.THREADS_PER_WORKER)

import MDAnalysis as mda
import numpy as np
from rdkit import Chem

from .completion import STAGES, check_stage
from .mapping_core import aggregate_pearson, build_mapping, load_meta
from .msd import msd_calc_fft, msd_per_particle_fft, msd_per_particle_fft_torch
from .structure import build_structure
from .template_selection import select_template_repeats
from .dynamics import (
    atomic_fsq_dual, atomic_fsq_graph, lag_frames, read_window, repeat_centers, resolve_cuda_device,
)
from .chain_trimer_mapping import chain_trimer_mapping, write_chain_trimer_mapping


def write_pickle(path, value):
    pending = path.with_suffix('.pkl.tmp')
    with pending.open('wb') as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
    pending.replace(path)


def atom_msd_curves_dual(coords, virtual, centers, repeat_keys, lags, chunk_size=256, cuda_device=None):
    """Single-pass heavy-atom FFT MSD simultaneously aggregated by graph node and by physical repeat."""
    center_of = {tuple(key): i for i, key in enumerate(repeat_keys)}
    selected = np.flatnonzero(virtual['numbers'] > 1)
    node_ids = np.asarray(virtual['inter'][selected], dtype=np.int64)
    rep_ids = np.asarray([center_of[int(c), int(r)]
                          for c, r in zip(virtual['chain'][selected], virtual['repeat'][selected])],
                         dtype=np.int64)
    n_nodes = int(virtual['n_inter'])
    n_reps = len(repeat_keys)
    nl = len(lags)
    node_abs = np.zeros((n_nodes, nl), dtype=np.float64)
    node_rel = np.zeros((n_nodes, nl), dtype=np.float64)
    rep_abs = np.zeros((n_reps, nl), dtype=np.float64)
    rep_rel = np.zeros((n_reps, nl), dtype=np.float64)
    for start in range(0, len(selected), chunk_size):
        end = min(start + chunk_size, len(selected))
        ids = selected[start:end]
        nids = node_ids[start:end]
        rids = rep_ids[start:end]
        pos = np.asarray(coords[:, ids, :], dtype=np.float64)
        if cuda_device is not None:
            m_abs = msd_per_particle_fft_torch(pos, device=cuda_device)[lags].T
            m_rel = msd_per_particle_fft_torch(pos - centers[:, rids, :], device=cuda_device)[lags].T
        else:
            m_abs = msd_per_particle_fft(pos)[lags].T  # (chunk, nl)
            m_rel = msd_per_particle_fft(pos - centers[:, rids, :])[lags].T
        np.add.at(node_abs, nids, m_abs)
        np.add.at(node_rel, nids, m_rel)
        np.add.at(rep_abs, rids, m_abs)
        np.add.at(rep_rel, rids, m_rel)
    node_counts = np.bincount(node_ids, minlength=n_nodes).astype(np.float64)
    rep_counts = np.bincount(rep_ids, minlength=n_reps).astype(np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        node_abs /= node_counts[:, None]
        node_rel /= node_counts[:, None]
        rep_abs /= rep_counts[:, None]
        rep_rel /= rep_counts[:, None]
    return node_abs, node_rel, rep_abs, rep_rel


def align_trimer_cij_pair(results, pairs, keys):
    """Assemble undiluted trimer Cij_pair from Cij_by_offset using role-aligned Delta_r.

    - Same role (first-first, internal-internal, last-last): repeat_offset == 0
    - Adjacent roles (first-internal, internal-last): repeat_offset == +1 (or -1 if reversed)
    - End-to-end (first-last): exact within-chain end-to-end value (r['cij'], works for any chain length)
    """
    offsets = results[0]['offsets']
    offset_idx = {int(v): idx for idx, v in enumerate(offsets)}
    node_roles = [int(k[0]) for k in keys]
    cij_aligned, count_aligned = {}, {}
    for pair in pairs:
        i, j = pair
        ri, rj = node_roles[i], node_roles[j]
        if ri == rj:
            oi = offset_idx[0]
            cij_aligned[pair] = np.stack([r['cij_offset'][:, oi, i, j] for r in results])
            count_aligned[pair] = np.stack([r['offset_count'][:, oi, i, j] for r in results])
        elif abs(rj - ri) == 1:
            dr = 1 if rj > ri else -1
            oi = offset_idx[dr]
            cij_aligned[pair] = np.stack([r['cij_offset'][:, oi, i, j] for r in results])
            count_aligned[pair] = np.stack([r['offset_count'][:, oi, i, j] for r in results])
        else:
            # first (0) vs last (2): unique per chain, no multi-repeat dilution
            cij_aligned[pair] = np.stack([r['cij'][:, i, j] for r in results])
            count_aligned[pair] = np.stack([r['pair_count'][:, i, j] for r in results])
    return cij_aligned, count_aligned


def whole_chain_cij(coords, mapping, requested, dt, origin_stride_ps, min_origins):
    """Original Pearson kernel, retaining the physical repeat separation."""
    selected = np.flatnonzero(mapping['numbers'] > 1)
    lags = lag_frames(requested, dt, len(coords), allow_zero=False)
    stride = max(1, int(round(origin_stride_ps / dt)))
    values, counts, by_offset, offset_counts, origins_used = [], [], [], [], []
    for lag in lags:
        origins = np.arange(0, len(coords) - lag, stride)
        dr = np.asarray(coords[origins + lag][:, selected], dtype=np.float64) - coords[origins][:, selected]
        amplitudes = np.linalg.norm(dr, axis=-1)
        result = aggregate_pearson(amplitudes, mapping['chain'][selected],
                                   mapping['repeat'][selected], mapping['inter'][selected],
                                   len(mapping['nrepeat']), int(mapping['nrepeat'].max()),
                                   mapping['n_inter'], min_origins)
        values.append(result['Cij_intrachain'])
        counts.append(result['pair_count_intrachain'])
        by_offset.append(result['Cij_by_offset'])
        offset_counts.append(result['pair_count_by_offset'])
        origins_used.append(len(origins))
    return (np.asarray(values), np.asarray(counts), np.asarray(by_offset),
            np.asarray(offset_counts), result['repeat_offsets'], np.asarray(origins_used))


def monomer_com_dynamics(centers, roles, q_values, box, lags, q_vectors_list=None, cuda_device=None, cuda_q_chunk=64):
    """Use the original scattering and MSD kernels, retaining each real repeat."""
    from .in_sca import build_q_vectors, incoherrent_scattering, incoherrent_scattering_torch

    per_fq, pooled_fq, role_fq = [], [], []
    for qi, q in enumerate(q_values):
        q_vecs = (q_vectors_list[qi] if q_vectors_list is not None
                  else build_q_vectors(float(q), np.full(3, 2 * np.pi / box), rtol=1e-2))
        if cuda_device is not None:
            corr, _ = incoherrent_scattering_torch(centers, q_vecs, device=cuda_device, q_chunk=int(cuda_q_chunk))
        else:
            corr, _ = incoherrent_scattering(centers, q_vectors=q_vecs)
        with np.errstate(divide='ignore', invalid='ignore'):
            per_fq.append((np.abs(corr[lags] / corr[0])).T)
            pooled = np.abs(np.mean(corr, axis=1))
            pooled_fq.append(pooled[lags] / pooled[0])
            role_fq.append([np.abs(np.mean(corr[:, roles == role], axis=1))[lags] /
                            np.abs(np.mean(corr[0, roles == role])) for role in range(3)])
    if cuda_device is not None:
        per_msd = msd_per_particle_fft_torch(centers, device=cuda_device)[lags].T
    else:
        per_msd = msd_per_particle_fft(centers)[lags].T
    role_msd = np.stack([per_msd[roles == role].mean(axis=0) for role in range(3)])
    return (np.stack(per_fq, axis=1).astype(np.float32), per_msd,
            np.asarray(pooled_fq, dtype=np.float32), per_msd.mean(axis=0),
            np.asarray(role_fq, dtype=np.float32).transpose(1, 0, 2), role_msd)


def analyze(system, map_only=False, case=None):
    name = Path(system).name
    if case is None:
        system_id = int(name.removeprefix('ml_pi_'))
        run = cfg.ROOT / name / cfg.RUN_SUBDIR
        out = cfg.OUTPUT_ROOT / name
        record = load_meta(cfg.METADATA_FILE, system_id)
        files = [cfg.METADATA_FILE]
    else:
        system_id = name
        run, out = case['run'], case['out']
        record = case['metadata']
        files = case['source_files']
    out.mkdir(parents=True, exist_ok=True)

    if case is None and not map_only:
        completed = check_stage(run, STAGES[cfg.SOURCE_STAGE])
        if completed['status'] != 'done':
            raise ValueError(f'{name}: {cfg.SOURCE_STAGE} is not complete: {completed["reason"]}')

    tpr = run / cfg.TOPOLOGY_FILE if case is None else case['tpr']
    streamed = case is not None and 'holds' in case
    mapping_started = perf_counter()
    physical = (build_mapping(tpr, run / cfg.MAPPING_GRO_FILE, record, out, cfg.TRIM_ENDS)
                if case is None else case['physical'])
    physical['report']['molecule_index'] = system_id
    topology = mda.Universe(str(tpr))
    try:
        if case is None:
            select_template_repeats(physical, topology.bonds.indices, out)
        virtual, mol, keys, labels, edges, rows, selection, physical_edges = chain_trimer_mapping(
            physical, topology.bonds.indices)
    finally:
        del topology
    structure, dij = build_structure(mol)
    for node, ((position, inter), (_, _, before, after)) in enumerate(zip(keys, labels)):
        structure['atomic_graph'].nodes[node].update(
            repeat_position=position, role=selection['roles'][position],
            original_M_inter_index=inter, previous_repeat_bonds=before,
            next_repeat_bonds=after)
    write_chain_trimer_mapping(out, keys, labels, edges, rows, selection, physical_edges)
    (out / 'trimer_selection.json').write_text(json.dumps(selection, indent=2), encoding='utf-8')
    (out / 'mapping_report.json').write_text(
        json.dumps(physical['report'], indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'{name}: {selection["n_selected_repeats"]}/{selection["n_physical_repeats"]} physical repeats mapped '
          f'from {selection["n_physical_chains"]} chains to {len(keys)} graph nodes', flush=True)
    if selection['n_internal_bond_patterns'] > 1:
        print(f'{name}: {selection["n_internal_bond_patterns"]} internal bond patterns; '
              'see actual_unit_bonds.csv for physical connectivity', flush=True)
    if map_only:
        return
    structures, window_timings = [], {}
    if streamed:
        import m27_config as structure_cfg
        from trajectory_m28 import stream_window
        from .conformation import Conformation

        topology = mda.Universe(str(tpr), convert_units=False)
        conformation = Conformation(
            topology, physical, {'structure_graph': structure, 'mapping': virtual},
            structure_cfg, use_cuda=cfg.USE_CUDA)
    mapping_s = perf_counter() - mapping_started

    source = virtual['source_atom']
    physical_repeat_keys = sorted(set(zip(virtual['chain'], virtual['repeat'])))
    repeat_of = {tuple(map(int, key)): index
                 for index, key in enumerate(physical_repeat_keys)}
    monomer_mapping = {**virtual,
                       'inter': np.asarray([
                           repeat_of[int(c), int(r)] if z > 1 else -1
                           for c, r, z in zip(virtual['chain'], virtual['repeat'],
                                              virtual['numbers'])], dtype=np.int32),
                       'n_inter': len(physical_repeat_keys)}
    signature_data = {
        'mapping': ('template-matched repeats' if case is None else 'H–(C)8–T PSMILES mapping'),
        'metadata': record,
        'settings': {
            'source_stage': cfg.SOURCE_STAGE if case is None else 'production_holds',
            'trajectory_files': cfg.TRAJECTORIES if case is None else record['windows'],
            'q': cfg.Q_VALUES.tolist(),
            'fsq_lags': cfg.OUTPUT_LAGS_PS.tolist(),
            'cij_lags': cfg.CIJ_LAGS_PS.tolist(),
            'cij_stride_ps': cfg.CIJ_ORIGIN_STRIDE_PS,
            'min_origins': cfg.MIN_ORIGINS,
            'trim_ends': cfg.TRIM_ENDS,
            'unwrapped': cfg.TRAJECTORY_ALREADY_UNWRAPPED,
        },
        'files': {str(path): (path.stat().st_size, path.stat().st_mtime_ns)
                  for path in (files + [tpr] + ([run / cfg.MAPPING_GRO_FILE,
                                    *(run / info[0] for info in cfg.TRAJECTORIES.values())]
                                    if case is None else []))},
        'scripts': {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in (Path(__file__).with_name(module + '.py') for module in (
                        'compute_dynamics', 'chain_trimer_mapping', 'dynamics_config', 'completion',
                              'dynamics', 'in_sca', 'mapping_core', 'msd', 'structure',
                              'template_selection', 'mapping_m28'))},
    }
    signature = hashlib.sha256(json.dumps(signature_data, sort_keys=True).encode()).hexdigest()
    data_file = out / 'data.pkl'
    if data_file.exists() and not cfg.OVERWRITE:
        saved = json.loads((out / 'meta.json').read_text())
        if saved['input_signature'] != signature:
            raise ValueError('Saved result has different inputs or code. Enable OVERWRITE to recalculate.')
        print(f'Already analyzed: {data_file}', flush=True)
        return

    cuda_device = resolve_cuda_device(getattr(cfg, 'USE_CUDA', False),
                                      getattr(cfg, 'CUDA_DEVICE', 'cuda:0'))
    cuda_atom_chunk = getattr(cfg, 'CUDA_ATOM_CHUNK', 128)
    cuda_q_chunk = getattr(cfg, 'CUDA_Q_CHUNK', 64)
    if cuda_device is not None:
        print(f'{name}: using PyTorch CUDA backend ({cuda_device}, atom_chunk={cuda_atom_chunk}, q_chunk={cuda_q_chunk})', flush=True)
    results = []
    pool = (ProcessPoolExecutor(max_workers=cfg.FFT_WORKERS, mp_context=mp.get_context('spawn'))
            if (cuda_device is None and cfg.FFT_WORKERS > 1) else None)
    try:
        for temperature, (filename, start, stop) in cfg.TRAJECTORIES.items():
            timing = {}
            window_started = perf_counter()

            def measure(key, method, *args, **kwargs):
                stage_started = perf_counter()
                value = method(*args, **kwargs)
                timing[key] = perf_counter() - stage_started
                return value

            checkpoint = out / f'.temperature_{temperature}.pkl'
            if not streamed and checkpoint.exists() and not cfg.OVERWRITE:
                with checkpoint.open('rb') as stream:
                    saved = pickle.load(stream)
                if saved['input_signature'] != signature:
                    raise ValueError(f'{temperature} K checkpoint has different inputs or code')
                results.append(saved['result'])
                continue

            virtual_cache = out / f'.trimer_{temperature}.npy'
            virtual_coordinates = None
            try:
                if streamed:
                    origin, part = case['holds'][temperature]
                    virtual_coordinates, times, box, masses_selected, dt, structure_window = stream_window(
                        part, origin, virtual_cache, topology, physical, source, conformation, timing)
                    structures.append(structure_window)
                else:
                    virtual_coordinates, times, box, masses_selected, dt = read_window(
                        tpr, run / filename, start, stop,
                        virtual_cache, physical['names'], cfg.TRAJECTORY_ALREADY_UNWRAPPED,
                        select_indices=source)
                used = len(times)
                lags = lag_frames(cfg.OUTPUT_LAGS_PS, dt, used)
                atomic, counts, monomer_atomic, monomer_atom_counts, q_vectors = measure('atomic_fsq_s', atomic_fsq_dual,
                    virtual_cache, used, virtual, monomer_mapping['inter'],
                    monomer_mapping['n_inter'], cfg.Q_VALUES, box, lags,
                    cfg.FFT_WORKERS, pool=pool,
                    cuda_device=cuda_device, cuda_atom_chunk=cuda_atom_chunk,
                    cuda_q_chunk=cuda_q_chunk)
                cij, pair_count, cij_offset, offset_count, offsets, origins = measure('cij_s', whole_chain_cij,
                    virtual_coordinates[:used], virtual, cfg.CIJ_LAGS_PS, dt,
                    cfg.CIJ_ORIGIN_STRIDE_PS, cfg.MIN_ORIGINS)
                centers, repeat_keys = measure('dynamics_com_s', repeat_centers,
                    virtual_coordinates[:used], virtual, masses_selected)
                roles = np.asarray([0 if r == 0 else 2 if r == virtual['nrepeat'][c] - 1 else 1
                                    for c, r in repeat_keys])
                per_fq, per_msd, fq, msd, role_fq, role_msd = measure('com_dynamics_s', monomer_com_dynamics,
                    centers, roles, cfg.Q_VALUES, box, lags, q_vectors_list=q_vectors,
                    cuda_device=cuda_device, cuda_q_chunk=cuda_q_chunk)
                atom_msd, atom_msd_local, monomer_atomic_msd, monomer_atomic_msd_local = (
                    measure('atomic_msd_s', atom_msd_curves_dual, virtual_coordinates[:used], virtual, centers, repeat_keys,
                                         lags, cuda_device=cuda_device))
                result = {
                    'atomic': atomic, 'counts': counts, 'cij': cij,
                    'monomer_atomic': monomer_atomic,
                    'monomer_atom_counts': monomer_atom_counts,
                    'monomer_atomic_msd': monomer_atomic_msd,
                    'monomer_atomic_msd_local': monomer_atomic_msd_local,
                    'cij_offset': cij_offset, 'offset_count': offset_count, 'offsets': offsets,
                    'pair_count': pair_count, 'com_fsq': fq, 'com_msd': msd,
                    'per_repeat_fsq': per_fq, 'per_repeat_msd': per_msd,
                    'role_fsq': role_fq, 'role_msd': role_msd,
                    'atom_msd': atom_msd, 'atom_msd_local': atom_msd_local,
                    'lag_fsq': lags * dt,
                    'lag_cij': lag_frames(cfg.CIJ_LAGS_PS, dt, used, False) * dt,
                    'q_vectors': q_vectors,
                    'window': {'temperature_K': temperature, 'trajectory': filename,
                               'start_ps': float(times[0]), 'stop_ps': float(times[-1]),
                               'n_frames': used, 'frame_dt_ps': dt,
                               'n_origins_cij': origins.tolist(),
                               'n_physical_repeats': len(centers),
                               'physical_repeat_keys': [list(map(int, key)) for key in repeat_keys]},
                }
                if not streamed:
                    write_pickle(checkpoint, {'input_signature': signature, 'result': result})
                results.append(result)
            finally:
                del virtual_coordinates
                virtual_cache.unlink(missing_ok=True)
            if streamed:
                timing['wall_s'] = perf_counter() - window_started
                window_timings[temperature] = timing
                print(f'{name} {temperature} K: timing {json.dumps(timing)}', flush=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    for value in results[1:]:
        if not np.allclose(value['lag_fsq'], results[0]['lag_fsq'], rtol=0, atol=0.002):
            raise ValueError('Fsq time axes differ between temperatures')
        if not np.allclose(value['lag_cij'], results[0]['lag_cij'], rtol=0, atol=0.002):
            raise ValueError('Cij time axes differ between temperatures')
        if not np.array_equal(value['offsets'], results[0]['offsets']):
            raise ValueError('Physical repeat offset axes differ between temperatures')
    pairs = list(dij)
    cij_pair, pair_count = align_trimer_cij_pair(results, pairs, keys)
    cij_pair_pooled = {pair: np.stack([r['cij'][:, pair[0], pair[1]] for r in results])
                       for pair in pairs}
    pair_count_pooled = {pair: np.stack([r['pair_count'][:, pair[0], pair[1]] for r in results])
                         for pair in pairs}
    com_fsq = np.stack([r['com_fsq'] for r in results])
    com_msd = np.stack([r['com_msd'] for r in results])
    temperatures = np.asarray(list(cfg.TRAJECTORIES))
    metadata = {
        'analysis_version': 'm2.6' if case is None else 'm2.8',
        'kernel_source_version': 'm2.2',
        'input_signature': signature,
        'trimer_selection': selection,
        'windows': [r['window'] for r in results],
        'reference_frame': 'simulation', 'coordinate_unit': 'nm', 'time_unit': 'ps',
        'Cij_definition': 'role-aligned undiluted trimer Cij_pair (same-role dr=0, '
                          'adjacent-role dr=+1, first-last end-to-end) built from '
                          'per-actual-atom-pair displacement-magnitude Pearson within physical chains; '
                          'raw intrachain pooled values preserved in Cij_pair_intrachain_pooled',
         'COM_definition': 'mass-weighted physical repeat COM including H; '
                          'pooled, by graph role, and for each real repeat',
        'atomic_MSD_definition': 'original FFT MSD on each mapped heavy-atom node; '
                                  'absolute and relative to its own physical repeat COM',
         'per_repeat_atomic_definition': 'individual retained repeat averaged over its '
                                        'heavy atoms, without pooling different repeats',
        'Fsq_algorithm': 'original m2.2 in_sca.py, directions summed before FFT',
        'graph_distance': 'schematic three-role graph; use signed repeat offset for '
                          'physical along-chain pair separation',
         'graph_topology': 'actual repeat connectivity; only consecutive retained repeats have interrepeat links',
        'n_atoms': len(keys), 'n_pairs': len(pairs),
    }
    data = {
        'system_id': system_id,
        'smiles': Chem.MolToSmiles(mol, isomericSmiles=True),
        'structure_graph': structure,
        'dynamics': {
            'temperature_K': temperatures, 'q_nm_inv': cfg.Q_VALUES.copy(),
            'atomic_Fsq_graph': [atomic_fsq_graph(structure['atomic_graph'], r['atomic'],
                                  r['counts'], t, cfg.Q_VALUES, r['lag_fsq'])
                                 for t, r in zip(temperatures, results)],
            'atomic_MSD': np.stack([r['atom_msd'] for r in results]),
            'atomic_MSD_relative_to_repeat_COM': np.stack(
                [r['atom_msd_local'] for r in results]),
            'per_repeat_atomic_Fsq': np.stack([r['monomer_atomic'] for r in results]),
            'per_repeat_atomic_count': results[0]['monomer_atom_counts'],
            'per_repeat_atomic_MSD': np.stack(
                [r['monomer_atomic_msd'] for r in results]),
            'per_repeat_atomic_MSD_relative_to_COM': np.stack(
                [r['monomer_atomic_msd_local'] for r in results]),
            'Cij_pair': cij_pair,
            'Cij_mask': {pair: np.isfinite(values) for pair, values in cij_pair.items()},
            'Cij_pair_count': pair_count,
            'Cij_pair_intrachain_pooled': cij_pair_pooled,
            'Cij_pair_count_intrachain_pooled': pair_count_pooled,
            'Cij_by_repeat_offset': np.stack([r['cij_offset'] for r in results]),
            'Cij_count_by_repeat_offset': np.stack([r['offset_count'] for r in results]),
            'repeat_offsets': results[0]['offsets'],
            'dij_pair': dij,
            'msd': com_msd, 'Fsq': com_fsq,
            'role_msd': np.stack([r['role_msd'] for r in results]),
            'role_Fsq': np.stack([r['role_fsq'] for r in results]),
            'per_repeat_msd': np.stack([r['per_repeat_msd'] for r in results]),
            'per_repeat_Fsq': np.stack([r['per_repeat_fsq'] for r in results]),
            'physical_repeat_keys': np.asarray(results[0]['window']['physical_repeat_keys']),
            'msd_mask': np.isfinite(com_msd), 'Fsq_mask': np.isfinite(com_fsq),
            'lag_atomic_Fsq_ps': results[0]['lag_fsq'],
            'lag_Cij_ps': results[0]['lag_cij'],
            'lag_msd_ps': results[0]['lag_fsq'],
            'lag_Fsq_ps': results[0]['lag_fsq'],
            'q_vectors_nm_inv': [r['q_vectors'] for r in results],
        },
        'mapping': {**virtual, 'monomer_mol': mol,
                    'atom_orig_idx': np.arange(len(keys)),
                    'graph_node_to_M_inter': np.asarray(keys, dtype=np.int32),
                    'physical_edges': physical_edges,
                    'original_mapping_report': physical['report'],
                    'trimer_selection': selection},
        'meta': metadata,
    }
    if case is not None:
        data['psmiles'] = record['psmiles']
    for graph, result in zip(data['dynamics']['atomic_Fsq_graph'], results):
        for node in graph:
            graph.nodes[node]['MSD'] = result['atom_msd'][node]
            graph.nodes[node]['MSD_relative_to_repeat_COM'] = result['atom_msd_local'][node]
    if streamed:
        data['conformation'] = conformation.combine_windows(structures, cfg.TRAJECTORIES)
        data['meta']['analysis_timing'] = {'mapping_s': mapping_s, 'temperature_s': window_timings}
        return data
    write_pickle(data_file, data)
    (out / 'meta.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    for temperature in cfg.TRAJECTORIES:
        (out / f'.temperature_{temperature}.pkl').unlink(missing_ok=True)
    print(f'Saved {data_file}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path, help='pi2 containing ml_pi_*')
    parser.add_argument('--system', required=True)
    args = parser.parse_args()
    cfg.ROOT = args.root.resolve()
    cfg.METADATA_FILE = cfg.ROOT / '1100pi_data.pkl'
    cfg.OUTPUT_ROOT = cfg.ROOT / 'Analysis_m26'
    analyze(args.system)


if __name__ == '__main__':
    main()
