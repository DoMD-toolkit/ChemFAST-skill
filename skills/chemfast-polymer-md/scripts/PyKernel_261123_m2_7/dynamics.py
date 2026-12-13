"""Trajectory I/O and direct calls to the preserved FFT / Pearson kernels."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import numpy as np
import networkx as nx
import MDAnalysis as mda
from .mapping_core import aggregate_pearson
from .msd import msd_calc_fft


def read_window(tpr, trajectory, start, stop, cache, atom_names,
                already_unwrapped=True, select_indices=None):
    u = mda.Universe(str(tpr),str(trajectory),convert_units=False)
    if not np.array_equal(u.atoms.names,atom_names):
        raise ValueError('Trajectory topology does not match mapping atom order')
    unwrap = None
    if not already_unwrapped:
        from MDAnalysis.transformations.nojump import NoJump
        unwrap = NoJump()
    sel = None if select_indices is None else np.asarray(select_indices, dtype=np.intp)
    n_out = len(u.atoms) if sel is None else len(sel)
    # File-backed coordinates let workers read the same data without copying the window.
    first_time = float(u.trajectory[0].time)
    saved_dt = float(u.trajectory[1].time) - first_time
    capacity = min(len(u.trajectory), int(np.ceil((stop-start)/saved_dt))+16)
    coords = np.lib.format.open_memmap(cache,mode='w+',dtype=np.float32,
                                      shape=(capacity,n_out,3))
    times,boxes = [],[]
    masses = np.asarray(u.atoms.masses,dtype=np.float64)
    if sel is not None:
        masses = masses[sel]
    try:
        for ts in u.trajectory:
            if unwrap is not None:
                unwrap(ts)
            if ts.time < start-0.002:
                continue
            if ts.time > stop+0.002:
                break
            if len(times) >= capacity:
                raise ValueError('Unexpected time spacing exceeds the selected-window cache capacity')
            coords[len(times)] = ts.positions if sel is None else ts.positions[sel]
            times.append(float(ts.time))
            boxes.append(float(np.mean(ts.dimensions[:3])))
    finally:
        u.trajectory.close()
    coords.flush()
    times = np.asarray(times)
    if len(times)<2 or abs(times[0]-start)>0.002 or abs(times[-1]-stop)>0.002:
        raise ValueError(f'Incomplete trajectory window: requested {start:g}..{stop:g} ps; '
                         f'found {times[0] if len(times) else None}..{times[-1] if len(times) else None}')
    dt = float((times[-1]-times[0])/(len(times)-1))
    if not np.allclose(np.diff(times),dt,rtol=0.003,atol=0.001):
        raise ValueError('Window has missing frames or irregular time spacing')
    return coords,times,float(np.mean(boxes)),masses,dt


def lag_frames(requested,dt,nframes,allow_zero=True):
    requested = np.asarray(requested,dtype=float)
    frames = np.rint(requested/dt).astype(int)
    if (np.any(frames < (0 if allow_zero else 1)) or np.any(frames>=nframes)
            or len(set(frames)) != len(frames)
            or not np.allclose(frames*dt,requested,rtol=0,atol=max(0.002,0.005*dt))):
        raise ValueError(f'Requested lags are not distinct saved-frame multiples of {dt:g} ps')
    return frames


def _atomic_batch(cache,used,batch,q_values,box,lags):
    from .in_sca import incoherrent_scattering
    coords = np.load(cache,mmap_mode='r')
    dq = np.array([2*np.pi/box]*3)
    results = []
    for node,indices in batch:
        x = np.ascontiguousarray(coords[:used,indices,:],dtype=np.float64)
        curves,vectors = [],[]
        print(f'  atomic Fq: node={node}, atoms={len(indices)}',flush=True)
        for q in q_values:
            atom_corr,qs = incoherrent_scattering(x,float(q),dq,rtol=1e-2)
            # Identical outer aggregation and zero-lag normalization to in_sca.py.
            curve = np.abs(np.sum(atom_corr,axis=-1)/len(indices))
            with np.errstate(divide='ignore',invalid='ignore'):
                curve = curve/curve[0]
            curves.append(curve[lags])
            vectors.append(qs)
        results.append((node,np.asarray(curves,dtype=np.float32),vectors))
    return results


def atomic_fsq(cache,used,mapping,q_values,box,lags,workers):
    selected = mapping['kept'] & (mapping['numbers']>1)
    groups = [np.flatnonzero(selected & (mapping['inter']==i)) for i in range(mapping['n_inter'])]
    batches,loads = [[] for _ in range(workers)],[0]*workers
    for i in sorted(range(len(groups)),key=lambda i:-len(groups[i])):
        if len(groups[i]):
            slot = min(range(workers),key=loads.__getitem__)
            batches[slot].append((i,groups[i]));loads[slot]+=len(groups[i])
    fs = np.full((len(groups),len(q_values),len(lags)),np.nan,dtype=np.float32)
    vectors = None
    if workers==1:
        outputs = [_atomic_batch(cache,used,batches[0],q_values,box,lags)]
    else:
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
            futures = [pool.submit(_atomic_batch,str(cache),used,b,q_values,box,lags) for b in batches if b]
            outputs = [future.result() for future in futures]
    for batch in outputs:
        for i,curve,qs in batch:
            fs[i]=curve;vectors=qs
    return fs,np.array([len(g) for g in groups]),vectors



def resolve_cuda_device(use_cuda, device_str='cuda:0'):
    """Return validated torch CUDA device string, or None to fall back to CPU."""
    if not use_cuda:
        return None
    try:
        import torch
    except ImportError:
        print('  USE_CUDA=True but PyTorch is not installed; falling back to CPU.', flush=True)
        return None
    if not torch.cuda.is_available():
        print('  USE_CUDA=True but no CUDA GPU is available; falling back to CPU.', flush=True)
        return None
    dev = torch.device(device_str)
    if dev.type != 'cuda':
        return None
    idx = 0 if dev.index is None else dev.index
    if idx >= torch.cuda.device_count():
        print(f'  Requested {device_str} not found (count={torch.cuda.device_count()}); falling back to cuda:0.', flush=True)
        return 'cuda:0'
    return str(dev)


def _atomic_dual_chunk(cache, used, atom_ids, node_ids, repeat_ids, n_nodes, n_repeats,
                       q_vecs_list, lags):
    from .in_sca import incoherrent_scattering
    coords = np.load(cache, mmap_mode='r')
    x = np.ascontiguousarray(coords[:used, atom_ids, :], dtype=np.float64)
    nq, nl = len(q_vecs_list), len(lags)
    node_sum = np.zeros((n_nodes, nq, nl), dtype=np.complex128)
    node_sum0 = np.zeros((n_nodes, nq), dtype=np.complex128)
    rep_sum = np.zeros((n_repeats, nq, nl), dtype=np.complex128)
    rep_sum0 = np.zeros((n_repeats, nq), dtype=np.complex128)
    for qi, q_vecs in enumerate(q_vecs_list):
        atom_corr, _ = incoherrent_scattering(x, q_vectors=q_vecs)
        # atom_corr has shape (used, n_chunk_atoms); accumulate into both buckets simultaneously
        c_lags = atom_corr[lags].T  # (n_chunk_atoms, nl)
        c_zero = atom_corr[0]       # (n_chunk_atoms,)
        np.add.at(node_sum[:, qi, :], node_ids, c_lags)
        np.add.at(node_sum0[:, qi], node_ids, c_zero)
        np.add.at(rep_sum[:, qi, :], repeat_ids, c_lags)
        np.add.at(rep_sum0[:, qi], repeat_ids, c_zero)
    return node_sum, node_sum0, rep_sum, rep_sum0


def atomic_fsq_dual(cache, used, virtual, repeat_of_atom, n_repeats,
                    q_values, box, lags, workers, pool=None,
                    cuda_device=None, cuda_atom_chunk=128, cuda_q_chunk=64):
    """Single-pass heavy-atom Fsq simultaneously aggregated by graph node and by physical repeat."""
    from .in_sca import build_q_vectors, incoherrent_scattering_torch
    dq = np.array([2 * np.pi / box] * 3, dtype=np.float64)
    q_vecs_list = [build_q_vectors(float(q), dq, rtol=1e-2) for q in q_values]
    selected = np.flatnonzero(virtual['kept'] & (virtual['numbers'] > 1))
    node_all = np.asarray(virtual['inter'][selected], dtype=np.int64)
    rep_all = np.asarray(repeat_of_atom[selected], dtype=np.int64)
    n_nodes = int(virtual['n_inter'])
    node_counts = np.bincount(node_all, minlength=n_nodes)
    rep_counts = np.bincount(rep_all, minlength=n_repeats)

    nq, nl = len(q_values), len(lags)
    node_sum = np.zeros((n_nodes, nq, nl), dtype=np.complex128)
    node_sum0 = np.zeros((n_nodes, nq), dtype=np.complex128)
    rep_sum = np.zeros((n_repeats, nq, nl), dtype=np.complex128)
    rep_sum0 = np.zeros((n_repeats, nq), dtype=np.complex128)

    if cuda_device is not None:
        coords = np.load(cache, mmap_mode='r')
        for start in range(0, len(selected), max(1, int(cuda_atom_chunk))):
            end = min(start + max(1, int(cuda_atom_chunk)), len(selected))
            ids = selected[start:end]
            nids = node_all[start:end]
            rids = rep_all[start:end]
            x = np.ascontiguousarray(coords[:used, ids, :], dtype=np.float64)
            for qi, q_vecs in enumerate(q_vecs_list):
                atom_corr, _ = incoherrent_scattering_torch(
                    x, q_vecs, device=cuda_device, q_chunk=int(cuda_q_chunk))
                c_lags = atom_corr[lags].T
                c_zero = atom_corr[0]
                np.add.at(node_sum[:, qi, :], nids, c_lags)
                np.add.at(node_sum0[:, qi], nids, c_zero)
                np.add.at(rep_sum[:, qi, :], rids, c_lags)
                np.add.at(rep_sum0[:, qi], rids, c_zero)
    else:
        # Split heavy atoms into ~128-atom chunks (or >= workers chunks) to bound per-worker RAM & maximize parallelism
        n_chunks = max(workers, int(np.ceil(len(selected) / 128))) if len(selected) else 0
        splits = [s for s in np.array_split(np.arange(len(selected)), max(1, n_chunks)) if len(s)]
        tasks = [
            (str(cache), used, selected[s], node_all[s], rep_all[s], n_nodes, n_repeats, q_vecs_list, lags)
            for s in splits
        ]
        if workers == 1 and pool is None:
            outputs = [_atomic_dual_chunk(*t) for t in tasks]
        elif pool is not None:
            futures = [pool.submit(_atomic_dual_chunk, *t) for t in tasks]
            outputs = [f.result() for f in futures]
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as own_pool:
                futures = [own_pool.submit(_atomic_dual_chunk, *t) for t in tasks]
                outputs = [f.result() for f in futures]
        for ns, ns0, rs, rs0 in outputs:
            node_sum += ns
            node_sum0 += ns0
            rep_sum += rs
            rep_sum0 += rs0

    def finalize(csum, csum0, counts):
        out = np.full((len(counts), nq, nl), np.nan, dtype=np.float32)
        valid = counts > 0
        with np.errstate(divide='ignore', invalid='ignore'):
            num = np.abs(csum[valid] / counts[valid, None, None])
            den = np.abs(csum0[valid] / counts[valid, None])
            out[valid] = (num / den[:, :, None]).astype(np.float32)
        return out

    node_fsq = finalize(node_sum, node_sum0, node_counts)
    rep_fsq = finalize(rep_sum, rep_sum0, rep_counts)
    return node_fsq, node_counts, rep_fsq, rep_counts, q_vecs_list


def within_repeat_cij(coords,mapping,requested,dt,origin_stride_ps,min_origins):
    selected = np.flatnonzero(mapping['kept'] & (mapping['numbers']>1))
    lags = lag_frames(requested,dt,len(coords),allow_zero=False)
    stride = max(1,int(round(origin_stride_ps/dt)))
    matrices,counts,origins_used = [],[],[]
    for lag in lags:
        origins = np.arange(0,len(coords)-lag,stride)
        displacement = np.asarray(coords[origins+lag][:,selected],dtype=np.float64)-coords[origins][:,selected]
        amplitudes = np.linalg.norm(displacement,axis=-1)
        # Reuse the exact original per-actual-atom-pair Pearson implementation.
        result = aggregate_pearson(amplitudes,mapping['chain'][selected],mapping['repeat'][selected],
                                   mapping['inter'][selected],len(mapping['nrepeat']),
                                   int(mapping['nrepeat'].max()),mapping['n_inter'],min_origins)
        zero = int(np.flatnonzero(result['repeat_offsets']==0)[0])
        matrices.append(result['Cij_by_offset'][zero])
        counts.append(result['pair_count_by_offset'][zero])
        origins_used.append(len(origins))
    return np.asarray(matrices),np.asarray(counts),np.asarray(origins_used)


def repeat_centers(coords,mapping,masses):
    kept = np.flatnonzero(mapping['kept'])  # all retained actual atoms, including H
    keys = sorted(set(zip(mapping['chain'][kept],mapping['repeat'][kept])))
    centers = np.empty((len(coords),len(keys),3),dtype=np.float64)
    for r,(chain,repeat) in enumerate(keys):
        ids = kept[(mapping['chain'][kept]==chain)&(mapping['repeat'][kept]==repeat)]
        weights = masses[ids]/masses[ids].sum()
        centers[:,r] = np.einsum('tij,i->tj',coords[:,ids,:],weights)
    return centers,keys


def com_dynamics(centers,q_values,box,lags):
    from .in_sca import incoherrent_scattering
    curves=[]
    for q in q_values:
        corr,_ = incoherrent_scattering(centers,float(q),np.array([2*np.pi/box]*3),rtol=1e-2)
        curve = np.abs(np.sum(corr,axis=-1)/centers.shape[1])
        with np.errstate(divide='ignore',invalid='ignore'):
            curve=curve/curve[0]
        curves.append(curve[lags])
    # Preserve the supplied FFT MSD kernel; only select the requested output lags.
    msd=msd_calc_fft(centers)[lags]
    return np.asarray(curves,dtype=np.float32),np.asarray(msd,dtype=np.float64)


def atomic_fsq_graph(structure,fs,counts,temperature,q_values,lags):
    g=nx.Graph()
    for i,attrs in structure.nodes(data=True):
        g.add_node(i,Fsq=fs[i],mask=np.isfinite(fs[i]),atom_count=int(counts[i]),orig_idx=attrs['orig_idx'])
    g.add_edges_from(structure.edges)
    g.graph.update(temperature_K=temperature,q_nm_inv=np.asarray(q_values),lag_ps=np.asarray(lags))
    return g
