"""Six default observables, reusing the m2.8 mapping, windows and numerical kernels."""
import csv
import json

import networkx as nx
import numpy as np

import m27_config as cfg
from trajectory_m28 import stream_window, TEMPERATURES
from PyKernel_261123_m2_7 import dynamics_config
from PyKernel_261123_m2_7.chain_trimer_mapping import chain_trimer_mapping
from PyKernel_261123_m2_7.conformation import AMU_NM3_TO_G_CM3, Q
from PyKernel_261123_m2_7.dynamics import atomic_fsq_dual, lag_frames
from PyKernel_261123_m2_7.free_volume import BONDI_NM, ffv_frame
from PyKernel_261123_m2_7.rdf import AtomicRDF, ATOM_EDGES
from PyKernel_261123_m2_7.Rg_Ree import center_of_mass
from PyKernel_261123_m2_7.strfac import StructureFactor
from PyKernel_261123_m2_7.whole_chain import chain_tree, restore_chain


class Structure:
    cfg = cfg

    def __init__(self, topology, physical, virtual, device, threads):
        self.device, self.threads = device, threads
        self.numbers = physical["numbers"]
        missing = set(self.numbers) - BONDI_NM.keys()
        if missing:
            raise ValueError(f"Missing FFV radii for atomic numbers {sorted(missing)}")
        self.chain = physical["chain"]
        self.mass = topology.atoms.masses
        self.chain_mass = np.bincount(self.chain, weights=self.mass)
        graph = nx.Graph(topology.bonds.indices.tolist())
        self.tree = chain_tree(graph, self.chain)
        centers = virtual["source_atom"][(virtual["inter"] >= 0) & (virtual["numbers"] > 1)]
        self.elements, groups = np.unique(self.numbers[centers], return_inverse=True)
        self.rdf = AtomicRDF(graph, physical, centers, groups, len(self.elements), device is not None)

    def window_from_frames(self, samples, nframes, filename, timing):
        boxes = np.empty((nframes, 3))
        heavy = np.empty((nframes, len(self.rdf.heavy), 3))
        rg, ffv = [], []
        for i, (_, positions, dims) in enumerate(samples):
            boxes[i] = box = dims[:3].astype(float)
            raw = positions.astype(float)
            xyz = restore_chain(raw, box, *self.tree)
            center = center_of_mass(xyz, self.chain, self.mass, self.chain_mass)
            r2 = np.sum((xyz - center[self.chain])**2, axis=1)
            rg.append(np.sqrt(np.bincount(self.chain, self.mass * r2) / self.chain_mass).mean())
            heavy[i] = np.mod(raw[self.rdf.heavy], box)
            if i % round(cfg.FFV_STRIDE_PS / cfg.STRUCTURE_STRIDE_PS) == 0:
                ffv.append(ffv_frame(np.mod(raw, box), self.numbers, box, cfg.FFV_PROBE_NM,
                                     cfg.FFV_SOBOL_POWER, 1061 + len(ffv), self.threads))
        volumes = boxes.prod(axis=1)
        density = self.mass.sum() * AMU_NM3_TO_G_CM3 / volumes
        rdf = self.rdf.window(heavy, boxes, volumes)[0]
        values, counts = StructureFactor(Q, cfg.SQ_MESH_NM, self.device).window(heavy, boxes, self.threads)
        valid = (counts > 0).sum(axis=0)
        sq = np.divide(values.sum(axis=0), valid, where=valid > 0, out=np.full_like(Q, np.nan))
        return dict(density_g_cm3=density.mean(), Rg_nm=np.mean(rg), FFV_percent=100*np.mean(ffv),
                    rdf_center_Z=self.elements, rdf_edges_nm=ATOM_EDGES, rdf=rdf,
                    sq_q_nm_inv=Q, sq=sq, sq_frames=valid)


def six_properties(name, topology, job, out, args, signature):
    physical = job["physical"]
    virtual = chain_trimer_mapping(physical, topology.bonds.indices)[0]
    _, repeat = np.unique(np.column_stack((virtual["chain"], virtual["repeat"])),
                          axis=0, return_inverse=True)
    repeat = repeat.ravel()
    device = "cuda:0" if args.backend == "cuda" else None
    structure = Structure(topology, physical, virtual, device, args.threads)
    rows = []
    scratch = job["run"]
    for temp, (origin, part) in job["holds"].items():
        cache = scratch / "coords.npy"
        coords, times, box, _, dt, data = stream_window(
            part, origin, cache, topology, physical, virtual["source_atom"], structure, {})
        del coords
        lags = lag_frames(dynamics_config.OUTPUT_LAGS_PS, dt, len(times))
        fq, counts, *_ = atomic_fsq_dual(cache, len(times), virtual, repeat, int(repeat.max()+1),
                                        np.array([8.]), box, lags, args.threads, cuda_device=device)
        keep = counts > 0
        data.update(fq_q_nm_inv=8., time_ps=lags * dt,
                    Fq=np.average(fq[keep, 0], axis=0, weights=counts[keep]))
        if not all(np.isfinite(v).all() for k, v in data.items() if k != "sq"):
            raise ValueError(f"Invalid properties at {temp} K")
        if not np.isfinite(data["sq"][data["sq_frames"] > 0]).all():
            raise ValueError(f"Invalid sampled S(q) at {temp} K")
        np.savez_compressed(scratch / f"{temp}K.npz", **data)
        rows.append([name, temp, data["density_g_cm3"], data["Rg_nm"], data["FFV_percent"]])
        cache.unlink()
    with (scratch / "properties.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["mol_id", "temperature_K", "density_g_cm3", "Rg_nm", "FFV_percent"])
        writer.writerows(rows)
    marker = out / "complete.json"
    marker.unlink(missing_ok=True)
    for filename in ["properties.csv", *(f"{t}K.npz" for t in TEMPERATURES)]:
        (scratch / filename).replace(out / filename)
    summary = dict(mol_id=name, profile="standard", backend=args.backend, source_signature=signature,
                   source_windows=job["metadata"]["windows"], temperature_K=TEMPERATURES,
                   properties=["density", "Rg", "FFV", "RDF", "Sq", "Fq"], fq_q_nm_inv=8)
    tmp = scratch / "complete.json"
    tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    tmp.replace(marker)
