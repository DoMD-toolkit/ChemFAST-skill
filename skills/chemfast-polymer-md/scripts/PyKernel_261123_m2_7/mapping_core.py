#!/usr/bin/env python3
"""Map a linear A/B polyimide to metadata['M'] and average MD Pearson labels.

Coordinates and displacement amplitudes are in nm; trajectory times are in ps.
inter_index uses RDKit atom order in the ORIGINAL M SMILES, without canonicalizing.
Hydrogens use the additional indices from Chem.AddHs(M). See README.md.
"""

import argparse
import csv
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import MDAnalysis as mda
import numpy as np
from rdkit import Chem
from rdkit.Chem import Draw


class MetadataUnpickler(pickle.Unpickler):
    """The supplied metadata pickle contains only primitive Python objects."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"Metadata must contain plain objects, not {module}.{name}")


def load_meta(path, index):
    with open(path, "rb") as stream:
        data = MetadataUnpickler(stream).load()
    key = index if index in data else str(index)
    if key not in data:
        raise ValueError(f"Molecule {index} is absent from {path}")
    meta = data[key]
    for field in ("A", "B", "M"):
        if not isinstance(meta.get(field), str):
            raise ValueError(f"Molecule {index}: missing SMILES field {field}")
    return meta


def connectivity_mol(numbers, edges):
    """Element + connectivity only: TPR has connectivity but no chemical bond orders."""
    rw = Chem.RWMol()
    for number in numbers:
        atom = Chem.Atom(int(number))
        atom.SetNoImplicit(True)
        rw.AddAtom(atom)
    for i, j in edges:
        rw.AddBond(int(i), int(j), Chem.BondType.SINGLE)
    mol = rw.GetMol()
    mol.UpdatePropertyCache(strict=False)
    return mol


def rdkit_edges(mol):
    return [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]


def match_connectivity(actual_ids, numbers, adjacency, template, template_ids):
    """Return MD-index -> original-template-index matches, including automorphisms."""
    actual_ids = sorted(map(int, actual_ids))
    template_ids = sorted(map(int, template_ids))
    if len(actual_ids) != len(template_ids):
        return []
    actual_local = {idx: k for k, idx in enumerate(actual_ids)}
    target_edges = [(actual_local[i], actual_local[j]) for i in actual_ids
                    for j in adjacency[i] if j in actual_local and i < j]
    query_local = {idx: k for k, idx in enumerate(template_ids)}
    query_edges = [(query_local[i], query_local[j]) for i, j in rdkit_edges(template)
                   if i in query_local and j in query_local]
    if len(target_edges) != len(query_edges):
        return []
    target = connectivity_mol([numbers[i] for i in actual_ids], target_edges)
    query = connectivity_mol([template.GetAtomWithIdx(i).GetAtomicNum()
                              for i in template_ids], query_edges)
    hits = target.GetSubstructMatches(query, uniquify=False, maxMatches=10000)
    return [{actual_ids[hit[k]]: idx for k, idx in enumerate(template_ids)} for hit in hits]


def template_partition(template, reactant_a):
    """Find the retained A skeleton in M; the remaining atoms form the B skeleton."""
    target = connectivity_mol([a.GetAtomicNum() for a in template.GetAtoms()], rdkit_edges(template))
    query = connectivity_mol([a.GetAtomicNum() for a in reactant_a.GetAtoms()], rdkit_edges(reactant_a))
    hits = target.GetSubstructMatches(query, uniquify=False, maxMatches=10000)
    atom_sets = {frozenset(hit) for hit in hits}
    if len(atom_sets) != 1:
        raise ValueError(f"Cannot identify a unique retained A skeleton in M: {len(atom_sets)} candidates")
    a_ids = set(next(iter(atom_sets)))
    b_ids = set(range(template.GetNumAtoms())) - a_ids
    crossing = [(i, j) if i in a_ids else (j, i) for i, j in rdkit_edges(template)
                if (i in a_ids) != (j in a_ids)]
    if len(crossing) != 2 or len({i for i, _ in crossing}) != 1:
        raise ValueError("Expected the M template to contain one A-N imide connection (two C-N bonds)")
    # In chain interiors an anhydride O is deleted; its neighboring carbonyl C atoms
    # form bonds to an N in another A residue. Ether O must NEVER be deleted.
    removable = []
    for i in sorted(b_ids):
        atom = template.GetAtomWithIdx(i)
        neighbors = list(atom.GetNeighbors())
        if atom.GetAtomicNum() != 8 or len(neighbors) != 2:
            continue
        carbonyls = [a.GetAtomicNum() == 6 and any(
            b.GetBondType() == Chem.BondType.DOUBLE
            and b.GetOtherAtom(a).GetAtomicNum() == 8 for b in a.GetBonds()) for a in neighbors]
        if all(carbonyls):
            removable.append(i)
    return a_ids, b_ids, crossing, removable


def infer_numbers(masses):
    table = Chem.GetPeriodicTable()
    weights = np.array([table.GetAtomicWeight(z) for z in range(1, 119)])
    indices = np.abs(np.asarray(masses)[:, None] - weights).argmin(axis=1)
    error = np.abs(np.asarray(masses) - weights[indices])
    if np.any(error > 0.25):
        raise ValueError("Cannot infer elements from TPR masses; virtual sites/isotopic masses need an explicit mapping")
    return indices + 1


def linear_residue_order(residue_atoms, adjacency, resindices, resnames):
    ids = set(residue_atoms)
    graph = {r: set() for r in ids}
    for r, atoms in residue_atoms.items():
        for i in atoms:
            for j in adjacency[i]:
                other = int(resindices[j])
                if other != r and other in ids:
                    graph[r].add(other)
    ends = [r for r in ids if len(graph[r]) == 1]
    if len(ends) != 2 or any(len(neighbors) not in (1, 2) for neighbors in graph.values()):
        raise ValueError("Heavy-atom A/B residue graph is not a single linear chain")
    start = min(ends, key=lambda r: (resnames[r] != "B", min(residue_atoms[r])))
    order, previous, current = [], None, start
    while current is not None:
        order.append(current)
        following = graph[current] - ({previous} if previous is not None else set())
        previous, current = current, next(iter(following)) if following else None
    if len(order) != len(ids) or len(order) % 2:
        raise ValueError("Expected an even number of alternating A/B heavy-atom residues")
    if any(resnames[r] != ("B" if k % 2 == 0 else "A") for k, r in enumerate(order)):
        raise ValueError("Expected a B-A-B-A linear chain; residue names must identify A and B")
    return order


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_mapping(tpr, gro, meta, outdir, trim_ends=0):
    universe = mda.Universe(str(tpr), str(gro), convert_units=False)
    gro_universe = mda.Universe(str(gro), convert_units=False)
    if len(universe.atoms) != len(gro_universe.atoms) or not np.array_equal(
            universe.atoms.names, gro_universe.atoms.names):
        raise ValueError("GRO and TPR atom counts/names do not agree in trajectory order")
    template = Chem.MolFromSmiles(meta["M"])
    reactant_a = Chem.MolFromSmiles(meta["A"])
    if template is None or reactant_a is None:
        raise ValueError("Invalid M or A SMILES")
    template_h = Chem.AddHs(template)
    h_slots = {i: sorted(n.GetIdx() for n in template_h.GetAtomWithIdx(i).GetNeighbors()
                         if n.GetAtomicNum() == 1) for i in range(template.GetNumAtoms())}
    a_ids, b_ids, crossing, removable = template_partition(template, reactant_a)
    numbers = infer_numbers(universe.atoms.masses)
    natoms = len(numbers)
    adjacency = [[] for _ in range(natoms)]
    for i, j in universe.bonds.indices:
        adjacency[int(i)].append(int(j))
        adjacency[int(j)].append(int(i))
    resindices = universe.atoms.resindices
    resnames = {r.resindex: r.resname for r in universe.residues}
    inter = np.full(natoms, -1, dtype=np.int32)
    chain = np.full(natoms, -1, dtype=np.int32)
    repeat = np.full(natoms, -1, dtype=np.int32)
    nrepeat, unit_rows = [], []
    expected_n = crossing[0][0]
    b_anchor = {b for _, b in crossing}
    mapping_ambiguities = Counter()
    for c, fragment in enumerate(sorted(universe.atoms.fragments, key=lambda f: f.indices[0])):
        residues = defaultdict(list)
        for i in fragment.indices:
            if numbers[i] > 1:
                residues[int(resindices[i])].append(int(i))
        order = linear_residue_order(residues, adjacency, resindices, resnames)
        for left, right in zip(order[:-1], order[1:]):
            ra, rb = (left, right) if resnames[left] == "A" else (right, left)
            links = [(i, j) for i in residues[ra] for j in adjacency[i] if resindices[j] == rb]
            if (len(links) != 2 or len({i for i, _ in links}) != 1
                    or any(numbers[i] != 7 or numbers[j] != 6 for i, j in links)):
                raise ValueError(f"Residues {ra}/{rb}: expected two imide C-N bonds sharing one A nitrogen")
        nr = len(order) // 2
        if nr <= 2 * trim_ends:
            raise ValueError(f"Chain {c}: --trim-ends {trim_ends} leaves no repeat units")
        nrepeat.append(nr)
        # A skeleton is unchanged by imidization; cross-residue bonds are ignored here.
        for r in order[1::2]:
            matches = match_connectivity(residues[r], numbers, adjacency, template, a_ids)
            if not matches:
                raise ValueError(f"A residue {r}: no element/connectivity match to M")
            mapping_ambiguities[f"A:{len(matches)}"] += 1
            # Symmetric A ends can exchange NH2 and imide-N template positions.
            matches = [m for m in matches if all(
                sum(numbers[j] == 1 for j in adjacency[i]) <= len(h_slots[idx])
                for i, idx in m.items())]
            if not matches:
                raise ValueError(f"A residue {r}: no hydrogen-compatible mapping to M")
            chosen = min(matches, key=lambda m: tuple(m[i] for i in sorted(m)))
            for i, idx in chosen.items():
                inter[i] = idx
        for k, (rb, ra) in enumerate(zip(order[::2], order[1::2])):
            variants = [b_ids]
            if len(residues[rb]) == len(b_ids) - 1:
                variants = [b_ids - {deleted} for deleted in removable]
            candidates = []
            for variant in variants:
                candidates.extend(match_connectivity(residues[rb], numbers, adjacency, template, variant))
            if not candidates:
                raise ValueError(f"B residue {rb}: no intact/reacted-anhydride template match")
            # Orient the B template toward the A in the SAME chosen B-A repeat.
            # This is a deterministic convention even when chain connectivity is head/head.
            actual_b_anchor = {i for i in residues[rb] if any(resindices[j] == ra for j in adjacency[i])}
            chosen = min(candidates, key=lambda m: (
                -sum(m[i] in b_anchor for i in actual_b_anchor), tuple(m[i] for i in sorted(m))))
            mapping_ambiguities[f"B:{len(candidates)}"] += 1
            for i, idx in chosen.items():
                inter[i] = idx
            ids = residues[rb] + residues[ra]
            chain[ids], repeat[ids] = c, k
            actual_n = sorted({int(inter[j]) for i in actual_b_anchor
                               for j in adjacency[i] if resindices[j] == ra})
            missing = sorted(set(range(template.GetNumAtoms())) - set(inter[ids].tolist()))
            unit_rows.append(dict(chain_index=c, repeat_index=k, B_resindex=rb, A_resindex=ra,
                                  linked_A_inter_index=";".join(map(str, actual_n)),
                                  linkage_matches_M=actual_n == [expected_n],
                                  missing_heavy_inter_indices=";".join(map(str, missing))))
    parent = np.full(natoms, -1, dtype=np.int32)
    for i in np.flatnonzero(numbers > 1):
        parent[i] = inter[i]
        hydrogens = sorted(j for j in adjacency[i] if numbers[j] == 1)
        if len(hydrogens) > len(h_slots[int(inter[i])]):
            raise ValueError(f"Atom {i}: terminal H atoms absent from M; this end chemistry needs another template")
        for j, idx in zip(hydrogens, h_slots[int(inter[i])]):
            inter[j], chain[j], repeat[j], parent[j] = idx, chain[i], repeat[i], inter[i]
    if np.any(inter < 0) or np.any(chain < 0):
        raise ValueError("Some system atoms remain unmapped")
    triples = np.stack([chain, repeat, inter], axis=1)
    if len(np.unique(triples, axis=0)) != natoms:
        raise ValueError("Two actual atoms share a chain/repeat/inter_index slot")
    terminal = (repeat == 0) | (repeat == np.asarray(nrepeat)[chain] - 1)
    kept = (repeat >= trim_ends) & (repeat < np.asarray(nrepeat)[chain] - trim_ends)
    table = Chem.GetPeriodicTable()
    try:
        declared = np.array([table.GetAtomicNumber(str(e)) if e else 0 for e in universe.atoms.elements])
        element_mismatches = int(np.sum(declared != numbers))
    except mda.exceptions.NoDataError:
        element_mismatches = None
    atom_rows = []
    for i, atom in enumerate(universe.atoms):
        atom_rows.append(dict(atom_index=i, gro_atom_number=i + 1, atom_name=atom.name,
                              resindex=int(atom.resindex), resid=int(atom.resid), resname=atom.resname,
                              element=table.GetElementSymbol(int(numbers[i])), mass=float(atom.mass),
                              chain_index=int(chain[i]), repeat_index=int(repeat[i]),
                              inter_index=int(inter[i]), parent_heavy_inter_index=int(parent[i]),
                              is_hydrogen=bool(numbers[i] == 1), is_terminal_unit=bool(terminal[i]),
                              keep_after_end_trim=bool(kept[i])))
    ranks = list(Chem.CanonicalRankAtoms(template_h, breakTies=False))
    template_rows = []
    for atom in template_h.GetAtoms():
        idx = atom.GetIdx()
        template_rows.append(dict(inter_index=idx, element=atom.GetSymbol(),
                                  component="A" if (idx if idx < len(a_ids | b_ids) else
                                  atom.GetNeighbors()[0].GetIdx()) in a_ids else "B",
                                  parent_heavy_inter_index=idx if atom.GetAtomicNum() > 1 else atom.GetNeighbors()[0].GetIdx(),
                                  symmetry_rank=ranks[idx], observed_atom_count=int(np.sum(inter == idx))))
    report = dict(molecule_index=None, metadata=meta, n_atoms=natoms, n_heavy_atoms=int(np.sum(numbers > 1)),
                  n_chains=len(nrepeat), repeats_per_chain=nrepeat,
                  M_heavy_atom_count=template.GetNumAtoms(), M_with_H_atom_count=template_h.GetNumAtoms(),
                  missing_interior_anhydride_oxygen_indices=removable,
                  element_field_disagreements=element_mismatches,
                  all_atoms_mapped=True, unique_chain_repeat_inter_slots=True,
                  unit_pairing="B-A along chain; start at terminal B",
                  M_imide_N_inter_index=expected_n,
                  units_whose_BA_linkage_matches_M=sum(r["linkage_matches_M"] for r in unit_rows),
                  n_repeat_units=len(unit_rows), graph_match_counts=dict(mapping_ambiguities),
                  trim_ends=trim_ends,
                  note="Atom identity mapping is reaction-aware. It is NOT a claim that every B-A unit has the same connection orientation as M. Symmetry-equivalent atoms use deterministic lexicographic matching.")
    outdir.mkdir(parents=True, exist_ok=True)
    write_csv(outdir / "atom_mapping.csv", atom_rows)
    write_csv(outdir / "template_atoms.csv", template_rows)
    write_csv(outdir / "repeat_units.csv", unit_rows)
    with open(outdir / "mapping_report.json", "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
    drawer = Draw.MolDraw2DSVG(1100, 650)
    drawer.drawOptions().addAtomIndices = True
    drawer.DrawMolecule(template)
    drawer.FinishDrawing()
    (outdir / "monomer_inter_indices.svg").write_text(drawer.GetDrawingText(), encoding="utf-8")
    return dict(mol=template, inter=inter, chain=chain, repeat=repeat, numbers=numbers, kept=kept,
                nrepeat=np.asarray(nrepeat), n_inter=template.GetNumAtoms(), n_inter_h=template_h.GetNumAtoms(),
                report=report, names=np.asarray(universe.atoms.names))


def divide_valid(sums, counts, samples):
    result = np.full(sums.shape, np.nan, dtype=np.float64)
    np.divide(sums, samples * counts, out=result, where=counts > 0)
    return np.clip(result, -1.0, 1.0)


def aggregate_pearson(amplitudes, chain, repeat, inter, n_chains, max_repeats, n_inter,
                      min_origins=20, min_std_nm=1e-10):
    """EXACT arithmetic mean of per-actual-pair Pearson coefficients, not corr(mean u).

    Standardize EACH actual atom over time origins first. Products can then be
    summed/grouped before the final matrix multiply without changing the result.
    All pair counts are counts of ordered, distinct actual atom pairs.
    """
    amplitudes = np.asarray(amplitudes, dtype=np.float64)
    k, n = amplitudes.shape
    if n == 0 or k < min_origins:
        raise ValueError(f"Need >= {min_origins} time origins and at least one selected atom; got {k}, {n}")
    means = amplitudes.mean(axis=0)
    centered = amplitudes - means
    sigma = np.sqrt(np.mean(centered * centered, axis=0))
    valid = np.isfinite(sigma) & (sigma > min_std_nm)
    if not np.any(valid):
        raise ValueError("No atom has a finite nonzero displacement-amplitude variance")
    z = np.zeros_like(centered)
    np.divide(centered, sigma, out=z, where=valid[None, :])
    padded = np.zeros((k, n_chains, max_repeats, n_inter), dtype=np.float64)
    present = np.zeros((n_chains, max_repeats, n_inter), dtype=np.int64)
    padded[:, chain, repeat, inter] = z
    present[chain, repeat, inter] = valid.astype(np.int64)
    offsets = np.arange(-(max_repeats - 1), max_repeats, dtype=np.int32)
    sums_by_offset, counts_by_offset = {}, {}
    for s in range(max_repeats):
        left = padded[:, :, :max_repeats - s, :].reshape(-1, n_inter)
        right = padded[:, :, s:, :].reshape(-1, n_inter)
        sums = left.T @ right
        p = present[:, :max_repeats - s, :].reshape(-1, n_inter)
        q = present[:, s:, :].reshape(-1, n_inter)
        counts = p.T @ q
        if s == 0:
            # The only same-slot pairs here are an atom with ITSELF: do not learn Cii=1.
            diagonal = np.diag_indices(n_inter)
            sums[diagonal] = 0.0
            counts[diagonal] = 0
        sums_by_offset[s], counts_by_offset[s] = sums, counts
        if s:
            sums_by_offset[-s], counts_by_offset[-s] = sums.T, counts.T
    offset_sums = np.stack([sums_by_offset[int(s)] for s in offsets])
    offset_counts = np.stack([counts_by_offset[int(s)] for s in offsets])
    same_sums, same_counts = offset_sums.sum(axis=0), offset_counts.sum(axis=0)
    grouped = padded.sum(axis=(1, 2))
    number_per_inter = present.sum(axis=(0, 1))
    all_sums = grouped.T @ grouped
    all_counts = np.outer(number_per_inter, number_per_inter)
    diagonal = np.diag_indices(n_inter)
    all_sums[diagonal] -= k * number_per_inter
    all_counts[diagonal] -= number_per_inter
    interchain_sums, interchain_counts = all_sums - same_sums, all_counts - same_counts
    return dict(Cij=divide_valid(all_sums, all_counts, k).astype(np.float32),
                Cij_intrachain=divide_valid(same_sums, same_counts, k).astype(np.float32),
                Cij_interchain=divide_valid(interchain_sums, interchain_counts, k).astype(np.float32),
                Cij_by_offset=divide_valid(offset_sums, offset_counts, k).astype(np.float32),
                pair_count=all_counts, pair_count_intrachain=same_counts,
                pair_count_interchain=interchain_counts, pair_count_by_offset=offset_counts,
                repeat_offsets=offsets, n_origins=k, n_valid_atoms=int(valid.sum()))


def parse_window(value):
    try:
        temperature, start, stop = map(float, value.split(":"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use TEMPERATURE:START_PS:STOP_PS, e.g. 800:0:1000") from exc
    if temperature <= 0 or start < 0 or stop <= start:
        raise argparse.ArgumentTypeError("Window requires temperature > 0 and 0 <= start < stop")
    return temperature, start, stop


def compute_window(coords, times, mapping, selected, lags_ps, origin_stride_ps, min_origins,
                   temperature, outdir, provenance):
    differences = np.diff(times)
    # Average over the whole window: median float32 time differences are biased.
    dt = float((times[-1] - times[0]) / (len(times) - 1))
    # XTC times are float32; allow their roundoff, but reject actual missing frames.
    if dt <= 0 or not np.allclose(differences, dt, rtol=0.003, atol=0.001):
        raise ValueError("Selected window must have uniformly spaced, increasing trajectory times")
    stride = max(1, int(round(origin_stride_ps / dt)))
    integer_lags = [int(round(lag / dt)) for lag in lags_ps]
    if any(lag < 1 or abs(lag * dt - requested) > max(0.002, 0.005 * dt)
           for lag, requested in zip(integer_lags, lags_ps)):
        raise ValueError(f"Lags must be positive multiples of saved-frame interval {dt:g} ps")
    if len(set(integer_lags)) != len(integer_lags):
        raise ValueError("Two requested lags resolve to the same number of frames")
    results, origins_counts, valid_counts = [], [], []
    for lag_ps, lag in zip(lags_ps, integer_lags):
        origins = np.arange(0, len(times) - lag, stride, dtype=np.int64)
        if len(origins) < min_origins:
            raise ValueError(f"{temperature:g} K, lag {lag_ps:g} ps: only {len(origins)} origins; shorten lag or origin stride")
        displacement = np.asarray(coords[origins + lag], dtype=np.float64) - coords[origins]
        amplitudes = np.linalg.norm(displacement, axis=2)
        result = aggregate_pearson(amplitudes, mapping["chain"][selected], mapping["repeat"][selected],
                                   mapping["inter"][selected], len(mapping["nrepeat"]),
                                   int(mapping["nrepeat"].max()), provenance["n_inter"], min_origins)
        origins_counts.append(result.pop("n_origins"))
        valid_counts.append(result.pop("n_valid_atoms"))
        results.append(result)
        print(f"  T={temperature:g} K lag={lag_ps:g} ps origins={len(origins)} valid_atoms={valid_counts[-1]}", flush=True)
    data = {key: np.stack([r[key] for r in results]) for key in results[0] if key != "repeat_offsets"}
    data.update(repeat_offsets=results[0]["repeat_offsets"], lag_ps=np.asarray(integer_lags) * dt,
                requested_lag_ps=np.asarray(lags_ps), temperature_K=np.array(temperature),
                n_origins=np.asarray(origins_counts), n_valid_atoms=np.asarray(valid_counts),
                inter_indices=np.arange(provenance["n_inter"]),
                reference_frame=np.array(provenance.get("reference_frame", "simulation")),
                valid_mask=np.isfinite(data["Cij"]), valid_mask_by_offset=np.isfinite(data["Cij_by_offset"]))
    suffix = "_chaincom" if provenance.get("reference_frame") == "chain_com" else ""
    filename = f"cij_{temperature:g}K_{times[0]:g}_{times[-1]:g}ps{suffix}.npz"
    np.savez_compressed(outdir / filename, **data)
    metadata = dict(provenance, temperature_K=temperature, used_start_ps=float(times[0]),
                    used_stop_ps=float(times[-1]), saved_frame_dt_ps=dt,
                    actual_origin_stride_ps=stride * dt, n_frames=len(times),
                    displacement_unit="nm", Cij_definition="mean of individual actual-atom-pair Pearson coefficients over common time origins, then over mapped equivalent pairs",
                    self_pairs_excluded=True, independent_origins_assumed=False,
                    prediction_graph_smiles=mapping["report"]["metadata"]["M"])
    (outdir / filename.replace(".npz", ".json")).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {outdir / filename}", flush=True)


def chain_relative_positions(positions, chain, mass_weights):
    """Subtract each whole-chain COM; weights include ALL atoms, even trimmed/H."""
    positions = np.asarray(positions, dtype=np.float64)
    centers = np.column_stack([np.bincount(chain, weights=positions[:, axis] * mass_weights)
                               for axis in range(3)])
    return positions - centers[chain]


def analyze_trajectory(tpr, trajectory, mapping, windows, lags_ps, origin_stride_ps, min_origins,
                       include_hydrogens, pbc, outdir, molecule_index, remove_chain_com=False):
    from MDAnalysis.transformations.nojump import NoJump

    universe = mda.Universe(str(tpr), str(trajectory), convert_units=False)
    if len(universe.atoms) != len(mapping["inter"]) or not np.array_equal(universe.atoms.names, mapping["names"]):
        raise ValueError("Trajectory topology does not match the mapping")
    if len(universe.trajectory) < 2:
        raise ValueError("A multi-frame XTC/TRR trajectory is required for Cij; GRO/TPR alone are insufficient")
    t_first = float(universe.trajectory[0].time)
    t_last = float(universe.trajectory[-1].time)
    if any(start < t_first - 0.002 or stop > t_last + 0.002 for _, start, stop in windows):
        raise ValueError(f"Requested windows must be inside the actual trajectory time range [{t_first:g}, {t_last:g}] ps")
    windows = sorted(windows, key=lambda w: w[1])
    if any(windows[i][2] >= windows[i + 1][1] for i in range(len(windows) - 1)):
        raise ValueError("Analysis windows must not overlap or share an endpoint")
    selected = np.flatnonzero(mapping["kept"] & ((mapping["numbers"] > 1) | include_hydrogens))
    n_inter = mapping["n_inter_h"] if include_hydrogens else mapping["n_inter"]
    chain = mapping["chain"]
    mass_weights = None
    if remove_chain_com:
        masses = universe.atoms.masses
        mass_weights = masses / np.bincount(chain, weights=masses)[chain]
    provenance = dict(molecule_index=molecule_index, trajectory=str(Path(trajectory).resolve()),
                      topology=str(Path(tpr).resolve()), pbc=pbc, trim_ends=mapping["report"]["trim_ends"],
                      n_inter=n_inter, include_hydrogens=include_hydrogens,
                      element_source="TPR mass; checked against residue/template connectivity",
                      reference_frame="chain_com" if remove_chain_com else "simulation",
                      drift_removal=("whole-chain mass-weighted COM translation; all atoms including H and ends; rotation retained"
                                     if remove_chain_com else "none (simulation reference frame retained)"))
    print(f"Reference frame: {provenance['reference_frame']}", flush=True)
    # NoJump must see EVERY stored frame, including frames before a selected window.
    universe.trajectory[0]
    unwrap = NoJump() if pbc == "nojump" else None
    window_index, rows, coords, filename = 0, 0, None, None
    times = []
    try:
        for ts in universe.trajectory:
            if unwrap is not None:
                unwrap(ts)
            if window_index >= len(windows):
                break
            temperature, start, stop = windows[window_index]
            if ts.time < start - 0.002:
                continue
            if ts.time > stop + 0.002:
                if rows < 2:
                    raise ValueError(f"Window {windows[window_index]} has fewer than two frames")
                compute_window(coords[:rows], np.asarray(times), mapping, selected, lags_ps,
                               origin_stride_ps, min_origins, temperature, outdir, provenance)
                del coords
                coords = None
                filename.unlink()
                filename = None
                window_index += 1
                rows, times = 0, []
                if window_index >= len(windows):
                    break
                temperature, start, stop = windows[window_index]
                if ts.time < start - 0.002:
                    continue
            if start - 0.002 <= ts.time <= stop + 0.002:
                if coords is None:
                    filename = outdir / f".coordinates_{window_index}.npy"
                    # At most all trajectory frames; memmap keeps RAM bounded.
                    dt_hint = max(float(universe.trajectory.dt), 1e-12)
                    capacity = min(len(universe.trajectory), int(np.ceil((stop - start) / dt_hint)) + 4)
                    coords = np.lib.format.open_memmap(filename, mode="w+", dtype=np.float32,
                                                       shape=(capacity, len(selected), 3))
                if rows >= len(coords):
                    raise ValueError("Trajectory spacing changed within the requested window")
                positions = (chain_relative_positions(ts.positions, chain, mass_weights)
                             if remove_chain_com else ts.positions)
                coords[rows] = positions[selected]
                times.append(float(ts.time))
                rows += 1
        if coords is not None:
            temperature = windows[window_index][0]
            compute_window(coords[:rows], np.asarray(times), mapping, selected, lags_ps,
                           origin_stride_ps, min_origins, temperature, outdir, provenance)
            window_index += 1
        if window_index != len(windows):
            raise ValueError("Not all requested windows were present in the trajectory")
    finally:
        if coords is not None:
            del coords
        if filename is not None:
            filename.unlink(missing_ok=True)
        universe.trajectory.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--meta", required=True, type=Path, help="index -> metadata primitive pickle")
    parser.add_argument("--index", required=True, type=int)
    parser.add_argument("--tpr", required=True, type=Path)
    parser.add_argument("--gro", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--trajectory", type=Path, help="Omit to validate/write the atom mapping only")
    parser.add_argument("--window", action="append", type=parse_window,
                        help="Repeatable TEMPERATURE:START_PS:STOP_PS, in actual trajectory timestamps")
    parser.add_argument("--lags-ps", type=float, nargs="+", default=[0.1, 1.0, 10.0, 100.0])
    parser.add_argument("--origin-stride-ps", type=float, default=1.0)
    parser.add_argument("--min-origins", type=int, default=20)
    parser.add_argument("--trim-ends", type=int, default=0, help="Exclude this many B-A units from EACH chain end")
    parser.add_argument("--include-hydrogens", action="store_true", help="Use AddHs(M) indices for the correlation outputs")
    parser.add_argument("--remove-chain-com", action="store_true",
                        help="Subtract each whole-chain mass-weighted COM translation before computing displacements")
    parser.add_argument("--pbc", choices=("nojump", "none"), default="nojump",
                        help="nojump: wrapped input; none: already continuous unwrapped input")
    args = parser.parse_args()
    if args.trim_ends < 0 or args.origin_stride_ps <= 0 or args.min_origins < 3:
        parser.error("Require trim-ends >= 0, origin-stride-ps > 0, min-origins >= 3")
    if args.trajectory is not None and not args.window:
        parser.error("Specify --window explicitly: do not mix temperature ramps with constant-T labels")
    meta = load_meta(args.meta, args.index)
    mapping = build_mapping(args.tpr, args.gro, meta, args.out, args.trim_ends)
    mapping["report"]["molecule_index"] = args.index
    (args.out / "mapping_report.json").write_text(json.dumps(mapping["report"], indent=2, ensure_ascii=False), encoding="utf-8")
    r = mapping["report"]
    print(f"Mapped all {r['n_atoms']} atoms: {r['n_chains']} chains, repeats={r['repeats_per_chain']}", flush=True)
    print(f"M: {r['M_heavy_atom_count']} heavy atoms, {r['M_with_H_atom_count']} with H; mass/element disagreements={r['element_field_disagreements']}", flush=True)
    print(f"B-A units with M connection orientation: {r['units_whose_BA_linkage_matches_M']}/{r['n_repeat_units']} (see repeat_units.csv)", flush=True)
    if args.trajectory is not None:
        analyze_trajectory(args.tpr, args.trajectory, mapping, args.window, args.lags_ps,
                           args.origin_stride_ps, args.min_origins, args.include_hydrogens,
                           args.pbc, args.out, args.index, args.remove_chain_com)


if __name__ == "__main__":
    main()

