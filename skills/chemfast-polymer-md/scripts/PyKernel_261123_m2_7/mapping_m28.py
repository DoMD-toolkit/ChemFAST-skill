"""Map prescribed two-ended PSMILES chains to real TPR sites."""

import networkx as nx
import numpy as np
from rdkit import Chem

from .mapping_core import infer_numbers


def repeat_template(psmiles):
    polymer = Chem.MolFromSmiles(psmiles)
    if polymer is None or len(Chem.GetMolFrags(polymer)) != 1:
        raise ValueError("Expected one connected PSMILES")
    labeled_hydrogens = [atom for atom in polymer.GetAtoms()
                         if atom.GetAtomicNum() == 1 and atom.GetIsotope()]
    if labeled_hydrogens:
        # The TPR element check accepts ordinary H masses. Remove the isotope tag so
        # RDKit can fold these pendant H atoms into their neighbors' hydrogen counts.
        for atom in labeled_hydrogens:
            atom.SetIsotope(0)
        hydrogen_options = Chem.RemoveHsParameters()
        hydrogen_options.removeDefiningBondStereo = True
        polymer = Chem.RemoveHs(polymer, hydrogen_options)
        Chem.AssignStereochemistry(polymer, cleanIt=True, force=True)
    endpoints = [atom for atom in polymer.GetAtoms() if atom.GetAtomicNum() == 0]
    if len(endpoints) != 2 or any(
            atom.GetDegree() != 1 or atom.GetBonds()[0].GetBondType() != Chem.BondType.SINGLE
            for atom in endpoints):
        raise ValueError("Expected exactly two terminal single-bond attachment sites")
    labels = [atom.GetNeighbors()[0].GetIdx() for atom in endpoints]
    dummy = sorted(atom.GetIdx() for atom in endpoints)
    if any(i in dummy for i in labels):
        raise ValueError("Both endpoints must attach to physical atoms")
    core_ids = {old: new for new, old in enumerate(
        i for i in range(polymer.GetNumAtoms()) if i not in dummy)}
    centers = [core_ids[i] for i in labels]
    sites = {old: (0, new) for old, new in core_ids.items()}
    # A wildcard reference becomes the linked atom in the preceding or following repeat.
    sites[dummy[0]] = (-1, centers[1])
    sites[dummy[1]] = (1, centers[0])
    cis = (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS)
    trans = (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS)
    stereo_bonds = [
        (core_ids[bond.GetBeginAtomIdx()], core_ids[bond.GetEndAtomIdx()],
         tuple(sites[i] for i in bond.GetStereoAtoms()), bond.GetStereo() in cis)
        for bond in polymer.GetBonds()
        if bond.GetBondType() == Chem.BondType.DOUBLE and bond.GetStereo() in cis + trans
    ]
    core = Chem.RWMol(polymer)
    for i in reversed(dummy):
        core.RemoveAtom(i)
    core = core.GetMol()
    # Cap the template before sanitization so a removed linkage does not create
    # a radical. The trimer builder replaces these H counts with the TPR counts.
    for center in centers:
        atom = core.GetAtomWithIdx(center)
        atom.SetNumExplicitHs(atom.GetNumExplicitHs() + 1)
    Chem.SanitizeMol(core)
    for old, new in core_ids.items():
        hydrogen_count = polymer.GetAtomWithIdx(old).GetTotalNumHs(includeNeighbors=True)
        core.GetAtomWithIdx(new).SetIntProp('_m28_uncapped_hydrogens', hydrogen_count)
    if labeled_hydrogens:
        core.SetIntProp('_m28_hydrogen_isotope_labels_normalized', len(labeled_hydrogens))
    return core, centers, stereo_bonds


def ordered_units(fragment, residues, names, graph):
    groups = {}
    for atom in sorted(fragment):
        groups.setdefault(int(residues[atom]), set()).add(int(atom))
    residue_graph = nx.Graph()
    residue_graph.add_nodes_from(groups)
    for i in fragment:
        for j in graph[i]:
            if residues[i] != residues[j]:
                residue_graph.add_edge(residues[i], residues[j])
    if len(groups) != 10 or not nx.is_tree(residue_graph) or max(dict(residue_graph.degree()).values()) != 2:
        raise ValueError("Expected a linear fragment with ten TPR residues")
    heads = [r for r in residue_graph if names[r] == "H" and residue_graph.degree[r] == 1]
    tails = [r for r in residue_graph if names[r] == "T" and residue_graph.degree[r] == 1]
    if len(heads) != 1 or len(tails) != 1:
        raise ValueError("Expected exactly one H head and one T tail per fragment")
    order = nx.shortest_path(residue_graph, heads[0], tails[0])
    if [names[i] for i in order] != ["H", *["C"] * 8, "T"]:
        raise ValueError("Expected an H–(C)8–T path")
    return [groups[i] for i in order]


def build_psmiles_mapping(topology, psmiles, model_sdf=None):
    atoms = topology.atoms
    count = len(atoms)
    numbers = infer_numbers(atoms.masses)
    core, (incoming, outgoing), stereo_bonds = repeat_template(psmiles)
    bonds = topology.bonds.indices
    graph = nx.Graph()
    graph.add_nodes_from(range(count))
    graph.add_edges_from(map(tuple, bonds))
    bond_types = None
    if model_sdf is not None:
        from .model_sdf import read_aligned_model_sdf

        repeat_residues, names, bond_types = read_aligned_model_sdf(model_sdf, numbers, bonds)
    else:
        # ChemFAST can write H atoms in separate TPR residues.
        repeat_residues = atoms.resindices.copy()
        names = {r.resindex: r.resname.strip().upper() for r in topology.residues}
        for atom in np.flatnonzero(numbers == 1):
            parents = [i for i in graph[atom] if numbers[i] > 1]
            if len(parents) != 1:
                raise ValueError(f'Hydrogen {atom} must have one heavy-atom parent')
            repeat_residues[atom] = repeat_residues[parents[0]]
    reference = nx.Graph()
    for atom in core.GetAtoms():
        reference.add_node(atom.GetIdx(), z=atom.GetAtomicNum(),
                           hydrogens=atom.GetIntProp('_m28_uncapped_hydrogens'))
    for b in core.GetBonds():
        reference.add_edge(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), order=b.GetBondType())
    chain = np.full(count, -1, np.int32)
    repeat = chain.copy()
    inter = chain.copy()
    anchors = []
    ambiguous = 0
    nrepeat = []
    for cid, fragment in enumerate(sorted(atoms.fragments, key=lambda rec: rec.indices[0])):
        units = ordered_units(fragment.indices, repeat_residues, names, graph)
        nrepeat.append(len(units))
        links = []
        for a, b in zip(units[:-1], units[1:]):
            crossing = [(i, j) for i in sorted(a) for j in graph[i] if j in b]
            if len(crossing) != 1 or any(numbers[k] == 1 for k in crossing[0]):
                raise ValueError("A pair of adjacent repeat units must share one heavy-atom bond")
            if bond_types is not None and bond_types[tuple(sorted(crossing[0]))] != Chem.BondType.SINGLE:
                raise ValueError("Model SDF has a non-single repeat linkage")
            links.append(crossing[0])
        for rid, unit in enumerate(units):
            heavy = sorted(i for i in unit if numbers[i] != 1)
            if len(heavy) != core.GetNumAtoms():
                raise ValueError("TPR heavy-atom count differs from the PSMILES unit")
            actual = graph.subgraph(heavy).copy()
            expected = reference.copy()
            actual_in = links[rid-1][1] if rid else None
            actual_out = links[rid][0] if rid < len(units)-1 else None
            for i in heavy:
                actual.nodes[i].update(z=int(numbers[i]), endpoints=(i == actual_in, i == actual_out),
                                       hydrogens=sum(numbers[j] == 1 for j in graph[i]))
            if bond_types is not None:
                for i, j in actual.edges:
                    actual.edges[i, j]["order"] = bond_types[tuple(sorted((i, j)))]
            for i in expected:
                expected.nodes[i]["endpoints"] = (rid > 0 and i == incoming,
                                                  rid < len(units)-1 and i == outgoing)
                expected.nodes[i]["hydrogens"] += int(rid == 0 and i == incoming)
                expected.nodes[i]["hydrogens"] += int(rid == len(units)-1 and i == outgoing)
            edge_match = None if bond_types is None else lambda a, b: a["order"] == b["order"]
            matches = nx.algorithms.isomorphism.GraphMatcher(
                actual, expected, node_match=lambda a, b: a == b, edge_match=edge_match).isomorphisms_iter()
            chosen = next(matches, None)
            if chosen is None:
                raise ValueError(f"Chain {cid}, unit {rid}: no element/bond/attachment match")
            ambiguous += int(next(matches, None) is not None)
            # NetworkX receives sorted TPR atoms and stable template indices.
            # Terminal atoms retain their heavy parent ID for diagnostics.
            ids = np.asarray(sorted(unit))
            chain[ids], repeat[ids] = cid, rid
            for i in ids:
                if i in chosen:
                    inter[i] = chosen[i]
                else:
                    parents = [j for j in graph[i] if j in chosen]
                    if len(parents) != 1:
                        raise ValueError("Hydrogen must have exactly one mapped heavy-atom parent")
                    inter[i] = chosen[parents[0]]
            by_template = {j: i for i, j in chosen.items()}
            a, b = by_template[incoming], by_template[outgoing]
            anchors.append((a, a, b) if a != b else (-1, -1, -1))
    if not nrepeat or min(inter) < 0:
        raise ValueError("Incomplete atom mapping")
    metadata = {"psmiles": psmiles, "double_bond_stereo_source": "psmiles",
                "model_sdf": str(model_sdf) if model_sdf is not None else None}
    if core.HasProp('_m28_hydrogen_isotope_labels_normalized'):
        metadata["hydrogen_isotope_labels_normalized_to_tpr_H"] = core.GetIntProp(
            '_m28_hydrogen_isotope_labels_normalized')
    return dict(mol=core, inter=inter, chain=chain, repeat=repeat, numbers=numbers,
                kept=np.ones(count, bool), nrepeat=np.asarray(nrepeat), n_inter=core.GetNumAtoms(),
                names=np.asarray(atoms.names), repeat_axes=np.asarray(anchors, dtype=np.intp),
                stereo_bonds=stereo_bonds,
                report={"molecule_index": None, "metadata": metadata,
                        "n_atoms": count, "n_chains": len(nrepeat),
                        "n_repeat_units": sum(nrepeat), "ambiguous_repeat_matches": ambiguous,
                        "repeat_axes": "incoming attachment atom to outgoing attachment atom",
                        "missing_interior_anhydride_oxygen_indices": []})
