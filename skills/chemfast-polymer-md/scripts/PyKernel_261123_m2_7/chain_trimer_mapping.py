"""Map template-matched repeats to a first / internal / last graph."""

import csv
from collections import defaultdict

import numpy as np
import networkx as nx
from rdkit import Chem


def bond_order(template, left, right):
    bond = template.GetBondBetweenAtoms(left, right)
    if bond is not None:
        return bond.GetBondType()
    if {template.GetAtomWithIdx(left).GetAtomicNum(),
        template.GetAtomWithIdx(right).GetAtomicNum()} != {6, 7}:
        raise ValueError(f'Non-template bond between M atoms {left}, {right}')
    return Chem.BondType.SINGLE


def restore_double_bond_stereo(molecule, keys, stereo_bonds):
    by_site = {key: i for i, key in enumerate(keys)}
    potential_bonds = {site.centeredOn for site in Chem.FindPotentialStereo(molecule)
                       if site.type == Chem.StereoType.Bond_Double}
    for role in range(3):
        for first, second, references, cis in stereo_bonds:
            reference_sites = [(role + offset, index) for offset, index in references]
            # Omit the stereo label when an original reference is replaced by a terminal H.
            if any(site not in by_site for site in reference_sites):
                continue
            left, right = by_site[role, first], by_site[role, second]
            bond = molecule.GetBondBetweenAtoms(left, right)
            if bond.GetIdx() not in potential_bonds:
                # A hydrogen cap can leave two identical substituents on this side.
                continue
            stereo_atoms = [by_site[site] for site in reference_sites]
            if bond.GetBeginAtomIdx() != left:
                stereo_atoms.reverse()
            bond.SetStereoAtoms(*stereo_atoms)
            bond.SetStereo(Chem.BondStereo.STEREOCIS if cis else Chem.BondStereo.STEREOTRANS)
    # build_structure reassigns stereochemistry from directions before computing CIP features.
    Chem.SetDoubleBondNeighborDirections(molecule)


def chain_trimer_mapping(mapping, bonds):
    """Return one graph and a lossless selected-atom -> graph-node / repeat map."""
    chain, repeat, inter = (mapping[k] for k in ('chain', 'repeat', 'inter'))
    numbers, kept, nrepeat, template = (mapping[k] for k in
                                        ('numbers', 'kept', 'nrepeat', 'mol'))
    if np.any(nrepeat < 3):
        raise ValueError('Every chain needs at least three B-A repeats')

    groups = defaultdict(list)
    for atom, (c, r) in enumerate(zip(chain, repeat)):
        if kept[atom]:
            groups[int(c), int(r)].append(atom)
    adjacent = [[] for _ in range(len(chain))]
    for i, j in bonds:
        adjacent[int(i)].append(int(j))
        adjacent[int(j)].append(int(i))

    def unit(c, r):
        ids = sorted((i for i in groups[c, r] if numbers[i] > 1),
                     key=lambda i: int(inter[i]))
        local = {atom: node for node, atom in enumerate(ids)}
        graph = nx.Graph()
        for node, atom in enumerate(ids):
            h = sum(numbers[j] == 1 for j in adjacent[atom])
            before = sum(numbers[j] > 1 and repeat[j] == r - 1
                         for j in adjacent[atom])
            after = sum(numbers[j] > 1 and repeat[j] == r + 1
                        for j in adjacent[atom])
            graph.add_node(node, identity=(int(numbers[atom]), int(h),
                                           int(before), int(after)))
        for atom in ids:
            for neighbor in adjacent[atom]:
                if neighbor in local and atom < neighbor:
                    order = bond_order(template, int(inter[atom]), int(inter[neighbor]))
                    graph.add_edge(local[atom], local[neighbor], order=float(order))
        return ids, graph

    units = {key: unit(*key) for key in sorted(groups)}
    def role(c, r):
        return 0 if r == 0 else 2 if r == nrepeat[c] - 1 else 1

    references = [next((value for (c, r), value in units.items() if role(c, r) == position), None)
                  for position in range(3)]
    if any(value is None for value in references):
        raise ValueError('Template filter left no first, internal or last repeat for the trimer graph')
    offsets = np.cumsum([0] + [len(ids) for ids, _ in references])
    keys = tuple((position, int(inter[atom])) for position, (ids, _) in enumerate(references)
                 for atom in ids)
    labels = tuple(ref_graph.nodes[node]['identity']
                   for ids, ref_graph in references
                   for node in ref_graph)

    matched = {}
    for (c, r), (ids, graph) in units.items():
        position = role(c, r)
        reference = references[position][1]
        matcher = nx.algorithms.isomorphism.GraphMatcher(
            reference, graph,
            node_match=lambda a, b: a['identity'] == b['identity'],
            edge_match=lambda a, b: a['order'] == b['order'])
        match = next(matcher.isomorphisms_iter(), None)
        if match is None:
            raise ValueError(f'Chain {c}, repeat {r}: selected unit differs from role {position} graph')
        matched[c, r] = tuple(ids[match[i]] for i in reference)

    def crossing(c, r):
        left = matched[c, r]
        right = matched[c, r + 1]
        first = {atom: index for index, atom in enumerate(left)}
        second = {atom: index for index, atom in enumerate(right)}
        return tuple(sorted((first[atom], second[neighbor])
                            for atom in left for neighbor in adjacent[atom]
                            if neighbor in second and numbers[neighbor] > 1))

    def example_link(where):
        return next((crossing(c, r) for c, n in enumerate(nrepeat)
                     for r in range(int(n) - 1)
                     if (c, r) in matched and (c, r + 1) in matched and where(c, r, int(n))), ())

    left_link = example_link(lambda c, r, n: r == 0)
    right_link = example_link(lambda c, r, n: r == n - 2)
    middle_link = example_link(lambda c, r, n: 1 <= r < n - 2)
    if not left_link or not right_link:
        raise ValueError('No adjacent retained repeats connect the first/internal/last graph roles')
    unit_bonds, repeat_links = [], []
    for c, n in enumerate(nrepeat):
        for r in range(int(n)):
            if (c, r) not in matched:
                continue
            position = role(c, r)
            actual_to_local = {atom: i for i, atom in enumerate(matched[c, r])}
            for atom in matched[c, r]:
                for neighbor in adjacent[atom]:
                    if atom < neighbor and neighbor in actual_to_local:
                        i, j = sorted((int(offsets[position] + actual_to_local[atom]),
                                       int(offsets[position] + actual_to_local[neighbor])))
                        unit_bonds.append((c, r, i, j))
        for r in range(int(n) - 1):
            if (c, r) not in matched or (c, r + 1) not in matched:
                continue
            left_role = 0 if r == 0 else 1
            right_role = 2 if r + 1 == n - 1 else 1
            repeat_links.extend((c, r, int(offsets[left_role] + i),
                                 int(offsets[right_role] + j)) for i, j in crossing(c, r))

    edges = set()
    for position, (_, graph) in enumerate(references):
        edges.update((int(offsets[position] + i), int(offsets[position] + j))
                     for i, j in graph.edges)
    edges.update((int(i), int(offsets[1] + j)) for i, j in left_link)
    edges.update((int(offsets[1] + i), int(offsets[2] + j)) for i, j in right_link)
    edges = tuple(sorted(tuple(sorted(edge)) for edge in edges))

    mol = Chem.RWMol()
    for (_, template_index), (_, h, _, _) in zip(keys, labels):
        atom = Chem.Atom(template.GetAtomWithIdx(template_index))
        atom.SetNumExplicitHs(h)
        atom.SetNoImplicit(False)
        atom.SetAtomMapNum(0)
        mol.AddAtom(atom)
    for i, j in edges:
        same = keys[i][0] == keys[j][0]
        mol.AddBond(i, j, bond_order(template, keys[i][1], keys[j][1])
                    if same else Chem.BondType.SINGLE)
    molecule = mol.GetMol()
    Chem.SanitizeMol(molecule)
    if mapping.get('stereo_bonds'):
        restore_double_bond_stereo(molecule, keys, mapping['stereo_bonds'])

    source, graph_nodes, rows = [], [], []
    for c, n in enumerate(nrepeat):
        for r in range(int(n)):
            if (c, r) not in matched:
                continue
            position = role(c, r)
            ids = matched[c, r]
            graph_of_atom = {atom: int(offsets[position] + local)
                             for local, atom in enumerate(ids)}
            hydrogens = [i for i in groups[c, r] if numbers[i] == 1]
            for atom in (*ids, *hydrogens):
                node = graph_of_atom.get(atom, -1)
                parent = (node if node >= 0 else
                          next(graph_of_atom[j] for j in adjacent[atom]
                               if j in graph_of_atom))
                source.append(atom)
                graph_nodes.append(node)
                rows.append((len(source) - 1, c, r, position, node, parent,
                             int(inter[atom]), atom, atom + 1,
                             str(mapping['names'][atom]), int(numbers[atom])))
    source = np.asarray(source, dtype=np.int32)
    if len(source) != int(np.sum(kept)) or len(np.unique(source)) != len(source):
        raise ValueError('Selected physical atoms were lost or duplicated during mapping')
    heavy = np.flatnonzero(numbers[source] > 1)
    slots = np.stack((chain[source][heavy], repeat[source][heavy],
                      np.asarray(graph_nodes)[heavy]), axis=1)
    if len(np.unique(slots, axis=0)) != len(heavy):
        raise ValueError('Multiple real atoms share one chain/repeat/graph-node slot')
    virtual = {'source_atom': source, 'inter': np.asarray(graph_nodes, dtype=np.int32),
               'chain': chain[source], 'repeat': repeat[source], 'numbers': numbers[source],
               'kept': np.ones(len(source), dtype=bool), 'nrepeat': np.asarray(nrepeat),
               'n_inter': len(keys)}
    report = {'roles': ['first', 'internal', 'last'],
              'n_physical_chains': len(nrepeat), 'n_physical_repeats': int(np.sum(nrepeat)),
              'n_selected_repeats': len(units),
              'n_discarded_repeats': int(np.sum(nrepeat)) - len(units),
              'n_selected_atoms_including_H': len(source),
              'n_graph_nodes': len(keys), 'n_graph_edges': len(edges),
              'role_repeat_counts': [sum(role(c, r) == position for c, r in units)
                                     for position in range(3)],
              'n_nonisomorphic_to_role_reference': 0,
              'n_internal_bond_patterns': len({
                  tuple(sorted((i - offsets[1], j - offsets[1])
                               for chain_id, repeat_id, i, j in unit_bonds
                               if chain_id == c and repeat_id == r))
                  for c, r in units if role(c, r) == 1}),
              'middle_to_middle_link': [list(pair) for pair in middle_link],
              'note': 'Only M-matched repeats contribute to graph dynamics. Original chain and '
                      'repeat indices are preserved; gaps are never connected. Use physical '
                      'repeat separation for pair correlations.'}
    physical_edges = {'unit_bonds': np.asarray(unit_bonds, dtype=np.int32),
                      'repeat_links': np.asarray(repeat_links, dtype=np.int32)}
    return virtual, molecule, keys, labels, edges, rows, report, physical_edges


def write_chain_trimer_mapping(out, keys, labels, edges, rows, report, physical_edges):
    with (out / 'trimer_graph_nodes.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('graph_node', 'role', 'original_M_inter_index',
                         'atomic_number', 'bonded_hydrogens', 'previous_repeat_bonds',
                         'next_repeat_bonds'))
        writer.writerows((node, *key, *labels[node]) for node, key in enumerate(keys))
    with (out / 'trimer_graph_bonds.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('graph_node_i', 'graph_node_j', 'crosses_roles'))
        writer.writerows((i, j, keys[i][0] != keys[j][0]) for i, j in edges)
    with (out / 'chain_atom_mapping.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('virtual_atom_index', 'physical_chain', 'physical_repeat',
                         'role', 'graph_node', 'parent_graph_node', 'original_M_inter_index',
                         'md_atom_index_0based', 'gro_atom_number_1based', 'tpr_atom_name',
                         'atomic_number'))
        writer.writerows(rows)
    with (out / 'internal_repeat_link.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('middle_unit_node_i', 'next_middle_unit_node_j'))
        writer.writerows(report['middle_to_middle_link'])
    for filename, fields, key in (
            ('actual_unit_bonds.csv', ('physical_chain', 'physical_repeat', 'graph_node_i',
                                       'graph_node_j'), 'unit_bonds'),
            ('actual_repeat_links.csv', ('physical_chain', 'left_repeat', 'graph_node_i',
                                         'graph_node_j'), 'repeat_links')):
        with (out / filename).open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            writer.writerows(physical_edges[key])
