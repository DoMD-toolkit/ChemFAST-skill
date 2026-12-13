import math
from collections import defaultdict
from typing import Union
import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import AllChem, Lipinski, Descriptors, rdMolDescriptors, rdCIPLabeler

en = {
    "H" : 2.300, "He": 4.160, "Li": 0.912, "Be": 1.576,
    "B" : 2.051, "C" : 2.544, "N" : 3.066, "O" : 3.610, "F" : 4.193, "Ne": 4.787, "Na": 0.869, "Mg": 1.293,
    "Al": 1.613, "Si": 1.916, "P" : 2.253, "S" : 2.589, "Cl": 2.869, "Ar": 3.242, "K" : 0.734, "Ca": 1.034,
    "Sc": 1.19 , "Ti": 1.38 , "V" : 1.53 , "Cr": 1.65 , "Mn": 1.75 , "Fe": 1.80 , "Co": 1.84 , "Ni": 1.88 ,
    "Cu": 1.85 , "Zn": 1.588, "Ga": 1.756, "Ge": 1.994, "As": 2.211, "Se": 2.424, "Br": 2.685, "Kr": 2.966,
    "Rb": 0.706, "Sr": 0.963, "Y" : 1.12 , "Zr": 1.32 , "Nb": 1.41 , "Mo": 1.47 , "Tc": 1.51 , "Ru": 1.54 ,
    "Rh": 1.56 , "Pd": 1.58 , "Ag": 1.87 , "Cd": 1.521, "In": 1.656, "Sn": 1.824, "Sb": 1.984, "Te": 2.158,
    "I" : 2.359, "Xe": 2.582, "Cs": 0.659, "Ba": 0.881, "Lu": 1.09 , "Hf": 1.16 , "Ta": 1.34 , "W" : 1.47 ,
    "Re": 1.60 , "Os": 1.65 , "Ir": 1.68 , "Pt": 1.72 , "Au": 1.92 , "Hg": 1.765, "Tl": 1.789, "Pb": 1.854,
    "Bi": 2.01 , "Po": 2.19 , "At": 2.39 , "Rn": 2.60 , "Fr": 0.67 , "Ra": 0.89
}

def envien(atom: Chem.Atom, rdmol: Union[Chem.Mol, Chem.RWMol]) -> float:
    bs = []
    nei_en = []
    for nei in atom.GetNeighbors():
        nei_en.append(en.get(nei.GetSymbol(), 0.0))
        bs.append(rdmol.GetBondBetweenAtoms(atom.GetIdx(), nei.GetIdx()).GetBondTypeAsDouble())
        bias = 0
        for nnei in nei.GetNeighbors():
            if nnei.GetIdx() == atom.GetIdx():
                continue
            bias += 0.1 * en.get(nnei.GetSymbol(), 0.0)
        nei_en[-1] += bias
    bs = np.array(bs)
    nei_en = np.array(nei_en)
    z = bs.sum()
    if z == 0:
        return 0
    bs = bs / z
    return (bs * nei_en).sum()

def getneimasssum(atom: Chem.Atom) -> float:
    s = 0
    for nei in atom.GetNeighbors():
        s += nei.GetMass()
    return s

def _get_atom_features(idx: int, mol: Chem.Mol) -> np.ndarray:
    r"""
    Extracts a 10-dimensional feature vector for a single atom.

    Features include:
    [Gasteiger partial charge, atomic number, aromaticity, ring status,
    formal charge, hybridization, explicit valence, neighbor mass sum,
    electronegativity, weighted environment electronegativity].
    """
    atom = mol.GetAtomWithIdx(idx)
    gei = float(atom.GetProp('_GasteigerCharge')) if atom.HasProp('_GasteigerCharge') else 0.0
    if not math.isfinite(gei):
        gei = 0.0

    eni = en.get(atom.GetSymbol(), 0.0)
    neni = float(envien(atom, mol))
    hi = atom.GetHybridization()

    return np.array([
        100 * gei,
        atom.GetAtomicNum(),
        int(atom.GetIsAromatic()) * 10,
        int(atom.IsInRing()) * 10,
        atom.GetFormalCharge() * 5,
        2 * hi.real + hi.imag,
        atom.GetValence(which=Chem.rdchem.ValenceType.EXPLICIT) * 5,
        getneimasssum(atom),
        eni * 5,
        neni * 5
    ], dtype=float)

ATOM_NAMES = ['gasteiger_charge_x100', 'atomic_number', 'aromatic_x10', 'in_ring_x10',
              'formal_charge_x5', 'legacy_hybridization_code', 'explicit_valence_x5',
              'neighbor_heavy_mass_sum', 'electronegativity_x5', 'environment_en_x5',
              'heavy_degree', 'mmff_Rstar_self_unscaled', 'mmff_epsilon_self_unscaled',
              'total_num_hs_x10', 'cip_rs_x10']
BOND_NAMES = ['bond_order', 'mmff_r0', 'mmff_kb', 'conjugated', 'in_ring', 'rotatable_candidate',
              'cip_ez_x10']
ANGLE_NAMES = ['cos_mmff_theta0', 'mmff_ka']
TORSION_NAMES = ['mmff_V1', 'mmff_V2', 'mmff_V3', 'central_bond_in_ring', 'central_bond_conjugated']
GLOBAL_NAMES = ['molecular_weight', 'heavy_atom_count', 'aromatic_heavy_fraction', 'ring_count',
                'rotatable_candidate_count', 'rotatable_candidate_fraction', 'TPSA', 'HBD', 'HBA', 'fraction_Csp3']


def _resolve_tiered_fallback(keys, buckets, all_valid, default_val):
    """Return (values_tuple, tier_name) from the finest populated intra-molecule bucket."""
    for tier_name, key in keys:
        vals = buckets[tier_name].get(key)
        if vals:
            return tuple(np.mean(vals, axis=0).tolist()), tier_name
    if all_valid:
        return tuple(np.mean(all_valid, axis=0).tolist()), 'molecule_mean'
    return tuple(default_val), 'physical_default'


def feature_meta(mmff_fallbacks=None):
    meta = {
        'version': 'm26_20261123', 'force_field': 'MMFF94', 'normalized': False,
        'atomic_graph': {'node_x_h': ATOM_NAMES, 'edge_x_e': BOND_NAMES},
        'bond_graph': {'node_x_h': BOND_NAMES, 'edge_x_e': ANGLE_NAMES},
        'angle_graph': {'node_x_h': ANGLE_NAMES, 'edge_x_e': TORSION_NAMES},
        'global_descriptor': GLOBAL_NAMES,
        'units': {'mmff_Rstar_self_unscaled': 'angstrom', 'mmff_r0': 'angstrom',
                  'mmff_epsilon_self_unscaled': 'kcal/mol', 'mmff_kb': 'mdyne/angstrom',
                  'mmff_ka': 'mdyne*angstrom/radian^2', 'mmff_V1_V2_V3': 'kcal/mol',
                  'neighbor_heavy_mass_sum': 'Da', 'molecular_weight': 'Da', 'TPSA': 'angstrom^2'},
        'sources': {'atom_0_9': 'original mol_to_graph.py functions; same feature order/scales',
                    'gasteiger': 'ComputeGasteigerCharges(nIter=120)',
                    'vdw': 'GetMMFFVdWParams(i,i) first two unscaled entries; Rstar is not LJ sigma',
                    'bond': 'GetMMFFBondStretchParams: (type,kb,r0); store r0,kb',
                    'angle': 'GetMMFFAngleBendParams: (type,ka,theta0_degrees)',
                    'torsion': 'GetMMFFTorsionParams: (type,V1,V2,V3)',
                    'rotatable': 'Lipinski.RotatableBondSmarts',
                    'total_num_hs_x10': '10 * atom.GetTotalNumHs(includeNeighbors=True)',
                    'cip_rs_x10': 'rdCIPLabeler.AssignCIPLabels: R->+10, S->-10, else 0',
                    'cip_ez_x10': 'rdCIPLabeler.AssignCIPLabels: E->+10, Z->-10, else 0',
                    'global': ['Descriptors.MolWt', 'GetNumHeavyAtoms', 'aromatic heavy / Na',
                               'CalcNumRings', 'sum bond rotatable flag', 'rotatable / Nb or 0',
                               'CalcTPSA', 'CalcNumHBD', 'CalcNumHBA', 'CalcFractionCSP3']},
        'symmetry': {'breakTies': False, 'includeAtomMaps': False, 'includeChirality': True,
                     'includeIsotopes': True, 'scope': 'same molecule only; metadata, not input feature'},
        'conventions': ['graph node ids equal original M heavy-atom RDKit indices',
                        'undirected physical objects; convert edges to both directions during training',
                        'angle reverse and torsion complete reverse share an object id',
                        'no 3D coordinates, conformer optimization, or trajectory-derived structure features',
                        'missing MMFF94 terms fall back to tiered same-element/same-environment intra-molecule means'],
    }
    if mmff_fallbacks is not None:
        meta['mmff_fallbacks'] = mmff_fallbacks
    return meta


def build_structure(mol):
    # Work on copies: neither MMFF aromaticity perception nor Gasteiger changes identity.
    chem = Chem.Mol(mol)
    fallbacks = {
        'mmff_untyped': False,
        'charge_atoms': 0,
        'vdw': [],
        'bond': [],
        'angle': [],
        'torsion': [],
    }
    try:
        AllChem.ComputeGasteigerCharges(chem, nIter=120)
    except (RuntimeError, ValueError):
        pass
    # Safe Gasteiger fallback (same-element mean -> 0.0) if any atom has non-finite charge
    elem_charges = defaultdict(list)
    for atom in chem.GetAtoms():
        if atom.HasProp('_GasteigerCharge'):
            c = float(atom.GetProp('_GasteigerCharge'))
            if math.isfinite(c):
                elem_charges[atom.GetAtomicNum()].append(c)
    for atom in chem.GetAtoms():
        c = float(atom.GetProp('_GasteigerCharge')) if atom.HasProp('_GasteigerCharge') else float('nan')
        if not math.isfinite(c):
            vals = elem_charges.get(atom.GetAtomicNum())
            atom.SetDoubleProp('_GasteigerCharge', float(np.mean(vals)) if vals else 0.0)
            fallbacks['charge_atoms'] += 1

    base = np.array([_get_atom_features(i, chem) for i in range(chem.GetNumAtoms())])
    rings = rdMolDescriptors.CalcNumRings(chem)
    rotatable = {tuple(sorted(pair)) for pair in chem.GetSubstructMatches(Lipinski.RotatableBondSmarts)}
    symmetry = list(Chem.CanonicalRankAtoms(chem, breakTies=False, includeAtomMaps=False))
    Chem.AssignStereochemistry(chem, cleanIt=True, force=True)
    rdCIPLabeler.AssignCIPLabels(chem)

    ffmol = Chem.AddHs(Chem.Mol(chem))
    try:
        props = AllChem.MMFFGetMoleculeProperties(ffmol, mmffVariant='MMFF94')
    except (RuntimeError, ValueError):
        props = None
    if props is None:
        fallbacks['mmff_untyped'] = True

    ga, gb, gt = nx.Graph(), nx.Graph(), nx.Graph()

    # ---- 1. Atoms & MMFF vdW (two-pass with tiered intra-molecule fallback) ----
    vdw_raw = {}
    vdw_buckets = {'elem_env': defaultdict(list), 'elem': defaultdict(list)}
    vdw_all = []
    for atom in chem.GetAtoms():
        i = atom.GetIdx()
        val = None
        if props is not None:
            try:
                p = props.GetMMFFVdWParams(i, i)
                if p is not None and np.isfinite(p[:2]).all():
                    val = (float(p[0]), float(p[1]))
            except (RuntimeError, ValueError, TypeError, IndexError):
                pass
        vdw_raw[i] = val
        if val is not None:
            vdw_buckets['elem_env'][(atom.GetAtomicNum(), bool(atom.GetIsAromatic()), bool(atom.IsInRing()))].append(val)
            vdw_buckets['elem'][(atom.GetAtomicNum(),)].append(val)
            vdw_all.append(val)

    for atom in chem.GetAtoms():
        i = atom.GetIdx()
        vdw = vdw_raw[i]
        if vdw is None:
            vdw, tier = _resolve_tiered_fallback(
                [('elem_env', (atom.GetAtomicNum(), bool(atom.GetIsAromatic()), bool(atom.IsInRing()))),
                 ('elem', (atom.GetAtomicNum(),))],
                vdw_buckets, vdw_all, (3.8, 0.08)
            )
            fallbacks['vdw'].append({'atom': i, 'tier': tier, 'values': list(vdw)})
        cip = atom.GetProp('_CIPCode') if atom.HasProp('_CIPCode') else ''
        features = np.r_[base[i], atom.GetDegree(), vdw,
                         10 * atom.GetTotalNumHs(includeNeighbors=True),
                         {'R': 10, 'S': -10}.get(cip, 0)].astype(np.float32)
        ga.add_node(i, x_h=features, orig_idx=i, symmetry_class=int(symmetry[i]), element=atom.GetSymbol())

    # ---- 2. Bonds & MMFF stretch (two-pass with tiered intra-molecule fallback) ----
    bonds_list = list(chem.GetBonds())
    bond_raw = {}
    bond_buckets = {
        'elem_order_env': defaultdict(list),
        'elem_order': defaultdict(list),
        'elem': defaultdict(list),
    }
    bond_all = []
    for b, bond in enumerate(bonds_list):
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        val = None
        if props is not None:
            try:
                p = props.GetMMFFBondStretchParams(ffmol, i, j)
                if p is not None and np.isfinite((p[2], p[1])).all():
                    val = (float(p[2]), float(p[1]))  # (r0, kb)
            except (RuntimeError, ValueError, TypeError, IndexError):
                pass
        bond_raw[b] = val
        if val is not None:
            z2 = tuple(sorted((chem.GetAtomWithIdx(i).GetAtomicNum(), chem.GetAtomWithIdx(j).GetAtomicNum())))
            bo = float(bond.GetBondTypeAsDouble())
            bond_buckets['elem_order_env'][(z2, bo, bool(bond.IsInRing()), bool(bond.GetIsConjugated()))].append(val)
            bond_buckets['elem_order'][(z2, bo)].append(val)
            bond_buckets['elem'][z2].append(val)
            bond_all.append(val)

    bond_id = {}
    for b, bond in enumerate(bonds_list):
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        val = bond_raw[b]
        if val is None:
            z2 = tuple(sorted((chem.GetAtomWithIdx(i).GetAtomicNum(), chem.GetAtomWithIdx(j).GetAtomicNum())))
            bo = float(bond.GetBondTypeAsDouble())
            val, tier = _resolve_tiered_fallback(
                [('elem_order_env', (z2, bo, bool(bond.IsInRing()), bool(bond.GetIsConjugated()))),
                 ('elem_order', (z2, bo)),
                 ('elem', z2)],
                bond_buckets, bond_all, (1.45, 5.0)
            )
            fallbacks['bond'].append({'atoms': [i, j], 'tier': tier, 'values': list(val)})
        r0, kb = val
        cip = bond.GetProp('_CIPCode') if bond.HasProp('_CIPCode') else ''
        x = np.array([bond.GetBondTypeAsDouble(), r0, kb, bond.GetIsConjugated(),
                      bond.IsInRing(), tuple(sorted((i, j))) in rotatable,
                      {'E': 10, 'Z': -10}.get(cip, 0)], dtype=np.float32)
        ga.add_edge(i, j, x_e=x, bond_id=b)
        gb.add_node(b, x_h=x, atom_indices=(i, j))
        bond_id[tuple(sorted((i, j)))] = b

    # ---- 3. Angles & MMFF bend (two-pass with tiered intra-molecule fallback) ----
    triples = []
    for j in ga:
        neighbors = sorted(ga.neighbors(j))
        for position, i in enumerate(neighbors):
            for k in neighbors[position + 1:]:
                triples.append((i, j, k))

    angle_raw = {}
    angle_buckets = {
        'elem_env': defaultdict(list),
        'elem': defaultdict(list),
        'center': defaultdict(list),
    }
    angle_all = []
    for triple in triples:
        i, j, k = triple
        val = None
        if props is not None:
            try:
                p = props.GetMMFFAngleBendParams(ffmol, *triple)
                if p is not None and np.isfinite((p[1], p[2])).all():
                    val = (float(np.cos(np.deg2rad(p[2]))), float(p[1]))  # (cos_theta, ka)
            except (RuntimeError, ValueError, TypeError, IndexError):
                pass
        angle_raw[triple] = val
        if val is not None:
            zj = chem.GetAtomWithIdx(j).GetAtomicNum()
            z_end = tuple(sorted((chem.GetAtomWithIdx(i).GetAtomicNum(), chem.GetAtomWithIdx(k).GetAtomicNum())))
            in_ring_j = bool(chem.GetAtomWithIdx(j).IsInRing())
            angle_buckets['elem_env'][(zj, z_end, in_ring_j)].append(val)
            angle_buckets['elem'][(zj, z_end)].append(val)
            angle_buckets['center'][(zj,)].append(val)
            angle_all.append(val)

    angle_id = {}
    for triple in triples:
        i, j, k = triple
        val = angle_raw[triple]
        if val is None:
            zj = chem.GetAtomWithIdx(j).GetAtomicNum()
            z_end = tuple(sorted((chem.GetAtomWithIdx(i).GetAtomicNum(), chem.GetAtomWithIdx(k).GetAtomicNum())))
            in_ring_j = bool(chem.GetAtomWithIdx(j).IsInRing())
            val, tier = _resolve_tiered_fallback(
                [('elem_env', (zj, z_end, in_ring_j)),
                 ('elem', (zj, z_end)),
                 ('center', (zj,))],
                angle_buckets, angle_all, (-0.5, 0.6)
            )
            fallbacks['angle'].append({'atoms': list(triple), 'tier': tier, 'values': list(val)})
        cos_theta, ka = val
        x = np.array([cos_theta, ka], dtype=np.float32)
        a = len(angle_id)
        b1, b2 = bond_id[tuple(sorted((i, j)))], bond_id[tuple(sorted((j, k)))]
        gb.add_edge(b1, b2, x_e=x, angle_id=a, atom_indices=triple)
        gt.add_node(a, x_h=x, atom_indices=triple, bond_indices=(b1, b2))
        angle_id[triple] = a

    # ---- 4. Torsions & MMFF dihedral (two-pass with tiered intra-molecule fallback) ----
    quads = []
    seen_torsions = set()
    for j, k in ga.edges:
        for i in ga.neighbors(j):
            for l in ga.neighbors(k):
                if len({i, j, k, l}) != 4:
                    continue
                quad = min((i, j, k, l), (l, k, j, i))
                if quad in seen_torsions:
                    continue
                seen_torsions.add(quad)
                quads.append(quad)

    torsion_raw = {}
    torsion_buckets = {
        'elem4_env': defaultdict(list),
        'elem4': defaultdict(list),
        'center2_env': defaultdict(list),
        'center2': defaultdict(list),
    }
    torsion_all = []
    for quad in quads:
        qi, jj, kk, ql = quad
        central = chem.GetBondBetweenAtoms(jj, kk)
        c_ring, c_conj = bool(central.IsInRing()), bool(central.GetIsConjugated())
        val = None
        if props is not None:
            try:
                p = props.GetMMFFTorsionParams(ffmol, *quad)
                if p is not None and np.isfinite((p[1], p[2], p[3])).all():
                    val = (float(p[1]), float(p[2]), float(p[3]))
            except (RuntimeError, ValueError, TypeError, IndexError):
                pass
        torsion_raw[quad] = val
        if val is not None:
            z_seq = tuple(chem.GetAtomWithIdx(idx).GetAtomicNum() for idx in quad)
            z4 = min(z_seq, z_seq[::-1])
            z2 = tuple(sorted((z_seq[1], z_seq[2])))
            torsion_buckets['elem4_env'][(z4, c_ring, c_conj)].append(val)
            torsion_buckets['elem4'][z4].append(val)
            torsion_buckets['center2_env'][(z2, c_ring, c_conj)].append(val)
            torsion_buckets['center2'][z2].append(val)
            torsion_all.append(val)

    for tid, quad in enumerate(quads):
        qi, jj, kk, ql = quad
        central = chem.GetBondBetweenAtoms(jj, kk)
        c_ring, c_conj = bool(central.IsInRing()), bool(central.GetIsConjugated())
        val = torsion_raw[quad]
        if val is None:
            z_seq = tuple(chem.GetAtomWithIdx(idx).GetAtomicNum() for idx in quad)
            z4 = min(z_seq, z_seq[::-1])
            z2 = tuple(sorted((z_seq[1], z_seq[2])))
            val, tier = _resolve_tiered_fallback(
                [('elem4_env', (z4, c_ring, c_conj)),
                 ('elem4', z4),
                 ('center2_env', (z2, c_ring, c_conj)),
                 ('center2', z2)],
                torsion_buckets, torsion_all, (0.0, 0.0, 0.0)
            )
            fallbacks['torsion'].append({'atoms': list(quad), 'tier': tier, 'values': list(val)})
        v1, v2, v3 = val
        x = np.array([v1, v2, v3, c_ring, c_conj], dtype=np.float32)
        a1 = angle_id[min((qi, jj, kk), (kk, jj, qi))]
        a2 = angle_id[min((jj, kk, ql), (ql, kk, jj))]
        gt.add_edge(a1, a2, x_e=x, dihedral_id=tid, atom_indices=quad)

    n_fb = len(fallbacks['vdw']) + len(fallbacks['bond']) + len(fallbacks['angle']) + len(fallbacks['torsion'])
    if n_fb or fallbacks['charge_atoms'] or fallbacks['mmff_untyped']:
        print(
            f"  [MMFF fallback] untyped={fallbacks['mmff_untyped']}, "
            f"charge={fallbacks['charge_atoms']}, vdw={len(fallbacks['vdw'])}, "
            f"bond={len(fallbacks['bond'])}, angle={len(fallbacks['angle'])}, "
            f"torsion={len(fallbacks['torsion'])}",
            flush=True,
        )

    na, nb = len(ga), ga.number_of_edges()
    global_x = np.array([Descriptors.MolWt(chem), na,
                         sum(a.GetIsAromatic() for a in chem.GetAtoms()) / na, rings,
                         len(rotatable), len(rotatable) / nb if nb else 0,
                         rdMolDescriptors.CalcTPSA(chem), rdMolDescriptors.CalcNumHBD(chem),
                         rdMolDescriptors.CalcNumHBA(chem), rdMolDescriptors.CalcFractionCSP3(chem)], dtype=np.float32)
    for graph, ndim, edim in [(ga, 15, 7), (gb, 7, 2), (gt, 2, 5)]:
        graph.graph.update(node_feature_dim=ndim, edge_feature_dim=edim)
        for _, attrs in graph.nodes(data=True):
            if not np.isfinite(attrs['x_h']).all():
                raise ValueError('Non-finite structure feature')
        for _, _, attrs in graph.edges(data=True):
            if not np.isfinite(attrs['x_e']).all():
                raise ValueError('Non-finite structure feature')
    distances = dict(nx.all_pairs_shortest_path_length(ga))
    dij = {(i, j): distances[i][j] for i in ga for j in ga if i < j}
    return {'atomic_graph': ga, 'bond_graph': gb, 'angle_graph': gt,
            'global_descriptor': global_x, 'feature_meta': feature_meta(fallbacks)}, dij
