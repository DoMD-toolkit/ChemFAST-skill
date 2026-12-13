"""Read ChemFAST residue and bond metadata after checking production atom indices."""

import numpy as np
from rdkit import Chem


def read_aligned_model_sdf(path, atomic_numbers, tpr_edges):
    sdf_numbers, residue_ids, residue_names, bond_types = [], [], {}, {}
    for mol in Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False):
        if mol is None or any(not mol.HasProp(tag) for tag in ('RES_NUMS', 'RES_NAMES')):
            raise ValueError(f'{path}: invalid SDF record or missing residue tags')
        Chem.RemoveStereochemistry(mol)
        Chem.SanitizeMol(mol)
        ids = mol.GetProp('RES_NUMS').split()
        names = mol.GetProp('RES_NAMES').split()
        if len(ids) != mol.GetNumAtoms() or len(names) != mol.GetNumAtoms():
            raise ValueError(f'{path}: residue tags do not cover all atoms')
        local_residues = {}
        offset = len(sdf_numbers)
        for atom, number, name in zip(mol.GetAtoms(), ids, names):
            name = name.strip().upper()
            if number not in local_residues:
                residue = len(residue_names)
                local_residues[number] = residue
                residue_names[residue] = name
            residue = local_residues[number]
            if residue_names[residue] != name:
                raise ValueError(f'{path}: inconsistent name for SDF residue {number}')
            residue_ids.append(residue)
            sdf_numbers.append(atom.GetAtomicNum())
        for bond in mol.GetBonds():
            i, j = sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
            bond_types[offset + i, offset + j] = bond.GetBondType()
    if (not np.array_equal(sdf_numbers, atomic_numbers)
            or set(bond_types) != {tuple(sorted(edge)) for edge in tpr_edges}):
        raise ValueError(f'{path}: element sequence or bond indices differ from production TPR')
    return np.asarray(residue_ids), residue_names, bond_types
