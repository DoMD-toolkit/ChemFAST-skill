#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
from rdkit import Chem
from scipy.spatial import cKDTree

from chemfast.conf.misc.io.gro import write_mols_to_gro


def read_sdf(path):
    supplier = Chem.SDMolSupplier(
        str(path),
        removeHs=False,
        sanitize=False,
        strictParsing=False,
    )

    mols = list(supplier)
    if any(mol is None for mol in mols):
        raise ValueError(f"Invalid record in {path}.")

    if not mols:
        raise RuntimeError(f"No molecule could be read from {path}")

    return mols


def get_box(mols):
    for mol in mols:
        if mol.HasProp("BOX_TENSOR"):
            box = [
                float(x)
                for x in mol.GetProp("BOX_TENSOR").split()
            ]

            if len(box) == 9:
                if any(abs(x) > 1e-8 for x in box[3:]):
                    raise RuntimeError(
                        "Non-orthorhombic BOX_TENSOR is not supported."
                    )
                box = box[:3]

            if len(box) != 3:
                raise RuntimeError(
                    f"Expected 3 or 9 BOX_TENSOR values, found {len(box)}."
                )

            return box

    raise RuntimeError("BOX_TENSOR was not found in the SDF.")


def reference_paths(input_sdf, reference_sdf, reference_gro):
    if (reference_sdf is None) != (reference_gro is None):
        raise ValueError("Provide both --reference-sdf and --reference-gro.")
    if reference_sdf is not None:
        return reference_sdf, reference_gro
    for parent in input_sdf.resolve().parents:
        for aa in (parent, parent / "aa"):
            sdf, gro = aa / "atomistic.sdf", aa / "system.gro"
            if sdf.is_file() and gro.is_file():
                return sdf, gro
    return None, None


def atom_order_signature(mol):
    atoms = tuple((a.GetAtomicNum(), a.GetIsotope(), a.GetFormalCharge())
                  for a in mol.GetAtoms())
    bonds = sorted((min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                    max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), b.GetBondTypeAsDouble())
                   for b in mol.GetBonds())
    return atoms, bonds, mol.GetProp("RES_NUMS").split()


def write_in_reference_order(packed, reference_sdf, reference_gro, output_gro):
    original = read_sdf(reference_sdf)
    if len(packed) != len(original) or any(
        atom_order_signature(a) != atom_order_signature(b)
        for a, b in zip(original, packed)
    ):
        raise ValueError("Packed SDF changed the reference chain or atom order.")

    lines = reference_gro.read_text().splitlines()
    count = int(lines[1])
    if len(lines) != count + 3 or count != sum(m.GetNumAtoms() for m in original):
        raise ValueError("Reference GRO and SDF have different atom counts.")
    records = lines[2:2 + count]
    reference_box = np.array([float(x) for x in lines[-1].split()])
    if (len(reference_box) not in (3, 9) or np.any(reference_box[:3] <= 0)
            or np.any(np.abs(reference_box[3:]) > 1e-8)):
        raise ValueError("Reference GRO must have a positive orthorhombic box.")
    box = reference_box[:3]
    sdf_box = np.asarray(get_box(original)) / 10
    if not np.allclose(sdf_box, box, rtol=0, atol=5e-4):
        raise ValueError("Reference SDF and GRO have different box lengths.")

    source = np.vstack([m.GetConformer().GetPositions() for m in original]) / 10
    target = np.array([[float(line[i:i + 8]) for i in (20, 28, 36)] for line in records])
    symbols = np.array([a.GetSymbol() for m in original for a in m.GetAtoms()])
    target_symbols = np.array([line[10:15].strip() for line in records])
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("Reference coordinates are nonfinite.")

    # GRO coordinates were rounded to 0.001 nm. Try their existing order first,
    # including systems with two positions indistinguishable at GRO precision.
    offsets = target - source
    offsets -= box * np.rint(offsets / box)
    tolerance = 0.001
    if (np.max(np.linalg.norm(offsets, axis=1)) <= tolerance
            and np.array_equal(symbols, target_symbols)):
        order = np.arange(count)
    else:
        order = np.empty(count, dtype=int)
        for element in np.unique(target_symbols):
            target_indices = np.flatnonzero(target_symbols == element)
            source_indices = np.flatnonzero(symbols == element)
            if len(target_indices) != len(source_indices):
                raise ValueError(f"Reference atom counts differ for element {element}.")
            tree = cKDTree(np.remainder(source[source_indices], box), boxsize=box)
            distances, matches = tree.query(np.remainder(target[target_indices], box), k=2)
            if np.any(distances[:, 0] > tolerance) or np.any(distances[:, 1] <= tolerance):
                raise ValueError(f"Reference coordinate mapping is ambiguous for {element}.")
            order[target_indices] = source_indices[matches[:, 0]]
        if len(np.unique(order)) != count:
            raise ValueError("Reference SDF to GRO mapping is not one-to-one.")

    positions = np.vstack([m.GetConformer().GetPositions() for m in packed])[order] / 10
    packed_box = np.asarray(get_box(packed)) / 10
    if not np.isfinite(positions).all() or not np.isfinite(packed_box).all() or min(packed_box) <= 0:
        raise ValueError("Packed SDF has nonfinite coordinates or an invalid box.")
    with output_gro.open("w", encoding="utf-8") as out:
        out.write(f"Generated by ChemFAST in reference topology order\n{count:5d}\n")
        for record, xyz in zip(records, positions):
            out.write(record[:20] + "".join(f"{v:8.3f}" for v in xyz) + "\n")
        out.write("".join(f"{v:10.5f}" for v in packed_box) + "\n")
    print(f"Reference topology order verified for {count} atoms.")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Convert density-optimized ChemFAST SDF to GRO "
            "using the original GROMACS topology atom order."
        )
    )

    parser.add_argument("input_sdf", type=Path)
    parser.add_argument("output_gro", type=Path)

    parser.add_argument(
        "--size-threshold",
        type=int,
        default=300,
        help="ChemFAST small-chain threshold; smaller chains require reference files.",
    )

    parser.add_argument("--reference-sdf", type=Path, help="Original ChemFAST atomistic.sdf.")
    parser.add_argument("--reference-gro", type=Path, help="Original system.gro paired with system.top.")
    args = parser.parse_args()

    mols = read_sdf(args.input_sdf)
    box = get_box(mols)

    print(f"Input molecules : {len(mols)}")
    print(f"Input atoms     : {sum(m.GetNumAtoms() for m in mols)}")
    print(f"Box (A)         : {box}")

    ref_sdf, ref_gro = reference_paths(args.input_sdf, args.reference_sdf, args.reference_gro)
    if ref_sdf is not None:
        write_in_reference_order(mols, ref_sdf, ref_gro, args.output_gro)
    elif any(m.GetNumAtoms() < args.size_threshold for m in mols):
        raise ValueError("Small chains require the original atomistic.sdf and system.gro.")
    else:
        write_mols_to_gro(mols, box, str(args.output_gro))

    print(f"\nWritten: {args.output_gro}")
    print(f"Atoms  : {sum(m.GetNumAtoms() for m in mols)}")


if __name__ == "__main__":
    main()
