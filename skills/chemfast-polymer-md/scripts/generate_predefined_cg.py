#!/usr/bin/env python3
"""Build one fixed H-(C)8-T CG system from an ordered, two-ended PSMILES."""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree


TYPES = ("H",) + ("C",) * 8 + ("T",)
TARGET_ATOMS = 20_000
BOX = (20.0, 20.0, 20.0)
BOND_LENGTH = 1.0
SEED = 2026
ATTACHMENT = re.compile(r"\[(?:\d+)?\*(?::\d+)?\]|\*")
REACTION_SMARTS = "[*:1][Ag:2].[*:3][Au:4]>>[*:1][*:3].[Ag:2][Au:4]"


def build_config(psmiles):
    from rdkit import Chem

    parts = ATTACHMENT.split(psmiles)
    molecule = Chem.MolFromSmiles(psmiles)
    if len(parts) != 3 or molecule is None or len(Chem.GetMolFrags(molecule)) != 1:
        raise ValueError("Provide one valid, connected PSMILES with exactly two * endpoints.")
    ends = [atom for atom in molecule.GetAtoms() if atom.GetAtomicNum() == 0]
    if len(ends) != 2 or any(
        atom.GetDegree() != 1 or atom.GetBonds()[0].GetBondType() != Chem.BondType.SINGLE
        for atom in ends
    ):
        raise ValueError("Both * endpoints must be terminal and attached by single bonds.")
    if any(atom.GetAtomicNum() in (47, 79) for atom in molecule.GetAtoms()):
        raise ValueError("Au and Ag are reserved as reaction endpoint markers.")

    def replace_ends(first, second):
        return parts[0] + first + parts[1] + second + parts[2]

    smiles = {
        "C": replace_ends("[Au]", "[Ag]"),
        "H": replace_ends("[H]", "[Ag]"),
        "T": replace_ends("[Au]", "[H]"),
    }
    atoms_per_bead = {}
    for name, value in smiles.items():
        reactant = Chem.MolFromSmiles(value)
        if reactant is None:
            raise ValueError(f"Replacing the PSMILES endpoints produced invalid {name} SMILES.")
        atoms_per_bead[name] = sum(
            atom.GetAtomicNum() not in (47, 79) for atom in Chem.AddHs(reactant).GetAtoms()
        )
    # Each link replaces one Ag and one Au with a single bond. Neither marker
    # remains in the AA chain, and the two [H] caps do.
    atoms_per_chain = sum(atoms_per_bead[name] for name in TYPES)
    chains = max(1, (TARGET_ATOMS + atoms_per_chain // 2) // atoms_per_chain)
    config = {
        "cg_topology_file": "cg/reaction_final.xml",
        "reaction_path_file": "cg/reaction_path.txt",
        "reactants": [
            {"name": name, "smiles": value, "N": TYPES.count(name) * chains, "max_valence": 2}
            for name, value in smiles.items()
        ],
        "reactions": [
            {
                "name": f"{left}-{right}",
                "kind": "general",
                "reactants": [left, right],
                "smarts": REACTION_SMARTS,
                "prod_idx": [0],
                "intrinsic_probability": 1.0,
            }
            for left, right in (("C", "C"), ("H", "C"), ("C", "T"))
        ],
        "domd_react_dsl": "v1",
    }
    return config, chains, atoms_per_chain


def write_initial_xml(prefix, chains):
    # PyGAMD's poetry package parses sys.argv when it is imported.
    script_args = sys.argv
    try:
        sys.argv = script_args[:1]
        from poetry import molgen
    finally:
        sys.argv = script_args

    chain = molgen.Molecule(len(TYPES))
    chain.setParticleTypes(",".join(TYPES))
    chain.setTopology(",".join(f"{i}-{i + 1}" for i in range(len(TYPES) - 1)))
    chain.setBondLength(BOND_LENGTH)
    for i, name in enumerate(TYPES):
        chain.setMass(i, 1.0)
        chain.setCharge(i, 0.0)
        chain.setInit(i, 0)
        chain.setCris(i, 2 if name == "C" else 1)
    generator = molgen.Generators(*BOX)
    generator.addMolecule(chain, chains)
    generator.setMinimumDistance(0.55 * BOND_LENGTH)
    generator.outPutXML(str(prefix))


def reaction_path(chains):
    return [
        (f"{left}-{right}", offset + i, offset + i + 1)
        for offset in range(0, chains * len(TYPES), len(TYPES))
        for i, (left, right) in enumerate(zip(TYPES, TYPES[1:]))
    ]


def verify_xml(xml_path, chains, events):
    configuration = ElementTree.parse(xml_path).getroot().find("configuration")
    if tuple((configuration.findtext("type") or "").split()) != TYPES * chains:
        raise ValueError("molgen XML particle order does not match the prescribed H-(C)8-T chains.")
    if len((configuration.findtext("position") or "").split()) != 3 * len(TYPES) * chains:
        raise ValueError("molgen XML has a different number of coordinates and particles.")
    bond_lines = (configuration.findtext("bond") or "").splitlines()
    actual = [tuple(sorted(map(int, line.split()[1:]))) for line in bond_lines if line.strip()]
    if len(actual) != len(events) or set(actual) != {(i, j) for _, i, j in events}:
        raise ValueError("molgen XML bonds do not match the directed reconstruction path.")


def generate(psmiles, out_dir):
    config, chains, atoms_per_chain = build_config(psmiles)
    out_dir = out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    conflict = next((out_dir / name for name in ("cg", "config.json") if (out_dir / name).exists()), None)
    if conflict:
        raise FileExistsError(f"{conflict} already exists. Use a fresh --out-dir for this job.")

    with TemporaryDirectory(prefix=".predefined-", dir=out_dir) as temp:
        stage = Path(temp)
        cg_dir = stage / "cg"
        cg_dir.mkdir()
        write_initial_xml(cg_dir / "initial", chains)

        events = reaction_path(chains)
        verify_xml(cg_dir / "initial.xml", chains, events)
        shutil.copyfile(cg_dir / "initial.xml", cg_dir / "reaction_final.xml")
        (cg_dir / "reaction_path.txt").write_text(
            "".join(f"{event!r}\n" for event in events), encoding="utf-8",
        )
        config_file = stage / "config.json"
        config_file.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

        from chemfast.cg.pipeline import get_cgff_parameters

        get_cgff_parameters(config, output=cg_dir / "cg_parameters.json", random_seed=SEED)
        cg_dir.rename(out_dir / "cg")
        config_file.rename(out_dir / "config.json")

    print(f"{chains} chains x {len(TYPES)} beads; {atoms_per_chain} AA atoms/chain; "
          f"{chains * atoms_per_chain} AA atoms in total; {len(events)} reaction events.")
    print(out_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smiles", required=True, help="PSMILES with two ordered * endpoints")
    parser.add_argument("--out-dir", type=Path, default=Path.cwd(), help="job directory (default: current directory)")
    args = parser.parse_args()
    generate(args.smiles.strip(), args.out_dir)


if __name__ == "__main__":
    main()

