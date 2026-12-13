#!/usr/bin/env python3
"""Turn a CSV of diamine/dianhydride pairs into ChemFAST Poly-DSL cases."""

import argparse
import csv
import json
import re
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import rdChemReactions

FIELDS = {"mol_id", "diamine_smiles", "dianhydride_smiles", "condensation_smarts", "monomers_per_type"}


def make_config(row):
    diamine = row["diamine_smiles"].strip()
    dianhydride = row["dianhydride_smiles"].strip()
    smarts = row["condensation_smarts"].strip()
    count = int(row["monomers_per_type"])
    if count < 1:
        raise ValueError("monomers_per_type must be positive")

    molecules = [Chem.MolFromSmiles(value) for value in (dianhydride, diamine)]
    if any(mol is None or len(Chem.GetMolFrags(mol)) != 1 for mol in molecules):
        raise ValueError("Each monomer must be a connected, parseable SMILES")
    reaction = rdChemReactions.ReactionFromSmarts(smarts)
    if reaction is None or reaction.GetNumReactantTemplates() != 2 or reaction.Validate()[1]:
        raise ValueError("Provide a mapped two-reactant condensation SMARTS")
    templates = [reaction.GetReactantTemplate(i) for i in range(2)]
    if any(len(mol.GetSubstructMatches(template)) != 2 for mol, template in zip(molecules, templates)):
        raise ValueError("SMARTS must select two sites per monomer, in dianhydride then diamine order")
    products = reaction.RunReactants(tuple(molecules), maxProducts=1)
    if not products or len(Chem.GetMolFrags(products[0][0])) != 1:
        raise ValueError("The retained product must be connected")
    Chem.SanitizeMol(products[0][0])
    imide = Chem.MolFromSmarts("[C;R](=O)[N;R][C;R](=O)")
    if len(products[0][0].GetSubstructMatches(imide)) <= sum(
            len(m.GetSubstructMatches(imide)) for m in molecules):
        raise ValueError("The retained product must form a new cyclic imide")

    left, right = smarts.split(">>")
    anhydride_query, amine_query = left.split(".")
    reverse = f"{amine_query}.{anhydride_query}>>{right}"
    return {
        "cg_topology_file": "cg/reaction_final.xml",
        "reaction_path_file": "cg/reaction_path.txt",
        "reactants": [
            {"name": name, "smiles": smiles, "N": count, "max_valence": 2}
            for name, smiles in (("A", dianhydride), ("B", diamine))
        ],
        "reactions": [
            {"name": f"{a}-{b}", "kind": "general", "reactants": [a, b], "smarts": rule,
             "prod_idx": [0], "intrinsic_probability": 1.0}
            for a, b, rule in (("A", "B", smarts), ("B", "A", reverse))
        ],
        "domd_react_dsl": "v1",
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("output", type=Path, help="A new directory containing the PI case folders")
    args = cli.parse_args()
    with args.manifest.open(encoding="utf-8-sig", newline="") as source:
        table = csv.DictReader(source)
        if not FIELDS.issubset(table.fieldnames or ()):
            cli.error("Required columns: " + ", ".join(sorted(FIELDS)))
        rows = list(table)
    cases = {}
    for row in rows:
        name = row["mol_id"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name) or name in cases:
            cli.error(f"Duplicate or invalid mol_id: {name!r}")
        try:
            cases[name] = make_config(row)
        except (RuntimeError, ValueError) as exc:
            cli.error(f"{name}: {exc}")
    if not cases:
        cli.error("The manifest has no PI cases")
    args.output.mkdir(parents=True, exist_ok=False)
    for name, config in cases.items():
        case = args.output / name
        case.mkdir()
        (case / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(cases)} PI configurations under {args.output}")


if __name__ == "__main__":
    main()
