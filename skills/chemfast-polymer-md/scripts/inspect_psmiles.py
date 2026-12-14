"""Inspect a two-ended PSMILES using the builder's ordered reaction, without running MD."""
import argparse
from collections import Counter
import json
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import Draw, rdChemReactions, rdMolDescriptors

from generate_predefined_cg import build_config, REACTION_SMARTS, TYPES

# Selected motifs overlap. Count matches on the linked chain, including junctions and caps.
MOTIFS = {
    "phenol": "c[OH]",
    "aliphatic alcohol": "[C;X4][OH]",
    "sulfonic acid": "[#6]S(=O)(=O)[OH]",
    "sulfonate anion": "[#6]S(=O)(=O)[O-]",
    "carboxylic acid": "[#6]C(=O)[OH]",
    "ester": "[#6]C(=O)O[#6]",
    "ether": "[#6;!$(C=O)]O[#6;!$(C=O)]",
    "amide": "[#6]C(=O)N",
    "imide": "C(=O)NC(=O)",
    "urea": "NC(=O)N",
    "thiourea": "NC(=S)N",
    "nitrile": "C#N",
    "N-H sites": "[#7;!H0]",
}


def composition(mol):
    atoms = [a for a in Chem.AddHs(mol).GetAtoms() if a.GetAtomicNum()]
    counts = Counter(a.GetSymbol() for a in atoms)
    order = sorted(counts, key=lambda s: (s != "C", s != "H", s)) if "C" in counts else sorted(counts)
    return dict(formula="".join(s + (str(counts[s]) if counts[s] > 1 else "") for s in order),
                elements=dict(counts), atoms=len(atoms), formal_charge_e=Chem.GetFormalCharge(mol),
                molar_mass_g_mol=round(sum(a.GetMass() for a in atoms), 5),
                aromatic_rings=rdMolDescriptors.CalcNumAromaticRings(mol))


def inspect(smiles, out):
    smiles = smiles.strip()
    config, chains, atoms = build_config(smiles)
    repeat = Chem.MolFromSmiles(smiles)
    ends = [a.GetIdx() for a in repeat.GetAtoms() if not a.GetAtomicNum()]
    path = list(Chem.GetShortestPath(repeat, *ends))[1:-1]
    units = {r["name"]: Chem.MolFromSmiles(r["smiles"]) for r in config["reactants"]}
    reaction = rdChemReactions.ReactionFromSmarts(REACTION_SMARTS)

    def connect(sequence):
        mol = units[sequence[0]]
        for label in sequence[1:]:
            mol = reaction.RunReactants((mol, units[label]))[0][0]
            Chem.SanitizeMol(mol)
        return mol

    trimer = connect("HCT")
    chain = connect(TYPES)
    linked = composition(chain)
    if linked["atoms"] != atoms:
        raise ValueError("Linked chain and builder atom counts differ")
    counts = {label: len(chain.GetSubstructMatches(Chem.MolFromSmarts(pattern)))
              for label, pattern in MOTIFS.items()}
    info = dict(psmiles=smiles, repeat=composition(repeat),
                end_caps="By default, H replaces the two outermost * sites. Internal sites form inter-unit bonds.",
                attachment_indices=[path[0], path[-1]], shortest_path_indices=path,
                shortest_path_elements=[repeat.GetAtomWithIdx(i).GetSymbol() for i in path],
                path_in_ring=any(repeat.GetAtomWithIdx(i).IsInRing() for i in path),
                trimer_smiles=Chem.MolToSmiles(trimer), chain_smiles=Chem.MolToSmiles(chain),
                chain=linked, chain_motifs={k: v for k, v in counts.items() if v},
                chains=chains, expected_atoms=atoms * chains)
    out.mkdir(parents=True, exist_ok=False)
    (out / "chemistry.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    bonds = [repeat.GetBondBetweenAtoms(i, j).GetIdx() for i, j in zip(path, path[1:])]
    options = Draw.MolDrawOptions()
    options.setHighlightColour((0.58, 0.85, 0.96))
    Draw.MolToFile(repeat, str(out / "repeat.png"), size=(900, 510), highlightAtoms=path,
                   highlightBonds=bonds, options=options)
    Draw.MolToFile(trimer, str(out / "trimer.png"), size=(1500, 550))
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smiles", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(inspect(args.smiles, args.out), indent=2))
