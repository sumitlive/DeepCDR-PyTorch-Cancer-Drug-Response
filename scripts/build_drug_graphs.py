import argparse
import os
import torch
import pandas as pd
from pathlib import Path
import logging

# We will use RDKit and PyTorch Geometric to build modern molecular graphs.
# This replaces the need for the obsolete 'hickle' library and original .hkl files.
try:
    from rdkit import Chem
    from torch_geometric.data import Data
except ImportError:
    print("Please install rdkit and torch_geometric. (e.g. !pip install rdkit torch_geometric)")
    # We won't exit with error here so that the script can at least be written to disk.

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Atom features extraction similar to DeepChem's ConvMolFeaturizer / standard GCN
def get_atom_features(atom):
    # Atomic number (simplified one-hot)
    features = []
    symbol = atom.GetSymbol()
    allowable_set = ['C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg', 'Na', 'Ca', 'Fe', 'As', 'Al', 'I', 'B', 'V', 'K', 'Tl', 'Yb', 'Sb', 'Sn', 'Ag', 'Pd', 'Co', 'Se', 'Ti', 'Zn', 'H', 'Li', 'Ge', 'Cu', 'Au', 'Ni', 'Cd', 'In', 'Mn', 'Zr', 'Cr', 'Pt', 'Hg', 'Pb']
    features += [int(symbol == x) for x in allowable_set]
    
    # Degree
    degree = atom.GetDegree()
    features += [int(degree == x) for x in range(0, 7)]
    
    # Formal Charge
    features += [int(atom.GetFormalCharge() == x) for x in [-1, -2, 1, 2, 0]]
    
    # Num Radical Electrons
    features += [int(atom.GetNumRadicalElectrons() == x) for x in [0, 1, 2, 3, 4]]
    
    # Hybridization
    hybridization = str(atom.GetHybridization())
    features += [int(hybridization == x) for x in ['SP', 'SP2', 'SP3', 'SP3D', 'SP3D2', 'UNSPECIFIED']]
    
    # Aromaticity
    features.append(int(atom.GetIsAromatic()))
    
    # Hydrogens
    features += [int(atom.GetTotalNumHs() == x) for x in range(0, 5)]
    
    return features

def smiles_to_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
        
    # Get node features
    x = []
    for atom in mol.GetAtoms():
        x.append(get_atom_features(atom))
    x = torch.tensor(x, dtype=torch.float)
    
    # Get edge indices
    edges = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        # Undirected graph means edges in both directions
        edges.append([i, j])
        edges.append([j, i])
        
    if len(edges) > 0:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        
    data = Data(x=x, edge_index=edge_index)
    return data

def main(project_root):
    smiles_path = Path(project_root) / "data" / "raw" / "drugs" / "223drugs_pubchem_smiles.txt"
    dest_path = Path(project_root) / "data" / "processed" / "drug_graphs.pt"
    
    if not smiles_path.exists():
        logger.error(f"SMILES file not found at {smiles_path}")
        return
        
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    
    graphs = {}
    valid_count = 0
    invalid_count = 0
    
    logger.info("Generating molecular graphs from SMILES...")
    with open(smiles_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                pubchem_id, smiles = parts[0], parts[1]
                graph = smiles_to_graph(smiles)
                if graph is not None:
                    graphs[pubchem_id] = graph
                    valid_count += 1
                else:
                    logger.warning(f"Failed to parse SMILES for PubChem ID {pubchem_id}")
                    invalid_count += 1
                    
    logger.info(f"Successfully generated {valid_count} graphs. ({invalid_count} failed)")
    
    torch.save(graphs, dest_path)
    logger.info(f"Saved drug graphs to {dest_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", type=str, default=".")
    args = parser.parse_args()
    main(args.project_root)
