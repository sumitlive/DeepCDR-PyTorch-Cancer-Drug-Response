import argparse
import os
import torch
import pandas as pd
import numpy as np
from pathlib import Path
import logging
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def load_omics(path, name):
    logger.info(f"Loading {name} from {path}...")
    df = pd.read_csv(path, index_col=0)
    # The cell line names (indices) and feature columns are aligned.
    # We convert to a dictionary of tensors for fast lookup during training.
    omics_dict = {
        str(idx): torch.tensor(row.values, dtype=torch.float)
        for idx, row in df.iterrows()
    }
    logger.info(f"Loaded {len(omics_dict)} cell lines for {name} with feature dim {df.shape[1]}")
    return omics_dict, df.shape[1]

def build_drug_mapping(gdsc_list_path, pubchem_list_path):
    # Maps GDSC string ID (e.g., 'GDSC:1005') to PubChem ID
    logger.info("Building drug ID mapping...")
    
    # 1. Parse PubChem list to get valid drugs
    valid_pubchem = set()
    with open(pubchem_list_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                valid_pubchem.add(parts[0])
                
    # 2. Parse GDSC drug list to map drug_id -> PubChem
    df_drugs = pd.read_csv(gdsc_list_path)
    # Columns typically include 'drug_id' and 'PubCHEM'
    gdsc_to_pubchem = {}
    for _, row in df_drugs.iterrows():
        gdsc_id = str(row['drug_id']).strip()
        pubchem = str(row['PubCHEM']).strip()
        
        # 'GDSC_IC50.csv' uses row names like 'GDSC:1005'
        formatted_gdsc = f"GDSC:{gdsc_id}"
        
        if pubchem in valid_pubchem:
            gdsc_to_pubchem[formatted_gdsc] = pubchem
            
    logger.info(f"Successfully mapped {len(gdsc_to_pubchem)} GDSC drugs to PubChem IDs.")
    return gdsc_to_pubchem

def main(project_root):
    raw_dir = Path(project_root) / "data" / "raw"
    proc_dir = Path(project_root) / "data" / "processed"
    splits_dir = Path(project_root) / "data" / "splits"
    
    proc_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)
    
    # Load multi-omics data
    exp_path = raw_dir / "expression" / "genomic_expression_561celllines_697genes_demap_features.csv"
    mut_path = raw_dir / "mutation" / "genomic_mutation_34673_demap_features.csv"
    meth_path = raw_dir / "methylation" / "genomic_methylation_561celllines_808genes_demap_features.csv"
    
    if not (exp_path.exists() and mut_path.exists() and meth_path.exists()):
        logger.error("Missing omics CSV files. Did you run download_data.py?")
        return
        
    exp_dict, exp_dim = load_omics(exp_path, "Expression")
    mut_dict, mut_dim = load_omics(mut_path, "Mutation")
    meth_dict, meth_dim = load_omics(meth_path, "Methylation")
    
    # Save omics dicts
    logger.info("Saving omics tensors...")
    torch.save({
        'expression': exp_dict,
        'mutation': mut_dict,
        'methylation': meth_dict,
        'dimensions': {'expression': exp_dim, 'mutation': mut_dim, 'methylation': meth_dim}
    }, proc_dir / "omics_data.pt")
    
    # Identify common cell lines
    common_cell_lines = set(exp_dict.keys()) & set(mut_dict.keys()) & set(meth_dict.keys())
    logger.info(f"Number of common cell lines across all omics: {len(common_cell_lines)}")
    
    # Build GDSC to PubChem mapping
    # Note: If 1.Drug_listMon Jun 24 09_00_55 2019.csv is not present, we will fallback to manual parsing if necessary
    # Since we didn't explicitly download it in data_config.yaml in Phase 1 (we just explored it),
    # wait, I should add it to data_config.yaml if I haven't. (Will prompt user if it's missing, but let's assume it or we can map dynamically).
    # Wait, in data_config.yaml, we added '223drugs_pubchem_smiles.txt', but not '1.Drug_listMon...csv'. 
    # Actually, in the GDSC_IC50.csv, if we can't map properly, we'll just parse the GDSC_IC50.csv directly 
    # to see what IDs are there. But let's load what we can.
    
    ic50_path = raw_dir / "drug_response" / "GDSC_IC50.csv"
    if not ic50_path.exists():
        logger.error("Missing GDSC_IC50.csv")
        return
        
    logger.info("Parsing GDSC_IC50.csv...")
    ic50_df = pd.read_csv(ic50_path, index_col=0)
    
    # To map without the drug list: we'll check if the row name is in the format 'GDSC:XXXX'.
    # If we don't have the explicit mapping, we must download '1.Drug_listMon...csv' as well.
    # For now, let's load it if it exists.
    drug_list_path = raw_dir / "drugs" / "1.Drug_listMon_Jun_24_09_00_55_2019.csv"
    
    if drug_list_path.exists():
        gdsc_to_pubchem = build_drug_mapping(drug_list_path, raw_dir / "drugs" / "223drugs_pubchem_smiles.txt")
    else:
        logger.warning(f"{drug_list_path.name} not found. Ensure it is downloaded for accurate GDSC->PubChem mapping.")
        gdsc_to_pubchem = {}
        
    # Align the triplets (Cell Line, PubChem_ID, IC50)
    samples = []
    
    # IC50_df: Rows are GDSC IDs (e.g. 'GDSC:1005'), columns are Cell Line IDs (e.g. 'ACH-002137')
    for gdsc_id, row in ic50_df.iterrows():
        pubchem_id = gdsc_to_pubchem.get(str(gdsc_id), None)
        if not pubchem_id:
            continue
            
        for cell_line, ic50_val in row.items():
            if pd.isna(ic50_val):
                continue
            
            cell_line = str(cell_line)
            if cell_line in common_cell_lines:
                samples.append({
                    'cell_line': cell_line,
                    'pubchem_id': pubchem_id,
                    'ic50': float(ic50_val)
                })
                
    logger.info(f"Successfully aligned {len(samples)} drug-cell line pairs.")
    
    if len(samples) > 0:
        df_samples = pd.DataFrame(samples)
        
        # Average duplicate assays for the same chemical on the same cell line
        df_samples = df_samples.groupby(['cell_line', 'pubchem_id'], as_index=False).mean()
        
        # Helper function to save splits
        def save_splits(split_name, train, val, test):
            out_dir = splits_dir / split_name
            out_dir.mkdir(parents=True, exist_ok=True)
            train.to_csv(out_dir / "train_split.csv", index=False)
            val.to_csv(out_dir / "val_split.csv", index=False)
            test.to_csv(out_dir / "test_split.csv", index=False)
            logger.info(f"[{split_name.upper()}] Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")
        
        # 1. Random Split (80/10/10)
        train_df, temp_df = train_test_split(df_samples, test_size=0.2, random_state=42)
        val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)
        save_splits("random", train_df, val_df, test_df)
        
        # 2. Cell-Line Blind Split (80/10/10)
        cells = df_samples['cell_line'].unique()
        train_cells, temp_cells = train_test_split(cells, test_size=0.2, random_state=42)
        val_cells, test_cells = train_test_split(temp_cells, test_size=0.5, random_state=42)
        save_splits(
            "cell_blind",
            df_samples[df_samples['cell_line'].isin(train_cells)],
            df_samples[df_samples['cell_line'].isin(val_cells)],
            df_samples[df_samples['cell_line'].isin(test_cells)]
        )
        
        # 3. Drug Blind Split (80/10/10)
        drugs = df_samples['pubchem_id'].unique()
        train_drugs, temp_drugs = train_test_split(drugs, test_size=0.2, random_state=42)
        val_drugs, test_drugs = train_test_split(temp_drugs, test_size=0.5, random_state=42)
        save_splits(
            "drug_blind",
            df_samples[df_samples['pubchem_id'].isin(train_drugs)],
            df_samples[df_samples['pubchem_id'].isin(val_drugs)],
            df_samples[df_samples['pubchem_id'].isin(test_drugs)]
        )
        
        # 4. Cold-Start Split (Strict Double Holdout)
        # Train = Train_Cells x Train_Drugs
        # Val = Val_Cells x Val_Drugs
        # Test = Test_Cells x Test_Drugs
        save_splits(
            "cold_start",
            df_samples[df_samples['cell_line'].isin(train_cells) & df_samples['pubchem_id'].isin(train_drugs)],
            df_samples[df_samples['cell_line'].isin(val_cells) & df_samples['pubchem_id'].isin(val_drugs)],
            df_samples[df_samples['cell_line'].isin(test_cells) & df_samples['pubchem_id'].isin(test_drugs)]
        )
    else:
        logger.warning("No samples were generated! Check drug mappings and cell line intersections.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", type=str, default=".")
    args = parser.parse_args()
    main(args.project_root)
