import argparse
import os
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
import pandas as pd
import numpy as np
from pathlib import Path
import logging
import sys

# Ensure the root project directory is in the Python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

# Import custom architecture and dataset
from models.deepcdr import DeepCDR
from train import DeepCDRDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    project_root = Path(args.project_root)
    proc_dir = project_root / "data" / "processed"
    raw_dir = project_root / "data" / "raw"
    splits_dir = project_root / "data" / "splits" / args.split_type
    exp_dir = project_root / "experiments" / f"baseline_deepcdr_{args.split_type}"
    explain_dir = project_root / "experiments" / "explainability"
    
    explain_dir.mkdir(parents=True, exist_ok=True)
    
    model_path = exp_dir / "best_model.pt"
    if not model_path.exists():
        logger.error(f"Trained model not found at {model_path}. Train the model first!")
        return
        
    logger.info("Loading preprocessed tensors...")
    omics_data = torch.load(proc_dir / "omics_data.pt", weights_only=False)
    drug_graphs = torch.load(proc_dir / "drug_graphs.pt", weights_only=False)
    test_df = pd.read_csv(splits_dir / "test_split.csv")
    
    # Grab gene names from the raw CSV header
    exp_csv_path = raw_dir / "expression" / "genomic_expression_561celllines_697genes_demap_features.csv"
    if not exp_csv_path.exists():
        logger.error("Raw expression CSV not found for gene mapping.")
        return
    gene_names = pd.read_csv(exp_csv_path, index_col=0, nrows=0).columns.tolist()
    
    # Initialize Model
    dims = omics_data['dimensions']
    model = DeepCDR(
        exp_dim=dims['expression'], 
        mut_dim=dims['mutation'], 
        meth_dim=dims['methylation'],
        use_exp=True, use_mut=True, use_meth=True, gnn_type=args.gnn_type
    ).to(device)
    
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    
    # Saliency analysis (Integrated gradients / standard gradients)
    # We will accumulate the absolute gradients of the expression input across the test set
    test_ds = DeepCDRDataset(test_df, omics_data, drug_graphs)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)
    
    global_importance = torch.zeros(dims['expression']).to(device)
    
    logger.info("Computing Feature Importance (Saliency) across test set...")
    for batch in test_loader:
        drug = batch['drug'].to(device)
        exp = batch['exp'].to(device)
        mut = batch['mut'].to(device)
        meth = batch['meth'].to(device)
        
        # Enable gradients for expression input
        exp.requires_grad = True
        
        # Forward pass
        ic50_pred = model(drug, exp, mut, meth)
        
        # We want to see what drives the prediction heavily. 
        # Summing predictions and backwarding will accumulate gradients.
        ic50_pred.sum().backward()
        
        # Accumulate absolute gradients (mean across batch)
        batch_importance = exp.grad.abs().mean(dim=0)
        global_importance += batch_importance
        
    # Average over batches
    global_importance /= len(test_loader)
    
    importance_scores = global_importance.cpu().numpy()
    
    # Sort genes by importance
    importance_df = pd.DataFrame({
        'Gene': gene_names,
        'Importance_Score': importance_scores
    }).sort_values(by='Importance_Score', ascending=False)
    
    top_k = args.top_k
    top_genes_df = importance_df.head(top_k)
    logger.info(f"Top {top_k} important genes identified.")
    
    # Save importance scores
    importance_df.to_csv(explain_dir / "gene_importance_scores.csv", index=False)
    
    top_genes_list = top_genes_df['Gene'].tolist()
    
    # --- Biological Pathway Analysis ---
    try:
        import gseapy as gp
    except ImportError:
        logger.error("gseapy is not installed. To run pathway analysis, please run: !pip install gseapy")
        logger.info(f"Top genes saved to {explain_dir}/gene_importance_scores.csv")
        return
        
    logger.info("Running Pathway Enrichment Analysis (Enrichr) on Top Genes...")
    try:
        enr = gp.enrichr(gene_list=top_genes_list,
                         gene_sets=['KEGG_2021_Human', 'Reactome_2022'],
                         organism='human',
                         outdir=str(explain_dir / "enrichr_results"),
                         cutoff=0.05)
                         
        results_df = enr.results
        significant_pathways = results_df[results_df['Adjusted P-value'] < 0.05]
        
        logger.info(f"Found {len(significant_pathways)} significant pathways!")
        pathways_out = explain_dir / "significant_pathways.csv"
        significant_pathways.to_csv(pathways_out, index=False)
        
        logger.info(f"Pathway results saved to {pathways_out}")
    except Exception as e:
        logger.error(f"Enrichr API failed: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", type=str, default=".")
    parser.add_argument("--split_type", type=str, default="random")
    parser.add_argument("--gnn_type", type=str, default="gcn")
    parser.add_argument("--top_k", type=int, default=100, help="Number of top genes to analyze for pathways")
    args = parser.parse_args()
    main(args)
