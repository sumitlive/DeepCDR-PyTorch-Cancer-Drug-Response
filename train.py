import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset
from torch_geometric.loader import DataLoader
import pandas as pd
from pathlib import Path
import logging
from scipy.stats import pearsonr
import numpy as np

# Import our custom architecture
from models.deepcdr import DeepCDR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

class DeepCDRDataset(Dataset):
    def __init__(self, split_df, omics_dict, graphs_dict):
        self.samples = split_df.to_dict('records')
        self.omics = omics_dict
        self.graphs = graphs_dict
        
    def __len__(self):
        return len(self.samples)
        
    def __getitem__(self, idx):
        sample = self.samples[idx]
        cell_line = str(sample['cell_line'])
        pubchem_id = str(sample['pubchem_id'])
        ic50 = float(sample['ic50'])
        
        # Get PyG Graph
        drug_graph = self.graphs[pubchem_id].clone()
        
        # Get Omics Tensors
        exp = self.omics['expression'][cell_line]
        mut = self.omics['mutation'][cell_line]
        meth = self.omics['methylation'][cell_line]
        
        # The torch_geometric DataLoader will automatically batch 'drug_graph'
        # and standard tensors returned in a tuple/dict.
        return {
            'drug': drug_graph,
            'exp': exp,
            'mut': mut,
            'meth': meth,
            'ic50': torch.tensor(ic50, dtype=torch.float)
        }

def train_one_epoch(model, dataloader, optimizer, criterion, device, use_exp, use_mut, use_meth):
    model.train()
    total_loss = 0
    
    for batch in dataloader:
        optimizer.zero_grad()
        
        drug = batch['drug'].to(device)
        exp = batch['exp'].to(device) if use_exp else None
        mut = batch['mut'].to(device) if use_mut else None
        meth = batch['meth'].to(device) if use_meth else None
        ic50_true = batch['ic50'].to(device)
        
        ic50_pred = model(drug, exp, mut, meth)
        loss = criterion(ic50_pred, ic50_true)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * batch['ic50'].size(0)
        
    return total_loss / len(dataloader.dataset)

def evaluate(model, dataloader, criterion, device, use_exp, use_mut, use_meth):
    model.eval()
    total_loss = 0
    
    y_true = []
    y_pred = []
    
    with torch.no_grad():
        for batch in dataloader:
            drug = batch['drug'].to(device)
            exp = batch['exp'].to(device) if use_exp else None
            mut = batch['mut'].to(device) if use_mut else None
            meth = batch['meth'].to(device) if use_meth else None
            ic50_true = batch['ic50'].to(device)
            
            ic50_pred = model(drug, exp, mut, meth)
            loss = criterion(ic50_pred, ic50_true)
            
            total_loss += loss.item() * batch['ic50'].size(0)
            
            y_true.extend(ic50_true.cpu().numpy())
            y_pred.extend(ic50_pred.cpu().numpy())
            
    avg_loss = total_loss / len(dataloader.dataset)
    rmse = np.sqrt(avg_loss)
    
    # Calculate Pearson Correlation
    if len(y_true) > 1:
        pearson_corr, _ = pearsonr(y_true, y_pred)
    else:
        pearson_corr = 0.0
        
    return rmse, pearson_corr

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    proc_dir = Path(args.project_root) / "data" / "processed"
    splits_dir = Path(args.project_root) / "data" / "splits" / args.split_type
    
    # Save experiments into a specific folder based on the split type
    exp_dir = Path(args.project_root) / "experiments" / f"baseline_deepcdr_{args.split_type}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    
    # Load Data
    logger.info("Loading preprocessed tensors...")
    omics_data = torch.load(proc_dir / "omics_data.pt", weights_only=False)
    drug_graphs = torch.load(proc_dir / "drug_graphs.pt", weights_only=False)
    
    train_df = pd.read_csv(splits_dir / "train_split.csv")
    val_df = pd.read_csv(splits_dir / "val_split.csv")
    test_df = pd.read_csv(splits_dir / "test_split.csv")
    
    # Build Datasets and Loaders
    train_ds = DeepCDRDataset(train_df, omics_data, drug_graphs)
    val_ds = DeepCDRDataset(val_df, omics_data, drug_graphs)
    test_ds = DeepCDRDataset(test_df, omics_data, drug_graphs)
    
    # Note: Using PyTorch Geometric's DataLoader to properly batch graph structures
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    
    # Initialize Model
    dims = omics_data['dimensions']
    model = DeepCDR(
        exp_dim=dims['expression'], 
        mut_dim=dims['mutation'], 
        meth_dim=dims['methylation'],
        use_exp=args.use_exp,
        use_mut=args.use_mut,
        use_meth=args.use_meth,
        gnn_type=args.gnn_type
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    
    best_val_pearson = -1.0
    
    logger.info("Starting training...")
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, 
            args.use_exp, args.use_mut, args.use_meth
        )
        
        val_rmse, val_pearson = evaluate(
            model, val_loader, criterion, device,
            args.use_exp, args.use_mut, args.use_meth
        )
        
        logger.info(f"Epoch {epoch:03d} | Train Loss (MSE): {train_loss:.4f} | Val RMSE: {val_rmse:.4f} | Val Pearson: {val_pearson:.4f}")
        
        # Save best model
        if val_pearson > best_val_pearson:
            best_val_pearson = val_pearson
            torch.save(model.state_dict(), exp_dir / "best_model.pt")
            logger.info("  -> Saved new best model!")
            
    # Final Evaluation on Test Set
    logger.info("Evaluating best model on Test Set...")
    model.load_state_dict(torch.load(exp_dir / "best_model.pt", weights_only=True))
    test_rmse, test_pearson = evaluate(
        model, test_loader, criterion, device,
        args.use_exp, args.use_mut, args.use_meth
    )
    
    logger.info(f"Test RMSE: {test_rmse:.4f}")
    logger.info(f"Test Pearson Correlation: {test_pearson:.4f}")
    
    # Save results summary
    with open(exp_dir / "results.txt", "w") as f:
        f.write(f"Test RMSE: {test_rmse:.4f}\n")
        f.write(f"Test Pearson Correlation: {test_pearson:.4f}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", type=str, default=".")
    parser.add_argument("--split_type", type=str, default="random", choices=["random", "cell_blind", "drug_blind", "cold_start"])
    parser.add_argument("--gnn_type", type=str, default="gcn", choices=["gcn", "gat"], help="Type of GNN for drug molecular graph")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    
    # Ablation Flags (RQ2)
    parser.add_argument("--no_exp", dest="use_exp", action="store_false")
    parser.add_argument("--no_mut", dest="use_mut", action="store_false")
    parser.add_argument("--no_meth", dest="use_meth", action="store_false")
    parser.set_defaults(use_exp=True, use_mut=True, use_meth=True)
    
    args = parser.parse_args()
    main(args)
