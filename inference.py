import os
import sys
import torch
import pandas as pd
from pathlib import Path
from torch_geometric.data import Batch

# Import model and utils
from models.deepcdr import DeepCDR
from scripts.build_drug_graphs import smiles_to_graph

class DeepCDRInference:
    def __init__(self, project_root="."):
        self.project_root = Path(project_root)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load precomputed omics data (to serve predictions for known cell lines)
        omics_path = self.project_root / "data" / "processed" / "omics_data.pt"
        if not omics_path.exists():
            raise FileNotFoundError("omics_data.pt not found! Ensure preprocessing is run.")
            
        self.omics_data = torch.load(omics_path, weights_only=False, map_location='cpu')
        
        # Available cell lines (intersection)
        self.exp_dict = self.omics_data['expression']
        self.mut_dict = self.omics_data['mutation']
        self.meth_dict = self.omics_data['methylation']
        self.cell_lines = sorted(list(self.exp_dict.keys() & self.mut_dict.keys() & self.meth_dict.keys()))
        
        # We will load the model lazily when predicting
        self.model = None
        self.current_gnn = None
        
    def get_available_cell_lines(self):
        return self.cell_lines

    def _load_model(self, gnn_type):
        """Loads the trained PyTorch model dynamically based on selected architecture."""
        if self.model is not None and self.current_gnn == gnn_type:
            return # Already loaded
            
        dims = self.omics_data['dimensions']
        self.model = DeepCDR(
            exp_dim=dims['expression'],
            mut_dim=dims['mutation'],
            meth_dim=dims['methylation'],
            gnn_type=gnn_type
        ).to(self.device)
        
        # In our project, experiments are saved in specific folders
        # Fallback to random if custom not found
        model_path = self.project_root / "experiments" / "baseline_deepcdr_random" / "best_model.pt"
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found at {model_path}. Train the model first!")
            
        self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
        self.model.eval()
        self.current_gnn = gnn_type

    def predict(self, cell_line_id, smiles, gnn_type="gcn"):
        """Runs a forward pass of the model for a single cell line and drug SMILES."""
        self._load_model(gnn_type)
        
        # 1. Prepare Drug Graph
        drug_data = smiles_to_graph(smiles)
        if drug_data is None:
            raise ValueError("Invalid SMILES string!")
            
        # PyG requires graph to be batched even if batch size = 1
        drug_batch = Batch.from_data_list([drug_data]).to(self.device)
        
        # 2. Prepare Omics Tensors
        if cell_line_id not in self.cell_lines:
            raise ValueError(f"Cell line {cell_line_id} not found in omics data.")
            
        exp_tensor = self.exp_dict[cell_line_id].unsqueeze(0).to(self.device)
        mut_tensor = self.mut_dict[cell_line_id].unsqueeze(0).to(self.device)
        meth_tensor = self.meth_dict[cell_line_id].unsqueeze(0).to(self.device)
        
        # 3. Predict
        with torch.no_grad():
            ic50_pred = self.model(drug_batch, exp_tensor, mut_tensor, meth_tensor)
            
        return ic50_pred.item()
