import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, global_max_pool

class DrugGCN(nn.Module):
    def __init__(self, num_node_features=72, hidden_dim=256, output_dim=256):
        super(DrugGCN, self).__init__()
        # DeepCDR originally uses 4 GCN layers
        self.conv1 = GCNConv(num_node_features, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.conv3 = GCNConv(hidden_dim, hidden_dim)
        self.conv4 = GCNConv(hidden_dim, hidden_dim)
        
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x, edge_index, batch):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        x = F.relu(self.conv4(x, edge_index))
        
        # Global pooling across all nodes in the graph to get a fixed-size vector
        x = global_max_pool(x, batch) 
        x = F.relu(self.fc(x))
        return x

class DrugGAT(nn.Module):
    def __init__(self, num_node_features=72, hidden_dim=64, heads=4, output_dim=256):
        super(DrugGAT, self).__init__()
        # Graph Attention Network: hidden_dim * heads = 256
        self.conv1 = GATConv(num_node_features, hidden_dim, heads=heads)
        self.conv2 = GATConv(hidden_dim * heads, hidden_dim, heads=heads)
        self.conv3 = GATConv(hidden_dim * heads, hidden_dim, heads=heads)
        self.conv4 = GATConv(hidden_dim * heads, hidden_dim, heads=heads)
        
        self.fc = nn.Linear(hidden_dim * heads, output_dim)
        
    def forward(self, x, edge_index, batch):
        x = F.elu(self.conv1(x, edge_index))
        x = F.elu(self.conv2(x, edge_index))
        x = F.elu(self.conv3(x, edge_index))
        x = F.elu(self.conv4(x, edge_index))
        
        # Global max pooling
        x = global_max_pool(x, batch)
        x = F.relu(self.fc(x))
        return x

class OmicsCNN(nn.Module):
    def __init__(self, input_dim, output_dim=100):
        super(OmicsCNN, self).__init__()
        # PyTorch Conv1d expects input shape (batch_size, channels, length)
        # We start with 1 channel.
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=5, stride=2)
        self.pool1 = nn.MaxPool1d(kernel_size=3)
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, stride=2)
        self.pool2 = nn.MaxPool1d(kernel_size=3)
        self.conv3 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=5, stride=2)
        self.pool3 = nn.MaxPool1d(kernel_size=3)
        
        # Calculate flattened dimension dynamically by passing a dummy tensor
        dummy = torch.zeros(1, 1, input_dim)
        dummy = self.pool1(F.relu(self.conv1(dummy)))
        dummy = self.pool2(F.relu(self.conv2(dummy)))
        dummy = self.pool3(F.relu(self.conv3(dummy)))
        flattened_dim = dummy.view(1, -1).size(1)
        
        self.fc = nn.Linear(flattened_dim, output_dim)
        
    def forward(self, x):
        # x is originally (batch_size, seq_len). Reshape to (batch, 1, seq_len)
        x = x.unsqueeze(1)
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = self.pool3(F.relu(self.conv3(x)))
        
        x = torch.flatten(x, start_dim=1)
        x = F.relu(self.fc(x))
        return x

class DeepCDR(nn.Module):
    def __init__(self, exp_dim, mut_dim, meth_dim, 
                 use_exp=True, use_mut=True, use_meth=True, gnn_type='gcn'):
        super(DeepCDR, self).__init__()
        
        self.use_exp = use_exp
        self.use_mut = use_mut
        self.use_meth = use_meth
        
        # Drug Branch (GCN vs GAT)
        if gnn_type.lower() == 'gat':
            self.drug_encoder = DrugGAT(num_node_features=72, hidden_dim=64, heads=4, output_dim=256)
        else:
            self.drug_encoder = DrugGCN(num_node_features=72, hidden_dim=256, output_dim=256)
        
        # Omics Branches
        if self.use_exp:
            self.exp_encoder = OmicsCNN(input_dim=exp_dim, output_dim=100)
        if self.use_mut:
            self.mut_encoder = OmicsCNN(input_dim=mut_dim, output_dim=100)
        if self.use_meth:
            self.meth_encoder = OmicsCNN(input_dim=meth_dim, output_dim=100)
            
        # Integration Dimension Calculation
        concat_dim = 256 # Always include drug
        if self.use_exp: concat_dim += 100
        if self.use_mut: concat_dim += 100
        if self.use_meth: concat_dim += 100
        
        # Final Prediction Head
        self.fc1 = nn.Linear(concat_dim, 300)
        self.dropout = nn.Dropout(0.1)
        self.fc2 = nn.Linear(300, 1) # Output is continuous IC50
        
    def forward(self, drug_graph, exp=None, mut=None, meth=None):
        # Encode drug
        drug_rep = self.drug_encoder(drug_graph.x, drug_graph.edge_index, drug_graph.batch)
        
        reps = [drug_rep]
        
        # Encode omics if provided and configured
        if self.use_exp and exp is not None:
            reps.append(self.exp_encoder(exp))
            
        if self.use_mut and mut is not None:
            reps.append(self.mut_encoder(mut))
            
        if self.use_meth and meth is not None:
            reps.append(self.meth_encoder(meth))
            
        # Concatenate multi-modal representations
        x = torch.cat(reps, dim=1)
        
        # Predict IC50
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        out = self.fc2(x)
        
        return out.squeeze(1)
