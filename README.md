# DeepCDR Modernization & Research Extensions

This project reproduces the [DeepCDR framework](https://github.com/kimmo1019/DeepCDR) (Bioinformatics, 2020) for predicting cancer drug response using a hybrid Graph Convolutional Network (GCN) and 1D Convolutional Neural Networks (1D-CNNs) on multi-omics data. 

The original codebase was written in Keras 2.1.4 and TensorFlow 1.13.1, making it incompatible with modern cloud environments. This repository implements a modernized, fully Kaggle-compatible research pipeline using **PyTorch** and **PyTorch Geometric (PyG)**, and includes a systematic suite for research extensions (e.g., Attention mechanisms, Omics ablation studies).

## Project Structure

```text
deepcdr-project/
├── data/
│   ├── raw/                  # Downloaded raw and preprocessed CCLE/GDSC matrices
│   ├── processed/            # PyTorch dataset objects and aligned omics
│   └── splits/               # Train/val/test split indices
├── configs/
│   └── data_config.yaml      # Configuration for automated downloading
├── scripts/
│   ├── download_data.py      # Automated downloading script
│   ├── preprocess.py         # (Phase 2) Data alignment and normalization
│   ├── build_drug_graphs.py  # (Phase 2) Graph generation via RDKit/PyG
│   └── validate_data.py      # (Phase 2) Leakage & format validation
├── models/                   # PyTorch Modules (DeepCDR Baseline, GAT, etc.)
├── experiments/              # Logs, checkpoints, and evaluation metrics
└── notebooks/                # Exploratory Data Analysis & Visualization
```

## Running on Kaggle

This pipeline is specifically designed to run on **Kaggle Notebooks**.

### 1. Environment Setup

Kaggle notebooks already come with PyTorch and PyTorch Geometric installed. No administrator privileges are required.

### 2. Downloading Data

Instead of manually downloading and uploading gigabytes of data, simply run the automated download script. It will read `configs/data_config.yaml`, fetch the preprocessed DeepCDR data matrices directly from the original GitHub repository, verify their integrity, and extract them appropriately.

In a Kaggle Notebook cell, run:

```bash
# 1. Install pyyaml if not already present
pip install pyyaml

# 2. Run the downloader
python scripts/download_data.py --project_root .
```

*Note on Kaggle paths: In Kaggle, your current working directory is usually `/kaggle/working/`. You can clone this repository directly into `/kaggle/working/deepcdr-project/` and run the script from there.*

### 3. Preprocessing & Graph Generation (Phase 2)

After downloading the data, you must align the biological samples and generate the molecular graphs. DeepCDR originally used `.hkl` (hickle) files which are deprecated and break in modern environments. We use `rdkit` and `torch_geometric` to generate pristine molecular graphs directly from SMILES strings.

```bash
# Generate PyG drug graphs
python scripts/build_drug_graphs.py --project_root .

# Align cell lines, drop missing samples, and create Train/Val/Test splits
python scripts/preprocess.py --project_root .

# Strictly validate for data leakage, NaNs, and tensor shapes
python scripts/validate_data.py --project_root .
```

### 4. Training the DeepCDR Baseline (Phase 3)

The architecture is fully modernized in PyTorch. The model combines a 4-layer GCN for drug graphs and parallel 1D-CNNs for the omics data.

Run the baseline training using the standard random split:

```bash
python train.py --project_root . --split_type random --epochs 50 --batch_size 256
```

### 5. Research Extensions & Generalization (RQ2 - RQ5)

#### Generalization & Cold-Start Experiments (RQ5)
To truly test if the model learns underlying biology instead of just memorizing the dataset, we generated strict holdout sets during preprocessing. You can train and evaluate on them by changing the `--split_type`:

```bash
# Cell-Line Holdout: Test on cancer cell lines completely unseen during training
python train.py --split_type cell_blind

# Drug Holdout: Test on drugs completely unseen during training
python train.py --split_type drug_blind

# Cold-Start: Test on pairs where BOTH the cell line and drug are unseen
python train.py --split_type cold_start
```

#### Omics Ablation Studies (RQ2)
The codebase natively supports testing the contribution of each omics modality (ablation). For example, to train using ONLY Gene Expression + Drug Graphs (excluding Mutation and Methylation):

```bash
python train.py --split_type random --no_mut --no_meth
```

#### Advanced GNN Architectures (RQ1 / Extension 2)
The original DeepCDR uses Graph Convolutional Networks (GCN). We have implemented **Graph Attention Networks (GAT)** to see if learning edge weights (attention) improves drug representation. You can swap architectures seamlessly:

```bash
# Train using Graph Attention Networks (GAT)
python train.py --split_type random --gnn_type gat
```

#### Explainable AI & Biological Pathway Analysis (RQ3 & RQ4)
Once the model is trained, you can peek inside the "black box" to determine which genes the neural network relies on most heavily for its IC50 predictions. The script calculates gradient-based saliency scores across the test set and queries biological databases (KEGG/Reactome) using `gseapy`.

*First, install the bioinformatics package in your Kaggle notebook:*
```bash
pip install gseapy
```

*Then run the explainability pipeline:*
```bash
python scripts/explain_biology.py --split_type random --gnn_type gcn --top_k 100
```
This will generate `experiments/explainability/gene_importance_scores.csv` and `experiments/explainability/significant_pathways.csv`.
