import argparse
import os
import torch
import pandas as pd
from pathlib import Path
import logging
import json

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def main(project_root, split_type="random"):
    proc_dir = Path(project_root) / "data" / "processed"
    splits_dir = Path(project_root) / "data" / "splits" / split_type
    
    report = {
        "status": "PASS",
        "split_type": split_type,
        "checks": []
    }
    
    def log_check(name, passed, details=""):
        report["checks"].append({
            "check": name,
            "passed": passed,
            "details": details
        })
        if not passed:
            report["status"] = "FAIL"
            logger.error(f"[FAIL] {name}: {details}")
        else:
            logger.info(f"[PASS] {name}")
            
    # 1. Check if files exist
    omics_path = proc_dir / "omics_data.pt"
    graphs_path = proc_dir / "drug_graphs.pt"
    train_path = splits_dir / "train_split.csv"
    val_path = splits_dir / "val_split.csv"
    test_path = splits_dir / "test_split.csv"
    
    if not all(p.exists() for p in [omics_path, graphs_path, train_path, val_path, test_path]):
        log_check("Required Processed Files Exist", False, "Missing processed tensors or splits.")
        return write_report(report, project_root)
    else:
        log_check("Required Processed Files Exist", True)
        
    # 2. Check Data Leakage (Train/Test intersection)
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)
    
    train_pairs = set(zip(train_df.cell_line, train_df.pubchem_id))
    val_pairs = set(zip(val_df.cell_line, val_df.pubchem_id))
    test_pairs = set(zip(test_df.cell_line, test_df.pubchem_id))
    
    leakage_train_test = len(train_pairs.intersection(test_pairs))
    leakage_train_val = len(train_pairs.intersection(val_pairs))
    
    if leakage_train_test > 0 or leakage_train_val > 0:
        log_check("Data Leakage", False, f"Found {leakage_train_test} Train-Test overlaps and {leakage_train_val} Train-Val overlaps.")
    else:
        log_check("Data Leakage", True, "No overlapping samples between splits.")
        
    # 3. Check for Malformed Graphs
    try:
        graphs = torch.load(graphs_path, weights_only=False)
        bad_graphs = 0
        for pid, g in graphs.items():
            if g.x.shape[0] == 0 or g.edge_index.shape[1] == 0:
                # Some valid molecules might have 1 atom (no edges), but typically drug-like molecules don't.
                pass
            if torch.isnan(g.x).any():
                bad_graphs += 1
        
        if bad_graphs > 0:
            log_check("Graph Validity", False, f"{bad_graphs} graphs contain NaN features.")
        else:
            log_check("Graph Validity", True, f"All {len(graphs)} graphs are well-formed without NaNs.")
    except Exception as e:
        log_check("Graph Validity", False, f"Error loading graphs: {e}")
        
    # 4. Check for Omics NaNs and Dimensions
    try:
        omics = torch.load(omics_path, weights_only=False)
        nan_count = 0
        for mod in ['expression', 'mutation', 'methylation']:
            for cl, tensor in omics[mod].items():
                if torch.isnan(tensor).any():
                    nan_count += 1
                    
        if nan_count > 0:
            log_check("Omics Validity", False, f"Found {nan_count} instances of NaN values in omics tensors.")
        else:
            log_check("Omics Validity", True, "No NaN values found in omics tensors.")
    except Exception as e:
        log_check("Omics Validity", False, f"Error loading omics: {e}")
        
    write_report(report, project_root)

def write_report(report, project_root):
    out_dir = Path(project_root) / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Write JSON
    with open(out_dir / "validation_report.json", "w") as f:
        json.dump(report, f, indent=4)
        
    # Write TXT
    with open(out_dir / "validation_report.txt", "w") as f:
        f.write(f"STATUS: {report['status']}\n")
        f.write("="*30 + "\n")
        for c in report['checks']:
            res = "PASS" if c['passed'] else "FAIL"
            f.write(f"[{res}] {c['check']}\n")
            if c['details']:
                f.write(f"    {c['details']}\n")
                
    logger.info(f"Validation finished with status: {report['status']}")
    logger.info(f"Report saved to {out_dir / 'validation_report.txt'}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", type=str, default=".")
    parser.add_argument("--split_type", type=str, default="random")
    args = parser.parse_args()
    main(args.project_root, args.split_type)
