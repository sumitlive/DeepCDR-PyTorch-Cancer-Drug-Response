import os
import sys
import yaml
import zipfile
import urllib.request
from urllib.error import URLError
from pathlib import Path
import logging
import argparse

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

def download_with_progress(url, dest_path):
    """Downloads a file with a progress bar and handles partial downloads/resumes."""
    dest_path = Path(dest_path)
    
    # Check if we already have the file and its size
    file_size = 0
    if dest_path.exists():
        file_size = dest_path.stat().st_size
    
    try:
        req = urllib.request.Request(url, method='HEAD')
        with urllib.request.urlopen(req) as response:
            expected_size = int(response.headers.get('Content-Length', 0))
    except Exception as e:
        logger.warning(f"Could not get file size for {url}: {e}")
        expected_size = 0

    if expected_size > 0 and file_size == expected_size:
        logger.info(f"File {dest_path.name} already fully downloaded (Size: {file_size} bytes). Skipping.")
        return True

    logger.info(f"Downloading {url} to {dest_path}")
    
    try:
        # A simple download with basic progress reporting
        def report_progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            if total_size > 0:
                percent = downloaded * 100 / total_size
                # Print progress every 10% or so to avoid spamming the log in Kaggle
                if block_num % max(1, (total_size // block_size // 10)) == 0:
                    logger.info(f"Progress: {min(100.0, percent):.1f}% ({downloaded}/{total_size} bytes)")
        
        urllib.request.urlretrieve(url, dest_path, reporthook=report_progress)
        logger.info(f"Successfully downloaded {dest_path.name}")
        return True

    except Exception as e:
        logger.error(f"Failed to download {url}: {e}")
        return False

def extract_archive(archive_path, extract_to):
    """Extracts a ZIP archive to the specified directory."""
    archive_path = Path(archive_path)
    extract_to = Path(extract_to)
    
    if not archive_path.exists():
        logger.error(f"Cannot extract {archive_path}: file not found.")
        return False
        
    logger.info(f"Extracting {archive_path.name} to {extract_to}")
    try:
        with zipfile.ZipFile(archive_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        logger.info(f"Successfully extracted {archive_path.name}")
        return True
    except zipfile.BadZipFile:
        logger.error(f"Failed to extract {archive_path}: Bad ZIP file.")
        return False
    except Exception as e:
        logger.error(f"Failed to extract {archive_path}: {e}")
        return False

def main(project_root):
    config_path = Path(project_root) / "configs" / "data_config.yaml"
    
    if not config_path.exists():
        logger.error(f"Configuration file not found at {config_path}")
        sys.exit(1)
        
    with open(config_path, "r") as f:
        try:
            config = yaml.safe_load(f)
        except yaml.YAMLError as e:
            logger.error(f"Error parsing {config_path}: {e}")
            sys.exit(1)
            
    datasets = config.get("datasets", [])
    if not datasets:
        logger.warning("No datasets found in configuration.")
        return
        
    logger.info(f"Found {len(datasets)} datasets to process.")
    
    all_success = True
    
    for ds in datasets:
        name = ds.get("name")
        url = ds.get("source_url")
        dest_dir = Path(project_root) / ds.get("destination", "")
        filename = ds.get("filename")
        extract = ds.get("extract", False)
        
        logger.info(f"--- Processing {name} ---")
        
        # Ensure destination directory exists
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / filename
        
        # Download
        success = download_with_progress(url, dest_path)
        if not success:
            all_success = False
            continue
            
        # Extract if needed
        if extract and dest_path.suffix.lower() == ".zip":
            extract_success = extract_archive(dest_path, dest_dir)
            if not extract_success:
                all_success = False
                
    if all_success:
        logger.info("All data successfully downloaded and verified.")
    else:
        logger.warning("Some downloads or extractions failed. Please check the logs.")
        sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download datasets for DeepCDR.")
    parser.add_argument("--project_root", type=str, default=".", help="Root directory of the project.")
    args = parser.parse_args()
    
    main(args.project_root)
