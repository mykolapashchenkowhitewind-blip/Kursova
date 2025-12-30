print("=== SCRIPT STARTING - IF YOU SEE THIS MESSAGE, THE SCRIPT IS RUNNING ===")

#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script to download the UCI Heart Disease dataset from Kaggle.
This script uses Kaggle API to download the dataset and save it to the data directory.
"""

import os
import sys
import json
import shutil
import tempfile
import zipfile
import platform
import pandas as pd
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

print("=== IMPORTS COMPLETED SUCCESSFULLY ===")

def get_default_kaggle_path():
    """Get the default path where Kaggle API looks for credentials."""
    home_dir = str(Path.home())
    return os.path.join(home_dir, '.kaggle', 'kaggle.json')

def main():
    """Main function to download the UCI Heart Disease dataset."""
    print("\n=== Heart Disease Dataset Download ===\n")
    
    # Get default Kaggle paths for information
    default_kaggle_path = get_default_kaggle_path()
    print(f"INFO: Kaggle API normally looks for credentials at: {default_kaggle_path}")
    
    # Define paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, 'data')
    kaggle_dir = os.path.join(script_dir, '.kaggle')
    kaggle_json_path = os.path.join(kaggle_dir, 'kaggle.json')
    
    print(f"INFO: Current script path: {script_dir}")
    print(f"INFO: Project credentials path: {kaggle_json_path}")
    
    # Check if .kaggle directory exists in the project
    if not os.path.exists(kaggle_dir):
        print(f"ERROR: .kaggle directory not found at {kaggle_dir}")
        print(f"       The script is looking for a directory named '.kaggle' in your project folder")
        sys.exit(1)
    
    # Check if kaggle.json exists in the project
    if not os.path.exists(kaggle_json_path):
        print(f"ERROR: kaggle.json not found at {kaggle_json_path}")
        print(f"       The script needs a file named 'kaggle.json' in your project's .kaggle folder")
        sys.exit(1)
    
    print(f"\n✓ Found project credentials file: {kaggle_json_path}")
    
    # Create data directory if it doesn't exist
    if not os.path.exists(data_dir):
        print(f"Creating data directory at {data_dir}...")
        os.makedirs(data_dir)
    
    # Get OS information for better error messages
    os_name = platform.system()
    os_version = platform.version()
    print(f"\nINFO: Operating System: {os_name} {os_version}")
    
    # Create temporary home kaggle directory
    temp_dir = None
    original_home = os.environ.get('HOME')
    original_userprofile = os.environ.get('USERPROFILE')  # Windows specific
    
    try:
        # Create a temporary directory to use as HOME
        temp_dir = tempfile.mkdtemp()
        print(f"\nINFO: Created temporary directory: {temp_dir}")
        
        # Set environment variables to redirect Kaggle API
        if os_name == 'Windows':
            os.environ['USERPROFILE'] = temp_dir
            print(f"INFO: Set USERPROFILE={temp_dir} to redirect Kaggle API")
        else:
            os.environ['HOME'] = temp_dir
            print(f"INFO: Set HOME={temp_dir} to redirect Kaggle API")
        
        # Create .kaggle directory in the temporary directory
        temp_kaggle_dir = os.path.join(temp_dir, '.kaggle')
        os.makedirs(temp_kaggle_dir)
        
        # Copy kaggle.json to the temporary directory
        temp_kaggle_json = os.path.join(temp_kaggle_dir, 'kaggle.json')
        shutil.copy2(kaggle_json_path, temp_kaggle_json)
        
        # Set permissions for the kaggle.json file (required by Kaggle API)
        if os_name != 'Windows':  # Not needed on Windows
            os.chmod(temp_kaggle_json, 0o600)
        
        print(f"✓ Temporarily copied credentials to: {temp_kaggle_json}")
        
        # Verify kaggle.json content
        try:
            with open(temp_kaggle_json, 'r') as f:
                creds = json.load(f)
                if 'username' in creds and 'key' in creds:
                    print("✓ Credentials file has valid format (contains username and key)")
        except Exception as e:
            print(f"WARNING: Could not verify credentials format: {e}")
        
        # Kaggle API will now look for credentials at temp_kaggle_json
        print(f"\nINFO: Kaggle API will look for credentials at: {temp_kaggle_json}")
        
        # Initialize Kaggle API
        print("\nAuthenticating with Kaggle API...")
        try:
            api = KaggleApi()
            api.authenticate()
            print("✓ Authentication successful!")
        except Exception as e:
            print(f"ERROR authenticating with Kaggle API: {e}")
            print(f"DEBUG: Temporary credentials path: {temp_kaggle_json}")
            print(f"DEBUG: Original credentials path: {kaggle_json_path}")
            sys.exit(1)
        
        # Dataset details
        dataset_name = "redwankarimsony/heart-disease-data"
        
        # Download dataset
        print(f"\nDownloading dataset: {dataset_name}...")
        try:
            api.dataset_download_files(dataset_name, path=data_dir, unzip=True)
            print("✓ Dataset downloaded successfully!")
        except Exception as e:
            print(f"ERROR downloading dataset: {e}")
            sys.exit(1)
        
        # Verify the download
        dataset_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
        if not dataset_files:
            print("ERROR: No CSV files found in the data directory after download.")
            sys.exit(1)
        
        # Display basic information about the dataset
        print("\n=== Dataset Information ===")
        for file in dataset_files:
            file_path = os.path.join(data_dir, file)
            print(f"- File: {file}")
            try:
                df = pd.read_csv(file_path)
                print(f"  ✓ Successfully loaded: {df.shape[0]} rows, {df.shape[1]} columns")
                print(f"  ✓ Columns: {', '.join(df.columns)}")
            except Exception as e:
                print(f"  ✗ Error reading file: {e}")
    
    finally:
        print("\n=== Cleanup ===")
        # Restore the original environment variables
        if original_home:
            os.environ['HOME'] = original_home
            print(f"✓ Restored original HOME environment variable")
        if original_userprofile:
            os.environ['USERPROFILE'] = original_userprofile
            print(f"✓ Restored original USERPROFILE environment variable")
        
        # Clean up temporary directory
        if temp_dir and os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir)
                print(f"✓ Removed temporary directory: {temp_dir}")
            except Exception as e:
                print(f"WARNING: Could not remove temporary directory: {e}")
    
    print("\n=== Summary ===")
    print("✓ Download and verification complete!")
    print(f"✓ Dataset files are located in: {data_dir}")
    print(f"✓ Used credentials from project file: {kaggle_json_path}")

print("=== ABOUT TO CALL MAIN FUNCTION ===")

if __name__ == "__main__":
    main()

print("=== SCRIPT COMPLETED ===")