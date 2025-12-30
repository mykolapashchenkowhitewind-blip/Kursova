print("Starting simple download script...")

# Set credentials before importing kaggle
import os
import sys
import json

print("Imports completed")

# Path to your project's kaggle.json
kaggle_json_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.kaggle', 'kaggle.json')
print(f"Looking for credentials at: {kaggle_json_path}")

# Check if file exists
if not os.path.exists(kaggle_json_path):
    print(f"Error: kaggle.json not found at {kaggle_json_path}")
    sys.exit(1)

print(f"Found credentials at: {kaggle_json_path}")

# Read credentials
try:
    with open(kaggle_json_path, 'r') as f:
        credentials = json.load(f)
        
    # Set environment variables
    os.environ['KAGGLE_USERNAME'] = credentials['username']
    os.environ['KAGGLE_KEY'] = credentials['key']
    print(f"Set KAGGLE_USERNAME = {os.environ['KAGGLE_USERNAME']}")
    print(f"Set KAGGLE_KEY = {os.environ['KAGGLE_KEY'][:4]}..." + "*" * (len(os.environ['KAGGLE_KEY']) - 4))
except Exception as e:
    print(f"Error loading credentials: {e}")
    sys.exit(1)

print("Now importing Kaggle API...")
# Import Kaggle after setting credentials
from kaggle.api.kaggle_api_extended import KaggleApi
import pandas as pd

print("Setting up Kaggle API...")
# Initialize API
try:
    api = KaggleApi()
    api.authenticate()
    print("Authentication successful!")
except Exception as e:
    print(f"Error authenticating: {e}")
    sys.exit(1)

print("Downloading dataset...")
# Download dataset
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
if not os.path.exists(data_dir):
    os.makedirs(data_dir)

# Dataset name
dataset_name = "redwankarimsony/heart-disease-data"

try:
    api.dataset_download_files(dataset_name, path=data_dir, unzip=True)
    print("Dataset downloaded successfully!")
except Exception as e:
    print(f"Error downloading dataset: {e}")
    sys.exit(1)

print("Done!")