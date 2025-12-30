#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Data preprocessing script for the UCI Heart Disease dataset.
This script performs data cleaning, feature encoding, scaling, and train-test splitting.
The processed data is saved for use in model training.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

def load_data():
    """Load the dataset."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, 'data')
    
    # Look for CSV files in the data directory
    csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    
    if not csv_files:
        print("Error: No CSV files found in the data directory.")
        print("Please run 1_data_download.py first to download the dataset.")
        sys.exit(1)
    
    # Assuming the first CSV file is the heart disease dataset
    file_path = os.path.join(data_dir, csv_files[0])
    print(f"Loading dataset from {file_path}...")
    
    try:
        df = pd.read_csv(file_path)
        print(f"Dataset loaded successfully! Shape: {df.shape}")
        return df
    except Exception as e:
        print(f"Error loading dataset: {e}")
        sys.exit(1)

def create_processed_directory():
    """Create directory for processed data if it doesn't exist."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    processed_dir = os.path.join(script_dir, 'data', 'processed')
    
    if not os.path.exists(processed_dir):
        print(f"Creating processed data directory at {processed_dir}...")
        os.makedirs(processed_dir)
    
    return processed_dir

def analyze_dataset(df):
    """Analyze the dataset to determine preprocessing needs."""
    print("\n=== Dataset Analysis for Preprocessing ===")
    
    # Check data types and features
    print("\nData Types:")
    print(df.dtypes)
    
    # Check for missing values
    missing = df.isnull().sum()
    print("\nMissing Values:")
    print(missing[missing > 0] if missing.any() > 0 else "No missing values found.")
    
    # Check for duplicates
    duplicates = df.duplicated().sum()
    print(f"\nDuplicate Rows: {duplicates}")
    
    # Identify numeric and categorical features
    numeric_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Identify features with low cardinality as potential categorical features
    for col in numeric_features:
        if df[col].nunique() < 10:
            print(f"\nFeature '{col}' has {df[col].nunique()} unique values and might be categorical.")
    
    print("\nNumeric Features:", numeric_features)
    print("\nCategorical Features:", categorical_features)
    
    # Determine the target variable (assuming it's the last column)
    target_col = df.columns[-1]
    print(f"\nTarget Variable: {target_col}")
    
    # Check class distribution
    print("\nClass Distribution:")
    print(df[target_col].value_counts())
    print(df[target_col].value_counts(normalize=True) * 100)
    
    return target_col, numeric_features, categorical_features

def preprocess_data(df, target_col, numeric_features, categorical_features):
    """Preprocess the data for model training."""
    print("\n=== Data Preprocessing ===")
    
    # Remove target from feature lists if present
    if target_col in numeric_features:
        numeric_features.remove(target_col)
    if target_col in categorical_features:
        categorical_features.remove(target_col)
    
    # Handle missing values and create preprocessing pipeline
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    # Column transformer for applying appropriate preprocessing to each column type
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    # Prepare features (X) and target (y)
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Split the data into training and testing sets (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set size: {X_train.shape[0]} samples")
    print(f"Testing set size: {X_test.shape[0]} samples")
    
    # Fit the preprocessing pipeline to the training data
    print("\nApplying preprocessing transformations...")
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    print(f"Processed training data shape: {X_train_processed.shape}")
    print(f"Processed test data shape: {X_test_processed.shape}")
    
    # Get feature names after one-hot encoding
    feature_names = []
    
    # Add numeric feature names
    feature_names.extend(numeric_features)
    
    # Add one-hot encoded categorical feature names
    ohe = preprocessor.named_transformers_['cat'].named_steps['onehot']
    cat_feature_names = []
    for i, category in enumerate(categorical_features):
        cat_feature_names.extend([f"{category}_{val}" for val in ohe.categories_[i]])
    feature_names.extend(cat_feature_names)
    
    print(f"\nTotal number of features after preprocessing: {len(feature_names)}")
    
    return preprocessor, feature_names, X_train, X_test, y_train, y_test, X_train_processed, X_test_processed

def save_processed_data(processed_dir, preprocessor, feature_names, X_train, X_test, y_train, y_test, 
                        X_train_processed, X_test_processed):
    """Save the processed data and preprocessing objects."""
    print("\n=== Saving Processed Data ===")
    
    # Save preprocessor
    joblib.dump(preprocessor, os.path.join(processed_dir, 'preprocessor.pkl'))
    print(f"Preprocessor saved to {processed_dir}/preprocessor.pkl")
    
    # Save feature names
    joblib.dump(feature_names, os.path.join(processed_dir, 'feature_names.pkl'))
    print(f"Feature names saved to {processed_dir}/feature_names.pkl")
    
    # Save original split data
    joblib.dump((X_train, X_test, y_train, y_test), 
                os.path.join(processed_dir, 'train_test_split.pkl'))
    print(f"Original train-test split saved to {processed_dir}/train_test_split.pkl")
    
    # Save processed data
    joblib.dump((X_train_processed, X_test_processed, y_train, y_test), 
                os.path.join(processed_dir, 'processed_train_test_split.pkl'))
    print(f"Processed train-test split saved to {processed_dir}/processed_train_test_split.pkl")
    
    # Save data information for reference
    data_info = {
        'X_train_shape': X_train.shape,
        'X_test_shape': X_test.shape,
        'X_train_processed_shape': X_train_processed.shape,
        'X_test_processed_shape': X_test_processed.shape,
        'y_train_shape': y_train.shape,
        'y_test_shape': y_test.shape,
        'feature_count': len(feature_names),
        'feature_names': feature_names
    }
    
    # Save as text file for easy reference
    with open(os.path.join(processed_dir, 'data_info.txt'), 'w') as f:
        for key, value in data_info.items():
            f.write(f"{key}: {value}\n")
    
    print(f"Data information saved to {processed_dir}/data_info.txt")

def main():
    """Main function to preprocess the heart disease dataset."""
    print("Starting data preprocessing...")
    
    # Load the dataset
    df = load_data()
    
    # Create directory for processed data
    processed_dir = create_processed_directory()
    print(f"Processed data will be saved to: {processed_dir}")
    
    # Analyze dataset
    target_col, numeric_features, categorical_features = analyze_dataset(df)
    
    # Preprocess data
    preprocessor, feature_names, X_train, X_test, y_train, y_test, X_train_processed, X_test_processed = \
        preprocess_data(df, target_col, numeric_features, categorical_features)
    
    # Save processed data
    save_processed_data(processed_dir, preprocessor, feature_names, X_train, X_test, y_train, y_test, 
                        X_train_processed, X_test_processed)
    
    print("\nData preprocessing completed successfully!")
    print(f"All processed data has been saved to: {processed_dir}")
    print("You can now proceed with model training using 4_model_training.py.")

if __name__ == "__main__":
    main()