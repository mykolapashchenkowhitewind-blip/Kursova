#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Exploratory Data Analysis (EDA) script for the UCI Heart Disease dataset.
This script performs detailed analysis including statistical summaries,
distribution visualizations, correlation analysis, and checking for missing values.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set the style for plots
plt.style.use('seaborn-v0_8')
sns.set(font_scale=1.2)
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['figure.dpi'] = 100

def load_data():
    """Load the dataset."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, 'data')
    
    # Look for CSV files in the data directory
    csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    
    if not csv_files:
        print("Error: No CSV files found in the data directory.")
        print("Please run simple_download.py first to download the dataset.")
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

def create_eda_directory():
    """Create directory for EDA results if it doesn't exist."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    eda_dir = os.path.join(script_dir, 'data', 'eda_results')
    
    if not os.path.exists(eda_dir):
        print(f"Creating EDA results directory at {eda_dir}...")
        os.makedirs(eda_dir)
    
    return eda_dir

def analyze_basic_stats(df, eda_dir):
    """Generate and save basic statistical analysis of the dataset."""
    print("\n=== Basic Statistical Analysis ===")
    
    # Generate descriptive statistics
    desc_stats = df.describe(include='all').transpose()
    print("\nDescriptive Statistics:")
    print(desc_stats)
    
    # Save to CSV
    desc_stats.to_csv(os.path.join(eda_dir, 'descriptive_stats.csv'))
    
    # Check data types
    print("\nData Types:")
    dtypes = pd.DataFrame(df.dtypes, columns=['Data Type'])
    print(dtypes)
    dtypes.to_csv(os.path.join(eda_dir, 'data_types.csv'))
    
    # Check for missing values
    print("\nMissing Values:")
    missing = pd.DataFrame(df.isnull().sum(), columns=['Missing Values'])
    missing['Percentage'] = (missing['Missing Values'] / len(df)) * 100
    print(missing)
    missing.to_csv(os.path.join(eda_dir, 'missing_values.csv'))
    
    # Create a heatmap for missing values
    plt.figure(figsize=(12, 8))
    sns.heatmap(df.isnull(), cbar=False, cmap='viridis', yticklabels=False)
    plt.title('Missing Values Heatmap', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(eda_dir, 'missing_values_heatmap.png'))
    
    # Generate basic information about the dataset
    info = []
    info.append(f"Dataset Shape: {df.shape}")
    info.append(f"Number of Features: {df.shape[1] - 1}")  # Excluding the target variable
    info.append(f"Number of Samples: {df.shape[0]}")
    info.append(f"Target Variable: {df.columns[-1]}")
    
    # Check class distribution (assuming the target is the last column)
    target_col = df.columns[-1]
    class_dist = df[target_col].value_counts()
    info.append(f"Class Distribution:")
    for cls, count in class_dist.items():
        info.append(f"  - Class {cls}: {count} samples ({count/len(df)*100:.2f}%)")
    
    # Save info to text file
    with open(os.path.join(eda_dir, 'dataset_info.txt'), 'w') as f:
        f.write('\n'.join(info))
    
    return target_col

def analyze_feature_distributions(df, target_col, eda_dir):
    """Analyze and visualize feature distributions."""
    print("\n=== Feature Distributions Analysis ===")
    
    # Create directory for distribution plots
    dist_dir = os.path.join(eda_dir, 'distributions')
    if not os.path.exists(dist_dir):
        os.makedirs(dist_dir)
    
    # Analyze numeric features
    numeric_features = df.select_dtypes(include=['int64', 'float64']).columns
    
    # Overall distributions
    for feature in numeric_features:
        if feature != target_col:
            plt.figure(figsize=(12, 8))
            
            # Create subplot for the feature distribution
            plt.subplot(2, 1, 1)
            sns.histplot(df[feature], kde=True)
            plt.title(f'Distribution of {feature}', fontsize=16)
            
            # Create subplot for the feature distribution by target class
            plt.subplot(2, 1, 2)
            sns.histplot(data=df, x=feature, hue=target_col, kde=True, palette='Set2')
            plt.title(f'Distribution of {feature} by {target_col}', fontsize=16)
            
            plt.tight_layout()
            plt.savefig(os.path.join(dist_dir, f'dist_{feature}.png'))
            plt.close()
    
    # Analyze categorical features
    categorical_features = df.select_dtypes(include=['object', 'category']).columns
    categorical_features = [col for col in df.columns if df[col].nunique() < 10 and col != target_col]
    
    for feature in categorical_features:
        plt.figure(figsize=(12, 8))
        
        # Create countplot for categorical feature
        plt.subplot(2, 1, 1)
        order = df[feature].value_counts().index
        sns.countplot(x=feature, data=df, order=order)
        plt.title(f'Count of {feature}', fontsize=16)
        
        # Create countplot for categorical feature by target
        plt.subplot(2, 1, 2)
        sns.countplot(x=feature, hue=target_col, data=df, order=order, palette='Set2')
        plt.title(f'Count of {feature} by {target_col}', fontsize=16)
        
        plt.tight_layout()
        plt.savefig(os.path.join(dist_dir, f'count_{feature}.png'))
        plt.close()
    
    # Box plots for numeric features by target
    for feature in numeric_features:
        if feature != target_col:
            plt.figure(figsize=(10, 6))
            sns.boxplot(x=target_col, y=feature, data=df, hue=target_col, palette='Set2', legend=False)
            plt.title(f'Distribution of {feature} by {target_col}', fontsize=16)
            plt.tight_layout()
            plt.savefig(os.path.join(dist_dir, f'box_{feature}_by_{target_col}.png'))
            plt.close()

def analyze_correlations(df, target_col, eda_dir):
    """Analyze and visualize feature correlations."""
    print("\n=== Correlation Analysis ===")
    
    # Get only numeric columns for correlation analysis
    numeric_df = df.select_dtypes(include=['int64', 'float64'])
    
    # Calculate correlation matrix for numeric columns only
    corr_matrix = numeric_df.corr()
    
    # Plot correlation heatmap
    plt.figure(figsize=(14, 12))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    
    sns.heatmap(corr_matrix, mask=mask, cmap=cmap, vmax=0.8, vmin=-0.8, center=0,
                square=True, linewidths=.5, annot=True, fmt='.2f', cbar_kws={"shrink": .5})
    
    plt.title('Correlation Matrix Heatmap', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(eda_dir, 'correlation_heatmap.png'))
    
    # Save correlation matrix to CSV
    corr_matrix.to_csv(os.path.join(eda_dir, 'correlation_matrix.csv'))
    
    # Feature correlations with target
    if target_col in corr_matrix.columns:
        target_corr = corr_matrix[target_col].sort_values(ascending=False)
        print(f"\nFeature Correlations with {target_col}:")
        print(target_corr)
        
        # Plot feature importance based on correlation with target
        plt.figure(figsize=(12, 8))
        target_corr = target_corr.drop(target_col)  # Remove self-correlation
        sns.barplot(x=target_corr.values, y=target_corr.index, palette='coolwarm')
        plt.title(f'Feature Correlation with {target_col}', fontsize=16)
        plt.xlabel('Correlation Coefficient')
        plt.ylabel('Features')
        plt.tight_layout()
        plt.savefig(os.path.join(eda_dir, 'target_correlation.png'))
        
        # Save target correlations to CSV
        target_corr.to_frame().to_csv(os.path.join(eda_dir, 'target_correlations.csv'))

def analyze_feature_interactions(df, target_col, eda_dir):
    """Analyze and visualize interactions between features."""
    print("\n=== Feature Interactions Analysis ===")
    
    # Create directory for interaction plots
    interact_dir = os.path.join(eda_dir, 'interactions')
    if not os.path.exists(interact_dir):
        os.makedirs(interact_dir)
    
    # Get numeric features for correlation analysis
    numeric_df = df.select_dtypes(include=['int64', 'float64'])
    
    # Get top correlated features with target if target is numeric
    if target_col in numeric_df.columns:
        corr_matrix = numeric_df.corr()
        target_corr = corr_matrix[target_col].sort_values(ascending=False)
        top_features = target_corr.drop(target_col).head(5).index.tolist()
    else:
        # If target is categorical, just use the first 5 numeric features
        top_features = [col for col in numeric_df.columns if col != target_col][:5]
    
    # Pairplot of top features
    print(f"Creating pairplot for top {len(top_features)} features...")
    plt.figure(figsize=(16, 12))
    pair_df = df[top_features + [target_col]].copy()
    g = sns.pairplot(pair_df, hue=target_col, palette='Set2', diag_kind='kde', 
                    plot_kws={'alpha': 0.6}, height=2.5)
    g.fig.suptitle('Pairplot of Top Correlated Features', y=1.02, fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(interact_dir, 'top_features_pairplot.png'))
    
    # Create scatter plots for pairs of top features colored by target
    for i, feat1 in enumerate(top_features):
        for feat2 in top_features[i+1:]:
            plt.figure(figsize=(10, 8))
            scatter = sns.scatterplot(x=feat1, y=feat2, hue=target_col, data=df, palette='Set2', s=100, alpha=0.7)
            plt.title(f'Relationship between {feat1} and {feat2}', fontsize=16)
            plt.tight_layout()
            plt.savefig(os.path.join(interact_dir, f'scatter_{feat1}_{feat2}.png'))
            plt.close()

def main():
    """Main function to perform EDA on the heart disease dataset."""
    print("Starting Exploratory Data Analysis...")
    
    # Load the dataset
    df = load_data()
    
    # Create directory for EDA results
    eda_dir = create_eda_directory()
    print(f"EDA results will be saved to: {eda_dir}")
    
    # Analyze basic statistics
    target_col = analyze_basic_stats(df, eda_dir)
    
    # Analyze feature distributions
    analyze_feature_distributions(df, target_col, eda_dir)
    
    # Analyze correlations
    analyze_correlations(df, target_col, eda_dir)
    
    # Analyze feature interactions
    analyze_feature_interactions(df, target_col, eda_dir)
    
    print("\nEDA completed successfully!")
    print(f"All results have been saved to: {eda_dir}")

if __name__ == "__main__":
    main()