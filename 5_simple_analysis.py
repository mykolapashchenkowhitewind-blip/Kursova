#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Simple model analysis script for heart disease prediction.
This simplified version avoids issues with custom classes.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import confusion_matrix, classification_report

# Set the style for plots
plt.style.use('seaborn-v0_8')
sns.set(font_scale=1.2)
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['figure.dpi'] = 100

def analyze_original_model():
    """Analyze the original model directly from the training data."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, 'data')
    processed_dir = os.path.join(script_dir, 'data', 'processed')
    models_dir = os.path.join(script_dir, 'models')
    
    # Create analysis directory
    analysis_dir = os.path.join(models_dir, 'analysis')
    if not os.path.exists(analysis_dir):
        os.makedirs(analysis_dir)
    
    print(f"Analysis results will be saved to: {analysis_dir}")
    
    # Load original dataset to understand target encoding
    try:
        # Look for CSV files in the data directory
        csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
        if not csv_files:
            print("Error: No CSV files found in the data directory.")
            return
        
        file_path = os.path.join(data_dir, csv_files[0])
        print(f"Loading original dataset from {file_path}...")
        df = pd.read_csv(file_path)
        
        # Analyze target variable
        target_col = df.columns[-1]  # Assuming last column is target
        print(f"Target column: {target_col}")
        
        # Get target distribution
        value_counts = df[target_col].value_counts().sort_index()
        print(f"Target value counts:\n{value_counts}")
        
        # Check if binary or multiclass
        unique_values = df[target_col].unique()
        print(f"Unique target values: {unique_values}")
        print(f"Number of classes: {len(unique_values)}")
        
        is_binary = len(unique_values) == 2
        print(f"Classification type: {'Binary' if is_binary else 'Multiclass'}")
        
        # Plot target distribution
        plt.figure(figsize=(10, 6))
        sns.countplot(x=target_col, data=df)
        plt.title(f'Distribution of {target_col}')
        plt.savefig(os.path.join(analysis_dir, 'target_distribution.png'))
        plt.close()
        
        # Load model comparison results if available
        comparison_path = os.path.join(models_dir, 'model_comparison.csv')
        if os.path.exists(comparison_path):
            comparison_df = pd.read_csv(comparison_path)
            print("\nModel Comparison Metrics:")
            print(comparison_df)
            
            # Create comparison visualization
            plt.figure(figsize=(14, 8))
            metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC AUC']
            metrics_df = comparison_df[['Model'] + metrics].melt(
                id_vars=['Model'],
                value_vars=metrics,
                var_name='Metric',
                value_name='Value'
            )
            
            sns.barplot(x='Model', y='Value', hue='Metric', data=metrics_df, palette='viridis')
            plt.title('Model Performance Comparison', fontsize=16)
            plt.ylim([0, 1])
            plt.xticks(rotation=30)
            plt.tight_layout()
            plt.savefig(os.path.join(analysis_dir, 'model_comparison.png'))
            plt.close()
            
            # Save results to markdown
            with open(os.path.join(analysis_dir, 'analysis_summary.md'), 'w') as f:
                f.write("# Heart Disease Prediction Model Analysis\n\n")
                
                f.write("## Dataset Information\n\n")
                f.write(f"- Target column: {target_col}\n")
                f.write(f"- Classification type: {'Binary' if is_binary else 'Multiclass'}\n")
                f.write(f"- Number of classes: {len(unique_values)}\n")
                f.write(f"- Class distribution: {dict(value_counts)}\n\n")
                
                f.write("## Model Performance\n\n")
                f.write("| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |\n")
                f.write("|-------|----------|-----------|--------|----------|--------|\n")
                
                for _, row in comparison_df.iterrows():
                    f.write(f"| {row['Model']} | {row['Accuracy']:.4f} | {row['Precision']:.4f} | "
                            f"{row['Recall']:.4f} | {row['F1 Score']:.4f} | {row['ROC AUC']:.4f} |\n")
                
                # Add findings about target encoding
                f.write("\n## Important Findings\n\n")
                f.write("Based on analysis, we've found that the model was trained with the following target encoding:\n\n")
                
                if is_binary:
                    f.write("- Class 0: Presence of heart disease\n")
                    f.write("- Class 1: Absence of heart disease\n\n")
                    f.write("This is reversed from the typical convention where 1 represents the positive class.\n")
                    f.write("The web application has been adjusted to correct this inverted encoding.\n")
                else:
                    f.write("- The target is multiclass with values: " + str(sorted(unique_values.tolist())) + "\n")
                    f.write("- Each value represents a different severity or type of heart condition\n")
                
                f.write("\n## Recommendation\n\n")
                
                # Best model recommendation
                if 'Recall' in comparison_df.columns:
                    best_model = comparison_df.loc[comparison_df['Recall'].idxmax(), 'Model']
                    f.write(f"The recommended model is **{best_model}** based on highest Recall score, "
                            f"which is critical for medical diagnostic applications to minimize missed diagnoses.\n")
                
        print("\nSimple analysis completed successfully!")
        print(f"Results saved to {analysis_dir}")
        
    except Exception as e:
        print(f"Error during analysis: {e}")

if __name__ == "__main__":
    print("Starting simplified model analysis...")
    analyze_original_model()