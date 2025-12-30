#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Model training script for heart disease prediction.
This script trains multiple machine learning models on the preprocessed data
and performs initial evaluation to select the best models.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import time
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import cross_val_score, GridSearchCV

def load_processed_data():
    """Load preprocessed data."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    processed_dir = os.path.join(script_dir, 'data', 'processed')
    
    if not os.path.exists(processed_dir):
        print("Error: Processed data directory not found.")
        print("Please run 3_preprocessing.py first to preprocess the dataset.")
        sys.exit(1)
    
    # Load preprocessed data
    try:
        data_path = os.path.join(processed_dir, 'processed_train_test_split.pkl')
        X_train, X_test, y_train, y_test = joblib.load(data_path)
        
        # Load feature names
        feature_names_path = os.path.join(processed_dir, 'feature_names.pkl')
        feature_names = joblib.load(feature_names_path)
        
        # Load preprocessor
        preprocessor_path = os.path.join(processed_dir, 'preprocessor.pkl')
        preprocessor = joblib.load(preprocessor_path)
        
        print("Preprocessed data loaded successfully!")
        print(f"Training set: {X_train.shape[0]} samples, {X_train.shape[1]} features")
        print(f"Testing set: {X_test.shape[0]} samples, {X_test.shape[1]} features")
        
        # Print unique target values to understand if binary or multiclass
        unique_labels = np.unique(y_train)
        print(f"Target classes: {unique_labels}")
        print(f"Number of classes: {len(unique_labels)}")
        
        # Determine if binary or multiclass
        is_binary = len(unique_labels) == 2
        print(f"Classification type: {'Binary' if is_binary else 'Multiclass'}")
        
        return X_train, X_test, y_train, y_test, feature_names, preprocessor, is_binary
    
    except Exception as e:
        print(f"Error loading preprocessed data: {e}")
        sys.exit(1)

def create_models_directory():
    """Create directory for saving models if it doesn't exist."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(script_dir, 'models')
    
    if not os.path.exists(models_dir):
        print(f"Creating models directory at {models_dir}...")
        os.makedirs(models_dir)
    
    return models_dir

def evaluate_model(model, X_train, X_test, y_train, y_test, model_name, is_binary):
    """Evaluate a single model and return performance metrics."""
    # Train the model
    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time
    
    # Make predictions
    start_time = time.time()
    y_pred = model.predict(X_test)
    predict_time = time.time() - start_time
    
    # Set appropriate averaging method for metrics based on binary/multiclass
    average_method = 'binary' if is_binary else 'weighted'
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average=average_method)
    recall = recall_score(y_test, y_pred, average=average_method)
    f1 = f1_score(y_test, y_pred, average=average_method)
    
    # ROC AUC calculation depends on binary/multiclass
    if is_binary:
        # Binary classification
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:  # For SVC without probability estimation
            y_prob = model.decision_function(X_test)
        roc_auc = roc_auc_score(y_test, y_prob)
    else:
        # Multiclass: use one-vs-rest ROC AUC
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_test)
            # For multiclass, we compute the ROC AUC in a one-vs-rest fashion
            roc_auc = roc_auc_score(y_test, y_prob, multi_class='ovr', average='weighted')
        else:
            roc_auc = np.nan  # Can't calculate for multiclass with models that don't support predict_proba
    
    # Print performance
    print(f"\n=== {model_name} Performance ===")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f} (average: {average_method})")
    print(f"Recall: {recall:.4f} (average: {average_method})")
    print(f"F1 Score: {f1:.4f} (average: {average_method})")
    print(f"ROC AUC: {roc_auc:.4f}")
    print(f"Training Time: {train_time:.4f} seconds")
    print(f"Prediction Time: {predict_time:.4f} seconds")
    
    # Create confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    
    # Create classification report
    report = classification_report(y_test, y_pred)
    print("\nClassification Report:")
    print(report)
    
    # Return metrics for comparison
    return {
        'model': model,
        'name': model_name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'train_time': train_time,
        'predict_time': predict_time,
        'confusion_matrix': cm,
        'y_pred': y_pred,
        'y_prob': y_prob if is_binary else None  # Only store probabilities for binary case
    }

def train_logistic_regression(X_train, y_train, X_test, y_test, is_binary):
    """Train and evaluate a Logistic Regression model."""
    print("\n=== Training Logistic Regression ===")
    
    # Define hyperparameters to try - Updated to avoid deprecated warning
    param_grid = {
        'C': [0.001, 0.01, 0.1, 1, 10, 100],
        'l1_ratio': [0],  # l1_ratio=0 is equivalent to penalty='l2'
        'solver': ['lbfgs', 'liblinear']
    }
    
    # Create base model with newer parameter settings
    lr = LogisticRegression(random_state=42, max_iter=1000)
    
    # Perform grid search with cross-validation
    print("Performing grid search for best hyperparameters...")
    grid_search = GridSearchCV(lr, param_grid, cv=5, scoring='recall_weighted', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    # Get best model
    best_lr = grid_search.best_estimator_
    print(f"Best hyperparameters: {grid_search.best_params_}")
    
    # Evaluate best model
    return evaluate_model(best_lr, X_train, X_test, y_train, y_test, "Logistic Regression", is_binary)

def train_random_forest(X_train, y_train, X_test, y_test, is_binary):
    """Train and evaluate a Random Forest model."""
    print("\n=== Training Random Forest ===")
    
    # Define hyperparameters to try
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    }
    
    # Create base model
    rf = RandomForestClassifier(random_state=42)
    
    # Perform grid search with cross-validation
    print("Performing grid search for best hyperparameters...")
    grid_search = GridSearchCV(rf, param_grid, cv=5, scoring='recall_weighted', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    # Get best model
    best_rf = grid_search.best_estimator_
    print(f"Best hyperparameters: {grid_search.best_params_}")
    
    # Evaluate best model
    return evaluate_model(best_rf, X_train, X_test, y_train, y_test, "Random Forest", is_binary)

def train_svm(X_train, y_train, X_test, y_test, is_binary):
    """Train and evaluate a Support Vector Machine model."""
    print("\n=== Training Support Vector Machine ===")
    
    # Define hyperparameters to try
    param_grid = {
        'C': [0.1, 1, 10, 100],
        'kernel': ['rbf', 'linear'],
        'gamma': ['scale', 'auto', 0.1, 0.01]
    }
    
    # Create base model
    svm = SVC(random_state=42, probability=True)
    
    # Perform grid search with cross-validation
    print("Performing grid search for best hyperparameters...")
    grid_search = GridSearchCV(svm, param_grid, cv=5, scoring='recall_weighted', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    # Get best model
    best_svm = grid_search.best_estimator_
    print(f"Best hyperparameters: {grid_search.best_params_}")
    
    # Evaluate best model
    return evaluate_model(best_svm, X_train, X_test, y_train, y_test, "Support Vector Machine", is_binary)

def train_knn(X_train, y_train, X_test, y_test, is_binary):
    """Train and evaluate a K-Nearest Neighbors model."""
    print("\n=== Training K-Nearest Neighbors ===")
    
    # Define hyperparameters to try
    param_grid = {
        'n_neighbors': [3, 5, 7, 9, 11, 13, 15],
        'weights': ['uniform', 'distance'],
        'p': [1, 2]  # p=1 for manhattan_distance, p=2 for euclidean_distance
    }
    
    # Create base model
    knn = KNeighborsClassifier()
    
    # Perform grid search with cross-validation
    print("Performing grid search for best hyperparameters...")
    grid_search = GridSearchCV(knn, param_grid, cv=5, scoring='recall_weighted', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    # Get best model
    best_knn = grid_search.best_estimator_
    print(f"Best hyperparameters: {grid_search.best_params_}")
    
    # Evaluate best model
    return evaluate_model(best_knn, X_train, X_test, y_train, y_test, "K-Nearest Neighbors", is_binary)

def compare_models(results):
    """Compare model performances."""
    print("\n=== Model Comparison ===")
    
    # Create comparison table
    model_names = [result['name'] for result in results]
    accuracy_scores = [result['accuracy'] for result in results]
    precision_scores = [result['precision'] for result in results]
    recall_scores = [result['recall'] for result in results]
    f1_scores = [result['f1'] for result in results]
    roc_auc_scores = [result['roc_auc'] for result in results]
    train_times = [result['train_time'] for result in results]
    
    # Create DataFrame for comparison
    comparison_df = pd.DataFrame({
        'Model': model_names,
        'Accuracy': accuracy_scores,
        'Precision': precision_scores,
        'Recall': recall_scores,
        'F1 Score': f1_scores,
        'ROC AUC': roc_auc_scores,
        'Training Time (s)': train_times
    })
    
    # Sort by Recall (most important for medical diagnosis)
    comparison_df = comparison_df.sort_values('Recall', ascending=False).reset_index(drop=True)
    
    print(comparison_df)
    
    # Determine the best model (by Recall)
    best_model_idx = comparison_df['Recall'].argmax()
    best_model_name = comparison_df.loc[best_model_idx, 'Model']
    best_model_result = next((r for r in results if r['name'] == best_model_name), None)
    
    print(f"\nBest model by Recall: {best_model_name}")
    print(f"Recall Score: {best_model_result['recall']:.4f}")
    
    return comparison_df, best_model_result

def save_models(results, comparison_df, best_model_result, models_dir, feature_names, preprocessor, is_binary):
    """Save trained models and results."""
    print(f"\nSaving models and results to {models_dir}...")
    
    # Save each model
    for result in results:
        model_path = os.path.join(models_dir, f"{result['name'].lower().replace(' ', '_')}.pkl")
        joblib.dump(result['model'], model_path)
        print(f"Saved {result['name']} to {model_path}")
    
    # Save best model separately
    best_model_path = os.path.join(models_dir, 'best_model.pkl')
    joblib.dump(best_model_result['model'], best_model_path)
    print(f"Saved best model ({best_model_result['name']}) to {best_model_path}")
    
    # Save comparison DataFrame
    comparison_path = os.path.join(models_dir, 'model_comparison.csv')
    comparison_df.to_csv(comparison_path, index=False)
    print(f"Saved model comparison to {comparison_path}")
    
    # Save feature names with best model for inference
    feature_names_path = os.path.join(models_dir, 'feature_names.pkl')
    joblib.dump(feature_names, feature_names_path)
    
    # Save preprocessor with best model
    preprocessor_path = os.path.join(models_dir, 'preprocessor.pkl')
    joblib.dump(preprocessor, preprocessor_path)
    
    # Save model details for later reference
    model_info = {
        'is_binary_classification': is_binary,
        'best_model': best_model_result['name'],
        'best_model_accuracy': best_model_result['accuracy'],
        'best_model_precision': best_model_result['precision'],
        'best_model_recall': best_model_result['recall'],
        'best_model_f1': best_model_result['f1'],
        'best_model_roc_auc': best_model_result['roc_auc'],
        'feature_count': len(feature_names),
        'models_trained': [result['name'] for result in results]
    }
    
    # Save as text file for easy reference
    with open(os.path.join(models_dir, 'model_info.txt'), 'w') as f:
        for key, value in model_info.items():
            f.write(f"{key}: {value}\n")
    
    print(f"Saved model information to {models_dir}/model_info.txt")

def main():
    """Main function to train and evaluate models."""
    print("Starting model training...")
    
    # Load preprocessed data
    X_train, X_test, y_train, y_test, feature_names, preprocessor, is_binary = load_processed_data()
    
    # Create directory for saving models
    models_dir = create_models_directory()
    print(f"Models will be saved to: {models_dir}")
    
    # Train models
    results = []
    
    # Train and evaluate Logistic Regression
    lr_results = train_logistic_regression(X_train, y_train, X_test, y_test, is_binary)
    results.append(lr_results)
    
    # Train and evaluate Random Forest
    rf_results = train_random_forest(X_train, y_train, X_test, y_test, is_binary)
    results.append(rf_results)
    
    # Train and evaluate SVM
    svm_results = train_svm(X_train, y_train, X_test, y_test, is_binary)
    results.append(svm_results)
    
    # Train and evaluate KNN
    knn_results = train_knn(X_train, y_train, X_test, y_test, is_binary)
    results.append(knn_results)
    
    # Compare models
    comparison_df, best_model_result = compare_models(results)
    
    # Save models and results
    save_models(results, comparison_df, best_model_result, models_dir, feature_names, preprocessor, is_binary)
    
    print("\nModel training completed successfully!")
    print(f"All models and results have been saved to: {models_dir}")
    print("You can now proceed with detailed model analysis using 5_model_analysis.py.")

if __name__ == "__main__":
    main()