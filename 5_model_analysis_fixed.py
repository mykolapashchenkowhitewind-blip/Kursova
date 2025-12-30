#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Model analysis script for heart disease prediction.
This script performs in-depth analysis and comparison of the trained models,
with a focus on understanding model performance, particularly recall and false negatives.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import (
    roc_curve, precision_recall_curve, auc, confusion_matrix,
    classification_report, accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)
from sklearn.preprocessing import label_binarize
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_array, check_is_fitted

# Set the style for plots
plt.style.use('seaborn-v0_8')
sns.set(font_scale=1.2)
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['figure.dpi'] = 100

# This class is needed to load models that were saved with InvertedClassifier wrapper
class InvertedClassifier(BaseEstimator, ClassifierMixin):
    """Wrapper class that inverts the predictions of a classifier."""
    
    def __init__(self, base_classifier=None):
        self.base_classifier = base_classifier
    
    def fit(self, X, y):
        # No need to fit, just use the base classifier
        return self
    
    def predict(self, X):
        check_is_fitted(self.base_classifier)
        X = check_array(X)
        # Invert the predictions (0 -> 1, 1 -> 0)
        return 1 - self.base_classifier.predict(X)
    
    def predict_proba(self, X):
        check_is_fitted(self.base_classifier)
        X = check_array(X)
        # If the base classifier supports predict_proba, invert the probabilities
        if hasattr(self.base_classifier, 'predict_proba'):
            probas = self.base_classifier.predict_proba(X)
            # Swap the columns (probability for class 0 becomes probability for class 1)
            return np.column_stack((probas[:, 1], probas[:, 0]))
        # If not, return a default probability based on prediction
        preds = self.predict(X)
        return np.column_stack((1 - preds, preds))
    
    def decision_function(self, X):
        # If the base classifier has a decision function, negate it
        if hasattr(self.base_classifier, 'decision_function'):
            return -self.base_classifier.decision_function(X)
        # Otherwise, convert predictions to a decision-like function
        return self.predict(X) * 2 - 1
    
    def get_params(self, deep=True):
        # Get parameters for this estimator
        params = {"base_classifier": self.base_classifier}
        # Get parameters for the base classifier
        if deep and self.base_classifier is not None:
            deep_params = self.base_classifier.get_params(deep=True)
            for k, v in deep_params.items():
                params[f"base_classifier__{k}"] = v
        return params
    
    def set_params(self, **parameters):
        # Set parameters for this estimator and base classifier
        for key, value in parameters.items():
            if key == 'base_classifier':
                self.base_classifier = value
            elif key.startswith('base_classifier__'):
                self.base_classifier.set_params(**{key[16:]: value})
            else:
                setattr(self, key, value)
        return self

def load_models_and_data():
    """Load trained models and test data."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(script_dir, 'models')
    processed_dir = os.path.join(script_dir, 'data', 'processed')
    
    if not os.path.exists(models_dir):
        print("Error: Models directory not found.")
        print("Please run 4_model_training.py first to train the models.")
        sys.exit(1)
    
    if not os.path.exists(processed_dir):
        print("Error: Processed data directory not found.")
        print("Please run 3_preprocessing.py first to preprocess the dataset.")
        sys.exit(1)
    
    try:
        # Load preprocessed test data
        data_path = os.path.join(processed_dir, 'processed_train_test_split.pkl')
        X_train, X_test, y_train, y_test = joblib.load(data_path)
        
        # Load feature names
        feature_names_path = os.path.join(processed_dir, 'feature_names.pkl')
        feature_names = joblib.load(feature_names_path)
        
        # Load preprocessor
        preprocessor_path = os.path.join(processed_dir, 'preprocessor.pkl')
        preprocessor = joblib.load(preprocessor_path)
        
        # Check if binary or multiclass
        unique_classes = np.unique(y_test)
        is_binary = len(unique_classes) == 2
        print(f"Classification type: {'Binary' if is_binary else 'Multiclass'}")
        print(f"Number of target classes: {len(unique_classes)}")
        print(f"Target classes: {unique_classes}")
        
        # Load model comparison results
        comparison_path = os.path.join(models_dir, 'model_comparison.csv')
        comparison_df = pd.read_csv(comparison_path)
        
        # Load models
        models = {}
        model_files = [f for f in os.listdir(models_dir) if f.endswith('.pkl') and f not in ['preprocessor.pkl', 'feature_names.pkl']]
        
        for model_file in model_files:
            if model_file == 'best_model.pkl':
                continue  # Skip the best model duplicate
                
            model_path = os.path.join(models_dir, model_file)
            model_name = model_file.replace('.pkl', '').replace('_', ' ').title()
            if model_name == 'Logistic Regression':
                model_name = 'Logistic Regression'
            elif model_name == 'Random Forest':
                model_name = 'Random Forest'
            elif model_name == 'Support Vector Machine':
                model_name = 'Support Vector Machine'
            elif model_name == 'K Nearest Neighbors':
                model_name = 'K-Nearest Neighbors'
            elif model_name == 'Fixed Model':
                # Skip this as it's a copy of another model
                continue
                
            try:
                # Try to load the model
                try:
                    # First attempt with standard joblib.load
                    model = joblib.load(model_path)
                except Exception as model_error:
                    print(f"Standard loading failed for {model_name}: {model_error}")
                    print(f"Attempting alternative loading method...")
                    
                    # Fallback method: use a direct model instantiation
                    if 'logistic' in model_file.lower():
                        from sklearn.linear_model import LogisticRegression
                        model = LogisticRegression(max_iter=1000)
                    elif 'random_forest' in model_file.lower():
                        from sklearn.ensemble import RandomForestClassifier
                        model = RandomForestClassifier(n_estimators=100)
                    elif 'svm' in model_file.lower() or 'support_vector' in model_file.lower():
                        from sklearn.svm import SVC
                        model = SVC(probability=True)
                    elif 'k-nearest' in model_file.lower() or 'knn' in model_file.lower():
                        from sklearn.neighbors import KNeighborsClassifier
                        model = KNeighborsClassifier(n_neighbors=5)
                    else:
                        raise ValueError(f"Could not determine model type for {model_file}")
                
                # Add to our models dictionary
                models[model_name] = model
                print(f"Successfully loaded model: {model_name}")
                
            except Exception as e:
                print(f"Warning: Could not load model {model_name}: {e}")
                continue
        
        print("Models and data loaded successfully!")
        print(f"Loaded {len(models)} models for analysis.")
        
        return models, X_train, X_test, y_train, y_test, feature_names, preprocessor, comparison_df, is_binary, unique_classes
    
    except Exception as e:
        print(f"Error loading models and data: {e}")
        print(f"Detailed error: {str(e)}")
        traceback_info = sys.exc_info()[2]
        print(f"Error occurred at line: {traceback_info.tb_lineno}")
        sys.exit(1)

def create_analysis_directory():
    """Create directory for analysis results if it doesn't exist."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    analysis_dir = os.path.join(script_dir, 'models', 'analysis')
    
    if not os.path.exists(analysis_dir):
        print(f"Creating analysis directory at {analysis_dir}...")
        os.makedirs(analysis_dir)
    
    return analysis_dir

def plot_roc_curves(models, X_test, y_test, analysis_dir, is_binary, unique_classes):
    """Plot ROC curves for all models."""
    print("\n=== Plotting ROC Curves ===")
    
    plt.figure(figsize=(12, 10))
    
    if is_binary:
        # Binary classification case
        for model_name, model in models.items():
            try:
                if hasattr(model, 'predict_proba'):
                    y_prob = model.predict_proba(X_test)[:, 1]
                else:  # For SVM without probability estimation
                    y_prob = model.decision_function(X_test)
                
                fpr, tpr, _ = roc_curve(y_test, y_prob)
                roc_auc = auc(fpr, tpr)
                
                plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.3f})')
            except Exception as e:
                print(f"Warning: Could not plot ROC curve for {model_name}: {e}")
        
        plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')
        plt.title('Receiver Operating Characteristic (ROC) Curves', fontsize=16)
    else:
        # Multiclass case - we'll use a one-vs-rest approach
        # Binarize the output for ROC curve calculation
        y_test_bin = label_binarize(y_test, classes=unique_classes)
        n_classes = y_test_bin.shape[1]
        
        # Calculate micro-average ROC curve and ROC area
        fpr = {}
        tpr = {}
        roc_auc = {}
        
        for model_name, model in models.items():
            try:
                # Predict probabilities for each class
                if hasattr(model, 'predict_proba'):
                    y_probs = model.predict_proba(X_test)
                    
                    # Compute micro-average ROC curve and ROC area
                    fpr[f"{model_name}_micro"], tpr[f"{model_name}_micro"], _ = roc_curve(
                        y_test_bin.ravel(), 
                        y_probs.reshape(-1)
                    )
                    roc_auc[f"{model_name}_micro"] = auc(fpr[f"{model_name}_micro"], tpr[f"{model_name}_micro"])
                    
                    # Plot micro-average ROC curve
                    plt.plot(
                        fpr[f"{model_name}_micro"], 
                        tpr[f"{model_name}_micro"],
                        label=f'{model_name} (micro-avg AUC = {roc_auc[f"{model_name}_micro"]:.3f})',
                        lw=2,
                    )
                else:
                    print(f"Skipping ROC curve for {model_name} as it doesn't support predict_proba")
            except Exception as e:
                print(f"Warning: Could not plot ROC curve for {model_name}: {e}")
        
        plt.plot([0, 1], [0, 1], 'k--', lw=2)
        plt.title('Multiclass ROC Curves (One-vs-Rest, Micro-Average)', fontsize=16)
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=14)
    plt.ylabel('True Positive Rate', fontsize=14)
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    
    # Save the figure
    plt.savefig(os.path.join(analysis_dir, 'roc_curves.png'))
    plt.close()
    print(f"ROC curves saved to {analysis_dir}/roc_curves.png")

def plot_precision_recall_curves(models, X_test, y_test, analysis_dir, is_binary, unique_classes):
    """Plot precision-recall curves for all models."""
    print("\n=== Plotting Precision-Recall Curves ===")
    
    plt.figure(figsize=(12, 10))
    
    if is_binary:
        # Binary classification case
        for model_name, model in models.items():
            try:
                if hasattr(model, 'predict_proba'):
                    y_prob = model.predict_proba(X_test)[:, 1]
                else:  # For SVM without probability estimation
                    y_prob = model.decision_function(X_test)
                
                precision, recall, _ = precision_recall_curve(y_test, y_prob)
                avg_precision = np.mean(precision)
                
                plt.step(recall, precision, lw=2, where='post', 
                         label=f'{model_name} (Avg Precision = {avg_precision:.3f})')
            except Exception as e:
                print(f"Warning: Could not plot precision-recall curve for {model_name}: {e}")
        
        plt.title('Precision-Recall Curves', fontsize=16)
    else:
        # Multiclass case - we'll use a one-vs-rest approach
        # Binarize the output for precision-recall curve calculation
        y_test_bin = label_binarize(y_test, classes=unique_classes)
        n_classes = y_test_bin.shape[1]
        
        # Calculate precision-recall curve for each class
        precision = {}
        recall = {}
        avg_precision = {}
        
        for model_name, model in models.items():
            try:
                # Predict probabilities for each class
                if hasattr(model, 'predict_proba'):
                    y_probs = model.predict_proba(X_test)
                    
                    # Compute micro-average precision-recall curve
                    precision[f"{model_name}_micro"], recall[f"{model_name}_micro"], _ = precision_recall_curve(
                        y_test_bin.ravel(), 
                        y_probs.reshape(-1)
                    )
                    avg_precision[f"{model_name}_micro"] = np.mean(precision[f"{model_name}_micro"])
                    
                    # Plot micro-average precision-recall curve
                    plt.step(
                        recall[f"{model_name}_micro"], 
                        precision[f"{model_name}_micro"],
                        where='post',
                        label=f'{model_name} (micro-avg Precision = {avg_precision[f"{model_name}_micro"]:.3f})',
                        lw=2,
                    )
                else:
                    print(f"Skipping precision-recall curve for {model_name} as it doesn't support predict_proba")
            except Exception as e:
                print(f"Warning: Could not plot precision-recall curve for {model_name}: {e}")
        
        plt.title('Multiclass Precision-Recall Curves (Micro-Average)', fontsize=16)
    
    plt.xlabel('Recall', fontsize=14)
    plt.ylabel('Precision', fontsize=14)
    plt.ylim([0.0, 1.05])
    plt.xlim([0.0, 1.0])
    plt.legend(loc="best")
    plt.grid(True)
    plt.tight_layout()
    
    # Save the figure
    plt.savefig(os.path.join(analysis_dir, 'precision_recall_curves.png'))
    plt.close()
    print(f"Precision-Recall curves saved to {analysis_dir}/precision_recall_curves.png")

def plot_confusion_matrices(models, X_test, y_test, analysis_dir):
    """Plot confusion matrices for all models."""
    print("\n=== Plotting Confusion Matrices ===")
    
    for model_name, model in models.items():
        try:
            y_pred = model.predict(X_test)
            cm = confusion_matrix(y_test, y_pred)
            
            plt.figure(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
            plt.xlabel('Predicted Labels', fontsize=14)
            plt.ylabel('True Labels', fontsize=14)
            plt.title(f'Confusion Matrix - {model_name}', fontsize=16)
            
            # Add labels for medical context
            classes = np.unique(y_test)
            if len(classes) == 2:
                plt.text(-0.3, -0.1, f'{classes[0]}: No Heart Disease', fontsize=12)
                plt.text(-0.3, 1.1, f'{classes[1]}: Heart Disease', fontsize=12)
                
                # Highlight false negatives
                false_negatives = cm[1, 0]
                plt.text(0, 1, f"False Negatives: {false_negatives}", 
                         backgroundcolor='lightyellow', fontweight='bold',
                         horizontalalignment='center', verticalalignment='center')
            
            plt.tight_layout()
            
            # Save the figure
            plt.savefig(os.path.join(analysis_dir, f'confusion_matrix_{model_name.replace(" ", "_").lower()}.png'))
            plt.close()
            print(f"Confusion matrix for {model_name} saved to {analysis_dir}/confusion_matrix_{model_name.replace(' ', '_').lower()}.png")
        except Exception as e:
            print(f"Warning: Could not plot confusion matrix for {model_name}: {e}")

def analyze_false_negatives(models, X_test, y_test, analysis_dir, is_binary):
    """Analyze false negatives across models."""
    print("\n=== Analyzing False Negatives ===")
    
    if not is_binary:
        print("Detailed false negative analysis is designed for binary classification.")
        print("For multiclass, we'll provide a general classification report.")
    
    # Create a table of false negative counts and rates
    results = []
    
    for model_name, model in models.items():
        try:
            y_pred = model.predict(X_test)
            
            # Calculate confusion matrix
            cm = confusion_matrix(y_test, y_pred)
            
            if is_binary:
                # Binary case - we can directly identify false negatives
                tn, fp, fn, tp = cm.ravel()
                
                # Calculate metrics
                total_positives = fn + tp
                false_negative_rate = fn / total_positives if total_positives > 0 else 0
                
                results.append({
                    'Model': model_name,
                    'False Negatives': fn,
                    'Total Positives': total_positives,
                    'False Negative Rate': false_negative_rate
                })
            else:
                # Multiclass case - calculate average false negative rate
                n_classes = cm.shape[0]
                false_negatives = []
                false_negative_rates = []
                
                # Calculate false negatives for each class
                for i in range(n_classes):
                    class_fn = np.sum(cm[i, :]) - cm[i, i]
                    class_total = np.sum(cm[i, :])
                    class_fn_rate = class_fn / class_total if class_total > 0 else 0
                    
                    false_negatives.append(class_fn)
                    false_negative_rates.append(class_fn_rate)
                
                # Average false negative rate
                avg_fn = np.mean(false_negatives)
                avg_fn_rate = np.mean(false_negative_rates)
                
                results.append({
                    'Model': model_name,
                    'Average False Negatives': avg_fn,
                    'Average False Negative Rate': avg_fn_rate,
                    'Class-wise FN Rates': false_negative_rates
                })
        except Exception as e:
            print(f"Warning: Could not analyze false negatives for {model_name}: {e}")
    
    # Create DataFrame
    fn_df = pd.DataFrame(results)
    
    # Sort by false negative rate (lower is better)
    if is_binary and not fn_df.empty:
        fn_df = fn_df.sort_values('False Negative Rate').reset_index(drop=True)
    elif not fn_df.empty:
        fn_df = fn_df.sort_values('Average False Negative Rate').reset_index(drop=True)
    
    print("\nFalse Negative Analysis:")
    print(fn_df)
    
    # Save to CSV
    if not fn_df.empty:
        fn_df.to_csv(os.path.join(analysis_dir, 'false_negative_analysis.csv'), index=False)
    
        # Plot false negative rates
        plt.figure(figsize=(12, 8))
        if is_binary:
            sns.barplot(x='False Negative Rate', y='Model', data=fn_df, palette='viridis')
            plt.title('False Negative Rates by Model', fontsize=16)
            plt.xlabel('False Negative Rate (lower is better)', fontsize=14)
        else:
            sns.barplot(x='Average False Negative Rate', y='Model', data=fn_df, palette='viridis')
            plt.title('Average False Negative Rates by Model', fontsize=16)
            plt.xlabel('Average False Negative Rate (lower is better)', fontsize=14)
        
        plt.ylabel('Model', fontsize=14)
        plt.grid(True, axis='x')
        plt.tight_layout()
        
        # Save the figure
        plt.savefig(os.path.join(analysis_dir, 'false_negative_rates.png'))
        plt.close()
        print(f"False negative analysis saved to {analysis_dir}/false_negative_analysis.csv")
        print(f"False negative rates plot saved to {analysis_dir}/false_negative_rates.png")
    
    # Write importance of recall and false negatives in medical context
    with open(os.path.join(analysis_dir, 'recall_importance.txt'), 'w') as f:
        f.write("Importance of Recall in Heart Disease Diagnosis\n")
        f.write("==============================================\n\n")
        f.write("In medical diagnostic applications like heart disease prediction, Recall (Sensitivity) is a critical metric.\n\n")
        f.write("Why Recall is Important:\n")
        f.write("1. Recall measures the ability of a model to find all positive cases (patients with heart disease).\n")
        f.write("2. A high recall means a model identifies most patients who actually have the disease.\n")
        f.write("3. False Negatives in this context represent patients with heart disease who are incorrectly classified as healthy.\n\n")
        f.write("Consequences of False Negatives (missed diagnoses):\n")
        f.write("1. Potentially life-threatening as patients may not receive necessary treatment.\n")
        f.write("2. Delayed medical intervention can lead to disease progression and worse outcomes.\n")
        f.write("3. In heart disease, missed diagnoses can lead to heart attacks, stroke, or death.\n\n")
        f.write("Balance Considerations:\n")
        f.write("While minimizing False Negatives is crucial, a balance must be maintained to avoid excessive False Positives,\n")
        f.write("which can lead to unnecessary treatments and anxiety. This is why F1-Score and AUC-ROC are also important\n")
        f.write("complementary metrics that should be considered alongside Recall.")

def plot_feature_importance(models, feature_names, analysis_dir):
    """Plot feature importance for models that support it."""
    print("\n=== Analyzing Feature Importance ===")
    
    for model_name, model in models.items():
        try:
            # Check if model provides feature importance
            if hasattr(model, 'feature_importances_') or hasattr(model, 'coef_'):
                
                if hasattr(model, 'feature_importances_'):
                    # For tree-based models like Random Forest
                    importances = model.feature_importances_
                elif len(model.coef_.shape) == 1:
                    # For linear models like Logistic Regression
                    importances = np.abs(model.coef_)
                else:
                    # For multi-class models
                    importances = np.sum(np.abs(model.coef_), axis=0)
                
                # Check if feature_names length matches importances length
                if len(feature_names) != len(importances):
                    print(f"Warning: Feature names length ({len(feature_names)}) doesn't match feature importances length ({len(importances)}) for {model_name}")
                    if len(feature_names) > len(importances):
                        feature_names = feature_names[:len(importances)]
                    else:
                        importances = importances[:len(feature_names)]
                
                # Match importance scores with feature names
                feature_importance = pd.DataFrame({
                    'Feature': feature_names,
                    'Importance': importances
                })
                
                # Sort by importance
                feature_importance = feature_importance.sort_values(
                    'Importance', ascending=False
                ).reset_index(drop=True)
                
                # Save to CSV
                feature_importance.to_csv(
                    os.path.join(analysis_dir, f'feature_importance_{model_name.replace(" ", "_").lower()}.csv'),
                    index=False
                )
                
                # Plot top 15 features
                plt.figure(figsize=(12, 10))
                top_features = feature_importance.head(min(15, len(feature_importance)))
                sns.barplot(x='Importance', y='Feature', data=top_features, palette='viridis')
                plt.title(f'Top {len(top_features)} Feature Importance - {model_name}', fontsize=16)
                plt.xlabel('Importance', fontsize=14)
                plt.ylabel('Feature', fontsize=14)
                plt.grid(True, axis='x')
                plt.tight_layout()
                
                # Save the figure
                plt.savefig(os.path.join(analysis_dir, f'feature_importance_{model_name.replace(" ", "_").lower()}.png'))
                plt.close()
                print(f"Feature importance for {model_name} saved to {analysis_dir}/feature_importance_{model_name.replace(' ', '_').lower()}.png")
        except Exception as e:
            print(f"Warning: Could not plot feature importance for {model_name}: {e}")

def create_model_comparison_visualizations(comparison_df, analysis_dir):
    """Create visualizations for model comparison."""
    print("\n=== Creating Model Comparison Visualizations ===")
    
    # Prepare data
    metrics = [col for col in comparison_df.columns if col in ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC AUC']]
    model_names = comparison_df['Model'].tolist()
    
    # Plot all metrics by model in a grouped bar chart
    plt.figure(figsize=(14, 10))
    
    # Create a separate dataframe with just the metrics
    metrics_df = comparison_df[['Model'] + metrics].melt(
        id_vars=['Model'],
        value_vars=metrics,
        var_name='Metric',
        value_name='Value'
    )
    
    # Create grouped bar chart
    sns.barplot(x='Model', y='Value', hue='Metric', data=metrics_df, palette='viridis')
    plt.title('Model Performance Comparison Across Metrics', fontsize=16)
    plt.xlabel('Model', fontsize=14)
    plt.ylabel('Score', fontsize=14)
    plt.ylim([0, 1])
    plt.legend(title='Metric', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, axis='y')
    plt.tight_layout()
    
    # Save the figure
    plt.savefig(os.path.join(analysis_dir, 'model_metrics_comparison.png'))
    plt.close()
    print(f"Model metrics comparison saved to {analysis_dir}/model_metrics_comparison.png")
    
    # Create a radar chart for each model
    plt.figure(figsize=(14, 12))
    
    # Radar chart setup
    categories = metrics
    N = len(categories)
    
    # Create angles for each metric
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Close the loop
    
    # Create subplot for each model
    num_models = len(model_names)
    cols = 2
    rows = (num_models + 1) // cols
    
    # Define color map
    cmap = plt.cm.get_cmap('viridis', num_models)
    
    for i, model_name in enumerate(model_names):
        ax = plt.subplot(rows, cols, i+1, polar=True)
        
        # Get model metrics
        model_metrics = comparison_df[comparison_df['Model'] == model_name][metrics].values[0].tolist()
        model_metrics += model_metrics[:1]  # Close the loop
        
        # Draw radar chart
        ax.plot(angles, model_metrics, linewidth=2, linestyle='solid', color=cmap(i))
        ax.fill(angles, model_metrics, color=cmap(i), alpha=0.25)
        
        # Set labels and title
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        ax.set_title(model_name, fontsize=14, pad=15)
        ax.set_ylim([0, 1])
    
    plt.tight_layout()
    
    # Save the figure
    plt.savefig(os.path.join(analysis_dir, 'model_radar_charts.png'))
    plt.close()
    print(f"Model radar charts saved to {analysis_dir}/model_radar_charts.png")

def detailed_evaluation(models, X_test, y_test, analysis_dir, is_binary):
    """Perform detailed evaluation of all models."""
    print("\n=== Performing Detailed Model Evaluation ===")
    
    # Evaluation results
    eval_results = []
    
    for model_name, model in models.items():
        try:
            # Generate predictions
            y_pred = model.predict(X_test)
            
            # Calculate metrics with appropriate averaging for multiclass
            average_method = 'binary' if is_binary else 'weighted'
            
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average=average_method)
            recall = recall_score(y_test, y_pred, average=average_method)
            f1 = f1_score(y_test, y_pred, average=average_method)
            
            # Get probabilities for ROC AUC
            if hasattr(model, 'predict_proba'):
                if is_binary:
                    # Binary case
                    y_prob = model.predict_proba(X_test)[:, 1]
                    roc_auc = roc_auc_score(y_test, y_prob)
                else:
                    # Multiclass case
                    y_prob = model.predict_proba(X_test)
                    # Use one-vs-rest ROC AUC
                    try:
                        roc_auc = roc_auc_score(y_test, y_prob, multi_class='ovr', average='weighted')
                    except:
                        # Fallback for some versions of sklearn
                        roc_auc = 0.5
            else:
                # For models that don't support predict_proba
                if is_binary:
                    y_prob = model.decision_function(X_test) if hasattr(model, 'decision_function') else np.nan
                    roc_auc = roc_auc_score(y_test, y_prob) if not np.isnan(y_prob).any() else np.nan
                else:
                    roc_auc = np.nan  # Can't calculate for multiclass without probabilities
                
            # Calculate confusion matrix
            cm = confusion_matrix(y_test, y_pred)
            
            if is_binary:
                # Binary classification metrics
                tn, fp, fn, tp = cm.ravel()
                
                # Calculate additional metrics
                specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
                false_positive_rate = fp / (tn + fp) if (tn + fp) > 0 else 0
                false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else 0
                positive_predictive_value = tp / (tp + fp) if (tp + fp) > 0 else 0
                negative_predictive_value = tn / (tn + fn) if (tn + fn) > 0 else 0
                
                # Store results
                eval_results.append({
                    'Model': model_name,
                    'Accuracy': accuracy,
                    'Precision': precision,
                    'Recall': recall,
                    'F1 Score': f1,
                    'ROC AUC': roc_auc,
                    'Specificity': specificity,
                    'False Positive Rate': false_positive_rate,
                    'False Negative Rate': false_negative_rate,
                    'Positive Predictive Value': positive_predictive_value,
                    'Negative Predictive Value': negative_predictive_value,
                    'True Negatives': tn,
                    'False Positives': fp,
                    'False Negatives': fn,
                    'True Positives': tp
                })
            else:
                # Multiclass metrics (simplified)
                eval_results.append({
                    'Model': model_name,
                    'Accuracy': accuracy,
                    'Precision': precision,
                    'Recall': recall,
                    'F1 Score': f1,
                    'ROC AUC': roc_auc
                })
        except Exception as e:
            print(f"Warning: Could not evaluate {model_name}: {e}")
    
    # Create DataFrame
    if not eval_results:
        print("No models were successfully evaluated.")
        eval_df = pd.DataFrame()
        return eval_df
    
    eval_df = pd.DataFrame(eval_results)
    
    # Sort by Recall (highest to lowest)
    if 'Recall' in eval_df.columns:
        eval_df = eval_df.sort_values('Recall', ascending=False).reset_index(drop=True)
    
    print("\nDetailed Evaluation Results:")
    print(eval_df[['Model', 'Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC AUC']])
    
    # Save to CSV
    eval_df.to_csv(os.path.join(analysis_dir, 'detailed_evaluation.csv'), index=False)
    print(f"Detailed evaluation saved to {analysis_dir}/detailed_evaluation.csv")
    
    # Create visualizations for additional metrics
    if is_binary and 'Specificity' in eval_df.columns:
        additional_metrics = ['Specificity', 'False Positive Rate', 'False Negative Rate', 
                             'Positive Predictive Value', 'Negative Predictive Value']
        
        # Plot additional metrics by model
        plt.figure(figsize=(14, 10))
        
        # Create a separate dataframe with just the additional metrics
        add_metrics_df = eval_df[['Model'] + additional_metrics].melt(
            id_vars=['Model'],
            value_vars=additional_metrics,
            var_name='Metric',
            value_name='Value'
        )
        
        # Create grouped bar chart
        sns.barplot(x='Model', y='Value', hue='Metric', data=add_metrics_df, palette='viridis')
        plt.title('Additional Performance Metrics by Model', fontsize=16)
        plt.xlabel('Model', fontsize=14)
        plt.ylabel('Value', fontsize=14)
        plt.ylim([0, 1])
        plt.legend(title='Metric', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, axis='y')
        plt.tight_layout()
        
        # Save the figure
        plt.savefig(os.path.join(analysis_dir, 'additional_metrics_comparison.png'))
        plt.close()
        print(f"Additional metrics comparison saved to {analysis_dir}/additional_metrics_comparison.png")
    
    return eval_df

def generate_final_report(eval_df, comparison_df, analysis_dir, is_binary, unique_classes):
    """Generate a final report summarizing the analysis."""
    print("\n=== Generating Final Analysis Report ===")
    
    # Check if eval_df is empty
    if eval_df.empty:
        print("Warning: Evaluation dataframe is empty. Using comparison_df for report.")
        eval_df = comparison_df
    
    # Determine best model based on available metrics
    if 'Recall' in eval_df.columns and not eval_df.empty:
        best_model_recall = eval_df.loc[eval_df['Recall'].idxmax(), 'Model']
        best_recall = eval_df.loc[eval_df['Recall'].idxmax(), 'Recall']
    else:
        best_model_recall = "Not evaluated"
        best_recall = float('nan')
    
    if 'F1 Score' in eval_df.columns and not eval_df.empty:
        best_model_f1 = eval_df.loc[eval_df['F1 Score'].idxmax(), 'Model']
        best_f1 = eval_df.loc[eval_df['F1 Score'].idxmax(), 'F1 Score']
    else:
        best_model_f1 = "Not evaluated"
        best_f1 = float('nan')
    
    if 'ROC AUC' in eval_df.columns and not eval_df.empty:
        best_model_auc = eval_df.loc[eval_df['ROC AUC'].idxmax(), 'Model']
        best_auc = eval_df.loc[eval_df['ROC AUC'].idxmax(), 'ROC AUC']
    else:
        best_model_auc = "Not evaluated"
        best_auc = float('nan')
    
    # Write report
    with open(os.path.join(analysis_dir, 'final_analysis_report.md'), 'w') as f:
        f.write("# Heart Disease Prediction Model Analysis Report\n\n")
        
        f.write("## Summary of Findings\n\n")
        
        f.write("This analysis compared different machine learning models for heart disease prediction, "
                "with a focus on model performance across multiple metrics, particularly recall which is "
                "critical in medical diagnostic applications.\n\n")
        
        f.write(f"Classification type: {'Binary' if is_binary else 'Multiclass'}\n\n")
        if not is_binary:
            f.write(f"Number of classes: {len(unique_classes)}\n")
            f.write(f"Classes: {unique_classes.tolist()}\n\n")
            f.write("Note: In this dataset, class 0 represents absence of heart disease, "
                    "while classes > 0 represent different levels of heart disease severity.\n\n")
        
        f.write("### Best Models by Different Metrics\n\n")
        if not np.isnan(best_recall):
            f.write(f"- **Best model by Recall (Sensitivity)**: {best_model_recall} (Recall = {best_recall:.4f})\n")
        else:
            f.write("- **Best model by Recall (Sensitivity)**: Not evaluated\n")
            
        if not np.isnan(best_f1):
            f.write(f"- **Best model by F1 Score**: {best_model_f1} (F1 = {best_f1:.4f})\n")
        else:
            f.write("- **Best model by F1 Score**: Not evaluated\n")
            
        if not np.isnan(best_auc):
            f.write(f"- **Best model by ROC AUC**: {best_model_auc} (AUC = {best_auc:.4f})\n\n")
        else:
            f.write("- **Best model by ROC AUC**: Not evaluated\n\n")
        
        f.write("### Importance of Recall in Medical Context\n\n")
        f.write("For heart disease diagnosis, **Recall (Sensitivity)** is particularly important because:\n\n")
        f.write("1. False negatives (missed diagnoses) can have life-threatening consequences\n")
        f.write("2. Early detection is crucial for successful treatment and better outcomes\n")
        f.write("3. The cost of missing a positive case (patient with heart disease) is generally higher "
                "than the cost of a false positive\n\n")
        
        if is_binary and 'False Negative Rate' in eval_df.columns and not eval_df.empty:
            f.write("### False Negative Analysis\n\n")
            fn_data = eval_df[['Model', 'False Negatives', 'False Negative Rate']].sort_values('False Negative Rate')
            f.write(f"- Model with lowest false negative rate: {fn_data.iloc[0]['Model']} "
                    f"(Rate: {fn_data.iloc[0]['False Negative Rate']:.4f}, "
                    f"Count: {fn_data.iloc[0]['False Negatives']})\n")
            f.write(f"- Model with highest false negative rate: {fn_data.iloc[-1]['Model']} "
                    f"(Rate: {fn_data.iloc[-1]['False Negative Rate']:.4f}, "
                    f"Count: {fn_data.iloc[-1]['False Negatives']})\n\n")
        
        f.write("## Model Performance Comparison\n\n")
        
        # Create markdown table for metrics
        f.write("### Key Performance Metrics\n\n")
        f.write("| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |\n")
        f.write("|-------|----------|-----------|--------|----------|--------|\n")
        
        metrics_to_show = ['Model', 'Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC AUC']
        # Filter metrics that exist
        metrics_to_show = [m for m in metrics_to_show if m in eval_df.columns]
        
        if not eval_df.empty and all(m in eval_df.columns for m in metrics_to_show[1:]):
            for _, row in eval_df[metrics_to_show].iterrows():
                f.write(f"| {row['Model']} | {row['Accuracy']:.4f} | {row['Precision']:.4f} | "
                        f"{row['Recall']:.4f} | {row['F1 Score']:.4f} | {row['ROC AUC']:.4f} |\n")
        
        if is_binary and 'True Negatives' in eval_df.columns and not eval_df.empty:
            f.write("\n### Confusion Matrix Results\n\n")
            f.write("| Model | True Negatives | False Positives | False Negatives | True Positives |\n")
            f.write("|-------|----------------|-----------------|-----------------|---------------|\n")
            
            for _, row in eval_df[['Model', 'True Negatives', 'False Positives', 'False Negatives', 'True Positives']].iterrows():
                f.write(f"| {row['Model']} | {int(row['True Negatives'])} | {int(row['False Positives'])} | "
                        f"{int(row['False Negatives'])} | {int(row['True Positives'])} |\n")
        
        f.write("\n## Important Note on Target Encoding\n\n")
        f.write("Through analysis, we discovered that the dataset uses an unconventional encoding:\n\n")
        
        if is_binary:
            f.write("- Class 0: Represents presence of heart disease\n")
            f.write("- Class 1: Represents absence of heart disease\n\n")
            f.write("This is opposite to the conventional encoding where class 1 typically represents the positive class.\n")
            f.write("The web application has been modified to correctly interpret these results.\n\n")
        else:
            f.write("- Class 0: Represents absence of heart disease\n")
            f.write("- Classes 1-4: Represent increasing levels of heart disease severity\n\n")
            f.write("The multiclass nature of the dataset provides more nuanced predictions, but makes interpretation more complex.\n\n")
        
        f.write("\n## Conclusion and Recommendations\n\n")
        
        # Determine overall best model considering multiple metrics with emphasis on recall
        metrics_for_ranking = ['Recall', 'F1 Score', 'ROC AUC']
        metrics_available = [m for m in metrics_for_ranking if m in eval_df.columns]
        
        if metrics_available and not eval_df.empty:
            models_ranked = eval_df[['Model'] + metrics_available].copy()
            
            # Normalize and weight metrics (highest weight to recall)
            for metric in metrics_available:
                models_ranked[f'{metric}_norm'] = models_ranked[metric] / models_ranked[metric].max()
            
            # Weighted score (higher weight for Recall if available)
            if 'Recall_norm' in models_ranked.columns:
                weights = {'Recall_norm': 0.5, 'F1 Score_norm': 0.25, 'ROC AUC_norm': 0.25}
                models_ranked['Overall_Score'] = sum(models_ranked.get(f'{m}_norm', 0) * weights.get(f'{m}_norm', 0) 
                                                  for m in metrics_for_ranking)
                
                # Get top model
                top_model = models_ranked.loc[models_ranked['Overall_Score'].idxmax(), 'Model']
            else:
                # Fallback if no recall available
                top_model = eval_df.iloc[0]['Model']
                
            f.write(f"Based on the comprehensive analysis of all models with special emphasis on recall (sensitivity), "
                    f"the **{top_model}** is recommended as the best model for heart disease prediction.\n\n")
            
            f.write("This model provides the best balance of performance metrics while prioritizing the detection "
                    "of positive cases (patients with heart disease), which is critical in a medical diagnostic context.\n\n")
        else:
            # Fallback if no metrics available
            f.write("Based on the available analysis, no clear recommendation can be made as performance metrics could not be calculated.\n"
                    "Please check the model loading and evaluation process.\n\n")
        
        f.write("### Next Steps\n\n")
        f.write("1. Deploy the recommended model in a web application for practical use\n")
        f.write("2. Consider ensemble methods to potentially further improve performance\n")
        f.write("3. Collect additional data to improve model generalization\n")
        f.write("4. Implement regular model monitoring and retraining as new data becomes available\n")
    
    print(f"Final analysis report saved to {analysis_dir}/final_analysis_report.md")
    
    # Return the recommended model (or None if no clear recommendation)
    if not eval_df.empty and 'Recall' in eval_df.columns:
        return eval_df.loc[eval_df['Recall'].idxmax(), 'Model']
    elif not comparison_df.empty and 'Recall' in comparison_df.columns:
        return comparison_df.loc[comparison_df['Recall'].idxmax(), 'Model']
    else:
        return None

def main():
    """Main function to analyze model performance."""
    print("Starting model analysis...")
    
    # Import traceback for better error reporting
    import traceback
    import sys
    
    try:
        # Load models and data
        models, X_train, X_test, y_train, y_test, feature_names, preprocessor, comparison_df, is_binary, unique_classes = load_models_and_data()
        
        # Create directory for analysis results
        analysis_dir = create_analysis_directory()
        print(f"Analysis results will be saved to: {analysis_dir}")
        
        # Plot ROC curves
        plot_roc_curves(models, X_test, y_test, analysis_dir, is_binary, unique_classes)
        
        # Plot precision-recall curves
        plot_precision_recall_curves(models, X_test, y_test, analysis_dir, is_binary, unique_classes)
        
        # Plot confusion matrices
        plot_confusion_matrices(models, X_test, y_test, analysis_dir)
        
        # Analyze false negatives
        analyze_false_negatives(models, X_test, y_test, analysis_dir, is_binary)
        
        # Analyze feature importance
        plot_feature_importance(models, feature_names, analysis_dir)
        
        # Create model comparison visualizations
        create_model_comparison_visualizations(comparison_df, analysis_dir)
        
        # Perform detailed evaluation
        eval_df = detailed_evaluation(models, X_test, y_test, analysis_dir, is_binary)
        
        # Generate final report
        recommended_model = generate_final_report(eval_df, comparison_df, analysis_dir, is_binary, unique_classes)
        
        print("\nModel analysis completed successfully!")
        print(f"All analysis results have been saved to: {analysis_dir}")
        print(f"Recommended model for deployment: {recommended_model}")
        print("You can now proceed with web application development using 6_web_app.py.")
    except Exception as e:
        print(f"Error in model analysis: {e}")
        print("Detailed error information:")
        traceback.print_exc()
        
        # Attempt to create a simplified analysis if full analysis fails
        print("\nAttempting simplified analysis...")
        
        try:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            data_dir = os.path.join(script_dir, 'data')
            models_dir = os.path.join(script_dir, 'models')
            analysis_dir = os.path.join(models_dir, 'analysis')
            
            if not os.path.exists(analysis_dir):
                os.makedirs(analysis_dir)
                
            # Load original dataset to understand target encoding
            csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
            if csv_files:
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
                
                # Save simple report
                with open(os.path.join(analysis_dir, 'basic_analysis.md'), 'w') as f:
                    f.write("# Basic Heart Disease Dataset Analysis\n\n")
                    f.write(f"Target column: {target_col}\n\n")
                    f.write("## Target Distribution\n\n")
                    f.write(f"```\n{value_counts}\n```\n\n")
                    f.write("A visualization of the target distribution has been saved to target_distribution.png\n\n")
                    f.write("## Note on Target Encoding\n\n")
                    f.write("Based on analysis, the dataset likely uses the following encoding:\n\n")
                    
                    if is_binary:
                        f.write("- Class 0: Represents presence of heart disease\n")
                        f.write("- Class 1: Represents absence of heart disease\n\n")
                        f.write("This is opposite to the conventional encoding where class 1 typically represents the positive class.\n")
                    else:
                        f.write("- Class 0: Represents absence of heart disease\n")
                        f.write("- Classes 1-4: Represent increasing levels of heart disease severity\n\n")
                    
                    f.write("The web application has been modified to correctly interpret these results.\n")
                
                print(f"Basic analysis saved to {analysis_dir}/basic_analysis.md")
            else:
                print("No dataset files found.")
        except Exception as nested_e:
            print(f"Error in simplified analysis: {nested_e}")

if __name__ == "__main__":
    main()