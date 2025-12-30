#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Diagnostic script for heart disease prediction model.
This script analyzes the dataset, trained model, and makes test predictions
to diagnose issues with the heart disease prediction.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler

# Set the style for plots
plt.style.use('seaborn-v0_8')
sns.set(font_scale=1.2)
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['figure.dpi'] = 100

def load_original_data():
    """Load the original dataset."""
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
    print(f"Loading original dataset from {file_path}...")
    
    try:
        df = pd.read_csv(file_path)
        print(f"Dataset loaded successfully! Shape: {df.shape}")
        return df, file_path
    except Exception as e:
        print(f"Error loading dataset: {e}")
        sys.exit(1)

def examine_target_variable(df):
    """Examine the target variable distribution and encoding."""
    print("\n=== Target Variable Analysis ===")
    
    # Identify potential target columns
    potential_targets = []
    for col in df.columns:
        if col.lower() in ['target', 'num', 'diagnosis', 'disease', 'heart_disease', 'class']:
            potential_targets.append(col)
    
    if not potential_targets:
        # If no obvious target column is found, assume it's the last column
        target_col = df.columns[-1]
        potential_targets = [target_col]
        print(f"No obvious target column found. Assuming last column: {target_col}")
    else:
        print(f"Potential target columns found: {potential_targets}")
    
    # Analyze each potential target
    for target_col in potential_targets:
        print(f"\nAnalyzing target column: {target_col}")
        
        # Value counts
        value_counts = df[target_col].value_counts().sort_index()
        print(f"Value counts:\n{value_counts}")
        
        # Check if binary or multiclass
        unique_values = df[target_col].unique()
        print(f"Unique values: {unique_values}")
        print(f"Number of classes: {len(unique_values)}")
        
        # For binary classification, analyze class balance
        if len(unique_values) == 2:
            pos_rate = df[target_col].mean()
            print(f"Positive class rate: {pos_rate:.4f} ({pos_rate*100:.2f}%)")
            print(f"Negative class rate: {1-pos_rate:.4f} ({(1-pos_rate)*100:.2f}%)")
        
        # Visualize target distribution
        plt.figure(figsize=(10, 6))
        sns.countplot(x=target_col, data=df)
        plt.title(f'Distribution of {target_col}')
        plt.tight_layout()
        plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), f'target_distribution_{target_col}.png'))
        plt.close()
    
    # Return the last target column analyzed as the presumed correct one
    return potential_targets[-1]

def examine_trained_model():
    """Load and examine the trained model and preprocessor."""
    print("\n=== Trained Model Analysis ===")
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(script_dir, 'models')
    
    try:
        # Load best model
        model_path = os.path.join(models_dir, 'best_model.pkl')
        if not os.path.exists(model_path):
            print("Error: Best model file not found.")
            return None, None, None
        
        model = joblib.load(model_path)
        print(f"Model loaded: {type(model).__name__}")
        
        # Load preprocessor
        preprocessor_path = os.path.join(models_dir, 'preprocessor.pkl')
        preprocessor = joblib.load(preprocessor_path)
        print("Preprocessor loaded")
        
        # Load feature names
        feature_names_path = os.path.join(models_dir, 'feature_names.pkl')
        feature_names = joblib.load(feature_names_path)
        print(f"Feature names loaded: {len(feature_names)} features")
        
        # Load model comparison info
        comparison_path = os.path.join(models_dir, 'model_comparison.csv')
        if os.path.exists(comparison_path):
            comparison_df = pd.read_csv(comparison_path)
            print("\nModel Comparison Metrics:")
            print(comparison_df)
        
        # Load model info
        model_info_path = os.path.join(models_dir, 'model_info.txt')
        if os.path.exists(model_info_path):
            print("\nModel Info:")
            with open(model_info_path, 'r') as f:
                print(f.read())
        
        # Analyze model parameters
        print("\nModel parameters:")
        for param, value in model.get_params().items():
            print(f"  {param}: {value}")
        
        # For certain model types, get feature importance
        if hasattr(model, 'feature_importances_'):
            print("\nFeature Importance:")
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1]
            for i in range(min(10, len(feature_names))):
                print(f"  {feature_names[indices[i]]}: {importances[indices[i]]:.4f}")
        elif hasattr(model, 'coef_'):
            print("\nFeature Coefficients:")
            coefs = model.coef_[0] if len(model.coef_.shape) > 1 else model.coef_
            indices = np.argsort(np.abs(coefs))[::-1]
            for i in range(min(10, len(feature_names))):
                print(f"  {feature_names[indices[i]]}: {coefs[indices[i]]:.4f}")
        
        return model, preprocessor, feature_names
    
    except Exception as e:
        print(f"Error examining trained model: {e}")
        return None, None, None

def test_with_examples(model, preprocessor, feature_names, df, target_col):
    """Test the model with known examples from the dataset."""
    print("\n=== Testing Model with Examples ===")
    
    if model is None or preprocessor is None:
        print("Model or preprocessor not available for testing.")
        return
    
    try:
        # Create a copy of the dataset to avoid modifications
        df_copy = df.copy()
        
        # Get feature names from the preprocessor
        model_features = feature_names
        
        # Select positive and negative examples from the dataset
        positive_samples = df_copy[df_copy[target_col] == 1].sample(min(5, sum(df_copy[target_col] == 1)))
        negative_samples = df_copy[df_copy[target_col] == 0].sample(min(5, sum(df_copy[target_col] == 0)))
        
        test_samples = pd.concat([positive_samples, negative_samples])
        
        print(f"\nTesting with {len(test_samples)} examples from the dataset")
        
        # Make predictions
        X_test = test_samples.drop(columns=[target_col])
        y_true = test_samples[target_col]
        
        # Add required columns if missing
        for col in ['id', 'dataset', 'thalch']:
            if col not in X_test.columns and col in model_features:
                X_test[col] = 1  # Default value
        
        # Apply preprocessing
        X_processed = preprocessor.transform(X_test)
        
        # Make predictions
        y_pred = model.predict(X_processed)
        
        # Get probabilities if available
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_processed)[:, 1]
        else:
            y_prob = np.zeros_like(y_pred)
            
        # Create a results dataframe
        results = pd.DataFrame({
            'True': y_true.values,
            'Predicted': y_pred,
            'Probability': y_prob
        })
        
        print("\nPrediction Results:")
        print(results)
        
        # Calculate accuracy and metrics
        accuracy = (results['True'] == results['Predicted']).mean()
        print(f"\nAccuracy on examples: {accuracy:.4f}")
        
        # Create confusion matrix
        cm = confusion_matrix(results['True'], results['Predicted'])
        print("\nConfusion Matrix:")
        print(cm)
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(results['True'], results['Predicted']))
        
        # Check inverse predictions - see if the model might have inverted labels
        inverse_pred = 1 - y_pred
        inverse_acc = (y_true == inverse_pred).mean()
        print(f"\nInverse prediction accuracy: {inverse_acc:.4f}")
        if inverse_acc > accuracy:
            print("WARNING: Model may have inverted labels! Inverse predictions are more accurate.")
        
    except Exception as e:
        print(f"Error testing model with examples: {e}")

def create_synthetic_test_cases():
    """Create synthetic test cases with clear risk profiles."""
    print("\n=== Creating Synthetic Test Cases ===")
    
    # Create low and high risk profiles
    low_risk = {
        'age': 35,
        'sex': 0,  # Female
        'cp': 1,  # Typical Angina
        'trestbps': 110,  # Normal blood pressure
        'chol': 180,  # Normal cholesterol
        'fbs': 0,  # Normal fasting blood sugar
        'restecg': 0,  # Normal ECG
        'thalach': 180,  # Good maximum heart rate
        'exang': 0,  # No exercise-induced angina
        'oldpeak': 0.0,  # No ST depression
        'slope': 1,  # Upsloping ST segment
        'ca': 0,  # No major vessels colored
        'thal': 1,  # Normal
        'id': 1,
        'dataset': 'Cleveland'
    }
    
    high_risk = {
        'age': 70,
        'sex': 1,  # Male
        'cp': 4,  # Asymptomatic
        'trestbps': 190,  # Very high blood pressure
        'chol': 350,  # Very high cholesterol
        'fbs': 1,  # High fasting blood sugar
        'restecg': 2,  # Left Ventricular Hypertrophy
        'thalach': 100,  # Very low maximum heart rate
        'exang': 1,  # Exercise-induced angina present
        'oldpeak': 4.5,  # Severe ST depression
        'slope': 3,  # Downsloping ST segment
        'ca': 3,  # 3 major vessels colored
        'thal': 3,  # Reversible defect
        'id': 2,
        'dataset': 'Cleveland'
    }
    
    # Create intermediate risk profiles
    medium_low_risk = low_risk.copy()
    medium_low_risk.update({'age': 45, 'sex': 1, 'chol': 220, 'thalach': 150, 'id': 3})
    
    medium_high_risk = high_risk.copy()
    medium_high_risk.update({'age': 60, 'chol': 280, 'trestbps': 150, 'thalach': 130, 'id': 4})
    
    # Combine into a dataframe
    test_cases = pd.DataFrame([low_risk, medium_low_risk, medium_high_risk, high_risk])
    
    print("Created synthetic test cases:")
    print(test_cases[['age', 'sex', 'trestbps', 'chol', 'thalach']])
    
    return test_cases

def test_with_synthetic_cases(model, preprocessor, feature_names):
    """Test the model with synthetic cases."""
    print("\n=== Testing Model with Synthetic Cases ===")
    
    if model is None or preprocessor is None:
        print("Model or preprocessor not available for testing.")
        return
    
    try:
        # Create synthetic test cases
        test_cases = create_synthetic_test_cases()
        
        # Apply preprocessing
        X_processed = preprocessor.transform(test_cases)
        
        # Make predictions
        y_pred = model.predict(X_processed)
        
        # Get probabilities if available
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_processed)[:, 1]
        else:
            # For SVM without probability estimation
            y_prob = model.decision_function(X_processed)
            # Scale to approximate probabilities
            y_prob = 1 / (1 + np.exp(-y_prob))
            
        # Add predictions to test cases
        test_cases['Predicted'] = y_pred
        test_cases['Probability'] = y_prob
        
        print("\nSynthetic Test Results:")
        print(test_cases[['age', 'sex', 'trestbps', 'chol', 'thalach', 'Predicted', 'Probability']])
        
        # Analyze predictions
        if test_cases.loc[0, 'Probability'] > test_cases.loc[3, 'Probability']:
            print("\nWARNING: Model gives higher risk to low-risk profile than high-risk profile!")
            print("This suggests the model may have inverse relationship with risk factors.")
        
        # Check if predictions follow expected risk gradient
        expected_order = [0, 1, 2, 3]  # Low to high risk
        actual_order = test_cases.sort_values('Probability').index.tolist()
        
        if expected_order == actual_order:
            print("\nGood: Model predictions follow the expected risk gradient (low to high).")
        else:
            print("\nWARNING: Model predictions do not follow expected risk gradient.")
            print(f"Expected order: {expected_order}")
            print(f"Actual order: {actual_order}")
        
    except Exception as e:
        print(f"Error testing model with synthetic cases: {e}")

def create_fix_script(model, preprocessor, feature_names, df, target_col):
    """Create a script to fix the model if issues are detected."""
    print("\n=== Creating Fix Script ===")
    
    script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fix_model.py')
    
    with open(script_path, 'w') as f:
        f.write("""#!/usr/bin/env python
# -*- coding: utf-8 -*-

\"\"\"
Script to fix issues with the heart disease prediction model.
This script adjusts the model to ensure predictions align with expected risk profiles.
\"\"\"

import os
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt

def load_data_and_model():
    \"\"\"Load the original dataset and trained model.\"\"\"
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, 'data')
    models_dir = os.path.join(script_dir, 'models')
    
    # Load dataset
    csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    if not csv_files:
        print("Error: No CSV files found in the data directory.")
        sys.exit(1)
    
    file_path = os.path.join(data_dir, csv_files[0])
    print(f"Loading dataset from {file_path}...")
    df = pd.read_csv(file_path)
    
    # Load model and preprocessor
    model_path = os.path.join(models_dir, 'best_model.pkl')
    preprocessor_path = os.path.join(models_dir, 'preprocessor.pkl')
    feature_names_path = os.path.join(models_dir, 'feature_names.pkl')
    
    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    feature_names = joblib.load(feature_names_path)
    
    return df, model, preprocessor, feature_names, models_dir

def fix_inverted_predictions(model, models_dir):
    \"\"\"Fix the model if it has inverted predictions.\"\"\"
    print("\\n=== Fixing Inverted Predictions ===")
    
    # For logistic regression, invert the coefficients
    if isinstance(model, LogisticRegression):
        print("Inverting logistic regression coefficients...")
        model.coef_ = -model.coef_
        model.intercept_ = -model.intercept_
    
    # For random forest, we need to create a wrapper model
    else:
        print("Creating a wrapper model to invert predictions...")
        original_model = model
        
        class InvertedModel:
            def __init__(self, model):
                self.model = model
            
            def predict(self, X):
                return 1 - self.model.predict(X)
            
            def predict_proba(self, X):
                probas = self.model.predict_proba(X)
                return np.column_stack((probas[:, 1], probas[:, 0]))
            
            def get_params(self, deep=True):
                return {'model': self.model}
            
            def __getattr__(self, name):
                return getattr(self.model, name)
        
        model = InvertedModel(original_model)
    
    # Save the fixed model
    fixed_model_path = os.path.join(models_dir, 'fixed_model.pkl')
    joblib.dump(model, fixed_model_path)
    print(f"Fixed model saved to {fixed_model_path}")
    
    return model

def test_synthetic_cases(model, preprocessor):
    \"\"\"Test the model with synthetic cases.\"\"\"
    print("\\n=== Testing Fixed Model ===")
    
    # Create low and high risk profiles
    low_risk = {
        'age': 35,
        'sex': 0,  # Female
        'cp': 1,  # Typical Angina
        'trestbps': 110,  # Normal blood pressure
        'chol': 180,  # Normal cholesterol
        'fbs': 0,  # Normal fasting blood sugar
        'restecg': 0,  # Normal ECG
        'thalach': 180,  # Good maximum heart rate
        'thalch': 180,  # Same as above, alternate spelling
        'exang': 0,  # No exercise-induced angina
        'oldpeak': 0.0,  # No ST depression
        'slope': 1,  # Upsloping ST segment
        'ca': 0,  # No major vessels colored
        'thal': 1,  # Normal
        'id': 1,
        'dataset': 'Cleveland'
    }
    
    high_risk = {
        'age': 70,
        'sex': 1,  # Male
        'cp': 4,  # Asymptomatic
        'trestbps': 190,  # Very high blood pressure
        'chol': 350,  # Very high cholesterol
        'fbs': 1,  # High fasting blood sugar
        'restecg': 2,  # Left Ventricular Hypertrophy
        'thalach': 100,  # Very low maximum heart rate
        'thalch': 100,  # Same as above, alternate spelling
        'exang': 1,  # Exercise-induced angina present
        'oldpeak': 4.5,  # Severe ST depression
        'slope': 3,  # Downsloping ST segment
        'ca': 3,  # 3 major vessels colored
        'thal': 3,  # Reversible defect
        'id': 2,
        'dataset': 'Cleveland'
    }
    
    # Create dataframe
    test_cases = pd.DataFrame([low_risk, high_risk])
    
    # Apply preprocessing
    X_processed = preprocessor.transform(test_cases)
    
    # Make predictions
    y_pred = model.predict(X_processed)
    
    # Get probabilities if available
    if hasattr(model, 'predict_proba'):
        y_prob = model.predict_proba(X_processed)[:, 1]
    else:
        # For SVM without probability estimation
        y_prob = model.decision_function(X_processed)
        # Scale to approximate probabilities
        y_prob = 1 / (1 + np.exp(-y_prob))
        
    # Add predictions to test cases
    test_cases['Predicted'] = y_pred
    test_cases['Probability'] = y_prob
    
    print("\\nTest Results:")
    print(test_cases[['age', 'sex', 'trestbps', 'chol', 'thalach', 'Predicted', 'Probability']])
    
    return test_cases

def main():
    \"\"\"Main function to fix the model.\"\"\"
    print("Starting model fixing process...")
    
    # Load data and model
    df, model, preprocessor, feature_names, models_dir = load_data_and_model()
    
    # Fix inverted predictions
    fixed_model = fix_inverted_predictions(model, models_dir)
    
    # Test with synthetic cases
    test_cases = test_synthetic_cases(fixed_model, preprocessor)
    
    # Verify if the fix worked
    if test_cases.loc[0, 'Probability'] < test_cases.loc[1, 'Probability']:
        print("\\nFix successful! The model now gives higher risk to high-risk profile.")
    else:
        print("\\nFix was not successful. Further investigation needed.")
    
    print("\\nTo use the fixed model in the web app, modify 6_web_app.py to load 'fixed_model.pkl' instead of 'best_model.pkl'.")

if __name__ == "__main__":
    main()
""")
    
    print(f"Fix script created: {script_path}")
    print("Run this script with 'python fix_model.py' if the diagnostic confirms inverted predictions.")

def main():
    """Main function for model diagnosis."""
    print("Starting model diagnosis...")
    
    # Load original data
    df, file_path = load_original_data()
    
    # Examine target variable
    target_col = examine_target_variable(df)
    
    # Load and examine trained model
    model, preprocessor, feature_names = examine_trained_model()
    
    # Test with examples from the dataset
    test_with_examples(model, preprocessor, feature_names, df, target_col)
    
    # Test with synthetic cases
    test_with_synthetic_cases(model, preprocessor, feature_names)
    
    # Create fix script
    create_fix_script(model, preprocessor, feature_names, df, target_col)
    
    print("\nDiagnosis complete! Check the output for issues and use fix_model.py if needed.")

if __name__ == "__main__":
    main()