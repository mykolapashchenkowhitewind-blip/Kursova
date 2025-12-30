#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Web application for heart disease risk prediction.
This script creates a Streamlit application that allows users to input their
clinical parameters and receive a prediction about their heart disease risk.
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
import streamlit as st

def load_model_and_preprocessor():
    """Load the trained model and preprocessor."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(script_dir, 'models')
    
    # Check if models directory exists
    if not os.path.exists(models_dir):
        st.error("Error: Models directory not found.")
        st.error("Please run the previous scripts to train the models first.")
        st.stop()
    
    try:
        # Load best model - we will handle the prediction reversal in the predict function
        model_path = os.path.join(models_dir, 'best_model.pkl')  # Using fixed model
        if not os.path.exists(model_path):
            st.error("Error: Best model file not found.")
            st.error("Please run 4_model_training.py and 5_model_analysis.py first.")
            st.stop()
        
        model = joblib.load(model_path)
        st.sidebar.success(f"Loaded model: {os.path.basename(model_path)}")
        
        # Load preprocessor
        preprocessor_path = os.path.join(models_dir, 'preprocessor.pkl')
        preprocessor = joblib.load(preprocessor_path)
        
        # Load feature names
        feature_names_path = os.path.join(models_dir, 'feature_names.pkl')
        feature_names = joblib.load(feature_names_path)
        
        return model, preprocessor, feature_names
    
    except Exception as e:
        st.error(f"Error loading model and preprocessor: {e}")
        st.stop()

def predict_heart_disease_risk(model, preprocessor, input_data):
    """Make prediction using the trained model with correct interpretation."""
    try:
        # Add missing columns that might be required by the model but aren't user inputs
        if 'id' not in input_data:
            input_data['id'] = 1  # Default ID value
        
        if 'dataset' not in input_data:
            input_data['dataset'] = 'Cleveland'  # Default dataset value
        
        # Make sure thalch is correctly named (might be 'thalach' in the input)
        if 'thalch' not in input_data and 'thalach' in input_data:
            input_data['thalch'] = input_data['thalach']
        
        # Convert input data to DataFrame
        input_df = pd.DataFrame([input_data])
        
        # Debug information
        with st.sidebar.expander("Input Data", expanded=False):
            st.write(f"Input features: {input_df.columns.tolist()}")
            st.write("Input values:")
            st.write(input_df)
        
        # Preprocess the input data
        input_processed = preprocessor.transform(input_df)
        
        # Make prediction with the model
        raw_prediction = model.predict(input_processed)[0]
        
        # Get raw probability - for multiclass models
        if hasattr(model, 'predict_proba'):
            # Get the probabilities for all classes
            proba_array = model.predict_proba(input_processed)[0]
            
            # Since this is a multiclass model with classes 0-4 where:
            # - Class 0: No disease
            # - Classes 1-4: Increasing severity of disease
            # We should sum up probabilities for classes 1-4 to get total disease probability
            raw_probability = sum(proba_array[1:]) if len(proba_array) > 1 else 0
        else:
            # For SVM without probability estimation
            if hasattr(model, 'decision_function'):
                decision = model.decision_function(input_processed)[0]
                raw_probability = 1 / (1 + np.exp(-decision))
            else:
                raw_probability = float(raw_prediction)

        # For prediction display: 
        # 0 means "No disease" and should convert to "LOW RISK"
        # 1-4 means "Disease" and should convert to "HIGH RISK"
        prediction = 1 if raw_prediction > 0 else 0
        
        # Probability should reflect chance of disease (not chance of class)
        probability = raw_probability
        
        # Add prediction info to debug
        with st.sidebar.expander("Prediction Details", expanded=True):
            st.write(f"Raw model prediction class: {raw_prediction}")
            st.write(f"Disease probability: {raw_probability:.4f}")
            st.write(f"Simplified prediction (0=Low Risk, 1=High Risk): {prediction}")
            st.write(f"Final probability shown to user: {probability:.4f}")
            st.write("Note: In our dataset, class 0 means no heart disease, while classes 1-4 indicate increasing severity of heart disease.")
        
        return prediction, probability
    
    except Exception as e:
        st.error(f"Error making prediction: {e}")
        # Show more detailed error information to help debugging
        st.sidebar.error(f"Detailed error: {str(e)}")
        st.sidebar.error(f"Input data keys: {list(input_data.keys())}")
        st.stop()

def format_feature_name(name):
    """Format feature name for display."""
    return name.replace('_', ' ').title()

# Preset configurations for low and high risk
def get_low_risk_preset():
    """Return parameter values likely to result in low risk prediction."""
    return {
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

def get_high_risk_preset():
    """Return parameter values likely to result in high risk prediction."""
    return {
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
        'id': 1,
        'dataset': 'Cleveland'
    }

def run_web_app():
    """Run the Streamlit web application."""
    st.set_page_config(
        page_title="Heart Disease Risk Predictor",
        page_icon="❤️",
        layout="wide"
    )
    
    st.title("❤️ Heart Disease Risk Predictor")
    st.write("""
    This application uses machine learning to predict the risk of heart disease based on 
    clinical parameters. Enter your information in the form below to get a prediction.
    """)
    
    # Display information about the model's prediction classes
    st.info("""
    ℹ️ **Model Information**: This application uses a multiclass prediction model where:
    - Class 0: Indicates absence of heart disease (LOW RISK)
    - Classes 1-4: Indicate increasing levels of heart disease severity (HIGH RISK)
    
    The probability shown represents your calculated risk of heart disease.
    """)
    
    # Load model and preprocessor
    model, preprocessor, feature_names = load_model_and_preprocessor()
    
    # Display model information
    model_type = type(model).__name__
    st.sidebar.header("Model Information")
    st.sidebar.info(f"""
    **Model Type**: {model_type}
    
    This model was trained on the UCI Heart Disease dataset and achieved high performance metrics,
    particularly for recall (sensitivity), which is critical for medical diagnostic applications.
    
    The prediction is based on various clinical parameters including age, sex, chest pain type,
    blood pressure, cholesterol levels, and other factors.
    """)
    
    # Create form for user input
    st.subheader("Patient Information")
    
    # Add preset buttons for low and high risk profiles
    col_preset1, col_preset2 = st.columns(2)
    
    # Initialize session state for storing user inputs
    if 'user_inputs' not in st.session_state:
        st.session_state.user_inputs = {}
    
    # Create preset buttons
    with col_preset1:
        if st.button("📊 Fill with Low Risk Profile", use_container_width=True, 
                    help="Pre-fill the form with values that are likely to predict low risk"):
            st.session_state.user_inputs = get_low_risk_preset()
            st.success("Form filled with low risk profile! Scroll down to see the values.")
    
    with col_preset2:
        if st.button("⚠️ Fill with High Risk Profile", use_container_width=True,
                    help="Pre-fill the form with values that are likely to predict high risk"):
            st.session_state.user_inputs = get_high_risk_preset()
            st.success("Form filled with high risk profile! Scroll down to see the values.")
    
    # Use two columns for the form to make it more compact
    col1, col2 = st.columns(2)
    
    # Dictionary to store user inputs
    user_inputs = st.session_state.user_inputs.copy() if st.session_state.user_inputs else {}
    
    with col1:
        # Demographic Information
        st.markdown("#### Demographic Information")
        
        # Age input (numeric)
        age = st.number_input("Age", min_value=18, max_value=100, 
                              value=user_inputs.get('age', 50))
        user_inputs['age'] = age
        
        # Sex input (categorical)
        sex_options = {"Male": 1, "Female": 0}
        sex_display = next((k for k, v in sex_options.items() if v == user_inputs.get('sex')), "Male")
        sex = st.selectbox("Sex", list(sex_options.keys()), index=list(sex_options.keys()).index(sex_display))
        user_inputs['sex'] = sex_options[sex]
        
        # Clinical Measurements
        st.markdown("#### Clinical Measurements")
        
        # Resting Blood Pressure (numeric)
        trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=80, max_value=220, 
                                 value=user_inputs.get('trestbps', 120))
        user_inputs['trestbps'] = trestbps
        
        # Cholesterol (numeric)
        chol = st.number_input("Cholesterol (mg/dl)", min_value=100, max_value=600, 
                              value=user_inputs.get('chol', 230))
        user_inputs['chol'] = chol
        
        # Fasting Blood Sugar (categorical)
        fbs_options = {"No": 0, "Yes": 1}
        fbs_display = next((k for k, v in fbs_options.items() if v == user_inputs.get('fbs')), "No")
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", list(fbs_options.keys()), 
                          index=list(fbs_options.keys()).index(fbs_display))
        user_inputs['fbs'] = fbs_options[fbs]
        
        # Maximum Heart Rate (numeric)
        thalach = st.number_input("Maximum Heart Rate", min_value=60, max_value=220, 
                                value=user_inputs.get('thalach', 150))
        user_inputs['thalach'] = thalach
        # Also add thalch key for compatibility
        user_inputs['thalch'] = thalach
        
    with col2:
        # Cardiac Information
        st.markdown("#### Cardiac Information")
        
        # Chest Pain Type (categorical)
        cp_options = {
            "Typical Angina": 1,
            "Atypical Angina": 2,
            "Non-anginal Pain": 3,
            "Asymptomatic": 4
        }
        cp_display = next((k for k, v in cp_options.items() if v == user_inputs.get('cp')), "Typical Angina")
        cp = st.selectbox("Chest Pain Type", list(cp_options.keys()), 
                         index=list(cp_options.keys()).index(cp_display))
        user_inputs['cp'] = cp_options[cp]
        
        # Resting ECG (categorical)
        restecg_options = {
            "Normal": 0,
            "ST-T Wave Abnormality": 1,
            "Left Ventricular Hypertrophy": 2
        }
        restecg_display = next((k for k, v in restecg_options.items() if v == user_inputs.get('restecg')), "Normal")
        restecg = st.selectbox("Resting ECG", list(restecg_options.keys()), 
                              index=list(restecg_options.keys()).index(restecg_display))
        user_inputs['restecg'] = restecg_options[restecg]
        
        # Exercise Induced Angina (categorical)
        exang_options = {"No": 0, "Yes": 1}
        exang_display = next((k for k, v in exang_options.items() if v == user_inputs.get('exang')), "No")
        exang = st.selectbox("Exercise Induced Angina", list(exang_options.keys()), 
                            index=list(exang_options.keys()).index(exang_display))
        user_inputs['exang'] = exang_options[exang]
        
        # ST Depression (numeric)
        oldpeak = st.number_input("ST Depression Induced by Exercise", min_value=0.0, max_value=10.0, 
                                value=user_inputs.get('oldpeak', 1.0), step=0.1)
        user_inputs['oldpeak'] = oldpeak
        
        # Slope of Peak Exercise ST Segment (categorical)
        slope_options = {
            "Upsloping": 1,
            "Flat": 2,
            "Downsloping": 3
        }
        slope_display = next((k for k, v in slope_options.items() if v == user_inputs.get('slope')), "Upsloping")
        slope = st.selectbox("Slope of Peak Exercise ST Segment", list(slope_options.keys()), 
                            index=list(slope_options.keys()).index(slope_display))
        user_inputs['slope'] = slope_options[slope]
        
        # Number of Major Vessels (categorical)
        ca_value = user_inputs.get('ca', 0)
        ca = st.selectbox("Number of Major Vessels Colored by Fluoroscopy", [0, 1, 2, 3], 
                         index=[0, 1, 2, 3].index(ca_value) if ca_value in [0, 1, 2, 3] else 0)
        user_inputs['ca'] = ca
        
        # Thalassemia (categorical)
        thal_options = {
            "Normal": 1,
            "Fixed Defect": 2,
            "Reversible Defect": 3
        }
        thal_display = next((k for k, v in thal_options.items() if v == user_inputs.get('thal')), "Normal")
        thal = st.selectbox("Thalassemia", list(thal_options.keys()), 
                           index=list(thal_options.keys()).index(thal_display))
        user_inputs['thal'] = thal_options[thal]
    
    # Add required fields for the model
    user_inputs['id'] = 1  # Default ID value
    user_inputs['dataset'] = 'Cleveland'  # Default dataset value
    
    # Update session state
    st.session_state.user_inputs = user_inputs.copy()
    
    # Prediction button
    st.markdown("---")
    predict_button = st.button("Predict Heart Disease Risk", key="predict_button", use_container_width=True)
    if predict_button:
        with st.spinner("Analyzing your risk factors..."):
            # Make prediction
            prediction, probability = predict_heart_disease_risk(model, preprocessor, user_inputs)
            
            # Display prediction
            st.markdown("## Prediction Result")
            
            # Create a nice card-like container for the result
            result_container = st.container()
            
            with result_container:
                cols = st.columns([1, 3, 1])
                with cols[1]:
                    if prediction == 1:
                        st.markdown(f"""
                        <div style="padding: 20px; border-radius: 10px; background-color: rgba(255, 100, 100, 0.2); text-align: center;">
                            <h2 style="color: #d9534f;">⚠️ HIGH RISK ⚠️</h2>
                            <p style="font-size: 18px;">The model predicts that you may have a <strong>HIGH risk</strong> of heart disease.</p>
                            <p style="font-size: 16px;">Disease Probability: {probability:.2%}</p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div style="padding: 20px; border-radius: 10px; background-color: rgba(100, 255, 100, 0.2); text-align: center;">
                            <h2 style="color: #5cb85c;">✅ LOW RISK ✅</h2>
                            <p style="font-size: 18px;">The model predicts that you have a <strong>LOW risk</strong> of heart disease.</p>
                            <p style="font-size: 16px;">Disease Probability: {probability:.2%}</p>
                        </div>
                        """, unsafe_allow_html=True)
            
            # Disclaimer
            st.markdown("""
            **Disclaimer**: This prediction is for informational purposes only and should not be considered as 
            medical advice. Please consult with a healthcare professional for proper diagnosis and treatment.
            """)
            
            # Explanation of the prediction factors
            st.subheader("Important Factors in Your Risk Assessment")
            st.write("""
            The following factors have been considered in your risk assessment. The importance of each
            factor varies based on the model used and your specific inputs.
            """)
            
            # List important risk factors based on common medical knowledge
            risk_factors = {
                'Age': "Age is a significant risk factor for heart disease, with risk increasing as you age.",
                'Sex': "Men generally have a higher risk of heart disease, though the risk for women increases after menopause.",
                'Chest Pain Type': "Certain types of chest pain are more strongly associated with heart disease.",
                'Resting Blood Pressure': "High blood pressure is a major risk factor for heart disease.",
                'Cholesterol': "High cholesterol levels can lead to buildup in the arteries, increasing heart disease risk.",
                'Fasting Blood Sugar': "Elevated blood sugar levels can damage blood vessels and nerves that control the heart.",
                'Maximum Heart Rate': "Abnormal heart rate responses can indicate underlying heart problems.",
                'Exercise Induced Angina': "Chest pain during exercise is a concerning sign for potential heart disease."
            }
            
            for factor, explanation in risk_factors.items():
                st.markdown(f"**{factor}**: {explanation}")
            
            # Next steps recommendation
            st.subheader("Recommended Next Steps")
            if prediction == 1:
                st.markdown("""
                * **Consult a Healthcare Provider**: Based on this high-risk prediction, it's recommended to consult with a
                  healthcare provider for a thorough evaluation.
                * **Consider Additional Testing**: Your doctor may recommend additional tests like an ECG, stress test,
                  or coronary angiogram.
                * **Lifestyle Modifications**: Even before your appointment, consider heart-healthy lifestyle changes like
                  improving diet, increasing physical activity, and quitting smoking if applicable.
                """)
            else:
                st.markdown("""
                * **Regular Check-ups**: Continue with regular health check-ups to monitor your cardiovascular health.
                * **Maintain a Healthy Lifestyle**: A heart-healthy diet, regular exercise, and avoiding tobacco are
                  important for maintaining low risk.
                * **Know Your Numbers**: Keep track of your blood pressure, cholesterol, and blood sugar levels.
                """)
    
    # Add information about the dataset and model
    st.sidebar.markdown("---")
    st.sidebar.header("About This Application")
    st.sidebar.info("""
    This application is part of a comparative analysis of machine learning methods for heart disease diagnosis.
    
    The dataset used is the UCI Heart Disease dataset, which includes various clinical parameters and diagnostic
    information from patients undergoing cardiac evaluation.
    
    The machine learning model has been trained and evaluated to prioritize recall (sensitivity), which is crucial
    in medical diagnostic applications to minimize false negatives (missed diagnoses).
    """)
    
    # Add debugging information in an expandable section
    with st.sidebar.expander("Technical Information", expanded=False):
        st.write(f"Model Type: {type(model).__name__}")
        st.write(f"Number of Features: {len(feature_names)}")
        st.write("Note: The model was trained with inverted target labels (0=disease, 1=no disease)")
    
    # Add footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: gray; font-size: 12px;">
        Heart Disease Risk Predictor - Created for Educational Purposes Only
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    run_web_app()