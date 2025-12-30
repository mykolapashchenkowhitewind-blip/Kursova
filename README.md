# Heart Disease Prediction: Comparative Analysis of Machine Learning Methods

This project implements a comprehensive analysis of machine learning methods for cardiovascular disease diagnosis using the UCI Heart Disease dataset. The project follows a structured approach with separate scripts for each stage of the analysis process.

## Project Overview

The primary goal of this project is to develop and compare multiple machine learning models for predicting heart disease risk based on clinical parameters. Special emphasis is placed on recall (sensitivity) as a key metric, due to the critical importance of minimizing false negatives (missed diagnoses) in medical applications.

## Project Structure

The project is organized into the following components:

```
Kursova3/
├── .kaggle/                 # Kaggle API credentials
├── data/                    # Directory for dataset storage
│   ├── processed/           # Preprocessed data
│   └── eda_results/         # Exploratory data analysis results
├── models/                  # Trained models and analysis results
│   └── analysis/            # Detailed model analysis outputs
├── simple_download.py       # Script to download dataset from Kaggle
├── 2_eda.py                 # Exploratory Data Analysis script
├── 3_preprocessing.py       # Data preprocessing script
├── 4_model_training.py      # Model training and evaluation script
├── 5_model_analysis.py      # Detailed model comparison and visualization
├── 6_web_app.py             # Streamlit web application
└── requirements.txt         # Dependencies
```

## Usage Instructions

### Setup

1. Clone the repository
2. Set up a virtual environment:

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

3. Ensure Kaggle API credentials are properly set up in the `.kaggle` directory:
   - Create a `.kaggle` folder in the project root if it doesn't exist
   - Place your `kaggle.json` credentials file in this folder

### Running the Pipeline

Execute each script in sequence to replicate the analysis:

1. **Download the dataset**:
```bash
python simple_download.py
```
This script will use your credentials from the project's `.kaggle` directory to download the heart disease dataset.

2. **Perform Exploratory Data Analysis**:
```bash
python 2_eda.py
```

3. **Preprocess the data**:
```bash
python 3_preprocessing.py
```

4. **Train and evaluate models**:
```bash
python 4_model_training.py
```

5. **Analyze model performance**:
```bash
python 5_model_analysis.py
```

6. **Run the web application**:
```bash
streamlit run 6_web_app.py
```

## Kaggle Authentication

The project uses a simplified approach to Kaggle authentication:

1. Your Kaggle credentials should be in a JSON file with this format:
```json
{
  "username": "your_kaggle_username",
  "key": "your_kaggle_api_key"
}
```

2. This file should be placed in the `.kaggle` folder in the project directory
3. The `simple_download.py` script will:
   - Find this credentials file
   - Set appropriate environment variables
   - Download the heart disease dataset

## Dataset

The UCI Heart Disease dataset includes clinical parameters such as:

- Age
- Sex
- Chest pain type
- Resting blood pressure
- Serum cholesterol
- Fasting blood sugar
- Resting ECG results
- Maximum heart rate
- Exercise-induced angina
- ST depression induced by exercise
- Slope of the peak exercise ST segment
- Number of major vessels colored by fluoroscopy
- Thalassemia

The target variable indicates the presence (1) or absence (0) of heart disease.

## Models Implemented

The following machine learning models are trained and compared:

1. Logistic Regression
2. Random Forest
3. Support Vector Machine (SVM)
4. K-Nearest Neighbors (KNN)

## Evaluation Metrics

Models are evaluated using several metrics with a focus on:

- **Accuracy**: Overall prediction accuracy
- **Precision**: Proportion of true positive predictions among all positive predictions
- **Recall (Sensitivity)**: Proportion of true positives correctly identified (critical for medical diagnosis)
- **F1-Score**: Harmonic mean of precision and recall
- **AUC-ROC**: Area under the Receiver Operating Characteristic curve

## Web Application

The Streamlit web application provides a user-friendly interface for:

- Inputting clinical parameters
- Receiving a heart disease risk prediction (HIGH/LOW)
- Viewing the probability of the prediction
- Getting recommendations based on the prediction result

## Dependencies

- numpy
- pandas
- scikit-learn
- matplotlib
- seaborn
- kaggle
- streamlit
- joblib

## Notes

- This project is for educational purposes and should not be used for actual medical diagnosis.
- The web application includes disclaimers to consult healthcare professionals for proper diagnosis.
- The analysis emphasizes the importance of recall (sensitivity) in medical diagnostic applications to minimize missed diagnoses.