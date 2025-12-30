# Heart Disease Prediction Model Analysis

## Dataset Information

- Target column: num
- Classification type: Multiclass
- Number of classes: 5
- Class distribution: {0: np.int64(411), 1: np.int64(265), 2: np.int64(109), 3: np.int64(107), 4: np.int64(28)}

## Model Performance

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|-------|----------|-----------|--------|----------|--------|
| Random Forest | 0.6576 | 0.6037 | 0.6576 | 0.6273 | 0.8921 |
| Logistic Regression | 0.5978 | 0.5662 | 0.5978 | 0.5763 | 0.8684 |
| K-Nearest Neighbors | 0.5978 | 0.5633 | 0.5978 | 0.5790 | 0.8616 |
| Support Vector Machine | 0.5707 | 0.5307 | 0.5707 | 0.5492 | 0.8621 |

## Important Findings

Based on analysis, we've found that the model was trained with the following target encoding:

- The target is multiclass with values: [0, 1, 2, 3, 4]
- Each value represents a different severity or type of heart condition

## Recommendation

The recommended model is **Random Forest** based on highest Recall score, which is critical for medical diagnostic applications to minimize missed diagnoses.
