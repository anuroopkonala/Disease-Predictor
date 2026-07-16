# 🩺 End-to-End Medical Disease Prediction Pipeline

An end-to-end machine learning pipeline built to predict three major medical conditions: **Diabetes**, **Heart Disease**, and **Parkinson's Disease**. Using public datasets, the pipeline performs robust data cleaning, custom clinical feature engineering, hyperparameter tuning, probability calibration for clinical utility, model explainability (SHAP), and serialization for deployment.

---

## 🚀 Key Pipeline Features

1. **Robust Preprocessing & Cleaning**:
   - **Diabetes (PIMA)**: Identifies and replaces invalid biological zeros (e.g., zero blood pressure or insulin) with `NaN`, followed by class-specific median imputation and IQR-based winsorization (outlier clipping).
   - **Heart Disease (Cleveland)**: Handles missing data and ensures clinical-grade data consistency.
   - **Parkinson's**: Leverages Z-score profiling to flag anomalies and clips extreme feature values using percentile thresholds (1st and 99th percentiles).
2. **Clinical Feature Engineering**:
   - **Diabetes**: Computes glucose-to-BMI ratios, age-pregnancy interactions, insulin-to-glucose ratios, and categorical risk bins for Glucose and BMI.
   - **Heart Disease**: Computes age-cholesterol ratio, heart rate reserve percentage, and ST depression times age.
   - **Parkinson's**: Calculates jitter/shimmer averages and voice disorder scores based on acoustic metrics.
3. **Class Imbalance Management**:
   - Implements **SMOTE** (Synthetic Minority Over-sampling Technique) on training splits to balance target class representations without leaks into validation/test splits.
4. **Comprehensive Model Comparison**:
   - Evaluates **Logistic Regression**, **Support Vector Machines (SVM)**, **Random Forest**, and **Gaussian Naive Bayes**.
   - Optimizes performance via `GridSearchCV` and `RandomizedSearchCV` with Stratified 5-Fold Cross Validation.
5. **Clinical Probability Calibration**:
   - Utilizes `CalibratedClassifierCV` (isotonic regression) to align model prediction probabilities with actual risk rates, vital for trust in clinical settings.
6. **Model Interpretability (Explainability)**:
   - Uses **SHAP (SHapley Additive exPlanations)** values (`TreeExplainer`) and Gini feature importances to provide transparency for individual patient assessments.
7. **Clinical Decision Support System (CDSS)**:
   - Stratifies risks into high confidence ($P \geq 0.75$), uncertain ($0.50 \leq P < 0.75$), and low confidence ($P < 0.50$) bands to support physicians.
8. **Serialized Inference & Deployment**:
   - Serializes trained pipelines (scalers, feature configurations, and calibrated models) using `joblib` for clean production deployment.

---

## 📊 Model Performance & Test Results

The pipeline automatically selects the best classifier for each disease based on cross-validation and validation set AUC. The **Random Forest Classifier** emerged as the champion model for all three datasets.

Below are the final evaluation metrics on held-out **Test Sets**:

| Disease | Champion Model | Test AUC | Test F1-Score | Test Accuracy |
| :--- | :--- | :---: | :---: | :---: |
| **Diabetes** | Calibrated Random Forest | **0.9369** | **0.8108** | **86.36%** |
| **Heart Disease** | Calibrated Random Forest | **0.9581** | **0.8000** | **83.33%** |
| **Parkinson's** | Calibrated Random Forest | **0.9397** | **0.9492** | **92.31%** |

### Clinical Confidence Performance (PPV / Positive Predictive Value)
- **Diabetes**: High confidence predictions achieved a **0.85 PPV**, while low confidence predictions had only a **0.09 PPV**.
- **Heart Disease**: High confidence predictions achieved a **0.90 PPV**, while low confidence predictions had a **0.21 PPV**.
- **Parkinson's**: High confidence predictions achieved a **0.96 PPV**, while low confidence predictions had a **0.11 PPV**.

---

## 📁 Repository Structure

```text
├── medical_disease_prediction.ipynb   # End-to-end ML Pipeline Jupyter Notebook
├── README.md                          # Documentation
└── saved_models/                      # Serialized models, scalers, and metadata (auto-generated)
    ├── best_model_diabetes.joblib
    ├── best_model_heart_disease.joblib
    └── best_model_parkinsons.joblib
```

---

## 🛠️ Setup & Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/anuroopkonala/Disease-Predictor.git
   cd Disease-Predictor
   ```

2. **Install required dependencies**:
   Ensure you have Python 3.8+ installed. You can install all dependencies via pip:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn shap joblib scipy
   ```

---

## 💻 How to Run Inference

The serialized model artifacts can be easily loaded to make predictions for new patients using the helper function defined in the notebook:

```python
import joblib
import numpy as np

def predict_disease(disease_slug, patient_data: dict, threshold=0.5):
    """
    Load saved model and make a prediction for a new patient.
    
    Parameters:
    - disease_slug (str): 'diabetes', 'heart_disease', or 'parkinsons'
    - patient_data (dict): Dict of feature names mapping to values
    - threshold (float): Probability threshold for positive classification
    """
    artifact = joblib.load(f"saved_models/best_model_{disease_slug}.joblib")
    
    model = artifact['model']
    scaler = artifact['scaler']
    feats = artifact['feature_names']
    
    # Align incoming patient features with model's expected features
    x = np.array([[patient_data.get(f, 0.0) for f in feats]])
    x_scaled = scaler.transform(x)
    
    prob = model.predict_proba(x_scaled)[0, 1]
    prediction = int(prob >= threshold)
    
    confidence = 'LOW'
    if prob >= 0.75:
        confidence = 'HIGH'
    elif prob >= 0.50:
        confidence = 'MEDIUM'
        
    return {
        'disease': artifact['disease'],
        'model_used': artifact['model_name'],
        'probability': round(prob, 4),
        'prediction': 'POSITIVE' if prediction else 'NEGATIVE',
        'confidence': confidence
    }

# Example usage for Diabetes:
sample_patient = {
    'Pregnancies': 3,
    'Glucose': 148,
    'BloodPressure': 72,
    'SkinThickness': 35,
    'Insulin': 0,
    'BMI': 33.6,
    'DiabetesPedigreeFunction': 0.627,
    'Age': 50
}

result = predict_disease('diabetes', sample_patient)
print(result)
```