# Road Accident Severity Prediction

## Project Overview
This project aims to predict the severity level of road accidents using machine learning classification models.

The objective is to support road safety decision-making by identifying high-risk accidents (serious and fatal) based on contextual, environmental, and human-related factors.

---

## Dataset
The dataset used in this project is a public dataset from Kaggle:

Title : **Road Accident Severity Dataset**

Link : https://www.google.com/url?q=https%3A%2F%2Fwww.kaggle.com%2Fdatasets%2Fkanuriviveknag%2Froad-accidents-severity-dataset

It contains detailed information about road accidents recorded in Addis Ababa (Ethiopia) between 2017 and 2020.

### Target Classes:
- Slight Injury
- Serious Injury
- Fatal Injury

### Features:
- **Time & Context**: Time, Day of week, Light conditions, Weather conditions  
- **Driver & Vehicle**: Type of vehicle, Owner, Service year, Vehicle defects  
- **Road & Environment**: Area, Road alignment, Surface type, Junction type  
- **Accident Details**: Collision type, Vehicle movement, Cause of accident, Number of vehicles/casualties  
- **Casualty Information**: Age, gender, class, severity, pedestrian movement  

---

## Technologies Used
- Python
- Pandas & NumPy → data processing
- Matplotlib & Seaborn → visualization
- Scikit-learn → modeling and evaluation

---

## Methodology

### 1. Problem Type
- Multiclass classification
- Imbalanced dataset (critical challenge)

### 2. Modeling Approach
Two types of models were trained:

#### Linear Model:
- Softmax Regression (Logistic Regression - Multinomial)
- Optimizer: L-BFGS
- Regularization: L2

#### Non-Linear Model:
- Multi-Layer Perceptron (MLP)
- Optimizer: Adam
- Training: Backpropagation
- Regularization: L2

### 3. Validation Strategy
- Nested Cross-Validation:
  - Outer loop: 5 stratified folds
  - Inner loop: 3 folds for hyperparameter tuning
- Optimization metric: **F1-score (macro)**

---

## Evaluation Metrics
Given the class imbalance, multiple metrics were used:

- Accuracy
- Precision (macro & weighted)
- Recall (macro & weighted)
- F1-score (macro & weighted)
- ROC-AUC (macro & weighted)
- Average Precision (AP)

Special attention was given to **serious and fatal accidents**, which are critical classes.

---

## Results

| Metric                    | Value  |
|---------------------------|--------|
| Accuracy                  | 0.6749 |
| Precision (macro)         | 0.4410 |
| Recall (macro)            | 0.5995 |
| F1-score (macro)          | 0.4625 |
| F1-score (weighted)       | 0.7189 |
| ROC-AUC (macro)           | 0.7519 |
| Average Precision (macro) | 0.4651 |

---

## Key Findings
- Accuracy is relatively high but **misleading due to class imbalance**
- The model performs well on the majority class (slight injuries)
- **Poor detection of serious and fatal accidents**, which is critical for real-world applications
- Macro metrics reveal the true limitations of the model

---

## Challenges
- Strong class imbalance
- Difficulty detecting rare but important classes (fatal accidents)
- Trade-off between global performance and minority class detection

---

## Conclusion
Despite using stratified cross-validation and advanced models, class imbalance remains a major limitation affecting model performance on critical classes.

The current model provides a baseline but is not yet reliable for high-stakes decision-making in road safety.

---

## Future Improvements
- Apply resampling techniques (SMOTE, undersampling)
- Use class weighting strategies
- Try advanced models (XGBoost, LightGBM)
- Perform feature engineering
- Improve detection of minority classes (serious & fatal)

---

## Note
The notebook is written in French, but the methodology and code are clearly structured.

