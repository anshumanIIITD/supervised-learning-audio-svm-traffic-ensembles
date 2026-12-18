# Supervised Learning: Audio Classification & Traffic Prediction

An individual Machine Learning project exploring supervised learning techniques across audio classification and traffic prediction tasks. The project investigates Support Vector Machines, Decision Trees, Bagging, Random Forests, and Gradient Boosting, with a focus on generalisation, validation strategies, and feature engineering.

## Project Overview

The project consists of two major experiments.

### 1. Speaker-Independent Spoken Digit Classification

Build a machine learning model to classify spoken digits (0–9) from audio recordings while generalising to previously unseen speakers.

**Methodology:**
- Explored audio-derived numerical features and speaker-level characteristics.
- Compared Stratified K-Fold and Leave-One-Speaker-Out validation.
- Implemented RBF-kernel Support Vector Machines.
- Investigated the impact of feature standardisation.
- Optimised SVM hyperparameters, including C and gamma.
- Performed confusion matrix analysis and misclassification analysis.
- Explored speaker-robust feature engineering to improve generalisation.

### 2. Traffic Volume Prediction and Classification

Develop predictive models for traffic volume regression and traffic-level classification using historical traffic measurements.

**Methodology:**
- Conducted exploratory data analysis and identified data-quality issues.
- Established Linear Regression as a baseline.
- Implemented Decision Tree models and analysed bias-variance trade-offs.
- Compared Bagging, Random Forest, and Gradient Boosting.
- Applied time-aware validation to simulate future-period predictions.
- Investigated impurity-based, permutation, and drop-column feature importance.
- Explored data cleaning, missing-value handling, and feature engineering.
- Compared Decision Tree and SVM classification performance.

## Algorithms and Techniques

| Category | Methods |
|---|---|
| Classification | SVM, Decision Tree |
| Regression | Linear Regression, Decision Tree |
| Ensemble Learning | Bagging, Random Forest, Gradient Boosting |
| Feature Scaling | StandardScaler, RobustScaler |
| Validation | Stratified K-Fold, Leave-One-Speaker-Out, TimeSeriesSplit |
| Model Evaluation | Accuracy, Macro-F1, R² |
| Feature Analysis | Permutation, Impurity and Drop-Column Importance |
| Audio Processing | Spectrograms, FFT and audio-derived features |

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- SciPy
- Matplotlib
- Jupyter Notebook

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── A3/
│   ├── q1_speaker_digit_svm.ipynb
│   └── q2_traffic_prediction.ipynb
└── figures/
```

## Setup and Execution

1. Clone this repository.
2. Install dependencies using `pip install -r requirements.txt`.
3. Obtain the authorised assignment datasets.
4. Place the datasets inside `A3/data/`, preserving the original folder structure.
5. Open the notebooks from the `A3/` directory.
6. Execute the notebook cells sequentially.

## Key Learning Outcomes

- Understanding generalisation to unseen speakers.
- Designing validation strategies that reflect real-world evaluation.
- Applying SVMs to audio classification.
- Understanding decision tree and ensemble-based learning.
- Handling missing and invalid data.
- Comparing regression and classification approaches.
- Evaluating feature importance and model performance.

## Project Information

**Project Type:** Individual Machine Learning Project  
**Domain:** Supervised Machine Learning, Audio Classification, Predictive Modelling
