# Supervised Machine Learning: Audio Classification & Traffic Prediction

An individual Machine Learning project exploring supervised learning techniques across audio classification and traffic prediction. The project implements Support Vector Machines, Decision Trees, and ensemble learning methods, focusing on generalisation, feature engineering, model selection, and time-aware validation.

## Project Overview

The project consists of two major experiments involving different types of supervised learning problems.

## 1. Speaker-Robust Spoken Digit Classification using SVM

Developed a machine learning pipeline to classify spoken digits (0–9) from audio recordings, with an emphasis on generalisation to previously unseen speakers.

### Methodology

- Performed exploratory data analysis on 2,000 training recordings and 500 validation recordings.
- Investigated speaker distribution, class balance, and differences in numerical feature scales.
- Compared Stratified K-Fold and Leave-One-Speaker-Out cross-validation.
- Implemented RBF-kernel Support Vector Machines.
- Applied StandardScaler and investigated the impact of feature scaling.
- Optimised SVM hyperparameters using a grid search over C and gamma.
- Implemented speaker-wise feature normalization to reduce speaker and recording-related distribution shifts.
- Evaluated predictions using confusion matrices and per-digit recall.

### Key Results

| Evaluation | Result |
|---|---:|
| Leave-One-Speaker-Out accuracy after normalization | 63.55% |
| Original feature LOGO accuracy | 52.85% |
| Held-out speaker validation accuracy | 89.2% |
| Validation recordings | 500 |

**Final SVM configuration:**
- Kernel: RBF
- C: 0.5
- Gamma: 0.01
- StandardScaler: Enabled
- Feature engineering: Speaker-wise z-normalization

Speaker-wise normalization improved cross-validation performance by reducing variations in the feature distributions across different speakers.

## 2. Traffic Volume Prediction and Classification

Developed regression and classification models using historical traffic measurements to predict future traffic volume and traffic levels.

The dataset contains 34,170 training observations and 6,969 later-period validation observations, with 14 numerical input features.

### Methodology

- Conducted exploratory data analysis to identify missing values, outliers, near-constant features, and distribution shifts.
- Established Linear Regression as a baseline model.
- Implemented Decision Tree regression and investigated bias-variance behaviour using different tree depths.
- Compared Bagging, Random Forest, Extra Trees, and Gradient Boosting.
- Used chronological validation to evaluate generalisation to future observations.
- Compared impurity-based, permutation-based, and drop-column feature importance.
- Implemented feature engineering, missing-value imputation, outlier clipping, and missingness indicators.
- Compared Decision Tree and SVM classifiers for traffic-level prediction.

### Data Cleaning and Feature Engineering

- Removed noisy, near-constant, identifier-like, and temporally shifted features.
- Applied training-derived median imputation.
- Clipped extreme f12 values using training-derived percentile thresholds.
- Added missingness indicators for f6 and f12.
- Preserved row alignment between regression and classification datasets.

### Model Evaluation

| Task | Final Model | Validation Result |
|---|---|---:|
| Traffic volume regression | Extra Trees | R² = 0.9353 |
| Traffic-level classification | Decision Tree | Macro-F1 = 0.8738 |

**Final regression model:**
- Estimator: Extra Trees Regressor
- Number of trees: 20
- Minimum samples per leaf: 3
- Maximum features: 0.8

**Final classification model:**
- Estimator: Decision Tree Classifier
- Maximum depth: 8
- Minimum samples per leaf: 10

### Ensemble Model Comparison

Compared ensemble algorithms on a separate chronological holdout:

| Model | Later-period R² |
|---|---:|
| Random Forest | 0.9468 |
| Extra Trees | 0.9449 |
| Bagging | 0.9444 |
| Decision Tree | 0.9301 |
| Gradient Boosting | 0.7910 |

The results demonstrated how ensemble methods can reduce variance and improve generalisation compared with individual decision trees.

## Algorithms and Techniques

| Category | Methods |
|---|---|
| Classification | SVM, Decision Tree |
| Regression | Linear Regression, Decision Tree |
| Ensemble Learning | Bagging, Random Forest, Extra Trees, Gradient Boosting |
| SVM Optimisation | RBF Kernel, C, Gamma |
| Feature Engineering | Speaker-wise normalization, missingness indicators, outlier clipping |
| Validation | Stratified K-Fold, Leave-One-Speaker-Out, TimeSeriesSplit |
| Evaluation | Accuracy, R², Macro-F1 |
| Interpretability | Impurity, Permutation and Drop-Column Importance |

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

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/supervised-learning-audio-svm-traffic-ensembles.git
cd supervised-learning-audio-svm-traffic-ensembles
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare the datasets

Obtain the authorised assignment datasets and place them inside `A3/data/`, preserving the original directory structure, including the audio subdirectory.

The datasets are not included in this repository.

### 4. Run the notebooks

```bash
cd A3
jupyter notebook
```

Open either notebook and execute its cells sequentially.

## Key Learning Outcomes

- Understanding speaker-independent classification and model generalisation.
- Selecting validation strategies that reflect real-world evaluation.
- Applying SVMs to audio classification problems.
- Comparing tree-based and ensemble learning algorithms.
- Handling missing values, outliers, and distribution shifts.
- Building regression and classification pipelines.
- Analysing model performance using feature importance techniques.

## Project Information

**Project Type:** Individual Machine Learning Project  
**Domain:** Supervised Machine Learning, Audio Classification, Predictive Modelling
