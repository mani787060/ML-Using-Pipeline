# Titanic Survival Prediction Using Scikit-Learn Pipelines

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Machine Learning](https://img.shields.io/badge/Domain-Machine%20Learning-blue)
![Scikit-Learn](https://img.shields.io/badge/Library-Scikit--Learn-orange)
![Workflow](https://img.shields.io/badge/Workflow-ML%20Pipelines-green)
![Dataset](https://img.shields.io/badge/Dataset-Titanic-lightgrey)

## Project Overview

This project demonstrates how to build a structured Machine Learning workflow using **Scikit-Learn Pipelines** to predict passenger survival on the Titanic dataset.

In traditional Machine Learning workflows, data preprocessing and model training are often performed through separate steps. This can lead to repetitive code, inconsistent transformations, and potential data leakage.

To address these problems, this project explores the use of `Pipeline` and `ColumnTransformer` to combine preprocessing and model training into a single, organized workflow.

The objective is to create a reusable pipeline that handles missing values, categorical encoding, numerical feature transformations, and classification in a consistent manner.

## Project Objectives

- Understand the importance of Machine Learning pipelines.
- Handle missing values in numerical and categorical features.
- Apply different preprocessing techniques to different feature types.
- Use `ColumnTransformer` for column-specific transformations.
- Combine preprocessing and model training using `Pipeline`.
- Understand how pipelines help prevent data leakage.
- Build a more maintainable and reproducible Machine Learning workflow.

## Dataset: Titanic Survival Prediction

The project uses the Titanic dataset from the Kaggle competition.

The dataset contains passenger information such as:

| Feature | Description |
|---|---|
| `PassengerId` | Unique passenger identifier |
| `Pclass` | Passenger ticket class |
| `Sex` | Passenger gender |
| `Age` | Passenger age |
| `SibSp` | Number of siblings or spouses aboard |
| `Parch` | Number of parents or children aboard |
| `Fare` | Passenger ticket fare |
| `Embarked` | Port of embarkation |
| `Survived` | Target variable (0 = No, 1 = Yes) |

The goal is to predict whether a passenger survived the Titanic disaster based on the available passenger information.

Dataset source: [Kaggle Titanic Competition](https://www.kaggle.com/c/titanic)

## Technical Workflow

### 1. Data Preprocessing

Machine Learning algorithms generally require numerical input, and real-world datasets often contain missing values.

This project explores automated preprocessing using Scikit-Learn.

**Numerical Features**

Examples:
- Age
- Fare

Possible preprocessing operations:
- Missing-value handling using `SimpleImputer`.
- Median imputation for numerical columns.
- Feature scaling using `StandardScaler` when appropriate.

**Categorical Features**

Examples:
- Sex
- Embarked

Possible preprocessing operations:
- Missing-value handling.
- Most-frequent-value imputation.
- One-Hot Encoding using `OneHotEncoder`.

### 2. ColumnTransformer

Different feature types require different preprocessing operations.

Scikit-Learn's `ColumnTransformer` makes it possible to apply multiple transformations to selected columns within one preprocessing object.

Example:

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)
```

This is an illustrative example of a mixed-feature preprocessing architecture. The exact column lists and transformations should match the implementation in the notebook.

### 3. Building the Machine Learning Pipeline

A Scikit-Learn `Pipeline` combines multiple processing steps into a single estimator.

For example:

```python
from sklearn.pipeline import Pipeline

model_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", classifier)
])
```

The workflow becomes:

1. Raw input data enters the pipeline.
2. Missing values are handled.
3. Numerical and categorical features are transformed.
4. The transformed data is passed to the classifier.
5. The classifier generates predictions.

The same fitted pipeline can be used for both training and inference.

### 4. Preventing Data Leakage

One of the major advantages of using pipelines is reducing the risk of data leakage during preprocessing.

When the pipeline is fitted using training data:

- Imputation statistics are learned from training data.
- Encoding categories are learned during fitting.
- Scaling parameters are calculated from training data.

When the fitted pipeline processes validation or test data, it applies the learned transformations without independently fitting them on those datasets.

This helps maintain a proper separation between training and evaluation.

**Important:** Pipelines do not automatically prevent every form of data leakage. The train-test split and feature engineering must also be designed correctly.

### 5. Model Training and Prediction

After preprocessing, the classifier learns patterns from the training dataset.

The complete pipeline can be trained using:

```python
model_pipeline.fit(X_train, y_train)
```

Predictions can then be generated using:

```python
predictions = model_pipeline.predict(X_test)
```

This approach avoids manually repeating preprocessing operations before every prediction.

## Understanding the Pipeline Architecture

```text
             Raw Titanic Dataset
                      |
                      v
                 Train Split
                      |
                      v
              ColumnTransformer
                      |
           +----------+----------+
           |                     |
           v                     v
    Numerical Features    Categorical Features
           |                     |
           v                     v
      Imputation             Imputation
           |                     |
           v                     v
     Feature Scaling        One-Hot Encoding
           |                     |
           +----------+----------+
                      |
                      v
             Processed Features
                      |
                      v
                Classifier
                      |
                      v
              Survival Prediction
```

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Scikit-Learn | Preprocessing and ML pipelines |
| Jupyter Notebook | Interactive experimentation |

## Repository Structure

```text
ML-Using-Pipeline/
│
├── ML-Using-Pipeline.ipynb
│
└── README.md
```

*Note: Update the notebook filename above if its exact spelling or capitalization differs in your repository.*

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/mani787060/ML-Using-Pipeline.git
```

### 2. Navigate to the Project

```bash
cd ML-Using-Pipeline
```

### 3. Install Dependencies

```bash
pip install numpy pandas scikit-learn jupyter
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the Titanic pipeline notebook and execute the cells sequentially.

## Key Learning Outcomes

Through this project, you can develop a practical understanding of:

- Why Machine Learning pipelines are useful.
- How `Pipeline` combines preprocessing and model training.
- How `ColumnTransformer` handles different feature types.
- How `SimpleImputer` handles missing values.
- How `OneHotEncoder` transforms categorical variables.
- How `StandardScaler` transforms numerical features.
- How fitted preprocessing steps are reused during inference.
- Why proper preprocessing is important for preventing data leakage.

## Why This Project Matters

A Machine Learning model is not just about selecting an algorithm and fitting it to a dataset.

Data preprocessing is an essential part of the complete workflow. Using Scikit-Learn pipelines makes this process more consistent, reusable, and easier to maintain.

The concepts explored in this project are useful for building more organized Machine Learning applications and preparing models for future deployment.

## Future Improvements

Potential extensions to this project include:

- Comparing multiple classification algorithms.
- Applying cross-validation to evaluate the complete pipeline.
- Using `GridSearchCV` for hyperparameter tuning.
- Comparing model performance with and without preprocessing pipelines.
- Saving and loading the fitted pipeline using Joblib.
- Deploying the trained pipeline through a Streamlit application.

## Author

**Mani Ratan**

- GitHub: [@mani787060](https://github.com/mani787060)
- LinkedIn: [Mani Ratan](https://linkedin.com/in/mani-ratan-159963289)
- Kaggle: [mani787060](https://www.kaggle.com/mani787060)

---

**Learning Focus:** Building clean, reusable, and reliable Machine Learning workflows using Scikit-Learn Pipelines.
