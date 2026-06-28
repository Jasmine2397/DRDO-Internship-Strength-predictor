
# DRDO Internship – Material Strength Prediction Using Machine Learning

## Overview

This project predicts the **flexural strength (MPa)** of composite materials using Machine Learning. The workflow includes data preprocessing, physics-based feature engineering, grouped model validation, model explainability, and an interactive Streamlit application for material strength prediction.



## Dataset

- **Raw Samples:** 14,544
- **Cleaned Samples:** 14,400
- **Target Variable:** Flexural Strength (MPa)

### Input Features

- Temperature (°C)
- Time (minutes)
- Width B (mm)
- Depth D (mm)
- Span Length (mm)
- Composite Density (g/cc)
- Ramp Rate (mm/min)
- Bend Type

## Feature Engineering

The project includes physically meaningful engineered features based on specimen geometry and processing parameters, including:

- Section Modulus
- Moment of Inertia
- Slenderness Ratio
- Geometry-based interactions
- Density interactions
- Temperature-Time interactions

## Machine Learning Models

- Linear Regression
- Random Forest
- Gradient Boosting
- Extra Trees
- XGBoost
- CatBoost

## Validation & Analysis

- GroupKFold Cross Validation
- GroupShuffleSplit Holdout Evaluation
- SHAP Explainability
- Feature Importance Analysis
- Residual Analysis
- Operating Regime Performance Evaluation

## Results

**Best Model:** CatBoost Regressor

- Cross Validation R²: **99.86%**
- Holdout R²: **99.86%**
- RMSE: **0.7703**
- MAE: **0.5576**

## Installation

````markdown
```bash
pip install -r requirements.txt
````

## Train the Model

```bash
python main.py
```

## Run the Streamlit Application

```bash
streamlit run app.py
```

> **Note:** Run `main.py` once before launching the Streamlit application so that the trained models and required files are generated in the `models/` directory.

## Project Structure

```
├── data/
├── models/
├── outputs/
├── src/
├── app.py
├── main.py
├── README.md
└── requirements.txt
```


