# 🌍 EARTHQUAKE PREDICTION SYSTEM

## Project Overview

The **EARTHQUAKE PREDICTION SYSTEM** is a machine-learning-based academic project designed to analyse historical earthquake records and estimate the probability of earthquake activity in geographical grid regions.

The system uses historical earthquake data, data preprocessing, exploratory data analysis, feature engineering, and machine-learning models to study earthquake patterns and estimate next-month regional activity.

## Project Objectives

- Analyse historical earthquake records.
- Study earthquake magnitude and depth patterns.
- Identify earthquake-active geographical regions.
- Perform temporal and regional analysis.
- Develop and evaluate machine-learning models.
- Estimate next-month earthquake activity in geographical regions.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Plotly
- Scikit-learn
- XGBoost
- TensorFlow / Keras
- Streamlit
- Joblib

## Dataset

**Dataset:** USGS Earthquake Database

The dataset contains historical earthquake information, including:

- Date and time
- Latitude and longitude
- Magnitude
- Depth
- Magnitude type
- Other earthquake-related measurements

## Machine Learning Methodology

1. Data collection
2. Data preprocessing and cleaning
3. Exploratory Data Analysis (EDA)
4. Geographical and temporal analysis
5. Feature engineering
6. Monthly regional dataset creation
7. Machine-learning model development
8. Model evaluation
9. Dashboard development

## Models Developed

- Random Forest
- XGBoost
- Poisson Regression
- LSTM Neural Network
- XGBoost Classification

## Final Classification Model Results

The selected XGBoost classification model produced the following results on the chronological test dataset:

| Metric | Result |
|---|---:|
| Accuracy | 92.44% |
| Precision | 18.53% |
| Recall | 36.96% |
| F1-Score | 24.68% |
| ROC-AUC | 83.96% |
| Average Precision | 17.94% |

**Note:** The dataset is highly imbalanced, so accuracy alone does not represent model performance. The majority-class baseline accuracy is 96.65%. Precision, recall, F1-score, ROC-AUC, and Average Precision are also considered when evaluating the model.

## Dashboard Features

The Streamlit dashboard contains seven sections:

1. Overview
2. Global Earthquake Map
3. Earthquake Analytics
4. Regional Analysis
5. Model Performance
6. Prediction Centre
7. About Project

## Project Structure

```text
EARTHQUAKE PREDICTION SYSTEM/
│
├── dashboard/
│   └── app.py
│
├── dataset/
│   ├── database.csv
│   └── processed/
│
├── models/
│   ├── final_xgboost_model.pkl
│   ├── random_forest_model.pkl
│   ├── xgboost_model.pkl
│   └── other trained models
│
├── notebooks/
├── reports/
├── src/
├── visualizations/
│
├── requirements.txt
└── README.md
```

## Installation and Execution

### 1. Clone or download the project

Open the project folder in VS Code.

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment (Windows CMD)

```cmd
venv\Scripts\activate.bat
```

### 4. Install required libraries

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard will open in your web browser.

## Project Scope and Limitations

- The system estimates the probability of earthquake activity in geographical grid regions.
- It focuses on next-month regional activity estimation using historical data.
- It does not predict the exact time, location, or magnitude of an individual future earthquake.
- The results are experimental academic estimates and must not be used as an earthquake early-warning system.
- Model performance is affected by class imbalance and limitations in the available historical dataset.

## Project Information

**Project Title:** EARTHQUAKE PREDICTION SYSTEM

**Domain:** Data Science and Machine Learning

**Degree:** Master of Computer Applications (MCA)

**Academic Project:** LPU

---

© 2026 EARTHQUAKE PREDICTION SYSTEM