# House Price Prediction — End-to-End Machine Learning Project

## Project Overview

This project predicts house prices using machine learning regression models. It uses housing data to train, evaluate, and deploy a prediction model through a Streamlit web application.

**Assignment:** NED AI Bootcamp — Week 3, Track B  
**Project:** House Price Prediction

## Problem Statement

The objective is to predict house prices based on property features such as area, number of bedrooms, bathrooms, stories, parking, and furnishing status.

This is a **supervised regression problem** because the target variable, `price`, is continuous.

## Dataset

- Dataset: Housing Price Prediction Dataset
- Source: [Kaggle — Housing Prices Dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset)
- File: `Housing.csv`
- Total records: 545
- Total columns: 13
- Target variable: `price`

### Features Used

**Numerical features:**
- area
- bedrooms
- bathrooms
- stories
- parking

**Categorical features:**
- mainroad
- guestroom
- basement
- hotwaterheating
- airconditioning
- prefarea
- furnishingstatus

The target column `price` was excluded from the input features to prevent target leakage.

## Project Structure

```text
Assignment_03_house_price_predictor/
│
├── app.py
├── predict.py
├── prepare_data.py
├── pipeline.py
├── train.py
├── analyze_errors.py
├── evaluate.py
├── test_prediction.py
├── requirements.txt
├── README.md
├── MODEL_CARD.md
│
├── data/
│   └── Housing.csv
│
├── artifacts/
│   └── house_price_model.joblib
│
└── .gitignore
```

## Machine Learning Workflow

1. Load and explore the housing dataset.
2. Identify the target variable and safe input features.
3. Split the dataset into training, validation, and test sets using `random_state=42`.
4. Build preprocessing pipelines using:
   - SimpleImputer
   - StandardScaler
   - OneHotEncoder
   - ColumnTransformer
   - Pipeline
5. Compare a Dummy baseline with Linear Regression, Decision Tree, and Random Forest.
6. Evaluate models using MAE, RMSE, and R².
7. Analyze the largest prediction errors.
8. Save the selected model using Joblib.
9. Validate user inputs before making predictions.
10. Deploy the model using Streamlit.

## Model Performance

### Validation Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Dummy Baseline | 1,345,292.84 | 1,716,014.28 | -0.0002 |
| Linear Regression | 738,802.56 | 995,785.34 | 0.6632 |
| Decision Tree | 843,440.89 | 1,092,443.86 | 0.5946 |
| Random Forest | 727,441.56 | 1,002,923.46 | 0.6583 |

Random Forest was selected because it achieved the lowest validation MAE.

### Final Test Results

| Metric | Result |
|---|---:|
| MAE | 1,043,680.19 |
| RMSE | 1,415,628.78 |
| R² | 0.6035 |

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Assignment_03_house_price_predictor
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Add the dataset

Place `Housing.csv` inside the `data/` directory.

### 5. Generate the saved model

The saved model is excluded from GitHub through `.gitignore`.

Run the training script to generate it:

```bash
python train.py
```

Make sure the script creates:

```text
artifacts/house_price_model.joblib
```

### 6. Run the Streamlit application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in your terminal.

## Streamlit Features

- Single-house price prediction.
- User input validation.
- Batch CSV upload.
- Predictions for multiple housing records.
- Downloadable prediction results.

## Limitations

- The dataset contains only 545 records.
- The dataset's original currency and market context are not specified.
- Predictions may not reflect current real-estate market prices.
- The model has not been validated across demographic or protected groups.
- Prediction accuracy depends on the quality and representativeness of the input data.

## Responsible Use

This model is intended for educational experimentation and demonstration. It should not be used as the sole basis for property purchases, sales, loans, or official property valuations.