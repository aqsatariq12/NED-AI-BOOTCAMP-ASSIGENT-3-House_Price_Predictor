# Model Card — House Price Prediction

## 1. Model Overview

**Model Name:** House Price Prediction Model  
**Model Type:** Random Forest Regressor  
**Task:** Supervised Machine Learning — Regression  
**Framework:** Scikit-learn  
**Serialization:** Joblib

The model predicts house prices using property-related features.

## 2. Intended Use

The model is intended for:
- Educational machine learning projects.
- Demonstrating an end-to-end regression workflow.
- Exploring relationships between property features and house prices.
- Demonstrating single-record and batch predictions through Streamlit.

It is not intended to replace professional property valuation.

## 3. Dataset Information

**Dataset:** Housing Price Prediction Dataset  
**Source:** [Kaggle — Housing Prices Dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset)

- Total records: 545
- Total columns: 13
- Target variable: `price`

### Input Features

Numerical:
- area
- bedrooms
- bathrooms
- stories
- parking

Categorical:
- mainroad
- guestroom
- basement
- hotwaterheating
- airconditioning
- prefarea
- furnishingstatus

The target column `price` was excluded from input features to prevent target leakage.

## 4. Data Splitting

The dataset was divided before fitting preprocessing components.

| Dataset | Records |
|---|---:|
| Training | 327 |
| Validation | 109 |
| Test | 109 |
| Total | 545 |

The split used `random_state=42`.

The validation set was used for model comparison and selection. The test set was kept separate for final evaluation.

## 5. Preprocessing

The machine learning pipeline uses:

- `SimpleImputer(strategy="median")` for numerical missing values.
- `SimpleImputer(strategy="most_frequent")` for categorical missing values.
- `StandardScaler` for numerical feature scaling.
- `OneHotEncoder(handle_unknown="ignore")` for categorical encoding.
- `ColumnTransformer` to apply the preprocessing steps to the correct columns.
- `Pipeline` to combine preprocessing and model training.

This keeps preprocessing within the model pipeline and prevents data leakage from validation and test data.

## 6. Model Comparison

The following models were evaluated on the same validation split:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Dummy Baseline | 1,345,292.84 | 1,716,014.28 | -0.0002 |
| Linear Regression | 738,802.56 | 995,785.34 | 0.6632 |
| Decision Tree | 843,440.89 | 1,092,443.86 | 0.5946 |
| Random Forest | 727,441.56 | 1,002,923.46 | 0.6583 |

## 7. Selected Model

**Selected Model: Random Forest Regressor**

Random Forest was selected because it achieved the lowest validation Mean Absolute Error (MAE).

Although Linear Regression achieved slightly better RMSE and R², Random Forest had the lowest average absolute prediction error, which was the primary selection metric.

## 8. Final Test Performance

The selected model was evaluated on the separate test set.

| Metric | Test Result |
|---|---:|
| MAE | 1,043,680.19 |
| RMSE | 1,415,628.78 |
| R² | 0.6035 |

### Metric Interpretation

- **MAE:** The average absolute prediction error was approximately 1.04 million in the dataset's original price units.
- **RMSE:** The RMSE was approximately 1.42 million, indicating that larger errors have a stronger effect on this metric.
- **R²:** The model explained approximately 60.35% of the variation in test-set house prices.

## 9. Error Analysis

The five largest validation prediction errors were examined.

Two examples:

**Example 1 — Underprediction**

- Actual price: 12,215,000
- Predicted price: 8,643,113.97
- Absolute error: 3,571,886.03

The model predicted a price lower than the actual price.

**Example 2 — Overprediction**

- Actual price: 4,795,000
- Predicted price: 7,912,119.55
- Absolute error: 3,117,119.55

The model predicted a price higher than the actual price.

These examples show that the model can make substantial errors for individual properties.

## 10. Fairness and Limitations

The dataset does not provide sufficient demographic or protected-group information to conduct a meaningful subgroup fairness evaluation.

Other limitations include:

- The dataset is relatively small, with only 545 records.
- The dataset's currency and geographic market context are not specified.
- The model may not generalize to other locations or future market conditions.
- Changes in housing prices and market trends may reduce prediction accuracy.
- The model can produce inaccurate predictions for unusual property combinations.

Further testing with larger and more representative datasets is recommended.

## 11. When NOT to Use This Model

Do not use this model as the sole basis for approving a home loan or deciding the official market value of a property.

For example, a bank should not approve or reject a mortgage based only on this model's predicted house price. A professional valuation and other financial checks are required.

## 12. Model Deployment

The winning preprocessing and prediction pipeline is saved using Joblib:

```python
joblib.dump(model, "artifacts/house_price_model.joblib")
```

It is loaded in `predict.py` using:

```python
model = joblib.load("artifacts/house_price_model.joblib")
```

The Streamlit application provides:
- Single-house predictions.
- Batch CSV predictions.
- Input validation before prediction.

## 13. Responsible Use Statement

This model is an educational demonstration. Predictions should be treated as estimates, not guaranteed market values or professional financial advice. Users should consider data quality, market changes, and prediction uncertainty before making real-world decisions.