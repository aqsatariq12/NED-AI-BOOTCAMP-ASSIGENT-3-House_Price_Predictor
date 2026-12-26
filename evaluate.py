
from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# --------------------------------
# 1. Define project paths
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "Housing.csv"

MODEL_PATH = BASE_DIR / "artifacts" / "house_price_model.joblib"


# --------------------------------
# 2. Load the dataset
# --------------------------------

df = pd.read_csv(DATA_PATH)

TARGET_COL = "price"

NUMERIC_FEATURES = [
    "area",
    "bedrooms",
    "bathrooms",
    "stories",
    "parking"
]

CATEGORICAL_FEATURES = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
    "furnishingstatus"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

X = df[FEATURES]
y = df[TARGET_COL]


# --------------------------------
# 3. Recreate the original split
# --------------------------------

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    random_state=42
)

print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Test rows:", len(X_test))


# --------------------------------
# 4. Load the saved winning model
# --------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Saved model not found. Run train.py first."
    )

model = joblib.load(MODEL_PATH)

print("\nSaved model loaded successfully!")


# --------------------------------
# 5. Predict on untouched test data
# --------------------------------

test_predictions = model.predict(X_test)


# --------------------------------
# 6. Calculate final metrics
# --------------------------------

mae = mean_absolute_error(
    y_test,
    test_predictions
)

rmse = mean_squared_error(
    y_test,
    test_predictions
) ** 0.5

r2 = r2_score(
    y_test,
    test_predictions
)


# --------------------------------
# 7. Display final results
# --------------------------------

print("\n========== FINAL TEST RESULTS ==========")

print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2:", round(r2, 4))


# --------------------------------
# 8. Compare validation and test results
# --------------------------------

results_path = BASE_DIR / "validation_results.csv"

if results_path.exists():

    validation_results = pd.read_csv(results_path)

    winning_result = validation_results[
        validation_results["Model"] == "Random Forest"
    ]

    if not winning_result.empty:

        validation_mae = winning_result.iloc[0]["MAE"]

        validation_rmse = winning_result.iloc[0]["RMSE"]

        validation_r2 = winning_result.iloc[0]["R2"]

        print("\n========== VALIDATION vs TEST ==========")

        comparison = pd.DataFrame({
            "Metric": ["MAE", "RMSE", "R2"],
            "Validation": [
                validation_mae,
                validation_rmse,
                validation_r2
            ],
            "Test": [
                mae,
                rmse,
                r2
            ]
        })

        print(comparison.to_string(index=False))

        comparison.to_csv(
            BASE_DIR / "validation_test_comparison.csv",
            index=False
        )


# --------------------------------
# 9. Save actual and predicted prices
# --------------------------------

test_results = X_test.copy()

test_results["Actual Price"] = y_test

test_results["Predicted Price"] = test_predictions

test_results["Absolute Error"] = (
    test_results["Actual Price"] -
    test_results["Predicted Price"]
).abs()

test_results["Prediction Difference"] = (
    test_results["Actual Price"] -
    test_results["Predicted Price"]
)

test_results.to_csv(
    BASE_DIR / "test_predictions.csv",
    index=True
)


print("\nTest predictions saved successfully!")

print("Output: test_predictions.csv")
print("Evaluation completed successfully!")
