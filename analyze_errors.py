
from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

from pipeline import build_model_pipeline


# 1. Find the project folder and dataset
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Housing.csv"

df = pd.read_csv(DATA_PATH)

# 2. Define input columns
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
y = df["price"]


# 3. Recreate the same data split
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


# 4. Create the winning Random Forest model
random_forest = RandomForestRegressor(
    n_estimators=200,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

model_pipeline = build_model_pipeline(random_forest)


# 5. Train using training data only
print("Training Random Forest...")

model_pipeline.fit(X_train, y_train)


# 6. Predict validation prices
predictions = model_pipeline.predict(X_val)


# 7. Compare actual and predicted prices
error_table = X_val.copy()

error_table["Actual Price"] = y_val
error_table["Predicted Price"] = predictions

error_table["Absolute Error"] = (
    error_table["Actual Price"] -
    error_table["Predicted Price"]
).abs()

error_table["Prediction Difference"] = (
    error_table["Actual Price"] -
    error_table["Predicted Price"]
)


# 8. Display five largest errors
largest_errors = error_table.sort_values(
    by="Absolute Error",
    ascending=False
).head(5)

columns_to_display = [
    "area",
    "bedrooms",
    "bathrooms",
    "furnishingstatus",
    "Actual Price",
    "Predicted Price",
    "Absolute Error",
    "Prediction Difference"
]

print("\n========== FIVE LARGEST VALIDATION ERRORS ==========")

print(
    largest_errors[columns_to_display].round(2).to_string()
)


# 9. Save all validation predictions
output_path = BASE_DIR / "validation_error_analysis.csv"

error_table.to_csv(output_path, index=True)

print("\nAnalysis completed successfully!")
print("File saved at:", output_path)
