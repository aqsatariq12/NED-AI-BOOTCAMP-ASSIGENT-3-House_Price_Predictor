
from pathlib import Path

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from pipeline import build_model_pipeline


# --------------------------------
# 1. Load the dataset
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Housing.csv"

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
# 2. Split the dataset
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
print("Test rows kept aside:", len(X_test))


# --------------------------------
# 3. Define the models
# --------------------------------

models = {
    "Baseline (Dummy)": DummyRegressor(strategy="mean"),

    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=5,
        min_samples_leaf=5,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
}


# --------------------------------
# 4. Train and evaluate models
# --------------------------------

results = []

for model_name, model in models.items():

    print(f"\nTraining: {model_name}")

    # Create a separate preprocessing + model pipeline
    model_pipeline = build_model_pipeline(model)

    # Train using training data only
    model_pipeline.fit(X_train, y_train)

    # Predict using validation data
    predictions = model_pipeline.predict(X_val)

    # Calculate evaluation metrics
    mae = mean_absolute_error(y_val, predictions)

    rmse = mean_squared_error(
        y_val,
        predictions
    ) ** 0.5

    r2 = r2_score(y_val, predictions)

    results.append({
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2:", round(r2, 4))


# --------------------------------
# 5. Compare all models
# --------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="MAE",
    ascending=True
)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# Save comparison results
results_path = BASE_DIR / "validation_results.csv"
results_df.to_csv(results_path, index=False)

print("\nValidation results saved to:", results_path)

# --------------------------------
# 6. Save the winning model
# --------------------------------

# Select the model with the lowest validation MAE
winning_model_name = results_df.iloc[0]["Model"]

print("\nWinning model:", winning_model_name)

# Create a fresh pipeline for the selected model
winning_model = models[winning_model_name]

winning_pipeline = build_model_pipeline(winning_model)

# Refit using training + validation data
# The test data is still kept separate
winning_pipeline.fit(X_train_val, y_train_val)

# Create artifacts folder
ARTIFACTS_DIR = BASE_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)

# Save the complete pipeline
MODEL_PATH = ARTIFACTS_DIR / "house_price_model.joblib"

joblib.dump(winning_pipeline, MODEL_PATH)

print("\nWinning model saved successfully!")
print("Model location:", MODEL_PATH)
