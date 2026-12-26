
from pathlib import Path
import math
import joblib
import pandas as pd


# --------------------------------
# 1. Define project paths
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "artifacts" / "house_price_model.joblib"


# --------------------------------
# 2. Define expected input columns
# --------------------------------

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


# --------------------------------
# 3. Load the saved model
# --------------------------------

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run train.py first."
        )

    model = joblib.load(MODEL_PATH)

    return model


# --------------------------------
# 4. Validate user input
# --------------------------------

def validate_house_input(house_data):

    # Check that all required fields are present
    if not isinstance(house_data, dict):
        raise ValueError("Input must be a dictionary.")

    missing_fields = set(FEATURES) - set(house_data.keys())

    extra_fields = set(house_data.keys()) - set(FEATURES)

    if missing_fields:
        raise ValueError(
            f"Missing fields: {sorted(missing_fields)}"
        )

    if extra_fields:
        raise ValueError(
            f"Unexpected fields: {sorted(extra_fields)}"
        )

    cleaned_data = {}

    # Validate numerical features
    for column in NUMERIC_FEATURES:

        value = house_data[column]

        if isinstance(value, bool):
            raise ValueError(f"{column} must be numeric.")

        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{column} must be numeric.")

        if not math.isfinite(number):
            raise ValueError(f"{column} must be a finite number.")

        if number < 0:
            raise ValueError(f"{column} cannot be negative.")

        if column != "parking" and number == 0:
            raise ValueError(f"{column} must be greater than zero.")

        if column in ["bedrooms", "bathrooms", "stories", "parking"]:
            if not number.is_integer():
                raise ValueError(f"{column} must be a whole number.")

            cleaned_data[column] = int(number)

        else:
            cleaned_data[column] = number

    # Validate categorical features
    for column in CATEGORICAL_FEATURES:

        value = house_data[column]

        if not isinstance(value, str):
            raise ValueError(f"{column} must be text.")

        value = value.strip().lower()

        if column == "furnishingstatus":

            allowed_values = [
                "furnished",
                "semi-furnished",
                "unfurnished"
            ]

        else:

            allowed_values = ["yes", "no"]

        if value not in allowed_values:
            raise ValueError(
                f"Invalid value for {column}. "
                f"Allowed values: {allowed_values}"
            )

        cleaned_data[column] = value

    return cleaned_data


# --------------------------------
# 5. Predict house price
# --------------------------------

def predict_house_price(house_data):

    # Validate before prediction
    cleaned_data = validate_house_input(house_data)

    # Load saved model
    model = load_model()

    # Convert input into a DataFrame
    input_df = pd.DataFrame(
        [cleaned_data],
        columns=FEATURES
    )

    # Generate prediction
    prediction = model.predict(input_df)[0]

    return float(prediction)


# --------------------------------
# 6. Test prediction
# --------------------------------

if __name__ == "__main__":

    sample_house = {
        "area": 5000,
        "bedrooms": 3,
        "bathrooms": 2,
        "stories": 2,
        "parking": 1,
        "mainroad": "yes",
        "guestroom": "no",
        "basement": "no",
        "hotwaterheating": "no",
        "airconditioning": "yes",
        "prefarea": "yes",
        "furnishingstatus": "semi-furnished"
    }

    try:

        predicted_price = predict_house_price(sample_house)

        print("\n========== HOUSE PRICE PREDICTION ==========")

        print("House details:")

        for key, value in sample_house.items():
            print(f"{key}: {value}")

        print("\nPredicted price:", round(predicted_price, 2))

    except (ValueError, FileNotFoundError) as error:

        print("\nPrediction error:", error)
