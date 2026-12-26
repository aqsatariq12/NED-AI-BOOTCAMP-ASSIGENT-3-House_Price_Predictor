
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Load dataset
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Housing.csv"

df = pd.read_csv(DATA_PATH)

# 2. Define target variable (y)
TARGET_COL = "price"

# 3. Define input features (X)
NUMERIC_FEATURES = [
    "area",
    "bedrooms",
    "bathrooms",
    "stories",
    "parking",
]

CATEGORICAL_FEATURES = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
    "furnishingstatus",
]

SAFE_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# 4. Separate inputs and target
X = df[SAFE_FEATURES]
y = df[TARGET_COL]

print("========== PROBLEM FRAMING ==========")
print("Target (y):", TARGET_COL)
print("Number of input features:", len(SAFE_FEATURES))
print("Numerical features:", NUMERIC_FEATURES)
print("Categorical features:", CATEGORICAL_FEATURES)
print("Target shape:", y.shape)
print("Input shape:", X.shape)

# 5. First split: 80% training pool, 20% sealed test
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# 6. Second split: 75% training, 25% validation
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    random_state=42
)

# 7. Display split sizes
print("\n========== DATA SPLIT ==========")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

print("\n========== TARGET SPLIT ==========")
print("Training:", y_train.shape)
print("Validation:", y_val.shape)
print("Testing:", y_test.shape)

print("\nData splitting completed successfully!")