
from pathlib import Path
import pandas as pd

# 1. Locate the dataset
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Housing.csv"

# 2. Load the CSV file
df = pd.read_csv(DATA_PATH)

# 3. Display the first 5 records
print("\n========== FIRST 5 RECORDS ==========")
print(df.head())

# 4. Display the last 5 records
print("\n========== LAST 5 RECORDS ==========")
print(df.tail())

# 5. Check dataset dimensions
print("\n========== DATASET SHAPE ==========")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# 6. Display column names
print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

# 7. Understand data types and missing values
print("\n========== DATASET INFORMATION ==========")
df.info()

# 8. Statistical summary
print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

# 9. Check missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 10. Check duplicate records
print("\n========== DUPLICATE RECORDS ==========")
print("Duplicate rows:", df.duplicated().sum())

# 11. Check categorical columns
print("\n========== CATEGORICAL COLUMNS ==========")
print(df.select_dtypes(include="object").columns.tolist())

# 12. Check numerical columns
print("\n========== NUMERICAL COLUMNS ==========")
print(df.select_dtypes(include="number").columns.tolist())