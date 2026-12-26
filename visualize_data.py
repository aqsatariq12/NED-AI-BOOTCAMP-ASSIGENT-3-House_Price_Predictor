
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Housing.csv"

df = pd.read_csv(DATA_PATH)

# Chart 1: House price distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["price"], bins=30, kde=True)
plt.title("Distribution of House Prices")
plt.xlabel("House Price")
plt.ylabel("Number of Houses")
plt.tight_layout()
plt.show()

# Chart 2: Area vs Price
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="area", y="price")
plt.title("House Area vs House Price")
plt.xlabel("Area")
plt.ylabel("Price")
plt.tight_layout()
plt.show()

# Chart 3: Correlation heatmap
plt.figure(figsize=(9, 6))
correlation = df.corr(numeric_only=True)

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Between Numerical Features")
plt.tight_layout()
plt.show()