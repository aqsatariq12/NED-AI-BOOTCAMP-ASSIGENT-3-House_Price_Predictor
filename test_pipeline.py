
from sklearn.linear_model import LinearRegression
from pipeline import build_model_pipeline

# Create a sample model
model = LinearRegression()

# Build the complete pipeline
ml_pipeline = build_model_pipeline(model)

print("Pipeline created successfully!")
print(ml_pipeline)