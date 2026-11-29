
from pathlib import Path
import joblib
import pandas as pd

# Load the final champion model
model = joblib.load("models/model.joblib")

# Read the original holdout dataset
df = pd.read_csv("data/raw/holdout_features.csv")

# Eight input features required by the model
features = [
    "rooms",
    "members",
    "ac_hours_per_day",
    "avg_temp_c",
    "house_area_sqft",
    "solar_kw",
    "connection",
    "feeder"
]

# Verify the required columns
required = ["record_id"] + features
missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

if len(df) != 250:
    raise ValueError(f"Expected 250 rows, found {len(df)}")

if df["record_id"].isna().any():
    raise ValueError("Missing record_id values")

if df["record_id"].duplicated().any():
    raise ValueError("Duplicate record_id values")

# Exclude record_id and date from model inputs
X = df[features]

# Generate electricity consumption predictions
predictions = model.predict(X)

# Create the required output
result = pd.DataFrame({
    "record_id": df["record_id"],
    "prediction": predictions
})

# Verify predictions
if not pd.api.types.is_numeric_dtype(result["prediction"]):
    raise ValueError("Predictions must be numeric")

if not result["prediction"].notna().all():
    raise ValueError("Missing predictions found")

# Save final CSV
Path("predictions").mkdir(exist_ok=True)

output_path = "predictions/holdout_predictions.csv"
result.to_csv(output_path, index=False)

print("SUCCESS: Holdout predictions generated!")
print("Rows:", len(result))
print("Columns:", result.columns.tolist())
print(result.head())
