import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/model.pkl")

# Load some data for prediction
# (using same cleaned data as example)
df = pd.read_csv("data/processed/clean.csv")

# Drop target column
X = df.drop("Risk Rating", axis=1)

# Take first 5 rows for demo prediction
sample = X.head(5)

# Predict
predictions = model.predict(sample)

print("Predictions:")
print(predictions)
