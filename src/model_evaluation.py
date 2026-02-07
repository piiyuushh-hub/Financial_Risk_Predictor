import pandas as pd
import json

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# Load cleaned data
df = pd.read_csv("data/processed/clean.csv")

# Drop independent columns
DROP_COLS = ["Customer ID", "City", "State", "Country"]
df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

# Target and features
TARGET = "Risk Rating"
X = df.drop(TARGET, axis=1)
y = df[TARGET]

# Identify categorical and numerical columns
categorical_cols = X.select_dtypes(include=["object"]).columns
numerical_cols = X.select_dtypes(exclude=["object"]).columns

# One-Hot Encoding
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("num", "passthrough", numerical_cols)
    ]
)

# Model
model = RandomForestClassifier(
    n_estimators=50,
    random_state=42
)

# Pipeline
pipeline = Pipeline(
    steps=[
        ("preprocessing", preprocessor),
        ("model", model)
    ]
)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
pipeline.fit(X_train, y_train)

# Evaluate
y_pred = pipeline.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# Save metrics
metrics = {
    "accuracy": accuracy
}

with open("reports/metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("Model evaluation completed")
print("Accuracy saved to reports/metrics.json")
