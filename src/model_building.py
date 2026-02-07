import os
import pandas as pd
import mlflow
import mlflow.sklearn
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# -----------------------------
# 1. Load cleaned data
# -----------------------------
df = pd.read_csv("data/processed/clean.csv")

# -----------------------------
# 2. Drop independent columns
# -----------------------------
DROP_COLS = ["Customer ID", "City", "State", "Country"]
df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

# -----------------------------
# 3. Target and features
# -----------------------------
TARGET = "Risk Rating"
X = df.drop(TARGET, axis=1)
y = df[TARGET]

# -----------------------------
# 4. Categorical & numerical cols
# -----------------------------
categorical_cols = X.select_dtypes(include=["object"]).columns
numerical_cols = X.select_dtypes(exclude=["object"]).columns

# -----------------------------
# 5. Preprocessing
# -----------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("num", "passthrough", numerical_cols)
    ]
)

# -----------------------------
# 6. Model
# -----------------------------
model = RandomForestClassifier(
    n_estimators=50,
    random_state=42
)

pipeline = Pipeline(
    steps=[
        ("preprocessing", preprocessor),
        ("model", model)
    ]
)

# -----------------------------
# 7. Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 8. Train + Save model
# -----------------------------
os.makedirs("models", exist_ok=True)

with mlflow.start_run():
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    # MLflow logging
    mlflow.log_param("model", "RandomForest")
    mlflow.log_param("n_estimators", 50)
    mlflow.log_metric("accuracy", acc)
    mlflow.sklearn.log_model(pipeline, "model")

    # 🔥 LOCAL MODEL SAVE (IMPORTANT)
    joblib.dump(pipeline, "models/model.pkl")

    print("Model training completed")
    print("Accuracy:", acc)
    print("Model saved at models/model.pkl")
