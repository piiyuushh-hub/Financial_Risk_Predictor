import pandas as pd

# Load cleaned data
df = pd.read_csv("data/processed/clean.csv")

# Target column
TARGET = "Risk Rating"

# Columns to drop (independent / irrelevant)
DROP_COLS = [
    "Customer ID",
    "City",
    "State",
    "Country"
]

# Drop columns if they exist (safe coding)
df = df.drop(columns=[col for col in DROP_COLS if col in df.columns])

# Separate features and target
X = df.drop(TARGET, axis=1)
y = df[TARGET]

print("Feature engineering completed")
print("Final features used:")
print(list(X.columns))
