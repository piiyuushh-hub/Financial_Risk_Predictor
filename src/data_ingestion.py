import pandas as pd

# Step 1: Read raw data
df = pd.read_csv("data/raw/finance.csv")

# Step 2: Save to processed folder
df.to_csv("data/processed/data.csv", index=False)

print("Data ingestion completed")
