import pandas as pd

df = pd.read_csv("data/processed/data.csv")

# basic cleaning
df = df.dropna()

df.to_csv("data/processed/clean.csv", index=False)

print("Data preprocessing completed")
