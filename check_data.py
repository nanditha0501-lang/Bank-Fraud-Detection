
import pandas as pd

data = pd.read_csv("creditcard.csv")

print("BANK FRAUD DETECTION PROJECT")

print("\nFirst five transactions:")
print(data.head())

print("\nDataset shape:")
print(data.shape)

print("\nFraud and genuine transactions:")
print(data["Class"].value_counts())
