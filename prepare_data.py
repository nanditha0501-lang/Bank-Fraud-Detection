
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
data = pd.read_csv("creditcard.csv")

# Separate features and target
X = data.drop("Class", axis=1)
y = data["Class"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale Time and Amount
scaler = StandardScaler()

X_train = X_train.copy()
X_test = X_test.copy()

X_train[["Time", "Amount"]] = scaler.fit_transform(
    X_train[["Time", "Amount"]]
)

X_test[["Time", "Amount"]] = scaler.transform(
    X_test[["Time", "Amount"]]
)

# Save prepared data
np.savez_compressed(
    "prepared_data.npz",
    X_train=X_train.to_numpy(),
    X_test=X_test.to_numpy(),
    y_train=y_train.to_numpy(),
    y_test=y_test.to_numpy()
)

print("DATA PREPROCESSING COMPLETED!")
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
print("Prepared data saved successfully!")
