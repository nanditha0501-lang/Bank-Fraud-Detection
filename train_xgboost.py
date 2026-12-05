
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from xgboost import XGBClassifier

# Load dataset
data = pd.read_csv("creditcard.csv")

X = data.drop("Class", axis=1)
y = data["Class"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2,
    random_state=42, stratify=y
)

# Cost-sensitive learning
class_weight = (y_train == 0).sum() / (y_train == 1).sum()

# Create XGBoost model
model = XGBClassifier(
    n_estimators=150,
    max_depth=5,
    learning_rate=0.1,
    scale_pos_weight=class_weight,
    eval_metric="aucpr",
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Display results
print("XGBOOST FRAUD DETECTION RESULTS")
print(confusion_matrix(y_test, predictions))
print(classification_report(y_test, predictions))

# Save model
joblib.dump(model, "xgboost_fraud_model.pkl")

print("XGBoost model saved successfully!")