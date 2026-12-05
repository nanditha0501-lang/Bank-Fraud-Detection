
import pandas as pd
import shap
import joblib

from sklearn.model_selection import train_test_split

# Load dataset
data = pd.read_csv("creditcard.csv")

X = data.drop("Class", axis=1)
y = data["Class"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2,
    random_state=42, stratify=y
)

# Load trained XGBoost model
model = joblib.load("xgboost_fraud_model.pkl")

# Select a small sample for explanation
sample = X_test.iloc[:100]

# Create SHAP explainer
explainer = shap.TreeExplainer(model)

# Calculate SHAP values
shap_values = explainer(sample)

# Display explanation
print("SHAP EXPLANATION")
print(shap_values[0])

# Generate summary plot
shap.summary_plot(shap_values, sample)
