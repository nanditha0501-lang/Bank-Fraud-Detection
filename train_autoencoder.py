
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense

# Load dataset
data = pd.read_csv("creditcard.csv")

X = data.drop("Class", axis=1)
y = data["Class"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2,
    random_state=42, stratify=y
)

# Use only genuine transactions for training
X_normal = X_train[y_train == 0]

# Scale the data
scaler = StandardScaler()
X_normal_scaled = scaler.fit_transform(X_normal)
X_test_scaled = scaler.transform(X_test)

# Build Autoencoder
input_layer = Input(shape=(X.shape[1],))
encoded = Dense(16, activation="relu")(input_layer)
encoded = Dense(8, activation="relu")(encoded)
decoded = Dense(16, activation="relu")(encoded)
output_layer = Dense(X.shape[1], activation="linear")(decoded)

autoencoder = Model(input_layer, output_layer)

autoencoder.compile(
    optimizer="adam",
    loss="mse"
)

# Train the model
autoencoder.fit(
    X_normal_scaled,
    X_normal_scaled,
    epochs=10,
    batch_size=256,
    validation_split=0.1,
    verbose=1
)

# Calculate reconstruction errors
reconstructed = autoencoder.predict(X_normal_scaled, verbose=0)
normal_errors = np.mean(
    np.square(X_normal_scaled - reconstructed), axis=1
)

# Set anomaly threshold
threshold = np.percentile(normal_errors, 99)

# Save model and supporting files
autoencoder.save("autoencoder_model.keras")
joblib.dump(scaler, "autoencoder_scaler.pkl")
joblib.dump(threshold, "autoencoder_threshold.pkl")

print("Autoencoder model saved successfully!")
print("Anomaly threshold:", threshold)
