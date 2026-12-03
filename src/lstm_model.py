import pandas as pd
import numpy as np
import joblib

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# Load corrected dataset
df = pd.read_csv(
    "dataset/processed/monthly_earthquake_ml_corrected.csv"
)

df["Month"] = pd.to_datetime(df["Month"])

df = df.sort_values(
    ["Lat_Grid", "Lon_Grid", "Month"]
)

# Select features
features = [
    "Lat_Grid",
    "Lon_Grid",
    "Count_Last_Month",
    "Count_3_Months_Ago",
    "Count_6_Months_Ago",
    "Count_12_Months_Ago"
]

sequence_length = 12

X_sequences = []
y_values = []
sample_months = []

# Create sequences separately for each region
for _, group in df.groupby(["Lat_Grid", "Lon_Grid"]):

    group = group.sort_values("Month")

    X = group[features].values
    y = group["Target_Next_Month"].values
    months = group["Month"].values

    for i in range(sequence_length - 1, len(group)):

        X_sequences.append(
            X[i - sequence_length + 1:i + 1]
        )

        y_values.append(y[i])
        sample_months.append(months[i])

X_sequences = np.array(X_sequences)
y_values = np.array(y_values)
sample_months = pd.to_datetime(sample_months)

# Chronological split
train_mask = sample_months < "2006-09-01"
test_mask = sample_months >= "2006-09-01"

X_train = X_sequences[train_mask]
X_test = X_sequences[test_mask]

y_train = y_values[train_mask]
y_test = y_values[test_mask]

print("Training Sequences:", len(X_train))
print("Testing Sequences:", len(X_test))

# Scale input features using training data only
scaler = MinMaxScaler()

X_train = scaler.fit_transform(
    X_train.reshape(-1, len(features))
).reshape(X_train.shape)

X_test = scaler.transform(
    X_test.reshape(-1, len(features))
).reshape(X_test.shape)

# Build LSTM model
model = Sequential([
    LSTM(32, input_shape=(sequence_length, len(features))),
    Dropout(0.2),
    Dense(16, activation="relu"),
    Dense(1)
])

model.compile(
    optimizer="adam",
    loss="mse"
)

# Early stopping
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

# Train model
print("\nTraining LSTM Model...")

model.fit(
    X_train,
    y_train,
    epochs=30,
    batch_size=64,
    validation_split=0.1,
    callbacks=[early_stop],
    shuffle=False,
    verbose=1
)

# Predictions
predictions = model.predict(X_test).flatten()

predictions = np.maximum(predictions, 0)

# Evaluation
mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)

print("\nLSTM MODEL RESULTS")
print("-" * 40)

print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))

# Save model and scaler
model.save("models/lstm_earthquake_model.keras")

joblib.dump(
    scaler,
    "models/lstm_scaler.pkl"
)

print("\nLSTM Model Saved Successfully!")