import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import joblib

print("Loading dataset...")

data = pd.read_csv("uber_taxi.csv")

# Drop useless columns
data = data.drop(columns=["Unnamed: 0", "key", "pickup_datetime"])

# Drop missing values
data = data.dropna()

# Remove wrong coordinates
data = data[
    (data["pickup_longitude"].between(-80, -70)) &
    (data["dropoff_longitude"].between(-80, -70)) &
    (data["pickup_latitude"].between(35, 45)) &
    (data["dropoff_latitude"].between(35, 45)) &
    (data["fare_amount"] > 0) &
    (data["passenger_count"] > 0)
]

X = data.drop("fare_amount", axis=1)
y = data["fare_amount"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Test
preds = model.predict(X_test)
error = mean_absolute_error(y_test, preds)

print("Model trained!")
print("Mean Absolute Error:", error)

# Save model
joblib.dump(model, "uber_model.pkl")
print("Model saved as uber_model.pkl")
