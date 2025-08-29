import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ----------------------------
# Step 1: Simulate Order Dataset
# ----------------------------
np.random.seed(42)

n_samples = 1000

data = pd.DataFrame({
    "distance_km": np.random.uniform(1, 50, n_samples),       # delivery distance
    "traffic_level": np.random.randint(1, 6, n_samples),      # 1=low, 5=high
    "weather": np.random.randint(0, 2, n_samples),            # 0=clear, 1=rain
    "warehouse_load": np.random.randint(10, 100, n_samples),  # orders in queue
    "day_of_week": np.random.randint(0, 7, n_samples),        # 0=Mon ... 6=Sun
})

# Target variable: delivery ETA in hours
data["delivery_eta"] = (
    0.3 * data["distance_km"] +
    1.5 * data["traffic_level"] +
    2.0 * data["weather"] +
    0.05 * data["warehouse_load"] +
    0.2 * data["day_of_week"] +
    np.random.normal(0, 2, n_samples)  # noise
)

print("Sample Data:\n", data.head())

# ----------------------------
# Step 2: Train-Test Split
# ----------------------------
X = data.drop("delivery_eta", axis=1)
y = data["delivery_eta"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------
# Step 3: Train Models
# ----------------------------
# Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

# Random Forest Regressor
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

# ----------------------------
# Step 4: Evaluation
# ----------------------------
def evaluate_model(y_true, y_pred, name):
    print(f"\n{name} Performance:")
    print("MAE:", mean_absolute_error(y_true, y_pred))
    print("RMSE:", np.sqrt(mean_squared_error(y_true, y_pred)))
    print("R²:", r2_score(y_true, y_pred))

evaluate_model(y_test, y_pred_lr, "Linear Regression")
evaluate_model(y_test, y_pred_rf, "Random Forest")

# ----------------------------
# Step 5: Make Predictions
# ----------------------------
sample_order = pd.DataFrame({
    "distance_km": [20],
    "traffic_level": [4],
    "weather": [1],         # rainy
    "warehouse_load": [50],
    "day_of_week": [5]      # Saturday
})

print("\nSample Order:\n", sample_order)
print("Predicted ETA (Linear Regression):", lr.predict(sample_order))
print("Predicted ETA (Random Forest):", rf.predict(sample_order))
