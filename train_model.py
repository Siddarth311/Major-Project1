import pandas as pd
import numpy as np
from xgboost import XGBRegressor
import joblib

# ✅ Generate a sample dataset (replace this with your actual dataset)
np.random.seed(42)
data_size = 500
X = pd.DataFrame({
    "feature1": np.random.randint(10, 100, data_size),
    "feature2": np.random.randint(50, 500, data_size),
    "feature3": np.random.randint(1, 50, data_size),
})
y = 0.5 * X["feature1"] + 0.3 * X["feature2"] + 2 * X["feature3"] + np.random.randn(data_size) * 10

# ✅ Train model
model = XGBRegressor(n_estimators=200, learning_rate=0.1, max_depth=6, random_state=42)
model.fit(X, y)

# ✅ Save model
joblib.dump(model, "model.pkl")
print("✅ Model trained and saved as model.pkl")
