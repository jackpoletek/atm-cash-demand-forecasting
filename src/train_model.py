import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# paths
base_dir = Path(__file__).resolve().parents[1]
data_path = base_dir / "data" / "atm_features.csv"
out_dir = base_dir / "outputs"
os.makedirs(out_dir, exist_ok=True)

df = pd.read_csv(data_path, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

target = "cash_withdrawn"
features = [
    "day_of_week",
    "day_of_month",
    "month",
    "is_weekend",
    "is_payday",
    "lag_1",
    "lag_7",
    "rolling_mean_7",
    "rolling_mean_28",
]

# last 60 days as test set
test_days = 60
train_df = df.iloc[:-test_days]
test_df = df.iloc[-test_days:]

X_train, y_train = train_df[features], train_df[target]
X_test, y_test = test_df[features], test_df[target]

model = RandomForestRegressor(
    n_estimators=200, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1
)
model.fit(X_train, y_train)
preds = model.predict(X_test)

# naive weekly baseline (same day last week)
baseline_preds = test_df["lag_7"]

rf_mae = mean_absolute_error(y_test, preds)
rf_rmse = np.sqrt(mean_squared_error(y_test, preds))

base_mae = mean_absolute_error(y_test, baseline_preds)
base_rmse = np.sqrt(mean_squared_error(y_test, baseline_preds))

gain = ((base_mae - rf_mae) / base_mae) * 100

print(f"Train rows: {len(train_df)} | Test rows: {len(test_df)}")
print(f"Test range: {test_df['date'].min().date()} to {test_df['date'].max().date()}\n")

print(f"Random Forest -> MAE: {rf_mae:.2f} | RMSE: {rf_rmse:.2f}")
print(f"Weekly Lag-7  -> MAE: {base_mae:.2f} | RMSE: {base_rmse:.2f}")
print(f"MAE improvement vs baseline: {gain:.2f}%")

# plot actual vs predicted
plt.figure(figsize=(12, 5))
plt.plot(test_df["date"], y_test, label="Actual")
plt.plot(test_df["date"], preds, label="Random Forest")
plt.plot(test_df["date"], baseline_preds, linestyle="--", label="Weekly baseline")

plt.title("ATM Cash Withdrawals: Actual vs Predicted")
plt.xlabel("Date")
plt.ylabel("Cash Withdrawn")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(out_dir / "test_predictions.png")
print(f"\nSaved plot to {out_dir / 'test_predictions.png'}")
