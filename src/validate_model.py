import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error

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

X = df[features]
y = df[target]

tscv = TimeSeriesSplit(n_splits=5)
rf_maes = []
base_maes = []

print("--- Time Series Cross-Validation (5 Folds) ---")

for fold, (train_idx, test_idx) in enumerate(tscv.split(X), start=1):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    model = RandomForestRegressor(
        n_estimators=200, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    baseline_preds = df.iloc[test_idx]["lag_7"]

    rf_mae = mean_absolute_error(y_test, preds)
    base_mae = mean_absolute_error(y_test, baseline_preds)

    rf_maes.append(rf_mae)
    base_maes.append(base_mae)

    print(
        f"Fold {fold} (train={len(train_idx)}, test={len(test_idx)}) -> RF MAE: {rf_mae:.2f} | Baseline MAE: {base_mae:.2f}"
    )

print(f"\nMean RF MAE:       {np.mean(rf_maes):.2f}")
print(f"Mean Baseline MAE: {np.mean(base_maes):.2f}")

# fit on full dataset to inspect feature importance
full_model = RandomForestRegressor(
    n_estimators=200, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1
)
full_model.fit(X, y)

imp_df = pd.DataFrame(
    {"feature": features, "importance": full_model.feature_importances_}
).sort_values("importance", ascending=False)

print("\n--- Feature Importance ---")
print(imp_df.to_string(index=False))

# plot feature importance
plt.figure(figsize=(9, 5))
plt.barh(imp_df["feature"], imp_df["importance"])
plt.title("Random Forest Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(out_dir / "feature_importance.png")

print(f"\nSaved plot to {out_dir / 'feature_importance.png'}")
