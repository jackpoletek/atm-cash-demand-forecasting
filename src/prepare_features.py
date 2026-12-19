from pathlib import Path
import pandas as pd

# paths
base_dir = Path(__file__).resolve().parents[1]
data_path = base_dir / "data" / "atm_withdrawals.csv"
out_path = base_dir / "data" / "atm_features.csv"

df = pd.read_csv(data_path, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

# date features
df["day_of_week"] = df["date"].dt.dayofweek
df["day_of_month"] = df["date"].dt.day
df["month"] = df["date"].dt.month
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
df["is_payday"] = df["day_of_month"].isin([1, 10, 15, 25]).astype(int)

# lags & shifted rolling means (avoid leakage)
df["lag_1"] = df["cash_withdrawn"].shift(1)
df["lag_7"] = df["cash_withdrawn"].shift(7)
df["rolling_mean_7"] = df["cash_withdrawn"].shift(1).rolling(7).mean()
df["rolling_mean_28"] = df["cash_withdrawn"].shift(1).rolling(28).mean()

df = df.dropna().reset_index(drop=True)
df.to_csv(out_path, index=False)

print(f"Features created: {len(df)} rows")
print("Columns:", list(df.columns))
print(df.head())
print(f"Saved to {out_path}")
