import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

# paths
base_dir = Path(__file__).resolve().parents[1]
data_path = base_dir / "data" / "atm_withdrawals.csv"
out_dir = base_dir / "outputs"
os.makedirs(out_dir, exist_ok=True)

forecast_path = out_dir / "atm_14_day_forecast.csv"
forecast_days = 14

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

df = pd.read_csv(data_path, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

# build training features from historical data
train_df = df.copy()
train_df["day_of_week"] = train_df["date"].dt.dayofweek
train_df["day_of_month"] = train_df["date"].dt.day
train_df["month"] = train_df["date"].dt.month
train_df["is_weekend"] = (train_df["day_of_week"] >= 5).astype(int)
train_df["is_payday"] = train_df["day_of_month"].isin([1, 10, 15, 25]).astype(int)

train_df["lag_1"] = train_df["cash_withdrawn"].shift(1)
train_df["lag_7"] = train_df["cash_withdrawn"].shift(7)
train_df["rolling_mean_7"] = train_df["cash_withdrawn"].shift(1).rolling(7).mean()
train_df["rolling_mean_28"] = train_df["cash_withdrawn"].shift(1).rolling(28).mean()

train_df = train_df.dropna().reset_index(drop=True)

model = RandomForestRegressor(
    n_estimators=200, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1
)
model.fit(train_df[features], train_df["cash_withdrawn"])

# recursive multi-step forecasting
history = df.copy()
preds_list = []
last_date = history["date"].max()

for step in range(1, forecast_days + 1):
    next_date = last_date + pd.Timedelta(days=step)
    vals = history["cash_withdrawn"]

    row = pd.DataFrame(
        [
            {
                "day_of_week": next_date.dayofweek,
                "day_of_month": next_date.day,
                "month": next_date.month,
                "is_weekend": int(next_date.dayofweek >= 5),
                "is_payday": int(next_date.day in [1, 10, 15, 25]),
                "lag_1": vals.iloc[-1],
                "lag_7": vals.iloc[-7],
                "rolling_mean_7": vals.tail(7).mean(),
                "rolling_mean_28": vals.tail(28).mean(),
            }
        ]
    )

    pred = max(0, round(model.predict(row[features])[0]))
    preds_list.append({"date": next_date, "forecast_cash_withdrawn": pred})

    # append prediction so future lags/rolling features can use it
    new_row = pd.DataFrame({"date": [next_date], "cash_withdrawn": [pred]})
    history = pd.concat([history, new_row], ignore_index=True)

forecast_df = pd.DataFrame(preds_list)
forecast_df.to_csv(forecast_path, index=False)

print("--- 14-Day ATM Cash Forecast ---")
print(forecast_df.to_string(index=False))
print(f"\nAvg daily forecast: {forecast_df['forecast_cash_withdrawn'].mean():.2f}")
print(f"Total 14-day demand: {forecast_df['forecast_cash_withdrawn'].sum()}")
print(f"Saved forecast to {forecast_path}")

# plot last 60 days + 14-day forecast
recent_df = df.tail(60)

plt.figure(figsize=(12, 5))
plt.plot(
    recent_df["date"], recent_df["cash_withdrawn"], label="Historical (last 60 days)"
)
plt.plot(
    forecast_df["date"],
    forecast_df["forecast_cash_withdrawn"],
    marker="o",
    label="14-day forecast",
)

plt.title("ATM Cash Withdrawals: 14-Day Forecast")
plt.xlabel("Date")
plt.ylabel("Cash Withdrawn")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(out_dir / "atm_14_day_forecast.png")
print(f"Saved plot to {out_dir / 'atm_14_day_forecast.png'}")
