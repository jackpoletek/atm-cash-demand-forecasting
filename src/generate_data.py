import os
from pathlib import Path
import numpy as np
import pandas as pd

# paths
base_dir = Path(__file__).resolve().parents[1]
data_dir = base_dir / "data"
os.makedirs(data_dir, exist_ok=True)

np.random.seed(42)

dates = pd.date_range(start="2023-01-01", end="2025-12-31", freq="D")

# weekday boost/drop (Mon=0 ... Sun=6)
weekday_eff = np.select(
    [
        dates.dayofweek == 0,
        dates.dayofweek == 4,
        dates.dayofweek == 5,
        dates.dayofweek == 6,
    ],
    [-450, 650, 1250, 850],
    default=0,
)

# summer & december bump
month_eff = np.where(dates.month.isin([7, 8, 12]), 900, 0)

# payday spikes
payday_eff = np.where(dates.day.isin([1, 10, 15, 25]), 1100, 0)

# yearly seasonality + slight upward trend
t = np.arange(len(dates))
seasonality = 1000 * np.sin(2 * np.pi * t / 365.25)
trend = t * 1.2
noise = np.random.normal(0, 450, len(dates))

withdrawals = 8000 + weekday_eff + month_eff + payday_eff + seasonality + trend + noise
withdrawals = np.maximum(withdrawals, 1000).round().astype(int)

df = pd.DataFrame({"date": dates, "cash_withdrawn": withdrawals})

out_path = data_dir / "atm_withdrawals.csv"
df.to_csv(out_path, index=False)

print(
    f"Generated {len(df)} rows ({df['date'].min().date()} to {df['date'].max().date()})"
)
print(f"Mean daily withdrawal: {df['cash_withdrawn'].mean():.2f}")
print(f"Saved to {out_path}")
