import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# paths
base_dir = Path(__file__).resolve().parents[1]
data_path = base_dir / "data" / "atm_withdrawals.csv"
out_dir = base_dir / "outputs"
os.makedirs(out_dir, exist_ok=True)

df = pd.read_csv(data_path, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

# quick data checks
print(df.info())
print("\nFirst 5 rows:")
print(df.head())

print("\nSummary stats:")
print(df["cash_withdrawn"].describe())

print("\nNull values:")
print(df.isnull().sum())
print(f"Duplicate dates: {df['date'].duplicated().sum()}")

# average withdrawals by day of week
days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
df["weekday"] = df["date"].dt.dayofweek
weekday_avg = df.groupby("weekday")["cash_withdrawn"].mean().reindex(range(7))
weekday_avg.index = days

print("\nAvg withdrawals by weekday:")
print(weekday_avg.round(2))

# plot daily trend with 7-day rolling mean
df["rolling_7"] = df["cash_withdrawn"].rolling(7).mean()

plt.figure(figsize=(12, 5))
plt.plot(df["date"], df["cash_withdrawn"], alpha=0.35, label="Daily")
plt.plot(df["date"], df["rolling_7"], linewidth=2, label="7-day avg")

plt.title("Daily ATM Cash Withdrawals")
plt.xlabel("Date")
plt.ylabel("Cash Withdrawn")
plt.legend()
plt.tight_layout()
plt.savefig(out_dir / "daily_withdrawals.png")

# plot weekday averages
plt.figure(figsize=(9, 5))
weekday_avg.plot(kind="bar")

plt.title("Average ATM Withdrawals by Weekday")
plt.xlabel("Weekday")
plt.ylabel("Avg Cash Withdrawn")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(out_dir / "weekday_analysis.png")
