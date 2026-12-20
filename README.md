# ATM Cash Demand Forecasting

A Python machine learning project that analyses historical ATM cash withdrawals and forecasts cash demand for the next 14 days.

The project demonstrates a basic time-series forecasting workflow, including synthetic data generation, exploratory data analysis, feature engineering, model training, chronological validation and recursive forecasting.

## Business Problem

ATM operators need to maintain an appropriate amount of cash in their machines.

Insufficient cash can result in customers being unable to withdraw money, leading to poor customer experience and potential lost revenue.

Excessive cash levels mean that capital is unnecessarily tied up and can increase cash handling, transportation and security costs.

The objective of this project is to demonstrate how historical withdrawal patterns and calendar information can support ATM cash demand forecasting.

## Project Objectives

- Generate and analyse historical daily ATM withdrawal data.
- Identify patterns related to weekdays, months and illustrative payday dates.
- Create time-series features using historical observations.
- Train a Random Forest regression model.
- Evaluate model performance using chronological testing.
- Compare model predictions against a weekly seasonal baseline.
- Validate the model using TimeSeriesSplit.
- Analyse feature importance.
- Generate a recursive 14-day forecast.

## Technologies

**Python**

Main programming language used to build the data processing and forecasting pipeline.

**Pandas**

Used for loading, cleaning, transforming and analysing time-series data.

**NumPy**

Used for numerical calculations, synthetic data generation and mathematical operations.

**Matplotlib**

Used to visualise historical withdrawals, model predictions and feature importance.

**Scikit-learn**

Used to train the Random Forest regression model, perform time-series cross-validation and calculate evaluation metrics.

## Project Structure

```text
atm-cash-demand-forecasting/
│
├── data/
│   ├── atm_withdrawals.csv
│   └── atm_features.csv
│
├── outputs/
│   ├── daily_withdrawals.png
│   ├── weekday_analysis.png
│   ├── test_predictions.png
│   ├── feature_importance.png
│   ├── atm_14_day_forecast.csv
│   └── atm_14_day_forecast.png
│
├── src/
│   ├── generate_data.py
│   ├── analyze_data.py
│   ├── prepare_features.py
│   ├── train_model.py
│   ├── validate_model.py
│   └── forecast_next_days.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Data

The project uses a reproducible synthetic dataset representing daily ATM cash withdrawals.

The dataset covers the period from 1 January 2023 to 31 December 2025.

It contains the following columns:

| Column | Description |
|---|---|
| date | Date of the observation |
| cash_withdrawn | Total daily cash withdrawals |

The synthetic data includes illustrative patterns:

- Different withdrawal levels across weekdays.
- Increased activity during selected months.
- Illustrative payday effects.
- Annual seasonality.
- A gradual upward trend.
- Random variation.

The dataset is generated using a fixed random seed to ensure reproducibility.

**Important:** The dataset is synthetic and does not represent actual ATM transaction records.

## Feature Engineering

The following features are created from historical observations:

| Feature | Description |
|---|---|
| day_of_week | Day of the week |
| day_of_month | Day of the month |
| month | Calendar month |
| is_weekend | Indicates whether the date falls on a weekend |
| is_payday | Illustrative payday indicator |
| lag_1 | Withdrawals from the previous day |
| lag_7 | Withdrawals from seven days earlier |
| rolling_mean_7 | Average withdrawals over the previous seven days |
| rolling_mean_28 | Average withdrawals over the previous 28 days |

Rolling averages use shifted historical values to prevent target leakage.

## Machine Learning Model

The project uses `RandomForestRegressor` from scikit-learn.

Random Forest is an ensemble learning method that combines multiple decision trees to predict a numerical value.

It is used here because it can model non-linear relationships between calendar features, historical withdrawals and the target variable.

The model uses:

- 200 estimators.
- Maximum tree depth of 12.
- Minimum of 3 samples per leaf.
- Fixed random state for reproducibility.

## Model Evaluation

The dataset is split chronologically.

The earlier observations are used for training, while the final 60 days are reserved for testing.

The model is evaluated using:

**MAE - Mean Absolute Error**

Measures the average absolute difference between actual and predicted withdrawals.

**RMSE - Root Mean Squared Error**

Penalises larger prediction errors more heavily than MAE.

The model is also compared against a weekly seasonal baseline using the withdrawal value from seven days earlier.

## Time-Series Cross-Validation

The project uses `TimeSeriesSplit` with five splits.

Unlike random cross-validation, this approach preserves chronological order. Each validation fold is evaluated using observations that occur after its training data.

This provides a better indication of how the model performs on later periods.

## Feature Importance

Random Forest feature importance is used to identify which input features contribute most to the model's predictions.

This helps explore whether historical withdrawal patterns or calendar information are particularly useful.

Feature importance indicates how the model uses its input features. It does not establish causal relationships.

## 14-Day Forecast

After model evaluation, a new model is trained using all available historical observations.

The project then generates a 14-day forecast using recursive forecasting.

For each future day:

1. The model predicts daily withdrawals.
2. The predicted value is added to the historical data.
3. New lag and rolling-average features are calculated.
4. The next day's prediction is generated.

This approach allows the model to forecast multiple future days without access to actual future withdrawals.

Prediction errors may accumulate over longer forecast horizons.

## Installation

Clone the repository:

```bash
git clone https://github.com/jackpoletek/atm-cash-demand-forecasting.git
cd atm-cash-demand-forecasting
```

Create a virtual environment:

```bash
py -3.12 -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

Run the scripts in the following order.

**1. Generate synthetic data**

```bash
python src/generate_data.py
```

**2. Perform exploratory data analysis**

```bash
python src/analyze_data.py
```

**3. Prepare machine learning features**

```bash
python src/prepare_features.py
```

**4. Train and evaluate the model**

```bash
python src/train_model.py
```

**5. Validate the model and inspect feature importance**

```bash
python src/validate_model.py
```

**6. Generate the 14-day forecast**

```bash
python src/forecast_next_days.py
```

Generated charts and forecast results are saved in the `outputs/` directory.

## Limitations and Future Improvements

This project is a learning and portfolio demonstration, not a production forecasting system.

Potential improvements include:

- Using real historical ATM transaction data.
- Forecasting individual ATMs rather than aggregated withdrawals.
- Including public holidays and regional events.
- Adding weather and other external variables.
- Comparing Random Forest with other forecasting approaches.
- Performing more extensive hyperparameter tuning.
- Evaluating forecast accuracy across multiple forecast horizons.
- Incorporating ATM cash capacity and replenishment constraints.
- Developing a cash replenishment optimisation component.

## Key Concepts Demonstrated

- Exploratory Data Analysis (EDA).
- Time-series feature engineering.
- Lag features and rolling averages.
- Prevention of target leakage.
- Random Forest regression.
- Chronological train/test split.
- Time-series cross-validation.
- Baseline model comparison.
- MAE and RMSE evaluation metrics.
- Feature importance.
- Recursive multi-step forecasting.
- Python project structure and reproducibility.

## Author

Jack Poletek

GitHub: https://github.com/jackpoletek
