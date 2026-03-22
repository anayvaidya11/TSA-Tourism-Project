import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# Load master dataset
df = pd.read_csv('../data/master_dataset.csv')

# ---- CORRELATION MATRIX ----
plt.figure(figsize=(10, 6))
corr = df[['RecreationVisitors', 'AvgGasPrice', 'AvgUnemployment',
           'AvgTemp', 'AvgPrecip', 'AvgTrendsScore']].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Matrix of Predictor Variables')
plt.tight_layout()
plt.savefig('../outputs/correlation_matrix.png', dpi=150)
plt.close()
print("Saved correlation matrix!")

# ---- ENCODE PARK NAME ----
le = LabelEncoder()
df['ParkEncoded'] = le.fit_transform(df['ParkName'])

features = ['ParkEncoded', 'AvgGasPrice', 'AvgUnemployment',
            'AvgTemp', 'AvgPrecip', 'AvgTrendsScore']
target = 'RecreationVisitors'

# ---- LEAVE-ONE-YEAR-OUT CROSS VALIDATION ----
print("\n--- Leave-One-Year-Out Cross Validation ---")
years = sorted(df['Year'].unique())
lr_r2s, rf_r2s = [], []
lr_maes, rf_maes = [], []

for year in years:
    train = df[df['Year'] != year]
    test = df[df['Year'] == year]

    X_train = train[features]
    y_train = train[target]
    X_test = test[features]
    y_test = test[target]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Linear Regression
    lr = LinearRegression()
    lr.fit(X_train_s, y_train)
    lr_pred = lr.predict(X_test_s)
    lr_r2s.append(r2_score(y_test, lr_pred))
    lr_maes.append(mean_absolute_error(y_test, lr_pred))

    # Random Forest
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train_s, y_train)
    rf_pred = rf.predict(X_test_s)
    rf_r2s.append(r2_score(y_test, rf_pred))
    rf_maes.append(mean_absolute_error(y_test, rf_pred))

print(
    f"Linear Regression  — Mean R²: {np.mean(lr_r2s):.3f}, Mean MAE: {np.mean(lr_maes):,.0f} visitors")
print(
    f"Random Forest      — Mean R²: {np.mean(rf_r2s):.3f}, Mean MAE: {np.mean(rf_maes):,.0f} visitors")

# ---- PLOT R² BY YEAR ----
plt.figure(figsize=(10, 5))
plt.plot(years, lr_r2s, marker='o',
         label='Linear Regression', color='steelblue')
plt.plot(years, rf_r2s, marker='s', label='Random Forest', color='coral')
plt.axhline(0, color='black', linestyle='--', linewidth=0.8)
plt.xlabel('Held-Out Year')
plt.ylabel('R² Score')
plt.title('Model Performance by Year (Leave-One-Year-Out)')
plt.legend()
plt.tight_layout()
plt.savefig('../outputs/r2_by_year.png', dpi=150)
plt.close()
print("Saved R² by year plot!")

# ---- FEATURE IMPORTANCE (full fit) ----
scaler_full = StandardScaler()
X_full = scaler_full.fit_transform(df[features])
y_full = df[target]

rf_full = RandomForestRegressor(n_estimators=100, random_state=42)
rf_full.fit(X_full, y_full)

importance = pd.DataFrame({
    'Feature': features,
    'Importance': rf_full.feature_importances_
}).sort_values('Importance', ascending=False)
print("\nFeature Importances:")
print(importance)

plt.figure(figsize=(8, 5))
sns.barplot(data=importance, x='Importance', y='Feature', palette='coolwarm')
plt.title('Random Forest Feature Importance')
plt.tight_layout()
plt.savefig('../outputs/feature_importance.png', dpi=150)
plt.close()
print("Saved feature importance plot!")

# ---- ACTUAL VS PREDICTED (full fit) ----
df['Predicted'] = rf_full.predict(X_full)
plt.figure(figsize=(8, 5))
plt.scatter(y_full, df['Predicted'], alpha=0.6, color='steelblue')
plt.plot([y_full.min(), y_full.max()], [
         y_full.min(), y_full.max()], 'r--', lw=2)
plt.xlabel('Actual Visitors')
plt.ylabel('Predicted Visitors')
plt.title('Actual vs Predicted Visitation (Random Forest)')
plt.tight_layout()
plt.savefig('../outputs/actual_vs_predicted.png', dpi=150)
plt.close()
print("Saved actual vs predicted plot!")
# ---- OVERTOURISM / UNDERVISITATION FORECAST ----
print("\n--- Forecasting 2025-2027 ---")

# Project future conditions (reasonable assumptions)
future_years = [2025, 2026, 2027]

# Use 2024 values as baseline, with slight trend adjustments
last = df[df['Year'] == 2024][features + ['ParkName']].copy()

forecasts = []

baseline = last.copy()
for i, year in enumerate(future_years):
    future = baseline.copy()
    future['Year'] = year
    # Compound adjustments year over year
    factor = i + 1
    future['AvgGasPrice'] = future['AvgGasPrice'] * (1.02 ** factor)
    future['AvgUnemployment'] = future['AvgUnemployment'] * (0.98 ** factor)
    future['AvgTemp'] = future['AvgTemp'] + (0.1 * factor)
    future['AvgTrendsScore'] = future['AvgTrendsScore'] * (1.05 ** factor)

    X_future = scaler_full.transform(future[features])
    future['PredictedVisitors'] = rf_full.predict(X_future)
    future['Year'] = year
    forecasts.append(future[['ParkName', 'Year', 'PredictedVisitors']])

forecast_df = pd.concat(forecasts)

# Add historical peak for comparison
historical_peak = df.groupby(
    'ParkName')['RecreationVisitors'].max().reset_index()
historical_peak.columns = ['ParkName', 'HistoricalPeak']

forecast_df = forecast_df.merge(historical_peak, on='ParkName')
forecast_df['PctOfPeak'] = (
    forecast_df['PredictedVisitors'] / forecast_df['HistoricalPeak']) * 100

# Flag overtourism vs undervisitation


def classify(pct):
    if pct >= 95:
        return 'Overtourism Risk'
    elif pct <= 80:
        return 'Undervisitation Risk'
    else:
        return 'Stable'


forecast_df['Status'] = forecast_df['PctOfPeak'].apply(classify)

print(forecast_df.sort_values('PctOfPeak', ascending=False))
forecast_df.to_csv('../outputs/forecast.csv', index=False)

# ---- PLOT FORECAST ----
fig, ax = plt.subplots(figsize=(12, 6))

colors = {'Overtourism Risk': 'red', 'Stable': 'steelblue',
          'Undervisitation Risk': 'orange'}

for status, group in forecast_df[forecast_df['Year'] == 2027].groupby('Status'):
    ax.barh(group['ParkName'], group['PredictedVisitors'],
            color=colors[status], label=status, alpha=0.8)

ax.set_xlabel('Predicted Visitors (2027)')
ax.set_title(
    '2027 Visitation Forecast by Park — Overtourism & Undervisitation Risk')
ax.legend()
plt.tight_layout()
plt.savefig('../outputs/forecast_2027.png', dpi=150)
plt.close()
print("\nSaved forecast chart!")

# ---- VISITATION TREND BY PARK ----
fig, axes = plt.subplots(2, 5, figsize=(18, 8))
axes = axes.flatten()

parks = df['ParkName'].unique()
for i, park in enumerate(parks):
    park_hist = df[df['ParkName'] == park]
    park_fore = forecast_df[forecast_df['ParkName'] == park]

    axes[i].plot(park_hist['Year'], park_hist['RecreationVisitors'],
                 'b-o', markersize=3, label='Actual')
    axes[i].plot(park_fore['Year'], park_fore['PredictedVisitors'],
                 'r--s', markersize=4, label='Forecast')
    axes[i].set_title(park, fontsize=8)
    axes[i].set_xlabel('Year', fontsize=7)
    axes[i].set_ylabel('Visitors', fontsize=7)
    axes[i].tick_params(labelsize=6)

axes[0].legend(fontsize=7)
plt.suptitle('Historical & Forecasted Visitation by Park', fontsize=13)
plt.tight_layout()
plt.savefig('../outputs/park_trends.png', dpi=150)
plt.close()
print("Saved park trends chart!")
