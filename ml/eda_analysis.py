import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller
from pandas.plotting import autocorrelation_plot

# Load data
df = pd.read_csv("../data/processed/carbon_processed.csv")

# Convert datetime
df["Datetime (UTC)"] = pd.to_datetime(df["Datetime (UTC)"])
df.set_index("Datetime (UTC)", inplace=True)

carbon = df["Carbon intensity gCO₂eq/kWh (direct)"]

# =========================
# 1️⃣ Time Series Plot
# =========================
plt.figure(figsize=(12,5))
plt.plot(carbon)
plt.title("Carbon Intensity Over Time")
plt.xlabel("Time")
plt.ylabel("gCO2/kWh")
plt.grid()
plt.show()

# =========================
# 2️⃣ Rolling Mean & Std
# =========================
rolling_mean = carbon.rolling(window=24).mean()
rolling_std = carbon.rolling(window=24).std()

plt.figure(figsize=(12,5))
plt.plot(carbon, label="Original")
plt.plot(rolling_mean, label="Rolling Mean (24h)")
plt.plot(rolling_std, label="Rolling Std (24h)")
plt.legend()
plt.title("Rolling Statistics")
plt.show()

# =========================
# 3️⃣ Distribution Plot
# =========================
plt.figure(figsize=(8,5))
sns.histplot(carbon, kde=True)
plt.title("Carbon Intensity Distribution")
plt.show()

# =========================
# 4️⃣ Correlation Heatmap
# =========================
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Feature Correlation")
plt.show()

# =========================
# 5️⃣ Autocorrelation
# =========================
plt.figure(figsize=(10,5))
autocorrelation_plot(carbon)
plt.title("Autocorrelation Plot")
plt.show()

# =========================
# 6️⃣ ADF Test (Stationarity)
# =========================
result = adfuller(carbon)

print("\nADF Test Results:")
print(f"ADF Statistic: {result[0]}")
print(f"p-value: {result[1]}")

if result[1] < 0.05:
    print("✅ Data is stationary")
else:
    print("❌ Data is NOT stationary")

# =========================
# 7️⃣ Differencing (if needed)
# =========================
carbon_diff = carbon.diff().dropna()

plt.figure(figsize=(12,5))
plt.plot(carbon_diff)
plt.title("Differenced Carbon Intensity")
plt.show()

# ADF after differencing
result_diff = adfuller(carbon_diff)

print("\nADF After Differencing:")
print(f"ADF Statistic: {result_diff[0]}")
print(f"p-value: {result_diff[1]}")

if result_diff[1] < 0.05:
    print("✅ Differenced data is stationary")
else:
    print("❌ Still not stationary")