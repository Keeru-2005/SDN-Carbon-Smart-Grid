import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
actual_df = pd.read_csv("../data/processed/carbon_processed.csv")
pred_df = pd.read_csv("outputs/predictions.csv")

# Convert datetime
actual_df["Datetime (UTC)"] = pd.to_datetime(actual_df["Datetime (UTC)"])
pred_df["Datetime (UTC)"] = pd.to_datetime(pred_df["Datetime (UTC)"])

# Merge actual + predicted
df = pd.merge(actual_df, pred_df, on="Datetime (UTC)")

# Rename for convenience
df.rename(columns={
    "Carbon intensity gCO₂eq/kWh (direct)": "actual",
    "predicted_carbon": "predicted"
}, inplace=True)

# =========================
# 1️⃣ ACTUAL vs PREDICTED
# =========================
plt.figure(figsize=(12,5))
plt.plot(df["Datetime (UTC)"], df["actual"], label="Actual", linewidth=2)
plt.plot(df["Datetime (UTC)"], df["predicted"], label="Predicted", linestyle="--")

plt.title("Actual vs Predicted Carbon Intensity")
plt.xlabel("Time")
plt.ylabel("gCO₂/kWh")
plt.legend()
plt.grid()

plt.tight_layout()
plt.savefig("outputs/actual_vs_predicted.png", dpi=300)
plt.show()

# =========================
# 2️⃣ ERROR DISTRIBUTION
# =========================
df["error"] = df["actual"] - df["predicted"]

plt.figure(figsize=(8,5))
sns.histplot(df["error"], kde=True)

plt.title("Prediction Error Distribution")
plt.xlabel("Error")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig("outputs/error_distribution.png", dpi=300)
plt.show()

# =========================
# 3️⃣ SCATTER PLOT
# =========================
plt.figure(figsize=(6,6))
sns.scatterplot(x=df["actual"], y=df["predicted"])

# perfect prediction line
plt.plot(
    [df["actual"].min(), df["actual"].max()],
    [df["actual"].min(), df["actual"].max()],
    linestyle="--"
)

plt.title("Actual vs Predicted Scatter")
plt.xlabel("Actual")
plt.ylabel("Predicted")

plt.tight_layout()
plt.savefig("outputs/scatter_plot.png", dpi=300)
plt.show()