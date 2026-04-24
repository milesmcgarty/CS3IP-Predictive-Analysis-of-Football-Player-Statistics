
# EDA figures for the final report.
  # 1. xG and xG_Next distributions
  # 2. Year-on-year xG persistence scatter
  # 3. Feature distribution histograms (all modelling features + target)
  # 4. Feature correlation matrix heatmap

# All figures are saved as PNG files in the working directory, then moved to the graphs folder


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Loads and prepare data

players = pd.read_csv("data/fbref_FinalModel_no2017.csv")
players["Age"] = pd.to_numeric(players["Age"], errors="coerce")
players["Season"] = pd.to_numeric(players["Season"], errors="coerce")

# Aggregates to one row per player-season
agg = {
    "Age": "mean",
    "Minutes": "sum",
    "xG": "sum",
    "Shots": "sum",
    "xA": "sum",
    "Touches_PenArea": "sum",
}

players_ts = (
    players.groupby(["Player", "Season"], as_index=False)
           .agg(agg)
           .sort_values(["Player", "Season"])
)

players_ts["xG_Next"] = players_ts.groupby("Player")["xG"].shift(-1)


# xG and xG_Next distribution

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].hist(players_ts["xG"].dropna(), bins=40, color="steelblue", edgecolor="black")
axes[0].set_title("xG distribution")
axes[0].set_xlabel("xG")
axes[0].set_ylabel("Frequency")
axes[0].spines[["top", "right"]].set_visible(False)

axes[1].hist(players_ts["xG_Next"].dropna(), bins=40, color="darkorange", edgecolor="black")
axes[1].set_title("xG_Next distribution")
axes[1].set_xlabel("xG_Next")
axes[1].set_ylabel("Frequency")
axes[1].spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig("xg_distribution.png", dpi=200)
plt.close()


# Year-on-year xG persistence

df = players_ts.dropna(subset=["xG", "xG_Next"])

fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(df["xG"], df["xG_Next"], alpha=0.4, s=15, color="steelblue")

lim = max(df["xG"].max(), df["xG_Next"].max())
ax.plot([0, lim], [0, lim], "r--", label="y = x (perfect persistence)")

ax.set_xlabel("xG (season t)")
ax.set_ylabel("xG_Next (season t+1)")
ax.set_title("Year-on-year xG persistence")
ax.legend()
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig("xg_persistence.png", dpi=200)
plt.close()


# Feature distribution histograms

MODEL_FEATURES = ["Age", "Minutes", "xG", "Shots", "xA", "Touches_PenArea"]
TARGET = "xG_Next"

cols = [c for c in MODEL_FEATURES + [TARGET] if c in players_ts.columns]

players_ts[cols].hist(bins=30, figsize=(14, 10), color="steelblue", edgecolor="black")
plt.suptitle("Feature Distributions", y=1.00, fontsize=14)
plt.tight_layout()
plt.savefig("feature_distributions.png", dpi=200, bbox_inches="tight")
plt.close()


# Feature correlation matrix

corr = players_ts[cols].corr()

plt.figure(figsize=(9, 7))
sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    vmin=-1,
    vmax=1,
    center=0,
    square=True,
)
plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.savefig("correlation_matrix.png", dpi=200, bbox_inches="tight")
plt.close()


print("Saved figures:")
print("  xg_distribution.png")
print("  xg_persistence.png")
print("  feature_distributions.png")
print("  correlation_matrix.png")
