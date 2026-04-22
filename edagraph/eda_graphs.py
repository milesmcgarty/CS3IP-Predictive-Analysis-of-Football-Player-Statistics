#  EDA figures for my report
# Generates two figures used in the final report:

import pandas as pd
import matplotlib.pyplot as plt


players = pd.read_csv("data/fbref_FinalModel_no2017.csv")
players["Age"]    = pd.to_numeric(players["Age"],    errors="coerce")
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


#  Year-on-year xG persistence 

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