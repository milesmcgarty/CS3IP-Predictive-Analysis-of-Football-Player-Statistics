# Reads the merged master dataset, renames technical FBref column codes to human-readable names, selects the subset of columns used for modelling, and engineers the next-season target variables xG_Next and Go0als_Next by shifting each player's values forward by one season

# Input: data/fbref_big5_master_clean.csv
# Output: data/fbref_big5_final_model.csv

import pathlib
import pandas as pd


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "fbref_big5_master_clean.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "fbref_big5_final_model.csv"


# Mapping from snake_case FBref codes to readable modelling names
RENAME_COLS = {
    # basic info
    "season_end_year": "Season",
    "squad": "Team",
    "comp": "League",
    "player": "Player",
    "nation": "Nationality",
    "pos": "Position",
    "age": "Age",
    "born": "Birth_Year",
    "player_id": "Player_ID",
    "url": "Player_URL",

    # playing time
    "mp": "Matches_Played",
    "starts": "Starts",
    "min": "Minutes",
    "mins_per_90": "Minutes_per90",

    # goals / assists / expected stats
    "gls": "Goals",
    "ast": "Assists",
    "g_plus_a": "Goals_Plus_Assists",
    "g_minus_pk": "Goals_NoPen",
    "pk": "Pens_Scored",
    "pkatt": "Pens_Attempted",
    "xg": "xG",
    "npxg": "npxG",
    "xag": "xA",
    "xg_xag": "xG_xA",
    "npxg_xag": "npxG_plus_xA",

    # shooting
    "sh": "Shots",
    "sot": "Shots_OnTarget",
    "sot_pct": "Shots_OnTarget_Pct",
    "sh_per_90": "Shots_per90",
    "sot_per_90": "ShotsOnTarget_per90",
    "dist": "Avg_Shot_Distance",

    # passing
    "kp": "Key_Passes",
    "prog": "Progressive_Passes",

    # possession / carries
    "touches": "Touches",
    "touches_att_3rd": "Touches_Attacking3rd",
    "touches_att_pen_area": "Touches_PenArea",
    "carries": "Carries",
    "progressive_carries": "Progressive_Carries",
}


# Columns carried forward into the modelling dataset.
MODEL_COLS = [
    "Season", "Player", "Player_ID", "Team", "League", "Position",
    "Age", "Minutes",
    "Goals", "Assists", "Goals_NoPen", "Pens_Scored", "Pens_Attempted",
    "xG", "npxG", "xA", "npxG_plus_xA",
    "Shots", "Shots_OnTarget",
    "Key_Passes", "Progressive_Passes", "Progressive_Carries",
    "Touches_Attacking3rd", "Touches_PenArea",
]


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    #Apply the readable rename mapping to the master dataset
    df = df.copy()
    df.columns = (
        df.columns.str.lower()
        .str.replace(" ", "_")
        .str.replace("%", "pct")
    )
    df = df.rename(columns=RENAME_COLS)
    return df


def engineer_targets(df: pd.DataFrame) -> pd.DataFrame:
    
    # Engineer next-season target variables by shifting each player's values forward by one season. Drops rows with no following season (the final observation per player)

    df = df.copy()
    df = df.sort_values(["Player", "Season"])

    if "Goals" in df.columns:
        df["Goals_Next"] = df.groupby("Player")["Goals"].shift(-1)
    if "xG" in df.columns:
        df["xG_Next"] = df.groupby("Player")["xG"].shift(-1)

    # Drops rows with no next-season observation on the primary target
    df = df.dropna(subset=["xG_Next"])
    return df


def main():
    print(f"Loading master dataset from: {INPUT_PATH}")
    df = pd.read_csv(INPUT_PATH, low_memory=False)
    print(f"Loaded shape: {df.shape}")

    print("Renaming columns to human-readable names...")
    df = rename_columns(df)

    # Keep only columns that actually exist 
    existing = [c for c in MODEL_COLS if c in df.columns]
    missing = [c for c in MODEL_COLS if c not in df.columns]
    if missing:
        print(f"Note: the following expected columns were not found and are skipped: {missing}")

    df = df[existing].copy()

    print("Engineering next-season target variables (xG_Next, Goals_Next)...")
    df = engineer_targets(df)
    print(f"Final modelling shape: {df.shape}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved modelling dataset -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
