
#Loads the five Big 5 FBref player-season tables (standard, shooting, passing,
#possession, playing time) from worldfootballR's .rds dumps, standardises
#column names to snake_case, adds a stable player_id extracted from each
#player's FBref URL, and merges the tables into a single master dataset!

#   Inputs:    data/worldfootballR_data-master/data/fb_big5_advanced_season_stats/*.rds       
#   Output:   data/fbref_big5_master_clean.csv


import pathlib
import pandas as pd

from load_data_fbref import (
    load_big5_player_standard,
    load_big5_player_shooting,
    load_big5_player_passing,
    load_big5_player_possession,
    load_big5_player_playing_time,
)


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "data" / "fbref_big5_master_clean.csv"


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    #Standardises column names to lowercase
    df = df.copy()
    df.columns = (
        df.columns
        .str.lower()
        .str.replace(" ", "_")
        .str.replace("%", "pct")
        .str.replace("-", "_")
    )
    return df


def add_player_id(df: pd.DataFrame) -> pd.DataFrame:
    #Extracts a stable player_id from the FBref URL column
    df = df.copy()
    df["player_id"] = df["url"].str.extract(r"/players/([A-Za-z0-9]+)/")
    return df


def main():
    print("Loading FBref datasets...")
    std = add_player_id(clean_columns(load_big5_player_standard()))
    shot = add_player_id(clean_columns(load_big5_player_shooting()))
    pas = add_player_id(clean_columns(load_big5_player_passing()))
    poss = add_player_id(clean_columns(load_big5_player_possession()))
    ptime = add_player_id(clean_columns(load_big5_player_playing_time()))

    print("Loaded shapes:")
    print(f"  Standard:     {std.shape}")
    print(f"  Shooting:     {shot.shape}")
    print(f"  Passing:      {pas.shape}")
    print(f"  Possession:   {poss.shape}")
    print(f"  Playing Time: {ptime.shape}")

    # Merge keys, player_id uniquely identifies a player; the three others collects player-seasons where a player appeared for multiple clubs.
    merge_keys = ["player_id", "season_end_year", "squad", "comp"]

    print("\nMerging datasets...")
    df = std.merge(shot, on=merge_keys, how="left", suffixes=("", "_shot"))
    df = df.merge(pas, on=merge_keys, how="left", suffixes=("", "_pass"))
    df = df.merge(poss, on=merge_keys, how="left", suffixes=("", "_poss"))
    df = df.merge(ptime, on=merge_keys, how="left", suffixes=("", "_time"))

    print(f"Merged shape: {df.shape}")

    # Drops any duplicate rows on the merge key
    df = df.drop_duplicates(subset=merge_keys)

    # Removes rows without a player name 
    df = df[df["player"].notna()]

    df = df[df["season_end_year"] >= 2017]

    df = df.reset_index(drop=True)
    print(f"Final master shape: {df.shape}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved master dataset -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
