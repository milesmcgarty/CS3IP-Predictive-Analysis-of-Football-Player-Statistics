
# Applies final cleaning steps to the modelling dataset before it is consumed by the baseline, XGBoost, and LSTM model scripts. Specifically:
# - Drops the 2017 season (incomplete advanced metrics coverage on FBref)
# - Converts FBref's "years-days" age format to a single float value, filling any remaining missing ages with the column median.
# - Applies a minimum minutes filter to exclude players with negligible playing time, which produce unstable per-season statistics.

# Input:  data/fbref_big5_final_model.csv
# Output: data/fbref_FinalModel_no2017.csv

    

import pathlib
import numpy as np
import pandas as pd


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "fbref_big5_final_model.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "fbref_FinalModel_no2017.csv"

# Minimum minutes played to be retained
MIN_MINUTES = 90


def convert_age(age):

 #   FBref encodes age as 'years-days' (e.g. '25-120' = 25 years, 120 days).
 #   Converts to a single float

    if isinstance(age, str) and "-" in age:
        try:
            years, days = age.split("-")
            return float(years) + float(days) / 365
        except (ValueError, TypeError):
            return np.nan
    try:
        return float(age)
    except (ValueError, TypeError):
        return np.nan


def main():
    print(f"Loading modelling dataset from: {INPUT_PATH}")
    df = pd.read_csv(INPUT_PATH, low_memory=False)
    print(f"Initial shape: {df.shape}")

    # Drops 2017 season as incomplete metric coverage on FBref
    if "Season" in df.columns:
        before = len(df)
        df = df[df["Season"] != 2017].copy()
        print(f"Removed {before - len(df)} rows from the 2017 season.")

    # Converts age from years-days format to float
    if "Age" in df.columns:
        df["Age"] = df["Age"].apply(convert_age)
        df["Age"] = df["Age"].fillna(df["Age"].median())

    # Applys minimum minutes filter
    if "Minutes" in df.columns:
        before = len(df)
        df = df[df["Minutes"] >= MIN_MINUTES].copy()
        print(f"Removed {before - len(df)} rows below the {MIN_MINUTES}-minute threshold.")

    # Reports any remaining missing values for transparency
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) > 0:
        print("\nRemaining missing values by column:")
        print(missing)
    else:
        print("\nNo missing values remaining.")

    print(f"\nFinal cleaned shape: {df.shape}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved final cleaned dataset -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
