
# Helper module for loading FBref Big 5 player statistics from local .rds files
# Data source: worldfootballR data repository (Harrison, 2020).

import pathlib
import pyreadr
import pandas as pd


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_BASE = PROJECT_ROOT / "data" / "worldfootballR_data-master" / "data"
FBREF_BIG5_DIR = DATA_BASE / "fb_big5_advanced_season_stats"


def _load_rds(rds_path: pathlib.Path) -> pd.DataFrame:
    #Loads a single .rds file and return it as a pandas DataFrame."
    if not rds_path.exists():
        raise FileNotFoundError(f"RDS file not found: {rds_path}")
    result = pyreadr.read_r(rds_path)
    return next(iter(result.values()))


def load_big5_player_standard() -> pd.DataFrame:
    return _load_rds(FBREF_BIG5_DIR / "big5_player_standard.rds")


def load_big5_player_shooting() -> pd.DataFrame:
    return _load_rds(FBREF_BIG5_DIR / "big5_player_shooting.rds")


def load_big5_player_passing() -> pd.DataFrame:
    return _load_rds(FBREF_BIG5_DIR / "big5_player_passing.rds")


def load_big5_player_possession() -> pd.DataFrame:
    return _load_rds(FBREF_BIG5_DIR / "big5_player_possession.rds")


def load_big5_player_playing_time() -> pd.DataFrame:
    return _load_rds(FBREF_BIG5_DIR / "big5_player_playing_time.rds")
