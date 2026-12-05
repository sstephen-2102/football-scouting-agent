"""Frozen configuration for the AAI-501 scouting agent."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
OUTPUTS = PROJECT_ROOT / "outputs"


def repo_relative(path: Path | str) -> str:
    """Path as stored in artifacts: relative to the repo root so it works on any machine."""
    resolved = Path(path)
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)

KAGGLE_DATASET = "davidcariboo/player-scores"
SNAPSHOT_DATE = "2026-07-06"

BIG5_COMPETITION_IDS = ("GB1", "ES1", "IT1", "L1", "FR1")

# Member C shortlists (XI search, squad MIP, sensitivity) come from validation. The test
# split is opened once, in the final run; the bid policy evaluates on test, separately.
SHORTLIST_SPLIT = "val"

TRAIN_SEASONS = (2018, 2019, 2020, 2021, 2022)
VAL_SEASONS = (2023,)
TEST_SEASONS = (2024,)
HOLDOUT_DESCRIPTIVE_SEASONS = (2025,)

MIN_APPEARANCES = 10
RANDOM_STATE = 42
TARGET_VALUE_UPLIFT = 0.20

TEAM = {
    "member_a": "Arunava Banerjee",
    "member_b": "Binish Hamdani",
    "member_c": "Sanjay Varghese Stephen",
    "shared": "team",
}

# Rolling stats allowed inside the cluster *fit*. Never add a value column here.
CLUSTER_FEATURE_COLUMNS = (
    "minutes",
    "goals_per90",
    "assists_per90",
    "yellow_per90",
    "red_per90",
    "age",
    "height_in_cm",
)

FORBIDDEN_VALUE_COLUMNS = (
    "market_value_in_eur",
    "highest_market_value_in_eur",
)

XI_SLOTS = (
    "GK",
    "RB",
    "RCB",
    "LCB",
    "LB",
    "CDM",
    "CM",
    "CAM",
    "RW",
    "ST",
    "LW",
)

POSITION_MINIMA = {"GK": 1, "DEF": 4, "MID": 3, "FWD": 3}

APPEARANCE_SEQUENCE_FEATURES = (
    "minutes_played",
    "goals",
    "assists",
    "yellow_cards",
    "red_cards",
)
SEQUENCE_WINDOW = 10
# Seeds for the S1 window-check sweep (validation primary; same seeds on test as confirmation).
SEQUENCE_SEEDS = (0, 1, 2, 42, 123)

KAGGLE_TABLES = (
    "appearances",
    "club_games",
    "clubs",
    "competitions",
    "countries",
    "game_events",
    "game_lineups",
    "games",
    "national_teams",
    "player_valuations",
    "players",
    "transfers",
)
