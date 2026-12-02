# This script cleans the dataset we obtained from the source and prepares it for modeling

from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(r"C:\Users\bryso\PycharmProjects\PythonProject\Stat 2120\Raw Data")
INPUT_FILE = DATA_DIR / "merged_player.csv"
OUTPUT_FILE = DATA_DIR / "player_final_data.csv"

KEY = ["NBA_ID", "SEASON"]
PFD_CUTOFF_YEAR = 2005
LOW_MINUTES_THRESHOLD = 120

df = pd.read_csv(INPUT_FILE, low_memory=False)

# Step 1: Clean player records, remove duplicates, and recover missing positions.

df["PLAYER_NAME"] = df["PLAYER_NAME"].astype("string").str.strip()
df["SEASON"] = df["SEASON"].astype("string").str.strip()
df["POSITION"] = df["POSITION"].astype("string").str.strip().replace("", pd.NA)

id_cols = ["PLAYER_ID_rs", "PLAYER_ID_po", "PLAYER_ID"]
ids = df[id_cols].apply(pd.to_numeric, errors="coerce")

if ids.nunique(axis=1).gt(1).any():
    raise ValueError("Conflicting NBA player IDs detected.")

df["NBA_ID"] = ids.bfill(axis=1).iloc[:, 0].astype("Int64")

if df["NBA_ID"].isna().any() or df["SEASON"].isna().any():
    raise ValueError("Missing player IDs or season information.")

# Resolve duplicate player-season records
duplicates = df[df.duplicated(KEY, keep=False)]

if not duplicates.empty:
    distinct_counts = duplicates.groupby(KEY).nunique().drop(columns="PLAYER_NAME")

    if distinct_counts["POSITION"].gt(1).any():
        raise ValueError("Conflicting position labels.")

    conflicts = distinct_counts.drop(columns="POSITION").sort_index(axis=1).gt(1).any()
    if conflicts.any():
        raise ValueError("Conflicting values found in " + str(conflicts.idxmax()) + ".")

df["_SOURCE_PRIORITY"] = df["GP_rs"].notna().astype(int) * 2 + df["GP_po"].notna().astype(int)
df = df.sort_values("_SOURCE_PRIORITY", ascending=False, kind="stable")
df = df.groupby(KEY, as_index=False, sort=False).first()
df = df.drop(columns="_SOURCE_PRIORITY")

# Recover missing positions from consistent historical labels
by_player = df.groupby("NBA_ID")["POSITION"]
position_lookup = by_player.first().where(by_player.nunique() == 1)
lookup_values = df["NBA_ID"].map(position_lookup)

df["POSITION_RECOVERED"] = df["POSITION"].isna() & lookup_values.notna()
df["POSITION"] = df["POSITION"].fillna(lookup_values)

numeric_cols = [stat + "_" + suffix for suffix in ["rs", "po"] for stat in ["GP", "MIN", "PF", "PFD"]]
df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")

has_negative = df[numeric_cols].lt(0).any()
if has_negative.any():
    raise ValueError("Negative values found in " + str(has_negative.idxmax()) + ".")

df["SEASON_START"] = pd.to_numeric(df["SEASON"].str[:4], errors="coerce")

if df["SEASON_START"].isna().any():
    raise ValueError("Invalid season labels detected.")

# Remove unreliable historical fouls-drawn values
df["PFD_UNRELIABLE_OLD_SEASON"] = df["SEASON_START"] < PFD_CUTOFF_YEAR
df.loc[df["PFD_UNRELIABLE_OLD_SEASON"], ["PFD_rs", "PFD_po"]] = np.nan

df["TOTAL_MINUTES_EST"] = df["GP_rs"].fillna(0) * df["MIN_rs"].fillna(0) + df["GP_po"].fillna(0) * df["MIN_po"].fillna(0)
df["HAS_TRADITIONAL_STATS"] = df["TOTAL_MINUTES_EST"] > 0
df["HAS_POSSESSION_STATS"] = pd.to_numeric(df["TOUCHES"], errors="coerce").notna()
df["LOW_MINUTES_SAMPLE"] = df["HAS_TRADITIONAL_STATS"] & df["TOTAL_MINUTES_EST"].lt(LOW_MINUTES_THRESHOLD)

df = df.sort_values(["SEASON", "NBA_ID"]).reset_index(drop=True)
df = df[df["POSITION"].notna() & df["HAS_TRADITIONAL_STATS"]].copy()

# Step 2: Combine regular-season and playoff stats and calculate per-12-minute statistics, percentages, and ratios.

required = ["NBA_ID", "PLAYER_NAME", "SEASON", "POSITION", "GP_rs", "GP_po", "MIN_rs", "MIN_po"]

if not set(required).issubset(df.columns):
    raise ValueError("Missing required columns.")

if df.duplicated(KEY).any():
    raise ValueError("Duplicate player-season rows found.")

if df["POSITION"].isna().any():
    raise ValueError("Missing player positions detected.")

for suffix in ["rs", "po"]:
    for stat in ["GP", "MIN"]:
        col = stat + "_" + suffix
        df[col] = pd.to_numeric(df[col], errors="coerce")

        if df[col].lt(0).any():
            raise ValueError("Negative values detected in " + col + ".")

    if (df["GP_" + suffix].gt(0) & df["MIN_" + suffix].isna()).any():
        raise ValueError("Missing minutes for " + suffix + " games.")

gp_rs = df["GP_rs"].fillna(0)
gp_po = df["GP_po"].fillna(0)
minutes_total = gp_rs * df["MIN_rs"].fillna(0) + gp_po * df["MIN_po"].fillna(0)
safe_minutes = minutes_total.replace(0, np.nan)

def to_num(col):
    return pd.to_numeric(df[col], errors="coerce")

def has_data(rs, po):
    return (gp_rs.eq(0) | rs.notna()) & (gp_po.eq(0) | po.notna())

def per12(total):
    return total / safe_minutes * 12

def safe_ratio(numerator, denominator):
    return numerator / denominator.replace(0, np.nan)

cleaned = df[["NBA_ID", "PLAYER_NAME", "SEASON", "POSITION"]].copy()
cleaned["AGE"] = to_num("AGE_rs").combine_first(to_num("AGE_po"))
cleaned["GP_RS"] = gp_rs
cleaned["GP_PO"] = gp_po
cleaned["GP_TOTAL"] = gp_rs + gp_po
cleaned["MIN_TOTAL_APPROX"] = minutes_total
cleaned["MIN_PER_GAME"] = safe_ratio(minutes_total, cleaned["GP_TOTAL"])
cleaned["LOW_MINUTES_SAMPLE"] = minutes_total < LOW_MINUTES_THRESHOLD
cleaned["SEASON_START"] = pd.to_numeric(df["SEASON"].str[:4], errors="coerce")
cleaned["PFD_UNRELIABLE_OLD_SEASON"] = cleaned["SEASON_START"] < PFD_CUTOFF_YEAR

# Combine regular-season and playoff statistics per 12 minutes
stats = ["PTS", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "REB", "AST", "TOV", "STL", "BLK", "BLKA", "PF", "PFD"]
totals = {}

for stat in stats:
    rs = to_num(stat + "_rs")
    po = to_num(stat + "_po")

    if rs.lt(0).any() or po.lt(0).any():
        raise ValueError("Negative values detected for " + stat + ".")

    total = (rs.fillna(0) * gp_rs + po.fillna(0) * gp_po).where(has_data(rs, po))

    if stat == "PFD":
        total = total.mask(cleaned["PFD_UNRELIABLE_OLD_SEASON"])

    totals[stat] = total
    cleaned[stat + "_PER12"] = per12(total)

# Calculate shooting statistics and performance ratios
fg2a = totals["FGA"] - totals["FG3A"]
fg2m = totals["FGM"] - totals["FG3M"]

cleaned["FG2A_PER12"] = per12(fg2a.where(fg2a.ge(0)))
cleaned["FG2M_PER12"] = per12(fg2m.where(fg2m.ge(0)))
cleaned["FG_PCT"] = safe_ratio(totals["FGM"], totals["FGA"])
cleaned["FG2_PCT"] = safe_ratio(fg2m, fg2a)
cleaned["FG3_PCT"] = safe_ratio(totals["FG3M"], totals["FG3A"])
cleaned["FT_PCT"] = safe_ratio(totals["FTM"], totals["FTA"])
cleaned["EFG_PCT"] = safe_ratio(totals["FGM"] + 0.5 * totals["FG3M"], totals["FGA"])
cleaned["THREE_POINT_ATTEMPT_SHARE"] = safe_ratio(totals["FG3A"], totals["FGA"])
cleaned["FREE_THROW_ATTEMPT_RATE"] = safe_ratio(totals["FTA"], totals["FGA"])
cleaned["AST_TO_TOV"] = safe_ratio(totals["AST"], totals["TOV"])
cleaned["OREB_SHARE"] = safe_ratio(totals["OREB"], totals["REB"])

percentage_columns = ["FG_PCT", "FG2_PCT", "FG3_PCT", "FT_PCT", "EFG_PCT", "THREE_POINT_ATTEMPT_SHARE", "OREB_SHARE"]

for col in percentage_columns:
    cleaned[col] = cleaned[col].where(cleaned[col].between(0, 1) | cleaned[col].isna())

for stat in ["DD2", "TD3"]:
    rs = to_num(stat + "_rs")
    po = to_num(stat + "_po")
    total = (rs.fillna(0) + po.fillna(0)).where(has_data(rs, po))
    cleaned[stat + "_PER_GAME"] = safe_ratio(total, cleaned["GP_TOTAL"])

df = cleaned.sort_values(["SEASON", "NBA_ID"]).reset_index(drop=True)

# Step 3: Check for invalid statistics, flag outliers, and remove observations with fewer than 120 total minutes.

if df.duplicated(KEY).any():
    raise ValueError("Duplicate player-season observations detected.")

if df["POSITION"].isna().any():
    raise ValueError("Missing player positions detected.")

stat_columns = [col for col in df.columns if col.endswith("_PER12")]

if (df[stat_columns] < 0).any().any():
    raise ValueError("Negative player statistics detected.")

if np.isinf(df[stat_columns].to_numpy()).any():
    raise ValueError("Infinite player statistics detected.")

for col in percentage_columns:
    if not df[col].dropna().between(0, 1).all():
        raise ValueError("Invalid percentage in " + col + ".")

# Flag statistical inconsistencies
shot_pairs = [("FGM_PER12", "FGA_PER12"), ("FG3M_PER12", "FG3A_PER12"), ("FG2M_PER12", "FG2A_PER12"), ("FTM_PER12", "FTA_PER12")]

df["SHOT_INCONSISTENCY_FLAG"] = False

for made, attempted in shot_pairs:
    df["SHOT_INCONSISTENCY_FLAG"] |= (df[made] > df[attempted] + 0.01).fillna(False)

df["REBOUND_DISCREPANCY_FLAG"] = (df["OREB_PER12"] + df["DREB_PER12"] - df["REB_PER12"]).abs() > 0.20
df["LOW_MINUTES_SAMPLE"] = df["MIN_TOTAL_APPROX"] < LOW_MINUTES_THRESHOLD

reference = df[df["MIN_TOTAL_APPROX"] >= LOW_MINUTES_THRESHOLD]
df["EXTREME_PER12_FLAG"] = False

for col in stat_columns:
    upper = reference[col].quantile(0.999)
    df["EXTREME_PER12_FLAG"] |= (df[col] > upper).fillna(False)

df["MISSING_STAT_COUNT"] = df[stat_columns + percentage_columns].loc[:, lambda x: ~x.columns.duplicated()].isna().sum(axis=1)

# Remove observations with fewer than 120 total minutes
df = df[~df["LOW_MINUTES_SAMPLE"]].copy()

# Step 4: Select the columns needed for modeling and save the final cleaned dataset.

identifiers = ["NBA_ID", "PLAYER_NAME", "SEASON", "POSITION"]

features = [
    "AGE", "MIN_PER_GAME", "GP_TOTAL",
    "PTS_PER12", "FGM_PER12", "FGA_PER12",
    "FG2M_PER12", "FG2A_PER12", "FG3M_PER12", "FG3A_PER12",
    "FTM_PER12", "FTA_PER12", "OREB_PER12", "DREB_PER12", "REB_PER12",
    "AST_PER12", "TOV_PER12", "STL_PER12", "BLK_PER12",
    "BLKA_PER12", "PF_PER12", "PFD_PER12",
    "FG_PCT", "FG2_PCT", "FG3_PCT", "FT_PCT", "EFG_PCT",
    "THREE_POINT_ATTEMPT_SHARE", "FREE_THROW_ATTEMPT_RATE",
    "AST_TO_TOV", "OREB_SHARE", "DD2_PER_GAME", "TD3_PER_GAME"
]

required_columns = identifiers + features
missing = sorted(set(required_columns) - set(df.columns))

if missing:
    raise ValueError("Missing columns: " + str(missing))

if df[identifiers].isna().any().any():
    raise ValueError("Missing player identifiers or positions found.")

if df.duplicated(KEY).any():
    raise ValueError("Duplicate player-season records found.")

final_data = df[required_columns].copy()
numeric_data = final_data[features].apply(pd.to_numeric, errors="coerce")
invalid = (final_data[features].notna() & numeric_data.isna()).any()

if invalid.any():
    raise ValueError("Non-numeric values found in: " + str(invalid[invalid].index.tolist()))

final_data[features] = numeric_data

if np.isinf(final_data[features].to_numpy(dtype=float)).any():
    raise ValueError("Infinite predictor values found.")

final_data = final_data.sort_values(["SEASON", "NBA_ID"]).reset_index(drop=True)
final_data.to_csv(OUTPUT_FILE, index=False)

print("Player data cleaning finished.")
