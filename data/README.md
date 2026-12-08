# Dataset Explanations

This file contains the descriptions and sources (if relevant) for each of the datasets in the `data/` subdirectory.

## 1. `player_index.csv`

**Description:** Contains the position variable (target outcome) for multiple different NBA players that can be joined to other datasets by joining together the player's first and last name variables.

**Source:** [GitHub Link](https://github.com/Brescou/NBA-dataset-stats-player-team/blob/main/player/player_index.csv)

## 2. `player_stats_traditional_rs.csv`

**Description:** Contains traditional regular-season basketball statistics for NBA players during each game dating back to the 1996-97 season and up to the 2022-23 season. This 12846 x 67 file is the source of potential feature variables such as field goal metrics, assists, rebounds, and so on. 

**Source:** [GitHub Link](https://github.com/Brescou/NBA-dataset-stats-player-team/blob/main/player/player_stats_traditionnal_rs.csv)

## 3. `player_stats_traditional_rs.csv`

**Description:** Contains traditional play-off-season basketball statistics for NBA players during each game dating back to the 1996-97 season and up to the 2022-23 season. This 5435 x 67 is the source of potential feature variables such as field goal metrics, assists, rebounds, and so on. 

**Source:** [GitHub Link](https://github.com/Brescou/NBA-dataset-stats-player-team/blob/main/player/player_stats_traditional_po.csv)

## 4. `possessions.csv`

**Description:** Contains possession tracking data for NBA players by each season, but is limited to the 2014-15 through 2023-24 seasons. This 5309 x 22 is the source of potential feature variables such as touches, dribbles per touch, time of possession, and so on. 

**Source:** [GitHub Link](https://github.com/gabriel1200/site_Data/blob/master/possessions.csv)

## 5. `merged_player.csv` - Externally Stored

**Description:** A 13456 x 153 dataset created by `notebooks/merge_datasets.ipynb` that joins the values from datasets 1 through 4. Contains suffixes indicating the source file of different feature variables to reference for EDA alongside the intended target outcome from dataset 1, position. Due to its size, it could not be uploaded to GitHub, but can be found and downloaded at the Google Drive link below. 

**Source:** [Google Drive Link](https://drive.google.com/file/d/1F5bRYedpsjXPyp08FFMLgLFXukbMYVCn/view?usp=sharing)

## 6. `player_final_data.csv`

**Description:** A 11242 x 37 dataset created by `notebooks/data_clean.py` that cleans the data in `merged_player.csv` by removing certain unreliable data (i.e., possession tracking and certain seasons), combining play-off and regular-season statistics, and dropping variables that are not potential features. Maintains a column for individual players for each season, meaning that additional cleaning is needed to aggregate by player across seasons and recode redundant position labels, which was added to post-clean EDA and all modeling scripts. 

**Source:** N/A
