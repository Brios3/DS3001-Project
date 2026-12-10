# Position by the Numbers: A Statistical Approach to NBA Classification

## DS 3001 Group Project

### Team
- Caroline Clippinger (mgu6bs)
- Malyeka Ali (sub6ap)
- Owen Kearney (uak4ux)
- Bryson Rios (cwb3ud)
- Olivia Sun (auz8ug)

## Project Overview

This project uses supervised machine learning methods to investigate how accurately traditional NBA positions can be predicted using player performance statistics. We aim to identify which statistical features are most strongly associated with different positions and evaluate the effectiveness of data-driven position classification.

## Research Question

Can traditional NBA player positions be predicted using statistical performance data, and how accurately can machine learning models distinguish between different positions?

## Goals

1. Explore the relationships between traditional NBA positions and measurable player statistics.
2. Identify which statistical features are most useful for predicting a player's position.
3. Develop and compare multinomial logistic regression and random forest classification models.
4. Evaluate model performance using accuracy, precision, recall, F1 scores, and confusion matrices.

## Planned Methodology

This project uses supervised machine learning classification to predict NBA players' traditional positions based on their statistical performance. Rather than grouping players into newly discovered archetypes, the models learn relationships between player statistics and their recorded positions to determine how accurately positions can be predicted. We use two classification approaches: multinomial logistic regression and random forest. Both models use player performance statistics as input features and traditional player position as the target variable.

Before modeling, player statistics are cleaned and aggregated across seasons to create a single statistical profile for each player. Features include shooting attempts, rebounds, blocks, personal fouls, assists, turnovers, steals, age, and minutes played per game. Several different feature combinations are evaluated to determine which statistics provide the most useful information for position prediction.

The first model uses multinomial logistic regression to classify players into their respective positions. Multiple feature combinations are compared using 10-fold cross-validation to evaluate their predictive performance. The analysis also compares shooting attempts against shooting percentages as potential predictors, as well as the inclusion of additional features such as age and minutes played per game. Different approaches to handling class imbalance, including class weighting, oversampling, and undersampling, are evaluated to improve predictions for less common positions.

The second model uses a random forest classifier to predict player positions. It uses the feature set selected through the logistic regression analysis. Model hyperparameters, including maximum tree depth, minimum samples per leaf, and the number of trees, are tuned using cross-validation. Different class imbalance techniques are also compared to improve the model's ability to identify minority position categories.

Both models are evaluated using an 80/20 training and testing split, with stratification to preserve the distribution of player positions. Performance is assessed using accuracy, precision, recall, F1 scores, and confusion matrices. The random forest model also provides feature importance measurements to identify which statistics contribute most to position predictions. By comparing these two approaches, the project aims to determine how effectively player statistics can distinguish between traditional NBA positions and identify which statistical features are most useful for classification.

## Key Assumptions

- Player statistics are a reasonable representation of the skills and playing tendencies associated with their traditional positions.
- Players with similar statistical profiles are more likely to share similar positions.
- The selected statistical features, including shooting, rebounding, playmaking, and defensive metrics, contain useful information for predicting player positions.
- Recorded player positions provide a sufficiently reliable target variable for training and evaluating classification models.
- Player statistics aggregated across seasons provide a representative profile of their overall playing style.

## Constraints

- This is a semester-long project, which limits the scope of the final product and the amount of time available for analysis.
- We are using multiple datasets, so we must ensure that values are matched to the same player and the same season across datasets.
- Differences in how statistics are recorded across datasets may limit which variables we can use.
- The available statistics may not capture every aspect of a player's playing style, such as coaching, team system, or role within a specific lineup.

## Repository Structure

```text
DS3001-Project/
├── README.md
├── data/
│   ├── README.md
|   ├── player_final_data.csv
|   ├── player_index.csv
|   ├── player_stats_traditional_po.csv
|   ├── player_stats_traditional_rs.csv
|   └── possessions.csv
├── notebooks/
│   ├── README.md
│   ├── Pre_Clean_EDA.ipynb
│   ├── Post_Clean_EDA_(1).ipynb
│   ├── data_clean.ipynb
│   └── merge_datasets.ipynb
├── analysis/
│   ├── README.md
|   ├── DS3001Project_FeatureSelection_and_MultinomialLogisticRegression.ipynb
|   └── DS3001Project_RandomForest.ipynb
```

## File Descriptions

### Data (data/)
- README.md: Documents the datasets used in the project, including their descriptions, sources, and intended uses.

### Notebooks and Data Processing (notebooks/)
- merge_datasets.ipynb: Imports and combines the original NBA datasets into a single merged dataset using player information and season statistics.
- data_clean.ipynb: Cleans and preprocesses the merged dataset, handles duplicate player records, combines regular-season and playoff statistics, calculates derived statistical features, and produces the final cleaned dataset.
- Pre_Clean_EDA.ipynb: Performs exploratory data analysis on the original merged dataset before cleaning. Used to examine the initial data and identify potential preprocessing concerns.
- Post_Clean_EDA_(1).ipynb: Performs exploratory data analysis on the cleaned dataset, examining statistical distributions and relationships between player performance variables.
- README.md: Provides documentation for the project's notebooks and data processing scripts.

### Analysis (analysis/)
- DS3001Project_FeatureSelection_and_MultinomialLogisticRegression.ipynb: Performs feature selection and implements a multinomial logistic regression model to classify NBA players into statistical archetypes.
- DS3001Project_RandomForest.ipynb: Implements a Random Forest classification model for player archetype classification and evaluates its performance.
- README.md: Provides documentation for the analysis notebooks and modeling process.

## Datasets

The project uses multiple NBA datasets containing traditional player statistics, positional information, and more. The original datasets and their sources are documented in data/README.md. The merged dataset (merged_player.csv) combines the original datasets and is used as the input for data cleaning. The final cleaned dataset (player_final_data.csv) contains processed player-season observations and derived statistical features for subsequent exploratory analysis and modeling. Due to file size limitations, some processed datasets may be stored externally rather than directly in the repository.


