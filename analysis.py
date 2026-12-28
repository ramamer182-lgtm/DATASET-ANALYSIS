
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_csv("data/players_21.csv")

# Display the first five rows
print("First 5 rows:")
print(df.head())

# Display dataset shape
print("\nDataset Shape:")
print(df.shape)

# Display data types
print("\nData Types:")
print(df.dtypes)

# Check missing values
print("\nMissing Values:")
print(df.isna().sum())
# Basic statistical analysis
print("\nBasic Statistics:")
print(df.describe())

# Average player age
print("\nAverage Player Age:")
print(df["age"].mean())

# Highest player rating
print("\nHighest Overall Rating:")
print(df["overall"].max())

# Top 10 players by overall rating
print("\nTop 10 Players:")
top_players = df.nlargest(10, "overall")
print(top_players[["short_name", "age", "overall", "potential"]])
# NumPy Analysis

ages = df["age"].to_numpy()

print("\nNumPy Analysis:")

print("Average Age:", np.mean(ages))

print("Maximum Age:", np.max(ages))

print("Minimum Age:", np.min(ages))

print("Standard Deviation:", np.std(ages))

ratings = df["overall"].to_numpy()

print("\nOverall Rating Analysis:")

print("Average Rating:", np.mean(ratings))

print("Highest Rating:", np.max(ratings))

print("Lowest Rating:", np.min(ratings))
# Data Visualization

# 1. Distribution of Player Ages
plt.figure(figsize=(8, 5))
plt.hist(df["age"], bins=15)
plt.title("Distribution of Player Ages")
plt.xlabel("Age")
plt.ylabel("Number of Players")
plt.savefig("age_distribution.png")
plt.show()


# 2. Top 10 Players
top_10 = df.nlargest(10, "overall")

plt.figure(figsize=(10, 5))
plt.bar(top_10["short_name"], top_10["overall"])
plt.title("Top 10 Players by Overall Rating")
plt.xlabel("Player")
plt.ylabel("Overall Rating")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("top_10_players.png")
plt.show()
# Data Cleaning

# Check duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Remove duplicate rows
df = df.drop_duplicates()

# Check missing values
print("\nMissing Values After Cleaning:")
print(df.isna().sum().sum())

# Display cleaned dataset shape
print("\nCleaned Dataset Shape:")
print(df.shape)
# Display columns with missing values

missing_data = df.isna().sum()

missing_data = missing_data[missing_data > 0]

print("\nColumns With Missing Values:")
print(missing_data.sort_values(ascending=False))
# Advanced Data Cleaning

# Remove columns with completely missing values
df = df.dropna(axis=1, how="all")

# Remove columns with more than 80% missing values
missing_percentage = df.isna().mean() * 100

columns_to_drop = missing_percentage[
    missing_percentage > 80
].index

df = df.drop(columns=columns_to_drop)

print("\nDataset Shape After Cleaning:")
print(df.shape)

print("\nRemaining Missing Values:")
print(df.isna().sum().sum())

print("\nRemaining Columns:")
print(df.columns.tolist())
# Handle Remaining Missing Values

# Fill missing numerical values with median
numeric_columns = df.select_dtypes(include=np.number).columns

for column in numeric_columns:
    df[column] = df[column].fillna(df[column].median())

# Fill missing categorical values with Unknown
categorical_columns = df.select_dtypes(include="object").columns

for column in categorical_columns:
    df[column] = df[column].fillna("Unknown")

# Check missing values after handling
print("\nMissing Values After Handling:")
print(df.isna().sum().sum())

print("\nFinal Dataset Shape:")
print(df.shape)

# Pandas loc and iloc

# Select rows and specific columns using loc
print("\nUsing loc:")
loc_data = df.loc[0:4, ["short_name", "age", "overall"]]
print(loc_data)

# Select rows and columns using iloc
print("\nUsing iloc:")
iloc_data = df.iloc[0:5, 0:5]
print(iloc_data)

# Pandas Filtering

print("\nFiltered Players:")

filtered_players = df[
    (df["age"] >= 25) &
    (df["overall"] >= 85)
]

print(filtered_players[
    ["short_name", "age", "overall"]
])

# Create a New Column

print("\nPotential Difference:")

df["potential_difference"] = (
    df["potential"] - df["overall"]
)

print(df[
    ["short_name", "overall", "potential",
     "potential_difference"]
].head(10))
# Sort Values

print("\nTop 5 Players After Sorting:")

top_5_players = df.sort_values(
    by="overall",
    ascending=False
)

print(top_5_players[
    ["short_name", "age", "overall", "potential"]
].head(5))
# GroupBy Analysis

print("\nPlayers Analysis By Preferred Foot:")

foot_analysis = df.groupby("preferred_foot").agg(
    average_rating=("overall", "mean"),
    number_of_players=("sofifa_id", "count")
)

print(foot_analysis)

# NumPy Advanced Analysis

print("\nNumPy Advanced Analysis:")

ratings_array = df["overall"].to_numpy()

best_player_index = np.argmax(ratings_array)

best_player = df.iloc[best_player_index]

print("Best Player:", best_player["short_name"])
print("Highest Rating:", ratings_array[best_player_index])

# Players Classification Using NumPy

print("\nPlayers Classification:")

high_rated_players = np.where(ratings_array >= 85)

print("Number of High Rated Players:", len(high_rated_players[0]))

# NumPy Rating Normalization

print("\nNumPy Rating Normalization:")

ratings_array = df["overall"].to_numpy()

rating_mean = np.mean(ratings_array)
rating_std = np.std(ratings_array)

# NumPy uses ddof=0 by default, while Pandas std() uses ddof=1.
# We use NumPy's default population standard deviation here.

normalized_ratings = (ratings_array - rating_mean) / rating_std

# Add normalized ratings to the dataset
df["normalized_rating"] = normalized_ratings

print("Original Average Rating:", rating_mean)
print("Original Standard Deviation:", rating_std)

print("\nNormalized Ratings:")
print(df[["short_name", "overall", "normalized_rating"]].head(10))


# Save Cleaned Dataset

df.to_csv("data/players_21_cleaned.csv", index=False)

print("\nCleaned Dataset Saved Successfully!")

# GroupBy Summary by Club

print("\nPlayers Summary By Club:")

club_summary = df.groupby("club_name").agg(
    average_rating=("overall", "mean"),
    maximum_rating=("overall", "max")
)

print(club_summary.head(10))

# Create results folder
import os
os.makedirs("results", exist_ok=True)

# Save summary table
club_summary.to_csv(
    "results/summary.csv",
    encoding="utf-8-sig"
)
print("\nSummary Table Saved Successfully!")
# Calculate Z-score using NumPy
overall_mean = np.mean(df["overall"])
overall_std = np.std(df["overall"], ddof=1)

df["overall_zscore"] = (
    df["overall"] - overall_mean
) / overall_std

# Display first five values
print("\nFirst 5 Z-score values:")
print(df["overall_zscore"].head())