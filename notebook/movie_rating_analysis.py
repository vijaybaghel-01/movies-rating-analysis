import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use("ggplot")
# Load Dataset
df = pd.read_csv("dataset/movies.csv")

# First 5 Rows
print(df.head())

# Dataset Shape
print("\nRows and Columns:")
print(df.shape)
print("\nDataset Information:\n")
print(df.info())
print("\nMissing Values:\n")
print(df.isnull().sum())
print("\nStatistical Summary:\n")
print(df.describe(include="all"))
print("\nUnique Values:\n")
print(df.nunique())

# Fill missing values

print(df.isnull().sum())

# Fill Missing Values
for col in df.select_dtypes(include=np.number).columns:
    df[col] = df[col].fillna(df[col].median())

for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].fillna(df[col].mode()[0])

print(df.isnull().sum())
print("Duplicate Rows:", df.duplicated().sum())

df = df.drop_duplicates()

print("After Removing:", df.duplicated().sum())
plt.figure(figsize=(10,6))

sns.heatmap(df.corr(numeric_only=True),
            annot=True,
            cmap="coolwarm")

plt.title("Correlation Heatmap")
plt.savefig("images/heatmap.png")
plt.show()
plt.figure(figsize=(8,5))

sns.histplot(df["Rating"], bins=20, kde=True)

plt.title("Movie Rating Distribution")
plt.xlabel("Rating")

plt.savefig("images/rating_distribution.png")

plt.show()
top_movies = df.sort_values("Rating", ascending=False).head(10)

plt.figure(figsize=(10,6))

sns.barplot(
    data=top_movies,
    x="Rating",
    y="Title"
)

plt.title("Top 10 Highest Rated Movies")

plt.savefig("images/top10_movies.png")

plt.show()
plt.figure(figsize=(12,6))

df["Genre"].value_counts().head(10).plot(kind="bar")

plt.title("Top 10 Genres")

plt.xlabel("Genre")
plt.ylabel("Count")

plt.savefig("images/top_genres.png")

plt.show()
plt.figure(figsize=(8,5))

sns.scatterplot(
    data=df,
    x="Votes",
    y="Rating"
)

plt.title("Votes vs Rating")

plt.savefig("images/votes_vs_rating.png")

plt.show()
plt.figure(figsize=(12,6))

df["Year"].value_counts().sort_index().plot()

plt.title("Movies Released Per Year")

plt.xlabel("Year")
plt.ylabel("Number of Movies")

plt.savefig("images/year_analysis.png")

plt.show()
plt.figure(figsize=(8,5))

sns.boxplot(x=df["Runtime (Minutes)"])

plt.title("Runtime Distribution")

plt.savefig("images/runtime_boxplot.png")

plt.show()
plt.figure(figsize=(12,6))

df["Director"].value_counts().head(10).plot(kind="bar")

plt.title("Top Directors")

plt.savefig("images/top_directors.png")

plt.show()
df.to_csv("dataset/movies_cleaned.csv", index=False)

print("Cleaned Dataset Saved Successfully")