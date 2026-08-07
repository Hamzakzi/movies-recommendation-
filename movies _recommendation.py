import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# =====================================
# Load Dataset
# =====================================

movies = pd.read_csv("movies_recommendation_dataset.csv")

print("\nDataset Loaded Successfully\n")
print(movies.head())

print("\nDataset Shape :", movies.shape)

# =====================================
# Label Encoding
# =====================================

genre_encoder = LabelEncoder()
language_encoder = LabelEncoder()
age_encoder = LabelEncoder()

movies["Genre"] = genre_encoder.fit_transform(movies["Genre"])
movies["Language"] = language_encoder.fit_transform(movies["Language"])
movies["Age_Rating"] = age_encoder.fit_transform(movies["Age_Rating"])

# =====================================
# Features for Clustering
# =====================================

X = movies[
    [
        "Genre",
        "IMDb_Rating",
        "Duration_Min",
        "Release_Year",
        "Popularity",
        "Votes",
        "Language",
        "Age_Rating"
    ]
]

# =====================================
# Feature Scaling
# =====================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# =====================================
# Elbow Method
# =====================================

wcss = []

for i in range(1, 11):

    model = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    model.fit(X_scaled)

    wcss.append(model.inertia_)

plt.figure(figsize=(8,5))

plt.plot(range(1,11), wcss, marker="o")

plt.title("Elbow Method")

plt.xlabel("Number of Clusters")

plt.ylabel("WCSS")

plt.grid(True)

plt.show()

# =====================================
# Final Model
# =====================================

kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

movies["Cluster"] = kmeans.fit_predict(X_scaled)

print("\nClusters Created Successfully\n")

print(movies[["Movie_Name","Cluster"]].head(20))

# =====================================
# Cluster Centroids
# =====================================

centroids = pd.DataFrame(

    scaler.inverse_transform(kmeans.cluster_centers_),

    columns=X.columns

)

print("\nCluster Centroids\n")

print(centroids)

# =====================================
# Cluster Distribution
# =====================================

print("\nMovies in Each Cluster\n")

print(movies["Cluster"].value_counts())

# =====================================
# Scatter Plot
# =====================================

plt.figure(figsize=(10,6))

plt.scatter(

    movies["IMDb_Rating"],
    movies["Popularity"],
    c=movies["Cluster"],
    cmap="viridis",
    s=70

)

plt.scatter(

    centroids["IMDb_Rating"],
    centroids["Popularity"],
    marker="X",
    s=300,
    color="red",
    label="Centroids"

)

plt.xlabel("IMDb Rating")

plt.ylabel("Popularity")

plt.title("Movie Clusters")

plt.legend()

plt.grid(True)

plt.show()

# =====================================
# Save Clustered Dataset
# =====================================

movies.to_csv("clustered_movies.csv", index=False)

print("\nclustered_movies.csv Saved Successfully")

# =====================================
# Recommendation Function
# =====================================

def recommend(movie_name):

    movie = movies[
        movies["Movie_Name"].str.lower() == movie_name.lower()
    ]

    if movie.empty:
        print("\nMovie Not Found!")
        return

    cluster = movie.iloc[0]["Cluster"]

    print("\nSelected Movie :", movie.iloc[0]["Movie_Name"])
    print("Cluster :", cluster)

    recommendations = movies[
        (movies["Cluster"] == cluster)
        &
        (movies["Movie_Name"].str.lower() != movie_name.lower())
    ]

    recommendations = recommendations.sort_values(
        by=["IMDb_Rating","Popularity"],
        ascending=False
    )

    print("\nTop 10 Recommended Movies\n")

    print(
        recommendations[
            [
                "Movie_Name",
                "Genre",
                "IMDb_Rating",
                "Popularity",
                "Release_Year"
            ]
        ].head(10)
    )

# =====================================
# User Recommendation Loop
# =====================================

while True:

    print("\n====================================")

    movie_name = input("Enter Movie Name : ")

    recommend(movie_name)

    choice = input("\nSearch Again? (yes/no) : ")

    if choice.lower() != "yes":
        break

print("\nThank You")