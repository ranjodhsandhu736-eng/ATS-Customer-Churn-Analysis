
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# --------------------------------------------------
# 1. SET PROJECT FOLDER PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    PROJECT_ROOT
    / "Data_Preparation"
    / "Processed_Data"
    / "preprocessed_features.csv"
)

VISUALIZATION_FOLDER = (
    PROJECT_ROOT
    / "Clustering_Analysis"
    / "Visualizations"
)

RESULTS_FOLDER = (
    PROJECT_ROOT
    / "Clustering_Analysis"
    / "Results"
)

VISUALIZATION_FOLDER.mkdir(parents=True, exist_ok=True)
RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD PREPROCESSED DATA
# --------------------------------------------------

print("\nLOADING PREPROCESSED CUSTOMER DATA")

X = pd.read_csv(DATA_FILE)

print("\nPREPROCESSED DATA PREVIEW")
print(X.head())

print("\nDATASET SIZE")
print(X.shape)


# --------------------------------------------------
# 3. ELBOW METHOD
# --------------------------------------------------

print("\nRUNNING ELBOW METHOD")

wcss = []

for k in range(1, 11):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X)

    wcss.append(kmeans.inertia_)

    print(f"K = {k}, WCSS = {kmeans.inertia_:.2f}")


# Save WCSS results
elbow_results = pd.DataFrame({
    "Number_of_Clusters": range(1, 11),
    "WCSS": wcss
})

elbow_results.to_csv(
    RESULTS_FOLDER / "elbow_method_results.csv",
    index=False
)


# Create Elbow graph
plt.figure(figsize=(8, 5))

plt.plot(
    range(1, 11),
    wcss,
    marker="o"
)

plt.title("Elbow Method for Optimal Number of Clusters")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Within-Cluster Sum of Squares (WCSS)")
plt.xticks(range(1, 11))
plt.grid(True)

plt.savefig(
    VISUALIZATION_FOLDER / "elbow_method.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# --------------------------------------------------
# 4. SILHOUETTE SCORE
# --------------------------------------------------

print("\nCALCULATING SILHOUETTE SCORES")

silhouette_results = []

for k in range(2, 9):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X)

    score = silhouette_score(
        X,
        labels,
        sample_size=2000,
        random_state=42
    )

    silhouette_results.append({
        "Number_of_Clusters": k,
        "Silhouette_Score": score
    })

    print(f"K = {k}, Silhouette Score = {score:.4f}")


# Save Silhouette results
silhouette_df = pd.DataFrame(silhouette_results)

silhouette_df.to_csv(
    RESULTS_FOLDER / "silhouette_results.csv",
    index=False
)


# --------------------------------------------------
# 5. DISPLAY BEST SILHOUETTE RESULT
# --------------------------------------------------

best_result = silhouette_df.loc[
    silhouette_df["Silhouette_Score"].idxmax()
]

print("\nBEST SILHOUETTE RESULT")

print(
    f"Best K = {int(best_result['Number_of_Clusters'])}"
)

print(
    f"Best Score = {best_result['Silhouette_Score']:.4f}"
)


print("\nCLUSTER ANALYSIS COMPLETED SUCCESSFULLY!")
