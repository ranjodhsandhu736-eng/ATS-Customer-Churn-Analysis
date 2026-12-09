
from pathlib import Path

import pandas as pd
import joblib

from sklearn.cluster import KMeans


# --------------------------------------------------
# 1. SET PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    PROJECT_ROOT
    / "Data_Preparation"
    / "Processed_Data"
    / "preprocessed_features.csv"
)

ORIGINAL_DATA_FILE = (
    PROJECT_ROOT
    / "Data_Preparation"
    / "Processed_Data"
    / "original_customer_data.csv"
)

MODEL_FOLDER = PROJECT_ROOT / "Clustering_Analysis" / "Models"
RESULTS_FOLDER = PROJECT_ROOT / "Clustering_Analysis" / "Results"

MODEL_FOLDER.mkdir(parents=True, exist_ok=True)
RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\nLOADING PREPROCESSED DATA")

X = pd.read_csv(DATA_FILE)
original_data = pd.read_csv(ORIGINAL_DATA_FILE)

print("Feature dataset size:", X.shape)
print("Original dataset size:", original_data.shape)


# --------------------------------------------------
# 3. TRAIN FINAL K-MEANS MODEL
# --------------------------------------------------

print("\nTRAINING K-MEANS MODEL")

kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

labels = kmeans.fit_predict(X)

print("\nMODEL TRAINING COMPLETED")
print("Number of clusters:", kmeans.n_clusters)


# --------------------------------------------------
# 4. SAVE TRAINED MODEL
# --------------------------------------------------

model_path = MODEL_FOLDER / "kmeans_model.pkl"

joblib.dump(kmeans, model_path)

print("\nMODEL SAVED TO:")
print(model_path)


# --------------------------------------------------
# 5. ASSIGN CUSTOMER CLUSTERS
# --------------------------------------------------

clustered_data = original_data.copy()
clustered_data["Cluster"] = labels

cluster_file = RESULTS_FOLDER / "customer_cluster_assignments.csv"

clustered_data.to_csv(cluster_file, index=False)

print("\nCUSTOMER CLUSTER ASSIGNMENTS SAVED")


# --------------------------------------------------
# 6. DISPLAY CLUSTER SIZES
# --------------------------------------------------

print("\nCUSTOMER COUNT IN EACH CLUSTER")

print(
    clustered_data["Cluster"]
    .value_counts()
    .sort_index()
)


# --------------------------------------------------
# 7. CREATE CLUSTER PROFILE
# --------------------------------------------------

print("\nCUSTOMER CLUSTER PROFILE")

cluster_profile = clustered_data.groupby("Cluster").agg(
    Customer_Count=("Cluster", "count"),
    Average_Tenure=("tenure", "mean"),
    Average_Monthly_Charges=("MonthlyCharges", "mean"),
    Senior_Citizen_Proportion=("SeniorCitizen", "mean")
)

cluster_profile["Senior_Citizen_Percentage"] = (
    cluster_profile["Senior_Citizen_Proportion"] * 100
)

cluster_profile = cluster_profile.drop(
    columns=["Senior_Citizen_Proportion"]
)

print(cluster_profile.round(2))



# ==========================================
# 8. CALCULATE CHURN RATE BY CLUSTER
# ==========================================

churn_profile = pd.crosstab(
    clustered_data["Cluster"],
    clustered_data["Churn"]
)

cluster_profile["Churned_Customers"] = (
    churn_profile["Yes"]
)

cluster_profile["Retained_Customers"] = (
    churn_profile["No"]
)

cluster_profile["Churn_Percentage"] = (
    cluster_profile["Churned_Customers"]
    / cluster_profile["Customer_Count"]
) * 100

print("\nFINAL CLUSTER PROFILE")

print(cluster_profile.round(2))

# Save cluster profile
profile_file = RESULTS_FOLDER / "cluster_profile.csv"

cluster_profile.to_csv(profile_file)

print("\nCLUSTER PROFILE SAVED")
