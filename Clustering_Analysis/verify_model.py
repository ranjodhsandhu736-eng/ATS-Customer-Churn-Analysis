
from pathlib import Path
import pandas as pd
import joblib
import numpy as np

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_FILE = (
    PROJECT_ROOT / "Clustering_Analysis"
    / "Models" / "kmeans_model.pkl"
)

FEATURE_FILE = (
    PROJECT_ROOT / "Data_Preparation"
    / "Processed_Data" / "preprocessed_features.csv"
)

ASSIGNMENT_FILE = (
    PROJECT_ROOT / "Clustering_Analysis"
    / "Results" / "customer_cluster_assignments.csv"
)

# ==========================================
# 2. CHECK FILES
# ==========================================

print("=" * 55)
print("K-MEANS MODEL VERIFICATION")
print("=" * 55)

for file in [MODEL_FILE, FEATURE_FILE, ASSIGNMENT_FILE]:
    if not file.exists():
        raise FileNotFoundError(f"File not found: {file}")

print("\nAll required files found.")

# ==========================================
# 3. LOAD MODEL AND DATA
# ==========================================

model = joblib.load(MODEL_FILE)
X = pd.read_csv(FEATURE_FILE)
saved_data = pd.read_csv(ASSIGNMENT_FILE)

print("\nMODEL DETAILS")
print("Model:", type(model).__name__)
print("Number of clusters:", model.n_clusters)
print("Features:", model.n_features_in_)

print("\nDATASET DETAILS")
print("Customer features:", X.shape)
print("Saved assignments:", saved_data.shape)

# ==========================================
# 4. CHECK INPUT DIMENSIONS
# ==========================================

if X.shape[1] != model.n_features_in_:
    raise ValueError("Model input feature count does not match dataset!")

if len(X) != len(saved_data):
    raise ValueError("Customer and assignment counts do not match!")

if "Cluster" not in saved_data.columns:
    raise ValueError("Cluster column missing from assignments!")

print("\nInput dimensions verified.")

# ==========================================
# 5. PREDICT CLUSTERS
# ==========================================

print("\nGENERATING CLUSTER PREDICTIONS")

predictions = model.predict(X)

print("Predictions completed.")
print("Total predictions:", len(predictions))

# ==========================================
# 6. COMPARE ASSIGNMENTS
# ==========================================

saved_clusters = saved_data["Cluster"].to_numpy()

matching = np.array_equal(predictions, saved_clusters)

print("\nCOMPARISON RESULTS")

if matching:
    print("SUCCESS: All predictions match saved assignments.")
else:
    raise ValueError("Cluster predictions do not match saved assignments!")

# ==========================================
# 7. CLUSTER DISTRIBUTION
# ==========================================

print("\nCUSTOMER DISTRIBUTION BY CLUSTER")

distribution = (
    pd.Series(predictions, name="Cluster")
    .value_counts()
    .sort_index()
)

summary = pd.DataFrame({
    "Customer_Count": distribution,
    "Percentage": distribution / len(predictions) * 100
})

print(summary.round(2))

# ==========================================
# 8. FINAL VERIFICATION
# ==========================================

if len(predictions) != len(X):
    raise ValueError("Not all customers received a cluster assignment!")

if set(np.unique(predictions)) != set(range(model.n_clusters)):
    raise ValueError("Unexpected cluster labels detected!")

print("\n" + "=" * 55)
print("ALL K-MEANS VERIFICATION CHECKS PASSED!")
print("=" * 55)
