
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_FILE = (
    PROJECT_ROOT / "Data_Preparation"
    / "Raw_Data" / "Dataset_ATS_v2.csv.xls"
)

PIPELINE_FILE = (
    PROJECT_ROOT / "Data_Preparation"
    / "Models" / "preprocessing_pipeline.pkl"
)

PROCESSED_TEST_FILE = (
    PROJECT_ROOT / "Data_Preparation"
    / "Train_Test_Sets" / "X_test.csv"
)

TARGET_TEST_FILE = (
    PROJECT_ROOT / "Data_Preparation"
    / "Train_Test_Sets" / "y_test.csv"
)

# ==========================================
# 2. LOAD FILES
# ==========================================

print("=" * 55)
print("PREPROCESSING VERIFICATION")
print("=" * 55)

df = pd.read_csv(RAW_FILE)
pipeline = joblib.load(PIPELINE_FILE)

X_saved = pd.read_csv(PROCESSED_TEST_FILE)
y_saved = pd.read_csv(TARGET_TEST_FILE)

print("\nOriginal dataset:", df.shape)
print("Saved processed test data:", X_saved.shape)
print("Saved test target:", y_saved.shape)

# ==========================================
# 3. RECREATE ORIGINAL TEST SPLIT
# ==========================================

X = df.drop(columns=["Churn"])
y = df["Churn"]

_, X_test_raw, _, y_test_raw = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ==========================================
# 4. TEST PIPELINE TRANSFORMATION
# ==========================================

print("\nAPPLYING PIPELINE TO ORIGINAL TEST DATA")

X_test_check = pipeline.transform(X_test_raw)

print("New transformed test shape:", X_test_check.shape)

# ==========================================
# 5. COMPARE SAVED AND NEW RESULTS
# ==========================================

print("\nCOMPARING TRANSFORMED DATA")

if X_test_check.shape != X_saved.shape:
    raise ValueError("Shape mismatch detected!")

if not np.allclose(
    X_test_check,
    X_saved.to_numpy(),
    rtol=1e-5,
    atol=1e-6
):
    raise ValueError("Saved test data does not match pipeline output!")

print("Saved test data matches pipeline output.")

# ==========================================
# 6. CHECK FEATURE NAMES
# ==========================================

feature_names = pipeline.get_feature_names_out()

print("\nNumber of output features:", len(feature_names))

if len(feature_names) != X_saved.shape[1]:
    raise ValueError("Feature count mismatch!")

# ==========================================
# 7. CHECK MISSING AND INFINITE VALUES
# ==========================================

if not np.isfinite(X_test_check).all():
    raise ValueError("Missing or infinite values detected!")

print("No missing or infinite values.")

# ==========================================
# 8. CHECK TARGET ALIGNMENT
# ==========================================

if len(X_saved) != len(y_saved):
    raise ValueError("Feature and target record counts differ!")

if not np.array_equal(
    y_test_raw.to_numpy(),
    y_saved["Churn"].to_numpy()
):
    raise ValueError("Testing target values do not match!")

print("Testing features and targets are aligned.")

# ==========================================
# 9. FINAL RESULT
# ==========================================

print("\n" + "=" * 55)
print("ALL PREPROCESSING CHECKS PASSED!")
print("=" * 55)
