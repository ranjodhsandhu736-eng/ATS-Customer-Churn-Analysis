
from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# ==================================================
# 1. PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_FILE = (
    PROJECT_ROOT
    / "Data_Preparation"
    / "Raw_Data"
    / "Dataset_ATS_v2.csv.xls"
)

PROCESSED_FOLDER = (
    PROJECT_ROOT / "Data_Preparation" / "Processed_Data"
)

SPLIT_FOLDER = (
    PROJECT_ROOT / "Data_Preparation" / "Train_Test_Sets"
)

MODEL_FOLDER = (
    PROJECT_ROOT / "Data_Preparation" / "Models"
)

DOCUMENTATION_FOLDER = (
    PROJECT_ROOT / "Data_Preparation" / "Documentation"
)

for folder in [
    PROCESSED_FOLDER,
    SPLIT_FOLDER,
    MODEL_FOLDER,
    DOCUMENTATION_FOLDER
]:
    folder.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. LOAD ORIGINAL DATASET
# ==================================================

print("\nLOADING CUSTOMER DATASET")

df = pd.read_csv(RAW_FILE)

print("\nDATASET SIZE")
print(df.shape)

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nDUPLICATE ROWS")
print(df.duplicated().sum())


# ==================================================
# 3. CREATE EXISTING CLUSTERING DATASET
# ==================================================

print("\nPREPARING CLUSTERING FEATURES")

clustering_features = [
    "SeniorCitizen",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "Contract",
    "MonthlyCharges"
]

X_cluster = df[clustering_features].copy()

categorical_cluster_columns = [
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "Contract"
]

X_cluster = pd.get_dummies(
    X_cluster,
    columns=categorical_cluster_columns,
    dtype=int
)

scaler = StandardScaler()

X_cluster[["tenure", "MonthlyCharges"]] = scaler.fit_transform(
    X_cluster[["tenure", "MonthlyCharges"]]
)

X_cluster.to_csv(
    PROCESSED_FOLDER / "preprocessed_features.csv",
    index=False
)

df.to_csv(
    PROCESSED_FOLDER / "original_customer_data.csv",
    index=False
)

print("Clustering dataset saved:", X_cluster.shape)


# ==================================================
# 4. PREPARE PREDICTIVE MODELLING FEATURES
# ==================================================

print("\nPREPARING PREDICTIVE MODELLING DATA")

target_column = "Churn"

X = df.drop(columns=[target_column]).copy()
y = df[target_column].copy()

categorical_columns = [
    "gender",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "Contract"
]

numerical_columns = [
    "tenure",
    "MonthlyCharges"
]

binary_columns = [
    "SeniorCitizen"
]


# ==================================================
# 5. SPLIT INTO TRAINING AND TESTING DATA
# ==================================================

print("\nSPLITTING DATASET")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# ==================================================
# 6. CREATE PREPROCESSING PIPELINE
# ==================================================

print("\nCREATING PREPROCESSING PIPELINE")

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            StandardScaler(),
            numerical_columns
        ),
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            categorical_columns
        ),
        (
            "binary",
            "passthrough",
            binary_columns
        )
    ]
)


# ==================================================
# 7. FIT ON TRAINING DATA ONLY
# ==================================================

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor)
    ]
)

print("\nFITTING PREPROCESSING PIPELINE")

X_train_processed = pipeline.fit_transform(X_train)

X_test_processed = pipeline.transform(X_test)

feature_names = (
    pipeline.named_steps["preprocessor"]
    .get_feature_names_out()
)

X_train_processed = pd.DataFrame(
    X_train_processed,
    columns=feature_names,
    index=X_train.index
)

X_test_processed = pd.DataFrame(
    X_test_processed,
    columns=feature_names,
    index=X_test.index
)

print("Training features:", X_train_processed.shape)
print("Testing features:", X_test_processed.shape)


# ==================================================
# 8. SAVE TRAINING AND TESTING DATASETS
# ==================================================

print("\nSAVING TRAINING AND TESTING DATA")

X_train_processed.to_csv(
    SPLIT_FOLDER / "X_train.csv",
    index=False
)

X_test_processed.to_csv(
    SPLIT_FOLDER / "X_test.csv",
    index=False
)

y_train.to_frame().to_csv(
    SPLIT_FOLDER / "y_train.csv",
    index=False
)

y_test.to_frame().to_csv(
    SPLIT_FOLDER / "y_test.csv",
    index=False
)


# ==================================================
# 9. SAVE PREPROCESSING PIPELINE
# ==================================================

pipeline_path = MODEL_FOLDER / "preprocessing_pipeline.pkl"

joblib.dump(pipeline, pipeline_path)

print("\nPREPROCESSING PIPELINE SAVED")
print(pipeline_path)


# ==================================================
# 10. DOCUMENT DATASET COMPOSITION
# ==================================================

print("\nTRAINING AND TESTING CHURN DISTRIBUTION")

train_distribution = y_train.value_counts(normalize=True) * 100
test_distribution = y_test.value_counts(normalize=True) * 100

summary = pd.DataFrame({
    "Dataset": ["Training", "Testing"],
    "Total_Records": [len(y_train), len(y_test)],
    "Churn_No": [
        (y_train == "No").sum(),
        (y_test == "No").sum()
    ],
    "Churn_Yes": [
        (y_train == "Yes").sum(),
        (y_test == "Yes").sum()
    ],
    "Churn_Percentage": [
        train_distribution.get("Yes", 0),
        test_distribution.get("Yes", 0)
    ]
})

print(summary)

summary.to_csv(
    SPLIT_FOLDER / "train_test_summary.csv",
    index=False
)


# ==================================================
# 11. COMPLETION
# ==================================================

print("\nDATA PREPARATION COMPLETED SUCCESSFULLY!")

print("Original dataset:", df.shape)
print("Clustering features:", X_cluster.shape)
print("Training features:", X_train_processed.shape)
print("Testing features:", X_test_processed.shape)
