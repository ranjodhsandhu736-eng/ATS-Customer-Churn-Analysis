# ATS Customer Churn Analysis
## Data Preparation and Preprocessing Methodology

### 1. Introduction

This document describes the data preparation and preprocessing activities completed for the Customer Churn Analysis project for Advanced Telecommunications Solutions (ATS).

The objective was to inspect the customer dataset, prepare features for clustering analysis, and create separate training and testing datasets for predictive modelling.

Two separate preprocessing workflows were implemented: one for unsupervised customer clustering and another for predictive modelling.

### 2. Dataset Overview

The original dataset contains 7,043 customer records and 10 columns.

The columns include:

- Gender
- SeniorCitizen
- Dependents
- Tenure
- PhoneService
- MultipleLines
- InternetService
- Contract
- MonthlyCharges
- Churn

### 3. Data Quality Inspection

The dataset was inspected to identify missing values, duplicate records, data types and general distributions.

Inspection results:

| Inspection | Result |
|---|---:|
| Total records | 7,043 |
| Total columns | 10 |
| Missing values | 0 |
| Duplicate rows identified | 302 |

No missing values were identified in the original dataset.

A total of 302 duplicate rows were identified during inspection. These records were not automatically removed. Further investigation would be required to determine whether they represent duplicate customer records or legitimate repeated observations.

The original dataset was retained without automatically deleting these records.

### 4. Feature Preparation for Clustering

Eight features were selected for clustering analysis:

- SeniorCitizen
- Dependents
- Tenure
- PhoneService
- MultipleLines
- InternetService
- Contract
- MonthlyCharges

Categorical variables were converted into numerical columns using One-Hot Encoding.

StandardScaler was applied to the following numerical features:

- Tenure
- MonthlyCharges

The encoded categorical variables remained as binary numerical values.

The resulting clustering dataset contains:

- 7,043 customer records
- 14 numerical features

The Churn column was excluded from the clustering input features. It was retained separately for analysing churn behaviour within each customer cluster after model training.

### 5. Training and Testing Data Preparation

A separate dataset was prepared for predictive modelling.

The target variable was Churn, while the remaining customer attributes were used as input features.

The dataset was divided using an 80:20 training and testing split.

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 5,634 | 80% |
| Testing | 1,409 | 20% |
| Total | 7,043 | 100% |

The splitting configuration was:

- Test size: 20%
- Random state: 42
- Stratification: Churn

Stratification was used to maintain a similar distribution of churn and non-churn customers in both datasets.

### 6. Predictive Preprocessing Pipeline

A preprocessing pipeline was developed using Scikit-learn.

The pipeline applies the following transformations.

**Numerical features**

- Tenure
- MonthlyCharges
- StandardScaler was applied to standardise numerical features.

**Categorical features**

- Gender
- Dependents
- PhoneService
- MultipleLines
- InternetService
- Contract
- OneHotEncoder was applied.
- Unknown categories were handled using `handle_unknown='ignore'`.

**Binary feature**

- SeniorCitizen was passed through without additional transformation.

The preprocessing pipeline was fitted using the training data only. The fitted pipeline was then used to transform the testing data.

This approach prevents information from the testing dataset influencing the fitted preprocessing transformations and helps avoid data leakage.

Both transformed datasets contain 16 features.

### 7. Churn Distribution

The churn distribution was checked after splitting the dataset.

| Dataset | Total Records | Churn No | Churn Yes | Churn Percentage |
|---|---:|---:|---:|---:|
| Training | 5,634 | 4,139 | 1,495 | 26.54% |
| Testing | 1,409 | 1,035 | 374 | 26.54% |

The similar churn percentages indicate that stratification maintained the target distribution across both datasets.

### 8. Output Files

The following files were generated during data preparation.

**Processed_Data**

- `preprocessed_features.csv`
- `original_customer_data.csv`

**Train_Test_Sets**

- `X_train.csv`
- `X_test.csv`
- `y_train.csv`
- `y_test.csv`
- `train_test_summary.csv`

**Models**

- `preprocessing_pipeline.pkl`

The saved preprocessing pipeline can be loaded and reused to apply the same transformations to future customer data.

### 9. Separate Clustering and Predictive Workflows

Two separate preprocessing workflows were maintained.

**Clustering workflow**

The clustering workflow prepares the selected eight customer features for unsupervised customer segmentation.

Categorical features are encoded using One-Hot Encoding, while Tenure and MonthlyCharges are scaled using StandardScaler.

The complete dataset of 7,043 customer records was used for exploratory clustering analysis. The scaler was fitted on this complete clustering dataset.

**Predictive modelling workflow**

The predictive modelling workflow prepares customer attributes for churn prediction.

The dataset was divided into training and testing sets using an 80:20 split.

The preprocessing pipeline was fitted on the training data only and subsequently applied to the testing data.

These workflows have different purposes and should be considered separately when reviewing the project's preprocessing implementation.

### 10. Preprocessing Verification

A separate verification script was developed to check the correctness of the preprocessing workflow.

The verification process included:

- Recreating the original training and testing split.
- Loading the saved preprocessing pipeline.
- Transforming the original testing features.
- Comparing the newly transformed testing data with the saved testing dataset.
- Checking dataset dimensions and feature counts.
- Checking for missing and infinite values.
- Confirming alignment between testing features and target values.

The verification process completed successfully.

Results:

| Verification Check | Result |
|---|---|
| Original dataset dimensions | 7,043 × 10 |
| Saved testing features | 1,409 × 16 |
| Saved testing target | 1,409 × 1 |
| Pipeline transformation comparison | Passed |
| Missing or infinite values | None found |
| Feature and target alignment | Passed |

**Final verification result: ALL PREPROCESSING CHECKS PASSED!**

### 11. Conclusion

The data preparation process was completed successfully.

The original dataset was inspected, clustering features were prepared, and the predictive modelling dataset was divided into training and testing sets.

Categorical encoding and numerical scaling were implemented using Scikit-learn. The predictive preprocessing pipeline was fitted on training data and successfully applied to testing data.

The preprocessing pipeline was saved for reuse, and the verification script confirmed that the saved testing dataset matched the pipeline output.

The prepared datasets are available for the subsequent clustering and predictive modelling stages of the ATS project.