# ATS Customer Churn Analysis
## Data Preparation and Preprocessing Methodology

### 1. Introduction

This document describes the data preparation and preprocessing activities completed for the Customer Churn Analysis project for Advanced Telecommunications Solutions (ATS).

The objective was to inspect the customer dataset, prepare features for clustering analysis, and create a separate training and testing dataset for predictive modelling.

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
- Total records: 7,043
- Total columns: 10
- Missing values: 0
- Duplicate rows identified: 302

The duplicate rows were identified but not automatically removed. Further investigation would be required before deciding whether these records represent duplicate customers or legitimate repeated data.

### 4. Feature Preparation for Clustering

Eight features were selected for the clustering analysis:

- SeniorCitizen
- Dependents
- Tenure
- PhoneService
- MultipleLines
- InternetService
- Contract
- MonthlyCharges

Categorical variables were converted into numerical columns using one-hot encoding.

StandardScaler was applied to the Tenure and MonthlyCharges features to standardise their numerical scales.

The resulting clustering dataset contains 7,043 records and 14 features.

The Churn column was excluded from clustering input features and retained for later cluster profiling and interpretation.

### 5. Training and Testing Data Preparation

A separate dataset was prepared for predictive modelling.

The target variable was Churn, while the remaining customer attributes were used as input features.

The dataset was divided using an 80/20 training and testing split:
- Training records: 5,634
- Testing records: 1,409
- Random state: 42
- Stratification: Churn

Stratification was used to maintain a similar distribution of churn and non-churn customers in both datasets.

### 6. Predictive Preprocessing Pipeline

A preprocessing pipeline was created using Scikit-learn.

The pipeline applies the following transformations:

**Numerical features**
- Tenure
- MonthlyCharges
- StandardScaler was applied.

**Categorical features**
- Gender
- Dependents
- PhoneService
- MultipleLines
- InternetService
- Contract
- OneHotEncoder was applied.
- Unknown categories are handled using `handle_unknown='ignore'`.

**Binary feature**
- SeniorCitizen was passed through without additional transformation.

The preprocessing pipeline was fitted using the training data only. The fitted pipeline was then used to transform the testing data. This prevents information from the testing dataset influencing the fitted preprocessing transformations.

Both transformed datasets contain 16 features.

### 7. Churn Distribution

The churn distribution was checked after splitting the dataset.

| Dataset | Total Records | Churn No | Churn Yes | Churn Percentage |
|---|---:|---:|---:|---:|
| Training | 5,634 | 4,139 | 1,495 | 26.54% |
| Testing | 1,409 | 1,035 | 374 | 26.54% |

The similar churn percentages indicate that stratification maintained the target distribution across both datasets.

### 8. Output Files

The following files were generated:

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

The saved preprocessing pipeline can be reused to apply the same transformations to future customer data.

### 9. Separate Clustering and Predictive Workflows

Two separate preprocessing workflows were maintained.

The clustering workflow prepares the selected eight features for unsupervised customer segmentation.

The predictive modelling workflow uses the customer attributes to prepare training and testing datasets for churn prediction.

The predictive preprocessing pipeline is fitted on training data only. The clustering workflow uses the complete dataset for exploratory segmentation.

### 10. Conclusion

The data preparation process was completed successfully.

The original dataset was inspected, clustering features were prepared, and the predictive modelling dataset was divided into training and testing sets.

The preprocessing pipeline was saved for reuse. The prepared datasets can now be used in the subsequent clustering and predictive modelling stages of the ATS project.