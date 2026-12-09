
# Customer Churn Analysis – ATS
## Clustering Analysis Methodology

### 1. Project Overview

The purpose of this analysis is to group telecommunications customers into meaningful segments using the K-Means clustering algorithm.

The analysis aims to identify customer groups with similar characteristics, understand their behaviour and examine churn patterns within each group.

### 2. Dataset Description

The original dataset contains 7,043 customer records and 10 columns.

The features selected for clustering were:

- SeniorCitizen
- Dependents
- tenure
- PhoneService
- MultipleLines
- InternetService
- Contract
- MonthlyCharges

The Churn column was excluded from model training to prevent target information from influencing the clustering process. It was used after clustering to examine churn rates within each segment.

### 3. Data Preprocessing

The dataset was inspected before clustering.

The inspection identified:

- Total customer records: 7,043
- Total original columns: 10
- Missing values: 0
- Duplicate rows: 302

Duplicate records were identified but were not automatically removed.

Categorical features were converted into numerical variables using one-hot encoding.

The resulting dataset contained 14 numerical features.

### 4. Feature Scaling

StandardScaler was applied to the following numerical features:

- tenure
- MonthlyCharges

Scaling was used to bring these numerical features onto a comparable scale before applying K-Means.

The encoded categorical variables remained as binary values (0 and 1).

### 5. Clustering Method

K-Means clustering was selected to group customers according to similarities in their selected features.

The model was configured with:

- Algorithm: K-Means
- Random state: 42
- Number of initialisations: 10
- Final exploratory cluster count: 4

### 6. Selecting the Number of Clusters

Two evaluation techniques were used.

#### 6.1 Elbow Method

The Elbow Method was applied using cluster counts from K=1 to K=10.

The Within-Cluster Sum of Squares (WCSS) was calculated for each value of K.

The WCSS decreased as the number of clusters increased. The curve did not show a perfectly sharp elbow, but K=4 was considered a reasonable candidate for further exploration.

#### 6.2 Silhouette Score

Silhouette Scores were calculated for K=2 to K=8.

The results were:

| K | Silhouette Score |
|---|---:|
| 2 | 0.1924 |
| 3 | 0.1790 |
| 4 | 0.1674 |
| 5 | 0.1673 |
| 6 | 0.1685 |
| 7 | 0.1709 |
| 8 | 0.1694 |

K=2 achieved the highest Silhouette Score of 0.1924.

However, K=4 was selected as an exploratory segmentation solution because it provided four customer groups for more detailed business interpretation.

The relatively low Silhouette Scores indicate that the customer groups have some overlap and are not strongly separated.

Therefore, K=4 should not be described as the statistically optimal solution.

### 7. Final K-Means Model

The final exploratory model was trained using four clusters.

The model was saved as:

Models/kmeans_model.pkl

Customer cluster assignments were saved as:

Results/customer_cluster_assignments.csv

The cluster profile was saved as:

Results/cluster_profile.csv

### 8. Customer Cluster Results

The four customer segments were identified as follows.

| Cluster | Customers | Average Tenure | Average Monthly Charges | Churn Rate |
|---|---:|---:|---:|---:|
| 0 | 1,716 | 10.41 | $32.23 | 24.36% |
| 1 | 1,170 | 54.35 | $34.67 | 4.79% |
| 2 | 1,927 | 58.65 | $93.29 | 15.46% |
| 3 | 2,230 | 15.03 | $80.93 | 49.19% |

### 9. Business Interpretation

#### Cluster 0 – Newer Customers with Lower Charges

These customers have an average tenure of approximately 10 months and average monthly charges of $32.23.

The churn rate is 24.36%.

The business could investigate onboarding experiences and early customer engagement.

#### Cluster 1 – Established Customers with Lower Charges

These customers have an average tenure of approximately 54 months and average monthly charges of $34.67.

The churn rate is 4.79%, the lowest among the four clusters.

This segment represents a group with relatively low observed churn.

#### Cluster 2 – Established Customers with Higher Charges

These customers have an average tenure of approximately 59 months and average monthly charges of $93.29.

The churn rate is 15.46%.

The business could investigate customer satisfaction and perceived service value.

#### Cluster 3 – Newer Customers with Higher Charges

These customers have an average tenure of approximately 15 months and average monthly charges of $80.93.

The churn rate is 49.19%, the highest among the four clusters.

This segment could be prioritised for further investigation and customer retention strategies.

These findings describe associations in the dataset and do not establish that tenure or monthly charges cause churn.

### 10. Model Verification

The saved K-Means model was loaded successfully using joblib.

The model generated cluster predictions for all 7,043 customer records.

The predicted assignments were compared with the previously saved assignments.

All 7,043 predictions matched the saved cluster assignments.

This confirmed that the saved model could be reloaded and reproduce the original clustering results.

### 11. Visualisations

The following visualisations were generated:

1. elbow_method.png – Elbow Method results.
2. customer_segments.png – Customer distribution across the four clusters.
3. churn_by_cluster.png – Churn rate comparison across the four clusters.

All visualisations are stored in the Visualizations folder.

### 12. Conclusion

The K-Means analysis identified four exploratory customer segments based on customer tenure, monthly charges and service characteristics.

Cluster 3 had the highest observed churn rate at 49.19%, while Cluster 1 had the lowest at 4.79%.

The findings provide useful customer segmentation insights that can support further investigation into customer retention.

The model was successfully saved, loaded and verified.

### 13. Outstanding Project Requirements

The Stage 2 data preparation requirement also specifies training and testing datasets.

A training/testing split has not yet been implemented or documented in this workflow. This requirement must be discussed and addressed with the project team before final submission.

The current preprocessing scaler was fitted using the complete dataset. Any agreed revised train/test workflow should document how scaling is fitted and applied without using test data to fit the scaler.
