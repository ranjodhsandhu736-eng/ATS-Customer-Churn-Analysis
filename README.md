# Customer Churn Analysis – Advanced Telecommunications Solutions (ATS)

## 1. Project Overview

This project focuses on analysing customer churn for Advanced Telecommunications Solutions (ATS). The aim is to understand customer behaviour, identify customer segments and support business decisions that can improve customer retention.

The project uses Python and machine learning techniques to prepare customer data, perform customer segmentation using K-Means clustering and analyse churn patterns across different customer groups.

## 2. Project Objectives

- Prepare and clean the customer dataset for analysis.
- Handle missing values and duplicate records appropriately.
- Encode categorical variables and scale numerical features.
- Split the predictive dataset into training and testing sets.
- Apply the Elbow Method to investigate the optimal number of clusters.
- Use K-Means clustering to segment customers.
- Analyse customer characteristics and churn rates across clusters.
- Present findings through visualisations and documented insights.

## 3. Dataset Information

The project uses the ATS customer dataset.

**Original dataset details:**

| Description | Value |
|---|---:|
| Total customer records | 7,043 |
| Total original columns | 10 |
| Training records | 5,634 |
| Testing records | 1,409 |
| Clustering feature columns after encoding | 14 |
| Predictive feature columns after preprocessing | 16 |

The dataset contains customer information such as:

- Gender
- Senior Citizen status
- Dependents
- Tenure
- Phone Service
- Multiple Lines
- Internet Service
- Contract
- Monthly Charges
- Churn

## 4. Data Preparation

Data preparation was performed using Python and Pandas.

The main preprocessing activities included:

1. Loading the original customer dataset.
2. Inspecting missing values and duplicate records.
3. Preparing features for clustering.
4. Encoding categorical variables using One-Hot Encoding.
5. Scaling numerical features using StandardScaler.
6. Separating predictive features and the target variable.
7. Splitting predictive data into training and testing datasets.

The predictive dataset was divided using an 80:20 split, with stratification based on the churn target.

The preprocessing pipeline was fitted on the training data and then applied to the testing data to avoid data leakage.

**Note:** The clustering preprocessing workflow and predictive train/test preprocessing workflow are separate processes.

## 5. Clustering Analysis

K-Means clustering was used to group customers based on similarities in their characteristics.

### Features used for clustering

- SeniorCitizen
- Dependents
- Tenure
- PhoneService
- MultipleLines
- InternetService
- Contract
- MonthlyCharges

Categorical variables were encoded, and numerical variables were scaled before clustering.

### Selecting the number of clusters

The Elbow Method was applied to evaluate the Within-Cluster Sum of Squares (WCSS) for K values between 1 and 10.

Silhouette scores were also calculated for K values between 2 and 8.

The highest recorded silhouette score was:

- K = 2
- Silhouette score = 0.1924

The team selected K = 4 for more detailed customer segmentation and business interpretation. This choice provides four customer groups for further analysis, although K = 2 achieved the highest silhouette score.

### K-Means model configuration

- Algorithm: K-Means
- Number of clusters: 4
- Random state: 42
- Initialisations: 10

The trained model and customer cluster assignments were saved for verification and further analysis.

## 6. Customer Segmentation Results

The K-Means model divided the 7,043 customers into four clusters.

| Cluster | Customers | Average Tenure | Average Monthly Charges | Churn Rate |
|---|---:|---:|---:|---:|
| 0 | 1,716 | 10.41 months | $32.23 | 24.36% |
| 1 | 1,170 | 54.35 months | $34.67 | 4.79% |
| 2 | 1,927 | 58.65 months | $93.29 | 15.46% |
| 3 | 2,230 | 15.03 months | $80.93 | 49.19% |

### Cluster interpretation

**Cluster 0 – Short-tenure, lower-charge customers**

These customers have relatively short tenure and lower monthly charges. Their churn rate is 24.36%.

**Cluster 1 – Long-tenure, lower-charge customers**

These customers have longer tenure and lower monthly charges. They have the lowest churn rate at 4.79%.

**Cluster 2 – Long-tenure, higher-charge customers**

These customers have longer tenure and higher monthly charges. Their churn rate is 15.46%.

**Cluster 3 – Short-tenure, higher-charge customers**

These customers have relatively short tenure and higher monthly charges. Their churn rate is 49.19%, making this group a priority for customer retention analysis.

## 7. Key Findings

- Cluster 3 has the highest churn rate at 49.19%.
- Cluster 1 has the lowest churn rate at 4.79%.
- Customers with shorter tenure and higher monthly charges are concentrated in Cluster 3.
- Long-tenure customers in Cluster 1 demonstrate comparatively strong retention.
- Customer segmentation can help ATS identify groups that may benefit from targeted retention strategies.

## 8. Visualisations

The following visualisations are generated by the clustering analysis:

| Visualisation | Description |
|---|---|
| customer_segments.png | Displays customer groups using tenure and monthly charges. |
| churn_by_cluster.png | Compares churn percentages across the four clusters. |
| cluster_profile_comparison.png | Compares average tenure and monthly charges. |
| elbow_method.png | Shows WCSS values for different cluster counts. |

All visualisations are stored in the `Clustering_Analysis/Visualizations` folder.

## 9. Project Folder Structure

```text
D:\churn
│
├── Data_Preparation
│   ├── Raw_Data
│   ├── Processed_Data
│   ├── Train_Test_Sets
│   ├── Models
│   ├── Documentation
│   ├── data_preprocessing.py
│   └── verify_preprocessing.py
│
├── Clustering_Analysis
│   ├── Models
│   ├── Results
│   ├── Visualizations
│   ├── Documentation
│   ├── clustering.py
│   ├── train_kmeans.py
│   ├── verify_model.py
│   └── visualization.py
│
├── main.py
├── README.md
└── requirements.txt
```

## 10. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- VS Code
- Git and GitHub

## 11. Running the Project

Run the scripts from the project directory.

### Step 1 – Data preprocessing

```bash
python Data_Preparation/data_preprocessing.py
```

### Step 2 – Verify preprocessing

```bash
python Data_Preparation/verify_preprocessing.py
```

### Step 3 – Clustering evaluation

```bash
python Clustering_Analysis/clustering.py
```

### Step 4 – Train the K-Means model

```bash
python Clustering_Analysis/train_kmeans.py
```

### Step 5 – Verify the clustering model

```bash
python Clustering_Analysis/verify_model.py
```

### Step 6 – Generate visualisations

```bash
python Clustering_Analysis/visualization.py
```

Run the steps in order when starting with the original dataset.

## 12. Project Team

**Project:** Customer Churn Analysis for Advanced Telecommunications Solutions (ATS)

**Team:** Team 2

This repository contains the team's data preparation and clustering analysis work for the project.

---

*Customer Churn Analysis – Advanced Telecommunications Solutions (ATS)*