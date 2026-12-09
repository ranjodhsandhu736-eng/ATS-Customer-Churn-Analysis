# import pandas as pd

# # Load the CSV dataset
# df = pd.read_csv(r"D:\churn\dataset\Dataset_ATS_v2.csv.xls")

# print("\nFIRST FIVE CUSTOMER RECORDS")
# print(df.head())

# print("\nDATASET SIZE")
# print(df.shape)

# print("\nCOLUMN NAMES")
# print(df.columns.tolist())

# print("\nDATA TYPES")
# print(df.dtypes)

# print("\nMISSING VALUES")
# print(df.isnull().sum())

# print("\nDUPLICATE ROWS")
# print(df.duplicated().sum())

# print("\nSTEP 1 COMPLETED SUCCESSFULLY!")




# # STEP 2: UNDERSTANDING THE DATASET

# print("\nCUSTOMER GENDER DISTRIBUTION")
# print(df["gender"].value_counts())

# print("\nCUSTOMER CONTRACT DISTRIBUTION")
# print(df["Contract"].value_counts())

# print("\nINTERNET SERVICE DISTRIBUTION")
# print(df["InternetService"].value_counts())

# print("\nCUSTOMER TENURE STATISTICS")
# print(df["tenure"].describe())

# print("\nMONTHLY CHARGES STATISTICS")
# print(df["MonthlyCharges"].describe())

# print("\nCHURN DISTRIBUTION")
# print(df["Churn"].value_counts())

# print("\nCHURN PERCENTAGE")
# print(df["Churn"].value_counts(normalize=True) * 100)

# # STEP 3: FEATURE SELECTION AND INSPECTION

# selected_features = [
#     "SeniorCitizen",
#     "Dependents",
#     "tenure",
#     "PhoneService",
#     "MultipleLines",
#     "InternetService",
#     "Contract",
#     "MonthlyCharges"
# ]

# print("\nSELECTED FEATURES")
# print(selected_features)

# print("\nUNIQUE VALUES IN EACH FEATURE")

# for column in selected_features:
#     print(f"\n{column}:")
#     print(df[column].unique())
    
    
# # STEP 4: DATA PREPARATION FOR K-MEANS

# from sklearn.preprocessing import StandardScaler

# # Create a separate copy using our selected features
# X = df[selected_features].copy()

# # Identify categorical columns
# categorical_columns = [
#     "Dependents",
#     "PhoneService",
#     "MultipleLines",
#     "InternetService",
#     "Contract"
# ]

# # Convert categorical values into numerical columns
# X = pd.get_dummies(
#     X,
#     columns=categorical_columns,
#     dtype=int
# )

# print("\nDATA AFTER ONE-HOT ENCODING")
# print(X.head())

# print("\nCOLUMNS AFTER ENCODING")
# print(X.columns.tolist())

# # Scale continuous numerical features
# numerical_columns = ["tenure", "MonthlyCharges"]

# scaler = StandardScaler()

# X[numerical_columns] = scaler.fit_transform(X[numerical_columns])

# print("\nDATA AFTER SCALING")
# print(X.head())

# print("\nFINAL DATASET SIZE")
# print(X.shape)

# print("\nCHECK FOR MISSING VALUES")
# print(X.isnull().sum().sum())

# print("\nSTEP 4 COMPLETED!")


# # STEP 5: ELBOW METHOD

# from sklearn.cluster import KMeans
# import matplotlib.pyplot as plt

# # Store the Within-Cluster Sum of Squares (WCSS)
# wcss = []

# # Test between 1 and 10 clusters
# for k in range(1, 11):

#     kmeans = KMeans(
#         n_clusters=k,
#         random_state=42,
#         n_init=10
#     )

#     kmeans.fit(X)

#     wcss.append(kmeans.inertia_)

#     print(f"Clusters: {k}, WCSS: {kmeans.inertia_:.2f}")

# # Plot the Elbow graph
# # plt.figure(figsize=(8, 5))

# # plt.plot(
# #     range(1, 11),
# #     wcss,
# #     marker="o"
# # )

# # plt.title("Elbow Method for Optimal Number of Clusters")
# # plt.xlabel("Number of Clusters (K)")
# # plt.ylabel("WCSS")
# # plt.xticks(range(1, 11))
# # plt.grid(True)

# # plt.show()


# # STEP 5.1: SILHOUETTE SCORE
# from sklearn.metrics import silhouette_score

# print("\nSILHOUETTE SCORE COMPARISON", flush=True)

# for k in range(2, 9):

#     print(f"Calculating K = {k}...", flush=True)

#     kmeans = KMeans(
#         n_clusters=k,
#         random_state=42,
#         n_init=10
#     )

#     labels = kmeans.fit_predict(X)

#     score = silhouette_score(
#         X,
#         labels,
#         sample_size=2000,
#         random_state=42
#     )

#     print(f"K = {k}, Silhouette Score = {score:.4f}", flush=True)

# print("\nSTEP 5.1 COMPLETED!", flush=True)


# # STEP 6: TRAIN K-MEANS MODELS

# from sklearn.cluster import KMeans

# # Train model with 2 clusters
# kmeans_2 = KMeans(
#     n_clusters=2,
#     random_state=42,
#     n_init=10
# )

# labels_2 = kmeans_2.fit_predict(X)

# # Train model with 4 clusters
# kmeans_4 = KMeans(
#     n_clusters=4,
#     random_state=42,
#     n_init=10
# )

# labels_4 = kmeans_4.fit_predict(X)

# # Display cluster sizes
# print("\nCUSTOMER DISTRIBUTION - 2 CLUSTERS")
# print(pd.Series(labels_2).value_counts().sort_index())

# print("\nCUSTOMER DISTRIBUTION - 4 CLUSTERS")
# print(pd.Series(labels_4).value_counts().sort_index())

# print("\nSTEP 6 COMPLETED!")

# # STEP 6.1: CUSTOMER CLUSTER ANALYSIS

# # Create a copy of the original dataset
# cluster_data = df.copy()

# # Add the cluster numbers
# cluster_data["Cluster"] = labels_4

# # Average customer characteristics
# print("\nAVERAGE CUSTOMER CHARACTERISTICS BY CLUSTER")

# profile = cluster_data.groupby("Cluster").agg({
#     "tenure": "mean",
#     "MonthlyCharges": "mean",
#     "SeniorCitizen": "mean"
# }).round(2)

# print(profile)

# # Contract distribution within each cluster
# print("\nCONTRACT DISTRIBUTION BY CLUSTER")

# contract_analysis = pd.crosstab(
#     cluster_data["Cluster"],
#     cluster_data["Contract"],
#     normalize="index"
# ) * 100

# print(contract_analysis.round(2))

# # Internet service distribution
# print("\nINTERNET SERVICE BY CLUSTER")

# internet_analysis = pd.crosstab(
#     cluster_data["Cluster"],
#     cluster_data["InternetService"],
#     normalize="index"
# ) * 100

# print(internet_analysis.round(2))

# # Churn rate within each cluster
# print("\nCHURN RATE BY CLUSTER")

# churn_analysis = pd.crosstab(
#     cluster_data["Cluster"],
#     cluster_data["Churn"],
#     normalize="index"
# ) * 100

# print(churn_analysis.round(2))

# print("\nCLUSTER ANALYSIS COMPLETED!")

# # STEP 8: CUSTOMER SEGMENTATION VISUALISATION

# import matplotlib.pyplot as plt

# # Graph 1: Customer segments by tenure and monthly charges

# plt.figure(figsize=(10, 6))

# for cluster in sorted(cluster_data["Cluster"].unique()):

#     cluster_points = cluster_data[
#         cluster_data["Cluster"] == cluster
#     ]

#     plt.scatter(
#         cluster_points["tenure"],
#         cluster_points["MonthlyCharges"],
#         label=f"Cluster {cluster}",
#         alpha=0.5
#     )

# plt.title("Customer Segmentation by Tenure and Monthly Charges")
# plt.xlabel("Customer Tenure (Months)")
# plt.ylabel("Monthly Charges ($)")
# plt.legend()
# plt.grid(True)
# plt.tight_layout()
# plt.savefig("customer_segments.png")
# plt.show()


# # Graph 2: Churn rate by customer cluster

# churn_rates = (
#     cluster_data.groupby("Cluster")["Churn"]
#     .apply(lambda x: (x == "Yes").mean() * 100)
# )

# plt.figure(figsize=(8, 5))

# churn_rates.plot(kind="bar")

# plt.title("Customer Churn Rate by Cluster")
# plt.xlabel("Customer Cluster")
# plt.ylabel("Churn Rate (%)")
# plt.xticks(rotation=0)
# plt.grid(axis="y")
# plt.tight_layout()
# plt.savefig("churn_by_cluster.png")
# plt.show()

# print("\nSTEP 8 COMPLETED!")