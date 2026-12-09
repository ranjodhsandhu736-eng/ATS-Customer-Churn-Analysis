
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "Results" / "customer_cluster_assignments.csv"
OUTPUT_DIR = BASE_DIR / "Visualizations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("LOADING CUSTOMER CLUSTER DATA")

df = pd.read_csv(INPUT_FILE)

required_columns = ["tenure", "MonthlyCharges", "Cluster", "Churn"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Required column missing: {column}")

print("Dataset shape:", df.shape)

# Consistent cluster order and colours
clusters = sorted(df["Cluster"].unique())
palette = sns.color_palette("viridis", n_colors=len(clusters))

# --------------------------------------------------
# 1. CUSTOMER SEGMENTATION SCATTER PLOT
# --------------------------------------------------

print("CREATING CUSTOMER SEGMENT VISUALISATION")

plt.figure(figsize=(13, 8))

sns.scatterplot(
    data=df,
    x="tenure",
    y="MonthlyCharges",
    hue="Cluster",
    hue_order=clusters,
    palette=palette,
    alpha=0.45,
    s=25
)

# Calculate and display cluster centres
centres = df.groupby("Cluster")[
    ["tenure", "MonthlyCharges"]
].mean()

plt.scatter(
    centres["tenure"],
    centres["MonthlyCharges"],
    marker="X",
    s=220,
    color="red",
    edgecolor="black",
    linewidth=1.2,
    label="Cluster Centre",
    zorder=5
)

plt.title("Customer Segmentation Using K-Means", fontsize=16)
plt.xlabel("Customer Tenure (Months)", fontsize=12)
plt.ylabel("Monthly Charges ($)", fontsize=12)

plt.legend(
    title="Customer Cluster",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "customer_segments.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 2. CHURN RATE BY CLUSTER
# --------------------------------------------------

print("CREATING CHURN RATE VISUALISATION")

# Calculate churn percentage for each cluster
churn_data = df.groupby("Cluster").agg(
    Customer_Count=("Churn", "size"),
    Churn_Rate=("Churn", lambda x: (
        x.astype(str).str.strip().str.lower().isin(
            ["yes", "1", "true"]
        ).mean() * 100
    ))
).reset_index()

plt.figure(figsize=(11, 7))

ax = sns.barplot(
    data=churn_data,
    x="Cluster",
    y="Churn_Rate",
    hue="Cluster",
    order=clusters,
    palette=palette,
    legend=False
)

# Add percentage and customer count above each bar
for i, row in churn_data.iterrows():
    ax.text(
        i,
        row["Churn_Rate"] + 1,
        f'{row["Churn_Rate"]:.2f}%\nn={int(row["Customer_Count"])}',
        ha="center",
        va="bottom",
        fontsize=11
    )

plt.title("Customer Churn Rate by Cluster", fontsize=16)
plt.xlabel("Customer Cluster", fontsize=12)
plt.ylabel("Churn Rate (%)", fontsize=12)

plt.ylim(0, max(churn_data["Churn_Rate"]) + 10)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "churn_by_cluster.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 3. CLUSTER PROFILE COMPARISON
# --------------------------------------------------

print("CREATING CLUSTER PROFILE VISUALISATION")

profile = df.groupby("Cluster").agg(
    Average_Tenure=("tenure", "mean"),
    Average_Monthly_Charges=("MonthlyCharges", "mean")
).reset_index()

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Average tenure
sns.barplot(
    data=profile,
    x="Cluster",
    y="Average_Tenure",
    hue="Cluster",
    order=clusters,
    palette=palette,
    legend=False,
    ax=axes[0]
)

axes[0].set_title("Average Customer Tenure")
axes[0].set_xlabel("Cluster")
axes[0].set_ylabel("Months")

for i, row in profile.iterrows():
    axes[0].text(
        i,
        row["Average_Tenure"] + 1,
        f'{row["Average_Tenure"]:.2f}',
        ha="center",
        fontsize=10
    )

# Average monthly charges
sns.barplot(
    data=profile,
    x="Cluster",
    y="Average_Monthly_Charges",
    hue="Cluster",
    order=clusters,
    palette=palette,
    legend=False,
    ax=axes[1]
)

axes[1].set_title("Average Monthly Charges")
axes[1].set_xlabel("Cluster")
axes[1].set_ylabel("Monthly Charges ($)")

for i, row in profile.iterrows():
    axes[1].text(
        i,
        row["Average_Monthly_Charges"] + 2,
        f'${row["Average_Monthly_Charges"]:.2f}',
        ha="center",
        fontsize=10
    )

fig.suptitle("Customer Cluster Profile Comparison", fontsize=16)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "cluster_profile_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# COMPLETION
# --------------------------------------------------

print("\nALL VISUALISATIONS SAVED SUCCESSFULLY!")

print("1. customer_segments.png")
print("2. churn_by_cluster.png")
print("3. cluster_profile_comparison.png")

print("\nOUTPUT FOLDER:", OUTPUT_DIR)
