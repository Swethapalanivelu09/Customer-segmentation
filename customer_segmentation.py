"""Customer Segmentation using K-Means clustering (scikit-learn).
Run: python customer_segmentation.py
Outputs: *.png, customers_segmented.csv, segment_summary.csv
"""
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

sns.set_theme(style="whitegrid")
FEATURES = ["age", "annual_income_k", "spending_score", "purchase_frequency", "avg_order_value", "days_since_last_purchase"]

# 1. Load and inspect data
df = pd.read_csv("customers.csv")
print("Shape:", df.shape, "| Missing values:", int(df.isna().sum().sum()))
print(df[FEATURES].describe().round(1), "\n")

# 2. Exploratory analysis
df[FEATURES].hist(figsize=(12, 7), bins=20, color="#2f4b7c")
plt.suptitle("Feature distributions"); plt.tight_layout(); plt.savefig("01_distributions.png", dpi=130); plt.close()

plt.figure(figsize=(7, 5.5))
sns.heatmap(df[FEATURES].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Feature correlation"); plt.tight_layout(); plt.savefig("02_correlation.png", dpi=130); plt.close()

# 3. Scale features (K-Means is distance based)
X = StandardScaler().fit_transform(df[FEATURES])

# 4. Choose number of clusters: elbow method + silhouette score
ks = range(2, 11)
inertia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    inertia.append(km.inertia_); sil.append(silhouette_score(X, km.labels_))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(ks, inertia, "o-", color="#2f4b7c"); ax[0].set(title="Elbow method", xlabel="Number of clusters (k)", ylabel="Inertia")
ax[1].plot(ks, sil, "o-", color="#0f8b8d"); ax[1].set(title="Silhouette score", xlabel="Number of clusters (k)", ylabel="Score")
plt.tight_layout(); plt.savefig("03_choose_k.png", dpi=130); plt.close()
K = 5
print("Silhouette scores:", {k: round(s, 3) for k, s in zip(ks, sil)})
print(f"Chosen k = {K}\n")

# 5. Final model
km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(X)
df["cluster"] = km.labels_

# 6. Profile clusters and give them business names
prof = df.groupby("cluster")[FEATURES].mean().round(1)
prof.insert(0, "customers", df["cluster"].value_counts().sort_index())
prof["share_%"] = (prof["customers"] / len(df) * 100).round(1)

def name_segment(r):
    hi_inc, hi_spend = r.annual_income_k >= 80, r.spending_score >= 65
    if hi_inc and hi_spend: return "Premium Loyalists"
    if hi_inc and not hi_spend: return "Cautious High Earners"
    if hi_spend: return "Trend-Driven Spenders"
    if r.spending_score < 35: return "Budget Shoppers"
    return "Steady Mainstream"
prof["segment"] = prof.apply(name_segment, axis=1)
df["segment"] = df["cluster"].map(prof["segment"])
prof = prof.set_index("segment").sort_values("customers", ascending=False)
print(prof.to_string(), "\n")

# 7. Visualise segments
order = prof.index.tolist()
palette = dict(zip(order, ["#0f8b8d", "#e9a23b", "#2f4b7c", "#d1495b", "#7a9e7e"]))

plt.figure(figsize=(8, 5.5))
sns.scatterplot(data=df, x="annual_income_k", y="spending_score", hue="segment", palette=palette, s=45, alpha=.85)
plt.title("Customer segments: income vs spending score"); plt.xlabel("Annual income (₹ thousand)"); plt.ylabel("Spending score")
plt.legend(title="Segment", fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1)); plt.tight_layout(); plt.savefig("04_income_vs_spending.png", dpi=130); plt.close()

pcs = PCA(n_components=2, random_state=42).fit_transform(X)
plt.figure(figsize=(8, 5.5))
sns.scatterplot(x=pcs[:, 0], y=pcs[:, 1], hue=df["segment"], palette=palette, s=45, alpha=.85)
plt.title("Segments in 2D (PCA of all 6 features)"); plt.xlabel("Principal component 1"); plt.ylabel("Principal component 2")
plt.legend(title="Segment", fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1)); plt.tight_layout(); plt.savefig("05_pca_segments.png", dpi=130); plt.close()

plt.figure(figsize=(8, 4.5))
sizes = prof["customers"]
plt.barh(sizes.index[::-1], sizes.values[::-1], color=[palette[s] for s in sizes.index[::-1]])
for i, v in enumerate(sizes.values[::-1]): plt.text(v + 2, i, str(v), va="center")
plt.title("Customers per segment"); plt.xlabel("Number of customers"); plt.tight_layout(); plt.savefig("06_segment_sizes.png", dpi=130); plt.close()

z = (prof[FEATURES] - df[FEATURES].mean()) / df[FEATURES].std()
plt.figure(figsize=(9, 4.5))
sns.heatmap(z, annot=prof[FEATURES], fmt=".0f", cmap="RdYlGn", center=0, cbar_kws={"label": "vs. average customer (std. dev.)"})
plt.title("Segment profile (values = segment averages)"); plt.ylabel(""); plt.tight_layout(); plt.savefig("07_segment_profile.png", dpi=130); plt.close()

# 8. Save results
df.drop(columns="cluster").to_csv("customers_segmented.csv", index=False)
prof.to_csv("segment_summary.csv")
print("Saved: charts (.png), customers_segmented.csv, segment_summary.csv")
