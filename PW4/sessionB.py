import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier

os.makedirs("results", exist_ok=True)

# B1. Load and hide the labels
wine = load_wine(as_frame=True)
X, cultivar = wine.data, wine.target
print("=== B1. Dataset Description ===")
print(wine.DESCR[:600], "...\n")
print(X.describe().T[["min", "max", "std"]].round(3))

# B2. PCA on raw data
pca_raw = PCA().fit(X)
print(f"\n=== B2. Raw PCA PC1 explained variance: {pca_raw.explained_variance_ratio_[0]:.4f} ===")
print("Raw PC1 loadings (sorted):")
print(pd.Series(pca_raw.components_[0], index=X.columns).sort_values().round(4))

# B3. Scale, then PCA again
scaler = StandardScaler()
Z = scaler.fit_transform(X)
print(f"\n=== B3. Scaled check: max|mean|={np.max(np.abs(Z.mean(0))):.2e}, std={Z.std(0).mean():.2f} ===")

pca = PCA().fit(Z)
evr = pca.explained_variance_ratio_
cum = np.cumsum(evr)
print("Explained variance ratio & cumulative:")
print(pd.DataFrame({"PC": range(1, len(evr) + 1), "EVR": evr, "Cumulative": cum}).round(4).to_string(index=False))

plt.figure(figsize=(7, 4))
plt.bar(range(1, len(evr) + 1), evr, alpha=0.7, label="Each PC")
plt.plot(range(1, len(evr) + 1), cum, "ro-", label="Cumulative")
plt.axhline(0.9, color="k", ls="--", label="90% threshold")
plt.xlabel("Principal Component"); plt.ylabel("Explained Variance Ratio"); plt.legend()
plt.tight_layout(); plt.savefig("results/B3_scree.png", dpi=150); plt.close()

loadings = pd.DataFrame(pca.components_[:2].T, index=X.columns, columns=["PC1", "PC2"])
print("\nPC1 loadings (sorted):\n", loadings["PC1"].sort_values().round(4))
print("\nPC2 loadings (sorted):\n", loadings["PC2"].sort_values().round(4))

scores = pca.transform(Z)
plt.figure(figsize=(6, 4.5))
plt.scatter(scores[:, 0], scores[:, 1], alpha=0.7, s=28)
plt.xlabel("PC1"); plt.ylabel("PC2"); plt.title("Wines on PC1–PC2 (unlabelled)")
plt.tight_layout(); plt.savefig("results/B3_pca_scatter.png", dpi=150); plt.close()

# B4. K-Means
print("\n=== B4. K-Means ===")
inertias_rs = [KMeans(n_clusters=3, n_init=1, random_state=rs).fit(Z).inertia_ for rs in range(8)]
print("n_init=1 inertias (random_state 0..7):", np.round(inertias_rs, 2))

ks = range(1, 11)
inertias_k = [KMeans(n_clusters=k, init="k-means++", n_init=10, max_iter=300, random_state=0).fit(Z).inertia_ for k in ks]
plt.figure(figsize=(6, 4))
plt.plot(ks, inertias_k, "bo-")
plt.xticks(ks); plt.xlabel("k"); plt.ylabel("Inertia (W)"); plt.title("K-Means Elbow Curve")
plt.tight_layout(); plt.savefig("results/B4_elbow.png", dpi=150); plt.close()

# B5. What are the clusters?
km = KMeans(n_clusters=3, init="k-means++", n_init=10, max_iter=300, random_state=0).fit(Z)
print("\n=== B5. Clusters (k=3) ===")
print("Cluster sizes:", np.bincount(km.labels_))
centres = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=X.columns)
print("Cluster centres (real units):\n", centres.round(2).T)

plt.figure(figsize=(6, 4.5))
plt.scatter(scores[:, 0], scores[:, 1], c=km.labels_, cmap="viridis", alpha=0.8, s=30)
plt.xlabel("PC1"); plt.ylabel("PC2"); plt.title("PC1–PC2 coloured by K-Means (k=3)")
plt.tight_layout(); plt.savefig("results/B5_clusters.png", dpi=150); plt.close()

# B6. The reveal
print("\n=== B6. The Reveal ===")
km_raw = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X)
km_pc2 = KMeans(n_clusters=3, n_init=10, random_state=0).fit(scores[:, :2])

agree_rows = []
for name, labels in [("Scaled (Z)", km.labels_), ("Raw (X)", km_raw.labels_), ("PC1-PC2 only", km_pc2.labels_)]:
    tab = pd.crosstab(cultivar, labels)
    score = tab.max(axis=0).sum() / len(cultivar)
    print(f"\n{name} crosstab (agreement={score:.4f}):\n{tab}")
    agree_rows.append({"Version": name, "Agreement": round(score, 4)})

agree_df = pd.DataFrame(agree_rows)
agree_df.to_csv("results/B_agreement.csv", index=False)

# Bonus — what do labels buy you?
X_tr, X_te, y_tr, y_te = train_test_split(X, cultivar, test_size=0.25, random_state=42, stratify=cultivar)
m1 = make_pipeline(StandardScaler(), KNeighborsClassifier(5)).fit(X_tr, y_tr)
m2 = make_pipeline(StandardScaler(), PCA(n_components=2), KNeighborsClassifier(5)).fit(X_tr, y_tr)
print(f"\n=== Bonus Supervised Accuracy ===\nKNN(5) scaled: {m1.score(X_te, y_te):.4f} | KNN(5) PCA(2): {m2.score(X_te, y_te):.4f}")