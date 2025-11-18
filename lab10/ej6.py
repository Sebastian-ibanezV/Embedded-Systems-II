import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

#read data
CSV_FILE = "Clustering.csv"

df = pd.read_csv(CSV_FILE)

print("First rows of the original dataset:")
print(df.head())

# select x and y columns
XY = df[["x", "y"]]

print("\nX,Y dataset (with possible NaNs):")
print(XY.head())

#delete arrows
XY_clean = XY.dropna()
print("\nX,Y dataset after removing NaNs:")
print(XY_clean.head())
print(f"Original rows: {len(XY)}, after dropna: {len(XY_clean)}")

X_data = XY_clean.values

#elbow method
K_values = range(1, 10)
inertias = []

for k in K_values:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_data)
    inertias.append(kmeans.inertia_)

plt.figure()
plt.plot(K_values, inertias, marker="o")
plt.xlabel("Number of clusters K")
plt.ylabel("Inertia")
plt.title("Elbow Method - Clustering dataset")
plt.grid(True)
plt.show()

#adjust bkmeans
BEST_K = 2

# 5)kmeans with best 
kmeans_best = KMeans(n_clusters=BEST_K, random_state=42, n_init=10)
labels_best = kmeans_best.fit_predict(X_data)
centers_best = kmeans_best.cluster_centers_

print(f"\nK-Means with BEST_K = {BEST_K}")
print("Cluster centers (x,y):")
print(centers_best)

print("\nCluster sizes:")
for c in range(BEST_K):
    size = np.sum(labels_best == c)
    print(f"Cluster {c}: {size} points")

#comparing with other k values
for arbitrary_k in [2, 6]:
    kmeans_arb = KMeans(n_clusters=arbitrary_k, random_state=42, n_init=10)
    labels_arb = kmeans_arb.fit_predict(X_data)
    centers_arb = kmeans_arb.cluster_centers_

    print(f"\nK-Means with arbitrary K = {arbitrary_k}")
    print("Cluster centers (x,y):")
    print(centers_arb)
    for c in range(arbitrary_k):
        size = np.sum(labels_arb == c)
        print(f"Cluster {c}: {size} points")

#pca+kmeans
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_data)

print("\nExplained variance ratio of PCA components:")
print(pca.explained_variance_ratio_)

kmeans_pca = KMeans(n_clusters=BEST_K, random_state=42, n_init=10)
labels_pca = kmeans_pca.fit_predict(X_pca)
centers_pca = kmeans_pca.cluster_centers_

print(f"\nK-Means on PCA-transformed data, K = {BEST_K}")
print("Cluster centers in PCA space:")
print(centers_pca)
