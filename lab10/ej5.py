import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

#data from de VETSHOP 
data = np.array([
    [750, 3],
    [1245, 1],
    [230, 4],
    [533, 3],
    [490, 2],
    [1000, 1],
    [190, 0],
    [900, 3],
    [600, 2],
    [50, 1],
    [1100, 0],
    [930, 4],
    [450, 3],
    [330, 2],
    [750, 0],
], dtype=float)

print("Original data (Average cost, #credit-card purchases):")
print(data)

#Kmeans withoput feature scaling
k = 2  # we start with 2 clusters good vs others

kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
labels = kmeans.fit_predict(data)
centers = kmeans.cluster_centers_

print("\nK-Means without scaling (K = 2):")
print("Cluster centers (in original units):")
print(centers)
print("Cluster labels for each customer (0 or 1):")
print(labels)

# Decide which cluster is best for the VETSHOP card:
# We choose the cluster with higher average cost AND higher average #ofcard purchases.
cluster_means = []
for c in range(k):
    cluster_points = data[labels == c]
    mean_cost = cluster_points[:, 0].mean()
    mean_cards = cluster_points[:, 1].mean()
    cluster_means.append((mean_cost, mean_cards))
    print(f"\nCluster {c}: mean cost = {mean_cost:.2f}, mean #cards = {mean_cards:.2f}")

# the bestcluster is the one with largest meancost + meancards
best_cluster = max(range(k), key=lambda c: cluster_means[c][0] + cluster_means[c][1])
print(f"\nBest cluster for Vet shop card (without scaling) is cluster {best_cluster}")

print("\nCustomers assigned to best cluster (indexes and values):")
for i, point in enumerate(data):
    if labels[i] == best_cluster:
        print(f"Customer {i}: cost={point[0]}, #cards={point[1]}")

# kmeans with feature scaling
scaler = StandardScaler()
data_scaled = scaler.fit_transform(data)

kmeans_scaled = KMeans(n_clusters=k, random_state=42, n_init=10)
labels_scaled = kmeans_scaled.fit_predict(data_scaled)
centers_scaled = kmeans_scaled.cluster_centers_

# convert cluster centers back to original scale
centers_scaled_original = scaler.inverse_transform(centers_scaled)

print("\nK-Means WITH StandardScaler (K = 2):")
print("Cluster centers in original units (after inverse transform):")
print(centers_scaled_original)

cluster_means_scaled = []
for c in range(k):
    cluster_points = data[labels_scaled == c]
    mean_cost = cluster_points[:, 0].mean()
    mean_cards = cluster_points[:, 1].mean()
    cluster_means_scaled.append((mean_cost, mean_cards))
    print(f"\nCluster {c}: mean cost = {mean_cost:.2f}, mean #cards = {mean_cards:.2f}")

best_cluster_scaled = max(range(k), key=lambda c: cluster_means_scaled[c][0] + cluster_means_scaled[c][1])
print(f"\nBest cluster for Vet shop card (WITH scaling) is cluster {best_cluster_scaled}")

print("\nCustomers assigned to best cluster (WITH scaling):")
for i, point in enumerate(data):
    if labels_scaled[i] == best_cluster_scaled:
        print(f"Customer {i}: cost={point[0]}, #cards={point[1]}")

