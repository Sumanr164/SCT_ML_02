
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Sample dataset (can be replaced with real purchase history)
data = pd.DataFrame({
    'customer_id': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'annual_income': [15, 16, 17, 18, 19, 50, 52, 54, 56, 58],
    'spending_score': [39, 41, 40, 42, 39, 80, 82, 81, 83, 80]
})

# Select relevant features
X = data[['annual_income', 'spending_score']]

# Optional: scale features for better clustering
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply KMeans clustering
k = 2  # You can choose this with elbow method
kmeans = KMeans(n_clusters=k, random_state=42)
data['cluster'] = kmeans.fit_predict(X_scaled)

# Display cluster centroids
print("Cluster Centers (scaled):")
print(kmeans.cluster_centers_)

# Plot clusters
plt.figure(figsize=(8, 5))
for cluster in range(k):
    clustered_data = data[data['cluster'] == cluster]
    plt.scatter(clustered_data['annual_income'], clustered_data['spending_score'], label=f'Cluster {cluster}')

# Plotting centroids (in original scale)
centroids = scaler.inverse_transform(kmeans.cluster_centers_)
plt.scatter(centroids[:, 0], centroids[:, 1], s=200, c='black', marker='X', label='Centroids')
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score")
plt.title("Customer Segments - KMeans Clustering")
plt.legend()
plt.grid(True)
plt.show()
