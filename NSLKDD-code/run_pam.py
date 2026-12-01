import multiprocessing
from pam_clustering import (
    load_pca_and_labels,
    stratified_sample,
    sweep_k_pam,
    plot_clusters_2d
)

# Path to your PCA+label file
PCA_LABEL_PATH = "NSL-KDD-PCA_A.parquet"

# Load full PCA + labels
X_full, y_full = load_pca_and_labels(PCA_LABEL_PATH)

# Stratified sample (10–15%)
X, y = stratified_sample(X_full, y_full, fraction=0.6)

# Sweep k values
k_values = [2, 3, 4, 5, 6]
results = multiprocessing.Process(sweep_k_pam(X, y, k_values))
results.start()

# Pick best k by silhouette
best = max(results, key=lambda r: r["metrics"]["silhouette"])

print("\nBest k:", best["k"])
print("Metrics:", best["metrics"])
print("Rare-class distribution:\n", best["rare_distribution"])

# Visualize
plot_clusters_2d(X, best["labels"], best["medoids"])