import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score
)
from pyclustering.cluster.kmedoids import kmedoids
from pyclustering.utils import calculate_distance_matrix
import matplotlib.pyplot as plt


# ---------------------------------------------------------
# Load PCA + label file and split into X (features) and y (labels)
# ---------------------------------------------------------
def load_pca_and_labels(path: str):
    df = pd.read_parquet(path)
    
    label_col = 'category'

    # Expecting a column named "label"
    if label_col not in df.columns:
        raise ValueError("The PCA+label file must contain a 'label' column.")

    X = df.drop(columns=[label_col]).values
    y = df[label_col].values

    return X, y


# ---------------------------------------------------------
# Stratified sampling (10–15%) to preserve U2R/R2L
# ---------------------------------------------------------
def stratified_sample(X, y, fraction=0.12, random_state=42):
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=fraction,
        random_state=random_state
    )
    for _, idx in splitter.split(X, y):
        return X[idx], y[idx]


# ---------------------------------------------------------
# Run PAM with multiple initializations for stability
# ---------------------------------------------------------
def run_pam_stable(X, k, n_init=5):
    best_labels = None
    best_medoids = None
    best_score = -1

    # Precompute distance matrix once (expensive step)
    dist_matrix = calculate_distance_matrix(X.tolist())

    for seed in range(n_init):
        np.random.seed(seed)
        initial_medoids = np.random.choice(len(X), k, replace=False).tolist()

        pam = kmedoids(dist_matrix, initial_medoids, data_type='distance_matrix')
        pam.process()

        clusters = pam.get_clusters()
        medoids = pam.get_medoids()

        labels = np.zeros(len(X), dtype=int)
        for cid, pts in enumerate(clusters):
            labels[pts] = cid

        score = silhouette_score(X, labels)

        if score > best_score:
            best_score = score
            best_labels = labels
            best_medoids = medoids

    return best_labels, best_medoids, best_score


# ---------------------------------------------------------
# Evaluate clustering quality
# ---------------------------------------------------------
def evaluate_clusters(X, labels):
    return {
        "silhouette": silhouette_score(X, labels),
        "calinski_harabasz": calinski_harabasz_score(X, labels),
        "davies_bouldin": davies_bouldin_score(X, labels)
    }


# ---------------------------------------------------------
# Rare-class analysis (U2R, R2L)
# ---------------------------------------------------------
def rare_class_distribution(labels, y, rare_classes=("U2R", "R2L")):
    df = pd.DataFrame({"cluster": labels, "label": y})
    return df.groupby(["cluster", "label"]).size().unstack(fill_value=0)


# ---------------------------------------------------------
# Sweep k values
# ---------------------------------------------------------
def sweep_k_pam(X, y, k_values):
    results = []

    for k in k_values:
        print(f"\nRunning PAM for k={k} with stability checks...")

        labels, medoids, sil = run_pam_stable(X, k, n_init=5)
        metrics = evaluate_clusters(X, labels)
        rare_dist = rare_class_distribution(labels, y)

        results.append({
            "k": k,
            "labels": labels,
            "medoids": medoids,
            "metrics": metrics,
            "rare_distribution": rare_dist
        })

        print(f"  silhouette={metrics['silhouette']:.4f}")
        print(f"  U2R/R2L distribution:\n{rare_dist}")

    return results


# ---------------------------------------------------------
# 2D Visualization
# ---------------------------------------------------------
def plot_clusters_2d(X, labels, medoids):
    plt.figure(figsize=(8, 6))
    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=5)
    plt.scatter(X[medoids, 0], X[medoids, 1], c="red", s=120, marker="X")
    plt.title("PAM Clusters on PCA-Reduced NSL-KDD (Sampled)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.show()