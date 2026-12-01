import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import kmedoids
import matplotlib.pyplot as plt
from sklearn.metrics import pairwise_distances

def load_pca_and_labels(path: str):
    df = pd.read_parquet(path)  
    if 'category' not in df.columns:  # check if 'category' column exists
        raise ValueError("File must contain a 'category' column.")  # raise error if category column is missing
    X = df.drop(columns=['category']).values  # extract features by dropping 'category'
    y = df['category'].values  # extract labels from 'category'
    return X, y  # return features and labels

# replaced fraction based sampling with hard sample cap (n-samples)
def stratified_sample(X, y, n_samples=2000, random_state=42):  # function to perform stratified sampling
    if len(X) <= n_samples:  # check if dataset is smaller than or equal to the sample cap
        return X, y  # return original dataset if sample cap is larger

    fraction = n_samples / len(X)  # calculate fraction of samples to take
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=fraction, random_state=random_state)  # initialize splitter
    for _, idx in splitter.split(X, y):  # Perform stratified split
        return X[idx], y[idx] 

def run_pam(X, k, random_state=42): 
    dist_matrix = pairwise_distances(X, metric="euclidean")  # compute pairwise distance matrix
    result = kmedoids.fasterpam(dist_matrix, k, random_state=random_state) 
    return result.labels, result.medoids  # return cluster labels and medoids

def evaluate_clusters(X, labels):  # function to evaluate clustering performance
    return {  # return dictionary of evaluation metrics
        # calculations
        "silhouette":        round(silhouette_score(X, labels), 4),  
        "calinski_harabasz": round(calinski_harabasz_score(X, labels), 4), 
        "davies_bouldin":    round(davies_bouldin_score(X, labels), 4),  
    }

def rare_class_distribution(labels, y):  # function to analyze rare class distribution
    df = pd.DataFrame({"cluster": labels, "label": y}) 
    return df.groupby(["cluster", "label"]).size().unstack(fill_value=0) 

# removed multiprocessing entirely, was actually spawning worker process
def sweep_k_pam(X, y, k_values):  # function to sweep through different k values for PAM
    results = []  
    for k in k_values:  # iterate through each k value
        print(f"Running PAM k={k}...", flush=True) 
        labels, medoids = run_pam(X, k)  # run PAM algorithm
        metrics = evaluate_clusters(X, labels)  # evaluate clustering metrics
        rare_dist = rare_class_distribution(labels, y)  # get rare class distribution

        print(f"  silhouette={metrics['silhouette']}  "  
              f"calinski_harabasz={metrics['calinski_harabasz']}  " 
              f"davies_bouldin={metrics['davies_bouldin']}") 
        print(f"  Rare-class distribution:\n{rare_dist}\n")  

        results.append({  # append results for current k
            "k": k,  
            "labels": labels,  
            "medoids": medoids, 
            "metrics": metrics,  
            "rare_distribution": rare_dist,  
        })
    return results  # return all results

# added k parameter so title and filename reflect the best k + added plt.savefig to save plot for report
def plot_clusters_2d(X, labels, medoids, k):  # function to plot clusters in 2D
    plt.figure(figsize=(8, 6))  # set figure size
    scatter = plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=8, alpha=0.6)  
    plt.scatter(X[medoids, 0], X[medoids, 1], c="red", s=180, marker="X", 
                zorder=5, label="Medoids")
    plt.colorbar(scatter, label="Cluster") 
    plt.legend() 
    plt.title(f"PAM Clustering (k={k}) on PCA-Reduced CIC-IDS-2017")  
    plt.xlabel("PC1")  
    plt.ylabel("PC2")  
    plt.tight_layout()  
    plt.savefig(f"pam_clusters_k{k}.png", dpi=150) 
    plt.show()  # Display plot
    print(f"Plot saved as pam_clusters_k{k}.png")  # print confirmation of saved plot