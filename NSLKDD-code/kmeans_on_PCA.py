import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score
import numpy as np
import matplotlib.pyplot as plt

#-----------------------------------------------
# 1. LOAD PCA DATA
#-----------------------------------------------

def load_pca_data(parquet_path: str):
    df = pd.read_parquet(parquet_path)

    # Check if the columns are correct

    if not {"PC1", "PC2"}.issubset(df.columns):
        raise ValueError("Parquet file must contain atleast PC1 and PC2 columns.")
    return df

#-----------------------------------------------
# 2. K-MEANS
#-----------------------------------------------

def run_kmeans(X, n_clusters = 5, random_state = 42):
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
    labels = kmeans.fit_predict(X)
    return labels, kmeans

def plot_kmeans_pca(df, labels):
    plt.figure(figsize = (10, 7))
    plt.scatter(df["PC1"], df["PC2"], c=labels, cmap="tab10", s=10)
    plt.title("K-Means Clustering on PCA-Reduced NSL-KDD")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.colorbar(label = "Cluster ID")
    plt.tight_layout()
   # plt.show()

#-----------------------------------------------
# 3. DBSCAN
#-----------------------------------------------

def run_dbscan(X, eps = 0.3, min_samples=10):
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(X)
    return labels, model

def plot_dbscan(df, labels):
    plt.figure(figsize=(10, 7))
    plt.scatter(df["PC1"], df["PC2"], c=labels, cmap="tab10", s=10)
    plt.title("DBSCAN Clustering on PCA-Reduced NSL-KDD")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.colorbar(label="Cluster ID")
    plt.tight_layout()
  #  plt.show()

#-----------------------------------------------
# 4. DBSCAN TUNING HELPERS
#-----------------------------------------------

def plot_k_distance(X, k=10):
    nn = NearestNeighbors(n_neighbors=k)
    nn.fit(X)
    distances, _=nn.kneighbors(X)
    k_distances = np.sort(distances[:, -1])

    plt.figure(figsize=(10, 6))
    plt.plot(k_distances)
    plt.title(f"{k}-Distance Plot for DBSCAN Tuning")
    plt.xlabel("Points sorted by distance")
    plt.ylabel(f"{k}-NN Distance")
    plt.grid(True)
    plt.show()

def evaluate_dbscan(X, eps_values, min_samples_values):
    results = []

    for eps in eps_values:
        for ms in min_samples_values:
            model = DBSCAN(eps=eps, min_samples=ms)
            labels = model.fit_predict(X)

            # Count clusters (excluding noise)

            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            noise_pct = np.mean(labels == -1) * 100

            # Silhouette Score only valid if >= 2 clusters

            if n_clusters >= 2:
                sil = silhouette_score(X, labels)
            else:
                sil = -1

            results.append({
                "eps": eps, 
                "min_samples": ms,
                "clusters": n_clusters,
                "noise_pct": noise_pct,
                "silhouette": sil
            })

    return results

#-----------------------------------------------
# -------------------MAIN-----------------------
#-----------------------------------------------

if __name__ == "__main__":
    # Path to PCA parquet file
    parquet_file = "NSL-KDD-PCA_C.parquet"

    # Load PCA data
    df_pca = load_pca_data(parquet_file)
    print(f"\n{parquet_file} has been loaded.")

    # Use only the first 2 PCA components for visualization
    X_pca2 = df_pca[["PC1", "PC2"]].values

    # Run K-means
    print("\nRunning K-Means...")
    #km_labels, km_model = run_kmeans(X_pca2)
    print("\nPlotting K-Means...")
    #plot_kmeans_pca(df_pca, km_labels)

    # Run DBSCAN
    print("\nRunning DBSCAN...")
    db_labels, db_model = run_dbscan(X_pca2, eps=0.30, min_samples=15)
    print("\nPlotting DBSCAN")
    plot_dbscan(df_pca, db_labels)

    # DBSCAN TUNING
    print("\nGenerating k-distance plot ...")
    plot_k_distance(X_pca2, k=10)

    df_sample = df_pca.sample(frac=0.3, random_state=42)
    X_sample = df_sample[["PC1", "PC2"]].values

    eps_values = [0.25, 0.28, 0.30, 0.32, 0.35]
    min_samples_values = [5, 10, 15]

    #print("\nEvaluating DBSCAN configurations ... \n")
    #results = evaluate_dbscan(X_sample, eps_values, min_samples_values)

    #for r in results:
    #    print(
    #        f"eps = {r['eps']}, min_samples = {r['min_samples']}, "
    #        f"clusters = {r['clusters']}, noise = {r['noise_pct']:.1f}%, "
    #        f"silhouette = {r['silhouette']:.3f}"
    #    )