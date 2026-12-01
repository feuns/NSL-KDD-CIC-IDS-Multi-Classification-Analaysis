import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score


# ------------------------------------------------------------------
# 1. LOAD PCA DATA
# ------------------------------------------------------------------

def load_pca_data(parquet_path: str) -> pd.DataFrame:
    df = pd.read_parquet(parquet_path) # load data from a parquet file

    # check if required columns are present in the dataframe
    if not {"PC1", "PC2"}.issubset(df.columns):
        raise ValueError("Parquet file must contain at least PC1 and PC2 columns.") # raise error if columns are missing

    return df # return the loaded dataframe


# ------------------------------------------------------------------
# 2. K-MEANS
# ------------------------------------------------------------------

def run_kmeans(X, n_clusters=6, random_state=42):
    """
    CIC-IDS-2017 has 6 coarse classes (Normal, DoS, PortScan,
    BruteForce, WebAttack, Botnet) so default n_clusters=6.
    """
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state) # initialize KMeans with specified clusters
    labels = kmeans.fit_predict(X) # fit the model and predict cluster labels
    return labels, kmeans # return the labels and the KMeans model


def plot_kmeans_pca(df, labels):
    plt.figure(figsize=(10, 7)) # create a new figure for plotting
    plt.scatter(df["PC1"], df["PC2"], c=labels, cmap="tab10", s=6, alpha=0.6) # scatter plot of PCA components colored by cluster
    plt.title("K-Means Clustering on PCA-Reduced CIC-IDS-2017")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.colorbar(label="Cluster ID") # add colour bar to indicate cluster IDs
    plt.tight_layout()
    plt.savefig("kmeans_clusters_cic.png", dpi=150) # save plot as png
    plt.show()
    print("Saved kmeans_clusters_cic.png") # print confirmation


# ------------------------------------------------------------------
# 3. DBSCAN
# ------------------------------------------------------------------

def run_dbscan(X, eps=0.3, min_samples=10):
    model  = DBSCAN(eps=eps, min_samples=min_samples) # initialise dbscan with specified parameters
    labels = model.fit_predict(X) # fit the model and predict cluster labels
    return labels, model # return labels and dbscan model


def plot_dbscan(df, labels):
    plt.figure(figsize=(10, 7)) # create new figure for plotting
    plt.scatter(df["PC1"], df["PC2"], c=labels, cmap="tab10", s=6, alpha=0.6) # scatter PCA components coloured by cluster
    plt.title("DBSCAN Clustering on PCA-Reduced CIC-IDS-2017") # set the title
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.colorbar(label="Cluster ID")
    plt.tight_layout()
    plt.savefig("dbscan_clusters_cic.png", dpi=150)
    plt.show()
    print("Saved dbscan_clusters_cic.png")


# ------------------------------------------------------------------
# 4. DBSCAN TUNING HELPERS
# ------------------------------------------------------------------

def plot_k_distance(X, k=10):
    nn = NearestNeighbors(n_neighbors=k) # initialise nearest neighbours for distane calc
    nn.fit(X) # fit model to the data
    distances, _ = nn.kneighbors(X) # get distances to k-nearest neighbours
    k_distances  = np.sort(distances[:, -1])# sort the distances for the k-th neighbour

    plt.figure(figsize=(10, 6)) # create a new figure for plotting
    plt.plot(k_distances) # plot the sorted k-distances
    plt.title(f"{k}-Distance Plot for DBSCAN Tuning (CIC-IDS-2017)")
    plt.xlabel("Points sorted by distance")
    plt.ylabel(f"{k}-NN Distance")
    plt.grid(True) # enable grid for better readability
    plt.tight_layout() # adjust layout to prevent clipping of labels
    plt.show()


def evaluate_dbscan(X, eps_values, min_samples_values):
    results = [] # initialize a list to store results

    for eps in eps_values: # iterate over different epsilon values
        for ms in min_samples_values: # iterate over different min_samples values
            model  = DBSCAN(eps=eps, min_samples=ms) # initialize DBSCAN with current parameters
            labels = model.fit_predict(X) # fit the model and predict cluster labels

            n_clusters = len(set(labels)) - (1 if -1 in labels else 0) # count the number of clusters, excluding noise
            noise_pct  = np.mean(labels == -1) * 100 # calculate the percentage of noise points

            sil = silhouette_score(X, labels) if n_clusters >= 2 else -1 # calculate silhouette score if there are enough clusters

            results.append({ # append results to the list
                "eps":         eps, # store epsilon value
                "min_samples": ms, # store min_samples value
                "clusters":    n_clusters, # store number of clusters
                "noise_pct":   noise_pct, # store noise percentage
                "silhouette":  sil # store silhouette score
            })

    return results


# ------------------------------------------------------------------
# 5. MAIN
# ------------------------------------------------------------------

if __name__ == "__main__":
    parquet_file = "CICIDS-PCA_C.parquet" 

    df_pca = load_pca_data(parquet_file)  # load PCA data from the specified file
    print(f"\n{parquet_file} loaded - {len(df_pca):,} rows")  # print the number of rows loaded

    X_pca2 = df_pca[["PC1", "PC2"]].values  # extract PCA components for clustering

    # K-Means (6 clusters to match CIC coarse classes)
    print("\nRunning K-Means (k=6)...")  
    km_labels, km_model = run_kmeans(X_pca2, n_clusters=6)  # Run K-Means clustering
    print("Plotting K-Means...")  # Indicate the start of plotting K-Means results
    plot_kmeans_pca(df_pca, km_labels)  # Plot the K-Means clustering results

    # DBSCAN
    print("\nRunning DBSCAN...")  # Indicate the start of DBSCAN clustering
    db_labels, db_model = run_dbscan(X_pca2, eps=0.30, min_samples=15)  # Run DBSCAN clustering
    print("Plotting DBSCAN...")  # Indicate the start of plotting DBSCAN results
    plot_dbscan(df_pca, db_labels)  # Plot the DBSCAN clustering results

    # k-distance plot for DBSCAN tuning
    print("\nGenerating k-distance plot...")  # Indicate the start of k-distance plot generation
    plot_k_distance(X_pca2, k=10)  # Generate and plot the k-distance plot

    # Optional: grid search over DBSCAN params on a 30% sample
    df_sample = df_pca.sample(frac=0.3, random_state=42)  # Create a random sample of 30% of the data
    X_sample  = df_sample[["PC1", "PC2"]].values  # Extract PCA components from the sample

    eps_values         = [0.25, 0.28, 0.30, 0.32, 0.35]  # Define a range of epsilon values for DBSCAN
    min_samples_values = [5, 10, 15]  # Define a range of min_samples values for DBSCAN

    # Uncomment to run the grid search:
    # print("\nEvaluating DBSCAN configurations...")  # Indicate the start of DBSCAN configuration evaluation
    # results = evaluate_dbscan(X_sample, eps_values, min_samples_values)  # Evaluate DBSCAN configurations
    # for r in results:  # Iterate over the results
    #     print(  # Print the evaluation results
    #         f"eps={r['eps']}, min_samples={r['min_samples']}, "
    #         f"clusters={r['clusters']}, noise={r['noise_pct']:.1f}%, "
    #         f"silhouette={r['silhouette']:.3f}"
    #     )  # Format and display the results