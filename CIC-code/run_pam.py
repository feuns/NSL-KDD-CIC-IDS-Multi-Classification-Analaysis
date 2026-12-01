from pam_clustering_CIC import (
    load_pca_and_labels,  
    stratified_sample,    
    sweep_k_pam,        
    plot_clusters_2d      
)

if __name__ == "__main__":  

    PCA_LABEL_PATH = "CICIDS-PCA_A.parquet"  

    print("Loading data...")  
    X_full, y_full = load_pca_and_labels(PCA_LABEL_PATH)  # load the PCA data and corresponding labels
    print(f"Full dataset: {X_full.shape[0]:,} rows, {X_full.shape[1]} PCA components")  # display the shape of the full dataset

    # hard cap at 2000 points to match pam_clustering_CIC's n_samples signature
    X, y = stratified_sample(X_full, y_full, n_samples=2000)  # perform stratified sampling to limit the dataset to 2000 points
    print(f"Sample: {X.shape[0]} points (stratified, rare classes preserved)\n")  # show the number of sampled points

    k_values = [2, 3, 4, 5, 6]  # define a list of k values to evaluate for clustering
    results = sweep_k_pam(X, y, k_values)  # execute the PAM clustering for each k value and store the results

    best = max(results, key=lambda r: r["metrics"]["silhouette"])  # identify the best k based on silhouette score

    print("=" * 50)
    print(f"Best k: {best['k']}")  # display the best k value found
    print(f"Metrics: {best['metrics']}")  # show the metrics associated with the best k
    print(f"Rare-class distribution:\n{best['rare_distribution']}")  # display the distribution of rare classes for the best k

    plot_clusters_2d(X, best["labels"], best["medoids"], best["k"])  # visualize the clusters in 2D space
