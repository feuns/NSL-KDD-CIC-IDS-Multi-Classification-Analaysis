#B00310314 - Ross Skalley - Network Intrusion Project - PCA 
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from mpl_toolkits.mplot3d import Axes3D

# 1.Load the PCA file with label and category columns
def Load_Data(file):
    print(f"Loading Dataset from: {file}")
    df_pca = pd.read_parquet(file)

    print(df_pca.columns.tolist())
    print(f"Loaded Shape: {df_pca.shape}")

    return df_pca

def extract_pca_components(df_pca, label_col, category_col):
    pca_cols = [col for col in df_pca.columns if col.startswith("PC")]

    if len(pca_cols) < 2:
        raise ValueError("Dataset does not contain PCA Columns.")
    
    print(f"Found PCA columns: {pca_cols}")

    X_pca = df_pca[pca_cols].values
    labels = df_pca[label_col]
    categories = df_pca[category_col]

    print("Unique Categories:", categories.unique())
    print("Number of Categories: ", categories.nunique())

    return X_pca, labels, categories

def plot_pca_2d(X_pca, y, title="PCA 2D - Class Seperation", save_path=None):
    
    # Convert categories to integer codes
    y_cat = y.astype("category")
    y_codes = y_cat.cat.codes
    class_names = list(y_cat.cat.categories)
    num_classes = len(class_names)

    # Force the colourmap to have exactly N discrete colours

    cmap = plt.cm.get_cmap("tab10").resampled(num_classes)

    plt.figure(figsize=(10, 7))

    scatter = plt.scatter(
        X_pca[:, 0], 
        X_pca[:, 1],
        c=y_codes,
        cmap=cmap,
        alpha=0.6
    )

    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(title)

    # Colourbar with exactly N ticks

    cbar = plt.colorbar(scatter, ticks=range(num_classes))
    cbar.ax.set_yticklabels(class_names)

    # Save the plot
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches = "tight")
        print(f"Plot saved as: {save_path}")

    #plt.show()

def plot_pca_3d(X_pca, y, title="PCA 3D - Class Seperation", save_path = None):

    #Convert categories to integer codes

    y_cat = y.astype("category")
    y_codes = y_cat.cat.codes
    class_names = list(y_cat.cat.categories)
    num_classes = len(class_names)

    cmap = plt.colormaps.get_cmap("tab10").resampled(num_classes)

    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection="3d")

    scatter = ax.scatter(
        X_pca[:, 0],
        X_pca[:, 1],
        X_pca[:, 2],
        c=y_codes,
        cmap=cmap,
        alpha=0.6
    )

    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    ax.set_title(title)

    # Colourbar with class names

    cbar = fig.colorbar(scatter, ticks=range(num_classes))
    cbar.ax.set_yticklabels(class_names)

    # Save plot as PNG

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"File saved as: {save_path}")
        print("Showing PCA 3D now")
    
    plt.show()

    print("PCA 3D rendered")

def main():
    file = "NSL-KDD-PCA_B.parquet"
    
    df_pca = Load_Data(file)

    X_pca, labels, categories = extract_pca_components(
        df_pca,
        label_col="label",

        category_col="category"
    )

    # 2D PCA plot
    plot_pca_2d(
        X_pca[:, :2],
        categories,
        save_path="PCA_2D_Class_Seperation.png"
    )

    # 3D PCA plot
    plot_pca_3d(
        X_pca[:, :3],
        categories,
        save_path="PCA_3D_Class_Seperation.png"
    )

if __name__ == "__main__":
    main()