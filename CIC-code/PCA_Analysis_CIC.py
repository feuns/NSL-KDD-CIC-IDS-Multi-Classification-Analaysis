import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


# ------------------------------------------------------------------
# 1. LOAD
# ------------------------------------------------------------------

def Load_Data(file):
    print(f"Loading Dataset from: {file}")  # informing the user about the dataset being loaded
    df_pca = pd.read_parquet(file)  # loading the dataset from a parquet file
    print(df_pca.columns.tolist())  # displaying the columns
    print(f"Loaded Shape: {df_pca.shape}")  # displaying the shape
    return df_pca  # return loaded dataframe


def extract_pca_components(df_pca, category_col="category"):
    pca_cols = [col for col in df_pca.columns if col.startswith("PC")]  # extracting PCA columns

    if len(pca_cols) < 2:  # checking if there are at least two PCA columns
        raise ValueError("Dataset does not contain PCA columns.")  # raising an error if not

    print(f"Found PCA columns: {pca_cols}")  # displaying the found PCA columns

    X_pca = df_pca[pca_cols].values  # extracting PCA values into a NumPy array
    categories = df_pca[category_col]  # extracting categories from the DataFrame

    print("Unique Categories:", categories.unique())  # displaying unique categories
    print("Number of Categories:", categories.nunique())  # displaying the number of unique categories

    return X_pca, categories  # returning PCA values and categories


# ------------------------------------------------------------------
# 2. 2-D PLOT
# ------------------------------------------------------------------

def plot_pca_2d(X_pca, y, title="PCA 2D - Class Separation (CIC-IDS-2017)", save_path=None):
    y_cat = y.astype("category")  # converting categories to a categorical type
    y_codes = y_cat.cat.codes  # getting the codes for the categories
    class_names = list(y_cat.cat.categories)  # extracting class names
    num_classes = len(class_names)  # counting the number of classes

    cmap = plt.cm.get_cmap("tab10").resampled(num_classes)  # creating a colour map for the classes

    plt.figure(figsize=(10, 7))  # setting the figure size for the plot
    scatter = plt.scatter(
        X_pca[:, 0], X_pca[:, 1],  # slotting the first two PCA components
        c=y_codes, cmap=cmap, alpha=0.6, s=4  # colouring the points based on category codes
    )

    plt.xlabel("PC1") 
    plt.ylabel("PC2")  
    plt.title(title) 

    cbar = plt.colorbar(scatter, ticks=range(num_classes))  # adding a colour bar to the plot
    cbar.ax.set_yticklabels(class_names)  

    if save_path:  # checking if a save path is provided
        plt.savefig(save_path, dpi=300, bbox_inches="tight")  # saving the plot as an image
        print(f"Plot saved as: {save_path}")

    plt.show()  # displaying the plot


# ------------------------------------------------------------------
# 3. 3-D PLOT
# ------------------------------------------------------------------

def plot_pca_3d(X_pca, y, title="PCA 3D - Class Separation (CIC-IDS-2017)", save_path=None):
    y_cat = y.astype("category")  # converting categories to a categorical type
    y_codes = y_cat.cat.codes  # getting the codes for the categories
    class_names = list(y_cat.cat.categories)  # #extracting class names
    num_classes = len(class_names)  # counting the number of classes

    cmap = plt.colormaps.get_cmap("tab10").resampled(num_classes)  # creating a colour map for the classes

    fig = plt.figure(figsize=(12, 9))  # setting the figure size for the 3D plot
    ax = fig.add_subplot(111, projection="3d")  # adding a 3D subplot

    scatter = ax.scatter(
        X_pca[:, 0], X_pca[:, 1], X_pca[:, 2],  # plotting the first three PCA components
        c=y_codes, cmap=cmap, alpha=0.6, s=4  # colouring the points based on category codes
    )

    ax.set_xlabel("PC1")  
    ax.set_ylabel("PC2")  
    ax.set_zlabel("PC3")  
    ax.set_title(title)

    cbar = fig.colorbar(scatter, ticks=range(num_classes))  
    cbar.ax.set_yticklabels(class_names) 

    if save_path:  # checking if a save path is provided
        plt.savefig(save_path, dpi=300, bbox_inches="tight")  # saving the plot as an image
        print(f"File saved as: {save_path}")  

    plt.show()  # displaying the plot
    print("PCA 3D rendered") 


# ------------------------------------------------------------------
# 4. MAIN
# ------------------------------------------------------------------

def main():
    # CIC-IDS-2017 uses CICIDS-PCA_A.parquet (PCA + category)
    file = "CICIDS-PCA_A.parquet"  

    df_pca = Load_Data(file)  # loading the dataset

    # CIC has no separate 'label' column in the _A variant — just 'category'
    X_pca, categories = extract_pca_components(df_pca, category_col="category")  # extracting PCA components

    # 2D
    plot_pca_2d(
        X_pca[:, :2],  # passing the first two PCA components
        categories,  # passing the categories
        save_path="CIC_PCA_2D_Class_Separation.png"  # specifying the save path for the 2D plot
    )

    # 3D
    plot_pca_3d(
        X_pca[:, :3],  
        categories,  
        save_path="CIC_PCA_3D_Class_Separation.png" 
    )


if __name__ == "__main__":
    main()