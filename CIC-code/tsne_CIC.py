import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.manifold import TSNE 
from sklearn.preprocessing import LabelEncoder
from typing import Optional
from dataclasses import dataclass, field

# configuration class for t-SNE parameters
@dataclass
class TSNEconfig:
    sample_per_class: int = 3000  # number of samples to take per class
    perplexity: int = 30  # perplexity parameter
    learning_rate: int = 200  # learning rate 
    n_iter: int = 1000  # number of iterations
    random_state: int = 42  # random state for reproducibility
    label_col: str = "category"  # column name for labels in the DataFrame
    output_path: str = "tsne_plot.png"  # path to save the output plot
    colours: dict = field(default_factory=lambda: {  # default colours for different categories
        "Normal":     "#2196F3",
        "DoS":        "#F44336",
        "PortScan":   "#FF9800",
        "BruteForce": "#9C27B0",
        "WebAttack":  "#4CAF50",
        "Botnet":     "#FF5722"
    })

# class to handle t-SNE data processing
class TSNEdata:
    def __init__(self, df: pd.DataFrame, config: TSNEconfig):
        self.config = config  # store configuration
        self.df = df  # store DataFrame
        self.X_sample = None  # placeholder for sampled features
        self.y_sample = None  # placeholder for sampled labels
        self.X_tsne = None  # placeholder for t-SNE transformed data

    def subsample(self) -> "TSNEdata":
        # subsampling the DataFrame based on the label column
        sampled = self.df.groupby(self.config.label_col, group_keys=False).apply(
            lambda x: x.sample(
                min(len(x), self.config.sample_per_class),  # sample up to the specified number of samples
                random_state=self.config.random_state  # ensure reproducibility
            )
        )
        self.X_sample = sampled.drop(columns=[self.config.label_col])  # features without labels
        self.y_sample = sampled[self.config.label_col]  # labels
        print(f"Subsampled to {len(self.X_sample)} rows")  # output the number of rows sampled
        print(self.y_sample.value_counts())  # output the count of each label
        return self  # allows method chaining

    def run_tsne(self) -> "TSNEdata":
        # ensure that subsampling has been done before running t-SNE
        if self.X_sample is None:
            raise ValueError("Call subsample() before run_tsne()")  # raise error if subsample not called
        print("Running t-SNE...") 
        tsne = TSNE(
            n_components=2,  # reduce to 2 dimensions
            perplexity=self.config.perplexity,  # use the configured perplexity
            learning_rate=self.config.learning_rate,  # use the configured learning rate
            #n_iter=self.config.n_iter,
            max_iter=self.config.n_iter,  # set maximum iterations for t-SNE
            random_state=self.config.random_state,  # ensure reproducibility
            n_jobs=-1  # use all available cores for computation
        )
        self.X_tsne = tsne.fit_transform(self.X_sample)  # fit and transform the data using t-SNE
        print("t-SNE complete") 
        return self

# class to handle plotting of t-SNE results
class TSNEplotter:
    def __init__(self, data: TSNEdata):
        self.data = data  # store the t-SNE data
        self.config = data.config  # store the configuration

    def _scatter_labels(self, ax, labels: pd.Series, title: str):
        """Plot one scatter panel coloured by a label series"""
        for label, colour in self.config.colours.items():
            mask = labels == label  # create a mask for the current label
            if mask.sum() == 0:  # skip if there are no samples for this label
                continue
            ax.scatter(
                self.data.X_tsne[mask, 0],  
                self.data.X_tsne[mask, 1],  
                c=colour, label=label, 
                alpha=0.5, s=8, linewidths=0  
            )
        ax.set_title(title, fontsize=12, fontweight="bold") 
        ax.set_xlabel("t-SNE Component 1")  
        ax.set_ylabel("t-SNE Component 2") 
        ax.legend(markerscale=3, fontsize=9) 
        ax.set_facecolor("#F8F9FA") 

    def plot(self, y_pred: Optional[pd.Series] = None) -> "TSNEplotter":
        """
        Plot true labels and optionally predicted labels side by side.
        Pass y_pred once you have model predictions.
        """
        if self.data.X_tsne is None:  # ensure t-SNE has been run before plotting
            raise ValueError("Call run_tsne() before plotting")  # raise error if t-SNE not called

        n_plots = 2 if y_pred is not None else 1  # determine number of plots based on presence of predictions
        fig, axes = plt.subplots(1, n_plots, figsize=(8 * n_plots, 7)) 
        if n_plots == 1:  # if only one plot, ensure axes is a list
            axes = [axes]

        fig.suptitle("t-SNE Visualisation — CIC-IDS 2017 Dataset", 
                     fontsize=14, fontweight="bold")

        self._scatter_labels(axes[0], self.data.y_sample, "True Labels")

        if y_pred is not None:  # if predictions are provided, plot them as well
            self._scatter_labels(axes[1], y_pred, "Predicted Labels (RF/XGBoost)")  # plot predicted labels

        plt.tight_layout()  
        plt.savefig(self.config.output_path, dpi=150, bbox_inches="tight") 
        print(f"Saved to {self.config.output_path}")  
        return self 
    
def main():
    # load the dataset from a parquet file
    df = pd.read_parquet("CICIDS-PCA_A.parquet")

    # configuration for t-SNE, allowing for easy adjustments
    config = TSNEconfig(
        sample_per_class=4000,  # set number of samples per class
        perplexity=50,  # set perplexity for t-SNE
        n_iter=2000,  # set number of iterations for t-SNE
        output_path="tsne_plot.png"  # set output path for the plot
    )

    # run the t-SNE pipeline, using method chaining for clarity
    data = TSNEdata(df, config).subsample().run_tsne()  # create TSNEdata instance, subsample, and run t-SNE

    # plot true labels only for now
    TSNEplotter(data).plot()  # create a plotter instance and plot the data


if __name__ == "__main__":
    main()