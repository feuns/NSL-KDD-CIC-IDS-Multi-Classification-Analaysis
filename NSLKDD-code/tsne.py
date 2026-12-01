import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.manifold import TSNE 
from sklearn.preprocessing import LabelEncoder
from typing import Optional
from dataclasses import dataclass, field

# config
@dataclass
class TSNEconfig:
    sample_per_class: int = 3000
    perplexity: int = 30
    learning_rate: int = 200
    n_iter: int = 1000
    random_state: int = 42
    label_col: str = "category"
    output_path: str = "tsne_plot.png"
    colours: dict = field(default_factory=lambda: {
        "Normal": "#2196F3",
        "DoS":    "#F44336",
        "Probe":  "#FF9800",
        "R2L":    "#9C27B0",
        "U2R":    "#4CAF50"
    })

# data
class TSNEdata:
    def __init__(self, df: pd.DataFrame, config: TSNEconfig):
        self.config = config
        self.df = df
        self.X_sample = None
        self.y_sample = None
        self.X_tsne = None

    def subsample(self) -> "TSNEdata":
        # Sample data from each class, ensuring a maximum of sample_per_class instances
        sampled = self.df.groupby(self.config.label_col, group_keys=False).apply(
            lambda x: x.sample(
                min(len(x), self.config.sample_per_class),
                random_state=self.config.random_state
            )
        )
        self.X_sample = sampled.drop(columns=[self.config.label_col])
        self.y_sample = sampled[self.config.label_col]
        print(f"Subsampled to {len(self.X_sample)} rows")
        print(self.y_sample.value_counts())
        return self  # allows chaining

    def run_tsne(self) -> "TSNEdata":
        # Ensure that subsampling has been performed before running t-SNE
        if self.X_sample is None:
            raise ValueError("Call subsample() before run_tsne()")
        print("Running t-SNE...")
        tsne = TSNE(
            n_components=2,
            perplexity=self.config.perplexity,
            learning_rate=self.config.learning_rate,
            #n_iter=self.config.n_iter,
            random_state=self.config.random_state,
            n_jobs=-1
        )
        self.X_tsne = tsne.fit_transform(self.X_sample)
        print("t-SNE complete")
        return self

# plotting
class TSNEplotter:
    def __init__(self, data: TSNEdata):
        self.data = data
        self.config = data.config

    def _scatter_labels(self, ax, labels: pd.Series, title: str):
        """Plot one scatter panel coloured by a label series"""
        for label, colour in self.config.colours.items():
            mask = labels == label
            if mask.sum() == 0:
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
        # Ensure that t-SNE has been run before attempting to plot
        if self.data.X_tsne is None:
            raise ValueError("Call run_tsne() before plotting")

        n_plots = 2 if y_pred is not None else 1
        fig, axes = plt.subplots(1, n_plots, figsize=(8 * n_plots, 7))
        if n_plots == 1:
            axes = [axes]

        fig.suptitle("t-SNE Visualisation - NSL-KDD Dataset",
                     fontsize=14, fontweight="bold")

        self._scatter_labels(axes[0], self.data.y_sample, "True Labels")

        if y_pred is not None:
            self._scatter_labels(axes[1], y_pred, "Predicted Labels (RF/XGBoost)")

        plt.tight_layout()
        plt.savefig(self.config.output_path, dpi=150, bbox_inches="tight")
        print(f"Saved to {self.config.output_path}")
        return self
    
    
def main():
    # load
    df = pd.read_parquet("NSL-KDD-PCA_A.parquet")

    # config - tweak these without touching any other code
    config = TSNEconfig(
        sample_per_class=4000,
        perplexity=50,
        n_iter=2000,
        output_path="tsne_plot.png"
    )

    # run pipeline - method chaining keeps it readable
    data = TSNEdata(df, config).subsample().run_tsne() # THE PROBLEM CHILD

    # plot true labels only for now
    TSNEplotter(data).plot()

    # once have model predictions, swap in:
    # TSNEplotter(data).plot(y_pred=your_model.predict(data.X_sample))


if __name__ == "__main__":
    main()
