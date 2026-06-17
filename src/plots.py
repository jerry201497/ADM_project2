import os
import matplotlib
matplotlib.use("Agg")

import os
import matplotlib.pyplot as plt

from src.config import FIGURES_DIR



def plot_embedding(X_low, y, title, filename):
    os.makedirs(FIGURES_DIR, exist_ok=True)

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        X_low[:, 0],
        X_low[:, 1],
        c=y,
        s=8,
        cmap="tab10",
        alpha=0.75
    )

    plt.colorbar(scatter, ticks=range(10))
    plt.title(title)
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.tight_layout()

    path = os.path.join(FIGURES_DIR, filename)
    plt.savefig(path, dpi=300)
    plt.close()


def plot_metric_bar(results_df, metric, filename):
    os.makedirs(FIGURES_DIR, exist_ok=True)

    plt.figure(figsize=(9, 5))
    plt.bar(results_df["method"], results_df[metric])
    plt.xticks(rotation=30, ha="right")
    plt.ylabel(metric)
    plt.title(f"Comparison by {metric}")
    plt.tight_layout()

    path = os.path.join(FIGURES_DIR, filename)
    plt.savefig(path, dpi=300)
    plt.close()