import os
import pandas as pd
import time
from src.config import RESULTS_DIR
from src.models import run_pca, run_kernel_pca, run_tsne, run_umap
from src.metrics import evaluate_embedding
from src.plots import plot_embedding, plot_metric_bar


def run_main_experiment(X, y):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    experiments = []

    print("Running PCA...")
    start = time.time()
    X_pca, _ = run_pca(X)
    runtime = time.time() - start
    plot_embedding(X_pca, y, "PCA on MNIST", "pca_embedding.png")
    result = evaluate_embedding("PCA", X, X_pca, y)
    result["runtime_sec"] = runtime
    experiments.append(result)

    print("Running Kernel PCA...")
    start = time.time()
    X_kpca, _ = run_kernel_pca(X, gamma=0.001)
    runtime = time.time() - start
    plot_embedding(
        X_kpca,
        y,
        "Kernel PCA RBF on MNIST",
        "kernel_pca_embedding.png"
    )
    result = evaluate_embedding("Kernel PCA", X, X_kpca, y)
    result["runtime_sec"] = runtime
    experiments.append(result)
    
    print("Running t-SNE...")
    start = time.time()
    X_tsne, _ = run_tsne(X, perplexity=30)
    runtime = time.time() - start
    plot_embedding(X_tsne, y, "t-SNE on MNIST", "tsne_embedding.png")
    result = evaluate_embedding("t-SNE", X, X_tsne, y)
    result["runtime_sec"] = runtime
    experiments.append(result)

    print("Running UMAP...")
    start = time.time()
    X_umap, _ = run_umap(X, n_neighbors=15)
    runtime = time.time() - start
    plot_embedding(X_umap, y, "UMAP on MNIST", "umap_embedding.png")
    result = evaluate_embedding("UMAP", X, X_umap, y)
    result["runtime_sec"] = runtime
    experiments.append(result)
    
    results_df = pd.DataFrame(experiments)
    results_df.to_csv(f"{RESULTS_DIR}/main_results.csv", index=False)

    for metric in [
    "trustworthiness",
    "continuity",
    "silhouette",
    "knn_accuracy",
    "runtime_sec"
    ]:
        plot_metric_bar(results_df, metric, f"{metric}_comparison.png")

    return results_df
    


def run_hyperparameter_experiment(X, y):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    results = []

    for gamma in [0.001, 0.01, 0.1]:
        name = f"Kernel PCA gamma={gamma}"
        X_emb, _ = run_kernel_pca(X, gamma=gamma)
        results.append(evaluate_embedding(name, X, X_emb, y))

    for perplexity in [5, 30, 50]:
        name = f"t-SNE perplexity={perplexity}"
        X_emb, _ = run_tsne(X, perplexity=perplexity)
        results.append(evaluate_embedding(name, X, X_emb, y))

    for n_neighbors in [5, 15, 50]:
        name = f"UMAP neighbors={n_neighbors}"
        X_emb, _ = run_umap(X, n_neighbors=n_neighbors)
        results.append(evaluate_embedding(name, X, X_emb, y))

    results_df = pd.DataFrame(results)
    results_df.to_csv(f"{RESULTS_DIR}/hyperparameter_results.csv", index=False)

    return results_df