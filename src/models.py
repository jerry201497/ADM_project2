from sklearn.decomposition import PCA, KernelPCA
from sklearn.manifold import TSNE
import umap

from src.config import RANDOM_STATE


def run_pca(X, n_components=2):
    model = PCA(n_components=n_components, random_state=RANDOM_STATE)
    embedding = model.fit_transform(X)
    return embedding, model


def run_kernel_pca(X, gamma=0.01, n_components=2):
    model = KernelPCA(
        n_components=n_components,
        kernel="rbf",
        gamma=gamma,
        fit_inverse_transform=False,
        random_state=RANDOM_STATE
    )
    embedding = model.fit_transform(X)
    return embedding, model


def run_tsne(X, perplexity=30):
    model = TSNE(
        n_components=2,
        perplexity=perplexity,
        learning_rate="auto",
        init="pca",
        random_state=RANDOM_STATE
    )
    embedding = model.fit_transform(X)
    return embedding, model


def run_umap(X, n_neighbors=15, min_dist=0.1):
    model = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=RANDOM_STATE
    )
    embedding = model.fit_transform(X)
    return embedding, model