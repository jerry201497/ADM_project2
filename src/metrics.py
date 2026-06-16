import numpy as np
from sklearn.manifold import trustworthiness
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors, KNeighborsClassifier
from sklearn.model_selection import train_test_split

from src.config import RANDOM_STATE, N_NEIGHBORS_METRICS, KNN_NEIGHBORS


def compute_trustworthiness(X_high, X_low):
    return trustworthiness(
        X_high,
        X_low,
        n_neighbors=N_NEIGHBORS_METRICS
    )


def compute_continuity(X_high, X_low, n_neighbors=N_NEIGHBORS_METRICS):
    """
    Continuity measures whether neighbors in high-dimensional space
    remain neighbors in low-dimensional space.
    """

    n = X_high.shape[0]

    high_nn = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(X_high)
    low_nn = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(X_low)

    high_indices = high_nn.kneighbors(X_high, return_distance=False)[:, 1:]
    low_indices = low_nn.kneighbors(X_low, return_distance=False)[:, 1:]

    continuity_sum = 0.0

    for i in range(n):
        high_neighbors = set(high_indices[i])
        low_neighbors = set(low_indices[i])

        missing_neighbors = high_neighbors - low_neighbors

        for neighbor in missing_neighbors:
            rank = np.where(low_nn.kneighbors(X_low[i].reshape(1, -1), n_neighbors=n, return_distance=False)[0] == neighbor)[0][0]
            continuity_sum += rank - n_neighbors

    normalizer = n * n_neighbors * (2 * n - 3 * n_neighbors - 1)

    continuity = 1 - (2 / normalizer) * continuity_sum

    return continuity


def compute_silhouette(X_low, y):
    return silhouette_score(X_low, y)


def compute_knn_accuracy(X_low, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X_low,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE
    )

    clf = KNeighborsClassifier(n_neighbors=KNN_NEIGHBORS)
    clf.fit(X_train, y_train)

    return clf.score(X_test, y_test)


def evaluate_embedding(name, X_high, X_low, y):
    print(f"Evaluating {name}...")

    return {
        "method": name,
        "trustworthiness": compute_trustworthiness(X_high, X_low),
        "continuity": compute_continuity(X_high, X_low),
        "silhouette": compute_silhouette(X_low, y),
        "knn_accuracy": compute_knn_accuracy(X_low, y)
    }