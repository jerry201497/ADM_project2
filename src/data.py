import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_STATE, N_SAMPLES


def load_balanced_mnist():
    print("Loading MNIST...")

    X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
    y = y.astype(int)

    splitter = StratifiedShuffleSplit(
        n_splits=1,
        train_size=N_SAMPLES,
        random_state=RANDOM_STATE
    )

    indices, _ = next(splitter.split(X, y))

    X_sample = X[indices]
    y_sample = y[indices]

    X_sample = X_sample / 255.0

    return X_sample, y_sample


def standardize_data(X):
    scaler = StandardScaler()
    return scaler.fit_transform(X)